#pragma once

#include "bench_harness.hpp"
#include "common_traces.hpp"
#include "csv_schema.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace serval_bench::mode2 {

struct CliOptions {
    std::string out_path;
    bool append = false;
    bool verify_only = false;
    std::string prog_out_path;
    bool has_prog_out = false;
    bool prog_append = false;
    bool prog_only = false;
    bool copy_recovered = true;       // true -> copy_staged (matches serval); false -> ptr_only
    std::string placement = "auto";   // auto | compact | ccd_spread | both
};

inline const char* copy_mode_str(bool copy_recovered) {
    return copy_recovered ? "copy_staged" : "ptr_only";
}

inline bool should_run_compact(const std::string& placement) {
    return placement == "auto" || placement == "compact" || placement == "both";
}

inline bool should_run_ccd_spread(const std::string& placement,
                                  int threads,
                                  const std::vector<int>& phys_cpus) {
    if (threads <= 1) return false;
    if (placement == "ccd_spread") {
        // Explicit --placement ccd_spread always runs MT rows (never silently drops all MT rows)
        return true;
    }
    if (placement != "auto" && placement != "both") {
        return false;
    }
    if (static_cast<size_t>(threads) >= phys_cpus.size()) return false;
    return discover_l3_ccd_groups(phys_cpus).size() > 1u;
}

inline CliOptions parse_cli(int argc, char** argv) {
    CliOptions opts;
    auto require_val = [&](int& idx, const std::string& flag) -> std::string {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "[FATAL] Missing value for argument: %s\n", flag.c_str());
            std::exit(1);
        }
        return argv[++idx];
    };
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out") {
            opts.out_path = require_val(i, arg);
        } else if (arg == "--append") {
            opts.append = true;
        } else if (arg == "--verify-only") {
            opts.verify_only = true;
        } else if (arg == "--progressive-out") {
            opts.prog_out_path = require_val(i, arg);
            opts.has_prog_out = true;
        } else if (arg == "--progressive-append") {
            opts.prog_append = true;
        } else if (arg == "--progressive-only") {
            opts.prog_only = true;
        } else if (arg == "--no-copy") {
            opts.copy_recovered = false;
        } else if (arg == "--copy-mode" || arg == "--m2-copy-mode") {
            std::string m = require_val(i, arg);
            if (m == "copy_staged") opts.copy_recovered = true;
            else if (m == "ptr_only") opts.copy_recovered = false;
            else {
                std::fprintf(stderr, "[FATAL] Invalid %s: %s (expected copy_staged|ptr_only)\n",
                             arg.c_str(), m.c_str());
                std::exit(1);
            }
        } else if (arg == "--placement") {
            std::string p = require_val(i, arg);
            if (p != "auto" && p != "compact" && p != "ccd_spread" && p != "both") {
                std::fprintf(stderr, "[FATAL] Invalid --placement: %s (expected auto|compact|ccd_spread|both)\n", p.c_str());
                std::exit(1);
            }
            opts.placement = p;
        } else if (arg == "--help" || arg == "-h") {
            std::fprintf(stderr,
                "Usage: %s [--out <csv>] [--append] [--verify-only] "
                "[--progressive-out <csv>] [--progressive-append] [--progressive-only] "
                "[--no-copy | --m2-copy-mode <copy_staged|ptr_only> | --copy-mode <copy_staged|ptr_only>] "
                "[--placement <auto|compact|ccd_spread|both>]\n",
                argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[FATAL] Unknown argument: %s\n", arg.c_str());
            std::exit(1);
        }
    }
    return opts;
}

struct ProgressiveStats {
    double p50 = 0.0;
    double p99 = 0.0;
    double p999 = 0.0;
    double mean = 0.0;
    size_t samples = 0;
};

inline ProgressiveStats compute_prog_stats(std::vector<double> samples) {
    ProgressiveStats st;
    st.samples = samples.size();
    if (samples.empty()) return st;
    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (double v : samples) sum += v;
    st.mean = sum / static_cast<double>(samples.size());
    auto q = [&](double p) -> double {
        if (samples.size() == 1) return samples[0];
        double pos = p * static_cast<double>(samples.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(pos));
        size_t hi = static_cast<size_t>(std::ceil(pos));
        double frac = pos - static_cast<double>(lo);
        return samples[lo] * (1.0 - frac) + samples[hi] * frac;
    };
    st.p50 = q(0.50);
    st.p99 = q(0.99);
    st.p999 = q(0.999);
    return st;
}

struct ProgressiveMode2Row {
    std::string codec;
    std::string variant;
    std::string isa;
    uint32_t W = 0;
    uint32_t S = 0;
    double repair_rate_pct = 25.0;
    std::string status = "ok";
    double add_src_p50_us = 0.0;
    double add_src_p99_us = 0.0;
    double add_src_p999_us = 0.0;
    double add_src_gbps = 0.0;
    double emit_rep_p50_us = 0.0;
    double emit_rep_p99_us = 0.0;
    double emit_rep_p999_us = 0.0;
    double emit_rep_mpps = 0.0;
    double emit_rep_gbps = 0.0;
    double staggered_first_recov_us = 0.0;
    size_t samples = 0;
    int verified = 0;
    // Matched E=1 and 3-burst causal recovery metrics (B5 / Gap 3)
    double e1_first_recov_p50_us = 0.0;
    double e1_first_recov_p99_us = 0.0;
    uint32_t burst3_e = 0;
    double burst3_first_recov_p50_us = 0.0;
    double burst3_first_recov_p99_us = 0.0;
    double burst3_dec_gbps = 0.0;
    std::string output_copy_mode = "copy_staged";
    std::string notes;

    static const char* header() {
        return "codec,variant,isa,W,S,repair_rate_pct,status,"
               "add_src_p50_us,add_src_p99_us,add_src_p999_us,add_src_gbps,"
               "emit_rep_p50_us,emit_rep_p99_us,emit_rep_p999_us,emit_rep_mpps,emit_rep_gbps,"
               "staggered_first_recov_us,samples,verified,"
               "e1_first_recov_p50_us,e1_first_recov_p99_us,"
               "burst3_e,burst3_first_recov_p50_us,burst3_first_recov_p99_us,burst3_dec_gbps,"
               "output_copy_mode,notes";
    }

    std::string to_csv() const {
        std::ostringstream oss;
        oss << csv_escape(codec) << ','
            << csv_escape(variant) << ','
            << csv_escape(isa) << ','
            << W << ','
            << S << ','
            << fmt_dbl(repair_rate_pct, 1) << ','
            << csv_escape(status) << ','
            << fmt_dbl(add_src_p50_us, 4) << ','
            << fmt_dbl(add_src_p99_us, 4) << ','
            << fmt_dbl(add_src_p999_us, 4) << ','
            << fmt_dbl(add_src_gbps, 4) << ','
            << fmt_dbl(emit_rep_p50_us, 4) << ','
            << fmt_dbl(emit_rep_p99_us, 4) << ','
            << fmt_dbl(emit_rep_p999_us, 4) << ','
            << fmt_dbl(emit_rep_mpps, 4) << ','
            << fmt_dbl(emit_rep_gbps, 4) << ','
            << fmt_dbl(staggered_first_recov_us, 3) << ','
            << samples << ','
            << verified << ','
            << fmt_dbl(e1_first_recov_p50_us, 3) << ','
            << fmt_dbl(e1_first_recov_p99_us, 3) << ','
            << burst3_e << ','
            << fmt_dbl(burst3_first_recov_p50_us, 3) << ','
            << fmt_dbl(burst3_first_recov_p99_us, 3) << ','
            << fmt_dbl(burst3_dec_gbps, 4) << ','
            << csv_escape(output_copy_mode) << ','
            << csv_escape(notes);
        return oss.str();
    }
};

class RowSink {
public:
    RowSink(const std::string& out_path, bool append) {
        if (!out_path.empty()) {
            writer_ = std::make_unique<CsvWriter>(out_path, Mode2Row::header(), append);
        } else {
            std::printf("%s\n", Mode2Row::header());
            std::fflush(stdout);
        }
    }

    void write(const Mode2Row& row) {
        const std::string line = row.to_csv();
        if (writer_) {
            writer_->write_row(line);
        } else {
            std::printf("%s\n", line.c_str());
            std::fflush(stdout);
        }
    }

private:
    std::unique_ptr<CsvWriter> writer_;
};

// Maximum single contiguous burst length recoverable under steady-state
// periodic cadence r with sliding window width W:
//   floor(W * r / (1 + r))
inline uint32_t steady_burst_capacity(uint32_t W, double repair_rate) {
    return static_cast<uint32_t>(
        std::floor((static_cast<double>(W) * repair_rate) / (1.0 + repair_rate)));
}

inline uint32_t repair_cadence(double repair_rate) {
    return (repair_rate >= 0.20) ? 4u : 10u;
}

// Builds a burst-tail Mode2Trace for E < W and E > steady_burst_capacity(W, r):
//   1. Warmup: W intact source packets [0, W) with periodic repairs every `cadence`
//      source packets (all delivered so encoder/decoder start warm at window W).
//   2. Burst blackout: E consecutive dropped source packets [W, W + E) and any
//      repairs during the blackout are dropped. Encoder slides window to [E, W + E).
//   3. Burst-tail repairs: emit `tail_repairs` intact repair packets while keeping
//      the encoder window fixed at width W ([E, W + E)).
inline Mode2Trace generate_burst_tail_trace(
    uint32_t W,
    double repair_rate,
    uint32_t E,
    uint32_t tail_repairs)
{
    Mode2Trace tr;
    tr.W = W;
    tr.repair_rate = repair_rate;
    tr.loss_kind = Mode2LossKind::Burst;
    tr.loss_param = E;
    tr.num_source_pkts = W + E;
    tr.burst_start_seq = W;
    tr.burst_end_seq = W + E;
    tr.dropped_source_pkts = E;
    tr.source_dropped.assign(tr.num_source_pkts, 0);
    for (uint32_t s = W; s < W + E; ++s) {
        tr.source_dropped[s] = 1;
    }

    const uint32_t cadence = repair_cadence(repair_rate);
    tr.events.reserve(tr.num_source_pkts + (tr.num_source_pkts / cadence) + tail_repairs + 4);

    uint32_t repair_seq = 0;
    for (uint32_t s = 0; s < tr.num_source_pkts; ++s) {
        Mode2Event src_ev;
        src_ev.is_repair = false;
        src_ev.seq = s;
        src_ev.dropped = (s >= W);
        src_ev.window_end_seq = s;
        tr.events.push_back(src_ev);

        if (((s + 1) % cadence) == 0) {
            Mode2Event rep_ev;
            rep_ev.is_repair = true;
            rep_ev.seq = repair_seq++;
            rep_ev.dropped = (s >= W);
            rep_ev.window_end_seq = s;
            tr.events.push_back(rep_ev);
        }
    }

    // Burst-tail repairs emitted with encoder window fixed at width W covering [E, W+E)
    for (uint32_t k = 0; k < tail_repairs; ++k) {
        Mode2Event rep_ev;
        rep_ev.is_repair = true;
        rep_ev.seq = repair_seq++;
        rep_ev.dropped = false;
        rep_ev.window_end_seq = tr.num_source_pkts - 1;
        tr.events.push_back(rep_ev);
    }

    tr.num_repair_pkts = repair_seq;
    return tr;
}

// Append `extra_repairs` intact trailing flush repairs at the end of a trace
// (used for non-MDS codes like Siamese / RLC if the final packet needs +1..2 repairs).
inline void append_trailing_repairs(Mode2Trace& tr, uint32_t extra_repairs) {
    if (extra_repairs == 0 || tr.num_source_pkts == 0) return;
    const uint32_t last_src = tr.num_source_pkts - 1;
    for (uint32_t k = 0; k < extra_repairs; ++k) {
        Mode2Event rep_ev;
        rep_ev.is_repair = true;
        rep_ev.seq = tr.num_repair_pkts++;
        rep_ev.dropped = false;
        rep_ev.window_end_seq = last_src;
        tr.events.push_back(rep_ev);
    }
}

// Allocate & deterministically fill `num_pkts` contiguous 64-byte-aligned packets of size `S`.
struct SourcePayloadStore {
    AlignedBuffer buf;
    uint32_t num_pkts = 0;
    uint32_t pkt_bytes = 0;
    size_t stride = 0;

    void init(uint32_t count, uint32_t S, uint64_t seed_salt = 0) {
        num_pkts = count;
        pkt_bytes = S;
        stride = ((static_cast<size_t>(S) + 63u) / 64u) * 64u;
        buf.allocate(static_cast<size_t>(count) * stride, 64);
        const uint64_t base = mix_seed(kSeedPayloadBase, S, seed_salt);
        for (uint32_t i = 0; i < count; ++i) {
            fill_deterministic_bytes(buf.data() + static_cast<size_t>(i) * stride, S, base, i);
        }
    }

    // Exact matched payload initialization (no double-mixing of seed_salt; matches bench_rateless.cpp)
    void init_exact(uint32_t count, uint32_t S, uint64_t exact_base_seed) {
        num_pkts = count;
        pkt_bytes = S;
        stride = ((static_cast<size_t>(S) + 63u) / 64u) * 64u;
        buf.allocate(static_cast<size_t>(count) * stride, 64);
        for (uint32_t i = 0; i < count; ++i) {
            fill_deterministic_bytes(buf.data() + static_cast<size_t>(i) * stride, S, exact_base_seed, i);
        }
    }

    uint8_t* ptr(uint32_t seq) {
        return buf.data() + static_cast<size_t>(seq) * stride;
    }

    const uint8_t* ptr(uint32_t seq) const {
        return buf.data() + static_cast<size_t>(seq) * stride;
    }
};

// Shared pre-allocated recovered-packet staging buffer & post-timer memcmp gate (B6).
// Matches Serval's Mode 2 timed decoder callback: pre-poisons with 0xA5 before the timer,
// memcpy's each recovered dropped packet inside the callback (when copy_recovered==true),
// and runs bit-exact memcmp strictly AFTER stopping the timer.
struct RecoveryStage {
    static constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
    std::vector<uint32_t> drop_slot;
    std::vector<uint32_t> dropped_seqs;
    AlignedBuffer stage_buf;
    uint32_t pkt_bytes = 0;

    void init(const Mode2Trace& tr, uint32_t S) {
        pkt_bytes = S;
        drop_slot.assign(tr.num_source_pkts, kNoSlot);
        dropped_seqs.clear();
        dropped_seqs.reserve(tr.dropped_source_pkts);
        for (uint32_t s = 0u; s < tr.num_source_pkts; ++s) {
            if (tr.source_dropped[s] != 0u) {
                drop_slot[s] = static_cast<uint32_t>(dropped_seqs.size());
                dropped_seqs.push_back(s);
            }
        }
        const size_t bytes = std::max<size_t>(1u, dropped_seqs.size()) * static_cast<size_t>(S);
        stage_buf.allocate(bytes, 64);
    }

    void poison() {
        if (!dropped_seqs.empty()) {
            std::memset(stage_buf.data(), 0xA5, dropped_seqs.size() * static_cast<size_t>(pkt_bytes));
        }
    }

    inline uint32_t slot_for(uint32_t seq) const {
        return (seq < drop_slot.size()) ? drop_slot[seq] : kNoSlot;
    }

    inline uint8_t* slot_ptr(uint32_t slot) {
        return stage_buf.data() + static_cast<size_t>(slot) * static_cast<size_t>(pkt_bytes);
    }

    void verify_all(const SourcePayloadStore& payloads, const char* context_label) const {
        for (size_t i = 0u; i < dropped_seqs.size(); ++i) {
            verify_memcmp_or_abort(
                payloads.ptr(dropped_seqs[i]),
                stage_buf.data() + i * static_cast<size_t>(pkt_bytes),
                pkt_bytes,
                context_label);
        }
    }
};

inline Mode2Row make_status_row(
    const std::string& codec,
    const std::string& variant,
    const std::string& isa,
    int threads,
    uint32_t W,
    uint32_t S,
    double repair_rate,
    const std::string& loss_pattern,
    uint32_t loss_param,
    const std::string& status,
    const std::string& notes,
    bool copy_recovered = true)
{
    Mode2Row row;
    row.codec = codec;
    row.variant = variant;
    row.isa = isa;
    row.threads = threads;
    row.W = W;
    row.S = S;
    row.repair_rate_pct = repair_rate * 100.0;
    row.loss_pattern = loss_pattern;
    row.loss_param = loss_param;
    row.status = status;
    row.verified = 0;
    row.output_copy_mode = copy_mode_str(copy_recovered);
    row.notes = notes;
    return row;
}

// Standard Mode 2 benchmark matrix parameters
inline const std::vector<uint32_t>& matrix_payload_sizes() {
    static const std::vector<uint32_t> kS = {1408, 65536};
    return kS;
}

inline const std::vector<uint32_t>& matrix_window_widths() {
    static const std::vector<uint32_t> kW = {128, 1024, 4096, 16384};
    return kW;
}

inline const std::vector<double>& matrix_repair_rates() {
    static const std::vector<double> kR = {0.10, 0.25};
    return kR;
}

inline std::vector<uint32_t> matrix_burst_lengths(uint32_t W, double repair_rate) {
    if (W == 128 && repair_rate >= 0.20) {
        return {16, 32, 256, 1024};
    }
    return {32, 256, 1024};
}

inline uint32_t uniform_drop_pct_for_rate(double repair_rate) {
    return (repair_rate >= 0.20) ? 15u : 5u;
}

// Compute steady-state burst trace length so burst_start_seq == W and enough post-burst
// repairs arrive while burst_start_seq is still inside the sliding window W.
inline uint32_t steady_burst_source_count(uint32_t W, double repair_rate, uint32_t E) {
    const uint32_t cadence = repair_cadence(repair_rate);
    return 2u * W + E + std::max<uint32_t>(8u * cadence, 32u);
}

// Multi-stream thread counts (threads=1 is already captured in the 1-core matrix)
inline std::vector<int> multi_stream_thread_counts(int max_cores = 0) {
    if (max_cores <= 0) {
        max_cores = static_cast<int>(initial_cpu_topology().phys_cpus.size());
    }
    std::vector<int> counts;
    for (int t : {8, 32, 64}) {
        if (t <= max_cores) {
            counts.push_back(t);
        }
    }
    return counts;
}

} // namespace serval_bench::mode2
