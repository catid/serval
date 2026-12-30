#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <sys/stat.h>
#endif

namespace serval_bench {

// Escape CSV field cleanly
inline std::string csv_escape(const std::string& s) {
    bool need_quote = false;
    for (char c : s) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            need_quote = true;
            break;
        }
    }
    if (!need_quote) return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    out += "\"";
    return out;
}

inline std::string fmt_dbl(double v, int prec = 3) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

// ============================================================================
// 1. Mode 1 (Block Fountain) CSV Row
// ============================================================================
struct Mode1Row {
    std::string codec;
    std::string variant;
    std::string isa;
    int threads = 1;
    std::string scale_mode = "single_stream"; // single_stream | multi_stream
    uint32_t K = 0;
    uint32_t S = 0;
    double loss_pct = 0.0;
    uint32_t horizon_start_id = 0;
    std::string status = "ok"; // ok | unsupported_K | unsupported_S | unsupported_horizon | skipped_slow | error
    double setup_us_p50 = 0.0;
    double encode_us_p50 = 0.0;
    double encode_us_p99 = 0.0;
    double encode_gbps = 0.0;
    double decode_us_p50 = 0.0;
    double decode_us_p99 = 0.0;
    double decode_gbps = 0.0;
    uint32_t overhead_pkts = 0;
    size_t samples = 0;
    int verified = 0;
    std::string notes;

    static const char* header() {
        return "codec,variant,isa,threads,scale_mode,K,S,loss_pct,horizon_start_id,status,"
               "setup_us_p50,encode_us_p50,encode_us_p99,encode_gbps,"
               "decode_us_p50,decode_us_p99,decode_gbps,overhead_pkts,samples,verified,notes";
    }

    std::string to_csv() const {
        std::ostringstream oss;
        oss << csv_escape(codec) << ','
            << csv_escape(variant) << ','
            << csv_escape(isa) << ','
            << threads << ','
            << csv_escape(scale_mode) << ','
            << K << ','
            << S << ','
            << fmt_dbl(loss_pct, 1) << ','
            << horizon_start_id << ','
            << csv_escape(status) << ','
            << fmt_dbl(setup_us_p50, 3) << ','
            << fmt_dbl(encode_us_p50, 3) << ','
            << fmt_dbl(encode_us_p99, 3) << ','
            << fmt_dbl(encode_gbps, 4) << ','
            << fmt_dbl(decode_us_p50, 3) << ','
            << fmt_dbl(decode_us_p99, 3) << ','
            << fmt_dbl(decode_gbps, 4) << ','
            << overhead_pkts << ','
            << samples << ','
            << verified << ','
            << csv_escape(notes);
        return oss.str();
    }
};

// ============================================================================
// 2. Mode 1 Monte Carlo Failure-Rate CSV Row
// ============================================================================
struct Mode1MonteCarloRow {
    std::string codec;
    std::string variant;
    uint32_t K = 0;
    uint32_t S = 0;
    double loss_pct = 50.0;
    uint32_t trials = 10000;
    uint32_t fail_at_K_count = 0;
    double fail_at_K_pct = 0.0;
    uint32_t fail_at_K1_count = 0;
    double fail_at_K1_pct = 0.0;
    uint32_t fail_at_K2_count = 0;
    double fail_at_K2_pct = 0.0;
    uint32_t max_overhead_pkts = 0;
    double mean_overhead_pkts = 0.0;
    uint32_t verified_trials = 0;
    std::string notes;

    static const char* header() {
        return "codec,variant,K,S,loss_pct,trials,"
               "fail_at_K_count,fail_at_K_pct,"
               "fail_at_K1_count,fail_at_K1_pct,"
               "fail_at_K2_count,fail_at_K2_pct,"
               "max_overhead_pkts,mean_overhead_pkts,verified_trials,notes";
    }

    std::string to_csv() const {
        std::ostringstream oss;
        oss << csv_escape(codec) << ','
            << csv_escape(variant) << ','
            << K << ','
            << S << ','
            << fmt_dbl(loss_pct, 1) << ','
            << trials << ','
            << fail_at_K_count << ','
            << fmt_dbl(fail_at_K_pct, 4) << ','
            << fail_at_K1_count << ','
            << fmt_dbl(fail_at_K1_pct, 4) << ','
            << fail_at_K2_count << ','
            << fmt_dbl(fail_at_K2_pct, 4) << ','
            << max_overhead_pkts << ','
            << fmt_dbl(mean_overhead_pkts, 5) << ','
            << verified_trials << ','
            << csv_escape(notes);
        return oss.str();
    }
};

// ============================================================================
// 3. Mode 2 (Causal Sliding-Window Streaming) CSV Row
// ============================================================================
struct Mode2Row {
    std::string codec;
    std::string variant;
    std::string isa;
    int threads = 1;
    uint32_t W = 0;
    uint32_t S = 0;
    double repair_rate_pct = 0.0;
    std::string loss_pattern; // uniform | burst
    uint32_t loss_param = 0;  // uniform drop % or burst E
    std::string status = "ok"; // ok | unsupported_W | unsupported_burst | infeasible_window | skipped_slow | error
    // Aggregate totals across ALL workers (including post-flush extra repairs)
    uint64_t num_source_pkts = 0;
    uint64_t num_repair_pkts = 0;
    uint64_t recovered_pkts = 0;
    double encode_mpps = 0.0;
    double encode_gbps = 0.0;
    double repair_emit_p50_us = 0.0;
    double repair_emit_p99_us = 0.0;
    double decode_total_us = 0.0;
    double decode_gbps = 0.0;
    double burst_recovery_p50_us = 0.0;
    double burst_recovery_p99_us = 0.0;
    size_t samples = 0;
    int verified = 0;
    // Per-worker packet counts & methodology metadata (B2 / B6 / Item 5)
    uint32_t per_worker_source_pkts = 0;
    uint32_t per_worker_repair_pkts = 0;
    uint32_t per_worker_recovered_pkts = 0;
    std::string placement = "compact"; // compact | ccd_spread
    std::string output_copy_mode = "copy_staged"; // copy_staged | ptr_only
    std::string notes;

    static const char* header() {
        return "codec,variant,isa,threads,W,S,repair_rate_pct,loss_pattern,loss_param,status,"
               "num_source_pkts,num_repair_pkts,recovered_pkts,"
               "encode_mpps,encode_gbps,repair_emit_p50_us,repair_emit_p99_us,"
               "decode_total_us,decode_gbps,burst_recovery_p50_us,burst_recovery_p99_us,"
               "samples,verified,"
               "per_worker_source_pkts,per_worker_repair_pkts,per_worker_recovered_pkts,"
               "placement,output_copy_mode,notes";
    }

    std::string to_csv() const {
        const uint32_t pw_src = (per_worker_source_pkts > 0u || threads <= 1)
            ? (per_worker_source_pkts > 0u ? per_worker_source_pkts : static_cast<uint32_t>(num_source_pkts))
            : static_cast<uint32_t>(num_source_pkts / static_cast<uint64_t>(threads));
        const uint32_t pw_rep = (per_worker_repair_pkts > 0u || threads <= 1)
            ? (per_worker_repair_pkts > 0u ? per_worker_repair_pkts : static_cast<uint32_t>(num_repair_pkts))
            : static_cast<uint32_t>(num_repair_pkts / static_cast<uint64_t>(threads));
        const uint32_t pw_rec = (per_worker_recovered_pkts > 0u || threads <= 1)
            ? (per_worker_recovered_pkts > 0u ? per_worker_recovered_pkts : static_cast<uint32_t>(recovered_pkts))
            : static_cast<uint32_t>(recovered_pkts / static_cast<uint64_t>(threads));

        std::ostringstream oss;
        oss << csv_escape(codec) << ','
            << csv_escape(variant) << ','
            << csv_escape(isa) << ','
            << threads << ','
            << W << ','
            << S << ','
            << fmt_dbl(repair_rate_pct, 1) << ','
            << csv_escape(loss_pattern) << ','
            << loss_param << ','
            << csv_escape(status) << ','
            << num_source_pkts << ','
            << num_repair_pkts << ','
            << recovered_pkts << ','
            << fmt_dbl(encode_mpps, 4) << ','
            << fmt_dbl(encode_gbps, 4) << ','
            << fmt_dbl(repair_emit_p50_us, 3) << ','
            << fmt_dbl(repair_emit_p99_us, 3) << ','
            << fmt_dbl(decode_total_us, 3) << ','
            << fmt_dbl(decode_gbps, 4) << ','
            << fmt_dbl(burst_recovery_p50_us, 3) << ','
            << fmt_dbl(burst_recovery_p99_us, 3) << ','
            << samples << ','
            << verified << ','
            << pw_src << ','
            << pw_rep << ','
            << pw_rec << ','
            << csv_escape(placement) << ','
            << csv_escape(output_copy_mode) << ','
            << csv_escape(notes);
        return oss.str();
    }
};

// ============================================================================
// 4. Fixed-Rate MDS Baseline ("Rateless Tax") CSV Row
// ============================================================================
struct FixedRateRow {
    std::string codec;
    std::string variant;
    std::string isa;
    int threads = 1;
    std::string scale_mode = "native_mt"; // single_core | native_mt | multi_stream
    uint32_t K = 0;
    uint32_t R = 0;
    uint32_t S = 0;
    uint32_t erased_originals = 0;
    std::string status = "ok"; // ok | unsupported_KR | unsupported_S | not_installed | error
    double plan_setup_us = 0.0;
    double encode_us_p50 = 0.0;
    double encode_us_p99 = 0.0;
    double encode_gbps = 0.0;
    double decode_us_p50 = 0.0;
    double decode_us_p99 = 0.0;
    double decode_gbps = 0.0;
    size_t samples = 0;
    int verified = 0;
    std::string notes;

    static const char* header() {
        return "codec,variant,isa,threads,scale_mode,K,R,S,erased_originals,status,"
               "plan_setup_us,encode_us_p50,encode_us_p99,encode_gbps,"
               "decode_us_p50,decode_us_p99,decode_gbps,samples,verified,notes";
    }

    std::string to_csv() const {
        std::ostringstream oss;
        oss << csv_escape(codec) << ','
            << csv_escape(variant) << ','
            << csv_escape(isa) << ','
            << threads << ','
            << csv_escape(scale_mode) << ','
            << K << ','
            << R << ','
            << S << ','
            << erased_originals << ','
            << csv_escape(status) << ','
            << fmt_dbl(plan_setup_us, 3) << ','
            << fmt_dbl(encode_us_p50, 3) << ','
            << fmt_dbl(encode_us_p99, 3) << ','
            << fmt_dbl(encode_gbps, 4) << ','
            << fmt_dbl(decode_us_p50, 3) << ','
            << fmt_dbl(decode_us_p99, 3) << ','
            << fmt_dbl(decode_gbps, 4) << ','
            << samples << ','
            << verified << ','
            << csv_escape(notes);
        return oss.str();
    }
};

// Hardened CSV File Writer: validates header parity on append & checks I/O status (B12)
class CsvWriter {
public:
    CsvWriter(const std::string& path, const char* header_line, bool append = false)
        : path_(path)
    {
        bool need_header = !append;
        bool need_leading_newline = false;
        if (append) {
            bool file_exists = false;
            bool file_nonempty = false;
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
            struct stat st{};
            if (::stat(path.c_str(), &st) == 0) {
                file_exists = true;
                file_nonempty = (st.st_size > 0);
            } else if (errno != ENOENT) {
                std::fprintf(stderr,
                    "[FATAL] Cannot stat existing CSV on --append: %s (errno=%d: %s)\n",
                    path.c_str(), errno, std::strerror(errno));
                std::abort();
            }
#else
            std::ifstream probe(path, std::ios::in | std::ios::binary);
            if (probe.is_open()) {
                file_exists = true;
                probe.seekg(0, std::ios::end);
                file_nonempty = (probe.tellg() > 0);
            }
#endif
            if (file_exists && file_nonempty) {
                std::ifstream check(path, std::ios::in | std::ios::binary);
                if (!check.is_open()) {
                    std::fprintf(stderr,
                        "[FATAL] Existing CSV is unreadable on --append: %s (errno=%d: %s)\n",
                        path.c_str(), errno, std::strerror(errno));
                    std::abort();
                }
                check.seekg(0, std::ios::end);
                const std::streamoff sz = check.tellg();
                if (sz <= 0 || !check.good()) {
                    std::fprintf(stderr, "[FATAL] Failed to size existing CSV on --append: %s\n", path.c_str());
                    std::abort();
                }
                check.seekg(0, std::ios::beg);
                std::string first_line;
                if (!std::getline(check, first_line)) {
                    std::fprintf(stderr, "[FATAL] Failed to read header of existing CSV on --append: %s\n", path.c_str());
                    std::abort();
                }
                if (!first_line.empty() && first_line.back() == '\r') {
                    first_line.pop_back();
                }
                if (first_line != header_line) {
                    std::fprintf(stderr,
                        "[FATAL] CSV header mismatch on --append for %s:\n"
                        "  existing: %s\n"
                        "  expected: %s\n",
                        path.c_str(), first_line.c_str(), header_line);
                    std::abort();
                }
                check.clear();
                check.seekg(sz - 1, std::ios::beg);
                char last_ch = '\0';
                if (!check.get(last_ch)) {
                    std::fprintf(stderr, "[FATAL] Failed to read final byte of existing CSV on --append: %s\n", path.c_str());
                    std::abort();
                }
                need_leading_newline = (last_ch != '\n');
                need_header = false;
            } else {
                need_header = true;
            }
        }
        out_.open(path, append ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
        if (!out_.is_open()) {
            std::fprintf(stderr, "[FATAL] Failed to open CSV output: %s\n", path.c_str());
            std::abort();
        }
        if (need_leading_newline) {
            out_ << "\n";
            out_.flush();
            check_io("leading newline");
        }
        if (need_header) {
            out_ << header_line << "\n";
            out_.flush();
            check_io("header");
        }
    }

    ~CsvWriter() {
        close_checked();
    }

    void close_checked() {
        if (out_.is_open()) {
            out_.flush();
            const bool flush_ok = out_.good();
            out_.close();
            if (!flush_ok || out_.fail()) {
                std::fprintf(stderr, "[FATAL] CSV flush/close error on %s\n", path_.c_str());
                std::abort();
            }
        }
    }

    void write_row(const std::string& csv_line) {
        out_ << csv_line << "\n";
        out_.flush();
        check_io("row");
    }

private:
    void check_io(const char* what) {
        if (!out_.good()) {
            std::fprintf(stderr, "[FATAL] CSV write/flush error (%s) on %s\n", what, path_.c_str());
            std::abort();
        }
    }

    std::string path_;
    std::ofstream out_;
};

} // namespace serval_bench
