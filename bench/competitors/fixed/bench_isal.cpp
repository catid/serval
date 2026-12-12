#include "bench_harness.hpp"
#include "common_traces.hpp"
#include "csv_schema.hpp"

#ifndef SERVAL_HAS_ISAL
#define SERVAL_HAS_ISAL 0
#endif

#if SERVAL_HAS_ISAL
#if defined(SERVAL_ISAL_HEADER_SUBDIR) && SERVAL_ISAL_HEADER_SUBDIR
#include <isa-l/erasure_code.h>
#else
#include <erasure_code.h>
#endif
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace serval_bench;

struct CliArgs {
    std::string out_path;
    bool append = false;
    bool verify_only = false;
};

class RowSink {
public:
    RowSink(const std::string& path, bool append) {
        if (!path.empty()) {
            writer_ = std::make_unique<CsvWriter>(path, FixedRateRow::header(), append);
        }
    }

    void emit(const FixedRateRow& row) {
        if (writer_) {
            writer_->write_row(row.to_csv());
        }
        if (row.status == "ok") {
            if (row.verified == 1) {
                ++ok_verified_count_;
            } else {
                had_error_ = true;
            }
        } else if (row.status == "unsupported_KR" || row.status == "unsupported_S" ||
                   row.status == "unsupported_isa" || row.status == "not_installed" ||
                   row.status == "skipped_slow") {
            if (row.verified != 0) {
                had_error_ = true;
            } else {
                ++skipped_count_;
            }
        } else {
            had_error_ = true;
        }
        std::printf(
            "[isa-l]   %-17s isa=%-13s mode=%-12s T=%2d K=%6u R=%6u S=%5u status=%-14s "
            "setup=%8.2fus enc=%9.2fus (%7.3f GB/s) dec=%9.2fus (%7.3f GB/s) verified=%d%s%s\n",
            row.variant.c_str(),
            row.isa.c_str(),
            row.scale_mode.c_str(),
            row.threads,
            row.K,
            row.R,
            row.S,
            row.status.c_str(),
            row.plan_setup_us,
            row.encode_us_p50,
            row.encode_gbps,
            row.decode_us_p50,
            row.decode_gbps,
            row.verified,
            row.notes.empty() ? "" : " | ",
            row.notes.c_str());
        std::fflush(stdout);
    }

    bool had_error() const { return had_error_; }
    int ok_verified_count() const { return ok_verified_count_; }
    int skipped_count() const { return skipped_count_; }

private:
    std::unique_ptr<CsvWriter> writer_;
    bool had_error_ = false;
    int ok_verified_count_ = 0;
    int skipped_count_ = 0;
};

bool parse_args(int argc, char** argv, CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            args.out_path = argv[++i];
        } else if (a == "--append") {
            args.append = true;
        } else if (a == "--verify-only") {
            args.verify_only = true;
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: %s [--out <csv>] [--append] [--verify-only]\n", argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

#if SERVAL_HAS_ISAL
std::vector<uint32_t> make_r_list(uint32_t K) {
    uint32_t r10 = fixed_rate_r_10pct(K);
    if (r10 == K) return {K};
    return {r10, K};
}

FixedRateRow run_isal_single_core(
    uint32_t K,
    uint32_t R,
    uint32_t S,
    const FixedRateTrace& trace,
    bool verify_only)
{
    FixedRateRow row;
    row.codec = "isa-l";
    row.variant = "isal_cauchy_gf256";
    row.isa = "ISAL_AUTO";
    row.threads = 1;
    row.scale_mode = "single_core";
    row.K = K;
    row.R = R;
    row.S = S;
    row.erased_originals = trace.erased_originals;

    // Intel ISA-L Reed-Solomon operates over GF(2^8), capping K + R <= 255.
    if (static_cast<uint64_t>(K) + static_cast<uint64_t>(R) > 255u) {
        row.status = "unsupported_KR";
        row.notes = "ISA-L GF(2^8) requires K + R <= 255";
        return row;
    }

    const std::vector<int> phys_cpus = discover_physical_cpus();
#ifdef __linux__
    if (!pin_current_thread_to_cpu_checked(phys_cpus[0])) {
        row.status = "error";
        row.verified = 0;
        row.notes = "pin_failed";
        return row;
    }
#else
    (void)pin_current_thread_to_cpu_checked(phys_cpus[0]);
#endif

    const uint32_t M = K + R;
    const uint32_t E = trace.erased_originals;
    std::vector<uint8_t> encode_matrix(static_cast<size_t>(M) * K);
    std::vector<uint8_t> enc_tables(static_cast<size_t>(K) * R * 32u);
    std::vector<uint8_t> decode_matrix(static_cast<size_t>(E) * K);
    std::vector<uint8_t> invert_matrix(static_cast<size_t>(K) * K);
    std::vector<uint8_t> b_matrix(static_cast<size_t>(K) * K);
    std::vector<uint8_t> dec_tables(static_cast<size_t>(K) * E * 32u);

    // Build surviving coordinate index list of size K (all surviving originals + lowest R recovery)
    std::vector<uint32_t> surviving_rows;
    surviving_rows.reserve(K);
    for (uint32_t i = 0; i < K; ++i) {
        if (trace.original_present[i]) surviving_rows.push_back(i);
    }
    for (uint32_t r = 0; r < R && surviving_rows.size() < K; ++r) {
        if (trace.recovery_present[r]) surviving_rows.push_back(K + r);
    }

    auto build_tables = [&]() {
        gf_gen_cauchy1_matrix(encode_matrix.data(), static_cast<int>(M), static_cast<int>(K));
        ec_init_tables(static_cast<int>(K), static_cast<int>(R),
                       encode_matrix.data() + static_cast<size_t>(K) * K,
                       enc_tables.data());
        for (uint32_t row_i = 0; row_i < K; ++row_i) {
            std::memcpy(
                b_matrix.data() + static_cast<size_t>(row_i) * K,
                encode_matrix.data() + static_cast<size_t>(surviving_rows[row_i]) * K,
                K);
        }
        if (gf_invert_matrix(b_matrix.data(), invert_matrix.data(), static_cast<int>(K)) != 0) {
            std::fprintf(stderr, "[FATAL] ISA-L gf_invert_matrix singular (K=%u, R=%u)\n", K, R);
            std::abort();
        }
        for (uint32_t e = 0; e < E; ++e) {
            uint32_t err_idx = trace.erased_indices[e];
            std::memcpy(
                decode_matrix.data() + static_cast<size_t>(e) * K,
                invert_matrix.data() + static_cast<size_t>(err_idx) * K,
                K);
        }
        ec_init_tables(static_cast<int>(K), static_cast<int>(E),
                       decode_matrix.data(), dec_tables.data());
    };

    auto s0 = Clock::now();
    build_tables();
    auto s1 = Clock::now();
    double first_setup_us = elapsed_us(s0, s1);
    std::vector<double> setup_samples = {first_setup_us};
    if (!verify_only && first_setup_us < 20000.0) {
        for (int i = 0; i < 4; ++i) {
            auto t0 = Clock::now();
            build_tables();
            auto t1 = Clock::now();
            setup_samples.push_back(elapsed_us(t0, t1));
        }
    }
    row.plan_setup_us = compute_stats(setup_samples).p50_us;

    AlignedBuffer orig_slab(static_cast<size_t>(K) * S, 64);
    AlignedBuffer rec_slab(static_cast<size_t>(R) * S, 64);
    AlignedBuffer recovered_slab(static_cast<size_t>(E) * S, 64);
    for (uint32_t i = 0; i < K; ++i) {
        fill_deterministic_bytes(
            orig_slab.data() + static_cast<size_t>(i) * S, S, kSeedPayloadBase, i);
    }

    std::vector<uint8_t*> orig_ptrs(K);
    std::vector<uint8_t*> rec_ptrs(R);
    std::vector<uint8_t*> dec_in_ptrs(K);
    std::vector<uint8_t*> dec_out_ptrs(E);
    for (uint32_t i = 0; i < K; ++i) {
        orig_ptrs[i] = orig_slab.data() + static_cast<size_t>(i) * S;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec_ptrs[r] = rec_slab.data() + static_cast<size_t>(r) * S;
    }
    for (uint32_t i = 0; i < K; ++i) {
        uint32_t src_row = surviving_rows[i];
        dec_in_ptrs[i] = (src_row < K) ? orig_ptrs[src_row] : rec_ptrs[src_row - K];
    }
    for (uint32_t e = 0; e < E; ++e) {
        dec_out_ptrs[e] = recovered_slab.data() + static_cast<size_t>(e) * S;
    }

    // Poison & verify
    std::memset(rec_slab.data(), 0x5A, rec_slab.size());
    std::memset(recovered_slab.data(), 0xA5, recovered_slab.size());
    ec_encode_data(static_cast<int>(S), static_cast<int>(K), static_cast<int>(R),
                   enc_tables.data(), orig_ptrs.data(), rec_ptrs.data());
    ec_encode_data(static_cast<int>(S), static_cast<int>(K), static_cast<int>(E),
                   dec_tables.data(), dec_in_ptrs.data(), dec_out_ptrs.data());
    auto verify_all_erased = [&](const char* phase) {
        for (uint32_t e = 0; e < E; ++e) {
            uint32_t idx = trace.erased_indices[e];
            char label[256];
            std::snprintf(label, sizeof(label), "isa-l/K=%u/R=%u/S=%u/%s/shard=%u",
                          K, R, S, phase, idx);
            verify_memcmp_or_abort(orig_ptrs[idx], dec_out_ptrs[e], S, label);
        }
    };
    verify_all_erased("preflight");

    BenchBudget budget = verify_only
        ? BenchBudget{1, 1, 1, 0.0, 0.0}
        : BenchBudget{};

    LatencyStats enc_stats = run_timed_loop([&]() {
        ec_encode_data(static_cast<int>(S), static_cast<int>(K), static_cast<int>(R),
                       enc_tables.data(), orig_ptrs.data(), rec_ptrs.data());
        do_not_optimize_ptr(rec_slab.data());
    }, budget);

    LatencyStats dec_stats = run_timed_verified_loop(
        [&]() {
            std::memset(recovered_slab.data(), 0xA5, recovered_slab.size());
        },
        [&]() {
            ec_encode_data(static_cast<int>(S), static_cast<int>(K), static_cast<int>(E),
                           dec_tables.data(), dec_in_ptrs.data(), dec_out_ptrs.data());
            do_not_optimize_ptr(recovered_slab.data());
        },
        [&]() {
            verify_all_erased("timed");
        },
        budget);

    const uint64_t payload_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    row.status = "ok";
    row.encode_us_p50 = enc_stats.p50_us;
    row.encode_us_p99 = enc_stats.p99_us;
    row.encode_gbps = payload_gbps(payload_bytes, enc_stats.p50_us);
    row.decode_us_p50 = dec_stats.p50_us;
    row.decode_us_p99 = dec_stats.p99_us;
    row.decode_gbps = payload_gbps(payload_bytes, dec_stats.p50_us);
    row.samples = std::min(enc_stats.samples, dec_stats.samples);
    row.verified = 1;
    return row;
}
#endif

} // namespace

int main(int argc, char** argv) {
    CliArgs args;
    if (!parse_args(argc, argv, args)) {
        return 2;
    }

    RowSink sink(args.out_path, args.append);

#if !SERVAL_HAS_ISAL
    std::printf(
        "=== bench_isal (SERVAL_HAS_ISAL=0: libisal not installed on host; emitting status=not_installed) ===\n");
    FixedRateRow note_row;
    note_row.codec = "isa-l";
    note_row.variant = "isal_cauchy_gf256";
    note_row.isa = "not_installed";
    note_row.threads = 1;
    note_row.scale_mode = "single_core";
    note_row.K = 0;
    note_row.R = 0;
    note_row.S = 0;
    note_row.erased_originals = 0;
    note_row.status = "not_installed";
    note_row.verified = 0;
    note_row.notes = "libisal not detected at CMake configure time (SERVAL_HAS_ISAL=0); "
                     "install libisal-dev to enable GF(2^8) K+R<=255 baseline";
    sink.emit(note_row);
    if (args.verify_only) {
        std::printf("=== bench_isal --verify-only PASSED (clean not_installed note emitted) ===\n");
    }
    return 0;
#else
    std::printf("=== bench_isal (SERVAL_HAS_ISAL=1, verify_only=%d) ===\n",
                args.verify_only ? 1 : 0);
    const std::vector<uint32_t> K_list = args.verify_only
        ? std::vector<uint32_t>{64, 1024}
        : std::vector<uint32_t>{64, 1024, 4096, 16384, 50000, 65536, 262144};
    const std::vector<uint32_t> S_list = {1408, 65536};

    for (uint32_t S : S_list) {
        for (uint32_t K : K_list) {
            for (uint32_t R : make_r_list(K)) {
                FixedRateTrace trace = generate_fixed_trace(K, R, R);
                sink.emit(run_isal_single_core(K, R, S, trace, args.verify_only));
            }
        }
    }
    if (sink.had_error() || sink.ok_verified_count() == 0) {
        std::fprintf(stderr,
            "=== bench_isal FAILED (had_error=%d, verified_ok=%d) ===\n",
            sink.had_error() ? 1 : 0, sink.ok_verified_count());
        return 1;
    }
    std::printf("=== bench_isal %s (100%% memcmp verified for supported K+R<=255, %d ok configs) ===\n",
                args.verify_only ? "--verify-only PASSED" : "COMPLETE",
                sink.ok_verified_count());
    return 0;
#endif
}
