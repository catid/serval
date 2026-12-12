#include "bench_harness.hpp"
#include "common_traces.hpp"
#include "csv_schema.hpp"

#include "cheetah.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace serval_bench;

struct VariantSpec {
    const char* name;
    CheetahCpuIsa requested_isa;
};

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
            "[cheetah] %-16s isa=%-11s mode=%-12s T=%2d K=%6u R=%6u S=%5u status=%-14s "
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

void fill_orig_slab(AlignedBuffer& slab, uint32_t K, uint32_t S) {
    slab.allocate(static_cast<size_t>(K) * static_cast<size_t>(S), 64);
    for (uint32_t i = 0; i < K; ++i) {
        fill_deterministic_bytes(
            slab.data() + static_cast<size_t>(i) * static_cast<size_t>(S),
            S,
            kSeedPayloadBase,
            i);
    }
}

std::vector<uint32_t> make_r_list(uint32_t K) {
    uint32_t r10 = fixed_rate_r_10pct(K);
    if (r10 == K) return {K};
    return {r10, K};
}

std::vector<int> supported_thread_counts(int max_phys) {
    std::vector<int> out;
    for (int t : {1, 8, 32, 64}) {
        if (t <= max_phys) out.push_back(t);
    }
    if (out.empty()) out.push_back(1);
    return out;
}

FixedRateRow run_cheetah_plan_case(
    const VariantSpec& var,
    const std::string& scale_mode,
    int threads,
    uint32_t K,
    uint32_t R,
    uint32_t S,
    const AlignedBuffer& orig_slab,
    const FixedRateTrace& trace,
    bool verify_only)
{
    FixedRateRow row;
    row.codec = "cheetah";
    row.variant = var.name;
    row.isa = cheetah_isa_name(var.requested_isa);
    row.threads = threads;
    row.scale_mode = scale_mode;
    row.K = K;
    row.R = R;
    row.S = S;
    row.erased_originals = trace.erased_originals;

    const std::vector<int> phys_cpus = discover_physical_cpus();
    bool pin_ok = false;
    if (scale_mode == "single_core") {
        pin_ok = pin_current_thread_to_cpu_checked(phys_cpus[0]);
    } else {
        pin_ok = pin_current_thread_to_cpus(phys_cpus, static_cast<size_t>(threads));
    }
#ifdef __linux__
    if (!pin_ok) {
        row.status = "error";
        row.verified = 0;
        row.notes = "pin_failed";
        return row;
    }
#else
    (void)pin_ok;
#endif

    CheetahOptions opts = cheetah_options_default();
    opts.engine = CHEETAH_ENGINE_AUTO;
    opts.num_threads = static_cast<uint32_t>(threads);
    opts.cpu_isa = var.requested_isa;
    opts.flags = 0;

    // Measure plan setup latency (cheetah_plan_create) outside hot encode/decode timing.
    CheetahPlan* plan = nullptr;
    auto p0 = Clock::now();
    CheetahResult rc = cheetah_plan_create(K, R, S, &opts, &plan);
    auto p1 = Clock::now();

    if (rc != CHEETAH_SUCCESS || !plan) {
        if (rc == CHEETAH_INVALID_COUNTS || rc == CHEETAH_UNSUPPORTED) {
            row.status = "unsupported_KR";
        } else if (rc == CHEETAH_PLATFORM_UNSUPPORTED) {
            row.status = "unsupported_isa";
        } else {
            row.status = "error";
        }
        row.notes = std::string("cheetah_plan_create failed: ") + cheetah_result_string(rc);
        return row;
    }

    double first_setup_us = elapsed_us(p0, p1);
    std::vector<double> setup_samples = {first_setup_us};
    if (!verify_only && threads == 1 && first_setup_us < 20000.0) {
        constexpr int kExtraSetupIters = 4;
        for (int i = 0; i < kExtraSetupIters; ++i) {
            cheetah_plan_destroy(plan);
            plan = nullptr;
            auto s0 = Clock::now();
            rc = cheetah_plan_create(K, R, S, &opts, &plan);
            auto s1 = Clock::now();
            if (rc != CHEETAH_SUCCESS || !plan) {
                std::fprintf(stderr, "[FATAL] cheetah_plan_create retry failed: %s\n",
                             cheetah_result_string(rc));
                std::abort();
            }
            setup_samples.push_back(elapsed_us(s0, s1));
        }
    }
    row.plan_setup_us = compute_stats(setup_samples).p50_us;
    row.isa = cheetah_isa_name(cheetah_plan_isa(plan));
    const std::string engine_detail = cheetah_plan_engine_detail(plan);
    const uint32_t actual_threads = cheetah_plan_num_threads(plan);
    if (scale_mode == "native_mt" && actual_threads != static_cast<uint32_t>(threads)) {
        std::fprintf(stderr,
            "[FATAL] cheetah native_mt requested T=%d but plan resolved plan_threads=%u "
            "(K=%u, R=%u, S=%u)\n",
            threads, actual_threads, K, R, S);
        std::abort();
    }

    const size_t ws_required = cheetah_plan_workspace_bytes(plan, S);
    AlignedBuffer workspace(std::max<size_t>(ws_required, 64), 64);
    AlignedBuffer rec_slab(static_cast<size_t>(R) * static_cast<size_t>(S), 64);
    AlignedBuffer recovered_slab(
        static_cast<size_t>(trace.erased_originals) * static_cast<size_t>(S), 64);

    std::vector<const void*> orig_ptrs(K);
    std::vector<void*> rec_ptrs(R);
    std::vector<const void*> dec_orig_ptrs(K);
    std::vector<const void*> dec_rec_ptrs(R);
    std::vector<void*> recovered_ptrs(K, nullptr);

    for (uint32_t i = 0; i < K; ++i) {
        const uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * static_cast<size_t>(S);
        orig_ptrs[i] = p;
        dec_orig_ptrs[i] = trace.original_present[i] ? p : nullptr;
    }
    for (uint32_t r = 0; r < R; ++r) {
        uint8_t* p = rec_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(S);
        rec_ptrs[r] = p;
        dec_rec_ptrs[r] = p;
    }
    for (size_t e = 0; e < trace.erased_indices.size(); ++e) {
        uint32_t idx = trace.erased_indices[e];
        recovered_ptrs[idx] = recovered_slab.data() + e * static_cast<size_t>(S);
    }

    // 1. Pre-timing correctness & memcmp gate (poison output buffers first!)
    std::memset(rec_slab.data(), 0x5A, rec_slab.size());
    std::memset(recovered_slab.data(), 0xA5, recovered_slab.size());

    rc = cheetah_plan_encode(
        plan, S, orig_ptrs.data(), rec_ptrs.data(), workspace.data(), workspace.size());
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "[FATAL] cheetah_plan_encode failed (%s, K=%u, R=%u, S=%u, T=%d): %s\n",
                     var.name, K, R, S, threads, cheetah_result_string(rc));
        std::abort();
    }

    rc = cheetah_plan_decode(
        plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
        recovered_ptrs.data(), workspace.data(), workspace.size());
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "[FATAL] cheetah_plan_decode failed (%s, K=%u, R=%u, S=%u, T=%d): %s\n",
                     var.name, K, R, S, threads, cheetah_result_string(rc));
        std::abort();
    }

    auto verify_all_erased = [&](const char* phase) {
        for (uint32_t idx : trace.erased_indices) {
            char label[256];
            std::snprintf(
                label, sizeof(label),
                "cheetah/%s/%s/T=%d/K=%u/R=%u/S=%u/%s/shard=%u",
                var.name, scale_mode.c_str(), threads, K, R, S, phase, idx);
            verify_memcmp_or_abort(orig_ptrs[idx], recovered_ptrs[idx], S, label);
        }
    };
    verify_all_erased("preflight");

    // 2. Steady-state encode & decode timing
    BenchBudget budget;
    if (verify_only) {
        budget.warmup_iters = 1;
        budget.min_samples = 1;
        budget.max_samples = 1;
        budget.target_total_ms = 0.0;
        budget.max_total_ms = 0.0;
    }

    LatencyStats enc_stats = run_timed_loop([&]() {
        CheetahResult r = cheetah_plan_encode(
            plan, S, orig_ptrs.data(), rec_ptrs.data(), workspace.data(), workspace.size());
        if (r != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "[FATAL] cheetah_plan_encode timed error: %s\n",
                         cheetah_result_string(r));
            std::abort();
        }
        do_not_optimize_ptr(rec_slab.data());
    }, budget);

    LatencyStats dec_stats = run_timed_verified_loop(
        [&]() {
            std::memset(recovered_slab.data(), 0xA5, recovered_slab.size());
        },
        [&]() {
            CheetahResult r = cheetah_plan_decode(
                plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                recovered_ptrs.data(), workspace.data(), workspace.size());
            if (r != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "[FATAL] cheetah_plan_decode timed error: %s\n",
                             cheetah_result_string(r));
                std::abort();
            }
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

    std::ostringstream notes;
    notes << "engine=" << engine_detail
          << ";plan_threads=" << actual_threads
          << ";ws_bytes=" << ws_required
          << ";enc_samples=" << enc_stats.samples
          << ";dec_samples=" << dec_stats.samples;
    row.notes = notes.str();

    cheetah_plan_destroy(plan);
    return row;
}

FixedRateRow run_cheetah_multi_stream(
    const VariantSpec& var,
    int threads,
    int max_phys_cores,
    uint32_t K,
    uint32_t R,
    uint32_t S,
    const AlignedBuffer& master_orig_slab,
    const FixedRateTrace& trace,
    bool verify_only)
{
    FixedRateRow row;
    row.codec = "cheetah";
    row.variant = var.name;
    row.isa = cheetah_isa_name(var.requested_isa);
    row.threads = threads;
    row.scale_mode = "multi_stream";
    row.K = K;
    row.R = R;
    row.S = S;
    row.erased_originals = trace.erased_originals;

    // Ensure main thread has full discovered physical affinity before spawning workers.
    const std::vector<int> phys_cpus = discover_physical_cpus();
    (void)max_phys_cores;
    (void)pin_current_thread_to_cpus(phys_cpus, phys_cpus.size());

    // Quick probe on main thread to verify (K, R, ISA) is supported before launching T workers.
    {
        CheetahOptions probe_opts = cheetah_options_default();
        probe_opts.engine = CHEETAH_ENGINE_AUTO;
        probe_opts.num_threads = 1;
        probe_opts.cpu_isa = var.requested_isa;
        CheetahPlan* probe_plan = nullptr;
        CheetahResult prc = cheetah_plan_create(K, R, S, &probe_opts, &probe_plan);
        if (prc != CHEETAH_SUCCESS || !probe_plan) {
            if (prc == CHEETAH_INVALID_COUNTS || prc == CHEETAH_UNSUPPORTED) {
                row.status = "unsupported_KR";
            } else if (prc == CHEETAH_PLATFORM_UNSUPPORTED) {
                row.status = "unsupported_isa";
            } else {
                row.status = "error";
            }
            row.notes = std::string("cheetah_plan_create failed: ") + cheetah_result_string(prc);
            return row;
        }
        row.isa = cheetah_isa_name(cheetah_plan_isa(probe_plan));
        cheetah_plan_destroy(probe_plan);
    }

    const BenchBudget budget = verify_only
        ? BenchBudget{1, 1, 1, 0.0, 0.0}
        : BenchBudget{};

    SpinBarrier barrier(threads);
    std::vector<double> setup_us_per_thread(static_cast<size_t>(threads), 0.0);
    std::string engine_detail_t0;
    size_t ws_bytes_t0 = 0;

    // Shared loop parameters controlled by tid == 0 between barriers.
    int enc_inner_reps = 1;
    int enc_warmups = 1;
    int enc_min_samples = 1;
    int enc_max_samples = 1;
    int dec_inner_reps = 1;
    int dec_warmups = 1;
    int dec_min_samples = 1;
    int dec_max_samples = 1;
    bool shared_stop = false;

    std::vector<double> enc_samples;
    std::vector<double> dec_samples;

    auto choose_epoch_params = [&](double probe_us, int& inner_reps, int& warmups,
                                   int& min_s, int& max_s) {
        if (verify_only) {
            inner_reps = 1;
            warmups = 1;
            min_s = 1;
            max_s = 1;
            return;
        }
        // Keep each barrier epoch >= ~2 ms so 64-core SpinBarrier overhead stays < 0.2%.
        inner_reps = std::clamp(
            static_cast<int>(std::ceil(2000.0 / std::max(probe_us, 0.5))),
            1, 512);
        double epoch_ms = (probe_us * static_cast<double>(inner_reps)) * 1e-3;
        warmups = (epoch_ms < 50.0) ? (budget.warmup_iters - 1)
                : (epoch_ms < 500.0 ? 1 : 0);
        warmups = std::max(warmups, 1);
        min_s = budget.min_samples;
        if (epoch_ms > 1000.0) min_s = 3;
        else if (epoch_ms > 200.0) min_s = 5;
        else if (epoch_ms < 5.0) min_s = std::max(min_s, 31);
        max_s = budget.max_samples;
    };

    const bool private_orig =
        (static_cast<uint64_t>(threads) * static_cast<uint64_t>(K) * static_cast<uint64_t>(S))
        <= (4ULL << 30);

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    std::atomic<int> pinned_ok{0};

    for (int tid = 0; tid < threads; ++tid) {
        workers.emplace_back([&, tid]() {
            if (pin_current_thread_to_cpu_checked(
                    phys_cpus[static_cast<size_t>(tid) % phys_cpus.size()])) {
                pinned_ok.fetch_add(1, std::memory_order_relaxed);
            }

            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_AUTO;
            opts.num_threads = 1;
            opts.cpu_isa = var.requested_isa;
            opts.flags = 0;

            CheetahPlan* plan = nullptr;
            auto s0 = Clock::now();
            CheetahResult rc = cheetah_plan_create(K, R, S, &opts, &plan);
            auto s1 = Clock::now();
            if (rc != CHEETAH_SUCCESS || !plan) {
                std::fprintf(stderr, "[FATAL] multi_stream cheetah_plan_create tid=%d failed: %s\n",
                             tid, cheetah_result_string(rc));
                std::abort();
            }
            setup_us_per_thread[static_cast<size_t>(tid)] = elapsed_us(s0, s1);
            if (tid == 0) {
                engine_detail_t0 = cheetah_plan_engine_detail(plan);
                ws_bytes_t0 = cheetah_plan_workspace_bytes(plan, S);
            }

            const size_t ws_req = cheetah_plan_workspace_bytes(plan, S);
            AlignedBuffer workspace(std::max<size_t>(ws_req, 64), 64);
            AlignedBuffer local_orig_slab;
            const uint8_t* orig_base = master_orig_slab.data();
            if (private_orig) {
                local_orig_slab.allocate(master_orig_slab.size(), 64);
                std::memcpy(local_orig_slab.data(), master_orig_slab.data(), master_orig_slab.size());
                orig_base = local_orig_slab.data();
            }
            AlignedBuffer rec_slab(static_cast<size_t>(R) * static_cast<size_t>(S), 64);
            AlignedBuffer recovered_slab(
                static_cast<size_t>(trace.erased_originals) * static_cast<size_t>(S), 64);

            std::vector<const void*> orig_ptrs(K);
            std::vector<void*> rec_ptrs(R);
            std::vector<const void*> dec_orig_ptrs(K);
            std::vector<const void*> dec_rec_ptrs(R);
            std::vector<void*> recovered_ptrs(K, nullptr);

            for (uint32_t i = 0; i < K; ++i) {
                const uint8_t* p = orig_base + static_cast<size_t>(i) * static_cast<size_t>(S);
                orig_ptrs[i] = p;
                dec_orig_ptrs[i] = trace.original_present[i] ? p : nullptr;
            }
            for (uint32_t r = 0; r < R; ++r) {
                uint8_t* p = rec_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(S);
                rec_ptrs[r] = p;
                dec_rec_ptrs[r] = p;
            }
            for (size_t e = 0; e < trace.erased_indices.size(); ++e) {
                uint32_t idx = trace.erased_indices[e];
                recovered_ptrs[idx] = recovered_slab.data() + e * static_cast<size_t>(S);
            }

            // Pre-timing poisoned correctness gate on EVERY stream!
            std::memset(rec_slab.data(), 0x5A, rec_slab.size());
            std::memset(recovered_slab.data(), 0xA5, recovered_slab.size());
            rc = cheetah_plan_encode(
                plan, S, orig_ptrs.data(), rec_ptrs.data(), workspace.data(), workspace.size());
            if (rc != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "[FATAL] multi_stream encode preflight tid=%d: %s\n",
                             tid, cheetah_result_string(rc));
                std::abort();
            }
            rc = cheetah_plan_decode(
                plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                recovered_ptrs.data(), workspace.data(), workspace.size());
            if (rc != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "[FATAL] multi_stream decode preflight tid=%d: %s\n",
                             tid, cheetah_result_string(rc));
                std::abort();
            }
            auto verify_all_erased_tid = [&](const char* phase) {
                for (uint32_t idx : trace.erased_indices) {
                    char label[256];
                    std::snprintf(
                        label, sizeof(label),
                        "cheetah/%s/multi_stream/T=%d/tid=%d/K=%u/R=%u/S=%u/%s/shard=%u",
                        var.name, threads, tid, K, R, S, phase, idx);
                    verify_memcmp_or_abort(orig_ptrs[idx], recovered_ptrs[idx], S, label);
                }
            };
            verify_all_erased_tid("preflight");

            // --- ENCODE PROBE (barrier-returned timestamps, A-02) ---
            {
                const auto t0 = barrier.arrive_and_wait();
                rc = cheetah_plan_encode(
                    plan, S, orig_ptrs.data(), rec_ptrs.data(), workspace.data(), workspace.size());
                if (rc != CHEETAH_SUCCESS) std::abort();
                do_not_optimize_ptr(rec_slab.data());
                const auto t1 = barrier.arrive_and_wait();
                if (tid == 0) {
                    double probe_us = elapsed_us(t0, t1);
                    choose_epoch_params(probe_us, enc_inner_reps, enc_warmups,
                                        enc_min_samples, enc_max_samples);
                    shared_stop = false;
                }
                barrier.arrive_and_wait();
            }

            // --- ENCODE WARMUP ---
            for (int w = 0; w < enc_warmups; ++w) {
                barrier.arrive_and_wait();
                for (int r = 0; r < enc_inner_reps; ++r) {
                    rc = cheetah_plan_encode(
                        plan, S, orig_ptrs.data(), rec_ptrs.data(),
                        workspace.data(), workspace.size());
                    if (rc != CHEETAH_SUCCESS) std::abort();
                    do_not_optimize_ptr(rec_slab.data());
                }
                barrier.arrive_and_wait();
            }

            // --- ENCODE TIMED LOOP (barrier-returned timestamps, A-02) ---
            double enc_accum_ms = 0.0;
            for (int iter = 0; iter < enc_max_samples; ++iter) {
                const auto t0 = barrier.arrive_and_wait();
                for (int r = 0; r < enc_inner_reps; ++r) {
                    rc = cheetah_plan_encode(
                        plan, S, orig_ptrs.data(), rec_ptrs.data(),
                        workspace.data(), workspace.size());
                    if (rc != CHEETAH_SUCCESS) std::abort();
                    do_not_optimize_ptr(rec_slab.data());
                }
                const auto t1 = barrier.arrive_and_wait();
                if (tid == 0) {
                    double epoch_us = elapsed_us(t0, t1);
                    enc_samples.push_back(epoch_us / static_cast<double>(enc_inner_reps));
                    enc_accum_ms += epoch_us * 1e-3;
                    if (verify_only ||
                        (iter + 1 >= enc_min_samples && enc_accum_ms >= budget.target_total_ms) ||
                        (iter + 1 >= 3 && enc_accum_ms >= budget.max_total_ms)) {
                        shared_stop = true;
                    }
                }
                barrier.arrive_and_wait();
                if (shared_stop) break;
            }

            // --- DECODE PROBE (pre-poison + barrier-returned timestamps + post-timer memcmp) ---
            {
                std::memset(recovered_slab.data(), 0xA5, recovered_slab.size());
                const auto t0 = barrier.arrive_and_wait();
                rc = cheetah_plan_decode(
                    plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                    recovered_ptrs.data(), workspace.data(), workspace.size());
                if (rc != CHEETAH_SUCCESS) std::abort();
                do_not_optimize_ptr(recovered_slab.data());
                const auto t1 = barrier.arrive_and_wait();
                verify_all_erased_tid("probe");
                if (tid == 0) {
                    double probe_us = elapsed_us(t0, t1);
                    choose_epoch_params(probe_us, dec_inner_reps, dec_warmups,
                                        dec_min_samples, dec_max_samples);
                    shared_stop = false;
                }
                barrier.arrive_and_wait();
            }

            // --- DECODE WARMUP ---
            for (int w = 0; w < dec_warmups; ++w) {
                std::memset(recovered_slab.data(), 0xA5, recovered_slab.size());
                barrier.arrive_and_wait();
                for (int r = 0; r < dec_inner_reps; ++r) {
                    rc = cheetah_plan_decode(
                        plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                        recovered_ptrs.data(), workspace.data(), workspace.size());
                    if (rc != CHEETAH_SUCCESS) std::abort();
                    do_not_optimize_ptr(recovered_slab.data());
                }
                barrier.arrive_and_wait();
                verify_all_erased_tid("warmup");
            }

            // --- DECODE TIMED LOOP (pre-poison + barrier timestamps + per-epoch memcmp) ---
            double dec_accum_ms = 0.0;
            for (int iter = 0; iter < dec_max_samples; ++iter) {
                std::memset(recovered_slab.data(), 0xA5, recovered_slab.size());
                const auto t0 = barrier.arrive_and_wait();
                for (int r = 0; r < dec_inner_reps; ++r) {
                    rc = cheetah_plan_decode(
                        plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                        recovered_ptrs.data(), workspace.data(), workspace.size());
                    if (rc != CHEETAH_SUCCESS) std::abort();
                    do_not_optimize_ptr(recovered_slab.data());
                }
                const auto t1 = barrier.arrive_and_wait();
                verify_all_erased_tid("timed");
                if (tid == 0) {
                    double epoch_us = elapsed_us(t0, t1);
                    dec_samples.push_back(epoch_us / static_cast<double>(dec_inner_reps));
                    dec_accum_ms += epoch_us * 1e-3;
                    if (verify_only ||
                        (iter + 1 >= dec_min_samples && dec_accum_ms >= budget.target_total_ms) ||
                        (iter + 1 >= 3 && dec_accum_ms >= budget.max_total_ms)) {
                        shared_stop = true;
                    }
                }
                barrier.arrive_and_wait();
                if (shared_stop) break;
            }

            cheetah_plan_destroy(plan);
        });
    }

    for (auto& w : workers) {
        w.join();
    }

#ifdef __linux__
    if (pinned_ok.load(std::memory_order_relaxed) != threads) {
        row.status = "error";
        row.verified = 0;
        row.notes = "pin_failed=" + std::to_string(threads - pinned_ok.load(std::memory_order_relaxed)) +
                    "/" + std::to_string(threads);
        return row;
    }
#endif

    LatencyStats enc_stats = compute_stats(std::move(enc_samples));
    LatencyStats dec_stats = compute_stats(std::move(dec_samples));
    const uint64_t agg_payload_bytes =
        static_cast<uint64_t>(threads) * static_cast<uint64_t>(K) * static_cast<uint64_t>(S);

    row.status = "ok";
    row.plan_setup_us = compute_stats(setup_us_per_thread).p50_us;
    row.encode_us_p50 = enc_stats.p50_us;
    row.encode_us_p99 = enc_stats.p99_us;
    row.encode_gbps = payload_gbps(agg_payload_bytes, enc_stats.p50_us);
    row.decode_us_p50 = dec_stats.p50_us;
    row.decode_us_p99 = dec_stats.p99_us;
    row.decode_gbps = payload_gbps(agg_payload_bytes, dec_stats.p50_us);
    row.samples = std::min(enc_stats.samples, dec_stats.samples);
    row.verified = 1;

    std::ostringstream notes;
    notes << "engine=" << engine_detail_t0
          << ";ws_bytes=" << ws_bytes_t0
          << ";enc_inner_reps=" << enc_inner_reps
          << ";dec_inner_reps=" << dec_inner_reps
          << ";enc_samples=" << enc_stats.samples
          << ";dec_samples=" << dec_stats.samples
          << ";orig=" << (private_orig ? "private" : "shared_ro");
    row.notes = notes.str();
    return row;
}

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

} // namespace

int main(int argc, char** argv) {
    CliArgs args;
    if (!parse_args(argc, argv, args)) {
        return 2;
    }

    // Pre-initialize Cheetah outside all timing, and warm up Cheetah's process-wide
    // cached_topology() BEFORE any single-core CPU pinning so native_mt plans see all
    // physical cores when affinity is later set to 0..T-1.
    CheetahResult init_rc = cheetah_init();
    if (init_rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "[FATAL] cheetah_init() failed: %s\n",
                     cheetah_result_string(init_rc));
        return 1;
    }

    const std::vector<int> phys_cpus = discover_physical_cpus();
    const int max_phys = static_cast<int>(phys_cpus.size());
    (void)pin_current_thread_to_cpus(phys_cpus, phys_cpus.size());
    {
        CheetahOptions warm_opts = cheetah_options_default();
        warm_opts.engine = CHEETAH_ENGINE_AUTO;
        warm_opts.num_threads = 1;
        warm_opts.cpu_isa = CHEETAH_ISA_AUTO;
        CheetahPlan* warm_plan = nullptr;
        CheetahResult warm_rc = cheetah_plan_create(2, 1, 64, &warm_opts, &warm_plan);
        if (warm_rc != CHEETAH_SUCCESS || !warm_plan) {
            std::fprintf(stderr, "[FATAL] Cheetah topology warmup plan_create failed: %s\n",
                         cheetah_result_string(warm_rc));
            return 1;
        }
        cheetah_plan_destroy(warm_plan);
    }
    std::printf(
        "=== bench_cheetah (detected_isa=%s, physical_cores=%d, verify_only=%d) ===\n",
        cheetah_isa_name(cheetah_detected_isa()),
        max_phys,
        args.verify_only ? 1 : 0);
    std::fflush(stdout);

    RowSink sink(args.out_path, args.append);

    const std::vector<VariantSpec> single_core_variants = {
        {"auto_avx512_gfni", CHEETAH_ISA_AUTO},
        {"avx2_gfni",        CHEETAH_ISA_AVX2_GFNI},
        {"avx2",             CHEETAH_ISA_AVX2},
    };
    const std::vector<VariantSpec> mt_variants = {
        {"auto_avx512_gfni", CHEETAH_ISA_AUTO},
        {"avx2_gfni",        CHEETAH_ISA_AVX2_GFNI},
    };

    if (args.verify_only) {
        // Fast correctness gate (<5s): all 3 ISAs + Direct/GF256 + GF16 Tower-LCH +
        // GF32 PhiLCH32 + native_mt + multi_stream, 100% memcmp verified!
        struct VerifyCase {
            uint32_t K;
            std::vector<uint32_t> R_list;
            std::vector<uint32_t> S_list;
            bool all_three_isas;
        };
        const std::vector<VerifyCase> cases = {
            {64,    {fixed_rate_r_10pct(64), 64},     {1408, 65536}, true},
            {1024,  {fixed_rate_r_10pct(1024), 1024}, {1408, 65536}, true},
            {4096,  {fixed_rate_r_10pct(4096), 4096}, {1408},        true},
            {65536, {fixed_rate_r_10pct(65536)},      {1408},        false}, // PhiLCH32 GF(2^32)
        };

        for (const auto& vc : cases) {
            for (uint32_t S : vc.S_list) {
                AlignedBuffer orig_slab;
                fill_orig_slab(orig_slab, vc.K, S);
                for (uint32_t R : vc.R_list) {
                    FixedRateTrace trace = generate_fixed_trace(vc.K, R, R);
                    const auto& vars = vc.all_three_isas ? single_core_variants : mt_variants;
                    for (const auto& var : vars) {
                        sink.emit(run_cheetah_plan_case(
                            var, "single_core", 1, vc.K, R, S, orig_slab, trace, true));
                    }
                }
            }
        }

        const int mt_t = std::min(8, max_phys);
        // Verify native_mt (S=65536)
        {
            AlignedBuffer orig_slab;
            fill_orig_slab(orig_slab, 1024, 65536);
            for (uint32_t R : make_r_list(1024)) {
                FixedRateTrace trace = generate_fixed_trace(1024, R, R);
                for (const auto& var : mt_variants) {
                    sink.emit(run_cheetah_plan_case(
                        var, "native_mt", mt_t, 1024, R, 65536, orig_slab, trace, true));
                }
            }
        }
        // Verify multi_stream (S=1408)
        for (uint32_t K : {64u, 1024u}) {
            AlignedBuffer orig_slab;
            fill_orig_slab(orig_slab, K, 1408);
            uint32_t R = fixed_rate_r_10pct(K);
            FixedRateTrace trace = generate_fixed_trace(K, R, R);
            for (const auto& var : mt_variants) {
                sink.emit(run_cheetah_multi_stream(
                    var, mt_t, max_phys, K, R, 1408, orig_slab, trace, true));
            }
        }

        if (sink.had_error() || sink.ok_verified_count() == 0) {
            std::fprintf(stderr,
                "=== bench_cheetah --verify-only FAILED (had_error=%d, verified_ok=%d) ===\n",
                sink.had_error() ? 1 : 0, sink.ok_verified_count());
            return 1;
        }
        std::printf("=== bench_cheetah --verify-only PASSED (100%% memcmp verified, %d ok configs) ===\n",
                    sink.ok_verified_count());
        return 0;
    }

    // =========================================================================
    // FULL BENCHMARK MATRIX
    // =========================================================================
    // 1. Single-core ceiling matrix on pinned CPU 0 across all 3 ISA variants
    const std::vector<uint32_t> sc_K_list = {64, 1024, 4096, 16384, 50000, 65536, 262144};
    const std::vector<uint32_t> sc_S_list = {1408, 65536};

    for (uint32_t S : sc_S_list) {
        for (uint32_t K : sc_K_list) {
            AlignedBuffer orig_slab;
            fill_orig_slab(orig_slab, K, S);
            for (uint32_t R : make_r_list(K)) {
                FixedRateTrace trace = generate_fixed_trace(K, R, R);
                for (const auto& var : single_core_variants) {
                    sink.emit(run_cheetah_plan_case(
                        var, "single_core", 1, K, R, S, orig_slab, trace, false));
                }
            }
        }
    }

    const std::vector<int> thread_counts = supported_thread_counts(max_phys);

    // 2. Multi-core scaling: native_mt on S = 65536
    const std::vector<uint32_t> mt_K_list = {1024, 4096, 16384, 65536};
    for (uint32_t K : mt_K_list) {
        AlignedBuffer orig_slab;
        fill_orig_slab(orig_slab, K, 65536);
        for (uint32_t R : make_r_list(K)) {
            FixedRateTrace trace = generate_fixed_trace(K, R, R);
            for (const auto& var : mt_variants) {
                for (int T : thread_counts) {
                    sink.emit(run_cheetah_plan_case(
                        var, "native_mt", T, K, R, 65536, orig_slab, trace, false));
                }
            }
        }
    }

    // 3. Multi-core scaling: multi_stream on S = 1408
    const std::vector<uint32_t> ms_K_list = {64, 1024, 4096};
    for (uint32_t K : ms_K_list) {
        AlignedBuffer orig_slab;
        fill_orig_slab(orig_slab, K, 1408);
        for (uint32_t R : make_r_list(K)) {
            FixedRateTrace trace = generate_fixed_trace(K, R, R);
            for (const auto& var : mt_variants) {
                for (int T : thread_counts) {
                    sink.emit(run_cheetah_multi_stream(
                        var, T, max_phys, K, R, 1408, orig_slab, trace, false));
                }
            }
        }
    }

    if (sink.had_error() || sink.ok_verified_count() == 0) {
        std::fprintf(stderr,
            "=== bench_cheetah FAILED (had_error=%d, verified_ok=%d) ===\n",
            sink.had_error() ? 1 : 0, sink.ok_verified_count());
        return 1;
    }
    std::printf("=== bench_cheetah COMPLETE (100%% memcmp verified, %d ok configs) ===\n",
                sink.ok_verified_count());
    return 0;
}
