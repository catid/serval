#include "bench_harness.hpp"
#include "common_traces.hpp"
#include "csv_schema.hpp"

#include "leopard2.h"

#ifdef _OPENMP
#include <omp.h>
#endif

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
    leo2_backend requested_backend;
};

struct CliArgs {
    std::string out_path;
    bool append = false;
    bool verify_only = false;
};

inline void force_openmp_single_thread() {
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
}

const char* leo2_backend_name(leo2_backend b) {
    switch (b) {
        case LEO2_BACKEND_AUTO:   return "AUTO";
        case LEO2_BACKEND_SCALAR: return "SCALAR";
        case LEO2_BACKEND_SSSE3:  return "SSSE3";
        case LEO2_BACKEND_AVX2:   return "AVX2";
        case LEO2_BACKEND_NEON:   return "NEON";
        case LEO2_BACKEND_AVX512: return "AVX512";
        case LEO2_BACKEND_GFNI:   return "AVX2_GFNI";
        default:                  return "UNKNOWN";
    }
}

const char* leo2_profile_name(leo2_profile p) {
    switch (p) {
        case LEO2_PROFILE_AUTO:                   return "AUTO";
        case LEO2_PROFILE_LEGACY_HIGH_V1:         return "LEGACY_HIGH_V1";
        case LEO2_PROFILE_LOW_V1:                 return "LOW_V1";
        case LEO2_PROFILE_EXACT_EXPERIMENTAL_V1:  return "EXACT_EXP_V1";
        default:                                  return "UNKNOWN";
    }
}

const char* leo2_field_name(leo2_field f) {
    switch (f) {
        case LEO2_FIELD_AUTO: return "AUTO";
        case LEO2_FIELD_GF8:  return "GF8";
        case LEO2_FIELD_GF16: return "GF16";
        default:              return "UNKNOWN";
    }
}

std::string format_isa_label(leo2_backend requested, const leo2_context* ctx) {
    if (!ctx) return leo2_backend_name(requested);
    leo2_backend resolved = leo2_context_backend(ctx);
    if (requested == LEO2_BACKEND_AUTO) {
        return std::string("AUTO_") + leo2_backend_name(resolved);
    }
    return leo2_backend_name(resolved);
}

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
            "[leopard] %-11s isa=%-10s mode=%-12s T=%2d K=%6u R=%6u S=%5u status=%-14s "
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

void ensure_orig_slab_filled(AlignedBuffer& slab, uint32_t K, uint32_t S) {
    const size_t needed = static_cast<size_t>(K) * static_cast<size_t>(S);
    if (slab.size() == needed && slab.data() != nullptr) return;
    slab.allocate(needed, 64);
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

leo2_result create_single_thread_context(leo2_backend backend, leo2_context** ctx_out) {
    leo2_context_options opts;
    std::memset(&opts, 0, sizeof(opts));
    opts.struct_size = sizeof(opts);
    opts.backend = static_cast<uint32_t>(backend);
    opts.thread_count = 1;
    opts.reserved = 0;
    return leo2_context_create(&opts, ctx_out);
}

FixedRateRow run_leopard_single_core(
    const VariantSpec& var,
    leo2_context* ctx,
    leo2_result ctx_rc,
    uint32_t K,
    uint32_t R,
    uint32_t S,
    AlignedBuffer& orig_slab,
    const FixedRateTrace& trace,
    bool verify_only)
{
    FixedRateRow row;
    row.codec = "leopard2";
    row.variant = var.name;
    row.isa = format_isa_label(var.requested_backend, ctx);
    row.threads = 1;
    row.scale_mode = "single_core";
    row.K = K;
    row.R = R;
    row.S = S;
    row.erased_originals = trace.erased_originals;

    if (!ctx) {
        row.status = (ctx_rc == LEO2_UNSUPPORTED) ? "unsupported_isa" : "error";
        row.notes = std::string("leo2_context_create failed: ") + leo2_result_string(ctx_rc);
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
    force_openmp_single_thread();

    // 1. Measure leo2_codec_create latency (also authoritatively detects unsupported (K, R)
    //    BEFORE allocating large shard slabs!).
    leo2_codec* codec = nullptr;
    auto c0 = Clock::now();
    leo2_result rc = leo2_codec_create(
        ctx, K, R, LEO2_PROFILE_AUTO, LEO2_FIELD_AUTO, nullptr, &codec);
    auto c1 = Clock::now();

    if (rc != LEO2_SUCCESS || !codec) {
        if (rc == LEO2_INVALID_COUNTS || rc == LEO2_UNSUPPORTED) {
            row.status = "unsupported_KR";
        } else {
            row.status = "error";
        }
        row.notes = std::string("leo2_codec_create: ") + leo2_result_string(rc);
        return row;
    }

    double first_codec_us = elapsed_us(c0, c1);
    std::vector<double> codec_setup_samples = {first_codec_us};
    if (!verify_only && first_codec_us < 20000.0) {
        for (int i = 0; i < 4; ++i) {
            leo2_codec_destroy(codec);
            codec = nullptr;
            auto s0 = Clock::now();
            rc = leo2_codec_create(
                ctx, K, R, LEO2_PROFILE_AUTO, LEO2_FIELD_AUTO, nullptr, &codec);
            auto s1 = Clock::now();
            if (rc != LEO2_SUCCESS || !codec) {
                std::fprintf(stderr, "[FATAL] leo2_codec_create retry failed: %s\n",
                             leo2_result_string(rc));
                std::abort();
            }
            codec_setup_samples.push_back(elapsed_us(s0, s1));
        }
    }
    double codec_setup_us = compute_stats(codec_setup_samples).p50_us;

    // 2. Measure leo2_decode_plan_create latency
    leo2_decode_plan* plan = nullptr;
    auto d0 = Clock::now();
    rc = leo2_decode_plan_create(
        codec, trace.original_present.data(), trace.recovery_present.data(), &plan);
    auto d1 = Clock::now();

    if (rc != LEO2_SUCCESS || !plan) {
        row.status = (rc == LEO2_UNSUPPORTED || rc == LEO2_INVALID_COUNTS)
            ? "unsupported_KR" : "error";
        row.notes = std::string("leo2_decode_plan_create: ") + leo2_result_string(rc);
        leo2_codec_destroy(codec);
        return row;
    }

    double first_plan_us = elapsed_us(d0, d1);
    std::vector<double> plan_setup_samples = {first_plan_us};
    if (!verify_only && first_plan_us < 20000.0) {
        for (int i = 0; i < 4; ++i) {
            leo2_decode_plan_destroy(plan);
            plan = nullptr;
            auto s0 = Clock::now();
            rc = leo2_decode_plan_create(
                codec, trace.original_present.data(), trace.recovery_present.data(), &plan);
            auto s1 = Clock::now();
            if (rc != LEO2_SUCCESS || !plan) {
                std::fprintf(stderr, "[FATAL] leo2_decode_plan_create retry failed: %s\n",
                             leo2_result_string(rc));
                std::abort();
            }
            plan_setup_samples.push_back(elapsed_us(s0, s1));
        }
    }
    double dec_plan_setup_us = compute_stats(plan_setup_samples).p50_us;
    row.plan_setup_us = codec_setup_us + dec_plan_setup_us;

    // 3. Query scratch requirements & allocate 64B-aligned buffers outside timing
    size_t enc_scratch_bytes = 0;
    size_t dec_plan_scratch_bytes = 0;
    size_t dec_oneshot_scratch_bytes = 0;
    rc = leo2_encode_scratch_size(codec, S, &enc_scratch_bytes);
    if (rc != LEO2_SUCCESS) {
        row.status = (rc == LEO2_UNSUPPORTED) ? "unsupported_S" : "error";
        row.notes = std::string("leo2_encode_scratch_size: ") + leo2_result_string(rc);
        leo2_decode_plan_destroy(plan);
        leo2_codec_destroy(codec);
        return row;
    }
    rc = leo2_decode_plan_scratch_size(plan, S, &dec_plan_scratch_bytes);
    if (rc != LEO2_SUCCESS) {
        row.status = (rc == LEO2_UNSUPPORTED) ? "unsupported_S" : "error";
        row.notes = std::string("leo2_decode_plan_scratch_size: ") + leo2_result_string(rc);
        leo2_decode_plan_destroy(plan);
        leo2_codec_destroy(codec);
        return row;
    }
    rc = leo2_decode_scratch_size(codec, S, &dec_oneshot_scratch_bytes);
    if (rc != LEO2_SUCCESS) {
        dec_oneshot_scratch_bytes = dec_plan_scratch_bytes;
    }

    ensure_orig_slab_filled(orig_slab, K, S);

    const size_t scratch_align = std::max<size_t>(64, leo2_scratch_alignment());
    const size_t scratch_bytes = std::max({
        enc_scratch_bytes, dec_plan_scratch_bytes, dec_oneshot_scratch_bytes, size_t(64)});
    AlignedBuffer scratch(scratch_bytes, scratch_align);
    AlignedBuffer rec_slab(static_cast<size_t>(R) * static_cast<size_t>(S), 64);
    AlignedBuffer restored_slab(
        static_cast<size_t>(trace.erased_originals) * static_cast<size_t>(S), 64);

    std::vector<const void*> orig_ptrs(K);
    std::vector<void*> rec_ptrs(R);
    std::vector<const void*> dec_orig_ptrs(K);
    std::vector<const void*> dec_rec_ptrs(R);
    std::vector<void*> restored_ptrs(K, nullptr);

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
        restored_ptrs[idx] = restored_slab.data() + e * static_cast<size_t>(S);
    }

    auto verify_all_erased = [&](const char* phase) {
        for (uint32_t idx : trace.erased_indices) {
            char label[256];
            std::snprintf(
                label, sizeof(label),
                "leopard2/%s/single_core/K=%u/R=%u/S=%u/%s/shard=%u",
                var.name, K, R, S, phase, idx);
            verify_memcmp_or_abort(orig_ptrs[idx], restored_ptrs[idx], S, label);
        }
    };

    // 4. Pre-timing poisoned correctness gate
    std::memset(rec_slab.data(), 0x5A, rec_slab.size());
    std::memset(restored_slab.data(), 0xA5, restored_slab.size());

    rc = leo2_encode(codec, S, orig_ptrs.data(), rec_ptrs.data(), scratch.data(), scratch.size());
    if (rc != LEO2_SUCCESS) {
        if (rc == LEO2_UNSUPPORTED) {
            row.status = "unsupported_KR";
            row.notes = std::string("leo2_encode: ") + leo2_result_string(rc);
            leo2_decode_plan_destroy(plan);
            leo2_codec_destroy(codec);
            return row;
        }
        std::fprintf(stderr, "[FATAL] leo2_encode failed (%s, K=%u, R=%u, S=%u): %s\n",
                     var.name, K, R, S, leo2_result_string(rc));
        std::abort();
    }

    rc = leo2_decode_plan_execute(
        plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
        restored_ptrs.data(), scratch.data(), scratch.size());
    if (rc != LEO2_SUCCESS) {
        std::fprintf(stderr, "[FATAL] leo2_decode_plan_execute failed (%s, K=%u, R=%u, S=%u): %s\n",
                     var.name, K, R, S, leo2_result_string(rc));
        std::abort();
    }
    verify_all_erased("plan_preflight");

    // 5. Steady-state encode & decode_plan_execute timing
    BenchBudget budget;
    if (verify_only) {
        budget.warmup_iters = 1;
        budget.min_samples = 1;
        budget.max_samples = 1;
        budget.target_total_ms = 0.0;
        budget.max_total_ms = 0.0;
    }

    LatencyStats enc_stats = run_timed_loop([&]() {
        leo2_result r = leo2_encode(
            codec, S, orig_ptrs.data(), rec_ptrs.data(), scratch.data(), scratch.size());
        if (r != LEO2_SUCCESS) {
            std::fprintf(stderr, "[FATAL] leo2_encode timed error: %s\n",
                         leo2_result_string(r));
            std::abort();
        }
        do_not_optimize_ptr(rec_slab.data());
    }, budget);

    LatencyStats dec_stats = run_timed_verified_loop(
        [&]() {
            std::memset(restored_slab.data(), 0xA5, restored_slab.size());
        },
        [&]() {
            leo2_result r = leo2_decode_plan_execute(
                plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                restored_ptrs.data(), scratch.data(), scratch.size());
            if (r != LEO2_SUCCESS) {
                std::fprintf(stderr, "[FATAL] leo2_decode_plan_execute timed error: %s\n",
                             leo2_result_string(r));
                std::abort();
            }
            do_not_optimize_ptr(restored_slab.data());
        },
        [&]() {
            verify_all_erased("plan_timed");
        },
        budget);

    // 6. Measure & verify one-shot leo2_decode for comparison in notes
    BenchBudget oneshot_budget;
    if (verify_only) {
        oneshot_budget = {1, 1, 1, 0.0, 0.0};
    } else {
        oneshot_budget = {1, 3, 51, 50.0, 400.0};
    }
    LatencyStats oneshot_stats = run_timed_verified_loop(
        [&]() {
            std::memset(restored_slab.data(), 0x3C, restored_slab.size());
        },
        [&]() {
            leo2_result r = leo2_decode(
                codec, S, trace.original_present.data(), trace.recovery_present.data(),
                dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                restored_ptrs.data(), scratch.data(), scratch.size());
            if (r != LEO2_SUCCESS) {
                std::fprintf(stderr, "[FATAL] leo2_decode oneshot error: %s\n",
                             leo2_result_string(r));
                std::abort();
            }
            do_not_optimize_ptr(restored_slab.data());
        },
        [&]() {
            verify_all_erased("oneshot_timed");
        },
        oneshot_budget);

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
    notes << "profile=" << leo2_profile_name(leo2_codec_profile(codec))
          << ";field=" << leo2_field_name(leo2_codec_field(codec))
          << ";N=" << leo2_codec_parent_count(codec)
          << ";codec_setup_us=" << fmt_dbl(codec_setup_us, 2)
          << ";plan_setup_us=" << fmt_dbl(dec_plan_setup_us, 2)
          << ";oneshot_dec_p50_us=" << fmt_dbl(oneshot_stats.p50_us, 2)
          << ";scratch_bytes=" << scratch_bytes
          << ";enc_samples=" << enc_stats.samples
          << ";dec_samples=" << dec_stats.samples;
    row.notes = notes.str();

    leo2_decode_plan_destroy(plan);
    leo2_codec_destroy(codec);
    return row;
}

FixedRateRow run_leopard_multi_stream(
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
    row.codec = "leopard2";
    row.variant = var.name;
    row.isa = leo2_backend_name(var.requested_backend);
    row.threads = threads;
    row.scale_mode = "multi_stream";
    row.K = K;
    row.R = R;
    row.S = S;
    row.erased_originals = trace.erased_originals;

    const std::vector<int> phys_cpus = discover_physical_cpus();
    (void)max_phys_cores;
    (void)pin_current_thread_to_cpus(phys_cpus, phys_cpus.size());
    force_openmp_single_thread();

    // Quick preflight probe on main thread before spawning T worker threads.
    std::string profile_str;
    std::string field_str;
    uint32_t parent_n = 0;
    {
        leo2_context* probe_ctx = nullptr;
        leo2_result prc = create_single_thread_context(var.requested_backend, &probe_ctx);
        if (prc != LEO2_SUCCESS || !probe_ctx) {
            row.status = (prc == LEO2_UNSUPPORTED) ? "unsupported_isa" : "error";
            row.notes = std::string("leo2_context_create: ") + leo2_result_string(prc);
            return row;
        }
        row.isa = format_isa_label(var.requested_backend, probe_ctx);
        leo2_codec* probe_codec = nullptr;
        prc = leo2_codec_create(
            probe_ctx, K, R, LEO2_PROFILE_AUTO, LEO2_FIELD_AUTO, nullptr, &probe_codec);
        if (prc != LEO2_SUCCESS || !probe_codec) {
            row.status = (prc == LEO2_INVALID_COUNTS || prc == LEO2_UNSUPPORTED)
                ? "unsupported_KR" : "error";
            row.notes = std::string("leo2_codec_create: ") + leo2_result_string(prc);
            leo2_context_destroy(probe_ctx);
            return row;
        }
        profile_str = leo2_profile_name(leo2_codec_profile(probe_codec));
        field_str = leo2_field_name(leo2_codec_field(probe_codec));
        parent_n = leo2_codec_parent_count(probe_codec);
        leo2_codec_destroy(probe_codec);
        leo2_context_destroy(probe_ctx);
    }

    const BenchBudget budget = verify_only
        ? BenchBudget{1, 1, 1, 0.0, 0.0}
        : BenchBudget{};

    SpinBarrier barrier(threads);
    std::vector<double> setup_us_per_thread(static_cast<size_t>(threads), 0.0);
    size_t scratch_bytes_t0 = 0;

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

    // Private per-stream original slab when total <= 4 GiB; share read-only master slab above
    // that (e.g. T=64, K=16384, S=65536 = 64 GiB) to stay comfortably within workstation RAM.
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
            force_openmp_single_thread();

            leo2_context* ctx = nullptr;
            leo2_result rc = create_single_thread_context(var.requested_backend, &ctx);
            if (rc != LEO2_SUCCESS || !ctx) {
                std::fprintf(stderr, "[FATAL] multi_stream leo2_context_create tid=%d: %s\n",
                             tid, leo2_result_string(rc));
                std::abort();
            }

            leo2_codec* codec = nullptr;
            leo2_decode_plan* plan = nullptr;
            auto s0 = Clock::now();
            rc = leo2_codec_create(
                ctx, K, R, LEO2_PROFILE_AUTO, LEO2_FIELD_AUTO, nullptr, &codec);
            if (rc != LEO2_SUCCESS || !codec) {
                std::fprintf(stderr, "[FATAL] multi_stream leo2_codec_create tid=%d: %s\n",
                             tid, leo2_result_string(rc));
                std::abort();
            }
            rc = leo2_decode_plan_create(
                codec, trace.original_present.data(), trace.recovery_present.data(), &plan);
            auto s1 = Clock::now();
            if (rc != LEO2_SUCCESS || !plan) {
                std::fprintf(stderr, "[FATAL] multi_stream leo2_decode_plan_create tid=%d: %s\n",
                             tid, leo2_result_string(rc));
                std::abort();
            }
            setup_us_per_thread[static_cast<size_t>(tid)] = elapsed_us(s0, s1);

            size_t enc_sb = 0;
            size_t dec_sb = 0;
            if (leo2_encode_scratch_size(codec, S, &enc_sb) != LEO2_SUCCESS ||
                leo2_decode_plan_scratch_size(plan, S, &dec_sb) != LEO2_SUCCESS) {
                std::fprintf(stderr, "[FATAL] multi_stream scratch query failed tid=%d\n", tid);
                std::abort();
            }
            const size_t sb = std::max({enc_sb, dec_sb, size_t(64)});
            if (tid == 0) scratch_bytes_t0 = sb;

            AlignedBuffer scratch(sb, std::max<size_t>(64, leo2_scratch_alignment()));
            AlignedBuffer local_orig_slab;
            const uint8_t* orig_base = master_orig_slab.data();
            if (private_orig) {
                local_orig_slab.allocate(master_orig_slab.size(), 64);
                std::memcpy(local_orig_slab.data(), master_orig_slab.data(), master_orig_slab.size());
                orig_base = local_orig_slab.data();
            }
            AlignedBuffer rec_slab(static_cast<size_t>(R) * static_cast<size_t>(S), 64);
            AlignedBuffer restored_slab(
                static_cast<size_t>(trace.erased_originals) * static_cast<size_t>(S), 64);

            std::vector<const void*> orig_ptrs(K);
            std::vector<void*> rec_ptrs(R);
            std::vector<const void*> dec_orig_ptrs(K);
            std::vector<const void*> dec_rec_ptrs(R);
            std::vector<void*> restored_ptrs(K, nullptr);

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
                restored_ptrs[idx] = restored_slab.data() + e * static_cast<size_t>(S);
            }

            // Pre-timing poisoned correctness gate on EVERY stream!
            std::memset(rec_slab.data(), 0x5A, rec_slab.size());
            std::memset(restored_slab.data(), 0xA5, restored_slab.size());
            rc = leo2_encode(codec, S, orig_ptrs.data(), rec_ptrs.data(),
                             scratch.data(), scratch.size());
            if (rc != LEO2_SUCCESS) {
                std::fprintf(stderr, "[FATAL] multi_stream encode preflight tid=%d: %s\n",
                             tid, leo2_result_string(rc));
                std::abort();
            }
            rc = leo2_decode_plan_execute(
                plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                restored_ptrs.data(), scratch.data(), scratch.size());
            if (rc != LEO2_SUCCESS) {
                std::fprintf(stderr, "[FATAL] multi_stream decode preflight tid=%d: %s\n",
                             tid, leo2_result_string(rc));
                std::abort();
            }
            auto verify_all_erased_tid = [&](const char* phase) {
                for (uint32_t idx : trace.erased_indices) {
                    char label[256];
                    std::snprintf(
                        label, sizeof(label),
                        "leopard2/%s/multi_stream/T=%d/tid=%d/K=%u/R=%u/S=%u/%s/shard=%u",
                        var.name, threads, tid, K, R, S, phase, idx);
                    verify_memcmp_or_abort(orig_ptrs[idx], restored_ptrs[idx], S, label);
                }
            };
            verify_all_erased_tid("preflight");

            // --- ENCODE PROBE (barrier-returned timestamps, A-02) ---
            {
                const auto t0 = barrier.arrive_and_wait();
                rc = leo2_encode(codec, S, orig_ptrs.data(), rec_ptrs.data(),
                                 scratch.data(), scratch.size());
                if (rc != LEO2_SUCCESS) std::abort();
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
                    rc = leo2_encode(codec, S, orig_ptrs.data(), rec_ptrs.data(),
                                     scratch.data(), scratch.size());
                    if (rc != LEO2_SUCCESS) std::abort();
                    do_not_optimize_ptr(rec_slab.data());
                }
                barrier.arrive_and_wait();
            }

            // --- ENCODE TIMED LOOP (barrier-returned timestamps, A-02) ---
            double enc_accum_ms = 0.0;
            for (int iter = 0; iter < enc_max_samples; ++iter) {
                const auto t0 = barrier.arrive_and_wait();
                for (int r = 0; r < enc_inner_reps; ++r) {
                    rc = leo2_encode(codec, S, orig_ptrs.data(), rec_ptrs.data(),
                                     scratch.data(), scratch.size());
                    if (rc != LEO2_SUCCESS) std::abort();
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
                std::memset(restored_slab.data(), 0xA5, restored_slab.size());
                const auto t0 = barrier.arrive_and_wait();
                rc = leo2_decode_plan_execute(
                    plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                    restored_ptrs.data(), scratch.data(), scratch.size());
                if (rc != LEO2_SUCCESS) std::abort();
                do_not_optimize_ptr(restored_slab.data());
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
                std::memset(restored_slab.data(), 0xA5, restored_slab.size());
                barrier.arrive_and_wait();
                for (int r = 0; r < dec_inner_reps; ++r) {
                    rc = leo2_decode_plan_execute(
                        plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                        restored_ptrs.data(), scratch.data(), scratch.size());
                    if (rc != LEO2_SUCCESS) std::abort();
                    do_not_optimize_ptr(restored_slab.data());
                }
                barrier.arrive_and_wait();
                verify_all_erased_tid("warmup");
            }

            // --- DECODE TIMED LOOP (pre-poison + barrier timestamps + per-epoch memcmp) ---
            double dec_accum_ms = 0.0;
            for (int iter = 0; iter < dec_max_samples; ++iter) {
                std::memset(restored_slab.data(), 0xA5, restored_slab.size());
                const auto t0 = barrier.arrive_and_wait();
                for (int r = 0; r < dec_inner_reps; ++r) {
                    rc = leo2_decode_plan_execute(
                        plan, S, dec_orig_ptrs.data(), dec_rec_ptrs.data(),
                        restored_ptrs.data(), scratch.data(), scratch.size());
                    if (rc != LEO2_SUCCESS) std::abort();
                    do_not_optimize_ptr(restored_slab.data());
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

            leo2_decode_plan_destroy(plan);
            leo2_codec_destroy(codec);
            leo2_context_destroy(ctx);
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
    notes << "profile=" << profile_str
          << ";field=" << field_str
          << ";N=" << parent_n
          << ";scratch_bytes=" << scratch_bytes_t0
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

    force_openmp_single_thread();
    const std::vector<int> phys_cpus = discover_physical_cpus();
    const int max_phys = static_cast<int>(phys_cpus.size());
#ifdef __linux__
    if (!pin_current_thread_to_cpu_checked(phys_cpus[0])) {
        std::fprintf(stderr, "[FATAL] bench_leopard failed to pin main thread to CPU %d\n", phys_cpus[0]);
        return 1;
    }
#else
    (void)pin_current_thread_to_cpu_checked(phys_cpus[0]);
#endif
    const std::vector<VariantSpec> single_core_variants = {
        {"leo2_auto",   LEO2_BACKEND_AUTO},
        {"leo2_gfni",   LEO2_BACKEND_GFNI},
        {"leo2_avx512", LEO2_BACKEND_AVX512},
    };
    const std::vector<VariantSpec> ms_variants = {
        {"leo2_auto", LEO2_BACKEND_AUTO},
        {"leo2_gfni", LEO2_BACKEND_GFNI},
    };

    // Create 1-core contexts pinned to CPU 0 outside all timing.
    std::vector<leo2_context*> sc_contexts(single_core_variants.size(), nullptr);
    std::vector<leo2_result> sc_ctx_rcs(single_core_variants.size(), LEO2_SUCCESS);
    std::printf("=== bench_leopard (physical_cores=%d, verify_only=%d) ===\n",
                max_phys, args.verify_only ? 1 : 0);
    for (size_t i = 0; i < single_core_variants.size(); ++i) {
        sc_ctx_rcs[i] = create_single_thread_context(
            single_core_variants[i].requested_backend, &sc_contexts[i]);
        std::printf("  variant=%-11s -> %s (resolved_isa=%s)\n",
                    single_core_variants[i].name,
                    leo2_result_string(sc_ctx_rcs[i]),
                    format_isa_label(single_core_variants[i].requested_backend, sc_contexts[i]).c_str());
    }
    std::fflush(stdout);

    RowSink sink(args.out_path, args.append);

    if (args.verify_only) {
        // Fast correctness gate (<5s): all 3 backends across GF8, GF16, max-N=65536 (K=50000,R=5000),
        // explicit unsupported_KR checks (K=50000/R=50000, K=65536, K=262144), and multi_stream!
        struct VerifyCase {
            uint32_t K;
            std::vector<uint32_t> R_list;
            std::vector<uint32_t> S_list;
        };
        const std::vector<VerifyCase> cases = {
            {64,     {fixed_rate_r_10pct(64), 64},     {1408, 65536}}, // GF8
            {1024,   {fixed_rate_r_10pct(1024), 1024}, {1408, 65536}}, // GF16
            {4096,   {fixed_rate_r_10pct(4096)},       {1408}},        // GF16
            {50000,  {fixed_rate_r_10pct(50000), 50000}, {1408}},      // 50000+5000 ok, 50000+50000 unsupported_KR
            {65536,  {fixed_rate_r_10pct(65536)},      {1408}},        // unsupported_KR
            {262144, {fixed_rate_r_10pct(262144)},     {1408}},        // unsupported_KR
        };

        for (const auto& vc : cases) {
            for (uint32_t S : vc.S_list) {
                AlignedBuffer orig_slab; // lazily filled only when codec_create succeeds!
                for (uint32_t R : vc.R_list) {
                    FixedRateTrace trace = generate_fixed_trace(vc.K, R, R);
                    for (size_t vi = 0; vi < single_core_variants.size(); ++vi) {
                        sink.emit(run_leopard_single_core(
                            single_core_variants[vi], sc_contexts[vi], sc_ctx_rcs[vi],
                            vc.K, R, S, orig_slab, trace, true));
                    }
                }
            }
        }

        const int mt_t = std::min(8, max_phys);
        for (uint32_t K : {64u, 1024u}) {
            AlignedBuffer orig_slab;
            ensure_orig_slab_filled(orig_slab, K, 1408);
            uint32_t R = fixed_rate_r_10pct(K);
            FixedRateTrace trace = generate_fixed_trace(K, R, R);
            for (const auto& var : ms_variants) {
                sink.emit(run_leopard_multi_stream(
                    var, mt_t, max_phys, K, R, 1408, orig_slab, trace, true));
            }
        }

        for (auto* ctx : sc_contexts) leo2_context_destroy(ctx);
        if (sink.had_error() || sink.ok_verified_count() == 0) {
            std::fprintf(stderr,
                "=== bench_leopard --verify-only FAILED (had_error=%d, verified_ok=%d) ===\n",
                sink.had_error() ? 1 : 0, sink.ok_verified_count());
            return 1;
        }
        std::printf("=== bench_leopard --verify-only PASSED (100%% memcmp verified, %d ok configs) ===\n",
                    sink.ok_verified_count());
        return 0;
    }

    // =========================================================================
    // FULL BENCHMARK MATRIX
    // =========================================================================
    // 1. Single-core ceiling matrix on pinned CPU 0
    const std::vector<uint32_t> sc_K_list = {64, 1024, 4096, 16384, 50000, 65536, 262144};
    const std::vector<uint32_t> sc_S_list = {1408, 65536};

    for (uint32_t S : sc_S_list) {
        for (uint32_t K : sc_K_list) {
            AlignedBuffer orig_slab; // lazily filled only if at least one R succeeds codec_create
            for (uint32_t R : make_r_list(K)) {
                FixedRateTrace trace = generate_fixed_trace(K, R, R);
                for (size_t vi = 0; vi < single_core_variants.size(); ++vi) {
                    sink.emit(run_leopard_single_core(
                        single_core_variants[vi], sc_contexts[vi], sc_ctx_rcs[vi],
                        K, R, S, orig_slab, trace, false));
                }
            }
        }
    }

    // Release 1-core contexts cleanly before multi-stream scaling
    for (auto* ctx : sc_contexts) leo2_context_destroy(ctx);
    sc_contexts.clear();

    // 2. Multi-core scaling: multi_stream on pinned physical cores 0..T-1
    const std::vector<int> thread_counts = supported_thread_counts(max_phys);
    const std::vector<uint32_t> ms_K_list = {64, 1024, 4096, 16384};
    const std::vector<uint32_t> ms_S_list = {1408, 65536};

    for (uint32_t S : ms_S_list) {
        for (uint32_t K : ms_K_list) {
            AlignedBuffer orig_slab;
            ensure_orig_slab_filled(orig_slab, K, S);
            for (uint32_t R : make_r_list(K)) {
                FixedRateTrace trace = generate_fixed_trace(K, R, R);
                for (const auto& var : ms_variants) {
                    for (int T : thread_counts) {
                        sink.emit(run_leopard_multi_stream(
                            var, T, max_phys, K, R, S, orig_slab, trace, false));
                    }
                }
            }
        }
    }

    if (sink.had_error() || sink.ok_verified_count() == 0) {
        std::fprintf(stderr,
            "=== bench_leopard FAILED (had_error=%d, verified_ok=%d) ===\n",
            sink.had_error() ? 1 : 0, sink.ok_verified_count());
        return 1;
    }
    std::printf("=== bench_leopard COMPLETE (100%% memcmp verified, %d ok configs) ===\n",
                sink.ok_verified_count());
    return 0;
}
