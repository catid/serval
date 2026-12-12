#include "raptorq_ffi.h"

#include "bench_harness.hpp"
#include "common_traces.hpp"
#include "csv_schema.hpp"
#include "streaming_file_schema.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace serval_bench;

namespace {

constexpr uint32_t kTraceExtraPkts = 64;
constexpr uint32_t kMcMaxOverhead = 64;
constexpr uint32_t kRaptorqMaxAlignedU16T = 65528; // RFC 6330 u16 max with Al=8

template <typename TimedFn, typename CleanupFn>
LatencyStats run_timed_with_cleanup(
    TimedFn&& timed_fn,
    CleanupFn&& cleanup_fn,
    const BenchBudget& budget)
{
    auto t0 = Clock::now();
    timed_fn();
    auto t1 = Clock::now();
    cleanup_fn();
    double first_us = elapsed_us(t0, t1);
    double first_ms = first_us * 1e-3;

    // If a single setup/op takes >15s, return that measured sample without hanging
    if (first_ms > 15000.0) {
        return compute_stats({first_us});
    }

    int extra_warmup = (first_ms < 50.0) ? (budget.warmup_iters - 1)
                     : (first_ms < 500.0 ? 1 : 0);
    for (int w = 0; w < extra_warmup; ++w) {
        timed_fn();
        cleanup_fn();
    }

    int min_s = budget.min_samples;
    if (first_ms > 1000.0) min_s = 3;
    else if (first_ms > 200.0) min_s = 5;
    else if (first_ms < 2.0) min_s = std::max(min_s, 101);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::min(budget.max_samples, 512)));
    double accum_ms = 0.0;

    for (int i = 0; i < budget.max_samples; ++i) {
        auto s0 = Clock::now();
        timed_fn();
        auto s1 = Clock::now();
        cleanup_fn();
        double us = elapsed_us(s0, s1);
        samples.push_back(us);
        accum_ms += us * 1e-3;
        if (i + 1 >= min_s && accum_ms >= budget.target_total_ms) break;
        if (i + 1 >= 3 && accum_ms >= budget.max_total_ms) break;
    }
    return compute_stats(std::move(samples));
}

template <typename Fn>
LatencyStats run_timed_guarded(Fn&& fn, const BenchBudget& budget) {
    auto t0 = Clock::now();
    fn();
    auto t1 = Clock::now();
    double first_us = elapsed_us(t0, t1);
    double first_ms = first_us * 1e-3;

    if (first_ms > 15000.0) {
        return compute_stats({first_us});
    }

    int extra_warmup = (first_ms < 50.0) ? (budget.warmup_iters - 1)
                     : (first_ms < 500.0 ? 1 : 0);
    for (int w = 0; w < extra_warmup; ++w) {
        fn();
    }

    int min_s = budget.min_samples;
    if (first_ms > 1000.0) min_s = 3;
    else if (first_ms > 200.0) min_s = 5;
    else if (first_ms < 2.0) min_s = std::max(min_s, 101);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::min(budget.max_samples, 512)));
    double accum_ms = 0.0;

    for (int i = 0; i < budget.max_samples; ++i) {
        auto s0 = Clock::now();
        fn();
        auto s1 = Clock::now();
        double us = elapsed_us(s0, s1);
        samples.push_back(us);
        accum_ms += us * 1e-3;
        if (i + 1 >= min_s && accum_ms >= budget.target_total_ms) break;
        if (i + 1 >= 3 && accum_ms >= budget.max_total_ms) break;
    }
    return compute_stats(std::move(samples));
}

template <typename PreFn, typename TimedFn, typename PostFn>
LatencyStats run_timed_verified_guarded(
    PreFn&& pre_fn,
    TimedFn&& timed_fn,
    PostFn&& post_fn,
    const BenchBudget& budget)
{
    pre_fn();
    auto t0 = Clock::now();
    timed_fn();
    auto t1 = Clock::now();
    post_fn();
    double first_us = elapsed_us(t0, t1);
    double first_ms = first_us * 1e-3;

    if (first_ms > 15000.0) {
        return compute_stats({first_us});
    }

    int extra_warmup = (first_ms < 50.0) ? (budget.warmup_iters - 1)
                     : (first_ms < 500.0 ? 1 : 0);
    for (int w = 0; w < extra_warmup; ++w) {
        pre_fn();
        timed_fn();
        post_fn();
    }

    int min_s = budget.min_samples;
    if (first_ms > 1000.0) min_s = 3;
    else if (first_ms > 200.0) min_s = 5;
    else if (first_ms < 2.0) min_s = std::max(min_s, 101);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::min(budget.max_samples, 512)));
    double accum_ms = 0.0;

    for (int i = 0; i < budget.max_samples; ++i) {
        pre_fn();
        auto s0 = Clock::now();
        timed_fn();
        auto s1 = Clock::now();
        post_fn();
        double us = elapsed_us(s0, s1);
        samples.push_back(us);
        accum_ms += us * 1e-3;
        if (i + 1 >= min_s && accum_ms >= budget.target_total_ms) break;
        if (i + 1 >= 3 && accum_ms >= budget.max_total_ms) break;
    }
    return compute_stats(std::move(samples));
}

struct CliArgs {
    std::string out_path;
    bool append = false;
    std::string mc_out_path;
    bool mc_append = false;
    uint32_t mc_trials = 10000;
    bool mc_trials_set = false;
    bool verify_only = false;
    std::string sf_out_path;
    bool sf_append = false;
    bool sf_only = false;
};

CliArgs parse_cli(int argc, char** argv) {
    CliArgs a;
    auto require_val = [&](int& idx, const std::string& flag) -> const char* {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "[FATAL] Missing value for argument: %s\n", flag.c_str());
            std::exit(2);
        }
        return argv[++idx];
    };
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out") {
            a.out_path = require_val(i, arg);
        } else if (arg == "--append") {
            a.append = true;
        } else if (arg == "--mc-out") {
            a.mc_out_path = require_val(i, arg);
        } else if (arg == "--mc-append") {
            a.mc_append = true;
        } else if (arg == "--mc-trials") {
            const char* raw = require_val(i, arg);
            if (!raw[0] || raw[0] == '-' || raw[0] == '+') {
                std::fprintf(stderr, "[FATAL] Invalid --mc-trials value: %s\n", raw);
                std::exit(2);
            }
            char* endp = nullptr;
            errno = 0;
            unsigned long long v = std::strtoull(raw, &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v == 0ULL || v > 10000000ULL) {
                std::fprintf(stderr, "[FATAL] Invalid --mc-trials value: %s (expected 1..10000000)\n", raw);
                std::exit(2);
            }
            a.mc_trials = static_cast<uint32_t>(v);
            a.mc_trials_set = true;
        } else if (arg == "--verify-only") {
            a.verify_only = true;
        } else if (arg == "--streaming-file-out") {
            a.sf_out_path = require_val(i, arg);
        } else if (arg == "--streaming-file-append") {
            a.sf_append = true;
        } else if (arg == "--streaming-file-only") {
            a.sf_only = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            std::exit(2);
        }
    }
    if (a.verify_only && !a.mc_trials_set) {
        a.mc_trials = 50;
    }
    return a;
}

struct CachedPlan {
    RaptorqPlan* plan = nullptr;
    double setup_us_p50 = 0.0;
};

class PlanCache {
public:
    ~PlanCache() {
        for (auto& kv : cache_) {
            raptorq_ffi_plan_free(kv.second.plan);
        }
    }

    const CachedPlan& get_or_generate(uint16_t K, const BenchBudget& budget) {
        auto it = cache_.find(K);
        if (it != cache_.end()) return it->second;

        BenchBudget setup_budget = budget;
        setup_budget.max_samples = std::min(budget.max_samples, 31);
        setup_budget.min_samples = std::min(budget.min_samples, 5);
        setup_budget.target_total_ms = std::min(budget.target_total_ms, 150.0);

        RaptorqPlan* tmp = nullptr;
        LatencyStats st = run_timed_with_cleanup(
            [&]() {
                tmp = raptorq_ffi_plan_generate(K);
                if (!tmp) {
                    std::fprintf(stderr, "[FATAL] raptorq_ffi_plan_generate(%u) failed\n", K);
                    std::abort();
                }
            },
            [&]() {
                raptorq_ffi_plan_free(tmp);
                tmp = nullptr;
            },
            setup_budget);

        CachedPlan entry;
        entry.plan = raptorq_ffi_plan_generate(K);
        if (!entry.plan) std::abort();
        entry.setup_us_p50 = st.p50_us;
        auto res = cache_.emplace(K, entry);
        return res.first->second;
    }

private:
    std::unordered_map<uint16_t, CachedPlan> cache_;
};

uint16_t effective_symbol_size(uint32_t S, std::string& cap_note) {
    if (S > kRaptorqMaxAlignedU16T) {
        cap_note = "effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8)";
        return static_cast<uint16_t>(kRaptorqMaxAlignedU16T);
    }
    cap_note.clear();
    return static_cast<uint16_t>(S);
}

Mode1Row make_base_row(
    const std::string& isa,
    int threads,
    const std::string& scale_mode,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    uint32_t horizon_start_id)
{
    Mode1Row r;
    r.codec = "raptorq";
    r.variant = "cberner_raptorq_plan";
    r.isa = isa;
    r.threads = threads;
    r.scale_mode = scale_mode;
    r.K = K;
    r.S = S;
    r.loss_pct = loss_rate * 100.0;
    r.horizon_start_id = horizon_start_id;
    return r;
}

// ============================================================================
// RaptorQ Single-Core Benchmark (with precomputed SourceBlockEncodingPlan)
// ============================================================================
Mode1Row bench_single(
    const std::string& isa,
    PlanCache& plans,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    uint32_t horizon_start_id,
    const BenchBudget& budget)
{
    Mode1Row row = make_base_row(isa, 1, "single_stream", K, S, loss_rate, horizon_start_id);

    const uint32_t max_k = raptorq_ffi_max_k();
    if (K < 1 || K > max_k) {
        row.status = "unsupported_K";
        row.notes = "RFC 6330 / cberner/raptorq max K = " + std::to_string(max_k);
        return row;
    }

    std::string cap_note;
    const uint16_t T = effective_symbol_size(S, cap_note);
    const uint16_t k16 = static_cast<uint16_t>(K);
    const uint64_t payload_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(T);

    // 1. Setup: SourceBlockEncodingPlan::generate(K)
    const CachedPlan& cp = plans.get_or_generate(k16, budget);
    row.setup_us_p50 = cp.setup_us_p50;

    // 2. Deterministic payload & trace
    AlignedBuffer src(payload_bytes);
    fill_deterministic_bytes(src.data(), payload_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ T);
    AlignedBuffer recovered(payload_bytes);

    Mode1Trace trace = generate_mode1_trace(K, loss_rate, kTraceExtraPkts, horizon_start_id);
    const uint32_t max_esi = raptorq_ffi_max_esi();
    for (uint32_t id : trace.received_ids) {
        if (id > max_esi) {
            row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
            row.notes = "ESI exceeds RFC 6330 24-bit limit (16777215)";
            return row;
        }
    }

    // 3. Calibration pass: encode candidate repairs & run incremental decode
    std::vector<uint32_t> all_repair_ids;
    std::vector<int64_t> trace_to_repair(trace.received_ids.size(), -1);
    for (size_t i = 0; i < trace.received_ids.size(); ++i) {
        if (trace.received_ids[i] >= K) {
            trace_to_repair[i] = static_cast<int64_t>(all_repair_ids.size());
            all_repair_ids.push_back(trace.received_ids[i]);
        }
    }

    size_t needed = 0;
    {
        AlignedBuffer cal_repairs(std::max<size_t>(1, all_repair_ids.size()) * T);
        int erc = raptorq_ffi_encode_with_plan(
            cp.plan, k16, T, src.data(),
            all_repair_ids.data(), all_repair_ids.size(), cal_repairs.data());
        if (erc != RAPTORQ_FFI_OK) {
            row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
            row.notes = "raptorq_ffi_encode_with_plan failed rc=" + std::to_string(erc);
            return row;
        }

        AlignedBuffer cal_pkts(trace.received_ids.size() * T);
        for (size_t i = 0; i < trace.received_ids.size(); ++i) {
            uint32_t id = trace.received_ids[i];
            const uint8_t* p = (id < K)
                ? (src.data() + static_cast<size_t>(id) * T)
                : (cal_repairs.data() + static_cast<size_t>(trace_to_repair[i]) * T);
            std::memcpy(cal_pkts.data() + i * T, p, T);
        }
        cal_repairs.release();

        std::memset(recovered.data(), 0, payload_bytes);
        int drc = raptorq_ffi_decode_incremental(
            k16, T, trace.received_ids.data(), cal_pkts.data(),
            trace.received_ids.size(), recovered.data(), payload_bytes, &needed);
        if (drc != RAPTORQ_FFI_OK || needed < K) {
            row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
            row.notes = "raptorq_ffi_decode_incremental failed rc=" + std::to_string(drc);
            return row;
        }
    }

    char ctx[160];
    std::snprintf(ctx, sizeof(ctx), "raptorq cal K=%u T=%u loss=%.1f hor=%u",
                  K, static_cast<unsigned>(T), loss_rate * 100.0, horizon_start_id);
    verify_memcmp_or_abort(src.data(), recovered.data(), payload_bytes, ctx);

    row.overhead_pkts = static_cast<uint32_t>(needed - K);

    // 4. Timed steady-state encode (precomputed plan + needed repair packets)
    std::vector<uint32_t> needed_repair_ids;
    needed_repair_ids.reserve(needed);
    for (size_t i = 0; i < needed; ++i) {
        if (trace.received_ids[i] >= K) needed_repair_ids.push_back(trace.received_ids[i]);
    }
    AlignedBuffer repair_out(std::max<size_t>(1, needed_repair_ids.size()) * T);

    LatencyStats enc_stats = run_timed_guarded([&]() {
        int rc = raptorq_ffi_encode_with_plan(
            cp.plan, k16, T, src.data(),
            needed_repair_ids.data(), needed_repair_ids.size(), repair_out.data());
        if (rc != RAPTORQ_FFI_OK) {
            std::fprintf(stderr, "[FATAL] raptorq_ffi_encode_with_plan timed failed rc=%d\n", rc);
            std::abort();
        }
        do_not_optimize_ptr(repair_out.data());
    }, budget);

    // Pack flat received packets buffer for zero-overhead batch decode
    AlignedBuffer recv_pkts(needed * T);
    size_t ridx = 0;
    for (size_t i = 0; i < needed; ++i) {
        uint32_t id = trace.received_ids[i];
        const uint8_t* p = (id < K)
            ? (src.data() + static_cast<size_t>(id) * T)
            : (repair_out.data() + (ridx++) * T);
        std::memcpy(recv_pkts.data() + i * T, p, T);
    }
    repair_out.release();

    // 5. Timed steady-state decode (single-shot batch FFI; poison + memcmp every sample outside timer, P0-2)
    std::snprintf(ctx, sizeof(ctx), "raptorq timed K=%u T=%u loss=%.1f hor=%u",
                  K, static_cast<unsigned>(T), loss_rate * 100.0, horizon_start_id);
    LatencyStats dec_stats = run_timed_verified_guarded(
        [&]() { std::memset(recovered.data(), 0xA5, payload_bytes); },
        [&]() {
            int rc = raptorq_ffi_decode_batch(
                k16, T, trace.received_ids.data(), recv_pkts.data(), needed,
                recovered.data(), payload_bytes);
            if (rc != RAPTORQ_FFI_OK) {
                std::fprintf(stderr, "[FATAL] raptorq_ffi_decode_batch timed failed rc=%d\n", rc);
                std::abort();
            }
            do_not_optimize_ptr(recovered.data());
        },
        [&]() { verify_memcmp_or_abort(src.data(), recovered.data(), payload_bytes, ctx); },
        budget);

    row.status = "ok";
    row.encode_us_p50 = enc_stats.p50_us;
    row.encode_us_p99 = enc_stats.p99_us;
    row.encode_gbps = payload_gbps(payload_bytes, enc_stats.p50_us);
    row.decode_us_p50 = dec_stats.p50_us;
    row.decode_us_p99 = dec_stats.p99_us;
    row.decode_gbps = payload_gbps(payload_bytes, dec_stats.p50_us);
    row.samples = dec_stats.samples;
    row.verified = 1;
    {
        char b9buf[160];
        std::snprintf(b9buf, sizeof(b9buf),
                      ";enc_samples=%zu;dec_samples=%zu;enc_max_us=%.3f;dec_max_us=%.3f%s",
                      enc_stats.samples, dec_stats.samples,
                      enc_stats.max_us, dec_stats.max_us,
                      (enc_stats.samples < 10u || dec_stats.samples < 10u) ? ";low_sample_p99" : "");
        if (!cap_note.empty()) {
            row.notes = cap_note + "; repairs=" + std::to_string(needed_repair_ids.size()) + b9buf;
        } else {
            row.notes = "cached SourceBlockEncodingPlan; repairs=" + std::to_string(needed_repair_ids.size()) + b9buf;
        }
    }
    return row;
}

// ============================================================================
// Multi-Stream Scaling across Physical Cores 0..threads-1
// ============================================================================
Mode1Row bench_multistream(
    const std::string& isa,
    PlanCache& plans,
    int threads,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    const BenchBudget& budget)
{
    Mode1Row row = make_base_row(isa, threads, "multi_stream", K, S, loss_rate, 0);

    std::string cap_note;
    const uint16_t T = effective_symbol_size(S, cap_note);
    const uint16_t k16 = static_cast<uint16_t>(K);
    const uint64_t payload_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(T);
    const uint64_t total_payload = payload_bytes * static_cast<uint64_t>(threads);

    const CachedPlan& cp = plans.get_or_generate(k16, budget);
    row.setup_us_p50 = cp.setup_us_p50;

    Mode1Trace trace = generate_mode1_trace(K, loss_rate, kTraceExtraPkts, 0);

    // Calibrate needed packet count on 1 stream
    size_t needed = 0;
    {
        AlignedBuffer cal_src(payload_bytes);
        fill_deterministic_bytes(cal_src.data(), payload_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ T);
        std::vector<uint32_t> all_rep;
        std::vector<int64_t> t2r(trace.received_ids.size(), -1);
        for (size_t i = 0; i < trace.received_ids.size(); ++i) {
            if (trace.received_ids[i] >= K) {
                t2r[i] = static_cast<int64_t>(all_rep.size());
                all_rep.push_back(trace.received_ids[i]);
            }
        }
        AlignedBuffer cal_rep(std::max<size_t>(1, all_rep.size()) * T);
        if (raptorq_ffi_encode_with_plan(cp.plan, k16, T, cal_src.data(),
                                         all_rep.data(), all_rep.size(), cal_rep.data()) != RAPTORQ_FFI_OK) {
            std::abort();
        }
        AlignedBuffer cal_pkts(trace.received_ids.size() * T);
        for (size_t i = 0; i < trace.received_ids.size(); ++i) {
            uint32_t id = trace.received_ids[i];
            const uint8_t* p = (id < K) ? (cal_src.data() + static_cast<size_t>(id) * T)
                                        : (cal_rep.data() + static_cast<size_t>(t2r[i]) * T);
            std::memcpy(cal_pkts.data() + i * T, p, T);
        }
        AlignedBuffer cal_rec(payload_bytes);
        if (raptorq_ffi_decode_incremental(k16, T, trace.received_ids.data(), cal_pkts.data(),
                                           trace.received_ids.size(), cal_rec.data(),
                                           payload_bytes, &needed) != RAPTORQ_FFI_OK) {
            std::abort();
        }
    }
    row.overhead_pkts = static_cast<uint32_t>(needed - K);

    std::vector<uint32_t> needed_repair_ids;
    for (size_t i = 0; i < needed; ++i) {
        if (trace.received_ids[i] >= K) needed_repair_ids.push_back(trace.received_ids[i]);
    }

    const std::vector<int> phys_cpus = discover_physical_cpus();
    const std::vector<int> pinned_cpus = select_cpus_compact(phys_cpus, threads);

    SpinBarrier barrier_start(threads);
    SpinBarrier barrier_end(threads);
    std::atomic<int> enc_iters{0};
    std::atomic<int> dec_iters{0};
    std::vector<double> enc_samples;
    std::vector<double> dec_samples;
    std::atomic<int> verified_threads{0};
    std::atomic<int> pinned_ok{0};

    auto worker = [&](int tid) {
        if (pin_current_thread_to_cpu_checked(pinned_cpus[static_cast<size_t>(tid) % pinned_cpus.size()])) {
            pinned_ok.fetch_add(1, std::memory_order_relaxed);
        }

        AlignedBuffer src(payload_bytes);
        fill_deterministic_bytes(src.data(), payload_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ (static_cast<uint64_t>(T) << 8) ^ static_cast<uint64_t>(tid));
        AlignedBuffer repair_out(std::max<size_t>(1, needed_repair_ids.size()) * T);
        AlignedBuffer recv_pkts(needed * T);
        AlignedBuffer recovered(payload_bytes);

        auto do_encode_once = [&]() {
            int rc = raptorq_ffi_encode_with_plan(
                cp.plan, k16, T, src.data(),
                needed_repair_ids.data(), needed_repair_ids.size(), repair_out.data());
            if (rc != RAPTORQ_FFI_OK) std::abort();
            do_not_optimize_ptr(repair_out.data());
        };

        // Synchronized encode
        const auto p0 = barrier_start.arrive_and_wait();
        do_encode_once();
        const auto p1 = barrier_end.arrive_and_wait();
        if (tid == 0) {
            double ms = elapsed_us(p0, p1) * 1e-3;
            int n = static_cast<int>(budget.target_total_ms / std::max(ms, 0.05));
            n = std::max(budget.min_samples, std::min(budget.max_samples, n));
            if (ms > 500.0) n = std::min(n, 5);
            if (ms > 1500.0) n = 3;
            enc_iters.store(n, std::memory_order_release);
            enc_samples.reserve(static_cast<size_t>(n));
        }
        barrier_start.arrive_and_wait();
        int n_enc = enc_iters.load(std::memory_order_acquire);
        for (int i = 0; i < n_enc; ++i) {
            const auto s0 = barrier_start.arrive_and_wait();
            do_encode_once();
            const auto s1 = barrier_end.arrive_and_wait();
            if (tid == 0) enc_samples.push_back(elapsed_us(s0, s1));
        }

        // Pack received packets outside timed decode
        size_t ridx = 0;
        for (size_t i = 0; i < needed; ++i) {
            uint32_t id = trace.received_ids[i];
            const uint8_t* p = (id < K) ? (src.data() + static_cast<size_t>(id) * T)
                                        : (repair_out.data() + (ridx++) * T);
            std::memcpy(recv_pkts.data() + i * T, p, T);
        }

        auto do_decode_once = [&]() {
            int rc = raptorq_ffi_decode_batch(
                k16, T, trace.received_ids.data(), recv_pkts.data(), needed,
                recovered.data(), payload_bytes);
            if (rc != RAPTORQ_FFI_OK) std::abort();
            do_not_optimize_ptr(recovered.data());
        };

        // Synchronized decode (poison + memcmp every iteration outside timer, P0-2)
        char ctx[160];
        std::snprintf(ctx, sizeof(ctx), "raptorq multistream t=%d/%d K=%u T=%u",
                      tid, threads, K, static_cast<unsigned>(T));
        std::memset(recovered.data(), 0xA5, payload_bytes);
        const auto dp0 = barrier_start.arrive_and_wait();
        do_decode_once();
        const auto dp1 = barrier_end.arrive_and_wait();
        verify_memcmp_or_abort(src.data(), recovered.data(), payload_bytes, ctx);
        if (tid == 0) {
            double ms = elapsed_us(dp0, dp1) * 1e-3;
            int n = static_cast<int>(budget.target_total_ms / std::max(ms, 0.05));
            n = std::max(budget.min_samples, std::min(budget.max_samples, n));
            if (ms > 500.0) n = std::min(n, 5);
            if (ms > 1500.0) n = 3;
            dec_iters.store(n, std::memory_order_release);
            dec_samples.reserve(static_cast<size_t>(n));
        }
        barrier_start.arrive_and_wait();
        int n_dec = dec_iters.load(std::memory_order_acquire);
        for (int i = 0; i < n_dec; ++i) {
            std::memset(recovered.data(), 0xA5, payload_bytes);
            const auto s0 = barrier_start.arrive_and_wait();
            do_decode_once();
            const auto s1 = barrier_end.arrive_and_wait();
            verify_memcmp_or_abort(src.data(), recovered.data(), payload_bytes, ctx);
            if (tid == 0) dec_samples.push_back(elapsed_us(s0, s1));
        }
        verified_threads.fetch_add(1, std::memory_order_relaxed);
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

#ifdef __linux__
    if (pinned_ok.load(std::memory_order_relaxed) != threads) {
        row.status = "error";
        row.verified = 0;
        row.notes = "pin_failed=" + std::to_string(threads - pinned_ok.load(std::memory_order_relaxed)) +
                    "/" + std::to_string(threads);
        return row;
    }
#endif

    if (verified_threads.load() != threads) std::abort();

    LatencyStats es = compute_stats(std::move(enc_samples));
    LatencyStats ds = compute_stats(std::move(dec_samples));

    row.status = "ok";
    row.encode_us_p50 = es.p50_us;
    row.encode_us_p99 = es.p99_us;
    row.encode_gbps = payload_gbps(total_payload, es.p50_us);
    row.decode_us_p50 = ds.p50_us;
    row.decode_us_p99 = ds.p99_us;
    row.decode_gbps = payload_gbps(total_payload, ds.p50_us);
    row.samples = ds.samples;
    row.verified = 1;
    {
        char b9buf[160];
        std::snprintf(b9buf, sizeof(b9buf),
                      ";enc_samples=%zu;dec_samples=%zu;enc_max_us=%.3f;dec_max_us=%.3f%s",
                      es.samples, ds.samples, es.max_us, ds.max_us,
                      (es.samples < 10u || ds.samples < 10u) ? ";low_sample_p99" : "");
        if (!cap_note.empty()) {
            row.notes = cap_note + "; aggregate across " + std::to_string(threads) + " cores" + b9buf;
        } else {
            row.notes = "aggregate across " + std::to_string(threads) + " pinned physical cores" + b9buf;
        }
    }
    return row;
}

// ============================================================================
// Parallel Monte Carlo Reception Overhead Audit (64 physical cores)
// ============================================================================
Mode1MonteCarloRow run_montecarlo(
    PlanCache& plans,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    uint32_t trials,
    const BenchBudget& budget)
{
    Mode1MonteCarloRow mc;
    mc.codec = "raptorq";
    mc.variant = "cberner_raptorq_plan";
    mc.K = K;
    mc.S = S;
    mc.loss_pct = loss_rate * 100.0;
    mc.trials = trials;

    const uint16_t k16 = static_cast<uint16_t>(K);
    const uint16_t T = static_cast<uint16_t>(S);
    const uint64_t payload_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(T);
    const CachedPlan& cp = plans.get_or_generate(k16, budget);

    const int n_threads = std::min<int>(physical_core_count(), static_cast<int>(std::max<uint32_t>(1, trials)));

    struct ThreadAgg {
        uint32_t fail_K = 0;
        uint32_t fail_K1 = 0;
        uint32_t fail_K2 = 0;
        uint32_t max_ov = 0;
        uint64_t sum_ov = 0;
        uint32_t verified = 0;
    };
    std::vector<ThreadAgg> aggs(static_cast<size_t>(n_threads));
    std::atomic<uint32_t> next_trial{0};

    const std::vector<int> phys_cpus = discover_physical_cpus();
    auto worker = [&](int tid) {
        pin_current_thread_to_cpu_checked(phys_cpus[static_cast<size_t>(tid) % phys_cpus.size()]);

        AlignedBuffer src(payload_bytes);
        fill_deterministic_bytes(src.data(), payload_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ (static_cast<uint64_t>(T) << 8) ^
                                 (static_cast<uint64_t>(tid) + 2000ULL));
        AlignedBuffer recovered(payload_bytes);
        AlignedBuffer repair_scratch((K + kMcMaxOverhead) * T);
        AlignedBuffer pkt_buf((K + kMcMaxOverhead) * T);

        RaptorqEncoder* enc = raptorq_ffi_encoder_create(cp.plan, k16, T, src.data());
        if (!enc) std::abort();

        std::vector<uint32_t> rep_esis;
        rep_esis.reserve(K + kMcMaxOverhead);

        ThreadAgg local;
        for (;;) {
            uint32_t trial = next_trial.fetch_add(1, std::memory_order_relaxed);
            if (trial >= trials) break;

            std::vector<uint32_t> ids = generate_mode1_mc_trial(K, loss_rate, kMcMaxOverhead, trial);

            // Fast path: 99.999999% of RaptorQ trials succeed within K + 8 packets
            size_t batch_len = std::min<size_t>(ids.size(), static_cast<size_t>(K) + 8);
            size_t used = 0;
            int rc = RAPTORQ_FFI_NEED_MORE;

            for (int attempt = 0; attempt < 2; ++attempt) {
                rep_esis.clear();
                for (size_t i = 0; i < batch_len; ++i) {
                    if (ids[i] >= K) rep_esis.push_back(ids[i]);
                }
                if (raptorq_ffi_encoder_repair_batch(enc, rep_esis.data(), rep_esis.size(),
                                                     repair_scratch.data()) != RAPTORQ_FFI_OK) {
                    std::abort();
                }
                size_t ridx = 0;
                for (size_t i = 0; i < batch_len; ++i) {
                    const uint8_t* p = (ids[i] < K)
                        ? (src.data() + static_cast<size_t>(ids[i]) * T)
                        : (repair_scratch.data() + (ridx++) * T);
                    std::memcpy(pkt_buf.data() + i * T, p, T);
                }

                rc = raptorq_ffi_decode_incremental(
                    k16, T, ids.data(), pkt_buf.data(), batch_len,
                    recovered.data(), payload_bytes, &used);
                if (rc == RAPTORQ_FFI_OK) break;
                if (batch_len == ids.size()) break;
                batch_len = ids.size();
            }

            if (rc != RAPTORQ_FFI_OK || used < K) {
                std::fprintf(stderr, "[FATAL] RaptorQ MC did not decode trial=%u rc=%d\n", trial, rc);
                std::abort();
            }

            char ctx[128];
            std::snprintf(ctx, sizeof(ctx), "MC raptorq K=%u trial=%u", K, trial);
            verify_memcmp_or_abort(src.data(), recovered.data(), payload_bytes, ctx);

            uint32_t ov = static_cast<uint32_t>(used - K);
            if (ov > 0) ++local.fail_K;
            if (ov > 1) ++local.fail_K1;
            if (ov > 2) ++local.fail_K2;
            if (ov > local.max_ov) local.max_ov = ov;
            local.sum_ov += ov;
            ++local.verified;
        }

        raptorq_ffi_encoder_free(enc);
        aggs[static_cast<size_t>(tid)] = local;
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    uint64_t sum_ov = 0;
    for (const auto& a : aggs) {
        mc.fail_at_K_count += a.fail_K;
        mc.fail_at_K1_count += a.fail_K1;
        mc.fail_at_K2_count += a.fail_K2;
        if (a.max_ov > mc.max_overhead_pkts) mc.max_overhead_pkts = a.max_ov;
        sum_ov += a.sum_ov;
        mc.verified_trials += a.verified;
    }
    const double dt = static_cast<double>(trials);
    mc.fail_at_K_pct = 100.0 * static_cast<double>(mc.fail_at_K_count) / dt;
    mc.fail_at_K1_pct = 100.0 * static_cast<double>(mc.fail_at_K1_count) / dt;
    mc.fail_at_K2_pct = 100.0 * static_cast<double>(mc.fail_at_K2_count) / dt;
    mc.mean_overhead_pkts = static_cast<double>(sum_ov) / dt;
    mc.notes = "parallel across " + std::to_string(n_threads) + " physical cores; 100% memcmp verified";
    return mc;
}

// ============================================================================
// File-Over-Time Streaming Delivery Suite (Setup, Per-Symbol Emit, Recovery)
// ============================================================================
void run_raptorq_streaming_file_suite(
    const std::string& isa,
    PlanCache& plans,
    const BenchBudget& budget,
    bool verify_only,
    const std::string& sf_out_path,
    bool sf_append)
{
    std::unique_ptr<CsvWriter> sf_writer;
    if (!sf_out_path.empty()) {
        sf_writer.reset(new CsvWriter(sf_out_path, StreamingFileRow::header(), sf_append));
    }
    auto emit_sf = [&](const StreamingFileRow& r) {
        if (sf_writer) sf_writer->write_row(r.to_csv());
        std::fprintf(stderr,
            "  [SF raptorq/%s] %-11s K=%-5u S=%-5u %-13s st=%-18s p50=%9.2fus us/sym=%7.3f gbps=%6.3f ov=+%u v=%d\n",
            r.variant.c_str(), r.kind.c_str(), r.K, r.S, r.scenario.c_str(), r.status.c_str(),
            r.latency_p50_us, r.us_per_symbol, r.gbps, r.overhead_pkts, r.verified);
    };

    const uint32_t max_k = raptorq_ffi_max_k();
    const uint32_t max_esi = raptorq_ffi_max_esi();

    auto make_sf = [&](const char* variant, const char* kind, uint32_t K, uint32_t S,
                       uint64_t file_bytes, const char* scenario, uint32_t start_id) {
        StreamingFileRow r;
        r.codec = "raptorq";
        r.variant = variant;
        r.isa = isa;
        r.kind = kind;
        r.K = K;
        r.S = S;
        r.file_bytes = file_bytes;
        r.scenario = scenario;
        r.start_id = start_id;
        return r;
    };

    // 1) Encoder setup times: Plan::generate(K) + SourceBlockEncoder::with_encoding_plan
    struct SetupCase { uint32_t K; uint32_t S; };
    static constexpr SetupCase kVerifySetupCases[] = {
        {64, 1408}, {1024, 1408}, {65536, 1408}
    };
    static constexpr SetupCase kFullSetupCases[] = {
        {64, 1408}, {1024, 1408}, {4096, 1408}, {16384, 1408}, {65536, 1408},
        {64, 65536}, {1024, 65536}, {4096, 65536}, {16384, 65536}, {65536, 65536}
    };
    const SetupCase* setup_ptr = verify_only ? kVerifySetupCases : kFullSetupCases;
    const size_t setup_cnt = verify_only
        ? (sizeof(kVerifySetupCases) / sizeof(kVerifySetupCases[0]))
        : (sizeof(kFullSetupCases) / sizeof(kFullSetupCases[0]));

    for (size_t sci = 0; sci < setup_cnt; ++sci) {
        const auto& sc = setup_ptr[sci];
        if (sc.K > max_k) {
            auto r = make_sf("cberner_raptorq_plan", "setup", sc.K, sc.S,
                             static_cast<uint64_t>(sc.K) * sc.S, "with_plan", 0);
            r.status = "unsupported_K";
            r.notes = "RFC 6330 / cberner/raptorq max K = " + std::to_string(max_k);
            emit_sf(r);
            continue;
        }
        std::string cap_note;
        const uint16_t T = effective_symbol_size(sc.S, cap_note);
        const uint16_t k16 = static_cast<uint16_t>(sc.K);
        const uint64_t payload_bytes = static_cast<uint64_t>(sc.K) * T;
        const CachedPlan& cp = plans.get_or_generate(k16, budget);

        // One-time plan generation (reported once per K at S=1408)
        if (sc.S == 1408) {
            auto r = make_sf("cberner_raptorq_plan", "setup", sc.K, sc.S, payload_bytes, "plan_gen", 0);
            r.effective_S = T;
            r.latency_p50_us = cp.setup_us_p50;
            r.latency_p99_us = cp.setup_us_p50;
            r.us_per_symbol = cp.setup_us_p50 / static_cast<double>(sc.K);
            r.gbps = payload_gbps(payload_bytes, cp.setup_us_p50);
            r.samples = 1;
            r.verified = 1;
            r.notes = "one-time SourceBlockEncodingPlan::generate(K)";
            emit_sf(r);
        }

        AlignedBuffer src(payload_bytes);
        fill_deterministic_bytes(src.data(), payload_bytes, kSeedPayloadBase, (static_cast<uint64_t>(sc.K) << 20) ^ T);

        RaptorqEncoder* e = nullptr;
        LatencyStats st = run_timed_with_cleanup([&]() {
            e = raptorq_ffi_encoder_create(cp.plan, k16, T, src.data());
            if (!e) std::abort();
        }, [&]() { raptorq_ffi_encoder_free(e); e = nullptr; }, budget);

        auto r = make_sf("cberner_raptorq_plan", "setup", sc.K, sc.S, payload_bytes, "with_plan", 0);
        r.effective_S = T;
        r.latency_p50_us = st.p50_us;
        r.latency_p99_us = st.p99_us;
        r.us_per_symbol = st.p50_us / static_cast<double>(sc.K);
        r.gbps = payload_gbps(payload_bytes, st.p50_us);
        r.samples = st.samples;
        r.verified = 1;
        r.notes = cap_note.empty() ? "SourceBlockEncoder::with_encoding_plan" : (cap_note + "; with_encoding_plan");
        emit_sf(r);
    }

    // 2) Pure sustained per-symbol repair generation cost & ceiling
    struct EmitCase { uint32_t K; uint32_t S; const char* scenario; uint32_t start_id; uint32_t batch; };
    const std::vector<EmitCase> emit_cases = verify_only
        ? std::vector<EmitCase>{
            {64, 1408, "tier1", 64, 64},
            {1024, 1408, "tier2", 1024, 256},
            {1024, 1408, "horizon_1b", 1000000000u, 256},
        }
        : std::vector<EmitCase>{
            {64, 1408, "tier1", 64, 128},
            {1024, 1408, "tier2", 1024, 512},
            {4096, 1408, "tier2", 4096, 512},
            {16384, 1408, "tier2", 16384, 512},
            {1024, 1408, "tier3", 131072u, 512},
            {1024, 1408, "horizon_1b", 1000000000u, 512},
            {1024, 65536, "tier2", 1024, 128},
            {4096, 65536, "tier2", 4096, 128},
            {1024, 65536, "horizon_1b", 1000000000u, 128},
        };

    for (const auto& ec : emit_cases) {
        std::string cap_note;
        const uint16_t T = effective_symbol_size(ec.S, cap_note);
        const uint16_t k16 = static_cast<uint16_t>(ec.K);
        const uint64_t payload_bytes = static_cast<uint64_t>(ec.K) * T;
        if (ec.start_id + ec.batch - 1 > max_esi) {
            auto r = make_sf("cberner_raptorq_plan", "emit_symbol", ec.K, ec.S, payload_bytes, ec.scenario, ec.start_id);
            r.effective_S = T;
            r.status = "unsupported_horizon";
            r.notes = (cap_note.empty() ? "" : (cap_note + "; ")) +
                      "ESI exceeds RFC 6330 24-bit limit (max_ESI=16777215)";
            emit_sf(r);
            continue;
        }
        const CachedPlan& cp = plans.get_or_generate(k16, budget);
        AlignedBuffer src(payload_bytes);
        fill_deterministic_bytes(src.data(), payload_bytes, kSeedPayloadBase, (static_cast<uint64_t>(ec.K) << 20) ^ T);
        RaptorqEncoder* enc = raptorq_ffi_encoder_create(cp.plan, k16, T, src.data());
        if (!enc) std::abort();

        std::vector<uint32_t> esis(ec.batch);
        for (uint32_t i = 0; i < ec.batch; ++i) esis[i] = ec.start_id + i;
        AlignedBuffer out(static_cast<size_t>(ec.batch) * T);
        const uint64_t emit_bytes = static_cast<uint64_t>(ec.batch) * T;

        LatencyStats st = run_timed_guarded([&]() {
            if (raptorq_ffi_encoder_repair_batch(enc, esis.data(), esis.size(), out.data()) != RAPTORQ_FFI_OK) std::abort();
            do_not_optimize_ptr(out.data());
        }, budget);

        // Verify emitted repairs decode a lost systematic packet bit-exact
        const size_t total_check = static_cast<size_t>(ec.K - 1) + std::min<uint32_t>(ec.batch, 8u);
        std::vector<uint32_t> chk_ids;
        chk_ids.reserve(total_check);
        AlignedBuffer chk_buf(total_check * T);
        size_t pos = 0;
        for (uint32_t i = 1; i < ec.K; ++i) {
            chk_ids.push_back(i);
            std::memcpy(chk_buf.data() + (pos++) * T, src.data() + static_cast<size_t>(i) * T, T);
        }
        for (uint32_t i = 0; i < std::min<uint32_t>(ec.batch, 8u); ++i) {
            chk_ids.push_back(esis[i]);
            std::memcpy(chk_buf.data() + (pos++) * T, out.data() + static_cast<size_t>(i) * T, T);
        }
        AlignedBuffer rec(payload_bytes);
        size_t used = 0;
        if (raptorq_ffi_decode_incremental(k16, T, chk_ids.data(), chk_buf.data(), chk_ids.size(), rec.data(), payload_bytes, &used) != RAPTORQ_FFI_OK) {
            std::abort();
        }
        verify_memcmp_or_abort(src.data(), rec.data(), payload_bytes, "raptorq emit verify");
        raptorq_ffi_encoder_free(enc);

        auto r = make_sf("cberner_raptorq_plan", "emit_symbol", ec.K, ec.S, payload_bytes, ec.scenario, ec.start_id);
        r.effective_S = T;
        r.latency_p50_us = st.p50_us;
        r.latency_p99_us = st.p99_us;
        r.us_per_symbol = st.p50_us / static_cast<double>(ec.batch);
        r.mpps = (r.us_per_symbol > 0.0) ? (1.0 / r.us_per_symbol) : 0.0;
        r.gbps = payload_gbps(emit_bytes, st.p50_us);
        r.samples = st.samples;
        r.verified = 1;
        r.notes = (cap_note.empty() ? "" : (cap_note + "; ")) + "pure repair_packets() batch=" + std::to_string(ec.batch);
        emit_sf(r);

        // Matched scattered random-ID repair emission (B7 / P1-4: shared tier-aligned generator)
        {
            const uint32_t rand_n = (ec.S >= 65536u) ? 16u : 64u;
            const std::vector<uint32_t> rand_esis =
                generate_mode1_tier_random_repair_ids(ec.K, ec.start_id, rand_n, ec.S);
            bool all_in_esi = !rand_esis.empty();
            for (uint32_t id : rand_esis) {
                if (id > max_esi) { all_in_esi = false; break; }
            }
            if (all_in_esi) {
                const uint32_t actual_n = static_cast<uint32_t>(rand_esis.size());
                const uint64_t rand_bytes = static_cast<uint64_t>(actual_n) * T;
                AlignedBuffer rand_out(rand_bytes);
                RaptorqEncoder* renc = raptorq_ffi_encoder_create(cp.plan, k16, T, src.data());
                if (!renc) std::abort();

                LatencyStats rst = run_timed_guarded([&]() {
                    if (raptorq_ffi_encoder_repair_batch(renc, rand_esis.data(), rand_esis.size(), rand_out.data()) != RAPTORQ_FFI_OK) {
                        std::abort();
                    }
                    do_not_optimize_ptr(rand_out.data());
                }, budget);

                // Verify ALL actual_n emitted scattered repairs in one decode (P2-2: zero sampling)
                const uint32_t erase_n = std::min<uint32_t>(ec.K, actual_n);
                constexpr uint32_t kExtraOv = 16u;
                const size_t rcheck = static_cast<size_t>(ec.K - erase_n) + actual_n + kExtraOv;
                std::vector<uint32_t> rchk_ids;
                rchk_ids.reserve(rcheck);
                AlignedBuffer rchk_buf(rcheck * T);
                size_t rpos = 0;
                for (uint32_t i = erase_n; i < ec.K; ++i) {
                    rchk_ids.push_back(i);
                    std::memcpy(rchk_buf.data() + (rpos++) * T, src.data() + static_cast<size_t>(i) * T, T);
                }
                uint32_t max_rand_esi = ec.K;
                for (uint32_t i = 0; i < actual_n; ++i) {
                    rchk_ids.push_back(rand_esis[i]);
                    if (rand_esis[i] > max_rand_esi) max_rand_esi = rand_esis[i];
                    std::memcpy(rchk_buf.data() + (rpos++) * T, rand_out.data() + static_cast<size_t>(i) * T, T);
                }
                std::vector<uint32_t> extra_esis;
                extra_esis.reserve(kExtraOv);
                const uint32_t ov_base = (max_rand_esi + 1024u + kExtraOv <= max_esi)
                    ? (max_rand_esi + 1024u)
                    : (ec.K + 1000000u);
                for (uint32_t ov = 0; ov < kExtraOv; ++ov) extra_esis.push_back(ov_base + ov);
                AlignedBuffer extra_out(static_cast<size_t>(kExtraOv) * T);
                if (raptorq_ffi_encoder_repair_batch(renc, extra_esis.data(), extra_esis.size(), extra_out.data()) != RAPTORQ_FFI_OK) {
                    std::abort();
                }
                for (uint32_t ov = 0; ov < kExtraOv; ++ov) {
                    rchk_ids.push_back(extra_esis[ov]);
                    std::memcpy(rchk_buf.data() + (rpos++) * T, extra_out.data() + static_cast<size_t>(ov) * T, T);
                }
                AlignedBuffer rrec(payload_bytes);
                std::memset(rrec.data(), 0xA5, payload_bytes);
                size_t rused = 0;
                if (raptorq_ffi_decode_incremental(k16, T, rchk_ids.data(), rchk_buf.data(), rchk_ids.size(), rrec.data(), payload_bytes, &rused) != RAPTORQ_FFI_OK) {
                    std::abort();
                }
                verify_memcmp_or_abort(src.data(), rrec.data(), payload_bytes, "raptorq rand emit verify");
                raptorq_ffi_encoder_free(renc);

                auto rr = make_sf("cberner_raptorq_plan", "emit_symbol_random", ec.K, ec.S, payload_bytes, ec.scenario, ec.start_id);
                rr.effective_S = T;
                rr.latency_p50_us = rst.p50_us;
                rr.latency_p99_us = rst.p99_us;
                rr.us_per_symbol = rst.p50_us / static_cast<double>(actual_n);
                rr.mpps = (rr.us_per_symbol > 0.0) ? (1.0 / rr.us_per_symbol) : 0.0;
                rr.gbps = payload_gbps(rand_bytes, rst.p50_us);
                rr.samples = rst.samples;
                rr.verified = 1;
                rr.notes = (cap_note.empty() ? "" : (cap_note + "; ")) + "scattered random ESIs count=" + std::to_string(actual_n);
                emit_sf(rr);
            }
        }
    }

    // 3) Recovery speed across real-world loss patterns
    struct RecCase { const char* name; int type; double param; uint32_t start_id; };
    const std::vector<RecCase> rec_patterns = {
        {"random_1pct",  0, 0.01, 0u},
        {"random_5pct",  0, 0.05, 0u},
        {"burst_20pct",  1, 0.20, 0u},
        {"random_50pct", 0, 0.50, 0u},
        {"random_99pct", 0, 0.99, 0u},
        {"late_join_1m", 2, 1.00, 1000000u},
        {"late_join_1b", 2, 1.00, 1000000000u},
    };

    static constexpr SetupCase kVerifyRecShapes[] = {{1024, 1408}};
    static constexpr SetupCase kFullRecShapes[] = {
        {1024, 1408}, {4096, 1408}, {16384, 1408}, {1024, 65536}, {4096, 65536}
    };
    const SetupCase* rec_ptr = verify_only ? kVerifyRecShapes : kFullRecShapes;
    const size_t rec_cnt = verify_only
        ? (sizeof(kVerifyRecShapes) / sizeof(kVerifyRecShapes[0]))
        : (sizeof(kFullRecShapes) / sizeof(kFullRecShapes[0]));

    for (size_t rsi = 0; rsi < rec_cnt; ++rsi) {
        const auto& sh = rec_ptr[rsi];
        std::string cap_note;
        const uint16_t T = effective_symbol_size(sh.S, cap_note);
        const uint16_t k16 = static_cast<uint16_t>(sh.K);
        const uint64_t payload_bytes = static_cast<uint64_t>(sh.K) * T;
        const CachedPlan& cp = plans.get_or_generate(k16, budget);

        AlignedBuffer src(payload_bytes);
        fill_deterministic_bytes(src.data(), payload_bytes, kSeedPayloadBase, (static_cast<uint64_t>(sh.K) << 20) ^ T);
        AlignedBuffer rec(payload_bytes);
        RaptorqEncoder* enc = raptorq_ffi_encoder_create(cp.plan, k16, T, src.data());
        if (!enc) std::abort();

        for (const auto& pat : rec_patterns) {
            Mode1Trace tr;
            if (pat.type == 0) tr = generate_mode1_trace(sh.K, pat.param, kTraceExtraPkts, 0);
            else if (pat.type == 1) tr = generate_mode1_burst_trace(sh.K, pat.param, kTraceExtraPkts);
            else tr = generate_mode1_late_join_trace(sh.K, pat.start_id, kTraceExtraPkts);

            bool esi_ok = true;
            for (uint32_t id : tr.received_ids) {
                if (id > max_esi) { esi_ok = false; break; }
            }
            if (!esi_ok) {
                auto r = make_sf("cberner_raptorq_plan", "recovery", sh.K, sh.S, payload_bytes, pat.name, pat.start_id);
                r.effective_S = T;
                r.status = "unsupported_horizon";
                r.notes = (cap_note.empty() ? "" : (cap_note + "; ")) +
                          "ESI exceeds RFC 6330 24-bit limit (max_ESI=16777215)";
                emit_sf(r);
                continue;
            }

            std::vector<uint32_t> rep_ids;
            for (uint32_t id : tr.received_ids) if (id >= sh.K) rep_ids.push_back(id);
            AlignedBuffer rep_buf(std::max<size_t>(1, rep_ids.size()) * T);
            if (!rep_ids.empty()) {
                if (raptorq_ffi_encoder_repair_batch(enc, rep_ids.data(), rep_ids.size(), rep_buf.data()) != RAPTORQ_FFI_OK) {
                    std::abort();
                }
            }

            AlignedBuffer all_pkts(tr.received_ids.size() * T);
            size_t ri = 0;
            for (size_t i = 0; i < tr.received_ids.size(); ++i) {
                uint32_t id = tr.received_ids[i];
                const uint8_t* p = (id < sh.K) ? (src.data() + static_cast<size_t>(id) * T) : (rep_buf.data() + (ri++) * T);
                std::memcpy(all_pkts.data() + i * T, p, T);
            }
            rep_buf.release();

            size_t needed = 0;
            if (raptorq_ffi_decode_incremental(k16, T, tr.received_ids.data(), all_pkts.data(),
                                               tr.received_ids.size(), rec.data(), payload_bytes, &needed) != RAPTORQ_FFI_OK) {
                std::abort();
            }
            verify_memcmp_or_abort(src.data(), rec.data(), payload_bytes, "raptorq sf cal");

            LatencyStats st = run_timed_verified_guarded(
                [&]() { std::memset(rec.data(), 0xA5, payload_bytes); },
                [&]() {
                    if (raptorq_ffi_decode_batch(k16, T, tr.received_ids.data(), all_pkts.data(),
                                                 needed, rec.data(), payload_bytes) != RAPTORQ_FFI_OK) {
                        std::abort();
                    }
                    do_not_optimize_ptr(rec.data());
                },
                [&]() { verify_memcmp_or_abort(src.data(), rec.data(), payload_bytes, "raptorq sf timed"); },
                budget);

            auto r = make_sf("cberner_raptorq_plan", "recovery", sh.K, sh.S, payload_bytes, pat.name, pat.start_id);
            r.effective_S = T;
            r.latency_p50_us = st.p50_us;
            r.latency_p99_us = st.p99_us;
            r.us_per_symbol = st.p50_us / static_cast<double>(sh.K);
            r.gbps = payload_gbps(payload_bytes, st.p50_us);
            r.overhead_pkts = static_cast<uint32_t>(needed - sh.K);
            r.samples = st.samples;
            r.verified = 1;
            r.notes = (cap_note.empty() ? "" : (cap_note + "; ")) + "erased_sys=" + std::to_string(tr.systematic_erased);
            emit_sf(r);
        }

        raptorq_ffi_encoder_free(enc);
    }
}

} // namespace

int main(int argc, char** argv) {
    CliArgs args = parse_cli(argc, argv);

    // Capture process-initial topology ONCE BEFORE pinning the main thread (P0-1)!
    const CpuTopology& topo = initial_cpu_topology();
    const int total_phys_cores = static_cast<int>(topo.phys_cpus.size());

    const std::string isa = raptorq_ffi_isa_name();
    std::fprintf(stderr, "[bench_raptorq] ISA=%s max_K=%u max_ESI=%u cores=%d verify_only=%d mc_trials=%u\n",
                 isa.c_str(), raptorq_ffi_max_k(), raptorq_ffi_max_esi(),
                 total_phys_cores, args.verify_only ? 1 : 0, args.mc_trials);

    std::unique_ptr<CsvWriter> writer;
    if (!args.out_path.empty() && !args.sf_only) {
        writer.reset(new CsvWriter(args.out_path, Mode1Row::header(), args.append));
    }
    bool had_error = false;
    auto emit_row = [&](const Mode1Row& r) {
        if (r.status == "error") had_error = true;
        if (writer) writer->write_row(r.to_csv());
        std::fprintf(stderr,
            "  [%s/%s] t=%d %s K=%u S=%u loss=%.0f%% hor=%u status=%s setup=%.1fus enc=%.3fGB/s dec=%.3fGB/s ov=+%u v=%d (%s)\n",
            r.codec.c_str(), r.variant.c_str(), r.threads, r.scale_mode.c_str(),
            r.K, r.S, r.loss_pct, r.horizon_start_id, r.status.c_str(),
            r.setup_us_p50, r.encode_gbps, r.decode_gbps, r.overhead_pkts, r.verified, r.notes.c_str());
    };

    BenchBudget budget;
    if (args.verify_only) {
        budget.warmup_iters = 1;
        budget.min_samples = 3;
        budget.max_samples = 7;
        budget.target_total_ms = 15.0;
        budget.max_total_ms = 50.0;
    }

    pin_current_thread_to_cpu_checked(topo.phys_cpus[0]);
    PlanCache plans;

    if (!args.sf_out_path.empty() || args.sf_only) {
        run_raptorq_streaming_file_suite(isa, plans, budget, args.verify_only, args.sf_out_path, args.sf_append);
        if (args.sf_only) {
            std::fprintf(stderr, "[bench_raptorq] streaming-file DONE (100%% memcmp verified)\n");
            return 0;
        }
    }

    if (args.verify_only) {
        for (uint32_t K : {64u, 1024u}) {
            for (double loss : {0.05, 0.50, 0.99}) {
                emit_row(bench_single(isa, plans, K, 1408, loss, 0, budget));
            }
        }
        // RFC 6330 u16 cap check at S=65536 (T=65528)
        emit_row(bench_single(isa, plans, 64, 65536, 0.50, 0, budget));
        // Unsupported K check
        emit_row(bench_single(isa, plans, 65536, 1408, 0.50, 0, budget));
        // Horizon > 1M check
        emit_row(bench_single(isa, plans, 1024, 1408, 0.50, 1000000, budget));
        // Multi-stream check
        int mt = std::min(4, physical_core_count());
        emit_row(bench_multistream(isa, plans, mt, 64, 1408, 0.50, budget));
    } else {
        const std::vector<uint32_t> sizes = {1408, 65536};
        const std::vector<uint32_t> ks = {64, 1024, 4096, 16384, 50000, 65536, 262144};
        const std::vector<double> losses = {0.05, 0.50, 0.99};

        for (uint32_t S : sizes) {
            for (uint32_t K : ks) {
                for (double loss : losses) {
                    emit_row(bench_single(isa, plans, K, S, loss, 0, budget));
                }
            }
        }

        // Horizon check (> 1,000,000)
        emit_row(bench_single(isa, plans, 1024, 1408, 0.50, 1000000, budget));

        // Multi-stream scaling across physical cores
        const int max_cores = physical_core_count();
        const std::vector<int> thread_counts = {1, 8, 32, 64};
        for (uint32_t S : sizes) {
            for (uint32_t K : {1024u, 4096u}) {
                for (int t : thread_counts) {
                    if (t > max_cores) continue;
                    emit_row(bench_multistream(isa, plans, t, K, S, 0.50, budget));
                }
            }
        }
    }

    // Monte Carlo reception overhead audit
    if (!args.mc_out_path.empty() || args.verify_only) {
        std::unique_ptr<CsvWriter> mc_writer;
        if (!args.mc_out_path.empty()) {
            mc_writer.reset(new CsvWriter(args.mc_out_path, Mode1MonteCarloRow::header(), args.mc_append));
        }
        auto emit_mc = [&](const Mode1MonteCarloRow& r) {
            if (mc_writer) mc_writer->write_row(r.to_csv());
            std::fprintf(stderr,
                "  [MC %s/%s] K=%u S=%u trials=%u fail@K=%.3f%% fail@K+1=%.3f%% fail@K+2=%.3f%% max=+%u mean=+%.4f verified=%u/%u\n",
                r.codec.c_str(), r.variant.c_str(), r.K, r.S, r.trials,
                r.fail_at_K_pct, r.fail_at_K1_pct, r.fail_at_K2_pct,
                r.max_overhead_pkts, r.mean_overhead_pkts, r.verified_trials, r.trials);
        };
        for (uint32_t K : {64u, 1024u}) {
            emit_mc(run_montecarlo(plans, K, 1408, 0.50, args.mc_trials, budget));
        }
    }

    if (had_error) {
        std::fprintf(stderr, "[FATAL] bench_raptorq encountered one or more status=error rows!\n");
        return 1;
    }
    std::fprintf(stderr, "[bench_raptorq] DONE (100%% memcmp verified)\n");
    return 0;
}
