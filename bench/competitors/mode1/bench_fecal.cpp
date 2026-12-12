#include "fecal.h"

#include "bench_harness.hpp"
#include "common_traces.hpp"
#include "csv_schema.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace serval_bench;

namespace {

constexpr uint32_t kTraceExtraPkts = 64;
constexpr uint32_t kMcMaxOverhead = 64;
// FecalCommon.cpp allocates GrowingAlignedByteMatrix with 32-bit `AllocatedRows * AllocatedColumns`.
// Above ~60,000 erasures the 32-bit product overflows!
constexpr uint32_t kFecalMaxSafeErasures = 60000;
// Guard dense O(E^3) + O(E^2*S) + O(E*K*S/8) solver when estimated byte-ops exceed ~400 GB (>20-60s/iter)
constexpr double kMaxFecalSingleWorkBytes = 400.0e9;
constexpr double kMaxFecalMultiWorkBytes = 4000.0e9;

std::string detect_fecal_isa() {
#if defined(__AVX2__)
    return "avx2";
#elif defined(__SSSE3__)
    return "ssse3";
#else
    return "scalar";
#endif
}

double estimate_fecal_work_bytes(uint32_t K, uint32_t S, uint32_t E) {
    double dE = static_cast<double>(E);
    double dK = static_cast<double>(K);
    double dS = static_cast<double>(S);
    // Gaussian elimination: ~E^3 / 3 byte muladds
    // LowerTriangle + BackSub: ~E^2 * S byte muladds
    // Encoder + EliminateOriginal: ~2 * E * (K/8) * S byte XORs
    return (dE * dE * dE / 3.0) + (dE * dE * dS) + (dE * (dK / 8.0) * dS);
}

template <typename TimedFn, typename CleanupFn>
LatencyStats run_timed_with_prep_cleanup(
    TimedFn&& timed_fn,
    CleanupFn&& prep_or_cleanup_fn,
    const BenchBudget& budget)
{
    prep_or_cleanup_fn();
    auto t0 = Clock::now();
    timed_fn();
    auto t1 = Clock::now();
    double first_us = elapsed_us(t0, t1);
    double first_ms = first_us * 1e-3;

    if (first_ms > 15000.0) {
        return compute_stats({first_us});
    }

    int extra_warmup = (first_ms < 50.0) ? (budget.warmup_iters - 1)
                     : (first_ms < 500.0 ? 1 : 0);
    for (int w = 0; w < extra_warmup; ++w) {
        prep_or_cleanup_fn();
        timed_fn();
    }

    int min_s = budget.min_samples;
    if (first_ms > 1000.0) min_s = 3;
    else if (first_ms > 200.0) min_s = 5;
    else if (first_ms < 2.0) min_s = std::max(min_s, 101);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::min(budget.max_samples, 512)));
    double accum_ms = 0.0;

    for (int i = 0; i < budget.max_samples; ++i) {
        prep_or_cleanup_fn();
        auto s0 = Clock::now();
        timed_fn();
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
};

CliArgs parse_cli(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[FATAL] Missing value for --out\n");
                std::exit(2);
            }
            a.out_path = argv[++i];
        } else if (arg == "--append") {
            a.append = true;
        } else if (arg == "--mc-out") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[FATAL] Missing value for --mc-out\n");
                std::exit(2);
            }
            a.mc_out_path = argv[++i];
        } else if (arg == "--mc-append") {
            a.mc_append = true;
        } else if (arg == "--mc-trials") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[FATAL] Missing value for --mc-trials\n");
                std::exit(2);
            }
            const char* raw = argv[++i];
            bool all_digits = (raw != nullptr && raw[0] != '\0');
            for (const char* p = raw; all_digits && *p != '\0'; ++p) {
                if (*p < '0' || *p > '9') all_digits = false;
            }
            if (!all_digits) {
                std::fprintf(stderr, "[FATAL] Invalid --mc-trials value: %s (expected 1..10000000)\n",
                             raw ? raw : "");
                std::exit(2);
            }
            errno = 0;
            char* end = nullptr;
            unsigned long long v = std::strtoull(raw, &end, 10);
            if (errno != 0 || end == raw || *end != '\0' || v < 1ULL || v > 10000000ULL) {
                std::fprintf(stderr, "[FATAL] Invalid --mc-trials value: %s (expected 1..10000000)\n", raw);
                std::exit(2);
            }
            a.mc_trials = static_cast<uint32_t>(v);
            a.mc_trials_set = true;
        } else if (arg == "--verify-only") {
            a.verify_only = true;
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
    r.codec = "fecal";
    r.variant = "fecal_siamese_block";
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
// Fecal Single-Core Benchmark
// ============================================================================
Mode1Row bench_single(
    const std::string& isa,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    uint32_t horizon_start_id,
    const BenchBudget& budget)
{
    Mode1Row row = make_base_row(isa, 1, "single_stream", K, S, loss_rate, horizon_start_id);

    Mode1Trace trace = generate_mode1_trace(K, loss_rate, kTraceExtraPkts, horizon_start_id);
    const uint32_t E = trace.systematic_erased;

    if (E >= kFecalMaxSafeErasures) {
        row.status = "unsupported_K";
        row.notes = "Fecal 32-bit matrix allocation overflow at E=" + std::to_string(E) +
                    " erasures (AllocatedRows*AllocatedColumns >= 2^32)";
        return row;
    }

    const double work_bytes = estimate_fecal_work_bytes(K, S, E);
    if (work_bytes > kMaxFecalSingleWorkBytes) {
        row.status = "skipped_slow";
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=%u est_work=%.0fGB (>60s/iter)",
                      E, work_bytes / 1e9);
        row.notes = buf;
        return row;
    }

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    AlignedBuffer src(msg_bytes);
    fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S);
    AlignedBuffer recovered(msg_bytes);

    std::vector<void*> input_ptrs(K);
    for (uint32_t i = 0; i < K; ++i) {
        input_ptrs[i] = src.data() + static_cast<size_t>(i) * S;
    }

    // 1. Setup: fecal_encoder_create (computes 8x3 lane sums)
    FecalEncoder tmp_enc = nullptr;
    BenchBudget setup_budget = budget;
    setup_budget.max_samples = std::min(budget.max_samples, 101);
    LatencyStats setup_stats = run_timed_with_prep_cleanup(
        [&]() {
            tmp_enc = fecal_encoder_create(K, input_ptrs.data(), msg_bytes);
            if (!tmp_enc) {
                std::fprintf(stderr, "[FATAL] fecal_encoder_create failed K=%u S=%u\n", K, S);
                std::abort();
            }
        },
        [&]() {
            if (tmp_enc) {
                fecal_free(tmp_enc);
                tmp_enc = nullptr;
            }
        },
        setup_budget);
    if (tmp_enc) {
        fecal_free(tmp_enc);
        tmp_enc = nullptr;
    }
    row.setup_us_p50 = setup_stats.p50_us;

    // 2. Calibration: encode candidate repairs and find exact needed count
    std::vector<uint32_t> all_repair_ids;
    std::vector<int64_t> trace_to_repair(trace.received_ids.size(), -1);
    for (size_t i = 0; i < trace.received_ids.size(); ++i) {
        if (trace.received_ids[i] >= K) {
            trace_to_repair[i] = static_cast<int64_t>(all_repair_ids.size());
            all_repair_ids.push_back(trace.received_ids[i]);
        }
    }

    AlignedBuffer cal_repairs(std::max<size_t>(1, all_repair_ids.size()) * S);
    {
        FecalEncoder enc = fecal_encoder_create(K, input_ptrs.data(), msg_bytes);
        if (!enc) {
            row.status = "error";
            row.notes = "fecal_encoder_create failed";
            return row;
        }
        for (size_t i = 0; i < all_repair_ids.size(); ++i) {
            FecalSymbol sym;
            sym.Data = cal_repairs.data() + i * S;
            sym.Bytes = S;
            sym.Index = all_repair_ids[i] - K; // 0-based recovery index
            int rc = fecal_encode(enc, &sym);
            if (rc != Fecal_Success) {
                fecal_free(enc);
                row.status = (horizon_start_id > 0 && rc == Fecal_InvalidInput)
                    ? "unsupported_horizon" : "error";
                row.notes = "fecal_encode failed rc=" + std::to_string(rc);
                return row;
            }
        }
        fecal_free(enc);
    }

    // Mutatable copy of recovery buffers for calibration decode
    AlignedBuffer cal_scratch(std::max<size_t>(1, all_repair_ids.size()) * S);
    if (!all_repair_ids.empty()) {
        std::memcpy(cal_scratch.data(), cal_repairs.data(), all_repair_ids.size() * S);
    }

    FecalDecoder dec = fecal_decoder_create(K, msg_bytes);
    if (!dec) {
        row.status = "error";
        row.notes = "fecal_decoder_create failed";
        return row;
    }

    size_t needed = 0;
    int drc = Fecal_NeedMoreData;
    RecoveredSymbols rec_syms{};
    for (size_t i = 0; i < trace.received_ids.size(); ++i) {
        uint32_t id = trace.received_ids[i];
        FecalSymbol sym;
        sym.Bytes = S;
        if (id < K) {
            sym.Index = id;
            sym.Data = src.data() + static_cast<size_t>(id) * S;
            if (fecal_decoder_add_original(dec, &sym) != Fecal_Success) {
                fecal_free(dec);
                row.status = "error";
                row.notes = "fecal_decoder_add_original failed";
                return row;
            }
        } else {
            sym.Index = id - K;
            sym.Data = cal_scratch.data() + static_cast<size_t>(trace_to_repair[i]) * S;
            int arc = fecal_decoder_add_recovery(dec, &sym);
            if (arc != Fecal_Success) {
                fecal_free(dec);
                row.status = (horizon_start_id > 0 && arc == Fecal_InvalidInput)
                    ? "unsupported_horizon" : "error";
                row.notes = "fecal_decoder_add_recovery failed rc=" + std::to_string(arc);
                return row;
            }
        }
        if (i + 1 >= K) {
            drc = fecal_decode(dec, &rec_syms);
            if (drc == Fecal_Success) {
                needed = i + 1;
                break;
            }
            if (drc != Fecal_NeedMoreData) {
                fecal_free(dec);
                row.status = (horizon_start_id > 0 && drc == Fecal_InvalidInput)
                    ? "unsupported_horizon" : "error";
                row.notes = "fecal_decode failed rc=" + std::to_string(drc);
                return row;
            }
        }
    }

    if (drc != Fecal_Success || needed < K) {
        fecal_free(dec);
        row.status = (horizon_start_id > 0 && drc == Fecal_NeedMoreData)
            ? "unsupported_horizon" : "error";
        row.notes = "fecal_decode did not converge within K+64 packets";
        return row;
    }

    std::memset(recovered.data(), 0, msg_bytes);
    for (uint32_t i = 0; i < K; ++i) {
        FecalSymbol sym{};
        if (fecal_decoder_get(dec, i, &sym) != Fecal_Success || !sym.Data || sym.Bytes != S) {
            fecal_free(dec);
            row.status = "error";
            row.notes = "fecal_decoder_get failed";
            return row;
        }
        std::memcpy(recovered.data() + static_cast<size_t>(i) * S, sym.Data, S);
    }
    fecal_free(dec);
    cal_scratch.release();
    cal_repairs.release();

    char ctx[160];
    std::snprintf(ctx, sizeof(ctx), "fecal cal K=%u S=%u loss=%.1f hor=%u",
                  K, S, loss_rate * 100.0, horizon_start_id);
    verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);

    row.overhead_pkts = static_cast<uint32_t>(needed - K);

    // 3. Timed encode: fecal_encoder_create + generate all needed recovery packets
    std::vector<uint32_t> needed_repair_ids;
    needed_repair_ids.reserve(needed);
    for (size_t i = 0; i < needed; ++i) {
        if (trace.received_ids[i] >= K) needed_repair_ids.push_back(trace.received_ids[i]);
    }
    AlignedBuffer pristine_repairs(std::max<size_t>(1, needed_repair_ids.size()) * S);

    FecalEncoder timed_enc = nullptr;
    LatencyStats enc_stats = run_timed_with_prep_cleanup(
        [&]() {
            timed_enc = fecal_encoder_create(K, input_ptrs.data(), msg_bytes);
            if (!timed_enc) std::abort();
            for (size_t i = 0; i < needed_repair_ids.size(); ++i) {
                FecalSymbol sym;
                sym.Data = pristine_repairs.data() + i * S;
                sym.Bytes = S;
                sym.Index = needed_repair_ids[i] - K;
                if (fecal_encode(timed_enc, &sym) != Fecal_Success) std::abort();
            }
            do_not_optimize_ptr(pristine_repairs.data());
        },
        [&]() {
            if (timed_enc) {
                fecal_free(timed_enc);
                timed_enc = nullptr;
            }
        },
        budget);
    if (timed_enc) {
        fecal_free(timed_enc);
        timed_enc = nullptr;
    }

    // 4. Timed decode: poison output + restore pristine recovery scratch BEFORE timer,
    //    and free decoder + bit-exact memcmp AFTER timer on EVERY single warmup & timed iteration!
    std::snprintf(ctx, sizeof(ctx), "fecal timed K=%u S=%u loss=%.1f hor=%u",
                  K, S, loss_rate * 100.0, horizon_start_id);
    AlignedBuffer recovery_scratch(std::max<size_t>(1, needed_repair_ids.size()) * S);
    FecalDecoder timed_dec = nullptr;
    LatencyStats dec_stats = run_timed_verified_guarded(
        [&]() {
            if (timed_dec) {
                fecal_free(timed_dec);
                timed_dec = nullptr;
            }
            std::memset(recovered.data(), 0xA5, msg_bytes);
            if (!needed_repair_ids.empty()) {
                std::memcpy(recovery_scratch.data(), pristine_repairs.data(),
                            needed_repair_ids.size() * S);
            }
        },
        [&]() {
            timed_dec = fecal_decoder_create(K, msg_bytes);
            if (!timed_dec) std::abort();
            size_t ridx = 0;
            for (size_t i = 0; i < needed; ++i) {
                uint32_t id = trace.received_ids[i];
                FecalSymbol sym;
                sym.Bytes = S;
                if (id < K) {
                    sym.Index = id;
                    sym.Data = src.data() + static_cast<size_t>(id) * S;
                    if (fecal_decoder_add_original(timed_dec, &sym) != Fecal_Success) std::abort();
                } else {
                    sym.Index = id - K;
                    sym.Data = recovery_scratch.data() + (ridx++) * S;
                    if (fecal_decoder_add_recovery(timed_dec, &sym) != Fecal_Success) std::abort();
                }
            }
            RecoveredSymbols rs{};
            if (fecal_decode(timed_dec, &rs) != Fecal_Success) {
                std::fprintf(stderr, "[FATAL] fecal_decode timed failed\n");
                std::abort();
            }
            for (uint32_t i = 0; i < K; ++i) {
                FecalSymbol sym{};
                if (fecal_decoder_get(timed_dec, i, &sym) != Fecal_Success) std::abort();
                std::memcpy(recovered.data() + static_cast<size_t>(i) * S, sym.Data, S);
            }
            do_not_optimize_ptr(recovered.data());
        },
        [&]() {
            if (timed_dec) {
                fecal_free(timed_dec);
                timed_dec = nullptr;
            }
            verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);
        },
        budget);
    if (timed_dec) {
        fecal_free(timed_dec);
        timed_dec = nullptr;
    }

    row.status = "ok";
    row.encode_us_p50 = enc_stats.p50_us;
    row.encode_us_p99 = enc_stats.p99_us;
    row.encode_gbps = payload_gbps(msg_bytes, enc_stats.p50_us);
    row.decode_us_p50 = dec_stats.p50_us;
    row.decode_us_p99 = dec_stats.p99_us;
    row.decode_gbps = payload_gbps(msg_bytes, dec_stats.p50_us);
    row.samples = std::min(enc_stats.samples, dec_stats.samples);
    row.verified = 1;
    row.notes = "E=" + std::to_string(E) + " erasures; repairs=" + std::to_string(needed_repair_ids.size());
    return row;
}

// ============================================================================
// Multi-Stream Scaling across Physical Cores 0..threads-1
// ============================================================================
Mode1Row bench_multistream(
    const std::string& isa,
    int threads,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    const BenchBudget& budget)
{
    Mode1Row row = make_base_row(isa, threads, "multi_stream", K, S, loss_rate, 0);

    Mode1Trace trace = generate_mode1_trace(K, loss_rate, kTraceExtraPkts, 0);
    const uint32_t E = trace.systematic_erased;
    const double single_work = estimate_fecal_work_bytes(K, S, E);
    if (single_work > kMaxFecalSingleWorkBytes ||
        static_cast<double>(threads) * single_work > kMaxFecalMultiWorkBytes) {
        row.status = "skipped_slow";
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "O(E^3)+O(E^2*S) dense multi-stream infeasible: t=%d E=%u agg_work=%.0fGB",
                      threads, E, (static_cast<double>(threads) * single_work) / 1e9);
        row.notes = buf;
        return row;
    }

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const uint64_t total_payload = msg_bytes * static_cast<uint64_t>(threads);

    // Calibrate needed count on 1 stream
    size_t needed = 0;
    {
        AlignedBuffer cal_src(msg_bytes);
        fill_deterministic_bytes(cal_src.data(), msg_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ S);
        std::vector<void*> ptrs(K);
        for (uint32_t i = 0; i < K; ++i) ptrs[i] = cal_src.data() + static_cast<size_t>(i) * S;

        std::vector<uint32_t> all_rep;
        std::vector<int64_t> t2r(trace.received_ids.size(), -1);
        for (size_t i = 0; i < trace.received_ids.size(); ++i) {
            if (trace.received_ids[i] >= K) {
                t2r[i] = static_cast<int64_t>(all_rep.size());
                all_rep.push_back(trace.received_ids[i]);
            }
        }
        AlignedBuffer cal_rep(std::max<size_t>(1, all_rep.size()) * S);
        FecalEncoder e = fecal_encoder_create(K, ptrs.data(), msg_bytes);
        if (!e) {
            row.status = "error";
            row.notes = "fecal multistream calibration encoder_create failed";
            return row;
        }
        for (size_t i = 0; i < all_rep.size(); ++i) {
            FecalSymbol sym{cal_rep.data() + i * S, S, all_rep[i] - K};
            if (fecal_encode(e, &sym) != Fecal_Success) {
                fecal_free(e);
                row.status = "error";
                row.notes = "fecal multistream calibration encode failed";
                return row;
            }
        }
        fecal_free(e);

        FecalDecoder d = fecal_decoder_create(K, msg_bytes);
        if (!d) {
            row.status = "error";
            row.notes = "fecal multistream calibration decoder_create failed";
            return row;
        }
        RecoveredSymbols rs{};
        for (size_t i = 0; i < trace.received_ids.size(); ++i) {
            uint32_t id = trace.received_ids[i];
            if (id < K) {
                FecalSymbol sym{cal_src.data() + static_cast<size_t>(id) * S, S, id};
                if (fecal_decoder_add_original(d, &sym) != Fecal_Success) break;
            } else {
                FecalSymbol sym{cal_rep.data() + static_cast<size_t>(t2r[i]) * S, S, id - K};
                if (fecal_decoder_add_recovery(d, &sym) != Fecal_Success) break;
            }
            if (i + 1 >= K && fecal_decode(d, &rs) == Fecal_Success) {
                needed = i + 1;
                break;
            }
        }
        fecal_free(d);
    }
    if (needed < K) {
        row.status = "error";
        row.notes = "fecal multistream calibration failed";
        return row;
    }
    row.overhead_pkts = static_cast<uint32_t>(needed - K);

    std::vector<uint32_t> needed_repair_ids;
    for (size_t i = 0; i < needed; ++i) {
        if (trace.received_ids[i] >= K) needed_repair_ids.push_back(trace.received_ids[i]);
    }

    const std::vector<int> phys_cpus = discover_physical_cpus();
    SpinBarrier barrier_start(threads);
    SpinBarrier barrier_end(threads);
    std::atomic<int> enc_iters{0};
    std::atomic<int> dec_iters{0};
    std::vector<double> enc_samples;
    std::vector<double> dec_samples;
    std::atomic<int> verified_threads{0};
    std::atomic<int> pinned_ok{0};

    auto worker = [&](int tid) {
        if (pin_current_thread_to_cpu_checked(phys_cpus[static_cast<size_t>(tid) % phys_cpus.size()])) {
            pinned_ok.fetch_add(1, std::memory_order_relaxed);
        }

        AlignedBuffer src(msg_bytes);
        fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ (static_cast<uint64_t>(S) << 8) ^ static_cast<uint64_t>(tid));
        std::vector<void*> ptrs(K);
        for (uint32_t i = 0; i < K; ++i) ptrs[i] = src.data() + static_cast<size_t>(i) * S;

        AlignedBuffer pristine_repairs(std::max<size_t>(1, needed_repair_ids.size()) * S);
        AlignedBuffer recovery_scratch(std::max<size_t>(1, needed_repair_ids.size()) * S);
        AlignedBuffer recovered(msg_bytes);

        auto do_encode_once = [&]() {
            FecalEncoder e = fecal_encoder_create(K, ptrs.data(), msg_bytes);
            if (!e) std::abort();
            for (size_t i = 0; i < needed_repair_ids.size(); ++i) {
                FecalSymbol sym{pristine_repairs.data() + i * S, S, needed_repair_ids[i] - K};
                if (fecal_encode(e, &sym) != Fecal_Success) std::abort();
            }
            do_not_optimize_ptr(pristine_repairs.data());
            fecal_free(e);
        };

        // Synchronized encode using barrier-returned common timestamps (A-02)
        const auto p0 = barrier_start.arrive_and_wait();
        do_encode_once();
        const auto p1 = barrier_end.arrive_and_wait();
        if (tid == 0) {
            double ms = elapsed_us(p0, p1) * 1e-3;
            int n = static_cast<int>(budget.target_total_ms / std::max(ms, 0.05));
            n = std::max(budget.min_samples, std::min(budget.max_samples, n));
            if (ms > 500.0) n = std::min(n, 5);
            if (ms > 1500.0) n = 3;
            if (ms > 15000.0) n = 1;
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

        auto do_decode_once = [&]() {
            FecalDecoder d = fecal_decoder_create(K, msg_bytes);
            if (!d) std::abort();
            size_t ridx = 0;
            for (size_t i = 0; i < needed; ++i) {
                uint32_t id = trace.received_ids[i];
                if (id < K) {
                    FecalSymbol sym{src.data() + static_cast<size_t>(id) * S, S, id};
                    if (fecal_decoder_add_original(d, &sym) != Fecal_Success) std::abort();
                } else {
                    FecalSymbol sym{recovery_scratch.data() + (ridx++) * S, S, id - K};
                    if (fecal_decoder_add_recovery(d, &sym) != Fecal_Success) std::abort();
                }
            }
            RecoveredSymbols rs{};
            if (fecal_decode(d, &rs) != Fecal_Success) std::abort();
            for (uint32_t i = 0; i < K; ++i) {
                FecalSymbol sym{};
                if (fecal_decoder_get(d, i, &sym) != Fecal_Success) std::abort();
                std::memcpy(recovered.data() + static_cast<size_t>(i) * S, sym.Data, S);
            }
            do_not_optimize_ptr(recovered.data());
            fecal_free(d);
        };

        auto poison_and_restore = [&]() {
            std::memset(recovered.data(), 0xA5, msg_bytes);
            if (!needed_repair_ids.empty()) {
                std::memcpy(recovery_scratch.data(), pristine_repairs.data(),
                            needed_repair_ids.size() * S);
            }
        };

        char ctx[160];
        std::snprintf(ctx, sizeof(ctx), "fecal multistream t=%d/%d K=%u S=%u",
                      tid, threads, K, S);

        // Synchronized decode: poison+restore strictly before barrier_start, memcmp after barrier_end!
        poison_and_restore();
        const auto dp0 = barrier_start.arrive_and_wait();
        do_decode_once();
        const auto dp1 = barrier_end.arrive_and_wait();
        verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);
        if (tid == 0) {
            double ms = elapsed_us(dp0, dp1) * 1e-3;
            int n = static_cast<int>(budget.target_total_ms / std::max(ms, 0.05));
            n = std::max(budget.min_samples, std::min(budget.max_samples, n));
            if (ms > 500.0) n = std::min(n, 5);
            if (ms > 1500.0) n = 3;
            if (ms > 15000.0) n = 1;
            dec_iters.store(n, std::memory_order_release);
            dec_samples.reserve(static_cast<size_t>(n));
        }
        barrier_start.arrive_and_wait();
        int n_dec = dec_iters.load(std::memory_order_acquire);
        for (int i = 0; i < n_dec; ++i) {
            poison_and_restore();
            const auto s0 = barrier_start.arrive_and_wait();
            do_decode_once();
            const auto s1 = barrier_end.arrive_and_wait();
            verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);
            if (tid == 0) dec_samples.push_back(elapsed_us(s0, s1));
        }

        verified_threads.fetch_add(1, std::memory_order_relaxed);
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    if (verified_threads.load() != threads) std::abort();

#ifdef __linux__
    if (pinned_ok.load(std::memory_order_relaxed) != threads) {
        row.status = "error";
        row.verified = 0;
        row.notes = "pin_failed=" + std::to_string(threads - pinned_ok.load(std::memory_order_relaxed)) +
                    "/" + std::to_string(threads);
        return row;
    }
#endif

    LatencyStats es = compute_stats(std::move(enc_samples));
    LatencyStats ds = compute_stats(std::move(dec_samples));

    row.status = "ok";
    row.encode_us_p50 = es.p50_us;
    row.encode_us_p99 = es.p99_us;
    row.encode_gbps = payload_gbps(total_payload, es.p50_us);
    row.decode_us_p50 = ds.p50_us;
    row.decode_us_p99 = ds.p99_us;
    row.decode_gbps = payload_gbps(total_payload, ds.p50_us);
    row.samples = std::min(es.samples, ds.samples);
    row.verified = 1;
    row.notes = "aggregate across " + std::to_string(threads) + " pinned physical cores";
    return row;
}

// ============================================================================
// Optional Parallel Monte Carlo (if --mc-out is explicitly requested)
// ============================================================================
Mode1MonteCarloRow run_montecarlo(uint32_t K, uint32_t S, double loss_rate, uint32_t trials) {
    Mode1MonteCarloRow mc;
    mc.codec = "fecal";
    mc.variant = "fecal_siamese_block";
    mc.K = K;
    mc.S = S;
    mc.loss_pct = loss_rate * 100.0;
    mc.trials = trials;

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const std::vector<int> phys_cpus = discover_physical_cpus();
    const int n_threads = static_cast<int>(std::min<uint64_t>(
        static_cast<uint64_t>(phys_cpus.size()), std::max<uint64_t>(1u, trials)));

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

    auto worker = [&](int tid) {
        pin_current_thread_to_cpu_checked(phys_cpus[static_cast<size_t>(tid) % phys_cpus.size()]);

        AlignedBuffer src(msg_bytes);
        fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ (static_cast<uint64_t>(S) << 8) ^
                                 (static_cast<uint64_t>(tid) + 3000ULL));
        std::vector<void*> ptrs(K);
        for (uint32_t i = 0; i < K; ++i) ptrs[i] = src.data() + static_cast<size_t>(i) * S;

        FecalEncoder enc = fecal_encoder_create(K, ptrs.data(), msg_bytes);
        if (!enc) std::abort();

        AlignedBuffer repair_buf((K + kMcMaxOverhead) * S);
        AlignedBuffer recovered(msg_bytes);

        ThreadAgg local;
        for (;;) {
            uint32_t trial = next_trial.fetch_add(1, std::memory_order_relaxed);
            if (trial >= trials) break;

            std::vector<uint32_t> ids = generate_mode1_mc_trial(K, loss_rate, kMcMaxOverhead, trial);
            FecalDecoder dec = fecal_decoder_create(K, msg_bytes);
            if (!dec) std::abort();

            size_t ridx = 0;
            uint32_t ov = 0;
            bool solved = false;
            RecoveredSymbols rs{};

            for (size_t i = 0; i < ids.size(); ++i) {
                uint32_t id = ids[i];
                if (id < K) {
                    FecalSymbol sym{src.data() + static_cast<size_t>(id) * S, S, id};
                    if (fecal_decoder_add_original(dec, &sym) != Fecal_Success) std::abort();
                } else {
                    uint8_t* dst = repair_buf.data() + (ridx++) * S;
                    FecalSymbol esym{dst, S, id - K};
                    if (fecal_encode(enc, &esym) != Fecal_Success) std::abort();
                    if (fecal_decoder_add_recovery(dec, &esym) != Fecal_Success) std::abort();
                }
                if (i + 1 >= K) {
                    int rc = fecal_decode(dec, &rs);
                    if (rc == Fecal_Success) {
                        ov = static_cast<uint32_t>((i + 1) - K);
                        solved = true;
                        break;
                    }
                    if (rc != Fecal_NeedMoreData) std::abort();
                }
            }
            if (!solved) {
                std::fprintf(stderr, "[FATAL] MC fecal did not solve trial=%u\n", trial);
                std::abort();
            }
            for (uint32_t i = 0; i < K; ++i) {
                FecalSymbol sym{};
                if (fecal_decoder_get(dec, i, &sym) != Fecal_Success) std::abort();
                std::memcpy(recovered.data() + static_cast<size_t>(i) * S, sym.Data, S);
            }
            fecal_free(dec);

            char ctx[128];
            std::snprintf(ctx, sizeof(ctx), "MC fecal K=%u trial=%u", K, trial);
            verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);

            if (ov > 0) ++local.fail_K;
            if (ov > 1) ++local.fail_K1;
            if (ov > 2) ++local.fail_K2;
            if (ov > local.max_ov) local.max_ov = ov;
            local.sum_ov += ov;
            ++local.verified;
        }

        fecal_free(enc);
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

} // namespace

int main(int argc, char** argv) {
    CliArgs args = parse_cli(argc, argv);

    if (fecal_init() != Fecal_Success) {
        std::fprintf(stderr, "[FATAL] fecal_init() failed\n");
        return 1;
    }

    const std::string isa = detect_fecal_isa();
    std::fprintf(stderr, "[bench_fecal] ISA=%s cores=%d verify_only=%d\n",
                 isa.c_str(), physical_core_count(), args.verify_only ? 1 : 0);

    std::unique_ptr<CsvWriter> writer;
    if (!args.out_path.empty()) {
        writer.reset(new CsvWriter(args.out_path, Mode1Row::header(), args.append));
    }
    bool had_error = false;
    int verified_ok = 0;
    auto emit_row = [&](const Mode1Row& r) {
        if (writer) writer->write_row(r.to_csv());
        std::fprintf(stderr,
            "  [%s/%s] t=%d %s K=%u S=%u loss=%.0f%% hor=%u status=%s setup=%.1fus enc=%.3fGB/s dec=%.3fGB/s ov=+%u v=%d (%s)\n",
            r.codec.c_str(), r.variant.c_str(), r.threads, r.scale_mode.c_str(),
            r.K, r.S, r.loss_pct, r.horizon_start_id, r.status.c_str(),
            r.setup_us_p50, r.encode_gbps, r.decode_gbps, r.overhead_pkts, r.verified, r.notes.c_str());
        if (r.status == "ok") {
            if (r.verified == 1) {
                ++verified_ok;
            } else {
                had_error = true;
            }
        } else if (r.status == "unsupported_K" || r.status == "unsupported_S" ||
                   r.status == "unsupported_horizon" || r.status == "skipped_slow") {
            if (r.verified != 0) had_error = true;
        } else {
            had_error = true;
        }
    };

    BenchBudget budget;
    if (args.verify_only) {
        budget.warmup_iters = 1;
        budget.min_samples = 3;
        budget.max_samples = 7;
        budget.target_total_ms = 15.0;
        budget.max_total_ms = 50.0;
    }

    const std::vector<int> phys_cpus = discover_physical_cpus();
#ifdef __linux__
    if (!pin_current_thread_to_cpu_checked(phys_cpus[0])) {
        std::fprintf(stderr, "[FATAL] bench_fecal failed to pin main thread to CPU %d\n", phys_cpus[0]);
        return 1;
    }
#else
    (void)pin_current_thread_to_cpu_checked(phys_cpus[0]);
#endif

    if (args.verify_only) {
        for (double loss : {0.05, 0.50, 0.99}) {
            emit_row(bench_single(isa, 64, 1408, loss, 0, budget));
        }
        emit_row(bench_single(isa, 1024, 1408, 0.05, 0, budget));
        emit_row(bench_single(isa, 1024, 1408, 0.50, 0, budget));
        emit_row(bench_single(isa, 64, 65536, 0.50, 0, budget));
        // Guard checks (skipped_slow & unsupported_K)
        emit_row(bench_single(isa, 50000, 1408, 0.50, 0, budget));
        emit_row(bench_single(isa, 262144, 1408, 0.50, 0, budget));
        // Horizon > 1M check
        emit_row(bench_single(isa, 1024, 1408, 0.50, 1000000, budget));
        // Multi-stream check
        int mt = std::min(4, physical_core_count());
        emit_row(bench_multistream(isa, mt, 64, 1408, 0.50, budget));
    } else {
        const std::vector<uint32_t> sizes = {1408, 65536};
        const std::vector<uint32_t> ks = {64, 1024, 4096, 16384, 50000, 65536, 262144};
        const std::vector<double> losses = {0.05, 0.50, 0.99};

        for (uint32_t S : sizes) {
            for (uint32_t K : ks) {
                for (double loss : losses) {
                    emit_row(bench_single(isa, K, S, loss, 0, budget));
                }
            }
        }

        // Horizon check (> 1,000,000)
        emit_row(bench_single(isa, 1024, 1408, 0.50, 1000000, budget));

        // Multi-stream scaling across physical cores
        const int max_cores = physical_core_count();
        const std::vector<int> thread_counts = {1, 8, 32, 64};
        for (uint32_t S : sizes) {
            for (uint32_t K : {1024u, 4096u}) {
                for (int t : thread_counts) {
                    if (t > max_cores) continue;
                    emit_row(bench_multistream(isa, t, K, S, 0.50, budget));
                }
            }
        }
    }

    if (!args.mc_out_path.empty()) {
        CsvWriter mc_writer(args.mc_out_path, Mode1MonteCarloRow::header(), args.mc_append);
        for (uint32_t K : {64u, 1024u}) {
            auto r = run_montecarlo(K, 1408, 0.50, args.mc_trials);
            mc_writer.write_row(r.to_csv());
            std::fprintf(stderr,
                "  [MC %s/%s] K=%u S=%u trials=%u fail@K=%.3f%% fail@K+1=%.3f%% fail@K+2=%.3f%% max=+%u mean=+%.4f verified=%u/%u\n",
                r.codec.c_str(), r.variant.c_str(), r.K, r.S, r.trials,
                r.fail_at_K_pct, r.fail_at_K1_pct, r.fail_at_K2_pct,
                r.max_overhead_pkts, r.mean_overhead_pkts, r.verified_trials, r.trials);
        }
    }

    if (had_error || verified_ok == 0) {
        std::fprintf(stderr, "[bench_fecal] FAILED (had_error=%d, verified_ok=%d)\n",
                     had_error ? 1 : 0, verified_ok);
        return 1;
    }

    std::fprintf(stderr, "[bench_fecal] DONE (100%% memcmp verified, %d ok configs)\n", verified_ok);
    return 0;
}
