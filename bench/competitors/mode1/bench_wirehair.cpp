#include <wirehair/wirehair.h>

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
#include <vector>

// Wirehair's internal gf256.cpp exports this symbol in the static library.
extern "C" {
typedef struct gf256_x86_cpu_features_t {
    int SSSE3;
    int AVX2;
    int GFNI;
    int AVX512;
} gf256_x86_cpu_features;

void gf256_get_active_x86_cpu_features(gf256_x86_cpu_features* features);
}

using namespace serval_bench;

namespace {

constexpr uint32_t kWirehairMaxN = 64000;
constexpr uint32_t kTraceExtraPkts = 256;
constexpr uint32_t kMcMaxOverhead = 128;

std::string detect_wirehair_isa() {
    gf256_x86_cpu_features f{};
    gf256_get_active_x86_cpu_features(&f);
    if (f.AVX512 && f.GFNI) return "avx512_gfni";
    if (f.AVX512) return "avx512";
    if (f.AVX2) return "avx2";
    if (f.SSSE3) return "ssse3";
    return "scalar";
}

// Timed loop variant that executes a cleanup hook strictly outside the timed region.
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
    double first_ms = elapsed_us(t0, t1) * 1e-3;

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

Mode1Row make_base_row(
    const std::string& variant,
    const std::string& isa,
    int threads,
    const std::string& scale_mode,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    uint32_t horizon_start_id)
{
    Mode1Row r;
    r.codec = "wirehair";
    r.variant = variant;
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
// Wirehair V1 (reuseOpt) Single-Core Benchmark
// ============================================================================
Mode1Row bench_v1_single(
    const std::string& isa,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    uint32_t horizon_start_id,
    const BenchBudget& budget)
{
    Mode1Row row = make_base_row("wirehair_v1_reuse", isa, 1, "single_stream",
                                 K, S, loss_rate, horizon_start_id);
    if (K < 2 || K > kWirehairMaxN) {
        row.status = "unsupported_K";
        row.notes = "Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N)";
        return row;
    }

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    AlignedBuffer src(msg_bytes);
    fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S);
    AlignedBuffer recovered(msg_bytes);

    // 1. Cold setup time: wirehair_encoder_create(nullptr, ...)
    WirehairCodec cold_enc = nullptr;
    BenchBudget setup_budget = budget;
    setup_budget.max_samples = std::min(budget.max_samples, 101);
    LatencyStats setup_stats = run_timed_with_cleanup(
        [&]() {
            cold_enc = wirehair_encoder_create(nullptr, src.data(), msg_bytes, S);
            if (!cold_enc) {
                std::fprintf(stderr, "[FATAL] wirehair_encoder_create(cold) failed K=%u S=%u\n", K, S);
                std::abort();
            }
        },
        [&]() {
            wirehair_free(cold_enc);
            cold_enc = nullptr;
        },
        setup_budget);
    row.setup_us_p50 = setup_stats.p50_us;

    // 2. Deterministic trace & calibration (exact overhead + memcmp gate)
    Mode1Trace trace = generate_mode1_trace(K, loss_rate, kTraceExtraPkts, horizon_start_id);

    WirehairCodec enc = wirehair_encoder_create(nullptr, src.data(), msg_bytes, S);
    if (!enc) {
        row.status = "error";
        row.notes = "wirehair_encoder_create failed";
        return row;
    }

    // Collect all repair IDs in trace and encode them for calibration
    std::vector<uint32_t> all_repair_ids;
    std::vector<int64_t> trace_to_repair(trace.received_ids.size(), -1);
    for (size_t i = 0; i < trace.received_ids.size(); ++i) {
        if (trace.received_ids[i] >= K) {
            trace_to_repair[i] = static_cast<int64_t>(all_repair_ids.size());
            all_repair_ids.push_back(trace.received_ids[i]);
        }
    }

    AlignedBuffer cal_repairs(std::max<size_t>(1, all_repair_ids.size()) * S);
    for (size_t i = 0; i < all_repair_ids.size(); ++i) {
        uint32_t written = 0;
        WirehairResult wr = wirehair_encode(enc, all_repair_ids[i],
                                            cal_repairs.data() + i * S, S, &written);
        if (wr != Wirehair_Success || written != S) {
            wirehair_free(enc);
            row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
            row.notes = std::string("wirehair_encode failed: ") + wirehair_result_string(wr);
            return row;
        }
    }

    WirehairCodec dec = wirehair_decoder_create(nullptr, msg_bytes, S);
    if (!dec) {
        wirehair_free(enc);
        row.status = "error";
        row.notes = "wirehair_decoder_create failed";
        return row;
    }

    size_t needed = 0;
    WirehairResult dec_res = Wirehair_NeedMore;
    for (size_t i = 0; i < trace.received_ids.size(); ++i) {
        uint32_t id = trace.received_ids[i];
        const uint8_t* ptr = (id < K) ? (src.data() + static_cast<size_t>(id) * S)
                                      : (cal_repairs.data() + static_cast<size_t>(trace_to_repair[i]) * S);
        dec_res = wirehair_decode(dec, id, ptr, S);
        if (dec_res == Wirehair_Success) {
            needed = i + 1;
            break;
        }
        if (dec_res != Wirehair_NeedMore) {
            wirehair_free(dec);
            wirehair_free(enc);
            row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
            row.notes = std::string("wirehair_decode failed: ") + wirehair_result_string(dec_res);
            return row;
        }
    }
    if (dec_res != Wirehair_Success || needed < K) {
        wirehair_free(dec);
        wirehair_free(enc);
        row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
        row.notes = "decoder did not converge within K+256 packets";
        return row;
    }

    std::memset(recovered.data(), 0, msg_bytes);
    WirehairResult rec_res = wirehair_recover(dec, recovered.data(), msg_bytes);
    if (rec_res != Wirehair_Success) {
        wirehair_free(dec);
        wirehair_free(enc);
        row.status = "error";
        row.notes = std::string("wirehair_recover failed: ") + wirehair_result_string(rec_res);
        return row;
    }

    char ctx[160];
    std::snprintf(ctx, sizeof(ctx), "wirehair_v1_reuse cal K=%u S=%u loss=%.1f hor=%u",
                  K, S, loss_rate * 100.0, horizon_start_id);
    verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);
    cal_repairs.release();

    row.overhead_pkts = static_cast<uint32_t>(needed - K);

    // 3. Timed steady-state encode (reuseOpt + emit exact needed repair packets)
    std::vector<uint32_t> needed_repair_ids;
    std::vector<const uint8_t*> recv_ptrs(needed, nullptr);
    needed_repair_ids.reserve(needed);
    for (size_t i = 0; i < needed; ++i) {
        uint32_t id = trace.received_ids[i];
        if (id >= K) {
            needed_repair_ids.push_back(id);
        }
    }
    AlignedBuffer repair_out(std::max<size_t>(1, needed_repair_ids.size()) * S);

    size_t ridx = 0;
    for (size_t i = 0; i < needed; ++i) {
        uint32_t id = trace.received_ids[i];
        if (id < K) {
            recv_ptrs[i] = src.data() + static_cast<size_t>(id) * S;
        } else {
            recv_ptrs[i] = repair_out.data() + ridx * S;
            ++ridx;
        }
    }

    LatencyStats enc_stats = run_timed_loop([&]() {
        enc = wirehair_encoder_create(enc, src.data(), msg_bytes, S);
        if (!enc) {
            std::fprintf(stderr, "[FATAL] wirehair_encoder_create(reuse) failed\n");
            std::abort();
        }
        for (size_t i = 0; i < needed_repair_ids.size(); ++i) {
            uint32_t written = 0;
            WirehairResult wr = wirehair_encode(enc, needed_repair_ids[i],
                                                repair_out.data() + i * S, S, &written);
            if (wr != Wirehair_Success || written != S) {
                std::fprintf(stderr, "[FATAL] wirehair_encode failed: %s\n", wirehair_result_string(wr));
                std::abort();
            }
        }
        do_not_optimize_ptr(repair_out.data());
    }, budget);

    // 4. Timed steady-state decode (reuseOpt + feed needed packets + recover)
    std::memset(recovered.data(), 0xA5, msg_bytes);
    std::snprintf(ctx, sizeof(ctx), "wirehair_v1_reuse timed K=%u S=%u loss=%.1f hor=%u",
                  K, S, loss_rate * 100.0, horizon_start_id);
    LatencyStats dec_stats = run_timed_verified_loop(
        [&]() {
            std::memset(recovered.data(), 0xA5, msg_bytes);
        },
        [&]() {
            dec = wirehair_decoder_create(dec, msg_bytes, S);
            if (!dec) {
                std::fprintf(stderr, "[FATAL] wirehair_decoder_create(reuse) failed\n");
                std::abort();
            }
            WirehairResult r = Wirehair_NeedMore;
            for (size_t i = 0; i < needed; ++i) {
                r = wirehair_decode(dec, trace.received_ids[i], recv_ptrs[i], S);
                if (r == Wirehair_Success) break;
            }
            if (r != Wirehair_Success) {
                std::fprintf(stderr, "[FATAL] wirehair_decode timed failed: %s\n", wirehair_result_string(r));
                std::abort();
            }
            WirehairResult rr = wirehair_recover(dec, recovered.data(), msg_bytes);
            if (rr != Wirehair_Success) {
                std::fprintf(stderr, "[FATAL] wirehair_recover timed failed: %s\n", wirehair_result_string(rr));
                std::abort();
            }
            do_not_optimize_ptr(recovered.data());
        },
        [&]() {
            verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);
        },
        budget);

    wirehair_free(dec);
    wirehair_free(enc);

    row.status = "ok";
    row.encode_us_p50 = enc_stats.p50_us;
    row.encode_us_p99 = enc_stats.p99_us;
    row.encode_gbps = payload_gbps(msg_bytes, enc_stats.p50_us);
    row.decode_us_p50 = dec_stats.p50_us;
    row.decode_us_p99 = dec_stats.p99_us;
    row.decode_gbps = payload_gbps(msg_bytes, dec_stats.p50_us);
    row.samples = dec_stats.samples;
    row.verified = 1;
    {
        char b9buf[160];
        std::snprintf(b9buf, sizeof(b9buf),
                      ";enc_samples=%zu;dec_samples=%zu;enc_max_us=%.3f;dec_max_us=%.3f%s",
                      enc_stats.samples, dec_stats.samples,
                      enc_stats.max_us, dec_stats.max_us,
                      (enc_stats.samples < 10u || dec_stats.samples < 10u) ? ";low_sample_p99" : "");
        row.notes = "reuseOpt steady-state; repairs=" + std::to_string(needed_repair_ids.size()) + b9buf;
    }
    return row;
}

// ============================================================================
// Wirehair V2 (BorrowedImmutable) Single-Core Benchmark
// ============================================================================
Mode1Row bench_v2_single(
    const std::string& isa,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    uint32_t horizon_start_id,
    const BenchBudget& budget)
{
    Mode1Row row = make_base_row("wirehair_v2_borrowed", isa, 1, "single_stream",
                                 K, S, loss_rate, horizon_start_id);
    if (K < 2 || K > kWirehairMaxN) {
        row.status = "unsupported_K";
        row.notes = "Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N)";
        return row;
    }

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    AlignedBuffer src(msg_bytes);
    fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S);
    AlignedBuffer recovered(msg_bytes);

    WirehairV2EncoderOptions opts = WIREHAIR_V2_ENCODER_OPTIONS_INIT;
    opts.source_policy = WirehairV2EncoderSource_BorrowedImmutable;

    uint8_t profile_buf[WIREHAIR_V2_PROFILE_SERIALIZED_BYTES]{};
    uint32_t profile_bytes = 0;

    // 1. Setup: wirehair_v2_encoder_create_with_options (profile selection + eager solve)
    WirehairV2Codec cold_enc = nullptr;
    BenchBudget setup_budget = budget;
    setup_budget.max_samples = std::min(budget.max_samples, 101);
    LatencyStats setup_stats = run_timed_with_cleanup(
        [&]() {
            WirehairV2Result r = wirehair_v2_encoder_create_with_options(
                src.data(), msg_bytes, S, &opts,
                profile_buf, sizeof(profile_buf), &profile_bytes, &cold_enc);
            if (r != WirehairV2_Success || !cold_enc) {
                std::fprintf(stderr, "[FATAL] wirehair_v2_encoder_create_with_options failed: %s\n",
                             wirehair_v2_result_string(r));
                std::abort();
            }
        },
        [&]() {
            wirehair_v2_free(cold_enc);
            cold_enc = nullptr;
        },
        setup_budget);
    row.setup_us_p50 = setup_stats.p50_us;

    // 2. Calibration pass
    Mode1Trace trace = generate_mode1_trace(K, loss_rate, kTraceExtraPkts, horizon_start_id);

    WirehairV2Codec enc = nullptr;
    WirehairV2Result er = wirehair_v2_encoder_create_profile_with_options(
        src.data(), profile_buf, profile_bytes, &opts, &enc);
    if (er != WirehairV2_Success || !enc) {
        row.status = "error";
        row.notes = std::string("wirehair_v2_encoder_create_profile failed: ") + wirehair_v2_result_string(er);
        return row;
    }

    std::vector<uint32_t> all_repair_ids;
    std::vector<int64_t> trace_to_repair(trace.received_ids.size(), -1);
    for (size_t i = 0; i < trace.received_ids.size(); ++i) {
        if (trace.received_ids[i] >= K) {
            trace_to_repair[i] = static_cast<int64_t>(all_repair_ids.size());
            all_repair_ids.push_back(trace.received_ids[i]);
        }
    }

    AlignedBuffer cal_repairs(std::max<size_t>(1, all_repair_ids.size()) * S);
    for (size_t i = 0; i < all_repair_ids.size(); ++i) {
        uint32_t written = 0;
        WirehairV2Result wr = wirehair_v2_encode(enc, all_repair_ids[i],
                                                 cal_repairs.data() + i * S, S, &written);
        if (wr != WirehairV2_Success || written != S) {
            wirehair_v2_free(enc);
            row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
            row.notes = std::string("wirehair_v2_encode failed: ") + wirehair_v2_result_string(wr);
            return row;
        }
    }
    wirehair_v2_free(enc);
    enc = nullptr;

    WirehairV2Codec dec = nullptr;
    WirehairV2Result dr = wirehair_v2_decoder_create(profile_buf, profile_bytes, &dec);
    if (dr != WirehairV2_Success || !dec) {
        row.status = "error";
        row.notes = std::string("wirehair_v2_decoder_create failed: ") + wirehair_v2_result_string(dr);
        return row;
    }

    size_t needed = 0;
    WirehairV2Result dec_res = WirehairV2_NeedMore;
    for (size_t i = 0; i < trace.received_ids.size(); ++i) {
        uint32_t id = trace.received_ids[i];
        const uint8_t* ptr = (id < K) ? (src.data() + static_cast<size_t>(id) * S)
                                      : (cal_repairs.data() + static_cast<size_t>(trace_to_repair[i]) * S);
        dec_res = wirehair_v2_decode(dec, id, ptr, S);
        if (dec_res == WirehairV2_Success) {
            needed = i + 1;
            break;
        }
        if (dec_res != WirehairV2_NeedMore) {
            wirehair_v2_free(dec);
            row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
            row.notes = std::string("wirehair_v2_decode failed: ") + wirehair_v2_result_string(dec_res);
            return row;
        }
    }
    if (dec_res != WirehairV2_Success || needed < K) {
        wirehair_v2_free(dec);
        row.status = (horizon_start_id > 0) ? "unsupported_horizon" : "error";
        row.notes = "V2 decoder did not converge within K+256 packets";
        return row;
    }

    std::memset(recovered.data(), 0, msg_bytes);
    uint64_t out_bytes = 0;
    WirehairV2Result rec_res = wirehair_v2_recover(dec, recovered.data(), msg_bytes, &out_bytes);
    wirehair_v2_free(dec);
    dec = nullptr;
    if (rec_res != WirehairV2_Success || out_bytes != msg_bytes) {
        row.status = "error";
        row.notes = std::string("wirehair_v2_recover failed: ") + wirehair_v2_result_string(rec_res);
        return row;
    }

    char ctx[160];
    std::snprintf(ctx, sizeof(ctx), "wirehair_v2_borrowed cal K=%u S=%u loss=%.1f hor=%u",
                  K, S, loss_rate * 100.0, horizon_start_id);
    verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);
    cal_repairs.release();

    row.overhead_pkts = static_cast<uint32_t>(needed - K);

    // 3. Timed encode (using cached 32-byte profile + BorrowedImmutable; free outside timer)
    std::vector<uint32_t> needed_repair_ids;
    std::vector<const uint8_t*> recv_ptrs(needed, nullptr);
    needed_repair_ids.reserve(needed);
    for (size_t i = 0; i < needed; ++i) {
        if (trace.received_ids[i] >= K) needed_repair_ids.push_back(trace.received_ids[i]);
    }
    AlignedBuffer repair_out(std::max<size_t>(1, needed_repair_ids.size()) * S);

    size_t ridx = 0;
    for (size_t i = 0; i < needed; ++i) {
        uint32_t id = trace.received_ids[i];
        if (id < K) {
            recv_ptrs[i] = src.data() + static_cast<size_t>(id) * S;
        } else {
            recv_ptrs[i] = repair_out.data() + ridx * S;
            ++ridx;
        }
    }

    LatencyStats enc_stats = run_timed_with_cleanup(
        [&]() {
            WirehairV2Result r = wirehair_v2_encoder_create_profile_with_options(
                src.data(), profile_buf, profile_bytes, &opts, &enc);
            if (r != WirehairV2_Success || !enc) {
                std::fprintf(stderr, "[FATAL] v2 encoder create timed failed: %s\n",
                             wirehair_v2_result_string(r));
                std::abort();
            }
            for (size_t i = 0; i < needed_repair_ids.size(); ++i) {
                uint32_t written = 0;
                WirehairV2Result wr = wirehair_v2_encode(enc, needed_repair_ids[i],
                                                         repair_out.data() + i * S, S, &written);
                if (wr != WirehairV2_Success || written != S) {
                    std::fprintf(stderr, "[FATAL] v2 encode timed failed: %s\n",
                                 wirehair_v2_result_string(wr));
                    std::abort();
                }
            }
            do_not_optimize_ptr(repair_out.data());
        },
        [&]() {
            wirehair_v2_free(enc);
            enc = nullptr;
        },
        budget);

    // 4. Timed decode (V2 has no reuseOpt; poison before + memcmp & free strictly outside timer, P0-2)
    std::snprintf(ctx, sizeof(ctx), "wirehair_v2_borrowed timed K=%u S=%u loss=%.1f hor=%u",
                  K, S, loss_rate * 100.0, horizon_start_id);
    LatencyStats dec_stats = run_timed_verified_loop(
        [&]() {
            std::memset(recovered.data(), 0xA5, msg_bytes);
        },
        [&]() {
            WirehairV2Result r = wirehair_v2_decoder_create(profile_buf, profile_bytes, &dec);
            if (r != WirehairV2_Success || !dec) {
                std::fprintf(stderr, "[FATAL] v2 decoder create timed failed: %s\n",
                             wirehair_v2_result_string(r));
                std::abort();
            }
            WirehairV2Result dr2 = WirehairV2_NeedMore;
            for (size_t i = 0; i < needed; ++i) {
                dr2 = wirehair_v2_decode(dec, trace.received_ids[i], recv_ptrs[i], S);
                if (dr2 == WirehairV2_Success) break;
            }
            if (dr2 != WirehairV2_Success) {
                std::fprintf(stderr, "[FATAL] v2 decode timed failed: %s\n",
                             wirehair_v2_result_string(dr2));
                std::abort();
            }
            uint64_t ob = 0;
            WirehairV2Result rr = wirehair_v2_recover(dec, recovered.data(), msg_bytes, &ob);
            if (rr != WirehairV2_Success || ob != msg_bytes) {
                std::fprintf(stderr, "[FATAL] v2 recover timed failed: %s\n",
                             wirehair_v2_result_string(rr));
                std::abort();
            }
            do_not_optimize_ptr(recovered.data());
        },
        [&]() {
            wirehair_v2_free(dec);
            dec = nullptr;
            verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);
        },
        budget);

    row.status = "ok";
    row.encode_us_p50 = enc_stats.p50_us;
    row.encode_us_p99 = enc_stats.p99_us;
    row.encode_gbps = payload_gbps(msg_bytes, enc_stats.p50_us);
    row.decode_us_p50 = dec_stats.p50_us;
    row.decode_us_p99 = dec_stats.p99_us;
    row.decode_gbps = payload_gbps(msg_bytes, dec_stats.p50_us);
    row.samples = dec_stats.samples;
    row.verified = 1;
    {
        char b9buf[160];
        std::snprintf(b9buf, sizeof(b9buf),
                      ";enc_samples=%zu;dec_samples=%zu;enc_max_us=%.3f;dec_max_us=%.3f%s",
                      enc_stats.samples, dec_stats.samples,
                      enc_stats.max_us, dec_stats.max_us,
                      (enc_stats.samples < 10u || dec_stats.samples < 10u) ? ";low_sample_p99" : "");
        row.notes = "V2 BorrowedImmutable cached profile (no reuseOpt); repairs=" +
                    std::to_string(needed_repair_ids.size()) + b9buf;
    }
    return row;
}

// ============================================================================
// Multi-Stream Scaling across Physical Cores 0..threads-1
// ============================================================================
Mode1Row bench_multistream(
    bool use_v2,
    const std::string& isa,
    int threads,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    const BenchBudget& budget)
{
    const std::string variant = use_v2 ? "wirehair_v2_borrowed" : "wirehair_v1_reuse";
    Mode1Row row = make_base_row(variant, isa, threads, "multi_stream", K, S, loss_rate, 0);

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const uint64_t total_payload = msg_bytes * static_cast<uint64_t>(threads);
    Mode1Trace trace = generate_mode1_trace(K, loss_rate, kTraceExtraPkts, 0);

    // Calibrate exact needed count on 1 stream
    AlignedBuffer cal_src(msg_bytes);
    fill_deterministic_bytes(cal_src.data(), msg_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S);

    uint8_t profile_buf[WIREHAIR_V2_PROFILE_SERIALIZED_BYTES]{};
    uint32_t profile_bytes = 0;
    WirehairV2EncoderOptions v2_opts = WIREHAIR_V2_ENCODER_OPTIONS_INIT;
    v2_opts.source_policy = WirehairV2EncoderSource_BorrowedImmutable;

    size_t needed = 0;
    {
        std::vector<uint32_t> all_rep_ids;
        std::vector<int64_t> t2r(trace.received_ids.size(), -1);
        for (size_t i = 0; i < trace.received_ids.size(); ++i) {
            if (trace.received_ids[i] >= K) {
                t2r[i] = static_cast<int64_t>(all_rep_ids.size());
                all_rep_ids.push_back(trace.received_ids[i]);
            }
        }
        AlignedBuffer cal_rep(std::max<size_t>(1, all_rep_ids.size()) * S);
        if (!use_v2) {
            WirehairCodec e = wirehair_encoder_create(nullptr, cal_src.data(), msg_bytes, S);
            for (size_t i = 0; i < all_rep_ids.size(); ++i) {
                uint32_t w = 0;
                wirehair_encode(e, all_rep_ids[i], cal_rep.data() + i * S, S, &w);
            }
            wirehair_free(e);
            WirehairCodec d = wirehair_decoder_create(nullptr, msg_bytes, S);
            for (size_t i = 0; i < trace.received_ids.size(); ++i) {
                uint32_t id = trace.received_ids[i];
                const uint8_t* ptr = (id < K) ? (cal_src.data() + static_cast<size_t>(id) * S)
                                              : (cal_rep.data() + static_cast<size_t>(t2r[i]) * S);
                if (wirehair_decode(d, id, ptr, S) == Wirehair_Success) {
                    needed = i + 1;
                    break;
                }
            }
            wirehair_free(d);
        } else {
            WirehairV2Codec e = nullptr;
            if (wirehair_v2_encoder_create_with_options(
                    cal_src.data(), msg_bytes, S, &v2_opts,
                    profile_buf, sizeof(profile_buf), &profile_bytes, &e) != WirehairV2_Success) {
                std::abort();
            }
            for (size_t i = 0; i < all_rep_ids.size(); ++i) {
                uint32_t w = 0;
                wirehair_v2_encode(e, all_rep_ids[i], cal_rep.data() + i * S, S, &w);
            }
            wirehair_v2_free(e);
            WirehairV2Codec d = nullptr;
            if (wirehair_v2_decoder_create(profile_buf, profile_bytes, &d) != WirehairV2_Success) {
                std::abort();
            }
            for (size_t i = 0; i < trace.received_ids.size(); ++i) {
                uint32_t id = trace.received_ids[i];
                const uint8_t* ptr = (id < K) ? (cal_src.data() + static_cast<size_t>(id) * S)
                                              : (cal_rep.data() + static_cast<size_t>(t2r[i]) * S);
                if (wirehair_v2_decode(d, id, ptr, S) == WirehairV2_Success) {
                    needed = i + 1;
                    break;
                }
            }
            wirehair_v2_free(d);
        }
    }
    if (needed < K) {
        row.status = "error";
        row.notes = "multistream calibration failed";
        return row;
    }
    row.overhead_pkts = static_cast<uint32_t>(needed - K);

    std::vector<uint32_t> needed_repair_ids;
    for (size_t i = 0; i < needed; ++i) {
        if (trace.received_ids[i] >= K) needed_repair_ids.push_back(trace.received_ids[i]);
    }

    const std::vector<int> phys_cpus = discover_physical_cpus();
    const std::vector<int> pinned_cpus = select_cpus_compact(phys_cpus, threads);

    // Determine iteration count dynamically using thread 0 after synchronized probe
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

        AlignedBuffer src(msg_bytes);
        fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ (static_cast<uint64_t>(S) << 8) ^ static_cast<uint64_t>(tid));
        AlignedBuffer repair_out(std::max<size_t>(1, needed_repair_ids.size()) * S);
        AlignedBuffer recovered(msg_bytes);

        std::vector<const uint8_t*> recv_ptrs(needed, nullptr);
        size_t ridx = 0;
        for (size_t i = 0; i < needed; ++i) {
            uint32_t id = trace.received_ids[i];
            if (id < K) {
                recv_ptrs[i] = src.data() + static_cast<size_t>(id) * S;
            } else {
                recv_ptrs[i] = repair_out.data() + ridx * S;
                ++ridx;
            }
        }

        WirehairCodec v1_enc = nullptr;
        WirehairCodec v1_dec = nullptr;
        if (!use_v2) {
            v1_enc = wirehair_encoder_create(nullptr, src.data(), msg_bytes, S);
            v1_dec = wirehair_decoder_create(nullptr, msg_bytes, S);
        }

        auto do_encode_once = [&]() {
            if (!use_v2) {
                v1_enc = wirehair_encoder_create(v1_enc, src.data(), msg_bytes, S);
                for (size_t i = 0; i < needed_repair_ids.size(); ++i) {
                    uint32_t w = 0;
                    WirehairResult r = wirehair_encode(v1_enc, needed_repair_ids[i],
                                                       repair_out.data() + i * S, S, &w);
                    if (r != Wirehair_Success || w != S) std::abort();
                }
            } else {
                WirehairV2Codec e = nullptr;
                if (wirehair_v2_encoder_create_profile_with_options(
                        src.data(), profile_buf, profile_bytes, &v2_opts, &e) != WirehairV2_Success) {
                    std::abort();
                }
                for (size_t i = 0; i < needed_repair_ids.size(); ++i) {
                    uint32_t w = 0;
                    if (wirehair_v2_encode(e, needed_repair_ids[i],
                                           repair_out.data() + i * S, S, &w) != WirehairV2_Success || w != S) {
                        std::abort();
                    }
                }
                wirehair_v2_free(e);
            }
            do_not_optimize_ptr(repair_out.data());
        };

        auto do_decode_once = [&]() {
            if (!use_v2) {
                v1_dec = wirehair_decoder_create(v1_dec, msg_bytes, S);
                WirehairResult r = Wirehair_NeedMore;
                for (size_t i = 0; i < needed; ++i) {
                    r = wirehair_decode(v1_dec, trace.received_ids[i], recv_ptrs[i], S);
                    if (r == Wirehair_Success) break;
                }
                if (r != Wirehair_Success) std::abort();
                if (wirehair_recover(v1_dec, recovered.data(), msg_bytes) != Wirehair_Success) std::abort();
            } else {
                WirehairV2Codec d = nullptr;
                if (wirehair_v2_decoder_create(profile_buf, profile_bytes, &d) != WirehairV2_Success) {
                    std::abort();
                }
                WirehairV2Result r = WirehairV2_NeedMore;
                for (size_t i = 0; i < needed; ++i) {
                    r = wirehair_v2_decode(d, trace.received_ids[i], recv_ptrs[i], S);
                    if (r == WirehairV2_Success) break;
                }
                if (r != WirehairV2_Success) std::abort();
                uint64_t ob = 0;
                if (wirehair_v2_recover(d, recovered.data(), msg_bytes, &ob) != WirehairV2_Success ||
                    ob != msg_bytes) {
                    std::abort();
                }
                wirehair_v2_free(d);
            }
            do_not_optimize_ptr(recovered.data());
        };

        // --- Synchronized Encode Probe + Warmup + Timed Loop ---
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

        // --- Synchronized Decode Probe + Timed Loop (verify every iteration outside timer, P0-2) ---
        char ctx[160];
        std::snprintf(ctx, sizeof(ctx), "%s multistream t=%d/%d K=%u S=%u",
                      variant.c_str(), tid, threads, K, S);
        std::memset(recovered.data(), 0xA5, msg_bytes);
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
            dec_iters.store(n, std::memory_order_release);
            dec_samples.reserve(static_cast<size_t>(n));
        }
        barrier_start.arrive_and_wait();
        int n_dec = dec_iters.load(std::memory_order_acquire);
        for (int i = 0; i < n_dec; ++i) {
            std::memset(recovered.data(), 0xA5, msg_bytes);
            const auto s0 = barrier_start.arrive_and_wait();
            do_decode_once();
            const auto s1 = barrier_end.arrive_and_wait();
            verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);
            if (tid == 0) dec_samples.push_back(elapsed_us(s0, s1));
        }
        verified_threads.fetch_add(1, std::memory_order_relaxed);

        if (!use_v2) {
            wirehair_free(v1_dec);
            wirehair_free(v1_enc);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back(worker, t);
    }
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

    if (verified_threads.load() != threads) {
        std::fprintf(stderr, "[FATAL] multistream verification mismatch\n");
        std::abort();
    }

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
        row.notes = "aggregate across " + std::to_string(threads) + " pinned physical cores" + b9buf;
    }
    return row;
}

// ============================================================================
// Parallel Monte Carlo Reception Overhead Audit (64 physical cores)
// ============================================================================
Mode1MonteCarloRow run_montecarlo(bool use_v2, uint32_t K, uint32_t S, double loss_rate, uint32_t trials) {
    Mode1MonteCarloRow mc;
    mc.codec = "wirehair";
    mc.variant = use_v2 ? "wirehair_v2_borrowed" : "wirehair_v1_reuse";
    mc.K = K;
    mc.S = S;
    mc.loss_pct = loss_rate * 100.0;
    mc.trials = trials;

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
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

        AlignedBuffer src(msg_bytes);
        fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ (static_cast<uint64_t>(S) << 8) ^
                                 (static_cast<uint64_t>(tid) + 1000ULL));
        AlignedBuffer recovered(msg_bytes);
        AlignedBuffer pkt_buf(S);

        WirehairCodec v1_enc = nullptr;
        WirehairCodec v1_dec = nullptr;
        WirehairV2Codec v2_enc = nullptr;
        uint8_t profile_buf[WIREHAIR_V2_PROFILE_SERIALIZED_BYTES]{};
        uint32_t profile_bytes = 0;
        WirehairV2EncoderOptions v2_opts = WIREHAIR_V2_ENCODER_OPTIONS_INIT;
        v2_opts.source_policy = WirehairV2EncoderSource_BorrowedImmutable;

        if (!use_v2) {
            v1_enc = wirehair_encoder_create(nullptr, src.data(), msg_bytes, S);
            if (!v1_enc) std::abort();
        } else {
            if (wirehair_v2_encoder_create_with_options(
                    src.data(), msg_bytes, S, &v2_opts,
                    profile_buf, sizeof(profile_buf), &profile_bytes, &v2_enc) != WirehairV2_Success) {
                std::abort();
            }
        }

        ThreadAgg local;
        for (;;) {
            uint32_t trial = next_trial.fetch_add(1, std::memory_order_relaxed);
            if (trial >= trials) break;

            std::vector<uint32_t> ids = generate_mode1_mc_trial(K, loss_rate, kMcMaxOverhead, trial);
            uint32_t ov = 0;
            bool solved = false;

            if (!use_v2) {
                v1_dec = wirehair_decoder_create(v1_dec, msg_bytes, S);
                if (!v1_dec) std::abort();
                for (size_t i = 0; i < ids.size(); ++i) {
                    uint32_t id = ids[i];
                    const uint8_t* ptr = nullptr;
                    if (id < K) {
                        ptr = src.data() + static_cast<size_t>(id) * S;
                    } else {
                        uint32_t written = 0;
                        if (wirehair_encode(v1_enc, id, pkt_buf.data(), S, &written) != Wirehair_Success ||
                            written != S) {
                            std::abort();
                        }
                        ptr = pkt_buf.data();
                    }
                    WirehairResult r = wirehair_decode(v1_dec, id, ptr, S);
                    if (r == Wirehair_Success) {
                        ov = static_cast<uint32_t>((i + 1) - K);
                        solved = true;
                        break;
                    }
                    if (r != Wirehair_NeedMore) {
                        std::fprintf(stderr, "[FATAL] MC v1 decode error trial=%u: %s\n",
                                     trial, wirehair_result_string(r));
                        std::abort();
                    }
                }
                if (!solved) {
                    std::fprintf(stderr, "[FATAL] MC v1 did not solve within K+%u trial=%u\n",
                                 kMcMaxOverhead, trial);
                    std::abort();
                }
                if (wirehair_recover(v1_dec, recovered.data(), msg_bytes) != Wirehair_Success) {
                    std::abort();
                }
            } else {
                WirehairV2Codec v2_dec = nullptr;
                if (wirehair_v2_decoder_create(profile_buf, profile_bytes, &v2_dec) != WirehairV2_Success) {
                    std::abort();
                }
                for (size_t i = 0; i < ids.size(); ++i) {
                    uint32_t id = ids[i];
                    const uint8_t* ptr = nullptr;
                    if (id < K) {
                        ptr = src.data() + static_cast<size_t>(id) * S;
                    } else {
                        uint32_t written = 0;
                        if (wirehair_v2_encode(v2_enc, id, pkt_buf.data(), S, &written) != WirehairV2_Success ||
                            written != S) {
                            std::abort();
                        }
                        ptr = pkt_buf.data();
                    }
                    WirehairV2Result r = wirehair_v2_decode(v2_dec, id, ptr, S);
                    if (r == WirehairV2_Success) {
                        ov = static_cast<uint32_t>((i + 1) - K);
                        solved = true;
                        break;
                    }
                    if (r != WirehairV2_NeedMore) {
                        std::fprintf(stderr, "[FATAL] MC v2 decode error trial=%u: %s\n",
                                     trial, wirehair_v2_result_string(r));
                        std::abort();
                    }
                }
                if (!solved) {
                    std::fprintf(stderr, "[FATAL] MC v2 did not solve within K+%u trial=%u\n",
                                 kMcMaxOverhead, trial);
                    std::abort();
                }
                uint64_t ob = 0;
                if (wirehair_v2_recover(v2_dec, recovered.data(), msg_bytes, &ob) != WirehairV2_Success ||
                    ob != msg_bytes) {
                    std::abort();
                }
                wirehair_v2_free(v2_dec);
            }

            char ctx[128];
            std::snprintf(ctx, sizeof(ctx), "MC %s K=%u trial=%u", mc.variant.c_str(), K, trial);
            verify_memcmp_or_abort(src.data(), recovered.data(), msg_bytes, ctx);

            if (ov > 0) ++local.fail_K;
            if (ov > 1) ++local.fail_K1;
            if (ov > 2) ++local.fail_K2;
            if (ov > local.max_ov) local.max_ov = ov;
            local.sum_ov += ov;
            ++local.verified;
        }

        if (!use_v2) {
            wirehair_free(v1_dec);
            wirehair_free(v1_enc);
        } else {
            wirehair_v2_free(v2_enc);
        }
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
void run_wirehair_streaming_file_suite(
    const std::string& isa,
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
            "  [SF wirehair/%s] %-11s K=%-5u S=%-5u %-13s st=%-15s p50=%9.2fus us/sym=%7.3f gbps=%6.3f ov=+%u v=%d\n",
            r.variant.c_str(), r.kind.c_str(), r.K, r.S, r.scenario.c_str(), r.status.c_str(),
            r.latency_p50_us, r.us_per_symbol, r.gbps, r.overhead_pkts, r.verified);
    };

    auto make_sf = [&](const char* variant, const char* kind, uint32_t K, uint32_t S,
                       const char* scenario, uint32_t start_id) {
        StreamingFileRow r;
        r.codec = "wirehair";
        r.variant = variant;
        r.isa = isa;
        r.kind = kind;
        r.K = K;
        r.S = S;
        r.file_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
        r.scenario = scenario;
        r.start_id = start_id;
        return r;
    };

    // 1) Encoder setup times across file sizes (90 KB .. 268 MB + K=65536 cap)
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
        if (sc.K > kWirehairMaxN) {
            for (const char* v : {"wirehair_v1_reuse", "wirehair_v2_borrowed"}) {
                auto r = make_sf(v, "setup", sc.K, sc.S, "setup", 0);
                r.status = "unsupported_K";
                r.notes = "Wirehair supports 2 <= K <= 64000";
                emit_sf(r);
            }
            continue;
        }
        const uint64_t msg_bytes = static_cast<uint64_t>(sc.K) * static_cast<uint64_t>(sc.S);
        AlignedBuffer src(msg_bytes);
        fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase, (static_cast<uint64_t>(sc.K) << 20) ^ sc.S);

        // V1 cold setup
        {
            WirehairCodec c = nullptr;
            LatencyStats st = run_timed_with_cleanup([&]() {
                c = wirehair_encoder_create(nullptr, src.data(), msg_bytes, sc.S);
                if (!c) std::abort();
            }, [&]() { wirehair_free(c); c = nullptr; }, budget);
            auto r = make_sf("wirehair_v1_cold", "setup", sc.K, sc.S, "cold_setup", 0);
            r.latency_p50_us = st.p50_us;
            r.latency_p99_us = st.p99_us;
            r.us_per_symbol = st.p50_us / static_cast<double>(sc.K);
            r.gbps = payload_gbps(msg_bytes, st.p50_us);
            r.samples = st.samples;
            r.verified = 1;
            r.notes = "wirehair_encoder_create(nullptr)";
            emit_sf(r);
        }
        // V1 reuse setup
        {
            WirehairCodec c = wirehair_encoder_create(nullptr, src.data(), msg_bytes, sc.S);
            if (!c) std::abort();
            LatencyStats st = run_timed_loop([&]() {
                c = wirehair_encoder_create(c, src.data(), msg_bytes, sc.S);
                if (!c) std::abort();
                do_not_optimize_ptr(c);
            }, budget);
            wirehair_free(c);
            auto r = make_sf("wirehair_v1_reuse", "setup", sc.K, sc.S, "reuse_setup", 0);
            r.latency_p50_us = st.p50_us;
            r.latency_p99_us = st.p99_us;
            r.us_per_symbol = st.p50_us / static_cast<double>(sc.K);
            r.gbps = payload_gbps(msg_bytes, st.p50_us);
            r.samples = st.samples;
            r.verified = 1;
            r.notes = "wirehair_encoder_create(reuseOpt)";
            emit_sf(r);
        }
        // V2 borrowed setup (cached 32B profile)
        {
            uint8_t prof[WIREHAIR_V2_PROFILE_SERIALIZED_BYTES]{};
            uint32_t prof_bytes = 0;
            WirehairV2EncoderOptions opts = WIREHAIR_V2_ENCODER_OPTIONS_INIT;
            opts.source_policy = WirehairV2EncoderSource_BorrowedImmutable;
            WirehairV2Codec c0 = nullptr;
            if (wirehair_v2_encoder_create_with_options(
                    src.data(), msg_bytes, sc.S, &opts, prof, sizeof(prof), &prof_bytes, &c0) != WirehairV2_Success) {
                std::abort();
            }
            wirehair_v2_free(c0);

            WirehairV2Codec c = nullptr;
            LatencyStats st = run_timed_with_cleanup([&]() {
                if (wirehair_v2_encoder_create_profile_with_options(
                        src.data(), prof, prof_bytes, &opts, &c) != WirehairV2_Success) std::abort();
            }, [&]() { wirehair_v2_free(c); c = nullptr; }, budget);
            auto r = make_sf("wirehair_v2_borrowed", "setup", sc.K, sc.S, "reuse_setup", 0);
            r.latency_p50_us = st.p50_us;
            r.latency_p99_us = st.p99_us;
            r.us_per_symbol = st.p50_us / static_cast<double>(sc.K);
            r.gbps = payload_gbps(msg_bytes, st.p50_us);
            r.samples = st.samples;
            r.verified = 1;
            r.notes = "wirehair_v2_encoder_create_profile_with_options(BorrowedImmutable)";
            emit_sf(r);
        }
    }

    // 2) Pure sustained per-symbol repair emission cost & ceiling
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
        const uint64_t msg_bytes = static_cast<uint64_t>(ec.K) * static_cast<uint64_t>(ec.S);
        AlignedBuffer src(msg_bytes);
        fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase, (static_cast<uint64_t>(ec.K) << 20) ^ ec.S);
        AlignedBuffer out(static_cast<size_t>(ec.batch) * ec.S);
        const uint64_t emit_bytes = static_cast<uint64_t>(ec.batch) * ec.S;

        // V1 pure wirehair_encode()
        {
            WirehairCodec enc = wirehair_encoder_create(nullptr, src.data(), msg_bytes, ec.S);
            if (!enc) std::abort();
            LatencyStats st = run_timed_loop([&]() {
                for (uint32_t i = 0; i < ec.batch; ++i) {
                    uint32_t w = 0;
                    if (wirehair_encode(enc, ec.start_id + i, out.data() + static_cast<size_t>(i) * ec.S, ec.S, &w) != Wirehair_Success || w != ec.S) {
                        std::abort();
                    }
                }
                do_not_optimize_ptr(out.data());
            }, budget);
            // Verify emitted symbols actually decode a lost systematic packet!
            WirehairCodec dec = wirehair_decoder_create(nullptr, msg_bytes, ec.S);
            if (!dec) std::abort();
            WirehairResult dr = Wirehair_NeedMore;
            for (uint32_t i = 1; i < ec.K; ++i) {
                dr = wirehair_decode(dec, i, src.data() + static_cast<size_t>(i) * ec.S, ec.S);
                if (dr == Wirehair_Success) break;
            }
            for (uint32_t i = 0; i < ec.batch && dr == Wirehair_NeedMore; ++i) {
                dr = wirehair_decode(dec, ec.start_id + i, out.data() + static_cast<size_t>(i) * ec.S, ec.S);
            }
            if (dr != Wirehair_Success) std::abort();
            AlignedBuffer rec(msg_bytes);
            if (wirehair_recover(dec, rec.data(), msg_bytes) != Wirehair_Success) std::abort();
            verify_memcmp_or_abort(src.data(), rec.data(), msg_bytes, "wirehair v1 emit verify");
            wirehair_free(dec);
            wirehair_free(enc);

            auto r = make_sf("wirehair_v1_reuse", "emit_symbol", ec.K, ec.S, ec.scenario, ec.start_id);
            r.latency_p50_us = st.p50_us;
            r.latency_p99_us = st.p99_us;
            r.us_per_symbol = st.p50_us / static_cast<double>(ec.batch);
            r.mpps = (r.us_per_symbol > 0.0) ? (1.0 / r.us_per_symbol) : 0.0;
            r.gbps = payload_gbps(emit_bytes, st.p50_us);
            r.samples = st.samples;
            r.verified = 1;
            r.notes = "pure wirehair_encode() batch=" + std::to_string(ec.batch);
            emit_sf(r);
        }
        // V2 pure wirehair_v2_encode()
        {
            uint8_t prof[WIREHAIR_V2_PROFILE_SERIALIZED_BYTES]{};
            uint32_t prof_bytes = 0;
            WirehairV2EncoderOptions opts = WIREHAIR_V2_ENCODER_OPTIONS_INIT;
            opts.source_policy = WirehairV2EncoderSource_BorrowedImmutable;
            WirehairV2Codec enc = nullptr;
            if (wirehair_v2_encoder_create_with_options(
                    src.data(), msg_bytes, ec.S, &opts, prof, sizeof(prof), &prof_bytes, &enc) != WirehairV2_Success) {
                std::abort();
            }
            LatencyStats st = run_timed_loop([&]() {
                for (uint32_t i = 0; i < ec.batch; ++i) {
                    uint32_t w = 0;
                    if (wirehair_v2_encode(enc, ec.start_id + i, out.data() + static_cast<size_t>(i) * ec.S, ec.S, &w) != WirehairV2_Success || w != ec.S) {
                        std::abort();
                    }
                }
                do_not_optimize_ptr(out.data());
            }, budget);
            WirehairV2Codec dec = nullptr;
            if (wirehair_v2_decoder_create(prof, prof_bytes, &dec) != WirehairV2_Success) std::abort();
            WirehairV2Result dr = WirehairV2_NeedMore;
            for (uint32_t i = 1; i < ec.K; ++i) {
                dr = wirehair_v2_decode(dec, i, src.data() + static_cast<size_t>(i) * ec.S, ec.S);
                if (dr == WirehairV2_Success) break;
            }
            for (uint32_t i = 0; i < ec.batch && dr == WirehairV2_NeedMore; ++i) {
                dr = wirehair_v2_decode(dec, ec.start_id + i, out.data() + static_cast<size_t>(i) * ec.S, ec.S);
            }
            if (dr != WirehairV2_Success) std::abort();
            AlignedBuffer rec(msg_bytes);
            uint64_t ob = 0;
            if (wirehair_v2_recover(dec, rec.data(), msg_bytes, &ob) != WirehairV2_Success || ob != msg_bytes) std::abort();
            verify_memcmp_or_abort(src.data(), rec.data(), msg_bytes, "wirehair v2 emit verify");
            wirehair_v2_free(dec);
            wirehair_v2_free(enc);

            auto r = make_sf("wirehair_v2_borrowed", "emit_symbol", ec.K, ec.S, ec.scenario, ec.start_id);
            r.latency_p50_us = st.p50_us;
            r.latency_p99_us = st.p99_us;
            r.us_per_symbol = st.p50_us / static_cast<double>(ec.batch);
            r.mpps = (r.us_per_symbol > 0.0) ? (1.0 / r.us_per_symbol) : 0.0;
            r.gbps = payload_gbps(emit_bytes, st.p50_us);
            r.samples = st.samples;
            r.verified = 1;
            r.notes = "pure wirehair_v2_encode() batch=" + std::to_string(ec.batch);
            emit_sf(r);
        }

        // Matched scattered random-ID repair emission (B7 / P1-4: shared tier-aligned generator)
        {
            const uint32_t req_rand_n = (ec.S >= 65536u) ? 16u : 64u;
            const std::vector<uint32_t> rand_ids =
                generate_mode1_tier_random_repair_ids(ec.K, ec.start_id, req_rand_n, ec.S);
            const uint32_t rand_n = static_cast<uint32_t>(rand_ids.size());
            if (rand_n == 0u) std::abort();
            const uint64_t rand_bytes = static_cast<uint64_t>(rand_n) * ec.S;
            AlignedBuffer rand_out(rand_bytes);

            // V1 scattered random
            {
                WirehairCodec enc = wirehair_encoder_create(nullptr, src.data(), msg_bytes, ec.S);
                if (!enc) std::abort();
                LatencyStats st = run_timed_loop([&]() {
                    for (uint32_t i = 0; i < rand_n; ++i) {
                        uint32_t w = 0;
                        if (wirehair_encode(enc, rand_ids[i], rand_out.data() + static_cast<size_t>(i) * ec.S, ec.S, &w) != Wirehair_Success || w != ec.S) {
                            std::abort();
                        }
                    }
                    do_not_optimize_ptr(rand_out.data());
                }, budget);
                // Verify ALL rand_n emitted scattered repairs in one decode (P2-2: zero sampling)
                const uint32_t erase_n = std::min<uint32_t>(ec.K, rand_n);
                WirehairCodec dec = wirehair_decoder_create(nullptr, msg_bytes, ec.S);
                if (!dec) std::abort();
                WirehairResult dr = Wirehair_NeedMore;
                for (uint32_t i = erase_n; i < ec.K; ++i) {
                    dr = wirehair_decode(dec, i, src.data() + static_cast<size_t>(i) * ec.S, ec.S);
                    if (dr == Wirehair_Success) break;
                }
                for (uint32_t i = 0; i < rand_n && dr == Wirehair_NeedMore; ++i) {
                    dr = wirehair_decode(dec, rand_ids[i], rand_out.data() + static_cast<size_t>(i) * ec.S, ec.S);
                }
                AlignedBuffer extra_pkt(ec.S);
                for (uint32_t ov = 0; ov < 32u && dr == Wirehair_NeedMore; ++ov) {
                    const uint32_t eid = ec.K + 2000000u + ov;
                    uint32_t w = 0;
                    if (wirehair_encode(enc, eid, extra_pkt.data(), ec.S, &w) != Wirehair_Success || w != ec.S) {
                        std::abort();
                    }
                    dr = wirehair_decode(dec, eid, extra_pkt.data(), ec.S);
                }
                if (dr != Wirehair_Success) std::abort();
                AlignedBuffer rec(msg_bytes);
                std::memset(rec.data(), 0xA5, msg_bytes);
                if (wirehair_recover(dec, rec.data(), msg_bytes) != Wirehair_Success) std::abort();
                verify_memcmp_or_abort(src.data(), rec.data(), msg_bytes, "wirehair v1 rand emit verify");
                wirehair_free(dec);
                wirehair_free(enc);

                auto r = make_sf("wirehair_v1_reuse", "emit_symbol_random", ec.K, ec.S, ec.scenario, ec.start_id);
                r.latency_p50_us = st.p50_us;
                r.latency_p99_us = st.p99_us;
                r.us_per_symbol = st.p50_us / static_cast<double>(rand_n);
                r.mpps = (r.us_per_symbol > 0.0) ? (1.0 / r.us_per_symbol) : 0.0;
                r.gbps = payload_gbps(rand_bytes, st.p50_us);
                r.samples = st.samples;
                r.verified = 1;
                r.notes = "scattered random IDs count=" + std::to_string(rand_n);
                emit_sf(r);
            }
            // V2 scattered random
            {
                uint8_t prof[WIREHAIR_V2_PROFILE_SERIALIZED_BYTES]{};
                uint32_t prof_bytes = 0;
                WirehairV2EncoderOptions opts = WIREHAIR_V2_ENCODER_OPTIONS_INIT;
                opts.source_policy = WirehairV2EncoderSource_BorrowedImmutable;
                WirehairV2Codec enc = nullptr;
                if (wirehair_v2_encoder_create_with_options(
                        src.data(), msg_bytes, ec.S, &opts, prof, sizeof(prof), &prof_bytes, &enc) != WirehairV2_Success) {
                    std::abort();
                }
                LatencyStats st = run_timed_loop([&]() {
                    for (uint32_t i = 0; i < rand_n; ++i) {
                        uint32_t w = 0;
                        if (wirehair_v2_encode(enc, rand_ids[i], rand_out.data() + static_cast<size_t>(i) * ec.S, ec.S, &w) != WirehairV2_Success || w != ec.S) {
                            std::abort();
                        }
                    }
                    do_not_optimize_ptr(rand_out.data());
                }, budget);
                const uint32_t erase_n = std::min<uint32_t>(ec.K, rand_n);
                WirehairV2Codec dec = nullptr;
                if (wirehair_v2_decoder_create(prof, prof_bytes, &dec) != WirehairV2_Success) std::abort();
                WirehairV2Result dr = WirehairV2_NeedMore;
                for (uint32_t i = erase_n; i < ec.K; ++i) {
                    dr = wirehair_v2_decode(dec, i, src.data() + static_cast<size_t>(i) * ec.S, ec.S);
                    if (dr == WirehairV2_Success) break;
                }
                for (uint32_t i = 0; i < rand_n && dr == WirehairV2_NeedMore; ++i) {
                    dr = wirehair_v2_decode(dec, rand_ids[i], rand_out.data() + static_cast<size_t>(i) * ec.S, ec.S);
                }
                AlignedBuffer extra_pkt(ec.S);
                for (uint32_t ov = 0; ov < 32u && dr == WirehairV2_NeedMore; ++ov) {
                    const uint32_t eid = ec.K + 2000000u + ov;
                    uint32_t w = 0;
                    if (wirehair_v2_encode(enc, eid, extra_pkt.data(), ec.S, &w) != WirehairV2_Success || w != ec.S) {
                        std::abort();
                    }
                    dr = wirehair_v2_decode(dec, eid, extra_pkt.data(), ec.S);
                }
                if (dr != WirehairV2_Success) std::abort();
                AlignedBuffer rec(msg_bytes);
                std::memset(rec.data(), 0xA5, msg_bytes);
                uint64_t ob = 0;
                if (wirehair_v2_recover(dec, rec.data(), msg_bytes, &ob) != WirehairV2_Success || ob != msg_bytes) std::abort();
                verify_memcmp_or_abort(src.data(), rec.data(), msg_bytes, "wirehair v2 rand emit verify");
                wirehair_v2_free(dec);
                wirehair_v2_free(enc);

                auto r = make_sf("wirehair_v2_borrowed", "emit_symbol_random", ec.K, ec.S, ec.scenario, ec.start_id);
                r.latency_p50_us = st.p50_us;
                r.latency_p99_us = st.p99_us;
                r.us_per_symbol = st.p50_us / static_cast<double>(rand_n);
                r.mpps = (r.us_per_symbol > 0.0) ? (1.0 / r.us_per_symbol) : 0.0;
                r.gbps = payload_gbps(rand_bytes, st.p50_us);
                r.samples = st.samples;
                r.verified = 1;
                r.notes = "scattered random IDs count=" + std::to_string(rand_n);
                emit_sf(r);
            }
        }
    }

    // 3) Recovery speed across real-world loss patterns (1%, 5%, 20% burst, 50%, 99%, 100% late-join @ 1B)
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
        const uint64_t msg_bytes = static_cast<uint64_t>(sh.K) * static_cast<uint64_t>(sh.S);
        AlignedBuffer src(msg_bytes);
        fill_deterministic_bytes(src.data(), msg_bytes, kSeedPayloadBase, (static_cast<uint64_t>(sh.K) << 20) ^ sh.S);
        AlignedBuffer rec(msg_bytes);

        WirehairCodec enc_v1 = wirehair_encoder_create(nullptr, src.data(), msg_bytes, sh.S);
        if (!enc_v1) std::abort();

        uint8_t prof[WIREHAIR_V2_PROFILE_SERIALIZED_BYTES]{};
        uint32_t prof_bytes = 0;
        WirehairV2EncoderOptions opts = WIREHAIR_V2_ENCODER_OPTIONS_INIT;
        opts.source_policy = WirehairV2EncoderSource_BorrowedImmutable;
        WirehairV2Codec enc_v2 = nullptr;
        if (wirehair_v2_encoder_create_with_options(
                src.data(), msg_bytes, sh.S, &opts, prof, sizeof(prof), &prof_bytes, &enc_v2) != WirehairV2_Success) {
            std::abort();
        }

        for (const auto& pat : rec_patterns) {
            Mode1Trace tr;
            if (pat.type == 0) tr = generate_mode1_trace(sh.K, pat.param, kTraceExtraPkts, 0);
            else if (pat.type == 1) tr = generate_mode1_burst_trace(sh.K, pat.param, kTraceExtraPkts);
            else tr = generate_mode1_late_join_trace(sh.K, pat.start_id, kTraceExtraPkts);

            // V1 recovery
            {
                std::vector<uint32_t> rep_ids;
                for (uint32_t id : tr.received_ids) if (id >= sh.K) rep_ids.push_back(id);
                AlignedBuffer rep_buf(std::max<size_t>(1, rep_ids.size()) * sh.S);
                for (size_t i = 0; i < rep_ids.size(); ++i) {
                    uint32_t w = 0;
                    if (wirehair_encode(enc_v1, rep_ids[i], rep_buf.data() + i * sh.S, sh.S, &w) != Wirehair_Success) std::abort();
                }
                std::vector<const uint8_t*> ptrs(tr.received_ids.size());
                size_t ri = 0;
                for (size_t i = 0; i < tr.received_ids.size(); ++i) {
                    uint32_t id = tr.received_ids[i];
                    ptrs[i] = (id < sh.K) ? (src.data() + static_cast<size_t>(id) * sh.S) : (rep_buf.data() + (ri++) * sh.S);
                }
                WirehairCodec dec = wirehair_decoder_create(nullptr, msg_bytes, sh.S);
                if (!dec) std::abort();
                size_t needed = 0;
                WirehairResult dr = Wirehair_NeedMore;
                for (size_t i = 0; i < tr.received_ids.size(); ++i) {
                    dr = wirehair_decode(dec, tr.received_ids[i], ptrs[i], sh.S);
                    ++needed;
                    if (dr == Wirehair_Success) break;
                }
                if (dr != Wirehair_Success) std::abort();
                if (wirehair_recover(dec, rec.data(), msg_bytes) != Wirehair_Success) std::abort();
                verify_memcmp_or_abort(src.data(), rec.data(), msg_bytes, "wirehair v1 sf cal");

                LatencyStats st = run_timed_verified_loop(
                    [&]() { std::memset(rec.data(), 0xA5, msg_bytes); },
                    [&]() {
                        dec = wirehair_decoder_create(dec, msg_bytes, sh.S);
                        WirehairResult r = Wirehair_NeedMore;
                        for (size_t i = 0; i < needed; ++i) {
                            r = wirehair_decode(dec, tr.received_ids[i], ptrs[i], sh.S);
                            if (r == Wirehair_Success) break;
                        }
                        if (r != Wirehair_Success) std::abort();
                        if (wirehair_recover(dec, rec.data(), msg_bytes) != Wirehair_Success) std::abort();
                        do_not_optimize_ptr(rec.data());
                    },
                    [&]() { verify_memcmp_or_abort(src.data(), rec.data(), msg_bytes, "wirehair v1 sf timed"); },
                    budget);
                wirehair_free(dec);

                auto r = make_sf("wirehair_v1_reuse", "recovery", sh.K, sh.S, pat.name, pat.start_id);
                r.latency_p50_us = st.p50_us;
                r.latency_p99_us = st.p99_us;
                r.us_per_symbol = st.p50_us / static_cast<double>(sh.K);
                r.gbps = payload_gbps(msg_bytes, st.p50_us);
                r.overhead_pkts = static_cast<uint32_t>(needed - sh.K);
                r.samples = st.samples;
                r.verified = 1;
                r.notes = "erased_sys=" + std::to_string(tr.systematic_erased);
                emit_sf(r);
            }

            // V2 recovery
            {
                std::vector<uint32_t> rep_ids;
                for (uint32_t id : tr.received_ids) if (id >= sh.K) rep_ids.push_back(id);
                AlignedBuffer rep_buf(std::max<size_t>(1, rep_ids.size()) * sh.S);
                for (size_t i = 0; i < rep_ids.size(); ++i) {
                    uint32_t w = 0;
                    if (wirehair_v2_encode(enc_v2, rep_ids[i], rep_buf.data() + i * sh.S, sh.S, &w) != WirehairV2_Success) std::abort();
                }
                std::vector<const uint8_t*> ptrs(tr.received_ids.size());
                size_t ri = 0;
                for (size_t i = 0; i < tr.received_ids.size(); ++i) {
                    uint32_t id = tr.received_ids[i];
                    ptrs[i] = (id < sh.K) ? (src.data() + static_cast<size_t>(id) * sh.S) : (rep_buf.data() + (ri++) * sh.S);
                }
                WirehairV2Codec dec = nullptr;
                if (wirehair_v2_decoder_create(prof, prof_bytes, &dec) != WirehairV2_Success) std::abort();
                size_t needed = 0;
                WirehairV2Result dr = WirehairV2_NeedMore;
                for (size_t i = 0; i < tr.received_ids.size(); ++i) {
                    dr = wirehair_v2_decode(dec, tr.received_ids[i], ptrs[i], sh.S);
                    ++needed;
                    if (dr == WirehairV2_Success) break;
                }
                if (dr != WirehairV2_Success) std::abort();
                uint64_t ob = 0;
                if (wirehair_v2_recover(dec, rec.data(), msg_bytes, &ob) != WirehairV2_Success || ob != msg_bytes) std::abort();
                verify_memcmp_or_abort(src.data(), rec.data(), msg_bytes, "wirehair v2 sf cal");
                wirehair_v2_free(dec);

                WirehairV2Codec d = nullptr;
                LatencyStats st = run_timed_verified_loop(
                    [&]() { std::memset(rec.data(), 0xA5, msg_bytes); },
                    [&]() {
                        if (wirehair_v2_decoder_create(prof, prof_bytes, &d) != WirehairV2_Success) std::abort();
                        WirehairV2Result r = WirehairV2_NeedMore;
                        for (size_t i = 0; i < needed; ++i) {
                            r = wirehair_v2_decode(d, tr.received_ids[i], ptrs[i], sh.S);
                            if (r == WirehairV2_Success) break;
                        }
                        if (r != WirehairV2_Success) std::abort();
                        uint64_t b = 0;
                        if (wirehair_v2_recover(d, rec.data(), msg_bytes, &b) != WirehairV2_Success || b != msg_bytes) std::abort();
                        do_not_optimize_ptr(rec.data());
                    },
                    [&]() {
                        wirehair_v2_free(d);
                        d = nullptr;
                        verify_memcmp_or_abort(src.data(), rec.data(), msg_bytes, "wirehair v2 sf timed");
                    },
                    budget);

                auto r = make_sf("wirehair_v2_borrowed", "recovery", sh.K, sh.S, pat.name, pat.start_id);
                r.latency_p50_us = st.p50_us;
                r.latency_p99_us = st.p99_us;
                r.us_per_symbol = st.p50_us / static_cast<double>(sh.K);
                r.gbps = payload_gbps(msg_bytes, st.p50_us);
                r.overhead_pkts = static_cast<uint32_t>(needed - sh.K);
                r.samples = st.samples;
                r.verified = 1;
                r.notes = "erased_sys=" + std::to_string(tr.systematic_erased);
                emit_sf(r);
            }
        }

        wirehair_v2_free(enc_v2);
        wirehair_free(enc_v1);
    }
}

} // namespace

int main(int argc, char** argv) {
    CliArgs args = parse_cli(argc, argv);

    if (wirehair_init() != Wirehair_Success) {
        std::fprintf(stderr, "[FATAL] wirehair_init() failed\n");
        return 1;
    }

    // Capture process-initial topology ONCE BEFORE pinning the main thread (P0-1)!
    const CpuTopology& topo = initial_cpu_topology();
    const int total_phys_cores = static_cast<int>(topo.phys_cpus.size());

    const std::string isa = detect_wirehair_isa();
    std::fprintf(stderr, "[bench_wirehair] ISA=%s cores=%d verify_only=%d mc_trials=%u\n",
                 isa.c_str(), total_phys_cores, args.verify_only ? 1 : 0, args.mc_trials);

    std::unique_ptr<CsvWriter> writer;
    if (!args.out_path.empty() && !args.sf_only) {
        writer.reset(new CsvWriter(args.out_path, Mode1Row::header(), args.append));
    }
    bool had_error = false;
    auto emit_row = [&](const Mode1Row& r) {
        if (r.status == "error") had_error = true;
        if (writer) {
            writer->write_row(r.to_csv());
        }
        std::fprintf(stderr,
            "  [%s/%s] t=%d %s K=%u S=%u loss=%.0f%% hor=%u status=%s setup=%.1fus enc=%.3fGB/s dec=%.3fGB/s ov=+%u v=%d\n",
            r.codec.c_str(), r.variant.c_str(), r.threads, r.scale_mode.c_str(),
            r.K, r.S, r.loss_pct, r.horizon_start_id, r.status.c_str(),
            r.setup_us_p50, r.encode_gbps, r.decode_gbps, r.overhead_pkts, r.verified);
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

    if (!args.sf_out_path.empty() || args.sf_only) {
        run_wirehair_streaming_file_suite(isa, budget, args.verify_only, args.sf_out_path, args.sf_append);
        if (args.sf_only) {
            std::fprintf(stderr, "[bench_wirehair] streaming-file DONE (100%% memcmp verified)\n");
            return 0;
        }
    }

    if (args.verify_only) {
        for (uint32_t K : {64u, 1024u}) {
            for (double loss : {0.05, 0.50, 0.99}) {
                emit_row(bench_v1_single(isa, K, 1408, loss, 0, budget));
                emit_row(bench_v2_single(isa, K, 1408, loss, 0, budget));
            }
        }
        emit_row(bench_v1_single(isa, 64, 65536, 0.50, 0, budget));
        emit_row(bench_v2_single(isa, 64, 65536, 0.50, 0, budget));
        // Unsupported K check
        emit_row(bench_v1_single(isa, 65536, 1408, 0.50, 0, budget));
        emit_row(bench_v2_single(isa, 65536, 1408, 0.50, 0, budget));
        // Horizon > 1M check
        emit_row(bench_v1_single(isa, 1024, 1408, 0.50, 1000000, budget));
        emit_row(bench_v2_single(isa, 1024, 1408, 0.50, 1000000, budget));
        // Multi-stream check
        int mt = std::min(4, physical_core_count());
        emit_row(bench_multistream(false, isa, mt, 64, 1408, 0.50, budget));
        emit_row(bench_multistream(true, isa, mt, 64, 1408, 0.50, budget));
    } else {
        const std::vector<uint32_t> sizes = {1408, 65536};
        const std::vector<uint32_t> ks = {64, 1024, 4096, 16384, 50000, 65536, 262144};
        const std::vector<double> losses = {0.05, 0.50, 0.99};

        for (uint32_t S : sizes) {
            for (uint32_t K : ks) {
                for (double loss : losses) {
                    emit_row(bench_v1_single(isa, K, S, loss, 0, budget));
                    emit_row(bench_v2_single(isa, K, S, loss, 0, budget));
                }
            }
        }

        // Horizon check (> 1,000,000)
        emit_row(bench_v1_single(isa, 1024, 1408, 0.50, 1000000, budget));
        emit_row(bench_v2_single(isa, 1024, 1408, 0.50, 1000000, budget));

        // Multi-stream scaling across physical cores
        const int max_cores = physical_core_count();
        const std::vector<int> thread_counts = {1, 8, 32, 64};
        for (uint32_t S : sizes) {
            for (uint32_t K : {1024u, 4096u}) {
                for (int t : thread_counts) {
                    if (t > max_cores) continue;
                    emit_row(bench_multistream(false, isa, t, K, S, 0.50, budget));
                    emit_row(bench_multistream(true, isa, t, K, S, 0.50, budget));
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
            emit_mc(run_montecarlo(false, K, 1408, 0.50, args.mc_trials));
            emit_mc(run_montecarlo(true, K, 1408, 0.50, args.mc_trials));
        }
    }

    if (had_error) {
        std::fprintf(stderr, "[FATAL] bench_wirehair encountered one or more status=error rows!\n");
        return 1;
    }
    std::fprintf(stderr, "[bench_wirehair] DONE (100%% memcmp verified)\n");
    return 0;
}
