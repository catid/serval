#include "mode2_common.hpp"
#include "ccat.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace serval_bench;
using namespace serval_bench::mode2;

static constexpr const char* kCodecName = "ccat";
static constexpr const char* kVariantName = "cauchy_window";
#if defined(__AVX2__)
static constexpr const char* kIsaName = "avx2";
#else
static constexpr const char* kIsaName = "ssse3";
#endif

static constexpr unsigned kCCatWindowMsec = 10000; // 10s so wall-clock timeout never evicts packets

struct PreEncodedCCatRepair {
    uint64_t seq_start = 0;
    size_t offset = 0;
    unsigned bytes = 0;
    uint8_t count = 0;
    uint8_t recovery_row = 0;
};

struct PreEncodedStream {
    Mode2Trace trace;
    std::vector<uint8_t> repair_arena;
    std::vector<PreEncodedCCatRepair> repairs;
    uint32_t extra_flush_repairs = 0;
};

uint32_t uniform_source_count(uint32_t W, uint32_t S) {
    (void)W;
    return (S <= 2048) ? 2048u : 1024u;
}

struct VerifyCallbackCtx {
    const Mode2Trace* trace = nullptr;
    const SourcePayloadStore* payloads = nullptr;
    std::vector<uint8_t>* recovered_mask = nullptr;
    uint32_t recovered_count = 0;
    const char* label = "";
};

void on_recovered_verify(CCatOriginal orig, CCatAppContext context) {
    auto* ctx = static_cast<VerifyCallbackCtx*>(context);
    const uint32_t seq = static_cast<uint32_t>(orig.SequenceNumber);
    if (seq >= ctx->trace->num_source_pkts) {
        std::fprintf(stderr, "[FATAL] %s: CCat recovered out-of-range seq=%u\n", ctx->label, seq);
        std::abort();
    }
    if (orig.Bytes != ctx->payloads->pkt_bytes) {
        std::fprintf(stderr, "[FATAL] %s: CCat recovered seq=%u bytes=%u != S=%u\n",
                     ctx->label, seq, orig.Bytes, ctx->payloads->pkt_bytes);
        std::abort();
    }
    verify_memcmp_or_abort(ctx->payloads->ptr(seq), orig.Data, orig.Bytes, ctx->label);
    if (ctx->trace->source_dropped[seq] && !(*ctx->recovered_mask)[seq]) {
        (*ctx->recovered_mask)[seq] = 1;
        ++ctx->recovered_count;
    }
}

struct TimedCallbackCtx {
    const Mode2Trace* trace = nullptr;
    bool measure_burst = false;
    uint32_t recovered_total = 0;
    uint32_t burst_recovered = 0;
};

void on_recovered_timed(CCatOriginal orig, CCatAppContext context) {
    auto* ctx = static_cast<TimedCallbackCtx*>(context);
    do_not_optimize_ptr(orig.Data);
    const uint32_t seq = static_cast<uint32_t>(orig.SequenceNumber);
    if (seq < ctx->trace->num_source_pkts && ctx->trace->source_dropped[seq]) {
        ++ctx->recovered_total;
        if (ctx->measure_burst &&
            seq >= ctx->trace->burst_start_seq && seq < ctx->trace->burst_end_seq)
        {
            ++ctx->burst_recovered;
        }
    }
}

PreEncodedStream build_and_verify_stream(
    const Mode2Trace& base_trace,
    const SourcePayloadStore& payloads,
    uint32_t max_extra_repairs,
    const std::string& label)
{
    PreEncodedStream out;
    out.trace = base_trace;
    const uint32_t W = out.trace.W;
    const uint32_t S = payloads.pkt_bytes;

    std::vector<uint8_t> recovered_mask(out.trace.num_source_pkts, 0);
    VerifyCallbackCtx vctx;
    vctx.trace = &out.trace;
    vctx.payloads = &payloads;
    vctx.recovered_mask = &recovered_mask;
    vctx.label = label.c_str();

    CCatSettings enc_cfg{};
    enc_cfg.WindowPackets = W;
    enc_cfg.WindowMsec = kCCatWindowMsec;
    enc_cfg.AppContextPtr = nullptr;
    enc_cfg.OnRecoveredData = nullptr;

    CCatSettings dec_cfg{};
    dec_cfg.WindowPackets = W;
    dec_cfg.WindowMsec = kCCatWindowMsec;
    dec_cfg.AppContextPtr = &vctx;
    dec_cfg.OnRecoveredData = &on_recovered_verify;

    CCatCodec enc = nullptr;
    CCatCodec dec = nullptr;
    if (CCAT_FAILED(ccat_create(&enc_cfg, &enc)) || CCAT_FAILED(ccat_create(&dec_cfg, &dec))) {
        std::fprintf(stderr, "[FATAL] %s: ccat_create failed\n", label.c_str());
        std::abort();
    }

    out.repairs.reserve(out.trace.num_repair_pkts + max_extra_repairs);
    out.repair_arena.reserve(static_cast<size_t>(out.trace.num_repair_pkts + max_extra_repairs) * (S + 4));

    for (const auto& ev : out.trace.events) {
        if (!ev.is_repair) {
            CCatOriginal orig{};
            orig.Data = payloads.ptr(ev.seq);
            orig.Bytes = S;
            orig.SequenceNumber = ev.seq;
            CCatResult r = ccat_encode_original(enc, &orig);
            if (CCAT_FAILED(r)) {
                std::fprintf(stderr, "[FATAL] %s: ccat_encode_original failed (%d) seq=%u\n",
                             label.c_str(), static_cast<int>(r), ev.seq);
                std::abort();
            }
            if (!ev.dropped) {
                CCatResult dr = ccat_decode_original(dec, &orig);
                if (CCAT_FAILED(dr)) {
                    std::fprintf(stderr, "[FATAL] %s: ccat_decode_original failed (%d) seq=%u\n",
                                 label.c_str(), static_cast<int>(dr), ev.seq);
                    std::abort();
                }
            }
        } else {
            CCatRecovery rec{};
            CCatResult r = ccat_encode_recovery(enc, &rec);
            if (CCAT_FAILED(r) || !rec.Data || rec.Bytes == 0) {
                std::fprintf(stderr, "[FATAL] %s: ccat_encode_recovery failed (%d) rep=%u\n",
                             label.c_str(), static_cast<int>(r), ev.seq);
                std::abort();
            }
            PreEncodedCCatRepair pr;
            pr.seq_start = rec.SequenceStart;
            pr.offset = out.repair_arena.size();
            pr.bytes = rec.Bytes;
            pr.count = rec.Count;
            pr.recovery_row = rec.RecoveryRow;
            out.repair_arena.insert(out.repair_arena.end(), rec.Data, rec.Data + rec.Bytes);
            out.repairs.push_back(pr);

            if (!ev.dropped) {
                CCatResult dr = ccat_decode_recovery(dec, &rec);
                if (CCAT_FAILED(dr)) {
                    std::fprintf(stderr, "[FATAL] %s: ccat_decode_recovery failed (%d) rep=%u\n",
                                 label.c_str(), static_cast<int>(dr), ev.seq);
                    std::abort();
                }
            }
        }
    }

    while (vctx.recovered_count < out.trace.dropped_source_pkts &&
           out.extra_flush_repairs < max_extra_repairs)
    {
        CCatRecovery rec{};
        CCatResult r = ccat_encode_recovery(enc, &rec);
        if (CCAT_FAILED(r) || !rec.Data || rec.Bytes == 0) {
            std::fprintf(stderr, "[FATAL] %s: trailing ccat_encode_recovery failed (%d)\n",
                         label.c_str(), static_cast<int>(r));
            std::abort();
        }
        Mode2Event rep_ev;
        rep_ev.is_repair = true;
        rep_ev.seq = out.trace.num_repair_pkts++;
        rep_ev.dropped = false;
        rep_ev.window_end_seq = out.trace.num_source_pkts - 1;
        out.trace.events.push_back(rep_ev);

        PreEncodedCCatRepair pr;
        pr.seq_start = rec.SequenceStart;
        pr.offset = out.repair_arena.size();
        pr.bytes = rec.Bytes;
        pr.count = rec.Count;
        pr.recovery_row = rec.RecoveryRow;
        out.repair_arena.insert(out.repair_arena.end(), rec.Data, rec.Data + rec.Bytes);
        out.repairs.push_back(pr);
        ++out.extra_flush_repairs;

        CCatResult dr = ccat_decode_recovery(dec, &rec);
        if (CCAT_FAILED(dr)) {
            std::fprintf(stderr, "[FATAL] %s: trailing ccat_decode_recovery failed (%d)\n",
                         label.c_str(), static_cast<int>(dr));
            std::abort();
        }
    }

    ccat_destroy(enc);
    ccat_destroy(dec);

    if (vctx.recovered_count != out.trace.dropped_source_pkts) {
        std::fprintf(stderr,
            "[FATAL] %s: incomplete CCat recovery: recovered %u / %u dropped packets "
            "(after %u extra flush repairs)\n",
            label.c_str(), vctx.recovered_count, out.trace.dropped_source_pkts, out.extra_flush_repairs);
        std::abort();
    }

    return out;
}

void run_encode_once(const Mode2Trace& tr, const SourcePayloadStore& payloads) {
    const uint32_t W = tr.W;
    const uint32_t S = payloads.pkt_bytes;

    CCatSettings cfg{};
    cfg.WindowPackets = W;
    cfg.WindowMsec = kCCatWindowMsec;
    CCatCodec enc = nullptr;
    if (CCAT_FAILED(ccat_create(&cfg, &enc))) std::abort();

    for (const auto& ev : tr.events) {
        if (!ev.is_repair) {
            CCatOriginal orig{};
            orig.Data = payloads.ptr(ev.seq);
            orig.Bytes = S;
            orig.SequenceNumber = ev.seq;
            if (CCAT_FAILED(ccat_encode_original(enc, &orig))) std::abort();
        } else {
            CCatRecovery rec{};
            if (CCAT_FAILED(ccat_encode_recovery(enc, &rec))) std::abort();
            do_not_optimize_ptr(rec.Data);
        }
    }
    ccat_destroy(enc);
}

LatencyStats measure_repair_emit_latency(const Mode2Trace& tr, const SourcePayloadStore& payloads) {
    const uint32_t W = tr.W;
    const uint32_t S = payloads.pkt_bytes;
    std::vector<double> samples;
    samples.reserve(512);

    const auto start_all = Clock::now();
    for (int iter = 0; iter < 15; ++iter) {
        CCatSettings cfg{};
        cfg.WindowPackets = W;
        cfg.WindowMsec = kCCatWindowMsec;
        CCatCodec enc = nullptr;
        if (CCAT_FAILED(ccat_create(&cfg, &enc))) std::abort();

        for (const auto& ev : tr.events) {
            if (!ev.is_repair) {
                CCatOriginal orig{};
                orig.Data = payloads.ptr(ev.seq);
                orig.Bytes = S;
                orig.SequenceNumber = ev.seq;
                if (CCAT_FAILED(ccat_encode_original(enc, &orig))) std::abort();
            } else {
                CCatRecovery rec{};
                const bool steady = (ev.window_end_seq + 1 >= W);
                if (steady) {
                    auto t0 = Clock::now();
                    if (CCAT_FAILED(ccat_encode_recovery(enc, &rec))) std::abort();
                    auto t1 = Clock::now();
                    do_not_optimize_ptr(rec.Data);
                    samples.push_back(elapsed_us(t0, t1));
                } else {
                    if (CCAT_FAILED(ccat_encode_recovery(enc, &rec))) std::abort();
                    do_not_optimize_ptr(rec.Data);
                }
            }
        }
        ccat_destroy(enc);

        if (samples.size() >= 200) break;
        if (samples.size() >= 30 && elapsed_us(start_all, Clock::now()) >= 200000.0) break;
    }
    return compute_stats(std::move(samples));
}

double run_decode_once(
    const PreEncodedStream& stream,
    const SourcePayloadStore& payloads,
    bool measure_burst,
    double* burst_us_out)
{
    const auto& tr = stream.trace;
    const uint32_t W = tr.W;
    const uint32_t S = payloads.pkt_bytes;
    const uint32_t burst_len = tr.burst_end_seq - tr.burst_start_seq;

    TimedCallbackCtx tctx;
    tctx.trace = &tr;
    tctx.measure_burst = measure_burst;

    CCatSettings cfg{};
    cfg.WindowPackets = W;
    cfg.WindowMsec = kCCatWindowMsec;
    cfg.AppContextPtr = &tctx;
    cfg.OnRecoveredData = &on_recovered_timed;

    CCatCodec dec = nullptr;
    if (CCAT_FAILED(ccat_create(&cfg, &dec))) std::abort();

    bool burst_started = false;
    bool burst_done = false;
    Clock::time_point t_burst_start{};
    Clock::time_point t_burst_end{};

    const auto t_dec_start = Clock::now();

    for (const auto& ev : tr.events) {
        if (!ev.is_repair) {
            if (!ev.dropped) {
                CCatOriginal orig{};
                orig.Data = payloads.ptr(ev.seq);
                orig.Bytes = S;
                orig.SequenceNumber = ev.seq;
                if (CCAT_FAILED(ccat_decode_original(dec, &orig))) std::abort();
                if (measure_burst && burst_started && !burst_done &&
                    tctx.burst_recovered >= burst_len)
                {
                    t_burst_end = Clock::now();
                    burst_done = true;
                }
            }
        } else {
            if (!ev.dropped) {
                if (measure_burst && !burst_started && ev.window_end_seq >= tr.burst_start_seq) {
                    burst_started = true;
                    t_burst_start = Clock::now();
                }

                const auto& pr = stream.repairs[ev.seq];
                CCatRecovery rec{};
                rec.SequenceStart = pr.seq_start;
                rec.Data = stream.repair_arena.data() + pr.offset;
                rec.Bytes = pr.bytes;
                rec.Count = pr.count;
                rec.RecoveryRow = pr.recovery_row;
                if (CCAT_FAILED(ccat_decode_recovery(dec, &rec))) std::abort();

                if (measure_burst && burst_started && !burst_done &&
                    tctx.burst_recovered >= burst_len)
                {
                    t_burst_end = Clock::now();
                    burst_done = true;
                }
            }
        }
    }

    const auto t_dec_end = Clock::now();
    ccat_destroy(dec);

    if (tctx.recovered_total != tr.dropped_source_pkts) {
        std::fprintf(stderr, "[FATAL] ccat timed decode recovered %u != %u\n",
                     tctx.recovered_total, tr.dropped_source_pkts);
        std::abort();
    }
    if (measure_burst && burst_us_out) {
        if (!burst_done) {
            std::fprintf(stderr, "[FATAL] ccat burst recovery did not complete (%u / %u)\n",
                         tctx.burst_recovered, burst_len);
            std::abort();
        }
        *burst_us_out = elapsed_us(t_burst_start, t_burst_end);
    }
    return elapsed_us(t_dec_start, t_dec_end);
}

Mode2Row benchmark_single_config(
    uint32_t W,
    uint32_t S,
    double repair_rate,
    Mode2LossKind kind,
    uint32_t loss_param,
    bool burst_tail_mode,
    bool verify_only)
{
    const std::string pat_str = (kind == Mode2LossKind::Uniform) ? "uniform" : "burst";
    std::ostringstream lbl;
    lbl << "ccat_W" << W << "_S" << S << "_r" << static_cast<int>(repair_rate * 100.0 + 0.5)
        << "_" << pat_str << "_" << loss_param;
    const std::string label = lbl.str();

    Mode2Trace base_trace;
    if (kind == Mode2LossKind::Uniform) {
        const uint32_t nsrc = uniform_source_count(W, S);
        base_trace = generate_mode2_trace(W, repair_rate, Mode2LossKind::Uniform, loss_param, nsrc);
    } else if (burst_tail_mode) {
        base_trace = generate_burst_tail_trace(W, repair_rate, loss_param, loss_param);
    } else {
        const uint32_t nsrc = steady_burst_source_count(W, repair_rate, loss_param);
        base_trace = generate_mode2_trace(W, repair_rate, Mode2LossKind::Burst, loss_param, nsrc);
    }

    SourcePayloadStore payloads;
    payloads.init(base_trace.num_source_pkts, S, mix_seed(W, loss_param, static_cast<uint64_t>(kind)));

    // Mandatory full bit-exact memcmp verification + pre-encoding
    PreEncodedStream stream = build_and_verify_stream(base_trace, payloads, 8, label);

    Mode2Row row;
    row.codec = kCodecName;
    row.variant = kVariantName;
    row.isa = kIsaName;
    row.threads = 1;
    row.W = W;
    row.S = S;
    row.repair_rate_pct = repair_rate * 100.0;
    row.loss_pattern = pat_str;
    row.loss_param = loss_param;
    row.status = "ok";
    row.num_source_pkts = stream.trace.num_source_pkts;
    row.num_repair_pkts = stream.trace.num_repair_pkts;
    row.recovered_pkts = stream.trace.dropped_source_pkts;
    row.verified = 1;

    std::ostringstream notes;
    if (burst_tail_mode) {
        notes << "burst_tail_repairs_at_window_W";
    }
    if (stream.extra_flush_repairs > 0) {
        if (!notes.str().empty()) notes << ";";
        notes << "extra_flush_repairs=" << stream.extra_flush_repairs;
    }
    row.notes = notes.str();

    if (verify_only) {
        std::fprintf(stderr, "  [PASS] %s (src=%u rep=%u rec=%u extra=%u)\n",
                     label.c_str(), row.num_source_pkts, row.num_repair_pkts,
                     row.recovered_pkts, stream.extra_flush_repairs);
        return row;
    }

    BenchBudget budget;
    budget.warmup_iters = 2;
    budget.min_samples = 7;
    budget.max_samples = 101;
    budget.target_total_ms = 250.0;
    budget.max_total_ms = 2500.0;

    // 1. Clean encode throughput
    LatencyStats enc_stats = run_timed_loop([&]() {
        run_encode_once(stream.trace, payloads);
    }, budget);

    const uint64_t payload_bytes = static_cast<uint64_t>(stream.trace.num_source_pkts) * S;
    const uint64_t total_enc_pkts =
        static_cast<uint64_t>(stream.trace.num_source_pkts) + stream.trace.num_repair_pkts;
    row.encode_mpps = (enc_stats.p50_us > 0.0)
        ? (static_cast<double>(total_enc_pkts) / enc_stats.p50_us) : 0.0;
    row.encode_gbps = payload_gbps(payload_bytes, enc_stats.p50_us);

    // 2. Per-repair emission latency (p50 / p99)
    LatencyStats rep_stats = measure_repair_emit_latency(stream.trace, payloads);
    row.repair_emit_p50_us = rep_stats.p50_us;
    row.repair_emit_p99_us = rep_stats.p99_us;

    // 3. Clean decode throughput + burst recovery latency
    const bool is_burst = (kind == Mode2LossKind::Burst);
    std::vector<double> dec_samples;
    std::vector<double> burst_samples;

    double probe_burst = 0.0;
    double first_us = run_decode_once(stream, payloads, is_burst, &probe_burst);
    if (first_us < 50000.0) {
        run_decode_once(stream, payloads, is_burst, &probe_burst);
    }

    int min_s = (first_us > 500000.0) ? 3 : ((first_us > 100000.0) ? 5 : 9);
    int max_s = (first_us < 2000.0) ? 101 : 51;
    double accum_ms = 0.0;
    for (int i = 0; i < max_s; ++i) {
        double b_us = 0.0;
        double d_us = run_decode_once(stream, payloads, is_burst, &b_us);
        dec_samples.push_back(d_us);
        if (is_burst) burst_samples.push_back(b_us);
        accum_ms += d_us * 1e-3;
        if (i + 1 >= min_s && accum_ms >= 250.0) break;
        if (i + 1 >= 3 && accum_ms >= 2500.0) break;
    }

    LatencyStats dec_stats = compute_stats(std::move(dec_samples));
    row.decode_total_us = dec_stats.p50_us;
    row.decode_gbps = payload_gbps(payload_bytes, dec_stats.p50_us);
    row.samples = dec_stats.samples;

    if (is_burst) {
        LatencyStats b_stats = compute_stats(std::move(burst_samples));
        row.burst_recovery_p50_us = b_stats.p50_us;
        row.burst_recovery_p99_us = b_stats.p99_us;
    }

    return row;
}

Mode2Row benchmark_multi_stream(int threads) {
    const uint32_t W = 128;
    const uint32_t S = 1408;
    const double repair_rate = 0.10;
    const uint32_t drop_pct = 5;
    const uint32_t nsrc = uniform_source_count(W, S);

    const Mode2Trace base_trace =
        generate_mode2_trace(W, repair_rate, Mode2LossKind::Uniform, drop_pct, nsrc);

    struct ThreadState {
        SourcePayloadStore payloads;
        PreEncodedStream stream;
    };
    std::vector<ThreadState> states(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        states[t].payloads.init(nsrc, S, mix_seed(0xCCA7C0DEULL, t, W));
        std::string lbl = "ccat_mt_t" + std::to_string(t);
        states[t].stream = build_and_verify_stream(base_trace, states[t].payloads, 8, lbl);
    }

    const int num_batches = 7;
    SpinBarrier barrier(threads);
    std::vector<double> enc_batch_us(num_batches, 0.0);
    std::vector<double> dec_batch_us(num_batches, 0.0);

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            pin_current_thread_to_cpu(t);
            const auto& st = states[t];

            run_encode_once(st.stream.trace, st.payloads);
            run_decode_once(st.stream, st.payloads, false, nullptr);

            for (int b = 0; b < num_batches; ++b) {
                barrier.arrive_and_wait();
                auto t0 = Clock::now();
                run_encode_once(st.stream.trace, st.payloads);
                barrier.arrive_and_wait();
                auto t1 = Clock::now();
                if (t == 0) enc_batch_us[b] = elapsed_us(t0, t1);
            }

            for (int b = 0; b < num_batches; ++b) {
                barrier.arrive_and_wait();
                auto t0 = Clock::now();
                run_decode_once(st.stream, st.payloads, false, nullptr);
                barrier.arrive_and_wait();
                auto t1 = Clock::now();
                if (t == 0) dec_batch_us[b] = elapsed_us(t0, t1);
            }
        });
    }
    for (auto& w : workers) w.join();

    LatencyStats enc_st = compute_stats(enc_batch_us);
    LatencyStats dec_st = compute_stats(dec_batch_us);

    uint64_t agg_src = 0, agg_rep = 0, agg_rec = 0;
    for (const auto& st : states) {
        agg_src += st.stream.trace.num_source_pkts;
        agg_rep += st.stream.trace.num_repair_pkts;
        agg_rec += st.stream.trace.dropped_source_pkts;
    }

    Mode2Row row;
    row.codec = kCodecName;
    row.variant = kVariantName;
    row.isa = kIsaName;
    row.threads = threads;
    row.W = W;
    row.S = S;
    row.repair_rate_pct = repair_rate * 100.0;
    row.loss_pattern = "uniform";
    row.loss_param = drop_pct;
    row.status = "ok";
    row.num_source_pkts = static_cast<uint32_t>(agg_src);
    row.num_repair_pkts = static_cast<uint32_t>(agg_rep);
    row.recovered_pkts = static_cast<uint32_t>(agg_rec);
    row.encode_mpps = (enc_st.p50_us > 0.0)
        ? (static_cast<double>(agg_src + agg_rep) / enc_st.p50_us) : 0.0;
    row.encode_gbps = payload_gbps(agg_src * S, enc_st.p50_us);
    row.decode_total_us = dec_st.p50_us;
    row.decode_gbps = payload_gbps(agg_src * S, dec_st.p50_us);
    row.samples = enc_st.samples;
    row.verified = 1;
    row.notes = "multi_stream_pinned_cores_0_to_" + std::to_string(threads - 1);
    return row;
}

void run_ccat_progressive_suite(bool verify_only, const std::string& out_path, bool append) {
    std::unique_ptr<CsvWriter> w;
    if (!out_path.empty()) w = std::make_unique<CsvWriter>(out_path, ProgressiveMode2Row::header(), append);
    auto emit = [&](const ProgressiveMode2Row& r) {
        if (w) w->write_row(r.to_csv());
        std::fprintf(stderr,
            "  [PROG ccat] W=%-5u S=%-5u st=%-14s add=%.3f/%.3f/%.3fus (%.2fGB/s) emit=%.3f/%.3f/%.3fus (%.2fGB/s %.3fMpps) first_rec=%.2fus v=%d\n",
            r.W, r.S, r.status.c_str(), r.add_src_p50_us, r.add_src_p99_us, r.add_src_p999_us, r.add_src_gbps,
            r.emit_rep_p50_us, r.emit_rep_p99_us, r.emit_rep_p999_us, r.emit_rep_gbps, r.emit_rep_mpps,
            r.staggered_first_recov_us, r.verified);
    };

    const std::vector<uint32_t> sizes = verify_only ? std::vector<uint32_t>{1408} : std::vector<uint32_t>{1408, 65536};
    const std::vector<uint32_t> ws = verify_only ? std::vector<uint32_t>{128, 256} : std::vector<uint32_t>{128, 256, 1024, 4096, 16384};

    for (uint32_t S : sizes) {
        for (uint32_t W : ws) {
            ProgressiveMode2Row r;
            r.codec = kCodecName;
            r.variant = kVariantName;
            r.isa = kIsaName;
            r.W = W;
            r.S = S;
            if (W > CCAT_MAX_WINDOW_PACKETS) {
                r.status = "unsupported_W";
                r.notes = "CCAT_MAX_WINDOW_PACKETS=192";
                emit(r);
                continue;
            }
            const uint32_t n_src = verify_only ? 512u : (S <= 2048 ? 2560u : 1024u);
            SourcePayloadStore payloads;
            payloads.init(n_src, S, W ^ 0xCC01u);
            CCatSettings cfg{};
            cfg.WindowPackets = W;
            cfg.WindowMsec = kCCatWindowMsec;
            CCatCodec enc = nullptr;
            if (CCAT_FAILED(ccat_create(&cfg, &enc))) std::abort();

            std::vector<double> add_samples;
            std::vector<double> emit_samples;
            add_samples.reserve(n_src);
            emit_samples.reserve(n_src / 4 + 16);

            for (uint32_t s = 0; s < n_src; ++s) {
                CCatOriginal orig{payloads.ptr(s), S, s};
                auto t0 = Clock::now();
                if (CCAT_FAILED(ccat_encode_original(enc, &orig))) std::abort();
                auto t1 = Clock::now();
                if (s >= W) add_samples.push_back(elapsed_us(t0, t1));

                if (s >= W && ((s + 1) % 4) == 0) {
                    CCatRecovery rec{};
                    auto e0 = Clock::now();
                    if (CCAT_FAILED(ccat_encode_recovery(enc, &rec))) std::abort();
                    auto e1 = Clock::now();
                    do_not_optimize_ptr(rec.Data);
                    emit_samples.push_back(elapsed_us(e0, e1));
                }
            }
            ccat_destroy(enc);

            // Staggered mid-burst first-recovery causal latency (drop 2 separated packets + recover 1st on first covering repair)
            double first_rec_us = 0.0;
            {
                const uint32_t total = W + 32;
                struct FirstCtx {
                    const SourcePayloadStore* payloads;
                    uint32_t target_seq;
                    bool got;
                    Clock::time_point t_done;
                } fctx{&payloads, W + 4, false, Clock::now()};
                auto cb = [](CCatOriginal orig, CCatAppContext ctx_ptr) {
                    auto* fc = static_cast<FirstCtx*>(ctx_ptr);
                    verify_memcmp_or_abort(fc->payloads->ptr(static_cast<uint32_t>(orig.SequenceNumber)),
                                           orig.Data, orig.Bytes, "ccat staggered verify");
                    if (orig.SequenceNumber == fc->target_seq && !fc->got) {
                        fc->got = true;
                        fc->t_done = Clock::now();
                    }
                };
                std::vector<double> rec_lat;
                const int reps = verify_only ? 5 : 51;
                for (int it = 0; it < reps; ++it) {
                    CCatSettings ec{W, kCCatWindowMsec, nullptr, nullptr};
                    CCatSettings dc{W, kCCatWindowMsec, &fctx, cb};
                    CCatCodec e = nullptr, d = nullptr;
                    if (CCAT_FAILED(ccat_create(&ec, &e)) || CCAT_FAILED(ccat_create(&dc, &d))) std::abort();
                    fctx.got = false;
                    for (uint32_t s = 0; s < total; ++s) {
                        CCatOriginal orig{payloads.ptr(s), S, s};
                        if (CCAT_FAILED(ccat_encode_original(e, &orig))) std::abort();
                        if (s != fctx.target_seq && s != fctx.target_seq + 10) {
                            if (CCAT_FAILED(ccat_decode_original(d, &orig))) std::abort();
                        }
                        if (s == fctx.target_seq + 1) {
                            CCatRecovery rec{};
                            if (CCAT_FAILED(ccat_encode_recovery(e, &rec))) std::abort();
                            auto r0 = Clock::now();
                            if (CCAT_FAILED(ccat_decode_recovery(d, &rec))) std::abort();
                            if (!fctx.got) std::abort();
                            rec_lat.push_back(elapsed_us(r0, fctx.t_done));
                            break;
                        }
                    }
                    ccat_destroy(e);
                    ccat_destroy(d);
                }
                first_rec_us = compute_prog_stats(std::move(rec_lat)).p50;
            }

            ProgressiveStats as = compute_prog_stats(std::move(add_samples));
            ProgressiveStats es = compute_prog_stats(std::move(emit_samples));
            r.add_src_p50_us = as.p50;
            r.add_src_p99_us = as.p99;
            r.add_src_p999_us = as.p999;
            r.add_src_gbps = payload_gbps(S, as.mean);
            r.emit_rep_p50_us = es.p50;
            r.emit_rep_p99_us = es.p99;
            r.emit_rep_p999_us = es.p999;
            r.emit_rep_mpps = (es.p50 > 0.0) ? (1.0 / es.p50) : 0.0;
            r.emit_rep_gbps = payload_gbps(S, es.p50);
            r.staggered_first_recov_us = first_rec_us;
            r.samples = es.samples;
            r.verified = 1;
            r.notes = "steady-state full window W=" + std::to_string(W);
            emit(r);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts = parse_cli(argc, argv);

    // Pre-initialize CCat's global GF(256) lookup tables on main thread before any threading
    {
        CCatSettings init_cfg{};
        init_cfg.WindowPackets = 64;
        init_cfg.WindowMsec = kCCatWindowMsec;
        CCatCodec init_codec = nullptr;
        if (CCAT_FAILED(ccat_create(&init_cfg, &init_codec))) {
            std::fprintf(stderr, "[FATAL] ccat_create() initialization failed\n");
            return 1;
        }
        ccat_destroy(init_codec);
    }
    pin_current_thread_to_cpu(0);

    if (!opts.prog_out_path.empty() || opts.prog_only) {
        run_ccat_progressive_suite(opts.verify_only, opts.prog_out_path, opts.prog_append);
        if (opts.prog_only) return 0;
    }

    if (opts.verify_only) {
        std::fprintf(stderr, "[bench_ccat] Running --verify-only memcmp gate...\n");
        benchmark_single_config(128, 1408,  0.10, Mode2LossKind::Uniform, 5,  false, true);
        benchmark_single_config(128, 1408,  0.25, Mode2LossKind::Uniform, 15, false, true);
        benchmark_single_config(128, 1408,  0.25, Mode2LossKind::Burst,   16, false, true);
        benchmark_single_config(128, 1408,  0.10, Mode2LossKind::Burst,   32, true,  true);
        benchmark_single_config(128, 1408,  0.25, Mode2LossKind::Burst,   32, true,  true);
        benchmark_single_config(128, 65536, 0.10, Mode2LossKind::Uniform, 5,  false, true);
        benchmark_single_config(128, 65536, 0.25, Mode2LossKind::Uniform, 15, false, true);
        benchmark_single_config(128, 65536, 0.25, Mode2LossKind::Burst,   16, false, true);
        benchmark_single_config(128, 65536, 0.25, Mode2LossKind::Burst,   32, true,  true);
        Mode2Row mt = benchmark_multi_stream(2);
        std::fprintf(stderr, "  [PASS] ccat_mt_t2 (enc=%.3f GB/s dec=%.3f GB/s rec=%u)\n",
                     mt.encode_gbps, mt.decode_gbps, mt.recovered_pkts);
        std::fprintf(stderr, "[bench_ccat] --verify-only PASSED (100%% memcmp verified)\n");
        return 0;
    }

    RowSink sink(opts.out_path, opts.append);

    for (uint32_t S : matrix_payload_sizes()) {
        for (uint32_t W : matrix_window_widths()) {
            if (W > CCAT_MAX_WINDOW_PACKETS) {
                sink.write(make_status_row(
                    kCodecName, kVariantName, kIsaName, 1, W, S, 0.10, "uniform", 5,
                    "unsupported_W", "CCAT_MAX_WINDOW_PACKETS=192"));
                continue;
            }

            for (double r : matrix_repair_rates()) {
                // 1. Uniform drops
                const uint32_t drop_pct = uniform_drop_pct_for_rate(r);
                sink.write(benchmark_single_config(W, S, r, Mode2LossKind::Uniform, drop_pct, false, false));

                // 2. Contiguous bursts
                const uint32_t steady_cap = steady_burst_capacity(W, r);
                for (uint32_t E : matrix_burst_lengths(W, r)) {
                    if (E >= W) {
                        sink.write(make_status_row(
                            kCodecName, kVariantName, kIsaName, 1, W, S, r, "burst", E,
                            "infeasible_window", "E>=W"));
                    } else if (E <= steady_cap) {
                        sink.write(benchmark_single_config(W, S, r, Mode2LossKind::Burst, E, false, false));
                    } else {
                        sink.write(benchmark_single_config(W, S, r, Mode2LossKind::Burst, E, true, false));
                    }
                }
            }
        }
    }

    // Multi-stream scaling on representative config (W=128, S=1408, 10% repair, 5% uniform loss)
    for (int t : multi_stream_thread_counts()) {
        sink.write(benchmark_multi_stream(t));
    }

    return 0;
}
