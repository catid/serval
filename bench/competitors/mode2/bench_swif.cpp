#include "mode2_common.hpp"

extern "C" {
#include "swif_api.h"
}

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace serval_bench;
using namespace serval_bench::mode2;

static constexpr const char* kCodecName = "swif";
static constexpr const char* kVariantName = "rfc8681_rlc_gf256";
static constexpr const char* kIsaName = "scalar";

// Guard against swif-codec's O(W^3) / O(N^2 * S) no-eviction reference decoder hanging
static constexpr double kDecodeTimeoutUs = 8000000.0; // 8s hard timeout per decode probe
static constexpr double kMaxEstPivotCopyBytes = 60e9; // >60 GB of calloc+memcpy guaranteed >10s

struct PreEncodedSwifRepair {
    esi_t first_esi = 0;
    uint32_t nss = 0;
    uint32_t repair_key = 0;
    size_t offset = 0;
};

struct PreEncodedStream {
    Mode2Trace trace;
    AlignedBuffer repair_arena;
    std::vector<PreEncodedSwifRepair> repairs;
    uint32_t extra_flush_repairs = 0;
    bool timed_out = false;
};

inline uint32_t make_repair_key(uint32_t repair_seq) {
    // swif_rlc_api casts key to uint16_t; keep in [1..65535]
    return (repair_seq % 65535u) + 1u;
}

uint32_t uniform_source_count(uint32_t W, uint32_t S) {
    if (W == 128) return (S <= 2048) ? 512u : 256u;
    if (W == 1024) return (S <= 2048) ? 1536u : 1280u;
    if (W == 4096) return (S <= 2048) ? 4608u : 4224u;
    return W + 256u;
}

struct VerifyCallbackCtx {
    const Mode2Trace* trace = nullptr;
    const SourcePayloadStore* payloads = nullptr;
    std::vector<uint8_t>* recovered_mask = nullptr;
    uint32_t recovered_count = 0;
    const char* label = "";
};

// CRITICAL: swif-codec passes an internal pivot buffer pointer that may be freed/reallocated
// on subsequent eliminations, so memcmp verification MUST happen synchronously inside the callback
// and the application must NOT free `new_symbol_buf`.
void on_decoded_verify(void* context, void* new_symbol_buf, esi_t esi) {
    auto* ctx = static_cast<VerifyCallbackCtx*>(context);
    const uint32_t seq = static_cast<uint32_t>(esi);
    if (seq >= ctx->trace->num_source_pkts) {
        std::fprintf(stderr, "[FATAL] %s: swif decoded out-of-range esi=%u\n", ctx->label, seq);
        std::abort();
    }
    verify_memcmp_or_abort(ctx->payloads->ptr(seq), new_symbol_buf, ctx->payloads->pkt_bytes, ctx->label);
    if (ctx->trace->source_dropped[seq] && !(*ctx->recovered_mask)[seq]) {
        (*ctx->recovered_mask)[seq] = 1;
        ++ctx->recovered_count;
    }
}

struct TimedCallbackCtx {
    const Mode2Trace* trace = nullptr;
    RecoveryStage* stage = nullptr;
    uint32_t pkt_bytes = 0;
    bool copy_recovered = true;
    bool measure_burst = false;
    uint32_t recovered_total = 0;
    uint32_t burst_recovered = 0;
};

void on_decoded_timed(void* context, void* new_symbol_buf, esi_t esi) {
    auto* ctx = static_cast<TimedCallbackCtx*>(context);
    const uint32_t seq = static_cast<uint32_t>(esi);
    const uint32_t slot = ctx->stage ? ctx->stage->slot_for(seq) : RecoveryStage::kNoSlot;
    if (slot != RecoveryStage::kNoSlot) {
        if (ctx->copy_recovered) {
            std::memcpy(ctx->stage->slot_ptr(slot), new_symbol_buf, ctx->pkt_bytes);
        } else {
            do_not_optimize_ptr(new_symbol_buf);
        }
        ++ctx->recovered_total;
        if (ctx->measure_burst &&
            seq >= ctx->trace->burst_start_seq && seq < ctx->trace->burst_end_seq)
        {
            ++ctx->burst_recovered;
        }
    } else {
        do_not_optimize_ptr(new_symbol_buf);
    }
}

void feed_swif_repair_to_decoder(
    swif_decoder_t* dec,
    const PreEncodedSwifRepair& pr,
    uint8_t* repair_data_ptr)
{
    if (swif_decoder_reset_coding_window(dec) != SWIF_STATUS_OK) std::abort();
    for (uint32_t esi = pr.first_esi; esi < pr.first_esi + pr.nss; ++esi) {
        if (swif_decoder_add_source_symbol_to_coding_window(dec, esi) != SWIF_STATUS_OK) std::abort();
    }
    if (swif_decoder_generate_coding_coefs(dec, pr.repair_key, 0) != SWIF_STATUS_OK) std::abort();
    if (swif_decoder_decode_with_new_repair_symbol(dec, repair_data_ptr, pr.first_esi) != SWIF_STATUS_OK) {
        std::abort();
    }
}

PreEncodedStream build_and_verify_stream(
    const Mode2Trace& base_trace,
    const SourcePayloadStore& payloads,
    uint32_t max_extra_repairs,
    double decode_timeout_us,
    const std::string& label)
{
    PreEncodedStream out;
    out.trace = base_trace;
    const uint32_t W = out.trace.W;
    const uint32_t S = payloads.pkt_bytes;

    const size_t stride = ((static_cast<size_t>(S) + 63u) / 64u) * 64u;
    const uint32_t max_repairs = out.trace.num_repair_pkts + max_extra_repairs;
    out.repair_arena.allocate(static_cast<size_t>(max_repairs) * stride, 64);
    out.repairs.reserve(max_repairs);

    std::vector<uint8_t> recovered_mask(out.trace.num_source_pkts, 0);
    VerifyCallbackCtx vctx;
    vctx.trace = &out.trace;
    vctx.payloads = &payloads;
    vctx.recovered_mask = &recovered_mask;
    vctx.label = label.c_str();

    swif_encoder_t* enc = swif_encoder_create(
        SWIF_CODEPOINT_RLC_GF_256_FULL_DENSITY_CODEC, 0, S, W);
    swif_decoder_t* dec = swif_decoder_create(
        SWIF_CODEPOINT_RLC_GF_256_FULL_DENSITY_CODEC, 0, S, W, 2u * W);
    if (!enc || !dec) {
        std::fprintf(stderr, "[FATAL] %s: swif create failed\n", label.c_str());
        std::abort();
    }
    if (swif_decoder_set_callback_functions(dec, nullptr, nullptr, &on_decoded_verify, &vctx) != SWIF_STATUS_OK) {
        std::fprintf(stderr, "[FATAL] %s: swif_decoder_set_callback_functions failed\n", label.c_str());
        std::abort();
    }

    const auto t_start = Clock::now();
    uint32_t ev_counter = 0;

    for (const auto& ev : out.trace.events) {
        if ((ev.is_repair || (++ev_counter & 15u) == 0) && decode_timeout_us > 0.0) {
            if (elapsed_us(t_start, Clock::now()) > decode_timeout_us) {
                out.timed_out = true;
                swif_encoder_release(enc);
                swif_decoder_release(dec);
                return out;
            }
        }

        if (!ev.is_repair) {
            if (swif_encoder_add_source_symbol_to_coding_window(
                    enc, const_cast<uint8_t*>(payloads.ptr(ev.seq)), ev.seq) != SWIF_STATUS_OK)
            {
                std::fprintf(stderr, "[FATAL] %s: swif_encoder_add_source_symbol failed seq=%u\n",
                             label.c_str(), ev.seq);
                std::abort();
            }
            if (!ev.dropped) {
                if (swif_decoder_decode_with_new_source_symbol(
                        dec, const_cast<uint8_t*>(payloads.ptr(ev.seq)), ev.seq) != SWIF_STATUS_OK)
                {
                    std::fprintf(stderr, "[FATAL] %s: swif_decoder_decode_with_new_source_symbol failed seq=%u\n",
                                 label.c_str(), ev.seq);
                    std::abort();
                }
            }
        } else {
            const uint32_t key = make_repair_key(ev.seq);
            if (swif_encoder_generate_coding_coefs(enc, key, 0) != SWIF_STATUS_OK) std::abort();

            const size_t offset = out.repairs.size() * stride;
            void* dst_ptr = out.repair_arena.data() + offset;
            if (swif_build_repair_symbol(enc, &dst_ptr) != SWIF_STATUS_OK) std::abort();

            esi_t first = 0, last = 0;
            uint32_t nss = 0;
            if (swif_encoder_get_coding_window_information(enc, &first, &last, &nss) != SWIF_STATUS_OK) {
                std::abort();
            }

            PreEncodedSwifRepair pr;
            pr.first_esi = first;
            pr.nss = nss;
            pr.repair_key = key;
            pr.offset = offset;
            out.repairs.push_back(pr);

            if (!ev.dropped) {
                feed_swif_repair_to_decoder(dec, pr, out.repair_arena.data() + offset);
            }
        }
    }

    // Trailing flush repairs for GF(256) random linear code (~0.39% chance of +1 repair needed)
    while (vctx.recovered_count < out.trace.dropped_source_pkts &&
           out.extra_flush_repairs < max_extra_repairs)
    {
        if (decode_timeout_us > 0.0 && elapsed_us(t_start, Clock::now()) > decode_timeout_us) {
            out.timed_out = true;
            swif_encoder_release(enc);
            swif_decoder_release(dec);
            return out;
        }

        const uint32_t rseq = out.trace.num_repair_pkts++;
        const uint32_t key = make_repair_key(rseq);
        if (swif_encoder_generate_coding_coefs(enc, key, 0) != SWIF_STATUS_OK) std::abort();

        const size_t offset = out.repairs.size() * stride;
        void* dst_ptr = out.repair_arena.data() + offset;
        if (swif_build_repair_symbol(enc, &dst_ptr) != SWIF_STATUS_OK) std::abort();

        esi_t first = 0, last = 0;
        uint32_t nss = 0;
        if (swif_encoder_get_coding_window_information(enc, &first, &last, &nss) != SWIF_STATUS_OK) {
            std::abort();
        }

        Mode2Event rep_ev;
        rep_ev.is_repair = true;
        rep_ev.seq = rseq;
        rep_ev.dropped = false;
        rep_ev.window_end_seq = out.trace.num_source_pkts - 1;
        out.trace.events.push_back(rep_ev);

        PreEncodedSwifRepair pr;
        pr.first_esi = first;
        pr.nss = nss;
        pr.repair_key = key;
        pr.offset = offset;
        out.repairs.push_back(pr);
        ++out.extra_flush_repairs;

        feed_swif_repair_to_decoder(dec, pr, out.repair_arena.data() + offset);
    }

    swif_encoder_release(enc);
    swif_decoder_release(dec);

    if (vctx.recovered_count != out.trace.dropped_source_pkts) {
        std::fprintf(stderr,
            "[FATAL] %s: incomplete swif recovery: recovered %u / %u dropped packets "
            "(after %u extra flush repairs)\n",
            label.c_str(), vctx.recovered_count, out.trace.dropped_source_pkts, out.extra_flush_repairs);
        std::abort();
    }

    return out;
}

void run_encode_once(const Mode2Trace& tr, const SourcePayloadStore& payloads, AlignedBuffer& rep_scratch) {
    const uint32_t W = tr.W;
    const uint32_t S = payloads.pkt_bytes;

    swif_encoder_t* enc = swif_encoder_create(
        SWIF_CODEPOINT_RLC_GF_256_FULL_DENSITY_CODEC, 0, S, W);
    if (!enc) std::abort();

    for (const auto& ev : tr.events) {
        if (!ev.is_repair) {
            if (swif_encoder_add_source_symbol_to_coding_window(
                    enc, const_cast<uint8_t*>(payloads.ptr(ev.seq)), ev.seq) != SWIF_STATUS_OK)
            {
                std::abort();
            }
        } else {
            const uint32_t key = make_repair_key(ev.seq);
            if (swif_encoder_generate_coding_coefs(enc, key, 0) != SWIF_STATUS_OK) std::abort();
            void* dst = rep_scratch.data();
            if (swif_build_repair_symbol(enc, &dst) != SWIF_STATUS_OK) std::abort();
            do_not_optimize_ptr(dst);
        }
    }
    swif_encoder_release(enc);
}

LatencyStats measure_repair_emit_latency(
    const Mode2Trace& tr,
    const SourcePayloadStore& payloads,
    AlignedBuffer& rep_scratch)
{
    const uint32_t W = tr.W;
    const uint32_t S = payloads.pkt_bytes;
    std::vector<double> samples;
    samples.reserve(256);

    const auto start_all = Clock::now();
    for (int iter = 0; iter < 8; ++iter) {
        swif_encoder_t* enc = swif_encoder_create(
            SWIF_CODEPOINT_RLC_GF_256_FULL_DENSITY_CODEC, 0, S, W);
        if (!enc) std::abort();

        for (const auto& ev : tr.events) {
            if (!ev.is_repair) {
                if (swif_encoder_add_source_symbol_to_coding_window(
                        enc, const_cast<uint8_t*>(payloads.ptr(ev.seq)), ev.seq) != SWIF_STATUS_OK)
                {
                    std::abort();
                }
            } else {
                const uint32_t key = make_repair_key(ev.seq);
                void* dst = rep_scratch.data();
                const bool steady = (ev.window_end_seq + 1 >= W);
                if (steady) {
                    auto t0 = Clock::now();
                    if (swif_encoder_generate_coding_coefs(enc, key, 0) != SWIF_STATUS_OK) std::abort();
                    if (swif_build_repair_symbol(enc, &dst) != SWIF_STATUS_OK) std::abort();
                    auto t1 = Clock::now();
                    do_not_optimize_ptr(dst);
                    samples.push_back(elapsed_us(t0, t1));
                } else {
                    if (swif_encoder_generate_coding_coefs(enc, key, 0) != SWIF_STATUS_OK) std::abort();
                    if (swif_build_repair_symbol(enc, &dst) != SWIF_STATUS_OK) std::abort();
                    do_not_optimize_ptr(dst);
                }
            }
        }
        swif_encoder_release(enc);

        if (samples.size() >= 100) break;
        if (samples.size() >= 15 && elapsed_us(start_all, Clock::now()) >= 300000.0) break;
    }
    return compute_stats(std::move(samples));
}

double run_decode_once(
    const PreEncodedStream& stream,
    const SourcePayloadStore& payloads,
    RecoveryStage& stage,
    bool copy_recovered,
    bool measure_burst,
    double* burst_us_out)
{
    const auto& tr = stream.trace;
    const uint32_t W = tr.W;
    const uint32_t S = payloads.pkt_bytes;
    const uint32_t burst_len = tr.burst_end_seq - tr.burst_start_seq;

    if (copy_recovered) {
        stage.poison();
    }

    TimedCallbackCtx tctx;
    tctx.trace = &tr;
    tctx.stage = &stage;
    tctx.pkt_bytes = S;
    tctx.copy_recovered = copy_recovered;
    tctx.measure_burst = measure_burst;

    swif_decoder_t* dec = swif_decoder_create(
        SWIF_CODEPOINT_RLC_GF_256_FULL_DENSITY_CODEC, 0, S, W, 2u * W);
    if (!dec) std::abort();
    if (swif_decoder_set_callback_functions(dec, nullptr, nullptr, &on_decoded_timed, &tctx) != SWIF_STATUS_OK) {
        std::abort();
    }

    bool burst_started = false;
    bool burst_done = false;
    Clock::time_point t_burst_start{};
    Clock::time_point t_burst_end{};

    const auto t_dec_start = Clock::now();

    for (const auto& ev : tr.events) {
        if (!ev.is_repair) {
            if (!ev.dropped) {
                if (swif_decoder_decode_with_new_source_symbol(
                        dec, const_cast<uint8_t*>(payloads.ptr(ev.seq)), ev.seq) != SWIF_STATUS_OK)
                {
                    std::abort();
                }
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
                feed_swif_repair_to_decoder(
                    dec, pr, const_cast<uint8_t*>(stream.repair_arena.data() + pr.offset));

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
    swif_decoder_release(dec);

    if (tctx.recovered_total != tr.dropped_source_pkts) {
        std::fprintf(stderr, "[FATAL] swif timed decode recovered %u != %u\n",
                     tctx.recovered_total, tr.dropped_source_pkts);
        std::abort();
    }
    if (copy_recovered) {
        stage.verify_all(payloads, "swif_timed_dec_memcmp");
    }
    if (measure_burst && burst_us_out) {
        if (!burst_done) {
            std::fprintf(stderr, "[FATAL] swif burst recovery did not complete (%u / %u)\n",
                         tctx.burst_recovered, burst_len);
            std::abort();
        }
        *burst_us_out = elapsed_us(t_burst_start, t_burst_end);
    }
    return elapsed_us(t_dec_start, t_dec_end);
}

// Cached steady-state encode-only measurement per (W, S, cadence) so repeated
// skipped_slow loss patterns at the same (W, S, rate) do not re-allocate 1 GB or re-run.
struct CachedEncodeOnly {
    uint32_t W = 0;
    uint32_t S = 0;
    uint32_t cadence = 0;
    uint32_t actual_src = 0;
    uint32_t emitted = 0;
    double enc_mpps = 0.0;
    double enc_gbps = 0.0;
    double rep_p50_us = 0.0;
    double rep_p99_us = 0.0;
    size_t samples = 0;
};

// Measure steady-state full-window encode throughput & repair emission latency when
// swif-codec's O(W^3)/O(N^2*S) no-eviction reference decoder exceeds our 10s runtime cap.
Mode2Row benchmark_encode_only_when_decode_slow(
    uint32_t W,
    uint32_t S,
    double repair_rate,
    const std::string& pat_str,
    uint32_t loss_param,
    const std::string& reason)
{
    static std::vector<CachedEncodeOnly> cache;
    const uint32_t cadence = repair_cadence(repair_rate);

    const CachedEncodeOnly* hit = nullptr;
    for (const auto& entry : cache) {
        if (entry.W == W && entry.S == S && entry.cadence == cadence) {
            hit = &entry;
            break;
        }
    }

    if (!hit) {
        const uint32_t probe_repairs = (W >= 16384 && S >= 65536) ? 5u
                                     : (W >= 4096 && S >= 65536)  ? 11u
                                     : 25u;
        const uint32_t steady_src = probe_repairs * cadence;
        const uint32_t total_src = W + steady_src;

        SourcePayloadStore payloads;
        payloads.init(total_src, S, mix_seed(0x501F0000ULL, W, S));
        AlignedBuffer rep_scratch(S, 64);

        swif_encoder_t* enc = swif_encoder_create(
            SWIF_CODEPOINT_RLC_GF_256_FULL_DENSITY_CODEC, 0, S, W);
        if (!enc) std::abort();

        // Fill window to exact width W
        for (uint32_t seq = 0; seq < W; ++seq) {
            if (swif_encoder_add_source_symbol_to_coding_window(enc, payloads.ptr(seq), seq) != SWIF_STATUS_OK) {
                std::abort();
            }
        }

        // Warmup 1 full-window repair
        {
            if (swif_encoder_generate_coding_coefs(enc, 1, 0) != SWIF_STATUS_OK) std::abort();
            void* dst = rep_scratch.data();
            if (swif_build_repair_symbol(enc, &dst) != SWIF_STATUS_OK) std::abort();
            do_not_optimize_ptr(dst);
        }

        std::vector<double> rep_samples;
        rep_samples.reserve(probe_repairs);

        const auto t_steady_start = Clock::now();
        uint32_t seq = W;
        uint32_t emitted = 0;
        for (uint32_t k = 0; k < probe_repairs; ++k) {
            for (uint32_t c = 0; c < cadence; ++c, ++seq) {
                if (swif_encoder_add_source_symbol_to_coding_window(enc, payloads.ptr(seq), seq) != SWIF_STATUS_OK) {
                    std::abort();
                }
            }
            const uint32_t key = make_repair_key(k + 2u);
            void* dst = rep_scratch.data();
            auto r0 = Clock::now();
            if (swif_encoder_generate_coding_coefs(enc, key, 0) != SWIF_STATUS_OK) std::abort();
            if (swif_build_repair_symbol(enc, &dst) != SWIF_STATUS_OK) std::abort();
            auto r1 = Clock::now();
            do_not_optimize_ptr(dst);
            rep_samples.push_back(elapsed_us(r0, r1));
            ++emitted;
            if (emitted >= 5 && elapsed_us(t_steady_start, r1) >= 2000000.0) break;
        }
        const double steady_us = elapsed_us(t_steady_start, Clock::now());
        swif_encoder_release(enc);

        const uint32_t actual_src = emitted * cadence;
        LatencyStats rep_st = compute_stats(std::move(rep_samples));
        CachedEncodeOnly entry;
        entry.W = W;
        entry.S = S;
        entry.cadence = cadence;
        entry.actual_src = actual_src;
        entry.emitted = emitted;
        entry.enc_gbps = payload_gbps(static_cast<uint64_t>(actual_src) * S, steady_us);
        entry.enc_mpps = (steady_us > 0.0)
            ? (static_cast<double>(actual_src + emitted) / steady_us) : 0.0;
        entry.rep_p50_us = rep_st.p50_us;
        entry.rep_p99_us = rep_st.p99_us;
        entry.samples = rep_st.samples;
        cache.push_back(entry);
        hit = &cache.back();
    }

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
    row.status = "skipped_slow";
    row.num_source_pkts = hit->actual_src;
    row.num_repair_pkts = hit->emitted;
    row.recovered_pkts = 0;
    row.per_worker_source_pkts = hit->actual_src;
    row.per_worker_repair_pkts = hit->emitted;
    row.per_worker_recovered_pkts = 0;
    row.placement = "compact";
    row.output_copy_mode = "encode_only";
    row.encode_mpps = hit->enc_mpps;
    row.encode_gbps = hit->enc_gbps;
    row.repair_emit_p50_us = hit->rep_p50_us;
    row.repair_emit_p99_us = hit->rep_p99_us;
    row.samples = hit->samples;
    row.verified = 0;

    std::ostringstream notes;
    notes << reason
          << ";encode_only_measured(enc_gbps=" << fmt_dbl(hit->enc_gbps, 4)
          << ",enc_mpps=" << fmt_dbl(hit->enc_mpps, 4)
          << ",rep_p50_us=" << fmt_dbl(hit->rep_p50_us, 1) << ")";
    row.notes = notes.str();
    return row;
}

Mode2Row benchmark_single_config(
    uint32_t W,
    uint32_t S,
    double repair_rate,
    Mode2LossKind kind,
    uint32_t loss_param,
    bool burst_tail_mode,
    bool verify_only,
    bool copy_recovered)
{
    const std::string pat_str = (kind == Mode2LossKind::Uniform) ? "uniform" : "burst";
    std::ostringstream lbl;
    lbl << "swif_W" << W << "_S" << S << "_r" << static_cast<int>(repair_rate * 100.0 + 0.5)
        << "_" << pat_str << "_" << loss_param;
    const std::string label = lbl.str();

    Mode2Trace base_trace;
    if (kind == Mode2LossKind::Uniform) {
        const uint32_t nsrc = verify_only ? std::min(uniform_source_count(W, S), std::max(W + 128u, 256u))
                                          : uniform_source_count(W, S);
        base_trace = generate_mode2_trace(W, repair_rate, Mode2LossKind::Uniform, loss_param, nsrc);
    } else if (burst_tail_mode) {
        base_trace = generate_burst_tail_trace(W, repair_rate, loss_param, loss_param);
    } else {
        const uint32_t nsrc = steady_burst_source_count(W, repair_rate, loss_param);
        base_trace = generate_mode2_trace(W, repair_rate, Mode2LossKind::Burst, loss_param, nsrc);
    }

    // Analytic fast-check: swif_full_symbol_impl.c never evicts pivots and clones every
    // stored pivot on every arrival (even when coef==0), doing ~N^2 * S bytes of calloc+memcpy.
    const double est_pivot_copy_bytes =
        static_cast<double>(base_trace.num_source_pkts) *
        static_cast<double>(base_trace.num_source_pkts) *
        static_cast<double>(S);
    if (!verify_only && est_pivot_copy_bytes > kMaxEstPivotCopyBytes) {
        return benchmark_encode_only_when_decode_slow(
            W, S, repair_rate, pat_str, loss_param,
            "swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s");
    }

    SourcePayloadStore payloads;
    payloads.init(base_trace.num_source_pkts, S, mix_seed(W, loss_param, static_cast<uint64_t>(kind)));

    // Mandatory full bit-exact memcmp verification + pre-encoding (with 8s live timeout guard)
    PreEncodedStream stream = build_and_verify_stream(
        base_trace, payloads, 16, verify_only ? 0.0 : kDecodeTimeoutUs, label);

    if (stream.timed_out) {
        return benchmark_encode_only_when_decode_slow(
            W, S, repair_rate, pat_str, loss_param,
            "swif_O(W^3)+O(N^2*S)_reference_decoder_timeout_8s");
    }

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
    row.per_worker_source_pkts = stream.trace.num_source_pkts;
    row.per_worker_repair_pkts = stream.trace.num_repair_pkts;
    row.per_worker_recovered_pkts = stream.trace.dropped_source_pkts;
    row.placement = "compact";
    row.output_copy_mode = copy_mode_str(copy_recovered);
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
        std::fprintf(stderr, "  [PASS] %s (src=%llu rep=%llu rec=%llu extra=%u)\n",
                     label.c_str(),
                     static_cast<unsigned long long>(row.num_source_pkts),
                     static_cast<unsigned long long>(row.num_repair_pkts),
                     static_cast<unsigned long long>(row.recovered_pkts),
                     stream.extra_flush_repairs);
        return row;
    }

    AlignedBuffer rep_scratch(S, 64);

    BenchBudget budget;
    budget.warmup_iters = 2;
    budget.min_samples = 5;
    budget.max_samples = 51;
    budget.target_total_ms = 250.0;
    budget.max_total_ms = 2500.0;

    // 1. Clean encode throughput
    LatencyStats enc_stats = run_timed_loop([&]() {
        run_encode_once(stream.trace, payloads, rep_scratch);
    }, budget);

    const uint64_t payload_bytes = static_cast<uint64_t>(stream.trace.num_source_pkts) * S;
    const uint64_t total_enc_pkts =
        static_cast<uint64_t>(stream.trace.num_source_pkts) + stream.trace.num_repair_pkts;
    row.encode_mpps = (enc_stats.p50_us > 0.0)
        ? (static_cast<double>(total_enc_pkts) / enc_stats.p50_us) : 0.0;
    row.encode_gbps = payload_gbps(payload_bytes, enc_stats.p50_us);

    // 2. Per-repair emission latency (p50 / p99)
    LatencyStats rep_stats = measure_repair_emit_latency(stream.trace, payloads, rep_scratch);
    row.repair_emit_p50_us = rep_stats.p50_us;
    row.repair_emit_p99_us = rep_stats.p99_us;

    // 3. Clean decode throughput + burst recovery latency
    RecoveryStage stage;
    stage.init(stream.trace, S);

    const bool is_burst = (kind == Mode2LossKind::Burst);
    std::vector<double> dec_samples;
    std::vector<double> burst_samples;

    double probe_burst = 0.0;
    double first_us = run_decode_once(stream, payloads, stage, copy_recovered, is_burst, &probe_burst);
    dec_samples.push_back(first_us);
    if (is_burst) burst_samples.push_back(probe_burst);

    // Adaptive iterations bounded so slow O(W^3) cases finish cleanly
    int min_s = (first_us > 1000000.0) ? 2 : ((first_us > 250000.0) ? 3 : 7);
    int max_s = (first_us > 500000.0) ? 3 : 21;
    double accum_ms = first_us * 1e-3;
    for (int i = 1; i < max_s; ++i) {
        if (i >= min_s && accum_ms >= 400.0) break;
        if (i >= 2 && accum_ms >= 3000.0) break;
        double b_us = 0.0;
        double d_us = run_decode_once(stream, payloads, stage, copy_recovered, is_burst, &b_us);
        dec_samples.push_back(d_us);
        if (is_burst) burst_samples.push_back(b_us);
        accum_ms += d_us * 1e-3;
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

Mode2Row benchmark_multi_stream(
    int threads,
    const std::string& placement,
    bool copy_recovered)
{
    const uint32_t W = 128;
    const uint32_t S = 1408;
    const double repair_rate = 0.10;
    const uint32_t drop_pct = 5;
    const uint32_t nsrc = uniform_source_count(W, S);

    const std::vector<int> phys_cpus = discover_physical_cpus();
    const std::vector<int> pinned_cpus = (placement == "ccd_spread")
        ? select_cpus_ccd_spread(phys_cpus, threads)
        : select_cpus_compact(phys_cpus, threads);

    const Mode2Trace base_trace =
        generate_mode2_trace(W, repair_rate, Mode2LossKind::Uniform, drop_pct, nsrc);

    // Allocate per-thread state descriptors; initialize payloads/streams INSIDE
    // each pinned worker thread for true worker-local NUMA/L3 first-touch (B8).
    struct ThreadState {
        SourcePayloadStore payloads;
        PreEncodedStream stream;
        RecoveryStage stage;
    };
    std::vector<ThreadState> states(static_cast<size_t>(threads));

    const int num_batches = 5;
    SpinBarrier barrier(threads);
    std::vector<double> enc_batch_us(num_batches, 0.0);
    std::vector<double> dec_batch_us(num_batches, 0.0);
    std::atomic<int> pinned_ok{0};

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            if (pin_current_thread_to_cpu_checked(pinned_cpus[static_cast<size_t>(t) % pinned_cpus.size()])) {
                pinned_ok.fetch_add(1, std::memory_order_relaxed);
            }
            auto& st = states[t];
            st.payloads.init(nsrc, S, mix_seed(0x501F7777ULL, t, W));
            std::string lbl = "swif_mt_t" + std::to_string(t);
            st.stream = build_and_verify_stream(base_trace, st.payloads, 16, 0.0, lbl);
            st.stage.init(st.stream.trace, S);
            AlignedBuffer rep_scratch(S, 64);

            // Warmup
            run_encode_once(st.stream.trace, st.payloads, rep_scratch);
            run_decode_once(st.stream, st.payloads, st.stage, copy_recovered, false, nullptr);

            for (int b = 0; b < num_batches; ++b) {
                const auto t0 = barrier.arrive_and_wait();
                run_encode_once(st.stream.trace, st.payloads, rep_scratch);
                const auto t1 = barrier.arrive_and_wait();
                if (t == 0) enc_batch_us[b] = elapsed_us(t0, t1);
            }

            // Timed decode batches (P1-1: create & poison before barrier; release & verify strictly after barrier)
            for (int b = 0; b < num_batches; ++b) {
                if (copy_recovered) st.stage.poison();
                const auto& tr = st.stream.trace;
                TimedCallbackCtx tctx;
                tctx.trace = &tr;
                tctx.stage = &st.stage;
                tctx.pkt_bytes = S;
                tctx.copy_recovered = copy_recovered;
                tctx.measure_burst = false;

                swif_decoder_t* dec = swif_decoder_create(
                    SWIF_CODEPOINT_RLC_GF_256_FULL_DENSITY_CODEC, 0, S, W, 2u * W);
                if (!dec) std::abort();
                if (swif_decoder_set_callback_functions(dec, nullptr, nullptr, &on_decoded_timed, &tctx) != SWIF_STATUS_OK) {
                    std::abort();
                }

                const auto t0 = barrier.arrive_and_wait();
                for (const auto& ev : tr.events) {
                    if (!ev.is_repair) {
                        if (!ev.dropped) {
                            if (swif_decoder_decode_with_new_source_symbol(
                                    dec, const_cast<uint8_t*>(st.payloads.ptr(ev.seq)), ev.seq) != SWIF_STATUS_OK) {
                                std::abort();
                            }
                        }
                    } else if (!ev.dropped) {
                        const auto& pr = st.stream.repairs[ev.seq];
                        feed_swif_repair_to_decoder(
                            dec, pr, const_cast<uint8_t*>(st.stream.repair_arena.data() + pr.offset));
                    }
                }
                if (tctx.recovered_total != tr.dropped_source_pkts) std::abort();
                const auto t1 = barrier.arrive_and_wait();
                swif_decoder_release(dec);
                if (copy_recovered) {
                    st.stage.verify_all(st.payloads, "swif_mt_dec_memcmp");
                }
                if (t == 0) dec_batch_us[b] = elapsed_us(t0, t1);
            }
        });
    }
    for (auto& w : workers) w.join();

#ifdef __linux__
    if (pinned_ok.load(std::memory_order_relaxed) != threads) {
        Mode2Row err = make_status_row(
            kCodecName, kVariantName, kIsaName, threads, W, S, repair_rate, "uniform", drop_pct,
            "error",
            "placement=" + placement + ";pin_failed=" +
                std::to_string(threads - pinned_ok.load(std::memory_order_relaxed)) + "/" +
                std::to_string(threads),
            copy_recovered);
        err.placement = placement;
        return err;
    }
#endif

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
    row.num_source_pkts = agg_src;
    row.num_repair_pkts = agg_rep;
    row.recovered_pkts = agg_rec;
    row.per_worker_source_pkts = states[0].stream.trace.num_source_pkts;
    row.per_worker_repair_pkts = static_cast<uint32_t>(agg_rep / static_cast<uint64_t>(threads));
    row.per_worker_recovered_pkts = states[0].stream.trace.dropped_source_pkts;
    row.placement = placement;
    row.output_copy_mode = copy_mode_str(copy_recovered);
    row.encode_mpps = (enc_st.p50_us > 0.0)
        ? (static_cast<double>(agg_src + agg_rep) / enc_st.p50_us) : 0.0;
    row.encode_gbps = payload_gbps(agg_src * S, enc_st.p50_us);
    row.decode_total_us = dec_st.p50_us;
    row.decode_gbps = payload_gbps(agg_src * S, dec_st.p50_us);
    row.samples = enc_st.samples;
    row.verified = 1;
    row.notes = "placement=" + placement + ";cpus=" + format_cpu_list(pinned_cpus);
    return row;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts = parse_cli(argc, argv);
    if (opts.prog_only || opts.has_prog_out || !opts.prog_out_path.empty() || opts.prog_append) {
        std::fprintf(stderr,
            "[FATAL] bench_swif does not implement --progressive-only/--progressive-out/--progressive-append\n");
        return 1;
    }
    // Capture process-initial topology ONCE BEFORE pinning the main thread (P0-1)!
    const CpuTopology& topo = initial_cpu_topology();
    const std::vector<int>& phys_cpus = topo.phys_cpus;
    pin_current_thread_to_cpu_checked(phys_cpus[0]);

    if (opts.verify_only) {
        std::fprintf(stderr, "[bench_swif] Running --verify-only memcmp gate...\n");
        benchmark_single_config(128,  1408,  0.10, Mode2LossKind::Uniform, 5,  false, true, opts.copy_recovered);
        benchmark_single_config(128,  1408,  0.25, Mode2LossKind::Uniform, 15, false, true, opts.copy_recovered);
        benchmark_single_config(128,  1408,  0.25, Mode2LossKind::Burst,   16, false, true, opts.copy_recovered);
        benchmark_single_config(128,  1408,  0.10, Mode2LossKind::Burst,   32, true,  true, opts.copy_recovered);
        benchmark_single_config(128,  1408,  0.25, Mode2LossKind::Burst,   32, true,  true, opts.copy_recovered);
        benchmark_single_config(128,  65536, 0.10, Mode2LossKind::Uniform, 5,  false, true, opts.copy_recovered);
        benchmark_single_config(128,  65536, 0.25, Mode2LossKind::Uniform, 15, false, true, opts.copy_recovered);
        benchmark_single_config(128,  65536, 0.25, Mode2LossKind::Burst,   16, false, true, opts.copy_recovered);
        benchmark_single_config(128,  65536, 0.25, Mode2LossKind::Burst,   32, true,  true, opts.copy_recovered);
        benchmark_single_config(1024, 1408,  0.10, Mode2LossKind::Uniform, 5,  false, true, opts.copy_recovered);
        benchmark_single_config(1024, 1408,  0.25, Mode2LossKind::Uniform, 15, false, true, opts.copy_recovered);
        benchmark_single_config(1024, 1408,  0.10, Mode2LossKind::Burst,   32, false, true, opts.copy_recovered);
        // Verify encode-only fallback path cleanly on W=4096, S=1408
        Mode2Row enc_only = benchmark_encode_only_when_decode_slow(
            4096, 1408, 0.10, "uniform", 5, "verify_encode_only_path");
        std::fprintf(stderr, "  [PASS] swif_W4096_S1408_enc_only (enc=%.4f GB/s rep_p50=%.1f us)\n",
                     enc_only.encode_gbps, enc_only.repair_emit_p50_us);
        bool verify_err = false;
        Mode2Row mt = benchmark_multi_stream(2, "compact", opts.copy_recovered);
        if (mt.status != "ok") verify_err = true;
        std::fprintf(stderr, "  [%s] swif_mt_t2_compact (enc=%.3f GB/s dec=%.3f GB/s rec=%llu)\n",
                     (mt.status == "ok") ? "PASS" : "FAIL",
                     mt.encode_gbps, mt.decode_gbps, static_cast<unsigned long long>(mt.recovered_pkts));
        if (opts.placement != "compact" && phys_cpus.size() >= 2u && topo.ccd_groups.size() > 1u) {
            Mode2Row mts = benchmark_multi_stream(2, "ccd_spread", opts.copy_recovered);
            if (mts.status != "ok") verify_err = true;
            std::fprintf(stderr, "  [%s] swif_mt_t2_spread (enc=%.3f GB/s dec=%.3f GB/s rec=%llu)\n",
                         (mts.status == "ok") ? "PASS" : "FAIL",
                         mts.encode_gbps, mts.decode_gbps, static_cast<unsigned long long>(mts.recovered_pkts));
        }
        if (verify_err) {
            std::fprintf(stderr, "[bench_swif] --verify-only FAILED\n");
            return 1;
        }
        std::fprintf(stderr, "[bench_swif] --verify-only PASSED (100%% memcmp verified)\n");
        return 0;
    }

    RowSink sink(opts.out_path, opts.append);
    bool had_error = false;
    auto emit_row = [&](const Mode2Row& row) {
        if (row.status == "error") had_error = true;
        sink.write(row);
    };

    for (uint32_t S : matrix_payload_sizes()) {
        for (uint32_t W : matrix_window_widths()) {
            for (double r : matrix_repair_rates()) {
                // 1. Uniform drops
                const uint32_t drop_pct = uniform_drop_pct_for_rate(r);
                sink.write(benchmark_single_config(W, S, r, Mode2LossKind::Uniform, drop_pct, false, false, opts.copy_recovered));

                // 2. Contiguous bursts
                const uint32_t steady_cap = steady_burst_capacity(W, r);
                for (uint32_t E : matrix_burst_lengths(W, r)) {
                    if (E >= W) {
                        sink.write(make_status_row(
                            kCodecName, kVariantName, kIsaName, 1, W, S, r, "burst", E,
                            "infeasible_window", "E>=W", opts.copy_recovered));
                    } else if (E <= steady_cap) {
                        sink.write(benchmark_single_config(W, S, r, Mode2LossKind::Burst, E, false, false, opts.copy_recovered));
                    } else {
                        sink.write(benchmark_single_config(W, S, r, Mode2LossKind::Burst, E, true, false, opts.copy_recovered));
                    }
                }
            }
        }
    }

    // Multi-stream scaling on representative config (W=128, S=1408, 10% repair, 5% uniform loss)
    for (int t : multi_stream_thread_counts(static_cast<int>(phys_cpus.size()))) {
        if (should_run_compact(opts.placement)) {
            emit_row(benchmark_multi_stream(t, "compact", opts.copy_recovered));
        }
        if (should_run_ccd_spread(opts.placement, t, phys_cpus)) {
            emit_row(benchmark_multi_stream(t, "ccd_spread", opts.copy_recovered));
        }
    }

    if (had_error) {
        std::fprintf(stderr, "[bench_swif] FAILED: one or more configurations emitted status=error\n");
        return 1;
    }
    return 0;
}
