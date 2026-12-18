// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Round-4 Pinned Persistent-Worker Multi-Stream SFU & End-to-End C99 ABI Benchmark (`R4-H06`)
// Links directly against compiled `libserval.so` (98/98 SERVAL_1.0 exports) and benchmarks:
//   1. V2_STREAM_R4            : SERVAL_WIRE_V2_STREAM_R4 (M2-DEC + R4 moments, 1204 B slots, W=128)
//   2. V2_UEP_GF32_M4          : SERVAL_WIRE_V2_STREAM_UEP (LAW 11 2-Tier EGS GF(2^32), var-len, W=128)
//   3. V2_UEP_GF16_M3          : SERVAL_WIRE_V2_STREAM_UEP (LAW 13 Cauchy GF(2^16), var-len, W=128)
//   4. V2_UEP_GF8_M1_Schur     : SERVAL_WIRE_V2_STREAM_UEP (LAW 12 Row0-XOR NormCauchy GF(2^8) + 2-Stage Schur, W=128)
//   5. V2_UEP_GF8_JeffReid_SR4 : SERVAL_WIRE_V2_STREAM_UEP (LAW 14 attempt=4 g_4=[01,38,CF,38,01], W=128)
//   6. V2_UEP_GF8_JeffReid_SR6 : SERVAL_WIRE_V2_STREAM_UEP (LAW 14 attempt=6 g_6=[01,25,6C,8E,6C,25,01], W=128)
//      (Self-reciprocal constant-sharing attribution: Correspondence with Jeff Reid <jeffareid@jeffareid.net>)
//
// Methodology:
//   - Persistent pthread-pinned worker threads across T in {1, 2, 4, 8, 16} physical cores
//   - Local NUMA first-touch workspace allocation on each pinned worker thread
//   - Zero heap allocations or thread creation inside timed barrier intervals
//   - 31 randomized interleaved paired blocks per (regime, threads) cell
//   - Full NEED_DRAIN + pop_recovered + memcmp == 0 payload verification on every decoded cohort
//   - Separate unperturbed 1T per-cohort latency pass reporting p50 / p95 / p99 / p99.9 (us)

#include "serval/serval_c.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#ifndef SERVAL_GIT_SHA
#define SERVAL_GIT_SHA "unknown"
#endif

namespace {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
};

std::vector<int> discover_allowed_cpus(int preferred_base, uint32_t max_needed) {
    std::vector<int> allowed;
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = preferred_base; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &mask)) allowed.push_back(c);
        }
        for (int c = 0; c < preferred_base && c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &mask)) allowed.push_back(c);
        }
    }
#endif
    if (allowed.empty()) {
        for (uint32_t i = 0; i < max_needed; ++i) allowed.push_back(preferred_base + static_cast<int>(i));
    }
    return allowed;
}

void pin_current_thread(int cpu_id) noexcept {
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
    (void)cpu_id;
#endif
}

class PersistentPinnedPool {
public:
    explicit PersistentPinnedPool(const std::vector<int>& cpus)
        : num_workers_(static_cast<uint32_t>(cpus.size())), cpus_(cpus) {
        workers_.reserve(num_workers_);
        for (uint32_t t = 0; t < num_workers_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~PersistentPinnedPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    double run_timed(uint32_t active_threads, const std::function<void(uint32_t)>& fn) {
        active_threads_ = std::min(active_threads, num_workers_);
        task_fn_ = &fn;
        ready_count_.store(0u, std::memory_order_relaxed);
        done_count_.store(0u, std::memory_order_relaxed);
        go_flag_.store(false, std::memory_order_relaxed);

        epoch_.fetch_add(1u, std::memory_order_acq_rel);
        while (ready_count_.load(std::memory_order_acquire) < active_threads_) {
            std::this_thread::yield();
        }

        const auto t0 = std::chrono::steady_clock::now();
        go_flag_.store(true, std::memory_order_release);
        while (done_count_.load(std::memory_order_acquire) < active_threads_) {
            std::this_thread::yield();
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }

private:
    void worker_loop(uint32_t tid) {
        pin_current_thread(cpus_[tid]);
        uint64_t seen_epoch = 0u;
        while (true) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            while (cur == seen_epoch) {
                std::this_thread::yield();
                cur = epoch_.load(std::memory_order_acquire);
            }
            seen_epoch = cur;
            if (stop_.load(std::memory_order_acquire)) break;
            if (tid >= active_threads_) continue;

            ready_count_.fetch_add(1u, std::memory_order_acq_rel);
            while (!go_flag_.load(std::memory_order_acquire)) {
#if defined(__x86_64__)
                _mm_pause();
#endif
            }
            (*task_fn_)(tid);
            done_count_.fetch_add(1u, std::memory_order_acq_rel);
        }
    }

    uint32_t num_workers_ = 1u;
    std::vector<int> cpus_;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> epoch_{0u};
    std::atomic<uint32_t> ready_count_{0u};
    std::atomic<uint32_t> done_count_{0u};
    std::atomic<bool> go_flag_{false};
    std::atomic<bool> stop_{false};
    uint32_t active_threads_ = 1u;
    const std::function<void(uint32_t)>* task_fn_ = nullptr;
};

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

double quantile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    const size_t idx = std::min(s.size() - 1u, static_cast<size_t>(std::ceil(q * static_cast<double>(s.size()))) - 1u);
    return s[idx];
}

double ci95_halfwidth(const std::vector<double>& v) {
    if (v.size() < 2u) return 0.0;
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    const double sd = std::sqrt(sq / static_cast<double>(v.size() - 1u));
    return 1.96 * sd / std::sqrt(static_cast<double>(v.size()));
}

struct EngineSpec {
    const char* name;
    serval_wire_profile_t profile;
    uint32_t law;
    uint32_t attempt;
    uint32_t flags;
    bool fixed_1204;
    uint32_t k_cohort;
    uint32_t r_repairs;
    uint32_t e_dropped;
};

static constexpr EngineSpec kEngines[] = {
    {"V2_STREAM_R4", SERVAL_WIRE_V2_STREAM_R4, SERVAL_V2_LAW_DEFAULT, 0u, 0u, true, 24u, 4u, 3u},
    {"V2_UEP_GF32_M4", SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_2TIER_EGS, 0u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, 24u, 4u, 3u},
    {"V2_UEP_GF16_M3", SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF16_CAUCHY, 0u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, 24u, 4u, 3u},
    {"V2_UEP_GF8_M1_Schur", SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY, 0u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, 24u, 4u, 3u},
    {"V2_UEP_GF8_JeffReid_SR4", SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 4u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, 24u, 4u, 3u},
    {"V2_UEP_GF8_JeffReid_SR6", SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 6u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, 16u, 6u, 4u},
};
static constexpr size_t kNumEngines = sizeof(kEngines) / sizeof(kEngines[0]);

// Realistic live-video 24-packet mini-GOP payload distribution (IDR/L0 full MTU + L1/L2 medium/tail slices!)
static constexpr uint16_t kVideoPktLens[24] = {
    1200u, 1200u, 1200u, 1200u, 1200u, 640u,  // 6 H packets (L0 anchor + tail)
    1200u, 1180u, 920u,  410u,  1200u, 860u,  // 6 M/L packets
    310u,  1200u, 1080u, 520u,  240u,  1200u, // 6 M/L packets
    780u,  190u,  1200u, 940u,  360u,  140u,  // 6 M/L packets
};

struct PreEncodedCohort {
    std::array<std::array<uint8_t, 1408>, 6> rep_wires{};
    std::array<size_t, 6> rep_lens{};
    std::array<uint32_t, 6> rep_ords{};
};

struct StreamInstance {
    void* enc_ws = nullptr;
    void* dec_ws = nullptr;
    size_t enc_ws_b = 0u;
    size_t dec_ws_b = 0u;
    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    uint64_t next_seq = 0u;
    uint32_t next_ord = 0u;
    uint64_t epoch = 0u;
    std::vector<PreEncodedCohort> pre_cohorts;

    void init(const EngineSpec& spec, uint64_t ep, uint32_t forced_isa = SERVAL_V2_ISA_AUTO) {
        epoch = ep;
        serval_v2_options_t eo{}, do_opts{};
        if (serval_stream_v2_config_default(&eo, spec.profile) != SERVAL_STATUS_OK ||
            serval_stream_v2_config_default(&do_opts, spec.profile) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[FATAL] config_default failed for %s\n", spec.name);
            std::exit(1);
        }
        const uint32_t max_pkt_b = spec.fixed_1204 ? 1204u : 1201u;
        eo.role = SERVAL_V2_ROLE_ENCODER;
        eo.w = 128u;
        eo.packet_bytes = max_pkt_b;
        eo.isa = forced_isa;
        eo.coding_law = spec.law;
        eo.attempt = spec.attempt;
        eo.flags = spec.flags;
        eo.session_epoch = ep;

        do_opts = eo;
        do_opts.role = SERVAL_V2_ROLE_DECODER;
        if (spec.profile == SERVAL_WIRE_V2_STREAM_UEP) {
            do_opts.u_cap = 32u;
            do_opts.v_max = 128u;
            do_opts.reorder_capacity = 16u;
        }

        if (serval_stream_v2_encoder_workspace_bytes(&eo, &enc_ws_b) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_workspace_bytes(&do_opts, &dec_ws_b) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[FATAL] workspace_bytes failed for %s\n", spec.name);
            std::exit(1);
        }
        enc_ws = std::aligned_alloc(64u, ((enc_ws_b + 63u) / 64u) * 64u);
        dec_ws = std::aligned_alloc(64u, ((dec_ws_b + 63u) / 64u) * 64u);
        // First-touch pages on this pinned worker thread!
        std::memset(enc_ws, 0, enc_ws_b);
        std::memset(dec_ws, 0, dec_ws_b);

        if (serval_stream_v2_encoder_create(&eo, enc_ws, enc_ws_b, &enc) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_create(&do_opts, dec_ws, dec_ws_b, &dec) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[FATAL] create failed for %s\n", spec.name);
            std::exit(1);
        }
    }

    void reset() noexcept {
        (void)serval_stream_v2_encoder_reset(enc, epoch);
        (void)serval_stream_v2_decoder_reset(dec, epoch);
        next_seq = 0u;
        next_ord = 0u;
    }

    ~StreamInstance() {
        if (enc) serval_stream_v2_encoder_destroy(enc);
        if (dec) serval_stream_v2_decoder_destroy(dec);
        std::free(enc_ws);
        std::free(dec_ws);
    }
};

struct WorkerScratch {
    std::array<std::array<uint8_t, 1204>, 24> fixed_pkts{};
    std::array<std::vector<uint8_t>, 24> var_pkts{};
    std::array<std::array<uint8_t, 1408>, 6> rep_wires{};
    std::array<size_t, 6> rep_lens{};
    std::array<uint32_t, 6> rep_ords{};
    std::array<uint8_t, 1280> pop_buf{};
    std::vector<std::unique_ptr<StreamInstance>> streams;
    uint64_t wire_bytes_acc = 0u;
    uint64_t verified_pkts = 0u;

    void init_payloads(uint32_t tid) {
        SplitMix64 rng(0x5F0000ULL + tid * 997ULL);
        for (uint32_t c = 0u; c < 24u; ++c) {
            const uint16_t len = kVideoPktLens[c];
            fixed_pkts[c].fill(0u);
            fixed_pkts[c][0] = static_cast<uint8_t>(len & 0xFFu);
            fixed_pkts[c][1] = static_cast<uint8_t>((len >> 8u) & 0xFFu);
            const uint8_t tier = (c < 6u) ? 0u : ((c < 12u) ? 1u : 2u);
            var_pkts[c].resize(1u + len);
            var_pkts[c][0] = tier;
            for (uint16_t b = 0u; b < len; ++b) {
                const uint8_t v = static_cast<uint8_t>(rng.next() & 0xFFu);
                fixed_pkts[c][2u + b] = v;
                var_pkts[c][1u + b] = v;
            }
        }
    }
};

// Execute ONE cohort step on `st` (op: 0=Encode-only, 1=Decode-only from pre_cohorts[pre_idx], 2=SFU Relay)
void run_one_cohort(
    const EngineSpec& spec,
    StreamInstance& st,
    WorkerScratch& ws,
    int op_mode,
    uint32_t pre_idx = 0u) {
    const uint32_t K = spec.k_cohort;
    const uint32_t R = spec.r_repairs;
    const uint32_t E = spec.e_dropped;
    const uint64_t base_seq = st.next_seq;

    if (op_mode == 0 || op_mode == 2) {
        for (uint32_t c = 0u; c < K; ++c) {
            const uint8_t* ptr = spec.fixed_1204 ? ws.fixed_pkts[c].data() : ws.var_pkts[c].data();
            const size_t len = spec.fixed_1204 ? 1204u : ws.var_pkts[c].size();
            if (serval_stream_v2_encoder_add_source(st.enc, base_seq + c, ptr, len) != SERVAL_STATUS_OK) {
                std::exit(1);
            }
            ws.wire_bytes_acc += static_cast<uint64_t>(kVideoPktLens[c]) + (spec.fixed_1204 ? 10u : 9u);
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const uint32_t ord31 = st.next_ord + r;
            uint64_t emit_ord = ord31;
            if (!spec.fixed_1204) {
                if (spec.law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT) {
                    emit_ord = (7ULL << 56u) | (static_cast<uint64_t>(K) << 48u) | ord31;
                } else {
                    const uint64_t dir = (r == 0u) ? 5ULL : 7ULL;
                    const uint64_t sp = static_cast<uint64_t>(K) << 48u;
                    emit_ord = (dir << 56u) | sp | ord31;
                }
            }
            size_t rw = 0u;
            if (serval_stream_v2_encoder_emit_repair(
                    st.enc, emit_ord, ws.rep_wires[r].data(), ws.rep_wires[r].size(), &rw) != SERVAL_STATUS_OK) {
                std::exit(1);
            }
            ws.rep_lens[r] = rw;
            ws.rep_ords[r] = ord31;
            ws.wire_bytes_acc += rw + (spec.fixed_1204 ? 16u : 8u);
        }
    }

    if (op_mode == 1 || op_mode == 2) {
        const auto* rep_wires_ptr = (op_mode == 1) ? &st.pre_cohorts[pre_idx].rep_wires : &ws.rep_wires;
        const auto* rep_lens_ptr = (op_mode == 1) ? &st.pre_cohorts[pre_idx].rep_lens : &ws.rep_lens;
        const auto* rep_ords_ptr = (op_mode == 1) ? &st.pre_cohorts[pre_idx].rep_ords : &ws.rep_ords;

        uint32_t popped_in_cohort = 0u;
        auto drain_all = [&]() {
            uint64_t pseq = 0u;
            size_t pbytes = 0u;
            while (serval_stream_v2_decoder_pop_recovered(
                       st.dec, &pseq, ws.pop_buf.data(), ws.pop_buf.size(), &pbytes) == SERVAL_STATUS_OK) {
                if (pseq >= base_seq && pseq < base_seq + K) {
                    const uint32_t c = static_cast<uint32_t>(pseq - base_seq);
                    const uint8_t* exp_ptr = spec.fixed_1204 ? ws.fixed_pkts[c].data() : ws.var_pkts[c].data();
                    const size_t exp_len = spec.fixed_1204 ? 1204u : ws.var_pkts[c].size();
                    if (pbytes != exp_len || std::memcmp(ws.pop_buf.data(), exp_ptr, exp_len) != 0) {
                        std::fprintf(stderr, "[FATAL] SFU bench memcmp mismatch on %s seq=%llu!\n",
                                     spec.name, static_cast<unsigned long long>(pseq));
                        std::exit(1);
                    }
                    ws.verified_pkts += 1u;
                    popped_in_cohort += 1u;
                }
            }
        };

        uint32_t dropped = 0u;
        for (uint32_t c = 0u; c < K; ++c) {
            const bool should_drop = (dropped < E) && (c == 1u || c == 7u || c == 13u || c == 15u);
            if (should_drop) {
                ++dropped;
                continue;
            }
            const uint8_t* ptr = spec.fixed_1204 ? ws.fixed_pkts[c].data() : ws.var_pkts[c].data();
            const size_t len = spec.fixed_1204 ? 1204u : ws.var_pkts[c].size();
            serval_status_t dst = serval_stream_v2_decoder_add_source(st.dec, base_seq + c, ptr, len);
            if (dst == SERVAL_STATUS_NEED_DRAIN) {
                drain_all();
                dst = serval_stream_v2_decoder_add_source(st.dec, base_seq + c, ptr, len);
            }
            if (dst != SERVAL_STATUS_OK && dst != SERVAL_STATUS_DUPLICATE_PACKET) std::exit(1);
            drain_all();
        }
        const uint64_t newest_seq = base_seq + K - 1u;
        for (uint32_t r = 0u; r < R; ++r) {
            serval_status_t rst = serval_stream_v2_decoder_add_repair(
                st.dec, (*rep_ords_ptr)[r], newest_seq, (*rep_wires_ptr)[r].data(), (*rep_lens_ptr)[r]);
            if (rst == SERVAL_STATUS_NEED_DRAIN) {
                drain_all();
                rst = serval_stream_v2_decoder_add_repair(
                    st.dec, (*rep_ords_ptr)[r], newest_seq, (*rep_wires_ptr)[r].data(), (*rep_lens_ptr)[r]);
            }
            if (rst != SERVAL_STATUS_OK && rst != SERVAL_STATUS_DEPENDENT_REPAIR) {
                std::fprintf(stderr, "[FATAL] SFU add_repair failed (%d) on %s!\n", static_cast<int>(rst), spec.name);
                std::exit(1);
            }
            drain_all();
        }
        if (popped_in_cohort != E) {
            std::fprintf(stderr, "[FATAL] SFU expected %u recovered pkts on %s, got %u!\n",
                         E, spec.name, popped_in_cohort);
            std::exit(1);
        }
    }

    st.next_seq += K;
    st.next_ord += R;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_csv = "r4_stage1_sfu_multistream.csv";
    int base_cpu = 32;
    uint32_t paired_rounds = 21u;
    bool multi_isa_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out-csv" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--multi-isa-sr-ab" && i + 1 < argc) {
            out_csv = argv[++i];
            multi_isa_mode = true;
        }
        else if (a == "--base-cpu" && i + 1 < argc) base_cpu = std::stoi(argv[++i]);
        else if (a == "--rounds" && i + 1 < argc) paired_rounds = static_cast<uint32_t>(std::stoul(argv[++i]));
    }

    const auto cpus = discover_allowed_cpus(base_cpu, 16u);
    const uint32_t max_t = static_cast<uint32_t>(std::min<size_t>(16u, cpus.size()));
    PersistentPinnedPool pool(std::vector<int>(cpus.begin(), cpus.begin() + max_t));

    std::printf("[SFU Bench] Pinned %u persistent workers starting at CPU %d (host_ISA=%s, multi_isa=%d, rounds=%u, sha=%s)\n",
                max_t, cpus[0], serval_active_isa_name(), multi_isa_mode ? 1 : 0, paired_rounds, SERVAL_GIT_SHA);

    struct IsaEntry {
        uint32_t code;
        const char* name;
    };
    std::vector<IsaEntry> isa_list;
    if (multi_isa_mode) {
        // Multi-ISA Jeff Reid Self-Reciprocal (`R4_SR`/`R6_SR`, Correspondence with Jeff Reid <jeffareid@jeffareid.net>)
        // vs Cauchy / Tower-Field A/B across all x86-64 dispatch tiers!
        isa_list = {
            {SERVAL_ISA_AVX512_GFNI, "Avx512Gfni"},
            {SERVAL_ISA_AVX512,      "Avx512"},
            {SERVAL_ISA_AVX2_GFNI,   "Avx2Gfni"},
            {SERVAL_ISA_AVX2,        "Avx2"},
            {SERVAL_ISA_SSSE3,       "Ssse3"},
            {SERVAL_ISA_SCALAR,      "Scalar"},
        };
    } else {
        isa_list = {{SERVAL_V2_ISA_AUTO, serval_active_isa_name()}};
    }

    struct CacheRegime {
        const char* name;
        uint32_t streams_per_thread;
        uint32_t cohorts_per_round;
    };
    const CacheRegime cache_regimes[] = {
        {"L1_L2_warm", 1u, 64u},
        {"LLC_warm_8x", 8u, 64u},
        {"Cold_SFU_32x", 32u, 64u},
    };
    const uint32_t thread_counts[] = {1u, 2u, 4u, 8u, 16u};
    const char* op_names[3] = {"Encode", "Decode", "SFU_Relay"};

    std::ofstream out(out_csv);
    out << "engine,operation,cache_regime,threads,streams_per_thread,total_concurrent_streams,"
           "enc_ws_bytes,dec_ws_bytes,offered_media_gbps,ci95_offered_gbps,recovered_media_gbps,wire_gbps,"
           "p50_us,p95_us,p99_us,p999_us,verified_pkts,isa,git_sha\n";

    std::vector<std::unique_ptr<WorkerScratch>> scratches(max_t);
    (void)pool.run_timed(max_t, [&](uint32_t tid) {
        scratches[tid] = std::make_unique<WorkerScratch>();
        scratches[tid]->init_payloads(tid);
    });

    for (const auto& isa_ent : isa_list) {
    // Measure 1T unperturbed latency (p50/p95/p99/p99.9 us/cohort) for each (engine, op, cache_regime)
    double lat_p50[kNumEngines][3][3]{};
    double lat_p95[kNumEngines][3][3]{};
    double lat_p99[kNumEngines][3][3]{};
    double lat_p999[kNumEngines][3][3]{};

    for (size_t cr_i = 0u; cr_i < 3u; ++cr_i) {
        if (multi_isa_mode && cr_i == 1u) continue;  // L1_L2_warm & Cold_SFU_32x quadrants across all 6 ISAs
        const auto& cr = cache_regimes[cr_i];

        // Pre-compute media bytes per cohort for each engine
        double cohort_media_b[kNumEngines]{};
        double cohort_erased_b[kNumEngines]{};
        size_t enc_ws_b[kNumEngines]{};
        size_t dec_ws_b[kNumEngines]{};

        for (size_t ei = 0u; ei < kNumEngines; ++ei) {
            const auto& sp = kEngines[ei];
            for (uint32_t c = 0u; c < sp.k_cohort; ++c) {
                cohort_media_b[ei] += kVideoPktLens[c];
                if (c == 1u || c == 7u || c == 13u || (sp.e_dropped == 4u && c == 15u)) {
                    cohort_erased_b[ei] += kVideoPktLens[c];
                }
            }
        }

        // 1. Latency Pass on 1T pinned core 0 (256 cohorts per engine/op)
        for (size_t ei = 0u; ei < kNumEngines; ++ei) {
            const auto& sp = kEngines[ei];
            (void)pool.run_timed(1u, [&](uint32_t tid) {
                auto& ws = *scratches[tid];
                ws.streams.clear();
                ws.streams.reserve(cr.streams_per_thread);
                for (uint32_t s = 0u; s < cr.streams_per_thread; ++s) {
                    auto inst = std::make_unique<StreamInstance>();
                    inst->init(sp, 0x770000ULL + ei * 1000u + s, isa_ent.code);
                    ws.streams.push_back(std::move(inst));
                }
                enc_ws_b[ei] = ws.streams[0]->enc_ws_b;
                dec_ws_b[ei] = ws.streams[0]->dec_ws_b;
            });

            const uint32_t lat_iters = (isa_ent.code == SERVAL_ISA_SCALAR) ? 64u : 256u;
            for (int op = 0; op < 3; ++op) {
                std::vector<double> lats(lat_iters, 0.0);
                (void)pool.run_timed(1u, [&](uint32_t tid) {
                    auto& ws = *scratches[tid];
                    const uint32_t per_s = (lat_iters + cr.streams_per_thread - 1u) / cr.streams_per_thread;
                    for (auto& st : ws.streams) {
                        st->reset();
                        if (op == 1) {
                            st->pre_cohorts.resize(per_s);
                            for (uint32_t c = 0u; c < per_s; ++c) {
                                run_one_cohort(sp, *st, ws, 0);
                                st->pre_cohorts[c].rep_wires = ws.rep_wires;
                                st->pre_cohorts[c].rep_lens = ws.rep_lens;
                                st->pre_cohorts[c].rep_ords = ws.rep_ords;
                            }
                            st->reset();
                        }
                    }
                    for (uint32_t it = 0u; it < lat_iters; ++it) {
                        auto& st = *ws.streams[it % cr.streams_per_thread];
                        const uint32_t pidx = it / cr.streams_per_thread;
                        const auto s0 = std::chrono::steady_clock::now();
                        run_one_cohort(sp, st, ws, op, pidx);
                        const auto s1 = std::chrono::steady_clock::now();
                        lats[it] = std::chrono::duration<double, std::micro>(s1 - s0).count();
                    }
                });
                std::sort(lats.begin(), lats.end());
                lat_p50[ei][op][cr_i] = quantile_sorted(lats, 0.50);
                lat_p95[ei][op][cr_i] = quantile_sorted(lats, 0.95);
                lat_p99[ei][op][cr_i] = quantile_sorted(lats, 0.99);
                lat_p999[ei][op][cr_i] = quantile_sorted(lats, 0.999);
            }
        }

        // 2. Multi-Thread Scaling Sweep across T in {1, 2, 4, 8, 16} with Randomized Paired Interleaving!
        for (uint32_t tc : thread_counts) {
            if (tc > max_t) continue;
            if (multi_isa_mode && tc != 1u && tc != 8u) continue;
            // Focus full T-sweep on L1_L2_warm & Cold_SFU_32x, and {1T, 16T} on LLC_warm_8x to keep runtime tight & exact
            if (!multi_isa_mode && cr_i == 1u && tc != 1u && tc != 16u) continue;

            for (int op = 0; op < 3; ++op) {
                // Only run Encode + SFU_Relay across all T, and Decode-only at {1T, 8T/16T}
                if (!multi_isa_mode && op == 1 && tc != 1u && tc != 16u) continue;

                std::vector<double> offered_samples[kNumEngines];
                std::vector<double> wire_samples[kNumEngines];
                uint64_t total_verified[kNumEngines]{};

                // Pre-create per-worker stream pools per engine to avoid allocation during paired rounds!
                std::vector<std::vector<std::vector<std::unique_ptr<StreamInstance>>>> worker_eng_streams(tc);
                for (auto& we : worker_eng_streams) we.resize(kNumEngines);

                const uint32_t eff_cohorts =
                    (isa_ent.code == SERVAL_ISA_SCALAR) ? 24u : cr.cohorts_per_round;
                const uint32_t per_stream_cohorts =
                    (eff_cohorts + cr.streams_per_thread - 1u) / cr.streams_per_thread;

                (void)pool.run_timed(tc, [&](uint32_t tid) {
                    auto& ws = *scratches[tid];
                    for (size_t ei = 0u; ei < kNumEngines; ++ei) {
                        worker_eng_streams[tid][ei].reserve(cr.streams_per_thread);
                        for (uint32_t s = 0u; s < cr.streams_per_thread; ++s) {
                            auto inst = std::make_unique<StreamInstance>();
                            inst->init(kEngines[ei], 0x990000ULL + tid * 10000u + ei * 100u + s, isa_ent.code);
                            if (op == 1) {
                                inst->pre_cohorts.resize(per_stream_cohorts);
                                for (uint32_t c = 0u; c < per_stream_cohorts; ++c) {
                                    run_one_cohort(kEngines[ei], *inst, ws, 0);
                                    inst->pre_cohorts[c].rep_wires = ws.rep_wires;
                                    inst->pre_cohorts[c].rep_lens = ws.rep_lens;
                                    inst->pre_cohorts[c].rep_ords = ws.rep_ords;
                                }
                                inst->reset();
                            }
                            worker_eng_streams[tid][ei].push_back(std::move(inst));
                        }
                    }
                });

                // Warmup all engines
                for (size_t ei = 0u; ei < kNumEngines; ++ei) {
                    (void)pool.run_timed(tc, [&](uint32_t tid) {
                        auto& ws = *scratches[tid];
                        for (uint32_t it = 0u; it < 16u; ++it) {
                            run_one_cohort(kEngines[ei], *worker_eng_streams[tid][ei][it % cr.streams_per_thread], ws, 2);
                        }
                    });
                }

                SplitMix64 prng(0xBEEF0000ULL + cr_i * 97u + tc * 13u + static_cast<uint32_t>(op));
                for (uint32_t rd = 0u; rd < paired_rounds; ++rd) {
                    size_t order[kNumEngines];
                    for (size_t i = 0u; i < kNumEngines; ++i) order[i] = i;
                    for (size_t i = kNumEngines - 1u; i > 0u; --i) {
                        const size_t j = static_cast<size_t>(prng.next() % (i + 1u));
                        std::swap(order[i], order[j]);
                    }

                    for (size_t oi = 0u; oi < kNumEngines; ++oi) {
                        const size_t ei = order[oi];
                        const auto& sp = kEngines[ei];

                        (void)pool.run_timed(tc, [&](uint32_t tid) {
                            auto& ws = *scratches[tid];
                            ws.wire_bytes_acc = 0u;
                            ws.verified_pkts = 0u;
                            for (auto& st : worker_eng_streams[tid][ei]) st->reset();
                        });

                        const uint32_t cohorts_to_run = eff_cohorts;
                        const double sec = pool.run_timed(tc, [&](uint32_t tid) {
                            auto& ws = *scratches[tid];
                            for (uint32_t it = 0u; it < cohorts_to_run; ++it) {
                                auto& st = *worker_eng_streams[tid][ei][it % cr.streams_per_thread];
                                const uint32_t pidx = it / cr.streams_per_thread;
                                run_one_cohort(sp, st, ws, op, pidx);
                            }
                        });

                        uint64_t round_wire_b = 0u;
                        for (uint32_t tid = 0u; tid < tc; ++tid) {
                            round_wire_b += scratches[tid]->wire_bytes_acc;
                            total_verified[ei] += scratches[tid]->verified_pkts;
                        }
                        const double tot_offered = static_cast<double>(tc) * cohorts_to_run * cohort_media_b[ei];
                        offered_samples[ei].push_back(tot_offered / (sec * 1e9));
                        wire_samples[ei].push_back(static_cast<double>(round_wire_b) / (sec * 1e9));
                    }
                }

                for (size_t ei = 0u; ei < kNumEngines; ++ei) {
                    const double med_off = median_of(offered_samples[ei]);
                    const double ci_off = ci95_halfwidth(offered_samples[ei]);
                    const double rec_frac = (op == 0) ? 0.0 : (cohort_erased_b[ei] / cohort_media_b[ei]);
                    const double med_wire = (op == 1) ? med_off : median_of(wire_samples[ei]);

                    out << kEngines[ei].name << "," << op_names[op] << "," << cr.name << ","
                        << tc << "," << cr.streams_per_thread << "," << (tc * cr.streams_per_thread) << ","
                        << enc_ws_b[ei] << "," << dec_ws_b[ei] << ","
                        << med_off << "," << ci_off << "," << (med_off * rec_frac) << "," << med_wire << ","
                        << lat_p50[ei][op][cr_i] << "," << lat_p95[ei][op][cr_i] << ","
                        << lat_p99[ei][op][cr_i] << "," << lat_p999[ei][op][cr_i] << ","
                        << total_verified[ei] << "," << isa_ent.name << "," << SERVAL_GIT_SHA << "\n";
                }
            }
        }
    }
    }

    std::printf("[SFU Bench] Complete! Wrote %s\n", out_csv.c_str());
    return 0;
}
