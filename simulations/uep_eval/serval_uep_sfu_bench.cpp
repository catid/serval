// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Round-4.1 Pinned Persistent-Worker Multi-Stream SFU & End-to-End C99 ABI Benchmark (`R4-H06`, `E8`, `E12`, `E14`, `O10`)
// Links directly against compiled `libserval.so` (98/98 SERVAL_1.0 exports) and benchmarks all 10 arms
// (all 6 original arms preserved + 4 matched-cohort / matched-directive / full-slot controls):
//   1. V2_STREAM_R4                     : SERVAL_WIRE_V2_STREAM_R4 (1204 B slots, W=128, 857 B media credit)
//   2. V2_STREAM_R4_FullSlot1204        : SERVAL_WIRE_V2_STREAM_R4 (1204 B slots, W=128, full 1204 B slot credit)
//   3. V2_UEP_GF32_M4                   : SERVAL_WIRE_V2_STREAM_UEP (LAW 10 2-Tier EGS GF(2^32), H+Full, K=24,R=4,E=3)
//   4. V2_UEP_GF16_M3                   : SERVAL_WIRE_V2_STREAM_UEP (LAW 13 Cauchy GF(2^16), H+Full, K=24,R=4,E=3)
//   5. V2_UEP_GF8_M1_Schur              : SERVAL_WIRE_V2_STREAM_UEP (LAW 12 Row0-XOR NormCauchy, H+Full, ord%15=0, K=24,R=4,E=3)
//   6. V2_UEP_GF8_M1_Schur_FullScope    : SERVAL_WIRE_V2_STREAM_UEP (LAW 12 Row0-XOR NormCauchy, All-Full, ord%15=0, K=24,R=4,E=3)
//   7. V2_UEP_GF8_JeffReid_SR4          : SERVAL_WIRE_V2_STREAM_UEP (LAW 14 attempt=4 g_4=[01,38,CF,38,01], All-Full, K=24,R=4,E=3)
//   8. V2_UEP_GF8_JeffReid_SR4_HFirst   : SERVAL_WIRE_V2_STREAM_UEP (LAW 14 attempt=4 g_4=[01,38,CF,38,01], H+Full, K=24,R=4,E=3)
//   9. V2_UEP_GF8_JeffReid_SR6          : SERVAL_WIRE_V2_STREAM_UEP (LAW 14 attempt=6 g_6=[01,25,6C,8E,6C,25,01], All-Full, K=16,R=6,E=4)
//  10. V2_UEP_GF8_JeffReid_SR6_MatchedK24: SERVAL_WIRE_V2_STREAM_UEP (LAW 14 attempt=6 g_6=[01,25,6C,8E,6C,25,01], All-Full, K=24,R=4,E=3)
//      (Self-reciprocal constant-sharing attribution: Correspondence with Jeff Reid <jeffareid@jeffareid.net>)
//
// Methodology (`E8` / `E14` / `O10`):
//   - Race-free 1:1 core-pinned `PersistentPinnedPool`: main thread IS worker 0 (pinned to `cpus[0]`),
//     helpers `1..T-1` sleep on `std::condition_variable` (`0` core-sharing yield-poll, `0` stale-epoch race).
//   - In `--multi-isa-sr-ab` mode, all `(ISA, engine)` pairs are shuffled together inside EVERY paired round.
//   - 4 cyclic erasure patterns + odd-cohort out-of-order source arrival + `ord31 % 15 == 0` M1 cohort base.
//   - Warmed-up 1T latency pass with `10,000` samples on SIMD tiers (`2,000` on Scalar) for genuine `p99`/`p99.9`.
//   - Student-t `t_{0.975, n-1}` 95% CIs and unambiguous decimal `GBps` (`bytes / 1e9 s`) column names + `bin_sha256`.

#include "serval/serval_c.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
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

// Self-contained FIPS 180-4 SHA-256 for `/proc/self/exe` binary provenance (links only public libserval.so!)
std::string compute_self_binary_sha256() {
    std::ifstream f("/proc/self/exe", std::ios::binary);
    if (!f) return "unavailable";
    std::vector<uint8_t> msg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (msg.empty()) return "unavailable";

    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));

    for (size_t off = 0; off < msg.size(); off += 64u) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[off + i * 4]) << 24u) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(msg[off + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], fv = h[5], g = h[6], hv = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & fv) ^ ((~e) & g);
            const uint32_t temp1 = hv + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hv = g; g = fv; fv = e; e = d + temp1; d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += fv; h[6] += g; h[7] += hv;
    }
    char hex[65]{};
    for (int i = 0; i < 8; ++i) std::snprintf(hex + i * 8, 9, "%08x", h[i]);
    return std::string(hex);
}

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

// Race-free 1:1 core-pinned pool: main thread IS worker 0 (pinned to cpus_[0]),
// helpers 1..N-1 sleep on condition_variable when inactive (0 core sharing, 0 stale-epoch race!).
class PersistentPinnedPool {
public:
    explicit PersistentPinnedPool(const std::vector<int>& cpus)
        : num_workers_(static_cast<uint32_t>(std::max<size_t>(1u, cpus.size()))), cpus_(cpus) {
        pin_current_thread(cpus_[0]);
        if (num_workers_ > 1u) {
            workers_.reserve(num_workers_ - 1u);
            for (uint32_t t = 1u; t < num_workers_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~PersistentPinnedPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    double run_timed(uint32_t active_threads, const std::function<void(uint32_t)>& fn) {
        const uint32_t act = std::max(1u, std::min(active_threads, num_workers_));
        if (act == 1u) {
            const auto t0 = std::chrono::steady_clock::now();
            fn(0u);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double>(t1 - t0).count();
        }

        const uint32_t helpers = act - 1u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_active_threads_ = act;
            job_fn_ = &fn;
            ready_count_.store(0u, std::memory_order_relaxed);
            done_count_.store(0u, std::memory_order_relaxed);
            go_flag_.store(false, std::memory_order_relaxed);
            ++epoch_;
        }
        cv_.notify_all();

        while (ready_count_.load(std::memory_order_acquire) < helpers) {
#if defined(__x86_64__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }

        const auto t0 = std::chrono::steady_clock::now();
        go_flag_.store(true, std::memory_order_release);
        fn(0u);
        while (done_count_.load(std::memory_order_acquire) < helpers) {
#if defined(__x86_64__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }

private:
    void worker_loop(uint32_t tid) {
        pin_current_thread(cpus_[tid]);
        uint64_t seen_epoch = 0u;
        while (true) {
            uint32_t my_act = 0u;
            const std::function<void(uint32_t)>* my_fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) break;
                seen_epoch = epoch_;
                my_act = job_active_threads_;
                my_fn = job_fn_;
            }
            if (tid >= my_act) continue;

            ready_count_.fetch_add(1u, std::memory_order_acq_rel);
            while (!go_flag_.load(std::memory_order_acquire)) {
#if defined(__x86_64__)
                _mm_pause();
#endif
            }
            (*my_fn)(tid);
            done_count_.fetch_add(1u, std::memory_order_acq_rel);
        }
    }

    uint32_t num_workers_ = 1u;
    std::vector<int> cpus_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t epoch_ = 0u;
    bool stop_ = false;
    uint32_t job_active_threads_ = 1u;
    const std::function<void(uint32_t)>* job_fn_ = nullptr;
    std::atomic<uint32_t> ready_count_{0u};
    std::atomic<uint32_t> done_count_{0u};
    std::atomic<bool> go_flag_{false};
};

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

double quantile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    const size_t idx = std::min(s.size() - 1u, static_cast<size_t>(std::ceil(q * static_cast<double>(s.size()))) - 1u);
    return s[idx];
}

double student_t_975(size_t n) noexcept {
    if (n <= 1u) return 0.0;
    const size_t df = n - 1u;
    static constexpr double kT[31] = {
        0.0,    12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
        2.2010,  2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
        2.0796,  2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423
    };
    if (df <= 30u) return kT[df];
    return 1.95996 + 2.372 / static_cast<double>(df);
}

double ci95_halfwidth_student_t(const std::vector<double>& v) {
    if (v.size() < 2u) return 0.0;
    const double mean = mean_of(v);
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    const double sd = std::sqrt(sq / static_cast<double>(v.size() - 1u));
    return student_t_975(v.size()) * sd / std::sqrt(static_cast<double>(v.size()));
}

struct EngineSpec {
    const char* name;
    serval_wire_profile_t profile;
    uint32_t law;
    uint32_t attempt;
    uint32_t flags;
    bool fixed_1204;
    bool credit_full_slot;
    bool first_rep_h_scoped;
    uint32_t k_cohort;
    uint32_t r_repairs;
    uint32_t e_dropped;
};

static constexpr EngineSpec kEngines[] = {
    {"V2_STREAM_R4",                      SERVAL_WIRE_V2_STREAM_R4,  SERVAL_V2_LAW_DEFAULT,            0u, 0u,                             true,  false, false, 24u, 4u, 3u},
    {"V2_STREAM_R4_FullSlot1204",         SERVAL_WIRE_V2_STREAM_R4,  SERVAL_V2_LAW_DEFAULT,            0u, 0u,                             true,  true,  false, 24u, 4u, 3u},
    {"V2_UEP_GF32_M4",                    SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_2TIER_EGS,      0u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, false, true,  24u, 4u, 3u},
    {"V2_UEP_GF16_M3",                    SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF16_CAUCHY,    0u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, false, true,  24u, 4u, 3u},
    {"V2_UEP_GF8_M1_Schur",               SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,0u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, false, true,  24u, 4u, 3u},
    {"V2_UEP_GF8_M1_Schur_FullScope",     SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,0u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, false, false, 24u, 4u, 3u},
    {"V2_UEP_GF8_JeffReid_SR4",           SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_SR_COHORT,  4u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, false, false, 24u, 4u, 3u},
    {"V2_UEP_GF8_JeffReid_SR4_HFirst",    SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_SR_COHORT,  4u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, false, true,  24u, 4u, 3u},
    {"V2_UEP_GF8_JeffReid_SR6",           SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_SR_COHORT,  6u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, false, false, 16u, 6u, 4u},
    {"V2_UEP_GF8_JeffReid_SR6_MatchedK24",SERVAL_WIRE_V2_STREAM_UEP, SERVAL_V2_LAW_UEP_GF8_SR_COHORT,  6u, SERVAL_V2_FLAG_UEP_PREFIX_TIER, false, false, false, 24u, 4u, 3u},
};
static constexpr size_t kNumEngines = sizeof(kEngines) / sizeof(kEngines[0]);

// Realistic live-video 24-packet mini-GOP payload distribution (IDR/L0 full MTU + L1/L2 medium/tail slices)
static constexpr uint16_t kVideoPktLens[24] = {
    1200u, 1200u, 1200u, 1200u, 1200u, 640u,  // 6 H packets (L0 anchor + tail)
    1200u, 1180u, 920u,  410u,  1200u, 860u,  // 6 M/L packets
    310u,  1200u, 1080u, 520u,  240u,  1200u, // 6 M/L packets
    780u,  190u,  1200u, 940u,  360u,  140u,  // 6 M/L packets
};

// 4 distinct cyclic erasure patterns (all indices < 16 so valid for both K=16 and K=24;
// for HFirst laws where repair 0 is H-only and repairs 1..3 are Full, <= 3 L erasures & <= 4 total erasures -> 100% MDS solvable!)
static constexpr uint32_t kDropPatterns[4][4] = {
    {1u, 7u, 13u, 15u},  // Spread across H + M + L
    {2u, 6u, 7u,  8u},   // 1 H + 3-packet burst in M/L
    {0u, 3u, 9u,  14u},  // 2 H + 2 spread M/L
    {4u, 5u, 11u, 12u},  // 2 tail-H + 2 adjacent L
};

inline bool is_dropped_pos(uint32_t pat_idx, uint32_t e_dropped, uint32_t c) noexcept {
    const auto& pat = kDropPatterns[pat_idx & 3u];
    for (uint32_t i = 0u; i < e_dropped; ++i) {
        if (pat[i] == c) return true;
    }
    return false;
}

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
    uint32_t cohort_ctr = 0u;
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
        } else {
            // Matched W=128 decoder sizing for R4 (`u_cap=64, v_max=128, reorder=16`)
            do_opts.u_cap = 64u;
            do_opts.v_max = 128u;
            do_opts.reorder_capacity = 16u;
            do_opts.pending_capacity = 16u;
        }

        if (serval_stream_v2_encoder_workspace_bytes(&eo, &enc_ws_b) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_workspace_bytes(&do_opts, &dec_ws_b) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[FATAL] workspace_bytes failed for %s\n", spec.name);
            std::exit(1);
        }
        enc_ws = std::aligned_alloc(64u, ((enc_ws_b + 63u) / 64u) * 64u);
        dec_ws = std::aligned_alloc(64u, ((dec_ws_b + 63u) / 64u) * 64u);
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
        cohort_ctr = 0u;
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
    const uint32_t pat_idx = st.cohort_ctr & 3u;

    // [O10] Align M1 NormCauchy cohort ordinal base to multiples of 15 so its first repair uses Row0-XOR!
    const bool align_ord_15 = (spec.law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY);
    const uint32_t ord_base = st.next_ord;

    if (op_mode == 0 || op_mode == 2) {
        for (uint32_t c = 0u; c < K; ++c) {
            const uint8_t* ptr = spec.fixed_1204 ? ws.fixed_pkts[c].data() : ws.var_pkts[c].data();
            const size_t len = spec.fixed_1204 ? 1204u : ws.var_pkts[c].size();
            if (serval_stream_v2_encoder_add_source(st.enc, base_seq + c, ptr, len) != SERVAL_STATUS_OK) {
                std::exit(1);
            }
            if (op_mode == 0 || op_mode == 2) {
                ws.wire_bytes_acc += static_cast<uint64_t>(spec.fixed_1204 ? 1204u : kVideoPktLens[c]) +
                                     (spec.fixed_1204 ? 10u : 9u);
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            // For HFirst M1: r=0 is H-scoped (uses ord_base+1 Cauchy row), r=1 is first Full repair -> give it ord_base (Row0-XOR)!
            uint32_t ord31 = ord_base + r;
            if (align_ord_15 && spec.first_rep_h_scoped) {
                if (r == 0u) ord31 = ord_base + 1u;
                else if (r == 1u) ord31 = ord_base;
            }
            uint64_t emit_ord = ord31;
            if (!spec.fixed_1204) {
                const uint64_t dir = (spec.first_rep_h_scoped && r == 0u) ? 5ULL : 7ULL;
                const uint64_t sp = static_cast<uint64_t>(K) << 48u;
                emit_ord = (dir << 56u) | sp | ord31;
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

        // Build surviving source arrival order (with adjacent out-of-order swap on odd cohorts!)
        uint32_t surv[24];
        uint32_t n_surv = 0u;
        for (uint32_t c = 0u; c < K; ++c) {
            if (!is_dropped_pos(pat_idx, E, c)) {
                surv[n_surv++] = c;
            }
        }
        if ((st.cohort_ctr & 1u) != 0u && n_surv >= 4u) {
            std::swap(surv[1], surv[2]);
        }

        for (uint32_t si = 0u; si < n_surv; ++si) {
            const uint32_t c = surv[si];
            const uint8_t* ptr = spec.fixed_1204 ? ws.fixed_pkts[c].data() : ws.var_pkts[c].data();
            const size_t len = spec.fixed_1204 ? 1204u : ws.var_pkts[c].size();
            serval_status_t dst = serval_stream_v2_decoder_add_source(st.dec, base_seq + c, ptr, len);
            if (dst == SERVAL_STATUS_NEED_DRAIN) {
                drain_all();
                dst = serval_stream_v2_decoder_add_source(st.dec, base_seq + c, ptr, len);
            }
            if (dst != SERVAL_STATUS_OK && dst != SERVAL_STATUS_DUPLICATE_PACKET) std::exit(1);
            if (op_mode == 1) {
                ws.wire_bytes_acc += static_cast<uint64_t>(spec.fixed_1204 ? 1204u : kVideoPktLens[c]) +
                                     (spec.fixed_1204 ? 10u : 9u);
            }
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
            if (op_mode == 1) {
                ws.wire_bytes_acc += (*rep_lens_ptr)[r] + (spec.fixed_1204 ? 16u : 8u);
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
    st.next_ord += align_ord_15 ? 15u : R;
    st.cohort_ctr += 1u;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_csv = "r4_stage1_sfu_multistream.csv";
    int base_cpu = 48;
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

    const std::string bin_sha = compute_self_binary_sha256();
    const auto cpus = discover_allowed_cpus(base_cpu, 16u);
    const uint32_t max_t = static_cast<uint32_t>(std::min<size_t>(16u, cpus.size()));
    PersistentPinnedPool pool(std::vector<int>(cpus.begin(), cpus.begin() + max_t));

    std::printf("[SFU Bench] Pinned %u 1:1 workers starting at CPU %d (host_ISA=%s, multi_isa=%d, rounds=%u, sha=%s, bin=%s)\n",
                max_t, cpus[0], serval_active_isa_name(), multi_isa_mode ? 1 : 0, paired_rounds,
                SERVAL_GIT_SHA, bin_sha.substr(0, 16).c_str());

    struct IsaEntry {
        uint32_t code;
        const char* name;
    };
    std::vector<IsaEntry> isa_list;
    if (multi_isa_mode) {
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
    const size_t n_isas = isa_list.size();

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
    // Unambiguous decimal GB/s (`bytes / 1e9 s`) column names (`E8`) + provenance (`E12`)
    out << "engine,operation,cache_regime,threads,streams_per_thread,total_concurrent_streams,"
           "enc_ws_bytes,dec_ws_bytes,offered_media_GBps,mean_offered_GBps,ci95_offered_GBps,"
           "recovered_media_GBps,wire_GBps,p50_us,p95_us,p99_us,p999_us,verified_pkts,isa,git_sha,bin_sha256\n";

    std::vector<std::unique_ptr<WorkerScratch>> scratches(max_t);
    (void)pool.run_timed(max_t, [&](uint32_t tid) {
        scratches[tid] = std::make_unique<WorkerScratch>();
        scratches[tid]->init_payloads(tid);
    });

    double cohort_media_b[kNumEngines]{};
    double cohort_erased_b[kNumEngines]{};
    for (size_t ei = 0u; ei < kNumEngines; ++ei) {
        const auto& sp = kEngines[ei];
        for (uint32_t c = 0u; c < sp.k_cohort; ++c) {
            cohort_media_b[ei] += sp.credit_full_slot ? 1204.0 : static_cast<double>(kVideoPktLens[c]);
        }
        double er_sum = 0.0;
        for (uint32_t p = 0u; p < 4u; ++p) {
            for (uint32_t c = 0u; c < sp.k_cohort; ++c) {
                if (is_dropped_pos(p, sp.e_dropped, c)) {
                    er_sum += sp.credit_full_slot ? 1204.0 : static_cast<double>(kVideoPktLens[c]);
                }
            }
        }
        cohort_erased_b[ei] = 0.25 * er_sum;
    }

    for (size_t cr_i = 0u; cr_i < 3u; ++cr_i) {
        if (multi_isa_mode && cr_i == 1u) continue;
        const auto& cr = cache_regimes[cr_i];

        std::vector<std::array<std::array<double, 3>, kNumEngines>> lat_p50(n_isas);
        std::vector<std::array<std::array<double, 3>, kNumEngines>> lat_p95(n_isas);
        std::vector<std::array<std::array<double, 3>, kNumEngines>> lat_p99(n_isas);
        std::vector<std::array<std::array<double, 3>, kNumEngines>> lat_p999(n_isas);
        std::vector<std::array<size_t, kNumEngines>> enc_ws_b(n_isas);
        std::vector<std::array<size_t, kNumEngines>> dec_ws_b(n_isas);

        // 1. Warmed-up 1T Unperturbed Latency Pass (`10,000` samples on SIMD tiers, `2,000` on Scalar!)
        for (size_t ii = 0u; ii < n_isas; ++ii) {
            const auto& isa_ent = isa_list[ii];
            const uint32_t lat_iters = (isa_ent.code == SERVAL_ISA_SCALAR) ? 2000u : 10000u;
            const uint32_t warm_iters = 64u;

            for (size_t ei = 0u; ei < kNumEngines; ++ei) {
                const auto& sp = kEngines[ei];
                std::vector<std::unique_ptr<StreamInstance>> lat_streams;
                lat_streams.reserve(cr.streams_per_thread);
                for (uint32_t s = 0u; s < cr.streams_per_thread; ++s) {
                    auto inst = std::make_unique<StreamInstance>();
                    inst->init(sp, 0x770000ULL + ii * 10000u + ei * 100u + s, isa_ent.code);
                    lat_streams.push_back(std::move(inst));
                }
                enc_ws_b[ii][ei] = lat_streams[0]->enc_ws_b;
                dec_ws_b[ii][ei] = lat_streams[0]->dec_ws_b;

                for (int op = 0; op < 3; ++op) {
                    std::vector<double> lats(lat_iters, 0.0);
                    (void)pool.run_timed(1u, [&](uint32_t tid) {
                        auto& ws = *scratches[tid];
                        const uint32_t total_needed = warm_iters + lat_iters;
                        const uint32_t per_s = (total_needed + cr.streams_per_thread - 1u) / cr.streams_per_thread;
                        for (auto& st : lat_streams) {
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
                        // Warm-up before latency sampling (`E8`)
                        for (uint32_t w_it = 0u; w_it < warm_iters; ++w_it) {
                            auto& st = *lat_streams[w_it % cr.streams_per_thread];
                            const uint32_t pidx = w_it / cr.streams_per_thread;
                            run_one_cohort(sp, st, ws, op, pidx);
                        }
                        for (uint32_t it = 0u; it < lat_iters; ++it) {
                            const uint32_t seq_it = warm_iters + it;
                            auto& st = *lat_streams[seq_it % cr.streams_per_thread];
                            const uint32_t pidx = seq_it / cr.streams_per_thread;
                            const auto s0 = std::chrono::steady_clock::now();
                            run_one_cohort(sp, st, ws, op, pidx);
                            const auto s1 = std::chrono::steady_clock::now();
                            lats[it] = std::chrono::duration<double, std::micro>(s1 - s0).count();
                        }
                    });
                    std::sort(lats.begin(), lats.end());
                    lat_p50[ii][ei][op] = quantile_sorted(lats, 0.50);
                    lat_p95[ii][ei][op] = quantile_sorted(lats, 0.95);
                    lat_p99[ii][ei][op] = quantile_sorted(lats, 0.99);
                    lat_p999[ii][ei][op] = quantile_sorted(lats, 0.999);
                }
            }
        }

        // 2. Multi-Thread & Multi-ISA Interleaved Paired Sweep (`ISA` shuffled INSIDE every round! `E14` / `E8`)
        for (uint32_t tc : thread_counts) {
            if (tc > max_t) continue;
            if (multi_isa_mode && tc != 1u && tc != 8u) continue;
            if (!multi_isa_mode && cr_i == 1u && tc != 1u && tc != 16u) continue;

            for (int op = 0; op < 3; ++op) {
                if (!multi_isa_mode && op == 1 && tc != 1u && tc != 16u) continue;

                const size_t n_cells = n_isas * kNumEngines;
                std::vector<std::vector<double>> offered_samples(n_cells);
                std::vector<std::vector<double>> wire_samples(n_cells);
                std::vector<uint64_t> total_verified(n_cells, 0u);

                // Pre-create per-worker stream pools per (isa, engine) cell outside timed rounds
                std::vector<std::vector<std::vector<std::unique_ptr<StreamInstance>>>> worker_cell_streams(tc);
                for (auto& wc : worker_cell_streams) wc.resize(n_cells);

                (void)pool.run_timed(tc, [&](uint32_t tid) {
                    auto& ws = *scratches[tid];
                    for (size_t cell = 0u; cell < n_cells; ++cell) {
                        const size_t ii = cell / kNumEngines;
                        const size_t ei = cell % kNumEngines;
                        const uint32_t eff_cohorts =
                            (isa_list[ii].code == SERVAL_ISA_SCALAR) ? 24u : cr.cohorts_per_round;
                        const uint32_t per_stream_cohorts =
                            (eff_cohorts + cr.streams_per_thread - 1u) / cr.streams_per_thread;

                        worker_cell_streams[tid][cell].reserve(cr.streams_per_thread);
                        for (uint32_t s = 0u; s < cr.streams_per_thread; ++s) {
                            auto inst = std::make_unique<StreamInstance>();
                            inst->init(kEngines[ei], 0x990000ULL + tid * 100000u + cell * 100u + s, isa_list[ii].code);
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
                            worker_cell_streams[tid][cell].push_back(std::move(inst));
                        }
                    }
                });

                // Warmup all (isa, engine) cells
                for (size_t cell = 0u; cell < n_cells; ++cell) {
                    const size_t ei = cell % kNumEngines;
                    (void)pool.run_timed(tc, [&](uint32_t tid) {
                        auto& ws = *scratches[tid];
                        for (uint32_t it = 0u; it < 16u; ++it) {
                            run_one_cohort(kEngines[ei], *worker_cell_streams[tid][cell][it % cr.streams_per_thread], ws, 2);
                        }
                    });
                }

                SplitMix64 prng(0xBEEF0000ULL + cr_i * 97u + tc * 13u + static_cast<uint32_t>(op));
                std::vector<size_t> order(n_cells);
                for (uint32_t rd = 0u; rd < paired_rounds; ++rd) {
                    for (size_t i = 0u; i < n_cells; ++i) order[i] = i;
                    for (size_t i = n_cells - 1u; i > 0u; --i) {
                        const size_t j = static_cast<size_t>(prng.next() % (i + 1u));
                        std::swap(order[i], order[j]);
                    }

                    for (size_t oi = 0u; oi < n_cells; ++oi) {
                        const size_t cell = order[oi];
                        const size_t ii = cell / kNumEngines;
                        const size_t ei = cell % kNumEngines;
                        const auto& sp = kEngines[ei];
                        const uint32_t cohorts_to_run =
                            (isa_list[ii].code == SERVAL_ISA_SCALAR) ? 24u : cr.cohorts_per_round;

                        (void)pool.run_timed(tc, [&](uint32_t tid) {
                            auto& ws = *scratches[tid];
                            ws.wire_bytes_acc = 0u;
                            ws.verified_pkts = 0u;
                            for (auto& st : worker_cell_streams[tid][cell]) st->reset();
                        });

                        const double sec = pool.run_timed(tc, [&](uint32_t tid) {
                            auto& ws = *scratches[tid];
                            for (uint32_t it = 0u; it < cohorts_to_run; ++it) {
                                auto& st = *worker_cell_streams[tid][cell][it % cr.streams_per_thread];
                                const uint32_t pidx = it / cr.streams_per_thread;
                                run_one_cohort(sp, st, ws, op, pidx);
                            }
                        });

                        uint64_t round_wire_b = 0u;
                        for (uint32_t tid = 0u; tid < tc; ++tid) {
                            round_wire_b += scratches[tid]->wire_bytes_acc;
                            total_verified[cell] += scratches[tid]->verified_pkts;
                        }
                        const double tot_offered = static_cast<double>(tc) * cohorts_to_run * cohort_media_b[ei];
                        offered_samples[cell].push_back(tot_offered / (sec * 1e9));
                        wire_samples[cell].push_back(static_cast<double>(round_wire_b) / (sec * 1e9));
                    }
                }

                for (size_t ii = 0u; ii < n_isas; ++ii) {
                    for (size_t ei = 0u; ei < kNumEngines; ++ei) {
                        const size_t cell = ii * kNumEngines + ei;
                        const double med_off = median_of(offered_samples[cell]);
                        const double mn_off = mean_of(offered_samples[cell]);
                        const double ci_off = ci95_halfwidth_student_t(offered_samples[cell]);
                        const double rec_frac = (op == 0) ? 0.0 : (cohort_erased_b[ei] / cohort_media_b[ei]);
                        const double med_wire = median_of(wire_samples[cell]);

                        out << kEngines[ei].name << "," << op_names[op] << "," << cr.name << ","
                            << tc << "," << cr.streams_per_thread << "," << (tc * cr.streams_per_thread) << ","
                            << enc_ws_b[ii][ei] << "," << dec_ws_b[ii][ei] << ","
                            << med_off << "," << mn_off << "," << ci_off << ","
                            << (med_off * rec_frac) << "," << med_wire << ","
                            << lat_p50[ii][ei][op] << "," << lat_p95[ii][ei][op] << ","
                            << lat_p99[ii][ei][op] << "," << lat_p999[ii][ei][op] << ","
                            << total_verified[cell] << "," << isa_list[ii].name << ","
                            << SERVAL_GIT_SHA << "," << bin_sha << "\n";
                    }
                }
            }
        }
    }

    std::printf("[SFU Bench] Complete! Wrote %s\n", out_csv.c_str());
    return 0;
}
