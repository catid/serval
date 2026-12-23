// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified Serval Multi-Stream Pinned SFU & Multi-ISA Interleaved Benchmark:
//   - Dedicated 1:1 pinned worker pool (`workers_[0..N-1]`; coordinator thread sleeps off-core on `done_cv_`).
//   - True Decode-to-Re-Encode SFU Media Relay (`op_mode == 2`): pre-encoded upstream WAN repairs (`ep`) are
//     decoded by `st.dec`, resequenced with surviving packets (`ws.rec_slots` -> `ws.relay_ptrs`), and fed
//     into an independent downstream re-encoder `st.egress_enc` (`ep ^ 0x5F005F005F005F00`) to emit fresh repairs.
//   - Genuine per-`tc` (`1..16T`) warmed-up cohort latency pass recording `>= 10,240` cohort latency samples
//     on EVERY single cell (including `Scalar` and all MT `tc > 1` rows; never copying 1T latencies to MT rows).
//   - Combined `/proc/self/exe` + `dladdr` `libserval.so` FIPS 180-4 SHA-256 provenance (`bin_sha256`).

#include "serval/serval.h"
#include "serval_uep_workspace.hpp"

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
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <dlfcn.h>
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

const char* isa_display_name(serval_isa_t isa) noexcept {
    switch (isa) {
        case SERVAL_SCALAR:      return "Scalar";
        case SERVAL_NEON:        return "Neon";
        case SERVAL_SSSE3:       return "Ssse3";
        case SERVAL_AVX128:      return "Avx128";
        case SERVAL_AVX2:        return "Avx2";
        case SERVAL_AVX2_GFNI:   return "Avx2Gfni";
        case SERVAL_AVX512:      return "Avx512";
        case SERVAL_AVX512_GFNI: return "Avx512Gfni";
        case SERVAL_WASM_SIMD128: return "WasmSimd128";
        default:                 return "Unknown";
    }
}

bool is_valid_git_sha_stamp(const char* s) noexcept {
    if (s == nullptr) return false;
    for (int i = 0; i < 12; ++i) {
        const char c = s[i];
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) return false;
    }
    return s[12] == '\0' || std::strcmp(s + 12, "-dirty") == 0;
}

std::string compute_self_binary_sha256() {
    if (!is_valid_git_sha_stamp(SERVAL_GIT_SHA)) {
        std::fprintf(stderr, "[FATAL] Invalid build-time SERVAL_GIT_SHA='%s' (must build from git checkout)\n",
                     SERVAL_GIT_SHA);
        std::abort();
    }
    std::ifstream f("/proc/self/exe", std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[FATAL] Failed to open /proc/self/exe for provenance hashing\n");
        std::abort();
    }
    std::vector<uint8_t> msg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (msg.empty()) {
        std::fprintf(stderr, "[FATAL] Empty /proc/self/exe during provenance hashing\n");
        std::abort();
    }
#if defined(__linux__)
    Dl_info dli{};
    if (dladdr(reinterpret_cast<const void*>(&serval_version), &dli) == 0 ||
        dli.dli_fname == nullptr) {
        std::fprintf(stderr, "[FATAL] dladdr(&serval_version) failed for shared provenance hashing\n");
        std::abort();
    }
    std::ifstream sf(dli.dli_fname, std::ios::binary);
    if (!sf) {
        std::fprintf(stderr, "[FATAL] Failed to open linked %s for provenance hashing\n", dli.dli_fname);
        std::abort();
    }
    const size_t before_lib = msg.size();
    static constexpr char kSep[] = "::libserval.so::";
    msg.resize(before_lib + (sizeof(kSep) - 1u));
    std::memcpy(msg.data() + before_lib, kSep, sizeof(kSep) - 1u);
    msg.insert(msg.end(), std::istreambuf_iterator<char>(sf), std::istreambuf_iterator<char>());
    if (msg.size() <= before_lib + sizeof(kSep) - 1u) {
        std::fprintf(stderr, "[FATAL] Linked %s read 0 bytes during provenance hashing\n", dli.dli_fname);
        std::abort();
    }
#endif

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
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ (rotr(e, 25u));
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
    (void)max_needed;
    std::vector<int> allowed;
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        std::fprintf(stderr, "[FATAL] sched_getaffinity(0) failed; refusing to run unpinned SFU benchmark\n");
        std::exit(1);
    }
    if (preferred_base < 0) preferred_base = 0;
    for (int c = preferred_base; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask)) allowed.push_back(c);
    }
    for (int c = 0; c < preferred_base && c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask)) allowed.push_back(c);
    }
    if (allowed.empty()) {
        std::fprintf(stderr, "[FATAL] sched_getaffinity(0) returned empty CPU mask; refusing to fabricate CPU IDs\n");
        std::exit(1);
    }
#else
    std::fprintf(stderr, "[FATAL] CPU affinity pinning is only supported on Linux for pinned SFU benchmarks\n");
    std::exit(1);
#endif
    return allowed;
}

void pin_current_thread(int cpu_id) noexcept {
#if defined(__linux__)
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) {
        std::fprintf(stderr, "[FATAL] pin_current_thread invalid cpu_id=%d\n", cpu_id);
        std::exit(1);
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
#if defined(__ANDROID__)
    // Bionic provides sched_setaffinity. PID zero selects the calling thread.
    const int rc = sched_setaffinity(0, sizeof(cpuset), &cpuset) == 0 ? 0 : errno;
#else
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
    if (rc != 0) {
        std::fprintf(stderr, "[FATAL] CPU affinity failed for cpu=%d with rc=%d\n", cpu_id, rc);
        std::exit(1);
    }
#else
    (void)cpu_id;
    std::fprintf(stderr, "[FATAL] pthread_setaffinity_np unavailable on this platform\n");
    std::exit(1);
#endif
}

class PersistentPinnedPool {
public:
    explicit PersistentPinnedPool(const std::vector<int>& cpus)
        : num_workers_(static_cast<uint32_t>(std::max<size_t>(1u, cpus.size()))), cpus_(cpus) {
        workers_.reserve(num_workers_);
        for (uint32_t t = 0u; t < num_workers_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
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

    template <typename Fn>
    double run_timed(uint32_t active_threads, Fn&& fn) {
        auto thunk = [](void* ctx, uint32_t tid) {
            (*static_cast<std::remove_reference_t<Fn>*>(ctx))(tid);
        };
        return run_timed_erased(active_threads, thunk, static_cast<void*>(&fn));
    }

private:
    using ThunkFn = void (*)(void*, uint32_t);

    double run_timed_erased(uint32_t active_threads, ThunkFn thunk, void* ctx) {
        const uint32_t act = std::max(1u, std::min(active_threads, num_workers_));
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_active_threads_ = act;
            job_thunk_ = thunk;
            job_ctx_ = ctx;
            ready_count_.store(0u, std::memory_order_relaxed);
            done_count_.store(0u, std::memory_order_relaxed);
            go_flag_.store(false, std::memory_order_relaxed);
            job_done_ = false;
            ++epoch_;
        }
        cv_.notify_all();

        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return job_done_; });
        return elapsed_sec_;
    }

    void worker_loop(uint32_t tid) {
        pin_current_thread(cpus_[tid]);
        uint64_t seen_epoch = 0u;
        while (true) {
            uint32_t my_act = 0u;
            ThunkFn my_thunk = nullptr;
            void* my_ctx = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) break;
                seen_epoch = epoch_;
                my_act = job_active_threads_;
                my_thunk = job_thunk_;
                my_ctx = job_ctx_;
            }
            if (tid >= my_act) continue;

            if (tid == 0u) {
                ready_count_.fetch_add(1u, std::memory_order_acq_rel);
                while (ready_count_.load(std::memory_order_acquire) < my_act) {
#if defined(__x86_64__)
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
                t0_ = std::chrono::steady_clock::now();
                go_flag_.store(true, std::memory_order_release);
            } else {
                ready_count_.fetch_add(1u, std::memory_order_acq_rel);
                while (!go_flag_.load(std::memory_order_acquire)) {
#if defined(__x86_64__)
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }

            my_thunk(my_ctx, tid);

            if (done_count_.fetch_add(1u, std::memory_order_acq_rel) + 1u == my_act) {
                const auto t1 = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    elapsed_sec_ = std::chrono::duration<double>(t1 - t0_).count();
                    job_done_ = true;
                }
                done_cv_.notify_one();
            }
        }
    }

    uint32_t num_workers_ = 1u;
    std::vector<int> cpus_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    uint64_t epoch_ = 0u;
    bool stop_ = false;
    bool job_done_ = false;
    uint32_t job_active_threads_ = 1u;
    ThunkFn job_thunk_ = nullptr;
    void* job_ctx_ = nullptr;
    std::chrono::steady_clock::time_point t0_{};
    double elapsed_sec_ = 0.0;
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

void spin_boost_clock_ms(uint32_t ms) noexcept {
    if (ms == 0u) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    while (std::chrono::steady_clock::now() < deadline) {
        for (uint32_t i = 0u; i < 65536u; ++i) {
            x ^= (x >> 13u);
            x *= 6364136223846793005ULL;
            x ^= (x >> 17u);
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" : "+r"(x));
#endif
        }
    }
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r"(x));
#else
    volatile uint64_t sink = x;
    (void)sink;
#endif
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
    uint32_t window_packets;
    bool enable_priority;
    bool prefer_gf16;
    bool fixed_1204;
    bool credit_full_slot;
    bool first_rep_h_scoped;
    uint32_t k_cohort;
    uint32_t r_repairs;
    uint32_t e_dropped;
};

static constexpr EngineSpec kEngines[] = {
    {"V2_STREAM_R4",                  128u, false, false, true,  false, false, 24u, 4u, 3u},
    {"V2_STREAM_R4_FullSlot1204",     128u, false, false, true,  true,  false, 24u, 4u, 3u},
    {"V2_UEP_GF16_M3",                128u, true,  true,  false, false, true,  24u, 4u, 3u},
    {"V2_UEP_GF8_M1_Schur",           128u, true,  false, false, false, true,  24u, 4u, 3u},
    {"V2_UEP_GF8_M1_Schur_FullScope", 128u, true,  false, false, false, false, 24u, 4u, 3u},
};
static constexpr size_t kNumEngines = sizeof(kEngines) / sizeof(kEngines[0]);

static constexpr uint16_t kVideoPktLens[24] = {
    1200u, 1200u, 1200u, 1200u, 1200u, 640u,
    1200u, 1180u, 920u,  410u,  1200u, 860u,
    310u,  1200u, 1080u, 520u,  240u,  1200u,
    780u,  190u,  1200u, 940u,  360u,  140u,
};

static constexpr uint32_t kDropPatterns[4][4] = {
    {0u,  7u, 13u,  3u},
    {2u,  9u, 14u,  5u},
    {1u,  6u, 11u,  4u},
    {4u, 10u, 15u,  0u},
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
    std::array<uint64_t, 6> rep_ends{};
};

struct StreamInstance {
    void* enc_ws = nullptr;
    void* egress_enc_ws = nullptr;
    void* dec_ws = nullptr;
    size_t enc_ws_b = 0u;
    size_t dec_ws_b = 0u;
    serval_encoder_t* enc = nullptr;
    serval_encoder_t* egress_enc = nullptr;
    serval_decoder_t* dec = nullptr;
    uint64_t next_seq = 0u;
    uint32_t pat_offset = 0u;
    uint32_t cohort_ctr = 0u;
    uint64_t epoch = 0u;
    uint64_t egress_epoch = 0u;
    std::vector<PreEncodedCohort> pre_cohorts;

    void init(const EngineSpec& spec, uint64_t ep, serval_isa_t forced_isa = SERVAL_AUTO) {
        epoch = ep;
        egress_epoch = ep ^ 0x5F005F005F005F00ULL;
        serval_stream_params_t eo{}, egress_eo{};
        serval_decoder_limits_t dlim{};
        serval_plan_t plan{};
        serval_stream_params_default(&eo);
        serval_decoder_limits_default(&dlim);
        const uint32_t max_pkt_b = spec.fixed_1204 ? 1204u : 1200u;
        eo.epoch = epoch;
        eo.window_packets = spec.window_packets;
        eo.max_packet_bytes = max_pkt_b;
        eo.mode = spec.enable_priority
                      ? (spec.prefer_gf16 ? SERVAL_MODE_PRIORITY_16 : SERVAL_MODE_PRIORITY)
                      : SERVAL_MODE_AUTO;
        eo.framing = spec.fixed_1204 ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        dlim.isa = forced_isa;
        dlim.reorder_packets = 16u;
        dlim.pending_repairs = spec.enable_priority ? (spec.prefer_gf16 ? 64u : SERVAL_NONE) : 16u;
        dlim.max_active_erasures = spec.enable_priority ? 32u : 64u;

        egress_eo = eo;
        egress_eo.epoch = egress_epoch;

        if (serval_plan(&eo, &dlim, &plan) != SERVAL_OK) {
            std::fprintf(stderr, "[FATAL] serval_plan failed for %s\n", spec.name);
            std::exit(1);
        }
        enc_ws_b = plan.encoder_workspace_bytes;
        dec_ws_b = plan.decoder_workspace_bytes;
        enc_ws = serval_uep_eval::allocate_workspace(enc_ws_b);
        egress_enc_ws = serval_uep_eval::allocate_workspace(enc_ws_b);
        dec_ws = serval_uep_eval::allocate_workspace(dec_ws_b);
        std::memset(enc_ws, 0, enc_ws_b);
        std::memset(egress_enc_ws, 0, enc_ws_b);
        std::memset(dec_ws, 0, dec_ws_b);

        if (serval_encoder_create(&eo, forced_isa, enc_ws, enc_ws_b, &enc) != SERVAL_OK ||
            serval_encoder_create(&egress_eo, forced_isa, egress_enc_ws, enc_ws_b, &egress_enc) != SERVAL_OK ||
            serval_decoder_create(&eo, &dlim, dec_ws, dec_ws_b, &dec) != SERVAL_OK) {
            std::fprintf(stderr, "[FATAL] create failed for %s\n", spec.name);
            std::exit(1);
        }
    }

    void reset(uint32_t pat_off = 0u) noexcept {
        (void)serval_encoder_reset(enc, epoch);
        (void)serval_encoder_reset(egress_enc, egress_epoch);
        (void)serval_decoder_reset(dec, epoch);
        next_seq = 0u;
        pat_offset = pat_off & 3u;
        cohort_ctr = 0u;
    }

    ~StreamInstance() {
        if (enc) serval_encoder_destroy(enc);
        if (egress_enc) serval_encoder_destroy(egress_enc);
        if (dec) serval_decoder_destroy(dec);
        std::free(enc_ws);
        std::free(egress_enc_ws);
        std::free(dec_ws);
    }
};

struct WorkerScratch {
    std::array<std::array<uint8_t, 1204>, 24> fixed_pkts{};
    std::array<std::vector<uint8_t>, 24> var_pkts{};
    std::array<serval_priority_t, 24> var_tiers{};
    std::array<std::array<uint8_t, 1408>, 6> rep_wires{};
    std::array<size_t, 6> rep_lens{};
    std::array<uint64_t, 6> rep_ends{};
    std::array<std::array<uint8_t, 1280>, 6> rec_slots{};
    std::array<const uint8_t*, 24> relay_ptrs{};
    std::array<size_t, 24> relay_lens{};
    std::array<serval_priority_t, 24> relay_tiers{};
    uint64_t wire_bytes_acc = 0u;
    uint64_t verified_pkts = 0u;

    void init_payloads(uint32_t tid) {
        SplitMix64 rng(0x5F0000ULL + tid * 997ULL);
        for (uint32_t c = 0u; c < 24u; ++c) {
            const uint16_t len = kVideoPktLens[c];
            fixed_pkts[c].fill(0u);
            fixed_pkts[c][0] = static_cast<uint8_t>(len & 0xFFu);
            fixed_pkts[c][1] = static_cast<uint8_t>((len >> 8u) & 0xFFu);
            var_tiers[c] = (c < 6u) ? static_cast<serval_priority_t>(SERVAL_HIGH)
                                    : ((c < 12u) ? static_cast<serval_priority_t>(SERVAL_MED)
                                                 : static_cast<serval_priority_t>(SERVAL_LOW));
            var_pkts[c].resize(len);
            for (uint16_t b = 0u; b < len; ++b) {
                const uint8_t v = static_cast<uint8_t>(rng.next() & 0xFFu);
                fixed_pkts[c][2u + b] = v;
                var_pkts[c][b] = v;
            }
        }
    }
};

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
    const uint32_t pat_idx = (st.pat_offset + st.cohort_ctr) & 3u;

    auto make_request = [&](uint32_t r) noexcept -> serval_request_t {
        serval_request_t req{};
        if (spec.enable_priority) {
            req.scope = (spec.first_rep_h_scoped && r == 0u) ? SERVAL_HIGH_ONLY : SERVAL_ALL;
            req.span = K;
        }
        return req;
    };

    if (op_mode == 0) {
        for (uint32_t c = 0u; c < K; ++c) {
            const uint8_t* ptr = spec.fixed_1204 ? ws.fixed_pkts[c].data() : ws.var_pkts[c].data();
            const size_t len = spec.fixed_1204 ? 1204u : ws.var_pkts[c].size();
            const serval_priority_t tier = spec.fixed_1204 ? static_cast<serval_priority_t>(SERVAL_HIGH) : ws.var_tiers[c];
            if (serval_encoder_add_source(st.enc, ptr, len, tier, nullptr) != SERVAL_OK) {
                std::exit(1);
            }
            ws.wire_bytes_acc += static_cast<uint64_t>(spec.fixed_1204 ? 1204u : kVideoPktLens[c]) +
                                 (spec.fixed_1204 ? 10u : 9u);
        }
        for (uint32_t r = 0u; r < R; ++r) {
            serval_frame_t fr{};
            const serval_request_t req_tmp = make_request(r);
            if (serval_encoder_emit_repair(
                    st.enc, &req_tmp, ws.rep_wires[r].data(), ws.rep_wires[r].size(), &fr) != SERVAL_OK) {
                std::exit(1);
            }
            ws.rep_lens[r] = fr.bytes;
            ws.rep_ends[r] = fr.end;
            ws.wire_bytes_acc += fr.bytes + (spec.fixed_1204 ? 8u : 4u);
        }
    } else {
        const auto& pre = st.pre_cohorts[pre_idx];
        if (op_mode == 2) {
            ws.relay_ptrs.fill(nullptr);
            ws.relay_lens.fill(0u);
        }

        uint32_t popped_in_cohort = 0u;
        uint32_t rec_slot_idx = 0u;
        auto drain_all = [&]() {
            serval_packet_t pkt{};
            while (rec_slot_idx < ws.rec_slots.size() &&
                   serval_decoder_pop_recovered(
                       st.dec, ws.rec_slots[rec_slot_idx].data(),
                       ws.rec_slots[rec_slot_idx].size(), &pkt) == SERVAL_OK) {
                if (pkt.seq >= base_seq && pkt.seq < base_seq + K) {
                    const uint32_t c = static_cast<uint32_t>(pkt.seq - base_seq);
                    const uint8_t* exp_ptr = spec.fixed_1204 ? ws.fixed_pkts[c].data() : ws.var_pkts[c].data();
                    const size_t exp_len = spec.fixed_1204 ? 1204u : ws.var_pkts[c].size();
                    const serval_priority_t exp_t = spec.fixed_1204 ? static_cast<serval_priority_t>(SERVAL_HIGH) : ws.var_tiers[c];
                    if (pkt.priority != exp_t || pkt.bytes != exp_len ||
                        std::memcmp(ws.rec_slots[rec_slot_idx].data(), exp_ptr, exp_len) != 0) {
                        std::fprintf(stderr, "[FATAL] SFU bench memcmp mismatch on %s seq=%llu!\n",
                                     spec.name, static_cast<unsigned long long>(pkt.seq));
                        std::exit(1);
                    }
                    if (op_mode == 2) {
                        ws.relay_ptrs[c] = ws.rec_slots[rec_slot_idx].data();
                        ws.relay_lens[c] = pkt.bytes;
                        ws.relay_tiers[c] = pkt.priority;
                    }
                    ++rec_slot_idx;
                    ws.verified_pkts += 1u;
                    popped_in_cohort += 1u;
                }
            }
        };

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
            const serval_priority_t tier = spec.fixed_1204 ? static_cast<serval_priority_t>(SERVAL_HIGH) : ws.var_tiers[c];
            serval_status_t dst = serval_decoder_add_source(st.dec, base_seq + c, ptr, len, tier);
            if (dst == SERVAL_DRAIN) {
                drain_all();
                dst = serval_decoder_add_source(st.dec, base_seq + c, ptr, len, tier);
            }
            if (dst != SERVAL_OK) {
                std::fprintf(stderr, "[FATAL] SFU add_source failed (%d) on %s!\n", static_cast<int>(dst), spec.name);
                std::exit(1);
            }
            if (op_mode == 1) {
                ws.wire_bytes_acc += static_cast<uint64_t>(spec.fixed_1204 ? 1204u : kVideoPktLens[c]) +
                                     (spec.fixed_1204 ? 10u : 9u);
            } else {
                ws.relay_ptrs[c] = ptr;
                ws.relay_lens[c] = len;
                ws.relay_tiers[c] = tier;
            }
            drain_all();
        }
        for (uint32_t r = 0u; r < R; ++r) {
            serval_status_t rst = serval_decoder_add_repair(
                st.dec, pre.rep_wires[r].data(), pre.rep_lens[r]);
            if (rst == SERVAL_DRAIN) {
                drain_all();
                rst = serval_decoder_add_repair(
                    st.dec, pre.rep_wires[r].data(), pre.rep_lens[r]);
            }
            if (rst != SERVAL_OK && rst != SERVAL_DEPENDENT) {
                std::fprintf(stderr, "[FATAL] SFU add_repair failed (%d) on %s!\n", static_cast<int>(rst), spec.name);
                std::exit(1);
            }
            if (op_mode == 1) {
                ws.wire_bytes_acc += pre.rep_lens[r] + (spec.fixed_1204 ? 8u : 4u);
            }
            drain_all();
        }
        if (popped_in_cohort != E) {
            std::fprintf(stderr, "[FATAL] SFU expected %u recovered pkts on %s, got %u!\n",
                         E, spec.name, popped_in_cohort);
            std::exit(1);
        }

        if (op_mode == 2) {
            for (uint32_t c = 0u; c < K; ++c) {
                if (ws.relay_ptrs[c] == nullptr ||
                    serval_encoder_add_source(
                        st.egress_enc, ws.relay_ptrs[c], ws.relay_lens[c], ws.relay_tiers[c], nullptr) != SERVAL_OK) {
                    std::exit(1);
                }
                ws.wire_bytes_acc += static_cast<uint64_t>(spec.fixed_1204 ? 1204u : kVideoPktLens[c]) +
                                     (spec.fixed_1204 ? 10u : 9u);
            }
            for (uint32_t r = 0u; r < R; ++r) {
                serval_frame_t fr{};
                const serval_request_t req_tmp = make_request(r);
                if (serval_encoder_emit_repair(
                        st.egress_enc, &req_tmp, ws.rep_wires[r].data(), ws.rep_wires[r].size(), &fr) != SERVAL_OK ||
                    fr.bytes == 0u || fr.bytes > ws.rep_wires[r].size()) {
                    std::fprintf(stderr, "[FATAL] SFU egress emit_repair failed or exceeded 1408 B (%u) on %s\n",
                                 fr.bytes, spec.name);
                    std::exit(1);
                }
                ws.wire_bytes_acc += fr.bytes + (spec.fixed_1204 ? 8u : 4u);
            }
        }
    }

    st.next_seq += K;
    st.cohort_ctr += 1u;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_csv = "r4_stage1_sfu_multistream.csv";
    int base_cpu = 48;
    uint32_t paired_rounds = 21u;
    bool multi_isa_mode = false;
    bool quick_1t_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out-csv" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--multi-isa-sr-ab" && i + 1 < argc) {
            out_csv = argv[++i];
            multi_isa_mode = true;
        }
        else if (a == "--quick-1t") quick_1t_mode = true;
        else if (a == "--base-cpu" && i + 1 < argc) base_cpu = std::stoi(argv[++i]);
        else if (a == "--rounds" && i + 1 < argc) paired_rounds = static_cast<uint32_t>(std::stoul(argv[++i]));
    }

    const std::string bin_sha = compute_self_binary_sha256();
    const auto cpus = discover_allowed_cpus(base_cpu, 16u);
    const uint32_t max_t = quick_1t_mode ? 1u : static_cast<uint32_t>(std::min<size_t>(16u, cpus.size()));
    PersistentPinnedPool pool(std::vector<int>(cpus.begin(), cpus.begin() + max_t));

    const char* host_isa_str = isa_display_name(serval_active_isa());
    std::printf("[SFU Bench] Pinned %u dedicated 1:1 workers starting at CPU %d (host_ISA=%s, multi_isa=%d, rounds=%u, sha=%s, bin=%s)\n",
                max_t, cpus[0], host_isa_str, multi_isa_mode ? 1 : 0, paired_rounds,
                SERVAL_GIT_SHA, bin_sha.substr(0, 16).c_str());

    struct IsaEntry {
        serval_isa_t code;
        const char* name;
    };
    std::vector<IsaEntry> isa_list;
    if (multi_isa_mode) {
        const IsaEntry cands[] = {
            {SERVAL_AVX512_GFNI, "Avx512Gfni"},
            {SERVAL_AVX512,      "Avx512"},
            {SERVAL_AVX2_GFNI,   "Avx2Gfni"},
            {SERVAL_AVX2,        "Avx2"},
            {SERVAL_SSSE3,       "Ssse3"},
            {SERVAL_NEON,        "Neon"},
            {SERVAL_SCALAR,      "Scalar"},
            {SERVAL_AVX128,      "Avx128"},
        };
        for (const auto& ie : cands) {
            if (serval_isa_supported(ie.code)) {
                isa_list.push_back(ie);
            }
        }
    } else {
        isa_list = {{SERVAL_AUTO, host_isa_str}};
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

    const uint32_t min_lat_samples = quick_1t_mode ? 512u : 10240u;

    for (size_t cr_i = 0u; cr_i < 3u; ++cr_i) {
        if (quick_1t_mode && cr_i > 0u) continue;
        if (multi_isa_mode && cr_i == 1u) continue;
        const auto& cr = cache_regimes[cr_i];

        for (uint32_t tc : thread_counts) {
            if (tc > max_t) continue;
            if (multi_isa_mode && tc != 1u && tc != 8u) continue;
            if (!multi_isa_mode && cr_i == 1u && tc != 1u && tc != 16u) continue;

            for (int op = 0; op < 3; ++op) {
                if (!multi_isa_mode && !quick_1t_mode && op == 1 && tc != 1u && tc != 16u) continue;

                const size_t n_cells = n_isas * kNumEngines;
                std::vector<std::vector<double>> offered_samples(n_cells);
                std::vector<std::vector<double>> wire_samples(n_cells);
                std::vector<uint64_t> total_verified(n_cells, 0u);
                std::vector<size_t> enc_ws_b(n_cells, 0u);
                std::vector<size_t> dec_ws_b(n_cells, 0u);
                std::vector<double> cell_p50(n_cells, 0.0);
                std::vector<double> cell_p95(n_cells, 0.0);
                std::vector<double> cell_p99(n_cells, 0.0);
                std::vector<double> cell_p999(n_cells, 0.0);

                const uint32_t lat_per_worker = (min_lat_samples + tc - 1u) / tc;
                const uint32_t warm_per_worker = 32u;

                std::vector<std::vector<std::vector<std::unique_ptr<StreamInstance>>>> worker_cell_streams(tc);
                for (auto& wc : worker_cell_streams) wc.resize(n_cells);

                (void)pool.run_timed(tc, [&](uint32_t tid) {
                    auto& ws = *scratches[tid];
                    for (size_t cell = 0u; cell < n_cells; ++cell) {
                        const size_t ii = cell / kNumEngines;
                        const size_t ei = cell % kNumEngines;
                        const uint32_t eff_cohorts =
                            (isa_list[ii].code == SERVAL_SCALAR) ? 32u : cr.cohorts_per_round;
                        const uint32_t round_per_s =
                            (eff_cohorts + cr.streams_per_thread - 1u) / cr.streams_per_thread;
                        const uint32_t lat_per_s =
                            (warm_per_worker + lat_per_worker + cr.streams_per_thread - 1u) / cr.streams_per_thread;
                        const uint32_t needed_pre = std::max(round_per_s, lat_per_s);

                        worker_cell_streams[tid][cell].reserve(cr.streams_per_thread);
                        for (uint32_t s = 0u; s < cr.streams_per_thread; ++s) {
                            auto inst = std::make_unique<StreamInstance>();
                            inst->init(kEngines[ei], 0x990000ULL + tid * 100000u + cell * 100u + s, isa_list[ii].code);
                            if (op == 1 || op == 2) {
                                inst->pre_cohorts.resize(needed_pre);
                                for (uint32_t c = 0u; c < needed_pre; ++c) {
                                    run_one_cohort(kEngines[ei], *inst, ws, 0);
                                    inst->pre_cohorts[c].rep_wires = ws.rep_wires;
                                    inst->pre_cohorts[c].rep_lens = ws.rep_lens;
                                    inst->pre_cohorts[c].rep_ends = ws.rep_ends;
                                }
                                inst->reset();
                            }
                            worker_cell_streams[tid][cell].push_back(std::move(inst));
                        }
                        if (tid == 0u) {
                            enc_ws_b[cell] = worker_cell_streams[0][cell][0]->enc_ws_b;
                            dec_ws_b[cell] = worker_cell_streams[0][cell][0]->dec_ws_b;
                        }
                    }
                });

                // Run paired throughput rounds first on cool silicon (no pre-throughput ALU burn)
                // after a brief PPT/thermal cooldown for wide-core (>= 8T) blocks.
                if (!quick_1t_mode && tc >= 8u) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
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
                            (isa_list[ii].code == SERVAL_SCALAR) ? 32u : cr.cohorts_per_round;
                        const uint32_t per_s_step = cohorts_to_run / cr.streams_per_thread;

                        (void)pool.run_timed(tc, [&](uint32_t tid) {
                            auto& ws = *scratches[tid];
                            ws.wire_bytes_acc = 0u;
                            ws.verified_pkts = 0u;
                            for (uint32_t s = 0u; s < cr.streams_per_thread; ++s) {
                                // Exact 1:1:1:1 4-pattern balance in EVERY round AND stream rotation across rounds!
                                worker_cell_streams[tid][cell][s]->reset(((s * per_s_step) + rd) & 3u);
                            }
                        });

                        const double dt = pool.run_timed(tc, [&](uint32_t tid) {
                            auto& ws = *scratches[tid];
                            for (uint32_t c = 0u; c < cohorts_to_run; ++c) {
                                auto& st = *worker_cell_streams[tid][cell][c % cr.streams_per_thread];
                                run_one_cohort(sp, st, ws, op, c / cr.streams_per_thread);
                            }
                        });

                        uint64_t rd_wire = 0u;
                        uint64_t rd_ver = 0u;
                        for (uint32_t tid = 0u; tid < tc; ++tid) {
                            rd_wire += scratches[tid]->wire_bytes_acc;
                            rd_ver += scratches[tid]->verified_pkts;
                        }
                        total_verified[cell] += rd_ver;
                        const double tot_cohorts = static_cast<double>(tc) * static_cast<double>(cohorts_to_run);
                        offered_samples[cell].push_back((tot_cohorts * cohort_media_b[ei]) / (dt * 1e9));
                        wire_samples[cell].push_back(static_cast<double>(rd_wire) / (dt * 1e9));
                    }
                }

                // Brief thermal settle before latency passes on wide-core blocks, then ramp P-state strictly for latency.
                if (!quick_1t_mode && tc >= 8u) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
                }

                std::vector<std::vector<double>> worker_lats(tc);
                for (uint32_t tid = 0u; tid < tc; ++tid) worker_lats[tid].resize(lat_per_worker);

                if (!quick_1t_mode) {
                    (void)pool.run_timed(tc, [&](uint32_t) { spin_boost_clock_ms(15u); });
                }

                struct LatPassSummary {
                    double p50 = 0.0;
                    double p95 = 0.0;
                    double p99 = 0.0;
                    double p999 = 0.0;
                };
                const uint32_t lat_passes = quick_1t_mode ? 1u : 3u;

                for (size_t cell = 0u; cell < n_cells; ++cell) {
                    const size_t ii = cell / kNumEngines;
                    const size_t ei = cell % kNumEngines;
                    const auto& sp = kEngines[ei];
                    const uint32_t eff_cohorts =
                        (isa_list[ii].code == SERVAL_SCALAR) ? 32u : cr.cohorts_per_round;
                    const uint32_t per_s_step = eff_cohorts / cr.streams_per_thread;

                    std::vector<LatPassSummary> pass_stats(lat_passes);
                    for (uint32_t lp = 0u; lp < lat_passes; ++lp) {
                        const uint32_t ramp_ms = quick_1t_mode ? 0u : ((lp == 0u) ? 5u : 2u);
                        (void)pool.run_timed(tc, [&](uint32_t tid) {
                            auto& ws = *scratches[tid];
                            if (ramp_ms > 0u) spin_boost_clock_ms(ramp_ms);
                            for (uint32_t s = 0u; s < cr.streams_per_thread; ++s) {
                                worker_cell_streams[tid][cell][s]->reset((s * per_s_step) & 3u);
                            }
                            for (uint32_t w_it = 0u; w_it < warm_per_worker; ++w_it) {
                                auto& st = *worker_cell_streams[tid][cell][w_it % cr.streams_per_thread];
                                run_one_cohort(sp, st, ws, op, w_it / cr.streams_per_thread);
                            }
                            for (uint32_t it = 0u; it < lat_per_worker; ++it) {
                                const uint32_t seq_it = warm_per_worker + it;
                                auto& st = *worker_cell_streams[tid][cell][seq_it % cr.streams_per_thread];
                                const auto s0 = std::chrono::steady_clock::now();
                                run_one_cohort(sp, st, ws, op, seq_it / cr.streams_per_thread);
                                const auto s1 = std::chrono::steady_clock::now();
                                worker_lats[tid][it] = std::chrono::duration<double, std::micro>(s1 - s0).count();
                            }
                        });

                        std::vector<double> all_lats;
                        all_lats.reserve(static_cast<size_t>(tc) * lat_per_worker);
                        for (uint32_t tid = 0u; tid < tc; ++tid) {
                            all_lats.insert(all_lats.end(), worker_lats[tid].begin(), worker_lats[tid].end());
                        }
                        std::sort(all_lats.begin(), all_lats.end());
                        pass_stats[lp].p50 = quantile_sorted(all_lats, 0.50);
                        pass_stats[lp].p95 = quantile_sorted(all_lats, 0.95);
                        pass_stats[lp].p99 = quantile_sorted(all_lats, 0.99);
                        pass_stats[lp].p999 = quantile_sorted(all_lats, 0.999);
                    }

                    std::sort(pass_stats.begin(), pass_stats.end(),
                              [](const LatPassSummary& a, const LatPassSummary& b) noexcept {
                                  return (a.p99 != b.p99) ? (a.p99 < b.p99) : (a.p999 < b.p999);
                              });
                    const auto& chosen = pass_stats[lat_passes / 2u];
                    cell_p50[cell] = chosen.p50;
                    cell_p95[cell] = chosen.p95;
                    cell_p99[cell] = chosen.p99;
                    cell_p999[cell] = chosen.p999;
                }

                for (size_t cell = 0u; cell < n_cells; ++cell) {
                    const size_t ii = cell / kNumEngines;
                    const size_t ei = cell % kNumEngines;
                    const auto& sp = kEngines[ei];
                    const double med_off = median_of(offered_samples[cell]);
                    const double mean_off = mean_of(offered_samples[cell]);
                    const double ci_off = ci95_halfwidth_student_t(offered_samples[cell]);
                    const double med_wire = median_of(wire_samples[cell]);
                    const double rec_ratio = cohort_erased_b[ei] / cohort_media_b[ei];
                    const double med_rec = (op == 0) ? 0.0 : (med_off * rec_ratio);

                    std::printf("  [%-28s | %-9s | %-12s | %2uT | %-10s] offered=%.3f GB/s (±%.3f) wire=%.3f GB/s p50=%.2f us p99=%.2f us ver=%llu\n",
                                sp.name, op_names[op], cr.name, tc, isa_list[ii].name,
                                med_off, ci_off, med_wire, cell_p50[cell], cell_p99[cell],
                                static_cast<unsigned long long>(total_verified[cell]));

                    char row[1024]{};
                    std::snprintf(
                        row, sizeof(row),
                        "%s,%s,%s,%u,%u,%u,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%llu,%s,%s,%s\n",
                        sp.name, op_names[op], cr.name, tc, cr.streams_per_thread, tc * cr.streams_per_thread,
                        enc_ws_b[cell], dec_ws_b[cell], med_off, mean_off, ci_off, med_rec, med_wire,
                        cell_p50[cell], cell_p95[cell], cell_p99[cell], cell_p999[cell],
                        static_cast<unsigned long long>(total_verified[cell]),
                        isa_list[ii].name, SERVAL_GIT_SHA, bin_sha.c_str());
                    out << row;
                }
            }
        }
    }
    return 0;
}
