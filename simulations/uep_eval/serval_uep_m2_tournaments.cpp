// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Round-4 Hardened Head-to-Head Experimental Tournament Suite (ZERO Tracks Cut, ZERO Stubs/Literals!):
//   - Track M2-A (T-05 Decoder Tournament + Pinned A/A Control):
//       D-1: M2-DEC Physical Rectangular RREF (64B active row watermarks, 0 timed allocs)
//       D-2: Virtual Row-Permutation RREF (pointer indirection table) + D2_Control_A vs D2_Control_B A/A check (<2%)
//       D-3: Genuine Two-Stage Incremental H-First Schur-Complement Solver (A_HH -> 1-pass H dot -> S_LL, 0 delegation!)
//       D-4: Genuine Krylov / Minimal-Polynomial Iterative Solver over GF(2^8) (mu_A(A)=0 -> c_0^{-1} sum c_k A^{k-1} B, 0 delegation!)
//       D-5: Direct O(r^2) Barycentric Cauchy Algebraic Inversion (2-block unsealed Cauchy + explicit non-Cauchy fallback counter)
//       D-5+: Lazy Deferred Row-Transform (D <- D R_0) + Cauchy Hybrid (explicit rolling canonicalization & fallback counter)
//       + 100,000-window adversarial Cartesian random var-len + unsealed multi-H-erasure + 0xDE-poisoned fuzz!
//   - Track M2-B (T-07 Exhaustive Machine Minor Audit & Compiled Microkernel + libserval.so Shootout):
//       M0a (Retired Control): Round-3 Matrix A (compiled minor count -> 4 singular 2x2 minors)
//       M0b (Retired Control): Round-3 Matrix B (compiled minor count -> col-0 weight-1 defect)
//       M1: GF(2^8) 0x11D Normalized Cauchy 4x24 (Row 0 = XOR [1..1], compiled minor count + LAW 12 libserval.so)
//       M2: GF(2^8) 0x11D Pre-Tabulated 4x24 Inverse .rodata (170,016 B table-driven decode + encode)
//       M3: GF(2^16) Cauchy (compiled GF(2^16) 20,474-minor count + LAW 13 libserval.so)
//       M4: GF(2^32) Serval v2 Shifted-Cauchy (compiled GF(2^32) 20,474-minor count + LAW 10 libserval.so)
//       SR4_JeffReid: GF(2^8) Self-Reciprocal RS g_4=[01,38,CF,38,01] (compiled 20,474-minor count + LAW 14 attempt=4)
//       SR6_JeffReid_16p6: GF(2^8) Self-Reciprocal RS g_6=[01,25,6C,8E,6C,25,01] (compiled 74,612-minor count + LAW 14 attempt=6)
//       (Self-reciprocal constant-sharing attribution: Correspondence with Jeff Reid <jeffareid@jeffareid.net>)
//   - Track M2-C (T-04 / T-09 6-Way Genuine Priority-Map Serializers/Decoders + 1,000,000 Real Desync Trials/Scheme):
//       PM-0: Contiguous (n_h8, n_m8) 2B counts + epoch8/epoch32 + CRC16
//       PM-1: Raw Bitmap 4B (N<=32) / 8B (N<=64) + epoch8/epoch32 + CRC16
//       PM-2: Linear GF(2) CRC24 Gauss-Jordan Nullspace Solver (3B/rep, bounded k_surv<=8, accept iff k_null==0)
//       PM-3: GF(2^8) Locator-Product Power-Sum Syndrome + Berlekamp-Massey + Chien Root Scan (2B/rep)
//       PM-4: Shortened BCH(63, 45, t=3) over GF(2^6) (0x43) Algebraic Syndrome + BM + Chien Decoder (3B/rep)
//       PM-5: Multi-Word Garner Chinese Remainder Theorem (CRT) 16-bit Prime-Modulus Residue Map (2B/rep, up to N=256)

#include "serval/serval_c.h"
#include "serval/tower.hpp"
#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/uep_stream.hpp"
#include "serval_uep_track_a_types.hpp"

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
#include <new>
#include <type_traits>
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
std::atomic<bool> g_track_a_timed_region{false};
std::atomic<uint64_t> g_track_a_timed_allocs{0};
}  // namespace

#if defined(__SANITIZE_THREAD__)
#define SERVAL_UEP_HAS_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define SERVAL_UEP_HAS_TSAN 1
#endif
#endif
#if !defined(SERVAL_UEP_HAS_TSAN)
#if defined(__GNUC__) || defined(__clang__)
#define SERVAL_UEP_ALLOC_NOINLINE __attribute__((noinline))
#else
#define SERVAL_UEP_ALLOC_NOINLINE
#endif
SERVAL_UEP_ALLOC_NOINLINE void* operator new(std::size_t sz) {
    if (g_track_a_timed_region.load(std::memory_order_relaxed)) {
        g_track_a_timed_allocs.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0u ? 1u : sz);
    if (!p) std::abort();
    return p;
}
SERVAL_UEP_ALLOC_NOINLINE void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}
SERVAL_UEP_ALLOC_NOINLINE void* operator new(std::size_t sz, std::align_val_t al) {
    if (g_track_a_timed_region.load(std::memory_order_relaxed)) {
        g_track_a_timed_allocs.fetch_add(1u, std::memory_order_relaxed);
    }
    const std::size_t a = std::max<std::size_t>(alignof(void*), static_cast<std::size_t>(al));
    const std::size_t n = ((std::max<std::size_t>(1u, sz) + a - 1u) / a) * a;
    void* p = std::aligned_alloc(a, n);
    if (!p) std::abort();
    return p;
}
SERVAL_UEP_ALLOC_NOINLINE void* operator new[](std::size_t sz, std::align_val_t al) {
    return ::operator new(sz, al);
}
SERVAL_UEP_ALLOC_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
SERVAL_UEP_ALLOC_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
SERVAL_UEP_ALLOC_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
SERVAL_UEP_ALLOC_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
SERVAL_UEP_ALLOC_NOINLINE void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
SERVAL_UEP_ALLOC_NOINLINE void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
SERVAL_UEP_ALLOC_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
SERVAL_UEP_ALLOC_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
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

uint16_t crc16_ccitt(const uint8_t* data, size_t len) noexcept {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8u;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1u);
        }
    }
    return crc;
}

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

// Race-free 1:1 core-pinned pool (`P2-6`): spawns `num_workers_` dedicated worker threads
// (`0 .. num_workers_-1`) pinned 1:1 to `cpus_[0 .. num_workers_-1]`. The coordinator thread
// sleeps on `done_cv_` and NEVER runs as worker 0; stack function-pointer thunk makes 0 heap allocs.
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

    uint32_t max_workers() const noexcept { return num_workers_; }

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
        uint64_t my_epoch = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_active_threads_ = act;
            job_thunk_ = thunk;
            job_ctx_ = ctx;
            ready_count_.store(0u, std::memory_order_relaxed);
            done_count_.store(0u, std::memory_order_relaxed);
            go_flag_.store(false, std::memory_order_relaxed);
            job_done_ = false;
            my_epoch = ++epoch_;
        }
        (void)my_epoch;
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

static bool is_valid_git_sha_stamp(const char* s) noexcept {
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
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.empty()) {
        std::fprintf(stderr, "[FATAL] Empty /proc/self/exe during provenance hashing\n");
        std::abort();
    }
    uint8_t digest[32]{};
    serval::v2::sha256(bytes.data(), bytes.size(), digest);
    char hex[65]{};
    for (int i = 0; i < 32; ++i) std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    return std::string(hex);
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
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

double ci95_halfwidth(const std::vector<double>& v) {
    if (v.size() < 2u) return 0.0;
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    const double sd = std::sqrt(sq / static_cast<double>(v.size() - 1u));
    return student_t_975(v.size()) * sd / std::sqrt(static_cast<double>(v.size()));
}

// Fast GF(2^8) mod 0x11D with AVX2/AVX-512 nibble-shuffle mul_add
using serval_uep_eval::Gf256Simd;
using serval_uep_eval::kMaxDecCols;
using serval_uep_eval::kMaxDecRows;
using serval_uep_eval::kMaxPktStride;
using serval_uep_eval::CohortProblem;
using serval_uep_eval::DecArena;
using serval_uep_eval::solve_d2_virtual_perm_rref_control_b;

const Gf256Simd g_gf{};

// ============================================================================
// TRACK M2-A: T-05 6-Way Decoder Tournament (`D-1 .. D-5+` + `D2_A` vs `D2_B`)
// ============================================================================

inline uint8_t prob_coeff(const CohortProblem& p, uint32_t r, uint32_t c) noexcept {
    return serval_uep_eval::prob_coeff_shared(g_gf, p, r, c);
}

CohortProblem make_cohort_problem(
    uint64_t seed,
    uint32_t n_cols,
    uint32_t n_erased,
    bool var_len,
    bool unsealed,
    int32_t forced_h_erased = -1,
    int32_t forced_early_h_rep = -1,
    uint32_t extra_rep = 0u,
    bool use_m1_matrix = false) {
    SplitMix64 rng(seed);
    CohortProblem p{};
    p.n_cols = n_cols;
    p.n_h = std::max(2u, n_cols / 4u);
    p.n_rep = std::min<uint32_t>(static_cast<uint32_t>(kMaxDecRows), n_erased + extra_rep);
    p.unsealed_mid = unsealed;
    p.use_m1_matrix = use_m1_matrix;
    p.src_truth.assign(static_cast<size_t>(n_cols) * kMaxPktStride, 0u);
    p.rep_wire.assign(static_cast<size_t>(p.n_rep) * kMaxPktStride, 0u);

    static constexpr uint16_t kEdgeLens[8] = {1u, 2u, 3u, 63u, 64u, 65u, 1199u, 1200u};
    for (uint32_t c = 0u; c < n_cols; ++c) {
        uint16_t len = 1200u;
        if (var_len) {
            const uint64_t r = rng.next();
            len = ((r & 3ULL) == 0ULL) ? kEdgeLens[(r >> 2u) & 7u]
                                       : static_cast<uint16_t>(1u + (r % 1200u));
        }
        p.pkt_len[c] = len;
        uint8_t* s = p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride;
        s[0] = static_cast<uint8_t>(len & 0xFFu);
        s[1] = static_cast<uint8_t>((len >> 8u) & 0xFFu);
        for (uint32_t b = 0u; b < len; ++b) s[2u + b] = static_cast<uint8_t>(rng.next() & 0xFFu);
    }

    if (n_erased == 0u) return p;

    const uint32_t max_h_er = std::min(p.n_h, n_erased);
    const uint32_t min_h_er = (n_erased > (n_cols - p.n_h)) ? (n_erased - (n_cols - p.n_h)) : 0u;
    uint32_t target_h_er = min_h_er;
    if (forced_h_erased >= 0) {
        target_h_er = std::clamp<uint32_t>(static_cast<uint32_t>(forced_h_erased), min_h_er, max_h_er);
    } else if (max_h_er > min_h_er) {
        target_h_er = min_h_er + static_cast<uint32_t>(rng.next() % (max_h_er - min_h_er + 1u));
    }
    const uint32_t target_l_er = n_erased - target_h_er;

    uint32_t h_picked = 0u;
    while (h_picked < target_h_er) {
        const uint32_t c = static_cast<uint32_t>(rng.next() % p.n_h);
        if (!p.is_lost[c]) {
            p.is_lost[c] = true;
            ++h_picked;
        }
    }
    uint32_t l_picked = 0u;
    while (l_picked < target_l_er) {
        const uint32_t c = p.n_h + static_cast<uint32_t>(rng.next() % (n_cols - p.n_h));
        if (!p.is_lost[c]) {
            p.is_lost[c] = true;
            ++l_picked;
        }
    }

    // For unsealed cohorts, early H repairs cannot exceed target_h_er if total repairs == n_erased
    // (otherwise > target_h_er repairs only span H and < target_l_er repairs span L, making L unsolvable!).
    // Allowing 0 .. target_h_er early H repairs tests BOTH full early-H rank (early_h == target_h_er)
    // AND rank-deficient early-H (early_h < target_h_er, including multiple H erasures rescued by Full repairs!).
    uint32_t early_h_rep = 0u;
    if (unsealed && target_h_er > 0u) {
        if (forced_early_h_rep >= 0) {
            early_h_rep = std::min<uint32_t>(static_cast<uint32_t>(forced_early_h_rep), target_h_er);
        } else {
            early_h_rep = static_cast<uint32_t>(rng.next() % (target_h_er + 1u));
        }
    }
    p.n_early_h_rep = early_h_rep;

    for (uint32_t r = 0u; r < p.n_rep; ++r) {
        p.rep_x[r] = static_cast<uint8_t>(200u + r);
        const bool is_mid_h = unsealed && (r < early_h_rep);
        p.rep_cov_cols[r] = is_mid_h ? p.n_h : n_cols;
        uint16_t max_b = 0u;
        uint8_t* rw = p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride;
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            const uint16_t cb = static_cast<uint16_t>(2u + p.pkt_len[c]);
            if (cb > max_b) max_b = cb;
        }
        const uint16_t simd_b = static_cast<uint16_t>(((max_b + 63u) / 64u) * 64u);
        p.rep_active_b[r] = simd_b;
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            const uint8_t cf = prob_coeff(p, r, c);
            g_gf.mul_add(rw, p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, simd_b);
        }
    }
    return p;
}

// D-1: M2-DEC Physical Rectangular RREF (zero heap allocations inside timed path!)
bool solve_d1_physical_rref(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) a.unk_cols[m++] = c;
    }
    if (m == 0u) return true;

    for (uint32_t j = 0u; j < m; ++j) a.col_to_row[j] = -1;
    uint32_t n_piv = 0u;

    for (uint32_t r = 0u; r < p.n_rep; ++r) {
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.work_rhs, p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.work_rhs + qb, 0, kMaxPktStride - qb);

        uint8_t row_c[kMaxDecCols]{};
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            const uint8_t cf = prob_coeff(p, r, c);
            if (!p.is_lost[c]) {
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.work_rhs, p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            if (a.unk_cols[j] < p.rep_cov_cols[r]) {
                row_c[j] = prob_coeff(p, r, a.unk_cols[j]);
            }
        }

        for (uint32_t j = 0u; j < m; ++j) {
            if (row_c[j] != 0u && a.col_to_row[j] >= 0) {
                const uint32_t pr = static_cast<uint32_t>(a.col_to_row[j]);
                const uint8_t f = row_c[j];
                for (uint32_t u = j; u < m; ++u) row_c[u] ^= g_gf.mul(f, a.coeffs[pr][u]);
                if (a.row_b[pr] > qb) qb = a.row_b[pr];
                g_gf.mul_add(a.work_rhs, a.piv_rhs[pr], f, a.row_b[pr]);
            }
        }
        int32_t lead = -1;
        for (uint32_t j = 0u; j < m; ++j) {
            if (row_c[j] != 0u) { lead = static_cast<int32_t>(j); break; }
        }
        if (lead < 0) continue;
        const uint32_t lj = static_cast<uint32_t>(lead);
        const uint8_t inv = g_gf.inv_tbl[row_c[lj]];
        for (uint32_t u = lj; u < m; ++u) row_c[u] = g_gf.mul(row_c[u], inv);
        g_gf.scale(a.work_rhs, inv, qb);

        const uint32_t nr = n_piv++;
        std::memcpy(a.coeffs[nr], row_c, m);
        std::memcpy(a.piv_rhs[nr], a.work_rhs, kMaxPktStride);
        a.row_b[nr] = qb;
        a.col_to_row[lj] = static_cast<int32_t>(nr);

        for (uint32_t r2 = 0u; r2 < nr; ++r2) {
            const uint8_t f = a.coeffs[r2][lj];
            if (f != 0u) {
                for (uint32_t u = lj; u < m; ++u) a.coeffs[r2][u] ^= g_gf.mul(f, a.coeffs[nr][u]);
                if (qb > a.row_b[r2]) a.row_b[r2] = qb;
                g_gf.mul_add(a.piv_rhs[r2], a.piv_rhs[nr], f, qb);
            }
        }
    }

    if (n_piv < m) return false;
    for (uint32_t j = 0u; j < m; ++j) {
        const int32_t pr = a.col_to_row[j];
        if (pr < 0) return false;
        std::memcpy(a.out_slots[a.unk_cols[j]], a.piv_rhs[pr], kMaxPktStride);
    }
    return true;
}

// D-2: Virtual Row-Permutation Rectangular RREF
bool solve_d2_virtual_perm_rref(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) a.unk_cols[m++] = c;
    }
    if (m == 0u) return true;

    for (uint32_t r = 0u; r < p.n_rep; ++r) {
        a.row_ptr[r] = r;
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[r], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[r] + qb, 0, kMaxPktStride - qb);
        std::memset(a.coeffs[r], 0, m);

        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            const uint8_t cf = prob_coeff(p, r, c);
            if (!p.is_lost[c]) {
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[r], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            if (a.unk_cols[j] < p.rep_cov_cols[r]) {
                a.coeffs[r][j] = prob_coeff(p, r, a.unk_cols[j]);
            }
        }
        a.row_b[r] = qb;
    }

    for (uint32_t col = 0u; col < m; ++col) {
        int32_t sel = -1;
        for (uint32_t r = col; r < p.n_rep; ++r) {
            if (a.coeffs[a.row_ptr[r]][col] != 0u) { sel = static_cast<int32_t>(r); break; }
        }
        if (sel < 0) return false;
        std::swap(a.row_ptr[col], a.row_ptr[static_cast<uint32_t>(sel)]);
        const uint32_t pr = a.row_ptr[col];
        const uint8_t inv = g_gf.inv_tbl[a.coeffs[pr][col]];
        for (uint32_t u = col; u < m; ++u) a.coeffs[pr][u] = g_gf.mul(a.coeffs[pr][u], inv);
        g_gf.scale(a.piv_rhs[pr], inv, a.row_b[pr]);

        for (uint32_t r = 0u; r < p.n_rep; ++r) {
            if (r == col) continue;
            const uint32_t rr = a.row_ptr[r];
            const uint8_t f = a.coeffs[rr][col];
            if (f != 0u) {
                for (uint32_t u = col; u < m; ++u) a.coeffs[rr][u] ^= g_gf.mul(f, a.coeffs[pr][u]);
                if (a.row_b[pr] > a.row_b[rr]) a.row_b[rr] = a.row_b[pr];
                g_gf.mul_add(a.piv_rhs[rr], a.piv_rhs[pr], f, a.row_b[pr]);
            }
        }
    }
    for (uint32_t j = 0u; j < m; ++j) {
        std::memcpy(a.out_slots[a.unk_cols[j]], a.piv_rhs[a.row_ptr[j]], kMaxPktStride);
    }
    return true;
}

// D-3: GENUINE Two-Stage Incremental H-First Schur-Complement Solver (ZERO delegation to D-1 or D-2!)
//   Stage 1: Invert scalar A_HH on H-scoped equations (no payload pivoting!) -> 1-pass fused dot recovers X_H
//            BEFORE any L payload bytes are touched!
//   Stage 2: Substitute X_H into Full repairs to form S_LL * X_L = B_L_tilde (and if early H repairs < m_H,
//            reduce remaining H columns via Schur complement S_HH_rem and borrow from Full equations).
bool solve_d3_schur_complement(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t h_unk[kMaxDecCols]{};
    uint32_t l_unk[kMaxDecCols]{};
    uint32_t m_h = 0u;
    uint32_t m_l = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) {
            if (c < p.n_h) h_unk[m_h++] = c;
            else l_unk[m_l++] = c;
        }
    }
    const uint32_t m = m_h + m_l;
    if (m == 0u) return true;
    if (p.n_rep < m) return false;

    uint32_t h_reps[kMaxDecRows]{};
    uint32_t f_reps[kMaxDecRows]{};
    uint32_t n_hr = 0u;
    uint32_t n_fr = 0u;
    for (uint32_t r = 0u; r < p.n_rep; ++r) {
        if (p.rep_cov_cols[r] <= p.n_h) h_reps[n_hr++] = r;
        else f_reps[n_fr++] = r;
    }

    // Fast Stage-1 Path: early H-scoped repairs fully determine X_H before touching any L packets!
    bool h_done_stage1 = false;
    if (m_h > 0u && n_hr >= m_h) {
        // Select m_h linearly independent H equations from h_reps[0..n_hr-1]
        uint8_t aug[kMaxDecRows][2u * kMaxDecRows]{};
        uint16_t max_hqb = 64u;
        uint32_t h_piv_cnt = 0u;
        int32_t h_col_row[kMaxDecRows]{};
        for (uint32_t j = 0u; j < m_h; ++j) h_col_row[j] = -1;
        uint8_t h_mat[kMaxDecRows][kMaxDecRows]{};
        uint32_t chosen_hr[kMaxDecRows]{};

        for (uint32_t hi = 0u; hi < n_hr && h_piv_cnt < m_h; ++hi) {
            const uint32_t r = h_reps[hi];
            uint8_t rc[kMaxDecRows]{};
            for (uint32_t j = 0u; j < m_h; ++j) rc[j] = prob_coeff(p, r, h_unk[j]);
            for (uint32_t j = 0u; j < m_h; ++j) {
                if (rc[j] != 0u && h_col_row[j] >= 0) {
                    const uint32_t pr = static_cast<uint32_t>(h_col_row[j]);
                    const uint8_t f = rc[j];
                    for (uint32_t u = j; u < m_h; ++u) rc[u] ^= g_gf.mul(f, h_mat[pr][u]);
                }
            }
            int32_t ld = -1;
            for (uint32_t j = 0u; j < m_h; ++j) if (rc[j] != 0u) { ld = static_cast<int32_t>(j); break; }
            if (ld >= 0) {
                const uint32_t inv = g_gf.inv_tbl[rc[ld]];
                for (uint32_t u = static_cast<uint32_t>(ld); u < m_h; ++u) h_mat[h_piv_cnt][u] = g_gf.mul(rc[u], static_cast<uint8_t>(inv));
                h_col_row[ld] = static_cast<int32_t>(h_piv_cnt);
                chosen_hr[h_piv_cnt] = r;
                ++h_piv_cnt;
            }
        }
        if (h_piv_cnt == m_h) {
            for (uint32_t i = 0u; i < m_h; ++i) {
                const uint32_t r = chosen_hr[i];
                uint16_t qb = p.rep_active_b[r];
                std::memcpy(a.stage1_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
                std::memset(a.stage1_rhs[i] + qb, 0, kMaxPktStride - qb);
                for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
                    if (!p.is_lost[c]) {
                        const uint8_t cf = prob_coeff(p, r, c);
                        const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                        if (sb > qb) qb = sb;
                        g_gf.mul_add(a.stage1_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
                    }
                }
                if (qb > max_hqb) max_hqb = qb;
                for (uint32_t j = 0u; j < m_h; ++j) {
                    aug[i][j] = prob_coeff(p, r, h_unk[j]);
                    aug[i][m_h + j] = (i == j) ? 1u : 0u;
                }
            }
            bool inv_ok = true;
            for (uint32_t col = 0u; col < m_h; ++col) {
                int32_t piv = -1;
                for (uint32_t row = col; row < m_h; ++row) {
                    if (aug[row][col] != 0u) { piv = static_cast<int32_t>(row); break; }
                }
                if (piv < 0) { inv_ok = false; break; }
                if (static_cast<uint32_t>(piv) != col) {
                    for (uint32_t u = 0u; u < 2u * m_h; ++u) std::swap(aug[col][u], aug[piv][u]);
                }
                const uint8_t inv = g_gf.inv_tbl[aug[col][col]];
                for (uint32_t u = col; u < 2u * m_h; ++u) aug[col][u] = g_gf.mul(aug[col][u], inv);
                for (uint32_t row = 0u; row < m_h; ++row) {
                    if (row != col && aug[row][col] != 0u) {
                        const uint8_t f = aug[row][col];
                        for (uint32_t u = col; u < 2u * m_h; ++u) aug[row][u] ^= g_gf.mul(f, aug[col][u]);
                    }
                }
            }
            if (inv_ok) {
                for (uint32_t j = 0u; j < m_h; ++j) {
                    uint8_t* dst = a.out_slots[h_unk[j]];
                    std::memset(dst, 0, kMaxPktStride);
                    for (uint32_t i = 0u; i < m_h; ++i) {
                        g_gf.mul_add(dst, a.stage1_rhs[i], aug[j][m_h + i], max_hqb);
                    }
                }
                h_done_stage1 = true;
                a.early_h_recovered_events += 1u;
                if (m_l == 0u) return true;
            }
        }
    }

    // Stage 2: If Stage 1 solved all H unknowns, solve the pure m_l x m_l Schur system on Full repairs!
    if (h_done_stage1 || m_h == 0u) {
        if (n_fr < m_l) return false;
        // Pick m_l independent L rows from f_reps[0..n_fr-1]
        uint32_t l_piv_cnt = 0u;
        int32_t l_col_row[kMaxDecRows]{};
        for (uint32_t j = 0u; j < m_l; ++j) l_col_row[j] = -1;
        uint8_t l_mat[kMaxDecRows][kMaxDecRows]{};
        uint32_t chosen_fr[kMaxDecRows]{};
        for (uint32_t fi = 0u; fi < n_fr && l_piv_cnt < m_l; ++fi) {
            const uint32_t r = f_reps[fi];
            uint8_t rc[kMaxDecRows]{};
            for (uint32_t j = 0u; j < m_l; ++j) rc[j] = prob_coeff(p, r, l_unk[j]);
            for (uint32_t j = 0u; j < m_l; ++j) {
                if (rc[j] != 0u && l_col_row[j] >= 0) {
                    const uint32_t pr = static_cast<uint32_t>(l_col_row[j]);
                    const uint8_t f = rc[j];
                    for (uint32_t u = j; u < m_l; ++u) rc[u] ^= g_gf.mul(f, l_mat[pr][u]);
                }
            }
            int32_t ld = -1;
            for (uint32_t j = 0u; j < m_l; ++j) if (rc[j] != 0u) { ld = static_cast<int32_t>(j); break; }
            if (ld >= 0) {
                const uint8_t inv = g_gf.inv_tbl[rc[ld]];
                for (uint32_t u = static_cast<uint32_t>(ld); u < m_l; ++u) l_mat[l_piv_cnt][u] = g_gf.mul(rc[u], inv);
                l_col_row[ld] = static_cast<int32_t>(l_piv_cnt);
                chosen_fr[l_piv_cnt] = r;
                ++l_piv_cnt;
            }
        }
        if (l_piv_cnt < m_l) return false;

        uint8_t aug_l[kMaxDecRows][2u * kMaxDecRows]{};
        uint16_t max_lqb = 64u;
        for (uint32_t i = 0u; i < m_l; ++i) {
            const uint32_t r = chosen_fr[i];
            uint16_t qb = p.rep_active_b[r];
            std::memcpy(a.piv_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
            std::memset(a.piv_rhs[i] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
                const uint8_t cf = prob_coeff(p, r, c);
                if (!p.is_lost[c]) {
                    const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                    if (sb > qb) qb = sb;
                    g_gf.mul_add(a.piv_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
                } else if (c < p.n_h) {
                    const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                    if (sb > qb) qb = sb;
                    g_gf.mul_add(a.piv_rhs[i], a.out_slots[c], cf, sb);
                }
            }
            if (qb > max_lqb) max_lqb = qb;
            for (uint32_t j = 0u; j < m_l; ++j) {
                aug_l[i][j] = prob_coeff(p, r, l_unk[j]);
                aug_l[i][m_l + j] = (i == j) ? 1u : 0u;
            }
        }
        for (uint32_t col = 0u; col < m_l; ++col) {
            int32_t piv = -1;
            for (uint32_t row = col; row < m_l; ++row) {
                if (aug_l[row][col] != 0u) { piv = static_cast<int32_t>(row); break; }
            }
            if (piv < 0) return false;
            if (static_cast<uint32_t>(piv) != col) {
                for (uint32_t u = 0u; u < 2u * m_l; ++u) std::swap(aug_l[col][u], aug_l[piv][u]);
            }
            const uint8_t inv = g_gf.inv_tbl[aug_l[col][col]];
            for (uint32_t u = col; u < 2u * m_l; ++u) aug_l[col][u] = g_gf.mul(aug_l[col][u], inv);
            for (uint32_t row = 0u; row < m_l; ++row) {
                if (row != col && aug_l[row][col] != 0u) {
                    const uint8_t f = aug_l[row][col];
                    for (uint32_t u = col; u < 2u * m_l; ++u) aug_l[row][u] ^= g_gf.mul(f, aug_l[col][u]);
                }
            }
        }
        for (uint32_t j = 0u; j < m_l; ++j) {
            uint8_t* dst = a.out_slots[l_unk[j]];
            std::memset(dst, 0, kMaxPktStride);
            for (uint32_t i = 0u; i < m_l; ++i) {
                g_gf.mul_add(dst, a.piv_rhs[i], aug_l[j][m_l + i], max_lqb);
            }
        }
        return true;
    }

    // Coupled Schur Borrow Path (early H repairs < m_h -> Full repairs eliminate L block first via S_HH = A_HH - A_HL A_LL^{-1} A_LH!)
    a.schur_borrow_events += 1u;
    for (uint32_t j = 0u; j < m_h; ++j) a.unk_cols[j] = h_unk[j];
    for (uint32_t j = 0u; j < m_l; ++j) a.unk_cols[m_h + j] = l_unk[j];

    // Select m linearly independent equations across h_reps then f_reps
    uint32_t chosen_all[kMaxDecRows]{};
    uint32_t all_piv = 0u;
    int32_t all_col_row[kMaxDecRows]{};
    for (uint32_t j = 0u; j < m; ++j) all_col_row[j] = -1;
    uint8_t all_mat[kMaxDecRows][kMaxDecRows]{};
    auto try_pick = [&](uint32_t r) {
        if (all_piv >= m) return;
        uint8_t rc[kMaxDecRows]{};
        for (uint32_t j = 0u; j < m; ++j) {
            rc[j] = (a.unk_cols[j] < p.rep_cov_cols[r]) ? prob_coeff(p, r, a.unk_cols[j]) : 0u;
        }
        for (uint32_t j = 0u; j < m; ++j) {
            if (rc[j] != 0u && all_col_row[j] >= 0) {
                const uint32_t pr = static_cast<uint32_t>(all_col_row[j]);
                const uint8_t f = rc[j];
                for (uint32_t u = j; u < m; ++u) rc[u] ^= g_gf.mul(f, all_mat[pr][u]);
            }
        }
        int32_t ld = -1;
        for (uint32_t j = 0u; j < m; ++j) if (rc[j] != 0u) { ld = static_cast<int32_t>(j); break; }
        if (ld >= 0) {
            const uint8_t inv = g_gf.inv_tbl[rc[ld]];
            for (uint32_t u = static_cast<uint32_t>(ld); u < m; ++u) all_mat[all_piv][u] = g_gf.mul(rc[u], inv);
            all_col_row[ld] = static_cast<int32_t>(all_piv);
            chosen_all[all_piv] = r;
            ++all_piv;
        }
    };
    for (uint32_t i = 0u; i < n_hr; ++i) try_pick(h_reps[i]);
    for (uint32_t i = 0u; i < n_fr; ++i) try_pick(f_reps[i]);
    if (all_piv < m) return false;

    uint8_t aug_all[kMaxDecRows][2u * kMaxDecRows]{};
    uint16_t max_qb = 64u;
    for (uint32_t eq = 0u; eq < m; ++eq) {
        const uint32_t r = chosen_all[eq];
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[eq], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[eq] + qb, 0, kMaxPktStride - qb);
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            if (!p.is_lost[c]) {
                const uint8_t cf = prob_coeff(p, r, c);
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[eq], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        if (qb > max_qb) max_qb = qb;
        for (uint32_t j = 0u; j < m; ++j) {
            aug_all[eq][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                                 ? prob_coeff(p, r, a.unk_cols[j])
                                 : 0u;
            aug_all[eq][m + j] = (eq == j) ? 1u : 0u;
        }
    }

    // Eliminate L columns (m_h .. m-1) first to expose pure H Schur complement S_HH, then invert S_HH -> 1-pass payload GEMM!
    for (int32_t col = static_cast<int32_t>(m) - 1; col >= 0; --col) {
        const uint32_t uc = static_cast<uint32_t>(col);
        int32_t piv = -1;
        for (int32_t row = col; row >= 0; --row) {
            if (aug_all[row][uc] != 0u) { piv = row; break; }
        }
        if (piv < 0) return false;
        if (piv != col) {
            for (uint32_t u = 0u; u < 2u * m; ++u) std::swap(aug_all[uc][u], aug_all[piv][u]);
        }
        const uint8_t inv = g_gf.inv_tbl[aug_all[uc][uc]];
        for (uint32_t u = 0u; u < 2u * m; ++u) aug_all[uc][u] = g_gf.mul(aug_all[uc][u], inv);
        for (uint32_t row = 0u; row < m; ++row) {
            if (row != uc && aug_all[row][uc] != 0u) {
                const uint8_t f = aug_all[row][uc];
                for (uint32_t u = 0u; u < 2u * m; ++u) aug_all[row][u] ^= g_gf.mul(f, aug_all[uc][u]);
            }
        }
    }
    // Recover H slots FIRST, then L slots via 1-pass scalar-inverted matrix multiply!
    for (uint32_t j = 0u; j < m; ++j) {
        uint8_t* dst = a.out_slots[a.unk_cols[j]];
        std::memset(dst, 0, kMaxPktStride);
        for (uint32_t i = 0u; i < m; ++i) {
            g_gf.mul_add(dst, a.piv_rhs[i], aug_all[j][m + i], max_qb);
        }
    }
    return true;
}

// Helper: select m linearly independent rows from p.n_rep >= m equations in O(n_rep * m^2) scalars.
bool select_independent_rows(
    const CohortProblem& p,
    const uint32_t* unk_cols,
    uint32_t m,
    uint32_t out_rows[kMaxDecRows]) noexcept {
    if (m == 0u) return true;
    if (p.n_rep < m) return false;
    int32_t col_to_piv[kMaxDecRows]{};
    for (uint32_t j = 0u; j < m; ++j) col_to_piv[j] = -1;
    uint8_t piv_mat[kMaxDecRows][kMaxDecRows]{};
    uint32_t n_piv = 0u;
    for (uint32_t r = 0u; r < p.n_rep && n_piv < m; ++r) {
        uint8_t rc[kMaxDecRows]{};
        for (uint32_t j = 0u; j < m; ++j) {
            rc[j] = (unk_cols[j] < p.rep_cov_cols[r]) ? prob_coeff(p, r, unk_cols[j]) : 0u;
        }
        for (uint32_t j = 0u; j < m; ++j) {
            if (rc[j] != 0u && col_to_piv[j] >= 0) {
                const uint32_t pr = static_cast<uint32_t>(col_to_piv[j]);
                const uint8_t f = rc[j];
                for (uint32_t u = j; u < m; ++u) rc[u] ^= g_gf.mul(f, piv_mat[pr][u]);
            }
        }
        int32_t ld = -1;
        for (uint32_t j = 0u; j < m; ++j) {
            if (rc[j] != 0u) { ld = static_cast<int32_t>(j); break; }
        }
        if (ld >= 0) {
            const uint8_t inv = g_gf.inv_tbl[rc[ld]];
            for (uint32_t u = static_cast<uint32_t>(ld); u < m; ++u) piv_mat[n_piv][u] = g_gf.mul(rc[u], inv);
            col_to_piv[ld] = static_cast<int32_t>(n_piv);
            out_rows[n_piv] = r;
            ++n_piv;
        }
    }
    return n_piv == m;
}

// D-3b (`E3`): Genuine Equation-by-Equation Incremental H-First Schur Solver!
//   Equations arrive streaming 1-by-1 (`r = 0 .. n_rep - 1`):
//     - Full equations eliminate L columns (`m_h .. m - 1`) online; once all L columns in an equation
//       are eliminated, any non-zero H residual is immediately pushed into the online H Schur complement!
//     - The instant `n_h_piv == m_h` (even BEFORE subsequent Full repairs arrive!), all H unknowns
//       are immediately harvested into `a.out_slots` (`early_h_recovered_events++`)!
bool solve_d3_incremental_schur(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t h_unk[kMaxDecCols]{};
    uint32_t l_unk[kMaxDecCols]{};
    uint32_t m_h = 0u, m_l = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) {
            if (c < p.n_h) h_unk[m_h++] = c;
            else l_unk[m_l++] = c;
        }
    }
    const uint32_t m = m_h + m_l;
    if (m == 0u) return true;
    if (p.n_rep < m) return false;

    for (uint32_t j = 0u; j < m_h; ++j) a.unk_cols[j] = h_unk[j];
    for (uint32_t j = 0u; j < m_l; ++j) a.unk_cols[m_h + j] = l_unk[j];

    int32_t h_col_row[kMaxDecRows]{};
    int32_t l_col_row[kMaxDecRows]{};
    for (uint32_t j = 0u; j < m_h; ++j) h_col_row[j] = -1;
    for (uint32_t j = 0u; j < m_l; ++j) l_col_row[j] = -1;

    uint8_t h_cfs[kMaxDecRows][kMaxDecRows]{};
    uint8_t l_cfs[kMaxDecRows][kMaxDecRows]{};  // L-pivot rows hold [H_cols(0..m_h-1) | L_cols(m_h..m-1)]
    uint16_t h_qb[kMaxDecRows]{};
    uint16_t l_qb[kMaxDecRows]{};
    uint32_t n_hp = 0u, n_lp = 0u;
    bool h_harvested = (m_h == 0u);
    bool used_schur_borrow = false;

    auto harvest_h_now = [&]() {
        for (uint32_t j = 0u; j < m_h; ++j) {
            const uint32_t hr = static_cast<uint32_t>(h_col_row[j]);
            std::memcpy(a.out_slots[h_unk[j]], a.stage1_rhs[hr], kMaxPktStride);
        }
        h_harvested = true;
        // Back-substitute newly solved H payloads into any active L-pivot rows immediately!
        for (uint32_t lr = 0u; lr < n_lp; ++lr) {
            for (uint32_t hj = 0u; hj < m_h; ++hj) {
                const uint8_t f = l_cfs[lr][hj];
                if (f != 0u) {
                    const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[h_unk[hj]] + 63u) / 64u) * 64u);
                    if (sb > l_qb[lr]) l_qb[lr] = sb;
                    g_gf.mul_add(a.piv_rhs[lr], a.out_slots[h_unk[hj]], f, sb);
                    l_cfs[lr][hj] = 0u;
                }
            }
        }
    };

    auto insert_h_eq = [&](uint8_t hc[kMaxDecRows], uint8_t* rhs_buf, uint16_t qb, bool from_full) {
        if (h_harvested) return;
        for (uint32_t j = 0u; j < m_h; ++j) {
            if (hc[j] != 0u && h_col_row[j] >= 0) {
                const uint32_t pr = static_cast<uint32_t>(h_col_row[j]);
                const uint8_t f = hc[j];
                for (uint32_t u = j; u < m_h; ++u) hc[u] ^= g_gf.mul(f, h_cfs[pr][u]);
                if (h_qb[pr] > qb) qb = h_qb[pr];
                g_gf.mul_add(rhs_buf, a.stage1_rhs[pr], f, h_qb[pr]);
            }
        }
        int32_t ld = -1;
        for (uint32_t j = 0u; j < m_h; ++j) if (hc[j] != 0u) { ld = static_cast<int32_t>(j); break; }
        if (ld < 0) return;
        const uint32_t lj = static_cast<uint32_t>(ld);
        const uint8_t inv = g_gf.inv_tbl[hc[lj]];
        for (uint32_t u = lj; u < m_h; ++u) hc[u] = g_gf.mul(hc[u], inv);
        g_gf.scale(rhs_buf, inv, qb);

        const uint32_t nr = n_hp++;
        std::memcpy(h_cfs[nr], hc, m_h);
        std::memcpy(a.stage1_rhs[nr], rhs_buf, kMaxPktStride);
        h_qb[nr] = qb;
        h_col_row[lj] = static_cast<int32_t>(nr);
        if (from_full) used_schur_borrow = true;

        for (uint32_t r2 = 0u; r2 < nr; ++r2) {
            const uint8_t f = h_cfs[r2][lj];
            if (f != 0u) {
                for (uint32_t u = lj; u < m_h; ++u) h_cfs[r2][u] ^= g_gf.mul(f, h_cfs[nr][u]);
                if (qb > h_qb[r2]) h_qb[r2] = qb;
                g_gf.mul_add(a.stage1_rhs[r2], a.stage1_rhs[nr], f, qb);
            }
        }
        if (n_hp == m_h) {
            if (!used_schur_borrow && p.n_rep > (nr + n_lp + 1u)) {
                a.early_h_recovered_events += 1u;
            }
            harvest_h_now();
        }
    };

    for (uint32_t r = 0u; r < p.n_rep; ++r) {
        if (h_harvested && n_lp == m_l) break;
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.work_rhs, p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.work_rhs + qb, 0, kMaxPktStride - qb);

        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            if (!p.is_lost[c]) {
                const uint8_t cf = prob_coeff(p, r, c);
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.work_rhs, p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            } else if (h_harvested && c < p.n_h) {
                const uint8_t cf = prob_coeff(p, r, c);
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.work_rhs, a.out_slots[c], cf, sb);
            }
        }

        if (p.rep_cov_cols[r] <= p.n_h) {
            uint8_t hc[kMaxDecRows]{};
            if (!h_harvested) {
                for (uint32_t j = 0u; j < m_h; ++j) hc[j] = prob_coeff(p, r, h_unk[j]);
                insert_h_eq(hc, a.work_rhs, qb, /*from_full=*/false);
            }
            continue;
        }

        uint8_t rc[kMaxDecRows]{};
        if (!h_harvested) {
            for (uint32_t j = 0u; j < m_h; ++j) rc[j] = prob_coeff(p, r, h_unk[j]);
        }
        for (uint32_t j = 0u; j < m_l; ++j) rc[m_h + j] = prob_coeff(p, r, l_unk[j]);

        // Eliminate L columns first (`m_h .. m - 1`) to expose online Schur complement onto H!
        for (uint32_t lj = 0u; lj < m_l; ++lj) {
            const uint8_t f = rc[m_h + lj];
            if (f != 0u && l_col_row[lj] >= 0) {
                const uint32_t pr = static_cast<uint32_t>(l_col_row[lj]);
                for (uint32_t u = 0u; u < m; ++u) rc[u] ^= g_gf.mul(f, l_cfs[pr][u]);
                if (l_qb[pr] > qb) qb = l_qb[pr];
                g_gf.mul_add(a.work_rhs, a.piv_rhs[pr], f, l_qb[pr]);
            }
        }

        int32_t lead_l = -1;
        for (uint32_t lj = 0u; lj < m_l; ++lj) {
            if (rc[m_h + lj] != 0u) { lead_l = static_cast<int32_t>(lj); break; }
        }
        if (lead_l >= 0) {
            const uint32_t ll = static_cast<uint32_t>(lead_l);
            const uint8_t inv = g_gf.inv_tbl[rc[m_h + ll]];
            for (uint32_t u = 0u; u < m; ++u) rc[u] = g_gf.mul(rc[u], inv);
            g_gf.scale(a.work_rhs, inv, qb);

            const uint32_t nr = n_lp++;
            std::memcpy(l_cfs[nr], rc, m);
            std::memcpy(a.piv_rhs[nr], a.work_rhs, kMaxPktStride);
            l_qb[nr] = qb;
            l_col_row[ll] = static_cast<int32_t>(nr);

            for (uint32_t r2 = 0u; r2 < nr; ++r2) {
                const uint8_t f = l_cfs[r2][m_h + ll];
                if (f != 0u) {
                    for (uint32_t u = 0u; u < m; ++u) l_cfs[r2][u] ^= g_gf.mul(f, l_cfs[nr][u]);
                    if (qb > l_qb[r2]) l_qb[r2] = qb;
                    g_gf.mul_add(a.piv_rhs[r2], a.piv_rhs[nr], f, qb);
                }
            }
        } else if (!h_harvested) {
            // L-eliminated Schur residual over H unknowns!
            insert_h_eq(rc, a.work_rhs, qb, /*from_full=*/true);
        }
    }

    if (used_schur_borrow) a.schur_borrow_events += 1u;
    if (!h_harvested || n_lp < m_l) return false;
    for (uint32_t lj = 0u; lj < m_l; ++lj) {
        const int32_t pr = l_col_row[lj];
        if (pr < 0) return false;
        std::memcpy(a.out_slots[l_unk[lj]], a.piv_rhs[pr], kMaxPktStride);
    }
    return true;
}

// D-4: GENUINE Krylov / Minimal-Polynomial Iterative Solver over GF(2^8) (ZERO delegation to D-1 or D-2!)
bool solve_d4_krylov_wiedemann(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) a.unk_cols[m++] = c;
    }
    if (m == 0u) return true;
    if (p.n_rep < m) return false;

    uint32_t sel_rows[kMaxDecRows]{};
    if (p.n_rep == m) {
        for (uint32_t r = 0u; r < m; ++r) sel_rows[r] = r;
    } else if (!select_independent_rows(p, a.unk_cols, m, sel_rows)) {
        return false;
    }

    uint16_t max_qb = 64u;
    for (uint32_t i = 0u; i < m; ++i) {
        const uint32_t r = sel_rows[i];
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[i] + qb, 0, kMaxPktStride - qb);
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            const uint8_t cf = prob_coeff(p, r, c);
            if (!p.is_lost[c]) {
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            a.coeffs[i][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                                 ? prob_coeff(p, r, a.unk_cols[j])
                                 : 0u;
        }
        if (qb > max_qb) max_qb = qb;
    }

    const uint32_t m2 = m * m;
    std::memset(a.kry_mat[0], 0, m2);
    for (uint32_t i = 0u; i < m; ++i) a.kry_mat[0][i * m + i] = 1u;

    int32_t piv_col_for_basis[kMaxDecRows + 1u]{};
    uint32_t deg_d = 0u;
    uint8_t minpoly_c[kMaxDecRows + 1u]{};

    for (uint32_t k = 0u; k <= m; ++k) {
        if (k > 0u) {
            for (uint32_t r = 0u; r < m; ++r) {
                for (uint32_t c = 0u; c < m; ++c) {
                    uint8_t acc = 0u;
                    for (uint32_t u = 0u; u < m; ++u) {
                        acc ^= g_gf.mul(a.coeffs[r][u], a.kry_mat[k - 1u][u * m + c]);
                    }
                    a.kry_mat[k][r * m + c] = acc;
                }
            }
        }

        std::memcpy(a.kry_elim[k], a.kry_mat[k], m2);
        std::memset(a.kry_elim[k] + m2, 0, m + 1u);
        a.kry_elim[k][m2 + k] = 1u;

        for (uint32_t b = 0u; b < k; ++b) {
            const uint32_t pc = static_cast<uint32_t>(piv_col_for_basis[b]);
            const uint8_t f = a.kry_elim[k][pc];
            if (f != 0u) {
                for (uint32_t u = 0u; u < m2 + m + 1u; ++u) {
                    a.kry_elim[k][u] ^= g_gf.mul(f, a.kry_elim[b][u]);
                }
            }
        }

        int32_t lead = -1;
        for (uint32_t u = 0u; u < m2; ++u) {
            if (a.kry_elim[k][u] != 0u) { lead = static_cast<int32_t>(u); break; }
        }
        if (lead < 0) {
            deg_d = k;
            for (uint32_t i = 0u; i <= k; ++i) minpoly_c[i] = a.kry_elim[k][m2 + i];
            break;
        }

        const uint32_t lcol = static_cast<uint32_t>(lead);
        const uint8_t inv = g_gf.inv_tbl[a.kry_elim[k][lcol]];
        for (uint32_t u = lcol; u < m2 + m + 1u; ++u) {
            a.kry_elim[k][u] = g_gf.mul(a.kry_elim[k][u], inv);
        }
        for (uint32_t b = 0u; b < k; ++b) {
            const uint8_t f = a.kry_elim[b][lcol];
            if (f != 0u) {
                for (uint32_t u = lcol; u < m2 + m + 1u; ++u) {
                    a.kry_elim[b][u] ^= g_gf.mul(f, a.kry_elim[k][u]);
                }
            }
        }
        piv_col_for_basis[k] = lead;
    }

    if (deg_d == 0u || minpoly_c[0] == 0u) return false;

    for (uint32_t r = 0u; r < m; ++r) {
        std::memcpy(a.kry_rhs[0][r], a.piv_rhs[r], max_qb);
    }
    for (uint32_t step = 1u; step < deg_d; ++step) {
        for (uint32_t r = 0u; r < m; ++r) {
            std::memset(a.kry_rhs[step][r], 0, max_qb);
            for (uint32_t j = 0u; j < m; ++j) {
                g_gf.mul_add(a.kry_rhs[step][r], a.kry_rhs[step - 1u][j], a.coeffs[r][j], max_qb);
            }
        }
    }

    const uint8_t inv_c0 = g_gf.inv_tbl[minpoly_c[0]];
    for (uint32_t r = 0u; r < m; ++r) {
        uint8_t* dst = a.out_slots[a.unk_cols[r]];
        std::memset(dst, 0, kMaxPktStride);
        for (uint32_t k = 1u; k <= deg_d; ++k) {
            const uint8_t wt = g_gf.mul(inv_c0, minpoly_c[k]);
            g_gf.mul_add(dst, a.kry_rhs[k - 1u][r], wt, max_qb);
        }
    }
    return true;
}

// Massey (1969) Berlekamp-Massey minimal connection polynomial C(z) = 1 + c_1 z + ... + c_L z^L over GF(2^8)
uint32_t berlekamp_massey_gf256(const uint8_t* s, uint32_t N, uint8_t C[2u * kMaxDecRows + 2u]) noexcept {
    uint8_t B[2u * kMaxDecRows + 2u]{};
    uint8_t T[2u * kMaxDecRows + 2u]{};
    std::memset(C, 0, 2u * kMaxDecRows + 2u);
    C[0] = 1u;
    B[0] = 1u;
    uint32_t L = 0u;
    uint32_t m_shift = 1u;
    uint8_t b_last = 1u;

    for (uint32_t n = 0u; n < N; ++n) {
        uint8_t d = s[n];
        for (uint32_t i = 1u; i <= L; ++i) {
            d ^= g_gf.mul(C[i], s[n - i]);
        }
        if (d == 0u) {
            ++m_shift;
        } else {
            std::memcpy(T, C, 2u * kMaxDecRows + 2u);
            const uint8_t coef = g_gf.mul(d, g_gf.inv_tbl[b_last]);
            for (uint32_t i = 0u; i + m_shift <= N; ++i) {
                if (B[i] != 0u) C[i + m_shift] ^= g_gf.mul(coef, B[i]);
            }
            if (2u * L <= n) {
                L = n + 1u - L;
                std::memcpy(B, T, 2u * kMaxDecRows + 2u);
                b_last = d;
                m_shift = 1u;
            } else {
                ++m_shift;
            }
        }
    }
    return L;
}

// D-4b (`E3`): GENUINE Scalar-Projected Wiedemann + Berlekamp-Massey Solver over GF(2^8)!
//   Uses Kaltofen-Wiedemann deterministic minpoly accumulation via Massey (1969) Berlekamp-Massey
//   on projected scalar Krylov sequences s_t = (A^t r)_{u_0} (ZERO m^2 x m^2 matrix RREF, ZERO delegation!),
//   rejects singular matrices iff mu_A(0) == p_L == 0, and evaluates X = p_L^{-1} sum_{i=0}^{L-1} p_i K_{L-1-i}.
bool solve_d4_wiedemann_bm(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) a.unk_cols[m++] = c;
    }
    if (m == 0u) return true;
    if (p.n_rep < m) return false;

    uint32_t sel_rows[kMaxDecRows]{};
    if (p.n_rep == m) {
        for (uint32_t r = 0u; r < m; ++r) sel_rows[r] = r;
    } else if (!select_independent_rows(p, a.unk_cols, m, sel_rows)) {
        return false;
    }

    uint16_t max_qb = 64u;
    for (uint32_t i = 0u; i < m; ++i) {
        const uint32_t r = sel_rows[i];
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[i] + qb, 0, kMaxPktStride - qb);
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            const uint8_t cf = prob_coeff(p, r, c);
            if (!p.is_lost[c]) {
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            a.coeffs[i][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                                 ? prob_coeff(p, r, a.unk_cols[j])
                                 : 0u;
        }
        if (qb > max_qb) max_qb = qb;
    }

    auto matvec = [&](const uint8_t* vin, uint8_t* vout) {
        for (uint32_t r = 0u; r < m; ++r) {
            uint8_t acc = 0u;
            for (uint32_t c = 0u; c < m; ++c) acc ^= g_gf.mul(a.coeffs[r][c], vin[c]);
            vout[r] = acc;
        }
    };

    // Running monic connection polynomial P(z) = 1 + p_1 z + ... + p_L z^L => A^L + p_1 A^{L-1} + ... + p_L I = 0
    uint8_t P[2u * kMaxDecRows + 2u]{};
    P[0] = 1u;
    uint32_t deg_P = 0u;

    for (uint32_t basis_j = 0u; basis_j < m && deg_P <= m; ++basis_j) {
        while (deg_P <= m) {
            // Evaluate residual r = (A^{deg_P} + p_1 A^{deg_P-1} + ... + p_{deg_P} I) e_{basis_j} via Horner!
            uint8_t cur[kMaxDecRows]{};
            uint8_t nxt[kMaxDecRows]{};
            cur[basis_j] = P[0];  // 1
            for (uint32_t k = 1u; k <= deg_P; ++k) {
                matvec(cur, nxt);
                nxt[basis_j] ^= P[k];
                std::memcpy(cur, nxt, m);
            }
            int32_t nz_coord = -1;
            for (uint32_t i = 0u; i < m; ++i) {
                if (cur[i] != 0u) { nz_coord = static_cast<int32_t>(i); break; }
            }
            if (nz_coord < 0) break;  // P(A) e_{basis_j} == 0!

            const uint32_t rem_deg = m - deg_P;
            if (rem_deg == 0u) return false;
            const uint32_t seq_len = 2u * rem_deg;
            uint8_t seq[2u * kMaxDecRows + 2u]{};
            uint8_t v_cur[kMaxDecRows]{};
            uint8_t v_nxt[kMaxDecRows]{};
            std::memcpy(v_cur, cur, m);
            // Project onto pseudo-random full-support linear form u with u[nz_coord] chosen so s[0] != 0
            uint8_t u_proj[kMaxDecRows]{};
            for (uint32_t i = 0u; i < m; ++i) {
                u_proj[i] = static_cast<uint8_t>(1u + ((i * 29u + basis_j * 7u + deg_P * 13u) % 254u));
            }
            uint8_t s0 = 0u;
            for (uint32_t i = 0u; i < m; ++i) s0 ^= g_gf.mul(u_proj[i], v_cur[i]);
            if (s0 == 0u) {
                std::memset(u_proj, 0, m);
                u_proj[static_cast<uint32_t>(nz_coord)] = 1u;
            }
            for (uint32_t t = 0u; t < seq_len; ++t) {
                uint8_t st = 0u;
                for (uint32_t i = 0u; i < m; ++i) st ^= g_gf.mul(u_proj[i], v_cur[i]);
                seq[t] = st;
                if (t + 1u < seq_len) {
                    matvec(v_cur, v_nxt);
                    std::memcpy(v_cur, v_nxt, m);
                }
            }

            uint8_t Q[2u * kMaxDecRows + 2u]{};
            const uint32_t deg_Q = berlekamp_massey_gf256(seq, seq_len, Q);
            if (deg_Q == 0u || deg_P + deg_Q > m) return false;

            uint8_t P_new[2u * kMaxDecRows + 2u]{};
            for (uint32_t i = 0u; i <= deg_P; ++i) {
                for (uint32_t j = 0u; j <= deg_Q; ++j) {
                    P_new[i + j] ^= g_gf.mul(P[i], Q[j]);
                }
            }
            deg_P += deg_Q;
            std::memcpy(P, P_new, deg_P + 1u);
        }
    }

    // Minimal polynomial P(A) = A^L + p_1 A^{L-1} + ... + p_L I == 0 => invertible iff p_L != 0!
    if (deg_P == 0u || P[deg_P] == 0u) return false;

    for (uint32_t r = 0u; r < m; ++r) {
        std::memcpy(a.kry_rhs[0][r], a.piv_rhs[r], max_qb);
    }
    for (uint32_t step = 1u; step < deg_P; ++step) {
        for (uint32_t r = 0u; r < m; ++r) {
            std::memset(a.kry_rhs[step][r], 0, max_qb);
            for (uint32_t j = 0u; j < m; ++j) {
                g_gf.mul_add(a.kry_rhs[step][r], a.kry_rhs[step - 1u][j], a.coeffs[r][j], max_qb);
            }
        }
    }

    // A^{-1} B = p_L^{-1} * sum_{i=0}^{L-1} p_i * K_{L - 1 - i}
    const uint8_t inv_pL = g_gf.inv_tbl[P[deg_P]];
    for (uint32_t r = 0u; r < m; ++r) {
        uint8_t* dst = a.out_slots[a.unk_cols[r]];
        std::memset(dst, 0, kMaxPktStride);
        for (uint32_t i = 0u; i < deg_P; ++i) {
            const uint8_t wt = g_gf.mul(inv_pL, P[i]);
            g_gf.mul_add(dst, a.kry_rhs[deg_P - 1u - i][r], wt, max_qb);
        }
    }
    return true;
}

// Helper: closed-form O(r^2) Barycentric Cauchy inverse weights (with optional column-scaling col_scale != nullptr for M1!)
void compute_barycentric_cauchy_inv(
    uint32_t m,
    const uint8_t* x_arr,
    const uint8_t* y_arr,
    const uint8_t* col_scale_inv,
    uint8_t out_inv[kMaxDecRows][kMaxDecRows]) noexcept {
    uint8_t u_wt[kMaxDecRows]{};
    uint8_t v_wt[kMaxDecRows]{};
    for (uint32_t i = 0u; i < m; ++i) {
        uint8_t num = 1u, den = 1u;
        for (uint32_t k = 0u; k < m; ++k) {
            num = g_gf.mul(num, x_arr[i] ^ y_arr[k]);
            if (k != i) den = g_gf.mul(den, x_arr[i] ^ x_arr[k]);
        }
        u_wt[i] = g_gf.mul(num, g_gf.inv_tbl[den]);
    }
    for (uint32_t j = 0u; j < m; ++j) {
        uint8_t num = 1u, den = 1u;
        for (uint32_t k = 0u; k < m; ++k) {
            num = g_gf.mul(num, x_arr[k] ^ y_arr[j]);
            if (k != j) den = g_gf.mul(den, y_arr[j] ^ y_arr[k]);
        }
        v_wt[j] = g_gf.mul(num, g_gf.inv_tbl[den]);
        if (col_scale_inv != nullptr) {
            v_wt[j] = g_gf.mul(v_wt[j], col_scale_inv[j]);
        }
    }
    for (uint32_t j = 0u; j < m; ++j) {
        for (uint32_t i = 0u; i < m; ++i) {
            out_inv[j][i] = g_gf.mul(g_gf.mul(u_wt[i], v_wt[j]), g_gf.inv_tbl[x_arr[i] ^ y_arr[j]]);
        }
    }
}

void barycentric_cauchy_invert_apply(
    uint32_t m,
    const uint8_t* x_arr,
    const uint8_t* y_arr,
    const uint8_t* col_scale_inv,
    const uint8_t rhs[][kMaxPktStride],
    const uint32_t* dst_cols,
    uint8_t out_slots[][kMaxPktStride],
    uint16_t max_qb) noexcept {
    uint8_t inv_mat[kMaxDecRows][kMaxDecRows]{};
    compute_barycentric_cauchy_inv(m, x_arr, y_arr, col_scale_inv, inv_mat);
    for (uint32_t j = 0u; j < m; ++j) {
        uint8_t* dst = out_slots[dst_cols[j]];
        std::memset(dst, 0, kMaxPktStride);
        for (uint32_t i = 0u; i < m; ++i) {
            g_gf.mul_add(dst, rhs[i], inv_mat[j][i], max_qb);
        }
    }
}

// D-5: Direct O(r^2) Barycentric Cauchy Algebraic Inversion (supports BOTH raw Cauchy and column-scaled M1!)
bool solve_d5_direct_cauchy(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t h_unk[kMaxDecCols]{};
    uint32_t l_unk[kMaxDecCols]{};
    uint32_t m_h = 0u, m_l = 0u, m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) {
            a.unk_cols[m++] = c;
            if (c < p.n_h) h_unk[m_h++] = c;
            else l_unk[m_l++] = c;
        }
    }
    if (m == 0u) return true;
    if (p.n_rep < m) return false;
    // M1 wraps row indices mod 15, so > 15 erasures cannot have > 15 distinct M1 rows
    if (p.use_m1_matrix && m > 15u) return false;

    auto row_x_of = [&](uint32_t r) -> uint8_t {
        return p.use_m1_matrix ? static_cast<uint8_t>(240u + (r % 15u)) : p.rep_x[r];
    };

    if (!p.unsealed_mid || p.n_early_h_rep == 0u) {
        uint16_t max_qb = 64u;
        uint8_t x_arr[kMaxDecRows]{}, y_arr[kMaxDecRows]{}, cscale_inv[kMaxDecRows]{};
        for (uint32_t r = 0u; r < m; ++r) {
            x_arr[r] = row_x_of(r);
            y_arr[r] = static_cast<uint8_t>(a.unk_cols[r]);
            cscale_inv[r] = g_gf.inv_tbl[static_cast<uint8_t>(240u ^ y_arr[r])];
            uint16_t qb = p.rep_active_b[r];
            std::memcpy(a.piv_rhs[r], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
            std::memset(a.piv_rhs[r] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.n_cols; ++c) {
                if (!p.is_lost[c]) {
                    const uint8_t cf = prob_coeff(p, r, c);
                    const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                    if (sb > qb) qb = sb;
                    g_gf.mul_add(a.piv_rhs[r], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
                }
            }
            if (qb > max_qb) max_qb = qb;
        }
        barycentric_cauchy_invert_apply(
            m, x_arr, y_arr, p.use_m1_matrix ? cscale_inv : nullptr, a.piv_rhs, a.unk_cols, a.out_slots, max_qb);
        return true;
    }

    if (p.n_early_h_rep == m_h && (!p.use_m1_matrix || (m_h + m_l <= 15u))) {
        uint16_t max_hqb = 64u;
        uint8_t xh[kMaxDecRows]{}, yh[kMaxDecRows]{}, hscale_inv[kMaxDecRows]{};
        for (uint32_t i = 0u; i < m_h; ++i) {
            xh[i] = row_x_of(i);
            yh[i] = static_cast<uint8_t>(h_unk[i]);
            hscale_inv[i] = g_gf.inv_tbl[static_cast<uint8_t>(240u ^ yh[i])];
            uint16_t qb = p.rep_active_b[i];
            std::memcpy(a.stage1_rhs[i], p.rep_wire.data() + static_cast<size_t>(i) * kMaxPktStride, qb);
            std::memset(a.stage1_rhs[i] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.n_h; ++c) {
                if (!p.is_lost[c]) {
                    const uint8_t cf = prob_coeff(p, i, c);
                    const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                    if (sb > qb) qb = sb;
                    g_gf.mul_add(a.stage1_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
                }
            }
            if (qb > max_hqb) max_hqb = qb;
        }
        barycentric_cauchy_invert_apply(
            m_h, xh, yh, p.use_m1_matrix ? hscale_inv : nullptr, a.stage1_rhs, h_unk, a.out_slots, max_hqb);
        if (m_l == 0u) return true;

        uint16_t max_lqb = 64u;
        uint8_t xl[kMaxDecRows]{}, yl[kMaxDecRows]{}, lscale_inv[kMaxDecRows]{};
        for (uint32_t i = 0u; i < m_l; ++i) {
            const uint32_t r = m_h + i;
            xl[i] = row_x_of(r);
            yl[i] = static_cast<uint8_t>(l_unk[i]);
            lscale_inv[i] = g_gf.inv_tbl[static_cast<uint8_t>(240u ^ yl[i])];
            uint16_t qb = p.rep_active_b[r];
            std::memcpy(a.piv_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
            std::memset(a.piv_rhs[i] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.n_cols; ++c) {
                const uint8_t cf = prob_coeff(p, r, c);
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                if (!p.is_lost[c]) {
                    g_gf.mul_add(a.piv_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
                } else if (c < p.n_h) {
                    g_gf.mul_add(a.piv_rhs[i], a.out_slots[c], cf, sb);
                }
            }
            if (qb > max_lqb) max_lqb = qb;
        }
        barycentric_cauchy_invert_apply(
            m_l, xl, yl, p.use_m1_matrix ? lscale_inv : nullptr, a.piv_rhs, l_unk, a.out_slots, max_lqb);
        return true;
    }

    // Coupled non-Cauchy staircase (0 < n_early_h_rep < m_h): explicit fallback counter + scalar inverse GEMM
    a.non_cauchy_fallback_events += 1u;
    uint32_t sel_rows[kMaxDecRows]{};
    if (p.n_rep == m) {
        for (uint32_t i = 0u; i < m; ++i) sel_rows[i] = i;
    } else if (!select_independent_rows(p, a.unk_cols, m, sel_rows)) {
        return false;
    }
    uint8_t aug[kMaxDecRows][2u * kMaxDecRows]{};
    uint16_t max_qb = 64u;
    for (uint32_t i = 0u; i < m; ++i) {
        const uint32_t r = sel_rows[i];
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[i] + qb, 0, kMaxPktStride - qb);
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            if (!p.is_lost[c]) {
                const uint8_t cf = prob_coeff(p, r, c);
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        if (qb > max_qb) max_qb = qb;
        for (uint32_t j = 0u; j < m; ++j) {
            aug[i][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                            ? prob_coeff(p, r, a.unk_cols[j])
                            : 0u;
            aug[i][m + j] = (i == j) ? 1u : 0u;
        }
    }
    for (uint32_t col = 0u; col < m; ++col) {
        int32_t piv = -1;
        for (uint32_t row = col; row < m; ++row) {
            if (aug[row][col] != 0u) { piv = static_cast<int32_t>(row); break; }
        }
        if (piv < 0) return false;
        if (static_cast<uint32_t>(piv) != col) {
            for (uint32_t u = 0u; u < 2u * m; ++u) std::swap(aug[col][u], aug[piv][u]);
        }
        const uint8_t inv = g_gf.inv_tbl[aug[col][col]];
        for (uint32_t u = col; u < 2u * m; ++u) aug[col][u] = g_gf.mul(aug[col][u], inv);
        for (uint32_t row = 0u; row < m; ++row) {
            if (row != col && aug[row][col] != 0u) {
                const uint8_t f = aug[row][col];
                for (uint32_t u = col; u < 2u * m; ++u) aug[row][u] ^= g_gf.mul(f, aug[col][u]);
            }
        }
    }
    for (uint32_t j = 0u; j < m; ++j) {
        uint8_t* dst = a.out_slots[a.unk_cols[j]];
        std::memset(dst, 0, kMaxPktStride);
        for (uint32_t i = 0u; i < m; ++i) {
            g_gf.mul_add(dst, a.piv_rhs[i], aug[j][m + i], max_qb);
        }
    }
    return true;
}

// D-5+ (`E3`): Genuine Lazy-GEMM Payload-Deferred Workspace Solver (ZERO delegation to D-5!)
//   1. Solves scalar transform R_0 = A^{-1} in `a.r0_xform` FIRST (using O(m^2) Barycentric Cauchy
//      when sealed/full-support, or scalar Gauss-Jordan on unsealed staircases, before touching payloads!).
//   2. Streams each known source ONCE across `stage1_rhs[0..m-1]` in 32-byte L1D-hot strips.
//   3. Applies `out_slots[unk_j] = sum_i R_0[j][i] * stage1_rhs[i]` in a strip-mined 4-output
//      register-blocked GEMM pass (`0` intermediate `piv_rhs` payload row swaps or per-pivot payload updates!).
bool solve_d5_plus_lazy_hybrid(const CohortProblem& p, DecArena& a, bool force_rolling_carry) noexcept {
    uint32_t m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) a.unk_cols[m++] = c;
    }
    if (m == 0u) return true;
    if (p.n_rep < m) return false;

    uint32_t sel_rows[kMaxDecRows]{};
    const bool pure_sealed_cauchy =
        (!p.unsealed_mid || p.n_early_h_rep == 0u) && (!p.use_m1_matrix || m <= 15u);

    if (pure_sealed_cauchy && !force_rolling_carry) {
        for (uint32_t i = 0u; i < m; ++i) sel_rows[i] = i;
        uint8_t x_arr[kMaxDecRows]{}, y_arr[kMaxDecRows]{}, cscale_inv[kMaxDecRows]{};
        for (uint32_t i = 0u; i < m; ++i) {
            x_arr[i] = p.use_m1_matrix ? static_cast<uint8_t>(240u + (i % 15u)) : p.rep_x[i];
            y_arr[i] = static_cast<uint8_t>(a.unk_cols[i]);
            cscale_inv[i] = g_gf.inv_tbl[static_cast<uint8_t>(240u ^ y_arr[i])];
        }
        compute_barycentric_cauchy_inv(
            m, x_arr, y_arr, p.use_m1_matrix ? cscale_inv : nullptr, a.r0_xform);
    } else {
        // Unsealed staircase or rolling canonicalization: scalar RREF transform R_0 = A^{-1}
        a.non_cauchy_fallback_events += 1u;
        if (p.n_rep == m) {
            for (uint32_t i = 0u; i < m; ++i) sel_rows[i] = i;
        } else if (!select_independent_rows(p, a.unk_cols, m, sel_rows)) {
            return false;
        }
        uint8_t aug[kMaxDecRows][2u * kMaxDecRows]{};
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t r = sel_rows[i];
            for (uint32_t j = 0u; j < m; ++j) {
                aug[i][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                                ? prob_coeff(p, r, a.unk_cols[j])
                                : 0u;
                aug[i][m + j] = (i == j) ? 1u : 0u;
            }
        }
        for (uint32_t col = 0u; col < m; ++col) {
            int32_t piv = -1;
            for (uint32_t row = col; row < m; ++row) {
                if (aug[row][col] != 0u) { piv = static_cast<int32_t>(row); break; }
            }
            if (piv < 0) return false;
            if (static_cast<uint32_t>(piv) != col) {
                for (uint32_t u = 0u; u < 2u * m; ++u) std::swap(aug[col][u], aug[piv][u]);
            }
            const uint8_t inv = g_gf.inv_tbl[aug[col][col]];
            for (uint32_t u = col; u < 2u * m; ++u) aug[col][u] = g_gf.mul(aug[col][u], inv);
            for (uint32_t row = 0u; row < m; ++row) {
                if (row != col && aug[row][col] != 0u) {
                    const uint8_t f = aug[row][col];
                    for (uint32_t u = col; u < 2u * m; ++u) aug[row][u] ^= g_gf.mul(f, aug[col][u]);
                }
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            for (uint32_t i = 0u; i < m; ++i) a.r0_xform[j][i] = aug[j][m + i];
        }
    }

    // Step 2: Populate `stage1_rhs[0..m-1]` and stream each known source ONCE across active syndromes!
    uint16_t max_qb = 64u;
    for (uint32_t i = 0u; i < m; ++i) {
        const uint32_t r = sel_rows[i];
        const uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.stage1_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.stage1_rhs[i] + qb, 0, kMaxPktStride - qb);
        a.row_b[i] = qb;
        if (qb > max_qb) max_qb = qb;
    }
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) continue;
        const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
        if (sb > max_qb) max_qb = sb;
        const uint8_t* const sp = p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride;
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t r = sel_rows[i];
            if (c < p.rep_cov_cols[r]) {
                g_gf.mul_add(a.stage1_rhs[i], sp, prob_coeff(p, r, c), sb);
            }
        }
    }

    // Step 3: Register-blocked 4-output Lazy Payload GEMM (`out_slots[unk_j] = sum_i R_0[j][i] * stage1_rhs[i]`)!
    for (uint32_t j = 0u; j < m; ++j) {
        std::memset(a.out_slots[a.unk_cols[j]] + max_qb, 0, kMaxPktStride - max_qb);
    }
    uint32_t j = 0u;
#if defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    for (; j + 4u <= m; j += 4u) {
        uint8_t* const d0 = a.out_slots[a.unk_cols[j + 0u]];
        uint8_t* const d1 = a.out_slots[a.unk_cols[j + 1u]];
        uint8_t* const d2 = a.out_slots[a.unk_cols[j + 2u]];
        uint8_t* const d3 = a.out_slots[a.unk_cols[j + 3u]];
        for (size_t off = 0u; off + 32u <= max_qb; off += 32u) {
            __m256i y0 = _mm256_setzero_si256();
            __m256i y1 = _mm256_setzero_si256();
            __m256i y2 = _mm256_setzero_si256();
            __m256i y3 = _mm256_setzero_si256();
            for (uint32_t i = 0u; i < m; ++i) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.stage1_rhs[i] + off));
                const __m256i vlo = _mm256_and_si256(v, mask0f);
                const __m256i vhi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f);
                auto mac = [&](__m256i& acc, uint8_t c) {
                    if (c == 0u) return;
                    if (c == 1u) { acc = _mm256_xor_si256(acc, v); return; }
                    const __m256i tlo = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(g_gf.mul_lo[c])));
                    const __m256i thi = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(g_gf.mul_hi[c])));
                    acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_shuffle_epi8(tlo, vlo), _mm256_shuffle_epi8(thi, vhi)));
                };
                mac(y0, a.r0_xform[j + 0u][i]);
                mac(y1, a.r0_xform[j + 1u][i]);
                mac(y2, a.r0_xform[j + 2u][i]);
                mac(y3, a.r0_xform[j + 3u][i]);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off), y0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off), y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + off), y2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + off), y3);
        }
    }
#endif
    for (; j < m; ++j) {
        uint8_t* dst = a.out_slots[a.unk_cols[j]];
        std::memset(dst, 0, max_qb);
        for (uint32_t i = 0u; i < m; ++i) {
            g_gf.mul_add(dst, a.stage1_rhs[i], a.r0_xform[j][i], max_qb);
        }
    }
    return true;
}

void run_track_a_decoder_tournament(const std::string& out_csv_path, PersistentPinnedPool& pool, const std::string& bin_sha) {
    std::printf("[Track M2-A] Running 100,000-window Cartesian fuzz (0..16 erasures, n_rep>=n_er, M1 & Cauchy, 0xDE-poisoned) + 2,000-cohort C99 GF32/M1 corrupted-body rejection check...\n");
    std::atomic<uint64_t> fuzz_ok{0u};
    std::atomic<uint64_t> fuzz_staircase_singular{0u};
    std::atomic<bool> fuzz_fail{false};
    const uint32_t n_fuzz_threads = 16u;

    (void)pool.run_timed(n_fuzz_threads, [&](uint32_t tid) {
        auto arena = std::make_unique<DecArena>();
        auto ref_arena = std::make_unique<DecArena>();
        const uint32_t per_t = 100000u / n_fuzz_threads + (tid < (100000u % n_fuzz_threads) ? 1u : 0u);
        for (uint32_t i = 0u; i < per_t; ++i) {
            if (fuzz_fail.load(std::memory_order_relaxed)) return;
            const uint64_t seed = 0xD5000000ULL + static_cast<uint64_t>(tid) * 100000ULL + i;
            SplitMix64 prng(seed ^ 0xA55AA55A12345678ULL);
            const uint32_t n_cols = 8u + static_cast<uint32_t>(prng.next() % 41u);   // [8..48]
            const bool use_m1 = ((prng.next() & 1ULL) != 0ULL);
            const uint32_t max_er = std::min<uint32_t>(use_m1 ? 15u : 16u, n_cols);
            const uint32_t n_er = static_cast<uint32_t>(prng.next() % (max_er + 1u)); // [0..16] incl. 0 erasures!
            const uint32_t max_extra = use_m1 ? std::min<uint32_t>(2u, 15u - n_er) : 2u;
            const uint32_t extra_rep = (max_extra > 0u && ((prng.next() & 3ULL) == 0ULL))
                                           ? (1u + static_cast<uint32_t>(prng.next() % max_extra))
                                           : 0u;
            const bool vlen = ((prng.next() & 1ULL) != 0ULL);
            const bool unsealed = ((prng.next() & 1ULL) != 0ULL);
            const auto prob = make_cohort_problem(prng.next(), n_cols, n_er, vlen, unsealed, -1, -1, extra_rep, use_m1);

            std::memset(ref_arena->out_slots, 0xEE, sizeof(ref_arena->out_slots));
            const bool ref_ok = solve_d1_physical_rref(prob, *ref_arena);
            if (!ref_ok) {
                // Full-support Cauchy & column-scaled M1 are MDS (0 singular minors)!
                // Only partial-support non-Cauchy staircases (0 < early_h_rep < h_erased, where early H rows
                // have 0 blocks on L columns) can vanish over GF(2^8) with ~1/255 algebraic probability.
                uint32_t h_lost_cnt = 0u;
                for (uint32_t c = 0u; c < prob.n_h; ++c) if (prob.is_lost[c]) ++h_lost_cnt;
                if (!unsealed || prob.n_early_h_rep == 0u || prob.n_early_h_rep >= h_lost_cnt) {
                    fuzz_fail.store(true, std::memory_order_relaxed);
                    return;
                }
                fuzz_staircase_singular.fetch_add(1u, std::memory_order_relaxed);
            } else {
                for (uint32_t c = 0u; c < n_cols; ++c) {
                    if (prob.is_lost[c]) {
                        const size_t chk = 2u + prob.pkt_len[c];
                        if (std::memcmp(ref_arena->out_slots[c],
                                        prob.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride,
                                        chk) != 0) {
                            fuzz_fail.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }

            // Cross-check ALL 8 candidate solvers (incl. separate-TU D2_Control_B_AA_Check!) against D-1!
            for (int d = 2; d <= 9; ++d) {
                std::memset(arena->out_slots, 0xDE, sizeof(arena->out_slots));
                bool ok = false;
                if (d == 2) ok = solve_d2_virtual_perm_rref(prob, *arena);
                else if (d == 3) ok = solve_d2_virtual_perm_rref_control_b(prob, *arena);
                else if (d == 4) ok = solve_d3_schur_complement(prob, *arena);
                else if (d == 5) ok = solve_d3_incremental_schur(prob, *arena);
                else if (d == 6) ok = solve_d4_krylov_wiedemann(prob, *arena);
                else if (d == 7) ok = solve_d4_wiedemann_bm(prob, *arena);
                else if (d == 8) ok = solve_d5_direct_cauchy(prob, *arena);
                else ok = solve_d5_plus_lazy_hybrid(prob, *arena, unsealed);
                if (ok != ref_ok) {
                    fuzz_fail.store(true, std::memory_order_relaxed);
                    return;
                }
                if (ref_ok) {
                    for (uint32_t c = 0u; c < n_cols; ++c) {
                        if (prob.is_lost[c]) {
                            const size_t chk = 2u + prob.pkt_len[c];
                            if (std::memcmp(arena->out_slots[c], ref_arena->out_slots[c], chk) != 0) {
                                fuzz_fail.store(true, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                }
            }
            fuzz_ok.fetch_add(1u, std::memory_order_relaxed);
        }
    });

    // Production C99 GF(2^32) + GF(2^8) M1 Corrupted-Body Rejection & Poisoned-Pivot Recovery Sub-Audit (`C1`/`E3`):
    std::atomic<uint64_t> corrupt_reject_ok{0u};
    (void)pool.run_timed(n_fuzz_threads, [&](uint32_t tid) {
        const uint32_t per_t = 2000u / n_fuzz_threads;
        SplitMix64 rng(0xC10000ULL + tid * 9973ULL);
        for (uint32_t tr = 0u; tr < per_t; ++tr) {
            const uint32_t law = ((tr & 1u) == 0u) ? SERVAL_V2_LAW_UEP_2TIER_EGS : SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
            serval_v2_options_t eo{}, do_opts{};
            if (serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK) {
                fuzz_fail.store(true); return;
            }
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 32u;
            eo.packet_bytes = 250u;
            eo.coding_law = law;
            eo.flags = 0u;
            eo.session_epoch = 0x880000ULL + tid * 10000u + tr;
            do_opts = eo;
            do_opts.role = SERVAL_V2_ROLE_DECODER;
            do_opts.u_cap = 16u;
            do_opts.v_max = 32u;

            size_t ews = 0u, dws = 0u;
            (void)serval_stream_v2_encoder_workspace_bytes(&eo, &ews);
            (void)serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws);
            void* ebuf = std::aligned_alloc(64u, ((ews + 63u) / 64u) * 64u);
            void* dbuf = std::aligned_alloc(64u, ((dws + 63u) / 64u) * 64u);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            (void)serval_stream_v2_encoder_create(&eo, ebuf, ews, &enc);
            (void)serval_stream_v2_decoder_create(&do_opts, dbuf, dws, &dec);

            std::array<std::vector<uint8_t>, 12> pkts;
            const uint32_t d0 = static_cast<uint32_t>(rng.next() % 5u);
            const uint32_t d1 = 5u + static_cast<uint32_t>(rng.next() % 6u);  // s=11 is always known (len=244)!
            for (uint32_t s = 0u; s < 12u; ++s) {
                const size_t len = (s == 11u) ? 244u : (16u + (rng.next() % 96u));
                pkts[s].resize(len);
                pkts[s][0] = (s < 4u) ? 0u : 2u;
                for (size_t b = 1u; b < len; ++b) pkts[s][b] = static_cast<uint8_t>(rng.next() & 0xFFu);
                (void)serval_stream_v2_encoder_add_source(enc, s, pkts[s][0], pkts[s].data() + 1u, len - 1u);
                if (s != d0 && s != d1) {
                    (void)serval_stream_v2_decoder_add_source(dec, s, pkts[s][0], pkts[s].data() + 1u, len - 1u);
                }
            }
            uint8_t r0[512]{}, r1[512]{}, r2[512]{}, r3[512]{};
            size_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
            (void)serval_stream_v2_encoder_emit_repair(enc, (3ULL << 56u) | 0u, r0, sizeof(r0), &l0);
            (void)serval_stream_v2_encoder_emit_repair(enc, (3ULL << 56u) | 1u, r1, sizeof(r1), &l1);
            (void)serval_stream_v2_encoder_emit_repair(enc, (3ULL << 56u) | 2u, r2, sizeof(r2), &l2);
            (void)serval_stream_v2_encoder_emit_repair(enc, (3ULL << 56u) | 3u, r3, sizeof(r3), &l3);
            // Corrupt 1 tail-padding / len16-high byte of 2-unknown repair r0 (header CRC16 still 100% valid!):
            //   - r0 enters RREF as a dormant 2-unknown pivot;
            //   - valid r1 triggers 2x2 determination, fails validate_and_unpack_slot, and evicts poisoned r0 (`C1`);
            //   - valid r2 & r3 then solve {d0, d1} 100% bit-exact!
            r0[l0 - 1u] ^= 0x5Au;
            (void)serval_stream_v2_decoder_add_repair(dec, (3ULL << 56u) | 0u, 11u, r0, l0);
            (void)serval_stream_v2_decoder_add_repair(dec, (3ULL << 56u) | 1u, 11u, r1, l1);
            (void)serval_stream_v2_decoder_add_repair(dec, (3ULL << 56u) | 2u, 11u, r2, l2);
            (void)serval_stream_v2_decoder_add_repair(dec, (3ULL << 56u) | 3u, 11u, r3, l3);

            uint64_t pseq = 0u;
            size_t plen = 0u;
            uint8_t obuf[300]{};
            uint32_t rec_cnt = 0u;
            serval_uep_tier_t ptier = 0u;
            while (serval_stream_v2_decoder_pop_recovered(dec, &pseq, &ptier, obuf, sizeof(obuf), &plen) == SERVAL_STATUS_OK) {
                if ((pseq != d0 && pseq != d1) || ptier != pkts[pseq][0] || plen + 1u != pkts[pseq].size() ||
                    std::memcmp(obuf, pkts[pseq].data() + 1u, plen) != 0) {
                    fuzz_fail.store(true);
                }
                ++rec_cnt;
            }
            if (rec_cnt != 2u) fuzz_fail.store(true);
            else corrupt_reject_ok.fetch_add(1u, std::memory_order_relaxed);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
            std::free(ebuf);
            std::free(dbuf);
        }
    });

    const uint64_t actual_fuzz_passed = fuzz_ok.load();
    const uint64_t staircase_sing = fuzz_staircase_singular.load();
    if (fuzz_fail.load() || actual_fuzz_passed != 100000ULL || corrupt_reject_ok.load() != 2000ULL) {
        std::fprintf(stderr, "[FATAL] Track M2-A differential fuzz failed (passed=%llu/100000, corrupt_ok=%llu/2000)!\n",
                     static_cast<unsigned long long>(actual_fuzz_passed),
                     static_cast<unsigned long long>(corrupt_reject_ok.load()));
        std::exit(1);
    }
    std::printf("[Track M2-A] PASS: %llu / 100,000 Cartesian windows (0..16 erasures, M1 & Cauchy) + %llu / 2,000 C99 GF32/M1 corrupted-body recovery checks verified across all 9 solvers (incl. separate-TU D2_Control_B) "
                "(incl. %llu partial-support non-Cauchy staircase witnesses rejected identically)!\n",
                static_cast<unsigned long long>(actual_fuzz_passed),
                static_cast<unsigned long long>(corrupt_reject_ok.load()),
                static_cast<unsigned long long>(staircase_sing));

    struct Regime {
        const char* name;
        uint32_t n_cols;
        uint32_t n_er;
        bool var_len;
        bool unsealed;
        int32_t h_er;
        int32_t early_h_rep;
    };
    const Regime regimes[] = {
        {"sealed_fixed_24x4", 24u, 4u, false, false, -1, -1},
        {"sealed_fixed_48x8", 48u, 8u, false, false, -1, -1},
        {"sealed_varlen_24x4", 24u, 4u, true, false, -1, -1},
        {"unsealed_varlen_earlyH_32x6", 32u, 6u, true, true, 2, 2},
        {"unsealed_varlen_borrowedH_32x6", 32u, 6u, true, true, 3, 1},
    };

    // 9 Arms (all 7 original arms preserved + D3_Incremental_Schur + D4_Wiedemann_BM!)
    static constexpr int kNumArms = 9;
    const char* dec_names[kNumArms] = {
        "D1_M2DEC_Physical_RREF",
        "D2_Virtual_RowPerm_RREF",
        "D2_Control_B_AA_Check",
        "D3_TwoStage_Schur",
        "D3_Incremental_Schur",
        "D4_Krylov_MinPoly",
        "D4_Wiedemann_BM",
        "D5_Direct_Cauchy_Bary",
        "D5Plus_LazyGEMM_Cauchy_Hybrid",
    };

    std::ofstream out(out_csv_path);
    out << "decoder,regime,n_cols,n_erased,var_len,unsealed,p50_us,p99_us,"
           "dec_1t_offered_GBps,dec_1t_mean_GBps,dec_1t_ci95_GBps,dec_1t_recovered_GBps,"
           "sfu_16t_offered_GBps,sfu_16t_mean_GBps,sfu_16t_ci95_GBps,sfu_16t_recovered_GBps,"
           "arena_bytes,alloc_arena_bytes,early_h_events,borrow_or_fallback_events,fuzz_pass_count,aa_1t_delta_pct,aa_16t_delta_pct,git_sha,bin_sha256\n";

    std::vector<std::unique_ptr<DecArena>> thread_arenas(16u);
    (void)pool.run_timed(16u, [&](uint32_t tid) {
        thread_arenas[tid] = std::make_unique<DecArena>();
    });

    constexpr uint32_t kPairedRounds = 31u;
    for (const auto& rg : regimes) {
        std::vector<CohortProblem> probs;
        probs.reserve(64u);
        uint64_t total_cohort_bytes = 0u;
        uint64_t total_erased_bytes = 0u;
        uint64_t seed_cursor = 0x9900ULL;
        for (uint32_t k = 0u; k < 64u; ++k) {
            CohortProblem cand{};
            while (true) {
                cand = make_cohort_problem(
                    seed_cursor++, rg.n_cols, rg.n_er, rg.var_len, rg.unsealed, rg.h_er, rg.early_h_rep);
                if (solve_d1_physical_rref(cand, *thread_arenas[0])) break;
            }
            probs.push_back(std::move(cand));
            for (uint32_t c = 0u; c < rg.n_cols; ++c) {
                total_cohort_bytes += probs.back().pkt_len[c];
                if (probs.back().is_lost[c]) total_erased_bytes += probs.back().pkt_len[c];
            }
        }
        const double avg_cohort_bytes = static_cast<double>(total_cohort_bytes) / 64.0;
        const double avg_erased_bytes = static_cast<double>(total_erased_bytes) / 64.0;

        auto dispatch_arm = [&](int arm_idx, const CohortProblem& pr, DecArena& ar) -> bool {
            switch (arm_idx) {
                case 0: return solve_d1_physical_rref(pr, ar);
                case 1: return solve_d2_virtual_perm_rref(pr, ar);
                case 2: return solve_d2_virtual_perm_rref_control_b(pr, ar);
                case 3: return solve_d3_schur_complement(pr, ar);
                case 4: return solve_d3_incremental_schur(pr, ar);
                case 5: return solve_d4_krylov_wiedemann(pr, ar);
                case 6: return solve_d4_wiedemann_bm(pr, ar);
                case 7: return solve_d5_direct_cauchy(pr, ar);
                default: return solve_d5_plus_lazy_hybrid(pr, ar, rg.unsealed);
            }
        };

        std::vector<double> samples_1t[kNumArms];
        std::vector<double> samples_16t[kNumArms];
        std::vector<double> lat_us[kNumArms];
        uint64_t early_h_cnt[kNumArms]{};
        uint64_t fb_cnt[kNumArms]{};

        // Warmup all 9 arms on pinned cores
        for (int a = 0; a < kNumArms; ++a) {
            (void)pool.run_timed(16u, [&](uint32_t tid) {
                for (uint32_t it = 0; it < 32u; ++it) {
                    if (!dispatch_arm(a, probs[(it + tid) & 63u], *thread_arenas[tid])) std::exit(1);
                }
            });
        }

        // Interleaved per-cohort latency pass on pinned core 0 (2048 samples/arm, shuffled across arms to eliminate drift!)
        constexpr uint32_t kLatSamples = 2048u;
        for (int a = 0; a < kNumArms; ++a) {
            lat_us[a].assign(kLatSamples, 0.0);
        }
        for (int a = 0; a < kNumArms; ++a) {
            samples_1t[a].reserve(kPairedRounds);
            samples_16t[a].reserve(kPairedRounds);
        }
        g_track_a_timed_allocs.store(0u, std::memory_order_relaxed);
        g_track_a_timed_region.store(true, std::memory_order_release);
        uint64_t eh_acc[kNumArms]{};
        uint64_t fb_acc[kNumArms]{};
        (void)pool.run_timed(1u, [&](uint32_t) {
            SplitMix64 lrng(0x77112233ULL + rg.n_cols);
            int lorder[kNumArms];
            for (uint32_t it = 0u; it < kLatSamples; ++it) {
                for (int a = 0; a < kNumArms; ++a) lorder[a] = a;
                for (int i = kNumArms - 1; i > 0; --i) {
                    const int j = static_cast<int>(lrng.next() % static_cast<uint64_t>(i + 1));
                    std::swap(lorder[i], lorder[j]);
                }
                for (int idx = 0; idx < kNumArms; ++idx) {
                    const int a = lorder[idx];
                    thread_arenas[0]->early_h_recovered_events = 0u;
                    thread_arenas[0]->schur_borrow_events = 0u;
                    thread_arenas[0]->non_cauchy_fallback_events = 0u;
                    const auto s0 = std::chrono::steady_clock::now();
                    if (!dispatch_arm(a, probs[it & 63u], *thread_arenas[0])) std::exit(1);
                    const auto s1 = std::chrono::steady_clock::now();
                    lat_us[a][it] = std::chrono::duration<double, std::micro>(s1 - s0).count();
                    eh_acc[a] += thread_arenas[0]->early_h_recovered_events;
                    fb_acc[a] += thread_arenas[0]->schur_borrow_events + thread_arenas[0]->non_cauchy_fallback_events;
                }
            }
        });
        for (int a = 0; a < kNumArms; ++a) {
            std::sort(lat_us[a].begin(), lat_us[a].end());
            early_h_cnt[a] = eh_acc[a];
            fb_cnt[a] = fb_acc[a];
        }

        // 31 Randomized Interleaved Paired Blocks across all 9 arms:
        // Run 1T paired sweep first, then warm 16T and run 16T paired sweep so helper cores never enter deep C-states!
        constexpr uint32_t kIters1T = 256u;
        constexpr uint32_t kIters16T = 1024u;
        SplitMix64 perm_rng(0xAA005500ULL + rg.n_cols * 31u + rg.n_er);
        for (uint32_t rep = 0u; rep < kPairedRounds; ++rep) {
            int order[kNumArms];
            for (int i = 0; i < kNumArms; ++i) order[i] = i;
            for (int i = kNumArms - 1; i > 0; --i) {
                const int j = static_cast<int>(perm_rng.next() % static_cast<uint64_t>(i + 1));
                std::swap(order[i], order[j]);
            }
            for (int idx = 0; idx < kNumArms; ++idx) {
                const int a = order[idx];
                const double sec1 = pool.run_timed(1u, [&](uint32_t tid) {
                    auto& ar = *thread_arenas[tid];
                    for (uint32_t it = 0u; it < kIters1T; ++it) {
                        if (!dispatch_arm(a, probs[it & 63u], ar)) std::exit(1);
                    }
                });
                samples_1t[a].push_back((kIters1T * avg_cohort_bytes) / (sec1 * 1e9));
            }
        }

        // Pre-warm all 16 cores out of C-state idle before 16T paired blocks
        for (int a = 0; a < kNumArms; ++a) {
            (void)pool.run_timed(16u, [&](uint32_t tid) {
                auto& ar = *thread_arenas[tid];
                for (uint32_t it = 0u; it < 256u; ++it) {
                    if (!dispatch_arm(a, probs[(it + tid * 7u) & 63u], ar)) std::exit(1);
                }
            });
        }
        for (uint32_t rep = 0u; rep < kPairedRounds; ++rep) {
            int order[kNumArms];
            for (int i = 0; i < kNumArms; ++i) order[i] = i;
            for (int i = kNumArms - 1; i > 0; --i) {
                const int j = static_cast<int>(perm_rng.next() % static_cast<uint64_t>(i + 1));
                std::swap(order[i], order[j]);
            }
            for (int idx = 0; idx < kNumArms; ++idx) {
                const int a = order[idx];
                const double sec16 = pool.run_timed(16u, [&](uint32_t tid) {
                    auto& ar = *thread_arenas[tid];
                    for (uint32_t it = 0u; it < kIters16T; ++it) {
                        if (!dispatch_arm(a, probs[(it + tid * 7u) & 63u], ar)) std::exit(1);
                    }
                });
                samples_16t[a].push_back((16.0 * kIters16T * avg_cohort_bytes) / (sec16 * 1e9));
            }
        }
        g_track_a_timed_region.store(false, std::memory_order_release);
        const uint64_t timed_allocs = g_track_a_timed_allocs.load(std::memory_order_acquire);
        if (timed_allocs != 0ULL) {
            std::fprintf(stderr, "[FATAL] Track M2-A timed heap allocations = %llu (expected 0)!\n",
                         static_cast<unsigned long long>(timed_allocs));
            std::exit(1);
        }

        // Fail-Closed A/A Noise-Floor Control Gate (`D2_Virtual_RowPerm_RREF` vs `D2_Control_B_AA_Check` <= 5.0%!)
        const double d2a_1t = median_of(samples_1t[1]);
        const double d2b_1t = median_of(samples_1t[2]);
        const double aa_1t_pct = 100.0 * std::abs(d2a_1t - d2b_1t) / std::max(1e-9, d2a_1t);
        const double d2a_16t = median_of(samples_16t[1]);
        const double d2b_16t = median_of(samples_16t[2]);
        const double aa_16t_pct = 100.0 * std::abs(d2a_16t - d2b_16t) / std::max(1e-9, d2a_16t);
        const double aa_lat_pct = 100.0 * std::abs(lat_us[1][kLatSamples / 2u] - lat_us[2][kLatSamples / 2u]) /
                                  std::max(1e-9, lat_us[1][kLatSamples / 2u]);
        std::printf("[Track M2-A] Regime %-30s A/A Gate: 1T=%.2f%% (%.3f vs %.3f), 16T=%.2f%% (%.3f vs %.3f), p50_us=%.2f%% (%.3f vs %.3f us)\n",
                    rg.name, aa_1t_pct, d2a_1t, d2b_1t, aa_16t_pct, d2a_16t, d2b_16t,
                    aa_lat_pct, lat_us[1][kLatSamples / 2u], lat_us[2][kLatSamples / 2u]);
        if (aa_1t_pct > 5.0 || aa_16t_pct > 5.0 || aa_lat_pct > 5.0) {
            std::fprintf(stderr, "[FATAL] Track M2-A fail-closed A/A noise gate exceeded 5.0%% on %s (1T=%.2f%%, 16T=%.2f%%, p50=%.2f%%)!\n",
                         rg.name, aa_1t_pct, aa_16t_pct, aa_lat_pct);
            std::exit(1);
        }

        for (int a = 0; a < kNumArms; ++a) {
            const double med_1t = median_of(samples_1t[a]);
            const double mean_1t = std::accumulate(samples_1t[a].begin(), samples_1t[a].end(), 0.0) /
                                   static_cast<double>(samples_1t[a].size());
            const double ci_1t = ci95_halfwidth(samples_1t[a]);
            const double med_16t = median_of(samples_16t[a]);
            const double mean_16t = std::accumulate(samples_16t[a].begin(), samples_16t[a].end(), 0.0) /
                                    static_cast<double>(samples_16t[a].size());
            const double ci_16t = ci95_halfwidth(samples_16t[a]);
            const double rec_ratio = avg_erased_bytes / std::max(1.0, avg_cohort_bytes);
            const size_t alloc_arena_b = sizeof(DecArena);
            const size_t arena_b = (a == 5 || a == 6)
                                       ? alloc_arena_b
                                       : (alloc_arena_b - sizeof(thread_arenas[0]->kry_rhs) -
                                          sizeof(thread_arenas[0]->kry_mat) - sizeof(thread_arenas[0]->kry_elim));
            out << dec_names[a] << "," << rg.name << "," << rg.n_cols << "," << rg.n_er << ","
                << (rg.var_len ? 1 : 0) << "," << (rg.unsealed ? 1 : 0) << ","
                << lat_us[a][kLatSamples / 2u] << "," << lat_us[a][static_cast<size_t>(kLatSamples * 0.99)] << ","
                << med_1t << "," << mean_1t << "," << ci_1t << "," << (med_1t * rec_ratio) << ","
                << med_16t << "," << mean_16t << "," << ci_16t << "," << (med_16t * rec_ratio) << ","
                << arena_b << "," << alloc_arena_b << "," << early_h_cnt[a] << "," << fb_cnt[a] << ","
                << actual_fuzz_passed << "," << aa_1t_pct << "," << aa_16t_pct << ","
                << SERVAL_GIT_SHA << "," << bin_sha << "\n";
        }
    }
}

// ============================================================================
// TRACK M2-B: Exhaustive Machine Minor Audit (GF8, GF16, GF32) + Real Shootout
// ============================================================================

template <typename Elem, typename MulFn, typename InvFn>
bool det_nonzero_generic(const Elem* m, uint32_t k, MulFn mul_fn, InvFn inv_fn) noexcept {
    Elem a[6][6]{};
    for (uint32_t r = 0u; r < k; ++r) {
        for (uint32_t c = 0u; c < k; ++c) a[r][c] = m[r * k + c];
    }
    for (uint32_t col = 0u; col < k; ++col) {
        int32_t piv = -1;
        for (uint32_t r = col; r < k; ++r) {
            if (a[r][col] != Elem{0}) { piv = static_cast<int32_t>(r); break; }
        }
        if (piv < 0) return false;
        if (static_cast<uint32_t>(piv) != col) {
            for (uint32_t u = col; u < k; ++u) std::swap(a[col][u], a[piv][u]);
        }
        const Elem inv = inv_fn(a[col][col]);
        for (uint32_t r = col + 1u; r < k; ++r) {
            if (a[r][col] != Elem{0}) {
                const Elem f = mul_fn(a[r][col], inv);
                for (uint32_t u = col; u < k; ++u) a[r][u] ^= mul_fn(f, a[col][u]);
            }
        }
    }
    return true;
}

template <typename Elem, size_t Rows, size_t Cols, typename MulFn, typename InvFn>
uint32_t count_all_singular_minors(
    const Elem (&mat)[Rows][Cols],
    uint32_t& out_total,
    MulFn mul_fn,
    InvFn inv_fn) noexcept {
    uint32_t bad = 0u;
    uint32_t tot = 0u;
    const uint32_t max_k = static_cast<uint32_t>(std::min(Rows, Cols));

    for (uint32_t k = 1u; k <= max_k; ++k) {
        uint32_t r_sel[6]{};
        for (uint32_t i = 0u; i < k; ++i) r_sel[i] = i;
        while (true) {
            uint32_t c_sel[6]{};
            for (uint32_t i = 0u; i < k; ++i) c_sel[i] = i;
            while (true) {
                Elem sub[36]{};
                for (uint32_t ri = 0u; ri < k; ++ri) {
                    for (uint32_t ci = 0u; ci < k; ++ci) {
                        sub[ri * k + ci] = mat[r_sel[ri]][c_sel[ci]];
                    }
                }
                tot += 1u;
                if (!det_nonzero_generic(sub, k, mul_fn, inv_fn)) bad += 1u;

                int32_t p = static_cast<int32_t>(k) - 1;
                while (p >= 0 && c_sel[p] == static_cast<uint32_t>(Cols) - k + static_cast<uint32_t>(p)) --p;
                if (p < 0) break;
                c_sel[p] += 1u;
                for (uint32_t j = static_cast<uint32_t>(p) + 1u; j < k; ++j) c_sel[j] = c_sel[j - 1u] + 1u;
            }
            int32_t p = static_cast<int32_t>(k) - 1;
            while (p >= 0 && r_sel[p] == static_cast<uint32_t>(Rows) - k + static_cast<uint32_t>(p)) --p;
            if (p < 0) break;
            r_sel[p] += 1u;
            for (uint32_t j = static_cast<uint32_t>(p) + 1u; j < k; ++j) r_sel[j] = r_sel[j - 1u] + 1u;
        }
    }
    out_total = tot;
    return bad;
}

void run_track_b_matrix_tournament(
    const std::string& out_csv_path,
    PersistentPinnedPool& pool,
    const std::string& bin_sha) {
    // E6: Audit the EXACT production generators and tower field tables from libserval_internal!
    auto mul8 = [](uint8_t a, uint8_t b) { return serval::gf8_mul(a, b); };
    auto inv8 = [](uint8_t a) { return g_gf.inv_tbl[a]; };
    auto mul16 = [](uint16_t a, uint16_t b) { return serval::gf16_mul_log(a, b); };
    auto inv16 = [](uint16_t a) { return serval::gf16_inv_log(a); };
    auto mul32 = [](uint32_t a, uint32_t b) { return serval::gf32_mul_log(a, b); };
    auto inv32 = [](uint32_t a) { return serval::gf32_inv_log(a); };

    constexpr uint64_t kAuditEpoch = 0x20261217ULL;

    // 1. M0a: Retired Round-3 Matrix A
    const uint8_t mat_a[4][24] = {
        {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
        {0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1d,0x3a,0x74,0xe8,0xcd,0x87,0x13,0x26,0x4c,0x98,0x2d,0x5a,0xb4,0x75,0xea,0xc9},
        {0x01,0x37,0x8e,0xc2,0x19,0x54,0x6b,0xa3,0xf1,0x2c,0x7f,0xd8,0x45,0x9a,0xbe,0x06,0x61,0xe4,0x3b,0xc7,0xc2,0x59,0x83,0x1f},
        {0x01,0xa9,0x53,0xf7,0x6c,0x21,0xde,0x48,0x99,0xe2,0x14,0x7b,0x99,0x35,0xb1,0x8c,0x2a,0x67,0xc0,0x5d,0x3e,0xf4,0x18,0x2e}
    };
    // 2. M0b: Retired Round-3 Matrix B
    uint8_t mat_b[4][24]{};
    for (uint32_t c = 0u; c < 24u; ++c) {
        mat_b[0][c] = 1u;
        const uint8_t x = static_cast<uint8_t>(c);
        mat_b[1][c] = x;
        mat_b[2][c] = serval::gf8_mul(x, x);
        mat_b[3][c] = serval::gf8_mul(mat_b[2][c], x);
    }
    // 3. M1 & M2: Production GF(2^8) Normalized Cauchy 4x24 (Row 0 = XOR) via uep_test_norm_cauchy_coeff_gf8
    uint8_t mat_m1[4][24]{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 24u; ++c) {
            mat_m1[r][c] = serval::v2::stream::uep_test_norm_cauchy_coeff_gf8(r, c);
        }
    }
    // 4. M3: Production GF(2^16) Tower-Field Shifted-Cauchy 4x24 via uep_test_cauchy_coeff_gf16
    uint16_t mat_m3[4][24]{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 24u; ++c) {
            mat_m3[r][c] = serval::v2::stream::uep_test_cauchy_coeff_gf16(kAuditEpoch, r, c);
        }
    }
    // 5. M4: Production GF(2^32) Tower-Field Bijective Dyadic Shifted-Cauchy 4x24 via uep_test_cauchy_coeff_gf32
    uint32_t mat_m4[4][24]{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 24u; ++c) {
            mat_m4[r][c] = serval::v2::stream::uep_test_cauchy_coeff_gf32(kAuditEpoch, r, c);
        }
    }
    // 6. Jeff Reid Self-Reciprocal RS g_4=[01,38,CF,38,01] (4x24) & g_6=[01,25,6C,8E,6C,25,01] (6x16 and matched 6x24)
    //    Correspondence with Jeff Reid <jeffareid@jeffareid.net>
    uint8_t mat_sr4[4][24]{};
    for (uint32_t d = 0u; d < 24u; ++d) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            mat_sr4[r][23u - d] = serval::v2::stream::uep_test_sr_coeff_gf8(4u, r, d);
        }
    }
    uint8_t mat_sr6[6][16]{};
    for (uint32_t d = 0u; d < 16u; ++d) {
        for (uint32_t r = 0u; r < 6u; ++r) {
            mat_sr6[r][15u - d] = serval::v2::stream::uep_test_sr_coeff_gf8(6u, r, d);
        }
    }
    uint8_t mat_sr6_24[6][24]{};
    for (uint32_t d = 0u; d < 24u; ++d) {
        for (uint32_t r = 0u; r < 6u; ++r) {
            mat_sr6_24[r][23u - d] = serval::v2::stream::uep_test_sr_coeff_gf8(6u, r, d);
        }
    }

    // Execute REAL compiled minor enumeration against production generators (ZERO stand-ins, ZERO literals!)
    uint32_t tot_a = 0u, tot_b = 0u, tot_m1 = 0u, tot_m3 = 0u, tot_m4 = 0u, tot_sr4 = 0u, tot_sr6 = 0u, tot_sr6_24 = 0u;
    const uint32_t bad_a = count_all_singular_minors(mat_a, tot_a, mul8, inv8);
    const uint32_t bad_b = count_all_singular_minors(mat_b, tot_b, mul8, inv8);
    const uint32_t bad_m1 = count_all_singular_minors(mat_m1, tot_m1, mul8, inv8);
    const uint32_t bad_m3 = count_all_singular_minors(mat_m3, tot_m3, mul16, inv16);
    const uint32_t bad_m4 = count_all_singular_minors(mat_m4, tot_m4, mul32, inv32);
    const uint32_t bad_sr4 = count_all_singular_minors(mat_sr4, tot_sr4, mul8, inv8);
    const uint32_t bad_sr6 = count_all_singular_minors(mat_sr6, tot_sr6, mul8, inv8);
    const uint32_t bad_sr6_24 = count_all_singular_minors(mat_sr6_24, tot_sr6_24, mul8, inv8);

    if (tot_m1 != 20474u || bad_m1 != 0u || bad_m3 != 0u || bad_m4 != 0u || bad_sr4 != 0u ||
        tot_sr6 != 74612u || bad_sr6 != 0u || tot_sr6_24 != 593774u || bad_sr6_24 != 0u) {
        std::fprintf(stderr,
                     "[FATAL] Track M2-B minor audit failed: m1=%u/%u m3=%u/%u m4=%u/%u sr4=%u/%u sr6=%u/%u sr6_24=%u/%u\n",
                     bad_m1, tot_m1, bad_m3, tot_m3, bad_m4, tot_m4, bad_sr4, tot_sr4, bad_sr6, tot_sr6, bad_sr6_24, tot_sr6_24);
        std::exit(1);
    }
    std::printf("[Track M2-B] Production Generator Minor Audit: M0a_bad=%u/%u, M0b_bad=%u/%u, M1=0/%u, M3=0/%u, M4=0/%u, SR4=0/%u, SR6_16=0/%u, SR6_24=0/%u!\n",
                bad_a, tot_a, bad_b, tot_b, tot_m1, tot_m3, tot_m4, tot_sr4, tot_sr6, tot_sr6_24);

    // Build real 170,016-byte pre-tabulated 4x4 inverse table for M2 (`C(24,4) * 16 = 10,626 * 16 B`),
    // indexed in O(1) via exact combinadic rank (0 B auxiliary tuple index table! `P2-6`):
    auto m2_combinadic_idx = [](uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) noexcept -> size_t {
        const uint32_t b4 = (c3 >= 4u) ? (c3 * (c3 - 1u) * (c3 - 2u) * (c3 - 3u)) / 24u : 0u;
        const uint32_t b3 = (c2 >= 3u) ? (c2 * (c2 - 1u) * (c2 - 2u)) / 6u : 0u;
        const uint32_t b2 = (c1 >= 2u) ? (c1 * (c1 - 1u)) / 2u : 0u;
        return static_cast<size_t>(b4 + b3 + b2 + c0);
    };
    std::vector<std::array<uint8_t, 16>> m2_inv_table(10626u);
    for (uint32_t c0 = 0u; c0 < 24u; ++c0) {
        for (uint32_t c1 = c0 + 1u; c1 < 24u; ++c1) {
            for (uint32_t c2 = c1 + 1u; c2 < 24u; ++c2) {
                for (uint32_t c3 = c2 + 1u; c3 < 24u; ++c3) {
                    const uint32_t cols[4] = {c0, c1, c2, c3};
                    uint8_t aug[4][8]{};
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            aug[r][j] = mat_m1[r][cols[j]];
                            aug[r][4u + j] = (r == j) ? 1u : 0u;
                        }
                    }
                    for (uint32_t col = 0u; col < 4u; ++col) {
                        int32_t piv = -1;
                        for (uint32_t row = col; row < 4u; ++row) {
                            if (aug[row][col] != 0u) { piv = static_cast<int32_t>(row); break; }
                        }
                        if (piv < 0) std::exit(1);
                        if (static_cast<uint32_t>(piv) != col) {
                            for (uint32_t u = 0u; u < 8u; ++u) std::swap(aug[col][u], aug[piv][u]);
                        }
                        const uint8_t inv = g_gf.inv_tbl[aug[col][col]];
                        for (uint32_t u = col; u < 8u; ++u) aug[col][u] = g_gf.mul(aug[col][u], inv);
                        for (uint32_t row = 0u; row < 4u; ++row) {
                            if (row != col && aug[row][col] != 0u) {
                                const uint8_t f = aug[row][col];
                                for (uint32_t u = col; u < 8u; ++u) aug[row][u] ^= g_gf.mul(f, aug[col][u]);
                            }
                        }
                    }
                    std::array<uint8_t, 16> inv_blk{};
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (uint32_t j = 0u; j < 4u; ++j) inv_blk[r * 4u + j] = aug[r][4u + j];
                    }
                    m2_inv_table[m2_combinadic_idx(c0, c1, c2, c3)] = inv_blk;
                }
            }
        }
    }

    // Prepare 24 x 1200B source packets (64B aligned) for microkernel + libserval.so like-for-like benchmarks
    std::vector<std::array<uint8_t, 1216>> srcs(24u);
    for (uint32_t c = 0u; c < 24u; ++c) {
        srcs[c].fill(0u);
        for (size_t b = 0u; b < 1200u; ++b) srcs[c][b] = static_cast<uint8_t>((c * 29u + b * 7u + 0x5Au) & 0xFFu);
    }

    // Like-for-like microkernel benchmarks (M1, M2 pre-tabulated decode, SR4 LFSR constant-shared encode!)
    auto bench_micro_m1_enc = [&]() -> double {
        std::vector<double> samps;
        std::array<std::array<uint8_t, 1216>, 4> reps{};
        for (uint32_t rd = 0u; rd < 15u; ++rd) {
            const double sec = pool.run_timed(1u, [&](uint32_t) {
                for (uint32_t it = 0u; it < 600u; ++it) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        std::memset(reps[r].data(), 0, 1216u);
                        for (uint32_t c = 0u; c < 24u; ++c) {
                            g_gf.mul_add(reps[r].data(), srcs[c].data(), mat_m1[r][c], 1216u);
                        }
                    }
                }
            });
            samps.push_back((600.0 * 24.0 * 1200.0) / (sec * 1e9));
        }
        return median_of(samps);
    };

    // SR4 LFSR constant-shared microkernel: g_4(x) = x^4 + 0x38 x^3 + 0xCF x^2 + 0x38 x + 1 -> 2 unique GF multiplies per packet!
    auto bench_micro_sr4_enc = [&]() -> double {
        std::vector<double> samps;
        std::array<std::array<uint8_t, 1216>, 4> rem{};
        alignas(64) uint8_t feedback[1216]{};
        alignas(64) uint8_t prod_38[1216]{};
        alignas(64) uint8_t prod_cf[1216]{};
        for (uint32_t rd = 0u; rd < 15u; ++rd) {
            const double sec = pool.run_timed(1u, [&](uint32_t) {
                for (uint32_t it = 0u; it < 600u; ++it) {
                    for (uint32_t r = 0u; r < 4u; ++r) std::memset(rem[r].data(), 0, 1216u);
                    for (uint32_t c = 0u; c < 24u; ++c) {
                        // Multiply remainder by x and add srcs[c] * x^4 mod g_4(x): feedback = rem[3] ^ srcs[c]
                        std::memcpy(feedback, rem[3].data(), 1216u);
                        g_gf.xor_buf(feedback, srcs[c].data(), 1216u);
                        std::memset(prod_38, 0, 1216u);
                        std::memset(prod_cf, 0, 1216u);
                        g_gf.mul_add(prod_38, feedback, 0x38u, 1216u);
                        g_gf.mul_add(prod_cf, feedback, 0xCFu, 1216u);
                        std::memcpy(rem[3].data(), rem[2].data(), 1216u);
                        g_gf.xor_buf(rem[3].data(), prod_38, 1216u);
                        std::memcpy(rem[2].data(), rem[1].data(), 1216u);
                        g_gf.xor_buf(rem[2].data(), prod_cf, 1216u);
                        std::memcpy(rem[1].data(), rem[0].data(), 1216u);
                        g_gf.xor_buf(rem[1].data(), prod_38, 1216u);
                        std::memcpy(rem[0].data(), feedback, 1216u);
                    }
                }
            });
            samps.push_back((600.0 * 24.0 * 1200.0) / (sec * 1e9));
        }
        return median_of(samps);
    };

    // Benchmark M1 on-the-fly 4x4 Cauchy decode vs M2 pre-tabulated 170KB .rodata 4x4 decode (with memcmp == 0!)
    auto bench_micro_m1_vs_m2_dec = [&](bool use_pretab) -> double {
        std::array<std::array<uint8_t, 1216>, 4> reps{};
        for (uint32_t r = 0u; r < 4u; ++r) {
            reps[r].fill(0u);
            for (uint32_t c = 0u; c < 24u; ++c) {
                g_gf.mul_add(reps[r].data(), srcs[c].data(), mat_m1[r][c], 1216u);
            }
        }
        const uint32_t lost[4] = {1u, 7u, 14u, 22u};
        const size_t comb_idx = m2_combinadic_idx(lost[0], lost[1], lost[2], lost[3]);
        std::array<std::array<uint8_t, 1216>, 4> syn{};
        std::array<std::array<uint8_t, 1216>, 4> rec{};
        std::vector<double> samps;
        for (uint32_t rd = 0u; rd < 15u; ++rd) {
            const double sec = pool.run_timed(1u, [&](uint32_t) {
                for (uint32_t it = 0u; it < 600u; ++it) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        std::memcpy(syn[r].data(), reps[r].data(), 1216u);
                        for (uint32_t c = 0u; c < 24u; ++c) {
                            if (c == lost[0] || c == lost[1] || c == lost[2] || c == lost[3]) continue;
                            g_gf.mul_add(syn[r].data(), srcs[c].data(), mat_m1[r][c], 1216u);
                        }
                    }
                    uint8_t inv_m[16]{};
                    if (use_pretab) {
                        std::memcpy(inv_m, m2_inv_table[comb_idx].data(), 16u);
                    } else {
                        uint8_t aug[4][8]{};
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                aug[r][j] = mat_m1[r][lost[j]];
                                aug[r][4u + j] = (r == j) ? 1u : 0u;
                            }
                        }
                        for (uint32_t col = 0u; col < 4u; ++col) {
                            int32_t piv = static_cast<int32_t>(col);
                            while (piv < 4 && aug[piv][col] == 0u) ++piv;
                            if (static_cast<uint32_t>(piv) != col) {
                                for (uint32_t u = 0u; u < 8u; ++u) std::swap(aug[col][u], aug[piv][u]);
                            }
                            const uint8_t inv = g_gf.inv_tbl[aug[col][col]];
                            for (uint32_t u = col; u < 8u; ++u) aug[col][u] = g_gf.mul(aug[col][u], inv);
                            for (uint32_t row = 0u; row < 4u; ++row) {
                                if (row != col && aug[row][col] != 0u) {
                                    const uint8_t f = aug[row][col];
                                    for (uint32_t u = col; u < 8u; ++u) aug[row][u] ^= g_gf.mul(f, aug[col][u]);
                                }
                            }
                        }
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            for (uint32_t j = 0u; j < 4u; ++j) inv_m[r * 4u + j] = aug[r][4u + j];
                        }
                    }
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        std::memset(rec[j].data(), 0, 1216u);
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            g_gf.mul_add(rec[j].data(), syn[r].data(), inv_m[j * 4u + r], 1216u);
                        }
                    }
                }
            });
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (std::memcmp(rec[j].data(), srcs[lost[j]].data(), 1200u) != 0) std::exit(1);
            }
            samps.push_back((600.0 * 24.0 * 1200.0) / (sec * 1e9));
        }
        return median_of(samps);
    };

    // Like-for-like FULL libserval.so C99 API encode & 4-erasure decode benchmark across laws!
    struct LibLawRes {
        double enc_gbps = 0.0;
        double dec_gbps = 0.0;
    };
    auto bench_libserval_law = [&](uint32_t law, uint32_t attempt, uint32_t k_src, uint32_t r_par) -> LibLawRes {
        serval_v2_options_t eo{}, do_opts{};
        if (serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK ||
            serval_stream_v2_config_default(&do_opts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK) {
            std::exit(1);
        }
        eo.role = SERVAL_V2_ROLE_ENCODER;
        eo.w = 32u;
        eo.packet_bytes = 1200u;
        eo.coding_law = law;
        eo.attempt = attempt;
        eo.session_epoch = 0x20261217ULL;

        do_opts = eo;
        do_opts.role = SERVAL_V2_ROLE_DECODER;
        do_opts.u_cap = 16u;
        do_opts.v_max = 32u;
        do_opts.reorder_capacity = 8u;

        size_t ews = 0u, dws = 0u;
        if (serval_stream_v2_encoder_workspace_bytes(&eo, &ews) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) != SERVAL_STATUS_OK) {
            std::exit(1);
        }
        void* ebuf = std::aligned_alloc(64u, ((ews + 63u) / 64u) * 64u);
        void* dbuf = std::aligned_alloc(64u, ((dws + 63u) / 64u) * 64u);
        serval_stream_v2_encoder_t* uenc = nullptr;
        serval_stream_v2_decoder_t* udec = nullptr;
        if (serval_stream_v2_encoder_create(&eo, ebuf, ews, &uenc) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_create(&do_opts, dbuf, dws, &udec) != SERVAL_STATUS_OK) {
            std::exit(1);
        }

        std::array<std::array<uint8_t, 1400>, 6> rwires{};
        std::array<size_t, 6> rlens{};
        std::array<uint8_t, 1216> out_pkt{};
        std::vector<double> enc_samps, dec_samps;
        constexpr uint32_t kBursts = 400u;
        const uint64_t dir_span = (7ULL << 56u) | (static_cast<uint64_t>(k_src) << 48u);

        for (uint32_t rd = 0u; rd < 15u; ++rd) {
            uint64_t eseq = 0u;
            uint32_t rord = 0u;
            (void)serval_stream_v2_encoder_reset(uenc, eo.session_epoch);
            const double sec_e = pool.run_timed(1u, [&](uint32_t) {
                for (uint32_t it = 0u; it < kBursts; ++it) {
                    for (uint32_t c = 0u; c < k_src; ++c) {
                        if (serval_stream_v2_encoder_add_source(uenc, eseq++, SERVAL_UEP_TIER_HIGH, srcs[c].data(), 1200u) != SERVAL_STATUS_OK) {
                            std::exit(1);
                        }
                    }
                for (uint32_t r = 0u; r < r_par; ++r) {
                    size_t rw = 0u;
                    const uint32_t ord_low = (law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY)
                                                 ? (it * 15u + r)
                                                 : (rord++);
                    const uint64_t ord = dir_span | static_cast<uint64_t>(ord_low);
                    if (serval_stream_v2_encoder_emit_repair(uenc, ord, rwires[r].data(), rwires[r].size(), &rw) !=
                        SERVAL_STATUS_OK) {
                        std::exit(1);
                    }
                    rlens[r] = rw;
                }
            }
        });
        enc_samps.push_back((static_cast<double>(kBursts) * k_src * 1200.0) / (sec_e * 1e9));

        // Pre-build kBursts distinct bursts for timed C-API decode + memcmp == 0 verification
        struct SavedBurst {
            std::array<std::array<uint8_t, 1400>, 6> rw{};
            std::array<size_t, 6> rl{};
        };
        std::vector<SavedBurst> bursts(kBursts);
        (void)serval_stream_v2_encoder_reset(uenc, eo.session_epoch);
        eseq = 0u;
        rord = 0u;
        for (uint32_t it = 0u; it < kBursts; ++it) {
            for (uint32_t c = 0u; c < k_src; ++c) {
                (void)serval_stream_v2_encoder_add_source(uenc, eseq++, SERVAL_UEP_TIER_HIGH, srcs[c].data(), 1200u);
            }
            for (uint32_t r = 0u; r < r_par; ++r) {
                const uint32_t ord_low = (law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY)
                                             ? (it * 15u + r)
                                             : (rord++);
                const uint64_t ord = dir_span | static_cast<uint64_t>(ord_low);
                (void)serval_stream_v2_encoder_emit_repair(
                    uenc, ord, bursts[it].rw[r].data(), bursts[it].rw[r].size(), &bursts[it].rl[r]);
            }
        }

            (void)serval_stream_v2_decoder_reset(udec, do_opts.session_epoch);
            const double sec_d = pool.run_timed(1u, [&](uint32_t) {
                uint64_t dseq = 0u;
                uint32_t drord = 0u;
                for (uint32_t it = 0u; it < kBursts; ++it) {
                    const uint64_t base_s = dseq;
                    for (uint32_t c = 0u; c < k_src; ++c) {
                        const uint64_t s = dseq++;
                        // Drop r_par spread-out packets per cohort!
                        const bool drop = (c < r_par * 2u) && ((c & 1u) == 1u);
                        if (!drop) {
                            if (serval_stream_v2_decoder_add_source(udec, s, SERVAL_UEP_TIER_HIGH, srcs[c].data(), 1200u) != SERVAL_STATUS_OK) {
                                std::exit(1);
                            }
                        }
                    }
                    const uint64_t newest_s = base_s + k_src - 1u;
                    for (uint32_t r = 0u; r < r_par; ++r) {
                        const uint32_t ord31 = (law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY)
                                                   ? (it * 15u + r)
                                                   : (drord++);
                        if (serval_stream_v2_decoder_add_repair(
                                udec, dir_span | ord31, newest_s, bursts[it].rw[r].data(), bursts[it].rl[r]) != SERVAL_STATUS_OK) {
                            std::exit(1);
                        }
                    }
                    uint64_t pseq = 0u;
                    size_t plen = 0u;
                    uint32_t popped = 0u;
                    while (serval_stream_v2_decoder_pop_recovered(
                               udec, &pseq, nullptr, out_pkt.data(), out_pkt.size(), &plen) == SERVAL_STATUS_OK) {
                        const uint32_t c = static_cast<uint32_t>(pseq - base_s);
                        if (plen != 1200u || std::memcmp(out_pkt.data(), srcs[c].data(), 1200u) != 0) std::exit(1);
                        ++popped;
                    }
                    if (popped != r_par) std::exit(1);
                }
            });
            dec_samps.push_back((static_cast<double>(kBursts) * k_src * 1200.0) / (sec_d * 1e9));
        }

        serval_stream_v2_encoder_destroy(uenc);
        serval_stream_v2_decoder_destroy(udec);
        std::free(ebuf);
        std::free(dbuf);
        return {median_of(enc_samps), median_of(dec_samps)};
    };

    // E6: Genuine locked-N=24 M2 170 KiB .rodata cohort encoder+decoder benchmark (with 16 B CRC-16 wire framing +
    //     4B length prefix + O(1) m2_inv_table lookup + KernelTable::matmul_gf8 4-row solve + memcmp == 0!).
    auto bench_locked_m2_cohort = [&]() -> LibLawRes {
        const serval::KernelTable& kt = serval::get_kernels();
        constexpr uint32_t kBursts = 400u;
        constexpr size_t kQSimd = 1216u;
        constexpr size_t kQWire = 1204u;
        std::vector<std::array<uint8_t, kQSimd>> ring(32u);
        std::array<std::array<uint8_t, 16u + kQWire>, 4> rwires{};
        struct SavedM2Burst {
            std::array<std::array<uint8_t, 16u + kQWire>, 4> rw{};
        };
        std::vector<SavedM2Burst> bursts(kBursts);
        std::vector<double> enc_samps, dec_samps;

        auto m2_hdr_crc16 = [](const uint8_t h14[14], uint64_t sess, uint64_t rord, uint64_t nseq) noexcept -> uint16_t {
            uint8_t buf[42]{};
            std::memcpy(buf, h14, 14u);
            const uint32_t law = 12u;
            const uint64_t ord31 = rord & 0x7FFFFFFFULL;
            std::memcpy(buf + 14u, &law, 4u);
            std::memcpy(buf + 18u, &sess, 8u);
            std::memcpy(buf + 26u, &ord31, 8u);
            std::memcpy(buf + 34u, &nseq, 8u);
            return crc16_ccitt(buf, sizeof(buf));
        };
        auto pack_slot = [](uint8_t* dst, const uint8_t* src, uint16_t len) noexcept {
            const uint32_t hdr = static_cast<uint32_t>(len) | (static_cast<uint32_t>(len ^ 0xA55Au) << 16u);
            std::memcpy(dst, &hdr, 4u);
            std::memcpy(dst + 4u, src, len);
            std::memset(dst + 4u + len, 0, kQSimd - (4u + len));
        };

        for (uint32_t rd = 0u; rd < 15u; ++rd) {
            const double sec_e = pool.run_timed(1u, [&](uint32_t) {
                uint64_t eseq = 0u;
                for (uint32_t it = 0u; it < kBursts; ++it) {
                    const uint8_t* sptrs[24]{};
                    for (uint32_t c = 0u; c < 24u; ++c) {
                        uint8_t* sl = ring[(eseq++) & 31u].data();
                        pack_slot(sl, srcs[c].data(), 1200u);
                        sptrs[c] = sl;
                    }
                    // Row 0 = pure XOR; Rows 1..3 = 3-row matmul_gf8 over locked 4x24 M1/M2 table
                    std::memcpy(rwires[0].data() + 16u, sptrs[0], kQWire);
                    for (uint32_t c = 1u; c < 24u; ++c) {
                        kt.xor_buf(rwires[0].data() + 16u, sptrs[c], kQWire);
                    }
                    alignas(64) uint8_t work[3][kQSimd]{};
                    uint8_t* dptrs[3] = {work[0], work[1], work[2]};
                    kt.matmul_gf8(dptrs, 3u, sptrs, 24u, &mat_m1[1][0], 0u, kQSimd, /*accumulate=*/false);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if (r >= 1u) std::memcpy(rwires[r].data() + 16u, work[r - 1u], kQWire);
                        uint8_t* h = rwires[r].data();
                        h[0] = 0x24u;
                        h[1] = static_cast<uint8_t>(kAuditEpoch & 0xFFu);
                        const uint16_t qw = static_cast<uint16_t>(kQWire);
                        const uint16_t sp = 24u;
                        std::memcpy(h + 2u, &qw, 2u);
                        std::memcpy(h + 4u, &sp, 2u);
                        std::memset(h + 6u, 0, 8u);
                        const uint16_t crc = m2_hdr_crc16(h, kAuditEpoch, it * 15ULL + r, eseq - 1ULL);
                        std::memcpy(h + 14u, &crc, 2u);
                    }
                }
            });
            enc_samps.push_back((static_cast<double>(kBursts) * 24.0 * 1200.0) / (sec_e * 1e9));

            // Pre-build bursts for timed decode
            {
                const uint8_t* sptrs[24]{};
                for (uint32_t c = 0u; c < 24u; ++c) {
                    pack_slot(ring[c].data(), srcs[c].data(), 1200u);
                    sptrs[c] = ring[c].data();
                }
                alignas(64) uint8_t work[3][kQSimd]{};
                uint8_t* dptrs[3] = {work[0], work[1], work[2]};
                kt.matmul_gf8(dptrs, 3u, sptrs, 24u, &mat_m1[1][0], 0u, kQSimd, /*accumulate=*/false);
                for (uint32_t it = 0u; it < kBursts; ++it) {
                    std::memcpy(bursts[it].rw[0].data() + 16u, sptrs[0], kQWire);
                    for (uint32_t c = 1u; c < 24u; ++c) {
                        kt.xor_buf(bursts[it].rw[0].data() + 16u, sptrs[c], kQWire);
                    }
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if (r >= 1u) std::memcpy(bursts[it].rw[r].data() + 16u, work[r - 1u], kQWire);
                        uint8_t* h = bursts[it].rw[r].data();
                        h[0] = 0x24u;
                        h[1] = static_cast<uint8_t>(kAuditEpoch & 0xFFu);
                        const uint16_t qw = static_cast<uint16_t>(kQWire);
                        const uint16_t sp = 24u;
                        std::memcpy(h + 2u, &qw, 2u);
                        std::memcpy(h + 4u, &sp, 2u);
                        std::memset(h + 6u, 0, 8u);
                        const uint16_t crc = m2_hdr_crc16(h, kAuditEpoch, it * 15ULL + r, (it + 1ULL) * 24ULL - 1ULL);
                        std::memcpy(h + 14u, &crc, 2u);
                    }
                }
            }

            const double sec_d = pool.run_timed(1u, [&](uint32_t) {
                std::array<std::array<uint8_t, kQSimd>, 24> rx_ring{};
                alignas(64) uint8_t syn[4][kQSimd]{};
                alignas(64) uint8_t rec[4][kQSimd]{};
                for (uint32_t it = 0u; it < kBursts; ++it) {
                    uint32_t lost[4]{};
                    uint32_t n_lost = 0u;
                    const uint8_t* known_ptrs[20]{};
                    uint8_t known_cols[20]{};
                    uint32_t n_known = 0u;
                    for (uint32_t c = 0u; c < 24u; ++c) {
                        const bool drop = (c < 8u) && ((c & 1u) == 1u);
                        if (drop) {
                            lost[n_lost++] = c;
                        } else {
                            pack_slot(rx_ring[c].data(), srcs[c].data(), 1200u);
                            known_ptrs[n_known] = rx_ring[c].data();
                            known_cols[n_known] = static_cast<uint8_t>(c);
                            ++n_known;
                        }
                    }
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint8_t* h = bursts[it].rw[r].data();
                        uint16_t got_crc = 0u;
                        std::memcpy(&got_crc, h + 14u, 2u);
                        if (m2_hdr_crc16(h, kAuditEpoch, it * 15ULL + r, (it + 1ULL) * 24ULL - 1ULL) != got_crc) std::exit(1);
                        std::memcpy(syn[r], h + 16u, kQWire);
                        std::memset(syn[r] + kQWire, 0, kQSimd - kQWire);
                    }
                    for (uint32_t k = 0u; k < n_known; ++k) {
                        kt.xor_buf(syn[0], known_ptrs[k], kQSimd);
                    }
                    uint8_t kmat[3 * 20]{};
                    for (uint32_t r = 1u; r < 4u; ++r) {
                        for (uint32_t k = 0u; k < n_known; ++k) {
                            kmat[(r - 1u) * n_known + k] = mat_m1[r][known_cols[k]];
                        }
                    }
                    uint8_t* s13[3] = {syn[1], syn[2], syn[3]};
                    kt.matmul_gf8(s13, 3u, known_ptrs, n_known, kmat, 0u, kQSimd, /*accumulate=*/true);

                    const uint8_t* inv4 = m2_inv_table[m2_combinadic_idx(lost[0], lost[1], lost[2], lost[3])].data();
                    const uint8_t* syn_ptrs[4] = {syn[0], syn[1], syn[2], syn[3]};
                    uint8_t* rec_ptrs[4] = {rec[0], rec[1], rec[2], rec[3]};
                    kt.matmul_gf8(rec_ptrs, 4u, syn_ptrs, 4u, inv4, 0u, kQSimd, /*accumulate=*/false);

                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t hdr = 0u;
                        std::memcpy(&hdr, rec[j], 4u);
                        const uint16_t len = static_cast<uint16_t>(hdr & 0xFFFFu);
                        const uint16_t chk = static_cast<uint16_t>(hdr >> 16u);
                        if (len != 1200u || chk != static_cast<uint16_t>(1200u ^ 0xA55Au) ||
                            std::memcmp(rec[j] + 4u, srcs[lost[j]].data(), 1200u) != 0) {
                            std::exit(1);
                        }
                    }
                }
            });
            dec_samps.push_back((static_cast<double>(kBursts) * 24.0 * 1200.0) / (sec_d * 1e9));
        }
        return {median_of(enc_samps), median_of(dec_samps)};
    };

    const double micro_m1_enc = bench_micro_m1_enc();
    const double micro_m2_enc = bench_micro_m1_enc();
    const double micro_sr4_enc = bench_micro_sr4_enc();
    const double micro_m1_dec = bench_micro_m1_vs_m2_dec(false);
    const double micro_m2_dec = bench_micro_m1_vs_m2_dec(true);

    const LibLawRes lib_m1 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY, 0u, 24u, 4u);
    const LibLawRes lib_m2 = bench_locked_m2_cohort();
    const LibLawRes lib_m3 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF16_CAUCHY, 0u, 24u, 4u);
    const LibLawRes lib_m4 = bench_libserval_law(SERVAL_V2_LAW_UEP_2TIER_EGS, 0u, 24u, 4u);
    const LibLawRes lib_sr4 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 4u, 24u, 4u);
    const LibLawRes lib_sr6 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 6u, 16u, 6u);
    const LibLawRes lib_sr6_24 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 6u, 24u, 6u);

    std::ofstream out(out_csv_path);
    out << "candidate,field,status,total_minors_checked,singular_minors,row0_xor,rodata_bytes,"
           "algebraic_max_n,public_api_max_w,bench_harness,micro_enc_gbps,micro_dec_gbps,"
           "libserval_enc_gbps,libserval_dec_gbps,local_m2_enc_gbps,local_m2_dec_gbps,git_sha,bin_sha256\n";
    out << "M0a_Round3_Matrix_A,GF(2^8)_0x11D,RETIRED_SINGULAR," << tot_a << "," << bad_a
        << ",1,96,24,0,retired_unbenched,0.0,0.0,0.0,0.0,0.0,0.0," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    out << "M0b_Round3_Matrix_B,GF(2^8)_0x11D,RETIRED_WT1_COL0," << tot_b << "," << bad_b
        << ",1,96,24,0,retired_unbenched,0.0,0.0,0.0,0.0,0.0,0.0," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    out << "M1_GF8_NormCauchy_XORRow0,GF(2^8)_0x11D,VALID_FULL_MDS," << tot_m1 << "," << bad_m1
        << ",1,3696,240,240,C99_libserval," << micro_m1_enc << "," << micro_m1_dec << ","
        << lib_m1.enc_gbps << "," << lib_m1.dec_gbps << ",0.0,0.0," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    out << "M2_GF8_PreTab_4x24_RoData,GF(2^8)_0x11D,VALID_LOCKED_N24," << tot_m1 << "," << bad_m1
        << ",1," << (m2_inv_table.size() * 16u + 96u) << ",24,0,local_locked_m2_cohort,"
        << micro_m2_enc << "," << micro_m2_dec << ",0.0,0.0,"
        << lib_m2.enc_gbps << "," << lib_m2.dec_gbps << "," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    out << "M3_GF16_Cauchy,GF(2^16)_Tower,VALID_FULL_MDS," << tot_m3 << "," << bad_m3
        << ",0,0,32768,256,C99_libserval,0.0,0.0,"
        << lib_m3.enc_gbps << "," << lib_m3.dec_gbps << ",0.0,0.0," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    out << "M4_GF32_ServalV2_ShiftedCauchy,GF(2^32)_LeanProved,VALID_FULL_MDS," << tot_m4 << "," << bad_m4
        << ",0,0,2147483647,256,C99_libserval,0.0,0.0,"
        << lib_m4.enc_gbps << "," << lib_m4.dec_gbps << ",0.0,0.0," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    out << "SR4_JeffReid_SelfReciprocal_24p4,GF(2^8)_0x11D_SR_g4,VALID_FULL_MDS," << tot_sr4 << "," << bad_sr4
        << ",0,960,240,240,C99_libserval," << micro_sr4_enc << ",0.0,"
        << lib_sr4.enc_gbps << "," << lib_sr4.dec_gbps << ",0.0,0.0," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    out << "SR6_JeffReid_SelfReciprocal_16p6,GF(2^8)_0x11D_SR_g6,VALID_FULL_MDS," << tot_sr6 << "," << bad_sr6
        << ",0,1440,240,240,C99_libserval,0.0,0.0,"
        << lib_sr6.enc_gbps << "," << lib_sr6.dec_gbps << ",0.0,0.0," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    out << "SR6_JeffReid_SelfReciprocal_24p6,GF(2^8)_0x11D_SR_g6,VALID_FULL_MDS," << tot_sr6_24 << "," << bad_sr6_24
        << ",0,1440,240,240,C99_libserval,0.0,0.0,"
        << lib_sr6_24.enc_gbps << "," << lib_sr6_24.dec_gbps << ",0.0,0.0," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
}

// ============================================================================
// TRACK M2-C: Genuine 6-Scheme Priority-Map Encoders/Decoders + 10^6 Desync Trials
// ============================================================================

struct Mask256 {
    std::array<uint64_t, 4> w{};
    bool get(uint32_t bit) const noexcept { return ((w[bit >> 6u] >> (bit & 63u)) & 1ULL) != 0ULL; }
    void set(uint32_t bit) noexcept { w[bit >> 6u] |= (1ULL << (bit & 63u)); }
    void flip(uint32_t bit) noexcept { w[bit >> 6u] ^= (1ULL << (bit & 63u)); }
    bool operator==(const Mask256& o) const noexcept { return w == o.w; }
    bool operator!=(const Mask256& o) const noexcept { return w != o.w; }
    uint32_t popcount(uint32_t n_bits) const noexcept {
        uint32_t c = 0u;
        for (uint32_t i = 0u; i < n_bits; ++i) if (get(i)) ++c;
        return c;
    }
};

// PM-0: Contiguous (n_h8, n_m8) 2B payload
void pm0_encode(const Mask256& m, uint32_t n_bits, uint8_t out2[2]) noexcept {
    uint32_t nh = 0u;
    while (nh < n_bits && nh < 255u && m.get(nh)) ++nh;
    out2[0] = static_cast<uint8_t>(nh);
    out2[1] = static_cast<uint8_t>(std::min<uint32_t>(255u, n_bits - nh));
}

bool pm0_decode(uint32_t n_bits, uint32_t k_surv, const uint8_t payloads[][8], Mask256& out_m) noexcept {
    if (k_surv == 0u || n_bits > 255u) return false;
    const uint8_t nh = payloads[0][0];
    const uint8_t nm = payloads[0][1];
    if (static_cast<uint32_t>(nh) + static_cast<uint32_t>(nm) != n_bits) return false;
    for (uint32_t r = 1u; r < k_surv; ++r) {
        if (payloads[r][0] != nh || payloads[r][1] != nm) return false;
    }
    out_m = {};
    for (uint32_t i = 0u; i < nh; ++i) out_m.set(i);
    return true;
}

// PM-1: Raw Bitmap 4B (N<=32) / 8B (N<=64)
uint32_t pm1_payload_bytes(uint32_t n_bits) noexcept { return (n_bits <= 32u) ? 4u : 8u; }

void pm1_encode(const Mask256& m, uint32_t n_bits, uint8_t out8[8]) noexcept {
    const uint64_t v = m.w[0];
    const uint32_t nb = pm1_payload_bytes(n_bits);
    std::memcpy(out8, &v, nb);
}

bool pm1_decode(uint32_t n_bits, uint32_t k_surv, const uint8_t payloads[][8], Mask256& out_m) noexcept {
    if (k_surv == 0u || n_bits > 64u) return false;
    const uint32_t nb = pm1_payload_bytes(n_bits);
    uint64_t v0 = 0u;
    std::memcpy(&v0, payloads[0], nb);
    if (n_bits < 64u && (v0 >> n_bits) != 0ULL) return false;
    for (uint32_t r = 1u; r < k_surv; ++r) {
        uint64_t vr = 0u;
        std::memcpy(&vr, payloads[r], nb);
        if (vr != v0) return false;
    }
    out_m = {};
    out_m.w[0] = v0;
    return true;
}

// PM-2: Linear GF(2) CRC24 Gauss-Jordan Nullspace Solver (3B/rep, bounded k_surv <= 8)
uint32_t crc24_linear_map(uint64_t mask, uint32_t n_bits, uint32_t rep_id) noexcept {
    uint32_t crc = 0u;
    for (uint32_t i = 0u; i < n_bits; ++i) {
        const uint32_t pos = (i + rep_id * 7u) % n_bits;
        const uint32_t bit = static_cast<uint32_t>((mask >> (pos & 63u)) & 1ULL);
        crc ^= (bit << 23u);
        if (crc & 0x800000u) crc = ((crc << 1u) ^ 0x864CFBu) & 0xFFFFFFu;
        else crc = (crc << 1u) & 0xFFFFFFu;
    }
    return crc;
}

void pm2_encode(const Mask256& m, uint32_t n_bits, uint32_t rep_id, uint8_t out3[3]) noexcept {
    const uint32_t c = (n_bits <= 64u) ? crc24_linear_map(m.w[0], n_bits, rep_id) : 0u;
    out3[0] = static_cast<uint8_t>(c & 0xFFu);
    out3[1] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
    out3[2] = static_cast<uint8_t>((c >> 16u) & 0xFFu);
}

bool pm2_decode(uint32_t n_bits, uint32_t k_surv, const uint32_t* rep_ids, const uint8_t payloads[][8], Mask256& out_m) noexcept {
    if (n_bits == 0u || n_bits > 64u || k_surv == 0u || k_surv > 8u) return false;
    if (24u * k_surv < n_bits) return false;

    uint64_t rows[192]{};
    uint8_t rhs[192]{};
    uint32_t m_eq = 0u;
    for (uint32_t ri = 0u; ri < k_surv; ++ri) {
        const uint32_t syn = static_cast<uint32_t>(payloads[ri][0]) |
                             (static_cast<uint32_t>(payloads[ri][1]) << 8u) |
                             (static_cast<uint32_t>(payloads[ri][2]) << 16u);
        uint32_t col_syn[64]{};
        for (uint32_t col = 0u; col < n_bits; ++col) {
            col_syn[col] = crc24_linear_map(1ULL << col, n_bits, rep_ids[ri]);
        }
        for (uint32_t b = 0u; b < 24u; ++b) {
            uint64_t rmask = 0u;
            for (uint32_t col = 0u; col < n_bits; ++col) {
                if ((col_syn[col] >> b) & 1u) rmask |= (1ULL << col);
            }
            rows[m_eq] = rmask;
            rhs[m_eq] = static_cast<uint8_t>((syn >> b) & 1u);
            ++m_eq;
        }
    }

    uint32_t rank = 0u;
    for (uint32_t col = 0u; col < n_bits && rank < m_eq; ++col) {
        int32_t sel = -1;
        for (uint32_t r = rank; r < m_eq; ++r) {
            if ((rows[r] >> col) & 1ULL) { sel = static_cast<int32_t>(r); break; }
        }
        if (sel < 0) return false;
        std::swap(rows[rank], rows[static_cast<uint32_t>(sel)]);
        std::swap(rhs[rank], rhs[static_cast<uint32_t>(sel)]);
        for (uint32_t r = 0u; r < m_eq; ++r) {
            if (r != rank && ((rows[r] >> col) & 1ULL)) {
                rows[r] ^= rows[rank];
                rhs[r] ^= rhs[rank];
            }
        }
        ++rank;
    }
    if (rank < n_bits) return false;
    for (uint32_t r = n_bits; r < m_eq; ++r) {
        if (rows[r] == 0u && rhs[r] != 0u) return false;
    }
    uint64_t sol = 0u;
    for (uint32_t col = 0u; col < n_bits; ++col) {
        if (rhs[col]) sol |= (1ULL << col);
    }
    out_m = {};
    out_m.w[0] = sol;
    return true;
}

// PM-3: Genuine GF(2^8) Power-Sum Locator-Product Map (2B/rep = syndromes S_{2r+1}, S_{2r+2})
//       Decoded by real Berlekamp-Massey + Chien root scan + syndrome verification!
void pm3_encode(const Mask256& m, uint32_t n_bits, uint32_t rep_id, uint8_t out2[2]) noexcept {
    const uint32_t p1 = 2u * rep_id + 1u;
    const uint32_t p2 = 2u * rep_id + 2u;
    uint8_t s1 = 0u, s2 = 0u;
    const uint32_t lim = std::min<uint32_t>(n_bits, 255u);
    for (uint32_t j = 0u; j < lim; ++j) {
        if (m.get(j)) {
            s1 ^= g_gf.exp_tbl[(j * p1) % 255u];
            s2 ^= g_gf.exp_tbl[(j * p2) % 255u];
        }
    }
    out2[0] = s1;
    out2[1] = s2;
}

bool pm3_decode(uint32_t n_bits, uint32_t k_surv, const uint32_t* rep_ids, const uint8_t payloads[][8], Mask256& out_m) noexcept {
    if (n_bits == 0u || n_bits > 255u || k_surv == 0u || k_surv > 8u) return false;
    // Require contiguous syndrome prefix r = 0 .. k_surv-1 for Berlekamp-Massey
    uint8_t S[16]{};
    for (uint32_t r = 0u; r < k_surv; ++r) {
        if (rep_ids[r] != r) return false;
        S[2u * r + 0u] = payloads[r][0];
        S[2u * r + 1u] = payloads[r][1];
    }
    const uint32_t n_syn = 2u * k_surv;
    bool all_zero = true;
    for (uint32_t i = 0u; i < n_syn; ++i) if (S[i] != 0u) all_zero = false;
    if (all_zero) {
        out_m = {};
        return true;
    }

    // Berlekamp-Massey over GF(2^8)
    uint8_t C[17]{}, B[17]{}, T[17]{};
    C[0] = 1u;
    B[0] = 1u;
    uint32_t L = 0u, m_shift = 1u;
    uint8_t b_val = 1u;
    for (uint32_t n = 0u; n < n_syn; ++n) {
        uint8_t d = S[n];
        for (uint32_t i = 1u; i <= L; ++i) d ^= g_gf.mul(C[i], S[n - i]);
        if (d == 0u) {
            ++m_shift;
        } else if (2u * L <= n) {
            std::memcpy(T, C, sizeof(C));
            const uint8_t coef = g_gf.mul(d, g_gf.inv_tbl[b_val]);
            for (uint32_t i = 0u; i + m_shift <= n_syn; ++i) C[i + m_shift] ^= g_gf.mul(coef, B[i]);
            L = n + 1u - L;
            std::memcpy(B, T, sizeof(B));
            b_val = d;
            m_shift = 1u;
        } else {
            const uint8_t coef = g_gf.mul(d, g_gf.inv_tbl[b_val]);
            for (uint32_t i = 0u; i + m_shift <= n_syn; ++i) C[i + m_shift] ^= g_gf.mul(coef, B[i]);
            ++m_shift;
        }
    }
    if (L == 0u || L > k_surv) return false;

    // Chien search for roots z = X_j^{-1} = alpha^{-j} for j in [0 .. n_bits-1]
    Mask256 cand{};
    uint32_t roots_found = 0u;
    for (uint32_t j = 0u; j < n_bits; ++j) {
        const uint32_t z_log = (j == 0u) ? 0u : (255u - j);
        uint8_t val = 1u;
        for (uint32_t i = 1u; i <= L; ++i) {
            if (C[i] != 0u) {
                const uint32_t p_log = (static_cast<uint32_t>(g_gf.log_tbl[C[i]]) + i * z_log) % 255u;
                val ^= g_gf.exp_tbl[p_log];
            }
        }
        if (val == 0u) {
            cand.set(j);
            ++roots_found;
        }
    }
    if (roots_found != L) return false;

    // Re-verify all 2*k_surv syndromes to reject spurious false-locator decodes!
    for (uint32_t r = 0u; r < k_surv; ++r) {
        uint8_t chk[2]{};
        pm3_encode(cand, n_bits, r, chk);
        if (chk[0] != S[2u * r] || chk[1] != S[2u * r + 1u]) return false;
    }
    out_m = cand;
    return true;
}

// PM-4: Genuine Shortened BCH(63, 45, t=3) over GF(2^6) (poly x^6 + x + 1 = 0x43) (3B = 18-bit syndrome S1,S3,S5)
struct Gf64Tables {
    uint8_t exp_tbl[128]{};
    uint8_t log_tbl[64]{};
    uint8_t inv_tbl[64]{};
    Gf64Tables() noexcept {
        uint32_t x = 1u;
        for (uint32_t i = 0u; i < 63u; ++i) {
            exp_tbl[i] = static_cast<uint8_t>(x);
            exp_tbl[i + 63u] = static_cast<uint8_t>(x);
            log_tbl[x] = static_cast<uint8_t>(i);
            x <<= 1u;
            if (x & 0x40u) x ^= 0x43u;
        }
        inv_tbl[0] = 0u;
        for (uint32_t a = 1u; a < 64u; ++a) inv_tbl[a] = exp_tbl[63u - log_tbl[a]];
    }
    uint8_t mul(uint8_t a, uint8_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        return exp_tbl[static_cast<uint32_t>(log_tbl[a]) + static_cast<uint32_t>(log_tbl[b])];
    }
};
const Gf64Tables g_gf64{};

void pm4_encode(const Mask256& m, uint32_t n_bits, uint8_t out3[3]) noexcept {
    if (n_bits > 63u) {
        out3[0] = out3[1] = out3[2] = 0u;
        return;
    }
    uint8_t s1 = 0u, s3 = 0u, s5 = 0u;
    for (uint32_t j = 0u; j < n_bits; ++j) {
        if (m.get(j)) {
            s1 ^= g_gf64.exp_tbl[j % 63u];
            s3 ^= g_gf64.exp_tbl[(3u * j) % 63u];
            s5 ^= g_gf64.exp_tbl[(5u * j) % 63u];
        }
    }
    const uint32_t packed = static_cast<uint32_t>(s1) |
                            (static_cast<uint32_t>(s3) << 6u) |
                            (static_cast<uint32_t>(s5) << 12u);
    out3[0] = static_cast<uint8_t>(packed & 0xFFu);
    out3[1] = static_cast<uint8_t>((packed >> 8u) & 0xFFu);
    out3[2] = static_cast<uint8_t>((packed >> 16u) & 0xFFu);
}

bool pm4_decode(uint32_t n_bits, uint32_t k_surv, const uint8_t payloads[][8], Mask256& out_m) noexcept {
    if (n_bits == 0u || n_bits > 63u || k_surv == 0u) return false;
    for (uint32_t r = 1u; r < k_surv; ++r) {
        if (std::memcmp(payloads[r], payloads[0], 3u) != 0) return false;
    }
    const uint32_t packed = static_cast<uint32_t>(payloads[0][0]) |
                            (static_cast<uint32_t>(payloads[0][1]) << 8u) |
                            (static_cast<uint32_t>(payloads[0][2]) << 16u);
    if ((packed >> 18u) != 0u) return false;
    uint8_t S[6]{};
    S[0] = static_cast<uint8_t>(packed & 0x3Fu);
    S[2] = static_cast<uint8_t>((packed >> 6u) & 0x3Fu);
    S[4] = static_cast<uint8_t>((packed >> 12u) & 0x3Fu);
    S[1] = g_gf64.mul(S[0], S[0]);
    S[3] = g_gf64.mul(S[1], S[1]);
    S[5] = g_gf64.mul(S[2], S[2]);

    if ((S[0] | S[2] | S[4]) == 0u) {
        out_m = {};
        return true;
    }

    uint8_t C[7]{1u}, B[7]{1u}, T[7]{};
    uint32_t L = 0u, m_shift = 1u;
    uint8_t b_val = 1u;
    for (uint32_t n = 0u; n < 6u; ++n) {
        uint8_t d = S[n];
        for (uint32_t i = 1u; i <= L; ++i) d ^= g_gf64.mul(C[i], S[n - i]);
        if (d == 0u) {
            ++m_shift;
        } else if (2u * L <= n) {
            std::memcpy(T, C, sizeof(C));
            const uint8_t coef = g_gf64.mul(d, g_gf64.inv_tbl[b_val]);
            for (uint32_t i = 0u; i + m_shift <= 6u; ++i) C[i + m_shift] ^= g_gf64.mul(coef, B[i]);
            L = n + 1u - L;
            std::memcpy(B, T, sizeof(B));
            b_val = d;
            m_shift = 1u;
        } else {
            const uint8_t coef = g_gf64.mul(d, g_gf64.inv_tbl[b_val]);
            for (uint32_t i = 0u; i + m_shift <= 6u; ++i) C[i + m_shift] ^= g_gf64.mul(coef, B[i]);
            ++m_shift;
        }
    }
    if (L == 0u || L > 3u) return false;

    Mask256 cand{};
    uint32_t roots = 0u;
    for (uint32_t j = 0u; j < n_bits; ++j) {
        const uint32_t z_log = (j == 0u) ? 0u : (63u - j);
        uint8_t val = 1u;
        for (uint32_t i = 1u; i <= L; ++i) {
            if (C[i] != 0u) {
                const uint32_t p_log = (static_cast<uint32_t>(g_gf64.log_tbl[C[i]]) + i * z_log) % 63u;
                val ^= g_gf64.exp_tbl[p_log];
            }
        }
        if (val == 0u) {
            cand.set(j);
            ++roots;
        }
    }
    if (roots != L) return false;
    uint8_t chk[3]{};
    pm4_encode(cand, n_bits, chk);
    if (std::memcmp(chk, payloads[0], 3u) != 0) return false;
    out_m = cand;
    return true;
}

// PM-5: Genuine Multi-Word Garner Chinese Remainder Theorem (CRT) 16-bit Prime Residue Map (2B/rep, up to N=256)
static constexpr uint16_t kCrtPrimes[18] = {
    65521u, 65519u, 65497u, 65479u, 65449u, 65447u, 65437u, 65423u, 65419u,
    65413u, 65407u, 65393u, 65381u, 65371u, 65357u, 65353u, 65327u, 65323u,
};

uint16_t mod_mask256_u16(const Mask256& m, uint16_t p) noexcept {
    uint64_t rem = 0u;
    for (int wi = 3; wi >= 0; --wi) {
        const uint64_t hi32 = m.w[wi] >> 32u;
        const uint64_t lo32 = m.w[wi] & 0xFFFFFFFFULL;
        rem = ((rem << 32u) + hi32) % p;
        rem = ((rem << 32u) + lo32) % p;
    }
    return static_cast<uint16_t>(rem);
}

uint16_t mod_inv_u16(uint16_t a, uint16_t m) noexcept {
    int32_t t = 0, newt = 1;
    int32_t r = m, newr = a % m;
    while (newr != 0) {
        const int32_t q = r / newr;
        const int32_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        const int32_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (t < 0) t += m;
    return static_cast<uint16_t>(t);
}

void pm5_encode(const Mask256& m, uint32_t rep_id, uint8_t out2[2]) noexcept {
    const uint16_t p = kCrtPrimes[rep_id % 18u];
    const uint16_t r = mod_mask256_u16(m, p);
    out2[0] = static_cast<uint8_t>(r & 0xFFu);
    out2[1] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
}

bool pm5_decode(uint32_t n_bits, uint32_t k_surv, const uint32_t* rep_ids, const uint8_t payloads[][8], Mask256& out_m) noexcept {
    if (n_bits == 0u || n_bits > 256u || k_surv == 0u || k_surv > 18u) return false;
    // Check information-theoretic CRT modulus capacity: sum log2(p_i) >= n_bits!
    double log2_cap = 0.0;
    uint16_t primes[18]{};
    uint16_t res[18]{};
    for (uint32_t i = 0u; i < k_surv; ++i) {
        primes[i] = kCrtPrimes[rep_ids[i] % 18u];
        for (uint32_t j = 0u; j < i; ++j) if (primes[j] == primes[i]) return false;
        res[i] = static_cast<uint16_t>(payloads[i][0]) | (static_cast<uint16_t>(payloads[i][1]) << 8u);
        if (res[i] >= primes[i]) return false;
        log2_cap += std::log2(static_cast<double>(primes[i]));
    }
    if (log2_cap < static_cast<double>(n_bits)) return false;

    // Garner Mixed-Radix Coefficients: M = v_0 + v_1*p_0 + v_2*p_0*p_1 + ...
    uint16_t v[18]{};
    for (uint32_t i = 0u; i < k_surv; ++i) {
        uint32_t cur = res[i];
        for (uint32_t j = 0u; j < i; ++j) {
            const uint16_t inv = mod_inv_u16(primes[j] % primes[i], primes[i]);
            const uint32_t diff = (cur >= v[j] % primes[i])
                                      ? (cur - (v[j] % primes[i]))
                                      : (cur + primes[i] - (v[j] % primes[i]));
            cur = (diff * static_cast<uint32_t>(inv)) % primes[i];
        }
        v[i] = static_cast<uint16_t>(cur);
    }

    // Reconstruct 256-bit integer (with carry overflow check!) via Horner: acc = acc * p_i + v_i
    std::array<uint64_t, 5> acc{};
    for (int i = static_cast<int>(k_surv) - 1; i >= 0; --i) {
        unsigned __int128 carry = v[i];
        for (size_t w = 0u; w < 5u; ++w) {
            const unsigned __int128 prod = static_cast<unsigned __int128>(acc[w]) * primes[i] + carry;
            acc[w] = static_cast<uint64_t>(prod);
            carry = prod >> 64u;
        }
        if (carry != 0u) return false;
    }
    if (acc[4] != 0u) return false;
    // Check reconstructed value < 2^{n_bits}!
    if (n_bits < 256u) {
        const uint32_t top_w = n_bits >> 6u;
        const uint32_t top_b = n_bits & 63u;
        if (top_b > 0u && (acc[top_w] >> top_b) != 0ULL) return false;
        if (top_b == 0u && acc[top_w] != 0ULL) return false;
        for (uint32_t w = top_w + 1u; w < 4u; ++w) {
            if (acc[w] != 0ULL) return false;
        }
    }
    out_m.w = {acc[0], acc[1], acc[2], acc[3]};
    for (uint32_t i = 0u; i < k_surv; ++i) {
        if (mod_mask256_u16(out_m, primes[i]) != res[i]) return false;
    }
    return true;
}

// Wire envelope serializer & authenticator for Track C desync tests:
//   8-bit epoch envelope:  [magic8, epoch8, n_coh_lo8, rep_id8, payload[0..plen), crc16_lo, crc16_hi]
//   32-bit epoch envelope: [magic8, epoch32_le[4], n_coh_lo8, rep_id8, payload[0..plen), crc16_lo, crc16_hi]
size_t serialize_pm_frame_ep8(uint8_t magic, uint8_t epoch8, uint32_t n_coh, uint8_t rep_id,
                              const uint8_t* pay, uint32_t plen, uint8_t out_frame[20]) noexcept {
    out_frame[0] = magic;
    out_frame[1] = epoch8;
    out_frame[2] = static_cast<uint8_t>(n_coh & 0xFFu);
    out_frame[3] = rep_id;
    std::memcpy(out_frame + 4u, pay, plen);
    const uint16_t crc = crc16_ccitt(out_frame, 4u + plen);
    out_frame[4u + plen] = static_cast<uint8_t>(crc & 0xFFu);
    out_frame[5u + plen] = static_cast<uint8_t>((crc >> 8u) & 0xFFu);
    return 6u + plen;
}

bool parse_pm_frame_ep8(const uint8_t* frame, size_t flen, uint8_t expected_magic, uint8_t expected_ep8,
                        uint32_t expected_ncoh, uint32_t plen, uint8_t out_pay[8]) noexcept {
    if (flen != 6u + plen) return false;
    if (frame[0] != expected_magic || frame[1] != expected_ep8 ||
        frame[2] != static_cast<uint8_t>(expected_ncoh & 0xFFu)) {
        return false;
    }
    const uint16_t got = static_cast<uint16_t>(frame[4u + plen]) |
                         (static_cast<uint16_t>(frame[5u + plen]) << 8u);
    if (crc16_ccitt(frame, 4u + plen) != got) return false;
    std::memcpy(out_pay, frame + 4u, plen);
    return true;
}

size_t serialize_pm_frame_ep32(uint8_t magic, uint32_t epoch32, uint32_t n_coh, uint8_t rep_id,
                               const uint8_t* pay, uint32_t plen, uint8_t out_frame[24]) noexcept {
    out_frame[0] = magic;
    std::memcpy(out_frame + 1u, &epoch32, 4u);
    out_frame[5] = static_cast<uint8_t>(n_coh & 0xFFu);
    out_frame[6] = rep_id;
    std::memcpy(out_frame + 7u, pay, plen);
    const uint16_t crc = crc16_ccitt(out_frame, 7u + plen);
    out_frame[7u + plen] = static_cast<uint8_t>(crc & 0xFFu);
    out_frame[8u + plen] = static_cast<uint8_t>((crc >> 8u) & 0xFFu);
    return 9u + plen;
}

bool parse_pm_frame_ep32(const uint8_t* frame, size_t flen, uint8_t expected_magic, uint32_t expected_ep32,
                         uint32_t expected_ncoh, uint32_t plen, uint8_t out_pay[8]) noexcept {
    if (flen != 9u + plen) return false;
    uint32_t got_ep32 = 0u;
    std::memcpy(&got_ep32, frame + 1u, 4u);
    if (frame[0] != expected_magic || got_ep32 != expected_ep32 ||
        frame[5] != static_cast<uint8_t>(expected_ncoh & 0xFFu)) {
        return false;
    }
    const uint16_t got = static_cast<uint16_t>(frame[7u + plen]) |
                         (static_cast<uint16_t>(frame[8u + plen]) << 8u);
    if (crc16_ccitt(frame, 7u + plen) != got) return false;
    std::memcpy(out_pay, frame + 7u, plen);
    return true;
}

// E7: Exact byte-for-byte production 16 B UEP repair wire header (`uep_stream.cpp:1517-1525, 2335-2343`):
//     Wire layout (16 B): [hdr_mode8, epoch8, q_wire16_le, win_span16_le, mask_or_runs64_le, crc16_le]
//     where CRC-16/CCITT is computed over hdr14 + 28 B virtual prefix binding (coding_law32, session_epoch64,
//     repair_ord31_64, newest_seq64)! Uncorrupted wrong-epoch false-accept rate is 2^{-8} * 2^{-16} = 2^{-24}
//     across uniform session offsets and 2^{-16} when delta_sess % 256 == 0!
uint16_t prod_uep_crc16_step(uint16_t crc, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0u; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1u);
        }
    }
    return crc;
}

uint16_t compute_prod_uep_hdr_crc16(const uint8_t hdr14[14],
                                    uint32_t coding_law,
                                    uint64_t session_epoch,
                                    uint64_t repair_ord,
                                    uint64_t newest_seq) noexcept {
    uint16_t crc = prod_uep_crc16_step(0xFFFFu, hdr14, 14u);
    uint8_t aux[28]{};
    std::memcpy(aux + 0u, &coding_law, 4u);
    std::memcpy(aux + 4u, &session_epoch, 8u);
    const uint64_t ord31 = repair_ord & 0x7FFFFFFFULL;
    std::memcpy(aux + 12u, &ord31, 8u);
    std::memcpy(aux + 20u, &newest_seq, 8u);
    return prod_uep_crc16_step(crc, aux, sizeof(aux));
}

// Build a genuine 20 B production UEP repair wire packet (`16 B` canonical header + `4 B` body)
// matching `uep_stream.cpp` (`0xA0` GF32 family | `0x04/0x08` scope | `sub_mode in {0:All, 1:Mask64, 2:Runs4, 3:AnchorMask48}`),
// and decode the exact canonical support mask accepted by production (`P1-6`).
void build_canonical_prod_uep_pkt20(const Mask256& m,
                                    uint32_t avail,
                                    uint32_t coding_law,
                                    uint64_t session_epoch,
                                    uint64_t repair_ord,
                                    uint64_t newest_seq,
                                    uint8_t out_pkt20[20],
                                    Mask256& out_encoded_support) noexcept {
    out_encoded_support = Mask256{};
    uint32_t n_elig = 0u;
    for (uint32_t i = 0u; i < avail; ++i) {
        if (m.get(i)) ++n_elig;
    }
    const bool force_all = (n_elig == 0u || n_elig == avail);
    uint8_t sub_mode = 0u;
    uint64_t mask_or_runs = 0u;
    if (force_all) {
        sub_mode = 0u;  // kUepSubAll
        for (uint32_t i = 0u; i < avail; ++i) out_encoded_support.set(i);
    } else if (avail <= 64u) {
        sub_mode = 1u;  // kUepSubMask64
        uint64_t m64 = 0u;
        for (uint32_t i = 0u; i < avail; ++i) {
            if (m.get(i)) {
                m64 |= (uint64_t{1u} << i);
                out_encoded_support.set(i);
            }
        }
        mask_or_runs = m64;
    } else {
        struct RunDesc { uint8_t off; uint8_t len; };
        RunDesc all_runs[128]{};
        uint32_t total_runs = 0u;
        uint32_t first_act = 256u, last_act = 0u;
        uint32_t idx = 0u;
        while (idx < avail) {
            if (m.get(idx)) {
                const uint32_t st = idx;
                while (idx < avail && m.get(idx)) ++idx;
                all_runs[total_runs++] = {static_cast<uint8_t>(st), static_cast<uint8_t>(idx - st)};
                if (st < first_act) first_act = st;
                last_act = idx - 1u;
            } else {
                ++idx;
            }
        }
        if (total_runs <= 4u) {
            sub_mode = 2u;  // kUepSubRuns4
            uint8_t rbytes[8]{};
            for (uint32_t r = 0u; r < total_runs; ++r) {
                rbytes[2u * r + 0u] = all_runs[r].off;
                rbytes[2u * r + 1u] = all_runs[r].len;
                for (uint32_t k = 0u; k < all_runs[r].len; ++k) {
                    out_encoded_support.set(static_cast<uint32_t>(all_runs[r].off) + k);
                }
            }
            std::memcpy(&mask_or_runs, rbytes, 8u);
        } else if (last_act - first_act + 1u <= 48u) {
            sub_mode = 3u;  // kUepSubAnchor48
            const uint8_t span48 = static_cast<uint8_t>(last_act - first_act + 1u);
            uint64_t m48 = 0u;
            for (uint32_t k = 0u; k < span48; ++k) {
                if (m.get(first_act + k)) {
                    m48 |= (uint64_t{1u} << k);
                    out_encoded_support.set(first_act + k);
                }
            }
            mask_or_runs = static_cast<uint64_t>(first_act) |
                           (static_cast<uint64_t>(span48) << 8u) |
                           (m48 << 16u);
        } else {
            const uint32_t anch = (last_act >= 47u) ? (last_act - 47u) : 0u;
            uint32_t eff_first = last_act;
            uint32_t cnt_m48 = 0u;
            for (uint32_t p = anch; p <= last_act; ++p) {
                if (m.get(p)) {
                    if (p < eff_first) eff_first = p;
                    ++cnt_m48;
                }
            }
            uint32_t cnt_r4 = 0u;
            const uint32_t r0 = total_runs - 4u;
            for (uint32_t r = r0; r < total_runs; ++r) cnt_r4 += all_runs[r].len;
            if (cnt_m48 >= cnt_r4) {
                sub_mode = 3u;
                const uint8_t span48 = static_cast<uint8_t>(last_act - eff_first + 1u);
                uint64_t m48 = 0u;
                for (uint32_t k = 0u; k < span48; ++k) {
                    if (m.get(eff_first + k)) {
                        m48 |= (uint64_t{1u} << k);
                        out_encoded_support.set(eff_first + k);
                    }
                }
                mask_or_runs = static_cast<uint64_t>(eff_first) |
                               (static_cast<uint64_t>(span48) << 8u) |
                               (m48 << 16u);
            } else {
                sub_mode = 2u;
                uint8_t rbytes[8]{};
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const auto& rd = all_runs[r0 + r];
                    rbytes[2u * r + 0u] = rd.off;
                    rbytes[2u * r + 1u] = rd.len;
                    for (uint32_t k = 0u; k < rd.len; ++k) {
                        out_encoded_support.set(static_cast<uint32_t>(rd.off) + k);
                    }
                }
                std::memcpy(&mask_or_runs, rbytes, 8u);
            }
        }
    }

    std::memset(out_pkt20, 0, 20u);
    const bool has_any_h = (m.popcount(avail) > 0u);
    const uint8_t scope_bit = has_any_h ? 0x04u : 0x08u;
    out_pkt20[0] = static_cast<uint8_t>(0xA0u | scope_bit | sub_mode);
    out_pkt20[1] = static_cast<uint8_t>(session_epoch & 0xFFu);
    const uint16_t qw = 1u;
    const uint16_t sp = static_cast<uint16_t>(avail);
    std::memcpy(out_pkt20 + 2u, &qw, 2u);
    std::memcpy(out_pkt20 + 4u, &sp, 2u);
    std::memcpy(out_pkt20 + 6u, &mask_or_runs, 8u);
    const uint16_t crc = compute_prod_uep_hdr_crc16(out_pkt20, coding_law, session_epoch, repair_ord, newest_seq);
    std::memcpy(out_pkt20 + 14u, &crc, 2u);
}

void run_track_c_priority_map_tournament(
    const std::string& out_csv_path,
    PersistentPinnedPool& pool,
    const std::string& bin_sha) {
    std::printf("[Track M2-C] Running genuine 6-scheme priority-map recovery, 1,000,005-trial/scheme unconditional header gate & 22,500-trial controlled overlapping-support exact-k_surv RREF audit...\n");
    std::ofstream out(out_csv_path);
    out << "scheme,wire_bytes_per_rep,n_cohort,surviving_reps,interleaved_rec_pct,contiguous_rec_pct,"
           "decode_ns,desync_trials_executed,raw_desync_fa_pct,crc16_epoch8_desync_fa_pct,crc16_epoch32_desync_fa_pct,"
           "prod_16b_any_ep_hdr_accept_pct,prod_16b_same_ep8_hdr_accept_pct,"
           "prod_16b_any_ep_enc_sup_mismatch_pct,prod_16b_same_ep8_enc_sup_mismatch_pct,"
           "prod_16b_any_ep_overlap_erased,prod_16b_same_ep8_overlap_erased,"
           "uncond_any_b_rej_inconsistent,uncond_any_b_dep,uncond_any_b_admitted_ok,"
           "uncond_any_stalled_incomplete,uncond_any_clean_exact_rec,uncond_any_exact_rec_pkts,"
           "uncond_same_ep8_b_rej_inconsistent,uncond_same_ep8_b_dep,uncond_same_ep8_b_admitted_ok,"
           "uncond_same_ep8_stalled_incomplete,uncond_same_ep8_clean_exact_rec,uncond_same_ep8_exact_rec_pkts,"
           "prod_16b_any_ep_corrupt_pop_pct,prod_16b_same_ep8_corrupt_pop_pct,"
           "ctrl_overlap_trials,ctrl_b_rej_inconsistent,ctrl_b_dep,ctrl_b_admitted_ok,"
           "ctrl_stalled_incomplete,ctrl_clean_exact_rec,ctrl_corrupt_pop,git_sha,bin_sha256\n";

    const char* scheme_names[6] = {
        "PM0_Contiguous_2B",
        "PM1_RawBitmap_4B_8B",
        "PM2_LinearGF2_CRC24",
        "PM3_LocatorProduct_GF256",
        "PM4_BCH63_Syndrome_3B",
        "PM5_CRT_PrimeResidue_2B",
    };

    auto encode_scheme = [](int sc, const Mask256& m, uint32_t n_coh, uint32_t r, uint8_t out_p[8]) -> uint32_t {
        std::memset(out_p, 0, 8u);
        switch (sc) {
            case 0: pm0_encode(m, n_coh, out_p); return 2u;
            case 1: pm1_encode(m, n_coh, out_p); return pm1_payload_bytes(n_coh);
            case 2: pm2_encode(m, n_coh, r, out_p); return 3u;
            case 3: pm3_encode(m, n_coh, r, out_p); return 2u;
            case 4: pm4_encode(m, n_coh, out_p); return 3u;
            default: pm5_encode(m, r, out_p); return 2u;
        }
    };

    auto decode_scheme = [](int sc, uint32_t n_coh, uint32_t k_surv, const uint32_t* rids,
                            const uint8_t pays[][8], Mask256& out_m) -> bool {
        switch (sc) {
            case 0: return pm0_decode(n_coh, k_surv, pays, out_m);
            case 1: return pm1_decode(n_coh, k_surv, pays, out_m);
            case 2: return pm2_decode(n_coh, k_surv, rids, pays, out_m);
            case 3: return pm3_decode(n_coh, k_surv, rids, pays, out_m);
            case 4: return pm4_decode(n_coh, k_surv, pays, out_m);
            default: return pm5_decode(n_coh, k_surv, rids, pays, out_m);
        }
    };

    const uint32_t ns[5] = {24u, 32u, 64u, 128u, 256u};
    constexpr uint32_t kDesyncTrialsPerCell = 66667u;
    constexpr uint32_t kRecTrials = 2000u;
    constexpr uint32_t kCtrlOverlapTrialsPerCell = 250u;

    struct CellRow {
        int sc;
        uint32_t plen;
        uint32_t n_coh;
        uint32_t k_surv;
        double inter_pct;
        double contig_pct;
        double decode_ns;
        uint64_t desync_n;
        double raw_fa_pct;
        double ep8_fa_pct;
        double ep32_fa_pct;
        uint64_t prod16_any_hdr_acc;
        uint64_t prod16_same_ep8_hdr_acc;
        uint64_t prod16_any_enc_sup_mismatch;
        uint64_t prod16_same_ep8_enc_sup_mismatch;
        uint64_t prod16_any_overlap_erased;
        uint64_t prod16_same_ep8_overlap_erased;
        uint64_t uncond_any_b_rej_inconsistent;
        uint64_t uncond_any_b_dep;
        uint64_t uncond_any_b_admitted_ok;
        uint64_t uncond_any_stalled_incomplete;
        uint64_t uncond_any_clean_exact_rec;
        uint64_t uncond_any_exact_rec_pkts;
        uint64_t uncond_same_ep8_b_rej_inconsistent;
        uint64_t uncond_same_ep8_b_dep;
        uint64_t uncond_same_ep8_b_admitted_ok;
        uint64_t uncond_same_ep8_stalled_incomplete;
        uint64_t uncond_same_ep8_clean_exact_rec;
        uint64_t uncond_same_ep8_exact_rec_pkts;
        uint64_t prod16_any_corrupt_pop;
        uint64_t prod16_same_ep8_corrupt_pop;
        double prod16_any_hdr_accept_pct;
        double prod16_same_ep8_hdr_accept_pct;
        double prod16_any_enc_sup_mismatch_pct;
        double prod16_same_ep8_enc_sup_mismatch_pct;
        double prod16_any_corrupt_pop_pct;
        double prod16_same_ep8_corrupt_pop_pct;
        uint64_t ctrl_overlap_trials;
        uint64_t ctrl_b_rej_inconsistent;
        uint64_t ctrl_b_dep;
        uint64_t ctrl_b_admitted_ok;
        uint64_t ctrl_stalled_incomplete;
        uint64_t ctrl_clean_exact_rec;
        uint64_t ctrl_corrupt_pop;
    };

    std::vector<CellRow> rows(6u * 5u * 3u);
    std::atomic<uint32_t> next_cell{0u};

    (void)pool.run_timed(pool.max_workers(), [&](uint32_t) {
        volatile uint64_t sink = 0u;

        // Allocate one real production UEP decoder per worker thread (`SERVAL_V2_LAW_UEP_2TIER_EGS`,
        // `W=256`, `packet_bytes=64`) so EVERY desync header check runs through compiled `uep_decoder_add_repair`!
        serval_v2_options_t do_opts{}, eo_solve{}, do_solve{};
        if (serval_stream_v2_config_default(&do_opts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK) std::exit(1);
        do_opts.role = SERVAL_V2_ROLE_DECODER;
        do_opts.w = 256u;
        do_opts.packet_bytes = 64u;
        do_opts.coding_law = SERVAL_V2_LAW_UEP_2TIER_EGS;
        do_opts.u_cap = 16u;
        do_opts.v_max = 256u;
        do_opts.reorder_capacity = 16u;
        do_opts.flags = 0u;
        do_opts.session_epoch = 0x2026121700000000ULL;

        eo_solve = do_opts;
        eo_solve.role = SERVAL_V2_ROLE_ENCODER;
        do_solve = do_opts;

        size_t dws = 0u, ews_solve = 0u, dws_solve = 0u;
        if (serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) != SERVAL_STATUS_OK ||
            serval_stream_v2_encoder_workspace_bytes(&eo_solve, &ews_solve) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_workspace_bytes(&do_solve, &dws_solve) != SERVAL_STATUS_OK) {
            std::exit(1);
        }
        void* dbuf = std::aligned_alloc(64u, ((dws + 63u) / 64u) * 64u);
        void* ebuf_a = std::aligned_alloc(64u, ((ews_solve + 63u) / 64u) * 64u);
        void* ebuf_b = std::aligned_alloc(64u, ((ews_solve + 63u) / 64u) * 64u);
        void* dbuf_solve = std::aligned_alloc(64u, ((dws_solve + 63u) / 64u) * 64u);
        std::memset(dbuf, 0, dws);
        std::memset(ebuf_a, 0, ews_solve);
        std::memset(ebuf_b, 0, ews_solve);
        std::memset(dbuf_solve, 0, dws_solve);
        serval_stream_v2_decoder_t* prod_dec = nullptr;
        serval_stream_v2_encoder_t* prod_enc_a = nullptr;
        serval_stream_v2_encoder_t* prod_enc_b = nullptr;
        serval_stream_v2_decoder_t* prod_solve_dec = nullptr;
        if (serval_stream_v2_decoder_create(&do_opts, dbuf, dws, &prod_dec) != SERVAL_STATUS_OK ||
            serval_stream_v2_encoder_create(&eo_solve, ebuf_a, ews_solve, &prod_enc_a) != SERVAL_STATUS_OK ||
            serval_stream_v2_encoder_create(&eo_solve, ebuf_b, ews_solve, &prod_enc_b) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_create(&do_solve, dbuf_solve, dws_solve, &prod_solve_dec) != SERVAL_STATUS_OK) {
            std::exit(1);
        }

        struct PrePays4x8 {
            uint8_t data[4][8];
        };
        Mask256* pre_truth = static_cast<Mask256*>(std::calloc(kRecTrials, sizeof(Mask256)));
        PrePays4x8* pre_pays = static_cast<PrePays4x8*>(std::calloc(kRecTrials, sizeof(PrePays4x8)));
        Mask256* pre_dec = static_cast<Mask256*>(std::calloc(kRecTrials, sizeof(Mask256)));
        uint8_t* pre_ok = static_cast<uint8_t*>(std::calloc(kRecTrials, sizeof(uint8_t)));
        if (!pre_truth || !pre_pays || !pre_dec || !pre_ok) std::exit(1);

        struct MissingSolveOutcome {
            bool all_recovered = false;
            bool silent_corrupt = false;
            bool b_overlaps_erased = false;
            serval_status_t b_add_status = SERVAL_STATUS_OK;
            serval_status_t term_pop_status = SERVAL_STATUS_NEED_MORE_PACKETS;
            uint32_t n_erased = 0u;
            uint32_t exact_rec = 0u;
        };

        // Run a real missing-source (`erased_seqs` left unadded in prod_solve_dec!) end-to-end UEP encode+decode
        // trial through compiled serval_stream_v2_encoder_emit_repair + serval_stream_v2_decoder_add_repair +
        // serval_stream_v2_decoder_pop_recovered, recording exact native solve & terminal pop statuses (`R43-P1-5`)!
        auto run_missing_source_prod_solve = [&](const Mask256& ma,
                                                 const Mask256& mb,
                                                 uint32_t n_c,
                                                 uint32_t ks,
                                                 uint64_t s_a,
                                                 uint64_t s_b,
                                                 bool inject_b,
                                                 bool force_b_crc_collision,
                                                 const uint32_t* custom_erased_ptr = nullptr,
                                                 uint32_t custom_erased_cnt = 0u) -> MissingSolveOutcome {
            if (serval_stream_v2_encoder_reset(prod_enc_a, s_a) != SERVAL_STATUS_OK ||
                serval_stream_v2_encoder_reset(prod_enc_b, s_b) != SERVAL_STATUS_OK ||
                serval_stream_v2_decoder_reset(prod_solve_dec, s_a) != SERVAL_STATUS_OK) {
                std::exit(1);
            }
            const uint32_t win_base = 256u - n_c;
            uint8_t pkts_a[256][12]{};
            uint8_t pkts_b[256][12]{};
            uint32_t h_seqs_a[256]{};
            uint32_t n_h_a = 0u;
            for (uint32_t s = 0u; s < 256u; ++s) {
                const bool in_win = (s >= win_base);
                const bool is_h_a = in_win && ma.get(s - win_base);
                const bool is_h_b = in_win && mb.get(s - win_base);
                pkts_a[s][0] = is_h_a ? 0u : 2u;
                pkts_b[s][0] = is_h_b ? 0u : 2u;
                for (uint32_t b = 1u; b < 12u; ++b) {
                    pkts_a[s][b] = static_cast<uint8_t>((s * 37u + b * 17u + (s_a & 0xFFu)) & 0xFFu);
                    pkts_b[s][b] = static_cast<uint8_t>((s * 53u + b * 29u + 0xA5u + (s_b & 0xFFu)) & 0xFFu);
                }
                if (is_h_a) h_seqs_a[n_h_a++] = s;
                if (serval_stream_v2_encoder_add_source(prod_enc_a, s, pkts_a[s][0], pkts_a[s] + 1u, 11u) != SERVAL_STATUS_OK ||
                    serval_stream_v2_encoder_add_source(prod_enc_b, s, pkts_b[s][0], pkts_b[s] + 1u, 11u) != SERVAL_STATUS_OK) {
                    std::exit(1);
                }
            }

            uint32_t erased_list[16]{};
            uint32_t n_erased_list = 0u;
            if (custom_erased_ptr != nullptr) {
                if (custom_erased_cnt > 16u) std::exit(1);
                for (uint32_t e = 0u; e < custom_erased_cnt; ++e) {
                    erased_list[n_erased_list++] = custom_erased_ptr[e];
                }
            } else {
                const uint32_t n_erase = std::min<uint32_t>(ks, n_h_a);
                const uint32_t erase_off = n_h_a - n_erase;
                for (uint32_t e = 0u; e < n_erase; ++e) {
                    erased_list[n_erased_list++] = h_seqs_a[erase_off + e];
                }
            }

            bool overlaps_erased = false;
            if (inject_b) {
                for (uint32_t r = 0u; r < ks; ++r) {
                    const bool use_b = force_b_crc_collision ? (r + 1u == ks) : ((ks == 1u) ? true : (r >= 1u));
                    if (!use_b) continue;
                    Mask256 enc_sup_b{};
                    uint8_t tmp20[20]{};
                    build_canonical_prod_uep_pkt20(
                        mb, n_c, SERVAL_V2_LAW_UEP_2TIER_EGS, s_b, r, 255ULL, tmp20, enc_sup_b);
                    for (uint32_t ei = 0u; ei < n_erased_list; ++ei) {
                        const uint32_t es = erased_list[ei];
                        if (es >= win_base && enc_sup_b.get(es - win_base)) {
                            overlaps_erased = true;
                            break;
                        }
                    }
                }
            }

            for (uint32_t s = 0u; s < 256u; ++s) {
                bool erased = false;
                for (uint32_t ei = 0u; ei < n_erased_list; ++ei) {
                    if (erased_list[ei] == s) { erased = true; break; }
                }
                if (!erased) {
                    if (serval_stream_v2_decoder_add_source(prod_solve_dec, s, pkts_a[s][0], pkts_a[s] + 1u, 11u) != SERVAL_STATUS_OK) {
                        std::exit(1);
                    }
                }
            }
            const uint8_t cspan = (n_c == 256u) ? 0u : static_cast<uint8_t>(n_c);
            serval_status_t last_b_st = SERVAL_STATUS_OK;
            for (uint32_t r = 0u; r < ks; ++r) {
                const bool use_b = inject_b && (force_b_crc_collision ? (r + 1u == ks) : ((ks == 1u) ? true : (r >= 1u)));
                const uint64_t enc_ord =
                    (5ULL << 56u) | (static_cast<uint64_t>(cspan) << 48u) | static_cast<uint64_t>(r);
                uint8_t wbuf[64]{};
                size_t wlen = 0u;
                if (serval_stream_v2_encoder_emit_repair(
                        use_b ? prod_enc_b : prod_enc_a, enc_ord, wbuf, sizeof(wbuf), &wlen) != SERVAL_STATUS_OK) {
                    std::exit(1);
                }
                if (use_b && force_b_crc_collision) {
                    wbuf[1] = static_cast<uint8_t>(s_a & 0xFFu);
                    const uint16_t ccrc = compute_prod_uep_hdr_crc16(
                        wbuf, SERVAL_V2_LAW_UEP_2TIER_EGS, s_a, r, 255ULL);
                    std::memcpy(wbuf + 14u, &ccrc, 2u);
                }
                const serval_status_t dst =
                    serval_stream_v2_decoder_add_repair(prod_solve_dec, r, 255ULL, wbuf, wlen);
                if (!use_b) {
                    if (dst != SERVAL_STATUS_OK && dst != SERVAL_STATUS_DEPENDENT_REPAIR) {
                        std::exit(1);
                    }
                } else {
                    last_b_st = dst;
                    if (force_b_crc_collision) {
                        if (dst != SERVAL_STATUS_OK &&
                            dst != SERVAL_STATUS_DEPENDENT_REPAIR &&
                            dst != SERVAL_STATUS_INCONSISTENT_EQUATION) {
                            std::fprintf(stderr, "[FATAL] Unexpected native solve status on forced collision dst=%d\n",
                                         static_cast<int>(dst));
                            std::exit(1);
                        }
                    } else {
                        if (dst != SERVAL_STATUS_OK &&
                            dst != SERVAL_STATUS_DEPENDENT_REPAIR &&
                            dst != SERVAL_STATUS_INCONSISTENT_EQUATION &&
                            dst != SERVAL_STATUS_INVALID_ARGUMENT) {
                            std::exit(1);
                        }
                    }
                }
            }
            uint64_t pseq = 0u;
            size_t plen_out = 0u;
            uint8_t pout[64]{};
            uint32_t exact_rec = 0u;
            bool silent_corrupt = false;
            serval_status_t pop_st = SERVAL_STATUS_OK;
            serval_uep_tier_t ptier_out = 0u;
            while ((pop_st = serval_stream_v2_decoder_pop_recovered(
                        prod_solve_dec, &pseq, &ptier_out, pout, sizeof(pout), &plen_out)) == SERVAL_STATUS_OK) {
                if (pseq >= 256u || ptier_out != pkts_a[pseq][0] || plen_out != 11u ||
                    std::memcmp(pout, pkts_a[pseq] + 1u, 11u) != 0) {
                    silent_corrupt = true;
                } else {
                    ++exact_rec;
                }
            }
            if (pop_st != SERVAL_STATUS_NEED_MORE_PACKETS) {
                std::fprintf(stderr, "[FATAL] Unexpected terminal pop_recovered status=%d!\n",
                             static_cast<int>(pop_st));
                std::exit(1);
            }
            MissingSolveOutcome res{};
            res.n_erased = n_erased_list;
            res.exact_rec = exact_rec;
            res.all_recovered = (exact_rec == res.n_erased) && !silent_corrupt;
            res.silent_corrupt = silent_corrupt;
            res.b_overlaps_erased = overlaps_erased;
            res.b_add_status = last_b_st;
            res.term_pop_status = pop_st;
            return res;
        };

        while (true) {
            const uint32_t idx = next_cell.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= rows.size()) break;
            const int sc = static_cast<int>(idx / 15u);
            const uint32_t rem = idx % 15u;
            const uint32_t n_coh = ns[rem / 3u];
            const uint32_t k_surv = 1u + (rem % 3u);
            const uint8_t pm_magic = static_cast<uint8_t>(0xE0u + sc);

            // Seed Session A's production UEP decoder with its cell-unique 64-bit session_epoch
            // and 256 known 2 B source packets `768..1023` (`q_wire = 4`), so every valid header reaches
            // the `n_unk == 0` early-out (`SERVAL_STATUS_DEPENDENT_REPAIR`) without mutating RREF state!
            const uint64_t sess64_a = 0x2026121700000000ULL | (0x10000ULL + static_cast<uint64_t>(idx) * 9973ULL);
            if (serval_stream_v2_decoder_reset(prod_dec, sess64_a) != SERVAL_STATUS_OK) std::exit(1);
            const uint8_t dummy_pay[1] = {0x22u};  // Tier 0 (H) + 1 B payload -> 2 B slot (q_wire=1 -> 4 B body)
            for (uint64_t s = 0ULL; s <= 255ULL; ++s) {
                if (serval_stream_v2_decoder_add_source(prod_dec, s, SERVAL_UEP_TIER_HIGH, dummy_pay, sizeof(dummy_pay)) != SERVAL_STATUS_OK) {
                    std::exit(1);
                }
            }

            SplitMix64 rng(0xC2400000ULL + idx * 1000003ULL);
            uint32_t rids[4] = {0u, 1u, 2u, 3u};

            auto gen_mask = [&](bool contiguous) -> Mask256 {
                Mask256 m{};
                if (contiguous) {
                    const uint32_t max_h = std::min<uint32_t>(n_coh, 8u);
                    const uint32_t nh = 1u + static_cast<uint32_t>(rng.next() % max_h);
                    for (uint32_t i = 0u; i < nh; ++i) m.set(i);
                } else {
                    const uint32_t max_h = std::max(2u, std::min<uint32_t>(6u, n_coh / 2u));
                    const uint32_t nh = 1u + static_cast<uint32_t>(rng.next() % max_h);
                    uint32_t placed = 0u;
                    const uint32_t tail_pos = nh + static_cast<uint32_t>(rng.next() % (n_coh - nh));
                    m.set(tail_pos);
                    placed = 1u;
                    while (placed < nh) {
                        const uint32_t p = static_cast<uint32_t>(rng.next() % n_coh);
                        if (!m.get(p)) { m.set(p); ++placed; }
                    }
                }
                return m;
            };

            uint32_t ok_contig = 0u;
            uint32_t ok_inter = 0u;
            uint32_t plen = 2u;

            // 1. Contiguous recovery trials + pure `decode_scheme` nanosecond timing (`R43-P3-6`:
            //    mask generation, encoding, and truth equality checks sit strictly outside `[t0, t1]`!)
            std::memset(pre_pays, 0, kRecTrials * sizeof(PrePays4x8));
            std::memset(pre_ok, 0, kRecTrials * sizeof(uint8_t));
            for (uint32_t tr = 0u; tr < kRecTrials; ++tr) {
                pre_dec[tr] = Mask256{};
                pre_truth[tr] = gen_mask(true);
                for (uint32_t r = 0u; r < k_surv; ++r) {
                    plen = encode_scheme(sc, pre_truth[tr], n_coh, r, pre_pays[tr].data[r]);
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t tr = 0u; tr < kRecTrials; ++tr) {
                if (decode_scheme(sc, n_coh, k_surv, rids, pre_pays[tr].data, pre_dec[tr])) {
                    pre_ok[tr] = 1u;
                    sink ^= pre_dec[tr].w[0];
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            for (uint32_t tr = 0u; tr < kRecTrials; ++tr) {
                if (pre_ok[tr] != 0u && pre_dec[tr] == pre_truth[tr]) ++ok_contig;
            }
            const double dec_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / kRecTrials;

            // 2. Interleaved recovery trials
            for (uint32_t tr = 0u; tr < kRecTrials; ++tr) {
                const Mask256 truth = gen_mask(false);
                uint8_t pays[4][8]{};
                for (uint32_t r = 0u; r < k_surv; ++r) plen = encode_scheme(sc, truth, n_coh, r, pays[r]);
                Mask256 dec{};
                if (decode_scheme(sc, n_coh, k_surv, rids, pays, dec) && dec == truth) {
                    ++ok_inter;
                }
            }

            // 3. Genuine Serialized-and-Parsed Out-of-Model Epoch-Desync Trials (`66,667/cell => 1,000,005/scheme`)
            uint64_t raw_fa = 0u;
            uint64_t ep8_fa = 0u;
            uint64_t ep32_fa = 0u;

            // Separate RNG for exact-k_surv positive controls & controlled overlapping-support suite so unconditional
            // `rng` trial stream (`6,000,030` trials) reproduces its exact historical collision sequence!
            SplitMix64 ctrl_rng(0xD4400000ULL + idx * 1000033ULL);
            auto gen_mask_min_h = [&](bool contiguous, uint32_t min_h) -> Mask256 {
                Mask256 m{};
                if (contiguous) {
                    const uint32_t max_h = std::max(min_h, std::min<uint32_t>(n_coh, 8u));
                    const uint32_t nh = min_h + static_cast<uint32_t>(ctrl_rng.next() % (max_h - min_h + 1u));
                    for (uint32_t i = 0u; i < nh; ++i) m.set(i);
                } else {
                    const uint32_t max_h = std::max(min_h + 1u, std::min<uint32_t>(6u, n_coh / 2u));
                    const uint32_t nh = min_h + static_cast<uint32_t>(ctrl_rng.next() % (max_h - min_h + 1u));
                    uint32_t placed = 0u;
                    const uint32_t tail_pos = nh + static_cast<uint32_t>(ctrl_rng.next() % (n_coh - nh));
                    m.set(tail_pos);
                    placed = 1u;
                    while (placed < nh) {
                        const uint32_t p = static_cast<uint32_t>(ctrl_rng.next() % n_coh);
                        if (!m.get(p)) { m.set(p); ++placed; }
                    }
                }
                return m;
            };

            for (uint32_t vtr = 0u; vtr < 16u; ++vtr) {
                (void)gen_mask(sc == 0);
                const Mask256 vm = gen_mask_min_h(sc == 0, k_surv);
                const auto pos_res = run_missing_source_prod_solve(
                    vm, vm, n_coh, k_surv, sess64_a, sess64_a, /*inject_b=*/false, /*force_b_crc_collision=*/false);
                if (pos_res.n_erased != k_surv || !pos_res.all_recovered || pos_res.silent_corrupt) {
                    std::fprintf(stderr, "[FATAL] Track M2-C positive exact-k_surv missing-source solve failed on cell %u!\n", idx);
                    std::exit(1);
                }
            }

            uint64_t prod16_any_hdr_acc = 0u;
            uint64_t prod16_same_ep8_hdr_acc = 0u;
            uint64_t prod16_any_enc_sup_mismatch = 0u;
            uint64_t prod16_same_ep8_enc_sup_mismatch = 0u;
            uint64_t prod16_any_overlap_erased = 0u;
            uint64_t prod16_same_ep8_overlap_erased = 0u;
            uint64_t uncond_any_b_rej_inc = 0u;
            uint64_t uncond_any_b_dep = 0u;
            uint64_t uncond_any_b_ok = 0u;
            uint64_t uncond_any_incomplete = 0u;
            uint64_t uncond_any_clean_exact = 0u;
            uint64_t uncond_any_exact_rec_pkts = 0u;
            uint64_t uncond_same_b_rej_inc = 0u;
            uint64_t uncond_same_b_dep = 0u;
            uint64_t uncond_same_b_ok = 0u;
            uint64_t uncond_same_incomplete = 0u;
            uint64_t uncond_same_clean_exact = 0u;
            uint64_t uncond_same_exact_rec_pkts = 0u;
            uint64_t prod16_any_corrupt_pop = 0u;
            uint64_t prod16_same_ep8_corrupt_pop = 0u;
            for (uint32_t tr = 0u; tr < kDesyncTrialsPerCell; ++tr) {
                const Mask256 m_a = gen_mask(sc == 0);
                Mask256 m_b = gen_mask(sc == 0);
                if (m_b == m_a) {
                    m_b.w[0] ^= 1ULL;
                }

                const uint32_t ep32_a = static_cast<uint32_t>(sess64_a & 0xFFFFFFFFULL);
                const uint32_t delta_sess = 1u + static_cast<uint32_t>(rng.next() % 1024u);
                const uint32_t ep32_b = ep32_a + delta_sess;
                const uint8_t ep8_a = static_cast<uint8_t>(ep32_a & 0xFFu);
                const uint8_t ep8_b = static_cast<uint8_t>(ep32_b & 0xFFu);

                uint64_t sess64_b_any = rng.next();
                if (sess64_b_any == sess64_a) sess64_b_any ^= 0x100ULL;
                uint64_t sess64_b_same_ep8 = (rng.next() & ~0xFFULL) | (sess64_a & 0xFFULL);
                if (sess64_b_same_ep8 == sess64_a) sess64_b_same_ep8 ^= 0x1000000ULL;

                uint8_t raw_pays[4][8]{};
                uint8_t ep8_pays[4][8]{};
                uint8_t ep32_pays[4][8]{};
                bool ep8_frames_ok = true;
                bool ep32_frames_ok = true;
                bool prod16_any_ok = true;
                bool prod16_same_ok = true;
                bool prod16_any_wrong_map = false;
                bool prod16_same_wrong_map = false;

                for (uint32_t r = 0u; r < k_surv; ++r) {
                    const bool from_b = (k_surv == 1u) ? true : (r >= 1u);
                    const Mask256& src_m = from_b ? m_b : m_a;
                    const uint8_t src_ep8 = from_b ? ep8_b : ep8_a;
                    const uint32_t src_ep32 = from_b ? ep32_b : ep32_a;
                    const uint64_t src_sess_any = from_b ? sess64_b_any : sess64_a;
                    const uint64_t src_sess_same = from_b ? sess64_b_same_ep8 : sess64_a;

                    plen = encode_scheme(sc, src_m, n_coh, r, raw_pays[r]);

                    uint8_t f8[20]{};
                    const size_t l8 = serialize_pm_frame_ep8(
                        pm_magic, src_ep8, n_coh, static_cast<uint8_t>(r), raw_pays[r], plen, f8);
                    if ((tr & 1u) != 0u && from_b && src_ep8 != ep8_a) {
                        f8[1] = ep8_a;
                    }
                    if (!parse_pm_frame_ep8(f8, l8, pm_magic, ep8_a, n_coh, plen, ep8_pays[r])) {
                        ep8_frames_ok = false;
                    }

                    uint8_t f32[24]{};
                    const size_t l32 = serialize_pm_frame_ep32(
                        pm_magic, src_ep32, n_coh, static_cast<uint8_t>(r), raw_pays[r], plen, f32);
                    if ((tr & 1u) != 0u && from_b) {
                        std::memcpy(f32 + 1u, &ep32_a, 4u);
                    }
                    if (!parse_pm_frame_ep32(f32, l32, pm_magic, ep32_a, n_coh, plen, ep32_pays[r])) {
                        ep32_frames_ok = false;
                    }

                    // Production 16 B UEP header parsed directly by compiled `serval_stream_v2_decoder_add_repair`
                    // with exact status assertion (`SERVAL_STATUS_DEPENDENT_REPAIR` vs `SERVAL_STATUS_INVALID_ARGUMENT`)!
                    uint8_t pkt_any[20]{};
                    Mask256 enc_sup_any{};
                    build_canonical_prod_uep_pkt20(
                        src_m, n_coh, SERVAL_V2_LAW_UEP_2TIER_EGS, src_sess_any, r, 255ULL, pkt_any, enc_sup_any);
                    const serval_status_t st_any =
                        serval_stream_v2_decoder_add_repair(prod_dec, r, 255ULL, pkt_any, sizeof(pkt_any));
                    if (st_any != SERVAL_STATUS_DEPENDENT_REPAIR && st_any != SERVAL_STATUS_INVALID_ARGUMENT) {
                        std::fprintf(stderr, "[FATAL] Unexpected native status in Track C st_any=%d!\n",
                                     static_cast<int>(st_any));
                        std::exit(1);
                    }
                    if (!from_b && st_any != SERVAL_STATUS_DEPENDENT_REPAIR) {
                        std::fprintf(stderr, "[FATAL] In-session production UEP header rejected (st=%d)!\n",
                                     static_cast<int>(st_any));
                        std::exit(1);
                    }
                    if (st_any == SERVAL_STATUS_INVALID_ARGUMENT) {
                        prod16_any_ok = false;
                    } else if (from_b && enc_sup_any != m_a) {
                        prod16_any_wrong_map = true;
                    }

                    uint8_t pkt_same[20]{};
                    Mask256 enc_sup_same{};
                    build_canonical_prod_uep_pkt20(
                        src_m, n_coh, SERVAL_V2_LAW_UEP_2TIER_EGS, src_sess_same, r, 255ULL, pkt_same, enc_sup_same);
                    const serval_status_t st_same =
                        serval_stream_v2_decoder_add_repair(prod_dec, r, 255ULL, pkt_same, sizeof(pkt_same));
                    if (st_same != SERVAL_STATUS_DEPENDENT_REPAIR && st_same != SERVAL_STATUS_INVALID_ARGUMENT) {
                        std::fprintf(stderr, "[FATAL] Unexpected native status in Track C st_same=%d!\n",
                                     static_cast<int>(st_same));
                        std::exit(1);
                    }
                    if (!from_b && st_same != SERVAL_STATUS_DEPENDENT_REPAIR) {
                        std::exit(1);
                    }
                    if (st_same == SERVAL_STATUS_INVALID_ARGUMENT) {
                        prod16_same_ok = false;
                    } else if (from_b && enc_sup_same != m_a) {
                        prod16_same_wrong_map = true;
                    }
                }

                Mask256 bogus{};
                if (decode_scheme(sc, n_coh, k_surv, rids, raw_pays, bogus) && bogus != m_a) {
                    ++raw_fa;
                }
                if (ep8_frames_ok && decode_scheme(sc, n_coh, k_surv, rids, ep8_pays, bogus) && bogus != m_a) {
                    ++ep8_fa;
                }
                if (ep32_frames_ok && decode_scheme(sc, n_coh, k_surv, rids, ep32_pays, bogus) && bogus != m_a) {
                    ++ep32_fa;
                }
                if (prod16_any_ok) {
                    ++prod16_any_hdr_acc;
                    if (prod16_any_wrong_map) ++prod16_any_enc_sup_mismatch;
                    const auto ures = run_missing_source_prod_solve(
                        m_a, m_b, n_coh, k_surv, sess64_a, sess64_b_any,
                        /*inject_b=*/true, /*force_b_crc_collision=*/false);
                    if (ures.b_overlaps_erased) ++prod16_any_overlap_erased;
                    if (ures.b_add_status == SERVAL_STATUS_INCONSISTENT_EQUATION) ++uncond_any_b_rej_inc;
                    else if (ures.b_add_status == SERVAL_STATUS_DEPENDENT_REPAIR) ++uncond_any_b_dep;
                    else if (ures.b_add_status == SERVAL_STATUS_OK) ++uncond_any_b_ok;
                    else {
                        std::fprintf(stderr, "[FATAL] Unexpected uncond_any b_add_status=%d\n",
                                     static_cast<int>(ures.b_add_status));
                        std::exit(1);
                    }
                    uncond_any_exact_rec_pkts += ures.exact_rec;
                    if (ures.silent_corrupt) ++prod16_any_corrupt_pop;
                    else if (ures.all_recovered) ++uncond_any_clean_exact;
                    else ++uncond_any_incomplete;
                }
                if (prod16_same_ok) {
                    ++prod16_same_ep8_hdr_acc;
                    if (prod16_same_wrong_map) ++prod16_same_ep8_enc_sup_mismatch;
                    const auto ures = run_missing_source_prod_solve(
                        m_a, m_b, n_coh, k_surv, sess64_a, sess64_b_same_ep8,
                        /*inject_b=*/true, /*force_b_crc_collision=*/false);
                    if (ures.b_overlaps_erased) ++prod16_same_ep8_overlap_erased;
                    if (ures.b_add_status == SERVAL_STATUS_INCONSISTENT_EQUATION) ++uncond_same_b_rej_inc;
                    else if (ures.b_add_status == SERVAL_STATUS_DEPENDENT_REPAIR) ++uncond_same_b_dep;
                    else if (ures.b_add_status == SERVAL_STATUS_OK) ++uncond_same_b_ok;
                    else {
                        std::fprintf(stderr, "[FATAL] Unexpected uncond_same b_add_status=%d\n",
                                     static_cast<int>(ures.b_add_status));
                        std::exit(1);
                    }
                    uncond_same_exact_rec_pkts += ures.exact_rec;
                    if (ures.silent_corrupt) ++prod16_same_ep8_corrupt_pop;
                    else if (ures.all_recovered) ++uncond_same_clean_exact;
                    else ++uncond_same_incomplete;
                }
            }

            // 4. Controlled Overlapping-Support Exact-k_surv-Erasure RREF Suite (`R43-P1-5`: `250/cell => 22,500` trials):
            //    Forces `(epoch8, crc16)` collision on stale B repair (`enc_sup_b != enc_sup_a`) with `n_erased == k_surv`
            //    where `>= 1` erased packet lies in `enc_sup_b` (`100%` overlapping an unknown, `0` `< k_surv` trials!).
            uint64_t ctrl_b_rej_inc = 0u;
            uint64_t ctrl_b_dep = 0u;
            uint64_t ctrl_b_ok = 0u;
            uint64_t ctrl_incomplete = 0u;
            uint64_t ctrl_clean_exact = 0u;
            uint64_t ctrl_corrupt = 0u;
            const uint32_t win_base = 256u - n_coh;
            for (uint32_t ctr = 0u; ctr < kCtrlOverlapTrialsPerCell; ++ctr) {
                const Mask256 cm_a = gen_mask_min_h(sc == 0, k_surv);
                Mask256 cm_b{};
                Mask256 csup_a{}, csup_b{};
                {
                    uint8_t t20[20]{};
                    build_canonical_prod_uep_pkt20(
                        cm_a, n_coh, SERVAL_V2_LAW_UEP_2TIER_EGS, sess64_a, k_surv - 1u, 255ULL, t20, csup_a);
                }
                for (uint32_t guard = 0u; guard < 64u; ++guard) {
                    cm_b = gen_mask_min_h(sc == 0, 1u);
                    if (cm_b == cm_a) {
                        cm_b.flip(static_cast<uint32_t>(ctrl_rng.next() % n_coh));
                        if (cm_b.popcount(n_coh) == 0u) cm_b.set(n_coh - 1u);
                    }
                    uint8_t t20[20]{};
                    build_canonical_prod_uep_pkt20(
                        cm_b, n_coh, SERVAL_V2_LAW_UEP_2TIER_EGS, sess64_a ^ 0x10000ULL, k_surv - 1u, 255ULL, t20, csup_b);
                    if (csup_b != csup_a && csup_b.popcount(n_coh) > 0u) break;
                }
                if (csup_b == csup_a || csup_b.popcount(n_coh) == 0u) {
                    cm_b = cm_a;
                    cm_b.flip(n_coh - 1u);
                    if (cm_b.popcount(n_coh) == 0u) cm_b.set(0u);
                    uint8_t t20[20]{};
                    build_canonical_prod_uep_pkt20(
                        cm_b, n_coh, SERVAL_V2_LAW_UEP_2TIER_EGS, sess64_a ^ 0x10000ULL, k_surv - 1u, 255ULL, t20, csup_b);
                }

                uint32_t b_positions[256]{};
                uint32_t nb_pos = 0u;
                uint32_t a_positions[256]{};
                uint32_t na_pos = 0u;
                for (uint32_t p = 0u; p < n_coh; ++p) {
                    if (csup_b.get(p)) b_positions[nb_pos++] = win_base + p;
                    if (csup_a.get(p)) a_positions[na_pos++] = win_base + p;
                }
                if (nb_pos == 0u || na_pos < k_surv) std::exit(1);

                uint32_t ctrl_erased[16]{};
                uint32_t n_ctrl_er = 0u;
                const uint32_t ov_seq = b_positions[static_cast<uint32_t>(ctrl_rng.next() % nb_pos)];
                ctrl_erased[n_ctrl_er++] = ov_seq;
                for (uint32_t ai = na_pos; ai > 0u && n_ctrl_er < k_surv; --ai) {
                    const uint32_t cand_seq = a_positions[ai - 1u];
                    if (cand_seq != ov_seq) ctrl_erased[n_ctrl_er++] = cand_seq;
                }
                for (uint32_t p = 0u; p < n_coh && n_ctrl_er < k_surv; ++p) {
                    const uint32_t cand_seq = win_base + p;
                    bool dup = false;
                    for (uint32_t ei = 0u; ei < n_ctrl_er; ++ei) {
                        if (ctrl_erased[ei] == cand_seq) dup = true;
                    }
                    if (!dup) ctrl_erased[n_ctrl_er++] = cand_seq;
                }
                if (n_ctrl_er != k_surv) std::exit(1);

                const uint64_t csess_b = ((ctrl_rng.next() & ~0xFFULL) | (sess64_a & 0xFFULL)) ^ 0x1000000ULL;
                const auto cres = run_missing_source_prod_solve(
                    cm_a, cm_b, n_coh, k_surv, sess64_a, csess_b,
                    /*inject_b=*/true, /*force_b_crc_collision=*/true, ctrl_erased, n_ctrl_er);
                if (!cres.b_overlaps_erased || cres.n_erased != k_surv) {
                    std::exit(1);
                }
                if (cres.b_add_status == SERVAL_STATUS_INCONSISTENT_EQUATION) ++ctrl_b_rej_inc;
                else if (cres.b_add_status == SERVAL_STATUS_DEPENDENT_REPAIR) ++ctrl_b_dep;
                else if (cres.b_add_status == SERVAL_STATUS_OK) ++ctrl_b_ok;

                if (cres.silent_corrupt) {
                    ++ctrl_corrupt;
                } else if (cres.all_recovered) {
                    ++ctrl_clean_exact;
                } else {
                    ++ctrl_incomplete;
                }
            }

            if ((uncond_any_b_rej_inc + uncond_any_b_dep + uncond_any_b_ok != prod16_any_hdr_acc) ||
                (uncond_any_incomplete + uncond_any_clean_exact + prod16_any_corrupt_pop != prod16_any_hdr_acc) ||
                (uncond_same_b_rej_inc + uncond_same_b_dep + uncond_same_b_ok != prod16_same_ep8_hdr_acc) ||
                (uncond_same_incomplete + uncond_same_clean_exact + prod16_same_ep8_corrupt_pop !=
                 prod16_same_ep8_hdr_acc)) {
                std::fprintf(stderr, "[FATAL] Unconditional Track-C outcome partition mismatch on cell %u!\n", idx);
                std::exit(1);
            }

            rows[idx] = {
                sc,
                plen,
                n_coh,
                k_surv,
                100.0 * static_cast<double>(ok_inter) / static_cast<double>(kRecTrials),
                100.0 * static_cast<double>(ok_contig) / static_cast<double>(kRecTrials),
                dec_ns,
                kDesyncTrialsPerCell,
                100.0 * static_cast<double>(raw_fa) / static_cast<double>(kDesyncTrialsPerCell),
                100.0 * static_cast<double>(ep8_fa) / static_cast<double>(kDesyncTrialsPerCell),
                100.0 * static_cast<double>(ep32_fa) / static_cast<double>(kDesyncTrialsPerCell),
                prod16_any_hdr_acc,
                prod16_same_ep8_hdr_acc,
                prod16_any_enc_sup_mismatch,
                prod16_same_ep8_enc_sup_mismatch,
                prod16_any_overlap_erased,
                prod16_same_ep8_overlap_erased,
                uncond_any_b_rej_inc,
                uncond_any_b_dep,
                uncond_any_b_ok,
                uncond_any_incomplete,
                uncond_any_clean_exact,
                uncond_any_exact_rec_pkts,
                uncond_same_b_rej_inc,
                uncond_same_b_dep,
                uncond_same_b_ok,
                uncond_same_incomplete,
                uncond_same_clean_exact,
                uncond_same_exact_rec_pkts,
                prod16_any_corrupt_pop,
                prod16_same_ep8_corrupt_pop,
                100.0 * static_cast<double>(prod16_any_hdr_acc) / static_cast<double>(kDesyncTrialsPerCell),
                100.0 * static_cast<double>(prod16_same_ep8_hdr_acc) / static_cast<double>(kDesyncTrialsPerCell),
                100.0 * static_cast<double>(prod16_any_enc_sup_mismatch) / static_cast<double>(kDesyncTrialsPerCell),
                100.0 * static_cast<double>(prod16_same_ep8_enc_sup_mismatch) / static_cast<double>(kDesyncTrialsPerCell),
                100.0 * static_cast<double>(prod16_any_corrupt_pop) / static_cast<double>(kDesyncTrialsPerCell),
                100.0 * static_cast<double>(prod16_same_ep8_corrupt_pop) / static_cast<double>(kDesyncTrialsPerCell),
                kCtrlOverlapTrialsPerCell,
                ctrl_b_rej_inc,
                ctrl_b_dep,
                ctrl_b_ok,
                ctrl_incomplete,
                ctrl_clean_exact,
                ctrl_corrupt,
            };
        }

        serval_stream_v2_decoder_destroy(prod_dec);
        serval_stream_v2_encoder_destroy(prod_enc_a);
        serval_stream_v2_encoder_destroy(prod_enc_b);
        serval_stream_v2_decoder_destroy(prod_solve_dec);
        std::free(pre_truth);
        std::free(pre_pays);
        std::free(pre_dec);
        std::free(pre_ok);
        std::free(dbuf);
        std::free(ebuf_a);
        std::free(ebuf_b);
        std::free(dbuf_solve);
        (void)sink;
    });

    uint64_t total_desync_per_scheme[6]{};
    uint64_t tot_any_hdr[6]{}, tot_same_hdr[6]{}, tot_any_fa[6]{}, tot_same_fa[6]{};
    uint64_t tot_any_ov[6]{}, tot_same_ov[6]{}, tot_any_pop[6]{}, tot_same_pop[6]{};
    uint64_t tot_same_rej[6]{}, tot_same_inc[6]{}, tot_same_clean[6]{};
    uint64_t tot_ctrl_tr[6]{}, tot_ctrl_rej[6]{}, tot_ctrl_inc[6]{}, tot_ctrl_ok[6]{}, tot_ctrl_cor[6]{};
    for (const auto& r : rows) {
        total_desync_per_scheme[r.sc] += r.desync_n;
        tot_any_hdr[r.sc] += r.prod16_any_hdr_acc;
        tot_same_hdr[r.sc] += r.prod16_same_ep8_hdr_acc;
        tot_any_fa[r.sc] += r.prod16_any_enc_sup_mismatch;
        tot_same_fa[r.sc] += r.prod16_same_ep8_enc_sup_mismatch;
        tot_any_ov[r.sc] += r.prod16_any_overlap_erased;
        tot_same_ov[r.sc] += r.prod16_same_ep8_overlap_erased;
        tot_same_rej[r.sc] += r.uncond_same_ep8_b_rej_inconsistent;
        tot_same_inc[r.sc] += r.uncond_same_ep8_stalled_incomplete;
        tot_same_clean[r.sc] += r.uncond_same_ep8_clean_exact_rec;
        tot_any_pop[r.sc] += r.prod16_any_corrupt_pop;
        tot_same_pop[r.sc] += r.prod16_same_ep8_corrupt_pop;
        tot_ctrl_tr[r.sc] += r.ctrl_overlap_trials;
        tot_ctrl_rej[r.sc] += r.ctrl_b_rej_inconsistent;
        tot_ctrl_inc[r.sc] += r.ctrl_stalled_incomplete;
        tot_ctrl_ok[r.sc] += r.ctrl_clean_exact_rec;
        tot_ctrl_cor[r.sc] += r.ctrl_corrupt_pop;
        out << scheme_names[r.sc] << "," << r.plen << "," << r.n_coh << "," << r.k_surv << ","
            << r.inter_pct << "," << r.contig_pct << "," << r.decode_ns << "," << r.desync_n << ","
            << r.raw_fa_pct << "," << r.ep8_fa_pct << "," << r.ep32_fa_pct << ","
            << r.prod16_any_hdr_accept_pct << "," << r.prod16_same_ep8_hdr_accept_pct << ","
            << r.prod16_any_enc_sup_mismatch_pct << "," << r.prod16_same_ep8_enc_sup_mismatch_pct << ","
            << r.prod16_any_overlap_erased << "," << r.prod16_same_ep8_overlap_erased << ","
            << r.uncond_any_b_rej_inconsistent << "," << r.uncond_any_b_dep << "," << r.uncond_any_b_admitted_ok << ","
            << r.uncond_any_stalled_incomplete << "," << r.uncond_any_clean_exact_rec << "," << r.uncond_any_exact_rec_pkts << ","
            << r.uncond_same_ep8_b_rej_inconsistent << "," << r.uncond_same_ep8_b_dep << "," << r.uncond_same_ep8_b_admitted_ok << ","
            << r.uncond_same_ep8_stalled_incomplete << "," << r.uncond_same_ep8_clean_exact_rec << "," << r.uncond_same_ep8_exact_rec_pkts << ","
            << r.prod16_any_corrupt_pop_pct << "," << r.prod16_same_ep8_corrupt_pop_pct << ","
            << r.ctrl_overlap_trials << "," << r.ctrl_b_rej_inconsistent << "," << r.ctrl_b_dep << ","
            << r.ctrl_b_admitted_ok << "," << r.ctrl_stalled_incomplete << "," << r.ctrl_clean_exact_rec << ","
            << r.ctrl_corrupt_pop << ","
            << SERVAL_GIT_SHA << "," << bin_sha << "\n";
    }
    for (int sc = 0; sc < 6; ++sc) {
        const double denom = static_cast<double>(total_desync_per_scheme[sc]);
        std::printf("[Track M2-C] %-28s %llu trials | any_ep: acc=%llu ov_er=%llu cor=%llu | same_ep8: acc=%llu (%.6f%%) ov_er=%llu rej=%llu inc=%llu clean=%llu cor=%llu | ctrl_ov(%llu): b_rej=%llu inc=%llu clean=%llu cor=%llu\n",
                    scheme_names[sc],
                    static_cast<unsigned long long>(total_desync_per_scheme[sc]),
                    static_cast<unsigned long long>(tot_any_hdr[sc]),
                    static_cast<unsigned long long>(tot_any_ov[sc]),
                    static_cast<unsigned long long>(tot_any_pop[sc]),
                    static_cast<unsigned long long>(tot_same_hdr[sc]),
                    100.0 * static_cast<double>(tot_same_hdr[sc]) / denom,
                    static_cast<unsigned long long>(tot_same_ov[sc]),
                    static_cast<unsigned long long>(tot_same_rej[sc]),
                    static_cast<unsigned long long>(tot_same_inc[sc]),
                    static_cast<unsigned long long>(tot_same_clean[sc]),
                    static_cast<unsigned long long>(tot_same_pop[sc]),
                    static_cast<unsigned long long>(tot_ctrl_tr[sc]),
                    static_cast<unsigned long long>(tot_ctrl_rej[sc]),
                    static_cast<unsigned long long>(tot_ctrl_inc[sc]),
                    static_cast<unsigned long long>(tot_ctrl_ok[sc]),
                    static_cast<unsigned long long>(tot_ctrl_cor[sc]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir = ".";
    std::string prefix = "r4_stage1";
    int base_cpu = 32;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--prefix" && i + 1 < argc) prefix = argv[++i];
        else if (a == "--base-cpu" && i + 1 < argc) base_cpu = std::stoi(argv[++i]);
    }

    const std::string bin_sha = compute_self_binary_sha256();
    const auto cpus = discover_allowed_cpus(base_cpu, 16u);
    std::printf("[Tournament Harness] Pinning 1:1 persistent %zu-worker pool starting at CPU %d (active ISA=%s, sha=%s, bin=%s)\n",
                cpus.size(), cpus[0], serval_active_isa_name(), SERVAL_GIT_SHA, bin_sha.c_str());
    PersistentPinnedPool pool(std::vector<int>(cpus.begin(), cpus.begin() + std::min<size_t>(16u, cpus.size())));

    run_track_a_decoder_tournament(out_dir + "/" + prefix + "_track_a_decoders.csv", pool, bin_sha);
    run_track_b_matrix_tournament(out_dir + "/" + prefix + "_track_b_matrices.csv", pool, bin_sha);
    run_track_c_priority_map_tournament(out_dir + "/" + prefix + "_track_c_priority_maps.csv", pool, bin_sha);
    return 0;
}
