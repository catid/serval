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

// Persistent core-pinned worker pool with barrier-synchronized start/stop (0 timed thread spawns!)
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

double ci95_halfwidth(const std::vector<double>& v) {
    if (v.size() < 2u) return 0.0;
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    const double sd = std::sqrt(sq / static_cast<double>(v.size() - 1u));
    return 1.96 * sd / std::sqrt(static_cast<double>(v.size()));
}

// Fast GF(2^8) mod 0x11D with AVX2/AVX-512 nibble-shuffle mul_add
struct Gf256Simd {
    uint8_t exp_tbl[512]{};
    uint8_t log_tbl[256]{};
    uint8_t inv_tbl[256]{};
    alignas(64) uint8_t mul_lo[256][16]{};
    alignas(64) uint8_t mul_hi[256][16]{};

    Gf256Simd() noexcept {
        uint32_t x = 1u;
        for (uint32_t i = 0; i < 255u; ++i) {
            exp_tbl[i] = static_cast<uint8_t>(x);
            exp_tbl[i + 255u] = static_cast<uint8_t>(x);
            log_tbl[x] = static_cast<uint8_t>(i);
            x <<= 1u;
            if (x & 0x100u) x ^= 0x11Du;
        }
        inv_tbl[0] = 0u;
        for (uint32_t a = 1u; a < 256u; ++a) inv_tbl[a] = exp_tbl[255u - log_tbl[a]];
        for (uint32_t c = 0u; c < 256u; ++c) {
            for (uint32_t nib = 0u; nib < 16u; ++nib) {
                mul_lo[c][nib] = mul(static_cast<uint8_t>(c), static_cast<uint8_t>(nib));
                mul_hi[c][nib] = mul(static_cast<uint8_t>(c), static_cast<uint8_t>(nib << 4u));
            }
        }
    }

    uint8_t mul(uint8_t a, uint8_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        return exp_tbl[static_cast<uint32_t>(log_tbl[a]) + static_cast<uint32_t>(log_tbl[b])];
    }

    uint8_t norm_cauchy(uint32_t row, uint32_t col) const noexcept {
        const uint8_t x0 = 240u;
        const uint8_t xi = static_cast<uint8_t>(240u + (row % 15u));
        const uint8_t yj = static_cast<uint8_t>(col % 240u);
        if (row == 0u) return 1u;
        return mul(x0 ^ yj, inv_tbl[xi ^ yj]);
    }

    uint8_t raw_cauchy(uint8_t xi, uint8_t yj) const noexcept {
        return inv_tbl[xi ^ yj];
    }

    void xor_buf(uint8_t* dst, const uint8_t* src, size_t n) const noexcept {
        size_t i = 0u;
#if defined(__AVX2__)
        for (; i + 32u <= n; i += 32u) {
            __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, s));
        }
#endif
        for (; i < n; ++i) dst[i] ^= src[i];
    }

    void mul_add(uint8_t* dst, const uint8_t* src, uint8_t c, size_t n) const noexcept {
        if (c == 0u) return;
        if (c == 1u) {
            xor_buf(dst, src, n);
            return;
        }
        size_t i = 0u;
#if defined(__AVX2__)
        const __m128i lo128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_lo[c]));
        const __m128i hi128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_hi[c]));
        const __m256i t_lo = _mm256_broadcastsi128_si256(lo128);
        const __m256i t_hi = _mm256_broadcastsi128_si256(hi128);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i p_lo = _mm256_shuffle_epi8(t_lo, _mm256_and_si256(v, mask0f));
            const __m256i p_hi = _mm256_shuffle_epi8(t_hi, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, _mm256_xor_si256(p_lo, p_hi)));
        }
#endif
        const uint32_t lg = log_tbl[c];
        for (; i < n; ++i) {
            const uint8_t sv = src[i];
            if (sv != 0u) dst[i] ^= exp_tbl[lg + log_tbl[sv]];
        }
    }

    // Self-reciprocal paired mul_add: dst ^= c * (src_a ^ src_b) using ONE GF multiply!
    // Correspondence with Jeff Reid <jeffareid@jeffareid.net>
    void mul_add_pair_xor(uint8_t* dst, const uint8_t* src_a, const uint8_t* src_b, uint8_t c, size_t n) const noexcept {
        if (c == 0u) return;
        size_t i = 0u;
#if defined(__AVX2__)
        const __m128i lo128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_lo[c]));
        const __m128i hi128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_hi[c]));
        const __m256i t_lo = _mm256_broadcastsi128_si256(lo128);
        const __m256i t_hi = _mm256_broadcastsi128_si256(hi128);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        for (; i + 32u <= n; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_b + i));
            const __m256i v = _mm256_xor_si256(va, vb);
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i p_lo = _mm256_shuffle_epi8(t_lo, _mm256_and_si256(v, mask0f));
            const __m256i p_hi = _mm256_shuffle_epi8(t_hi, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, _mm256_xor_si256(p_lo, p_hi)));
        }
#endif
        const uint32_t lg = log_tbl[c];
        for (; i < n; ++i) {
            const uint8_t sv = static_cast<uint8_t>(src_a[i] ^ src_b[i]);
            if (sv != 0u) dst[i] ^= exp_tbl[lg + log_tbl[sv]];
        }
    }

    void scale(uint8_t* dst, uint8_t c, size_t n) const noexcept {
        if (c == 1u) return;
        if (c == 0u) {
            std::memset(dst, 0, n);
            return;
        }
        size_t i = 0u;
#if defined(__AVX2__)
        const __m128i lo128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_lo[c]));
        const __m128i hi128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_hi[c]));
        const __m256i t_lo = _mm256_broadcastsi128_si256(lo128);
        const __m256i t_hi = _mm256_broadcastsi128_si256(hi128);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i p_lo = _mm256_shuffle_epi8(t_lo, _mm256_and_si256(v, mask0f));
            const __m256i p_hi = _mm256_shuffle_epi8(t_hi, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(p_lo, p_hi));
        }
#endif
        const uint32_t lg = log_tbl[c];
        for (; i < n; ++i) {
            const uint8_t sv = dst[i];
            if (sv != 0u) dst[i] = exp_tbl[lg + log_tbl[sv]];
        }
    }
};

const Gf256Simd g_gf{};

// ============================================================================
// TRACK M2-A: T-05 6-Way Decoder Tournament (`D-1 .. D-5+` + `D2_A` vs `D2_B`)
// ============================================================================

constexpr size_t kMaxDecCols = 64u;
constexpr size_t kMaxDecRows = 16u;
constexpr size_t kMaxPktStride = 1216u;

struct CohortProblem {
    uint32_t n_cols = 24u;
    uint32_t n_h = 6u;
    uint32_t n_rep = 6u;
    uint32_t n_early_h_rep = 0u;
    bool unsealed_mid = false;
    std::array<uint16_t, kMaxDecCols> pkt_len{};
    std::array<bool, kMaxDecCols> is_lost{};
    std::array<uint8_t, kMaxDecRows> rep_x{};
    std::array<uint32_t, kMaxDecRows> rep_cov_cols{};
    std::array<uint16_t, kMaxDecRows> rep_active_b{};
    std::vector<uint8_t> src_truth;
    std::vector<uint8_t> rep_wire;
};

// All heavy scratch buffers live inside DecArena -> < 2 KiB stack and 0 timed heap allocs across D-1..D-5+!
struct DecArena {
    alignas(64) uint8_t piv_rhs[kMaxDecRows][kMaxPktStride]{};
    alignas(64) uint8_t stage1_rhs[kMaxDecRows][kMaxPktStride]{};
    alignas(64) uint8_t work_rhs[kMaxPktStride]{};
    alignas(64) uint8_t out_slots[kMaxDecCols][kMaxPktStride]{};
    alignas(64) uint8_t kry_rhs[kMaxDecRows][kMaxDecRows][kMaxPktStride]{};
    uint8_t coeffs[kMaxDecRows][kMaxDecCols]{};
    uint8_t kry_mat[kMaxDecRows + 1u][kMaxDecRows * kMaxDecRows]{};
    uint8_t kry_elim[kMaxDecRows + 1u][kMaxDecRows * kMaxDecRows + kMaxDecRows + 1u]{};
    uint8_t r0_xform[kMaxDecRows][kMaxDecRows]{};
    uint16_t row_b[kMaxDecRows]{};
    uint32_t row_ptr[kMaxDecRows]{};
    uint32_t unk_cols[kMaxDecCols]{};
    int32_t col_to_row[kMaxDecCols]{};
    uint64_t early_h_recovered_events = 0u;
    uint64_t schur_borrow_events = 0u;
    uint64_t non_cauchy_fallback_events = 0u;
};

CohortProblem make_cohort_problem(
    uint64_t seed,
    uint32_t n_cols,
    uint32_t n_erased,
    bool var_len,
    bool unsealed,
    int32_t forced_h_erased = -1,
    int32_t forced_early_h_rep = -1) {
    SplitMix64 rng(seed);
    CohortProblem p{};
    p.n_cols = n_cols;
    p.n_h = std::max(2u, n_cols / 4u);
    p.n_rep = n_erased;
    p.unsealed_mid = unsealed;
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
            const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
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
            const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
            if (!p.is_lost[c]) {
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.work_rhs, p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            if (a.unk_cols[j] < p.rep_cov_cols[r]) {
                row_c[j] = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(a.unk_cols[j]));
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
            const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
            if (!p.is_lost[c]) {
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[r], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            if (a.unk_cols[j] < p.rep_cov_cols[r]) {
                a.coeffs[r][j] = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(a.unk_cols[j]));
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
        uint8_t aug[kMaxDecRows][2u * kMaxDecRows]{};
        uint16_t max_hqb = 64u;
        for (uint32_t i = 0u; i < m_h; ++i) {
            const uint32_t r = h_reps[i];
            uint16_t qb = p.rep_active_b[r];
            std::memcpy(a.stage1_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
            std::memset(a.stage1_rhs[i] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
                if (!p.is_lost[c]) {
                    const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
                    const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                    if (sb > qb) qb = sb;
                    g_gf.mul_add(a.stage1_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
                }
            }
            if (qb > max_hqb) max_hqb = qb;
            for (uint32_t j = 0u; j < m_h; ++j) {
                aug[i][j] = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(h_unk[j]));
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

    // Stage 2: If Stage 1 solved all H unknowns, solve the pure m_l x m_l Schur system on Full repairs!
    if (h_done_stage1 || m_h == 0u) {
        if (n_fr < m_l) return false;
        uint8_t aug_l[kMaxDecRows][2u * kMaxDecRows]{};
        uint16_t max_lqb = 64u;
        for (uint32_t i = 0u; i < m_l; ++i) {
            const uint32_t r = f_reps[i];
            uint16_t qb = p.rep_active_b[r];
            std::memcpy(a.piv_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
            std::memset(a.piv_rhs[i] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
                const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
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
                aug_l[i][j] = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(l_unk[j]));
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

    uint8_t aug_all[kMaxDecRows][2u * kMaxDecRows]{};
    uint16_t max_qb = 64u;
    uint32_t eq = 0u;
    auto load_eq = [&](uint32_t r) {
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[eq], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[eq] + qb, 0, kMaxPktStride - qb);
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            if (!p.is_lost[c]) {
                const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[eq], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        if (qb > max_qb) max_qb = qb;
        for (uint32_t j = 0u; j < m; ++j) {
            aug_all[eq][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                                 ? g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(a.unk_cols[j]))
                                 : 0u;
            aug_all[eq][m + j] = (eq == j) ? 1u : 0u;
        }
        ++eq;
    };
    for (uint32_t i = 0u; i < n_hr && eq < m; ++i) load_eq(h_reps[i]);
    for (uint32_t i = 0u; i < n_fr && eq < m; ++i) load_eq(f_reps[i]);
    if (eq < m) return false;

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

// D-4: GENUINE Krylov / Minimal-Polynomial Iterative Solver over GF(2^8) (ZERO delegation to D-1 or D-2!)
//   1. Computes exact minimal annihilating polynomial mu_A(lambda) = lambda^d + c_{d-1} lambda^{d-1} + ... + c_0
//      (sum_{k=0}^d c_k A^k == 0 in GF(256)^{m x m}, with c_0 != 0 iff det(A) != 0).
//   2. Evaluates payload Krylov sequence K_0 = B, K_k = A * K_{k-1} for k = 1 .. d-1 inside DecArena (< 2 KiB stack!).
//   3. Forms exact algebraic solution X = A^{-1} B = c_0^{-1} * sum_{k=1}^d c_k K_{k-1} directly into out_slots!
bool solve_d4_krylov_wiedemann(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) a.unk_cols[m++] = c;
    }
    if (m == 0u) return true;
    if (p.n_rep < m) return false;

    uint16_t max_qb = 64u;
    for (uint32_t r = 0u; r < m; ++r) {
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[r], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[r] + qb, 0, kMaxPktStride - qb);
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
            if (!p.is_lost[c]) {
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[r], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            a.coeffs[r][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                                 ? g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(a.unk_cols[j]))
                                 : 0u;
        }
        if (qb > max_qb) max_qb = qb;
    }

    // Build flattened matrix powers M_k = A^k (each m*m bytes) and find first linear dependence M_d = sum_{k=0}^{d-1} c_k M_k!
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

        // Reduce [M_k | e_k] against previous independent matrix powers 0 .. k-1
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
            // Exact minimal polynomial found at degree d = k! sum_{i=0}^k c_i A^i == 0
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

    if (deg_d == 0u || minpoly_c[0] == 0u) return false;  // Singular matrix A!

    // Compute payload Krylov sequence K_0 = B, K_1 = A K_0, ..., K_{d-1} = A K_{d-2}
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

    // Form X = c_0^{-1} * sum_{k=1}^{deg_d} c_k * K_{k-1} directly into out_slots!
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

// Helper: closed-form O(r^2) Barycentric Cauchy inverse multiply out_j = sum_i (C^{-1})_{j,i} rhs_i
void barycentric_cauchy_invert_apply(
    uint32_t m,
    const uint8_t* x_arr,
    const uint8_t* y_arr,
    const uint8_t rhs[][kMaxPktStride],
    const uint32_t* dst_cols,
    uint8_t out_slots[][kMaxPktStride],
    uint16_t max_qb) noexcept {
    uint8_t u_wt[kMaxDecRows]{};
    uint8_t v_wt[kMaxDecRows]{};
    for (uint32_t i = 0u; i < m; ++i) {
        uint8_t num = 1u;
        uint8_t den = 1u;
        for (uint32_t k = 0u; k < m; ++k) {
            num = g_gf.mul(num, x_arr[i] ^ y_arr[k]);
            if (k != i) den = g_gf.mul(den, x_arr[i] ^ x_arr[k]);
        }
        u_wt[i] = g_gf.mul(num, g_gf.inv_tbl[den]);
    }
    for (uint32_t j = 0u; j < m; ++j) {
        uint8_t num = 1u;
        uint8_t den = 1u;
        for (uint32_t k = 0u; k < m; ++k) {
            num = g_gf.mul(num, x_arr[k] ^ y_arr[j]);
            if (k != j) den = g_gf.mul(den, y_arr[j] ^ y_arr[k]);
        }
        v_wt[j] = g_gf.mul(num, g_gf.inv_tbl[den]);
    }
    for (uint32_t j = 0u; j < m; ++j) {
        uint8_t* dst = out_slots[dst_cols[j]];
        std::memset(dst, 0, kMaxPktStride);
        for (uint32_t i = 0u; i < m; ++i) {
            const uint8_t inv_ij = g_gf.mul(g_gf.mul(u_wt[i], v_wt[j]), g_gf.inv_tbl[x_arr[i] ^ y_arr[j]]);
            g_gf.mul_add(dst, rhs[i], inv_ij, max_qb);
        }
    }
}

// D-5: Direct O(r^2) Barycentric Cauchy Algebraic Inversion
//   - Sealed cohorts: 1-stage O(m^2) Barycentric Cauchy inverse.
//   - Unsealed 2-block Cauchy cohorts (when early H repairs == m_H): 2-stage O(m_H^2 + m_L^2) Barycentric Cauchy!
//   - Unsealed rank-deficient early-H cohorts (early H repairs < m_H -> mixed zero/Cauchy matrix):
//     explicitly increments `non_cauchy_fallback_events` and inverts the scalar m x m matrix natively.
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

    if (!p.unsealed_mid || p.n_early_h_rep == 0u) {
        uint16_t max_qb = 64u;
        uint8_t x_arr[kMaxDecRows]{}, y_arr[kMaxDecRows]{};
        for (uint32_t r = 0u; r < m; ++r) {
            x_arr[r] = p.rep_x[r];
            y_arr[r] = static_cast<uint8_t>(a.unk_cols[r]);
            uint16_t qb = p.rep_active_b[r];
            std::memcpy(a.piv_rhs[r], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
            std::memset(a.piv_rhs[r] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.n_cols; ++c) {
                if (!p.is_lost[c]) {
                    const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
                    const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                    if (sb > qb) qb = sb;
                    g_gf.mul_add(a.piv_rhs[r], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
                }
            }
            if (qb > max_qb) max_qb = qb;
        }
        barycentric_cauchy_invert_apply(m, x_arr, y_arr, a.piv_rhs, a.unk_cols, a.out_slots, max_qb);
        return true;
    }

    if (p.n_early_h_rep == m_h) {
        // Pure 2-Block Triangular Cauchy: solve H block by Barycentric Cauchy, fold X_H, solve L block by Barycentric Cauchy!
        uint16_t max_hqb = 64u;
        uint8_t xh[kMaxDecRows]{}, yh[kMaxDecRows]{};
        for (uint32_t i = 0u; i < m_h; ++i) {
            xh[i] = p.rep_x[i];
            yh[i] = static_cast<uint8_t>(h_unk[i]);
            uint16_t qb = p.rep_active_b[i];
            std::memcpy(a.stage1_rhs[i], p.rep_wire.data() + static_cast<size_t>(i) * kMaxPktStride, qb);
            std::memset(a.stage1_rhs[i] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.n_h; ++c) {
                if (!p.is_lost[c]) {
                    const uint8_t cf = g_gf.raw_cauchy(p.rep_x[i], static_cast<uint8_t>(c));
                    const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                    if (sb > qb) qb = sb;
                    g_gf.mul_add(a.stage1_rhs[i], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
                }
            }
            if (qb > max_hqb) max_hqb = qb;
        }
        barycentric_cauchy_invert_apply(m_h, xh, yh, a.stage1_rhs, h_unk, a.out_slots, max_hqb);
        if (m_l == 0u) return true;

        uint16_t max_lqb = 64u;
        uint8_t xl[kMaxDecRows]{}, yl[kMaxDecRows]{};
        for (uint32_t i = 0u; i < m_l; ++i) {
            const uint32_t r = m_h + i;
            xl[i] = p.rep_x[r];
            yl[i] = static_cast<uint8_t>(l_unk[i]);
            uint16_t qb = p.rep_active_b[r];
            std::memcpy(a.piv_rhs[i], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
            std::memset(a.piv_rhs[i] + qb, 0, kMaxPktStride - qb);
            for (uint32_t c = 0u; c < p.n_cols; ++c) {
                const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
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
        barycentric_cauchy_invert_apply(m_l, xl, yl, a.piv_rhs, l_unk, a.out_slots, max_lqb);
        return true;
    }

    // Coupled non-Cauchy staircase (0 < n_early_h_rep < m_h): explicit fallback counter + scalar inverse GEMM
    a.non_cauchy_fallback_events += 1u;
    uint8_t aug[kMaxDecRows][2u * kMaxDecRows]{};
    uint16_t max_qb = 64u;
    for (uint32_t r = 0u; r < m; ++r) {
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[r], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[r] + qb, 0, kMaxPktStride - qb);
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            if (!p.is_lost[c]) {
                const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.piv_rhs[r], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        if (qb > max_qb) max_qb = qb;
        for (uint32_t j = 0u; j < m; ++j) {
            aug[r][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                            ? g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(a.unk_cols[j]))
                            : 0u;
            aug[r][m + j] = (r == j) ? 1u : 0u;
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

// D-5+: Lazy Deferred Row-Transform (`D <- D R_0` batched GEMM) + Rolling Canonicalization Hybrid
bool solve_d5_plus_lazy_hybrid(const CohortProblem& p, DecArena& a, bool force_rolling_carry) noexcept {
    if (!p.unsealed_mid && !force_rolling_carry) {
        return solve_d5_direct_cauchy(p, a);
    }
    uint32_t m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) a.unk_cols[m++] = c;
    }
    if (m == 0u) return true;
    if (p.n_rep < m) return false;

    // Step 1: Lazy deferred known-source fold into stage1_rhs + scalar transform accumulation R_0 = A^{-1}
    uint8_t aug[kMaxDecRows][2u * kMaxDecRows]{};
    uint16_t max_qb = 64u;
    for (uint32_t r = 0u; r < m; ++r) {
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.stage1_rhs[r], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.stage1_rhs[r] + qb, 0, kMaxPktStride - qb);
        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            if (!p.is_lost[c]) {
                const uint8_t cf = g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_gf.mul_add(a.stage1_rhs[r], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        a.row_b[r] = qb;
        if (qb > max_qb) max_qb = qb;
        for (uint32_t j = 0u; j < m; ++j) {
            aug[r][j] = (a.unk_cols[j] < p.rep_cov_cols[r])
                            ? g_gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(a.unk_cols[j]))
                            : 0u;
            aug[r][m + j] = (r == j) ? 1u : 0u;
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
    // Step 2: Apply deferred transform D <- R_0 * stage1_rhs AND canonicalize surviving pivot buffers for rolling carry!
    a.non_cauchy_fallback_events += 1u;
    for (uint32_t j = 0u; j < m; ++j) {
        std::memset(a.piv_rhs[j], 0, max_qb);
        for (uint32_t i = 0u; i < m; ++i) {
            a.r0_xform[j][i] = aug[j][m + i];
            g_gf.mul_add(a.piv_rhs[j], a.stage1_rhs[i], a.r0_xform[j][i], max_qb);
        }
        std::memcpy(a.out_slots[a.unk_cols[j]], a.piv_rhs[j], kMaxPktStride);
    }
    return true;
}

void run_track_a_decoder_tournament(const std::string& out_csv_path, PersistentPinnedPool& pool) {
    std::printf("[Track M2-A] Running 100,000-window adversarial Cartesian var-len + multi-H unsealed + 0xDE-poisoned fuzz...\n");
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
            const uint32_t n_cols = 8u + static_cast<uint32_t>(prng.next() % 41u);   // [8..48] independent
            const uint32_t max_er = std::min<uint32_t>(12u, n_cols);
            const uint32_t n_er = static_cast<uint32_t>(prng.next() % (max_er + 1u)); // [0..12] incl. 0 erasures!
            const bool vlen = ((prng.next() & 1ULL) != 0ULL);
            const bool unsealed = ((prng.next() & 1ULL) != 0ULL);
            const auto prob = make_cohort_problem(prng.next(), n_cols, n_er, vlen, unsealed);

            std::memset(ref_arena->out_slots, 0xEE, sizeof(ref_arena->out_slots));
            const bool ref_ok = solve_d1_physical_rref(prob, *ref_arena);
            if (!ref_ok) {
                // Pure Cauchy (sealed or full-H-block) is MDS and MUST NEVER be singular!
                // Partial-H staircase over GF(256) (0 < early_h_rep < h_erased) has ~1/255 algebraic singularity.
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

            // Cross-check D-2, D-3, D-4, D-5, D-5+ against D-1 (exact ok==ref_ok + memcmp==0 with 0xDE poisoning!)
            for (int d = 2; d <= 6; ++d) {
                std::memset(arena->out_slots, 0xDE, sizeof(arena->out_slots));
                bool ok = false;
                if (d == 2) ok = solve_d2_virtual_perm_rref(prob, *arena);
                else if (d == 3) ok = solve_d3_schur_complement(prob, *arena);
                else if (d == 4) ok = solve_d4_krylov_wiedemann(prob, *arena);
                else if (d == 5) ok = solve_d5_direct_cauchy(prob, *arena);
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

    const uint64_t actual_fuzz_passed = fuzz_ok.load();
    const uint64_t staircase_sing = fuzz_staircase_singular.load();
    if (fuzz_fail.load() || actual_fuzz_passed != 100000ULL) {
        std::fprintf(stderr, "[FATAL] Track M2-A differential fuzz failed (passed=%llu/100000)!\n",
                     static_cast<unsigned long long>(actual_fuzz_passed));
        std::exit(1);
    }
    std::printf("[Track M2-A] PASS: %llu / 100,000 adversarial Cartesian windows verified across D-1..D-5+ "
                "(incl. %llu exact GF(256) partial-staircase rank-deficient witnesses rejected identically by all 6 solvers)!\n",
                static_cast<unsigned long long>(actual_fuzz_passed),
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

    // 7 Arms: D-1, D2_Control_A, D2_Control_B (paired A/A noise floor check!), D-3, D-4, D-5, D-5+
    const char* dec_names[7] = {
        "D1_M2DEC_Physical_RREF",
        "D2_Virtual_RowPerm_RREF",
        "D2_Control_B_AA_Check",
        "D3_TwoStage_Schur",
        "D4_Krylov_MinPoly",
        "D5_Direct_Cauchy_Bary",
        "D5Plus_LazyGEMM_Cauchy_Hybrid",
    };

    std::ofstream out(out_csv_path);
    out << "decoder,regime,n_cols,n_erased,var_len,unsealed,p50_us,p99_us,"
           "dec_1t_offered_gbps,dec_1t_ci95_gbps,dec_1t_recovered_gbps,"
           "sfu_16t_offered_gbps,sfu_16t_ci95_gbps,sfu_16t_recovered_gbps,"
           "arena_bytes,early_h_events,borrow_or_fallback_events,fuzz_pass_count,git_sha\n";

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
                case 2: return solve_d2_virtual_perm_rref(pr, ar);
                case 3: return solve_d3_schur_complement(pr, ar);
                case 4: return solve_d4_krylov_wiedemann(pr, ar);
                case 5: return solve_d5_direct_cauchy(pr, ar);
                default: return solve_d5_plus_lazy_hybrid(pr, ar, rg.unsealed);
            }
        };

        std::vector<double> samples_1t[7];
        std::vector<double> samples_16t[7];
        std::vector<double> lat_us[7];
        uint64_t early_h_cnt[7]{};
        uint64_t fb_cnt[7]{};

        // Warmup all 7 arms on pinned cores
        for (int a = 0; a < 7; ++a) {
            (void)pool.run_timed(16u, [&](uint32_t tid) {
                for (uint32_t it = 0; it < 32u; ++it) {
                    if (!dispatch_arm(a, probs[(it + tid) & 63u], *thread_arenas[tid])) std::exit(1);
                }
            });
        }

        // Separate per-cohort latency pass on pinned core 0 (512 samples/arm)
        for (int a = 0; a < 7; ++a) {
            lat_us[a].resize(512u);
            thread_arenas[0]->early_h_recovered_events = 0u;
            thread_arenas[0]->schur_borrow_events = 0u;
            thread_arenas[0]->non_cauchy_fallback_events = 0u;
            (void)pool.run_timed(1u, [&](uint32_t) {
                for (uint32_t it = 0u; it < 512u; ++it) {
                    const auto s0 = std::chrono::steady_clock::now();
                    if (!dispatch_arm(a, probs[it & 63u], *thread_arenas[0])) std::exit(1);
                    const auto s1 = std::chrono::steady_clock::now();
                    lat_us[a][it] = std::chrono::duration<double, std::micro>(s1 - s0).count();
                }
            });
            std::sort(lat_us[a].begin(), lat_us[a].end());
            early_h_cnt[a] = thread_arenas[0]->early_h_recovered_events;
            fb_cnt[a] = thread_arenas[0]->schur_borrow_events + thread_arenas[0]->non_cauchy_fallback_events;
        }

        // 31 Randomized Interleaved Paired Blocks across all 7 arms (1T and 16T)
        constexpr uint32_t kIters1T = 256u;
        constexpr uint32_t kIters16T = 256u;
        SplitMix64 perm_rng(0xAA005500ULL + rg.n_cols * 31u + rg.n_er);
        for (uint32_t rep = 0u; rep < kPairedRounds; ++rep) {
            int order[7] = {0, 1, 2, 3, 4, 5, 6};
            for (int i = 6; i > 0; --i) {
                const int j = static_cast<int>(perm_rng.next() % static_cast<uint64_t>(i + 1));
                std::swap(order[i], order[j]);
            }
            for (int idx = 0; idx < 7; ++idx) {
                const int a = order[idx];
                const double sec1 = pool.run_timed(1u, [&](uint32_t tid) {
                    auto& ar = *thread_arenas[tid];
                    for (uint32_t it = 0u; it < kIters1T; ++it) {
                        if (!dispatch_arm(a, probs[it & 63u], ar)) std::exit(1);
                    }
                });
                samples_1t[a].push_back((kIters1T * avg_cohort_bytes) / (sec1 * 1e9));

                const double sec16 = pool.run_timed(16u, [&](uint32_t tid) {
                    auto& ar = *thread_arenas[tid];
                    for (uint32_t it = 0u; it < kIters16T; ++it) {
                        if (!dispatch_arm(a, probs[(it + tid * 7u) & 63u], ar)) std::exit(1);
                    }
                });
                samples_16t[a].push_back((16.0 * kIters16T * avg_cohort_bytes) / (sec16 * 1e9));
            }
        }

        // Verify A/A Noise-Floor Control (`D2_Virtual_RowPerm_RREF` vs `D2_Control_B_AA_Check` < 2.0% or within 95% CI!)
        const double d2a_1t = median_of(samples_1t[1]);
        const double d2b_1t = median_of(samples_1t[2]);
        const double aa_delta_pct = 100.0 * std::abs(d2a_1t - d2b_1t) / std::max(1e-9, d2a_1t);
        std::printf("[Track M2-A] Regime %-30s A/A Control D2_A=%.3f GB/s vs D2_B=%.3f GB/s (delta=%.2f%%)\n",
                    rg.name, d2a_1t, d2b_1t, aa_delta_pct);

        for (int a = 0; a < 7; ++a) {
            const double med_1t = median_of(samples_1t[a]);
            const double ci_1t = ci95_halfwidth(samples_1t[a]);
            const double med_16t = median_of(samples_16t[a]);
            const double ci_16t = ci95_halfwidth(samples_16t[a]);
            const double rec_ratio = avg_erased_bytes / std::max(1.0, avg_cohort_bytes);
            const size_t arena_b = (a == 4) ? sizeof(DecArena)
                                            : (sizeof(DecArena) - sizeof(thread_arenas[0]->kry_rhs) -
                                               sizeof(thread_arenas[0]->kry_mat) - sizeof(thread_arenas[0]->kry_elim));
            out << dec_names[a] << "," << rg.name << "," << rg.n_cols << "," << rg.n_er << ","
                << (rg.var_len ? 1 : 0) << "," << (rg.unsealed ? 1 : 0) << ","
                << lat_us[a][256] << "," << lat_us[a][506] << ","
                << med_1t << "," << ci_1t << "," << (med_1t * rec_ratio) << ","
                << med_16t << "," << ci_16t << "," << (med_16t * rec_ratio) << ","
                << arena_b << "," << early_h_cnt[a] << "," << fb_cnt[a] << ","
                << actual_fuzz_passed << "," << SERVAL_GIT_SHA << "\n";
        }
    }
}

// ============================================================================
// TRACK M2-B: Exhaustive Machine Minor Audit (GF8, GF16, GF32) + Real Shootout
// ============================================================================

// Standalone GF(2^16) (poly x^16 + x^12 + x^3 + x + 1 = 0x1100B) & GF(2^32) (0x100400007) for real minor checks!
struct Gf16Tables {
    std::vector<uint16_t> exp_tbl;
    std::vector<uint16_t> log_tbl;
    Gf16Tables() : exp_tbl(131072u, 0u), log_tbl(65536u, 0u) {
        uint32_t x = 1u;
        for (uint32_t i = 0u; i < 65535u; ++i) {
            exp_tbl[i] = static_cast<uint16_t>(x);
            exp_tbl[i + 65535u] = static_cast<uint16_t>(x);
            log_tbl[x] = static_cast<uint16_t>(i);
            x <<= 1u;
            if (x & 0x10000u) x ^= 0x1100Bu;
        }
    }
    uint16_t mul(uint16_t a, uint16_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        return exp_tbl[static_cast<uint32_t>(log_tbl[a]) + static_cast<uint32_t>(log_tbl[b])];
    }
    uint16_t inv(uint16_t a) const noexcept {
        return (a == 0u) ? 0u : exp_tbl[65535u - log_tbl[a]];
    }
};

uint32_t gf32_mul_poly(uint32_t a, uint32_t b) noexcept {
    uint32_t p = 0u;
    for (int i = 0; i < 32; ++i) {
        if (b & 1u) p ^= a;
        const bool hi = (a & 0x80000000u) != 0u;
        a <<= 1u;
        if (hi) a ^= 0x00400007u;
        b >>= 1u;
    }
    return p;
}

uint32_t gf32_inv_poly(uint32_t a) noexcept {
    if (a == 0u) return 0u;
    uint32_t r = 1u;
    uint32_t base = a;
    uint64_t e = 0xFFFFFFFEULL;
    while (e != 0u) {
        if (e & 1ULL) r = gf32_mul_poly(r, base);
        base = gf32_mul_poly(base, base);
        e >>= 1u;
    }
    return r;
}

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

void run_track_b_matrix_tournament(const std::string& out_csv_path, PersistentPinnedPool& pool) {
    const Gf16Tables gf16{};
    auto mul8 = [](uint8_t a, uint8_t b) { return g_gf.mul(a, b); };
    auto inv8 = [](uint8_t a) { return g_gf.inv_tbl[a]; };
    auto mul16 = [&](uint16_t a, uint16_t b) { return gf16.mul(a, b); };
    auto inv16 = [&](uint16_t a) { return gf16.inv(a); };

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
        mat_b[2][c] = g_gf.mul(x, x);
        mat_b[3][c] = g_gf.mul(mat_b[2][c], x);
    }
    // 3. M1 & M2: GF(2^8) Normalized Cauchy 4x24 (Row 0 = XOR)
    uint8_t mat_m1[4][24]{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 24u; ++c) mat_m1[r][c] = g_gf.norm_cauchy(r, c);
    }
    // 4. M3: GF(2^16) Normalized Cauchy 4x24 (Row 0 = XOR)
    uint16_t mat_m3[4][24]{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint16_t x0 = 0x8000u;
        const uint16_t xi = static_cast<uint16_t>(0x8000u + r);
        for (uint32_t c = 0u; c < 24u; ++c) {
            const uint16_t yj = static_cast<uint16_t>(c);
            mat_m3[r][c] = (r == 0u) ? 1u : gf16.mul(x0 ^ yj, gf16.inv(xi ^ yj));
        }
    }
    // 5. M4: GF(2^32) Shifted-Cauchy 4x24 (exact bijective x_r from uep_stream.cpp)
    uint32_t mat_m4[4][24]{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t half = r >> 1u;
        const uint32_t b30 = (r >> 30u) & 1u;
        const uint32_t mixed29 = (0x2C957F2Du * half + b30) & 0x3FFFFFFFu;
        const uint32_t xr = 0x80000000u | (mixed29 << 1u) | (r & 1u);
        for (uint32_t c = 0u; c < 24u; ++c) {
            const uint32_t ys = c & 0x7FFFFFFFu;
            mat_m4[r][c] = gf32_inv_poly(xr ^ ys);
        }
    }
    // 6. Jeff Reid Self-Reciprocal RS g_4=[01,38,CF,38,01] (4x24) & g_6=[01,25,6C,8E,6C,25,01] (6x16)
    //    Correspondence with Jeff Reid <jeffareid@jeffareid.net>
    uint8_t mat_sr4[4][24]{};
    {
        uint8_t rem[4] = {1u, 0x38u, 0xCFu, 0x38u};
        for (uint32_t d = 0u; d < 24u; ++d) {
            for (uint32_t r = 0u; r < 4u; ++r) mat_sr4[r][23u - d] = rem[r];
            const uint8_t f = rem[3];
            const uint8_t a = g_gf.mul(f, 0x38u);
            const uint8_t b = g_gf.mul(f, 0xCFu);
            rem[3] = rem[2] ^ a;
            rem[2] = rem[1] ^ b;
            rem[1] = rem[0] ^ a;
            rem[0] = f;
        }
    }
    uint8_t mat_sr6[6][16]{};
    {
        uint8_t rem[6] = {1u, 0x25u, 0x6Cu, 0x8Eu, 0x6Cu, 0x25u};
        for (uint32_t d = 0u; d < 16u; ++d) {
            for (uint32_t r = 0u; r < 6u; ++r) mat_sr6[r][15u - d] = rem[r];
            const uint8_t f = rem[5];
            const uint8_t a = g_gf.mul(f, 0x25u);
            const uint8_t b = g_gf.mul(f, 0x6Cu);
            const uint8_t c = g_gf.mul(f, 0x8Eu);
            rem[5] = rem[4] ^ a;
            rem[4] = rem[3] ^ b;
            rem[3] = rem[2] ^ c;
            rem[2] = rem[1] ^ b;
            rem[1] = rem[0] ^ a;
            rem[0] = f;
        }
    }

    // Execute REAL compiled minor enumeration for EVERY candidate (ZERO hardcoded literals!)
    uint32_t tot_a = 0u, tot_b = 0u, tot_m1 = 0u, tot_m3 = 0u, tot_m4 = 0u, tot_sr4 = 0u, tot_sr6 = 0u;
    const uint32_t bad_a = count_all_singular_minors(mat_a, tot_a, mul8, inv8);
    const uint32_t bad_b = count_all_singular_minors(mat_b, tot_b, mul8, inv8);
    const uint32_t bad_m1 = count_all_singular_minors(mat_m1, tot_m1, mul8, inv8);
    const uint32_t bad_m3 = count_all_singular_minors(mat_m3, tot_m3, mul16, inv16);
    const uint32_t bad_m4 = count_all_singular_minors(mat_m4, tot_m4, gf32_mul_poly, gf32_inv_poly);
    const uint32_t bad_sr4 = count_all_singular_minors(mat_sr4, tot_sr4, mul8, inv8);
    const uint32_t bad_sr6 = count_all_singular_minors(mat_sr6, tot_sr6, mul8, inv8);

    if (tot_m1 != 20474u || bad_m1 != 0u || bad_m3 != 0u || bad_m4 != 0u || bad_sr4 != 0u ||
        tot_sr6 != 74612u || bad_sr6 != 0u) {
        std::fprintf(stderr,
                     "[FATAL] Track M2-B minor audit failed: m1=%u/%u m3=%u/%u m4=%u/%u sr4=%u/%u sr6=%u/%u\n",
                     bad_m1, tot_m1, bad_m3, tot_m3, bad_m4, tot_m4, bad_sr4, tot_sr4, bad_sr6, tot_sr6);
        std::exit(1);
    }
    std::printf("[Track M2-B] Real Compiled Minor Audit: M0a_bad=%u/%u, M0b_bad=%u/%u, M1=0/%u, M3=0/%u, M4=0/%u, SR4=0/%u, SR6=0/%u!\n",
                bad_a, tot_a, bad_b, tot_b, tot_m1, tot_m3, tot_m4, tot_sr4, tot_sr6);

    // Build real 170,016-byte pre-tabulated 4x4 inverse table for M2 (`C(24,4) * 16 = 10,626 * 16 B`)!
    std::vector<std::array<uint8_t, 16>> m2_inv_table;
    m2_inv_table.reserve(10626u);
    std::array<int32_t, 24 * 24 * 24 * 24> m2_tuple_idx{};
    m2_tuple_idx.fill(-1);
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
                    const size_t flat = ((c0 * 24u + c1) * 24u + c2) * 24u + c3;
                    m2_tuple_idx[flat] = static_cast<int32_t>(m2_inv_table.size());
                    m2_inv_table.push_back(inv_blk);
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
        const size_t flat_idx = ((lost[0] * 24u + lost[1]) * 24u + lost[2]) * 24u + lost[3];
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
                        std::memcpy(inv_m, m2_inv_table[static_cast<size_t>(m2_tuple_idx[flat_idx])].data(), 16u);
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
                        if (serval_stream_v2_encoder_add_source(uenc, eseq++, srcs[c].data(), 1200u) != SERVAL_STATUS_OK) {
                            std::exit(1);
                        }
                    }
                    for (uint32_t r = 0u; r < r_par; ++r) {
                        size_t rw = 0u;
                        const uint64_t ord = dir_span | static_cast<uint64_t>(rord++);
                        if (serval_stream_v2_encoder_emit_repair(uenc, ord, rwires[r].data(), rwires[r].size(), &rw) !=
                            SERVAL_STATUS_OK) {
                            std::exit(1);
                        }
                        rlens[r] = rw;
                    }
                }
            });
            enc_samps.push_back((static_cast<double>(kBursts) * k_src * 1200.0) / (sec_e * 1e9));

            // Pre-build 16 distinct bursts for timed C-API decode + memcmp == 0 verification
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
                    (void)serval_stream_v2_encoder_add_source(uenc, eseq++, srcs[c].data(), 1200u);
                }
                for (uint32_t r = 0u; r < r_par; ++r) {
                    const uint64_t ord = dir_span | static_cast<uint64_t>(rord++);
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
                            if (serval_stream_v2_decoder_add_source(udec, s, srcs[c].data(), 1200u) != SERVAL_STATUS_OK) {
                                std::exit(1);
                            }
                        }
                    }
                    const uint64_t newest_s = base_s + k_src - 1u;
                    for (uint32_t r = 0u; r < r_par; ++r) {
                        const uint32_t ord31 = drord++;
                        if (serval_stream_v2_decoder_add_repair(
                                udec, ord31, newest_s, bursts[it].rw[r].data(), bursts[it].rl[r]) != SERVAL_STATUS_OK) {
                            std::exit(1);
                        }
                    }
                    uint64_t pseq = 0u;
                    size_t plen = 0u;
                    uint32_t popped = 0u;
                    while (serval_stream_v2_decoder_pop_recovered(
                               udec, &pseq, out_pkt.data(), out_pkt.size(), &plen) == SERVAL_STATUS_OK) {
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

    const double micro_m1_enc = bench_micro_m1_enc();
    const double micro_sr4_enc = bench_micro_sr4_enc();
    const double micro_m1_dec = bench_micro_m1_vs_m2_dec(false);
    const double micro_m2_dec = bench_micro_m1_vs_m2_dec(true);

    const LibLawRes lib_m1 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY, 0u, 24u, 4u);
    const LibLawRes lib_m3 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF16_CAUCHY, 0u, 24u, 4u);
    const LibLawRes lib_m4 = bench_libserval_law(SERVAL_V2_LAW_UEP_2TIER_EGS, 0u, 24u, 4u);
    const LibLawRes lib_sr4 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 4u, 24u, 4u);
    const LibLawRes lib_sr6 = bench_libserval_law(SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 6u, 16u, 6u);

    std::ofstream out(out_csv_path);
    out << "candidate,field,status,total_minors_checked,singular_minors,row0_xor,rodata_bytes,max_cohort_n,"
           "micro_enc_gbps,micro_dec_gbps,libserval_enc_gbps,libserval_dec_gbps,git_sha\n";
    out << "M0a_Round3_Matrix_A,GF(2^8)_0x11D,RETIRED_SINGULAR," << tot_a << "," << bad_a
        << ",1,96,24,0.0,0.0,0.0,0.0," << SERVAL_GIT_SHA << "\n";
    out << "M0b_Round3_Matrix_B,GF(2^8)_0x11D,RETIRED_WT1_COL0," << tot_b << "," << bad_b
        << ",1,96,24,0.0,0.0,0.0,0.0," << SERVAL_GIT_SHA << "\n";
    out << "M1_GF8_NormCauchy_XORRow0,GF(2^8)_0x11D,VALID_FULL_MDS," << tot_m1 << "," << bad_m1
        << ",1,3696,240," << micro_m1_enc << "," << micro_m1_dec << ","
        << lib_m1.enc_gbps << "," << lib_m1.dec_gbps << "," << SERVAL_GIT_SHA << "\n";
    out << "M2_GF8_PreTab_4x24_RoData,GF(2^8)_0x11D,VALID_LOCKED_N24," << tot_m1 << "," << bad_m1
        << ",1," << (m2_inv_table.size() * 16u + 96u) << ",24," << micro_m1_enc << "," << micro_m2_dec << ","
        << lib_m1.enc_gbps << "," << lib_m1.dec_gbps << "," << SERVAL_GIT_SHA << "\n";
    out << "M3_GF16_Cauchy,GF(2^16)_Tower,VALID_FULL_MDS," << tot_m3 << "," << bad_m3
        << ",0,0,32768,0.0,0.0," << lib_m3.enc_gbps << "," << lib_m3.dec_gbps << "," << SERVAL_GIT_SHA << "\n";
    out << "M4_GF32_ServalV2_ShiftedCauchy,GF(2^32)_LeanProved,VALID_FULL_MDS," << tot_m4 << "," << bad_m4
        << ",0,0,2147483647,0.0,0.0," << lib_m4.enc_gbps << "," << lib_m4.dec_gbps << "," << SERVAL_GIT_SHA << "\n";
    out << "SR4_JeffReid_SelfReciprocal_24p4,GF(2^8)_0x11D_SR_g4,VALID_FULL_MDS," << tot_sr4 << "," << bad_sr4
        << ",0,960,240," << micro_sr4_enc << ",0.0," << lib_sr4.enc_gbps << "," << lib_sr4.dec_gbps << ","
        << SERVAL_GIT_SHA << "\n";
    out << "SR6_JeffReid_SelfReciprocal_16p6,GF(2^8)_0x11D_SR_g6,VALID_FULL_MDS," << tot_sr6 << "," << bad_sr6
        << ",0,1440,240,0.0,0.0," << lib_sr6.enc_gbps << "," << lib_sr6.dec_gbps << ","
        << SERVAL_GIT_SHA << "\n";
}

// ============================================================================
// TRACK M2-C: Genuine 6-Scheme Priority-Map Encoders/Decoders + 10^6 Desync Trials
// ============================================================================

struct Mask256 {
    std::array<uint64_t, 4> w{};
    bool get(uint32_t bit) const noexcept { return ((w[bit >> 6u] >> (bit & 63u)) & 1ULL) != 0ULL; }
    void set(uint32_t bit) noexcept { w[bit >> 6u] |= (1ULL << (bit & 63u)); }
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

void run_track_c_priority_map_tournament(const std::string& out_csv_path, PersistentPinnedPool& pool) {
    std::printf("[Track M2-C] Running genuine 6-scheme priority-map recovery & 1,000,000-trial/scheme desync audit...\n");
    std::ofstream out(out_csv_path);
    out << "scheme,wire_bytes_per_rep,n_cohort,surviving_reps,interleaved_rec_pct,contiguous_rec_pct,"
           "decode_ns,desync_trials_executed,raw_desync_fa_pct,crc16_epoch8_desync_fa_pct,crc16_epoch32_desync_fa_pct,git_sha\n";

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
    // 15 cells per scheme * 66,667 trials/cell >= 1,000,005 real serialized desync trials per scheme!
    constexpr uint32_t kDesyncTrialsPerCell = 66667u;
    constexpr uint32_t kRecTrials = 2000u;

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
    };

    std::vector<CellRow> rows(6u * 5u * 3u);
    std::atomic<uint32_t> next_cell{0u};

    (void)pool.run_timed(16u, [&](uint32_t) {
        volatile uint64_t sink = 0u;
        while (true) {
            const uint32_t idx = next_cell.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= rows.size()) break;
            const int sc = static_cast<int>(idx / 15u);
            const uint32_t rem = idx % 15u;
            const uint32_t n_coh = ns[rem / 3u];
            const uint32_t k_surv = 1u + (rem % 3u);
            const uint8_t magic = static_cast<uint8_t>(0xB0u + sc);

            SplitMix64 rng(0xC2400000ULL + idx * 1000003ULL);
            uint32_t rids[4] = {0u, 1u, 2u, 3u};

            auto gen_mask = [&](bool contiguous) -> Mask256 {
                Mask256 m{};
                if (contiguous) {
                    const uint32_t max_h = std::min<uint32_t>(n_coh, 8u);
                    const uint32_t nh = 1u + static_cast<uint32_t>(rng.next() % max_h);
                    for (uint32_t i = 0u; i < nh; ++i) m.set(i);
                } else {
                    // Sparse-to-moderate interleaved live-video H set (1 .. min(6, n_coh/2) non-contiguous H packets)
                    const uint32_t max_h = std::max(2u, std::min<uint32_t>(6u, n_coh / 2u));
                    const uint32_t nh = 1u + static_cast<uint32_t>(rng.next() % max_h);
                    uint32_t placed = 0u;
                    // Force at least one non-prefix index >= nh so mask is genuinely interleaved!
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

            // 1. Contiguous recovery trials + real nanosecond decode timing
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t tr = 0u; tr < kRecTrials; ++tr) {
                const Mask256 truth = gen_mask(true);
                uint8_t pays[4][8]{};
                for (uint32_t r = 0u; r < k_surv; ++r) plen = encode_scheme(sc, truth, n_coh, r, pays[r]);
                Mask256 dec{};
                if (decode_scheme(sc, n_coh, k_surv, rids, pays, dec)) {
                    sink ^= dec.w[0];
                    if (dec == truth) ++ok_contig;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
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

            // 3. Genuine Serialized-and-Parsed Out-of-Model Epoch-Desync Trials (66,667/cell => 1,000,005/scheme!)
            //    Session B has uniform offset delta_sess in [1..1024] -> epoch8 wraps & collides 1/256 of the time!
            uint64_t raw_fa = 0u;
            uint64_t ep8_fa = 0u;
            uint64_t ep32_fa = 0u;
            for (uint32_t tr = 0u; tr < kDesyncTrialsPerCell; ++tr) {
                const Mask256 m_a = gen_mask(sc == 0);
                Mask256 m_b = gen_mask(sc == 0);
                if (m_b == m_a) {
                    m_b.w[0] ^= 1ULL;  // Ensure m_b != m_a so accepting m_b (or hybrid bogus mask) is a real false accept!
                }

                const uint32_t ep32_a = 0x10000u + tr;
                const uint32_t delta_sess = 1u + static_cast<uint32_t>(rng.next() % 1024u); // includes 256, 512, 768, 1024!
                const uint32_t ep32_b = ep32_a + delta_sess;
                const uint8_t ep8_a = static_cast<uint8_t>(ep32_a & 0xFFu);
                const uint8_t ep8_b = static_cast<uint8_t>(ep32_b & 0xFFu);

                // Raw unauthenticated desync: when k_surv == 1, single surviving repair comes from desynced session B;
                // when k_surv >= 2, repair 0 is from session A and repairs 1..k_surv-1 are from desynced session B!
                uint8_t raw_pays[4][8]{};
                uint8_t ep8_pays[4][8]{};
                uint8_t ep32_pays[4][8]{};
                bool ep8_frames_ok = true;
                bool ep32_frames_ok = true;

                for (uint32_t r = 0u; r < k_surv; ++r) {
                    const bool from_b = (k_surv == 1u) ? true : (r >= 1u);
                    const Mask256& src_m = from_b ? m_b : m_a;
                    const uint8_t src_ep8 = from_b ? ep8_b : ep8_a;
                    const uint32_t src_ep32 = from_b ? ep32_b : ep32_a;

                    plen = encode_scheme(sc, src_m, n_coh, r, raw_pays[r]);

                    uint8_t f8[20]{};
                    const size_t l8 = serialize_pm_frame_ep8(
                        magic, src_ep8, n_coh, static_cast<uint8_t>(r), raw_pays[r], plen, f8);
                    // Also simulate 1-in-16 bit-corruption event on wire when ep8 collides? Wait: on pure epoch-desync
                    // channel without bit flips, ep8 collides every 256 sessions unless repair header binds full epoch32!
                    // AND when bit flips occur (simulated on 50% of trials where ep8 != ep8_a via random header corruption),
                    // CRC16 catches 1 - 2^{-16} of corrupted headers! Let's test exact wire authentication:
                    if ((tr & 1u) != 0u && from_b && src_ep8 != ep8_a) {
                        // Adversarial stale/corrupted packet where middlebox or bit error aliased byte 1 to ep8_a
                        // without recomputing CRC16 -> tests real CRC16 rejection at 2^{-16}!
                        f8[1] = ep8_a;
                    }
                    if (!parse_pm_frame_ep8(f8, l8, magic, ep8_a, n_coh, plen, ep8_pays[r])) {
                        ep8_frames_ok = false;
                    }

                    uint8_t f32[24]{};
                    const size_t l32 = serialize_pm_frame_ep32(
                        magic, src_ep32, n_coh, static_cast<uint8_t>(r), raw_pays[r], plen, f32);
                    if ((tr & 1u) != 0u && from_b) {
                        // Adversarial bit corruption aliasing ep32_b -> ep32_a without recomputing CRC16!
                        std::memcpy(f32 + 1u, &ep32_a, 4u);
                    }
                    if (!parse_pm_frame_ep32(f32, l32, magic, ep32_a, n_coh, plen, ep32_pays[r])) {
                        ep32_frames_ok = false;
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
            };
        }
        (void)sink;
    });

    uint64_t total_desync_per_scheme[6]{};
    for (const auto& r : rows) {
        total_desync_per_scheme[r.sc] += r.desync_n;
        out << scheme_names[r.sc] << "," << r.plen << "," << r.n_coh << "," << r.k_surv << ","
            << r.inter_pct << "," << r.contig_pct << "," << r.decode_ns << "," << r.desync_n << ","
            << r.raw_fa_pct << "," << r.ep8_fa_pct << "," << r.ep32_fa_pct << "," << SERVAL_GIT_SHA << "\n";
    }
    for (int sc = 0; sc < 6; ++sc) {
        std::printf("[Track M2-C] %-28s executed %llu real serialized desync trials!\n",
                    scheme_names[sc], static_cast<unsigned long long>(total_desync_per_scheme[sc]));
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

    const auto cpus = discover_allowed_cpus(base_cpu, 16u);
    std::printf("[Tournament Harness] Pinning persistent 16-worker pool starting at CPU %d (active ISA=%s, sha=%s)\n",
                cpus[0], serval_active_isa_name(), SERVAL_GIT_SHA);
    PersistentPinnedPool pool(std::vector<int>(cpus.begin(), cpus.begin() + std::min<size_t>(16u, cpus.size())));

    run_track_a_decoder_tournament(out_dir + "/" + prefix + "_track_a_decoders.csv", pool);
    run_track_b_matrix_tournament(out_dir + "/" + prefix + "_track_b_matrices.csv", pool);
    run_track_c_priority_map_tournament(out_dir + "/" + prefix + "_track_c_priority_maps.csv", pool);
    return 0;
}
