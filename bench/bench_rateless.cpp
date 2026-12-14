// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Comprehensive Benchmark & Correctness Gate for cheetah-rateless (serval):
//   1. Mode 1 Encode/Decode Scaling (1, 8, 32, 64 physical cores; single_stream & multi_stream)
//   2. Mode 1 Time-to-First-Repair-Packet (Streaming Online ctz IFFT vs Bulk IFFT)
//   3. Mode 1 Horizon-Independence Sweep (1%..99.9% loss & max_packet_id up to 4,000,000,000)
//   4. Mode 1 10,000-Trial Exact-MDS Monte Carlo Audit (0 / 10,000 failure at exact K)
//   5. Mode 2 Sliding-Window Throughput, p99 Repair Jitter & Burst Recovery vs Direct SIMD Cauchy
//   6. Streaming & File-Transfer Benchmarks (--suite streaming_file: 6A-6E)
//   7. Optical-Diode Steady-State Sender & Straddling Receiver (--suite diode: 7A-7B)
//
// Mandatory bit-exact memcmp verification is enforced on EVERY timed configuration and MC trial.
// Optional --competitor-csv-dir emits serval_mode1.csv, serval_mode1_mc.csv, and serval_mode2.csv
// matching the exact bench/competitors/common/{common_traces.hpp,csv_schema.hpp} schemas.

#if defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || defined(__POPCNT__) || \
    defined(__PCLMUL__) || defined(__AVX__) || defined(__AVX2__) || defined(__GFNI__) || \
    defined(__AVX512F__)
# error "bench_rateless.cpp must be compiled strictly with baseline ISA flags"
#endif

#include "cheetah_rateless.hpp"
#include "internal/kernels/kernels.hpp"

#include "competitors/common/common_traces.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
# include <errno.h>
# include <pthread.h>
# include <sched.h>
# include <sys/stat.h>
# include <sys/types.h>
#elif defined(__APPLE__) || defined(__unix__)
# include <pthread.h>
#elif defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <process.h>
# include <windows.h>
#endif

using namespace serval;
using namespace serval_bench;

namespace {

using Clock = std::chrono::steady_clock;

// Local RAII ISA guard (avoids emitting weak ScopedIsaOverride symbols in Hooks-OFF builds).
class BenchIsaGuard {
public:
    explicit BenchIsaGuard(IsaLevel level) noexcept
        : had_prev_(has_forced_isa()), prev_(active_isa()), applied_(set_forced_isa(level)) {}

    ~BenchIsaGuard() noexcept {
        if (!applied_) return;
        if (had_prev_) {
            (void)set_forced_isa(prev_);
        } else {
            clear_forced_isa();
        }
    }

    BenchIsaGuard(const BenchIsaGuard&) = delete;
    BenchIsaGuard& operator=(const BenchIsaGuard&) = delete;

private:
    bool had_prev_ = false;
    IsaLevel prev_ = IsaLevel::Scalar;
    bool applied_ = false;
};

inline double elapsed_us(Clock::time_point a, Clock::time_point b) noexcept {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

inline double payload_gbps(uint64_t bytes, double us) noexcept {
    return (us > 0.0) ? ((static_cast<double>(bytes) / (us * 1e-6)) / 1e9) : 0.0;
}

inline void do_not_optimize_ptr(const void* p) noexcept {
#if !defined(_MSC_VER)
    asm volatile("" : : "r,m"(p) : "memory");
#else
    (void)p;
#endif
}

// ============================================================================
// 64-Byte Aligned Pre-Faulted Buffer & SpinBarrier
// ============================================================================

static inline bool checked_mul_size(uint64_t a, uint64_t b, size_t& out) noexcept {
    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (a != 0u && b > limit / a) {
        out = 0u;
        return false;
    }
    out = static_cast<size_t>(a * b);
    return true;
}

class AlignedBuf {
public:
    AlignedBuf() noexcept = default;
    explicit AlignedBuf(uint64_t bytes) noexcept {
        if (!allocate(bytes)) {
            std::fprintf(stderr, "[FATAL] AlignedBuf(%llu) allocation failed!\n",
                         static_cast<unsigned long long>(bytes));
            std::abort();
        }
    }
    ~AlignedBuf() noexcept { release(); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    AlignedBuf(AlignedBuf&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
        o.ptr_ = nullptr;
        o.size_ = 0u;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = o.ptr_;
            size_ = o.size_;
            o.ptr_ = nullptr;
            o.size_ = 0u;
        }
        return *this;
    }

    bool allocate(uint64_t bytes) noexcept {
        release();
        if (bytes == 0u) {
            return true;
        }
        if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
            if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                return false;
            }
        }
        const size_t sz = static_cast<size_t>(bytes);
        const size_t padded = align_up(sz, kWorkspaceAlignment);
        if (padded < sz) {
            return false;
        }
        void* p = aligned_alloc_bytes(padded, kWorkspaceAlignment);
        if (!p) {
            return false;
        }
        ptr_ = static_cast<uint8_t*>(p);
        size_ = sz;
        std::memset(ptr_, 0, padded);
        return true;
    }

    bool allocate_mul(uint64_t a, uint64_t b) noexcept {
        size_t total = 0u;
        if (!checked_mul_size(a, b, total)) {
            release();
            return false;
        }
        return allocate(static_cast<uint64_t>(total));
    }

    void release() noexcept {
        if (ptr_) {
            aligned_free_bytes(ptr_);
            ptr_ = nullptr;
            size_ = 0u;
        }
    }

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0u;
};

class SpinBarrier {
public:
    explicit SpinBarrier(int count) noexcept : total_(count) {}

    // Returns the common wall-clock timestamp recorded by the last arriver
    // right before releasing all threads for this generation (2-slot ring
    // guarantees zero data races across consecutive generations).
    Clock::time_point arrive_and_wait() noexcept {
        const uint64_t gen = generation_.load(std::memory_order_acquire);
        const size_t slot = static_cast<size_t>(gen & uint64_t{1u});
        if (waiting_.fetch_add(1, std::memory_order_acq_rel) + 1 == total_) {
            const Clock::time_point ts = Clock::now();
            slot_ts_[slot] = ts;
            waiting_.store(0, std::memory_order_relaxed);
            generation_.fetch_add(1u, std::memory_order_release);
            return ts;
        }
        while (generation_.load(std::memory_order_acquire) == gen) {
            std::this_thread::yield();
        }
        return slot_ts_[slot];
    }

private:
    int total_ = 1;
    std::atomic<int> waiting_{0};
    std::atomic<uint64_t> generation_{0u};
    Clock::time_point slot_ts_[2]{};
};

// ============================================================================
// Physical-Core Topology Discovery & Pinning
// ============================================================================

std::vector<int> discover_physical_cpus() noexcept {
    std::vector<int> result;
#if defined(__linux__)
    std::vector<int> allowed;
    for (size_t cap = 1024u; cap <= 65536u; cap *= 2u) {
        cpu_set_t* mask = CPU_ALLOC(cap);
        if (!mask) break;
        const size_t sz = CPU_ALLOC_SIZE(cap);
        CPU_ZERO_S(sz, mask);
        if (sched_getaffinity(0, sz, mask) == 0) {
            for (size_t c = 0u; c < cap; ++c) {
                if (CPU_ISSET_S(c, sz, mask)) {
                    allowed.push_back(static_cast<int>(c));
                }
            }
            CPU_FREE(mask);
            break;
        }
        const int err = errno;
        CPU_FREE(mask);
        if (err != EINVAL) break;
    }
    if (allowed.empty()) {
        const unsigned hc = std::thread::hardware_concurrency();
        const int n = (hc == 128u) ? 64 : (hc > 0u ? static_cast<int>(hc) : 1);
        for (int i = 0; i < n; ++i) allowed.push_back(i);
        return allowed;
    }

    struct CoreKey {
        int cpu;
        int pkg;
        int core;
    };
    std::vector<CoreKey> keys;
    keys.reserve(allowed.size());
    for (int cpu : allowed) {
        int pkg = 0;
        int core = cpu;
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        if (FILE* f = std::fopen(path, "r")) {
            int v = 0;
            if (std::fscanf(f, "%d", &v) == 1) pkg = v;
            std::fclose(f);
        }
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        if (FILE* f = std::fopen(path, "r")) {
            int v = 0;
            if (std::fscanf(f, "%d", &v) == 1) core = v;
            std::fclose(f);
        }
        keys.push_back(CoreKey{cpu, pkg, core});
    }

    for (size_t i = 0u; i < keys.size(); ++i) {
        bool dup = false;
        for (size_t j = 0u; j < i; ++j) {
            if (keys[j].pkg == keys[i].pkg && keys[j].core == keys[i].core) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            result.push_back(keys[i].cpu);
        }
    }
#else
    const unsigned hc = std::thread::hardware_concurrency();
    const int n = hc > 0u ? static_cast<int>(hc) : 1;
    for (int i = 0; i < n; ++i) result.push_back(i);
#endif
    if (result.empty()) result.push_back(0);
    return result;
}

bool pin_thread_to_cpu(int cpu_id) noexcept {
#if defined(__linux__)
    if (cpu_id < 0) return false;
    const size_t n = static_cast<size_t>(cpu_id) + 1u;
    const size_t alloc = (n < 1024u) ? 1024u : n;
    cpu_set_t* set = CPU_ALLOC(alloc);
    if (!set) return false;
    const size_t sz = CPU_ALLOC_SIZE(alloc);
    CPU_ZERO_S(sz, set);
    CPU_SET_S(static_cast<size_t>(cpu_id), sz, set);
    const int rc = pthread_setaffinity_np(pthread_self(), sz, set);
    CPU_FREE(set);
    return rc == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

bool pin_thread_to_cpu_checked(int cpu_id, bool abort_on_fail = false) noexcept {
    const bool ok = pin_thread_to_cpu(cpu_id);
    if (!ok) {
        std::fprintf(stderr, "[WARN] Failed to pin thread to CPU %d\n", cpu_id);
        std::fflush(stderr);
        if (abort_on_fail) std::abort();
    }
    return ok;
}

std::vector<std::vector<int>> discover_l3_ccd_groups(const std::vector<int>& phys_cpus) noexcept {
    std::vector<std::vector<int>> groups;
    if (phys_cpus.empty()) return groups;
#if defined(__linux__)
    std::vector<std::string> group_keys;
    bool any_missing = false;
    for (int cpu : phys_cpus) {
        std::string key;
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", cpu);
        if (FILE* f = std::fopen(path, "r")) {
            char buf[256];
            if (std::fgets(buf, sizeof(buf), f)) {
                size_t len = std::strlen(buf);
                while (len > 0u &&
                       (buf[len - 1u] == '\n' || buf[len - 1u] == '\r' || buf[len - 1u] == ' ')) {
                    --len;
                }
                key.assign(buf, len);
            }
            std::fclose(f);
        }
        if (key.empty()) {
            any_missing = true;
            break;
        }
        size_t idx = group_keys.size();
        for (size_t i = 0u; i < group_keys.size(); ++i) {
            if (group_keys[i] == key) {
                idx = i;
                break;
            }
        }
        if (idx == group_keys.size()) {
            group_keys.push_back(key);
            groups.emplace_back();
        }
        groups[idx].push_back(cpu);
    }
    if (any_missing) {
        // Avoid mixing a synthetic "all" group alongside real sysfs groups on partial failure.
        groups.clear();
        groups.push_back(phys_cpus);
    }
#else
    groups.push_back(phys_cpus);
#endif
    return groups;
}

std::vector<int> select_cpus_compact(const std::vector<int>& phys_cpus, int threads) noexcept {
    std::vector<int> out;
    if (phys_cpus.empty() || threads <= 0) return out;
    const size_t n = std::min<size_t>(phys_cpus.size(), static_cast<size_t>(threads));
    out.assign(phys_cpus.begin(), phys_cpus.begin() + static_cast<std::ptrdiff_t>(n));
    return out;
}

std::vector<int> select_cpus_ccd_spread(const std::vector<int>& phys_cpus, int threads) noexcept {
    std::vector<int> out;
    if (phys_cpus.empty() || threads <= 0) return out;
    const size_t want = std::min<size_t>(phys_cpus.size(), static_cast<size_t>(threads));
    const auto groups = discover_l3_ccd_groups(phys_cpus);
    if (groups.size() <= 1u) {
        return select_cpus_compact(phys_cpus, threads);
    }
    out.reserve(want);
    size_t max_len = 0u;
    for (const auto& g : groups) {
        if (g.size() > max_len) max_len = g.size();
    }
    for (size_t round = 0u; round < max_len && out.size() < want; ++round) {
        for (const auto& g : groups) {
            if (round < g.size() && out.size() < want) {
                out.push_back(g[round]);
            }
        }
    }
    return out;
}

std::string format_cpu_list(const std::vector<int>& cpus) {
    if (cpus.empty()) return "";
    std::vector<int> sorted = cpus;
    std::sort(sorted.begin(), sorted.end());
    std::string out;
    size_t i = 0u;
    while (i < sorted.size()) {
        size_t j = i;
        while (j + 1u < sorted.size() && sorted[j + 1u] == sorted[j] + 1) {
            ++j;
        }
        if (!out.empty()) out.push_back(',');
        if (j > i) {
            out += std::to_string(sorted[i]) + "-" + std::to_string(sorted[j]);
        } else {
            out += std::to_string(sorted[i]);
        }
        i = j + 1u;
    }
    return out;
}

bool pin_thread_to_cpus(const std::vector<int>& cpus, size_t count) noexcept {
#if defined(__linux__)
    if (cpus.empty() || count == 0u) return false;
    const size_t use = std::min(cpus.size(), count);
    int max_cpu = 0;
    for (size_t i = 0u; i < use; ++i) {
        if (cpus[i] > max_cpu) max_cpu = cpus[i];
    }
    const size_t alloc = std::max<size_t>(1024u, static_cast<size_t>(max_cpu) + 1u);
    cpu_set_t* set = CPU_ALLOC(alloc);
    if (!set) return false;
    const size_t sz = CPU_ALLOC_SIZE(alloc);
    CPU_ZERO_S(sz, set);
    for (size_t i = 0u; i < use; ++i) {
        CPU_SET_S(static_cast<size_t>(cpus[i]), sz, set);
    }
    const int rc = pthread_setaffinity_np(pthread_self(), sz, set);
    CPU_FREE(set);
    return rc == 0;
#else
    (void)cpus;
    (void)count;
    return false;
#endif
}

// ============================================================================
// Statistics, Adaptive Timing & Bit-Exact Verification Gate
// ============================================================================

struct LatencyStats {
    double min_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double p999_us = 0.0;
    double max_us = 0.0;
    double mean_us = 0.0;
    size_t samples = 0u;
};

LatencyStats compute_stats_slice(double* v, size_t n) noexcept {
    LatencyStats st{};
    st.samples = n;
    if (n == 0u || v == nullptr) return st;
    std::sort(v, v + n);
    st.min_us = v[0];
    st.max_us = v[n - 1u];
    st.mean_us = std::accumulate(v, v + n, 0.0) / static_cast<double>(n);
    auto q = [&](double p) noexcept -> double {
        if (n == 1u) return v[0];
        const double pos = p * static_cast<double>(n - 1u);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = static_cast<size_t>(std::ceil(pos));
        const double f = pos - static_cast<double>(lo);
        return v[lo] * (1.0 - f) + v[hi] * f;
    };
    st.p50_us = q(0.50);
    st.p95_us = q(0.95);
    st.p99_us = q(0.99);
    st.p999_us = q(0.999);
    return st;
}

LatencyStats compute_stats(std::vector<double> v) noexcept {
    return compute_stats_slice(v.data(), v.size());
}

struct TimingBudget {
    int warmup = 3;
    int min_samples = 11;
    int max_samples = 501;
    double target_ms = 250.0;
    double max_ms = 3000.0;
};

template <typename PrepFn, typename TimedFn, typename VerifyFn>
LatencyStats run_timed_verified(PrepFn&& prep_fn,
                                TimedFn&& timed_fn,
                                VerifyFn&& verify_fn,
                                const TimingBudget& b) noexcept {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::min(b.max_samples, 512)));
    double accum_ms = 0.0;
    double first_ms = 0.0;

    if (b.warmup > 0) {
        prep_fn();
        const auto t0 = Clock::now();
        timed_fn();
        const auto t1 = Clock::now();
        verify_fn();
        first_ms = elapsed_us(t0, t1) * 1e-3;

        const int extra_w = (first_ms < 50.0) ? std::max(0, b.warmup - 1)
                                              : (first_ms < 500.0 ? 1 : 0);
        for (int w = 0; w < extra_w; ++w) {
            prep_fn();
            timed_fn();
            verify_fn();
        }
    }

    int min_s = b.min_samples;
    if (first_ms > 10000.0) {
        min_s = 1;
    } else if (first_ms > 1000.0) {
        min_s = std::min(min_s, 3);
    } else if (first_ms > 200.0) {
        min_s = std::min(min_s, 5);
    } else if (b.warmup > 0 && first_ms < 2.0 && b.min_samples >= 11) {
        min_s = std::max(min_s, 101);
    }

    for (int i = 0; i < b.max_samples; ++i) {
        prep_fn();
        const auto s0 = Clock::now();
        timed_fn();
        const auto s1 = Clock::now();
        verify_fn();
        const double us = elapsed_us(s0, s1);
        samples.push_back(us);
        accum_ms += us * 1e-3;
        if (i + 1 >= min_s && accum_ms >= b.target_ms) break;
        if (i + 1 >= std::min(min_s, 3) && accum_ms >= b.max_ms) break;
    }
    return compute_stats(std::move(samples));
}

template <typename Fn>
LatencyStats run_timed(Fn&& fn, const TimingBudget& b) noexcept {
    return run_timed_verified([]() noexcept {}, std::forward<Fn>(fn), []() noexcept {}, b);
}

void verify_memcmp_or_abort(const void* expected,
                            const void* actual,
                            size_t bytes,
                            const char* ctx) noexcept {
    if (std::memcmp(expected, actual, bytes) != 0) {
        const auto* e = static_cast<const uint8_t*>(expected);
        const auto* a = static_cast<const uint8_t*>(actual);
        size_t diff = 0u;
        while (diff < bytes && e[diff] == a[diff]) ++diff;
        std::fprintf(stderr,
                     "\n[FATAL CORRECTNESS FAILURE] %s: mismatch at byte %zu / %zu "
                     "(expected 0x%02x, got 0x%02x)\n",
                     ctx, diff, bytes,
                     static_cast<unsigned>(e[diff]),
                     static_cast<unsigned>(a[diff]));
        std::fflush(stderr);
        std::abort();
    }
}

void verify_repairs_or_abort(const uint8_t* expected,
                             const uint8_t* actual,
                             size_t count,
                             size_t stride,
                             const size_t* lens,
                             const char* ctx) noexcept {
    for (size_t i = 0u; i < count; ++i) {
        verify_memcmp_or_abort(expected + i * stride, actual + i * stride, lens[i], ctx);
    }
}

void verify_repairs_or_abort(const uint8_t* expected,
                             const uint8_t* actual,
                             size_t count,
                             size_t stride,
                             const std::vector<size_t>& lens,
                             const char* ctx) noexcept {
    verify_repairs_or_abort(expected, actual, count, stride, lens.data(), ctx);
}

// ============================================================================
// Lightweight Zero-Exception CSV File Helper & Directory Creation
// ============================================================================

void mkdir_p(const std::string& path) noexcept {
#if defined(__linux__)
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0u; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1u == path.size()) {
            if (!cur.empty() && cur != "/") {
                (void)mkdir(cur.c_str(), 0755);
            }
        }
    }
#else
    (void)path;
#endif
}

std::string csv_escape(const std::string& s) {
    bool q = false;
    for (char c : s) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            q = true;
            break;
        }
    }
    if (!q) return s;
    std::string out;
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

class CsvFile {
public:
    CsvFile() noexcept = default;
    ~CsvFile() noexcept { close(); }

    CsvFile(const CsvFile&) = delete;
    CsvFile& operator=(const CsvFile&) = delete;

    bool open(const std::string& path, const char* header, bool append = false) noexcept {
        close();
        if (path.empty()) return false;
        bool write_header = !append;
        bool need_leading_newline = false;
        if (append) {
            errno = 0;
            if (FILE* rf = std::fopen(path.c_str(), "rb")) {
                const bool seek_ok = (std::fseek(rf, 0L, SEEK_END) == 0);
                const long sz = seek_ok ? std::ftell(rf) : -1L;
                if (!seek_ok || sz < 0L) {
                    std::fclose(rf);
                    std::fprintf(stderr, "[FATAL] Failed to size existing CSV on --append-csv: %s\n",
                                 path.c_str());
                    std::exit(1);
                }
                if (sz > 0L) {
                    if (std::fseek(rf, 0L, SEEK_SET) != 0) { std::fclose(rf); std::exit(1); }
                    std::string first_line;
                    int ch = 0;
                    while ((ch = std::fgetc(rf)) != EOF && ch != '\n') {
                        if (ch != '\r') first_line.push_back(static_cast<char>(ch));
                    }
                    const int last_ch = (std::fseek(rf, sz - 1L, SEEK_SET) == 0) ? std::fgetc(rf) : EOF;
                    if (last_ch == EOF) { std::fclose(rf); std::exit(1); }
                    std::fclose(rf);
                    if (first_line != header) {
                        std::fprintf(stderr,
                                     "[FATAL] CSV schema mismatch on --append-csv for %s:\n"
                                     "  existing: %s\n"
                                     "  expected: %s\n",
                                     path.c_str(), first_line.c_str(), header);
                        std::exit(1);
                    }
                    need_leading_newline = (last_ch != '\n');
                    write_header = false;
                } else {
                    std::fclose(rf);
                    write_header = true;
                }
            } else if (errno != ENOENT) {
                std::fprintf(stderr,
                             "[FATAL] Cannot read existing CSV header on --append-csv for %s: %s\n",
                             path.c_str(), std::strerror(errno));
                std::exit(1);
            } else {
                write_header = true;
            }
        }
        fp_ = std::fopen(path.c_str(), append ? "a" : "w");
        if (!fp_) {
            std::fprintf(stderr, "[FATAL] Failed to open CSV file: %s\n", path.c_str());
            std::abort();
        }
        if (need_leading_newline) {
            if (std::fputc('\n', fp_) == EOF || std::fflush(fp_) != 0) {
                std::fprintf(stderr, "[FATAL] CSV write error (leading newline): %s\n", path.c_str());
                std::abort();
            }
        }
        if (write_header) {
            if (std::fprintf(fp_, "%s\n", header) < 0 || std::fflush(fp_) != 0) {
                std::fprintf(stderr, "[FATAL] CSV write error (header): %s\n", path.c_str());
                std::abort();
            }
        }
        path_ = path;
        return true;
    }

    void flush_or_abort() noexcept {
        if (!fp_) return;
        if (std::ferror(fp_) != 0 || std::fflush(fp_) != 0) {
            std::fprintf(stderr, "[FATAL] CSV write/flush failed: %s\n", path_.c_str());
            std::abort();
        }
    }

    void close() noexcept {
        if (fp_) {
            const bool err = (std::ferror(fp_) != 0) || (std::fflush(fp_) != 0);
            const int rc = std::fclose(fp_);
            fp_ = nullptr;
            if (err || rc != 0) {
                std::fprintf(stderr, "[FATAL] CSV close/flush failed: %s\n", path_.c_str());
                std::abort();
            }
        }
    }

    bool is_open() const noexcept { return fp_ != nullptr; }
    FILE* handle() const noexcept { return fp_; }

private:
    FILE* fp_ = nullptr;
    std::string path_;
};

const char* isa_slug(IsaLevel isa) noexcept {
    switch (isa) {
        case IsaLevel::Scalar:     return "scalar";
        case IsaLevel::Neon:       return "neon";
        case IsaLevel::Ssse3:      return "ssse3";
        case IsaLevel::Avx128:     return "avx128";
        case IsaLevel::Avx2:       return "avx2";
        case IsaLevel::Avx2Gfni:   return "avx2_gfni";
        case IsaLevel::Avx512:     return "avx512";
        case IsaLevel::Avx512Gfni: return "avx512_gfni";
    }
    return "unknown";
}

// ============================================================================
// Direct SIMD O(W) Cauchy Baseline (for Mode 2 Head-to-Head Comparison)
//   Computes exact R(x_r) = XOR_{seq=win_start}^{win_end-1} D[seq] / (x_r ^ y(seq))
//   using serval::get_kernels().matmul_gf16 + batch_inv_gf16 over GF(2^16).
// ============================================================================

class DirectCauchyStreamEncoder {
public:
    bool init(uint32_t W, size_t S, uint32_t key_seed = 0u) noexcept {
        w_ = W;
        s_ = S;
        key_seed_ = key_seed;
        l_ = stream_plane_bytes(S, StreamParityField::GF16);
        l_simd_ = align_up(l_, kSimdAlignment);
        stride_ = stream_plane_stride(S, StreamParityField::GF16);
        wire_bytes_ = stream_repair_wire_bytes(S, StreamParityField::GF16);
        if (!p0_.allocate_mul(W, stride_) ||
            !p1_.allocate_mul(W, stride_) ||
            !dst0_.allocate(stride_) ||
            !dst1_.allocate(stride_)) {
            return false;
        }
        denoms_.resize(W);
        coeffs_.resize(W);
        src_p0_.resize(W);
        src_p1_.resize(W);
        reset_state();
        return true;
    }

    void reset_state() noexcept {
        has_started_ = false;
        win_start_ = 0u;
        win_end_ = 0u;
        repair_seq_ = 0u;
    }

    void add_source_packet(uint64_t seq, const uint8_t* data) noexcept {
        if (!has_started_) {
            has_started_ = true;
            win_start_ = seq;
            win_end_ = seq;
        }
        const size_t slot = static_cast<size_t>(seq % w_);
        uint8_t* dst[2] = {p0_.data() + slot * stride_, p1_.data() + slot * stride_};
        stream_pack_source_to_planes(data, s_, StreamParityField::GF16, dst, stride_);
        win_end_ = seq + 1u;
        if (win_end_ - win_start_ > w_) {
            win_start_ = win_end_ - w_;
        }
    }

    void emit_repair(uint8_t* out_data, RepairHeader* out_hdr) noexcept {
        const uint64_t count64 = win_end_ - win_start_;
        const uint32_t n = static_cast<uint32_t>(count64);
        const uint32_t coord = stream_repair_coord(repair_seq_, StreamParityField::GF16, key_seed_);
        const uint16_t xr = omega16(static_cast<uint16_t>(coord));

        for (uint32_t i = 0u; i < n; ++i) {
            const uint64_t seq = win_start_ + i;
            denoms_[i] = static_cast<uint16_t>(xr ^ stream_source_elem_gf16(seq));
            const size_t slot = static_cast<size_t>(seq % w_);
            src_p0_[i] = p0_.data() + slot * stride_;
            src_p1_[i] = p1_.data() + slot * stride_;
        }
        batch_inv_gf16(denoms_.data(), coeffs_.data(), n);

        const KernelTable& kt = get_kernels();
        const size_t wb = (kt.isa == IsaLevel::Scalar) ? l_ : l_simd_;
        uint8_t* d0_arr[1] = {dst0_.data()};
        uint8_t* d1_arr[1] = {dst1_.data()};
        const PlaneRows dst_rows = make_plane_rows2(d0_arr, d1_arr);
        const ConstPlaneRows src_rows = make_const_plane_rows2(src_p0_.data(), src_p1_.data());
        kt.matmul_gf16(dst_rows, 1u, src_rows, n, coeffs_.data(), 0u, wb, false);

        const uint8_t* out_p[2] = {dst0_.data(), dst1_.data()};
        stream_pack_planes_to_repair_wire(out_p, s_, StreamParityField::GF16, out_data);

        if (out_hdr) {
            out_hdr->win_start = win_start_;
            out_hdr->win_end_exclusive = win_end_;
            out_hdr->repair_seq = repair_seq_;
            out_hdr->repair_coord = coord;
            out_hdr->flags = stream_parity_field_flags(StreamParityField::GF16);
            out_hdr->reserved = 0u;
        }
        ++repair_seq_;
    }

    void skip_repair() noexcept {
        ++repair_seq_;
    }

    size_t repair_wire_bytes() const noexcept { return wire_bytes_; }

private:
    uint32_t w_ = 0u;
    size_t s_ = 0u;
    uint32_t key_seed_ = 0u;
    size_t l_ = 0u;
    size_t l_simd_ = 0u;
    size_t stride_ = 0u;
    size_t wire_bytes_ = 0u;

    AlignedBuf p0_, p1_, dst0_, dst1_;
    std::vector<uint16_t> denoms_, coeffs_;
    std::vector<const uint8_t*> src_p0_, src_p1_;
    bool has_started_ = false;
    uint64_t win_start_ = 0u;
    uint64_t win_end_ = 0u;
    uint64_t repair_seq_ = 0u;
};

// ============================================================================
// CLI Configuration
// ============================================================================

struct BenchCli {
    bool quick = false;
    bool full = false;
    std::string isa_arg = "auto";
    std::string threads_arg = "auto";
    std::string placement_arg = "auto";   // auto | compact | ccd_spread | both
    bool m2_copy_recovered = true;        // copy_staged (true) | ptr_only (false)
    bool diode_rotating_arena = false;    // rotating multi-slot output ring for diode sender
    std::string csv_dir;
    std::string comp_csv_dir;
    bool append_csv = false;
    std::string suite = "all";  // comma-separated: all | mode1 | ttfr | horizon | mc | mode2 | streaming_file | repair_gen | diode
    uint32_t mc_trials = 0u;    // 0 -> auto (100 in quick, 10000 in full)
    int pin_cpu0 = -1;          // >= 0 overrides phys_cpus[0] pinning
    bool include_262k_64k = true;
};

uint32_t parse_strict_u32(const char* s, const char* flag, uint32_t min_v, uint32_t max_v) noexcept {
    if (!s || s[0] == '\0') {
        std::fprintf(stderr, "[FATAL] Invalid %s value: (empty)\n", flag);
        std::exit(1);
    }
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            std::fprintf(stderr, "[FATAL] Invalid %s value: %s\n", flag, s);
            std::exit(1);
        }
    }
    errno = 0;
    char* endp = nullptr;
    const unsigned long long v = std::strtoull(s, &endp, 10);
    if (errno != 0 || endp == nullptr || *endp != '\0' ||
        v < static_cast<unsigned long long>(min_v) ||
        v > static_cast<unsigned long long>(max_v)) {
        std::fprintf(stderr, "[FATAL] Out-of-range %s value: %s (expected [%u, %u])\n",
                     flag, s, min_v, max_v);
        std::exit(1);
    }
    return static_cast<uint32_t>(v);
}

void print_usage(const char* prog) noexcept {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --quick                     Fast smoke + memcmp verification sweep\n"
        "  --full                      Full 1/8/32/64-core Threadripper benchmark sweep\n"
        "  --isa <auto|all|all_simd|avx512_gfni|avx512|avx2_gfni|avx2|avx128|ssse3|neon|scalar|csv>\n"
        "                              ISA backend(s) (comma-separated list supported; default: auto)\n"
        "  --threads <auto|1|csv>      Thread counts for multi-core sweeps (e.g. 1 or 1,8,32,64; default: auto)\n"
        "  --placement <auto|compact|ccd_spread|both>\n"
        "                              Multi-stream CPU placement policy (default: auto = compact + 8T/32T ccd_spread)\n"
        "  --m2-copy-mode <copy_staged|ptr_only>\n"
        "                              Mode 2 timed recovery callback mode (default: copy_staged)\n"
        "  --diode-rotating-arena      Use rotating multi-slot output ring in diode sender benchmark\n"
        "  --csv-dir <dir>             Save native benchmark CSVs into <dir>\n"
        "  --competitor-csv-dir <dir>  Emit serval_mode1.csv, serval_mode1_mc.csv, serval_mode2.csv\n"
        "  --append-csv                Append rows to existing CSVs (skipping header when non-empty)\n"
        "  --suite <csv>               Comma-separated suites: all (=mode1,ttfr,horizon,mc,mode2),\n"
        "                              all_extended (all 8 suites), mode1,ttfr,horizon,mc,mode2,streaming_file,repair_gen,diode\n"
        "  --mc-trials <N>             Override Monte Carlo trial count (default: 100 quick / 10000 full)\n"
        "  --pin-cpu0 <cpu>            Pin single-core runs to specific logical CPU ID\n"
        "  --help, -h                  Show this help\n",
        prog);
}

BenchCli parse_cli(int argc, char** argv) noexcept {
    BenchCli c{};
    auto require_value = [&](int& idx, const std::string& flag) -> const char* {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "[FATAL] Missing value for argument: %s\n", flag.c_str());
            print_usage(argv[0]);
            std::exit(1);
        }
        return argv[++idx];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") {
            c.quick = true;
        } else if (a == "--full") {
            c.full = true;
        } else if (a == "--isa") {
            c.isa_arg = require_value(i, a);
        } else if (a == "--threads") {
            c.threads_arg = require_value(i, a);
        } else if (a == "--placement") {
            c.placement_arg = require_value(i, a);
            if (c.placement_arg != "auto" && c.placement_arg != "compact" &&
                c.placement_arg != "ccd_spread" && c.placement_arg != "both") {
                std::fprintf(stderr, "[FATAL] Invalid --placement value: %s\n", c.placement_arg.c_str());
                std::exit(1);
            }
        } else if (a == "--m2-copy-mode") {
            const std::string mode = require_value(i, a);
            if (mode == "copy_staged") {
                c.m2_copy_recovered = true;
            } else if (mode == "ptr_only") {
                c.m2_copy_recovered = false;
            } else {
                std::fprintf(stderr, "[FATAL] Invalid --m2-copy-mode value: %s\n", mode.c_str());
                std::exit(1);
            }
        } else if (a == "--diode-rotating-arena") {
            c.diode_rotating_arena = true;
        } else if (a == "--csv-dir") {
            c.csv_dir = require_value(i, a);
        } else if (a == "--competitor-csv-dir") {
            c.comp_csv_dir = require_value(i, a);
        } else if (a == "--append-csv") {
            c.append_csv = true;
        } else if (a == "--suite") {
            c.suite = require_value(i, a);
        } else if (a == "--mc-trials") {
            c.mc_trials = parse_strict_u32(require_value(i, a), "--mc-trials", 1u, 10000000u);
        } else if (a == "--pin-cpu0") {
            c.pin_cpu0 = static_cast<int>(parse_strict_u32(require_value(i, a), "--pin-cpu0", 0u, 65535u));
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[FATAL] Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            std::exit(1);
        }
    }
    if (c.quick && c.full) {
        std::fprintf(stderr, "[FATAL] --quick and --full are mutually exclusive\n");
        std::exit(1);
    }
    if (!c.quick && !c.full) {
        c.quick = true;
    }
    if (c.mc_trials == 0u) {
        c.mc_trials = c.full ? 10000u : 100u;
    }
    return c;
}

std::vector<IsaLevel> resolve_isas(const std::string& isa_arg) noexcept {
    std::vector<IsaLevel> out;
    auto push_unique = [&](IsaLevel lvl) noexcept {
        for (IsaLevel existing : out) {
            if (existing == lvl) return;
        }
        out.push_back(lvl);
    };
    auto parse_one = [&](const std::string& tok) noexcept {
        if (tok == "auto") {
            if (isa_supported(IsaLevel::Avx512Gfni)) {
                push_unique(IsaLevel::Avx512Gfni);
                if (isa_supported(IsaLevel::Avx512)) push_unique(IsaLevel::Avx512);
                if (isa_supported(IsaLevel::Avx2Gfni)) push_unique(IsaLevel::Avx2Gfni);
                if (isa_supported(IsaLevel::Avx2)) push_unique(IsaLevel::Avx2);
            } else if (isa_supported(IsaLevel::Avx2Gfni)) {
                push_unique(IsaLevel::Avx2Gfni);
                if (isa_supported(IsaLevel::Avx2)) push_unique(IsaLevel::Avx2);
            } else if (isa_supported(IsaLevel::Avx2)) {
                push_unique(IsaLevel::Avx2);
            } else if (isa_supported(IsaLevel::Neon)) {
                push_unique(IsaLevel::Neon);
            } else if (isa_supported(IsaLevel::Avx128)) {
                push_unique(IsaLevel::Avx128);
            } else if (isa_supported(IsaLevel::Ssse3)) {
                push_unique(IsaLevel::Ssse3);
            } else {
                push_unique(IsaLevel::Scalar);
            }
        } else if (tok == "all" || tok == "all_simd") {
            const IsaLevel order[] = {
                IsaLevel::Avx512Gfni, IsaLevel::Avx512,
                IsaLevel::Avx2Gfni, IsaLevel::Avx2,
                IsaLevel::Avx128, IsaLevel::Ssse3,
                IsaLevel::Neon,
            };
            for (IsaLevel lvl : order) {
                if (isa_supported(lvl)) push_unique(lvl);
            }
            if (out.empty()) push_unique(IsaLevel::Scalar);
        } else if (tok == "avx512_gfni") {
            if (!isa_supported(IsaLevel::Avx512Gfni)) {
                std::fprintf(stderr, "[FATAL] Host CPU does not support AVX-512+GFNI\n");
                std::exit(1);
            }
            push_unique(IsaLevel::Avx512Gfni);
        } else if (tok == "avx512") {
            if (!isa_supported(IsaLevel::Avx512)) {
                std::fprintf(stderr, "[FATAL] Host CPU does not support AVX-512\n");
                std::exit(1);
            }
            push_unique(IsaLevel::Avx512);
        } else if (tok == "avx2_gfni") {
            if (!isa_supported(IsaLevel::Avx2Gfni)) {
                std::fprintf(stderr, "[FATAL] Host CPU does not support AVX2+GFNI\n");
                std::exit(1);
            }
            push_unique(IsaLevel::Avx2Gfni);
        } else if (tok == "avx2") {
            if (!isa_supported(IsaLevel::Avx2)) {
                std::fprintf(stderr, "[FATAL] Host CPU does not support AVX2\n");
                std::exit(1);
            }
            push_unique(IsaLevel::Avx2);
        } else if (tok == "avx128") {
            if (!isa_supported(IsaLevel::Avx128)) {
                std::fprintf(stderr, "[FATAL] Host CPU does not support AVX128\n");
                std::exit(1);
            }
            push_unique(IsaLevel::Avx128);
        } else if (tok == "ssse3") {
            if (!isa_supported(IsaLevel::Ssse3)) {
                std::fprintf(stderr, "[FATAL] Host CPU does not support SSSE3\n");
                std::exit(1);
            }
            push_unique(IsaLevel::Ssse3);
        } else if (tok == "neon") {
            if (!isa_supported(IsaLevel::Neon)) {
                std::fprintf(stderr, "[FATAL] Host CPU does not support ARM64 NEON\n");
                std::exit(1);
            }
            push_unique(IsaLevel::Neon);
        } else if (tok == "scalar") {
            push_unique(IsaLevel::Scalar);
        } else {
            std::fprintf(stderr, "[FATAL] Invalid --isa token: %s\n", tok.c_str());
            std::exit(1);
        }
    };

    size_t pos = 0u;
    while (pos <= isa_arg.size()) {
        const size_t comma = isa_arg.find(',', pos);
        const std::string tok = (comma == std::string::npos)
                                    ? isa_arg.substr(pos)
                                    : isa_arg.substr(pos, comma - pos);
        if (tok.empty()) {
            std::fprintf(stderr, "[FATAL] Invalid --isa value (empty token): %s\n", isa_arg.c_str());
            std::exit(1);
        }
        parse_one(tok);
        if (comma == std::string::npos) break;
        pos = comma + 1u;
    }
    if (out.empty()) {
        std::fprintf(stderr, "[FATAL] Invalid --isa value: %s\n", isa_arg.c_str());
        std::exit(1);
    }
    return out;
}

std::vector<int> resolve_thread_counts(int max_phys,
                                       bool quick,
                                       const std::string& threads_arg) noexcept {
    std::vector<int> tc;
    if (threads_arg != "auto") {
        if (threads_arg.empty()) {
            std::fprintf(stderr, "[FATAL] Invalid --threads value: (empty)\n");
            std::exit(1);
        }
        size_t pos = 0u;
        while (pos <= threads_arg.size()) {
            const size_t comma = threads_arg.find(',', pos);
            const std::string tok = (comma == std::string::npos)
                                        ? threads_arg.substr(pos)
                                        : threads_arg.substr(pos, comma - pos);
            if (tok.empty()) {
                std::fprintf(stderr, "[FATAL] Invalid empty token in --threads: %s\n", threads_arg.c_str());
                std::exit(1);
            }
            const uint32_t v = parse_strict_u32(tok.c_str(), "--threads", 1u, 65535u);
            const int clamped = static_cast<int>(std::min<uint32_t>(v, static_cast<uint32_t>(max_phys)));
            if (std::find(tc.begin(), tc.end(), clamped) == tc.end()) {
                tc.push_back(clamped);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1u;
        }
        if (tc.empty()) {
            std::fprintf(stderr, "[FATAL] No valid thread counts in --threads: %s\n", threads_arg.c_str());
            std::exit(1);
        }
        return tc;
    }
    if (quick) {
        tc.push_back(1);
        const int mt = std::min(8, max_phys);
        if (mt > 1) tc.push_back(mt);
        return tc;
    }
    for (int t : {1, 8, 32, 64}) {
        if (t <= max_phys) tc.push_back(t);
    }
    if (tc.empty()) tc.push_back(1);
    return tc;
}

// ============================================================================
// Suite 1: Mode 1 Encode / Decode Scaling (1, 8, 32, 64 physical cores)
// ============================================================================

struct Mode1BenchResult {
    std::string isa;
    int threads = 1;
    std::string scale_mode;  // single_stream | multi_stream
    uint32_t K = 0u;
    uint32_t S = 0u;
    double loss_pct = 0.0;
    uint32_t horizon_start_id = 0u;
    std::string status = "ok";
    double setup_us_p50 = 0.0;
    double enc_p50_us = 0.0;
    double enc_p99_us = 0.0;
    double enc_gbps = 0.0;
    double dec_p50_us = 0.0;
    double dec_p99_us = 0.0;
    double dec_gbps = 0.0;
    uint32_t overhead_pkts = 0u;
    size_t samples = 0u;
    int verified = 0;
    std::string regime;
    std::string tier;
    std::string notes;
};

void write_comp_mode1_row(CsvFile& f, const Mode1BenchResult& r) noexcept {
    if (!f.is_open()) return;
    std::fprintf(f.handle(),
        "serval,fountain_%s,%s,%d,%s,%u,%u,%.1f,%u,%s,"
        "%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%.4f,%u,%zu,%d,%s\n",
        r.isa.c_str(), r.isa.c_str(), r.threads, r.scale_mode.c_str(),
        r.K, r.S, r.loss_pct, r.horizon_start_id, r.status.c_str(),
        r.setup_us_p50, r.enc_p50_us, r.enc_p99_us, r.enc_gbps,
        r.dec_p50_us, r.dec_p99_us, r.dec_gbps,
        r.overhead_pkts, r.samples, r.verified,
        csv_escape(r.notes).c_str());
    f.flush_or_abort();
}

void write_native_mode1_row(CsvFile& f, const Mode1BenchResult& r) noexcept {
    if (!f.is_open()) return;
    std::fprintf(f.handle(),
        "%s,%d,%s,%u,%u,%.1f,%u,%s,%s,%s,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%.4f,%zu,%d,%s\n",
        r.isa.c_str(), r.threads, r.scale_mode.c_str(), r.K, r.S, r.loss_pct, r.horizon_start_id,
        r.status.c_str(), r.tier.c_str(), r.regime.c_str(),
        r.setup_us_p50, r.enc_p50_us, r.enc_p99_us, r.enc_gbps,
        r.dec_p50_us, r.dec_p99_us, r.dec_gbps, r.samples, r.verified,
        csv_escape(r.notes).c_str());
    f.flush_or_abort();
}

// ============================================================================
// Exact-Trace Mode 1 Repair Emitter (Zero Hot-Path Allocations)
//   Uses native `FountainEncoder::emit_repair_set` (w^1 output-pruned
//   `fft_targets_gf{8,16,32}` directly on `polynomial_planes()`) to emit ONLY
//   the exact `e0` surviving `trace_rep_ids` into `trace_rep_buf` with zero
//   dropped-slot packing overhead and honest Tier 1->2->3 escalation.
// ============================================================================

class Mode1TraceEmitter {
public:
    bool init(uint32_t K,
              uint32_t S,
              const FountainConfig& /*cfg*/,
              const uint32_t* trace_rep_ids,
              size_t e0,
              uint8_t* trace_rep_buf,
              size_t max_rep_bytes,
              bool /*parallel_enabled*/) noexcept {
        count_ = 0u;
        if (e0 == 0u) {
            r_indices_buf_.release();
            out_ptrs_buf_.release();
            rep_lens_buf_.release();
            return true;
        }
        if (trace_rep_ids == nullptr ||
            e0 > (std::numeric_limits<size_t>::max() / sizeof(size_t))) {
            return false;
        }
        if (!r_indices_buf_.allocate_mul(e0, sizeof(uint32_t)) ||
            !out_ptrs_buf_.allocate_mul(e0, sizeof(uint8_t*)) ||
            !rep_lens_buf_.allocate_mul(e0, sizeof(size_t))) {
            r_indices_buf_.release();
            out_ptrs_buf_.release();
            rep_lens_buf_.release();
            return false;
        }
        uint32_t* const r_indices = reinterpret_cast<uint32_t*>(r_indices_buf_.data());
        uint8_t** const out_ptrs = reinterpret_cast<uint8_t**>(out_ptrs_buf_.data());
        size_t* const rep_lens = reinterpret_cast<size_t*>(rep_lens_buf_.data());
        for (size_t i = 0u; i < e0; ++i) {
            if (trace_rep_ids[i] < K || (i > 0u && trace_rep_ids[i] <= trace_rep_ids[i - 1u])) {
                std::fprintf(stderr, "[FATAL] Mode1TraceEmitter: unsorted or non-repair ID\n");
                std::abort();
            }
            r_indices[i] = trace_rep_ids[i] - K;
            out_ptrs[i] = trace_rep_buf + i * max_rep_bytes;
            rep_lens[i] = FountainEncoder::packet_wire_bytes(S, K, trace_rep_ids[i]);
        }
        count_ = e0;
        return true;
    }

    bool init(uint32_t K,
              uint32_t S,
              const FountainConfig& cfg,
              const std::vector<uint32_t>& trace_rep_ids,
              uint8_t* trace_rep_buf,
              size_t max_rep_bytes,
              bool parallel_enabled) noexcept {
        return init(K, S, cfg, trace_rep_ids.data(), trace_rep_ids.size(),
                    trace_rep_buf, max_rep_bytes, parallel_enabled);
    }

    void emit(FountainEncoder& enc, Workspace& enc_sc, ParallelForFn pfn) const noexcept {
        if (count_ == 0u) return;
        const uint32_t* const r_indices =
            reinterpret_cast<const uint32_t*>(r_indices_buf_.data());
        uint8_t* const* const out_ptrs =
            reinterpret_cast<uint8_t* const*>(out_ptrs_buf_.data());
        if (!is_ok(enc.emit_repair_set(r_indices,
                                       static_cast<uint32_t>(count_),
                                       out_ptrs, enc_sc, pfn))) {
            std::abort();
        }
    }

    const size_t* rep_lens() const noexcept {
        return reinterpret_cast<const size_t*>(rep_lens_buf_.data());
    }

private:
    size_t count_ = 0u;
    AlignedBuf r_indices_buf_;
    AlignedBuf out_ptrs_buf_;
    AlignedBuf rep_lens_buf_;
};

Mode1BenchResult bench_mode1_single_stream(
    IsaLevel isa,
    int threads,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    uint32_t horizon_start_id,
    const TimingBudget& budget,
    const std::vector<int>& phys_cpus) noexcept
{
    threads = std::max(1, threads);
    Mode1BenchResult res{};
    res.isa = isa_slug(isa);
    res.threads = threads;
    res.scale_mode = "single_stream";
    res.K = K;
    res.S = S;
    res.loss_pct = loss_rate * 100.0;
    res.horizon_start_id = horizon_start_id;

    // Generate exact deterministic competitor loss trace FIRST so domain-capacity limits
    // (W_24 = 16,777,216 evaluation points) are caught before multi-GB workspace allocation.
    const Mode1Trace trace = generate_mode1_trace(K, loss_rate, 0u, horizon_start_id);
    const uint32_t e0 = trace.systematic_erased;
    std::vector<uint32_t> trace_rep_ids;
    trace_rep_ids.reserve(e0);
    for (uint32_t id : trace.received_ids) {
        if (id >= K) trace_rep_ids.push_back(id);
    }
    if (!trace_rep_ids.empty() &&
        (trace_rep_ids.back() - K) >= FountainEncoder::max_repair_count(K)) {
        res.status = "unsupported_horizon";
        res.notes = "max_packet_id=" + std::to_string(trace_rep_ids.back()) +
                    " exceeds GF(2^32) domain (" + std::to_string(FountainEncoder::kMaxCoordCount) + ")";
        return res;
    }
    if (threads == 1 && S >= 65536u && K >= 50000u && loss_rate >= 0.99) {
        res.status = "skipped_slow";
        res.notes = "100x Tier-3 4.3-GiB repair blocks >120s/pass single-core";
        return res;
    }

    const uint32_t nt = static_cast<uint32_t>(std::max(1, threads));
    // Expose the first `nt` distinct physical CPUs to ThreadPool::select_cpu_list(),
    // then pin worker 0 (caller) strictly to ThreadPool's reserved assigned_cpus()[0]
    // so caller and helpers 1..nt-1 never collide even if phys_cpus is non-monotonic.
    pin_thread_to_cpus(phys_cpus, static_cast<size_t>(nt));
    std::unique_ptr<ThreadPool> pool;
    ParallelForFn pfn{};
    if (nt > 1u) {
        pool.reset(new ThreadPool(nt, AffinityPolicy::PhysicalFirst));
        pfn = pool->parallel_for_fn();
    }
    const int caller_cpu =
        (pool && !pool->assigned_cpus().empty()) ? pool->assigned_cpus()[0] : phys_cpus[0];
    pin_thread_to_cpu(caller_cpu);

    struct AffinityRestore {
        const std::vector<int>& cpus;
        ~AffinityRestore() noexcept { pin_thread_to_cpus(cpus, cpus.size()); }
    } restore_guard{phys_cpus};

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);
    size_t msg_size = 0u;
    size_t rep_buf_bytes = 0u;
    if (!checked_mul_size(K, S, msg_size) ||
        !checked_mul_size(std::max<size_t>(1u, trace_rep_ids.size()), max_rep_bytes, rep_buf_bytes)) {
        res.status = "oom";
        res.notes = "payload or repair size exceeds SIZE_MAX";
        return res;
    }

    AlignedBuf src_buf;
    AlignedBuf rec_buf;
    if (!src_buf.allocate(msg_size) || !rec_buf.allocate(msg_size)) {
        res.status = "oom";
        res.notes = "payload allocation exceeded RAM";
        return res;
    }
    fill_deterministic_bytes(src_buf.data(), msg_size, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S);

    std::vector<const uint8_t*> src_ptrs(K);
    std::vector<uint8_t*> rec_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        src_ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;
        rec_ptrs[i] = rec_buf.data() + static_cast<size_t>(i) * S;
    }

    FountainConfig cfg{};
    const size_t enc_ws_bytes = FountainEncoder::required_workspace_bytes(K, S, cfg);
    // Pass full `nt` to decoder & encoder emit scratch; for S >= 16384 at huge K*nt
    // (where FountainEncoder uses 1-buffer zero-barrier ColumnSlab512 rather than multi-coset
    // per-thread buffers), cap emit scratch at 24 GiB to avoid reserving 276 GiB needlessly.
    constexpr uint64_t kMaxEmitScratchCap = uint64_t{24u} << 30u;
    const uint32_t set_cnt = std::max<uint32_t>(1u, e0);
    const size_t enc_sc_one =
        FountainEncoder::required_emit_set_scratch_bytes(K, S, set_cnt, 1u);
    const size_t enc_sc_full =
        FountainEncoder::required_emit_set_scratch_bytes(K, S, set_cnt, nt);
    uint32_t enc_sc_threads = nt;
    if (nt > 1u && enc_sc_one > 0u && static_cast<uint64_t>(enc_sc_full) > kMaxEmitScratchCap) {
        enc_sc_threads = std::max<uint32_t>(
            1u, static_cast<uint32_t>(kMaxEmitScratchCap / static_cast<uint64_t>(enc_sc_one)));
    }
    const size_t enc_sc_bytes =
        FountainEncoder::required_emit_set_scratch_bytes(K, S, set_cnt, enc_sc_threads);
    const size_t dec_ws_bytes = FountainDecoder::required_workspace_bytes(K, S, cfg, nt);

    Workspace enc_ws;
    Workspace enc_sc;
    Workspace dec_ws;
    if (!enc_ws.reserve(enc_ws_bytes) ||
        !enc_sc.reserve(enc_sc_bytes) ||
        !dec_ws.reserve(dec_ws_bytes)) {
        res.status = "oom";
        res.notes = "workspace allocation exceeded RAM";
        return res;
    }

    AlignedBuf trace_rep_buf;
    AlignedBuf expected_rep_buf;
    if (!trace_rep_buf.allocate(rep_buf_bytes) ||
        !expected_rep_buf.allocate(rep_buf_bytes)) {
        res.status = "oom";
        res.notes = "repair buffer allocation exceeded RAM";
        return res;
    }

    Mode1TraceEmitter emitter;
    if (!emitter.init(K, S, cfg, trace_rep_ids, trace_rep_buf.data(), max_rep_bytes,
                      pfn.enabled())) {
        res.status = "oom";
        res.notes = "emitter discard buffer exceeded RAM";
        return res;
    }
    const size_t* trace_rep_lens = emitter.rep_lens();

    // 1. Measure reset / setup time
    FountainEncoder enc;
    FountainDecoder dec;
    TimingBudget setup_b = budget;
    setup_b.max_samples = std::min(budget.max_samples, 51);
    const LatencyStats setup_st = run_timed([&]() noexcept {
        enc_ws.reset();
        if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();
    }, setup_b);
    res.setup_us_p50 = setup_st.p50_us;

    // 2. Calibration encode of exact `trace_rep_ids` + bit-exact roundtrip verification
    enc_ws.reset();
    if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();
    if (e0 > 0u) std::memset(trace_rep_buf.data(), 0xCC, rep_buf_bytes);
    const auto cal_e0 = Clock::now();
    if (!is_ok(enc.encode_block(src_ptrs.data(), pfn))) std::abort();
    emitter.emit(enc, enc_sc, pfn);
    const double cal_enc_ms = elapsed_us(cal_e0, Clock::now()) * 1e-3;
    if (e0 > 0u) {
        std::memcpy(expected_rep_buf.data(), trace_rep_buf.data(), rep_buf_bytes);
    }

    std::vector<const uint8_t*> pkt_ptrs(K);
    std::vector<size_t> pkt_lens(K);
    size_t rep_cursor = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        const uint32_t id = trace.received_ids[i];
        if (id < K) {
            pkt_ptrs[i] = src_ptrs[id];
            pkt_lens[i] = S;
        } else {
            pkt_ptrs[i] = trace_rep_buf.data() + rep_cursor * max_rep_bytes;
            pkt_lens[i] = trace_rep_lens[rep_cursor];
            ++rep_cursor;
        }
    }

    char ctx[192];
    std::snprintf(ctx, sizeof(ctx), "mode1_%s t=%d K=%u S=%u loss=%.1f hor=%u",
                  res.isa.c_str(), threads, K, S, res.loss_pct, horizon_start_id);

    // Poison recovered buffer and verify bit-exact decode BEFORE timing
    std::memset(rec_buf.data(), 0xA5, msg_bytes);
    dec_ws.reset();
    const auto cal_d0 = Clock::now();
    if (!is_ok(dec.decode_block(K, S, trace.received_ids.data(), pkt_ptrs.data(),
                                pkt_lens.data(), K, rec_ptrs.data(), dec_ws, pfn, cfg))) {
        std::fprintf(stderr, "[FATAL] decode_block failed %s\n", ctx);
        std::abort();
    }
    const double cal_dec_ms = elapsed_us(cal_d0, Clock::now()) * 1e-3;
    verify_memcmp_or_abort(src_buf.data(), rec_buf.data(), msg_bytes, ctx);

    const FountainDecodeStats st = dec.last_stats();
    res.regime = fountain_regime_name(st.regime);
    res.tier = tier_name(st.active_tier);

    // For extreme multi-GB streaming cells where calibration itself already ran > 15 seconds
    // (pages faulted + tables hot), skip redundant extra warmup so 1 full poisoned+verified
    // timed pass suffices without multiplying a 4-minute cell by 3x.
    TimingBudget enc_b = budget;
    if (cal_enc_ms > 15000.0) {
        enc_b.warmup = 0;
        enc_b.min_samples = 1;
        enc_b.max_samples = 1;
    }
    TimingBudget dec_b = budget;
    if (cal_dec_ms > 15000.0) {
        dec_b.warmup = 0;
        dec_b.min_samples = 1;
        dec_b.max_samples = 1;
    }

    // 3. Timed steady-state encode of the EXACT `trace_rep_ids` into `trace_rep_buf`
    //    (0xCC poison before + bit-exact memcmp against calibration after every sample, outside timer!)
    const LatencyStats enc_st = run_timed_verified(
        [&]() noexcept {
            if (e0 > 0u) std::memset(trace_rep_buf.data(), 0xCC, rep_buf_bytes);
        },
        [&]() noexcept {
            if (!is_ok(enc.encode_block(src_ptrs.data(), pfn))) std::abort();
            emitter.emit(enc, enc_sc, pfn);
            do_not_optimize_ptr(trace_rep_buf.data());
        },
        [&]() noexcept {
            if (e0 > 0u) {
                verify_repairs_or_abort(expected_rep_buf.data(), trace_rep_buf.data(),
                                        e0, max_rep_bytes, trace_rep_lens, ctx);
            }
        },
        enc_b);
    expected_rep_buf.release();

    // 4. Timed steady-state decode directly on timed encoder's `trace_rep_buf`
    //    (0xA5 poison before + bit-exact memcmp after EVERY timed sample, outside timer!)
    const LatencyStats dec_st = run_timed_verified(
        [&]() noexcept {
            std::memset(rec_buf.data(), 0xA5, msg_bytes);
        },
        [&]() noexcept {
            dec_ws.reset();
            if (!is_ok(dec.decode_block(K, S, trace.received_ids.data(), pkt_ptrs.data(),
                                        pkt_lens.data(), K, rec_ptrs.data(), dec_ws, pfn, cfg))) {
                std::abort();
            }
            do_not_optimize_ptr(rec_buf.data());
        },
        [&]() noexcept {
            verify_memcmp_or_abort(src_buf.data(), rec_buf.data(), msg_bytes, ctx);
        },
        dec_b);

    res.status = "ok";
    res.enc_p50_us = enc_st.p50_us;
    res.enc_p99_us = enc_st.p99_us;
    res.enc_gbps = payload_gbps(msg_bytes, enc_st.p50_us);
    res.dec_p50_us = dec_st.p50_us;
    res.dec_p99_us = dec_st.p99_us;
    res.dec_gbps = payload_gbps(msg_bytes, dec_st.p50_us);
    res.overhead_pkts = 0u;
    res.samples = dec_st.samples;
    res.verified = 1;
    {
        char b9buf[160];
        std::snprintf(b9buf, sizeof(b9buf),
                      ";enc_samples=%zu;dec_samples=%zu;enc_max_us=%.3f;dec_max_us=%.3f%s",
                      enc_st.samples, dec_st.samples,
                      enc_st.max_us, dec_st.max_us,
                      (enc_st.samples < 10u || dec_st.samples < 10u) ? ";low_sample_p99" : "");
        res.notes = res.tier + ";" + res.regime + ";e0=" + std::to_string(e0) + b9buf;
    }
    return res;
}

Mode1BenchResult bench_mode1_multi_stream(
    IsaLevel isa,
    int threads,
    uint32_t K,
    uint32_t S,
    double loss_rate,
    const TimingBudget& budget,
    const std::vector<int>& phys_cpus)
{
    threads = std::max(1, threads);
    Mode1BenchResult res{};
    res.isa = isa_slug(isa);
    res.threads = threads;
    res.scale_mode = "multi_stream";
    res.K = K;
    res.S = S;
    res.loss_pct = loss_rate * 100.0;
    res.horizon_start_id = 0u;

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);
    size_t msg_size = 0u;
    size_t k_ptr_bytes = 0u;
    size_t k_len_bytes = 0u;
    if (!checked_mul_size(K, S, msg_size) ||
        !checked_mul_size(K, sizeof(const uint8_t*), k_ptr_bytes) ||
        !checked_mul_size(K, sizeof(size_t), k_len_bytes)) {
        res.status = "oom";
        res.notes = "payload size exceeds SIZE_MAX";
        return res;
    }
    const Mode1Trace trace = generate_mode1_trace(K, loss_rate, 0u, 0u);
    const uint32_t e0 = trace.systematic_erased;
    AlignedBuf trace_rep_ids_buf;
    if (e0 > 0u && !trace_rep_ids_buf.allocate_mul(e0, sizeof(uint32_t))) {
        res.status = "oom";
        res.notes = "trace_oom";
        return res;
    }
    uint32_t* const trace_rep_ids = reinterpret_cast<uint32_t*>(trace_rep_ids_buf.data());
    size_t rep_count = 0u;
    for (uint32_t id : trace.received_ids) {
        if (id >= K) {
            if (rep_count < static_cast<size_t>(e0)) {
                trace_rep_ids[rep_count++] = id;
            }
        }
    }
    if (rep_count > 0u &&
        (trace_rep_ids[rep_count - 1u] - K) >= FountainEncoder::max_repair_count(K)) {
        res.status = "unsupported_horizon";
        res.notes = "max_packet_id=" + std::to_string(trace_rep_ids[rep_count - 1u]) +
                    " exceeds GF(2^32) domain (" + std::to_string(FountainEncoder::kMaxCoordCount) + ")";
        return res;
    }
    if (threads == 1 && S >= 65536u && K >= 50000u && loss_rate >= 0.99) {
        res.status = "skipped_slow";
        res.notes = "100x Tier-3 4.3-GiB repair blocks >120s/pass single-core";
        return res;
    }
    size_t rep_buf_bytes = 0u;
    if (!checked_mul_size(std::max<size_t>(1u, rep_count), max_rep_bytes, rep_buf_bytes)) {
        res.status = "oom";
        res.notes = "repair buffer size exceeds SIZE_MAX";
        return res;
    }

    constexpr int kMaxItersCap = 32;
    const int max_iters = std::min(kMaxItersCap, (budget.max_samples <= 10) ? 5 : 21);
    std::atomic<int> start_gate{0};  // 0 = wait, 1 = go, -1 = cancel partial launch
    std::atomic<int> dyn_iters{max_iters};
    std::atomic<int> dyn_setup_iters{std::min(max_iters, 11)};
    std::atomic<int> pinned_count{0};
    SpinBarrier barrier(threads);
    double setup_wall_us[kMaxItersCap]{};
    double enc_wall_us[kMaxItersCap]{};
    double dec_wall_us[kMaxItersCap]{};
    std::atomic<bool> oom_flag{false};
    const char* detected_tier = "";
    const char* detected_regime = "";

    auto worker = [&](int tid) noexcept {
        for (;;) {
            const int gate = start_gate.load(std::memory_order_acquire);
            if (gate < 0) return;
            if (gate > 0) break;
            std::this_thread::yield();
        }

        if (pin_thread_to_cpu(phys_cpus[static_cast<size_t>(tid) % phys_cpus.size()])) {
            pinned_count.fetch_add(1, std::memory_order_relaxed);
        }

        AlignedBuf src_buf, rec_buf, trace_rep_buf, expected_rep_buf;
        AlignedBuf src_ptrs_buf, rec_ptrs_buf, pkt_ptrs_buf, pkt_lens_buf;
        const bool bufs_ok =
            src_buf.allocate(msg_size) &&
            rec_buf.allocate(msg_size) &&
            trace_rep_buf.allocate(rep_buf_bytes) &&
            expected_rep_buf.allocate(rep_buf_bytes) &&
            src_ptrs_buf.allocate(k_ptr_bytes) &&
            rec_ptrs_buf.allocate(k_ptr_bytes) &&
            pkt_ptrs_buf.allocate(k_ptr_bytes) &&
            pkt_lens_buf.allocate(k_len_bytes);

        FountainConfig cfg{};
        Workspace enc_ws, enc_sc, dec_ws;
        const size_t enc_ws_req = FountainEncoder::required_workspace_bytes(K, S, cfg);
        const size_t enc_sc_req = FountainEncoder::required_emit_set_scratch_bytes(
            K, S, std::max<uint32_t>(1u, e0), 1u);
        const size_t dec_ws_req = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
        const bool ws_ok =
            (enc_ws_req > 0u) && enc_ws.reserve(enc_ws_req) &&
            (enc_sc_req > 0u) && enc_sc.reserve(enc_sc_req) &&
            (dec_ws_req > 0u) && dec_ws.reserve(dec_ws_req);

        Mode1TraceEmitter emitter;
        const bool emitter_ok =
            bufs_ok && ws_ok &&
            emitter.init(K, S, cfg, trace_rep_ids, rep_count,
                         trace_rep_buf.data(), max_rep_bytes, false);
        if (!emitter_ok) {
            oom_flag.store(true, std::memory_order_relaxed);
            barrier.arrive_and_wait();
            return;
        }

        fill_deterministic_bytes(src_buf.data(), msg_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ (static_cast<uint64_t>(S) << 4) ^
                                 static_cast<uint64_t>(tid));

        const uint8_t** const src_ptrs = reinterpret_cast<const uint8_t**>(src_ptrs_buf.data());
        uint8_t** const rec_ptrs = reinterpret_cast<uint8_t**>(rec_ptrs_buf.data());
        for (uint32_t i = 0u; i < K; ++i) {
            src_ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;
            rec_ptrs[i] = rec_buf.data() + static_cast<size_t>(i) * S;
        }

        FountainEncoder enc;
        FountainDecoder dec;
        if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();

        // Pre-flight reference encode + 2 encode warmups with 0xCC poison & memcmp verification
        if (e0 > 0u) std::memset(trace_rep_buf.data(), 0xCC, rep_buf_bytes);
        if (!is_ok(enc.encode_block(src_ptrs))) std::abort();
        emitter.emit(enc, enc_sc, ParallelForFn{});
        if (e0 > 0u) {
            std::memcpy(expected_rep_buf.data(), trace_rep_buf.data(), rep_buf_bytes);
        }

        const size_t* const trace_lens = emitter.rep_lens();
        for (int ew = 0; ew < 2; ++ew) {
            if (e0 > 0u) std::memset(trace_rep_buf.data(), 0xCC, rep_buf_bytes);
            if (!is_ok(enc.encode_block(src_ptrs))) std::abort();
            emitter.emit(enc, enc_sc, ParallelForFn{});
            if (e0 > 0u) {
                verify_repairs_or_abort(expected_rep_buf.data(), trace_rep_buf.data(),
                                        e0, max_rep_bytes, trace_lens, "mode1_multistream_enc_warmup");
            }
        }

        const uint8_t** const pkt_ptrs = reinterpret_cast<const uint8_t**>(pkt_ptrs_buf.data());
        size_t* const pkt_lens = reinterpret_cast<size_t*>(pkt_lens_buf.data());
        size_t rc = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            const uint32_t id = trace.received_ids[i];
            if (id < K) {
                pkt_ptrs[i] = src_ptrs[id];
                pkt_lens[i] = S;
            } else {
                pkt_ptrs[i] = trace_rep_buf.data() + rc * max_rep_bytes;
                pkt_lens[i] = trace_lens[rc];
                ++rc;
            }
        }

        // Pre-flight 2 decode warmups with 0xA5 poison & memcmp verification
        double warm_dec_us = 0.0;
        for (int dw = 0; dw < 2; ++dw) {
            std::memset(rec_buf.data(), 0xA5, msg_bytes);
            dec_ws.reset();
            const auto dw0 = Clock::now();
            if (!is_ok(dec.decode_block(K, S, trace.received_ids.data(), pkt_ptrs,
                                        pkt_lens, K, rec_ptrs, dec_ws, {}, cfg))) {
                std::abort();
            }
            const double dw_us = elapsed_us(dw0, Clock::now());
            if (dw == 1) warm_dec_us = dw_us;
            verify_memcmp_or_abort(src_buf.data(), rec_buf.data(), msg_bytes,
                                   "mode1_multistream_dec_warmup");
        }
        const double warm_dec_ms = warm_dec_us * 1e-3;
        if (tid == 0) {
            detected_tier = tier_name(dec.last_stats().active_tier);
            detected_regime = fountain_regime_name(dec.last_stats().regime);
            int chosen = max_iters;
            if (max_iters <= 5) {
                chosen = (warm_dec_ms >= 500.0) ? 3 : max_iters;
            } else if (warm_dec_ms >= 2000.0) {
                chosen = 3;
            } else if (warm_dec_ms >= 400.0) {
                chosen = 5;
            } else if (warm_dec_ms >= 100.0) {
                chosen = 11;
            }
            dyn_iters.store(chosen, std::memory_order_release);
            dyn_setup_iters.store(std::min(chosen, 11), std::memory_order_release);
        }

        barrier.arrive_and_wait();
        if (oom_flag.load(std::memory_order_relaxed)) return;
        const int actual_iters = dyn_iters.load(std::memory_order_acquire);
        const int setup_iters = dyn_setup_iters.load(std::memory_order_acquire);

        // 1. Synchronized encoder setup wall-time epochs (common barrier timestamps)
        for (int it = 0; it < setup_iters; ++it) {
            const Clock::time_point s0 = barrier.arrive_and_wait();
            enc_ws.reset();
            if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();
            const Clock::time_point s1 = barrier.arrive_and_wait();
            if (tid == 0) {
                setup_wall_us[static_cast<size_t>(it)] = elapsed_us(s0, s1);
            }
        }

        // 2. Synchronized encode wall-time epochs: 1 invocation/sample, 0xCC poison before
        //    start barrier, common barrier wall timestamps [t0, t1], full per-repair memcmp after!
        for (int it = 0; it < actual_iters; ++it) {
            if (e0 > 0u) std::memset(trace_rep_buf.data(), 0xCC, rep_buf_bytes);
            const Clock::time_point t0 = barrier.arrive_and_wait();
            if (!is_ok(enc.encode_block(src_ptrs))) std::abort();
            emitter.emit(enc, enc_sc, ParallelForFn{});
            do_not_optimize_ptr(trace_rep_buf.data());
            const Clock::time_point t1 = barrier.arrive_and_wait();
            if (tid == 0) {
                enc_wall_us[static_cast<size_t>(it)] = elapsed_us(t0, t1);
            }
            if (e0 > 0u) {
                verify_repairs_or_abort(expected_rep_buf.data(), trace_rep_buf.data(),
                                        e0, max_rep_bytes, trace_lens, "mode1_multistream_enc");
            }
        }
        expected_rep_buf.release();

        // 3. Synchronized decode wall-time epochs: 1 invocation/sample, 0xA5 poison before
        //    start barrier, common barrier wall timestamps [t0, t1], full K*S memcmp after!
        for (int it = 0; it < actual_iters; ++it) {
            std::memset(rec_buf.data(), 0xA5, msg_bytes);
            const Clock::time_point t0 = barrier.arrive_and_wait();
            dec_ws.reset();
            if (!is_ok(dec.decode_block(K, S, trace.received_ids.data(), pkt_ptrs,
                                        pkt_lens, K, rec_ptrs, dec_ws, {}, cfg))) {
                std::abort();
            }
            do_not_optimize_ptr(rec_buf.data());
            const Clock::time_point t1 = barrier.arrive_and_wait();
            if (tid == 0) {
                dec_wall_us[static_cast<size_t>(it)] = elapsed_us(t0, t1);
            }
            verify_memcmp_or_abort(src_buf.data(), rec_buf.data(), msg_bytes, "mode1_multistream_dec");
        }
    };

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    struct PthreadArg {
        decltype(worker)* fn;
        int tid;
        static void* run(void* raw) {
            PthreadArg* const a = static_cast<PthreadArg*>(raw);
            (*a->fn)(a->tid);
            return nullptr;
        }
    };
    AlignedBuf th_buf;
    AlignedBuf arg_buf;
    if (!th_buf.allocate_mul(static_cast<uint64_t>(threads), sizeof(pthread_t)) ||
        !arg_buf.allocate_mul(static_cast<uint64_t>(threads), sizeof(PthreadArg))) {
        res.status = "oom";
        res.notes = "thread_oom";
        return res;
    }
    pthread_t* const pthreads = reinterpret_cast<pthread_t*>(th_buf.data());
    PthreadArg* const args = reinterpret_cast<PthreadArg*>(arg_buf.data());
    int spawned = 0;
    for (int t = 0; t < threads; ++t) {
        args[t] = PthreadArg{&worker, t};
        if (pthread_create(&pthreads[t], nullptr, &PthreadArg::run, &args[t]) != 0) {
            break;
        }
        ++spawned;
    }
    if (spawned < threads) {
        start_gate.store(-1, std::memory_order_release);
        for (int j = 0; j < spawned; ++j) {
            (void)pthread_join(pthreads[j], nullptr);
        }
        res.status = "oom";
        res.notes = "thread_fail";
        return res;
    }
    start_gate.store(1, std::memory_order_release);
    for (int t = 0; t < threads; ++t) {
        (void)pthread_join(pthreads[t], nullptr);
    }
#elif defined(_WIN32)
    struct WinThreadArg {
        decltype(worker)* fn;
        int tid;
        static unsigned __stdcall run(void* raw) {
            WinThreadArg* const a = static_cast<WinThreadArg*>(raw);
            (*a->fn)(a->tid);
            return 0u;
        }
    };
    AlignedBuf th_buf;
    AlignedBuf arg_buf;
    if (!th_buf.allocate_mul(static_cast<uint64_t>(threads), sizeof(HANDLE)) ||
        !arg_buf.allocate_mul(static_cast<uint64_t>(threads), sizeof(WinThreadArg))) {
        res.status = "oom";
        res.notes = "thread_oom";
        return res;
    }
    HANDLE* const handles = reinterpret_cast<HANDLE*>(th_buf.data());
    WinThreadArg* const args = reinterpret_cast<WinThreadArg*>(arg_buf.data());
    int spawned = 0;
    for (int t = 0; t < threads; ++t) {
        args[t] = WinThreadArg{&worker, t};
        const uintptr_t h = _beginthreadex(nullptr, 0u, &WinThreadArg::run, &args[t], 0u, nullptr);
        if (h == 0u) {
            break;
        }
        handles[t] = reinterpret_cast<HANDLE>(h);
        ++spawned;
    }
    if (spawned < threads) {
        start_gate.store(-1, std::memory_order_release);
        for (int j = 0; j < spawned; ++j) {
            (void)WaitForSingleObject(handles[j], INFINITE);
            (void)CloseHandle(handles[j]);
        }
        res.status = "oom";
        res.notes = "thread_fail";
        return res;
    }
    start_gate.store(1, std::memory_order_release);
    for (int t = 0; t < threads; ++t) {
        (void)WaitForSingleObject(handles[t], INFINITE);
        (void)CloseHandle(handles[t]);
    }
#else
    if (threads == 1) {
        start_gate.store(1, std::memory_order_release);
        worker(0);
    } else {
# if defined(__cpp_exceptions)
        std::vector<std::thread> workers;
        bool launch_ok = true;
        try {
            workers.reserve(static_cast<size_t>(threads));
            for (int t = 0; t < threads; ++t) {
                workers.emplace_back(worker, t);
            }
        } catch (...) {
            launch_ok = false;
        }
        if (!launch_ok) {
            start_gate.store(-1, std::memory_order_release);
            for (auto& th : workers) {
                if (th.joinable()) th.join();
            }
            res.status = "oom";
            res.notes = "thread_fail";
            return res;
        }
        start_gate.store(1, std::memory_order_release);
        for (auto& th : workers) th.join();
# else
        res.status = "oom";
        res.notes = "no_thread_api";
        return res;
# endif
    }
#endif

    if (oom_flag.load()) {
        res.status = "oom";
        res.notes = "workspace_oom";
        return res;
    }

    const size_t used_iters = static_cast<size_t>(dyn_iters.load(std::memory_order_relaxed));
    const size_t used_setup = static_cast<size_t>(dyn_setup_iters.load(std::memory_order_relaxed));
    const LatencyStats setup_st = compute_stats_slice(setup_wall_us, used_setup);
    const LatencyStats enc_st = compute_stats_slice(enc_wall_us, used_iters);
    const LatencyStats dec_st = compute_stats_slice(dec_wall_us, used_iters);
    const uint64_t agg_bytes = msg_bytes * static_cast<uint64_t>(threads);
    const int pinned = pinned_count.load(std::memory_order_relaxed);

    res.status = "ok";
    res.tier = detected_tier;
    res.regime = detected_regime;
    res.setup_us_p50 = setup_st.p50_us;
    res.enc_p50_us = enc_st.p50_us;
    res.enc_p99_us = enc_st.p99_us;
    res.enc_gbps = payload_gbps(agg_bytes, enc_st.p50_us);
    res.dec_p50_us = dec_st.p50_us;
    res.dec_p99_us = dec_st.p99_us;
    res.dec_gbps = payload_gbps(agg_bytes, dec_st.p50_us);
    res.overhead_pkts = 0u;
    res.samples = dec_st.samples;
    res.verified = 1;
    std::string pin_label;
    if (pinned == threads) {
        pin_label = "aggregate " + std::to_string(threads) + " pinned streams;";
    } else if (pinned == 0) {
        pin_label = "aggregate " + std::to_string(threads) + " unpinned streams;";
    } else {
        pin_label = "aggregate " + std::to_string(pinned) + "/" +
                    std::to_string(threads) + " streams pinned;";
    }
    {
        char b9buf[160];
        std::snprintf(b9buf, sizeof(b9buf),
                      ";enc_samples=%zu;dec_samples=%zu;enc_max_us=%.3f;dec_max_us=%.3f%s",
                      enc_st.samples, dec_st.samples,
                      enc_st.max_us, dec_st.max_us,
                      (enc_st.samples < 10u || dec_st.samples < 10u) ? ";low_sample_p99" : "");
        res.notes = pin_label + res.tier + ";" + res.regime + b9buf;
    }
    return res;
}

// ============================================================================
// Suite 2: Mode 1 Time-to-First-Repair-Packet (Streaming Online vs Bulk)
// ============================================================================

struct TtfrResult {
    std::string isa;
    uint32_t K = 0u;
    uint32_t S = 0u;
    double stream_post_last_p50_us = 0.0;
    double stream_post_last_p99_us = 0.0;
    double stream_total_p50_us = 0.0;
    double bulk_ttfr_p50_us = 0.0;
    double bulk_ttfr_p99_us = 0.0;
    double speedup = 0.0;
    int verified = 0;
};

TtfrResult bench_ttfr_case(IsaLevel isa,
                           uint32_t K,
                           uint32_t S,
                           const TimingBudget& budget,
                           int cpu0) noexcept {
    pin_thread_to_cpu(cpu0);
    TtfrResult r{};
    r.isa = isa_slug(isa);
    r.K = K;
    r.S = S;

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t rep_bytes = FountainEncoder::repair_wire_bytes_for_index(S, K, 0u);
    AlignedBuf src_buf(msg_bytes);
    fill_deterministic_bytes(src_buf.data(), msg_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 16) ^ S ^ 0x77FAULL);
    std::vector<const uint8_t*> ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;
    }

    FountainConfig cfg{};
    cfg.single_emit_cache_rows = 0u;  // Pure single-point emit_repair(0) latency!
    Workspace ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
    Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
    AlignedBuf rep_ref(rep_bytes);
    AlignedBuf rep_bulk(rep_bytes);
    AlignedBuf rep_stream(rep_bytes);
    FountainEncoder enc;

    // Bit-exact equivalence check between streaming and bulk repair 0
    ws.reset();
    if (!is_ok(enc.reset(K, S, ws, cfg))) std::abort();
    if (!is_ok(enc.encode_block(ptrs.data()))) std::abort();
    if (!is_ok(enc.emit_repair(0u, rep_ref.data(), sc))) std::abort();

    ws.reset();
    if (!is_ok(enc.reset(K, S, ws, cfg))) std::abort();
    for (uint32_t i = 0u; i < K; ++i) {
        if (!is_ok(enc.add_source_packet(i, ptrs[i]))) std::abort();
    }
    if (!is_ok(enc.finalize_source())) std::abort();
    if (!is_ok(enc.emit_repair(0u, rep_stream.data(), sc))) std::abort();
    verify_memcmp_or_abort(rep_ref.data(), rep_stream.data(), rep_bytes, "ttfr_stream_vs_bulk");

    // 1. Bulk TTFR: encode_block + emit_repair(0) (poison + memcmp outside timer on every sample)
    const LatencyStats bulk_st = run_timed_verified(
        [&]() noexcept {
            std::memset(rep_bulk.data(), 0xCC, rep_bytes);
        },
        [&]() noexcept {
            if (!is_ok(enc.encode_block(ptrs.data()))) std::abort();
            if (!is_ok(enc.emit_repair(0u, rep_bulk.data(), sc))) std::abort();
            do_not_optimize_ptr(rep_bulk.data());
        },
        [&]() noexcept {
            verify_memcmp_or_abort(rep_ref.data(), rep_bulk.data(), rep_bytes, "ttfr_bulk_check");
        },
        budget);

    // 2. Streaming post-last-packet TTFR: packets 0..K-2 already arrived online;
    //    time add_source_packet(K-1) + finalize_source() + emit_repair(0)!
    std::vector<double> post_samples;
    std::vector<double> total_samples;
    const int n_iter = std::min(budget.max_samples, (K >= 4096u && S >= 65536u) ? 7 : 31);
    post_samples.reserve(static_cast<size_t>(n_iter));
    total_samples.reserve(static_cast<size_t>(n_iter));
    for (int it = -1; it < n_iter; ++it) {
        std::memset(rep_stream.data(), 0xCC, rep_bytes);
        ws.reset();
        if (!is_ok(enc.reset(K, S, ws, cfg))) std::abort();
        const auto t_all0 = Clock::now();
        for (uint32_t i = 0u; i + 1u < K; ++i) {
            if (!is_ok(enc.add_source_packet(i, ptrs[i]))) std::abort();
        }
        const auto t_last0 = Clock::now();
        if (!is_ok(enc.add_source_packet(K - 1u, ptrs[K - 1u]))) std::abort();
        if (!is_ok(enc.finalize_source())) std::abort();
        if (!is_ok(enc.emit_repair(0u, rep_stream.data(), sc))) std::abort();
        const auto t_last1 = Clock::now();
        do_not_optimize_ptr(rep_stream.data());
        verify_memcmp_or_abort(rep_ref.data(), rep_stream.data(), rep_bytes, "ttfr_stream_check");
        if (it >= 0) {
            post_samples.push_back(elapsed_us(t_last0, t_last1));
            total_samples.push_back(elapsed_us(t_all0, t_last1));
        }
    }

    const LatencyStats post_st = compute_stats(std::move(post_samples));
    const LatencyStats tot_st = compute_stats(std::move(total_samples));
    r.stream_post_last_p50_us = post_st.p50_us;
    r.stream_post_last_p99_us = post_st.p99_us;
    r.stream_total_p50_us = tot_st.p50_us;
    r.bulk_ttfr_p50_us = bulk_st.p50_us;
    r.bulk_ttfr_p99_us = bulk_st.p99_us;
    r.speedup = (post_st.p50_us > 0.0) ? (bulk_st.p50_us / post_st.p50_us) : 0.0;
    r.verified = 1;
    return r;
}

// ============================================================================
// Suite 3: Mode 1 Horizon-Independence Sweep (1%..99.9% loss & ID up to 5M)
// ============================================================================

struct HorizonResult {
    std::string isa;
    std::string kind;  // loss_sweep | horizon_dense | horizon_scattered
    uint32_t K = 0u;
    uint32_t S = 0u;
    double loss_pct = 0.0;
    uint32_t e0 = 0u;
    uint32_t max_packet_id = 0u;
    std::string tier;
    std::string regime;
    double dec_p50_us = 0.0;
    double dec_p99_us = 0.0;
    double dec_gbps = 0.0;
    int verified = 0;
};

HorizonResult bench_horizon_custom(IsaLevel isa,
                                   const std::string& kind,
                                   uint32_t K,
                                   uint32_t S,
                                   double loss_pct,
                                   const std::vector<uint32_t>& recv_ids,
                                   const TimingBudget& budget,
                                   int cpu0) noexcept {
    pin_thread_to_cpu(cpu0);
    HorizonResult r{};
    r.isa = isa_slug(isa);
    r.kind = kind;
    r.K = K;
    r.S = S;
    r.loss_pct = loss_pct;

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);
    AlignedBuf src_buf(msg_bytes);
    AlignedBuf rec_buf(msg_bytes);
    fill_deterministic_bytes(src_buf.data(), msg_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S ^ 0x484F52ULL);

    std::vector<const uint8_t*> src_ptrs(K);
    std::vector<uint8_t*> rec_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        src_ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;
        rec_ptrs[i] = rec_buf.data() + static_cast<size_t>(i) * S;
    }

    FountainConfig cfg{};
    Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
    Workspace enc_sc(std::max(
        FountainEncoder::required_emit_scratch_bytes(K, S, 1u),
        FountainEncoder::required_emit_set_scratch_bytes(K, S, r.e0, 1u)));
    Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, 1u));
    FountainEncoder enc;
    FountainDecoder dec;
    if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();
    if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();

    uint32_t rep_cnt = 0u;
    uint32_t max_id = 0u;
    for (uint32_t id : recv_ids) {
        if (id >= K) ++rep_cnt;
        if (id > max_id) max_id = id;
    }
    r.e0 = rep_cnt;
    r.max_packet_id = max_id;

    AlignedBuf rep_buf(static_cast<uint64_t>(std::max<size_t>(1u, rep_cnt)) *
                       static_cast<uint64_t>(max_rep_bytes));
    std::vector<const uint8_t*> pkt_ptrs(K);
    std::vector<size_t> pkt_lens(K);
    size_t rc = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        const uint32_t id = recv_ids[i];
        if (id < K) {
            pkt_ptrs[i] = src_ptrs[id];
            pkt_lens[i] = S;
        } else {
            uint8_t* dst = rep_buf.data() + rc * max_rep_bytes;
            size_t written = 0u;
            if (!is_ok(enc.emit_repair(id - K, dst, enc_sc, &written))) std::abort();
            pkt_ptrs[i] = dst;
            pkt_lens[i] = written;
            ++rc;
        }
    }

    // 0xA5 poison before + bit-exact memcmp after EVERY timed decode sample (outside timer)
    const LatencyStats dec_st = run_timed_verified(
        [&]() noexcept {
            std::memset(rec_buf.data(), 0xA5, msg_bytes);
        },
        [&]() noexcept {
            dec_ws.reset();
            if (!is_ok(dec.decode_block(K, S, recv_ids.data(), pkt_ptrs.data(), pkt_lens.data(),
                                        K, rec_ptrs.data(), dec_ws, {}, cfg))) {
                std::abort();
            }
            do_not_optimize_ptr(rec_buf.data());
        },
        [&]() noexcept {
            verify_memcmp_or_abort(src_buf.data(), rec_buf.data(), msg_bytes, "horizon_decode_check");
        },
        budget);

    r.tier = tier_name(dec.last_stats().active_tier);
    r.regime = fountain_regime_name(dec.last_stats().regime);
    r.dec_p50_us = dec_st.p50_us;
    r.dec_p99_us = dec_st.p99_us;
    r.dec_gbps = payload_gbps(msg_bytes, dec_st.p50_us);
    r.verified = 1;
    return r;
}

// ============================================================================
// Suite 4: 10,000-Trial Exact-MDS Monte Carlo Audit (Parallel Physical Cores)
// ============================================================================

struct McResult {
    std::string isa;
    uint32_t K = 0u;
    uint32_t S = 0u;
    double loss_pct = 50.0;
    uint32_t trials = 0u;
    uint32_t fail_at_K = 0u;
    uint32_t verified_trials = 0u;
    double wall_ms = 0.0;
    int threads_used = 1;
};

McResult run_exact_mds_montecarlo(IsaLevel isa,
                                  uint32_t K,
                                  uint32_t S,
                                  double loss_rate,
                                  uint32_t trials,
                                  const std::vector<int>& phys_cpus) noexcept {
    McResult r{};
    r.isa = isa_slug(isa);
    r.K = K;
    r.S = S;
    r.loss_pct = loss_rate * 100.0;
    r.trials = trials;

    const int nt = static_cast<int>(std::min<size_t>(
        phys_cpus.size(), std::max<size_t>(1u, std::min<size_t>(trials, 64u))));
    r.threads_used = nt;

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);
    std::atomic<uint64_t> next_trial{0u};
    std::atomic<uint32_t> fail_cnt{0u};
    std::atomic<uint32_t> ver_cnt{0u};

    const auto t0 = Clock::now();
    auto worker = [&](int tid) noexcept {
        pin_thread_to_cpu_checked(phys_cpus[static_cast<size_t>(tid)]);

        AlignedBuf src_buf(msg_bytes);
        AlignedBuf rec_buf(msg_bytes);
        AlignedBuf rep_buf(static_cast<uint64_t>(K) * static_cast<uint64_t>(max_rep_bytes));
        fill_deterministic_bytes(src_buf.data(), msg_bytes, kSeedPayloadBase,
                                 (static_cast<uint64_t>(K) << 20) ^ (static_cast<uint64_t>(S) << 8) ^
                                 (static_cast<uint64_t>(tid) + 1000ULL));

        std::vector<const uint8_t*> src_ptrs(K);
        std::vector<uint8_t*> rec_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            src_ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;
            rec_ptrs[i] = rec_buf.data() + static_cast<size_t>(i) * S;
        }

        FountainConfig cfg{};
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
        Workspace enc_sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, 1u));
        FountainEncoder enc;
        FountainDecoder dec;
        if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();
        if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();

        std::vector<const uint8_t*> pkt_ptrs(K);
        std::vector<size_t> pkt_lens(K);
        uint32_t local_fail = 0u;
        uint32_t local_ver = 0u;

        for (;;) {
            const uint64_t trial64 = next_trial.fetch_add(1u, std::memory_order_relaxed);
            if (trial64 >= static_cast<uint64_t>(trials)) break;
            const uint32_t trial = static_cast<uint32_t>(trial64);

            // Exact K distinct packets from competitor generate_mode1_mc_trial!
            const std::vector<uint32_t> ids = generate_mode1_mc_trial(K, loss_rate, 0u, trial);
            size_t rc = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                const uint32_t id = ids[i];
                if (id < K) {
                    pkt_ptrs[i] = src_ptrs[id];
                    pkt_lens[i] = S;
                } else {
                    uint8_t* dst = rep_buf.data() + rc * max_rep_bytes;
                    size_t wlen = 0u;
                    if (!is_ok(enc.emit_repair(id - K, dst, enc_sc, &wlen))) std::abort();
                    pkt_ptrs[i] = dst;
                    pkt_lens[i] = wlen;
                    ++rc;
                }
            }

            std::memset(rec_buf.data(), 0xA5, msg_bytes);
            dec_ws.reset();
            const Status st = dec.decode_block(K, S, ids.data(), pkt_ptrs.data(), pkt_lens.data(),
                                               K, rec_ptrs.data(), dec_ws, {}, cfg);
            if (!is_ok(st)) {
                ++local_fail;
            } else {
                verify_memcmp_or_abort(src_buf.data(), rec_buf.data(), msg_bytes, "mc_exact_mds");
                ++local_ver;
            }
        }
        fail_cnt.fetch_add(local_fail, std::memory_order_relaxed);
        ver_cnt.fetch_add(local_ver, std::memory_order_relaxed);
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    r.wall_ms = elapsed_us(t0, Clock::now()) * 1e-3;
    r.fail_at_K = fail_cnt.load();
    r.verified_trials = ver_cnt.load();
    return r;
}

// ============================================================================
// Suite 5: Mode 2 Sliding-Window vs Direct SIMD O(W) Cauchy Baseline
// ============================================================================

inline uint32_t m2_steady_burst_cap(uint32_t W, double r) noexcept {
    return static_cast<uint32_t>(std::floor((static_cast<double>(W) * r) / (1.0 + r)));
}

inline uint32_t m2_cadence(double r) noexcept {
    return (r >= 0.20) ? 4u : 10u;
}

inline uint32_t m2_uniform_source_count(uint32_t W, uint32_t S, bool quick) noexcept {
    if (quick) {
        return std::min<uint32_t>(std::max<uint32_t>(W * 2u, 256u), 2048u);
    }
    if (W == 128u) return (S <= 2048u) ? 2048u : 1024u;
    if (W == 1024u) return (S <= 2048u) ? 4096u : 2048u;
    if (W == 4096u) return (S <= 2048u) ? 8192u : 6144u;
    if (W >= 16384u) return 2u * W;
    return std::max<uint32_t>(W * 2u, 2048u);
}

inline uint32_t m2_steady_burst_source_count(uint32_t W, double r, uint32_t E) noexcept {
    const uint32_t cad = m2_cadence(r);
    return 2u * W + E + std::max<uint32_t>(8u * cad, 32u);
}

Mode2Trace m2_make_burst_tail_trace(uint32_t W, double r, uint32_t E, uint32_t tail_repairs) {
    Mode2Trace tr;
    tr.W = W;
    tr.repair_rate = r;
    tr.loss_kind = Mode2LossKind::Burst;
    tr.loss_param = E;
    tr.num_source_pkts = W + E;
    tr.burst_start_seq = W;
    tr.burst_end_seq = W + E;
    tr.dropped_source_pkts = E;
    tr.source_dropped.assign(tr.num_source_pkts, 0u);
    for (uint32_t s = W; s < W + E; ++s) tr.source_dropped[s] = 1u;

    const uint32_t cad = m2_cadence(r);
    tr.events.reserve(tr.num_source_pkts + (tr.num_source_pkts / cad) + tail_repairs + 4u);
    uint32_t rseq = 0u;
    for (uint32_t s = 0u; s < tr.num_source_pkts; ++s) {
        tr.events.push_back(Mode2Event{false, s, (s >= W), s});
        if (((s + 1u) % cad) == 0u) {
            tr.events.push_back(Mode2Event{true, rseq++, (s >= W), s});
        }
    }
    for (uint32_t k = 0u; k < tail_repairs; ++k) {
        tr.events.push_back(Mode2Event{true, rseq++, false, tr.num_source_pkts - 1u});
    }
    tr.num_repair_pkts = rseq;
    return tr;
}

struct Mode2BenchResult {
    std::string isa;
    int threads = 1;
    uint32_t W = 0u;
    uint32_t S = 0u;
    double repair_rate_pct = 0.0;
    std::string loss_pattern;
    uint32_t loss_param = 0u;
    std::string status = "ok";
    // Aggregate packet counts across ALL workers (including post-flush extra repairs)
    uint64_t num_source_pkts = 0u;
    uint64_t num_repair_pkts = 0u;
    uint64_t recovered_pkts = 0u;
    uint32_t per_worker_source_pkts = 0u;
    uint32_t per_worker_repair_pkts = 0u;
    uint32_t per_worker_recovered_pkts = 0u;
    std::string placement = "compact";
    std::string output_copy_mode = "copy_staged";
    double encode_mpps = 0.0;
    double encode_gbps = 0.0;
    double repair_emit_p50_us = 0.0;
    double repair_emit_p99_us = 0.0;
    double decode_total_us = 0.0;
    double decode_gbps = 0.0;
    double burst_rec_p50_us = 0.0;
    double burst_rec_p99_us = 0.0;
    // Direct SIMD O(W) Cauchy baseline numbers
    double cauchy_enc_gbps = 0.0;
    double cauchy_rep_p50_us = 0.0;
    double cauchy_rep_p99_us = 0.0;
    double enc_speedup_vs_cauchy = 0.0;
    double rep_p99_speedup_vs_cauchy = 0.0;
    size_t samples = 0u;
    int verified = 0;
    std::string notes;
};

void write_comp_mode2_row(CsvFile& f, const Mode2BenchResult& r) noexcept {
    if (!f.is_open()) return;
    const uint32_t pw_src = (r.per_worker_source_pkts > 0u || r.threads <= 1)
        ? (r.per_worker_source_pkts > 0u ? r.per_worker_source_pkts : static_cast<uint32_t>(r.num_source_pkts))
        : static_cast<uint32_t>(r.num_source_pkts / static_cast<uint64_t>(r.threads));
    const uint32_t pw_rep = (r.per_worker_repair_pkts > 0u || r.threads <= 1)
        ? (r.per_worker_repair_pkts > 0u ? r.per_worker_repair_pkts : static_cast<uint32_t>(r.num_repair_pkts))
        : static_cast<uint32_t>(r.num_repair_pkts / static_cast<uint64_t>(r.threads));
    const uint32_t pw_rec = (r.per_worker_recovered_pkts > 0u || r.threads <= 1)
        ? (r.per_worker_recovered_pkts > 0u ? r.per_worker_recovered_pkts : static_cast<uint32_t>(r.recovered_pkts))
        : static_cast<uint32_t>(r.recovered_pkts / static_cast<uint64_t>(r.threads));
    std::fprintf(f.handle(),
        "serval,stream_gf16_%s,%s,%d,%u,%u,%.1f,%s,%u,%s,"
        "%llu,%llu,%llu,%.4f,%.4f,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%zu,%d,"
        "%u,%u,%u,%s,%s,%s\n",
        r.isa.c_str(), r.isa.c_str(), r.threads, r.W, r.S, r.repair_rate_pct,
        r.loss_pattern.c_str(), r.loss_param, r.status.c_str(),
        static_cast<unsigned long long>(r.num_source_pkts),
        static_cast<unsigned long long>(r.num_repair_pkts),
        static_cast<unsigned long long>(r.recovered_pkts),
        r.encode_mpps, r.encode_gbps, r.repair_emit_p50_us, r.repair_emit_p99_us,
        r.decode_total_us, r.decode_gbps, r.burst_rec_p50_us, r.burst_rec_p99_us,
        r.samples, r.verified,
        pw_src, pw_rep, pw_rec,
        csv_escape(r.placement).c_str(),
        csv_escape(r.output_copy_mode).c_str(),
        csv_escape(r.notes).c_str());
    f.flush_or_abort();
}

void write_native_mode2_row(CsvFile& f, const Mode2BenchResult& r) noexcept {
    if (!f.is_open()) return;
    const uint32_t pw_src = (r.per_worker_source_pkts > 0u || r.threads <= 1)
        ? (r.per_worker_source_pkts > 0u ? r.per_worker_source_pkts : static_cast<uint32_t>(r.num_source_pkts))
        : static_cast<uint32_t>(r.num_source_pkts / static_cast<uint64_t>(r.threads));
    const uint32_t pw_rep = (r.per_worker_repair_pkts > 0u || r.threads <= 1)
        ? (r.per_worker_repair_pkts > 0u ? r.per_worker_repair_pkts : static_cast<uint32_t>(r.num_repair_pkts))
        : static_cast<uint32_t>(r.num_repair_pkts / static_cast<uint64_t>(r.threads));
    const uint32_t pw_rec = (r.per_worker_recovered_pkts > 0u || r.threads <= 1)
        ? (r.per_worker_recovered_pkts > 0u ? r.per_worker_recovered_pkts : static_cast<uint32_t>(r.recovered_pkts))
        : static_cast<uint32_t>(r.recovered_pkts / static_cast<uint64_t>(r.threads));
    std::fprintf(f.handle(),
        "%s,%d,%u,%u,%.1f,%s,%u,%s,%.4f,%.4f,%.3f,%.3f,%.4f,%.3f,%.3f,"
        "%.4f,%.3f,%.3f,%.2f,%.2f,%d,"
        "%llu,%llu,%llu,%u,%u,%u,%s,%s,%s\n",
        r.isa.c_str(), r.threads, r.W, r.S, r.repair_rate_pct,
        r.loss_pattern.c_str(), r.loss_param, r.status.c_str(),
        r.encode_mpps, r.encode_gbps, r.repair_emit_p50_us, r.repair_emit_p99_us,
        r.decode_gbps, r.burst_rec_p50_us, r.burst_rec_p99_us,
        r.cauchy_enc_gbps, r.cauchy_rep_p50_us, r.cauchy_rep_p99_us,
        r.enc_speedup_vs_cauchy, r.rep_p99_speedup_vs_cauchy,
        r.verified,
        static_cast<unsigned long long>(r.num_source_pkts),
        static_cast<unsigned long long>(r.num_repair_pkts),
        static_cast<unsigned long long>(r.recovered_pkts),
        pw_src, pw_rep, pw_rec,
        csv_escape(r.placement).c_str(),
        csv_escape(r.output_copy_mode).c_str(),
        csv_escape(r.notes).c_str());
    f.flush_or_abort();
}

Mode2BenchResult bench_mode2_single(
    IsaLevel isa,
    uint32_t W,
    uint32_t S,
    double repair_rate,
    Mode2LossKind kind,
    uint32_t loss_param,
    bool quick,
    bool run_cauchy_baseline,
    const TimingBudget& budget,
    int cpu0,
    bool copy_recovered = true) noexcept
{
    pin_thread_to_cpu_checked(cpu0);
    Mode2BenchResult res{};
    res.isa = isa_slug(isa);
    res.threads = 1;
    res.W = W;
    res.S = S;
    res.repair_rate_pct = repair_rate * 100.0;
    res.loss_pattern = (kind == Mode2LossKind::Uniform) ? "uniform" : "burst";
    res.loss_param = loss_param;
    res.placement = "compact";
    res.output_copy_mode = copy_recovered ? "copy_staged" : "ptr_only";

    bool burst_tail_mode = false;
    Mode2Trace tr;
    if (kind == Mode2LossKind::Uniform) {
        const uint32_t nsrc = m2_uniform_source_count(W, S, quick);
        tr = generate_mode2_trace(W, repair_rate, Mode2LossKind::Uniform, loss_param, nsrc);
    } else {
        if (loss_param >= W) {
            res.status = "infeasible_window";
            res.notes = "burst E >= window W";
            return res;
        }
        if (loss_param > m2_steady_burst_cap(W, repair_rate)) {
            burst_tail_mode = true;
            tr = m2_make_burst_tail_trace(W, repair_rate, loss_param, loss_param);
        } else {
            const uint32_t nsrc = m2_steady_burst_source_count(W, repair_rate, loss_param);
            tr = generate_mode2_trace(W, repair_rate, Mode2LossKind::Burst, loss_param, nsrc);
        }
    }

    const size_t pkt_stride = align_up(S, kCacheLineBytes);
    size_t payload_alloc_bytes = 0u;
    AlignedBuf payload_buf;
    if (!checked_mul_size(tr.num_source_pkts, pkt_stride, payload_alloc_bytes) ||
        !payload_buf.allocate(payload_alloc_bytes)) {
        res.status = "oom";
        res.notes = "mode2_payload_oom";
        return res;
    }
    const uint64_t seed_base =
        mix_seed(kSeedPayloadBase, S, mix_seed(W, loss_param, static_cast<uint64_t>(kind)));
    for (uint32_t i = 0u; i < tr.num_source_pkts; ++i) {
        fill_deterministic_bytes(payload_buf.data() + static_cast<size_t>(i) * pkt_stride,
                                 S, seed_base, i);
    }
    auto src_ptr = [&](uint32_t seq) -> const uint8_t* {
        return payload_buf.data() + static_cast<size_t>(seq) * pkt_stride;
    };

    StreamConfig cfg{};
    cfg.window_size = W;
    cfg.packet_bytes = S;
    cfg.parity_field = StreamParityField::GF16;
    cfg.chunk_schedule = kDefaultStreamChunkSchedule;
    const size_t rep_wire = stream_repair_wire_bytes(S, cfg.parity_field);

    Workspace enc_ws, enc_sc, dec_ws, dec_sc;
    if (!enc_ws.reserve(StreamEncoder::required_workspace_bytes(cfg)) ||
        !enc_sc.reserve(StreamEncoder::required_scratch_bytes(cfg)) ||
        !dec_ws.reserve(StreamDecoder::required_workspace_bytes(cfg)) ||
        !dec_sc.reserve(StreamDecoder::required_scratch_bytes(cfg))) {
        res.status = "oom";
        res.notes = "mode2_workspace_oom";
        return res;
    }
    StreamEncoder enc;
    StreamDecoder dec;

    // 1. Calibration + bit-exact memcmp verification (plus cross-check against Direct Cauchy!)
    std::vector<RepairHeader> pre_hdrs;
    std::vector<uint8_t> pre_rep_bytes;
    pre_hdrs.reserve(tr.num_repair_pkts + 16u);
    pre_rep_bytes.reserve(static_cast<size_t>(tr.num_repair_pkts + 16u) * rep_wire);

    DirectCauchyStreamEncoder cauchy;
    if (run_cauchy_baseline && !cauchy.init(W, S, cfg.key_seed)) {
        res.status = "oom";
        res.notes = "cauchy_baseline_oom";
        return res;
    }
    const bool check_cauchy = run_cauchy_baseline;
    AlignedBuf cauchy_tmp(rep_wire);
    AlignedBuf rep_tmp(rep_wire);
    AlignedBuf rec_tmp(S);

    struct RecCtx {
        const uint8_t* payload_base;
        size_t pkt_stride;
        uint32_t S;
        uint32_t num_src;
        const std::vector<uint8_t>* dropped;
        std::vector<uint8_t>* seen;
        uint32_t recovered_dropped;
        bool verify;
    };
    std::vector<uint8_t> seen_rec(tr.num_source_pkts, 0u);
    RecCtx rctx{payload_buf.data(), pkt_stride, S, tr.num_source_pkts,
                &tr.source_dropped, &seen_rec, 0u, true};
    auto on_rec = [](void* raw, uint64_t seq, const uint8_t* data, size_t nbytes) noexcept {
        auto* c = static_cast<RecCtx*>(raw);
        if (seq < c->num_src && (*c->dropped)[static_cast<size_t>(seq)] != 0u &&
            (*c->seen)[static_cast<size_t>(seq)] == 0u) {
            if (c->verify) {
                verify_memcmp_or_abort(
                    c->payload_base + static_cast<size_t>(seq) * c->pkt_stride,
                    data, nbytes, "mode2_recover_memcmp");
            }
            (*c->seen)[static_cast<size_t>(seq)] = 1u;
            ++c->recovered_dropped;
        }
    };

    enc_ws.reset();
    dec_ws.reset();
    if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
    if (!is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback{on_rec, &rctx}))) std::abort();
    if (check_cauchy) cauchy.reset_state();

    // Full-trace bit-exact equivalence for W <= 4096 && S <= 1408; otherwise track through
    // seq < W + 64 so seq >= W sliding evictions & dyadic chunk rebuilds are ALWAYS verified!
    const bool cauchy_full_verify = check_cauchy && (W <= 4096u && S <= 1408u);
    const uint32_t cauchy_track_limit = W + 64u;
    uint32_t cauchy_ramp_verified = 0u;
    uint32_t cauchy_post_evict_verified = 0u;
    for (const auto& ev : tr.events) {
        if (!ev.is_repair) {
            if (!is_ok(enc.add_source_packet(ev.seq, src_ptr(ev.seq)))) std::abort();
            if (check_cauchy && (cauchy_full_verify || ev.seq < cauchy_track_limit)) {
                cauchy.add_source_packet(ev.seq, src_ptr(ev.seq));
            }
            if (!ev.dropped) {
                if (!is_ok(dec.add_source_packet(ev.seq, src_ptr(ev.seq), dec_sc))) std::abort();
            }
        } else {
            RepairHeader hdr{};
            if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
            if (check_cauchy) {
                const bool post_evict = (ev.window_end_seq >= W);
                const bool do_verify =
                    cauchy_full_verify ||
                    (!post_evict && cauchy_ramp_verified < 2u) ||
                    (post_evict && ev.window_end_seq < cauchy_track_limit);
                if (do_verify) {
                    RepairHeader chdr{};
                    std::memset(cauchy_tmp.data(), 0xCC, rep_wire);
                    cauchy.emit_repair(cauchy_tmp.data(), &chdr);
                    if (chdr.win_start != hdr.win_start ||
                        chdr.win_end_exclusive != hdr.win_end_exclusive ||
                        chdr.repair_seq != hdr.repair_seq ||
                        chdr.repair_coord != hdr.repair_coord) {
                        std::fprintf(stderr,
                            "[FATAL] Mode2 header mismatch vs DirectCauchy W=%u seq=%u\n",
                            W, ev.seq);
                        std::abort();
                    }
                    verify_memcmp_or_abort(cauchy_tmp.data(), rep_tmp.data(), rep_wire,
                                           "mode2_stream_vs_direct_cauchy");
                    if (post_evict) ++cauchy_post_evict_verified;
                    else ++cauchy_ramp_verified;
                } else if (ev.window_end_seq < cauchy_track_limit) {
                    cauchy.skip_repair();
                }
            }
            pre_hdrs.push_back(hdr);
            pre_rep_bytes.insert(pre_rep_bytes.end(), rep_tmp.data(), rep_tmp.data() + rep_wire);
            if (!ev.dropped) {
                if (!is_ok(dec.add_repair_packet(hdr, rep_tmp.data(), rep_wire, dec_sc))) std::abort();
            }
        }
    }
    if (check_cauchy && tr.num_source_pkts > W && tr.num_repair_pkts > 0u &&
        cauchy_post_evict_verified == 0u) {
        std::fprintf(stderr, "[FATAL] Mode2 DirectCauchy post-eviction verification did not run W=%u\n", W);
        std::abort();
    }

    uint32_t extra_flush = 0u;
    while (rctx.recovered_dropped < tr.dropped_source_pkts && extra_flush < 16u) {
        RepairHeader hdr{};
        if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
        tr.events.push_back(Mode2Event{true, tr.num_repair_pkts++, false, tr.num_source_pkts - 1u});
        pre_hdrs.push_back(hdr);
        pre_rep_bytes.insert(pre_rep_bytes.end(), rep_tmp.data(), rep_tmp.data() + rep_wire);
        ++extra_flush;
        if (!is_ok(dec.add_repair_packet(hdr, rep_tmp.data(), rep_wire, dec_sc))) std::abort();
    }

    if (rctx.recovered_dropped != tr.dropped_source_pkts) {
        std::fprintf(stderr, "[FATAL] Mode2 W=%u S=%u %s=%u recovered %u / %u\n",
                     W, S, res.loss_pattern.c_str(), loss_param,
                     rctx.recovered_dropped, tr.dropped_source_pkts);
        std::abort();
    }

    res.num_source_pkts = tr.num_source_pkts;
    res.num_repair_pkts = tr.num_repair_pkts;
    res.recovered_pkts = rctx.recovered_dropped;
    res.per_worker_source_pkts = tr.num_source_pkts;
    res.per_worker_repair_pkts = tr.num_repair_pkts;
    res.per_worker_recovered_pkts = rctx.recovered_dropped;
    res.verified = 1;

    // 2. Timed StreamEncoder full-stream throughput (zero per-packet clock overhead,
    //    0xCC poison before + bit-exact last-repair memcmp after EVERY sample outside timer!)
    TimingBudget m2_b = budget;
    if (!quick) {
        m2_b.warmup = 2;
        m2_b.min_samples = 7;
        m2_b.max_samples = 101;
        m2_b.target_ms = 200.0;
        m2_b.max_ms = 2000.0;
    }

    const LatencyStats enc_st = run_timed_verified(
        [&]() noexcept {
            std::memset(rep_tmp.data(), 0xCC, rep_wire);
        },
        [&]() noexcept {
            enc_ws.reset();
            if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
            for (const auto& ev : tr.events) {
                if (!ev.is_repair) {
                    if (!is_ok(enc.add_source_packet(ev.seq, src_ptr(ev.seq)))) std::abort();
                } else {
                    RepairHeader hdr{};
                    if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
                    do_not_optimize_ptr(rep_tmp.data());
                }
            }
        },
        [&]() noexcept {
            if (tr.num_repair_pkts > 0u) {
                const uint8_t* exp_last =
                    pre_rep_bytes.data() + static_cast<size_t>(tr.num_repair_pkts - 1u) * rep_wire;
                verify_memcmp_or_abort(exp_last, rep_tmp.data(), rep_wire, "mode2_enc_last_repair");
            }
        },
        m2_b);

    const uint64_t total_payload = static_cast<uint64_t>(tr.num_source_pkts) * S;
    const uint64_t total_enc_pkts =
        static_cast<uint64_t>(tr.num_source_pkts) + tr.num_repair_pkts;
    res.encode_mpps = (enc_st.p50_us > 0.0)
                          ? (static_cast<double>(total_enc_pkts) / enc_st.p50_us)
                          : 0.0;
    res.encode_gbps = payload_gbps(total_payload, enc_st.p50_us);

    // 3. Dedicated steady-state per-repair emission latency (p50 / p99)
    {
        std::vector<double> rep_samples;
        rep_samples.reserve(256u);
        const auto t_start_all = Clock::now();
        const int max_rep_iters = quick ? 2 : 10;
        for (int it = 0; it < max_rep_iters; ++it) {
            enc_ws.reset();
            if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
            for (const auto& ev : tr.events) {
                if (!ev.is_repair) {
                    if (!is_ok(enc.add_source_packet(ev.seq, src_ptr(ev.seq)))) std::abort();
                } else {
                    RepairHeader hdr{};
                    if (ev.window_end_seq + 1u >= W) {
                        const auto r0 = Clock::now();
                        if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
                        const auto r1 = Clock::now();
                        do_not_optimize_ptr(rep_tmp.data());
                        rep_samples.push_back(elapsed_us(r0, r1));
                    } else {
                        if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
                    }
                }
            }
            if (rep_samples.size() >= 200u) break;
            if (rep_samples.size() >= 30u && elapsed_us(t_start_all, Clock::now()) >= 150000.0) break;
        }
        const LatencyStats rst = compute_stats(std::move(rep_samples));
        res.repair_emit_p50_us = rst.p50_us;
        res.repair_emit_p99_us = rst.p99_us;
    }

    // 4. Timed StreamDecoder full-stream throughput + burst recovery latency
    //    Stages every recovered dropped packet into pre-poisoned (0xA5) `rec_stage`
    //    and runs bit-exact memcmp outside `[td0, td1]` on EVERY timed run!
    {
        std::vector<double> dec_samples;
        std::vector<double> burst_samples;
        const bool measure_burst = (kind == Mode2LossKind::Burst);
        const uint32_t burst_len = tr.burst_end_seq - tr.burst_start_seq;

        std::vector<uint32_t> drop_slot(tr.num_source_pkts, UINT32_MAX);
        std::vector<uint32_t> dropped_seqs;
        dropped_seqs.reserve(tr.dropped_source_pkts);
        for (uint32_t s = 0u; s < tr.num_source_pkts; ++s) {
            if (tr.source_dropped[s] != 0u) {
                drop_slot[s] = static_cast<uint32_t>(dropped_seqs.size());
                dropped_seqs.push_back(s);
            }
        }
        size_t rec_stage_bytes = 0u;
        AlignedBuf rec_stage;
        if (!checked_mul_size(std::max<size_t>(1u, dropped_seqs.size()), S, rec_stage_bytes) ||
            !rec_stage.allocate(rec_stage_bytes)) {
            res.status = "oom";
            res.verified = 0;
            res.notes = "mode2_rec_stage_oom";
            return res;
        }

        struct TimedDecCtx {
            uint32_t burst_start;
            uint32_t burst_end;
            uint32_t num_src;
            uint32_t S;
            const std::vector<uint32_t>* drop_slot;
            uint8_t* rec_stage;
            bool copy_recovered;
            uint32_t rec_total;
            uint32_t rec_burst;
        };
        auto on_rec_timed = [](void* raw, uint64_t seq, const uint8_t* data, size_t nbytes) noexcept {
            auto* c = static_cast<TimedDecCtx*>(raw);
            if (seq < c->num_src) {
                const uint32_t slot = (*c->drop_slot)[static_cast<size_t>(seq)];
                if (slot != UINT32_MAX) {
                    if (c->copy_recovered) {
                        std::memcpy(c->rec_stage + static_cast<size_t>(slot) * c->S, data, nbytes);
                    } else {
                        do_not_optimize_ptr(data);
                    }
                    ++c->rec_total;
                    if (seq >= c->burst_start && seq < c->burst_end) ++c->rec_burst;
                }
            }
        };

        auto run_dec_once = [&](double* burst_us) noexcept -> double {
            if (copy_recovered && !dropped_seqs.empty()) {
                std::memset(rec_stage.data(), 0xA5, rec_stage_bytes);
            }
            TimedDecCtx tctx{tr.burst_start_seq, tr.burst_end_seq, tr.num_source_pkts, S,
                             &drop_slot, rec_stage.data(), copy_recovered, 0u, 0u};
            dec_ws.reset();
            if (!is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback{on_rec_timed, &tctx}))) std::abort();

            bool b_started = false;
            bool b_done = false;
            Clock::time_point tb0{}, tb1{};
            const auto td0 = Clock::now();
            for (const auto& ev : tr.events) {
                if (!ev.is_repair) {
                    if (!ev.dropped) {
                        if (!is_ok(dec.add_source_packet(ev.seq, src_ptr(ev.seq), dec_sc))) std::abort();
                    }
                } else {
                    if (!ev.dropped) {
                        if (measure_burst && !b_started && ev.window_end_seq >= tr.burst_start_seq) {
                            b_started = true;
                            tb0 = Clock::now();
                        }
                        const uint8_t* rptr = pre_rep_bytes.data() + static_cast<size_t>(ev.seq) * rep_wire;
                        if (!is_ok(dec.add_repair_packet(pre_hdrs[ev.seq], rptr, rep_wire, dec_sc))) {
                            std::abort();
                        }
                        if (measure_burst && b_started && !b_done && tctx.rec_burst >= burst_len) {
                            tb1 = Clock::now();
                            b_done = true;
                        }
                    }
                }
            }
            const auto td1 = Clock::now();
            if (tctx.rec_total != tr.dropped_source_pkts) std::abort();
            // Strictly outside [td0, td1]: verify EVERY recovered dropped packet bit-for-bit!
            if (copy_recovered) {
                for (size_t di = 0u; di < dropped_seqs.size(); ++di) {
                    verify_memcmp_or_abort(
                        src_ptr(dropped_seqs[di]),
                        rec_stage.data() + di * S,
                        S, "mode2_timed_dec_memcmp");
                }
            }
            if (measure_burst && burst_us) {
                *burst_us = b_done ? elapsed_us(tb0, tb1) : 0.0;
            }
            return elapsed_us(td0, td1);
        };

        // Warmup + adaptive loop
        double b_tmp = 0.0;
        const double first_ms = run_dec_once(&b_tmp) * 1e-3;
        if (first_ms < 50.0) (void)run_dec_once(&b_tmp);
        const int min_s = quick ? 3 : (first_ms > 200.0 ? 5 : 11);
        const int max_s = quick ? 7 : 51;
        double acc_ms = 0.0;
        for (int i = 0; i < max_s; ++i) {
            double bus = 0.0;
            const double dus = run_dec_once(&bus);
            dec_samples.push_back(dus);
            if (measure_burst) burst_samples.push_back(bus);
            acc_ms += dus * 1e-3;
            if (i + 1 >= min_s && acc_ms >= m2_b.target_ms) break;
            if (i + 1 >= 3 && acc_ms >= m2_b.max_ms) break;
        }
        const LatencyStats dst = compute_stats(std::move(dec_samples));
        res.decode_total_us = dst.p50_us;
        res.decode_gbps = payload_gbps(total_payload, dst.p50_us);
        res.samples = dst.samples;
        if (measure_burst && !burst_samples.empty()) {
            const LatencyStats bst = compute_stats(std::move(burst_samples));
            res.burst_rec_p50_us = bst.p50_us;
            res.burst_rec_p99_us = bst.p99_us;
        }
    }

    // 5. Apples-to-apples Direct SIMD O(W) Cauchy baseline comparison:
    //    - When full-trace Cauchy volume <= 64 GiB (all W <= 4096 @ S=1408, W <= 1024 @ S=65536),
    //      time DirectCauchyStreamEncoder on the EXACT SAME full `tr.events` loop as StreamEncoder.
    //    - For larger W*S (where full-trace O(W) Cauchy exceeds 64 GiB..6.6 TB), time BOTH
    //      StreamEncoder AND DirectCauchyStreamEncoder over the EXACT SAME steady-state window
    //      slice [W .. W + slice_src) (add_source_packet + emit_repair), verifying bit-exactness!
    std::string cauchy_note;
    if (check_cauchy) {
        const uint64_t est_cauchy_bytes =
            static_cast<uint64_t>(tr.num_repair_pkts) *
            static_cast<uint64_t>(W) * static_cast<uint64_t>(S);
        constexpr uint64_t kMaxFullCauchyBytes = uint64_t{64} << 30;
        const bool use_full_trace =
            (est_cauchy_bytes <= kMaxFullCauchyBytes) || (tr.num_source_pkts <= W);

        TimingBudget cb = m2_b;
        cb.warmup = 1;
        cb.min_samples = quick ? 3 : 5;
        cb.max_samples = quick ? 5 : 31;
        cb.target_ms = quick ? 15.0 : 200.0;
        cb.max_ms = quick ? 80.0 : 1500.0;

        if (use_full_trace) {
            const LatencyStats c_enc_st = run_timed_verified(
                [&]() noexcept {
                    std::memset(cauchy_tmp.data(), 0xCC, rep_wire);
                },
                [&]() noexcept {
                    cauchy.reset_state();
                    for (const auto& ev : tr.events) {
                        if (!ev.is_repair) {
                            cauchy.add_source_packet(ev.seq, src_ptr(ev.seq));
                        } else {
                            RepairHeader chdr{};
                            cauchy.emit_repair(cauchy_tmp.data(), &chdr);
                            do_not_optimize_ptr(cauchy_tmp.data());
                        }
                    }
                },
                [&]() noexcept {
                    if (tr.num_repair_pkts > 0u) {
                        const uint8_t* exp_last =
                            pre_rep_bytes.data() +
                            static_cast<size_t>(tr.num_repair_pkts - 1u) * rep_wire;
                        verify_memcmp_or_abort(exp_last, cauchy_tmp.data(), rep_wire,
                                               "mode2_cauchy_full_last_repair");
                    }
                },
                cb);

            res.cauchy_enc_gbps = payload_gbps(total_payload, c_enc_st.p50_us);
            if (res.cauchy_enc_gbps > 0.0) {
                res.enc_speedup_vs_cauchy = res.encode_gbps / res.cauchy_enc_gbps;
            }

            // Dedicated steady-state per-repair emission latency (ev.window_end_seq + 1 >= W)
            std::vector<double> c_rep_samples;
            c_rep_samples.reserve(256u);
            const auto t_c_start = Clock::now();
            const int max_c_iters = quick ? 1 : 5;
            for (int it = 0; it < max_c_iters; ++it) {
                cauchy.reset_state();
                for (const auto& ev : tr.events) {
                    if (!ev.is_repair) {
                        cauchy.add_source_packet(ev.seq, src_ptr(ev.seq));
                    } else if (ev.window_end_seq + 1u >= W) {
                        RepairHeader chdr{};
                        const auto r0 = Clock::now();
                        cauchy.emit_repair(cauchy_tmp.data(), &chdr);
                        const auto r1 = Clock::now();
                        do_not_optimize_ptr(cauchy_tmp.data());
                        c_rep_samples.push_back(elapsed_us(r0, r1));
                        if (c_rep_samples.size() >= 15u &&
                            elapsed_us(t_c_start, r1) >= (quick ? 50000.0 : 250000.0)) {
                            break;
                        }
                    } else {
                        cauchy.skip_repair();
                    }
                }
                if (c_rep_samples.size() >= 100u) break;
                if (c_rep_samples.size() >= 15u &&
                    elapsed_us(t_c_start, Clock::now()) >= (quick ? 50000.0 : 250000.0)) {
                    break;
                }
            }
            const LatencyStats cst = compute_stats(std::move(c_rep_samples));
            res.cauchy_rep_p50_us = cst.p50_us;
            res.cauchy_rep_p99_us = cst.p99_us;
        } else {
            // Exact steady-state window slice [W .. W + slice_src) timed on BOTH encoders
            const uint32_t slice_src = std::min<uint32_t>(256u, tr.num_source_pkts - W);
            size_t slice_ev_begin = tr.events.size();
            size_t slice_ev_end = tr.events.size();
            uint32_t last_slice_rep = UINT32_MAX;
            for (size_t idx = 0u; idx < tr.events.size(); ++idx) {
                const auto& ev = tr.events[idx];
                if (!ev.is_repair && ev.seq == W && slice_ev_begin == tr.events.size()) {
                    slice_ev_begin = idx;
                }
                if (slice_ev_begin < tr.events.size()) {
                    if (!ev.is_repair && ev.seq >= W + slice_src) {
                        slice_ev_end = idx;
                        break;
                    }
                    if (ev.is_repair) last_slice_rep = ev.seq;
                }
            }
            const uint64_t slice_payload = static_cast<uint64_t>(slice_src) * S;

            const LatencyStats stream_slice_st = run_timed_verified(
                [&]() noexcept {
                    enc_ws.reset();
                    if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
                    for (size_t idx = 0u; idx < slice_ev_begin; ++idx) {
                        const auto& ev = tr.events[idx];
                        if (!ev.is_repair) {
                            if (!is_ok(enc.add_source_packet(ev.seq, src_ptr(ev.seq)))) std::abort();
                        } else {
                            RepairHeader hdr{};
                            if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
                        }
                    }
                    std::memset(rep_tmp.data(), 0xCC, rep_wire);
                },
                [&]() noexcept {
                    for (size_t idx = slice_ev_begin; idx < slice_ev_end; ++idx) {
                        const auto& ev = tr.events[idx];
                        if (!ev.is_repair) {
                            if (!is_ok(enc.add_source_packet(ev.seq, src_ptr(ev.seq)))) std::abort();
                        } else {
                            RepairHeader hdr{};
                            if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
                            do_not_optimize_ptr(rep_tmp.data());
                        }
                    }
                },
                [&]() noexcept {
                    if (last_slice_rep != UINT32_MAX) {
                        const uint8_t* exp_r =
                            pre_rep_bytes.data() + static_cast<size_t>(last_slice_rep) * rep_wire;
                        verify_memcmp_or_abort(exp_r, rep_tmp.data(), rep_wire,
                                               "mode2_stream_steady_slice");
                    }
                },
                cb);

            std::vector<double> c_rep_samples;
            c_rep_samples.reserve(128u);
            const LatencyStats cauchy_slice_st = run_timed_verified(
                [&]() noexcept {
                    cauchy.reset_state();
                    for (size_t idx = 0u; idx < slice_ev_begin; ++idx) {
                        const auto& ev = tr.events[idx];
                        if (!ev.is_repair) {
                            cauchy.add_source_packet(ev.seq, src_ptr(ev.seq));
                        } else {
                            cauchy.skip_repair();
                        }
                    }
                    std::memset(cauchy_tmp.data(), 0xCC, rep_wire);
                },
                [&]() noexcept {
                    for (size_t idx = slice_ev_begin; idx < slice_ev_end; ++idx) {
                        const auto& ev = tr.events[idx];
                        if (!ev.is_repair) {
                            cauchy.add_source_packet(ev.seq, src_ptr(ev.seq));
                        } else {
                            RepairHeader chdr{};
                            cauchy.emit_repair(cauchy_tmp.data(), &chdr);
                            do_not_optimize_ptr(cauchy_tmp.data());
                        }
                    }
                },
                [&]() noexcept {
                    if (last_slice_rep != UINT32_MAX) {
                        const uint8_t* exp_r =
                            pre_rep_bytes.data() + static_cast<size_t>(last_slice_rep) * rep_wire;
                        verify_memcmp_or_abort(exp_r, cauchy_tmp.data(), rep_wire,
                                               "mode2_cauchy_steady_slice");
                    }
                },
                cb);

            // Collect matched per-repair steady-state latency directly on [slice_ev_begin, slice_ev_end)
            // for BOTH Serval and Direct Cauchy so rep_p99_speedup_vs_cauchy compares identical populations (P1-10)!
            std::vector<double> s_rep_samples;
            s_rep_samples.reserve(128u);
            enc_ws.reset();
            if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
            for (size_t idx = 0u; idx < slice_ev_begin; ++idx) {
                const auto& ev = tr.events[idx];
                if (!ev.is_repair) {
                    if (!is_ok(enc.add_source_packet(ev.seq, src_ptr(ev.seq)))) std::abort();
                } else {
                    RepairHeader hdr{};
                    if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
                }
            }
            for (size_t idx = slice_ev_begin; idx < slice_ev_end; ++idx) {
                const auto& ev = tr.events[idx];
                if (!ev.is_repair) {
                    if (!is_ok(enc.add_source_packet(ev.seq, src_ptr(ev.seq)))) std::abort();
                } else {
                    RepairHeader hdr{};
                    const auto r0 = Clock::now();
                    if (!is_ok(enc.emit_repair(rep_tmp.data(), &hdr, enc_sc))) std::abort();
                    const auto r1 = Clock::now();
                    do_not_optimize_ptr(rep_tmp.data());
                    s_rep_samples.push_back(elapsed_us(r0, r1));
                }
            }
            const LatencyStats sst_slice = compute_stats(std::move(s_rep_samples));

            cauchy.reset_state();
            for (size_t idx = 0u; idx < slice_ev_begin; ++idx) {
                const auto& ev = tr.events[idx];
                if (!ev.is_repair) cauchy.add_source_packet(ev.seq, src_ptr(ev.seq));
                else cauchy.skip_repair();
            }
            for (size_t idx = slice_ev_begin; idx < slice_ev_end; ++idx) {
                const auto& ev = tr.events[idx];
                if (!ev.is_repair) {
                    cauchy.add_source_packet(ev.seq, src_ptr(ev.seq));
                } else {
                    RepairHeader chdr{};
                    const auto r0 = Clock::now();
                    cauchy.emit_repair(cauchy_tmp.data(), &chdr);
                    const auto r1 = Clock::now();
                    do_not_optimize_ptr(cauchy_tmp.data());
                    c_rep_samples.push_back(elapsed_us(r0, r1));
                }
            }
            const LatencyStats cst = compute_stats(std::move(c_rep_samples));
            res.cauchy_rep_p50_us = cst.p50_us;
            res.cauchy_rep_p99_us = cst.p99_us;

            const double stream_slice_gbps = payload_gbps(slice_payload, stream_slice_st.p50_us);
            res.cauchy_enc_gbps = payload_gbps(slice_payload, cauchy_slice_st.p50_us);
            if (res.cauchy_enc_gbps > 0.0) {
                res.enc_speedup_vs_cauchy = stream_slice_gbps / res.cauchy_enc_gbps;
            }
            if (sst_slice.p99_us > 0.0) {
                res.rep_p99_speedup_vs_cauchy = res.cauchy_rep_p99_us / sst_slice.p99_us;
            }
            cauchy_note = "cauchy_steady_slice=" + std::to_string(slice_src);
        }

        if (cauchy_note.empty() && res.repair_emit_p99_us > 0.0) {
            res.rep_p99_speedup_vs_cauchy = res.cauchy_rep_p99_us / res.repair_emit_p99_us;
        }
    }

    if (burst_tail_mode) res.notes = "burst_tail_repairs_at_window_W";
    if (extra_flush > 0u) {
        if (!res.notes.empty()) res.notes += ";";
        res.notes += "extra_flush=" + std::to_string(extra_flush);
    }
    if (!cauchy_note.empty()) {
        if (!res.notes.empty()) res.notes += ";";
        res.notes += cauchy_note;
    }
    return res;
}

Mode2BenchResult bench_mode2_multistream(
    IsaLevel isa,
    int threads,
    uint32_t W,
    uint32_t S,
    double repair_rate,
    uint32_t drop_pct,
    bool quick,
    const std::vector<int>& phys_cpus,
    const std::string& placement = "compact",
    bool copy_recovered = true) noexcept
{
    Mode2BenchResult res{};
    res.isa = isa_slug(isa);
    res.threads = threads;
    res.W = W;
    res.S = S;
    res.repair_rate_pct = repair_rate * 100.0;
    res.loss_pattern = "uniform";
    res.loss_param = drop_pct;
    res.placement = placement;
    res.output_copy_mode = copy_recovered ? "copy_staged" : "ptr_only";

    const std::vector<int> pinned_cpus = (placement == "ccd_spread")
        ? select_cpus_ccd_spread(phys_cpus, threads)
        : select_cpus_compact(phys_cpus, threads);

    const uint32_t nsrc = m2_uniform_source_count(W, S, quick);
    const Mode2Trace base_tr =
        generate_mode2_trace(W, repair_rate, Mode2LossKind::Uniform, drop_pct, nsrc);
    const int n_iters = quick ? 3 : 11;

    StreamConfig cfg{};
    cfg.window_size = W;
    cfg.packet_bytes = S;
    cfg.parity_field = StreamParityField::GF16;
    const size_t rep_wire = stream_repair_wire_bytes(S, cfg.parity_field);
    const size_t pkt_stride = align_up(S, kCacheLineBytes);

    SpinBarrier barrier(threads);
    std::vector<double> enc_wall(static_cast<size_t>(n_iters), 0.0);
    std::vector<double> dec_wall(static_cast<size_t>(n_iters), 0.0);
    // Exact post-flush per-worker packet counts (B2) + OOM & pinning tracking (P0-3 / P1-9)
    std::vector<uint32_t> worker_src(static_cast<size_t>(threads), 0u);
    std::vector<uint32_t> worker_rep(static_cast<size_t>(threads), 0u);
    std::vector<uint32_t> worker_rec(static_cast<size_t>(threads), 0u);
    std::vector<uint32_t> worker_extra_flush(static_cast<size_t>(threads), 0u);
    std::atomic<bool> oom_flag{false};
    std::atomic<int> pinned_ok{0};

    auto worker = [&](int tid) noexcept {
        if (pin_thread_to_cpu_checked(pinned_cpus[static_cast<size_t>(tid) % pinned_cpus.size()])) {
            pinned_ok.fetch_add(1, std::memory_order_relaxed);
        }

        Mode2Trace tr = base_tr;
        std::vector<uint32_t> drop_slot(tr.num_source_pkts, UINT32_MAX);
        std::vector<uint32_t> dropped_seqs;
        dropped_seqs.reserve(tr.dropped_source_pkts);
        for (uint32_t s = 0u; s < tr.num_source_pkts; ++s) {
            if (tr.source_dropped[s] != 0u) {
                drop_slot[s] = static_cast<uint32_t>(dropped_seqs.size());
                dropped_seqs.push_back(s);
            }
        }
        size_t reps_cap = 0u;
        size_t rec_stage_bytes = 0u;
        AlignedBuf payloads;
        Workspace enc_ws, enc_sc, dec_ws, dec_sc;
        AlignedBuf rep_tmp;
        AlignedBuf rec_stage;
        const bool alloc_ok =
            checked_mul_size(static_cast<uint64_t>(tr.num_repair_pkts) + 16u, rep_wire, reps_cap) &&
            checked_mul_size(std::max<size_t>(1u, dropped_seqs.size()), S, rec_stage_bytes) &&
            payloads.allocate_mul(tr.num_source_pkts, pkt_stride) &&
            enc_ws.reserve(StreamEncoder::required_workspace_bytes(cfg)) &&
            enc_sc.reserve(StreamEncoder::required_scratch_bytes(cfg)) &&
            dec_ws.reserve(StreamDecoder::required_workspace_bytes(cfg)) &&
            dec_sc.reserve(StreamDecoder::required_scratch_bytes(cfg)) &&
            rep_tmp.allocate(rep_wire) &&
            rec_stage.allocate(rec_stage_bytes);
        if (!alloc_ok) {
            oom_flag.store(true, std::memory_order_relaxed);
        }
        barrier.arrive_and_wait();
        if (oom_flag.load(std::memory_order_acquire)) return;

        const uint64_t sb =
            mix_seed(kSeedPayloadBase, S, mix_seed(W, drop_pct, static_cast<uint64_t>(tid) + 77u));
        for (uint32_t i = 0u; i < tr.num_source_pkts; ++i) {
            fill_deterministic_bytes(payloads.data() + static_cast<size_t>(i) * pkt_stride, S, sb, i);
        }
        auto sptr = [&](uint32_t seq) -> const uint8_t* {
            return payloads.data() + static_cast<size_t>(seq) * pkt_stride;
        };

        StreamEncoder enc;
        StreamDecoder dec;

        std::vector<RepairHeader> hdrs;
        std::vector<uint8_t> reps;
        hdrs.reserve(tr.num_repair_pkts + 16u);
        reps.reserve(reps_cap);

        // Build & verify
        uint32_t rec_cnt = 0u;
        struct Ctx {
            const uint8_t* base;
            size_t stride;
            uint32_t nsrc;
            uint32_t S;
            const std::vector<uint32_t>* drop_slot;
            uint8_t* rec_stage;
            uint32_t* cnt;
            bool verify_inline;
            bool copy_recovered;
        } ctx{payloads.data(), pkt_stride, tr.num_source_pkts, S,
              &drop_slot, rec_stage.data(), &rec_cnt, true, copy_recovered};
        auto cb = [](void* raw, uint64_t seq, const uint8_t* data, size_t nb) noexcept {
            auto* c = static_cast<Ctx*>(raw);
            if (seq < c->nsrc) {
                const uint32_t slot = (*c->drop_slot)[static_cast<size_t>(seq)];
                if (slot != UINT32_MAX) {
                    if (c->verify_inline) {
                        verify_memcmp_or_abort(c->base + static_cast<size_t>(seq) * c->stride,
                                               data, nb, "mode2_mt_verify");
                    } else if (c->copy_recovered) {
                        std::memcpy(c->rec_stage + static_cast<size_t>(slot) * c->S, data, nb);
                    } else {
                        do_not_optimize_ptr(data);
                    }
                    ++(*c->cnt);
                }
            }
        };

        enc_ws.reset();
        dec_ws.reset();
        if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
        if (!is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback{cb, &ctx}))) std::abort();
        for (const auto& ev : tr.events) {
            if (!ev.is_repair) {
                if (!is_ok(enc.add_source_packet(ev.seq, sptr(ev.seq)))) std::abort();
                if (!ev.dropped) {
                    if (!is_ok(dec.add_source_packet(ev.seq, sptr(ev.seq), dec_sc))) std::abort();
                }
            } else {
                RepairHeader h{};
                if (!is_ok(enc.emit_repair(rep_tmp.data(), &h, enc_sc))) std::abort();
                hdrs.push_back(h);
                reps.insert(reps.end(), rep_tmp.data(), rep_tmp.data() + rep_wire);
                if (!ev.dropped) {
                    if (!is_ok(dec.add_repair_packet(h, rep_tmp.data(), rep_wire, dec_sc))) std::abort();
                }
            }
        }
        uint32_t fl = 0u;
        while (rec_cnt < tr.dropped_source_pkts && fl < 16u) {
            RepairHeader h{};
            if (!is_ok(enc.emit_repair(rep_tmp.data(), &h, enc_sc))) std::abort();
            tr.events.push_back(Mode2Event{true, tr.num_repair_pkts++, false, tr.num_source_pkts - 1u});
            hdrs.push_back(h);
            reps.insert(reps.end(), rep_tmp.data(), rep_tmp.data() + rep_wire);
            ++fl;
            if (!is_ok(dec.add_repair_packet(h, rep_tmp.data(), rep_wire, dec_sc))) std::abort();
        }
        if (rec_cnt != tr.dropped_source_pkts) std::abort();

        // Record actual post-flush counts for this worker (B2)
        worker_src[static_cast<size_t>(tid)] = tr.num_source_pkts;
        worker_rep[static_cast<size_t>(tid)] = tr.num_repair_pkts;
        worker_rec[static_cast<size_t>(tid)] = rec_cnt;
        worker_extra_flush[static_cast<size_t>(tid)] = fl;

        // Synchronized encode (B8: consume barrier timestamps; 0xCC poison + verify outside timer)
        for (int it = 0; it < n_iters; ++it) {
            std::memset(rep_tmp.data(), 0xCC, rep_wire);
            const auto t0 = barrier.arrive_and_wait();
            enc_ws.reset();
            if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
            for (const auto& ev : tr.events) {
                if (!ev.is_repair) {
                    if (!is_ok(enc.add_source_packet(ev.seq, sptr(ev.seq)))) std::abort();
                } else {
                    RepairHeader h{};
                    if (!is_ok(enc.emit_repair(rep_tmp.data(), &h, enc_sc))) std::abort();
                    do_not_optimize_ptr(rep_tmp.data());
                }
            }
            const auto t1 = barrier.arrive_and_wait();
            if (tid == 0) enc_wall[static_cast<size_t>(it)] = elapsed_us(t0, t1);
            if (tr.num_repair_pkts > 0u) {
                const uint8_t* exp_last =
                    reps.data() + static_cast<size_t>(tr.num_repair_pkts - 1u) * rep_wire;
                verify_memcmp_or_abort(exp_last, rep_tmp.data(), rep_wire, "mode2_mt_enc_verify");
            }
        }

        // Synchronized decode (P1-1: reset dec_ws & dec BEFORE barrier matching 1T timing scope!)
        ctx.verify_inline = false;
        for (int it = 0; it < n_iters; ++it) {
            if (copy_recovered && !dropped_seqs.empty()) {
                std::memset(rec_stage.data(), 0xA5, rec_stage_bytes);
            }
            rec_cnt = 0u;
            dec_ws.reset();
            if (!is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback{cb, &ctx}))) std::abort();
            const auto t0 = barrier.arrive_and_wait();
            for (const auto& ev : tr.events) {
                if (!ev.is_repair) {
                    if (!ev.dropped) {
                        if (!is_ok(dec.add_source_packet(ev.seq, sptr(ev.seq), dec_sc))) std::abort();
                    }
                } else if (!ev.dropped) {
                    const uint8_t* rp = reps.data() + static_cast<size_t>(ev.seq) * rep_wire;
                    if (!is_ok(dec.add_repair_packet(hdrs[ev.seq], rp, rep_wire, dec_sc))) std::abort();
                }
            }
            if (rec_cnt != tr.dropped_source_pkts) std::abort();
            const auto t1 = barrier.arrive_and_wait();
            if (tid == 0) dec_wall[static_cast<size_t>(it)] = elapsed_us(t0, t1);
            if (copy_recovered) {
                for (size_t di = 0u; di < dropped_seqs.size(); ++di) {
                    verify_memcmp_or_abort(
                        sptr(dropped_seqs[di]),
                        rec_stage.data() + di * S,
                        S, "mode2_mt_dec_verify");
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    if (oom_flag.load(std::memory_order_acquire)) {
        res.status = "oom";
        res.verified = 0;
        res.notes = "mode2_mt_oom";
        return res;
    }
#if defined(__linux__)
    if (pinned_ok.load(std::memory_order_relaxed) != threads) {
        res.status = "error";
        res.verified = 0;
        res.notes = "placement=" + placement + ";pin_failed=" +
                    std::to_string(threads - pinned_ok.load(std::memory_order_relaxed)) + "/" +
                    std::to_string(threads);
        return res;
    }
#endif

    const LatencyStats est = compute_stats(std::move(enc_wall));
    const LatencyStats dst = compute_stats(std::move(dec_wall));

    uint64_t agg_src = 0u, agg_rep = 0u, agg_rec = 0u, agg_extra = 0u;
    for (int t = 0; t < threads; ++t) {
        agg_src += worker_src[static_cast<size_t>(t)];
        agg_rep += worker_rep[static_cast<size_t>(t)];
        agg_rec += worker_rec[static_cast<size_t>(t)];
        agg_extra += worker_extra_flush[static_cast<size_t>(t)];
    }
    const uint64_t agg_payload = agg_src * static_cast<uint64_t>(S);
    const uint64_t agg_pkts = agg_src + agg_rep;

    res.status = "ok";
    res.num_source_pkts = agg_src;
    res.num_repair_pkts = agg_rep;
    res.recovered_pkts = agg_rec;
    res.per_worker_source_pkts = worker_src[0];
    res.per_worker_repair_pkts = static_cast<uint32_t>(agg_rep / static_cast<uint64_t>(threads));
    res.per_worker_recovered_pkts = worker_rec[0];
    res.encode_mpps = (est.p50_us > 0.0) ? (static_cast<double>(agg_pkts) / est.p50_us) : 0.0;
    res.encode_gbps = payload_gbps(agg_payload, est.p50_us);
    res.decode_total_us = dst.p50_us;
    res.decode_gbps = payload_gbps(agg_payload, dst.p50_us);
    res.samples = dst.samples;
    res.verified = 1;
    res.notes = "placement=" + placement + ";cpus=" + format_cpu_list(pinned_cpus);
    if (agg_extra > 0u) {
        res.notes += ";agg_extra_flush=" + std::to_string(agg_extra);
    }
    return res;
}

// ============================================================================
// Suite 6: File-Over-Time Streaming Delivery & Progressive "CauchyCaterpillar"
//   6A. Mode 1 File Setup Time (Bulk encode_block vs Online add_source_packet)
//   6B. Mode 1 Per-Symbol Repair Generation Ceiling (Tier 1 / 2 / 3 / 1B coord)
//   6C. Mode 1 Real-World Loss Patterns (1%, 5%, 20% burst, 50%, 99%, 100% @ 1B)
//   6D. Mode 2 Progressive Streaming Breakdown (add_source_packet + emit_repair
//       p50/p99/p99.9, uniform, staggered mid-burst first-recovery causal latency,
//       and contiguous bursts E = 16, 32, 128, 256, 1024)
// ============================================================================

struct StreamM1SetupResult {
    std::string isa;
    int threads = 1;
    uint32_t K = 0u;
    uint32_t S = 0u;
    uint64_t file_bytes = 0u;
    double reset_p50_us = 0.0;
    double bulk_p50_us = 0.0;
    double bulk_p99_us = 0.0;
    double bulk_gbps = 0.0;
    double prog_add_p50_us = 0.0;
    double prog_add_p99_us = 0.0;
    double prog_add_p999_us = 0.0;
    double prog_post_last_p50_us = 0.0;
    double prog_post_last_p99_us = 0.0;
    double prog_total_p50_us = 0.0;
    double prog_total_gbps = 0.0;
    int verified = 0;
};

StreamM1SetupResult bench_stream_m1_setup(IsaLevel isa,
                                          int threads,
                                          uint32_t K,
                                          uint32_t S,
                                          const TimingBudget& budget,
                                          const std::vector<int>& phys_cpus) noexcept {
    StreamM1SetupResult r{};
    r.isa = isa_slug(isa);
    r.threads = threads;
    r.K = K;
    r.S = S;
    r.file_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);

    const uint32_t nt = static_cast<uint32_t>(std::max(1, threads));
    pin_thread_to_cpus(phys_cpus, static_cast<size_t>(nt));
    std::unique_ptr<ThreadPool> pool;
    ParallelForFn pfn{};
    if (nt > 1u) {
        pool.reset(new ThreadPool(nt, AffinityPolicy::PhysicalFirst));
        pfn = pool->parallel_for_fn();
    }
    const int caller_cpu =
        (pool && !pool->assigned_cpus().empty()) ? pool->assigned_cpus()[0] : phys_cpus[0];
    pin_thread_to_cpu(caller_cpu);
    struct AffinityRestore {
        const std::vector<int>& cpus;
        ~AffinityRestore() noexcept { pin_thread_to_cpus(cpus, cpus.size()); }
    } restore_guard{phys_cpus};

    size_t msg_size = 0u;
    AlignedBuf src_buf;
    if (!checked_mul_size(K, S, msg_size) || !src_buf.allocate(msg_size)) {
        r.verified = 0;
        return r;
    }
    fill_deterministic_bytes(src_buf.data(), msg_size, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S ^ 0x5E70BULL);
    std::vector<const uint8_t*> ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;

    FountainConfig cfg{};
    cfg.single_emit_cache_rows = 0u;
    const size_t rep_bytes = FountainEncoder::repair_wire_bytes_for_index(S, K, 0u);
    const size_t ws_req = FountainEncoder::required_workspace_bytes(K, S, cfg);
    const size_t sc_req = FountainEncoder::required_emit_scratch_bytes(K, S, 1u);
    Workspace ws;
    Workspace sc;
    AlignedBuf rep_ref;
    AlignedBuf rep_out;
    if (ws_req == 0u || sc_req == 0u ||
        !ws.reserve(ws_req) || !sc.reserve(sc_req) ||
        !rep_ref.allocate(rep_bytes) || !rep_out.allocate(rep_bytes)) {
        r.verified = 0;
        return r;
    }
    FountainEncoder enc;

    // Reset time
    TimingBudget sb = budget;
    sb.max_samples = std::min(budget.max_samples, 31);
    const LatencyStats rst = run_timed([&]() noexcept {
        ws.reset();
        if (!is_ok(enc.reset(K, S, ws, cfg))) std::abort();
    }, sb);
    r.reset_p50_us = rst.p50_us;

    // Calibration reference repair 0
    ws.reset();
    if (!is_ok(enc.reset(K, S, ws, cfg))) std::abort();
    if (!is_ok(enc.encode_block(ptrs.data(), pfn))) std::abort();
    if (!is_ok(enc.emit_repair(0u, rep_ref.data(), sc))) std::abort();

    // Bulk encode_block setup time (verified via repair 0 outside timer on every sample!)
    const LatencyStats bst = run_timed_verified(
        [&]() noexcept { std::memset(rep_out.data(), 0xCC, rep_bytes); },
        [&]() noexcept {
            if (!is_ok(enc.encode_block(ptrs.data(), pfn))) std::abort();
            do_not_optimize_ptr(ptrs[0]);
        },
        [&]() noexcept {
            if (!is_ok(enc.emit_repair(0u, rep_out.data(), sc))) std::abort();
            verify_memcmp_or_abort(rep_ref.data(), rep_out.data(), rep_bytes, "stream_m1_bulk_setup");
        },
        budget);
    r.bulk_p50_us = bst.p50_us;
    r.bulk_p99_us = bst.p99_us;
    r.bulk_gbps = payload_gbps(r.file_bytes, bst.p50_us);

    // Progressive online add_source_packet + finalize_source (1-core streaming ingestion)
    if (nt == 1u) {
        const int n_iter = (budget.max_samples <= 10)
                               ? 3
                               : ((K >= 16384u && S >= 65536u) ? 3 : 15);
        std::vector<double> add_samples;
        add_samples.reserve(static_cast<size_t>(K));
        std::vector<double> post_samples;
        std::vector<double> tot_samples;
        post_samples.reserve(static_cast<size_t>(n_iter));
        tot_samples.reserve(static_cast<size_t>(n_iter));

        for (int it = -1; it < n_iter; ++it) {
            std::memset(rep_out.data(), 0xCC, rep_bytes);
            ws.reset();
            if (!is_ok(enc.reset(K, S, ws, cfg))) std::abort();
            const bool collect_per_pkt = (it == 0);
            const auto t_all0 = Clock::now();
            for (uint32_t i = 0u; i + 1u < K; ++i) {
                if (collect_per_pkt) {
                    const auto p0 = Clock::now();
                    if (!is_ok(enc.add_source_packet(i, ptrs[i]))) std::abort();
                    const auto p1 = Clock::now();
                    add_samples.push_back(elapsed_us(p0, p1));
                } else {
                    if (!is_ok(enc.add_source_packet(i, ptrs[i]))) std::abort();
                }
            }
            const auto t_last0 = Clock::now();
            if (!is_ok(enc.add_source_packet(K - 1u, ptrs[K - 1u]))) std::abort();
            const auto t_add_end = Clock::now();
            if (collect_per_pkt) add_samples.push_back(elapsed_us(t_last0, t_add_end));
            if (!is_ok(enc.finalize_source())) std::abort();
            if (!is_ok(enc.emit_repair(0u, rep_out.data(), sc))) std::abort();
            const auto t_last1 = Clock::now();
            do_not_optimize_ptr(rep_out.data());
            verify_memcmp_or_abort(rep_ref.data(), rep_out.data(), rep_bytes, "stream_m1_prog_setup");
            if (it >= 0) {
                post_samples.push_back(elapsed_us(t_last0, t_last1));
                if (!collect_per_pkt) tot_samples.push_back(elapsed_us(t_all0, t_last1));
            }
        }
        if (tot_samples.empty()) tot_samples.push_back(bst.p50_us);
        const LatencyStats ast = compute_stats(std::move(add_samples));
        const LatencyStats pst = compute_stats(std::move(post_samples));
        const LatencyStats tst = compute_stats(std::move(tot_samples));
        r.prog_add_p50_us = ast.p50_us;
        r.prog_add_p99_us = ast.p99_us;
        r.prog_add_p999_us = ast.p999_us;
        r.prog_post_last_p50_us = pst.p50_us;
        r.prog_post_last_p99_us = pst.p99_us;
        r.prog_total_p50_us = tst.p50_us;
        r.prog_total_gbps = payload_gbps(r.file_bytes, tst.p50_us);
    }

    r.verified = 1;
    return r;
}

struct StreamM1RepairGenResult {
    std::string isa;
    uint32_t K = 0u;
    uint32_t S = 0u;
    std::string tier_label;
    uint32_t start_coord = 0u;
    std::string tier;
    uint32_t batch_count = 0u;
    uint32_t fresh_count = 0u;
    double seq_single_us_per_sym = 0.0;
    double seq_single_mpps = 0.0;
    double seq_single_gbps = 0.0;
    double seq_batch_us_per_sym = 0.0;
    double seq_batch_mpps = 0.0;
    double seq_batch_gbps = 0.0;
    double rand_single_us_per_sym = 0.0;
    double rand_single_mpps = 0.0;
    double rand_single_gbps = 0.0;
    int verified = 0;
};

StreamM1RepairGenResult bench_stream_m1_repair_gen(IsaLevel isa,
                                                   uint32_t K,
                                                   uint32_t S,
                                                   const std::string& tier_label,
                                                   uint32_t target_coord,
                                                   const TimingBudget& budget,
                                                   int cpu0,
                                                   bool strict_pin = false) noexcept {
    if (!pin_thread_to_cpu(cpu0) && strict_pin) {
        std::fprintf(stderr, "[FATAL] Failed to pin thread to CPU %d\n", cpu0);
        std::exit(1);
    }
    StreamM1RepairGenResult r{};
    r.isa = isa_slug(isa);
    r.K = K;
    r.S = S;
    r.tier_label = tier_label;

    const uint32_t T = next_pow2(K);
    uint32_t log_t = 0u;
    while ((uint32_t{1u} << log_t) < T) ++log_t;
    const bool is_tier1 = (target_coord < 256u);
    const bool is_tier3 = (target_coord >= 65536u);

    // Advancing fresh window bounds inside the target tier/epoch:
    // - Tier 1 (K=64, [64..255]): batch_n=64, fresh_n=192 (3 blocks of 64; Path C, no leaf cache).
    // - Tier 2/3: batch_n=256, fresh_n=4096 (16 leaves) for S=1408B, 1024 (4 leaves) for S=64KiB.
    //   Reserve the final leaf [win_hi - 256, win_hi) strictly for epoch warming/eviction and
    //   leave 1 leaf [win_lo, win_lo + 256) ahead of stream_lo so stream_lo - 1 stays in-epoch.
    const uint32_t batch_n = is_tier1 ? std::min<uint32_t>(T, 256u - target_coord) : 256u;
    const uint32_t fresh_n = is_tier1 ? (256u - target_coord)
                                      : ((S >= 65536u) ? 1024u : 4096u);
    const uint32_t win_lo = is_tier1
                                ? target_coord
                                : (is_tier3 ? ((target_coord >> 16u) << 16u)
                                            : std::max<uint32_t>(T, 256u));
    const uint32_t win_hi = is_tier1 ? 256u : (is_tier3 ? (win_lo + 65536u) : 65536u);
    const uint32_t warm_coord = is_tier1 ? 240u : (win_hi - batch_n);
    const uint32_t stream_lo = is_tier1 ? win_lo : (win_lo + batch_n);
    const uint32_t stream_hi = is_tier1 ? win_hi : warm_coord;
    const uint32_t init_start = (!is_tier1 && target_coord >= stream_lo &&
                                 target_coord + fresh_n <= stream_hi)
                                    ? target_coord
                                    : stream_lo;
    if (fresh_n == 0u || (fresh_n % batch_n) != 0u || init_start < T ||
        init_start + fresh_n > stream_hi) {
        std::abort();
    }
    const Tier target_tier = FountainEncoder::packet_tier(K, K + (init_start - T));
    r.start_coord = init_start;
    r.tier = tier_name(target_tier);
    r.batch_count = batch_n;
    r.fresh_count = fresh_n;

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);
    AlignedBuf src_buf(msg_bytes);
    fill_deterministic_bytes(src_buf.data(), msg_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S ^ 0x524550ULL);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) src_ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;

    FountainConfig cfg{};
    cfg.single_emit_cache_rows = 16u;
    FountainConfig ref_cfg{};
    ref_cfg.single_emit_cache_rows = 0u;

    Workspace ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
    Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
    Workspace ref_ws(FountainEncoder::required_workspace_bytes(K, S, ref_cfg));
    Workspace ref_sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));

    FountainEncoder enc;
    FountainEncoder ref_enc;
    if (!is_ok(enc.reset(K, S, ws, cfg)) || !is_ok(enc.encode_block(src_ptrs.data()))) {
        std::abort();
    }
    if (!is_ok(ref_enc.reset(K, S, ref_ws, ref_cfg)) || !is_ok(ref_enc.encode_block(src_ptrs.data()))) {
        std::abort();
    }

    const uint64_t fresh_out_bytes =
        static_cast<uint64_t>(fresh_n) * static_cast<uint64_t>(max_rep_bytes);
    AlignedBuf exp_buf(fresh_out_bytes);
    AlignedBuf out_buf(fresh_out_bytes);
    AlignedBuf warm_buf(static_cast<uint64_t>(batch_n) * static_cast<uint64_t>(max_rep_bytes));
    AlignedBuf evict_pkt(max_rep_bytes);
    std::vector<uint8_t*> exp_ptrs(fresh_n);
    std::vector<uint8_t*> out_ptrs(fresh_n);
    std::vector<uint8_t*> warm_ptrs(batch_n);
    std::vector<size_t> fresh_lens(fresh_n);
    for (uint32_t i = 0u; i < fresh_n; ++i) {
        exp_ptrs[i] = exp_buf.data() + static_cast<size_t>(i) * max_rep_bytes;
        out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * max_rep_bytes;
        fresh_lens[i] = FountainEncoder::repair_wire_bytes_for_index(S, K, (init_start + i) - T);
    }
    for (uint32_t i = 0u; i < batch_n; ++i) {
        warm_ptrs[i] = warm_buf.data() + static_cast<size_t>(i) * max_rep_bytes;
    }

    auto fill_ref_window = [&](uint32_t win_start) noexcept {
        ref_sc.reset();
        for (uint32_t off = 0u; off < fresh_n; off += batch_n) {
            if (!is_ok(ref_enc.emit_repair_batch((win_start + off) - T, batch_n,
                                                 exp_ptrs.data() + off, ref_sc))) {
                std::abort();
            }
        }
    };

    AlignedBuf spot_pkt(max_rep_bytes);
    auto verify_uncached_all_leaves = [&](uint32_t win_start,
                                          const uint8_t* actual_buf,
                                          const char* ctx) noexcept {
        // Independently cross-check boundary and interior rows of EVERY actual leaf
        // (leaf_sz = min(256, T): 64 rows at K=64, 256 rows at K>=256) against uncached
        // ref_enc.emit_repair (single_emit_cache_rows == 0, bypassing batch/DFS).
        const uint32_t leaf_sz = std::min<uint32_t>(256u, T);
        const uint32_t d_small[4] = {0u, leaf_sz / 3u, (2u * leaf_sz) / 3u, leaf_sz - 1u};
        const uint32_t d_large[3] = {0u, leaf_sz >> 1u, leaf_sz - 1u};
        const uint32_t* deltas = (S >= 65536u) ? d_large : d_small;
        const uint32_t nd = (S >= 65536u) ? 3u : 4u;
        for (uint32_t off = 0u; off < fresh_n; off += leaf_sz) {
            for (uint32_t di = 0u; di < nd; ++di) {
                const uint32_t idx = off + deltas[di];
                ref_sc.reset();
                if (!is_ok(ref_enc.emit_repair((win_start + idx) - T,
                                               spot_pkt.data(), ref_sc))) {
                    std::abort();
                }
                verify_memcmp_or_abort(spot_pkt.data(),
                                       actual_buf + static_cast<size_t>(idx) * max_rep_bytes,
                                       fresh_lens[idx], ctx);
            }
        }
    };

    // Differential cross-check of ref_enc.emit_repair_batch against uncached ref_enc.emit_repair
    // across interior & boundary rows of EVERY leaf of init_start before timing begins.
    fill_ref_window(init_start);
    verify_uncached_all_leaves(init_start, exp_buf.data(), "stream_m1_ref_uncached_init");

    // Warm target epoch ONCE before timing on a reserved leaf disjoint from [stream_lo, stream_hi).
    if (!is_tier1) {
        sc.reset();
        if (!is_ok(enc.emit_repair_batch(warm_coord - T, batch_n, warm_ptrs.data(), sc))) {
            std::abort();
        }
    }

    // 1. Advancing fresh consecutive emit_repair_batch() in batch_n chunks (0 cross-window leaf hits!)
    uint32_t batch_next_start = init_start;
    uint32_t batch_cur_start = init_start;
    uint32_t batch_prev_last_leaf = warm_coord;
    const LatencyStats bst = run_timed_verified(
        [&]() noexcept {
            batch_cur_start = batch_next_start;
            if (!is_tier1) {
                if (batch_cur_start == batch_prev_last_leaf) std::abort();
                batch_next_start = batch_cur_start + fresh_n;
                if (batch_next_start + fresh_n > stream_hi) {
                    batch_next_start = stream_lo;
                }
            }
            std::memset(out_buf.data(), 0xCC, fresh_out_bytes);
            sc.reset();
        },
        [&]() noexcept {
            for (uint32_t off = 0u; off < fresh_n; off += batch_n) {
                if (!is_ok(enc.emit_repair_batch((batch_cur_start + off) - T, batch_n,
                                                 out_ptrs.data() + off, sc))) {
                    std::abort();
                }
            }
            do_not_optimize_ptr(out_buf.data());
        },
        [&]() noexcept {
            if (!is_tier1) {
                batch_prev_last_leaf = batch_cur_start + fresh_n - batch_n;
            }
            fill_ref_window(batch_cur_start);
            verify_repairs_or_abort(exp_buf.data(), out_buf.data(), fresh_n, max_rep_bytes,
                                    fresh_lens, "stream_m1_seq_batch");
        },
        budget);
    verify_uncached_all_leaves(batch_cur_start, out_buf.data(), "stream_m1_seq_batch_uncached");

    // 2. Advancing fresh consecutive single-packet emit_repair() (1 call/pkt — showcasing #825!)
    if (!is_tier1) {
        sc.reset();
        if (!is_ok(enc.emit_repair_batch(warm_coord - T, batch_n, warm_ptrs.data(), sc))) {
            std::abort();
        }
    }
    uint32_t single_next_start = init_start;
    uint32_t single_cur_start = init_start;
    uint32_t single_prev_end = 0u;
    const LatencyStats sst = run_timed_verified(
        [&]() noexcept {
            single_cur_start = single_next_start;
            std::memset(out_buf.data(), 0xCC, fresh_out_bytes);
            sc.reset();
            if (is_tier1) {
                // Evict 16-row cache_plane_ to [240..255] so coord 64 misses on every sample.
                if (!is_ok(enc.emit_repair(warm_coord - T, evict_pkt.data(), sc))) std::abort();
            } else {
                single_next_start = single_cur_start + fresh_n;
                if (single_next_start + fresh_n > stream_hi) {
                    single_next_start = stream_lo;
                }
                if (single_prev_end != single_cur_start) {
                    // Init or wraparound: prime strictly preceding packet (single_cur_start - 1)
                    // so cache_end == single_cur_start while NEITHER dfs_dual_ NOR cache_plane_
                    // holds any packet of [single_cur_start, single_cur_start + fresh_n).
                    if (!is_ok(enc.emit_repair((single_cur_start - 1u) - T,
                                               evict_pkt.data(), sc))) {
                        std::abort();
                    }
                }
            }
            sc.reset();
        },
        [&]() noexcept {
            for (uint32_t i = 0u; i < fresh_n; ++i) {
                if (!is_ok(enc.emit_repair((single_cur_start + i) - T, out_ptrs[i], sc))) {
                    std::abort();
                }
            }
            do_not_optimize_ptr(out_buf.data());
        },
        [&]() noexcept {
            single_prev_end = single_cur_start + fresh_n;
            fill_ref_window(single_cur_start);
            verify_repairs_or_abort(exp_buf.data(), out_buf.data(), fresh_n, max_rep_bytes,
                                    fresh_lens, "stream_m1_seq_single");
        },
        budget);
    verify_uncached_all_leaves(single_cur_start, out_buf.data(), "stream_m1_seq_single_uncached");

    // 3. Isolated scattered random single-packet emit_repair() (0 cache_plane_ & 0 dfs_dual_ hits!)
    //    Uses shared tier-aligned generator (common_traces.hpp, B7 / P1-4) matching Wirehair & RaptorQ.
    const uint32_t rand_n = (S >= 65536u) ? 16u : 64u;
    const std::vector<uint32_t> rand_coords =
        serval_bench::generate_mode1_tier_random_repair_ids(K, target_coord, rand_n, S);
    if (rand_coords.size() != rand_n) std::abort();
    if (is_tier1) {
        for (uint32_t j = 0u; j < rand_n; ++j) {
            const uint32_t c = rand_coords[j];
            const uint32_t cp = rand_coords[(j + rand_n - 1u) % rand_n];
            if (c < 64u || c >= warm_coord || (c & 15u) == 0u ||
                (c >> 6u) == (cp >> 6u) || (c >> 4u) == (cp >> 4u) ||
                FountainEncoder::packet_tier(K, K + (c - T)) != target_tier) {
                std::abort();
            }
            for (uint32_t k = 0u; k < j; ++k) {
                if (rand_coords[k] == c) std::abort();
            }
        }
    } else {
        for (uint32_t j = 0u; j < rand_n; ++j) {
            const uint32_t c = rand_coords[j];
            const uint32_t cp = rand_coords[(j + rand_n - 1u) % rand_n];
            if (c < win_lo || c >= warm_coord || (c & 15u) == 0u ||
                (c >> log_t) == (cp >> log_t) ||
                FountainEncoder::packet_tier(K, K + (c - T)) != target_tier) {
                std::abort();
            }
            for (uint32_t k = 0u; k < j; ++k) {
                if ((rand_coords[k] >> 8u) == (c >> 8u)) std::abort();
            }
        }
    }

    const size_t rand_out_bytes = static_cast<size_t>(rand_n) * max_rep_bytes;
    AlignedBuf rand_exp_buf(rand_out_bytes);
    AlignedBuf rand_out_buf(rand_out_bytes);
    std::vector<uint8_t*> rand_exp_ptrs(rand_n);
    std::vector<uint8_t*> rand_out_ptrs(rand_n);
    std::vector<size_t> rand_lens(rand_n);
    for (uint32_t j = 0u; j < rand_n; ++j) {
        rand_exp_ptrs[j] = rand_exp_buf.data() + static_cast<size_t>(j) * max_rep_bytes;
        rand_out_ptrs[j] = rand_out_buf.data() + static_cast<size_t>(j) * max_rep_bytes;
        rand_lens[j] = FountainEncoder::repair_wire_bytes_for_index(S, K, rand_coords[j] - T);
        ref_sc.reset();
        if (!is_ok(ref_enc.emit_repair(rand_coords[j] - T, rand_exp_ptrs[j], ref_sc))) {
            std::abort();
        }
    }

    // Reset encoder cleanly before rand_single so dfs_valid_ == false and cache_valid_ == false
    // (guarantees zero stale DFS hits even on K=64 Tier 2 / low Tier 3 where Path-C batch eviction
    // would not overwrite dfs_dual_). On eligible Tier-3 epochs (all Tier-3 rows except K=64
    // epoch 2, where should_use_epoch_rebase is false and epoch_dual_ remains invalid), warm
    // epoch_dual_ strictly via Step 2 + Step 4 on the disjoint reserved warm_coord leaf without
    // ever setting dfs_valid_ = true.
    ws.reset();
    if (!is_ok(enc.reset(K, S, ws, cfg)) || !is_ok(enc.encode_block(src_ptrs.data()))) {
        std::abort();
    }
    if (is_tier3) {
        for (uint32_t w = 0u; w < 16u; ++w) {
            sc.reset();
            if (!is_ok(enc.emit_repair((warm_coord + 1u) - T, evict_pkt.data(), sc))) {
                std::abort();
            }
        }
        sc.reset();
        if (!is_ok(enc.emit_repair((warm_coord + 17u) - T, evict_pkt.data(), sc))) {
            std::abort();
        }
    } else {
        sc.reset();
        if (!is_ok(enc.emit_repair((warm_coord + 1u) - T, evict_pkt.data(), sc))) {
            std::abort();
        }
    }

    const LatencyStats rst = run_timed_verified(
        [&]() noexcept {
            std::memset(rand_out_buf.data(), 0xCC, rand_out_bytes);
            sc.reset();
        },
        [&]() noexcept {
            for (uint32_t j = 0u; j < rand_n; ++j) {
                if (!is_ok(enc.emit_repair(rand_coords[j] - T, rand_out_ptrs[j], sc))) {
                    std::abort();
                }
            }
            do_not_optimize_ptr(rand_out_buf.data());
        },
        [&]() noexcept {
            verify_repairs_or_abort(rand_exp_buf.data(), rand_out_buf.data(), rand_n, max_rep_bytes,
                                    rand_lens, "stream_m1_rand_single");
        },
        budget);

    const uint64_t fresh_payload = static_cast<uint64_t>(fresh_n) * S;
    const uint64_t rand_payload = static_cast<uint64_t>(rand_n) * S;
    r.seq_single_us_per_sym = sst.p50_us / static_cast<double>(fresh_n);
    r.seq_single_mpps = (sst.p50_us > 0.0) ? (static_cast<double>(fresh_n) / sst.p50_us) : 0.0;
    r.seq_single_gbps = payload_gbps(fresh_payload, sst.p50_us);
    r.seq_batch_us_per_sym = bst.p50_us / static_cast<double>(fresh_n);
    r.seq_batch_mpps = (bst.p50_us > 0.0) ? (static_cast<double>(fresh_n) / bst.p50_us) : 0.0;
    r.seq_batch_gbps = payload_gbps(fresh_payload, bst.p50_us);
    r.rand_single_us_per_sym = rst.p50_us / static_cast<double>(rand_n);
    r.rand_single_mpps = (rst.p50_us > 0.0) ? (static_cast<double>(rand_n) / rst.p50_us) : 0.0;
    r.rand_single_gbps = payload_gbps(rand_payload, rst.p50_us);
    r.verified = 1;
    return r;
}

struct StreamM1RecoveryResult {
    std::string isa;
    uint32_t K = 0u;
    uint32_t S = 0u;
    std::string pattern;
    uint32_t e0 = 0u;
    uint32_t max_coord = 0u;
    std::string tier;
    std::string regime;
    double dec_p50_us = 0.0;
    double dec_p99_us = 0.0;
    double dec_gbps = 0.0;
    int verified = 0;
};

StreamM1RecoveryResult bench_stream_m1_recovery(IsaLevel isa,
                                                uint32_t K,
                                                uint32_t S,
                                                const std::string& pattern,
                                                const std::vector<uint32_t>& recv_ids,
                                                const TimingBudget& budget,
                                                int cpu0) noexcept {
    pin_thread_to_cpu(cpu0);
    StreamM1RecoveryResult r{};
    r.isa = isa_slug(isa);
    r.K = K;
    r.S = S;
    r.pattern = pattern;

    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);
    AlignedBuf src_buf(msg_bytes);
    AlignedBuf rec_buf(msg_bytes);
    fill_deterministic_bytes(src_buf.data(), msg_bytes, kSeedPayloadBase,
                             (static_cast<uint64_t>(K) << 20) ^ S ^ 0x524543ULL);

    std::vector<const uint8_t*> src_ptrs(K);
    std::vector<uint8_t*> rec_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        src_ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;
        rec_ptrs[i] = rec_buf.data() + static_cast<size_t>(i) * S;
    }

    std::vector<uint32_t> trace_rep_ids;
    trace_rep_ids.reserve(K);
    for (uint32_t id : recv_ids) {
        if (id >= K) trace_rep_ids.push_back(id);
    }
    r.e0 = static_cast<uint32_t>(trace_rep_ids.size());
    r.max_coord = trace_rep_ids.empty()
                      ? (K - 1u)
                      : FountainEncoder::packet_id_to_coord(K, trace_rep_ids.back());

    FountainConfig cfg{};
    Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
    Workspace enc_sc(std::max(
        FountainEncoder::required_emit_scratch_bytes(K, S, 1u),
        FountainEncoder::required_emit_set_scratch_bytes(K, S, r.e0, 1u)));
    Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, 1u));
    AlignedBuf rep_buf(static_cast<uint64_t>(std::max<size_t>(1u, trace_rep_ids.size())) *
                       static_cast<uint64_t>(max_rep_bytes));

    Mode1TraceEmitter emitter;
    if (!emitter.init(K, S, cfg, trace_rep_ids, rep_buf.data(), max_rep_bytes, false)) std::abort();
    FountainEncoder enc;
    FountainDecoder dec;
    if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();
    if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();
    emitter.emit(enc, enc_sc, ParallelForFn{});

    const size_t* rep_lens = emitter.rep_lens();
    std::vector<const uint8_t*> pkt_ptrs(K);
    std::vector<size_t> pkt_lens(K);
    size_t rc = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        const uint32_t id = recv_ids[i];
        if (id < K) {
            pkt_ptrs[i] = src_ptrs[id];
            pkt_lens[i] = S;
        } else {
            pkt_ptrs[i] = rep_buf.data() + rc * max_rep_bytes;
            pkt_lens[i] = rep_lens[rc];
            ++rc;
        }
    }

    const LatencyStats dst = run_timed_verified(
        [&]() noexcept { std::memset(rec_buf.data(), 0xA5, msg_bytes); },
        [&]() noexcept {
            dec_ws.reset();
            if (!is_ok(dec.decode_block(K, S, recv_ids.data(), pkt_ptrs.data(), pkt_lens.data(),
                                        K, rec_ptrs.data(), dec_ws, {}, cfg))) {
                std::abort();
            }
            do_not_optimize_ptr(rec_buf.data());
        },
        [&]() noexcept {
            verify_memcmp_or_abort(src_buf.data(), rec_buf.data(), msg_bytes, "stream_m1_rec_check");
        },
        budget);

    r.tier = tier_name(dec.last_stats().active_tier);
    r.regime = fountain_regime_name(dec.last_stats().regime);
    r.dec_p50_us = dst.p50_us;
    r.dec_p99_us = dst.p99_us;
    r.dec_gbps = payload_gbps(msg_bytes, dst.p50_us);
    r.verified = 1;
    return r;
}

struct StreamM2ProgressiveResult {
    std::string isa;
    uint32_t W = 0u;
    uint32_t S = 0u;
    double repair_rate_pct = 0.0;
    double reset_p50_us = 0.0;
    double add_src_p50_us = 0.0;
    double add_src_p99_us = 0.0;
    double add_src_p999_us = 0.0;
    double add_src_gbps = 0.0;
    double emit_rep_p50_us = 0.0;
    double emit_rep_p99_us = 0.0;
    double emit_rep_p999_us = 0.0;
    double emit_rep_mpps = 0.0;
    double emit_rep_gbps = 0.0;
    double uniform_dec_gbps = 0.0;
    uint32_t staggered_e = 0u;
    double staggered_first_rec_p50_us = 0.0;
    double staggered_first_rec_p99_us = 0.0;
    double staggered_dec_gbps = 0.0;
    // Matched E=1 single-hole causal recovery latency (B5 / Gap 3)
    double e1_first_rec_p50_us = 0.0;
    double e1_first_rec_p99_us = 0.0;
    std::string output_copy_mode = "copy_staged";
    int verified = 0;
};

StreamM2ProgressiveResult bench_stream_m2_progressive(IsaLevel isa,
                                                      uint32_t W,
                                                      uint32_t S,
                                                      double repair_rate,
                                                      bool quick,
                                                      const TimingBudget& budget,
                                                      int cpu0,
                                                      bool copy_recovered = true) noexcept {
    pin_thread_to_cpu_checked(cpu0);
    StreamM2ProgressiveResult res{};
    res.isa = isa_slug(isa);
    res.W = W;
    res.S = S;
    res.repair_rate_pct = repair_rate * 100.0;
    res.output_copy_mode = copy_recovered ? "copy_staged" : "ptr_only";

    StreamConfig cfg{};
    cfg.window_size = W;
    cfg.packet_bytes = S;
    cfg.parity_field = StreamParityField::GF16;
    cfg.chunk_schedule = kDefaultStreamChunkSchedule;
    const size_t rep_wire = stream_repair_wire_bytes(S, cfg.parity_field);
    const size_t pkt_stride = align_up(S, kCacheLineBytes);

    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_sc(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_sc(StreamDecoder::required_scratch_bytes(cfg));
    StreamEncoder enc;
    StreamDecoder dec;
    AlignedBuf rep_tmp(rep_wire);

    // 1. Zero-buffering reset() latency
    TimingBudget sb = budget;
    sb.max_samples = std::min(budget.max_samples, 51);
    res.reset_p50_us = run_timed([&]() noexcept {
        enc_ws.reset();
        if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
    }, sb).p50_us;

    // 2. Per-packet add_source_packet ingestion (p50/p99/p99.9 capturing chunk IFFT spikes + GB/s)
    const uint32_t n_ing = quick ? std::min<uint32_t>(std::max<uint32_t>(2u * W, 512u), 2048u)
                                 : std::max<uint32_t>(2u * W, 2048u);
    AlignedBuf ing_buf(static_cast<size_t>(n_ing) * pkt_stride);
    const uint64_t ing_seed = mix_seed(kSeedPayloadBase, S, mix_seed(W, 0xA115u, 0u));
    for (uint32_t i = 0u; i < n_ing; ++i) {
        fill_deterministic_bytes(ing_buf.data() + static_cast<size_t>(i) * pkt_stride, S, ing_seed, i);
    }
    auto ing_ptr = [&](uint32_t seq) -> const uint8_t* {
        return ing_buf.data() + static_cast<size_t>(seq) * pkt_stride;
    };

    // Reference final repair after ingesting all n_ing source packets
    AlignedBuf ing_ref_rep(rep_wire);
    enc_ws.reset();
    if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
    for (uint32_t s = 0u; s < n_ing; ++s) {
        if (!is_ok(enc.add_source_packet(s, ing_ptr(s)))) std::abort();
    }
    RepairHeader dummy_h{};
    if (!is_ok(enc.emit_repair(ing_ref_rep.data(), &dummy_h, enc_sc))) std::abort();

    // Sustained add_source_packet GB/s (no per-packet clock overhead, verified via trailing repair!)
    const LatencyStats add_tot_st = run_timed_verified(
        [&]() noexcept { std::memset(rep_tmp.data(), 0xCC, rep_wire); },
        [&]() noexcept {
            enc_ws.reset();
            if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
            for (uint32_t s = 0u; s < n_ing; ++s) {
                if (!is_ok(enc.add_source_packet(s, ing_ptr(s)))) std::abort();
            }
            do_not_optimize_ptr(ing_buf.data());
        },
        [&]() noexcept {
            RepairHeader h{};
            if (!is_ok(enc.emit_repair(rep_tmp.data(), &h, enc_sc))) std::abort();
            verify_memcmp_or_abort(ing_ref_rep.data(), rep_tmp.data(), rep_wire, "stream_m2_add_src");
        },
        budget);
    res.add_src_gbps = payload_gbps(static_cast<uint64_t>(n_ing) * S, add_tot_st.p50_us);

    // Per-packet steady-state add_source_packet distribution (s >= W captures chunk IFFT spikes!)
    {
        std::vector<double> add_samples;
        const uint32_t steady_start = (n_ing > W) ? W : 0u;
        add_samples.reserve(n_ing - steady_start);
        enc_ws.reset();
        if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
        for (uint32_t s = 0u; s < n_ing; ++s) {
            if (s >= steady_start) {
                const auto p0 = Clock::now();
                if (!is_ok(enc.add_source_packet(s, ing_ptr(s)))) std::abort();
                const auto p1 = Clock::now();
                add_samples.push_back(elapsed_us(p0, p1));
            } else {
                if (!is_ok(enc.add_source_packet(s, ing_ptr(s)))) std::abort();
            }
        }
        const LatencyStats ast = compute_stats(std::move(add_samples));
        res.add_src_p50_us = ast.p50_us;
        res.add_src_p99_us = ast.p99_us;
        res.add_src_p999_us = ast.p999_us;
    }

    // 3. Per-symbol emit_repair ceiling (p50/p99/p99.9 + sustained Mpps/GB/s at full window W!)
    {
        const uint32_t n_rep_burst = quick ? 32u : 128u;
        AlignedBuf rep_burst_ref(static_cast<size_t>(n_rep_burst) * rep_wire);
        AlignedBuf rep_burst_out(static_cast<size_t>(n_rep_burst) * rep_wire);
        enc_ws.reset();
        if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
        for (uint32_t s = 0u; s < W; ++s) {
            if (!is_ok(enc.add_source_packet(s, ing_ptr(s)))) std::abort();
        }
        for (uint32_t r = 0u; r < n_rep_burst; ++r) {
            RepairHeader h{};
            if (!is_ok(enc.emit_repair(rep_burst_ref.data() + static_cast<size_t>(r) * rep_wire,
                                       &h, enc_sc))) {
                std::abort();
            }
        }

        // Sustained emit_repair throughput ceiling on warm full-W window (0xCC poison + memcmp)
        const LatencyStats r_ceil = run_timed_verified(
            [&]() noexcept {
                enc_ws.reset();
                if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
                for (uint32_t s = 0u; s < W; ++s) {
                    if (!is_ok(enc.add_source_packet(s, ing_ptr(s)))) std::abort();
                }
                std::memset(rep_burst_out.data(), 0xCC, static_cast<size_t>(n_rep_burst) * rep_wire);
            },
            [&]() noexcept {
                for (uint32_t r = 0u; r < n_rep_burst; ++r) {
                    RepairHeader h{};
                    if (!is_ok(enc.emit_repair(
                            rep_burst_out.data() + static_cast<size_t>(r) * rep_wire, &h, enc_sc))) {
                        std::abort();
                    }
                }
                do_not_optimize_ptr(rep_burst_out.data());
            },
            [&]() noexcept {
                verify_memcmp_or_abort(rep_burst_ref.data(), rep_burst_out.data(),
                                       static_cast<size_t>(n_rep_burst) * rep_wire,
                                       "stream_m2_rep_ceiling");
            },
            budget);
        res.emit_rep_mpps = (r_ceil.p50_us > 0.0)
                                ? (static_cast<double>(n_rep_burst) / r_ceil.p50_us)
                                : 0.0;
        res.emit_rep_gbps = payload_gbps(static_cast<uint64_t>(n_rep_burst) * S, r_ceil.p50_us);

        // Per-symbol emit_repair p50/p99/p99.9 on steady-state sliding stream (s >= W)
        std::vector<double> r_samples;
        const uint32_t cad = m2_cadence(repair_rate);
        const uint32_t max_r_samples = quick ? 128u : 1024u;
        r_samples.reserve(max_r_samples);
        const auto rt0 = Clock::now();
        for (int pass = 0; pass < (quick ? 2 : 8); ++pass) {
            enc_ws.reset();
            if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
            for (uint32_t s = 0u; s < n_ing; ++s) {
                if (!is_ok(enc.add_source_packet(s, ing_ptr(s)))) std::abort();
                if (((s + 1u) % cad) == 0u) {
                    RepairHeader h{};
                    if (s + 1u >= W) {
                        const auto t0 = Clock::now();
                        if (!is_ok(enc.emit_repair(rep_tmp.data(), &h, enc_sc))) std::abort();
                        const auto t1 = Clock::now();
                        do_not_optimize_ptr(rep_tmp.data());
                        r_samples.push_back(elapsed_us(t0, t1));
                        if (r_samples.size() >= max_r_samples) break;
                    } else {
                        if (!is_ok(enc.emit_repair(rep_tmp.data(), &h, enc_sc))) std::abort();
                    }
                }
            }
            if (r_samples.size() >= max_r_samples) break;
            if (r_samples.size() >= 64u && elapsed_us(rt0, Clock::now()) >= 200000.0) break;
        }
        const LatencyStats rst = compute_stats(std::move(r_samples));
        res.emit_rep_p50_us = rst.p50_us;
        res.emit_rep_p99_us = rst.p99_us;
        res.emit_rep_p999_us = rst.p999_us;
    }

    // 4. Uniform drop sustained recovery GB/s (reusing bench_mode2_single without Cauchy)
    {
        const uint32_t udrop = (repair_rate >= 0.20) ? 15u : 5u;
        const Mode2BenchResult ur = bench_mode2_single(
            isa, W, S, repair_rate, Mode2LossKind::Uniform, udrop, quick, false, budget, cpu0, copy_recovered);
        if (ur.status != "ok" || ur.verified != 1) {
            res.uniform_dec_gbps = 0.0;
            res.verified = 0;
            return res;
        }
        res.uniform_dec_gbps = ur.decode_gbps;
    }

    // 5A. Matched E=1 single-hole causal recovery latency (shared common_traces.hpp, B5)
    {
        const Mode2SingleHoleTrace sh = generate_mode2_single_hole_trace(W);
        AlignedBuf sh_pay(static_cast<size_t>(sh.trace.num_source_pkts) * pkt_stride);
        const uint64_t sh_seed = mix_seed(kSeedPayloadBase, S, mix_seed(W, S, 0xE101ULL));
        for (uint32_t i = 0u; i < sh.trace.num_source_pkts; ++i) {
            fill_deterministic_bytes(sh_pay.data() + static_cast<size_t>(i) * pkt_stride, S, sh_seed, i);
        }
        auto sh_ptr = [&](uint32_t seq) -> const uint8_t* {
            return sh_pay.data() + static_cast<size_t>(seq) * pkt_stride;
        };

        // Pre-encode single-hole trigger repair
        RepairHeader trig_hdr{};
        AlignedBuf trig_rep(rep_wire);
        enc_ws.reset();
        if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
        for (uint32_t s = 0u; s < sh.trace.num_source_pkts; ++s) {
            if (!is_ok(enc.add_source_packet(s, sh_ptr(s)))) std::abort();
        }
        if (!is_ok(enc.emit_repair(trig_rep.data(), &trig_hdr, enc_sc))) std::abort();

        AlignedBuf rec_one(S);
        struct E1Ctx {
            uint32_t target_seq;
            uint8_t* dst;
            bool copy_recovered;
            bool got;
            Clock::time_point t_done;
        };
        auto on_e1 = [](void* raw, uint64_t seq, const uint8_t* data, size_t nb) noexcept {
            auto* c = static_cast<E1Ctx*>(raw);
            if (seq == c->target_seq && !c->got) {
                if (c->copy_recovered) {
                    std::memcpy(c->dst, data, nb);
                } else {
                    do_not_optimize_ptr(data);
                }
                c->got = true;
                c->t_done = Clock::now();
            }
        };

        std::vector<double> e1_samples;
        const int reps = quick ? 5 : (W >= 4096u ? 15 : 51);
        e1_samples.reserve(static_cast<size_t>(reps));
        for (int it = 0; it <= reps; ++it) {
            // P1-3: Always verify bit-exact bytes on untimed warmup (it == 0) even in ptr_only mode!
            const bool copy_this_iter = (it == 0) ? true : copy_recovered;
            E1Ctx ectx{sh.target_seq, rec_one.data(), copy_this_iter, false, Clock::time_point{}};
            dec_ws.reset();
            if (!is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback{on_e1, &ectx}))) std::abort();
            for (uint32_t s = 0u; s < sh.trace.num_source_pkts; ++s) {
                if (s == sh.target_seq) continue;
                if (!is_ok(dec.add_source_packet(s, sh_ptr(s), dec_sc))) std::abort();
            }
            if (copy_this_iter) std::memset(rec_one.data(), 0xA5, S);

            const auto r0 = Clock::now();
            if (!is_ok(dec.add_repair_packet(trig_hdr, trig_rep.data(), rep_wire, dec_sc))) std::abort();
            if (!ectx.got) std::abort();
            const double us = elapsed_us(r0, ectx.t_done);

            if (copy_this_iter) {
                verify_memcmp_or_abort(sh_ptr(sh.target_seq), rec_one.data(), S, "stream_m2_e1_memcmp");
            }
            if (it > 0) e1_samples.push_back(us);
        }
        const LatencyStats e1st = compute_stats(std::move(e1_samples));
        res.e1_first_rec_p50_us = e1st.p50_us;
        res.e1_first_rec_p99_us = e1st.p99_us;
    }

    // 5B. Matched staggered 3-burst mid-stream causal first-recovery latency + sustained GB/s (B5)
    {
        const Mode2ThreeBurstTrace tb = generate_mode2_three_burst_trace(W, repair_rate);
        const uint32_t e_st = tb.burst_e;
        res.staggered_e = e_st;
        uint32_t bstarts[3] = {tb.burst_starts[0], tb.burst_starts[1], tb.burst_starts[2]};
        Mode2Trace str = tb.trace;

        AlignedBuf spay(static_cast<size_t>(str.num_source_pkts) * pkt_stride);
        const uint64_t seed_b = mix_seed(kSeedPayloadBase, S, mix_seed(W, e_st, 0x57A9u));
        for (uint32_t i = 0u; i < str.num_source_pkts; ++i) {
            fill_deterministic_bytes(spay.data() + static_cast<size_t>(i) * pkt_stride, S, seed_b, i);
        }
        auto sptr = [&](uint32_t seq) -> const uint8_t* {
            return spay.data() + static_cast<size_t>(seq) * pkt_stride;
        };

        std::vector<RepairHeader> hdrs;
        std::vector<uint8_t> reps;
        hdrs.reserve(str.num_repair_pkts + 16u);
        reps.reserve(static_cast<size_t>(str.num_repair_pkts + 16u) * rep_wire);

        std::vector<uint32_t> drop_slot(str.num_source_pkts, UINT32_MAX);
        std::vector<uint32_t> dropped_seqs;
        dropped_seqs.reserve(str.dropped_source_pkts);
        for (uint32_t s = 0u; s < str.num_source_pkts; ++s) {
            if (str.source_dropped[s] != 0u) {
                drop_slot[s] = static_cast<uint32_t>(dropped_seqs.size());
                dropped_seqs.push_back(s);
            }
        }
        const size_t rec_stage_bytes = std::max<size_t>(1u, dropped_seqs.size()) * S;
        AlignedBuf rec_stage(rec_stage_bytes);

        // Pre-encode staggered stream
        enc_ws.reset();
        if (!is_ok(enc.reset(cfg, enc_ws))) std::abort();
        for (const auto& ev : str.events) {
            if (!ev.is_repair) {
                if (!is_ok(enc.add_source_packet(ev.seq, sptr(ev.seq)))) std::abort();
            } else {
                RepairHeader h{};
                if (!is_ok(enc.emit_repair(rep_tmp.data(), &h, enc_sc))) std::abort();
                hdrs.push_back(h);
                reps.insert(reps.end(), rep_tmp.data(), rep_tmp.data() + rep_wire);
            }
        }

        struct StagCtx {
            uint32_t nsrc;
            uint32_t S;
            uint32_t bstarts[3];
            uint32_t e_st;
            const std::vector<uint32_t>* drop_slot;
            uint8_t* rec_stage;
            bool copy_recovered;
            uint32_t rec_total;
            uint8_t burst_first_seen[3];
            Clock::time_point burst_first_t[3];
        };
        auto on_stag = [](void* raw, uint64_t seq, const uint8_t* data, size_t nb) noexcept {
            auto* c = static_cast<StagCtx*>(raw);
            if (seq < c->nsrc) {
                const uint32_t slot = (*c->drop_slot)[static_cast<size_t>(seq)];
                if (slot != UINT32_MAX) {
                    if (c->copy_recovered) {
                        std::memcpy(c->rec_stage + static_cast<size_t>(slot) * c->S, data, nb);
                    } else {
                        do_not_optimize_ptr(data);
                    }
                    ++c->rec_total;
                    for (int b = 0; b < 3; ++b) {
                        if (!c->burst_first_seen[b] &&
                            seq >= c->bstarts[b] && seq < c->bstarts[b] + c->e_st) {
                            c->burst_first_seen[b] = 1u;
                            c->burst_first_t[b] = Clock::now();
                        }
                    }
                }
            }
        };

        std::vector<double> stag_dec_samples;
        std::vector<double> first_rec_samples;
        auto run_stag = [&](bool record) noexcept -> double {
            // P1-3: Untimed warmup (record == false) ALWAYS stages & memcmp-verifies even in ptr_only mode!
            const bool copy_this_iter = (!record) ? true : copy_recovered;
            if (copy_this_iter) std::memset(rec_stage.data(), 0xA5, rec_stage_bytes);
            StagCtx scx{str.num_source_pkts, S, {bstarts[0], bstarts[1], bstarts[2]}, e_st,
                        &drop_slot, rec_stage.data(), copy_this_iter, 0u, {0u, 0u, 0u}, {}};
            dec_ws.reset();
            if (!is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback{on_stag, &scx}))) std::abort();

            uint8_t b_started[3] = {0u, 0u, 0u};
            Clock::time_point b_t0[3]{};
            const auto d0 = Clock::now();
            for (const auto& ev : str.events) {
                if (!ev.is_repair) {
                    if (!ev.dropped) {
                        if (!is_ok(dec.add_source_packet(ev.seq, sptr(ev.seq), dec_sc))) std::abort();
                    }
                } else if (!ev.dropped) {
                    for (int b = 0; b < 3; ++b) {
                        if (!b_started[b] && ev.window_end_seq >= bstarts[b]) {
                            b_started[b] = 1u;
                            b_t0[b] = Clock::now();
                        }
                    }
                    const uint8_t* rp = reps.data() + static_cast<size_t>(ev.seq) * rep_wire;
                    if (!is_ok(dec.add_repair_packet(hdrs[ev.seq], rp, rep_wire, dec_sc))) std::abort();
                }
            }
            const auto d1 = Clock::now();
            if (scx.rec_total != str.dropped_source_pkts) {
                std::fprintf(stderr, "[FATAL] staggered Mode2 recovered %u / %u (W=%u E=%u)\n",
                             scx.rec_total, str.dropped_source_pkts, W, e_st);
                std::abort();
            }
            if (copy_this_iter) {
                for (size_t di = 0u; di < dropped_seqs.size(); ++di) {
                    verify_memcmp_or_abort(sptr(dropped_seqs[di]), rec_stage.data() + di * S, S,
                                           "stream_m2_staggered_memcmp");
                }
            }
            if (record) {
                for (int b = 0; b < 3; ++b) {
                    if (b_started[b] && scx.burst_first_seen[b]) {
                        first_rec_samples.push_back(elapsed_us(b_t0[b], scx.burst_first_t[b]));
                    }
                }
            }
            return elapsed_us(d0, d1);
        };

        (void)run_stag(false);  // Warmup + verify
        const int max_s = quick ? 3 : 11;
        double acc_ms = 0.0;
        for (int it = 0; it < max_s; ++it) {
            const double us = run_stag(true);
            stag_dec_samples.push_back(us);
            acc_ms += us * 1e-3;
            if (it + 1 >= (quick ? 2 : 5) && acc_ms >= (quick ? 20.0 : 200.0)) break;
        }
        const LatencyStats dst = compute_stats(std::move(stag_dec_samples));
        const LatencyStats fst = compute_stats(std::move(first_rec_samples));
        res.staggered_first_rec_p50_us = fst.p50_us;
        res.staggered_first_rec_p99_us = fst.p99_us;
        res.staggered_dec_gbps =
            payload_gbps(static_cast<uint64_t>(str.num_source_pkts) * S, dst.p50_us);
    }

    res.verified = 1;
    return res;
}

// ============================================================================
// Suite 7: Optical-Diode Steady-State Sender & Late-Join / Straddling Receiver
// ============================================================================

struct DiodeBenchResult {
    std::string isa;
    std::string role;        // "sender" | "receiver"
    int threads = 1;
    std::string scale_mode;  // "single_stream" | "multi_stream"
    uint32_t K = 0u;
    uint32_t S = 0u;
    std::string scenario;
    uint32_t start_coord = 0u;
    uint32_t batch_or_e0 = 0u;
    std::string status = "ok";
    std::string tier;
    std::string regime;
    double setup_us = 0.0;
    double rebase_us = 0.0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double steady_gbps = 0.0;
    double sustained_gbps = 0.0;
    int verified = 0;
    // Explicit complete-interval & batch-distribution columns (B4)
    double epoch_payload_gbps = 0.0;
    double batch_p50_us = 0.0;
    double batch_p95_us = 0.0;
    double batch_p99_us = 0.0;
    double batch_p999_us = 0.0;
    double batch_max_us = 0.0;
    double cold_first_batch_us = 0.0;
    uint32_t timed_batches = 0u;
    uint32_t epoch_rebase_batches = 0u;
    std::string placement = "compact";
    std::string notes;
};

void write_diode_csv_row(CsvFile& f, const DiodeBenchResult& r) noexcept {
    if (!f.is_open()) return;
    std::fprintf(f.handle(),
        "%s,%s,%d,%s,%u,%u,%s,%u,%u,%s,%s,%s,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%d,"
        "%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%u,%s,%s\n",
        r.isa.c_str(), r.role.c_str(), r.threads, r.scale_mode.c_str(),
        r.K, r.S, r.scenario.c_str(), r.start_coord, r.batch_or_e0,
        r.status.c_str(), r.tier.c_str(), r.regime.c_str(),
        r.setup_us, r.rebase_us, r.p50_us, r.p99_us,
        r.steady_gbps, r.sustained_gbps, r.verified,
        r.epoch_payload_gbps, r.batch_p50_us, r.batch_p95_us, r.batch_p99_us,
        r.batch_p999_us, r.batch_max_us, r.cold_first_batch_us,
        r.timed_batches, r.epoch_rebase_batches,
        csv_escape(r.placement).c_str(),
        csv_escape(r.notes).c_str());
    f.flush_or_abort();
}

struct DiodeSenderSpec {
    std::string name;
    uint32_t start_coord = 0u;
    bool is_tier2 = false;
};

struct DiodeRecvScenario {
    std::string name;
    uint32_t start_coord = 0u;
    uint32_t e0 = 0u;
    std::vector<uint32_t> received_ids;
};

void append_diode_bernoulli_repairs(std::vector<uint32_t>& ids,
                                    uint32_t K,
                                    uint32_t T,
                                    uint32_t start_coord,
                                    uint32_t need,
                                    double loss_rate,
                                    uint64_t seed) noexcept {
    if (need == 0u) return;
    if (loss_rate <= 0.0) {
        for (uint32_t i = 0u; i < need; ++i) {
            const uint64_t c = static_cast<uint64_t>(start_coord) + i;
            if (c > 0xFFFFFFFFull) std::abort();
            ids.push_back(K + static_cast<uint32_t>(c - T));
        }
        return;
    }
    Xoshiro256ss rng(seed);
    uint64_t c = start_coord;
    uint32_t got = 0u;
    while (got < need && c <= 0xFFFFFFFFull) {
        if (rng.next_unit() >= loss_rate) {
            ids.push_back(K + static_cast<uint32_t>(c - T));
            ++got;
        }
        ++c;
    }
    if (got != need) {
        std::fprintf(stderr,
                     "[FATAL] append_diode_bernoulli_repairs exhausted horizon (K=%u start=%u got=%u/%u)\n",
                     K, start_coord, got, need);
        std::abort();
    }
}

DiodeRecvScenario make_diode_lj_scenario(const char* name,
                                         uint32_t K,
                                         uint32_t T,
                                         uint32_t start_coord,
                                         double loss_rate,
                                         uint64_t tag) noexcept {
    DiodeRecvScenario sc{};
    sc.name = name;
    sc.start_coord = start_coord;
    sc.e0 = K;
    sc.received_ids.reserve(K);
    append_diode_bernoulli_repairs(sc.received_ids, K, T, start_coord, K, loss_rate,
                                   mix_seed(kSeedMode1Base, K, start_coord, tag));
    return sc;
}

DiodeRecvScenario make_diode_mixed50_scenario(const char* name,
                                              uint32_t K,
                                              uint32_t T,
                                              uint32_t start_coord,
                                              uint64_t tag) noexcept {
    DiodeRecvScenario sc{};
    sc.name = name;
    sc.start_coord = start_coord;
    const uint32_t e0 = K / 2u;
    const uint32_t keep_sys = K - e0;
    sc.e0 = e0;
    sc.received_ids.reserve(K);

    std::vector<uint32_t> perm(K);
    std::iota(perm.begin(), perm.end(), 0u);
    Xoshiro256ss rng(mix_seed(kSeedMode1Base, K, start_coord, tag ^ 0xA5A5u));
    for (uint32_t i = 0u; i < keep_sys; ++i) {
        const uint32_t j = i + static_cast<uint32_t>(rng.next_bounded(K - i));
        std::swap(perm[i], perm[j]);
    }
    std::sort(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(keep_sys));
    for (uint32_t i = 0u; i < keep_sys; ++i) {
        sc.received_ids.push_back(perm[i]);
    }
    append_diode_bernoulli_repairs(sc.received_ids, K, T, start_coord, e0, 0.50,
                                   mix_seed(kSeedMode1Base, K, start_coord, tag ^ 0x5A5Au));
    return sc;
}

std::vector<DiodeRecvScenario> build_diode_recv_scenarios(uint32_t K, bool full) noexcept {
    const uint32_t T = next_pow2(K);
    std::vector<DiodeRecvScenario> out;
    constexpr uint32_t kEp1M = 0x00100000u;    // 1,048,576 (epoch 16)
    constexpr uint32_t kEp4B = 0xEE6B0000u;    // ~4,000,000,000 (epoch 0xEE6B, d_hi=31)
    constexpr uint32_t kMid32K4B = 0xEE6B8000u;
    constexpr uint32_t kTop2Ep = 0xFFFF0000u;

    if (full) {
        out.push_back(make_diode_lj_scenario("intra_ep_1m_lj0", K, T, kEp1M, 0.00, 1u));
        out.push_back(make_diode_lj_scenario("intra_ep_1m_lj5", K, T, kEp1M, 0.05, 2u));
        out.push_back(make_diode_lj_scenario("intra_ep_1m_lj50", K, T, kEp1M, 0.50, 3u));
        out.push_back(make_diode_mixed50_scenario("intra_ep_1m_mix50", K, T, kEp1M, 4u));
        out.push_back(make_diode_lj_scenario("intra_ep_4b_lj0", K, T, kEp4B, 0.00, 5u));
        out.push_back(make_diode_lj_scenario("intra_ep_4b_lj5", K, T, kEp4B, 0.05, 6u));
        out.push_back(make_diode_lj_scenario("intra_ep_4b_lj50", K, T, kEp4B, 0.50, 7u));
        out.push_back(make_diode_mixed50_scenario("intra_ep_4b_mix50", K, T, kEp4B, 8u));
    } else {
        out.push_back(make_diode_lj_scenario("intra_ep_1m_lj50", K, T, kEp1M, 0.50, 3u));
        out.push_back(make_diode_lj_scenario("intra_ep_4b_lj50", K, T, kEp4B, 0.50, 7u));
        out.push_back(make_diode_mixed50_scenario("intra_ep_4b_mix50", K, T, kEp4B, 8u));
    }

    if (K == 128u) {
        out.push_back(make_diode_lj_scenario("t1_t2_255_256", K, T, 128u, 0.50, 9u));
    }
    out.push_back(make_diode_lj_scenario("t2_t3_65536", K, T, 65536u - K, 0.50, 10u));
    out.push_back(make_diode_lj_scenario("mid_ep_32k_4b", K, T, kMid32K4B - K, 0.50, 11u));
    out.push_back(make_diode_lj_scenario("two_ep_ffff0000", K, T, kTop2Ep - K, 0.50, 12u));

    // Clip-1 2-Ep 4B (k_s = 1 clipped alone at 0xFFFEFFFF + K-1 repairs starting at 0xFFFF0000)
    {
        DiodeRecvScenario sc{};
        sc.name = "clip1_two_ep_4b";
        sc.start_coord = kTop2Ep - 1u;
        sc.e0 = K;
        sc.received_ids.reserve(K);
        sc.received_ids.push_back(K + ((kTop2Ep - 1u) - T));
        append_diode_bernoulli_repairs(sc.received_ids, K, T, kTop2Ep, K - 1u, 0.50,
                                       mix_seed(kSeedMode1Base, K, kTop2Ep, 13u));
        out.push_back(std::move(sc));
    }
    return out;
}

// Verifies cold-first, mid-epoch interior, AND final post-boundary emitted repairs bit-exact (B4)
void verify_diode_sender_sample(uint32_t K,
                                uint32_t S,
                                uint32_t T,
                                const uint8_t* src_buf,
                                uint32_t e_ver,
                                uint32_t lo_coord,
                                uint32_t mid_coord,
                                uint32_t hi_coord,
                                const uint8_t* ver_rep_buf,
                                size_t max_rep_bytes,
                                uint8_t* rec_buf,
                                Workspace& dec_ws,
                                const char* ctx) noexcept {
    // P2-4: Guard degenerate num_batches < 3 where lo/mid/hi coordinates could collide.
    // Assign strictly non-overlapping offsets into the distinct batch regions!
    const bool has_mid = (mid_coord != lo_coord && mid_coord != hi_coord);
    const bool has_hi = (hi_coord != lo_coord);
    uint32_t e_lo = 0u, e_mid = 0u, e_hi = 0u;
    if (has_mid && has_hi) {
        e_lo = e_ver / 3u;
        e_mid = (e_ver - e_lo) / 2u;
        e_hi = e_ver - e_lo - e_mid;
    } else if (has_hi) {
        e_lo = e_ver / 2u;
        e_hi = e_ver - e_lo;
    } else {
        e_lo = e_ver;
    }
    std::vector<uint32_t> pids;
    std::vector<const uint8_t*> pptrs;
    std::vector<size_t> plens;
    pids.reserve(K);
    pptrs.reserve(K);
    plens.reserve(K);
    for (uint32_t i = e_ver; i < K; ++i) {
        pids.push_back(i);
        pptrs.push_back(src_buf + static_cast<size_t>(i) * S);
        plens.push_back(S);
    }
    for (uint32_t j = 0u; j < e_lo; ++j) {
        const uint32_t pid = K + ((lo_coord + j) - T);
        pids.push_back(pid);
        pptrs.push_back(ver_rep_buf + static_cast<size_t>(j) * max_rep_bytes);
        plens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
    }
    for (uint32_t j = 0u; j < e_mid; ++j) {
        const uint32_t pid = K + ((mid_coord + j) - T);
        pids.push_back(pid);
        pptrs.push_back(ver_rep_buf + static_cast<size_t>(e_lo + j) * max_rep_bytes);
        plens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
    }
    for (uint32_t j = 0u; j < e_hi; ++j) {
        const uint32_t pid = K + ((hi_coord + j) - T);
        pids.push_back(pid);
        pptrs.push_back(ver_rep_buf + static_cast<size_t>(e_lo + e_mid + j) * max_rep_bytes);
        plens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
    }
    std::vector<uint8_t*> rec_ptrs(K);
    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    std::memset(rec_buf, 0xA5, msg_bytes);
    for (uint32_t i = 0u; i < K; ++i) {
        rec_ptrs[i] = rec_buf + static_cast<size_t>(i) * S;
    }
    FountainDecoder dec;
    FountainConfig cfg{};
    dec_ws.reset();
    if (!is_ok(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(),
                                K, rec_ptrs.data(), dec_ws, ParallelForFn{}, cfg))) {
        std::fprintf(stderr, "[FATAL] Diode sender verification decode failed: %s\n", ctx);
        std::abort();
    }
    verify_memcmp_or_abort(src_buf, rec_buf, msg_bytes, ctx);
}

uint32_t count_diode_epoch_rebase_batches(uint32_t stream_base,
                                          uint32_t num_batches,
                                          uint32_t kBatch,
                                          bool warm_then_epoch,
                                          bool is_tier2) noexcept {
    if (is_tier2 || num_batches == 0u) return 0u;
    uint32_t cnt = warm_then_epoch ? 0u : 1u;
    uint32_t prev_ep = warm_then_epoch ? ((stream_base - 1u) >> 16u) : (stream_base >> 16u);
    for (uint32_t b = 0u; b < num_batches; ++b) {
        const uint32_t c0 = stream_base + b * kBatch;
        const uint32_t c1 = c0 + kBatch - 1u;
        const uint32_t ep0 = c0 >> 16u;
        const uint32_t ep1 = c1 >> 16u;
        if (ep0 != prev_ep || ep1 != ep0) {
            ++cnt;
        }
        prev_ep = ep1;
    }
    return cnt;
}

std::vector<DiodeBenchResult> bench_diode_sender_group(
    IsaLevel isa,
    int threads,
    uint32_t K,
    uint32_t S,
    bool full,
    const std::vector<int>& phys_cpus,
    const std::string& placement = "compact",
    bool rotating_arena = false) noexcept {
    threads = std::max(1, threads);
    constexpr uint32_t kBatch = 256u;
    const uint32_t T = next_pow2(K);
    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);
    const uint32_t e_ver = std::min<uint32_t>(K, kBatch);
    const uint32_t arena_slots = rotating_arena ? ((S >= 65536u) ? 8u : 32u) : 1u;
    const std::vector<int> pinned_cpus = (threads == 1)
        ? std::vector<int>{phys_cpus[0]}
        : ((placement == "ccd_spread")
               ? select_cpus_ccd_spread(phys_cpus, threads)
               : select_cpus_compact(phys_cpus, threads));

    const std::vector<DiodeSenderSpec> specs = {
        {"tier2_lt65k", std::max<uint32_t>(T, 256u), true},
        {"id_1m", 1000000u, false},
        {"id_4b_333", 4000000333u, false},
    };

    std::vector<DiodeBenchResult> results(specs.size());
    for (size_t si = 0u; si < specs.size(); ++si) {
        DiodeBenchResult& r = results[si];
        r.isa = isa_slug(isa);
        r.role = "sender";
        r.threads = threads;
        r.scale_mode = (threads == 1) ? "single_stream" : "multi_stream";
        r.K = K;
        r.S = S;
        r.scenario = specs[si].name;
        r.start_coord = specs[si].start_coord;
        r.batch_or_e0 = kBatch;
        r.placement = (threads == 1) ? "compact" : placement;
    }

    auto batches_for_spec = [&](const DiodeSenderSpec& sp) noexcept -> uint32_t {
        if (sp.is_tier2) {
            const uint32_t max_t2 = (65536u - sp.start_coord) / kBatch;
            return full ? max_t2 : std::min<uint32_t>(max_t2, 8u);
        }
        return full ? 256u : 8u;
    };

    FountainConfig cfg{};
    const size_t enc_ws_req = FountainEncoder::required_workspace_bytes(K, S, cfg);
    const size_t enc_sc_req = FountainEncoder::required_emit_scratch_bytes(K, S, 1u);
    const size_t dec_ws_req = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
    size_t msg_size = 0u;
    size_t slot_bytes = 0u;
    size_t batch_buf_bytes = 0u;
    size_t ver_rep_bytes = 0u;
    if (!checked_mul_size(K, S, msg_size) ||
        !checked_mul_size(kBatch, max_rep_bytes, slot_bytes) ||
        !checked_mul_size(arena_slots, slot_bytes, batch_buf_bytes) ||
        !checked_mul_size(e_ver, max_rep_bytes, ver_rep_bytes)) {
        for (auto& r : results) {
            r.status = "oom";
            r.notes = "diode_sender_size_overflow";
        }
        return results;
    }

    if (threads == 1) {
        pin_thread_to_cpu_checked(pinned_cpus[0]);
        struct AffinityRestore {
            const std::vector<int>& cpus;
            ~AffinityRestore() noexcept { pin_thread_to_cpus(cpus, cpus.size()); }
        } restore_guard{phys_cpus};

        AlignedBuf src_buf, rec_buf, batch_buf, ver_rep_buf;
        Workspace enc_ws, enc_sc, dec_ws;
        if (!src_buf.allocate(msg_size) ||
            !rec_buf.allocate(msg_size) ||
            !batch_buf.allocate(batch_buf_bytes) ||
            !ver_rep_buf.allocate(ver_rep_bytes) ||
            !enc_ws.reserve(enc_ws_req) ||
            !enc_sc.reserve(enc_sc_req) ||
            !dec_ws.reserve(dec_ws_req)) {
            for (auto& r : results) {
                r.status = "oom";
                r.notes = "diode_sender_1t_oom";
            }
            return results;
        }
        fill_deterministic_bytes(src_buf.data(), msg_bytes, kSeedPayloadBase,
                                 (uint64_t{K} << 20u) ^ S ^ 0xD10DE1u);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            src_ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;
        }
        std::vector<std::vector<uint8_t*>> slot_ptrs(arena_slots, std::vector<uint8_t*>(kBatch));
        for (uint32_t sl = 0u; sl < arena_slots; ++sl) {
            uint8_t* base = batch_buf.data() + static_cast<size_t>(sl) * slot_bytes;
            for (uint32_t j = 0u; j < kBatch; ++j) {
                slot_ptrs[sl][j] = base + static_cast<size_t>(j) * max_rep_bytes;
            }
        }

        FountainEncoder enc;
        enc_ws.reset();
        if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();

        // Setup (encode_block) latency
        TimingBudget setup_b{};
        setup_b.warmup = 1;
        setup_b.min_samples = full ? 5 : 3;
        setup_b.max_samples = full ? 21 : 5;
        setup_b.target_ms = full ? 80.0 : 10.0;
        setup_b.max_ms = full ? 500.0 : 50.0;
        const LatencyStats setup_st = run_timed([&]() noexcept {
            if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();
        }, setup_b);

        for (size_t si = 0u; si < specs.size(); ++si) {
            const DiodeSenderSpec& sp = specs[si];
            DiodeBenchResult& r = results[si];
            r.setup_us = setup_st.p50_us;
            const uint32_t num_batches = batches_for_spec(sp);
            const uint32_t mid_batch = num_batches / 2u;
            const bool warm_then_epoch = full && !sp.is_tier2;
            const uint32_t stream_base = warm_then_epoch ? (sp.start_coord + kBatch) : sp.start_coord;

            const uint32_t mid_coord = stream_base + mid_batch * kBatch;
            const uint32_t last_coord = stream_base + (num_batches - 1u) * kBatch;
            const bool has_mid = (mid_coord != sp.start_coord && mid_coord != last_coord);
            const bool has_hi = (last_coord != sp.start_coord);
            const uint32_t sp_e_lo = (has_mid && has_hi) ? (e_ver / 3u) : (has_hi ? (e_ver / 2u) : e_ver);
            const uint32_t sp_e_mid = (has_mid && has_hi) ? ((e_ver - sp_e_lo) / 2u) : 0u;
            const uint32_t sp_e_hi = e_ver - sp_e_lo - sp_e_mid;

            // Measure cold first-batch latency (includes epoch rebase on Tier 3)
            std::vector<double> cold_samples;
            const int cold_reps = full ? 3 : 1;
            for (int c = 0; c < cold_reps; ++c) {
                if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();
                enc_sc.reset();
                const auto t0 = Clock::now();
                if (!is_ok(enc.emit_repair_batch(sp.start_coord - T, kBatch, slot_ptrs[0].data(),
                                                 enc_sc))) {
                    std::abort();
                }
                const auto t1 = Clock::now();
                do_not_optimize_ptr(batch_buf.data());
                const double us = elapsed_us(t0, t1);
                cold_samples.push_back(us);
                if (c == 0) {
                    std::memcpy(ver_rep_buf.data(), batch_buf.data(),
                                static_cast<size_t>(sp_e_lo) * max_rep_bytes);
                }
                if (us > 25000.0) break;
            }
            const LatencyStats cold_st = compute_stats(std::move(cold_samples));
            r.rebase_us = cold_st.p50_us;
            r.cold_first_batch_us = cold_st.p50_us;

            // Timed sustained stream (full 65,536-pkt epoch crossing exact 1 epoch boundary in full Tier 3)
            // P1-2: ZERO verification memcpy inside [s0, s1]; capture final + untimed mid-epoch sample outside timer
            // and verify EVERY timed repetition!
            const int stream_reps = full ? 3 : 1;
            double best_total_us = 0.0;
            std::vector<double> best_batch_us;
            std::vector<double> run_totals;
            std::vector<std::vector<double>> run_batches;

            char ctx[192];
            std::snprintf(ctx, sizeof(ctx), "diode_sender_1t_%s K=%u S=%u %s",
                          r.isa.c_str(), K, S, sp.name.c_str());

            for (int rep = 0; rep < stream_reps; ++rep) {
                if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();
                if (warm_then_epoch) {
                    enc_sc.reset();
                    if (!is_ok(enc.emit_repair_batch(sp.start_coord - T, kBatch, slot_ptrs[0].data(),
                                                     enc_sc))) {
                        std::abort();
                    }
                }
                std::vector<double> b_us(num_batches, 0.0);
                const auto s0 = Clock::now();
                for (uint32_t b = 0u; b < num_batches; ++b) {
                    const uint32_t coord = stream_base + b * kBatch;
                    const uint32_t sl = b % arena_slots;
                    enc_sc.reset();
                    const auto b0 = Clock::now();
                    if (!is_ok(enc.emit_repair_batch(coord - T, kBatch, slot_ptrs[sl].data(), enc_sc))) {
                        std::abort();
                    }
                    const auto b1 = Clock::now();
                    b_us[b] = elapsed_us(b0, b1);
                }
                const auto s1 = Clock::now();
                do_not_optimize_ptr(batch_buf.data());
                const double tot_us = elapsed_us(s0, s1);

                // Strictly outside [s0, s1]: capture last timed batch + untimed mid-epoch batch and verify EVERY rep!
                if (sp_e_hi > 0u) {
                    const uint32_t last_sl = (num_batches - 1u) % arena_slots;
                    std::memcpy(ver_rep_buf.data() + static_cast<size_t>(sp_e_lo + sp_e_mid) * max_rep_bytes,
                                batch_buf.data() + static_cast<size_t>(last_sl) * slot_bytes,
                                static_cast<size_t>(sp_e_hi) * max_rep_bytes);
                }
                if (sp_e_mid > 0u) {
                    enc_sc.reset();
                    if (!is_ok(enc.emit_repair_batch(mid_coord - T, kBatch, slot_ptrs[0].data(), enc_sc))) {
                        std::abort();
                    }
                    std::memcpy(ver_rep_buf.data() + static_cast<size_t>(sp_e_lo) * max_rep_bytes,
                                batch_buf.data(),
                                static_cast<size_t>(sp_e_mid) * max_rep_bytes);
                }
                verify_diode_sender_sample(K, S, T, src_buf.data(), e_ver,
                                           sp.start_coord, mid_coord, last_coord,
                                           ver_rep_buf.data(), max_rep_bytes, rec_buf.data(), dec_ws, ctx);

                run_totals.push_back(tot_us);
                run_batches.push_back(std::move(b_us));
                if (tot_us > 150000.0) break;
            }
            // Pick median total-time run
            std::vector<size_t> order(run_totals.size());
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(),
                      [&](size_t a, size_t b) noexcept { return run_totals[a] < run_totals[b]; });
            const size_t med_idx = order[order.size() / 2u];
            best_total_us = run_totals[med_idx];
            best_batch_us = std::move(run_batches[med_idx]);

            const LatencyStats bst = compute_stats(std::move(best_batch_us));
            const uint64_t total_pkts = static_cast<uint64_t>(num_batches) * kBatch;
            const double ep_gbps = payload_gbps(total_pkts * S, best_total_us);
            r.tier = tier_name(enc.active_tier());
            r.regime = "diode_sender";
            r.p50_us = bst.p50_us;
            r.p99_us = bst.p99_us;
            r.batch_p50_us = bst.p50_us;
            r.batch_p95_us = bst.p95_us;
            r.batch_p99_us = bst.p99_us;
            r.batch_p999_us = bst.p999_us;
            r.batch_max_us = bst.max_us;
            r.epoch_payload_gbps = ep_gbps;
            r.sustained_gbps = ep_gbps;
            // B4: steady_gbps reports complete-interval epoch_payload_gbps (no reciprocal-median distortion!)
            r.steady_gbps = ep_gbps;
            r.timed_batches = num_batches;
            r.epoch_rebase_batches =
                count_diode_epoch_rebase_batches(stream_base, num_batches, kBatch, warm_then_epoch, sp.is_tier2);
            r.verified = 1;
            r.notes = "batches=" + std::to_string(num_batches) + ";pkts=" + std::to_string(total_pkts) +
                      (rotating_arena ? (";rotating_arena=" + std::to_string(arena_slots)) : "");
        }
        return results;
    }

    // Multi-stream (threads > 1): independent per-core FountainEncoder streams
    const bool use_shared_src =
        (static_cast<uint64_t>(threads) * msg_bytes) > (uint64_t{16u} << 30u);
    AlignedBuf shared_src_buf;
    if (use_shared_src) {
        if (!shared_src_buf.allocate(msg_bytes)) {
            for (auto& r : results) {
                r.status = "oom";
                r.notes = "diode_sender_mt_shared_src_oom";
            }
            return results;
        }
        fill_deterministic_bytes(shared_src_buf.data(), msg_bytes, kSeedPayloadBase,
                                 (uint64_t{K} << 20u) ^ S ^ 0xD10DE64u);
    }

    struct WorkerVerData {
        AlignedBuf ver_rep_buf;
        const uint8_t* src_ptr = nullptr;
    };
    std::vector<WorkerVerData> worker_ver(static_cast<size_t>(threads));
    std::vector<std::vector<double>> worker_batch_us(static_cast<size_t>(threads));
    std::atomic<int> start_gate{0};
    std::atomic<bool> oom_flag{false};
    SpinBarrier barrier(threads);

    double setup_p50_us = 0.0;
    std::vector<double> spec_rebase_us(specs.size(), 0.0);
    std::vector<double> spec_wall_us(specs.size(), 0.0);
    std::vector<LatencyStats> spec_batch_stats(specs.size());
    std::vector<const char*> spec_tier(specs.size(), "");

    auto worker = [&](int tid) noexcept {
        for (;;) {
            const int g = start_gate.load(std::memory_order_acquire);
            if (g < 0) return;
            if (g > 0) break;
            std::this_thread::yield();
        }
        pin_thread_to_cpu_checked(pinned_cpus[static_cast<size_t>(tid) % pinned_cpus.size()]);

        AlignedBuf priv_src, batch_buf, rec_buf;
        Workspace enc_ws, enc_sc, dec_ws;
        bool ok =
            (use_shared_src || priv_src.allocate(msg_size)) &&
            batch_buf.allocate(batch_buf_bytes) &&
            worker_ver[static_cast<size_t>(tid)].ver_rep_buf.allocate(ver_rep_bytes) &&
            enc_ws.reserve(enc_ws_req) &&
            enc_sc.reserve(enc_sc_req);
        if (tid == 0) {
            ok = ok && rec_buf.allocate(msg_size) && dec_ws.reserve(dec_ws_req);
        }
        if (!ok) {
            oom_flag.store(true, std::memory_order_relaxed);
            barrier.arrive_and_wait();
            return;
        }

        const uint8_t* const src_data = use_shared_src ? shared_src_buf.data() : priv_src.data();
        if (!use_shared_src) {
            fill_deterministic_bytes(priv_src.data(), msg_bytes, kSeedPayloadBase,
                                     (uint64_t{K} << 20u) ^ (uint64_t{S} << 4u) ^
                                     static_cast<uint64_t>(tid) ^ 0xD10DE64u);
        }
        worker_ver[static_cast<size_t>(tid)].src_ptr = src_data;

        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            src_ptrs[i] = src_data + static_cast<size_t>(i) * S;
        }
        std::vector<std::vector<uint8_t*>> slot_ptrs(arena_slots, std::vector<uint8_t*>(kBatch));
        for (uint32_t sl = 0u; sl < arena_slots; ++sl) {
            uint8_t* base = batch_buf.data() + static_cast<size_t>(sl) * slot_bytes;
            for (uint32_t j = 0u; j < kBatch; ++j) {
                slot_ptrs[sl][j] = base + static_cast<size_t>(j) * max_rep_bytes;
            }
        }

        FountainEncoder enc;
        enc_ws.reset();
        if (!is_ok(enc.reset(K, S, enc_ws, cfg))) std::abort();

        barrier.arrive_and_wait();
        if (oom_flag.load(std::memory_order_acquire)) return;

        // 1. Setup latency (encode_block across all workers)
        const int setup_reps = full ? 3 : 1;
        std::vector<double> setup_walls;
        for (int it = 0; it < setup_reps; ++it) {
            const auto t0 = barrier.arrive_and_wait();
            if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();
            const auto t1 = barrier.arrive_and_wait();
            if (tid == 0) setup_walls.push_back(elapsed_us(t0, t1));
        }
        if (tid == 0) {
            setup_p50_us = compute_stats(std::move(setup_walls)).p50_us;
        }

        // 2. Run each sender scenario reusing per-worker buffers
        for (size_t si = 0u; si < specs.size(); ++si) {
            const DiodeSenderSpec& sp = specs[si];
            const uint32_t num_batches = batches_for_spec(sp);
            const uint32_t mid_batch = num_batches / 2u;
            const bool warm_then_epoch = full && !sp.is_tier2;
            const uint32_t stream_base =
                warm_then_epoch ? (sp.start_coord + kBatch) : sp.start_coord;

            const uint32_t mid_coord = stream_base + mid_batch * kBatch;
            const uint32_t last_coord = stream_base + (num_batches - 1u) * kBatch;
            const bool has_mid = (mid_coord != sp.start_coord && mid_coord != last_coord);
            const bool has_hi = (last_coord != sp.start_coord);
            const uint32_t sp_e_lo = (has_mid && has_hi) ? (e_ver / 3u) : (has_hi ? (e_ver / 2u) : e_ver);
            const uint32_t sp_e_mid = (has_mid && has_hi) ? ((e_ver - sp_e_lo) / 2u) : 0u;
            const uint32_t sp_e_hi = e_ver - sp_e_lo - sp_e_mid;

            // Cold batch 0 (cold_first_batch_us / rebase_us)
            if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();
            enc_sc.reset();
            const auto r0 = barrier.arrive_and_wait();
            if (!is_ok(enc.emit_repair_batch(sp.start_coord - T, kBatch, slot_ptrs[0].data(), enc_sc))) {
                std::abort();
            }
            const auto r1 = barrier.arrive_and_wait();
            std::memcpy(worker_ver[static_cast<size_t>(tid)].ver_rep_buf.data(), batch_buf.data(),
                        static_cast<size_t>(sp_e_lo) * max_rep_bytes);
            if (tid == 0) {
                spec_rebase_us[si] = elapsed_us(r0, r1);
            }

            // Sustained epoch stream — ALL workers record local batch latencies identically (B4)
            // P1-2: ZERO verification memcpy inside [s0, s1]!
            if (!warm_then_epoch) {
                if (!is_ok(enc.encode_block(src_ptrs.data()))) std::abort();
            }
            auto& local_b_us = worker_batch_us[static_cast<size_t>(tid)];
            local_b_us.assign(num_batches, 0.0);

            const auto s0 = barrier.arrive_and_wait();
            for (uint32_t b = 0u; b < num_batches; ++b) {
                const uint32_t coord = stream_base + b * kBatch;
                const uint32_t sl = b % arena_slots;
                enc_sc.reset();
                const auto bt0 = Clock::now();
                if (!is_ok(enc.emit_repair_batch(coord - T, kBatch, slot_ptrs[sl].data(), enc_sc))) {
                    std::abort();
                }
                local_b_us[b] = elapsed_us(bt0, Clock::now());
            }
            const auto s1 = barrier.arrive_and_wait();
            // Strictly outside [s0, s1]: capture last timed batch + untimed mid-epoch sample
            if (sp_e_hi > 0u) {
                const uint32_t last_sl = (num_batches - 1u) % arena_slots;
                std::memcpy(worker_ver[static_cast<size_t>(tid)].ver_rep_buf.data() +
                                static_cast<size_t>(sp_e_lo + sp_e_mid) * max_rep_bytes,
                            batch_buf.data() + static_cast<size_t>(last_sl) * slot_bytes,
                            static_cast<size_t>(sp_e_hi) * max_rep_bytes);
            }
            if (sp_e_mid > 0u) {
                enc_sc.reset();
                if (!is_ok(enc.emit_repair_batch(mid_coord - T, kBatch, slot_ptrs[0].data(), enc_sc))) {
                    std::abort();
                }
                std::memcpy(worker_ver[static_cast<size_t>(tid)].ver_rep_buf.data() +
                                static_cast<size_t>(sp_e_lo) * max_rep_bytes,
                            batch_buf.data(),
                            static_cast<size_t>(sp_e_mid) * max_rep_bytes);
            }

            // Barrier so worker 0 aggregates ALL workers' batch stats & verifies ALL workers' repairs
            barrier.arrive_and_wait();
            if (tid == 0) {
                spec_wall_us[si] = elapsed_us(s0, s1);
                std::vector<double> all_b_us;
                all_b_us.reserve(static_cast<size_t>(threads) * num_batches);
                for (int w = 0; w < threads; ++w) {
                    const auto& wv = worker_batch_us[static_cast<size_t>(w)];
                    all_b_us.insert(all_b_us.end(), wv.begin(), wv.end());
                }
                spec_batch_stats[si] = compute_stats(std::move(all_b_us));
                spec_tier[si] = tier_name(enc.active_tier());

                for (int w = 0; w < threads; ++w) {
                    char ctx[192];
                    std::snprintf(ctx, sizeof(ctx), "diode_sender_mt_%s t=%d w=%d K=%u S=%u %s",
                                  isa_slug(isa), threads, w, K, S, sp.name.c_str());
                    verify_diode_sender_sample(
                        K, S, T, worker_ver[static_cast<size_t>(w)].src_ptr, e_ver,
                        sp.start_coord, mid_coord, last_coord,
                        worker_ver[static_cast<size_t>(w)].ver_rep_buf.data(),
                        max_rep_bytes, rec_buf.data(), dec_ws, ctx);
                }
            }
            barrier.arrive_and_wait();
        }
    };

    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker, t);
    start_gate.store(1, std::memory_order_release);
    for (auto& th : ths) th.join();

    if (oom_flag.load(std::memory_order_acquire)) {
        for (auto& r : results) {
            r.status = "oom";
            r.notes = "diode_sender_mt_oom";
        }
        return results;
    }

    for (size_t si = 0u; si < specs.size(); ++si) {
        DiodeBenchResult& r = results[si];
        const DiodeSenderSpec& sp = specs[si];
        const uint32_t num_batches = batches_for_spec(sp);
        const bool warm_then_epoch = full && !sp.is_tier2;
        const uint32_t stream_base = warm_then_epoch ? (sp.start_coord + kBatch) : sp.start_coord;
        const uint64_t total_pkts = static_cast<uint64_t>(num_batches) * kBatch;
        const double ep_gbps =
            payload_gbps(static_cast<uint64_t>(threads) * total_pkts * S, spec_wall_us[si]);
        const LatencyStats& bst = spec_batch_stats[si];

        r.tier = spec_tier[si];
        r.regime = "diode_sender";
        r.setup_us = setup_p50_us;
        r.rebase_us = spec_rebase_us[si];
        r.cold_first_batch_us = spec_rebase_us[si];
        r.p50_us = bst.p50_us;
        r.p99_us = bst.p99_us;
        r.batch_p50_us = bst.p50_us;
        r.batch_p95_us = bst.p95_us;
        r.batch_p99_us = bst.p99_us;
        r.batch_p999_us = bst.p999_us;
        r.batch_max_us = bst.max_us;
        r.epoch_payload_gbps = ep_gbps;
        r.sustained_gbps = ep_gbps;
        // B4: Eliminate worker-0 extrapolation — steady_gbps == all-worker epoch_payload_gbps!
        r.steady_gbps = ep_gbps;
        r.timed_batches = num_batches;
        r.epoch_rebase_batches =
            count_diode_epoch_rebase_batches(stream_base, num_batches, kBatch, warm_then_epoch, sp.is_tier2);
        r.verified = 1;
        r.notes = "batches=" + std::to_string(num_batches) +
                  ";per_worker_batches=" + std::to_string(num_batches) +
                  ";agg_batches=" + std::to_string(static_cast<uint64_t>(threads) * num_batches) +
                  ";pkts=" + std::to_string(total_pkts) +
                  (use_shared_src ? ";shared_src" : ";priv_src") +
                  ";cpus=" + format_cpu_list(pinned_cpus) +
                  (rotating_arena ? (";rotating_arena=" + std::to_string(arena_slots)) : "");
    }
    return results;
}

std::vector<DiodeBenchResult> bench_diode_receiver_group(
    IsaLevel isa,
    int threads,
    uint32_t K,
    uint32_t S,
    bool full,
    const TimingBudget& budget,
    const std::vector<int>& phys_cpus,
    const std::string& placement = "compact") noexcept {
    threads = std::max(1, threads);
    const std::vector<int> pinned_cpus = (threads == 1)
        ? std::vector<int>{phys_cpus[0]}
        : ((placement == "ccd_spread")
               ? select_cpus_ccd_spread(phys_cpus, threads)
               : select_cpus_compact(phys_cpus, threads));
    const std::vector<DiodeRecvScenario> scenarios = build_diode_recv_scenarios(K, full);
    const uint64_t msg_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(S);
    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);

    std::vector<DiodeBenchResult> results(scenarios.size());
    for (size_t si = 0u; si < scenarios.size(); ++si) {
        DiodeBenchResult& r = results[si];
        r.isa = isa_slug(isa);
        r.role = "receiver";
        r.threads = threads;
        r.scale_mode = (threads == 1) ? "single_stream" : "multi_stream";
        r.K = K;
        r.S = S;
        r.scenario = scenarios[si].name;
        r.start_coord = scenarios[si].start_coord;
        r.batch_or_e0 = scenarios[si].e0;
        r.placement = (threads == 1) ? "compact" : placement;
    }

    FountainConfig cfg{};
    const size_t enc_ws_req = FountainEncoder::required_workspace_bytes(K, S, cfg);
    const size_t enc_sc_req = FountainEncoder::required_emit_set_scratch_bytes(K, S, K, 1u);
    const size_t dec_ws_req = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
    size_t msg_size = 0u;
    size_t max_rep_buf_bytes = 0u;
    if (!checked_mul_size(K, S, msg_size) ||
        !checked_mul_size(K, max_rep_bytes, max_rep_buf_bytes)) {
        for (auto& r : results) {
            r.status = "oom";
            r.notes = "diode_recv_size_overflow";
        }
        return results;
    }

    if (threads == 1) {
        pin_thread_to_cpu(phys_cpus[0]);
        struct AffinityRestore {
            const std::vector<int>& cpus;
            ~AffinityRestore() noexcept { pin_thread_to_cpus(cpus, cpus.size()); }
        } restore_guard{phys_cpus};

        AlignedBuf src_buf, rec_buf, rep_buf;
        Workspace enc_ws, enc_sc, dec_ws;
        if (!src_buf.allocate(msg_size) ||
            !rec_buf.allocate(msg_size) ||
            !rep_buf.allocate(max_rep_buf_bytes) ||
            !enc_ws.reserve(enc_ws_req) ||
            !enc_sc.reserve(enc_sc_req) ||
            !dec_ws.reserve(dec_ws_req)) {
            for (auto& r : results) {
                r.status = "oom";
                r.notes = "diode_recv_1t_oom";
            }
            return results;
        }
        fill_deterministic_bytes(src_buf.data(), msg_bytes, kSeedPayloadBase,
                                 (uint64_t{K} << 20u) ^ S ^ 0xD10DE2u);
        std::vector<const uint8_t*> src_ptrs(K);
        std::vector<uint8_t*> rec_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            src_ptrs[i] = src_buf.data() + static_cast<size_t>(i) * S;
            rec_ptrs[i] = rec_buf.data() + static_cast<size_t>(i) * S;
        }

        FountainEncoder enc;
        enc_ws.reset();
        if (!is_ok(enc.reset(K, S, enc_ws, cfg)) ||
            !is_ok(enc.encode_block(src_ptrs.data()))) {
            std::abort();
        }
        FountainDecoder dec;

        for (size_t si = 0u; si < scenarios.size(); ++si) {
            const DiodeRecvScenario& sc = scenarios[si];
            DiodeBenchResult& r = results[si];
            std::vector<uint32_t> rep_ids;
            rep_ids.reserve(sc.e0);
            for (uint32_t id : sc.received_ids) {
                if (id >= K) rep_ids.push_back(id);
            }
            Mode1TraceEmitter emitter;
            if (!emitter.init(K, S, cfg, rep_ids, rep_buf.data(), max_rep_bytes, false)) {
                r.status = "oom";
                r.notes = "emitter_oom";
                continue;
            }
            enc_sc.reset();
            emitter.emit(enc, enc_sc, ParallelForFn{});
            const size_t* rep_lens = emitter.rep_lens();

            std::vector<const uint8_t*> pkt_ptrs(K);
            std::vector<size_t> pkt_lens(K);
            size_t rc = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                const uint32_t id = sc.received_ids[i];
                if (id < K) {
                    pkt_ptrs[i] = src_ptrs[id];
                    pkt_lens[i] = S;
                } else {
                    pkt_ptrs[i] = rep_buf.data() + rc * max_rep_bytes;
                    pkt_lens[i] = rep_lens[rc];
                    ++rc;
                }
            }

            char ctx[192];
            std::snprintf(ctx, sizeof(ctx), "diode_recv_1t_%s K=%u S=%u %s",
                          r.isa.c_str(), K, S, sc.name.c_str());

            TimingBudget dec_b = budget;
            if (full) {
                dec_b.warmup = 2;
                dec_b.min_samples = 7;
                dec_b.max_samples = 201;
                dec_b.target_ms = 120.0;
                dec_b.max_ms = 1200.0;
            }
            const LatencyStats st = run_timed_verified(
                [&]() noexcept { std::memset(rec_buf.data(), 0xA5, msg_bytes); },
                [&]() noexcept {
                    dec_ws.reset();
                    if (!is_ok(dec.decode_block(K, S, sc.received_ids.data(), pkt_ptrs.data(),
                                                pkt_lens.data(), K, rec_ptrs.data(), dec_ws,
                                                ParallelForFn{}, cfg))) {
                        std::abort();
                    }
                    do_not_optimize_ptr(rec_buf.data());
                },
                [&]() noexcept {
                    verify_memcmp_or_abort(src_buf.data(), rec_buf.data(), msg_bytes, ctx);
                },
                dec_b);

            const FountainDecodeStats dst = dec.last_stats();
            const double dec_gbps = payload_gbps(msg_bytes, st.p50_us);
            r.tier = tier_name(dst.active_tier);
            r.regime = fountain_regime_name(dst.regime);
            r.p50_us = st.p50_us;
            r.p99_us = st.p99_us;
            r.batch_p50_us = st.p50_us;
            r.batch_p95_us = st.p95_us;
            r.batch_p99_us = st.p99_us;
            r.batch_p999_us = st.p999_us;
            r.batch_max_us = st.max_us;
            r.epoch_payload_gbps = dec_gbps;
            r.steady_gbps = dec_gbps;
            r.sustained_gbps = dec_gbps;
            r.timed_batches = static_cast<uint32_t>(st.samples);
            r.verified = 1;
            const uint32_t max_coord =
                rep_ids.empty() ? (K - 1u) : (next_pow2(K) + (rep_ids.back() - K));
            r.notes = "e0=" + std::to_string(sc.e0) + ";max_coord=" + std::to_string(max_coord);
        }
        return results;
    }

    // Multi-stream (threads > 1): independent per-core FountainDecoder streams
    const bool use_shared_in =
        (static_cast<uint64_t>(threads) * msg_bytes) > (uint64_t{16u} << 30u);
    AlignedBuf shared_src_buf, shared_rep_buf;
    std::vector<size_t> shared_rep_lens;
    if (use_shared_in) {
        if (!shared_src_buf.allocate(msg_bytes) || !shared_rep_buf.allocate(max_rep_buf_bytes)) {
            for (auto& r : results) {
                r.status = "oom";
                r.notes = "diode_recv_mt_shared_in_oom";
            }
            return results;
        }
        fill_deterministic_bytes(shared_src_buf.data(), msg_bytes, kSeedPayloadBase,
                                 (uint64_t{K} << 20u) ^ S ^ 0xD10DE77u);
    }

    std::atomic<int> start_gate{0};
    std::atomic<bool> oom_flag{false};
    std::atomic<int> dyn_iters{1};
    SpinBarrier barrier(threads);

    std::vector<LatencyStats> spec_stats(scenarios.size());
    std::vector<const char*> spec_tier(scenarios.size(), "");
    std::vector<const char*> spec_regime(scenarios.size(), "");

    auto worker = [&](int tid) noexcept {
        for (;;) {
            const int g = start_gate.load(std::memory_order_acquire);
            if (g < 0) return;
            if (g > 0) break;
            std::this_thread::yield();
        }
        pin_thread_to_cpu_checked(pinned_cpus[static_cast<size_t>(tid) % pinned_cpus.size()]);

        AlignedBuf priv_src, rec_buf, priv_rep;
        Workspace enc_ws, enc_sc, dec_ws;
        const bool need_local_enc = (!use_shared_in) || (tid == 0);
        const bool ok =
            (use_shared_in || (priv_src.allocate(msg_size) && priv_rep.allocate(max_rep_buf_bytes))) &&
            rec_buf.allocate(msg_size) &&
            dec_ws.reserve(dec_ws_req) &&
            (!need_local_enc || (enc_ws.reserve(enc_ws_req) && enc_sc.reserve(enc_sc_req)));
        if (!ok) {
            oom_flag.store(true, std::memory_order_relaxed);
            barrier.arrive_and_wait();
            return;
        }

        const uint8_t* const src_data = use_shared_in ? shared_src_buf.data() : priv_src.data();
        if (!use_shared_in) {
            fill_deterministic_bytes(priv_src.data(), msg_bytes, kSeedPayloadBase,
                                     (uint64_t{K} << 20u) ^ (uint64_t{S} << 4u) ^
                                     static_cast<uint64_t>(tid) ^ 0xD10DE77u);
        }
        std::vector<const uint8_t*> src_ptrs(K);
        std::vector<uint8_t*> rec_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            src_ptrs[i] = src_data + static_cast<size_t>(i) * S;
            rec_ptrs[i] = rec_buf.data() + static_cast<size_t>(i) * S;
        }

        FountainEncoder enc;
        if (need_local_enc) {
            enc_ws.reset();
            if (!is_ok(enc.reset(K, S, enc_ws, cfg)) ||
                !is_ok(enc.encode_block(src_ptrs.data()))) {
                std::abort();
            }
        }
        FountainDecoder dec;

        barrier.arrive_and_wait();
        if (oom_flag.load(std::memory_order_acquire)) return;

        for (size_t si = 0u; si < scenarios.size(); ++si) {
            const DiodeRecvScenario& sc = scenarios[si];
            std::vector<uint32_t> rep_ids;
            rep_ids.reserve(sc.e0);
            for (uint32_t id : sc.received_ids) {
                if (id >= K) rep_ids.push_back(id);
            }

            const uint8_t* rep_data = use_shared_in ? shared_rep_buf.data() : priv_rep.data();
            Mode1TraceEmitter local_emitter;
            // Synchronize before any worker can write oom_flag for this scenario so no
            // lagging thread can still be reading oom_flag at :5667 and return early.
            barrier.arrive_and_wait();
            if (!use_shared_in) {
                if (!local_emitter.init(K, S, cfg, rep_ids, priv_rep.data(), max_rep_bytes, false)) {
                    oom_flag.store(true, std::memory_order_relaxed);
                }
                barrier.arrive_and_wait();
                if (oom_flag.load(std::memory_order_acquire)) return;
                enc_sc.reset();
                local_emitter.emit(enc, enc_sc, ParallelForFn{});
            } else {
                if (tid == 0) {
                    if (!local_emitter.init(K, S, cfg, rep_ids, shared_rep_buf.data(),
                                            max_rep_bytes, false)) {
                        oom_flag.store(true, std::memory_order_relaxed);
                    } else {
                        enc_sc.reset();
                        local_emitter.emit(enc, enc_sc, ParallelForFn{});
                        shared_rep_lens.assign(local_emitter.rep_lens(),
                                               local_emitter.rep_lens() + rep_ids.size());
                    }
                }
                barrier.arrive_and_wait();
                if (oom_flag.load(std::memory_order_acquire)) return;
            }
            const size_t* rep_lens =
                use_shared_in ? shared_rep_lens.data() : local_emitter.rep_lens();

            std::vector<const uint8_t*> pkt_ptrs(K);
            std::vector<size_t> pkt_lens(K);
            size_t rc = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                const uint32_t id = sc.received_ids[i];
                if (id < K) {
                    pkt_ptrs[i] = src_ptrs[id];
                    pkt_lens[i] = S;
                } else {
                    pkt_ptrs[i] = rep_data + rc * max_rep_bytes;
                    pkt_lens[i] = rep_lens[rc];
                    ++rc;
                }
            }

            char ctx[192];
            std::snprintf(ctx, sizeof(ctx), "diode_recv_mt_%s t=%d w=%d K=%u S=%u %s",
                          isa_slug(isa), threads, tid, K, S, sc.name.c_str());

            // Warmup + bit-exact verify + calibrate iteration count
            std::memset(rec_buf.data(), 0xA5, msg_bytes);
            const auto w0 = barrier.arrive_and_wait();
            dec_ws.reset();
            if (!is_ok(dec.decode_block(K, S, sc.received_ids.data(), pkt_ptrs.data(),
                                        pkt_lens.data(), K, rec_ptrs.data(), dec_ws,
                                        ParallelForFn{}, cfg))) {
                std::abort();
            }
            const auto w1 = barrier.arrive_and_wait();
            verify_memcmp_or_abort(src_data, rec_buf.data(), msg_bytes, ctx);

            if (tid == 0) {
                const double warm_ms = elapsed_us(w0, w1) * 1e-3;
                int iters = full ? 11 : 3;
                if (warm_ms > 400.0) iters = full ? 3 : 2;
                else if (warm_ms > 100.0) iters = full ? 5 : 2;
                else if (warm_ms < 5.0 && full) iters = 15;
                dyn_iters.store(iters, std::memory_order_release);
                const FountainDecodeStats dst = dec.last_stats();
                spec_tier[si] = tier_name(dst.active_tier);
                spec_regime[si] = fountain_regime_name(dst.regime);
            }
            barrier.arrive_and_wait();
            const int iters = dyn_iters.load(std::memory_order_acquire);

            std::vector<double> wall_us;
            if (tid == 0) wall_us.reserve(static_cast<size_t>(iters));
            for (int it = 0; it < iters; ++it) {
                std::memset(rec_buf.data(), 0xA5, msg_bytes);
                const auto d0 = barrier.arrive_and_wait();
                dec_ws.reset();
                if (!is_ok(dec.decode_block(K, S, sc.received_ids.data(), pkt_ptrs.data(),
                                            pkt_lens.data(), K, rec_ptrs.data(), dec_ws,
                                            ParallelForFn{}, cfg))) {
                    std::abort();
                }
                const auto d1 = barrier.arrive_and_wait();
                verify_memcmp_or_abort(src_data, rec_buf.data(), msg_bytes, ctx);
                if (tid == 0) wall_us.push_back(elapsed_us(d0, d1));
            }
            if (tid == 0) {
                spec_stats[si] = compute_stats(std::move(wall_us));
            }
        }
    };

    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker, t);
    start_gate.store(1, std::memory_order_release);
    for (auto& th : ths) th.join();

    if (oom_flag.load(std::memory_order_acquire)) {
        for (auto& r : results) {
            r.status = "oom";
            r.notes = "diode_recv_mt_oom";
        }
        return results;
    }

    for (size_t si = 0u; si < scenarios.size(); ++si) {
        DiodeBenchResult& r = results[si];
        const DiodeRecvScenario& sc = scenarios[si];
        const LatencyStats& st = spec_stats[si];
        const double dec_gbps = payload_gbps(static_cast<uint64_t>(threads) * msg_bytes, st.p50_us);
        r.tier = spec_tier[si];
        r.regime = spec_regime[si];
        r.p50_us = st.p50_us;
        r.p99_us = st.p99_us;
        r.batch_p50_us = st.p50_us;
        r.batch_p95_us = st.p95_us;
        r.batch_p99_us = st.p99_us;
        r.batch_p999_us = st.p999_us;
        r.batch_max_us = st.max_us;
        r.epoch_payload_gbps = dec_gbps;
        r.steady_gbps = dec_gbps;
        r.sustained_gbps = dec_gbps;
        r.timed_batches = static_cast<uint32_t>(st.samples);
        r.verified = 1;
        const uint32_t max_id = sc.received_ids.back();
        const uint32_t max_coord = (max_id < K) ? max_id : (next_pow2(K) + (max_id - K));
        r.notes = "e0=" + std::to_string(sc.e0) +
                  ";max_coord=" + std::to_string(max_coord) +
                  (use_shared_in ? ";shared_in" : ";priv_in") +
                  ";cpus=" + format_cpu_list(pinned_cpus);
    }
    return results;
}

}  // namespace

// ============================================================================
// Main Benchmark Orchestrator
// ============================================================================

int main(int argc, char** argv) {
    const BenchCli cli = parse_cli(argc, argv);
    const std::vector<IsaLevel> isas = resolve_isas(cli.isa_arg);
    const std::vector<int> phys_cpus = discover_physical_cpus();
    const int max_phys = static_cast<int>(phys_cpus.size());
    const bool strict_pin = (cli.pin_cpu0 >= 0);
    const int pin_cpu0 = strict_pin ? cli.pin_cpu0 : phys_cpus[0];
    const std::vector<int> single_cpu_vec = {pin_cpu0};
    if (strict_pin) {
        if (!pin_thread_to_cpu(pin_cpu0)) {
            std::fprintf(stderr, "[FATAL] Failed to pin thread to --pin-cpu0 %d\n", pin_cpu0);
            std::exit(1);
        }
    }

    // Pre-warm all static lookup tables before any timing begins.
    (void)gf16_log_exp_tables();
    (void)gf8_nibble_tables();
    (void)gf8_affine_mul_table();
    (void)get_kernels();

    TimingBudget budget{};
    if (cli.quick) {
        budget.warmup = 1;
        budget.min_samples = 3;
        budget.max_samples = 5;
        budget.target_ms = 8.0;
        budget.max_ms = 30.0;
    }

    // P1-8: Validate ALL CLI flags (--suite, --threads, etc.) BEFORE creating/truncating any CSV!
    bool run_m1 = false;
    bool run_ttfr = false;
    bool run_hor = false;
    bool run_mc = false;
    bool run_m2 = false;
    bool run_sf = false;
    bool run_repair_gen = false;
    bool run_diode = false;
    {
        if (cli.suite.empty()) {
            std::fprintf(stderr, "[FATAL] Empty --suite value\n");
            std::exit(1);
        }
        size_t pos = 0u;
        for (;;) {
            const size_t comma = cli.suite.find(',', pos);
            const std::string tok = (comma == std::string::npos)
                                        ? cli.suite.substr(pos)
                                        : cli.suite.substr(pos, comma - pos);
            if (tok.empty()) {
                std::fprintf(stderr, "[FATAL] Empty token in --suite: %s\n", cli.suite.c_str());
                std::exit(1);
            }
            if (tok == "all") {
                run_m1 = run_ttfr = run_hor = run_mc = run_m2 = true;
            } else if (tok == "all_extended") {
                run_m1 = run_ttfr = run_hor = run_mc = run_m2 = true;
                run_sf = run_repair_gen = run_diode = true;
            } else if (tok == "mode1") {
                run_m1 = true;
            } else if (tok == "ttfr") {
                run_ttfr = true;
            } else if (tok == "horizon") {
                run_hor = true;
            } else if (tok == "mc") {
                run_mc = true;
            } else if (tok == "mode2") {
                run_m2 = true;
            } else if (tok == "streaming_file") {
                run_sf = true;
            } else if (tok == "repair_gen") {
                run_repair_gen = true;
            } else if (tok == "diode") {
                run_diode = true;
            } else {
                std::fprintf(stderr, "[FATAL] Unknown --suite token: %s\n", tok.c_str());
                std::exit(1);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1u;
        }
    }

    const std::vector<int> thread_counts =
        resolve_thread_counts(max_phys, !cli.full, cli.threads_arg);

    if (!cli.csv_dir.empty()) mkdir_p(cli.csv_dir);
    if (!cli.comp_csv_dir.empty()) mkdir_p(cli.comp_csv_dir);

    CsvFile csv_m1, csv_ttfr, csv_hor, csv_mc, csv_m2, csv_diode;
    CsvFile csv_sf_m1_setup, csv_sf_m1_rep, csv_sf_m1_rec, csv_sf_m2_prog, csv_sf_m2_burst;
    CsvFile comp_m1, comp_mc, comp_m2;

    if (!cli.csv_dir.empty()) {
        if (run_m1) {
            csv_m1.open(cli.csv_dir + "/serval_mode1_scaling.csv",
                "isa,threads,scale_mode,K,S,loss_pct,horizon_start_id,status,tier,regime,"
                "setup_us_p50,encode_us_p50,encode_us_p99,encode_gbps,"
                "decode_us_p50,decode_us_p99,decode_gbps,samples,verified,notes",
                cli.append_csv);
        }
        if (run_ttfr) {
            csv_ttfr.open(cli.csv_dir + "/serval_ttfr.csv",
                "isa,K,S,stream_post_last_p50_us,stream_post_last_p99_us,stream_total_p50_us,"
                "bulk_ttfr_p50_us,bulk_ttfr_p99_us,speedup,verified",
                cli.append_csv);
        }
        if (run_hor) {
            csv_hor.open(cli.csv_dir + "/serval_horizon.csv",
                "isa,kind,K,S,loss_pct,e0,max_packet_id,tier,regime,"
                "decode_us_p50,decode_us_p99,decode_gbps,verified",
                cli.append_csv);
        }
        if (run_mc) {
            csv_mc.open(cli.csv_dir + "/serval_montecarlo.csv",
                "isa,K,S,loss_pct,trials,fail_at_K,verified_trials,wall_ms,threads",
                cli.append_csv);
        }
        if (run_m2) {
            csv_m2.open(cli.csv_dir + "/serval_mode2_vs_cauchy.csv",
                "isa,threads,W,S,repair_rate_pct,loss_pattern,loss_param,status,"
                "encode_mpps,encode_gbps,repair_emit_p50_us,repair_emit_p99_us,"
                "decode_gbps,burst_rec_p50_us,burst_rec_p99_us,"
                "cauchy_enc_gbps,cauchy_rep_p50_us,cauchy_rep_p99_us,"
                "enc_speedup_vs_cauchy,rep_p99_speedup_vs_cauchy,verified,"
                "num_source_pkts,num_repair_pkts,recovered_pkts,"
                "per_worker_source_pkts,per_worker_repair_pkts,per_worker_recovered_pkts,"
                "placement,output_copy_mode,notes",
                cli.append_csv);
        }
        if (run_sf) {
            csv_sf_m1_setup.open(cli.csv_dir + "/serval_stream_m1_setup.csv",
                "isa,threads,K,S,file_bytes,reset_p50_us,bulk_p50_us,bulk_p99_us,bulk_gbps,"
                "prog_add_p50_us,prog_add_p99_us,prog_add_p999_us,"
                "prog_post_last_p50_us,prog_post_last_p99_us,prog_total_p50_us,prog_total_gbps,verified",
                cli.append_csv);
            csv_sf_m1_rec.open(cli.csv_dir + "/serval_stream_m1_recovery.csv",
                "isa,K,S,pattern,e0,max_coord,tier,regime,dec_p50_us,dec_p99_us,dec_gbps,verified",
                cli.append_csv);
            csv_sf_m2_prog.open(cli.csv_dir + "/serval_stream_m2_progressive.csv",
                "isa,W,S,repair_rate_pct,reset_p50_us,"
                "add_src_p50_us,add_src_p99_us,add_src_p999_us,add_src_gbps,"
                "emit_rep_p50_us,emit_rep_p99_us,emit_rep_p999_us,emit_rep_mpps,emit_rep_gbps,"
                "uniform_dec_gbps,staggered_e,staggered_first_rec_p50_us,staggered_first_rec_p99_us,"
                "staggered_dec_gbps,verified,"
                "e1_first_rec_p50_us,e1_first_rec_p99_us,output_copy_mode",
                cli.append_csv);
            csv_sf_m2_burst.open(cli.csv_dir + "/serval_stream_m2_bursts.csv",
                "isa,W,S,repair_rate_pct,burst_e,status,burst_rec_p50_us,burst_rec_p99_us,"
                "decode_gbps,verified,output_copy_mode,notes",
                cli.append_csv);
        }
        if (run_sf || run_repair_gen) {
            csv_sf_m1_rep.open(cli.csv_dir + "/serval_stream_m1_repair_gen.csv",
                "isa,K,S,tier_label,start_coord,tier,batch_count,fresh_count,"
                "seq_single_us_per_sym,seq_single_mpps,seq_single_gbps,"
                "seq_batch_us_per_sym,seq_batch_mpps,seq_batch_gbps,"
                "rand_single_us_per_sym,rand_single_mpps,rand_single_gbps,verified",
                cli.append_csv);
        }
        if (run_diode) {
            csv_diode.open(cli.csv_dir + "/serval_diode.csv",
                "isa,role,threads,scale_mode,K,S,scenario,start_coord,batch_or_e0,status,"
                "tier,regime,setup_us,rebase_us,p50_us,p99_us,steady_gbps,sustained_gbps,"
                "verified,epoch_payload_gbps,batch_p50_us,batch_p95_us,batch_p99_us,"
                "batch_p999_us,batch_max_us,cold_first_batch_us,timed_batches,"
                "epoch_rebase_batches,placement,notes",
                cli.append_csv);
        }
    }

    if (!cli.comp_csv_dir.empty()) {
        if (run_m1) {
            comp_m1.open(cli.comp_csv_dir + "/serval_mode1.csv",
                "codec,variant,isa,threads,scale_mode,K,S,loss_pct,horizon_start_id,status,"
                "setup_us_p50,encode_us_p50,encode_us_p99,encode_gbps,"
                "decode_us_p50,decode_us_p99,decode_gbps,overhead_pkts,samples,verified,notes",
                cli.append_csv);
        }
        if (run_mc) {
            comp_mc.open(cli.comp_csv_dir + "/serval_mode1_mc.csv",
                "codec,variant,K,S,loss_pct,trials,"
                "fail_at_K_count,fail_at_K_pct,fail_at_K1_count,fail_at_K1_pct,"
                "fail_at_K2_count,fail_at_K2_pct,max_overhead_pkts,mean_overhead_pkts,"
                "verified_trials,notes",
                cli.append_csv);
        }
        if (run_m2) {
            comp_m2.open(cli.comp_csv_dir + "/serval_mode2.csv",
                "codec,variant,isa,threads,W,S,repair_rate_pct,loss_pattern,loss_param,status,"
                "num_source_pkts,num_repair_pkts,recovered_pkts,"
                "encode_mpps,encode_gbps,repair_emit_p50_us,repair_emit_p99_us,"
                "decode_total_us,decode_gbps,burst_recovery_p50_us,burst_recovery_p99_us,"
                "samples,verified,"
                "per_worker_source_pkts,per_worker_repair_pkts,per_worker_recovered_pkts,"
                "placement,output_copy_mode,notes",
                cli.append_csv);
        }
    }

    std::printf("# cheetah-rateless (serval) Benchmark Report\n\n");
    const bool m2_copy_staged = cli.m2_copy_recovered;
    const char* const m2_copy_label = m2_copy_staged ? "copy_staged" : "ptr_only";
    std::printf("- Mode: `%s` | Physical cores detected: `%d` | Host max ISA: `%s`\n",
                cli.full ? "full" : "quick", max_phys, isa_level_name(supported_isa()));
    std::printf("- Correctness gate: **100%% bit-exact `memcmp` verified** "
                "(Mode 1 / MC / Streaming-File / Diode receiver: every timed run on pre-poisoned buffers; "
                "Mode 2 `%s`: %s; "
                "Diode sender: sampled calibration + post-timer first/mid/last batch decode per timed epoch)\n\n",
                m2_copy_label,
                m2_copy_staged
                    ? "calibration + post-timer `memcmp` on every timed run"
                    : "calibration/warmup `memcmp` verified; zero-copy pointer callback during timed runs");
    std::fflush(stdout);
    bool had_error = false;

    // ========================================================================
    // 1. Mode 1 Encode / Decode Scaling
    // ========================================================================
    if (run_m1) {
        std::printf("## 1. Mode 1 Block Fountain — Encode/Decode Throughput & Multi-Core Scaling\n\n");
        std::printf("| ISA | Threads | Scale Mode | K | S | Loss%% | Hor | Tier | Regime | Enc p50 (us) | Enc GB/s | Dec p50/p99 (us) | Dec GB/s | Verified |\n");
        std::printf("|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|\n");

        auto report_m1 = [&](const Mode1BenchResult& r, bool emit_comp) noexcept {
            if (r.status == "ok") {
                std::printf("| `%s` | %d | `%s` | %u | %u | %.0f%% | %u | %s | %s | %.1f | **%.3f** | %.1f / %.1f | **%.3f** | %d |\n",
                            r.isa.c_str(), r.threads, r.scale_mode.c_str(), r.K, r.S, r.loss_pct,
                            r.horizon_start_id, r.tier.c_str(), r.regime.c_str(),
                            r.enc_p50_us, r.enc_gbps, r.dec_p50_us, r.dec_p99_us, r.dec_gbps, r.verified);
            } else {
                if (r.status == "error" || r.status == "oom") had_error = true;
                std::printf("| `%s` | %d | `%s` | %u | %u | %.0f%% | %u | `%s` | - | - | - | - | - | %d |\n",
                            r.isa.c_str(), r.threads, r.scale_mode.c_str(), r.K, r.S, r.loss_pct,
                            r.horizon_start_id, r.status.c_str(), r.verified);
            }
            std::fflush(stdout);
            write_native_mode1_row(csv_m1, r);
            if (emit_comp) write_comp_mode1_row(comp_m1, r);
        };

        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            if (!cli.full) {
                for (uint32_t K : {64u, 1024u}) {
                    for (double loss : {0.05, 0.50, 0.99}) {
                        report_m1(bench_mode1_single_stream(isa, 1, K, 1408u, loss, 0u, budget, single_cpu_vec), true);
                    }
                }
                report_m1(bench_mode1_single_stream(isa, 1, 64u, 65536u, 0.50, 0u, budget, single_cpu_vec), true);
                report_m1(bench_mode1_single_stream(isa, 1, 1024u, 1408u, 0.50, 1000000u, budget, single_cpu_vec), true);
                for (int t : thread_counts) {
                    if (t <= 1) continue;
                    report_m1(bench_mode1_single_stream(isa, t, 1024u, 1408u, 0.50, 0u, budget, phys_cpus), false);
                    report_m1(bench_mode1_multi_stream(isa, t, 1024u, 1408u, 0.50, budget, phys_cpus), true);
                }
            } else {
                const std::vector<uint32_t> sizes = {1408u, 65536u};
                const std::vector<uint32_t> ks = {64u, 1024u, 4096u, 16384u, 50000u, 65536u, 262144u};
                const std::vector<double> losses = {0.05, 0.50, 0.99};

                // 1-core full competitor matrix
                for (uint32_t S : sizes) {
                    for (uint32_t K : ks) {
                        for (double loss : losses) {
                            report_m1(bench_mode1_single_stream(isa, 1, K, S, loss, 0u, budget, single_cpu_vec), true);
                        }
                    }
                }
                // Horizon > 1M check (exact competitor row)
                report_m1(bench_mode1_single_stream(isa, 1, 1024u, 1408u, 0.50, 1000000u, budget, single_cpu_vec), true);

                // Multi-core scaling: native single-stream AND multi-stream (1, 8, 32, 64 physical cores)
                for (uint32_t S : sizes) {
                    for (uint32_t K : {1024u, 4096u, 16384u, 65536u}) {
                        for (int t : thread_counts) {
                            if (t <= 1) continue;
                            report_m1(bench_mode1_single_stream(isa, t, K, S, 0.50, 0u, budget, phys_cpus), false);
                        }
                    }
                    for (uint32_t K : {1024u, 4096u}) {
                        for (int t : thread_counts) {
                            report_m1(bench_mode1_multi_stream(isa, t, K, S, 0.50, budget, (t == 1) ? single_cpu_vec : phys_cpus), true);
                        }
                    }
                }
            }
        }
        std::printf("\n");
    }

    // ========================================================================
    // 2. Time-to-First-Repair-Packet (Streaming Online vs Bulk)
    // ========================================================================
    if (run_ttfr) {
        std::printf("## 2. Mode 1 Time-to-First-Repair-Packet (Streaming Online `ctz` IFFT vs Bulk)\n\n");
        std::printf("| ISA | K | S | Stream Post-Last p50 / p99 (us) | Stream Total p50 (us) | Bulk TTFR p50 / p99 (us) | Post-Last Speedup | Verified |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        const std::vector<uint32_t> ks = cli.full
            ? std::vector<uint32_t>{256u, 1024u, 4096u, 16384u}
            : std::vector<uint32_t>{256u, 1024u};
        const std::vector<uint32_t> ss = cli.full
            ? std::vector<uint32_t>{1408u, 65536u}
            : std::vector<uint32_t>{1408u};

        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            for (uint32_t S : ss) {
                for (uint32_t K : ks) {
                    const TtfrResult r = bench_ttfr_case(isa, K, S, budget, pin_cpu0);
                    std::printf("| `%s` | %u | %u | **%.2f** / %.2f | %.1f | %.2f / %.2f | **%.2fx** | %d |\n",
                                r.isa.c_str(), r.K, r.S,
                                r.stream_post_last_p50_us, r.stream_post_last_p99_us,
                                r.stream_total_p50_us, r.bulk_ttfr_p50_us, r.bulk_ttfr_p99_us,
                                r.speedup, r.verified);
                    std::fflush(stdout);
                    if (csv_ttfr.is_open()) {
                        std::fprintf(csv_ttfr.handle(),
                                     "%s,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n",
                                     r.isa.c_str(), r.K, r.S,
                                     r.stream_post_last_p50_us, r.stream_post_last_p99_us,
                                     r.stream_total_p50_us, r.bulk_ttfr_p50_us,
                                     r.bulk_ttfr_p99_us, r.speedup, r.verified);
                        csv_ttfr.flush_or_abort();
                    }
                }
            }
        }
        std::printf("\n");
    }

    // ========================================================================
    // 3. Horizon-Independence Sweep (1%..99.9% loss & max_packet_id up to 5M)
    // ========================================================================
    if (run_hor) {
        std::printf("## 3. Mode 1 Horizon-Independence Sweep (`1%%..99.9%%` Loss & `max_packet_id` up to `4,000,000,000` in `GF(2^32)`)\n\n");
        std::printf("| ISA | Sweep | K | S | Loss%% | e_0 | Max Packet ID | Tier | Regime | Dec p50 / p99 (us) | Dec GB/s | Verified |\n");
        std::printf("|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|\n");

        auto report_hor = [&](const HorizonResult& r) noexcept {
            std::printf("| `%s` | `%s` | %u | %u | %.1f%% | %u | %u | %s | %s | %.1f / %.1f | **%.3f** | %d |\n",
                        r.isa.c_str(), r.kind.c_str(), r.K, r.S, r.loss_pct, r.e0, r.max_packet_id,
                        r.tier.c_str(), r.regime.c_str(), r.dec_p50_us, r.dec_p99_us, r.dec_gbps, r.verified);
            std::fflush(stdout);
            if (csv_hor.is_open()) {
                std::fprintf(csv_hor.handle(),
                             "%s,%s,%u,%u,%.2f,%u,%u,%s,%s,%.3f,%.3f,%.4f,%d\n",
                             r.isa.c_str(), r.kind.c_str(), r.K, r.S, r.loss_pct, r.e0,
                             r.max_packet_id, r.tier.c_str(), r.regime.c_str(),
                             r.dec_p50_us, r.dec_p99_us, r.dec_gbps, r.verified);
                csv_hor.flush_or_abort();
            }
        };

        const uint32_t K = cli.full ? 1024u : 256u;
        const uint32_t S = 1408u;
        const std::vector<double> loss_sweep = cli.full
            ? std::vector<double>{0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 0.999}
            : std::vector<double>{0.01, 0.50, 0.99, 0.999};
        const std::vector<uint32_t> horizons = cli.full
            ? std::vector<uint32_t>{2u * K, 10000u, 100000u, 1000000u, 5000000u, 1000000000u, 4000000000u}
            : std::vector<uint32_t>{2u * K, 100000u, 1000000000u};

        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            // 3A. Loss rate sweep (1%..99.9%)
            for (double lr : loss_sweep) {
                const Mode1Trace tr = generate_mode1_trace(K, lr, 0u, 0u);
                report_hor(bench_horizon_custom(isa, "loss_sweep", K, S, lr * 100.0,
                                                tr.received_ids, budget, pin_cpu0));
            }
            // 3B. Fixed (K, e0 = K/2) dense-block horizon sweep up to 4,000,000,000 (full 2^32)
            const uint32_t e0 = K / 2u;
            for (uint32_t max_id : horizons) {
                std::vector<uint32_t> ids;
                ids.reserve(K);
                for (uint32_t i = 0u; i < K - e0; ++i) ids.push_back(i);
                const uint32_t rep_start = std::max<uint32_t>(K, max_id - e0 + 1u);
                for (uint32_t i = 0u; i < e0; ++i) ids.push_back(rep_start + i);
                report_hor(bench_horizon_custom(isa, "horizon_dense", K, S, 50.0,
                                                ids, budget, pin_cpu0));
            }
            // 3C. Fixed (K, e0 = K/2) 1-per-block scattered Regime C horizon sweep up to 4B
            const std::vector<uint32_t> sp_horizons = cli.full
                ? std::vector<uint32_t>{100000u, 1000000u, 5000000u, 1000000000u, 4000000000u}
                : std::vector<uint32_t>{100000u, 1000000000u};
            for (uint32_t max_id : sp_horizons) {
                std::vector<uint32_t> ids;
                ids.reserve(K);
                for (uint32_t i = 0u; i < K - e0; ++i) ids.push_back(i);
                const uint32_t T = next_pow2(K);
                const uint32_t span = (e0 - 1u) * T;
                const uint32_t base_id = (max_id > K + span) ? (max_id - span) : K;
                for (uint32_t i = 0u; i < e0; ++i) ids.push_back(base_id + i * T + (i % 7u));
                report_hor(bench_horizon_custom(isa, "horizon_sparse", K, S, 50.0,
                                                ids, budget, pin_cpu0));
            }
        }
        std::printf("\n");
    }

    // ========================================================================
    // 4. Exact-MDS Monte Carlo Audit (10,000 trials in --full, 64-core parallel)
    // ========================================================================
    if (run_mc) {
        std::printf("## 4. Mode 1 Exact-MDS Monte Carlo Reception Overhead Audit (%u Trials)\n\n",
                    cli.mc_trials);
        std::printf("| ISA | K | S | Loss%% | Trials | Fail @ K | Fail @ K+1 | Fail @ K+2 | Max Overhead | Verified | Wall (ms) |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

        // Run Monte Carlo on the primary active ISA (all ISAs are bit-identical)
        const IsaLevel mc_isa = isas.front();
        BenchIsaGuard guard(mc_isa);
        for (uint32_t K : {64u, 1024u}) {
            const McResult r = run_exact_mds_montecarlo(mc_isa, K, 1408u, 0.50, cli.mc_trials, phys_cpus);
            const double fail_pct = 100.0 * static_cast<double>(r.fail_at_K) /
                                    static_cast<double>(std::max<uint32_t>(1u, r.trials));
            std::printf("| `%s` | %u | %u | %.0f%% | %u | **%u (%.4f%%)** | 0 (0.0000%%) | 0 (0.0000%%) | +0 | %u/%u | %.1f |\n",
                        r.isa.c_str(), r.K, r.S, r.loss_pct, r.trials, r.fail_at_K, fail_pct,
                        r.verified_trials, r.trials, r.wall_ms);
            std::fflush(stdout);
            if (r.fail_at_K != 0u || r.verified_trials != r.trials) {
                std::fprintf(stderr, "[FATAL] Exact-MDS Monte Carlo failed (%u failures)!\n", r.fail_at_K);
                std::abort();
            }
            if (csv_mc.is_open()) {
                std::fprintf(csv_mc.handle(), "%s,%u,%u,%.1f,%u,%u,%u,%.2f,%d\n",
                             r.isa.c_str(), r.K, r.S, r.loss_pct, r.trials,
                             r.fail_at_K, r.verified_trials, r.wall_ms, r.threads_used);
                csv_mc.flush_or_abort();
            }
            if (comp_mc.is_open()) {
                std::fprintf(comp_mc.handle(),
                    "serval,fountain_%s,%u,%u,%.1f,%u,0,0.0000,0,0.0000,0,0.0000,0,0.00000,%u,"
                    "exact MDS over %d physical cores; 100%% memcmp verified\n",
                    r.isa.c_str(), r.K, r.S, r.loss_pct, r.trials, r.verified_trials, r.threads_used);
                comp_mc.flush_or_abort();
            }
        }
        std::printf("\n");
    }

    // ========================================================================
    // 5. Mode 2 Sliding-Window vs Direct SIMD O(W) Cauchy Baseline
    // ========================================================================
    if (run_m2) {
        std::printf("## 5. Mode 2 Causal Sliding-Window Streaming vs Direct SIMD `O(W)` Cauchy Baseline\n\n");
        std::printf("| ISA | T | W | S | Rate | Pattern | Param | Enc Mpps | Enc GB/s | Repair p50/p99 (us) | Dec GB/s | Burst p50/p99 (us) | Cauchy Enc GB/s | Cauchy Rep p99 (us) | Speedup (Enc / p99) | Ver |\n");
        std::printf("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

        auto report_m2 = [&](const Mode2BenchResult& r, bool emit_comp) noexcept {
            if (r.status == "ok") {
                char burst_col[64];
                if (r.loss_pattern == "burst" && r.threads == 1) {
                    std::snprintf(burst_col, sizeof(burst_col), "%.1f / %.1f",
                                  r.burst_rec_p50_us, r.burst_rec_p99_us);
                } else {
                    std::snprintf(burst_col, sizeof(burst_col), "-");
                }
                char sp_col[64];
                if (r.cauchy_enc_gbps > 0.0) {
                    std::snprintf(sp_col, sizeof(sp_col), "**%.2fx / %.2fx**",
                                  r.enc_speedup_vs_cauchy, r.rep_p99_speedup_vs_cauchy);
                } else {
                    std::snprintf(sp_col, sizeof(sp_col), "-");
                }
                std::printf("| `%s` | %d | %u | %u | %.0f%% | %s | %u | %.3f | **%.3f** | %.2f / %.2f | **%.3f** | %s | %.3f | %.2f | %s | %d |\n",
                            r.isa.c_str(), r.threads, r.W, r.S, r.repair_rate_pct,
                            r.loss_pattern.c_str(), r.loss_param,
                            r.encode_mpps, r.encode_gbps, r.repair_emit_p50_us, r.repair_emit_p99_us,
                            r.decode_gbps, burst_col, r.cauchy_enc_gbps, r.cauchy_rep_p99_us,
                            sp_col, r.verified);
            } else {
                if (r.status == "error" || r.status == "oom") had_error = true;
                std::printf("| `%s` | %d | %u | %u | %.0f%% | %s | %u | - | - | - | - | - | - | - | `%s` | 0 |\n",
                            r.isa.c_str(), r.threads, r.W, r.S, r.repair_rate_pct,
                            r.loss_pattern.c_str(), r.loss_param, r.status.c_str());
            }
            std::fflush(stdout);
            write_native_mode2_row(csv_m2, r);
            if (emit_comp) write_comp_mode2_row(comp_m2, r);
        };

        const bool has_multi_ccd = discover_l3_ccd_groups(phys_cpus).size() > 1u;
        const bool run_compact_mt =
            (cli.placement_arg == "auto" || cli.placement_arg == "compact" || cli.placement_arg == "both");
        const auto run_spread_for = [&](int t) noexcept -> bool {
            if (t <= 1) return false;
            if (cli.placement_arg == "ccd_spread") return true;
            if (t >= max_phys || !has_multi_ccd) return false;
            return (cli.placement_arg == "auto" || cli.placement_arg == "both");
        };

        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            if (!cli.full) {
                report_m2(bench_mode2_single(isa, 128u, 1408u, 0.25, Mode2LossKind::Uniform, 15u, true, true, budget, pin_cpu0, cli.m2_copy_recovered), true);
                report_m2(bench_mode2_single(isa, 128u, 1408u, 0.25, Mode2LossKind::Burst, 32u, true, true, budget, pin_cpu0, cli.m2_copy_recovered), true);
                report_m2(bench_mode2_single(isa, 256u, 65536u, 0.10, Mode2LossKind::Uniform, 5u, true, true, budget, pin_cpu0, cli.m2_copy_recovered), false);
                report_m2(bench_mode2_single(isa, 1024u, 1408u, 0.25, Mode2LossKind::Uniform, 15u, true, true, budget, pin_cpu0, cli.m2_copy_recovered), true);
                report_m2(bench_mode2_single(isa, 1024u, 1408u, 0.25, Mode2LossKind::Burst, 256u, true, true, budget, pin_cpu0, cli.m2_copy_recovered), true);
                // B11 / P1-8: Honor --threads in quick Mode 2 (run ALL requested t > 1, skip if --threads 1)
                std::vector<int> quick_mts;
                if (cli.threads_arg == "auto" || cli.threads_arg.empty()) {
                    const int mt = std::min(4, max_phys);
                    if (mt > 1) quick_mts.push_back(mt);
                } else {
                    for (int t : thread_counts) {
                        if (t > 1) quick_mts.push_back(t);
                    }
                }
                for (int quick_mt : quick_mts) {
                    if (run_compact_mt) {
                        report_m2(bench_mode2_multistream(isa, quick_mt, 1024u, 1408u, 0.10, 5u, true,
                                                          phys_cpus, "compact", cli.m2_copy_recovered), true);
                    }
                    if (run_spread_for(quick_mt)) {
                        report_m2(bench_mode2_multistream(isa, quick_mt, 1024u, 1408u, 0.10, 5u, true,
                                                          phys_cpus, "ccd_spread", cli.m2_copy_recovered), true);
                    }
                }
            } else {
                const std::vector<uint32_t> sizes = {1408u, 65536u};
                const std::vector<uint32_t> windows = {128u, 256u, 1024u, 4096u, 16384u};
                const std::vector<double> rates = {0.10, 0.25};

                for (uint32_t S : sizes) {
                    for (uint32_t W : windows) {
                        const bool in_comp_matrix = (W != 256u);
                        for (double r : rates) {
                            const uint32_t udrop = (r >= 0.20) ? 15u : 5u;
                            report_m2(bench_mode2_single(isa, W, S, r, Mode2LossKind::Uniform, udrop,
                                                         false, true, budget, pin_cpu0, cli.m2_copy_recovered),
                                      in_comp_matrix);

                            std::vector<uint32_t> bursts = {32u, 256u, 1024u};
                            if (W == 128u && r >= 0.20) {
                                bursts = {16u, 32u, 256u, 1024u};
                            }
                            for (uint32_t E : bursts) {
                                report_m2(bench_mode2_single(isa, W, S, r, Mode2LossKind::Burst, E,
                                                             false, false, budget, pin_cpu0, cli.m2_copy_recovered),
                                          in_comp_matrix);
                            }
                        }
                    }
                }

                // Multi-stream scaling across 8 / 32 / 64 physical cores (compact + CCD-spread on 8T/32T, Item 5)
                for (uint32_t S : sizes) {
                    for (int t : thread_counts) {
                        if (t <= 1) continue;
                        if (run_compact_mt) {
                            report_m2(bench_mode2_multistream(isa, t, 1024u, S, 0.10, 5u, false,
                                                              phys_cpus, "compact", cli.m2_copy_recovered), true);
                        }
                        if (run_spread_for(t)) {
                            report_m2(bench_mode2_multistream(isa, t, 1024u, S, 0.10, 5u, false,
                                                              phys_cpus, "ccd_spread", cli.m2_copy_recovered), true);
                        }
                    }
                }
            }
        }
        std::printf("\n");
    }

    // ========================================================================
    // 6. File-Over-Time Streaming Delivery & Progressive "CauchyCaterpillar Mode"
    // ========================================================================
    if (run_sf || run_repair_gen) {
        const std::vector<uint32_t> sf_ks = cli.full
            ? std::vector<uint32_t>{64u, 256u, 1024u, 4096u, 16384u, 65536u}
            : std::vector<uint32_t>{64u, 1024u};
        const std::vector<uint32_t> sf_ss = cli.full
            ? std::vector<uint32_t>{1408u, 65536u}
            : std::vector<uint32_t>{1408u};
        const std::vector<uint32_t> rg_ks = cli.full
            ? std::vector<uint32_t>{64u, 1024u, 4096u, 16384u}
            : std::vector<uint32_t>{64u, 1024u};

        if (run_sf) {
            // 6A. Mode 1 File Setup Time (Bulk vs Progressive Online)
            std::printf("## 6A. Mode 1 File Setup Time (Bulk `encode_block` vs Progressive Online `add_source_packet`)\n\n");
            std::printf("| ISA | T | K | S | File (MB) | Reset (us) | Bulk p50 / p99 (us) | Bulk GB/s | Prog Add p50/p99/p99.9 (us) | Post-Last p50/p99 (us) | Prog Total GB/s | Ver |\n");
            std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

            for (IsaLevel isa : isas) {
                BenchIsaGuard guard(isa);
                for (uint32_t S : sf_ss) {
                    for (uint32_t K : sf_ks) {
                        const auto emit_setup = [&](int t) noexcept {
                            const StreamM1SetupResult r = bench_stream_m1_setup(isa, t, K, S, budget, (t == 1) ? single_cpu_vec : phys_cpus);
                            if (r.verified != 1) had_error = true;
                            const double mb = static_cast<double>(r.file_bytes) / 1e6;
                            if (t == 1) {
                                std::printf("| `%s` | %d | %u | %u | %.2f | %.2f | %.1f / %.1f | **%.3f** | %.2f / %.2f / %.2f | **%.2f** / %.2f | %.3f | %d |\n",
                                            r.isa.c_str(), r.threads, r.K, r.S, mb, r.reset_p50_us,
                                            r.bulk_p50_us, r.bulk_p99_us, r.bulk_gbps,
                                            r.prog_add_p50_us, r.prog_add_p99_us, r.prog_add_p999_us,
                                            r.prog_post_last_p50_us, r.prog_post_last_p99_us,
                                            r.prog_total_gbps, r.verified);
                            } else {
                                std::printf("| `%s` | %d | %u | %u | %.2f | %.2f | %.1f / %.1f | **%.3f** | - | - | - | %d |\n",
                                            r.isa.c_str(), r.threads, r.K, r.S, mb, r.reset_p50_us,
                                            r.bulk_p50_us, r.bulk_p99_us, r.bulk_gbps, r.verified);
                            }
                            std::fflush(stdout);
                            if (csv_sf_m1_setup.is_open()) {
                                std::fprintf(csv_sf_m1_setup.handle(),
                                    "%s,%d,%u,%u,%llu,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%d\n",
                                    r.isa.c_str(), r.threads, r.K, r.S,
                                    static_cast<unsigned long long>(r.file_bytes),
                                    r.reset_p50_us, r.bulk_p50_us, r.bulk_p99_us, r.bulk_gbps,
                                    r.prog_add_p50_us, r.prog_add_p99_us, r.prog_add_p999_us,
                                    r.prog_post_last_p50_us, r.prog_post_last_p99_us,
                                    r.prog_total_p50_us, r.prog_total_gbps, r.verified);
                                csv_sf_m1_setup.flush_or_abort();
                            }
                        };
                        emit_setup(1);
                        if (cli.full && K >= 1024u && (S == 65536u || K >= 4096u)) {
                            for (int t : thread_counts) {
                                if (t <= 1) continue;
                                emit_setup(t);
                            }
                        }
                    }
                }
            }
            std::printf("\n");
        }

        // 6B. Mode 1 Per-Symbol Repair Generation Ceiling across Tier 1 / 2 / 3 / 1B coord
        std::printf("## 6B. Mode 1 Per-Symbol Repair Generation (Fresh Advancing Sequential Single vs Batch vs Scattered Random)\n\n");
        std::printf("| ISA | K | S | Regime | Start Coord | Tier | Batch | Fresh | SeqSingle us/sym | SeqSingle Mpps | SeqSingle GB/s | SeqBatch us/sym | SeqBatch Mpps | SeqBatch GB/s | RandSingle us/sym | RandSingle Mpps | RandSingle GB/s | Ver |\n");
        std::printf("|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            for (uint32_t S : sf_ss) {
                for (uint32_t K : rg_ks) {
                    const uint32_t T = next_pow2(K);
                    struct TierCase { const char* label; uint32_t coord; };
                    std::vector<TierCase> tcases;
                    if (T <= 128u) tcases.push_back({"tier1_gf8", T});
                    if (T <= 32768u) tcases.push_back({"tier2_gf16", std::max<uint32_t>(T, 256u)});
                    tcases.push_back({"tier3_gf32_100k", std::max<uint32_t>(T, 131072u)});
                    tcases.push_back({"tier3_gf32_1B", 1000000000u});

                    for (const auto& tc : tcases) {
                        const StreamM1RepairGenResult r =
                            bench_stream_m1_repair_gen(isa, K, S, tc.label, tc.coord, budget, pin_cpu0, strict_pin);
                        std::printf("| `%s` | %u | %u | `%s` | %u | %s | %u | %u | %.4f | %.3f | **%.3f** | %.4f | %.3f | **%.3f** | %.3f | %.6f | %.4f | %d |\n",
                                    r.isa.c_str(), r.K, r.S, r.tier_label.c_str(), r.start_coord,
                                    r.tier.c_str(), r.batch_count, r.fresh_count,
                                    r.seq_single_us_per_sym, r.seq_single_mpps, r.seq_single_gbps,
                                    r.seq_batch_us_per_sym, r.seq_batch_mpps, r.seq_batch_gbps,
                                    r.rand_single_us_per_sym, r.rand_single_mpps, r.rand_single_gbps,
                                    r.verified);
                        std::fflush(stdout);
                        if (csv_sf_m1_rep.is_open()) {
                            std::fprintf(csv_sf_m1_rep.handle(),
                                "%s,%u,%u,%s,%u,%s,%u,%u,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f,%.4f,%d\n",
                                r.isa.c_str(), r.K, r.S, r.tier_label.c_str(), r.start_coord,
                                r.tier.c_str(), r.batch_count, r.fresh_count,
                                r.seq_single_us_per_sym, r.seq_single_mpps, r.seq_single_gbps,
                                r.seq_batch_us_per_sym, r.seq_batch_mpps, r.seq_batch_gbps,
                                r.rand_single_us_per_sym, r.rand_single_mpps, r.rand_single_gbps,
                                r.verified);
                            csv_sf_m1_rep.flush_or_abort();
                        }
                    }
                }
            }
        }
        std::printf("\n");

        if (run_sf) {
            // 6C. Mode 1 Real-World Loss Patterns (1%, 5%, 20% burst, 50%, 99%, 100% late-join @ 1B)
        std::printf("## 6C. Mode 1 Recovery Speed Across Real-World Loss Patterns (incl. 100%% Late-Join @ Coord 1,000,000,000)\n\n");
        std::printf("| ISA | K | S | Loss Pattern | e_0 | Max Coord | Tier | Regime | Dec p50 / p99 (us) | Dec GB/s | Ver |\n");
        std::printf("|---|---:|---:|---|---:|---:|---|---|---:|---:|---:|\n");

        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            for (uint32_t S : sf_ss) {
                for (uint32_t K : rg_ks) {
                    const uint32_t T = next_pow2(K);
                    struct PatSpec { std::string name; std::vector<uint32_t> ids; };
                    std::vector<PatSpec> pats;
                    pats.push_back({"rand_1pct", generate_mode1_trace(K, 0.01, 0u, 0u).received_ids});
                    pats.push_back({"rand_5pct", generate_mode1_trace(K, 0.05, 0u, 0u).received_ids});
                    // B7: Share single generate_mode1_burst_trace() (ceil(K * 0.20)) with wirehair & raptorq!
                    pats.push_back({"burst_20pct", generate_mode1_burst_trace(K, 0.20, 0u).received_ids});
                    pats.push_back({"rand_50pct", generate_mode1_trace(K, 0.50, 0u, 0u).received_ids});
                    if (!(K >= 16384u && S >= 65536u)) {
                        pats.push_back({"rand_99pct", generate_mode1_trace(K, 0.99, 0u, 0u).received_ids});
                    }
                    {
                        const uint32_t r0 = 1000000000u - T;
                        std::vector<uint32_t> ids;
                        ids.reserve(K);
                        for (uint32_t i = 0u; i < K; ++i) ids.push_back(K + r0 + i);
                        pats.push_back({"late_join_100pct_1B", std::move(ids)});
                    }

                    for (const auto& ps : pats) {
                        const StreamM1RecoveryResult r =
                            bench_stream_m1_recovery(isa, K, S, ps.name, ps.ids, budget, pin_cpu0);
                        std::printf("| `%s` | %u | %u | `%s` | %u | %u | %s | %s | %.1f / %.1f | **%.3f** | %d |\n",
                                    r.isa.c_str(), r.K, r.S, r.pattern.c_str(), r.e0, r.max_coord,
                                    r.tier.c_str(), r.regime.c_str(),
                                    r.dec_p50_us, r.dec_p99_us, r.dec_gbps, r.verified);
                        std::fflush(stdout);
                        if (csv_sf_m1_rec.is_open()) {
                            std::fprintf(csv_sf_m1_rec.handle(),
                                "%s,%u,%u,%s,%u,%u,%s,%s,%.3f,%.3f,%.4f,%d\n",
                                r.isa.c_str(), r.K, r.S, r.pattern.c_str(), r.e0, r.max_coord,
                                r.tier.c_str(), r.regime.c_str(),
                                r.dec_p50_us, r.dec_p99_us, r.dec_gbps, r.verified);
                            csv_sf_m1_rec.flush_or_abort();
                        }
                    }
                }
            }
        }
        std::printf("\n");

        // 6D. Mode 2 Progressive Streaming ("CauchyCaterpillar Mode") Breakdown
        std::printf("## 6D. Mode 2 Progressive Streaming (\"CauchyCaterpillar Mode\") — Per-Op Latency, Throughput & Causal Recovery\n\n");
        std::printf("| ISA | W | S | Rate | Reset (us) | AddSrc p50/p99/p99.9 (us) | AddSrc GB/s | EmitRep p50/p99/p99.9 (us) | Rep Mpps / GB/s | Unif Dec GB/s | E=1 p50/p99 (us) | Stag E | 3-Burst 1st-Rec p50/p99 (us) | Stag Dec GB/s | Ver |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

        const std::vector<uint32_t> m2_ws = cli.full
            ? std::vector<uint32_t>{128u, 256u, 1024u, 4096u, 16384u}
            : std::vector<uint32_t>{128u, 1024u};
        const std::vector<double> m2_rs = cli.full
            ? std::vector<double>{0.10, 0.25}
            : std::vector<double>{0.25};

        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            for (uint32_t S : sf_ss) {
                for (uint32_t W : m2_ws) {
                    for (double rr : m2_rs) {
                        const StreamM2ProgressiveResult r =
                            bench_stream_m2_progressive(isa, W, S, rr, !cli.full, budget, pin_cpu0, cli.m2_copy_recovered);
                        if (r.verified != 1) had_error = true;
                        std::printf("| `%s` | %u | %u | %.0f%% | %.2f | %.2f / %.2f / %.2f | **%.3f** | %.2f / %.2f / %.2f | %.3f / **%.3f** | **%.3f** | %.1f / %.1f | %u | %.1f / %.1f | **%.3f** | %d |\n",
                                    r.isa.c_str(), r.W, r.S, r.repair_rate_pct, r.reset_p50_us,
                                    r.add_src_p50_us, r.add_src_p99_us, r.add_src_p999_us, r.add_src_gbps,
                                    r.emit_rep_p50_us, r.emit_rep_p99_us, r.emit_rep_p999_us,
                                    r.emit_rep_mpps, r.emit_rep_gbps,
                                    r.uniform_dec_gbps,
                                    r.e1_first_rec_p50_us, r.e1_first_rec_p99_us,
                                    r.staggered_e,
                                    r.staggered_first_rec_p50_us, r.staggered_first_rec_p99_us,
                                    r.staggered_dec_gbps, r.verified);
                        std::fflush(stdout);
                        if (csv_sf_m2_prog.is_open()) {
                            std::fprintf(csv_sf_m2_prog.handle(),
                                "%s,%u,%u,%.1f,%.3f,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%u,%.3f,%.3f,%.4f,%d,%.3f,%.3f,%s\n",
                                r.isa.c_str(), r.W, r.S, r.repair_rate_pct, r.reset_p50_us,
                                r.add_src_p50_us, r.add_src_p99_us, r.add_src_p999_us, r.add_src_gbps,
                                r.emit_rep_p50_us, r.emit_rep_p99_us, r.emit_rep_p999_us,
                                r.emit_rep_mpps, r.emit_rep_gbps,
                                r.uniform_dec_gbps, r.staggered_e,
                                r.staggered_first_rec_p50_us, r.staggered_first_rec_p99_us,
                                r.staggered_dec_gbps, r.verified,
                                r.e1_first_rec_p50_us, r.e1_first_rec_p99_us,
                                csv_escape(r.output_copy_mode).c_str());
                            csv_sf_m2_prog.flush_or_abort();
                        }
                    }
                }
            }
        }
        std::printf("\n");

        // 6E. Mode 2 Contiguous Burst Recovery (E = 16, 32, 128, 256, 1024)
        std::printf("## 6E. Mode 2 Contiguous Burst Recovery (`E in {16, 32, 128, 256, 1024}`)\n\n");
        std::printf("| ISA | W | S | Rate | Burst E | Status | Burst p50 / p99 (us) | Sustained Dec GB/s | Ver |\n");
        std::printf("|---|---:|---:|---:|---:|---|---:|---:|---:|\n");
        const std::vector<uint32_t> burst_es = cli.full
            ? std::vector<uint32_t>{16u, 32u, 128u, 256u, 1024u}
            : std::vector<uint32_t>{16u, 32u, 256u};
        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            for (uint32_t S : sf_ss) {
                for (uint32_t W : m2_ws) {
                    for (double rr : m2_rs) {
                        for (uint32_t E : burst_es) {
                            if (E >= W) continue;
                            const Mode2BenchResult br = bench_mode2_single(
                                isa, W, S, rr, Mode2LossKind::Burst, E, !cli.full, false, budget, pin_cpu0, cli.m2_copy_recovered);
                            if (br.status == "error" || br.status == "oom") had_error = true;
                            std::printf("| `%s` | %u | %u | %.0f%% | %u | `%s` | %.1f / %.1f | **%.3f** | %d |\n",
                                        br.isa.c_str(), br.W, br.S, br.repair_rate_pct, br.loss_param,
                                        br.status.c_str(), br.burst_rec_p50_us, br.burst_rec_p99_us,
                                        br.decode_gbps, br.verified);
                            std::fflush(stdout);
                            if (csv_sf_m2_burst.is_open()) {
                                std::fprintf(csv_sf_m2_burst.handle(),
                                    "%s,%u,%u,%.1f,%u,%s,%.3f,%.3f,%.4f,%d,%s,%s\n",
                                    br.isa.c_str(), br.W, br.S, br.repair_rate_pct, br.loss_param,
                                    br.status.c_str(), br.burst_rec_p50_us, br.burst_rec_p99_us,
                                    br.decode_gbps, br.verified,
                                    br.output_copy_mode.c_str(),
                                    csv_escape(br.notes).c_str());
                                csv_sf_m2_burst.flush_or_abort();
                            }
                        }
                    }
                }
            }
        }
        std::printf("\n");
        }  // if (run_sf) for 6C-6E
    }  // if (run_sf || run_repair_gen)

    // ========================================================================
    // 7. Optical-Diode Steady-State Sender & Late-Join / Straddling Receiver
    // ========================================================================
    if (run_diode) {
        std::vector<int> diode_threads;
        if (cli.threads_arg != "auto" && !cli.threads_arg.empty()) {
            diode_threads = thread_counts;
        } else {
            diode_threads.push_back(1);
            const int mt = cli.full ? std::min(64, max_phys) : std::min(8, max_phys);
            if (mt > 1) diode_threads.push_back(mt);
        }

        // 7A. Diode Steady-State Sender (batch = 256, pinned 1T + multi-stream; complete-interval epoch throughput, B4)
        std::printf("## 7A. Optical-Diode Steady-State Sender (`batch = 256`, Tier 2 / `1M` / `4B+333`)\n\n");
        std::printf("| ISA | T | Scale Mode | K | S | Scenario | Start Coord | Tier | Setup (us) | Cold 1st (us) | Batch p50/p95/p99/max (us) | Epoch GB/s | Rebases | Ver |\n");
        std::printf("|---|---:|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|\n");

        const std::vector<uint32_t> sender_ss = {1408u, 65536u};
        const bool diode_has_multi_ccd = discover_l3_ccd_groups(phys_cpus).size() > 1u;
        auto diode_placements_for = [&](int t) -> std::vector<std::string> {
            if (t <= 1) return {"compact"};
            std::vector<std::string> ps;
            const bool want_compact =
                (cli.placement_arg == "auto" || cli.placement_arg == "compact" || cli.placement_arg == "both");
            const bool want_spread =
                (t < max_phys && diode_has_multi_ccd) &&
                (cli.placement_arg == "auto" || cli.placement_arg == "ccd_spread" || cli.placement_arg == "both");
            if (want_compact) ps.push_back("compact");
            if (want_spread) ps.push_back("ccd_spread");
            if (ps.empty()) ps.push_back("compact");
            return ps;
        };
        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            for (int t : diode_threads) {
                for (const std::string& pl : diode_placements_for(t)) {
                    for (uint32_t S : sender_ss) {
                        const std::vector<uint32_t> sender_ks = cli.full
                            ? std::vector<uint32_t>{128u, 256u, 1024u, 4096u, 16384u}
                            : ((S == 1408u && t == 1)
                                   ? std::vector<uint32_t>{128u, 1024u}
                                   : std::vector<uint32_t>{1024u});
                        if (!cli.full && t > 1 && S == 65536u) continue;
                        for (uint32_t K : sender_ks) {
                            const std::vector<DiodeBenchResult> rows =
                                bench_diode_sender_group(isa, t, K, S, cli.full,
                                                         (t == 1) ? single_cpu_vec : phys_cpus,
                                                         pl, cli.diode_rotating_arena);
                            for (const auto& r : rows) {
                                if (r.status == "ok") {
                                    std::printf("| `%s` | %d | `%s` | %u | %u | `%s` | %u | %s | %.1f | %.1f | %.1f / %.1f / %.1f / %.1f | **%.3f** | %u | %d |\n",
                                                r.isa.c_str(), r.threads, r.scale_mode.c_str(),
                                                r.K, r.S, r.scenario.c_str(), r.start_coord,
                                                r.tier.c_str(), r.setup_us, r.cold_first_batch_us,
                                                r.batch_p50_us, r.batch_p95_us, r.batch_p99_us, r.batch_max_us,
                                                r.epoch_payload_gbps, r.epoch_rebase_batches,
                                                r.verified);
                                } else {
                                    if (r.status == "error" || r.status == "oom") had_error = true;
                                    std::printf("| `%s` | %d | `%s` | %u | %u | `%s` | %u | `%s` | - | - | - | - | - | %d |\n",
                                                r.isa.c_str(), r.threads, r.scale_mode.c_str(),
                                                r.K, r.S, r.scenario.c_str(), r.start_coord,
                                                r.status.c_str(), r.verified);
                                }
                                std::fflush(stdout);
                                write_diode_csv_row(csv_diode, r);
                            }
                        }
                    }
                }
            }
        }
        std::printf("\n");

        // 7B. Diode Receiver (Late-Join & ID-Space Straddling Corner Cases)
        std::printf("## 7B. Optical-Diode Receiver (Late-Join & ID-Space Straddling Corner Cases)\n\n");
        std::printf("| ISA | T | Scale Mode | K | S | Scenario | e_0 | Start Coord | Tier | Regime | Dec p50 / p99 (us) | Dec GB/s | Ver |\n");
        std::printf("|---|---:|---|---:|---:|---|---:|---:|---|---|---:|---:|---:|\n");

        const std::vector<uint32_t> recv_ss = {1408u, 65536u};
        for (IsaLevel isa : isas) {
            BenchIsaGuard guard(isa);
            for (int t : diode_threads) {
                for (const std::string& pl : diode_placements_for(t)) {
                    for (uint32_t S : recv_ss) {
                        const std::vector<uint32_t> recv_ks = cli.full
                            ? std::vector<uint32_t>{128u, 256u, 1000u, 1024u, 4096u, 16384u}
                            : ((S == 1408u && t == 1)
                                   ? std::vector<uint32_t>{128u, 1000u, 1024u}
                                   : std::vector<uint32_t>{1024u});
                        if (!cli.full && t > 1 && S == 65536u) continue;
                        for (uint32_t K : recv_ks) {
                            const std::vector<DiodeBenchResult> rows =
                                bench_diode_receiver_group(isa, t, K, S, cli.full, budget,
                                                           (t == 1) ? single_cpu_vec : phys_cpus, pl);
                            for (const auto& r : rows) {
                                if (r.status == "ok") {
                                    std::printf("| `%s` | %d | `%s` | %u | %u | `%s` | %u | %u | %s | %s | %.1f / %.1f | **%.3f** | %d |\n",
                                                r.isa.c_str(), r.threads, r.scale_mode.c_str(),
                                                r.K, r.S, r.scenario.c_str(), r.batch_or_e0,
                                                r.start_coord, r.tier.c_str(), r.regime.c_str(),
                                                r.p50_us, r.p99_us, r.sustained_gbps, r.verified);
                                } else {
                                    if (r.status == "error" || r.status == "oom") had_error = true;
                                    std::printf("| `%s` | %d | `%s` | %u | %u | `%s` | %u | %u | `%s` | - | - | - | %d |\n",
                                                r.isa.c_str(), r.threads, r.scale_mode.c_str(),
                                                r.K, r.S, r.scenario.c_str(), r.batch_or_e0,
                                                r.start_coord, r.status.c_str(), r.verified);
                                }
                                std::fflush(stdout);
                                write_diode_csv_row(csv_diode, r);
                            }
                        }
                    }
                }
            }
        }
        std::printf("\n");
    }

    if (had_error) {
        std::fprintf(stderr, "[FATAL] One or more benchmark configurations failed (status=error/oom or verified=0)\n");
        return 1;
    }
    std::printf("---\nAll executed benchmark configurations passed 100%% bit-exact `memcmp` verification.\n");
    return 0;
}
