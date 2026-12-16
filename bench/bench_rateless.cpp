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
    std::string csv_dir;
    std::string comp_csv_dir;
    bool append_csv = false;
    std::string suite = "all";  // comma-separated: all | all_extended | mode2 | streaming_file
    int pin_cpu0 = -1;          // >= 0 overrides phys_cpus[0] pinning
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
        "  --csv-dir <dir>             Save native benchmark CSVs into <dir>\n"
        "  --competitor-csv-dir <dir>  Emit serval_mode2.csv\n"
        "  --append-csv                Append rows to existing CSVs (skipping header when non-empty)\n"
        "  --suite <csv>               Comma-separated suites: all (=mode2), all_extended (=mode2,streaming_file), mode2, streaming_file\n"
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
        } else if (a == "--csv-dir") {
            c.csv_dir = require_value(i, a);
        } else if (a == "--competitor-csv-dir") {
            c.comp_csv_dir = require_value(i, a);
        } else if (a == "--append-csv") {
            c.append_csv = true;
        } else if (a == "--suite") {
            c.suite = require_value(i, a);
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
}  // namespace

int main(int argc, char** argv) {
    const BenchCli cli = parse_cli(argc, argv);
    const std::vector<IsaLevel> isas = resolve_isas(cli.isa_arg);
    const std::vector<int> phys_cpus = discover_physical_cpus();
    const int max_phys = static_cast<int>(phys_cpus.size());
    const bool strict_pin = (cli.pin_cpu0 >= 0);
    const int pin_cpu0 = strict_pin ? cli.pin_cpu0 : phys_cpus[0];
    if (strict_pin) {
        if (!pin_thread_to_cpu(pin_cpu0)) {
            std::fprintf(stderr, "[FATAL] Failed to pin thread to --pin-cpu0 %d\n", pin_cpu0);
            std::exit(1);
        }
    }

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

    bool run_m2 = false;
    bool run_sf = false;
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
            if (tok == "all" || tok == "mode2") {
                run_m2 = true;
            } else if (tok == "all_extended") {
                run_m2 = true;
                run_sf = true;
            } else if (tok == "streaming_file" || tok == "progressive") {
                run_sf = true;
            } else {
                std::fprintf(stderr, "[FATAL] Unknown --suite token: %s (expected all|all_extended|mode2|streaming_file)\n",
                             tok.c_str());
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

    CsvFile csv_m2, csv_sf_m2_prog, csv_sf_m2_burst, comp_m2;
    if (!cli.csv_dir.empty()) {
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
    }
    if (!cli.comp_csv_dir.empty() && run_m2) {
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

    std::printf("# Serval Streaming FEC Benchmark Report\n\n");
    const bool m2_copy_staged = cli.m2_copy_recovered;
    const char* const m2_copy_label = m2_copy_staged ? "copy_staged" : "ptr_only";
    std::printf("- Mode: `%s` | Physical cores detected: `%d` | Host max ISA: `%s`\n",
                cli.full ? "full" : "quick", max_phys, isa_level_name(supported_isa()));
    std::printf("- Correctness gate: **100%% bit-exact `memcmp` verified** (Mode 2 `%s`: %s)\n\n",
                m2_copy_label,
                m2_copy_staged
                    ? "calibration + post-timer `memcmp` on every timed run"
                    : "calibration/warmup `memcmp` verified; zero-copy pointer callback during timed runs");
    std::fflush(stdout);
    bool had_error = false;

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

    if (run_sf) {
        const std::vector<uint32_t> sf_ss = cli.full
            ? std::vector<uint32_t>{1408u, 65536u}
            : std::vector<uint32_t>{1408u};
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
    }  // if (run_sf)


    if (had_error) {
        std::fprintf(stderr, "[FATAL] One or more benchmark configurations failed (status=error/oom or verified=0)\n");
        return 1;
    }
    std::printf("---\nAll executed benchmark configurations passed 100%% bit-exact `memcmp` verification.\n");
    return 0;
}
