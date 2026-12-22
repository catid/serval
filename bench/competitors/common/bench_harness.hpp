#pragma once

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

#ifdef __linux__
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#endif

namespace serval_bench {

// ============================================================================
// 64-Byte Aligned RAII Buffer (pre-faulted to eliminate page-fault jitter)
// ============================================================================
class AlignedBuffer {
public:
    AlignedBuffer() = default;

    explicit AlignedBuffer(size_t bytes, size_t alignment = 64) {
        allocate(bytes, alignment);
    }

    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), alloc_size_(other.alloc_size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.alloc_size_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            alloc_size_ = other.alloc_size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.alloc_size_ = 0;
        }
        return *this;
    }

    void allocate(size_t bytes, size_t alignment = 64) {
        release();
        if (bytes == 0) return;
        if (alignment < sizeof(void*) || (alignment & (alignment - 1u)) != 0u) {
            std::fprintf(stderr, "[FATAL] AlignedBuffer invalid alignment: %zu\n", alignment);
            std::abort();
        }
        if (bytes > (static_cast<size_t>(-1) - (alignment - 1u))) {
            std::fprintf(stderr, "[FATAL] AlignedBuffer size overflow: bytes=%zu align=%zu\n",
                         bytes, alignment);
            std::abort();
        }
        size_t padded = ((bytes + alignment - 1u) / alignment) * alignment;
        void* p = nullptr;
        if (posix_memalign(&p, alignment, padded) != 0 || !p) {
            std::fprintf(stderr, "[FATAL] posix_memalign(%zu, %zu) failed!\n", alignment, padded);
            std::abort();
        }
        ptr_ = static_cast<uint8_t*>(p);
        size_ = bytes;
        alloc_size_ = padded;
        // Pre-fault pages cleanly
        std::memset(ptr_, 0, alloc_size_);
    }

    void release() {
        if (ptr_) {
            std::free(ptr_);
            ptr_ = nullptr;
            size_ = 0;
            alloc_size_ = 0;
        }
    }

    uint8_t* data() { return ptr_; }
    const uint8_t* data() const { return ptr_; }
    size_t size() const { return size_; }
    size_t capacity() const { return alloc_size_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
    size_t alloc_size_ = 0;
};

// ============================================================================
// Physical-Core & L3/CCD Topology Discovery + Checked Pinning (B8 / Item 5)
// ============================================================================
#ifdef __linux__
struct CpuSetGuard {
    cpu_set_t* mask = nullptr;
    size_t size = 0u;
    explicit CpuSetGuard(size_t num_cpus) {
        mask = CPU_ALLOC(num_cpus);
        if (mask) {
            size = CPU_ALLOC_SIZE(num_cpus);
            CPU_ZERO_S(size, mask);
        }
    }
    ~CpuSetGuard() {
        if (mask) CPU_FREE(mask);
    }
    CpuSetGuard(const CpuSetGuard&) = delete;
    CpuSetGuard& operator=(const CpuSetGuard&) = delete;
};
#endif

struct CpuTopology {
    std::vector<int> phys_cpus;
    std::vector<std::vector<int>> ccd_groups;
};

inline std::vector<int> discover_physical_cpus_now() {
    std::vector<int> result;
#ifdef __linux__
    std::vector<int> allowed;
    for (size_t cap = 1024u; cap <= 65536u; cap *= 2u) {
        CpuSetGuard guard(cap);
        if (!guard.mask) break;
        if (sched_getaffinity(0, guard.size, guard.mask) == 0) {
            for (size_t c = 0u; c < cap; ++c) {
                if (CPU_ISSET_S(c, guard.size, guard.mask)) {
                    allowed.push_back(static_cast<int>(c));
                }
            }
            break;
        }
        if (errno != EINVAL) break;
    }
    if (allowed.empty()) {
        unsigned hc = std::thread::hardware_concurrency();
        int n = (hc == 128u) ? 64 : (hc > 0u ? static_cast<int>(hc) : 1);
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
        if (!dup) result.push_back(keys[i].cpu);
    }
#else
    unsigned hc = std::thread::hardware_concurrency();
    int n = hc > 0u ? static_cast<int>(hc) : 1;
    for (int i = 0; i < n; ++i) result.push_back(i);
#endif
    if (result.empty()) result.push_back(0);
    return result;
}

inline std::vector<std::vector<int>> discover_l3_ccd_groups(const std::vector<int>& phys_cpus) {
    std::vector<std::vector<int>> groups;
    if (phys_cpus.empty()) return groups;
#ifdef __linux__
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
                while (len > 0u && (buf[len - 1u] == '\n' || buf[len - 1u] == '\r' || buf[len - 1u] == ' ')) {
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
        // Avoid synthesizing a spurious "all" group alongside real sysfs groups on partial failure.
        groups.clear();
        groups.push_back(phys_cpus);
    }
#else
    groups.push_back(phys_cpus);
#endif
    return groups;
}

// Capture the process's initial physical-CPU & L3/CCD topology ONCE before any main-thread
// pinning narrows sched_getaffinity(0, ...) down to a single core (P0-1).
inline const CpuTopology& initial_cpu_topology() {
    static const CpuTopology kTopo = []() {
        CpuTopology t;
        t.phys_cpus = discover_physical_cpus_now();
        t.ccd_groups = discover_l3_ccd_groups(t.phys_cpus);
        return t;
    }();
    return kTopo;
}

inline std::vector<int> discover_physical_cpus() {
    return initial_cpu_topology().phys_cpus;
}

inline std::vector<int> select_cpus_compact(const std::vector<int>& phys_cpus, int threads) {
    std::vector<int> out;
    if (phys_cpus.empty() || threads <= 0) return out;
    const size_t n = std::min<size_t>(phys_cpus.size(), static_cast<size_t>(threads));
    out.assign(phys_cpus.begin(), phys_cpus.begin() + static_cast<std::ptrdiff_t>(n));
    return out;
}

inline std::vector<int> select_cpus_ccd_spread(const std::vector<int>& phys_cpus, int threads) {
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

inline std::string format_cpu_list(const std::vector<int>& cpus) {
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

inline bool pin_current_thread_to_cpu(int cpu_id) {
#ifdef __linux__
    // Warm process-initial topology cache BEFORE any thread alters affinity (P0-1)!
    (void)initial_cpu_topology();
    if (cpu_id < 0) return false;
    const size_t n = static_cast<size_t>(cpu_id) + 1u;
    const size_t alloc = (n < 1024u) ? 1024u : n;
    CpuSetGuard guard(alloc);
    if (!guard.mask) return false;
    CPU_SET_S(static_cast<size_t>(cpu_id), guard.size, guard.mask);
    #if defined(__ANDROID__)
    return sched_setaffinity(0, guard.size, guard.mask) == 0;
#else
    return pthread_setaffinity_np(pthread_self(), guard.size, guard.mask) == 0;
#endif
#else
    (void)cpu_id;
    return false;
#endif
}

inline bool pin_current_thread_to_cpu_checked(int cpu_id, bool abort_on_fail = false) {
    const bool ok = pin_current_thread_to_cpu(cpu_id);
    if (!ok) {
        std::fprintf(stderr, "[WARN] Failed to pin thread to CPU %d\n", cpu_id);
        std::fflush(stderr);
        if (abort_on_fail) std::abort();
    }
    return ok;
}

inline bool pin_current_thread_to_range(int first_cpu, int count) {
#ifdef __linux__
    // Warm process-initial topology cache BEFORE any thread alters affinity (P0-1)!
    (void)initial_cpu_topology();
    if (first_cpu < 0 || count <= 0) return false;
    const size_t n = static_cast<size_t>(first_cpu) + static_cast<size_t>(count);
    const size_t alloc = (n < 1024u) ? 1024u : n;
    CpuSetGuard guard(alloc);
    if (!guard.mask) return false;
    for (int i = 0; i < count; ++i) {
        CPU_SET_S(static_cast<size_t>(first_cpu) + static_cast<size_t>(i), guard.size, guard.mask);
    }
    #if defined(__ANDROID__)
    return sched_setaffinity(0, guard.size, guard.mask) == 0;
#else
    return pthread_setaffinity_np(pthread_self(), guard.size, guard.mask) == 0;
#endif
#else
    (void)first_cpu;
    (void)count;
    return false;
#endif
}

inline bool pin_current_thread_to_cpus(const std::vector<int>& cpus, size_t count) {
#ifdef __linux__
    // Warm process-initial topology cache BEFORE any thread alters affinity (P0-1)!
    (void)initial_cpu_topology();
    if (cpus.empty() || count == 0u) return false;
    const size_t use = std::min(count, cpus.size());
    int max_cpu = -1;
    for (size_t i = 0u; i < use; ++i) {
        if (cpus[i] < 0) return false;
        if (cpus[i] > max_cpu) max_cpu = cpus[i];
    }
    const size_t n = static_cast<size_t>(max_cpu) + 1u;
    const size_t alloc = (n < 1024u) ? 1024u : n;
    CpuSetGuard guard(alloc);
    if (!guard.mask) return false;
    for (size_t i = 0u; i < use; ++i) {
        CPU_SET_S(static_cast<size_t>(cpus[i]), guard.size, guard.mask);
    }
    #if defined(__ANDROID__)
    return sched_setaffinity(0, guard.size, guard.mask) == 0;
#else
    return pthread_setaffinity_np(pthread_self(), guard.size, guard.mask) == 0;
#endif
#else
    (void)cpus;
    (void)count;
    return false;
#endif
}

inline int physical_core_count() {
    return static_cast<int>(initial_cpu_topology().phys_cpus.size());
}

// ============================================================================
// High-Resolution Monotonic Clock & Summary Statistics
// ============================================================================
using Clock = std::chrono::steady_clock;

inline double elapsed_us(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

struct LatencyStats {
    double min_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double p999_us = 0.0;
    double max_us = 0.0;
    double mean_us = 0.0;
    size_t samples = 0;
};

inline LatencyStats compute_stats(std::vector<double> samples) {
    LatencyStats st;
    st.samples = samples.size();
    if (samples.empty()) return st;
    std::sort(samples.begin(), samples.end());
    st.min_us = samples.front();
    st.max_us = samples.back();
    double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    st.mean_us = sum / static_cast<double>(samples.size());

    auto quantile = [&](double q) -> double {
        if (samples.size() == 1) return samples[0];
        double pos = q * static_cast<double>(samples.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(pos));
        size_t hi = static_cast<size_t>(std::ceil(pos));
        double frac = pos - static_cast<double>(lo);
        return samples[lo] * (1.0 - frac) + samples[hi] * frac;
    };

    st.p50_us = quantile(0.50);
    st.p95_us = quantile(0.95);
    st.p99_us = quantile(0.99);
    st.p999_us = quantile(0.999);
    return st;
}

// SI GB/s = payload_bytes / seconds / 1e9
inline double payload_gbps(uint64_t payload_bytes, double elapsed_microseconds) {
    if (elapsed_microseconds <= 0.0) return 0.0;
    return (static_cast<double>(payload_bytes) / (elapsed_microseconds * 1e-6)) / 1e9;
}

// ============================================================================
// Adaptive Iteration Controller (fast cases get >= 50-500 samples for solid p99;
// huge slow cases get >= 3-11 samples without hanging for hours)
// ============================================================================
struct BenchBudget {
    int warmup_iters = 3;
    int min_samples = 11;
    int max_samples = 501;
    double target_total_ms = 250.0;
    double max_total_ms = 3000.0;
};

template <typename Fn>
inline LatencyStats run_timed_loop(Fn&& fn, const BenchBudget& budget = BenchBudget{}) {
    // Probe first call (also warms caches / page tables)
    auto t0 = Clock::now();
    fn();
    auto t1 = Clock::now();
    double first_ms = elapsed_us(t0, t1) * 1e-3;

    // Additional warmups if fast
    int extra_warmup = (first_ms < 50.0) ? (budget.warmup_iters - 1)
                     : (first_ms < 500.0 ? 1 : 0);
    for (int w = 0; w < extra_warmup; ++w) {
        fn();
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
        fn();
        auto s1 = Clock::now();
        double us = elapsed_us(s0, s1);
        samples.push_back(us);
        accum_ms += us * 1e-3;
        if (i + 1 >= min_s && accum_ms >= budget.target_total_ms) break;
        if (i + 1 >= 3 && accum_ms >= budget.max_total_ms) break;
    }
    return compute_stats(std::move(samples));
}

// Verified timed loop: runs pre_fn (e.g. 0xA5 poison) before and post_fn (e.g. memcmp + cleanup)
// after EVERY single warmup and timed iteration strictly outside the timed region (P0-2).
template <typename PreFn, typename TimedFn, typename PostFn>
inline LatencyStats run_timed_verified_loop(
    PreFn&& pre_fn,
    TimedFn&& timed_fn,
    PostFn&& post_fn,
    const BenchBudget& budget = BenchBudget{})
{
    pre_fn();
    auto t0 = Clock::now();
    timed_fn();
    auto t1 = Clock::now();
    post_fn();
    double first_ms = elapsed_us(t0, t1) * 1e-3;

    int extra_warmup = (first_ms < 50.0) ? (budget.warmup_iters - 1)
                     : (first_ms < 500.0 ? 1 : 0);
    for (int w = 0; w < extra_warmup; ++w) {
        pre_fn();
        timed_fn();
        post_fn();
    }

    int min_s = budget.min_samples;
    if (first_ms > 1000.0) min_s = 3;
    else if (first_ms > 200.0) min_s = 5;
    else if (first_ms < 2.0) min_s = std::max(min_s, 101);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::min(budget.max_samples, 512)));
    double accum_ms = 0.0;

    for (int i = 0; i < budget.max_samples; ++i) {
        pre_fn();
        auto s0 = Clock::now();
        timed_fn();
        auto s1 = Clock::now();
        post_fn();
        double us = elapsed_us(s0, s1);
        samples.push_back(us);
        accum_ms += us * 1e-3;
        if (i + 1 >= min_s && accum_ms >= budget.target_total_ms) break;
        if (i + 1 >= 3 && accum_ms >= budget.max_total_ms) break;
    }
    return compute_stats(std::move(samples));
}

// ============================================================================
// Strict Bit-Exact memcmp Correctness Gate (aborts loudly on ANY mismatch!)
// ============================================================================
inline void verify_memcmp_or_abort(
    const void* expected,
    const void* actual,
    size_t bytes,
    const char* context_label)
{
    if (std::memcmp(expected, actual, bytes) != 0) {
        const auto* e = static_cast<const uint8_t*>(expected);
        const auto* a = static_cast<const uint8_t*>(actual);
        size_t first_diff = 0;
        while (first_diff < bytes && e[first_diff] == a[first_diff]) {
            ++first_diff;
        }
        std::fprintf(stderr,
            "\n[FATAL CORRECTNESS FAILURE] %s: memcmp mismatch at byte %zu / %zu "
            "(expected 0x%02x, got 0x%02x)\n",
            context_label, first_diff, bytes,
            static_cast<unsigned>(e[first_diff]),
            static_cast<unsigned>(a[first_diff]));
        std::fflush(stderr);
        std::abort();
    }
}

// ============================================================================
// Race-Free Timestamp-Returning Barrier for Synchronized Multi-Core Scaling (B8)
// ============================================================================
class SpinBarrier {
public:
    explicit SpinBarrier(int count) : total_(count), waiting_(0), generation_(0) {}

    // Returns the common wall-clock timestamp recorded by the last arriver
    // right before releasing all threads for this generation (2-slot ring
    // guarantees zero data races across consecutive generations).
    Clock::time_point arrive_and_wait() {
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
    int total_;
    std::atomic<int> waiting_;
    std::atomic<uint64_t> generation_;
    Clock::time_point slot_ts_[2]{};
};

// ============================================================================
// Compiler Barrier to Prevent Dead-Code Elimination of Outputs
// ============================================================================
inline void do_not_optimize_ptr(const void* p) {
    asm volatile("" : : "r,m"(p) : "memory");
}

} // namespace serval_bench
