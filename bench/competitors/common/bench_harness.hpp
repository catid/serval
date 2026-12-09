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
        size_t padded = ((bytes + alignment - 1) / alignment) * alignment;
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
// CPU Affinity Pinning (Physical Cores 0..63 on Threadripper 9980X)
// ============================================================================
inline bool pin_current_thread_to_cpu(int cpu_id) {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    return sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

inline bool pin_current_thread_to_range(int first_cpu, int count) {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int i = 0; i < count; ++i) {
        CPU_SET(first_cpu + i, &cpuset);
    }
    return sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == 0;
#else
    (void)first_cpu;
    (void)count;
    return false;
#endif
}

inline int physical_core_count() {
    unsigned hc = std::thread::hardware_concurrency();
    // On 64-core / 128-thread Threadripper, CPUs 0..63 are physical cores 0..63.
    if (hc == 128) return 64;
    return hc > 0 ? static_cast<int>(hc) : 1;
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
// Simple Reusable Barrier for Synchronized Multi-Core Stream Scaling
// ============================================================================
class SpinBarrier {
public:
    explicit SpinBarrier(int count) : total_(count), waiting_(0), generation_(0) {}

    void arrive_and_wait() {
        int gen = generation_.load(std::memory_order_acquire);
        if (waiting_.fetch_add(1, std::memory_order_acq_rel) + 1 == total_) {
            waiting_.store(0, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_release);
        } else {
            while (generation_.load(std::memory_order_acquire) == gen) {
                std::this_thread::yield();
            }
        }
    }

private:
    int total_;
    std::atomic<int> waiting_;
    std::atomic<int> generation_;
};

// ============================================================================
// Compiler Barrier to Prevent Dead-Code Elimination of Outputs
// ============================================================================
inline void do_not_optimize_ptr(const void* p) {
    asm volatile("" : : "r,m"(p) : "memory");
}

} // namespace serval_bench
