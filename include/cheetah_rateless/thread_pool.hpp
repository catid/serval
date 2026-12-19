#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Lightweight zero-dependency C++20 thread pool scaling to 64+ cores with
// optional Linux physical-core CPU affinity pinning and zero-allocation
// dispatch via ParallelForFn. Compiles cleanly under -fno-exceptions -fno-rtti.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#if defined(__linux__)
# include <cerrno>
# include <dirent.h>
# include <pthread.h>
# include <sched.h>
#elif defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
# include <pthread.h>
# include <pthread/qos.h>
#endif

#include "cheetah_rateless/types.hpp"

namespace serval {

enum class AffinityPolicy : uint8_t {
    None = 0,           // No thread pinning (OS scheduler chooses)
    PhysicalFirst = 1,  // Pin workers to distinct physical cores first, then SMT siblings
    Sequential = 2,     // Pin workers sequentially to allowed logical CPUs
};

// Non-queuing single-dispatcher contract:
//   - Concurrent or nested re-entrant calls to parallel_for() / parallel_for_fn() on the
//     same ThreadPool instance are race-free, and only ONE non-trivial dispatch owns the
//     helper pool at a time. While another dispatch currently owns the helper pool, any
//     concurrent or nested caller falls back to inline single-threaded execution on its own
//     thread (passing worker_id == 0) rather than queuing.
//   - Trivial dispatches (`end - begin <= 1`) execute inline on the caller without acquiring
//     the helper pool; therefore, an inner multi-element dispatch invoked inside a trivial
//     outer dispatch (or after a concurrent owning dispatch completes) may acquire the helper
//     pool normally.
//   - Within any single active dispatch, worker_id is unique in [0, num_threads), whereas a
//     separate concurrent fallback caller also observes worker_id == 0 on its own call stack
//     and must use per-call (not pool-global) buffers.
//   - For concurrent multi-stream parallel execution across distinct caller threads, use one
//     ThreadPool per independent pipeline or partition cores across pools.
class ThreadPool {
public:
    static constexpr uint32_t kMaxThreads = 128u;
    static constexpr uint32_t kSpinIterations = 256u;

    // Note: ThreadPool must outlive any ParallelForFn obtained from it.
    // Within a single parallel_for invocation, `worker_id` is unique in [0, num_threads)
    // across concurrently executing ranges of that invocation (worker_id == 0 runs on the
    // caller thread; concurrent/nested callers run inline with worker_id == 0 on their own
    // thread per the non-queuing contract above).
    explicit ThreadPool(uint32_t num_threads = 0u,
                        AffinityPolicy affinity = AffinityPolicy::None) {
        if (num_threads == 0u) {
            const unsigned hw = std::thread::hardware_concurrency();
            num_threads = (hw > 0u) ? static_cast<uint32_t>(hw) : 1u;
        }
        if (num_threads > kMaxThreads) {
            num_threads = kMaxThreads;
        }
        if (num_threads < 1u) {
            num_threads = 1u;
        }
        num_threads_ = num_threads;
        affinity_policy_ = affinity;

        if (num_threads_ <= 1u) {
            return;
        }

        const std::vector<int> cpus = select_cpu_list(num_threads_, affinity);
        assigned_cpus_ = cpus;

        const uint32_t num_helpers = num_threads_ - 1u;
        slots_ = std::make_unique<WorkerSlot[]>(num_helpers);
        workers_.reserve(num_helpers);

        // If a consumer builds with exceptions enabled and a later thread launch throws,
        // shut down and join all already-started workers before unwinding.
        struct StartupGuard {
            ThreadPool* pool;
            bool armed = true;
            ~StartupGuard() noexcept {
                if (armed) {
                    pool->shutdown();
                }
            }
        } startup_guard{this, true};

        for (uint32_t w = 0u; w < num_helpers; ++w) {
            const uint32_t worker_id = w + 1u;
            const int pin_cpu = (affinity != AffinityPolicy::None && worker_id < cpus.size())
                                    ? cpus[worker_id]
                                    : -1;
            workers_.emplace_back([this, w, worker_id, pin_cpu]() noexcept {
                worker_main(w, worker_id, pin_cpu);
            });
        }
        startup_guard.armed = false;
    }

    ~ThreadPool() noexcept {
        shutdown();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    [[nodiscard]] uint32_t num_threads() const noexcept { return num_threads_; }
    [[nodiscard]] AffinityPolicy affinity_policy() const noexcept { return affinity_policy_; }
    [[nodiscard]] const std::vector<int>& assigned_cpus() const noexcept { return assigned_cpus_; }

    // Return a zero-allocation ParallelForFn bound to this ThreadPool.
    // Non-queuing single-dispatcher contract: concurrent/re-entrant calls execute inline on
    // the calling thread if another dispatch is currently active on this pool.
    [[nodiscard]] ParallelForFn parallel_for_fn() noexcept {
        return ParallelForFn{&ThreadPool::dispatch_trampoline, this, num_threads_};
    }

    // Dispatch `fn(begin, end)` or `fn(worker_id, begin, end)` across [begin, end).
    // Non-queuing single-dispatcher contract: if another dispatch is already active on this
    // pool (concurrent or nested re-entrant), executes the full range inline on the caller.
    template <typename Fn>
    void parallel_for(size_t begin, size_t end, Fn&& fn) noexcept {
        parallel_for_fn().run(begin, end, std::forward<Fn>(fn));
    }

    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) noexcept {
        parallel_for(size_t{0u}, count, std::forward<Fn>(fn));
    }

private:
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
    // Apple Silicon L1d/L2 coherence granule is 128 bytes; prevent false sharing across adjacent slots.
    static constexpr size_t kPoolCoherenceBytes = 128u;
#else
    static constexpr size_t kPoolCoherenceBytes = kCacheLineBytes;
#endif

    struct alignas(kPoolCoherenceBytes) WorkerSlot {
        std::atomic<uint32_t> wake_epoch{0u};
        std::atomic<uint32_t> done_epoch{0u};
        std::atomic<uint32_t> sleeping{0u};
        std::atomic<uint32_t> caller_waiting{0u};
        size_t range_begin = 0u;
        size_t range_end = 0u;
        uint32_t target_epoch = 0u;
    };

    static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
# if defined(_MSC_VER)
        _mm_pause();
# else
        __builtin_ia32_pause();
# endif
#elif defined(__aarch64__)
        __asm__ __volatile__("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

#if defined(__linux__)
    struct CpuSetGuard {
        cpu_set_t* ptr = nullptr;
        explicit CpuSetGuard(cpu_set_t* p) noexcept : ptr(p) {}
        ~CpuSetGuard() noexcept {
            if (ptr != nullptr) {
                CPU_FREE(ptr);
            }
        }
        CpuSetGuard(const CpuSetGuard&) = delete;
        CpuSetGuard& operator=(const CpuSetGuard&) = delete;
    };
#endif

    static bool pin_current_thread(int cpu_id) noexcept {
#if defined(__linux__)
        if (cpu_id < 0) {
            return false;
        }
        const size_t num_cpus = static_cast<size_t>(cpu_id) + 1u;
        const size_t alloc_cpus = (num_cpus < 1024u) ? 1024u : num_cpus;
        CpuSetGuard set{CPU_ALLOC(alloc_cpus)};
        if (!set.ptr) {
            return false;
        }
        const size_t set_bytes = CPU_ALLOC_SIZE(alloc_cpus);
        CPU_ZERO_S(set_bytes, set.ptr);
        CPU_SET_S(static_cast<size_t>(cpu_id), set_bytes, set.ptr);
        const int rc = pthread_setaffinity_np(pthread_self(), set_bytes, set.ptr);
        return rc == 0;
#else
        (void)cpu_id;
        return false;
#endif
    }

    static std::vector<int> select_cpu_list(uint32_t count, AffinityPolicy policy) {
        std::vector<int> result;
        if (policy == AffinityPolicy::None || count == 0u) {
            return result;
        }

#if defined(__linux__)
        // Query CPUs allowed by current process affinity mask, growing buffer on EINVAL.
        std::vector<int> allowed;
        for (size_t probe_cpus = 1024u; probe_cpus <= 65536u; probe_cpus <<= 1u) {
            CpuSetGuard mask{CPU_ALLOC(probe_cpus)};
            if (mask.ptr == nullptr) {
                break;
            }
            const size_t sz = CPU_ALLOC_SIZE(probe_cpus);
            CPU_ZERO_S(sz, mask.ptr);
            if (sched_getaffinity(0, sz, mask.ptr) == 0) {
                for (int c = 0; c < static_cast<int>(probe_cpus); ++c) {
                    if (CPU_ISSET_S(static_cast<size_t>(c), sz, mask.ptr)) {
                        allowed.push_back(c);
                    }
                }
                break;
            }
            const int err = errno;
            if (err != EINVAL) {
                break;
            }
        }
        if (allowed.empty()) {
            // Do not fabricate CPU IDs 0..count-1 if sched_getaffinity failed (e.g.
            // seccomp/container restriction or >65536-CPU mask): returning an empty
            // list leaves worker pin_cpu == -1 so threads inherit OS scheduler affinity.
            return result;
        }

        if (policy == AffinityPolicy::Sequential) {
            result.reserve(count);
            for (uint32_t i = 0u; i < count; ++i) {
                result.push_back(allowed[i % allowed.size()]);
            }
            return result;
        }

        // PhysicalFirst: read sysfs core_id/physical_package_id so distinct physical
        // cores come before SMT siblings.
        struct CpuKey {
            int cpu;
            int pkg;
            int core;
        };
        std::vector<CpuKey> keys;
        keys.reserve(allowed.size());
        for (int cpu : allowed) {
            int pkg = 0;
            int core = cpu;
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
            if (FILE* f = std::fopen(path, "r")) {
                int v = 0;
                if (std::fscanf(f, "%d", &v) == 1) {
                    pkg = v;
                }
                std::fclose(f);
            }
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
            if (FILE* f = std::fopen(path, "r")) {
                int v = 0;
                if (std::fscanf(f, "%d", &v) == 1) {
                    core = v;
                }
                std::fclose(f);
            }
            keys.push_back(CpuKey{cpu, pkg, core});
        }

        std::vector<int> primary;
        std::vector<int> smt;
        primary.reserve(keys.size());
        smt.reserve(keys.size());
        for (size_t i = 0u; i < keys.size(); ++i) {
            bool seen = false;
            for (size_t j = 0u; j < i; ++j) {
                if (keys[j].pkg == keys[i].pkg && keys[j].core == keys[i].core) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                primary.push_back(keys[i].cpu);
            } else {
                smt.push_back(keys[i].cpu);
            }
        }

        std::vector<int> ordered;
        ordered.reserve(primary.size() + smt.size());
        ordered.insert(ordered.end(), primary.begin(), primary.end());
        ordered.insert(ordered.end(), smt.begin(), smt.end());

        result.reserve(count);
        for (uint32_t i = 0u; i < count; ++i) {
            result.push_back(ordered[i % ordered.size()]);
        }
        return result;
#else
        result.reserve(count);
        for (uint32_t i = 0u; i < count; ++i) {
            result.push_back(static_cast<int>(i));
        }
        return result;
#endif
    }

    static void dispatch_trampoline(void* user_ctx,
                                    size_t begin,
                                    size_t end,
                                    ParallelRangeFn task,
                                    void* task_ctx) noexcept {
        static_cast<ThreadPool*>(user_ctx)->dispatch_range(begin, end, task, task_ctx);
    }

    void dispatch_range(size_t begin,
                        size_t end,
                        ParallelRangeFn task,
                        void* task_ctx) noexcept {
        if (begin >= end) {
            return;
        }
        const size_t total = end - begin;
        const uint32_t active = static_cast<uint32_t>(
            std::min<size_t>(static_cast<size_t>(num_threads_), total));
        if (active <= 1u || workers_.empty()) {
            task(task_ctx, uint32_t{0u}, begin, end);
            return;
        }

        // Prevent nested re-entrant dispatch on the same pool from deadlocking:
        // if another dispatch is already active on this pool, execute inline.
        bool expected = false;
        if (!dispatch_active_.compare_exchange_strong(
                expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
            task(task_ctx, uint32_t{0u}, begin, end);
            return;
        }

        current_task_ = task;
        current_ctx_ = task_ctx;

        const size_t base = total / active;
        const size_t rem = total % active;

        // Caller takes worker_id = 0 slice: [begin, caller_end).
        const size_t caller_end = begin + base + (rem > 0u ? 1u : 0u);
        size_t cursor = caller_end;

        const uint32_t num_helpers = active - 1u;
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            const uint32_t worker_id = w + 1u;
            const size_t len = base + (worker_id < rem ? 1u : 0u);
            WorkerSlot& slot = slots_[w];
            slot.range_begin = cursor;
            slot.range_end = cursor + len;
            cursor += len;

            const uint32_t next_ep = slot.target_epoch + 1u;
            slot.target_epoch = next_ep;
            slot.wake_epoch.store(next_ep, std::memory_order_release);
        }
        // Single C++20 [atomics.order] p5 Dekker fence pairing with worker sleep fence.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            WorkerSlot& slot = slots_[w];
            if (slot.sleeping.load(std::memory_order_relaxed) != 0u) {
                slot.wake_epoch.notify_one();
            }
        }

        // Execute worker 0 inline on caller thread.
        task(task_ctx, uint32_t{0u}, begin, caller_end);

        // Wait for all dispatched helpers to complete.
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            WorkerSlot& slot = slots_[w];
            const uint32_t target = slot.target_epoch;
            uint32_t spins = 0u;
            while (slot.done_epoch.load(std::memory_order_acquire) != target) {
                if (spins < kSpinIterations) {
                    cpu_pause();
                    ++spins;
                } else {
                    slot.caller_waiting.store(1u, std::memory_order_relaxed);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    const uint32_t cur = slot.done_epoch.load(std::memory_order_acquire);
                    if (cur == target) {
                        slot.caller_waiting.store(0u, std::memory_order_relaxed);
                        break;
                    }
                    slot.done_epoch.wait(cur, std::memory_order_acquire);
                    slot.caller_waiting.store(0u, std::memory_order_relaxed);
                }
            }
        }

        dispatch_active_.store(false, std::memory_order_release);
    }

    void worker_main(uint32_t slot_idx, uint32_t worker_id, int pin_cpu) noexcept {
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
        // Prioritize Performance/Super cores on hybrid Apple Silicon so E-core stragglers
        // do not bottleneck equal-partitioned synchronous parallel_for barriers.
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        if (pin_cpu >= 0) {
            (void)pin_current_thread(pin_cpu);
        }

        WorkerSlot& slot = slots_[slot_idx];
        uint32_t seen_epoch = 0u;

        for (;;) {
            uint32_t cur = slot.wake_epoch.load(std::memory_order_acquire);
            if (cur == seen_epoch) {
                uint32_t spins = 0u;
                while ((cur = slot.wake_epoch.load(std::memory_order_acquire)) == seen_epoch) {
                    if (stop_.load(std::memory_order_acquire)) {
                        return;
                    }
                    if (spins < kSpinIterations) {
                        cpu_pause();
                        ++spins;
                    } else {
                        slot.sleeping.store(1u, std::memory_order_relaxed);
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        cur = slot.wake_epoch.load(std::memory_order_acquire);
                        if (cur != seen_epoch || stop_.load(std::memory_order_acquire)) {
                            slot.sleeping.store(0u, std::memory_order_relaxed);
                            break;
                        }
                        slot.wake_epoch.wait(seen_epoch, std::memory_order_acquire);
                        slot.sleeping.store(0u, std::memory_order_relaxed);
                    }
                }
            }

            if (stop_.load(std::memory_order_acquire)) {
                return;
            }

            seen_epoch = cur;
            const ParallelRangeFn fn = current_task_;
            void* const ctx = current_ctx_;
            const size_t b = slot.range_begin;
            const size_t e = slot.range_end;
            if (fn != nullptr && b < e) {
                fn(ctx, worker_id, b, e);
            }

            slot.done_epoch.store(seen_epoch, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (slot.caller_waiting.load(std::memory_order_relaxed) != 0u) {
                slot.done_epoch.notify_one();
            }
        }
    }

    void shutdown() noexcept {
        if (workers_.empty()) {
            return;
        }
        stop_.store(true, std::memory_order_release);
        const uint32_t num_helpers = static_cast<uint32_t>(workers_.size());
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            slots_[w].wake_epoch.fetch_add(1u, std::memory_order_release);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            slots_[w].wake_epoch.notify_all();
        }
        for (std::thread& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
        slots_.reset();
    }

    uint32_t num_threads_ = 1u;
    AffinityPolicy affinity_policy_ = AffinityPolicy::None;
    std::vector<int> assigned_cpus_;
    std::unique_ptr<WorkerSlot[]> slots_;
    std::vector<std::thread> workers_;

    ParallelRangeFn current_task_ = nullptr;
    void* current_ctx_ = nullptr;
    alignas(kPoolCoherenceBytes) std::atomic<bool> dispatch_active_{false};
    alignas(kPoolCoherenceBytes) std::atomic<bool> stop_{false};
};

}  // namespace serval
