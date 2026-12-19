// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Zero-dependency C99 / C11 FFI common core & thread pool for Serval (cheetah-rateless).
// Compiled strictly at baseline ISA with -fno-exceptions -fno-rtti.

#include "internal/c_api/serval_c_internal.hpp"

#include <cerrno>

#if defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <process.h>
# include <windows.h>
#else
# include <pthread.h>
# if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
#  include <pthread/qos.h>
# endif
#endif

namespace serval::c_api_detail {

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
using TestDispatchObserverFn = void (*)(void* ctx,
                                        uint64_t dispatch_id,
                                        uint32_t worker_id,
                                        size_t begin,
                                        size_t end,
                                        size_t total_begin,
                                        size_t total_end,
                                        uint64_t os_tid,
                                        int is_exit);

// Packed whitebox pool-failure injection config:
// upper 32 bits = mode (0=off, 1=alloc OOM, 2=worker spawn OOM), lower 32 bits = fail_after.
std::atomic<uint64_t> g_test_pool_fail_cfg{0u};
std::atomic<uint64_t> g_test_pool_workers_started{0u};
std::atomic<uint64_t> g_test_pool_workers_exited{0u};
std::atomic<uint64_t> g_test_pool_workers_joined{0u};
std::atomic_flag g_test_dispatch_obs_lock = ATOMIC_FLAG_INIT;
std::atomic<TestDispatchObserverFn> g_test_dispatch_obs{nullptr};
std::atomic<void*> g_test_dispatch_obs_ctx{nullptr};
std::atomic<uint64_t> g_test_dispatch_seq{0u};

inline uint64_t current_os_tid() noexcept {
# if defined(_WIN32)
    return static_cast<uint64_t>(GetCurrentThreadId());
# else
    uint64_t tid = 0u;
    const pthread_t self = pthread_self();
    const size_t n = (sizeof(tid) < sizeof(self)) ? sizeof(tid) : sizeof(self);
    std::memcpy(&tid, &self, n);
    return tid;
# endif
}
#endif


// ============================================================================
// 100% Zero-Exception Per-Handle Thread Pool (POSIX pthread / Win32)
//   - Zero std::vector, zero std::thread, zero std::atomic::wait.
//   - Checked OS primitive initialization & partial-startup rollback.
//   - POSIX cancellation deferred across publish, barrier wait, and teardown.
//   - Paired 32-bit wake/completion epochs with synchronous completion barrier.
//   - Strict synchronous join before dispatch_range() returns.
//   - Zero thread_local state -> safe to transfer handle ownership across threads.
// ============================================================================

#if !defined(_WIN32)
class ScopedDisableCancel {
public:
    ScopedDisableCancel() noexcept {
        if (pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_state_) == 0) {
            active_ = true;
        }
    }
    ~ScopedDisableCancel() noexcept {
        if (active_) {
            int ignored = 0;
            (void)pthread_setcancelstate(old_state_, &ignored);
        }
    }
    ScopedDisableCancel(const ScopedDisableCancel&) = delete;
    ScopedDisableCancel& operator=(const ScopedDisableCancel&) = delete;

private:
    int old_state_ = PTHREAD_CANCEL_ENABLE;
    bool active_ = false;
};

inline serval_status_t map_posix_resource_error(int rc) noexcept {
    return (rc == ENOMEM || rc == EAGAIN) ? SERVAL_STATUS_OUT_OF_MEMORY
                                          : SERVAL_STATUS_INTERNAL_ERROR;
}
#endif

inline void c_pool_cpu_pause() noexcept {
#if defined(_WIN32)
    YieldProcessor();
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

class CThreadPool {
public:
    // Matches serval::ThreadPool::kSpinIterations (256u): #987 sweep over {32,128,256,1024}
    // wins 7/7 8T C-ABI benchmarks with zero regressions while parking idle helpers in ~4 us.
    static constexpr uint32_t kSpinIterations = 256u;

    static_assert(std::atomic<uint32_t>::is_always_lock_free,
                  "CThreadPool requires lock-free std::atomic<uint32_t>");
    static_assert(std::atomic<bool>::is_always_lock_free,
                  "CThreadPool requires lock-free std::atomic<bool>");
    static CThreadPool* create(uint32_t num_threads, serval_status_t& out_status) noexcept {
        if (num_threads <= 1u) {
            out_status = SERVAL_STATUS_OK;
            return nullptr;
        }
        if (num_threads > SERVAL_MAX_THREADS) {
            out_status = SERVAL_STATUS_INVALID_ARGUMENT;
            return nullptr;
        }

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const uint64_t fail_cfg = g_test_pool_fail_cfg.load(std::memory_order_acquire);
        const uint32_t fail_mode = static_cast<uint32_t>(fail_cfg >> 32u);
        const uint32_t fail_after = static_cast<uint32_t>(fail_cfg & UINT64_C(0xFFFFFFFF));
        if (fail_mode == 1u) {
            out_status = SERVAL_STATUS_OUT_OF_MEMORY;
            return nullptr;
        }
#endif

        void* raw = serval::aligned_alloc_bytes(sizeof(CThreadPool), kPoolCoherenceBytes);
        if (raw == nullptr) {
            out_status = SERVAL_STATUS_OUT_OF_MEMORY;
            return nullptr;
        }
        CThreadPool* pool = ::new (raw) CThreadPool();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const serval_status_t init_st = pool->init(num_threads, fail_mode, fail_after);
#else
        const serval_status_t init_st = pool->init(num_threads);
#endif
        if (init_st != SERVAL_STATUS_OK) {
            pool->~CThreadPool();
            serval::aligned_free_bytes(pool);
            out_status = init_st;
            return nullptr;
        }
        out_status = SERVAL_STATUS_OK;
        return pool;
    }

    static void destroy(CThreadPool* pool) noexcept {
        if (pool == nullptr) {
            return;
        }
        pool->~CThreadPool();
        serval::aligned_free_bytes(pool);
    }

    [[nodiscard]] uint32_t num_threads() const noexcept { return num_threads_; }
    [[nodiscard]] uint32_t started_workers() const noexcept { return started_workers_; }

    [[nodiscard]] serval::ParallelForFn parallel_for_fn() noexcept {
        return serval::ParallelForFn{&CThreadPool::dispatch_trampoline, this, num_threads_};
    }

private:
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
    static constexpr size_t kPoolCoherenceBytes = 128u;
#else
    static constexpr size_t kPoolCoherenceBytes = serval::kCacheLineBytes;
#endif

    struct alignas(kPoolCoherenceBytes) Slot {
        std::atomic<uint32_t> wake_epoch{0u};
        std::atomic<uint32_t> done_epoch{0u};
        std::atomic<uint32_t> sleeping{0u};
        std::atomic<uint32_t> caller_waiting{0u};
        size_t begin = 0u;
        size_t end = 0u;
        uint32_t target_epoch = 0u;
    };

    struct WorkerArg {
        CThreadPool* pool = nullptr;
        uint32_t slot_idx = 0u;
    };

    CThreadPool() noexcept = default;
    ~CThreadPool() noexcept { shutdown(); }

    CThreadPool(const CThreadPool&) = delete;
    CThreadPool& operator=(const CThreadPool&) = delete;

#if defined(_WIN32)
    static unsigned __stdcall worker_entry(void* raw) noexcept {
        auto* arg = static_cast<WorkerArg*>(raw);
        arg->pool->worker_main(arg->slot_idx);
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        g_test_pool_workers_exited.fetch_add(1u, std::memory_order_release);
# endif
        return 0u;
    }

    void lock() noexcept { EnterCriticalSection(&cs_); }
    void unlock() noexcept { LeaveCriticalSection(&cs_); }
    void wait_work() noexcept { SleepConditionVariableCS(&cv_work_, &cs_, INFINITE); }
    void wait_done() noexcept { SleepConditionVariableCS(&cv_done_, &cs_, INFINITE); }
    void broadcast_work() noexcept { WakeAllConditionVariable(&cv_work_); }
    void signal_done() noexcept { WakeConditionVariable(&cv_done_); }
#else
    static void* worker_entry(void* raw) noexcept {
        ScopedDisableCancel no_cancel;
        auto* arg = static_cast<WorkerArg*>(raw);
        arg->pool->worker_main(arg->slot_idx);
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        g_test_pool_workers_exited.fetch_add(1u, std::memory_order_release);
# endif
        return nullptr;
    }

    void lock() noexcept { (void)pthread_mutex_lock(&mu_); }
    void unlock() noexcept { (void)pthread_mutex_unlock(&mu_); }
    void wait_work() noexcept { (void)pthread_cond_wait(&cv_work_, &mu_); }
    void wait_done() noexcept { (void)pthread_cond_wait(&cv_done_, &mu_); }
    void broadcast_work() noexcept { (void)pthread_cond_broadcast(&cv_work_); }
    void signal_done() noexcept { (void)pthread_cond_signal(&cv_done_); }
#endif

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    serval_status_t init(uint32_t num_threads,
                         uint32_t fail_mode,
                         uint32_t fail_after) noexcept {
#else
    serval_status_t init(uint32_t num_threads) noexcept {
#endif
        num_threads_ = num_threads;
        const uint32_t num_helpers = num_threads - 1u;

        slots_raw_ = serval::aligned_alloc_bytes(static_cast<size_t>(num_helpers) * sizeof(Slot),
                                                 alignof(Slot));
        args_raw_ = serval::aligned_alloc_bytes(static_cast<size_t>(num_helpers) * sizeof(WorkerArg),
                                                serval::kCacheLineBytes);
#if defined(_WIN32)
        using ThreadHandle = HANDLE;
#else
        using ThreadHandle = pthread_t;
#endif
        static_assert(std::is_trivially_destructible_v<Slot> &&
                      std::is_nothrow_default_constructible_v<Slot>);
        static_assert(std::is_trivially_destructible_v<WorkerArg> &&
                      std::is_nothrow_default_constructible_v<WorkerArg>);
        static_assert(std::is_trivially_destructible_v<ThreadHandle> &&
                      std::is_nothrow_default_constructible_v<ThreadHandle>);
        threads_raw_ = serval::aligned_alloc_bytes(
            static_cast<size_t>(num_helpers) * sizeof(ThreadHandle), serval::kCacheLineBytes);
        if (slots_raw_ == nullptr || args_raw_ == nullptr || threads_raw_ == nullptr) {
            return SERVAL_STATUS_OUT_OF_MEMORY;
        }
        slots_ = ::new (slots_raw_) Slot[num_helpers];
        args_ = ::new (args_raw_) WorkerArg[num_helpers];
        threads_ = ::new (threads_raw_) ThreadHandle[num_helpers];
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            args_[w].pool = this;
            args_[w].slot_idx = w;
        }

#if defined(_WIN32)
        InitializeCriticalSection(&cs_);
        InitializeConditionVariable(&cv_work_);
        InitializeConditionVariable(&cv_done_);
        sync_inited_ = true;

        for (uint32_t w = 0u; w < num_helpers; ++w) {
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            if (fail_mode == 2u && w == fail_after) {
                return SERVAL_STATUS_OUT_OF_MEMORY;
            }
# endif
            const uintptr_t h = _beginthreadex(nullptr, 0u, &CThreadPool::worker_entry,
                                               args_ + w, 0u, nullptr);
            if (h == 0u) {
                const int err = errno;
                return (err == ENOMEM || err == EAGAIN) ? SERVAL_STATUS_OUT_OF_MEMORY
                                                        : SERVAL_STATUS_INTERNAL_ERROR;
            }
            threads_[w] = reinterpret_cast<HANDLE>(h);
            started_workers_ = w + 1u;
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            g_test_pool_workers_started.fetch_add(1u, std::memory_order_release);
# endif
        }
#else
        if (const int rc = pthread_mutex_init(&mu_, nullptr); rc != 0) {
            return map_posix_resource_error(rc);
        }
        mu_inited_ = true;
        if (const int rc = pthread_cond_init(&cv_work_, nullptr); rc != 0) {
            return map_posix_resource_error(rc);
        }
        cv_work_inited_ = true;
        if (const int rc = pthread_cond_init(&cv_done_, nullptr); rc != 0) {
            return map_posix_resource_error(rc);
        }
        cv_done_inited_ = true;

        for (uint32_t w = 0u; w < num_helpers; ++w) {
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            if (fail_mode == 2u && w == fail_after) {
                return SERVAL_STATUS_OUT_OF_MEMORY;
            }
# endif
            const int rc = pthread_create(&threads_[w], nullptr, &CThreadPool::worker_entry,
                                          args_ + w);
            if (rc != 0) {
                return map_posix_resource_error(rc);
            }
            started_workers_ = w + 1u;
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            g_test_pool_workers_started.fetch_add(1u, std::memory_order_release);
# endif
        }
#endif
        return SERVAL_STATUS_OK;
    }

    void shutdown() noexcept {
#if defined(_WIN32)
        if (sync_inited_) {
            if (started_workers_ > 0u) {
                lock();
                stop_.store(true, std::memory_order_release);
                broadcast_work();
                unlock();
                for (uint32_t w = 0u; w < started_workers_; ++w) {
                    const DWORD wr = WaitForSingleObject(threads_[w], INFINITE);
                    const BOOL cr = CloseHandle(threads_[w]);
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
                    if (wr == WAIT_OBJECT_0 && cr != 0) {
                        g_test_pool_workers_joined.fetch_add(1u, std::memory_order_release);
                    }
# else
                    (void)wr;
                    (void)cr;
# endif
                }
                started_workers_ = 0u;
            }
            DeleteCriticalSection(&cs_);
            sync_inited_ = false;
        }
#else
        ScopedDisableCancel no_cancel;
        if (started_workers_ > 0u && mu_inited_ && cv_work_inited_) {
            lock();
            stop_.store(true, std::memory_order_release);
            broadcast_work();
            unlock();
            for (uint32_t w = 0u; w < started_workers_; ++w) {
                const int jrc = pthread_join(threads_[w], nullptr);
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
                if (jrc == 0) {
                    g_test_pool_workers_joined.fetch_add(1u, std::memory_order_release);
                }
# else
                (void)jrc;
# endif
            }
            started_workers_ = 0u;
        }
        if (cv_done_inited_) {
            (void)pthread_cond_destroy(&cv_done_);
            cv_done_inited_ = false;
        }
        if (cv_work_inited_) {
            (void)pthread_cond_destroy(&cv_work_);
            cv_work_inited_ = false;
        }
        if (mu_inited_) {
            (void)pthread_mutex_destroy(&mu_);
            mu_inited_ = false;
        }
#endif
        if (threads_raw_ != nullptr) {
            serval::aligned_free_bytes(threads_raw_);
            threads_raw_ = nullptr;
            threads_ = nullptr;
        }
        if (args_raw_ != nullptr) {
            serval::aligned_free_bytes(args_raw_);
            args_raw_ = nullptr;
            args_ = nullptr;
        }
        if (slots_raw_ != nullptr) {
            serval::aligned_free_bytes(slots_raw_);
            slots_raw_ = nullptr;
            slots_ = nullptr;
        }
    }

    static void dispatch_trampoline(void* user_ctx,
                                    size_t begin,
                                    size_t end,
                                    serval::ParallelRangeFn task,
                                    void* task_ctx) noexcept {
        static_cast<CThreadPool*>(user_ctx)->dispatch_range(begin, end, task, task_ctx);
    }

    void dispatch_range(size_t begin,
                        size_t end,
                        serval::ParallelRangeFn task,
                        void* task_ctx) noexcept {
        if (begin >= end || task == nullptr) {
            return;
        }
        const size_t total = end - begin;
        const uint32_t max_workers = started_workers_ + 1u;
        const uint32_t active = (total < static_cast<size_t>(max_workers))
                                    ? static_cast<uint32_t>(total)
                                    : max_workers;
        if (active <= 1u) {
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            const TestDispatchObserverFn obs =
                g_test_dispatch_obs.load(std::memory_order_acquire);
            void* const obs_ctx = g_test_dispatch_obs_ctx.load(std::memory_order_acquire);
            const uint64_t did =
                (obs != nullptr) ? (g_test_dispatch_seq.fetch_add(1u, std::memory_order_relaxed) + 1u) : 0u;
            const uint64_t tid = (obs != nullptr) ? current_os_tid() : 0u;
            if (obs != nullptr) {
                obs(obs_ctx, did, 0u, begin, end, begin, end, tid, 0);
            }
#endif
            task(task_ctx, 0u, begin, end);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            if (obs != nullptr) {
                obs(obs_ctx, did, 0u, begin, end, begin, end, tid, 1);
            }
#endif
            return;
        }

#if !defined(_WIN32)
        // Guard the entire parallel dispatch (acquire, caller slice, helper joins, release)
        // against deferred POSIX cancellation so helpers never dangle on caller stack ctx
        // and dispatch_active_ is never left stuck true.
        ScopedDisableCancel no_cancel;
#endif
        bool expected = false;
        if (stop_.load(std::memory_order_acquire) ||
            !dispatch_active_.compare_exchange_strong(
                expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            const TestDispatchObserverFn obs =
                g_test_dispatch_obs.load(std::memory_order_acquire);
            void* const obs_ctx = g_test_dispatch_obs_ctx.load(std::memory_order_acquire);
            const uint64_t did =
                (obs != nullptr) ? (g_test_dispatch_seq.fetch_add(1u, std::memory_order_relaxed) + 1u) : 0u;
            const uint64_t tid = (obs != nullptr) ? current_os_tid() : 0u;
            if (obs != nullptr) {
                obs(obs_ctx, did, 0u, begin, end, begin, end, tid, 0);
            }
#endif
            task(task_ctx, 0u, begin, end);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            if (obs != nullptr) {
                obs(obs_ctx, did, 0u, begin, end, begin, end, tid, 1);
            }
#endif
            return;
        }

        current_task_ = task;
        current_ctx_ = task_ctx;
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const uint64_t did = g_test_dispatch_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
        current_dispatch_id_ = did;
        current_total_begin_ = begin;
        current_total_end_ = end;
#endif

        const size_t base = total / active;
        const size_t rem = total % active;
        const size_t caller_end = begin + base + (rem > 0u ? 1u : 0u);
        size_t cursor = caller_end;

        const uint32_t num_helpers = active - 1u;
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            const uint32_t worker_id = w + 1u;
            const size_t len = base + (worker_id < rem ? 1u : 0u);
            Slot& slot = slots_[w];
            slot.begin = cursor;
            slot.end = cursor + len;
            cursor += len;

            const uint32_t next_ep = slot.target_epoch + 1u;
            slot.target_epoch = next_ep;
            slot.wake_epoch.store(next_ep, std::memory_order_release);
        }
        // Single C++20 [atomics.order] p5 Dekker fence pairing with worker cold-sleep fence.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        bool any_sleeping = false;
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            if (slots_[w].sleeping.load(std::memory_order_relaxed) != 0u) {
                any_sleeping = true;
                break;
            }
        }
        if (any_sleeping) {
            lock();
            broadcast_work();
            unlock();
        }

        // Execute worker 0 slice on the calling thread.
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const TestDispatchObserverFn obs =
            g_test_dispatch_obs.load(std::memory_order_acquire);
        void* const obs_ctx = g_test_dispatch_obs_ctx.load(std::memory_order_acquire);
        const uint64_t tid = (obs != nullptr) ? current_os_tid() : 0u;
        if (obs != nullptr) {
            obs(obs_ctx, did, 0u, begin, caller_end, begin, end, tid, 0);
        }
#endif
        task(task_ctx, 0u, begin, caller_end);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        if (obs != nullptr) {
            obs(obs_ctx, did, 0u, begin, caller_end, begin, end, tid, 1);
        }
#endif

        // Synchronously wait for all dispatched helpers: lock-free spin, cold mutex/condvar park.
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            Slot& slot = slots_[w];
            const uint32_t target = slot.target_epoch;
            uint32_t spins = 0u;
            while (slot.done_epoch.load(std::memory_order_acquire) != target) {
                if (spins < kSpinIterations) {
                    c_pool_cpu_pause();
                    ++spins;
                } else {
                    lock();
                    slot.caller_waiting.store(1u, std::memory_order_relaxed);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    while (slot.done_epoch.load(std::memory_order_acquire) != target) {
                        wait_done();
                    }
                    slot.caller_waiting.store(0u, std::memory_order_relaxed);
                    unlock();
                    break;
                }
            }
        }
        current_task_ = nullptr;
        current_ctx_ = nullptr;
        dispatch_active_.store(false, std::memory_order_release);
    }

    void worker_main(uint32_t slot_idx) noexcept {
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        const uint32_t worker_id = slot_idx + 1u;
        Slot& slot = slots_[slot_idx];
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
                        c_pool_cpu_pause();
                        ++spins;
                    } else {
                        lock();
                        slot.sleeping.store(1u, std::memory_order_relaxed);
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        for (;;) {
                            cur = slot.wake_epoch.load(std::memory_order_acquire);
                            if (cur != seen_epoch || stop_.load(std::memory_order_acquire)) {
                                break;
                            }
                            wait_work();
                        }
                        slot.sleeping.store(0u, std::memory_order_relaxed);
                        unlock();
                        break;
                    }
                }
            }

            if (stop_.load(std::memory_order_acquire)) {
                return;
            }

            seen_epoch = cur;
            const serval::ParallelRangeFn fn = current_task_;
            void* const ctx = current_ctx_;
            const size_t b = slot.begin;
            const size_t e = slot.end;
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            const uint64_t did = current_dispatch_id_;
            const size_t tb = current_total_begin_;
            const size_t te = current_total_end_;
#endif

            if (fn != nullptr && b < e) {
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
                const TestDispatchObserverFn obs =
                    g_test_dispatch_obs.load(std::memory_order_acquire);
                void* const obs_ctx = g_test_dispatch_obs_ctx.load(std::memory_order_acquire);
                const uint64_t tid = (obs != nullptr) ? current_os_tid() : 0u;
                if (obs != nullptr) {
                    obs(obs_ctx, did, worker_id, b, e, tb, te, tid, 0);
                }
#endif
                fn(ctx, worker_id, b, e);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
                if (obs != nullptr) {
                    obs(obs_ctx, did, worker_id, b, e, tb, te, tid, 1);
                }
#endif
            }

            slot.done_epoch.store(seen_epoch, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (slot.caller_waiting.load(std::memory_order_relaxed) != 0u) {
                lock();
                signal_done();
                unlock();
            }
        }
    }

    uint32_t num_threads_ = 1u;
    uint32_t started_workers_ = 0u;
    void* slots_raw_ = nullptr;
    void* args_raw_ = nullptr;
    void* threads_raw_ = nullptr;
    Slot* slots_ = nullptr;
    WorkerArg* args_ = nullptr;
#if defined(_WIN32)
    HANDLE* threads_ = nullptr;
    CRITICAL_SECTION cs_{};
    CONDITION_VARIABLE cv_work_{};
    CONDITION_VARIABLE cv_done_{};
    bool sync_inited_ = false;
#else
    pthread_t* threads_ = nullptr;
    pthread_mutex_t mu_{};
    pthread_cond_t cv_work_{};
    pthread_cond_t cv_done_{};
    bool mu_inited_ = false;
    bool cv_work_inited_ = false;
    bool cv_done_inited_ = false;
#endif
    serval::ParallelRangeFn current_task_ = nullptr;
    void* current_ctx_ = nullptr;
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    uint64_t current_dispatch_id_ = 0u;
    size_t current_total_begin_ = 0u;
    size_t current_total_end_ = 0u;
#endif
    alignas(kPoolCoherenceBytes) std::atomic<bool> dispatch_active_{false};
    alignas(kPoolCoherenceBytes) std::atomic<bool> stop_{false};
};


[[nodiscard]] CThreadPool* c_pool_create(uint32_t num_threads, serval_status_t& out_status) noexcept {
    return CThreadPool::create(num_threads, out_status);
}

void c_pool_destroy(CThreadPool* pool) noexcept {
    CThreadPool::destroy(pool);
}

[[nodiscard]] uint32_t c_pool_num_threads(const CThreadPool* pool) noexcept {
    return (pool != nullptr) ? pool->num_threads() : 0u;
}

[[nodiscard]] uint32_t c_pool_started_workers(const CThreadPool* pool) noexcept {
    return (pool != nullptr) ? pool->started_workers() : 0u;
}

[[nodiscard]] serval::ParallelForFn c_pool_parallel_for_fn(CThreadPool* pool) noexcept {
    return (pool != nullptr) ? pool->parallel_for_fn() : serval::ParallelForFn{};
}

}  // namespace serval::c_api_detail

using namespace serval::c_api_detail;

// ============================================================================
// Version, Status, Tier & ISA Introspection
// ============================================================================

extern "C" {

SERVAL_C_API uint32_t SERVAL_CALL serval_abi_version(void) {
    return SERVAL_C_ABI_VERSION;
}

SERVAL_C_API const char* SERVAL_CALL serval_version_string(void) {
    return "0.1.0";
}

SERVAL_C_API const char* SERVAL_CALL serval_status_string(serval_status_t status) {
    switch (status) {
        case SERVAL_STATUS_DEPENDENT_REPAIR:      return "DependentRepair";
        case SERVAL_STATUS_NEED_DRAIN:            return "NeedDrain";
        case SERVAL_STATUS_INCONSISTENT_EQUATION: return "InconsistentEquation";
        case SERVAL_STATUS_EXPIRED_UNRECOVERABLE: return "ExpiredUnrecoverable";
        case SERVAL_STATUS_AUTH_REQUIRED:         return "AuthRequired";
        default: break;
    }
    serval::Status st{};
    if (!to_cpp_status(status, st)) {
        return "UnknownStatus";
    }
    return serval::status_string(st);
}

SERVAL_C_API const char* SERVAL_CALL serval_tier_name(serval_tier_t tier) {
    switch (tier) {
        case SERVAL_TIER_INVALID: return "Invalid";
        case SERVAL_TIER_8:       return serval::tier_name(serval::Tier::Tier8);
        case SERVAL_TIER_16:      return serval::tier_name(serval::Tier::Tier16);
        case SERVAL_TIER_32:      return serval::tier_name(serval::Tier::Tier32);
        default:                  return "Unknown";
    }
}

SERVAL_C_API const char* SERVAL_CALL serval_isa_name(serval_isa_t isa) {
    serval::IsaLevel level{};
    if (!to_cpp_isa(isa, level)) {
        return "Unknown";
    }
    return serval::isa_level_name(level);
}

SERVAL_C_API serval_isa_t SERVAL_CALL serval_active_isa(void) {
    return to_c_isa(serval::active_isa());
}

SERVAL_C_API serval_isa_t SERVAL_CALL serval_host_max_isa(void) {
    return to_c_isa(serval::supported_isa());
}

SERVAL_C_API const char* SERVAL_CALL serval_active_isa_name(void) {
    return serval::isa_level_name(serval::active_isa());
}

SERVAL_C_API const char* SERVAL_CALL serval_host_max_isa_name(void) {
    return serval::isa_level_name(serval::supported_isa());
}

SERVAL_C_API int SERVAL_CALL serval_isa_supported(serval_isa_t isa) {
    serval::IsaLevel level{};
    if (!to_cpp_isa(isa, level)) {
        return 0;
    }
    return serval::isa_supported(level) ? 1 : 0;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_set_forced_isa(serval_isa_t isa) {
    serval::IsaLevel level{};
    if (!to_cpp_isa(isa, level)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!serval::set_forced_isa(level)) {
        return SERVAL_STATUS_UNSUPPORTED;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API void SERVAL_CALL serval_clear_forced_isa(void) {
    serval::clear_forced_isa();
}

SERVAL_C_API int SERVAL_CALL serval_has_forced_isa(void) {
    return serval::has_forced_isa() ? 1 : 0;
}

// ============================================================================
// Shared Reusable Thread Pool (Sync, Intrusively Reference-Counted)
// ============================================================================

SERVAL_C_API serval_status_t SERVAL_CALL serval_thread_pool_create(
    uint32_t num_threads,
    serval_thread_pool_t** out_pool) {
    if (out_pool == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_pool, sizeof(*out_pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    *out_pool = nullptr;
    if (num_threads > SERVAL_MAX_THREADS) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t eff = (num_threads <= 1u) ? 1u : num_threads;

    serval_thread_pool_t* tp = alloc_handle<serval_thread_pool_t>();
    if (tp == nullptr) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    if (eff > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        tp->pool = c_pool_create(eff, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            free_handle(tp);
            return pool_st;
        }
    }
    tp->eff_threads = eff;
    *out_pool = tp;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_thread_pool_destroy(
    serval_thread_pool_t* pool) {
    serval_thread_pool::release(pool);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_thread_pool_num_threads(
    const serval_thread_pool_t* pool) {
    return (pool != nullptr) ? pool->eff_threads : 0u;
}


#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
void serval_c_test_set_pool_fail_injection(int mode, uint32_t fail_after_workers) {
    const uint32_t packed_mode = (mode == 1 || mode == 2) ? static_cast<uint32_t>(mode) : 0u;
    const uint64_t packed = (static_cast<uint64_t>(packed_mode) << 32u) |
                            static_cast<uint64_t>(fail_after_workers);
    g_test_pool_fail_cfg.store(packed, std::memory_order_release);
}

void serval_c_test_pool_worker_lifecycle_counts(uint64_t* out_started,
                                                uint64_t* out_exited,
                                                uint64_t* out_joined) {
    if (out_started != nullptr) {
        *out_started = g_test_pool_workers_started.load(std::memory_order_acquire);
    }
    if (out_exited != nullptr) {
        *out_exited = g_test_pool_workers_exited.load(std::memory_order_acquire);
    }
    if (out_joined != nullptr) {
        *out_joined = g_test_pool_workers_joined.load(std::memory_order_acquire);
    }
}

// PRECONDITION (whitebox test hook): Callers MUST ensure process-wide dispatch
// quiescence (no active parallel dispatches on any handle) AND process-wide
// serialization across observer changes when installing, replacing, or clearing
// the dispatch observer, and before releasing the old ctx. Internal spinlock
// serialization also prevents concurrent setters from interleaving (fn, ctx).
void serval_c_test_set_dispatch_observer(TestDispatchObserverFn fn, void* ctx) {
    while (g_test_dispatch_obs_lock.test_and_set(std::memory_order_acquire)) {
    }
    if (fn == nullptr) {
        g_test_dispatch_obs.store(nullptr, std::memory_order_release);
        g_test_dispatch_obs_ctx.store(nullptr, std::memory_order_release);
    } else {
        g_test_dispatch_obs_ctx.store(ctx, std::memory_order_release);
        g_test_dispatch_obs.store(fn, std::memory_order_release);
    }
    g_test_dispatch_obs_lock.clear(std::memory_order_release);
}

#endif

}  // extern "C"
