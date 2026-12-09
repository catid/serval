#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

#include "cheetah_rateless/types.hpp"

namespace cheetah {

// ============================================================================
// Low-Level 64-Byte Aligned Memory Allocation Helpers
// ============================================================================

[[nodiscard]] void* aligned_alloc_bytes(size_t bytes, size_t alignment = kWorkspaceAlignment) noexcept;
void aligned_free_bytes(void* ptr) noexcept;

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
namespace detail {

// Test-build-only allocator instrumentation (compiled in only when the library itself is built
// with CHEETAH_RATELESS_ENABLE_TEST_HOOKS=1, i.e. with tests enabled; production allocations stay
// direct). Install/remove only while no other thread is allocating. `fail(bytes, alignment)`
// observes every underlying aligned allocation attempt and returning true forces it to fail;
// `advise(ptr, len)` observes the exact arguments of every Linux MADV_HUGEPAGE request.
struct AlignedAllocTestHooks {
    bool (*fail)(size_t bytes, size_t alignment) noexcept = nullptr;
    void (*advise)(void* ptr, size_t len) noexcept = nullptr;
};
void set_aligned_alloc_test_hooks(const AlignedAllocTestHooks& hooks) noexcept;

}  // namespace detail
#endif

// ============================================================================
// Reusable 64-Byte Aligned Bump-Arena Workspace
//   - Zero heap allocations during hot encode/decode when pre-reserved.
//   - Deterministic scoped rewind via Mark / Scope RAII guard.
//   - Optional non-owning view over caller-provided external aligned memory.
// ============================================================================

class Workspace {
public:
    struct Mark {
        size_t offset = 0u;
        uint64_t generation = 0u;
    };

    class Scope {
    public:
        explicit Scope(Workspace& ws) noexcept : ws_(ws), mark_(ws.mark()) {}
        ~Scope() noexcept { ws_.rewind(mark_); }

        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        Workspace& ws_;
        Mark mark_;
    };

    Workspace() noexcept;
    explicit Workspace(size_t initial_capacity_bytes) noexcept;
    ~Workspace() noexcept;

    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    Workspace(Workspace&& other) noexcept;
    Workspace& operator=(Workspace&& other) noexcept;

    // Create a non-owning Workspace backed by caller-provided memory.
    // The starting address is aligned upward internally to kWorkspaceAlignment (64B).
    [[nodiscard]] static Workspace from_external(void* buffer, size_t bytes) noexcept;

    // Pre-allocate or grow the backing buffer to at least `capacity_bytes` (64B aligned;
    // best-effort 2 MiB alignment and THP advice on Linux for allocations >= 2 MiB,
    // falling back to 64B alignment if 2 MiB allocation is unavailable).
    // Returns false on OOM, overflow, if `used() > 0` when growth is required
    // (to avoid invalidating live pointers), or if this Workspace wraps an external
    // buffer smaller than `capacity_bytes`.
    [[nodiscard]] bool reserve(size_t capacity_bytes) noexcept;

    // Rewind bump pointer to 0 (invalidating live allocations and Marks even if
    // reserve() subsequently fails) and ensure backing capacity is at least `capacity_bytes`.
    // Equivalent to `reset(); return reserve(capacity_bytes);`.
    [[nodiscard]] bool ensure(size_t capacity_bytes) noexcept {
        reset();
        return reserve(capacity_bytes);
    }

    // Rewind the bump pointer to 0 without freeing the backing allocation.
    // Bumps the arena epoch so any previously captured Mark becomes stale.
    void reset() noexcept;
    void clear() noexcept;

    // Free any owned backing allocation and reset all pointers to empty.
    void release() noexcept;

    [[nodiscard]] Mark mark() const noexcept { return Mark{used_, generation_}; }
    void rewind(Mark m) noexcept {
        if (m.generation == generation_ && m.offset <= used_) {
            used_ = m.offset;
        }
    }

    // Allocate `bytes` aligned to `alignment` (must be power of two, default 64B).
    // Returns nullptr if insufficient capacity (never reallocates live arena).
    [[nodiscard]] void* alloc_bytes(size_t bytes, size_t alignment = kWorkspaceAlignment) noexcept;

    // Same as alloc_bytes(), zero-initializing the returned region.
    [[nodiscard]] uint8_t* alloc_zeroed(size_t bytes, size_t alignment = kWorkspaceAlignment) noexcept {
        void* p = alloc_bytes(bytes, alignment);
        if (p != nullptr && bytes > 0u) {
            std::memset(p, 0, bytes);
        }
        return static_cast<uint8_t*>(p);
    }

    // Allocate `count` elements of type T, properly starting their object lifetimes.
    template <typename T>
    [[nodiscard]] T* alloc(size_t count,
                           size_t alignment = (alignof(T) > kWorkspaceAlignment ? alignof(T) : kWorkspaceAlignment)) noexcept {
        static_assert(std::is_trivially_destructible_v<T> &&
                          std::is_nothrow_default_constructible_v<T>,
                      "Workspace::alloc<T> requires trivially destructible, nothrow default-constructible T");
        if (count == 0u || (alignment != 0u && (alignment & (alignment - 1u)) != 0u)) {
            return nullptr;
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            return nullptr;
        }
        const size_t eff_align = (alignment < alignof(T)) ? alignof(T) : alignment;
        void* raw = alloc_bytes(count * sizeof(T), eff_align);
        if (raw == nullptr) {
            return nullptr;
        }
        return ::new (raw) T[count];
    }

    template <typename T>
    [[nodiscard]] T* alloc_zeroed(size_t count,
                                  size_t alignment = (alignof(T) > kWorkspaceAlignment ? alignof(T) : kWorkspaceAlignment)) noexcept {
        static_assert(std::is_trivially_destructible_v<T> &&
                          std::is_nothrow_default_constructible_v<T>,
                      "Workspace::alloc_zeroed<T> requires trivially destructible, nothrow default-constructible T");
        if (count == 0u || (alignment != 0u && (alignment & (alignment - 1u)) != 0u)) {
            return nullptr;
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            return nullptr;
        }
        const size_t eff_align = (alignment < alignof(T)) ? alignof(T) : alignment;
        void* raw = alloc_bytes(count * sizeof(T), eff_align);
        if (raw == nullptr) {
            return nullptr;
        }
        return ::new (raw) T[count]();
    }

    // Allocate `count` uninitialized elements of trivially default-constructible type T
    // (zero runtime writes/zero-fill; explicitly starts T[count] object lifetimes via
    // default-initializing placement new). Caller must initialize elements before reading.
    // Constrained (not static_assert) so `requires` expressions can detect rejected types.
    template <typename T>
        requires(!std::is_const_v<T> && std::is_trivially_default_constructible_v<T> &&
                 std::is_trivially_destructible_v<T> && requires(void* raw, size_t n) { ::new (raw) T[n]; })
    [[nodiscard]] T* alloc_uninit(size_t count,
                                  size_t alignment = (alignof(T) > kWorkspaceAlignment ? alignof(T) : kWorkspaceAlignment)) noexcept {
        if (count == 0u || (alignment != 0u && (alignment & (alignment - 1u)) != 0u)) {
            return nullptr;
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            return nullptr;
        }
        const size_t eff_align = (alignment < alignof(T)) ? alignof(T) : alignment;
        void* raw = alloc_bytes(count * sizeof(T), eff_align);
        if (raw == nullptr) {
            return nullptr;
        }
        return ::new (raw) T[count];
    }

    template <typename T>
    [[nodiscard]] Span<T> alloc_span(size_t count,
                                     size_t alignment = (alignof(T) > kWorkspaceAlignment ? alignof(T) : kWorkspaceAlignment)) noexcept {
        if (count == 0u) {
            return Span<T>{};
        }
        T* p = alloc<T>(count, alignment);
        return (p != nullptr) ? Span<T>{p, count} : Span<T>{};
    }

    template <typename T>
    [[nodiscard]] Span<T> alloc_zeroed_span(size_t count,
                                            size_t alignment = (alignof(T) > kWorkspaceAlignment ? alignof(T) : kWorkspaceAlignment)) noexcept {
        if (count == 0u) {
            return Span<T>{};
        }
        T* p = alloc_zeroed<T>(count, alignment);
        return (p != nullptr) ? Span<T>{p, count} : Span<T>{};
    }

    [[nodiscard]] uint8_t* data() noexcept { return base_; }
    [[nodiscard]] const uint8_t* data() const noexcept { return base_; }
    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] size_t used() const noexcept { return used_; }
    [[nodiscard]] size_t remaining() const noexcept { return capacity_ - used_; }
    [[nodiscard]] size_t high_water_mark() const noexcept { return high_water_; }
    [[nodiscard]] uint64_t heap_allocations() const noexcept { return heap_allocs_; }
    [[nodiscard]] bool is_external() const noexcept { return external_; }
    [[nodiscard]] bool empty() const noexcept { return capacity_ == 0u; }

private:
    static uint64_t next_epoch() noexcept;

    uint8_t* base_ = nullptr;
    size_t capacity_ = 0u;
    size_t used_ = 0u;
    size_t high_water_ = 0u;
    uint64_t heap_allocs_ = 0u;
    uint64_t generation_ = 0u;
    bool owned_ = false;
    bool external_ = false;
};

}  // namespace cheetah
