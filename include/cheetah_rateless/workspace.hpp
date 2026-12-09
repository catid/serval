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
    // 2 MiB-aligned with THP advice on Linux for allocations >= 2 MiB).
    // Returns false on OOM, overflow, if `used() > 0` (to avoid invalidating live pointers),
    // or if this Workspace wraps an external buffer smaller than `capacity_bytes`.
    [[nodiscard]] bool reserve(size_t capacity_bytes) noexcept;

    // Rewind bump pointer to 0 and ensure backing capacity is at least `capacity_bytes`.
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
        if (count == 0u) {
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
        if (count == 0u) {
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

    // Allocate `count` uninitialized elements of trivially-copyable type T without
    // running default member initializers (avoiding multi-MiB zero-fills on large
    // scratch arrays). Caller must initialize elements before reading them.
    template <typename T>
    [[nodiscard]] T* alloc_uninit(size_t count,
                                  size_t alignment = (alignof(T) > kWorkspaceAlignment ? alignof(T) : kWorkspaceAlignment)) noexcept {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                      "Workspace::alloc_uninit<T> requires trivially copyable, trivially destructible T");
        if (count == 0u) {
            return nullptr;
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            return nullptr;
        }
        const size_t bytes = count * sizeof(T);
        const size_t eff_align = (alignment < alignof(T)) ? alignof(T) : alignment;
        void* raw = alloc_bytes(bytes, eff_align);
        if (raw == nullptr) {
            return nullptr;
        }
        // Implicitly create T[count] lifetime in reused arena storage (C++20 [intro.object]/13)
        // with zero runtime writes/initialization.
        return std::launder(reinterpret_cast<T*>(::new (raw) unsigned char[bytes]));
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
