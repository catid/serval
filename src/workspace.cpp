// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// 64-byte aligned reusable bump-arena Workspace implementation.
// Compiled at strict baseline ISA with -fno-exceptions -fno-rtti.

#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__PCLMUL__) || defined(__POPCNT__) || defined(__BMI__) || defined(__BMI2__) ||   \
    defined(__LZCNT__) || defined(__MOVBE__) || defined(__FMA__) || defined(__F16C__) ||     \
    defined(__AVX__) || defined(__AVX2__) || defined(__GFNI__) || defined(__VPCLMULQDQ__) || \
    defined(__AVX512F__)
# error "src/workspace.cpp must be compiled at strict baseline ISA"
#endif

#include "cheetah_rateless/workspace.hpp"

#include <atomic>
#include <cstdlib>
#include <limits>
#include <utility>

#if defined(_WIN32)
# include <malloc.h>
#elif defined(__linux__)
# include <sys/mman.h>
#endif

namespace cheetah {

void* aligned_alloc_bytes(size_t bytes, size_t alignment) noexcept {
    if (bytes == 0u) {
        return nullptr;
    }
    // Require power-of-two alignment (0 selects default minimum alignment).
    if (alignment != 0u && (alignment & (alignment - 1u)) != 0u) {
        return nullptr;
    }
    if (alignment < sizeof(void*)) {
        alignment = sizeof(void*);
    }
    if (bytes > std::numeric_limits<size_t>::max() - (alignment - 1u)) {
        return nullptr;
    }
    const size_t rounded = (bytes + (alignment - 1u)) & ~(alignment - 1u);

#if defined(_WIN32)
    return _aligned_malloc(rounded, alignment);
#elif defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t kHugePageBytes = size_t{2u} << 20u;
    size_t alloc_align = alignment;
    if (rounded >= kHugePageBytes && alloc_align < kHugePageBytes) {
        alloc_align = kHugePageBytes;
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alloc_align, rounded) != 0) {
        if (alloc_align == alignment || posix_memalign(&ptr, alignment, rounded) != 0) {
            return nullptr;
        }
    } else if (rounded >= kHugePageBytes) {
        // Advise only the whole-2-MiB prefix strictly within the owned allocation
        // so Linux page-rounding of madvise() never spills into adjacent VM pages.
        const size_t huge_prefix = rounded & ~(kHugePageBytes - 1u);
        if (huge_prefix >= kHugePageBytes) {
            (void)madvise(ptr, huge_prefix, MADV_HUGEPAGE);
        }
    }
    return ptr;
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, rounded) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void aligned_free_bytes(void* ptr) noexcept {
    if (!ptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

uint64_t Workspace::next_epoch() noexcept {
    static std::atomic<uint64_t> g_epoch{1u};
    return g_epoch.fetch_add(1u, std::memory_order_relaxed);
}

Workspace::Workspace() noexcept : generation_(next_epoch()) {}

Workspace::Workspace(size_t initial_capacity_bytes) noexcept : generation_(next_epoch()) {
    if (initial_capacity_bytes > 0u) {
        (void)reserve(initial_capacity_bytes);
    }
}

Workspace::~Workspace() noexcept {
    release();
}

Workspace::Workspace(Workspace&& other) noexcept
    : base_(std::exchange(other.base_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0u)),
      used_(std::exchange(other.used_, 0u)),
      high_water_(std::exchange(other.high_water_, 0u)),
      heap_allocs_(std::exchange(other.heap_allocs_, 0u)),
      generation_(std::exchange(other.generation_, next_epoch())),
      owned_(std::exchange(other.owned_, false)),
      external_(std::exchange(other.external_, false)) {}

Workspace& Workspace::operator=(Workspace&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0u);
        used_ = std::exchange(other.used_, 0u);
        high_water_ = std::exchange(other.high_water_, 0u);
        heap_allocs_ = std::exchange(other.heap_allocs_, 0u);
        generation_ = std::exchange(other.generation_, next_epoch());
        owned_ = std::exchange(other.owned_, false);
        external_ = std::exchange(other.external_, false);
    }
    return *this;
}

void Workspace::reset() noexcept {
    used_ = 0u;
    generation_ = next_epoch();
}

void Workspace::clear() noexcept {
    used_ = 0u;
    generation_ = next_epoch();
}

Workspace Workspace::from_external(void* buffer, size_t bytes) noexcept {
    Workspace ws;
    ws.external_ = true;
    ws.owned_ = false;
    if (!buffer || bytes == 0u) {
        return ws;
    }
    const uintptr_t raw = reinterpret_cast<uintptr_t>(buffer);
    const uintptr_t mask = static_cast<uintptr_t>(kWorkspaceAlignment - 1u);
    if (raw > std::numeric_limits<uintptr_t>::max() - mask) {
        return ws;
    }
    const uintptr_t aligned = (raw + mask) & ~mask;
    const size_t pad = static_cast<size_t>(aligned - raw);
    if (pad >= bytes) {
        return ws;
    }
    ws.base_ = reinterpret_cast<uint8_t*>(aligned);
    ws.capacity_ = bytes - pad;
    ws.used_ = 0u;
    ws.high_water_ = 0u;
    ws.heap_allocs_ = 0u;
    return ws;
}

bool Workspace::reserve(size_t capacity_bytes) noexcept {
    if (capacity_bytes <= capacity_) {
        return true;
    }
    // Never relocate while allocations are live (would dangle pointers),
    // and never reallocate a caller-owned external buffer.
    if (used_ > 0u || external_) {
        return false;
    }
    if (capacity_bytes > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
        return false;
    }
    const size_t rounded = align_up(capacity_bytes, kWorkspaceAlignment);
    void* fresh = aligned_alloc_bytes(rounded, kWorkspaceAlignment);
    if (!fresh) {
        return false;
    }
    if (owned_ && base_ != nullptr) {
        aligned_free_bytes(base_);
    }
    base_ = static_cast<uint8_t*>(fresh);
    capacity_ = rounded;
    used_ = 0u;
    owned_ = true;
    ++heap_allocs_;
    generation_ = next_epoch();
    return true;
}

void Workspace::release() noexcept {
    if (owned_ && base_ != nullptr) {
        aligned_free_bytes(base_);
    }
    base_ = nullptr;
    capacity_ = 0u;
    used_ = 0u;
    high_water_ = 0u;
    owned_ = false;
    external_ = false;
    generation_ = next_epoch();
}

void* Workspace::alloc_bytes(size_t bytes, size_t alignment) noexcept {
    if (bytes == 0u) {
        return nullptr;
    }
    if (alignment == 0u) {
        alignment = 1u;
    }
    if ((alignment & (alignment - 1u)) != 0u) {
        return nullptr;
    }
    if (base_ == nullptr) {
        return nullptr;
    }

    // Align relative to actual address so alignments > kWorkspaceAlignment also hold.
    const uintptr_t cur_addr = reinterpret_cast<uintptr_t>(base_) + used_;
    const uintptr_t mask = static_cast<uintptr_t>(alignment - 1u);
    if (cur_addr > std::numeric_limits<uintptr_t>::max() - mask) {
        return nullptr;
    }
    const uintptr_t aligned_addr = (cur_addr + mask) & ~mask;
    const size_t pad = static_cast<size_t>(aligned_addr - cur_addr);

    if (pad > capacity_ - used_) {
        return nullptr;
    }
    const size_t aligned_off = used_ + pad;
    if (bytes > capacity_ - aligned_off) {
        return nullptr;
    }

    void* result = base_ + aligned_off;
    used_ = aligned_off + bytes;
    if (used_ > high_water_) {
        high_water_ = used_;
    }
    return result;
}

}  // namespace cheetah
