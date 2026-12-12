// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// 64-byte aligned reusable bump-arena Workspace implementation.
// Compiled at strict baseline ISA with -fno-exceptions -fno-rtti.

// Strict baseline-ISA guard (x86-scoped, excluding ARM64EC which defines _M_X64; the ARM64
// baseline is enforced via -march=armv8-a / /arch:armv8.0). Kept in sync with the codec TUs.
#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__SSE4A__) || defined(__3dNOW__) || defined(__3dNOW_A__) || defined(__POPCNT__) || \
    defined(__ABM__) || defined(__CRC32__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || \
    defined(__AES__) || defined(__VAES__) || defined(__SHA__) || defined(__SHA512__) || \
    defined(__SM3__) || defined(__SM4__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__) || defined(__TBM__) || defined(__LWP__) || defined(__MOVBE__) || \
    defined(__ADX__) || defined(__RDRND__) || defined(__RDSEED__) || defined(__RDPRU__) || \
    defined(__INVPCID__) || defined(__RTM__) || defined(__HLE__) || defined(__CLFLUSHOPT__) || \
    defined(__CLWB__) || defined(__CLZERO__) || defined(__CLDEMOTE__) || defined(__FSGSBASE__) || \
    defined(__XSAVE__) || defined(__XSAVEOPT__) || defined(__XSAVEC__) || defined(__XSAVES__) || \
    defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || \
    defined(__PRFCHW__) || defined(__PREFETCHWT1__) || defined(__PCONFIG__) || defined(__SGX__) || \
    defined(__RDPID__) || defined(__WBNOINVD__) || defined(__WAITPKG__) || \
    defined(__SERIALIZE__) || defined(__TSXLDTRK__) || defined(__UINTR__) || \
    defined(__HRESET__) || defined(__CMPCCXADD__) || defined(__PREFETCHI__) || \
    defined(__PTWRITE__) || defined(__ENQCMD__) || defined(__USERMSR__) || defined(__MOVRS__) || \
    defined(__KL__) || defined(__WIDEKL__) || defined(__AMX_TILE__) || defined(__AMX_AVX512__) || \
    defined(__AMX_FP8__) || defined(__AMX_MOVRS__) || defined(__AMX_TF32__) || \
    defined(__AMX_TRANSPOSE__) || defined(__EGPR__) || defined(__PUSH2POP2__) || \
    defined(__PPX__) || defined(__NDD__) || defined(__CCMP__) || defined(__NF__) || \
    defined(__ZU__) || defined(__CF__) || defined(__APX_F__) || defined(__FMA__) || defined(__FMA4__) || defined(__XOP__) || \
    defined(__F16C__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVXVNNI__) || \
    defined(__AVXIFMA__) || defined(__AVXVNNIINT8__) || defined(__AVXVNNIINT16__) || \
    defined(__AVXNECONVERT__) || defined(__RAOINT__) || defined(__GFNI__) || \
    defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX512BW__) || \
    defined(__AVX512DQ__) || defined(__AVX512CD__) || defined(__AVX512ER__) || \
    defined(__AVX512PF__) || defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || \
    defined(__AVX512IFMA__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || \
    defined(__AVX512VNNI__) || defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || \
    defined(__AVX512BF16__) || defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) || \
    defined(__AVX10_1__) || defined(__AVX10_1_512__) || defined(__AVX10_2__) || \
    defined(__AVX10_2_512__) || (defined(__AVX10_VER__) && __AVX10_VER__ > 0) || \
    defined(__SHSTK__) || defined(__EVEX256__) || defined(__EVEX512__) || \
    (!defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) && \
     defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16))
# error "src/workspace.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/workspace.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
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

namespace serval {

namespace {

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
using AllocFailHook = bool (*)(size_t, size_t) noexcept;
using AdviseHook = void (*)(void*, size_t) noexcept;
// Constant-initialized (zero .init_array); test builds only.
std::atomic<AllocFailHook> g_alloc_fail_hook{nullptr};
std::atomic<AdviseHook> g_advise_hook{nullptr};

[[nodiscard]] bool hook_forces_failure(size_t bytes, size_t alignment) noexcept {
    const AllocFailHook fail = g_alloc_fail_hook.load(std::memory_order_relaxed);
    return fail != nullptr && fail(bytes, alignment);
}
#endif

#if !defined(_WIN32)
[[nodiscard]] void* try_posix_memalign(size_t alignment, size_t bytes) noexcept {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    if (hook_forces_failure(bytes, alignment)) {
        return nullptr;
    }
#endif
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, bytes) != 0) {
        return nullptr;
    }
    return ptr;
}
#endif

#if defined(__linux__) && defined(MADV_HUGEPAGE)
// Single call boundary for THP advice: the observer (test builds) and madvise() always receive
// identical arguments.
void advise_hugepage(void* ptr, size_t len) noexcept {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    const AdviseHook advise = g_advise_hook.load(std::memory_order_relaxed);
    if (advise != nullptr) {
        advise(ptr, len);
    }
#endif
    (void)madvise(ptr, len, MADV_HUGEPAGE);
}
#endif

constexpr uint32_t kWorkspaceSeqBits = 24u;
constexpr uint64_t kWorkspaceSeqMask = (uint64_t{1u} << kWorkspaceSeqBits) - 1u;  // 0xFFFFFFULL
constexpr uint64_t kWorkspaceIdMask =
    (uint64_t{1u} << (64u - kWorkspaceSeqBits)) - 1u;  // 0xFFFFFFFFFFULL
constexpr uint64_t kWorkspaceIdBatch = 4096u;

// Constant-initialized (zero .init_array); allocated in 4096-ID batches per thread
// so construction, move-out, and from_external() avoid global atomic contention.
constinit std::atomic<uint64_t> g_workspace_next_id{1u};

// Atomic-free local generation bump within this Workspace's unique 40-bit instance ID.
// Returns 0 on 24-bit sequence saturation (or zero ID) so the caller allocates a fresh
// 40-bit ID via next_epoch() without ever carrying into another Workspace's ID space.
[[nodiscard]] inline uint64_t try_bump_local_generation(uint64_t cur) noexcept {
    if ((cur >> kWorkspaceSeqBits) != 0u && (cur & kWorkspaceSeqMask) < kWorkspaceSeqMask)
        [[likely]] {
        return cur + 1u;
    }
    return 0u;
}

}  // namespace

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
namespace detail {

void set_aligned_alloc_test_hooks(const AlignedAllocTestHooks& hooks) noexcept {
    g_alloc_fail_hook.store(hooks.fail, std::memory_order_relaxed);
    g_advise_hook.store(hooks.advise, std::memory_order_relaxed);
}

}  // namespace detail
#endif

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
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    if (hook_forces_failure(rounded, alignment)) {
        return nullptr;
    }
#endif
    return _aligned_malloc(rounded, alignment);
#elif defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t kHugePageBytes = size_t{2u} << 20u;
    size_t alloc_align = alignment;
    if (rounded >= kHugePageBytes && alloc_align < kHugePageBytes) {
        alloc_align = kHugePageBytes;
    }
    void* ptr = try_posix_memalign(alloc_align, rounded);
    if (ptr == nullptr) {
        // Best effort: fall back to the requested alignment (no THP advice).
        if (alloc_align == alignment) {
            return nullptr;
        }
        return try_posix_memalign(alignment, rounded);
    }
    if (rounded >= kHugePageBytes) {
        // Advise only the whole-2-MiB prefix strictly within the owned allocation
        // so Linux page-rounding of madvise() never spills into adjacent VM pages.
        const size_t huge_prefix = rounded & ~(kHugePageBytes - 1u);
        if (huge_prefix >= kHugePageBytes) {
            advise_hugepage(ptr, huge_prefix);
        }
    }
    return ptr;
#else
    return try_posix_memalign(alignment, rounded);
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
    // Trivial zero-initialized .tbss storage (zero .init_array, zero TLS destructor).
    static thread_local uint64_t tls_next_id = 0u;
    static thread_local uint64_t tls_end_id = 0u;

    for (;;) {
        if (tls_next_id == tls_end_id) [[unlikely]] {
            const uint64_t base =
                g_workspace_next_id.fetch_add(kWorkspaceIdBatch, std::memory_order_relaxed);
            tls_next_id = base;
            tls_end_id = base + kWorkspaceIdBatch;
        }
        const uint64_t ticket = tls_next_id++;
        const uint64_t id = ticket & kWorkspaceIdMask;
        if (id != 0u) [[likely]] {
            return (id << kWorkspaceSeqBits) | uint64_t{1u};
        }
    }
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
    if (const uint64_t next_gen = try_bump_local_generation(generation_); next_gen != 0u) [[likely]] {
        generation_ = next_gen;
    } else {
        generation_ = next_epoch();
    }
}

void Workspace::clear() noexcept {
    used_ = 0u;
    if (const uint64_t next_gen = try_bump_local_generation(generation_); next_gen != 0u) [[likely]] {
        generation_ = next_gen;
    } else {
        generation_ = next_epoch();
    }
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
    if (const uint64_t next_gen = try_bump_local_generation(generation_); next_gen != 0u) [[likely]] {
        generation_ = next_gen;
    } else {
        generation_ = next_epoch();
    }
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
    if (const uint64_t next_gen = try_bump_local_generation(generation_); next_gen != 0u) [[likely]] {
        generation_ = next_gen;
    } else {
        generation_ = next_epoch();
    }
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

}  // namespace serval
