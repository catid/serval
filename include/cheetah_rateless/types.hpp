#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

namespace serval {

// ============================================================================
// Library Version Constants
// ============================================================================

inline constexpr uint32_t kVersionMajor = 0u;
inline constexpr uint32_t kVersionMinor = 1u;
inline constexpr uint32_t kVersionPatch = 0u;

[[nodiscard]] constexpr const char* version_string() noexcept {
    return "0.1.0";
}

// ============================================================================
// Alignment, Cache & Domain Constants
// ============================================================================

inline constexpr size_t kCacheLineBytes = 64u;
inline constexpr size_t kSimdAlignment = 32u;
inline constexpr size_t kWorkspaceAlignment = 64u;
inline constexpr uint32_t kMaxTransformDim = 24u;
inline constexpr uint32_t kMaxTowerDim = 32u;
inline constexpr uint32_t kMaxDomainSize = uint32_t{1u} << kMaxTransformDim;  // 16,777,216 (max FFT / Block-0 T)
inline constexpr uint64_t kMaxCoordCount = uint64_t{1u} << kMaxTowerDim;      // 4,294,967,296 (full GF(2^32) horizon)

// ============================================================================
// Runtime SIMD ISA Tier
// ============================================================================

enum class IsaLevel : uint8_t {
    Scalar = 0,
    Neon = 1,
    Ssse3 = 2,
    Avx128 = 3,
    Avx2 = 4,
    Avx2Gfni = 5,
    Avx512 = 6,
    Avx512Gfni = 7,
};

[[nodiscard]] constexpr const char* isa_level_name(IsaLevel isa) noexcept {
    switch (isa) {
        case IsaLevel::Scalar:     return "Scalar";
        case IsaLevel::Neon:       return "Neon";
        case IsaLevel::Ssse3:      return "Ssse3";
        case IsaLevel::Avx128:     return "Avx128";
        case IsaLevel::Avx2:       return "Avx2";
        case IsaLevel::Avx2Gfni:   return "Avx2Gfni";
        case IsaLevel::Avx512:     return "Avx512";
        case IsaLevel::Avx512Gfni: return "Avx512Gfni";
    }
    return "Unknown";
}

[[nodiscard]] constexpr const char* isa_name(IsaLevel isa) noexcept {
    return isa_level_name(isa);
}

// ============================================================================
// Artin-Schreier Field Escalation Tier
//   Tier8  : GF(2^8)  (domain up to 2^8  = 256,        1 byte plane)
//   Tier16 : GF(2^16) (domain up to 2^16 = 65,536,     2 byte planes)
//   Tier32 : GF(2^32) (domain up to 2^24 = 16,777,216, 4 byte planes)
// ============================================================================

enum class Tier : uint8_t {
    Tier8 = 1,
    Tier16 = 2,
    Tier32 = 3,
};

[[nodiscard]] constexpr uint32_t tier_bits(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8:  return 8u;
        case Tier::Tier16: return 16u;
        case Tier::Tier32: return 32u;
    }
    return 0u;
}

[[nodiscard]] constexpr uint32_t tier_planes(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8:  return 1u;
        case Tier::Tier16: return 2u;
        case Tier::Tier32: return 4u;
    }
    return 0u;
}

[[nodiscard]] constexpr uint32_t tier_max_dim(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8:  return 8u;
        case Tier::Tier16: return 16u;
        case Tier::Tier32: return 24u;
    }
    return 0u;
}

[[nodiscard]] constexpr uint32_t tier_max_domain(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8:  return uint32_t{1u} << 8u;
        case Tier::Tier16: return uint32_t{1u} << 16u;
        case Tier::Tier32: return uint32_t{1u} << 24u;
    }
    return 0u;
}

[[nodiscard]] constexpr Tier tier_for_coord(uint32_t coord) noexcept {
    if (coord < (uint32_t{1u} << 8u)) {
        return Tier::Tier8;
    }
    if (coord < (uint32_t{1u} << 16u)) {
        return Tier::Tier16;
    }
    return Tier::Tier32;
}

[[nodiscard]] constexpr const char* tier_name(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8:  return "Tier8(GF256)";
        case Tier::Tier16: return "Tier16(GF65536)";
        case Tier::Tier32: return "Tier32(GF2^32)";
    }
    return "Unknown";
}

// ============================================================================
// Error / Status Codes (Zero-Exception Core Library)
// ============================================================================

enum class Status : int32_t {
    Ok = 0,
    NeedMorePackets = 1,
    InvalidArgument = -1,
    InvalidSize = -2,
    BadAlignment = -3,
    WorkspaceTooSmall = -4,
    OutOfMemory = -5,
    CapacityExceeded = -6,
    DuplicatePacket = -7,
    Unsupported = -8,
    InternalError = -9,
};

[[nodiscard]] constexpr bool is_ok(Status s) noexcept {
    return s == Status::Ok;
}

[[nodiscard]] constexpr const char* status_string(Status s) noexcept {
    switch (s) {
        case Status::Ok:                return "Ok";
        case Status::NeedMorePackets:   return "NeedMorePackets";
        case Status::InvalidArgument:   return "InvalidArgument";
        case Status::InvalidSize:       return "InvalidSize";
        case Status::BadAlignment:      return "BadAlignment";
        case Status::WorkspaceTooSmall: return "WorkspaceTooSmall";
        case Status::OutOfMemory:       return "OutOfMemory";
        case Status::CapacityExceeded:  return "CapacityExceeded";
        case Status::DuplicatePacket:   return "DuplicatePacket";
        case Status::Unsupported:       return "Unsupported";
        case Status::InternalError:     return "InternalError";
    }
    return "UnknownStatus";
}

// ============================================================================
// Span / Slice Aliases & Bit/Alignment Helpers
// ============================================================================

template <typename T>
using Span = std::span<T>;

template <typename T>
using Slice = std::span<T>;

using ByteSpan = Span<uint8_t>;
using ConstByteSpan = Span<const uint8_t>;
using ByteSlice = Slice<uint8_t>;
using ConstByteSlice = Slice<const uint8_t>;

template <typename T>
[[nodiscard]] constexpr Slice<T> make_slice(T* ptr, size_t count) noexcept {
    return Slice<T>{ptr, count};
}

template <typename T>
[[nodiscard]] constexpr Slice<T> subslice(Slice<T> s, size_t offset, size_t count) noexcept {
    if (offset >= s.size()) {
        return Slice<T>{};
    }
    const size_t avail = s.size() - offset;
    return s.subspan(offset, count < avail ? count : avail);
}

[[nodiscard]] constexpr bool is_pow2(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

[[nodiscard]] constexpr bool is_pow2_size(size_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

[[nodiscard]] constexpr size_t align_up(size_t value, size_t alignment) noexcept {
    if (alignment <= 1u) {
        return value;
    }
    if (!is_pow2_size(alignment)) {
        return 0u;
    }
    const size_t mask = alignment - 1u;
    if (value > std::numeric_limits<size_t>::max() - mask) {
        return 0u;
    }
    return (value + mask) & ~mask;
}

[[nodiscard]] inline bool is_aligned(const void* ptr, size_t alignment) noexcept {
    if (alignment == 0u || !is_pow2_size(alignment)) {
        return false;
    }
    if (alignment == 1u) {
        return true;
    }
    return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1u)) == 0u;
}

[[nodiscard]] constexpr uint32_t next_pow2(uint32_t v) noexcept {
    if (v <= 1u) {
        return 1u;
    }
    if (v > (uint32_t{1u} << 31u)) {
        return 0u;
    }
    return uint32_t{1u} << (32u - static_cast<uint32_t>(std::countl_zero(v - 1u)));
}

[[nodiscard]] constexpr uint32_t floor_log2(uint32_t v) noexcept {
    return (v <= 1u) ? 0u : (31u - static_cast<uint32_t>(std::countl_zero(v)));
}

[[nodiscard]] constexpr uint32_t ceil_log2(uint32_t v) noexcept {
    return (v <= 1u) ? 0u : (32u - static_cast<uint32_t>(std::countl_zero(v - 1u)));
}

// ============================================================================
// Zero-Shuffle Quarter-Plane Layout Helpers
//   A packet of S bytes is partitioned into 4 contiguous byte planes of length
//   L = (S + 3) / 4 bytes (padded with trailing zero bytes in the final lanes),
//   each aligned to kSimdAlignment (32 bytes) for AVX2 / GFNI streaming.
// ============================================================================

inline constexpr size_t kAliasConflictModulus = 1024u;

// Cache-line aligned (>= 64B) row stride free of 1024B L1d/L2 set-associativity
// aliasing (eliminates up to 12x set-conflict thrashing on Zen 5 at power-of-two
// strides like 4K/16K/32K).
//   - Supported `min_align` is any power of two >= kCacheLineBytes (other values
//     fall back to kCacheLineBytes).
//   - For `align < kAliasConflictModulus` (64, 128, 256, 512), pads `+align`
//     whenever `(stride & (kAliasConflictModulus - 1)) == 0`, preserving BOTH
//     `stride % align == 0` and `(stride % 1024) != 0`.
//   - For `align >= kAliasConflictModulus` (>= 1024), every multiple of `align`
//     is necessarily `0 mod 1024`, so the requested alignment is preserved
//     without breaking `stride % align == 0`.
// Returns 0 if `plane_bytes == 0` or on `size_t` overflow.
[[nodiscard]] constexpr size_t alias_free_row_stride(
    size_t plane_bytes,
    size_t min_align = kCacheLineBytes) noexcept {
    if (plane_bytes == 0u) {
        return 0u;
    }
    const size_t align = (min_align >= kCacheLineBytes && is_pow2_size(min_align))
                             ? min_align
                             : kCacheLineBytes;
    size_t s = align_up(plane_bytes, align);
    if (s == 0u) {
        return 0u;
    }
    if (align < kAliasConflictModulus && (s & (kAliasConflictModulus - 1u)) == 0u) {
        if (s > std::numeric_limits<size_t>::max() - align) {
            return 0u;
        }
        s += align;
    }
    return s;
}

[[nodiscard]] constexpr size_t quarter_plane_bytes(size_t packet_bytes) noexcept {
    return (packet_bytes >> 2u) + ((packet_bytes & 3u) != 0u ? 1u : 0u);
}

[[nodiscard]] constexpr size_t quarter_plane_stride(size_t packet_bytes) noexcept {
    return align_up(quarter_plane_bytes(packet_bytes), kSimdAlignment);
}

struct QuarterPlaneView {
    uint8_t* plane[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t plane_bytes = 0u;
    size_t stride_bytes = 0u;
};

struct ConstQuarterPlaneView {
    const uint8_t* plane[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t plane_bytes = 0u;
    size_t stride_bytes = 0u;
};

// ============================================================================
// Zero-Allocation, Zero-RTTI, Zero-Exception Parallel-For Callback
//
// Custom DispatchFn Contract:
//   - Must partition [begin, end) into pairwise-disjoint half-open subranges
//     covering the entire interval [begin, end) exactly once.
//   - Must supply a unique `worker_id` in [0, num_threads) across concurrently
//     executing invocations of `task`.
//   - Must execute synchronously and join all workers (making all memory writes
//     happens-before visible to the caller) BEFORE returning, because `task_ctx`
//     points to a stack-local CallableHolder inside `run()`.
// ============================================================================

using ParallelRangeFn = void (*)(void* task_ctx, uint32_t worker_id, size_t begin, size_t end) noexcept;

struct ParallelForFn {
    using DispatchFn = void (*)(void* user_ctx,
                                size_t begin,
                                size_t end,
                                ParallelRangeFn task,
                                void* task_ctx) noexcept;

    DispatchFn dispatch = nullptr;
    void* user_ctx = nullptr;
    uint32_t num_threads = 1u;

    constexpr ParallelForFn() noexcept = default;
    constexpr ParallelForFn(DispatchFn fn, void* ctx, uint32_t threads = 1u) noexcept
        : dispatch(fn), user_ctx(ctx), num_threads(threads == 0u ? 1u : threads) {}

    [[nodiscard]] constexpr bool enabled() const noexcept {
        return dispatch != nullptr && num_threads > 1u;
    }

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return dispatch != nullptr;
    }

    // Invokes `fn(begin, end)` or `fn(worker_id, begin, end)` over subranges
    // partitioning [begin, end). Runs inline if unbound or trivial.
    template <typename Fn>
    void run(size_t begin, size_t end, Fn&& fn) const noexcept {
        if (begin >= end) {
            return;
        }
        constexpr bool kTakesWorkerId = std::is_invocable_v<Fn&, uint32_t, size_t, size_t>;
        static_assert(kTakesWorkerId || std::is_invocable_v<Fn&, size_t, size_t>,
                      "ParallelForFn callback must accept (size_t, size_t) or (uint32_t, size_t, size_t)");

        if (!dispatch || num_threads <= 1u || (end - begin) <= 1u) {
            if constexpr (kTakesWorkerId) {
                fn(uint32_t{0u}, size_t{begin}, size_t{end});
            } else {
                fn(size_t{begin}, size_t{end});
            }
            return;
        }

        // Wrap reference in an object holder so free functions, function pointers,
        // lambdas, and functors all pass cleanly through a standard-compliant void*.
        struct CallableHolder {
            Fn& fn;
        };
        CallableHolder holder{fn};
        auto trampoline = [](void* raw, uint32_t worker_id, size_t b, size_t e) noexcept {
            CallableHolder* h = static_cast<CallableHolder*>(raw);
            if constexpr (kTakesWorkerId) {
                h->fn(uint32_t{worker_id}, size_t{b}, size_t{e});
            } else {
                (void)worker_id;
                h->fn(size_t{b}, size_t{e});
            }
        };
        dispatch(user_ctx, begin, end, trampoline, std::addressof(holder));
    }

    template <typename Fn>
    void run(size_t count, Fn&& fn) const noexcept {
        run(size_t{0u}, count, std::forward<Fn>(fn));
    }

    template <typename Fn>
    void operator()(size_t begin, size_t end, Fn&& fn) const noexcept {
        run(begin, end, std::forward<Fn>(fn));
    }

    template <typename Fn>
    void operator()(size_t count, Fn&& fn) const noexcept {
        run(size_t{0u}, count, std::forward<Fn>(fn));
    }
};

}  // namespace serval

// Primary namespace is `serval`. `cheetah_rateless` is a permanent alias. The legacy `cheetah`
// alias is provided for source compatibility unless it would collide with catid/cheetah's own
// `namespace cheetah` (its <cheetah.h>/<cheetah.hpp> define CHEETAH_RS_H when included first)
// or the user opts out with SERVAL_NO_CHEETAH_ALIAS (required when including <cheetah.hpp>
// AFTER serval headers in the same translation unit).
namespace cheetah_rateless = ::serval;
#if !defined(CHEETAH_RS_H) && !defined(SERVAL_NO_CHEETAH_ALIAS)
namespace cheetah = ::serval;
#endif
