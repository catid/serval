// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Cycle-1 S-5 Experimental Mode-1 Profiles (strictly gated on SERVAL_ENABLE_EXPERIMENTAL_V2):
//   - SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL (101): K in [64, 256], GF(2^16) (0x11B, u^2+u+0x20),
//       in-place O(e^2) 1-array Cauchy-Schur LU (<= 70*K + 512 B total RAM @ S=64 B!).
//   - SERVAL_WIRE_V2_BLOCK_B32_HEAVY    (102): K in {1024, 4096}, N = K + 32, b = 104/224,
//       32 dense GF(2^64) checks + aligned circular-cut band repairs (<= 92,160 / 391,680 B!).
//   - SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT (103): K in [64, 4096], GF(2^32) (v^2+v+0x2000),
//       in-place O(e^2) 1-array Cauchy-Schur LU (<= 295,936 B = 1.12890625x @ K=4096, S=64 B!).
//
// Pure ISA BASELINE TU (ZERO SIMD intrinsics, ZERO tzcnt/lzcnt/popcnt, ZERO heap allocs).

#include "internal/v2_fountain/v2_fountain_internal.hpp"

#include <cstring>
#include <type_traits>

namespace serval {
namespace v2 {
namespace fountain {

#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2

namespace {

#if defined(_MSC_VER)
#define V2_S5_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define V2_S5_NOINLINE __attribute__((noinline))
#else
#define V2_S5_NOINLINE
#endif

// ============================================================================
// Portable Alignment, Overflow & Pointer Preflight Helpers (Zero Heap / Zero SIMD)
// ============================================================================

inline size_t align_up_64(size_t x) noexcept {
    return (x + 63u) & ~size_t{63u};
}

inline bool is_aligned_64(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{63u}) == 0u;
}

inline bool checked_mul_sz(size_t a, size_t b, size_t* out) noexcept {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

inline bool checked_add_sz(size_t a, size_t b, size_t* out) noexcept {
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
    return true;
}

inline bool span_valid(const void* ptr, size_t bytes) noexcept {
    if (bytes == 0u) return true;
    if (ptr == nullptr) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    return bytes <= (UINTPTR_MAX - p);
}

inline bool ranges_overlap(const void* a, size_t a_bytes,
                           const void* b, size_t b_bytes) noexcept {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return (a0 < b1) && (b0 < a1);
}

inline bool is_borrowing_mode(const Options& opts) noexcept {
    constexpr uint32_t kBorrowBoth = kFlagBorrowSource | kFlagBorrowRepair;
    return (opts.flags & kBorrowBoth) == kBorrowBoth;
}

template <typename T>
inline T* start_array(void* raw, size_t count) noexcept {
    static_assert(!std::is_const_v<T> &&
                      std::is_trivially_default_constructible_v<T> &&
                      std::is_trivially_destructible_v<T>,
                  "start_array requires trivial non-const types");
    const size_t bytes = count * sizeof(T);
    if (bytes == 0u) return static_cast<T*>(raw);
    return static_cast<T*>(std::memmove(raw, raw, bytes));
}

inline uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8u) |
           (static_cast<uint64_t>(p[2]) << 16u) |
           (static_cast<uint64_t>(p[3]) << 24u) |
           (static_cast<uint64_t>(p[4]) << 32u) |
           (static_cast<uint64_t>(p[5]) << 40u) |
           (static_cast<uint64_t>(p[6]) << 48u) |
           (static_cast<uint64_t>(p[7]) << 56u);
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void store_le64(uint8_t* p, uint64_t v) noexcept {
    store_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    store_le32(p + 4u, static_cast<uint32_t>(v >> 32u));
}

// ============================================================================
// Exact Serval Tower Finite Fields: GF(2^8), GF(2^16), GF(2^32), GF(2^64)
// Matches oracle_s5_s64b.py & include/cheetah_rateless/tower.hpp bit-for-bit!
// ============================================================================

static constexpr uint8_t kGf8Inv[256] = {
    0x00, 0x01, 0x8d, 0xf6, 0xcb, 0x52, 0x7b, 0xd1, 0xe8, 0x4f, 0x29, 0xc0, 0xb0, 0xe1, 0xe5, 0xc7,
    0x74, 0xb4, 0xaa, 0x4b, 0x99, 0x2b, 0x60, 0x5f, 0x58, 0x3f, 0xfd, 0xcc, 0xff, 0x40, 0xee, 0xb2,
    0x3a, 0x6e, 0x5a, 0xf1, 0x55, 0x4d, 0xa8, 0xc9, 0xc1, 0x0a, 0x98, 0x15, 0x30, 0x44, 0xa2, 0xc2,
    0x2c, 0x45, 0x92, 0x6c, 0xf3, 0x39, 0x66, 0x42, 0xf2, 0x35, 0x20, 0x6f, 0x77, 0xbb, 0x59, 0x19,
    0x1d, 0xfe, 0x37, 0x67, 0x2d, 0x31, 0xf5, 0x69, 0xa7, 0x64, 0xab, 0x13, 0x54, 0x25, 0xe9, 0x09,
    0xed, 0x5c, 0x05, 0xca, 0x4c, 0x24, 0x87, 0xbf, 0x18, 0x3e, 0x22, 0xf0, 0x51, 0xec, 0x61, 0x17,
    0x16, 0x5e, 0xaf, 0xd3, 0x49, 0xa6, 0x36, 0x43, 0xf4, 0x47, 0x91, 0xdf, 0x33, 0x93, 0x21, 0x3b,
    0x79, 0xb7, 0x97, 0x85, 0x10, 0xb5, 0xba, 0x3c, 0xb6, 0x70, 0xd0, 0x06, 0xa1, 0xfa, 0x81, 0x82,
    0x83, 0x7e, 0x7f, 0x80, 0x96, 0x73, 0xbe, 0x56, 0x9b, 0x9e, 0x95, 0xd9, 0xf7, 0x02, 0xb9, 0xa4,
    0xde, 0x6a, 0x32, 0x6d, 0xd8, 0x8a, 0x84, 0x72, 0x2a, 0x14, 0x9f, 0x88, 0xf9, 0xdc, 0x89, 0x9a,
    0xfb, 0x7c, 0x2e, 0xc3, 0x8f, 0xb8, 0x65, 0x48, 0x26, 0xc8, 0x12, 0x4a, 0xce, 0xe7, 0xd2, 0x62,
    0x0c, 0xe0, 0x1f, 0xef, 0x11, 0x75, 0x78, 0x71, 0xa5, 0x8e, 0x76, 0x3d, 0xbd, 0xbc, 0x86, 0x57,
    0x0b, 0x28, 0x2f, 0xa3, 0xda, 0xd4, 0xe4, 0x0f, 0xa9, 0x27, 0x53, 0x04, 0x1b, 0xfc, 0xac, 0xe6,
    0x7a, 0x07, 0xae, 0x63, 0xc5, 0xdb, 0xe2, 0xea, 0x94, 0x8b, 0xc4, 0xd5, 0x9d, 0xf8, 0x90, 0x6b,
    0xb1, 0x0d, 0xd6, 0xeb, 0xc6, 0x0e, 0xcf, 0xad, 0x08, 0x4e, 0xd7, 0xe3, 0x5d, 0x50, 0x1e, 0xb3,
    0x5b, 0x23, 0x38, 0x34, 0x68, 0x46, 0x03, 0x8c, 0xdd, 0x9c, 0x7d, 0xa0, 0xcd, 0x1a, 0x41, 0x1c,
};

static constexpr uint8_t kGf8Log[256] = {
    0x00, 0x00, 0x19, 0x01, 0x32, 0x02, 0x1a, 0xc6, 0x4b, 0xc7, 0x1b, 0x68, 0x33, 0xee, 0xdf, 0x03,
    0x64, 0x04, 0xe0, 0x0e, 0x34, 0x8d, 0x81, 0xef, 0x4c, 0x71, 0x08, 0xc8, 0xf8, 0x69, 0x1c, 0xc1,
    0x7d, 0xc2, 0x1d, 0xb5, 0xf9, 0xb9, 0x27, 0x6a, 0x4d, 0xe4, 0xa6, 0x72, 0x9a, 0xc9, 0x09, 0x78,
    0x65, 0x2f, 0x8a, 0x05, 0x21, 0x0f, 0xe1, 0x24, 0x12, 0xf0, 0x82, 0x45, 0x35, 0x93, 0xda, 0x8e,
    0x96, 0x8f, 0xdb, 0xbd, 0x36, 0xd0, 0xce, 0x94, 0x13, 0x5c, 0xd2, 0xf1, 0x40, 0x46, 0x83, 0x38,
    0x66, 0xdd, 0xfd, 0x30, 0xbf, 0x06, 0x8b, 0x62, 0xb3, 0x25, 0xe2, 0x98, 0x22, 0x88, 0x91, 0x10,
    0x7e, 0x6e, 0x48, 0xc3, 0xa3, 0xb6, 0x1e, 0x42, 0x3a, 0x6b, 0x28, 0x54, 0xfa, 0x85, 0x3d, 0xba,
    0x2b, 0x79, 0x0a, 0x15, 0x9b, 0x9f, 0x5e, 0xca, 0x4e, 0xd4, 0xac, 0xe5, 0xf3, 0x73, 0xa7, 0x57,
    0xaf, 0x58, 0xa8, 0x50, 0xf4, 0xea, 0xd6, 0x74, 0x4f, 0xae, 0xe9, 0xd5, 0xe7, 0xe6, 0xad, 0xe8,
    0x2c, 0xd7, 0x75, 0x7a, 0xeb, 0x16, 0x0b, 0xf5, 0x59, 0xcb, 0x5f, 0xb0, 0x9c, 0xa9, 0x51, 0xa0,
    0x7f, 0x0c, 0xf6, 0x6f, 0x17, 0xc4, 0x49, 0xec, 0xd8, 0x43, 0x1f, 0x2d, 0xa4, 0x76, 0x7b, 0xb7,
    0xcc, 0xbb, 0x3e, 0x5a, 0xfb, 0x60, 0xb1, 0x86, 0x3b, 0x52, 0xa1, 0x6c, 0xaa, 0x55, 0x29, 0x9d,
    0x97, 0xb2, 0x87, 0x90, 0x61, 0xbe, 0xdc, 0xfc, 0xbc, 0x95, 0xcf, 0xcd, 0x37, 0x3f, 0x5b, 0xd1,
    0x53, 0x39, 0x84, 0x3c, 0x41, 0xa2, 0x6d, 0x47, 0x14, 0x2a, 0x9e, 0x5d, 0x56, 0xf2, 0xd3, 0xab,
    0x44, 0x11, 0x92, 0xd9, 0x23, 0x20, 0x2e, 0x89, 0xb4, 0x7c, 0xb8, 0x26, 0x77, 0x99, 0xe3, 0xa5,
    0x67, 0x4a, 0xed, 0xde, 0xc5, 0x31, 0xfe, 0x18, 0x0d, 0x63, 0x8c, 0x80, 0xc0, 0xf7, 0x70, 0x07,
};

static constexpr uint8_t kGf8Exp[512] = {
    0x01, 0x03, 0x05, 0x0f, 0x11, 0x33, 0x55, 0xff, 0x1a, 0x2e, 0x72, 0x96, 0xa1, 0xf8, 0x13, 0x35,
    0x5f, 0xe1, 0x38, 0x48, 0xd8, 0x73, 0x95, 0xa4, 0xf7, 0x02, 0x06, 0x0a, 0x1e, 0x22, 0x66, 0xaa,
    0xe5, 0x34, 0x5c, 0xe4, 0x37, 0x59, 0xeb, 0x26, 0x6a, 0xbe, 0xd9, 0x70, 0x90, 0xab, 0xe6, 0x31,
    0x53, 0xf5, 0x04, 0x0c, 0x14, 0x3c, 0x44, 0xcc, 0x4f, 0xd1, 0x68, 0xb8, 0xd3, 0x6e, 0xb2, 0xcd,
    0x4c, 0xd4, 0x67, 0xa9, 0xe0, 0x3b, 0x4d, 0xd7, 0x62, 0xa6, 0xf1, 0x08, 0x18, 0x28, 0x78, 0x88,
    0x83, 0x9e, 0xb9, 0xd0, 0x6b, 0xbd, 0xdc, 0x7f, 0x81, 0x98, 0xb3, 0xce, 0x49, 0xdb, 0x76, 0x9a,
    0xb5, 0xc4, 0x57, 0xf9, 0x10, 0x30, 0x50, 0xf0, 0x0b, 0x1d, 0x27, 0x69, 0xbb, 0xd6, 0x61, 0xa3,
    0xfe, 0x19, 0x2b, 0x7d, 0x87, 0x92, 0xad, 0xec, 0x2f, 0x71, 0x93, 0xae, 0xe9, 0x20, 0x60, 0xa0,
    0xfb, 0x16, 0x3a, 0x4e, 0xd2, 0x6d, 0xb7, 0xc2, 0x5d, 0xe7, 0x32, 0x56, 0xfa, 0x15, 0x3f, 0x41,
    0xc3, 0x5e, 0xe2, 0x3d, 0x47, 0xc9, 0x40, 0xc0, 0x5b, 0xed, 0x2c, 0x74, 0x9c, 0xbf, 0xda, 0x75,
    0x9f, 0xba, 0xd5, 0x64, 0xac, 0xef, 0x2a, 0x7e, 0x82, 0x9d, 0xbc, 0xdf, 0x7a, 0x8e, 0x89, 0x80,
    0x9b, 0xb6, 0xc1, 0x58, 0xe8, 0x23, 0x65, 0xaf, 0xea, 0x25, 0x6f, 0xb1, 0xc8, 0x43, 0xc5, 0x54,
    0xfc, 0x1f, 0x21, 0x63, 0xa5, 0xf4, 0x07, 0x09, 0x1b, 0x2d, 0x77, 0x99, 0xb0, 0xcb, 0x46, 0xca,
    0x45, 0xcf, 0x4a, 0xde, 0x79, 0x8b, 0x86, 0x91, 0xa8, 0xe3, 0x3e, 0x42, 0xc6, 0x51, 0xf3, 0x0e,
    0x12, 0x36, 0x5a, 0xee, 0x29, 0x7b, 0x8d, 0x8c, 0x8f, 0x8a, 0x85, 0x94, 0xa7, 0xf2, 0x0d, 0x17,
    0x39, 0x4b, 0xdd, 0x7c, 0x84, 0x97, 0xa2, 0xfd, 0x1c, 0x24, 0x6c, 0xb4, 0xc7, 0x52, 0xf6, 0x01,
    0x03, 0x05, 0x0f, 0x11, 0x33, 0x55, 0xff, 0x1a, 0x2e, 0x72, 0x96, 0xa1, 0xf8, 0x13, 0x35, 0x5f,
    0xe1, 0x38, 0x48, 0xd8, 0x73, 0x95, 0xa4, 0xf7, 0x02, 0x06, 0x0a, 0x1e, 0x22, 0x66, 0xaa, 0xe5,
    0x34, 0x5c, 0xe4, 0x37, 0x59, 0xeb, 0x26, 0x6a, 0xbe, 0xd9, 0x70, 0x90, 0xab, 0xe6, 0x31, 0x53,
    0xf5, 0x04, 0x0c, 0x14, 0x3c, 0x44, 0xcc, 0x4f, 0xd1, 0x68, 0xb8, 0xd3, 0x6e, 0xb2, 0xcd, 0x4c,
    0xd4, 0x67, 0xa9, 0xe0, 0x3b, 0x4d, 0xd7, 0x62, 0xa6, 0xf1, 0x08, 0x18, 0x28, 0x78, 0x88, 0x83,
    0x9e, 0xb9, 0xd0, 0x6b, 0xbd, 0xdc, 0x7f, 0x81, 0x98, 0xb3, 0xce, 0x49, 0xdb, 0x76, 0x9a, 0xb5,
    0xc4, 0x57, 0xf9, 0x10, 0x30, 0x50, 0xf0, 0x0b, 0x1d, 0x27, 0x69, 0xbb, 0xd6, 0x61, 0xa3, 0xfe,
    0x19, 0x2b, 0x7d, 0x87, 0x92, 0xad, 0xec, 0x2f, 0x71, 0x93, 0xae, 0xe9, 0x20, 0x60, 0xa0, 0xfb,
    0x16, 0x3a, 0x4e, 0xd2, 0x6d, 0xb7, 0xc2, 0x5d, 0xe7, 0x32, 0x56, 0xfa, 0x15, 0x3f, 0x41, 0xc3,
    0x5e, 0xe2, 0x3d, 0x47, 0xc9, 0x40, 0xc0, 0x5b, 0xed, 0x2c, 0x74, 0x9c, 0xbf, 0xda, 0x75, 0x9f,
    0xba, 0xd5, 0x64, 0xac, 0xef, 0x2a, 0x7e, 0x82, 0x9d, 0xbc, 0xdf, 0x7a, 0x8e, 0x89, 0x80, 0x9b,
    0xb6, 0xc1, 0x58, 0xe8, 0x23, 0x65, 0xaf, 0xea, 0x25, 0x6f, 0xb1, 0xc8, 0x43, 0xc5, 0x54, 0xfc,
    0x1f, 0x21, 0x63, 0xa5, 0xf4, 0x07, 0x09, 0x1b, 0x2d, 0x77, 0x99, 0xb0, 0xcb, 0x46, 0xca, 0x45,
    0xcf, 0x4a, 0xde, 0x79, 0x8b, 0x86, 0x91, 0xa8, 0xe3, 0x3e, 0x42, 0xc6, 0x51, 0xf3, 0x0e, 0x12,
    0x36, 0x5a, 0xee, 0x29, 0x7b, 0x8d, 0x8c, 0x8f, 0x8a, 0x85, 0x94, 0xa7, 0xf2, 0x0d, 0x17, 0x39,
    0x4b, 0xdd, 0x7c, 0x84, 0x97, 0xa2, 0xfd, 0x1c, 0x24, 0x6c, 0xb4, 0xc7, 0x52, 0xf6, 0x00, 0x00,
};

static constexpr uint8_t kGf8Mul20[256] = {
    0x00, 0x20, 0x40, 0x60, 0x80, 0xa0, 0xc0, 0xe0, 0x1b, 0x3b, 0x5b, 0x7b, 0x9b, 0xbb, 0xdb, 0xfb,
    0x36, 0x16, 0x76, 0x56, 0xb6, 0x96, 0xf6, 0xd6, 0x2d, 0x0d, 0x6d, 0x4d, 0xad, 0x8d, 0xed, 0xcd,
    0x6c, 0x4c, 0x2c, 0x0c, 0xec, 0xcc, 0xac, 0x8c, 0x77, 0x57, 0x37, 0x17, 0xf7, 0xd7, 0xb7, 0x97,
    0x5a, 0x7a, 0x1a, 0x3a, 0xda, 0xfa, 0x9a, 0xba, 0x41, 0x61, 0x01, 0x21, 0xc1, 0xe1, 0x81, 0xa1,
    0xd8, 0xf8, 0x98, 0xb8, 0x58, 0x78, 0x18, 0x38, 0xc3, 0xe3, 0x83, 0xa3, 0x43, 0x63, 0x03, 0x23,
    0xee, 0xce, 0xae, 0x8e, 0x6e, 0x4e, 0x2e, 0x0e, 0xf5, 0xd5, 0xb5, 0x95, 0x75, 0x55, 0x35, 0x15,
    0xb4, 0x94, 0xf4, 0xd4, 0x34, 0x14, 0x74, 0x54, 0xaf, 0x8f, 0xef, 0xcf, 0x2f, 0x0f, 0x6f, 0x4f,
    0x82, 0xa2, 0xc2, 0xe2, 0x02, 0x22, 0x42, 0x62, 0x99, 0xb9, 0xd9, 0xf9, 0x19, 0x39, 0x59, 0x79,
    0xab, 0x8b, 0xeb, 0xcb, 0x2b, 0x0b, 0x6b, 0x4b, 0xb0, 0x90, 0xf0, 0xd0, 0x30, 0x10, 0x70, 0x50,
    0x9d, 0xbd, 0xdd, 0xfd, 0x1d, 0x3d, 0x5d, 0x7d, 0x86, 0xa6, 0xc6, 0xe6, 0x06, 0x26, 0x46, 0x66,
    0xc7, 0xe7, 0x87, 0xa7, 0x47, 0x67, 0x07, 0x27, 0xdc, 0xfc, 0x9c, 0xbc, 0x5c, 0x7c, 0x1c, 0x3c,
    0xf1, 0xd1, 0xb1, 0x91, 0x71, 0x51, 0x31, 0x11, 0xea, 0xca, 0xaa, 0x8a, 0x6a, 0x4a, 0x2a, 0x0a,
    0x73, 0x53, 0x33, 0x13, 0xf3, 0xd3, 0xb3, 0x93, 0x68, 0x48, 0x28, 0x08, 0xe8, 0xc8, 0xa8, 0x88,
    0x45, 0x65, 0x05, 0x25, 0xc5, 0xe5, 0x85, 0xa5, 0x5e, 0x7e, 0x1e, 0x3e, 0xde, 0xfe, 0x9e, 0xbe,
    0x1f, 0x3f, 0x5f, 0x7f, 0x9f, 0xbf, 0xdf, 0xff, 0x04, 0x24, 0x44, 0x64, 0x84, 0xa4, 0xc4, 0xe4,
    0x29, 0x09, 0x69, 0x49, 0xa9, 0x89, 0xe9, 0xc9, 0x32, 0x12, 0x72, 0x52, 0xb2, 0x92, 0xf2, 0xd2,
};

static constexpr uint8_t kGf8Mul6C[256] = {
    0x00, 0x6c, 0xd8, 0xb4, 0xab, 0xc7, 0x73, 0x1f, 0x4d, 0x21, 0x95, 0xf9, 0xe6, 0x8a, 0x3e, 0x52,
    0x9a, 0xf6, 0x42, 0x2e, 0x31, 0x5d, 0xe9, 0x85, 0xd7, 0xbb, 0x0f, 0x63, 0x7c, 0x10, 0xa4, 0xc8,
    0x2f, 0x43, 0xf7, 0x9b, 0x84, 0xe8, 0x5c, 0x30, 0x62, 0x0e, 0xba, 0xd6, 0xc9, 0xa5, 0x11, 0x7d,
    0xb5, 0xd9, 0x6d, 0x01, 0x1e, 0x72, 0xc6, 0xaa, 0xf8, 0x94, 0x20, 0x4c, 0x53, 0x3f, 0x8b, 0xe7,
    0x5e, 0x32, 0x86, 0xea, 0xf5, 0x99, 0x2d, 0x41, 0x13, 0x7f, 0xcb, 0xa7, 0xb8, 0xd4, 0x60, 0x0c,
    0xc4, 0xa8, 0x1c, 0x70, 0x6f, 0x03, 0xb7, 0xdb, 0x89, 0xe5, 0x51, 0x3d, 0x22, 0x4e, 0xfa, 0x96,
    0x71, 0x1d, 0xa9, 0xc5, 0xda, 0xb6, 0x02, 0x6e, 0x3c, 0x50, 0xe4, 0x88, 0x97, 0xfb, 0x4f, 0x23,
    0xeb, 0x87, 0x33, 0x5f, 0x40, 0x2c, 0x98, 0xf4, 0xa6, 0xca, 0x7e, 0x12, 0x0d, 0x61, 0xd5, 0xb9,
    0xbc, 0xd0, 0x64, 0x08, 0x17, 0x7b, 0xcf, 0xa3, 0xf1, 0x9d, 0x29, 0x45, 0x5a, 0x36, 0x82, 0xee,
    0x26, 0x4a, 0xfe, 0x92, 0x8d, 0xe1, 0x55, 0x39, 0x6b, 0x07, 0xb3, 0xdf, 0xc0, 0xac, 0x18, 0x74,
    0x93, 0xff, 0x4b, 0x27, 0x38, 0x54, 0xe0, 0x8c, 0xde, 0xb2, 0x06, 0x6a, 0x75, 0x19, 0xad, 0xc1,
    0x09, 0x65, 0xd1, 0xbd, 0xa2, 0xce, 0x7a, 0x16, 0x44, 0x28, 0x9c, 0xf0, 0xef, 0x83, 0x37, 0x5b,
    0xe2, 0x8e, 0x3a, 0x56, 0x49, 0x25, 0x91, 0xfd, 0xaf, 0xc3, 0x77, 0x1b, 0x04, 0x68, 0xdc, 0xb0,
    0x78, 0x14, 0xa0, 0xcc, 0xd3, 0xbf, 0x0b, 0x67, 0x35, 0x59, 0xed, 0x81, 0x9e, 0xf2, 0x46, 0x2a,
    0xcd, 0xa1, 0x15, 0x79, 0x66, 0x0a, 0xbe, 0xd2, 0x80, 0xec, 0x58, 0x34, 0x2b, 0x47, 0xf3, 0x9f,
    0x57, 0x3b, 0x8f, 0xe3, 0xfc, 0x90, 0x24, 0x48, 0x1a, 0x76, 0xc2, 0xae, 0xb1, 0xdd, 0x69, 0x05,
};

inline uint8_t s5_gf8_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kGf8Exp[static_cast<uint32_t>(kGf8Log[a]) + static_cast<uint32_t>(kGf8Log[b])];
}

inline uint16_t s5_gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = s5_gf8_mul(a0, b0);
    const uint8_t p1 = s5_gf8_mul(a1, b1);
    const uint8_t ps = s5_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Mul20[p1]);
    const uint8_t hi = static_cast<uint8_t>(ps ^ p0);
    return static_cast<uint16_t>(lo | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t s5_gf16_inv(uint16_t a) noexcept {
    if (a == 0u) return 0u;
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t norm = static_cast<uint8_t>(
        s5_gf8_mul(a0, static_cast<uint8_t>(a0 ^ a1)) ^
        kGf8Mul20[s5_gf8_mul(a1, a1)]);
    const uint8_t inv_n = kGf8Inv[norm];
    const uint8_t lo = s5_gf8_mul(static_cast<uint8_t>(a0 ^ a1), inv_n);
    const uint8_t hi = s5_gf8_mul(a1, inv_n);
    return static_cast<uint16_t>(lo | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t s5_gf16_mul_2000(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    return static_cast<uint16_t>(kGf8Mul6C[a1] | (static_cast<uint16_t>(kGf8Mul20[static_cast<uint8_t>(a0 ^ a1)]) << 8u));
}

inline uint32_t s5_gf32_mul(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = s5_gf16_mul(a0, b0);
    const uint16_t p1 = s5_gf16_mul(a1, b1);
    const uint16_t ps = s5_gf16_mul(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    const uint16_t lo = static_cast<uint16_t>(p0 ^ s5_gf16_mul_2000(p1));
    const uint16_t hi = static_cast<uint16_t>(ps ^ p0);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

inline uint32_t s5_gf32_inv(uint32_t a) noexcept {
    if (a == 0u) return 0u;
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t norm = static_cast<uint16_t>(
        s5_gf16_mul(a0, static_cast<uint16_t>(a0 ^ a1)) ^
        s5_gf16_mul_2000(s5_gf16_mul(a1, a1)));
    const uint16_t inv_n = s5_gf16_inv(norm);
    const uint16_t lo = s5_gf16_mul(static_cast<uint16_t>(a0 ^ a1), inv_n);
    const uint16_t hi = s5_gf16_mul(a1, inv_n);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

// In-place Montgomery batch inversion (nonzero elements, chunks of <= 64 on stack -> +0 B workspace RAM!)
inline void s5_gf16_batch_inv(uint16_t* vals, size_t n) noexcept {
    uint16_t pref[64];
    for (size_t base = 0u; base < n; base += 64u) {
        const size_t cnt = (n - base < 64u) ? (n - base) : 64u;
        uint16_t acc = 1u;
        for (size_t i = 0u; i < cnt; ++i) {
            pref[i] = acc;
            acc = s5_gf16_mul(acc, vals[base + i]);
        }
        uint16_t inv_acc = s5_gf16_inv(acc);
        for (size_t rev = cnt; rev > 0u; --rev) {
            const size_t i = rev - 1u;
            const uint16_t v = vals[base + i];
            vals[base + i] = s5_gf16_mul(inv_acc, pref[i]);
            inv_acc = s5_gf16_mul(inv_acc, v);
        }
    }
}

inline void s5_gf32_batch_inv(uint32_t* vals, size_t n) noexcept {
    uint32_t pref[64];
    for (size_t base = 0u; base < n; base += 64u) {
        const size_t cnt = (n - base < 64u) ? (n - base) : 64u;
        uint32_t acc = 1u;
        for (size_t i = 0u; i < cnt; ++i) {
            pref[i] = acc;
            acc = s5_gf32_mul(acc, vals[base + i]);
        }
        uint32_t inv_acc = s5_gf32_inv(acc);
        for (size_t rev = cnt; rev > 0u; --rev) {
            const size_t i = rev - 1u;
            const uint32_t v = vals[base + i];
            vals[base + i] = s5_gf32_mul(inv_acc, pref[i]);
            inv_acc = s5_gf32_mul(inv_acc, v);
        }
    }
}

// ============================================================================
// Compact In-Place Index Heapsort (Zero Heap, Only 2 B per Element!)
// ============================================================================

template <typename PtrType>
void heapsort_ptr_indices(uint16_t* idx, size_t n, PtrType const* ptrs) noexcept {
    auto sift_down = [&](size_t start, size_t end) noexcept {
        size_t root = start;
        for (;;) {
            size_t child = root * 2u + 1u;
            if (child >= end) break;
            size_t sw = root;
            if (reinterpret_cast<uintptr_t>(ptrs[idx[sw]]) <
                reinterpret_cast<uintptr_t>(ptrs[idx[child]])) {
                sw = child;
            }
            if (child + 1u < end &&
                reinterpret_cast<uintptr_t>(ptrs[idx[sw]]) <
                reinterpret_cast<uintptr_t>(ptrs[idx[child + 1u]])) {
                sw = child + 1u;
            }
            if (sw == root) break;
            const uint16_t tmp = idx[root]; idx[root] = idx[sw]; idx[sw] = tmp;
            root = sw;
        }
    };
    if (n < 2u) return;
    for (size_t i = n / 2u; i > 0u; --i) sift_down(i - 1u, n);
    for (size_t end = n - 1u; end > 0u; --end) {
        const uint16_t tmp = idx[0]; idx[0] = idx[end]; idx[end] = tmp;
        sift_down(0u, end);
    }
}

void heapsort_u32_indices(uint16_t* idx, size_t n, const uint32_t* vals) noexcept {
    auto sift_down = [&](size_t start, size_t end) noexcept {
        size_t root = start;
        for (;;) {
            size_t child = root * 2u + 1u;
            if (child >= end) break;
            size_t sw = root;
            if (vals[idx[sw]] < vals[idx[child]]) sw = child;
            if (child + 1u < end && vals[idx[sw]] < vals[idx[child + 1u]]) sw = child + 1u;
            if (sw == root) break;
            const uint16_t tmp = idx[root]; idx[root] = idx[sw]; idx[sw] = tmp;
            root = sw;
        }
    };
    if (n < 2u) return;
    for (size_t i = n / 2u; i > 0u; --i) sift_down(i - 1u, n);
    for (size_t end = n - 1u; end > 0u; --end) {
        const uint16_t tmp = idx[0]; idx[0] = idx[end]; idx[end] = tmp;
        sift_down(0u, end);
    }
}

// ============================================================================
// Common Validation & Compact Preflight for Cauchy Profiles (101 & 103)
// ============================================================================

int32_t validate_cauchy_options(const Options& opts,
                                uint32_t expected_role,
                                bool is_gf32,
                                size_t* out_row_bytes,
                                const V2FountainKernelTable** out_kt) noexcept {
    if (opts.struct_size != kV2OptionsSize) return kStatusInvalidArgument;
    if (opts.abi_version != 1u) return kStatusInvalidArgument;
    if (opts.profile != (is_gf32 ? kProfileBlockCauchy32 : kProfileBlockCauchySmall)) {
        return kStatusInvalidArgument;
    }
    const uint32_t allowed_flags = kFlagBorrowSource | kFlagBorrowRepair;
    if ((opts.flags & ~allowed_flags) != 0u) return kStatusInvalidArgument;
    if (opts.attempt > 15u) return kStatusInvalidArgument;
    if (opts.role > kRoleDecoder) return kStatusInvalidArgument;
    if (expected_role == kRoleEncoder && opts.role == kRoleDecoder) return kStatusInvalidArgument;
    if (expected_role == kRoleDecoder && opts.role == kRoleEncoder) return kStatusInvalidArgument;
    if (opts.coding_law != kLawDefault) return kStatusInvalidArgument;
    if (opts.u_cap != 0u || opts.w != 0u || opts.v_max != 0u ||
        opts.reorder_capacity != 0u || opts.pending_capacity != 0u) {
        return kStatusInvalidArgument;
    }
    for (size_t i = 0u; i < 32u; ++i) {
        if (opts.reserved[i] != 0u) return kStatusInvalidArgument;
    }
    const uint32_t k_max = is_gf32 ? 4096u : 256u;
    if (opts.k < 64u || opts.k > k_max) return kStatusInvalidArgument;
    const uint32_t pkt_align = is_gf32 ? 4u : 2u;
    if (opts.packet_bytes < pkt_align || (opts.packet_bytes & (pkt_align - 1u)) != 0u) {
        return kStatusInvalidSize;
    }
    if (opts.stripe_group_count < 1u || opts.stripe_group_count > 32u) {
        return kStatusInvalidArgument;
    }
    size_t rb = 0u;
    if (!checked_mul_sz(opts.packet_bytes, opts.stripe_group_count, &rb) || rb == 0u) {
        return kStatusInvalidSize;
    }
    if (opts.isa != kV2IsaAuto && opts.isa > 7u) return kStatusInvalidArgument;
    const V2FountainKernelTable* kt = select_v2_fountain_kernels(opts.isa);
    if (kt == nullptr) return kStatusUnsupported;

    *out_row_bytes = rb;
    *out_kt = kt;
    return kStatusOk;
}

bool compute_cauchy_ws_bytes(uint32_t k,
                             bool is_gf32,
                             size_t row_bytes,
                             bool need_staging,
                             size_t* out_aux,
                             size_t* out_staging,
                             size_t* out_total) noexcept {
    // Exact RAM budgets:
    //   101 (GF16): aux = align_up_64(6*K + 384) <= 6*K + 512 B (total <= 70*K + 512 B @ S=64 B!)
    //   103 (GF32): aux = align_up_64(8*K + 1024) == 33,792 B @ K=4096 (total == 295,936 B == 1.12890625x!)
    const size_t aux = is_gf32
        ? align_up_64(size_t{8u} * k + 1024u)
        : align_up_64(size_t{6u} * k + 384u);
    size_t staging = 0u;
    if (need_staging) {
        if (!checked_mul_sz(static_cast<size_t>(k), row_bytes, &staging)) return false;
    }
    size_t total = 0u;
    if (!checked_add_sz(aux, staging, &total)) return false;
    if (total > SIZE_MAX - 63u) return false;
    *out_aux = aux;
    *out_staging = staging;
    *out_total = align_up_64(total);
    return true;
}

int32_t cauchy_encode_impl(const Options& opts,
                           bool is_gf32,
                           const uint8_t* const* src_ptrs,
                           const uint32_t* repair_ids,
                           uint8_t* const* out_repairs,
                           size_t repair_count,
                           void* workspace,
                           size_t workspace_bytes,
                           const void* caller_opts) noexcept {
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_cauchy_options(opts, kRoleEncoder, is_gf32, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    if (workspace == nullptr) return kStatusInvalidArgument;
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    if (!span_valid(workspace, workspace_bytes)) return kStatusInvalidArgument;
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(workspace, workspace_bytes, caller_opts, kV2OptionsSize)) {
            return kStatusInvalidArgument;
        }
    }

    size_t aux_b = 0u, stg_b = 0u, req_ws = 0u;
    if (!compute_cauchy_ws_bytes(opts.k, is_gf32, row_bytes, false, &aux_b, &stg_b, &req_ws)) {
        return kStatusInvalidSize;
    }
    if (workspace_bytes < req_ws) return kStatusWorkspaceTooSmall;

    const uint32_t k = opts.k;
    if (src_ptrs == nullptr) return kStatusInvalidArgument;
    if (repair_count > 0u && (repair_ids == nullptr || out_repairs == nullptr)) {
        return kStatusInvalidArgument;
    }

    const size_t src_tbl_bytes = static_cast<size_t>(k) * sizeof(const uint8_t*);
    if (!span_valid(src_ptrs, src_tbl_bytes) ||
        ranges_overlap(workspace, workspace_bytes, src_ptrs, src_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    size_t rid_bytes = 0u, out_tbl_bytes = 0u;
    if (repair_count > 0u) {
        if (!checked_mul_sz(repair_count, sizeof(uint32_t), &rid_bytes) ||
            !checked_mul_sz(repair_count, sizeof(uint8_t*), &out_tbl_bytes)) {
            return kStatusInvalidSize;
        }
        if (!span_valid(repair_ids, rid_bytes) || !span_valid(out_repairs, out_tbl_bytes) ||
            ranges_overlap(workspace, workspace_bytes, repair_ids, rid_bytes) ||
            ranges_overlap(workspace, workspace_bytes, out_repairs, out_tbl_bytes)) {
            return kStatusInvalidArgument;
        }
    }

    for (uint32_t i = 0u; i < k; ++i) {
        if (src_ptrs[i] == nullptr || !span_valid(src_ptrs[i], row_bytes) ||
            ranges_overlap(workspace, workspace_bytes, src_ptrs[i], row_bytes)) {
            return kStatusInvalidArgument;
        }
    }
    for (size_t r = 0u; r < repair_count; ++r) {
        if (repair_ids[r] < k) return kStatusInvalidArgument;
        if (!is_gf32 && repair_ids[r] >= 65536u) return kStatusInvalidArgument;
        if (out_repairs[r] == nullptr || !span_valid(out_repairs[r], row_bytes) ||
            ranges_overlap(workspace, workspace_bytes, out_repairs[r], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (ranges_overlap(out_repairs[r], row_bytes, src_ptrs, src_tbl_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, repair_ids, rid_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, out_repairs, out_tbl_bytes) ||
            (caller_opts != nullptr &&
             ranges_overlap(out_repairs[r], row_bytes, caller_opts, kV2OptionsSize))) {
            return kStatusInvalidArgument;
        }
    }
    if (repair_count == 0u) return kStatusOk;

    // Pairwise overlap preflight (O(N log N) if indices fit in workspace, else O(N^2))
    {
        const size_t need_idx = (static_cast<size_t>(k) + repair_count) * sizeof(uint16_t);
        if (repair_count <= 65535u && need_idx <= workspace_bytes) {
            uint16_t* s_idx = start_array<uint16_t>(workspace, static_cast<size_t>(k) + repair_count);
            uint16_t* o_idx = s_idx + k;
            for (uint32_t i = 0u; i < k; ++i) s_idx[i] = static_cast<uint16_t>(i);
            for (size_t r = 0u; r < repair_count; ++r) o_idx[r] = static_cast<uint16_t>(r);
            heapsort_ptr_indices(s_idx, k, src_ptrs);
            heapsort_ptr_indices(o_idx, repair_count, out_repairs);
            for (size_t r = 1u; r < repair_count; ++r) {
                if (reinterpret_cast<uintptr_t>(out_repairs[o_idx[r]]) <
                    reinterpret_cast<uintptr_t>(out_repairs[o_idx[r - 1u]]) + row_bytes) {
                    return kStatusInvalidArgument;
                }
            }
            size_t si = 0u, oi = 0u;
            while (si < k && oi < repair_count) {
                const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src_ptrs[s_idx[si]]);
                const uintptr_t o_lo = reinterpret_cast<uintptr_t>(out_repairs[o_idx[oi]]);
                if (s_lo + row_bytes <= o_lo) ++si;
                else if (o_lo + row_bytes <= s_lo) ++oi;
                else return kStatusInvalidArgument;
            }
        } else {
            for (size_t r = 0u; r < repair_count; ++r) {
                for (size_t q = r + 1u; q < repair_count; ++q) {
                    if (ranges_overlap(out_repairs[r], row_bytes, out_repairs[q], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
                for (uint32_t i = 0u; i < k; ++i) {
                    if (ranges_overlap(out_repairs[r], row_bytes, src_ptrs[i], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
            }
        }
    }

    // Cache-tiled BLAS-3 Cauchy encoding with Montgomery batch inversion (+0 B workspace RAM!):
    // R(y) = sum_{i=0}^{k-1} src[i] / (y ^ i)
    if (!is_gf32) {
        uint16_t coef_tile[16u * 64u];
        for (size_t r0 = 0u; r0 < repair_count; r0 += 16u) {
            const size_t br = (repair_count - r0 < 16u) ? (repair_count - r0) : 16u;
            for (uint32_t s0 = 0u; s0 < k; s0 += 64u) {
                const uint32_t bs = (k - s0 < 64u) ? (k - s0) : 64u;
                for (size_t dr = 0u; dr < br; ++dr) {
                    const uint16_t y = static_cast<uint16_t>(repair_ids[r0 + dr]);
                    uint16_t* row_c = coef_tile + dr * bs;
                    for (uint32_t sr = 0u; sr < bs; ++sr) {
                        row_c[sr] = static_cast<uint16_t>(y ^ static_cast<uint16_t>(s0 + sr));
                    }
                }
                s5_gf16_batch_inv(coef_tile, br * bs);
                kt->gf16_cauchy_accum(out_repairs + r0, br, src_ptrs + s0, bs,
                                      coef_tile, bs, 0u, row_bytes, s0 == 0u);
            }
        }
    } else {
        uint32_t coef_tile[16u * 64u];
        for (size_t r0 = 0u; r0 < repair_count; r0 += 16u) {
            const size_t br = (repair_count - r0 < 16u) ? (repair_count - r0) : 16u;
            for (uint32_t s0 = 0u; s0 < k; s0 += 64u) {
                const uint32_t bs = (k - s0 < 64u) ? (k - s0) : 64u;
                for (size_t dr = 0u; dr < br; ++dr) {
                    const uint32_t y = repair_ids[r0 + dr];
                    uint32_t* row_c = coef_tile + dr * bs;
                    for (uint32_t sr = 0u; sr < bs; ++sr) {
                        row_c[sr] = y ^ (s0 + sr);
                    }
                }
                s5_gf32_batch_inv(coef_tile, br * bs);
                kt->gf32_cauchy_accum(out_repairs + r0, br, src_ptrs + s0, bs,
                                      coef_tile, bs, 0u, row_bytes, s0 == 0u);
            }
        }
    }
    return kStatusOk;
}

// ============================================================================
// In-Place O(e^2) 1-Array Cauchy-Schur LU Decoder (GF16 = 101, GF32 = 103)
// Exact telescoping identity:
//   Pass 1 (Forward L^{-1} + row-scale by 1/r_p):
//     Uses scale_buf[0..e-1] as row_s[0..e-1]. Scales slot[p] *= inv(r_p) BEFORE
//     eliminating i > p so r_p cancels completely from Pass 2!
//   Pass 2 (Back-substitution U^{-1} rolling col_s backward in-place):
//     Reuses the EXACT SAME scale_buf[0..e-1] as col_s[0..e-1]!
//     Zero row_piv, zero diag_inv, zero O(e^2) storage -> 33,280 B <= 33,792 B @ K=4096!
// ============================================================================

int32_t cauchy_decode_impl(const Options& opts,
                           bool is_gf32,
                           const uint32_t* pkt_ids,
                           uint8_t* const* pkt_slots,
                           size_t pkt_count,
                           uint8_t* const* out_sources,
                           void* workspace,
                           size_t workspace_bytes,
                           const void* caller_opts) noexcept {
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_cauchy_options(opts, kRoleDecoder, is_gf32, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    const bool borrow = is_borrowing_mode(opts);
    const uint32_t k = opts.k;
    const size_t k_plus_2 = static_cast<size_t>(k) + 2u;

    if (workspace == nullptr) return kStatusInvalidArgument;
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    if (!span_valid(workspace, workspace_bytes)) return kStatusInvalidArgument;
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(workspace, workspace_bytes, caller_opts, kV2OptionsSize)) {
            return kStatusInvalidArgument;
        }
    }

    size_t aux_b = 0u, stg_b = 0u, req_ws = 0u;
    if (!compute_cauchy_ws_bytes(k, is_gf32, row_bytes, !borrow, &aux_b, &stg_b, &req_ws)) {
        return kStatusInvalidSize;
    }
    if (workspace_bytes < req_ws) return kStatusWorkspaceTooSmall;

    if (pkt_count < k) return kStatusNeedMorePackets;
    if (pkt_count > k_plus_2) return kStatusInvalidArgument;
    if (pkt_ids == nullptr || pkt_slots == nullptr || out_sources == nullptr) {
        return kStatusInvalidArgument;
    }

    const size_t num_slots = pkt_count;
    const size_t pid_bytes = pkt_count * sizeof(uint32_t);
    const size_t pslot_tbl_bytes = num_slots * sizeof(uint8_t*);
    const size_t osrc_tbl_bytes = static_cast<size_t>(k) * sizeof(uint8_t*);
    if (!span_valid(pkt_ids, pid_bytes) || !span_valid(pkt_slots, pslot_tbl_bytes) ||
        !span_valid(out_sources, osrc_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    if (ranges_overlap(workspace, workspace_bytes, pkt_ids, pid_bytes) ||
        ranges_overlap(workspace, workspace_bytes, pkt_slots, pslot_tbl_bytes) ||
        ranges_overlap(workspace, workspace_bytes, out_sources, osrc_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    if (caller_opts != nullptr) {
        if (ranges_overlap(caller_opts, kV2OptionsSize, pkt_ids, pid_bytes) ||
            ranges_overlap(caller_opts, kV2OptionsSize, pkt_slots, pslot_tbl_bytes) ||
            ranges_overlap(caller_opts, kV2OptionsSize, out_sources, osrc_tbl_bytes)) {
            return kStatusInvalidArgument;
        }
    }
    for (size_t m = 0u; m < num_slots; ++m) {
        if (!is_gf32 && pkt_ids[m] >= 65536u) return kStatusInvalidArgument;
        if (pkt_slots[m] == nullptr || !span_valid(pkt_slots[m], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow && !is_aligned_64(pkt_slots[m])) {
            return kStatusBadAlignment;
        }
        if (ranges_overlap(workspace, workspace_bytes, pkt_slots[m], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow) {
            if (ranges_overlap(pkt_slots[m], row_bytes, pkt_ids, pid_bytes) ||
                ranges_overlap(pkt_slots[m], row_bytes, pkt_slots, pslot_tbl_bytes) ||
                ranges_overlap(pkt_slots[m], row_bytes, out_sources, osrc_tbl_bytes) ||
                (caller_opts != nullptr &&
                 ranges_overlap(pkt_slots[m], row_bytes, caller_opts, kV2OptionsSize))) {
                return kStatusInvalidArgument;
            }
        }
    }
    for (size_t i = 0u; i < k; ++i) {
        if (out_sources[i] == nullptr || !span_valid(out_sources[i], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow && !is_aligned_64(out_sources[i])) {
            return kStatusBadAlignment;
        }
        if (ranges_overlap(workspace, workspace_bytes, out_sources[i], row_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, pkt_ids, pid_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, pkt_slots, pslot_tbl_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, out_sources, osrc_tbl_bytes) ||
            (caller_opts != nullptr &&
             ranges_overlap(out_sources[i], row_bytes, caller_opts, kV2OptionsSize))) {
            return kStatusInvalidArgument;
        }
    }

    // Build surviving-systematic presence bitmap on stack (<= 512 B for K <= 4096)
    // BEFORE pointer overlap check so surviving out_sources[i] aliasing a repair slot is rejected!
    const size_t pres_bytes = (static_cast<size_t>(k) + 7u) / 8u;
    uint8_t sys_pres[512];
    std::memset(sys_pres, 0, pres_bytes);
    for (size_t m = 0u; m < pkt_count; ++m) {
        const uint32_t pid = pkt_ids[m];
        if (pid < k) {
            if (((sys_pres[pid >> 3u] >> (pid & 7u)) & 1u) != 0u) {
                return kStatusDuplicatePacket;
            }
            sys_pres[pid >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (pid & 7u));
        }
    }

    uint8_t* ws_base = static_cast<uint8_t*>(workspace);
    uint8_t* staging_base = ws_base + (workspace_bytes - stg_b);

    // 1. Pointer-overlap & aliasing preflight (O(K log K) using workspace[0 .. 4K+4] before data!)
    {
        const size_t need_idx_b = (num_slots + k) * sizeof(uint16_t);
        if (need_idx_b <= aux_b) {
            uint16_t* s_idx = start_array<uint16_t>(ws_base, num_slots + k);
            uint16_t* o_idx = s_idx + num_slots;
            bool s_sorted = true;
            for (size_t m = 0u; m < num_slots; ++m) {
                s_idx[m] = static_cast<uint16_t>(m);
                if (m > 0u) {
                    const uintptr_t cur_lo = reinterpret_cast<uintptr_t>(pkt_slots[m]);
                    const uintptr_t prev_lo = reinterpret_cast<uintptr_t>(pkt_slots[m - 1u]);
                    if (borrow ? (cur_lo < prev_lo + row_bytes) : (cur_lo < prev_lo)) s_sorted = false;
                }
            }
            if (!s_sorted) {
                heapsort_ptr_indices(s_idx, num_slots, pkt_slots);
                if (borrow) {
                    for (size_t m = 1u; m < num_slots; ++m) {
                        if (reinterpret_cast<uintptr_t>(pkt_slots[s_idx[m]]) <
                            reinterpret_cast<uintptr_t>(pkt_slots[s_idx[m - 1u]]) + row_bytes) {
                            return kStatusInvalidArgument;
                        }
                    }
                }
            }
            bool o_sorted = true;
            for (size_t i = 0u; i < k; ++i) {
                o_idx[i] = static_cast<uint16_t>(i);
                if (i > 0u && reinterpret_cast<uintptr_t>(out_sources[i]) <
                              reinterpret_cast<uintptr_t>(out_sources[i - 1u]) + row_bytes) {
                    o_sorted = false;
                }
            }
            if (!o_sorted) {
                heapsort_ptr_indices(o_idx, k, out_sources);
                for (size_t i = 1u; i < k; ++i) {
                    if (reinterpret_cast<uintptr_t>(out_sources[o_idx[i]]) <
                        reinterpret_cast<uintptr_t>(out_sources[o_idx[i - 1u]]) + row_bytes) {
                        return kStatusInvalidArgument;
                    }
                }
            }
            size_t si = 0u, oi = 0u;
            while (si < num_slots && oi < k) {
                const uintptr_t s_lo = reinterpret_cast<uintptr_t>(pkt_slots[s_idx[si]]);
                const uintptr_t o_lo = reinterpret_cast<uintptr_t>(out_sources[o_idx[oi]]);
                if (s_lo + row_bytes <= o_lo) ++si;
                else if (o_lo + row_bytes <= s_lo) ++oi;
                else {
                    if (!borrow || s_lo != o_lo) return kStatusInvalidArgument;
                    const uint32_t slot_m = s_idx[si];
                    const uint32_t out_i = o_idx[oi];
                    const bool slot_is_surv_sys = (pkt_ids[slot_m] < k);
                    const bool out_is_surv_sys = ((sys_pres[out_i >> 3u] >> (out_i & 7u)) & 1u) != 0u;
                    if (slot_is_surv_sys) {
                        if (pkt_ids[slot_m] != out_i) return kStatusInvalidArgument;
                    } else {
                        if (out_is_surv_sys) return kStatusInvalidArgument;
                    }
                    ++si;
                    ++oi;
                }
            }
        } else {
            // Exact O(K^2) fallback for small K (e.g. K <= 256)
            for (size_t i = 0u; i < k; ++i) {
                for (size_t j = i + 1u; j < k; ++j) {
                    if (ranges_overlap(out_sources[i], row_bytes, out_sources[j], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
                const bool out_is_surv_sys = ((sys_pres[i >> 3u] >> (i & 7u)) & 1u) != 0u;
                for (size_t m = 0u; m < num_slots; ++m) {
                    if (ranges_overlap(out_sources[i], row_bytes, pkt_slots[m], row_bytes)) {
                        if (!borrow || out_sources[i] != pkt_slots[m]) return kStatusInvalidArgument;
                        if (pkt_ids[m] < k) {
                            if (pkt_ids[m] != i) return kStatusInvalidArgument;
                        } else {
                            if (out_is_surv_sys) return kStatusInvalidArgument;
                        }
                    }
                }
            }
            if (borrow) {
                for (size_t a = 0u; a < num_slots; ++a) {
                    for (size_t b = a + 1u; b < num_slots; ++b) {
                        if (ranges_overlap(pkt_slots[a], row_bytes, pkt_slots[b], row_bytes)) {
                            return kStatusInvalidArgument;
                        }
                    }
                }
            }
        }
    }

    // 2. Tight aux layout (ZERO wasted 64-byte gaps, ZERO uintptr_t round-trip casts!):
    //   present_bits[(k+7)/8] + holes[k] (u16) + rep_slot[k+2] (u16) + scale_buf[k] (u16 or u32)
    //   GF16 K=256: 32 + 512 + 516 + 512 = 1,572 B <= 1,920 B (aux_b)
    //   GF32 K=4096: 512 + 8,192 + 8,196 + 16,384 = 33,284 B <= 33,792 B (aux_b)
    const size_t holes_off = (pres_bytes + 3u) & ~size_t{3u};
    const size_t rep_off   = holes_off + static_cast<size_t>(k) * sizeof(uint16_t);
    const size_t scale_off = (rep_off + k_plus_2 * sizeof(uint16_t) + 3u) & ~size_t{3u};
    uint8_t*  present_bits = start_array<uint8_t>(ws_base, pres_bytes);
    uint16_t* holes        = start_array<uint16_t>(ws_base + holes_off, k);
    uint16_t* rep_slot     = start_array<uint16_t>(ws_base + rep_off, k_plus_2);
    uint8_t*  scale_raw    = ws_base + scale_off;

    std::memcpy(present_bits, sys_pres, pres_bytes);
    uint32_t num_rep = 0u;
    bool rep_strict_inc = true;
    for (size_t m = 0u; m < pkt_count; ++m) {
        const uint32_t pid = pkt_ids[m];
        if (pid >= k) {
            if (num_rep > 0u && pid <= pkt_ids[rep_slot[num_rep - 1u]]) rep_strict_inc = false;
            rep_slot[num_rep++] = static_cast<uint16_t>(m);
        }
    }
    if (!rep_strict_inc && num_rep > 1u) {
        heapsort_u32_indices(rep_slot, num_rep, pkt_ids);
        for (uint32_t j = 1u; j < num_rep; ++j) {
            if (pkt_ids[rep_slot[j]] == pkt_ids[rep_slot[j - 1u]]) {
                return kStatusDuplicatePacket;
            }
        }
    }

    uint32_t e = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        if (((present_bits[i >> 3u] >> (i & 7u)) & 1u) == 0u) {
            holes[e++] = static_cast<uint16_t>(i);
        }
    }
    if (num_rep < e) return kStatusNeedMorePackets;
    const uint32_t num_extra = num_rep - e;

    // Pair any aliased out_sources[holes[j]] with its matching repair slot in rep_slot[0..e-1]
    // so in-place borrowing mode finishes directly in out_sources with ZERO cycle swaps!
    if (borrow && e > 0u) {
        for (uint32_t j = 0u; j < e; ++j) {
            const uint8_t* o_ptr = out_sources[holes[j]];
            for (uint32_t r = j; r < num_rep; ++r) {
                if (pkt_slots[rep_slot[r]] == o_ptr) {
                    const uint16_t t = rep_slot[j];
                    rep_slot[j] = rep_slot[r];
                    rep_slot[r] = t;
                    break;
                }
            }
        }
    }

    // Helper for writable work buffer of repair j in [0..e-1]
    auto work_rep_ptr = [&](uint32_t j) noexcept -> uint8_t* {
        return borrow ? pkt_slots[rep_slot[j]] : (staging_base + static_cast<size_t>(j) * row_bytes);
    };

    if (!borrow && e > 0u) {
        for (uint32_t j = 0u; j < e; ++j) {
            std::memcpy(work_rep_ptr(j), pkt_slots[rep_slot[j]], row_bytes);
        }
    }

    // Step 1 & Step 2: Cache-tiled BLAS-3 Residual Subtraction + Blocked B=16 Cauchy-Schur LU!
    if (e > 0u) {
        if (!is_gf32) {
            uint16_t coef_tile[16u * 64u];
            uint8_t* dst_ptrs[16];
            const uint8_t* src_chunk[64];
            uint16_t src_sids[64];
            uint16_t dst_ys[16];

            // Step 1: Subtract surviving systematic contributions in 16 x 64 tiles
            size_t m_cur = 0u;
            while (m_cur < pkt_count) {
                uint32_t bs = 0u;
                while (m_cur < pkt_count && bs < 64u) {
                    if (pkt_ids[m_cur] < k) {
                        src_sids[bs] = static_cast<uint16_t>(pkt_ids[m_cur]);
                        src_chunk[bs] = pkt_slots[m_cur];
                        ++bs;
                    }
                    ++m_cur;
                }
                if (bs == 0u) break;
                for (uint32_t j0 = 0u; j0 < e; j0 += 16u) {
                    const uint32_t bj = (e - j0 < 16u) ? (e - j0) : 16u;
                    for (uint32_t dj = 0u; dj < bj; ++dj) {
                        dst_ptrs[dj] = work_rep_ptr(j0 + dj);
                        const uint16_t yj = static_cast<uint16_t>(pkt_ids[rep_slot[j0 + dj]]);
                        uint16_t* row_c = coef_tile + dj * bs;
                        for (uint32_t sr = 0u; sr < bs; ++sr) {
                            row_c[sr] = static_cast<uint16_t>(yj ^ src_sids[sr]);
                        }
                    }
                    s5_gf16_batch_inv(coef_tile, static_cast<size_t>(bj) * bs);
                    kt->gf16_cauchy_accum(dst_ptrs, bj, src_chunk, bs, coef_tile, bs, 0u, row_bytes, false);
                }
            }

            // Step 2: Blocked B=16 1-array O(e^2) Cauchy-Schur LU over GF(2^16)
            uint16_t* sc = start_array<uint16_t>(scale_raw, e);
            for (uint32_t j = 0u; j < e; ++j) sc[j] = 1u;
            uint16_t inv_tmp[64];

            // Pass 1 (Forward L^{-1}): blocked by B=16 pivots
            for (uint32_t p0 = 0u; p0 < e; p0 += 16u) {
                const uint32_t p1 = (e - p0 < 16u) ? e : (p0 + 16u);
                const uint32_t bp = p1 - p0;
                // Diagonal bp x bp block
                for (uint32_t p = p0; p < p1; ++p) {
                    const uint16_t xp = holes[p];
                    const uint16_t yp = static_cast<uint16_t>(pkt_ids[rep_slot[p]]);
                    const uint16_t inv_rp = s5_gf16_inv(sc[p]);
                    const uint16_t yp_xp = static_cast<uint16_t>(yp ^ xp);
                    uint8_t* piv_buf = work_rep_ptr(p);
                    kt->gf16_scale(piv_buf, row_bytes, inv_rp);
                    const uint32_t rem_diag = p1 - (p + 1u);
                    if (rem_diag > 0u) {
                        for (uint32_t d = 0u; d < rem_diag; ++d) {
                            const uint16_t yi = static_cast<uint16_t>(pkt_ids[rep_slot[p + 1u + d]]);
                            inv_tmp[d] = static_cast<uint16_t>(yi ^ xp);
                            dst_ptrs[d] = work_rep_ptr(p + 1u + d);
                            dst_ys[d] = yi;
                        }
                        s5_gf16_batch_inv(inv_tmp, rem_diag);
                        for (uint32_t d = 0u; d < rem_diag; ++d) {
                            const uint32_t i = p + 1u + d;
                            const uint16_t mult = s5_gf16_mul(sc[i], s5_gf16_mul(yp_xp, inv_tmp[d]));
                            coef_tile[d] = mult;
                            sc[i] = s5_gf16_mul(sc[i], s5_gf16_mul(static_cast<uint16_t>(dst_ys[d] ^ yp), inv_tmp[d]));
                        }
                        const uint8_t* psrc = piv_buf;
                        kt->gf16_cauchy_accum(dst_ptrs, rem_diag, &psrc, 1u, coef_tile, 1u, 0u, row_bytes, false);
                    }
                }
                // Trailing rows i = p1..e-1 updated by all bp pivots in 16-row BLAS-3 tiles
                if (p1 < e) {
                    for (uint32_t sp = 0u; sp < bp; ++sp) src_chunk[sp] = work_rep_ptr(p0 + sp);
                    for (uint32_t i0 = p1; i0 < e; i0 += 16u) {
                        const uint32_t bi = (e - i0 < 16u) ? (e - i0) : 16u;
                        for (uint32_t dr = 0u; dr < bi; ++dr) {
                            dst_ptrs[dr] = work_rep_ptr(i0 + dr);
                            dst_ys[dr] = static_cast<uint16_t>(pkt_ids[rep_slot[i0 + dr]]);
                        }
                        for (uint32_t sp = 0u; sp < bp; ++sp) {
                            const uint16_t xp = holes[p0 + sp];
                            const uint16_t yp = static_cast<uint16_t>(pkt_ids[rep_slot[p0 + sp]]);
                            const uint16_t yp_xp = static_cast<uint16_t>(yp ^ xp);
                            for (uint32_t dr = 0u; dr < bi; ++dr) {
                                inv_tmp[dr] = static_cast<uint16_t>(dst_ys[dr] ^ xp);
                            }
                            s5_gf16_batch_inv(inv_tmp, bi);
                            for (uint32_t dr = 0u; dr < bi; ++dr) {
                                const uint32_t i = i0 + dr;
                                coef_tile[dr * bp + sp] = s5_gf16_mul(sc[i], s5_gf16_mul(yp_xp, inv_tmp[dr]));
                                sc[i] = s5_gf16_mul(sc[i], s5_gf16_mul(static_cast<uint16_t>(dst_ys[dr] ^ yp), inv_tmp[dr]));
                            }
                        }
                        kt->gf16_cauchy_accum(dst_ptrs, bi, src_chunk, bp, coef_tile, bp, 0u, row_bytes, false);
                    }
                }
            }

            // Reuse sc[0..e-1] as col_s[0..e-1] via Montgomery batch inversion
            for (uint32_t j = 0u; j < e; ++j) {
                const uint16_t xj = holes[j];
                uint16_t acc = 1u;
                for (uint32_t a0 = 0u; a0 < j; a0 += 64u) {
                    const uint32_t ba = (j - a0 < 64u) ? (j - a0) : 64u;
                    for (uint32_t da = 0u; da < ba; ++da) {
                        const uint16_t ya = static_cast<uint16_t>(pkt_ids[rep_slot[a0 + da]]);
                        inv_tmp[da] = static_cast<uint16_t>(xj ^ ya);
                    }
                    s5_gf16_batch_inv(inv_tmp, ba);
                    for (uint32_t da = 0u; da < ba; ++da) {
                        const uint16_t xa = holes[a0 + da];
                        acc = s5_gf16_mul(acc, s5_gf16_mul(static_cast<uint16_t>(xj ^ xa), inv_tmp[da]));
                    }
                }
                sc[j] = acc;
            }

            // Pass 2 (Back-substitution U^{-1}): blocked by B=16 pivots with cancelled (xj^yp) identity!
            for (uint32_t p_hi = e; p_hi > 0u; ) {
                const uint32_t p_lo = (p_hi > 16u) ? (p_hi - 16u) : 0u;
                const uint32_t bp = p_hi - p_lo;
                for (uint32_t dp = 0u; dp < bp; ++dp) dst_ptrs[dp] = work_rep_ptr(p_lo + dp);
                // Trailing solved columns j = p_hi..e-1 -> rows p_lo..p_hi-1 in 64-col BLAS-3 chunks
                for (uint32_t j0 = p_hi; j0 < e; j0 += 64u) {
                    const uint32_t bj = (e - j0 < 64u) ? (e - j0) : 64u;
                    for (uint32_t sj = 0u; sj < bj; ++sj) src_chunk[sj] = work_rep_ptr(j0 + sj);
                    for (uint32_t dp_rev = bp; dp_rev > 0u; --dp_rev) {
                        const uint32_t dp = dp_rev - 1u;
                        const uint32_t p = p_lo + dp;
                        const uint16_t xp = holes[p];
                        const uint16_t yp = static_cast<uint16_t>(pkt_ids[rep_slot[p]]);
                        for (uint32_t sj = 0u; sj < bj; ++sj) {
                            inv_tmp[sj] = static_cast<uint16_t>(holes[j0 + sj] ^ xp);
                        }
                        s5_gf16_batch_inv(inv_tmp, bj);
                        uint16_t* crow = coef_tile + dp * bj;
                        for (uint32_t sj = 0u; sj < bj; ++sj) {
                            const uint16_t u_pj = s5_gf16_mul(sc[j0 + sj], inv_tmp[sj]);
                            crow[sj] = u_pj;
                            sc[j0 + sj] = s5_gf16_mul(u_pj, static_cast<uint16_t>(holes[j0 + sj] ^ yp));
                        }
                    }
                    kt->gf16_cauchy_accum(dst_ptrs, bp, src_chunk, bj, coef_tile, bj, 0u, row_bytes, false);
                }
                // Diagonal upper-triangular bp x bp block
                for (uint32_t p_rev = p_hi; p_rev > p_lo; --p_rev) {
                    const uint32_t p = p_rev - 1u;
                    const uint16_t xp = holes[p];
                    const uint16_t yp = static_cast<uint16_t>(pkt_ids[rep_slot[p]]);
                    uint8_t* piv_buf = work_rep_ptr(p);
                    const uint32_t rem_diag = p_hi - (p + 1u);
                    if (rem_diag > 0u) {
                        for (uint32_t sj = 0u; sj < rem_diag; ++sj) {
                            inv_tmp[sj] = static_cast<uint16_t>(holes[p + 1u + sj] ^ xp);
                            src_chunk[sj] = work_rep_ptr(p + 1u + sj);
                        }
                        s5_gf16_batch_inv(inv_tmp, rem_diag);
                        for (uint32_t sj = 0u; sj < rem_diag; ++sj) {
                            const uint32_t j = p + 1u + sj;
                            const uint16_t u_pj = s5_gf16_mul(sc[j], inv_tmp[sj]);
                            coef_tile[sj] = u_pj;
                            sc[j] = s5_gf16_mul(u_pj, static_cast<uint16_t>(holes[j] ^ yp));
                        }
                        kt->gf16_cauchy_accum(&piv_buf, 1u, src_chunk, rem_diag, coef_tile, rem_diag, 0u, row_bytes, false);
                    }
                    const uint16_t d_inv = s5_gf16_mul(static_cast<uint16_t>(yp ^ xp), s5_gf16_inv(sc[p]));
                    kt->gf16_scale(piv_buf, row_bytes, d_inv);
                }
                p_hi = p_lo;
            }
        } else {
            uint32_t coef_tile[16u * 64u];
            uint8_t* dst_ptrs[16];
            const uint8_t* src_chunk[64];
            uint32_t src_sids[64];
            uint32_t dst_ys[16];

            // Step 1: Subtract surviving systematic contributions in 16 x 64 tiles
            size_t m_cur = 0u;
            while (m_cur < pkt_count) {
                uint32_t bs = 0u;
                while (m_cur < pkt_count && bs < 64u) {
                    if (pkt_ids[m_cur] < k) {
                        src_sids[bs] = pkt_ids[m_cur];
                        src_chunk[bs] = pkt_slots[m_cur];
                        ++bs;
                    }
                    ++m_cur;
                }
                if (bs == 0u) break;
                for (uint32_t j0 = 0u; j0 < e; j0 += 16u) {
                    const uint32_t bj = (e - j0 < 16u) ? (e - j0) : 16u;
                    for (uint32_t dj = 0u; dj < bj; ++dj) {
                        dst_ptrs[dj] = work_rep_ptr(j0 + dj);
                        const uint32_t yj = pkt_ids[rep_slot[j0 + dj]];
                        uint32_t* row_c = coef_tile + dj * bs;
                        for (uint32_t sr = 0u; sr < bs; ++sr) {
                            row_c[sr] = yj ^ src_sids[sr];
                        }
                    }
                    s5_gf32_batch_inv(coef_tile, static_cast<size_t>(bj) * bs);
                    kt->gf32_cauchy_accum(dst_ptrs, bj, src_chunk, bs, coef_tile, bs, 0u, row_bytes, false);
                }
            }

            // Step 2: Blocked B=16 1-array O(e^2) Cauchy-Schur LU over GF(2^32)
            uint32_t* sc = start_array<uint32_t>(scale_raw, e);
            for (uint32_t j = 0u; j < e; ++j) sc[j] = 1u;
            uint32_t inv_tmp[64];

            // Pass 1 (Forward L^{-1}): blocked by B=16 pivots
            for (uint32_t p0 = 0u; p0 < e; p0 += 16u) {
                const uint32_t p1 = (e - p0 < 16u) ? e : (p0 + 16u);
                const uint32_t bp = p1 - p0;
                for (uint32_t p = p0; p < p1; ++p) {
                    const uint32_t xp = holes[p];
                    const uint32_t yp = pkt_ids[rep_slot[p]];
                    const uint32_t inv_rp = s5_gf32_inv(sc[p]);
                    const uint32_t yp_xp = yp ^ xp;
                    uint8_t* piv_buf = work_rep_ptr(p);
                    kt->gf32_scale(piv_buf, row_bytes, inv_rp);
                    const uint32_t rem_diag = p1 - (p + 1u);
                    if (rem_diag > 0u) {
                        for (uint32_t d = 0u; d < rem_diag; ++d) {
                            const uint32_t yi = pkt_ids[rep_slot[p + 1u + d]];
                            inv_tmp[d] = yi ^ xp;
                            dst_ptrs[d] = work_rep_ptr(p + 1u + d);
                            dst_ys[d] = yi;
                        }
                        s5_gf32_batch_inv(inv_tmp, rem_diag);
                        for (uint32_t d = 0u; d < rem_diag; ++d) {
                            const uint32_t i = p + 1u + d;
                            coef_tile[d] = s5_gf32_mul(sc[i], s5_gf32_mul(yp_xp, inv_tmp[d]));
                            sc[i] = s5_gf32_mul(sc[i], s5_gf32_mul(dst_ys[d] ^ yp, inv_tmp[d]));
                        }
                        const uint8_t* psrc = piv_buf;
                        kt->gf32_cauchy_accum(dst_ptrs, rem_diag, &psrc, 1u, coef_tile, 1u, 0u, row_bytes, false);
                    }
                }
                if (p1 < e) {
                    for (uint32_t sp = 0u; sp < bp; ++sp) src_chunk[sp] = work_rep_ptr(p0 + sp);
                    for (uint32_t i0 = p1; i0 < e; i0 += 16u) {
                        const uint32_t bi = (e - i0 < 16u) ? (e - i0) : 16u;
                        for (uint32_t dr = 0u; dr < bi; ++dr) {
                            dst_ptrs[dr] = work_rep_ptr(i0 + dr);
                            dst_ys[dr] = pkt_ids[rep_slot[i0 + dr]];
                        }
                        for (uint32_t sp = 0u; sp < bp; ++sp) {
                            const uint32_t xp = holes[p0 + sp];
                            const uint32_t yp = pkt_ids[rep_slot[p0 + sp]];
                            const uint32_t yp_xp = yp ^ xp;
                            for (uint32_t dr = 0u; dr < bi; ++dr) {
                                inv_tmp[dr] = dst_ys[dr] ^ xp;
                            }
                            s5_gf32_batch_inv(inv_tmp, bi);
                            for (uint32_t dr = 0u; dr < bi; ++dr) {
                                const uint32_t i = i0 + dr;
                                coef_tile[dr * bp + sp] = s5_gf32_mul(sc[i], s5_gf32_mul(yp_xp, inv_tmp[dr]));
                                sc[i] = s5_gf32_mul(sc[i], s5_gf32_mul(dst_ys[dr] ^ yp, inv_tmp[dr]));
                            }
                        }
                        kt->gf32_cauchy_accum(dst_ptrs, bi, src_chunk, bp, coef_tile, bp, 0u, row_bytes, false);
                    }
                }
            }

            // Reuse sc[0..e-1] as col_s[0..e-1] via Montgomery batch inversion
            for (uint32_t j = 0u; j < e; ++j) {
                const uint32_t xj = holes[j];
                uint32_t acc = 1u;
                for (uint32_t a0 = 0u; a0 < j; a0 += 64u) {
                    const uint32_t ba = (j - a0 < 64u) ? (j - a0) : 64u;
                    for (uint32_t da = 0u; da < ba; ++da) {
                        inv_tmp[da] = xj ^ pkt_ids[rep_slot[a0 + da]];
                    }
                    s5_gf32_batch_inv(inv_tmp, ba);
                    for (uint32_t da = 0u; da < ba; ++da) {
                        acc = s5_gf32_mul(acc, s5_gf32_mul(xj ^ holes[a0 + da], inv_tmp[da]));
                    }
                }
                sc[j] = acc;
            }

            // Pass 2 (Back-substitution U^{-1}): blocked by B=16 pivots
            for (uint32_t p_hi = e; p_hi > 0u; ) {
                const uint32_t p_lo = (p_hi > 16u) ? (p_hi - 16u) : 0u;
                const uint32_t bp = p_hi - p_lo;
                for (uint32_t dp = 0u; dp < bp; ++dp) dst_ptrs[dp] = work_rep_ptr(p_lo + dp);
                for (uint32_t j0 = p_hi; j0 < e; j0 += 64u) {
                    const uint32_t bj = (e - j0 < 64u) ? (e - j0) : 64u;
                    for (uint32_t sj = 0u; sj < bj; ++sj) src_chunk[sj] = work_rep_ptr(j0 + sj);
                    for (uint32_t dp_rev = bp; dp_rev > 0u; --dp_rev) {
                        const uint32_t dp = dp_rev - 1u;
                        const uint32_t p = p_lo + dp;
                        const uint32_t xp = holes[p];
                        const uint32_t yp = pkt_ids[rep_slot[p]];
                        for (uint32_t sj = 0u; sj < bj; ++sj) {
                            inv_tmp[sj] = holes[j0 + sj] ^ xp;
                        }
                        s5_gf32_batch_inv(inv_tmp, bj);
                        uint32_t* crow = coef_tile + dp * bj;
                        for (uint32_t sj = 0u; sj < bj; ++sj) {
                            const uint32_t u_pj = s5_gf32_mul(sc[j0 + sj], inv_tmp[sj]);
                            crow[sj] = u_pj;
                            sc[j0 + sj] = s5_gf32_mul(u_pj, holes[j0 + sj] ^ yp);
                        }
                    }
                    kt->gf32_cauchy_accum(dst_ptrs, bp, src_chunk, bj, coef_tile, bj, 0u, row_bytes, false);
                }
                for (uint32_t p_rev = p_hi; p_rev > p_lo; --p_rev) {
                    const uint32_t p = p_rev - 1u;
                    const uint32_t xp = holes[p];
                    const uint32_t yp = pkt_ids[rep_slot[p]];
                    uint8_t* piv_buf = work_rep_ptr(p);
                    const uint32_t rem_diag = p_hi - (p + 1u);
                    if (rem_diag > 0u) {
                        for (uint32_t sj = 0u; sj < rem_diag; ++sj) {
                            inv_tmp[sj] = holes[p + 1u + sj] ^ xp;
                            src_chunk[sj] = work_rep_ptr(p + 1u + sj);
                        }
                        s5_gf32_batch_inv(inv_tmp, rem_diag);
                        for (uint32_t sj = 0u; sj < rem_diag; ++sj) {
                            const uint32_t j = p + 1u + sj;
                            const uint32_t u_pj = s5_gf32_mul(sc[j], inv_tmp[sj]);
                            coef_tile[sj] = u_pj;
                            sc[j] = s5_gf32_mul(u_pj, holes[j] ^ yp);
                        }
                        kt->gf32_cauchy_accum(&piv_buf, 1u, src_chunk, rem_diag, coef_tile, rem_diag, 0u, row_bytes, false);
                    }
                    const uint32_t d_inv = s5_gf32_mul(yp ^ xp, s5_gf32_inv(sc[p]));
                    kt->gf32_scale(piv_buf, row_bytes, d_inv);
                }
                p_hi = p_lo;
            }
        }
    }

    // Step 3: Verify any redundant extra repair packets (+1 / +2) BEFORE publishing outputs!
    for (uint32_t x = 0u; x < num_extra; ++x) {
        const uint16_t eslot = rep_slot[e + x];
        const uint32_t y_ext = pkt_ids[eslot];
        const uint8_t* expected = pkt_slots[eslot];
        alignas(64) uint8_t chk64[64];
        for (size_t off = 0u; off < row_bytes; off += 64u) {
            const size_t slen = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
            std::memset(chk64, 0, slen);
            if (!is_gf32) {
                for (size_t m = 0u; m < pkt_count; ++m) {
                    if (pkt_ids[m] >= k) continue;
                    kt->gf16_mul_add(chk64, pkt_slots[m] + off, slen,
                                     s5_gf16_inv(static_cast<uint16_t>(y_ext ^ pkt_ids[m])));
                }
                for (uint32_t j = 0u; j < e; ++j) {
                    kt->gf16_mul_add(chk64, work_rep_ptr(j) + off, slen,
                                     s5_gf16_inv(static_cast<uint16_t>(y_ext ^ holes[j])));
                }
            } else {
                for (size_t m = 0u; m < pkt_count; ++m) {
                    if (pkt_ids[m] >= k) continue;
                    kt->gf32_mul_add(chk64, pkt_slots[m] + off, slen, s5_gf32_inv(y_ext ^ pkt_ids[m]));
                }
                for (uint32_t j = 0u; j < e; ++j) {
                    kt->gf32_mul_add(chk64, work_rep_ptr(j) + off, slen, s5_gf32_inv(y_ext ^ holes[j]));
                }
            }
            if (std::memcmp(chk64, expected + off, slen) != 0) {
                return kStatusInconsistentEquation;
            }
        }
    }

    // Step 4: Publish recovered & surviving systematic packets into out_sources
    for (size_t m = 0u; m < pkt_count; ++m) {
        if (pkt_ids[m] < k) {
            const uint32_t sid = pkt_ids[m];
            if (out_sources[sid] != pkt_slots[m]) {
                std::memcpy(out_sources[sid], pkt_slots[m], row_bytes);
            }
        }
    }
    for (uint32_t j = 0u; j < e; ++j) {
        const uint8_t* src = work_rep_ptr(j);
        uint8_t* dst = out_sources[holes[j]];
        if (dst != src) {
            std::memcpy(dst, src, row_bytes);
        }
    }
    return kStatusOk;
}

// ============================================================================
// Profile 102: SERVAL_WIRE_V2_BLOCK_B32_HEAVY
//   K in {1024, 4096}, N = K + 32, b = 104 / 224 (r = 13 / 28 B)
//   32 dense GF(2^64) checks + aligned width-b circular-cut band repairs
//   Exact borrowing RAM <= 92,160 B (K=1024) / <= 391,680 B (K=4096)
// ============================================================================

struct B32Params {
    uint32_t k;
    uint32_t n;
    uint32_t b;
    uint32_t r;           // b / 8 (13 or 28)
    uint32_t num_groups;  // n / 8 (132 or 516)
    uint32_t w_max;       // exact pigeonhole crossing cap: 93 or 214
};

inline bool get_b32_params(uint32_t k, B32Params* out) noexcept {
    if (k == 1024u) {
        *out = B32Params{1024u, 1056u, 104u, 13u, 132u, 93u};
        return true;
    }
    if (k == 4096u) {
        *out = B32Params{4096u, 4128u, 224u, 28u, 516u, 214u};
        return true;
    }
    return false;
}

// Division-free coordinate maps (exact for K=1024/N=1056 and K=4096/N=4128):
//   K=1024: N=32*33,  q = (c * 31776) >> 20 == c / 33;  is_aux <=> c == q * 33.
//   K=4096: N=32*129, q = (c *  8129) >> 20 == c / 129; is_aux <=> c == q * 129.
inline bool b32_is_sys_coord(uint32_t c, uint32_t k, uint32_t n) noexcept {
    (void)n;
    if (k == 1024u) {
        const uint32_t q = (c * 31776u) >> 20u;
        return c != q * 33u;
    }
    const uint32_t q = (c * 8129u) >> 20u;
    return c != q * 129u;
}

inline uint32_t b32_sys_index_of_coord(uint32_t c, uint32_t k, uint32_t n) noexcept {
    (void)n;
    if (k == 1024u) {
        return c - ((c * 31776u) >> 20u) - 1u;
    }
    return c - ((c * 8129u) >> 20u) - 1u;
}

inline uint32_t b32_aux_index_of_coord(uint32_t c, uint32_t k, uint32_t n) noexcept {
    (void)n;
    if (k == 1024u) {
        return (c * 31776u) >> 20u;
    }
    return (c * 8129u) >> 20u;
}

// Exact inverse of b32_sys_index_of_coord: c = floor(((sid + 1) * N - 1) / K).
inline uint32_t b32_coord_of_sys(uint32_t sid, uint32_t k, uint32_t n) noexcept {
    (void)n;
    return (k == 1024u) ? (sid + 1u + (sid >> 5u)) : (sid + 1u + (sid >> 7u));
}

struct B32Keys {
    uint64_t dense_k0, dense_k1;
    uint64_t band_k0, band_k1;
};

void derive_b32_keys(const Options& opts, B32Keys* out) noexcept {
    uint8_t salt_msg[36];
    std::memcpy(salt_msg, "SERVAL-V2-S5-B32", 16u);
    store_le32(salt_msg + 16u, opts.profile);
    store_le32(salt_msg + 20u, opts.k);
    store_le64(salt_msg + 24u, opts.session_epoch);
    store_le32(salt_msg + 32u, opts.attempt);

    uint8_t salt[32];
    sha256_hash(salt_msg, sizeof(salt_msg), salt);

    static const uint8_t kInfoDense[20] = {
        'S','E','R','V','A','L','-','V','2','-','B','3','2','-','D','E','N','S','E',0
    };
    static const uint8_t kInfoBand[19] = {
        'S','E','R','V','A','L','-','V','2','-','B','3','2','-','B','A','N','D',0
    };
    uint8_t okm[16];
    hkdf_sha256_expand_16(salt, opts.code_seed, kInfoDense, sizeof(kInfoDense), okm);
    out->dense_k0 = load_le64(okm);
    out->dense_k1 = load_le64(okm + 8u);
    hkdf_sha256_expand_16(salt, opts.code_seed, kInfoBand, sizeof(kInfoBand), okm);
    out->band_k0 = load_le64(okm);
    out->band_k1 = load_le64(okm + 8u);
}

inline void b32_fill_dense_tags(const B32Keys& keys,
                                const V2FountainKernelTable& kt,
                                uint32_t start_c,
                                uint32_t count,
                                uint64_t* out_tags) noexcept {
    if (count == 0u) return;
    kt.siphash24_counter_batch(keys.dense_k0, keys.dense_k1, static_cast<uint64_t>(start_c), out_tags, count);
}

inline void b32_sample_sg_batch(const B32Params& pm,
                                const B32Keys& keys,
                                const V2FountainKernelTable& kt,
                                const uint32_t* rids,
                                uint32_t count,
                                uint32_t* out_sg) noexcept {
    uint64_t msgs[32];
    uint64_t outs[32];
    for (uint32_t i0 = 0u; i0 < count; i0 += 32u) {
        const uint32_t ch = (count - i0 < 32u) ? (count - i0) : 32u;
        for (uint32_t j = 0u; j < ch; ++j) {
            msgs[j] = static_cast<uint64_t>(rids[i0 + j]) << 3u;
        }
        kt.siphash24_batch(keys.band_k0, keys.band_k1, msgs, outs, ch);
        for (uint32_t j = 0u; j < ch; ++j) {
            out_sg[i0 + j] = static_cast<uint32_t>(
                (static_cast<uint64_t>(static_cast<uint32_t>(outs[j])) * pm.num_groups) >> 32u);
        }
    }
}

inline void b32_sample_masks_batch(const B32Params& pm,
                                   const B32Keys& keys,
                                   const V2FountainKernelTable& kt,
                                   const uint32_t* rids,
                                   uint32_t count,
                                   uint64_t (*out_masks)[4]) noexcept {
    uint64_t msgs[64];
    uint64_t outs[64];
    const uint32_t words_per_rep = (pm.b == 104u) ? 2u : 4u;
    for (uint32_t i0 = 0u; i0 < count; i0 += 16u) {
        const uint32_t ch = (count - i0 < 16u) ? (count - i0) : 16u;
        for (uint32_t j = 0u; j < ch; ++j) {
            const uint64_t base = static_cast<uint64_t>(rids[i0 + j]) << 3u;
            const uint32_t o = j * words_per_rep;
            msgs[o + 0u] = base | 1u;
            msgs[o + 1u] = base | 2u;
            if (words_per_rep == 4u) {
                msgs[o + 2u] = base | 3u;
                msgs[o + 3u] = base | 4u;
            }
        }
        kt.siphash24_batch(keys.band_k0, keys.band_k1, msgs, outs, static_cast<size_t>(ch) * words_per_rep);
        if (words_per_rep == 2u) {
            const uint64_t m40 = (uint64_t{1u} << 40u) - 1u;
            for (uint32_t j = 0u; j < ch; ++j) {
                out_masks[i0 + j][0] = outs[j * 2u + 0u];
                out_masks[i0 + j][1] = outs[j * 2u + 1u] & m40;
                out_masks[i0 + j][2] = 0u;
                out_masks[i0 + j][3] = 0u;
            }
        } else {
            const uint64_t m32 = (uint64_t{1u} << 32u) - 1u;
            for (uint32_t j = 0u; j < ch; ++j) {
                out_masks[i0 + j][0] = outs[j * 4u + 0u];
                out_masks[i0 + j][1] = outs[j * 4u + 1u];
                out_masks[i0 + j][2] = outs[j * 4u + 2u];
                out_masks[i0 + j][3] = outs[j * 4u + 3u] & m32;
            }
        }
    }
}

inline void b32_sample_repairs_batch(const B32Params& pm,
                                     const B32Keys& keys,
                                     const V2FountainKernelTable& kt,
                                     const uint32_t* rids,
                                     uint32_t count,
                                     uint32_t* out_sg,
                                     uint64_t (*out_masks)[4]) noexcept {
    uint64_t msgs[80];
    uint64_t outs[80];
    const uint32_t stride = (pm.b == 104u) ? 3u : 5u;
    for (uint32_t i0 = 0u; i0 < count; i0 += 16u) {
        const uint32_t ch = (count - i0 < 16u) ? (count - i0) : 16u;
        for (uint32_t j = 0u; j < ch; ++j) {
            const uint64_t base = static_cast<uint64_t>(rids[i0 + j]) << 3u;
            const uint32_t o = j * stride;
            msgs[o + 0u] = base;
            msgs[o + 1u] = base | 1u;
            msgs[o + 2u] = base | 2u;
            if (stride == 5u) {
                msgs[o + 3u] = base | 3u;
                msgs[o + 4u] = base | 4u;
            }
        }
        kt.siphash24_batch(keys.band_k0, keys.band_k1, msgs, outs, static_cast<size_t>(ch) * stride);
        if (stride == 3u) {
            const uint64_t m40 = (uint64_t{1u} << 40u) - 1u;
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t o = j * 3u;
                out_sg[i0 + j] = static_cast<uint32_t>(
                    (static_cast<uint64_t>(static_cast<uint32_t>(outs[o + 0u])) * pm.num_groups) >> 32u);
                out_masks[i0 + j][0] = outs[o + 1u];
                out_masks[i0 + j][1] = outs[o + 2u] & m40;
                out_masks[i0 + j][2] = 0u;
                out_masks[i0 + j][3] = 0u;
            }
        } else {
            const uint64_t m32 = (uint64_t{1u} << 32u) - 1u;
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t o = j * 5u;
                out_sg[i0 + j] = static_cast<uint32_t>(
                    (static_cast<uint64_t>(static_cast<uint32_t>(outs[o + 0u])) * pm.num_groups) >> 32u);
                out_masks[i0 + j][0] = outs[o + 1u];
                out_masks[i0 + j][1] = outs[o + 2u];
                out_masks[i0 + j][2] = outs[o + 3u];
                out_masks[i0 + j][3] = outs[o + 4u] & m32;
            }
        }
    }
}

// Bit-packed right-triangular band storage (220 B / group for r=28, 100 B / group for r=13).
// Total bytes: 12,576 B @ K=1024; 110,496 B @ K=4096!
inline size_t b32_band_total_bytes(const B32Params& pm) noexcept {
    const size_t full_g = pm.num_groups - pm.r;
    const size_t full_bytes = full_g * (8u * pm.r - 4u);
    // Tail groups rem = r, r-1, ..., 1: sum_{rem=1..r} (8*rem - 4) = 4*r^2
    return full_bytes + size_t{4u} * pm.r * pm.r;
}

inline size_t b32_group_byte_offset(const B32Params& pm, uint32_t g) noexcept {
    const uint32_t full_g = pm.num_groups - pm.r;
    const size_t full_stride = size_t{8u} * pm.r - 4u;
    if (g <= full_g) return static_cast<size_t>(g) * full_stride;
    // Groups full_g .. g-1 have rem = r, r-1, ..., (num_groups - g + 1)
    const size_t t = g - full_g;  // number of tail groups before g (1 .. r-1)
    // sum_{i=0..t-1} (8*(r - i) - 4) = t * (8*r - 4) - 4 * t * (t - 1)
    return static_cast<size_t>(full_g) * full_stride + t * full_stride - size_t{4u} * t * (t - 1u);
}

// 56-bit word-packed band row write/read (<= 4 iterations; safe within align_up_64 +32 B tail).
inline void b32_band_write_row(uint8_t* band_buf,
                               const B32Params& pm,
                               uint32_t lead,
                               const uint64_t row_w[4]) noexcept {
    // row_w has bit 0 == 1 (implicit pivot bit at lead), bits [1 .. len_bits] stored!
    const uint32_t g = lead >> 3u;
    const uint32_t bit = lead & 7u;
    const uint32_t rem = (pm.num_groups - g < pm.r) ? (pm.num_groups - g) : pm.r;
    const uint32_t span = 8u * rem;
    const uint32_t len_bits = span - bit - 1u;
    const uint32_t bit_off = bit * span - (bit * (bit + 1u)) / 2u;
    uint8_t* gptr = band_buf + b32_group_byte_offset(pm, g);

    for (uint32_t k = 0u; k < len_bits; ) {
        const uint32_t dst_pos = bit_off + k;
        const uint32_t dst_byte = dst_pos >> 3u;
        const uint32_t dst_bit = dst_pos & 7u;
        const uint32_t rem_bits = len_bits - k;
        const uint32_t chunk = (rem_bits < 56u) ? rem_bits : 56u;
        const uint32_t src_pos = 1u + k;
        const uint32_t sw = src_pos >> 6u;
        const uint32_t sb = src_pos & 63u;
        uint64_t val = row_w[sw] >> sb;
        if (sb + chunk > 64u && sw + 1u < 4u) {
            val |= row_w[sw + 1u] << (64u - sb);
        }
        const uint64_t raw_mask = (uint64_t{1u} << chunk) - 1u;
        const uint64_t dst_mask = raw_mask << dst_bit;
        const uint64_t cur = load_le64(gptr + dst_byte);
        store_le64(gptr + dst_byte, (cur & ~dst_mask) | ((val & raw_mask) << dst_bit));
        k += chunk;
    }
}

inline void b32_band_read_row(const uint8_t* band_buf,
                              const B32Params& pm,
                              uint32_t lead,
                              uint64_t out_w[4]) noexcept {
    out_w[0] = 1u;
    out_w[1] = 0u;
    out_w[2] = 0u;
    out_w[3] = 0u;
    const uint32_t g = lead >> 3u;
    const uint32_t bit = lead & 7u;
    const uint32_t rem = (pm.num_groups - g < pm.r) ? (pm.num_groups - g) : pm.r;
    const uint32_t span = 8u * rem;
    const uint32_t len_bits = span - bit - 1u;
    const uint32_t bit_off = bit * span - (bit * (bit + 1u)) / 2u;
    const uint8_t* gptr = band_buf + b32_group_byte_offset(pm, g);

    for (uint32_t k = 0u; k < len_bits; ) {
        const uint32_t src_pos = bit_off + k;
        const uint32_t src_byte = src_pos >> 3u;
        const uint32_t src_bit = src_pos & 7u;
        const uint32_t rem_bits = len_bits - k;
        const uint32_t chunk = (rem_bits < 56u) ? rem_bits : 56u;
        const uint64_t mask = (uint64_t{1u} << chunk) - 1u;
        const uint64_t bits_val = (load_le64(gptr + src_byte) >> src_bit) & mask;
        const uint32_t dst_pos = 1u + k;
        const uint32_t dw = dst_pos >> 6u;
        const uint32_t db = dst_pos & 63u;
        out_w[dw] |= bits_val << db;
        if (db + chunk > 64u && dw + 1u < 4u) {
            out_w[dw + 1u] |= bits_val >> (64u - db);
        }
        k += chunk;
    }
}

// 13-bit packed col_slot array (0..8190 valid slots; 0x1FFF = unset/free).
inline uint16_t get_slot13(const uint8_t* buf, uint32_t idx) noexcept {
    const uint32_t bit_pos = idx * 13u;
    const uint32_t by = bit_pos >> 3u;
    const uint32_t bi = bit_pos & 7u;
    uint32_t v = static_cast<uint32_t>(buf[by]) |
                 (static_cast<uint32_t>(buf[by + 1u]) << 8u) |
                 (static_cast<uint32_t>(buf[by + 2u]) << 16u);
    return static_cast<uint16_t>((v >> bi) & 0x1FFFu);
}

inline void set_slot13(uint8_t* buf, uint32_t idx, uint16_t val) noexcept {
    const uint32_t bit_pos = idx * 13u;
    const uint32_t by = bit_pos >> 3u;
    const uint32_t bi = bit_pos & 7u;
    uint32_t v = static_cast<uint32_t>(buf[by]) |
                 (static_cast<uint32_t>(buf[by + 1u]) << 8u) |
                 (static_cast<uint32_t>(buf[by + 2u]) << 16u);
    const uint32_t mask = uint32_t{0x1FFFu} << bi;
    v = (v & ~mask) | ((static_cast<uint32_t>(val) & 0x1FFFu) << bi);
    buf[by]      = static_cast<uint8_t>(v & 0xFFu);
    buf[by + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    buf[by + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
}

inline void shift_right_256(uint64_t w[4], uint32_t shift) noexcept {
    if (shift == 0u) return;
    if (shift >= 256u) { w[0] = w[1] = w[2] = w[3] = 0u; return; }
    const uint32_t ws = shift >> 6u;
    const uint32_t bs = shift & 63u;
    uint64_t res[4] = {0u, 0u, 0u, 0u};
    for (uint32_t i = 0u; i + ws < 4u; ++i) {
        res[i] = w[i + ws] >> bs;
        if (bs != 0u && i + ws + 1u < 4u) {
            res[i] |= w[i + ws + 1u] << (64u - bs);
        }
    }
    w[0] = res[0]; w[1] = res[1]; w[2] = res[2]; w[3] = res[3];
}

inline uint32_t ctz_256(const uint64_t w[4]) noexcept {
    if (w[0] != 0u) return portable_ctz64(w[0]);
    if (w[1] != 0u) return 64u + portable_ctz64(w[1]);
    if (w[2] != 0u) return 128u + portable_ctz64(w[2]);
    if (w[3] != 0u) return 192u + portable_ctz64(w[3]);
    return 256u;
}

int32_t validate_b32_options(const Options& opts,
                             uint32_t expected_role,
                             B32Params* out_pm,
                             size_t* out_row_bytes,
                             const V2FountainKernelTable** out_kt) noexcept {
    if (opts.struct_size != kV2OptionsSize) return kStatusInvalidArgument;
    if (opts.abi_version != 1u) return kStatusInvalidArgument;
    if (opts.profile != kProfileBlockB32Heavy) return kStatusInvalidArgument;
    const uint32_t allowed_flags = kFlagBorrowSource | kFlagBorrowRepair;
    if ((opts.flags & ~allowed_flags) != 0u) return kStatusInvalidArgument;
    if (opts.attempt > 15u) return kStatusInvalidArgument;
    if (opts.role > kRoleDecoder) return kStatusInvalidArgument;
    if (expected_role == kRoleEncoder && opts.role == kRoleDecoder) return kStatusInvalidArgument;
    if (expected_role == kRoleDecoder && opts.role == kRoleEncoder) return kStatusInvalidArgument;
    if (opts.coding_law != kLawDefault) return kStatusInvalidArgument;
    if (opts.u_cap != 0u || opts.w != 0u || opts.v_max != 0u ||
        opts.reorder_capacity != 0u || opts.pending_capacity != 0u) {
        return kStatusInvalidArgument;
    }
    for (size_t i = 0u; i < 32u; ++i) {
        if (opts.reserved[i] != 0u) return kStatusInvalidArgument;
    }
    if (!get_b32_params(opts.k, out_pm)) return kStatusInvalidArgument;
    if (opts.packet_bytes < 8u || (opts.packet_bytes & 7u) != 0u) return kStatusInvalidSize;
    if (opts.stripe_group_count < 1u || opts.stripe_group_count > 32u) return kStatusInvalidArgument;
    size_t rb = 0u;
    if (!checked_mul_sz(opts.packet_bytes, opts.stripe_group_count, &rb) || rb == 0u) {
        return kStatusInvalidSize;
    }
    if (opts.isa != kV2IsaAuto && opts.isa > 7u) return kStatusInvalidArgument;
    const V2FountainKernelTable* kt = select_v2_fountain_kernels(opts.isa);
    if (kt == nullptr) return kStatusUnsupported;

    *out_row_bytes = rb;
    *out_kt = kt;
    return kStatusOk;
}

bool compute_b32_ws_bytes(const B32Params& pm,
                          size_t row_bytes,
                          bool is_enc_only,
                          bool need_staging,
                          size_t* out_aux,
                          size_t* out_staging,
                          size_t* out_total) noexcept {
    // Encoder only needs ~16 KiB + 32 * row_bytes!
    size_t aux_buf_bytes = 0u;
    if (!checked_mul_sz(size_t{32u}, row_bytes, &aux_buf_bytes)) return false;
    if (aux_buf_bytes > SIZE_MAX - 63u) return false;
    aux_buf_bytes = align_up_64(aux_buf_bytes);
    size_t enc_aux = 0u;
    if (!checked_add_sz(aux_buf_bytes, align_up_64(size_t{32u * 32u} * 8u) + 4096u, &enc_aux)) {
        return false;
    }
    if (is_enc_only) {
        *out_aux = enc_aux;
        *out_staging = 0u;
        *out_total = enc_aux;
        return true;
    }

    // Decoder exact tight layout (strictly <= 26,496 B @ K=1024 S=64B & <= 129,408 B @ K=4096 S=64B!):
    //   band (12,608 / 110,528 B) + slot13 (1,728 / 6,720 B) + is_reg_piv (192 / 576 B)
    //   + max(PhaseB1_sort, PhaseB2a_cross, PhaseB2b_gauss):
    //   - PhaseB1_sort: cut_diff + bucket_head + next_rep + cross_slots
    //   - PhaseB2a_cross: cross_slots + free_reg + cross_mat + cwin
    //   - PhaseB2b_gauss: cross_y_meta + aux_buf + (extra_strip_rhs if row_bytes!=64) + gf64_mat(8192)
    const size_t band_b = align_up_64(b32_band_total_bytes(pm));
    const size_t slot13_b = align_up_64((static_cast<size_t>(pm.n) * 13u + 7u) / 8u + 2u);
    const size_t reg_bmp_b = align_up_64((static_cast<size_t>(pm.n) + 7u) / 8u);
    const size_t fixed_b = band_b + slot13_b + reg_bmp_b;

    const size_t b1_b = align_up_64((static_cast<size_t>(pm.num_groups) + 1u) * sizeof(int16_t)) +
                        align_up_64(static_cast<size_t>(pm.num_groups) * sizeof(uint16_t)) +
                        align_up_64((static_cast<size_t>(pm.k) + 2u) * sizeof(uint16_t)) +
                        align_up_64((static_cast<size_t>(pm.w_max) + 4u) * sizeof(uint16_t));
    const size_t f_max = static_cast<size_t>(pm.w_max) + 42u;
    const size_t f_words = (f_max + 63u) / 64u;
    const size_t b2a_b = align_up_64((static_cast<size_t>(pm.w_max) + 4u) * sizeof(uint16_t)) +
                         align_up_64(f_max * sizeof(uint16_t)) +
                         align_up_64((static_cast<size_t>(pm.w_max) + 4u) * f_words * sizeof(uint64_t)) +
                         align_up_64(static_cast<size_t>(pm.b) * sizeof(uint64_t));
    const size_t cross_meta_b = align_up_64((static_cast<size_t>(pm.w_max) + 4u) * sizeof(uint32_t) +
                                            (static_cast<size_t>(pm.w_max) + 4u) * sizeof(uint16_t));
    const size_t extra_rhs_b = (row_bytes != 64u) ? size_t{2048u} : size_t{0u};
    size_t b2b_b = 0u;
    if (!checked_add_sz(cross_meta_b + extra_rhs_b + size_t{8192u}, aux_buf_bytes, &b2b_b)) {
        return false;
    }

    size_t max_sub = b1_b;
    if (b2a_b > max_sub) max_sub = b2a_b;
    if (b2b_b > max_sub) max_sub = b2b_b;
    size_t dec_aux = 0u;
    if (!checked_add_sz(fixed_b, max_sub, &dec_aux)) return false;
    if (enc_aux > dec_aux) dec_aux = enc_aux;

    size_t staging = 0u;
    if (need_staging) {
        if (!checked_mul_sz(static_cast<size_t>(pm.k) + 2u, row_bytes, &staging)) return false;
    }
    size_t total = 0u;
    if (!checked_add_sz(dec_aux, staging, &total)) return false;
    if (total > SIZE_MAX - 63u) return false;
    *out_aux = dec_aux;
    *out_staging = staging;
    *out_total = align_up_64(total);
    return true;
}

V2_S5_NOINLINE int32_t b32_encode_solve_aux_1k(const B32Params& pm,
                                               const B32Keys& keys,
                                               const V2FountainKernelTable& kt,
                                               const uint8_t* const* src_ptrs,
                                               size_t row_bytes,
                                               uint8_t* ws) noexcept {
    // Build 32 x 32 auxiliary pencil (A_aux, B_aux) & cache all 1,024 systematic dense tags ONCE
    uint64_t A_aux[32] = {};
    uint64_t B_aux[32] = {};
    uint64_t sys_tags[1024];
    {
        uint64_t raw_tags[256];
        const uint32_t aux_stride = 33u;
        uint32_t next_aux_c = 0u;
        uint32_t aux_cnt = 0u;
        uint32_t sid = 0u;
        for (uint32_t c0 = 0u; c0 < pm.n; c0 += 256u) {
            const uint32_t ch = (pm.n - c0 < 256u) ? (pm.n - c0) : 256u;
            b32_fill_dense_tags(keys, kt, c0, ch, raw_tags);
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t c = c0 + j;
                const uint64_t tag = raw_tags[j];
                if (c == next_aux_c) {
                    const uint64_t bit = uint64_t{1u} << aux_cnt;
                    uint32_t ma = static_cast<uint32_t>(tag);
                    while (ma != 0u) {
                        const uint32_t r = portable_ctz64(ma);
                        ma &= (ma - 1u);
                        A_aux[r] |= bit;
                    }
                    uint32_t mb = static_cast<uint32_t>(tag >> 32u);
                    while (mb != 0u) {
                        const uint32_t r = portable_ctz64(mb);
                        mb &= (mb - 1u);
                        B_aux[r] |= bit;
                    }
                    ++aux_cnt;
                    next_aux_c += aux_stride;
                } else {
                    sys_tags[sid++] = tag;
                }
            }
        }
    }

    PencilSchedule enc_pencil{};
    if (!compile_pencil_schedule(A_aux, B_aux, 32u, 32u, &enc_pencil)) {
        return kStatusInternalError;
    }
    PencilGfniPanels enc_panels{};
    const PencilGfniPanels* enc_pen_ptr = nullptr;
    if (row_bytes > 64u) {
        pack_pencil_gfni_panels(enc_pencil, A_aux, B_aux, &enc_panels);
        enc_pen_ptr = &enc_panels;
    }

    const size_t aux_b_enc = align_up_64(size_t{32u} * row_bytes);
    uint8_t* aux_buf = ws;
    uint8_t* pen_out = ws + aux_b_enc;
    uint8_t* pen_scr = ws + aux_b_enc + 2048u;
    uint8_t* rhs_a   = ws + aux_b_enc + 8192u;
    uint8_t* rhs_b   = ws + aux_b_enc + 10240u;

    for (size_t off = 0u; off < row_bytes; off += 64u) {
        const size_t slen = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
        kt.b32_dense_accum_64(rhs_a, rhs_b, sys_tags, src_ptrs, pm.k, off, slen, true, true);
        if (!kt.execute_pencil_64_panels(&enc_pencil, enc_pen_ptr, A_aux, B_aux, rhs_a, pen_out, pen_scr)) {
            return kStatusInternalError;
        }
        for (uint32_t a = 0u; a < 32u; ++a) {
            std::memcpy(aux_buf + static_cast<size_t>(a) * row_bytes + off,
                        pen_out + static_cast<size_t>(a) * 64u, slen);
        }
    }
    return kStatusOk;
}

V2_S5_NOINLINE int32_t b32_encode_solve_aux_4k(const B32Params& pm,
                                               const B32Keys& keys,
                                               const V2FountainKernelTable& kt,
                                               const uint8_t* const* src_ptrs,
                                               size_t row_bytes,
                                               uint8_t* ws) noexcept {
    // Stream dense tags in bounded 256-entry chunks (+0 B workspace RAM, < 20 KiB stack!).
    uint64_t A_aux[32] = {};
    uint64_t B_aux[32] = {};
    uint64_t raw_tags[256];
    uint64_t ch_tags[256];
    const uint8_t* ch_ptrs[256];

    const size_t aux_b_enc = align_up_64(size_t{32u} * row_bytes);
    uint8_t* aux_buf = ws;
    uint8_t* pen_out = ws + aux_b_enc;
    uint8_t* pen_scr = ws + aux_b_enc + 2048u;
    uint8_t* rhs_a   = ws + aux_b_enc + 8192u;
    uint8_t* rhs_b   = ws + aux_b_enc + 10240u;

    const bool single_strip = (row_bytes <= 64u);
    {
        const uint32_t aux_stride = 129u;
        uint32_t next_aux_c = 0u;
        uint32_t aux_cnt = 0u;
        uint32_t sid = 0u;
        uint32_t ch_n = 0u;
        bool flushed_any = false;
        for (uint32_t c0 = 0u; c0 < pm.n; c0 += 256u) {
            const uint32_t ch = (pm.n - c0 < 256u) ? (pm.n - c0) : 256u;
            b32_fill_dense_tags(keys, kt, c0, ch, raw_tags);
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t c = c0 + j;
                const uint64_t tag = raw_tags[j];
                if (c == next_aux_c) {
                    const uint64_t bit = uint64_t{1u} << aux_cnt;
                    uint32_t ma = static_cast<uint32_t>(tag);
                    while (ma != 0u) {
                        const uint32_t r = portable_ctz64(ma);
                        ma &= (ma - 1u);
                        A_aux[r] |= bit;
                    }
                    uint32_t mb = static_cast<uint32_t>(tag >> 32u);
                    while (mb != 0u) {
                        const uint32_t r = portable_ctz64(mb);
                        mb &= (mb - 1u);
                        B_aux[r] |= bit;
                    }
                    ++aux_cnt;
                    next_aux_c += aux_stride;
                } else {
                    if (single_strip) {
                        if (ch_n == 256u) {
                            kt.b32_dense_accum_64(rhs_a, rhs_b, ch_tags, ch_ptrs, 256u, 0u,
                                                  row_bytes, !flushed_any, false);
                            flushed_any = true;
                            ch_n = 0u;
                        }
                        ch_tags[ch_n] = tag;
                        ch_ptrs[ch_n] = src_ptrs[sid];
                        ++ch_n;
                    }
                    ++sid;
                }
            }
        }
        if (single_strip) {
            if (ch_n > 0u) {
                kt.b32_dense_accum_64(rhs_a, rhs_b, ch_tags, ch_ptrs, ch_n, 0u,
                                      row_bytes, !flushed_any, true);
            } else {
                std::memset(rhs_a, 0, 2048u);
            }
        }
    }

    PencilSchedule enc_pencil{};
    if (!compile_pencil_schedule(A_aux, B_aux, 32u, 32u, &enc_pencil)) {
        return kStatusInternalError;
    }

    if (single_strip) {
        if (!kt.execute_pencil_64_panels(&enc_pencil, nullptr, A_aux, B_aux, rhs_a, pen_out, pen_scr)) {
            return kStatusInternalError;
        }
        for (uint32_t a = 0u; a < 32u; ++a) {
            std::memcpy(aux_buf + static_cast<size_t>(a) * row_bytes,
                        pen_out + static_cast<size_t>(a) * 64u, row_bytes);
        }
        return kStatusOk;
    }

    PencilGfniPanels enc_panels{};
    pack_pencil_gfni_panels(enc_pencil, A_aux, B_aux, &enc_panels);
    alignas(64) uint8_t stk_rhs[2][4096];

    for (size_t off0 = 0u; off0 < row_bytes; off0 += 192u) {
        uint32_t ns = 0u;
        size_t offs[3];
        size_t slens[3];
        uint8_t* ra_arr[3];
        uint8_t* rb_arr[3];
        for (uint32_t s = 0u; s < 3u && off0 + static_cast<size_t>(s) * 64u < row_bytes; ++s) {
            const size_t off = off0 + static_cast<size_t>(s) * 64u;
            offs[ns] = off;
            slens[ns] = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
            if (ns == 0u) {
                ra_arr[ns] = rhs_a;
                rb_arr[ns] = rhs_b;
            } else {
                ra_arr[ns] = stk_rhs[ns - 1u];
                rb_arr[ns] = stk_rhs[ns - 1u] + 2048u;
            }
            ++ns;
        }

        const uint32_t aux_stride = 129u;
        uint32_t next_aux_c = 0u;
        uint32_t sid = 0u;
        uint32_t ch_n = 0u;
        bool flushed_any = false;
        for (uint32_t c0 = 0u; c0 < pm.n; c0 += 256u) {
            const uint32_t ch = (pm.n - c0 < 256u) ? (pm.n - c0) : 256u;
            b32_fill_dense_tags(keys, kt, c0, ch, raw_tags);
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t c = c0 + j;
                if (c == next_aux_c) {
                    next_aux_c += aux_stride;
                    continue;
                }
                if (ch_n == 256u) {
                    for (uint32_t s = 0u; s < ns; ++s) {
                        kt.b32_dense_accum_64(ra_arr[s], rb_arr[s], ch_tags, ch_ptrs, 256u,
                                              offs[s], slens[s], !flushed_any, false);
                    }
                    flushed_any = true;
                    ch_n = 0u;
                }
                ch_tags[ch_n] = raw_tags[j];
                ch_ptrs[ch_n] = src_ptrs[sid++];
                ++ch_n;
            }
        }
        if (ch_n > 0u) {
            for (uint32_t s = 0u; s < ns; ++s) {
                kt.b32_dense_accum_64(ra_arr[s], rb_arr[s], ch_tags, ch_ptrs, ch_n,
                                      offs[s], slens[s], !flushed_any, true);
            }
        } else {
            for (uint32_t s = 0u; s < ns; ++s) {
                std::memset(ra_arr[s], 0, 2048u);
            }
        }
        for (uint32_t s = 0u; s < ns; ++s) {
            if (!kt.execute_pencil_64_panels(&enc_pencil, &enc_panels, A_aux, B_aux,
                                             ra_arr[s], pen_out, pen_scr)) {
                return kStatusInternalError;
            }
            for (uint32_t a = 0u; a < 32u; ++a) {
                std::memcpy(aux_buf + static_cast<size_t>(a) * row_bytes + offs[s],
                            pen_out + static_cast<size_t>(a) * 64u, slens[s]);
            }
        }
    }
    return kStatusOk;
}

V2_S5_NOINLINE void b32_encode_emit_repairs(const B32Params& pm,
                                            const B32Keys& keys,
                                            const V2FountainKernelTable& kt,
                                            const uint8_t* const* src_ptrs,
                                            const uint32_t* repair_ids,
                                            uint8_t* const* out_repairs,
                                            size_t repair_count,
                                            size_t row_bytes,
                                            uint8_t* ws) noexcept {
    // Emit aligned width-b circular band repairs in L2-resident sg bucket order!
    // ws + aux_b_enc has 12,288 B completely free now (holds bucket_head[516] + next_r[5000] = 11,032 B).
    const size_t aux_b_enc = align_up_64(size_t{32u} * row_bytes);
    const uint8_t* aux_buf = ws;
    const size_t kRepChunk = 5000u;
    const size_t bhead_bytes = align_up_64(static_cast<size_t>(pm.num_groups) * sizeof(uint16_t));
    uint16_t* bucket_head = start_array<uint16_t>(ws + aux_b_enc, pm.num_groups);
    uint16_t* next_r      = start_array<uint16_t>(ws + aux_b_enc + bhead_bytes, kRepChunk);

    const uint8_t* win_ptrs[224];
    const uint8_t* r_ptrs[224];
    uint32_t sg_batch[32];
    uint32_t b_rids[16];
    uint16_t b_idx[16];
    uint64_t b_masks[16][4];

    for (size_t rbase = 0u; rbase < repair_count; rbase += kRepChunk) {
        const size_t rcnt = (repair_count - rbase < kRepChunk) ? (repair_count - rbase) : kRepChunk;
        for (uint32_t g = 0u; g < pm.num_groups; ++g) bucket_head[g] = 0xFFFFu;

        for (size_t i0 = 0u; i0 < rcnt; i0 += 32u) {
            const uint32_t ch = static_cast<uint32_t>((rcnt - i0 < 32u) ? (rcnt - i0) : 32u);
            b32_sample_sg_batch(pm, keys, kt, repair_ids + rbase + i0, ch, sg_batch);
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t sg = sg_batch[j];
                const uint16_t local_ri = static_cast<uint16_t>(i0 + j);
                next_r[local_ri] = bucket_head[sg];
                bucket_head[sg] = local_ri;
            }
        }

        for (uint32_t sg = 0u; sg < pm.num_groups; ++sg) {
            uint16_t cur = bucket_head[sg];
            if (cur == 0xFFFFu) continue;

            // Pre-resolve the 104 or 224 contiguous window pointers ONCE for this bucket
            const uint32_t start_c = sg * 8u;
            for (uint32_t off_c = 0u; off_c < pm.b; ++off_c) {
                uint32_t col = start_c + off_c;
                if (col >= pm.n) col -= pm.n;
                win_ptrs[off_c] = b32_is_sys_coord(col, pm.k, pm.n)
                    ? src_ptrs[b32_sys_index_of_coord(col, pm.k, pm.n)]
                    : (aux_buf + static_cast<size_t>(b32_aux_index_of_coord(col, pm.k, pm.n)) * row_bytes);
            }

            while (cur != 0xFFFFu) {
                uint32_t bn = 0u;
                while (cur != 0xFFFFu && bn < 16u) {
                    b_idx[bn] = cur;
                    b_rids[bn] = repair_ids[rbase + cur];
                    ++bn;
                    cur = next_r[cur];
                }
                b32_sample_masks_batch(pm, keys, kt, b_rids, bn, b_masks);
                for (uint32_t j = 0u; j < bn; ++j) {
                    size_t deg = 0u;
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        uint64_t m = b_masks[j][wi];
                        const uint32_t wbase = wi * 64u;
                        while (m != 0u) {
                            const uint32_t bit = portable_ctz64(m);
                            m &= (m - 1u);
                            r_ptrs[deg++] = win_ptrs[wbase + bit];
                        }
                    }
                    kt.xor_many_rows(out_repairs[rbase + b_idx[j]], r_ptrs, deg, row_bytes, true);
                }
            }
        }
    }
}

int32_t b32_encode_impl(const Options& opts,
                        const uint8_t* const* src_ptrs,
                        const uint32_t* repair_ids,
                        uint8_t* const* out_repairs,
                        size_t repair_count,
                        void* workspace,
                        size_t workspace_bytes,
                        const void* caller_opts) noexcept {
    B32Params pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_b32_options(opts, kRoleEncoder, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    if (workspace == nullptr) return kStatusInvalidArgument;
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    if (!span_valid(workspace, workspace_bytes)) return kStatusInvalidArgument;
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(workspace, workspace_bytes, caller_opts, kV2OptionsSize)) {
            return kStatusInvalidArgument;
        }
    }

    size_t aux_b = 0u, stg_b = 0u, req_ws = 0u;
    if (!compute_b32_ws_bytes(pm, row_bytes, true, false, &aux_b, &stg_b, &req_ws)) {
        return kStatusInvalidSize;
    }
    if (workspace_bytes < req_ws) return kStatusWorkspaceTooSmall;

    if (src_ptrs == nullptr) return kStatusInvalidArgument;
    if (repair_count > 0u && (repair_ids == nullptr || out_repairs == nullptr)) {
        return kStatusInvalidArgument;
    }

    const size_t src_tbl_bytes = static_cast<size_t>(pm.k) * sizeof(const uint8_t*);
    if (!span_valid(src_ptrs, src_tbl_bytes) ||
        ranges_overlap(workspace, workspace_bytes, src_ptrs, src_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    size_t rid_bytes = 0u, out_tbl_bytes = 0u;
    if (repair_count > 0u) {
        if (!checked_mul_sz(repair_count, sizeof(uint32_t), &rid_bytes) ||
            !checked_mul_sz(repair_count, sizeof(uint8_t*), &out_tbl_bytes)) {
            return kStatusInvalidSize;
        }
        if (!span_valid(repair_ids, rid_bytes) || !span_valid(out_repairs, out_tbl_bytes) ||
            ranges_overlap(workspace, workspace_bytes, repair_ids, rid_bytes) ||
            ranges_overlap(workspace, workspace_bytes, out_repairs, out_tbl_bytes)) {
            return kStatusInvalidArgument;
        }
    }
    for (uint32_t i = 0u; i < pm.k; ++i) {
        if (src_ptrs[i] == nullptr || !span_valid(src_ptrs[i], row_bytes) ||
            ranges_overlap(workspace, workspace_bytes, src_ptrs[i], row_bytes)) {
            return kStatusInvalidArgument;
        }
    }
    for (size_t r = 0u; r < repair_count; ++r) {
        if (repair_ids[r] < pm.k) return kStatusInvalidArgument;
        if (out_repairs[r] == nullptr || !span_valid(out_repairs[r], row_bytes) ||
            ranges_overlap(workspace, workspace_bytes, out_repairs[r], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (ranges_overlap(out_repairs[r], row_bytes, src_ptrs, src_tbl_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, repair_ids, rid_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, out_repairs, out_tbl_bytes) ||
            (caller_opts != nullptr &&
             ranges_overlap(out_repairs[r], row_bytes, caller_opts, kV2OptionsSize))) {
            return kStatusInvalidArgument;
        }
    }
    if (repair_count == 0u) return kStatusOk;

    // Pairwise overlap check on out_repairs vs src_ptrs and among out_repairs
    {
        const size_t need_idx = (static_cast<size_t>(pm.k) + repair_count) * sizeof(uint16_t);
        if (repair_count <= 65535u && need_idx <= workspace_bytes) {
            uint16_t* s_idx = start_array<uint16_t>(workspace, static_cast<size_t>(pm.k) + repair_count);
            uint16_t* o_idx = s_idx + pm.k;
            for (uint32_t i = 0u; i < pm.k; ++i) s_idx[i] = static_cast<uint16_t>(i);
            for (size_t r = 0u; r < repair_count; ++r) o_idx[r] = static_cast<uint16_t>(r);
            heapsort_ptr_indices(s_idx, pm.k, src_ptrs);
            heapsort_ptr_indices(o_idx, repair_count, out_repairs);
            for (size_t r = 1u; r < repair_count; ++r) {
                if (reinterpret_cast<uintptr_t>(out_repairs[o_idx[r]]) <
                    reinterpret_cast<uintptr_t>(out_repairs[o_idx[r - 1u]]) + row_bytes) {
                    return kStatusInvalidArgument;
                }
            }
            size_t si = 0u, oi = 0u;
            while (si < pm.k && oi < repair_count) {
                const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src_ptrs[s_idx[si]]);
                const uintptr_t o_lo = reinterpret_cast<uintptr_t>(out_repairs[o_idx[oi]]);
                if (s_lo + row_bytes <= o_lo) ++si;
                else if (o_lo + row_bytes <= s_lo) ++oi;
                else return kStatusInvalidArgument;
            }
        } else {
            for (size_t r = 0u; r < repair_count; ++r) {
                for (size_t q = r + 1u; q < repair_count; ++q) {
                    if (ranges_overlap(out_repairs[r], row_bytes, out_repairs[q], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
                for (uint32_t i = 0u; i < pm.k; ++i) {
                    if (ranges_overlap(out_repairs[r], row_bytes, src_ptrs[i], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
            }
        }
    }

    B32Keys keys{};
    derive_b32_keys(opts, &keys);

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    const int32_t aux_rc = (pm.k == 1024u)
        ? b32_encode_solve_aux_1k(pm, keys, *kt, src_ptrs, row_bytes, ws)
        : b32_encode_solve_aux_4k(pm, keys, *kt, src_ptrs, row_bytes, ws);
    if (aux_rc != kStatusOk) return aux_rc;

    b32_encode_emit_repairs(pm, keys, *kt, src_ptrs, repair_ids, out_repairs, repair_count, row_bytes, ws);
    return kStatusOk;
}

inline uint8_t* b32_slot_ptr(uint32_t s_idx,
                             size_t pkt_count,
                             bool borrow,
                             uint8_t* const* pkt_slots,
                             uint8_t* staging_base,
                             size_t row_bytes,
                             uint8_t* aux_ptr) noexcept {
    if (s_idx < pkt_count) {
        return borrow ? pkt_slots[s_idx] : (staging_base + static_cast<size_t>(s_idx) * row_bytes);
    }
    return aux_ptr + static_cast<size_t>(s_idx - static_cast<uint32_t>(pkt_count)) * row_bytes;
}

V2_S5_NOINLINE int32_t b32_decode_b1(const B32Params& pm,
                                     const B32Keys& keys,
                                     const V2FountainKernelTable& kt,
                                     const uint32_t* pkt_ids,
                                     uint8_t* const* pkt_slots,
                                     size_t pkt_count,
                                     bool borrow,
                                     uint8_t* staging_base,
                                     size_t row_bytes,
                                     uint8_t* band_buf,
                                     uint8_t* col_slot13,
                                     uint8_t* is_reg_piv,
                                     uint8_t* sub_base,
                                     size_t sub_cap,
                                     uint16_t* cross_slots,
                                     size_t cross_slots_b,
                                     uint32_t* out_best_cut,
                                     uint32_t* out_w_cross) noexcept {
    const uint32_t k = pm.k;
    const uint32_t n = pm.n;
    const size_t k_plus_2 = static_cast<size_t>(k) + 2u;

    uint8_t* tmp = sub_base + cross_slots_b;
    const size_t diff_b  = align_up_64((static_cast<size_t>(pm.num_groups) + 1u) * sizeof(int16_t));
    const size_t bhead_b = align_up_64(static_cast<size_t>(pm.num_groups) * sizeof(uint16_t));
    const size_t next_b  = align_up_64(k_plus_2 * sizeof(uint16_t));
    if (cross_slots_b + diff_b + bhead_b + next_b > sub_cap) return kStatusWorkspaceTooSmall;

    int16_t*  diff        = start_array<int16_t>(tmp, static_cast<size_t>(pm.num_groups) + 1u);
    uint16_t* bucket_head = start_array<uint16_t>(tmp + diff_b, pm.num_groups);
    uint16_t* next_rep    = start_array<uint16_t>(tmp + diff_b + bhead_b, k_plus_2);
    std::memset(diff, 0, (static_cast<size_t>(pm.num_groups) + 1u) * sizeof(*diff));

    // Batch-sample repair start groups ONCE into workspace next_rep[m] (zero stack array!).
    {
        uint32_t rids_b[32];
        uint16_t slots_b[32];
        uint32_t sgs_b[32];
        uint32_t bn = 0u;
        auto flush_sg = [&]() noexcept {
            if (bn == 0u) return;
            b32_sample_sg_batch(pm, keys, kt, rids_b, bn, sgs_b);
            for (uint32_t j = 0u; j < bn; ++j) {
                const uint32_t sg = sgs_b[j];
                next_rep[slots_b[j]] = static_cast<uint16_t>(sg);
                uint32_t lo = sg + 1u;
                if (lo >= pm.num_groups) lo -= pm.num_groups;
                uint32_t hi = sg + pm.r - 1u;
                if (hi >= pm.num_groups) hi -= pm.num_groups;
                if (lo <= hi) {
                    diff[lo] = static_cast<int16_t>(diff[lo] + 1);
                    diff[hi + 1u] = static_cast<int16_t>(diff[hi + 1u] - 1);
                } else {
                    diff[lo] = static_cast<int16_t>(diff[lo] + 1);
                    diff[pm.num_groups] = static_cast<int16_t>(diff[pm.num_groups] - 1);
                    diff[0] = static_cast<int16_t>(diff[0] + 1);
                    diff[hi + 1u] = static_cast<int16_t>(diff[hi + 1u] - 1);
                }
            }
            bn = 0u;
        };
        for (size_t m = 0u; m < pkt_count; ++m) {
            if (pkt_ids[m] < k) continue;
            rids_b[bn] = pkt_ids[m];
            slots_b[bn] = static_cast<uint16_t>(m);
            if (++bn == 32u) flush_sg();
        }
        flush_sg();
    }

    uint32_t best_cut = 0u;
    int32_t cur_c = 0;
    int32_t best_w = static_cast<int32_t>(pkt_count) + 1;
    for (uint32_t cg = 0u; cg < pm.num_groups; ++cg) {
        cur_c += diff[cg];
        if (cur_c < best_w) {
            best_w = cur_c;
            best_cut = cg;
        }
    }
    if (static_cast<uint32_t>(best_w) > pm.w_max + 2u) return kStatusInternalError;

    const uint32_t cut_col = best_cut * 8u;
    auto rot_col = [&](uint32_t orig_c) noexcept -> uint32_t {
        return (orig_c >= cut_col) ? (orig_c - cut_col) : (orig_c + n - cut_col);
    };

    // Insert surviving systematic unit rows FIRST (unit pivot, NEVER modified!)
    const uint64_t unit_row[4] = {1u, 0u, 0u, 0u};
    for (size_t m = 0u; m < pkt_count; ++m) {
        if (pkt_ids[m] < k) {
            const uint32_t rc = rot_col(b32_coord_of_sys(pkt_ids[m], k, n));
            b32_band_write_row(band_buf, pm, rc, unit_row);
            is_reg_piv[rc >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (rc & 7u));
            set_slot13(col_slot13, rc, static_cast<uint16_t>(m));
        }
    }

    // Bucket-sort regular repairs by sg_rot (in-place read-then-overwrite of next_rep[m]); collect crossing slots
    uint32_t w_cross = 0u;
    for (uint32_t g = 0u; g < pm.num_groups; ++g) bucket_head[g] = 0xFFFFu;
    for (size_t m = 0u; m < pkt_count; ++m) {
        if (pkt_ids[m] < k) continue;
        const uint32_t sg = next_rep[m];
        const uint32_t sg_rot = (sg >= best_cut) ? (sg - best_cut) : (sg + pm.num_groups - best_cut);
        if (sg_rot + pm.r <= pm.num_groups) {
            next_rep[m] = bucket_head[sg_rot];
            bucket_head[sg_rot] = static_cast<uint16_t>(m);
        } else {
            cross_slots[w_cross++] = static_cast<uint16_t>(m);
        }
    }

    // Regular band elimination in increasing sg_rot order (batched SipHash + xor_many_rows!)
    uint64_t piv_w[4];
    uint32_t b_rids[16];
    uint16_t b_m[16];
    uint64_t b_masks[16][4];
    const uint8_t* piv_pays[224];
    for (uint32_t sg_rot = 0u; sg_rot < pm.num_groups; ++sg_rot) {
        uint16_t cur = bucket_head[sg_rot];
        while (cur != 0xFFFFu) {
            uint32_t bn = 0u;
            while (cur != 0xFFFFu && bn < 16u) {
                b_m[bn] = cur;
                b_rids[bn] = pkt_ids[cur];
                ++bn;
                cur = next_rep[cur];
            }
            b32_sample_masks_batch(pm, keys, kt, b_rids, bn, b_masks);
            for (uint32_t j = 0u; j < bn; ++j) {
                const uint16_t m = b_m[j];
                uint64_t cur_w[4] = {b_masks[j][0], b_masks[j][1], b_masks[j][2], b_masks[j][3]};
                uint32_t base_col = sg_rot * 8u;
                uint8_t* cur_pay = b32_slot_ptr(m, pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr);
                size_t npiv = 0u;
                bool is_dep = false;

                for (;;) {
                    const uint32_t tz = ctz_256(cur_w);
                    if (tz >= 256u) {
                        is_dep = true;
                        break;
                    }
                    shift_right_256(cur_w, tz);
                    base_col += tz;
                    if (((is_reg_piv[base_col >> 3u] >> (base_col & 7u)) & 1u) == 0u) {
                        b32_band_write_row(band_buf, pm, base_col, cur_w);
                        is_reg_piv[base_col >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (base_col & 7u));
                        set_slot13(col_slot13, base_col, m);
                        break;
                    }
                    b32_band_read_row(band_buf, pm, base_col, piv_w);
                    cur_w[0] ^= piv_w[0];
                    cur_w[1] ^= piv_w[1];
                    cur_w[2] ^= piv_w[2];
                    cur_w[3] ^= piv_w[3];
                    piv_pays[npiv++] = b32_slot_ptr(get_slot13(col_slot13, base_col),
                                                    pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr);
                }
                if (npiv > 0u) {
                    kt.xor_many_rows(cur_pay, piv_pays, npiv, row_bytes, false);
                }
                if (is_dep) {
                    bool nonzero = false;
                    for (size_t off = 0u; off < row_bytes; off += 64u) {
                        const size_t slen = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
                        if (slen == 64u) {
                            if (kt.or_reduce_64(cur_pay + off) != 0u) { nonzero = true; break; }
                        } else {
                            for (size_t bi = 0u; bi < slen; ++bi) {
                                if (cur_pay[off + bi] != 0u) { nonzero = true; break; }
                            }
                            if (nonzero) break;
                        }
                    }
                    if (nonzero) return kStatusInconsistentEquation;
                }
            }
        }
    }
    *out_best_cut = best_cut;
    *out_w_cross = w_cross;
    return kStatusOk;
}

V2_S5_NOINLINE int32_t b32_decode_b2a(const B32Params& pm,
                                      const B32Keys& keys,
                                      const V2FountainKernelTable& kt,
                                      const uint32_t* pkt_ids,
                                      uint8_t* const* pkt_slots,
                                      size_t pkt_count,
                                      bool borrow,
                                      uint8_t* staging_base,
                                      size_t row_bytes,
                                      const uint8_t* band_buf,
                                      uint8_t* col_slot13,
                                      const uint8_t* is_reg_piv,
                                      uint8_t* sub_base,
                                      size_t sub_cap,
                                      uint16_t* cross_slots,
                                      size_t cross_slots_b,
                                      uint32_t best_cut,
                                      uint32_t w_cross,
                                      uint32_t F_reg,
                                      uint32_t* out_rank_c,
                                      uint32_t* out_f_free,
                                      uint16_t final_free_cols[32],
                                      uint32_t** out_cross_y_masks,
                                      uint16_t** out_cross_piv_col) noexcept {
    const uint32_t n = pm.n;
    const size_t f_words = (static_cast<size_t>(F_reg) + 63u) / 64u;
    const size_t freg_cnt = (F_reg > 0u) ? static_cast<size_t>(F_reg) : size_t{1u};
    const size_t cmat_cnt = static_cast<size_t>(w_cross > 0u ? w_cross : 1u) *
                            (f_words > 0u ? f_words : 1u);
    const size_t freg_b = align_up_64(freg_cnt * sizeof(uint16_t));
    const size_t cmat_b = align_up_64(cmat_cnt * sizeof(uint64_t));
    const size_t cwin_b = align_up_64(static_cast<size_t>(pm.b) * sizeof(uint64_t));
    if (cross_slots_b + freg_b + cmat_b + cwin_b > sub_cap) return kStatusWorkspaceTooSmall;

    uint16_t* free_reg_cols = start_array<uint16_t>(sub_base + cross_slots_b, freg_cnt);
    uint64_t* cross_mat     = start_array<uint64_t>(sub_base + cross_slots_b + freg_b, cmat_cnt);
    uint64_t* cwin          = start_array<uint64_t>(sub_base + cross_slots_b + freg_b + cmat_b, pm.b);

    uint32_t fi_fill = 0u;
    for (uint32_t c = 0u; c < n; ++c) {
        if (((is_reg_piv[c >> 3u] >> (c & 7u)) & 1u) == 0u) {
            free_reg_cols[fi_fill++] = static_cast<uint16_t>(c);
        }
    }
    std::memset(cross_mat, 0, cmat_cnt * sizeof(*cross_mat));

    // Sweep crossing rows in chunks of 64 using division-free b-element sliding window cwin[b]!
    uint64_t piv_w[4];
    for (uint32_t c0 = 0u; c0 < w_cross; c0 += 64u) {
        const uint32_t cnt = (w_cross - c0 < 64u) ? (w_cross - c0) : 64u;
        uint32_t c_rids[64];
        uint32_t c_sg[64];
        uint32_t c_start[64];
        uint64_t c_mask[64][4];
        for (uint32_t j = 0u; j < cnt; ++j) c_rids[j] = pkt_ids[cross_slots[c0 + j]];
        b32_sample_repairs_batch(pm, keys, kt, c_rids, cnt, c_sg, c_mask);
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint32_t sg = c_sg[j];
            const uint32_t sg_rot = (sg >= best_cut) ? (sg - best_cut) : (sg + pm.num_groups - best_cut);
            c_start[j] = sg_rot * 8u;
        }
        std::memset(cwin, 0, static_cast<size_t>(pm.b) * sizeof(uint64_t));

        uint32_t cur_fi = 0u;
        uint32_t col_mod = 0u;
        for (uint32_t col = 0u; col < n; ++col) {
            uint64_t m64 = cwin[col_mod];
            cwin[col_mod] = 0u;
            if (col < pm.b || col + pm.b > n) {
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint32_t st = c_start[j];
                    uint32_t off_c = pm.b;
                    if (col >= st) {
                        off_c = col - st;
                    } else if (col + n < st + pm.b) {
                        off_c = col + n - st;
                    }
                    if (off_c < pm.b) {
                        if (((c_mask[j][off_c >> 6u] >> (off_c & 63u)) & 1u) != 0u) {
                            m64 ^= (uint64_t{1u} << j);
                        }
                    }
                }
            }
            if (((is_reg_piv[col >> 3u] >> (col & 7u)) & 1u) != 0u) {
                if (m64 != 0u) {
                    b32_band_read_row(band_buf, pm, col, piv_w);
                    piv_w[0] &= ~uint64_t{1u};
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        uint64_t pw = piv_w[wi];
                        const uint32_t wbase = col_mod + wi * 64u;
                        while (pw != 0u) {
                            const uint32_t bit = portable_ctz64(pw);
                            pw &= (pw - 1u);
                            uint32_t dmod = wbase + bit;
                            if (dmod >= pm.b) dmod -= pm.b;
                            cwin[dmod] ^= m64;
                        }
                    }
                    const uint8_t* piv_pay = b32_slot_ptr(get_slot13(col_slot13, col),
                                                          pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr);
                    uint64_t pm_bits = m64;
                    while (pm_bits != 0u) {
                        const uint32_t j = portable_ctz64(pm_bits);
                        pm_bits &= (pm_bits - 1u);
                        kt.xor_row(b32_slot_ptr(cross_slots[c0 + j], pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr),
                                   piv_pay, row_bytes);
                    }
                }
            } else {
                uint64_t fm = m64;
                while (fm != 0u) {
                    const uint32_t j = portable_ctz64(fm);
                    fm &= (fm - 1u);
                    cross_mat[static_cast<size_t>(c0 + j) * f_words + (cur_fi >> 6u)] |=
                        uint64_t{1u} << (cur_fi & 63u);
                }
                ++cur_fi;
            }
            if (++col_mod == pm.b) col_mod = 0u;
        }
    }

    // In-place RREF on cross_mat (w_cross x F_reg), simultaneously XORing crossing payloads!
    uint16_t piv_f_idx[256];
    uint8_t  is_f_piv[320];
    std::memset(is_f_piv, 0, sizeof(is_f_piv));
    uint32_t cur_r = 0u;
    for (uint32_t col = 0u; col < F_reg && cur_r < w_cross; ++col) {
        const uint32_t cw = col >> 6u;
        const uint64_t cb = uint64_t{1u} << (col & 63u);
        uint32_t found = w_cross;
        for (uint32_t r = cur_r; r < w_cross; ++r) {
            if ((cross_mat[static_cast<size_t>(r) * f_words + cw] & cb) != 0u) { found = r; break; }
        }
        if (found == w_cross) continue;
        if (found != cur_r) {
            uint64_t* ra = cross_mat + static_cast<size_t>(cur_r) * f_words;
            uint64_t* rb = cross_mat + static_cast<size_t>(found) * f_words;
            for (size_t w = 0u; w < f_words; ++w) {
                const uint64_t t = ra[w]; ra[w] = rb[w]; rb[w] = t;
            }
            const uint16_t ts = cross_slots[cur_r];
            cross_slots[cur_r] = cross_slots[found];
            cross_slots[found] = ts;
        }
        const uint64_t* pr = cross_mat + static_cast<size_t>(cur_r) * f_words;
        const uint8_t* ppay = b32_slot_ptr(cross_slots[cur_r], pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr);
        for (uint32_t r = 0u; r < w_cross; ++r) {
            if (r == cur_r) continue;
            uint64_t* rr = cross_mat + static_cast<size_t>(r) * f_words;
            if ((rr[cw] & cb) != 0u) {
                for (size_t w = 0u; w < f_words; ++w) rr[w] ^= pr[w];
                kt.xor_row(b32_slot_ptr(cross_slots[r], pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr),
                           ppay, row_bytes);
            }
        }
        piv_f_idx[cur_r] = static_cast<uint16_t>(col);
        is_f_piv[col] = 1u;
        ++cur_r;
    }
    const uint32_t rank_c = cur_r;
    const uint32_t f_free = F_reg - rank_c;
    if (f_free > 32u) return kStatusNeedMorePackets;

    // Verify any dependent crossing rows (r in rank_c .. w_cross - 1) have zero payload!
    for (uint32_t r = rank_c; r < w_cross; ++r) {
        const uint8_t* cp = b32_slot_ptr(cross_slots[r], pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr);
        for (size_t off = 0u; off < row_bytes; off += 64u) {
            const size_t slen = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
            if (slen == 64u) {
                if (kt.or_reduce_64(cp + off) != 0u) return kStatusInconsistentEquation;
            } else {
                for (size_t bi = 0u; bi < slen; ++bi) {
                    if (cp[off + bi] != 0u) return kStatusInconsistentEquation;
                }
            }
        }
    }

    uint16_t final_f_idx[32];
    uint32_t ff = 0u;
    for (uint32_t col = 0u; col < F_reg; ++col) {
        if (is_f_piv[col] == 0u) {
            final_f_idx[ff] = static_cast<uint16_t>(col);
            final_free_cols[ff] = free_reg_cols[col];
            ++ff;
        }
    }

    uint32_t tmp_y[256];
    uint16_t tmp_col[256];
    uint16_t tmp_slt[256];
    for (uint32_t r = 0u; r < rank_c; ++r) {
        const uint64_t* rr = cross_mat + static_cast<size_t>(r) * f_words;
        uint32_t ym = 0u;
        for (uint32_t fc = 0u; fc < f_free; ++fc) {
            const uint32_t fcol = final_f_idx[fc];
            if (((rr[fcol >> 6u] >> (fcol & 63u)) & 1u) != 0u) {
                ym |= uint32_t{1u} << fc;
            }
        }
        tmp_y[r] = ym;
        tmp_col[r] = free_reg_cols[piv_f_idx[r]];
        tmp_slt[r] = cross_slots[r];
        set_slot13(col_slot13, tmp_col[r], tmp_slt[r]);
    }

    uint32_t* cross_y_masks = start_array<uint32_t>(sub_base, rank_c > 0u ? rank_c : 1u);
    uint16_t* cross_piv_col = start_array<uint16_t>(
        sub_base + static_cast<size_t>(rank_c) * sizeof(uint32_t), rank_c > 0u ? rank_c : 1u);
    if (rank_c > 0u) {
        std::memcpy(cross_y_masks, tmp_y, static_cast<size_t>(rank_c) * sizeof(uint32_t));
        std::memcpy(cross_piv_col, tmp_col, static_cast<size_t>(rank_c) * sizeof(uint16_t));
    }
    *out_rank_c = rank_c;
    *out_f_free = f_free;
    *out_cross_y_masks = cross_y_masks;
    *out_cross_piv_col = cross_piv_col;
    return kStatusOk;
}

inline void b32_build_orig_ab(uint32_t n,
                              const uint8_t* is_reg_piv,
                              const uint64_t* dense_free_tag,
                              const uint16_t final_free_cols[32],
                              uint32_t f_free,
                              const uint16_t* cross_piv_col,
                              const uint32_t* cross_y_masks,
                              uint32_t rank_c,
                              uint64_t orig_A[32],
                              uint64_t orig_B[32]) noexcept {
    uint64_t final_tags[32] = {};
    uint32_t fi_scan = 0u;
    for (uint32_t col = 0u; col < n; ++col) {
        if (((is_reg_piv[col >> 3u] >> (col & 7u)) & 1u) != 0u) continue;
        const uint64_t tag = dense_free_tag[fi_scan++];
        bool is_final = false;
        for (uint32_t fc = 0u; fc < f_free; ++fc) {
            if (final_free_cols[fc] == col) {
                final_tags[fc] ^= tag;
                is_final = true;
                break;
            }
        }
        if (!is_final) {
            for (uint32_t r = 0u; r < rank_c; ++r) {
                if (cross_piv_col[r] == col) {
                    uint32_t ym = cross_y_masks[r];
                    while (ym != 0u) {
                        const uint32_t fc = portable_ctz64(ym);
                        ym &= (ym - 1u);
                        final_tags[fc] ^= tag;
                    }
                    break;
                }
            }
        }
    }
    for (uint32_t r = 0u; r < 32u; ++r) {
        uint64_t am = 0u, bm = 0u;
        for (uint32_t fc = 0u; fc < f_free; ++fc) {
            if (((final_tags[fc] >> r) & 1u) != 0u) am |= uint64_t{1u} << fc;
            if (((final_tags[fc] >> (32u + r)) & 1u) != 0u) bm |= uint64_t{1u} << fc;
        }
        orig_A[r] = am;
        orig_B[r] = bm;
    }
}

V2_S5_NOINLINE int32_t b32_decode_b2b_1k(const B32Params& pm,
                                         const B32Keys& keys,
                                         const V2FountainKernelTable& kt,
                                         uint8_t* const* pkt_slots,
                                         size_t pkt_count,
                                         bool borrow,
                                         uint8_t* staging_base,
                                         size_t row_bytes,
                                         const uint8_t* band_buf,
                                         const uint8_t* col_slot13,
                                         const uint8_t* is_reg_piv,
                                         uint32_t cut_col,
                                         uint32_t F_reg,
                                         uint32_t rank_c,
                                         uint32_t f_free,
                                         const uint16_t final_free_cols[32],
                                         const uint32_t* cross_y_masks,
                                         const uint16_t* cross_piv_col,
                                         uint8_t* aux_buf,
                                         uint8_t* extra_rhs,
                                         uint8_t* gf64_mat_raw) noexcept {
    const uint32_t n = pm.n;  // 1056
    uint64_t orig_A[32] = {};
    uint64_t orig_B[32] = {};
    uint64_t act_tags[1056];
    uint16_t act_slots[1056];
    uint32_t n_act = 0u;
    {
        const uint32_t cwin2_len = 2u * pm.b;
        const size_t cwin2_b = align_up_64(static_cast<size_t>(cwin2_len) * sizeof(uint64_t));
        uint64_t* cwin = start_array<uint64_t>(gf64_mat_raw, cwin2_len);
        uint64_t* dense_free_tag = start_array<uint64_t>(gf64_mat_raw + cwin2_b, F_reg > 0u ? F_reg : 1u);
        std::memset(cwin, 0, static_cast<size_t>(cwin2_len) * sizeof(uint64_t));

        uint64_t raw_tags[256];
        uint64_t piv_w[4];
        uint32_t cur_fi = 0u;
        uint32_t col_mod = 0u;
        for (uint32_t col0 = 0u; col0 < n; col0 += 256u) {
            const uint32_t ch = (n - col0 < 256u) ? (n - col0) : 256u;
            uint32_t orig0 = col0 + cut_col;
            if (orig0 >= n) orig0 -= n;
            const uint32_t first_part = (orig0 + ch <= n) ? ch : (n - orig0);
            b32_fill_dense_tags(keys, kt, orig0, first_part, raw_tags);
            if (first_part < ch) {
                b32_fill_dense_tags(keys, kt, 0u, ch - first_part, raw_tags + first_part);
            }
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t col = col0 + j;
                const uint64_t tag = cwin[col_mod] ^ raw_tags[j];
                cwin[col_mod] = 0u;
                if (((is_reg_piv[col >> 3u] >> (col & 7u)) & 1u) != 0u) {
                    if (tag != 0u) {
                        b32_band_read_row(band_buf, pm, col, piv_w);
                        piv_w[0] &= ~uint64_t{1u};
                        for (uint32_t wi = 0u; wi < 4u; ++wi) {
                            uint64_t pw = piv_w[wi];
                            const uint32_t wbase = col_mod + wi * 64u;
                            while (pw != 0u) {
                                const uint32_t bit = portable_ctz64(pw);
                                pw &= (pw - 1u);
                                cwin[wbase + bit] ^= tag;
                            }
                        }
                    }
                } else {
                    dense_free_tag[cur_fi++] = tag;
                }
                const uint16_t sl = get_slot13(col_slot13, col);
                if (tag != 0u && sl < pkt_count) {
                    act_tags[n_act] = tag;
                    act_slots[n_act] = sl;
                    ++n_act;
                }
                if (++col_mod == pm.b) {
                    std::memcpy(cwin, cwin + pm.b, static_cast<size_t>(pm.b) * sizeof(uint64_t));
                    std::memset(cwin + pm.b, 0, static_cast<size_t>(pm.b) * sizeof(uint64_t));
                    col_mod = 0u;
                }
            }
        }
        b32_build_orig_ab(n, is_reg_piv, dense_free_tag, final_free_cols, f_free,
                          cross_piv_col, cross_y_masks, rank_c, orig_A, orig_B);
    }

    PencilSchedule dec_pencil{};
    if (!compile_pencil_schedule(orig_A, orig_B, 32u, f_free, &dec_pencil)) {
        return kStatusNeedMorePackets;
    }
    PencilGfniPanels dec_panels{};
    const PencilGfniPanels* dec_pen_ptr = nullptr;
    if (row_bytes > 64u && f_free > 0u) {
        pack_pencil_gfni_panels(dec_pencil, orig_A, orig_B, &dec_panels);
        dec_pen_ptr = &dec_panels;
    }

    const uint8_t* ch_ptrs[256];
    for (size_t off = 0u; off < row_bytes; off += 64u) {
        const size_t slen = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
        uint8_t* rhs_a = (row_bytes == 64u) ? aux_buf : extra_rhs;
        uint8_t* rhs_b = start_array<uint8_t>(gf64_mat_raw, 2048u);
        if (n_act == 0u) {
            std::memset(rhs_a, 0, 2048u);
        } else {
            for (uint32_t i0 = 0u; i0 < n_act; i0 += 256u) {
                const uint32_t ch = (n_act - i0 < 256u) ? (n_act - i0) : 256u;
                for (uint32_t j = 0u; j < ch; ++j) {
                    ch_ptrs[j] = b32_slot_ptr(act_slots[i0 + j], pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr);
                }
                kt.b32_dense_accum_64(rhs_a, rhs_b, act_tags + i0, ch_ptrs, ch, off, slen,
                                      i0 == 0u, (i0 + ch) == n_act);
            }
        }
        uint8_t* out_x   = start_array<uint8_t>(gf64_mat_raw, 2048u);
        uint8_t* pen_scr = start_array<uint8_t>(gf64_mat_raw + 2048u, 6144u);
        if (!kt.execute_pencil_64_panels(&dec_pencil, dec_pen_ptr, orig_A, orig_B, rhs_a, out_x, pen_scr)) {
            return kStatusInconsistentEquation;
        }
        if (row_bytes == 64u) {
            if (f_free > 0u) {
                std::memcpy(aux_buf, out_x, static_cast<size_t>(f_free) * 64u);
            }
        } else {
            for (uint32_t fc = 0u; fc < f_free; ++fc) {
                std::memcpy(aux_buf + static_cast<size_t>(fc) * row_bytes + off,
                            out_x + static_cast<size_t>(fc) * 64u, slen);
            }
        }
    }
    return kStatusOk;
}

V2_S5_NOINLINE int32_t b32_decode_b2b_4k(const B32Params& pm,
                                         const B32Keys& keys,
                                         const V2FountainKernelTable& kt,
                                         uint8_t* const* pkt_slots,
                                         size_t pkt_count,
                                         bool borrow,
                                         uint8_t* staging_base,
                                         size_t row_bytes,
                                         const uint8_t* band_buf,
                                         const uint8_t* col_slot13,
                                         const uint8_t* is_reg_piv,
                                         uint32_t cut_col,
                                         uint32_t F_reg,
                                         uint32_t rank_c,
                                         uint32_t f_free,
                                         const uint16_t final_free_cols[32],
                                         const uint32_t* cross_y_masks,
                                         const uint16_t* cross_piv_col,
                                         uint8_t* aux_buf,
                                         uint8_t* extra_rhs,
                                         uint8_t* gf64_mat_raw) noexcept {
    // Bounded-stack streaming projection for K = 4096 (+0 B workspace RAM, < 20 KiB stack!).
    // Inside gf64_mat_raw (8,192 B):
    //   cwin[2*224] = [0..3584), dense_free_tag[<=256] = [3584..5632), rhs_b = [6144..8192) (disjoint!).
    const uint32_t n = pm.n;  // 4128
    const uint32_t cwin2_len = 2u * pm.b;
    const size_t cwin2_b = align_up_64(static_cast<size_t>(cwin2_len) * sizeof(uint64_t));
    const bool single_strip = (row_bytes <= 64u);

    uint64_t orig_A[32] = {};
    uint64_t orig_B[32] = {};
    uint64_t raw_tags[256];
    uint64_t ch_tags[256];
    const uint8_t* ch_ptrs[256];

    {
        uint64_t* cwin = start_array<uint64_t>(gf64_mat_raw, cwin2_len);
        uint64_t* dense_free_tag = start_array<uint64_t>(gf64_mat_raw + cwin2_b, F_reg > 0u ? F_reg : 1u);
        uint8_t* rhs_a = single_strip ? ((row_bytes == 64u) ? aux_buf : extra_rhs) : nullptr;
        uint8_t* rhs_b = single_strip ? start_array<uint8_t>(gf64_mat_raw + 6144u, 2048u) : nullptr;
        std::memset(cwin, 0, static_cast<size_t>(cwin2_len) * sizeof(uint64_t));

        uint64_t piv_w[4];
        uint32_t cur_fi = 0u;
        uint32_t col_mod = 0u;
        uint32_t ch_n = 0u;
        bool flushed_any = false;
        for (uint32_t col0 = 0u; col0 < n; col0 += 256u) {
            const uint32_t ch = (n - col0 < 256u) ? (n - col0) : 256u;
            uint32_t orig0 = col0 + cut_col;
            if (orig0 >= n) orig0 -= n;
            const uint32_t first_part = (orig0 + ch <= n) ? ch : (n - orig0);
            b32_fill_dense_tags(keys, kt, orig0, first_part, raw_tags);
            if (first_part < ch) {
                b32_fill_dense_tags(keys, kt, 0u, ch - first_part, raw_tags + first_part);
            }
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t col = col0 + j;
                const uint64_t tag = cwin[col_mod] ^ raw_tags[j];
                cwin[col_mod] = 0u;
                if (((is_reg_piv[col >> 3u] >> (col & 7u)) & 1u) != 0u) {
                    if (tag != 0u) {
                        b32_band_read_row(band_buf, pm, col, piv_w);
                        piv_w[0] &= ~uint64_t{1u};
                        for (uint32_t wi = 0u; wi < 4u; ++wi) {
                            uint64_t pw = piv_w[wi];
                            const uint32_t wbase = col_mod + wi * 64u;
                            while (pw != 0u) {
                                const uint32_t bit = portable_ctz64(pw);
                                pw &= (pw - 1u);
                                cwin[wbase + bit] ^= tag;
                            }
                        }
                    }
                } else {
                    dense_free_tag[cur_fi++] = tag;
                }
                if (single_strip && tag != 0u) {
                    const uint16_t sl = get_slot13(col_slot13, col);
                    if (sl < pkt_count) {
                        if (ch_n == 256u) {
                            kt.b32_dense_accum_64(rhs_a, rhs_b, ch_tags, ch_ptrs, 256u, 0u,
                                                  row_bytes, !flushed_any, false);
                            flushed_any = true;
                            ch_n = 0u;
                        }
                        ch_tags[ch_n] = tag;
                        ch_ptrs[ch_n] = b32_slot_ptr(sl, pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr);
                        ++ch_n;
                    }
                }
                if (++col_mod == pm.b) {
                    std::memcpy(cwin, cwin + pm.b, static_cast<size_t>(pm.b) * sizeof(uint64_t));
                    std::memset(cwin + pm.b, 0, static_cast<size_t>(pm.b) * sizeof(uint64_t));
                    col_mod = 0u;
                }
            }
        }
        if (single_strip) {
            if (ch_n > 0u) {
                kt.b32_dense_accum_64(rhs_a, rhs_b, ch_tags, ch_ptrs, ch_n, 0u,
                                      row_bytes, !flushed_any, true);
            } else {
                std::memset(rhs_a, 0, 2048u);
            }
        }
        b32_build_orig_ab(n, is_reg_piv, dense_free_tag, final_free_cols, f_free,
                          cross_piv_col, cross_y_masks, rank_c, orig_A, orig_B);
    }

    PencilSchedule dec_pencil{};
    if (!compile_pencil_schedule(orig_A, orig_B, 32u, f_free, &dec_pencil)) {
        return kStatusNeedMorePackets;
    }

    if (single_strip) {
        uint8_t* rhs_a   = (row_bytes == 64u) ? aux_buf : extra_rhs;
        uint8_t* out_x   = start_array<uint8_t>(gf64_mat_raw, 2048u);
        uint8_t* pen_scr = start_array<uint8_t>(gf64_mat_raw + 2048u, 6144u);
        if (!kt.execute_pencil_64_panels(&dec_pencil, nullptr, orig_A, orig_B, rhs_a, out_x, pen_scr)) {
            return kStatusInconsistentEquation;
        }
        if (row_bytes == 64u) {
            if (f_free > 0u) {
                std::memcpy(aux_buf, out_x, static_cast<size_t>(f_free) * 64u);
            }
        } else {
            for (uint32_t fc = 0u; fc < f_free; ++fc) {
                std::memcpy(aux_buf + static_cast<size_t>(fc) * row_bytes,
                            out_x + static_cast<size_t>(fc) * 64u, row_bytes);
            }
        }
        return kStatusOk;
    }

    PencilGfniPanels dec_panels{};
    const PencilGfniPanels* dec_pen_ptr = nullptr;
    if (f_free > 0u) {
        pack_pencil_gfni_panels(dec_pencil, orig_A, orig_B, &dec_panels);
        dec_pen_ptr = &dec_panels;
    }

    alignas(64) uint8_t stk_rhs[2][4096];
    for (size_t off0 = 0u; off0 < row_bytes; off0 += 192u) {
        uint32_t ns = 0u;
        size_t offs[3];
        size_t slens[3];
        uint8_t* ra_arr[3];
        uint8_t* rb_arr[3];
        for (uint32_t s = 0u; s < 3u && off0 + static_cast<size_t>(s) * 64u < row_bytes; ++s) {
            const size_t off = off0 + static_cast<size_t>(s) * 64u;
            offs[ns] = off;
            slens[ns] = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
            if (ns == 0u) {
                ra_arr[ns] = extra_rhs;
                rb_arr[ns] = start_array<uint8_t>(gf64_mat_raw, 2048u);
            } else {
                ra_arr[ns] = stk_rhs[ns - 1u];
                rb_arr[ns] = stk_rhs[ns - 1u] + 2048u;
            }
            ++ns;
        }

        // cwin sits at gf64_mat_raw + 2048 ([2048..5632), disjoint from rhs_b[0] at [0..2048)!)
        uint64_t* cwin = start_array<uint64_t>(gf64_mat_raw + 2048u, cwin2_len);
        std::memset(cwin, 0, static_cast<size_t>(cwin2_len) * sizeof(uint64_t));

        uint64_t piv_w[4];
        uint32_t col_mod = 0u;
        uint32_t ch_n = 0u;
        bool flushed_any = false;
        for (uint32_t col0 = 0u; col0 < n; col0 += 256u) {
            const uint32_t ch = (n - col0 < 256u) ? (n - col0) : 256u;
            uint32_t orig0 = col0 + cut_col;
            if (orig0 >= n) orig0 -= n;
            const uint32_t first_part = (orig0 + ch <= n) ? ch : (n - orig0);
            b32_fill_dense_tags(keys, kt, orig0, first_part, raw_tags);
            if (first_part < ch) {
                b32_fill_dense_tags(keys, kt, 0u, ch - first_part, raw_tags + first_part);
            }
            for (uint32_t j = 0u; j < ch; ++j) {
                const uint32_t col = col0 + j;
                const uint64_t tag = cwin[col_mod] ^ raw_tags[j];
                cwin[col_mod] = 0u;
                if (tag != 0u) {
                    if (((is_reg_piv[col >> 3u] >> (col & 7u)) & 1u) != 0u) {
                        b32_band_read_row(band_buf, pm, col, piv_w);
                        piv_w[0] &= ~uint64_t{1u};
                        for (uint32_t wi = 0u; wi < 4u; ++wi) {
                            uint64_t pw = piv_w[wi];
                            const uint32_t wbase = col_mod + wi * 64u;
                            while (pw != 0u) {
                                const uint32_t bit = portable_ctz64(pw);
                                pw &= (pw - 1u);
                                cwin[wbase + bit] ^= tag;
                            }
                        }
                    }
                    const uint16_t sl = get_slot13(col_slot13, col);
                    if (sl < pkt_count) {
                        if (ch_n == 256u) {
                            for (uint32_t s = 0u; s < ns; ++s) {
                                kt.b32_dense_accum_64(ra_arr[s], rb_arr[s], ch_tags, ch_ptrs, 256u,
                                                      offs[s], slens[s], !flushed_any, false);
                            }
                            flushed_any = true;
                            ch_n = 0u;
                        }
                        ch_tags[ch_n] = tag;
                        ch_ptrs[ch_n] = b32_slot_ptr(sl, pkt_count, borrow, pkt_slots, staging_base, row_bytes, nullptr);
                        ++ch_n;
                    }
                }
                if (++col_mod == pm.b) {
                    std::memcpy(cwin, cwin + pm.b, static_cast<size_t>(pm.b) * sizeof(uint64_t));
                    std::memset(cwin + pm.b, 0, static_cast<size_t>(pm.b) * sizeof(uint64_t));
                    col_mod = 0u;
                }
            }
        }
        if (ch_n > 0u) {
            for (uint32_t s = 0u; s < ns; ++s) {
                kt.b32_dense_accum_64(ra_arr[s], rb_arr[s], ch_tags, ch_ptrs, ch_n,
                                      offs[s], slens[s], !flushed_any, true);
            }
        } else {
            for (uint32_t s = 0u; s < ns; ++s) {
                std::memset(ra_arr[s], 0, 2048u);
            }
        }

        uint8_t* out_x   = start_array<uint8_t>(gf64_mat_raw, 2048u);
        uint8_t* pen_scr = start_array<uint8_t>(gf64_mat_raw + 2048u, 6144u);
        for (uint32_t s = 0u; s < ns; ++s) {
            if (!kt.execute_pencil_64_panels(&dec_pencil, dec_pen_ptr, orig_A, orig_B,
                                             ra_arr[s], out_x, pen_scr)) {
                return kStatusInconsistentEquation;
            }
            for (uint32_t fc = 0u; fc < f_free; ++fc) {
                std::memcpy(aux_buf + static_cast<size_t>(fc) * row_bytes + offs[s],
                            out_x + static_cast<size_t>(fc) * 64u, slens[s]);
            }
        }
    }
    return kStatusOk;
}

V2_S5_NOINLINE void b32_decode_backsub(const B32Params& pm,
                                       const V2FountainKernelTable& kt,
                                       uint8_t* const* pkt_slots,
                                       size_t pkt_count,
                                       bool borrow,
                                       uint8_t* staging_base,
                                       size_t row_bytes,
                                       const uint8_t* band_buf,
                                       const uint8_t* col_slot13,
                                       const uint8_t* is_reg_piv,
                                       uint32_t rank_c,
                                       const uint32_t* cross_y_masks,
                                       const uint16_t* cross_piv_col,
                                       uint8_t* aux_buf) noexcept {
    const uint8_t* x_ptrs[32];
    for (uint32_t r = 0u; r < rank_c; ++r) {
        uint32_t ym = cross_y_masks[r];
        if (ym == 0u) continue;
        size_t cnt = 0u;
        while (ym != 0u) {
            const uint32_t fc = portable_ctz64(ym);
            ym &= (ym - 1u);
            x_ptrs[cnt++] = aux_buf + static_cast<size_t>(fc) * row_bytes;
        }
        uint8_t* dst = b32_slot_ptr(get_slot13(col_slot13, cross_piv_col[r]),
                                    pkt_count, borrow, pkt_slots, staging_base, row_bytes, aux_buf);
        kt.xor_many_rows(dst, x_ptrs, cnt, row_bytes, false);
    }

    uint64_t piv_w[4];
    const uint8_t* b_ptrs[224];
    for (uint32_t col_rev = pm.n; col_rev > 0u; --col_rev) {
        const uint32_t col = col_rev - 1u;
        if (((is_reg_piv[col >> 3u] >> (col & 7u)) & 1u) == 0u) continue;
        b32_band_read_row(band_buf, pm, col, piv_w);
        piv_w[0] &= ~uint64_t{1u};
        if ((piv_w[0] | piv_w[1] | piv_w[2] | piv_w[3]) == 0u) continue;
        size_t cnt = 0u;
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            uint64_t pw = piv_w[wi];
            const uint32_t wbase = col + wi * 64u;
            while (pw != 0u) {
                const uint32_t bit = portable_ctz64(pw);
                pw &= (pw - 1u);
                b_ptrs[cnt++] = b32_slot_ptr(get_slot13(col_slot13, wbase + bit),
                                             pkt_count, borrow, pkt_slots, staging_base, row_bytes, aux_buf);
            }
        }
        uint8_t* dst = b32_slot_ptr(get_slot13(col_slot13, col),
                                    pkt_count, borrow, pkt_slots, staging_base, row_bytes, aux_buf);
        kt.xor_many_rows(dst, b_ptrs, cnt, row_bytes, false);
    }
}

int32_t b32_decode_impl(const Options& opts,
                        const uint32_t* pkt_ids,
                        uint8_t* const* pkt_slots,
                        size_t pkt_count,
                        uint8_t* const* out_sources,
                        void* workspace,
                        size_t workspace_bytes,
                        const void* caller_opts) noexcept {
    B32Params pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_b32_options(opts, kRoleDecoder, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    const bool borrow = is_borrowing_mode(opts);
    const uint32_t k = pm.k;
    const uint32_t n = pm.n;
    const size_t k_plus_2 = static_cast<size_t>(k) + 2u;

    if (workspace == nullptr) return kStatusInvalidArgument;
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    if (!span_valid(workspace, workspace_bytes)) return kStatusInvalidArgument;
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(workspace, workspace_bytes, caller_opts, kV2OptionsSize)) {
            return kStatusInvalidArgument;
        }
    }

    size_t aux_b = 0u, stg_b = 0u, req_ws = 0u;
    if (!compute_b32_ws_bytes(pm, row_bytes, false, !borrow, &aux_b, &stg_b, &req_ws)) {
        return kStatusInvalidSize;
    }
    if (workspace_bytes < req_ws) return kStatusWorkspaceTooSmall;

    if (pkt_count < k) return kStatusNeedMorePackets;
    if (pkt_count > k_plus_2) return kStatusInvalidArgument;
    if (pkt_ids == nullptr || pkt_slots == nullptr || out_sources == nullptr) {
        return kStatusInvalidArgument;
    }

    const size_t num_slots = pkt_count;
    const size_t pid_bytes = pkt_count * sizeof(uint32_t);
    const size_t pslot_tbl_bytes = num_slots * sizeof(uint8_t*);
    const size_t osrc_tbl_bytes = static_cast<size_t>(k) * sizeof(uint8_t*);
    if (!span_valid(pkt_ids, pid_bytes) || !span_valid(pkt_slots, pslot_tbl_bytes) ||
        !span_valid(out_sources, osrc_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    if (ranges_overlap(workspace, workspace_bytes, pkt_ids, pid_bytes) ||
        ranges_overlap(workspace, workspace_bytes, pkt_slots, pslot_tbl_bytes) ||
        ranges_overlap(workspace, workspace_bytes, out_sources, osrc_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    if (caller_opts != nullptr) {
        if (ranges_overlap(caller_opts, kV2OptionsSize, pkt_ids, pid_bytes) ||
            ranges_overlap(caller_opts, kV2OptionsSize, pkt_slots, pslot_tbl_bytes) ||
            ranges_overlap(caller_opts, kV2OptionsSize, out_sources, osrc_tbl_bytes)) {
            return kStatusInvalidArgument;
        }
    }
    for (size_t m = 0u; m < num_slots; ++m) {
        if (pkt_slots[m] == nullptr || !span_valid(pkt_slots[m], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow && !is_aligned_64(pkt_slots[m])) {
            return kStatusBadAlignment;
        }
        if (ranges_overlap(workspace, workspace_bytes, pkt_slots[m], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow) {
            if (ranges_overlap(pkt_slots[m], row_bytes, pkt_ids, pid_bytes) ||
                ranges_overlap(pkt_slots[m], row_bytes, pkt_slots, pslot_tbl_bytes) ||
                ranges_overlap(pkt_slots[m], row_bytes, out_sources, osrc_tbl_bytes) ||
                (caller_opts != nullptr &&
                 ranges_overlap(pkt_slots[m], row_bytes, caller_opts, kV2OptionsSize))) {
                return kStatusInvalidArgument;
            }
        }
    }
    for (size_t i = 0u; i < k; ++i) {
        if (out_sources[i] == nullptr || !span_valid(out_sources[i], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow && !is_aligned_64(out_sources[i])) {
            return kStatusBadAlignment;
        }
        if (ranges_overlap(workspace, workspace_bytes, out_sources[i], row_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, pkt_ids, pid_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, pkt_slots, pslot_tbl_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, out_sources, osrc_tbl_bytes) ||
            (caller_opts != nullptr &&
             ranges_overlap(out_sources[i], row_bytes, caller_opts, kV2OptionsSize))) {
            return kStatusInvalidArgument;
        }
    }

    uint8_t sys_pres[512];
    const size_t pres_bytes = (static_cast<size_t>(k) + 7u) / 8u;
    std::memset(sys_pres, 0, pres_bytes);
    uint32_t num_surv_sys = 0u;
    for (size_t m = 0u; m < pkt_count; ++m) {
        const uint32_t pid = pkt_ids[m];
        if (pid < k) {
            if (((sys_pres[pid >> 3u] >> (pid & 7u)) & 1u) != 0u) {
                return kStatusDuplicatePacket;
            }
            sys_pres[pid >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (pid & 7u));
            ++num_surv_sys;
        }
    }

    uint8_t* ws_base = static_cast<uint8_t*>(workspace);
    const size_t arena_cap = workspace_bytes - stg_b;
    uint8_t* staging_base = ws_base + arena_cap;

    // 1. Pointer-overlap & duplicate packet ID preflight (uses ws_base[0..~24KiB] before band!)
    {
        uint16_t* s_idx = start_array<uint16_t>(ws_base, num_slots + k);
        uint16_t* o_idx = s_idx + num_slots;
        bool id_inc = true;
        for (size_t m = 0u; m < pkt_count; ++m) {
            s_idx[m] = static_cast<uint16_t>(m);
            if (m > 0u && pkt_ids[m] <= pkt_ids[m - 1u]) id_inc = false;
        }
        if (!id_inc) {
            heapsort_u32_indices(s_idx, pkt_count, pkt_ids);
            for (size_t m = 1u; m < pkt_count; ++m) {
                if (pkt_ids[s_idx[m]] == pkt_ids[s_idx[m - 1u]]) return kStatusDuplicatePacket;
            }
        }
        bool s_sorted = true;
        for (size_t m = 0u; m < num_slots; ++m) {
            s_idx[m] = static_cast<uint16_t>(m);
            if (m > 0u) {
                const uintptr_t cur_lo = reinterpret_cast<uintptr_t>(pkt_slots[m]);
                const uintptr_t prev_lo = reinterpret_cast<uintptr_t>(pkt_slots[m - 1u]);
                if (borrow ? (cur_lo < prev_lo + row_bytes) : (cur_lo < prev_lo)) s_sorted = false;
            }
        }
        if (!s_sorted) {
            heapsort_ptr_indices(s_idx, num_slots, pkt_slots);
            if (borrow) {
                for (size_t m = 1u; m < num_slots; ++m) {
                    if (reinterpret_cast<uintptr_t>(pkt_slots[s_idx[m]]) <
                        reinterpret_cast<uintptr_t>(pkt_slots[s_idx[m - 1u]]) + row_bytes) {
                        return kStatusInvalidArgument;
                    }
                }
            }
        }
        bool o_sorted = true;
        for (size_t i = 0u; i < k; ++i) {
            o_idx[i] = static_cast<uint16_t>(i);
            if (i > 0u && reinterpret_cast<uintptr_t>(out_sources[i]) <
                          reinterpret_cast<uintptr_t>(out_sources[i - 1u]) + row_bytes) {
                o_sorted = false;
            }
        }
        if (!o_sorted) {
            heapsort_ptr_indices(o_idx, k, out_sources);
            for (size_t i = 1u; i < k; ++i) {
                if (reinterpret_cast<uintptr_t>(out_sources[o_idx[i]]) <
                    reinterpret_cast<uintptr_t>(out_sources[o_idx[i - 1u]]) + row_bytes) {
                    return kStatusInvalidArgument;
                }
            }
        }
        size_t si = 0u, oi = 0u;
        while (si < num_slots && oi < k) {
            const uintptr_t s_lo = reinterpret_cast<uintptr_t>(pkt_slots[s_idx[si]]);
            const uintptr_t o_lo = reinterpret_cast<uintptr_t>(out_sources[o_idx[oi]]);
            if (s_lo + row_bytes <= o_lo) ++si;
            else if (o_lo + row_bytes <= s_lo) ++oi;
            else {
                if (!borrow || s_lo != o_lo) return kStatusInvalidArgument;
                const uint32_t slot_m = s_idx[si];
                const uint32_t out_i = o_idx[oi];
                const bool slot_is_surv_sys = (pkt_ids[slot_m] < k);
                const bool out_is_surv_sys = ((sys_pres[out_i >> 3u] >> (out_i & 7u)) & 1u) != 0u;
                if (slot_is_surv_sys) {
                    if (pkt_ids[slot_m] != out_i) return kStatusInvalidArgument;
                } else {
                    if (out_is_surv_sys) return kStatusInvalidArgument;
                }
                ++si;
                ++oi;
            }
        }
    }

    auto slot_ptr = [&](uint32_t s_idx, uint8_t* aux_ptr) noexcept -> uint8_t* {
        return b32_slot_ptr(s_idx, pkt_count, borrow, pkt_slots, staging_base, row_bytes, aux_ptr);
    };

    if (!borrow) {
        for (size_t m = 0u; m < pkt_count; ++m) {
            std::memcpy(staging_base + m * row_bytes, pkt_slots[m], row_bytes);
        }
    }

    // Zero-loss fast path if ALL K systematics arrived and NO extra repairs need checking
    if (num_surv_sys == k && pkt_count == k) {
        for (size_t m = 0u; m < pkt_count; ++m) {
            const uint32_t sid = pkt_ids[m];
            if (out_sources[sid] != pkt_slots[m]) {
                std::memcpy(out_sources[sid], pkt_slots[m], row_bytes);
            }
        }
        return kStatusOk;
    }

    B32Keys keys{};
    derive_b32_keys(opts, &keys);

    // Persistent fixed arena prefix: band + slot13 + is_reg_piv
    const size_t band_b    = align_up_64(b32_band_total_bytes(pm));
    const size_t slot13_b  = align_up_64((static_cast<size_t>(n) * 13u + 7u) / 8u + 2u);
    const size_t reg_bmp_b = align_up_64((static_cast<size_t>(n) + 7u) / 8u);
    uint8_t* band_buf      = start_array<uint8_t>(ws_base, band_b);
    uint8_t* col_slot13    = start_array<uint8_t>(ws_base + band_b, slot13_b);
    uint8_t* is_reg_piv    = start_array<uint8_t>(ws_base + band_b + slot13_b, reg_bmp_b);
    uint8_t* sub_base      = ws_base + band_b + slot13_b + reg_bmp_b;
    const size_t sub_cap   = arena_cap - (band_b + slot13_b + reg_bmp_b);

    std::memset(band_buf, 0, band_b);
    std::memset(col_slot13, 0xFF, slot13_b);
    std::memset(is_reg_piv, 0, reg_bmp_b);

    // Sub-phase B1: Optimal Circular Cut + Regular Band Elimination
    uint32_t best_cut = 0u;
    uint32_t w_cross = 0u;
    const size_t cross_slots_b = align_up_64((static_cast<size_t>(pm.w_max) + 4u) * sizeof(uint16_t));
    uint16_t* cross_slots = start_array<uint16_t>(sub_base, static_cast<size_t>(pm.w_max) + 4u);
    const int32_t b1_rc = b32_decode_b1(
        pm, keys, *kt, pkt_ids, pkt_slots, pkt_count, borrow, staging_base, row_bytes,
        band_buf, col_slot13, is_reg_piv, sub_base, sub_cap, cross_slots, cross_slots_b,
        &best_cut, &w_cross);
    if (b1_rc != kStatusOk) return b1_rc;

    const uint32_t cut_col = best_cut * 8u;

    uint32_t F_reg = 0u;
    for (uint32_t c = 0u; c < n; ++c) {
        if (((is_reg_piv[c >> 3u] >> (c & 7u)) & 1u) == 0u) ++F_reg;
    }
    const uint32_t f_max_cap = pm.w_max + 42u;
    if (F_reg > f_max_cap) return kStatusNeedMorePackets;

    // Sub-phase B2a: Sliding-Window Crossing Sweep + In-Place RREF
    uint32_t rank_c = 0u;
    uint32_t f_free = 0u;
    uint16_t final_free_cols[32];
    const size_t cross_meta_b = align_up_64((static_cast<size_t>(pm.w_max) + 4u) * sizeof(uint32_t) +
                                            (static_cast<size_t>(pm.w_max) + 4u) * sizeof(uint16_t));
    uint32_t* cross_y_masks = nullptr;
    uint16_t* cross_piv_col = nullptr;
    const int32_t b2a_rc = b32_decode_b2a(
        pm, keys, *kt, pkt_ids, pkt_slots, pkt_count, borrow, staging_base, row_bytes,
        band_buf, col_slot13, is_reg_piv, sub_base, sub_cap, cross_slots, cross_slots_b,
        best_cut, w_cross, F_reg, &rank_c, &f_free, final_free_cols,
        &cross_y_masks, &cross_piv_col);
    if (b2a_rc != kStatusOk) return b2a_rc;

    for (uint32_t fc = 0u; fc < f_free; ++fc) {
        set_slot13(col_slot13, final_free_cols[fc], static_cast<uint16_t>(pkt_count + fc));
    }

    // Sub-phase B2b: Dense Projection + Compiled Krylov Pencil Solve
    const size_t aux_buf_b = align_up_64(size_t{32u} * row_bytes);
    const size_t extra_rhs_b = (row_bytes != 64u) ? size_t{2048u} : size_t{0u};
    if (cross_meta_b + aux_buf_b + extra_rhs_b + size_t{8192u} > sub_cap) {
        return kStatusWorkspaceTooSmall;
    }
    uint8_t* aux_buf      = sub_base + cross_meta_b;
    uint8_t* extra_rhs    = aux_buf + aux_buf_b;
    uint8_t* gf64_mat_raw = extra_rhs + extra_rhs_b;

    const int32_t b2b_rc = (pm.k == 1024u)
        ? b32_decode_b2b_1k(pm, keys, *kt, pkt_slots, pkt_count, borrow, staging_base, row_bytes,
                            band_buf, col_slot13, is_reg_piv, cut_col, F_reg, rank_c, f_free,
                            final_free_cols, cross_y_masks, cross_piv_col,
                            aux_buf, extra_rhs, gf64_mat_raw)
        : b32_decode_b2b_4k(pm, keys, *kt, pkt_slots, pkt_count, borrow, staging_base, row_bytes,
                            band_buf, col_slot13, is_reg_piv, cut_col, F_reg, rank_c, f_free,
                            final_free_cols, cross_y_masks, cross_piv_col,
                            aux_buf, extra_rhs, gf64_mat_raw);
    if (b2b_rc != kStatusOk) return b2b_rc;

    // Step B5: Back-substitute crossing pivots + backward regular band substitution!
    b32_decode_backsub(pm, *kt, pkt_slots, pkt_count, borrow, staging_base, row_bytes,
                       band_buf, col_slot13, is_reg_piv, rank_c, cross_y_masks, cross_piv_col, aux_buf);

    // ------------------------------------------------------------------------
    // Step B6: Cycle-Safe Publication into out_sources[0..K-1]!
    // (In borrowing mode, out_sources[sid] may alias ANY repair slot in pkt_slots!)
    // ------------------------------------------------------------------------
    if (!borrow) {
        for (uint32_t sid = 0u; sid < k; ++sid) {
            const uint32_t orig_c = b32_coord_of_sys(sid, k, n);
            const uint32_t rc = (orig_c >= cut_col) ? (orig_c - cut_col) : (orig_c + n - cut_col);
            const uint8_t* src = slot_ptr(get_slot13(col_slot13, rc), aux_buf);
            std::memcpy(out_sources[sid], src, row_bytes);
        }
        return kStatusOk;
    }

    // Borrowing mode publication:
    // Reuse gf64_mat (8,192 B) + band_buf (12+ KiB — ALL DONE with band!) for O(K) cycle-safe mapping!
    // band_buf has >= 12,576 B (K=1024) / >= 110,528 B (K=4096) completely free now!
    // Store dst_for_slot[num_slots] (u16) and sid_done[(k+7)/8] inside band_buf!
    const size_t s2s_b  = (pkt_count + 32u) * sizeof(uint16_t);
    const size_t sds_b  = static_cast<size_t>(k) * sizeof(uint16_t);
    const size_t done_b = align_up_64((static_cast<size_t>(k) + 7u) / 8u);
    uint16_t* slot_to_sid  = start_array<uint16_t>(band_buf, pkt_count + 32u);  // [pkt_count + 32]
    uint16_t* sid_dst_slot = start_array<uint16_t>(band_buf + s2s_b, k);        // [k]: pkt_slots idx if aliased, else 0xFFFF
    uint8_t*  sid_done     = start_array<uint8_t>(band_buf + s2s_b + sds_b, done_b);
    for (size_t s = 0u; s < pkt_count + 32u; ++s) slot_to_sid[s] = 0xFFFFu;
    for (uint32_t sid = 0u; sid < k; ++sid) {
        const uint32_t orig_c = b32_coord_of_sys(sid, k, n);
        const uint32_t rc = (orig_c >= cut_col) ? (orig_c - cut_col) : (orig_c + n - cut_col);
        const uint16_t sl = get_slot13(col_slot13, rc);
        slot_to_sid[sl] = static_cast<uint16_t>(sid);
        sid_dst_slot[sid] = 0xFFFFu;
    }
    std::memset(sid_done, 0, (static_cast<size_t>(k) + 7u) / 8u);

    // Find any out_sources[sid] that aliases pkt_slots[m] using sorted index merge (inside band_buf!)
    {
        uint16_t* s_idx = start_array<uint16_t>(band_buf + s2s_b + sds_b + done_b, pkt_count + k);
        uint16_t* o_idx = s_idx + pkt_count;
        for (size_t m = 0u; m < pkt_count; ++m) s_idx[m] = static_cast<uint16_t>(m);
        for (uint32_t i = 0u; i < k; ++i) o_idx[i] = static_cast<uint16_t>(i);
        heapsort_ptr_indices(s_idx, pkt_count, pkt_slots);
        heapsort_ptr_indices(o_idx, k, out_sources);
        size_t si = 0u, oi = 0u;
        while (si < pkt_count && oi < k) {
            const uintptr_t s_lo = reinterpret_cast<uintptr_t>(pkt_slots[s_idx[si]]);
            const uintptr_t o_lo = reinterpret_cast<uintptr_t>(out_sources[o_idx[oi]]);
            if (s_lo < o_lo) ++si;
            else if (o_lo < s_lo) ++oi;
            else {
                sid_dst_slot[o_idx[oi]] = s_idx[si];
                ++si;
                ++oi;
            }
        }
    }

    // 1. Copy all disjoint out_sources[sid] FIRST (never clobbers any pkt_slots!)
    for (uint32_t sid = 0u; sid < k; ++sid) {
        if (sid_dst_slot[sid] == 0xFFFFu) {
            const uint32_t orig_c = b32_coord_of_sys(sid, k, n);
            const uint32_t rc = (orig_c >= cut_col) ? (orig_c - cut_col) : (orig_c + n - cut_col);
            const uint16_t src_sl = get_slot13(col_slot13, rc);
            std::memcpy(out_sources[sid], slot_ptr(src_sl, aux_buf), row_bytes);
            slot_to_sid[src_sl] = 0xFFFFu;  // source slot no longer needed!
            sid_done[sid >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (sid & 7u));
        }
    }

    // 2. Iteratively copy any aliased sid whose target slot is currently unoccupied (chains/trees)
    bool progress = true;
    while (progress) {
        progress = false;
        for (uint32_t sid = 0u; sid < k; ++sid) {
            if (((sid_done[sid >> 3u] >> (sid & 7u)) & 1u) != 0u) continue;
            const uint16_t dst_sl = sid_dst_slot[sid];
            const uint32_t orig_c = b32_coord_of_sys(sid, k, n);
            const uint32_t rc = (orig_c >= cut_col) ? (orig_c - cut_col) : (orig_c + n - cut_col);
            const uint16_t src_sl = get_slot13(col_slot13, rc);
            if (dst_sl == src_sl) {
                slot_to_sid[src_sl] = 0xFFFFu;
                sid_done[sid >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (sid & 7u));
                progress = true;
            } else if (slot_to_sid[dst_sl] == 0xFFFFu) {
                std::memcpy(pkt_slots[dst_sl], slot_ptr(src_sl, aux_buf), row_bytes);
                slot_to_sid[src_sl] = 0xFFFFu;
                sid_done[sid >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (sid & 7u));
                progress = true;
            }
        }
    }

    // 3. Remaining undone sids form disjoint pure cycles among pkt_slots: rotate in 64 B chunks!
    alignas(64) uint8_t cyc_tmp[64];
    for (uint32_t sid0 = 0u; sid0 < k; ++sid0) {
        if (((sid_done[sid0 >> 3u] >> (sid0 & 7u)) & 1u) != 0u) continue;
        // Walk cycle: cur_sid needs to move from src_sl -> dst_sl (where dst_sl holds next_sid!)
        for (size_t off = 0u; off < row_bytes; off += 64u) {
            const size_t slen = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
            const uint32_t orig0 = b32_coord_of_sys(sid0, k, n);
            const uint32_t rc0 = (orig0 >= cut_col) ? (orig0 - cut_col) : (orig0 + n - cut_col);
            const uint16_t start_sl = get_slot13(col_slot13, rc0);
            std::memcpy(cyc_tmp, pkt_slots[start_sl] + off, slen);

            uint16_t hole_sl = start_sl;
            for (;;) {
                // Find sid whose dst_sl == hole_sl!
                // Wait: in a pure cycle, EVERY undone slot has in-degree 1 & out-degree 1:
                // Traverse backward via slot_to_sid! Even simpler: reverse-copy!
                // Hold value at start_sl in cyc_tmp; walk forward: next_sid = slot_to_sid[dst_sl],
                // swap cyc_tmp with pkt_slots[dst_sl]!
                uint32_t cur_sid = slot_to_sid[hole_sl];
                const uint16_t next_sl = sid_dst_slot[cur_sid];
                if (next_sl == start_sl) {
                    std::memcpy(pkt_slots[start_sl] + off, cyc_tmp, slen);
                    break;
                }
                alignas(64) uint8_t nxt_buf[64];
                std::memcpy(nxt_buf, pkt_slots[next_sl] + off, slen);
                std::memcpy(pkt_slots[next_sl] + off, cyc_tmp, slen);
                std::memcpy(cyc_tmp, nxt_buf, slen);
                hole_sl = next_sl;
            }
        }
        // Mark entire cycle done
        const uint32_t orig0 = b32_coord_of_sys(sid0, k, n);
        const uint32_t rc0 = (orig0 >= cut_col) ? (orig0 - cut_col) : (orig0 + n - cut_col);
        const uint16_t start_sl = get_slot13(col_slot13, rc0);
        uint16_t cur_sl = start_sl;
        for (;;) {
            const uint32_t cur_sid = slot_to_sid[cur_sl];
            sid_done[cur_sid >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (cur_sid & 7u));
            cur_sl = sid_dst_slot[cur_sid];
            if (cur_sl == start_sl) break;
        }
    }

    return kStatusOk;
}

}  // namespace

// ============================================================================
// Public Internal S-5 Entry Points (SERVAL_ENABLE_EXPERIMENTAL_V2 == 1)
// ============================================================================

int32_t s5_workspace_bytes_internal(const Options& opts,
                                    size_t* out_bytes,
                                    const void* caller_opts) noexcept {
    if (out_bytes == nullptr || !span_valid(out_bytes, sizeof(size_t))) {
        return kStatusInvalidArgument;
    }
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(caller_opts, kV2OptionsSize, out_bytes, sizeof(size_t))) {
            return kStatusInvalidArgument;
        }
    }
    if (opts.profile == kProfileBlockCauchySmall || opts.profile == kProfileBlockCauchy32) {
        const bool is_gf32 = (opts.profile == kProfileBlockCauchy32);
        size_t row_bytes = 0u;
        const V2FountainKernelTable* kt = nullptr;
        const int32_t vrc = validate_cauchy_options(opts, kRoleUnspecified, is_gf32, &row_bytes, &kt);
        if (vrc != kStatusOk) return vrc;
        const bool need_staging = (opts.role != kRoleEncoder) && !is_borrowing_mode(opts);
        size_t aux_b = 0u, stg_b = 0u, tot = 0u;
        if (!compute_cauchy_ws_bytes(opts.k, is_gf32, row_bytes, need_staging, &aux_b, &stg_b, &tot)) {
            return kStatusInvalidSize;
        }
        *out_bytes = tot;
        return kStatusOk;
    }
    if (opts.profile == kProfileBlockB32Heavy) {
        B32Params pm{};
        size_t row_bytes = 0u;
        const V2FountainKernelTable* kt = nullptr;
        const int32_t vrc = validate_b32_options(opts, kRoleUnspecified, &pm, &row_bytes, &kt);
        if (vrc != kStatusOk) return vrc;
        const bool is_enc_only = (opts.role == kRoleEncoder);
        const bool need_staging = (!is_enc_only) && !is_borrowing_mode(opts);
        size_t aux_b = 0u, stg_b = 0u, tot = 0u;
        if (!compute_b32_ws_bytes(pm, row_bytes, is_enc_only, need_staging, &aux_b, &stg_b, &tot)) {
            return kStatusInvalidSize;
        }
        *out_bytes = tot;
        return kStatusOk;
    }
    return kStatusInvalidArgument;
}

int32_t s5_encode_block_internal(const Options& opts,
                                 const uint8_t* const* src_ptrs,
                                 const uint32_t* repair_ids,
                                 uint8_t* const* out_repairs,
                                 size_t repair_count,
                                 void* workspace,
                                 size_t workspace_bytes,
                                 const void* caller_opts) noexcept {
    if (opts.profile == kProfileBlockCauchySmall || opts.profile == kProfileBlockCauchy32) {
        return cauchy_encode_impl(opts, opts.profile == kProfileBlockCauchy32,
                                  src_ptrs, repair_ids, out_repairs, repair_count,
                                  workspace, workspace_bytes, caller_opts);
    }
    if (opts.profile == kProfileBlockB32Heavy) {
        return b32_encode_impl(opts, src_ptrs, repair_ids, out_repairs, repair_count,
                               workspace, workspace_bytes, caller_opts);
    }
    return kStatusInvalidArgument;
}

int32_t s5_decode_block_internal(const Options& opts,
                                 const uint32_t* pkt_ids,
                                 uint8_t* const* pkt_slots,
                                 size_t pkt_count,
                                 uint8_t* const* out_sources,
                                 void* workspace,
                                 size_t workspace_bytes,
                                 const void* caller_opts) noexcept {
    if (opts.profile == kProfileBlockCauchySmall || opts.profile == kProfileBlockCauchy32) {
        return cauchy_decode_impl(opts, opts.profile == kProfileBlockCauchy32,
                                  pkt_ids, pkt_slots, pkt_count, out_sources,
                                  workspace, workspace_bytes, caller_opts);
    }
    if (opts.profile == kProfileBlockB32Heavy) {
        return b32_decode_impl(opts, pkt_ids, pkt_slots, pkt_count, out_sources,
                               workspace, workspace_bytes, caller_opts);
    }
    return kStatusInvalidArgument;
}

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
bool s5_verify_gf16_gf32_inverses_for_verify() noexcept {
    // Exhaustive all 65,535 nonzero GF(2^16) inverses
    for (uint32_t a = 1u; a < 65536u; ++a) {
        const uint16_t inv = s5_gf16_inv(static_cast<uint16_t>(a));
        if (s5_gf16_mul(static_cast<uint16_t>(a), inv) != 1u) return false;
    }
    // High-bit, subfield, and deterministic pseudo-random GF(2^32) inverses
    static const uint32_t kEdges[] = {
        1u, 2u, 0x100u, 0x2000u, 0x10000u, 0x20000000u, 0x80000000u, 0xFFFFFFFFu
    };
    for (size_t i = 0u; i < sizeof(kEdges) / sizeof(kEdges[0]); ++i) {
        if (s5_gf32_mul(kEdges[i], s5_gf32_inv(kEdges[i])) != 1u) return false;
    }
    uint64_t st = 0x517CC1B727220A95ULL;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        st ^= st >> 12u; st ^= st << 25u; st ^= st >> 27u;
        const uint32_t x = static_cast<uint32_t>(st * 0x2545F4914F6CDD1DULL);
        if (x != 0u && s5_gf32_mul(x, s5_gf32_inv(x)) != 1u) return false;
    }
    return true;
}
#endif

#else  // !SERVAL_ENABLE_EXPERIMENTAL_V2

int32_t s5_workspace_bytes_internal(const Options&, size_t*, const void*) noexcept {
    return kStatusUnsupported;
}

int32_t s5_encode_block_internal(const Options&, const uint8_t* const*, const uint32_t*,
                                 uint8_t* const*, size_t, void*, size_t, const void*) noexcept {
    return kStatusUnsupported;
}

int32_t s5_decode_block_internal(const Options&, const uint32_t*, uint8_t* const*, size_t,
                                 uint8_t* const*, void*, size_t, const void*) noexcept {
    return kStatusUnsupported;
}

#endif

}  // namespace fountain
}  // namespace v2
}  // namespace serval
