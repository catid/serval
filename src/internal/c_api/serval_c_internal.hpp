// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Shared internal baseline-ISA helpers for Serval C99/C11 FFI wrapper TUs
// (src/serval_c.cpp, src/serval_c_stream.cpp, src/serval_c_fountain.cpp).

#pragma once

#if !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
# if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
     defined(__SSE4A__) || defined(__POPCNT__) || defined(__ABM__) || defined(__CRC32__) ||    \
     defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__AES__) || defined(__VAES__) ||\
     defined(__SHA__) || defined(__BMI__) || defined(__BMI2__) || defined(__LZCNT__) ||        \
     defined(__TBM__) || defined(__MOVBE__) || defined(__ADX__) || defined(__RDRND__) ||       \
     defined(__RDSEED__) || defined(__CLFLUSHOPT__) || defined(__CLWB__) || defined(__CLZERO__)||\
     defined(__FSGSBASE__) || defined(__XSAVE__) || defined(__XSAVEOPT__) ||                   \
     defined(__XSAVEC__) || defined(__XSAVES__) || defined(__MOVDIRI__) ||                     \
     defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || defined(__PRFCHW__)||\
     defined(__RDPID__) || defined(__RDPRU__) || defined(__WBNOINVD__) || defined(__WAITPKG__)||\
     defined(__SERIALIZE__) || defined(__PTWRITE__) || defined(__ENQCMD__) ||                  \
     defined(__AMX_TILE__) || defined(__FMA__) || defined(__FMA4__) || defined(__XOP__) ||     \
     defined(__F16C__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVXVNNI__) ||     \
     defined(__GFNI__) || defined(__AVX512F__) || defined(__AVX512VL__) ||                     \
     defined(__AVX512BW__) || defined(__AVX512DQ__) || defined(__AVX512CD__) ||                \
     defined(__AVX512IFMA__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) ||         \
     defined(__AVX512VNNI__) || defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) ||   \
     defined(__AVX512BF16__) || defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) ||  \
     defined(__AVX512ER__) || defined(__AVX512PF__) || defined(__AVX5124VNNIW__) ||            \
     defined(__AVX5124FMAPS__) || defined(__CLDEMOTE__) || defined(__RTM__) ||                 \
     defined(__HLE__) || defined(__PREFETCHWT1__) || defined(__PREFETCHI__) ||                 \
     defined(__SGX__) || defined(__SHSTK__) || defined(__TSXLDTRK__) || defined(__UINTR__) ||  \
     defined(__HRESET__) || defined(__LWP__) || defined(__PCONFIG__) || defined(__KL__) ||     \
     defined(__WIDEKL__) || defined(__INVPCID__) || defined(__3dNOW__) || defined(__3dNOW_A__)||\
     defined(__RAOINT__) || defined(__CMPCCXADD__) || defined(__AVXVNNIINT8__) ||              \
     defined(__AVXVNNIINT16__) || defined(__AVXNECONVERT__) || defined(__AVXIFMA__) ||         \
     defined(__SHA512__) || defined(__SM3__) || defined(__SM4__) || defined(__USERMSR__) ||    \
     defined(__MOVRS__) || defined(__AVX10_1__) || defined(__AVX10_1_512__) ||                 \
     defined(__AVX10_2__) || defined(__AVX10_2_512__) || defined(__AVX10_VER__) ||             \
     defined(__AMX_AVX512__) || defined(__AMX_FP8__) || defined(__AMX_MOVRS__) ||              \
     defined(__AMX_TF32__) || defined(__AMX_TRANSPOSE__) || defined(__APX_F__) ||              \
     defined(__EGPR__) || defined(__PUSH2POP2__) || defined(__PPX__) || defined(__NDD__) ||    \
     defined(__CCMP__) || defined(__NF__) || defined(__ZU__) || defined(__CF__) ||             \
     defined(__EVEX256__) || defined(__EVEX512__) ||                                           \
     ((defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)) ||                   \
     (!defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) &&                       \
      defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16))
#  error "Serval C API wrapper TUs must be compiled at strict baseline x86-64 (SSE2) ISA"
# endif
#endif

#include "serval/serval_c.h"

#include "serval/dispatch.hpp"
#include "serval/types.hpp"
#include "serval/workspace.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

namespace serval::c_api_detail {

static_assert(static_cast<int32_t>(serval::Status::Ok) == SERVAL_STATUS_OK);
static_assert(static_cast<int32_t>(serval::Status::NeedMorePackets) == SERVAL_STATUS_NEED_MORE_PACKETS);
static_assert(static_cast<int32_t>(serval::Status::InvalidArgument) == SERVAL_STATUS_INVALID_ARGUMENT);
static_assert(static_cast<int32_t>(serval::Status::InvalidSize) == SERVAL_STATUS_INVALID_SIZE);
static_assert(static_cast<int32_t>(serval::Status::BadAlignment) == SERVAL_STATUS_BAD_ALIGNMENT);
static_assert(static_cast<int32_t>(serval::Status::WorkspaceTooSmall) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
static_assert(static_cast<int32_t>(serval::Status::OutOfMemory) == SERVAL_STATUS_OUT_OF_MEMORY);
static_assert(static_cast<int32_t>(serval::Status::CapacityExceeded) == SERVAL_STATUS_CAPACITY_EXCEEDED);
static_assert(static_cast<int32_t>(serval::Status::DuplicatePacket) == SERVAL_STATUS_DUPLICATE_PACKET);
static_assert(static_cast<int32_t>(serval::Status::Unsupported) == SERVAL_STATUS_UNSUPPORTED);
static_assert(static_cast<int32_t>(serval::Status::InternalError) == SERVAL_STATUS_INTERNAL_ERROR);

static_assert(static_cast<uint32_t>(serval::IsaLevel::Scalar) == SERVAL_ISA_SCALAR);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Neon) == SERVAL_ISA_NEON);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Ssse3) == SERVAL_ISA_SSSE3);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx128) == SERVAL_ISA_AVX128);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx2) == SERVAL_ISA_AVX2);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx2Gfni) == SERVAL_ISA_AVX2_GFNI);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx512) == SERVAL_ISA_AVX512);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx512Gfni) == SERVAL_ISA_AVX512_GFNI);

static_assert(static_cast<uint32_t>(serval::Tier::Tier8) == SERVAL_TIER_8);
static_assert(static_cast<uint32_t>(serval::Tier::Tier16) == SERVAL_TIER_16);
static_assert(static_cast<uint32_t>(serval::Tier::Tier32) == SERVAL_TIER_32);


// ============================================================================
// Checked Arithmetic, Enum Conversion & Endian Helpers
// ============================================================================

inline serval_status_t to_c_status(serval::Status st) noexcept {
    return static_cast<serval_status_t>(static_cast<int32_t>(st));
}

inline bool to_cpp_status(serval_status_t st, serval::Status& out) noexcept {
    switch (st) {
        case SERVAL_STATUS_OK:                  out = serval::Status::Ok; return true;
        case SERVAL_STATUS_NEED_MORE_PACKETS:   out = serval::Status::NeedMorePackets; return true;
        case SERVAL_STATUS_INVALID_ARGUMENT:    out = serval::Status::InvalidArgument; return true;
        case SERVAL_STATUS_INVALID_SIZE:        out = serval::Status::InvalidSize; return true;
        case SERVAL_STATUS_BAD_ALIGNMENT:       out = serval::Status::BadAlignment; return true;
        case SERVAL_STATUS_WORKSPACE_TOO_SMALL: out = serval::Status::WorkspaceTooSmall; return true;
        case SERVAL_STATUS_OUT_OF_MEMORY:       out = serval::Status::OutOfMemory; return true;
        case SERVAL_STATUS_CAPACITY_EXCEEDED:   out = serval::Status::CapacityExceeded; return true;
        case SERVAL_STATUS_DUPLICATE_PACKET:    out = serval::Status::DuplicatePacket; return true;
        case SERVAL_STATUS_UNSUPPORTED:         out = serval::Status::Unsupported; return true;
        case SERVAL_STATUS_INTERNAL_ERROR:      out = serval::Status::InternalError; return true;
        default: return false;
    }
}

inline bool to_cpp_isa(serval_isa_t isa, serval::IsaLevel& out) noexcept {
    switch (isa) {
        case SERVAL_ISA_SCALAR:      out = serval::IsaLevel::Scalar; return true;
        case SERVAL_ISA_NEON:        out = serval::IsaLevel::Neon; return true;
        case SERVAL_ISA_SSSE3:       out = serval::IsaLevel::Ssse3; return true;
        case SERVAL_ISA_AVX128:      out = serval::IsaLevel::Avx128; return true;
        case SERVAL_ISA_AVX2:        out = serval::IsaLevel::Avx2; return true;
        case SERVAL_ISA_AVX2_GFNI:   out = serval::IsaLevel::Avx2Gfni; return true;
        case SERVAL_ISA_AVX512:      out = serval::IsaLevel::Avx512; return true;
        case SERVAL_ISA_AVX512_GFNI: out = serval::IsaLevel::Avx512Gfni; return true;
        default: return false;
    }
}

inline serval_isa_t to_c_isa(serval::IsaLevel isa) noexcept {
    return static_cast<serval_isa_t>(static_cast<uint8_t>(isa));
}

inline serval_tier_t to_c_tier(serval::Tier t) noexcept {
    return static_cast<serval_tier_t>(static_cast<uint8_t>(t));
}


inline bool is_valid_c_bool(int v) noexcept {
    return v == 0 || v == 1;
}


inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline void put_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void put_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void put_le64(uint8_t* p, uint64_t v) noexcept {
    put_le32(p + 0u, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    put_le32(p + 4u, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFu));
}

inline uint16_t get_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t get_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t get_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(get_le32(p + 0u)) |
           (static_cast<uint64_t>(get_le32(p + 4u)) << 32u);
}

// Fieldwise conversion between C and C++ FountainPacketHeader / RepairHeader (zero strict-aliasing UB).
// Omitted fields (`block_id` for validate/session_id4; `repair_seq` for compact/relative Mode 2)

inline bool range_wraps(const void* ptr, size_t len) noexcept {
    if (ptr == nullptr || len == 0u) {
        return false;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    return len > std::numeric_limits<uintptr_t>::max() - start;
}

inline serval_status_t check_array_extent(const void* ptr,
                                          size_t count,
                                          size_t elem_size,
                                          size_t& out_bytes) noexcept {
    if (ptr == nullptr || count == 0u) {
        out_bytes = 0u;
        return SERVAL_STATUS_OK;
    }
    if (!checked_mul_size(count, elem_size, out_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    if (out_bytes > std::numeric_limits<uintptr_t>::max() - base) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    return SERVAL_STATUS_OK;
}

inline serval_status_t check_disjoint_ranges(const void* a,
                                             size_t a_len,
                                             const void* b,
                                             size_t b_len) noexcept {
    if (range_wraps(a, a_len) || range_wraps(b, b_len)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (a == nullptr || a_len == 0u || b == nullptr || b_len == 0u) {
        return SERVAL_STATUS_OK;
    }
    const uintptr_t a_start = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b_start = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a_end = a_start + static_cast<uintptr_t>(a_len);
    const uintptr_t b_end = b_start + static_cast<uintptr_t>(b_len);
    if (a_start < b_end && b_start < a_end) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return SERVAL_STATUS_OK;
}

inline serval_status_t check_disjoint_ranges3(const void* a,
                                              size_t a_len,
                                              const void* b,
                                              size_t b_len,
                                              const void* c,
                                              size_t c_len) noexcept {
    if (range_wraps(a, a_len) || range_wraps(b, b_len) || range_wraps(c, c_len)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    serval_status_t st = check_disjoint_ranges(a, a_len, b, b_len);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    st = check_disjoint_ranges(a, a_len, c, c_len);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    return check_disjoint_ranges(b, b_len, c, c_len);
}


// ============================================================================
// Non-Throwing Aligned Array (Zero std::vector, Zero operator new)
// ============================================================================

template <typename T>
class AlignedArray {
    static_assert(std::is_trivially_copyable_v<T> &&
                      std::is_trivially_destructible_v<T> &&
                      std::is_nothrow_default_constructible_v<T>,
                  "AlignedArray requires trivially copyable, trivially destructible, "
                  "nothrow default-constructible T");

public:
    AlignedArray() noexcept = default;
    ~AlignedArray() noexcept { release(); }

    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;

    AlignedArray(AlignedArray&& other) noexcept
        : raw_(std::exchange(other.raw_, nullptr)),
          data_(std::exchange(other.data_, nullptr)),
          cap_(std::exchange(other.cap_, 0u)) {}

    AlignedArray& operator=(AlignedArray&& other) noexcept {
        if (this != &other) {
            release();
            raw_ = std::exchange(other.raw_, nullptr);
            data_ = std::exchange(other.data_, nullptr);
            cap_ = std::exchange(other.cap_, 0u);
        }
        return *this;
    }

    void release() noexcept {
        if (raw_ != nullptr) {
            serval::aligned_free_bytes(raw_);
            raw_ = nullptr;
            data_ = nullptr;
            cap_ = 0u;
        }
    }

    // Transactional growth: leaves existing storage intact on overflow/OOM.
    // Explicitly distinguishes byte-count overflow (INVALID_SIZE) from allocator OOM.
    [[nodiscard]] serval_status_t ensure(size_t count) noexcept {
        if (count <= cap_) {
            return SERVAL_STATUS_OK;
        }
        size_t bytes = 0u;
        if (!checked_mul_size(count, sizeof(T), bytes)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const size_t align = (alignof(T) > serval::kWorkspaceAlignment)
                                 ? alignof(T)
                                 : serval::kWorkspaceAlignment;
        if (bytes > std::numeric_limits<size_t>::max() - (align - 1u)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        void* fresh = serval::aligned_alloc_bytes(bytes, align);
        if (fresh == nullptr) {
            return SERVAL_STATUS_OUT_OF_MEMORY;
        }
        // Start element lifetimes first, then clear all live object & padding bytes.
        T* typed = ::new (fresh) T[count]();
        std::memset(static_cast<void*>(typed), 0, bytes);
        release();
        raw_ = fresh;
        data_ = typed;
        cap_ = count;
        return SERVAL_STATUS_OK;
    }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }

private:
    void* raw_ = nullptr;
    T* data_ = nullptr;
    size_t cap_ = 0u;
};

// Non-elidable memory erase so caller pointers/addresses staged inside
// persistent reusable C-heap handle tables are never left behind via DSE
// (caller-provided call-scoped scratch buffers are not erased per serval_c.h).
inline void secure_zero_bytes(void* ptr, size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0u) {
        return;
    }
#if defined(_WIN32)
    SecureZeroMemory(ptr, bytes);
#elif defined(__GNUC__) || defined(__clang__)
    std::memset(ptr, 0, bytes);
    asm volatile("" : : "r"(ptr) : "memory");
#else
    volatile unsigned char* vp = static_cast<volatile unsigned char*>(ptr);
    for (size_t i = 0u; i < bytes; ++i) {
        vp[i] = 0u;
    }
#endif
}

template <typename T>
class ScopedZeroArray {
public:
    ScopedZeroArray(T* ptr, size_t count) noexcept : ptr_(ptr), count_(count) {}
    ~ScopedZeroArray() noexcept {
        if (ptr_ != nullptr && count_ > 0u) {
            secure_zero_bytes(ptr_, count_ * sizeof(T));
        }
    }
    void set_count(size_t count) noexcept { count_ = count; }
    ScopedZeroArray(const ScopedZeroArray&) = delete;
    ScopedZeroArray& operator=(const ScopedZeroArray&) = delete;

private:
    T* ptr_ = nullptr;
    size_t count_ = 0u;
};

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
class ScopedRecordScratchHwm {
public:
    ScopedRecordScratchHwm(const serval::Workspace& ws, size_t* out_hwm) noexcept
        : ws_(ws), out_hwm_(out_hwm) {}
    ~ScopedRecordScratchHwm() noexcept {
        if (out_hwm_ != nullptr) {
            *out_hwm_ = (ws_.high_water_mark() <= ws_.capacity())
                            ? ws_.high_water_mark()
                            : ws_.capacity();
        }
    }
    ScopedRecordScratchHwm(const ScopedRecordScratchHwm&) = delete;
    ScopedRecordScratchHwm& operator=(const ScopedRecordScratchHwm&) = delete;

private:
    const serval::Workspace& ws_;
    size_t* out_hwm_ = nullptr;
};
#endif

template <typename T>
T* alloc_handle() noexcept {
    const size_t align = (alignof(T) > serval::kCacheLineBytes)
                             ? alignof(T)
                             : serval::kCacheLineBytes;
    void* raw = serval::aligned_alloc_bytes(sizeof(T), align);
    if (raw == nullptr) {
        return nullptr;
    }
    return ::new (raw) T();
}

template <typename T>
void free_handle(T* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
    ptr->~T();
    serval::aligned_free_bytes(ptr);
}

// ============================================================================
// O(n log n) In-Place Heapsort Byte-Interval Disjointness Validator
//   Rejects all write/write and read/write overlaps; permits read/read overlap.
//   Zero recursion, zero heap allocations, zero exceptions.
// ============================================================================

struct ByteInterval {
    uintptr_t start;
    uintptr_t end;
    uint8_t is_write;
};

inline bool interval_less(const ByteInterval& a, const ByteInterval& b) noexcept {
    if (a.start != b.start) {
        return a.start < b.start;
    }
    if (a.is_write != b.is_write) {
        return a.is_write > b.is_write;  // writes before reads at identical start
    }
    return a.end < b.end;
}

inline void sift_down(ByteInterval* a, size_t root, size_t end) noexcept {
    for (;;) {
        const size_t left = (root << 1u) + 1u;
        if (left >= end) {
            break;
        }
        size_t largest = root;
        if (interval_less(a[largest], a[left])) {
            largest = left;
        }
        const size_t right = left + 1u;
        if (right < end && interval_less(a[largest], a[right])) {
            largest = right;
        }
        if (largest == root) {
            break;
        }
        const ByteInterval tmp = a[root];
        a[root] = a[largest];
        a[largest] = tmp;
        root = largest;
    }
}

inline void heapsort_intervals(ByteInterval* a, size_t n) noexcept {
    if (n <= 1u) {
        return;
    }
    if (n <= 16u) {
        for (size_t i = 1u; i < n; ++i) {
            const ByteInterval key = a[i];
            size_t j = i;
            while (j > 0u && interval_less(key, a[j - 1u])) {
                a[j] = a[j - 1u];
                --j;
            }
            a[j] = key;
        }
        return;
    }
    size_t i = n >> 1u;
    while (i > 0u) {
        --i;
        sift_down(a, i, n);
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        const ByteInterval tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        sift_down(a, 0u, end);
    }
}

inline bool push_interval(ByteInterval* arr,
                          size_t& count,
                          size_t cap,
                          const void* ptr,
                          size_t len,
                          bool is_write) noexcept {
    if (ptr == nullptr || len == 0u) {
        return true;
    }
    const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
    if (len > std::numeric_limits<uintptr_t>::max() - s) {
        return false;  // address-space wraparound
    }
    if (count >= cap) {
        return false;
    }
    arr[count++] = ByteInterval{s, s + static_cast<uintptr_t>(len), is_write ? uint8_t{1u} : uint8_t{0u}};
    return true;
}

inline bool has_write_overlap(ByteInterval* arr, size_t n) noexcept {
    if (n <= 1u) {
        return false;
    }
    heapsort_intervals(arr, n);

    bool has_any = false;
    bool has_write = false;
    uintptr_t max_any_end = 0u;
    uintptr_t max_write_end = 0u;

    for (size_t i = 0u; i < n; ++i) {
        const ByteInterval& iv = arr[i];
        if (iv.is_write != 0u) {
            if (has_any && iv.start < max_any_end) {
                return true;
            }
            if (!has_write || iv.end > max_write_end) {
                max_write_end = iv.end;
                has_write = true;
            }
        } else {
            if (has_write && iv.start < max_write_end) {
                return true;
            }
        }
        if (!has_any || iv.end > max_any_end) {
            max_any_end = iv.end;
            has_any = true;
        }
    }
    return false;
}

inline serval_status_t make_interval(const void* ptr,
                                     size_t len,
                                     bool is_write,
                                     ByteInterval& out) noexcept {
    if (ptr == nullptr || len == 0u) {
        out = ByteInterval{0u, 0u, is_write ? uint8_t{1u} : uint8_t{0u}};
        return SERVAL_STATUS_OK;
    }
    const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
    if (len > std::numeric_limits<uintptr_t>::max() - s) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    out = ByteInterval{s, s + static_cast<uintptr_t>(len), is_write ? uint8_t{1u} : uint8_t{0u}};
    return SERVAL_STATUS_OK;
}

inline bool sorted_disjoint_overlaps(const ByteInterval* sorted,
                                     size_t m,
                                     uintptr_t q_start,
                                     uintptr_t q_end) noexcept {
    size_t lo = 0u;
    size_t hi = m;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (sorted[mid].end <= q_start) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo < m && sorted[lo].start < q_end);
}

// Bounded-stack, zero-heap-alloc, strictly read-only write-overlap validator.
// Verifies that NO writable interval (from fixed_ivs where is_write != 0, or from
// writes[0..n_writes)) overlaps ANY other interval (from fixed_ivs, writes, or
// reads[0..n_reads)). Permits read/read overlaps. Touches ZERO bytes of caller
// scratch and uses <= 3 KiB bounded stack regardless of n_writes/n_reads.
template <typename FetchWriteFn, typename FetchReadFn>
[[nodiscard]] inline serval_status_t check_write_disjoint_readonly(
    ByteInterval* fixed_ivs,
    size_t n_fixed,
    size_t n_writes,
    FetchWriteFn&& fetch_write,
    size_t n_reads,
    FetchReadFn&& fetch_read) noexcept {
    if (has_write_overlap(fixed_ivs, n_fixed)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t live_writes = 0u;
    bool w_asc = true;
    bool w_desc = true;
    uintptr_t w_prev_start = 0u;
    uintptr_t w_prev_end = 0u;
    uintptr_t w_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t w_max = 0u;
    for (size_t i = 0u; i < n_writes; ++i) {
        ByteInterval w{};
        const serval_status_t st = fetch_write(i, w);
        if (st != SERVAL_STATUS_OK) {
            return st;
        }
        if (w.start == w.end) {
            continue;
        }
        for (size_t f = 0u; f < n_fixed; ++f) {
            if (w.start < fixed_ivs[f].end && fixed_ivs[f].start < w.end) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
        }
        if (live_writes > 0u) {
            if (w_prev_end > w.start) {
                w_asc = false;
            }
            if (w.end > w_prev_start) {
                w_desc = false;
            }
        }
        w_prev_start = w.start;
        w_prev_end = w.end;
        if (w.start < w_min) {
            w_min = w.start;
        }
        if (w.end > w_max) {
            w_max = w.end;
        }
        ++live_writes;
    }

    size_t live_reads = 0u;
    bool r_asc = true;
    bool r_desc = true;
    uintptr_t r_prev_start = 0u;
    uintptr_t r_prev_end = 0u;
    uintptr_t r_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t r_max = 0u;
    for (size_t j = 0u; j < n_reads; ++j) {
        ByteInterval r{};
        const serval_status_t st = fetch_read(j, r);
        if (st != SERVAL_STATUS_OK) {
            return st;
        }
        if (r.start == r.end) {
            continue;
        }
        for (size_t f = 0u; f < n_fixed; ++f) {
            if (fixed_ivs[f].is_write != 0u &&
                r.start < fixed_ivs[f].end && fixed_ivs[f].start < r.end) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
        }
        if (live_reads > 0u) {
            if (r_prev_end > r.start) {
                r_asc = false;
            }
            if (r.end > r_prev_start) {
                r_desc = false;
            }
        }
        r_prev_start = r.start;
        r_prev_end = r.end;
        if (r.start < r_min) {
            r_min = r.start;
        }
        if (r.end > r_max) {
            r_max = r.end;
        }
        ++live_reads;
    }

    if (live_writes == 0u) {
        return SERVAL_STATUS_OK;
    }

    const bool w_monotone = (live_writes <= 1u) || w_asc || w_desc;
    const bool r_needed = (live_reads > 0u) && (w_min < r_max && r_min < w_max);

    if (w_monotone && !r_needed) {
        return SERVAL_STATUS_OK;
    }

    if (w_monotone && ((live_reads <= 1u) || r_asc || r_desc)) {
        const bool w_rev = !w_asc && w_desc;
        const bool r_rev = !r_asc && r_desc;
        size_t wi_pos = 0u;
        size_t ri_pos = 0u;
        ByteInterval w{};
        ByteInterval r{};
        auto next_w = [&]() noexcept -> bool {
            while (wi_pos < n_writes) {
                const size_t idx = w_rev ? (n_writes - 1u - wi_pos) : wi_pos;
                ++wi_pos;
                (void)fetch_write(idx, w);
                if (w.start < w.end) {
                    return true;
                }
            }
            return false;
        };
        auto next_r = [&]() noexcept -> bool {
            while (ri_pos < n_reads) {
                const size_t idx = r_rev ? (n_reads - 1u - ri_pos) : ri_pos;
                ++ri_pos;
                (void)fetch_read(idx, r);
                if (r.start < r.end) {
                    return true;
                }
            }
            return false;
        };
        bool have_w = next_w();
        bool have_r = next_r();
        while (have_w && have_r) {
            if (w.start < r.end && r.start < w.end) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
            if (w.end <= r.start) {
                have_w = next_w();
            } else {
                have_r = next_r();
            }
        }
        return SERVAL_STATUS_OK;
    }

    {
        constexpr size_t kChunk = 80u;
        ByteInterval chunk[kChunk];

        size_t cursor = 0u;
        while (cursor < n_writes) {
            size_t m = 0u;
            while (cursor < n_writes && m < kChunk) {
                ByteInterval w{};
                (void)fetch_write(cursor++, w);
                if (w.start < w.end) {
                    chunk[m++] = w;
                }
            }
            if (m == 0u) {
                break;
            }
            heapsort_intervals(chunk, m);
            for (size_t t = 1u; t < m; ++t) {
                if (chunk[t].start < chunk[t - 1u].end) {
                    return SERVAL_STATUS_INVALID_ARGUMENT;
                }
            }
            const uintptr_t b_min = chunk[0].start;
            const uintptr_t b_max = chunk[m - 1u].end;

            if (!w_monotone) {
                for (size_t k_idx = cursor; k_idx < n_writes; ++k_idx) {
                    ByteInterval w2{};
                    (void)fetch_write(k_idx, w2);
                    if (w2.start < w2.end && w2.end > b_min && w2.start < b_max &&
                        sorted_disjoint_overlaps(chunk, m, w2.start, w2.end)) {
                        return SERVAL_STATUS_INVALID_ARGUMENT;
                    }
                }
            }
            if (r_needed && r_max > b_min && r_min < b_max) {
                for (size_t j = 0u; j < n_reads; ++j) {
                    ByteInterval r{};
                    (void)fetch_read(j, r);
                    if (r.start < r.end && r.end > b_min && r.start < b_max &&
                        sorted_disjoint_overlaps(chunk, m, r.start, r.end)) {
                        return SERVAL_STATUS_INVALID_ARGUMENT;
                    }
                }
            }
        }
    }
    return SERVAL_STATUS_OK;
}

inline serval_status_t empty_interval_fetcher(size_t, ByteInterval& out) noexcept {
    out = ByteInterval{0u, 0u, 0u};
    return SERVAL_STATUS_OK;
}


class CThreadPool;

[[nodiscard]] CThreadPool* c_pool_create(uint32_t num_threads, serval_status_t& out_status) noexcept;
void c_pool_destroy(CThreadPool* pool) noexcept;
[[nodiscard]] uint32_t c_pool_num_threads(const CThreadPool* pool) noexcept;
[[nodiscard]] uint32_t c_pool_started_workers(const CThreadPool* pool) noexcept;
[[nodiscard]] serval::ParallelForFn c_pool_parallel_for_fn(CThreadPool* pool) noexcept;

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
inline bool buf_is_all_zero(const void* p, size_t n) noexcept {
    if (p == nullptr || n == 0u) {
        return true;
    }
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0u; i < n; ++i) {
        if (b[i] != 0u) {
            return false;
        }
    }
    return true;
}
#endif

}  // namespace serval::c_api_detail

struct serval_thread_pool {
    static_assert(std::atomic<size_t>::is_always_lock_free,
                  "serval_thread_pool refcount requires lock-free std::atomic<size_t>");

    std::atomic<size_t> refcount{1u};
    serval::c_api_detail::CThreadPool* pool = nullptr;
    uint32_t eff_threads = 1u;

    ~serval_thread_pool() noexcept {
        serval::c_api_detail::c_pool_destroy(pool);
        pool = nullptr;
    }

    // Relaxed CAS loop rejecting cur == SIZE_MAX before incrementing (zero hot-path cost).
    [[nodiscard]] bool try_retain() noexcept {
        size_t cur = refcount.load(std::memory_order_relaxed);
        for (;;) {
            if (cur == 0u || cur == std::numeric_limits<size_t>::max()) {
                return false;
            }
            if (refcount.compare_exchange_weak(
                    cur, cur + 1u, std::memory_order_relaxed, std::memory_order_relaxed)) {
                return true;
            }
        }
    }

    static void release(serval_thread_pool* p) noexcept {
        if (p == nullptr) {
            return;
        }
        if (p->refcount.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            serval::c_api_detail::free_handle(p);
        }
    }

    [[nodiscard]] serval::ParallelForFn parallel_for() noexcept {
        return (pool != nullptr) ? serval::c_api_detail::c_pool_parallel_for_fn(pool) : serval::ParallelForFn{};
    }
};
