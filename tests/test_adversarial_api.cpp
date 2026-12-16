// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Adversarial API Security, Input-Validation, Guard-Page & Thread-Independence Suite
// for Serval streaming FEC:
//   1. Workspace & ThreadPool / ParallelForFn abuse (overflow, unaligned external,
//      non-pow2 alignment, stale marks, self-move, empty/inverted/re-entrant dispatch).
//   2. StreamEncoder & StreamDecoder untrusted wire-packet attacks, division-by-zero
//      coord collisions, forged/contradictory payloads, re-entrancy & guard pages.
//   3. Asymmetric cross-thread-count independence (T_enc != T_dec: 1->8, 8->1, 16->3,
//      7->13, 64->1, 1->64) verifying bit-identical wire packets and lossless decode.
//   4. 2,500-step stateful adversarial fuzz loop mixing valid & malicious Mode 2 calls.
//   5. StreamEncoder overlap/reset & StreamDecoder PersistentRref (m > max_m_rref),
//      R2-U6, 0xCC-poisoned reset, callback move/destroy & guard pages.
//   6. Hostile C ABI torture (shared serval_thread_pool_t refcount, pointer-wrap,
//      cfg overlap, and streaming compact/relative framing).
//   7. Multi-thread hostile/concurrent TSan stress (C++20 StreamEncoder/StreamDecoder
//      + shared ThreadPool + C ABI shared serval_thread_pool_t mixed with errors).

#include "serval.hpp"
#if defined(SERVAL_ADVERSARIAL_HAS_C_ABI)
# include "serval/serval_c.h"
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
# define SERVAL_HAS_MMAP_GUARD 1
# define SERVAL_HAS_WIN32_GUARD 0
# include <sys/mman.h>
# include <unistd.h>
#elif defined(_WIN32)
# define SERVAL_HAS_MMAP_GUARD 0
# define SERVAL_HAS_WIN32_GUARD 1
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#else
# define SERVAL_HAS_MMAP_GUARD 0
# define SERVAL_HAS_WIN32_GUARD 0
#endif

namespace {

using namespace serval;

std::atomic<uint64_t> g_assertions{0u};
uint64_t g_sections_passed = 0u;
uint64_t g_sections_skipped = 0u;

[[noreturn]] void fail_check(const char* expr, const char* file, int line) noexcept {
    std::fprintf(stderr, "\n[FAIL] %s:%d: %s\n", file, line, expr);
    std::fflush(stderr);
    std::abort();
}

#define CHECK(expr)                                                  \
    do {                                                             \
        g_assertions.fetch_add(1u, std::memory_order_relaxed);       \
        if (!(expr)) {                                               \
            fail_check(#expr, __FILE__, __LINE__);                   \
        }                                                            \
    } while (0)

// ============================================================================
// Deterministic PRNG & Payload Helpers
// ============================================================================

struct SplitMix64 {
    uint64_t s = 0x9E3779B97F4A7C15ull;

    explicit constexpr SplitMix64(uint64_t seed) noexcept : s(seed) {}

    [[nodiscard]] uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }

    [[nodiscard]] uint32_t next_u32() noexcept {
        return static_cast<uint32_t>(next_u64());
    }

    [[nodiscard]] uint32_t uniform(uint32_t bound) noexcept {
        return (bound == 0u) ? 0u : static_cast<uint32_t>(next_u64() % bound);
    }
};

void fill_deterministic(uint8_t* dst, size_t len, uint64_t id, uint64_t salt) noexcept {
    SplitMix64 rng((id + 1u) * 0xD1B54A32D192ED03ull ^ salt);
    size_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = rng.next_u64();
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < len) {
        uint64_t v = rng.next_u64();
        while (i < len) {
            dst[i++] = static_cast<uint8_t>(v & 0xFFu);
            v >>= 8u;
        }
    }
}

void fill_complement(uint8_t* dst, const uint8_t* expected, size_t len) noexcept {
    for (size_t i = 0u; i < len; ++i) {
        dst[i] = static_cast<uint8_t>(~expected[i]);
    }
}

template <typename T>
void self_move_assign(T& obj) noexcept {
    T* volatile alias = &obj;
    obj = std::move(*alias);
}

std::vector<IsaLevel> host_supported_isas() {
    static constexpr IsaLevel kCandidates[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };
    std::vector<IsaLevel> out;
    for (IsaLevel isa : kCandidates) {
        if (isa_supported(isa)) {
            out.push_back(isa);
        }
    }
    return out;
}

// ============================================================================
// Canary Buffer & OS mmap + mprotect(PROT_NONE) Guard-Page Allocator
// ============================================================================

struct CanaryBuf {
    static constexpr size_t kMargin = 64u;
    static constexpr uint8_t kLeadByte = 0xA5u;
    static constexpr uint8_t kTrailByte = 0x5Au;

    std::vector<uint8_t> raw;
    size_t payload_len = 0u;

    explicit CanaryBuf(size_t len, uint8_t fill = 0xCCu)
        : raw(len + 2u * kMargin, fill), payload_len(len) {
        std::memset(raw.data(), kLeadByte, kMargin);
        std::memset(raw.data() + kMargin + payload_len, kTrailByte, kMargin);
    }

    [[nodiscard]] uint8_t* data() noexcept { return raw.data() + kMargin; }
    [[nodiscard]] const uint8_t* data() const noexcept { return raw.data() + kMargin; }

    [[nodiscard]] bool canaries_intact() const noexcept {
        for (size_t i = 0u; i < kMargin; ++i) {
            if (raw[i] != kLeadByte || raw[kMargin + payload_len + i] != kTrailByte) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool payload_all_eq(uint8_t byte_val) const noexcept {
        for (size_t i = 0u; i < payload_len; ++i) {
            if (raw[kMargin + i] != byte_val) {
                return false;
            }
        }
        return true;
    }
};

enum class GuardSide : uint8_t {
    Tail = 0,  // Exact end of buffer touches PROT_NONE guard page (catches 1-byte over-read/write)
    Head = 1,  // Exact start of buffer touches PROT_NONE guard page (catches 1-byte under-read/write)
};

class GuardedBuf {
public:
    GuardedBuf() noexcept = default;

    GuardedBuf(size_t len, GuardSide side) noexcept {
        allocate(len, side);
    }

    ~GuardedBuf() noexcept {
        release();
    }

    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;

    GuardedBuf(GuardedBuf&& other) noexcept
        : map_base_(std::exchange(other.map_base_, nullptr)),
          map_bytes_(std::exchange(other.map_bytes_, 0u)),
          ptr_(std::exchange(other.ptr_, nullptr)),
          len_(std::exchange(other.len_, 0u)),
          side_(other.side_) {}

    GuardedBuf& operator=(GuardedBuf&& other) noexcept {
        if (this != &other) {
            release();
            map_base_ = std::exchange(other.map_base_, nullptr);
            map_bytes_ = std::exchange(other.map_bytes_, 0u);
            ptr_ = std::exchange(other.ptr_, nullptr);
            len_ = std::exchange(other.len_, 0u);
            side_ = other.side_;
        }
        return *this;
    }

    void allocate(size_t len, GuardSide side) noexcept {
        release();
        len_ = len;
        side_ = side;
#if SERVAL_HAS_MMAP_GUARD
        const long pg_raw = sysconf(_SC_PAGESIZE);
        const size_t pg = (pg_raw > 0) ? static_cast<size_t>(pg_raw) : size_t{4096u};
        const size_t data_pages = (len == 0u) ? size_t{1u} : (((len - 1u) / pg) + size_t{1u});
        CHECK(data_pages <= (std::numeric_limits<size_t>::max() / pg) - size_t{2u});
        const size_t total = (data_pages + 2u) * pg;
        void* raw = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED && raw != nullptr);
        uint8_t* base = static_cast<uint8_t*>(raw);
        CHECK(mprotect(base, pg, PROT_NONE) == 0);
        CHECK(mprotect(base + (data_pages + 1u) * pg, pg, PROT_NONE) == 0);
        map_base_ = base;
        map_bytes_ = total;
        if (side == GuardSide::Tail) {
            ptr_ = base + (data_pages + 1u) * pg - len;
        } else {
            ptr_ = base + pg;
        }
#elif SERVAL_HAS_WIN32_GUARD
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const size_t pg = (si.dwPageSize > 0u) ? static_cast<size_t>(si.dwPageSize) : size_t{4096u};
        const size_t data_pages = (len == 0u) ? size_t{1u} : (((len - 1u) / pg) + size_t{1u});
        CHECK(data_pages <= (std::numeric_limits<size_t>::max() / pg) - size_t{2u});
        const size_t total = (data_pages + 2u) * pg;
        void* raw = VirtualAlloc(nullptr, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        CHECK(raw != nullptr);
        uint8_t* base = static_cast<uint8_t*>(raw);
        DWORD old_prot = 0u;
        CHECK(VirtualProtect(base, pg, PAGE_NOACCESS, &old_prot) != 0);
        CHECK(VirtualProtect(base + (data_pages + 1u) * pg, pg, PAGE_NOACCESS, &old_prot) != 0);
        map_base_ = base;
        map_bytes_ = total;
        if (side == GuardSide::Tail) {
            ptr_ = base + (data_pages + 1u) * pg - len;
        } else {
            ptr_ = base + pg;
        }
#else
        // Preserve exact POSIX 64-byte alignment invariants on non-mmap/non-Win32 hosts:
        // Tail ends on a 64B boundary (so aligned_cap + off gets exact `off` forward pad);
        // Head starts on a 64B boundary.
        CHECK(len <= std::numeric_limits<size_t>::max() - size_t{2u} * kWorkspaceAlignment);
        const size_t total = len + size_t{2u} * kWorkspaceAlignment;
        map_base_ = static_cast<uint8_t*>(std::malloc(total));
        CHECK(map_base_ != nullptr);
        map_bytes_ = total;
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(map_base_);
        if (side == GuardSide::Tail) {
            const uintptr_t end_addr =
                align_up(base_addr + kWorkspaceAlignment + len, kWorkspaceAlignment);
            ptr_ = reinterpret_cast<uint8_t*>(end_addr - len);
        } else {
            ptr_ = reinterpret_cast<uint8_t*>(align_up(base_addr, kWorkspaceAlignment));
        }
#endif
    }

    void release() noexcept {
        if (map_base_ != nullptr) {
#if SERVAL_HAS_MMAP_GUARD
            (void)munmap(map_base_, map_bytes_);
#elif SERVAL_HAS_WIN32_GUARD
            (void)VirtualFree(map_base_, 0u, MEM_RELEASE);
#else
            std::free(map_base_);
#endif
            map_base_ = nullptr;
            map_bytes_ = 0u;
            ptr_ = nullptr;
            len_ = 0u;
        }
    }

    [[nodiscard]] uint8_t* data() noexcept { return ptr_; }
    [[nodiscard]] const uint8_t* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t size() const noexcept { return len_; }

private:
    uint8_t* map_base_ = nullptr;
    size_t map_bytes_ = 0u;
    uint8_t* ptr_ = nullptr;
    size_t len_ = 0u;
    GuardSide side_ = GuardSide::Tail;
};

// Construct an intentionally address-space-wrapping runtime pointer (`UINTPTR_MAX - back`)
// strictly for pointer-wrap rejection testing (NEVER dereferenced!). Uses `volatile` so
// optimizers cannot fold constant addresses into dead branches past wrap guards.
template <typename T>
[[nodiscard]] T* make_wrap_ptr(size_t back) noexcept {
    volatile uintptr_t raw = std::numeric_limits<uintptr_t>::max() - static_cast<uintptr_t>(back);
    return reinterpret_cast<T*>(raw);
}


// Construct a `Workspace::from_external` backed by a `GuardedBuf` with optional
// pre-alignment unaligned residue `unalign_off in [0..63]` while ensuring at least
// `min_cap` usable bytes (and tail-aligned to the PROT_NONE page on `GuardSide::Tail`).
[[nodiscard]] Workspace make_guarded_external_ws(GuardedBuf& gb,
                                                 size_t min_cap,
                                                 GuardSide side,
                                                 size_t unalign_off = 0u,
                                                 uint8_t fill_byte = 0xCCu) noexcept {
    const size_t aligned_cap = align_up((min_cap == 0u) ? size_t{64u} : min_cap, kWorkspaceAlignment);
    const size_t off = unalign_off & size_t{63u};
    if (side == GuardSide::Head && off != 0u) {
        const size_t total = aligned_cap + kWorkspaceAlignment;
        gb.allocate(total, GuardSide::Head);
        std::memset(gb.data(), fill_byte, total);
        Workspace ws = Workspace::from_external(gb.data() + off, total - off);
        CHECK(ws.is_external());
        CHECK(ws.capacity() == aligned_cap);
        CHECK(is_aligned(ws.data(), kWorkspaceAlignment));
        return ws;
    }
    const size_t total = aligned_cap + off;
    gb.allocate(total, side);
    std::memset(gb.data(), fill_byte, total);
    Workspace ws = Workspace::from_external(gb.data(), total);
    CHECK(ws.is_external());
    CHECK(ws.capacity() == aligned_cap);
    CHECK(is_aligned(ws.data(), kWorkspaceAlignment));
    return ws;
}

// ============================================================================
// Adversarial Synchronous ParallelForFn Dispatchers
// ============================================================================

struct AdversarialDispatchCtx {
    uint64_t calls = 0u;
    uint32_t max_workers = 4u;
};

void dispatch_single_elem_chunks(void* user_ctx,
                                 size_t begin,
                                 size_t end,
                                 ParallelRangeFn task,
                                 void* task_ctx) noexcept {
    auto* ctx = static_cast<AdversarialDispatchCtx*>(user_ctx);
    for (size_t i = begin; i < end; ++i) {
        ++ctx->calls;
        task(task_ctx, 0u, i, i + 1u);
    }
}

void dispatch_reversed_chunks(void* user_ctx,
                              size_t begin,
                              size_t end,
                              ParallelRangeFn task,
                              void* task_ctx) noexcept {
    auto* ctx = static_cast<AdversarialDispatchCtx*>(user_ctx);
    const uint32_t nw = (ctx->max_workers == 0u) ? 1u : ctx->max_workers;
    for (size_t i = end; i-- > begin;) {
        ++ctx->calls;
        const uint32_t wid = static_cast<uint32_t>((end - 1u - i) % nw);
        task(task_ctx, wid, i, i + 1u);
    }
}

// ============================================================================
// Exact Independent Mode 2 Mathematical Cauchy Oracle (for Crafting Targeted Attacks)
// ============================================================================

void compute_stream_oracle_repair(const RepairHeader& hdr,
                                  size_t packet_bytes,
                                  StreamParityField field,
                                  const std::vector<std::vector<uint8_t>>& pkts,
                                  uint64_t base_seq,
                                  std::vector<uint8_t>& out_wire) {
    const uint32_t q_count = stream_plane_count(field);
    const size_t l_bytes = stream_plane_bytes(packet_bytes, field);
    out_wire.assign(static_cast<size_t>(q_count) * l_bytes, 0u);

    if (field == StreamParityField::GF16) {
        const uint16_t x_r = omega16(static_cast<uint16_t>(hdr.repair_coord));
        for (uint64_t seq = hdr.win_start; seq < hdr.win_end_exclusive; ++seq) {
            const uint16_t y_s = stream_source_elem_gf16(seq);
            const uint16_t coeff = gf16_inv_log(static_cast<uint16_t>(x_r ^ y_s));
            const std::vector<uint8_t>& src = pkts[static_cast<size_t>(seq - base_seq)];
            for (size_t k = 0u; k < l_bytes; ++k) {
                const uint8_t b0 = (k < packet_bytes) ? src[k] : 0u;
                const uint8_t b1 = (l_bytes + k < packet_bytes) ? src[l_bytes + k] : 0u;
                const uint16_t val = static_cast<uint16_t>(b0 | (static_cast<uint16_t>(b1) << 8u));
                const uint16_t prod = gf16_mul_log(val, coeff);
                out_wire[k] ^= static_cast<uint8_t>(prod & 0xFFu);
                out_wire[l_bytes + k] ^= static_cast<uint8_t>((prod >> 8u) & 0xFFu);
            }
        }
    } else {
        const uint32_t x_r = omega32(hdr.repair_coord);
        for (uint64_t seq = hdr.win_start; seq < hdr.win_end_exclusive; ++seq) {
            const uint32_t y_s = stream_source_elem_gf32(seq);
            const uint32_t coeff = gf32_inv_log(x_r ^ y_s);
            const std::vector<uint8_t>& src = pkts[static_cast<size_t>(seq - base_seq)];
            for (size_t k = 0u; k < l_bytes; ++k) {
                uint32_t val = 0u;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const size_t pos = static_cast<size_t>(q) * l_bytes + k;
                    const uint8_t b = (pos < packet_bytes) ? src[pos] : 0u;
                    val |= static_cast<uint32_t>(b) << (8u * q);
                }
                const uint32_t prod = gf32_mul_log(val, coeff);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    out_wire[static_cast<size_t>(q) * l_bytes + k] ^=
                        static_cast<uint8_t>((prod >> (8u * q)) & 0xFFu);
                }
            }
        }
    }
}

// ============================================================================
// Section 1: Workspace, ThreadPool, ParallelForFn & Dispatch Abuse
// ============================================================================

void test_workspace_and_thread_pool_abuse() {
    std::printf("[1/11] Workspace, ThreadPool, ParallelForFn & Dispatch Abuse...\n");

    // 1a. Workspace(0) & huge capacity rejection
    {
        Workspace ws0(0u);
        CHECK(ws0.empty());
        CHECK(ws0.capacity() == 0u);
        CHECK(ws0.used() == 0u);
        CHECK(ws0.remaining() == 0u);
        CHECK(ws0.heap_allocations() == 0u);
        CHECK(ws0.alloc_bytes(0u) == nullptr);
        CHECK(ws0.alloc_bytes(1u) == nullptr);
        CHECK(ws0.alloc_zeroed(16u) == nullptr);

        Workspace ws_max(std::numeric_limits<size_t>::max());
        CHECK(ws_max.empty());
        CHECK(ws_max.capacity() == 0u);
        CHECK(!ws_max.reserve(std::numeric_limits<size_t>::max()));
        CHECK(!ws_max.reserve(std::numeric_limits<size_t>::max() - 62u));
    }

    // 1b. aligned_alloc_bytes / aligned_free_bytes edge cases
    {
        CHECK(aligned_alloc_bytes(0u, 64u) == nullptr);
        CHECK(aligned_alloc_bytes(std::numeric_limits<size_t>::max(), 64u) == nullptr);
        CHECK(aligned_alloc_bytes(std::numeric_limits<size_t>::max() - 15u, 64u) == nullptr);
        CHECK(aligned_alloc_bytes(64u, 48u) == nullptr);
        CHECK(aligned_alloc_bytes(64u, 96u) == nullptr);
        aligned_free_bytes(nullptr);

        void* p = aligned_alloc_bytes(128u, 64u);
        CHECK(p != nullptr);
        CHECK(is_aligned(p, 64u));
        aligned_free_bytes(p);
    }

    // 1c. Workspace::from_external edge cases & unaligned bases
    {
        Workspace ext_null = Workspace::from_external(nullptr, 4096u);
        CHECK(ext_null.is_external());
        CHECK(ext_null.empty());
        CHECK(ext_null.capacity() == 0u);
        CHECK(ext_null.data() == nullptr);
        CHECK(ext_null.alloc_bytes(1u) == nullptr);
        CHECK(!ext_null.reserve(64u));

        alignas(64) uint8_t raw[512];
        std::memset(raw, 0x55, sizeof(raw));

        Workspace ext_zero = Workspace::from_external(raw, 0u);
        CHECK(ext_zero.is_external());
        CHECK(ext_zero.capacity() == 0u);
        CHECK(ext_zero.alloc_bytes(1u) == nullptr);

        static constexpr size_t kOffsets[] = {1u, 3u, 7u, 31u, 63u};
        for (size_t off : kOffsets) {
            const size_t pad = kWorkspaceAlignment - off;
            // bytes < pad and bytes == pad MUST yield 0 capacity!
            Workspace too_small1 = Workspace::from_external(raw + off, 1u);
            CHECK(too_small1.is_external());
            CHECK(too_small1.capacity() == 0u);
            CHECK(too_small1.data() == nullptr);
            CHECK(too_small1.alloc_bytes(1u) == nullptr);

            if (pad > 1u) {
                Workspace too_small2 = Workspace::from_external(raw + off, pad - 1u);
                CHECK(too_small2.capacity() == 0u);
                CHECK(too_small2.data() == nullptr);
            }

            Workspace exact_pad = Workspace::from_external(raw + off, pad);
            CHECK(exact_pad.capacity() == 0u);
            CHECK(exact_pad.data() == nullptr);

            Workspace plus_one = Workspace::from_external(raw + off, pad + 1u);
            CHECK(plus_one.is_external());
            CHECK(plus_one.capacity() == 1u);
            CHECK(is_aligned(plus_one.data(), kWorkspaceAlignment));
            CHECK(plus_one.alloc_bytes(2u, 1u) == nullptr);
            void* b1 = plus_one.alloc_bytes(1u, 1u);
            CHECK(b1 == plus_one.data());
            CHECK(plus_one.remaining() == 0u);
            CHECK(plus_one.alloc_bytes(1u, 1u) == nullptr);

            Workspace ample = Workspace::from_external(raw + off, sizeof(raw) - off);
            CHECK(ample.is_external());
            CHECK(is_aligned(ample.data(), kWorkspaceAlignment));
            CHECK(ample.capacity() == sizeof(raw) - off - pad);
            CHECK(!ample.reserve(ample.capacity() + 64u));
            CHECK(ample.reserve(ample.capacity()));
        }
    }

    // 1d. alloc_bytes / alloc<T> overflow & non-pow2 alignments
    {
        Workspace ws(4096u);
        CHECK(ws.alloc_bytes(0u) == nullptr);
        CHECK(ws.alloc_bytes(0u, 64u) == nullptr);
        CHECK(ws.used() == 0u);
        CHECK(ws.alloc_bytes(std::numeric_limits<size_t>::max()) == nullptr);
        CHECK(ws.alloc_bytes(std::numeric_limits<size_t>::max() - 15u, 64u) == nullptr);
        CHECK(ws.alloc_bytes(std::numeric_limits<size_t>::max() - 63u, 64u) == nullptr);
        CHECK(ws.used() == 0u);

        // Non-pow2 alignments
        CHECK(ws.alloc_bytes(16u, 3u) == nullptr);
        CHECK(ws.alloc_bytes(16u, 6u) == nullptr);
        CHECK(ws.alloc_bytes(16u, 48u) == nullptr);
        CHECK(ws.alloc_bytes(16u, 96u) == nullptr);
        CHECK(ws.alloc_bytes(16u, std::numeric_limits<size_t>::max()) == nullptr);
        CHECK(ws.used() == 0u);

        // alignment == 0 clamps to 1 in Workspace::alloc_bytes (safe, stays in bounds)
        void* p0 = ws.alloc_bytes(13u, 0u);
        CHECK(p0 != nullptr);
        CHECK(ws.used() == 13u);

        // Typed overflow & non-pow2 alignments
        const size_t u64_ovf = (std::numeric_limits<size_t>::max() / sizeof(uint64_t)) + 1u;
        CHECK(ws.alloc<uint64_t>(u64_ovf) == nullptr);
        CHECK(ws.alloc_zeroed<uint64_t>(u64_ovf) == nullptr);
        CHECK(ws.alloc_uninit<uint64_t>(u64_ovf) == nullptr);
        CHECK(ws.alloc_span<uint64_t>(u64_ovf).empty());
        CHECK(ws.alloc_zeroed_span<uint64_t>(u64_ovf).empty());
        CHECK(ws.alloc<uint64_t>(0u) == nullptr);
        CHECK(ws.alloc_zeroed<uint64_t>(0u) == nullptr);
        CHECK(ws.alloc_uninit<uint64_t>(0u) == nullptr);
        CHECK(ws.alloc<uint64_t>(1u, 48u) == nullptr);
        CHECK(ws.alloc_zeroed<uint64_t>(1u, 48u) == nullptr);
        CHECK(ws.alloc_uninit<uint64_t>(1u, 48u) == nullptr);
        CHECK(ws.used() == 13u);

        uint64_t* u_ptr = ws.alloc_uninit<uint64_t>(8u);
        CHECK(u_ptr != nullptr && is_aligned(u_ptr, kWorkspaceAlignment));
        for (size_t i = 0u; i < 8u; ++i) u_ptr[i] = 0xCAFE0000ull + i;
        CHECK(u_ptr[7] == 0xCAFE0007ull);

        // Workspace::ensure(): rewinds dirty used(), handles overflow/external safely, bumps epoch
        {
            const Workspace::Mark m_dirty = ws.mark();
            CHECK(ws.used() > 0u);
            CHECK(!ws.ensure(std::numeric_limits<size_t>::max()));
            CHECK(ws.used() == 0u);  // ensure() rewound even when reserve(SIZE_MAX) rejected
            CHECK(ws.ensure(8192u));
            CHECK(ws.used() == 0u && ws.capacity() >= 8192u);
            CHECK(ws.alloc_bytes(128u) != nullptr);
            ws.rewind(m_dirty);  // stale after ensure() -> ignored!
            CHECK(ws.used() == 128u);

            alignas(64) uint8_t ext_buf[256];
            Workspace ext_e = Workspace::from_external(ext_buf, sizeof(ext_buf));
            CHECK(ext_e.alloc_bytes(64u) != nullptr);
            CHECK(!ext_e.ensure(512u));  // external cannot grow beyond 256B
            CHECK(ext_e.used() == 0u);
            CHECK(ext_e.ensure(128u));   // fits inside external capacity
            CHECK(ext_e.used() == 0u && ext_e.capacity() == 256u);
        }

        // Alignment > 64B (e.g., 256B, 4096B)
        Workspace ws_big(16384u);
        CHECK(ws_big.alloc_bytes(7u, 1u) != nullptr);
        void* p256 = ws_big.alloc_bytes(32u, 256u);
        CHECK(p256 != nullptr && is_aligned(p256, 256u));
        void* p4096 = ws_big.alloc_bytes(64u, 4096u);
        CHECK(p4096 != nullptr && is_aligned(p4096, 4096u));
    }

    // 1e. Stale Marks after reset(), clear(), reserve(), release(), move & self-move
    {
        Workspace ws(1024u);
        CHECK(ws.alloc_bytes(128u) != nullptr);
        const Workspace::Mark m_before_reset = ws.mark();
        ws.reset();
        CHECK(ws.used() == 0u);
        CHECK(ws.alloc_bytes(256u) != nullptr);
        ws.rewind(m_before_reset);  // stale -> must be ignored!
        CHECK(ws.used() == 256u);

        const Workspace::Mark m_before_clear = ws.mark();
        ws.clear();
        CHECK(ws.used() == 0u);
        CHECK(ws.alloc_bytes(320u) != nullptr);
        ws.rewind(m_before_clear);  // stale -> must be ignored!
        CHECK(ws.used() == 320u);

        // Cannot grow while used() > 0
        CHECK(!ws.reserve(8192u));
        CHECK(ws.used() == 320u);

        ws.reset();
        const Workspace::Mark m_before_grow = ws.mark();
        CHECK(ws.reserve(8192u));
        CHECK(ws.capacity() >= 8192u);
        CHECK(ws.alloc_bytes(512u) != nullptr);
        ws.rewind(m_before_grow);  // stale after reserve growth -> ignored!
        CHECK(ws.used() == 512u);

        // Move construction invalidates mark on moved-from workspace
        const Workspace::Mark m_before_move = ws.mark();
        CHECK(ws.alloc_bytes(128u) != nullptr);
        Workspace ws2(std::move(ws));
        CHECK(ws.empty());
        CHECK(ws2.used() == 640u);
        CHECK(ws.reserve(512u));
        CHECK(ws.alloc_bytes(256u) != nullptr);
        ws.rewind(m_before_move);  // stale on moved-from!
        CHECK(ws.used() == 256u);

        // Valid mark still rewinds ws2
        ws2.rewind(m_before_move);
        CHECK(ws2.used() == 512u);

        // Self-move must preserve all fields intact
        uint8_t* const ptr_before = ws2.data();
        const size_t cap_before = ws2.capacity();
        const size_t used_before = ws2.used();
        self_move_assign(ws2);
        CHECK(ws2.data() == ptr_before);
        CHECK(ws2.capacity() == cap_before);
        CHECK(ws2.used() == used_before);

        // release() invalidates marks
        const Workspace::Mark m_before_rel = ws2.mark();
        ws2.release();
        CHECK(ws2.empty());
        CHECK(ws2.reserve(1024u));
        CHECK(ws2.alloc_bytes(64u) != nullptr);
        ws2.rewind(m_before_rel);
        CHECK(ws2.used() == 64u);
    }

    // 1f. types.hpp / dispatch.hpp boundary invariants
    {
        CHECK(align_up(17u, 0u) == 17u);
        CHECK(align_up(17u, 1u) == 17u);
        CHECK(align_up(17u, 3u) == 0u);
        CHECK(align_up(std::numeric_limits<size_t>::max(), 64u) == 0u);
        CHECK(!is_aligned(nullptr, 0u));
        CHECK(!is_aligned(nullptr, 3u));
        CHECK(!is_aligned(nullptr, 48u));
        CHECK(is_aligned(nullptr, 1u));
        CHECK(next_pow2(0u) == 1u);
        CHECK(next_pow2(1u) == 1u);
        CHECK(next_pow2(uint32_t{1u} << 31u) == (uint32_t{1u} << 31u));
        CHECK(next_pow2((uint32_t{1u} << 31u) + 1u) == 0u);
        CHECK(next_pow2(std::numeric_limits<uint32_t>::max()) == 0u);
        CHECK(alias_free_row_stride(0u) == 0u);
        CHECK(alias_free_row_stride(std::numeric_limits<size_t>::max()) == 0u);

        // Unsupported ISA override must return false and not disturb active_isa()
        const IsaLevel prev = active_isa();
        if (!isa_supported(IsaLevel::Neon)) {
            CHECK(!set_forced_isa(IsaLevel::Neon));
            CHECK(active_isa() == prev);
        }
        // Bogus enum cast must fail safely
        CHECK(!isa_supported(static_cast<IsaLevel>(99u)));
        CHECK(!set_forced_isa(static_cast<IsaLevel>(99u)));
        CHECK(active_isa() == prev);
    }

    // 1g. ThreadPool & ParallelForFn abuse
    {
        // ThreadPool(0) -> auto hardware concurrency clamped to [1, kMaxThreads]
        {
            ThreadPool tp0(0u, AffinityPolicy::None);
            CHECK(tp0.num_threads() >= 1u && tp0.num_threads() <= ThreadPool::kMaxThreads);
            std::atomic<uint64_t> sum{0u};
            tp0.parallel_for(size_t{0u}, size_t{256u}, [&](size_t b, size_t e) noexcept {
                uint64_t local = 0u;
                for (size_t i = b; i < e; ++i) local += i;
                sum.fetch_add(local, std::memory_order_relaxed);
            });
            CHECK(sum.load() == (255ull * 256ull) / 2ull);
        }

        // ThreadPool(1): 0 helper threads, empty/inverted ranges -> 0 callbacks
        {
            ThreadPool tp1(1u, AffinityPolicy::None);
            CHECK(tp1.num_threads() == 1u);
            uint64_t calls = 0u;
            tp1.parallel_for(size_t{5u}, size_t{5u}, [&](size_t, size_t) noexcept { ++calls; });
            tp1.parallel_for(size_t{10u}, size_t{5u}, [&](size_t, size_t) noexcept { ++calls; });
            tp1.parallel_for(size_t{0u}, [&](size_t, size_t) noexcept { ++calls; });
            CHECK(calls == 0u);

            uint64_t sum = 0u;
            tp1.parallel_for(size_t{3u}, size_t{10u}, [&](uint32_t wid, size_t b, size_t e) noexcept {
                CHECK(wid == 0u);
                for (size_t i = b; i < e; ++i) sum += i;
            });
            CHECK(sum == 42u);
        }

        // Multi-threaded ThreadPool: empty, inverted, single-item, nested re-entrant, all affinities
        static constexpr AffinityPolicy kPolicies[] = {
            AffinityPolicy::None,
            AffinityPolicy::PhysicalFirst,
            AffinityPolicy::Sequential,
        };
        for (AffinityPolicy pol : kPolicies) {
            ThreadPool tp(4u, pol);
            CHECK(tp.num_threads() == 4u);
            std::atomic<uint64_t> bad_calls{0u};
            tp.parallel_for(size_t{7u}, size_t{7u},
                            [&](size_t, size_t) noexcept { bad_calls.fetch_add(1u); });
            tp.parallel_for(size_t{10u}, size_t{5u},
                            [&](size_t, size_t) noexcept { bad_calls.fetch_add(1u); });
            CHECK(bad_calls.load() == 0u);

            // Re-entrant nested parallel_for MUST NOT deadlock!
            std::atomic<uint64_t> nested_sum{0u};
            tp.parallel_for(size_t{0u}, size_t{16u}, [&](size_t b, size_t e) noexcept {
                for (size_t i = b; i < e; ++i) {
                    tp.parallel_for(size_t{0u}, size_t{8u}, [&](size_t ib, size_t ie) noexcept {
                        for (size_t j = ib; j < ie; ++j) {
                            nested_sum.fetch_add(i * 10u + j, std::memory_order_relaxed);
                        }
                    });
                }
            });
            uint64_t expected_nested = 0u;
            for (size_t i = 0u; i < 16u; ++i) {
                for (size_t j = 0u; j < 8u; ++j) {
                    expected_nested += i * 10u + j;
                }
            }
            CHECK(nested_sum.load() == expected_nested);
        }

        // Null ParallelForFn (default and explicit nullptr with threads=8)
        {
            ParallelForFn pf_null{};
            CHECK(!pf_null.enabled());
            CHECK(!static_cast<bool>(pf_null));
            ParallelForFn pf_null8(nullptr, nullptr, 8u);
            CHECK(!pf_null8.enabled());
            uint64_t calls = 0u;
            pf_null8.run(size_t{10u}, size_t{5u}, [&](size_t, size_t) noexcept { ++calls; });
            pf_null8.run(size_t{4u}, size_t{4u}, [&](size_t, size_t) noexcept { ++calls; });
            CHECK(calls == 0u);
            uint64_t sum = 0u;
            pf_null8.run(size_t{0u}, size_t{10u}, [&](uint32_t wid, size_t b, size_t e) noexcept {
                CHECK(wid == 0u);
                for (size_t i = b; i < e; ++i) sum += i;
            });
            CHECK(sum == 45u);
        }

        // Adversarial synchronous ParallelForFn (1-element chunks & reversed chunks)
        // exercised directly AND through Mode 1 + Mode 2 codecs!
        {
            AdversarialDispatchCtx ctx_fwd{0u, 8u};
            AdversarialDispatchCtx ctx_rev{0u, 8u};
            ParallelForFn pf_fwd(&dispatch_single_elem_chunks, &ctx_fwd, 8u);
            ParallelForFn pf_rev(&dispatch_reversed_chunks, &ctx_rev, 8u);

            // Mode 2 with S = 16385 (engages parallel column slabs!) under adversarial pf_fwd / pf_rev
            StreamConfig scfg{};
            scfg.window_size = 32u;
            scfg.packet_bytes = 16385u;
            scfg.parity_field = StreamParityField::GF16;

            std::vector<std::vector<uint8_t>> spkts(32u, std::vector<uint8_t>(scfg.packet_bytes));
            for (uint32_t i = 0u; i < 32u; ++i) {
                fill_deterministic(spkts[i].data(), scfg.packet_bytes, i, 0x1111u);
            }

            Workspace ref_ews(StreamEncoder::required_workspace_bytes(scfg));
            Workspace ref_escr(StreamEncoder::required_scratch_bytes(scfg));
            StreamEncoder ref_enc;
            CHECK(is_ok(ref_enc.reset(scfg, ref_ews)));
            for (uint32_t i = 0u; i < 32u; ++i) {
                CHECK(is_ok(ref_enc.add_source_packet(i, spkts[i].data())));
            }
            const size_t rlen = ref_enc.repair_wire_bytes();
            std::vector<std::vector<uint8_t>> ref_reps(4u, std::vector<uint8_t>(rlen));
            std::vector<uint8_t*> ref_rptrs(4u);
            std::vector<RepairHeader> ref_hdrs(4u);
            for (uint32_t r = 0u; r < 4u; ++r) ref_rptrs[r] = ref_reps[r].data();
            CHECK(is_ok(ref_enc.emit_repair_batch(4u, ref_rptrs.data(), ref_hdrs.data(), ref_escr)));

            for (int mode = 0; mode < 2; ++mode) {
                ParallelForFn& pf = (mode == 0) ? pf_fwd : pf_rev;
                Workspace ews(StreamEncoder::required_workspace_bytes(scfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(scfg));
                StreamEncoder enc;
                CHECK(is_ok(enc.reset(scfg, ews)));
                for (uint32_t i = 0u; i < 32u; ++i) {
                    CHECK(is_ok(enc.add_source_packet(i, spkts[i].data())));
                }
                std::vector<std::vector<uint8_t>> reps(4u, std::vector<uint8_t>(rlen));
                std::vector<uint8_t*> rptrs(4u);
                std::vector<RepairHeader> hdrs(4u);
                for (uint32_t r = 0u; r < 4u; ++r) rptrs[r] = reps[r].data();
                CHECK(is_ok(enc.emit_repair_batch(4u, rptrs.data(), hdrs.data(), escr, pf)));
                for (uint32_t r = 0u; r < 4u; ++r) {
                    CHECK(std::memcmp(&hdrs[r], &ref_hdrs[r], sizeof(RepairHeader)) == 0);
                    CHECK(std::memcmp(reps[r].data(), ref_reps[r].data(), rlen) == 0);
                }

                Workspace dws(StreamDecoder::required_workspace_bytes(scfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(scfg));
                StreamDecoder dec;
                CHECK(is_ok(dec.reset(scfg, dws)));
                for (uint32_t i = 0u; i < 32u; ++i) {
                    if (i < 10u || i >= 14u) {
                        CHECK(is_ok(dec.add_source_packet(i, spkts[i].data(), dscr, pf)));
                    }
                }
                std::vector<const uint8_t*> rcptrs(4u);
                std::vector<size_t> rlens(4u, rlen);
                for (uint32_t r = 0u; r < 4u; ++r) rcptrs[r] = reps[r].data();
                CHECK(is_ok(dec.add_repair_batch(hdrs.data(), rcptrs.data(), rlens.data(), 4u, dscr, pf)));
                for (uint32_t i = 10u; i < 14u; ++i) {
                    CHECK(dec.has_source_packet(i));
                    std::vector<uint8_t> got(scfg.packet_bytes);
                    CHECK(is_ok(dec.copy_source_packet(i, got.data())));
                    CHECK(std::memcmp(got.data(), spkts[i].data(), scfg.packet_bytes) == 0);
                }
            }
            CHECK(ctx_fwd.calls > 0u);
            CHECK(ctx_rev.calls > 0u);
        }
    }

    ++g_sections_passed;
    std::printf("  -> PASS\n");
}

// ============================================================================
// Section 5: StreamEncoder & StreamDecoder Untrusted Wire-Packet Attacks + Guard Pages
// ============================================================================

struct ReentrantCtx {
    StreamDecoder* dec = nullptr;
    Workspace* scr = nullptr;
    Workspace* ws = nullptr;
    uint32_t callbacks = 0u;
    std::vector<uint64_t> seqs;
    bool test_reentrant = false;
    bool unregister_mid = false;
};

void stream_cb_fn(void* user_ctx, uint64_t seq, const uint8_t* /*data*/, size_t /*len*/) noexcept {
    auto* c = static_cast<ReentrantCtx*>(user_ctx);
    ++c->callbacks;
    c->seqs.push_back(seq);
    if (c->test_reentrant && c->dec && c->scr && c->ws) {
        uint8_t dummy[64]{};
        RepairHeader hdr{};
        const uint8_t* ptr = dummy;
        const size_t sz = c->dec->repair_wire_bytes();
        CHECK(c->dec->add_source_packet(seq + 100u, dummy, *c->scr) == Status::InvalidArgument);
        CHECK(c->dec->add_repair_packet(hdr, dummy, sz, *c->scr) == Status::InvalidArgument);
        CHECK(c->dec->add_repair_batch(&hdr, &ptr, &sz, 1u, *c->scr) == Status::InvalidArgument);
        CHECK(c->dec->reset(c->dec->config(), *c->ws) == Status::InvalidArgument);
    }
    if (c->unregister_mid && c->dec) {
        c->dec->set_recover_callback({});
    }
}

void test_stream_adversarial() {
    std::printf("[5/11] StreamEncoder & StreamDecoder Untrusted Wire Attacks & Guard Pages...\n");

    // 5a. Invalid StreamConfig matrix
    {
        Workspace ws(4096u);
        StreamEncoder enc;
        StreamDecoder dec;

        auto expect_bad_cfg = [&](const StreamConfig& c) {
            CHECK(!validate_stream_config(c));
            CHECK(StreamEncoder::required_workspace_bytes(c) == 0u);
            CHECK(StreamEncoder::required_scratch_bytes(c) == 0u);
            CHECK(StreamDecoder::required_workspace_bytes(c) == 0u);
            CHECK(StreamDecoder::required_scratch_bytes(c) == 0u);
            CHECK(enc.reset(c, ws) == Status::InvalidArgument);
            CHECK(dec.reset(c, ws) == Status::InvalidArgument);
        };

        for (uint32_t bad_w : {0u, 1u, 15u, 16385u, std::numeric_limits<uint32_t>::max()}) {
            StreamConfig c{};
            c.window_size = bad_w;
            expect_bad_cfg(c);
        }
        for (size_t bad_s : {size_t{0u}, std::numeric_limits<size_t>::max(),
                             std::numeric_limits<size_t>::max() - 1u}) {
            StreamConfig c{};
            c.packet_bytes = bad_s;
            expect_bad_cfg(c);
        }
        // Huge packet_bytes passing validate_stream_config but overflowing sizing -> InvalidSize
        {
            StreamConfig c{};
            c.packet_bytes = std::numeric_limits<size_t>::max() / 8u;
            CHECK(StreamEncoder::required_workspace_bytes(c) == 0u);
            CHECK(StreamDecoder::required_workspace_bytes(c) == 0u);
            CHECK(enc.reset(c, ws) == Status::InvalidSize);
            CHECK(dec.reset(c, ws) == Status::InvalidSize);
        }
        for (uint8_t bad_f : {uint8_t{2u}, uint8_t{255u}}) {
            StreamConfig c{};
            c.parity_field = static_cast<StreamParityField>(bad_f);
            expect_bad_cfg(c);
        }
        for (uint8_t bad_sch : {uint8_t{2u}, uint8_t{255u}}) {
            StreamConfig c{};
            c.chunk_schedule = static_cast<StreamChunkSchedule>(bad_sch);
            expect_bad_cfg(c);
        }
        for (uint32_t bad_eq : {kStreamMaxActiveRepairs + 1u, std::numeric_limits<uint32_t>::max()}) {
            StreamConfig c{};
            c.decoder_max_active_repairs = bad_eq;
            expect_bad_cfg(c);
        }
        for (uint32_t bad_hw : {0u, 5u, 100000u, std::numeric_limits<uint32_t>::max()}) {
            StreamConfig c{};
            c.decoder_history_windows = bad_hw;
            expect_bad_cfg(c);
        }
        for (uint32_t bad_chunk : {0u, 1u, 8u, 15u, 24u, 48u, 512u,
                                   std::numeric_limits<uint32_t>::max()}) {
            StreamConfig c{};
            c.max_chunk_size = bad_chunk;
            expect_bad_cfg(c);
        }
    }

    // 5b. Calls before reset() & undersized workspace/scratch across 64B offsets
    {
        StreamEncoder enc;
        StreamDecoder dec;
        Workspace scr(4096u);
        uint8_t buf[64]{};
        uint8_t* ptrs[1] = {buf};
        const uint8_t* cptrs[1] = {buf};
        RepairHeader hdr{};
        const size_t sz = 64u;

        CHECK(!enc.initialized());
        CHECK(enc.add_source_packet(0u, buf) == Status::InvalidArgument);
        CHECK(enc.advance_window(1u) == Status::InvalidArgument);
        CHECK(enc.emit_repair(buf, &hdr, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_batch(1u, ptrs, &hdr, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_batch(0u, nullptr, nullptr, scr) == Status::InvalidArgument);

        CHECK(!dec.initialized());
        CHECK(dec.add_source_packet(0u, buf, scr) == Status::InvalidArgument);
        CHECK(dec.add_repair_packet(hdr, buf, sz, scr) == Status::InvalidArgument);
        CHECK(dec.add_repair_batch(&hdr, cptrs, &sz, 1u, scr) == Status::InvalidArgument);
        CHECK(dec.add_repair_batch(nullptr, nullptr, nullptr, 0u, scr) == Status::InvalidArgument);
        CHECK(dec.copy_source_packet(0u, buf) == Status::InvalidArgument);
        CHECK(!dec.has_source_packet(0u));
        CHECK(!dec.pop_recovered(nullptr, nullptr));
        CHECK(dec.pending_recovered_count() == 0u);
        CHECK(dec.active_equation_count() == 0u);
        CHECK(dec.unresolved_erasure_count() == 0u);

        StreamConfig cfg{};
        cfg.window_size = 32u;
        cfg.packet_bytes = 37u;
        const size_t ews_req = StreamEncoder::required_workspace_bytes(cfg);
        const size_t dws_req = StreamDecoder::required_workspace_bytes(cfg);

        Workspace live_ews(ews_req), live_dws(dws_req);
        CHECK(is_ok(enc.reset(cfg, live_ews)));
        CHECK(is_ok(dec.reset(cfg, live_dws)));

        for (size_t bad_cap : {size_t{0u}, size_t{1u}, size_t{63u}}) {
            Workspace tiny(bad_cap);
            CHECK(enc.reset(cfg, tiny) == Status::WorkspaceTooSmall);
            CHECK(dec.reset(cfg, tiny) == Status::WorkspaceTooSmall);
            CHECK(enc.initialized() && dec.initialized());
        }

        // Exact tight workspace minus 1 byte
        {
            Workspace p_e(ews_req), p_d(dws_req);
            StreamEncoder pe;
            StreamDecoder pd;
            CHECK(is_ok(pe.reset(cfg, p_e)));
            CHECK(is_ok(pd.reset(cfg, p_d)));
            std::vector<uint8_t> raw_e(p_e.used() + 128u), raw_d(p_d.used() + 128u);
            Workspace be = Workspace::from_external(raw_e.data(), raw_e.size());
            Workspace bd = Workspace::from_external(raw_d.data(), raw_d.size());
            Workspace se = Workspace::from_external(be.data(), p_e.used() - 1u);
            Workspace sd = Workspace::from_external(bd.data(), p_d.used() - 1u);
            CHECK(enc.reset(cfg, se) == Status::WorkspaceTooSmall);
            CHECK(dec.reset(cfg, sd) == Status::WorkspaceTooSmall);
            CHECK(se.used() == 0u && sd.used() == 0u);
        }
    }

    // 5c. StreamEncoder edge cases: 0 sources, count=0, nulls, bad seq, rollover (32768 & UINT32_MAX & kStreamMaxSequence)
    {
        StreamConfig cfg{};
        cfg.window_size = 32u;
        cfg.packet_bytes = 29u;
        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        CHECK(is_ok(enc.reset(cfg, ews)));

        const size_t rlen = enc.repair_wire_bytes();
        std::vector<uint8_t> pkt(cfg.packet_bytes, 0x11u);
        std::vector<uint8_t> rep(rlen, 0xCCu);
        RepairHeader hdr{};
        uint8_t* rptrs[2] = {rep.data(), nullptr};

        CHECK(enc.emit_repair(rep.data(), &hdr, escr) == Status::NeedMorePackets);
        CHECK(is_ok(enc.emit_repair_batch(0u, nullptr, nullptr, escr)));
        CHECK(enc.add_source_packet(0u, nullptr) == Status::InvalidArgument);
        CHECK(enc.add_source_packet(kStreamMaxSequence + 1u, pkt.data()) == Status::InvalidArgument);
        CHECK(enc.add_source_packet(std::numeric_limits<uint64_t>::max(), pkt.data()) ==
              Status::InvalidArgument);
        CHECK(is_ok(enc.advance_window(0u)));

        CHECK(is_ok(enc.add_source_packet(10u, pkt.data())));
        CHECK(enc.add_source_packet(10u, pkt.data()) == Status::InvalidArgument);  // duplicate seq
        CHECK(enc.add_source_packet(9u, pkt.data()) == Status::InvalidArgument);   // backward seq
        CHECK(enc.add_source_packet(12u, pkt.data()) == Status::InvalidArgument);  // skipped seq

        CHECK(enc.emit_repair(nullptr, &hdr, escr) == Status::InvalidArgument);
        CHECK(enc.emit_repair(rep.data(), nullptr, escr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_batch(2u, nullptr, &hdr, escr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_batch(2u, rptrs, nullptr, escr) == Status::InvalidArgument);
        RepairHeader hdrs[2]{};
        CHECK(enc.emit_repair_batch(2u, rptrs, hdrs, escr) == Status::InvalidArgument);

        // Undersized scratch on emit_repair
        Workspace zero_scr(0u);
        CHECK(enc.emit_repair(rep.data(), &hdr, zero_scr) == Status::WorkspaceTooSmall);

        // advance_window past win_end empties window -> NeedMorePackets
        CHECK(is_ok(enc.advance_window(999u)));
        CHECK(enc.active_window_count() == 0u);
        CHECK(enc.emit_repair(rep.data(), &hdr, escr) == Status::NeedMorePackets);

        // Ring rollovers: crossing 32768, crossing UINT32_MAX (2^32), and near kStreamMaxSequence
        static constexpr uint64_t kRolloverBases[] = {
            32750ull,
            0xFFFFFFF0ull,
            kStreamMaxSequence - 40ull,
        };
        for (uint64_t base : kRolloverBases) {
            ews.reset();
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            CHECK(is_ok(enc.reset(cfg, ews)));
            CHECK(is_ok(dec.reset(cfg, dws)));

            std::vector<std::vector<uint8_t>> pkts(41u, std::vector<uint8_t>(cfg.packet_bytes));
            for (uint64_t i = 0u; i <= 40u; ++i) {
                fill_deterministic(pkts[i].data(), cfg.packet_bytes, base + i, 0xB000ull);
                CHECK(is_ok(enc.add_source_packet(base + i, pkts[i].data())));
                if (i != 15u && i != 20u && i != 25u) {
                    CHECK(is_ok(dec.add_source_packet(base + i, pkts[i].data(), dscr)));
                }
            }
            if (base == kStreamMaxSequence - 40ull) {
                CHECK(enc.add_source_packet(kStreamMaxSequence + 1u, pkt.data()) ==
                      Status::InvalidArgument);
            }
            for (int r = 0; r < 3; ++r) {
                CHECK(is_ok(enc.emit_repair(rep.data(), &hdr, escr)));
                CHECK(is_ok(dec.add_repair_packet(hdr, rep.data(), rlen, dscr)));
            }
            for (uint64_t lost : {15u, 20u, 25u}) {
                CHECK(dec.has_source_packet(base + lost));
                std::vector<uint8_t> got(cfg.packet_bytes);
                CHECK(is_ok(dec.copy_source_packet(base + lost, got.data())));
                CHECK(std::memcmp(got.data(), pkts[lost].data(), cfg.packet_bytes) == 0);
            }
        }

        // Direct-wire misaligned destination stress (#363 P2 #6):
        // GF16 S=127 (plane=64B -> wire=128B) & GF32 S=253 (plane=64B -> wire=256B),
        // committed chunk (16 pkts) + live tail (4 pkts), every destination offset 1..63 + canaries!
        {
            const std::vector<IsaLevel> host_isas = host_supported_isas();
            struct DirectCase {
                StreamParityField field;
                size_t S;
            };
            static constexpr DirectCase kDirectCases[] = {
                {StreamParityField::GF16, 127u},
                {StreamParityField::GF32, 253u},
            };
            for (const DirectCase& dc : kDirectCases) {
                StreamConfig dcfg{};
                dcfg.window_size = 64u;
                dcfg.packet_bytes = dc.S;
                dcfg.parity_field = dc.field;
                const size_t dwlen = stream_repair_wire_bytes(dc.S, dc.field);

                std::vector<std::vector<uint8_t>> dpkts(20u, std::vector<uint8_t>(dc.S));
                for (uint32_t i = 0u; i < 20u; ++i) {
                    fill_deterministic(dpkts[i].data(), dc.S, i, 0xD170ull + dc.S);
                }

                // Check every offset 1..63 with tight 16B sentinel canaries on both sides
                Workspace dews(StreamEncoder::required_workspace_bytes(dcfg));
                Workspace descr(StreamEncoder::required_scratch_bytes(dcfg));
                StreamEncoder denc;
                CHECK(is_ok(denc.reset(dcfg, dews)));
                for (uint64_t i = 0u; i < 20u; ++i) {
                    CHECK(is_ok(denc.add_source_packet(i, dpkts[i].data())));
                }
                for (size_t off = 1u; off <= 63u; ++off) {
                    static constexpr size_t kCan = 16u;
                    alignas(64) uint8_t raw_b[4u][512u];
                    uint8_t* ptrs[4u]{};
                    RepairHeader dhdrs[4u]{};
                    for (size_t r = 0u; r < 4u; ++r) {
                        std::memset(raw_b[r], 0xA5, sizeof(raw_b[r]));
                        ptrs[r] = raw_b[r] + 64u + off;  // exact addr % 64 == off, >= 64B prefix
                    }
                    CHECK(is_ok(denc.emit_repair_batch(4u, ptrs, dhdrs, descr)));
                    std::vector<uint8_t> expect;
                    for (size_t r = 0u; r < 4u; ++r) {
                        // Verify pre- and post-canaries completely untouched
                        for (size_t c = 0u; c < kCan; ++c) {
                            CHECK(ptrs[r][-static_cast<ptrdiff_t>(1u + c)] == 0xA5u);
                            CHECK(ptrs[r][dwlen + c] == 0xA5u);
                        }
                        compute_stream_oracle_repair(dhdrs[r], dc.S, dc.field, dpkts, 0u, expect);
                        CHECK(expect.size() == dwlen);
                        CHECK(std::memcmp(ptrs[r], expect.data(), dwlen) == 0);
                    }
                }

                // Also verify OS mprotect(PROT_NONE) head & tail guard pages across all host ISAs
                for (IsaLevel isa : host_isas) {
                    ScopedIsaOverride guard_isa(isa);
                    CHECK(guard_isa.applied());
                    for (GuardSide side : {GuardSide::Head, GuardSide::Tail}) {
                        dews.reset();
                        CHECK(is_ok(denc.reset(dcfg, dews)));
                        for (uint64_t i = 0u; i < 20u; ++i) {
                            GuardedBuf sg(dc.S, side);
                            std::memcpy(sg.data(), dpkts[i].data(), dc.S);
                            CHECK(is_ok(denc.add_source_packet(i, sg.data())));
                        }
                        std::vector<GuardedBuf> rg;
                        rg.reserve(4u);
                        uint8_t* rps[4u]{};
                        RepairHeader dhdrs[4u]{};
                        for (size_t r = 0u; r < 4u; ++r) {
                            rg.emplace_back(dwlen, side);
                            rps[r] = rg.back().data();
                        }
                        CHECK(is_ok(denc.emit_repair_batch(4u, rps, dhdrs, descr)));
                        std::vector<uint8_t> expect;
                        for (size_t r = 0u; r < 4u; ++r) {
                            compute_stream_oracle_repair(dhdrs[r], dc.S, dc.field, dpkts, 0u, expect);
                            CHECK(std::memcmp(rps[r], expect.data(), dwlen) == 0);
                        }
                    }
                }
            }
        }

        // Move & self-move
        StreamEncoder e2(std::move(enc));
        CHECK(!enc.initialized() && e2.initialized());
        self_move_assign(e2);
        CHECK(e2.initialized());
    }

    // 5d. Malicious RepairHeaders & division-by-zero coordinate collision attacks (GF16 & GF32)
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 33u;  // odd S!
        cfg.parity_field = field;
        cfg.decoder_history_windows = 2u;

        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        StreamDecoder dec;
        ReentrantCtx rctx{&dec, &dscr, &dws, 0u, {}, false, false};
        CHECK(is_ok(dec.reset(cfg, dws, StreamRecoverCallback{&stream_cb_fn, &rctx})));

        const size_t rlen = dec.repair_wire_bytes();
        const uint16_t ok_flags = stream_parity_field_flags(field);
        const uint32_t ok_coord = stream_repair_coord(0u, field, 1u);
        std::vector<uint8_t> zeros(rlen, 0u);
        std::vector<uint8_t> nonzeros(rlen, 0x5Au);

        // Seed known packets [10..20)
        std::vector<std::vector<uint8_t>> pkts(100u, std::vector<uint8_t>(cfg.packet_bytes));
        for (uint32_t i = 0u; i < 100u; ++i) {
            fill_deterministic(pkts[i].data(), cfg.packet_bytes, i, 0xC000ull);
        }
        for (uint64_t s = 10u; s < 20u; ++s) {
            if (s != 15u) {
                CHECK(is_ok(dec.add_source_packet(s, pkts[s].data(), dscr)));
            }
        }

        auto mk_hdr = [&](uint64_t ws, uint64_t we, uint32_t coord,
                          uint16_t flags, uint16_t resv) -> RepairHeader {
            return RepairHeader{ws, we, 0u, coord, flags, resv};
        };

        // 1) win_start > win_end_exclusive
        CHECK(dec.add_repair_packet(mk_hdr(20u, 10u, ok_coord, ok_flags, 0u),
                                    zeros.data(), rlen, dscr) == Status::InvalidArgument);
        // 2) win_start == win_end_exclusive (non-zero -> error; zero -> ok)
        CHECK(dec.add_repair_packet(mk_hdr(15u, 15u, ok_coord, ok_flags, 0u),
                                    nonzeros.data(), rlen, dscr) == Status::InvalidArgument);
        CHECK(is_ok(dec.add_repair_packet(mk_hdr(15u, 15u, ok_coord, ok_flags, 0u),
                                          zeros.data(), rlen, dscr)));
        // 3) win_end - win_start > W
        CHECK(dec.add_repair_packet(mk_hdr(10u, 10u + cfg.window_size + 1u, ok_coord, ok_flags, 0u),
                                    zeros.data(), rlen, dscr) == Status::InvalidArgument);
        // 4) win_end wraparound (UINT64_MAX - 5 .. 5)
        CHECK(dec.add_repair_packet(
                  mk_hdr(std::numeric_limits<uint64_t>::max() - 5u, 5u, ok_coord, ok_flags, 0u),
                  zeros.data(), rlen, dscr) == Status::InvalidArgument);
        // 5) Wrong field flag, bogus flag bits, non-zero reserved
        CHECK(dec.add_repair_packet(
                  mk_hdr(10u, 20u, ok_coord, ok_flags ^ kRepairFlagParityGf32, 0u),
                  zeros.data(), rlen, dscr) == Status::InvalidArgument);
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, ok_coord, ok_flags | 0x0002u, 0u),
                                    zeros.data(), rlen, dscr) == Status::InvalidArgument);
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, ok_coord, ok_flags, 1u),
                                    zeros.data(), rlen, dscr) == Status::InvalidArgument);
        // 6) Wrong wire_len (0, rlen - 1, rlen + 1, SIZE_MAX) & null ptr
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, ok_coord, ok_flags, 0u),
                                    nullptr, rlen, dscr) == Status::InvalidArgument);
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, ok_coord, ok_flags, 0u),
                                    zeros.data(), 0u, dscr) == Status::InvalidSize);
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, ok_coord, ok_flags, 0u),
                                    zeros.data(), rlen - 1u, dscr) == Status::InvalidSize);
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, ok_coord, ok_flags, 0u),
                                    zeros.data(), rlen + 1u, dscr) == Status::InvalidSize);
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, ok_coord, ok_flags, 0u),
                                    zeros.data(), std::numeric_limits<size_t>::max(), dscr) ==
              Status::InvalidSize);

        // 7) Division-by-zero attacks: repair_coord colliding with source subspace V_15 (x_r == y_seq)!
        //    - start, middle (erased seq 15!), end of [10, 20)
        for (uint32_t bad_c : {10u, 15u, 19u}) {
            CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, bad_c, ok_flags, 0u),
                                        nonzeros.data(), rlen, dscr) == Status::InvalidArgument);
        }
        //    - Wraparound window across 32768: [32760, 32780) collides with BOTH 32765 AND 3!
        for (uint32_t bad_c : {32760u, 32765u, 32767u, 0u, 3u, 11u}) {
            CHECK(dec.add_repair_packet(mk_hdr(32760u, 32780u, bad_c, ok_flags, 0u),
                                        nonzeros.data(), rlen, dscr) == Status::InvalidArgument);
        }
        //    - Out-of-field repair_coord
        const uint32_t field_oob = (field == StreamParityField::GF16) ? 65536u : kMaxDomainSize;
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, field_oob, ok_flags, 0u),
                                    nonzeros.data(), rlen, dscr) == Status::InvalidArgument);
        CHECK(dec.add_repair_packet(mk_hdr(10u, 20u, std::numeric_limits<uint32_t>::max(),
                                           ok_flags, 0u),
                                    nonzeros.data(), rlen, dscr) == Status::InvalidArgument);

        //    - Non-colliding V_15 repair_coord (e.g. coord = 0 for window [10, 20)):
        //      must NOT divide by zero even when solving legitimately!
        {
            const RepairHeader v15_hdr = mk_hdr(10u, 20u, 0u, ok_flags, 0u);
            std::vector<uint8_t> v15_rep;
            compute_stream_oracle_repair(v15_hdr, cfg.packet_bytes, field, pkts, 0u, v15_rep);
            CHECK(is_ok(dec.add_repair_packet(v15_hdr, v15_rep.data(), v15_rep.size(), dscr)));
            CHECK(dec.has_source_packet(15u));
            std::vector<uint8_t> got(cfg.packet_bytes);
            CHECK(is_ok(dec.copy_source_packet(15u, got.data())));
            CHECK(std::memcmp(got.data(), pkts[15].data(), cfg.packet_bytes) == 0);
        }

        // 8) Forged / contradictory payloads:
        //    (a) Bad odd-S padding on singleton recovery -> InvalidArgument, 0 recoveries emitted!
        {
            // seq 25 is unknown; [25, 26) singleton with non-zero byte in final padding byte!
            const RepairHeader h_pad = mk_hdr(25u, 26u, ok_coord, ok_flags, 0u);
            const size_t l_bytes = stream_plane_bytes(cfg.packet_bytes, field);
            // Forge D'[25] having non-zero padding byte at last byte of last plane,
            // then divide by (x_r ^ y_25) to form forged wire repair!
            std::vector<uint8_t> bad_wire(rlen, 0u);
            if (field == StreamParityField::GF16) {
                const uint16_t d = static_cast<uint16_t>(
                    omega16(static_cast<uint16_t>(ok_coord)) ^ stream_source_elem_gf16(25u));
                const uint16_t forged_val = gf16_mul_log(0xFF00u, gf16_inv_log(d));  // P1[last]=0xFF (padding!)
                bad_wire[l_bytes - 1u] = static_cast<uint8_t>(forged_val & 0xFFu);
                bad_wire[2u * l_bytes - 1u] = static_cast<uint8_t>((forged_val >> 8u) & 0xFFu);
            } else {
                const uint32_t d = omega32(ok_coord) ^ stream_source_elem_gf32(25u);
                const uint32_t forged_val = gf32_mul_log(0xFF000000u, gf32_inv_log(d));  // P3[last]=0xFF!
                for (uint32_t q = 0u; q < 4u; ++q) {
                    bad_wire[static_cast<size_t>(q) * l_bytes + (l_bytes - 1u)] =
                        static_cast<uint8_t>((forged_val >> (8u * q)) & 0xFFu);
                }
            }
            const uint32_t cb_before = rctx.callbacks;
            CHECK(dec.add_repair_packet(h_pad, bad_wire.data(), rlen, dscr) ==
                  Status::InvalidArgument);
            CHECK(!dec.has_source_packet(25u));
            CHECK(rctx.callbacks == cb_before);
        }

        //    (b)-(f) Strict wire-consistency (verify_wire_consistency == true) contradiction checks:
        CHECK(is_ok(dec.set_verify_wire_consistency(true)));

        //    (b) Conflicting singletons in a batch (seq 30 unknown) -> InvalidArgument, 0 emitted!
        {
            const RepairHeader h1 = mk_hdr(30u, 31u, stream_repair_coord(1u, field, 1u), ok_flags, 0u);
            const RepairHeader h2 = mk_hdr(30u, 31u, stream_repair_coord(2u, field, 1u), ok_flags, 0u);
            std::vector<uint8_t> r1, r2;
            compute_stream_oracle_repair(h1, cfg.packet_bytes, field, pkts, 0u, r1);
            compute_stream_oracle_repair(h2, cfg.packet_bytes, field, pkts, 0u, r2);
            r2[0] ^= 0x01u;  // corrupt 1 byte!
            const RepairHeader hdrs[2] = {h1, h2};
            const uint8_t* ptrs[2] = {r1.data(), r2.data()};
            const size_t lens[2] = {rlen, rlen};
            const uint32_t cb_before = rctx.callbacks;
            CHECK(dec.add_repair_batch(hdrs, ptrs, lens, 2u, dscr) == Status::InvalidArgument);
            CHECK(!dec.has_source_packet(30u));
            CHECK(rctx.callbacks == cb_before);
        }

        //    (c) Conflicting multi-unknown overdetermined 3-eqs on 2 unknowns {40, 41} -> InvalidArgument, 0 emitted!
        {
            const RepairHeader h1 = mk_hdr(40u, 42u, stream_repair_coord(10u, field, 1u), ok_flags, 0u);
            const RepairHeader h2 = mk_hdr(40u, 42u, stream_repair_coord(11u, field, 1u), ok_flags, 0u);
            const RepairHeader h3 = mk_hdr(40u, 42u, stream_repair_coord(12u, field, 1u), ok_flags, 0u);
            std::vector<uint8_t> r1, r2, r3;
            compute_stream_oracle_repair(h1, cfg.packet_bytes, field, pkts, 0u, r1);
            compute_stream_oracle_repair(h2, cfg.packet_bytes, field, pkts, 0u, r2);
            compute_stream_oracle_repair(h3, cfg.packet_bytes, field, pkts, 0u, r3);
            r3[0] ^= 0x7Fu;
            const RepairHeader hdrs[3] = {h1, h2, h3};
            const uint8_t* ptrs[3] = {r1.data(), r2.data(), r3.data()};
            const size_t lens[3] = {rlen, rlen, rlen};
            const uint32_t cb_before = rctx.callbacks;
            CHECK(dec.add_repair_batch(hdrs, ptrs, lens, 3u, dscr) == Status::InvalidArgument);
            CHECK(!dec.has_source_packet(40u) && !dec.has_source_packet(41u));
            CHECK(rctx.callbacks == cb_before);
        }

        //    (d) Conflicting same-coord cycle: [50,52), [52,54), [50,54) at SAME repair_coord!
        {
            const uint32_t cyc_c = stream_repair_coord(20u, field, 1u);
            const RepairHeader ha = mk_hdr(50u, 52u, cyc_c, ok_flags, 0u);
            const RepairHeader hb = mk_hdr(52u, 54u, cyc_c, ok_flags, 0u);
            const RepairHeader hc = mk_hdr(50u, 54u, cyc_c, ok_flags, 0u);
            std::vector<uint8_t> ra, rb, rc;
            compute_stream_oracle_repair(ha, cfg.packet_bytes, field, pkts, 0u, ra);
            compute_stream_oracle_repair(hb, cfg.packet_bytes, field, pkts, 0u, rb);
            compute_stream_oracle_repair(hc, cfg.packet_bytes, field, pkts, 0u, rc);
            rc[1] ^= 0x42u;  // breaks ra ^ rb == rc!
            const RepairHeader hdrs[3] = {ha, hb, hc};
            const uint8_t* ptrs[3] = {ra.data(), rb.data(), rc.data()};
            const size_t lens[3] = {rlen, rlen, rlen};
            const uint32_t cb_before = rctx.callbacks;
            CHECK(dec.add_repair_batch(hdrs, ptrs, lens, 3u, dscr) == Status::InvalidArgument);
            CHECK(rctx.callbacks == cb_before);
            for (uint64_t s = 50u; s < 54u; ++s) {
                CHECK(!dec.has_source_packet(s));
            }
        }

        //    (e) Mixed valid + forged batch: valid component {60} + forged component {70, 71}
        {
            const RepairHeader hv = mk_hdr(60u, 61u, stream_repair_coord(30u, field, 1u), ok_flags, 0u);
            const RepairHeader hf1 = mk_hdr(70u, 71u, stream_repair_coord(31u, field, 1u), ok_flags, 0u);
            const RepairHeader hf2 = mk_hdr(70u, 71u, stream_repair_coord(32u, field, 1u), ok_flags, 0u);
            std::vector<uint8_t> rv, rf1, rf2;
            compute_stream_oracle_repair(hv, cfg.packet_bytes, field, pkts, 0u, rv);
            compute_stream_oracle_repair(hf1, cfg.packet_bytes, field, pkts, 0u, rf1);
            compute_stream_oracle_repair(hf2, cfg.packet_bytes, field, pkts, 0u, rf2);
            rf2[0] ^= 0x80u;
            const RepairHeader hdrs[3] = {hv, hf1, hf2};
            const uint8_t* ptrs[3] = {rv.data(), rf1.data(), rf2.data()};
            const size_t lens[3] = {rlen, rlen, rlen};
            CHECK(dec.add_repair_batch(hdrs, ptrs, lens, 3u, dscr) == Status::InvalidArgument);
            // Disputed seq 70 MUST NOT be emitted; retained valid history (10..19) uncorrupted!
            CHECK(!dec.has_source_packet(70u));
            for (uint64_t s = 10u; s < 20u; ++s) {
                CHECK(dec.has_source_packet(s));
                std::vector<uint8_t> got(cfg.packet_bytes);
                CHECK(is_ok(dec.copy_source_packet(s, got.data())));
                CHECK(std::memcmp(got.data(), pkts[s].data(), cfg.packet_bytes) == 0);
            }
        }

        //    (f) Huge seq jump (+1,000,000) with forged contradictory pair -> MUST roll back eviction,
        //        leaving pre-jump retained history [10..20) 100% intact!
        {
            const uint64_t jump_seq = 1000000ull;
            const RepairHeader hj1 =
                mk_hdr(jump_seq, jump_seq + 1u, stream_repair_coord(40u, field, 1u), ok_flags, 0u);
            const RepairHeader hj2 =
                mk_hdr(jump_seq, jump_seq + 1u, stream_repair_coord(41u, field, 1u), ok_flags, 0u);
            std::vector<uint8_t> rj1(rlen, 0u), rj2(rlen, 0u);
            rj2[0] = 0x01u;  // contradicts rj1 (zero) on jump_seq!
            const RepairHeader hdrs[2] = {hj1, hj2};
            const uint8_t* ptrs[2] = {rj1.data(), rj2.data()};
            const size_t lens[2] = {rlen, rlen};
            const uint32_t cb_before = rctx.callbacks;
            CHECK(dec.add_repair_batch(hdrs, ptrs, lens, 2u, dscr) == Status::InvalidArgument);
            CHECK(rctx.callbacks == cb_before);
            CHECK(!dec.has_source_packet(jump_seq));
            for (uint64_t s = 10u; s < 20u; ++s) {
                CHECK(dec.has_source_packet(s));
                std::vector<uint8_t> got(cfg.packet_bytes);
                CHECK(is_ok(dec.copy_source_packet(s, got.data())));
                CHECK(std::memcmp(got.data(), pkts[s].data(), cfg.packet_bytes) == 0);
            }
        }

        //    (g) Conflicting add_source_packet duplicate with DIFFERENT bytes on already-known seq 12:
        //        - Default verify_wire_consistency == false: O(1) Status::Ok preserving original bytes.
        //        - Opt-in verify_wire_consistency == true: Status::InvalidArgument preserving original bytes.
        {
            std::vector<uint8_t> forged_12 = pkts[12];
            forged_12[0] ^= 0xFFu;
            std::vector<uint8_t> got(cfg.packet_bytes);

            CHECK(is_ok(dec.set_verify_wire_consistency(false)));
            CHECK(dec.add_source_packet(12u, forged_12.data(), dscr) == Status::Ok);
            CHECK(is_ok(dec.copy_source_packet(12u, got.data())));
            CHECK(std::memcmp(got.data(), pkts[12].data(), cfg.packet_bytes) == 0);

            CHECK(is_ok(dec.set_verify_wire_consistency(true)));
            const Status dup_st = dec.add_source_packet(12u, forged_12.data(), dscr);
            CHECK(is_ok(dec.copy_source_packet(12u, got.data())));
            CHECK(std::memcmp(got.data(), pkts[12].data(), cfg.packet_bytes) == 0);
            CHECK(dup_st == Status::InvalidArgument);
            CHECK(is_ok(dec.set_verify_wire_consistency(false)));
        }

        //    (h) Re-entrancy guard inside StreamRecoverCallback + mid-callback unregister
        {
            rctx.test_reentrant = true;
            rctx.unregister_mid = true;
            const RepairHeader hr = mk_hdr(80u, 81u, stream_repair_coord(50u, field, 1u), ok_flags, 0u);
            std::vector<uint8_t> rr;
            compute_stream_oracle_repair(hr, cfg.packet_bytes, field, pkts, 0u, rr);
            CHECK(is_ok(dec.add_repair_packet(hr, rr.data(), rr.size(), dscr)));
            CHECK(dec.has_source_packet(80u));
            rctx.test_reentrant = false;
            rctx.unregister_mid = false;
        }

        //    (i) Overlapping multi-block staircase with non-colliding V_15 repair_coords
        //        where Block 1's repair_coord equals an erased source in Block 2 (and vice versa):
        //        must NOT trigger division-by-zero in Stage 3 Schur/staircase solver!
        {
            Workspace ov_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace ov_scr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder ov_dec;
            CHECK(is_ok(ov_dec.reset(cfg, ov_ws)));

            // Deliver all packets in [0, 40) EXCEPT unknowns {5, 6, 25, 26}
            for (uint64_t s = 0u; s < 40u; ++s) {
                if (s != 5u && s != 6u && s != 25u && s != 26u) {
                    CHECK(is_ok(ov_dec.add_source_packet(s, pkts[s].data(), ov_scr)));
                }
            }
            // Repair 1 & 2 on [20, 40) (unknowns {25, 26}) using V_15 coords 5 and 6 (unknowns of block 2!)
            // Repair 3 & 4 on [0, 30)  (unknowns {5, 6, 25, 26}) using V_15 coords 35 and 36 (outside [0, 30)!)
            const RepairHeader ov_hdrs[4] = {
                mk_hdr(0u, 30u, 35u, ok_flags, 0u),
                mk_hdr(0u, 30u, 36u, ok_flags, 0u),
                mk_hdr(20u, 40u, 5u, ok_flags, 0u),
                mk_hdr(20u, 40u, 6u, ok_flags, 0u),
            };
            std::vector<std::vector<uint8_t>> ov_reps(4u);
            const uint8_t* ov_ptrs[4]{};
            const size_t ov_lens[4] = {rlen, rlen, rlen, rlen};
            for (int k = 0; k < 4; ++k) {
                compute_stream_oracle_repair(ov_hdrs[k], cfg.packet_bytes, field, pkts, 0u, ov_reps[k]);
                ov_ptrs[k] = ov_reps[k].data();
            }
            CHECK(is_ok(ov_dec.add_repair_batch(ov_hdrs, ov_ptrs, ov_lens, 4u, ov_scr)));
            for (uint64_t u : {5ull, 6ull, 25ull, 26ull}) {
                CHECK(ov_dec.has_source_packet(u));
                std::vector<uint8_t> got(cfg.packet_bytes);
                CHECK(is_ok(ov_dec.copy_source_packet(u, got.data())));
                CHECK(std::memcmp(got.data(), pkts[u].data(), cfg.packet_bytes) == 0);
            }

            // Undersized scratch on StreamDecoder add_repair_packet & add_source_packet
            // (with active equation!) must fail cleanly and allow exact retry!
            Workspace tiny_scr(63u);
            const RepairHeader h_hold =
                mk_hdr(45u, 47u, stream_repair_coord(60u, field, 1u), ok_flags, 0u);
            std::vector<uint8_t> r_hold;
            compute_stream_oracle_repair(h_hold, cfg.packet_bytes, field, pkts, 0u, r_hold);
            CHECK(ov_dec.add_repair_packet(h_hold, r_hold.data(), rlen, tiny_scr) ==
                  Status::WorkspaceTooSmall);
            CHECK(is_ok(ov_dec.add_repair_packet(h_hold, r_hold.data(), rlen, ov_scr)));
            CHECK(ov_dec.active_equation_count() == 1u);
            CHECK(ov_dec.add_source_packet(45u, pkts[45].data(), tiny_scr) ==
                  Status::WorkspaceTooSmall);
            CHECK(!ov_dec.has_source_packet(45u));
            CHECK(is_ok(ov_dec.add_source_packet(45u, pkts[45].data(), ov_scr)));
            CHECK(ov_dec.has_source_packet(45u) && ov_dec.has_source_packet(46u));
            std::vector<uint8_t> got46(cfg.packet_bytes);
            CHECK(is_ok(ov_dec.copy_source_packet(46u, got46.data())));
            CHECK(std::memcmp(got46.data(), pkts[46].data(), cfg.packet_bytes) == 0);
        }
    }

    // 5e. Mode 2 OS mprotect(PROT_NONE) guard-page sweep across ALL host ISAs x 17 odd S!
    {
        const std::vector<IsaLevel> isas = host_supported_isas();
        static constexpr size_t kOddSizes[] = {
            1u, 2u, 3u, 5u, 7u, 15u, 16u, 17u,
            31u, 32u, 33u, 63u, 64u, 65u, 1407u, 1408u, 1409u
        };

        for (IsaLevel isa : isas) {
            ScopedIsaOverride guard_isa(isa);
            CHECK(guard_isa.applied());

            for (size_t S : kOddSizes) {
                for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
                    const GuardSide side =
                        ((S ^ static_cast<size_t>(field)) & 1u) ? GuardSide::Head : GuardSide::Tail;
                    StreamConfig cfg{};
                    cfg.window_size = 32u;
                    cfg.packet_bytes = S;
                    cfg.parity_field = field;
                    cfg.chunk_schedule = ((S & 2u) != 0u) ? StreamChunkSchedule::DyadicRamp
                                                          : StreamChunkSchedule::Flat256;

                    Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                    Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                    Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                    StreamEncoder enc;
                    StreamDecoder dec;
                    CHECK(is_ok(enc.reset(cfg, ews)));
                    CHECK(is_ok(dec.reset(cfg, dws)));

                    const uint32_t N = 22u;  // exercises committed 16-chunk + 6-packet live tail!
                    std::vector<GuardedBuf> src_g;
                    src_g.reserve(N);
                    for (uint32_t i = 0u; i < N; ++i) {
                        src_g.emplace_back(S, side);
                        fill_deterministic(src_g.back().data(), S, i, 0xD000ull + S);
                        CHECK(is_ok(enc.add_source_packet(i, src_g.back().data())));
                        if (i != 3u && i != 18u) {
                            CHECK(is_ok(dec.add_source_packet(i, src_g.back().data(), dscr)));
                        }
                    }

                    const size_t rlen = enc.repair_wire_bytes();
                    GuardedBuf rbuf0(rlen, side), rbuf1(rlen, side);
                    uint8_t* rptrs[2] = {rbuf0.data(), rbuf1.data()};
                    RepairHeader rhdrs[2]{};
                    CHECK(is_ok(enc.emit_repair_batch(2u, rptrs, rhdrs, escr)));

                    const uint8_t* rcptrs[2] = {rbuf0.data(), rbuf1.data()};
                    const size_t rlens[2] = {rlen, rlen};
                    CHECK(is_ok(dec.add_repair_batch(rhdrs, rcptrs, rlens, 2u, dscr)));

                    for (uint64_t lost : {3ull, 18ull}) {
                        CHECK(dec.has_source_packet(lost));
                        GuardedBuf out_g(S, side);
                        CHECK(is_ok(dec.copy_source_packet(lost, out_g.data())));
                        CHECK(std::memcmp(out_g.data(), src_g[static_cast<size_t>(lost)].data(), S) == 0);
                    }
                }
            }
        }
    }

    ++g_sections_passed;
    std::printf("  -> PASS\n");
}

// ============================================================================
// Section 6: Asymmetric Cross-Thread-Count Independence (T_enc != T_dec, #261)
// ============================================================================

void test_asymmetric_thread_counts() {
    std::printf("[6/11] Asymmetric Cross-Thread-Count Independence (T_enc != T_dec: 1->8, 8->1, 16->3, 7->13, 64->1, 1->64)...\n");

    struct ThreadPair {
        uint32_t t_enc;
        uint32_t t_dec;
    };
    static constexpr ThreadPair kPairs[] = {
        {1u, 8u},
        {8u, 1u},
        {16u, 3u},
        {7u, 13u},
        {64u, 1u},
        {1u, 64u},
    };

    // Instantiate each distinct pool once so thread creation overhead stays minimal even under ASan.
    ThreadPool tp1(1u), tp3(3u), tp7(7u), tp8(8u), tp13(13u), tp16(16u), tp64(64u);
    auto get_pf = [&](uint32_t t) noexcept -> ParallelForFn {
        switch (t) {
            case 1u:  return tp1.parallel_for_fn();
            case 3u:  return tp3.parallel_for_fn();
            case 7u:  return tp7.parallel_for_fn();
            case 8u:  return tp8.parallel_for_fn();
            case 13u: return tp13.parallel_for_fn();
            case 16u: return tp16.parallel_for_fn();
            case 64u: return tp64.parallel_for_fn();
            default:  return ParallelForFn{};
        }
    };

    // 6b. Mode 2 (StreamEncoder -> StreamDecoder): W = 256, S = 4097 (odd S, engages parallel column slabs!)
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 256u;
        cfg.packet_bytes = 4097u;
        cfg.parity_field = field;

        const uint32_t N = 280u;
        const uint32_t burst_lo = 120u;
        const uint32_t burst_len = 24u;
        std::vector<std::vector<uint8_t>> pkts(N, std::vector<uint8_t>(cfg.packet_bytes));
        for (uint32_t i = 0u; i < N; ++i) {
            fill_deterministic(pkts[i].data(), cfg.packet_bytes, i,
                               0xE100ull + static_cast<uint64_t>(field));
        }

        // Canonical 1T reference repair batch
        Workspace ref_ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace ref_escr(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder ref_enc;
        CHECK(is_ok(ref_enc.reset(cfg, ref_ews)));
        for (uint32_t i = 0u; i < N; ++i) {
            CHECK(is_ok(ref_enc.add_source_packet(i, pkts[i].data())));
        }
        const size_t rlen = ref_enc.repair_wire_bytes();
        std::vector<std::vector<uint8_t>> ref_reps(burst_len, std::vector<uint8_t>(rlen));
        std::vector<uint8_t*> ref_rptrs(burst_len);
        std::vector<RepairHeader> ref_hdrs(burst_len);
        for (uint32_t r = 0u; r < burst_len; ++r) ref_rptrs[r] = ref_reps[r].data();
        CHECK(is_ok(ref_enc.emit_repair_batch(burst_len, ref_rptrs.data(), ref_hdrs.data(), ref_escr)));

        for (const ThreadPair& pair : kPairs) {
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            CHECK(is_ok(enc.reset(cfg, ews)));
            for (uint32_t i = 0u; i < N; ++i) {
                CHECK(is_ok(enc.add_source_packet(i, pkts[i].data())));
            }
            std::vector<std::vector<uint8_t>> reps(burst_len, std::vector<uint8_t>(rlen));
            std::vector<uint8_t*> rptrs(burst_len);
            std::vector<RepairHeader> hdrs(burst_len);
            for (uint32_t r = 0u; r < burst_len; ++r) rptrs[r] = reps[r].data();
            CHECK(is_ok(enc.emit_repair_batch(burst_len, rptrs.data(), hdrs.data(),
                                              escr, get_pf(pair.t_enc))));

            // Bit-identical wire headers & payloads across ALL T_enc!
            for (uint32_t r = 0u; r < burst_len; ++r) {
                CHECK(std::memcmp(&hdrs[r], &ref_hdrs[r], sizeof(RepairHeader)) == 0);
                CHECK(std::memcmp(reps[r].data(), ref_reps[r].data(), rlen) == 0);
            }

            // Decode with completely independent T_dec!
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            CHECK(is_ok(dec.reset(cfg, dws)));
            for (uint32_t i = 0u; i < N; ++i) {
                if (i < burst_lo || i >= burst_lo + burst_len) {
                    CHECK(is_ok(dec.add_source_packet(i, pkts[i].data(), dscr, get_pf(pair.t_dec))));
                }
            }
            std::vector<const uint8_t*> rcptrs(burst_len);
            std::vector<size_t> rlens(burst_len, rlen);
            for (uint32_t r = 0u; r < burst_len; ++r) rcptrs[r] = reps[r].data();
            CHECK(is_ok(dec.add_repair_batch(hdrs.data(), rcptrs.data(), rlens.data(),
                                             burst_len, dscr, get_pf(pair.t_dec))));
            for (uint32_t i = burst_lo; i < burst_lo + burst_len; ++i) {
                CHECK(dec.has_source_packet(i));
                std::vector<uint8_t> got(cfg.packet_bytes);
                CHECK(is_ok(dec.copy_source_packet(i, got.data())));
                CHECK(std::memcmp(got.data(), pkts[i].data(), cfg.packet_bytes) == 0);
            }
        }
    }

    ++g_sections_passed;
    std::printf("  -> PASS\n");
}

// ============================================================================
// Section 7: 5,000-Step Stateful Adversarial Fuzz Loop (Mode 1 + Mode 2)
// ============================================================================

void test_stateful_adversarial_fuzz() {
    std::printf("[7/11] 5,000-Step Stateful Adversarial Fuzz Loop (2,500 Mode 1 + 2,500 Mode 2)...\n");

    const std::vector<IsaLevel> isas = host_supported_isas();
    SplitMix64 rng(0xBADF00D5EEDCAFEull);

    // ---- Part 2: 2,500 stateful Mode 2 steps ----
    {
        static constexpr uint32_t kWs[] = {16u, 32u, 64u};
        static constexpr size_t kSs[] = {1u, 3u, 15u, 16u, 17u, 33u, 64u};

        Workspace ews(4u * 1024u * 1024u);
        Workspace escr(4u * 1024u * 1024u);
        Workspace dws(8u * 1024u * 1024u);
        Workspace dscr(8u * 1024u * 1024u);
        Workspace tiny_ws(17u);

        StreamEncoder enc;
        StreamDecoder dec;
        StreamConfig cfg{};
        uint64_t next_seq = 0u;
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> history;

        auto find_truth = [&](uint64_t seq) -> const std::vector<uint8_t>* {
            for (auto it = history.rbegin(); it != history.rend(); ++it) {
                if (it->first == seq) return &it->second;
            }
            return nullptr;
        };

        auto reset_stream = [&]() {
            cfg = StreamConfig{};
            cfg.window_size = kWs[rng.uniform(static_cast<uint32_t>(std::size(kWs)))];
            cfg.packet_bytes = kSs[rng.uniform(static_cast<uint32_t>(std::size(kSs)))];
            cfg.parity_field = (rng.uniform(2u) == 0u) ? StreamParityField::GF16
                                                       : StreamParityField::GF32;
            cfg.chunk_schedule = (rng.uniform(2u) == 0u) ? StreamChunkSchedule::Flat256
                                                         : StreamChunkSchedule::DyadicRamp;
            cfg.key_seed = rng.next_u32();
            ews.reset();
            dws.reset();
            CHECK(is_ok(enc.reset(cfg, ews)));
            CHECK(is_ok(dec.reset(cfg, dws)));
            next_seq = (rng.uniform(4u) == 0u) ? 32755ull : 0ull;
            history.clear();
        };

        reset_stream();

        for (uint32_t step = 0u; step < 2500u; ++step) {
            if ((step & 63u) == 0u) {
                (void)set_forced_isa(isas[rng.uniform(static_cast<uint32_t>(isas.size()))]);
            }

            const uint32_t op = rng.uniform(12u);
            const size_t rlen = enc.repair_wire_bytes();

            if (op == 0u && (step % 150u) == 0u) {
                reset_stream();
            } else if (op <= 3u) {
                // Push next source packet to encoder, optionally drop on wire!
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                fill_deterministic(pkt.data(), cfg.packet_bytes, next_seq, 0xF000ull + step);
                CHECK(is_ok(enc.add_source_packet(next_seq, pkt.data())));
                history.emplace_back(next_seq, pkt);
                if (history.size() > 512u) {
                    history.erase(history.begin());
                }
                if (rng.uniform(4u) != 0u) {  // 75% delivery, 25% erasure
                    const Status ds = dec.add_source_packet(next_seq, pkt.data(), dscr);
                    CHECK(is_ok(ds));
                }
                ++next_seq;
            } else if (op == 4u || op == 5u) {
                // Emit valid repair & feed to decoder (or duplicate it!)
                if (enc.active_window_count() > 0u) {
                    std::vector<uint8_t> rwire(rlen);
                    RepairHeader rh{};
                    CHECK(is_ok(enc.emit_repair(rwire.data(), &rh, escr)));
                    const Status ds = dec.add_repair_packet(rh, rwire.data(), rlen, dscr);
                    CHECK(is_ok(ds));
                    if (rng.uniform(3u) == 0u) {
                        CHECK(is_ok(dec.add_repair_packet(rh, rwire.data(), rlen, dscr)));
                    }
                }
            } else if (op == 6u) {
                // Malicious header attack (bad bounds, div-by-zero coord, bad flags/len)
                RepairHeader bad{};
                bad.win_start = (next_seq > 5u) ? (next_seq - 5u) : 0u;
                bad.win_end_exclusive = bad.win_start + 3u;
                bad.flags = stream_parity_field_flags(cfg.parity_field);
                bad.repair_coord = stream_repair_coord(step, cfg.parity_field, cfg.key_seed);
                std::vector<uint8_t> junk(rlen + 4u, 0x3Cu);

                const uint32_t kind = rng.uniform(5u);
                if (kind == 0u) {
                    std::swap(bad.win_start, bad.win_end_exclusive);
                    CHECK(dec.add_repair_packet(bad, junk.data(), rlen, dscr) ==
                          Status::InvalidArgument);
                } else if (kind == 1u) {
                    bad.repair_coord = stream_source_coord(bad.win_start);  // div-by-zero!
                    CHECK(dec.add_repair_packet(bad, junk.data(), rlen, dscr) ==
                          Status::InvalidArgument);
                } else if (kind == 2u) {
                    bad.flags ^= kRepairFlagParityGf32;
                    CHECK(dec.add_repair_packet(bad, junk.data(), rlen, dscr) ==
                          Status::InvalidArgument);
                } else if (kind == 3u) {
                    CHECK(dec.add_repair_packet(bad, junk.data(), rlen - 1u, dscr) ==
                          Status::InvalidSize);
                } else {
                    bad.win_end_exclusive = bad.win_start + cfg.window_size + 5u;
                    CHECK(dec.add_repair_packet(bad, junk.data(), rlen, dscr) ==
                          Status::InvalidArgument);
                }
            } else if (op == 7u) {
                // Forged repair on already-known packet: default verify_wire_consistency == false
                // drops in O(1) (Status::Ok) without perturbing retained data; opt-in strict mode
                // (verify_wire_consistency == true) MUST reject with Status::InvalidArgument!
                if (!history.empty()) {
                    const uint64_t s = history.back().first;
                    if (dec.has_source_packet(s)) {
                        RepairHeader fh{};
                        fh.win_start = s;
                        fh.win_end_exclusive = s + 1u;
                        fh.repair_coord = stream_repair_coord(step + 999u, cfg.parity_field, 7u);
                        fh.flags = stream_parity_field_flags(cfg.parity_field);
                        std::vector<uint8_t> rwire(rlen);
                        std::vector<std::vector<uint8_t>> single{history.back().second};
                        compute_stream_oracle_repair(fh, cfg.packet_bytes, cfg.parity_field,
                                                     single, s, rwire);
                        rwire[0] ^= 0xFFu;
                        CHECK(!dec.verify_wire_consistency());
                        CHECK(is_ok(dec.add_repair_packet(fh, rwire.data(), rlen, dscr)));
                        CHECK(is_ok(dec.set_verify_wire_consistency(true)));
                        CHECK(dec.add_repair_packet(fh, rwire.data(), rlen, dscr) ==
                              Status::InvalidArgument);
                        CHECK(is_ok(dec.set_verify_wire_consistency(false)));
                    }
                }
            } else if (op == 8u) {
                // ACK window shrink on encoder
                if (enc.active_window_count() > 4u) {
                    CHECK(is_ok(enc.advance_window(enc.window_start() + 2u)));
                }
            } else if (op == 9u) {
                // Drain pull FIFO & verify EVERY recovered packet matches ground truth bit-for-bit!
                uint64_t rseq = 0u;
                std::vector<uint8_t> got(cfg.packet_bytes);
                while (dec.pop_recovered(&rseq, got.data())) {
                    const std::vector<uint8_t>* truth = find_truth(rseq);
                    if (truth != nullptr) {
                        CHECK(std::memcmp(got.data(), truth->data(), cfg.packet_bytes) == 0);
                    }
                }
            } else if (op == 10u) {
                // Undersized scratch / transactional reset failure
                CHECK(enc.reset(cfg, tiny_ws) == Status::WorkspaceTooSmall);
                CHECK(dec.reset(cfg, tiny_ws) == Status::WorkspaceTooSmall);
                if (enc.active_window_count() > 0u) {
                    std::vector<uint8_t> rwire(rlen);
                    RepairHeader rh{};
                    CHECK(enc.emit_repair(rwire.data(), &rh, tiny_ws) == Status::WorkspaceTooSmall);
                }
            } else {
                // Spot-check all retained known packets in history match exact ground truth!
                std::vector<uint8_t> got(cfg.packet_bytes);
                for (const auto& kv : history) {
                    if (dec.has_source_packet(kv.first)) {
                        CHECK(is_ok(dec.copy_source_packet(kv.first, got.data())));
                        CHECK(std::memcmp(got.data(), kv.second.data(), cfg.packet_bytes) == 0);
                    }
                }
            }
        }
        clear_forced_isa();
    }

    ++g_sections_passed;
    std::printf("  -> PASS (5,000 stateful steps completed with 0 corruptions)\n");
}

// ============================================================================
// Section 9: Wave A/B Track T2/T3 StreamEncoder & StreamDecoder Torture
//            (Overlap Rejection, PersistentRref m > max_m_rref, R2-U6, W2 0xCC)
// ============================================================================

struct MoveInCbCtx {
    StreamDecoder* active = nullptr;
    StreamDecoder moved_dest;
    uint32_t count = 0u;
    bool moved = false;
};

void move_in_cb_fn(void* user_ctx, uint64_t /*seq*/, const uint8_t* /*data*/, size_t /*len*/) noexcept {
    auto* c = static_cast<MoveInCbCtx*>(user_ctx);
    ++c->count;
    if (!c->moved && c->active != nullptr) {
        c->moved_dest = std::move(*c->active);
        c->moved = true;
    }
}

struct DestroyInCbCtx {
    std::unique_ptr<StreamDecoder> owner;
    uint32_t count = 0u;
};

void destroy_in_cb_fn(void* user_ctx, uint64_t /*seq*/, const uint8_t* /*data*/, size_t /*len*/) noexcept {
    auto* c = static_cast<DestroyInCbCtx*>(user_ctx);
    ++c->count;
    if (c->count == 1u) {
        c->owner.reset();  // Destroy handle while backing ws & scratch remain live!
    }
}

void test_wave_ab_stream_persistent_rref_and_guards() {
    std::printf("[9/11] Wave A/B Track T2/T3 Stream Overlap, PersistentRref (m > max_m_rref), R2-U6 & W2 0xCC...\n");
    const std::vector<IsaLevel> isas = host_supported_isas();

    // 9a. StreamEncoder emit_repair[_batch] overlap rejection (#362/#363 P0-2),
    //     enc.reset(enc.config(), ws), W2 0xCC-poisoned external arena & Track T2 guard pages
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 1408u;  // GF16 plane=704 -> direct_wire_emit == true!
        cfg.parity_field = StreamParityField::GF16;
        cfg.chunk_schedule = StreamChunkSchedule::Flat256;

        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        CHECK(is_ok(enc.reset(cfg, ews)));

        std::vector<std::vector<uint8_t>> pkts(20u, std::vector<uint8_t>(cfg.packet_bytes));
        for (size_t i = 0u; i < 20u; ++i) {
            fill_deterministic(pkts[i].data(), cfg.packet_bytes, static_cast<uint64_t>(i), 0x9100ull);
            CHECK(is_ok(enc.add_source_packet(static_cast<uint64_t>(i), pkts[i].data())));
        }
        const size_t wlen = enc.repair_wire_bytes();
        const uint64_t seq_before = enc.next_repair_seq();

        // Exact duplicate ptrs[0] == ptrs[4] & partial overlap ptrs[1] == ptrs[0] + 64
        std::vector<CanaryBuf> rbufs;
        rbufs.reserve(5u);
        for (int i = 0; i < 5; ++i) rbufs.emplace_back(wlen + 128u, 0x7Eu);
        RepairHeader hdrs[5]{};
        {
            uint8_t* dup_ptrs[5] = {rbufs[0].data(), rbufs[1].data(), rbufs[2].data(),
                                    rbufs[3].data(), rbufs[0].data()};
            CHECK(enc.emit_repair_batch(5u, dup_ptrs, hdrs, escr) == Status::InvalidArgument);
            CHECK(enc.next_repair_seq() == seq_before);
            for (int i = 0; i < 5; ++i) CHECK(rbufs[i].canaries_intact());
        }
        {
            uint8_t* part_ptrs[5] = {rbufs[0].data(), rbufs[0].data() + 64u, rbufs[2].data(),
                                     rbufs[3].data(), rbufs[4].data()};
            CHECK(enc.emit_repair_batch(5u, part_ptrs, hdrs, escr) == Status::InvalidArgument);
            CHECK(enc.next_repair_seq() == seq_before);
        }
        // out_data overlapping out_hdr (C++20 strict object model: aligned uint8_t[] + placement-new!)
        {
            constexpr size_t kBlobBytes = 2048u;
            alignas(64) uint8_t blob_storage[kBlobBytes]{};
            auto* hdr_inside = ::new (static_cast<void*>(blob_storage)) RepairHeader[2]{};
            auto* hdr_tail = ::new (static_cast<void*>(blob_storage + 1792u)) RepairHeader{};
            CHECK(enc.emit_repair(blob_storage, &hdr_inside[0], escr) == Status::InvalidArgument);
            CHECK(enc.emit_repair(ByteSpan{blob_storage, wlen}, hdr_inside[0], escr) ==
                  Status::InvalidArgument);
            uint8_t* ov_ptrs[2] = {blob_storage, rbufs[1].data()};
            CHECK(enc.emit_repair_batch(2u, ov_ptrs, hdr_inside, escr) == Status::InvalidArgument);
            // Pointer-wrap raw emit_repair[_batch] -> InvalidArgument (zero deref); empty ByteSpan -> InvalidArgument
            RepairHeader dummy_h{};
            CHECK(enc.emit_repair(make_wrap_ptr<uint8_t>(4u), &dummy_h, escr) == Status::InvalidArgument);
            uint8_t* ok_p1[1] = {rbufs[0].data()};
            CHECK(enc.emit_repair_batch(1u, ok_p1, make_wrap_ptr<RepairHeader>(4u), escr) ==
                  Status::InvalidArgument);
            CHECK(enc.emit_repair(ByteSpan{}, dummy_h, escr) == Status::InvalidArgument);
            // Header placed strictly past repair_wire_bytes() inside oversized ByteSpan -> OK!
            CHECK(is_ok(enc.emit_repair(ByteSpan{blob_storage, kBlobBytes}, *hdr_tail, escr)));
            CHECK(enc.next_repair_seq() == seq_before + 1u);
        }

        // enc.reset(enc.config(), ws) self-config alias after rewinding ws!
        {
            StreamConfig nondef{};
            nondef.window_size = 128u;
            nondef.packet_bytes = 37u;
            nondef.parity_field = StreamParityField::GF32;
            nondef.chunk_schedule = StreamChunkSchedule::DyadicRamp;
            nondef.max_chunk_size = 32u;
            nondef.key_seed = 0x12345678u;
            Workspace ws2(StreamEncoder::required_workspace_bytes(nondef));
            CHECK(is_ok(enc.reset(nondef, ws2)));
            ws2.reset();
            CHECK(is_ok(enc.reset(enc.config(), ws2)));
            CHECK(enc.config().window_size == 128u && enc.config().packet_bytes == 37u &&
                  enc.config().parity_field == StreamParityField::GF32 &&
                  enc.config().chunk_schedule == StreamChunkSchedule::DyadicRamp &&
                  enc.config().max_chunk_size == 32u && enc.config().key_seed == 0x12345678u);
        }
    }

    // 9b. StreamDecoder #398 P0-2/P0-3 reset regressions (self-config, 0xAA poison, relocated arena)
    //     + callback move-transfer & self-destruction during active on_recover!
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 37u;
        cfg.parity_field = StreamParityField::GF32;
        cfg.chunk_schedule = StreamChunkSchedule::DyadicRamp;
        cfg.key_seed = 0x7777u;

        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        StreamDecoder dec;
        CHECK(is_ok(dec.reset(cfg, dws)));

        // Self-config reset after rewind
        dws.reset();
        CHECK(is_ok(dec.reset(dec.config(), dws)));
        CHECK(dec.config().window_size == 64u && dec.config().packet_bytes == 37u &&
              dec.config().parity_field == StreamParityField::GF32 && dec.config().key_seed == 0x7777u);

        // Poisoned same-address reuse (0xAA invalid bool check!)
        dws.reset();
        std::memset(dws.data(), 0xAA, dws.capacity());
        CHECK(is_ok(dec.reset(cfg, dws)));

        // Freed/relocated old arena (ws.reserve grows and frees previous buffer -> proves 0 UAF!)
        dws.reset();
        CHECK(dws.reserve(dws.capacity() * 4u));
        CHECK(is_ok(dec.reset(cfg, dws)));

        // Callback move-transfer & self-destruction during multi-packet recovery!
        {
            StreamConfig c2{};
            c2.window_size = 32u;
            c2.packet_bytes = 29u;
            c2.parity_field = StreamParityField::GF16;
            Workspace ews(StreamEncoder::required_workspace_bytes(c2));
            Workspace escr(StreamEncoder::required_scratch_bytes(c2));
            StreamEncoder enc;
            CHECK(is_ok(enc.reset(c2, ews)));
            std::vector<std::vector<uint8_t>> pkts(10u, std::vector<uint8_t>(c2.packet_bytes));
            for (size_t i = 0u; i < 10u; ++i) {
                fill_deterministic(pkts[i].data(), c2.packet_bytes, static_cast<uint64_t>(i), 0x9200ull);
                CHECK(is_ok(enc.add_source_packet(static_cast<uint64_t>(i), pkts[i].data())));
            }
            const size_t rlen = enc.repair_wire_bytes();
            std::vector<uint8_t> r0(rlen), r1(rlen);
            RepairHeader h0{}, h1{};
            CHECK(is_ok(enc.emit_repair(r0.data(), &h0, escr)));
            CHECK(is_ok(enc.emit_repair(r1.data(), &h1, escr)));

            // Case 1: Move StreamDecoder inside on_recover -> 2nd recovery still fires!
            {
                Workspace ws_m(StreamDecoder::required_workspace_bytes(c2));
                Workspace sc_m(StreamDecoder::required_scratch_bytes(c2));
                StreamDecoder d_orig;
                MoveInCbCtx mctx{};
                mctx.active = &d_orig;
                CHECK(is_ok(d_orig.reset(c2, ws_m, StreamRecoverCallback{&move_in_cb_fn, &mctx})));
                for (size_t i = 0u; i < 10u; ++i) {
                    if (i != 2u && i != 5u) {
                        CHECK(is_ok(d_orig.add_source_packet(static_cast<uint64_t>(i), pkts[i].data(), sc_m)));
                    }
                }
                CHECK(is_ok(d_orig.add_repair_packet(h0, r0.data(), rlen, sc_m)));
                CHECK(is_ok(d_orig.add_repair_packet(h1, r1.data(), rlen, sc_m)));
                CHECK(mctx.moved && mctx.count == 2u);
                CHECK(!d_orig.initialized() && mctx.moved_dest.initialized());
                CHECK(mctx.moved_dest.has_source_packet(2u) && mctx.moved_dest.has_source_packet(5u));
            }
            // Case 2: Destroy StreamDecoder inside on_recover -> 2nd callback suppressed, 0 UAF!
            {
                Workspace ws_d(StreamDecoder::required_workspace_bytes(c2));
                Workspace sc_d(StreamDecoder::required_scratch_bytes(c2));
                DestroyInCbCtx dctx{};
                dctx.owner = std::make_unique<StreamDecoder>();
                CHECK(is_ok(dctx.owner->reset(c2, ws_d, StreamRecoverCallback{&destroy_in_cb_fn, &dctx})));
                for (size_t i = 0u; i < 10u; ++i) {
                    if (i != 2u && i != 5u) {
                        CHECK(is_ok(dctx.owner->add_source_packet(static_cast<uint64_t>(i), pkts[i].data(), sc_d)));
                    }
                }
                CHECK(is_ok(dctx.owner->add_repair_packet(h0, r0.data(), rlen, sc_d)));
                CHECK(is_ok(dctx.owner->add_repair_packet(h1, r1.data(), rlen, sc_d)));
                CHECK(dctx.owner == nullptr && dctx.count == 1u);
            }
        }
    }

    // 9c. StreamDecoder Stage 3 Stress (GF16 & GF32, odd S=37 & S=1409):
    //     (i)   Wide-component Stage 3b dense cascade (12 overlapping W=16 windows, E=91, 84 active eqs)
    //     (ii)  Genuine oversized PersistentRref (E = 16 <= rref_limit, m = 85 > max_m_rref = 80):
    //           corrupted unmarked outer row eq_descs[84] caught atomically + valid solve (0 dense, 0 deg1)!
    //     (iii) Direct PersistentRref (E = 12 <= rref_limit = 32) across 3 staggered windows with BOTH
    //           a linearly-dependent distinct-coord contradiction reaching PersistentRref elimination AND
    //           a duplicate-coordinate residual-mismatch attack, followed by clean staircase recovery!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (size_t S : {size_t{37u}, size_t{1409u}}) {
            // (i) Wide-component Stage 3b dense cascade (12 overlapping W=16 windows -> 91 unknowns, 84 active eqs)
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = S;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 4u;
            cfg.decoder_max_active_repairs = 256u;  // max_m_rref = min(256, 16 + 64) = 80!

            GuardedBuf dgb, sgb;
            Workspace dws = make_guarded_external_ws(
                dgb, StreamDecoder::required_workspace_bytes(cfg), GuardSide::Tail, 13u, 0xCCu);
            Workspace dscr = make_guarded_external_ws(
                sgb, StreamDecoder::required_scratch_bytes(cfg), GuardSide::Head, 7u, 0xCCu);
            StreamDecoder dec;
            CHECK(is_ok(dec.reset(cfg, dws)));

            const size_t total_pkts = 104u;  // 12 windows [8*k, 8*k+16), k = 0..11
            std::vector<std::vector<uint8_t>> pkts(total_pkts, std::vector<uint8_t>(S));
            for (size_t i = 0u; i < total_pkts; ++i) {
                fill_deterministic(pkts[i].data(), S, static_cast<uint64_t>(i), 0x9300ull + S);
                if ((i % 8u) == 0u) {
                    // Only seq 0, 8, 16, ..., 96 received -> 91 unknowns across [0..104)!
                    CHECK(is_ok(dec.add_source_packet(static_cast<uint64_t>(i), pkts[i].data(), dscr)));
                }
            }

            const size_t rlen = dec.repair_wire_bytes();
            uint64_t rseq = 0u;
            std::vector<uint8_t> rwire(rlen);
            // Feed 7 valid repairs per window for k = 0..11 -> 84 simultaneous active eqs across E = 91!
            for (uint64_t k = 0u; k < 12u; ++k) {
                for (uint32_t j = 0u; j < 7u; ++j) {
                    RepairHeader rh{};
                    rh.win_start = k * 8u;
                    rh.win_end_exclusive = k * 8u + 16u;
                    rh.repair_seq = rseq;
                    rh.repair_coord = stream_repair_coord(rseq, field, 11u);
                    rh.flags = stream_parity_field_flags(field);
                    ++rseq;
                    compute_stream_oracle_repair(rh, S, field, pkts, 0u, rwire);
                    CHECK(is_ok(dec.add_repair_packet(rh, rwire.data(), rlen, dscr)));

                    // Interleave forged repair on known packet & V_15 collision & duplicate!
                    if (j == 3u) {
                        CHECK(is_ok(dec.add_repair_packet(rh, rwire.data(), rlen, dscr)));
                        RepairHeader coll = rh;
                        coll.repair_coord = stream_source_coord(rh.win_start + 1u);
                        CHECK(dec.add_repair_packet(coll, rwire.data(), rlen, dscr) ==
                              Status::InvalidArgument);
                        RepairHeader bad_s{k * 8u, k * 8u + 1u, rseq + 10000u,
                                           stream_repair_coord(rseq + 10000u, field, 11u),
                                           stream_parity_field_flags(field), 0u};
                        std::vector<uint8_t> forged(rlen, 0x5Au);
                        // Default verify_wire_consistency == false drops all-known forged repair in O(1);
                        // opt-in strict mode (true) rejects with Status::InvalidArgument without mutating state.
                        CHECK(is_ok(dec.add_repair_packet(bad_s, forged.data(), rlen, dscr)));
                        CHECK(is_ok(dec.set_verify_wire_consistency(true)));
                        CHECK(dec.add_repair_packet(bad_s, forged.data(), rlen, dscr) ==
                              Status::InvalidArgument);
                        CHECK(is_ok(dec.set_verify_wire_consistency(false)));
                    }
                }
            }
            CHECK(dec.active_equation_count() == 84u);

            // Supply 7 more valid repairs on window 0 [0..16) -> cascades through ALL 12 windows!
            for (uint32_t j = 0u; j < 7u; ++j) {
                RepairHeader rh{};
                rh.win_start = 0u;
                rh.win_end_exclusive = 16u;
                rh.repair_seq = rseq;
                rh.repair_coord = stream_repair_coord(rseq, field, 11u);
                rh.flags = stream_parity_field_flags(field);
                ++rseq;
                compute_stream_oracle_repair(rh, S, field, pkts, 0u, rwire);
                CHECK(is_ok(dec.add_repair_packet(rh, rwire.data(), rlen, dscr)));
            }
            CHECK(dec.unresolved_erasure_count() == 0u);
            GuardedBuf got_g(S, GuardSide::Tail);
            for (size_t i = 0u; i < total_pkts; ++i) {
                CHECK(dec.has_source_packet(static_cast<uint64_t>(i)));
                fill_complement(got_g.data(), pkts[i].data(), S);
                CHECK(is_ok(dec.copy_source_packet(static_cast<uint64_t>(i), got_g.data())));
                CHECK(std::memcmp(got_g.data(), pkts[i].data(), S) == 0);
            }

            // (ii) BUG-05 + genuine oversized PersistentRref (sm > max_m_rref):
            //      (a) First confirm BUG-05: 37 full-rank rows over E = 31 (W = 16, rref_limit = 256)
            //          now solve ALL 31 packets immediately rather than stalling past W!
            //      (b) Then construct an oversized batch (W = 1222, E = 12 <= prref_col_cap = 16,
            //          m = 1,093 > max_m_rref = 1,088) whose unmarked outer row 1,092 ([1220, 1222))
            //          is corrupted -> MUST be caught by verify_candidates_before_commit with
            //          100% atomic rollback!
            {
                StreamConfig ocfg{};
                ocfg.window_size = 16u;
                ocfg.packet_bytes = S;
                ocfg.parity_field = field;
                ocfg.decoder_max_active_repairs = 512u;  // ring_cap = 256 -> rref_limit = 256, max_m_rref = 320
                GuardedBuf o_dgb, o_sgb;
                Workspace o_dws = make_guarded_external_ws(
                    o_dgb, StreamDecoder::required_workspace_bytes(ocfg), GuardSide::Tail, 13u, 0xCCu);
                Workspace o_dscr = make_guarded_external_ws(
                    o_sgb, StreamDecoder::required_scratch_bytes(ocfg), GuardSide::Head, 7u, 0xCCu);
                StreamDecoder odec;
                CHECK(is_ok(odec.reset(ocfg, o_dws)));

                const size_t orlen = odec.repair_wire_bytes();
                const uint16_t oflags = stream_parity_field_flags(field);
                uint64_t ors = 0u;
                auto next_hdr = [&](uint64_t ws, uint64_t we) noexcept {
                    RepairHeader h{ws, we, ors, stream_repair_coord(ors, field, 17u), oflags, 0u};
                    ++ors;
                    return h;
                };

                // (a) BUG-05 witness: 37 rows over E = 31 (> W = 16) solve all 31 unknowns cleanly!
                std::vector<RepairHeader> pre_h;
                pre_h.reserve(37u);
                for (uint32_t k = 0u; k < 7u; ++k) pre_h.push_back(next_hdr(0u, 14u));
                for (uint32_t k = 0u; k < 7u; ++k) pre_h.push_back(next_hdr(2u, 16u));
                pre_h.push_back(next_hdr(0u, 16u));
                for (uint64_t b = 5u; b <= 15u; ++b) {
                    for (uint32_t k = 0u; k < 2u; ++k) pre_h.push_back(next_hdr(b, b + 16u));
                }
                CHECK(pre_h.size() == 37u);
                std::vector<std::vector<uint8_t>> pre_r(37u, std::vector<uint8_t>(orlen));
                std::vector<const uint8_t*> pre_p(37u);
                std::vector<size_t> pre_z(37u, orlen);
                for (size_t k = 0u; k < 37u; ++k) {
                    compute_stream_oracle_repair(pre_h[k], S, field, pkts, 0u, pre_r[k]);
                    pre_p[k] = pre_r[k].data();
                }
                CHECK(is_ok(odec.add_repair_batch(pre_h.data(), pre_p.data(), pre_z.data(), 37u, o_dscr)));
                CHECK(odec.unresolved_erasure_count() == 0u && odec.active_equation_count() == 0u);
                CHECK(odec.stats().packets_recovered == 31u);
                for (size_t i = 0u; i < 31u; ++i) {
                    CHECK(odec.has_source_packet(static_cast<uint64_t>(i)));
                    fill_complement(got_g.data(), pkts[i].data(), S);
                    CHECK(is_ok(odec.copy_source_packet(static_cast<uint64_t>(i), got_g.data())));
                    CHECK(std::memcmp(got_g.data(), pkts[i].data(), S) == 0);
                }

                // (b) Oversized PersistentRref under BUG-05 bounds:
                //     W = 1222, history = 2, max_active = 2200 -> rref_limit = 1024,
                //     max_m_rref = 1088, prref_col_cap = 512.
                //     Step 1 commits 2,051 rows (L = [0, 1022) with 1,021 rows + 1,030 bridges into
                //     C = [1022, 1222)); Step 2 sends 64 rows where row 0 completes L and shrinks
                //     all bridges into C (E_C = 200 <= 512, m = 1,093 > max_m_rref = 1,088), with
                //     row 63 on [1220, 1222) strictly outside max_m_rref = 1,088!
                {
                    StreamConfig bcfg{};
                    bcfg.window_size = 1222u;
                    bcfg.packet_bytes = S;
                    bcfg.parity_field = field;
                    bcfg.decoder_history_windows = 2u;
                    bcfg.decoder_max_active_repairs = 2200u;
                    bcfg.verify_wire_consistency = true;
                    GuardedBuf b_dgb, b_sgb;
                    Workspace b_dws = make_guarded_external_ws(
                        b_dgb, StreamDecoder::required_workspace_bytes(bcfg), GuardSide::Tail, 13u, 0xCCu);
                    Workspace b_dscr = make_guarded_external_ws(
                        b_sgb, StreamDecoder::required_scratch_bytes(bcfg), GuardSide::Head, 7u, 0xCCu);
                    StreamDecoder bdec;
                    CHECK(is_ok(bdec.reset(bcfg, b_dws)));

                    std::vector<std::vector<uint8_t>> bpkts(1222u, std::vector<uint8_t>(S));
                    for (size_t i = 0u; i < 1222u; ++i) {
                        fill_deterministic(bpkts[i].data(), S, static_cast<uint64_t>(i), 0x9700ull + S);
                    }
                    uint64_t brs = 0u;
                    auto bnext = [&](uint64_t ws, uint64_t we) noexcept {
                        RepairHeader h{ws, we, brs, stream_repair_coord(brs, field, 29u), oflags, 0u};
                        ++brs;
                        return h;
                    };

                    std::vector<RepairHeader> bpre_h;
                    bpre_h.reserve(2051u);
                    for (uint64_t b = 0u; b < 510u; ++b) {
                        bpre_h.push_back(bnext(b, b + 512u));
                        bpre_h.push_back(bnext(b, b + 512u));
                    }
                    bpre_h.push_back(bnext(510u, 1022u));
                    for (uint64_t b = 0u; b < 23u; ++b) {
                        const uint32_t reps_b = (b < 22u) ? 45u : 40u;
                        for (uint32_t k = 0u; k < reps_b; ++k) {
                            bpre_h.push_back(bnext(b, 1200u + b));
                        }
                    }
                    CHECK(bpre_h.size() == 2051u);
                    std::vector<std::vector<uint8_t>> bpre_r(2051u, std::vector<uint8_t>(orlen));
                    std::vector<const uint8_t*> bpre_p(2051u);
                    std::vector<size_t> bpre_z(2051u, orlen);
                    for (size_t k = 0u; k < 2051u; ++k) {
                        compute_stream_oracle_repair(bpre_h[k], S, field, bpkts, 0u, bpre_r[k]);
                        bpre_p[k] = bpre_r[k].data();
                    }
                    CHECK(is_ok(bdec.add_repair_batch(bpre_h.data(), bpre_p.data(), bpre_z.data(), 2051u, b_dscr)));
                    CHECK(bdec.active_equation_count() == 2051u && bdec.stats().packets_recovered == 0u);

                    std::vector<RepairHeader> bh;
                    bh.reserve(64u);
                    bh.push_back(bnext(510u, 1022u));
                    for (uint32_t k = 0u; k < 15u; ++k) bh.push_back(bnext(1022u, 1200u));
                    for (uint32_t k = 0u; k < 15u; ++k) bh.push_back(bnext(1022u, 1210u));
                    for (uint32_t k = 0u; k < 16u; ++k) bh.push_back(bnext(1023u, 1222u));
                    for (uint32_t k = 0u; k < 16u; ++k) bh.push_back(bnext(1024u, 1222u));
                    bh.push_back(bnext(1220u, 1222u));
                    CHECK(bh.size() == 64u);

                    std::vector<std::vector<uint8_t>> br(64u, std::vector<uint8_t>(orlen));
                    std::vector<const uint8_t*> bp(64u);
                    std::vector<size_t> bz(64u, orlen);
                    for (size_t k = 0u; k < 64u; ++k) {
                        compute_stream_oracle_repair(bh[k], S, field, bpkts, 0u, br[k]);
                        bp[k] = br[k].data();
                    }

                    // Corrupt unmarked outer row 63 -> MUST be caught by verify_candidates_before_commit
                    // with 100% atomic rollback of both L & C, empty recovery FIFO, and unchanged Stage 3 counters!
                    const uint64_t opiv_before = bdec.stats().stage3_staircase_pivots;
                    const uint64_t ohold_before = bdec.stats().singular_holds;
                    std::vector<uint8_t> bad63 = br[63];
                    bad63[0] ^= 0x3Cu;
                    bp[63] = bad63.data();
                    CHECK(bdec.add_repair_batch(bh.data(), bp.data(), bz.data(), 64u, b_dscr) ==
                          Status::InvalidArgument);
                    CHECK(bdec.active_equation_count() == 2051u && bdec.stats().packets_recovered == 0u);
                    CHECK(bdec.pending_recovered_count() == 0u);
                    CHECK(bdec.stats().stage3_deg1_peels == 0u && bdec.stats().stage3_dense_cauchy_solves == 0u);
                    CHECK(bdec.stats().stage3_staircase_pivots == opiv_before);
                    CHECK(bdec.stats().singular_holds == ohold_before);

                    // Restore valid row 63 -> recovers ALL 1,222 packets cleanly!
                    bp[63] = br[63].data();
                    CHECK(is_ok(bdec.add_repair_batch(bh.data(), bp.data(), bz.data(), 64u, b_dscr)));
                    CHECK(bdec.unresolved_erasure_count() == 0u && bdec.active_equation_count() == 0u);
                    CHECK(bdec.stats().stage3_deg1_peels == 0u && bdec.stats().stage3_dense_cauchy_solves == 0u);
                    CHECK(bdec.stats().packets_recovered == 1222u);
                    for (size_t i = 0u; i < 1222u; ++i) {
                        CHECK(bdec.has_source_packet(static_cast<uint64_t>(i)));
                        fill_complement(got_g.data(), bpkts[i].data(), S);
                        CHECK(is_ok(bdec.copy_source_packet(static_cast<uint64_t>(i), got_g.data())));
                        CHECK(std::memcmp(got_g.data(), bpkts[i].data(), S) == 0);
                    }
                }
            }

            // (iii) Direct PersistentRref (E = 12 <= rref_lim = 32) across 3 staggered windows:
            //       (a) Linearly-dependent contradiction with DISTINCT coord & support surviving
            //           duplicate/endpoint pruning -> rejected inside PersistentRref elimination!
            //       (b) Duplicate-coordinate residual mismatch -> rejected before admission!
            //       (c) Clean 12-row staircase recovery (0 dense solves!)
            {
                StreamConfig pcfg{};
                pcfg.window_size = 32u;
                pcfg.packet_bytes = S;
                pcfg.parity_field = field;
                GuardedBuf p_dgb, p_sgb;
                Workspace p_dws = make_guarded_external_ws(
                    p_dgb, StreamDecoder::required_workspace_bytes(pcfg), GuardSide::Tail, 0u, 0xCCu);
                Workspace p_dscr = make_guarded_external_ws(
                    p_sgb, StreamDecoder::required_scratch_bytes(pcfg), GuardSide::Head, 0u, 0xCCu);
                StreamDecoder pdec;
                CHECK(is_ok(pdec.reset(pcfg, p_dws)));

                const size_t prlen = pdec.repair_wire_bytes();
                const uint16_t pflags = stream_parity_field_flags(field);
                GuardedBuf rw_g(prlen, GuardSide::Tail);
                std::vector<uint8_t> tmp_w(prlen);
                uint64_t prs = 0u;
                auto feed_win = [&](uint64_t ws, uint64_t we, uint32_t cnt) {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        RepairHeader h{ws, we, prs, stream_repair_coord(prs, field, 5u), pflags, 0u};
                        ++prs;
                        compute_stream_oracle_repair(h, S, field, pkts, 0u, tmp_w);
                        std::memcpy(rw_g.data(), tmp_w.data(), prlen);
                        CHECK(is_ok(pdec.add_repair_packet(h, rw_g.data(), prlen, p_dscr)));
                    }
                };
                // Commit 5 independent rows across 3 windows on [0, 12):
                //   2 on [0, 6), 2 on [3, 9), 1 on [6, 12) -> builds persistent RREF basis!
                feed_win(0u, 6u, 2u);
                feed_win(3u, 9u, 2u);
                feed_win(6u, 12u, 1u);
                CHECK(pdec.active_equation_count() == 5u && pdec.stats().packets_recovered == 0u);

                // (a) Opt-in strict mode (verify_wire_consistency == true): forged linearly-dependent
                //     13th row with DISTINCT coordinate/support pair (max 5 < 6 per group, so Stage 3b
                //     dense NEVER intercepts and duplicate/endpoint pruning CANNOT catch it -> reaches
                //     verify_dep_working_row inside PersistentRref!):
                CHECK(is_ok(pdec.set_verify_wire_consistency(true)));
                {
                    std::vector<RepairHeader> dep_h;
                    dep_h.reserve(8u);
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        dep_h.push_back({0u, 6u, prs, stream_repair_coord(prs, field, 5u), pflags, 0u});
                        ++prs;
                    }
                    for (uint32_t k = 0u; k < 2u; ++k) {
                        dep_h.push_back({3u, 9u, prs, stream_repair_coord(prs, field, 5u), pflags, 0u});
                        ++prs;
                    }
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        dep_h.push_back({6u, 12u, prs, stream_repair_coord(prs, field, 5u), pflags, 0u});
                        ++prs;
                    }
                    std::vector<std::vector<uint8_t>> dep_r(8u, std::vector<uint8_t>(prlen));
                    std::vector<const uint8_t*> dep_p(8u);
                    std::vector<size_t> dep_z(8u, prlen);
                    for (size_t k = 0u; k < 8u; ++k) {
                        compute_stream_oracle_repair(dep_h[k], S, field, pkts, 0u, dep_r[k]);
                        dep_p[k] = dep_r[k].data();
                    }
                    dep_r.back()[0] ^= 0x5Au;  // Corrupt linearly-dependent 13th staircase row!
                    const uint64_t piv_b = pdec.stats().stage3_staircase_pivots;
                    const uint64_t hold_b = pdec.stats().singular_holds;
                    CHECK(pdec.add_repair_batch(dep_h.data(), dep_p.data(), dep_z.data(), 8u, p_dscr) ==
                          Status::InvalidArgument);
                    CHECK(pdec.active_equation_count() == 5u && pdec.stats().packets_recovered == 0u);
                    CHECK(pdec.pending_recovered_count() == 0u);
                    CHECK(pdec.stats().stage3_dense_cauchy_solves == 0u);
                    CHECK(pdec.stats().stage3_staircase_pivots == piv_b);
                    CHECK(pdec.stats().singular_holds == hold_b);
                }

                // (b) Duplicate-coordinate residual mismatch on [0, 6):
                //     - Strict mode (true): rejected before admission (InvalidArgument).
                //     - Default trust-transport mode (false): O(1) drop (Status::Ok) preserving basis!
                {
                    RepairHeader fh{0u, 6u, 9999u, stream_repair_coord(0u, field, 5u), pflags, 0u};
                    compute_stream_oracle_repair(fh, S, field, pkts, 0u, tmp_w);
                    tmp_w[0] ^= 0xFFu;
                    std::memcpy(rw_g.data(), tmp_w.data(), prlen);
                    CHECK(pdec.add_repair_packet(fh, rw_g.data(), prlen, p_dscr) == Status::InvalidArgument);
                    CHECK(pdec.active_equation_count() == 5u && pdec.stats().packets_recovered == 0u);
                    CHECK(pdec.pending_recovered_count() == 0u);
                    CHECK(is_ok(pdec.set_verify_wire_consistency(false)));
                    CHECK(is_ok(pdec.add_repair_packet(fh, rw_g.data(), prlen, p_dscr)));
                    CHECK(pdec.active_equation_count() == 5u && pdec.stats().packets_recovered == 0u);
                    CHECK(pdec.pending_recovered_count() == 0u);
                }

                // (c) Supply 7 final valid repairs (2 on [0, 6), 2 on [3, 9), 3 on [6, 12); total 4+4+4=12)
                //     -> completes rank cleanly via PersistentRref with 0 dense Cauchy solves!
                feed_win(0u, 6u, 2u);
                feed_win(3u, 9u, 2u);
                feed_win(6u, 12u, 3u);
                CHECK(pdec.unresolved_erasure_count() == 0u && pdec.active_equation_count() == 0u);
                CHECK(pdec.stats().stage3_dense_cauchy_solves == 0u);
                for (size_t i = 0u; i < 12u; ++i) {
                    CHECK(pdec.has_source_packet(static_cast<uint64_t>(i)));
                    fill_complement(got_g.data(), pkts[i].data(), S);
                    CHECK(is_ok(pdec.copy_source_packet(static_cast<uint64_t>(i), got_g.data())));
                    CHECK(std::memcmp(got_g.data(), pkts[i].data(), S) == 0);
                }
            }
        }
    }

    // 9d. 3+ window PersistentRref wraparound (32768 & kStreamMaxSequence) + R2-U6 (R2-U6(c) promotion,
    //     R2-U6(d) cold/warm slot_q==14/15, 16-lane W2 0xCC-poisoned guarded external arenas,
    //     7 host ISAs x 7 odd S x BOTH Head & Tail guard pages!)
    {
        for (uint64_t base : {uint64_t{32752u}, kStreamMaxSequence - 40u}) {
            StreamConfig cfg{};
            cfg.window_size = 32u;
            cfg.packet_bytes = 65u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.chunk_schedule = StreamChunkSchedule::DyadicRamp;

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamDecoder dec;
            CHECK(is_ok(enc.reset(cfg, ews)));
            CHECK(is_ok(dec.reset(cfg, dws)));

            const size_t N = 40u;
            std::vector<std::vector<uint8_t>> pkts(N, std::vector<uint8_t>(cfg.packet_bytes));
            const size_t rlen = enc.repair_wire_bytes();
            std::vector<uint8_t> rwire(rlen);
            RepairHeader rh{};
            for (size_t i = 0u; i < N; ++i) {
                const uint64_t seq = base + static_cast<uint64_t>(i);
                fill_deterministic(pkts[i].data(), cfg.packet_bytes, seq, 0x9400ull);
                CHECK(is_ok(enc.add_source_packet(seq, pkts[i].data())));
                // Drop staggered unknowns across 3+ windows crossing 32768 / near UINT64_MAX!
                const bool drop = (i == 4u || i == 5u || i == 15u || i == 16u || i == 25u || i == 26u);
                if (!drop) {
                    CHECK(is_ok(dec.add_source_packet(seq, pkts[i].data(), dscr)));
                }
                if (i == 12u || i == 22u || i == 32u || i == 39u) {
                    const int emit_n = (i == 39u) ? 4 : 1;
                    for (int e = 0; e < emit_n; ++e) {
                        CHECK(is_ok(enc.emit_repair(rwire.data(), &rh, escr)));
                        CHECK(is_ok(dec.add_repair_packet(rh, rwire.data(), rlen, dscr)));
                    }
                }
            }
            std::vector<uint8_t> got(cfg.packet_bytes);
            for (size_t i : {size_t{4u}, size_t{5u}, size_t{15u}, size_t{16u}, size_t{25u}, size_t{26u}}) {
                const uint64_t seq = base + static_cast<uint64_t>(i);
                CHECK(dec.has_source_packet(seq));
                fill_complement(got.data(), pkts[i].data(), cfg.packet_bytes);
                CHECK(is_ok(dec.copy_source_packet(seq, got.data())));
                CHECK(std::memcmp(got.data(), pkts[i].data(), cfg.packet_bytes) == 0);
            }
        }

        // R2-U6(c) Intact-Promotion Patch (1..4 sources added to warm partial g_max=64 chunk)
        // AND R2-U6(d) Cold slot_q == 15 Suppression vs slot_q == 14 Populate vs Warm slot_q == 15 Hit
        // across BOTH GF16/GF32, odd S in {37, 1409}, BOTH Head & Tail PROT_NONE guard pages!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            for (size_t S : {size_t{37u}, size_t{1409u}}) {
                for (GuardSide side : {GuardSide::Head, GuardSide::Tail}) {
                    StreamConfig cfg{};
                    cfg.window_size = 256u;  // decoder g_max = 64
                    cfg.packet_bytes = S;
                    cfg.parity_field = field;
                    const size_t wire = stream_repair_wire_bytes(S, field);

                    std::vector<std::vector<uint8_t>> pkts(256u, std::vector<uint8_t>(S));
                    for (size_t i = 0u; i < 256u; ++i) {
                        fill_deterministic(pkts[i].data(), S, static_cast<uint64_t>(i),
                                           0x9600ull + S + static_cast<uint64_t>(field));
                    }

                    // (a) R2-U6(c): Warm partial chunk [0, 64) missing {10, 11} gains 2 sources (<= max_exact_patch=4)
                    //     promoting it to intact before next coset's repairs cancel & recover {250, 251, 252}!
                    {
                        GuardedBuf egb, esgb, dgb, dsgb;
                        Workspace ews = make_guarded_external_ws(
                            egb, StreamEncoder::required_workspace_bytes(cfg), side, 0u, 0xCCu);
                        Workspace escr = make_guarded_external_ws(
                            esgb, StreamEncoder::required_scratch_bytes(cfg), side, 0u, 0xCCu);
                        Workspace dws = make_guarded_external_ws(
                            dgb, StreamDecoder::required_workspace_bytes(cfg), side, 0u, 0xCCu);
                        Workspace dscr = make_guarded_external_ws(
                            dsgb, StreamDecoder::required_scratch_bytes(cfg), side, 0u, 0xCCu);
                        StreamEncoder enc;
                        StreamDecoder dec;
                        CHECK(is_ok(enc.reset(cfg, ews)));
                        CHECK(is_ok(dec.reset(cfg, dws)));

                        for (size_t i = 0u; i < 256u; ++i) {
                            CHECK(is_ok(enc.add_source_packet(static_cast<uint64_t>(i), pkts[i].data())));
                            if (i != 10u && i != 11u && i != 250u && i != 251u && i != 252u) {
                                CHECK(is_ok(dec.add_source_packet(static_cast<uint64_t>(i), pkts[i].data(), dscr)));
                            }
                        }
                        GuardedBuf rg(wire, side);
                        RepairHeader rh{};
                        // Repair 0 (gamma_0, slot_q=0): populates dtilde_cache for damaged [0, 64) (62/64 known)
                        const uint64_t s2_before = dec.stats().stage2_chunk_cancellations;
                        CHECK(is_ok(enc.emit_repair(rg.data(), &rh, escr)));
                        CHECK(is_ok(dec.add_repair_packet(rh, rg.data(), wire, dscr)));
                        CHECK(dec.stats().stage2_chunk_cancellations > s2_before);
                        // Deliver {10, 11} -> promotes [0, 64) from 62/64 to 64/64 intact (delta = 2 <= 4)!
                        for (size_t s : {size_t{10u}, size_t{11u}}) {
                            GuardedBuf sg(S, side);
                            std::memcpy(sg.data(), pkts[s].data(), S);
                            CHECK(is_ok(dec.add_source_packet(static_cast<uint64_t>(s), sg.data(), dscr)));
                        }
                        // Advance encoder to fresh coset gamma_1 (rseq = 16) and ingest 3 repairs ->
                        // R2-U6(c) patches cached d_tilde with {10, 11} and recovers {250, 251, 252}!
                        while (enc.next_repair_seq() < 16u) {
                            CHECK(is_ok(enc.emit_repair(rg.data(), &rh, escr)));
                        }
                        const uint64_t s1_before = dec.stats().stage1_chunk_cancellations;
                        for (int lane = 0; lane < 3; ++lane) {
                            CHECK(is_ok(enc.emit_repair(rg.data(), &rh, escr)));
                            CHECK(is_ok(dec.add_repair_packet(rh, rg.data(), wire, dscr)));
                        }
                        CHECK(dec.stats().stage1_chunk_cancellations > s1_before);
                        CHECK(dec.unresolved_erasure_count() == 0u && dec.active_equation_count() == 0u);
                        GuardedBuf og(S, side);
                        for (size_t s : {size_t{250u}, size_t{251u}, size_t{252u}}) {
                            CHECK(dec.has_source_packet(static_cast<uint64_t>(s)));
                            fill_complement(og.data(), pkts[s].data(), S);
                            CHECK(is_ok(dec.copy_source_packet(static_cast<uint64_t>(s), og.data())));
                            CHECK(std::memcmp(og.data(), pkts[s].data(), S) == 0);
                        }
                    }

                    // (b) R2-U6(d): Cold slot_q == 14 populates (s2_delta == 1), cold slot_q == 15
                    //     suppresses speculative populate (s2_delta == 0), warm slot_q == 15 hits (s2_delta == 1)!
                    for (int mode = 0; mode < 3; ++mode) {
                        GuardedBuf egb, esgb, dgb, dsgb;
                        Workspace ews = make_guarded_external_ws(
                            egb, StreamEncoder::required_workspace_bytes(cfg), side, 0u, 0xCCu);
                        Workspace escr = make_guarded_external_ws(
                            esgb, StreamEncoder::required_scratch_bytes(cfg), side, 0u, 0xCCu);
                        Workspace dws = make_guarded_external_ws(
                            dgb, StreamDecoder::required_workspace_bytes(cfg), side, 0u, 0xCCu);
                        Workspace dscr = make_guarded_external_ws(
                            dsgb, StreamDecoder::required_scratch_bytes(cfg), side, 0u, 0xCCu);
                        StreamEncoder enc;
                        StreamDecoder dec;
                        CHECK(is_ok(enc.reset(cfg, ews)));
                        CHECK(is_ok(dec.reset(cfg, dws)));

                        for (size_t i = 0u; i < 256u; ++i) {
                            CHECK(is_ok(enc.add_source_packet(static_cast<uint64_t>(i), pkts[i].data())));
                            // mode 0 & mode 2 use deg_hint == 2 (two drops: 17 & 18) so cold slot_q == 14
                            // exercises Stage-2 coset cache population rather than the a63-4 cold-singleton
                            // direct-Cauchy fast path (deg_hint == 1); mode 1 uses 1 drop on dead lane 15.
                            const bool drop = (i == 17u) || (mode != 1 && i == 18u);
                            if (!drop) {
                                CHECK(is_ok(dec.add_source_packet(static_cast<uint64_t>(i), pkts[i].data(), dscr)));
                            }
                        }
                        GuardedBuf rg(wire, side);
                        RepairHeader rh{};
                        if (mode == 2) {
                            // Pre-populate chunk_cache on slot_q == 0 so warm slot_q == 15 hits!
                            const uint64_t s2_w0 = dec.stats().stage2_chunk_cancellations;
                            CHECK(is_ok(enc.emit_repair(rg.data(), &rh, escr)));
                            CHECK((rh.repair_coord & (kStreamCosetSize - 1u)) == 0u);
                            CHECK(is_ok(dec.add_repair_packet(rh, rg.data(), wire, dscr)));
                            CHECK(dec.stats().stage2_chunk_cancellations - s2_w0 == 1u);
                        }
                        const uint32_t target_q = (mode == 0) ? 14u : 15u;
                        while (enc.next_repair_seq() < target_q) {
                            CHECK(is_ok(enc.emit_repair(rg.data(), &rh, escr)));
                        }
                        CHECK(is_ok(enc.emit_repair(rg.data(), &rh, escr)));
                        CHECK((rh.repair_coord & (kStreamCosetSize - 1u)) == target_q);
                        const uint64_t s2_before = dec.stats().stage2_chunk_cancellations;
                        CHECK(is_ok(dec.add_repair_packet(rh, rg.data(), wire, dscr)));
                        const uint64_t s2_delta = dec.stats().stage2_chunk_cancellations - s2_before;
                        if (mode == 1) {
                            CHECK(s2_delta == 0u);  // Cold dead lane slot_q == 15 skips speculative populate!
                        } else {
                            CHECK(s2_delta == 1u);  // Cold slot_q == 14 populates; warm slot_q == 15 hits!
                        }
                        if (mode == 0) {
                            // Feed lane 15 -> hits the chunk cache populated by slot_q == 14 and recovers both!
                            CHECK(is_ok(enc.emit_repair(rg.data(), &rh, escr)));
                            CHECK((rh.repair_coord & (kStreamCosetSize - 1u)) == 15u);
                            const uint64_t s2_hit = dec.stats().stage2_chunk_cancellations;
                            CHECK(is_ok(dec.add_repair_packet(rh, rg.data(), wire, dscr)));
                            CHECK(dec.stats().stage2_chunk_cancellations - s2_hit == 1u);
                        }
                        CHECK(dec.unresolved_erasure_count() == 0u && dec.active_equation_count() == 0u);
                        GuardedBuf og(S, side);
                        CHECK(dec.has_source_packet(17u));
                        fill_complement(og.data(), pkts[17].data(), S);
                        CHECK(is_ok(dec.copy_source_packet(17u, og.data())));
                        CHECK(std::memcmp(og.data(), pkts[17].data(), S) == 0);
                        if (mode != 1) {
                            CHECK(dec.has_source_packet(18u));
                            fill_complement(og.data(), pkts[18].data(), S);
                            CHECK(is_ok(dec.copy_source_packet(18u, og.data())));
                            CHECK(std::memcmp(og.data(), pkts[18].data(), S) == 0);
                        }
                    }
                }
            }
        }

        // Full 16-lane coset sweep (slot_q = 0..15 + s1_planes LRU + Flat256/DyadicRamp)
        // across ALL 7 host ISAs x 7 odd S x BOTH Head & Tail PROT_NONE guard pages!
        for (IsaLevel isa : isas) {
            ScopedIsaOverride guard_isa(isa);
            CHECK(guard_isa.applied());
            for (size_t S : {size_t{1u}, size_t{3u}, size_t{17u}, size_t{37u},
                             size_t{63u}, size_t{65u}, size_t{1409u}}) {
                StreamConfig cfg{};
                cfg.window_size = 256u;
                cfg.packet_bytes = S;
                cfg.parity_field = ((S & 2u) != 0u) ? StreamParityField::GF32 : StreamParityField::GF16;
                cfg.chunk_schedule = ((S & 4u) != 0u) ? StreamChunkSchedule::DyadicRamp
                                                      : StreamChunkSchedule::Flat256;
                const size_t N = 270u;
                std::vector<std::vector<uint8_t>> pkts(N, std::vector<uint8_t>(S));
                for (size_t i = 0u; i < N; ++i) {
                    fill_deterministic(pkts[i].data(), S, static_cast<uint64_t>(i), 0x9500ull + S);
                }

                for (GuardSide side : {GuardSide::Head, GuardSide::Tail}) {
                    GuardedBuf egb, esgb, dgb, dsgb;
                    Workspace ews = make_guarded_external_ws(
                        egb, StreamEncoder::required_workspace_bytes(cfg), side, 0u, 0xCCu);
                    Workspace escr = make_guarded_external_ws(
                        esgb, StreamEncoder::required_scratch_bytes(cfg), side, 0u, 0xCCu);
                    Workspace dws = make_guarded_external_ws(
                        dgb, StreamDecoder::required_workspace_bytes(cfg), side, 0u, 0xCCu);
                    Workspace dscr = make_guarded_external_ws(
                        dsgb, StreamDecoder::required_scratch_bytes(cfg), side, 0u, 0xCCu);

                    StreamEncoder enc;
                    StreamDecoder dec;
                    CHECK(is_ok(enc.reset(cfg, ews)));
                    CHECK(is_ok(dec.reset(cfg, dws)));

                    for (size_t i = 0u; i < N; ++i) {
                        GuardedBuf sg(S, side);
                        std::memcpy(sg.data(), pkts[i].data(), S);
                        CHECK(is_ok(enc.add_source_packet(static_cast<uint64_t>(i), sg.data())));
                        const bool drop = (i >= 240u && i < 256u);  // 16-pkt burst inside damaged chunk!
                        if (!drop) {
                            CHECK(is_ok(dec.add_source_packet(static_cast<uint64_t>(i), sg.data(), dscr)));
                        }
                    }
                    const size_t rlen = enc.repair_wire_bytes();
                    for (int r = 0; r < 16; ++r) {
                        GuardedBuf rg(rlen, side);
                        RepairHeader rh{};
                        CHECK(is_ok(enc.emit_repair(rg.data(), &rh, escr)));
                        CHECK(is_ok(dec.add_repair_packet(rh, rg.data(), rlen, dscr)));
                    }
                    CHECK(dec.unresolved_erasure_count() == 0u);
                    GuardedBuf og(S, side);
                    for (size_t i = 240u; i < 256u; ++i) {
                        CHECK(dec.has_source_packet(static_cast<uint64_t>(i)));
                        fill_complement(og.data(), pkts[i].data(), S);
                        CHECK(is_ok(dec.copy_source_packet(static_cast<uint64_t>(i), og.data())));
                        CHECK(std::memcmp(og.data(), pkts[i].data(), S) == 0);
                    }
                }
            }
        }
    }

    ++g_sections_passed;
    std::printf("  -> PASS\n");
}

// ============================================================================
// Section 6: Hostile C ABI Torture (Shared Pool Refcount, Wrap, Overlaps & Framing)
// ============================================================================

void test_wave_b3d_hostile_c_abi_torture() {
#if !defined(SERVAL_ADVERSARIAL_HAS_C_ABI)
    std::printf("[6/7] Hostile C ABI Torture... (skipped: serval_c not linked)\n");
    ++g_sections_skipped;
    return;
#else
    std::printf("[6/7] Hostile C ABI Torture (Pool Refcount, Wrap, Overlaps & Stream Framing)...\n");
    CHECK(serval_abi_version() == SERVAL_C_ABI_VERSION);

    // 6a. Shared serval_thread_pool_t* abuse, invalid num_threads, pointer-wrap & destroy-before-handle refcount!
    {
        CHECK(serval_thread_pool_destroy(nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_thread_pool_num_threads(nullptr) == 0u);
        CHECK(serval_thread_pool_create(2u, nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_thread_pool_create(2u, make_wrap_ptr<serval_thread_pool_t*>(1u)) ==
              SERVAL_STATUS_INVALID_SIZE);

        for (uint32_t bad_t : {uint32_t{SERVAL_MAX_THREADS + 1u}, 256u, std::numeric_limits<uint32_t>::max()}) {
            serval_thread_pool_t* p = reinterpret_cast<serval_thread_pool_t*>(uintptr_t{0x1234u});
            CHECK(serval_thread_pool_create(bad_t, &p) == SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(p == nullptr);
        }

        for (uint32_t n : {0u, 1u, 4u}) {
            serval_thread_pool_t* p = nullptr;
            CHECK(serval_thread_pool_create(n, &p) == SERVAL_STATUS_OK && p != nullptr);
            CHECK(serval_thread_pool_num_threads(p) == ((n == 0u) ? 1u : n));
            CHECK(serval_thread_pool_destroy(p) == SERVAL_STATUS_OK);
        }

        serval_thread_pool_t* shared_pool = nullptr;
        CHECK(serval_thread_pool_create(4u, &shared_pool) == SERVAL_STATUS_OK);
        CHECK(serval_thread_pool_num_threads(shared_pool) == 4u);

        serval_stream_config_t scfg{};
        serval_stream_config_default(&scfg);
        scfg.window_size = 32u;
        scfg.packet_bytes = 37u;
        scfg.num_threads = 1u;

        {
            auto* const kSentSE = reinterpret_cast<serval_stream_encoder_t*>(uintptr_t{0x3456u});
            auto* const kSentSD = reinterpret_cast<serval_stream_decoder_t*>(uintptr_t{0x4567u});

            {
                alignas(64) uint8_t ov_raw[128]{};
                uint8_t ov_snap[128]{};

                std::memset(ov_raw, 0x5Au, sizeof(ov_raw));
                auto* ov_scfg = ::new (static_cast<void*>(ov_raw)) serval_stream_config_t{};
                *ov_scfg = scfg;
                auto* ov_se = ::new (static_cast<void*>(ov_raw + 8u)) serval_stream_encoder_t*(kSentSE);
                std::memcpy(ov_snap, ov_raw, sizeof(ov_raw));
                CHECK(serval_stream_encoder_create_with_pool(ov_scfg, shared_pool, ov_se) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(*ov_se == kSentSE && std::memcmp(ov_raw, ov_snap, sizeof(ov_raw)) == 0);

                std::memset(ov_raw, 0x5Au, sizeof(ov_raw));
                ov_scfg = ::new (static_cast<void*>(ov_raw)) serval_stream_config_t{};
                *ov_scfg = scfg;
                auto* ov_sd = ::new (static_cast<void*>(ov_raw + 8u)) serval_stream_decoder_t*(kSentSD);
                std::memcpy(ov_snap, ov_raw, sizeof(ov_raw));
                CHECK(serval_stream_decoder_create_with_pool(ov_scfg, nullptr, nullptr, shared_pool, ov_sd) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(*ov_sd == kSentSD && std::memcmp(ov_raw, ov_snap, sizeof(ov_raw)) == 0);
            }

            serval_stream_config_t bad_scfg = scfg;
            bad_scfg.num_threads = SERVAL_MAX_THREADS + 1u;
            serval_stream_encoder_t* se = kSentSE;
            serval_stream_decoder_t* sd = kSentSD;
            CHECK(serval_stream_encoder_create_with_pool(&bad_scfg, shared_pool, &se) ==
                  SERVAL_STATUS_INVALID_ARGUMENT && se == nullptr);
            CHECK(serval_stream_decoder_create_with_pool(&bad_scfg, nullptr, nullptr, shared_pool, &sd) ==
                  SERVAL_STATUS_INVALID_ARGUMENT && sd == nullptr);
            for (uint32_t bad_w : {0u, 15u, 16385u}) {
                serval_stream_config_t bw = scfg;
                bw.window_size = bad_w;
                se = kSentSE;
                sd = kSentSD;
                CHECK(serval_stream_encoder_create_with_pool(&bw, shared_pool, &se) ==
                      SERVAL_STATUS_INVALID_ARGUMENT && se == nullptr);
                CHECK(serval_stream_decoder_create_with_pool(&bw, nullptr, nullptr, shared_pool, &sd) ==
                      SERVAL_STATUS_INVALID_ARGUMENT && sd == nullptr);
            }
            {
                serval_stream_config_t bf = scfg;
                bf.parity_field = 2u;
                se = kSentSE;
                CHECK(serval_stream_encoder_create_with_pool(&bf, shared_pool, &se) ==
                      SERVAL_STATUS_INVALID_ARGUMENT && se == nullptr);
                bf = scfg;
                bf.chunk_schedule = 2u;
                sd = kSentSD;
                CHECK(serval_stream_decoder_create_with_pool(&bf, nullptr, nullptr, shared_pool, &sd) ==
                      SERVAL_STATUS_INVALID_ARGUMENT && sd == nullptr);
            }
            se = kSentSE;
            sd = kSentSD;
            CHECK(serval_stream_encoder_create_with_pool(
                      make_wrap_ptr<serval_stream_config_t>(4u), shared_pool, &se) ==
                  SERVAL_STATUS_INVALID_SIZE && se == kSentSE);
            CHECK(serval_stream_decoder_create_with_pool(
                      make_wrap_ptr<serval_stream_config_t>(4u), nullptr, nullptr, shared_pool, &sd) ==
                  SERVAL_STATUS_INVALID_SIZE && sd == kSentSD);
        }

        // Sole-owner refcount isolation for StreamEncoder and StreamDecoder
        {
            std::vector<uint8_t> iso_src(16u * 37u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                fill_deterministic(iso_src.data() + static_cast<size_t>(i) * 37u, 37u, i, 0xA150ull);
            }
            serval_stream_repair_header_t iso_shdr{};
            uint8_t iso_srep[64]{};
            size_t iso_srlen = 0u;
            {
                serval_thread_pool_t* sp = nullptr;
                CHECK(serval_thread_pool_create(4u, &sp) == SERVAL_STATUS_OK);
                serval_stream_encoder_t* h = nullptr;
                serval_stream_config_t s1 = scfg;
                s1.num_threads = 1u;
                CHECK(serval_stream_encoder_create_with_pool(&s1, sp, &h) == SERVAL_STATUS_OK);
                CHECK(serval_thread_pool_destroy(sp) == SERVAL_STATUS_OK);
                CHECK(serval_stream_encoder_num_threads(h) == 4u);
                s1.num_threads = 2u;
                CHECK(serval_stream_encoder_reset(h, nullptr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_encoder_reset(h, &s1) == SERVAL_STATUS_OK);
                CHECK(serval_stream_encoder_num_threads(h) == 4u);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    CHECK(serval_stream_encoder_add_source_packet(
                              h, i, iso_src.data() + static_cast<size_t>(i) * 37u, 37u) == SERVAL_STATUS_OK);
                }
                iso_srlen = serval_stream_encoder_repair_wire_bytes(h);
                CHECK(iso_srlen <= sizeof(iso_srep));
                CHECK(serval_stream_encoder_emit_repair(h, iso_srep, iso_srlen, &iso_shdr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_encoder_destroy(h) == SERVAL_STATUS_OK);
            }
            {
                serval_thread_pool_t* sp = nullptr;
                CHECK(serval_thread_pool_create(4u, &sp) == SERVAL_STATUS_OK);
                serval_stream_decoder_t* h = nullptr;
                serval_stream_config_t s1 = scfg;
                s1.num_threads = 1u;
                CHECK(serval_stream_decoder_create_with_pool(&s1, nullptr, nullptr, sp, &h) == SERVAL_STATUS_OK);
                CHECK(serval_thread_pool_destroy(sp) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_num_threads(h) == 4u);
                s1.num_threads = 2u;
                CHECK(serval_stream_decoder_reset(h, nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_reset(h, &s1, nullptr, nullptr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_num_threads(h) == 4u);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    if (i != 5u) {
                        CHECK(serval_stream_decoder_add_source_packet(
                                  h, i, iso_src.data() + static_cast<size_t>(i) * 37u, 37u) == SERVAL_STATUS_OK);
                    }
                }
                CHECK(serval_stream_decoder_add_repair_packet(h, &iso_shdr, iso_srep, iso_srlen) ==
                      SERVAL_STATUS_OK);
                uint64_t rseq = 999u;
                uint8_t got5[37]{};
                fill_complement(got5, iso_src.data() + 5u * 37u, 37u);
                size_t got_w = 0u;
                CHECK(serval_stream_decoder_pop_recovered(h, &rseq, got5, sizeof(got5), &got_w) ==
                      SERVAL_STATUS_OK);
                CHECK(rseq == 5u && got_w == 37u &&
                      std::memcmp(got5, iso_src.data() + 5u * 37u, 37u) == 0);
                CHECK(serval_stream_decoder_destroy(h) == SERVAL_STATUS_OK);
            }
        }

        serval_stream_encoder_t* senc = nullptr;
        serval_stream_decoder_t* sdec = nullptr;
        CHECK(serval_stream_encoder_create_with_pool(&scfg, shared_pool, &senc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_create_with_pool(&scfg, nullptr, nullptr, shared_pool, &sdec) ==
              SERVAL_STATUS_OK);

        CHECK(serval_thread_pool_destroy(shared_pool) == SERVAL_STATUS_OK);
        shared_pool = nullptr;

        CHECK(serval_stream_encoder_num_threads(senc) == 4u);
        CHECK(serval_stream_decoder_num_threads(sdec) == 4u);

        scfg.num_threads = 2u;
        CHECK(serval_stream_encoder_reset(senc, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_reset(senc, &scfg) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_reset(sdec, nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_reset(sdec, &scfg, nullptr, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_num_threads(senc) == 4u);
        CHECK(serval_stream_decoder_num_threads(sdec) == 4u);

        {
            std::vector<uint8_t> src(16u * 37u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                fill_deterministic(src.data() + static_cast<size_t>(i) * 37u, 37u, i, 0xA100ull);
                CHECK(serval_stream_encoder_add_source_packet(
                          senc, i, src.data() + static_cast<size_t>(i) * 37u, 37u) == SERVAL_STATUS_OK);
                if (i != 3u) {
                    CHECK(serval_stream_decoder_add_source_packet(
                              sdec, i, src.data() + static_cast<size_t>(i) * 37u, 37u) == SERVAL_STATUS_OK);
                }
            }
            serval_stream_repair_header_t shdr{};
            uint8_t srep[64]{};
            const size_t srlen = serval_stream_encoder_repair_wire_bytes(senc);
            CHECK(serval_stream_encoder_emit_repair(senc, srep, srlen, &shdr) == SERVAL_STATUS_OK);
            CHECK(serval_stream_decoder_add_repair_packet(sdec, &shdr, srep, srlen) == SERVAL_STATUS_OK);
            uint64_t rseq = 999u;
            uint8_t got3[37]{};
            size_t got_w = 0u;
            CHECK(serval_stream_decoder_pop_recovered(sdec, &rseq, got3, sizeof(got3), &got_w) ==
                  SERVAL_STATUS_OK);
            CHECK(rseq == 3u && got_w == 37u &&
                  std::memcmp(got3, src.data() + 3u * 37u, 37u) == 0);
        }

        CHECK(serval_stream_encoder_destroy(senc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_destroy(sdec) == SERVAL_STATUS_OK);
    }

    // 6b. C ABI compact/relative streaming framing hostile checks
    {
        CHECK(serval_isa_supported(static_cast<serval_isa_t>(8u)) == 0);
        CHECK(serval_isa_supported(static_cast<serval_isa_t>(std::numeric_limits<uint32_t>::max())) == 0);
        CHECK(serval_set_forced_isa(static_cast<serval_isa_t>(99u)) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_repair_wire_bytes(37u, 2u) == 0u);

        size_t wr = 0u;
        size_t rd = 0u;
        serval_stream_repair_header_t sh{100u, 164u, 7u, 0x8025u, 0u, 0u};
        CHECK(serval_stream_repair_header_is_canonical_anchored(&sh) == 1);
        CHECK(serval_stream_repair_header_serialize_compact(&sh, make_wrap_ptr<uint8_t>(2u), 14u, &wr) ==
              SERVAL_STATUS_INVALID_SIZE);
        uint8_t sbuf[14]{};
        CHECK(serval_stream_repair_header_serialize_relative(&sh, sbuf, 6u, &wr) == SERVAL_STATUS_OK);
        CHECK(wr == 6u);
        serval_stream_repair_header_t sh2{0x1111u, 0x2222u, 0xDEADBEEFull, 0xFFFFu, 0xAAAAu, 0xBBBBu};
        CHECK(serval_stream_repair_header_deserialize_relative(
                  sbuf, 6u, 0u, SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN, &sh2, &rd) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_repair_header_deserialize_relative(sbuf, 6u, 50u, 200u, &sh2, &rd) ==
              SERVAL_STATUS_OK);
        CHECK(rd == 6u && sh2.win_start == 100u && sh2.win_end_exclusive == 164u &&
              sh2.repair_coord == 0x8025u && sh2.flags == 0u && sh2.repair_seq == 0u &&
              sh2.reserved == 0u);
        serval_stream_repair_header_t sh32{
            100u, 164u, 9u, stream_repair_coord(23u, StreamParityField::GF32, 3u),
            SERVAL_STREAM_REPAIR_FLAG_GF32, 0u};
        CHECK(serval_stream_repair_header_serialize_relative(&sh32, sbuf, 7u, &wr) == SERVAL_STATUS_OK);
        CHECK(wr == 7u);
        serval_stream_repair_header_t sh32_out{0x1u, 0x2u, 0xCAFEBABEull, 0x3u, 0x4u, 0x5u};
        CHECK(serval_stream_repair_header_deserialize_relative(sbuf, 7u, 50u, 200u, &sh32_out, &rd) ==
              SERVAL_STATUS_OK);
        CHECK(rd == 7u && sh32_out.win_start == 100u && sh32_out.win_end_exclusive == 164u &&
              sh32_out.repair_coord == sh32.repair_coord &&
              sh32_out.flags == SERVAL_STREAM_REPAIR_FLAG_GF32 &&
              sh32_out.repair_seq == 0u && sh32_out.reserved == 0u);
        CHECK(serval_stream_compact_frame_serialize_source(
                  kStreamMaxSequence + 1u, sbuf, 9u, &wr) == SERVAL_STATUS_INVALID_ARGUMENT);
    }

    ++g_sections_passed;
    std::printf("  -> PASS\n");
#endif
}

struct CountingPoolAdapter {
    ParallelForFn inner{};
    std::atomic<uint64_t> dispatches{0u};
    std::atomic<uint64_t> worker_runs{0u};

    struct TaskWrap {
        CountingPoolAdapter* self;
        ParallelRangeFn orig_task;
        void* orig_ctx;
    };

    static void wrapped_task(void* ctx, uint32_t worker_id, size_t begin, size_t end) noexcept {
        auto* w = static_cast<TaskWrap*>(ctx);
        if (worker_id > 0u) {
            w->self->worker_runs.fetch_add(1u, std::memory_order_relaxed);
        }
        w->orig_task(w->orig_ctx, worker_id, begin, end);
    }

    static void dispatch(void* user_ctx,
                         size_t begin,
                         size_t end,
                         ParallelRangeFn task,
                         void* task_ctx) noexcept {
        auto* self = static_cast<CountingPoolAdapter*>(user_ctx);
        self->dispatches.fetch_add(1u, std::memory_order_relaxed);
        TaskWrap wrap{self, task, task_ctx};
        self->inner.dispatch(self->inner.user_ctx, begin, end, &wrapped_task, &wrap);
    }

    [[nodiscard]] ParallelForFn fn() noexcept {
        return ParallelForFn{&dispatch, this, inner.num_threads};
    }
};

void test_multithread_hostile_concurrent_tsan() {
    std::printf("[7/7] Multi-Thread Hostile Concurrent Abuse (C++20 Stream + C ABI shared pool TSan)...\n");

    // 7a. C++20 8-thread concurrent StreamEncoder/StreamDecoder sharing ONE ThreadPool(4)
    {
        ThreadPool shared_tp(4u, AffinityPolicy::None);
        CountingPoolAdapter pool_adapter{};
        pool_adapter.inner = shared_tp.parallel_for_fn();
        const ParallelForFn shared_pfn = pool_adapter.fn();

        static constexpr uint32_t kWorkers = 8u;
        std::atomic<uint32_t> ready{0u};
        std::atomic<bool> go{false};
        std::vector<std::thread> threads;
        threads.reserve(kWorkers);

        for (uint32_t tid = 0u; tid < kWorkers; ++tid) {
            threads.emplace_back([&, tid]() {
                StreamConfig cfg{};
                cfg.window_size = 32u;
                cfg.packet_bytes = 16385u;  // 16 * 16385 B > 256 KiB parallel slab threshold!
                cfg.parity_field = ((tid & 1u) != 0u) ? StreamParityField::GF32 : StreamParityField::GF16;
                cfg.key_seed = tid + 7u;

                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                StreamDecoder dec;
                CHECK(is_ok(enc.reset(cfg, ews)));
                CHECK(is_ok(dec.reset(cfg, dws)));

                std::vector<std::vector<uint8_t>> pkts(24u, std::vector<uint8_t>(cfg.packet_bytes));
                for (uint32_t i = 0u; i < 24u; ++i) {
                    fill_deterministic(pkts[i].data(), cfg.packet_bytes, i, 0xB100ull + tid);
                }
                const size_t rlen = enc.repair_wire_bytes();
                std::vector<std::vector<uint8_t>> reps(4u, std::vector<uint8_t>(rlen));
                std::vector<uint8_t*> rptrs(4u);
                std::vector<const uint8_t*> rcptrs(4u);
                std::vector<size_t> rlens(4u, rlen);
                std::vector<RepairHeader> hdrs(4u);
                for (uint32_t r = 0u; r < 4u; ++r) {
                    rptrs[r] = reps[r].data();
                    rcptrs[r] = reps[r].data();
                }

                ready.fetch_add(1u, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }

                for (uint32_t iter = 0u; iter < 6u; ++iter) {
                    const ParallelForFn pfn = (((tid + iter) & 1u) != 0u) ? shared_pfn : ParallelForFn{};
                    ews.reset();
                    dws.reset();
                    CHECK(is_ok(enc.reset(cfg, ews)));
                    CHECK(is_ok(dec.reset(cfg, dws)));
                    for (uint32_t i = 0u; i < 24u; ++i) {
                        CHECK(is_ok(enc.add_source_packet(i, pkts[i].data())));
                        if (i < 6u || i >= 10u) {
                            CHECK(is_ok(dec.add_source_packet(i, pkts[i].data(), dscr, pfn)));
                        }
                    }
                    CHECK(is_ok(enc.emit_repair_batch(4u, rptrs.data(), hdrs.data(), escr, pfn)));
                    CHECK(is_ok(dec.add_repair_batch(hdrs.data(), rcptrs.data(), rlens.data(), 4u, dscr, pfn)));
                    for (uint32_t i = 6u; i < 10u; ++i) {
                        CHECK(dec.has_source_packet(i));
                        std::vector<uint8_t> got(cfg.packet_bytes);
                        CHECK(is_ok(dec.copy_source_packet(i, got.data())));
                        CHECK(std::memcmp(got.data(), pkts[i].data(), cfg.packet_bytes) == 0);
                    }
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < kWorkers) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (std::thread& th : threads) th.join();
        CHECK(pool_adapter.dispatches.load(std::memory_order_relaxed) > 0u);
    }

#if defined(SERVAL_ADVERSARIAL_HAS_C_ABI)
    // 7b. C ABI 8-thread concurrent shared serval_thread_pool_t*(4) + private Stream pairs + hostile errors!
    {
        serval_thread_pool_t* shared_pool = nullptr;
        CHECK(serval_thread_pool_create(4u, &shared_pool) == SERVAL_STATUS_OK);

        static constexpr uint32_t kWorkers = 8u;
        std::atomic<uint32_t> ready{0u};
        std::atomic<bool> go{false};
        std::vector<std::thread> threads;
        threads.reserve(kWorkers);

        for (uint32_t tid = 0u; tid < kWorkers; ++tid) {
            threads.emplace_back([&, tid]() {
                serval_stream_config_t scfg{};
                serval_stream_config_default(&scfg);
                scfg.window_size = 32u;
                scfg.packet_bytes = 65u;
                serval_stream_encoder_t* senc_shared = nullptr;
                serval_stream_decoder_t* sdec_shared = nullptr;
                serval_stream_encoder_t* senc_priv = nullptr;
                serval_stream_decoder_t* sdec_priv = nullptr;
                CHECK(serval_stream_encoder_create_with_pool(&scfg, shared_pool, &senc_shared) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_create_with_pool(&scfg, nullptr, nullptr, shared_pool, &sdec_shared) ==
                      SERVAL_STATUS_OK);
                CHECK(serval_stream_encoder_create_with_pool(&scfg, nullptr, &senc_priv) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_create_with_pool(&scfg, nullptr, nullptr, nullptr, &sdec_priv) ==
                      SERVAL_STATUS_OK);

                uint8_t stream_src[8][65]{};
                const size_t srlen = serval_stream_encoder_repair_wire_bytes(senc_priv);
                CHECK(srlen > 0u && srlen <= 128u);
                std::vector<uint8_t> stream_ref_rep(srlen, 0u);
                serval_stream_repair_header_t stream_ref_hdr{};
                for (size_t s = 0u; s < 8u; ++s) {
                    fill_deterministic(stream_src[s], 65u, static_cast<uint64_t>(s), 0xB300ull + tid);
                    CHECK(serval_stream_encoder_add_source_packet(
                              senc_priv, static_cast<uint64_t>(s), stream_src[s], 65u) == SERVAL_STATUS_OK);
                }
                CHECK(serval_stream_encoder_emit_repair(
                          senc_priv, stream_ref_rep.data(), srlen, &stream_ref_hdr) == SERVAL_STATUS_OK);

                ready.fetch_add(1u, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }

                for (uint32_t iter = 0u; iter < 12u; ++iter) {
                    serval_stream_encoder_t* senc = ((iter & 1u) != 0u) ? senc_shared : senc_priv;
                    serval_stream_decoder_t* sdec = ((iter & 1u) != 0u) ? sdec_shared : sdec_priv;
                    CHECK(serval_stream_encoder_reset(senc, nullptr) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_decoder_reset(sdec, nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
                    for (size_t s = 0u; s < 8u; ++s) {
                        CHECK(serval_stream_encoder_add_source_packet(
                                  senc, static_cast<uint64_t>(s), stream_src[s], 65u) == SERVAL_STATUS_OK);
                        if (s != 2u) {
                            CHECK(serval_stream_decoder_add_source_packet(
                                      sdec, static_cast<uint64_t>(s), stream_src[s], 65u) ==
                                  SERVAL_STATUS_OK);
                        }
                    }
                    serval_stream_repair_header_t rh{};
                    uint8_t srw[128]{};
                    fill_complement(srw, stream_ref_rep.data(), srlen);
                    CHECK(serval_stream_encoder_emit_repair(senc, srw, srlen, &rh) == SERVAL_STATUS_OK);
                    CHECK(rh.win_start == stream_ref_hdr.win_start &&
                          rh.win_end_exclusive == stream_ref_hdr.win_end_exclusive &&
                          rh.repair_coord == stream_ref_hdr.repair_coord);
                    CHECK(std::memcmp(srw, stream_ref_rep.data(), srlen) == 0);
                    CHECK(serval_stream_decoder_add_repair_packet(sdec, &rh, srw, srlen) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_decoder_has_source_packet(sdec, 2u) == 1);
                    uint64_t rec_seq = 999u;
                    uint8_t got2[65]{};
                    fill_complement(got2, stream_src[2], 65u);
                    size_t got_w = 0u;
                    CHECK(serval_stream_decoder_pop_recovered(sdec, &rec_seq, got2, 65u, &got_w) ==
                          SERVAL_STATUS_OK);
                    CHECK(rec_seq == 2u && got_w == 65u &&
                          std::memcmp(got2, stream_src[2], 65u) == 0);

                    // Interleaved hostile errors on shared stream handles
                    CHECK(serval_stream_encoder_add_source_packet(senc, 999u, nullptr, 65u) ==
                          SERVAL_STATUS_INVALID_ARGUMENT);
                    CHECK(serval_stream_decoder_add_repair_packet(sdec, &rh, srw, srlen - 1u) ==
                          SERVAL_STATUS_INVALID_SIZE);
                }

                CHECK(serval_stream_encoder_destroy(senc_shared) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_destroy(sdec_shared) == SERVAL_STATUS_OK);
                CHECK(serval_stream_encoder_destroy(senc_priv) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_destroy(sdec_priv) == SERVAL_STATUS_OK);
            });
        }
        while (ready.load(std::memory_order_acquire) < kWorkers) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (std::thread& th : threads) th.join();
        CHECK(serval_thread_pool_destroy(shared_pool) == SERVAL_STATUS_OK);
    }
#endif

    ++g_sections_passed;
    std::printf("  -> PASS\n");
}

}  // namespace

int main(int argc, char** argv) {
    static constexpr int kTotalSections = 7;
    int only_section = 0;
    if (argc != 1) {
        if (argc != 3 || std::strcmp(argv[1], "--section") != 0) {
            std::fprintf(stderr, "Usage: %s [--section <1..%d>]\n",
                         (argc > 0 && argv[0] != nullptr) ? argv[0] : "test_adversarial_api",
                         kTotalSections);
            return 2;
        }
        const char* arg = argv[2];
        const size_t arg_len = (arg != nullptr) ? std::strlen(arg) : 0u;
        int parsed = 0;
        const auto res = std::from_chars(arg, arg + arg_len, parsed);
        if (arg_len == 0u || res.ec != std::errc{} || res.ptr != arg + arg_len ||
            parsed < 1 || parsed > kTotalSections) {
            std::fprintf(stderr, "Invalid --section value '%s' (expected integer in 1..%d)\n",
                         (arg != nullptr) ? arg : "", kTotalSections);
            return 2;
        }
        only_section = parsed;
    }
    std::printf("=== Serval Adversarial API Security & Input-Validation Suite ===\n");
    const std::vector<IsaLevel> isas = host_supported_isas();
    std::printf("Host supported ISAs (%zu):", isas.size());
    for (IsaLevel isa : isas) {
        std::printf(" %s", isa_name(isa));
    }
    std::printf("\n");

    if (only_section == 0 || only_section == 1) test_workspace_and_thread_pool_abuse();
    if (only_section == 0 || only_section == 2) test_stream_adversarial();
    if (only_section == 0 || only_section == 3) test_asymmetric_thread_counts();
    if (only_section == 0 || only_section == 4) test_stateful_adversarial_fuzz();
    if (only_section == 0 || only_section == 5) test_wave_ab_stream_persistent_rref_and_guards();
    if (only_section == 0 || only_section == 6) test_wave_b3d_hostile_c_abi_torture();
    if (only_section == 0 || only_section == 7) test_multithread_hostile_concurrent_tsan();

    const uint64_t expected_total = (only_section == 0) ? static_cast<uint64_t>(kTotalSections) : uint64_t{1u};
    const uint64_t executed_total = g_sections_passed + g_sections_skipped;
    CHECK(executed_total == expected_total);
    if (g_sections_skipped > 0u) {
        std::printf("\n=== %" PRIu64 "/%" PRIu64 " ADVERSARIAL SUITES PASSED (%" PRIu64
                    " skipped, %" PRIu64 " assertions) ===\n",
                    g_sections_passed,
                    expected_total - g_sections_skipped,
                    g_sections_skipped,
                    g_assertions.load(std::memory_order_relaxed));
    } else {
        std::printf("\n=== ALL %" PRIu64 "/%" PRIu64 " ADVERSARIAL SUITES PASSED (%" PRIu64
                    " assertions) ===\n",
                    g_sections_passed,
                    expected_total,
                    g_assertions.load(std::memory_order_relaxed));
    }
    return 0;
}
