// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Adversarial API Security, Input-Validation, Guard-Page & Thread-Independence Suite
// for serval / cheetah-rateless:
//   1. Workspace & ThreadPool / ParallelForFn abuse (overflow, unaligned external,
//      non-pow2 alignment, stale marks, self-move, empty/inverted/re-entrant dispatch).
//   2. FountainEncoder adversarial inputs & atomicity (invalid K/S/config, null ptrs,
//      undersized ws/scratch across 64B offsets, extreme repair_idx wraparound, canaries).
//   3. FountainEncoder & FountainDecoder OS mmap+mprotect(PROT_NONE) guard-page tests
//      across ALL host-supported ISAs (Scalar..Avx512Gfni) and 17 odd/boundary packet sizes.
//   4. FountainDecoder adversarial inputs (shortened gap & top out-of-domain IDs,
//      Knuth Alg R eviction + replay, odd-S slack corruption, partial/aliased outputs,
//      decode_block recovery after error).
//   5. StreamEncoder & StreamDecoder untrusted wire-packet attacks, division-by-zero
//      coord collisions, forged/contradictory payloads, re-entrancy & guard pages.
//   6. Asymmetric cross-thread-count independence (T_enc != T_dec: 1->8, 8->1, 16->3,
//      7->13, 64->1, 1->64) verifying bit-identical wire packets and lossless decode.
//   7. 5,000-step stateful adversarial fuzz loop mixing valid & malicious Mode 1/2 calls.
//   8. Wave A/B/B-3D C++20 FountainEncoder const emission, cache policies,
//      decode_block_stateless, R2-U4 4-Boundary Fusion, W1/W5+ Tier-32 & compact headers.
//   9. Wave A/B Track T2/T3 StreamEncoder overlap/reset & StreamDecoder PersistentRref
//      (m > max_m_rref), R2-U6, W2 0xCC-poisoned reset, callback move/destroy & guard pages.
//  10. Wave B-3D hostile C ABI torture (all 18 new symbols + framing + pool refcount,
//      pointer-wrap, every overlap permutation, -1 B scratch, guard pages & 7-ISA parity).
//  11. Multi-thread hostile/concurrent TSan stress (C++20 const emit + decode_block_stateless
//      + C ABI shared serval_thread_pool_t mixed with error returns).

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

// Test-hook-only Fountain decoder dispatch observability counters
// (compiled in src/internal/fountain/fountain_decoder.cpp only when CHEETAH_RATELESS_ENABLE_TEST_HOOKS=1).
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
namespace serval::detail {
void fountain_diag_set_enabled(bool enabled) noexcept;
void fountain_diag_reset() noexcept;
uint64_t fountain_diag_get(uint32_t id) noexcept;
}  // namespace serval::detail
#endif

namespace {

using namespace serval;

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
constexpr uint32_t kDiagRegbCompact = 2u;
constexpr uint32_t kDiagMidpointBypass = 7u;
constexpr uint32_t kDiagSwapRatioC2 = 9u;
constexpr uint32_t kDiagRegbFused4B = 17u;

struct ScopedFountainDiag {
    ScopedFountainDiag() noexcept {
        serval::detail::fountain_diag_reset();
        serval::detail::fountain_diag_set_enabled(true);
    }
    ~ScopedFountainDiag() noexcept {
        serval::detail::fountain_diag_set_enabled(false);
        serval::detail::fountain_diag_reset();
    }
    ScopedFountainDiag(const ScopedFountainDiag&) = delete;
    ScopedFountainDiag& operator=(const ScopedFountainDiag&) = delete;
};
#endif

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

[[nodiscard]] bool fountain_stats_equal(const FountainDecodeStats& a,
                                        const FountainDecodeStats& b) noexcept {
    return a.regime == b.regime &&
           a.active_tier == b.active_tier &&
           a.k == b.k &&
           a.domain_t == b.domain_t &&
           a.lost_source_count == b.lost_source_count &&
           a.repair_used_count == b.repair_used_count &&
           a.dense_block_count == b.dense_block_count &&
           a.sparse_repair_count == b.sparse_repair_count &&
           a.max_coord == b.max_coord;
}

#if defined(SERVAL_ADVERSARIAL_HAS_C_ABI)
[[nodiscard]] bool c_fountain_stats_equal(const serval_fountain_decode_stats_t& a,
                                          const serval_fountain_decode_stats_t& b) noexcept {
    return a.regime == b.regime &&
           a.active_tier == b.active_tier &&
           a.k == b.k &&
           a.domain_t == b.domain_t &&
           a.lost_source_count == b.lost_source_count &&
           a.repair_used_count == b.repair_used_count &&
           a.dense_block_count == b.dense_block_count &&
           a.sparse_repair_count == b.sparse_repair_count &&
           a.max_coord == b.max_coord &&
           a.reserved == b.reserved;
}
#endif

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

#if defined(SERVAL_ADVERSARIAL_HAS_C_ABI)
// Return a pointer inside `buf` (which must have >= 128 bytes of headroom) whose
// exact address satisfies `(uintptr_t)ptr % 64 == (residue & 63)`.
[[nodiscard]] uint8_t* aligned_at_residue(std::vector<uint8_t>& buf, size_t residue) noexcept {
    const uintptr_t base = reinterpret_cast<uintptr_t>(buf.data());
    const uintptr_t aligned = (base + uintptr_t{63u}) & ~uintptr_t{63u};
    return reinterpret_cast<uint8_t*>(aligned + (residue & size_t{63u}));
}
#endif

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

            // Mode 1 with forced parallel_min_work_bytes = 0
            const uint32_t K = 33u;
            const size_t S = 1029u;
            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 0u;
            cfg.parallel_min_slab_bytes = 64u;
            cfg.max_parallel_threads = 8u;

            std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
            std::vector<const uint8_t*> src_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(src[i].data(), S, i, 0x1111u);
                src_ptrs[i] = src[i].data();
            }

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
            Workspace enc_scr(FountainEncoder::required_emit_set_scratch_bytes(K, S, 16u, 8u) +
                              FountainEncoder::required_emit_scratch_bytes(K, S, 8u));
            FountainEncoder enc_ref, enc_adv;
            CHECK(is_ok(enc_ref.reset(K, S, enc_ws, cfg)));
            CHECK(is_ok(enc_ref.encode_block(src_ptrs.data())));
            std::vector<std::vector<uint8_t>> rep_ref(16u, std::vector<uint8_t>(align_up(S, 4u)));
            std::vector<uint8_t*> rep_ref_ptrs(16u);
            for (uint32_t i = 0u; i < 16u; ++i) rep_ref_ptrs[i] = rep_ref[i].data();
            CHECK(is_ok(enc_ref.emit_repair_batch(0u, 16u, rep_ref_ptrs.data(), enc_scr)));

            for (int mode = 0; mode < 2; ++mode) {
                ParallelForFn& pf = (mode == 0) ? pf_fwd : pf_rev;
                Workspace ws_a(FountainEncoder::required_workspace_bytes(K, S, cfg));
                CHECK(is_ok(enc_adv.reset(K, S, ws_a, cfg)));
                CHECK(is_ok(enc_adv.encode_block(src_ptrs.data(), pf)));

                std::vector<std::vector<uint8_t>> rep_a(16u, std::vector<uint8_t>(align_up(S, 4u)));
                std::vector<uint8_t*> rep_a_ptrs(16u);
                for (uint32_t i = 0u; i < 16u; ++i) rep_a_ptrs[i] = rep_a[i].data();
                CHECK(is_ok(enc_adv.emit_repair_batch(0u, 16u, rep_a_ptrs.data(), enc_scr, pf)));
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, i);
                    CHECK(std::memcmp(rep_a[i].data(), rep_ref[i].data(), wlen) == 0);
                }

                // Also test emit_repair_set + decode_block with adversarial pf!
                const uint32_t r_idx[8] = {15u, 2u, 300u, 0u, 2u, 70000u, 5u, 300u};
                std::vector<std::vector<uint8_t>> set_out(8u, std::vector<uint8_t>(align_up(S, 4u)));
                uint8_t* set_ptrs[8]{};
                for (uint32_t i = 0u; i < 8u; ++i) set_ptrs[i] = set_out[i].data();
                CHECK(is_ok(enc_adv.emit_repair_set(r_idx, 8u, set_ptrs, enc_scr, pf)));

                // Decode dropping 10 sources using 10 repairs + adversarial pf
                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, 8u));
                FountainDecoder dec;
                std::vector<uint32_t> pids;
                std::vector<const uint8_t*> pptrs;
                for (uint32_t i = 10u; i < K; ++i) {
                    pids.push_back(i);
                    pptrs.push_back(src[i].data());
                }
                for (uint32_t r = 0u; r < 10u; ++r) {
                    pids.push_back(K + r);
                    pptrs.push_back(rep_a[r].data());
                }
                std::vector<std::vector<uint8_t>> out(K, std::vector<uint8_t>(S, 0xEEu));
                std::vector<uint8_t*> optrs(K);
                for (uint32_t i = 0u; i < K; ++i) optrs[i] = out[i].data();
                CHECK(is_ok(dec.decode_block(K, S, pids.data(), pptrs.data(), nullptr,
                                             static_cast<uint32_t>(pids.size()),
                                             optrs.data(), dec_ws, pf, cfg)));
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(out[i].data(), src[i].data(), S) == 0);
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
// Section 2: FountainEncoder Adversarial Inputs
// ============================================================================

void test_fountain_encoder_adversarial() {
    std::printf("[2/11] FountainEncoder Adversarial Inputs & Atomicity...\n");

    // 2a. Invalid K, S, FountainConfig -> sizing helpers return 0 (zero wrap), reset rejects
    {
        static constexpr uint32_t kBadKs[] = {
            0u, FountainEncoder::kMaxK + 1u, std::numeric_limits<uint32_t>::max()
        };
        static constexpr size_t kBadSs[] = {
            0u,
            std::numeric_limits<size_t>::max(),
            std::numeric_limits<size_t>::max() - 1u,
            std::numeric_limits<size_t>::max() - 3u,
            std::numeric_limits<size_t>::max() - 63u,
        };
        Workspace ws(4096u);
        FountainEncoder enc;

        for (uint32_t bad_k : kBadKs) {
            CHECK(FountainEncoder::domain_size(bad_k) == 0u);
            CHECK(FountainEncoder::max_repair_count(bad_k) == 0u);
            CHECK(!FountainEncoder::is_source_packet(bad_k, 0u));
            CHECK(!FountainEncoder::is_valid_packet_id(bad_k, 0u));
            CHECK(FountainEncoder::repair_packet_id(bad_k, 0u) == 0u);
            CHECK(FountainEncoder::repair_coord(bad_k, 0u) == 0u);
            CHECK(FountainEncoder::packet_id_to_coord64(bad_k, 0u) == FountainEncoder::kInvalidCoord);
            CHECK(FountainEncoder::packet_wire_bytes(64u, bad_k, 0u) == 0u);
            CHECK(FountainEncoder::repair_wire_bytes_for_index(64u, bad_k, 0u) == 0u);
            CHECK(FountainEncoder::required_workspace_bytes(bad_k, 64u) == 0u);
            CHECK(FountainEncoder::required_emit_scratch_bytes(bad_k, 64u, 4u) == 0u);
            CHECK(FountainEncoder::required_emit_set_scratch_bytes(bad_k, 64u, 4u, 4u) == 0u);
            FountainPacketHeader hdr{};
            CHECK(!FountainPacketHeader::make(0u, 0u, bad_k, 64u, hdr));
            CHECK(enc.reset(bad_k, 64u, ws) == Status::InvalidArgument);
            CHECK(!enc.initialized());
        }

        for (size_t bad_s : kBadSs) {
            CHECK(FountainEncoder::required_workspace_bytes(4u, bad_s) == 0u);
            CHECK(FountainEncoder::required_emit_scratch_bytes(4u, bad_s, 1u) == 0u);
            CHECK(FountainEncoder::required_emit_set_scratch_bytes(4u, bad_s, 4u, 1u) == 0u);
            CHECK(FountainEncoder::required_workspace_bytes(1u, bad_s) == 0u);
            CHECK(enc.reset(4u, bad_s, ws) == Status::InvalidSize);
            CHECK(!enc.initialized());
        }

        // Huge S overflow combos (e.g. S = UINT32_MAX with large K)
        CHECK(FountainEncoder::max_repair_wire_bytes(std::numeric_limits<size_t>::max()) == 0u);
        CHECK(FountainEncoder::max_repair_wire_bytes(std::numeric_limits<size_t>::max() - 2u) == 0u);
        CHECK(FountainEncoder::packet_wire_bytes(std::numeric_limits<size_t>::max(), 4u, 0u) == 0u);
        CHECK(FountainEncoder::required_workspace_bytes(
                  FountainEncoder::kMaxK, std::numeric_limits<size_t>::max() / 16u) == 0u);
        CHECK(FountainEncoder::required_emit_scratch_bytes(
                  FountainEncoder::kMaxK, std::numeric_limits<size_t>::max() / 16u, 64u) == 0u);
        CHECK(FountainEncoder::required_emit_set_scratch_bytes(
                  FountainEncoder::kMaxK, std::numeric_limits<size_t>::max() / 16u, 1000u, 64u) == 0u);
        // S = UINT32_MAX with K = kMaxK: T = 2^24, 4*T*(S/4) ~ 2^56 (fits 64-bit, check no wrap)
        const size_t huge_req = FountainEncoder::required_workspace_bytes(
            FountainEncoder::kMaxK, size_t{std::numeric_limits<uint32_t>::max()});
        CHECK(huge_req == 0u || huge_req > size_t{std::numeric_limits<uint32_t>::max()});

        // Invalid FountainConfig.parallel_min_slab_bytes
        FountainConfig bad_cfg{};
        bad_cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max();
        CHECK(FountainEncoder::required_workspace_bytes(8u, 64u, bad_cfg) == 0u);
        CHECK(enc.reset(8u, 64u, ws, bad_cfg) == Status::InvalidArgument);
        bad_cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max() - 62u;
        CHECK(FountainEncoder::required_workspace_bytes(8u, 64u, bad_cfg) == 0u);
        CHECK(enc.reset(8u, 64u, ws, bad_cfg) == Status::InvalidArgument);

        // FountainPacketHeader::make / deserialize validation
        FountainPacketHeader hdr{};
        CHECK(!FountainPacketHeader::make(1u, 0u, 4u, 0u, hdr));
#if SIZE_MAX > UINT32_MAX
        CHECK(!FountainPacketHeader::make(1u, 0u, 4u, static_cast<size_t>(0x100000000ull), hdr));
#endif
        CHECK(!FountainPacketHeader::make(1u, std::numeric_limits<uint32_t>::max(), 3u, 64u, hdr));
        CHECK(FountainPacketHeader::make(1u, std::numeric_limits<uint32_t>::max(), 4u, 64u, hdr));
        uint8_t short_buf[15]{};
        CHECK(!FountainPacketHeader::deserialize(ConstByteSpan{short_buf, 15u}, hdr));
    }

    // 2b. Calls before reset()
    {
        FountainEncoder enc;
        Workspace scr(4096u);
        uint8_t buf[64]{};
        const uint8_t* sptrs[1] = {buf};
        uint8_t* optrs[1] = {buf};
        uint32_t ridx[1] = {0u};
        QuarterPlaneView qv{{buf, buf, buf, buf}, 16u, 16u};

        CHECK(!enc.initialized());
        CHECK(!enc.finalized());
        CHECK(enc.polynomial_planes().plane[0] == nullptr);
        CHECK(enc.add_source_packet(0u, buf) == Status::InvalidArgument);
        CHECK(enc.add_source_packet(0u, ConstByteSpan{buf, 64u}) == Status::InvalidArgument);
        CHECK(enc.add_source_packet(0u, ConstByteSpan{}) == Status::InvalidArgument);
        CHECK(enc.finalize_source() == Status::InvalidArgument);
        CHECK(enc.encode_block(sptrs) == Status::InvalidArgument);
        CHECK(enc.emit_repair(0u, buf, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_planes(0u, qv, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_batch(0u, 1u, optrs, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_batch(0u, 0u, nullptr, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_set(ridx, 1u, optrs, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_set(nullptr, 0u, nullptr, scr) == Status::InvalidArgument);
    }

    // 2c. Undersized workspace across starting ws.used() % 64 offsets + transactional reset
    {
        const uint32_t K = 17u;
        const size_t S = 73u;
        const size_t req = FountainEncoder::required_workspace_bytes(K, S);
        CHECK(req > 0u);

        // First initialize a valid encoder so we verify failed reset preserves live state!
        Workspace live_ws(req);
        FountainEncoder enc;
        CHECK(is_ok(enc.reset(K, S, live_ws)));
        CHECK(enc.initialized());
        CHECK(enc.source_count() == K);

        static constexpr size_t kStartOffs[] = {0u, 1u, 3u, 7u, 31u, 63u};
        for (size_t off : kStartOffs) {
            // Exact required bytes after arbitrary starting offset MUST succeed!
            std::vector<uint8_t> raw_ok(req + off + 128u);
            Workspace ext_ok = Workspace::from_external(raw_ok.data(), raw_ok.size());
            if (off > 0u) {
                CHECK(ext_ok.alloc_bytes(off, 1u) != nullptr);
            }
            FountainEncoder tmp_enc;
            CHECK(is_ok(tmp_enc.reset(K, S, ext_ok)));

            // Tiny sizes (0, 1, 63) MUST fail transactionally without corrupting `enc`
            for (size_t bad_cap : {size_t{0u}, size_t{1u}, size_t{63u}}) {
                Workspace tiny_ws(bad_cap);
                const size_t used_before = tiny_ws.used();
                CHECK(enc.reset(K, S, tiny_ws) == Status::WorkspaceTooSmall);
                CHECK(tiny_ws.used() == used_before);
                CHECK(enc.initialized() && enc.source_count() == K);
            }
        }

        // Exact tight allocation minus 1 byte MUST fail cleanly
        Workspace tight_ws(req);
        FountainEncoder probe;
        CHECK(is_ok(probe.reset(K, S, tight_ws)));
        const size_t actual_used = tight_ws.used();
        CHECK(actual_used > 1u && actual_used <= req);
        std::vector<uint8_t> raw_short(actual_used + 63u);
        Workspace short_ext = Workspace::from_external(raw_short.data(), raw_short.size());
        if (short_ext.capacity() >= actual_used) {
            // Trim exact capacity to actual_used - 1
            Workspace short_exact = Workspace::from_external(short_ext.data(), actual_used - 1u);
            CHECK(short_exact.capacity() == actual_used - 1u);
            CHECK(enc.reset(K, S, short_exact) == Status::WorkspaceTooSmall);
            CHECK(short_exact.used() == 0u);
            CHECK(enc.initialized() && enc.source_count() == K);
        }
    }

    // 2d. Bad add_source_packet, premature/double finalize, null pointers, emit before finalize
    {
        const uint32_t K = 5u;
        const size_t S = 37u;
        Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace scr(FountainEncoder::required_emit_set_scratch_bytes(K, S, 8u, 1u) +
                      FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
        FountainEncoder enc;
        CHECK(is_ok(enc.reset(K, S, ws)));

        std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
        std::vector<const uint8_t*> sptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(src[i].data(), S, i, 0x2222u);
            sptrs[i] = src[i].data();
        }

        // Null & out-of-range add_source_packet
        CHECK(enc.add_source_packet(0u, nullptr) == Status::InvalidArgument);
        CHECK(enc.add_source_packet(K, src[0].data()) == Status::InvalidArgument);
        CHECK(enc.add_source_packet(std::numeric_limits<uint32_t>::max(), src[0].data()) ==
              Status::InvalidArgument);
        CHECK(enc.add_source_packet(0u, ConstByteSpan{src[0].data(), S - 1u}) == Status::InvalidSize);

        // Emit before finalize
        CanaryBuf out_c(align_up(S, 4u), 0xCCu);
        uint8_t* optrs[1] = {out_c.data()};
        uint32_t ridx[1] = {0u};
        CHECK(enc.emit_repair(0u, out_c.data(), scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_batch(0u, 1u, optrs, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_set(ridx, 1u, optrs, scr) == Status::InvalidArgument);
        CHECK(out_c.canaries_intact() && out_c.payload_all_eq(0xCCu));

        // Add K-1 packets -> premature finalize_source returns NeedMorePackets
        for (uint32_t i = 0u; i + 1u < K; ++i) {
            CHECK(is_ok(enc.add_source_packet(i, src[i].data())));
        }
        CHECK(enc.add_source_packet(0u, src[0].data()) == Status::DuplicatePacket);
        CHECK(enc.finalize_source() == Status::NeedMorePackets);
        CHECK(!enc.finalized());

        // Add final packet -> finalize_source succeeds, double finalize is idempotent
        CHECK(is_ok(enc.add_source_packet(K - 1u, src[K - 1u].data())));
        CHECK(is_ok(enc.finalize_source()));
        CHECK(enc.finalized());
        CHECK(is_ok(enc.finalize_source()));  // double finalize!
        CHECK(enc.add_source_packet(0u, src[0].data()) == Status::InvalidArgument);

        // Null pointers in encode_block & emit_*
        CHECK(enc.encode_block(nullptr) == Status::InvalidArgument);
        std::vector<const uint8_t*> bad_sptrs = sptrs;
        bad_sptrs[K - 1u] = nullptr;
        CHECK(enc.encode_block(bad_sptrs.data()) == Status::InvalidArgument);
        CHECK(enc.finalized());  // failed encode_block left prior state finalized!

        CHECK(enc.emit_repair(0u, nullptr, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_batch(0u, 2u, nullptr, scr) == Status::InvalidArgument);
        uint8_t* bad_optrs[2] = {out_c.data(), nullptr};
        CHECK(enc.emit_repair_batch(0u, 2u, bad_optrs, scr) == Status::InvalidArgument);
        CHECK(out_c.canaries_intact() && out_c.payload_all_eq(0xCCu));

        CHECK(enc.emit_repair_set(nullptr, 2u, bad_optrs, scr) == Status::InvalidArgument);
        const uint32_t valid_ridx[2] = {0u, 1u};
        CHECK(enc.emit_repair_set(valid_ridx, 2u, nullptr, scr) == Status::InvalidArgument);
        CHECK(enc.emit_repair_set(valid_ridx, 2u, bad_optrs, scr) == Status::InvalidArgument);
        CHECK(out_c.canaries_intact() && out_c.payload_all_eq(0xCCu));

        // emit_repair_planes null plane / short plane_bytes
        uint8_t pl[4][64]{};
        QuarterPlaneView qv_bad_sz{{pl[0], pl[1], pl[2], pl[3]}, enc.plane_bytes() - 1u, 64u};
        CHECK(enc.emit_repair_planes(0u, qv_bad_sz, scr) == Status::InvalidSize);
        for (uint32_t q = 0u; q < 4u; ++q) {
            QuarterPlaneView qv_null{{pl[0], pl[1], pl[2], pl[3]}, enc.plane_bytes(), 64u};
            qv_null.plane[q] = nullptr;
            CHECK(enc.emit_repair_planes(0u, qv_null, scr) == Status::InvalidArgument);
        }

        // count == 0 succeeds even with null pointers
        CHECK(is_ok(enc.emit_repair_batch(0u, 0u, nullptr, scr)));
        CHECK(is_ok(enc.emit_repair_set(nullptr, 0u, nullptr, scr)));
    }

    // 2e. Extreme repair_idx, wraparound, unsorted/duplicate/out-of-range emit_repair_set,
    //     undersized scratch, atomic failure + untouched canaries, and K==1 zero-scratch!
    {
        for (uint32_t K : {1u, 3u, 4u, 65u}) {
            const size_t S = 41u;
            const size_t wmax = align_up(S, 4u);
            const uint32_t max_r = FountainEncoder::max_repair_count(K);
            CHECK(max_r == static_cast<uint32_t>(FountainEncoder::kMaxCoordCount - next_pow2(K)));

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, ws)));

            std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
            std::vector<const uint8_t*> sptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(src[i].data(), S, i, 0x3333u + K);
                sptrs[i] = src[i].data();
            }
            CHECK(is_ok(enc.encode_block(sptrs.data())));

            const size_t scr_need =
                std::max(FountainEncoder::required_emit_scratch_bytes(K, S, 1u),
                         FountainEncoder::required_emit_set_scratch_bytes(K, S, 8u, 1u));
            Workspace scr(scr_need);
            if (K == 1u) {
                // Valid K == 1 returns unambiguous non-zero sentinel (kWorkspaceAlignment)
                // while count == 0 returns 0, and emit still succeeds even with Workspace(0)!
                CHECK(FountainEncoder::required_emit_scratch_bytes(1u, S, 1u) == kWorkspaceAlignment);
                CHECK(FountainEncoder::required_emit_set_scratch_bytes(1u, S, 8u, 1u) ==
                      kWorkspaceAlignment);
                CHECK(FountainEncoder::required_emit_set_scratch_bytes(1u, S, 0u, 1u) == 0u);
                Workspace zero_k1_scr(0u);
                CanaryBuf k1_out(wmax, 0xCCu);
                CHECK(is_ok(enc.emit_repair(0u, k1_out.data(), zero_k1_scr)));
                CHECK(k1_out.canaries_intact());
            }

            // Exact max_r - 1 MUST succeed (coord == 0xFFFFFFFF)!
            CanaryBuf last_out(wmax, 0xCCu);
            size_t written = 0u;
            CHECK(is_ok(enc.emit_repair(max_r - 1u, last_out.data(), scr, &written)));
            CHECK(written == FountainEncoder::repair_wire_bytes_for_index(S, K, max_r - 1u));
            CHECK(last_out.canaries_intact());

            // Exact max_r and UINT32_MAX MUST fail with CapacityExceeded & leave canaries untouched!
            CanaryBuf bad_out(wmax, 0xCCu);
            const uint64_t emitted_before = enc.emitted_repairs();
            CHECK(enc.emit_repair(max_r, bad_out.data(), scr) == Status::CapacityExceeded);
            CHECK(enc.emit_repair(std::numeric_limits<uint32_t>::max(), bad_out.data(), scr) ==
                  Status::CapacityExceeded);
            CHECK(bad_out.canaries_intact() && bad_out.payload_all_eq(0xCCu));
            CHECK(enc.emitted_repairs() == emitted_before);

            // Wraparound batch: start = UINT32_MAX - 5, count = 10 -> CapacityExceeded!
            std::vector<CanaryBuf> cbufs;
            cbufs.reserve(10u);
            std::vector<uint8_t*> cptrs(10u);
            for (size_t i = 0u; i < 10u; ++i) {
                cbufs.emplace_back(wmax, 0xDDu);
                cptrs[i] = cbufs.back().data();
            }
            CHECK(enc.emit_repair_batch(std::numeric_limits<uint32_t>::max() - 5u, 10u,
                                        cptrs.data(), scr) == Status::CapacityExceeded);
            CHECK(enc.emit_repair_batch(max_r - 1u, 2u, cptrs.data(), scr) ==
                  Status::CapacityExceeded);
            for (const auto& cb : cbufs) {
                CHECK(cb.canaries_intact() && cb.payload_all_eq(0xDDu));
            }
            CHECK(enc.emitted_repairs() == emitted_before);

            // emit_repair_set with unsorted + duplicate + out-of-range at end -> atomic failure!
            const uint32_t bad_set[4] = {2u, 0u, 2u, max_r};
            CHECK(enc.emit_repair_set(bad_set, 4u, cptrs.data(), scr) == Status::CapacityExceeded);
            for (size_t i = 0u; i < 4u; ++i) {
                CHECK(cbufs[i].canaries_intact() && cbufs[i].payload_all_eq(0xDDu));
            }
            CHECK(enc.emitted_repairs() == emitted_before);

            // Undersized scratch -> WorkspaceTooSmall + atomic failure (for K > 1)
            if (K > 1u) {
                Workspace zero_scr(0u);
                Workspace tiny_scr(63u);
                const uint32_t good_set[4] = {max_r - 1u, 0u, 300u, 0u};
                CHECK(enc.emit_repair(0u, cbufs[0].data(), zero_scr) == Status::WorkspaceTooSmall);
                CHECK(enc.emit_repair_batch(0u, 4u, cptrs.data(), zero_scr) ==
                      Status::WorkspaceTooSmall);
                CHECK(enc.emit_repair_set(good_set, 4u, cptrs.data(), zero_scr) ==
                      Status::WorkspaceTooSmall);
                CHECK(enc.emit_repair_set(good_set, 4u, cptrs.data(), tiny_scr) ==
                      Status::WorkspaceTooSmall);
                for (size_t i = 0u; i < 4u; ++i) {
                    CHECK(cbufs[i].canaries_intact() && cbufs[i].payload_all_eq(0xDDu));
                }
                CHECK(enc.emitted_repairs() == emitted_before);
            }

            // Valid unsorted + duplicate + cross-tier emit_repair_set matches single emit_repair!
            const uint32_t cross_set[6] = {max_r - 1u, 3u, 300u, 3u, 0u, max_r - 1u};
            CHECK(is_ok(enc.emit_repair_set(cross_set, 6u, cptrs.data(), scr)));
            for (size_t i = 0u; i < 6u; ++i) {
                CHECK(cbufs[i].canaries_intact());
                std::vector<uint8_t> ref_buf(wmax, 0u);
                size_t ref_len = 0u;
                CHECK(is_ok(enc.emit_repair(cross_set[i], ref_buf.data(), scr, &ref_len)));
                CHECK(std::memcmp(cbufs[i].data(), ref_buf.data(), ref_len) == 0);
            }
        }
    }

    // 2f. Move construction, move assignment, self-move of FountainEncoder
    {
        const uint32_t K = 4u;
        const size_t S = 32u;
        Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace scr(FountainEncoder::required_emit_scratch_bytes(K, S));
        FountainEncoder e1;
        CHECK(is_ok(e1.reset(K, S, ws)));
        uint8_t p[4][32]{};
        const uint8_t* sp[4] = {p[0], p[1], p[2], p[3]};
        for (uint32_t i = 0u; i < 4u; ++i) fill_deterministic(p[i], S, i, 0x4444u);
        CHECK(is_ok(e1.encode_block(sp)));

        FountainEncoder e2(std::move(e1));
        CHECK(!e1.initialized());
        CHECK(e2.initialized() && e2.finalized());
        self_move_assign(e2);
        CHECK(e2.initialized() && e2.finalized());

        uint8_t out[32]{};
        CHECK(is_ok(e2.emit_repair(0u, out, scr)));
        FountainEncoder e3;
        e3 = std::move(e2);
        CHECK(!e2.initialized());
        CHECK(e3.initialized() && e3.finalized());
    }

    ++g_sections_passed;
    std::printf("  -> PASS\n");
}

// ============================================================================
// Section 3: Mode 1 OS mmap + mprotect(PROT_NONE) Guard-Page Tests (All Host ISAs)
// ============================================================================

void test_fountain_guard_pages_all_isas() {
    std::printf("[3/11] Mode 1 OS mprotect(PROT_NONE) Guard-Page Sweep (All Host ISAs x 17 Odd S)...\n");

    const std::vector<IsaLevel> isas = host_supported_isas();
    CHECK(!isas.empty());

    static constexpr size_t kOddSizes[] = {
        1u, 2u, 3u, 5u, 7u, 15u, 16u, 17u,
        31u, 32u, 33u, 63u, 64u, 65u, 1407u, 1408u, 1409u
    };

    // Part A: K = 5 (non-pow2, T = 8) across ALL 17 sizes x ALL host ISAs x BOTH guard sides,
    // exercising Tier 1 (S bytes), Tier 2 (align_up(S, 4)), and Tier 3 (align_up(S, 4))!
    for (IsaLevel isa : isas) {
        ScopedIsaOverride guard_isa(isa);
        CHECK(guard_isa.applied());

        for (size_t S : kOddSizes) {
            for (GuardSide side : {GuardSide::Tail, GuardSide::Head}) {
                const uint32_t K = 5u;
                std::vector<GuardedBuf> src_g;
                src_g.reserve(K);
                std::vector<const uint8_t*> src_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    src_g.emplace_back(S, side);
                    fill_deterministic(src_g.back().data(), S, i,
                                       0x5000ull + S * 31u + static_cast<uint64_t>(isa));
                    src_ptrs[i] = src_g.back().data();
                }

                // Test both encode_block and streaming add_source_packet + finalize_source
                Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
                Workspace enc_scr(
                    std::max(FountainEncoder::required_emit_scratch_bytes(K, S, 1u),
                             FountainEncoder::required_emit_set_scratch_bytes(K, S, 6u, 1u)));
                FountainEncoder enc;
                CHECK(is_ok(enc.reset(K, S, enc_ws)));
                if (side == GuardSide::Tail) {
                    CHECK(is_ok(enc.encode_block(src_ptrs.data())));
                } else {
                    for (uint32_t i = 0u; i < K; ++i) {
                        CHECK(is_ok(enc.add_source_packet(i, src_ptrs[i])));
                    }
                    CHECK(is_ok(enc.finalize_source()));
                }

                // Guarded repairs across Tier 1 (idx 0, 1), Tier 2 (idx 256, 257), Tier 3 (idx 65536, 65537)
                static constexpr uint32_t kRepIdxs[6] = {0u, 1u, 256u, 257u, 65536u, 65537u};
                std::vector<GuardedBuf> rep_g;
                rep_g.reserve(6u);
                uint8_t* rep_ptrs[6]{};
                size_t rep_lens[6]{};
                for (size_t r = 0u; r < 6u; ++r) {
                    rep_lens[r] = FountainEncoder::repair_wire_bytes_for_index(S, K, kRepIdxs[r]);
                    rep_g.emplace_back(rep_lens[r], side);
                    rep_ptrs[r] = rep_g.back().data();
                }

                // Single emit (Tier 1 + Tier 2), batch emit (Tier 1), set emit (mixed Tiers 1/2/3)!
                size_t out_n = 0u;
                CHECK(is_ok(enc.emit_repair(kRepIdxs[0], rep_ptrs[0], enc_scr, &out_n)));
                CHECK(out_n == rep_lens[0]);
                CHECK(is_ok(enc.emit_repair_batch(kRepIdxs[0], 2u, rep_ptrs, enc_scr)));
                CHECK(is_ok(enc.emit_repair_set(kRepIdxs, 6u, rep_ptrs, enc_scr)));

                // Decode via BOTH decode_block() AND add_packet()+decode() using guarded inputs & outputs!
                // Mix: keep src[1], src[4] + drop src[0, 2, 3], supply 1 Tier1 + 1 Tier2 + 1 Tier3 repair!
                const uint32_t pids[5] = {1u, 4u, K + kRepIdxs[0], K + kRepIdxs[2], K + kRepIdxs[4]};
                const uint8_t* pptrs[5] = {
                    src_ptrs[1], src_ptrs[4], rep_ptrs[0], rep_ptrs[2], rep_ptrs[4]
                };
                const size_t plens[5] = {S, S, rep_lens[0], rep_lens[2], rep_lens[4]};

                std::vector<GuardedBuf> out_g;
                out_g.reserve(K);
                uint8_t* out_ptrs[5]{};
                for (uint32_t i = 0u; i < K; ++i) {
                    out_g.emplace_back(S, side);
                    std::memset(out_g.back().data(), 0xEE, S);
                    out_ptrs[i] = out_g.back().data();
                }

                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
                FountainDecoder dec;
                CHECK(is_ok(dec.decode_block(K, S, pids, pptrs, plens, 5u, out_ptrs, dec_ws)));
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
                }

                // Also test add_packet() + decode()
                dec_ws.reset();
                for (uint32_t i = 0u; i < K; ++i) {
                    std::memset(out_ptrs[i], 0xDD, S);
                }
                CHECK(is_ok(dec.reset(K, S, dec_ws)));
                for (uint32_t i = 0u; i < 5u; ++i) {
                    CHECK(is_ok(dec.add_packet(pids[i], pptrs[i], plens[i])));
                }
                CHECK(is_ok(dec.decode(out_ptrs)));
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
                }
            }
        }
    }

    // Part B: Tier 2 base (K = 257, T = 512, exercises PhiLCH16, RegimeA_Direct,
    // RegimeA_Residual, RegimeB_Dense, RegimeC_Sparse & direct-wire emit_repair_set!)
    // across ALL host ISAs on key odd sizes!
    static constexpr size_t kLargeKOddSizes[] = {1u, 3u, 15u, 17u, 31u, 33u, 63u, 65u, 1407u, 1409u};
    for (IsaLevel isa : isas) {
        ScopedIsaOverride guard_isa(isa);
        CHECK(guard_isa.applied());

        for (size_t S : kLargeKOddSizes) {
            const uint32_t K = 257u;
            const size_t wlen = align_up(S, 4u);
            const GuardSide side = ((S & 2u) != 0u) ? GuardSide::Head : GuardSide::Tail;

            // Use guarded buffers for boundary sources/repairs/outputs (edges + every 8th)
            std::vector<GuardedBuf> src_g;
            src_g.reserve(K);
            std::vector<const uint8_t*> src_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                src_g.emplace_back(S, side);
                fill_deterministic(src_g.back().data(), S, i, 0x6000ull + S);
                src_ptrs[i] = src_g.back().data();
            }

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            const uint32_t e0 = 130u;  // ~50% loss -> triggers RegimeB_Dense!
            Workspace enc_scr(
                std::max(FountainEncoder::required_emit_scratch_bytes(K, S, 1u),
                         FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, 1u)));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, enc_ws)));
            CHECK(is_ok(enc.encode_block(src_ptrs.data())));

            std::vector<uint32_t> r_idxs(e0);
            std::vector<GuardedBuf> rep_g;
            rep_g.reserve(e0);
            std::vector<uint8_t*> rep_ptrs(e0);
            for (uint32_t r = 0u; r < e0; ++r) {
                r_idxs[r] = r * 2u;  // sparse-even targets inside Block 1
                rep_g.emplace_back(wlen, side);
                rep_ptrs[r] = rep_g.back().data();
            }
            CHECK(is_ok(enc.emit_repair_set(r_idxs.data(), e0, rep_ptrs.data(), enc_scr)));

            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            std::vector<size_t> plens;
            pids.reserve(K);
            pptrs.reserve(K);
            plens.reserve(K);
            for (uint32_t i = e0; i < K; ++i) {
                pids.push_back(i);
                pptrs.push_back(src_ptrs[i]);
                plens.push_back(S);
            }
            for (uint32_t r = 0u; r < e0; ++r) {
                pids.push_back(K + r_idxs[r]);
                pptrs.push_back(rep_ptrs[r]);
                plens.push_back(wlen);
            }

            std::vector<GuardedBuf> out_g;
            out_g.reserve(K);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_g.emplace_back(S, side);
                out_ptrs[i] = out_g.back().data();
            }

            Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
            FountainDecoder dec;
            CHECK(is_ok(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(),
                                         K, out_ptrs.data(), dec_ws)));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
            }
        }
    }

    // Part C: Guard-page sweep across ALL Mode 1 decode regimes (ZeroLoss, Direct, Residual,
    // Dense, Sparse, Hybrid) + emit_repair_set single-target / duplicate / low-scratch fallback
    // on odd S = 17 and S = 1409!
    {
        for (size_t S : {size_t{17u}, size_t{1409u}}) {
            const uint32_t K = 65u;
            const size_t wlen = align_up(S, 4u);
            std::vector<GuardedBuf> src_g;
            src_g.reserve(K);
            std::vector<const uint8_t*> src_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                src_g.emplace_back(S, GuardSide::Tail);
                fill_deterministic(src_g.back().data(), S, i, 0x6700ull + S);
                src_ptrs[i] = src_g.back().data();
            }

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace enc_scr(
                std::max(FountainEncoder::required_emit_scratch_bytes(K, S, 1u),
                         FountainEncoder::required_emit_set_scratch_bytes(K, S, 40u, 1u)));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, enc_ws)));
            CHECK(is_ok(enc.encode_block(src_ptrs.data())));

            // Single-target & duplicate emit_repair_set into Tail-guarded exact wire buffers
            {
                const uint32_t single_idx[2] = {0u, 0u};
                GuardedBuf g0(S, GuardSide::Tail), g1(S, GuardSide::Tail);  // Tier 1 exact S!
                uint8_t* gp[2] = {g0.data(), g1.data()};
                CHECK(is_ok(enc.emit_repair_set(single_idx, 2u, gp, enc_scr)));
                CHECK(std::memcmp(g0.data(), g1.data(), S) == 0);
            }

            // Test every regime: 0 (ZeroLoss), 2 (Direct), 10 (Residual), 32 (Dense),
            // 16 across 16 distinct blocks (Sparse), 20 (16 in blk1 + 4 in 4 sparse blks -> Hybrid)
            struct RegimeCase {
                uint32_t e0;
                uint32_t mode;  // 0=blk1 contiguous, 1=sparse 1/blk, 2=hybrid
            };
            static constexpr RegimeCase kCases[] = {
                {0u, 0u}, {2u, 0u}, {10u, 0u}, {32u, 0u}, {16u, 1u}, {20u, 2u}
            };

            Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
            FountainDecoder dec;
            for (const RegimeCase& rc : kCases) {
                std::vector<uint32_t> r_idxs;
                for (uint32_t r = 0u; r < rc.e0; ++r) {
                    if (rc.mode == 0u) {
                        r_idxs.push_back(r);
                    } else if (rc.mode == 1u) {
                        r_idxs.push_back(128u * (r + 1u) + (r * 3u));  // 1 repair per distinct block
                    } else {
                        if (r < 16u) {
                            r_idxs.push_back(r);
                        } else {
                            r_idxs.push_back(128u * (r - 14u) + 5u);  // sparse blocks
                        }
                    }
                }
                std::vector<GuardedBuf> rep_g;
                rep_g.reserve(rc.e0);
                std::vector<uint8_t*> rep_ptrs(rc.e0);
                std::vector<size_t> rep_lens(rc.e0);
                for (uint32_t r = 0u; r < rc.e0; ++r) {
                    rep_lens[r] = FountainEncoder::repair_wire_bytes_for_index(S, K, r_idxs[r]);
                    rep_g.emplace_back(rep_lens[r], GuardSide::Tail);
                    rep_ptrs[r] = rep_g.back().data();
                }
                if (rc.e0 > 0u) {
                    CHECK(is_ok(enc.emit_repair_set(r_idxs.data(), rc.e0, rep_ptrs.data(), enc_scr)));
                }

                std::vector<uint32_t> pids;
                std::vector<const uint8_t*> pptrs;
                std::vector<size_t> plens;
                for (uint32_t i = rc.e0; i < K; ++i) {
                    pids.push_back(i);
                    pptrs.push_back(src_ptrs[i]);
                    plens.push_back(S);
                }
                for (uint32_t r = 0u; r < rc.e0; ++r) {
                    pids.push_back(K + r_idxs[r]);
                    pptrs.push_back(rep_ptrs[r]);
                    plens.push_back(rep_lens[r]);
                }

                std::vector<GuardedBuf> out_g;
                out_g.reserve(K);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_g.emplace_back(S, GuardSide::Tail);
                    out_ptrs[i] = out_g.back().data();
                }

                FountainConfig dcfg{};
                if (rc.e0 == 10u) {
                    dcfg.direct_cauchy_max_erasures = 2u;
                    dcfg.residual_fastpath_max_erasures = 16u;
                } else if (rc.e0 >= 16u) {
                    dcfg.direct_cauchy_max_erasures = 0u;
                    dcfg.residual_fastpath_max_erasures = 0u;
                    if (rc.mode == 1u) {
                        dcfg.sparse_direct_max_count = 4u;  // force RegimeC2 subproduct tree!
                    }
                }
                dec_ws.reset();
                CHECK(is_ok(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(),
                                             K, out_ptrs.data(), dec_ws, {}, dcfg)));
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
                }
                (void)wlen;
            }
        }

        // Complete-block fastpath (e0 == K == T, 1 block) on Tier 1 (K=16) & Tier 2 (K=512)
        // with Tail-guarded exact odd-S wire buffers!
        for (uint32_t K : {16u, 512u}) {
            for (size_t S : {size_t{1u}, size_t{3u}, size_t{17u}, size_t{1409u}}) {
                const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, 0u);
                std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
                std::vector<const uint8_t*> sptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_deterministic(src[i].data(), S, i, 0x6900ull + K + S);
                    sptrs[i] = src[i].data();
                }
                Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
                Workspace enc_scr(FountainEncoder::required_emit_scratch_bytes(K, S));
                FountainEncoder enc;
                CHECK(is_ok(enc.reset(K, S, enc_ws)));
                CHECK(is_ok(enc.encode_block(sptrs.data())));

                std::vector<GuardedBuf> rep_g;
                rep_g.reserve(K);
                std::vector<uint8_t*> rep_ptrs(K);
                std::vector<const uint8_t*> rep_cptrs(K);
                std::vector<uint32_t> pids(K);
                std::vector<size_t> plens(K, wlen);
                for (uint32_t r = 0u; r < K; ++r) {
                    rep_g.emplace_back(wlen, GuardSide::Tail);
                    rep_ptrs[r] = rep_g.back().data();
                    rep_cptrs[r] = rep_ptrs[r];
                    pids[r] = K + r;
                }
                CHECK(is_ok(enc.emit_repair_batch(0u, K, rep_ptrs.data(), enc_scr)));

                std::vector<GuardedBuf> out_g;
                out_g.reserve(K);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_g.emplace_back(S, GuardSide::Tail);
                    out_ptrs[i] = out_g.back().data();
                }
                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
                FountainDecoder dec;
                CHECK(is_ok(dec.decode_block(K, S, pids.data(), rep_cptrs.data(), plens.data(),
                                             K, out_ptrs.data(), dec_ws)));
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(out_ptrs[i], src[i].data(), S) == 0);
                }
            }
        }
    }

    ++g_sections_passed;
    std::printf("  -> PASS (%zu host ISAs x 17 odd S + Tier-2 K=257 guard pages, 0 OOB)\n",
                isas.size());
}

// ============================================================================
// Section 4: FountainDecoder Adversarial Inputs
// ============================================================================

void test_fountain_decoder_adversarial() {
    std::printf("[4/11] FountainDecoder Adversarial Inputs (IDs, Eviction, Odd-S, Aliasing)...\n");

    // 4a. Calls before reset(), invalid K/S/FountainConfig, undersized workspace
    {
        FountainDecoder dec;
        uint8_t buf[64]{};
        uint8_t* optrs[1] = {buf};
        CHECK(!dec.initialized());
        CHECK(!dec.can_decode());
        CHECK(dec.add_packet(0u, buf, 64u) == Status::InvalidArgument);
        CHECK(dec.decode(optrs) == Status::InvalidArgument);

        Workspace ws(4096u);
        for (uint32_t bad_k : {0u, FountainDecoder::kMaxK + 1u, std::numeric_limits<uint32_t>::max()}) {
            CHECK(FountainDecoder::required_workspace_bytes(bad_k, 64u) == 0u);
            CHECK(dec.reset(bad_k, 64u, ws) == Status::InvalidArgument);
        }
        for (size_t bad_s : {size_t{0u}, std::numeric_limits<size_t>::max(),
                             std::numeric_limits<size_t>::max() - 2u}) {
            CHECK(FountainDecoder::required_workspace_bytes(4u, bad_s) == 0u);
            const Status st = dec.reset(4u, bad_s, ws);
            CHECK(st == Status::InvalidArgument || st == Status::InvalidSize);
        }
        FountainConfig bad_cfg{};
        bad_cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max();
        CHECK(FountainDecoder::required_workspace_bytes(8u, 64u, bad_cfg) == 0u);
        CHECK(dec.reset(8u, 64u, ws, bad_cfg) == Status::InvalidArgument);

        // Undersized workspace: 0, 1, 63, and exact - 1 byte (transactional!)
        const uint32_t K = 9u;
        const size_t S = 45u;
        const size_t req = FountainDecoder::required_workspace_bytes(K, S);
        Workspace live_ws(req);
        CHECK(is_ok(dec.reset(K, S, live_ws)));
        CHECK(dec.initialized());

        for (size_t bad_cap : {size_t{0u}, size_t{1u}, size_t{63u}}) {
            Workspace tiny(bad_cap);
            CHECK(dec.reset(K, S, tiny) == Status::WorkspaceTooSmall);
            CHECK(dec.initialized() && dec.source_count() == K);
        }

        // Test exact_used - 1 byte fails cleanly and rewinds ws
        Workspace probe_ws(req);
        FountainDecoder probe_dec;
        CHECK(is_ok(probe_dec.reset(K, S, probe_ws)));
        const size_t exact_min = probe_ws.used();
        CHECK(exact_min > 1u);
        std::vector<uint8_t> raw_short(exact_min + 64u);
        Workspace ext_base = Workspace::from_external(raw_short.data(), raw_short.size());
        Workspace short_ws = Workspace::from_external(ext_base.data(), exact_min - 1u);
        CHECK(dec.reset(K, S, short_ws) == Status::WorkspaceTooSmall);
        CHECK(short_ws.used() == 0u);
        CHECK(dec.initialized() && dec.source_count() == K);
    }

    // 4b. Shortened-gap & out-of-domain IDs for non-pow2 K in {3, 5, 65, 255, 257, 1000, 50000}
    //     + pow2 K = 4 with UINT32_MAX valid repair ID in hash table!
    {
        static constexpr uint32_t kNonPow2[] = {3u, 5u, 65u, 255u, 257u, 1000u, 50000u};
        for (uint32_t K : kNonPow2) {
            const uint32_t T = next_pow2(K);
            const uint32_t max_r = FountainEncoder::max_repair_count(K);
            CHECK(T > K);
            CHECK(max_r == static_cast<uint32_t>(FountainEncoder::kMaxCoordCount - T));

            // Every wire ID in [K, T) maps to coord >= T (NEVER into shortened gap [K, T)!)
            for (uint32_t pid : {K, K + 1u, T - 1u}) {
                CHECK(FountainEncoder::is_valid_packet_id(K, pid));
                const uint64_t c = FountainEncoder::packet_id_to_coord64(K, pid);
                CHECK(c >= static_cast<uint64_t>(T) && c < FountainEncoder::kMaxCoordCount);
            }

            // Highest valid repair ID maps to exact 0xFFFFFFFF
            const uint32_t max_valid_pid = K + max_r - 1u;
            CHECK(FountainEncoder::is_valid_packet_id(K, max_valid_pid));
            CHECK(FountainEncoder::packet_id_to_coord64(K, max_valid_pid) == 0xFFFFFFFFull);

            // Top (T - K) IDs [K + max_r, UINT32_MAX] MUST be rejected!
            const uint32_t first_invalid_pid = K + max_r;
            CHECK(!FountainEncoder::is_valid_packet_id(K, first_invalid_pid));
            CHECK(!FountainEncoder::is_valid_packet_id(K, std::numeric_limits<uint32_t>::max()));
            CHECK(FountainEncoder::packet_id_to_coord64(K, first_invalid_pid) ==
                  FountainEncoder::kInvalidCoord);

            const size_t S = (K == 50000u) ? size_t{16u} : size_t{29u};
            const size_t wlen = align_up(S, 4u);
            Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
            FountainDecoder dec;
            CHECK(is_ok(dec.reset(K, S, dec_ws)));

            std::vector<uint8_t> dummy(wlen, 0x33u);
            CHECK(dec.add_packet(first_invalid_pid, dummy.data(), wlen) ==
                  Status::CapacityExceeded);
            CHECK(dec.add_packet(std::numeric_limits<uint32_t>::max(), dummy.data(), wlen) ==
                  Status::CapacityExceeded);
            CHECK(dec.received_count() == 0u);

            // Full round-trip decode using both [K, T) IDs and max_valid_pid (coord 0xFFFFFFFF)!
            if (K <= 257u) {
                std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
                std::vector<const uint8_t*> sptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_deterministic(src[i].data(), S, i, 0x7000ull + K);
                    sptrs[i] = src[i].data();
                }
                Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
                Workspace enc_scr(FountainEncoder::required_emit_scratch_bytes(K, S));
                FountainEncoder enc;
                CHECK(is_ok(enc.reset(K, S, enc_ws)));
                CHECK(is_ok(enc.encode_block(sptrs.data())));

                std::vector<uint8_t> r0(wlen), r_max(wlen);
                size_t l0 = 0u, lmax = 0u;
                CHECK(is_ok(enc.emit_repair(0u, r0.data(), enc_scr, &l0)));
                CHECK(is_ok(enc.emit_repair(max_r - 1u, r_max.data(), enc_scr, &lmax)));

                for (uint32_t i = 2u; i < K; ++i) {
                    CHECK(is_ok(dec.add_packet(i, src[i].data(), S)));
                }
                CHECK(is_ok(dec.add_packet(K, r0.data(), l0)));
                CHECK(is_ok(dec.add_packet(max_valid_pid, r_max.data(), lmax)));

                std::vector<std::vector<uint8_t>> out(K, std::vector<uint8_t>(S, 0u));
                std::vector<uint8_t*> optrs(K);
                for (uint32_t i = 0u; i < K; ++i) optrs[i] = out[i].data();
                CHECK(is_ok(dec.decode(optrs.data())));
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(out[i].data(), src[i].data(), S) == 0);
                }
            }
        }
    }

    // 4c. Duplicate IDs, surplus repair flood (3*K), Knuth Alg R eviction + replay of evicted IDs
    //     (including pow2 K = 4 with UINT32_MAX repair ID in hash table!)
    {
        for (uint32_t K : {4u, 13u}) {
            const size_t S = 35u;
            const size_t wlen = align_up(S, 4u);
            const uint32_t max_r = FountainEncoder::max_repair_count(K);

            std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
            std::vector<const uint8_t*> sptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(src[i].data(), S, i, 0x8000ull + K);
                sptrs[i] = src[i].data();
            }

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace enc_scr(FountainEncoder::required_emit_scratch_bytes(K, S));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, enc_ws)));
            CHECK(is_ok(enc.encode_block(sptrs.data())));

            // Emit 3*K repairs across Tier 3 (including exact max_r-1!), Tier 2, and Tier 1
            std::vector<uint32_t> flood_ridx;
            for (uint32_t i = 0u; i < K; ++i) flood_ridx.push_back(max_r - 1u - i);  // Tier 3 (highest)
            for (uint32_t i = 0u; i < K; ++i) flood_ridx.push_back(1000u + K - 1u - i);  // Tier 2
            for (uint32_t i = 0u; i < K; ++i) flood_ridx.push_back(K - 1u - i);  // Tier 1 (lowest)

            std::vector<std::vector<uint8_t>> flood_data(3u * K, std::vector<uint8_t>(wlen));
            std::vector<size_t> flood_lens(3u * K);
            for (size_t i = 0u; i < flood_ridx.size(); ++i) {
                CHECK(is_ok(enc.emit_repair(flood_ridx[i], flood_data[i].data(),
                                            enc_scr, &flood_lens[i])));
            }

            Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
            FountainDecoder dec;
            CHECK(is_ok(dec.reset(K, S, dec_ws)));

            // Feed Tier 3 repairs (fills all K repair slots)
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(is_ok(dec.add_packet(K + flood_ridx[i], flood_data[i].data(), flood_lens[i])));
            }
            CHECK(dec.can_decode());
            CHECK(dec.active_tier() == Tier::Tier32);
            // Duplicate of retained UINT32_MAX / max_r-1 ID MUST return DuplicatePacket
            CHECK(dec.add_packet(K + flood_ridx[0], flood_data[0].data(), flood_lens[0]) ==
                  Status::DuplicatePacket);

            // Feed Tier 2 repairs -> Knuth Alg R evicts all Tier 3 repairs!
            for (uint32_t i = K; i < 2u * K; ++i) {
                CHECK(is_ok(dec.add_packet(K + flood_ridx[i], flood_data[i].data(), flood_lens[i])));
            }
            CHECK(dec.active_tier() == Tier::Tier16);

            // Feed Tier 1 repairs -> Knuth Alg R evicts all Tier 2 repairs!
            for (uint32_t i = 2u * K; i < 3u * K; ++i) {
                CHECK(is_ok(dec.add_packet(K + flood_ridx[i], flood_data[i].data(), flood_lens[i])));
            }
            CHECK(dec.active_tier() == Tier::Tier8);

            // Replay ALL evicted Tier 3 & Tier 2 IDs -> cleanly ignored as Status::Ok (not crash/hang)
            for (uint32_t i = 0u; i < 2u * K; ++i) {
                CHECK(is_ok(dec.add_packet(K + flood_ridx[i], flood_data[i].data(), flood_lens[i])));
            }
            // Replay retained Tier 1 IDs -> MUST return DuplicatePacket!
            for (uint32_t i = 2u * K; i < 3u * K; ++i) {
                CHECK(dec.add_packet(K + flood_ridx[i], flood_data[i].data(), flood_lens[i]) ==
                      Status::DuplicatePacket);
            }

            // Also add 1 source packet + duplicate of that source packet
            CHECK(is_ok(dec.add_packet(0u, src[0].data(), S)));
            CHECK(dec.add_packet(0u, src[0].data(), S) == Status::DuplicatePacket);

            // Decode MUST reconstruct all K packets bit-exact using Tier 1!
            std::vector<std::vector<uint8_t>> out(K, std::vector<uint8_t>(S, 0u));
            std::vector<uint8_t*> optrs(K);
            for (uint32_t i = 0u; i < K; ++i) optrs[i] = out[i].data();
            CHECK(is_ok(dec.decode(optrs.data())));
            CHECK(dec.active_tier() == Tier::Tier8);
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(out[i].data(), src[i].data(), S) == 0);
            }
        }
    }

    // 4d. Malformed packet_len & corrupted odd-S padding bytes (S in {1, 3, 17, 1409})
    {
        for (size_t S : {size_t{1u}, size_t{3u}, size_t{17u}, size_t{1409u}}) {
            const uint32_t K = 6u;
            const size_t wlen = align_up(S, 4u);
            CHECK(wlen > S);

            std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
            std::vector<const uint8_t*> sptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(src[i].data(), S, i, 0x9000ull + S);
                sptrs[i] = src[i].data();
            }

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace enc_scr(FountainEncoder::required_emit_scratch_bytes(K, S));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, enc_ws)));
            CHECK(is_ok(enc.encode_block(sptrs.data())));

            std::vector<uint8_t> r_t1(wlen, 0xAAu);  // Tier 1 repair with 0xAA slack bytes in [S, wlen)
            std::vector<uint8_t> r_t2(wlen, 0x00u);  // Tier 2 repair (full wlen active)
            size_t l1 = 0u, l2 = 0u;
            CHECK(is_ok(enc.emit_repair(0u, r_t1.data(), enc_scr, &l1)));
            CHECK(l1 == S);
            CHECK(is_ok(enc.emit_repair(300u, r_t2.data(), enc_scr, &l2)));
            CHECK(l2 == wlen);

            Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
            FountainDecoder dec;
            CHECK(is_ok(dec.reset(K, S, dec_ws)));

            // Bad lengths & null data
            CHECK(dec.add_packet(0u, nullptr, S) == Status::InvalidArgument);
            CHECK(dec.add_packet(0u, src[0].data(), 0u) == Status::InvalidSize);
            CHECK(dec.add_packet(0u, src[0].data(), S - 1u) == Status::InvalidSize);
            if (S + 1u != wlen) {
                CHECK(dec.add_packet(0u, src[0].data(), S + 1u) == Status::InvalidSize);
            }
            CHECK(dec.add_packet(0u, src[0].data(), wlen + 1u) == Status::InvalidSize);
            CHECK(dec.add_packet(0u, src[0].data(), std::numeric_limits<size_t>::max()) ==
                  Status::InvalidSize);

            // Tier 2 repair MUST reject len == S, len == wlen - 1, len == wlen + 1, len == 0, SIZE_MAX
            CHECK(dec.add_packet(K + 300u, r_t2.data(), 0u) == Status::InvalidSize);
            CHECK(dec.add_packet(K + 300u, r_t2.data(), S) == Status::InvalidSize);
            CHECK(dec.add_packet(K + 300u, r_t2.data(), wlen - 1u) == Status::InvalidSize);
            CHECK(dec.add_packet(K + 300u, r_t2.data(), wlen + 1u) == Status::InvalidSize);
            CHECK(dec.add_packet(K + 300u, r_t2.data(), std::numeric_limits<size_t>::max()) ==
                  Status::InvalidSize);

            // Source & Tier-1 repairs passed with len == wlen AND corrupted garbage in [S, wlen):
            // decoder MUST ignore trailing slack bytes so Tier-1 -> Tier-2 escalation is bit-exact
            // in BOTH add_packet()+decode() AND borrowed-input decode_block()!
            std::vector<std::vector<uint8_t>> padded_srcs;
            std::vector<uint32_t> slack_pids;
            std::vector<const uint8_t*> slack_ptrs;
            std::vector<size_t> slack_lens;
            for (uint32_t i = 2u; i < K; ++i) {
                padded_srcs.emplace_back(wlen, 0xFFu);
                std::memcpy(padded_srcs.back().data(), src[i].data(), S);
                CHECK(is_ok(dec.add_packet(i, padded_srcs.back().data(), wlen)));
                slack_pids.push_back(i);
                slack_ptrs.push_back(padded_srcs.back().data());
                slack_lens.push_back(wlen);
            }
            CHECK(is_ok(dec.add_packet(K + 0u, r_t1.data(), wlen)));  // 0xAA in [S, wlen)!
            CHECK(is_ok(dec.add_packet(K + 300u, r_t2.data(), wlen)));
            slack_pids.push_back(K + 0u);
            slack_ptrs.push_back(r_t1.data());
            slack_lens.push_back(wlen);
            slack_pids.push_back(K + 300u);
            slack_ptrs.push_back(r_t2.data());
            slack_lens.push_back(wlen);

            std::vector<CanaryBuf> out_c;
            out_c.reserve(K);
            std::vector<uint8_t*> optrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_c.emplace_back(S, 0xEEu);
                optrs[i] = out_c.back().data();
            }
            CHECK(is_ok(dec.decode(optrs.data())));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(out_c[i].canaries_intact());
                CHECK(std::memcmp(out_c[i].data(), src[i].data(), S) == 0);
            }

            // Same 0xFF/0xAA slack-poisoned inputs through borrowed-input decode_block()!
            dec_ws.reset();
            for (uint32_t i = 0u; i < K; ++i) {
                std::memset(out_c[i].data(), 0xCC, S);
            }
            CHECK(is_ok(dec.decode_block(K, S, slack_pids.data(), slack_ptrs.data(),
                                         slack_lens.data(), K, optrs.data(), dec_ws)));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(out_c[i].canaries_intact());
                CHECK(std::memcmp(out_c[i].data(), src[i].data(), S) == 0);
            }

            // Corrupted bytes inside [S, wlen) of a Tier-2 repair: must not crash/UB or breach canaries!
            dec_ws.reset();
            CHECK(is_ok(dec.reset(K, S, dec_ws)));
            for (uint32_t i = 2u; i < K; ++i) {
                CHECK(is_ok(dec.add_packet(i, src[i].data(), S)));
            }
            std::vector<uint8_t> bad_t2 = r_t2;
            bad_t2[wlen - 1u] ^= 0xFFu;
            CHECK(is_ok(dec.add_packet(K + 0u, r_t1.data(), S)));
            CHECK(is_ok(dec.add_packet(K + 300u, bad_t2.data(), wlen)));
            CHECK(is_ok(dec.decode(optrs.data())));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(out_c[i].canaries_intact());
            }
        }
    }

    // 4e. Partial out_src_ptrs, in-place aliasing, < K decode, decode_block error recovery
    {
        const uint32_t K = 16u;
        const size_t S = 131u;
        const size_t wlen = align_up(S, 4u);

        std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
        std::vector<const uint8_t*> sptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(src[i].data(), S, i, 0xA000ull);
            sptrs[i] = src[i].data();
        }

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace enc_scr(FountainEncoder::required_emit_scratch_bytes(K, S));
        FountainEncoder enc;
        CHECK(is_ok(enc.reset(K, S, enc_ws)));
        CHECK(is_ok(enc.encode_block(sptrs.data())));

        std::vector<std::vector<uint8_t>> reps(2u * K, std::vector<uint8_t>(wlen));
        std::vector<size_t> rlens(2u * K);
        for (uint32_t r = 0u; r < 2u * K; ++r) {
            CHECK(is_ok(enc.emit_repair(r, reps[r].data(), enc_scr, &rlens[r])));
        }

        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
        FountainDecoder dec;
        CHECK(is_ok(dec.reset(K, S, dec_ws)));

        // Feed K - 1 packets -> decode returns NeedMorePackets
        for (uint32_t i = 0u; i < K - 4u; ++i) {
            CHECK(is_ok(dec.add_packet(i, src[i].data(), S)));
        }
        for (uint32_t r = 0u; r < 3u; ++r) {
            CHECK(is_ok(dec.add_packet(K + r, reps[r].data(), rlens[r])));
        }
        std::vector<std::vector<uint8_t>> out(K, std::vector<uint8_t>(S, 0xBBu));
        std::vector<uint8_t*> optrs(K);
        for (uint32_t i = 0u; i < K; ++i) optrs[i] = out[i].data();
        CHECK(dec.decode(optrs.data()) == Status::NeedMorePackets);
        CHECK(dec.decode(nullptr) == Status::InvalidArgument);

        // Add the K-th packet
        CHECK(is_ok(dec.add_packet(K + 3u, reps[3].data(), rlens[3])));

        // Missing lost out_src_ptrs[lost] == nullptr -> InvalidArgument (non-destructive!)
        optrs[K - 1u] = nullptr;
        CHECK(dec.decode(optrs.data()) == Status::InvalidArgument);

        // Partial out_src_ptrs: surviving sources set to nullptr, lost sources valid -> OK!
        for (uint32_t i = 0u; i < K - 4u; ++i) optrs[i] = nullptr;
        for (uint32_t i = K - 4u; i < K; ++i) optrs[i] = out[i].data();
        CHECK(is_ok(dec.decode(optrs.data())));
        for (uint32_t i = K - 4u; i < K; ++i) {
            CHECK(std::memcmp(out[i].data(), src[i].data(), S) == 0);
        }

        // In-place aliasing in add_packet()+decode() (caller overwrites original input buffers!)
        {
            std::vector<std::vector<uint8_t>> alias_bufs(K, std::vector<uint8_t>(wlen));
            dec_ws.reset();
            CHECK(is_ok(dec.reset(K, S, dec_ws)));
            for (uint32_t i = 0u; i < K - 4u; ++i) {
                std::memcpy(alias_bufs[i].data(), src[i].data(), S);
                CHECK(is_ok(dec.add_packet(i, alias_bufs[i].data(), S)));
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                std::memcpy(alias_bufs[K - 4u + r].data(), reps[r].data(), rlens[r]);
                CHECK(is_ok(dec.add_packet(K + r, alias_bufs[K - 4u + r].data(), rlens[r])));
            }
            std::vector<uint8_t*> alias_optrs(K);
            for (uint32_t i = 0u; i < K; ++i) alias_optrs[i] = alias_bufs[i].data();
            CHECK(is_ok(dec.decode(alias_optrs.data())));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(alias_bufs[i].data(), src[i].data(), S) == 0);
            }
        }

        // In-place surviving-source self-alias in decode_block: out_src_ptrs[m] == packet_ptrs[j]
        for (uint32_t drop_n : {0u, 2u, 6u, 12u}) {
            std::vector<std::vector<uint8_t>> io(K, std::vector<uint8_t>(S, 0xCCu));
            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            std::vector<size_t> plens;
            std::vector<uint8_t*> outp(K);
            for (uint32_t i = 0u; i < K; ++i) {
                outp[i] = io[i].data();
                if (i >= drop_n) {
                    std::memcpy(io[i].data(), src[i].data(), S);
                    pids.push_back(i);
                    pptrs.push_back(io[i].data());  // exact self-alias!
                    plens.push_back(S);
                }
            }
            for (uint32_t r = 0u; r < drop_n; ++r) {
                pids.push_back(K + r);
                pptrs.push_back(reps[r].data());
                plens.push_back(rlens[r]);
            }
            dec_ws.reset();
            CHECK(is_ok(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(),
                                         static_cast<uint32_t>(pids.size()), outp.data(), dec_ws)));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(io[i].data(), src[i].data(), S) == 0);
            }
        }

        // Cross-survivor alias swap ({A, B} -> {B, A}) & partial self-overlap (out = in + 1)
        // inside decode_block() (#343 P1 #1)
        {
            std::vector<uint8_t> slab(static_cast<size_t>(K) * (S + 16u) + 32u, 0x5Au);
            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            std::vector<uint8_t*> outp(K, nullptr);
            // Put surviving sources [2..K-1] at swapped/overlapping positions in `slab`
            // (all output buffers pairwise disjoint; [2..K-3] swap pairs {A,B}->{B,A},
            // [K-2..K-1] partial +1 self-overlap out = in + 1!)
            for (uint32_t i = 2u; i < K; ++i) {
                const bool partial_self = (i >= K - 2u);
                const uint32_t src_slot = partial_self ? i
                                        : ((i % 2u == 0u) ? (i + 1u) : (i - 1u));
                uint8_t* in_ptr = slab.data() + static_cast<size_t>(src_slot) * (S + 16u);
                std::memcpy(in_ptr, src[i].data(), S);
                pids.push_back(i);
                pptrs.push_back(in_ptr);
                outp[i] = partial_self
                              ? (in_ptr + 1u)
                              : (slab.data() + static_cast<size_t>(i) * (S + 16u));
            }
            for (uint32_t r = 0u; r < 2u; ++r) {
                pids.push_back(K + r);
                pptrs.push_back(reps[r].data());
                outp[r] = slab.data() + static_cast<size_t>(r) * (S + 16u);
            }
            dec_ws.reset();
            CHECK(is_ok(dec.decode_block(K, S, pids.data(), pptrs.data(), nullptr, K,
                                         outp.data(), dec_ws)));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(outp[i], src[i].data(), S) == 0);
            }
        }

        // Transactional rollback on decode_block() failure (#343 P2 #1):
        // ws.used() MUST rewind to pre-call mark, !dec.initialized(), !dec.can_decode()!
        {
            Workspace rb_ws(FountainDecoder::required_workspace_bytes(K, S) + 4096u);
            CHECK(rb_ws.alloc_bytes(73u, 1u) != nullptr);
            const size_t pre_used = rb_ws.used();
            std::vector<uint32_t> bad_ids = {0u, 0u};  // duplicate -> fails after reset()
            const uint8_t* bad_ptrs[2] = {src[0].data(), src[0].data()};
            CHECK(dec.decode_block(K, S, bad_ids.data(), bad_ptrs, nullptr, 2u,
                                   optrs.data(), rb_ws) == Status::DuplicatePacket);
            CHECK(rb_ws.used() == pre_used);
            CHECK(!dec.initialized());
            CHECK(!dec.can_decode());
        }

        // decode_block with num_packets in {0, K-1, K+1, 2*K}, mixed valid/invalid/duplicate IDs,
        // and clean recovery reusing the EXACT SAME FountainDecoder & Workspace!
        {
            for (uint32_t i = 0u; i < K; ++i) optrs[i] = out[i].data();

            // 0 packets -> NeedMorePackets
            dec_ws.reset();
            CHECK(dec.decode_block(K, S, nullptr, nullptr, nullptr, 0u, optrs.data(), dec_ws) ==
                  Status::NeedMorePackets);

            // Null out_src_ptrs or null packet_ids with count > 0 -> InvalidArgument
            dec_ws.reset();
            CHECK(dec.decode_block(K, S, nullptr, nullptr, nullptr, 1u, optrs.data(), dec_ws) ==
                  Status::InvalidArgument);
            uint32_t id0 = 0u;
            const uint8_t* p0 = src[0].data();
            CHECK(dec.decode_block(K, S, &id0, &p0, nullptr, 1u, nullptr, dec_ws) ==
                  Status::InvalidArgument);

            // K - 1 packets -> NeedMorePackets
            std::vector<uint32_t> ids_km1(K - 1u);
            std::vector<const uint8_t*> ptrs_km1(K - 1u);
            for (uint32_t i = 0u; i < K - 1u; ++i) {
                ids_km1[i] = i;
                ptrs_km1[i] = src[i].data();
            }
            dec_ws.reset();
            CHECK(dec.decode_block(K, S, ids_km1.data(), ptrs_km1.data(), nullptr, K - 1u,
                                   optrs.data(), dec_ws) == Status::NeedMorePackets);

            // Mixed valid + duplicate IDs -> DuplicatePacket
            std::vector<uint32_t> ids_dup = ids_km1;
            std::vector<const uint8_t*> ptrs_dup = ptrs_km1;
            ids_dup.push_back(0u);
            ptrs_dup.push_back(src[0].data());
            dec_ws.reset();
            CHECK(dec.decode_block(K, S, ids_dup.data(), ptrs_dup.data(), nullptr, K,
                                   optrs.data(), dec_ws) == Status::DuplicatePacket);

            // Mixed valid + out-of-domain ID (on K=15 non-pow2) -> CapacityExceeded
            {
                const uint32_t Kn = 15u;
                std::vector<uint32_t> ids_bad(Kn);
                std::vector<const uint8_t*> ptrs_bad(Kn);
                for (uint32_t i = 0u; i < Kn - 1u; ++i) {
                    ids_bad[i] = i;
                    ptrs_bad[i] = src[i].data();
                }
                ids_bad[Kn - 1u] = std::numeric_limits<uint32_t>::max();
                ptrs_bad[Kn - 1u] = reps[0].data();
                dec_ws.reset();
                CHECK(dec.decode_block(Kn, S, ids_bad.data(), ptrs_bad.data(), nullptr, Kn,
                                       optrs.data(), dec_ws) == Status::CapacityExceeded);
            }

            // Missing lost out_src_ptrs[lost] == nullptr inside decode_block() -> InvalidArgument
            // AND surviving out_src_ptrs[surv] == nullptr inside decode_block() -> Ok!
            {
                std::vector<uint32_t> pids_p;
                std::vector<const uint8_t*> pptrs_p;
                for (uint32_t i = 4u; i < K; ++i) {
                    pids_p.push_back(i);
                    pptrs_p.push_back(src[i].data());
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    pids_p.push_back(K + r);
                    pptrs_p.push_back(reps[r].data());
                }
                std::vector<uint8_t*> part_optrs(K, nullptr);
                for (uint32_t i = 0u; i < 4u; ++i) part_optrs[i] = out[i].data();
                part_optrs[3] = nullptr;  // missing lost output!
                dec_ws.reset();
                CHECK(dec.decode_block(K, S, pids_p.data(), pptrs_p.data(), nullptr, K,
                                       part_optrs.data(), dec_ws) == Status::InvalidArgument);

                part_optrs[3] = out[3].data();  // all 4 lost valid, all 12 survivors nullptr!
                for (uint32_t i = 0u; i < 4u; ++i) std::memset(out[i].data(), 0xAA, S);
                dec_ws.reset();
                CHECK(is_ok(dec.decode_block(K, S, pids_p.data(), pptrs_p.data(), nullptr, K,
                                             part_optrs.data(), dec_ws)));
                for (uint32_t i = 0u; i < 4u; ++i) {
                    CHECK(std::memcmp(out[i].data(), src[i].data(), S) == 0);
                }
            }

            // K + 1 packets & 2 * K surplus packets -> immediate clean recovery on SAME decoder & ws!
            for (uint32_t extra : {1u, K}) {
                std::vector<uint32_t> ids_surplus;
                std::vector<const uint8_t*> ptrs_surplus;
                std::vector<size_t> lens_surplus;
                for (uint32_t i = 4u; i < K; ++i) {
                    ids_surplus.push_back(i);
                    ptrs_surplus.push_back(src[i].data());
                    lens_surplus.push_back(S);
                }
                for (uint32_t r = 0u; r < 4u + extra; ++r) {
                    ids_surplus.push_back(K + r);
                    ptrs_surplus.push_back(reps[r].data());
                    lens_surplus.push_back(rlens[r]);
                }
                dec_ws.reset();
                CHECK(is_ok(dec.decode_block(K, S, ids_surplus.data(), ptrs_surplus.data(),
                                             lens_surplus.data(),
                                             static_cast<uint32_t>(ids_surplus.size()),
                                             optrs.data(), dec_ws)));
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(out[i].data(), src[i].data(), S) == 0);
                }
                // Post-borrowed decode_block() contract (#326 P1 #1): can_decode() == false
                // and add_packet()/decode() reject until reset(), while last_stats() stays valid!
                CHECK(dec.last_stats().k == K);
                CHECK(!dec.can_decode());
                CHECK(dec.decode(optrs.data()) == Status::InvalidArgument);
                CHECK(dec.add_packet(0u, src[0].data(), S) == Status::InvalidArgument);
            }
        }

        // Move construction, move assignment, self-move of FountainDecoder
        {
            FountainDecoder d2(std::move(dec));
            CHECK(!dec.initialized());
            CHECK(d2.initialized());
            self_move_assign(d2);
            CHECK(d2.initialized());
            FountainDecoder d3;
            d3 = std::move(d2);
            CHECK(!d2.initialized());
            CHECK(d3.initialized());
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

    // 6a. Mode 1 (FountainEncoder -> FountainDecoder): K = 257, S = 1409 (odd S, Tier 2)
    //     Force parallel_min_work_bytes = 0 so multi-threading actually executes at EVERY thread count!
    {
        const uint32_t K = 257u;
        const size_t S = 1409u;
        const size_t wlen = align_up(S, 4u);
        const uint32_t e0 = 96u;

        std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
        std::vector<const uint8_t*> sptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(src[i].data(), S, i, 0xE001ull);
            sptrs[i] = src[i].data();
        }

        // Compute 1T canonical reference repairs to prove bit-exact wire invariance across ALL T_enc!
        FountainConfig ref_cfg{};
        ref_cfg.parallel_min_work_bytes = 0u;
        ref_cfg.parallel_min_slab_bytes = 64u;
        ref_cfg.max_parallel_threads = 1u;

        Workspace ref_ews(FountainEncoder::required_workspace_bytes(K, S, ref_cfg));
        Workspace ref_escr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
        FountainEncoder ref_enc;
        CHECK(is_ok(ref_enc.reset(K, S, ref_ews, ref_cfg)));
        CHECK(is_ok(ref_enc.encode_block(sptrs.data())));
        std::vector<std::vector<uint8_t>> ref_reps(e0, std::vector<uint8_t>(wlen));
        std::vector<uint8_t*> ref_rptrs(e0);
        for (uint32_t r = 0u; r < e0; ++r) ref_rptrs[r] = ref_reps[r].data();
        CHECK(is_ok(ref_enc.emit_repair_batch(0u, e0, ref_rptrs.data(), ref_escr)));

        for (const ThreadPair& pair : kPairs) {
            FountainConfig ecfg{};
            ecfg.parallel_min_work_bytes = 0u;
            ecfg.parallel_min_slab_bytes = 64u;
            ecfg.max_parallel_threads = pair.t_enc;

            FountainConfig dcfg{};
            dcfg.parallel_min_work_bytes = 0u;
            dcfg.parallel_min_slab_bytes = 64u;
            dcfg.max_parallel_threads = pair.t_dec;

            Workspace ews(FountainEncoder::required_workspace_bytes(K, S, ecfg));
            Workspace escr(
                std::max(FountainEncoder::required_emit_scratch_bytes(K, S, pair.t_enc),
                         FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, pair.t_enc)));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, ews, ecfg)));
            CHECK(is_ok(enc.encode_block(sptrs.data(), get_pf(pair.t_enc))));

            std::vector<std::vector<uint8_t>> reps(e0, std::vector<uint8_t>(wlen));
            std::vector<uint8_t*> rptrs(e0);
            for (uint32_t r = 0u; r < e0; ++r) rptrs[r] = reps[r].data();
            CHECK(is_ok(enc.emit_repair_batch(0u, e0, rptrs.data(), escr, get_pf(pair.t_enc))));

            // Wire repairs MUST be 100% bit-identical to 1T reference regardless of T_enc!
            for (uint32_t r = 0u; r < e0; ++r) {
                CHECK(std::memcmp(reps[r].data(), ref_reps[r].data(), wlen) == 0);
            }

            // Decode using COMPLETELY DIFFERENT thread count T_dec!
            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            pids.reserve(K);
            pptrs.reserve(K);
            for (uint32_t i = e0; i < K; ++i) {
                pids.push_back(i);
                pptrs.push_back(src[i].data());
            }
            for (uint32_t r = 0u; r < e0; ++r) {
                pids.push_back(K + r);
                pptrs.push_back(reps[r].data());
            }

            std::vector<std::vector<uint8_t>> out(K, std::vector<uint8_t>(S, 0xEEu));
            std::vector<uint8_t*> optrs(K);
            for (uint32_t i = 0u; i < K; ++i) optrs[i] = out[i].data();

            Workspace dws(FountainDecoder::required_workspace_bytes(K, S, dcfg, pair.t_dec));
            FountainDecoder dec;
            CHECK(is_ok(dec.decode_block(K, S, pids.data(), pptrs.data(), nullptr, K,
                                         optrs.data(), dws, get_pf(pair.t_dec), dcfg)));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(out[i].data(), src[i].data(), S) == 0);
            }
        }
    }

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

    // ---- Part 1: 2,500 stateful Mode 1 steps ----
    {
        static constexpr uint32_t kFuzzKs[] = {1u, 2u, 3u, 5u, 8u, 15u, 17u, 32u};
        static constexpr size_t kFuzzSs[] = {1u, 2u, 3u, 5u, 15u, 16u, 17u, 33u, 65u, 131u};

        Workspace enc_ws(512u * 1024u);
        Workspace enc_scr(512u * 1024u);
        Workspace dec_ws(1024u * 1024u);
        Workspace tiny_ws(17u);

        FountainEncoder enc;
        FountainDecoder dec;

        uint32_t K = 5u;
        size_t S = 17u;
        std::vector<std::vector<uint8_t>> src;
        std::vector<uint8_t> added_src;
        std::vector<uint8_t> dec_has_src;
        uint32_t next_ridx = 0u;

        auto reset_session = [&]() {
            K = kFuzzKs[rng.uniform(static_cast<uint32_t>(std::size(kFuzzKs)))];
            S = kFuzzSs[rng.uniform(static_cast<uint32_t>(std::size(kFuzzSs)))];
            enc_ws.reset();
            dec_ws.reset();
            FountainConfig cfg{};
            cfg.single_emit_cache_rows = (rng.uniform(2u) == 0u) ? 0u : 16u;
            CHECK(is_ok(enc.reset(K, S, enc_ws, cfg)));
            CHECK(is_ok(dec.reset(K, S, dec_ws, cfg)));

            src.assign(K, std::vector<uint8_t>(S));
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(src[i].data(), S, i, rng.next_u64());
            }
            added_src.assign(K, 0u);
            dec_has_src.assign(K, 0u);
            next_ridx = 0u;
        };

        reset_session();

        for (uint32_t step = 0u; step < 2500u; ++step) {
            // Periodically rotate ISA
            if ((step & 63u) == 0u) {
                (void)set_forced_isa(isas[rng.uniform(static_cast<uint32_t>(isas.size()))]);
            }

            const uint32_t op = rng.uniform(14u);
            const size_t wlen = align_up(S, 4u);

            if (op == 0u) {
                // Full clean session reset
                reset_session();
            } else if (op == 1u) {
                // Add next or random source packet to encoder
                const uint32_t idx = rng.uniform(K);
                const Status st = enc.add_source_packet(idx, src[idx].data());
                if (enc.finalized()) {
                    CHECK(st == Status::InvalidArgument);
                } else if (added_src[idx] != 0u) {
                    CHECK(st == Status::DuplicatePacket);
                } else {
                    CHECK(is_ok(st));
                    added_src[idx] = 1u;
                }
            } else if (op == 2u) {
                // Bulk encode_block (always valid!)
                std::vector<const uint8_t*> sptrs(K);
                for (uint32_t i = 0u; i < K; ++i) sptrs[i] = src[i].data();
                CHECK(is_ok(enc.encode_block(sptrs.data())));
                std::fill(added_src.begin(), added_src.end(), uint8_t{1u});
                dec_ws.reset();
                CHECK(is_ok(dec.reset(K, S, dec_ws)));
                dec_has_src.assign(K, 0u);
                next_ridx = 0u;
            } else if (op == 3u) {
                // Attempt finalize_source (may be premature!)
                const Status st = enc.finalize_source();
                if (enc.added_source_count() < K) {
                    CHECK(st == Status::NeedMorePackets);
                } else {
                    CHECK(is_ok(st));
                }
            } else if (op == 4u) {
                // Malicious encoder calls (bad idx, null ptr, OOB repair, undersized scratch)
                CHECK(enc.add_source_packet(K + rng.uniform(10u), src[0].data()) ==
                      Status::InvalidArgument);
                CHECK(enc.add_source_packet(0u, nullptr) == Status::InvalidArgument);
                const uint32_t max_r = FountainEncoder::max_repair_count(K);
                std::vector<uint8_t> tmp(wlen, 0xCCu);
                const Status es = enc.emit_repair(max_r, tmp.data(), enc_scr);
                CHECK(es == Status::CapacityExceeded || es == Status::InvalidArgument);
                if (K > 1u && enc.finalized()) {
                    CHECK(enc.emit_repair(0u, tmp.data(), tiny_ws) == Status::WorkspaceTooSmall);
                }
            } else if (op == 5u || op == 6u) {
                // Feed valid source packet to decoder
                const uint32_t idx = rng.uniform(K);
                const Status st = dec.add_packet(idx, src[idx].data(), S);
                if (dec_has_src[idx] != 0u) {
                    CHECK(st == Status::DuplicatePacket);
                } else {
                    CHECK(is_ok(st));
                    dec_has_src[idx] = 1u;
                }
            } else if (op == 7u || op == 8u) {
                // Emit valid repair (across Tier 1 / Tier 2 / Tier 3!) and feed to decoder
                if (enc.finalized()) {
                    const uint32_t tier_pick = rng.uniform(3u);
                    uint32_t ridx = next_ridx++;
                    if (tier_pick == 1u) {
                        ridx = 300u + (next_ridx & 63u);
                    } else if (tier_pick == 2u) {
                        ridx = 70000u + (next_ridx & 63u);
                    }
                    std::vector<uint8_t> rbuf(wlen, 0u);
                    size_t rlen = 0u;
                    CHECK(is_ok(enc.emit_repair(ridx, rbuf.data(), enc_scr, &rlen)));
                    const Status ds = dec.add_packet(K + ridx, rbuf.data(), rlen);
                    CHECK(ds == Status::Ok || ds == Status::DuplicatePacket);
                }
            } else if (op == 9u) {
                // Malicious decoder add_packet (bad len, null ptr, OOB packet_id)
                std::vector<uint8_t> junk(wlen + 8u, 0xAAu);
                CHECK(dec.add_packet(0u, nullptr, S) == Status::InvalidArgument);
                CHECK(dec.add_packet(0u, junk.data(), 0u) == Status::InvalidSize);
                CHECK(dec.add_packet(0u, junk.data(), wlen + 1u) == Status::InvalidSize);
                const uint32_t max_r = FountainEncoder::max_repair_count(K);
                if (K < next_pow2(K)) {
                    CHECK(dec.add_packet(K + max_r, junk.data(), wlen) == Status::CapacityExceeded);
                }
            } else if (op == 10u) {
                // Attempt decode() -> verify bit-exact whenever can_decode()!
                std::vector<std::vector<uint8_t>> out(K, std::vector<uint8_t>(S, 0xEEu));
                std::vector<uint8_t*> optrs(K);
                for (uint32_t i = 0u; i < K; ++i) optrs[i] = out[i].data();
                const Status st = dec.decode(optrs.data());
                if (!dec.can_decode()) {
                    CHECK(st == Status::NeedMorePackets);
                } else {
                    CHECK(is_ok(st));
                    for (uint32_t i = 0u; i < K; ++i) {
                        CHECK(std::memcmp(out[i].data(), src[i].data(), S) == 0);
                    }
                }
            } else if (op == 11u) {
                // Transactional failed reset on tiny workspace MUST NOT corrupt live state!
                CHECK(enc.reset(K, S, tiny_ws) == Status::WorkspaceTooSmall);
                CHECK(dec.reset(K, S, tiny_ws) == Status::WorkspaceTooSmall);
                CHECK(enc.initialized() && dec.initialized());
            } else if (op == 12u) {
                // emit_repair_set with unsorted + duplicate indices
                if (enc.finalized()) {
                    const uint32_t cnt = 1u + rng.uniform(5u);
                    std::vector<uint32_t> idxs(cnt);
                    std::vector<std::vector<uint8_t>> bufs(cnt, std::vector<uint8_t>(wlen));
                    std::vector<uint8_t*> bptrs(cnt);
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        idxs[i] = rng.uniform(1024u);
                        bptrs[i] = bufs[i].data();
                    }
                    CHECK(is_ok(enc.emit_repair_set(idxs.data(), cnt, bptrs.data(), enc_scr)));
                }
            } else {
                // Failed decode with nullptr for a lost packet must not poison decoder
                if (dec.can_decode() && dec.missing_source_count() > 0u) {
                    std::vector<uint8_t*> null_optrs(K, nullptr);
                    CHECK(dec.decode(null_optrs.data()) == Status::InvalidArgument);
                }
            }
        }
        clear_forced_isa();
    }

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
// Section 8: Wave A/B/B-3D C++20 FountainEncoder const Emission, Policies,
//            decode_block_stateless, R2-U4, W1/W5+ & Compact Framing Torture
// ============================================================================

void test_wave_ab_fountain_const_stateless_framing() {
    std::printf("[8/11] Wave A/B/B-3D Fountain const Emit, Policies, decode_block_stateless, R2-U4, W1/W5+ & Framing...\n");
    const std::vector<IsaLevel> isas = host_supported_isas();

    // 8a. FountainCachePolicy bogus enums, required_const_emit_scratch_bytes, & integral decoder sizing
    {
        Workspace ws(FountainEncoder::required_workspace_bytes(16u, 64u) + 4096u);
        FountainEncoder enc;
        CHECK(is_ok(enc.reset(16u, 64u, ws, FountainCachePolicy::NoDfs)));
        CHECK(enc.cache_policy() == FountainCachePolicy::NoDfs);

        for (uint8_t bad_raw : {uint8_t{3u}, uint8_t{99u}, uint8_t{255u}}) {
            const auto bp = static_cast<FountainCachePolicy>(bad_raw);
            CHECK(FountainEncoder::required_workspace_bytes(16u, 64u, FountainConfig{}, bp) == 0u);
            CHECK(FountainEncoder::required_workspace_bytes(16u, 64u, bp) == 0u);
            CHECK(FountainEncoder::required_emit_scratch_bytes(16u, 64u, 1u, bp) == 0u);
            const size_t used_before = ws.used();
            CHECK(enc.reset(16u, 64u, ws, bp) == Status::InvalidArgument);
            CHECK(enc.reset(16u, 64u, ws, FountainConfig{}, bp) == Status::InvalidArgument);
            CHECK(ws.used() == used_before);
            CHECK(enc.initialized() && enc.cache_policy() == FountainCachePolicy::NoDfs);
        }

        // required_const_emit_scratch_bytes overflow / invalid / K==1 / Minimal equivalence
        for (uint32_t bad_k : {0u, FountainEncoder::kMaxK + 1u, std::numeric_limits<uint32_t>::max()}) {
            CHECK(FountainEncoder::required_const_emit_scratch_bytes(bad_k, 64u, 1u) == 0u);
            CHECK(FountainEncoder::required_const_emit_scratch_bytes(bad_k, 64u, 8u) == 0u);
        }
        for (size_t bad_s : {size_t{0u}, std::numeric_limits<size_t>::max(),
                             std::numeric_limits<size_t>::max() - 3u}) {
            CHECK(FountainEncoder::required_const_emit_scratch_bytes(16u, bad_s, 1u) == 0u);
        }
        CHECK(FountainEncoder::required_const_emit_scratch_bytes(
                  FountainEncoder::kMaxK, std::numeric_limits<size_t>::max() / 16u, 64u) == 0u);
        for (size_t s : {size_t{1u}, size_t{17u}, size_t{1409u}}) {
            CHECK(FountainEncoder::required_const_emit_scratch_bytes(1u, s, 1u) == kWorkspaceAlignment);
            CHECK(FountainEncoder::required_const_emit_scratch_bytes(1u, s, 0u) == kWorkspaceAlignment);
            CHECK(FountainEncoder::required_const_emit_scratch_bytes(1u, s, 256u) == kWorkspaceAlignment);
        }
        for (uint32_t K : {1u, 17u, 257u, 1024u, 4096u}) {
            for (size_t S : {size_t{1u}, size_t{17u}, size_t{1409u}}) {
                for (uint32_t t : {0u, 1u, 4u, 256u}) {
                    const size_t c_req = FountainEncoder::required_const_emit_scratch_bytes(K, S, t);
                    const size_t m_req = FountainEncoder::required_emit_scratch_bytes(
                        K, S, t, FountainCachePolicy::Minimal);
                    CHECK(c_req > 0u && c_req == m_req);
                }
            }
        }

        // FountainDecoder::required_workspace_bytes 3-arg integral overload clamping
        CHECK(FountainDecoder::required_workspace_bytes(64u, 137u, -1) ==
              FountainDecoder::required_workspace_bytes(64u, 137u, FountainConfig{}, 1u));
        CHECK(FountainDecoder::required_workspace_bytes(64u, 137u, 0) ==
              FountainDecoder::required_workspace_bytes(64u, 137u, FountainConfig{}, 1u));
        CHECK(FountainDecoder::required_workspace_bytes(64u, 137u, std::numeric_limits<int64_t>::max()) ==
              FountainDecoder::required_workspace_bytes(64u, 137u, FountainConfig{},
                                                        std::numeric_limits<uint32_t>::max()));
        CHECK(FountainDecoder::required_workspace_bytes(64u, 137u, std::numeric_limits<uint64_t>::max()) ==
              FountainDecoder::required_workspace_bytes(64u, 137u, FountainConfig{},
                                                        std::numeric_limits<uint32_t>::max()));
        CHECK(FountainDecoder::required_workspace_bytes(0u, 64u, 4) == 0u);
        CHECK(FountainDecoder::required_workspace_bytes(16u, 0u, 4) == 0u);
    }

    // 8b. All 5 const FountainEncoder overloads across Full/NoDfs/Minimal, exact -1 B scratch,
    //     unaligned residues (0, 1, 7, 13, 63), warm-cache preservation & PROT_NONE guard pages
    {
        // Uninitialized & unfinalized const encoder rejection
        {
            const FountainEncoder uninit_enc;
            Workspace scr(4096u);
            uint8_t buf[64]{};
            uint8_t* ptrs[1] = {buf};
            uint32_t idx0 = 0u;
            size_t out_n = 0xBEEFu;
            QuarterPlaneView qpv{{buf, buf + 16, buf + 32, buf + 48}, 16u, 16u};
            CHECK(uninit_enc.emit_repair(0u, buf, scr, &out_n) == Status::InvalidArgument);
            CHECK(uninit_enc.emit_repair(0u, ByteSpan{buf, 64u}, scr, &out_n) == Status::InvalidArgument);
            CHECK(uninit_enc.emit_repair_planes(0u, qpv, scr) == Status::InvalidArgument);
            CHECK(uninit_enc.emit_repair_batch(0u, 1u, ptrs, scr) == Status::InvalidArgument);
            CHECK(uninit_enc.emit_repair_set(&idx0, 1u, ptrs, scr) == Status::InvalidArgument);
            CHECK(out_n == 0xBEEFu);

            Workspace ews(FountainEncoder::required_workspace_bytes(4u, 17u));
            FountainEncoder unfin_enc;
            CHECK(is_ok(unfin_enc.reset(4u, 17u, ews)));
            const auto& cunfin = std::as_const(unfin_enc);
            CHECK(cunfin.emit_repair(0u, buf, scr, &out_n) == Status::InvalidArgument);
            CHECK(cunfin.emit_repair(0u, ByteSpan{buf, 64u}, scr, &out_n) == Status::InvalidArgument);
            CHECK(cunfin.emit_repair_planes(0u, qpv, scr) == Status::InvalidArgument);
            CHECK(cunfin.emit_repair_batch(0u, 1u, ptrs, scr) == Status::InvalidArgument);
            CHECK(cunfin.emit_repair_set(&idx0, 1u, ptrs, scr) == Status::InvalidArgument);
        }

        static constexpr FountainCachePolicy kPolicies[] = {
            FountainCachePolicy::Full,
            FountainCachePolicy::NoDfs,
            FountainCachePolicy::Minimal,
        };
        static constexpr size_t kOddSizes[] = {1u, 3u, 17u, 37u, 63u, 65u, 1409u};
        static constexpr size_t kResidues[] = {0u, 1u, 7u, 13u, 63u};

        for (uint32_t K : {1u, 17u, 257u}) {
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t max_r = FountainEncoder::max_repair_count(K);
            const uint32_t r_t1 = 0u;
            const uint32_t r_t2 = (T < 256u) ? (256u - T) : 1u;
            const uint32_t r_t3 = (T < 65536u) ? (65536u - T) : 2u;
            const uint32_t r_top = max_r - 1u;  // exact 0xFFFFFFFF coord!
            const uint32_t test_idxs[6] = {r_top, r_t1, r_t3, r_t2, r_t1, max_r - 3u};

            for (size_t S : kOddSizes) {
                const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
                const size_t pbytes = quarter_plane_bytes(S);

                std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
                std::vector<const uint8_t*> sptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_deterministic(src[i].data(), S, i, 0x8100ull + K * 31u + S);
                    sptrs[i] = src[i].data();
                }

                // Reference mutable outputs from Full encoder
                Workspace ref_ws(FountainEncoder::required_workspace_bytes(K, S));
                Workspace ref_scr(std::max(FountainEncoder::required_emit_scratch_bytes(K, S, 1u),
                                           FountainEncoder::required_emit_set_scratch_bytes(K, S, 6u, 1u)));
                FountainEncoder ref_enc;
                CHECK(is_ok(ref_enc.reset(K, S, ref_ws)));
                CHECK(is_ok(ref_enc.encode_block(sptrs.data())));
                std::vector<std::vector<uint8_t>> truth(6u, std::vector<uint8_t>(max_w, 0u));
                std::vector<size_t> truth_len(6u, 0u);
                for (size_t i = 0u; i < 6u; ++i) {
                    CHECK(is_ok(ref_enc.emit_repair(test_idxs[i], truth[i].data(), ref_scr, &truth_len[i])));
                    CHECK(truth_len[i] == FountainEncoder::repair_wire_bytes_for_index(S, K, test_idxs[i]));
                }
                const uint32_t batch_start = max_r - 4u;
                std::vector<std::vector<uint8_t>> batch_truth(4u, std::vector<uint8_t>(max_w, 0u));
                uint8_t* bt_ptrs[4] = {batch_truth[0].data(), batch_truth[1].data(),
                                       batch_truth[2].data(), batch_truth[3].data()};
                CHECK(is_ok(ref_enc.emit_repair_batch(batch_start, 4u, bt_ptrs, ref_scr)));

                for (FountainCachePolicy pol : kPolicies) {
                    GuardedBuf enc_gb;
                    const size_t ews_req = FountainEncoder::required_workspace_bytes(K, S, pol);
                    Workspace ews = make_guarded_external_ws(enc_gb, ews_req, GuardSide::Tail, 13u, 0xCCu);
                    FountainEncoder enc;
                    CHECK(is_ok(enc.reset(K, S, ews, pol)));
                    CHECK(enc.cache_policy() == pol);
                    CHECK(is_ok(enc.encode_block(sptrs.data())));

                    // Pre-warm mutable emit_repair(0) on Full/NoDfs so active_tier & emitted_repairs are live
                    {
                        Workspace wscr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol));
                        std::vector<uint8_t> tmp(max_w);
                        CHECK(is_ok(enc.emit_repair(0u, tmp.data(), wscr)));
                    }
                    const Tier saved_tier = enc.active_tier();
                    const uint64_t saved_emitted = enc.emitted_repairs();
                    const FountainEncoder& cenc = std::as_const(enc);

                    const size_t req_const = FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u);
                    const size_t req_set = FountainEncoder::required_emit_set_scratch_bytes(K, S, 6u, 1u);

                    // Unaligned entry residue + exact -1 B scratch + prefix sentinel check
                    for (size_t res : kResidues) {
                        // Construct one 64B-aligned external workspace of EXACTLY (req_const + res) bytes,
                        // pre-allocate `res` bytes inside it, and verify exact used() % 64 == res,
                        // remaining() == req_const, and 0xA5 prefix preservation across every const emit!
                        std::vector<uint8_t> exact_backing(req_const + res + 256u, 0xCCu);
                        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(exact_backing.data());
                        uint8_t* const aligned_base = reinterpret_cast<uint8_t*>(
                            (raw_addr + uintptr_t{kWorkspaceAlignment - 1u}) &
                            ~uintptr_t{kWorkspaceAlignment - 1u});
                        Workspace exact_scr = Workspace::from_external(aligned_base, req_const + res);
                        CHECK(exact_scr.is_external());
                        CHECK(is_aligned(exact_scr.data(), kWorkspaceAlignment));
                        CHECK(exact_scr.capacity() == req_const + res);
                        if (res > 0u) {
                            uint8_t* p = static_cast<uint8_t*>(exact_scr.alloc_bytes(res, 1u));
                            CHECK(p != nullptr);
                            std::memset(p, 0xA5, res);
                        }
                        const size_t pre_fill = exact_scr.used();
                        CHECK(pre_fill == res);
                        CHECK((exact_scr.used() % kWorkspaceAlignment) == (res % kWorkspaceAlignment));
                        CHECK(exact_scr.remaining() == req_const);
                        auto check_exact_scr = [&]() {
                            CHECK(exact_scr.used() == pre_fill);
                            CHECK((exact_scr.used() % kWorkspaceAlignment) == (res % kWorkspaceAlignment));
                            CHECK(exact_scr.remaining() == req_const);
                            for (size_t b = 0u; b < pre_fill; ++b) CHECK(exact_scr.data()[b] == 0xA5u);
                        };

                        // 1) emit_repair raw const (Tier 3 exact 0xFFFFFFFF!)
                        CanaryBuf c_out(truth_len[0], 0xEEu);
                        fill_complement(c_out.data(), truth[0].data(), truth_len[0]);
                        size_t got_n = 0u;
                        CHECK(is_ok(cenc.emit_repair(r_top, c_out.data(), exact_scr, &got_n)));
                        CHECK(c_out.canaries_intact());
                        CHECK(got_n == truth_len[0]);
                        CHECK(std::memcmp(c_out.data(), truth[0].data(), truth_len[0]) == 0);
                        check_exact_scr();

                        // 2) emit_repair ByteSpan const (valid + short span + null + out-of-range)
                        CanaryBuf c_span(truth_len[2], 0xDDu);
                        fill_complement(c_span.data(), truth[2].data(), truth_len[2]);
                        size_t span_n = 0x7777u;
                        CHECK(cenc.emit_repair(r_t3, ByteSpan{}, exact_scr, &span_n) ==
                              Status::InvalidArgument);
                        check_exact_scr();
                        CHECK(cenc.emit_repair(max_r, ByteSpan{c_span.data(), truth_len[2]}, exact_scr, &span_n) ==
                              Status::CapacityExceeded);
                        check_exact_scr();
                        if (truth_len[2] > 0u) {
                            CHECK(cenc.emit_repair(r_t3, ByteSpan{c_span.data(), truth_len[2] - 1u},
                                                   exact_scr, &span_n) == Status::InvalidSize);
                            check_exact_scr();
                        }
                        CHECK(span_n == 0x7777u && c_span.canaries_intact());
                        CHECK(is_ok(cenc.emit_repair(r_t3, ByteSpan{c_span.data(), truth_len[2]},
                                                     exact_scr, &span_n)));
                        CHECK(span_n == truth_len[2] && c_span.canaries_intact());
                        CHECK(std::memcmp(c_span.data(), truth[2].data(), truth_len[2]) == 0);
                        check_exact_scr();

                        // 3) emit_repair_planes const (valid + null + undersized + out-of-range)
                        std::vector<uint8_t> exp_q[4];
                        for (int q = 0; q < 4; ++q) exp_q[q].assign(pbytes, 0u);
                        fountain_unpack_to_planes(truth[2].data(), truth_len[2], S,
                                                  exp_q[0].data(), exp_q[1].data(),
                                                  exp_q[2].data(), exp_q[3].data(), pbytes);
                        std::vector<CanaryBuf> q_out;
                        q_out.reserve(4u);
                        for (int q = 0; q < 4; ++q) {
                            q_out.emplace_back(pbytes, 0xCCu);
                            fill_complement(q_out.back().data(), exp_q[q].data(), pbytes);
                        }
                        QuarterPlaneView qv{{q_out[0].data(), q_out[1].data(), q_out[2].data(), q_out[3].data()},
                                            pbytes, pbytes};
                        QuarterPlaneView qv_null = qv;
                        qv_null.plane[2] = nullptr;
                        CHECK(cenc.emit_repair_planes(r_t3, qv_null, exact_scr) == Status::InvalidArgument);
                        check_exact_scr();
                        QuarterPlaneView qv_small = qv;
                        qv_small.plane_bytes = pbytes - 1u;
                        CHECK(cenc.emit_repair_planes(r_t3, qv_small, exact_scr) == Status::InvalidSize);
                        check_exact_scr();
                        CHECK(cenc.emit_repair_planes(max_r, qv, exact_scr) == Status::CapacityExceeded);
                        check_exact_scr();
                        CHECK(is_ok(cenc.emit_repair_planes(r_t3, qv, exact_scr)));
                        std::vector<uint8_t> repacked(truth_len[2]);
                        fountain_pack_from_planes(q_out[0].data(), q_out[1].data(), q_out[2].data(),
                                                  q_out[3].data(), S, truth_len[2], repacked.data());
                        for (int q = 0; q < 4; ++q) {
                            CHECK(q_out[q].canaries_intact());
                            CHECK(std::memcmp(q_out[q].data(), exp_q[q].data(), pbytes) == 0);
                        }
                        CHECK(std::memcmp(repacked.data(), truth[2].data(), truth_len[2]) == 0);
                        check_exact_scr();

                        // 4) emit_repair_batch const (horizon batch + wraparound + count==0)
                        std::vector<CanaryBuf> b_out;
                        b_out.reserve(4u);
                        uint8_t* b_ptrs[4]{};
                        for (int i = 0; i < 4; ++i) {
                            b_out.emplace_back(max_w, 0xBBu);
                            b_ptrs[i] = b_out.back().data();
                            const size_t wl = FountainEncoder::repair_wire_bytes_for_index(
                                S, K, batch_start + static_cast<uint32_t>(i));
                            fill_complement(b_ptrs[i], batch_truth[i].data(), wl);
                        }
                        CHECK(is_ok(cenc.emit_repair_batch(0u, 0u, nullptr, exact_scr)));
                        check_exact_scr();
                        CHECK(cenc.emit_repair_batch(std::numeric_limits<uint32_t>::max() - 2u, 4u,
                                                     b_ptrs, exact_scr) == Status::CapacityExceeded);
                        check_exact_scr();
                        CHECK(is_ok(cenc.emit_repair_batch(batch_start, 4u, b_ptrs, exact_scr)));
                        for (int i = 0; i < 4; ++i) {
                            const size_t wl = FountainEncoder::repair_wire_bytes_for_index(
                                S, K, batch_start + static_cast<uint32_t>(i));
                            CHECK(b_out[i].canaries_intact());
                            CHECK(std::memcmp(b_ptrs[i], batch_truth[i].data(), wl) == 0);
                        }
                        check_exact_scr();

                        // Exact -1 B scratch boundary check on K > 1 (full validation on Ok AND full rollback on WorkspaceTooSmall!)
                        if (K > 1u && res == 13u) {
                            Workspace tiny_scr(0u);
                            std::vector<uint8_t> short_back(req_const + res + 256u, 0x99u);
                            const uintptr_t s_addr = reinterpret_cast<uintptr_t>(short_back.data());
                            uint8_t* const s_base = reinterpret_cast<uint8_t*>(
                                (s_addr + uintptr_t{kWorkspaceAlignment - 1u}) &
                                ~uintptr_t{kWorkspaceAlignment - 1u});
                            Workspace short_ws = Workspace::from_external(s_base, (req_const - 1u) + res);
                            CHECK(short_ws.capacity() == (req_const - 1u) + res);
                            uint8_t* pref2 = static_cast<uint8_t*>(short_ws.alloc_bytes(res, 1u));
                            CHECK(pref2 != nullptr);
                            std::memset(pref2, 0xA5, res);
                            CHECK(short_ws.used() == res && short_ws.remaining() == req_const - 1u);

                            CanaryBuf u_out(max_w, 0x77u);
                            fill_complement(u_out.data(), truth[0].data(), truth_len[0]);
                            size_t u_n = 0x5555u;
                            const Status s1 = cenc.emit_repair(r_top, u_out.data(), short_ws, &u_n);
                            // req_const is a sufficient upper bound: 1B short must either fail atomically
                            // with WorkspaceTooSmall (0 output/u_n mutation) or succeed bit-exact!
                            CHECK(s1 == Status::WorkspaceTooSmall || s1 == Status::Ok);
                            CHECK(short_ws.used() == res);
                            for (size_t b = 0u; b < res; ++b) CHECK(short_ws.data()[b] == 0xA5u);
                            CHECK(u_out.canaries_intact());
                            if (s1 == Status::WorkspaceTooSmall) {
                                CHECK(u_n == 0x5555u);
                                for (size_t b = 0u; b < truth_len[0]; ++b) {
                                    CHECK(u_out.data()[b] == static_cast<uint8_t>(~truth[0][b]));
                                }
                                for (size_t b = truth_len[0]; b < max_w; ++b) {
                                    CHECK(u_out.data()[b] == 0x77u);
                                }
                            } else {
                                CHECK(u_n == truth_len[0]);
                                CHECK(std::memcmp(u_out.data(), truth[0].data(), truth_len[0]) == 0);
                                for (size_t b = truth_len[0]; b < max_w; ++b) {
                                    CHECK(u_out.data()[b] == 0x77u);
                                }
                            }

                            std::vector<CanaryBuf> z_outs;
                            z_outs.reserve(6u);
                            uint8_t* z_ptrs[6]{};
                            for (size_t i = 0u; i < 6u; ++i) {
                                z_outs.emplace_back(max_w, 0x66u);
                                z_ptrs[i] = z_outs.back().data();
                            }
                            size_t z_n = 0x4444u;
                            CHECK(cenc.emit_repair(r_top, z_outs[0].data(), tiny_scr, &z_n) ==
                                  Status::WorkspaceTooSmall);
                            CHECK(cenc.emit_repair_batch(batch_start, 4u, z_ptrs, tiny_scr) ==
                                  Status::WorkspaceTooSmall);
                            CHECK(cenc.emit_repair_set(test_idxs, 6u, z_ptrs, tiny_scr) ==
                                  Status::WorkspaceTooSmall);
                            CHECK(z_n == 0x4444u);
                            for (size_t i = 0u; i < 6u; ++i) {
                                CHECK(z_outs[i].canaries_intact());
                                CHECK(z_outs[i].payload_all_eq(0x66u));
                            }
                        }
                        check_exact_scr();
                    }

                    // 5) emit_repair_set const (unsorted, duplicate, Tier 1/2/3 + 0xFFFFFFFF)
                    {
                        GuardedBuf sgb;
                        Workspace sscr = make_guarded_external_ws(sgb, req_set, GuardSide::Tail, 7u, 0xCCu);
                        std::vector<CanaryBuf> s_out;
                        s_out.reserve(6u);
                        uint8_t* s_ptrs[6]{};
                        for (size_t i = 0u; i < 6u; ++i) {
                            s_out.emplace_back(truth_len[i], 0xAAu);
                            s_ptrs[i] = s_out.back().data();
                            fill_complement(s_ptrs[i], truth[i].data(), truth_len[i]);
                        }
                        CHECK(is_ok(cenc.emit_repair_set(nullptr, 0u, nullptr, sscr)));
                        CHECK(is_ok(cenc.emit_repair_set(test_idxs, 6u, s_ptrs, sscr)));
                        for (size_t i = 0u; i < 6u; ++i) {
                            CHECK(s_out[i].canaries_intact());
                            CHECK(std::memcmp(s_ptrs[i], truth[i].data(), truth_len[i]) == 0);
                        }
                    }

                    // Verify ZERO encoder mutation across ALL const calls!
                    CHECK(enc.active_tier() == saved_tier);
                    CHECK(enc.emitted_repairs() == saved_emitted);
                }
            }
        }

        // All 7 host ISAs x BOTH PROT_NONE Head & Tail guard pages on const emit + guarded scratch
        // with full complement-poisoning and bit-exact payload comparison against Full reference!
        for (uint32_t K : {1u, 17u, 257u}) {
            const uint32_t max_r = FountainEncoder::max_repair_count(K);
            const uint32_t set_idxs[4] = {0u, (K < 256u) ? 256u : 1u, 70000u, max_r - 1u};
            for (size_t S : {size_t{1u}, size_t{3u}, size_t{17u}, size_t{37u},
                             size_t{63u}, size_t{65u}, size_t{1409u}}) {
                const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
                std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
                std::vector<const uint8_t*> sptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_deterministic(src[i].data(), S, i, 0x8200ull + S + K);
                    sptrs[i] = src[i].data();
                }
                // Ground-truth reference payloads
                std::vector<std::vector<uint8_t>> ref_set(4u, std::vector<uint8_t>(max_w, 0u));
                std::vector<size_t> ref_set_w(4u, 0u);
                std::vector<std::vector<uint8_t>> ref_bat(2u, std::vector<uint8_t>(max_w, 0u));
                std::vector<size_t> ref_bat_w(2u, 0u);
                {
                    Workspace rws(FountainEncoder::required_workspace_bytes(K, S));
                    Workspace rscr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                    FountainEncoder renc;
                    CHECK(is_ok(renc.reset(K, S, rws)));
                    CHECK(is_ok(renc.encode_block(sptrs.data())));
                    for (size_t i = 0u; i < 4u; ++i) {
                        CHECK(is_ok(renc.emit_repair(set_idxs[i], ref_set[i].data(), rscr, &ref_set_w[i])));
                        CHECK(ref_set_w[i] == FountainEncoder::repair_wire_bytes_for_index(S, K, set_idxs[i]));
                    }
                    for (uint32_t i = 0u; i < 2u; ++i) {
                        CHECK(is_ok(renc.emit_repair(i, ref_bat[i].data(), rscr, &ref_bat_w[i])));
                        CHECK(ref_bat_w[i] == FountainEncoder::repair_wire_bytes_for_index(S, K, i));
                    }
                }

                for (IsaLevel isa : isas) {
                    ScopedIsaOverride guard_isa(isa);
                    CHECK(guard_isa.applied());
                    for (GuardSide side : {GuardSide::Head, GuardSide::Tail}) {
                        GuardedBuf egb, sgb;
                        Workspace ews = make_guarded_external_ws(
                            egb, FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal),
                            side, 0u, 0xCCu);
                        const size_t sreq = std::max(
                            FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u),
                            FountainEncoder::required_emit_set_scratch_bytes(K, S, 4u, 1u));
                        Workspace sscr = make_guarded_external_ws(sgb, sreq, side, 0u, 0xCCu);
                        FountainEncoder enc;
                        CHECK(is_ok(enc.reset(K, S, ews, FountainCachePolicy::Minimal)));
                        CHECK(is_ok(enc.encode_block(sptrs.data())));
                        const FountainEncoder& cenc = std::as_const(enc);

                        // 1) Guarded emit_repair const (exact 0xFFFFFFFF)
                        GuardedBuf top_g(ref_set_w[3], side);
                        fill_complement(top_g.data(), ref_set[3].data(), ref_set_w[3]);
                        size_t w0 = 0u;
                        CHECK(is_ok(cenc.emit_repair(set_idxs[3], top_g.data(), sscr, &w0)));
                        CHECK(w0 == ref_set_w[3]);
                        CHECK(std::memcmp(top_g.data(), ref_set[3].data(), ref_set_w[3]) == 0);

                        // 2) Guarded emit_repair_batch const (indices 0, 1)
                        GuardedBuf b0_g(ref_bat_w[0], side), b1_g(ref_bat_w[1], side);
                        fill_complement(b0_g.data(), ref_bat[0].data(), ref_bat_w[0]);
                        fill_complement(b1_g.data(), ref_bat[1].data(), ref_bat_w[1]);
                        uint8_t* bptrs[2] = {b0_g.data(), b1_g.data()};
                        CHECK(is_ok(cenc.emit_repair_batch(0u, 2u, bptrs, sscr)));
                        CHECK(std::memcmp(b0_g.data(), ref_bat[0].data(), ref_bat_w[0]) == 0);
                        CHECK(std::memcmp(b1_g.data(), ref_bat[1].data(), ref_bat_w[1]) == 0);

                        // 3) Guarded emit_repair_set const (all 4 tiers/coords)
                        std::vector<GuardedBuf> rgs;
                        rgs.reserve(4u);
                        uint8_t* rptrs[4]{};
                        for (size_t i = 0u; i < 4u; ++i) {
                            rgs.emplace_back(ref_set_w[i], side);
                            fill_complement(rgs.back().data(), ref_set[i].data(), ref_set_w[i]);
                            rptrs[i] = rgs.back().data();
                        }
                        CHECK(is_ok(cenc.emit_repair_set(set_idxs, 4u, rptrs, sscr)));
                        for (size_t i = 0u; i < 4u; ++i) {
                            CHECK(std::memcmp(rptrs[i], ref_set[i].data(), ref_set_w[i]) == 0);
                        }
                    }
                }
            }
        }
    }

    // 8c. FountainDecoder::decode_block_stateless torture + R2-U4 4-Boundary Fusion + W1/W5+
    {
        // Hostile error & rollback matrix across unaligned entry residues {1, 7, 13, 63}
        {
            const uint32_t K = 17u;
            const size_t S = 37u;
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
            std::vector<const uint8_t*> sptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(src[i].data(), S, i, 0x8300ull);
                sptrs[i] = src[i].data();
            }
            Workspace ews(FountainEncoder::required_workspace_bytes(K, S));
            Workspace escr(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, ews)));
            CHECK(is_ok(enc.encode_block(sptrs.data())));
            std::vector<std::vector<uint8_t>> reps(6u, std::vector<uint8_t>(max_w));
            std::vector<size_t> rlens(6u);
            for (uint32_t r = 0u; r < 6u; ++r) {
                CHECK(is_ok(std::as_const(enc).emit_repair(r, reps[r].data(), escr, &rlens[r])));
            }

            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            std::vector<size_t> plens;
            for (uint32_t i = 4u; i < K; ++i) {
                pids.push_back(i);
                pptrs.push_back(src[i].data());
                plens.push_back(S);
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                pids.push_back(K + r);
                pptrs.push_back(reps[r].data());
                plens.push_back(rlens[r]);
            }

            const size_t dreq = FountainDecoder::required_workspace_bytes(K, S);
            FountainDecodeStats expected_ok_stats{};
            {
                Workspace ref_dws(dreq);
                std::vector<std::vector<uint8_t>> ref_out(K, std::vector<uint8_t>(S));
                std::vector<uint8_t*> ref_optrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_complement(ref_out[i].data(), src[i].data(), S);
                    ref_optrs[i] = ref_out[i].data();
                }
                CHECK(is_ok(FountainDecoder::decode_block_stateless(
                    K, S, pids.data(), pptrs.data(), plens.data(), K, ref_optrs.data(), ref_dws,
                    {}, {}, &expected_ok_stats)));
                CHECK(expected_ok_stats.k == K && expected_ok_stats.lost_source_count == 4u &&
                      expected_ok_stats.repair_used_count == 4u);
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(ref_out[i].data(), src[i].data(), S) == 0);
                }
            }
            FountainDecodeStats sentinel_stats{};
            sentinel_stats.regime = FountainDecodeRegime::RegimeC_Sparse;
            sentinel_stats.active_tier = Tier::Tier32;
            sentinel_stats.k = 0xDEADBEEFu;
            sentinel_stats.domain_t = 0x12345678u;
            sentinel_stats.lost_source_count = 0x11111111u;
            sentinel_stats.repair_used_count = 0x22222222u;
            sentinel_stats.dense_block_count = 0x33333333u;
            sentinel_stats.sparse_repair_count = 0x44444444u;
            sentinel_stats.max_coord = 0x55555555u;

            for (size_t res : {size_t{1u}, size_t{7u}, size_t{13u}, size_t{63u}}) {
                Workspace dws(dreq + res + 256u);
                uint8_t* pref = static_cast<uint8_t*>(dws.alloc_bytes(res, 1u));
                CHECK(pref != nullptr);
                std::memset(pref, 0xA5, res);
                const Workspace::Mark pre_mark = dws.mark();
                const size_t pre_used = dws.used();

                std::vector<CanaryBuf> out_c;
                out_c.reserve(K);
                std::vector<uint8_t*> optrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_c.emplace_back(S, 0xE1u);
                    optrs[i] = out_c.back().data();
                }

                auto check_rollback = [&](const FountainDecodeStats& st) {
                    CHECK(dws.used() == pre_used);
                    CHECK(dws.mark().generation == pre_mark.generation);
                    for (size_t b = 0u; b < pre_used; ++b) CHECK(dws.data()[b] == 0xA5u);
                    CHECK(fountain_stats_equal(st, sentinel_stats));
                    for (uint32_t i = 0u; i < K; ++i) {
                        CHECK(out_c[i].canaries_intact());
                        CHECK(out_c[i].payload_all_eq(0xE1u));
                    }
                };

                FountainDecodeStats st = sentinel_stats;
                // Invalid K, S, null arrays, 0 packets, K-1 packets, duplicate, out-of-domain, bad len, null lost
                CHECK(FountainDecoder::decode_block_stateless(
                          0u, S, pids.data(), pptrs.data(), plens.data(), K, optrs.data(), dws,
                          {}, {}, &st) == Status::InvalidArgument);
                check_rollback(st);
                CHECK(FountainDecoder::decode_block_stateless(
                          K, 0u, pids.data(), pptrs.data(), plens.data(), K, optrs.data(), dws,
                          {}, {}, &st) == Status::InvalidArgument);
                check_rollback(st);
                CHECK(FountainDecoder::decode_block_stateless(
                          K, S, nullptr, nullptr, nullptr, 0u, optrs.data(), dws,
                          {}, {}, &st) == Status::NeedMorePackets);
                check_rollback(st);
                CHECK(FountainDecoder::decode_block_stateless(
                          K, S, pids.data(), pptrs.data(), plens.data(), K - 1u, optrs.data(), dws,
                          {}, {}, &st) == Status::NeedMorePackets);
                check_rollback(st);
                CHECK(FountainDecoder::decode_block_stateless(
                          K, S, nullptr, pptrs.data(), plens.data(), K, optrs.data(), dws,
                          {}, {}, &st) == Status::InvalidArgument);
                check_rollback(st);
                CHECK(FountainDecoder::decode_block_stateless(
                          K, S, pids.data(), pptrs.data(), plens.data(), K, nullptr, dws,
                          {}, {}, &st) == Status::InvalidArgument);
                check_rollback(st);

                std::vector<uint32_t> dup_ids = pids;
                dup_ids[1] = dup_ids[0];
                CHECK(FountainDecoder::decode_block_stateless(
                          K, S, dup_ids.data(), pptrs.data(), plens.data(), K, optrs.data(), dws,
                          {}, {}, &st) == Status::DuplicatePacket);
                check_rollback(st);

                std::vector<uint32_t> ood_ids = pids;
                ood_ids[0] = std::numeric_limits<uint32_t>::max();  // invalid for non-pow2 K=17!
                CHECK(FountainDecoder::decode_block_stateless(
                          K, S, ood_ids.data(), pptrs.data(), plens.data(), K, optrs.data(), dws,
                          {}, {}, &st) == Status::CapacityExceeded);
                check_rollback(st);

                std::vector<size_t> bad_lens = plens;
                bad_lens[0] = S - 1u;
                CHECK(FountainDecoder::decode_block_stateless(
                          K, S, pids.data(), pptrs.data(), bad_lens.data(), K, optrs.data(), dws,
                          {}, {}, &st) == Status::InvalidSize);
                check_rollback(st);

                std::vector<uint8_t*> null_lost = optrs;
                null_lost[0] = nullptr;
                CHECK(FountainDecoder::decode_block_stateless(
                          K, S, pids.data(), pptrs.data(), plens.data(), K, null_lost.data(), dws,
                          {}, {}, &st) == Status::InvalidArgument);
                check_rollback(st);

                // Exact WorkspaceTooSmall (0 bytes, 128 bytes, and exact dreq - 1 boundary check)
                // verifying actual workspace used() AND mark().generation on EVERY workspace argument!
                {
                    Workspace zws(0u);
                    const Workspace::Mark z_mark = zws.mark();
                    CHECK(FountainDecoder::decode_block_stateless(
                              K, S, pids.data(), pptrs.data(), plens.data(), K, optrs.data(), zws,
                              {}, {}, &st) == Status::WorkspaceTooSmall);
                    CHECK(zws.used() == 0u && zws.mark().generation == z_mark.generation);
                    check_rollback(st);

                    Workspace hws(128u);
                    uint8_t* hp = static_cast<uint8_t*>(hws.alloc_bytes(res, 1u));
                    CHECK(hp != nullptr);
                    std::memset(hp, 0xA5, res);
                    const Workspace::Mark h_mark = hws.mark();
                    CHECK(FountainDecoder::decode_block_stateless(
                              K, S, pids.data(), pptrs.data(), plens.data(), K, optrs.data(), hws,
                              {}, {}, &st) == Status::WorkspaceTooSmall);
                    CHECK(hws.used() == res && hws.mark().generation == h_mark.generation);
                    for (size_t b = 0u; b < res; ++b) CHECK(hws.data()[b] == 0xA5u);
                    check_rollback(st);

                    std::vector<uint8_t> exact_b(dreq + res + 256u, 0xCCu);
                    const uintptr_t eb_addr = reinterpret_cast<uintptr_t>(exact_b.data());
                    uint8_t* const eb_base = reinterpret_cast<uint8_t*>(
                        (eb_addr + uintptr_t{kWorkspaceAlignment - 1u}) &
                        ~uintptr_t{kWorkspaceAlignment - 1u});
                    Workspace ews_dec = Workspace::from_external(eb_base, (dreq - 1u) + res);
                    CHECK(ews_dec.capacity() == (dreq - 1u) + res);
                    uint8_t* ep = static_cast<uint8_t*>(ews_dec.alloc_bytes(res, 1u));
                    CHECK(ep != nullptr);
                    std::memset(ep, 0xA5, res);
                    const Workspace::Mark e_mark = ews_dec.mark();
                    CHECK(ews_dec.used() == res && ews_dec.remaining() == dreq - 1u);
                    std::vector<CanaryBuf> out_m1;
                    out_m1.reserve(K);
                    std::vector<uint8_t*> optrs_m1(K);
                    for (uint32_t i = 0u; i < K; ++i) {
                        out_m1.emplace_back(S, 0x00u);
                        fill_complement(out_m1.back().data(), src[i].data(), S);
                        optrs_m1[i] = out_m1.back().data();
                    }
                    FountainDecodeStats st_m1 = sentinel_stats;
                    const Status sm1 = FountainDecoder::decode_block_stateless(
                        K, S, pids.data(), pptrs.data(), plens.data(), K, optrs_m1.data(), ews_dec,
                        {}, {}, &st_m1);
                    CHECK(sm1 == Status::WorkspaceTooSmall || sm1 == Status::Ok);
                    CHECK(ews_dec.used() == res && ews_dec.mark().generation == e_mark.generation);
                    for (size_t b = 0u; b < res; ++b) CHECK(ews_dec.data()[b] == 0xA5u);
                    if (sm1 == Status::WorkspaceTooSmall) {
                        CHECK(fountain_stats_equal(st_m1, sentinel_stats));
                        for (uint32_t i = 0u; i < K; ++i) {
                            CHECK(out_m1[i].canaries_intact());
                            for (size_t b = 0u; b < S; ++b) {
                                CHECK(out_m1[i].data()[b] == static_cast<uint8_t>(~src[i][b]));
                            }
                        }
                    } else {
                        CHECK(fountain_stats_equal(st_m1, expected_ok_stats));
                        for (uint32_t i = 0u; i < K; ++i) {
                            CHECK(out_m1[i].canaries_intact());
                            CHECK(std::memcmp(out_m1[i].data(), src[i].data(), S) == 0);
                        }
                    }
                }

                // Valid decode: complement-poison destinations first, verify prefix/mark rewind & full 9-field stats!
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_complement(out_c[i].data(), src[i].data(), S);
                }
                CHECK(is_ok(FountainDecoder::decode_block_stateless(
                    K, S, pids.data(), pptrs.data(), plens.data(), K, optrs.data(), dws,
                    {}, {}, &st)));
                CHECK(dws.used() == pre_used && dws.mark().generation == pre_mark.generation);
                for (size_t b = 0u; b < pre_used; ++b) CHECK(dws.data()[b] == 0xA5u);
                CHECK(fountain_stats_equal(st, expected_ok_stats));
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(out_c[i].canaries_intact());
                    CHECK(std::memcmp(out_c[i].data(), src[i].data(), S) == 0);
                }
            }

            // Cross-survivor swap {A,B}->{B,A} + partial +1 self-overlap + null survivors in decode_block_stateless
            {
                std::vector<uint8_t> slab(static_cast<size_t>(K) * (S + 16u) + 32u, 0x5Au);
                std::vector<uint32_t> spids;
                std::vector<const uint8_t*> spptrs;
                std::vector<uint8_t*> soptrs(K, nullptr);
                for (uint32_t i = 2u; i < K; ++i) {
                    const bool is_partial = (i >= K - 2u);
                    const bool is_null_surv = (i == 2u);
                    const uint32_t slot = (is_partial || is_null_surv || i == 3u)
                                              ? i
                                              : (((i - 4u) % 2u == 0u && i + 1u < K - 2u) ? (i + 1u)
                                                 : (((i - 4u) % 2u == 1u) ? (i - 1u) : i));
                    uint8_t* in_p = slab.data() + static_cast<size_t>(slot) * (S + 16u);
                    std::memcpy(in_p, src[i].data(), S);
                    spids.push_back(i);
                    spptrs.push_back(in_p);
                    if (is_null_surv) {
                        soptrs[i] = nullptr;
                    } else if (is_partial) {
                        soptrs[i] = in_p + 1u;
                    } else {
                        soptrs[i] = slab.data() + static_cast<size_t>(i) * (S + 16u);
                    }
                }
                for (uint32_t r = 0u; r < 2u; ++r) {
                    spids.push_back(K + r);
                    spptrs.push_back(reps[r].data());
                    soptrs[r] = slab.data() + static_cast<size_t>(r) * (S + 16u);
                }
                Workspace dws(dreq);
                CHECK(is_ok(FountainDecoder::decode_block_stateless(
                    K, S, spids.data(), spptrs.data(), nullptr, K, soptrs.data(), dws)));
                CHECK(dws.used() == 0u);
                for (uint32_t i = 0u; i < K; ++i) {
                    if (soptrs[i] != nullptr) {
                        CHECK(std::memcmp(soptrs[i], src[i].data(), S) == 0);
                    }
                }
            }
        }

        // R2-U4 4-Boundary Fusion RegimeB_Dense (K=1024 & K=4096, odd S=1409, 50% loss in Block 1)
        // + W1 decoupled 1D GF32 FFT & W5+ EvalWorkMode (K=1024, 48 scattered Tier-32 blocks incl. 0xFFFFFFFF)
        // across ALL 7 host ISAs with PROT_NONE guard pages!
        {
            const uint32_t K = 1024u;
            const size_t S = 1409u;
            const size_t wlen = align_up(S, 4u);
            const uint32_t max_r = FountainEncoder::max_repair_count(K);

            std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
            std::vector<const uint8_t*> sptrs(K);
            // Put boundary packets {0, 1, 511, 512, 1022, 1023} in tight GuardedBufs!
            std::vector<GuardedBuf> src_gb;
            src_gb.reserve(6u);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(src[i].data(), S, i, 0x8400ull);
                if (i == 0u || i == 1u || i == 511u || i == 512u || i == 1022u || i == 1023u) {
                    src_gb.emplace_back(S, (i & 1u) ? GuardSide::Head : GuardSide::Tail);
                    std::memcpy(src_gb.back().data(), src[i].data(), S);
                    sptrs[i] = src_gb.back().data();
                } else {
                    sptrs[i] = src[i].data();
                }
            }

            Workspace ews(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, ews, FountainCachePolicy::NoDfs)));
            CHECK(is_ok(enc.encode_block(sptrs.data())));
            const FountainEncoder& cenc = std::as_const(enc);

            // Prepare 512 Block-1 repairs (R2-U4) & 48 scattered Tier-32 repairs (W1 + W5+)
            std::vector<uint32_t> scat_idxs(48u);
            for (uint32_t r = 0u; r < 47u; ++r) {
                scat_idxs[r] = 65536u + r * 1024u + (r % 7u);  // 47 distinct Tier-32 blocks!
            }
            scat_idxs[47] = max_r - 1u;  // exact 0xFFFFFFFF coord!

            std::vector<std::vector<uint8_t>> ref_b1(512u, std::vector<uint8_t>(wlen));
            std::vector<std::vector<uint8_t>> ref_scat(48u, std::vector<uint8_t>(wlen));
            bool have_ref = false;

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            ScopedFountainDiag diag_guard;
#endif
            for (IsaLevel isa : isas) {
                ScopedIsaOverride guard_isa(isa);
                CHECK(guard_isa.applied());

                // 1) R2-U4 4-Boundary Fusion: 512 repairs in Block 1 -> RegimeB_Dense (k_s == 0, T*w_slab >= 256 KiB)
                std::vector<std::vector<uint8_t>> b1_rep(512u, std::vector<uint8_t>(wlen));
                std::vector<uint8_t*> b1_ptrs(512u);
                GuardedBuf r0_gb(wlen, GuardSide::Head), rlast_gb(wlen, GuardSide::Tail);
                for (uint32_t r = 0u; r < 512u; ++r) {
                    b1_ptrs[r] = (r == 0u) ? r0_gb.data()
                               : (r == 511u) ? rlast_gb.data()
                                             : b1_rep[r].data();
                    if (have_ref) {
                        fill_complement(b1_ptrs[r], ref_b1[r].data(), wlen);
                    }
                }
                {
                    GuardedBuf sgb;
                    Workspace sscr = make_guarded_external_ws(
                        sgb, FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u),
                        GuardSide::Tail, 0u, 0xCCu);
                    CHECK(is_ok(cenc.emit_repair_batch(0u, 512u, b1_ptrs.data(), sscr)));
                }
                if (!have_ref) {
                    for (uint32_t r = 0u; r < 512u; ++r) std::memcpy(ref_b1[r].data(), b1_ptrs[r], wlen);
                } else {
                    for (uint32_t r = 0u; r < 512u; ++r) {
                        CHECK(std::memcmp(b1_ptrs[r], ref_b1[r].data(), wlen) == 0);
                    }
                }

                std::vector<uint32_t> pids(K);
                std::vector<const uint8_t*> pptrs(K);
                for (uint32_t i = 0u; i < 512u; ++i) {
                    pids[i] = 512u + i;
                    pptrs[i] = sptrs[512u + i];
                }
                for (uint32_t r = 0u; r < 512u; ++r) {
                    pids[512u + r] = K + r;
                    pptrs[512u + r] = b1_ptrs[r];
                }
                std::vector<std::vector<uint8_t>> out(K, std::vector<uint8_t>(S, 0x00u));
                std::vector<uint8_t*> optrs(K);
                GuardedBuf o0_gb(S, GuardSide::Head), olast_gb(S, GuardSide::Tail);
                for (uint32_t i = 0u; i < K; ++i) {
                    optrs[i] = (i == 0u) ? o0_gb.data()
                             : (i == K - 1u) ? olast_gb.data()
                                             : out[i].data();
                    fill_complement(optrs[i], src[i].data(), S);
                }
                GuardedBuf dgb;
                Workspace dws = make_guarded_external_ws(
                    dgb, FountainDecoder::required_workspace_bytes(K, S), GuardSide::Tail, 0u, 0xCCu);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                const uint64_t compact_before = detail::fountain_diag_get(kDiagRegbCompact);
                const uint64_t fused_before = detail::fountain_diag_get(kDiagRegbFused4B);
#endif
                FountainDecodeStats st{};
                CHECK(is_ok(FountainDecoder::decode_block_stateless(
                    K, S, pids.data(), pptrs.data(), nullptr, K, optrs.data(), dws, {}, {}, &st)));
                CHECK(st.regime == FountainDecodeRegime::RegimeB_Dense);
                CHECK(st.sparse_repair_count == 0u && st.dense_block_count == 1u);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                CHECK(detail::fountain_diag_get(kDiagRegbCompact) == compact_before + 1u);
                CHECK(detail::fountain_diag_get(kDiagRegbFused4B) == fused_before + 1u);
#endif
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(optrs[i], src[i].data(), S) == 0);
                }

                // 2) W1 1D GF32 decoupled FFT + W5+ EvalWorkMode: 48 scattered Tier-32 blocks incl. 0xFFFFFFFF!
                std::vector<std::vector<uint8_t>> sc_rep(48u, std::vector<uint8_t>(wlen));
                std::vector<uint8_t*> sc_ptrs(48u);
                GuardedBuf sc0_gb(wlen, GuardSide::Head), sc47_gb(wlen, GuardSide::Tail);
                for (uint32_t r = 0u; r < 48u; ++r) {
                    sc_ptrs[r] = (r == 0u) ? sc0_gb.data()
                               : (r == 47u) ? sc47_gb.data()
                                            : sc_rep[r].data();
                    if (have_ref) {
                        fill_complement(sc_ptrs[r], ref_scat[r].data(), wlen);
                    }
                }
                {
                    GuardedBuf sgb;
                    Workspace sscr = make_guarded_external_ws(
                        sgb, FountainEncoder::required_emit_set_scratch_bytes(K, S, 48u, 1u),
                        GuardSide::Head, 0u, 0xCCu);
                    CHECK(is_ok(cenc.emit_repair_set(scat_idxs.data(), 48u, sc_ptrs.data(), sscr)));
                }
                if (!have_ref) {
                    for (uint32_t r = 0u; r < 48u; ++r) std::memcpy(ref_scat[r].data(), sc_ptrs[r], wlen);
                    have_ref = true;
                } else {
                    for (uint32_t r = 0u; r < 48u; ++r) {
                        CHECK(std::memcmp(sc_ptrs[r], ref_scat[r].data(), wlen) == 0);
                    }
                }

                // Complement-poison EVERY destination row before the sparse decode!
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_complement(optrs[i], src[i].data(), S);
                }
                pids.clear();
                pptrs.clear();
                for (uint32_t i = 48u; i < K; ++i) {
                    pids.push_back(i);
                    pptrs.push_back(sptrs[i]);
                }
                for (uint32_t r = 0u; r < 48u; ++r) {
                    pids.push_back(K + scat_idxs[r]);
                    pptrs.push_back(sc_ptrs[r]);
                }
                FountainConfig sp_cfg{};
                sp_cfg.direct_cauchy_max_erasures = 0u;
                sp_cfg.residual_fastpath_max_erasures = 0u;
                sp_cfg.sparse_direct_max_count = 0u;  // Force W1 + W5+ subproduct-tree RegimeC_Sparse!
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                const uint64_t mid_before = detail::fountain_diag_get(kDiagMidpointBypass);
                const uint64_t c2_before = detail::fountain_diag_get(kDiagSwapRatioC2);
#endif
                FountainDecodeStats sp_st{};
                CHECK(is_ok(FountainDecoder::decode_block_stateless(
                    K, S, pids.data(), pptrs.data(), nullptr, K, optrs.data(), dws, {}, sp_cfg, &sp_st)));
                CHECK(sp_st.regime == FountainDecodeRegime::RegimeC_Sparse);
                CHECK(sp_st.active_tier == Tier::Tier32 && sp_st.max_coord == 0xFFFFFFFFu);
                CHECK(sp_st.sparse_repair_count == 48u);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                const uint64_t mid_d = detail::fountain_diag_get(kDiagMidpointBypass) - mid_before;
                const uint64_t c2_d = detail::fountain_diag_get(kDiagSwapRatioC2) - c2_before;
                // Must genuinely execute C2 subproduct-tree (W1 + W5+ SwapRatioC2), never silently fall back!
                CHECK(c2_d == 1u && mid_d == 0u);
#endif
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(optrs[i], src[i].data(), S) == 0);
                }
            }
        }

        // K = 4096, S = 1409 (odd) R2-U4 4-Boundary Fusion across ALL host ISAs + PROT_NONE guard pages
        // on boundary inputs, contiguous repairs, outputs & external Workspace!
        {
            const uint32_t K = 4096u;
            const size_t S = 1409u;
            const size_t wlen = align_up(S, 4u);
            GuardedBuf src_flat_g(static_cast<size_t>(K) * S, GuardSide::Head);
            GuardedBuf src0_g(S, GuardSide::Tail), src_last_g(S, GuardSide::Head);
            std::vector<const uint8_t*> sptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = src_flat_g.data() + static_cast<size_t>(i) * S;
                fill_deterministic(p, S, i, 0x8500ull);
                if (i == 0u) {
                    std::memcpy(src0_g.data(), p, S);
                    sptrs[i] = src0_g.data();
                } else if (i == K - 1u) {
                    std::memcpy(src_last_g.data(), p, S);
                    sptrs[i] = src_last_g.data();
                } else {
                    sptrs[i] = p;
                }
            }
            GuardedBuf egb, esgb;
            Workspace ews = make_guarded_external_ws(
                egb, FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal),
                GuardSide::Tail, 0u, 0xCCu);
            Workspace escr = make_guarded_external_ws(
                esgb, FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u),
                GuardSide::Head, 0u, 0xCCu);
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, ews, FountainCachePolicy::Minimal)));
            CHECK(is_ok(enc.encode_block(sptrs.data())));

            GuardedBuf rep_flat_g(size_t{2048u} * wlen, GuardSide::Tail);
            std::vector<uint8_t*> rptrs(2048u);
            for (uint32_t r = 0u; r < 2048u; ++r) rptrs[r] = rep_flat_g.data() + static_cast<size_t>(r) * wlen;
            CHECK(is_ok(std::as_const(enc).emit_repair_batch(0u, 2048u, rptrs.data(), escr)));
            // Snapshot & complement-poison entire 2,048-row repair buffer, then re-emit to prove 0 skipped stores!
            std::vector<uint8_t> rep_ref(rep_flat_g.size());
            std::memcpy(rep_ref.data(), rep_flat_g.data(), rep_flat_g.size());
            fill_complement(rep_flat_g.data(), rep_ref.data(), rep_flat_g.size());
            CHECK(is_ok(std::as_const(enc).emit_repair_batch(0u, 2048u, rptrs.data(), escr)));
            CHECK(std::memcmp(rep_flat_g.data(), rep_ref.data(), rep_flat_g.size()) == 0);

            std::vector<uint32_t> pids(K);
            std::vector<const uint8_t*> pptrs(K);
            for (uint32_t i = 0u; i < 2048u; ++i) {
                pids[i] = 2048u + i;
                pptrs[i] = sptrs[2048u + i];
            }
            for (uint32_t r = 0u; r < 2048u; ++r) {
                pids[2048u + r] = K + r;
                pptrs[2048u + r] = rptrs[r];
            }
            GuardedBuf out_flat_g(static_cast<size_t>(K) * S, GuardSide::Tail);
            std::vector<uint8_t*> optrs(K);
            for (uint32_t i = 0u; i < K; ++i) optrs[i] = out_flat_g.data() + static_cast<size_t>(i) * S;

            GuardedBuf dgb;
            Workspace dws = make_guarded_external_ws(
                dgb, FountainDecoder::required_workspace_bytes(K, S), GuardSide::Tail, 0u, 0xCCu);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            ScopedFountainDiag diag_guard;
#endif
            for (IsaLevel isa : isas) {
                ScopedIsaOverride guard_isa(isa);
                CHECK(guard_isa.applied());
                fill_complement(out_flat_g.data(), src_flat_g.data(), src_flat_g.size());
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                const uint64_t compact_before = detail::fountain_diag_get(kDiagRegbCompact);
                const uint64_t fused_before = detail::fountain_diag_get(kDiagRegbFused4B);
#endif
                FountainDecodeStats st{};
                CHECK(is_ok(FountainDecoder::decode_block_stateless(
                    K, S, pids.data(), pptrs.data(), nullptr, K, optrs.data(), dws, {}, {}, &st)));
                CHECK(st.regime == FountainDecodeRegime::RegimeB_Dense);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                CHECK(detail::fountain_diag_get(kDiagRegbCompact) == compact_before + 1u);
                CHECK(detail::fountain_diag_get(kDiagRegbFused4B) == fused_before + 1u);
#endif
                CHECK(std::memcmp(out_flat_g.data(), src_flat_g.data(), src_flat_g.size()) == 0);
            }
        }
    }

    // 8d. Compact / Session / Relative Wire Headers (pointer-wrap, overlaps, non-canonical, guard pages)
    {
        // Mode 1: FountainPacketHeader M1-Var & session profiles
        {
            for (uint32_t tag = 0u; tag < 256u; ++tag) {
                const size_t sz = FountainPacketHeader::compact_encoded_size_from_tag(static_cast<uint8_t>(tag));
                if (((tag >> 4u) & 3u) == 3u) {
                    CHECK(sz == 0u);
                } else {
                    CHECK(sz >= FountainPacketHeader::kMinCompactBytes &&
                          sz <= FountainPacketHeader::kMaxCompactBytes);
                }
            }

            // Pointer-wrap & overlap checks (strict-aliasing & _GLIBCXX_DEBUG clean: never construct invalid std::span!)
            FountainPacketHeader h{};
            CHECK(FountainPacketHeader::make(0x1234u, 0x5678u, 257u, 1409u, h));
            CHECK(h.validate());
            size_t n = 0x9999u;
            CHECK(detail::fountain_check_disjoint_ranges(
                      &h, sizeof(h), make_wrap_ptr<uint8_t>(2u), 16u) == Status::InvalidSize);
            CHECK(detail::fountain_check_disjoint_ranges(
                      make_wrap_ptr<uint8_t>(2u), 16u, &h, sizeof(h)) == Status::InvalidSize);
            CHECK(h.serialize_compact(ByteSpan{}, n) == Status::InvalidArgument);
            CHECK(h.serialize_session_id4(ByteSpan{}) == Status::InvalidArgument);
            CHECK(h.serialize_session_blk16_id4(ByteSpan{}) == Status::InvalidArgument);
            CHECK(h.serialize_session_blk32_id4(ByteSpan{}) == Status::InvalidArgument);
            CHECK(FountainPacketHeader::deserialize_compact(ConstByteSpan{}, h, n) == Status::InvalidArgument);
            CHECK(FountainPacketHeader::deserialize_session_id4(ConstByteSpan{}, 0u, 16u, 64u, h) ==
                  Status::InvalidArgument);
            CHECK(n == 0x9999u);

            // Overlap: out aliases this, out aliases out_written
            // (C++20 strict object model: placement-new inside aligned uint8_t[] storage, form ByteSpan from raw array!)
            alignas(FountainPacketHeader) uint8_t h_raw[32]{};
            auto* h_obj = ::new (static_cast<void*>(h_raw)) FountainPacketHeader(h);
            CHECK(h_obj->serialize_compact(ByteSpan{h_raw + 4u, 16u}, n) == Status::InvalidArgument);
            alignas(size_t) uint8_t sz_raw[32]{};
            auto* sz_obj = ::new (static_cast<void*>(sz_raw)) size_t(0x9999u);
            CHECK(h.serialize_compact(ByteSpan{sz_raw, 16u}, *sz_obj) == Status::InvalidArgument);
            CHECK(*sz_obj == 0x9999u);

            // Non-canonical overlong encodings & reserved k_code == 3 & s_m1 == UINT32_MAX & k_m1 overflow
            FountainPacketHeader out_h{};
            size_t cons = 0x8888u;
            {
                // k_code == 3 reserved tag
                const uint8_t bad_kcode[16] = {0x30u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                CHECK(FountainPacketHeader::deserialize_compact(
                          ConstByteSpan{bad_kcode, sizeof(bad_kcode)}, out_h, cons) == Status::InvalidArgument);
                // Overlong blk_code == 1 with block_id == 0
                const uint8_t bad_blk[16] = {0x01u, 0x00u, 0x00u, 0x00u, 0x00u};
                CHECK(FountainPacketHeader::deserialize_compact(
                          ConstByteSpan{bad_blk, 5u}, out_h, cons) == Status::InvalidArgument);
                // Overlong pid_code == 1 with pid == 5 (< 256)
                const uint8_t bad_pid[16] = {0x04u, 0x05u, 0x00u, 0x00u, 0x00u};
                CHECK(FountainPacketHeader::deserialize_compact(
                          ConstByteSpan{bad_pid, 5u}, out_h, cons) == Status::InvalidArgument);
                // s_code == 3 with s_m1 == 0xFFFFFFFF (payload_bytes wraps to 0!)
                const uint8_t bad_s[16] = {0xC0u, 0x00u, 0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu};
                CHECK(FountainPacketHeader::deserialize_compact(
                          ConstByteSpan{bad_s, 7u}, out_h, cons) == Status::InvalidArgument);
                // k_code == 2 with k_m1 == 0xFFFFFF (k == 2^24 == kMaxDomainSize -> invalid!)
                const uint8_t bad_k[16] = {0x20u, 0x00u, 0xFFu, 0xFFu, 0xFFu, 0x00u};
                CHECK(FountainPacketHeader::deserialize_compact(
                          ConstByteSpan{bad_k, 6u}, out_h, cons) == Status::InvalidArgument);
                CHECK(cons == 0x8888u);
            }

            // Exact PROT_NONE guard-page round-trips across width boundaries + blk16 overflow
            static constexpr uint32_t kBlks[] = {0u, 1u, 255u, 256u, 65535u, 65536u, 0xFFFFFFFFu};
            for (uint32_t blk : kBlks) {
                FountainPacketHeader fh{blk, 0x10203u, 1024u, 1409u};
                const size_t need = fh.compact_serialized_size();
                CHECK(need >= 4u && need <= 16u);
                for (GuardSide side : {GuardSide::Head, GuardSide::Tail}) {
                    GuardedBuf gb(need, side);
                    size_t wr = 0u, rd = 0u;
                    CHECK(is_ok(fh.serialize_compact(ByteSpan{gb.data(), need}, wr)));
                    CHECK(wr == need);
                    FountainPacketHeader dec_h{};
                    CHECK(is_ok(FountainPacketHeader::deserialize_compact(
                        ConstByteSpan{gb.data(), need}, dec_h, rd)));
                    CHECK(rd == need && dec_h.block_id == fh.block_id && dec_h.packet_id == fh.packet_id &&
                          dec_h.k == fh.k && dec_h.payload_bytes == fh.payload_bytes);
                }
                // Session profiles: fresh destination per profile, verify exact LE wire bytes + round-trip!
                {
                    uint8_t id4_buf[4];
                    std::memset(id4_buf, 0xCC, sizeof(id4_buf));
                    CHECK(is_ok(fh.serialize_session_id4(ByteSpan{id4_buf, 4u})));
                    const uint8_t exp_id4[4] = {
                        static_cast<uint8_t>(fh.packet_id & 0xFFu),
                        static_cast<uint8_t>((fh.packet_id >> 8u) & 0xFFu),
                        static_cast<uint8_t>((fh.packet_id >> 16u) & 0xFFu),
                        static_cast<uint8_t>((fh.packet_id >> 24u) & 0xFFu),
                    };
                    CHECK(std::memcmp(id4_buf, exp_id4, 4u) == 0);
                    FountainPacketHeader dec_s{};
                    CHECK(is_ok(FountainPacketHeader::deserialize_session_id4(
                        ConstByteSpan{id4_buf, 4u}, fh.block_id, fh.k, fh.payload_bytes, dec_s)));
                    CHECK(dec_s.block_id == fh.block_id && dec_s.packet_id == fh.packet_id &&
                          dec_s.k == fh.k && dec_s.payload_bytes == fh.payload_bytes);
                }
                {
                    uint8_t b16_buf[6];
                    std::memset(b16_buf, 0xCC, sizeof(b16_buf));
                    if (blk > 0xFFFFu) {
                        CHECK(fh.serialize_session_blk16_id4(ByteSpan{b16_buf, 6u}) ==
                              Status::InvalidArgument);
                        for (uint8_t b : b16_buf) CHECK(b == 0xCCu);
                    } else {
                        CHECK(is_ok(fh.serialize_session_blk16_id4(ByteSpan{b16_buf, 6u})));
                        const uint8_t exp_b16[6] = {
                            static_cast<uint8_t>(fh.block_id & 0xFFu),
                            static_cast<uint8_t>((fh.block_id >> 8u) & 0xFFu),
                            static_cast<uint8_t>(fh.packet_id & 0xFFu),
                            static_cast<uint8_t>((fh.packet_id >> 8u) & 0xFFu),
                            static_cast<uint8_t>((fh.packet_id >> 16u) & 0xFFu),
                            static_cast<uint8_t>((fh.packet_id >> 24u) & 0xFFu),
                        };
                        CHECK(std::memcmp(b16_buf, exp_b16, 6u) == 0);
                        FountainPacketHeader dec_s{};
                        CHECK(is_ok(FountainPacketHeader::deserialize_session_blk16_id4(
                            ConstByteSpan{b16_buf, 6u}, fh.k, fh.payload_bytes, dec_s)));
                        CHECK(dec_s.block_id == fh.block_id && dec_s.packet_id == fh.packet_id &&
                              dec_s.k == fh.k && dec_s.payload_bytes == fh.payload_bytes);
                    }
                }
                {
                    uint8_t b32_buf[8];
                    std::memset(b32_buf, 0xCC, sizeof(b32_buf));
                    CHECK(is_ok(fh.serialize_session_blk32_id4(ByteSpan{b32_buf, 8u})));
                    const uint8_t exp_b32[8] = {
                        static_cast<uint8_t>(fh.block_id & 0xFFu),
                        static_cast<uint8_t>((fh.block_id >> 8u) & 0xFFu),
                        static_cast<uint8_t>((fh.block_id >> 16u) & 0xFFu),
                        static_cast<uint8_t>((fh.block_id >> 24u) & 0xFFu),
                        static_cast<uint8_t>(fh.packet_id & 0xFFu),
                        static_cast<uint8_t>((fh.packet_id >> 8u) & 0xFFu),
                        static_cast<uint8_t>((fh.packet_id >> 16u) & 0xFFu),
                        static_cast<uint8_t>((fh.packet_id >> 24u) & 0xFFu),
                    };
                    CHECK(std::memcmp(b32_buf, exp_b32, 8u) == 0);
                    FountainPacketHeader dec_s{};
                    CHECK(is_ok(FountainPacketHeader::deserialize_session_blk32_id4(
                        ConstByteSpan{b32_buf, 8u}, fh.k, fh.payload_bytes, dec_s)));
                    CHECK(dec_s.block_id == fh.block_id && dec_s.packet_id == fh.packet_id &&
                          dec_s.k == fh.k && dec_s.payload_bytes == fh.payload_bytes);
                }
            }
        }

        // Mode 2: RepairHeader (32B, M2-Var compact, M2-R relative) & StreamCompactFrame
        {
            RepairHeader rh{};
            rh.win_start = (uint64_t{1u} << 32u) + 7u;
            rh.win_end_exclusive = rh.win_start + 64u;
            rh.repair_seq = 99u;
            rh.repair_coord = stream_repair_coord(3u, StreamParityField::GF16, 1u);
            rh.flags = 0u;
            rh.reserved = 0u;
            CHECK(rh.validate() && rh.is_canonical_anchored_repair());

            // Pointer-wrap & empty-span rejection (strict-aliasing & _GLIBCXX_DEBUG clean!)
            size_t n = 0x5555u;
            CHECK(detail::stream_range_wraps(make_wrap_ptr<uint8_t>(4u), 32u));
            CHECK(detail::stream_check_disjoint_ranges3(
                      &rh, sizeof(rh), &rh, sizeof(rh), make_wrap_ptr<uint8_t>(2u), 14u) == Status::InvalidSize);
            CHECK(RepairHeader::deserialize(make_wrap_ptr<const uint8_t>(4u), rh) == Status::InvalidSize);
            CHECK(rh.serialize(ByteSpan{}) == Status::InvalidArgument);
            CHECK(RepairHeader::deserialize(ConstByteSpan{}, rh) == Status::InvalidArgument);
            CHECK(rh.serialize_compact(ByteSpan{}, n) == Status::InvalidArgument);
            CHECK(RepairHeader::deserialize_compact(ConstByteSpan{}, rh, n) == Status::InvalidArgument);
            CHECK(rh.serialize_relative(ByteSpan{}, n) == Status::InvalidArgument);
            CHECK(RepairHeader::deserialize_relative(ConstByteSpan{}, 0u, 100u, rh, n) == Status::InvalidArgument);
            CHECK(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{}) == 0u);
            CHECK(StreamCompactFrame::serialize_source(10u, ByteSpan{}, n) == Status::InvalidArgument);
            StreamCompactFrame scf{};
            CHECK(StreamCompactFrame::deserialize(ConstByteSpan{}, scf, n) == Status::InvalidArgument);
            CHECK(n == 0x5555u);

            // 3-way overlap rejection (C++20 strict object model: placement-new in aligned uint8_t[])
            alignas(RepairHeader) uint8_t rh_raw[64]{};
            auto* rh_obj = ::new (static_cast<void*>(rh_raw)) RepairHeader(rh);
            CHECK(rh_obj->serialize(ByteSpan{rh_raw + 8u, 32u}) == Status::InvalidArgument);
            CHECK(rh_obj->serialize_compact(ByteSpan{rh_raw + 8u, 14u}, n) == Status::InvalidArgument);
            CHECK(rh_obj->serialize_relative(ByteSpan{rh_raw + 8u, 7u}, n) == Status::InvalidArgument);
            alignas(size_t) uint8_t rsz_raw[32]{};
            auto* rsz_obj = ::new (static_cast<void*>(rsz_raw)) size_t(0x5555u);
            CHECK(rh.serialize_compact(ByteSpan{rsz_raw, 14u}, *rsz_obj) == Status::InvalidArgument);
            CHECK(*rsz_obj == 0x5555u);

            // Canonical vs non-canonical 0xC0 escape & reserved tags 0xC4..0xFF
            for (uint32_t t = 0xC4u; t <= 0xFFu; ++t) {
                uint8_t bad_frame[14]{};
                bad_frame[0] = static_cast<uint8_t>(t);
                CHECK(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{bad_frame, 14u}) == 0u);
                CHECK(StreamCompactFrame::deserialize(ConstByteSpan{bad_frame, 14u}, scf, n) ==
                      Status::InvalidArgument);
                CHECK(RepairHeader::deserialize_compact(ConstByteSpan{bad_frame, 14u}, rh, n) ==
                      Status::InvalidArgument);
            }
            // Reject canonical anchored repair smuggled inside 0xC0 escape!
            {
                uint8_t fake_c0[13]{};
                fake_c0[0] = 0xC0u;
                fake_c0[9] = 16u;  // win_len = 16 (GF16, bit15=0)
                fake_c0[11] = 0x00u;
                fake_c0[12] = 0x80u;  // coord = 0x8000 (canonical anchored!)
                RepairHeader tmp{};
                CHECK(RepairHeader::deserialize_compact(ConstByteSpan{fake_c0, 13u}, tmp, n) ==
                      Status::InvalidArgument);
            }
            // Valid 0xC0 escape (empty window) + PROT_NONE guard pages
            {
                RepairHeader empty_h{100u, 100u, 0u, stream_repair_coord(0u, StreamParityField::GF32, 0u),
                                     kRepairFlagParityGf32, 0u};
                CHECK(empty_h.validate() && !empty_h.is_canonical_anchored_repair());
                CHECK(empty_h.compact_serialized_size() == 14u);
                CHECK(empty_h.relative_serialized_size() == 0u);
                GuardedBuf gb(14u, GuardSide::Tail);
                size_t wr = 0u, rd = 0u;
                CHECK(is_ok(empty_h.serialize_compact(ByteSpan{gb.data(), 14u}, wr)));
                CHECK(wr == 14u);
                CHECK(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{gb.data(), 10u}) == 0u);
                CHECK(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{gb.data(), 11u}) == 14u);
                StreamCompactFrame out_f{};
                CHECK(is_ok(StreamCompactFrame::deserialize(ConstByteSpan{gb.data(), 14u}, out_f, rd)));
                CHECK(rd == 14u && out_f.kind == StreamCompactFrame::Kind::Repair &&
                      out_f.repair.win_start == 100u && out_f.repair.win_end_exclusive == 100u);
            }
            // M2-R relative boundary attacks (wrap across 2^18, span == 262144, reversed, 64-bit overflow)
            {
                RepairHeader r2{uint64_t{1u << 18u} + 5u, uint64_t{1u << 18u} + 37u, 0u,
                                stream_repair_coord(7u, StreamParityField::GF32, 3u),
                                kRepairFlagParityGf32, 0u};
                GuardedBuf gb(7u, GuardSide::Tail);
                size_t wr = 0u, rd = 0u;
                CHECK(is_ok(r2.serialize_relative(ByteSpan{gb.data(), 7u}, wr)));
                CHECK(wr == 7u);
                RepairHeader dec_r{};
                // Reversed [min, max]
                CHECK(RepairHeader::deserialize_relative(ConstByteSpan{gb.data(), 7u}, 100u, 99u, dec_r, rd) ==
                      Status::InvalidArgument);
                // Span == kRelativeMaxSpan (262,144) -> rejected!
                CHECK(RepairHeader::deserialize_relative(
                          ConstByteSpan{gb.data(), 7u}, 0u, RepairHeader::kRelativeMaxSpan, dec_r, rd) ==
                      Status::InvalidArgument);
                // Out-of-interval ws18 residue -> rejected!
                CHECK(RepairHeader::deserialize_relative(
                          ConstByteSpan{gb.data(), 7u}, uint64_t{1u << 18u} + 6u,
                          uint64_t{1u << 18u} + 100u, dec_r, rd) == Status::InvalidArgument);
                // Valid wrap across 2^18 boundary!
                CHECK(is_ok(RepairHeader::deserialize_relative(
                    ConstByteSpan{gb.data(), 7u}, uint64_t{1u << 18u} - 10u,
                    uint64_t{1u << 18u} + 20u, dec_r, rd)));
                CHECK(rd == 7u && dec_r.win_start == r2.win_start &&
                      dec_r.win_end_exclusive == r2.win_end_exclusive &&
                      dec_r.repair_coord == r2.repair_coord);
                // 64-bit ws + win_len overflow at stream.hpp:843:
                // Encode low 18 bits of (UINT64_MAX - 15) with win_len = 32 so delta == 985 <= span(1000)
                // passes the span check at :837, reconstructs ws = UINT64_MAX - 15, and triggers
                // `ws > UINT64_MAX - win_len` at :843!
                const uint64_t ov_ws18 = (std::numeric_limits<uint64_t>::max() - 15u) & 0x3FFFFull;
                RepairHeader r_ov{ov_ws18, ov_ws18 + 32u, 0u,
                                  stream_repair_coord(7u, StreamParityField::GF32, 3u),
                                  kRepairFlagParityGf32, 0u};
                GuardedBuf ov_gb(7u, GuardSide::Tail);
                size_t ov_wr = 0u, ov_rd = 0x7777u;
                CHECK(is_ok(r_ov.serialize_relative(ByteSpan{ov_gb.data(), 7u}, ov_wr)));
                CHECK(ov_wr == 7u);
                CHECK(RepairHeader::deserialize_relative(
                          ConstByteSpan{ov_gb.data(), 7u},
                          std::numeric_limits<uint64_t>::max() - 1000u,
                          std::numeric_limits<uint64_t>::max(), dec_r, ov_rd) ==
                      Status::InvalidArgument);
                CHECK(ov_rd == 0x7777u);
            }
            // StreamCompactFrame source boundary & overlong rejection
            {
                CHECK(StreamCompactFrame::source_serialized_size(kStreamMaxSequence + 1u) == 0u);
                uint8_t sbuf[9]{};
                CHECK(StreamCompactFrame::serialize_source(kStreamMaxSequence + 1u, ByteSpan{sbuf, 9u}, n) ==
                      Status::InvalidArgument);
                for (uint64_t seq : {uint64_t{0u}, uint64_t{0xFFFFFFFFu}, uint64_t{1u} << 32u,
                                     (uint64_t{1u} << 48u) - 1u, uint64_t{1u} << 48u, kStreamMaxSequence}) {
                    const size_t need = StreamCompactFrame::source_serialized_size(seq);
                    GuardedBuf gb(need, GuardSide::Tail);
                    size_t wr = 0u, rd = 0u;
                    CHECK(is_ok(StreamCompactFrame::serialize_source(seq, ByteSpan{gb.data(), need}, wr)));
                    CHECK(wr == need);
                    StreamCompactFrame out_f{};
                    CHECK(is_ok(StreamCompactFrame::deserialize(ConstByteSpan{gb.data(), need}, out_f, rd)));
                    CHECK(rd == need && out_f.kind == StreamCompactFrame::Kind::Source &&
                          out_f.source_seq == seq);
                }
                // Overlong 0xC2 encoding seq == 5 -> InvalidArgument
                const uint8_t overlong_src[7] = {0xC2u, 5u, 0, 0, 0, 0, 0};
                CHECK(StreamCompactFrame::deserialize(ConstByteSpan{overlong_src, 7u}, scf, n) ==
                      Status::InvalidArgument);
            }
        }
    }

    ++g_sections_passed;
    std::printf("  -> PASS\n");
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
// Section 10: Wave B-3D Hostile C ABI Torture (All 18 New Symbols + Framing,
//             Pool Refcount, Pointer-Wrap, Overlap Matrix, -1 B Scratch, Guard Pages)
// ============================================================================

void test_wave_b3d_hostile_c_abi_torture() {
#if !defined(SERVAL_ADVERSARIAL_HAS_C_ABI)
    std::printf("[10/11] Wave B-3D Hostile C ABI Torture... (skipped: serval_c not linked)\n");
    ++g_sections_skipped;
    return;
#else
    std::printf("[10/11] Wave B-3D Hostile C ABI Torture (Pool Refcount, Wrap, Overlaps, -1B Scratch, Guards, 7 ISAs)...\n");
    CHECK(serval_abi_version() == SERVAL_C_ABI_VERSION);

    // 10a. Shared serval_thread_pool_t* abuse, invalid num_threads, pointer-wrap & destroy-before-handle refcount!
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

        // Valid 0, 1, 4 thread pools
        for (uint32_t n : {0u, 1u, 4u}) {
            serval_thread_pool_t* p = nullptr;
            CHECK(serval_thread_pool_create(n, &p) == SERVAL_STATUS_OK && p != nullptr);
            CHECK(serval_thread_pool_num_threads(p) == ((n == 0u) ? 1u : n));
            CHECK(serval_thread_pool_destroy(p) == SERVAL_STATUS_OK);
        }

        // Destroy caller's pool BEFORE using & resetting all 4 attached handles!
        serval_thread_pool_t* shared_pool = nullptr;
        CHECK(serval_thread_pool_create(4u, &shared_pool) == SERVAL_STATUS_OK);
        CHECK(serval_thread_pool_num_threads(shared_pool) == 4u);

        serval_fountain_config_t fcfg{};
        serval_fountain_config_default(&fcfg);
        fcfg.num_threads = 1u;  // pool (4T) must override cfg.num_threads!
        serval_stream_config_t scfg{};
        serval_stream_config_default(&scfg);
        scfg.window_size = 32u;
        scfg.packet_bytes = 37u;
        scfg.num_threads = 1u;

        // Invalid cfg.num_threads == 129, bad W/S/enums, & pointer-wrap / cfg-overlap on create_with_pool!
        // Seed EVERY output handle pointer with a distinct non-null sentinel so we prove:
        //   - validation failures MUST set *out = nullptr
        //   - wrapped-config / cfg-overlap preflight failures MUST preserve *out untouched (serval_c.h:462)!
        {
            auto* const kSentFE = reinterpret_cast<serval_fountain_encoder_t*>(uintptr_t{0x1234u});
            auto* const kSentFD = reinterpret_cast<serval_fountain_decoder_t*>(uintptr_t{0x2345u});
            auto* const kSentSE = reinterpret_cast<serval_stream_encoder_t*>(uintptr_t{0x3456u});
            auto* const kSentSD = reinterpret_cast<serval_stream_decoder_t*>(uintptr_t{0x4567u});

            serval_fountain_config_t bad_fcfg = fcfg;
            bad_fcfg.num_threads = SERVAL_MAX_THREADS + 1u;
            serval_fountain_encoder_t* fe = kSentFE;
            serval_fountain_decoder_t* fd = kSentFD;
            CHECK(serval_fountain_encoder_create_with_pool(
                      16u, 37u, &bad_fcfg, SERVAL_FOUNTAIN_CACHE_FULL, shared_pool, &fe) ==
                  SERVAL_STATUS_INVALID_ARGUMENT && fe == nullptr);
            CHECK(serval_fountain_decoder_create_with_pool(16u, 37u, &bad_fcfg, shared_pool, &fd) ==
                  SERVAL_STATUS_INVALID_ARGUMENT && fd == nullptr);
            // Pointer-wrap cfg on create_with_pool -> INVALID_SIZE AND *out sentinel MUST survive!
            fe = kSentFE;
            fd = kSentFD;
            CHECK(serval_fountain_encoder_create_with_pool(
                      16u, 37u, make_wrap_ptr<serval_fountain_config_t>(4u),
                      SERVAL_FOUNTAIN_CACHE_FULL, shared_pool, &fe) == SERVAL_STATUS_INVALID_SIZE &&
                  fe == kSentFE);
            CHECK(serval_fountain_decoder_create_with_pool(
                      16u, 37u, make_wrap_ptr<serval_fountain_config_t>(4u),
                      shared_pool, &fd) == SERVAL_STATUS_INVALID_SIZE &&
                  fd == kSentFD);
            // Overlap cfg vs out_handle on ALL 4 *_create_with_pool constructors:
            // Seed the overlapping aligned slot with each handle's distinct non-null sentinel (non-zero on
            // both ILP32 and LP64!) and assert INVALID_ARGUMENT + full byte & sentinel preservation!
            {
                alignas(64) uint8_t ov_raw[128]{};
                uint8_t ov_snap[128]{};

                // (1) serval_fountain_encoder_create_with_pool
                std::memset(ov_raw, 0x5Au, sizeof(ov_raw));
                auto* ov_fcfg = ::new (static_cast<void*>(ov_raw)) serval_fountain_config_t{};
                serval_fountain_config_default(ov_fcfg);
                auto* ov_fe = ::new (static_cast<void*>(ov_raw + 8u)) serval_fountain_encoder_t*(kSentFE);
                std::memcpy(ov_snap, ov_raw, sizeof(ov_raw));
                CHECK(serval_fountain_encoder_create_with_pool(
                          16u, 37u, ov_fcfg, SERVAL_FOUNTAIN_CACHE_FULL, shared_pool, ov_fe) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(*ov_fe == kSentFE && std::memcmp(ov_raw, ov_snap, sizeof(ov_raw)) == 0);

                // (2) serval_fountain_decoder_create_with_pool
                std::memset(ov_raw, 0x5Au, sizeof(ov_raw));
                ov_fcfg = ::new (static_cast<void*>(ov_raw)) serval_fountain_config_t{};
                serval_fountain_config_default(ov_fcfg);
                auto* ov_fd = ::new (static_cast<void*>(ov_raw + 8u)) serval_fountain_decoder_t*(kSentFD);
                std::memcpy(ov_snap, ov_raw, sizeof(ov_raw));
                CHECK(serval_fountain_decoder_create_with_pool(
                          16u, 37u, ov_fcfg, shared_pool, ov_fd) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(*ov_fd == kSentFD && std::memcmp(ov_raw, ov_snap, sizeof(ov_raw)) == 0);

                // (3) serval_stream_encoder_create_with_pool
                std::memset(ov_raw, 0x5Au, sizeof(ov_raw));
                auto* ov_scfg = ::new (static_cast<void*>(ov_raw)) serval_stream_config_t{};
                *ov_scfg = scfg;
                auto* ov_se = ::new (static_cast<void*>(ov_raw + 8u)) serval_stream_encoder_t*(kSentSE);
                std::memcpy(ov_snap, ov_raw, sizeof(ov_raw));
                CHECK(serval_stream_encoder_create_with_pool(ov_scfg, shared_pool, ov_se) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(*ov_se == kSentSE && std::memcmp(ov_raw, ov_snap, sizeof(ov_raw)) == 0);

                // (4) serval_stream_decoder_create_with_pool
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

        // Bogus policy enum on create_with_pool & create_with_policy (non-null sentinel -> nullptr!)
        for (uint32_t bad_pol : {3u, 99u, std::numeric_limits<uint32_t>::max()}) {
            auto* fe = reinterpret_cast<serval_fountain_encoder_t*>(uintptr_t{0x5678u});
            CHECK(serval_fountain_encoder_create_with_pool(16u, 37u, &fcfg, bad_pol, shared_pool, &fe) ==
                  SERVAL_STATUS_INVALID_ARGUMENT && fe == nullptr);
            CHECK(serval_fountain_encoder_workspace_bytes_with_policy(16u, 37u, &fcfg, bad_pol) == 0u);
            CHECK(serval_fountain_encoder_emit_scratch_bytes_with_policy(16u, 37u, 1u, bad_pol) == 0u);
        }

        // Sole-owner refcount isolation: destroy caller's pool BEFORE use/reset/destroy with EACH
        // of the 4 handle types individually as the ONLY remaining pool owner!
        {
            std::vector<uint8_t> iso_src(16u * 37u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                fill_deterministic(iso_src.data() + static_cast<size_t>(i) * 37u, 37u, i, 0xA150ull);
            }
            uint8_t iso_rep[40]{};
            size_t iso_rw = 0u;

            // (1) Sole owner: serval_fountain_encoder_t
            {
                serval_thread_pool_t* sp = nullptr;
                CHECK(serval_thread_pool_create(4u, &sp) == SERVAL_STATUS_OK);
                serval_fountain_encoder_t* h = nullptr;
                serval_fountain_config_t c1 = fcfg;
                c1.num_threads = 1u;
                CHECK(serval_fountain_encoder_create_with_pool(
                          16u, 37u, &c1, SERVAL_FOUNTAIN_CACHE_NO_DFS, sp, &h) == SERVAL_STATUS_OK);
                CHECK(serval_thread_pool_destroy(sp) == SERVAL_STATUS_OK);  // h is SOLE owner!
                CHECK(serval_fountain_encoder_num_threads(h) == 4u);
                c1.num_threads = 2u;
                CHECK(serval_fountain_encoder_reset(h, 16u, 37u, nullptr) == SERVAL_STATUS_OK);
                CHECK(serval_fountain_encoder_reset(h, 16u, 37u, &c1) == SERVAL_STATUS_OK);
                CHECK(serval_fountain_encoder_num_threads(h) == 4u);
                CHECK(serval_fountain_encoder_encode_block_contiguous(
                          h, iso_src.data(), iso_src.size(), 37u) == SERVAL_STATUS_OK);
                CHECK(serval_fountain_encoder_emit_repair(
                          h, 0u, iso_rep, sizeof(iso_rep), &iso_rw) == SERVAL_STATUS_OK);
                CHECK(iso_rw == serval_fountain_repair_wire_bytes_for_index(37u, 16u, 0u));
                CHECK(serval_fountain_encoder_destroy(h) == SERVAL_STATUS_OK);
            }

            // (2) Sole owner: serval_fountain_decoder_t
            {
                serval_thread_pool_t* sp = nullptr;
                CHECK(serval_thread_pool_create(4u, &sp) == SERVAL_STATUS_OK);
                serval_fountain_decoder_t* h = nullptr;
                serval_fountain_config_t c1 = fcfg;
                c1.num_threads = 1u;
                CHECK(serval_fountain_decoder_create_with_pool(16u, 37u, &c1, sp, &h) == SERVAL_STATUS_OK);
                CHECK(serval_thread_pool_destroy(sp) == SERVAL_STATUS_OK);  // h is SOLE owner!
                CHECK(serval_fountain_decoder_num_threads(h) == 4u);
                c1.num_threads = 2u;
                CHECK(serval_fountain_decoder_reset(h, 16u, 37u, nullptr) == SERVAL_STATUS_OK);
                CHECK(serval_fountain_decoder_reset(h, 16u, 37u, &c1) == SERVAL_STATUS_OK);
                CHECK(serval_fountain_decoder_num_threads(h) == 4u);
                for (uint32_t i = 1u; i < 16u; ++i) {
                    CHECK(serval_fountain_decoder_add_packet(
                              h, i, iso_src.data() + static_cast<size_t>(i) * 37u, 37u) == SERVAL_STATUS_OK);
                }
                CHECK(serval_fountain_decoder_add_packet(h, 16u, iso_rep, iso_rw) == SERVAL_STATUS_OK);
                std::vector<uint8_t> out(iso_src.size());
                fill_complement(out.data(), iso_src.data(), iso_src.size());
                CHECK(serval_fountain_decoder_decode_contiguous(h, out.data(), out.size(), 37u) ==
                      SERVAL_STATUS_OK);
                CHECK(std::memcmp(out.data(), iso_src.data(), iso_src.size()) == 0);
                CHECK(serval_fountain_decoder_destroy(h) == SERVAL_STATUS_OK);
            }

            // (3) Sole owner: serval_stream_encoder_t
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
                CHECK(serval_thread_pool_destroy(sp) == SERVAL_STATUS_OK);  // h is SOLE owner!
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

            // (4) Sole owner: serval_stream_decoder_t
            {
                serval_thread_pool_t* sp = nullptr;
                CHECK(serval_thread_pool_create(4u, &sp) == SERVAL_STATUS_OK);
                serval_stream_decoder_t* h = nullptr;
                serval_stream_config_t s1 = scfg;
                s1.num_threads = 1u;
                CHECK(serval_stream_decoder_create_with_pool(&s1, nullptr, nullptr, sp, &h) == SERVAL_STATUS_OK);
                CHECK(serval_thread_pool_destroy(sp) == SERVAL_STATUS_OK);  // h is SOLE owner!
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

        serval_fountain_encoder_t* fenc = nullptr;
        serval_fountain_decoder_t* fdec = nullptr;
        serval_stream_encoder_t* senc = nullptr;
        serval_stream_decoder_t* sdec = nullptr;
        CHECK(serval_fountain_encoder_create_with_pool(
                  16u, 37u, &fcfg, SERVAL_FOUNTAIN_CACHE_NO_DFS, shared_pool, &fenc) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_decoder_create_with_pool(16u, 37u, &fcfg, shared_pool, &fdec) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_create_with_pool(&scfg, shared_pool, &senc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_create_with_pool(&scfg, nullptr, nullptr, shared_pool, &sdec) ==
              SERVAL_STATUS_OK);

        // Release caller's pool reference BEFORE using or resetting ANY attached handle!
        CHECK(serval_thread_pool_destroy(shared_pool) == SERVAL_STATUS_OK);
        shared_pool = nullptr;

        CHECK(serval_fountain_encoder_num_threads(fenc) == 4u);
        CHECK(serval_fountain_decoder_num_threads(fdec) == 4u);
        CHECK(serval_stream_encoder_num_threads(senc) == 4u);
        CHECK(serval_stream_decoder_num_threads(sdec) == 4u);

        // Reset with NULL AND reset with cfg.num_threads = 2 -> attached pool (4T) MUST persist!
        fcfg.num_threads = 2u;
        scfg.num_threads = 2u;
        CHECK(serval_fountain_encoder_reset(fenc, 16u, 37u, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_reset(fenc, 16u, 37u, &fcfg) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_decoder_reset(fdec, 16u, 37u, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_decoder_reset(fdec, 16u, 37u, &fcfg) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_reset(senc, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_reset(senc, &scfg) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_reset(sdec, nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_reset(sdec, &scfg, nullptr, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_num_threads(fenc) == 4u);
        CHECK(serval_fountain_decoder_num_threads(fdec) == 4u);
        CHECK(serval_stream_encoder_num_threads(senc) == 4u);
        CHECK(serval_stream_decoder_num_threads(sdec) == 4u);

        // Exercise actual work on all 4 post-pool-destroy handles!
        {
            std::vector<uint8_t> src(16u * 37u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                fill_deterministic(src.data() + static_cast<size_t>(i) * 37u, 37u, i, 0xA100ull);
            }
            CHECK(serval_fountain_encoder_encode_block_contiguous(fenc, src.data(), src.size(), 37u) ==
                  SERVAL_STATUS_OK);
            uint8_t rbuf[40]{};
            size_t rw = 0u;
            CHECK(serval_fountain_encoder_emit_repair(fenc, 0u, rbuf, sizeof(rbuf), &rw) == SERVAL_STATUS_OK);
            for (uint32_t i = 1u; i < 16u; ++i) {
                CHECK(serval_fountain_decoder_add_packet(fdec, i, src.data() + static_cast<size_t>(i) * 37u, 37u) ==
                      SERVAL_STATUS_OK);
            }
            CHECK(serval_fountain_decoder_add_packet(fdec, 16u, rbuf, rw) == SERVAL_STATUS_OK);
            std::vector<uint8_t> dec_out(16u * 37u, 0u);
            CHECK(serval_fountain_decoder_decode_contiguous(fdec, dec_out.data(), dec_out.size(), 37u) ==
                  SERVAL_STATUS_OK);
            CHECK(std::memcmp(dec_out.data(), src.data(), src.size()) == 0);

            for (uint32_t i = 0u; i < 16u; ++i) {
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

        CHECK(serval_fountain_encoder_destroy(fenc) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_decoder_destroy(fdec) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_destroy(senc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_destroy(sdec) == SERVAL_STATUS_OK);
    }

    // 10b. Wave B-3D sizing helpers overflow/invalid + exact -1 B scratch + alignment residues {1,7,13,63}
    //      + pointer-wrap (UINTPTR_MAX - k) + EVERY overlap permutation (read-only preflight verification!)
    {
        // Sizing overflow & invalid bounds
        for (uint32_t bad_k : {0u, uint32_t{SERVAL_FOUNTAIN_MAX_K + 1u}, std::numeric_limits<uint32_t>::max()}) {
            CHECK(serval_fountain_encoder_const_emit_scratch_bytes(bad_k, 64u, 1u) == 0u);
            CHECK(serval_fountain_encoder_const_emit_batch_scratch_bytes(bad_k, 64u, 4u, 1u) == 0u);
            CHECK(serval_fountain_encoder_const_emit_set_scratch_bytes(bad_k, 64u, 4u, 1u) == 0u);
            CHECK(serval_fountain_decode_block_scratch_bytes(bad_k, 64u, bad_k, nullptr, 1u) == 0u);
        }
        for (size_t bad_s : {size_t{0u}, std::numeric_limits<size_t>::max(),
                             std::numeric_limits<size_t>::max() - 3u}) {
            CHECK(serval_fountain_encoder_const_emit_scratch_bytes(16u, bad_s, 1u) == 0u);
            CHECK(serval_fountain_encoder_const_emit_batch_scratch_bytes(16u, bad_s, 4u, 1u) == 0u);
            CHECK(serval_fountain_encoder_const_emit_set_scratch_bytes(16u, bad_s, 4u, 1u) == 0u);
            CHECK(serval_fountain_decode_block_scratch_bytes(16u, bad_s, 16u, nullptr, 1u) == 0u);
        }
        CHECK(serval_fountain_encoder_const_emit_scratch_bytes(
                  SERVAL_FOUNTAIN_MAX_K, std::numeric_limits<size_t>::max() / 16u, 64u) == 0u);
        CHECK(serval_fountain_encoder_const_emit_batch_scratch_bytes(16u, 37u, 0u, 1u) >= 64u);
        CHECK(serval_fountain_encoder_const_emit_set_scratch_bytes(16u, 37u, 0u, 1u) == 0u);
        CHECK(serval_fountain_decode_block_scratch_bytes(16u, 37u, 0u, nullptr, 1u) ==
              serval_fountain_decode_block_scratch_bytes(16u, 37u, 16u, nullptr, 1u));
        {
            serval_fountain_config_t bad_cfg{};
            serval_fountain_config_default(&bad_cfg);
            bad_cfg.num_threads = SERVAL_MAX_THREADS + 1u;
            CHECK(serval_fountain_decode_block_scratch_bytes(16u, 37u, 16u, &bad_cfg, 1u) == 0u);
            CHECK(serval_fountain_decode_block_scratch_bytes(
                      16u, 37u, 16u, make_wrap_ptr<serval_fountain_config_t>(4u), 1u) == 0u);
        }

        const uint32_t K = 17u;
        const size_t S = 37u;
        const size_t max_w = serval_fountain_max_repair_wire_bytes(S);
        const uint32_t max_r = serval_fountain_max_repair_count(K);
        const uint32_t set_idxs[4] = {max_r - 1u, 0u, 256u, 70000u};

        std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
        std::vector<const uint8_t*> sptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(src[i].data(), S, i, 0xA200ull);
            sptrs[i] = src[i].data();
        }

        serval_thread_pool_t* pool = nullptr;
        CHECK(serval_thread_pool_create(2u, &pool) == SERVAL_STATUS_OK);
        serval_fountain_encoder_t* enc = nullptr;
        CHECK(serval_fountain_encoder_create_with_policy(
                  K, S, nullptr, SERVAL_FOUNTAIN_CACHE_FULL, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_encode_block(enc, sptrs.data(), K) == SERVAL_STATUS_OK);

        // Reference repairs (and warm mutable cache before const checks)
        std::vector<std::vector<uint8_t>> truth(4u, std::vector<uint8_t>(max_w, 0u));
        size_t truth_w[4]{};
        for (size_t i = 0u; i < 4u; ++i) {
            CHECK(serval_fountain_encoder_emit_repair(enc, set_idxs[i], truth[i].data(), max_w, &truth_w[i]) ==
                  SERVAL_STATUS_OK);
            CHECK(truth_w[i] == serval_fountain_repair_wire_bytes_for_index(S, K, set_idxs[i]) &&
                  truth_w[i] <= max_w);
        }
        std::vector<std::vector<uint8_t>> batch_truth(4u, std::vector<uint8_t>(max_w, 0u));
        uint8_t* bt_ptrs[4] = {batch_truth[0].data(), batch_truth[1].data(),
                               batch_truth[2].data(), batch_truth[3].data()};
        CHECK(serval_fountain_encoder_emit_repair_batch(enc, 0u, 4u, bt_ptrs, nullptr, nullptr) ==
              SERVAL_STATUS_OK);

        const serval_tier_t saved_tier = serval_fountain_encoder_active_tier(enc);
        const uint64_t saved_emit = serval_fountain_encoder_emitted_repairs(enc);

        const size_t req_one = serval_fountain_encoder_const_emit_scratch_bytes(K, S, 1u);
        const size_t req_bat = serval_fountain_encoder_const_emit_batch_scratch_bytes(K, S, 4u, 2u);
        const size_t req_set = serval_fountain_encoder_const_emit_set_scratch_bytes(K, S, 4u, 2u);
        const size_t req_dec = serval_fountain_decode_block_scratch_bytes(K, S, K, nullptr, 2u);
        const size_t req_dec2k = serval_fountain_decode_block_scratch_bytes(K, S, 2u * K, nullptr, 2u);
        CHECK(req_one >= 64u && req_bat >= 64u && req_set >= 64u && req_dec >= 64u && req_dec2k >= req_dec);

        // Alignment residues {1, 7, 13, 63} (exact address % 64 == off!):
        //   - Public contract (serval_c.h:640): `req` MUST succeed across EVERY residue!
        //   - At residue 1 (maximum forward alignment pad = 63, so min == req exactly!),
        //     `req - 1` MUST deterministically fail with SERVAL_STATUS_WORKSPACE_TOO_SMALL (0 bytes touched)!
        //   - NULL scratch + non-zero bytes -> INVALID_ARGUMENT; NULL + 0 -> heap fallback OK!
        for (size_t off : {size_t{1u}, size_t{7u}, size_t{13u}, size_t{63u}}) {
            // 1) emit_repair_const
            {
                std::vector<uint8_t> sc_buf(req_one + 256u, 0x5Au);
                uint8_t* const sc_p = aligned_at_residue(sc_buf, off);
                CanaryBuf out_c(max_w, 0xEEu);
                fill_complement(out_c.data(), truth[0].data(), truth_w[0]);
                size_t got_w = 0x7777u;

                // scratch == NULL && scratch_bytes != 0 -> INVALID_ARGUMENT
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, set_idxs[0], out_c.data(), max_w, &got_w, nullptr, 1u) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(got_w == 0x7777u);
                if (off == 1u) {
                    // At residue 1, pad == 63 so req_one - 1 is strictly 1 B short -> WORKSPACE_TOO_SMALL!
                    CHECK(serval_fountain_encoder_emit_repair_const(
                              enc, set_idxs[0], out_c.data(), max_w, &got_w, sc_p, req_one - 1u) ==
                          SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    CHECK(got_w == 0x7777u && out_c.canaries_intact());
                    for (uint8_t b : sc_buf) CHECK(b == 0x5Au);
                }
                // Public contract: req_one MUST succeed at every residue!
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, set_idxs[0], out_c.data(), max_w, &got_w, sc_p, req_one) ==
                      SERVAL_STATUS_OK);
                CHECK(got_w == truth_w[0] && got_w <= max_w && out_c.canaries_intact());
                CHECK(std::memcmp(out_c.data(), truth[0].data(), truth_w[0]) == 0);
                // scratch == NULL && scratch_bytes == 0 -> heap fallback OK!
                fill_complement(out_c.data(), truth[0].data(), truth_w[0]);
                got_w = 0x8888u;
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, set_idxs[0], out_c.data(), max_w, &got_w, nullptr, 0u) == SERVAL_STATUS_OK);
                CHECK(got_w == truth_w[0] && std::memcmp(out_c.data(), truth[0].data(), truth_w[0]) == 0);
            }

            // 2) emit_repair_batch[_contiguous]_const
            {
                std::vector<uint8_t> sc_buf(req_bat + 256u, 0x5Au);
                uint8_t* const sc_p = aligned_at_residue(sc_buf, off);
                std::vector<CanaryBuf> outs;
                outs.reserve(4u);
                uint8_t* optrs[4]{};
                size_t caps[4] = {max_w, max_w, max_w, max_w};
                size_t wr[4] = {0x11u, 0x22u, 0x33u, 0x44u};
                size_t exp_bw[4]{};
                for (int i = 0; i < 4; ++i) {
                    exp_bw[i] = serval_fountain_repair_wire_bytes_for_index(S, K, static_cast<uint32_t>(i));
                    CHECK(exp_bw[i] > 0u && exp_bw[i] <= max_w);
                    outs.emplace_back(max_w, 0xDDu);
                    optrs[i] = outs.back().data();
                    fill_complement(optrs[i], batch_truth[i].data(), exp_bw[i]);
                }
                CHECK(serval_fountain_encoder_emit_repair_batch_const(
                          enc, 0u, 4u, optrs, caps, wr, pool, nullptr, 1u) == SERVAL_STATUS_INVALID_ARGUMENT);
                if (off == 1u) {
                    const size_t ptr_short = req_bat - size_t{4u} * sizeof(void*) - 1u;
                    CHECK(serval_fountain_encoder_emit_repair_batch_const(
                              enc, 0u, 4u, optrs, caps, wr, pool, sc_p, ptr_short) ==
                          SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    for (uint8_t b : sc_buf) CHECK(b == 0x5Au);
                    CHECK(wr[0] == 0x11u && wr[1] == 0x22u && wr[2] == 0x33u && wr[3] == 0x44u);
                    // 7A-P2-04: public req_bat - 1 MUST deterministically fail with WORKSPACE_TOO_SMALL!
                    CHECK(serval_fountain_encoder_emit_repair_batch_const(
                              enc, 0u, 4u, optrs, caps, wr, pool, sc_p, req_bat - 1u) ==
                          SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    for (uint8_t b : sc_buf) CHECK(b == 0x5Au);
                    CHECK(wr[0] == 0x11u && wr[1] == 0x22u && wr[2] == 0x33u && wr[3] == 0x44u);
                }
                CHECK(serval_fountain_encoder_emit_repair_batch_const(
                          enc, 0u, 4u, optrs, caps, wr, pool, sc_p, req_bat) ==
                      SERVAL_STATUS_OK);
                for (int i = 0; i < 4; ++i) {
                    CHECK(wr[i] == exp_bw[i] && wr[i] <= max_w);
                    CHECK(outs[i].canaries_intact());
                    CHECK(std::memcmp(optrs[i], batch_truth[i].data(), exp_bw[i]) == 0);
                }

                // Contiguous form uses full req_bat (at residue 1, req_bat - 1 -> WORKSPACE_TOO_SMALL!)
                std::vector<uint8_t> sc_c(req_bat + 256u, 0x5Au);
                uint8_t* const sc_cp = aligned_at_residue(sc_c, off);
                CanaryBuf contig(4u * max_w + 64u, 0xCCu);
                uint8_t* const c_dst = contig.data() + (off % 16u);
                for (int i = 0; i < 4; ++i) {
                    fill_complement(c_dst + static_cast<size_t>(i) * max_w, batch_truth[i].data(), exp_bw[i]);
                }
                wr[0] = 0x11u; wr[1] = 0x22u; wr[2] = 0x33u; wr[3] = 0x44u;
                if (off == 1u) {
                    CHECK(serval_fountain_encoder_emit_repair_batch_contiguous_const(
                              enc, 0u, 4u, c_dst, 4u * max_w, max_w, wr, pool,
                              sc_cp, req_bat - 1u) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    for (uint8_t b : sc_c) CHECK(b == 0x5Au);
                    CHECK(wr[0] == 0x11u && wr[1] == 0x22u && wr[2] == 0x33u && wr[3] == 0x44u);
                }
                CHECK(serval_fountain_encoder_emit_repair_batch_contiguous_const(
                          enc, 0u, 4u, c_dst, 4u * max_w, max_w, wr, pool,
                          sc_cp, req_bat) == SERVAL_STATUS_OK);
                CHECK(contig.canaries_intact());
                for (int i = 0; i < 4; ++i) {
                    CHECK(wr[i] == exp_bw[i] && wr[i] <= max_w);
                    CHECK(std::memcmp(c_dst + static_cast<size_t>(i) * max_w,
                                      batch_truth[i].data(), exp_bw[i]) == 0);
                }
            }

            // 3) emit_repair_set[_contiguous]_const
            {
                std::vector<uint8_t> sc_buf(req_set + 256u, 0x5Au);
                uint8_t* const sc_p = aligned_at_residue(sc_buf, off);
                std::vector<CanaryBuf> outs;
                outs.reserve(4u);
                uint8_t* optrs[4]{};
                size_t wr[4] = {0x11u, 0x22u, 0x33u, 0x44u};
                for (int i = 0; i < 4; ++i) {
                    outs.emplace_back(max_w, 0xBBu);
                    optrs[i] = outs.back().data();
                    fill_complement(optrs[i], truth[i].data(), truth_w[i]);
                }
                if (off == 1u) {
                    const size_t ptr_short = req_set - size_t{4u} * sizeof(void*) - 1u;
                    CHECK(serval_fountain_encoder_emit_repair_set_const(
                              enc, set_idxs, 4u, optrs, nullptr, wr, pool, sc_p, ptr_short) ==
                          SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    for (uint8_t b : sc_buf) CHECK(b == 0x5Au);
                    CHECK(wr[0] == 0x11u && wr[1] == 0x22u && wr[2] == 0x33u && wr[3] == 0x44u);
                    // 7A-P2-04: public req_set - 1 MUST deterministically fail with WORKSPACE_TOO_SMALL!
                    CHECK(serval_fountain_encoder_emit_repair_set_const(
                              enc, set_idxs, 4u, optrs, nullptr, wr, pool, sc_p, req_set - 1u) ==
                          SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    for (uint8_t b : sc_buf) CHECK(b == 0x5Au);
                    CHECK(wr[0] == 0x11u && wr[1] == 0x22u && wr[2] == 0x33u && wr[3] == 0x44u);
                }
                CHECK(serval_fountain_encoder_emit_repair_set_const(
                          enc, set_idxs, 4u, optrs, nullptr, wr, pool, sc_p, req_set) ==
                      SERVAL_STATUS_OK);
                for (int i = 0; i < 4; ++i) {
                    CHECK(wr[i] == truth_w[i] && wr[i] <= max_w && outs[i].canaries_intact());
                    CHECK(std::memcmp(optrs[i], truth[i].data(), truth_w[i]) == 0);
                }
                std::vector<uint8_t> sc_sc(req_set + 256u, 0x5Au);
                uint8_t* const sc_scp = aligned_at_residue(sc_sc, off);
                CanaryBuf contig(4u * max_w + 64u, 0xAAu);
                for (int i = 0; i < 4; ++i) {
                    fill_complement(contig.data() + static_cast<size_t>(i) * max_w,
                                    truth[i].data(), truth_w[i]);
                }
                wr[0] = 0x11u; wr[1] = 0x22u; wr[2] = 0x33u; wr[3] = 0x44u;
                if (off == 1u) {
                    CHECK(serval_fountain_encoder_emit_repair_set_contiguous_const(
                              enc, set_idxs, 4u, contig.data(), 4u * max_w, max_w, wr, pool,
                              sc_scp, req_set - 1u) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    for (uint8_t b : sc_sc) CHECK(b == 0x5Au);
                    CHECK(wr[0] == 0x11u && wr[1] == 0x22u && wr[2] == 0x33u && wr[3] == 0x44u);
                }
                CHECK(serval_fountain_encoder_emit_repair_set_contiguous_const(
                          enc, set_idxs, 4u, contig.data(), 4u * max_w, max_w, wr, pool,
                          sc_scp, req_set) == SERVAL_STATUS_OK);
                CHECK(contig.canaries_intact());
                for (int i = 0; i < 4; ++i) {
                    CHECK(wr[i] == truth_w[i] && wr[i] <= max_w);
                    CHECK(std::memcmp(contig.data() + static_cast<size_t>(i) * max_w,
                                      truth[i].data(), truth_w[i]) == 0);
                }
            }

            // 4) serval_fountain_decode_block[_contiguous]
            {
                std::vector<uint32_t> pids;
                std::vector<const uint8_t*> pptrs;
                std::vector<size_t> plens;
                std::vector<uint8_t> pflat(static_cast<size_t>(K) * max_w, 0xFEu);
                for (uint32_t i = 4u; i < K; ++i) {
                    pids.push_back(i);
                    pptrs.push_back(src[i].data());
                    plens.push_back(S);
                    std::memcpy(pflat.data() + static_cast<size_t>(pids.size() - 1u) * max_w,
                                src[i].data(), S);
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    pids.push_back(K + set_idxs[r]);
                    pptrs.push_back(truth[r].data());
                    plens.push_back(truth_w[r]);
                    std::memcpy(pflat.data() + static_cast<size_t>(pids.size() - 1u) * max_w,
                                truth[r].data(), truth_w[r]);
                }

                std::vector<CanaryBuf> outs;
                outs.reserve(K);
                std::vector<uint8_t*> optrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    outs.emplace_back(S, 0xE2u);
                    optrs[i] = outs.back().data();
                    fill_complement(optrs[i], src[i].data(), S);
                }
                std::vector<uint8_t> sc_buf(req_dec + 256u, 0x5Au);
                uint8_t* const sc_p = aligned_at_residue(sc_buf, off);
                serval_fountain_decode_stats_t sent_st{};
                sent_st.regime = SERVAL_FOUNTAIN_REGIME_C_SPARSE;
                sent_st.active_tier = SERVAL_TIER_32;
                sent_st.k = 0xDEADBEEFu;
                sent_st.domain_t = 0x12345678u;
                sent_st.lost_source_count = 0x11111111u;
                sent_st.repair_used_count = 0x22222222u;
                sent_st.dense_block_count = 0x33333333u;
                sent_st.sparse_repair_count = 0x44444444u;
                sent_st.max_coord = 0x55555555u;
                sent_st.reserved = 0x66666666u;
                serval_fountain_decode_stats_t st = sent_st;

                auto check_outs_complement = [&]() {
                    for (uint32_t i = 0u; i < K; ++i) {
                        CHECK(outs[i].canaries_intact());
                        for (size_t b = 0u; b < S; ++b) {
                            CHECK(outs[i].data()[b] == static_cast<uint8_t>(~src[i][b]));
                        }
                    }
                };

                // NULL scratch with non-zero bytes -> INVALID_ARGUMENT (ALL 10 stats fields + outs untouched!)
                CHECK(serval_fountain_decode_block(
                          K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                          optrs.data(), K, pool, nullptr, 1u, &st) == SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(c_fountain_stats_equal(st, sent_st));
                check_outs_complement();
                // packet_count == 0 -> NEED_MORE_PACKETS (scratch, outs, & all 10 stats fields untouched!)
                CHECK(serval_fountain_decode_block(
                          K, S, nullptr, nullptr, nullptr, nullptr, 0u,
                          optrs.data(), K, pool, sc_p, req_dec, &st) ==
                      SERVAL_STATUS_NEED_MORE_PACKETS);
                CHECK(c_fountain_stats_equal(st, sent_st));
                check_outs_complement();
                for (uint8_t b : sc_buf) CHECK(b == 0x5Au);
                if (off == 1u) {
                    const size_t ptr_short = req_dec - size_t{2u} * static_cast<size_t>(K) * sizeof(void*) - 1u;
                    CHECK(serval_fountain_decode_block(
                              K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                              optrs.data(), K, pool, sc_p, ptr_short, &st) ==
                          SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    CHECK(c_fountain_stats_equal(st, sent_st));
                    check_outs_complement();
                    for (uint8_t b : sc_buf) CHECK(b == 0x5Au);
                    // 7A-P2-04: public req_dec - 1 MUST deterministically fail with WORKSPACE_TOO_SMALL!
                    CHECK(serval_fountain_decode_block(
                              K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                              optrs.data(), K, pool, sc_p, req_dec - 1u, &st) ==
                          SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    CHECK(c_fountain_stats_equal(st, sent_st));
                    check_outs_complement();
                    for (uint8_t b : sc_buf) CHECK(b == 0x5Au);
                }
                // Public contract: req_dec MUST succeed at every residue!
                CHECK(serval_fountain_decode_block(
                          K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                          optrs.data(), K, pool, sc_p, req_dec, &st) == SERVAL_STATUS_OK);
                CHECK(st.k == K && st.reserved == 0u && st.max_coord == 0xFFFFFFFFu);
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(outs[i].canaries_intact());
                    CHECK(std::memcmp(outs[i].data(), src[i].data(), S) == 0);
                }

                // Contiguous form uses full req_dec (at residue 1, req_dec - 1 -> WORKSPACE_TOO_SMALL!)
                std::vector<uint8_t> sc_c(req_dec + 256u, 0x5Au);
                uint8_t* const sc_cp = aligned_at_residue(sc_c, off);
                CanaryBuf out_flat(static_cast<size_t>(K) * S + 64u, 0xD3u);
                uint8_t* const o_dst = out_flat.data() + (off % 16u);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_complement(o_dst + static_cast<size_t>(i) * S, src[i].data(), S);
                }
                st = sent_st;
                if (off == 1u) {
                    CHECK(serval_fountain_decode_block_contiguous(
                              K, S, nullptr, pids.data(), pflat.data(), pflat.size(), max_w, plens.data(), K,
                              o_dst, static_cast<size_t>(K) * S, S, pool,
                              sc_cp, req_dec - 1u, &st) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    CHECK(c_fountain_stats_equal(st, sent_st));
                    for (uint8_t b : sc_c) CHECK(b == 0x5Au);
                    for (uint32_t i = 0u; i < K; ++i) {
                        for (size_t b = 0u; b < S; ++b) {
                            CHECK(o_dst[static_cast<size_t>(i) * S + b] == static_cast<uint8_t>(~src[i][b]));
                        }
                    }
                }
                CHECK(serval_fountain_decode_block_contiguous(
                          K, S, nullptr, pids.data(), pflat.data(), pflat.size(), max_w, plens.data(), K,
                          o_dst, static_cast<size_t>(K) * S, S, pool,
                          sc_cp, req_dec, &st) == SERVAL_STATUS_OK);
                CHECK(st.k == K && st.reserved == 0u && out_flat.canaries_intact());
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(o_dst + static_cast<size_t>(i) * S, src[i].data(), S) == 0);
                }
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_complement(out_flat.data() + static_cast<size_t>(i) * S, src[i].data(), S);
                }
                CHECK(serval_fountain_decode_block_contiguous(
                          K, S, nullptr, pids.data(), pflat.data(), pflat.size(), max_w, nullptr, K,
                          out_flat.data(), static_cast<size_t>(K) * S, 0u, nullptr,
                          nullptr, 0u, nullptr) == SERVAL_STATUS_OK);
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(out_flat.data() + static_cast<size_t>(i) * S, src[i].data(), S) == 0);
                }
            }
        }

        // Pointer-wrap (UINTPTR_MAX - k) attacks on EVERY Wave B-3D C ABI function!
        {
            uint8_t out_b[64]{};
            uint8_t* optrs_1[1] = {out_b};
            uint32_t pid0 = 0u;
            const uint8_t* p0 = src[0].data();
            size_t w0 = 0u;
            serval_fountain_decode_stats_t st{};
            for (size_t back : {size_t{0u}, size_t{1u}, size_t{3u}, size_t{7u}, size_t{15u}}) {
                const size_t back_u32 = back % sizeof(uint32_t);
                const size_t back_sz = back % sizeof(size_t);
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, make_wrap_ptr<uint8_t>(back), max_w, &w0, nullptr, 0u) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, out_b, max_w, make_wrap_ptr<size_t>(back_sz), nullptr, 0u) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, out_b, max_w, &w0, make_wrap_ptr<void>(back), req_one) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_encoder_emit_repair_batch_const(
                          enc, 0u, 1u, optrs_1, nullptr, nullptr, pool,
                          make_wrap_ptr<void>(back), req_bat) == SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_encoder_emit_repair_batch_contiguous_const(
                          enc, 0u, 1u, make_wrap_ptr<uint8_t>(back), max_w, max_w, nullptr, pool,
                          nullptr, 0u) == SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_encoder_emit_repair_set_const(
                          enc, make_wrap_ptr<uint32_t>(back_u32), 1u, optrs_1, nullptr, nullptr, pool,
                          nullptr, 0u) == SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_encoder_emit_repair_set_contiguous_const(
                          enc, &pid0, 1u, out_b, max_w, max_w, make_wrap_ptr<size_t>(back_sz), pool,
                          nullptr, 0u) == SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_decode_block(
                          1u, S, make_wrap_ptr<serval_fountain_config_t>(back), &pid0, &p0, nullptr, 1u,
                          optrs_1, 1u, pool, nullptr, 0u, &st) == SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_decode_block(
                          1u, S, nullptr, &pid0, &p0, nullptr, 1u, optrs_1, 1u, pool,
                          make_wrap_ptr<void>(back), req_dec, &st) == SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_decode_block(
                          1u, S, nullptr, &pid0, &p0, nullptr, 1u, optrs_1, 1u, pool,
                          nullptr, 0u, make_wrap_ptr<serval_fountain_decode_stats_t>(back)) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_decode_block_contiguous(
                          1u, S, nullptr, &pid0, make_wrap_ptr<uint8_t>(back), S, S, nullptr, 1u,
                          out_b, S, S, pool, nullptr, 0u, &st) == SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_fountain_decode_block_contiguous(
                          1u, S, nullptr, &pid0, src[0].data(), S, S, nullptr, 1u,
                          make_wrap_ptr<uint8_t>(back), S, S, pool, nullptr, 0u, &st) ==
                      SERVAL_STATUS_INVALID_SIZE);
            }
        }

        // 10c. Exhaustive Overlap Matrix (scratch vs enc/pool/cfg/out_stats/metadata/inputs/outputs)
        //      verifying READ-ONLY preflight: 0 bytes written to scratch, outputs, or out_stats!
        //      Uses a 64B-aligned byte base + placement-new for all in-arena typed metadata arrays!
        {
            const size_t arena_sz = std::max({req_one, req_bat, req_set, req_dec}) + 4096u;
            std::vector<uint8_t> arena(arena_sz + 128u, 0x5Au);
            uint8_t* const arena_base = aligned_at_residue(arena, 0u);
            auto reset_arena = [&]() { std::fill(arena.begin(), arena.end(), uint8_t{0x5Au}); };
            auto check_arena_untouched = [&]() {
                for (uint8_t b : arena) CHECK(b == 0x5Au);
            };

            // (i) scratch overlapping enc, pool, out_buf, out_written on emit_repair_const
            {
                uint8_t out_b[64];
                std::memset(out_b, 0x33, sizeof(out_b));
                size_t wr = 0x1111u;
                // scratch == enc, interior offset enc + 1, and straddling enc - 16!
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, out_b, max_w, &wr,
                          const_cast<void*>(static_cast<const void*>(enc)), req_one) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, out_b, max_w, &wr,
                          reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(enc) + 1u), req_one) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, out_b, max_w, &wr,
                          reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(enc) - 16u), req_one) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                // Short out_caps, null out_ptrs[0], out-of-range repair_idx, count==0, wraparound
                {
                    uint8_t out_b2[64]{}, out_b3[64]{};
                    uint8_t* bp2[3] = {out_b, out_b2, out_b3};
                    size_t short_caps[2] = {max_w, 1u};
                    uint8_t* null_ptrs[2] = {out_b, nullptr};
                    uint32_t bad_r[2] = {0u, max_r};
                    CHECK(serval_fountain_encoder_emit_repair_batch_const(
                              enc, 0u, 0u, nullptr, nullptr, nullptr, pool, nullptr, 0u) == SERVAL_STATUS_OK);
                    CHECK(serval_fountain_encoder_emit_repair_set_const(
                              enc, nullptr, 0u, nullptr, nullptr, nullptr, pool, nullptr, 0u) ==
                          SERVAL_STATUS_OK);
                    CHECK(serval_fountain_encoder_emit_repair_batch_const(
                              enc, std::numeric_limits<uint32_t>::max() - 1u, 3u, bp2, nullptr, nullptr,
                              pool, nullptr, 0u) == SERVAL_STATUS_CAPACITY_EXCEEDED);
                    CHECK(serval_fountain_encoder_emit_repair_batch_const(
                              enc, 0u, 2u, bp2, short_caps, nullptr, pool, nullptr, 0u) ==
                          SERVAL_STATUS_INVALID_SIZE);
                    CHECK(serval_fountain_encoder_emit_repair_batch_const(
                              enc, 0u, 2u, null_ptrs, nullptr, nullptr, pool, nullptr, 0u) ==
                          SERVAL_STATUS_INVALID_ARGUMENT);
                    CHECK(serval_fountain_encoder_emit_repair_set_const(
                              enc, bad_r, 2u, bp2, nullptr, nullptr, pool, nullptr, 0u) ==
                          SERVAL_STATUS_CAPACITY_EXCEEDED);
                }
                // scratch == pool on batch/set const!
                uint8_t* bp[1] = {out_b};
                CHECK(serval_fountain_encoder_emit_repair_batch_const(
                          enc, 0u, 1u, bp, nullptr, nullptr, pool,
                          static_cast<void*>(pool), req_bat) == SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(serval_fountain_encoder_emit_repair_set_const(
                          enc, set_idxs, 1u, bp, nullptr, nullptr, pool,
                          static_cast<void*>(pool), req_set) == SERVAL_STATUS_INVALID_ARGUMENT);
                // scratch overlapping out_buf & out_written (placement-new inside aligned arena_base!)
                reset_arena();
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, arena_base + 32u, max_w, &wr, arena_base, req_one) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                check_arena_untouched();
                CHECK(wr == 0x1111u);
                reset_arena();
                auto* wr_in_one = ::new (static_cast<void*>(arena_base + 64u)) size_t(0x2222u);
                std::vector<uint8_t> one_snap = arena;
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, out_b, max_w, wr_in_one,
                          arena_base, req_one) == SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == one_snap && *wr_in_one == 0x2222u);
                for (uint8_t b : out_b) CHECK(b == 0x33u);
                // out_buf overlapping out_written
                reset_arena();
                auto* wr_in_ob = ::new (static_cast<void*>(arena_base + 8u)) size_t(0x3333u);
                one_snap = arena;
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, 0u, arena_base, max_w, wr_in_ob, nullptr, 0u) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == one_snap && *wr_in_ob == 0x3333u);
            }

            // (ii) scratch overlapping repair_indices, out_caps, out_ptrs, out_written_lens on set/batch const
            //      verifying 0 bytes touched in scratch, outputs, AND external written-length arrays!
            {
                uint8_t out_a[64], out_b[64];
                std::memset(out_a, 0x44, sizeof(out_a));
                std::memset(out_b, 0x44, sizeof(out_b));
                uint8_t* ptrs2[2] = {out_a, out_b};
                size_t ext_caps2[2] = {max_w, max_w};
                size_t ext_wr2[2] = {0xAAAAu, 0xBBBBu};
                auto check_emit_outputs_untouched = [&]() {
                    for (uint8_t b : out_a) CHECK(b == 0x44u);
                    for (uint8_t b : out_b) CHECK(b == 0x44u);
                    CHECK(ext_wr2[0] == 0xAAAAu && ext_wr2[1] == 0xBBBBu);
                };

                // repair_indices inside scratch
                reset_arena();
                auto* idxs_in_sc = ::new (static_cast<void*>(arena_base + 128u)) uint32_t[2]{0u, 1u};
                std::vector<uint8_t> snap = arena;
                CHECK(serval_fountain_encoder_emit_repair_set_const(
                          enc, idxs_in_sc, 2u, ptrs2, ext_caps2, ext_wr2, pool, arena_base, req_set) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap);
                check_emit_outputs_untouched();

                // out_caps inside scratch (both batch & set!)
                reset_arena();
                auto* caps_in_sc = ::new (static_cast<void*>(arena_base + 192u)) size_t[2]{max_w, max_w};
                snap = arena;
                CHECK(serval_fountain_encoder_emit_repair_batch_const(
                          enc, 0u, 2u, ptrs2, caps_in_sc, ext_wr2, pool, arena_base, req_bat) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap);
                check_emit_outputs_untouched();
                CHECK(serval_fountain_encoder_emit_repair_set_const(
                          enc, set_idxs, 2u, ptrs2, caps_in_sc, ext_wr2, pool, arena_base, req_set) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap);
                check_emit_outputs_untouched();

                // out_written_lens inside scratch (both batch & set!)
                reset_arena();
                auto* wr_in_sc = ::new (static_cast<void*>(arena_base + 256u)) size_t[2]{0x1234u, 0x5678u};
                snap = arena;
                CHECK(serval_fountain_encoder_emit_repair_batch_const(
                          enc, 0u, 2u, ptrs2, ext_caps2, wr_in_sc, pool, arena_base, req_bat) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap);
                check_emit_outputs_untouched();
                CHECK(serval_fountain_encoder_emit_repair_set_const(
                          enc, set_idxs, 2u, ptrs2, ext_caps2, wr_in_sc, pool, arena_base, req_set) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap);
                check_emit_outputs_untouched();

                // Duplicate out_ptrs[0] == out_ptrs[1] (scratch is disjoint -> Phase 1 may use & scrub scratch,
                // while out_a & ext_wr2 MUST remain 100% untouched!)
                uint8_t* dup2[2] = {out_a, out_a};
                reset_arena();
                CHECK(serval_fountain_encoder_emit_repair_batch_const(
                          enc, 0u, 2u, dup2, ext_caps2, ext_wr2, pool, arena_base, req_bat) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                check_emit_outputs_untouched();

                // out_ptrs array itself inside scratch -> Phase 0 MUST reject before touching scratch!
                reset_arena();
                auto* ptrs_in_sc = ::new (static_cast<void*>(arena_base + 320u)) uint8_t*[2]{out_a, out_b};
                snap = arena;
                CHECK(serval_fountain_encoder_emit_repair_batch_const(
                          enc, 0u, 2u, ptrs_in_sc, ext_caps2, ext_wr2, pool, arena_base, req_bat) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap);
                check_emit_outputs_untouched();
            }

            // (iii) serval_fountain_decode_block[_contiguous]: scratch vs pool/cfg/out_stats/metadata/inputs/outputs
            //       AND out_stats vs cfg/inputs/outputs AND out_src_ptrs vs inputs/outputs!
            //       Verify ALL bytes of scratch, ALL output rows, AND ALL 10 fields of out_stats untouched!
            {
                std::vector<uint32_t> pids(K);
                std::vector<const uint8_t*> pptrs(K);
                std::vector<size_t> plens(K, S);
                for (uint32_t i = 0u; i < K; ++i) {
                    pids[i] = i;
                    pptrs[i] = src[i].data();
                }
                std::vector<std::vector<uint8_t>> outs(K, std::vector<uint8_t>(S, 0x77u));
                std::vector<uint8_t*> optrs(K);
                for (uint32_t i = 0u; i < K; ++i) optrs[i] = outs[i].data();

                serval_fountain_decode_stats_t sentinel_st{};
                sentinel_st.regime = SERVAL_FOUNTAIN_REGIME_C_SPARSE;
                sentinel_st.active_tier = SERVAL_TIER_32;
                sentinel_st.k = 0x13579BDFu;
                sentinel_st.domain_t = 0x2468ACE0u;
                sentinel_st.lost_source_count = 0x11111111u;
                sentinel_st.repair_used_count = 0x22222222u;
                sentinel_st.dense_block_count = 0x33333333u;
                sentinel_st.sparse_repair_count = 0x44444444u;
                sentinel_st.max_coord = 0x55555555u;
                sentinel_st.reserved = 0x66666666u;
                serval_fountain_decode_stats_t st = sentinel_st;

                auto check_decode_outputs_and_stats_untouched = [&](uint32_t start_row = 0u) {
                    CHECK(c_fountain_stats_equal(st, sentinel_st));
                    for (uint32_t i = start_row; i < K; ++i) {
                        for (uint8_t b : outs[i]) CHECK(b == 0x77u);
                    }
                };

                // scratch == pool
                CHECK(serval_fountain_decode_block(
                          K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                          optrs.data(), K, pool, static_cast<void*>(pool), req_dec, &st) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                check_decode_outputs_and_stats_untouched();

                // scratch vs cfg, out_stats, out_src_ptrs[0], packet_ptrs[0]
                reset_arena();
                auto* cfg_in_sc = ::new (static_cast<void*>(arena_base + 64u)) serval_fountain_config_t{};
                serval_fountain_config_default(cfg_in_sc);
                std::vector<uint8_t> snap = arena;
                CHECK(serval_fountain_decode_block(
                          K, S, cfg_in_sc, pids.data(), pptrs.data(), plens.data(), K,
                          optrs.data(), K, pool, arena_base, req_dec, &st) == SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap);
                check_decode_outputs_and_stats_untouched();

                reset_arena();
                auto* st_in_sc = ::new (static_cast<void*>(arena_base + 128u)) serval_fountain_decode_stats_t(sentinel_st);
                snap = arena;
                CHECK(serval_fountain_decode_block(
                          K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                          optrs.data(), K, pool, arena_base, req_dec, st_in_sc) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap && c_fountain_stats_equal(*st_in_sc, sentinel_st));
                check_decode_outputs_and_stats_untouched();

                // scratch overlapping out_src_ptrs[0] and packet_ptrs[0] -> Phase 0 MUST NOT touch scratch, outs, or stats!
                {
                    reset_arena();
                    std::vector<uint8_t*> sc_optrs = optrs;
                    sc_optrs[0] = arena_base + 256u;
                    CHECK(serval_fountain_decode_block(
                              K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                              sc_optrs.data(), K, pool, arena_base, req_dec, &st) ==
                          SERVAL_STATUS_INVALID_ARGUMENT);
                    check_arena_untouched();
                    check_decode_outputs_and_stats_untouched();

                    reset_arena();
                    std::vector<const uint8_t*> sc_pptrs = pptrs;
                    sc_pptrs[0] = arena_base + 256u;
                    CHECK(serval_fountain_decode_block(
                              K, S, nullptr, pids.data(), sc_pptrs.data(), plens.data(), K,
                              optrs.data(), K, pool, arena_base, req_dec, &st) ==
                          SERVAL_STATUS_INVALID_ARGUMENT);
                    check_arena_untouched();
                    check_decode_outputs_and_stats_untouched();
                }

                // out_src_ptrs[0] overlapping packet_ptrs[0] (C ABI strictly forbids ALL out/in overlap;
                // outs[1..K-1] & ALL 10 fields of st MUST stay untouched!)
                std::vector<uint8_t*> bad_optrs = optrs;
                bad_optrs[0] = const_cast<uint8_t*>(src[0].data());
                CHECK(serval_fountain_decode_block(
                          K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                          bad_optrs.data(), K, pool, arena_base, req_dec, &st) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                check_decode_outputs_and_stats_untouched(1u);

                // out_src_ptrs[0] == out_src_ptrs[1]
                bad_optrs = optrs;
                bad_optrs[1] = bad_optrs[0];
                CHECK(serval_fountain_decode_block(
                          K, S, nullptr, pids.data(), pptrs.data(), plens.data(), K,
                          bad_optrs.data(), K, pool, arena_base, req_dec, &st) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                check_decode_outputs_and_stats_untouched();

                // Contiguous: out_data overlapping packets_data, out_data overlapping out_stats,
                //             scratch overlapping packets_data & out_data!
                reset_arena();
                const size_t pbytes = static_cast<size_t>(K) * max_w;
                const size_t obytes = static_cast<size_t>(K) * S;
                CHECK(serval_fountain_decode_block_contiguous(
                          K, S, nullptr, pids.data(), arena_base, pbytes, max_w, plens.data(), K,
                          arena_base + 16u, obytes, S, pool, nullptr, 0u, &st) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                check_arena_untouched();
                check_decode_outputs_and_stats_untouched();
                reset_arena();
                const size_t st_off = align_up(pbytes + 80u, alignof(serval_fountain_decode_stats_t));
                auto* contig_st = ::new (static_cast<void*>(arena_base + st_off))
                    serval_fountain_decode_stats_t(sentinel_st);
                snap = arena;
                CHECK(serval_fountain_decode_block_contiguous(
                          K, S, nullptr, pids.data(), arena_base, pbytes, max_w, plens.data(), K,
                          arena_base + pbytes + 64u, obytes, S, pool, nullptr, 0u, contig_st) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(arena == snap && c_fountain_stats_equal(*contig_st, sentinel_st));
                reset_arena();
                CHECK(serval_fountain_decode_block_contiguous(
                          K, S, nullptr, pids.data(), arena_base + 256u, pbytes, max_w, plens.data(), K,
                          arena_base + req_dec + 256u, obytes, S, pool, arena_base, req_dec, &st) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                check_arena_untouched();
                check_decode_outputs_and_stats_untouched();
            }
        }

        // Verify ZERO encoder mutation across ALL const calls!
        CHECK(serval_fountain_encoder_active_tier(enc) == saved_tier);
        CHECK(serval_fountain_encoder_emitted_repairs(enc) == saved_emit);

        // Surplus packet_count = 2 * K on serval_fountain_decode_block with req_dec vs req_dec2k!
        {
            std::vector<uint32_t> pids2k;
            std::vector<const uint8_t*> pptrs2k;
            std::vector<size_t> plens2k;
            std::vector<std::vector<uint8_t>> r2k(2u * K, std::vector<uint8_t>(max_w));
            std::vector<size_t> rl2k(2u * K);
            for (uint32_t r = 0u; r < 2u * K; ++r) {
                CHECK(serval_fountain_encoder_emit_repair_const(
                          enc, r, r2k[r].data(), max_w, &rl2k[r], nullptr, 0u) == SERVAL_STATUS_OK);
                CHECK(rl2k[r] == serval_fountain_repair_wire_bytes_for_index(S, K, r) &&
                      rl2k[r] <= max_w);
            }
            for (uint32_t i = 4u; i < K; ++i) {
                pids2k.push_back(i);
                pptrs2k.push_back(src[i].data());
                plens2k.push_back(S);
            }
            for (uint32_t r = 0u; r < 2u * K - (K - 4u); ++r) {
                pids2k.push_back(K + r);
                pptrs2k.push_back(r2k[r].data());
                plens2k.push_back(rl2k[r]);
            }
            CHECK(pids2k.size() == 2u * K);
            CHECK(req_dec2k > req_dec);
            std::vector<uint8_t> pflat2k(size_t{2u} * K * max_w, 0xFEu);
            for (size_t i = 0u; i < pids2k.size(); ++i) {
                std::memcpy(pflat2k.data() + i * max_w, pptrs2k[i], plens2k[i]);
            }
            std::vector<uint8_t> out2k(static_cast<size_t>(K) * S);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_complement(out2k.data() + static_cast<size_t>(i) * S, src[i].data(), S);
            }
            std::vector<uint8_t> sc2k(req_dec2k + 256u, 0x5Au);
            uint8_t* const sc2k_p1 = aligned_at_residue(sc2k, 1u);

            // Contiguous surplus 2*K control at residue 1: exact req_dec2k - 1 -> WORKSPACE_TOO_SMALL,
            // exact req_dec2k -> OK with EVERY recovered row bit-exact!
            CHECK(serval_fountain_decode_block_contiguous(
                      K, S, nullptr, pids2k.data(), pflat2k.data(), pflat2k.size(), max_w,
                      plens2k.data(), 2u * K, out2k.data(), out2k.size(), S, pool,
                      sc2k_p1, req_dec2k - 1u, nullptr) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
            for (uint8_t b : sc2k) CHECK(b == 0x5Au);
            for (uint32_t i = 0u; i < K; ++i) {
                for (size_t b = 0u; b < S; ++b) {
                    CHECK(out2k[static_cast<size_t>(i) * S + b] == static_cast<uint8_t>(~src[i][b]));
                }
            }
            CHECK(serval_fountain_decode_block_contiguous(
                      K, S, nullptr, pids2k.data(), pflat2k.data(), pflat2k.size(), max_w,
                      plens2k.data(), 2u * K, out2k.data(), out2k.size(), S, pool,
                      sc2k_p1, req_dec2k, nullptr) == SERVAL_STATUS_OK);
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(out2k.data() + static_cast<size_t>(i) * S, src[i].data(), S) == 0);
            }

            // Pointer-form surplus 2*K control
            std::vector<std::vector<uint8_t>> outs(K, std::vector<uint8_t>(S));
            std::vector<uint8_t*> optrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_complement(outs[i].data(), src[i].data(), S);
                optrs[i] = outs[i].data();
            }
            CHECK(serval_fountain_decode_block(
                      K, S, nullptr, pids2k.data(), pptrs2k.data(), plens2k.data(), 2u * K,
                      optrs.data(), K, pool, sc2k_p1, req_dec2k, nullptr) == SERVAL_STATUS_OK);
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(outs[i].data(), src[i].data(), S) == 0);
            }
            // Corruptions on serval_fountain_decode_block: duplicate, OOD, bad len, null lost, out_count!=K
            std::vector<uint32_t> bad_ids = pids2k;
            bad_ids[1] = bad_ids[0];
            CHECK(serval_fountain_decode_block(
                      K, S, nullptr, bad_ids.data(), pptrs2k.data(), plens2k.data(), K,
                      optrs.data(), K, pool, sc2k.data(), req_dec2k, nullptr) ==
                  SERVAL_STATUS_DUPLICATE_PACKET);
            bad_ids = pids2k;
            bad_ids[0] = std::numeric_limits<uint32_t>::max();
            CHECK(serval_fountain_decode_block(
                      K, S, nullptr, bad_ids.data(), pptrs2k.data(), plens2k.data(), K,
                      optrs.data(), K, pool, sc2k.data(), req_dec2k, nullptr) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);
            std::vector<size_t> bad_lens = plens2k;
            bad_lens[0] = S - 1u;
            CHECK(serval_fountain_decode_block(
                      K, S, nullptr, pids2k.data(), pptrs2k.data(), bad_lens.data(), K,
                      optrs.data(), K, pool, sc2k.data(), req_dec2k, nullptr) == SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_fountain_decode_block(
                      K, S, nullptr, pids2k.data(), pptrs2k.data(), plens2k.data(), K,
                      optrs.data(), K - 1u, pool, sc2k_p1, req_dec2k, nullptr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            std::vector<uint8_t*> part_optrs = optrs;
            part_optrs[0] = nullptr;  // lost slot 0 is null -> INVALID_ARGUMENT!
            CHECK(serval_fountain_decode_block(
                      K, S, nullptr, pids2k.data(), pptrs2k.data(), plens2k.data(), K,
                      part_optrs.data(), K, pool, sc2k.data(), req_dec2k, nullptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            part_optrs[0] = outs[0].data();
            part_optrs[4] = nullptr;  // surviving slot 4 is null -> OK!
            CHECK(serval_fountain_decode_block(
                      K, S, nullptr, pids2k.data(), pptrs2k.data(), plens2k.data(), K,
                      part_optrs.data(), K, pool, sc2k.data(), req_dec2k, nullptr) == SERVAL_STATUS_OK);
        }

        CHECK(serval_fountain_encoder_destroy(enc) == SERVAL_STATUS_OK);
        CHECK(serval_thread_pool_destroy(pool) == SERVAL_STATUS_OK);
    }

    // 10d. C ABI OS mprotect(PROT_NONE) Head & Tail guard pages (inputs, outputs, AND raw caller scratch!)
    //      + 7-ISA parity across odd S in {1, 3, 17, 37, 63, 65, 1409} + C ABI framing attacks!
    {
        const std::vector<IsaLevel> isas = host_supported_isas();
        for (uint32_t K : {1u, 17u, 257u}) {
            const uint32_t max_r = serval_fountain_max_repair_count(K);
            const uint32_t e0 = (K == 1u) ? 1u : ((K == 17u) ? 4u : 8u);
            for (size_t S : {size_t{1u}, size_t{3u}, size_t{17u}, size_t{37u},
                             size_t{63u}, size_t{65u}, size_t{1409u}}) {
                const size_t max_w = serval_fountain_max_repair_wire_bytes(S);
                std::vector<uint8_t> src_flat(static_cast<size_t>(K) * S);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_deterministic(src_flat.data() + static_cast<size_t>(i) * S, S, i, 0xA400ull + K + S);
                }

                std::vector<uint8_t> ref_top(max_w, 0u);
                bool have_ref = false;

                for (IsaLevel isa : isas) {
                    ScopedIsaOverride guard_isa(isa);
                    CHECK(guard_isa.applied());
                    CHECK(serval_active_isa() == static_cast<serval_isa_t>(static_cast<uint8_t>(isa)));

                    for (GuardSide side : {GuardSide::Head, GuardSide::Tail}) {
                        serval_fountain_encoder_t* enc = nullptr;
                        CHECK(serval_fountain_encoder_create_with_policy(
                                  K, S, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL, &enc) == SERVAL_STATUS_OK);
                        GuardedBuf src_g(src_flat.size(), side);
                        std::memcpy(src_g.data(), src_flat.data(), src_flat.size());
                        CHECK(serval_fountain_encoder_encode_block_contiguous(
                                  enc, src_g.data(), src_g.size(), S) == SERVAL_STATUS_OK);

                        // Guarded exact-byte scratch & guarded output on emit_repair_const (0xFFFFFFFF coord!)
                        const size_t top_w = serval_fountain_repair_wire_bytes_for_index(S, K, max_r - 1u);
                        CHECK(top_w > 0u && top_w <= ref_top.size());
                        const size_t s1 = serval_fountain_encoder_const_emit_scratch_bytes(K, S, 1u);
                        GuardedBuf sc1_g(s1, side);
                        GuardedBuf top_g(top_w, side);
                        if (have_ref) {
                            fill_complement(top_g.data(), ref_top.data(), top_w);
                        } else {
                            std::memset(top_g.data(), 0xAA, top_w);
                        }
                        size_t wr_top = 0u;
                        CHECK(serval_fountain_encoder_emit_repair_const(
                                  enc, max_r - 1u, top_g.data(), top_w, &wr_top, sc1_g.data(), s1) ==
                              SERVAL_STATUS_OK);
                        CHECK(wr_top == top_w);
                        if (!have_ref) {
                            std::memcpy(ref_top.data(), top_g.data(), top_w);
                            have_ref = true;
                        } else {
                            CHECK(std::memcmp(top_g.data(), ref_top.data(), top_w) == 0);
                        }

                        // Guarded contiguous batch emit + guarded stateless contiguous decode!
                        const size_t sb = serval_fountain_encoder_const_emit_batch_scratch_bytes(K, S, e0, 1u);
                        GuardedBuf scb_g(sb, side);
                        GuardedBuf rep_g(static_cast<size_t>(e0) * max_w, side);
                        std::vector<size_t> rlens(e0, size_t{0x44u});
                        CHECK(serval_fountain_encoder_emit_repair_batch_contiguous_const(
                                  enc, 0u, e0, rep_g.data(), rep_g.size(), max_w, rlens.data(),
                                  nullptr, scb_g.data(), sb) == SERVAL_STATUS_OK);

                        std::vector<uint32_t> pids(K);
                        std::vector<size_t> plens(K);
                        GuardedBuf in_g(static_cast<size_t>(K) * max_w, side);
                        std::memset(in_g.data(), 0xFE, in_g.size());  // Poison odd-S slack!
                        for (uint32_t i = 0u; i < K - e0; ++i) {
                            pids[i] = e0 + i;
                            plens[i] = S;
                            std::memcpy(in_g.data() + static_cast<size_t>(i) * max_w,
                                        src_flat.data() + static_cast<size_t>(e0 + i) * S, S);
                        }
                        for (uint32_t r = 0u; r < e0; ++r) {
                            const size_t exp_rw = serval_fountain_repair_wire_bytes_for_index(S, K, r);
                            CHECK(rlens[r] == exp_rw && rlens[r] <= max_w);
                            pids[K - e0 + r] = K + r;
                            plens[K - e0 + r] = rlens[r];
                            std::memcpy(in_g.data() + static_cast<size_t>(K - e0 + r) * max_w,
                                        rep_g.data() + static_cast<size_t>(r) * max_w, rlens[r]);
                        }
                        const size_t sd = serval_fountain_decode_block_scratch_bytes(K, S, K, nullptr, 1u);
                        GuardedBuf scd_g(sd, side);
                        GuardedBuf out_g(static_cast<size_t>(K) * S, side);
                        fill_complement(out_g.data(), src_flat.data(), src_flat.size());
                        serval_fountain_decode_stats_t st{};
                        CHECK(serval_fountain_decode_block_contiguous(
                                  K, S, nullptr, pids.data(), in_g.data(), in_g.size(), max_w, plens.data(), K,
                                  out_g.data(), out_g.size(), S, nullptr, scd_g.data(), sd, &st) ==
                              SERVAL_STATUS_OK);
                        CHECK(st.k == K && st.reserved == 0u);
                        CHECK(std::memcmp(out_g.data(), src_flat.data(), src_flat.size()) == 0);

                        CHECK(serval_fountain_encoder_destroy(enc) == SERVAL_STATUS_OK);
                    }
                }
            }
        }

        // C ABI compact/session/relative framing hostile checks (wrap, overlap, invalid enums/tags)
        {
            CHECK(serval_isa_supported(static_cast<serval_isa_t>(8u)) == 0);
            CHECK(serval_isa_supported(static_cast<serval_isa_t>(std::numeric_limits<uint32_t>::max())) == 0);
            CHECK(serval_set_forced_isa(static_cast<serval_isa_t>(99u)) == SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_repair_wire_bytes(37u, 2u) == 0u);

            serval_fountain_packet_header_t fh{42u, 100u, 257u, 1409u};
            CHECK(serval_fountain_header_validate(&fh) == 1);
            CHECK(serval_fountain_header_validate(make_wrap_ptr<serval_fountain_packet_header_t>(2u)) == 0);
            size_t wr = 0u;
            CHECK(serval_fountain_header_serialize_compact(&fh, make_wrap_ptr<uint8_t>(2u), 16u, &wr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            uint8_t fbuf[16]{};
            CHECK(serval_fountain_header_serialize_compact(&fh, fbuf, 16u, &wr) == SERVAL_STATUS_OK);
            serval_fountain_packet_header_t fh2{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
            size_t rd = 0u;
            CHECK(serval_fountain_header_deserialize_compact(fbuf, wr, &fh2, &rd) == SERVAL_STATUS_OK);
            CHECK(rd == wr && fh2.block_id == fh.block_id && fh2.packet_id == fh.packet_id &&
                  fh2.k == fh.k && fh2.payload_bytes == fh.payload_bytes);

            // GF16 & GF32 relative framing round trips verifying ALL preserved fields + repair_seq == 0!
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
    }

    ++g_sections_passed;
    std::printf("  -> PASS\n");
#endif
}

// ============================================================================
// Section 11: Multi-Thread Hostile / Concurrent Abuse (Clang 20 TSan Torture!)
// ============================================================================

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
    std::printf("[11/11] Multi-Thread Hostile Concurrent Abuse (C++20 const/stateless + C ABI shared pool TSan)...\n");

    // 11a. C++20 8-thread concurrent const FountainEncoder + FountainDecoder::decode_block_stateless
    //      + shared ThreadPool(4), independently varying pool vs op, crossing parallel thresholds
    //      (K=257, S=2049, e0=65 strictly > 4*sqrt(257)=64 -> RegimeB_Dense on ALL ISAs, batch_n=32
    //      spanning 2 cosets x 2 full 256B tiles), complement-poisoning ALL outputs, verifying ALL K rows,
    //      and asserting genuine background worker participation on BOTH batch emit AND decode/set!
    {
        const uint32_t K = 257u;
        const size_t S = 2049u;
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const uint32_t e0 = 65u;
        const uint32_t batch_n = 32u;

        std::vector<std::vector<uint8_t>> src(K, std::vector<uint8_t>(S));
        std::vector<const uint8_t*> sptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(src[i].data(), S, i, 0xB100ull);
            sptrs[i] = src[i].data();
        }

        // Precompute ground-truth repairs (Tier 2 + Tier 3 + exact 0xFFFFFFFF horizon)
        const uint32_t set_idxs[4] = {0u, 17u, 70000u, max_r - 1u};
        std::vector<std::vector<uint8_t>> rep_truth(e0, std::vector<uint8_t>(max_w));
        std::vector<size_t> rep_w(e0, 0u);
        std::vector<std::vector<uint8_t>> set_truth(4u, std::vector<uint8_t>(max_w));
        std::vector<size_t> set_w(4u, 0u);
        {
            Workspace rws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace rscr(std::max(FountainEncoder::required_emit_scratch_bytes(K, S, 1u),
                                    FountainEncoder::required_emit_set_scratch_bytes(K, S, 4u, 1u)));
            FountainEncoder renc;
            CHECK(is_ok(renc.reset(K, S, rws)));
            CHECK(is_ok(renc.encode_block(sptrs.data())));
            for (uint32_t r = 0u; r < e0; ++r) {
                CHECK(is_ok(renc.emit_repair(r, rep_truth[r].data(), rscr, &rep_w[r])));
                CHECK(rep_w[r] == FountainEncoder::repair_wire_bytes_for_index(S, K, r) &&
                      rep_w[r] <= max_w);
            }
            for (size_t i = 0u; i < 4u; ++i) {
                CHECK(is_ok(renc.emit_repair(set_idxs[i], set_truth[i].data(), rscr, &set_w[i])));
                CHECK(set_w[i] == FountainEncoder::repair_wire_bytes_for_index(S, K, set_idxs[i]) &&
                      set_w[i] <= max_w);
            }
        }

        ThreadPool shared_tp(4u, AffinityPolicy::None);
        CountingPoolAdapter pool_adapter{};
        pool_adapter.inner = shared_tp.parallel_for_fn();
        const ParallelForFn shared_pfn = pool_adapter.fn();
        CountingPoolAdapter batch_adapter{};
        batch_adapter.inner = shared_tp.parallel_for_fn();
        const ParallelForFn batch_pfn = batch_adapter.fn();

        for (FountainCachePolicy pol : {FountainCachePolicy::Full, FountainCachePolicy::Minimal}) {
            pool_adapter.dispatches.store(0u, std::memory_order_relaxed);
            pool_adapter.worker_runs.store(0u, std::memory_order_relaxed);
            batch_adapter.dispatches.store(0u, std::memory_order_relaxed);
            batch_adapter.worker_runs.store(0u, std::memory_order_relaxed);

            Workspace ews(FountainEncoder::required_workspace_bytes(K, S, pol));
            FountainEncoder enc;
            CHECK(is_ok(enc.reset(K, S, ews, pol)));
            CHECK(is_ok(enc.encode_block(sptrs.data())));
            // Pre-warm mutable cache before publishing const view
            {
                Workspace wscr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol));
                std::vector<uint8_t> tmp(max_w);
                CHECK(is_ok(enc.emit_repair(0u, tmp.data(), wscr)));
            }
            const Tier saved_tier = enc.active_tier();
            const uint64_t saved_emit = enc.emitted_repairs();
            const FountainEncoder& cenc = std::as_const(enc);

            static constexpr uint32_t kWorkers = 8u;
            std::atomic<uint32_t> ready{0u};
            std::atomic<bool> go{false};
            std::vector<std::thread> threads;
            threads.reserve(kWorkers);

            for (uint32_t tid = 0u; tid < kWorkers; ++tid) {
                threads.emplace_back([&, tid]() {
                    const size_t s_one = FountainEncoder::required_const_emit_scratch_bytes(K, S, 4u);
                    const size_t s_set = FountainEncoder::required_emit_set_scratch_bytes(K, S, 4u, 4u);
                    const size_t s_dec = FountainDecoder::required_workspace_bytes(K, S, FountainConfig{}, 4u);
                    Workspace scr(std::max(s_one, s_set) + 128u);
                    Workspace dws(s_dec + 128u);
                    Workspace zws(0u);

                    std::vector<uint8_t> rbuf(max_w);
                    std::vector<std::vector<uint8_t>> bbufs(batch_n, std::vector<uint8_t>(max_w));
                    std::vector<uint8_t*> bp(batch_n);
                    for (uint32_t i = 0u; i < batch_n; ++i) bp[i] = bbufs[i].data();
                    std::vector<std::vector<uint8_t>> sbufs(4u, std::vector<uint8_t>(max_w));
                    uint8_t* sp[4] = {sbufs[0].data(), sbufs[1].data(), sbufs[2].data(), sbufs[3].data()};
                    std::vector<std::vector<uint8_t>> dec_out(K, std::vector<uint8_t>(S));
                    std::vector<uint8_t*> doptrs(K);
                    for (uint32_t i = 0u; i < K; ++i) doptrs[i] = dec_out[i].data();

                    std::vector<uint32_t> pids(K);
                    std::vector<const uint8_t*> pptrs(K);
                    for (uint32_t i = 0u; i < K - e0; ++i) {
                        pids[i] = e0 + i;
                        pptrs[i] = sptrs[e0 + i];
                    }
                    for (uint32_t r = 0u; r < e0; ++r) {
                        pids[K - e0 + r] = K + r;
                        pptrs[K - e0 + r] = rep_truth[r].data();
                    }

                    ready.fetch_add(1u, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }

                    // 18 iters = 3 full cycles of 6 ops; pool parity flips every cycle independently of op!
                    for (uint32_t iter = 0u; iter < 18u; ++iter) {
                        const bool use_pool = (((tid + (iter / 6u)) & 1u) != 0u);
                        const ParallelForFn pfn = use_pool ? shared_pfn : ParallelForFn{};
                        const ParallelForFn bpfn = use_pool ? batch_pfn : ParallelForFn{};
                        const uint32_t op = (tid + iter) % 6u;
                        if (op == 0u) {
                            fill_complement(rbuf.data(), set_truth[3].data(), set_w[3]);
                            size_t wn = 0u;
                            CHECK(is_ok(cenc.emit_repair(set_idxs[3], rbuf.data(), scr, &wn)));
                            CHECK(wn == set_w[3] &&
                                  std::memcmp(rbuf.data(), set_truth[3].data(), set_w[3]) == 0);
                        } else if (op == 1u) {
                            fill_complement(rbuf.data(), set_truth[2].data(), set_w[2]);
                            size_t wn = 0u;
                            CHECK(is_ok(cenc.emit_repair(set_idxs[2], ByteSpan{rbuf.data(), max_w}, scr, &wn)));
                            CHECK(wn == set_w[2] &&
                                  std::memcmp(rbuf.data(), set_truth[2].data(), set_w[2]) == 0);
                        } else if (op == 2u) {
                            for (uint32_t i = 0u; i < batch_n; ++i) {
                                fill_complement(bp[i], rep_truth[i].data(), rep_w[i]);
                            }
                            CHECK(is_ok(cenc.emit_repair_batch(0u, batch_n, bp.data(), scr, bpfn)));
                            for (uint32_t i = 0u; i < batch_n; ++i) {
                                CHECK(std::memcmp(bp[i], rep_truth[i].data(), rep_w[i]) == 0);
                            }
                        } else if (op == 3u) {
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                fill_complement(sp[i], set_truth[i].data(), set_w[i]);
                            }
                            CHECK(is_ok(cenc.emit_repair_set(set_idxs, 4u, sp, scr, pfn)));
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                CHECK(std::memcmp(sp[i], set_truth[i].data(), set_w[i]) == 0);
                            }
                        } else if (op == 4u) {
                            for (uint32_t i = 0u; i < K; ++i) {
                                fill_complement(dec_out[i].data(), src[i].data(), S);
                            }
                            FountainDecodeStats st{};
                            CHECK(is_ok(FountainDecoder::decode_block_stateless(
                                K, S, pids.data(), pptrs.data(), nullptr, K, doptrs.data(),
                                dws, pfn, FountainConfig{}, &st)));
                            CHECK(st.k == K && st.regime == FountainDecodeRegime::RegimeB_Dense &&
                                  dws.used() == 0u);
                            for (uint32_t i = 0u; i < K; ++i) {
                                CHECK(std::memcmp(dec_out[i].data(), src[i].data(), S) == 0);
                            }
                        } else {
                            // Hostile error returns interleaved concurrently!
                            CHECK(cenc.emit_repair(max_r, rbuf.data(), scr) == Status::CapacityExceeded);
                            CHECK(cenc.emit_repair(0u, rbuf.data(), zws) == Status::WorkspaceTooSmall);
                            CHECK(cenc.emit_repair(0u, static_cast<uint8_t*>(nullptr), scr) ==
                                  Status::InvalidArgument);
                            CHECK(FountainDecoder::decode_block_stateless(
                                      K, S, pids.data(), pptrs.data(), nullptr, K - 1u, doptrs.data(),
                                      dws, pfn) == Status::NeedMorePackets);
                            CHECK(FountainDecoder::decode_block_stateless(
                                      K, S, pids.data(), pptrs.data(), nullptr, K, doptrs.data(),
                                      zws, pfn) == Status::WorkspaceTooSmall);
                        }
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) < kWorkers) {
                std::this_thread::yield();
            }
            go.store(true, std::memory_order_release);
            for (std::thread& th : threads) th.join();

            // During the 8-thread storm, contending ThreadPool calls legitimately fall back to worker 0;
            // verify BOTH ops dispatched and background workers ran during the storm!
            CHECK(batch_adapter.dispatches.load(std::memory_order_relaxed) > 0u);
            CHECK(pool_adapter.dispatches.load(std::memory_order_relaxed) > 0u);
            CHECK((batch_adapter.worker_runs.load(std::memory_order_relaxed) +
                   pool_adapter.worker_runs.load(std::memory_order_relaxed)) > 0u);

            // Deterministically prove BOTH emit_repair_batch AND decode_block_stateless independently
            // cross parallel thresholds and execute on background workers (worker_id > 0) when uncontended!
            {
                batch_adapter.dispatches.store(0u, std::memory_order_relaxed);
                batch_adapter.worker_runs.store(0u, std::memory_order_relaxed);
                Workspace u_scr(FountainEncoder::required_const_emit_scratch_bytes(K, S, 4u) + 128u);
                std::vector<std::vector<uint8_t>> u_bufs(batch_n, std::vector<uint8_t>(max_w));
                std::vector<uint8_t*> u_bp(batch_n);
                for (uint32_t i = 0u; i < batch_n; ++i) {
                    u_bp[i] = u_bufs[i].data();
                    fill_complement(u_bp[i], rep_truth[i].data(), rep_w[i]);
                }
                CHECK(is_ok(cenc.emit_repair_batch(0u, batch_n, u_bp.data(), u_scr, batch_pfn)));
                CHECK(batch_adapter.dispatches.load(std::memory_order_relaxed) > 0u);
                CHECK(batch_adapter.worker_runs.load(std::memory_order_relaxed) > 0u);
                for (uint32_t i = 0u; i < batch_n; ++i) {
                    CHECK(std::memcmp(u_bp[i], rep_truth[i].data(), rep_w[i]) == 0);
                }

                pool_adapter.dispatches.store(0u, std::memory_order_relaxed);
                pool_adapter.worker_runs.store(0u, std::memory_order_relaxed);
                Workspace u_dws(FountainDecoder::required_workspace_bytes(K, S, FountainConfig{}, 4u) + 128u);
                std::vector<uint32_t> u_pids(K);
                std::vector<const uint8_t*> u_pptrs(K);
                for (uint32_t i = 0u; i < K - e0; ++i) {
                    u_pids[i] = e0 + i;
                    u_pptrs[i] = sptrs[e0 + i];
                }
                for (uint32_t r = 0u; r < e0; ++r) {
                    u_pids[K - e0 + r] = K + r;
                    u_pptrs[K - e0 + r] = rep_truth[r].data();
                }
                std::vector<std::vector<uint8_t>> u_out(K, std::vector<uint8_t>(S));
                std::vector<uint8_t*> u_optrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_complement(u_out[i].data(), src[i].data(), S);
                    u_optrs[i] = u_out[i].data();
                }
                FountainDecodeStats u_st{};
                CHECK(is_ok(FountainDecoder::decode_block_stateless(
                    K, S, u_pids.data(), u_pptrs.data(), nullptr, K, u_optrs.data(),
                    u_dws, shared_pfn, FountainConfig{}, &u_st)));
                CHECK(u_st.k == K && u_st.regime == FountainDecodeRegime::RegimeB_Dense);
                CHECK(pool_adapter.dispatches.load(std::memory_order_relaxed) > 0u);
                CHECK(pool_adapter.worker_runs.load(std::memory_order_relaxed) > 0u);
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(u_out[i].data(), src[i].data(), S) == 0);
                }
            }

            // Verify ZERO mutation on enc, then resume mutable emission cleanly!
            CHECK(enc.active_tier() == saved_tier);
            CHECK(enc.emitted_repairs() == saved_emit);
            Workspace mscr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol));
            std::vector<uint8_t> m_out(max_w);
            fill_complement(m_out.data(), rep_truth[1].data(), rep_w[1]);
            CHECK(is_ok(enc.emit_repair(1u, m_out.data(), mscr)));
            CHECK(std::memcmp(m_out.data(), rep_truth[1].data(), rep_w[1]) == 0);
        }
    }

#if defined(SERVAL_ADVERSARIAL_HAS_C_ABI)
    // 11b. C ABI 8-thread concurrent emit_*_const + serval_fountain_decode_block[_contiguous]
    //      + shared serval_thread_pool_t*(4) + per-thread shared & private Stream pairs + hostile errors!
    //      Pool selection varies independently of op; K=257, S=2049, e0=65 (RegimeB_Dense on ALL ISAs),
    //      batch_n=32 (2 cosets x 2 full 256B tiles); ALL outputs & Stream repairs complement-poisoned & verified!
    {
        const uint32_t K = 257u;
        const size_t S = 2049u;
        const size_t max_w = serval_fountain_max_repair_wire_bytes(S);
        const uint32_t max_r = serval_fountain_max_repair_count(K);
        const uint32_t e0 = 65u;
        const uint32_t batch_n = 32u;
        const uint32_t set_idxs[4] = {0u, 11u, 70000u, max_r - 1u};

        std::vector<uint8_t> src_flat(static_cast<size_t>(K) * S);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(src_flat.data() + static_cast<size_t>(i) * S, S, i, 0xB200ull);
        }

        serval_thread_pool_t* shared_pool = nullptr;
        CHECK(serval_thread_pool_create(4u, &shared_pool) == SERVAL_STATUS_OK);
        serval_fountain_encoder_t* enc = nullptr;
        CHECK(serval_fountain_encoder_create_with_policy(
                  K, S, nullptr, SERVAL_FOUNTAIN_CACHE_FULL, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_encode_block_contiguous(enc, src_flat.data(), src_flat.size(), S) ==
              SERVAL_STATUS_OK);

        std::vector<std::vector<uint8_t>> rep_truth(e0, std::vector<uint8_t>(max_w));
        std::vector<size_t> rep_w(e0, 0u);
        std::vector<std::vector<uint8_t>> set_truth(4u, std::vector<uint8_t>(max_w));
        std::vector<size_t> set_w(4u, 0u);
        for (uint32_t r = 0u; r < e0; ++r) {
            CHECK(serval_fountain_encoder_emit_repair(enc, r, rep_truth[r].data(), max_w, &rep_w[r]) ==
                  SERVAL_STATUS_OK);
            CHECK(rep_w[r] == serval_fountain_repair_wire_bytes_for_index(S, K, r) &&
                  rep_w[r] <= max_w);
        }
        for (size_t i = 0u; i < 4u; ++i) {
            CHECK(serval_fountain_encoder_emit_repair_const(
                      enc, set_idxs[i], set_truth[i].data(), max_w, &set_w[i], nullptr, 0u) ==
                  SERVAL_STATUS_OK);
            CHECK(set_w[i] == serval_fountain_repair_wire_bytes_for_index(S, K, set_idxs[i]) &&
                  set_w[i] <= max_w);
        }
        const serval_tier_t saved_tier = serval_fountain_encoder_active_tier(enc);
        const uint64_t saved_emit = serval_fountain_encoder_emitted_repairs(enc);

        static constexpr uint32_t kWorkers = 8u;
        std::atomic<uint32_t> ready{0u};
        std::atomic<bool> go{false};
        std::vector<std::thread> threads;
        threads.reserve(kWorkers);

        for (uint32_t tid = 0u; tid < kWorkers; ++tid) {
            threads.emplace_back([&, tid]() {
                const size_t s_one = serval_fountain_encoder_const_emit_scratch_bytes(K, S, 1u);
                const size_t s_bat = serval_fountain_encoder_const_emit_batch_scratch_bytes(K, S, batch_n, 4u);
                const size_t s_set = serval_fountain_encoder_const_emit_set_scratch_bytes(K, S, 4u, 4u);
                const size_t s_dec = serval_fountain_decode_block_scratch_bytes(K, S, K, nullptr, 4u);
                const size_t off = (tid * 13u + 1u) & 63u;
                std::vector<uint8_t> sc(std::max({s_one, s_bat, s_set, s_dec}) + 256u, 0x5Au);
                uint8_t* const sc_p = aligned_at_residue(sc, off);
                uint8_t* const sc_p1 = aligned_at_residue(sc, 1u);

                std::vector<uint8_t> rbuf(max_w);
                std::vector<uint8_t> bflat(static_cast<size_t>(batch_n) * max_w);
                std::vector<uint32_t> pids(K);
                std::vector<uint8_t> pflat(static_cast<size_t>(K) * max_w, 0xFEu);
                for (uint32_t i = 0u; i < K - e0; ++i) {
                    pids[i] = e0 + i;
                    std::memcpy(pflat.data() + static_cast<size_t>(i) * max_w,
                                src_flat.data() + static_cast<size_t>(e0 + i) * S, S);
                }
                for (uint32_t r = 0u; r < e0; ++r) {
                    pids[K - e0 + r] = K + r;
                    std::memcpy(pflat.data() + static_cast<size_t>(K - e0 + r) * max_w,
                                rep_truth[r].data(), rep_w[r]);
                }
                std::vector<uint8_t> out_flat(static_cast<size_t>(K) * S);

                // Per-thread shared-pool AND private 1T StreamEncoder/Decoder pairs + serial reference repair!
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

                // Precompute deterministic 8-packet stream + exact serial reference repair for this worker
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

                // 18 iters = 3 full cycles of 6 ops; pool selection flips independently of op!
                for (uint32_t iter = 0u; iter < 18u; ++iter) {
                    serval_thread_pool_t* p =
                        (((tid + (iter / 6u)) & 1u) != 0u) ? shared_pool : nullptr;
                    const uint32_t op = (tid + iter) % 6u;
                    if (op == 0u) {
                        fill_complement(rbuf.data(), set_truth[3].data(), set_w[3]);
                        size_t wn = 0u;
                        void* sp_ptr = ((iter & 2u) != 0u) ? static_cast<void*>(sc_p) : nullptr;
                        const size_t sp_len = (sp_ptr != nullptr) ? s_one : 0u;
                        CHECK(serval_fountain_encoder_emit_repair_const(
                                  enc, set_idxs[3], rbuf.data(), max_w, &wn, sp_ptr, sp_len) ==
                              SERVAL_STATUS_OK);
                        CHECK(wn == set_w[3] &&
                              std::memcmp(rbuf.data(), set_truth[3].data(), set_w[3]) == 0);
                        CHECK(serval_fountain_encoder_active_tier(enc) == saved_tier);
                        CHECK(serval_fountain_encoder_emitted_repairs(enc) == saved_emit);
                    } else if (op == 1u) {
                        for (uint32_t i = 0u; i < batch_n; ++i) {
                            fill_complement(bflat.data() + static_cast<size_t>(i) * max_w,
                                            rep_truth[i].data(), rep_w[i]);
                        }
                        CHECK(serval_fountain_encoder_emit_repair_batch_contiguous_const(
                                  enc, 0u, batch_n, bflat.data(), bflat.size(), max_w, nullptr, p,
                                  sc_p, s_bat) == SERVAL_STATUS_OK);
                        for (uint32_t i = 0u; i < batch_n; ++i) {
                            CHECK(std::memcmp(bflat.data() + static_cast<size_t>(i) * max_w,
                                              rep_truth[i].data(), rep_w[i]) == 0);
                        }
                    } else if (op == 2u) {
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            fill_complement(bflat.data() + static_cast<size_t>(i) * max_w,
                                            set_truth[i].data(), set_w[i]);
                        }
                        CHECK(serval_fountain_encoder_emit_repair_set_contiguous_const(
                                  enc, set_idxs, 4u, bflat.data(), size_t{4u} * max_w, max_w, nullptr, p,
                                  sc_p, s_set) == SERVAL_STATUS_OK);
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            CHECK(std::memcmp(bflat.data() + static_cast<size_t>(i) * max_w,
                                              set_truth[i].data(), set_w[i]) == 0);
                        }
                    } else if (op == 3u) {
                        fill_complement(out_flat.data(), src_flat.data(), src_flat.size());
                        serval_fountain_decode_stats_t st{};
                        void* sp_ptr = ((iter & 2u) != 0u) ? static_cast<void*>(sc_p) : nullptr;
                        const size_t sp_len = (sp_ptr != nullptr) ? s_dec : 0u;
                        CHECK(serval_fountain_decode_block_contiguous(
                                  K, S, nullptr, pids.data(), pflat.data(), pflat.size(), max_w,
                                  nullptr, K, out_flat.data(), out_flat.size(), S, p, sp_ptr, sp_len, &st) ==
                              SERVAL_STATUS_OK);
                        CHECK(st.k == K && st.regime == SERVAL_FOUNTAIN_REGIME_B_DENSE && st.reserved == 0u);
                        CHECK(std::memcmp(out_flat.data(), src_flat.data(), src_flat.size()) == 0);
                    } else if (op == 4u) {
                        // Exercise BOTH shared-pool and private 1T per-thread Stream pairs with
                        // complement-poisoned repair buffer checked against serial reference!
                        serval_stream_encoder_t* senc = (p != nullptr) ? senc_shared : senc_priv;
                        serval_stream_decoder_t* sdec = (p != nullptr) ? sdec_shared : sdec_priv;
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
                    } else {
                        // Hostile concurrent errors on shared const enc + shared pool!
                        CHECK(serval_fountain_encoder_emit_repair_const(
                                  enc, 0u, rbuf.data(), max_w, nullptr, sc_p1, s_one - 1u) ==
                              SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                        CHECK(serval_fountain_encoder_emit_repair_const(
                                  enc, max_r, rbuf.data(), max_w, nullptr, sc_p, s_one) ==
                              SERVAL_STATUS_CAPACITY_EXCEEDED);
                        CHECK(serval_fountain_encoder_emit_repair_const(
                                  enc, 0u, rbuf.data(), max_w, nullptr,
                                  const_cast<void*>(static_cast<const void*>(enc)), s_one) ==
                              SERVAL_STATUS_INVALID_ARGUMENT);
                        CHECK(serval_fountain_decode_block_contiguous(
                                  K, S, nullptr, pids.data(), pflat.data(), pflat.size(), max_w,
                                  nullptr, K - 1u, out_flat.data(), out_flat.size(), S, p,
                                  sc_p, s_dec, nullptr) == SERVAL_STATUS_NEED_MORE_PACKETS);
                        const size_t s_dec_1t =
                            serval_fountain_decode_block_scratch_bytes(K, S, K, nullptr, 1u);
                        const size_t s_dec_p = (p != nullptr) ? s_dec : s_dec_1t;
                        CHECK(serval_fountain_decode_block_contiguous(
                                  K, S, nullptr, pids.data(), pflat.data(), pflat.size(), max_w,
                                  nullptr, K, out_flat.data(), out_flat.size(), S, p,
                                  sc_p1, s_dec_p - 1u, nullptr) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
                    }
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

        CHECK(serval_fountain_encoder_active_tier(enc) == saved_tier);
        CHECK(serval_fountain_encoder_emitted_repairs(enc) == saved_emit);
        CHECK(serval_fountain_encoder_destroy(enc) == SERVAL_STATUS_OK);
        CHECK(serval_thread_pool_destroy(shared_pool) == SERVAL_STATUS_OK);
    }
#endif

    ++g_sections_passed;
    std::printf("  -> PASS\n");
}

}  // namespace

int main(int argc, char** argv) {
    static constexpr int kTotalSections = 11;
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
    if (only_section == 0 || only_section == 2) test_fountain_encoder_adversarial();
    if (only_section == 0 || only_section == 3) test_fountain_guard_pages_all_isas();
    if (only_section == 0 || only_section == 4) test_fountain_decoder_adversarial();
    if (only_section == 0 || only_section == 5) test_stream_adversarial();
    if (only_section == 0 || only_section == 6) test_asymmetric_thread_counts();
    if (only_section == 0 || only_section == 7) test_stateful_adversarial_fuzz();
    if (only_section == 0 || only_section == 8) test_wave_ab_fountain_const_stateless_framing();
    if (only_section == 0 || only_section == 9) test_wave_ab_stream_persistent_rref_and_guards();
    if (only_section == 0 || only_section == 10) test_wave_b3d_hostile_c_abi_torture();
    if (only_section == 0 || only_section == 11) test_multithread_hostile_concurrent_tsan();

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
