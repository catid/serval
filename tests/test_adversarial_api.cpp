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

#include "serval.hpp"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
# define SERVAL_HAS_MMAP_GUARD 1
# include <sys/mman.h>
# include <unistd.h>
#else
# define SERVAL_HAS_MMAP_GUARD 0
#endif

namespace {

using namespace serval;

std::atomic<uint64_t> g_assertions{0u};
uint64_t g_sections_passed = 0u;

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
        const size_t data_pages = (len == 0u) ? size_t{1u} : ((len + pg - 1u) / pg);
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
#else
        map_bytes_ = (len > 0u) ? len : 1u;
        map_base_ = static_cast<uint8_t*>(std::malloc(map_bytes_));
        CHECK(map_base_ != nullptr);
        ptr_ = map_base_;
#endif
    }

    void release() noexcept {
        if (map_base_ != nullptr) {
#if SERVAL_HAS_MMAP_GUARD
            (void)munmap(map_base_, map_bytes_);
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
    std::printf("[1/7] Workspace, ThreadPool, ParallelForFn & Dispatch Abuse...\n");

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
    std::printf("[2/7] FountainEncoder Adversarial Inputs & Atomicity...\n");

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
        if constexpr (sizeof(size_t) > 4u) {
            CHECK(!FountainPacketHeader::make(1u, 0u, 4u, size_t{0x100000000ull}, hdr));
        }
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
    std::printf("[3/7] Mode 1 OS mprotect(PROT_NONE) Guard-Page Sweep (All Host ISAs x 17 Odd S)...\n");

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
    std::printf("[4/7] FountainDecoder Adversarial Inputs (IDs, Eviction, Odd-S, Aliasing)...\n");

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
    std::printf("[5/7] StreamEncoder & StreamDecoder Untrusted Wire Attacks & Guard Pages...\n");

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

        //    (g) Conflicting add_source_packet duplicate with DIFFERENT bytes on already-known seq 12!
        {
            std::vector<uint8_t> forged_12 = pkts[12];
            forged_12[0] ^= 0xFFu;
            const Status dup_st = dec.add_source_packet(12u, forged_12.data(), dscr);
            // Retained state MUST remain bit-exact original pkts[12]!
            std::vector<uint8_t> got(cfg.packet_bytes);
            CHECK(is_ok(dec.copy_source_packet(12u, got.data())));
            CHECK(std::memcmp(got.data(), pkts[12].data(), cfg.packet_bytes) == 0);
            // Contract check: conflicting duplicate bytes MUST return an error!
            CHECK(dup_st == Status::InvalidArgument);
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
    std::printf("[6/7] Asymmetric Cross-Thread-Count Independence (T_enc != T_dec: 1->8, 8->1, 16->3, 7->13, 64->1, 1->64)...\n");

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
    std::printf("[7/7] 5,000-Step Stateful Adversarial Fuzz Loop (2,500 Mode 1 + 2,500 Mode 2)...\n");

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
                // Forged repair on already-known packet -> must return InvalidArgument!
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
                        CHECK(dec.add_repair_packet(fh, rwire.data(), rlen, dscr) ==
                              Status::InvalidArgument);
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

}  // namespace

int main(int argc, char** argv) {
    int only_section = 0;
    if (argc == 3 && std::strcmp(argv[1], "--section") == 0) {
        only_section = std::atoi(argv[2]);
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

    std::printf("\n=== ALL %" PRIu64 "/%d ADVERSARIAL SUITES PASSED (%" PRIu64 " assertions) ===\n",
                g_sections_passed,
                (only_section == 0) ? 7 : 1,
                g_assertions.load(std::memory_order_relaxed));
    return 0;
}
