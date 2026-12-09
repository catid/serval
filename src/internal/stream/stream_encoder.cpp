// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 2 Causal Sliding-Window StreamEncoder Implementation:
//   - Zero-delay pure-unpack systematic ingestion (add_source_packet) & 0-lookahead emit_repair
//   - Single-ring in-place origin-translated pure-GF(2^8) source chunk IFFTs (16 <= G <= 256)
//   - Register-accumulated multi-coset V_4 (B_p = 16) parity bank (M = 1/2/4) with
//     right-to-left de-amortized deadline pacing for flat p99/p99.9 emission latency
//   - Collision-free keyed bijection for parity anchors gamma_m (GF(2^16) & GF(2^32))
//   - Direct-to-wire SIMD Cauchy matmul for <= 15 left-edge + <= 15 right-edge live tails
//   - Zero heap allocations, zero exceptions, zero RTTI (all state lives in Workspace)

#include "cheetah_rateless/stream.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__POPCNT__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__AES__) || \
    defined(__VAES__) || defined(__SHA__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__) || defined(__MOVBE__) || defined(__ADX__) || defined(__RDRND__) || \
    defined(__RDSEED__) || defined(__FMA__) || defined(__F16C__) || defined(__AVX__) || \
    defined(__AVX2__) || defined(__GFNI__) || defined(__AVX512F__) || defined(__AVX512VL__) || \
    defined(__AVX512BW__) || defined(__AVX512DQ__)
# error "stream_encoder.cpp must be compiled strictly with baseline ISA flags"
#endif
#endif

#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

#include "core/thresholds.hpp"
#include "kernels/kernels.hpp"

namespace serval {

namespace {

inline constexpr uint32_t kMaxBankCosets = 4u;
inline constexpr uint32_t kMaxEvictEntries = 8u;
inline constexpr uint32_t kFoldDescBatch = 64u;
inline constexpr size_t kContiguousFoldMaxBytes = 24576u;  // 16 * Q * stride <= 24 KiB -> super-row fastpath
inline constexpr size_t kFoldSlabBytesGf16 = 4096u;        // Full 4 KiB OS page/DTLB stream; 16*2*M*4KB <= 512 KiB L2!
inline constexpr size_t kFoldSlabBytesGf32 = 2048u;        // 16*4*M*2KB <= 512 KiB L2 (half-page stream)!

#if defined(__GNUC__) || defined(__clang__)
#define CHEETAH_STREAM_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define CHEETAH_STREAM_NOINLINE __declspec(noinline)
#else
#define CHEETAH_STREAM_NOINLINE
#endif

[[nodiscard]] constexpr uint32_t popcount_u32_portable(uint32_t x) noexcept {
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
}

struct AddrRange {
    uintptr_t lo;
    uintptr_t hi;
};

static_assert(std::is_trivial_v<AddrRange>);

[[nodiscard]] inline bool intervals_overlap(uintptr_t a_lo, uintptr_t a_hi,
                                            uintptr_t b_lo, uintptr_t b_hi) noexcept {
    return (a_lo < b_hi) && (b_lo < a_hi);
}

inline void sift_down_ranges(AddrRange* a, size_t root, size_t end) noexcept {
    for (;;) {
        const size_t left = (root << 1u) + 1u;
        if (left >= end) {
            break;
        }
        size_t largest = root;
        if (a[largest].lo < a[left].lo ||
            (a[largest].lo == a[left].lo && a[largest].hi < a[left].hi)) {
            largest = left;
        }
        const size_t right = left + 1u;
        if (right < end &&
            (a[largest].lo < a[right].lo ||
             (a[largest].lo == a[right].lo && a[largest].hi < a[right].hi))) {
            largest = right;
        }
        if (largest == root) {
            break;
        }
        const AddrRange tmp = a[root];
        a[root] = a[largest];
        a[largest] = tmp;
        root = largest;
    }
}

inline void heapsort_ranges(AddrRange* a, size_t n) noexcept {
    if (n <= 1u) {
        return;
    }
    if (n <= 16u) {
        for (size_t i = 1u; i < n; ++i) {
            const AddrRange key = a[i];
            size_t j = i;
            while (j > 0u &&
                   (key.lo < a[j - 1u].lo ||
                    (key.lo == a[j - 1u].lo && key.hi < a[j - 1u].hi))) {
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
        sift_down_ranges(a, i, n);
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        const AddrRange tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        sift_down_ranges(a, 0u, end);
    }
}

// Cold zero-heap, zero-scratch pairwise disjointness check for non-monotonic out_data_ptrs.
// Precondition: every out_data_ptrs[i] != nullptr and [p, p + wire_bytes) does not wrap.
CHEETAH_STREAM_NOINLINE
bool has_overlapping_payload_ptrs_slow(uint32_t count,
                                       uint8_t* const* out_data_ptrs,
                                       size_t wire_bytes) noexcept {
    constexpr uint32_t kStackCap = 64u;
    if (count <= kStackCap) {
        AddrRange ivs[kStackCap];
        for (uint32_t i = 0u; i < count; ++i) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(out_data_ptrs[i]);
            ivs[i] = AddrRange{lo, lo + static_cast<uintptr_t>(wire_bytes)};
        }
        heapsort_ranges(ivs, count);
        for (uint32_t i = 1u; i < count; ++i) {
            if (ivs[i].lo < ivs[i - 1u].hi) {
                return true;
            }
        }
        return false;
    }

    // Zero-heap, zero-scratch fallback above stack limit (preserves scratch.high_water_mark()).
    for (uint32_t i = 0u; i < count; ++i) {
        const uintptr_t a_lo = reinterpret_cast<uintptr_t>(out_data_ptrs[i]);
        const uintptr_t a_hi = a_lo + static_cast<uintptr_t>(wire_bytes);
        for (uint32_t j = i + 1u; j < count; ++j) {
            const uintptr_t b_lo = reinterpret_cast<uintptr_t>(out_data_ptrs[j]);
            const uintptr_t b_hi = b_lo + static_cast<uintptr_t>(wire_bytes);
            if (intervals_overlap(a_lo, a_hi, b_lo, b_hi)) {
                return true;
            }
        }
    }
    return false;
}

// Exact aligned allocation preflight matching Workspace::alloc_bytes() without mutating ws.
[[nodiscard]] bool preflight_ws_alloc(const Workspace& ws,
                                      size_t& sim_used,
                                      size_t bytes,
                                      size_t alignment = kWorkspaceAlignment) noexcept {
    if (bytes == 0u || ws.data() == nullptr) {
        return false;
    }
    const uintptr_t cur_addr = reinterpret_cast<uintptr_t>(ws.data()) + sim_used;
    const uintptr_t mask = static_cast<uintptr_t>(alignment - 1u);
    if (cur_addr > std::numeric_limits<uintptr_t>::max() - mask) {
        return false;
    }
    const uintptr_t aligned_addr = (cur_addr + mask) & ~mask;
    const size_t pad = static_cast<size_t>(aligned_addr - cur_addr);
    const size_t rem = ws.capacity() - sim_used;
    if (pad > rem || bytes > rem - pad) {
        return false;
    }
    sim_used += pad + bytes;
    return true;
}

struct PendingFront {
    uint64_t base = 0u;
    uint16_t size = 0u;        // 0 iff inactive; else power of 2 in [16, eff_max_chunk]
    uint16_t saved_rows = 0u;  // Prefix [0, saved_rows) copied to pending_planes; [saved_rows, size) live in ring_planes
    uint8_t log_size = 0u;

    [[nodiscard]] bool active() const noexcept { return size != 0u; }
    void clear() noexcept {
        base = 0u;
        size = 0u;
        saved_rows = 0u;
        log_size = 0u;
    }
};

static_assert(std::is_trivially_destructible_v<PendingFront>);

[[nodiscard]] constexpr uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

// Compute Exp-6 CCD-aware zero-barrier column-slab task count (returns 1 for serial).
[[nodiscard]] size_t choose_slab_tasks(uint64_t work_rows,
                                       uint32_t plane_count,
                                       size_t active_bytes,
                                       const ParallelForFn& parallel_for) noexcept {
    if (!parallel_for.enabled()) {
        return 1u;
    }
    const size_t slab_bytes = thresholds::kCcdThresholds.preferred_slab_bytes;
    const size_t max_slabs = active_bytes / slab_bytes;
    if (max_slabs < 2u) {
        return 1u;
    }
    const uint64_t footprint = sat_mul_u64(
        sat_mul_u64(work_rows, static_cast<uint64_t>(plane_count)),
        static_cast<uint64_t>(active_bytes));
    const uint32_t cap = thresholds::ccd_thread_cap(
        footprint, parallel_for.num_threads, /*zero_barrier_slabs=*/true);
    if (cap <= 1u) {
        return 1u;
    }
    return (static_cast<size_t>(cap) < max_slabs) ? static_cast<size_t>(cap) : max_slabs;
}

static_assert(stream_plane_stride(65536u, StreamParityField::GF16) == 32832u);
static_assert(stream_plane_stride(65536u, StreamParityField::GF32) == 16448u);
static_assert(stream_plane_stride(1408u, StreamParityField::GF16) == 704u);
static_assert(stream_plane_stride(1408u, StreamParityField::GF32) == 384u);

struct ChunkMeta {
    uint64_t base;       // Stream sequence start (strictly aligned to size)
    uint16_t size;       // Power of 2 in [16, 256]
    uint8_t log_size;    // In [4, 8]
    uint8_t ifft_valid;  // 1 iff ring_planes holds in-place IFFT_{V_g}(raw[base..base+size))
};

static_assert(std::is_trivial_v<ChunkMeta>);

struct EvictEntry {
    uint64_t base;       // Aligned retired chunk base
    uint16_t size;       // Power of 2 in [16, evict_row_cap]
    uint16_t stash_row;  // Starting row offset in evict_planes
    uint8_t log_size;    // In [4, 6]
    uint8_t ifft_valid;  // 1 iff evict_planes holds d_tilde, 0 iff raw
};

static_assert(std::is_trivial_v<EvictEntry>);

// Precomputed per-chunk multi-anchor fold descriptor (hoisted outside sb column loop!).
struct alignas(kCacheLineBytes) ChunkFoldDesc {
    uint8_t* const* src_planes;  // Points to ring_planes or evict_planes
    uint32_t src_row;
    uint16_t num_groups;
    uint8_t log_size;
    uint8_t valid;
    uint8_t needs_ifft;
    uint8_t preserve_raw_src;    // 1 iff 16-row frontier leaf: transform in leaf_scratch, keep ring_planes RAW!
    uint8_t pad[2];
    uint32_t h_val[kMaxBankCosets];
    union {
        uint16_t gf16[kMaxBankCosets * kStreamCosetSize];
        uint32_t gf32[kMaxBankCosets * kStreamCosetSize];
    } lambda;
};

static_assert(std::is_trivial_v<ChunkFoldDesc>);

enum class BankState : uint8_t {
    Empty = 0u,
    Building = 1u,
    Ready = 2u,
};

struct CosetBank {
    uint8_t* planes[kMaxBankCosets][4] = {};
    uint64_t base_batch_id = 0u;
    uint64_t cov_lo = 0u;  // Inclusive covered committed sequence bound (multiple of 16)
    uint64_t cov_hi = 0u;  // Exclusive covered committed sequence bound (multiple of 16)
    uint32_t anchor_coords[kMaxBankCosets] = {};
    BankState state = BankState::Empty;
    uint8_t num_cosets = 0u;   // Active batch count M in [1, bank_m]
    uint8_t live_first = 0u;   // First un-exhausted coset index in [0, num_cosets)
    uint8_t has_written = 0u;  // 1 once at least one chunk has written planes

    void invalidate() noexcept {
        state = BankState::Empty;
        num_cosets = 0u;
        live_first = 0u;
        has_written = 0u;
        cov_lo = 0u;
        cov_hi = 0u;
    }
};

static_assert(std::is_trivially_destructible_v<CosetBank>);

[[nodiscard]] bool safe_mul_size(size_t a, size_t b, size_t* out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

[[nodiscard]] bool safe_add_aligned(size_t* total, size_t bytes, size_t alignment = kWorkspaceAlignment) noexcept {
    const size_t mask = alignment - 1u;
    if (*total > std::numeric_limits<size_t>::max() - mask) {
        return false;
    }
    const size_t aligned_base = (*total + mask) & ~mask;
    if (bytes > std::numeric_limits<size_t>::max() - aligned_base) {
        return false;
    }
    *total = aligned_base + bytes;
    return true;
}

[[nodiscard]] constexpr uint32_t compute_ring_cap(const StreamConfig& cfg) noexcept {
    return next_pow2(cfg.window_size);
}

[[nodiscard]] constexpr uint32_t compute_chunk_cap(const StreamConfig& cfg) noexcept {
    // At most W / 16 disjoint chunks of size >= 16, plus headroom for temporary split nodes.
    return next_pow2((cfg.window_size / kStreamMinChunkSize) + 8u);
}

// Effective encoder chunk cap: keeps 16-row leaves at W <= 128 (eliminating 128-row
// promote/split churn) and prevents any chunk from spanning 100% of W at W < 512.
[[nodiscard]] constexpr uint32_t compute_encoder_max_chunk(const StreamConfig& cfg) noexcept {
    const uint32_t g_cfg = stream_effective_max_chunk_size(cfg);
    if (cfg.window_size <= 128u) {
        return kStreamMinChunkSize;
    }
    if (cfg.window_size < 512u) {
        const uint32_t half_pow2 = uint32_t{1u} << floor_log2(cfg.window_size >> 1u);
        uint32_t g = (g_cfg < half_pow2) ? g_cfg : half_pow2;
        if (g < kStreamMinChunkSize) {
            g = kStreamMinChunkSize;
        }
        return g;
    }
    return g_cfg;
}

// Bank width M (number of V_4 parity cosets folded per shared d_tilde scan) and
// whether a second deadline-paced next_bank is active.
[[nodiscard]] constexpr uint8_t compute_bank_m(const StreamConfig& cfg) noexcept {
    if (cfg.window_size <= 1024u) {
        return 1u;  // M=1 + paced next_bank minimizes 16-leaf toggle overhead at W<=1024
    }
    return kMaxBankCosets;  // M=4 proved optimal over M=8 at W=4096..16,384
}

[[nodiscard]] constexpr bool compute_use_next_bank(const StreamConfig& cfg) noexcept {
    return cfg.window_size > 256u;
}

[[nodiscard]] constexpr uint32_t compute_evict_row_cap(const StreamConfig& cfg,
                                                       size_t plane_stride) noexcept {
    if (cfg.window_size < 2u * kStreamMinChunkSize) {
        return 0u;  // W < 32 fits at most one 16-row leaf; retirement always hits all-expired path
    }
    return (plane_stride <= 4096u) ? 64u : kStreamMinChunkSize;
}

[[nodiscard]] constexpr uint32_t compute_desc_batch_cap(const StreamConfig& cfg) noexcept {
    const uint32_t max_leaves = cfg.window_size / kStreamMinChunkSize;
    return (max_leaves < kFoldDescBatch) ? max_leaves : kFoldDescBatch;
}

[[nodiscard]] constexpr bool needs_compact_fold_descs(const StreamConfig& cfg) noexcept {
    const uint32_t q_count = stream_plane_count(cfg.parity_field);
    const size_t l_bytes = stream_plane_bytes(cfg.packet_bytes, cfg.parity_field);
    const size_t active_b = align_up(l_bytes, kCacheLineBytes);
    const size_t l_stride = stream_plane_stride(cfg.packet_bytes, cfg.parity_field);
    if (active_b != l_stride) {
        return true;
    }
    if (l_stride > kContiguousFoldMaxBytes / (static_cast<size_t>(kStreamCosetSize) * q_count)) {
        return true;
    }
    return false;
}

[[nodiscard]] constexpr size_t compact_slab_step(StreamParityField field, uint32_t /*m_cnt*/) noexcept {
    return (field == StreamParityField::GF16) ? kFoldSlabBytesGf16 : kFoldSlabBytesGf32;
}

// Compute Theorem 4A single-read weighted fold coefficients for aligned chunk [base, base + 2^g):
//   lambda[t] = s_g(h)^{-1} * prod_{r=0}^{g-5} s_{4+r}(h)^{t_r}  for t in [0, 2^(g-4)),
// where h = omega(h_coord) and h_coord = anchor_coord ^ (base & 32767).
// Returns false only if s_g(h) == 0 (unreachable for valid disjoint parity anchors).
[[nodiscard]] inline bool compute_fold_weights_gf16(uint32_t log_size,
                                                    uint32_t h_coord,
                                                    uint16_t* lambda) noexcept {
    assert(log_size >= kStreamCosetLogSize && log_size <= 8u);
    const uint16_t sg = static_cast<uint16_t>(eval_s_omega(log_size, h_coord));
    if (sg == 0u) {
        return false;
    }
    lambda[0] = gf16_inv_log(sg);
    assert(lambda[0] != 0u);
    const uint32_t num_upper = log_size - kStreamCosetLogSize;
    for (uint32_t r = 0u; r < num_upper; ++r) {
        const uint16_t sr = static_cast<uint16_t>(eval_s_omega(kStreamCosetLogSize + r, h_coord));
        if (sr == 0u) {
            return false;
        }
        const uint32_t half = uint32_t{1u} << r;
        for (uint32_t t = 0u; t < half; ++t) {
            lambda[half + t] = gf16_mul_log(lambda[t], sr);
            assert(lambda[half + t] != 0u);
        }
    }
    return true;
}

[[nodiscard]] inline bool compute_fold_weights_gf32(uint32_t log_size,
                                                    uint32_t h_coord,
                                                    uint32_t* lambda) noexcept {
    assert(log_size >= kStreamCosetLogSize && log_size <= 8u);
    const uint32_t sg = eval_s_omega(log_size, h_coord);
    if (sg == 0u) {
        return false;
    }
    const Gf16LogExpTables& tbl = gf16_log_exp_tables();
    lambda[0] = gf32_inv_log(sg);
    assert(lambda[0] != 0u);
    const uint32_t num_upper = log_size - kStreamCosetLogSize;
    for (uint32_t r = 0u; r < num_upper; ++r) {
        const uint32_t sr = eval_s_omega(kStreamCosetLogSize + r, h_coord);
        if (sr == 0u) {
            return false;
        }
        const uint32_t half = uint32_t{1u} << r;
        for (uint32_t t = 0u; t < half; ++t) {
            lambda[half + t] = gf32_mul_log_with_tables(lambda[t], sr, tbl);
            assert(lambda[half + t] != 0u);
        }
    }
    return true;
}

inline constexpr uint64_t kMaxCosetBatchId =
    std::numeric_limits<uint64_t>::max() >> kStreamCosetLogSize;

}  // namespace

struct StreamEncoder::Impl {
    StreamConfig cfg{};
    uint32_t plane_count = 2u;
    size_t plane_bytes = 0u;
    size_t active_bytes = 0u;   // align_up(plane_bytes, 64B) <= plane_stride (excludes 1KB anti-alias pad)
    size_t plane_stride = 0u;   // alias_free_row_stride(plane_bytes, 64B)
    uint32_t ring_cap = 0u;
    uint32_t ring_mask = 0u;
    uint32_t eff_max_chunk = kStreamMaxChunkSize;
    uint32_t chunk_cap = 0u;
    uint32_t chunk_mask = 0u;
    uint32_t evict_row_cap = 64u;
    uint32_t desc_batch_cap = kFoldDescBatch;
    uint8_t bank_m = 1u;
    bool use_next_bank = false;
    bool direct_wire_emit = false;
    bool compact_descs_needed = false;

    // Sliding window state [win_start, win_end)
    bool has_started = false;
    bool repair_exhausted = false;
    uint64_t win_start = 0u;
    uint64_t win_end = 0u;
    uint64_t repair_seq = 0u;

    // Circular deque of contiguous, dyadically aligned committed chunks
    ChunkMeta* chunks = nullptr;
    uint32_t chunk_head = 0u;
    uint32_t chunk_count = 0u;

    // Single plane-major ring buffer (ring_cap * plane_stride per plane):
    //   - Left/right live tails and ifft_valid==0 chunks hold raw unpacked planes.
    //   - ifft_valid==1 chunks hold in-place GF(2^8) IFFT_{V_g}(raw) (shift = 0).
    uint8_t* ring_planes[4] = {nullptr, nullptr, nullptr, nullptr};

    // Small retired-chunk stash (evict_row_cap * plane_stride per plane; omitted when W < 32)
    // so add_source_packet() stays pure unpack and defers bank toggles to emit_repair().
    uint8_t* evict_planes[4] = {nullptr, nullptr, nullptr, nullptr};
    EvictEntry evict_entries[kMaxEvictEntries] = {};
    uint32_t evict_count = 0u;
    uint32_t evict_rows_used = 0u;

    // Deferred straddling transformed front chunk (eff_max_chunk * plane_stride per plane):
    // when win_start enters an ifft_valid==1 chunk, displaced d_tilde rows are saved 1 row
    // per add_source_packet() instead of running a synchronous fft_gf8 on ingestion!
    uint8_t* pending_planes[4] = {nullptr, nullptr, nullptr, nullptr};
    PendingFront pending_front{};

    // Active and deadline-paced next V_4 parity coset banks (each up to bank_m cosets).
    CosetBank active_bank{};
    CosetBank next_bank{};
    uint64_t rebuild_count = 0u;

    // ---- Circular chunk deque helpers ----

    [[nodiscard]] bool chunks_empty() const noexcept { return chunk_count == 0u; }

    [[nodiscard]] ChunkMeta& chunk_at(uint32_t offset) noexcept {
        return chunks[(chunk_head + offset) & chunk_mask];
    }

    [[nodiscard]] const ChunkMeta& chunk_at(uint32_t offset) const noexcept {
        return chunks[(chunk_head + offset) & chunk_mask];
    }

    [[nodiscard]] ChunkMeta& chunk_front() noexcept { return chunk_at(0u); }
    [[nodiscard]] const ChunkMeta& chunk_front() const noexcept { return chunk_at(0u); }

    [[nodiscard]] ChunkMeta& chunk_back(uint32_t rev_offset = 0u) noexcept {
        return chunk_at(chunk_count - 1u - rev_offset);
    }

    [[nodiscard]] const ChunkMeta& chunk_back(uint32_t rev_offset = 0u) const noexcept {
        return chunk_at(chunk_count - 1u - rev_offset);
    }

    [[nodiscard]] uint64_t committed_lo() const noexcept {
        return chunks_empty() ? win_start : chunk_front().base;
    }

    [[nodiscard]] uint64_t committed_hi() const noexcept {
        if (chunks_empty()) {
            return win_start;
        }
        const ChunkMeta& last = chunk_back();
        return last.base + last.size;
    }

    void push_chunk_back(ChunkMeta c) noexcept {
        assert(chunk_count < chunk_cap);
        chunks[(chunk_head + chunk_count) & chunk_mask] = c;
        ++chunk_count;
    }

    void push_chunk_front(ChunkMeta c) noexcept {
        assert(chunk_count < chunk_cap);
        chunk_head = (chunk_head - 1u) & chunk_mask;
        chunks[chunk_head] = c;
        ++chunk_count;
    }

    void pop_chunk_front() noexcept {
        assert(chunk_count > 0u);
        chunk_head = (chunk_head + 1u) & chunk_mask;
        --chunk_count;
    }

    void pop_chunk_back() noexcept {
        assert(chunk_count > 0u);
        --chunk_count;
    }

    void clear_chunks() noexcept {
        chunk_head = 0u;
        chunk_count = 0u;
    }

    // Binary search for index of chunk with chunk.base == target_base (or chunk_count if none).
    [[nodiscard]] uint32_t find_chunk_starting_at(uint64_t target_base) const noexcept {
        uint32_t lo = 0u;
        uint32_t hi = chunk_count;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            const uint64_t b = chunk_at(mid).base;
            if (b < target_base) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < chunk_count && chunk_at(lo).base == target_base) {
            return lo;
        }
        return chunk_count;
    }

    // Binary search for index of chunk with chunk.base + chunk.size == target_end (or chunk_count).
    [[nodiscard]] uint32_t find_chunk_ending_at(uint64_t target_end) const noexcept {
        uint32_t lo = 0u;
        uint32_t hi = chunk_count;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            const ChunkMeta& c = chunk_at(mid);
            const uint64_t e = c.base + c.size;
            if (e < target_end) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < chunk_count) {
            const ChunkMeta& c = chunk_at(lo);
            if (c.base + c.size == target_end) {
                return lo;
            }
        }
        return chunk_count;
    }

    // Replace chunks[idx .. idx + replace_cnt - 1] with a single merged chunk `merged`.
    void replace_chunk_run(uint32_t idx, uint32_t replace_cnt, ChunkMeta merged) noexcept {
        assert(replace_cnt >= 1u && idx + replace_cnt <= chunk_count);
        chunk_at(idx) = merged;
        if (replace_cnt == 1u) {
            return;
        }
        const uint32_t shift = replace_cnt - 1u;
        for (uint32_t i = idx + 1u; i + shift < chunk_count; ++i) {
            chunk_at(i) = chunk_at(i + shift);
        }
        chunk_count -= shift;
    }

    // ---- In-Place GF(2^8) Transform Helpers (Single-Ring E2) ----

    void restore_chunk_raw_in_place(ChunkMeta& chunk,
                                    const KernelTable& kt,
                                    const ParallelForFn* parallel_for = nullptr) noexcept {
        if (chunk.ifft_valid == 0u) {
            return;
        }
        const uint32_t slot = static_cast<uint32_t>(chunk.base & ring_mask);
        assert(slot + chunk.size <= ring_cap);
        const size_t row_off = static_cast<size_t>(slot) * plane_stride;

        const size_t num_tasks =
            (parallel_for != nullptr)
                ? choose_slab_tasks(chunk.size, plane_count, active_bytes, *parallel_for)
                : 1u;
        if (num_tasks >= 2u) {
            const size_t total_lines = active_bytes / kCacheLineBytes;
            const size_t q_lines = total_lines / num_tasks;
            const size_t r_lines = total_lines % num_tasks;
            auto task_byte_offset = [q_lines, r_lines](size_t t) noexcept -> size_t {
                const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
                return line * kCacheLineBytes;
            };
            parallel_for->run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                const size_t b_begin = task_byte_offset(t_begin);
                const size_t b_end = task_byte_offset(t_end);
                if (b_begin < b_end) {
                    for (uint32_t q = 0u; q < plane_count; ++q) {
                        kt.fft_gf8(ring_planes[q] + row_off, plane_stride,
                                   chunk.log_size, /*shift=*/0u, b_begin, b_end);
                    }
                }
            });
        } else {
            for (uint32_t q = 0u; q < plane_count; ++q) {
                kt.fft_gf8(ring_planes[q] + row_off, plane_stride,
                           chunk.log_size, /*shift=*/0u, 0u, active_bytes);
            }
        }
        chunk.ifft_valid = 0u;
    }

    void transform_planes_ifft_slab(uint8_t* const* planes,
                                    uint32_t src_row,
                                    uint8_t log_size,
                                    const KernelTable& kt,
                                    size_t byte_begin,
                                    size_t byte_end) const noexcept {
        const size_t row_off = static_cast<size_t>(src_row) * plane_stride;
        for (uint32_t q = 0u; q < plane_count; ++q) {
            kt.ifft_gf8(planes[q] + row_off, plane_stride,
                        log_size, /*shift=*/0u, byte_begin, byte_end);
        }
    }

    // ---- Chunk Promotion / Coalescing Helpers ----

    // Return true iff [seg_lo, seg_hi) does not strictly straddle any live bank boundary.
    [[nodiscard]] bool range_respects_bank_bounds(uint64_t seg_lo, uint64_t seg_hi) const noexcept {
        auto ok_bank = [seg_lo, seg_hi](const CosetBank& b) noexcept -> bool {
            if (b.state == BankState::Empty) {
                return true;
            }
            if (b.cov_lo > seg_lo && b.cov_lo < seg_hi) {
                return false;
            }
            if (b.cov_hi > seg_lo && b.cov_hi < seg_hi) {
                return false;
            }
            return true;
        };
        return ok_bank(active_bank) && ok_bank(next_bank);
    }

    // Try to promote an aligned eff_max_chunk group (Flat256) or aligned sibling pair
    // (DyadicRamp) starting at `idx`, strictly within [bound_lo, bound_hi].
    // Returns true if chunks[idx] was promoted.
    bool try_promote_at_start(uint32_t idx,
                              uint64_t bound_hi,
                              const KernelTable& kt,
                              const ParallelForFn* parallel_for) noexcept {
        if (eff_max_chunk <= kStreamMinChunkSize || idx >= chunk_count) {
            return false;
        }
        const ChunkMeta& first = chunk_at(idx);
        if (first.size >= eff_max_chunk) {
            return false;
        }

        if (cfg.chunk_schedule == StreamChunkSchedule::Flat256) {
            if (first.size != kStreamMinChunkSize ||
                (first.base & static_cast<uint64_t>(eff_max_chunk - 1u)) != 0u ||
                bound_hi < first.base ||
                (bound_hi - first.base) < eff_max_chunk ||
                !range_respects_bank_bounds(first.base, first.base + eff_max_chunk)) {
                return false;
            }
            const uint32_t sub_needed = eff_max_chunk / kStreamMinChunkSize;
            if (idx + sub_needed > chunk_count) {
                return false;
            }
            for (uint32_t i = 0u; i < sub_needed; ++i) {
                if (chunk_at(idx + i).size != kStreamMinChunkSize) {
                    return false;
                }
            }
            for (uint32_t i = 0u; i < sub_needed; ++i) {
                restore_chunk_raw_in_place(chunk_at(idx + i), kt, parallel_for);
            }
            const uint8_t merged_log = static_cast<uint8_t>(floor_log2(eff_max_chunk));
            replace_chunk_run(idx, sub_needed,
                              ChunkMeta{first.base, static_cast<uint16_t>(eff_max_chunk), merged_log, 0u});
            return true;
        }

        // DyadicRamp: merge greedily as long as aligned right sibling exists within bound_hi.
        bool promoted = false;
        while (idx + 1u < chunk_count) {
            ChunkMeta& left = chunk_at(idx);
            ChunkMeta& right = chunk_at(idx + 1u);
            if (left.size != right.size || left.size >= eff_max_chunk) {
                break;
            }
            const uint32_t merged_size = static_cast<uint32_t>(left.size) << 1u;
            if ((left.base & static_cast<uint64_t>(merged_size - 1u)) != 0u ||
                bound_hi < left.base ||
                (bound_hi - left.base) < merged_size ||
                !range_respects_bank_bounds(left.base, left.base + merged_size)) {
                break;
            }
            restore_chunk_raw_in_place(left, kt, parallel_for);
            restore_chunk_raw_in_place(right, kt, parallel_for);
            const ChunkMeta merged{left.base, static_cast<uint16_t>(merged_size),
                                   static_cast<uint8_t>(left.log_size + 1u), 0u};
            replace_chunk_run(idx, 2u, merged);
            promoted = true;
        }
        return promoted;
    }

    // Try to promote an aligned eff_max_chunk group (Flat256) or aligned sibling pair
    // (DyadicRamp) ending at `target_end` without crossing below `bound_lo`.
    bool try_promote_ending_at(uint64_t target_end,
                               uint64_t bound_lo,
                               const KernelTable& kt,
                               const ParallelForFn* parallel_for) noexcept {
        if (eff_max_chunk <= kStreamMinChunkSize || target_end <= bound_lo) {
            return false;
        }
        if (cfg.chunk_schedule == StreamChunkSchedule::Flat256) {
            if ((target_end & static_cast<uint64_t>(eff_max_chunk - 1u)) != 0u ||
                target_end < eff_max_chunk ||
                target_end - eff_max_chunk < bound_lo) {
                return false;
            }
            const uint32_t idx = find_chunk_starting_at(target_end - eff_max_chunk);
            if (idx == chunk_count) {
                return false;
            }
            return try_promote_at_start(idx, target_end, kt, parallel_for);
        }

        // DyadicRamp: merge aligned left siblings ending at target_end.
        bool promoted = false;
        for (;;) {
            const uint32_t r_idx = find_chunk_ending_at(target_end);
            if (r_idx == chunk_count || r_idx == 0u) {
                break;
            }
            ChunkMeta& left = chunk_at(r_idx - 1u);
            ChunkMeta& right = chunk_at(r_idx);
            if (left.size != right.size || left.size >= eff_max_chunk || left.base < bound_lo) {
                break;
            }
            const uint32_t merged_size = static_cast<uint32_t>(left.size) << 1u;
            if ((left.base & static_cast<uint64_t>(merged_size - 1u)) != 0u ||
                !range_respects_bank_bounds(left.base, left.base + merged_size)) {
                break;
            }
            restore_chunk_raw_in_place(left, kt, parallel_for);
            restore_chunk_raw_in_place(right, kt, parallel_for);
            const ChunkMeta merged{left.base, static_cast<uint16_t>(merged_size),
                                   static_cast<uint8_t>(left.log_size + 1u), 0u};
            replace_chunk_run(r_idx - 1u, 2u, merged);
            promoted = true;
        }
        return promoted;
    }

    // Coalesce all eligible sibling chunks fully contained within [seg_lo, seg_hi),
    // respecting live bank boundaries via try_promote_at_start().
    // Stepping back by one on merge guarantees maximal dyadic coalescing (e.g.
    // [32, 16, 16, 64, 128] -> [256] or [128, 64, 32, 16, 16] -> [256]) in O(N) steps.
    bool coalesce_chunks_in_range(uint64_t seg_lo,
                                  uint64_t seg_hi,
                                  const KernelTable& kt,
                                  const ParallelForFn* parallel_for) noexcept {
        if (eff_max_chunk <= kStreamMinChunkSize || chunk_count < 2u ||
            seg_hi <= seg_lo || (seg_hi - seg_lo) <= kStreamMinChunkSize) {
            return false;
        }
        const uint32_t start_idx = find_chunk_starting_at(seg_lo);
        if (start_idx >= chunk_count) {
            return false;
        }
        bool any = false;
        uint32_t i = start_idx;
        while (i < chunk_count) {
            const ChunkMeta& cur = chunk_at(i);
            if (cur.base >= seg_hi) {
                break;
            }
            if (try_promote_at_start(i, seg_hi, kt, parallel_for)) {
                any = true;
                if (i > start_idx) {
                    --i;
                }
            } else {
                ++i;
            }
        }
        return any;
    }

    // Coalesce all eligible chunks prior to a full rebuild without crossing any live
    // boundary `split_a` / `split_b` of next_bank.
    void coalesce_chunks_for_rebuild(const KernelTable& kt,
                                     const ParallelForFn* parallel_for) noexcept {
        if (eff_max_chunk <= kStreamMinChunkSize || chunk_count < 2u) {
            return;
        }
        const bool has_nb = (next_bank.state != BankState::Empty);
        const uint64_t nb_lo = has_nb ? next_bank.cov_lo : 0u;
        const uint64_t nb_hi = has_nb ? next_bank.cov_hi : 0u;

        uint32_t i = 0u;
        while (i < chunk_count) {
            const uint64_t b = chunk_at(i).base;
            uint64_t seg_hi = committed_hi();
            if (has_nb) {
                if (b < nb_lo && nb_lo < seg_hi) {
                    seg_hi = nb_lo;
                } else if (b < nb_hi && nb_hi < seg_hi) {
                    seg_hi = nb_hi;
                }
            }
            if (try_promote_at_start(i, seg_hi, kt, parallel_for)) {
                if (i > 0u) {
                    --i;
                }
            } else {
                ++i;
            }
        }
    }

    // ---- Evict Stash Maintenance (Called Inside retire_chunks_before ONLY) ----

    void copy_chunk_to_evict_stash(const ChunkMeta& c) noexcept {
        assert(evict_row_cap > 0u && evict_planes[0] != nullptr);
        assert(evict_count < kMaxEvictEntries);
        assert(evict_rows_used + c.size <= evict_row_cap);
        const uint32_t src_slot = static_cast<uint32_t>(c.base & ring_mask);
        assert(src_slot + c.size <= ring_cap);
        const size_t src_off = static_cast<size_t>(src_slot) * plane_stride;
        const size_t dst_off = static_cast<size_t>(evict_rows_used) * plane_stride;

        if (active_bytes == plane_stride) {
            const size_t total_bytes = static_cast<size_t>(c.size) * plane_stride;
            for (uint32_t q = 0u; q < plane_count; ++q) {
                std::memcpy(evict_planes[q] + dst_off, ring_planes[q] + src_off, total_bytes);
            }
        } else {
            for (uint32_t q = 0u; q < plane_count; ++q) {
                uint8_t* dp = evict_planes[q] + dst_off;
                const uint8_t* sp = ring_planes[q] + src_off;
                for (uint32_t r = 0u; r < c.size; ++r) {
                    std::memcpy(dp + static_cast<size_t>(r) * plane_stride,
                                sp + static_cast<size_t>(r) * plane_stride,
                                active_bytes);
                }
            }
        }

        evict_entries[evict_count++] = EvictEntry{
            c.base,
            c.size,
            static_cast<uint16_t>(evict_rows_used),
            c.log_size,
            c.ifft_valid,
        };
        evict_rows_used += c.size;
    }

    void clear_evict_stash() noexcept {
        evict_count = 0u;
        evict_rows_used = 0u;
    }

    void invalidate_all_banks() noexcept {
        active_bank.invalidate();
        next_bank.invalidate();
        clear_evict_stash();
    }

    // Preserve retired chunk `c` in evict_stash if any live bank covers it;
    // otherwise invalidate banks whose coverage cannot fit in evict_stash (0 work in add_source_packet!).
    void record_retired_chunk_for_banks(const ChunkMeta& c) noexcept {
        auto check_bank = [&](CosetBank& b) noexcept -> bool {
            if (b.state == BankState::Empty) {
                return false;
            }
            const uint64_t c_end = c.base + c.size;
            if (c_end <= b.cov_lo || c.base >= b.cov_hi) {
                return false;
            }
            if (c.base < b.cov_lo || c_end > b.cov_hi) {
                // Partial overlap (e.g., large advance_window jump across partial next_bank).
                b.invalidate();
                return false;
            }
            return true;
        };

        bool need_active = check_bank(active_bank);
        bool need_next = check_bank(next_bank);
        if (!need_active && !need_next) {
            if (active_bank.state == BankState::Empty && next_bank.state == BankState::Empty) {
                clear_evict_stash();
            }
            return;
        }

        const bool fits = (evict_row_cap > 0u) &&
                          (evict_count < kMaxEvictEntries) &&
                          (evict_rows_used + c.size <= evict_row_cap);
        if (!fits) {
            if (need_active) {
                active_bank.invalidate();
            }
            if (need_next) {
                next_bank.invalidate();
            }
            const uint64_t retired_end = c.base + c.size;
            const bool any_needs_stash =
                (active_bank.state != BankState::Empty && active_bank.cov_lo < retired_end) ||
                (next_bank.state != BankState::Empty && next_bank.cov_lo < retired_end);
            if (!any_needs_stash) {
                clear_evict_stash();
            }
            return;
        }

        copy_chunk_to_evict_stash(c);
    }

    // Retire a fully expired `pending_front` (new_win_start >= pf.base + pf.size):
    // preserves its d_tilde in evict_stash if any live bank covers it and it fits,
    // otherwise invalidates covering bank(s) with ZERO fft_gf8 work!
    void record_retired_pending_front() noexcept {
        assert(pending_front.active());
        const PendingFront pf = pending_front;
        const uint64_t pf_end = pf.base + pf.size;

        auto check_bank = [&](CosetBank& b) noexcept -> bool {
            if (b.state == BankState::Empty) {
                return false;
            }
            if (pf_end <= b.cov_lo || pf.base >= b.cov_hi) {
                return false;
            }
            if (pf.base < b.cov_lo || pf_end > b.cov_hi) {
                b.invalidate();
                return false;
            }
            return true;
        };

        const bool need_active = check_bank(active_bank);
        const bool need_next = check_bank(next_bank);
        if (!need_active && !need_next) {
            if (active_bank.state == BankState::Empty && next_bank.state == BankState::Empty) {
                clear_evict_stash();
            }
            return;
        }

        const bool fits = (evict_row_cap > 0u) &&
                          (evict_count < kMaxEvictEntries) &&
                          (evict_rows_used + pf.size <= evict_row_cap);
        if (!fits) {
            if (need_active) {
                active_bank.invalidate();
            }
            if (need_next) {
                next_bank.invalidate();
            }
            const bool any_needs_stash =
                (active_bank.state != BankState::Empty && active_bank.cov_lo < pf_end) ||
                (next_bank.state != BankState::Empty && next_bank.cov_lo < pf_end);
            if (!any_needs_stash) {
                clear_evict_stash();
            }
            return;
        }

        assert(evict_planes[0] != nullptr);
        const uint32_t pf_slot = static_cast<uint32_t>(pf.base & ring_mask);
        assert(pf_slot + pf.size <= ring_cap);
        for (uint32_t q = 0u; q < plane_count; ++q) {
            for (uint32_t r = 0u; r < pf.size; ++r) {
                const uint8_t* src =
                    (r < pf.saved_rows)
                        ? (pending_planes[q] + static_cast<size_t>(r) * plane_stride)
                        : (ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride);
                uint8_t* dst = evict_planes[q] + static_cast<size_t>(evict_rows_used + r) * plane_stride;
                std::memcpy(dst, src, active_bytes);
            }
        }
        evict_entries[evict_count++] = EvictEntry{
            pf.base,
            pf.size,
            static_cast<uint16_t>(evict_rows_used),
            pf.log_size,
            /*ifft_valid=*/1u,
        };
        evict_rows_used += pf.size;
    }

    // Retire all committed chunks starting before `new_win_start`.
    // Runs strictly ZERO fft_gf8 calls inside add_source_packet() / advance_window():
    // any straddling transformed front chunk (ifft_valid == 1) is moved into
    // `pending_front` and reconstructed lazily on emit_repair() (or discarded without
    // FFT once fully expired).
    // MUST be called BEFORE overwriting ring_planes for evicted sequence slots!
    void retire_chunks_before(uint64_t new_win_start) noexcept {
        if (!pending_front.active() && chunks_empty()) {
            return;
        }
        if (pending_front.active()) {
            const uint64_t pf_end = pending_front.base + pending_front.size;
            if (new_win_start < pf_end) {
                // Straddling transformed front chunk still spans new_win_start.
                return;
            }
        }

        const uint64_t new_aligned_lo =
            (new_win_start + (kStreamMinChunkSize - 1u)) &
            ~static_cast<uint64_t>(kStreamMinChunkSize - 1u);

        // Handle the all-expired case BEFORE preserving pending_front into evict_stash so
        // a full-window advance never copies pending_front right before invalidating both banks!
        if (chunks_empty() || new_aligned_lo >= committed_hi()) {
            pending_front.clear();
            if (!chunks_empty()) {
                const uint64_t c_hi = committed_hi();
                if (new_win_start < c_hi) {
                    const ChunkMeta& last = chunk_back();
                    assert(new_win_start > last.base && new_win_start < c_hi);
                    if (last.ifft_valid != 0u) {
                        pending_front = PendingFront{last.base, last.size, 0u, last.log_size};
                    }
                }
            }
            clear_chunks();
            invalidate_all_banks();
            return;
        }

        if (pending_front.active()) {
            // new_win_start >= pf_end and at least one chunk in `chunks` survives.
            record_retired_pending_front();
            pending_front.clear();
        }

        // 1. Retire any whole chunks completely below new_win_start (0 fft_gf8 needed!).
        while (!chunks_empty()) {
            const ChunkMeta& front = chunk_front();
            if (front.base + front.size > new_win_start) {
                break;
            }
            record_retired_chunk_for_banks(front);
            pop_chunk_front();
        }

        // 2. If the new front chunk straddles new_win_start:
        //    - If transformed (ifft_valid == 1), defer to `pending_front` (ZERO fft_gf8!).
        //    - If already RAW (ifft_valid == 0), split dyadically in O(log G) immediately!
        if (!chunks_empty() && chunk_front().base < new_win_start) {
            const ChunkMeta front = chunk_front();
            if (front.ifft_valid != 0u) {
                pending_front = PendingFront{front.base, front.size, 0u, front.log_size};
                pop_chunk_front();
                return;
            }
            while (!chunks_empty() && chunk_front().base < new_win_start) {
                const ChunkMeta cur = chunk_front();
                assert(cur.ifft_valid == 0u);
                if (cur.size <= kStreamMinChunkSize || cur.base + cur.size <= new_win_start) {
                    record_retired_chunk_for_banks(cur);
                    pop_chunk_front();
                    continue;
                }
                pop_chunk_front();
                const uint16_t half_size = static_cast<uint16_t>(cur.size >> 1u);
                const uint8_t half_log = static_cast<uint8_t>(cur.log_size - 1u);
                push_chunk_front(ChunkMeta{cur.base + half_size, half_size, half_log, 0u});
                push_chunk_front(ChunkMeta{cur.base, half_size, half_log, 0u});
            }
        }
    }

    // Commit a newly completed aligned 16-chunk at the right frontier (0 FFT/IFFT work!).
    // Only coalesces subchunks whose ifft_valid == 0 so add_source_packet stays pure unpack.
    void commit_right_16_chunk(uint64_t chunk_base) noexcept {
        assert((chunk_base & (kStreamMinChunkSize - 1u)) == 0u);
        assert(chunk_base >= win_start && chunk_base + kStreamMinChunkSize <= win_end);

        push_chunk_back(ChunkMeta{chunk_base,
                                  static_cast<uint16_t>(kStreamMinChunkSize),
                                  static_cast<uint8_t>(kStreamCosetLogSize),
                                  0u});

        if (eff_max_chunk <= kStreamMinChunkSize) {
            return;
        }

        if (cfg.chunk_schedule == StreamChunkSchedule::DyadicRamp) {
            while (chunk_count >= 2u) {
                const ChunkMeta& right = chunk_back(0u);
                const ChunkMeta& left = chunk_back(1u);
                if (left.size != right.size || left.size >= eff_max_chunk ||
                    left.ifft_valid != 0u || right.ifft_valid != 0u) {
                    break;
                }
                const uint32_t merged_size = static_cast<uint32_t>(left.size) << 1u;
                if ((left.base & static_cast<uint64_t>(merged_size - 1u)) != 0u ||
                    !range_respects_bank_bounds(left.base, left.base + merged_size)) {
                    break;
                }
                const ChunkMeta merged{left.base,
                                       static_cast<uint16_t>(merged_size),
                                       static_cast<uint8_t>(left.log_size + 1u),
                                       0u};
                pop_chunk_back();
                pop_chunk_back();
                push_chunk_back(merged);
            }
        } else {
            const uint32_t sub_needed = eff_max_chunk / kStreamMinChunkSize;
            if (chunk_count >= sub_needed) {
                const ChunkMeta& first = chunk_back(sub_needed - 1u);
                if (first.size == kStreamMinChunkSize &&
                    (first.base & static_cast<uint64_t>(eff_max_chunk - 1u)) == 0u &&
                    range_respects_bank_bounds(first.base, first.base + eff_max_chunk)) {
                    bool all_raw_min = true;
                    for (uint32_t i = 0u; i < sub_needed; ++i) {
                        const ChunkMeta& sub = chunk_back(i);
                        if (sub.size != kStreamMinChunkSize || sub.ifft_valid != 0u) {
                            all_raw_min = false;
                            break;
                        }
                    }
                    if (all_raw_min) {
                        const uint64_t merged_base = first.base;
                        const uint8_t merged_log = static_cast<uint8_t>(floor_log2(eff_max_chunk));
                        for (uint32_t i = 0u; i < sub_needed; ++i) {
                            pop_chunk_back();
                        }
                        push_chunk_back(ChunkMeta{merged_base,
                                                  static_cast<uint16_t>(eff_max_chunk),
                                                  merged_log,
                                                  0u});
                    }
                }
            }
        }
    }

    // ---- Register-Accumulated Multi-Anchor Fold Kernels (E1 + E4) ----

    [[nodiscard]] bool use_contiguous_fold_fastpath(size_t byte_begin, size_t byte_end) const noexcept {
        return !compact_descs_needed && (byte_begin == 0u) && (byte_end == plane_stride);
    }

    // Fill a ChunkFoldDesc for folding chunk [base_seq, base_seq + 2^log_size) into
    // dst_bank anchors [first_a, first_a + m_cnt).
    void prepare_fold_desc(uint8_t* const* src_planes,
                           uint32_t src_row,
                           uint64_t base_seq,
                           uint8_t log_size,
                           uint8_t needs_ifft,
                           uint8_t preserve_raw_src,
                           const CosetBank& dst_bank,
                           uint32_t first_a,
                           uint32_t m_cnt,
                           ChunkFoldDesc* desc) const noexcept {
        assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
        const uint32_t num_groups = uint32_t{1u} << (log_size - kStreamCosetLogSize);
        const uint32_t base_coord = stream_source_coord(base_seq);

        desc->src_planes = src_planes;
        desc->src_row = src_row;
        desc->num_groups = static_cast<uint16_t>(num_groups);
        desc->log_size = log_size;
        desc->needs_ifft = needs_ifft;
        desc->preserve_raw_src = preserve_raw_src;
        desc->valid = 1u;

        if (cfg.parity_field == StreamParityField::GF16) {
            // Explicitly begin union array member lifetime per C++20 [class.union].
            desc->lambda.gf16[0] = 0u;
            for (uint32_t a = 0u; a < m_cnt; ++a) {
                const uint32_t h_coord = dst_bank.anchor_coords[first_a + a] ^ base_coord;
                desc->h_val[a] = omega16(static_cast<uint16_t>(h_coord));
                if (!compute_fold_weights_gf16(log_size, h_coord, &desc->lambda.gf16[a * num_groups])) {
                    assert(false && "s_g(h) == 0 in prepare_fold_desc GF16");
                    desc->valid = 0u;
                    return;
                }
            }
        } else {
            // Explicitly begin union array member lifetime per C++20 [class.union].
            desc->lambda.gf32[0] = 0u;
            for (uint32_t a = 0u; a < m_cnt; ++a) {
                const uint32_t h_coord = dst_bank.anchor_coords[first_a + a] ^ base_coord;
                desc->h_val[a] = omega32(h_coord);
                if (!compute_fold_weights_gf32(log_size, h_coord, &desc->lambda.gf32[a * num_groups])) {
                    assert(false && "s_g(h) == 0 in prepare_fold_desc GF32");
                    desc->valid = 0u;
                    return;
                }
            }
        }
    }

    // Contiguous super-row register-accumulated multi-anchor fold (MTU / S <= 1536 B):
    // Runs ONE kt.matmul_gf{16,32}(num_dst=m_cnt, num_src=num_groups) over block_bytes
    // = 16 * plane_stride, reading d_tilde ONCE across all m_cnt anchors with 0 RMW!
    // When `preserve_raw_src` is 1 (16-row frontier leaf in ring_planes), copies the 16 rows
    // to `leaf_scratch` and transforms there so ring_planes stays RAW for O(1) 256-promotion!
    void fold_chunk_contiguous_bank(uint8_t* const* src_planes,
                                    uint32_t src_row,
                                    uint64_t base_seq,
                                    uint8_t log_size,
                                    uint8_t needs_ifft,
                                    uint8_t preserve_raw_src,
                                    CosetBank& dst_bank,
                                    uint32_t first_a,
                                    uint32_t m_cnt,
                                    uint8_t* const fold_scratch[4],
                                    uint8_t* const leaf_scratch[4],
                                    const KernelTable& kt,
                                    bool overwrite) const noexcept {
        assert(active_bytes == plane_stride);
        assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);

        const size_t block_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
        const uint32_t num_groups = uint32_t{1u} << (log_size - kStreamCosetLogSize);
        const uint32_t base_coord = stream_source_coord(base_seq);
        size_t src_row_off = static_cast<size_t>(src_row) * plane_stride;
        uint8_t* const* use_src = src_planes;

        if (needs_ifft != 0u) {
            if (preserve_raw_src != 0u) {
                assert(log_size == kStreamCosetLogSize);
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    std::memcpy(leaf_scratch[q], src_planes[q] + src_row_off, block_bytes);
                    kt.ifft_gf8(leaf_scratch[q], plane_stride, kStreamCosetLogSize, /*shift=*/0u, 0u, active_bytes);
                }
                use_src = leaf_scratch;
                src_row_off = 0u;
            } else {
                transform_planes_ifft_slab(src_planes, src_row, log_size, kt, 0u, active_bytes);
            }
        }

        uint8_t* dst_p0[kMaxBankCosets];
        uint8_t* dst_p1[kMaxBankCosets];
        uint8_t* dst_p2[kMaxBankCosets];
        uint8_t* dst_p3[kMaxBankCosets];
        for (uint32_t a = 0u; a < m_cnt; ++a) {
            if (overwrite) {
                dst_p0[a] = dst_bank.planes[first_a + a][0];
                dst_p1[a] = dst_bank.planes[first_a + a][1];
                dst_p2[a] = dst_bank.planes[first_a + a][2];
                dst_p3[a] = dst_bank.planes[first_a + a][3];
            } else {
                const size_t a_off = static_cast<size_t>(a) * block_bytes;
                dst_p0[a] = fold_scratch[0] + a_off;
                dst_p1[a] = fold_scratch[1] + a_off;
                dst_p2[a] = (plane_count > 2u) ? (fold_scratch[2] + a_off) : nullptr;
                dst_p3[a] = (plane_count > 3u) ? (fold_scratch[3] + a_off) : nullptr;
            }
        }

        if (cfg.parity_field == StreamParityField::GF16) {
            uint16_t h_vals[kMaxBankCosets];
            uint16_t mat[kMaxBankCosets * kStreamCosetSize];
            for (uint32_t a = 0u; a < m_cnt; ++a) {
                const uint32_t h_coord = dst_bank.anchor_coords[first_a + a] ^ base_coord;
                h_vals[a] = omega16(static_cast<uint16_t>(h_coord));
                if (!compute_fold_weights_gf16(log_size, h_coord, &mat[a * num_groups])) {
                    assert(false && "s_g(h) == 0 in fold_chunk_contiguous_bank GF16");
                    if (overwrite) {
                        for (uint32_t k = 0u; k < m_cnt; ++k) {
                            std::memset(dst_p0[k], 0, block_bytes);
                            std::memset(dst_p1[k], 0, block_bytes);
                        }
                    }
                    return;
                }
            }

            if (m_cnt == 1u) {
                // Single-anchor fastpath: one kt.scale_gf16 followed by (num_groups - 1)
                // kt.mul_add_gf16 calls (avoids the 1-destination register latency chain of
                // matmul_gf16(1 x T_g)). Every mat[t] is provably nonzero (verified in
                // compute_fold_weights_gf16).
                const uint8_t* d0 = use_src[0] + src_row_off;
                const uint8_t* d1 = use_src[1] + src_row_off;
                kt.scale_gf16(dst_p0[0], dst_p1[0], d0, d1, mat[0], block_bytes);
                for (uint32_t t = 1u; t < num_groups; ++t) {
                    const size_t t_off = static_cast<size_t>(t) * block_bytes;
                    kt.mul_add_gf16(dst_p0[0], dst_p1[0], d0 + t_off, d1 + t_off, mat[t], block_bytes);
                }
            } else {
                const uint8_t* src_p0[kStreamCosetSize];
                const uint8_t* src_p1[kStreamCosetSize];
                for (uint32_t t = 0u; t < num_groups; ++t) {
                    const size_t t_off = src_row_off + static_cast<size_t>(t) * block_bytes;
                    src_p0[t] = use_src[0] + t_off;
                    src_p1[t] = use_src[1] + t_off;
                }
                const PlaneRows dst_rows = make_plane_rows2(dst_p0, dst_p1);
                const ConstPlaneRows src_rows = make_const_plane_rows2(src_p0, src_p1);
                kt.matmul_gf16(dst_rows, m_cnt, src_rows, num_groups, mat,
                               0u, block_bytes, /*accumulate=*/false);
            }

            for (uint32_t a = 0u; a < m_cnt; ++a) {
                const PlaneSlab slab = make_slab2(dst_p0[a], dst_p1[a], plane_stride);
                kt.fft_gf16(slab, kStreamCosetLogSize, /*shift=*/h_vals[a], 0u, plane_stride);
                if (!overwrite) {
                    kt.xor_buf(dst_bank.planes[first_a + a][0], dst_p0[a], block_bytes);
                    kt.xor_buf(dst_bank.planes[first_a + a][1], dst_p1[a], block_bytes);
                }
            }
        } else {
            uint32_t h_vals[kMaxBankCosets];
            uint32_t mat[kMaxBankCosets * kStreamCosetSize];
            for (uint32_t a = 0u; a < m_cnt; ++a) {
                const uint32_t h_coord = dst_bank.anchor_coords[first_a + a] ^ base_coord;
                h_vals[a] = omega32(h_coord);
                if (!compute_fold_weights_gf32(log_size, h_coord, &mat[a * num_groups])) {
                    assert(false && "s_g(h) == 0 in fold_chunk_contiguous_bank GF32");
                    if (overwrite) {
                        for (uint32_t k = 0u; k < m_cnt; ++k) {
                            std::memset(dst_p0[k], 0, block_bytes);
                            std::memset(dst_p1[k], 0, block_bytes);
                            std::memset(dst_p2[k], 0, block_bytes);
                            std::memset(dst_p3[k], 0, block_bytes);
                        }
                    }
                    return;
                }
            }

            if (m_cnt == 1u) {
                // Single-anchor fastpath: one kt.scale_gf32 followed by (num_groups - 1)
                // kt.mul_add_gf32 calls; every mat[t] is provably nonzero.
                uint8_t* dp[4] = {dst_p0[0], dst_p1[0], dst_p2[0], dst_p3[0]};
                const uint8_t* d_base[4] = {
                    use_src[0] + src_row_off,
                    use_src[1] + src_row_off,
                    use_src[2] + src_row_off,
                    use_src[3] + src_row_off,
                };
                kt.scale_gf32(dp, d_base, mat[0], block_bytes);
                for (uint32_t t = 1u; t < num_groups; ++t) {
                    const size_t t_off = static_cast<size_t>(t) * block_bytes;
                    const uint8_t* sp[4] = {
                        d_base[0] + t_off, d_base[1] + t_off,
                        d_base[2] + t_off, d_base[3] + t_off,
                    };
                    kt.mul_add_gf32(dp, sp, mat[t], block_bytes);
                }
            } else {
                const uint8_t* src_p0[kStreamCosetSize];
                const uint8_t* src_p1[kStreamCosetSize];
                const uint8_t* src_p2[kStreamCosetSize];
                const uint8_t* src_p3[kStreamCosetSize];
                for (uint32_t t = 0u; t < num_groups; ++t) {
                    const size_t t_off = src_row_off + static_cast<size_t>(t) * block_bytes;
                    src_p0[t] = use_src[0] + t_off;
                    src_p1[t] = use_src[1] + t_off;
                    src_p2[t] = use_src[2] + t_off;
                    src_p3[t] = use_src[3] + t_off;
                }
                const PlaneRows dst_rows = make_plane_rows4(dst_p0, dst_p1, dst_p2, dst_p3);
                const ConstPlaneRows src_rows = make_const_plane_rows4(src_p0, src_p1, src_p2, src_p3);
                kt.matmul_gf32(dst_rows, m_cnt, src_rows, num_groups, mat,
                               0u, block_bytes, /*accumulate=*/false);
            }

            for (uint32_t a = 0u; a < m_cnt; ++a) {
                const PlaneSlab slab = make_slab4(dst_p0[a], dst_p1[a], dst_p2[a], dst_p3[a], plane_stride);
                kt.fft_gf32(slab, kStreamCosetLogSize, /*shift=*/h_vals[a], 0u, plane_stride);
                if (!overwrite) {
                    kt.xor_buf(dst_bank.planes[first_a + a][0], dst_p0[a], block_bytes);
                    kt.xor_buf(dst_bank.planes[first_a + a][1], dst_p1[a], block_bytes);
                    kt.xor_buf(dst_bank.planes[first_a + a][2], dst_p2[a], block_bytes);
                    kt.xor_buf(dst_bank.planes[first_a + a][3], dst_p3[a], block_bytes);
                }
            }
        }
    }

    // Compact L1d-pinned multi-anchor fold on a single column slab [sb, sb + len),
    // consuming hoisted ChunkFoldDesc (zero weight recomputation per slab, 0 stack buffers!).
    // `local_base[q]` points into the worker's disjoint workspace slice
    // `fold_scratch[q] + m_cnt * 16 * b_begin` with compact stride `len`.
    void fold_desc_compact_slab(const ChunkFoldDesc& desc,
                                CosetBank& dst_bank,
                                uint32_t first_a,
                                uint32_t m_cnt,
                                uint8_t* const local_base[4],
                                uint8_t* const leaf_local[4],
                                const KernelTable& kt,
                                size_t sb,
                                size_t len,
                                bool overwrite) const noexcept {
        assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
        assert(len > 0u);

        if (desc.valid == 0u) {
            if (overwrite) {
                for (uint32_t a = 0u; a < m_cnt; ++a) {
                    for (uint32_t r = 0u; r < kStreamCosetSize; ++r) {
                        const size_t c_off = static_cast<size_t>(r) * plane_stride + sb;
                        for (uint32_t q = 0u; q < plane_count; ++q) {
                            std::memset(dst_bank.planes[first_a + a][q] + c_off, 0, len);
                        }
                    }
                }
            }
            return;
        }

        const size_t local_stride = len;
        const size_t anchor_local_bytes = static_cast<size_t>(kStreamCosetSize) * local_stride;
        size_t src_row_stride = plane_stride;
        const uint8_t* d_base[4] = {
            desc.src_planes[0] + static_cast<size_t>(desc.src_row) * plane_stride + sb,
            desc.src_planes[1] + static_cast<size_t>(desc.src_row) * plane_stride + sb,
            (plane_count > 2u) ? (desc.src_planes[2] + static_cast<size_t>(desc.src_row) * plane_stride + sb) : nullptr,
            (plane_count > 3u) ? (desc.src_planes[3] + static_cast<size_t>(desc.src_row) * plane_stride + sb) : nullptr,
        };

        if (desc.needs_ifft != 0u) {
            if (desc.preserve_raw_src != 0u) {
                assert(desc.log_size == kStreamCosetLogSize);
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    for (uint32_t r = 0u; r < kStreamCosetSize; ++r) {
                        std::memcpy(leaf_local[q] + static_cast<size_t>(r) * local_stride,
                                    d_base[q] + static_cast<size_t>(r) * plane_stride,
                                    len);
                    }
                    kt.ifft_gf8(leaf_local[q], local_stride, kStreamCosetLogSize, /*shift=*/0u, 0u, len);
                    d_base[q] = leaf_local[q];
                }
                src_row_stride = local_stride;
            } else {
                transform_planes_ifft_slab(desc.src_planes, desc.src_row, desc.log_size, kt, sb, sb + len);
            }
        }

        const size_t group_stride = static_cast<size_t>(kStreamCosetSize) * src_row_stride;
        const uint32_t num_groups = desc.num_groups;

        if (cfg.parity_field == StreamParityField::GF16) {
            const uint8_t* d0 = d_base[0];
            const uint8_t* d1 = d_base[1];

            // Linear t-outer sequential d_tilde read: streams full 4 KiB OS pages sequentially
            // from DRAM while keeping all M*16 compact destination rows (<= 512 KiB) L2-hot!
            for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                const size_t s_off = static_cast<size_t>(j) * src_row_stride;
                const size_t l_off = static_cast<size_t>(j) * local_stride;
                for (uint32_t a = 0u; a < m_cnt; ++a) {
                    const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + l_off;
                    kt.scale_gf16(local_base[0] + a_off, local_base[1] + a_off,
                                  d0 + s_off, d1 + s_off,
                                  desc.lambda.gf16[a * num_groups], len);
                }
            }
            for (uint32_t t = 1u; t < num_groups; ++t) {
                const size_t t_off = static_cast<size_t>(t) * group_stride;
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t s_off = t_off + static_cast<size_t>(j) * src_row_stride;
                    const size_t l_off = static_cast<size_t>(j) * local_stride;
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        const uint16_t w = desc.lambda.gf16[a * num_groups + t];
                        const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + l_off;
                        kt.mul_add_gf16(local_base[0] + a_off, local_base[1] + a_off,
                                        d0 + s_off, d1 + s_off, w, len);
                    }
                }
            }

            for (uint32_t a = 0u; a < m_cnt; ++a) {
                uint8_t* lp0 = local_base[0] + static_cast<size_t>(a) * anchor_local_bytes;
                uint8_t* lp1 = local_base[1] + static_cast<size_t>(a) * anchor_local_bytes;
                const PlaneSlab local_slab = make_slab2(lp0, lp1, local_stride);
                kt.fft_gf16(local_slab, kStreamCosetLogSize,
                            static_cast<uint16_t>(desc.h_val[a]), 0u, len);

                uint8_t* cp0 = dst_bank.planes[first_a + a][0] + sb;
                uint8_t* cp1 = dst_bank.planes[first_a + a][1] + sb;
                if (overwrite) {
                    for (uint32_t r = 0u; r < kStreamCosetSize; ++r) {
                        const size_t c_off = static_cast<size_t>(r) * plane_stride;
                        const size_t l_off = static_cast<size_t>(r) * local_stride;
                        std::memcpy(cp0 + c_off, lp0 + l_off, len);
                        std::memcpy(cp1 + c_off, lp1 + l_off, len);
                    }
                } else {
                    for (uint32_t r = 0u; r < kStreamCosetSize; ++r) {
                        const size_t c_off = static_cast<size_t>(r) * plane_stride;
                        const size_t l_off = static_cast<size_t>(r) * local_stride;
                        kt.xor_buf(cp0 + c_off, lp0 + l_off, len);
                        kt.xor_buf(cp1 + c_off, lp1 + l_off, len);
                    }
                }
            }
        } else {
            const uint8_t* d0 = d_base[0];
            const uint8_t* d1 = d_base[1];
            const uint8_t* d2 = d_base[2];
            const uint8_t* d3 = d_base[3];

            for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                const size_t s_off = static_cast<size_t>(j) * src_row_stride;
                const size_t l_off = static_cast<size_t>(j) * local_stride;
                const uint8_t* sp[4] = {d0 + s_off, d1 + s_off, d2 + s_off, d3 + s_off};
                for (uint32_t a = 0u; a < m_cnt; ++a) {
                    const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + l_off;
                    uint8_t* dp[4] = {
                        local_base[0] + a_off, local_base[1] + a_off,
                        local_base[2] + a_off, local_base[3] + a_off,
                    };
                    kt.scale_gf32(dp, sp, desc.lambda.gf32[a * num_groups], len);
                }
            }
            for (uint32_t t = 1u; t < num_groups; ++t) {
                const size_t t_off = static_cast<size_t>(t) * group_stride;
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t s_off = t_off + static_cast<size_t>(j) * src_row_stride;
                    const size_t l_off = static_cast<size_t>(j) * local_stride;
                    const uint8_t* sp[4] = {d0 + s_off, d1 + s_off, d2 + s_off, d3 + s_off};
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        const uint32_t w = desc.lambda.gf32[a * num_groups + t];
                        const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + l_off;
                        uint8_t* dp[4] = {
                            local_base[0] + a_off, local_base[1] + a_off,
                            local_base[2] + a_off, local_base[3] + a_off,
                        };
                        kt.mul_add_gf32(dp, sp, w, len);
                    }
                }
            }

            for (uint32_t a = 0u; a < m_cnt; ++a) {
                uint8_t* lp[4] = {
                    local_base[0] + static_cast<size_t>(a) * anchor_local_bytes,
                    local_base[1] + static_cast<size_t>(a) * anchor_local_bytes,
                    local_base[2] + static_cast<size_t>(a) * anchor_local_bytes,
                    local_base[3] + static_cast<size_t>(a) * anchor_local_bytes,
                };
                const PlaneSlab local_slab = make_slab4(lp[0], lp[1], lp[2], lp[3], local_stride);
                kt.fft_gf32(local_slab, kStreamCosetLogSize, desc.h_val[a], 0u, len);

                if (overwrite) {
                    for (uint32_t r = 0u; r < kStreamCosetSize; ++r) {
                        const size_t c_off = static_cast<size_t>(r) * plane_stride + sb;
                        const size_t l_off = static_cast<size_t>(r) * local_stride;
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            std::memcpy(dst_bank.planes[first_a + a][q] + c_off, lp[q] + l_off, len);
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < kStreamCosetSize; ++r) {
                        const size_t c_off = static_cast<size_t>(r) * plane_stride + sb;
                        const size_t l_off = static_cast<size_t>(r) * local_stride;
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            kt.xor_buf(dst_bank.planes[first_a + a][q] + c_off, lp[q] + l_off, len);
                        }
                    }
                }
            }
        }
    }

    // Fold a batch of precomputed descriptors `descs[0 .. desc_count - 1]` across
    // columns [b_begin, b_end) using outer L1d/L2 column-slab tiling (0 stack buffers!).
    void fold_desc_batch_slab_range(const ChunkFoldDesc* descs,
                                    uint32_t desc_count,
                                    CosetBank& dst_bank,
                                    uint32_t first_a,
                                    uint32_t m_cnt,
                                    uint8_t* const fold_scratch[4],
                                    uint8_t* const leaf_scratch[4],
                                    const KernelTable& kt,
                                    size_t b_begin,
                                    size_t b_end,
                                    bool overwrite_first) const noexcept {
        assert((b_begin & (kCacheLineBytes - 1u)) == 0u);
        assert((b_end & (kCacheLineBytes - 1u)) == 0u);
        assert(b_begin < b_end && b_end <= plane_stride);
        assert(desc_count > 0u);

        const size_t slab_step = compact_slab_step(cfg.parity_field, m_cnt);
        const size_t worker_off =
            static_cast<size_t>(m_cnt) * static_cast<size_t>(kStreamCosetSize) * b_begin;
        const size_t leaf_off = static_cast<size_t>(kStreamCosetSize) * b_begin;
        uint8_t* local_base[4] = {
            fold_scratch[0] + worker_off,
            fold_scratch[1] + worker_off,
            (plane_count > 2u) ? (fold_scratch[2] + worker_off) : nullptr,
            (plane_count > 3u) ? (fold_scratch[3] + worker_off) : nullptr,
        };
        uint8_t* leaf_local[4] = {
            (leaf_scratch[0] != nullptr) ? (leaf_scratch[0] + leaf_off) : nullptr,
            (leaf_scratch[1] != nullptr) ? (leaf_scratch[1] + leaf_off) : nullptr,
            (plane_count > 2u && leaf_scratch[2] != nullptr) ? (leaf_scratch[2] + leaf_off) : nullptr,
            (plane_count > 3u && leaf_scratch[3] != nullptr) ? (leaf_scratch[3] + leaf_off) : nullptr,
        };

        for (size_t sb = b_begin; sb < b_end; sb += slab_step) {
            const size_t rem = b_end - sb;
            const size_t len = (rem < slab_step) ? rem : slab_step;
            for (uint32_t i = 0u; i < desc_count; ++i) {
                fold_desc_compact_slab(descs[i], dst_bank, first_a, m_cnt, local_base, leaf_local, kt,
                                       sb, len, overwrite_first && (i == 0u));
            }
        }
    }

    // Fold ONE single chunk (either from ring_planes or evict_planes) into dst_bank
    // anchors [first_a, first_a + m_cnt) across all active_bytes (parallel if worthwhile).
    void fold_single_chunk_into_bank(uint8_t* const* src_planes,
                                     uint32_t src_row,
                                     uint64_t base_seq,
                                     uint16_t chunk_size,
                                     uint8_t log_size,
                                     uint8_t* ifft_valid_flag,
                                     CosetBank& dst_bank,
                                     uint32_t first_a,
                                     uint32_t m_cnt,
                                     uint8_t* const fold_scratch[4],
                                     uint8_t* const leaf_scratch[4],
                                     ChunkFoldDesc* desc_buf,
                                     const KernelTable& kt,
                                     const ParallelForFn& parallel_for,
                                     bool overwrite) const noexcept {
        assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
        const uint8_t needs_ifft = (*ifft_valid_flag == 0u) ? 1u : 0u;
        // Keep 16-row frontier leaves RAW in ring_planes when eff_max_chunk > 16 so
        // 256-chunk promotion stays O(1) with ZERO fft_gf8(4) inversions!
        const uint8_t preserve_raw =
            (needs_ifft != 0u && chunk_size == kStreamMinChunkSize &&
             eff_max_chunk > kStreamMinChunkSize && src_planes == ring_planes)
                ? 1u
                : 0u;

        if (use_contiguous_fold_fastpath(0u, active_bytes)) {
            fold_chunk_contiguous_bank(src_planes, src_row, base_seq, log_size, needs_ifft, preserve_raw,
                                       dst_bank, first_a, m_cnt, fold_scratch, leaf_scratch, kt, overwrite);
            if (preserve_raw == 0u) {
                *ifft_valid_flag = 1u;
            }
            return;
        }

        assert(desc_buf != nullptr);
        prepare_fold_desc(src_planes, src_row, base_seq, log_size, needs_ifft, preserve_raw,
                          dst_bank, first_a, m_cnt, desc_buf);

        const uint64_t work_rows = static_cast<uint64_t>(chunk_size) * static_cast<uint64_t>(m_cnt);
        const size_t num_tasks = choose_slab_tasks(work_rows, plane_count, active_bytes, parallel_for);
        if (num_tasks >= 2u) {
            const size_t total_lines = active_bytes / kCacheLineBytes;
            const size_t q_lines = total_lines / num_tasks;
            const size_t r_lines = total_lines % num_tasks;
            auto task_byte_offset = [q_lines, r_lines](size_t t) noexcept -> size_t {
                const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
                return line * kCacheLineBytes;
            };
            parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                const size_t b_begin = task_byte_offset(t_begin);
                const size_t b_end = task_byte_offset(t_end);
                if (b_begin < b_end) {
                    fold_desc_batch_slab_range(desc_buf, 1u, dst_bank, first_a, m_cnt,
                                               fold_scratch, leaf_scratch, kt, b_begin, b_end, overwrite);
                }
            });
        } else {
            fold_desc_batch_slab_range(desc_buf, 1u, dst_bank, first_a, m_cnt,
                                       fold_scratch, leaf_scratch, kt, 0u, active_bytes, overwrite);
        }
        if (preserve_raw == 0u) {
            *ifft_valid_flag = 1u;
        }
    }

    // ---- Bank Lifecycle: Init, Full Rebuild, Lazy Sync & Deadline Pacing ----

    void init_bank_anchors(CosetBank& bank, uint64_t base_batch_id) const noexcept {
        assert(base_batch_id <= kMaxCosetBatchId);
        const uint64_t avail_batches = (kMaxCosetBatchId - base_batch_id) + 1u;
        const uint8_t m = (avail_batches < bank_m) ? static_cast<uint8_t>(avail_batches) : bank_m;
        bank.base_batch_id = base_batch_id;
        bank.num_cosets = m;
        bank.live_first = 0u;
        for (uint8_t a = 0u; a < m; ++a) {
            bank.anchor_coords[a] = stream_parity_coset_coord(
                base_batch_id + a, cfg.parity_field, cfg.key_seed);
        }
    }

    void zero_bank_planes(CosetBank& bank, uint32_t first_a, uint32_t m_cnt) const noexcept {
        const size_t coset_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
        for (uint32_t a = 0u; a < m_cnt; ++a) {
            for (uint32_t q = 0u; q < plane_count; ++q) {
                std::memset(bank.planes[first_a + a][q], 0, coset_bytes);
            }
        }
    }

    // Synchronously build an entire CosetBank for `base_batch_id` from all committed chunks.
    void rebuild_bank_full(CosetBank& bank,
                           uint64_t base_batch_id,
                           uint8_t* const fold_scratch[4],
                           uint8_t* const leaf_scratch[4],
                           ChunkFoldDesc* desc_buf,
                           const KernelTable& kt,
                           const ParallelForFn& parallel_for) noexcept {
        ++rebuild_count;
        init_bank_anchors(bank, base_batch_id);
        const uint32_t m_cnt = bank.num_cosets;

        if (chunks_empty()) {
            zero_bank_planes(bank, 0u, m_cnt);
            bank.cov_lo = win_start;
            bank.cov_hi = win_start;
            bank.has_written = 1u;
            bank.state = BankState::Ready;
            return;
        }

        coalesce_chunks_for_rebuild(kt, &parallel_for);
        const uint32_t num_chunks = chunk_count;

        if (use_contiguous_fold_fastpath(0u, active_bytes)) {
            for (uint32_t i = 0u; i < num_chunks; ++i) {
                ChunkMeta& c = chunk_at(i);
                const uint32_t slot = static_cast<uint32_t>(c.base & ring_mask);
                const uint8_t needs_ifft = (c.ifft_valid == 0u) ? 1u : 0u;
                const uint8_t preserve_raw =
                    (needs_ifft != 0u && c.size == kStreamMinChunkSize &&
                     eff_max_chunk > kStreamMinChunkSize)
                        ? 1u
                        : 0u;
                fold_chunk_contiguous_bank(ring_planes, slot, c.base, c.log_size,
                                           needs_ifft, preserve_raw,
                                           bank, 0u, m_cnt, fold_scratch, leaf_scratch, kt,
                                           /*overwrite=*/(i == 0u));
                if (preserve_raw == 0u) {
                    c.ifft_valid = 1u;
                }
            }
        } else {
            assert(desc_buf != nullptr);
            const uint64_t work_rows = (committed_hi() - committed_lo()) * static_cast<uint64_t>(m_cnt);
            const size_t num_tasks = choose_slab_tasks(work_rows, plane_count, active_bytes, parallel_for);
            const size_t total_lines = active_bytes / kCacheLineBytes;
            const size_t q_lines = total_lines / num_tasks;
            const size_t r_lines = total_lines % num_tasks;
            auto task_byte_offset = [q_lines, r_lines](size_t t) noexcept -> size_t {
                const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
                return line * kCacheLineBytes;
            };

            // Process chunks in hoisted descriptor batches of <= desc_batch_cap (<= 64 chunks):
            // 1 weight preparation per chunk across ALL column slabs (4096 -> 64 preps at W=16,384!).
            for (uint32_t c_base = 0u; c_base < num_chunks; c_base += desc_batch_cap) {
                const uint32_t rem_c = num_chunks - c_base;
                const uint32_t b_cnt = (rem_c < desc_batch_cap) ? rem_c : desc_batch_cap;
                for (uint32_t j = 0u; j < b_cnt; ++j) {
                    const ChunkMeta& c = chunk_at(c_base + j);
                    const uint32_t slot = static_cast<uint32_t>(c.base & ring_mask);
                    const uint8_t needs_ifft = (c.ifft_valid == 0u) ? 1u : 0u;
                    const uint8_t preserve_raw =
                        (needs_ifft != 0u && c.size == kStreamMinChunkSize &&
                         eff_max_chunk > kStreamMinChunkSize)
                            ? 1u
                            : 0u;
                    prepare_fold_desc(ring_planes, slot, c.base, c.log_size,
                                      needs_ifft, preserve_raw,
                                      bank, 0u, m_cnt, &desc_buf[j]);
                }
                const bool overwrite_first = (c_base == 0u);
                if (num_tasks >= 2u) {
                    parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                        const size_t b_begin = task_byte_offset(t_begin);
                        const size_t b_end = task_byte_offset(t_end);
                        if (b_begin < b_end) {
                            fold_desc_batch_slab_range(desc_buf, b_cnt, bank, 0u, m_cnt,
                                                       fold_scratch, leaf_scratch, kt,
                                                       b_begin, b_end, overwrite_first);
                        }
                    });
                } else {
                    fold_desc_batch_slab_range(desc_buf, b_cnt, bank, 0u, m_cnt,
                                               fold_scratch, leaf_scratch, kt,
                                               0u, active_bytes, overwrite_first);
                }
                for (uint32_t j = 0u; j < b_cnt; ++j) {
                    if (desc_buf[j].preserve_raw_src == 0u) {
                        chunk_at(c_base + j).ifft_valid = 1u;
                    }
                }
            }
        }

        bank.cov_lo = committed_lo();
        bank.cov_hi = committed_hi();
        bank.has_written = 1u;
        bank.state = BankState::Ready;
    }

    // Apply retired evict_entries covering [bank.cov_lo, min(bank.cov_hi, c_lo)) to `bank`.
    void drain_evict_into_bank(CosetBank& bank,
                               uint64_t c_lo,
                               uint8_t* const fold_scratch[4],
                               uint8_t* const leaf_scratch[4],
                               ChunkFoldDesc* desc_buf,
                               const KernelTable& kt,
                               const ParallelForFn& parallel_for) noexcept {
        if (bank.state == BankState::Empty || bank.cov_lo >= c_lo) {
            return;
        }
        if (bank.cov_hi <= c_lo) {
            // Everything folded into this bank already expired!
            if (bank.state == BankState::Building) {
                const uint64_t c_hi = committed_hi();
                uint64_t start_pt = c_hi & ~static_cast<uint64_t>(eff_max_chunk - 1u);
                if (start_pt < c_lo) {
                    start_pt = c_hi;
                }
                bank.cov_lo = start_pt;
                bank.cov_hi = start_pt;
                bank.has_written = 0u;
            } else {
                bank.invalidate();
            }
            return;
        }

        const uint32_t first_a = bank.live_first;
        const uint32_t m_cnt = static_cast<uint32_t>(bank.num_cosets - first_a);
        assert(m_cnt >= 1u);

        uint64_t cur = bank.cov_lo;
        for (uint32_t i = 0u; i < evict_count && cur < c_lo; ++i) {
            EvictEntry& e = evict_entries[i];
            if (e.base + e.size <= cur) {
                continue;
            }
            if (e.base != cur || e.base + e.size > c_lo) {
                // Should never happen by Invariant E; defensively invalidate.
                bank.invalidate();
                return;
            }
            fold_single_chunk_into_bank(evict_planes, e.stash_row, e.base, e.size, e.log_size,
                                        &e.ifft_valid, bank, first_a, m_cnt,
                                        fold_scratch, leaf_scratch, desc_buf, kt, parallel_for,
                                        /*overwrite=*/false);
            cur += e.size;
        }
        if (cur != c_lo) {
            bank.invalidate();
            return;
        }
        bank.cov_lo = c_lo;
    }

    // Complete any remaining unfolded chunks of a Building bank synchronously.
    void finish_building_bank(CosetBank& bank,
                              uint8_t* const fold_scratch[4],
                              uint8_t* const leaf_scratch[4],
                              ChunkFoldDesc* desc_buf,
                              const KernelTable& kt,
                              const ParallelForFn& parallel_for) noexcept {
        assert(bank.state == BankState::Building);
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        const uint32_t first_a = bank.live_first;
        const uint32_t m_cnt = static_cast<uint32_t>(bank.num_cosets - first_a);

        // Drain any expired left overlap first.
        if (bank.cov_lo < c_lo) {
            drain_evict_into_bank(bank, c_lo, fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
            if (bank.state == BankState::Empty) {
                return;
            }
        }

        // Fold remaining left chunks right-to-left down to c_lo.
        const uint64_t old_cov_lo = bank.cov_lo;
        while (bank.cov_lo > c_lo) {
            try_promote_ending_at(bank.cov_lo, c_lo, kt, &parallel_for);
            const uint32_t idx = find_chunk_ending_at(bank.cov_lo);
            assert(idx < chunk_count);
            ChunkMeta& c = chunk_at(idx);
            const uint32_t slot = static_cast<uint32_t>(c.base & ring_mask);
            const bool overwrite = (bank.has_written == 0u);
            fold_single_chunk_into_bank(ring_planes, slot, c.base, c.size, c.log_size,
                                        &c.ifft_valid, bank, first_a, m_cnt,
                                        fold_scratch, leaf_scratch, desc_buf, kt, parallel_for, overwrite);
            bank.has_written = 1u;
            bank.cov_lo = c.base;
        }

        // Fold remaining right chunks up to c_hi.
        const uint64_t old_cov_hi = bank.cov_hi;
        bool advanced_hi = false;
        while (bank.cov_hi < c_hi) {
            const uint32_t idx = find_chunk_starting_at(bank.cov_hi);
            assert(idx < chunk_count);
            try_promote_at_start(idx, c_hi, kt, &parallel_for);
            ChunkMeta& c = chunk_at(idx);
            const uint32_t slot = static_cast<uint32_t>(c.base & ring_mask);
            const bool overwrite = (bank.has_written == 0u);
            fold_single_chunk_into_bank(ring_planes, slot, c.base, c.size, c.log_size,
                                        &c.ifft_valid, bank, first_a, m_cnt,
                                        fold_scratch, leaf_scratch, desc_buf, kt, parallel_for, overwrite);
            bank.has_written = 1u;
            bank.cov_hi = c.base + c.size;
            advanced_hi = true;
        }

        if (bank.has_written == 0u) {
            zero_bank_planes(bank, first_a, m_cnt);
            bank.has_written = 1u;
        }
        bank.state = BankState::Ready;
        if (bank.cov_lo < old_cov_lo &&
            (old_cov_lo & static_cast<uint64_t>(eff_max_chunk - 1u)) != 0u) {
            promote_aligned_block_containing(old_cov_lo, kt, parallel_for);
        }
        if (advanced_hi) {
            promote_aligned_block_containing(old_cov_hi, kt, parallel_for);
            promote_raw_right_frontier(kt, parallel_for);
        }
    }

    // Retry O(1) chunk coalescing on the aligned eff_max_chunk block containing `pos`
    // once a bank coverage boundary advances past `pos` (catches released blocks behind
    // >= 2 newer blocks for both Flat256 and DyadicRamp, including partial boundary blocks).
    void promote_aligned_block_containing(uint64_t pos,
                                          const KernelTable& kt,
                                          const ParallelForFn& parallel_for) noexcept {
        if (eff_max_chunk <= kStreamMinChunkSize || chunk_count < 2u) {
            return;
        }
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        const uint64_t blk_base = pos & ~static_cast<uint64_t>(eff_max_chunk - 1u);
        if (c_hi <= blk_base) {
            return;
        }
        const uint64_t seg_lo = (blk_base > c_lo) ? blk_base : c_lo;
        const uint64_t avail = c_hi - blk_base;
        const uint64_t seg_hi = (avail >= eff_max_chunk) ? (blk_base + eff_max_chunk) : c_hi;
        if (seg_hi <= seg_lo || (seg_hi - seg_lo) <= kStreamMinChunkSize) {
            return;
        }
        if (cfg.chunk_schedule == StreamChunkSchedule::Flat256) {
            if (seg_lo != blk_base || (seg_hi - seg_lo) < eff_max_chunk) {
                return;
            }
            const uint32_t idx = find_chunk_starting_at(blk_base);
            if (idx < chunk_count && chunk_at(idx).size < eff_max_chunk) {
                (void)try_promote_at_start(idx, seg_hi, kt, &parallel_for);
            }
            return;
        }
        (void)coalesce_chunks_in_range(seg_lo, seg_hi, kt, &parallel_for);
    }

    // O(1) chunk coalescing near the right frontier after active_bank or next_bank
    // syncs past aligned eff_max_chunk blocks (0 fft_gf8 calls for Flat256 raw leaves).
    void promote_raw_right_frontier(const KernelTable& kt,
                                    const ParallelForFn& parallel_for) noexcept {
        if (eff_max_chunk <= kStreamMinChunkSize || chunk_count < 2u) {
            return;
        }
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        const uint64_t aligned_end = c_hi & ~static_cast<uint64_t>(eff_max_chunk - 1u);
        if (cfg.chunk_schedule == StreamChunkSchedule::DyadicRamp && c_hi > aligned_end) {
            const uint64_t tail_lo = (aligned_end > c_lo) ? aligned_end : c_lo;
            (void)coalesce_chunks_in_range(tail_lo, c_hi, kt, &parallel_for);
        }
        if (aligned_end <= c_lo) {
            return;
        }
        // Inspect the two most recent aligned blocks at the right frontier; stepping past
        // an already-promoted newest block catches a preceding block previously pinned by next_bank.
        uint64_t cur_end = aligned_end;
        for (uint32_t tries = 0u;
             tries < 2u && cur_end >= eff_max_chunk && cur_end - eff_max_chunk >= c_lo;
             ++tries) {
            const uint64_t blk_base = cur_end - eff_max_chunk;
            const uint32_t idx = find_chunk_starting_at(blk_base);
            if (idx >= chunk_count) {
                break;
            }
            if (chunk_at(idx).size >= eff_max_chunk) {
                cur_end = blk_base;
                continue;
            }
            const bool promoted = (cfg.chunk_schedule == StreamChunkSchedule::Flat256)
                                      ? try_promote_at_start(idx, cur_end, kt, &parallel_for)
                                      : coalesce_chunks_in_range(blk_base, cur_end, kt, &parallel_for);
            if (!promoted) {
                break;
            }
            cur_end = blk_base;
        }
    }

    // Reconstruct a deferred straddling transformed front chunk (`pending_front`) lazily
    // inside emit_repair_batch() (with ParallelForFn available!), push surviving dyadic
    // subchunks onto the front of `chunks`, and reconcile live banks for the retired prefix.
    // Returns the materialized chunk size (0 if no pending_front was active).
    uint16_t materialize_pending_front(uint8_t* const fold_scratch[4],
                                       uint8_t* const leaf_scratch[4],
                                       ChunkFoldDesc* desc_buf,
                                       const KernelTable& kt,
                                       const ParallelForFn& parallel_for) noexcept {
        if (!pending_front.active()) {
            return 0u;
        }
        const PendingFront pf = pending_front;
        const uint64_t pf_end = pf.base + pf.size;
        assert(win_start > pf.base && win_start < pf_end);

        const uint32_t pf_slot = static_cast<uint32_t>(pf.base & ring_mask);
        assert(pf_slot + pf.size <= ring_cap);
        const uint32_t surv_begin = static_cast<uint32_t>(win_start - pf.base);
        assert(pf.saved_rows <= surv_begin && surv_begin < pf.size);

        // 1. Dyadically split [pf.base, pf_end) at ret_end = min(align_up(win_start, 16), pf_end).
        const uint64_t aligned_lo =
            (win_start + (kStreamMinChunkSize - 1u)) & ~static_cast<uint64_t>(kStreamMinChunkSize - 1u);
        const uint64_t ret_end = (aligned_lo < pf_end) ? aligned_lo : pf_end;

        ChunkMeta retired[8];
        ChunkMeta surviving[8];
        uint32_t num_retired = 0u;
        uint32_t num_surviving = 0u;
        ChunkMeta cur{pf.base, pf.size, pf.log_size, 0u};
        while (cur.base < ret_end) {
            if (cur.base + cur.size <= ret_end) {
                retired[num_retired++] = cur;
                cur.base += cur.size;
                cur.size = 0u;
                break;
            }
            const uint16_t half = static_cast<uint16_t>(cur.size >> 1u);
            const uint8_t half_log = static_cast<uint8_t>(cur.log_size - 1u);
            if (cur.base + half <= ret_end) {
                retired[num_retired++] = ChunkMeta{cur.base, half, half_log, 0u};
                cur = ChunkMeta{cur.base + half, half, half_log, 0u};
            } else {
                surviving[num_surviving++] = ChunkMeta{cur.base + half, half, half_log, 0u};
                cur = ChunkMeta{cur.base, half, half_log, 0u};
            }
        }
        if (cur.size > 0u) {
            surviving[num_surviving++] = cur;
        }
        for (uint32_t i = 0u; i < num_surviving; ++i) {
            push_chunk_front(surviving[i]);
        }

        const size_t num_tasks = choose_slab_tasks(pf.size, plane_count, active_bytes, parallel_for);
        const size_t total_lines = active_bytes / kCacheLineBytes;
        const size_t q_lines = total_lines / num_tasks;
        const size_t r_lines = total_lines % num_tasks;
        auto task_byte_offset = [q_lines, r_lines](size_t t) noexcept -> size_t {
            const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
            return line * kCacheLineBytes;
        };

        // Helper to copy a contiguous row range [row_begin, row_end) between plane buffers.
        auto copy_rows_full = [&](uint8_t* const* dst_p, uint32_t dst_row0,
                                  uint8_t* const* src_p, uint32_t src_row0,
                                  uint32_t row_cnt) noexcept {
            if (row_cnt == 0u) {
                return;
            }
            const size_t d_off = static_cast<size_t>(dst_row0) * plane_stride;
            const size_t s_off = static_cast<size_t>(src_row0) * plane_stride;
            if (active_bytes == plane_stride) {
                const size_t bytes = static_cast<size_t>(row_cnt) * plane_stride;
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    std::memcpy(dst_p[q] + d_off, src_p[q] + s_off, bytes);
                }
            } else {
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    for (uint32_t r = 0u; r < row_cnt; ++r) {
                        std::memcpy(dst_p[q] + d_off + static_cast<size_t>(r) * plane_stride,
                                    src_p[q] + s_off + static_cast<size_t>(r) * plane_stride,
                                    active_bytes);
                    }
                }
            }
        };

        // Fastpath when ret_end == pf_end (e.g., 100% of W <= 128 16-row splits & last-16-row cuts):
        // The entire chunk `pf` is retired, so fold its ALREADY-COMPUTED d_tilde out of live banks
        // BEFORE running fft_gf8 (saving an entire ifft_gf8 recomputation on every retirement!).
        if (ret_end == pf_end) {
            if (pf.saved_rows > 0u) {
                copy_rows_full(pending_planes, pf.saved_rows,
                               ring_planes, pf_slot + pf.saved_rows,
                               static_cast<uint32_t>(pf.size - pf.saved_rows));
            }
            if (chunks_empty()) {
                invalidate_all_banks();
            } else {
                const uint64_t c_lo = committed_lo();
                const uint64_t c_hi = committed_hi();
                assert(c_lo == pf_end);
                const uint64_t committed_rows = c_hi - c_lo;
                uint8_t* const* dtilde_planes = (pf.saved_rows > 0u) ? pending_planes : ring_planes;
                const uint32_t dtilde_row = (pf.saved_rows > 0u) ? 0u : pf_slot;
                uint8_t already_ifft = 1u;

                CosetBank* banks[2] = {&active_bank, &next_bank};
                for (uint32_t bi = 0u; bi < 2u; ++bi) {
                    CosetBank& b = *banks[bi];
                    const bool is_active = (bi == 0u);
                    if (b.state == BankState::Empty || b.cov_lo >= pf_end) {
                        continue;
                    }
                    if (b.cov_hi <= c_lo || b.cov_lo >= c_hi || b.has_written == 0u) {
                        if (b.state == BankState::Building && b.cov_hi <= c_lo) {
                            uint64_t start_pt = c_hi & ~static_cast<uint64_t>(eff_max_chunk - 1u);
                            if (start_pt < c_lo) {
                                start_pt = c_hi;
                            }
                            b.cov_lo = start_pt;
                            b.cov_hi = start_pt;
                            b.has_written = 0u;
                        } else {
                            b.invalidate();
                        }
                        continue;
                    }
                    const uint64_t ret_rows = c_lo - b.cov_lo;
                    const uint64_t add_right = (b.cov_hi < c_hi) ? (c_hi - b.cov_hi) : 0u;
                    const uint64_t delta_rows = is_active ? (ret_rows + add_right) : ret_rows;
                    if (delta_rows * 2u >= committed_rows) {
                        b.invalidate();
                        continue;
                    }
                    if (b.cov_lo < pf.base) {
                        drain_evict_into_bank(b, pf.base, fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
                        if (b.state == BankState::Empty) {
                            continue;
                        }
                    }
                    if (b.cov_lo != pf.base || b.cov_hi < pf_end) {
                        b.invalidate();
                        continue;
                    }
                    const uint32_t first_a = b.live_first;
                    const uint32_t m_cnt = static_cast<uint32_t>(b.num_cosets - first_a);
                    fold_single_chunk_into_bank(dtilde_planes, dtilde_row, pf.base, pf.size, pf.log_size,
                                                &already_ifft, b, first_a, m_cnt,
                                                fold_scratch, leaf_scratch, desc_buf, kt, parallel_for,
                                                /*overwrite=*/false);
                    b.cov_lo = pf_end;
                }
                clear_evict_stash();
            }

            // Now invert d_tilde -> RAW for the surviving left-tail rows [win_start, pf_end).
            uint8_t* const* fft_planes = (pf.saved_rows > 0u) ? pending_planes : ring_planes;
            const size_t fft_off = (pf.saved_rows > 0u) ? 0u : (static_cast<size_t>(pf_slot) * plane_stride);
            if (num_tasks >= 2u) {
                parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                    const size_t b_begin = task_byte_offset(t_begin);
                    const size_t b_end = task_byte_offset(t_end);
                    if (b_begin < b_end) {
                        for (uint32_t q = 0u; q < plane_count; ++q) {
                            kt.fft_gf8(fft_planes[q] + fft_off, plane_stride,
                                       pf.log_size, /*shift=*/0u, b_begin, b_end);
                        }
                    }
                });
            } else {
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    kt.fft_gf8(fft_planes[q] + fft_off, plane_stride,
                               pf.log_size, /*shift=*/0u, 0u, active_bytes);
                }
            }
            if (pf.saved_rows > 0u) {
                copy_rows_full(ring_planes, pf_slot + surv_begin,
                               pending_planes, surv_begin,
                               static_cast<uint32_t>(pf.size - surv_begin));
            }
            pending_front.clear();
            return pf.size;
        }

        // 2. General partial split (ret_end < pf_end): reconstruct RAW rows of `pf`.
        if (pf.saved_rows == 0u) {
            const size_t row_off = static_cast<size_t>(pf_slot) * plane_stride;
            if (num_tasks >= 2u) {
                parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                    const size_t b_begin = task_byte_offset(t_begin);
                    const size_t b_end = task_byte_offset(t_end);
                    if (b_begin < b_end) {
                        for (uint32_t q = 0u; q < plane_count; ++q) {
                            kt.fft_gf8(ring_planes[q] + row_off, plane_stride,
                                       pf.log_size, /*shift=*/0u, b_begin, b_end);
                        }
                    }
                });
            } else {
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    kt.fft_gf8(ring_planes[q] + row_off, plane_stride,
                               pf.log_size, /*shift=*/0u, 0u, active_bytes);
                }
            }
        } else if (num_tasks >= 2u) {
            parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                const size_t b_begin = task_byte_offset(t_begin);
                const size_t b_end = task_byte_offset(t_end);
                if (b_begin < b_end) {
                    const size_t len = b_end - b_begin;
                    for (uint32_t q = 0u; q < plane_count; ++q) {
                        for (uint32_t r = pf.saved_rows; r < pf.size; ++r) {
                            std::memcpy(pending_planes[q] + static_cast<size_t>(r) * plane_stride + b_begin,
                                        ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride + b_begin,
                                        len);
                        }
                        kt.fft_gf8(pending_planes[q], plane_stride,
                                   pf.log_size, /*shift=*/0u, b_begin, b_end);
                        for (uint32_t r = surv_begin; r < pf.size; ++r) {
                            std::memcpy(ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride + b_begin,
                                        pending_planes[q] + static_cast<size_t>(r) * plane_stride + b_begin,
                                        len);
                        }
                    }
                }
            });
        } else {
            copy_rows_full(pending_planes, pf.saved_rows,
                           ring_planes, pf_slot + pf.saved_rows,
                           static_cast<uint32_t>(pf.size - pf.saved_rows));
            for (uint32_t q = 0u; q < plane_count; ++q) {
                kt.fft_gf8(pending_planes[q], plane_stride,
                           pf.log_size, /*shift=*/0u, 0u, active_bytes);
            }
            copy_rows_full(ring_planes, pf_slot + surv_begin,
                           pending_planes, surv_begin,
                           static_cast<uint32_t>(pf.size - surv_begin));
        }

        // 3. Reconcile active_bank and next_bank for retired prefix [pf.base, ret_end).
        if (chunks_empty()) {
            invalidate_all_banks();
            pending_front.clear();
            return pf.size;
        }

        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        assert(c_lo == ret_end);
        const uint64_t committed_rows = c_hi - c_lo;
        const uint32_t ret_count_rows = static_cast<uint32_t>(ret_end - pf.base);

        // If pf.saved_rows == 0, RAW rows currently sit in ring_planes (which holds live left-tail
        // rows [win_start, ret_end) that MUST stay RAW!). Copy ONLY the retired prefix into
        // pending_planes on demand if any live bank actually needs it.
        bool retired_in_pending = (pf.saved_rows > 0u);
        uint8_t retired_ifft[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

        CosetBank* banks[2] = {&active_bank, &next_bank};
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            CosetBank& b = *banks[bi];
            const bool is_active = (bi == 0u);
            if (b.state == BankState::Empty || b.cov_lo >= ret_end) {
                continue;
            }
            if (b.cov_hi <= c_lo || b.cov_lo >= c_hi || b.has_written == 0u) {
                if (b.state == BankState::Building && b.cov_hi <= c_lo) {
                    uint64_t start_pt = c_hi & ~static_cast<uint64_t>(eff_max_chunk - 1u);
                    if (start_pt < c_lo) {
                        start_pt = c_hi;
                    }
                    b.cov_lo = start_pt;
                    b.cov_hi = start_pt;
                    b.has_written = 0u;
                } else {
                    b.invalidate();
                }
                continue;
            }

            const uint64_t ret_rows = c_lo - b.cov_lo;
            const uint64_t add_right = (b.cov_hi < c_hi) ? (c_hi - b.cov_hi) : 0u;
            const uint64_t delta_rows = is_active ? (ret_rows + add_right) : ret_rows;
            if (delta_rows * 2u >= committed_rows) {
                b.invalidate();
                continue;
            }

            if (b.cov_lo < pf.base) {
                drain_evict_into_bank(b, pf.base, fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
                if (b.state == BankState::Empty) {
                    continue;
                }
            }
            if (b.cov_lo != pf.base || b.cov_hi < ret_end) {
                b.invalidate();
                continue;
            }

            if (!retired_in_pending) {
                copy_rows_full(pending_planes, 0u, ring_planes, pf_slot, ret_count_rows);
                retired_in_pending = true;
            }

            const uint32_t first_a = b.live_first;
            const uint32_t m_cnt = static_cast<uint32_t>(b.num_cosets - first_a);
            for (uint32_t k = 0u; k < num_retired; ++k) {
                const ChunkMeta& rc = retired[k];
                const uint32_t prow = static_cast<uint32_t>(rc.base - pf.base);
                fold_single_chunk_into_bank(pending_planes, prow, rc.base, rc.size, rc.log_size,
                                            &retired_ifft[k], b, first_a, m_cnt,
                                            fold_scratch, leaf_scratch, desc_buf, kt, parallel_for,
                                            /*overwrite=*/false);
            }
            b.cov_lo = ret_end;
        }

        // All evict_stash entries were strictly < pf.base; both banks now have cov_lo >= ret_end (or Empty).
        clear_evict_stash();
        pending_front.clear();
        return pf.size;
    }

    // Ensure `active_bank` is Ready and synced to exact current committed [c_lo, c_hi)
    // for `batch_id`, and drain/reclaim evict_stash cleanly for BOTH banks!
    void ensure_active_bank_ready(uint64_t batch_id,
                                  uint8_t* const fold_scratch[4],
                                  uint8_t* const leaf_scratch[4],
                                  ChunkFoldDesc* desc_buf,
                                  const KernelTable& kt,
                                  const ParallelForFn& parallel_for) noexcept {
        assert(!chunks_empty());
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        const uint64_t committed_rows = c_hi - c_lo;

        // Check if active_bank covers `batch_id`; if not, see if next_bank matches!
        auto bank_contains_batch = [](const CosetBank& b, uint64_t bid) noexcept -> bool {
            return b.state != BankState::Empty &&
                   bid >= b.base_batch_id &&
                   bid < b.base_batch_id + b.num_cosets;
        };

        if (!bank_contains_batch(active_bank, batch_id)) {
            if (use_next_bank && bank_contains_batch(next_bank, batch_id)) {
                const CosetBank tmp = active_bank;
                active_bank = next_bank;
                next_bank = tmp;
                next_bank.invalidate();
            } else {
                active_bank.invalidate();
            }
        }

        if (active_bank.state != BankState::Empty) {
            active_bank.live_first = static_cast<uint8_t>(batch_id - active_bank.base_batch_id);
        }

        if (active_bank.state == BankState::Ready) {
            // E3 drift_limit fix: rebuild cleanly when delta_rows >= committed_rows / 2!
            const uint64_t ret_rows = (active_bank.cov_lo < c_lo) ? (c_lo - active_bank.cov_lo) : 0u;
            const uint64_t add_rows = (active_bank.cov_hi < c_hi) ? (c_hi - active_bank.cov_hi) : 0u;
            const uint64_t drift_rows = ret_rows + add_rows;

            if (active_bank.cov_hi <= c_lo || active_bank.cov_lo >= c_hi ||
                drift_rows * 2u >= committed_rows) {
                active_bank.invalidate();
            } else {
                if (ret_rows > 0u) {
                    drain_evict_into_bank(active_bank, c_lo, fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
                }
                if (active_bank.state == BankState::Ready && active_bank.cov_hi < c_hi) {
                    const uint64_t old_cov_hi = active_bank.cov_hi;
                    const uint32_t first_a = active_bank.live_first;
                    const uint32_t m_cnt = static_cast<uint32_t>(active_bank.num_cosets - first_a);
                    uint32_t idx = find_chunk_starting_at(active_bank.cov_hi);
                    assert(idx < chunk_count);
                    while (idx < chunk_count) {
                        ChunkMeta& c = chunk_at(idx);
                        const uint32_t slot = static_cast<uint32_t>(c.base & ring_mask);
                        fold_single_chunk_into_bank(ring_planes, slot, c.base, c.size, c.log_size,
                                                    &c.ifft_valid, active_bank, first_a, m_cnt,
                                                    fold_scratch, leaf_scratch, desc_buf, kt, parallel_for,
                                                    /*overwrite=*/false);
                        active_bank.cov_hi = c.base + c.size;
                        ++idx;
                    }
                    assert(active_bank.cov_hi == c_hi);
                    promote_aligned_block_containing(old_cov_hi, kt, parallel_for);
                    promote_raw_right_frontier(kt, parallel_for);
                }
            }
        } else if (active_bank.state == BankState::Building) {
            // Apply the same >= committed_rows / 2 drift gate so a high-drift Building bank
            // switches to a single batched rebuild_bank_full instead of per-chunk DRAM passes.
            if (active_bank.has_written == 0u ||
                active_bank.cov_hi <= c_lo ||
                active_bank.cov_lo >= c_hi) {
                active_bank.invalidate();
            } else {
                const uint64_t ret_rows = (active_bank.cov_lo < c_lo) ? (c_lo - active_bank.cov_lo) : 0u;
                const uint64_t unfolded_left = (active_bank.cov_lo > c_lo) ? (active_bank.cov_lo - c_lo) : 0u;
                const uint64_t unfolded_right = (active_bank.cov_hi < c_hi) ? (c_hi - active_bank.cov_hi) : 0u;
                const uint64_t delta_rows = ret_rows + unfolded_left + unfolded_right;
                if (delta_rows * 2u >= committed_rows) {
                    active_bank.invalidate();
                } else {
                    finish_building_bank(active_bank, fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
                }
            }
        }

        // Sync next_bank's expired left overlap (if any) BEFORE reclaiming evict_stash!
        if (next_bank.state != BankState::Empty && next_bank.cov_lo < c_lo) {
            drain_evict_into_bank(next_bank, c_lo, fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
        }
        clear_evict_stash();

        // If active_bank still needs a full rebuild, invalidate any incompatible next_bank
        // BEFORE rebuild_bank_full() so coalesce_chunks_for_rebuild() is not pinned by it.
        if (active_bank.state != BankState::Ready) {
            if (next_bank.state != BankState::Empty) {
                const uint64_t avail_batches = (kMaxCosetBatchId - batch_id) + 1u;
                const uint8_t new_m = (avail_batches < bank_m) ? static_cast<uint8_t>(avail_batches) : bank_m;
                if (new_m > kMaxCosetBatchId - batch_id ||
                    next_bank.base_batch_id != batch_id + new_m) {
                    next_bank.invalidate();
                }
            }
            rebuild_bank_full(active_bank, batch_id, fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
        }
    }

    // De-amortized right-to-left cost-weighted deadline pacing of `next_bank` across the
    // outgoing active_bank's repair interval [first_rseq, active_end_rseq).
    // Called BEFORE swapping banks so all slots consumed by [first_rseq, first_rseq + m)
    // (including batch completion and full-window single emits) credit their exact deadline share!
    void step_next_bank_pacing(uint64_t first_rseq,
                               uint32_t emitted_in_call,
                               bool defer_if_slack,
                               uint8_t* const fold_scratch[4],
                               uint8_t* const leaf_scratch[4],
                               ChunkFoldDesc* desc_buf,
                               const KernelTable& kt,
                               const ParallelForFn& parallel_for) noexcept {
        if (!use_next_bank || repair_exhausted || chunks_empty() ||
            active_bank.state != BankState::Ready ||
            active_bank.cov_lo != committed_lo() ||
            active_bank.cov_hi != committed_hi()) {
            return;
        }
        // Only pace if there is a valid next batch_id without uint64_t overflow.
        if (active_bank.num_cosets > kMaxCosetBatchId - active_bank.base_batch_id) {
            return;
        }
        const uint64_t next_base_batch = active_bank.base_batch_id + active_bank.num_cosets;
        if (next_bank.state != BankState::Empty && next_bank.base_batch_id != next_base_batch) {
            next_bank.invalidate();
        }
        const uint64_t active_end_rseq = next_base_batch << kStreamCosetLogSize;
        if (first_rseq >= active_end_rseq) {
            return;
        }
        const uint64_t avail_r = active_end_rseq - first_rseq;
        if (static_cast<uint64_t>(emitted_in_call) > avail_r) {
            return;
        }
        const uint32_t rem_before = static_cast<uint32_t>(avail_r);
        const uint32_t rem_after = rem_before - emitted_in_call;
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();

        // If next_bank finished early (Ready) and new right-hand chunks arrived before rollover,
        // reopen it to Building (preserving existing coverage & has_written) to pace the suffix!
        if (next_bank.state == BankState::Ready) {
            if (next_bank.cov_lo == c_lo && next_bank.cov_hi == c_hi) {
                return;
            }
            if (next_bank.cov_lo < c_lo || next_bank.cov_hi < c_lo || next_bank.cov_lo > c_hi) {
                next_bank.invalidate();
            } else {
                next_bank.state = BankState::Building;
            }
        }

        // Start building next_bank right-to-left only when within deadline window so it
        // finishes right at rollover without sitting idle absorbing extra leaf retirements.
        bool started_now = false;
        uint32_t threshold = 1u;
        if (next_bank.state == BankState::Empty) {
            const uint32_t base_chunks =
                static_cast<uint32_t>((c_hi - c_lo + eff_max_chunk - 1u) / eff_max_chunk);
            const uint32_t margin = (base_chunks <= 6u) ? 2u : 4u;
            threshold = base_chunks + margin;
            if (rem_after >= threshold) {
                return;
            }
            if (defer_if_slack && rem_after > 0u && rem_after >= base_chunks) {
                return;
            }
            if (rem_after == 0u) {
                // Microbatch crossed the full remaining deadline right at bank rollover:
                // build next_bank in one batched pass before swapping!
                rebuild_bank_full(next_bank, next_base_batch,
                                  fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
                return;
            }
            init_bank_anchors(next_bank, next_base_batch);
            uint64_t start_pt = c_hi & ~static_cast<uint64_t>(eff_max_chunk - 1u);
            if (start_pt < c_lo) {
                start_pt = c_hi;
            }
            next_bank.cov_lo = start_pt;
            next_bank.cov_hi = start_pt;
            next_bank.has_written = 0u;
            next_bank.state = BankState::Building;
            started_now = true;
        }

        if (next_bank.state != BankState::Building) {
            return;
        }

        // Cost-weighted deadline pacing: each chunk costs (size + kChunkFixedCost) so a
        // full 256-chunk costs 320 units and a 16-row leaf costs 80 units (preventing 15
        // right-frontier 16-leaves from dumping into a single repair!).
        constexpr uint64_t kChunkFixedCost = 64u;
        const uint64_t left_rows = (next_bank.cov_lo > c_lo) ? (next_bank.cov_lo - c_lo) : 0u;
        const uint64_t right_rows = (c_hi > next_bank.cov_hi) ? (c_hi - next_bank.cov_hi) : 0u;
        if (left_rows == 0u && right_rows == 0u) {
            if (next_bank.has_written == 0u) {
                zero_bank_planes(next_bank, 0u, next_bank.num_cosets);
                next_bank.has_written = 1u;
            }
            next_bank.state = BankState::Ready;
            return;
        }
        if (defer_if_slack && rem_after > 0u) {
            const uint64_t rem_chunks_est = (left_rows + right_rows + eff_max_chunk - 1u) / eff_max_chunk;
            if (static_cast<uint64_t>(rem_after) >= rem_chunks_est) {
                return;
            }
        }

        if (rem_after == 0u &&
            (next_bank.has_written == 0u || (left_rows + right_rows) * 2u >= (c_hi - c_lo))) {
            next_bank.invalidate();
            rebuild_bank_full(next_bank, next_base_batch,
                              fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
            return;
        }

        uint64_t rem_cost = 0u;
        if (left_rows > 0u) {
            const uint32_t left_end = find_chunk_ending_at(next_bank.cov_lo);
            if (left_end < chunk_count) {
                rem_cost += left_rows + static_cast<uint64_t>(left_end + 1u) * kChunkFixedCost;
            }
        }
        if (right_rows > 0u) {
            const uint32_t right_start = find_chunk_starting_at(next_bank.cov_hi);
            if (right_start < chunk_count) {
                rem_cost += right_rows + static_cast<uint64_t>(chunk_count - right_start) * kChunkFixedCost;
            }
        }

        const uint32_t hi_rem = started_now
                                    ? ((rem_before < threshold) ? rem_before : threshold)
                                    : rem_before;
        const uint32_t credited = (hi_rem > rem_after) ? (hi_rem - rem_after) : 1u;
        uint64_t cost_budget =
            (sat_mul_u64(rem_cost, static_cast<uint64_t>(credited)) + hi_rem - 1u) / hi_rem;
        if (cost_budget > rem_cost) {
            cost_budget = rem_cost;
        }
        if (cost_budget == 0u) {
            cost_budget = 1u;
        }

        const uint32_t m_cnt = next_bank.num_cosets;
        const uint64_t old_cov_lo = next_bank.cov_lo;
        const uint64_t old_cov_hi = next_bank.cov_hi;
        uint64_t cost_done = 0u;
        bool advanced_hi = false;
        while (cost_done < cost_budget) {
            // Interleave newly completed full eff_max_chunk blocks on the right immediately
            // (using wrap-safe subtraction for streams near kStreamMaxSequence!).
            const bool fold_right_full =
                (c_hi >= next_bank.cov_hi && (c_hi - next_bank.cov_hi) >= eff_max_chunk) &&
                ((next_bank.cov_hi & static_cast<uint64_t>(eff_max_chunk - 1u)) == 0u);
            if (!fold_right_full && next_bank.cov_lo > c_lo) {
                try_promote_ending_at(next_bank.cov_lo, c_lo, kt, &parallel_for);
                const uint32_t idx = find_chunk_ending_at(next_bank.cov_lo);
                if (idx >= chunk_count) {
                    next_bank.invalidate();
                    return;
                }
                ChunkMeta& c = chunk_at(idx);
                const uint64_t c_cost = static_cast<uint64_t>(c.size) + kChunkFixedCost;
                if (cost_done > 0u && rem_after > 0u &&
                    cost_done + c_cost > cost_budget + kChunkFixedCost) {
                    break;
                }
                const uint32_t slot = static_cast<uint32_t>(c.base & ring_mask);
                const bool overwrite = (next_bank.has_written == 0u);
                fold_single_chunk_into_bank(ring_planes, slot, c.base, c.size, c.log_size,
                                            &c.ifft_valid, next_bank, 0u, m_cnt,
                                            fold_scratch, leaf_scratch, desc_buf, kt, parallel_for, overwrite);
                next_bank.has_written = 1u;
                next_bank.cov_lo = c.base;
                cost_done += c_cost;
            } else if (next_bank.cov_hi < c_hi) {
                const uint32_t idx = find_chunk_starting_at(next_bank.cov_hi);
                if (idx >= chunk_count) {
                    next_bank.invalidate();
                    return;
                }
                try_promote_at_start(idx, c_hi, kt, &parallel_for);
                ChunkMeta& c = chunk_at(idx);
                const uint64_t c_cost = static_cast<uint64_t>(c.size) + kChunkFixedCost;
                if (cost_done > 0u && rem_after > 0u &&
                    cost_done + c_cost > cost_budget + kChunkFixedCost) {
                    break;
                }
                const uint32_t slot = static_cast<uint32_t>(c.base & ring_mask);
                const bool overwrite = (next_bank.has_written == 0u);
                fold_single_chunk_into_bank(ring_planes, slot, c.base, c.size, c.log_size,
                                            &c.ifft_valid, next_bank, 0u, m_cnt,
                                            fold_scratch, leaf_scratch, desc_buf, kt, parallel_for, overwrite);
                next_bank.has_written = 1u;
                next_bank.cov_hi = c.base + c.size;
                advanced_hi = true;
                cost_done += c_cost;
            } else {
                break;
            }
        }

        if (next_bank.cov_lo == c_lo && next_bank.cov_hi == c_hi) {
            if (next_bank.has_written == 0u) {
                zero_bank_planes(next_bank, 0u, m_cnt);
                next_bank.has_written = 1u;
            }
            next_bank.state = BankState::Ready;
        }
        if (next_bank.cov_lo < old_cov_lo &&
            (old_cov_lo & static_cast<uint64_t>(eff_max_chunk - 1u)) != 0u) {
            promote_aligned_block_containing(old_cov_lo, kt, parallel_for);
        }
        if (advanced_hi) {
            promote_aligned_block_containing(old_cov_hi, kt, parallel_for);
            promote_raw_right_frontier(kt, parallel_for);
        }
    }

    // Collect the <= 30 live tail sequence numbers outside committed chunks.
    [[nodiscard]] uint32_t collect_live_tails(uint64_t out_seqs[32]) const noexcept {
        uint32_t n = 0u;
        if (chunks_empty()) {
            assert(win_end - win_start <= 30u);
            for (uint64_t s = win_start; s < win_end; ++s) {
                out_seqs[n++] = s;
            }
            return n;
        }
        const uint64_t c_lo = chunk_front().base;
        const uint64_t c_hi = committed_hi();
        assert(c_lo >= win_start && c_lo - win_start < kStreamMinChunkSize);
        assert(win_end >= c_hi && win_end - c_hi < kStreamMinChunkSize);

        for (uint64_t s = win_start; s < c_lo; ++s) {
            out_seqs[n++] = s;
        }
        for (uint64_t s = c_hi; s < win_end; ++s) {
            out_seqs[n++] = s;
        }
        return n;
    }

    // Emit m consecutive repairs (1 <= m <= 16) that ALL share the same coset batch `batch_id`.
    void emit_same_batch_repairs(uint32_t m,
                                 bool defer_pacing_if_slack,
                                 uint8_t* const* out_data_ptrs,
                                 RepairHeader* out_hdrs,
                                 uint8_t* const fold_scratch[4],
                                 uint8_t* const leaf_scratch[4],
                                 uint8_t* const out_planes[4],
                                 ChunkFoldDesc* desc_buf,
                                 const ParallelForFn& parallel_for) noexcept {
        assert(m >= 1u && m <= kStreamCosetSize);
        const uint64_t first_rseq = repair_seq;
        const uint64_t batch_id = first_rseq >> kStreamCosetLogSize;
        const uint32_t first_slot = static_cast<uint32_t>(first_rseq & (kStreamCosetSize - 1u));
        assert(first_slot + m <= kStreamCosetSize);

        const KernelTable& kt = get_kernels();
        const bool has_committed = !chunks_empty();
        uint32_t coset_idx = 0u;
        uint32_t anchor_coord = 0u;
        uint8_t* const* coset_p = nullptr;

        if (has_committed) {
            ensure_active_bank_ready(batch_id, fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
            coset_idx = static_cast<uint32_t>(batch_id - active_bank.base_batch_id);
            anchor_coord = active_bank.anchor_coords[coset_idx];
            coset_p = active_bank.planes[coset_idx];
        } else {
            anchor_coord = stream_parity_coset_coord(batch_id, cfg.parity_field, cfg.key_seed);
        }

        const uint16_t hdr_flags = stream_parity_field_flags(cfg.parity_field);

        uint64_t tail_seqs[32];
        const uint32_t tail_count = collect_live_tails(tail_seqs);

        // Fastpath 1: zero live tail packets -> pack straight out of active_bank coset!
        if (tail_count == 0u) {
            assert(has_committed && coset_p != nullptr);
            for (uint32_t r = 0u; r < m; ++r) {
                const uint32_t slot = first_slot + r;
                const uint8_t* src_p[4] = {
                    coset_p[0] + static_cast<size_t>(slot) * plane_stride,
                    coset_p[1] + static_cast<size_t>(slot) * plane_stride,
                    (plane_count > 2u) ? (coset_p[2] + static_cast<size_t>(slot) * plane_stride) : nullptr,
                    (plane_count > 3u) ? (coset_p[3] + static_cast<size_t>(slot) * plane_stride) : nullptr,
                };
                stream_pack_planes_to_repair_wire(src_p, cfg.packet_bytes, cfg.parity_field, out_data_ptrs[r]);
                out_hdrs[r] = RepairHeader{
                    win_start,
                    win_end,
                    first_rseq + r,
                    anchor_coord | slot,
                    hdr_flags,
                    0u,
                };
            }
        } else {
            // Fastpath 2 (E4): when plane_bytes % 64 == 0 (plane_bytes == active_bytes, e.g.
            // S=1408B GF16 and S=65536B GF16/GF32), emit live tails directly into caller wire
            // buffers out_data_ptrs[r] + q * plane_bytes with ZERO out_planes copy!
            const bool use_direct_wire = direct_wire_emit;
            uint8_t* dst_p0[kStreamCosetSize];
            uint8_t* dst_p1[kStreamCosetSize];
            uint8_t* dst_p2[kStreamCosetSize];
            uint8_t* dst_p3[kStreamCosetSize];

            for (uint32_t r = 0u; r < m; ++r) {
                if (use_direct_wire) {
                    dst_p0[r] = out_data_ptrs[r];
                    dst_p1[r] = out_data_ptrs[r] + plane_bytes;
                    dst_p2[r] = (plane_count > 2u) ? (out_data_ptrs[r] + 2u * plane_bytes) : nullptr;
                    dst_p3[r] = (plane_count > 3u) ? (out_data_ptrs[r] + 3u * plane_bytes) : nullptr;
                } else {
                    const size_t dst_off = static_cast<size_t>(r) * plane_stride;
                    dst_p0[r] = out_planes[0] + dst_off;
                    dst_p1[r] = out_planes[1] + dst_off;
                    dst_p2[r] = (plane_count > 2u) ? (out_planes[2] + dst_off) : nullptr;
                    dst_p3[r] = (plane_count > 3u) ? (out_planes[3] + dst_off) : nullptr;
                }
                if (has_committed) {
                    const uint32_t slot = first_slot + r;
                    const size_t src_off = static_cast<size_t>(slot) * plane_stride;
                    const size_t copy_len = use_direct_wire ? plane_bytes : active_bytes;
                    std::memcpy(dst_p0[r], coset_p[0] + src_off, copy_len);
                    std::memcpy(dst_p1[r], coset_p[1] + src_off, copy_len);
                    if (plane_count > 2u) {
                        std::memcpy(dst_p2[r], coset_p[2] + src_off, copy_len);
                        std::memcpy(dst_p3[r], coset_p[3] + src_off, copy_len);
                    }
                }
            }

            // Prepare src_rows (tail_count raw rows from ring_planes).
            const uint8_t* src_p0[32];
            const uint8_t* src_p1[32];
            const uint8_t* src_p2[32];
            const uint8_t* src_p3[32];
            for (uint32_t c = 0u; c < tail_count; ++c) {
                const uint32_t rslot = static_cast<uint32_t>(tail_seqs[c] & ring_mask);
                const size_t off = static_cast<size_t>(rslot) * plane_stride;
                src_p0[c] = ring_planes[0] + off;
                src_p1[c] = ring_planes[1] + off;
                src_p2[c] = (plane_count > 2u) ? (ring_planes[2] + off) : nullptr;
                src_p3[c] = (plane_count > 3u) ? (ring_planes[3] + off) : nullptr;
            }

            const size_t mat_bytes = use_direct_wire ? plane_bytes : active_bytes;
            assert((mat_bytes & (kCacheLineBytes - 1u)) == 0u);
            const uint64_t tail_work_rows = static_cast<uint64_t>(m) * static_cast<uint64_t>(tail_count);
            const size_t num_tasks = choose_slab_tasks(
                tail_work_rows, plane_count, mat_bytes, parallel_for);
            const size_t total_lines = mat_bytes / kCacheLineBytes;
            const size_t q_lines = total_lines / num_tasks;
            const size_t r_lines = total_lines % num_tasks;
            auto task_byte_offset = [q_lines, r_lines](size_t t) noexcept -> size_t {
                const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
                return line * kCacheLineBytes;
            };

            if (cfg.parity_field == StreamParityField::GF16) {
                uint16_t diffs[kStreamCosetSize * 30u];
                uint16_t mat[kStreamCosetSize * 30u];
                uint16_t y_tail[32];
                for (uint32_t c = 0u; c < tail_count; ++c) {
                    y_tail[c] = stream_source_elem_gf16(tail_seqs[c]);
                }
                for (uint32_t r = 0u; r < m; ++r) {
                    const uint32_t slot = first_slot + r;
                    const uint16_t x_r = omega16(static_cast<uint16_t>(anchor_coord | slot));
                    for (uint32_t c = 0u; c < tail_count; ++c) {
                        const uint16_t d = static_cast<uint16_t>(x_r ^ y_tail[c]);
                        assert(d != 0u);
                        diffs[r * tail_count + c] = d;
                    }
                }
                batch_inv_gf16(diffs, mat, static_cast<size_t>(m) * tail_count);

                const PlaneRows dst_rows = make_plane_rows2(dst_p0, dst_p1);
                const ConstPlaneRows src_rows = make_const_plane_rows2(src_p0, src_p1);
                if (num_tasks >= 2u) {
                    parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                        const size_t b_begin = task_byte_offset(t_begin);
                        const size_t b_end = task_byte_offset(t_end);
                        if (b_begin < b_end) {
                            kt.matmul_gf16(dst_rows, m, src_rows, tail_count, mat,
                                           b_begin, b_end, has_committed);
                        }
                    });
                } else {
                    kt.matmul_gf16(dst_rows, m, src_rows, tail_count, mat,
                                   0u, mat_bytes, has_committed);
                }
            } else {
                uint32_t diffs[kStreamCosetSize * 30u];
                uint32_t mat[kStreamCosetSize * 30u];
                uint32_t y_tail[32];
                for (uint32_t c = 0u; c < tail_count; ++c) {
                    y_tail[c] = stream_source_elem_gf32(tail_seqs[c]);
                }
                for (uint32_t r = 0u; r < m; ++r) {
                    const uint32_t slot = first_slot + r;
                    const uint32_t x_r = omega32(anchor_coord | slot);
                    for (uint32_t c = 0u; c < tail_count; ++c) {
                        const uint32_t d = x_r ^ y_tail[c];
                        assert(d != 0u);
                        diffs[r * tail_count + c] = d;
                    }
                }
                batch_inv_gf32(diffs, mat, static_cast<size_t>(m) * tail_count);

                const PlaneRows dst_rows = make_plane_rows4(dst_p0, dst_p1, dst_p2, dst_p3);
                const ConstPlaneRows src_rows = make_const_plane_rows4(src_p0, src_p1, src_p2, src_p3);
                if (num_tasks >= 2u) {
                    parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                        const size_t b_begin = task_byte_offset(t_begin);
                        const size_t b_end = task_byte_offset(t_end);
                        if (b_begin < b_end) {
                            kt.matmul_gf32(dst_rows, m, src_rows, tail_count, mat,
                                           b_begin, b_end, has_committed);
                        }
                    });
                } else {
                    kt.matmul_gf32(dst_rows, m, src_rows, tail_count, mat,
                                   0u, mat_bytes, has_committed);
                }
            }

            // Pack repair wire bytes (if non-direct) and populate RepairHeaders.
            for (uint32_t r = 0u; r < m; ++r) {
                const uint32_t slot = first_slot + r;
                if (!use_direct_wire) {
                    const uint8_t* row_p[4] = {dst_p0[r], dst_p1[r], dst_p2[r], dst_p3[r]};
                    stream_pack_planes_to_repair_wire(row_p, cfg.packet_bytes, cfg.parity_field, out_data_ptrs[r]);
                }
                out_hdrs[r] = RepairHeader{
                    win_start,
                    win_end,
                    first_rseq + r,
                    anchor_coord | slot,
                    hdr_flags,
                    0u,
                };
            }
        }

        // Advance repair_seq safely (guarding against UINT64_MAX wraparound).
        if (static_cast<uint64_t>(m - 1u) == std::numeric_limits<uint64_t>::max() - first_rseq) {
            repair_seq = std::numeric_limits<uint64_t>::max();
            repair_exhausted = true;
            invalidate_all_banks();
            return;
        }

        repair_seq = first_rseq + m;

        // De-amortized deadline pacing into next_bank BEFORE swapping on rollover so all `m`
        // consumed slots (including batch completions & full-window final slots) are credited!
        step_next_bank_pacing(first_rseq, m, defer_pacing_if_slack,
                              fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);

        // Retire consumed coset(s) inside active_bank; promote next_bank on bank rollover!
        if (has_committed && active_bank.state == BankState::Ready &&
            first_slot + m == kStreamCosetSize) {
            if (coset_idx + 1u < active_bank.num_cosets) {
                active_bank.live_first = static_cast<uint8_t>(coset_idx + 1u);
            } else if (use_next_bank) {
                // Entire active_bank consumed! Swap in next_bank (0-cost pointer swap).
                const CosetBank tmp = active_bank;
                active_bank = next_bank;
                next_bank = tmp;
                next_bank.invalidate();
            } else {
                active_bank.invalidate();
            }
        }
    }
};

// ============================================================================
// StreamEncoder Public API Implementation
// ============================================================================

size_t StreamEncoder::required_workspace_bytes(const StreamConfig& cfg) noexcept {
    if (!validate_stream_config(cfg)) {
        return 0u;
    }
    const uint32_t q_count = stream_plane_count(cfg.parity_field);
    const size_t l_stride = stream_plane_stride(cfg.packet_bytes, cfg.parity_field);
    const uint32_t ring_cap = compute_ring_cap(cfg);
    const uint32_t chunk_cap = compute_chunk_cap(cfg);
    const uint32_t eff_max_chunk = compute_encoder_max_chunk(cfg);
    const uint32_t evict_cap = compute_evict_row_cap(cfg, l_stride);
    const uint8_t bank_m = compute_bank_m(cfg);
    const bool has_next = compute_use_next_bank(cfg);

    size_t ring_plane_bytes = 0u;
    size_t evict_plane_bytes = 0u;
    size_t pending_plane_bytes = 0u;
    size_t bank_plane_bytes = 0u;
    size_t chunk_meta_bytes = 0u;
    if (!safe_mul_size(ring_cap, l_stride, &ring_plane_bytes) ||
        !safe_mul_size(evict_cap, l_stride, &evict_plane_bytes) ||
        !safe_mul_size(eff_max_chunk, l_stride, &pending_plane_bytes) ||
        !safe_mul_size(static_cast<size_t>(bank_m) * kStreamCosetSize, l_stride, &bank_plane_bytes) ||
        !safe_mul_size(chunk_cap, sizeof(ChunkMeta), &chunk_meta_bytes)) {
        return 0u;
    }

    constexpr size_t kImplAlign =
        (alignof(Impl) > kWorkspaceAlignment) ? alignof(Impl) : kWorkspaceAlignment;
    constexpr size_t kChunkAlign =
        (alignof(ChunkMeta) > kWorkspaceAlignment) ? alignof(ChunkMeta) : kWorkspaceAlignment;

    size_t total = 0u;
    if (!safe_add_aligned(&total, sizeof(Impl), kImplAlign) ||
        !safe_add_aligned(&total, chunk_meta_bytes, kChunkAlign)) {
        return 0u;
    }
    for (uint32_t q = 0u; q < q_count; ++q) {
        if (!safe_add_aligned(&total, ring_plane_bytes) ||     // ring_planes[q] (single ring!)
            !safe_add_aligned(&total, pending_plane_bytes) ||  // pending_planes[q] (deferred front chunk)
            !safe_add_aligned(&total, bank_plane_bytes)) {     // active_bank planes[0..M-1][q]
            return 0u;
        }
        if (evict_cap > 0u && !safe_add_aligned(&total, evict_plane_bytes)) {  // evict_planes[q]
            return 0u;
        }
        if (has_next && !safe_add_aligned(&total, bank_plane_bytes)) {  // next_bank planes[0..M-1][q]
            return 0u;
        }
    }
    // Extra 64B slack for caller's initial ws.used() alignment offset.
    if (!safe_add_aligned(&total, kWorkspaceAlignment)) {
        return 0u;
    }
    return total;
}

size_t StreamEncoder::required_scratch_bytes(const StreamConfig& cfg) noexcept {
    if (required_workspace_bytes(cfg) == 0u) {
        return 0u;
    }
    const uint32_t q_count = stream_plane_count(cfg.parity_field);
    const size_t l_bytes = stream_plane_bytes(cfg.packet_bytes, cfg.parity_field);
    const size_t active_b = align_up(l_bytes, kCacheLineBytes);
    const size_t l_stride = stream_plane_stride(cfg.packet_bytes, cfg.parity_field);
    const uint8_t bank_m = compute_bank_m(cfg);
    const bool need_leaf_scratch = (compute_encoder_max_chunk(cfg) > kStreamMinChunkSize);
    const bool need_out_planes = (l_bytes != active_b);
    const bool need_descs = needs_compact_fold_descs(cfg);
    const uint32_t desc_cap = compute_desc_batch_cap(cfg);

    size_t fold_plane_bytes = 0u;
    size_t coset_plane_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(bank_m) * kStreamCosetSize, l_stride, &fold_plane_bytes) ||
        !safe_mul_size(kStreamCosetSize, l_stride, &coset_plane_bytes)) {
        return 0u;
    }

    size_t total = 0u;
    for (uint32_t q = 0u; q < q_count; ++q) {
        if (!safe_add_aligned(&total, fold_plane_bytes)) {
            return 0u;
        }
        if (need_leaf_scratch && !safe_add_aligned(&total, coset_plane_bytes)) {
            return 0u;
        }
        if (need_out_planes && !safe_add_aligned(&total, coset_plane_bytes)) {
            return 0u;
        }
    }
    if (need_descs) {
        constexpr size_t kDescAlign =
            (alignof(ChunkFoldDesc) > kWorkspaceAlignment) ? alignof(ChunkFoldDesc) : kWorkspaceAlignment;
        if (!safe_add_aligned(&total, static_cast<size_t>(desc_cap) * sizeof(ChunkFoldDesc), kDescAlign)) {
            return 0u;
        }
    }
    if (!safe_add_aligned(&total, kWorkspaceAlignment)) {
        return 0u;
    }
    return total;
}

Status StreamEncoder::reset(const StreamConfig& cfg_in, Workspace& ws) noexcept {
    static_assert(std::is_trivially_destructible_v<Impl>,
                  "StreamEncoder::Impl must remain trivially destructible for Workspace arena allocation");
    // Copy config by value BEFORE any ws allocation so `ws.reset(); enc.reset(enc.config(), ws);`
    // cannot clobber `cfg_in` when `raw_st` reuses the old `Impl` address!
    const StreamConfig cfg = cfg_in;
    if (!validate_stream_config(cfg)) {
        return Status::InvalidArgument;
    }
    const size_t req = required_workspace_bytes(cfg);
    if (req == 0u) {
        return Status::InvalidSize;
    }

    const uint32_t plane_count = stream_plane_count(cfg.parity_field);
    const size_t plane_bytes = stream_plane_bytes(cfg.packet_bytes, cfg.parity_field);
    const size_t active_bytes = align_up(plane_bytes, kCacheLineBytes);
    const size_t plane_stride = stream_plane_stride(cfg.packet_bytes, cfg.parity_field);
    const uint32_t ring_cap = compute_ring_cap(cfg);
    const uint32_t eff_max_chunk = compute_encoder_max_chunk(cfg);
    const uint32_t chunk_cap = compute_chunk_cap(cfg);
    const uint32_t evict_row_cap = compute_evict_row_cap(cfg, plane_stride);
    const uint32_t desc_batch_cap = compute_desc_batch_cap(cfg);
    const uint8_t bank_m = compute_bank_m(cfg);
    const bool use_next_bank = compute_use_next_bank(cfg);

    constexpr size_t kImplAlign =
        (alignof(Impl) > kWorkspaceAlignment) ? alignof(Impl) : kWorkspaceAlignment;
    constexpr size_t kChunkAlign =
        (alignof(ChunkMeta) > kWorkspaceAlignment) ? alignof(ChunkMeta) : kWorkspaceAlignment;

    const size_t chunk_meta_bytes = static_cast<size_t>(chunk_cap) * sizeof(ChunkMeta);
    const size_t ring_plane_bytes = static_cast<size_t>(ring_cap) * plane_stride;
    const size_t evict_plane_bytes = static_cast<size_t>(evict_row_cap) * plane_stride;
    const size_t pending_plane_bytes = static_cast<size_t>(eff_max_chunk) * plane_stride;
    const size_t coset_plane_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
    const size_t bank_plane_bytes = static_cast<size_t>(bank_m) * coset_plane_bytes;

    // Exact aligned preflight against ws BEFORE mutating ws or placement-constructing Impl!
    // Guarantees transactional preservation of live encoder state even on same-arena rewind!
    {
        size_t sim_used = ws.used();
        if (!preflight_ws_alloc(ws, sim_used, sizeof(Impl), kImplAlign) ||
            !preflight_ws_alloc(ws, sim_used, chunk_meta_bytes, kChunkAlign)) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t q = 0u; q < plane_count; ++q) {
            if (!preflight_ws_alloc(ws, sim_used, ring_plane_bytes) ||
                !preflight_ws_alloc(ws, sim_used, pending_plane_bytes) ||
                !preflight_ws_alloc(ws, sim_used, bank_plane_bytes) ||
                (evict_row_cap > 0u && !preflight_ws_alloc(ws, sim_used, evict_plane_bytes)) ||
                (use_next_bank && !preflight_ws_alloc(ws, sim_used, bank_plane_bytes))) {
                return Status::WorkspaceTooSmall;
            }
        }
    }

    const Workspace::Mark saved = ws.mark();
    void* raw_st = ws.alloc_bytes(sizeof(Impl), kImplAlign);
    if (raw_st == nullptr) {
        ws.rewind(saved);
        return Status::WorkspaceTooSmall;
    }
    Impl* st = ::new (raw_st) Impl{};

    st->cfg = cfg;
    st->plane_count = plane_count;
    st->plane_bytes = plane_bytes;
    st->active_bytes = active_bytes;
    st->plane_stride = plane_stride;
    st->ring_cap = ring_cap;
    st->ring_mask = st->ring_cap - 1u;
    st->eff_max_chunk = eff_max_chunk;
    st->chunk_cap = chunk_cap;
    st->chunk_mask = st->chunk_cap - 1u;
    st->evict_row_cap = evict_row_cap;
    st->desc_batch_cap = desc_batch_cap;
    st->bank_m = bank_m;
    st->use_next_bank = use_next_bank;
    st->direct_wire_emit = (st->plane_bytes == st->active_bytes);
    st->compact_descs_needed = needs_compact_fold_descs(cfg);

    void* raw_chunks = ws.alloc_bytes(chunk_meta_bytes, kChunkAlign);
    if (raw_chunks == nullptr) {
        ws.rewind(saved);
        return Status::WorkspaceTooSmall;
    }
    st->chunks = ::new (raw_chunks) ChunkMeta[st->chunk_cap]{};

    for (uint32_t q = 0u; q < st->plane_count; ++q) {
        st->ring_planes[q] = static_cast<uint8_t*>(ws.alloc_bytes(ring_plane_bytes));
        st->pending_planes[q] = static_cast<uint8_t*>(ws.alloc_bytes(pending_plane_bytes));
        uint8_t* active_mem = static_cast<uint8_t*>(ws.alloc_bytes(bank_plane_bytes));
        st->evict_planes[q] = (st->evict_row_cap > 0u)
                                  ? static_cast<uint8_t*>(ws.alloc_bytes(evict_plane_bytes))
                                  : nullptr;
        uint8_t* next_mem = st->use_next_bank
                                ? static_cast<uint8_t*>(ws.alloc_bytes(bank_plane_bytes))
                                : nullptr;
        if (st->ring_planes[q] == nullptr ||
            st->pending_planes[q] == nullptr ||
            active_mem == nullptr ||
            (st->evict_row_cap > 0u && st->evict_planes[q] == nullptr) ||
            (st->use_next_bank && next_mem == nullptr)) {
            ws.rewind(saved);
            return Status::WorkspaceTooSmall;
        }
        for (uint8_t a = 0u; a < st->bank_m; ++a) {
            st->active_bank.planes[a][q] = active_mem + static_cast<size_t>(a) * coset_plane_bytes;
            if (st->use_next_bank) {
                st->next_bank.planes[a][q] = next_mem + static_cast<size_t>(a) * coset_plane_bytes;
            }
        }
    }

    impl_ = st;
    return Status::Ok;
}

Status StreamEncoder::add_source_packet(uint64_t seq, const uint8_t* data) noexcept {
    if (impl_ == nullptr || data == nullptr || seq > kStreamMaxSequence) {
        return Status::InvalidArgument;
    }
    Impl& st = *impl_;

    if (!st.has_started) {
        st.has_started = true;
        st.win_start = seq;
        st.win_end = seq;
    } else if (seq != st.win_end) {
        return Status::InvalidArgument;
    }

    // 1. If window is at full capacity W, evict win_start BEFORE overwriting its ring slot!
    if (st.win_end - st.win_start >= st.cfg.window_size) {
        const uint64_t new_win_start = (st.win_end + 1u) - st.cfg.window_size;
        st.retire_chunks_before(new_win_start);
        st.win_start = new_win_start;
    }

    // 2. If `pending_front` is active and `seq` reuses one of its ring slots, save that
    //    single displaced d_tilde row into pending_planes BEFORE overwriting ring_planes!
    const uint32_t slot = static_cast<uint32_t>(seq & st.ring_mask);
    if (st.pending_front.active()) {
        const uint32_t pf_slot = static_cast<uint32_t>(st.pending_front.base & st.ring_mask);
        if (slot >= pf_slot && (slot - pf_slot) < st.pending_front.size) {
            const uint32_t r = slot - pf_slot;
            assert(r == st.pending_front.saved_rows);
            const size_t src_off = static_cast<size_t>(slot) * st.plane_stride;
            const size_t dst_off = static_cast<size_t>(r) * st.plane_stride;
            for (uint32_t q = 0u; q < st.plane_count; ++q) {
                std::memcpy(st.pending_planes[q] + dst_off,
                            st.ring_planes[q] + src_off,
                            st.active_bytes);
            }
            st.pending_front.saved_rows = static_cast<uint16_t>(r + 1u);
        }
    }

    // 3. Pure unpack of raw S-byte source packet into single ring slot (zero-padded to plane_stride).
    const size_t off = static_cast<size_t>(slot) * st.plane_stride;
    uint8_t* dst_planes[4] = {
        st.ring_planes[0] + off,
        st.ring_planes[1] + off,
        (st.plane_count > 2u) ? (st.ring_planes[2] + off) : nullptr,
        (st.plane_count > 3u) ? (st.ring_planes[3] + off) : nullptr,
    };
    stream_pack_source_to_planes(data, st.cfg.packet_bytes, st.cfg.parity_field,
                                 dst_planes, st.plane_stride);
    st.win_end = seq + 1u;

    // 4. Record newly completed aligned 16-chunk on right frontier (0 eager IFFTs/folds!).
    if ((st.win_end & static_cast<uint64_t>(kStreamMinChunkSize - 1u)) == 0u) {
        const uint64_t aligned_lo =
            (st.win_start + (kStreamMinChunkSize - 1u)) & ~static_cast<uint64_t>(kStreamMinChunkSize - 1u);
        const uint64_t aligned_hi = st.win_end;
        if (aligned_lo < aligned_hi) {
            const uint64_t expected_base = aligned_hi - kStreamMinChunkSize;
            assert(st.chunks_empty()
                       ? (st.pending_front.active()
                              ? (expected_base == st.pending_front.base + st.pending_front.size)
                              : (expected_base == aligned_lo))
                       : (st.chunk_back().base + st.chunk_back().size == expected_base));
            st.commit_right_16_chunk(expected_base);
        }
    }

    return Status::Ok;
}

Status StreamEncoder::advance_window(uint64_t new_win_start) noexcept {
    if (impl_ == nullptr) {
        return Status::InvalidArgument;
    }
    Impl& st = *impl_;
    if (!st.has_started || new_win_start <= st.win_start) {
        return Status::Ok;
    }
    const uint64_t target = (new_win_start < st.win_end) ? new_win_start : st.win_end;
    st.retire_chunks_before(target);
    st.win_start = target;
    return Status::Ok;
}

Status StreamEncoder::emit_repair(uint8_t* out_data,
                                  RepairHeader* out_hdr,
                                  Workspace& scratch,
                                  ParallelForFn parallel_for) noexcept {
    if (impl_ == nullptr || out_data == nullptr || out_hdr == nullptr) {
        return Status::InvalidArgument;
    }
    uint8_t* ptrs[1] = {out_data};
    return emit_repair_batch(1u, ptrs, out_hdr, scratch, parallel_for);
}

Status StreamEncoder::emit_repair_batch(uint32_t count,
                                        uint8_t* const* out_data_ptrs,
                                        RepairHeader* out_hdrs,
                                        Workspace& scratch,
                                        ParallelForFn parallel_for) noexcept {
    if (impl_ == nullptr) {
        return Status::InvalidArgument;
    }
    if (count == 0u) {
        return Status::Ok;
    }
    if (out_data_ptrs == nullptr || out_hdrs == nullptr) {
        return Status::InvalidArgument;
    }
    Impl& st = *impl_;
    if (st.repair_exhausted ||
        static_cast<uint64_t>(count - 1u) > std::numeric_limits<uint64_t>::max() - st.repair_seq) {
        return Status::CapacityExceeded;
    }
    if (!st.has_started || st.win_start >= st.win_end) {
        return Status::NeedMorePackets;
    }

    // Strict zero-heap disjointness check across out_data_ptrs, out_hdrs, and all payload
    // ranges [out_data_ptrs[i], +wire_bytes) before any state mutation or output write.
    const size_t wire_bytes = stream_repair_wire_bytes(st.cfg.packet_bytes, st.cfg.parity_field);
    size_t ptrs_bytes = 0u;
    size_t hdrs_bytes = 0u;
    if (!safe_mul_size(count, sizeof(uint8_t*), &ptrs_bytes) ||
        !safe_mul_size(count, sizeof(RepairHeader), &hdrs_bytes)) {
        return Status::InvalidArgument;
    }
    const uintptr_t ptrs_lo = reinterpret_cast<uintptr_t>(out_data_ptrs);
    const uintptr_t hdrs_lo = reinterpret_cast<uintptr_t>(out_hdrs);
    if (ptrs_bytes > std::numeric_limits<uintptr_t>::max() - ptrs_lo ||
        hdrs_bytes > std::numeric_limits<uintptr_t>::max() - hdrs_lo) {
        return Status::InvalidArgument;
    }
    const uintptr_t ptrs_hi = ptrs_lo + static_cast<uintptr_t>(ptrs_bytes);
    const uintptr_t hdrs_hi = hdrs_lo + static_cast<uintptr_t>(hdrs_bytes);
    if (intervals_overlap(ptrs_lo, ptrs_hi, hdrs_lo, hdrs_hi)) {
        return Status::InvalidArgument;
    }

    bool strictly_asc = true;
    bool strictly_desc = true;
    uintptr_t prev_lo = 0u;
    uintptr_t prev_hi = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (out_data_ptrs[i] == nullptr) {
            return Status::InvalidArgument;
        }
        const uintptr_t p_lo = reinterpret_cast<uintptr_t>(out_data_ptrs[i]);
        if (wire_bytes > std::numeric_limits<uintptr_t>::max() - p_lo) {
            return Status::InvalidArgument;
        }
        const uintptr_t p_hi = p_lo + static_cast<uintptr_t>(wire_bytes);
        if (intervals_overlap(p_lo, p_hi, ptrs_lo, ptrs_hi) ||
            intervals_overlap(p_lo, p_hi, hdrs_lo, hdrs_hi)) {
            return Status::InvalidArgument;
        }
        if (i > 0u) {
            if (prev_hi > p_lo) {
                strictly_asc = false;
            }
            if (p_hi > prev_lo) {
                strictly_desc = false;
            }
        }
        prev_lo = p_lo;
        prev_hi = p_hi;
    }
    if (count > 1u && !strictly_asc && !strictly_desc) {
        if (has_overlapping_payload_ptrs_slow(count, out_data_ptrs, wire_bytes)) {
            return Status::InvalidArgument;
        }
    }

    Workspace::Scope scope(scratch);
    const size_t coset_plane_bytes = static_cast<size_t>(kStreamCosetSize) * st.plane_stride;
    const size_t fold_plane_bytes = static_cast<size_t>(st.bank_m) * coset_plane_bytes;
    const bool need_leaf_scratch = (st.eff_max_chunk > kStreamMinChunkSize);
    const uint32_t max_out_rows = (count < kStreamCosetSize) ? count : kStreamCosetSize;
    const size_t out_plane_bytes = static_cast<size_t>(max_out_rows) * st.plane_stride;

    uint8_t* fold_scratch[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* leaf_scratch[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* out_planes[4] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t q = 0u; q < st.plane_count; ++q) {
        fold_scratch[q] = static_cast<uint8_t*>(scratch.alloc_bytes(fold_plane_bytes));
        if (fold_scratch[q] == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        if (need_leaf_scratch) {
            leaf_scratch[q] = static_cast<uint8_t*>(scratch.alloc_bytes(coset_plane_bytes));
            if (leaf_scratch[q] == nullptr) {
                return Status::WorkspaceTooSmall;
            }
        }
        if (!st.direct_wire_emit) {
            out_planes[q] = static_cast<uint8_t*>(scratch.alloc_bytes(out_plane_bytes));
            if (out_planes[q] == nullptr) {
                return Status::WorkspaceTooSmall;
            }
        }
    }

    ChunkFoldDesc* desc_buf = nullptr;
    if (st.compact_descs_needed) {
        desc_buf = scratch.alloc<ChunkFoldDesc>(st.desc_batch_cap);
        if (desc_buf == nullptr) {
            return Status::WorkspaceTooSmall;
        }
    }

    // Lazily reconstruct any deferred straddling front chunk before emitting!
    uint16_t materialized_pf_rows = 0u;
    if (st.pending_front.active()) {
        const KernelTable& kt = get_kernels();
        materialized_pf_rows =
            st.materialize_pending_front(fold_scratch, leaf_scratch, desc_buf, kt, parallel_for);
    }

    uint32_t emitted = 0u;
    while (emitted < count) {
        const uint32_t slot = static_cast<uint32_t>(st.repair_seq & (kStreamCosetSize - 1u));
        const uint32_t batch_avail = kStreamCosetSize - slot;
        const uint32_t rem = count - emitted;
        const uint32_t take = (rem < batch_avail) ? rem : batch_avail;

        st.emit_same_batch_repairs(take,
                                   (emitted == 0u) && (materialized_pf_rows >= 64u),
                                   out_data_ptrs + emitted,
                                   out_hdrs + emitted,
                                   fold_scratch,
                                   leaf_scratch,
                                   out_planes,
                                   desc_buf,
                                   parallel_for);
        emitted += take;
    }

    return Status::Ok;
}

const StreamConfig& StreamEncoder::config() const noexcept {
    static constexpr StreamConfig kEmpty{};
    return (impl_ != nullptr) ? impl_->cfg : kEmpty;
}

uint64_t StreamEncoder::window_start() const noexcept {
    return (impl_ != nullptr) ? impl_->win_start : 0u;
}

uint64_t StreamEncoder::window_end_exclusive() const noexcept {
    return (impl_ != nullptr) ? impl_->win_end : 0u;
}

uint32_t StreamEncoder::active_window_count() const noexcept {
    return (impl_ != nullptr) ? static_cast<uint32_t>(impl_->win_end - impl_->win_start) : 0u;
}

uint64_t StreamEncoder::next_repair_seq() const noexcept {
    return (impl_ != nullptr) ? impl_->repair_seq : 0u;
}

size_t StreamEncoder::repair_wire_bytes() const noexcept {
    return (impl_ != nullptr)
               ? stream_repair_wire_bytes(impl_->cfg.packet_bytes, impl_->cfg.parity_field)
               : 0u;
}

uint32_t StreamEncoder::committed_chunk_count() const noexcept {
    if (impl_ == nullptr) {
        return 0u;
    }
    uint32_t total = impl_->chunk_count;
    if (impl_->pending_front.active()) {
        const uint64_t pf_end = impl_->pending_front.base + impl_->pending_front.size;
        const uint64_t aligned_lo =
            (impl_->win_start + (kStreamMinChunkSize - 1u)) & ~static_cast<uint64_t>(kStreamMinChunkSize - 1u);
        if (aligned_lo < pf_end) {
            total += popcount_u32_portable(static_cast<uint32_t>((pf_end - aligned_lo) >> kStreamCosetLogSize));
        }
    }
    return total;
}

uint64_t StreamEncoder::committed_begin() const noexcept {
    if (impl_ == nullptr) {
        return 0u;
    }
    if (impl_->pending_front.active()) {
        const uint64_t pf_end = impl_->pending_front.base + impl_->pending_front.size;
        const uint64_t aligned_lo =
            (impl_->win_start + (kStreamMinChunkSize - 1u)) & ~static_cast<uint64_t>(kStreamMinChunkSize - 1u);
        if (aligned_lo < pf_end) {
            return aligned_lo;
        }
    }
    if (impl_->chunks_empty()) {
        return impl_->win_start;
    }
    return impl_->chunk_front().base;
}

uint64_t StreamEncoder::committed_end() const noexcept {
    if (impl_ == nullptr) {
        return 0u;
    }
    if (!impl_->chunks_empty()) {
        return impl_->committed_hi();
    }
    if (impl_->pending_front.active()) {
        const uint64_t pf_end = impl_->pending_front.base + impl_->pending_front.size;
        const uint64_t aligned_lo =
            (impl_->win_start + (kStreamMinChunkSize - 1u)) & ~static_cast<uint64_t>(kStreamMinChunkSize - 1u);
        if (aligned_lo < pf_end) {
            return pf_end;
        }
    }
    return impl_->win_start;
}

namespace detail {

Status stream_encoder_test_set_repair_seq(StreamEncoder& enc, uint64_t next_repair_seq) noexcept {
    if (enc.impl_ == nullptr) {
        return Status::InvalidArgument;
    }
    enc.impl_->repair_seq = next_repair_seq;
    enc.impl_->repair_exhausted = false;
    enc.impl_->invalidate_all_banks();
    return Status::Ok;
}

Status stream_encoder_test_swap_to_next_bank(StreamEncoder& enc) noexcept {
    if (enc.impl_ == nullptr || !enc.impl_->use_next_bank ||
        enc.impl_->next_bank.state == BankState::Empty) {
        return Status::InvalidArgument;
    }
    StreamEncoder::Impl& st = *enc.impl_;
    const CosetBank tmp = st.active_bank;
    st.active_bank = st.next_bank;
    st.next_bank = tmp;
    st.next_bank.invalidate();
    st.repair_seq = st.active_bank.base_batch_id << kStreamCosetLogSize;
    st.repair_exhausted = false;
    return Status::Ok;
}

uint64_t stream_encoder_test_get_metric(const StreamEncoder& enc, uint32_t metric_id) noexcept {
    if (enc.impl_ == nullptr) {
        return 0u;
    }
    const StreamEncoder::Impl& st = *enc.impl_;
    switch (metric_id) {
        case 0u:  return static_cast<uint64_t>(st.active_bank.state);
        case 1u:  return static_cast<uint64_t>(st.next_bank.state);
        case 2u:  return static_cast<uint64_t>(st.active_bank.num_cosets);
        case 3u:  return static_cast<uint64_t>(st.next_bank.num_cosets);
        case 4u:  return st.active_bank.base_batch_id;
        case 5u:  return st.next_bank.base_batch_id;
        case 6u:  return st.active_bank.cov_lo;
        case 7u:  return st.active_bank.cov_hi;
        case 8u:  return st.next_bank.cov_lo;
        case 9u:  return st.next_bank.cov_hi;
        case 10u: return st.pending_front.size;
        case 11u: return st.pending_front.saved_rows;
        case 12u: return st.evict_row_cap;
        case 13u: return st.desc_batch_cap;
        case 14u: return st.rebuild_count;
        default:  return 0u;
    }
}

}  // namespace detail

}  // namespace serval
