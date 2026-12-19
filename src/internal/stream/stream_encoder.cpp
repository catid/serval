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

// Plain baseline x86-64 BSF (0f bc, NO f3 rep-bsf / tzcnt encoding!) for nonzero x;
// portable constexpr loop during constant evaluation or on non-x86 targets.
[[nodiscard]] constexpr uint32_t bsf_u32_baseline(uint32_t x) noexcept {
#if !defined(_M_ARM64EC) && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
    if (!std::is_constant_evaluated()) {
        uint32_t r = 0u;
        __asm__("{bsfl %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x));
        return r;
    }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__))
    if (!std::is_constant_evaluated() && x != 0u) {
        return static_cast<uint32_t>(__builtin_ctz(x));
    }
#endif
    uint32_t r = 0u;
    while ((x & 1u) == 0u) {
        x >>= 1u;
        ++r;
    }
    return r;
}

// Baseline-pure eval_s_omega / lch_twiddle_gf8 (zero-shift) using bsf_u32_baseline
// so baseline stream_encoder.cpp.o emits 0 `tzcnt` (`f3 0f bc`) encodings under GCC & Clang.
[[nodiscard]] constexpr uint32_t eval_s_omega_baseline(uint32_t j, uint32_t idx) noexcept {
    if (j >= kMaxTowerDim) {
        return 0u;
    }
    uint32_t acc = 0u;
    uint32_t bits = idx >> j;
    while (bits != 0u) {
        const uint32_t k = bsf_u32_baseline(bits);
        acc ^= kTowerLchTables.s_basis[j][j + k];
        bits &= bits - 1u;
    }
    return acc;
}

[[nodiscard]] constexpr uint8_t lch_twiddle_gf8_zero_shift_baseline(uint32_t st,
                                                                    uint32_t local_blk) noexcept {
    if (st >= 8u) {
        return 0u;
    }
    uint32_t acc = 0u;
    uint32_t bits = (local_blk & 0xFFu) >> (st + 1u);
    while (bits != 0u) {
        const uint32_t k = bsf_u32_baseline(bits);
        const uint32_t col = st + 1u + k;
        if (col < kMaxTowerDim) {
            acc ^= kTowerLchTables.s_basis[st][col];
        }
        bits &= bits - 1u;
    }
    return static_cast<uint8_t>(acc);
}

[[nodiscard]] inline bool intervals_overlap(uintptr_t a_lo, uintptr_t a_hi,
                                            uintptr_t b_lo, uintptr_t b_hi) noexcept {
    return (a_lo < b_hi) && (b_lo < a_hi);
}

inline void sift_down_uptr_max(uintptr_t* a, size_t root, size_t end) noexcept {
    for (;;) {
        const size_t left = (root << 1u) + 1u;
        if (left >= end) {
            break;
        }
        size_t largest = root;
        if (a[largest] < a[left]) {
            largest = left;
        }
        const size_t right = left + 1u;
        if (right < end && a[largest] < a[right]) {
            largest = right;
        }
        if (largest == root) {
            break;
        }
        const uintptr_t tmp = a[root];
        a[root] = a[largest];
        a[largest] = tmp;
        root = largest;
    }
}

inline void heapsort_uptr(uintptr_t* a, size_t n) noexcept {
    if (n <= 1u) {
        return;
    }
    if (n <= 16u) {
        for (size_t i = 1u; i < n; ++i) {
            const uintptr_t key = a[i];
            size_t j = i;
            while (j > 0u && key < a[j - 1u]) {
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
        sift_down_uptr_max(a, i, n);
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        const uintptr_t tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        sift_down_uptr_max(a, 0u, end);
    }
}

struct PtrRunCursor {
    uint32_t pos;
    uint32_t rem;
    int32_t step;
    uintptr_t val;
};

static_assert(std::is_trivial_v<PtrRunCursor>);

inline void sift_down_run_min(PtrRunCursor* h, uint32_t root, uint32_t end) noexcept {
    for (;;) {
        const uint32_t left = (root << 1u) + 1u;
        if (left >= end) {
            break;
        }
        uint32_t smallest = root;
        if (h[left].val < h[smallest].val) {
            smallest = left;
        }
        const uint32_t right = left + 1u;
        if (right < end && h[right].val < h[smallest].val) {
            smallest = right;
        }
        if (smallest == root) {
            break;
        }
        const PtrRunCursor tmp = h[root];
        h[root] = h[smallest];
        h[smallest] = tmp;
        root = smallest;
    }
}

// Cold zero-heap, zero-scratch disjointness check for non-monotonic equal-width out_data_ptrs
// (BUG-12 / a63-3 A5):
//   - count <= 512: exact O(count log count) stack heapsort + sweep
//   - count > 512 with <= 32 monotonic runs (swapped pairs, rotated rings, multi-stream):
//     exact O(count log R) = O(count) R-way min-heap merge (zero scratch touched!)
//   - count > 512 arbitrary permutation: O(count) Pigeonhole rejection + exact 512-element
//     max-heap sorted window sweep with boundary min_evicted check (zero heap, zero scratch!)
// Precondition: count >= 2, wire_bytes >= 1, every out_data_ptrs[i] != nullptr and non-wrapping.
CHEETAH_STREAM_NOINLINE
bool has_overlapping_payload_ptrs_slow(uint32_t count,
                                       uint8_t* const* out_data_ptrs,
                                       size_t wire_bytes) noexcept {
    constexpr uint32_t kStackCap = 512u;
    constexpr uint32_t kMaxRuns = 32u;
    const uintptr_t w = static_cast<uintptr_t>(wire_bytes);

    uintptr_t buf[kStackCap];
    if (count <= kStackCap) {
        for (uint32_t i = 0u; i < count; ++i) {
            buf[i] = reinterpret_cast<uintptr_t>(out_data_ptrs[i]);
        }
        heapsort_uptr(buf, count);
        for (uint32_t i = 1u; i < count; ++i) {
            if (buf[i] - buf[i - 1u] < w) {
                return true;
            }
        }
        return false;
    }

    // Tier 1: O(count) detection + R-way min-heap merge for <= 32 strictly monotonic runs.
    PtrRunCursor runs[kMaxRuns];
    uint32_t run_count = 0u;
    uint32_t idx = 0u;
    uintptr_t min_p = reinterpret_cast<uintptr_t>(out_data_ptrs[0]);
    uintptr_t max_p = min_p;
    bool too_many_runs = false;

    while (idx < count) {
        if (run_count >= kMaxRuns) {
            too_many_runs = true;
            break;
        }
        const uint32_t r_start = idx;
        uintptr_t prev = reinterpret_cast<uintptr_t>(out_data_ptrs[idx]);
        if (prev < min_p) {
            min_p = prev;
        }
        if (prev > max_p) {
            max_p = prev;
        }
        ++idx;
        int32_t dir = 0;  // 0 = undecided, +1 = ascending, -1 = descending
        while (idx < count) {
            const uintptr_t cur = reinterpret_cast<uintptr_t>(out_data_ptrs[idx]);
            const uintptr_t diff = (cur >= prev) ? (cur - prev) : (prev - cur);
            if (diff < w) {
                return true;
            }
            const int32_t cur_dir = (cur > prev) ? 1 : -1;
            if (dir == 0) {
                dir = cur_dir;
            } else if (cur_dir != dir) {
                break;
            }
            if (cur < min_p) {
                min_p = cur;
            }
            if (cur > max_p) {
                max_p = cur;
            }
            prev = cur;
            ++idx;
        }
        const uint32_t r_len = idx - r_start;
        if (dir < 0) {
            const uint32_t start_pos = idx - 1u;
            runs[run_count++] = PtrRunCursor{
                start_pos, r_len, -1, reinterpret_cast<uintptr_t>(out_data_ptrs[start_pos])};
        } else {
            runs[run_count++] = PtrRunCursor{
                r_start, r_len, 1, reinterpret_cast<uintptr_t>(out_data_ptrs[r_start])};
        }
    }

    if (!too_many_runs) {
        uint32_t h_sz = run_count;
        uint32_t r = h_sz >> 1u;
        while (r > 0u) {
            --r;
            sift_down_run_min(runs, r, h_sz);
        }
        bool has_prev = false;
        uintptr_t prev_val = 0u;
        while (h_sz > 0u) {
            const uintptr_t cur_val = runs[0].val;
            if (has_prev && cur_val - prev_val < w) {
                return true;
            }
            prev_val = cur_val;
            has_prev = true;
            if (runs[0].rem <= 1u) {
                --h_sz;
                if (h_sz > 0u) {
                    runs[0] = runs[h_sz];
                    sift_down_run_min(runs, 0u, h_sz);
                }
            } else {
                runs[0].pos = static_cast<uint32_t>(static_cast<int64_t>(runs[0].pos) + runs[0].step);
                runs[0].rem -= 1u;
                runs[0].val = reinterpret_cast<uintptr_t>(out_data_ptrs[runs[0].pos]);
                sift_down_run_min(runs, 0u, h_sz);
            }
        }
        return false;
    }

    // Tier 2: O(count) Pigeonhole span check for arbitrary permutations (> 32 runs).
    for (; idx < count; ++idx) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(out_data_ptrs[idx]);
        if (p < min_p) {
            min_p = p;
        }
        if (p > max_p) {
            max_p = p;
        }
    }
    if ((max_p - min_p) / w < static_cast<uintptr_t>(count - 1u)) {
        return true;
    }

    // Tier 3: Exact 512-element max-heap sorted window sweep (zero heap, zero scratch!).
    bool has_prev = false;
    uintptr_t prev_max = 0u;
    uintptr_t prev_hi = 0u;
    for (;;) {
        uint32_t h_sz = 0u;
        bool any_evicted = false;
        uintptr_t min_evicted = std::numeric_limits<uintptr_t>::max();
        for (uint32_t i = 0u; i < count; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(out_data_ptrs[i]);
            if (has_prev) {
                if (p <= prev_max) {
                    continue;
                }
                if (p < prev_hi) {
                    return true;
                }
            }
            if (h_sz < kStackCap) {
                uint32_t pos = h_sz++;
                buf[pos] = p;
                while (pos > 0u) {
                    const uint32_t par = (pos - 1u) >> 1u;
                    if (buf[par] >= buf[pos]) {
                        break;
                    }
                    const uintptr_t tmp = buf[par];
                    buf[par] = buf[pos];
                    buf[pos] = tmp;
                    pos = par;
                }
            } else {
                if (p == buf[0]) {
                    return true;
                }
                if (p < buf[0]) {
                    const uintptr_t old_top = buf[0];
                    if (!any_evicted || old_top < min_evicted) {
                        min_evicted = old_top;
                        any_evicted = true;
                    }
                    buf[0] = p;
                    sift_down_uptr_max(buf, 0u, kStackCap);
                } else {
                    if (!any_evicted || p < min_evicted) {
                        min_evicted = p;
                        any_evicted = true;
                    }
                }
            }
        }
        if (h_sz == 0u) {
            return false;
        }
        heapsort_uptr(buf, h_sz);
        for (uint32_t i = 1u; i < h_sz; ++i) {
            if (buf[i] - buf[i - 1u] < w) {
                return true;
            }
        }
        const uintptr_t chunk_max = buf[h_sz - 1u];
        if (any_evicted && min_evicted - chunk_max < w) {
            return true;
        }
        if (!any_evicted || h_sz < kStackCap) {
            return false;
        }
        prev_max = chunk_max;
        prev_hi = prev_max + w;
        has_prev = true;
    }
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
    uint8_t cur_log = 0u;      // Transform granularity in [4, log_size] when active()
    uint8_t pad[2] = {0u, 0u};

    [[nodiscard]] bool active() const noexcept { return size != 0u; }
    void clear() noexcept {
        base = 0u;
        size = 0u;
        saved_rows = 0u;
        log_size = 0u;
        cur_log = 0u;
    }
};

static_assert(std::is_trivially_destructible_v<PendingFront>);
static_assert(sizeof(PendingFront) == 16u);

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
    uint64_t base;     // Stream sequence start (strictly aligned to size)
    uint16_t size;     // Power of 2 in [16, 256]
    uint8_t log_size;  // In [4, 8]
    uint8_t cur_log;   // 0 iff raw (untransformed); else transform granularity in [4, log_size]

    [[nodiscard]] constexpr bool is_ifft_valid() const noexcept { return cur_log != 0u; }
};

static_assert(std::is_trivial_v<ChunkMeta>);
static_assert(sizeof(ChunkMeta) <= 16u);
static_assert(alignof(uint64_t) != 8u || sizeof(ChunkMeta) == 16u);
static_assert(alignof(uint64_t) != 4u || sizeof(ChunkMeta) == 12u);

[[nodiscard]] constexpr ChunkMeta make_chunk_meta(uint64_t base,
                                                  uint16_t size,
                                                  uint8_t log_size,
                                                  uint8_t cur_log = 0u) noexcept {
    return ChunkMeta{base, size, log_size, cur_log};
}

struct EvictEntry {
    uint64_t base;       // Aligned retired chunk base
    uint16_t size;       // Power of 2 in [16, evict_row_cap]
    uint16_t stash_row;  // Starting row offset in evict_planes
    uint8_t log_size;    // In [4, 6]
    uint8_t ifft_valid;  // 1 iff evict_planes holds d_tilde, 0 iff raw
    uint8_t cur_log;     // Transform granularity in [4, log_size] when ifft_valid==1; 0 when ifft_valid==0
    uint8_t pad;
};

static_assert(std::is_trivial_v<EvictEntry>);
static_assert(sizeof(EvictEntry) == 16u);

// Precomputed super-block multi-anchor fold descriptor (hoisted outside sb column loop!).
// Covers a contiguous run of chunks inside ONE eff_max_chunk-aligned super-block [B, B + G)
// sharing identical block_coord and shifted 16-pt FFT map F_{a,B}.
struct alignas(kCacheLineBytes) ChunkFoldDesc {
    uint8_t* const* src_planes;  // Points to ring_planes, evict_planes, or pending_planes
    uint32_t src_row;
    uint16_t num_groups;         // Total 16-row groups in this super-block run (1..16)
    uint8_t log_size;            // Full chunk log_size when ifft_cur_log > 4
    uint8_t ifft_cur_log;        // 0: no IFFT needed; 4: raw_leaf_mask 16-row leaves; >4: single full chunk
    uint16_t raw_leaf_mask;      // Bit k set iff 16-row group k needs ifft_gf8(4)
    uint8_t shift8;              // Canonical pre-shift omega8(run_base & (G - 1))
    uint8_t run_base_u0;         // (run_base & (G - 1)) >> 4 in [0, 15]
    uint32_t h_val[kMaxBankCosets];
    union {
        uint16_t gf16[kMaxBankCosets * kStreamCosetSize];
        uint32_t gf32[kMaxBankCosets * kStreamCosetSize];
    } lambda;
};

static_assert(std::is_trivial_v<ChunkFoldDesc>);
static_assert(sizeof(ChunkFoldDesc) <= 320u);
static_assert(sizeof(void*) != 8u || sizeof(size_t) != 8u || sizeof(ChunkFoldDesc) == 320u);

enum class BankState : uint8_t {
    Empty = 0u,
    Building = 1u,
    Ready = 2u,
};

enum class BankOpResult : uint8_t {
    Ok = 0u,
    DriftInvalidated = 1u,  // Recoverable coverage/stash drift (bank invalidated, caller may rebuild)
    FoldError = 2u,         // Arithmetic fold/weight failure (bank invalidated, MUST propagate InternalError)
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
    // C2 / R2-2A: Partial-block pacing cursor packed strictly in CosetBank's 4 B tail padding!
    //   partial_dir == 0: none
    //   partial_dir in {1, 2}: C2 jumbo column-slab cursor (left / right), partial_slabs_done = slabs done
    //   partial_dir in {3, 4}: R2-2A V_4 polynomial accumulator in evict_planes[evict_row_cap - 16 ..]
    //                          (left / right), partial_slabs_done = 16-row leaves accumulated (1..15)
    uint8_t partial_slabs_done = 0u;   // 0 == no in-progress partial block (max 255 slabs / 15 poly leaves)
    uint8_t partial_groups = 0u;       // C2 jumbo: leaf count (4..16) of partial block [p_lo, p_hi)
    uint8_t partial_overwrite = 0u;    // C2 jumbo: 1 iff this partial block is the bank's first write
    uint8_t partial_dir = 0u;          // 0=none, 1=slab-L, 2=slab-R, 3=poly-L, 4=poly-R

    [[nodiscard]] bool has_partial() const noexcept { return partial_slabs_done != 0u; }
    [[nodiscard]] bool has_slab_partial() const noexcept {
        return partial_slabs_done != 0u && (partial_dir == 1u || partial_dir == 2u);
    }
    [[nodiscard]] bool has_poly_partial() const noexcept {
        return partial_slabs_done != 0u && (partial_dir == 3u || partial_dir == 4u);
    }

    void clear_partial() noexcept {
        partial_slabs_done = 0u;
        partial_groups = 0u;
        partial_overwrite = 0u;
        partial_dir = 0u;
    }

    [[nodiscard]] uint64_t partial_rows() const noexcept {
        const uint8_t grp = (partial_dir == 3u || partial_dir == 4u) ? partial_slabs_done : partial_groups;
        return static_cast<uint64_t>(grp) << kStreamCosetLogSize;
    }

    [[nodiscard]] uint64_t partial_lo() const noexcept {
        assert(partial_dir >= 1u && partial_dir <= 4u);
        return (partial_dir == 1u || partial_dir == 3u) ? (cov_lo - partial_rows()) : cov_hi;
    }

    [[nodiscard]] uint64_t partial_hi() const noexcept {
        assert(partial_dir >= 1u && partial_dir <= 4u);
        return (partial_dir == 1u || partial_dir == 3u) ? cov_lo : (cov_hi + partial_rows());
    }

    void invalidate() noexcept {
        state = BankState::Empty;
        num_cosets = 0u;
        live_first = 0u;
        has_written = 0u;
        cov_lo = 0u;
        cov_hi = 0u;
        clear_partial();
    }
};

static_assert(std::is_trivially_destructible_v<CosetBank>);
static_assert(sizeof(CosetBank) <= 176u);
static_assert(sizeof(void*) != 8u || sizeof(size_t) != 8u || sizeof(CosetBank) == 176u);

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
// promote/split churn) and caps W >= 129 at clamp(floor_pow2(W / 4), 64, 256)
// (preserving explicit caller cfg.max_chunk_size <= cap overrides).
[[nodiscard]] constexpr uint32_t compute_encoder_max_chunk(const StreamConfig& cfg) noexcept {
    const uint32_t g_cfg = stream_effective_max_chunk_size(cfg);
    if (cfg.window_size <= 128u) {
        return kStreamMinChunkSize;
    }
    const uint32_t quarter = cfg.window_size >> 2u;  // >= 32 since W >= 129
    uint32_t cap = uint32_t{1u} << floor_log2(quarter);
    if (cap < 64u) {
        cap = 64u;
    }
    if (cap > kStreamMaxChunkSize) {
        cap = kStreamMaxChunkSize;
    }
    uint32_t g = (g_cfg < cap) ? g_cfg : cap;
    if (g < kStreamMinChunkSize) {
        g = kStreamMinChunkSize;
    }
    return g;
}

// Bank width M (number of V_4 parity cosets folded per shared d_tilde scan) and
// whether a second deadline-paced next_bank is active.
[[nodiscard]] constexpr uint8_t compute_bank_m(const StreamConfig& cfg) noexcept {
    if (cfg.window_size <= 1024u) {
        return 1u;  // M=1 + paced next_bank minimizes 16-leaf toggle overhead at W<=1024
    }
    return kMaxBankCosets;  // M=4 proved optimal over M=8 at W=4096..16,384
}

// Single immutable config-only predicate for W-5 E1 tiny-window direct-Cauchy fast-path.
// Binds sizing, preflight, allocation, and execution in strict lockstep: omits coset banks,
// pending_planes, and evict_planes while retaining raw chunks[] metadata for getter parity.
[[nodiscard]] constexpr bool compute_tiny_direct_cauchy(const StreamConfig& cfg) noexcept {
    return cfg.window_size <= 128u && cfg.packet_bytes <= 128u;
}

[[nodiscard]] constexpr bool compute_use_next_bank(const StreamConfig& cfg) noexcept {
    return !compute_tiny_direct_cauchy(cfg) && cfg.window_size >= 128u;
}

[[nodiscard]] constexpr uint32_t compute_evict_row_cap(const StreamConfig& cfg,
                                                       size_t plane_stride) noexcept {
    if (compute_tiny_direct_cauchy(cfg) || cfg.window_size < 2u * kStreamMinChunkSize) {
        return 0u;  // Direct-Cauchy or W < 32 (at most one 16-row leaf; retirement hits all-expired path)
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

// Compute Theorem 4A single-read weighted fold coefficients for aligned chunk [base, base + 2^g)
// stored in canonical pre-shifted form at omega8(base & (G - 1)) inside its G-aligned super-block:
//   lambda[t] = s_g(h_c)^{-1} * prod_{r=0}^{g-5} s_{4+r}(h_B)^{t_r}  for t in [0, 2^(g-4)),
// where h_c = omega(anchor ^ (base & 32767)) and h_B = omega(anchor ^ ((base & 32767) & ~(G - 1))).
// Returns false only if s_g(h_c) == 0 or s_{4+r}(h_B) == 0 (unreachable for valid parity anchors).
[[nodiscard]] inline bool compute_fold_weights_gf16(uint32_t log_size,
                                                    uint32_t h_c_coord,
                                                    uint32_t h_B_coord,
                                                    uint16_t* lambda) noexcept {
    assert(log_size >= kStreamCosetLogSize && log_size <= 8u);
    const uint16_t sg = static_cast<uint16_t>(eval_s_omega_baseline(log_size, h_c_coord));
    if (sg == 0u) {
        return false;
    }
    lambda[0] = gf16_inv_log(sg);
    assert(lambda[0] != 0u);
    const uint32_t num_upper = log_size - kStreamCosetLogSize;
    for (uint32_t r = 0u; r < num_upper; ++r) {
        const uint16_t sr = static_cast<uint16_t>(eval_s_omega_baseline(kStreamCosetLogSize + r, h_B_coord));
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
                                                    uint32_t h_c_coord,
                                                    uint32_t h_B_coord,
                                                    uint32_t* lambda) noexcept {
    assert(log_size >= kStreamCosetLogSize && log_size <= 8u);
    const uint32_t sg = eval_s_omega_baseline(log_size, h_c_coord);
    if (sg == 0u) {
        return false;
    }
    const Gf16LogExpTables& tbl = gf16_log_exp_tables();
    lambda[0] = gf32_inv_log(sg);
    assert(lambda[0] != 0u);
    const uint32_t num_upper = log_size - kStreamCosetLogSize;
    for (uint32_t r = 0u; r < num_upper; ++r) {
        const uint32_t sr = eval_s_omega_baseline(kStreamCosetLogSize + r, h_B_coord);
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

// Precomputed F_2-linear offset table s_4(omega(16*u)) for u in [0, 15].
// Because 16*u < 256, omega(16*u) lies in embedded GF(2^8) and s_4 maps GF(2^8) -> GF(2^8),
// so s_4(omega(h_B ^ 16*u)) = s_4(omega(h_B)) ^ kS4LeafOffsets.v[u] in BOTH GF(2^16) and GF(2^32)!
struct S4LeafOffsetTable {
    uint8_t v[kStreamCosetSize]{};
};

constexpr S4LeafOffsetTable make_s4_leaf_offsets() noexcept {
    S4LeafOffsetTable t{};
    for (uint32_t u = 0u; u < kStreamCosetSize; ++u) {
        t.v[u] = static_cast<uint8_t>(eval_s_omega(kStreamCosetLogSize, u << kStreamCosetLogSize));
    }
    return t;
}

constexpr bool verify_s4_leaf_offsets() noexcept {
    for (uint32_t u = 0u; u < kStreamCosetSize; ++u) {
        if (eval_s_omega(kStreamCosetLogSize, u << kStreamCosetLogSize) >= 256u) {
            return false;
        }
    }
    return true;
}

static_assert(verify_s4_leaf_offsets(),
              "s_4(omega(16*u)) must lie in embedded GF(2^8) for all u in [0, 15]");
inline constexpr S4LeafOffsetTable kS4LeafOffsets = make_s4_leaf_offsets();

// Fast SIMD cur_log == 4 super-block weight generation for contiguous 16-row leaves
// u0 .. u0 + num_leaves - 1 inside aligned super-block `block_coord` across m_cnt anchors.
// Returns false iff any denominator s_4(h) == 0 (unreachable for valid parity anchors).
[[nodiscard]] inline bool fill_superblock_curlog4_weights_gf16(
    uint32_t block_coord,
    uint32_t u0,
    uint32_t num_leaves,
    const CosetBank& dst_bank,
    uint32_t first_a,
    uint32_t m_cnt,
    const KernelTable& kt,
    uint16_t* h_vals,
    uint16_t* lambda_out) noexcept {
    assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
    assert(num_leaves >= 1u && u0 + num_leaves <= kStreamCosetSize);
    uint16_t s_vals[kMaxBankCosets * kStreamCosetSize];
    for (uint32_t a = 0u; a < m_cnt; ++a) {
        const uint32_t h_B_coord = dst_bank.anchor_coords[first_a + a] ^ block_coord;
        h_vals[a] = omega16(static_cast<uint16_t>(h_B_coord));
        const uint16_t s_B = static_cast<uint16_t>(eval_s_omega_baseline(kStreamCosetLogSize, h_B_coord));
        uint16_t* const dst = s_vals + a * num_leaves;
        for (uint32_t k = 0u; k < num_leaves; ++k) {
            const uint16_t sv = static_cast<uint16_t>(s_B ^ static_cast<uint16_t>(kS4LeafOffsets.v[u0 + k]));
            if (sv == 0u) {
                assert(false && "s_4(h) == 0 in fill_superblock_curlog4_weights_gf16");
                return false;
            }
            dst[k] = sv;
        }
    }
    kt.batch_inv_gf16(s_vals, lambda_out, static_cast<size_t>(m_cnt) * num_leaves);
    return true;
}

[[nodiscard]] inline bool fill_superblock_curlog4_weights_gf32(
    uint32_t block_coord,
    uint32_t u0,
    uint32_t num_leaves,
    const CosetBank& dst_bank,
    uint32_t first_a,
    uint32_t m_cnt,
    const KernelTable& kt,
    uint32_t* h_vals,
    uint32_t* lambda_out) noexcept {
    assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
    assert(num_leaves >= 1u && u0 + num_leaves <= kStreamCosetSize);
    uint32_t s_vals[kMaxBankCosets * kStreamCosetSize];
    for (uint32_t a = 0u; a < m_cnt; ++a) {
        const uint32_t h_B_coord = dst_bank.anchor_coords[first_a + a] ^ block_coord;
        h_vals[a] = omega32(h_B_coord);
        const uint32_t s_B = eval_s_omega_baseline(kStreamCosetLogSize, h_B_coord);
        uint32_t* const dst = s_vals + a * num_leaves;
        for (uint32_t k = 0u; k < num_leaves; ++k) {
            const uint32_t sv = s_B ^ static_cast<uint32_t>(kS4LeafOffsets.v[u0 + k]);
            if (sv == 0u) {
                assert(false && "s_4(h) == 0 in fill_superblock_curlog4_weights_gf32");
                return false;
            }
            dst[k] = sv;
        }
    }
    kt.batch_inv_gf32(s_vals, lambda_out, static_cast<size_t>(m_cnt) * num_leaves);
    return true;
}

struct TinyCoordBuf {
    uint16_t* y16;  // Active when tiny_direct_cauchy && GF16 (ring_cap entries)
    uint32_t* y32;  // Active when tiny_direct_cauchy && GF32 (ring_cap entries)
};

static_assert(std::is_trivial_v<TinyCoordBuf>);

inline constexpr uint32_t kTinyBatchRows = 4u;
// C5: Rate-sensitive raw-start W <= 128 direct-Cauchy threshold:
// Stay direct when steady-state source cadence >= 7 packets/repair (<= ~14% repair rate);
// switch once to banked after 2 consecutive dense emits (< 7 packets/repair) or multi-repair batch.
inline constexpr uint64_t kHybridDirectMinDelta = 7u;
inline constexpr uint8_t kHybridDenseSwitchStreak = 2u;

inline constexpr uint64_t kMaxCosetBatchId =
    std::numeric_limits<uint64_t>::max() >> kStreamCosetLogSize;

}  // namespace

struct StreamEncoder::Impl {
    StreamConfig cfg{};
    uint32_t plane_count = 2u;
    // C5: Rate-sensitive W <= 128 direct-Cauchy state packed strictly into existing 4B alignment hole!
    //   0 = Banked (permanent until reset)
    //   1 = RawStart (initial state on reset for !tiny_direct_cauchy && W <= 128)
    //   2 = RawDirectActive (low-rate singleton direct-Cauchy mode; chunks stay cur_log == 0)
    uint8_t hybrid_direct_mode = 0u;
    uint8_t hybrid_dense_streak = 0u;
    // R2-2A: Right-frontier rows synced on current active_bank (bits 0..14) + 1-bit slid flag (bit 15).
    // Stays 0 on frozen windows / bursts / prefilled Test 9B, enabling sliding pacing without +1 B Impl!
    static constexpr uint16_t kBankSlidBit = 0x8000u;
    static constexpr uint16_t kBankRightRowsMask = 0x7FFFu;
    uint16_t bank_right_rows = 0u;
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
    bool deferred_promote_pending = false;
    bool tiny_direct_cauchy = false;  // Immutable config predicate (packs in existing 1B padding!)
    uint64_t win_start = 0u;
    uint64_t win_end = 0u;
    uint64_t repair_seq = 0u;

    // Circular deque of contiguous, dyadically aligned committed chunks
    ChunkMeta* chunks = nullptr;
    uint32_t chunk_head = 0u;
    uint32_t chunk_count = 0u;

    // Single plane-major ring buffer (ring_cap * plane_stride per plane):
    //   - Left/right live tails and ifft_valid==0 chunks hold raw unpacked planes.
    //   - ifft_valid==1 chunks hold in-place GF(2^8) IFFT_{V_{cur_log}} sub-blocks.
    uint8_t* ring_planes[4] = {nullptr, nullptr, nullptr, nullptr};

    // Mutually exclusive auxiliary arena pointers (zero Impl size growth!):
    //   - !tiny_direct_cauchy: evict_planes[0..3] (evict_row_cap * plane_stride per plane)
    //   -  tiny_direct_cauchy: tiny_y (precomputed ring_cap source field elements)
    union {
        uint8_t* evict_planes[4];
        TinyCoordBuf tiny_y;
    } aux_buf = {{nullptr, nullptr, nullptr, nullptr}};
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
    // Mutually exclusive 8B auxiliary position (zero Impl size growth: W <= 128 has eff_max_chunk == 16
    // so deferred_promote_pending is permanently false while hybrid_direct_mode != 0u!).
    union {
        uint64_t deferred_promote_pos;
        uint64_t hybrid_last_win_end;
    } aux_pos = {0u};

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

    // Binary search for index of chunk containing `seq` (base <= seq < base + size), or chunk_count.
    [[nodiscard]] uint32_t find_chunk_containing(uint64_t seq) const noexcept {
        uint32_t lo = 0u;
        uint32_t hi = chunk_count;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            const ChunkMeta& c = chunk_at(mid);
            if (c.base + c.size <= seq) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < chunk_count) {
            const ChunkMeta& c = chunk_at(lo);
            if (c.base <= seq && seq < c.base + c.size) {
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

    // ---- Canonical Pre-Shift & In-Place GF(2^8) Transform Helpers ----

    // R2-2A: Super-block alignment span for canonical pre-shift & Theorem 4A multi-leaf fusion.
    // For W <= 128 (eff_max_chunk == 16), aligns 16-row leaves to min(256, ring_cap) so
    // consecutive leaves inside one ring-contiguous block fuse into ONE fft_gf{16,32}(16)
    // call with +0 B workspace and zero ring wraparound.
    [[nodiscard]] uint32_t current_bank_right_rows() const noexcept {
        return static_cast<uint32_t>(bank_right_rows & kBankRightRowsMask);
    }

    [[nodiscard]] bool current_bank_slid() const noexcept {
        return bank_right_rows != 0u;
    }

    void mark_bank_slid() noexcept {
        bank_right_rows = static_cast<uint16_t>(bank_right_rows | kBankSlidBit);
    }

    void add_bank_right_rows(uint32_t rows) noexcept {
        const uint32_t acc = current_bank_right_rows() + rows;
        const uint16_t clamped =
            (acc > kBankRightRowsMask) ? kBankRightRowsMask : static_cast<uint16_t>(acc);
        bank_right_rows = static_cast<uint16_t>(clamped | kBankSlidBit);
    }

    [[nodiscard]] uint32_t fold_block_size() const noexcept {
        if (eff_max_chunk == kStreamMinChunkSize && cfg.window_size <= 128u &&
            ring_cap >= 2u * kStreamMinChunkSize) {
            return (ring_cap < kStreamMaxChunkSize) ? ring_cap : kStreamMaxChunkSize;
        }
        return eff_max_chunk;
    }

    [[nodiscard]] uint32_t chunk_block_offset(uint64_t base) const noexcept {
        return static_cast<uint32_t>(base & static_cast<uint64_t>(fold_block_size() - 1u));
    }

    [[nodiscard]] uint8_t chunk_shift8(uint64_t base) const noexcept {
        return omega8(static_cast<uint8_t>(chunk_block_offset(base)));
    }

    [[nodiscard]] uint32_t chunk_block_coord(uint64_t base) const noexcept {
        return stream_source_coord(base) & ~(fold_block_size() - 1u);
    }

    void transform_planes_ifft_slab(uint8_t* const* planes,
                                    uint32_t src_row,
                                    uint8_t log_size,
                                    uint8_t shift8,
                                    const KernelTable& kt,
                                    size_t byte_begin,
                                    size_t byte_end) const noexcept {
        const size_t row_off = static_cast<size_t>(src_row) * plane_stride;
        for (uint32_t q = 0u; q < plane_count; ++q) {
            kt.ifft_gf8(planes[q] + row_off, plane_stride,
                        log_size, shift8, byte_begin, byte_end);
        }
    }

    void transform_planes_curlog4_slab(uint8_t* const* planes,
                                       uint32_t src_row,
                                       uint64_t base_seq,
                                       uint16_t num_rows,
                                       const KernelTable& kt,
                                       size_t byte_begin,
                                       size_t byte_end) const noexcept {
        assert((num_rows & (kStreamMinChunkSize - 1u)) == 0u);
        const uint32_t num_leaves = num_rows >> kStreamCosetLogSize;
        for (uint32_t k = 0u; k < num_leaves; ++k) {
            const uint64_t leaf_base = base_seq + (static_cast<uint64_t>(k) << kStreamCosetLogSize);
            transform_planes_ifft_slab(planes,
                                       src_row + (k << kStreamCosetLogSize),
                                       static_cast<uint8_t>(kStreamCosetLogSize),
                                       chunk_shift8(leaf_base),
                                       kt, byte_begin, byte_end);
        }
    }

    void transform_chunk_ifft_in_place(ChunkMeta& chunk,
                                       uint8_t target_cur_log,
                                       const KernelTable& kt,
                                       const ParallelForFn* parallel_for = nullptr) noexcept {
        if (chunk.is_ifft_valid()) {
            return;
        }
        assert(target_cur_log == kStreamCosetLogSize || target_cur_log == chunk.log_size);
        const uint32_t slot = static_cast<uint32_t>(chunk.base & ring_mask);
        assert(slot + chunk.size <= ring_cap);
        const uint8_t shift8 = chunk_shift8(chunk.base);
        const size_t num_tasks =
            (parallel_for != nullptr)
                ? choose_slab_tasks(chunk.size, plane_count, active_bytes, *parallel_for)
                : 1u;
        auto run_range = [&](size_t b_begin, size_t b_end) noexcept {
            if (target_cur_log == kStreamCosetLogSize && chunk.log_size > kStreamCosetLogSize) {
                transform_planes_curlog4_slab(ring_planes, slot, chunk.base, chunk.size, kt, b_begin, b_end);
            } else {
                transform_planes_ifft_slab(ring_planes, slot, chunk.log_size, shift8, kt, b_begin, b_end);
            }
        };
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
                    run_range(b_begin, b_end);
                }
            });
        } else {
            run_range(0u, active_bytes);
        }
        // P1-1: publish representation flag strictly AFTER transforms complete.
        chunk.cur_log = target_cur_log;
    }

    // Zero-inversion single-stage LCH butterfly merge of two pre-shifted aligned siblings in ring_planes.
    // Both children occupy [left_base, left_base + half) and [left_base + half, left_base + 2*half)
    // pre-shifted at omega8(off) and omega8(off + half), where off = left_base & (eff_max_chunk - 1).
    void merge_stage_in_place(uint64_t left_base,
                              uint8_t child_log,
                              const KernelTable& kt,
                              const ParallelForFn* parallel_for = nullptr) noexcept {
        const uint32_t half = uint32_t{1u} << child_log;
        const uint32_t slot = static_cast<uint32_t>(left_base & ring_mask);
        assert(slot + (half << 1u) <= ring_cap);
        const uint32_t off = chunk_block_offset(left_base);
        assert((off & ((half << 1u) - 1u)) == 0u);
        const uint8_t w = lch_twiddle_gf8_zero_shift_baseline(child_log, off);

        auto run_slab = [&](size_t b_begin, size_t b_end) noexcept {
            constexpr size_t kMergeSlab = 4096u;
            for (size_t sb = b_begin; sb < b_end; sb += kMergeSlab) {
                const size_t rem = b_end - sb;
                const size_t len = (rem < kMergeSlab) ? rem : kMergeSlab;
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    uint8_t* const p_base =
                        ring_planes[q] + static_cast<size_t>(slot) * plane_stride + sb;
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt.bfly_r2_inv_gf8(p_base + static_cast<size_t>(i) * plane_stride,
                                           p_base + static_cast<size_t>(i + half) * plane_stride,
                                           w, len);
                    }
                }
            }
        };

        const size_t num_tasks =
            (parallel_for != nullptr)
                ? choose_slab_tasks(static_cast<uint64_t>(half) << 1u, plane_count, active_bytes, *parallel_for)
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
                    run_slab(b_begin, b_end);
                }
            });
        } else {
            run_slab(0u, active_bytes);
        }
    }

    // Zero-inversion synchronous j-outer 2048B-slab multi-stage LCH butterfly merge of an aligned
    // 2^target_log block (stages st = start_log .. target_log - 1, start_log >= 4) in one pass.
    // Because stages >= 4 never mix row indices with different (row & 15) residues, putting j in [0..15]
    // outside st keeps <= 16 * 2048 B = 32 KiB L1d-hot with a single parallel_for dispatch!
    void merge_run_stages_in_place(uint64_t block_base,
                                   uint8_t start_log,
                                   uint8_t target_log,
                                   const KernelTable& kt,
                                   const ParallelForFn* parallel_for = nullptr) noexcept {
        assert(start_log >= kStreamCosetLogSize && target_log > start_log && target_log <= 8u);
        const uint32_t total_rows = uint32_t{1u} << target_log;
        assert((block_base & static_cast<uint64_t>(total_rows - 1u)) == 0u);
        const uint32_t slot = static_cast<uint32_t>(block_base & ring_mask);
        assert(slot + total_rows <= ring_cap);
        const uint32_t base_off = chunk_block_offset(block_base);

        auto run_slab = [&](size_t b_begin, size_t b_end) noexcept {
            constexpr size_t kMergeSlab = 2048u;
            for (size_t sb = b_begin; sb < b_end; sb += kMergeSlab) {
                const size_t rem = b_end - sb;
                const size_t len = (rem < kMergeSlab) ? rem : kMergeSlab;
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    uint8_t* const blk_ptr =
                        ring_planes[q] + static_cast<size_t>(slot) * plane_stride + sb;
                    for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                        uint8_t* const j_ptr = blk_ptr + static_cast<size_t>(j) * plane_stride;
                        for (uint8_t st = start_log; st < target_log; ++st) {
                            const uint32_t half = uint32_t{1u} << st;
                            const uint32_t step = half << 1u;
                            for (uint32_t off = 0u; off < total_rows; off += step) {
                                const uint8_t w =
                                    lch_twiddle_gf8_zero_shift_baseline(st, base_off + off);
                                uint8_t* const p0 = j_ptr + static_cast<size_t>(off) * plane_stride;
                                for (uint32_t hi = 0u; hi < half; hi += kStreamCosetSize) {
                                    kt.bfly_r2_inv_gf8(p0 + static_cast<size_t>(hi) * plane_stride,
                                                       p0 + static_cast<size_t>(hi + half) * plane_stride,
                                                       w, len);
                                }
                            }
                        }
                    }
                }
            }
        };

        const size_t num_tasks =
            (parallel_for != nullptr)
                ? choose_slab_tasks(static_cast<uint64_t>(total_rows), plane_count, active_bytes, *parallel_for)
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
                    run_slab(b_begin, b_end);
                }
            });
        } else {
            run_slab(0u, active_bytes);
        }
    }

    // Bring chunk `c` up to full cur_log == c.log_size (used on 4T or mixed 1T<->4T merges).
    void ensure_chunk_full_curlog(ChunkMeta& c,
                                  const KernelTable& kt,
                                  const ParallelForFn* parallel_for) noexcept {
        if (!c.is_ifft_valid()) {
            transform_chunk_ifft_in_place(c, c.log_size, kt, parallel_for);
            return;
        }
        if (c.cur_log < c.log_size) {
            merge_run_stages_in_place(c.base, c.cur_log, c.log_size, kt, parallel_for);
            c.cur_log = c.log_size;
        }
    }

    // Merge two contiguous aligned sibling chunks with mixed raw/transformed cur_log support.
    // On 1T (!parallel_for->enabled()), W3-ZM coalesces cur_log == 4 leaves in 0.00 us (0 stages!);
    // on 4T (or if either sibling already has cur_log > 4 from a prior 4T call), merges cleanly to merged_log.
    ChunkMeta merge_two_siblings(ChunkMeta& left,
                                 ChunkMeta& right,
                                 const KernelTable& kt,
                                 const ParallelForFn* parallel_for) noexcept {
        assert(left.size == right.size && right.base == left.base + left.size);
        const uint16_t merged_size = static_cast<uint16_t>(left.size << 1u);
        const uint8_t merged_log = static_cast<uint8_t>(left.log_size + 1u);
        assert((left.base & static_cast<uint64_t>(merged_size - 1u)) == 0u);
        if (!left.is_ifft_valid() && !right.is_ifft_valid()) {
            return make_chunk_meta(left.base, merged_size, merged_log, 0u);
        }
        const bool use_full_merge = (parallel_for != nullptr && parallel_for->enabled());
        const bool both_zm_compat =
            (!left.is_ifft_valid() || left.cur_log == kStreamCosetLogSize) &&
            (!right.is_ifft_valid() || right.cur_log == kStreamCosetLogSize);
        if (!use_full_merge && both_zm_compat) {
            if (!left.is_ifft_valid()) {
                transform_chunk_ifft_in_place(left, static_cast<uint8_t>(kStreamCosetLogSize), kt, nullptr);
            }
            if (!right.is_ifft_valid()) {
                transform_chunk_ifft_in_place(right, static_cast<uint8_t>(kStreamCosetLogSize), kt, nullptr);
            }
            return make_chunk_meta(left.base, merged_size, merged_log,
                                   static_cast<uint8_t>(kStreamCosetLogSize));
        }
        ensure_chunk_full_curlog(left, kt, parallel_for);
        ensure_chunk_full_curlog(right, kt, parallel_for);
        merge_stage_in_place(left.base, left.log_size, kt, parallel_for);
        return make_chunk_meta(left.base, merged_size, merged_log, merged_log);
    }

    // ---- Chunk Promotion / Coalescing Helpers ----

    // Return true iff [seg_lo, seg_hi) does not strictly straddle any live bank boundary
    // or overlap any in-progress C2 jumbo partial-slab block.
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
            if (b.has_partial()) {
                const uint64_t p_lo = b.partial_lo();
                const uint64_t p_hi = b.partial_hi();
                if (seg_hi > p_lo && seg_lo < p_hi) {
                    return false;
                }
            }
            return true;
        };
        return ok_bank(active_bank) && ok_bank(next_bank);
    }

    // Try to promote an aligned eff_max_chunk group (Flat256) or aligned sibling pair
    // (DyadicRamp) starting at `idx`, strictly within [bound_lo, bound_hi].
    // Uses zero-inversion pre-shifted LCH butterfly merges for transformed leaves/siblings.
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
            bool any_ifft = false;
            for (uint32_t i = 0u; i < sub_needed; ++i) {
                const ChunkMeta& sub = chunk_at(idx + i);
                if (sub.size != kStreamMinChunkSize ||
                    sub.base != first.base + static_cast<uint64_t>(i) * kStreamMinChunkSize) {
                    return false;
                }
                if (sub.is_ifft_valid()) {
                    any_ifft = true;
                }
            }
            const uint8_t merged_log = static_cast<uint8_t>(floor_log2(eff_max_chunk));
            if (!any_ifft) {
                replace_chunk_run(idx, sub_needed,
                                  make_chunk_meta(first.base, static_cast<uint16_t>(eff_max_chunk),
                                                  merged_log, 0u));
                return true;
            }
            for (uint32_t i = 0u; i < sub_needed; ++i) {
                if (!chunk_at(idx + i).is_ifft_valid()) {
                    transform_chunk_ifft_in_place(chunk_at(idx + i),
                                                  static_cast<uint8_t>(kStreamCosetLogSize),
                                                  kt, parallel_for);
                }
            }
            const bool use_full_merge = (parallel_for != nullptr && parallel_for->enabled());
            if (!use_full_merge) {
                // W3-ZM: 0.00 us cur_log = 4 metadata coalesce (all 16 leaves stay independent!).
                replace_chunk_run(idx, sub_needed,
                                  make_chunk_meta(first.base, static_cast<uint16_t>(eff_max_chunk),
                                                  merged_log,
                                                  static_cast<uint8_t>(kStreamCosetLogSize)));
                return true;
            }
            merge_run_stages_in_place(first.base,
                                      static_cast<uint8_t>(kStreamCosetLogSize),
                                      merged_log, kt, parallel_for);
            replace_chunk_run(idx, sub_needed,
                              make_chunk_meta(first.base, static_cast<uint16_t>(eff_max_chunk),
                                              merged_log, merged_log));
            return true;
        }

        // DyadicRamp: merge greedily as long as aligned right sibling exists within bound_hi.
        bool promoted = false;
        while (idx + 1u < chunk_count) {
            ChunkMeta& left = chunk_at(idx);
            ChunkMeta& right = chunk_at(idx + 1u);
            if (left.size != right.size || left.size >= eff_max_chunk ||
                right.base != left.base + left.size) {
                break;
            }
            const uint32_t merged_size = static_cast<uint32_t>(left.size) << 1u;
            if ((left.base & static_cast<uint64_t>(merged_size - 1u)) != 0u ||
                bound_hi < left.base ||
                (bound_hi - left.base) < merged_size ||
                !range_respects_bank_bounds(left.base, left.base + merged_size)) {
                break;
            }
            const ChunkMeta merged = merge_two_siblings(left, right, kt, parallel_for);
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
            if (left.size != right.size || left.size >= eff_max_chunk ||
                left.base < bound_lo || right.base != left.base + left.size) {
                break;
            }
            const uint32_t merged_size = static_cast<uint32_t>(left.size) << 1u;
            if ((left.base & static_cast<uint64_t>(merged_size - 1u)) != 0u ||
                !range_respects_bank_bounds(left.base, left.base + merged_size)) {
                break;
            }
            const ChunkMeta merged = merge_two_siblings(left, right, kt, parallel_for);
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
        assert(!tiny_direct_cauchy);
        assert(evict_row_cap > 0u && aux_buf.evict_planes[0] != nullptr);
        assert(evict_count < kMaxEvictEntries);
        assert(evict_rows_used + c.size <= evict_row_cap);
        const uint32_t src_slot = static_cast<uint32_t>(c.base & ring_mask);
        assert(src_slot + c.size <= ring_cap);
        const size_t src_off = static_cast<size_t>(src_slot) * plane_stride;
        const size_t dst_off = static_cast<size_t>(evict_rows_used) * plane_stride;

        if (active_bytes == plane_stride) {
            const size_t total_bytes = static_cast<size_t>(c.size) * plane_stride;
            for (uint32_t q = 0u; q < plane_count; ++q) {
                std::memcpy(aux_buf.evict_planes[q] + dst_off, ring_planes[q] + src_off, total_bytes);
            }
        } else {
            for (uint32_t q = 0u; q < plane_count; ++q) {
                uint8_t* dp = aux_buf.evict_planes[q] + dst_off;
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
            static_cast<uint8_t>(c.is_ifft_valid() ? 1u : 0u),
            c.cur_log,
            0u,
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
        deferred_promote_pending = false;
        bank_right_rows = 0u;
        if (hybrid_direct_mode == 0u) {
            aux_pos.deferred_promote_pos = 0u;
        }
    }

    // Preserve retired chunk `c` in evict_stash if any live bank covers it;
    // otherwise invalidate banks whose coverage cannot fit in evict_stash (0 work in add_source_packet!).
    void record_retired_chunk_for_banks(const ChunkMeta& c) noexcept {
        auto check_bank = [&](CosetBank& b) noexcept -> bool {
            if (b.state == BankState::Empty) {
                return false;
            }
            const uint64_t c_end = c.base + c.size;
            if (b.has_partial() && c_end > b.partial_lo()) {
                b.invalidate();
                return false;
            }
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

        // R2-2A: Preserve disjointness with PartialPolyAcc stored in evict_planes[evict_row_cap - 16 ..]:
        // invalidate any bank holding a live poly-partial before evict_stash writes into those tail rows!
        if (evict_row_cap >= kStreamCosetSize &&
            evict_rows_used + c.size > evict_row_cap - kStreamCosetSize) {
            if (next_bank.has_poly_partial()) {
                next_bank.invalidate();
                need_next = false;
            }
            if (active_bank.has_poly_partial()) {
                active_bank.invalidate();
                need_active = false;
            }
            if (!need_active && !need_next) {
                if (active_bank.state == BankState::Empty && next_bank.state == BankState::Empty) {
                    clear_evict_stash();
                }
                return;
            }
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
            if (b.has_partial() && pf_end > b.partial_lo()) {
                b.invalidate();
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

        bool need_active = check_bank(active_bank);
        bool need_next = check_bank(next_bank);
        if (!need_active && !need_next) {
            if (active_bank.state == BankState::Empty && next_bank.state == BankState::Empty) {
                clear_evict_stash();
            }
            return;
        }

        // R2-2A: Preserve disjointness with PartialPolyAcc stored in evict_planes[evict_row_cap - 16 ..].
        if (evict_row_cap >= kStreamCosetSize &&
            evict_rows_used + pf.size > evict_row_cap - kStreamCosetSize) {
            if (next_bank.has_poly_partial()) {
                next_bank.invalidate();
                need_next = false;
            }
            if (active_bank.has_poly_partial()) {
                active_bank.invalidate();
                need_active = false;
            }
            if (!need_active && !need_next) {
                if (active_bank.state == BankState::Empty && next_bank.state == BankState::Empty) {
                    clear_evict_stash();
                }
                return;
            }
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

        assert(!tiny_direct_cauchy);
        assert(aux_buf.evict_planes[0] != nullptr);
        const uint32_t pf_slot = static_cast<uint32_t>(pf.base & ring_mask);
        assert(pf_slot + pf.size <= ring_cap);
        for (uint32_t q = 0u; q < plane_count; ++q) {
            for (uint32_t r = 0u; r < pf.size; ++r) {
                const uint8_t* src =
                    (r < pf.saved_rows)
                        ? (pending_planes[q] + static_cast<size_t>(r) * plane_stride)
                        : (ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride);
                uint8_t* dst = aux_buf.evict_planes[q] + static_cast<size_t>(evict_rows_used + r) * plane_stride;
                std::memcpy(dst, src, active_bytes);
            }
        }
        evict_entries[evict_count++] = EvictEntry{
            pf.base,
            pf.size,
            static_cast<uint16_t>(evict_rows_used),
            pf.log_size,
            /*ifft_valid=*/1u,
            pf.cur_log,
            0u,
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
        if (next_bank.has_partial() && new_win_start > next_bank.partial_lo()) {
            next_bank.invalidate();
        }
        if (active_bank.has_partial() && new_win_start > active_bank.partial_lo()) {
            active_bank.invalidate();
        }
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
                    if (last.is_ifft_valid()) {
                        pending_front = PendingFront{
                            last.base, last.size, 0u, last.log_size, last.cur_log, {0u, 0u}};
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
            if (front.is_ifft_valid()) {
                pending_front = PendingFront{
                    front.base, front.size, 0u, front.log_size, front.cur_log, {0u, 0u}};
                pop_chunk_front();
                return;
            }
            while (!chunks_empty() && chunk_front().base < new_win_start) {
                const ChunkMeta cur = chunk_front();
                assert(!cur.is_ifft_valid());
                if (cur.size <= kStreamMinChunkSize || cur.base + cur.size <= new_win_start) {
                    record_retired_chunk_for_banks(cur);
                    pop_chunk_front();
                    continue;
                }
                pop_chunk_front();
                const uint16_t half_size = static_cast<uint16_t>(cur.size >> 1u);
                const uint8_t half_log = static_cast<uint8_t>(cur.log_size - 1u);
                push_chunk_front(make_chunk_meta(cur.base + half_size, half_size, half_log, 0u));
                push_chunk_front(make_chunk_meta(cur.base, half_size, half_log, 0u));
            }
        }
    }

    // Commit a newly completed aligned 16-chunk at the right frontier (0 FFT/IFFT work!).
    // Only coalesces RAW sibling metadata (cur_log == 0) so add_source_packet stays pure unpack;
    // transformed chunks merge lazily via zero-inversion LCH stages inside emit_repair().
    void commit_right_16_chunk(uint64_t chunk_base) noexcept {
        assert((chunk_base & (kStreamMinChunkSize - 1u)) == 0u);
        assert(chunk_base >= win_start && chunk_base + kStreamMinChunkSize <= win_end);

        push_chunk_back(make_chunk_meta(chunk_base,
                                        static_cast<uint16_t>(kStreamMinChunkSize),
                                        static_cast<uint8_t>(kStreamCosetLogSize),
                                        0u));

        if (eff_max_chunk <= kStreamMinChunkSize) {
            return;
        }

        if (cfg.chunk_schedule == StreamChunkSchedule::DyadicRamp) {
            while (chunk_count >= 2u) {
                const ChunkMeta& right = chunk_back(0u);
                const ChunkMeta& left = chunk_back(1u);
                if (left.size != right.size || left.size >= eff_max_chunk ||
                    left.is_ifft_valid() || right.is_ifft_valid() ||
                    right.base != left.base + left.size) {
                    break;
                }
                const uint32_t merged_size = static_cast<uint32_t>(left.size) << 1u;
                if ((left.base & static_cast<uint64_t>(merged_size - 1u)) != 0u ||
                    !range_respects_bank_bounds(left.base, left.base + merged_size)) {
                    break;
                }
                const ChunkMeta merged = make_chunk_meta(left.base,
                                                         static_cast<uint16_t>(merged_size),
                                                         static_cast<uint8_t>(left.log_size + 1u),
                                                         0u);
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
                        const ChunkMeta& sub = chunk_back(sub_needed - 1u - i);
                        if (sub.size != kStreamMinChunkSize || sub.is_ifft_valid() ||
                            sub.base != first.base + static_cast<uint64_t>(i) * kStreamMinChunkSize) {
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
                        push_chunk_back(make_chunk_meta(merged_base,
                                                        static_cast<uint16_t>(eff_max_chunk),
                                                        merged_log, 0u));
                    }
                }
            }
        }
    }

    // ---- Register-Accumulated Multi-Anchor Super-Block Fold Kernels (W3-E + W3-ZM) ----

    struct FoldPiece {
        uint64_t base;
        uint16_t size;
        uint8_t log_size;
        uint8_t ifft_valid;
        uint8_t cur_log;
        uint8_t target_cur_log;
    };

    [[nodiscard]] bool use_contiguous_fold_fastpath(size_t byte_begin, size_t byte_end) const noexcept {
        return !compact_descs_needed && (byte_begin == 0u) && (byte_end == plane_stride);
    }

    // Exact O(1) count of eff_max_chunk-aligned super-blocks overlapping [lo, hi) (wrap-safe).
    [[nodiscard]] uint32_t count_superblocks_in_range(uint64_t lo, uint64_t hi) const noexcept {
        if (hi <= lo) {
            return 0u;
        }
        const uint64_t g = eff_max_chunk;
        return static_cast<uint32_t>(((hi - 1u) / g) - (lo / g) + 1u);
    }

    // Compute Theorem 4A super-block weights across m_cnt anchors for a contiguous run of pieces
    // inside ONE aligned super-block [B, B + eff_max_chunk).
    // Fastpath: when all pieces have target_cur_log == 4 (100% of 1T W3-ZM runs), uses F_2-linear
    // s_4(h_B ^ 16*u) = s_4(h_B) ^ kS4LeafOffsets[u] + ONE SIMD kt.batch_inv_gf{16,32} call!
    [[nodiscard]] bool compute_superblock_run_weights_gf16(const FoldPiece* pieces,
                                                           uint32_t piece_cnt,
                                                           uint32_t total_groups,
                                                           const CosetBank& dst_bank,
                                                           uint32_t first_a,
                                                           uint32_t m_cnt,
                                                           const KernelTable& kt,
                                                           uint16_t* h_vals,
                                                           uint16_t* lambda_out) const noexcept {
        assert(piece_cnt >= 1u && total_groups >= 1u && total_groups <= kStreamCosetSize);
        const uint32_t block_coord = chunk_block_coord(pieces[0].base);
        bool all_curlog4 = true;
        for (uint32_t p = 0u; p < piece_cnt; ++p) {
            if (pieces[p].target_cur_log != kStreamCosetLogSize) {
                all_curlog4 = false;
                break;
            }
        }
        if (all_curlog4) {
            const uint32_t u0 = chunk_block_offset(pieces[0].base) >> kStreamCosetLogSize;
            return fill_superblock_curlog4_weights_gf16(block_coord, u0, total_groups,
                                                        dst_bank, first_a, m_cnt, kt,
                                                        h_vals, lambda_out);
        }
        for (uint32_t a = 0u; a < m_cnt; ++a) {
            const uint32_t h_B_coord = dst_bank.anchor_coords[first_a + a] ^ block_coord;
            h_vals[a] = omega16(static_cast<uint16_t>(h_B_coord));
            uint32_t g_off = 0u;
            for (uint32_t p = 0u; p < piece_cnt; ++p) {
                const uint8_t cl = pieces[p].target_cur_log;
                const uint32_t sub_cnt = static_cast<uint32_t>(pieces[p].size) >> cl;
                const uint32_t sub_groups = uint32_t{1u} << (cl - kStreamCosetLogSize);
                for (uint32_t s = 0u; s < sub_cnt; ++s) {
                    const uint64_t sub_base = pieces[p].base + (static_cast<uint64_t>(s) << cl);
                    const uint32_t h_c_coord =
                        dst_bank.anchor_coords[first_a + a] ^ stream_source_coord(sub_base);
                    if (!compute_fold_weights_gf16(cl, h_c_coord, h_B_coord,
                                                   &lambda_out[a * total_groups + g_off])) {
                        assert(false && "s_g(h) == 0 in compute_superblock_run_weights_gf16");
                        return false;
                    }
                    g_off += sub_groups;
                }
            }
            assert(g_off == total_groups);
        }
        return true;
    }

    [[nodiscard]] bool compute_superblock_run_weights_gf32(const FoldPiece* pieces,
                                                           uint32_t piece_cnt,
                                                           uint32_t total_groups,
                                                           const CosetBank& dst_bank,
                                                           uint32_t first_a,
                                                           uint32_t m_cnt,
                                                           const KernelTable& kt,
                                                           uint32_t* h_vals,
                                                           uint32_t* lambda_out) const noexcept {
        assert(piece_cnt >= 1u && total_groups >= 1u && total_groups <= kStreamCosetSize);
        const uint32_t block_coord = chunk_block_coord(pieces[0].base);
        bool all_curlog4 = true;
        for (uint32_t p = 0u; p < piece_cnt; ++p) {
            if (pieces[p].target_cur_log != kStreamCosetLogSize) {
                all_curlog4 = false;
                break;
            }
        }
        if (all_curlog4) {
            const uint32_t u0 = chunk_block_offset(pieces[0].base) >> kStreamCosetLogSize;
            return fill_superblock_curlog4_weights_gf32(block_coord, u0, total_groups,
                                                        dst_bank, first_a, m_cnt, kt,
                                                        h_vals, lambda_out);
        }
        for (uint32_t a = 0u; a < m_cnt; ++a) {
            const uint32_t h_B_coord = dst_bank.anchor_coords[first_a + a] ^ block_coord;
            h_vals[a] = omega32(h_B_coord);
            uint32_t g_off = 0u;
            for (uint32_t p = 0u; p < piece_cnt; ++p) {
                const uint8_t cl = pieces[p].target_cur_log;
                const uint32_t sub_cnt = static_cast<uint32_t>(pieces[p].size) >> cl;
                const uint32_t sub_groups = uint32_t{1u} << (cl - kStreamCosetLogSize);
                for (uint32_t s = 0u; s < sub_cnt; ++s) {
                    const uint64_t sub_base = pieces[p].base + (static_cast<uint64_t>(s) << cl);
                    const uint32_t h_c_coord =
                        dst_bank.anchor_coords[first_a + a] ^ stream_source_coord(sub_base);
                    if (!compute_fold_weights_gf32(cl, h_c_coord, h_B_coord,
                                                   &lambda_out[a * total_groups + g_off])) {
                        assert(false && "s_g(h) == 0 in compute_superblock_run_weights_gf32");
                        return false;
                    }
                    g_off += sub_groups;
                }
            }
            assert(g_off == total_groups);
        }
        return true;
    }

    // Prepare a ChunkFoldDesc for a contiguous super-block run `pieces[0 .. piece_cnt - 1]`.
    // Returns false iff any fold weight fails (P1-1: caller aborts fold and invalidates bank).
    [[nodiscard]] bool prepare_superblock_fold_desc(uint8_t* const* src_planes,
                                                    uint32_t src_row,
                                                    const FoldPiece* pieces,
                                                    uint32_t piece_cnt,
                                                    uint32_t total_groups,
                                                    const CosetBank& dst_bank,
                                                    uint32_t first_a,
                                                    uint32_t m_cnt,
                                                    const KernelTable& kt,
                                                    ChunkFoldDesc* desc) const noexcept {
        assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
        assert(piece_cnt >= 1u && total_groups >= 1u && total_groups <= kStreamCosetSize);

        const uint64_t run_base = pieces[0].base;
        desc->src_planes = src_planes;
        desc->src_row = src_row;
        desc->num_groups = static_cast<uint16_t>(total_groups);
        desc->log_size = pieces[0].log_size;
        desc->ifft_cur_log = 0u;
        desc->raw_leaf_mask = 0u;
        desc->shift8 = chunk_shift8(run_base);
        desc->run_base_u0 = static_cast<uint8_t>(chunk_block_offset(run_base) >> kStreamCosetLogSize);

        uint32_t g_off = 0u;
        for (uint32_t p = 0u; p < piece_cnt; ++p) {
            const uint32_t p_groups = static_cast<uint32_t>(pieces[p].size) >> kStreamCosetLogSize;
            if (pieces[p].ifft_valid == 0u) {
                if (pieces[p].target_cur_log == kStreamCosetLogSize) {
                    desc->ifft_cur_log = static_cast<uint8_t>(kStreamCosetLogSize);
                    for (uint32_t k = 0u; k < p_groups; ++k) {
                        desc->raw_leaf_mask = static_cast<uint16_t>(
                            desc->raw_leaf_mask | static_cast<uint16_t>(uint32_t{1u} << (g_off + k)));
                    }
                } else {
                    // Single raw >16 chunk transformed at full log_size (4T path).
                    assert(piece_cnt == 1u);
                    desc->ifft_cur_log = pieces[p].target_cur_log;
                    desc->log_size = pieces[p].log_size;
                }
            }
            g_off += p_groups;
        }
        assert(g_off == total_groups);

        if (cfg.parity_field == StreamParityField::GF16) {
            uint16_t h16[kMaxBankCosets];
            // Explicitly begin union array member lifetime per C++20 [class.union].
            desc->lambda.gf16[0] = 0u;
            if (!compute_superblock_run_weights_gf16(pieces, piece_cnt, total_groups,
                                                     dst_bank, first_a, m_cnt, kt,
                                                     h16, desc->lambda.gf16)) {
                return false;
            }
            for (uint32_t a = 0u; a < m_cnt; ++a) {
                desc->h_val[a] = h16[a];
            }
        } else {
            // Explicitly begin union array member lifetime per C++20 [class.union].
            desc->lambda.gf32[0] = 0u;
            if (!compute_superblock_run_weights_gf32(pieces, piece_cnt, total_groups,
                                                     dst_bank, first_a, m_cnt, kt,
                                                     desc->h_val, desc->lambda.gf32)) {
                return false;
            }
        }
        return true;
    }

    // Contiguous super-row register-accumulated multi-anchor super-block fold (MTU / S <= 1536 B):
    // Runs ONE kt.matmul_gf{16,32}(m_cnt x total_groups) + m_cnt x fft_gf{16,32}(16) + m_cnt x xor_buf
    // across an entire contiguous run of chunks inside ONE super-block [B, B + eff_max_chunk).
    // Returns false iff any weight fails BEFORE mutating src_planes or dst_bank (P1-1).
    [[nodiscard]] bool fold_superblock_run_contiguous(uint8_t* const* src_planes,
                                                      uint32_t src_row,
                                                      const FoldPiece* pieces,
                                                      uint32_t piece_cnt,
                                                      uint32_t total_groups,
                                                      CosetBank& dst_bank,
                                                      uint32_t first_a,
                                                      uint32_t m_cnt,
                                                      uint8_t* const fold_scratch[4],
                                                      const KernelTable& kt,
                                                      bool overwrite) const noexcept {
        assert(active_bytes == plane_stride);
        assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
        assert(piece_cnt >= 1u && total_groups >= 1u && total_groups <= kStreamCosetSize);

        const size_t block_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
        const size_t src_row_off = static_cast<size_t>(src_row) * plane_stride;

        // P1-1 Step 1: Compute and validate ALL weights BEFORE transforming any chunk or writing bank!
        uint16_t h16[kMaxBankCosets];
        uint16_t mat16[kMaxBankCosets * kStreamCosetSize];
        uint32_t h32[kMaxBankCosets];
        uint32_t mat32[kMaxBankCosets * kStreamCosetSize];

        if (cfg.parity_field == StreamParityField::GF16) {
            if (!compute_superblock_run_weights_gf16(pieces, piece_cnt, total_groups,
                                                     dst_bank, first_a, m_cnt, kt, h16, mat16)) {
                return false;
            }
        } else {
            if (!compute_superblock_run_weights_gf32(pieces, piece_cnt, total_groups,
                                                     dst_bank, first_a, m_cnt, kt, h32, mat32)) {
                return false;
            }
        }

        // Step 2: Transform any raw pieces inside this run in-place.
        uint32_t row_off = 0u;
        for (uint32_t p = 0u; p < piece_cnt; ++p) {
            if (pieces[p].ifft_valid == 0u) {
                if (pieces[p].target_cur_log == kStreamCosetLogSize &&
                    pieces[p].log_size > kStreamCosetLogSize) {
                    transform_planes_curlog4_slab(src_planes, src_row + row_off,
                                                  pieces[p].base, pieces[p].size, kt,
                                                  0u, active_bytes);
                } else {
                    transform_planes_ifft_slab(src_planes, src_row + row_off,
                                               pieces[p].log_size, chunk_shift8(pieces[p].base), kt,
                                               0u, active_bytes);
                }
            }
            row_off += pieces[p].size;
        }
        assert(row_off == (total_groups << kStreamCosetLogSize));

        // Step 3: ONE fused multi-group fold + ONE m_cnt x fft(16) + ONE m_cnt x xor_buf!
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
            if (m_cnt == 1u) {
                const uint8_t* d0 = src_planes[0] + src_row_off;
                const uint8_t* d1 = src_planes[1] + src_row_off;
                kt.scale_gf16(dst_p0[0], dst_p1[0], d0, d1, mat16[0], block_bytes);
                for (uint32_t t = 1u; t < total_groups; ++t) {
                    const size_t t_off = static_cast<size_t>(t) * block_bytes;
                    kt.mul_add_gf16(dst_p0[0], dst_p1[0], d0 + t_off, d1 + t_off, mat16[t], block_bytes);
                }
            } else {
                const uint8_t* src_p0[kStreamCosetSize];
                const uint8_t* src_p1[kStreamCosetSize];
                for (uint32_t t = 0u; t < total_groups; ++t) {
                    const size_t t_off = src_row_off + static_cast<size_t>(t) * block_bytes;
                    src_p0[t] = src_planes[0] + t_off;
                    src_p1[t] = src_planes[1] + t_off;
                }
                const PlaneRows dst_rows = make_plane_rows2(dst_p0, dst_p1);
                const ConstPlaneRows src_rows = make_const_plane_rows2(src_p0, src_p1);
                kt.matmul_gf16(dst_rows, m_cnt, src_rows, total_groups, mat16,
                               0u, block_bytes, /*accumulate=*/false);
            }

            for (uint32_t a = 0u; a < m_cnt; ++a) {
                const PlaneSlab slab = make_slab2(dst_p0[a], dst_p1[a], plane_stride);
                kt.fft_gf16(slab, kStreamCosetLogSize, /*shift=*/h16[a], 0u, plane_stride);
                if (!overwrite) {
                    kt.xor_buf(dst_bank.planes[first_a + a][0], dst_p0[a], block_bytes);
                    kt.xor_buf(dst_bank.planes[first_a + a][1], dst_p1[a], block_bytes);
                }
            }
        } else {
            if (m_cnt == 1u) {
                uint8_t* dp[4] = {dst_p0[0], dst_p1[0], dst_p2[0], dst_p3[0]};
                const uint8_t* d_base[4] = {
                    src_planes[0] + src_row_off,
                    src_planes[1] + src_row_off,
                    src_planes[2] + src_row_off,
                    src_planes[3] + src_row_off,
                };
                kt.scale_gf32(dp, d_base, mat32[0], block_bytes);
                for (uint32_t t = 1u; t < total_groups; ++t) {
                    const size_t t_off = static_cast<size_t>(t) * block_bytes;
                    const uint8_t* sp[4] = {
                        d_base[0] + t_off, d_base[1] + t_off,
                        d_base[2] + t_off, d_base[3] + t_off,
                    };
                    kt.mul_add_gf32(dp, sp, mat32[t], block_bytes);
                }
            } else {
                const uint8_t* src_p0[kStreamCosetSize];
                const uint8_t* src_p1[kStreamCosetSize];
                const uint8_t* src_p2[kStreamCosetSize];
                const uint8_t* src_p3[kStreamCosetSize];
                for (uint32_t t = 0u; t < total_groups; ++t) {
                    const size_t t_off = src_row_off + static_cast<size_t>(t) * block_bytes;
                    src_p0[t] = src_planes[0] + t_off;
                    src_p1[t] = src_planes[1] + t_off;
                    src_p2[t] = src_planes[2] + t_off;
                    src_p3[t] = src_planes[3] + t_off;
                }
                const PlaneRows dst_rows = make_plane_rows4(dst_p0, dst_p1, dst_p2, dst_p3);
                const ConstPlaneRows src_rows = make_const_plane_rows4(src_p0, src_p1, src_p2, src_p3);
                kt.matmul_gf32(dst_rows, m_cnt, src_rows, total_groups, mat32,
                               0u, block_bytes, /*accumulate=*/false);
            }

            for (uint32_t a = 0u; a < m_cnt; ++a) {
                const PlaneSlab slab = make_slab4(dst_p0[a], dst_p1[a], dst_p2[a], dst_p3[a], plane_stride);
                kt.fft_gf32(slab, kStreamCosetLogSize, /*shift=*/h32[a], 0u, plane_stride);
                if (!overwrite) {
                    kt.xor_buf(dst_bank.planes[first_a + a][0], dst_p0[a], block_bytes);
                    kt.xor_buf(dst_bank.planes[first_a + a][1], dst_p1[a], block_bytes);
                    kt.xor_buf(dst_bank.planes[first_a + a][2], dst_p2[a], block_bytes);
                    kt.xor_buf(dst_bank.planes[first_a + a][3], dst_p3[a], block_bytes);
                }
            }
        }
        return true;
    }

    // Compact L1d-pinned multi-anchor fold on a single column slab [sb, sb + len),
    // consuming hoisted validated ChunkFoldDesc (zero weight recomputation per slab, no payload stack buffers).
    void fold_desc_compact_slab(const ChunkFoldDesc& desc,
                                CosetBank& dst_bank,
                                uint32_t first_a,
                                uint32_t m_cnt,
                                uint8_t* const local_base[4],
                                const KernelTable& kt,
                                size_t sb,
                                size_t len,
                                bool overwrite) const noexcept {
        assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
        assert(len > 0u);

        const size_t local_stride = len;
        const size_t anchor_local_bytes = static_cast<size_t>(kStreamCosetSize) * local_stride;
        const size_t src_row_stride = plane_stride;
        const uint8_t* d_base[4] = {
            desc.src_planes[0] + static_cast<size_t>(desc.src_row) * plane_stride + sb,
            desc.src_planes[1] + static_cast<size_t>(desc.src_row) * plane_stride + sb,
            (plane_count > 2u) ? (desc.src_planes[2] + static_cast<size_t>(desc.src_row) * plane_stride + sb) : nullptr,
            (plane_count > 3u) ? (desc.src_planes[3] + static_cast<size_t>(desc.src_row) * plane_stride + sb) : nullptr,
        };

        if (desc.ifft_cur_log == kStreamCosetLogSize) {
            const uint32_t mask = desc.raw_leaf_mask;
            for (uint32_t k = 0u; k < desc.num_groups; ++k) {
                if ((mask & (uint32_t{1u} << k)) != 0u) {
                    const uint8_t leaf_shift = omega8(
                        static_cast<uint8_t>((static_cast<uint32_t>(desc.run_base_u0) + k) << kStreamCosetLogSize));
                    transform_planes_ifft_slab(desc.src_planes,
                                               desc.src_row + (k << kStreamCosetLogSize),
                                               static_cast<uint8_t>(kStreamCosetLogSize),
                                               leaf_shift, kt, sb, sb + len);
                }
            }
        } else if (desc.ifft_cur_log > kStreamCosetLogSize) {
            transform_planes_ifft_slab(desc.src_planes, desc.src_row, desc.log_size, desc.shift8,
                                       kt, sb, sb + len);
        }

        const size_t group_stride = static_cast<size_t>(kStreamCosetSize) * src_row_stride;
        const uint32_t num_groups = desc.num_groups;
        const bool use_compact_matmul =
            (m_cnt >= 2u) && (num_groups >= 2u) &&
            (kt.isa == IsaLevel::Avx512Gfni || kt.isa == IsaLevel::Avx2Gfni ||
             kt.isa == IsaLevel::Neon);

        if (cfg.parity_field == StreamParityField::GF16) {
            const uint8_t* d0 = d_base[0];
            const uint8_t* d1 = d_base[1];

            if (use_compact_matmul) {
                // C1-B (GFNI M>=2, k>=2): j-outer pins local[0..m-1][j] (<= 64 KiB) in L1/L2 while
                // DTLB-bounded batches (<= 8 leaves = 16 source planes + <= 8 dst planes <= 64 L1 DTLB)
                // share source loads across all m_cnt anchors via W3-F 4-anchor matmul!
                constexpr uint32_t kGrpBatch = 8u;
                const uint8_t* src_p0[kGrpBatch];
                const uint8_t* src_p1[kGrpBatch];
                uint8_t* dst_p0[kMaxBankCosets];
                uint8_t* dst_p1[kMaxBankCosets];
                uint16_t sub_mat[2][kMaxBankCosets * kGrpBatch];
                const uint32_t num_batches = (num_groups + kGrpBatch - 1u) / kGrpBatch;
                for (uint32_t bi = 0u; bi < num_batches; ++bi) {
                    const uint32_t t0 = bi * kGrpBatch;
                    const uint32_t tn = (num_groups - t0 < kGrpBatch) ? (num_groups - t0) : kGrpBatch;
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        for (uint32_t k = 0u; k < tn; ++k) {
                            sub_mat[bi][a * tn + k] = desc.lambda.gf16[a * num_groups + t0 + k];
                        }
                    }
                }
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t j_src = static_cast<size_t>(j) * src_row_stride;
                    const size_t j_loc = static_cast<size_t>(j) * local_stride;
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + j_loc;
                        dst_p0[a] = local_base[0] + a_off;
                        dst_p1[a] = local_base[1] + a_off;
                    }
                    const PlaneRows dst_rows = make_plane_rows2(dst_p0, dst_p1);
                    for (uint32_t bi = 0u; bi < num_batches; ++bi) {
                        const uint32_t t0 = bi * kGrpBatch;
                        const uint32_t tn = (num_groups - t0 < kGrpBatch) ? (num_groups - t0) : kGrpBatch;
                        for (uint32_t k = 0u; k < tn; ++k) {
                            const size_t s_off = static_cast<size_t>(t0 + k) * group_stride + j_src;
                            src_p0[k] = d0 + s_off;
                            src_p1[k] = d1 + s_off;
                        }
                        const ConstPlaneRows src_rows = make_const_plane_rows2(src_p0, src_p1);
                        kt.matmul_gf16(dst_rows, m_cnt, src_rows, tn, sub_mat[bi], 0u, len, bi > 0u);
                    }
                }
            } else {
                // C1-B (M=1 / k=1 / non-GFNI): j-outer keeps local[0..m-1][j] (8..32 KiB) 100% L1D-hot
                // across all t=0..num_groups-1 using hoisted-table scale_gf16 / mul_add_gf16!
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t j_src = static_cast<size_t>(j) * src_row_stride;
                    const size_t l_off = static_cast<size_t>(j) * local_stride;
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + l_off;
                        kt.scale_gf16(local_base[0] + a_off, local_base[1] + a_off,
                                      d0 + j_src, d1 + j_src,
                                      desc.lambda.gf16[a * num_groups], len);
                    }
                    for (uint32_t t = 1u; t < num_groups; ++t) {
                        const size_t s_off = static_cast<size_t>(t) * group_stride + j_src;
                        for (uint32_t a = 0u; a < m_cnt; ++a) {
                            const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + l_off;
                            kt.mul_add_gf16(local_base[0] + a_off, local_base[1] + a_off,
                                            d0 + s_off, d1 + s_off,
                                            desc.lambda.gf16[a * num_groups + t], len);
                        }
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

            if (use_compact_matmul) {
                // C1-B (GFNI M>=2, k>=2 GF32): j-outer pins local[0..m-1][j] (<= 64 KiB) in L1/L2 while
                // DTLB-bounded batches (<= 4 leaves = 16 source planes + <= 16 dst planes <= 64 L1 DTLB)
                // share source loads across all m_cnt anchors!
                constexpr uint32_t kGrpBatch = 4u;
                const uint8_t* src_p0[kGrpBatch];
                const uint8_t* src_p1[kGrpBatch];
                const uint8_t* src_p2[kGrpBatch];
                const uint8_t* src_p3[kGrpBatch];
                uint8_t* dst_p0[kMaxBankCosets];
                uint8_t* dst_p1[kMaxBankCosets];
                uint8_t* dst_p2[kMaxBankCosets];
                uint8_t* dst_p3[kMaxBankCosets];
                uint32_t sub_mat[4][kMaxBankCosets * kGrpBatch];
                const uint32_t num_batches = (num_groups + kGrpBatch - 1u) / kGrpBatch;
                for (uint32_t bi = 0u; bi < num_batches; ++bi) {
                    const uint32_t t0 = bi * kGrpBatch;
                    const uint32_t tn = (num_groups - t0 < kGrpBatch) ? (num_groups - t0) : kGrpBatch;
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        for (uint32_t k = 0u; k < tn; ++k) {
                            sub_mat[bi][a * tn + k] = desc.lambda.gf32[a * num_groups + t0 + k];
                        }
                    }
                }
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t j_src = static_cast<size_t>(j) * src_row_stride;
                    const size_t j_loc = static_cast<size_t>(j) * local_stride;
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + j_loc;
                        dst_p0[a] = local_base[0] + a_off;
                        dst_p1[a] = local_base[1] + a_off;
                        dst_p2[a] = local_base[2] + a_off;
                        dst_p3[a] = local_base[3] + a_off;
                    }
                    const PlaneRows dst_rows = make_plane_rows4(dst_p0, dst_p1, dst_p2, dst_p3);
                    for (uint32_t bi = 0u; bi < num_batches; ++bi) {
                        const uint32_t t0 = bi * kGrpBatch;
                        const uint32_t tn = (num_groups - t0 < kGrpBatch) ? (num_groups - t0) : kGrpBatch;
                        for (uint32_t k = 0u; k < tn; ++k) {
                            const size_t s_off = static_cast<size_t>(t0 + k) * group_stride + j_src;
                            src_p0[k] = d0 + s_off;
                            src_p1[k] = d1 + s_off;
                            src_p2[k] = d2 + s_off;
                            src_p3[k] = d3 + s_off;
                        }
                        const ConstPlaneRows src_rows = make_const_plane_rows4(src_p0, src_p1, src_p2, src_p3);
                        kt.matmul_gf32(dst_rows, m_cnt, src_rows, tn, sub_mat[bi], 0u, len, bi > 0u);
                    }
                }
            } else {
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t j_src = static_cast<size_t>(j) * src_row_stride;
                    const size_t l_off = static_cast<size_t>(j) * local_stride;
                    const uint8_t* sp0[4] = {d0 + j_src, d1 + j_src, d2 + j_src, d3 + j_src};
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + l_off;
                        uint8_t* dp[4] = {
                            local_base[0] + a_off, local_base[1] + a_off,
                            local_base[2] + a_off, local_base[3] + a_off,
                        };
                        kt.scale_gf32(dp, sp0, desc.lambda.gf32[a * num_groups], len);
                    }
                    for (uint32_t t = 1u; t < num_groups; ++t) {
                        const size_t s_off = static_cast<size_t>(t) * group_stride + j_src;
                        const uint8_t* sp[4] = {d0 + s_off, d1 + s_off, d2 + s_off, d3 + s_off};
                        for (uint32_t a = 0u; a < m_cnt; ++a) {
                            const size_t a_off = static_cast<size_t>(a) * anchor_local_bytes + l_off;
                            uint8_t* dp[4] = {
                                local_base[0] + a_off, local_base[1] + a_off,
                                local_base[2] + a_off, local_base[3] + a_off,
                            };
                            kt.mul_add_gf32(dp, sp, desc.lambda.gf32[a * num_groups + t], len);
                        }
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
        uint8_t* local_base[4] = {
            fold_scratch[0] + worker_off,
            fold_scratch[1] + worker_off,
            (plane_count > 2u) ? (fold_scratch[2] + worker_off) : nullptr,
            (plane_count > 3u) ? (fold_scratch[3] + worker_off) : nullptr,
        };

        for (size_t sb = b_begin; sb < b_end; sb += slab_step) {
            const size_t rem = b_end - sb;
            const size_t len = (rem < slab_step) ? rem : slab_step;
            for (uint32_t i = 0u; i < desc_count; ++i) {
                fold_desc_compact_slab(descs[i], dst_bank, first_a, m_cnt, local_base, kt,
                                       sb, len, overwrite_first && (i == 0u));
            }
        }
    }

    // Fold ONE contiguous super-block run `pieces[0 .. piece_cnt - 1]` (all inside one
    // eff_max_chunk-aligned super-block, contiguous in `src_planes` at `src_row`) into dst_bank.
    // Returns false iff any fold weight fails BEFORE mutating src_planes or dst_bank (P1-1).
    [[nodiscard]] bool fold_pieces_run_into_bank(uint8_t* const* src_planes,
                                                 uint32_t src_row,
                                                 const FoldPiece* pieces,
                                                 uint32_t piece_cnt,
                                                 uint32_t total_groups,
                                                 CosetBank& dst_bank,
                                                 uint32_t first_a,
                                                 uint32_t m_cnt,
                                                 uint8_t* const fold_scratch[4],
                                                 ChunkFoldDesc* desc_buf,
                                                 const KernelTable& kt,
                                                 const ParallelForFn& parallel_for,
                                                 bool overwrite) const noexcept {
        assert(m_cnt >= 1u && m_cnt <= kMaxBankCosets);
        assert(piece_cnt >= 1u && total_groups >= 1u && total_groups <= kStreamCosetSize);

        if (use_contiguous_fold_fastpath(0u, active_bytes)) {
            return fold_superblock_run_contiguous(src_planes, src_row, pieces, piece_cnt, total_groups,
                                                  dst_bank, first_a, m_cnt, fold_scratch, kt, overwrite);
        }

        assert(desc_buf != nullptr);
        if (!prepare_superblock_fold_desc(src_planes, src_row, pieces, piece_cnt, total_groups,
                                          dst_bank, first_a, m_cnt, kt, desc_buf)) {
            return false;
        }

        const uint64_t work_rows =
            (static_cast<uint64_t>(total_groups) << kStreamCosetLogSize) * static_cast<uint64_t>(m_cnt);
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
                                               fold_scratch, kt, b_begin, b_end, overwrite);
                }
            });
        } else {
            fold_desc_batch_slab_range(desc_buf, 1u, dst_bank, first_a, m_cnt,
                                       fold_scratch, kt, 0u, active_bytes, overwrite);
        }
        return true;
    }

    // Collect the maximal contiguous chunk run starting at `idx_start` (strictly < `idx_limit`)
    // that lies within ONE eff_max_chunk-aligned super-block AND satisfies ChunkFoldDesc's raw-IFFT
    // invariant (on 4T, any raw chunk with log_size > 4 runs in its own single-piece descriptor).
    uint32_t collect_chunk_superblock_run(uint32_t idx_start,
                                          uint32_t idx_limit,
                                          bool use_zm_curlog4,
                                          FoldPiece* out_pieces,
                                          uint32_t* out_total_groups) const noexcept {
        assert(idx_start < idx_limit && idx_limit <= chunk_count);
        const uint64_t blk_mask = ~static_cast<uint64_t>(fold_block_size() - 1u);
        const uint64_t blk = chunk_at(idx_start).base & blk_mask;
        uint32_t p_cnt = 0u;
        uint32_t groups = 0u;

        for (uint32_t i = idx_start; i < idx_limit; ++i) {
            const ChunkMeta& c = chunk_at(i);
            if ((c.base & blk_mask) != blk) {
                break;
            }
            const uint8_t iv = static_cast<uint8_t>(c.is_ifft_valid() ? 1u : 0u);
            const uint8_t target_cl =
                c.is_ifft_valid()
                    ? c.cur_log
                    : (use_zm_curlog4 ? static_cast<uint8_t>(kStreamCosetLogSize) : c.log_size);
            const bool is_raw_big = (!c.is_ifft_valid() && target_cl > kStreamCosetLogSize);
            if (is_raw_big && p_cnt > 0u) {
                break;
            }
            out_pieces[p_cnt++] = FoldPiece{c.base, c.size, c.log_size, iv, c.cur_log, target_cl};
            groups += static_cast<uint32_t>(c.size) >> kStreamCosetLogSize;
            if (is_raw_big) {
                break;
            }
        }
        assert(p_cnt >= 1u && groups >= 1u && groups <= kStreamCosetSize);
        *out_total_groups = groups;
        return p_cnt;
    }

    // Fold a contiguous range of chunks [idx_lo, idx_hi) into dst_bank using W3-E super-block fusion.
    // Updates chunk ifft_valid / cur_log strictly AFTER each run's transform succeeds (P1-1).
    [[nodiscard]] bool fold_chunk_range_into_bank(uint32_t idx_lo,
                                                  uint32_t idx_hi,
                                                  CosetBank& dst_bank,
                                                  uint32_t first_a,
                                                  uint32_t m_cnt,
                                                  uint8_t* const fold_scratch[4],
                                                  ChunkFoldDesc* desc_buf,
                                                  const KernelTable& kt,
                                                  const ParallelForFn& parallel_for,
                                                  bool overwrite_first) noexcept {
        assert(idx_lo <= idx_hi && idx_hi <= chunk_count);
        const bool use_zm_curlog4 = !parallel_for.enabled();
        bool ow = overwrite_first;
        uint32_t i = idx_lo;
        while (i < idx_hi) {
            FoldPiece pieces[kStreamCosetSize]{};
            uint32_t total_groups = 0u;
            const uint32_t p_cnt =
                collect_chunk_superblock_run(i, idx_hi, use_zm_curlog4, pieces, &total_groups);
            const uint32_t slot = static_cast<uint32_t>(pieces[0].base & ring_mask);
            assert(slot + (total_groups << kStreamCosetLogSize) <= ring_cap);
            if (!fold_pieces_run_into_bank(ring_planes, slot, pieces, p_cnt, total_groups,
                                           dst_bank, first_a, m_cnt, fold_scratch, desc_buf,
                                           kt, parallel_for, ow)) {
                return false;
            }
            // P1-1: publish cur_log strictly AFTER fold_pieces_run_into_bank succeeds!
            for (uint32_t k = 0u; k < p_cnt; ++k) {
                chunk_at(i + k).cur_log = pieces[k].target_cur_log;
            }
            ow = false;
            i += p_cnt;
        }
        return true;
    }

    // R2-2A: Fold any 16-aligned sequence sub-range [run_lo, run_hi) lying inside ONE
    // fold_block_size()-aligned super-block into dst_bank. Supports slicing already-transformed
    // cur_log == 4 chunks cleanly without altering chunks[] metadata (preserving +0 B WS and
    // Flat256/DyadicRamp chunk counts!).
    [[nodiscard]] BankOpResult fold_subblock_seq_range_into_bank(uint64_t run_lo,
                                                                 uint64_t run_hi,
                                                                 CosetBank& dst_bank,
                                                                 uint32_t first_a,
                                                                 uint32_t m_cnt,
                                                                 uint8_t* const fold_scratch[4],
                                                                 ChunkFoldDesc* desc_buf,
                                                                 const KernelTable& kt,
                                                                 const ParallelForFn& parallel_for,
                                                                 bool overwrite_first) noexcept {
        assert(run_lo < run_hi);
        assert((run_lo & (kStreamMinChunkSize - 1u)) == 0u);
        assert((run_hi & (kStreamMinChunkSize - 1u)) == 0u);
        const uint64_t fbs_mask = ~static_cast<uint64_t>(fold_block_size() - 1u);
        assert((run_lo & fbs_mask) == ((run_hi - 1u) & fbs_mask));
        (void)fbs_mask;

        uint32_t idx = find_chunk_containing(run_lo);
        if (idx >= chunk_count) {
            dst_bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }

        const bool use_zm_curlog4 = !parallel_for.enabled();
        bool ow = overwrite_first;
        uint64_t cur = run_lo;

        while (cur < run_hi) {
            FoldPiece pieces[kStreamCosetSize]{};
            uint32_t chunk_idx[kStreamCosetSize];
            uint32_t p_cnt = 0u;
            uint32_t total_groups = 0u;
            const uint64_t seg_start = cur;

            while (cur < run_hi) {
                if (idx >= chunk_count) {
                    dst_bank.invalidate();
                    return BankOpResult::DriftInvalidated;
                }
                const ChunkMeta& c = chunk_at(idx);
                const uint64_t c_end = c.base + c.size;
                if (cur < c.base || cur >= c_end) {
                    dst_bank.invalidate();
                    return BankOpResult::DriftInvalidated;
                }
                const uint64_t seg_lo = cur;
                const uint64_t seg_hi = (c_end < run_hi) ? c_end : run_hi;
                const bool full_chunk = (seg_lo == c.base) && (seg_hi == c_end);

                if (!full_chunk) {
                    // Only cur_log == 4 transformed chunks are leaf-sliceable!
                    if (!c.is_ifft_valid() || c.cur_log != kStreamCosetLogSize) {
                        dst_bank.invalidate();
                        return BankOpResult::DriftInvalidated;
                    }
                    pieces[p_cnt] = FoldPiece{
                        seg_lo,
                        static_cast<uint16_t>(seg_hi - seg_lo),
                        static_cast<uint8_t>(kStreamCosetLogSize),
                        /*ifft_valid=*/1u,
                        static_cast<uint8_t>(kStreamCosetLogSize),
                        static_cast<uint8_t>(kStreamCosetLogSize),
                    };
                    chunk_idx[p_cnt] = chunk_count;  // Sentinel: cur_log already 4
                    ++p_cnt;
                } else {
                    const uint8_t iv = static_cast<uint8_t>(c.is_ifft_valid() ? 1u : 0u);
                    const uint8_t target_cl =
                        c.is_ifft_valid()
                            ? c.cur_log
                            : (use_zm_curlog4 ? static_cast<uint8_t>(kStreamCosetLogSize) : c.log_size);
                    const bool is_raw_big = (!c.is_ifft_valid() && target_cl > kStreamCosetLogSize);
                    if (is_raw_big && p_cnt > 0u) {
                        break;
                    }
                    pieces[p_cnt] = FoldPiece{c.base, c.size, c.log_size, iv, c.cur_log, target_cl};
                    chunk_idx[p_cnt] = idx;
                    ++p_cnt;
                    total_groups += static_cast<uint32_t>(seg_hi - seg_lo) >> kStreamCosetLogSize;
                    cur = seg_hi;
                    ++idx;
                    if (is_raw_big) {
                        break;
                    }
                    continue;
                }
                total_groups += static_cast<uint32_t>(seg_hi - seg_lo) >> kStreamCosetLogSize;
                cur = seg_hi;
                if (seg_hi == c_end) {
                    ++idx;
                }
            }

            const uint32_t slot = static_cast<uint32_t>(seg_start & ring_mask);
            assert(slot + (total_groups << kStreamCosetLogSize) <= ring_cap);
            if (!fold_pieces_run_into_bank(ring_planes, slot, pieces, p_cnt, total_groups,
                                           dst_bank, first_a, m_cnt, fold_scratch, desc_buf,
                                           kt, parallel_for, ow)) {
                dst_bank.invalidate();
                return BankOpResult::FoldError;
            }
            for (uint32_t k = 0u; k < p_cnt; ++k) {
                if (chunk_idx[k] < chunk_count) {
                    chunk_at(chunk_idx[k]).cur_log = pieces[k].target_cur_log;
                }
            }
            ow = false;
        }
        return BankOpResult::Ok;
    }

    // R2-2A: Zero-extra-FFT V_4 polynomial-domain partial super-block accumulator stored in
    // evict_planes[evict_row_cap - 16 .. evict_row_cap - 1] (+0 B workspace, +0 B CosetBank!).
    // Splitting a 256-row super-block across 2+ repair slots accumulates lambda_u * D_tilde_u
    // directly in polynomial domain and executes ONE fft_gf{16,32}(16) + ONE xor_buf on flush!
    [[nodiscard]] bool poly_acc_available() const noexcept {
        return !tiny_direct_cauchy &&
               !jumbo_slab_pacing_enabled() &&
               use_contiguous_fold_fastpath(0u, active_bytes) &&
               (bank_m == 1u) &&
               (cfg.window_size > 128u) &&
               (evict_row_cap >= 2u * kStreamCosetSize) &&
               (aux_buf.evict_planes[0] != nullptr);
    }

    [[nodiscard]] bool can_poly_acc_range(uint64_t run_lo, uint64_t run_hi) const noexcept {
        if (!poly_acc_available() || run_lo >= run_hi ||
            (run_lo & (kStreamMinChunkSize - 1u)) != 0u ||
            (run_hi & (kStreamMinChunkSize - 1u)) != 0u) {
            return false;
        }
        const uint64_t fbs_mask = ~static_cast<uint64_t>(fold_block_size() - 1u);
        if ((run_lo & fbs_mask) != ((run_hi - 1u) & fbs_mask)) {
            return false;
        }
        uint32_t idx = find_chunk_containing(run_lo);
        uint64_t cur = run_lo;
        while (cur < run_hi) {
            if (idx >= chunk_count) {
                return false;
            }
            const ChunkMeta& c = chunk_at(idx);
            const uint64_t c_end = c.base + c.size;
            if (cur < c.base || cur >= c_end) {
                return false;
            }
            if (c.is_ifft_valid() && c.cur_log != kStreamCosetLogSize) {
                return false;
            }
            const uint64_t seg_hi = (c_end < run_hi) ? c_end : run_hi;
            if ((cur != c.base || seg_hi != c_end) && !c.is_ifft_valid()) {
                return false;
            }
            cur = seg_hi;
            if (seg_hi == c_end) {
                ++idx;
            }
        }
        return true;
    }

    [[nodiscard]] BankOpResult accumulate_poly_range(uint64_t run_lo,
                                                     uint64_t run_hi,
                                                     CosetBank& dst_bank,
                                                     bool first_acc,
                                                     bool direct_into_bank,
                                                     const KernelTable& kt) noexcept {
        assert(poly_acc_available());
        assert(dst_bank.num_cosets == 1u && dst_bank.live_first == 0u);
        assert(run_lo < run_hi);
        assert((run_lo & (kStreamMinChunkSize - 1u)) == 0u);
        assert((run_hi & (kStreamMinChunkSize - 1u)) == 0u);
        assert(direct_into_bank || evict_rows_used <= evict_row_cap - kStreamCosetSize);

        const uint32_t total_groups = static_cast<uint32_t>((run_hi - run_lo) >> kStreamCosetLogSize);
        assert(total_groups >= 1u && total_groups <= kStreamCosetSize);
        const uint32_t slot = static_cast<uint32_t>(run_lo & ring_mask);
        assert(slot + (total_groups << kStreamCosetLogSize) <= ring_cap);

        uint32_t idx = find_chunk_containing(run_lo);
        FoldPiece pieces[kStreamCosetSize]{};
        uint32_t chunk_idx[kStreamCosetSize];
        uint32_t p_cnt = 0u;
        uint64_t cur = run_lo;
        while (cur < run_hi) {
            if (idx >= chunk_count) {
                dst_bank.invalidate();
                return BankOpResult::DriftInvalidated;
            }
            const ChunkMeta& c = chunk_at(idx);
            const uint64_t c_end = c.base + c.size;
            if (cur < c.base || cur >= c_end) {
                dst_bank.invalidate();
                return BankOpResult::DriftInvalidated;
            }
            const uint64_t seg_hi = (c_end < run_hi) ? c_end : run_hi;
            const bool full_chunk = (cur == c.base) && (seg_hi == c_end);
            if (!full_chunk) {
                if (!c.is_ifft_valid() || c.cur_log != kStreamCosetLogSize) {
                    dst_bank.invalidate();
                    return BankOpResult::DriftInvalidated;
                }
                pieces[p_cnt] = FoldPiece{
                    cur,
                    static_cast<uint16_t>(seg_hi - cur),
                    static_cast<uint8_t>(kStreamCosetLogSize),
                    /*ifft_valid=*/1u,
                    static_cast<uint8_t>(kStreamCosetLogSize),
                    static_cast<uint8_t>(kStreamCosetLogSize),
                };
                chunk_idx[p_cnt] = chunk_count;
                ++p_cnt;
            } else {
                if (c.is_ifft_valid() && c.cur_log != kStreamCosetLogSize) {
                    dst_bank.invalidate();
                    return BankOpResult::DriftInvalidated;
                }
                const uint8_t iv = static_cast<uint8_t>(c.is_ifft_valid() ? 1u : 0u);
                pieces[p_cnt] = FoldPiece{
                    c.base, c.size, c.log_size, iv, c.cur_log, static_cast<uint8_t>(kStreamCosetLogSize)};
                chunk_idx[p_cnt] = idx;
                ++p_cnt;
            }
            cur = seg_hi;
            if (seg_hi == c_end) {
                ++idx;
            }
        }

        // P1-1 Step 1: Compute and validate ALL weights BEFORE transforming any chunk or writing poly buffer!
        const uint32_t block_coord = chunk_block_coord(run_lo);
        const uint32_t u0 = chunk_block_offset(run_lo) >> kStreamCosetLogSize;
        uint16_t h16[1] = {0u};
        uint16_t mat16[kStreamCosetSize];
        uint32_t h32[1] = {0u};
        uint32_t mat32[kStreamCosetSize];
        if (cfg.parity_field == StreamParityField::GF16) {
            if (!fill_superblock_curlog4_weights_gf16(block_coord, u0, total_groups,
                                                      dst_bank, 0u, 1u, kt, h16, mat16)) {
                dst_bank.invalidate();
                return BankOpResult::FoldError;
            }
        } else {
            if (!fill_superblock_curlog4_weights_gf32(block_coord, u0, total_groups,
                                                      dst_bank, 0u, 1u, kt, h32, mat32)) {
                dst_bank.invalidate();
                return BankOpResult::FoldError;
            }
        }

        // Step 2: Transform any raw pieces in-place and publish cur_log == 4 strictly after weights succeed!
        uint32_t row_off = 0u;
        for (uint32_t p = 0u; p < p_cnt; ++p) {
            if (pieces[p].ifft_valid == 0u) {
                if (pieces[p].log_size > kStreamCosetLogSize) {
                    transform_planes_curlog4_slab(ring_planes, slot + row_off,
                                                  pieces[p].base, pieces[p].size, kt,
                                                  0u, active_bytes);
                } else {
                    transform_planes_ifft_slab(ring_planes, slot + row_off,
                                               pieces[p].log_size, chunk_shift8(pieces[p].base), kt,
                                               0u, active_bytes);
                }
            }
            if (chunk_idx[p] < chunk_count) {
                chunk_at(chunk_idx[p]).cur_log = static_cast<uint8_t>(kStreamCosetLogSize);
            }
            row_off += pieces[p].size;
        }
        assert(row_off == (total_groups << kStreamCosetLogSize));

        // Step 3: Accumulate lambda_u * D_tilde_u directly into dst_bank.planes[0] (first block: 0 memcpy!)
        // or evict_planes[evict_row_cap - 16 ..] (subsequent blocks: 0 FFT, 0 XOR!).
        const size_t block_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
        const size_t src_row_off = static_cast<size_t>(slot) * plane_stride;
        const size_t poly_off = static_cast<size_t>(evict_row_cap - kStreamCosetSize) * plane_stride;

        if (cfg.parity_field == StreamParityField::GF16) {
            uint8_t* const pp0 = direct_into_bank ? dst_bank.planes[0][0] : (aux_buf.evict_planes[0] + poly_off);
            uint8_t* const pp1 = direct_into_bank ? dst_bank.planes[0][1] : (aux_buf.evict_planes[1] + poly_off);
            const uint8_t* const d0 = ring_planes[0] + src_row_off;
            const uint8_t* const d1 = ring_planes[1] + src_row_off;
            uint32_t t0 = 0u;
            if (first_acc) {
                kt.scale_gf16(pp0, pp1, d0, d1, mat16[0], block_bytes);
                t0 = 1u;
            }
            for (uint32_t t = t0; t < total_groups; ++t) {
                const size_t t_off = static_cast<size_t>(t) * block_bytes;
                kt.mul_add_gf16(pp0, pp1, d0 + t_off, d1 + t_off, mat16[t], block_bytes);
            }
        } else {
            uint8_t* pp[4] = {
                direct_into_bank ? dst_bank.planes[0][0] : (aux_buf.evict_planes[0] + poly_off),
                direct_into_bank ? dst_bank.planes[0][1] : (aux_buf.evict_planes[1] + poly_off),
                direct_into_bank ? dst_bank.planes[0][2] : (aux_buf.evict_planes[2] + poly_off),
                direct_into_bank ? dst_bank.planes[0][3] : (aux_buf.evict_planes[3] + poly_off),
            };
            const uint8_t* const d_base[4] = {
                ring_planes[0] + src_row_off,
                ring_planes[1] + src_row_off,
                ring_planes[2] + src_row_off,
                ring_planes[3] + src_row_off,
            };
            uint32_t t0 = 0u;
            if (first_acc) {
                kt.scale_gf32(pp, d_base, mat32[0], block_bytes);
                t0 = 1u;
            }
            for (uint32_t t = t0; t < total_groups; ++t) {
                const size_t t_off = static_cast<size_t>(t) * block_bytes;
                const uint8_t* sp[4] = {
                    d_base[0] + t_off, d_base[1] + t_off,
                    d_base[2] + t_off, d_base[3] + t_off,
                };
                kt.mul_add_gf32(pp, sp, mat32[t], block_bytes);
            }
        }
        return BankOpResult::Ok;
    }

    // Flush the live V_4 polynomial accumulator (in dst_bank.planes[0] when partial_overwrite==1,
    // else evict_planes[evict_row_cap - 16 ..]) into dst_bank via ONE fft_gf{16,32}(16) (+ ONE xor_buf).
    void flush_poly_partial_into_bank(CosetBank& dst_bank, const KernelTable& kt) noexcept {
        assert(dst_bank.has_poly_partial());
        assert(poly_acc_available());
        assert(dst_bank.num_cosets == 1u && dst_bank.live_first == 0u);
        const bool direct_in_bank = (dst_bank.partial_overwrite != 0u);
        assert(direct_in_bank || evict_rows_used <= evict_row_cap - kStreamCosetSize);

        const uint64_t p_lo = dst_bank.partial_lo();
        const uint64_t p_hi = dst_bank.partial_hi();
        const uint8_t pdir = dst_bank.partial_dir;
        const uint32_t block_coord = chunk_block_coord(p_lo);
        assert(chunk_block_coord(p_hi - 1u) == block_coord);

        const size_t block_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
        const size_t poly_off = static_cast<size_t>(evict_row_cap - kStreamCosetSize) * plane_stride;
        const uint32_t h_B_coord = dst_bank.anchor_coords[0] ^ block_coord;

        if (cfg.parity_field == StreamParityField::GF16) {
            uint8_t* const pp0 = direct_in_bank ? dst_bank.planes[0][0] : (aux_buf.evict_planes[0] + poly_off);
            uint8_t* const pp1 = direct_in_bank ? dst_bank.planes[0][1] : (aux_buf.evict_planes[1] + poly_off);
            const PlaneSlab slab = make_slab2(pp0, pp1, plane_stride);
            kt.fft_gf16(slab, kStreamCosetLogSize, omega16(static_cast<uint16_t>(h_B_coord)), 0u, plane_stride);
            if (!direct_in_bank) {
                if (dst_bank.has_written == 0u) {
                    std::memcpy(dst_bank.planes[0][0], pp0, block_bytes);
                    std::memcpy(dst_bank.planes[0][1], pp1, block_bytes);
                } else {
                    kt.xor_buf(dst_bank.planes[0][0], pp0, block_bytes);
                    kt.xor_buf(dst_bank.planes[0][1], pp1, block_bytes);
                }
            }
        } else {
            uint8_t* pp[4] = {
                direct_in_bank ? dst_bank.planes[0][0] : (aux_buf.evict_planes[0] + poly_off),
                direct_in_bank ? dst_bank.planes[0][1] : (aux_buf.evict_planes[1] + poly_off),
                direct_in_bank ? dst_bank.planes[0][2] : (aux_buf.evict_planes[2] + poly_off),
                direct_in_bank ? dst_bank.planes[0][3] : (aux_buf.evict_planes[3] + poly_off),
            };
            const PlaneSlab slab = make_slab4(pp[0], pp[1], pp[2], pp[3], plane_stride);
            kt.fft_gf32(slab, kStreamCosetLogSize, omega32(h_B_coord), 0u, plane_stride);
            if (!direct_in_bank) {
                if (dst_bank.has_written == 0u) {
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        std::memcpy(dst_bank.planes[0][q], pp[q], block_bytes);
                    }
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        kt.xor_buf(dst_bank.planes[0][q], pp[q], block_bytes);
                    }
                }
            }
        }
        dst_bank.has_written = 1u;
        if (pdir == 3u) {
            dst_bank.cov_lo = p_lo;
        } else {
            dst_bank.cov_hi = p_hi;
        }
        dst_bank.clear_partial();
    }

    // Absorb any remaining same-super-block leaves into a live poly partial (when 1T & cur_log<=4)
    // and flush into dst_bank cleanly. Sets *out_advanced_hi = true when a right partial flushed.
    [[nodiscard]] BankOpResult complete_poly_partial_into_bank(CosetBank& dst_bank,
                                                               uint64_t c_lo,
                                                               uint64_t c_hi,
                                                               const KernelTable& kt,
                                                               const ParallelForFn& parallel_for,
                                                               bool* out_advanced_hi) noexcept {
        assert(dst_bank.has_poly_partial());
        const uint8_t pdir = dst_bank.partial_dir;
        const bool direct_in_bank = (dst_bank.partial_overwrite != 0u);
        const uint64_t fbs = fold_block_size();
        const uint64_t p_lo = dst_bank.partial_lo();
        const uint64_t p_hi = dst_bank.partial_hi();
        if (p_lo < c_lo || p_hi > c_hi) {
            dst_bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }
        if (!parallel_for.enabled()) {
            if (pdir == 3u) {
                const uint64_t blk_base = p_lo & ~(fbs - 1u);
                const uint64_t target_lo = (blk_base > c_lo) ? blk_base : c_lo;
                if (target_lo < p_lo && can_poly_acc_range(target_lo, p_lo)) {
                    const BankOpResult ar = accumulate_poly_range(
                        target_lo, p_lo, dst_bank, /*first_acc=*/false, direct_in_bank, kt);
                    if (ar != BankOpResult::Ok) {
                        return ar;
                    }
                    const uint32_t add_l = static_cast<uint32_t>((p_lo - target_lo) >> kStreamCosetLogSize);
                    dst_bank.partial_slabs_done = static_cast<uint8_t>(dst_bank.partial_slabs_done + add_l);
                }
            } else {
                const uint64_t blk_base = p_lo & ~(fbs - 1u);
                const uint64_t blk_avail = c_hi - blk_base;
                const uint64_t target_hi = (blk_avail >= fbs) ? (blk_base + fbs) : c_hi;
                if (p_hi < target_hi && can_poly_acc_range(p_hi, target_hi)) {
                    const BankOpResult ar = accumulate_poly_range(
                        p_hi, target_hi, dst_bank, /*first_acc=*/false, direct_in_bank, kt);
                    if (ar != BankOpResult::Ok) {
                        return ar;
                    }
                    const uint32_t add_l = static_cast<uint32_t>((target_hi - p_hi) >> kStreamCosetLogSize);
                    dst_bank.partial_slabs_done = static_cast<uint8_t>(dst_bank.partial_slabs_done + add_l);
                }
            }
        }
        flush_poly_partial_into_bank(dst_bank, kt);
        if (pdir == 4u && out_advanced_hi != nullptr) {
            *out_advanced_hi = true;
        }
        return BankOpResult::Ok;
    }

    // ---- Bank Lifecycle: Init, Full Rebuild, Lazy Sync & Deadline Pacing ----

    void init_bank_anchors(CosetBank& bank, uint64_t base_batch_id) const noexcept {
        assert(base_batch_id <= kMaxCosetBatchId);
        const uint64_t avail_batches = (kMaxCosetBatchId - base_batch_id) + 1u;
        const uint8_t m = (avail_batches < bank_m) ? static_cast<uint8_t>(avail_batches) : bank_m;
        bank.base_batch_id = base_batch_id;
        bank.num_cosets = m;
        bank.live_first = 0u;
        bank.clear_partial();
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
    // Returns false (invalidating bank) iff any fold weight fails (P1-1).
    [[nodiscard]] bool rebuild_bank_full(CosetBank& bank,
                                         uint64_t base_batch_id,
                                         uint8_t* const fold_scratch[4],
                                         ChunkFoldDesc* desc_buf,
                                         const KernelTable& kt,
                                         const ParallelForFn& parallel_for) noexcept {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
        ++rebuild_count;
#endif
        init_bank_anchors(bank, base_batch_id);
        const uint32_t m_cnt = bank.num_cosets;

        if (chunks_empty()) {
            zero_bank_planes(bank, 0u, m_cnt);
            bank.cov_lo = win_start;
            bank.cov_hi = win_start;
            bank.has_written = 1u;
            bank.state = BankState::Ready;
            return true;
        }

        coalesce_chunks_for_rebuild(kt, &parallel_for);
        const uint32_t num_chunks = chunk_count;

        if (use_contiguous_fold_fastpath(0u, active_bytes)) {
            if (!fold_chunk_range_into_bank(0u, num_chunks, bank, 0u, m_cnt,
                                            fold_scratch, desc_buf, kt, parallel_for,
                                            /*overwrite_first=*/true)) {
                bank.invalidate();
                return false;
            }
        } else {
            assert(desc_buf != nullptr);
            const bool use_zm_curlog4 = !parallel_for.enabled();
            const uint64_t work_rows = (committed_hi() - committed_lo()) * static_cast<uint64_t>(m_cnt);
            const size_t num_tasks = choose_slab_tasks(work_rows, plane_count, active_bytes, parallel_for);
            const size_t total_lines = active_bytes / kCacheLineBytes;
            const size_t q_lines = total_lines / num_tasks;
            const size_t r_lines = total_lines % num_tasks;
            auto task_byte_offset = [q_lines, r_lines](size_t t) noexcept -> size_t {
                const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
                return line * kCacheLineBytes;
            };

            // Group committed chunks into super-block descriptors in batches of <= desc_batch_cap (<= 64).
            uint32_t c_cur = 0u;
            bool first_batch = true;
            while (c_cur < num_chunks) {
                const uint32_t batch_chunk_lo = c_cur;
                uint32_t b_cnt = 0u;
                while (c_cur < num_chunks && b_cnt < desc_batch_cap) {
                    FoldPiece pieces[kStreamCosetSize]{};
                    uint32_t total_groups = 0u;
                    const uint32_t p_cnt =
                        collect_chunk_superblock_run(c_cur, num_chunks, use_zm_curlog4, pieces, &total_groups);
                    const uint32_t slot = static_cast<uint32_t>(pieces[0].base & ring_mask);
                    assert(slot + (total_groups << kStreamCosetLogSize) <= ring_cap);
                    if (!prepare_superblock_fold_desc(ring_planes, slot, pieces, p_cnt, total_groups,
                                                      bank, 0u, m_cnt, kt, &desc_buf[b_cnt])) {
                        bank.invalidate();
                        return false;
                    }
                    ++b_cnt;
                    c_cur += p_cnt;
                }
                const uint32_t batch_chunk_hi = c_cur;

                if (num_tasks >= 2u) {
                    parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                        const size_t b_begin = task_byte_offset(t_begin);
                        const size_t b_end = task_byte_offset(t_end);
                        if (b_begin < b_end) {
                            fold_desc_batch_slab_range(desc_buf, b_cnt, bank, 0u, m_cnt,
                                                       fold_scratch, kt,
                                                       b_begin, b_end, first_batch);
                        }
                    });
                } else {
                    fold_desc_batch_slab_range(desc_buf, b_cnt, bank, 0u, m_cnt,
                                               fold_scratch, kt,
                                               0u, active_bytes, first_batch);
                }
                // P1-1: publish cur_log strictly AFTER transforms execute!
                for (uint32_t ci = batch_chunk_lo; ci < batch_chunk_hi; ++ci) {
                    ChunkMeta& c = chunk_at(ci);
                    if (!c.is_ifft_valid()) {
                        c.cur_log = use_zm_curlog4 ? static_cast<uint8_t>(kStreamCosetLogSize) : c.log_size;
                    }
                }
                first_batch = false;
            }
        }

        bank.cov_lo = committed_lo();
        bank.cov_hi = committed_hi();
        bank.has_written = 1u;
        bank.state = BankState::Ready;
        return true;
    }

    // Apply retired evict_entries covering [bank.cov_lo, min(bank.cov_hi, c_lo)) to `bank`.
    // Fuses consecutive evict_entries sharing one super-block & contiguous stash rows (W3-E).
    // Distinguishes recoverable stash/coverage drift (DriftInvalidated) from arithmetic
    // fold/weight failures (FoldError) which MUST propagate Status::InternalError (P1-2).
    [[nodiscard]] BankOpResult drain_evict_into_bank(CosetBank& bank,
                                                     uint64_t c_lo,
                                                     uint8_t* const fold_scratch[4],
                                                     ChunkFoldDesc* desc_buf,
                                                     const KernelTable& kt,
                                                     const ParallelForFn& parallel_for) noexcept {
        if (bank.state == BankState::Empty) {
            return BankOpResult::Ok;
        }
        if (bank.has_partial() && c_lo > bank.partial_lo()) {
            bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }
        if (bank.cov_lo >= c_lo) {
            return BankOpResult::Ok;
        }
        if (bank.cov_hi <= c_lo) {
            if (bank.state == BankState::Building) {
                const uint64_t c_hi = committed_hi();
                uint64_t start_pt = c_hi & ~static_cast<uint64_t>(eff_max_chunk - 1u);
                if (start_pt < c_lo) {
                    start_pt = c_hi;
                }
                bank.cov_lo = start_pt;
                bank.cov_hi = start_pt;
                bank.has_written = 0u;
                bank.clear_partial();
                return BankOpResult::Ok;
            }
            bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }

        const uint32_t first_a = bank.live_first;
        const uint32_t m_cnt = static_cast<uint32_t>(bank.num_cosets - first_a);
        assert(m_cnt >= 1u);

        const bool use_zm_curlog4 = !parallel_for.enabled();
        const uint64_t blk_mask = ~static_cast<uint64_t>(fold_block_size() - 1u);
        uint64_t cur = bank.cov_lo;
        uint32_t i = 0u;
        while (i < evict_count && cur < c_lo) {
            if (evict_entries[i].base + evict_entries[i].size <= cur) {
                ++i;
                continue;
            }
            if (evict_entries[i].base != cur || evict_entries[i].base + evict_entries[i].size > c_lo) {
                bank.invalidate();
                return BankOpResult::DriftInvalidated;
            }
            // Collect maximal same-super-block contiguous run inside evict_planes!
            const uint32_t run_start_i = i;
            const uint64_t run_blk = evict_entries[i].base & blk_mask;
            const uint32_t run_stash_row = evict_entries[i].stash_row;
            FoldPiece pieces[kStreamCosetSize]{};
            uint32_t p_cnt = 0u;
            uint32_t total_groups = 0u;
            uint32_t expected_stash_row = run_stash_row;
            while (i < evict_count && cur < c_lo) {
                const EvictEntry& e = evict_entries[i];
                if (e.base != cur || e.base + e.size > c_lo ||
                    (e.base & blk_mask) != run_blk ||
                    e.stash_row != expected_stash_row) {
                    break;
                }
                const uint8_t target_cl =
                    (e.ifft_valid != 0u)
                        ? e.cur_log
                        : (use_zm_curlog4 ? static_cast<uint8_t>(kStreamCosetLogSize) : e.log_size);
                const bool is_raw_big = (e.ifft_valid == 0u && target_cl > kStreamCosetLogSize);
                if (is_raw_big && p_cnt > 0u) {
                    break;
                }
                pieces[p_cnt++] = FoldPiece{e.base, e.size, e.log_size, e.ifft_valid, e.cur_log, target_cl};
                total_groups += static_cast<uint32_t>(e.size) >> kStreamCosetLogSize;
                expected_stash_row += e.size;
                cur += e.size;
                ++i;
                if (is_raw_big) {
                    break;
                }
            }
            if (!fold_pieces_run_into_bank(aux_buf.evict_planes, run_stash_row,
                                           pieces, p_cnt, total_groups,
                                           bank, first_a, m_cnt, fold_scratch, desc_buf,
                                           kt, parallel_for, /*overwrite=*/false)) {
                bank.invalidate();
                return BankOpResult::FoldError;
            }
            for (uint32_t k = 0u; k < p_cnt; ++k) {
                EvictEntry& e = evict_entries[run_start_i + k];
                e.ifft_valid = 1u;
                e.cur_log = pieces[k].target_cur_log;
            }
        }
        if (cur != c_lo) {
            bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }
        bank.cov_lo = c_lo;
        return BankOpResult::Ok;
    }

    // C2: Jumbo-only partial-slab helpers (active strictly when compact_descs_needed && G == 256
    // and active_bytes yields 4..255 column slabs; saturates at 256u in size_t so 64-bit
    // active_bytes can never truncate/wrap into [4, 255]!).
    [[nodiscard]] uint32_t jumbo_total_slabs(uint32_t m_cosets) const noexcept {
        const size_t step = compact_slab_step(cfg.parity_field, m_cosets);
        const size_t ts = (active_bytes / step) + ((active_bytes % step) != 0u ? size_t{1u} : size_t{0u});
        return (ts > size_t{255u}) ? 256u : static_cast<uint32_t>(ts);
    }

    [[nodiscard]] bool jumbo_slab_pacing_enabled() const noexcept {
        const uint32_t ts = jumbo_total_slabs(bank_m);
        return compact_descs_needed &&
               (eff_max_chunk == kStreamMaxChunkSize) &&
               (ts >= 4u) && (ts <= 255u);
    }

    // Advance (or finish when max_slabs == 0u) an in-progress C2 partial-slab block on `bank`.
    // Preserves 100% read-only ring_planes (all leaves inside [p_lo, p_hi) must be cur_log == 4).
    [[nodiscard]] BankOpResult advance_partial_slab_block(CosetBank& bank,
                                                          uint32_t first_a,
                                                          uint32_t m_cnt,
                                                          uint32_t max_slabs,
                                                          uint8_t* const fold_scratch[4],
                                                          ChunkFoldDesc* desc_buf,
                                                          const KernelTable& kt,
                                                          const ParallelForFn& parallel_for) noexcept {
        assert(bank.state == BankState::Building);
        assert(bank.partial_dir == 1u || bank.partial_dir == 2u);
        assert(bank.partial_groups >= 1u && bank.partial_groups <= kStreamCosetSize);
        assert(compact_descs_needed && desc_buf != nullptr);

        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        const uint64_t p_lo = bank.partial_lo();
        const uint64_t p_hi = bank.partial_hi();
        const uint64_t blk_mask = ~static_cast<uint64_t>(eff_max_chunk - 1u);
        if (p_lo < c_lo || p_hi > c_hi || p_lo >= p_hi ||
            (p_lo & blk_mask) != ((p_hi - 1u) & blk_mask)) {
            bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }
        const uint32_t idx_lo = find_chunk_starting_at(p_lo);
        const uint32_t idx_last = find_chunk_ending_at(p_hi);
        if (idx_lo >= chunk_count || idx_last >= chunk_count || idx_lo > idx_last) {
            bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }

        FoldPiece pieces[kStreamCosetSize]{};
        uint32_t total_groups = 0u;
        const uint32_t p_cnt =
            collect_chunk_superblock_run(idx_lo, idx_last + 1u, /*use_zm_curlog4=*/true, pieces, &total_groups);
        if (p_cnt != (idx_last + 1u - idx_lo) || total_groups != bank.partial_groups) {
            bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }
        for (uint32_t p = 0u; p < p_cnt; ++p) {
            if (pieces[p].ifft_valid == 0u || pieces[p].cur_log != kStreamCosetLogSize) {
                bank.invalidate();
                return BankOpResult::DriftInvalidated;
            }
        }

        const uint32_t src_row = static_cast<uint32_t>(pieces[0].base & ring_mask);
        if (!prepare_superblock_fold_desc(ring_planes, src_row, pieces, p_cnt, total_groups,
                                          bank, first_a, m_cnt, kt, desc_buf)) {
            bank.invalidate();
            return BankOpResult::FoldError;
        }
        assert(desc_buf->ifft_cur_log == 0u && desc_buf->raw_leaf_mask == 0u);

        // Always index partial slabs using bank.num_cosets (the immutable coset count the cursor
        // was created with!) so finishing a Building bank with live_first > 0 never shifts slab offsets!
        // Compute and validate total_slabs strictly in size_t before narrowing to uint32_t/uint8_t.
        const size_t slab_step = compact_slab_step(cfg.parity_field, bank.num_cosets);
        const size_t total_slabs_sz =
            (active_bytes / slab_step) + ((active_bytes % slab_step) != 0u ? size_t{1u} : size_t{0u});
        if (total_slabs_sz < size_t{4u} || total_slabs_sz > size_t{255u}) {
            bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }
        const uint32_t total_slabs = static_cast<uint32_t>(total_slabs_sz);
        const uint32_t s_begin = bank.partial_slabs_done;
        if (s_begin >= total_slabs) {
            bank.invalidate();
            return BankOpResult::DriftInvalidated;
        }
        const uint32_t rem_slabs = total_slabs - s_begin;
        const uint32_t take_slabs =
            (max_slabs == 0u || max_slabs >= rem_slabs) ? rem_slabs : max_slabs;
        const uint32_t s_end = s_begin + take_slabs;

        const size_t b_begin = static_cast<size_t>(s_begin) * slab_step;
        const size_t b_end_raw = static_cast<size_t>(s_end) * slab_step;
        const size_t b_end = (b_end_raw < active_bytes) ? b_end_raw : active_bytes;
        const bool ovw = (bank.partial_overwrite != 0u);

        const size_t range_bytes = b_end - b_begin;
        const uint64_t work_rows =
            (static_cast<uint64_t>(total_groups) << kStreamCosetLogSize) * static_cast<uint64_t>(m_cnt);
        const size_t num_tasks = choose_slab_tasks(work_rows, plane_count, range_bytes, parallel_for);
        if (num_tasks >= 2u) {
            const size_t total_lines = range_bytes / kCacheLineBytes;
            const size_t q_lines = total_lines / num_tasks;
            const size_t r_lines = total_lines % num_tasks;
            auto task_byte_offset = [b_begin, q_lines, r_lines](size_t t) noexcept -> size_t {
                const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
                return b_begin + line * kCacheLineBytes;
            };
            parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                const size_t tb = task_byte_offset(t_begin);
                const size_t te = task_byte_offset(t_end);
                if (tb < te) {
                    fold_desc_batch_slab_range(desc_buf, 1u, bank, first_a, m_cnt,
                                               fold_scratch, kt, tb, te, ovw);
                }
            });
        } else {
            fold_desc_batch_slab_range(desc_buf, 1u, bank, first_a, m_cnt,
                                       fold_scratch, kt, b_begin, b_end, ovw);
        }

        if (s_end >= total_slabs) {
            if (bank.partial_dir == 1u) {
                bank.cov_lo = p_lo;
            } else {
                bank.cov_hi = p_hi;
            }
            bank.has_written = 1u;
            bank.clear_partial();
        } else {
            bank.partial_slabs_done = static_cast<uint8_t>(s_end);
        }
        return BankOpResult::Ok;
    }

    // Complete any remaining unfolded chunks of a Building bank synchronously using W3-E super-block runs.
    // Distinguishes recoverable coverage drift from arithmetic fold failures (P1-2).
    [[nodiscard]] BankOpResult finish_building_bank(CosetBank& bank,
                                                    uint8_t* const fold_scratch[4],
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
            const BankOpResult dr =
                drain_evict_into_bank(bank, c_lo, fold_scratch, desc_buf, kt, parallel_for);
            if (dr != BankOpResult::Ok) {
                return dr;
            }
            if (bank.state == BankState::Empty) {
                return BankOpResult::DriftInvalidated;
            }
        }

        // Complete any in-progress partial block (R2-2A poly or C2 jumbo slab) before remaining blocks.
        bool advanced_hi = false;
        if (bank.has_poly_partial()) {
            const BankOpResult pr = complete_poly_partial_into_bank(
                bank, c_lo, c_hi, kt, parallel_for, &advanced_hi);
            if (pr != BankOpResult::Ok) {
                return pr;
            }
        } else if (bank.has_slab_partial()) {
            const uint8_t pdir = bank.partial_dir;
            const BankOpResult pr = advance_partial_slab_block(
                bank, first_a, m_cnt, /*max_slabs=*/0u, fold_scratch, desc_buf, kt, parallel_for);
            if (pr != BankOpResult::Ok) {
                return pr;
            }
            if (pdir == 2u) {
                advanced_hi = true;
            }
        }

        // Fold remaining left super-blocks right-to-left down to c_lo.
        const uint64_t fbs = fold_block_size();
        const uint64_t old_cov_lo = bank.cov_lo;
        while (bank.cov_lo > c_lo) {
            const uint64_t blk_base = (bank.cov_lo - 1u) & ~(fbs - 1u);
            const uint64_t run_lo = (blk_base > c_lo) ? blk_base : c_lo;
            try_promote_ending_at(bank.cov_lo, run_lo, kt, &parallel_for);
            const bool overwrite = (bank.has_written == 0u);
            const BankOpResult fr = fold_subblock_seq_range_into_bank(
                run_lo, bank.cov_lo, bank, first_a, m_cnt,
                fold_scratch, desc_buf, kt, parallel_for, overwrite);
            if (fr != BankOpResult::Ok) {
                return fr;
            }
            bank.has_written = 1u;
            bank.cov_lo = run_lo;
        }

        // Fold remaining right super-blocks up to c_hi.
        const uint64_t old_cov_hi = bank.cov_hi;
        while (bank.cov_hi < c_hi) {
            const uint64_t blk_base = bank.cov_hi & ~(fbs - 1u);
            const uint64_t blk_avail = c_hi - blk_base;
            const uint64_t run_hi = (blk_avail >= fbs) ? (blk_base + fbs) : c_hi;
            const uint32_t idx_start = find_chunk_starting_at(bank.cov_hi);
            if (idx_start < chunk_count) {
                try_promote_at_start(idx_start, run_hi, kt, &parallel_for);
            }
            const bool overwrite = (bank.has_written == 0u);
            const BankOpResult fr = fold_subblock_seq_range_into_bank(
                bank.cov_hi, run_hi, bank, first_a, m_cnt,
                fold_scratch, desc_buf, kt, parallel_for, overwrite);
            if (fr != BankOpResult::Ok) {
                return fr;
            }
            bank.has_written = 1u;
            bank.cov_hi = run_hi;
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
        return BankOpResult::Ok;
    }

    // Retry O(1) zero-inversion chunk coalescing on the aligned eff_max_chunk block containing
    // `pos` once a bank coverage boundary advances past `pos`.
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

    // Flush all deferred aligned blocks in [deferred_promote_pos, committed_hi()) cleanly
    // without losing interior blocks across consecutive pf >= 128 deferrals.
    void flush_deferred_promotions(const KernelTable& kt,
                                   const ParallelForFn& parallel_for) noexcept {
        if (!deferred_promote_pending) {
            return;
        }
        const uint64_t start_pos = aux_pos.deferred_promote_pos;
        deferred_promote_pending = false;
        aux_pos.deferred_promote_pos = 0u;
        if (eff_max_chunk <= kStreamMinChunkSize || chunk_count < 2u) {
            return;
        }
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        uint64_t blk = start_pos & ~static_cast<uint64_t>(eff_max_chunk - 1u);
        if (blk < c_lo) {
            blk = c_lo & ~static_cast<uint64_t>(eff_max_chunk - 1u);
        }
        while (blk < c_hi) {
            promote_aligned_block_containing(blk, kt, parallel_for);
            if (c_hi - blk <= eff_max_chunk) {
                break;
            }
            blk += eff_max_chunk;
        }
    }

    // O(1) zero-inversion chunk coalescing near the right frontier after active_bank or next_bank
    // syncs past aligned eff_max_chunk blocks.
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

    // R2-2A: Stack-only descriptor for 1-emit deferred pending_front bank drain (W <= 128, +0 B Impl).
    struct DeferredFrontEmit {
        bool active = false;
        bool dead_in_pending = false;
        uint64_t base = 0u;
        uint32_t dead_rows = 0u;
    };

    // Reconstruct a deferred straddling transformed front chunk (`pending_front`) lazily
    // inside emit_repair_batch() (with ParallelForFn available!), push surviving dyadic
    // subchunks onto the front of `chunks`, and reconcile live banks for the retired prefix.
    //   - Branch A (W3-ZM, pf.cur_log == 4): 0 un-merge stages, 1 fused super-block retired fold,
    //     <= 1 straddling-leaf fft_gf8(4), plus 0-copy in-place s_front 16-row RAW reversion.
    //   - Branch B (W3-A+, pf.cur_log > 4): single-pass top-down bfly_r2_fwd_gf8 un-merge in ONE
    //     parallel_for dispatch, keeping >= 64 survivors transformed and reverting <= 32 survivors RAW.
    // Returns false iff an arithmetic fold failure occurred while syncing live banks (P1-2);
    // always leaves chunks[] / ring_planes[] / pending_front in a consistent state.
    [[nodiscard]] bool materialize_pending_front(uint16_t* out_pf_rows,
                                                 uint32_t* out_pf_work_rows,
                                                 bool allow_defer_front_emit,
                                                 uint64_t cur_rseq,
                                                 DeferredFrontEmit* out_deferred,
                                                 uint8_t* const fold_scratch[4],
                                                 ChunkFoldDesc* desc_buf,
                                                 const KernelTable& kt,
                                                 const ParallelForFn& parallel_for) noexcept {
        *out_pf_rows = 0u;
        *out_pf_work_rows = 0u;
        *out_deferred = DeferredFrontEmit{};
        if (!pending_front.active()) {
            return true;
        }
        const PendingFront pf = pending_front;
        const uint64_t pf_end = pf.base + pf.size;
        assert(win_start > pf.base && win_start < pf_end);
        assert(pf.cur_log >= kStreamCosetLogSize && pf.cur_log <= pf.log_size);

        const uint32_t pf_slot = static_cast<uint32_t>(pf.base & ring_mask);
        assert(pf_slot + pf.size <= ring_cap);
        const uint32_t surv_begin = static_cast<uint32_t>(win_start - pf.base);
        assert(pf.saved_rows <= surv_begin && surv_begin < pf.size);

        // 1. Dyadically split [pf.base, pf_end) at ret_end = min(align_up(win_start, 16), pf_end).
        const uint64_t aligned_lo =
            (win_start + (kStreamMinChunkSize - 1u)) & ~static_cast<uint64_t>(kStreamMinChunkSize - 1u);
        const uint64_t ret_end = (aligned_lo < pf_end) ? aligned_lo : pf_end;
        const uint32_t ret_count_rows = static_cast<uint32_t>(ret_end - pf.base);
        assert((ret_count_rows & (kStreamMinChunkSize - 1u)) == 0u && ret_count_rows >= kStreamMinChunkSize);

        struct UnmergeOp {
            uint16_t off;
            uint8_t child_log;
            uint8_t w;
        };
        UnmergeOp ops[8];
        uint32_t num_ops = 0u;

        ChunkMeta retired[12];
        ChunkMeta surviving[8];
        uint32_t num_retired = 0u;
        uint32_t num_surviving = 0u;

        auto clamp_cl = [pf](uint8_t lg) noexcept -> uint8_t {
            return (lg < pf.cur_log) ? lg : pf.cur_log;
        };

        ChunkMeta cur = make_chunk_meta(pf.base, pf.size, pf.log_size, pf.cur_log);
        while (cur.base < ret_end) {
            if (cur.base + cur.size <= ret_end) {
                cur.cur_log = clamp_cl(cur.log_size);
                retired[num_retired++] = cur;
                cur.base += cur.size;
                cur.size = 0u;
                break;
            }
            const uint16_t half = static_cast<uint16_t>(cur.size >> 1u);
            const uint8_t half_log = static_cast<uint8_t>(cur.log_size - 1u);
            if (cur.log_size <= pf.cur_log) {
                ops[num_ops++] = UnmergeOp{
                    static_cast<uint16_t>(cur.base - pf.base),
                    half_log,
                    lch_twiddle_gf8_zero_shift_baseline(half_log, chunk_block_offset(cur.base)),
                };
            }
            if (cur.base + half <= ret_end) {
                retired[num_retired++] =
                    make_chunk_meta(cur.base, half, half_log, clamp_cl(half_log));
                cur = make_chunk_meta(cur.base + half, half, half_log, clamp_cl(half_log));
            } else {
                surviving[num_surviving++] =
                    make_chunk_meta(cur.base + half, half, half_log, clamp_cl(half_log));
                cur = make_chunk_meta(cur.base, half, half_log, clamp_cl(half_log));
            }
        }
        if (cur.size > 0u) {
            cur.cur_log = clamp_cl(cur.log_size);
            surviving[num_surviving++] = cur;
        }
        assert(num_retired >= 1u);

        // If win_start < ret_end and the last retired chunk is still merged above 16 rows,
        // un-merge its right spine down to the 16-row leaf [ret_end - 16, ret_end) (cur_log == 4).
        if (win_start < ret_end && pf.cur_log > kStreamCosetLogSize) {
            while (retired[num_retired - 1u].cur_log > kStreamCosetLogSize) {
                const ChunkMeta last_r = retired[--num_retired];
                const uint16_t half = static_cast<uint16_t>(last_r.size >> 1u);
                const uint8_t half_log = static_cast<uint8_t>(last_r.log_size - 1u);
                if (last_r.log_size <= pf.cur_log) {
                    ops[num_ops++] = UnmergeOp{
                        static_cast<uint16_t>(last_r.base - pf.base),
                        half_log,
                        lch_twiddle_gf8_zero_shift_baseline(half_log, chunk_block_offset(last_r.base)),
                    };
                }
                retired[num_retired++] =
                    make_chunk_meta(last_r.base, half, half_log, clamp_cl(half_log));
                retired[num_retired++] =
                    make_chunk_meta(last_r.base + half, half, half_log, clamp_cl(half_log));
            }
        }
        assert(num_ops <= 8u && num_retired <= 12u);

        const size_t num_tasks = choose_slab_tasks(pf.size, plane_count, active_bytes, parallel_for);
        const size_t total_lines = active_bytes / kCacheLineBytes;
        const size_t q_lines = total_lines / num_tasks;
        const size_t r_lines = total_lines % num_tasks;
        auto task_byte_offset = [q_lines, r_lines](size_t t) noexcept -> size_t {
            const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
            return line * kCacheLineBytes;
        };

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

        // Shared retired-prefix bank reconciliation helper (P1-1: invalidates bank on any fold failure!).
        FoldPiece ret_pieces[12];
        for (uint32_t k = 0u; k < num_retired; ++k) {
            ret_pieces[k] = FoldPiece{
                retired[k].base,
                retired[k].size,
                retired[k].log_size,
                /*ifft_valid=*/1u,
                retired[k].cur_log,
                retired[k].cur_log,
            };
        }
        const uint32_t ret_total_groups = ret_count_rows >> kStreamCosetLogSize;

        auto sync_banks_retired = [&](uint8_t* const* dtilde_planes,
                                      uint32_t dtilde_row,
                                      bool lazy_copy_to_pending,
                                      bool* copied_flag) noexcept -> bool {
            const uint64_t c_lo = committed_lo();
            const uint64_t c_hi = committed_hi();
            assert(c_lo == ret_end);
            const uint64_t committed_rows = c_hi - c_lo;

            CosetBank* banks[2] = {&active_bank, &next_bank};
            for (uint32_t bi = 0u; bi < 2u; ++bi) {
                CosetBank& b = *banks[bi];
                const bool is_active = (bi == 0u);
                if (b.state == BankState::Empty) {
                    continue;
                }
                if (b.has_partial() && ret_end > b.partial_lo()) {
                    b.invalidate();
                    continue;
                }
                if (b.cov_lo >= ret_end) {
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
                        b.clear_partial();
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
                    const BankOpResult dr =
                        drain_evict_into_bank(b, pf.base, fold_scratch, desc_buf, kt, parallel_for);
                    if (dr == BankOpResult::FoldError) {
                        invalidate_all_banks();
                        return false;
                    }
                    if (dr == BankOpResult::DriftInvalidated || b.state == BankState::Empty) {
                        continue;
                    }
                }
                if (b.cov_lo != pf.base || b.cov_hi < ret_end) {
                    b.invalidate();
                    continue;
                }
                if (lazy_copy_to_pending && !(*copied_flag)) {
                    copy_rows_full(pending_planes, pf.saved_rows,
                                   ring_planes, pf_slot + pf.saved_rows,
                                   ret_count_rows - pf.saved_rows);
                    *copied_flag = true;
                }
                const uint32_t first_a = b.live_first;
                const uint32_t m_cnt = static_cast<uint32_t>(b.num_cosets - first_a);
                if (!fold_pieces_run_into_bank(dtilde_planes, dtilde_row,
                                               ret_pieces, num_retired, ret_total_groups,
                                               b, first_a, m_cnt,
                                               fold_scratch, desc_buf, kt, parallel_for,
                                               /*overwrite=*/false)) {
                    invalidate_all_banks();
                    return false;
                }
                b.cov_lo = ret_end;
            }
            return true;
        };

        // ------------------------------------------------------------------------
        // Branch A (W3-ZM Fastpath): pf.cur_log == 4 (100% of 1T calls!)
        //   - 0 un-merge stages (all leaves are already independent IFFT_{V_4}!)
        //   - 1 fused super-block retired fold BEFORE inverting the straddling leaf
        //   - <= 1 fft_gf8(4) on the straddling leaf (when win_start < ret_end)
        //   - 0-copy in-place fft_gf8(4) on immediate 16-row s_front survivor leaf,
        //     publishing cur_log = 0 strictly AFTER fft_gf8(4) completes (P1-1)!
        // ------------------------------------------------------------------------
        if (pf.cur_log == kStreamCosetLogSize) {
            assert(num_ops == 0u);
            const bool revert_s_front =
                (num_surviving > 0u) && (surviving[num_surviving - 1u].size == kStreamMinChunkSize);

            // Push surviving chunks with their true transformed metadata (cur_log == 4) first!
            for (uint32_t i = 0u; i < num_surviving; ++i) {
                push_chunk_front(surviving[i]);
            }

            // R2-2A: 1-emit deferred evict-stash fastpath for W <= 128 single-leaf straddle:
            // Moves pf's d_tilde into evict_planes[0..15] (already allocated, +0 B WS) and runs
            // ONLY fft_gf8(4) on this emit; emit_same_batch_repairs cancels the <=15 dead rows
            // directly, and the subsequent idle slot drains evict_entries[0] from active_bank!
            if (allow_defer_front_emit &&
                pf.size == kStreamMinChunkSize &&
                win_start < ret_end &&
                !chunks_empty() &&
                evict_count == 0u &&
                evict_row_cap >= kStreamMinChunkSize &&
                aux_buf.evict_planes[0] != nullptr) {
                const uint64_t bid = cur_rseq >> kStreamCosetLogSize;
                const uint64_t c_lo_d = committed_lo();
                const uint64_t c_hi_d = committed_hi();
                const uint64_t c_rows_d = c_hi_d - c_lo_d;
                if (active_bank.state == BankState::Ready &&
                    bid >= active_bank.base_batch_id &&
                    bid < active_bank.base_batch_id + active_bank.num_cosets &&
                    active_bank.cov_lo == pf.base &&
                    active_bank.cov_hi == c_hi_d &&
                    (static_cast<uint64_t>(kStreamMinChunkSize) * 2u < c_rows_d) &&
                    (next_bank.state == BankState::Empty || next_bank.cov_lo >= ret_end)) {
                    const uint8_t d_leaf_shift = chunk_shift8(pf.base);
                    if (pf.saved_rows == 0u) {
                        copy_rows_full(aux_buf.evict_planes, 0u, ring_planes, pf_slot, kStreamMinChunkSize);
                        for (uint32_t q = 0u; q < plane_count; ++q) {
                            kt.fft_gf8(ring_planes[q] + static_cast<size_t>(pf_slot) * plane_stride,
                                       plane_stride, static_cast<uint32_t>(kStreamCosetLogSize),
                                       d_leaf_shift, 0u, active_bytes);
                        }
                    } else {
                        if (pf.saved_rows < kStreamMinChunkSize) {
                            copy_rows_full(pending_planes, pf.saved_rows,
                                           ring_planes, pf_slot + pf.saved_rows,
                                           kStreamMinChunkSize - pf.saved_rows);
                        }
                        copy_rows_full(aux_buf.evict_planes, 0u, pending_planes, 0u, kStreamMinChunkSize);
                        for (uint32_t q = 0u; q < plane_count; ++q) {
                            kt.fft_gf8(pending_planes[q], plane_stride,
                                       static_cast<uint32_t>(kStreamCosetLogSize),
                                       d_leaf_shift, 0u, active_bytes);
                        }
                        copy_rows_full(ring_planes, pf_slot + surv_begin,
                                       pending_planes, surv_begin,
                                       kStreamMinChunkSize - surv_begin);
                    }
                    evict_entries[0] = EvictEntry{
                        pf.base,
                        static_cast<uint16_t>(kStreamMinChunkSize),
                        0u,
                        static_cast<uint8_t>(kStreamCosetLogSize),
                        /*ifft_valid=*/1u,
                        static_cast<uint8_t>(kStreamCosetLogSize),
                        0u,
                    };
                    evict_count = 1u;
                    evict_rows_used = kStreamMinChunkSize;
                    pending_front.clear();
                    *out_deferred = DeferredFrontEmit{true, (pf.saved_rows > 0u), pf.base, surv_begin};
                    *out_pf_rows = pf.size;
                    *out_pf_work_rows = 24u;
                    return true;
                }
            }

            bool copied_ret_to_pending = false;
            bool sync_ok = true;
            if (chunks_empty()) {
                invalidate_all_banks();
            } else {
                const bool need_lazy_copy = (pf.saved_rows > 0u && pf.saved_rows < ret_count_rows);
                uint8_t* const* dt_planes = (pf.saved_rows == 0u) ? ring_planes : pending_planes;
                const uint32_t dt_row = (pf.saved_rows == 0u) ? pf_slot : 0u;
                sync_ok = sync_banks_retired(dt_planes, dt_row, need_lazy_copy, &copied_ret_to_pending);
                clear_evict_stash();
            }

            // Step A2: Invert ONLY the straddling 16-row leaf (if win_start < ret_end)
            //          and immediate 16-row s_front survivor leaf (0-copy in-place!).
            //          Always complete before returning (even if !sync_ok) so ring/chunk invariants hold!
            const bool need_strad = (win_start < ret_end);
            const uint32_t leaf_row = ret_count_rows - kStreamMinChunkSize;
            const uint8_t leaf_shift = chunk_shift8(ret_end - kStreamMinChunkSize);
            const bool strad_in_pending = need_strad && (pf.saved_rows > leaf_row);
            if (strad_in_pending && !copied_ret_to_pending) {
                copy_rows_full(pending_planes, pf.saved_rows,
                               ring_planes, pf_slot + pf.saved_rows,
                               ret_count_rows - pf.saved_rows);
                copied_ret_to_pending = true;
            }

            if (need_strad || revert_s_front) {
                const uint8_t sfront_shift = revert_s_front ? chunk_shift8(ret_end) : 0u;
                auto run_leaf_ffts = [&](size_t b_begin, size_t b_end) noexcept {
                    for (uint32_t q = 0u; q < plane_count; ++q) {
                        if (need_strad) {
                            uint8_t* lptr = strad_in_pending
                                                ? (pending_planes[q] + static_cast<size_t>(leaf_row) * plane_stride)
                                                : (ring_planes[q] + static_cast<size_t>(pf_slot + leaf_row) * plane_stride);
                            kt.fft_gf8(lptr, plane_stride,
                                       static_cast<uint32_t>(kStreamCosetLogSize),
                                       leaf_shift, b_begin, b_end);
                            if (strad_in_pending) {
                                const size_t len = b_end - b_begin;
                                for (uint32_t r = surv_begin; r < ret_count_rows; ++r) {
                                    std::memcpy(ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride + b_begin,
                                                pending_planes[q] + static_cast<size_t>(r) * plane_stride + b_begin,
                                                len);
                                }
                            }
                        }
                        if (revert_s_front) {
                            kt.fft_gf8(ring_planes[q] + static_cast<size_t>(pf_slot + ret_count_rows) * plane_stride,
                                       plane_stride,
                                       static_cast<uint32_t>(kStreamCosetLogSize),
                                       sfront_shift, b_begin, b_end);
                        }
                    }
                };
                const uint32_t leaf_work_rows =
                    (need_strad ? kStreamMinChunkSize : 0u) + (revert_s_front ? kStreamMinChunkSize : 0u);
                const size_t leaf_tasks =
                    choose_slab_tasks(leaf_work_rows, plane_count, active_bytes, parallel_for);
                if (leaf_tasks >= 2u) {
                    const size_t lq = total_lines / leaf_tasks;
                    const size_t lr = total_lines % leaf_tasks;
                    auto loff = [lq, lr](size_t t) noexcept -> size_t {
                        return (t * lq + (t < lr ? t : lr)) * kCacheLineBytes;
                    };
                    parallel_for.run(size_t{0u}, leaf_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                        const size_t b_begin = loff(t_begin);
                        const size_t b_end = loff(t_end);
                        if (b_begin < b_end) {
                            run_leaf_ffts(b_begin, b_end);
                        }
                    });
                } else {
                    run_leaf_ffts(0u, active_bytes);
                }
                // P1-1: Flip s_front metadata to RAW strictly AFTER fft_gf8(4) finishes!
                if (revert_s_front) {
                    chunk_front().cur_log = 0u;
                }
            }

            pending_front.clear();
            *out_pf_rows = pf.size;
            *out_pf_work_rows = ret_count_rows +
                                (need_strad ? kStreamMinChunkSize : 0u) +
                                (revert_s_front ? kStreamMinChunkSize : 0u);
            return sync_ok;
        }

        // ------------------------------------------------------------------------
        // Branch B (W3-A+ Single-Pass Fused Top-Down Un-Merge): pf.cur_log > 4
        //   - Runs all top-down bfly_r2_fwd_gf8 ops + retired d_tilde copy + straddling leaf
        //     fft_gf8(4) + <= 32 surviving chunk RAW fft_gf8 inside ONE parallel_for pass!
        //   - Keeps >= 64 surviving chunks transformed (ifft_valid = 1, cur_log = min(log, pf.cur_log)).
        // ------------------------------------------------------------------------
        const bool has_surv_chunks = (num_surviving > 0u) || !chunks_empty();
        const bool need_retired_dtilde =
            has_surv_chunks &&
            ((active_bank.state != BankState::Empty && active_bank.cov_lo < ret_end) ||
             (next_bank.state != BankState::Empty && next_bank.cov_lo < ret_end));
        const bool need_strad = (win_start < ret_end);
        const uint32_t leaf_row = ret_count_rows - kStreamMinChunkSize;
        const uint8_t leaf_shift = chunk_shift8(ret_end - kStreamMinChunkSize);

        auto run_unmerge_slab = [&](size_t b_begin, size_t b_end) noexcept {
            constexpr size_t kUnmergeSlab = 2048u;
            for (size_t sb = b_begin; sb < b_end; sb += kUnmergeSlab) {
                const size_t rem = b_end - sb;
                const size_t len = (rem < kUnmergeSlab) ? rem : kUnmergeSlab;
                for (uint32_t q = 0u; q < plane_count; ++q) {
                    auto row_ptr = [&](uint32_t r) noexcept -> uint8_t* {
                        return (r < pf.saved_rows)
                                   ? (pending_planes[q] + static_cast<size_t>(r) * plane_stride + sb)
                                   : (ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride + sb);
                    };

                    // 1. Top-down dyadic bfly_r2_fwd_gf8 un-merge stages (<= 4 ops).
                    for (uint32_t oi = 0u; oi < num_ops; ++oi) {
                        const UnmergeOp& op = ops[oi];
                        const uint32_t half = uint32_t{1u} << op.child_log;
                        for (uint32_t i = 0u; i < half; ++i) {
                            kt.bfly_r2_fwd_gf8(row_ptr(op.off + i),
                                               row_ptr(op.off + i + half),
                                               op.w, len);
                        }
                    }

                    // 2. Preserve contiguous retired d_tilde in pending_planes[0..ret_count_rows)
                    //    (if any bank needs it) and invert the straddling leaf [leaf_row..ret_count_rows).
                    if (need_retired_dtilde) {
                        if (pf.saved_rows < ret_count_rows) {
                            for (uint32_t r = pf.saved_rows; r < ret_count_rows; ++r) {
                                std::memcpy(pending_planes[q] + static_cast<size_t>(r) * plane_stride + sb,
                                            ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride + sb,
                                            len);
                            }
                        }
                        if (need_strad) {
                            if (pf.saved_rows <= leaf_row) {
                                // All 16 rows sit in ring_planes (d_tilde already copied to pending_planes!).
                                kt.fft_gf8(ring_planes[q] + static_cast<size_t>(pf_slot + leaf_row) * plane_stride,
                                           plane_stride,
                                           static_cast<uint32_t>(kStreamCosetLogSize),
                                           leaf_shift, sb, sb + len);
                            } else {
                                // Invert in fold_scratch (disjoint [sb, sb + len) per worker!) so pending_planes
                                // retains d_tilde and ring_planes below surv_begin is never touched!
                                for (uint32_t r = 0u; r < kStreamMinChunkSize; ++r) {
                                    std::memcpy(fold_scratch[q] + static_cast<size_t>(r) * plane_stride + sb,
                                                pending_planes[q] + static_cast<size_t>(leaf_row + r) * plane_stride + sb,
                                                len);
                                }
                                kt.fft_gf8(fold_scratch[q], plane_stride,
                                           static_cast<uint32_t>(kStreamCosetLogSize),
                                           leaf_shift, sb, sb + len);
                                for (uint32_t r = surv_begin; r < ret_count_rows; ++r) {
                                    std::memcpy(ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride + sb,
                                                fold_scratch[q] + static_cast<size_t>(r - leaf_row) * plane_stride + sb,
                                                len);
                                }
                            }
                        }
                    } else if (need_strad) {
                        if (pf.saved_rows <= leaf_row) {
                            kt.fft_gf8(ring_planes[q] + static_cast<size_t>(pf_slot + leaf_row) * plane_stride,
                                       plane_stride,
                                       static_cast<uint32_t>(kStreamCosetLogSize),
                                       leaf_shift, sb, sb + len);
                        } else {
                            for (uint32_t r = pf.saved_rows; r < ret_count_rows; ++r) {
                                std::memcpy(pending_planes[q] + static_cast<size_t>(r) * plane_stride + sb,
                                            ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride + sb,
                                            len);
                            }
                            kt.fft_gf8(pending_planes[q] + static_cast<size_t>(leaf_row) * plane_stride,
                                       plane_stride,
                                       static_cast<uint32_t>(kStreamCosetLogSize),
                                       leaf_shift, sb, sb + len);
                            for (uint32_t r = surv_begin; r < ret_count_rows; ++r) {
                                std::memcpy(ring_planes[q] + static_cast<size_t>(pf_slot + r) * plane_stride + sb,
                                            pending_planes[q] + static_cast<size_t>(r) * plane_stride + sb,
                                            len);
                            }
                        }
                    }

                    // 3. Revert <= 32 surviving subchunks to RAW inside the same L1/L2 slab;
                    //    keep >= 64 surviving subchunks transformed (ifft_valid = 1)!
                    for (uint32_t si = 0u; si < num_surviving; ++si) {
                        const ChunkMeta& sc = surviving[si];
                        if (sc.size <= 32u) {
                            const uint32_t sc_off = static_cast<uint32_t>(sc.base - pf.base);
                            kt.fft_gf8(ring_planes[q] + static_cast<size_t>(pf_slot + sc_off) * plane_stride,
                                       plane_stride,
                                       sc.log_size, chunk_shift8(sc.base), sb, sb + len);
                        }
                    }
                }
            }
        };

        if (num_tasks >= 2u) {
            parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                const size_t b_begin = task_byte_offset(t_begin);
                const size_t b_end = task_byte_offset(t_end);
                if (b_begin < b_end) {
                    run_unmerge_slab(b_begin, b_end);
                }
            });
        } else {
            run_unmerge_slab(0u, active_bytes);
        }

        // Publish surviving subchunks strictly AFTER parallel un-merge joins.
        for (uint32_t i = 0u; i < num_surviving; ++i) {
            if (surviving[i].size <= 32u) {
                surviving[i].cur_log = 0u;
            }
            push_chunk_front(surviving[i]);
        }

        // Reconcile active_bank and next_bank for retired prefix [pf.base, ret_end)
        // using the ALREADY-TRANSFORMED contiguous d_tilde in pending_planes[0..ret_count_rows)!
        if (chunks_empty()) {
            invalidate_all_banks();
            pending_front.clear();
            *out_pf_rows = pf.size;
            *out_pf_work_rows = pf.size;
            return true;
        }
        bool already_copied = true;
        const bool sync_ok =
            sync_banks_retired(pending_planes, 0u, /*lazy_copy_to_pending=*/false, &already_copied);
        clear_evict_stash();
        pending_front.clear();
        *out_pf_rows = pf.size;
        *out_pf_work_rows = pf.size;
        return sync_ok;
    }

    // Ensure `active_bank` is Ready and synced to exact current committed [c_lo, c_hi)
    // for `batch_id`, and drain/reclaim evict_stash cleanly for BOTH banks!
    // Sets *out_active_synced = true if any active_bank fold/drain/rebuild occurred.
    // Returns false iff rebuild_bank_full fails (P1-1).
    [[nodiscard]] bool ensure_active_bank_ready(uint64_t batch_id,
                                                bool defer_promote,
                                                bool is_terminal_singleton,
                                                bool allow_defer_right_leaf,
                                                bool* out_active_synced,
                                                bool* out_right_deferred,
                                                uint32_t* out_active_work_rows,
                                                uint8_t* const fold_scratch[4],
                                                ChunkFoldDesc* desc_buf,
                                                const KernelTable& kt,
                                                const ParallelForFn& parallel_for) noexcept {
        assert(!chunks_empty());
        *out_active_synced = false;
        *out_right_deferred = false;
        *out_active_work_rows = 0u;
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        const uint64_t committed_rows = c_hi - c_lo;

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
                bank_right_rows = 0u;
            } else {
                active_bank.invalidate();
                bank_right_rows = 0u;
            }
        }

        if (active_bank.state != BankState::Empty) {
            active_bank.live_first = static_cast<uint8_t>(batch_id - active_bank.base_batch_id);
        }

        if (active_bank.state == BankState::Ready) {
            const uint64_t ret_rows = (active_bank.cov_lo < c_lo) ? (c_lo - active_bank.cov_lo) : 0u;
            const uint64_t add_rows = (active_bank.cov_hi < c_hi) ? (c_hi - active_bank.cov_hi) : 0u;
            const uint64_t drift_rows = ret_rows + add_rows;

            if (active_bank.cov_hi <= c_lo || active_bank.cov_lo >= c_hi ||
                drift_rows * 2u >= committed_rows) {
                active_bank.invalidate();
            } else {
                if (ret_rows > 0u) {
                    *out_active_synced = true;
                    *out_active_work_rows += static_cast<uint32_t>(ret_rows);
                    mark_bank_slid();
                    const BankOpResult dr = drain_evict_into_bank(
                        active_bank, c_lo, fold_scratch, desc_buf, kt, parallel_for);
                    if (dr == BankOpResult::FoldError) {
                        invalidate_all_banks();
                        return false;
                    }
                }
                if (active_bank.state == BankState::Ready && active_bank.cov_hi < c_hi) {
                    const uint64_t old_cov_hi = active_bank.cov_hi;
                    const uint32_t first_a = active_bank.live_first;
                    const uint32_t m_cnt = static_cast<uint32_t>(active_bank.num_cosets - first_a);
                    const uint32_t idx = find_chunk_starting_at(active_bank.cov_hi);
                    assert(idx < chunk_count);

                    // R2-2A: Terminal single-slot right-delta fastpath on the last slot of active_bank!
                    // When active_bank is about to be swapped/discarded right after emitting slot 15,
                    // accumulate <= 32 RAW right-delta rows directly into slot 15 via 1 x delta matmul
                    // (~0.11 us) instead of folding all 16 coset slots (~0.91 us) and discarding 15/16!
                    bool terminal_applied = false;
                    if (is_terminal_singleton && m_cnt == 1u && add_rows <= 32u) {
                        bool all_raw_delta = true;
                        for (uint32_t ci = idx; ci < chunk_count; ++ci) {
                            if (chunk_at(ci).is_ifft_valid()) {
                                all_raw_delta = false;
                                break;
                            }
                        }
                        if (all_raw_delta) {
                            const uint32_t n_delta = static_cast<uint32_t>(add_rows);
                            const uint32_t term_slot = kStreamCosetSize - 1u;
                            const size_t dst_off = static_cast<size_t>(term_slot) * plane_stride;
                            uint8_t* dp0[1] = {active_bank.planes[first_a][0] + dst_off};
                            uint8_t* dp1[1] = {active_bank.planes[first_a][1] + dst_off};
                            uint8_t* dp2[1] = {(plane_count > 2u) ? (active_bank.planes[first_a][2] + dst_off) : nullptr};
                            uint8_t* dp3[1] = {(plane_count > 3u) ? (active_bank.planes[first_a][3] + dst_off) : nullptr};
                            const uint8_t* sp0[32];
                            const uint8_t* sp1[32];
                            const uint8_t* sp2[32];
                            const uint8_t* sp3[32];
                            for (uint32_t c = 0u; c < n_delta; ++c) {
                                const uint32_t rslot = static_cast<uint32_t>((old_cov_hi + c) & ring_mask);
                                const size_t soff = static_cast<size_t>(rslot) * plane_stride;
                                sp0[c] = ring_planes[0] + soff;
                                sp1[c] = ring_planes[1] + soff;
                                sp2[c] = (plane_count > 2u) ? (ring_planes[2] + soff) : nullptr;
                                sp3[c] = (plane_count > 3u) ? (ring_planes[3] + soff) : nullptr;
                            }
                            const uint32_t term_coord = active_bank.anchor_coords[first_a] | term_slot;
                            if (cfg.parity_field == StreamParityField::GF16) {
                                uint16_t mat_t[32];
                                const uint16_t x_t = omega16(static_cast<uint16_t>(term_coord));
                                for (uint32_t c = 0u; c < n_delta; ++c) {
                                    const uint16_t d = static_cast<uint16_t>(x_t ^ stream_source_elem_gf16(old_cov_hi + c));
                                    assert(d != 0u);
                                    mat_t[c] = d;
                                }
                                kt.batch_inv_gf16(mat_t, mat_t, n_delta);
                                kt.matmul_gf16(make_plane_rows2(dp0, dp1), 1u,
                                               make_const_plane_rows2(sp0, sp1), n_delta,
                                               mat_t, 0u, active_bytes, /*accumulate=*/true);
                            } else {
                                uint32_t mat_t[32];
                                const uint32_t x_t = omega32(term_coord);
                                for (uint32_t c = 0u; c < n_delta; ++c) {
                                    const uint32_t d = x_t ^ stream_source_elem_gf32(old_cov_hi + c);
                                    assert(d != 0u);
                                    mat_t[c] = d;
                                }
                                kt.batch_inv_gf32(mat_t, mat_t, n_delta);
                                kt.matmul_gf32(make_plane_rows4(dp0, dp1, dp2, dp3), 1u,
                                               make_const_plane_rows4(sp0, sp1, sp2, sp3), n_delta,
                                               mat_t, 0u, active_bytes, /*accumulate=*/true);
                            }
                            active_bank.cov_hi = c_hi;
                            *out_active_work_rows += 4u;
                            terminal_applied = true;
                        }
                    }

                    // R2-2A: 1-leaf lazy right-frontier deferral on W in [513, 1024] 1T:
                    // When active_bank lags c_hi by ONE single 16-row RAW right leaf on a pf slot
                    // (or a high-slide idle pacing slot), leave it RAW for emit_same_batch_repairs
                    // to fold directly as live tails (+0.12 us vs +0.95 us!) so the next arriving
                    // right leaf fuses BOTH leaves into ONE fft_gf{16,32}(16) call!
                    bool right_leaf_deferred = false;
                    if (!terminal_applied && allow_defer_right_leaf &&
                        add_rows == kStreamMinChunkSize &&
                        idx + 1u == chunk_count &&
                        chunk_at(idx).size == kStreamMinChunkSize &&
                        !chunk_at(idx).is_ifft_valid()) {
                        *out_right_deferred = true;
                        right_leaf_deferred = true;
                    }

                    if (!terminal_applied && !right_leaf_deferred) {
                        *out_active_synced = true;
                        *out_active_work_rows += static_cast<uint32_t>(add_rows) + kStreamMinChunkSize;
                        add_bank_right_rows(static_cast<uint32_t>(add_rows));
                        if (!fold_chunk_range_into_bank(idx, chunk_count, active_bank, first_a, m_cnt,
                                                        fold_scratch, desc_buf, kt, parallel_for,
                                                        /*overwrite_first=*/false)) {
                            invalidate_all_banks();
                            return false;
                        }
                        active_bank.cov_hi = c_hi;
                        if (defer_promote) {
                            if (!deferred_promote_pending || old_cov_hi < aux_pos.deferred_promote_pos) {
                                aux_pos.deferred_promote_pos = old_cov_hi;
                            }
                            deferred_promote_pending = true;
                        } else if (deferred_promote_pending) {
                            if (old_cov_hi < aux_pos.deferred_promote_pos) {
                                aux_pos.deferred_promote_pos = old_cov_hi;
                            }
                            flush_deferred_promotions(kt, parallel_for);
                            promote_raw_right_frontier(kt, parallel_for);
                        } else {
                            promote_aligned_block_containing(old_cov_hi, kt, parallel_for);
                            promote_raw_right_frontier(kt, parallel_for);
                        }
                    }
                }
            }
        } else if (active_bank.state == BankState::Building) {
            *out_active_synced = true;
            const bool has_any_written = (active_bank.has_written != 0u) || active_bank.has_poly_partial();
            const uint64_t eff_lo =
                (active_bank.has_poly_partial() && active_bank.partial_dir == 3u)
                    ? active_bank.partial_lo()
                    : active_bank.cov_lo;
            const uint64_t eff_hi =
                (active_bank.has_poly_partial() && active_bank.partial_dir == 4u)
                    ? active_bank.partial_hi()
                    : active_bank.cov_hi;
            if (!has_any_written || eff_hi <= c_lo || eff_lo >= c_hi) {
                active_bank.invalidate();
            } else {
                const uint64_t ret_rows = (eff_lo < c_lo) ? (c_lo - eff_lo) : 0u;
                const uint64_t unfolded_left = (eff_lo > c_lo) ? (eff_lo - c_lo) : 0u;
                const uint64_t unfolded_right = (eff_hi < c_hi) ? (c_hi - eff_hi) : 0u;
                const uint64_t delta_rows = ret_rows + unfolded_left + unfolded_right;
                *out_active_work_rows += static_cast<uint32_t>(delta_rows);
                if (delta_rows * 2u >= committed_rows) {
                    active_bank.invalidate();
                } else {
                    const BankOpResult fr =
                        finish_building_bank(active_bank, fold_scratch, desc_buf, kt, parallel_for);
                    if (fr == BankOpResult::FoldError) {
                        invalidate_all_banks();
                        return false;
                    }
                }
            }
        }

        if (!defer_promote && deferred_promote_pending && active_bank.state == BankState::Ready) {
            flush_deferred_promotions(kt, parallel_for);
            promote_raw_right_frontier(kt, parallel_for);
        }

        // Sync next_bank's expired left overlap (if any) BEFORE reclaiming evict_stash!
        if (next_bank.state != BankState::Empty && next_bank.cov_lo < c_lo) {
            const uint64_t nb_ret = c_lo - next_bank.cov_lo;
            *out_active_work_rows += static_cast<uint32_t>(nb_ret);
            const BankOpResult ndr =
                drain_evict_into_bank(next_bank, c_lo, fold_scratch, desc_buf, kt, parallel_for);
            if (ndr == BankOpResult::FoldError) {
                invalidate_all_banks();
                return false;
            }
        }
        clear_evict_stash();

        // If active_bank still needs a full rebuild, invalidate any incompatible next_bank
        // BEFORE rebuild_bank_full() so coalesce_chunks_for_rebuild() is not pinned by it.
        if (active_bank.state != BankState::Ready) {
            *out_active_synced = true;
            *out_active_work_rows += static_cast<uint32_t>(committed_rows);
            bank_right_rows = 0u;
            if (next_bank.state != BankState::Empty) {
                const uint64_t avail_batches = (kMaxCosetBatchId - batch_id) + 1u;
                const uint8_t new_m = (avail_batches < bank_m) ? static_cast<uint8_t>(avail_batches) : bank_m;
                if (new_m > kMaxCosetBatchId - batch_id ||
                    next_bank.base_batch_id != batch_id + new_m) {
                    next_bank.invalidate();
                }
            }
            if (!rebuild_bank_full(active_bank, batch_id, fold_scratch, desc_buf, kt, parallel_for)) {
                return false;
            }
        }
        return true;
    }

    // Shared W3-C / P1-4 / C2 startup horizon computation used in lockstep by both
    // step_next_bank_pacing() and multi_batch_is_fold_free() / preflight_multi_batch_weights().
    [[nodiscard]] uint32_t compute_pacing_threshold(uint64_t c_lo, uint64_t c_hi) const noexcept {
        if (jumbo_slab_pacing_enabled()) {
            // C2: Jumbo minority-suffix horizon (6/16 at W=1024, 28/64 at W=4096 — strictly < 50%
            // unpaced majority while absorbing right-frontier growth during the pacing suffix!).
            if (cfg.window_size >= 513u && cfg.window_size <= 1024u) {
                return 6u;
            }
            if (cfg.window_size > 1024u) {
                return 28u;
            }
        }
        const uint32_t f_init = count_superblocks_in_range(c_lo, c_hi);
        const uint32_t margin = (f_init <= 6u) ? 2u : 4u;
        uint32_t threshold = f_init + margin;
        if (cfg.window_size <= 256u) {
            // R2-2A: On active sliding streams (current_bank_slid(), staying 0 on frozen bursts
            // AND prefilled Test 9B!), start W <= 128 pacing at slot 2 (threshold = 14) so quiet
            // slots 2, 6, 10, 14 + terminal slot 15 each execute <= 1 fused <= 2-leaf fold (<= 1.15 us)!
            if (cfg.window_size <= 128u && current_bank_slid() &&
                !jumbo_slab_pacing_enabled() && use_contiguous_fold_fastpath(0u, active_bytes)) {
                return 14u;
            }
            // Keep W <= 256 strictly inside the minority suffix (last 6/16 slots, Test 9B).
            if (threshold > 6u) {
                threshold = 6u;
            }
        } else if (eff_max_chunk >= 128u) {
            // P1-4: Only expand busy-slot-avoiding horizon when eff_max_chunk >= 128
            // (preserving base_chunks + margin when caller overrides G < 128).
            if (cfg.window_size >= 513u && cfg.window_size <= 1024u) {
                if (current_bank_right_rows() >= kStreamMinChunkSize && !jumbo_slab_pacing_enabled() &&
                    use_contiguous_fold_fastpath(0u, active_bytes)) {
                    return 14u;
                }
                if (threshold < 8u) {
                    threshold = 8u;
                }
            } else if (cfg.window_size > 1024u && f_init <= 32u) {
                const uint32_t want = f_init * 2u + 2u;
                threshold = (want > 36u) ? 36u : want;
            }
        }
        return threshold;
    }

    // Estimate remaining jumbo slab equivalents across [lo, hi) (wrap-safe).
    [[nodiscard]] uint32_t estimate_slabs_in_range(uint64_t lo,
                                                   uint64_t hi,
                                                   uint32_t total_slabs) const noexcept {
        if (hi <= lo) {
            return 0u;
        }
        const uint64_t g = eff_max_chunk;
        const uint64_t g_mask = g - 1u;
        uint32_t slabs = 0u;
        uint64_t cur = lo;
        while (cur < hi) {
            const uint64_t blk_base = cur & ~g_mask;
            const uint64_t avail = hi - blk_base;
            const uint64_t next = (avail >= g) ? (blk_base + g) : hi;
            const uint32_t rows = static_cast<uint32_t>(next - cur);
            const uint32_t blk_slabs = (rows == eff_max_chunk)
                                           ? total_slabs
                                           : static_cast<uint32_t>((static_cast<uint64_t>(total_slabs) * rows +
                                                                    eff_max_chunk - 1u) /
                                                                   eff_max_chunk);
            slabs += (blk_slabs > 0u) ? blk_slabs : 1u;
            cur = next;
        }
        return slabs;
    }

    // W3-C + C2 + C3: Batch-aware busy-slot-avoiding deadline pacing of `next_bank` across
    // the outgoing active_bank's repair interval [first_rseq, active_end_rseq):
    //   - C2: Jumbo-only partial-slab pacing cursor for stable interior 256-row cur_log==4 blocks
    //     (0 MTU code path change, 0 p50 hit, -35%..-50% jumbo p99 on top of C1!)
    //   - C3: Expiring-left-edge avoidance (prefers stable right work when left touches c_lo,
    //     and defers sole expiring left block while rem_after >= 2)
    // Returns false iff an arithmetic fold/weight failure occurred (P1-2).
    [[nodiscard]] bool step_next_bank_pacing(uint64_t first_rseq,
                                             uint32_t emitted_in_call,
                                             bool defer_if_slack,
                                             uint32_t slot_load_rows,
                                             bool active_right_deferred,
                                             uint8_t* const fold_scratch[4],
                                             ChunkFoldDesc* desc_buf,
                                             const KernelTable& kt,
                                             const ParallelForFn& parallel_for) noexcept {
        if (!use_next_bank || repair_exhausted || chunks_empty() ||
            active_bank.state != BankState::Ready ||
            active_bank.cov_lo != committed_lo() ||
            (!active_right_deferred && active_bank.cov_hi != committed_hi())) {
            return true;
        }
        if (active_bank.num_cosets > kMaxCosetBatchId - active_bank.base_batch_id) {
            return true;
        }
        const uint64_t next_base_batch = active_bank.base_batch_id + active_bank.num_cosets;
        if (next_bank.state != BankState::Empty && next_bank.base_batch_id != next_base_batch) {
            next_bank.invalidate();
        }
        const uint64_t active_end_rseq = next_base_batch << kStreamCosetLogSize;
        if (first_rseq >= active_end_rseq) {
            return true;
        }
        const uint64_t avail_r = active_end_rseq - first_rseq;
        if (static_cast<uint64_t>(emitted_in_call) > avail_r) {
            return true;
        }
        const uint32_t rem_before = static_cast<uint32_t>(avail_r);
        const uint32_t rem_after = rem_before - emitted_in_call;
        const uint64_t c_lo = committed_lo();
        // When active_bank deferred its single RAW right leaf [active_bank.cov_hi, committed_hi()),
        // keep that leaf untouched during next_bank pacing so emit_same_batch_repairs reads it RAW!
        const uint64_t c_hi = active_right_deferred ? active_bank.cov_hi : committed_hi();
        if (c_hi <= c_lo) {
            return true;
        }
        const bool use_jumbo_slabs =
            jumbo_slab_pacing_enabled() && (emitted_in_call == 1u) && !parallel_for.enabled();
        const bool is_sliding_stream =
            (cfg.window_size <= 128u)
                ? (current_bank_slid() || active_right_deferred)
                : ((current_bank_right_rows() >= kStreamMinChunkSize) || active_right_deferred);
        const bool use_leaf_pacing =
            !use_jumbo_slabs && is_sliding_stream && (emitted_in_call == 1u) &&
            !parallel_for.enabled() && use_contiguous_fold_fastpath(0u, active_bytes) &&
            (bank_m == 1u) && (rem_after > 0u);

        if (next_bank.state == BankState::Ready) {
            assert(!next_bank.has_partial());
            if (next_bank.cov_lo == c_lo && next_bank.cov_hi == c_hi) {
                return true;
            }
            if (next_bank.cov_lo < c_lo || next_bank.cov_hi < c_lo || next_bank.cov_lo > c_hi) {
                next_bank.invalidate();
            } else {
                next_bank.state = BankState::Building;
            }
        }

        if (next_bank.has_partial()) {
            const uint64_t p_lo = next_bank.partial_lo();
            const uint64_t p_hi = next_bank.partial_hi();
            if (p_lo < c_lo || p_hi > c_hi) {
                next_bank.invalidate();
            }
        }

        const uint32_t cur_slot = static_cast<uint32_t>(first_rseq & (kStreamCosetSize - 1u));
        const uint32_t eff_right_rows =
            current_bank_right_rows() + (active_right_deferred ? kStreamMinChunkSize : 0u);
        const bool high_slide = (cur_slot >= 2u) && (eff_right_rows >= 7u * cur_slot);

        auto compute_leaf_budget = [&](uint32_t rem_l, uint32_t r_after) noexcept -> uint32_t {
            if (cfg.window_size <= 128u) {
                if (high_slide && r_after >= 6u) {
                    return 0u;
                }
                if (slot_load_rows == 0u) {
                    // On win_start == 0 startup bank 1 (first right leaf at slot 3 -> pacing starts at slot 6),
                    // take 3 leaves on slot 6 so slot 15 (s = 127) has only 1 leaf (<= 1.05 us)!
                    const uint32_t cap = (win_start == 0u && r_after >= 9u) ? 3u : 2u;
                    return (rem_l < cap) ? rem_l : cap;
                }
                const uint32_t fut_cap = 2u;
                const uint32_t min_req = (rem_l > r_after * fut_cap) ? (rem_l - r_after * fut_cap) : 0u;
                return (min_req < rem_l) ? min_req : rem_l;
            }
            if (cfg.window_size <= 512u) {
                if (slot_load_rows == 0u) {
                    const uint32_t cap = 6u;
                    return (rem_l < cap) ? rem_l : cap;
                }
                const uint32_t fut_cap = 6u;
                const uint32_t min_req = (rem_l > r_after * fut_cap) ? (rem_l - r_after * fut_cap) : 0u;
                return (min_req < rem_l) ? min_req : rem_l;
            }
            // W in [513, 1024], bank_m == 1 (PartialPolyAcc zero-extra-FFT pacing!):
            if (r_after >= 14u) {
                return 0u;
            }
            if (high_slide) {
                // High-slide bank (<= 10% rate):
                //   - Pure idle slots (2, 5, 10): 15 leaf-equivs (<= 3.35 us)
                //   - Light slots 7 (+2R, 1.44 us) & 8 (-1L, 1.15 us): 3 & 3 leaf-equivs (<= 2.05 us)
                //   - Slot 13 (+1R/+2R from deferred slot 12, ~1.15 us, or idle): 10 (or 15) leaf-equivs (<= 3.45 us)
                //   - Slot 14 (r_after == 1): absorb overflow ONLY when rem_l > 10 (capped <= 4 leaf-equivs)
                //     so slot 14 stays <= 2.05 us on most batches (p50 flat!) and slot 15 stays <= 3.65 us!
                const uint32_t fut_cap = (r_after == 1u) ? 10u : 13u;
                uint32_t min_req = (rem_l > r_after * fut_cap) ? (rem_l - r_after * fut_cap) : 0u;
                if (r_after == 1u && slot_load_rows > 0u && min_req > 4u) {
                    min_req = 4u;
                }
                uint32_t cap = 0u;
                if (slot_load_rows == 0u) {
                    cap = 15u;
                } else if (r_after == 8u && slot_load_rows <= 48u) {
                    cap = 3u;
                } else if (r_after == 7u && slot_load_rows <= 32u) {
                    cap = 3u;
                } else if (r_after == 2u && slot_load_rows <= 48u) {
                    cap = 10u;
                }
                const uint32_t budget = (cap > min_req) ? cap : min_req;
                return (budget < rem_l) ? budget : rem_l;
            }
            // Low-slide bank (e.g. 25% rate):
            //   - Idle slots 5 & 6 (0.21 us): 3 poly-only leaves each (~0.85 us << p50=1.14 us!)
            //     -> ALL 9 slots (1, 2, 3, 4, 5, 6, 7, 11, 12) remain <= 1.14 us (0% p50 hit!)
            //   - Slot 8 (pf ~1.85 us): 5 leaf-equivs (<= 2.95 us)
            //   - Idle slots 9, 10, 13: 13 leaf-equivs (<= 3.05 us); slot 14: 12 leaf-equivs (<= 3.05 us)
            //   - Terminal slot 15: <= 10 leaf-equivs (<= 3.00 us) -> ALL 16 slots <= 3.15 us!
            if (r_after >= 11u) {
                return 0u;
            }
            if (r_after == 10u || r_after == 9u) {
                if (slot_load_rows == 0u) {
                    return (rem_l < 3u) ? rem_l : 3u;
                }
                return 0u;
            }
            if (r_after == 8u) {
                return 0u;
            }
            const uint32_t fut_cap = 12u;
            const uint32_t min_req = (rem_l > r_after * fut_cap) ? (rem_l - r_after * fut_cap) : 0u;
            uint32_t cap = 0u;
            if (slot_load_rows == 0u) {
                cap = (r_after == 1u) ? 12u : 13u;
            } else if (r_after == 7u && slot_load_rows <= 56u) {
                cap = 5u;
            }
            const uint32_t budget = (cap > min_req) ? cap : min_req;
            return (budget < rem_l) ? budget : rem_l;
        };

        bool started_now = false;
        uint32_t threshold = 1u;
        if (next_bank.state == BankState::Empty) {
            const uint32_t f_init = count_superblocks_in_range(c_lo, c_hi);
            threshold = compute_pacing_threshold(c_lo, c_hi);
            if (rem_after >= threshold) {
                return true;
            }
            if (use_leaf_pacing) {
                const uint32_t init_leaves = static_cast<uint32_t>((c_hi - c_lo) >> kStreamCosetLogSize);
                if (compute_leaf_budget(init_leaves, rem_after) == 0u) {
                    return true;
                }
            } else if (!use_jumbo_slabs && defer_if_slack && rem_after > 0u && rem_after >= f_init) {
                return true;
            }
            // P1-6: Only invoke rebuild_bank_full when >= 2 super-blocks remain at rem_after == 0;
            // when f_init == 1, initialize next_bank and run its single overwrite fold (0 rebuilds!).
            if (rem_after == 0u && f_init >= 2u) {
                return rebuild_bank_full(next_bank, next_base_batch,
                                         fold_scratch, desc_buf, kt, parallel_for);
            }
            init_bank_anchors(next_bank, next_base_batch);
            // W <= 128 starts at c_hi so all 8 phases mod 128 finish left before slot 15;
            // W > 128 starts at super-block boundary (c_hi & ~255) so the growing right block
            // [B, c_hi_15) accumulates in ONE PartialPolyAcc with ZERO extra fft_gf{16,32} calls!
            uint64_t start_pt = (use_leaf_pacing && cfg.window_size <= 128u)
                                    ? c_hi
                                    : (c_hi & ~static_cast<uint64_t>(eff_max_chunk - 1u));
            if (start_pt < c_lo) {
                start_pt = c_hi;
            }
            next_bank.cov_lo = start_pt;
            next_bank.cov_hi = start_pt;
            next_bank.has_written = 0u;
            next_bank.clear_partial();
            next_bank.state = BankState::Building;
            started_now = true;
        }

        if (next_bank.state != BankState::Building) {
            return true;
        }

        const uint64_t left_rows = (next_bank.cov_lo > c_lo) ? (next_bank.cov_lo - c_lo) : 0u;
        const uint64_t right_rows = (c_hi > next_bank.cov_hi) ? (c_hi - next_bank.cov_hi) : 0u;
        if (!next_bank.has_partial() && left_rows == 0u && right_rows == 0u) {
            if (next_bank.has_written == 0u) {
                zero_bank_planes(next_bank, 0u, next_bank.num_cosets);
                next_bank.has_written = 1u;
            }
            next_bank.state = BankState::Ready;
            return true;
        }

        const uint32_t f_left = count_superblocks_in_range(c_lo, next_bank.cov_lo);
        const uint32_t f_right = count_superblocks_in_range(next_bank.cov_hi, c_hi);
        const uint32_t rem_folds = f_left + f_right;
        assert(rem_folds >= 1u);

        const uint32_t m_cnt = next_bank.num_cosets;
        const uint64_t old_cov_lo = next_bank.cov_lo;
        const uint64_t old_cov_hi = next_bank.cov_hi;
        bool advanced_hi = false;

        // ---- C2 Jumbo Partial-Slab Singleton Path (rem_after > 0u, 1T, G == 256) ----
        const uint32_t next_total_slabs = jumbo_total_slabs(m_cnt);
        if (use_jumbo_slabs && rem_after > 0u &&
            next_total_slabs >= 4u && next_total_slabs <= 255u) {
            const uint32_t total_slabs = next_total_slabs;
            uint32_t rem_slabs = 0u;
            uint64_t left_end = next_bank.cov_lo;
            uint64_t right_start = next_bank.cov_hi;
            if (next_bank.has_partial()) {
                const uint32_t p_rem = total_slabs - next_bank.partial_slabs_done;
                const uint32_t p_wt = static_cast<uint32_t>(
                    (static_cast<uint64_t>(p_rem) * next_bank.partial_groups + kStreamCosetSize - 1u) /
                    kStreamCosetSize);
                rem_slabs += (p_wt > 0u) ? p_wt : 1u;
                if (next_bank.partial_dir == 1u) {
                    left_end = next_bank.partial_lo();
                } else {
                    right_start = next_bank.partial_hi();
                }
            }
            rem_slabs += estimate_slabs_in_range(c_lo, left_end, total_slabs);
            rem_slabs += estimate_slabs_in_range(right_start, c_hi, total_slabs);
            if (rem_slabs == 0u) {
                rem_slabs = 1u;
            }

            // Busy-slot partial deferral: soft heuristic targeting <= target_cap slabs/slot
            // on future slots without dumping an avalanche onto rem_after == 0 (subject to
            // deadline pressure via deadline_pace).
            const uint32_t deadline_pace = (rem_slabs + rem_after) / (rem_after + 1u);
            const uint32_t target_cap = (total_slabs >= 8u) ? (total_slabs - 3u) : ((total_slabs + 1u) / 2u);
            uint32_t slab_budget = 0u;
            if (defer_if_slack) {
                const uint32_t future_cap = rem_after * target_cap;
                if (rem_slabs <= future_cap) {
                    return true;
                }
                const uint32_t excess = rem_slabs - future_cap;
                slab_budget = (excess < deadline_pace) ? excess : deadline_pace;
            } else {
                slab_budget = (deadline_pace > 0u) ? deadline_pace : 1u;
            }
            if (slab_budget > rem_slabs) {
                slab_budget = rem_slabs;
            }

            uint32_t slabs_done_call = 0u;
            // Step 1: Advance existing partial-slab block first (scaled by partial_groups / 16).
            if (next_bank.has_partial() && slab_budget > 0u) {
                const uint32_t p_grp = next_bank.partial_groups;
                const uint32_t rem_p = total_slabs - next_bank.partial_slabs_done;
                // Convert 256-row-equivalent slab_budget into raw column slabs for this p_grp block.
                uint32_t raw_take = static_cast<uint32_t>(
                    (static_cast<uint64_t>(slab_budget) * kStreamCosetSize) / p_grp);
                if (raw_take == 0u) {
                    raw_take = 1u;
                }
                if (raw_take > rem_p) {
                    raw_take = rem_p;
                }
                const uint8_t pdir = next_bank.partial_dir;
                const BankOpResult pr = advance_partial_slab_block(
                    next_bank, 0u, m_cnt, raw_take, fold_scratch, desc_buf, kt, parallel_for);
                if (pr == BankOpResult::FoldError) {
                    return false;
                }
                if (pr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                    return true;
                }
                if (!next_bank.has_partial() && pdir == 2u) {
                    advanced_hi = true;
                }
                const uint32_t cost_eq = static_cast<uint32_t>(
                    (static_cast<uint64_t>(raw_take) * p_grp + kStreamCosetSize - 1u) / kStreamCosetSize);
                const uint32_t eff_cost = (cost_eq > 0u) ? cost_eq : 1u;
                slab_budget = (slab_budget > eff_cost) ? (slab_budget - eff_cost) : 0u;
                slabs_done_call += eff_cost;
            }

            // Step 2: Start/fold next super-block(s) up to remaining slab_budget using C3 direction!
            while (slab_budget > 0u && !next_bank.has_partial() &&
                   (next_bank.cov_lo > c_lo || next_bank.cov_hi < c_hi)) {
                const bool left_avail = (next_bank.cov_lo > c_lo);
                const bool right_avail = (next_bank.cov_hi < c_hi);
                // C3: Prefer stable interior left blocks, then stable right blocks, and touch the
                // expiring leftmost tail (<= 32 rows) last while rem_after >= 2.
                const bool left_is_expiring =
                    left_avail && ((next_bank.cov_lo - c_lo) <= 2u * kStreamMinChunkSize);
                bool fold_left = left_avail;
                if (left_avail && right_avail && left_is_expiring) {
                    fold_left = false;
                } else if (left_avail && !right_avail && left_is_expiring && rem_after >= 2u) {
                    break;
                }

                uint64_t run_lo = 0u;
                uint64_t run_hi = 0u;
                if (fold_left) {
                    const uint64_t blk_base =
                        (next_bank.cov_lo - 1u) & ~static_cast<uint64_t>(eff_max_chunk - 1u);
                    run_lo = (blk_base > c_lo) ? blk_base : c_lo;
                    run_hi = next_bank.cov_lo;
                } else {
                    const uint64_t blk_base =
                        next_bank.cov_hi & ~static_cast<uint64_t>(eff_max_chunk - 1u);
                    const uint64_t blk_avail = c_hi - blk_base;
                    run_lo = next_bank.cov_hi;
                    run_hi = (blk_avail >= eff_max_chunk) ? (blk_base + eff_max_chunk) : c_hi;
                }

                const uint32_t run_rows = static_cast<uint32_t>(run_hi - run_lo);
                const uint32_t run_grp = run_rows >> kStreamCosetLogSize;
                const uint32_t idx_lo = find_chunk_starting_at(run_lo);
                const uint32_t idx_last = find_chunk_ending_at(run_hi);
                if (idx_lo >= chunk_count || idx_last >= chunk_count || idx_lo > idx_last) {
                    next_bank.invalidate();
                    return true;
                }

                const uint32_t blk_slabs =
                    (run_rows == eff_max_chunk)
                        ? total_slabs
                        : static_cast<uint32_t>((static_cast<uint64_t>(total_slabs) * run_rows +
                                                 eff_max_chunk - 1u) /
                                                eff_max_chunk);
                const uint32_t eff_blk_slabs = (blk_slabs > 0u) ? blk_slabs : 1u;

                // Any cur_log==4 super-block slice >= 64 rows (4..16 leaves) can run partial slabs!
                bool all_curlog4 = (run_grp >= 4u) && (eff_blk_slabs > slab_budget);
                if (all_curlog4) {
                    for (uint32_t ci = idx_lo; ci <= idx_last; ++ci) {
                        const ChunkMeta& cm = chunk_at(ci);
                        if (!cm.is_ifft_valid() || cm.cur_log != kStreamCosetLogSize) {
                            all_curlog4 = false;
                            break;
                        }
                    }
                }

                if (all_curlog4) {
                    uint32_t raw_take = static_cast<uint32_t>(
                        (static_cast<uint64_t>(slab_budget) * kStreamCosetSize) / run_grp);
                    if (raw_take == 0u) {
                        raw_take = 1u;
                    }
                    if (raw_take < total_slabs) {
                        next_bank.partial_dir = fold_left ? 1u : 2u;
                        next_bank.partial_groups = static_cast<uint8_t>(run_grp);
                        next_bank.partial_overwrite = (next_bank.has_written == 0u) ? 1u : 0u;
                        next_bank.partial_slabs_done = 0u;
                        const BankOpResult pr = advance_partial_slab_block(
                            next_bank, 0u, m_cnt, raw_take, fold_scratch, desc_buf, kt, parallel_for);
                        if (pr == BankOpResult::FoldError) {
                            return false;
                        }
                        if (pr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                            return true;
                        }
                        slabs_done_call += slab_budget;
                        slab_budget = 0u;
                        break;
                    }
                }

                if (slabs_done_call > 0u && eff_blk_slabs > slab_budget) {
                    break;
                }

                const bool overwrite = (next_bank.has_written == 0u);
                if (!fold_chunk_range_into_bank(idx_lo, idx_last + 1u, next_bank, 0u, m_cnt,
                                                fold_scratch, desc_buf, kt, parallel_for, overwrite)) {
                    next_bank.invalidate();
                    return false;
                }
                next_bank.has_written = 1u;
                if (fold_left) {
                    next_bank.cov_lo = run_lo;
                } else {
                    next_bank.cov_hi = run_hi;
                    advanced_hi = true;
                }
                slabs_done_call += eff_blk_slabs;
                slab_budget = (slab_budget > eff_blk_slabs) ? (slab_budget - eff_blk_slabs) : 0u;
            }

            if (!next_bank.has_partial() &&
                next_bank.cov_lo == c_lo && next_bank.cov_hi == c_hi) {
                if (next_bank.has_written == 0u) {
                    zero_bank_planes(next_bank, 0u, m_cnt);
                    next_bank.has_written = 1u;
                }
                next_bank.state = BankState::Ready;
            }
            return true;
        }

        // ---- R2-2A Contiguous Leaf-Range + Zero-FFT Polynomial-Accumulator Pacing (1T, sliding, bank_m == 1) ----
        if (use_leaf_pacing && !next_bank.has_slab_partial()) {
            const uint64_t eff_lo =
                (next_bank.has_poly_partial() && next_bank.partial_dir == 3u)
                    ? next_bank.partial_lo()
                    : next_bank.cov_lo;
            const uint64_t eff_hi =
                (next_bank.has_poly_partial() && next_bank.partial_dir == 4u)
                    ? next_bank.partial_hi()
                    : next_bank.cov_hi;
            const uint64_t rem_left_r = (eff_lo > c_lo) ? (eff_lo - c_lo) : 0u;
            const uint64_t rem_right_r = (c_hi > eff_hi) ? (c_hi - eff_hi) : 0u;
            const uint32_t rem_leaves = static_cast<uint32_t>((rem_left_r + rem_right_r) >> kStreamCosetLogSize);
            const uint32_t leaf_budget = compute_leaf_budget(rem_leaves, rem_after);
            if (leaf_budget == 0u) {
                return true;
            }
            const uint64_t fbs = fold_block_size();
            uint64_t safe_left_guard = 0u;
            if (win_start > 0u && rem_after >= 2u) {
                if (cfg.window_size <= 128u) {
                    if (!high_slide) {
                        safe_left_guard =
                            (rem_after >= 10u)
                                ? (3u * kStreamMinChunkSize)
                                : ((rem_after >= 6u) ? (2u * kStreamMinChunkSize) : kStreamMinChunkSize);
                    } else {
                        safe_left_guard = (rem_after >= 4u) ? (2u * kStreamMinChunkSize) : kStreamMinChunkSize;
                    }
                } else if (high_slide) {
                    safe_left_guard =
                        (rem_after >= 10u)
                            ? (7u * kStreamMinChunkSize)
                            : ((rem_after >= 5u) ? (4u * kStreamMinChunkSize) : kStreamMinChunkSize);
                } else {
                    safe_left_guard = (rem_after >= 7u) ? (2u * kStreamMinChunkSize) : kStreamMinChunkSize;
                }
            }
            const uint64_t safe_c_lo =
                (c_hi - c_lo > safe_left_guard) ? (c_lo + safe_left_guard) : c_hi;
            const bool allow_poly = poly_acc_available() && (evict_rows_used <= evict_row_cap - kStreamCosetSize);
            constexpr uint32_t kFlushCostLeaves = 2u;  // fft_gf16 + xor_buf ≈ 0.36 us ≈ 2 leaf-equivs
            uint32_t budget_rem = leaf_budget;
            uint32_t calls_done = 0u;

            // Step 1: Continue or flush any existing V_4 polynomial-domain partial super-block first!
            if (next_bank.has_poly_partial()) {
                const uint8_t pdir = next_bank.partial_dir;
                const bool direct_in_bank = (next_bank.partial_overwrite != 0u);
                const uint64_t p_lo = next_bank.partial_lo();
                const uint64_t p_hi = next_bank.partial_hi();
                const uint64_t blk_base = p_lo & ~(fbs - 1u);
                if (pdir == 3u) {
                    uint64_t target_lo = (blk_base > c_lo) ? blk_base : c_lo;
                    if (rem_after >= 2u && target_lo < safe_c_lo) {
                        target_lo = safe_c_lo;
                    }
                    if (target_lo >= p_lo) {
                        flush_poly_partial_into_bank(next_bank, kt);
                        const uint32_t fc = direct_in_bank ? 1u : kFlushCostLeaves;
                        budget_rem = (budget_rem > fc) ? (budget_rem - fc) : 0u;
                        ++calls_done;
                    } else {
                        const uint32_t avail_l = static_cast<uint32_t>((p_lo - target_lo) >> kStreamCosetLogSize);
                        const uint32_t fc = direct_in_bank ? 1u : kFlushCostLeaves;
                        const bool would_flush = (avail_l <= budget_rem) && (target_lo == blk_base || target_lo == c_lo);
                        uint32_t take_l = (avail_l < budget_rem) ? avail_l : budget_rem;
                        if (would_flush && avail_l + fc > budget_rem && avail_l > 1u && allow_poly) {
                            take_l = avail_l - 1u;
                        }
                        const uint64_t new_lo = p_lo - (static_cast<uint64_t>(take_l) << kStreamCosetLogSize);
                        if (allow_poly && can_poly_acc_range(new_lo, p_lo)) {
                            const BankOpResult ar =
                                accumulate_poly_range(new_lo, p_lo, next_bank, /*first_acc=*/false, direct_in_bank, kt);
                            if (ar == BankOpResult::FoldError) {
                                return false;
                            }
                            if (ar == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                                return true;
                            }
                            next_bank.partial_slabs_done =
                                static_cast<uint8_t>(next_bank.partial_slabs_done + take_l);
                            budget_rem = (budget_rem > take_l) ? (budget_rem - take_l) : 0u;
                            const bool switch_to_right =
                                (new_lo == safe_c_lo) && (next_bank.cov_hi < c_hi) && (budget_rem >= fc + 2u);
                            if (new_lo == blk_base || new_lo == c_lo || switch_to_right) {
                                flush_poly_partial_into_bank(next_bank, kt);
                                budget_rem = (budget_rem > fc) ? (budget_rem - fc) : 0u;
                            } else {
                                budget_rem = 0u;
                            }
                            ++calls_done;
                        } else {
                            flush_poly_partial_into_bank(next_bank, kt);
                            budget_rem = (budget_rem > fc) ? (budget_rem - fc) : 0u;
                            ++calls_done;
                        }
                    }
                } else {
                    const uint64_t blk_avail = c_hi - blk_base;
                    const uint64_t target_hi = (blk_avail >= fbs) ? (blk_base + fbs) : c_hi;
                    const uint32_t fc = direct_in_bank ? 1u : kFlushCostLeaves;
                    if (p_hi >= target_hi) {
                        if (p_hi == blk_base + fbs) {
                            flush_poly_partial_into_bank(next_bank, kt);
                            budget_rem = (budget_rem > fc) ? (budget_rem - fc) : 0u;
                            ++calls_done;
                        } else {
                            budget_rem = 0u;
                        }
                    } else {
                        const uint32_t avail_l = static_cast<uint32_t>((target_hi - p_hi) >> kStreamCosetLogSize);
                        const bool would_flush = (avail_l <= budget_rem) && (target_hi == blk_base + fbs);
                        uint32_t take_l = (avail_l < budget_rem) ? avail_l : budget_rem;
                        if (would_flush && avail_l + fc > budget_rem && avail_l > 1u && allow_poly) {
                            take_l = avail_l - 1u;
                        }
                        const uint64_t new_hi = p_hi + (static_cast<uint64_t>(take_l) << kStreamCosetLogSize);
                        if (allow_poly && can_poly_acc_range(p_hi, new_hi)) {
                            const BankOpResult ar =
                                accumulate_poly_range(p_hi, new_hi, next_bank, /*first_acc=*/false, direct_in_bank, kt);
                            if (ar == BankOpResult::FoldError) {
                                return false;
                            }
                            if (ar == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                                return true;
                            }
                            next_bank.partial_slabs_done =
                                static_cast<uint8_t>(next_bank.partial_slabs_done + take_l);
                            budget_rem = (budget_rem > take_l) ? (budget_rem - take_l) : 0u;
                            if (new_hi == blk_base + fbs) {
                                flush_poly_partial_into_bank(next_bank, kt);
                                advanced_hi = true;
                                budget_rem = (budget_rem > fc) ? (budget_rem - fc) : 0u;
                            } else {
                                budget_rem = 0u;
                            }
                            ++calls_done;
                        } else {
                            flush_poly_partial_into_bank(next_bank, kt);
                            advanced_hi = true;
                            budget_rem = (budget_rem > fc) ? (budget_rem - fc) : 0u;
                            ++calls_done;
                        }
                    }
                }
            }

            // Step 2: Fold complete or poly-partial super-blocks up to remaining leaf budget!
            while (budget_rem > 0u && !next_bank.has_poly_partial() &&
                   (next_bank.cov_lo > c_lo || next_bank.cov_hi < c_hi)) {
                if (calls_done > 0u && (cfg.window_size <= 128u || !allow_poly)) {
                    break;
                }
                const bool left_avail = (next_bank.cov_lo > c_lo);
                const bool right_avail = (next_bank.cov_hi < c_hi);
                const bool left_is_expiring = left_avail && (next_bank.cov_lo <= safe_c_lo);
                bool fold_left = left_avail;
                if (left_avail && right_avail && left_is_expiring) {
                    fold_left = false;
                } else if (left_avail && !right_avail && left_is_expiring && rem_after >= 2u) {
                    break;
                }

                if (fold_left) {
                    const uint64_t blk_base = (next_bank.cov_lo - 1u) & ~(fbs - 1u);
                    uint64_t full_lo = (blk_base > c_lo) ? blk_base : c_lo;
                    if (rem_after >= 2u && full_lo < safe_c_lo) {
                        full_lo = safe_c_lo;
                    }
                    const uint64_t full_hi = next_bank.cov_lo;
                    const uint32_t avail_l = static_cast<uint32_t>((full_hi - full_lo) >> kStreamCosetLogSize);
                    const bool hits_blk_end = (full_lo == blk_base || full_lo == c_lo);
                    const uint32_t flush_c = (next_bank.has_written == 0u) ? 1u : kFlushCostLeaves;

                    // Full block fits within budget INCLUDING flush cost (prevents 2-flush slot overshoots!),
                    // or left hit safe_c_lo while a growing right block awaits in Step 2!
                    const bool hits_guard_switch =
                        !hits_blk_end && (full_lo == safe_c_lo) && right_avail && (avail_l + flush_c + 2u <= budget_rem);
                    if (avail_l + flush_c <= budget_rem && (hits_blk_end || hits_guard_switch)) {
                        const bool overwrite = (next_bank.has_written == 0u);
                        const BankOpResult fr = fold_subblock_seq_range_into_bank(
                            full_lo, full_hi, next_bank, 0u, m_cnt,
                            fold_scratch, desc_buf, kt, parallel_for, overwrite);
                        if (fr == BankOpResult::FoldError) {
                            return false;
                        }
                        if (fr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                            return true;
                        }
                        next_bank.has_written = 1u;
                        next_bank.cov_lo = full_lo;
                        const uint32_t cost = avail_l + flush_c;
                        budget_rem = (budget_rem > cost) ? (budget_rem - cost) : 0u;
                        ++calls_done;
                    } else {
                        const uint32_t take_l = (avail_l < budget_rem) ? avail_l : budget_rem;
                        const uint64_t run_lo = full_hi - (static_cast<uint64_t>(take_l) << kStreamCosetLogSize);
                        if (allow_poly && can_poly_acc_range(run_lo, full_hi)) {
                            const bool direct_in_bank = (next_bank.has_written == 0u);
                            const BankOpResult ar = accumulate_poly_range(
                                run_lo, full_hi, next_bank, /*first_acc=*/true, direct_in_bank, kt);
                            if (ar == BankOpResult::FoldError) {
                                return false;
                            }
                            if (ar == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                                return true;
                            }
                            next_bank.partial_dir = 3u;
                            next_bank.partial_slabs_done = static_cast<uint8_t>(take_l);
                            next_bank.partial_groups = 0u;
                            next_bank.partial_overwrite = direct_in_bank ? 1u : 0u;
                            budget_rem = 0u;
                            ++calls_done;
                        } else {
                            uint64_t cand_lo = run_lo;
                            if (cand_lo != full_lo) {
                                const uint32_t ci = find_chunk_containing(cand_lo);
                                if (ci < chunk_count) {
                                    const ChunkMeta& cm = chunk_at(ci);
                                    if (cm.base != cand_lo &&
                                        (!cm.is_ifft_valid() || cm.cur_log != kStreamCosetLogSize)) {
                                        cand_lo = full_lo;
                                    }
                                } else {
                                    cand_lo = full_lo;
                                }
                            }
                            const bool overwrite = (next_bank.has_written == 0u);
                            const BankOpResult fr = fold_subblock_seq_range_into_bank(
                                cand_lo, full_hi, next_bank, 0u, m_cnt,
                                fold_scratch, desc_buf, kt, parallel_for, overwrite);
                            if (fr == BankOpResult::FoldError) {
                                return false;
                            }
                            if (fr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                                return true;
                            }
                            next_bank.has_written = 1u;
                            next_bank.cov_lo = cand_lo;
                            budget_rem = 0u;
                            ++calls_done;
                        }
                    }
                } else {
                    const uint64_t blk_base = next_bank.cov_hi & ~(fbs - 1u);
                    const uint64_t blk_avail = c_hi - blk_base;
                    const uint64_t full_lo = next_bank.cov_hi;
                    const uint64_t full_hi = (blk_avail >= fbs) ? (blk_base + fbs) : c_hi;
                    const uint32_t avail_l = static_cast<uint32_t>((full_hi - full_lo) >> kStreamCosetLogSize);
                    const bool hits_blk_end = (full_hi == blk_base + fbs);
                    const uint32_t flush_c = (next_bank.has_written == 0u) ? 1u : kFlushCostLeaves;

                    if (avail_l + flush_c <= budget_rem && hits_blk_end) {
                        const bool overwrite = (next_bank.has_written == 0u);
                        const BankOpResult fr = fold_subblock_seq_range_into_bank(
                            full_lo, full_hi, next_bank, 0u, m_cnt,
                            fold_scratch, desc_buf, kt, parallel_for, overwrite);
                        if (fr == BankOpResult::FoldError) {
                            return false;
                        }
                        if (fr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                            return true;
                        }
                        next_bank.has_written = 1u;
                        next_bank.cov_hi = full_hi;
                        advanced_hi = true;
                        const uint32_t cost = avail_l + flush_c;
                        budget_rem = (budget_rem > cost) ? (budget_rem - cost) : 0u;
                        ++calls_done;
                    } else {
                        const uint32_t take_l = (avail_l < budget_rem) ? avail_l : budget_rem;
                        const uint64_t run_hi = full_lo + (static_cast<uint64_t>(take_l) << kStreamCosetLogSize);
                        if (allow_poly && can_poly_acc_range(full_lo, run_hi)) {
                            const bool direct_in_bank = (next_bank.has_written == 0u);
                            const BankOpResult ar = accumulate_poly_range(
                                full_lo, run_hi, next_bank, /*first_acc=*/true, direct_in_bank, kt);
                            if (ar == BankOpResult::FoldError) {
                                return false;
                            }
                            if (ar == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                                return true;
                            }
                            next_bank.partial_dir = 4u;
                            next_bank.partial_slabs_done = static_cast<uint8_t>(take_l);
                            next_bank.partial_groups = 0u;
                            next_bank.partial_overwrite = direct_in_bank ? 1u : 0u;
                            budget_rem = 0u;
                            ++calls_done;
                        } else {
                            uint64_t cand_hi = run_hi;
                            if (cand_hi != full_hi) {
                                const uint32_t ci = find_chunk_containing(cand_hi - 1u);
                                if (ci < chunk_count) {
                                    const ChunkMeta& cm = chunk_at(ci);
                                    if (cm.base + cm.size != cand_hi &&
                                        (!cm.is_ifft_valid() || cm.cur_log != kStreamCosetLogSize)) {
                                        cand_hi = full_hi;
                                    }
                                } else {
                                    cand_hi = full_hi;
                                }
                            }
                            const bool overwrite = (next_bank.has_written == 0u);
                            const BankOpResult fr = fold_subblock_seq_range_into_bank(
                                full_lo, cand_hi, next_bank, 0u, m_cnt,
                                fold_scratch, desc_buf, kt, parallel_for, overwrite);
                            if (fr == BankOpResult::FoldError) {
                                return false;
                            }
                            if (fr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                                return true;
                            }
                            next_bank.has_written = 1u;
                            next_bank.cov_hi = cand_hi;
                            advanced_hi = true;
                            budget_rem = 0u;
                            ++calls_done;
                        }
                    }
                }
            }

            if (!active_right_deferred && !next_bank.has_partial() &&
                next_bank.cov_lo == c_lo && next_bank.cov_hi == c_hi) {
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
            return true;
        }

        // ---- Standard Super-Block Path (MTU, 4T, Multi-Repair Batch, or rem_after == 0) ----
        if (defer_if_slack && rem_after > 0u && rem_after >= rem_folds) {
            return true;
        }

        // R2-2A: Flush any live V_4 polynomial-domain partial block FIRST (absorbing same-block leaves!)
        // BEFORE checking the rem_after == 0 rebuild heuristic so accumulated work is never discarded!
        uint32_t partial_blocks_done = 0u;
        if (next_bank.has_poly_partial()) {
            const BankOpResult pr = complete_poly_partial_into_bank(
                next_bank, c_lo, c_hi, kt, parallel_for, &advanced_hi);
            if (pr == BankOpResult::FoldError) {
                return false;
            }
            if (pr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                return true;
            }
            partial_blocks_done = 1u;
        }

        const uint64_t rem_left_std = (next_bank.cov_lo > c_lo) ? (next_bank.cov_lo - c_lo) : 0u;
        const uint64_t rem_right_std = (c_hi > next_bank.cov_hi) ? (c_hi - next_bank.cov_hi) : 0u;
        const uint32_t rem_folds_pre =
            count_superblocks_in_range(c_lo, next_bank.cov_lo) +
            count_superblocks_in_range(next_bank.cov_hi, c_hi);

        // P1-4 + P1-6: Gate the entire rem_after == 0 rebuild fallback on rem_folds >= 2u
        // (including has_written == 0 after drain_evict reset!) and strict `>` 50% so
        // exact-50% batch-64 rollovers AND single-remaining-block rollovers finish cleanly!
        if (rem_after == 0u && rem_folds_pre >= 2u &&
            (next_bank.has_written == 0u ||
             (rem_left_std + rem_right_std) * 2u > (c_hi - c_lo))) {
            next_bank.invalidate();
            return rebuild_bank_full(next_bank, next_base_batch,
                                     fold_scratch, desc_buf, kt, parallel_for);
        }

        // Finish any in-progress C2 partial-slab block synchronously before whole-block folds!
        if (next_bank.has_slab_partial()) {
            const uint8_t pdir = next_bank.partial_dir;
            const BankOpResult pr = advance_partial_slab_block(
                next_bank, 0u, m_cnt, /*max_slabs=*/0u, fold_scratch, desc_buf, kt, parallel_for);
            if (pr == BankOpResult::FoldError) {
                return false;
            }
            if (pr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                return true;
            }
            if (pdir == 2u) {
                advanced_hi = true;
            }
            partial_blocks_done = 1u;
        }

        const uint32_t rem_folds_after =
            count_superblocks_in_range(c_lo, next_bank.cov_lo) +
            count_superblocks_in_range(next_bank.cov_hi, c_hi);

        uint32_t fold_budget = 1u;
        if (rem_after == 0u) {
            fold_budget = rem_folds_after;
        } else if (emitted_in_call == 1u) {
            // P1-4: exact singleton budget ceil(F / (rem_after + 1)).
            fold_budget = (rem_folds + rem_after) / (rem_after + 1u);
            fold_budget = (fold_budget > partial_blocks_done) ? (fold_budget - partial_blocks_done) : 0u;
        } else {
            const uint32_t hi_rem = started_now
                                        ? ((rem_before < threshold) ? rem_before : threshold)
                                        : rem_before;
            const uint32_t credited = (hi_rem > rem_after) ? (hi_rem - rem_after) : 1u;
            fold_budget = static_cast<uint32_t>(
                (static_cast<uint64_t>(rem_folds) * static_cast<uint64_t>(credited) + hi_rem - 1u) / hi_rem);
            fold_budget = (fold_budget > partial_blocks_done) ? (fold_budget - partial_blocks_done) : 0u;
        }
        if (partial_blocks_done == 0u && fold_budget == 0u && rem_folds_after > 0u) {
            fold_budget = 1u;
        }
        if (fold_budget > rem_folds_after) {
            fold_budget = rem_folds_after;
        }

        // Fold ONE complete super-block run per budget unit with C3 expiring-left-edge avoidance.
        // At rem_after == 0, align to fold_block_size() so W <= 128 fuses all remaining leaves in ONE fft!
        const uint64_t step_blk_sz = (rem_after == 0u) ? fold_block_size() : eff_max_chunk;
        for (uint32_t done = 0u; done < fold_budget; ++done) {
            const bool left_avail = (next_bank.cov_lo > c_lo);
            const bool right_avail = (next_bank.cov_hi < c_hi);
            if (!left_avail && !right_avail) {
                break;
            }
            const bool left_is_expiring =
                left_avail && ((next_bank.cov_lo - c_lo) <= 2u * kStreamMinChunkSize);
            bool fold_left = left_avail;
            if (left_avail && right_avail && left_is_expiring) {
                fold_left = false;
            } else if (left_avail && !right_avail && left_is_expiring && rem_after >= 2u) {
                break;
            }

            if (fold_left) {
                const uint64_t blk_base = (next_bank.cov_lo - 1u) & ~(step_blk_sz - 1u);
                const uint64_t run_lo = (blk_base > c_lo) ? blk_base : c_lo;
                try_promote_ending_at(next_bank.cov_lo, run_lo, kt, &parallel_for);
                const bool overwrite = (next_bank.has_written == 0u);
                const BankOpResult fr = fold_subblock_seq_range_into_bank(
                    run_lo, next_bank.cov_lo, next_bank, 0u, m_cnt,
                    fold_scratch, desc_buf, kt, parallel_for, overwrite);
                if (fr == BankOpResult::FoldError) {
                    return false;
                }
                if (fr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                    return true;
                }
                next_bank.has_written = 1u;
                next_bank.cov_lo = run_lo;
            } else {
                const uint64_t blk_base = next_bank.cov_hi & ~(step_blk_sz - 1u);
                const uint64_t blk_avail = c_hi - blk_base;
                const uint64_t run_hi = (blk_avail >= step_blk_sz) ? (blk_base + step_blk_sz) : c_hi;
                const uint32_t idx_lo = find_chunk_starting_at(next_bank.cov_hi);
                if (idx_lo < chunk_count) {
                    try_promote_at_start(idx_lo, run_hi, kt, &parallel_for);
                }
                const bool overwrite = (next_bank.has_written == 0u);
                const BankOpResult fr = fold_subblock_seq_range_into_bank(
                    next_bank.cov_hi, run_hi, next_bank, 0u, m_cnt,
                    fold_scratch, desc_buf, kt, parallel_for, overwrite);
                if (fr == BankOpResult::FoldError) {
                    return false;
                }
                if (fr == BankOpResult::DriftInvalidated || next_bank.state != BankState::Building) {
                    return true;
                }
                next_bank.has_written = 1u;
                next_bank.cov_hi = run_hi;
                advanced_hi = true;
            }
        }

        if (!next_bank.has_partial() &&
            next_bank.cov_lo == c_lo && next_bank.cov_hi == c_hi) {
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
        return true;
    }

    // P1-R2-1: O(1) inline fast-skip check proving zero bank folds can execute during
    // a cross-coset emit_repair_batch(start_rseq, count) call (~3 ns, 0 weight work!).
    [[nodiscard]] bool multi_batch_is_fold_free(uint64_t start_rseq, uint32_t count) const noexcept {
        if (chunks_empty()) {
            return true;
        }
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        if (active_bank.state != BankState::Ready ||
            active_bank.cov_lo != c_lo || active_bank.cov_hi != c_hi) {
            return false;
        }
        const uint64_t first_batch = start_rseq >> kStreamCosetLogSize;
        const uint64_t last_rseq = start_rseq + static_cast<uint64_t>(count - 1u);
        const uint64_t last_batch = last_rseq >> kStreamCosetLogSize;
        if (first_batch < active_bank.base_batch_id ||
            last_batch >= active_bank.base_batch_id + active_bank.num_cosets) {
            return false;
        }
        if (!use_next_bank ||
            active_bank.num_cosets > kMaxCosetBatchId - active_bank.base_batch_id) {
            return true;
        }
        const uint64_t next_base = active_bank.base_batch_id + active_bank.num_cosets;
        if (next_bank.state == BankState::Ready &&
            next_bank.base_batch_id == next_base &&
            next_bank.cov_lo == c_lo && next_bank.cov_hi == c_hi) {
            return true;
        }
        if (next_bank.state == BankState::Empty) {
            const uint64_t active_end_rseq = next_base << kStreamCosetLogSize;
            assert(last_rseq < active_end_rseq);
            const uint64_t min_rem_after = (active_end_rseq - 1u) - last_rseq;
            if (min_rem_after >= compute_pacing_threshold(c_lo, c_hi)) {
                return true;
            }
        }
        return false;
    }

    // P1-2 / P1-R2-1 / P1-R2-2: Multi-coset weight preflight when emit_repair_batch spans
    // > 1 coset batch and at least one bank fold can execute:
    //   - Skips already-Ready active_bank batches covering [c_lo, c_hi) (P1-R2-1)
    //   - Computes exact bank-aligned horizon stepping by bank_m through final_active_end
    //     and covers the FULL trailing next_bank [final_active_end .. final_active_end + bank_m - 1]
    //     whenever pacing can trigger (P1-R2-2)!
    [[nodiscard]] CHEETAH_STREAM_NOINLINE bool preflight_multi_batch_weights(uint64_t start_rseq,
                                                                             uint32_t count,
                                                                             const KernelTable& kt,
                                                                             const ParallelForFn& parallel_for) noexcept {
        if (chunks_empty()) {
            return true;
        }
        const uint64_t c_lo = committed_lo();
        const uint64_t c_hi = committed_hi();
        const uint64_t first_batch = start_rseq >> kStreamCosetLogSize;
        const uint64_t last_rseq = start_rseq + static_cast<uint64_t>(count - 1u);
        const uint64_t last_batch = last_rseq >> kStreamCosetLogSize;
        if (last_batch <= first_batch) {
            return true;
        }

        auto advance_to_final_end = [this, last_batch](uint64_t base, uint8_t m0) noexcept -> uint64_t {
            uint64_t cur = base;
            uint8_t m = m0;
            for (;;) {
                if (m > kMaxCosetBatchId - cur) {
                    return kMaxCosetBatchId + 1u;
                }
                const uint64_t next_b = cur + m;
                if (next_b > last_batch) {
                    return next_b;
                }
                cur = next_b;
                const uint64_t avail = (kMaxCosetBatchId - cur) + 1u;
                m = (avail < bank_m) ? static_cast<uint8_t>(avail) : bank_m;
            }
        };

        const bool active_ready_exact =
            (active_bank.state == BankState::Ready &&
             active_bank.cov_lo == c_lo && active_bank.cov_hi == c_hi);
        const bool active_covers_first =
            (active_bank.state != BankState::Empty &&
             first_batch >= active_bank.base_batch_id &&
             first_batch < active_bank.base_batch_id + active_bank.num_cosets);
        const bool next_covers_first =
            (use_next_bank && next_bank.state != BankState::Empty &&
             first_batch >= next_bank.base_batch_id &&
             first_batch < next_bank.base_batch_id + next_bank.num_cosets);

        const uint32_t pacing_thresh = use_next_bank ? compute_pacing_threshold(c_lo, c_hi) : 0u;
        auto horizon_for_active_end = [&](uint64_t cand_end, bool allow_existing_ready_next) noexcept -> uint64_t {
            uint64_t h = (cand_end > 0u) ? (cand_end - 1u) : last_batch;
            if (use_next_bank && cand_end <= kMaxCosetBatchId) {
                const uint64_t active_end_rseq = cand_end << kStreamCosetLogSize;
                const bool cand_next_ready =
                    allow_existing_ready_next &&
                    (next_bank.state == BankState::Ready &&
                     next_bank.base_batch_id == cand_end &&
                     next_bank.cov_lo == c_lo && next_bank.cov_hi == c_hi);
                const bool cand_next_idle =
                    allow_existing_ready_next &&
                    (next_bank.state == BankState::Empty) &&
                    (last_rseq < active_end_rseq) &&
                    ((active_end_rseq - 1u) - last_rseq >= pacing_thresh);
                if (!cand_next_ready && !cand_next_idle) {
                    const uint64_t avail_n = (kMaxCosetBatchId - cand_end) + 1u;
                    const uint64_t nm = (avail_n < bank_m) ? avail_n : static_cast<uint64_t>(bank_m);
                    h = cand_end + (nm - 1u);
                }
            }
            return h;
        };

        uint64_t start_check_batch = first_batch;
        uint64_t end_batch = last_batch;
        if (active_ready_exact && active_covers_first) {
            if (active_bank.num_cosets > kMaxCosetBatchId - active_bank.base_batch_id) {
                return true;
            }
            const uint64_t active_end0 = active_bank.base_batch_id + active_bank.num_cosets;
            start_check_batch = active_end0;
            const uint64_t end_a = advance_to_final_end(active_bank.base_batch_id, active_bank.num_cosets);
            end_batch = horizon_for_active_end(end_a, end_a == active_end0);
        } else {
            const uint64_t avail0 = (kMaxCosetBatchId - first_batch) + 1u;
            const uint8_t m0 = (avail0 < bank_m) ? static_cast<uint8_t>(avail0) : bank_m;
            end_batch = horizon_for_active_end(advance_to_final_end(first_batch, m0), false);
            if (active_covers_first) {
                const uint64_t live_a = active_bank.base_batch_id + active_bank.live_first;
                if (live_a < start_check_batch) {
                    start_check_batch = live_a;
                }
                const uint64_t end_a = advance_to_final_end(active_bank.base_batch_id, active_bank.num_cosets);
                const uint64_t ha = horizon_for_active_end(end_a, false);
                if (ha > end_batch) {
                    end_batch = ha;
                }
            } else if (next_covers_first) {
                const uint64_t live_n = next_bank.base_batch_id + next_bank.live_first;
                if (live_n < start_check_batch) {
                    start_check_batch = live_n;
                }
                const uint64_t end_n = advance_to_final_end(next_bank.base_batch_id, next_bank.num_cosets);
                const uint64_t hn = horizon_for_active_end(end_n, false);
                if (hn > end_batch) {
                    end_batch = hn;
                }
            }
        }
        if (start_check_batch > end_batch) {
            return true;
        }
        // In GF16 parity anchors repeat mod 2048; cap redundant full-period checks on huge batches.
        if (cfg.parity_field == StreamParityField::GF16 && end_batch - start_check_batch >= 2048u) {
            end_batch = start_check_batch + 2047u;
        }

        const bool use_zm_curlog4 = !parallel_for.enabled();
        uint64_t bid = start_check_batch;
        while (bid <= end_batch) {
            CosetBank tmp_bank{};
            init_bank_anchors(tmp_bank, bid);
            const uint64_t rem_b = (end_batch - bid) + 1u;
            const uint32_t m_cnt =
                (rem_b < tmp_bank.num_cosets) ? static_cast<uint32_t>(rem_b) : static_cast<uint32_t>(tmp_bank.num_cosets);

            uint32_t ci = 0u;
            while (ci < chunk_count) {
                FoldPiece pieces[kStreamCosetSize]{};
                uint32_t total_groups = 0u;
                const uint32_t p_cnt =
                    collect_chunk_superblock_run(ci, chunk_count, use_zm_curlog4, pieces, &total_groups);
                if (p_cnt == 0u) {
                    break;
                }
                if (cfg.parity_field == StreamParityField::GF16) {
                    uint16_t h16[kMaxBankCosets];
                    uint16_t mat16[kMaxBankCosets * kStreamCosetSize];
                    if (!compute_superblock_run_weights_gf16(pieces, p_cnt, total_groups,
                                                             tmp_bank, 0u, m_cnt, kt, h16, mat16)) {
                        invalidate_all_banks();
                        return false;
                    }
                } else {
                    uint32_t h32[kMaxBankCosets];
                    uint32_t mat32[kMaxBankCosets * kStreamCosetSize];
                    if (!compute_superblock_run_weights_gf32(pieces, p_cnt, total_groups,
                                                             tmp_bank, 0u, m_cnt, kt, h32, mat32)) {
                        invalidate_all_banks();
                        return false;
                    }
                }
                ci += p_cnt;
            }
            // P1-R3-2 / P0-R4-1: Also verify every reachable aligned dyadic shape g in [4..max_g]
            // inside each committed super-block slice [sb_lo, sb_hi) of [c_lo, c_hi), using wrap-safe
            // difference bounds (`c_hi - sb_base`) and `uint32_t` block-relative offsets [0..256]
            // so arithmetic stays overflow-free up through kStreamMaxSequence!
            const uint32_t max_g = floor_log2(eff_max_chunk);
            if (max_g > kStreamCosetLogSize) {
                const uint64_t sb_mask = ~static_cast<uint64_t>(eff_max_chunk - 1u);
                for (uint64_t sb_lo = c_lo; sb_lo < c_hi;) {
                    const uint64_t sb_base = sb_lo & sb_mask;
                    const uint64_t sb_avail = c_hi - sb_base;
                    const uint64_t sb_hi =
                        (sb_avail >= eff_max_chunk) ? (sb_base + eff_max_chunk) : c_hi;
                    const uint32_t rel_lo = static_cast<uint32_t>(sb_lo - sb_base);
                    const uint32_t rel_hi = static_cast<uint32_t>(sb_hi - sb_base);
                    const uint32_t block_coord = chunk_block_coord(sb_lo);
                    for (uint32_t a = 0u; a < m_cnt; ++a) {
                        const uint32_t anc = tmp_bank.anchor_coords[a];
                        const uint32_t h_B_coord = anc ^ block_coord;
                        const uint32_t s4_B = eval_s_omega_baseline(kStreamCosetLogSize, h_B_coord);
                        const uint32_t s4_B_eff =
                            (cfg.parity_field == StreamParityField::GF16)
                                ? static_cast<uint32_t>(static_cast<uint16_t>(s4_B))
                                : s4_B;
                        if (s4_B_eff == 0u) {
                            invalidate_all_banks();
                            return false;
                        }
                        for (uint32_t g = kStreamCosetLogSize; g <= max_g; ++g) {
                            const uint32_t g_sz = uint32_t{1u} << g;
                            const uint32_t g_mask = g_sz - 1u;
                            const uint32_t off0 = (rel_lo + g_mask) & ~g_mask;
                            if (off0 + g_sz > rel_hi) {
                                break;
                            }
                            for (uint32_t off = off0; off + g_sz <= rel_hi; off += g_sz) {
                                const uint32_t h_c_coord =
                                    anc ^ stream_source_coord(sb_base + static_cast<uint64_t>(off));
                                if (cfg.parity_field == StreamParityField::GF16) {
                                    uint16_t tmp_w16[kStreamCosetSize];
                                    if (!compute_fold_weights_gf16(g, h_c_coord, h_B_coord, tmp_w16)) {
                                        invalidate_all_banks();
                                        return false;
                                    }
                                } else {
                                    uint32_t tmp_w32[kStreamCosetSize];
                                    if (!compute_fold_weights_gf32(g, h_c_coord, h_B_coord, tmp_w32)) {
                                        invalidate_all_banks();
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                    sb_lo = sb_hi;
                }
            }
            if (m_cnt > kMaxCosetBatchId - bid) {
                break;
            }
            bid += m_cnt;
        }
        return true;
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

    // W-5 E1 (P1-5): Field-specific NOINLINE tiny-window direct-Cauchy batch emitters (W <= 128 && S <= 128).
    // Both tmp_planes and the 4x128 Cauchy matrix `mat` are carved from scratch so stack frames
    // stay <= 2.8 KiB (GF16) and <= 5.0 KiB (GF32) across GCC/Clang -O3 and -O0!
    CHEETAH_STREAM_NOINLINE
    void emit_tiny_direct_cauchy_gf16(uint32_t count,
                                      uint8_t* const* out_data_ptrs,
                                      RepairHeader* out_hdrs,
                                      uint8_t* const tmp_planes[2],
                                      uint16_t* mat) noexcept {
        assert(tiny_direct_cauchy && cfg.parity_field == StreamParityField::GF16);
        assert(count >= 1u && win_end > win_start);
        const uint32_t n = static_cast<uint32_t>(win_end - win_start);
        assert(n >= 1u && n <= 128u);

        const KernelTable& kt = get_kernels();
        const uint16_t hdr_flags = stream_parity_field_flags(StreamParityField::GF16);
        const bool direct_wire = ((plane_bytes & 31u) == 0u);
        const size_t eval_bytes = direct_wire ? plane_bytes : align_up(plane_bytes, size_t{32u});
        assert(eval_bytes <= active_bytes && eval_bytes <= plane_stride);

        const uint32_t s0 = static_cast<uint32_t>(win_start & ring_mask);
        const uint32_t first_n = (ring_cap - s0 < n) ? (ring_cap - s0) : n;
        const uint32_t second_n = n - first_n;
        const uint64_t start_rseq = repair_seq;

        const uint8_t* src_p0[128];
        const uint8_t* src_p1[128];
        const uint8_t* r0 = ring_planes[0] + static_cast<size_t>(s0) * plane_stride;
        const uint8_t* r1 = ring_planes[1] + static_cast<size_t>(s0) * plane_stride;
        for (uint32_t c = 0u; c < first_n; ++c) {
            src_p0[c] = r0 + static_cast<size_t>(c) * plane_stride;
            src_p1[c] = r1 + static_cast<size_t>(c) * plane_stride;
        }
        for (uint32_t c = 0u; c < second_n; ++c) {
            src_p0[first_n + c] = ring_planes[0] + static_cast<size_t>(c) * plane_stride;
            src_p1[first_n + c] = ring_planes[1] + static_cast<size_t>(c) * plane_stride;
        }
        const ConstPlaneRows src_rows = make_const_plane_rows2(src_p0, src_p1);
        const uint16_t* const y16 = aux_buf.tiny_y.y16;
        const uint16_t* const y_a = y16 + s0;

        uint32_t rcoords[kTinyBatchRows];
        uint8_t* dst_p0[kTinyBatchRows];
        uint8_t* dst_p1[kTinyBatchRows];

        uint32_t emitted = 0u;
        while (emitted < count) {
            const uint32_t rem = count - emitted;
            const uint32_t take = (rem < kTinyBatchRows) ? rem : kTinyBatchRows;
            const uint64_t chunk_rseq = start_rseq + emitted;

            for (uint32_t r = 0u; r < take; ++r) {
                const uint32_t rc = stream_repair_coord(chunk_rseq + r, StreamParityField::GF16, cfg.key_seed);
                rcoords[r] = rc;
                const uint16_t x_r = omega16(static_cast<uint16_t>(rc));
                uint16_t* const row_m = mat + static_cast<size_t>(r) * n;
                for (uint32_t c = 0u; c < first_n; ++c) {
                    const uint16_t d = static_cast<uint16_t>(x_r ^ y_a[c]);
                    assert(d != 0u);
                    row_m[c] = d;
                }
                for (uint32_t c = 0u; c < second_n; ++c) {
                    const uint16_t d = static_cast<uint16_t>(x_r ^ y16[c]);
                    assert(d != 0u);
                    row_m[first_n + c] = d;
                }
                if (direct_wire) {
                    dst_p0[r] = out_data_ptrs[emitted + r];
                    dst_p1[r] = out_data_ptrs[emitted + r] + plane_bytes;
                } else {
                    const size_t t_off = static_cast<size_t>(r) * plane_stride;
                    dst_p0[r] = tmp_planes[0] + t_off;
                    dst_p1[r] = tmp_planes[1] + t_off;
                }
            }

            kt.batch_inv_gf16(mat, mat, static_cast<size_t>(take) * n);
            const PlaneRows dst_rows = make_plane_rows2(dst_p0, dst_p1);
            kt.matmul_gf16(dst_rows, take, src_rows, n, mat, 0u, eval_bytes, /*accumulate=*/false);

            for (uint32_t r = 0u; r < take; ++r) {
                if (!direct_wire) {
                    uint8_t* const wire = out_data_ptrs[emitted + r];
                    std::memcpy(wire, dst_p0[r], plane_bytes);
                    std::memcpy(wire + plane_bytes, dst_p1[r], plane_bytes);
                }
                out_hdrs[emitted + r] = RepairHeader{
                    win_start,
                    win_end,
                    chunk_rseq + r,
                    rcoords[r],
                    hdr_flags,
                    0u,
                };
            }
            emitted += take;
        }

        if (static_cast<uint64_t>(count - 1u) == std::numeric_limits<uint64_t>::max() - start_rseq) {
            repair_seq = std::numeric_limits<uint64_t>::max();
            repair_exhausted = true;
        } else {
            repair_seq = start_rseq + count;
        }
    }

    CHEETAH_STREAM_NOINLINE
    void emit_tiny_direct_cauchy_gf32(uint32_t count,
                                      uint8_t* const* out_data_ptrs,
                                      RepairHeader* out_hdrs,
                                      uint8_t* const tmp_planes[4],
                                      uint32_t* mat) noexcept {
        assert(tiny_direct_cauchy && cfg.parity_field == StreamParityField::GF32);
        assert(count >= 1u && win_end > win_start);
        const uint32_t n = static_cast<uint32_t>(win_end - win_start);
        assert(n >= 1u && n <= 128u);

        const KernelTable& kt = get_kernels();
        const uint16_t hdr_flags = stream_parity_field_flags(StreamParityField::GF32);
        const bool direct_wire = ((plane_bytes & 31u) == 0u);
        const size_t eval_bytes = direct_wire ? plane_bytes : align_up(plane_bytes, size_t{32u});
        assert(eval_bytes <= active_bytes && eval_bytes <= plane_stride);

        const uint32_t s0 = static_cast<uint32_t>(win_start & ring_mask);
        const uint32_t first_n = (ring_cap - s0 < n) ? (ring_cap - s0) : n;
        const uint32_t second_n = n - first_n;
        const uint64_t start_rseq = repair_seq;

        const uint8_t* src_p0[128];
        const uint8_t* src_p1[128];
        const uint8_t* src_p2[128];
        const uint8_t* src_p3[128];
        const uint8_t* r0 = ring_planes[0] + static_cast<size_t>(s0) * plane_stride;
        const uint8_t* r1 = ring_planes[1] + static_cast<size_t>(s0) * plane_stride;
        const uint8_t* r2 = ring_planes[2] + static_cast<size_t>(s0) * plane_stride;
        const uint8_t* r3 = ring_planes[3] + static_cast<size_t>(s0) * plane_stride;
        for (uint32_t c = 0u; c < first_n; ++c) {
            const size_t off = static_cast<size_t>(c) * plane_stride;
            src_p0[c] = r0 + off;
            src_p1[c] = r1 + off;
            src_p2[c] = r2 + off;
            src_p3[c] = r3 + off;
        }
        for (uint32_t c = 0u; c < second_n; ++c) {
            const size_t off = static_cast<size_t>(c) * plane_stride;
            src_p0[first_n + c] = ring_planes[0] + off;
            src_p1[first_n + c] = ring_planes[1] + off;
            src_p2[first_n + c] = ring_planes[2] + off;
            src_p3[first_n + c] = ring_planes[3] + off;
        }
        const ConstPlaneRows src_rows = make_const_plane_rows4(src_p0, src_p1, src_p2, src_p3);
        const uint32_t* const y32 = aux_buf.tiny_y.y32;
        const uint32_t* const y_a = y32 + s0;

        uint32_t rcoords[kTinyBatchRows];
        uint8_t* dst_p0[kTinyBatchRows];
        uint8_t* dst_p1[kTinyBatchRows];
        uint8_t* dst_p2[kTinyBatchRows];
        uint8_t* dst_p3[kTinyBatchRows];

        uint32_t emitted = 0u;
        while (emitted < count) {
            const uint32_t rem = count - emitted;
            const uint32_t take = (rem < kTinyBatchRows) ? rem : kTinyBatchRows;
            const uint64_t chunk_rseq = start_rseq + emitted;

            for (uint32_t r = 0u; r < take; ++r) {
                const uint32_t rc = stream_repair_coord(chunk_rseq + r, StreamParityField::GF32, cfg.key_seed);
                rcoords[r] = rc;
                const uint32_t x_r = omega32(rc);
                uint32_t* const row_m = mat + static_cast<size_t>(r) * n;
                for (uint32_t c = 0u; c < first_n; ++c) {
                    const uint32_t d = x_r ^ y_a[c];
                    assert(d != 0u);
                    row_m[c] = d;
                }
                for (uint32_t c = 0u; c < second_n; ++c) {
                    const uint32_t d = x_r ^ y32[c];
                    assert(d != 0u);
                    row_m[first_n + c] = d;
                }
                if (direct_wire) {
                    uint8_t* const wire = out_data_ptrs[emitted + r];
                    dst_p0[r] = wire;
                    dst_p1[r] = wire + plane_bytes;
                    dst_p2[r] = wire + 2u * plane_bytes;
                    dst_p3[r] = wire + 3u * plane_bytes;
                } else {
                    const size_t t_off = static_cast<size_t>(r) * plane_stride;
                    dst_p0[r] = tmp_planes[0] + t_off;
                    dst_p1[r] = tmp_planes[1] + t_off;
                    dst_p2[r] = tmp_planes[2] + t_off;
                    dst_p3[r] = tmp_planes[3] + t_off;
                }
            }

            kt.batch_inv_gf32(mat, mat, static_cast<size_t>(take) * n);
            const PlaneRows dst_rows = make_plane_rows4(dst_p0, dst_p1, dst_p2, dst_p3);
            kt.matmul_gf32(dst_rows, take, src_rows, n, mat, 0u, eval_bytes, /*accumulate=*/false);

            for (uint32_t r = 0u; r < take; ++r) {
                if (!direct_wire) {
                    uint8_t* const wire = out_data_ptrs[emitted + r];
                    std::memcpy(wire, dst_p0[r], plane_bytes);
                    std::memcpy(wire + plane_bytes, dst_p1[r], plane_bytes);
                    std::memcpy(wire + 2u * plane_bytes, dst_p2[r], plane_bytes);
                    std::memcpy(wire + 3u * plane_bytes, dst_p3[r], plane_bytes);
                }
                out_hdrs[emitted + r] = RepairHeader{
                    win_start,
                    win_end,
                    chunk_rseq + r,
                    rcoords[r],
                    hdr_flags,
                    0u,
                };
            }
            emitted += take;
        }

        if (static_cast<uint64_t>(count - 1u) == std::numeric_limits<uint64_t>::max() - start_rseq) {
            repair_seq = std::numeric_limits<uint64_t>::max();
            repair_exhausted = true;
        } else {
            repair_seq = start_rseq + count;
        }
    }

    // C5: Rate-sensitive raw-start W <= 128 direct-Cauchy singleton emitters for S > 128.
    // Reuses fold_scratch (row 0 = optional staging row, row 1+ = 1x128 Cauchy matrix) with +0 B
    // workspace/scratch, full arbitrary odd-S support, and optional 4T byte-slab parallelism!
    CHEETAH_STREAM_NOINLINE
    void emit_hybrid_direct_singleton_gf16(uint8_t* out_data,
                                           RepairHeader* out_hdr,
                                           uint8_t* const fold_scratch[4],
                                           const ParallelForFn& parallel_for) noexcept {
        assert(!tiny_direct_cauchy && cfg.window_size <= 128u && cfg.parity_field == StreamParityField::GF16);
        assert(win_end > win_start);
        const uint32_t n = static_cast<uint32_t>(win_end - win_start);
        assert(n >= 1u && n <= 128u);

        const KernelTable& kt = get_kernels();
        const bool direct_wire = ((plane_bytes & 31u) == 0u);
        const size_t eval_bytes = direct_wire ? plane_bytes : align_up(plane_bytes, size_t{32u});
        assert(eval_bytes <= active_bytes && eval_bytes <= plane_stride);
        assert(static_cast<size_t>(kStreamCosetSize - 1u) * plane_stride >= 128u * sizeof(uint16_t));

        const uint32_t s0 = static_cast<uint32_t>(win_start & ring_mask);
        const uint32_t first_n = (ring_cap - s0 < n) ? (ring_cap - s0) : n;
        const uint32_t second_n = n - first_n;

        const uint8_t* src_p0[128];
        const uint8_t* src_p1[128];
        const uint8_t* r0 = ring_planes[0] + static_cast<size_t>(s0) * plane_stride;
        const uint8_t* r1 = ring_planes[1] + static_cast<size_t>(s0) * plane_stride;
        for (uint32_t c = 0u; c < first_n; ++c) {
            const size_t off = static_cast<size_t>(c) * plane_stride;
            src_p0[c] = r0 + off;
            src_p1[c] = r1 + off;
        }
        for (uint32_t c = 0u; c < second_n; ++c) {
            const size_t off = static_cast<size_t>(c) * plane_stride;
            src_p0[first_n + c] = ring_planes[0] + off;
            src_p1[first_n + c] = ring_planes[1] + off;
        }
        const ConstPlaneRows src_rows = make_const_plane_rows2(src_p0, src_p1);

        const uint64_t rseq = repair_seq;
        const uint32_t rc = stream_repair_coord(rseq, StreamParityField::GF16, cfg.key_seed);
        const uint16_t x_r = omega16(static_cast<uint16_t>(rc));
        uint16_t* const mat = ::new (static_cast<void*>(fold_scratch[0] + plane_stride)) uint16_t[n];
        for (uint32_t c = 0u; c < n; ++c) {
            const uint16_t d = static_cast<uint16_t>(x_r ^ stream_source_elem_gf16(win_start + c));
            assert(d != 0u);
            mat[c] = d;
        }
        kt.batch_inv_gf16(mat, mat, n);

        uint8_t* dst_p0[1];
        uint8_t* dst_p1[1];
        if (direct_wire) {
            dst_p0[0] = out_data;
            dst_p1[0] = out_data + plane_bytes;
        } else {
            dst_p0[0] = fold_scratch[0];
            dst_p1[0] = fold_scratch[1];
        }
        const PlaneRows dst_rows = make_plane_rows2(dst_p0, dst_p1);

        const size_t num_tasks = choose_slab_tasks(n, plane_count, eval_bytes, parallel_for);
        if (num_tasks >= 2u) {
            const size_t total_lines = eval_bytes / kCacheLineBytes;
            const size_t q_lines = total_lines / num_tasks;
            const size_t r_lines = total_lines % num_tasks;
            auto task_byte_offset = [num_tasks, eval_bytes, q_lines, r_lines](size_t t) noexcept -> size_t {
                if (t >= num_tasks) {
                    return eval_bytes;
                }
                const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
                return line * kCacheLineBytes;
            };
            parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                const size_t b_begin = task_byte_offset(t_begin);
                const size_t b_end = task_byte_offset(t_end);
                if (b_begin < b_end) {
                    kt.matmul_gf16(dst_rows, 1u, src_rows, n, mat, b_begin, b_end, /*accumulate=*/false);
                }
            });
        } else {
            kt.matmul_gf16(dst_rows, 1u, src_rows, n, mat, 0u, eval_bytes, /*accumulate=*/false);
        }

        if (!direct_wire) {
            std::memcpy(out_data, dst_p0[0], plane_bytes);
            std::memcpy(out_data + plane_bytes, dst_p1[0], plane_bytes);
        }
        *out_hdr = RepairHeader{
            win_start,
            win_end,
            rseq,
            rc,
            stream_parity_field_flags(StreamParityField::GF16),
            0u,
        };
        if (rseq == std::numeric_limits<uint64_t>::max()) {
            repair_seq = std::numeric_limits<uint64_t>::max();
            repair_exhausted = true;
        } else {
            repair_seq = rseq + 1u;
        }
    }

    CHEETAH_STREAM_NOINLINE
    void emit_hybrid_direct_singleton_gf32(uint8_t* out_data,
                                           RepairHeader* out_hdr,
                                           uint8_t* const fold_scratch[4],
                                           const ParallelForFn& parallel_for) noexcept {
        assert(!tiny_direct_cauchy && cfg.window_size <= 128u && cfg.parity_field == StreamParityField::GF32);
        assert(win_end > win_start);
        const uint32_t n = static_cast<uint32_t>(win_end - win_start);
        assert(n >= 1u && n <= 128u);

        const KernelTable& kt = get_kernels();
        const bool direct_wire = ((plane_bytes & 31u) == 0u);
        const size_t eval_bytes = direct_wire ? plane_bytes : align_up(plane_bytes, size_t{32u});
        assert(eval_bytes <= active_bytes && eval_bytes <= plane_stride);
        assert(static_cast<size_t>(kStreamCosetSize - 1u) * plane_stride >= 128u * sizeof(uint32_t));

        const uint32_t s0 = static_cast<uint32_t>(win_start & ring_mask);
        const uint32_t first_n = (ring_cap - s0 < n) ? (ring_cap - s0) : n;
        const uint32_t second_n = n - first_n;

        const uint8_t* src_p0[128];
        const uint8_t* src_p1[128];
        const uint8_t* src_p2[128];
        const uint8_t* src_p3[128];
        const uint8_t* r0 = ring_planes[0] + static_cast<size_t>(s0) * plane_stride;
        const uint8_t* r1 = ring_planes[1] + static_cast<size_t>(s0) * plane_stride;
        const uint8_t* r2 = ring_planes[2] + static_cast<size_t>(s0) * plane_stride;
        const uint8_t* r3 = ring_planes[3] + static_cast<size_t>(s0) * plane_stride;
        for (uint32_t c = 0u; c < first_n; ++c) {
            const size_t off = static_cast<size_t>(c) * plane_stride;
            src_p0[c] = r0 + off;
            src_p1[c] = r1 + off;
            src_p2[c] = r2 + off;
            src_p3[c] = r3 + off;
        }
        for (uint32_t c = 0u; c < second_n; ++c) {
            const size_t off = static_cast<size_t>(c) * plane_stride;
            src_p0[first_n + c] = ring_planes[0] + off;
            src_p1[first_n + c] = ring_planes[1] + off;
            src_p2[first_n + c] = ring_planes[2] + off;
            src_p3[first_n + c] = ring_planes[3] + off;
        }
        const ConstPlaneRows src_rows = make_const_plane_rows4(src_p0, src_p1, src_p2, src_p3);

        const uint64_t rseq = repair_seq;
        const uint32_t rc = stream_repair_coord(rseq, StreamParityField::GF32, cfg.key_seed);
        const uint32_t x_r = omega32(rc);
        uint32_t* const mat = ::new (static_cast<void*>(fold_scratch[0] + plane_stride)) uint32_t[n];
        for (uint32_t c = 0u; c < n; ++c) {
            const uint32_t d = x_r ^ stream_source_elem_gf32(win_start + c);
            assert(d != 0u);
            mat[c] = d;
        }
        kt.batch_inv_gf32(mat, mat, n);

        uint8_t* dst_p0[1];
        uint8_t* dst_p1[1];
        uint8_t* dst_p2[1];
        uint8_t* dst_p3[1];
        if (direct_wire) {
            dst_p0[0] = out_data;
            dst_p1[0] = out_data + plane_bytes;
            dst_p2[0] = out_data + 2u * plane_bytes;
            dst_p3[0] = out_data + 3u * plane_bytes;
        } else {
            dst_p0[0] = fold_scratch[0];
            dst_p1[0] = fold_scratch[1];
            dst_p2[0] = fold_scratch[2];
            dst_p3[0] = fold_scratch[3];
        }
        const PlaneRows dst_rows = make_plane_rows4(dst_p0, dst_p1, dst_p2, dst_p3);

        const size_t num_tasks = choose_slab_tasks(n, plane_count, eval_bytes, parallel_for);
        if (num_tasks >= 2u) {
            const size_t total_lines = eval_bytes / kCacheLineBytes;
            const size_t q_lines = total_lines / num_tasks;
            const size_t r_lines = total_lines % num_tasks;
            auto task_byte_offset = [num_tasks, eval_bytes, q_lines, r_lines](size_t t) noexcept -> size_t {
                if (t >= num_tasks) {
                    return eval_bytes;
                }
                const size_t line = t * q_lines + (t < r_lines ? t : r_lines);
                return line * kCacheLineBytes;
            };
            parallel_for.run(size_t{0u}, num_tasks, [&](size_t t_begin, size_t t_end) noexcept {
                const size_t b_begin = task_byte_offset(t_begin);
                const size_t b_end = task_byte_offset(t_end);
                if (b_begin < b_end) {
                    kt.matmul_gf32(dst_rows, 1u, src_rows, n, mat, b_begin, b_end, /*accumulate=*/false);
                }
            });
        } else {
            kt.matmul_gf32(dst_rows, 1u, src_rows, n, mat, 0u, eval_bytes, /*accumulate=*/false);
        }

        if (!direct_wire) {
            std::memcpy(out_data, dst_p0[0], plane_bytes);
            std::memcpy(out_data + plane_bytes, dst_p1[0], plane_bytes);
            std::memcpy(out_data + 2u * plane_bytes, dst_p2[0], plane_bytes);
            std::memcpy(out_data + 3u * plane_bytes, dst_p3[0], plane_bytes);
        }
        *out_hdr = RepairHeader{
            win_start,
            win_end,
            rseq,
            rc,
            stream_parity_field_flags(StreamParityField::GF32),
            0u,
        };
        if (rseq == std::numeric_limits<uint64_t>::max()) {
            repair_seq = std::numeric_limits<uint64_t>::max();
            repair_exhausted = true;
        } else {
            repair_seq = rseq + 1u;
        }
    }

    // Emit m consecutive repairs (1 <= m <= 16) that ALL share the same coset batch `batch_id`.
    // P1-2: All fallible bank work (ensure_active_bank_ready + step_next_bank_pacing) runs
    // strictly BEFORE writing out_data_ptrs; caller publishes out_hdrs & repair_seq after loop!
    [[nodiscard]] Status emit_same_batch_repairs(uint64_t first_rseq,
                                                 uint32_t m,
                                                 bool defer_pacing_if_slack,
                                                 bool defer_promote,
                                                 uint32_t pf_work_rows,
                                                 const DeferredFrontEmit& deferred_front,
                                                 uint8_t* const* out_data_ptrs,
                                                 uint8_t* const fold_scratch[4],
                                                 uint8_t* const out_planes[4],
                                                 ChunkFoldDesc* desc_buf,
                                                 const ParallelForFn& parallel_for) noexcept {
        assert(m >= 1u && m <= kStreamCosetSize);
        const uint64_t batch_id = first_rseq >> kStreamCosetLogSize;
        const uint32_t first_slot = static_cast<uint32_t>(first_rseq & (kStreamCosetSize - 1u));
        assert(first_slot + m <= kStreamCosetSize);

        const KernelTable& kt = get_kernels();
        const bool has_committed = !chunks_empty();
        bool active_synced = false;
        bool active_right_deferred = false;
        uint32_t active_work_rows = 0u;
        uint32_t coset_idx = 0u;
        uint32_t anchor_coord = 0u;
        uint8_t* const* coset_p = nullptr;

        if (deferred_front.active) {
            assert(m == 1u && has_committed && active_bank.state == BankState::Ready);
            assert(active_bank.cov_lo == deferred_front.base && active_bank.cov_hi == committed_hi());
            mark_bank_slid();
            coset_idx = static_cast<uint32_t>(batch_id - active_bank.base_batch_id);
            anchor_coord = active_bank.anchor_coords[coset_idx];
            coset_p = active_bank.planes[coset_idx];
        } else if (has_committed) {
            const bool is_terminal_singleton =
                (m == 1u) && (first_slot == kStreamCosetSize - 1u) &&
                !parallel_for.enabled() && use_contiguous_fold_fastpath(0u, active_bytes);
            const bool allow_defer_right_leaf =
                (m == 1u) && ((first_slot >= 5u && first_slot <= 7u) || (first_slot >= 11u && first_slot <= 12u)) &&
                !parallel_for.enabled() && use_contiguous_fold_fastpath(0u, active_bytes) &&
                (current_bank_right_rows() >= kStreamMinChunkSize) &&
                (cfg.window_size >= 513u && cfg.window_size <= 1024u) &&
                (pf_work_rows > 0u) && ((win_start & (kStreamMinChunkSize - 1u)) <= 6u) &&
                (next_bank.state != BankState::Empty);
            if (!ensure_active_bank_ready(batch_id, defer_promote, is_terminal_singleton,
                                          allow_defer_right_leaf,
                                          &active_synced, &active_right_deferred, &active_work_rows,
                                          fold_scratch, desc_buf, kt, parallel_for)) {
                return Status::InternalError;
            }
            coset_idx = static_cast<uint32_t>(batch_id - active_bank.base_batch_id);
            anchor_coord = active_bank.anchor_coords[coset_idx];
            coset_p = active_bank.planes[coset_idx];
        } else {
            anchor_coord = stream_parity_coset_coord(batch_id, cfg.parity_field, cfg.key_seed);
        }

        const bool is_exhausting =
            (static_cast<uint64_t>(m - 1u) == std::numeric_limits<uint64_t>::max() - first_rseq);

        // P1-2: Run fallible next_bank pacing BEFORE writing any caller payload bytes!
        // (step_next_bank_pacing never mutates active_bank planes or live-tail ring slots!)
        if (!is_exhausting && !deferred_front.active) {
            if (!step_next_bank_pacing(first_rseq, m, defer_pacing_if_slack || active_synced,
                                       pf_work_rows + active_work_rows, active_right_deferred,
                                       fold_scratch, desc_buf, kt, parallel_for)) {
                invalidate_all_banks();
                return Status::InternalError;
            }
        }

        uint64_t tail_seqs[48];
        uint32_t tail_count = 0u;
        if (deferred_front.active) {
            for (uint32_t d = 0u; d < deferred_front.dead_rows; ++d) {
                tail_seqs[tail_count++] = deferred_front.base + d;
            }
            const uint64_t c_hi_t = committed_hi();
            for (uint64_t s = c_hi_t; s < win_end; ++s) {
                tail_seqs[tail_count++] = s;
            }
            assert(tail_count >= 1u && tail_count <= 30u);
        } else if (active_right_deferred) {
            assert(m == 1u && has_committed && active_bank.cov_hi + kStreamMinChunkSize == committed_hi());
            const uint64_t c_lo_t = committed_lo();
            for (uint64_t s = win_start; s < c_lo_t; ++s) {
                tail_seqs[tail_count++] = s;
            }
            for (uint64_t s = active_bank.cov_hi; s < win_end; ++s) {
                tail_seqs[tail_count++] = s;
            }
            assert(tail_count >= kStreamMinChunkSize && tail_count <= 46u);
        } else {
            tail_count = collect_live_tails(tail_seqs);
        }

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
            }
        } else {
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

            const uint8_t* src_p0[48];
            const uint8_t* src_p1[48];
            const uint8_t* src_p2[48];
            const uint8_t* src_p3[48];
            for (uint32_t c = 0u; c < tail_count; ++c) {
                if (deferred_front.active && c < deferred_front.dead_rows && deferred_front.dead_in_pending) {
                    const size_t off = static_cast<size_t>(c) * plane_stride;
                    src_p0[c] = pending_planes[0] + off;
                    src_p1[c] = pending_planes[1] + off;
                    src_p2[c] = (plane_count > 2u) ? (pending_planes[2] + off) : nullptr;
                    src_p3[c] = (plane_count > 3u) ? (pending_planes[3] + off) : nullptr;
                } else {
                    const uint32_t rslot = static_cast<uint32_t>(tail_seqs[c] & ring_mask);
                    const size_t off = static_cast<size_t>(rslot) * plane_stride;
                    src_p0[c] = ring_planes[0] + off;
                    src_p1[c] = ring_planes[1] + off;
                    src_p2[c] = (plane_count > 2u) ? (ring_planes[2] + off) : nullptr;
                    src_p3[c] = (plane_count > 3u) ? (ring_planes[3] + off) : nullptr;
                }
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
                uint16_t mat[kStreamCosetSize * 30u];
                uint16_t y_tail[48];
                for (uint32_t c = 0u; c < tail_count; ++c) {
                    y_tail[c] = stream_source_elem_gf16(tail_seqs[c]);
                }
                for (uint32_t r = 0u; r < m; ++r) {
                    const uint32_t slot = first_slot + r;
                    const uint16_t x_r = omega16(static_cast<uint16_t>(anchor_coord | slot));
                    for (uint32_t c = 0u; c < tail_count; ++c) {
                        const uint16_t d = static_cast<uint16_t>(x_r ^ y_tail[c]);
                        assert(d != 0u);
                        mat[r * tail_count + c] = d;
                    }
                }
                kt.batch_inv_gf16(mat, mat, static_cast<size_t>(m) * tail_count);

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
                uint32_t mat[kStreamCosetSize * 30u];
                uint32_t y_tail[48];
                for (uint32_t c = 0u; c < tail_count; ++c) {
                    y_tail[c] = stream_source_elem_gf32(tail_seqs[c]);
                }
                for (uint32_t r = 0u; r < m; ++r) {
                    const uint32_t slot = first_slot + r;
                    const uint32_t x_r = omega32(anchor_coord | slot);
                    for (uint32_t c = 0u; c < tail_count; ++c) {
                        const uint32_t d = x_r ^ y_tail[c];
                        assert(d != 0u);
                        mat[r * tail_count + c] = d;
                    }
                }
                kt.batch_inv_gf32(mat, mat, static_cast<size_t>(m) * tail_count);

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

            if (!use_direct_wire) {
                for (uint32_t r = 0u; r < m; ++r) {
                    const uint8_t* row_p[4] = {dst_p0[r], dst_p1[r], dst_p2[r], dst_p3[r]};
                    stream_pack_planes_to_repair_wire(row_p, cfg.packet_bytes, cfg.parity_field, out_data_ptrs[r]);
                }
            }
        }

        if (is_exhausting) {
            invalidate_all_banks();
            return Status::Ok;
        }

        // Retire consumed coset(s) inside active_bank; promote next_bank on bank rollover!
        if (has_committed && active_bank.state == BankState::Ready &&
            first_slot + m == kStreamCosetSize) {
            if (coset_idx + 1u < active_bank.num_cosets) {
                active_bank.live_first = static_cast<uint8_t>(coset_idx + 1u);
            } else if (use_next_bank) {
                const CosetBank tmp = active_bank;
                active_bank = next_bank;
                next_bank = tmp;
                next_bank.invalidate();
                bank_right_rows = 0u;
            } else {
                active_bank.invalidate();
                bank_right_rows = 0u;
            }
        }
        return Status::Ok;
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
    const bool tiny_dc = compute_tiny_direct_cauchy(cfg);

    size_t ring_plane_bytes = 0u;
    size_t chunk_meta_bytes = 0u;
    if (!safe_mul_size(ring_cap, l_stride, &ring_plane_bytes) ||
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

    if (tiny_dc) {
        const size_t y_elem_bytes =
            (cfg.parity_field == StreamParityField::GF16) ? sizeof(uint16_t) : sizeof(uint32_t);
        size_t ring_y_bytes = 0u;
        if (!safe_mul_size(ring_cap, y_elem_bytes, &ring_y_bytes) ||
            !safe_add_aligned(&total, ring_y_bytes, kWorkspaceAlignment)) {
            return 0u;
        }
        for (uint32_t q = 0u; q < q_count; ++q) {
            if (!safe_add_aligned(&total, ring_plane_bytes)) {
                return 0u;
            }
        }
        if (!safe_add_aligned(&total, kWorkspaceAlignment)) {
            return 0u;
        }
        return total;
    }

    const uint32_t eff_max_chunk = compute_encoder_max_chunk(cfg);
    const uint32_t evict_cap = compute_evict_row_cap(cfg, l_stride);
    const uint8_t bank_m = compute_bank_m(cfg);
    const bool has_next = compute_use_next_bank(cfg);

    size_t evict_plane_bytes = 0u;
    size_t pending_plane_bytes = 0u;
    size_t bank_plane_bytes = 0u;
    if (!safe_mul_size(evict_cap, l_stride, &evict_plane_bytes) ||
        !safe_mul_size(eff_max_chunk, l_stride, &pending_plane_bytes) ||
        !safe_mul_size(static_cast<size_t>(bank_m) * kStreamCosetSize, l_stride, &bank_plane_bytes)) {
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

    size_t coset_plane_bytes = 0u;
    if (!safe_mul_size(kStreamCosetSize, l_stride, &coset_plane_bytes)) {
        return 0u;
    }

    if (compute_tiny_direct_cauchy(cfg)) {
        size_t total = 0u;
        for (uint32_t q = 0u; q < q_count; ++q) {
            if (!safe_add_aligned(&total, coset_plane_bytes)) {
                return 0u;
            }
        }
        if (!safe_add_aligned(&total, kWorkspaceAlignment)) {
            return 0u;
        }
        return total;
    }

    const uint8_t bank_m = compute_bank_m(cfg);
    const bool need_out_planes = (l_bytes != active_b);
    const bool need_descs = needs_compact_fold_descs(cfg);
    const uint32_t desc_cap = compute_desc_batch_cap(cfg);

    size_t fold_plane_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(bank_m) * kStreamCosetSize, l_stride, &fold_plane_bytes)) {
        return 0u;
    }

    size_t total = 0u;
    for (uint32_t q = 0u; q < q_count; ++q) {
        if (!safe_add_aligned(&total, fold_plane_bytes)) {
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
    static_assert(sizeof(Impl) <= 768u,
                  "StreamEncoder::Impl must not exceed 768 B (12 cache lines)");
    static_assert(sizeof(void*) != 8u || sizeof(size_t) != 8u || sizeof(Impl) == 768u,
                  "StreamEncoder::Impl must stay 768 B on 64-bit (+0 B workspace delta on non-tiny configs!)");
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
    const bool tiny_dc = compute_tiny_direct_cauchy(cfg);
    const bool use_next_bank = compute_use_next_bank(cfg);

    constexpr size_t kImplAlign =
        (alignof(Impl) > kWorkspaceAlignment) ? alignof(Impl) : kWorkspaceAlignment;
    constexpr size_t kChunkAlign =
        (alignof(ChunkMeta) > kWorkspaceAlignment) ? alignof(ChunkMeta) : kWorkspaceAlignment;

    const size_t chunk_meta_bytes = static_cast<size_t>(chunk_cap) * sizeof(ChunkMeta);
    const size_t ring_plane_bytes = static_cast<size_t>(ring_cap) * plane_stride;
    const size_t y_elem_bytes =
        (cfg.parity_field == StreamParityField::GF16) ? sizeof(uint16_t) : sizeof(uint32_t);
    const size_t ring_y_bytes = static_cast<size_t>(ring_cap) * y_elem_bytes;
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
        if (tiny_dc) {
            if (!preflight_ws_alloc(ws, sim_used, ring_y_bytes, kWorkspaceAlignment)) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t q = 0u; q < plane_count; ++q) {
                if (!preflight_ws_alloc(ws, sim_used, ring_plane_bytes)) {
                    return Status::WorkspaceTooSmall;
                }
            }
        } else {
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
    st->tiny_direct_cauchy = tiny_dc;
    st->hybrid_direct_mode = (!tiny_dc && cfg.window_size <= 128u) ? 1u : 0u;
    st->hybrid_dense_streak = 0u;

    // P2-1: Uninitialized ChunkMeta ring (every live entry is fully assigned before read!).
    st->chunks = ws.alloc_uninit<ChunkMeta>(st->chunk_cap, kChunkAlign);
    if (st->chunks == nullptr) {
        ws.rewind(saved);
        return Status::WorkspaceTooSmall;
    }

    if (tiny_dc) {
        if (cfg.parity_field == StreamParityField::GF16) {
            uint16_t* y16 = ws.alloc_uninit<uint16_t>(st->ring_cap, kWorkspaceAlignment);
            if (y16 == nullptr) {
                ws.rewind(saved);
                return Status::WorkspaceTooSmall;
            }
            st->aux_buf.tiny_y = TinyCoordBuf{y16, nullptr};
        } else {
            uint32_t* y32 = ws.alloc_uninit<uint32_t>(st->ring_cap, kWorkspaceAlignment);
            if (y32 == nullptr) {
                ws.rewind(saved);
                return Status::WorkspaceTooSmall;
            }
            st->aux_buf.tiny_y = TinyCoordBuf{nullptr, y32};
        }
        for (uint32_t q = 0u; q < st->plane_count; ++q) {
            st->ring_planes[q] = static_cast<uint8_t*>(ws.alloc_bytes(ring_plane_bytes));
            if (st->ring_planes[q] == nullptr) {
                ws.rewind(saved);
                return Status::WorkspaceTooSmall;
            }
        }
    } else {
        for (uint32_t q = 0u; q < st->plane_count; ++q) {
            st->ring_planes[q] = static_cast<uint8_t*>(ws.alloc_bytes(ring_plane_bytes));
            st->pending_planes[q] = static_cast<uint8_t*>(ws.alloc_bytes(pending_plane_bytes));
            uint8_t* active_mem = static_cast<uint8_t*>(ws.alloc_bytes(bank_plane_bytes));
            st->aux_buf.evict_planes[q] = (st->evict_row_cap > 0u)
                                              ? static_cast<uint8_t*>(ws.alloc_bytes(evict_plane_bytes))
                                              : nullptr;
            uint8_t* next_mem = st->use_next_bank
                                    ? static_cast<uint8_t*>(ws.alloc_bytes(bank_plane_bytes))
                                    : nullptr;
            if (st->ring_planes[q] == nullptr ||
                st->pending_planes[q] == nullptr ||
                active_mem == nullptr ||
                (st->evict_row_cap > 0u && st->aux_buf.evict_planes[q] == nullptr) ||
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
    }

    impl_ = st;
    // Warm dispatch table & GF(2^16) log/exp tables strictly on successful reset
    // (preserving failure atomicity and lazy workspace page policy — P1-2!).
    (void)get_kernels();
    (void)gf16_log_exp_tables();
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
    if (st.tiny_direct_cauchy) {
        if (st.cfg.parity_field == StreamParityField::GF16) {
            st.aux_buf.tiny_y.y16[slot] = stream_source_elem_gf16(seq);
        } else {
            st.aux_buf.tiny_y.y32[slot] = stream_source_elem_gf32(seq);
        }
    }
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

Status StreamEncoder::preflight_emit_repair_batch_count(uint32_t count) const noexcept {
    if (impl_ == nullptr) {
        return Status::InvalidArgument;
    }
    if (count == 0u) {
        return Status::Ok;
    }
    const Impl& st = *impl_;
    if (st.repair_exhausted ||
        static_cast<uint64_t>(count - 1u) > std::numeric_limits<uint64_t>::max() - st.repair_seq) {
        return Status::CapacityExceeded;
    }
    if (!st.has_started || st.win_start >= st.win_end) {
        return Status::NeedMorePackets;
    }
    return Status::Ok;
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

    // Strict zero-heap disjointness check across out_data_ptrs, out_hdrs, and all payload
    // ranges [out_data_ptrs[i], +wire_bytes) BEFORE state-dependent exhaustion/empty-window
    // checks so raw emit_repair[_batch] matches checked ByteSpan & C ABI error precedence 1:1.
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

    if (st.repair_exhausted ||
        static_cast<uint64_t>(count - 1u) > std::numeric_limits<uint64_t>::max() - st.repair_seq) {
        return Status::CapacityExceeded;
    }
    if (!st.has_started || st.win_start >= st.win_end) {
        return Status::NeedMorePackets;
    }

    Workspace::Scope scope(scratch);
    const size_t coset_plane_bytes = static_cast<size_t>(kStreamCosetSize) * st.plane_stride;

    // W-5 E1 (P1-3 + P1-5): Atomic scratch preflight (0 high_water_mark() mutation on failure!)
    // carving compact tmp_planes (4 rows/plane) + typed mat (4x128) strictly within total_tmp_bytes.
    if (st.tiny_direct_cauchy) {
        const size_t total_tmp_bytes = static_cast<size_t>(st.plane_count) * coset_plane_bytes;
        size_t sim_used = scratch.used();
        if (!preflight_ws_alloc(scratch, sim_used, total_tmp_bytes)) {
            return Status::WorkspaceTooSmall;
        }
        const size_t per_plane_tmp = static_cast<size_t>(kTinyBatchRows) * st.plane_stride;
        uint8_t* const tmp_base =
            static_cast<uint8_t*>(scratch.alloc_bytes(static_cast<size_t>(st.plane_count) * per_plane_tmp));
        if (tmp_base == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        uint8_t* tmp_planes[4] = {nullptr, nullptr, nullptr, nullptr};
        for (uint32_t q = 0u; q < st.plane_count; ++q) {
            tmp_planes[q] = tmp_base + static_cast<size_t>(q) * per_plane_tmp;
        }
        if (st.cfg.parity_field == StreamParityField::GF16) {
            uint16_t* const mat16 = scratch.alloc_uninit<uint16_t>(kTinyBatchRows * 128u);
            if (mat16 == nullptr) {
                return Status::WorkspaceTooSmall;
            }
            st.emit_tiny_direct_cauchy_gf16(count, out_data_ptrs, out_hdrs, tmp_planes, mat16);
        } else {
            uint32_t* const mat32 = scratch.alloc_uninit<uint32_t>(kTinyBatchRows * 128u);
            if (mat32 == nullptr) {
                return Status::WorkspaceTooSmall;
            }
            st.emit_tiny_direct_cauchy_gf32(count, out_data_ptrs, out_hdrs, tmp_planes, mat32);
        }
        return Status::Ok;
    }

    const size_t fold_plane_bytes = static_cast<size_t>(st.bank_m) * coset_plane_bytes;
    const uint32_t max_out_rows = (count < kStreamCosetSize) ? count : kStreamCosetSize;
    const size_t out_plane_bytes = static_cast<size_t>(max_out_rows) * st.plane_stride;

    uint8_t* fold_scratch[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* out_planes[4] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t q = 0u; q < st.plane_count; ++q) {
        fold_scratch[q] = static_cast<uint8_t*>(scratch.alloc_bytes(fold_plane_bytes));
        if (fold_scratch[q] == nullptr) {
            return Status::WorkspaceTooSmall;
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

    // C5: Rate-sensitive raw-start W <= 128 direct-Cauchy policy (S > 128, +0 B WS/scratch).
    // Recognizes low-rate singleton streaming (<= ~14% repair rate, src_delta >= 7) while keeping
    // pre-filled / frozen-window (Test 9B, Test 11A), multi-repair batch, and >= 25% cadences banked!
    if (st.hybrid_direct_mode != 0u) {
        assert(!st.tiny_direct_cauchy && st.cfg.window_size <= 128u);
        assert(!st.pending_front.active() && st.active_bank.state == BankState::Empty &&
               st.next_bank.state == BankState::Empty);
        if (st.hybrid_direct_mode == 1u) {
            if (count == 1u && st.chunk_count <= 1u) {
                st.hybrid_direct_mode = 2u;
                st.hybrid_dense_streak = 0u;
                st.aux_pos.hybrid_last_win_end = st.win_end;
            } else {
                st.hybrid_direct_mode = 0u;
                st.aux_pos.deferred_promote_pos = 0u;
            }
        } else {
            if (count != 1u) {
                st.hybrid_direct_mode = 0u;
                st.aux_pos.deferred_promote_pos = 0u;
            } else {
                const uint64_t src_delta = st.win_end - st.aux_pos.hybrid_last_win_end;
                st.aux_pos.hybrid_last_win_end = st.win_end;
                if (src_delta < kHybridDirectMinDelta) {
                    ++st.hybrid_dense_streak;
                    if (st.hybrid_dense_streak >= kHybridDenseSwitchStreak) {
                        st.hybrid_direct_mode = 0u;
                        st.aux_pos.deferred_promote_pos = 0u;
                    }
                } else {
                    st.hybrid_dense_streak = 0u;
                }
            }
        }
        if (st.hybrid_direct_mode == 2u) {
            if (st.cfg.parity_field == StreamParityField::GF16) {
                st.emit_hybrid_direct_singleton_gf16(out_data_ptrs[0], out_hdrs, fold_scratch, parallel_for);
            } else {
                st.emit_hybrid_direct_singleton_gf32(out_data_ptrs[0], out_hdrs, fold_scratch, parallel_for);
            }
            return Status::Ok;
        }
    }

    // Lazily reconstruct any deferred straddling front chunk before emitting!
    uint16_t materialized_pf_rows = 0u;
    uint32_t materialized_pf_work_rows = 0u;
    Impl::DeferredFrontEmit deferred_front{};
    const uint64_t start_rseq = st.repair_seq;
    if (st.pending_front.active()) {
        const KernelTable& kt = get_kernels();
        const bool allow_defer_front =
            (count == 1u) && !parallel_for.enabled() &&
            st.use_contiguous_fold_fastpath(0u, st.active_bytes) &&
            (st.cfg.window_size <= 128u) &&
            ((start_rseq & (kStreamCosetSize - 1u)) < (kStreamCosetSize - 1u));
        if (!st.materialize_pending_front(&materialized_pf_rows,
                                          &materialized_pf_work_rows,
                                          allow_defer_front,
                                          start_rseq,
                                          &deferred_front,
                                          fold_scratch, desc_buf, kt, parallel_for)) {
            return Status::InternalError;
        }
    }

    // P1-2 / P1-R2-1 / P1-R2-2: Preflight weights across all touched coset batches when count
    // crosses > 1 coset batch AND at least one bank fold may execute (0 ns on fold-free ready calls!).
    if (!st.chunks_empty() &&
        ((start_rseq + static_cast<uint64_t>(count - 1u)) >> kStreamCosetLogSize) >
            (start_rseq >> kStreamCosetLogSize) &&
        !st.multi_batch_is_fold_free(start_rseq, count)) {
        const KernelTable& kt = get_kernels();
        if (!st.preflight_multi_batch_weights(start_rseq, count, kt, parallel_for)) {
            return Status::InternalError;
        }
    }

    uint32_t emitted = 0u;
    while (emitted < count) {
        const uint64_t cur_rseq = start_rseq + emitted;
        const uint32_t slot = static_cast<uint32_t>(cur_rseq & (kStreamCosetSize - 1u));
        const uint32_t batch_avail = kStreamCosetSize - slot;
        const uint32_t rem = count - emitted;
        const uint32_t take = (rem < batch_avail) ? rem : batch_avail;

        const bool defer_pacing = (emitted == 0u) && (materialized_pf_rows > 0u);
        const bool defer_promote = (emitted == 0u) && (materialized_pf_rows >= 128u);
        const Status emit_st = st.emit_same_batch_repairs(cur_rseq,
                                                          take,
                                                          defer_pacing,
                                                          defer_promote,
                                                          (emitted == 0u) ? materialized_pf_work_rows : 0u,
                                                          (emitted == 0u) ? deferred_front : Impl::DeferredFrontEmit{},
                                                          out_data_ptrs + emitted,
                                                          fold_scratch,
                                                          out_planes,
                                                          desc_buf,
                                                          parallel_for);
        if (!is_ok(emit_st)) {
            return emit_st;
        }
        emitted += take;
    }

    // P1-2: Publish caller headers and repair_seq strictly AFTER the full batch succeeds!
    const uint16_t hdr_flags = stream_parity_field_flags(st.cfg.parity_field);
    for (uint32_t k = 0u; k < count; ++k) {
        const uint64_t rseq = start_rseq + k;
        out_hdrs[k] = RepairHeader{
            st.win_start,
            st.win_end,
            rseq,
            stream_repair_coord(rseq, st.cfg.parity_field, st.cfg.key_seed),
            hdr_flags,
            0u,
        };
    }
    if (static_cast<uint64_t>(count - 1u) == std::numeric_limits<uint64_t>::max() - start_rseq) {
        st.repair_seq = std::numeric_limits<uint64_t>::max();
        st.repair_exhausted = true;
    } else {
        st.repair_seq = start_rseq + count;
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

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
namespace detail {

Status stream_encoder_test_set_repair_seq(StreamEncoder& enc, uint64_t next_repair_seq) noexcept {
    if (enc.impl_ == nullptr) {
        return Status::InvalidArgument;
    }
    StreamEncoder::Impl& st = *enc.impl_;
    const uint64_t target_batch = next_repair_seq >> kStreamCosetLogSize;
    const bool keep_active =
        (st.active_bank.state != BankState::Empty &&
         target_batch >= st.active_bank.base_batch_id + st.active_bank.live_first &&
         target_batch < st.active_bank.base_batch_id + st.active_bank.num_cosets);
    st.repair_seq = next_repair_seq;
    st.repair_exhausted = false;
    if (keep_active) {
        st.next_bank.invalidate();
    } else {
        st.invalidate_all_banks();
    }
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
        case 15u: return st.eff_max_chunk;
        case 16u: return st.chunk_count;
        case 17u: return (!st.chunks_empty()) ? static_cast<uint64_t>(st.chunk_front().cur_log) : 0u;
        case 18u: {
            uint64_t max_cl = 0u;
            for (uint32_t i = 0u; i < st.chunk_count; ++i) {
                const uint64_t cl = st.chunk_at(i).cur_log;
                if (cl > max_cl) {
                    max_cl = cl;
                }
            }
            return max_cl;
        }
        case 19u: return static_cast<uint64_t>(st.next_bank.partial_slabs_done);
        case 20u: return static_cast<uint64_t>(st.next_bank.partial_dir);
        case 21u: return st.next_bank.has_partial() ? st.next_bank.partial_lo() : 0u;
        case 22u: return static_cast<uint64_t>(st.active_bank.partial_slabs_done);
        case 23u: return static_cast<uint64_t>(st.hybrid_direct_mode);
        case 24u: return static_cast<uint64_t>(st.active_bank.live_first);
        default:  return 0u;
    }
}

}  // namespace detail
#endif  // CHEETAH_RATELESS_ENABLE_TEST_HOOKS

}  // namespace serval
