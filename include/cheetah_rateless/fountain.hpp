#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 1: Horizon-Free Artin-Schreier Tower-LCH Rateless Fountain Codec
//   - FountainEncoder : Streaming online ctz(idx+1) IFFT_0 + bulk parallel IFFT_0,
//                       zero-shuffle lazy Tier 1 -> 2 -> 3 escalation (Theorem 1.1),
//                       w^1 subtree-skipping micro-batched repair emission.
//   - FountainDecoder : Horizon-free O(K log K) / O(k_s log^2 k_s) Swap-Ratio
//                       decoder (Regime A Direct Cauchy, optional Residual Fastpath,
//                       Regime B Dense Coset Swap-Ratio, Regime C Sparse Subproduct Tree,
//                       and Hybrid B+C) over the full 2^32 GF(2^32) coordinate horizon
//                       (packet IDs up to 2^32 - 1 = 4,294,967,295).
//
// Wire & Quarter-Plane Contract (Zero-Shuffle Across Tier 1 -> 2 -> 3):
//   Let S >= 1 be the original source packet size in bytes, L = (S + 3) / 4 = quarter_plane_bytes(S),
//   K in [1, 16,777,215] be the source block size, and T = next_pow2(K) <= 2^24 be the dyadic FFT size.
//   - Evaluation coordinate mapping (NEVER uses shortened gap [K, T)!):
//       * Source packet id in [0, K)         -> coord = id                (in [0, K))
//       * Repair packet id = K + repair_idx  -> coord = T + repair_idx    (in [T, 2^32))
//   - Fixed byte-to-quarter-plane mapping (identical across all 3 tiers):
//       Plane q in {0, 1, 2, 3} holds bytes [q * L, (q + 1) * L) of the packet,
//       zero-padded for byte indices >= S:
//         P_q[k] = (q * L + k < S) ? src[q * L + k] : 0   for k in [0, L).
//       Internal SIMD buffers pad each plane row from L to align_up(L, 64) bytes with zeros.
//   - Wire packet sizes:
//       * Source packet (packet_id < K): exact S bytes.
//       * Tier 1 repair (T <= 256 && coord < 256): exact S bytes
//         (in GF(2^8), the 4 planes do not mix, so padded tail bytes [S, 4*L) stay identically 0).
//       * Tier 2 / Tier 3 repair (T > 256 || coord >= 256): exact 4 * L = align_up(S, 4) bytes
//         (concatenation P_0[0..L-1] || P_1[0..L-1] || P_2[0..L-1] || P_3[0..L-1], because
//         GF(2^16)/GF(2^32) multiplications mix planes and make tail bytes [S, 4*L) non-zero!).
//       * Note: when S % 4 == 0, align_up(S, 4) == S, so ALL source and repair packets are S bytes.
//   - Tier 1 -> 2 -> 3 interoperability:
//       When a Tier 1 repair (S bytes) is unpacked into a Tier 2 or Tier 3 decoder, zero-padding
//       bytes [S, 4*L) reproduces the exact mathematical GF(2^16)/GF(2^32) polynomial evaluation
//       at coord < 256 bit-for-bit, guaranteeing 100% lossless reconstruction for arbitrary odd S!

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "cheetah_rateless/types.hpp"
#include "cheetah_rateless/workspace.hpp"

namespace serval {

namespace detail {
struct FountainDecoderState;
}  // namespace detail

// ============================================================================
// Mode 1 Configuration, Regime Diagnostics & Stats
// ============================================================================

enum class FountainDecodeRegime : uint8_t {
    None = 0,
    ZeroLoss = 1,          // e_0 == 0 (all K systematic packets received)
    RegimeA_Direct = 2,    // Direct tiled Cauchy matrix multiply (1 <= e_0 <= direct_cauchy_max_erasures)
    RegimeA_Residual = 3,  // Forward residual subtraction fastpath (when enabled)
    RegimeB_Dense = 4,     // O(D*T + K log K) Dense Coset Swap-Ratio (D active dense repair blocks)
    RegimeC_Sparse = 5,    // O(k_s log^2 k_s) Sparse Subproduct-Tree Swap-Ratio
    RegimeBC_Hybrid = 6,   // Hybrid Dense Coset + Sparse Subproduct-Tree Swap-Ratio
};

[[nodiscard]] constexpr const char* fountain_regime_name(FountainDecodeRegime regime) noexcept {
    switch (regime) {
        case FountainDecodeRegime::None:             return "None";
        case FountainDecodeRegime::ZeroLoss:         return "ZeroLoss";
        case FountainDecodeRegime::RegimeA_Direct:   return "RegimeA_Direct";
        case FountainDecodeRegime::RegimeA_Residual: return "RegimeA_Residual";
        case FountainDecodeRegime::RegimeB_Dense:    return "RegimeB_Dense";
        case FountainDecodeRegime::RegimeC_Sparse:   return "RegimeC_Sparse";
        case FountainDecodeRegime::RegimeBC_Hybrid:  return "RegimeBC_Hybrid";
    }
    return "Unknown";
}

// Tunable algorithmic & multi-core thresholds (empirically calibrated from
// bench/experiments/exp{2,4,6} via src/internal/core/thresholds.hpp).
struct FountainConfig {
    // Sentinel for empirically calibrated Exp 4 auto regime thresholds:
    //   - kAutoThreshold (default) = dynamic Exp 4 thresholds::mode1_tau_{direct,residual}
    //   - 0u                       = explicitly disable the corresponding fastpath
    //   - N (1..UINT32_MAX-1)      = explicit erasure cutoff e_0 <= N
    static constexpr uint32_t kAutoThreshold = 0xFFFFFFFFu;

    // Decoder regime thresholds:
    //   - direct_cauchy_max_erasures: kAutoThreshold -> mode1_tau_direct(K, S, isa); 0 -> disabled.
    //   - residual_fastpath_max_erasures: kAutoThreshold -> mode1_tau_residual(K, isa) (~4*sqrt(K));
    //     0 -> disabled.
    //   - dense_block_min_packets: min received repairs in a single repair block to treat it
    //     as a dense Swap-Ratio block instead of Regime C sparse points (0 = auto:
    //     max(4, log_t/2) for L1d-resident T <= 256, and exact O(e_0) mask-geometry cost model
    //     for T >= 512).
    //   - sparse_direct_max_count: if min(k_s, e_0) <= threshold, accumulate sparse repairs via
    //     direct tiled Cauchy instead of binary subproduct-tree payload merge.
    uint32_t direct_cauchy_max_erasures = kAutoThreshold;
    uint32_t residual_fastpath_max_erasures = kAutoThreshold;
    uint32_t dense_block_min_packets = 0u;
    uint32_t sparse_direct_max_count = 32u;

    // Encoder micro-coset cache size for single-packet emit_repair() calls.
    // 0 disables caching; non-zero values are rounded down to a power of two and
    // capped at min(T / 4, 256) (automatically 0 when T < 64) so workspace stays bounded.
    uint32_t single_emit_cache_rows = 16u;

    // Multi-core parallelism thresholds (Exp 6 Threadripper 9980X 8-CCD scaling):
    //   - parallel_min_work_bytes: min total byte footprint to engage ParallelForFn (256 KiB).
    //   - parallel_min_slab_bytes: min per-thread byte slab (rounded up to 64B cache line;
    //     must satisfy <= SIZE_MAX - 63; default 256B per Exp 6; across all emit_repair_set
    //     parallel paths — whole-block, per-block column-slab, and transposed sparse — every
    //     parallel worker owns >= this many bytes per row across its assigned block(s) or
    //     plane-group partition, combining small blocks or running serially when fewer than
    //     two qualifying worker assignments exist).
    //   - max_parallel_threads: 0 = auto (Exp 6 footprint-aware CCD cap: 1T <256KiB,
    //     <=8T <16MiB, <=16T <20MiB, <=32T <48MiB, <=64T >=48MiB); non-zero sets explicit cap.
    size_t parallel_min_work_bytes = 256u * 1024u;
    size_t parallel_min_slab_bytes = 256u;
    uint32_t max_parallel_threads = 0u;
};

struct FountainDecodeStats {
    FountainDecodeRegime regime = FountainDecodeRegime::None;
    Tier active_tier = Tier::Tier8;
    uint32_t k = 0u;
    uint32_t domain_t = 0u;
    uint32_t lost_source_count = 0u;     // e_0 = |L_0|
    uint32_t repair_used_count = 0u;     // |R_set| == e_0
    uint32_t dense_block_count = 0u;     // Active dense repair blocks
    uint32_t sparse_repair_count = 0u;   // k_s = |R_sparse|
    uint32_t max_coord = 0u;             // Max domain coordinate across packets selected for decode
};

// ============================================================================
// Quarter-Plane Pack/Unpack & Compact Framing Helpers
// ============================================================================

// Internal cache-line, SIMD, and Zen-5 1KB set-conflict-free row stride for Mode 1 quarter-planes.
// Multiple of both kSimdAlignment (32B) and kCacheLineBytes (64B), padded +64B whenever
// (stride & 1023) == 0 to eliminate L1d/L2 power-of-two aliasing thrashing (Exp 2/3).
// Returns 0 if packet_bytes == 0 or on size_t overflow.
[[nodiscard]] constexpr size_t fountain_plane_row_stride(size_t packet_bytes) noexcept {
    if (packet_bytes == 0u) {
        return 0u;
    }
    const size_t q = (packet_bytes >> 2u) + ((packet_bytes & size_t{3u}) != 0u ? size_t{1u} : size_t{0u});
    return alias_free_row_stride(q, kCacheLineBytes);
}

// Unpack a contiguous wire packet (`len` bytes, either S or 4*L = align_up(S, 4))
// into 4 separate quarter-plane rows `p[0..3]`, zero-padding bytes past `len`
// up to `zero_pad_bytes` (must satisfy `zero_pad_bytes >= quarter_plane_bytes(packet_bytes)`;
// `src` and `p0..p3` must not alias). Copies are clamped to `zero_pad_bytes` for safety.
inline void fountain_unpack_to_planes(const uint8_t* src,
                                      size_t len,
                                      size_t packet_bytes,
                                      uint8_t* p0,
                                      uint8_t* p1,
                                      uint8_t* p2,
                                      uint8_t* p3,
                                      size_t zero_pad_bytes) noexcept {
    const size_t plane_len = quarter_plane_bytes(packet_bytes);
    const size_t max_copy = (plane_len < zero_pad_bytes) ? plane_len : zero_pad_bytes;
    uint8_t* const planes[4] = {p0, p1, p2, p3};
    for (size_t q = 0u; q < 4u; ++q) {
        const size_t offset = q * plane_len;
        size_t copy_n = 0u;
        if (offset < len && max_copy > 0u) {
            const size_t rem = len - offset;
            copy_n = (rem < max_copy) ? rem : max_copy;
            if (copy_n > 0u) {
                std::memcpy(planes[q], src + offset, copy_n);
            }
        }
        if (copy_n < zero_pad_bytes) {
            std::memset(planes[q] + copy_n, 0, zero_pad_bytes - copy_n);
        }
    }
}

// Pack 4 quarter-plane rows `p[0..3]` into a contiguous wire packet of `wire_len` bytes
// (exact S bytes for source / Tier-1 repair, or 4*L = align_up(S, 4) bytes for Tier-2/3 repair).
// `dst` must be disjoint from `p0..p3`.
inline void fountain_pack_from_planes(const uint8_t* p0,
                                      const uint8_t* p1,
                                      const uint8_t* p2,
                                      const uint8_t* p3,
                                      size_t packet_bytes,
                                      size_t wire_len,
                                      uint8_t* dst) noexcept {
    const size_t plane_len = quarter_plane_bytes(packet_bytes);
    const uint8_t* const planes[4] = {p0, p1, p2, p3};
    for (size_t q = 0u; q < 4u; ++q) {
        const size_t offset = q * plane_len;
        if (offset >= wire_len) {
            break;
        }
        const size_t rem = wire_len - offset;
        const size_t copy_n = (rem < plane_len) ? rem : plane_len;
        if (copy_n > 0u) {
            std::memcpy(dst + offset, planes[q], copy_n);
        }
    }
}

// Optional compact 16-byte little-endian framing header for Mode 1 packets.
struct FountainPacketHeader {
    static constexpr size_t kEncodedBytes = 16u;

    uint32_t block_id = 0u;
    uint32_t packet_id = 0u;      // [0, k) = source; >= k = repair (repair_idx = packet_id - k)
    uint32_t k = 0u;              // Source block size K
    uint32_t payload_bytes = 0u;  // Original source payload size S

    // Checked factory rejecting payload_bytes == 0 or > UINT32_MAX, invalid k, or out-of-domain packet_id.
    [[nodiscard]] static bool make(uint32_t blk_id,
                                   uint32_t pkt_id,
                                   uint32_t src_k,
                                   size_t pkt_bytes,
                                   FountainPacketHeader& out) noexcept {
        if (src_k == 0u || src_k >= kMaxDomainSize ||
            pkt_bytes == 0u || pkt_bytes > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        if (pkt_id >= src_k) {
            const uint64_t T = static_cast<uint64_t>(next_pow2(src_k));
            const uint64_t r_idx = static_cast<uint64_t>(pkt_id - src_k);
            if (T + r_idx >= (uint64_t{1u} << 32u)) {
                return false;
            }
        }
        out.block_id = blk_id;
        out.packet_id = pkt_id;
        out.k = src_k;
        out.payload_bytes = static_cast<uint32_t>(pkt_bytes);
        return true;
    }

    void serialize(uint8_t out[kEncodedBytes]) const noexcept {
        auto put32 = [](uint8_t* p, uint32_t v) noexcept {
            p[0] = static_cast<uint8_t>(v & 0xFFu);
            p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        };
        put32(out + 0u, block_id);
        put32(out + 4u, packet_id);
        put32(out + 8u, k);
        put32(out + 12u, payload_bytes);
    }

    [[nodiscard]] static FountainPacketHeader deserialize(const uint8_t in[kEncodedBytes]) noexcept {
        auto get32 = [](const uint8_t* p) noexcept -> uint32_t {
            return static_cast<uint32_t>(p[0]) |
                   (static_cast<uint32_t>(p[1]) << 8u) |
                   (static_cast<uint32_t>(p[2]) << 16u) |
                   (static_cast<uint32_t>(p[3]) << 24u);
        };
        FountainPacketHeader h{};
        h.block_id = get32(in + 0u);
        h.packet_id = get32(in + 4u);
        h.k = get32(in + 8u);
        h.payload_bytes = get32(in + 12u);
        return h;
    }

    // Span-checked deserialization returning false if `in.data() == nullptr` or
    // `in.size() < kEncodedBytes`.
    [[nodiscard]] static bool deserialize(ConstByteSpan in, FountainPacketHeader& out) noexcept {
        if (in.data() == nullptr || in.size() < kEncodedBytes) {
            return false;
        }
        out = deserialize(in.data());
        return true;
    }
};

// ============================================================================
// Mode 1: FountainEncoder
//
// Thread-Safety & Parallelism Contract:
//   - A single FountainEncoder instance is NOT safe for concurrent calls across threads
//     (e.g. concurrent emit_repair* or concurrent diagnostic reads); callers must externally
//     serialize calls on the same instance.
//   - Multi-core scaling is provided via ParallelForFn, which MUST execute synchronously
//     and join all worker tasks before returning.
//   - Caller input/output packet buffers (src_ptrs[i], out, out_ptrs[i]) must be disjoint
//     from internal Workspace memory (both encoder ws and scratch), from each other (for
//     out_ptrs[i]), and from caller-owned control arrays (src_ptrs, out_ptrs, repair_indices)
//     passed to the same call.
//   - Caller-owned control arrays (src_ptrs, out_ptrs, repair_indices) must remain live for
//     the duration of the call and be disjoint from any storage that the call writes: both
//     encoder-owned persistent Workspace regions modified by the operation (e.g., plane/mask
//     storage during encode_block) and writable scratch Workspace storage at or above its
//     entry mark (unrelated arena allocations strictly below scratch's entry mark are
//     untouched and remain valid).
// ============================================================================

class FountainEncoder {
public:
    // kMaxK: maximum accepted source block size (FFT domain T = next_pow2(K) <= 2^24).
    // kMaxCoordCount: full 32-dimensional GF(2^32) Cantor coordinate horizon (4,294,967,296).
    // Every K in [1, kMaxK] has >= 2^32 - 2^24 = 4,278,190,080 repair coordinates available!
    static constexpr uint32_t kMaxK = kMaxDomainSize - 1u;          // 16,777,215
    static constexpr uint32_t kMaxRepairableK = kMaxK;              // 16,777,215
    static constexpr uint64_t kMaxCoordCount = serval::kMaxCoordCount;  // 4,294,967,296
    static constexpr uint64_t kInvalidCoord = kMaxCoordCount;

    FountainEncoder() noexcept = default;
    ~FountainEncoder() noexcept = default;

    FountainEncoder(const FountainEncoder&) = delete;
    FountainEncoder& operator=(const FountainEncoder&) = delete;

    FountainEncoder(FountainEncoder&& other) noexcept;
    FountainEncoder& operator=(FountainEncoder&& other) noexcept;

    // ------------------------------------------------------------------------
    // Static Domain, Coordinate, Wire-Size & Workspace Helpers
    // ------------------------------------------------------------------------

    [[nodiscard]] static constexpr uint32_t domain_size(uint32_t K) noexcept {
        return (K == 0u || K > kMaxK) ? 0u : next_pow2(K);
    }

    [[nodiscard]] static constexpr uint32_t domain_log2(uint32_t K) noexcept {
        return (K <= 1u || K > kMaxK) ? 0u : ceil_log2(K);
    }

    // Exact count of valid 0-based repair indices for block size K:
    //   2^32 - next_pow2(K) (in [4,278,190,080 .. 4,294,967,295], fits in uint32_t).
    [[nodiscard]] static constexpr uint32_t max_repair_count(uint32_t K) noexcept {
        if (K == 0u || K > kMaxK) {
            return 0u;
        }
        const uint64_t T = static_cast<uint64_t>(next_pow2(K));
        return static_cast<uint32_t>(kMaxCoordCount - T);
    }

    [[nodiscard]] static constexpr bool is_source_packet(uint32_t K, uint32_t packet_id) noexcept {
        return K > 0u && K <= kMaxK && packet_id < K;
    }

    [[nodiscard]] static constexpr bool is_valid_packet_id(uint32_t K, uint32_t packet_id) noexcept {
        if (K == 0u || K > kMaxK) {
            return false;
        }
        if (packet_id < K) {
            return true;
        }
        return (packet_id - K) < max_repair_count(K);
    }

    // Returns 0u sentinel (never a valid repair ID since K >= 1) if K or repair_idx is out of range.
    [[nodiscard]] static constexpr uint32_t repair_packet_id(uint32_t K,
                                                             uint32_t repair_idx) noexcept {
        if (K == 0u || K > kMaxK || repair_idx >= max_repair_count(K)) {
            return 0u;
        }
        return static_cast<uint32_t>(static_cast<uint64_t>(K) + repair_idx);
    }

    // Returns 0u sentinel (never a valid repair coord since T >= 1) if K or repair_idx is out of range.
    [[nodiscard]] static constexpr uint32_t repair_coord(uint32_t K,
                                                         uint32_t repair_idx) noexcept {
        if (K == 0u || K > kMaxK || repair_idx >= max_repair_count(K)) {
            return 0u;
        }
        return static_cast<uint32_t>(static_cast<uint64_t>(next_pow2(K)) + repair_idx);
    }

    // Full-range coordinate lookup returning [0, 0xFFFFFFFF] on valid packet_id, or kInvalidCoord (2^32).
    [[nodiscard]] static constexpr uint64_t packet_id_to_coord64(uint32_t K,
                                                                 uint32_t packet_id) noexcept {
        if (K == 0u || K > kMaxK) {
            return kInvalidCoord;
        }
        if (packet_id < K) {
            return static_cast<uint64_t>(packet_id);
        }
        const uint64_t T = static_cast<uint64_t>(next_pow2(K));
        const uint64_t r_idx = static_cast<uint64_t>(packet_id - K);
        if (T + r_idx >= kMaxCoordCount) {
            return kInvalidCoord;
        }
        return T + r_idx;
    }

    // Convenience uint32_t coordinate lookup for validated packet IDs (returns UINT32_MAX on invalid;
    // validate untrusted packet IDs with is_valid_packet_id() or packet_id_to_coord64() < kMaxCoordCount
    // since 0xFFFFFFFF is a valid coordinate whenever K == next_pow2(K)).
    [[nodiscard]] static constexpr uint32_t packet_id_to_coord(uint32_t K,
                                                               uint32_t packet_id) noexcept {
        const uint64_t c = packet_id_to_coord64(K, packet_id);
        return (c < kMaxCoordCount) ? static_cast<uint32_t>(c)
                                    : std::numeric_limits<uint32_t>::max();
    }

    [[nodiscard]] static constexpr Tier base_tier_for_k(uint32_t K) noexcept {
        if (K <= 1u) {
            return Tier::Tier8;
        }
        if (K > kMaxK) {
            return Tier::Tier32;
        }
        return tier_for_coord(next_pow2(K) - 1u);
    }

    [[nodiscard]] static constexpr Tier packet_tier(uint32_t K, uint32_t packet_id) noexcept {
        const Tier base = base_tier_for_k(K);
        const uint64_t c = packet_id_to_coord64(K, packet_id);
        const Tier c_tier = (c < kMaxCoordCount) ? tier_for_coord(static_cast<uint32_t>(c))
                                                 : Tier::Tier32;
        return (static_cast<uint8_t>(c_tier) > static_cast<uint8_t>(base)) ? c_tier : base;
    }

    // Maximum wire payload size of any repair packet for payload size S (= align_up(S, 4) = 4 * L).
    // Returns 0 on size_t overflow.
    [[nodiscard]] static constexpr size_t max_repair_wire_bytes(size_t S) noexcept {
        if (S > (std::numeric_limits<size_t>::max() - size_t{3u})) {
            return 0u;
        }
        return align_up(S, size_t{4u});
    }

    // Exact wire payload size for `packet_id` (returns 0 if K/packet_id out of domain or S overflows):
    //   - Source packets (packet_id < K): exact S bytes.
    //   - Tier 1 repairs (T <= 256 && coord < 256): exact S bytes.
    //   - Tier 2 / Tier 3 repairs (T > 256 || coord >= 256): align_up(S, 4) = 4 * L bytes.
    [[nodiscard]] static constexpr size_t packet_wire_bytes(size_t S,
                                                            uint32_t K,
                                                            uint32_t packet_id) noexcept {
        if (S == 0u || S > (std::numeric_limits<size_t>::max() - size_t{3u}) ||
            !is_valid_packet_id(K, packet_id)) {
            return 0u;
        }
        if (packet_id < K) {
            return S;
        }
        return (packet_tier(K, packet_id) == Tier::Tier8) ? S : align_up(S, size_t{4u});
    }

    // Unambiguous wire payload size for a 0-based `repair_idx` (packet_id = K + repair_idx,
    // coord = T + repair_idx). Returns 0 if K is invalid, S overflows, or repair_idx >= max_repair_count(K).
    [[nodiscard]] static constexpr size_t repair_wire_bytes_for_index(
        size_t S,
        uint32_t K,
        uint32_t repair_idx) noexcept {
        if (K == 0u || K > kMaxK || repair_idx >= max_repair_count(K)) {
            return 0u;
        }
        return packet_wire_bytes(S, K, K + repair_idx);
    }

    // Persistent Workspace bytes required for reset(K, S, ws, cfg).
    [[nodiscard]] static size_t required_workspace_bytes(
        uint32_t K,
        size_t S,
        const FountainConfig& cfg = {}) noexcept;

    // Temporary scratch Workspace bytes required for emit_repair / emit_repair_batch.
    // Passing max_threads == 1 covers both single-threaded emit and byte-slab-parallel emit
    // (large S). Passing max_threads > 1 additionally reserves per-worker scratch for
    // multi-coset parallel emit when S is small and batch count spans multiple cosets.
    // Returns 0 only on invalid arguments or size_t overflow (returns at least
    // kWorkspaceAlignment = 64 bytes for valid K == 1).
    [[nodiscard]] static size_t required_emit_scratch_bytes(
        uint32_t K,
        size_t S,
        uint32_t max_threads = 1u) noexcept;

    // Returns a conservative worst-case upper bound on temporary scratch Workspace bytes
    // required for emit_repair_set(..., count, ..., scratch) to execute whichever fastpath is
    // selected (per-block output-pruned fft_targets / pointwise fft_subcoset, or scattered
    // transposed-sparse multi-block eval) across up to min(max(1, max_threads), path_tasks, 128)
    // parallel workers (where `path_tasks` is the path's conservative upper-bound parallel task
    // count). Non-decreasing over `(count, max_threads)` inputs whose conservative upper bound
    // is representable in `size_t`. Returns 0 on invalid arguments, `count == 0`, or whenever
    // the conservative upper-bound estimate overflows `size_t` (a 0 overflow sentinel does not
    // imply that no specific call layout can fit in `size_t`, and callers on tight scratch may
    // still pass a smaller Workspace because emit_repair_set falls back automatically).
    // Returns kWorkspaceAlignment = 64 for valid K == 1 with count > 0.
    [[nodiscard]] static size_t required_emit_set_scratch_bytes(
        uint32_t K,
        size_t S,
        uint32_t count,
        uint32_t max_threads = 1u) noexcept;

    // ------------------------------------------------------------------------
    // Lifecycle & Source Encoding (Streaming Online OR Bulk Multi-Core)
    // ------------------------------------------------------------------------

    // Prepare encoder for a block of K source packets of S bytes each.
    // Allocates persistent quarter-plane polynomial storage from `ws` (zero heap allocations).
    [[nodiscard]] Status reset(uint32_t K,
                               size_t S,
                               Workspace& ws,
                               const FountainConfig& cfg = {}) noexcept;

    // Streaming online source ingestion: unpacks source packet `idx` in [0, K) (S bytes)
    // into quarter-planes and incrementally folds completed dyadic subtrees via
    // ctz(idx + 1) online IFFT_0 steps. Accepts sequential (optimal) or out-of-order idx.
    [[nodiscard]] Status add_source_packet(uint32_t idx, const uint8_t* data) noexcept;

    // Span-checked streaming source ingestion: validates initialized/unfinalized state,
    // `idx < source_count()`, and non-null `data.data()` (Status::InvalidArgument), then
    // exact payload size `data.size() == packet_bytes()` (Status::InvalidSize), before
    // forwarding to add_source_packet(idx, data.data()) for duplicate detection and ingestion.
    [[nodiscard]] Status add_source_packet(uint32_t idx, ConstByteSpan data) noexcept {
        if (!initialized_ || finalized_ || idx >= k_ || data.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (data.size() != packet_bytes_) {
            return Status::InvalidSize;
        }
        return add_source_packet(idx, data.data());
    }

    // Complete streaming source encoding by sweeping only the incomplete right spine
    // (zero_hi pruned butterflies for shortened [K, T)). Requires all K source packets added.
    [[nodiscard]] Status finalize_source(ParallelForFn parallel_for = {}) noexcept;

    // Bulk multi-core encode: ingests all K source packets from src_ptrs[0..K-1] (each S bytes)
    // and executes parallel (pruned) IFFT_0, finalizing the encoder for repair emission.
    // May be called repeatedly after a single reset(K, S, ws) to encode consecutive blocks.
    [[nodiscard]] Status encode_block(const uint8_t* const* src_ptrs,
                                      ParallelForFn parallel_for = {}) noexcept;

    // ------------------------------------------------------------------------
    // Rateless Repair Emission (Lazy Tier 1 -> 2 -> 3, w^1 Micro-Batched)
    // ------------------------------------------------------------------------

    // Emit one repair packet for 0-based `repair_idx` (packet_id = K + repair_idx,
    // domain coord = T + repair_idx). Writes exact repair_wire_bytes_for_index(S, K, repair_idx)
    // bytes into `out`, and optionally stores the written byte count in `*out_bytes`.
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     uint8_t* out,
                                     Workspace& scratch,
                                     size_t* out_bytes = nullptr) noexcept;

    // Span-checked single-repair emission: validates initialized/finalized state and non-null
    // `out.data()` (Status::InvalidArgument), `repair_idx < max_repair_count(source_count())`
    // (Status::CapacityExceeded), and `out.size() >= repair_wire_bytes_for_index(packet_bytes(),
    // source_count(), repair_idx)` (Status::InvalidSize, catching odd-S Tier 1 -> Tier 2/3
    // buffer shortfalls before writing `out`, `*out_bytes`, or encoder state). Writes exact
    // `wire_len` bytes into `out[0..wire_len-1]` (leaving trailing bytes untouched) and
    // optionally stores `wire_len` in `*out_bytes`.
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     ByteSpan out,
                                     Workspace& scratch,
                                     size_t* out_bytes = nullptr) noexcept {
        if (!initialized_ || !finalized_ || out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (repair_idx >= max_repair_count(k_)) {
            return Status::CapacityExceeded;
        }
        const size_t wire_len = repair_wire_bytes_for_index(packet_bytes_, k_, repair_idx);
        if (wire_len == 0u || out.size() < wire_len) {
            return Status::InvalidSize;
        }
        return emit_repair(repair_idx, out.data(), scratch, out_bytes);
    }

    // Emit one repair packet directly into 4 caller-supplied quarter-plane buffers.
    // Returns Status::InvalidSize if `out_planes.plane_bytes < plane_bytes()`,
    // Status::InvalidArgument if uninitialized/unfinalized or any `out_planes.plane[0..3]`
    // is null, and Status::CapacityExceeded if `repair_idx >= max_repair_count(k())`.
    [[nodiscard]] Status emit_repair_planes(uint32_t repair_idx,
                                            QuarterPlaneView out_planes,
                                            Workspace& scratch) noexcept;

    // Emit `count` consecutive repair packets starting at `start_repair_idx`
    // (repair_idx = start_repair_idx + i, packet_id = K + start_repair_idx + i).
    // Writes exact repair_wire_bytes_for_index(S, K, start_repair_idx + i) bytes into `out_ptrs[i]`.
    [[nodiscard]] Status emit_repair_batch(uint32_t start_repair_idx,
                                           uint32_t count,
                                           uint8_t* const* out_ptrs,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for = {}) noexcept;

    // Emit an arbitrary caller-specified set of `count` repairs at `repair_indices[0..count-1]`
    // (may be unsorted, sparse, cross-tier, or contain duplicates) into `out_ptrs[0..count-1]`,
    // preserving caller order and handling duplicate indices identically on every dispatch path.
    // For constant polynomials (K == 1, T == 1), packs the stored quarter-planes directly into
    // each output without transform kernels. For T > 1, dense / few-block calls evaluate per
    // block directly on `polynomial_planes()`: multi-target blocks use w^1 output-pruned
    // `fft_targets_gf{8,16,32}`, while singleton blocks (1 unique target in a block) and the
    // minimal-scratch fallback evaluate pointwise via `fft_subcoset_gf{8,16,32}`. Qualifying
    // scattered Tier 2/3 chunks (>= 16 distinct blocks, T >= 32, selected by an analytical
    // butterfly-cost crossover, keeping pure-Tier16 chunks in GF16 and promoting only
    // boundary-spanning chunks to Tier32 when beneficial) evaluate in O(T log T + k_c log^2 k_c)
    // via transposed sparse payload evaluation (`eval_sparse_payload_slab_gf{16,32}`), falling
    // back automatically to per-block evaluation (and pointwise `fft_subcoset_gf*` on tight
    // scratch) when scratch is limited.
    [[nodiscard]] Status emit_repair_set(const uint32_t* repair_indices,
                                         uint32_t count,
                                         uint8_t* const* out_ptrs,
                                         Workspace& scratch,
                                         ParallelForFn parallel_for = {}) noexcept;

    // ------------------------------------------------------------------------
    // Diagnostics & Accessors
    // ------------------------------------------------------------------------

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool finalized() const noexcept { return finalized_; }
    [[nodiscard]] uint32_t source_count() const noexcept { return k_; }
    [[nodiscard]] uint32_t domain_size() const noexcept { return domain_t_; }
    [[nodiscard]] uint32_t domain_log2() const noexcept { return log_t_; }
    [[nodiscard]] size_t packet_bytes() const noexcept { return packet_bytes_; }
    [[nodiscard]] size_t plane_bytes() const noexcept { return plane_bytes_; }
    [[nodiscard]] size_t plane_stride() const noexcept { return row_stride_; }
    [[nodiscard]] uint32_t added_source_count() const noexcept { return added_count_; }
    [[nodiscard]] Tier base_tier() const noexcept { return base_tier_; }
    [[nodiscard]] Tier active_tier() const noexcept { return active_tier_; }
    [[nodiscard]] uint64_t emitted_repairs() const noexcept { return emitted_repairs_; }
    [[nodiscard]] const FountainConfig& config() const noexcept { return config_; }

    // Read-only view of the finalized novel-basis polynomial quarter-planes (T rows each,
    // each row `plane_stride()` bytes with trailing padding [plane_bytes(), plane_stride()) zeroed).
    // Returns an empty view (nullptr planes, 0 bytes) when not initialized or not yet finalized.
    [[nodiscard]] ConstQuarterPlaneView polynomial_planes() const noexcept {
        if (!initialized_ || !finalized_) {
            return ConstQuarterPlaneView{};
        }
        return ConstQuarterPlaneView{
            {plane_[0], plane_[1], plane_[2], plane_[3]},
            plane_bytes_,
            row_stride_,
        };
    }

private:
    void ensure_epoch_dual_(uint32_t epoch, const ParallelForFn& parallel_for) noexcept;
    void dfs_eval_leaf_(uint32_t epoch,
                        uint32_t local_blk,
                        uint32_t leaf,
                        const ParallelForFn& parallel_for) noexcept;

    uint8_t* plane_[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* cache_plane_[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* epoch_dual_[2] = {nullptr, nullptr};
    uint8_t* dfs_dual_[2] = {nullptr, nullptr};
    uint8_t* present_mask_ = nullptr;

    uint32_t k_ = 0u;
    uint32_t domain_t_ = 0u;
    uint32_t log_t_ = 0u;
    size_t packet_bytes_ = 0u;
    size_t plane_bytes_ = 0u;
    size_t simd_bytes_ = 0u;
    size_t row_stride_ = 0u;
    size_t dual_bytes_ = 0u;
    size_t dual_simd_bytes_ = 0u;
    size_t dual_stride_ = 0u;

    uint32_t added_count_ = 0u;
    uint32_t folded_prefix_ = 0u;
    uint32_t cache_rows_ = 0u;
    uint32_t cache_log_rows_ = 0u;
    uint32_t cache_blk_ = 0u;
    uint32_t cache_sub_offset_ = 0u;
    bool cache_valid_ = false;

    uint32_t epoch_rows_ = 0u;
    uint32_t epoch_log_rows_ = 0u;
    uint32_t epoch_cache_epoch_ = 0u;
    bool epoch_valid_ = false;

    uint32_t dfs_leaf_log_ = 0u;
    uint32_t dfs_epoch_ = 0u;
    uint32_t dfs_local_blk_ = 0u;
    uint32_t dfs_next_leaf_ = 0u;
    bool dfs_valid_ = false;

    uint32_t last_t3_epoch_ = 0u;
    uint32_t last_t3_hits_ = 0u;

    Tier base_tier_ = Tier::Tier8;
    Tier active_tier_ = Tier::Tier8;
    uint64_t emitted_repairs_ = 0u;
    FountainConfig config_{};
    bool initialized_ = false;
    bool finalized_ = false;
};

// ============================================================================
// Mode 1: FountainDecoder
//
// Thread-Safety, Lifetime & Aliasing Contract:
//   - A single FountainDecoder instance is NOT safe for concurrent calls across threads
//     (e.g. concurrent add_packet / decode / diagnostic reads); callers must externally
//     serialize calls on the same instance.
//   - Multi-core scaling is provided via ParallelForFn, which MUST partition [begin, end)
//     into pairwise-disjoint subranges and synchronously join all workers before returning.
//   - Caller must keep the Workspace passed to reset() alive and un-rewound for the
//     lifetime of the initialized FountainDecoder.
//   - Output packet buffers `out_src_ptrs[0..K-1]` must be pairwise disjoint, disjoint from
//     the `out_src_ptrs` pointer array itself, and disjoint from the decoder's live Workspace
//     memory. For `decode_block()`:
//       * Reconstructed lost-source outputs `out_src_ptrs[l]` must be disjoint from all
//         `packet_ptrs[j]` input buffers, and every `out_src_ptrs[i]` must be disjoint from
//         all repair input buffers `packet_ptrs[j]` (where `packet_ids[j] >= K`).
//       * Surviving source outputs `out_src_ptrs[s]` (when non-null) MAY alias or overlap
//         surviving source input buffers `packet_ptrs[j]` (exact `out_src_ptrs[s] ==
//         packet_ptrs[j]` for `packet_ids[j] == s` is a zero-copy in-place no-op; swaps,
//         rotations, and partial overlaps among surviving source buffers are staged safely).
// ============================================================================

class FountainDecoder {
public:
    static constexpr uint32_t kMaxK = FountainEncoder::kMaxK;
    static constexpr uint32_t kMaxRepairableK = FountainEncoder::kMaxRepairableK;

    FountainDecoder() noexcept = default;
    ~FountainDecoder() noexcept = default;

    FountainDecoder(const FountainDecoder&) = delete;
    FountainDecoder& operator=(const FountainDecoder&) = delete;

    FountainDecoder(FountainDecoder&& other) noexcept;
    FountainDecoder& operator=(FountainDecoder&& other) noexcept;

    // Total Workspace bytes required by reset() + add_packet() + decode() (zero heap allocations).
    [[nodiscard]] static size_t required_workspace_bytes(
        uint32_t K,
        size_t S,
        const FountainConfig& cfg = {},
        uint32_t max_threads = 1u) noexcept;

    // Convenience 3-argument overload using default FountainConfig{}:
    // equivalent to required_workspace_bytes(K, S, FountainConfig{}, max_threads).
    // Constrained deduced integral template so untyped braced-init-lists (e.g. `{}` or `{4u}`)
    // stay bound to the `const FountainConfig&` overload; values <= 0 clamp to 0u (normalized
    // to 1u) and values > UINT32_MAX clamp to UINT32_MAX.
    template <typename T>
        requires (std::is_integral_v<T> && !std::is_same_v<T, bool>)
    [[nodiscard]] static size_t required_workspace_bytes(
        uint32_t K,
        size_t S,
        T max_threads) noexcept {
        uint32_t clamped = 0u;
        if constexpr (std::is_signed_v<T>) {
            if (max_threads > T{0}) {
                using U = std::make_unsigned_t<T>;
                const U u = static_cast<U>(max_threads);
                if constexpr (sizeof(U) > sizeof(uint32_t)) {
                    constexpr U kMaxU32 = static_cast<U>(std::numeric_limits<uint32_t>::max());
                    clamped = (u > kMaxU32) ? std::numeric_limits<uint32_t>::max()
                                            : static_cast<uint32_t>(u);
                } else {
                    clamped = static_cast<uint32_t>(u);
                }
            }
        } else if constexpr (sizeof(T) > sizeof(uint32_t)) {
            constexpr T kMaxU32 = static_cast<T>(std::numeric_limits<uint32_t>::max());
            clamped = (max_threads > kMaxU32) ? std::numeric_limits<uint32_t>::max()
                                              : static_cast<uint32_t>(max_threads);
        } else {
            clamped = static_cast<uint32_t>(max_threads);
        }
        return required_workspace_bytes(K, S, FountainConfig{}, clamped);
    }

    // Reset decoder for a new block of K source packets of S bytes each.
    // All decoder buffers, locator tables, and decode scratch are allocated from `ws`.
    [[nodiscard]] Status reset(uint32_t K,
                               size_t S,
                               Workspace& ws,
                               const FountainConfig& cfg = {}) noexcept;

    // Ingest one received packet:
    //   - Source packet (packet_id < K): `len` must equal S (or align_up(S, 4)).
    //   - Tier 1 repair (T <= 256 && coord < 256): `len` must equal S (or align_up(S, 4)).
    //   - Tier 2 / Tier 3 repair (T > 256 || coord >= 256): `len` must equal align_up(S, 4).
    // IMPORTANT (odd-S slack safety): For source packets and Tier-1 repairs, unpacking MUST
    // use `effective_len = FountainEncoder::packet_wire_bytes(S, K, packet_id)` (= S), ignoring
    // any trailing slack bytes in [S, align_up(S, 4)) so bytes [S, 4*L) stay strictly 0 across
    // Tier 1 -> Tier 2/3 escalation!
    // Returns:
    //   - Status::Ok on acceptance (or when already having >= K distinct packets).
    //   - Status::DuplicatePacket if `packet_id` is currently retained by the decoder (source
    //     packets are retained permanently; surplus repairs evicted by lower-coordinate
    //     replacement are no longer retained and may replay as ignored Status::Ok).
    //   - Status::InvalidSize if `len` violates the wire size contract above.
    //   - Status::CapacityExceeded if `!FountainEncoder::is_valid_packet_id(K, packet_id)`
    //     (i.e. `packet_id_to_coord64(K, packet_id) >= FountainEncoder::kMaxCoordCount`).
    [[nodiscard]] Status add_packet(uint32_t packet_id,
                                    const uint8_t* data,
                                    size_t len) noexcept;

    // Span-checked packet ingestion: forwards `(data.data(), data.size())` directly to
    // add_packet(packet_id, const uint8_t*, size_t), preserving identical state, null-data,
    // horizon, wire-size, and duplicate-packet validation.
    [[nodiscard]] Status add_packet(uint32_t packet_id, ConstByteSpan data) noexcept {
        return add_packet(packet_id, data.data(), data.size());
    }

    // True once reset() has prepared staged planes and K distinct valid packets have been
    // accepted via add_packet() (ready for decode()). Always false after a borrowed one-shot
    // decode_block() call (which does not retain staged quarter-planes for subsequent
    // add_packet()/decode()).
    [[nodiscard]] bool can_decode() const noexcept {
        return state_ != nullptr && planes_populated_ &&
               (received_source_count_ + received_repair_count_) >= k_;
    }

    // Reconstruct all K source packets into out_src_ptrs[0..K-1] (each >= S bytes).
    // Surviving source packets are copied into out_src_ptrs[m] when non-null;
    // lost source packets are reconstructed into out_src_ptrs[l] (must be non-null).
    // Returns Status::InvalidArgument if uninitialized, out_src_ptrs == nullptr, or after a
    // borrowed decode_block() call (staged planes not retained; call reset() first); returns
    // Status::NeedMorePackets if fewer than K distinct packets have been accepted.
    [[nodiscard]] Status decode(uint8_t* const* out_src_ptrs,
                                ParallelForFn parallel_for = {}) noexcept;

    // Convenience one-shot bulk decode: resets decoder on `ws`, borrowing `packet_ptrs` for the
    // call (staging quarter-planes internally only when a fallback regime requires it; staged
    // planes are not retained for subsequent `add_packet()`/`decode()`). If `packet_lens ==
    // nullptr`, assumes canonical `FountainEncoder::packet_wire_bytes(S, K, ids[i])`, and
    // reconstructs all K source packets into `out_src_ptrs[0..K-1]`.
    // On any failure, `decode_block()` rewinds `ws` to its entry mark and resets the decoder to
    // an uninitialized state (`initialized() == false`, `can_decode() == false`, zeroed counts,
    // stats, and default `config()`), leaving caller output buffers untouched.
    // On success, because `decode_block()` does not retain staged planes, `can_decode()` is
    // `false` afterwards and subsequent `add_packet()` / `decode()` calls require a fresh
    // `reset()`, while diagnostics (`last_stats()`, `active_tier()`, `received_*_count()`)
    // remain inspectable.
    [[nodiscard]] Status decode_block(uint32_t K,
                                      size_t S,
                                      const uint32_t* packet_ids,
                                      const uint8_t* const* packet_ptrs,
                                      const size_t* packet_lens,
                                      uint32_t packet_count,
                                      uint8_t* const* out_src_ptrs,
                                      Workspace& ws,
                                      ParallelForFn parallel_for = {},
                                      const FountainConfig& cfg = {}) noexcept;

    // ------------------------------------------------------------------------
    // Diagnostics & Accessors
    // ------------------------------------------------------------------------

    [[nodiscard]] bool initialized() const noexcept { return state_ != nullptr; }
    [[nodiscard]] uint32_t source_count() const noexcept { return k_; }
    [[nodiscard]] uint32_t domain_size() const noexcept { return domain_t_; }
    [[nodiscard]] size_t packet_bytes() const noexcept { return packet_bytes_; }
    [[nodiscard]] uint32_t received_source_count() const noexcept { return received_source_count_; }
    [[nodiscard]] uint32_t received_repair_count() const noexcept { return received_repair_count_; }
    [[nodiscard]] uint32_t received_count() const noexcept {
        return received_source_count_ + received_repair_count_;
    }
    [[nodiscard]] uint32_t missing_source_count() const noexcept {
        return (k_ > received_source_count_) ? (k_ - received_source_count_) : 0u;
    }
    [[nodiscard]] Tier active_tier() const noexcept { return active_tier_; }
    [[nodiscard]] FountainDecodeRegime last_regime_used() const noexcept { return stats_.regime; }
    [[nodiscard]] const FountainDecodeStats& last_stats() const noexcept { return stats_; }
    [[nodiscard]] const FountainConfig& config() const noexcept { return config_; }

private:
    detail::FountainDecoderState* state_ = nullptr;
    uint32_t k_ = 0u;
    uint32_t domain_t_ = 0u;
    size_t packet_bytes_ = 0u;
    uint32_t received_source_count_ = 0u;
    uint32_t received_repair_count_ = 0u;
    Tier active_tier_ = Tier::Tier8;
    FountainConfig config_{};
    FountainDecodeStats stats_{};
    bool planes_populated_ = false;
};

}  // namespace serval
