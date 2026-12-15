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
#include <utility>

#include "cheetah_rateless/types.hpp"
#include "cheetah_rateless/workspace.hpp"

namespace serval {

namespace detail {
struct FountainDecoderState;
struct FountainRandomRepairIndexState;
struct FountainDecodePlanState;

// Runtime pointer-range disjointness helper: empty ranges always succeed; non-empty
// null pointers return Status::InvalidArgument; address wrap returns Status::InvalidSize;
// overlapping byte intervals return Status::InvalidArgument.
[[nodiscard]] inline Status fountain_check_disjoint_ranges(const void* a_ptr,
                                                           size_t a_len,
                                                           const void* b_ptr,
                                                           size_t b_len) noexcept {
    if (a_len == 0u || b_len == 0u) {
        return Status::Ok;
    }
    if (a_ptr == nullptr || b_ptr == nullptr) {
        return Status::InvalidArgument;
    }
    const uintptr_t a_start = reinterpret_cast<uintptr_t>(a_ptr);
    const uintptr_t b_start = reinterpret_cast<uintptr_t>(b_ptr);
    if (a_len > std::numeric_limits<uintptr_t>::max() - a_start ||
        b_len > std::numeric_limits<uintptr_t>::max() - b_start) {
        return Status::InvalidSize;
    }
    const uintptr_t a_end = a_start + static_cast<uintptr_t>(a_len);
    const uintptr_t b_end = b_start + static_cast<uintptr_t>(b_len);
    if (a_start < b_end && b_start < a_end) {
        return Status::InvalidArgument;
    }
    return Status::Ok;
}

// Runtime address-wrap and disjointness helper for `FountainEncoder::emit_repair(ByteSpan, ..., out_bytes)`.
[[nodiscard]] inline Status fountain_check_out_bytes_disjoint(const uint8_t* out,
                                                              size_t wire_len,
                                                              const size_t* out_bytes) noexcept {
    if (out == nullptr) {
        return Status::InvalidArgument;
    }
    const uintptr_t a_start = reinterpret_cast<uintptr_t>(out);
    if (wire_len > std::numeric_limits<uintptr_t>::max() - a_start) {
        return Status::InvalidSize;
    }
    if (out_bytes == nullptr) {
        return Status::Ok;
    }
    const uintptr_t b_start = reinterpret_cast<uintptr_t>(out_bytes);
    const size_t b_len = sizeof(*out_bytes);
    if (b_len > std::numeric_limits<uintptr_t>::max() - b_start) {
        return Status::InvalidSize;
    }
    const uintptr_t a_end = a_start + static_cast<uintptr_t>(wire_len);
    const uintptr_t b_end = b_start + static_cast<uintptr_t>(b_len);
    if (a_start < b_end && b_start < a_end) {
        return Status::InvalidArgument;
    }
    return Status::Ok;
}
}  // namespace detail

// ============================================================================
// Mode 1 Configuration, Regime Diagnostics & Stats
// ============================================================================

// Nominal Mode 1 decode regime classification derived deterministically from
// (K, T, e_0, repair geometry, config). Preserved identically across 1T/MT,
// stateful/borrowed APIs, and internal opportunistic fastpaths (such as narrow-q
// aligned-grid acceleration or CCD-local collaborative dense blocking).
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

// Persistent cache footprint policy for FountainEncoder (opt-in RAM vs diode speed tradeoff):
//   - Full    (default): polynomial + epoch_dual_ + dfs_dual_ + micro-cache (~3.01x block RAM).
//   - NoDfs   : omits persistent dfs_dual_ (~2.01x block RAM; -1.00 GiB at K=16,384, S=64 KiB).
//   - Minimal : polynomial + mask only; omits epoch_dual_, dfs_dual_, and micro-cache (~1.004x; -66.6%).
enum class FountainCachePolicy : uint8_t {
    Full = 0u,
    NoDfs = 1u,
    Minimal = 2u,
};

// Operating-point mode for opt-in caller-allocated FountainRandomRepairIndex (Wave D F2-A):
//   - Balanced (default): subfield-image compressed rational Hermite jet index
//                         (report.md §2.4; e.g. 98,040 rows / <= 760 probes at K = 16,384).
//   - Fast              : near-full low-degree hybrid rational jet index minimizing per-query
//                         probes (report.md §2.5; e.g. 507 probes at K = 16,384,
//                         1,527 probes at K = 65,536).
//   - Compact           : compact ~4x-block low-degree hybrid operating point minimizing
//                         persistent index RAM (report.md §2.6; e.g. 6,367 total reads
//                         at K = 16,384).
enum class RandomRepairIndexMode : uint8_t {
    Balanced = 0u,
    Fast = 1u,
    Compact = 2u,
};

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
    //   - parallel_min_work_bytes: min total byte footprint to engage ParallelForFn (256 KiB;
    //     Mode 1 Regime C sparse decode scales work by O(K log^2 K) so small-S sparse blocks
    //     such as K=1024, S=64 engage 1-CCD parallelism under AUTO).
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

    // Opt-in double-buffered incremental GF(2^16) Tier-3 epoch rebase for FountainEncoder
    // (Wave D F3-Alt): when true (under Full or NoDfs cache policies that allocate epoch_dual_),
    // reserves a second epoch dual buffer and incrementally steps the next-epoch rebase across
    // sequential repair emissions to eliminate Tier-3 epoch-boundary latency spikes.
    // Default false: +0 B persistent workspace and identical legacy behavior.
    // Occupies existing trailing LP64 padding (sizeof(FountainConfig) remains 48 B on LP64;
    // grows 32 -> 36 B on 32-bit ILP32 targets).
    bool incremental_epoch_rebase = false;
};

struct FountainDecodeStats {
    FountainDecodeRegime regime = FountainDecodeRegime::None;  // Nominal dispatch regime classification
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

// Optional compact 16-byte little-endian framing header for Mode 1 packets, plus additive
// self-describing variable-width `M1-Var` (4..16 B) and session-known-(K, S) (4/6/8 B) profiles.
struct FountainPacketHeader {
    static constexpr size_t kEncodedBytes = 16u;
    static constexpr size_t kMinCompactBytes = 4u;
    static constexpr size_t kMaxCompactBytes = 16u;
    static constexpr size_t kSessionId4Bytes = 4u;
    static constexpr size_t kSessionBlk16Id4Bytes = 6u;
    static constexpr size_t kSessionBlk32Id4Bytes = 8u;

    uint32_t block_id = 0u;
    uint32_t packet_id = 0u;      // [0, k) = source; >= k = repair (repair_idx = packet_id - k)
    uint32_t k = 0u;              // Source block size K
    uint32_t payload_bytes = 0u;  // Original source payload size S

    // Structural validation for compact and session framing: exact intersection of
    // FountainPacketHeader::make() admission and nonzero FountainEncoder::packet_wire_bytes(
    // payload_bytes, k, packet_id) (1:1 with make() on LP64, and payload_bytes <= 0xFFFFFFFCu
    // on ILP32 so align_up(S, 4) never overflows 32-bit size_t; legacy make() is unchanged).
    [[nodiscard]] constexpr bool validate() const noexcept {
        if (k == 0u || k >= kMaxDomainSize || payload_bytes == 0u) {
            return false;
        }
        const size_t s = static_cast<size_t>(payload_bytes);
        if (s > (std::numeric_limits<size_t>::max() - size_t{3u})) {
            return false;
        }
        if (packet_id >= k) {
            const uint64_t T = static_cast<uint64_t>(next_pow2(k));
            const uint64_t r_idx = static_cast<uint64_t>(packet_id - k);
            if (T + r_idx >= kMaxCoordCount) {
                return false;
            }
        }
        return true;
    }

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

    // ------------------------------------------------------------------------
    // M1-Var Self-Describing Canonical Compact Header (4..16 B)
    //   byte 0 (tag):
    //     bits [1:0] = blk_code : 0->0B (0), 1->1B (1..255), 2->2B (256..65535), 3->4B (>=65536)
    //     bits [3:2] = pid_code : 0->1B, 1->2B, 2->3B, 3->4B
    //     bits [5:4] = k_code   : 0->1B, 1->2B, 2->3B for (k - 1); 3 is reserved/invalid
    //     bits [7:6] = s_code   : 0->1B, 1->2B, 2->3B, 3->4B for (payload_bytes - 1)
    //   Followed by little-endian block_id || packet_id || (k - 1) || (payload_bytes - 1).
    // ------------------------------------------------------------------------

    // Exact encoded length from leading tag byte, or 0 if reserved k_code == 3.
    [[nodiscard]] static constexpr size_t compact_encoded_size_from_tag(uint8_t tag) noexcept {
        const uint32_t blk_code = static_cast<uint32_t>(tag & 0x03u);
        const uint32_t pid_code = static_cast<uint32_t>((tag >> 2u) & 0x03u);
        const uint32_t k_code = static_cast<uint32_t>((tag >> 4u) & 0x03u);
        const uint32_t s_code = static_cast<uint32_t>((tag >> 6u) & 0x03u);
        if (k_code == 3u) {
            return 0u;
        }
        const size_t blk_bytes = (blk_code == 3u) ? size_t{4u} : static_cast<size_t>(blk_code);
        const size_t pid_bytes = static_cast<size_t>(pid_code) + size_t{1u};
        const size_t k_bytes = static_cast<size_t>(k_code) + size_t{1u};
        const size_t s_bytes = static_cast<size_t>(s_code) + size_t{1u};
        return size_t{1u} + blk_bytes + pid_bytes + k_bytes + s_bytes;
    }

    // Exact M1-Var encoded length in [4, 16], or 0 if `!validate()`.
    [[nodiscard]] constexpr size_t compact_serialized_size() const noexcept {
        if (!validate()) {
            return 0u;
        }
        const uint32_t blk_bytes =
            (block_id == 0u) ? 0u : ((block_id <= 0xFFu) ? 1u : ((block_id <= 0xFFFFu) ? 2u : 4u));
        const uint32_t pid_bytes =
            (packet_id <= 0xFFu)
                ? 1u
                : ((packet_id <= 0xFFFFu) ? 2u : ((packet_id <= 0xFFFFFFu) ? 3u : 4u));
        const uint32_t k_m1 = k - 1u;
        const uint32_t k_bytes = (k_m1 <= 0xFFu) ? 1u : ((k_m1 <= 0xFFFFu) ? 2u : 3u);
        const uint32_t s_m1 = payload_bytes - 1u;
        const uint32_t s_bytes =
            (s_m1 <= 0xFFu) ? 1u : ((s_m1 <= 0xFFFFu) ? 2u : ((s_m1 <= 0xFFFFFFu) ? 3u : 4u));
        return static_cast<size_t>(1u + blk_bytes + pid_bytes + k_bytes + s_bytes);
    }

    // Checked M1-Var serialization; mutates `out` and `out_written` ONLY on Status::Ok.
    // Admission matches validate() (intersection of make() and nonzero packet_wire_bytes()).
    // Runtime disjointness protects the entire supplied `out` span against `this` and `out_written`.
    [[nodiscard]] constexpr Status serialize_compact(ByteSpan out,
                                                     size_t& out_written) const noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kMinCompactBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const uintptr_t o_start = reinterpret_cast<uintptr_t>(out.data());
            const uintptr_t t_start = reinterpret_cast<uintptr_t>(this);
            const uintptr_t w_start = reinterpret_cast<uintptr_t>(&out_written);
            if (out.size() > std::numeric_limits<uintptr_t>::max() - o_start ||
                sizeof(FountainPacketHeader) > std::numeric_limits<uintptr_t>::max() - t_start ||
                sizeof(out_written) > std::numeric_limits<uintptr_t>::max() - w_start) {
                return Status::InvalidSize;
            }
        }
        const size_t need = compact_serialized_size();
        if (need == 0u) {
            return Status::InvalidArgument;
        }
        if (out.size() < need) {
            return Status::InvalidSize;
        }
        if (static_cast<const void*>(&out_written) == static_cast<const void*>(&block_id) ||
            static_cast<const void*>(&out_written) == static_cast<const void*>(&packet_id) ||
            static_cast<const void*>(&out_written) == static_cast<const void*>(&k) ||
            static_cast<const void*>(&out_written) == static_cast<const void*>(&payload_bytes)) {
            return Status::InvalidArgument;
        }
        if (!std::is_constant_evaluated()) {
            Status ov = detail::fountain_check_disjoint_ranges(
                this, sizeof(FountainPacketHeader), out.data(), out.size());
            if (ov != Status::Ok) {
                return ov;
            }
            ov = detail::fountain_check_disjoint_ranges(
                &out_written, sizeof(out_written), out.data(), out.size());
            if (ov != Status::Ok) {
                return ov;
            }
            ov = detail::fountain_check_disjoint_ranges(
                this, sizeof(FountainPacketHeader), &out_written, sizeof(out_written));
            if (ov != Status::Ok) {
                return ov;
            }
        }

        const uint32_t blk_code =
            (block_id == 0u) ? 0u : ((block_id <= 0xFFu) ? 1u : ((block_id <= 0xFFFFu) ? 2u : 3u));
        const uint32_t pid_code =
            (packet_id <= 0xFFu)
                ? 0u
                : ((packet_id <= 0xFFFFu) ? 1u : ((packet_id <= 0xFFFFFFu) ? 2u : 3u));
        const uint32_t k_m1 = k - 1u;
        const uint32_t k_code = (k_m1 <= 0xFFu) ? 0u : ((k_m1 <= 0xFFFFu) ? 1u : 2u);
        const uint32_t s_m1 = payload_bytes - 1u;
        const uint32_t s_code =
            (s_m1 <= 0xFFu) ? 0u : ((s_m1 <= 0xFFFFu) ? 1u : ((s_m1 <= 0xFFFFFFu) ? 2u : 3u));

        uint8_t* const dst = out.data();
        dst[0] = static_cast<uint8_t>(
            blk_code | (pid_code << 2u) | (k_code << 4u) | (s_code << 6u));
        size_t pos = 1u;

        auto put_le = [&](uint32_t v, size_t n) noexcept {
            for (size_t i = 0u; i < n; ++i) {
                dst[pos++] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
            }
        };
        const size_t blk_bytes = (blk_code == 3u) ? size_t{4u} : static_cast<size_t>(blk_code);
        put_le(block_id, blk_bytes);
        put_le(packet_id, static_cast<size_t>(pid_code) + size_t{1u});
        put_le(k_m1, static_cast<size_t>(k_code) + size_t{1u});
        put_le(s_m1, static_cast<size_t>(s_code) + size_t{1u});

        out_written = pos;
        return Status::Ok;
    }

    // Checked canonical M1-Var deserialization; mutates `out` and `out_consumed` ONLY on Status::Ok.
    // Admission matches validate() (intersection of make() and nonzero packet_wire_bytes()).
    // Runtime disjointness protects the entire supplied `in` span against `out` and `out_consumed`.
    [[nodiscard]] static constexpr Status deserialize_compact(ConstByteSpan in,
                                                              FountainPacketHeader& out,
                                                              size_t& out_consumed) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.size() < kMinCompactBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const uintptr_t i_start = reinterpret_cast<uintptr_t>(in.data());
            const uintptr_t o_start = reinterpret_cast<uintptr_t>(&out);
            const uintptr_t c_start = reinterpret_cast<uintptr_t>(&out_consumed);
            if (in.size() > std::numeric_limits<uintptr_t>::max() - i_start ||
                sizeof(FountainPacketHeader) > std::numeric_limits<uintptr_t>::max() - o_start ||
                sizeof(out_consumed) > std::numeric_limits<uintptr_t>::max() - c_start) {
                return Status::InvalidSize;
            }
        }
        const uint8_t* const src = in.data();
        const uint8_t tag = src[0];
        const size_t need = compact_encoded_size_from_tag(tag);
        if (need == 0u) {
            return Status::InvalidArgument;
        }
        if (in.size() < need) {
            return Status::InvalidSize;
        }
        if (static_cast<const void*>(&out_consumed) == static_cast<const void*>(&out.block_id) ||
            static_cast<const void*>(&out_consumed) == static_cast<const void*>(&out.packet_id) ||
            static_cast<const void*>(&out_consumed) == static_cast<const void*>(&out.k) ||
            static_cast<const void*>(&out_consumed) == static_cast<const void*>(&out.payload_bytes)) {
            return Status::InvalidArgument;
        }
        if (!std::is_constant_evaluated()) {
            Status ov = detail::fountain_check_disjoint_ranges(
                src, in.size(), &out, sizeof(FountainPacketHeader));
            if (ov != Status::Ok) {
                return ov;
            }
            ov = detail::fountain_check_disjoint_ranges(
                src, in.size(), &out_consumed, sizeof(out_consumed));
            if (ov != Status::Ok) {
                return ov;
            }
            ov = detail::fountain_check_disjoint_ranges(
                &out, sizeof(FountainPacketHeader), &out_consumed, sizeof(out_consumed));
            if (ov != Status::Ok) {
                return ov;
            }
        }

        const uint32_t blk_code = static_cast<uint32_t>(tag & 0x03u);
        const uint32_t pid_code = static_cast<uint32_t>((tag >> 2u) & 0x03u);
        const uint32_t k_code = static_cast<uint32_t>((tag >> 4u) & 0x03u);
        const uint32_t s_code = static_cast<uint32_t>((tag >> 6u) & 0x03u);

        size_t pos = 1u;
        auto get_le = [&](size_t n) noexcept -> uint32_t {
            uint32_t v = 0u;
            for (size_t i = 0u; i < n; ++i) {
                v |= static_cast<uint32_t>(src[pos++]) << (i * 8u);
            }
            return v;
        };

        const size_t blk_bytes = (blk_code == 3u) ? size_t{4u} : static_cast<size_t>(blk_code);
        const uint32_t blk = get_le(blk_bytes);
        if ((blk_code == 1u && blk == 0u) ||
            (blk_code == 2u && blk < 0x100u) ||
            (blk_code == 3u && blk < 0x10000u)) {
            return Status::InvalidArgument;
        }

        const uint32_t pid = get_le(static_cast<size_t>(pid_code) + size_t{1u});
        if ((pid_code == 1u && pid < 0x100u) ||
            (pid_code == 2u && pid < 0x10000u) ||
            (pid_code == 3u && pid < 0x1000000u)) {
            return Status::InvalidArgument;
        }

        const uint32_t k_m1 = get_le(static_cast<size_t>(k_code) + size_t{1u});
        if ((k_code == 1u && k_m1 < 0x100u) ||
            (k_code == 2u && k_m1 < 0x10000u) ||
            k_m1 >= (kMaxDomainSize - 1u)) {
            return Status::InvalidArgument;
        }

        const uint32_t s_m1 = get_le(static_cast<size_t>(s_code) + size_t{1u});
        if ((s_code == 1u && s_m1 < 0x100u) ||
            (s_code == 2u && s_m1 < 0x10000u) ||
            (s_code == 3u && s_m1 < 0x1000000u) ||
            s_m1 == std::numeric_limits<uint32_t>::max()) {
            return Status::InvalidArgument;
        }

        FountainPacketHeader h{};
        h.block_id = blk;
        h.packet_id = pid;
        h.k = k_m1 + 1u;
        h.payload_bytes = s_m1 + 1u;
        if (!h.validate()) {
            return Status::InvalidArgument;
        }

        out = h;
        out_consumed = need;
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Session-Known (K, S) Profiles: M1-S4 (4 B), M1-B6 (6 B), M1-B8 (8 B)
    //   Admission matches validate() (intersection of make() and nonzero packet_wire_bytes()).
    //   Runtime disjointness protects the entire supplied span against `this` / `out`.
    // ------------------------------------------------------------------------

    [[nodiscard]] constexpr Status serialize_session_id4(ByteSpan out) const noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kSessionId4Bytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::fountain_check_disjoint_ranges(
                this, sizeof(FountainPacketHeader), out.data(), out.size());
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (!validate()) {
            return Status::InvalidArgument;
        }
        uint8_t* const dst = out.data();
        dst[0] = static_cast<uint8_t>(packet_id & 0xFFu);
        dst[1] = static_cast<uint8_t>((packet_id >> 8u) & 0xFFu);
        dst[2] = static_cast<uint8_t>((packet_id >> 16u) & 0xFFu);
        dst[3] = static_cast<uint8_t>((packet_id >> 24u) & 0xFFu);
        return Status::Ok;
    }

    [[nodiscard]] static constexpr Status deserialize_session_id4(
        ConstByteSpan in,
        uint32_t session_block_id,
        uint32_t session_k,
        uint32_t session_s,
        FountainPacketHeader& out) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.size() < kSessionId4Bytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::fountain_check_disjoint_ranges(
                in.data(), in.size(), &out, sizeof(FountainPacketHeader));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        const uint8_t* const src = in.data();
        FountainPacketHeader h{};
        h.block_id = session_block_id;
        h.packet_id = static_cast<uint32_t>(src[0]) |
                      (static_cast<uint32_t>(src[1]) << 8u) |
                      (static_cast<uint32_t>(src[2]) << 16u) |
                      (static_cast<uint32_t>(src[3]) << 24u);
        h.k = session_k;
        h.payload_bytes = session_s;
        if (!h.validate()) {
            return Status::InvalidArgument;
        }
        out = h;
        return Status::Ok;
    }

    [[nodiscard]] constexpr Status serialize_session_blk16_id4(ByteSpan out) const noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kSessionBlk16Id4Bytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::fountain_check_disjoint_ranges(
                this, sizeof(FountainPacketHeader), out.data(), out.size());
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (!validate() || block_id > 0xFFFFu) {
            return Status::InvalidArgument;
        }
        uint8_t* const dst = out.data();
        dst[0] = static_cast<uint8_t>(block_id & 0xFFu);
        dst[1] = static_cast<uint8_t>((block_id >> 8u) & 0xFFu);
        dst[2] = static_cast<uint8_t>(packet_id & 0xFFu);
        dst[3] = static_cast<uint8_t>((packet_id >> 8u) & 0xFFu);
        dst[4] = static_cast<uint8_t>((packet_id >> 16u) & 0xFFu);
        dst[5] = static_cast<uint8_t>((packet_id >> 24u) & 0xFFu);
        return Status::Ok;
    }

    [[nodiscard]] static constexpr Status deserialize_session_blk16_id4(
        ConstByteSpan in,
        uint32_t session_k,
        uint32_t session_s,
        FountainPacketHeader& out) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.size() < kSessionBlk16Id4Bytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::fountain_check_disjoint_ranges(
                in.data(), in.size(), &out, sizeof(FountainPacketHeader));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        const uint8_t* const src = in.data();
        FountainPacketHeader h{};
        h.block_id = static_cast<uint32_t>(src[0]) |
                     (static_cast<uint32_t>(src[1]) << 8u);
        h.packet_id = static_cast<uint32_t>(src[2]) |
                      (static_cast<uint32_t>(src[3]) << 8u) |
                      (static_cast<uint32_t>(src[4]) << 16u) |
                      (static_cast<uint32_t>(src[5]) << 24u);
        h.k = session_k;
        h.payload_bytes = session_s;
        if (!h.validate()) {
            return Status::InvalidArgument;
        }
        out = h;
        return Status::Ok;
    }

    [[nodiscard]] constexpr Status serialize_session_blk32_id4(ByteSpan out) const noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kSessionBlk32Id4Bytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::fountain_check_disjoint_ranges(
                this, sizeof(FountainPacketHeader), out.data(), out.size());
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (!validate()) {
            return Status::InvalidArgument;
        }
        uint8_t* const dst = out.data();
        dst[0] = static_cast<uint8_t>(block_id & 0xFFu);
        dst[1] = static_cast<uint8_t>((block_id >> 8u) & 0xFFu);
        dst[2] = static_cast<uint8_t>((block_id >> 16u) & 0xFFu);
        dst[3] = static_cast<uint8_t>((block_id >> 24u) & 0xFFu);
        dst[4] = static_cast<uint8_t>(packet_id & 0xFFu);
        dst[5] = static_cast<uint8_t>((packet_id >> 8u) & 0xFFu);
        dst[6] = static_cast<uint8_t>((packet_id >> 16u) & 0xFFu);
        dst[7] = static_cast<uint8_t>((packet_id >> 24u) & 0xFFu);
        return Status::Ok;
    }

    [[nodiscard]] static constexpr Status deserialize_session_blk32_id4(
        ConstByteSpan in,
        uint32_t session_k,
        uint32_t session_s,
        FountainPacketHeader& out) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.size() < kSessionBlk32Id4Bytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::fountain_check_disjoint_ranges(
                in.data(), in.size(), &out, sizeof(FountainPacketHeader));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        const uint8_t* const src = in.data();
        FountainPacketHeader h{};
        h.block_id = static_cast<uint32_t>(src[0]) |
                     (static_cast<uint32_t>(src[1]) << 8u) |
                     (static_cast<uint32_t>(src[2]) << 16u) |
                     (static_cast<uint32_t>(src[3]) << 24u);
        h.packet_id = static_cast<uint32_t>(src[4]) |
                      (static_cast<uint32_t>(src[5]) << 8u) |
                      (static_cast<uint32_t>(src[6]) << 16u) |
                      (static_cast<uint32_t>(src[7]) << 24u);
        h.k = session_k;
        h.payload_bytes = session_s;
        if (!h.validate()) {
            return Status::InvalidArgument;
        }
        out = h;
        return Status::Ok;
    }
};

static_assert(std::is_trivially_copyable_v<FountainPacketHeader>);
static_assert(std::is_standard_layout_v<FountainPacketHeader>);

// ============================================================================
// Mode 1: FountainEncoder
//
// Thread-Safety & Parallelism Contract:
//   - Concurrent Read-Only (`const`) Contract: Once `encode_block()` or `finalize_source()`
//     returns `Status::Ok` and is published to reader threads via a happens-before
//     synchronization edge, any number of threads may concurrently invoke any `const`-qualified
//     method on the same `const FountainEncoder&` — including `emit_repair(...) const`,
//     `emit_repair_planes(...) const`, `emit_repair_batch(...) const`,
//     `emit_repair_set(...) const`, `polynomial_planes()`, and all `const` accessors — with
//     zero encoder locks, zero shared mutable encoder state, and zero heap allocations
//     (leaving `active_tier()`, `emitted_repairs()`, and all internal caches untouched),
//     provided each concurrent caller's writable storage (`Workspace& scratch` at or above its
//     entry mark, output buffers `out` / `out_ptrs[i]` / `out_planes.plane[0..3]`, and
//     `out_bytes`) is disjoint from all storage read or written by every other concurrent call
//     (sharing read-only `repair_indices` across concurrent `const` calls is permitted, and any
//     shared `ParallelForFn` must itself be safe for concurrent calls, e.g.
//     `ThreadPool::parallel_for_fn()`).
//   - IMPORTANT (Overload Resolution): Callers holding a non-`const` `FountainEncoder` MUST
//     bind a `const` reference (e.g. `const auto& cenc = std::as_const(enc);` or
//     `std::as_const(enc).emit_repair*(...)`) before sharing across concurrent threads;
//     capturing a mutable `FountainEncoder` by `[&]` in worker lambdas binds non-`const`
//     `FountainEncoder&` and silently selects the cache-mutating overloads!
//   - Exclusive Writer (non-`const`) Contract: Any non-`const` method (`reset`,
//     `add_source_packet`, `finalize_source`, `encode_block`, non-`const` `emit_repair*`, move,
//     or destructor) mutates encoder state and MUST NOT run concurrently with any other method
//     (`const` or non-`const`) on the same instance. After joining all concurrent `const`
//     readers, resuming non-`const` stateful emission is safe and preserves prior cache state.
//   - Multi-core scaling is provided via ParallelForFn, which MUST execute synchronously
//     and join all worker tasks before returning.
//   - Caller input/output packet buffers and scalar output pointers (src_ptrs[i], out,
//     out_bytes, out_ptrs[i], out_planes.plane[0..3]) must be disjoint from internal Workspace
//     memory (both encoder ws and scratch), from each other (including `out` vs `out_bytes`,
//     pairwise across `out_ptrs[i]`, and pairwise across `out_planes.plane[0..3]`), and from
//     caller-owned control arrays (src_ptrs, out_ptrs, repair_indices) passed to the same call;
//     for concurrent `const` calls, every writable buffer (including `out_bytes`) and scratch
//     region at/above its entry mark must also be disjoint from all storage read or written by
//     every other concurrent call.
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
    // since 0xFFFFFFFF is a valid coordinate for every K in [1, kMaxK], e.g. packet_id = 0xFFFFFFFE
    // maps to coord 0xFFFFFFFF when K == 3).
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

    // Persistent Workspace bytes required for reset(K, S, ws, cfg) (Full policy default).
    [[nodiscard]] static size_t required_workspace_bytes(
        uint32_t K,
        size_t S,
        const FountainConfig& cfg = {}) noexcept;

    // Persistent Workspace bytes required for reset(K, S, ws, cfg, policy).
    // Returns 0 on invalid arguments, invalid policy, or size_t overflow.
    [[nodiscard]] static size_t required_workspace_bytes(
        uint32_t K,
        size_t S,
        const FountainConfig& cfg,
        FountainCachePolicy policy) noexcept;

    // Persistent Workspace bytes required for reset(K, S, ws, policy) with default FountainConfig.
    [[nodiscard]] static size_t required_workspace_bytes(
        uint32_t K,
        size_t S,
        FountainCachePolicy policy) noexcept;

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

    // Policy-aware temporary scratch Workspace bytes for emit_repair / emit_repair_batch.
    // Decoupled from Full's persistent 3x cache sum so Minimal callers on ILP32 never hit false
    // size_t overflow. Returns 0 on invalid arguments, invalid policy, or size_t overflow.
    [[nodiscard]] static size_t required_emit_scratch_bytes(
        uint32_t K,
        size_t S,
        uint32_t max_threads,
        FountainCachePolicy policy) noexcept;

    // Compact column-tiled temporary scratch Workspace byte bound for lock-free concurrent
    // `const` repair emission (`emit_repair(...) const`, `emit_repair_planes(...) const`,
    // `emit_repair_batch(...) const`), independent of the encoder's construction-time
    // `FountainCachePolicy` (`Full`, `NoDfs`, or `Minimal`). Equivalent to
    // `required_emit_scratch_bytes(K, S, max_threads, FountainCachePolicy::Minimal)`.
    // Whenever this function returns a nonzero value `N`, passing a `Workspace& scratch` with
    // `scratch.remaining() >= N` at entry guarantees sufficiency for the corresponding `const`
    // emit call. Returns 0 only on invalid arguments OR an unrepresentable `size_t` product
    // (e.g. on ILP32); returns `kWorkspaceAlignment = 64` for valid `K == 1`.
    // Note: `emit_repair_set(...) const` uses `required_emit_set_scratch_bytes(K, S, count, max_threads)`.
    [[nodiscard]] static size_t required_const_emit_scratch_bytes(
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

    // Prepare encoder for a block of K source packets of S bytes each (Full policy default).
    // Allocates persistent quarter-plane polynomial storage from `ws` (zero heap allocations).
    [[nodiscard]] Status reset(uint32_t K,
                               size_t S,
                               Workspace& ws,
                               const FountainConfig& cfg = {}) noexcept;

    // Prepare encoder with an explicit opt-in persistent cache footprint policy (Full/NoDfs/Minimal).
    // Returns Status::InvalidArgument on invalid K, config, or policy without mutating *this or ws.
    [[nodiscard]] Status reset(uint32_t K,
                               size_t S,
                               Workspace& ws,
                               const FountainConfig& cfg,
                               FountainCachePolicy policy) noexcept;

    // Prepare encoder with default FountainConfig and an explicit FountainCachePolicy.
    [[nodiscard]] Status reset(uint32_t K,
                               size_t S,
                               Workspace& ws,
                               FountainCachePolicy policy) noexcept;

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

    // Multi-core single-repair emission (`Cand 2`): identical wire, cache, and scratch-admission
    // contracts as the 4-argument overload, using `parallel_for` across column slabs (large S)
    // or bounded-stack row splits (small/MTU S, gated by `config_.parallel_min_work_bytes`).
    // Both `out_bytes` (nullable) and `parallel_for` are required to avoid overload ambiguity.
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     uint8_t* out,
                                     Workspace& scratch,
                                     size_t* out_bytes,
                                     ParallelForFn parallel_for) noexcept;

    // Lock-free concurrent `const` single-repair emission on a finalized encoder: reads ONLY
    // immutable polynomial planes + layout metadata and caller-owned `scratch` (always rewound
    // to its entry mark on exit). Never mutates caches, `active_tier()`, or `emitted_repairs()`.
    // Leaves `out` and `*out_bytes` untouched on error. Any nonzero
    // `required_const_emit_scratch_bytes(K, S, 1u)` in `scratch.remaining()` guarantees
    // sufficiency regardless of `cache_policy()` (0 scratch needed when K == 1).
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     uint8_t* out,
                                     Workspace& scratch,
                                     size_t* out_bytes = nullptr) const noexcept;

    // Multi-core lock-free concurrent `const` single-repair emission (`Cand 2`): zero mutable
    // encoder state touched; uses zero-buffer column splitting (large S) or bounded-stack
    // logical-chunk row splitting (<= 16 chunks, small/MTU S) gated by `parallel_min_work_bytes`.
    // Both `out_bytes` (nullable) and `parallel_for` are required to avoid overload ambiguity.
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     uint8_t* out,
                                     Workspace& scratch,
                                     size_t* out_bytes,
                                     ParallelForFn parallel_for) const noexcept;

    // Span-checked single-repair emission: validates initialized/finalized state and non-null
    // `out.data()` (Status::InvalidArgument), `repair_idx < max_repair_count(source_count())`
    // (Status::CapacityExceeded), `out.size() >= repair_wire_bytes_for_index(packet_bytes(),
    // source_count(), repair_idx)` (Status::InvalidSize, catching odd-S Tier 1 -> Tier 2/3
    // buffer shortfalls before writing `out`, `*out_bytes`, or encoder state), and disjointness
    // between `out[0..wire_len-1]` and `out_bytes` (Status::InvalidArgument on overlap,
    // Status::InvalidSize on address-space wrap). Writes exact `wire_len` bytes into
    // `out[0..wire_len-1]` (leaving trailing bytes untouched) and optionally stores `wire_len`
    // in `*out_bytes`.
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
        const Status dj = check_out_bytes_disjoint_(out.data(), wire_len, out_bytes);
        if (dj != Status::Ok) {
            return dj;
        }
        return emit_repair(repair_idx, out.data(), scratch, out_bytes);
    }

    // Multi-core span-checked single-repair emission (`Cand 2`, identical validation order).
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     ByteSpan out,
                                     Workspace& scratch,
                                     size_t* out_bytes,
                                     ParallelForFn parallel_for) noexcept {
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
        const Status dj = check_out_bytes_disjoint_(out.data(), wire_len, out_bytes);
        if (dj != Status::Ok) {
            return dj;
        }
        return emit_repair(repair_idx, out.data(), scratch, out_bytes, parallel_for);
    }

    // Lock-free concurrent `const` span-checked single-repair emission (identical validation
    // order and wire contract to the non-`const` ByteSpan overload; never mutates `*this`).
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     ByteSpan out,
                                     Workspace& scratch,
                                     size_t* out_bytes = nullptr) const noexcept {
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
        const Status dj = check_out_bytes_disjoint_(out.data(), wire_len, out_bytes);
        if (dj != Status::Ok) {
            return dj;
        }
        return emit_repair(repair_idx, out.data(), scratch, out_bytes);
    }

    // Multi-core lock-free concurrent `const` span-checked single-repair emission (`Cand 2`).
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     ByteSpan out,
                                     Workspace& scratch,
                                     size_t* out_bytes,
                                     ParallelForFn parallel_for) const noexcept {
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
        const Status dj = check_out_bytes_disjoint_(out.data(), wire_len, out_bytes);
        if (dj != Status::Ok) {
            return dj;
        }
        return emit_repair(repair_idx, out.data(), scratch, out_bytes, parallel_for);
    }

    // Emit one repair packet directly into 4 caller-supplied quarter-plane buffers.
    // Returns Status::InvalidSize if `out_planes.plane_bytes < plane_bytes()`,
    // Status::InvalidArgument if uninitialized/unfinalized, any `out_planes.plane[0..3]`
    // is null, or any two `out_planes.plane[0..3]` ranges (`plane_bytes()` bytes each)
    // overlap pairwise, and Status::CapacityExceeded if `repair_idx >= max_repair_count(k())`.
    // Callers must also keep `out_planes.plane[0..3]` disjoint from encoder storage and `scratch`.
    [[nodiscard]] Status emit_repair_planes(uint32_t repair_idx,
                                            QuarterPlaneView out_planes,
                                            Workspace& scratch) noexcept;

    // Multi-core single-repair emission into 4 quarter-plane buffers (`Cand 2`).
    // Same pairwise-disjoint `out_planes.plane[0..3]` and validation contract as above.
    [[nodiscard]] Status emit_repair_planes(uint32_t repair_idx,
                                            QuarterPlaneView out_planes,
                                            Workspace& scratch,
                                            ParallelForFn parallel_for) noexcept;

    // Lock-free concurrent `const` single-repair emission into 4 quarter-plane buffers.
    // Identical validation (including pairwise-disjoint `out_planes.plane[0..3]`) and output
    // contract to non-`const` `emit_repair_planes()`; never mutates caches, `active_tier()`,
    // or `emitted_repairs()`, and rewinds `scratch` on exit.
    [[nodiscard]] Status emit_repair_planes(uint32_t repair_idx,
                                            QuarterPlaneView out_planes,
                                            Workspace& scratch) const noexcept;

    // Multi-core lock-free concurrent `const` single-repair emission into 4 quarter-plane buffers.
    // Same pairwise-disjoint `out_planes.plane[0..3]` and lock-free `const` contract as above.
    [[nodiscard]] Status emit_repair_planes(uint32_t repair_idx,
                                            QuarterPlaneView out_planes,
                                            Workspace& scratch,
                                            ParallelForFn parallel_for) const noexcept;

    // Emit `count` consecutive repair packets starting at `start_repair_idx`
    // (repair_idx = start_repair_idx + i, packet_id = K + start_repair_idx + i).
    // Writes exact repair_wire_bytes_for_index(S, K, start_repair_idx + i) bytes into `out_ptrs[i]`.
    [[nodiscard]] Status emit_repair_batch(uint32_t start_repair_idx,
                                           uint32_t count,
                                           uint8_t* const* out_ptrs,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for = {}) noexcept;

    // Lock-free concurrent `const` consecutive repair batch emission on a finalized encoder.
    // Uses compact column-tiled subcoset waves on immutable `plane_[0..3]` + caller `scratch`
    // (always rewound on exit; atomic preflight leaves outputs untouched on WorkspaceTooSmall).
    // Never mutates caches, `active_tier()`, or `emitted_repairs()`. Any nonzero
    // `required_const_emit_scratch_bytes(K, S, max_threads)` in `scratch.remaining()` guarantees
    // sufficiency regardless of `cache_policy()`.
    [[nodiscard]] Status emit_repair_batch(uint32_t start_repair_idx,
                                           uint32_t count,
                                           uint8_t* const* out_ptrs,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for = {}) const noexcept;

    // Emit an arbitrary caller-specified set of `count` repairs at `repair_indices[0..count-1]`
    // (may be unsorted, sparse, cross-tier, or contain duplicates) into `out_ptrs[0..count-1]`,
    // preserving caller order and handling duplicate indices identically on every dispatch path.
    // For constant polynomials (K == 1, T == 1), packs the stored quarter-planes directly into
    // each output without transform kernels. For T > 1, dense / few-block calls evaluate per
    // block directly on `polynomial_planes()`: multi-target blocks use w^1 output-pruned
    // `fft_targets_gf{8,16,32}`, while singleton blocks (1 unique target in a block) and the
    // minimal-scratch fallback evaluate pointwise via zero-scratch `eval_point_gf{8,16,32}`
    // (on native W-1 ISAs) or `fft_subcoset_gf{8,16,32}`. Qualifying
    // scattered Tier 2/3 chunks (>= 16 distinct blocks, T >= 32, selected by an analytical
    // butterfly-cost crossover, keeping pure-Tier16 chunks in GF16 and promoting only
    // boundary-spanning chunks to Tier32 when beneficial) evaluate in O(T log T + k_c log^2 k_c)
    // via transposed sparse payload evaluation (`eval_sparse_payload_slab_gf{16,32}`), falling
    // back automatically to per-block evaluation (and pointwise `eval_point_gf*` /
    // `fft_subcoset_gf*` on tight scratch) when scratch is limited.
    [[nodiscard]] Status emit_repair_set(const uint32_t* repair_indices,
                                         uint32_t count,
                                         uint8_t* const* out_ptrs,
                                         Workspace& scratch,
                                         ParallelForFn parallel_for = {}) noexcept;

    // Lock-free concurrent `const` arbitrary-set repair emission on a finalized encoder.
    // Runs the identical per-block / transposed-sparse engine directly on immutable
    // `plane_[0..3]` + caller `scratch` (always rewound on exit; sized via
    // `required_emit_set_scratch_bytes(K, S, count, max_threads)`), never mutating caches,
    // `active_tier()`, or `emitted_repairs()`.
    [[nodiscard]] Status emit_repair_set(const uint32_t* repair_indices,
                                         uint32_t count,
                                         uint8_t* const* out_ptrs,
                                         Workspace& scratch,
                                         ParallelForFn parallel_for = {}) const noexcept;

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
    [[nodiscard]] FountainCachePolicy cache_policy() const noexcept {
        const uint32_t p = (dfs_leaf_log_ >> 8u) & 0xFFu;
        return (p <= static_cast<uint32_t>(FountainCachePolicy::Minimal))
                   ? static_cast<FountainCachePolicy>(p)
                   : FountainCachePolicy::Full;
    }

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
    friend class FountainRandomRepairIndex;

    [[nodiscard]] static Status check_out_bytes_disjoint_(const uint8_t* out,
                                                          size_t wire_len,
                                                          const size_t* out_bytes) noexcept {
        return detail::fountain_check_out_bytes_disjoint(out, wire_len, out_bytes);
    }

    void ensure_epoch_dual_(uint32_t epoch, const ParallelForFn& parallel_for) noexcept;
    void dfs_eval_leaf_(uint32_t epoch,
                        uint32_t local_blk,
                        uint32_t leaf,
                        const ParallelForFn& parallel_for) noexcept;
    [[nodiscard]] Status emit_repair_set_impl_(const uint32_t* repair_indices,
                                               uint32_t count,
                                               uint8_t* const* out_ptrs,
                                               Workspace& scratch,
                                               ParallelForFn parallel_for,
                                               Tier* out_req_tier) const noexcept;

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
// Mode 1: FountainRandomRepairIndex (Opt-In Caller-Allocated F2-A Index)
//
// Thread-Safety, Lifetime & Aliasing Contract:
//   - Zero persistent footprint on FountainEncoder (+0 B when unused); all index tables live
//     inside the caller-owned persistent `Workspace& ws` passed to `init()` (zero heap allocs).
//   - Caller must keep `ws` alive and un-rewound AND keep the finalized `FountainEncoder`
//     (and its persistent Workspace) alive and un-mutated (`reset`/`encode_block`/
//     `add_source_packet` must not overwrite its polynomial planes) for the lifetime of the
//     initialized `FountainRandomRepairIndex`.
//   - `init()` rewinds `init_scratch` to its exact entry mark on exit (both `Status::Ok` and
//     error). On any error, `init()` rewinds `ws` to its entry mark and leaves `*this`
//     unchanged. `ws` and `init_scratch` must be disjoint from each other and from the
//     encoder's live persistent Workspace.
//   - Lock-Free Concurrent Read-Only Emission: after `init()` succeeds, `emit_repair(...) const`
//     and `emit_repair_planes(...) const` are strictly read-only and mutex-free; any number of
//     threads may call them concurrently on the same shared `const FountainRandomRepairIndex`
//     using thread-private `Workspace& scratch` (always rewound on exit), disjoint output
//     buffers, and an optional concurrency-safe `ParallelForFn`. Emitted repair bytes are
//     bit-exact with `FountainEncoder::emit_repair()`.
//   - Aliasing Contract for `emit_repair*`: every writable buffer (`scratch` at/above its entry
//     mark, `out`, `out_bytes`, `out_planes.plane[0..3]`) must be pairwise disjoint from each
//     other, disjoint from this index's persistent `ws`, disjoint from the encoder's live
//     persistent Workspace, and disjoint from all storage read or written by every other
//     concurrent call.
// ============================================================================

class FountainRandomRepairIndex {
public:
    static constexpr uint32_t kMaxK = FountainEncoder::kMaxK;
    static constexpr uint32_t kMaxRepairableK = FountainEncoder::kMaxRepairableK;

    FountainRandomRepairIndex() noexcept = default;
    ~FountainRandomRepairIndex() noexcept = default;

    FountainRandomRepairIndex(const FountainRandomRepairIndex&) = delete;
    FountainRandomRepairIndex& operator=(const FountainRandomRepairIndex&) = delete;

    FountainRandomRepairIndex(FountainRandomRepairIndex&& other) noexcept
        : state_(std::exchange(other.state_, nullptr)) {}

    FountainRandomRepairIndex& operator=(FountainRandomRepairIndex&& other) noexcept {
        if (this != &other) {
            state_ = std::exchange(other.state_, nullptr);
        }
        return *this;
    }

    // Persistent Workspace bytes required for init(..., ws, init_scratch, mode).
    // Returns 0 on invalid arguments (K == 0, K > kMaxK, S == 0, invalid mode) or size_t overflow.
    [[nodiscard]] static size_t required_workspace_bytes(
        uint32_t K,
        size_t S,
        RandomRepairIndexMode mode = RandomRepairIndexMode::Balanced) noexcept;

    // Temporary scratch Workspace bytes required during init(..., ws, init_scratch, mode).
    // `max_threads == 0` normalizes to 1. Returns 0 on invalid arguments or size_t overflow.
    [[nodiscard]] static size_t required_init_scratch_bytes(
        uint32_t K,
        size_t S,
        RandomRepairIndexMode mode = RandomRepairIndexMode::Balanced,
        uint32_t max_threads = 1u) noexcept;

    // Temporary scratch Workspace bytes required during emit_repair() / emit_repair_planes().
    // `max_threads == 0` normalizes to 1. Returns 0 on invalid arguments or size_t overflow.
    [[nodiscard]] static size_t required_emit_scratch_bytes(
        uint32_t K,
        size_t S,
        RandomRepairIndexMode mode = RandomRepairIndexMode::Balanced,
        uint32_t max_threads = 1u) noexcept;

    // Build an immutable random-repair jet index from a finalized FountainEncoder into `ws`
    // using temporary `init_scratch` (always rewound on exit). Returns Status::InvalidArgument
    // if `!encoder.initialized() || !encoder.finalized()`, `mode` is invalid, or `ws` aliases
    // `init_scratch` / encoder storage; Status::WorkspaceTooSmall if `ws` or `init_scratch`
    // is insufficient (rewinding `ws` and leaving `*this` untouched on any error).
    [[nodiscard]] Status init(const FountainEncoder& encoder,
                              Workspace& ws,
                              Workspace& init_scratch,
                              RandomRepairIndexMode mode = RandomRepairIndexMode::Balanced,
                              ParallelForFn parallel_for = {}) noexcept;

    // Emit one arbitrary repair packet for 0-based `repair_idx` (packet_id = K + repair_idx,
    // domain coord = T + repair_idx) bit-exact with `FountainEncoder::emit_repair()`.
    // Writes exact `FountainEncoder::repair_wire_bytes_for_index(packet_bytes(), source_count(),
    // repair_idx)` bytes into `out`, optionally stores the written byte count in `*out_bytes`,
    // and rewinds `scratch` to its entry mark on exit (leaving `out` and `*out_bytes` untouched
    // on error).
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     uint8_t* out,
                                     Workspace& scratch,
                                     size_t* out_bytes = nullptr,
                                     ParallelForFn parallel_for = {}) const noexcept;

    // Span-checked random-repair emission: matches `FountainEncoder::emit_repair(ByteSpan, ...)`
    // validation order (`!initialized() || out.data() == nullptr` -> `InvalidArgument`,
    // `repair_idx >= max_repair_count(K)` -> `CapacityExceeded`, `out.size() < wire_len` ->
    // `InvalidSize`, `out` vs `out_bytes` overlap/wrap -> `InvalidArgument`/`InvalidSize`).
    [[nodiscard]] Status emit_repair(uint32_t repair_idx,
                                     ByteSpan out,
                                     Workspace& scratch,
                                     size_t* out_bytes = nullptr,
                                     ParallelForFn parallel_for = {}) const noexcept {
        if (!initialized() || out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        const uint32_t k = source_count();
        if (repair_idx >= FountainEncoder::max_repair_count(k)) {
            return Status::CapacityExceeded;
        }
        const size_t wire_len =
            FountainEncoder::repair_wire_bytes_for_index(packet_bytes(), k, repair_idx);
        if (wire_len == 0u || out.size() < wire_len) {
            return Status::InvalidSize;
        }
        const Status dj =
            detail::fountain_check_out_bytes_disjoint(out.data(), wire_len, out_bytes);
        if (dj != Status::Ok) {
            return dj;
        }
        return emit_repair(repair_idx, out.data(), scratch, out_bytes, parallel_for);
    }

    // Emit one arbitrary repair packet directly into 4 caller-supplied quarter-plane buffers,
    // matching `FountainEncoder::emit_repair_planes(...) const` validation and pairwise-disjoint
    // plane buffer contracts. Rewinds `scratch` to its entry mark on exit.
    [[nodiscard]] Status emit_repair_planes(uint32_t repair_idx,
                                            QuarterPlaneView out_planes,
                                            Workspace& scratch,
                                            ParallelForFn parallel_for = {}) const noexcept;

    // ------------------------------------------------------------------------
    // Diagnostics & Accessors
    // (Return 0, or RandomRepairIndexMode::Balanced for mode(), when !initialized().)
    // ------------------------------------------------------------------------

    [[nodiscard]] bool initialized() const noexcept { return state_ != nullptr; }
    [[nodiscard]] uint32_t source_count() const noexcept;
    [[nodiscard]] uint32_t domain_size() const noexcept;
    [[nodiscard]] size_t packet_bytes() const noexcept;
    [[nodiscard]] size_t plane_bytes() const noexcept;
    [[nodiscard]] RandomRepairIndexMode mode() const noexcept;

private:
    detail::FountainRandomRepairIndexState* state_ = nullptr;
};

// ============================================================================
// Mode 1: FountainDecoder
//
// Thread-Safety, Lifetime & Aliasing Contract:
//   - A single FountainDecoder instance is NOT safe for concurrent mutating calls across threads
//     (e.g. concurrent reset / add_packet / decode / decode_block, or concurrent reads while a
//     mutating call is in flight); callers must externally serialize mutating calls on the same
//     instance.
//   - Quiescent Concurrent K+1 Syndrome Check: once `add_packet()` has populated staged planes
//     and no thread is mutating the FountainDecoder (no concurrent `reset()`/`add_packet()`/
//     `decode()`/`decode_block()`), any number of threads may concurrently call
//     `verify_extra_packet(...) const` on the same FountainDecoder using thread-private
//     `Workspace& scratch` (at/above its entry mark), disjoint `out_consistent` pointers, and an
//     optional concurrency-safe `ParallelForFn`.
//   - Stateless Concurrent Decode: `static FountainDecoder::decode_block_stateless(...)`
//     requires no decoder instance and is mutex-free (steady-state lock-free) and safe for
//     concurrent calls across any number of threads using disjoint `Workspace& ws`, output
//     buffers, and `out_stats` (plus an optional concurrency-safe `ParallelForFn`, e.g.
//     `ThreadPool::parallel_for_fn()`).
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

    // Tight Workspace bytes required by BOTH `decode_block_stateless()` and `decode_block()`
    // ONLY when all input packet buffers and all output packet buffers are strictly disjoint
    // (as enforced by the C ABI): omits the staged `pool_plane[4]` copy and `K*S` overlap-
    // staging buffer, reserving strictly borrowed metadata plus
    // `max(scratch_bytes, overlap_classify_bytes)`. Calls with overlapping input/output buffers
    // require full `required_workspace_bytes()`. `max_threads == 0` normalizes to 1; returns 0
    // on invalid arguments or `size_t` overflow.
    [[nodiscard]] static size_t required_disjoint_decode_block_workspace_bytes(
        uint32_t K,
        size_t S,
        const FountainConfig& cfg = {},
        uint32_t max_threads = 0u) noexcept;

    // Temporary scratch Workspace bytes required for verify_extra_packet() (Wave D 7.4a).
    // `max_threads == 0` normalizes to 1. Returns 0 on invalid arguments (K == 0, K > kMaxK,
    // S == 0, invalid cfg) or size_t overflow. Zero impact on `required_workspace_bytes()` when
    // `verify_extra_packet()` is unused.
    [[nodiscard]] static size_t required_verify_extra_scratch_bytes(
        uint32_t K,
        size_t S,
        const FountainConfig& cfg = {},
        uint32_t max_threads = 1u) noexcept;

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

    // Opt-in K+1 deterministic barycentric syndrome check (Wave D 7.4a): verifies whether an
    // additional (K+1)-th packet `(packet_id, data[0..data_bytes))` is algebraically consistent
    // with the **canonical K physically resident decode packets** in this decoder — i.e., all
    // `received_source_count()` received source packets plus the lowest
    // `K - received_source_count()` physically resident repair packets staged in `pool_plane`
    // (the exact K evaluation nodes interpolated by `decode()`, once `add_packet()` has reached
    // `can_decode() == true`, before or after `decode()`). Strictly read-only on `*this`; rewinds
    // `scratch` to its exact entry mark on exit (both `Status::Ok` and any error).
    //
    // Contract & Error Precedence:
    //   - Preflight failures leave `*out_consistent` UNTOUCHED:
    //       * `Status::InvalidArgument`  : uninitialized (`!initialized()`), borrowed-`decode_block`
    //                                      state without retained staged planes, `data == nullptr`,
    //                                      or any buffer aliasing violation (`scratch` at/above its
    //                                      entry mark, `data[0..data_bytes)`, `out_consistent`, and
    //                                      the decoder's live persistent `Workspace` must satisfy:
    //                                      `scratch` disjoint from live decoder `ws`, `data`, and
    //                                      `out_consistent`; `out_consistent` disjoint from `data`,
    //                                      `scratch`, and live decoder `ws`).
    //       * `Status::NeedMorePackets`  : fewer than K distinct packets retained (`!can_decode()`).
    //       * `Status::CapacityExceeded` : `!FountainEncoder::is_valid_packet_id(K, packet_id)`.
    //       * `Status::DuplicatePacket`  : `packet_id` matches one of the **canonical K physically
    //                                      resident packets** (a received source packet OR a
    //                                      physically resident repair packet). Any surplus repair
    //                                      whose physical slot was displaced by a later source or
    //                                      lower-coordinate repair (even if its ID remains in the
    //                                      logical repair hash table) — or ignored after reaching K
    //                                      — is NOT one of the K interpolation nodes and MUST be
    //                                      accepted as a valid distinct (K+1)-th verification point
    //                                      (arrival-order invariance).
    //       * `Status::InvalidSize`      : `data_bytes` violates the wire-size contract of
    //                                      `add_packet()` for `packet_id` (S or align_up(S,4) for
    //                                      source / Tier-1 repair; align_up(S,4) for Tier-2/3 repair).
    //       * `Status::WorkspaceTooSmall`: `scratch.remaining()` is insufficient.
    //   - Algebraic syndrome evaluation (once all preflight checks pass):
    //       * `Status::Ok`               : barycentric syndrome vanishes across all 4 quarter-planes;
    //                                      sets `*out_consistent = true` (if non-null).
    //       * `Status::InvalidArgument`  : non-zero algebraic syndrome (wire corruption detected
    //                                      in the K resident packets or this extra packet);
    //                                      sets `*out_consistent = false` (if non-null).
    // Note: For odd-S source packets and Tier-1 repairs with `data_bytes == align_up(S, 4)`,
    // trailing slack bytes in [S, align_up(S, 4)) are ignored during unpack (zero-padded,
    // matching `add_packet()`). For concurrent `verify_extra_packet(...) const` calls on a
    // quiescent decoder, every call's `scratch` (at/above its entry mark) and `out_consistent`
    // must also be disjoint from all storage read or written by every other concurrent call.
    [[nodiscard]] Status verify_extra_packet(uint32_t packet_id,
                                             const uint8_t* data,
                                             size_t data_bytes,
                                             Workspace& scratch,
                                             bool* out_consistent = nullptr,
                                             ParallelForFn parallel_for = {}) const noexcept;

    // Span-checked K+1 barycentric syndrome check: forwards `(data.data(), data.size())`
    // directly to verify_extra_packet(packet_id, const uint8_t*, size_t, ...), preserving
    // identical preflight validation, `*out_consistent`, and `scratch` rewind semantics.
    [[nodiscard]] Status verify_extra_packet(uint32_t packet_id,
                                             ConstByteSpan data,
                                             Workspace& scratch,
                                             bool* out_consistent = nullptr,
                                             ParallelForFn parallel_for = {}) const noexcept {
        return verify_extra_packet(packet_id, data.data(), data.size(), scratch, out_consistent,
                                   parallel_for);
    }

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

    // Stateless, mutex-free (steady-state lock-free), thread-safe one-shot borrowed-input block decode.
    // Matches member `decode_block()` validation, borrowed zero-copy inputs, nullable
    // `packet_lens`, nullable surviving-source `out_src_ptrs[s]`, aliasing rules, and
    // `required_workspace_bytes(K, S, cfg, max_threads)` sizing (`ws.remaining()` at entry)
    // without requiring a `FountainDecoder` instance.
    // Always rewinds `ws` to its exact entry mark before returning (on both `Status::Ok` and
    // any error; never resets unrelated allocations strictly below the entry mark).
    // When `out_stats != nullptr`, populates `*out_stats` ONLY on `Status::Ok` (leaving
    // `*out_stats` and caller output buffers untouched on error).
    [[nodiscard]] static Status decode_block_stateless(
        uint32_t K,
        size_t S,
        const uint32_t* packet_ids,
        const uint8_t* const* packet_ptrs,
        const size_t* packet_lens,
        uint32_t packet_count,
        uint8_t* const* out_src_ptrs,
        Workspace& ws,
        ParallelForFn parallel_for = {},
        const FountainConfig& cfg = {},
        FountainDecodeStats* out_stats = nullptr) noexcept;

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
    friend class FountainDecodePlan;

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

// ============================================================================
// Mode 1: FountainDecodePlan (Immutable CCD-Shared Multi-Stripe Decode Plan, Wave D 7.5a)
//
// Thread-Safety, Lifetime & Aliasing Contract:
//   - Separates immutable S-independent scalar erasure geometry (selected K coordinates,
//     slot mapping, locator trees, interpolation weights, dense/sparse descriptors) into a
//     caller-owned persistent `Workspace& ws` (zero heap allocations) that can be shared
//     read-only across cores/CCDs for lockstep multi-chunk stripes sharing the same packet-ID
//     loss mask.
//   - Caller must keep `ws` alive and un-rewound for the lifetime of the initialized
//     `FountainDecodePlan`. The `packet_ids` array passed to `init()` does NOT need to remain
//     live after `init()` returns.
//   - `init()` rewinds `init_scratch` to its exact entry mark on exit (both `Status::Ok` and
//     error). On any error, `init()` rewinds `ws` to its entry mark and leaves `*this`
//     unchanged. `ws` and `init_scratch` must be disjoint from each other and from
//     `packet_ids[0..packet_count)`.
//   - Lock-Free Concurrent Multi-Stripe Decode: after `init()` succeeds, `decode_stripe(...)
//     const` is strictly read-only on `*this` and mutex-free; any number of threads may decode
//     independent stripes concurrently on the same shared `const FountainDecodePlan` using
//     thread-private `Workspace& stripe_scratch` (always rewound to its entry mark on exit),
//     disjoint output buffers `out_src_ptrs[0..K-1]`, disjoint `out_stats`, and an optional
//     concurrency-safe `ParallelForFn`.
//   - Aliasing Contract for `decode_stripe()` (matching `FountainDecoder::decode_block_stateless()`):
//       * `stripe_scratch` (at/above its entry mark), `out_src_ptrs[0..K-1]` payload buffers,
//         and `out_stats` (when non-null) must be disjoint from this plan's persistent `ws`,
//         from each other, from caller control arrays (`packet_ptrs`, `packet_lens`,
//         `out_src_ptrs`), and from all storage read or written by every other concurrent call.
//       * `out_src_ptrs[0..K-1]` payload buffers must be pairwise disjoint and disjoint from all
//         repair input buffers (`packet_ids[i] >= K`).
//       * Lost-source outputs `out_src_ptrs[l]` must be non-null and disjoint from ALL input
//         buffers `packet_ptrs[i]`.
//       * Surviving-source outputs `out_src_ptrs[s]` MAY be null (skip copy) or alias/overlap
//         surviving-source input buffers `packet_ptrs[i]` (exact in-place no-op or safe staging).
// ============================================================================

class FountainDecodePlan {
public:
    static constexpr uint32_t kMaxK = FountainEncoder::kMaxK;
    static constexpr uint32_t kMaxRepairableK = FountainEncoder::kMaxRepairableK;

    FountainDecodePlan() noexcept = default;
    ~FountainDecodePlan() noexcept = default;

    FountainDecodePlan(const FountainDecodePlan&) = delete;
    FountainDecodePlan& operator=(const FountainDecodePlan&) = delete;

    FountainDecodePlan(FountainDecodePlan&& other) noexcept
        : state_(std::exchange(other.state_, nullptr)) {}

    FountainDecodePlan& operator=(FountainDecodePlan&& other) noexcept {
        if (this != &other) {
            state_ = std::exchange(other.state_, nullptr);
        }
        return *this;
    }

    // Persistent Workspace bytes required for init(K, packet_ids, packet_count, cfg, ws, ...).
    // Uses the exact sequential scan rule of `init()` and `FountainDecoder::decode_block()`:
    // returns 0 on invalid arguments (K == 0, K > kMaxK, invalid cfg, packet_ids == nullptr),
    // any out-of-horizon `packet_ids[i]`, any duplicate source ID or duplicate currently
    // logically-retained repair ID during the left-to-right scan, fewer than K distinct valid
    // packet IDs after scanning all `packet_count` entries, or size_t overflow.
    [[nodiscard]] static size_t required_workspace_bytes(
        uint32_t K,
        const uint32_t* packet_ids,
        uint32_t packet_count,
        const FountainConfig& cfg = {}) noexcept;

    // Temporary scratch Workspace bytes required during init(K, packet_ids, packet_count, ...).
    // `max_threads == 0` normalizes to 1. Enforces the exact same validation and sequential scan
    // rules as `required_workspace_bytes()` and `init()`, returning 0 on any error or overflow.
    [[nodiscard]] static size_t required_init_scratch_bytes(
        uint32_t K,
        const uint32_t* packet_ids,
        uint32_t packet_count,
        const FountainConfig& cfg = {},
        uint32_t max_threads = 1u) noexcept;

    // Conservative geometry-independent upper bound on per-stripe `stripe_scratch` bytes for
    // decode_stripe(..., S, ...), usable to size worker scratch before init().
    // `max_threads == 0` normalizes to 1. Returns 0 on invalid arguments or size_t overflow.
    [[nodiscard]] static size_t required_stripe_scratch_bytes(
        uint32_t K,
        size_t S,
        const FountainConfig& cfg = {},
        uint32_t max_threads = 1u) noexcept;

    // Tight plan-specific per-stripe `stripe_scratch` bytes for this initialized plan and
    // packet size S. `max_threads == 0` normalizes to 1. Returns 0 if !initialized(), S == 0,
    // or on size_t overflow. (Distinctly named from static `required_stripe_scratch_bytes` to
    // eliminate `(uint32_t, uint32_t)` overload ambiguity.)
    [[nodiscard]] size_t stripe_scratch_bytes(size_t S,
                                              uint32_t max_threads = 1u) const noexcept;

    // Precompute immutable scalar decode geometry for `(K, packet_ids[0..packet_count-1], cfg)`
    // into persistent `ws` using temporary `init_scratch` (always rewound on exit).
    // Scans `packet_ids[0..packet_count-1]` sequentially in order with the exact admission rules
    // and precedence of `FountainDecoder::decode_block()`:
    //   1. `Status::InvalidArgument`  : invalid K/cfg, `packet_ids == nullptr`, or aliased
    //                                   `ws`/`init_scratch`/`packet_ids`.
    //   2. During the left-to-right scan:
    //        - `Status::CapacityExceeded` : out-of-horizon `packet_ids[i]`
    //                                       (`!FountainEncoder::is_valid_packet_id(K, pid)`).
    //        - `Status::DuplicatePacket`  : duplicate source ID or duplicate currently
    //                                       logically-retained repair ID (checked BEFORE
    //                                       `NeedMorePackets`; surplus repairs with coord >=
    //                                       max_rep_coord once >= K distinct packets are accepted
    //                                       are ignored, and lower-coordinate repairs replace
    //                                       the highest-coordinate repair, matching `decode_block`).
    //   3. `Status::NeedMorePackets`  : fewer than K distinct valid packets after scanning all
    //                                   `packet_count` entries.
    //   4. `Status::WorkspaceTooSmall`: `ws` or `init_scratch` is insufficient.
    // On any error, `ws` is rewound to its entry mark and `*this` is left unchanged.
    [[nodiscard]] Status init(uint32_t K,
                              const uint32_t* packet_ids,
                              uint32_t packet_count,
                              const FountainConfig& cfg,
                              Workspace& ws,
                              Workspace& init_scratch,
                              ParallelForFn parallel_for = {}) noexcept;

    // Convenience overload using default FountainConfig{}.
    [[nodiscard]] Status init(uint32_t K,
                              const uint32_t* packet_ids,
                              uint32_t packet_count,
                              Workspace& ws,
                              Workspace& init_scratch,
                              ParallelForFn parallel_for = {}) noexcept {
        return init(K, packet_ids, packet_count, FountainConfig{}, ws, init_scratch, parallel_for);
    }

    // Reconstruct one stripe of `K` source packets (`packet_bytes` bytes each) using this
    // immutable shared plan. `packet_ptrs[0..input_packet_count()-1]` (and `packet_lens` when
    // non-null; nullptr assumes canonical `FountainEncoder::packet_wire_bytes(packet_bytes, K,
    // packet_ids[i])`) must align 1:1 with the `packet_ids` array passed to `init()`.
    // Odd-S slack-byte safety matches `FountainDecoder::add_packet()`: for source packets and
    // Tier-1 repairs with `packet_lens[i] == align_up(packet_bytes, 4)`, trailing slack bytes
    // in `[packet_bytes, align_up(packet_bytes, 4))` are ignored during unpack (zero-padded).
    // Returns:
    //   - `Status::InvalidArgument`  : `!initialized()`, `K != source_count()`,
    //                                  `packet_ptrs == nullptr`, `out_src_ptrs == nullptr`,
    //                                  any `packet_ptrs[i] == nullptr` (`i < input_packet_count()`),
    //                                  any lost-source `out_src_ptrs[l] == nullptr` (surviving-
    //                                  source `out_src_ptrs[s]` MAY be null to skip copy), or
    //                                  any buffer aliasing violation.
    //   - `Status::InvalidSize`      : `packet_bytes == 0` or any `packet_lens[i]` violates the
    //                                  wire-size contract for `packet_ids[i]`.
    //   - `Status::WorkspaceTooSmall`: `stripe_scratch.remaining()` is insufficient.
    // Always rewinds `stripe_scratch` to its entry mark on exit; populates `*out_stats` (if
    // non-null) ONLY on `Status::Ok` (leaving `*out_stats` and output buffers untouched on error).
    [[nodiscard]] Status decode_stripe(uint32_t K,
                                       size_t packet_bytes,
                                       const uint8_t* const* packet_ptrs,
                                       uint8_t* const* out_src_ptrs,
                                       Workspace& stripe_scratch,
                                       ParallelForFn parallel_for = {},
                                       const size_t* packet_lens = nullptr,
                                       FountainDecodeStats* out_stats = nullptr) const noexcept;

    // Convenience overload omitting redundant `K` (forwards `source_count()`).
    // Argument 2 is `const uint8_t* const*` (vs `size_t` above), so overload resolution is
    // unambiguous even for literal `0` or `nullptr`. Returns `Status::InvalidArgument` if
    // `!initialized()`.
    [[nodiscard]] Status decode_stripe(size_t packet_bytes,
                                       const uint8_t* const* packet_ptrs,
                                       uint8_t* const* out_src_ptrs,
                                       Workspace& stripe_scratch,
                                       ParallelForFn parallel_for = {},
                                       const size_t* packet_lens = nullptr,
                                       FountainDecodeStats* out_stats = nullptr) const noexcept {
        if (!initialized()) {
            return Status::InvalidArgument;
        }
        return decode_stripe(source_count(), packet_bytes, packet_ptrs, out_src_ptrs,
                             stripe_scratch, parallel_for, packet_lens, out_stats);
    }

    // ------------------------------------------------------------------------
    // Diagnostics & Accessors
    // (Return 0, or Tier::Tier8 for active_tier(), when !initialized().)
    // ------------------------------------------------------------------------

    [[nodiscard]] bool initialized() const noexcept { return state_ != nullptr; }
    [[nodiscard]] uint32_t source_count() const noexcept;
    [[nodiscard]] uint32_t domain_size() const noexcept;
    [[nodiscard]] uint32_t input_packet_count() const noexcept;
    [[nodiscard]] uint32_t lost_source_count() const noexcept;
    [[nodiscard]] uint32_t dense_block_count() const noexcept;
    [[nodiscard]] uint32_t sparse_repair_count() const noexcept;
    [[nodiscard]] Tier active_tier() const noexcept;

private:
    detail::FountainDecodePlanState* state_ = nullptr;
};

}  // namespace serval
