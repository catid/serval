#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 2: Zero-Delay Causal Sliding-Window Streaming Erasure Coding
//   - StreamEncoder : Origin-translated GF(2^8) source chunk IFFTs (G <= 256)
//                     + pre-accumulated V_4 (B_p = 16) parity micro-coset cache
//                     + zero-delay (<16-packet) direct SIMD Cauchy live tails.
//   - StreamDecoder : 3-stage causal decoder (Stage 1 intact aligned chunk batch
//                     cancellation, Stage 2 damaged chunk survivor cancellation,
//                     Stage 3 incremental online causal staircase peeler +
//                     fast O(E^2) / O(E log^2 E) dense Cauchy burst solver).
//
// Exact Mathematical Invariant (Oracle Identity):
//   For every emitted repair packet covering active window [win_start, win_end_exclusive)
//   at field coordinate x_r = omega(repair_coord):
//     R(x_r) = XOR_{seq = win_start}^{win_end_exclusive - 1} D[seq] / (x_r ^ y(seq))
//   where y(seq) = omega_{seq & 32767} in V_15 (W <= 16384 < 32768 -> zero collision).
//
// Wire Format & Plane Mapping (Bit-Exact for Arbitrary Packet Size S >= 1):
//   - Source packets carry exact S raw bytes.
//   - StreamParityField::GF16:
//       2 contiguous half-planes of length L = (S + 1) / 2 bytes (P0 + u * P1),
//       zero-padded in the final byte of P1 when S is odd.
//       Repair wire size = 2 * L = 2 * ((S + 1) / 2) bytes: P0[0..L-1] || P1[0..L-1].
//   - StreamParityField::GF32:
//       4 contiguous quarter-planes of length L = (S + 3) / 4 bytes
//       ((P0 + u * P1) + v * (P2 + u * P3)), zero-padded past byte S.
//       Repair wire size = 4 * L = 4 * ((S + 3) / 4) bytes: P0 || P1 || P2 || P3.
//   Never truncate repair wire packets to S bytes when S is not a multiple of the
//   plane count, because field multiplication mixes lower planes into higher planes.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "cheetah_rateless/tower.hpp"
#include "cheetah_rateless/types.hpp"
#include "cheetah_rateless/workspace.hpp"

namespace serval {

class StreamEncoder;

namespace detail {
// Internal test hooks (not part of the stable public API).
[[nodiscard]] Status stream_encoder_test_set_repair_seq(StreamEncoder& enc,
                                                        uint64_t next_repair_seq) noexcept;
[[nodiscard]] Status stream_encoder_test_swap_to_next_bank(StreamEncoder& enc) noexcept;
[[nodiscard]] uint64_t stream_encoder_test_get_metric(const StreamEncoder& enc,
                                                      uint32_t metric_id) noexcept;

// Runtime pointer-range disjointness helper matching `src/serval_c.cpp::check_disjoint_ranges` 1:1.
[[nodiscard]] inline Status stream_check_disjoint_ranges(const void* a_ptr,
                                                         size_t a_len,
                                                         const void* b_ptr,
                                                         size_t b_len) noexcept {
    if (a_len == 0u || b_len == 0u) {
        return Status::Ok;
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
}  // namespace detail

// ============================================================================
// Mode 2 Domain, Window, Coset & Chunk Constants
// ============================================================================

inline constexpr uint32_t kStreamMinWindow = 16u;
inline constexpr uint32_t kStreamMaxWindow = 16384u;

inline constexpr uint32_t kStreamSourceDomainBits = 15u;
inline constexpr uint32_t kStreamSourceDomainSize = uint32_t{1u} << kStreamSourceDomainBits;  // 32,768
inline constexpr uint32_t kStreamSourceCoordMask = kStreamSourceDomainSize - 1u;              // 0x7FFF

inline constexpr uint32_t kStreamCosetLogSize = 4u;
inline constexpr uint32_t kStreamCosetSize = uint32_t{1u} << kStreamCosetLogSize;  // B_p = 16

inline constexpr uint32_t kStreamMinChunkSize = 16u;   // G_min = 16 (g = 4 >= p = 4)
inline constexpr uint32_t kStreamMaxChunkSize = 256u;  // G_max = 256 (g <= 8 -> pure GF(2^8) IFFT)
inline constexpr uint32_t kStreamMaxActiveRepairs = 65536u;
inline constexpr uint64_t kStreamMaxSequence = std::numeric_limits<uint64_t>::max() - 32u;

// Parity anchor high bits guaranteeing disjointness from V_15 source coordinates:
//   - GF16: gamma_m in v_15 ^ V_15 (bit 15 = 1, 2048 disjoint V_4-cosets -> 32,768 parities)
//   - GF32: gamma_m in v_23 ^ V_23 subset W_24 \ V_16 (bit 23 = 1, 524,288 V_4-cosets -> 8.39M parities)
inline constexpr uint32_t kStreamGf16AnchorBit = uint32_t{1u} << 15u;   // 0x8000
inline constexpr uint32_t kStreamGf32AnchorBit = uint32_t{1u} << 23u;   // 0x800000
inline constexpr uint32_t kStreamGf16CosetCount = uint32_t{1u} << 11u;  // 2,048
inline constexpr uint32_t kStreamGf32CosetCount = uint32_t{1u} << 19u;  // 524,288

// ============================================================================
// Configuration Enums & Struct
// ============================================================================

enum class StreamParityField : uint8_t {
    GF16 = 0,  // Parity coset in GF(2^16) (2 half-planes), source IFFTs in GF(2^8)
    GF32 = 1,  // Parity coset in GF(2^32) (4 quarter-planes), source IFFTs in GF(2^8)
};

enum class StreamChunkSchedule : uint8_t {
    Flat256 = 0,     // 16-packet frontier promoted directly to flat aligned 256-chunks
    DyadicRamp = 1,  // Bentley-Saxe aligned sibling merges [16, 32, 64, 128, 256]
};

// Defaults (tuned from empirical exp1 / exp5 verdicts; callers may override per session).
inline constexpr StreamParityField kDefaultStreamParityField = StreamParityField::GF16;
inline constexpr StreamChunkSchedule kDefaultStreamChunkSchedule = StreamChunkSchedule::Flat256;

struct StreamConfig {
    uint32_t window_size = 1024u;                            // W in [16, 16384]
    size_t packet_bytes = 1408u;                             // S >= 1 (arbitrary payload length)
    StreamParityField parity_field = kDefaultStreamParityField;
    StreamChunkSchedule chunk_schedule = kDefaultStreamChunkSchedule;
    uint32_t max_chunk_size = kStreamMaxChunkSize;           // Power of 2 in [16, 256] (clamped <= floor_pow2(W))
    uint32_t key_seed = 0u;                                  // Deterministic seed for keyed parity coset bijection
    uint32_t decoder_history_windows = 2u;                   // Decoder source retention multiplier in [1, 4]
    uint32_t decoder_max_active_repairs = 0u;                // 0 -> auto (at least max(2*W, 256)), else <= 65536
};

[[nodiscard]] constexpr bool validate_stream_config(const StreamConfig& cfg) noexcept {
    if (cfg.window_size < kStreamMinWindow || cfg.window_size > kStreamMaxWindow) {
        return false;
    }
    constexpr size_t kMaxPacketBytes =
        (std::numeric_limits<size_t>::max() / 4u) - (2u * kCacheLineBytes);
    if (cfg.packet_bytes == 0u || cfg.packet_bytes > kMaxPacketBytes) {
        return false;
    }
    if (cfg.parity_field != StreamParityField::GF16 &&
        cfg.parity_field != StreamParityField::GF32) {
        return false;
    }
    if (cfg.chunk_schedule != StreamChunkSchedule::Flat256 &&
        cfg.chunk_schedule != StreamChunkSchedule::DyadicRamp) {
        return false;
    }
    if (cfg.max_chunk_size < kStreamMinChunkSize ||
        cfg.max_chunk_size > kStreamMaxChunkSize ||
        !is_pow2(cfg.max_chunk_size)) {
        return false;
    }
    if (cfg.decoder_history_windows < 1u || cfg.decoder_history_windows > 4u) {
        return false;
    }
    if (cfg.decoder_max_active_repairs > kStreamMaxActiveRepairs) {
        return false;
    }
    return true;
}

[[nodiscard]] constexpr uint32_t stream_effective_max_chunk_size(const StreamConfig& cfg) noexcept {
    const uint32_t w_pow2 = uint32_t{1u} << floor_log2(cfg.window_size);
    uint32_t g = (cfg.max_chunk_size < w_pow2) ? cfg.max_chunk_size : w_pow2;
    if (g < kStreamMinChunkSize) {
        g = kStreamMinChunkSize;
    }
    if (g > kStreamMaxChunkSize) {
        g = kStreamMaxChunkSize;
    }
    return g;
}

// ============================================================================
// Wire Header for Mode 2 Causal Repair Packets
//   Carries explicit window bounds and field coordinate so encoder and decoder
//   stay 100% synchronized across packet drops, ACK window shrinks, and
//   long-stream sequence rollovers (seq >= 32,768).
// ============================================================================

inline constexpr uint16_t kRepairFlagParityGf32 = 0x0001u;  // 0 = GF16, 1 = GF32

struct RepairHeader {
    static constexpr size_t kEncodedBytes = 32u;

    uint64_t win_start = 0u;          // Inclusive oldest source sequence number in parity sum
    uint64_t win_end_exclusive = 0u;  // Exclusive newest source sequence number in parity sum
    uint64_t repair_seq = 0u;         // Monotonic repair packet ordinal (0, 1, 2, ...)
    uint32_t repair_coord = 0u;       // Field evaluation index in W_24 (x_r = omega(repair_coord))
    uint16_t flags = 0u;              // Bit 0: kRepairFlagParityGf32
    uint16_t reserved = 0u;           // Reserved; set to 0 by encoder

    // Structural field validation matching `serval_stream_repair_header_{serialize,deserialize}` 1:1.
    [[nodiscard]] constexpr bool validate() const noexcept {
        if ((flags & ~kRepairFlagParityGf32) != 0u || reserved != 0u) {
            return false;
        }
        if (win_end_exclusive < win_start) {
            return false;
        }
        const uint64_t win_len = win_end_exclusive - win_start;
        if (win_len >= kStreamSourceDomainSize) {
            return false;
        }
        const bool is_gf32 = ((flags & kRepairFlagParityGf32) != 0u);
        if (is_gf32) {
            if (repair_coord >= kMaxDomainSize) {
                return false;
            }
        } else {
            if (repair_coord >= 65536u) {
                return false;
            }
        }
        if (win_len > 0u && repair_coord < kStreamSourceDomainSize) {
            const uint32_t start_mod = static_cast<uint32_t>(win_start & kStreamSourceCoordMask);
            const uint32_t end_mod =
                static_cast<uint32_t>((win_end_exclusive - 1u) & kStreamSourceCoordMask);
            const bool collides = (start_mod <= end_mod)
                                      ? (repair_coord >= start_mod && repair_coord <= end_mod)
                                      : (repair_coord >= start_mod || repair_coord <= end_mod);
            if (collides) {
                return false;
            }
        }
        return true;
    }

    // Raw 32-byte little-endian wire encode matching `serval_stream_repair_header_serialize`
    // byte-for-byte: [0..7]=win_start, [8..15]=win_end_exclusive, [16..23]=repair_seq,
    // [24..27]=repair_coord, [28..29]=flags, [30..31]=reserved.
    // Constrained to actual `uint8_t*` pointers (plus `std::nullptr_t` for `nullptr`/`0`) so
    // bare C arrays (`uint8_t b[N]`) always route to the bounds- and validation-checked
    // `serialize(ByteSpan)` overload instead of decaying to an unchecked pointer.
    template <typename P>
        requires std::is_same_v<std::remove_cvref_t<P>, uint8_t*>
    constexpr void serialize(P&& out) const noexcept {
        if (out == nullptr) {
            return;
        }
        const uint64_t ws = win_start;
        const uint64_t we = win_end_exclusive;
        const uint64_t rs = repair_seq;
        const uint32_t rc = repair_coord;
        const uint16_t fl = flags;
        const uint16_t rv = reserved;
        auto put64 = [](uint8_t* p, uint64_t v) noexcept {
            for (size_t i = 0u; i < 8u; ++i) {
                p[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
            }
        };
        auto put32 = [](uint8_t* p, uint32_t v) noexcept {
            p[0] = static_cast<uint8_t>(v & 0xFFu);
            p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        };
        auto put16 = [](uint8_t* p, uint16_t v) noexcept {
            p[0] = static_cast<uint8_t>(v & 0xFFu);
            p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        };
        uint8_t* const dst = out;
        put64(dst + 0u, ws);
        put64(dst + 8u, we);
        put64(dst + 16u, rs);
        put32(dst + 24u, rc);
        put16(dst + 28u, fl);
        put16(dst + 30u, rv);
    }

    constexpr void serialize(std::nullptr_t) const noexcept {}

    // Checked span wire serialization matching `serval_stream_repair_header_serialize` 1:1:
    //   1. Status::InvalidArgument if `out.data() == nullptr`
    //   2. Status::InvalidSize if `out.size() < kEncodedBytes` or pointer range wraps
    //   3. Status::InvalidArgument if `[this, +sizeof(RepairHeader))` overlaps `out.first(kEncodedBytes)`
    //   4. Status::InvalidArgument if `!validate()`
    // Leaves `out` untouched on any error. Bare C arrays (`uint8_t b[N]`) select this overload.
    [[nodiscard]] constexpr Status serialize(ByteSpan out) const noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kEncodedBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges(
                this, sizeof(RepairHeader), out.data(), kEncodedBytes);
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (!validate()) {
            return Status::InvalidArgument;
        }
        uint8_t* const dst = out.data();
        serialize(dst);
        return Status::Ok;
    }

    // Checked 32-byte little-endian deserialization matching
    // `serval_stream_repair_header_deserialize` 1:1:
    //   - Status::InvalidArgument if `in == nullptr`, `[in, +kEncodedBytes)` overlaps `out`,
    //     or decoded fields fail `validate()`.
    //   - Status::InvalidSize if `[in, +kEncodedBytes)` or `[&out, +sizeof(RepairHeader))` wraps.
    // Constrained to actual byte pointers (plus `std::nullptr_t`) so bare C arrays always
    // route to the bounds-checked `deserialize(ConstByteSpan, RepairHeader&)` overload.
    // Leaves `out` untouched on any error.
    template <typename P>
        requires (std::is_same_v<std::remove_cvref_t<P>, const uint8_t*> ||
                  std::is_same_v<std::remove_cvref_t<P>, uint8_t*>)
    [[nodiscard]] static constexpr Status deserialize(P&& in,
                                                      RepairHeader& out) noexcept {
        const uint8_t* const src = in;
        if (src == nullptr) {
            return Status::InvalidArgument;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges(
                src, kEncodedBytes, &out, sizeof(RepairHeader));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        auto get64 = [](const uint8_t* p) noexcept -> uint64_t {
            uint64_t v = 0u;
            for (size_t i = 0u; i < 8u; ++i) {
                v |= static_cast<uint64_t>(p[i]) << (i * 8u);
            }
            return v;
        };
        auto get32 = [](const uint8_t* p) noexcept -> uint32_t {
            return static_cast<uint32_t>(p[0]) |
                   (static_cast<uint32_t>(p[1]) << 8u) |
                   (static_cast<uint32_t>(p[2]) << 16u) |
                   (static_cast<uint32_t>(p[3]) << 24u);
        };
        auto get16 = [](const uint8_t* p) noexcept -> uint16_t {
            return static_cast<uint16_t>(static_cast<unsigned>(p[0]) |
                                         (static_cast<unsigned>(p[1]) << 8u));
        };
        RepairHeader parsed{};
        parsed.win_start = get64(src + 0u);
        parsed.win_end_exclusive = get64(src + 8u);
        parsed.repair_seq = get64(src + 16u);
        parsed.repair_coord = get32(src + 24u);
        parsed.flags = get16(src + 28u);
        parsed.reserved = get16(src + 30u);
        if (!parsed.validate()) {
            return Status::InvalidArgument;
        }
        out = parsed;
        return Status::Ok;
    }

    [[nodiscard]] static constexpr Status deserialize(std::nullptr_t,
                                                      RepairHeader&) noexcept {
        return Status::InvalidArgument;
    }

    // Checked span deserialization matching `serval_stream_repair_header_deserialize` 1:1:
    //   1. Status::InvalidArgument if `in.data() == nullptr`
    //   2. Status::InvalidSize if `in.size() < kEncodedBytes` or pointer range wraps
    //   3. Status::InvalidArgument if `in.first(kEncodedBytes)` overlaps `out` or `!validate()`
    // Leaves `out` untouched on any error. Bare C arrays (`[const] uint8_t b[N]`) select this overload.
    [[nodiscard]] static constexpr Status deserialize(ConstByteSpan in,
                                                      RepairHeader& out) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.size() < kEncodedBytes) {
            return Status::InvalidSize;
        }
        const uint8_t* const src = in.data();
        return deserialize(src, out);
    }
};

static_assert(sizeof(RepairHeader) == 32u, "RepairHeader expected to be 32 bytes with zero padding");
static_assert(std::is_trivially_copyable_v<RepairHeader>, "RepairHeader must remain trivially copyable");
static_assert(std::is_standard_layout_v<RepairHeader>, "RepairHeader must remain standard-layout");

[[nodiscard]] constexpr StreamParityField repair_header_parity_field(const RepairHeader& hdr) noexcept {
    return ((hdr.flags & kRepairFlagParityGf32) != 0u)
               ? StreamParityField::GF32
               : StreamParityField::GF16;
}

[[nodiscard]] constexpr uint16_t stream_parity_field_flags(StreamParityField field) noexcept {
    return (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : uint16_t{0u};
}

// ============================================================================
// Shared Plane Layout, Wire Size & Collision-Free Coordinate Helpers
// ============================================================================

[[nodiscard]] constexpr uint32_t stream_plane_count(StreamParityField field) noexcept {
    return (field == StreamParityField::GF32) ? 4u : 2u;
}

[[nodiscard]] constexpr size_t stream_plane_bytes(size_t packet_bytes,
                                                  StreamParityField field) noexcept {
    return (field == StreamParityField::GF32)
               ? ((packet_bytes >> 2u) + ((packet_bytes & 3u) != 0u ? 1u : 0u))
               : ((packet_bytes >> 1u) + (packet_bytes & 1u));
}

[[nodiscard]] constexpr size_t stream_plane_stride(size_t packet_bytes,
                                                   StreamParityField field) noexcept {
    // 64B cache-line aligned and Zen-5 1KB set-associativity conflict-free (+64B on 1KB multiples).
    return alias_free_row_stride(stream_plane_bytes(packet_bytes, field), kCacheLineBytes);
}

[[nodiscard]] constexpr size_t stream_repair_wire_bytes(size_t packet_bytes,
                                                        StreamParityField field) noexcept {
    const size_t max_pad = (field == StreamParityField::GF32) ? 3u : 1u;
    if (packet_bytes == 0u || packet_bytes > std::numeric_limits<size_t>::max() - max_pad) {
        return 0u;
    }
    return static_cast<size_t>(stream_plane_count(field)) *
           stream_plane_bytes(packet_bytes, field);
}

// Source coordinate in V_15: y(seq) = omega_{seq & 32767}.
[[nodiscard]] constexpr uint32_t stream_source_coord(uint64_t seq) noexcept {
    return static_cast<uint32_t>(seq & kStreamSourceCoordMask);
}

[[nodiscard]] constexpr uint16_t stream_source_elem_gf16(uint64_t seq) noexcept {
    return omega16(static_cast<uint16_t>(seq & kStreamSourceCoordMask));
}

[[nodiscard]] constexpr uint32_t stream_source_elem_gf32(uint64_t seq) noexcept {
    return omega32(static_cast<uint32_t>(seq & kStreamSourceCoordMask));
}

[[nodiscard]] constexpr uint32_t stream_key_mix32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

// Collision-free keyed bijection for V_4-coset anchor gamma_m:
//   - GF16: 0x8000   | (((odd_key * batch_id + off_key) & 0x7FF)   << 4)  (2,048 cosets)
//   - GF32: 0x800000 | (((odd_key * batch_id + off_key) & 0x7FFFF) << 4)  (524,288 cosets)
[[nodiscard]] constexpr uint32_t stream_parity_coset_coord(uint64_t batch_id,
                                                           StreamParityField field,
                                                           uint32_t key_seed = 0u) noexcept {
    const uint32_t odd_key = stream_key_mix32(key_seed ^ 0x9E3779B9u) | 1u;
    const uint32_t off_key = stream_key_mix32(key_seed ^ 0x85EBCA6Bu);
    if (field == StreamParityField::GF16) {
        const uint32_t mask = kStreamGf16CosetCount - 1u;
        const uint32_t coset_slot = static_cast<uint32_t>(
            (static_cast<uint64_t>(odd_key) * (batch_id & mask) + off_key) & mask);
        return kStreamGf16AnchorBit | (coset_slot << kStreamCosetLogSize);
    }
    const uint32_t mask = kStreamGf32CosetCount - 1u;
    const uint32_t coset_slot = static_cast<uint32_t>(
        (static_cast<uint64_t>(odd_key) * (batch_id & mask) + off_key) & mask);
    return kStreamGf32AnchorBit | (coset_slot << kStreamCosetLogSize);
}

[[nodiscard]] constexpr uint32_t stream_repair_coord(uint64_t repair_seq,
                                                     StreamParityField field,
                                                     uint32_t key_seed = 0u) noexcept {
    const uint64_t batch_id = repair_seq >> kStreamCosetLogSize;
    const uint32_t slot = static_cast<uint32_t>(repair_seq & (kStreamCosetSize - 1u));
    return stream_parity_coset_coord(batch_id, field, key_seed) | slot;
}

static_assert((stream_parity_coset_coord(0u, StreamParityField::GF16, 0u) & 0x800Fu) == 0x8000u);
static_assert((stream_parity_coset_coord(0u, StreamParityField::GF32, 0u) & 0x80000Fu) == 0x800000u);
static_assert(stream_parity_coset_coord(0u, StreamParityField::GF16, 0u) !=
              stream_parity_coset_coord(1u, StreamParityField::GF16, 0u));
static_assert(stream_parity_coset_coord(0u, StreamParityField::GF32, 0u) !=
              stream_parity_coset_coord(1u, StreamParityField::GF32, 0u));

// Pack S-byte source packet into Q contiguous planes of stride `plane_stride` (zero-padded).
// Caller must pass `plane_stride >= stream_plane_bytes(packet_bytes, field)` and non-aliasing buffers.
inline void stream_pack_source_to_planes(const uint8_t* src,
                                         size_t packet_bytes,
                                         StreamParityField field,
                                         uint8_t* const* dst_planes,
                                         size_t plane_stride) noexcept {
    if (packet_bytes == 0u) {
        return;
    }
    const uint32_t q_count = stream_plane_count(field);
    const size_t l_bytes = stream_plane_bytes(packet_bytes, field);
    if (plane_stride < l_bytes) {
        return;
    }
    for (uint32_t q = 0u; q < q_count; ++q) {
        const size_t offset = static_cast<size_t>(q) * l_bytes;
        size_t copy_len = 0u;
        if (offset < packet_bytes) {
            const size_t rem = packet_bytes - offset;
            copy_len = (rem < l_bytes) ? rem : l_bytes;
            if (copy_len > 0u) {
                std::memcpy(dst_planes[q], src + offset, copy_len);
            }
        }
        if (copy_len < plane_stride) {
            std::memset(dst_planes[q] + copy_len, 0, plane_stride - copy_len);
        }
    }
}

// Unpack Q contiguous planes back into exact S-byte source packet.
inline void stream_unpack_planes_to_source(const uint8_t* const* src_planes,
                                           size_t packet_bytes,
                                           StreamParityField field,
                                           uint8_t* dst) noexcept {
    if (packet_bytes == 0u) {
        return;
    }
    const uint32_t q_count = stream_plane_count(field);
    const size_t l_bytes = stream_plane_bytes(packet_bytes, field);
    for (uint32_t q = 0u; q < q_count; ++q) {
        const size_t offset = static_cast<size_t>(q) * l_bytes;
        if (offset >= packet_bytes) {
            break;
        }
        const size_t rem = packet_bytes - offset;
        const size_t copy_len = (rem < l_bytes) ? rem : l_bytes;
        if (copy_len > 0u) {
            std::memcpy(dst + offset, src_planes[q], copy_len);
        }
    }
}

// Pack Q planes (first L bytes each) into contiguous repair wire buffer (`Q * L` bytes).
inline void stream_pack_planes_to_repair_wire(const uint8_t* const* src_planes,
                                              size_t packet_bytes,
                                              StreamParityField field,
                                              uint8_t* out_wire) noexcept {
    if (packet_bytes == 0u) {
        return;
    }
    const uint32_t q_count = stream_plane_count(field);
    const size_t l_bytes = stream_plane_bytes(packet_bytes, field);
    for (uint32_t q = 0u; q < q_count; ++q) {
        std::memcpy(out_wire + static_cast<size_t>(q) * l_bytes, src_planes[q], l_bytes);
    }
}

// Unpack contiguous repair wire buffer (`Q * L` bytes) into Q planes of stride `plane_stride`.
// Caller must pass `plane_stride >= stream_plane_bytes(packet_bytes, field)` and non-aliasing buffers.
inline void stream_unpack_repair_wire_to_planes(const uint8_t* wire,
                                                size_t packet_bytes,
                                                StreamParityField field,
                                                uint8_t* const* dst_planes,
                                                size_t plane_stride) noexcept {
    if (packet_bytes == 0u) {
        return;
    }
    const uint32_t q_count = stream_plane_count(field);
    const size_t l_bytes = stream_plane_bytes(packet_bytes, field);
    if (plane_stride < l_bytes) {
        return;
    }
    for (uint32_t q = 0u; q < q_count; ++q) {
        std::memcpy(dst_planes[q], wire + static_cast<size_t>(q) * l_bytes, l_bytes);
        if (l_bytes < plane_stride) {
            std::memset(dst_planes[q] + l_bytes, 0, plane_stride - l_bytes);
        }
    }
}

// ============================================================================
// Mode 2 Causal Sliding-Window StreamEncoder
//   - Zero heap allocations: all state lives in the Workspace passed to reset().
//   - Zero buffering delay on add_source_packet(); zero lookahead on emit_repair().
//   - Origin-translated GF(2^8) source chunk IFFTs + pre-accumulated V_4 parity
//     coset cache + direct SIMD Cauchy live tails (<16 packets on each edge).
//   - Concurrency & Aliasing Contract:
//       * Concurrent calls on a single StreamEncoder instance (or sharing one
//         `scratch` Workspace across threads) require external serialization.
//       * Custom `ParallelForFn` dispatchers MUST partition [begin, end) into
//         pairwise disjoint subranges and synchronously join (with all worker
//         writes visible to the calling thread) before returning.
//       * Caller packet/header buffers must not alias internal Workspace memory.
//       * In emit_repair() / emit_repair_batch(), all writable output payload
//         ranges out_data_ptrs[0..count-1] (each repair_wire_bytes() bytes) must
//         be pairwise disjoint and must not overlap out_hdrs or the out_data_ptrs
//         pointer array (and out_hdrs must not overlap out_data_ptrs); violations
//         return Status::InvalidArgument without mutating state or outputs.
// ============================================================================

class StreamEncoder {
public:
    StreamEncoder() noexcept = default;
    ~StreamEncoder() noexcept = default;

    StreamEncoder(const StreamEncoder&) = delete;
    StreamEncoder& operator=(const StreamEncoder&) = delete;

    StreamEncoder(StreamEncoder&& other) noexcept : impl_(other.impl_) {
        other.impl_ = nullptr;
    }
    StreamEncoder& operator=(StreamEncoder&& other) noexcept {
        if (this != &other) {
            impl_ = other.impl_;
            other.impl_ = nullptr;
        }
        return *this;
    }

    // Sufficient remaining workspace arena capacity (including alignment headroom)
    // for reset(cfg, ws) at any starting mark; returns 0 if `cfg` is invalid or if
    // the required arena size exceeds representable `size_t` capacity.
    [[nodiscard]] static size_t required_workspace_bytes(const StreamConfig& cfg) noexcept;

    // Sufficient remaining scratch arena capacity (including alignment and batch
    // headroom) for emit_repair() / emit_repair_batch() at any starting mark;
    // returns 0 if `cfg` is invalid or if the required size overflows `size_t`.
    [[nodiscard]] static size_t required_scratch_bytes(const StreamConfig& cfg) noexcept;

    // Initialize or reset the encoder by carving fresh state from `ws` (zero heap
    // allocations; caller may ws.reset() beforehand to reuse the arena).
    // Transactional on error: if validation or allocation fails, `ws` is rewound
    // and any previously initialized StreamEncoder state remains intact.
    // Caller must keep `ws` alive and un-rewound while this StreamEncoder is in use.
    [[nodiscard]] Status reset(const StreamConfig& cfg, Workspace& ws) noexcept;

    // Push the next causal source packet `seq` (exact `cfg.packet_bytes` bytes).
    // First packet after reset() sets the stream's initial sequence number; every
    // subsequent call must pass `seq == window_end_exclusive()` (and `<= kStreamMaxSequence`).
    // Automatically slides `window_start` forward when active window exceeds `cfg.window_size`.
    [[nodiscard]] Status add_source_packet(uint64_t seq, const uint8_t* data) noexcept;

    // Checked span overload requiring exact `payload.size() == config().packet_bytes`.
    // Returns Status::InvalidArgument if uninitialized or `payload.data() == nullptr`,
    // or Status::InvalidSize if `payload.size() != config().packet_bytes`.
    [[nodiscard]] Status add_source_packet(uint64_t seq, ConstByteSpan payload) noexcept {
        if (impl_ == nullptr || payload.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (payload.size() != config().packet_bytes) {
            return Status::InvalidSize;
        }
        return add_source_packet(seq, payload.data());
    }

    // Auto-sequenced span overload appending at `window_end_exclusive()` (0 on first packet).
    // Returns Status::InvalidArgument if uninitialized, `payload.data() == nullptr`, or
    // `window_end_exclusive() > kStreamMaxSequence`; Status::InvalidSize on size mismatch.
    [[nodiscard]] Status add_source_packet(ConstByteSpan payload) noexcept {
        if (impl_ == nullptr || payload.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (payload.size() != config().packet_bytes) {
            return Status::InvalidSize;
        }
        return add_source_packet(window_end_exclusive(), payload.data());
    }

    // Optionally advance `window_start` early (e.g., on receiver ACK), retiring
    // packets `< new_win_start` cleanly. Clamped to `window_end_exclusive()`.
    [[nodiscard]] Status advance_window(uint64_t new_win_start) noexcept;

    // Emit the next causal repair packet covering the current window [win_start, win_end_exclusive).
    // Writes exact `repair_wire_bytes()` bytes into `out_data` and populates `*out_hdr`.
    // `out_data` and `out_hdr` must not overlap (returns Status::InvalidArgument otherwise).
    // Returns Status::CapacityExceeded if repair_seq is exhausted (after UINT64_MAX has been
    // emitted, next_repair_seq() saturates at UINT64_MAX and further positive-count emits
    // return CapacityExceeded), or Status::NeedMorePackets if the active window is empty.
    [[nodiscard]] Status emit_repair(uint8_t* out_data,
                                     RepairHeader* out_hdr,
                                     Workspace& scratch,
                                     ParallelForFn parallel_for = {}) noexcept;

    // Checked span overload writing exact `repair_wire_bytes()` bytes into
    // `out_repair.first(repair_wire_bytes())` (requiring `out_repair.size() >= repair_wire_bytes()`)
    // and populating `out_header`.
    // Precedence (matching `serval_stream_encoder_emit_repair` 1:1):
    //   1. Status::InvalidArgument if uninitialized or `out_repair.data() == nullptr`
    //   2. Status::InvalidSize if `out_repair.size() < repair_wire_bytes()` or pointer range wraps
    //   3. Status::InvalidArgument if `out_repair.first(repair_wire_bytes())` overlaps `out_header`
    //      (a header placed wholly in the unused tail past `repair_wire_bytes()` is disjoint & accepted)
    //   4. CapacityExceeded (exhausted), NeedMorePackets (empty window), WorkspaceTooSmall, or Ok.
    [[nodiscard]] Status emit_repair(ByteSpan out_repair,
                                     RepairHeader& out_header,
                                     Workspace& scratch,
                                     ParallelForFn parallel_for = {}) noexcept {
        if (impl_ == nullptr || out_repair.data() == nullptr) {
            return Status::InvalidArgument;
        }
        const size_t wire = repair_wire_bytes();
        if (out_repair.size() < wire) {
            return Status::InvalidSize;
        }
        const Status ov = detail::stream_check_disjoint_ranges(
            out_repair.data(), wire, &out_header, sizeof(RepairHeader));
        if (ov != Status::Ok) {
            return ov;
        }
        return emit_repair(out_repair.data(), &out_header, scratch, parallel_for);
    }

    // Emit `count` consecutive causal repair packets covering the current window.
    // All writable output buffers `out_data_ptrs[0..count-1]` (each `repair_wire_bytes()`
    // bytes) must be pairwise disjoint and disjoint from `out_hdrs` and `out_data_ptrs`
    // (and `out_hdrs` must be disjoint from `out_data_ptrs`); overlap returns
    // Status::InvalidArgument without mutating encoder state, outputs, or scratch.
    // Returns Status::CapacityExceeded without mutating state if repair_seq is exhausted
    // or emitting `count` repairs would exceed UINT64_MAX (after emitting UINT64_MAX,
    // next_repair_seq() saturates at UINT64_MAX and further positive-count emits return
    // CapacityExceeded; `count == 0` returns Status::Ok).
    [[nodiscard]] Status emit_repair_batch(uint32_t count,
                                           uint8_t* const* out_data_ptrs,
                                           RepairHeader* out_hdrs,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for = {}) noexcept;

    [[nodiscard]] bool initialized() const noexcept { return impl_ != nullptr; }
    [[nodiscard]] const StreamConfig& config() const noexcept;
    [[nodiscard]] uint64_t window_start() const noexcept;
    [[nodiscard]] uint64_t window_end_exclusive() const noexcept;
    [[nodiscard]] uint32_t active_window_count() const noexcept;
    [[nodiscard]] uint64_t next_repair_seq() const noexcept;
    [[nodiscard]] size_t repair_wire_bytes() const noexcept;
    [[nodiscard]] uint32_t committed_chunk_count() const noexcept;
    [[nodiscard]] uint64_t committed_begin() const noexcept;
    [[nodiscard]] uint64_t committed_end() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    friend Status detail::stream_encoder_test_set_repair_seq(StreamEncoder&, uint64_t) noexcept;
    friend Status detail::stream_encoder_test_swap_to_next_bank(StreamEncoder&) noexcept;
    friend uint64_t detail::stream_encoder_test_get_metric(const StreamEncoder&, uint32_t) noexcept;
};

// ============================================================================
// Mode 2 Causal Sliding-Window StreamDecoder (3-Stage Peeler + Burst Solver)
//   - Stage 1: Intact aligned chunk batch cancellation via GF(2^8) IFFT + fft_subcoset
//   - Stage 2: Damaged aligned chunk survivor cancellation (IFFT or direct Cauchy)
//   - Stage 3: Incremental online causal staircase peeler (degree-1 peeling,
//              closed dense Cauchy burst solver O(E^2) / O(E log^2 E), and
//              0-masked pivoted Gaussian elimination with mid-burst early causal
//              emission and graceful singularity holding).
// ============================================================================

using StreamRecoverCallbackFn = void (*)(void* user_ctx,
                                         uint64_t seq,
                                         const uint8_t* data,
                                         size_t packet_bytes) noexcept;

struct StreamRecoverCallback {
    StreamRecoverCallbackFn fn = nullptr;
    void* user_ctx = nullptr;

    constexpr StreamRecoverCallback() noexcept = default;
    constexpr StreamRecoverCallback(StreamRecoverCallbackFn f, void* ctx) noexcept
        : fn(f), user_ctx(ctx) {}

    void invoke(uint64_t seq, const uint8_t* data, size_t packet_bytes) const noexcept {
        if (fn != nullptr) {
            fn(user_ctx, seq, data, packet_bytes);
        }
    }
};

struct StreamDecoderStats {
    uint64_t source_received = 0u;
    uint64_t repairs_received = 0u;
    uint64_t packets_recovered = 0u;
    uint64_t stage1_chunk_cancellations = 0u;
    uint64_t stage2_chunk_cancellations = 0u;
    uint64_t stage3_deg1_peels = 0u;
    uint64_t stage3_dense_cauchy_solves = 0u;
    uint64_t stage3_staircase_pivots = 0u;
    uint64_t singular_holds = 0u;
};

class StreamDecoder {
public:
    StreamDecoder() noexcept = default;
    // Re-entrancy & lifetime inside an active `on_recover` callback:
    //   - Destroying or move-assigning over the active owner detaches it and suppresses
    //     subsequent callbacks for the remainder of the current ingest call.
    //   - Moving from the active owner (move construction or move assignment from `other`)
    //     transfers active callback ownership to the destination handle, so subsequent
    //     callbacks continue firing on the moved-to handle.
    //   - Calling `reset()` re-entrantly on the active owner returns `Status::InvalidArgument`
    //     without mutating decoder state or unregistering the active callback.
    //   - In all cases (including if `on_recover` destroys or overwrites the handle), the
    //     persistent backing `Workspace` passed to `reset()` and the active ingest call's
    //     `scratch` `Workspace` MUST remain valid until the outer `add_source_packet()` /
    //     `add_repair_*()` call returns.
    ~StreamDecoder() noexcept {
        if (active_cb_slot_ != nullptr) {
            *active_cb_slot_ = nullptr;
        }
    }

    StreamDecoder(const StreamDecoder&) = delete;
    StreamDecoder& operator=(const StreamDecoder&) = delete;

    StreamDecoder(StreamDecoder&& other) noexcept
        : impl_(other.impl_), active_cb_slot_(other.active_cb_slot_) {
        other.impl_ = nullptr;
        other.active_cb_slot_ = nullptr;
        if (active_cb_slot_ != nullptr) {
            *active_cb_slot_ = this;
        }
    }
    StreamDecoder& operator=(StreamDecoder&& other) noexcept {
        if (this != &other) {
            if (active_cb_slot_ != nullptr) {
                *active_cb_slot_ = nullptr;
            }
            impl_ = other.impl_;
            active_cb_slot_ = other.active_cb_slot_;
            other.impl_ = nullptr;
            other.active_cb_slot_ = nullptr;
            if (active_cb_slot_ != nullptr) {
                *active_cb_slot_ = this;
            }
        }
        return *this;
    }

    // Sufficient remaining workspace arena capacity (including alignment headroom)
    // for reset(cfg, ws) at any starting mark; returns 0 if `cfg` is invalid or if
    // the required arena size exceeds representable `size_t` capacity.
    [[nodiscard]] static size_t required_workspace_bytes(const StreamConfig& cfg) noexcept;

    // Sufficient remaining scratch arena capacity (including alignment headroom)
    // for add_source_packet() / add_repair_*() at any starting mark; returns 0 if
    // `cfg` is invalid or if the required size overflows `size_t`.
    [[nodiscard]] static size_t required_scratch_bytes(const StreamConfig& cfg) noexcept;

    // Initialize or reset the decoder using memory carved from `ws` (zero heap allocations).
    // Optional `on_recover` callback fires immediately in causal order whenever any
    // erased packet is recovered (including mid-burst early causal emission).
    // Re-entrant `reset()` on the active owner inside `on_recover` returns
    // `Status::InvalidArgument` and leaves the decoder state and callback unchanged.
    // Lifetime contract: the persistent backing `ws` and the active ingest call's
    // `scratch` `Workspace` MUST remain valid until the outer `add_source_packet()` /
    // `add_repair_*()` call returns, even if `on_recover` destroys, overwrites, or moves
    // this `StreamDecoder` handle.
    [[nodiscard]] Status reset(const StreamConfig& cfg,
                               Workspace& ws,
                               StreamRecoverCallback on_recover = {}) noexcept;

    // Replace or clear the recovery callback. Intentionally permitted during an
    // active `on_recover` callback so a receiver can safely self-unregister or swap
    // `user_ctx` mid-emission; remaining newly recovered packets stay intact in the
    // pull FIFO (`pop_recovered()`).
    void set_recover_callback(StreamRecoverCallback on_recover) noexcept;

    // Ingest a received systematic source packet `seq` (`cfg.packet_bytes` bytes).
    // Immediately cancels `D[seq]` from any active unresolved repair equations covering
    // `seq` and cascades Stage 3 peeling/solving. Duplicate arrivals for a retained sequence
    // verify payload equality (returning Status::Ok on exact match or Status::InvalidArgument
    // without mutating state on payload mismatch); arrivals for already-evicted sequences
    // below the retention window return Status::Ok cleanly without perturbing state.
    [[nodiscard]] Status add_source_packet(uint64_t seq,
                                           const uint8_t* data,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for = {}) noexcept;

    // Checked span overload requiring exact `payload.size() == config().packet_bytes`.
    // Returns Status::InvalidArgument if uninitialized, called re-entrantly inside `on_recover`,
    // or `payload.data() == nullptr`; Status::InvalidSize if `payload.size() != config().packet_bytes`.
    [[nodiscard]] Status add_source_packet(uint64_t seq,
                                           ConstByteSpan payload,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for = {}) noexcept {
        if (impl_ == nullptr || active_cb_slot_ != nullptr || payload.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (payload.size() != config().packet_bytes) {
            return Status::InvalidSize;
        }
        return add_source_packet(seq, payload.data(), scratch, parallel_for);
    }

    // Ingest a single received causal repair packet (`repair_bytes == repair_wire_bytes()`).
    // Runs Stage 1/2 survivor cancellation and Stage 3 online staircase peeling / burst
    // solving, emitting any newly determined source packets immediately.
    [[nodiscard]] Status add_repair_packet(const RepairHeader& hdr,
                                           const uint8_t* repair_data,
                                           size_t repair_bytes,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for = {}) noexcept;

    // Checked span overload forwarding `(payload.data(), payload.size())`.
    // Preserves exact error precedence: InvalidArgument if uninitialized, re-entrant inside
    // `on_recover`, or `payload.data() == nullptr`; InvalidSize if `payload.size() != repair_wire_bytes()`.
    [[nodiscard]] Status add_repair_packet(const RepairHeader& hdr,
                                           ConstByteSpan payload,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for = {}) noexcept {
        return add_repair_packet(hdr, payload.data(), payload.size(), scratch, parallel_for);
    }

    // Ingest a batch of `count` repair packets (enabling Stage 1/2 shared V_4-coset
    // batch cancellation across multiple repairs before Stage 3 solving).
    [[nodiscard]] Status add_repair_batch(const RepairHeader* hdrs,
                                          const uint8_t* const* repair_ptrs,
                                          const size_t* repair_bytes_arr,
                                          uint32_t count,
                                          Workspace& scratch,
                                          ParallelForFn parallel_for = {}) noexcept;

    [[nodiscard]] bool initialized() const noexcept { return impl_ != nullptr; }
    [[nodiscard]] const StreamConfig& config() const noexcept;
    [[nodiscard]] size_t repair_wire_bytes() const noexcept;

    // Query or copy a received/recovered source packet still within retained history.
    [[nodiscard]] bool has_source_packet(uint64_t seq) const noexcept;
    [[nodiscard]] Status copy_source_packet(uint64_t seq, uint8_t* out_data) const noexcept;
    [[nodiscard]] Status copy_source_packet(uint64_t seq, ByteSpan out_data) const noexcept {
        if (impl_ == nullptr || out_data.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out_data.size() < config().packet_bytes) {
            return Status::InvalidSize;
        }
        return copy_source_packet(seq, out_data.data());
    }

    // Pull-based recovered packet FIFO (alternative or complement to StreamRecoverCallback).
    // `pop_recovered()` pops the next newly recovered packet; if `out_data != nullptr`,
    // copies exact `cfg.packet_bytes` bytes into `out_data`. Calling `pop_recovered()`
    // re-entrantly from inside an active `on_recover` callback returns `false` without
    // modifying the FIFO or writing to `out_seq` / `out_data`.
    [[nodiscard]] size_t pending_recovered_count() const noexcept;
    [[nodiscard]] bool pop_recovered(uint64_t* out_seq, uint8_t* out_data = nullptr) noexcept;

    // Active unresolved state inspection & diagnostic counters.
    [[nodiscard]] uint32_t active_equation_count() const noexcept;
    [[nodiscard]] uint32_t unresolved_erasure_count() const noexcept;
    [[nodiscard]] StreamDecoderStats stats() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    StreamDecoder** active_cb_slot_ = nullptr;
};

}  // namespace serval
