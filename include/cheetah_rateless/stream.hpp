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
// Internal test-only hook declarations (definitions are compiled ONLY when
// CHEETAH_RATELESS_ENABLE_TEST_HOOKS is enabled -> zero symbols in production builds;
// declared unconditionally so `class StreamEncoder` keeps an identical ODR token sequence
// across tests-enabled library builds and installed consumers).
[[nodiscard]] Status stream_encoder_test_set_repair_seq(StreamEncoder& enc,
                                                        uint64_t next_repair_seq) noexcept;
[[nodiscard]] Status stream_encoder_test_swap_to_next_bank(StreamEncoder& enc) noexcept;
[[nodiscard]] uint64_t stream_encoder_test_get_metric(const StreamEncoder& enc,
                                                      uint32_t metric_id) noexcept;
}  // namespace detail

namespace detail {

// Runtime single-range pointer wrap check (safe to call before reading bytes at `ptr`).
[[nodiscard]] inline bool stream_range_wraps(const void* ptr, size_t len) noexcept {
    if (ptr == nullptr || len == 0u) {
        return false;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    return len > std::numeric_limits<uintptr_t>::max() - start;
}

// Runtime pointer-range disjointness helper matching `src/serval_c.cpp::check_disjoint_ranges` 1:1.
[[nodiscard]] inline Status stream_check_disjoint_ranges(const void* a_ptr,
                                                         size_t a_len,
                                                         const void* b_ptr,
                                                         size_t b_len) noexcept {
    if (stream_range_wraps(a_ptr, a_len) || stream_range_wraps(b_ptr, b_len)) {
        return Status::InvalidSize;
    }
    if (a_ptr == nullptr || b_ptr == nullptr || a_len == 0u || b_len == 0u) {
        return Status::Ok;
    }
    const uintptr_t a_start = reinterpret_cast<uintptr_t>(a_ptr);
    const uintptr_t b_start = reinterpret_cast<uintptr_t>(b_ptr);
    const uintptr_t a_end = a_start + static_cast<uintptr_t>(a_len);
    const uintptr_t b_end = b_start + static_cast<uintptr_t>(b_len);
    if (a_start < b_end && b_start < a_end) {
        return Status::InvalidArgument;
    }
    return Status::Ok;
}

// Runtime 3-way pointer-range disjointness helper enforcing wrap (InvalidSize) > overlap (InvalidArgument)
// across all 3 ranges simultaneously.
[[nodiscard]] inline Status stream_check_disjoint_ranges3(const void* a_ptr,
                                                          size_t a_len,
                                                          const void* b_ptr,
                                                          size_t b_len,
                                                          const void* c_ptr,
                                                          size_t c_len) noexcept {
    if (stream_range_wraps(a_ptr, a_len) ||
        stream_range_wraps(b_ptr, b_len) ||
        stream_range_wraps(c_ptr, c_len)) {
        return Status::InvalidSize;
    }
    Status ov = stream_check_disjoint_ranges(a_ptr, a_len, b_ptr, b_len);
    if (ov != Status::Ok) {
        return ov;
    }
    ov = stream_check_disjoint_ranges(a_ptr, a_len, c_ptr, c_len);
    if (ov != Status::Ok) {
        return ov;
    }
    return stream_check_disjoint_ranges(b_ptr, b_len, c_ptr, c_len);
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
    // Wire consistency verification policy (default false: trust transport — drop redundant
    // all-known repairs, retained duplicate sources, duplicate active repairs, and overdetermined
    // newly-deg-0 / linearly-dependent equations without O(W) payload re-verification).
    // Set to `true` for opt-in strict algebraic consistency verification on unauthenticated links
    // or diagnostics (prospective when toggled mid-stream; does not retroactively authenticate prior
    // state). Odd-S zero-padding, empty-window zero payload, and header/bounds checks remain always
    // fail-closed regardless of this flag.
    bool verify_wire_consistency = false;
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

// Configuration ceiling on chunk size (`min(cfg.max_chunk_size, floor_pow2(cfg.window_size))`,
// clamped to [16, 256]). Note: internal encoder/decoder planners may choose a smaller runtime
// chunk cap (or tiny-window direct-Cauchy mode) for optimal cache/latency behavior.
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
    static constexpr size_t kMinCompactBytes = 8u;
    static constexpr size_t kMaxCompactBytes = 14u;
    static constexpr size_t kRelativeGf16Bytes = 6u;
    static constexpr size_t kRelativeGf32Bytes = 7u;
    static constexpr uint64_t kRelativeMaxSpan = uint64_t{1u} << 18u;  // 262,144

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
            if (detail::stream_range_wraps(this, sizeof(RepairHeader)) ||
                detail::stream_range_wraps(out.data(), out.size())) {
                return Status::InvalidSize;
            }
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
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(in.data(), in.size()) ||
                detail::stream_range_wraps(&out, sizeof(RepairHeader))) {
                return Status::InvalidSize;
            }
        }
        const uint8_t* const src = in.data();
        return deserialize(src, out);
    }

    // ------------------------------------------------------------------------
    // Compact Wire Framing: M2-Var (8..14 B Stateless Absolute) & M2-R (6/7 B Relative)
    //   NOTE: Compact formats omit `repair_seq` (decoded as 0u), because StreamDecoder
    //   never reads `repair_seq` and stays 100% seed-agnostic via explicit `repair_coord`.
    // ------------------------------------------------------------------------

    // True iff `validate()` holds, `win_len` is in [1, kStreamMaxWindow] (1..16384),
    // and `repair_coord` carries the canonical parity anchor bit (0x8000 for GF16,
    // 0x800000 for GF32). Covers 100% of StreamEncoder-emitted repairs.
    [[nodiscard]] constexpr bool is_canonical_anchored_repair() const noexcept {
        if (!validate()) {
            return false;
        }
        const uint64_t win_len = win_end_exclusive - win_start;
        if (win_len == 0u || win_len > kStreamMaxWindow) {
            return false;
        }
        const bool is_gf32 = ((flags & kRepairFlagParityGf32) != 0u);
        if (is_gf32) {
            return (repair_coord & 0xFF800000u) == kStreamGf32AnchorBit;
        }
        return (repair_coord & 0xFFFF8000u) == kStreamGf16AnchorBit;
    }

    // Exact M2-Var compact wire length in [8, 14] bytes, or 0 if `!validate()`:
    //   - Canonical anchored GF16: 8 B (< 2^32), 10 B (< 2^48), 12 B (>= 2^48)
    //   - Canonical anchored GF32: 9 B (< 2^32), 11 B (< 2^48), 13 B (>= 2^48)
    //   - General 0xC0 escape (valid non-anchored / empty / > 16384 window): 13 B GF16, 14 B GF32.
    [[nodiscard]] constexpr size_t compact_serialized_size() const noexcept {
        if (!validate()) {
            return 0u;
        }
        const bool is_gf32 = ((flags & kRepairFlagParityGf32) != 0u);
        if (!is_canonical_anchored_repair()) {
            return is_gf32 ? 14u : 13u;
        }
        const size_t meta_bytes = is_gf32 ? 4u : 3u;
        size_t ws_bytes = 8u;
        if (win_start < (uint64_t{1u} << 32u)) {
            ws_bytes = 4u;
        } else if (win_start < (uint64_t{1u} << 48u)) {
            ws_bytes = 6u;
        }
        return 1u + meta_bytes + ws_bytes;
    }

    // True iff `count` aliases any member of this RepairHeader (active in both constexpr and runtime).
    [[nodiscard]] constexpr bool count_aliases_self(const size_t& count) const noexcept {
        const void* const cp = static_cast<const void*>(&count);
        return cp == static_cast<const void*>(this) ||
               cp == static_cast<const void*>(&win_start) ||
               cp == static_cast<const void*>(&win_end_exclusive) ||
               cp == static_cast<const void*>(&repair_seq) ||
               cp == static_cast<const void*>(&repair_coord) ||
               cp == static_cast<const void*>(&flags) ||
               cp == static_cast<const void*>(&reserved);
    }

    // Stateless canonical M2-Var serialization (8..14 B; drops `repair_seq`).
    // Precedence:
    //   1. Status::InvalidArgument if `out.data() == nullptr`
    //   2. Status::InvalidSize if `out.size() < kMinCompactBytes` or any pointer range wraps
    //   3. Status::InvalidArgument if `!validate()`
    //   4. Status::InvalidSize if `out.size() < compact_serialized_size()`
    //   5. Status::InvalidArgument if `this`, `out.first(need)`, or `out_written` overlap
    // Mutates `out` and `out_written` ONLY on Status::Ok.
    [[nodiscard]] constexpr Status serialize_compact(ByteSpan out,
                                                     size_t& out_written) const noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kMinCompactBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(this, sizeof(RepairHeader)) ||
                detail::stream_range_wraps(&out_written, sizeof(size_t)) ||
                detail::stream_range_wraps(out.data(), out.size())) {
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
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                this, sizeof(RepairHeader), out.data(), need, &out_written, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (count_aliases_self(out_written)) {
            return Status::InvalidArgument;
        }

        const uint64_t ws = win_start;
        const uint64_t win_len = win_end_exclusive - ws;
        const uint32_t rc = repair_coord;
        const bool is_gf32 = ((flags & kRepairFlagParityGf32) != 0u);
        uint8_t* const dst = out.data();

        auto put_le = [](uint8_t* p, uint64_t v, size_t n) noexcept {
            for (size_t i = 0u; i < n; ++i) {
                p[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
            }
        };

        if (is_canonical_anchored_repair()) {
            uint32_t w_mode = 2u;
            size_t ws_bytes = 8u;
            if (ws < (uint64_t{1u} << 32u)) {
                w_mode = 0u;
                ws_bytes = 4u;
            } else if (ws < (uint64_t{1u} << 48u)) {
                w_mode = 1u;
                ws_bytes = 6u;
            }
            const uint32_t lm1 = static_cast<uint32_t>(win_len - 1u);
            const uint32_t gf_bit = is_gf32 ? 1u : 0u;
            const uint32_t coord_low = is_gf32 ? (rc & 0x7FFFFFu) : (rc & 0x7FFFu);
            const uint32_t meta = (coord_low << 9u) | ((lm1 >> 5u) & 0x1FFu);
            const size_t meta_bytes = is_gf32 ? 4u : 3u;

            dst[0] = static_cast<uint8_t>((w_mode << 6u) | (gf_bit << 5u) | (lm1 & 0x1Fu));
            put_le(dst + 1u, static_cast<uint64_t>(meta), meta_bytes);
            put_le(dst + 1u + meta_bytes, ws, ws_bytes);
        } else {
            // General 0xC0 escape (13 B GF16 / 14 B GF32)
            const uint16_t len_field = static_cast<uint16_t>(
                (is_gf32 ? uint16_t{0x8000u} : uint16_t{0u}) |
                static_cast<uint16_t>(win_len & 0x7FFFu));
            dst[0] = 0xC0u;
            put_le(dst + 1u, ws, 8u);
            put_le(dst + 9u, static_cast<uint64_t>(len_field), 2u);
            put_le(dst + 11u, static_cast<uint64_t>(rc), is_gf32 ? 3u : 2u);
        }

        out_written = need;
        return Status::Ok;
    }

    // Stateless canonical M2-Var repair header deserialization (sets `out.repair_seq = 0u`).
    // Rejects multiplexed source tags (0xC1..0xC3), reserved tags (0xC4..0xFF), non-minimal
    // width encodings, canonical headers encoded via 0xC0 escape, and invalid/overflowing fields
    // with Status::InvalidArgument. Returns Status::InvalidSize on truncated input or pointer wrap.
    // Mutates `out` and `out_consumed` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status deserialize_compact(ConstByteSpan in,
                                                              RepairHeader& out,
                                                              size_t& out_consumed) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.empty()) {
            return Status::InvalidSize;
        }
        const uint8_t* const src = in.data();
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(src, in.size()) ||
                detail::stream_range_wraps(&out, sizeof(RepairHeader)) ||
                detail::stream_range_wraps(&out_consumed, sizeof(size_t))) {
                return Status::InvalidSize;
            }
        }
        const uint8_t tag = src[0];
        const uint32_t hi = static_cast<uint32_t>(tag >> 6u);

        auto get_le = [](const uint8_t* p, size_t n) noexcept -> uint64_t {
            uint64_t v = 0u;
            for (size_t i = 0u; i < n; ++i) {
                v |= static_cast<uint64_t>(p[i]) << (i * 8u);
            }
            return v;
        };

        if (hi < 3u) {
            const uint32_t w_mode = hi;
            const bool is_gf32 = ((tag & 0x20u) != 0u);
            const size_t meta_bytes = is_gf32 ? 4u : 3u;
            const size_t ws_bytes = (w_mode == 0u) ? 4u : ((w_mode == 1u) ? 6u : 8u);
            const size_t total = 1u + meta_bytes + ws_bytes;
            if (in.size() < total) {
                return Status::InvalidSize;
            }
            if (!std::is_constant_evaluated()) {
                const Status ov = detail::stream_check_disjoint_ranges3(
                    src, total, &out, sizeof(RepairHeader), &out_consumed, sizeof(size_t));
                if (ov != Status::Ok) {
                    return ov;
                }
            }
            if (out.count_aliases_self(out_consumed)) {
                return Status::InvalidArgument;
            }

            const uint32_t meta = static_cast<uint32_t>(get_le(src + 1u, meta_bytes));
            const uint64_t ws = get_le(src + 1u + meta_bytes, ws_bytes);
            if ((w_mode == 1u && ws < (uint64_t{1u} << 32u)) ||
                (w_mode == 2u && ws < (uint64_t{1u} << 48u))) {
                return Status::InvalidArgument;
            }
            const uint32_t lm1 =
                static_cast<uint32_t>(tag & 0x1Fu) | ((meta & 0x1FFu) << 5u);
            const uint64_t win_len = static_cast<uint64_t>(lm1) + 1u;
            if (ws > std::numeric_limits<uint64_t>::max() - win_len) {
                return Status::InvalidArgument;
            }
            const uint32_t coord_low = meta >> 9u;
            RepairHeader parsed{};
            parsed.win_start = ws;
            parsed.win_end_exclusive = ws + win_len;
            parsed.repair_seq = 0u;
            parsed.repair_coord =
                (is_gf32 ? kStreamGf32AnchorBit : kStreamGf16AnchorBit) | coord_low;
            parsed.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
            parsed.reserved = 0u;
            if (!parsed.is_canonical_anchored_repair()) {
                return Status::InvalidArgument;
            }
            out = parsed;
            out_consumed = total;
            return Status::Ok;
        }

        if (tag != 0xC0u) {
            return Status::InvalidArgument;
        }
        if (in.size() < 11u) {
            return Status::InvalidSize;
        }
        const uint16_t len_field = static_cast<uint16_t>(get_le(src + 9u, 2u));
        const bool is_gf32 = ((len_field & 0x8000u) != 0u);
        const size_t total = is_gf32 ? 14u : 13u;
        if (in.size() < total) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                src, total, &out, sizeof(RepairHeader), &out_consumed, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (out.count_aliases_self(out_consumed)) {
            return Status::InvalidArgument;
        }

        const uint64_t ws = get_le(src + 1u, 8u);
        const uint64_t win_len = static_cast<uint64_t>(len_field & 0x7FFFu);
        if (ws > std::numeric_limits<uint64_t>::max() - win_len) {
            return Status::InvalidArgument;
        }
        const uint32_t rc = static_cast<uint32_t>(get_le(src + 11u, is_gf32 ? 3u : 2u));
        RepairHeader parsed{};
        parsed.win_start = ws;
        parsed.win_end_exclusive = ws + win_len;
        parsed.repair_seq = 0u;
        parsed.repair_coord = rc;
        parsed.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
        parsed.reserved = 0u;
        if (!parsed.validate() || parsed.is_canonical_anchored_repair()) {
            return Status::InvalidArgument;
        }
        out = parsed;
        out_consumed = total;
        return Status::Ok;
    }

    // Opt-in transport-anchored M2-R relative wire size: 6 B (GF16), 7 B (GF32), or
    // 0 if `!is_canonical_anchored_repair()`.
    [[nodiscard]] constexpr size_t relative_serialized_size() const noexcept {
        if (!is_canonical_anchored_repair()) {
            return 0u;
        }
        return ((flags & kRepairFlagParityGf32) != 0u) ? kRelativeGf32Bytes : kRelativeGf16Bytes;
    }

    // Opt-in transport-anchored M2-R relative serialization (6 B GF16 / 7 B GF32, 0 wasted bits).
    // Encodes only `win_start mod 2^18` (18 bits), `win_len - 1` (14 bits), `is_gf32` (1 bit),
    // and `coord_low` (15/23 bits); drops `repair_seq` (decoded as 0u).
    //
    // SECURITY / ANTI-ALIASING WARNING:
    //   Because 2^18 = 262,144 = 8 * 32,768 is a multiple of kStreamSourceDomainSize, an
    //   unauthenticated >= 262,144-packet outage produces identical `win_start mod 2^18` AND
    //   identical V_15 source coordinates, which would silently corrupt recovered payloads if
    //   decoded against a stale anchor! Use M2-R ONLY when the enclosing transport/AEAD layer
    //   (e.g. QUIC/SRTP/DTLS) authenticates a per-datagram interval `[min_win_start, max_win_start]`
    //   of width < 262,144. For bare data diodes or unauthenticated links, ALWAYS use M2-Var!
    // Mutates `out` and `out_written` ONLY on Status::Ok.
    [[nodiscard]] constexpr Status serialize_relative(ByteSpan out,
                                                      size_t& out_written) const noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kRelativeGf16Bytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(this, sizeof(RepairHeader)) ||
                detail::stream_range_wraps(&out_written, sizeof(size_t)) ||
                detail::stream_range_wraps(out.data(), out.size())) {
                return Status::InvalidSize;
            }
        }
        const size_t need = relative_serialized_size();
        if (need == 0u) {
            return Status::InvalidArgument;
        }
        if (out.size() < need) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                this, sizeof(RepairHeader), out.data(), need, &out_written, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (count_aliases_self(out_written)) {
            return Status::InvalidArgument;
        }

        const bool is_gf32 = ((flags & kRepairFlagParityGf32) != 0u);
        const uint32_t lm1 = static_cast<uint32_t>((win_end_exclusive - win_start) - 1u);
        const uint32_t ws18 = static_cast<uint32_t>(win_start & 0x3FFFFULL);
        const uint32_t coord_low = is_gf32 ? (repair_coord & 0x7FFFFFu) : (repair_coord & 0x7FFFu);
        const uint32_t ws_mid = (ws18 >> 1u) & 0xFFFFu;
        const uint32_t tail = ((ws18 >> 17u) & 1u) | (coord_low << 1u);

        uint8_t* const dst = out.data();
        dst[0] = static_cast<uint8_t>((is_gf32 ? 0x80u : 0u) | (lm1 & 0x7Fu));
        dst[1] = static_cast<uint8_t>(((lm1 >> 7u) & 0x7Fu) | ((ws18 & 1u) << 7u));
        dst[2] = static_cast<uint8_t>(ws_mid & 0xFFu);
        dst[3] = static_cast<uint8_t>((ws_mid >> 8u) & 0xFFu);
        dst[4] = static_cast<uint8_t>(tail & 0xFFu);
        dst[5] = static_cast<uint8_t>((tail >> 8u) & 0xFFu);
        if (is_gf32) {
            dst[6] = static_cast<uint8_t>((tail >> 16u) & 0xFFu);
        }
        out_written = need;
        return Status::Ok;
    }

    // Opt-in transport-anchored M2-R relative deserialization (6 B GF16 / 7 B GF32).
    // Caller MUST supply an enclosing transport/AEAD-verified interval `[min_win_start, max_win_start]`
    // for this specific datagram with `max_win_start >= min_win_start` and
    // `(max_win_start - min_win_start) < kRelativeMaxSpan` (262,144). Rejects wider intervals,
    // out-of-interval `win_start mod 2^18` residues, and 64-bit window overflow with
    // Status::InvalidArgument. Sets `out.repair_seq = 0u`.
    // Mutates `out` and `out_consumed` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status deserialize_relative(ConstByteSpan in,
                                                               uint64_t min_win_start,
                                                               uint64_t max_win_start,
                                                               RepairHeader& out,
                                                               size_t& out_consumed) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.empty()) {
            return Status::InvalidSize;
        }
        const uint8_t* const src = in.data();
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(src, in.size()) ||
                detail::stream_range_wraps(&out, sizeof(RepairHeader)) ||
                detail::stream_range_wraps(&out_consumed, sizeof(size_t))) {
                return Status::InvalidSize;
            }
        }
        const bool is_gf32 = ((src[0] & 0x80u) != 0u);
        const size_t total = is_gf32 ? kRelativeGf32Bytes : kRelativeGf16Bytes;
        if (in.size() < total) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                src, total, &out, sizeof(RepairHeader), &out_consumed, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (out.count_aliases_self(out_consumed)) {
            return Status::InvalidArgument;
        }
        if (max_win_start < min_win_start) {
            return Status::InvalidArgument;
        }
        const uint64_t span = max_win_start - min_win_start;
        if (span >= kRelativeMaxSpan) {
            return Status::InvalidArgument;
        }

        const uint32_t lm1 = static_cast<uint32_t>(src[0] & 0x7Fu) |
                             (static_cast<uint32_t>(src[1] & 0x7Fu) << 7u);
        uint32_t tail = static_cast<uint32_t>(src[4]) |
                        (static_cast<uint32_t>(src[5]) << 8u);
        if (is_gf32) {
            tail |= static_cast<uint32_t>(src[6]) << 16u;
        }
        const uint32_t ws18 = static_cast<uint32_t>(src[1] >> 7u) |
                              (static_cast<uint32_t>(src[2]) << 1u) |
                              (static_cast<uint32_t>(src[3]) << 9u) |
                              ((tail & 1u) << 17u);
        const uint32_t min_mod = static_cast<uint32_t>(min_win_start & 0x3FFFFULL);
        const uint32_t delta = (ws18 - min_mod) & 0x3FFFFu;
        if (static_cast<uint64_t>(delta) > span) {
            return Status::InvalidArgument;
        }

        const uint64_t ws = min_win_start + static_cast<uint64_t>(delta);
        const uint64_t win_len = static_cast<uint64_t>(lm1) + 1u;
        if (ws > std::numeric_limits<uint64_t>::max() - win_len) {
            return Status::InvalidArgument;
        }
        const uint32_t coord_low = tail >> 1u;
        RepairHeader parsed{};
        parsed.win_start = ws;
        parsed.win_end_exclusive = ws + win_len;
        parsed.repair_seq = 0u;
        parsed.repair_coord =
            (is_gf32 ? kStreamGf32AnchorBit : kStreamGf16AnchorBit) | coord_low;
        parsed.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
        parsed.reserved = 0u;
        if (!parsed.is_canonical_anchored_repair()) {
            return Status::InvalidArgument;
        }
        out = parsed;
        out_consumed = total;
        return Status::Ok;
    }
};

static_assert(sizeof(RepairHeader) == 32u, "RepairHeader expected to be 32 bytes with zero padding");
static_assert(std::is_trivially_copyable_v<RepairHeader>, "RepairHeader must remain trivially copyable");
static_assert(std::is_standard_layout_v<RepairHeader>, "RepairHeader must remain standard-layout");

// ============================================================================
// Multiplexed Mode 2 Compact Frame (M2-Var Source 5/7/9 B + Repair 8..14 B)
//   Self-delimiting single-stream framing multiplexing both source sequence tags
//   (0xC1..0xC3) and repair headers (0x00..0xC0) with 0xC4..0xFF reserved/rejected.
// ============================================================================

struct StreamCompactFrame {
    enum class Kind : uint8_t {
        Source = 0u,
        Repair = 1u,
    };

    static constexpr size_t kMinBytes = 5u;
    static constexpr size_t kMaxBytes = 14u;

    Kind kind = Kind::Source;
    uint64_t source_seq = 0u;
    RepairHeader repair{};

    [[nodiscard]] constexpr bool count_aliases_self(const size_t& count) const noexcept {
        const void* const cp = static_cast<const void*>(&count);
        return cp == static_cast<const void*>(this) ||
               cp == static_cast<const void*>(&kind) ||
               cp == static_cast<const void*>(&source_seq) ||
               repair.count_aliases_self(count);
    }

    // Inspect the wire prefix to determine exact total encoded frame size (5..14 B),
    // or 0 if `prefix.data() == nullptr`, `prefix.empty()`, pointer range wraps, the tag
    // is reserved (0xC4..0xFF), or `tag == 0xC0` with fewer than 11 prefix bytes (1 B suffices
    // for all tags except the 0xC0 general escape, which needs 11 B to read `is_gf32` at byte 10).
    [[nodiscard]] static constexpr size_t encoded_size_from_prefix(ConstByteSpan prefix) noexcept {
        if (prefix.data() == nullptr || prefix.empty()) {
            return 0u;
        }
        if (!std::is_constant_evaluated() && detail::stream_range_wraps(prefix.data(), prefix.size())) {
            return 0u;
        }
        const uint8_t tag = prefix[0];
        const uint32_t hi = static_cast<uint32_t>(tag >> 6u);
        if (hi < 3u) {
            const size_t meta_bytes = ((tag & 0x20u) != 0u) ? 4u : 3u;
            const size_t ws_bytes = (hi == 0u) ? 4u : ((hi == 1u) ? 6u : 8u);
            return 1u + meta_bytes + ws_bytes;
        }
        if (tag == 0xC0u) {
            if (prefix.size() < 11u) {
                return 0u;
            }
            return ((prefix[10] & 0x80u) != 0u) ? 14u : 13u;
        }
        if (tag == 0xC1u) {
            return 5u;
        }
        if (tag == 0xC2u) {
            return 7u;
        }
        if (tag == 0xC3u) {
            return 9u;
        }
        return 0u;
    }

    // Canonical multiplexed source frame size: 5 B (< 2^32), 7 B (< 2^48), 9 B (<= kStreamMaxSequence),
    // or 0 if `seq > kStreamMaxSequence`.
    [[nodiscard]] static constexpr size_t source_serialized_size(uint64_t seq) noexcept {
        if (seq > kStreamMaxSequence) {
            return 0u;
        }
        if (seq < (uint64_t{1u} << 32u)) {
            return 5u;
        }
        if (seq < (uint64_t{1u} << 48u)) {
            return 7u;
        }
        return 9u;
    }

    // Serialize a multiplexed source sequence tag (0xC1/0xC2/0xC3 + canonical LE seq).
    // Mutates `out` and `out_written` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status serialize_source(uint64_t seq,
                                                           ByteSpan out,
                                                           size_t& out_written) noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kMinBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(&out_written, sizeof(size_t)) ||
                detail::stream_range_wraps(out.data(), out.size())) {
                return Status::InvalidSize;
            }
        }
        const size_t need = source_serialized_size(seq);
        if (need == 0u) {
            return Status::InvalidArgument;
        }
        if (out.size() < need) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges(
                out.data(), need, &out_written, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        uint8_t* const dst = out.data();
        const uint8_t tag = (need == 5u) ? 0xC1u : ((need == 7u) ? 0xC2u : 0xC3u);
        dst[0] = tag;
        const size_t seq_bytes = need - 1u;
        for (size_t i = 0u; i < seq_bytes; ++i) {
            dst[1u + i] = static_cast<uint8_t>((seq >> (i * 8u)) & 0xFFu);
        }
        out_written = need;
        return Status::Ok;
    }

    // Serialize a multiplexed repair frame (delegates 1:1 to `RepairHeader::serialize_compact`).
    // Mutates `out` and `out_written` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status serialize_repair(const RepairHeader& hdr,
                                                           ByteSpan out,
                                                           size_t& out_written) noexcept {
        return hdr.serialize_compact(out, out_written);
    }

    // Deserialize either a multiplexed source frame (0xC1..0xC3) or a compact repair frame
    // (0x00..0xC0). Enforces canonical minimal width, `seq <= kStreamMaxSequence`, and full
    // RepairHeader validation; rejects 0xC4..0xFF with Status::InvalidArgument.
    // Mutates `out` and `out_consumed` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status deserialize(ConstByteSpan in,
                                                      StreamCompactFrame& out,
                                                      size_t& out_consumed) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.empty()) {
            return Status::InvalidSize;
        }
        const uint8_t* const src = in.data();
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(src, in.size()) ||
                detail::stream_range_wraps(&out, sizeof(StreamCompactFrame)) ||
                detail::stream_range_wraps(&out_consumed, sizeof(size_t))) {
                return Status::InvalidSize;
            }
        }
        const uint8_t tag = src[0];
        if (tag == 0xC1u || tag == 0xC2u || tag == 0xC3u) {
            const size_t total = (tag == 0xC1u) ? 5u : ((tag == 0xC2u) ? 7u : 9u);
            if (in.size() < total) {
                return Status::InvalidSize;
            }
            if (!std::is_constant_evaluated()) {
                const Status ov = detail::stream_check_disjoint_ranges3(
                    src, total, &out, sizeof(StreamCompactFrame), &out_consumed, sizeof(size_t));
                if (ov != Status::Ok) {
                    return ov;
                }
            }
            if (out.count_aliases_self(out_consumed)) {
                return Status::InvalidArgument;
            }
            uint64_t seq = 0u;
            const size_t seq_bytes = total - 1u;
            for (size_t i = 0u; i < seq_bytes; ++i) {
                seq |= static_cast<uint64_t>(src[1u + i]) << (i * 8u);
            }
            if ((tag == 0xC2u && seq < (uint64_t{1u} << 32u)) ||
                (tag == 0xC3u && seq < (uint64_t{1u} << 48u)) ||
                seq > kStreamMaxSequence) {
                return Status::InvalidArgument;
            }
            StreamCompactFrame parsed{};
            parsed.kind = Kind::Source;
            parsed.source_seq = seq;
            parsed.repair = RepairHeader{};
            out = parsed;
            out_consumed = total;
            return Status::Ok;
        }
        if (tag > 0xC0u) {
            return Status::InvalidArgument;
        }

        // Repair frame (0x00..0xC0): verify total length & disjointness against the entire
        // `StreamCompactFrame` output struct before delegating to `RepairHeader::deserialize_compact`.
        if (tag == 0xC0u && in.size() < 11u) {
            return Status::InvalidSize;
        }
        const size_t total = encoded_size_from_prefix(in);
        if (total == 0u) {
            return Status::InvalidArgument;
        }
        if (in.size() < total) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                src, total, &out, sizeof(StreamCompactFrame), &out_consumed, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (out.count_aliases_self(out_consumed)) {
            return Status::InvalidArgument;
        }
        RepairHeader parsed_hdr{};
        size_t consumed = 0u;
        const Status st = RepairHeader::deserialize_compact(in.first(total), parsed_hdr, consumed);
        if (st != Status::Ok) {
            return st;
        }
        StreamCompactFrame parsed{};
        parsed.kind = Kind::Repair;
        parsed.source_seq = 0u;
        parsed.repair = parsed_hdr;
        out = parsed;
        out_consumed = consumed;
        return Status::Ok;
    }
};

static_assert(std::is_trivially_copyable_v<StreamCompactFrame>,
              "StreamCompactFrame must remain trivially copyable");
static_assert(std::is_standard_layout_v<StreamCompactFrame>,
              "StreamCompactFrame must remain standard-layout");

// ============================================================================
// Opt-In Stateless Absolute Short Frame (F1: 2..9 B Source, 6..14 B Repair)
//   Extends the M2-Var tag space strictly with 0xC4..0xC9 (0xCA..0xFF reserved):
//     - Source (2/3/4/5/7/9 B, canonical minimal width, seq <= kStreamMaxSequence):
//         0xC4 + 1B LE seq (< 2^8),  0xC5 + 2B (< 2^16), 0xC6 + 3B (< 2^24),
//         0xC1 + 4B (< 2^32),        0xC2 + 6B (< 2^48), 0xC3 + 8B (<= kStreamMaxSequence)
//     - Short anchored GF16 repair (6/7/8 B for 1 <= W <= 256, win_start < 2^32):
//         tag:u8 (0xC7=2B, 0xC8=3B, 0xC9=4B LE win_start) | ws:LE[n] | meta:LE24
//         where meta = lm1:8 | (coord_low:15 << 8), bit 23 == 0 enforced.
//     - Canonical fallback to M2-Var (0x00..0xC0, 8..14 B) for W > 256, win_start >= 2^32,
//       GF32, or general 0xC0 escape (rejecting M2-Var when a 0xC7..0xC9 short form applies).
// ============================================================================

struct StreamShortFrame {
    enum class Kind : uint8_t {
        Source = 0u,
        Repair = 1u,
    };

    static constexpr size_t kMinBytes = 2u;
    static constexpr size_t kMinRepairBytes = 6u;
    static constexpr size_t kMaxBytes = 14u;
    static constexpr uint32_t kShortRepairMaxWindow = 256u;
    static constexpr uint64_t kShortRepairMaxWinStart = uint64_t{1u} << 32u;

    Kind kind = Kind::Source;
    uint64_t source_seq = 0u;
    RepairHeader repair{};

    [[nodiscard]] constexpr bool count_aliases_self(const size_t& count) const noexcept {
        const void* const cp = static_cast<const void*>(&count);
        return cp == static_cast<const void*>(this) ||
               cp == static_cast<const void*>(&kind) ||
               cp == static_cast<const void*>(&source_seq) ||
               repair.count_aliases_self(count);
    }

    // True iff `hdr` qualifies for the 0xC7..0xC9 short anchored GF16 repair encoding
    // (canonical anchored GF16, 1 <= win_len <= 256, win_start < 2^32).
    [[nodiscard]] static constexpr bool is_short_repair(const RepairHeader& hdr) noexcept {
        if (!hdr.is_canonical_anchored_repair()) {
            return false;
        }
        if ((hdr.flags & kRepairFlagParityGf32) != 0u) {
            return false;
        }
        const uint64_t win_len = hdr.win_end_exclusive - hdr.win_start;
        return win_len <= kShortRepairMaxWindow && hdr.win_start < kShortRepairMaxWinStart;
    }

    // Inspect wire prefix to determine exact total encoded frame size (2..14 B),
    // or 0 on null/empty/wrap, reserved tag (0xCA..0xFF), or 0xC0 with < 11 prefix bytes.
    [[nodiscard]] static constexpr size_t encoded_size_from_prefix(ConstByteSpan prefix) noexcept {
        if (prefix.data() == nullptr || prefix.empty()) {
            return 0u;
        }
        if (!std::is_constant_evaluated() && detail::stream_range_wraps(prefix.data(), prefix.size())) {
            return 0u;
        }
        const uint8_t tag = prefix[0];
        if (tag <= 0xC3u) {
            return StreamCompactFrame::encoded_size_from_prefix(prefix);
        }
        switch (tag) {
            case 0xC4u: return 2u;
            case 0xC5u: return 3u;
            case 0xC6u: return 4u;
            case 0xC7u: return 6u;
            case 0xC8u: return 7u;
            case 0xC9u: return 8u;
            default:    return 0u;
        }
    }

    // Canonical source frame size (2/3/4/5/7/9 B), or 0 if `seq > kStreamMaxSequence`.
    [[nodiscard]] static constexpr size_t source_serialized_size(uint64_t seq) noexcept {
        if (seq > kStreamMaxSequence) {
            return 0u;
        }
        if (seq < (uint64_t{1u} << 8u)) {
            return 2u;
        }
        if (seq < (uint64_t{1u} << 16u)) {
            return 3u;
        }
        if (seq < (uint64_t{1u} << 24u)) {
            return 4u;
        }
        if (seq < (uint64_t{1u} << 32u)) {
            return 5u;
        }
        if (seq < (uint64_t{1u} << 48u)) {
            return 7u;
        }
        return 9u;
    }

    // Canonical repair frame size (6/7/8 B short GF16, else 8..14 B M2-Var), or 0 if `!hdr.validate()`.
    [[nodiscard]] static constexpr size_t repair_serialized_size(const RepairHeader& hdr) noexcept {
        if (!hdr.validate()) {
            return 0u;
        }
        if (is_short_repair(hdr)) {
            if (hdr.win_start < (uint64_t{1u} << 16u)) {
                return 6u;
            }
            if (hdr.win_start < (uint64_t{1u} << 24u)) {
                return 7u;
            }
            return 8u;
        }
        return hdr.compact_serialized_size();
    }

    // Serialize a stateless canonical F1 source frame (0xC4..0xC6 / 0xC1..0xC3 + LE seq).
    // Mutates `out` and `out_written` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status serialize_source(uint64_t seq,
                                                           ByteSpan out,
                                                           size_t& out_written) noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kMinBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(&out_written, sizeof(size_t)) ||
                detail::stream_range_wraps(out.data(), out.size())) {
                return Status::InvalidSize;
            }
        }
        const size_t need = source_serialized_size(seq);
        if (need == 0u) {
            return Status::InvalidArgument;
        }
        if (out.size() < need) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges(
                out.data(), need, &out_written, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        uint8_t tag = 0xC3u;
        switch (need) {
            case 2u: tag = 0xC4u; break;
            case 3u: tag = 0xC5u; break;
            case 4u: tag = 0xC6u; break;
            case 5u: tag = 0xC1u; break;
            case 7u: tag = 0xC2u; break;
            default: tag = 0xC3u; break;
        }
        uint8_t* const dst = out.data();
        dst[0] = tag;
        const size_t seq_bytes = need - 1u;
        for (size_t i = 0u; i < seq_bytes; ++i) {
            dst[1u + i] = static_cast<uint8_t>((seq >> (i * 8u)) & 0xFFu);
        }
        out_written = need;
        return Status::Ok;
    }

    // Serialize a stateless canonical F1 repair frame (0xC7..0xC9 short GF16, else M2-Var fallback).
    // Drops `repair_seq` (decoded as 0u). Mutates `out` and `out_written` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status serialize_repair(const RepairHeader& hdr,
                                                           ByteSpan out,
                                                           size_t& out_written) noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kMinRepairBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(&hdr, sizeof(RepairHeader)) ||
                detail::stream_range_wraps(&out_written, sizeof(size_t)) ||
                detail::stream_range_wraps(out.data(), out.size())) {
                return Status::InvalidSize;
            }
        }
        const size_t need = repair_serialized_size(hdr);
        if (need == 0u) {
            return Status::InvalidArgument;
        }
        if (out.size() < need) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                &hdr, sizeof(RepairHeader), out.data(), need, &out_written, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (hdr.count_aliases_self(out_written)) {
            return Status::InvalidArgument;
        }
        if (!is_short_repair(hdr)) {
            return hdr.serialize_compact(out, out_written);
        }

        const uint64_t ws = hdr.win_start;
        const uint32_t lm1 = static_cast<uint32_t>((hdr.win_end_exclusive - ws) - 1u);
        const uint32_t coord_low = hdr.repair_coord & 0x7FFFu;
        const uint32_t meta = (lm1 & 0xFFu) | (coord_low << 8u);
        const size_t ws_bytes = need - 4u;  // 2, 3, or 4
        const uint8_t tag = (ws_bytes == 2u) ? 0xC7u : ((ws_bytes == 3u) ? 0xC8u : 0xC9u);

        uint8_t* const dst = out.data();
        dst[0] = tag;
        for (size_t i = 0u; i < ws_bytes; ++i) {
            dst[1u + i] = static_cast<uint8_t>((ws >> (i * 8u)) & 0xFFu);
        }
        dst[1u + ws_bytes + 0u] = static_cast<uint8_t>(meta & 0xFFu);
        dst[1u + ws_bytes + 1u] = static_cast<uint8_t>((meta >> 8u) & 0xFFu);
        dst[1u + ws_bytes + 2u] = static_cast<uint8_t>((meta >> 16u) & 0xFFu);
        out_written = need;
        return Status::Ok;
    }

    // Deserialize a stateless canonical F1 frame (source 0xC4..0xC6/0xC1..0xC3, short GF16 repair
    // 0xC7..0xC9, or M2-Var repair 0x00..0xC0). Enforces strict canonical minimal width (rejecting
    // M2-Var encodings whenever 0xC7..0xC9 applies), meta bit 23 == 0, `seq <= kStreamMaxSequence`,
    // and rejects reserved tags 0xCA..0xFF with Status::InvalidArgument.
    // Mutates `out` and `out_consumed` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status deserialize(ConstByteSpan in,
                                                      StreamShortFrame& out,
                                                      size_t& out_consumed) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.empty()) {
            return Status::InvalidSize;
        }
        const uint8_t* const src = in.data();
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(src, in.size()) ||
                detail::stream_range_wraps(&out, sizeof(StreamShortFrame)) ||
                detail::stream_range_wraps(&out_consumed, sizeof(size_t))) {
                return Status::InvalidSize;
            }
        }
        const uint8_t tag = src[0];
        if (tag == 0xC0u && in.size() < 11u) {
            return Status::InvalidSize;
        }
        const size_t total = encoded_size_from_prefix(in);
        if (total == 0u) {
            return Status::InvalidArgument;
        }
        if (in.size() < total) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                src, total, &out, sizeof(StreamShortFrame), &out_consumed, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (out.count_aliases_self(out_consumed)) {
            return Status::InvalidArgument;
        }

        auto get_le = [](const uint8_t* p, size_t n) noexcept -> uint64_t {
            uint64_t v = 0u;
            for (size_t i = 0u; i < n; ++i) {
                v |= static_cast<uint64_t>(p[i]) << (i * 8u);
            }
            return v;
        };

        // Source tags: 0xC4..0xC6 (1/2/3 B) and 0xC1..0xC3 (4/6/8 B)
        if (tag >= 0xC1u && tag <= 0xC6u) {
            const uint64_t seq = get_le(src + 1u, total - 1u);
            if ((tag == 0xC5u && seq < (uint64_t{1u} << 8u)) ||
                (tag == 0xC6u && seq < (uint64_t{1u} << 16u)) ||
                (tag == 0xC1u && seq < (uint64_t{1u} << 24u)) ||
                (tag == 0xC2u && seq < (uint64_t{1u} << 32u)) ||
                (tag == 0xC3u && seq < (uint64_t{1u} << 48u)) ||
                seq > kStreamMaxSequence) {
                return Status::InvalidArgument;
            }
            StreamShortFrame parsed{};
            parsed.kind = Kind::Source;
            parsed.source_seq = seq;
            parsed.repair = RepairHeader{};
            out = parsed;
            out_consumed = total;
            return Status::Ok;
        }

        // Short anchored GF16 repair tags: 0xC7 (2B ws), 0xC8 (3B ws), 0xC9 (4B ws)
        if (tag >= 0xC7u && tag <= 0xC9u) {
            const size_t ws_bytes = total - 4u;
            const uint64_t ws = get_le(src + 1u, ws_bytes);
            if ((tag == 0xC8u && ws < (uint64_t{1u} << 16u)) ||
                (tag == 0xC9u && ws < (uint64_t{1u} << 24u))) {
                return Status::InvalidArgument;
            }
            const uint32_t meta = static_cast<uint32_t>(get_le(src + 1u + ws_bytes, 3u));
            if ((meta & 0x800000u) != 0u) {
                return Status::InvalidArgument;
            }
            const uint64_t win_len = static_cast<uint64_t>(meta & 0xFFu) + 1u;
            const uint32_t coord_low = (meta >> 8u) & 0x7FFFu;
            RepairHeader parsed_hdr{};
            parsed_hdr.win_start = ws;
            parsed_hdr.win_end_exclusive = ws + win_len;
            parsed_hdr.repair_seq = 0u;
            parsed_hdr.repair_coord = kStreamGf16AnchorBit | coord_low;
            parsed_hdr.flags = 0u;
            parsed_hdr.reserved = 0u;
            if (!is_short_repair(parsed_hdr)) {
                return Status::InvalidArgument;
            }
            StreamShortFrame parsed{};
            parsed.kind = Kind::Repair;
            parsed.source_seq = 0u;
            parsed.repair = parsed_hdr;
            out = parsed;
            out_consumed = total;
            return Status::Ok;
        }

        // Fallback M2-Var repair (0x00..0xC0): reject if short GF16 form applies!
        RepairHeader parsed_hdr{};
        size_t consumed = 0u;
        const Status st = RepairHeader::deserialize_compact(in.first(total), parsed_hdr, consumed);
        if (st != Status::Ok) {
            return st;
        }
        if (is_short_repair(parsed_hdr)) {
            return Status::InvalidArgument;
        }
        StreamShortFrame parsed{};
        parsed.kind = Kind::Repair;
        parsed.source_seq = 0u;
        parsed.repair = parsed_hdr;
        out = parsed;
        out_consumed = consumed;
        return Status::Ok;
    }
};

static_assert(std::is_trivially_copyable_v<StreamShortFrame>,
              "StreamShortFrame must remain trivially copyable");
static_assert(std::is_standard_layout_v<StreamShortFrame>,
              "StreamShortFrame must remain standard-layout");

// ============================================================================
// Opt-In Transport-Authenticated Relative Multiplexed Frame (F2: b = 15)
//   Completes M2-R for SRTP / DTLS 1.3 / QUIC DATAGRAM transports supplying an
//   authenticated interval [min_seq, max_seq] with (max_seq - min_seq) < 32,768.
//   1-byte encoded_size_from_prefix() for ALL tags (big-endian bit packing):
//     - 0xxxxxxx (2 B Source)           : 0 | seq_low:15 (seq <= kStreamMaxSequence)
//     - 11xxxxxx (5 B Tiny GF16 Repair) : 11 | ws_low:15 | coord_low:15 | lm1:8   (1 <= W <= 256)
//     - 1000xxxx (6 B Full GF16 Repair) : 1000 | ws_low:15 | lm1:14 | coord_low:15 (257 <= W <= 16384)
//     - 1010xxxx (7 B Full GF32 Repair) : 1010 | ws_low:15 | lm1:14 | coord_low:23 (1 <= W <= 16384)
//     - 1001xxxx / 1011xxxx             : reserved / rejected (Status::InvalidArgument)
//
// SECURITY / ANTI-ALIASING WARNING:
//   Because 2^15 = 32,768 == kStreamSourceDomainSize, an unauthenticated >= 32,768-packet
//   outage aliases BOTH the low 15 sequence bits AND the V_15 source coordinate. Use F2 ONLY
//   when the enclosing AEAD transport authenticates [min_seq, max_seq] with span < 32,768;
//   for bare UDP / unauthenticated links / data diodes, ALWAYS use StreamShortFrame or M2-Var!
// ============================================================================

struct StreamRelativeFrame {
    enum class Kind : uint8_t {
        Source = 0u,
        Repair = 1u,
    };

    static constexpr size_t kMinBytes = 2u;
    static constexpr size_t kSourceBytes = 2u;
    static constexpr size_t kTinyRepairBytes = 5u;
    static constexpr size_t kFullGf16Bytes = 6u;
    static constexpr size_t kFullGf32Bytes = 7u;
    static constexpr size_t kMaxBytes = 7u;
    static constexpr uint32_t kTinyRepairMaxWindow = 256u;
    static constexpr uint64_t kMaxSpan = kStreamSourceDomainSize;  // 32,768 (exclusive)

    Kind kind = Kind::Source;
    uint64_t source_seq = 0u;
    RepairHeader repair{};

    [[nodiscard]] constexpr bool count_aliases_self(const size_t& count) const noexcept {
        const void* const cp = static_cast<const void*>(&count);
        return cp == static_cast<const void*>(this) ||
               cp == static_cast<const void*>(&kind) ||
               cp == static_cast<const void*>(&source_seq) ||
               repair.count_aliases_self(count);
    }

    // Inspect first wire byte to determine exact total encoded frame size (2/5/6/7 B),
    // or 0 on null/empty/wrap or reserved tag (1001xxxx / 1011xxxx). 1 byte suffices for ALL tags!
    [[nodiscard]] static constexpr size_t encoded_size_from_prefix(ConstByteSpan prefix) noexcept {
        if (prefix.data() == nullptr || prefix.empty()) {
            return 0u;
        }
        if (!std::is_constant_evaluated() && detail::stream_range_wraps(prefix.data(), prefix.size())) {
            return 0u;
        }
        const uint8_t tag = prefix[0];
        if ((tag & 0x80u) == 0u) {
            return kSourceBytes;
        }
        if ((tag & 0xC0u) == 0xC0u) {
            return kTinyRepairBytes;
        }
        const uint8_t top4 = static_cast<uint8_t>(tag & 0xF0u);
        if (top4 == 0x80u) {
            return kFullGf16Bytes;
        }
        if (top4 == 0xA0u) {
            return kFullGf32Bytes;
        }
        return 0u;  // 0x90..0x9F (1001xxxx) and 0xB0..0xBF (1011xxxx) reserved
    }

    // Source frame size: 2 B if `seq <= kStreamMaxSequence`, else 0.
    [[nodiscard]] static constexpr size_t source_serialized_size(uint64_t seq) noexcept {
        return (seq <= kStreamMaxSequence) ? kSourceBytes : 0u;
    }

    // Repair frame size: 5 B (GF16, 1..256), 6 B (GF16, 257..16384), 7 B (GF32, 1..16384),
    // or 0 if `!hdr.is_canonical_anchored_repair()`.
    [[nodiscard]] static constexpr size_t repair_serialized_size(const RepairHeader& hdr) noexcept {
        if (!hdr.is_canonical_anchored_repair()) {
            return 0u;
        }
        if ((hdr.flags & kRepairFlagParityGf32) != 0u) {
            return kFullGf32Bytes;
        }
        const uint64_t win_len = hdr.win_end_exclusive - hdr.win_start;
        return (win_len <= kTinyRepairMaxWindow) ? kTinyRepairBytes : kFullGf16Bytes;
    }

    // Serialize a 2-byte relative source frame (`0 | seq_low:15`, big-endian).
    // Validates `seq <= kStreamMaxSequence`. Mutates `out` and `out_written` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status serialize_source(uint64_t seq,
                                                           ByteSpan out,
                                                           size_t& out_written) noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kSourceBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(&out_written, sizeof(size_t)) ||
                detail::stream_range_wraps(out.data(), out.size())) {
                return Status::InvalidSize;
            }
        }
        if (seq > kStreamMaxSequence) {
            return Status::InvalidArgument;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges(
                out.data(), kSourceBytes, &out_written, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        const uint32_t seq15 = static_cast<uint32_t>(seq & kStreamSourceCoordMask);
        uint8_t* const dst = out.data();
        dst[0] = static_cast<uint8_t>((seq15 >> 8u) & 0x7Fu);
        dst[1] = static_cast<uint8_t>(seq15 & 0xFFu);
        out_written = kSourceBytes;
        return Status::Ok;
    }

    // Serialize a 5/6/7-byte canonical anchored relative repair frame (drops `repair_seq`).
    // Mutates `out` and `out_written` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status serialize_repair(const RepairHeader& hdr,
                                                           ByteSpan out,
                                                           size_t& out_written) noexcept {
        if (out.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (out.size() < kTinyRepairBytes) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(&hdr, sizeof(RepairHeader)) ||
                detail::stream_range_wraps(&out_written, sizeof(size_t)) ||
                detail::stream_range_wraps(out.data(), out.size())) {
                return Status::InvalidSize;
            }
        }
        const size_t need = repair_serialized_size(hdr);
        if (need == 0u) {
            return Status::InvalidArgument;
        }
        if (out.size() < need) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                &hdr, sizeof(RepairHeader), out.data(), need, &out_written, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (hdr.count_aliases_self(out_written)) {
            return Status::InvalidArgument;
        }

        const uint64_t ws15 = hdr.win_start & static_cast<uint64_t>(kStreamSourceCoordMask);
        const uint64_t lm1 = (hdr.win_end_exclusive - hdr.win_start) - 1u;
        uint8_t* const dst = out.data();

        if (need == kTinyRepairBytes) {
            const uint64_t coord15 = static_cast<uint64_t>(hdr.repair_coord & 0x7FFFu);
            const uint64_t v =
                (uint64_t{0x3u} << 38u) | (ws15 << 23u) | (coord15 << 8u) | (lm1 & 0xFFu);
            dst[0] = static_cast<uint8_t>((v >> 32u) & 0xFFu);
            dst[1] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
            dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            dst[3] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            dst[4] = static_cast<uint8_t>(v & 0xFFu);
        } else if (need == kFullGf16Bytes) {
            const uint64_t coord15 = static_cast<uint64_t>(hdr.repair_coord & 0x7FFFu);
            const uint64_t v =
                (uint64_t{0x8u} << 44u) | (ws15 << 29u) | ((lm1 & 0x3FFFu) << 15u) | coord15;
            dst[0] = static_cast<uint8_t>((v >> 40u) & 0xFFu);
            dst[1] = static_cast<uint8_t>((v >> 32u) & 0xFFu);
            dst[2] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
            dst[3] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            dst[4] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            dst[5] = static_cast<uint8_t>(v & 0xFFu);
        } else {
            const uint64_t coord23 = static_cast<uint64_t>(hdr.repair_coord & 0x7FFFFFu);
            const uint64_t v =
                (uint64_t{0xAu} << 52u) | (ws15 << 37u) | ((lm1 & 0x3FFFu) << 23u) | coord23;
            dst[0] = static_cast<uint8_t>((v >> 48u) & 0xFFu);
            dst[1] = static_cast<uint8_t>((v >> 40u) & 0xFFu);
            dst[2] = static_cast<uint8_t>((v >> 32u) & 0xFFu);
            dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
            dst[4] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            dst[5] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            dst[6] = static_cast<uint8_t>(v & 0xFFu);
        }
        out_written = need;
        return Status::Ok;
    }

    // Deserialize a 2/5/6/7-byte relative frame against a mandatory caller-supplied authenticated
    // interval `[min_seq, max_seq]` with `max_seq >= min_seq` and `(max_seq - min_seq) < 32,768`.
    // Enforces strict canonicality (rejecting 6 B full GF16 when win_len <= 256), rejects reserved
    // tags (1001xxxx / 1011xxxx), out-of-interval residues, source_seq > kStreamMaxSequence, and
    // 64-bit window overflow with Status::InvalidArgument.
    // Mutates `out` and `out_consumed` ONLY on Status::Ok.
    [[nodiscard]] static constexpr Status deserialize(ConstByteSpan in,
                                                      uint64_t min_seq,
                                                      uint64_t max_seq,
                                                      StreamRelativeFrame& out,
                                                      size_t& out_consumed) noexcept {
        if (in.data() == nullptr) {
            return Status::InvalidArgument;
        }
        if (in.empty()) {
            return Status::InvalidSize;
        }
        const uint8_t* const src = in.data();
        if (!std::is_constant_evaluated()) {
            if (detail::stream_range_wraps(src, in.size()) ||
                detail::stream_range_wraps(&out, sizeof(StreamRelativeFrame)) ||
                detail::stream_range_wraps(&out_consumed, sizeof(size_t))) {
                return Status::InvalidSize;
            }
        }
        const size_t total = encoded_size_from_prefix(in);
        if (total == 0u) {
            return Status::InvalidArgument;
        }
        if (in.size() < total) {
            return Status::InvalidSize;
        }
        if (!std::is_constant_evaluated()) {
            const Status ov = detail::stream_check_disjoint_ranges3(
                src, total, &out, sizeof(StreamRelativeFrame), &out_consumed, sizeof(size_t));
            if (ov != Status::Ok) {
                return ov;
            }
        }
        if (out.count_aliases_self(out_consumed)) {
            return Status::InvalidArgument;
        }
        if (max_seq < min_seq) {
            return Status::InvalidArgument;
        }
        const uint64_t span = max_seq - min_seq;
        if (span >= kMaxSpan) {
            return Status::InvalidArgument;
        }
        const uint32_t min_mod = static_cast<uint32_t>(min_seq & kStreamSourceCoordMask);

        if (total == kSourceBytes) {
            const uint32_t seq15 =
                (static_cast<uint32_t>(src[0] & 0x7Fu) << 8u) | static_cast<uint32_t>(src[1]);
            const uint32_t delta = (seq15 - min_mod) & kStreamSourceCoordMask;
            if (static_cast<uint64_t>(delta) > span) {
                return Status::InvalidArgument;
            }
            const uint64_t full_seq = min_seq + static_cast<uint64_t>(delta);
            if (full_seq > kStreamMaxSequence) {
                return Status::InvalidArgument;
            }
            StreamRelativeFrame parsed{};
            parsed.kind = Kind::Source;
            parsed.source_seq = full_seq;
            parsed.repair = RepairHeader{};
            out = parsed;
            out_consumed = kSourceBytes;
            return Status::Ok;
        }

        uint32_t ws15 = 0u;
        uint32_t lm1 = 0u;
        uint32_t coord_low = 0u;
        bool is_gf32 = false;

        if (total == kTinyRepairBytes) {
            const uint64_t v = (static_cast<uint64_t>(src[0]) << 32u) |
                               (static_cast<uint64_t>(src[1]) << 24u) |
                               (static_cast<uint64_t>(src[2]) << 16u) |
                               (static_cast<uint64_t>(src[3]) << 8u) |
                               static_cast<uint64_t>(src[4]);
            ws15 = static_cast<uint32_t>((v >> 23u) & 0x7FFFu);
            coord_low = static_cast<uint32_t>((v >> 8u) & 0x7FFFu);
            lm1 = static_cast<uint32_t>(v & 0xFFu);
        } else if (total == kFullGf16Bytes) {
            const uint64_t v = (static_cast<uint64_t>(src[0]) << 40u) |
                               (static_cast<uint64_t>(src[1]) << 32u) |
                               (static_cast<uint64_t>(src[2]) << 24u) |
                               (static_cast<uint64_t>(src[3]) << 16u) |
                               (static_cast<uint64_t>(src[4]) << 8u) |
                               static_cast<uint64_t>(src[5]);
            ws15 = static_cast<uint32_t>((v >> 29u) & 0x7FFFu);
            lm1 = static_cast<uint32_t>((v >> 15u) & 0x3FFFu);
            coord_low = static_cast<uint32_t>(v & 0x7FFFu);
            if (static_cast<uint64_t>(lm1) + 1u <= kTinyRepairMaxWindow) {
                return Status::InvalidArgument;
            }
        } else {
            is_gf32 = true;
            const uint64_t v = (static_cast<uint64_t>(src[0]) << 48u) |
                               (static_cast<uint64_t>(src[1]) << 40u) |
                               (static_cast<uint64_t>(src[2]) << 32u) |
                               (static_cast<uint64_t>(src[3]) << 24u) |
                               (static_cast<uint64_t>(src[4]) << 16u) |
                               (static_cast<uint64_t>(src[5]) << 8u) |
                               static_cast<uint64_t>(src[6]);
            ws15 = static_cast<uint32_t>((v >> 37u) & 0x7FFFu);
            lm1 = static_cast<uint32_t>((v >> 23u) & 0x3FFFu);
            coord_low = static_cast<uint32_t>(v & 0x7FFFFFu);
        }

        const uint32_t delta = (ws15 - min_mod) & kStreamSourceCoordMask;
        if (static_cast<uint64_t>(delta) > span) {
            return Status::InvalidArgument;
        }
        const uint64_t ws = min_seq + static_cast<uint64_t>(delta);
        const uint64_t win_len = static_cast<uint64_t>(lm1) + 1u;
        if (ws > std::numeric_limits<uint64_t>::max() - win_len) {
            return Status::InvalidArgument;
        }

        RepairHeader parsed_hdr{};
        parsed_hdr.win_start = ws;
        parsed_hdr.win_end_exclusive = ws + win_len;
        parsed_hdr.repair_seq = 0u;
        parsed_hdr.repair_coord =
            (is_gf32 ? kStreamGf32AnchorBit : kStreamGf16AnchorBit) | coord_low;
        parsed_hdr.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
        parsed_hdr.reserved = 0u;
        if (!parsed_hdr.is_canonical_anchored_repair()) {
            return Status::InvalidArgument;
        }
        StreamRelativeFrame parsed{};
        parsed.kind = Kind::Repair;
        parsed.source_seq = 0u;
        parsed.repair = parsed_hdr;
        out = parsed;
        out_consumed = total;
        return Status::Ok;
    }
};

static_assert(std::is_trivially_copyable_v<StreamRelativeFrame>,
              "StreamRelativeFrame must remain trivially copyable");
static_assert(std::is_standard_layout_v<StreamRelativeFrame>,
              "StreamRelativeFrame must remain standard-layout");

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

namespace detail {

// Overflow-safe 32-bit batch chunk stepper: advances in 64-bit space by actual `take`
// so `count` near `UINT32_MAX` (e.g. `0xFFFFFF01u..0xFFFFFFFFu`) never wraps around.
[[nodiscard]] constexpr bool next_repair_batch_chunk(uint64_t& cursor,
                                                     uint32_t count,
                                                     uint32_t chunk_cap,
                                                     uint32_t& out_base,
                                                     uint32_t& out_take) noexcept {
    if (chunk_cap == 0u || cursor >= static_cast<uint64_t>(count)) {
        out_base = 0u;
        out_take = 0u;
        return false;
    }
    const uint32_t base = static_cast<uint32_t>(cursor);
    const uint32_t rem = count - base;
    const uint32_t take = (rem < chunk_cap) ? rem : chunk_cap;
    out_base = base;
    out_take = take;
    cursor += static_cast<uint64_t>(take);
    return true;
}

} // namespace detail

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

    // Non-mutating preflight of encoder readiness and UINT64_MAX sequence headroom for `count` repairs.
    [[nodiscard]] Status preflight_emit_repair_batch_count(uint32_t count) const noexcept;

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

    // Toggle strict algebraic wire-consistency verification across redundant all-known repairs,
    // retained duplicate sources, duplicate active repairs, and overdetermined equations.
    // Default is `false` (trust transport). Enabling mid-stream is prospective only (it does not
    // retroactively authenticate previously accepted packets). Odd-S zero-padding, empty-window
    // zero payload, and header/bounds checks remain always fail-closed. Safe to toggle mid-stream
    // outside an active `on_recover` callback; returns `Status::InvalidArgument` if uninitialized
    // or invoked re-entrantly inside `on_recover`.
    [[nodiscard]] Status set_verify_wire_consistency(bool enable) noexcept;
    [[nodiscard]] bool verify_wire_consistency() const noexcept {
        return config().verify_wire_consistency;
    }

    // Ingest a received systematic source packet `seq` (`cfg.packet_bytes` bytes).
    // Immediately cancels `D[seq]` from any active unresolved repair equations covering
    // `seq` and cascades Stage 3 peeling/solving. For duplicate arrivals of a retained
    // sequence: when `verify_wire_consistency == false` (default trust-transport mode),
    // returns Status::Ok in O(1) while leaving retained bytes untouched; when
    // `verify_wire_consistency == true`, verifies payload equality (returning Status::Ok on
    // exact match or Status::InvalidArgument without mutating state on mismatch). Arrivals
    // for already-evicted sequences below the retention window return Status::Ok cleanly
    // without perturbing state.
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

    // Non-mutating upfront repair header validation matching add_repair_batch() preflight 1:1.
    [[nodiscard]] Status validate_repair_batch_header(const RepairHeader& hdr,
                                                      size_t repair_bytes) const noexcept;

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
