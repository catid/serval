#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Frozen C++20 codec adapter contract for Serval real-UDP simulation apps:
//   - Mode 2 (Causal Stream):   serval, siamese, ccat (CauchyCaterpillar)
//
// Strict fairness & anti-strawman invariants:
//   1. Every wire datagram carries honest, real framing bytes (no side-channel metadata
//      passed magically from encoder to decoder).
//   2. Serval Mode 2 defaults to real `serval::StreamCompactFrame` (`compact` M2-Var, 0 extra
//      mux bytes) and also supports real `serval::StreamShortFrame` (`short` M2-Short / F1:
//      2..9 B minimal source header + 6..8 B short anchored GF16 repair for W <= 256 and
//      win_start < 2^32 with canonical M2-Var fallback, 100% stateless over bare UDP). Opt-in
//      `relative` (M2-R, span < 262,144) and `relative_f2` (F2 `StreamRelativeFrame`, 2 B src /
//      5..7 B rep, span < 32,768) fail closed unless the caller supplies an explicit
//      transport-authenticated `RelativeAnchor` interval `[min_win_start, max_win_start]`
//      (matching `code_math.md` security invariant).
//   3. Protocol limits (Siamese W <= 15,872 & 22-bit seq < 2^22, CCat W <= 192,
//      IPv4 UDP <= 65,507 B) return structured `CodecStatus` codes instead of crashing or
//      silently clamping.
//   4. All `*_cpu_us` timing fields measure single-threaded thread CPU microseconds via POSIX
//      `CLOCK_THREAD_CPUTIME_ID` covering complete public operations (including duplicate
//      returns and first output materialization). Wall-clock elapsed metrics use
//      `std::chrono::steady_clock`.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace serval_sim {

// IPv4 UDP maximum single-datagram payload (65,535 - 20 IPv4 - 8 UDP).
inline constexpr uint32_t kMaxUdpPayloadBytes = 65507u;

// Serval M2-R (relative framing) strict transport anchor bound: (max - min) < 2^18.
inline constexpr uint64_t kMode2RelativeMaxSpan = uint64_t{1u} << 18u;

// Serval F2 (`StreamRelativeFrame`) strict transport anchor bound: (max - min) < 2^15.
inline constexpr uint64_t kMode2RelativeF2MaxSpan = uint64_t{1u} << 15u;

// ============================================================================
// Common Codec Status Codes & Machine-Readable JSON Tags
// ============================================================================

enum class CodecStatus : uint8_t {
    Ok = 0,
    NeedMore,              // Decoder requires more packets to solve / recover
    DuplicatePacket,       // Duplicate packet ignored idempotently
    StaleBlock,            // Validly framed packet belongs to another session/stream (ignored)
    UnsupportedCodec,      // Codec was not built/available in this binary
    UnsupportedK,          // Reserved status code
    UnsupportedS,          // Packet size S outside codec or IPv4 UDP datagram limits
    UnsupportedW,          // Sliding window W outside codec protocol limits
    UnsupportedHorizon,    // Sequence/packet ID exceeds codec protocol horizon
    UnsupportedFraming,    // Framing/policy/field unsupported by this codec or config
    MissingRelativeAnchor, // Mode2Framing::Relative / RelativeF2 decode without authenticated RelativeAnchor
    InvalidArgument,       // Invalid argument or malformed wire datagram
    InternalError,         // Underlying codec library returned unexpected failure
};

[[nodiscard]] inline constexpr const char* codec_status_name(CodecStatus st) noexcept {
    switch (st) {
        case CodecStatus::Ok:                    return "Ok";
        case CodecStatus::NeedMore:              return "NeedMore";
        case CodecStatus::DuplicatePacket:       return "DuplicatePacket";
        case CodecStatus::StaleBlock:            return "StaleBlock";
        case CodecStatus::UnsupportedCodec:      return "UnsupportedCodec";
        case CodecStatus::UnsupportedK:          return "UnsupportedK";
        case CodecStatus::UnsupportedS:          return "UnsupportedS";
        case CodecStatus::UnsupportedW:          return "UnsupportedW";
        case CodecStatus::UnsupportedHorizon:    return "UnsupportedHorizon";
        case CodecStatus::UnsupportedFraming:    return "UnsupportedFraming";
        case CodecStatus::MissingRelativeAnchor: return "MissingRelativeAnchor";
        case CodecStatus::InvalidArgument:       return "InvalidArgument";
        case CodecStatus::InternalError:         return "InternalError";
    }
    return "Unknown";
}

[[nodiscard]] inline constexpr const char* codec_status_tag(CodecStatus st) noexcept {
    switch (st) {
        case CodecStatus::Ok:                    return "ok";
        case CodecStatus::NeedMore:              return "need_more";
        case CodecStatus::DuplicatePacket:       return "duplicate_packet";
        case CodecStatus::StaleBlock:            return "stale_block";
        case CodecStatus::UnsupportedCodec:      return "unsupported_codec";
        case CodecStatus::UnsupportedK:          return "unsupported_k";
        case CodecStatus::UnsupportedS:          return "unsupported_s";
        case CodecStatus::UnsupportedW:          return "unsupported_w";
        case CodecStatus::UnsupportedHorizon:    return "unsupported_horizon";
        case CodecStatus::UnsupportedFraming:    return "unsupported_framing";
        case CodecStatus::MissingRelativeAnchor: return "missing_relative_anchor";
        case CodecStatus::InvalidArgument:       return "invalid_argument";
        case CodecStatus::InternalError:         return "internal_error";
    }
    return "unknown";
}

// ============================================================================
// Mode 2 (Causal Sliding-Window Streaming) Interface: serval, siamese, ccat
// ============================================================================

enum class Mode2CodecId : uint8_t {
    Serval = 0,
    Siamese,
    CCat,
};

enum class Mode2Framing : uint8_t {
    Compact = 0,  // Serval M2-Var StreamCompactFrame (default); native minimal framing for Siamese/CCat
    Short,        // Serval only: stateless bare-UDP F1 StreamShortFrame (2..9 B source, 6..8 B short
                  // anchored GF16 repair for W <= 256 & win_start < 2^32, canonical M2-Var fallback)
    Legacy32,     // Serval only: 1 B mux + 32 B RepairHeader / 8 B source seq
    Relative,     // Serval only: opt-in transport-anchored M2-R (5/9 B src, 7 B GF16 / 8 B GF32 rep incl. mux);
                  // requires caller-supplied authenticated RelativeAnchor with span < 262,144
    RelativeF2,   // Serval only: opt-in transport-anchored F2 StreamRelativeFrame (2 B src, 5 B GF16 W<=256 /
                  // 6 B GF16 / 7 B GF32 rep, 0 extra mux); requires authenticated RelativeAnchor with span < 32,768
};

enum class Mode2Field : uint8_t {
    GF16 = 0,     // Serval GF16 (default); ignored/native GF(2^8) for Siamese/CCat
    GF32,         // Serval only: GF32 parity cosets
};

// Transport-authenticated window-start interval required for Mode2Framing::Relative (M2-R) and
// Mode2Framing::RelativeF2 (F2 StreamRelativeFrame).
// SECURITY CONTRACT (`code_math.md`): Callers MUST derive `[min_win_start, max_win_start]`
// strictly from an enclosing authenticated transport sequence/epoch bound (e.g. QUIC/SRTP/DTLS
// AEAD packet number), NEVER guessed from unauthenticated bare-UDP receiver history.
// Must satisfy: max_win_start >= min_win_start && (max_win_start - min_win_start) < span_limit
// (262,144 for Relative M2-R; 32,768 for RelativeF2).
struct RelativeAnchor {
    uint64_t min_win_start = 0u;
    uint64_t max_win_start = 0u;
};

struct Mode2Config {
    Mode2CodecId codec = Mode2CodecId::Serval;
    Mode2Framing framing = Mode2Framing::Compact;
    Mode2Field field = Mode2Field::GF16;
    uint32_t window_packets = 128u;      // W: Serval [16, 16384], Siamese [1, 15872], CCat [1, 192]
    uint32_t packet_bytes = 1408u;       // S >= 1 (must fit in IPv4 UDP <= 65,507 B with header)
    uint32_t key_seed = 0u;              // Serval keyed parity coset seed
    uint32_t ccat_window_msec = 60000u;  // CCat virtual-clock window in [10, 2,000,000] ms
};

struct Mode2WirePacket {
    bool is_repair = false;
    uint64_t source_seq = 0u;            // Valid when !is_repair
    uint64_t repair_win_start = 0u;      // Valid when is_repair (encoder-side diagnostics only)
    uint64_t repair_win_end_excl = 0u;   // Valid when is_repair
    uint32_t header_bytes = 0u;          // Exact codec framing header/footer overhead bytes
    uint32_t payload_wire_bytes = 0u;    // Exact encoded payload bytes
    double encode_cpu_us = 0.0;          // CPU time spent inside emit_source / emit_repair
    std::vector<uint8_t> datagram;       // Exact UDP wire payload sent over UdpChannel
};

struct Mode2RecoveredPacket {
    uint64_t seq = 0u;
    std::vector<uint8_t> payload;        // Exact `packet_bytes` bytes
};

struct Mode2FeedResult {
    CodecStatus status = CodecStatus::Ok;
    bool is_repair = false;
    bool duplicate = false;
    uint64_t source_seq = 0u;            // Valid when !is_repair
    std::vector<uint8_t> source_payload; // Exact `packet_bytes` bytes when !is_repair
    uint64_t repair_win_start = 0u;      // Valid when is_repair (decoded from wire header where present)
    uint64_t repair_win_end_excl = 0u;   // Valid when is_repair
    uint32_t header_bytes = 0u;
    uint32_t payload_wire_bytes = 0u;
    double decode_cpu_us = 0.0;          // CPU time spent inside feed_datagram
    std::vector<Mode2RecoveredPacket> recovered; // Newly recovered lost source packets
};

struct Mode2DecoderMetrics {
    std::string codec_name;
    std::string variant_name;
    uint64_t source_received = 0u;
    uint64_t repairs_received = 0u;
    uint64_t packets_recovered = 0u;
    uint64_t stage3_dense_solves = 0u;
    uint64_t stage3_staircase_pivots = 0u;
    uint64_t singular_holds = 0u;
    uint64_t workspace_bytes = 0u;
    bool workspace_bytes_exact = false;
};

class IMode2Encoder {
public:
    virtual ~IMode2Encoder() = default;

    // Optional deterministic virtual clock injection for time-windowed codecs (CCat).
    // Call before emit_source()/emit_repair() with the simulated paced departure timestamp (us)
    // so accelerated and realtime runs select identical repair windows. When unset, CCat falls
    // back to wall-clock time.
    virtual void set_virtual_time_us(uint64_t /*now_us*/) noexcept {}

    // Exact wire datagram length of source packet `seq` (before any outer transport envelope),
    // enabling callers to query token-bucket paced departure times prior to emit_source().
    [[nodiscard]] virtual size_t source_datagram_bytes(uint64_t /*seq*/) const noexcept { return 0u; }

    // Ingest monotonic source packet `seq` (starting at 0, incrementing by 1) and produce
    // its exact framed UDP datagram in `out`.
    [[nodiscard]] virtual CodecStatus emit_source(uint64_t seq,
                                                  const uint8_t* payload,
                                                  size_t payload_bytes,
                                                  Mode2WirePacket& out,
                                                  std::string* err = nullptr) = 0;

    // Emit one causal repair packet covering the active sliding window and produce its exact
    // framed UDP datagram in `out`. Returns NeedMore with empty datagram if window is empty.
    [[nodiscard]] virtual CodecStatus emit_repair(Mode2WirePacket& out,
                                                  std::string* err = nullptr) = 0;

    // Optionally retire packets `< new_win_start` (e.g. on receiver ACK).
    // No-op when supports_window_advance() is false (fixed-window CCat).
    [[nodiscard]] virtual CodecStatus advance_window(uint64_t new_win_start,
                                                     std::string* err = nullptr) = 0;

    [[nodiscard]] virtual bool supports_window_advance() const noexcept { return true; }
    [[nodiscard]] virtual uint64_t workspace_bytes() const noexcept = 0;
    [[nodiscard]] virtual bool workspace_bytes_exact() const noexcept { return false; }
    [[nodiscard]] virtual const Mode2Config& config() const noexcept = 0;
    [[nodiscard]] virtual std::string variant_name() const = 0;
};

class IMode2Decoder {
public:
    virtual ~IMode2Decoder() = default;

    // Parse and ingest one exact UDP datagram.
    // Any newly recovered erased source packets are populated in `out.recovered` across all
    // non-fatal statuses (Ok, NeedMore, DuplicatePacket).
    // For `Mode2Framing::Relative` (M2-R) and `Mode2Framing::RelativeF2` (F2), `relative_anchor`
    // is validated on entry BEFORE tag dispatch: returns `MissingRelativeAnchor` if null or
    // `(max - min) >= 262,144` (Relative) / `>= 32,768` (RelativeF2), and `InvalidArgument` if `max < min`.
    [[nodiscard]] virtual CodecStatus feed_datagram(const uint8_t* datagram,
                                                    size_t datagram_bytes,
                                                    Mode2FeedResult& out,
                                                    const RelativeAnchor* relative_anchor = nullptr,
                                                    std::string* err = nullptr) = 0;

    [[nodiscard]] virtual Mode2DecoderMetrics metrics() const = 0;
    [[nodiscard]] virtual uint64_t workspace_bytes() const noexcept = 0;
    [[nodiscard]] virtual bool workspace_bytes_exact() const noexcept { return false; }
    [[nodiscard]] virtual const Mode2Config& config() const noexcept = 0;
};

[[nodiscard]] bool parse_mode2_codec(std::string_view s, Mode2CodecId& out) noexcept;
[[nodiscard]] const char* mode2_codec_name(Mode2CodecId id) noexcept;
[[nodiscard]] bool mode2_codec_available(Mode2CodecId id) noexcept;

[[nodiscard]] bool parse_mode2_framing(std::string_view s, Mode2Framing& out) noexcept;
[[nodiscard]] const char* mode2_framing_name(Mode2Framing f) noexcept;

[[nodiscard]] bool parse_mode2_field(std::string_view s, Mode2Field& out) noexcept;
[[nodiscard]] const char* mode2_field_name(Mode2Field f) noexcept;

// Non-mutating source-datagram inspection for MAC-verified datagrams rejected by a transport
// anti-replay window (preserves honest raw-arrival baseline across all Mode 2 codecs & framings).
// Returns true iff `datagram` is a valid source datagram with exact payload length `cfg.packet_bytes`.
[[nodiscard]] bool peek_mode2_source_datagram(const Mode2Config& cfg,
                                              const uint8_t* datagram,
                                              size_t datagram_bytes,
                                              const RelativeAnchor* relative_anchor,
                                              uint64_t& source_seq_out,
                                              const uint8_t*& payload_out) noexcept;

[[nodiscard]] CodecStatus validate_mode2_config(const Mode2Config& cfg,
                                                std::string* err = nullptr);

[[nodiscard]] CodecStatus create_mode2_encoder(const Mode2Config& cfg,
                                               std::unique_ptr<IMode2Encoder>& out,
                                               std::string* err = nullptr);

[[nodiscard]] CodecStatus create_mode2_decoder(const Mode2Config& cfg,
                                               std::unique_ptr<IMode2Decoder>& out,
                                               std::string* err = nullptr);

}  // namespace serval_sim
