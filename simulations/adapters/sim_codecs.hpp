#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Frozen C++20 codec adapter contract for Serval real-UDP simulation apps:
//   - Mode 1 (Block Fountain):  serval, wirehair (V1), wirehair_v2, raptorq
//   - Mode 2 (Causal Stream):   serval, siamese, ccat (CauchyCaterpillar)
//
// Strict fairness & anti-strawman invariants:
//   1. Every wire datagram carries honest, real framing bytes (no side-channel metadata
//      passed magically from encoder to decoder; WirehairV2's mandatory 32-byte canonical
//      WirehairV2Profile is explicitly accounted as `session_descriptor_bytes`).
//   2. Serval Mode 1 uses real `serval::FountainPacketHeader` (`legacy16`, `compact` M1-Var,
//      `session4`, `session6`, `session8`) and exposes exact Tier 2/3 `align_up(S, 4)` repair
//      payload wire bytes.
//   3. Serval Mode 2 defaults to real `serval::StreamCompactFrame` (`compact` M2-Var, 0 extra
//      mux bytes) and also supports real `serval::StreamShortFrame` (`short` M2-Short / F1:
//      2..9 B minimal source header + 6..8 B short anchored GF16 repair for W <= 256 and
//      win_start < 2^32 with canonical M2-Var fallback, 100% stateless over bare UDP). Opt-in
//      `relative` (M2-R, span < 262,144) and `relative_f2` (F2 `StreamRelativeFrame`, 2 B src /
//      5..7 B rep, span < 32,768) fail closed unless the caller supplies an explicit
//      transport-authenticated `RelativeAnchor` interval `[min_win_start, max_win_start]`
//      (matching `code_math.md` security invariant).
//   4. Protocol limits (Wirehair K in [2, 64000], RaptorQ K in [1, 56403], 8-bit SBN <= 255,
//      and 24-bit ESI horizon <= 16,777,215, Siamese W <= 15,872 & 22-bit seq < 2^22,
//      CCat W <= 192, IPv4 UDP <= 65,507 B) return structured `CodecStatus` codes instead of
//      crashing or silently clamping.
//   5. All `*_cpu_us`, `solve_us`, `reset_block_us`, and `plan_setup_us` timing fields measure
//      single-threaded thread CPU microseconds via POSIX `CLOCK_THREAD_CPUTIME_ID` covering
//      complete public operations (including reset bookkeeping, duplicate returns, and first
//      output materialization). Wall-clock elapsed metrics use `std::chrono::steady_clock`.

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
    StaleBlock,            // Validly framed Mode 1 packet belongs to another block/K/S (ignored)
    UnsupportedCodec,      // Codec was not built/available in this binary
    UnsupportedK,          // Block size K outside codec protocol limits
    UnsupportedS,          // Packet size S outside codec or IPv4 UDP datagram limits
    UnsupportedW,          // Sliding window W outside codec protocol limits
    UnsupportedHorizon,    // Packet/repair ID exceeds codec protocol horizon (e.g. RaptorQ 2^24)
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
// Mode 1 (Block Fountain) Interface: serval, wirehair, wirehair_v2, raptorq
// ============================================================================

enum class Mode1CodecId : uint8_t {
    Serval = 0,
    Wirehair,
    WirehairV2,
    RaptorQ,
};

enum class Mode1Framing : uint8_t {
    Legacy16 = 0, // 16 B fixed self-describing header (block_id, packet_id, k, payload_bytes)
    Compact,      // 4..16 B canonical M1-Var self-describing header (default)
    Session4,     // 4 B session header (packet_id only; requires block_id == 0)
    Session6,     // 6 B session header (uint16 block_id + uint32 packet_id)
    Session8,     // 8 B session header (uint32 block_id + uint32 packet_id)
};

enum class Mode1Policy : uint8_t {
    Full = 0,     // Serval FountainCachePolicy::Full (~3.01x RAM, default)
    NoDfs,        // Serval FountainCachePolicy::NoDfs (~2.01x RAM)
    Minimal,      // Serval FountainCachePolicy::Minimal (~1.004x RAM)
};

struct Mode1Config {
    Mode1CodecId codec = Mode1CodecId::Serval;
    Mode1Framing framing = Mode1Framing::Compact;
    Mode1Policy policy = Mode1Policy::Full;
    uint32_t k = 1024u;
    uint32_t packet_bytes = 1408u;
    uint32_t max_threads = 1u;  // 0 normalizes to 1 (single-threaded deterministic simulation runs)
    bool incremental_epoch_rebase = false;  // Wave D F3-Alt opt-in (Serval Mode 1 encoder only)
};

struct Mode1WirePacket {
    uint32_t block_id = 0u;
    uint32_t packet_id = 0u;
    bool is_repair = false;
    uint32_t header_bytes = 0u;
    uint32_t payload_wire_bytes = 0u;
    double emit_cpu_us = 0.0;      // CPU time spent inside emit_packet()
    std::vector<uint8_t> datagram; // Exact UDP wire payload: header || encoded_payload
};

// Non-mutating wire header preview for shared-socket cross-block routing & stale-packet filtering.
struct Mode1HeaderPreview {
    uint32_t block_id = 0u;
    uint32_t packet_id = 0u;
    uint32_t k = 0u;
    uint32_t payload_bytes = 0u;
    uint32_t header_bytes = 0u;
};

struct Mode1FeedResult {
    CodecStatus status = CodecStatus::Ok;
    uint32_t block_id = 0u;
    uint32_t packet_id = 0u;
    bool is_repair = false;
    bool accepted = false;
    bool ready_to_recover = false;
    uint32_t header_bytes = 0u;
    uint32_t payload_wire_bytes = 0u;
};

// Wave D 7.4a: deterministic (K+1)-th packet barycentric syndrome verification result.
struct Mode1VerifyExtraResult {
    CodecStatus status = CodecStatus::Ok;
    uint32_t block_id = 0u;
    uint32_t packet_id = 0u;
    uint32_t header_bytes = 0u;
    uint32_t payload_wire_bytes = 0u;
    bool syndrome_evaluated = false;  // True iff native verify_extra_packet() evaluated the algebraic syndrome
    bool consistent = false;
    double verify_cpu_us = 0.0;       // Complete public verify_extra_datagram() thread-CPU time (us)
};

struct Mode1DecodeMetrics {
    std::string codec_name;
    std::string variant_name;
    std::string active_regime;
    uint32_t active_tier = 0u;
    uint32_t unique_packets_received = 0u;
    uint32_t extra_packets_above_k = 0u;
    uint32_t decode_attempts = 0u;
    double reset_block_us = 0.0;      // Elapsed us inside reset_block() (incl. hash/state reset)
    double solve_us = 0.0;            // Elapsed us inside solve + first recovery phase
    double total_decode_cpu_us = 0.0; // Total elapsed us across reset_block + all feed_datagram + first recover_block
    uint64_t decoder_workspace_bytes = 0u;
    bool workspace_bytes_exact = false;     // True iff decoder_workspace_bytes is an exact native measurement
    uint32_t session_descriptor_bytes = 0u; // 32 B for WirehairV2 canonical profile, 0 for others
};

class IMode1Encoder {
public:
    virtual ~IMode1Encoder() = default;

    // Prepare encoder for `block_id` over `k * packet_bytes` contiguous source bytes.
    // The adapter copies or retains its own source buffer, so `block_data` need not outlive the call.
    [[nodiscard]] virtual CodecStatus prepare_block(uint32_t block_id,
                                                    const uint8_t* block_data,
                                                    size_t block_bytes,
                                                    std::string* err = nullptr) = 0;

    // Emit one framed UDP wire datagram for `packet_id` (< K: source; >= K: repair).
    // Returns CodecStatus::UnsupportedHorizon if `packet_id > max_packet_id()`.
    [[nodiscard]] virtual CodecStatus emit_packet(uint32_t packet_id,
                                                  Mode1WirePacket& out,
                                                  std::string* err = nullptr) = 0;

    // Out-of-band per-block session descriptor required by decoder (32 B canonical
    // WirehairV2Profile for wirehair_v2; empty for serval, wirehair, raptorq).
    [[nodiscard]] virtual const std::vector<uint8_t>& block_session_metadata() const noexcept = 0;

    // Maximum valid `packet_id` supported for this configured K.
    [[nodiscard]] virtual uint32_t max_packet_id() const noexcept = 0;

    // One-time plan generation elapsed microseconds (e.g. RaptorQ SourceBlockEncodingPlan; 0 for others).
    [[nodiscard]] virtual double plan_setup_us() const noexcept { return 0.0; }

    // Total reserved workspace arena bytes (exact sum of persistent + scratch arena capacities
    // for Serval; 0 with workspace_bytes_exact()==false when competitor allocators are opaque).
    [[nodiscard]] virtual uint64_t workspace_bytes() const noexcept = 0;
    [[nodiscard]] virtual bool workspace_bytes_exact() const noexcept { return false; }

    [[nodiscard]] virtual const Mode1Config& config() const noexcept = 0;
    [[nodiscard]] virtual std::string variant_name() const = 0;
};

class IMode1Decoder {
public:
    virtual ~IMode1Decoder() = default;

    // Reset decoder for `block_id`, passing `encoder->block_session_metadata()` when non-empty.
    [[nodiscard]] virtual CodecStatus reset_block(uint32_t block_id,
                                                  const uint8_t* session_metadata = nullptr,
                                                  size_t session_metadata_bytes = 0u,
                                                  std::string* err = nullptr) = 0;

    // Deserialize and ingest one exact UDP datagram.
    // Returns Ok (packet ingested or ready), NeedMore (not yet solved), DuplicatePacket,
    // or a structured error (InvalidArgument / UnsupportedHorizon / InternalError).
    // Sets `out.ready_to_recover = true` as soon as `recover_block()` can reconstruct the block.
    [[nodiscard]] virtual CodecStatus feed_datagram(const uint8_t* datagram,
                                                    size_t datagram_bytes,
                                                    Mode1FeedResult& out,
                                                    std::string* err = nullptr) = 0;

    // Reconstruct exact `k * packet_bytes` source bytes into `out_block`.
    [[nodiscard]] virtual CodecStatus recover_block(uint8_t* out_block,
                                                    size_t out_block_bytes,
                                                    std::string* err = nullptr) = 0;

    // Opt-in Wave D 7.4a K+1 deterministic barycentric syndrome check on a real UDP datagram.
    // Returns Ok (out.consistent == true), InvalidArgument (out.consistent == false when wire
    // corruption is caught; or malformed wire datagram), DuplicatePacket (packet_id already in
    // canonical K resident packets), StaleBlock, NeedMore, UnsupportedHorizon, or
    // UnsupportedFraming (for codecs without 7.4a support).
    [[nodiscard]] virtual CodecStatus verify_extra_datagram(const uint8_t* datagram,
                                                            size_t datagram_bytes,
                                                            Mode1VerifyExtraResult& out,
                                                            std::string* err = nullptr) {
        (void)datagram;
        (void)datagram_bytes;
        out = {};
        out.status = CodecStatus::UnsupportedFraming;
        if (err) {
            *err = "verify_extra_datagram (Wave D 7.4a) is only supported by serval";
        }
        return out.status;
    }

    [[nodiscard]] virtual bool is_ready() const noexcept = 0;
    [[nodiscard]] virtual Mode1DecodeMetrics metrics() const = 0;
    [[nodiscard]] virtual uint64_t workspace_bytes() const noexcept = 0;
    [[nodiscard]] virtual bool workspace_bytes_exact() const noexcept { return false; }
    [[nodiscard]] virtual const Mode1Config& config() const noexcept = 0;
};

[[nodiscard]] bool parse_mode1_codec(std::string_view s, Mode1CodecId& out) noexcept;
[[nodiscard]] const char* mode1_codec_name(Mode1CodecId id) noexcept;
[[nodiscard]] bool mode1_codec_available(Mode1CodecId id) noexcept;

[[nodiscard]] bool parse_mode1_framing(std::string_view s, Mode1Framing& out) noexcept;
[[nodiscard]] const char* mode1_framing_name(Mode1Framing f) noexcept;

[[nodiscard]] bool parse_mode1_policy(std::string_view s, Mode1Policy& out) noexcept;
[[nodiscard]] const char* mode1_policy_name(Mode1Policy p) noexcept;

// Non-mutating header parse for shared-socket routing (reject stale block_id / K / S before decode).
[[nodiscard]] CodecStatus peek_mode1_datagram_header(Mode1Framing framing,
                                                     const uint8_t* datagram,
                                                     size_t datagram_bytes,
                                                     uint32_t session_block_id,
                                                     uint32_t session_k,
                                                     uint32_t session_s,
                                                     Mode1HeaderPreview& out,
                                                     std::string* err = nullptr);

// Validate Mode 1 configuration and optional `max_expected_packet_id` against codec limits
// before opening sockets or allocating buffers.
[[nodiscard]] CodecStatus validate_mode1_config(const Mode1Config& cfg,
                                                uint32_t max_expected_packet_id = 0u,
                                                uint32_t max_block_id = 0u,
                                                std::string* err = nullptr);

[[nodiscard]] CodecStatus create_mode1_encoder(const Mode1Config& cfg,
                                               std::unique_ptr<IMode1Encoder>& out,
                                               std::string* err = nullptr);

[[nodiscard]] CodecStatus create_mode1_decoder(const Mode1Config& cfg,
                                               std::unique_ptr<IMode1Decoder>& out,
                                               std::string* err = nullptr);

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
