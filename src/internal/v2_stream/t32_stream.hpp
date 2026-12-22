#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// S-3 T32 67-Byte 1-Byte Variable-Length Marker Codec (SERVAL_WIRE_V2_STREAM_T32):
//   - Source framing (0..64 B):
//       len == 64 -> unchanged 64 B body, flag = 1 (admits all 256^64 strings)
//       len <  64 -> raw[0..len) || 0x01 || 0x00^(63-len), flag = 0
//       Recovered flag == 0 bodies MUST have final nonzero byte == 0x01 (all-zero rejected).
//   - Wire repair (exact 67 B):
//       [0..1]   2 B BE compact header: 0x8000 | ((repair_ord & 0x7F) << 8) | ((newest_seq + 1) & 0xFF)
//       [2..65] 64 B GF(2^32) shifted-Cauchy body: sum c32[(x_r ^ y_s) & 127] * body(s)
//       [66]     1 B GF(2^8) flag marker: XOR_{flag(s)==1} invGF8_0x11D(0x80 ^ x_r ^ y_s)
//   - Joint transactional GF(2^32) body + 8-eq GF(2) flag RREF preflight (contradictions,
//     0x01 padding validation, and capacity checked BEFORE committing either system).
//   - Per-endpoint 128-repair used-label mask with monotonic automatic cursor across moving
//     windows (`endpoint_emits` and `endpoint_labels` reset whenever `add_source` advances the endpoint).
//   - Workspace <= 30,912 B at default (W=64, U=32, V=64, J=16, Q=16, S=64).

#include <cstddef>
#include <cstdint>

#include "internal/v2_common/v2_primitives.hpp"
#include "serval/serval.h"

namespace serval::v2::stream {

inline constexpr uint64_t kR4EncMagicTag  = 0x5356325234454E43ULL;  // "SV2R4ENC"
inline constexpr uint64_t kM2DecMagicTag  = 0x5356324D32444543ULL;  // "SV2M2DEC"
inline constexpr uint64_t kT32EncMagicTag = 0x535632543332454EULL;  // "SV2T32EN"
inline constexpr uint64_t kT32DecMagicTag = 0x5356325433324445ULL;  // "SV2T32DE"

inline constexpr size_t kT32BodyBytes = 64u;
inline constexpr size_t kT32WireBytes = 67u;  // 2 B BE header + 64 B body + 1 B marker

struct T32Encoder;
struct T32Decoder;

struct T32DecStats {
    uint64_t total_recovered = 0u;
    uint64_t inconsistent_rejected = 0u;
    uint64_t dependent_repairs = 0u;
    uint64_t labels_used = 0u;
    uint64_t projected_vars = 0u;
    uint32_t active_body_pivots = 0u;
    uint32_t active_flag_pivots = 0u;
    uint32_t active_vars = 0u;
    uint32_t pending_body_holds = 0u;
    uint32_t deferred_count = 0u;
    uint32_t pending_deliveries = 0u;
};

// Pure framing helpers (also directly exercised by 16,640-case framing witness tests).
[[nodiscard]] bool t32_encode_body(const uint8_t* raw,
                                   size_t raw_len,
                                   uint8_t out_body[64],
                                   uint8_t& out_flag) noexcept;

[[nodiscard]] bool t32_decode_body(const uint8_t body[64],
                                   uint8_t flag,
                                   size_t& out_len) noexcept;

// T32 Encoder API
[[nodiscard]] serval_status_t t32_encoder_workspace_bytes(const InternalStreamOptions* opts,
                                                          size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t t32_encoder_create(const InternalStreamOptions* opts,
                                                 void* workspace,
                                                 size_t workspace_bytes,
                                                 T32Encoder** out_enc) noexcept;

[[nodiscard]] serval_status_t t32_encoder_reset(T32Encoder* enc, uint64_t session_epoch) noexcept;
void t32_encoder_destroy(T32Encoder* enc) noexcept;

[[nodiscard]] serval_status_t t32_encoder_add_source(T32Encoder* enc,
                                                     uint64_t seq,
                                                     const uint8_t* data,
                                                     size_t data_bytes,
                                                     bool prevalidated = false) noexcept;

[[nodiscard]] serval_status_t t32_encoder_emit_repair(T32Encoder* enc,
                                                      uint64_t repair_ord,
                                                      uint8_t* out_wire,
                                                      size_t out_cap,
                                                      size_t* out_written) noexcept;

[[nodiscard]] serval_status_t t32_encoder_emit_next_repair(T32Encoder* enc,
                                                           uint8_t* out_wire,
                                                           size_t out_cap,
                                                           size_t* out_written,
                                                           bool prevalidated = false) noexcept;

[[nodiscard]] uint64_t t32_encoder_source_count(const T32Encoder* enc) noexcept;

// T32 Decoder API
[[nodiscard]] serval_status_t t32_decoder_workspace_bytes(const InternalStreamOptions* opts,
                                                          size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t t32_decoder_create(const InternalStreamOptions* opts,
                                                 void* workspace,
                                                 size_t workspace_bytes,
                                                 T32Decoder** out_dec) noexcept;

[[nodiscard]] serval_status_t t32_decoder_reset(T32Decoder* dec, uint64_t session_epoch) noexcept;
void t32_decoder_destroy(T32Decoder* dec) noexcept;

[[nodiscard]] serval_status_t t32_decoder_add_source(T32Decoder* dec,
                                                     uint64_t seq,
                                                     const uint8_t* data,
                                                     size_t data_bytes) noexcept;

[[nodiscard]] serval_status_t t32_decoder_add_repair(T32Decoder* dec,
                                                     uint64_t repair_ord,
                                                     uint64_t newest_seq,
                                                     const uint8_t* wire_data,
                                                     size_t wire_bytes) noexcept;

[[nodiscard]] serval_status_t t32_decoder_pop_recovered(T32Decoder* dec,
                                                        uint64_t* out_seq,
                                                        serval_uep_tier_t* out_tier,
                                                        uint8_t* out_data,
                                                        size_t out_cap,
                                                        size_t* out_bytes) noexcept;

[[nodiscard]] T32DecStats t32_decoder_stats(const T32Decoder* dec) noexcept;

[[nodiscard]] uint64_t t32_decoder_high_end(const T32Decoder* dec) noexcept;

// Ingests a 67-byte T32 repair frame at caller-supplied 64-bit `newest_seq`, cross-checking
// both the top magic bit (`0x80`) and 8-bit modular endpoint (`wire_data[1] == ((newest_seq + 1) & 0xFF)`).
[[nodiscard]] serval_status_t t32_decoder_add_repair_wire(T32Decoder* dec,
                                                          uint64_t newest_seq,
                                                          const uint8_t* wire_data,
                                                          size_t wire_bytes,
                                                          bool prevalidated = false) noexcept;

[[nodiscard]] serval_status_t t32_decoder_peek_recovered(const T32Decoder* dec,
                                                         serval_packet_t* out_pkt) noexcept;

[[nodiscard]] serval_status_t t32_decoder_flush(T32Decoder* dec) noexcept;

// Existentially project any active variable strictly older than ring horizon (`seq < high_end - ring_cap`)
// out of BOTH the GF(2^32) body RREF and the GF(2) flag RREF, returning projected count.
[[nodiscard]] uint32_t t32_decoder_project_expired(T32Decoder* dec) noexcept;

}  // namespace serval::v2::stream
