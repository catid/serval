#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Experimental S-3 T64 67-Byte 1-Byte Variable-Length Marker Codec
// (SERVAL_WIRE_V2_STREAM_T64 = 100u, gated on SERVAL_ENABLE_EXPERIMENTAL_V2=ON):
//   - Source framing (0..64 B): identical 0x01 variable-length framing as T32.
//   - Wire repair (exact 67 B):
//       [0..1]   2 B BE compact header: 0x8000 | ((repair_ord & 0x7F) << 8) | ((newest_seq + 1) & 0xFF)
//       [2..65] 64 B GF(2^64) shifted-Cauchy body: sum c64[(x_r ^ y_s) & 127] * body(s)
//       [66]     1 B GF(2^8) flag marker: XOR_{flag(s)==1} invAES(0x80 ^ x_r ^ y_s)
//   - CRITICAL T64 COORDINATE LAW:
//       Encoder ring slot = s & 63u (W = 64) and decoder ring slot = s % ring_cap (W + J),
//       while Cauchy source coordinate MUST be y_s = s & 127u (s % 128, NOT s % 64!) so all
//       196 e=4 causal staircase shapes (226 total e<=4 shapes) achieve guaranteed full rank
//       over GF(2^64)!
//   - Combined Enc + Dec workspace <= 45,248 B at default (W=64, U=32, V=64, J=16, Q=16, S=64).

#include <cstddef>
#include <cstdint>

#include "internal/v2_common/v2_primitives.hpp"
#include "serval/serval_c.h"

namespace serval::v2::stream {

inline constexpr uint64_t kT64EncMagicTag = 0x535632543634454EULL;  // "SV2T64EN"
inline constexpr uint64_t kT64DecMagicTag = 0x5356325436344445ULL;  // "SV2T64DE"

inline constexpr size_t kT64BodyBytes = 64u;
inline constexpr size_t kT64WireBytes = 67u;  // 2 B BE header + 64 B body + 1 B marker

struct T64Encoder;
struct T64Decoder;

struct T64DecStats {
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

// T64 Encoder API
[[nodiscard]] serval_status_t t64_encoder_workspace_bytes(const serval_v2_options_t* opts,
                                                          size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t t64_encoder_create(const serval_v2_options_t* opts,
                                                 void* workspace,
                                                 size_t workspace_bytes,
                                                 T64Encoder** out_enc) noexcept;

[[nodiscard]] serval_status_t t64_encoder_reset(T64Encoder* enc, uint64_t session_epoch) noexcept;
void t64_encoder_destroy(T64Encoder* enc) noexcept;

[[nodiscard]] serval_status_t t64_encoder_add_source(T64Encoder* enc,
                                                     uint64_t seq,
                                                     const uint8_t* data,
                                                     size_t data_bytes) noexcept;

[[nodiscard]] serval_status_t t64_encoder_emit_repair(T64Encoder* enc,
                                                      uint64_t repair_ord,
                                                      uint8_t* out_wire,
                                                      size_t out_cap,
                                                      size_t* out_written) noexcept;

// T64 Decoder API
[[nodiscard]] serval_status_t t64_decoder_workspace_bytes(const serval_v2_options_t* opts,
                                                          size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t t64_decoder_create(const serval_v2_options_t* opts,
                                                 void* workspace,
                                                 size_t workspace_bytes,
                                                 T64Decoder** out_dec) noexcept;

[[nodiscard]] serval_status_t t64_decoder_reset(T64Decoder* dec, uint64_t session_epoch) noexcept;
void t64_decoder_destroy(T64Decoder* dec) noexcept;

[[nodiscard]] serval_status_t t64_decoder_add_source(T64Decoder* dec,
                                                     uint64_t seq,
                                                     const uint8_t* data,
                                                     size_t data_bytes) noexcept;

[[nodiscard]] serval_status_t t64_decoder_add_repair(T64Decoder* dec,
                                                     uint64_t repair_ord,
                                                     uint64_t newest_seq,
                                                     const uint8_t* wire_data,
                                                     size_t wire_bytes) noexcept;

[[nodiscard]] serval_status_t t64_decoder_pop_recovered(T64Decoder* dec,
                                                        uint64_t* out_seq,
                                                        serval_uep_tier_t* out_tier,
                                                        uint8_t* out_data,
                                                        size_t out_cap,
                                                        size_t* out_bytes) noexcept;

[[nodiscard]] T64DecStats t64_decoder_stats(const T64Decoder* dec) noexcept;

[[nodiscard]] uint32_t t64_decoder_project_expired(T64Decoder* dec) noexcept;

}  // namespace serval::v2::stream
