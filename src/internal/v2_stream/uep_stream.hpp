#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Experimental Serval v2 Variable-Length & Causal Multi-Tier UEP Streaming Profile
// (SERVAL_WIRE_V2_STREAM_UEP = 101u, gated on SERVAL_ENABLE_EXPERIMENTAL_V2=ON):
//   - Standalone Variable-Length Datagrams (`SERVAL_V2_LAW_DEFAULT`):
//       * Arbitrary `packet_bytes` (`S_max in [1 .. 16384]`, relaxing `S % 4 == 0`).
//       * `add_source` accepts any `data_bytes in [1 .. S_max]`; `pop_recovered`
//         restores exact original `actual_bytes`.
//       * Internal 64B-aligned planar stride (`P % 64 == 0`), 64B-clamped active
//         row watermarks, and unpadded 4B-granular wire repairs.
//   - Causal 2-Tier & 3-Tier Expanding-Generator-Submatrix UEP
//     (`SERVAL_V2_LAW_UEP_2TIER_EGS`, `SERVAL_V2_LAW_UEP_3TIER_EGS`):
//       * Optional 1-byte priority prefix (`SERVAL_V2_FLAG_UEP_PREFIX_TIER`:
//         `data[0] in {0=H, 1=M, 2=L}`) or repair-time tier directive
//         (`(repair_ord >> 56) & 0x3`: `0=auto`, `1=H-only`, `2=H+M`, `3=Full`).
//       * 16-byte CRC-16/CCITT-authenticated wire header carrying `epoch8`,
//         `q_wire16`, `win_span`, and exact 64-bit active column mask (`W <= 64`)
//         or 4-run multi-cohort H-interval descriptor (`64 < W <= 256`).
//   - Zero hot-path heap allocations, baseline-ISA pure, < 4 KiB stack frames,
//     0 new C99 ABI symbol exports (98/98 SERVAL_1.0 preserved).

#include <cstddef>
#include <cstdint>

#include "internal/v2_common/v2_primitives.hpp"
#include "serval/serval_c.h"

namespace serval::v2::stream {

inline constexpr uint64_t kUepEncMagicTag = 0x535632554550454EULL;  // "SV2UEPEN"
inline constexpr uint64_t kUepDecMagicTag = 0x5356325545504445ULL;  // "SV2UEPDE"

inline constexpr size_t kUepWireHeaderBytes = 16u;

struct UepEncoder;
struct UepDecoder;

[[nodiscard]] serval_status_t uep_encoder_workspace_bytes(const serval_v2_options_t* opts,
                                                          size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t uep_encoder_create(const serval_v2_options_t* opts,
                                                 void* workspace,
                                                 size_t workspace_bytes,
                                                 UepEncoder** out_enc) noexcept;

[[nodiscard]] serval_status_t uep_encoder_reset(UepEncoder* enc, uint64_t session_epoch) noexcept;
void uep_encoder_destroy(UepEncoder* enc) noexcept;

[[nodiscard]] serval_status_t uep_encoder_add_source(UepEncoder* enc,
                                                     uint64_t seq,
                                                     const uint8_t* data,
                                                     size_t data_bytes) noexcept;

[[nodiscard]] serval_status_t uep_encoder_emit_repair(UepEncoder* enc,
                                                      uint64_t repair_ord,
                                                      uint8_t* out_wire,
                                                      size_t out_cap,
                                                      size_t* out_written) noexcept;

[[nodiscard]] serval_status_t uep_decoder_workspace_bytes(const serval_v2_options_t* opts,
                                                          size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t uep_decoder_create(const serval_v2_options_t* opts,
                                                 void* workspace,
                                                 size_t workspace_bytes,
                                                 UepDecoder** out_dec) noexcept;

[[nodiscard]] serval_status_t uep_decoder_reset(UepDecoder* dec, uint64_t session_epoch) noexcept;
void uep_decoder_destroy(UepDecoder* dec) noexcept;

[[nodiscard]] serval_status_t uep_decoder_add_source(UepDecoder* dec,
                                                     uint64_t seq,
                                                     const uint8_t* data,
                                                     size_t data_bytes) noexcept;

[[nodiscard]] serval_status_t uep_decoder_add_repair(UepDecoder* dec,
                                                     uint64_t repair_ord,
                                                     uint64_t newest_seq,
                                                     const uint8_t* wire_data,
                                                     size_t wire_bytes) noexcept;

[[nodiscard]] serval_status_t uep_decoder_pop_recovered(UepDecoder* dec,
                                                        uint64_t* out_seq,
                                                        uint8_t* out_data,
                                                        size_t out_cap,
                                                        size_t* out_bytes) noexcept;

}  // namespace serval::v2::stream
