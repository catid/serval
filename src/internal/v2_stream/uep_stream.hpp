#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Serval v2 Variable-Length & Causal Multi-Tier UEP Streaming Profile
// (SERVAL_WIRE_V2_STREAM_UEP = 101u, default-ON first-class C99/C++20 profile):
//   - Always-Tiered Variable-Length Datagrams (`SERVAL_V2_LAW_DEFAULT` -> `GF8_NORM_CAUCHY`):
//       * Arbitrary `packet_bytes` (`S_max in [1 .. 16383]`, relaxing `S % 4 == 0`).
//       * `add_source` accepts `tier in [0..2]` and `data_bytes in [0 .. S_max]`;
//         `pop_recovered` restores exact original `(seq, tier, payload, actual_bytes)`.
//       * Internal 64B-aligned planar stride (`P % 64 == 0`), 64B-clamped active
//         row watermarks, and unpadded wire repairs.
//   - Causal Multi-Tier Expanding-Generator-Submatrix UEP Laws:
//       * `SERVAL_V2_LAW_UEP_2TIER_EGS` (10u) / `SERVAL_V2_LAW_UEP_3TIER_EGS` (11u):
//         GF(2^32) bijective + dyadic-paired Cauchy coordinates across 2^31 repairs.
//       * `SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY` (12u):
//         GF(2^8) (0x11D) Row-0-XOR Normalized Cauchy (`W <= 240`, `R <= 15` per
//         frozen support) paired with a genuine 2-Stage Incremental H-First Schur Decoder.
//       * `SERVAL_V2_LAW_UEP_GF16_CAUCHY` (13u):
//         GF(2^16) 2-plane Cauchy UEP (`W <= 256`).
//       * `SERVAL_V2_LAW_UEP_GF8_SR_COHORT` (14u):
//         GF(2^8) (0x11D) self-reciprocal cyclic RS cohort profile (`g_4 = [01,38,CF,38,01]`,
//         `g_6 = [01,25,6C,8E,6C,25,01]`, `W <= 240`).
//         Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
//         Correspondence with Jeff Reid <jeffareid@jeffareid.net>
//   - Repair-time 3-bit tier & scope directive (`(repair_ord >> 56) & 0x7`):
//       `0 = law default`, `1 = H-only`, `2 = H+M`, `3 = Full`,
//       `4 = scoped single latest H run`,
//       `5 = scoped H (custom_span in bits 48..55, qwire_cap in bits 32..47)`,
//       `6 = scoped H+M (custom_span in bits 48..55, qwire_cap in bits 32..47)`,
//       `7 = scoped Full (custom_span in bits 48..55, qwire_cap in bits 32..47)`.
//   - 16-byte CRC-16/CCITT error-checked wire header carrying mode+law family, `epoch8`,
//     `q_wire16`, `win_span`, and canonical `All` / `Mask64` / `Runs4` / `AnchorMask48`
//     active support descriptors.
//   - Zero hot-path heap allocations, baseline-ISA pure, < 4 KiB stack frames,
//     Unified serval_stream_v2_* C99 ABI exports (101 SERVAL_1.0).

#include <cstddef>
#include <cstdint>

#include "internal/v2_common/v2_primitives.hpp"
#include "serval/serval.h"

namespace serval::v2::stream {

inline constexpr uint64_t kUepEncMagicTag = 0x535632554550454EULL;  // "SV2UEPEN"
inline constexpr uint64_t kUepDecMagicTag = 0x5356325545504445ULL;  // "SV2UEPDE"

inline constexpr size_t kUepWireHeaderBytes = 20u;
inline constexpr uint64_t kUepOrdForceGf32Tail = uint64_t{1u} << 59u;

struct UepEncoder;
struct UepDecoder;

struct UepDecoderStats {
    uint64_t early_out_zero_unknown = 0u;
    uint64_t dependent_repairs = 0u;
    uint64_t inconsistent_rejected = 0u;
    uint64_t poisoned_pivots_evicted = 0u;
    uint64_t late_packets_dropped = 0u;
    uint64_t delivery_overflows = 0u;
    uint64_t projected_vars = 0u;
    uint64_t schur_h_early_recoveries = 0u;
    uint64_t total_recoveries = 0u;
    uint32_t active_vars = 0u;
    uint32_t active_pivots = 0u;
    uint32_t pending_deliveries = 0u;
};

[[nodiscard]] inline constexpr uint64_t uep_make_repair_ord(uint32_t ord31,
                                                            uint32_t directive = 0u,
                                                            uint8_t custom_span = 0u,
                                                            uint16_t qwire_cap = 0u) noexcept {
    return (static_cast<uint64_t>(directive & 0x7u) << 56u) |
           (static_cast<uint64_t>(custom_span) << 48u) |
           (static_cast<uint64_t>(qwire_cap) << 32u) |
           static_cast<uint64_t>(ord31 & 0x7FFFFFFFu);
}

[[nodiscard]] uint32_t uep_test_cauchy_x_r(uint64_t session_epoch, uint32_t ord31) noexcept;
[[nodiscard]] uint32_t uep_test_cauchy_coeff_gf32(uint64_t session_epoch, uint32_t ord31, uint64_t source_seq) noexcept;
[[nodiscard]] uint16_t uep_test_cauchy_coeff_gf16(uint64_t session_epoch, uint32_t ord31, uint64_t source_seq) noexcept;
[[nodiscard]] uint8_t uep_test_norm_cauchy_coeff_gf8(uint32_t row_label, uint64_t source_seq) noexcept;
[[nodiscard]] UepDecoderStats uep_decoder_get_stats(const UepDecoder* dec) noexcept;
#if defined(SERVAL_ENABLE_TEST_HOOKS)
void uep_test_get_pivot_meta(const UepDecoder* dec,
                             uint32_t row_r,
                             uint8_t& out_is_xor,
                             uint16_t& out_qsimd) noexcept;
void uep_test_get_promo_state(const UepDecoder* dec,
                              bool& out_promoted,
                              uint32_t& out_fk,
                              size_t& out_plane_stride,
                              uint16_t& out_work_prev_qsimd,
                              uint32_t& out_ring_cap) noexcept;
uint16_t uep_test_get_ring_qsimd(const UepDecoder* dec, uint32_t rsl) noexcept;
void uep_test_fused_dot_1dst_gf16(const serval::KernelTable& kt,
                                  uint8_t* dst_base,
                                  const uint8_t* const* srcs,
                                  const uint16_t* coeffs,
                                  uint32_t cnt,
                                  size_t plane_stride,
                                  size_t q_simd,
                                  bool accumulate) noexcept;
void uep_test_fused_dot_1dst_gf8(const serval::KernelTable& kt,
                                 uint8_t* dst_base,
                                 const uint8_t* const* srcs,
                                 const uint8_t* coeffs,
                                 uint32_t cnt,
                                 size_t q_simd,
                                 bool accumulate,
                                 bool all_ones_xor = false) noexcept;
#endif

[[nodiscard]] serval_status_t uep_encoder_workspace_bytes(const InternalStreamOptions* opts,
                                                          size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t uep_encoder_create(const InternalStreamOptions* opts,
                                                 void* workspace,
                                                 size_t workspace_bytes,
                                                 UepEncoder** out_enc) noexcept;

[[nodiscard]] serval_status_t uep_encoder_reset(UepEncoder* enc, uint64_t session_epoch) noexcept;
void uep_encoder_destroy(UepEncoder* enc) noexcept;

[[nodiscard]] serval_status_t uep_encoder_add_source(UepEncoder* enc,
                                                     uint64_t seq,
                                                     serval_uep_tier_t tier,
                                                     const uint8_t* data,
                                                     size_t data_bytes) noexcept;

[[nodiscard]] serval_status_t uep_encoder_emit_repair(UepEncoder* enc,
                                                      uint64_t repair_ord,
                                                      uint8_t* out_wire,
                                                      size_t out_cap,
                                                      size_t* out_written) noexcept;

[[nodiscard]] serval_status_t uep_decoder_workspace_bytes(const InternalStreamOptions* opts,
                                                          size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t uep_decoder_create(const InternalStreamOptions* opts,
                                                 void* workspace,
                                                 size_t workspace_bytes,
                                                 UepDecoder** out_dec) noexcept;

[[nodiscard]] serval_status_t uep_decoder_reset(UepDecoder* dec, uint64_t session_epoch) noexcept;
void uep_decoder_destroy(UepDecoder* dec) noexcept;

[[nodiscard]] serval_status_t uep_decoder_add_source(UepDecoder* dec,
                                                     uint64_t seq,
                                                     serval_uep_tier_t tier,
                                                     const uint8_t* data,
                                                     size_t data_bytes) noexcept;

[[nodiscard]] serval_status_t uep_decoder_add_repair(UepDecoder* dec,
                                                     uint64_t repair_ord,
                                                     uint64_t newest_seq,
                                                     const uint8_t* wire_data,
                                                     size_t wire_bytes) noexcept;

[[nodiscard]] serval_status_t uep_decoder_pop_recovered(UepDecoder* dec,
                                                        uint64_t* out_seq,
                                                        serval_uep_tier_t* out_tier,
                                                        uint8_t* out_data,
                                                        size_t out_cap,
                                                        size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t uep_encoder_emit_request(UepEncoder* enc,
                                                       const serval_request_t* req,
                                                       uint8_t* out_wire,
                                                       size_t out_cap,
                                                       size_t* out_written) noexcept;

[[nodiscard]] uint64_t uep_encoder_source_count(const UepEncoder* enc) noexcept;

[[nodiscard]] serval_status_t uep_decoder_add_repair_wire(UepDecoder* dec,
                                                          uint64_t newest_seq,
                                                          const uint8_t* wire_data,
                                                          size_t wire_bytes) noexcept;

[[nodiscard]] serval_status_t uep_decoder_flush(UepDecoder* dec) noexcept;

[[nodiscard]] serval_status_t uep_repair_max_wire_bytes(const InternalStreamOptions* opts,
                                                        size_t* out_wire_bytes) noexcept;

}  // namespace serval::v2::stream
