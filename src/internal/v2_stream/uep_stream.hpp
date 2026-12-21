#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Serval Variable-Length & Causal Multi-Tier Priority UEP Streaming Engine:
//   - Zero-padding variable-length datagrams (`S_max in [1 .. 16383]`, payloads `0 .. S_max`)
//     with `tier in [0..2]` (`SERVAL_HIGH`, `SERVAL_MED`, `SERVAL_LOW`), internal 64B-aligned
//     planar strides, and active per-support wire watermarks.
//   - Finite-field generator families:
//       * `SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY`: Row-0-XOR Normalized Cauchy over GF(2^8) (0x11D)
//         using a 64 x 192 split for `16 <= W <= 128` and 15 x 240 for `129 <= W <= 224`
//         (with `W + 2Q <= 240`), rotating row cursor `0..R_max-1` across endpoints, 2-stage H-first
//         Schur RREF decoding, and automatic lossless GF(2^8) -> GF(2^32) tail/overflow promotion
//         (up to 65,536 promoted GF(2^32) repairs per endpoint).
//       * `SERVAL_V2_LAW_UEP_GF16_CAUCHY`: 2-plane GF(2^16) Cauchy (`W <= 256`, 32,768 rows/endpoint).
//       * `SERVAL_V2_LAW_UEP_2TIER_EGS` / `SERVAL_V2_LAW_UEP_3TIER_EGS`: 4-plane GF(2^32) EGS Cauchy.
//   - Self-describing 20-byte CRC-16/CCITT-protected wire header (`kUepWireHeaderBytes = 20`)
//     carrying field family, scope bit, `epoch_lo8`, `wire_qwire`, `avail_span`, canonical
//     `All` / `Mask64` / `Runs4` / `AnchorMask48` support descriptor, `crc16_le`, `ord16`, and `end_lo16`.
//   - Zero hot-path heap allocations, baseline-ISA pure, < 4 KiB stack frames,
//     backing the unified 21-symbol `SERVAL_1.0` C99 ABI.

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
[[nodiscard]] uint8_t uep_test_norm_cauchy_coeff_gf8(uint32_t row_label, uint64_t source_seq, uint32_t w) noexcept;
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
                                                     size_t data_bytes,
                                                     bool skip_overlap_check = false) noexcept;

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
                                                       size_t* out_written,
                                                       bool skip_overlap_check = false) noexcept;

[[nodiscard]] uint64_t uep_encoder_source_count(const UepEncoder* enc) noexcept;

// Unwraps 16-bit `end_lo16` relative to `opts.source_id` before any packet is observed
// (`newest_seq in [source_id .. source_id + 32767]`) and within `[-32768, +32767]` of
// `highest_seq_seen + 1` once anchored. Late-joining at `seq >= 32768` or across an
// outage `>= 32768` packets requires re-anchoring via `uep_decoder_add_source` (or calling
// `uep_decoder_add_repair` with explicit 64-bit `newest_seq`).
[[nodiscard]] serval_status_t uep_decoder_add_repair_wire(UepDecoder* dec,
                                                          const uint8_t* wire_data,
                                                          size_t wire_bytes) noexcept;

[[nodiscard]] serval_status_t uep_decoder_peek_recovered(const UepDecoder* dec,
                                                         serval_packet_t* out_pkt) noexcept;

[[nodiscard]] serval_status_t uep_decoder_flush(UepDecoder* dec) noexcept;

[[nodiscard]] serval_status_t uep_repair_max_wire_bytes(const InternalStreamOptions* opts,
                                                        size_t* out_wire_bytes) noexcept;

}  // namespace serval::v2::stream
