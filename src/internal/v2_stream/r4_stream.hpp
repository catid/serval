#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// S-2 Delayed-Pair R4 / R6 Rolling Sender & Opt-In Mode 2B Copy-Only Lazy Sender:
//   - Mode 2A (default): Exact 1024 = 12*85 + 4 delayed-pair 2-bank physical-cursor sender
//     with all 5 cold/next-bank membership rules (incl. unconditional next_delay[t%4]),
//     drain-before-enqueue D-FIFO (D=3 LAW_DEFAULT <= 1,762,560 B; D=5 LAW_R4_D5 <= 1,765,376 B),
//     moving-origin char-2 Horner shifted moments, 8-slot non-overlapping scratch schedule,
//     and O(1) generation-tagged bank swap (zero bulk clears!).
//   - Mode 2B (SERVAL_V2_FLAG_LAZY_FULL_SCAN): Pure ring-copy add_source() + folded full-window
//     emit_repair(), bit-exact identical wire output to Mode 2A and direct scalar oracle.
//
// Preconditions (enforced by v2_stream_dispatch.cpp & entry points):
//   - Callers pass options validated by validate_stream_options(..., SERVAL_V2_ROLE_ENCODER, ...).
//   - add_source() requires contiguous 0-based sequence numbers (0, 1, 2, ...) after create/reset.
//   - emit_repair() requires strictly monotonic repair ordinals (repair_ord >= next_repair_ord,
//     repair_ord != UINT64_MAX) after create/reset. The Mode 2A ceil(W / scan_steps) incremental
//     scan bound (<= 14 for W <= 1024, 18 for W = 4096, 36 for W = 8192, 72 for W = 16384) applies to consecutive
//     sequential repair_ord emissions (non-contiguous ordinal jumps perform catch-up or rebuild).
//   - Wide-window equal-residue rank bound: for any erasure set sharing a single residue mod L that is
//     jointly covered by every selected rolling repair row (common-support hypothesis), shifting the
//     characteristic-2 polynomial origin preserves the 4-moment span, so repairs across B distinct bank
//     base frequencies achieve rank at most 4 + B on that residue class (and at W = 2048, L = 85, B = 24
//     yields 2040 frequency rows + 4 moments = 2044 fixed-window R4 rolling rank upper bound, or + 6 moments
//     = 2046 under six-moment R6; arbitrary > 4 equal-residue bursts and full-window W = 2048 bursts are
//     closed by GF(2^32) Cauchy overflow / SERVAL_TAIL rows).

#include <cstddef>
#include <cstdint>

#include "internal/v2_common/v2_primitives.hpp"
#include "serval/serval.h"

namespace serval::v2::stream {

struct R4Encoder;

struct R4EncStats {
    uint32_t last_emit_scans = 0u;
    uint32_t last_emit_folds = 0u;
    uint32_t bank_step_j = 0u;
    uint32_t next_cursor = 0u;
    uint32_t folded_a = 0u;
};

[[nodiscard]] serval_status_t r4_encoder_workspace_bytes(const InternalStreamOptions* opts,
                                                         size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t r4_encoder_create(const InternalStreamOptions* opts,
                                                void* workspace,
                                                size_t workspace_bytes,
                                                R4Encoder** out_enc) noexcept;

[[nodiscard]] serval_status_t r4_encoder_reset(R4Encoder* enc, uint64_t session_epoch) noexcept;
void r4_encoder_destroy(R4Encoder* enc) noexcept;

[[nodiscard]] serval_status_t r4_encoder_add_source(R4Encoder* enc,
                                                    uint64_t seq,
                                                    const uint8_t* data,
                                                    size_t data_bytes,
                                                    bool prevalidated = false) noexcept;

[[nodiscard]] serval_status_t r4_encoder_emit_repair(R4Encoder* enc,
                                                     uint64_t repair_ord,
                                                     uint8_t* out_wire,
                                                     size_t out_cap,
                                                     size_t* out_written,
                                                     bool prevalidated = false) noexcept;

[[nodiscard]] serval_status_t r4_encoder_add_source_framed(
    R4Encoder* enc,
    uint64_t seq,
    const uint8_t* raw_data,
    size_t raw_bytes,
    bool write_len_header,
    bool prevalidated = false) noexcept;

[[nodiscard]] serval_status_t r4_encoder_emit_cauchy_overflow(
    R4Encoder* enc,
    uint32_t cauchy_k,
    uint8_t* out_body,
    size_t out_cap) noexcept;

[[nodiscard]] serval_status_t r4_encoder_emit_cauchy_batch(
    R4Encoder* enc,
    const uint32_t* cauchy_ks,
    uint8_t* const* out_bodies,
    uint32_t batch_count) noexcept;

[[nodiscard]] uint64_t r4_encoder_source_count(const R4Encoder* enc) noexcept;
[[nodiscard]] bool r4_encoder_has_rolling(const R4Encoder* enc) noexcept;

[[nodiscard]] R4EncStats r4_encoder_stats(const R4Encoder* enc) noexcept;

}  // namespace serval::v2::stream
