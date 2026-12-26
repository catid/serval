#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// S-1 Hardened M2-DEC Streaming Decoder:
//   - Rectangular U x V GF(2^32) full Gauss-Jordan RREF (default U=256, V=512)
//   - Private pivot RHS packets (zero aliasing with ring or receive buffers)
//   - R = W + J + 128 source ring, Q = pending_capacity deferred pins
//   - Single transient pivot + up-to-(U+1) synchronous delivery queue (257-source burst)
//   - R4/R6 known-source cache + shadow cache for bidirectional symmetric-diff patching
//   - Total workspace <= 3,078,912 B (<= 3.00 MiB) at W=1024, S=1408, U=256, V=512, J=64, Q=64
//   - Zero hot-path heap allocations, baseline-ISA pure, < 4 KiB stack frames.

#include <cstddef>
#include <cstdint>

#include "internal/v2_common/v2_primitives.hpp"
#include "serval/serval.h"

namespace serval::v2::stream {

struct M2DecStats {
    uint64_t cache_patches = 0u;
    uint64_t cache_rebuilds = 0u;
    uint64_t backward_endpoints = 0u;
    uint64_t inconsistent_rejected = 0u;
    uint64_t dependent_repairs = 0u;
    uint64_t projected_vars = 0u;
    uint64_t total_recovered = 0u;
    uint64_t late_free_sources = 0u;
    uint64_t late_piv_sources = 0u;
    uint32_t active_pivots = 0u;
    uint32_t active_vars = 0u;
    uint32_t deferred_count = 0u;
    uint32_t pending_deliveries = 0u;
};

struct M2Decoder;

[[nodiscard]] serval_status_t m2_decoder_workspace_bytes(const InternalStreamOptions* opts,
                                                         size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t m2_decoder_create(const InternalStreamOptions* opts,
                                                void* workspace,
                                                size_t workspace_bytes,
                                                M2Decoder** out_dec) noexcept;

[[nodiscard]] serval_status_t m2_decoder_reset(M2Decoder* dec, uint64_t session_epoch) noexcept;
void m2_decoder_destroy(M2Decoder* dec) noexcept;

[[nodiscard]] bool m2_decoder_is_fast_empty(const M2Decoder* dec) noexcept;
[[nodiscard]] bool m2_decoder_has_cold_pf(const M2Decoder* dec) noexcept;
void m2_decoder_prefetch_next_slot(M2Decoder* dec) noexcept;
[[nodiscard]] uint64_t m2_decoder_high_end(const M2Decoder* dec) noexcept;

[[nodiscard]] serval_status_t m2_decoder_add_source(M2Decoder* dec,
                                                    uint64_t seq,
                                                    const uint8_t* data,
                                                    size_t data_bytes) noexcept;

[[nodiscard]] serval_status_t m2_decoder_add_source_fast(M2Decoder* dec,
                                                         uint64_t seq,
                                                         const uint8_t* data,
                                                         bool& out_fast_empty) noexcept;

[[nodiscard]] serval_status_t m2_decoder_add_repair(M2Decoder* dec,
                                                    uint64_t repair_ord,
                                                    uint64_t newest_seq,
                                                    const uint8_t* wire_data,
                                                    size_t wire_bytes) noexcept;

[[nodiscard]] serval_status_t m2_decoder_add_repair_fast_fixed(M2Decoder* dec,
                                                               uint64_t repair_ord,
                                                               uint64_t newest_seq,
                                                               const uint8_t* wire_data,
                                                               bool& out_fast_empty) noexcept;

[[nodiscard]] serval_status_t m2_decoder_take_pending_error(M2Decoder* dec,
                                                            bool& out_fast_empty) noexcept;

[[nodiscard]] serval_status_t m2_decoder_pop_recovered(M2Decoder* dec,
                                                       uint64_t* out_seq,
                                                       serval_uep_tier_t* out_tier,
                                                       uint8_t* out_data,
                                                       size_t out_cap,
                                                       size_t* out_bytes) noexcept;

[[nodiscard]] serval_status_t m2_decoder_add_source_framed(M2Decoder* dec,
                                                           uint64_t seq,
                                                           const uint8_t* raw_data,
                                                           size_t raw_bytes,
                                                           bool write_len_header,
                                                           bool& out_fast_empty,
                                                           bool prevalidated = false) noexcept;

[[nodiscard]] serval_status_t m2_decoder_peek_packet(M2Decoder* dec,
                                                     serval_packet_t* out_pkt,
                                                     bool& out_fast_empty) noexcept;

[[nodiscard]] serval_status_t m2_decoder_pop_packet(M2Decoder* dec,
                                                    uint8_t* out_data,
                                                    size_t out_cap,
                                                    serval_packet_t* out_pkt,
                                                    bool& out_fast_empty) noexcept;

// Internal diagnostic & witness helpers (for unit tests / G-S1a verification).
[[nodiscard]] M2DecStats m2_decoder_stats(const M2Decoder* dec) noexcept;

// Existentially project out any active variable strictly older than both retention floors
// (`seq + R < high_end` and `seq + W + J < high_end`), returning count of projected variables.
[[nodiscard]] uint32_t m2_decoder_project_expired(M2Decoder* dec) noexcept;

// Explicitly replay all lazy-horizon-staged repairs (`valid == 2u`) in ascending
// `(newest_seq, repair_ord)` order (e.g., at end-of-stream / talkspurt flush).
[[nodiscard]] serval_status_t m2_decoder_flush_horizon(M2Decoder* dec) noexcept;

// S-20: Closed-form Schechter pure-Cauchy frozen/tail burst solver:
//   O(e^2) scalar weight synthesis + O(e * K * S) known-source cancellation + O(e^2 * S) inverse GEMM.
// Returns true with `out_status = SERVAL_STATUS_OK` iff the batch [0..count) matched an admissible
// e x e Cauchy burst (e >= 32, common endpoint, distinct Cauchy ordinals, empty active solver, and
// valid recovered framing across all e outputs); otherwise returns false with zero state mutation so
// the caller falls back to sequential add_repair.
[[nodiscard]] bool m2_decoder_try_cauchy_batch(M2Decoder* dec,
                                               const serval_span_t* repairs,
                                               size_t count,
                                               bool has_any_seen,
                                               uint64_t high_end_seen,
                                               uint64_t& out_resolved_end,
                                               serval_status_t& out_status,
                                               bool& out_fast_empty) noexcept;

}  // namespace serval::v2::stream
