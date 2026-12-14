#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Internal dispatch boundary between src/serval_v2_c.cpp and src/internal/v2_stream/*.

#include <cstddef>
#include <cstdint>

#include "serval/serval_c.h"

namespace serval::v2::stream {

serval_status_t encoder_workspace_bytes(const serval_v2_options_t* opts,
                                        size_t* out_bytes,
                                        bool experimental_enabled) noexcept;

serval_status_t encoder_create(const serval_v2_options_t* opts,
                               void* workspace,
                               size_t workspace_bytes,
                               serval_stream_v2_encoder_t** out_enc,
                               bool experimental_enabled) noexcept;

serval_status_t encoder_reset(serval_stream_v2_encoder_t* enc,
                              uint64_t session_epoch) noexcept;

void encoder_destroy(serval_stream_v2_encoder_t* enc) noexcept;

serval_status_t encoder_add_source(serval_stream_v2_encoder_t* enc,
                                   uint64_t seq,
                                   const uint8_t* data,
                                   size_t data_bytes) noexcept;

serval_status_t encoder_emit_repair(serval_stream_v2_encoder_t* enc,
                                    uint64_t repair_ord,
                                    uint8_t* out_wire,
                                    size_t out_cap,
                                    size_t* out_written) noexcept;

serval_status_t decoder_workspace_bytes(const serval_v2_options_t* opts,
                                        size_t* out_bytes,
                                        bool experimental_enabled) noexcept;

serval_status_t decoder_create(const serval_v2_options_t* opts,
                               void* workspace,
                               size_t workspace_bytes,
                               serval_stream_v2_decoder_t** out_dec,
                               bool experimental_enabled) noexcept;

serval_status_t decoder_reset(serval_stream_v2_decoder_t* dec,
                              uint64_t session_epoch) noexcept;

void decoder_destroy(serval_stream_v2_decoder_t* dec) noexcept;

serval_status_t decoder_add_source(serval_stream_v2_decoder_t* dec,
                                   uint64_t seq,
                                   const uint8_t* data,
                                   size_t data_bytes) noexcept;

serval_status_t decoder_add_repair(serval_stream_v2_decoder_t* dec,
                                   uint64_t repair_ord,
                                   uint64_t newest_seq,
                                   const uint8_t* wire_data,
                                   size_t wire_bytes) noexcept;

serval_status_t decoder_pop_recovered(serval_stream_v2_decoder_t* dec,
                                      uint64_t* out_seq,
                                      uint8_t* out_data,
                                      size_t out_cap,
                                      size_t* out_bytes) noexcept;

}  // namespace serval::v2::stream
