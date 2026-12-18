#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Umbrella public header for Serval (cheetah-rateless):
//   Zero-Delay Causal Sliding-Window Streaming FEC:
//     - v1 Mode 2: serval::StreamEncoder / serval::StreamDecoder (GF16 / GF32)
//     - v2 Stream: serval::v2 (STREAM_R4 / M2-DEC, STREAM_T32, STREAM_UEP, experimental STREAM_T64)

#include "serval/types.hpp"
#include "serval/dispatch.hpp"
#include "serval/workspace.hpp"
#include "serval/thread_pool.hpp"
#include "serval/tower.hpp"

#if __has_include("cheetah_rateless/stream.hpp") && __has_include("serval/stream.hpp")
# include "serval/stream.hpp"
#endif

#if __has_include("serval/serval_c.h")
# include "serval/serval_c.h"

namespace serval::v2 {

using Options = ::serval_v2_options_t;
using WireProfile = ::serval_wire_profile_t;
using Role = ::serval_v2_role_t;
using CodingLaw = ::serval_v2_coding_law_t;
using Flags = ::serval_v2_flags_t;
using Status = ::serval_status_t;

inline constexpr uint32_t kIsaAuto = SERVAL_V2_ISA_AUTO;

[[nodiscard]] inline const char* wire_profile_name(WireProfile profile) noexcept {
    return ::serval_wire_profile_name(profile);
}

using UepTier = ::serval_uep_tier_t;
using UepDirective = ::serval_uep_directive_t;
using UepDecoderStats = ::serval_uep_decoder_stats_t;

[[nodiscard]] inline Status stream_config_default(Options& out_opts, WireProfile profile) noexcept {
    return ::serval_stream_v2_config_default(&out_opts, profile);
}

[[nodiscard]] inline Status repair_max_wire_bytes(const Options& opts, size_t& out_wire_bytes) noexcept {
    return ::serval_stream_v2_repair_max_wire_bytes(&opts, &out_wire_bytes);
}

[[nodiscard]] inline Status pack_uep_repair_ord(uint32_t ord31,
                                                UepDirective directive,
                                                uint8_t custom_span,
                                                uint16_t qwire_cap,
                                                uint64_t& out_repair_ord) noexcept {
    return ::serval_stream_v2_pack_uep_repair_ord(ord31, directive, custom_span, qwire_cap, &out_repair_ord);
}

[[nodiscard]] inline Status encoder_add_source(serval_stream_v2_encoder_t* enc,
                                               uint64_t seq,
                                               const uint8_t* data,
                                               size_t data_bytes,
                                               UepTier tier = SERVAL_UEP_TIER_HIGH) noexcept {
    return ::serval_stream_v2_encoder_add_source(enc, seq, tier, data, data_bytes);
}

[[nodiscard]] inline Status encoder_emit_repair(serval_stream_v2_encoder_t* enc,
                                                uint64_t repair_ord,
                                                uint8_t* out_wire,
                                                size_t out_cap,
                                                size_t& out_written) noexcept {
    return ::serval_stream_v2_encoder_emit_repair(enc, repair_ord, out_wire, out_cap, &out_written);
}

[[nodiscard]] inline Status decoder_add_source(serval_stream_v2_decoder_t* dec,
                                               uint64_t seq,
                                               const uint8_t* data,
                                               size_t data_bytes,
                                               UepTier tier = SERVAL_UEP_TIER_HIGH) noexcept {
    return ::serval_stream_v2_decoder_add_source(dec, seq, tier, data, data_bytes);
}

[[nodiscard]] inline Status decoder_add_repair(serval_stream_v2_decoder_t* dec,
                                               uint64_t repair_ord,
                                               uint64_t newest_seq,
                                               const uint8_t* wire_data,
                                               size_t wire_bytes) noexcept {
    return ::serval_stream_v2_decoder_add_repair(dec, repair_ord, newest_seq, wire_data, wire_bytes);
}

[[nodiscard]] inline Status decoder_pop_recovered(serval_stream_v2_decoder_t* dec,
                                                  uint64_t& out_seq,
                                                  uint8_t* out_data,
                                                  size_t out_cap,
                                                  size_t& out_bytes,
                                                  UepTier* out_tier = nullptr) noexcept {
    return ::serval_stream_v2_decoder_pop_recovered(dec, &out_seq, out_tier, out_data, out_cap, &out_bytes);
}

[[nodiscard]] inline Status uep_decoder_stats(const serval_stream_v2_decoder_t* dec,
                                              UepDecoderStats& out_stats) noexcept {
    return ::serval_stream_v2_uep_decoder_stats(dec, &out_stats);
}

}  // namespace serval::v2
#endif
