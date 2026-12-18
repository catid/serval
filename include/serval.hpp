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

[[nodiscard]] inline Status stream_uep_config_default(Options& out_opts, CodingLaw coding_law) noexcept {
    return ::serval_stream_v2_uep_config_default(&out_opts, coding_law);
}

[[nodiscard]] inline Status uep_pack_repair_ord(uint32_t ord31,
                                                UepDirective directive,
                                                uint8_t custom_span,
                                                uint16_t qwire_cap,
                                                uint64_t& out_repair_ord) noexcept {
    return ::serval_stream_v2_uep_pack_repair_ord(ord31, directive, custom_span, qwire_cap, &out_repair_ord);
}

[[nodiscard]] inline Status uep_repair_max_wire_bytes(const Options& opts, size_t& out_wire_bytes) noexcept {
    return ::serval_stream_v2_uep_repair_max_wire_bytes(&opts, &out_wire_bytes);
}

}  // namespace serval::v2
#endif
