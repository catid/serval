// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Baseline-ISA C99 ABI entry points for Serval v2 Streaming (24 additive exported symbols).
// Compiled into BOTH serval_c (static) and serval_shared (shared) with private
// feature define SERVAL_ENABLE_EXPERIMENTAL_V2.

#include "serval/serval_c.h"

#include <cstddef>
#include <cstdint>

#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/v2_stream_api.hpp"

static_assert(sizeof(serval_v2_options_t) == 160u, "serval_v2_options_t must be exact 160 B");
static_assert(sizeof(serval_uep_decoder_stats_t) == 88u, "serval_uep_decoder_stats_t must be exact 88 B");
static_assert(offsetof(serval_v2_options_t, struct_size) == 0u);
static_assert(offsetof(serval_v2_options_t, k) == 16u);
static_assert(offsetof(serval_v2_options_t, u_cap) == 32u);
static_assert(offsetof(serval_v2_options_t, role) == 48u);
static_assert(offsetof(serval_v2_options_t, session_epoch) == 64u);
static_assert(offsetof(serval_v2_options_t, code_seed) == 96u);
static_assert(offsetof(serval_v2_options_t, reserved) == 128u);
static_assert(SERVAL_V2_ISA_AUTO == UINT32_MAX && SERVAL_V2_ISA_AUTO != SERVAL_ISA_SCALAR);

namespace {

constexpr bool kExperimentalEnabled =
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    true;
#else
    false;
#endif

}  // namespace

extern "C" {

SERVAL_C_API const char* SERVAL_CALL serval_wire_profile_name(serval_wire_profile_t profile) {
    return serval::v2::detail::wire_profile_name_impl(profile);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_config_default(
    serval_v2_options_t* out_opts,
    serval_wire_profile_t profile) {
    return serval::v2::stream_config_default(out_opts, profile, kExperimentalEnabled);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_workspace_bytes(
    const serval_v2_options_t* opts,
    size_t* out_bytes) {
    return serval::v2::stream::encoder_workspace_bytes(opts, out_bytes, kExperimentalEnabled);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_create(
    const serval_v2_options_t* opts,
    void* workspace,
    size_t workspace_bytes,
    serval_stream_v2_encoder_t** out_enc) {
    return serval::v2::stream::encoder_create(
        opts, workspace, workspace_bytes, out_enc, kExperimentalEnabled);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_reset(
    serval_stream_v2_encoder_t* enc,
    uint64_t session_epoch) {
    return serval::v2::stream::encoder_reset(enc, session_epoch);
}

SERVAL_C_API void SERVAL_CALL serval_stream_v2_encoder_destroy(
    serval_stream_v2_encoder_t* enc) {
    serval::v2::stream::encoder_destroy(enc);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_add_source(
    serval_stream_v2_encoder_t* enc,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes) {
    return serval::v2::stream::encoder_add_source(enc, seq, data, data_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_emit_repair(
    serval_stream_v2_encoder_t* enc,
    uint64_t repair_ord,
    uint8_t* out_wire,
    size_t out_cap,
    size_t* out_written) {
    return serval::v2::stream::encoder_emit_repair(enc, repair_ord, out_wire, out_cap, out_written);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_workspace_bytes(
    const serval_v2_options_t* opts,
    size_t* out_bytes) {
    return serval::v2::stream::decoder_workspace_bytes(opts, out_bytes, kExperimentalEnabled);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_create(
    const serval_v2_options_t* opts,
    void* workspace,
    size_t workspace_bytes,
    serval_stream_v2_decoder_t** out_dec) {
    return serval::v2::stream::decoder_create(
        opts, workspace, workspace_bytes, out_dec, kExperimentalEnabled);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_reset(
    serval_stream_v2_decoder_t* dec,
    uint64_t session_epoch) {
    return serval::v2::stream::decoder_reset(dec, session_epoch);
}

SERVAL_C_API void SERVAL_CALL serval_stream_v2_decoder_destroy(
    serval_stream_v2_decoder_t* dec) {
    serval::v2::stream::decoder_destroy(dec);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_add_source(
    serval_stream_v2_decoder_t* dec,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes) {
    return serval::v2::stream::decoder_add_source(dec, seq, data, data_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_add_repair(
    serval_stream_v2_decoder_t* dec,
    uint64_t repair_ord,
    uint64_t newest_seq,
    const uint8_t* wire_data,
    size_t wire_bytes) {
    return serval::v2::stream::decoder_add_repair(
        dec, repair_ord, newest_seq, wire_data, wire_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_pop_recovered(
    serval_stream_v2_decoder_t* dec,
    uint64_t* out_seq,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_bytes) {
    return serval::v2::stream::decoder_pop_recovered(dec, out_seq, out_data, out_cap, out_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_config_default(
    serval_v2_options_t* out_opts,
    serval_v2_coding_law_t coding_law) {
    return serval::v2::stream_uep_config_default(out_opts, coding_law);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_pack_repair_ord(
    uint32_t ord31,
    serval_uep_directive_t directive,
    uint8_t custom_span,
    uint16_t qwire_cap,
    uint64_t* out_repair_ord) {
    return serval::v2::stream::uep_pack_repair_ord_api(
        ord31, directive, custom_span, qwire_cap, out_repair_ord);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_repair_max_wire_bytes(
    const serval_v2_options_t* opts,
    size_t* out_wire_bytes) {
    return serval::v2::stream::uep_repair_max_wire_bytes_api(opts, out_wire_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_encoder_add_source(
    serval_stream_v2_encoder_t* enc,
    uint64_t seq,
    serval_uep_tier_t tier,
    const uint8_t* data,
    size_t data_bytes) {
    return serval::v2::stream::uep_encoder_add_source_api(enc, seq, tier, data, data_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_encoder_emit_repair(
    serval_stream_v2_encoder_t* enc,
    uint32_t ord31,
    serval_uep_directive_t directive,
    uint8_t custom_span,
    uint16_t qwire_cap,
    uint8_t* out_wire,
    size_t out_cap,
    size_t* out_written) {
    return serval::v2::stream::uep_encoder_emit_repair_api(
        enc, ord31, directive, custom_span, qwire_cap, out_wire, out_cap, out_written);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_decoder_add_source(
    serval_stream_v2_decoder_t* dec,
    uint64_t seq,
    serval_uep_tier_t tier,
    const uint8_t* data,
    size_t data_bytes) {
    return serval::v2::stream::uep_decoder_add_source_api(dec, seq, tier, data, data_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_decoder_add_repair(
    serval_stream_v2_decoder_t* dec,
    uint32_t ord31,
    uint64_t newest_seq,
    const uint8_t* wire_data,
    size_t wire_bytes) {
    return serval::v2::stream::uep_decoder_add_repair_api(
        dec, ord31, newest_seq, wire_data, wire_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_decoder_pop_recovered(
    serval_stream_v2_decoder_t* dec,
    uint64_t* out_seq,
    serval_uep_tier_t* out_tier,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_bytes) {
    return serval::v2::stream::uep_decoder_pop_recovered_api(
        dec, out_seq, out_tier, out_data, out_cap, out_bytes);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_decoder_stats(
    const serval_stream_v2_decoder_t* dec,
    serval_uep_decoder_stats_t* out_stats) {
    return serval::v2::stream::uep_decoder_stats_api(dec, out_stats);
}

}  // extern "C"
