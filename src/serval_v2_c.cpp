// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Baseline-ISA C99 ABI entry points for Serval v2 (19 additive exported symbols).
// Compiled into BOTH serval_c (static) and serval_shared (shared) with private
// feature defines SERVAL_ENABLE_V2_FOUNTAIN and SERVAL_ENABLE_EXPERIMENTAL_V2.

#include "serval/serval_c.h"

#include <cstddef>
#include <cstdint>

#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/v2_stream_api.hpp"

#if defined(SERVAL_ENABLE_V2_FOUNTAIN) && SERVAL_ENABLE_V2_FOUNTAIN
# include "internal/v2_fountain/v2_fountain_api.hpp"
#endif

static_assert(sizeof(serval_v2_options_t) == 160u, "serval_v2_options_t must be exact 160 B");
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

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_v2_config_default(
    serval_v2_options_t* out_opts,
    serval_wire_profile_t profile) {
#if defined(SERVAL_ENABLE_V2_FOUNTAIN) && SERVAL_ENABLE_V2_FOUNTAIN
    return serval::v2::fountain::config_default(out_opts, profile);
#else
    if (out_opts == nullptr || profile == SERVAL_WIRE_V1) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return SERVAL_STATUS_UNSUPPORTED;
#endif
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_v2_workspace_bytes(
    const serval_v2_options_t* opts,
    size_t* out_bytes) {
#if defined(SERVAL_ENABLE_V2_FOUNTAIN) && SERVAL_ENABLE_V2_FOUNTAIN
    return serval::v2::fountain::workspace_bytes(opts, out_bytes);
#else
    if (opts == nullptr || out_bytes == nullptr || opts->profile == SERVAL_WIRE_V1) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return SERVAL_STATUS_UNSUPPORTED;
#endif
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_v2_encode_block(
    const serval_v2_options_t* opts,
    const uint8_t* const* src_ptrs,
    const uint32_t* repair_ids,
    uint8_t* const* out_repairs,
    size_t repair_count,
    void* workspace,
    size_t workspace_bytes) {
#if defined(SERVAL_ENABLE_V2_FOUNTAIN) && SERVAL_ENABLE_V2_FOUNTAIN
    return serval::v2::fountain::encode_block(
        opts, src_ptrs, repair_ids, out_repairs, repair_count, workspace, workspace_bytes);
#else
    (void)src_ptrs;
    (void)repair_ids;
    (void)out_repairs;
    (void)repair_count;
    (void)workspace;
    (void)workspace_bytes;
    if (opts == nullptr || opts->profile == SERVAL_WIRE_V1) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return SERVAL_STATUS_UNSUPPORTED;
#endif
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_v2_decode_block(
    const serval_v2_options_t* opts,
    const uint32_t* pkt_ids,
    uint8_t* const* pkt_slots,
    size_t pkt_count,
    uint8_t* const* out_sources,
    void* workspace,
    size_t workspace_bytes) {
#if defined(SERVAL_ENABLE_V2_FOUNTAIN) && SERVAL_ENABLE_V2_FOUNTAIN
    return serval::v2::fountain::decode_block(
        opts, pkt_ids, pkt_slots, pkt_count, out_sources, workspace, workspace_bytes);
#else
    (void)pkt_ids;
    (void)pkt_slots;
    (void)pkt_count;
    (void)out_sources;
    (void)workspace;
    (void)workspace_bytes;
    if (opts == nullptr || opts->profile == SERVAL_WIRE_V1) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return SERVAL_STATUS_UNSUPPORTED;
#endif
}

}  // extern "C"
