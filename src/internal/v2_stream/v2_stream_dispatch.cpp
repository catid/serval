// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Dispatch layer routing Serval v2 streaming handles to M2-DEC (S-1),
// Delayed-Pair R4/Mode-2B (S-2), and T32 67B 1-byte marker (S-3).

#include "internal/v2_stream/v2_stream_api.hpp"

#include <cstring>

#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/m2_dec.hpp"
#include "internal/v2_stream/r4_stream.hpp"
#include "internal/v2_stream/t32_stream.hpp"
#include "internal/v2_stream/t64_stream.hpp"
#include "internal/v2_stream/uep_stream.hpp"

namespace {

[[nodiscard]] inline uint64_t read_handle_magic(const void* ptr) noexcept {
    uint64_t magic = 0u;
    std::memcpy(&magic, ptr, sizeof(magic));
    return magic;
}

}  // namespace

namespace serval::v2::stream {

serval_status_t encoder_workspace_bytes(const serval_v2_options_t* opts,
                                        size_t* out_bytes,
                                        bool experimental_enabled) noexcept {
    if (opts == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t st = validate_stream_options(opts, SERVAL_V2_ROLE_ENCODER, experimental_enabled);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_R4) {
        return r4_encoder_workspace_bytes(opts, out_bytes);
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T32) {
        return t32_encoder_workspace_bytes(opts, out_bytes);
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_UEP) {
        return uep_encoder_workspace_bytes(opts, out_bytes);
    }
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T64 && experimental_enabled) {
        return t64_encoder_workspace_bytes(opts, out_bytes);
    }
#endif
    *out_bytes = 0u;
    return SERVAL_STATUS_UNSUPPORTED;
}

serval_status_t encoder_create(const serval_v2_options_t* opts,
                               void* workspace,
                               size_t workspace_bytes,
                               serval_stream_v2_encoder_t** out_enc,
                               bool experimental_enabled) noexcept {
    if (opts == nullptr || out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_opts{}, sp_out{}, sp_ws{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_enc, sizeof(*out_enc), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (workspace != nullptr) {
        if (!make_span(workspace, workspace_bytes, sp_ws) ||
            spans_overlap(sp_ws, sp_opts) ||
            spans_overlap(sp_ws, sp_out)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    *out_enc = nullptr;
    const serval_status_t st = validate_stream_options(opts, SERVAL_V2_ROLE_ENCODER, experimental_enabled);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    if (workspace == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_STATUS_BAD_ALIGNMENT;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_R4) {
        R4Encoder* r4 = nullptr;
        const serval_status_t cst = r4_encoder_create(opts, workspace, workspace_bytes, &r4);
        if (cst != SERVAL_STATUS_OK) {
            return cst;
        }
        *out_enc = reinterpret_cast<serval_stream_v2_encoder_t*>(r4);
        return SERVAL_STATUS_OK;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T32) {
        T32Encoder* t32 = nullptr;
        const serval_status_t cst = t32_encoder_create(opts, workspace, workspace_bytes, &t32);
        if (cst != SERVAL_STATUS_OK) {
            return cst;
        }
        *out_enc = reinterpret_cast<serval_stream_v2_encoder_t*>(t32);
        return SERVAL_STATUS_OK;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_UEP) {
        UepEncoder* uep = nullptr;
        const serval_status_t cst = uep_encoder_create(opts, workspace, workspace_bytes, &uep);
        if (cst != SERVAL_STATUS_OK) {
            return cst;
        }
        *out_enc = reinterpret_cast<serval_stream_v2_encoder_t*>(uep);
        return SERVAL_STATUS_OK;
    }
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T64 && experimental_enabled) {
        T64Encoder* t64 = nullptr;
        const serval_status_t cst = t64_encoder_create(opts, workspace, workspace_bytes, &t64);
        if (cst != SERVAL_STATUS_OK) {
            return cst;
        }
        *out_enc = reinterpret_cast<serval_stream_v2_encoder_t*>(t64);
        return SERVAL_STATUS_OK;
    }
#endif
    return SERVAL_STATUS_UNSUPPORTED;
}

serval_status_t encoder_reset(serval_stream_v2_encoder_t* enc, uint64_t session_epoch) noexcept {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t magic = read_handle_magic(enc);
    if (magic == kR4EncMagicTag) {
        return r4_encoder_reset(reinterpret_cast<R4Encoder*>(enc), session_epoch);
    }
    if (magic == kT32EncMagicTag) {
        return t32_encoder_reset(reinterpret_cast<T32Encoder*>(enc), session_epoch);
    }
    if (magic == kT64EncMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        return t64_encoder_reset(reinterpret_cast<T64Encoder*>(enc), session_epoch);
#else
        return SERVAL_STATUS_UNSUPPORTED;
#endif
    }
    if (magic == kUepEncMagicTag) {
        return uep_encoder_reset(reinterpret_cast<UepEncoder*>(enc), session_epoch);
    }
    return SERVAL_STATUS_INVALID_ARGUMENT;
}

void encoder_destroy(serval_stream_v2_encoder_t* enc) noexcept {
    if (enc == nullptr) {
        return;
    }
    const uint64_t magic = read_handle_magic(enc);
    if (magic == kR4EncMagicTag) {
        r4_encoder_destroy(reinterpret_cast<R4Encoder*>(enc));
    } else if (magic == kT32EncMagicTag) {
        t32_encoder_destroy(reinterpret_cast<T32Encoder*>(enc));
    } else if (magic == kT64EncMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        t64_encoder_destroy(reinterpret_cast<T64Encoder*>(enc));
#endif
    } else if (magic == kUepEncMagicTag) {
        uep_encoder_destroy(reinterpret_cast<UepEncoder*>(enc));
    }
}

serval_status_t encoder_add_source(serval_stream_v2_encoder_t* enc,
                                   uint64_t seq,
                                   const uint8_t* data,
                                   size_t data_bytes) noexcept {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t magic = read_handle_magic(enc);
    if (magic == kR4EncMagicTag) {
        return r4_encoder_add_source(reinterpret_cast<R4Encoder*>(enc), seq, data, data_bytes);
    }
    if (magic == kT32EncMagicTag) {
        return t32_encoder_add_source(reinterpret_cast<T32Encoder*>(enc), seq, data, data_bytes);
    }
    if (magic == kT64EncMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        return t64_encoder_add_source(reinterpret_cast<T64Encoder*>(enc), seq, data, data_bytes);
#else
        return SERVAL_STATUS_UNSUPPORTED;
#endif
    }
    if (magic == kUepEncMagicTag) {
        return uep_encoder_add_source(reinterpret_cast<UepEncoder*>(enc), seq, data, data_bytes);
    }
    return SERVAL_STATUS_INVALID_ARGUMENT;
}

serval_status_t encoder_emit_repair(serval_stream_v2_encoder_t* enc,
                                    uint64_t repair_ord,
                                    uint8_t* out_wire,
                                    size_t out_cap,
                                    size_t* out_written) noexcept {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t magic = read_handle_magic(enc);
    if (magic == kR4EncMagicTag) {
        return r4_encoder_emit_repair(
            reinterpret_cast<R4Encoder*>(enc), repair_ord, out_wire, out_cap, out_written);
    }
    if (magic == kT32EncMagicTag) {
        return t32_encoder_emit_repair(
            reinterpret_cast<T32Encoder*>(enc), repair_ord, out_wire, out_cap, out_written);
    }
    if (magic == kT64EncMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        return t64_encoder_emit_repair(
            reinterpret_cast<T64Encoder*>(enc), repair_ord, out_wire, out_cap, out_written);
#else
        return SERVAL_STATUS_UNSUPPORTED;
#endif
    }
    if (magic == kUepEncMagicTag) {
        return uep_encoder_emit_repair(
            reinterpret_cast<UepEncoder*>(enc), repair_ord, out_wire, out_cap, out_written);
    }
    return SERVAL_STATUS_INVALID_ARGUMENT;
}

serval_status_t decoder_workspace_bytes(const serval_v2_options_t* opts,
                                        size_t* out_bytes,
                                        bool experimental_enabled) noexcept {
    if (opts == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t st = validate_stream_options(opts, SERVAL_V2_ROLE_DECODER, experimental_enabled);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_R4) {
        return m2_decoder_workspace_bytes(opts, out_bytes);
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T32) {
        return t32_decoder_workspace_bytes(opts, out_bytes);
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_UEP) {
        return uep_decoder_workspace_bytes(opts, out_bytes);
    }
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T64 && experimental_enabled) {
        return t64_decoder_workspace_bytes(opts, out_bytes);
    }
#endif
    *out_bytes = 0u;
    return SERVAL_STATUS_UNSUPPORTED;
}

serval_status_t decoder_create(const serval_v2_options_t* opts,
                               void* workspace,
                               size_t workspace_bytes,
                               serval_stream_v2_decoder_t** out_dec,
                               bool experimental_enabled) noexcept {
    if (opts == nullptr || out_dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_opts{}, sp_out{}, sp_ws{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_dec, sizeof(*out_dec), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (workspace != nullptr) {
        if (!make_span(workspace, workspace_bytes, sp_ws) ||
            spans_overlap(sp_ws, sp_opts) ||
            spans_overlap(sp_ws, sp_out)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    *out_dec = nullptr;
    const serval_status_t st = validate_stream_options(opts, SERVAL_V2_ROLE_DECODER, experimental_enabled);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    if (workspace == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_STATUS_BAD_ALIGNMENT;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_R4) {
        M2Decoder* m2 = nullptr;
        const serval_status_t cst = m2_decoder_create(opts, workspace, workspace_bytes, &m2);
        if (cst != SERVAL_STATUS_OK) {
            return cst;
        }
        *out_dec = reinterpret_cast<serval_stream_v2_decoder_t*>(m2);
        return SERVAL_STATUS_OK;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T32) {
        T32Decoder* t32 = nullptr;
        const serval_status_t cst = t32_decoder_create(opts, workspace, workspace_bytes, &t32);
        if (cst != SERVAL_STATUS_OK) {
            return cst;
        }
        *out_dec = reinterpret_cast<serval_stream_v2_decoder_t*>(t32);
        return SERVAL_STATUS_OK;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_UEP) {
        UepDecoder* uep = nullptr;
        const serval_status_t cst = uep_decoder_create(opts, workspace, workspace_bytes, &uep);
        if (cst != SERVAL_STATUS_OK) {
            return cst;
        }
        *out_dec = reinterpret_cast<serval_stream_v2_decoder_t*>(uep);
        return SERVAL_STATUS_OK;
    }
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T64 && experimental_enabled) {
        T64Decoder* t64 = nullptr;
        const serval_status_t cst = t64_decoder_create(opts, workspace, workspace_bytes, &t64);
        if (cst != SERVAL_STATUS_OK) {
            return cst;
        }
        *out_dec = reinterpret_cast<serval_stream_v2_decoder_t*>(t64);
        return SERVAL_STATUS_OK;
    }
#endif
    return SERVAL_STATUS_UNSUPPORTED;
}

serval_status_t decoder_reset(serval_stream_v2_decoder_t* dec, uint64_t session_epoch) noexcept {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t magic = read_handle_magic(dec);
    if (magic == kM2DecMagicTag) {
        return m2_decoder_reset(reinterpret_cast<M2Decoder*>(dec), session_epoch);
    }
    if (magic == kT32DecMagicTag) {
        return t32_decoder_reset(reinterpret_cast<T32Decoder*>(dec), session_epoch);
    }
    if (magic == kT64DecMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        return t64_decoder_reset(reinterpret_cast<T64Decoder*>(dec), session_epoch);
#else
        return SERVAL_STATUS_UNSUPPORTED;
#endif
    }
    if (magic == kUepDecMagicTag) {
        return uep_decoder_reset(reinterpret_cast<UepDecoder*>(dec), session_epoch);
    }
    return SERVAL_STATUS_INVALID_ARGUMENT;
}

void decoder_destroy(serval_stream_v2_decoder_t* dec) noexcept {
    if (dec == nullptr) {
        return;
    }
    const uint64_t magic = read_handle_magic(dec);
    if (magic == kM2DecMagicTag) {
        m2_decoder_destroy(reinterpret_cast<M2Decoder*>(dec));
    } else if (magic == kT32DecMagicTag) {
        t32_decoder_destroy(reinterpret_cast<T32Decoder*>(dec));
    } else if (magic == kT64DecMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        t64_decoder_destroy(reinterpret_cast<T64Decoder*>(dec));
#endif
    } else if (magic == kUepDecMagicTag) {
        uep_decoder_destroy(reinterpret_cast<UepDecoder*>(dec));
    }
}

serval_status_t decoder_add_source(serval_stream_v2_decoder_t* dec,
                                   uint64_t seq,
                                   const uint8_t* data,
                                   size_t data_bytes) noexcept {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t magic = read_handle_magic(dec);
    if (magic == kM2DecMagicTag) {
        return m2_decoder_add_source(reinterpret_cast<M2Decoder*>(dec), seq, data, data_bytes);
    }
    if (magic == kT32DecMagicTag) {
        return t32_decoder_add_source(reinterpret_cast<T32Decoder*>(dec), seq, data, data_bytes);
    }
    if (magic == kT64DecMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        return t64_decoder_add_source(reinterpret_cast<T64Decoder*>(dec), seq, data, data_bytes);
#else
        return SERVAL_STATUS_UNSUPPORTED;
#endif
    }
    if (magic == kUepDecMagicTag) {
        return uep_decoder_add_source(reinterpret_cast<UepDecoder*>(dec), seq, data, data_bytes);
    }
    return SERVAL_STATUS_INVALID_ARGUMENT;
}

serval_status_t decoder_add_repair(serval_stream_v2_decoder_t* dec,
                                   uint64_t repair_ord,
                                   uint64_t newest_seq,
                                   const uint8_t* wire_data,
                                   size_t wire_bytes) noexcept {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t magic = read_handle_magic(dec);
    if (magic == kM2DecMagicTag) {
        return m2_decoder_add_repair(
            reinterpret_cast<M2Decoder*>(dec), repair_ord, newest_seq, wire_data, wire_bytes);
    }
    if (magic == kT32DecMagicTag) {
        return t32_decoder_add_repair(
            reinterpret_cast<T32Decoder*>(dec), repair_ord, newest_seq, wire_data, wire_bytes);
    }
    if (magic == kT64DecMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        return t64_decoder_add_repair(
            reinterpret_cast<T64Decoder*>(dec), repair_ord, newest_seq, wire_data, wire_bytes);
#else
        return SERVAL_STATUS_UNSUPPORTED;
#endif
    }
    if (magic == kUepDecMagicTag) {
        return uep_decoder_add_repair(
            reinterpret_cast<UepDecoder*>(dec), repair_ord, newest_seq, wire_data, wire_bytes);
    }
    return SERVAL_STATUS_INVALID_ARGUMENT;
}

serval_status_t decoder_pop_recovered(serval_stream_v2_decoder_t* dec,
                                      uint64_t* out_seq,
                                      uint8_t* out_data,
                                      size_t out_cap,
                                      size_t* out_bytes) noexcept {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t magic = read_handle_magic(dec);
    if (magic == kM2DecMagicTag) {
        return m2_decoder_pop_recovered(
            reinterpret_cast<M2Decoder*>(dec), out_seq, out_data, out_cap, out_bytes);
    }
    if (magic == kT32DecMagicTag) {
        return t32_decoder_pop_recovered(
            reinterpret_cast<T32Decoder*>(dec), out_seq, out_data, out_cap, out_bytes);
    }
    if (magic == kT64DecMagicTag) {
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        return t64_decoder_pop_recovered(
            reinterpret_cast<T64Decoder*>(dec), out_seq, out_data, out_cap, out_bytes);
#else
        return SERVAL_STATUS_UNSUPPORTED;
#endif
    }
    if (magic == kUepDecMagicTag) {
        return uep_decoder_pop_recovered(
            reinterpret_cast<UepDecoder*>(dec), out_seq, out_data, out_cap, out_bytes);
    }
    return SERVAL_STATUS_INVALID_ARGUMENT;
}


serval_status_t uep_pack_repair_ord_api(uint32_t ord31,
                                        serval_uep_directive_t directive,
                                        uint8_t custom_span,
                                        uint16_t qwire_cap,
                                        uint64_t* out_repair_ord) noexcept {
    return uep_pack_repair_ord_checked(ord31, directive, custom_span, qwire_cap, out_repair_ord);
}

serval_status_t uep_repair_max_wire_bytes_api(const serval_v2_options_t* opts,
                                              size_t* out_wire_bytes) noexcept {
    return uep_repair_max_wire_bytes(opts, out_wire_bytes);
}

serval_status_t uep_encoder_add_source_api(serval_stream_v2_encoder_t* enc,
                                           uint64_t seq,
                                           serval_uep_tier_t tier,
                                           const uint8_t* data,
                                           size_t data_bytes) noexcept {
    if (enc == nullptr || read_handle_magic(enc) != kUepEncMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return uep_encoder_add_source_tiered(reinterpret_cast<UepEncoder*>(enc), seq, tier, data, data_bytes);
}

serval_status_t uep_encoder_emit_repair_api(serval_stream_v2_encoder_t* enc,
                                            uint32_t ord31,
                                            serval_uep_directive_t directive,
                                            uint8_t custom_span,
                                            uint16_t qwire_cap,
                                            uint8_t* out_wire,
                                            size_t out_cap,
                                            size_t* out_written) noexcept {
    if (enc == nullptr || read_handle_magic(enc) != kUepEncMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return uep_encoder_emit_repair_typed(
        reinterpret_cast<UepEncoder*>(enc), ord31, directive, custom_span, qwire_cap,
        out_wire, out_cap, out_written);
}

serval_status_t uep_decoder_add_source_api(serval_stream_v2_decoder_t* dec,
                                           uint64_t seq,
                                           serval_uep_tier_t tier,
                                           const uint8_t* data,
                                           size_t data_bytes) noexcept {
    if (dec == nullptr || read_handle_magic(dec) != kUepDecMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return uep_decoder_add_source_tiered(reinterpret_cast<UepDecoder*>(dec), seq, tier, data, data_bytes);
}

serval_status_t uep_decoder_add_repair_api(serval_stream_v2_decoder_t* dec,
                                           uint32_t ord31,
                                           uint64_t newest_seq,
                                           const uint8_t* wire_data,
                                           size_t wire_bytes) noexcept {
    if (dec == nullptr || read_handle_magic(dec) != kUepDecMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return uep_decoder_add_repair_typed(
        reinterpret_cast<UepDecoder*>(dec), ord31, newest_seq, wire_data, wire_bytes);
}

serval_status_t uep_decoder_pop_recovered_api(serval_stream_v2_decoder_t* dec,
                                              uint64_t* out_seq,
                                              serval_uep_tier_t* out_tier,
                                              uint8_t* out_data,
                                              size_t out_cap,
                                              size_t* out_bytes) noexcept {
    if (dec == nullptr || read_handle_magic(dec) != kUepDecMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return uep_decoder_pop_recovered_tiered(
        reinterpret_cast<UepDecoder*>(dec), out_seq, out_tier, out_data, out_cap, out_bytes);
}

serval_status_t uep_decoder_stats_api(const serval_stream_v2_decoder_t* dec,
                                      serval_uep_decoder_stats_t* out_stats) noexcept {
    if (dec == nullptr || read_handle_magic(dec) != kUepDecMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return uep_decoder_copy_stats(reinterpret_cast<const UepDecoder*>(dec), out_stats);
}

}  // namespace serval::v2::stream
