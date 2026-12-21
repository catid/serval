// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified Single-Codec Serval Streaming FEC C99 ABI (22 exports, SERVAL_1.0):
//   - Priority (enable_priority == 1): 3-tier UEP over GF(2^8) NormCauchy (W <= 240)
//     with automatic lossless GF(2^8) -> GF(2^32) tail/overflow promotion, or native
//     GF(2^16) 3-tier Cauchy (241 <= W <= 256).
//   - Tiny (enable_priority == 0, max_packet_bytes <= 64, window_packets <= 128):
//     67-byte 1-byte marker shifted-Cauchy T32 with continuous per-endpoint label renewal.
//   - General (all other enable_priority == 0): Hybrid Rolling R4 (up to min(4, E, W)
//     repairs per endpoint on power-of-two profile windows) + deterministic GF(2^32)
//     Cauchy overflow + sticky SERVAL_TAIL + M2-DEC (supporting max_active_erasures <= 16384).

#include "serval/serval.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>

#include "internal/serval_compiler.hpp"
#include "internal/serval_cpuid.hpp"
#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/m2_dec.hpp"
#include "internal/v2_stream/r4_stream.hpp"
#include "internal/v2_stream/t32_stream.hpp"
#include "internal/v2_stream/uep_stream.hpp"

namespace {

using namespace serval::v2;
using namespace serval::v2::stream;

inline constexpr uint64_t kUnifiedEncMagic = 0x53455256454E4331ULL;  // "SERVENC1"
inline constexpr uint64_t kUnifiedDecMagic = 0x5345525644454331ULL;  // "SERVDEC1"

enum class BackendKind : uint8_t {
    General  = 0u,
    Tiny     = 1u,
    Priority = 2u,
};

struct ResolvedConfig {
    BackendKind kind = BackendKind::General;
    InternalStreamOptions v2{};
    size_t coded_bytes = 0u;
    size_t scratch_aligned = 0u;
    bool needs_frame_scratch = false;
    bool has_r4_profile = false;
};

[[nodiscard]] inline bool bad_or_ws_overlap(uintptr_t ws_addr,
                                             uintptr_t ws_end,
                                             const void* ptr,
                                             size_t len) noexcept {
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    if (SERVAL_UNLIKELY(std::numeric_limits<uintptr_t>::max() - p < len)) {
        return true;
    }
    return SERVAL_UNLIKELY(len > 0u && p < ws_end && ws_addr < p + len);
}

[[nodiscard]] serval_status_t resolve_config(const serval_options_t& pub,
                                             uint32_t role,
                                             ResolvedConfig& out) noexcept {
    if (pub.enable_priority > 1u || pub.fixed_size > 1u) {
        return SERVAL_INVALID;
    }
    if (pub.isa != SERVAL_AUTO) {
        if (pub.isa > SERVAL_AVX512_GFNI) {
            return SERVAL_INVALID;
        }
        if (!serval::isa_supported(static_cast<serval::IsaLevel>(pub.isa))) {
            return SERVAL_UNSUPPORTED;
        }
    }

    out = ResolvedConfig{};
    out.v2.role = role;
    out.v2.isa = pub.isa;
    out.v2.w = pub.window_packets;
    out.v2.fixed_size = pub.fixed_size;
    out.v2.session_epoch = pub.epoch;
    std::memcpy(out.v2.code_seed, pub.code_seed, 32u);

    if (pub.enable_priority != 0u) {
        if (pub.window_packets < 16u || pub.window_packets > 256u) {
            return SERVAL_INVALID;
        }
        if (pub.max_packet_bytes == 0u || pub.max_packet_bytes > 16383u) {
            return SERVAL_SIZE;
        }
        const uint32_t u_cap = (pub.max_active_erasures == 0u) ? 64u : pub.max_active_erasures;
        if (u_cap == 0u || u_cap > 256u) {
            return SERVAL_INVALID;
        }
        const uint32_t v_max = std::min<uint32_t>(std::max<uint32_t>(2u * u_cap, 128u), 512u);
        const uint32_t j_cap = (pub.reorder_packets == SERVAL_AUTO) ? 32u : pub.reorder_packets;
        const uint32_t q_cap = (pub.pending_repairs == SERVAL_AUTO) ? 0u : pub.pending_repairs;
        if (j_cap > 64u || q_cap > 64u) {
            return SERVAL_INVALID;
        }

        out.kind = BackendKind::Priority;
        out.v2.profile = SERVAL_WIRE_V2_STREAM_UEP;
        const bool need_gf16 = (pub.window_packets > 240u) ||
                               (pub.window_packets + 2u * q_cap > 240u);
        out.v2.coding_law = need_gf16
                                ? SERVAL_V2_LAW_UEP_GF16_CAUCHY
                                : SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
        out.v2.packet_bytes = pub.max_packet_bytes;
        out.v2.max_source_bytes = pub.max_packet_bytes;
        out.v2.u_cap = u_cap;
        out.v2.v_max = std::max(u_cap, v_max);
        out.v2.reorder_capacity = j_cap;
        out.v2.pending_capacity = q_cap;
        return SERVAL_OK;
    }

    if (pub.max_packet_bytes == 0u) {
        return SERVAL_SIZE;
    }
    if (pub.window_packets == 0u) {
        return SERVAL_INVALID;
    }

    if (pub.max_packet_bytes <= 64u && pub.window_packets <= 128u) {
        const uint32_t u_cap = (pub.max_active_erasures == 0u) ? 32u : pub.max_active_erasures;
        if (u_cap == 0u || u_cap > 128u) {
            return SERVAL_INVALID;
        }
        const uint32_t v_max = std::min<uint32_t>(std::max<uint32_t>(2u * u_cap, 64u), 128u);
        const uint32_t j_cap = (pub.reorder_packets == SERVAL_AUTO) ? 16u : pub.reorder_packets;
        const uint32_t q_cap = (pub.pending_repairs == SERVAL_AUTO) ? 16u : pub.pending_repairs;
        if (j_cap > 64u || q_cap > 64u) {
            return SERVAL_INVALID;
        }

        out.kind = BackendKind::Tiny;
        out.v2.profile = SERVAL_WIRE_V2_STREAM_T32;
        out.v2.coding_law = SERVAL_V2_LAW_DEFAULT;
        out.v2.packet_bytes = 64u;
        out.v2.max_source_bytes = pub.max_packet_bytes;
        out.v2.u_cap = u_cap;
        out.v2.v_max = std::max(u_cap, v_max);
        out.v2.reorder_capacity = j_cap;
        out.v2.pending_capacity = q_cap;
        out.coded_bytes = 64u;
        return SERVAL_OK;
    }

    // General Streaming Mode (Hybrid Rolling R4 + GF(2^32) Cauchy Overflow + M2-DEC)
    if (pub.window_packets > 16384u) {
        return SERVAL_INVALID;
    }
    if (pub.max_packet_bytes > 65536u) {
        return SERVAL_SIZE;
    }
    const uint32_t u_cap = (pub.max_active_erasures == 0u) ? 256u : pub.max_active_erasures;
    if (u_cap == 0u || u_cap > 16384u) {
        return SERVAL_INVALID;
    }
    const uint32_t v_max = std::min<uint32_t>(std::max<uint32_t>(2u * u_cap, u_cap), 32768u);
    const uint32_t j_cap = (pub.reorder_packets == SERVAL_AUTO) ? 64u : pub.reorder_packets;
    const uint32_t q_cap = (pub.pending_repairs == SERVAL_AUTO) ? 64u : pub.pending_repairs;
    if (j_cap > 64u || q_cap > 64u) {
        return SERVAL_INVALID;
    }

    size_t coded_b = 0u;
    uint32_t flags = 0u;
    bool needs_scratch = false;
    if (pub.fixed_size == 0u) {
        coded_b = (static_cast<size_t>(pub.max_packet_bytes) + 4u + 3u) & ~size_t{3u};
        flags |= SERVAL_V2_FLAG_FRAMED_VARLEN;
        needs_scratch = true;
    } else if ((pub.max_packet_bytes & 3u) == 0u) {
        coded_b = static_cast<size_t>(pub.max_packet_bytes);
        needs_scratch = false;
    } else {
        coded_b = (static_cast<size_t>(pub.max_packet_bytes) + 3u) & ~size_t{3u};
        flags |= SERVAL_V2_FLAG_FIXED_PADDED;
        needs_scratch = true;
    }

    size_t scratch_al = 0u;
    if (needs_scratch && !align_up_64(coded_b, scratch_al)) {
        return SERVAL_SIZE;
    }

    R4ProfileParams pp{};
    out.kind = BackendKind::General;
    out.has_r4_profile = r4_get_profile_params(pub.window_packets, pp);
    out.v2.profile = SERVAL_WIRE_V2_STREAM_R4;
    out.v2.coding_law = SERVAL_V2_LAW_DEFAULT;
    out.v2.flags = flags;
    out.v2.packet_bytes = static_cast<uint32_t>(coded_b);
    out.v2.max_source_bytes = pub.max_packet_bytes;
    out.v2.u_cap = u_cap;
    out.v2.v_max = v_max;
    out.v2.reorder_capacity = j_cap;
    out.v2.pending_capacity = q_cap;
    out.coded_bytes = coded_b;
    out.needs_frame_scratch = needs_scratch;
    out.scratch_aligned = scratch_al;
    return SERVAL_OK;
}

}  // namespace

struct alignas(64) serval_encoder {
    // Hot Cache Line 0 (64 B): every field touched on fastpath add_source / emit_repair
    uint64_t magic = 0u;
    R4Encoder* r4 = nullptr;
    uintptr_t ws_addr = 0u;
    uintptr_t ws_end = 0u;
    size_t coded_bytes = 0u;
    uint64_t rolling_next = 0u;
    uint32_t endpoint_rolling_emits = 0u;
    uint32_t cauchy_next = 0u;
    uint32_t window_packets = 0u;
    BackendKind kind = BackendKind::General;
    bool fast_general_fixed = false;
    bool has_rolling = false;
    bool tail_mode = false;

    // Cold Cache Line 1+
    bool needs_frame_scratch = false;
    T32Encoder* t32 = nullptr;
    UepEncoder* uep = nullptr;
    uint8_t* frame_scratch = nullptr;
    void* ws_base = nullptr;
    size_t ws_bytes = 0u;
    serval_options_t pub_opts{};
};
static_assert(offsetof(serval_encoder, tail_mode) < 64u,
              "serval_encoder hot fastpath fields must reside in cache line 0");

struct alignas(64) serval_decoder {
    // Hot Cache Line 0 (< 64 B): every field touched on fastpath add_source / add_repair / pop_recovered
    uint64_t magic = 0u;
    M2Decoder* m2 = nullptr;
    uintptr_t ws_addr = 0u;
    uintptr_t ws_end = 0u;
    size_t coded_bytes = 0u;
    BackendKind kind = BackendKind::General;
    bool fast_general_fixed = false;
    bool has_r4_profile = false;
    bool needs_frame_scratch = false;
    bool m2_fast_empty = true;

    // Cold Cache Line 1+
    T32Decoder* t32 = nullptr;
    UepDecoder* uep = nullptr;
    uint8_t* frame_scratch = nullptr;
    void* ws_base = nullptr;
    size_t ws_bytes = 0u;
    uint64_t expired_count = 0u;
    uint64_t extra_inconsistent = 0u;
    serval_options_t pub_opts{};
};
static_assert(offsetof(serval_decoder, m2_fast_empty) < 64u,
              "serval_decoder hot fastpath fields must reside in cache line 0");

namespace {

[[nodiscard]] serval_status_t compute_enc_total_ws(const ResolvedConfig& cfg,
                                                   size_t& out_hdr_aligned,
                                                   size_t& out_sub_off,
                                                   size_t& out_sub_bytes,
                                                   size_t& out_total) noexcept {
    size_t hdr_al = 0u;
    if (!align_up_64(sizeof(serval_encoder), hdr_al)) {
        return SERVAL_SIZE;
    }
    size_t sub_off = 0u;
    if (!checked_add_sz(hdr_al, cfg.scratch_aligned, sub_off)) {
        return SERVAL_SIZE;
    }
    size_t sub_bytes = 0u;
    serval_status_t st = SERVAL_INVALID;
    if (cfg.kind == BackendKind::General) {
        st = r4_encoder_workspace_bytes(&cfg.v2, &sub_bytes);
    } else if (cfg.kind == BackendKind::Tiny) {
        st = t32_encoder_workspace_bytes(&cfg.v2, &sub_bytes);
    } else {
        st = uep_encoder_workspace_bytes(&cfg.v2, &sub_bytes);
    }
    if (st != SERVAL_OK) {
        return st;
    }
    size_t total = 0u;
    if (!checked_add_sz(sub_off, sub_bytes, total)) {
        return SERVAL_SIZE;
    }
    out_hdr_aligned = hdr_al;
    out_sub_off = sub_off;
    out_sub_bytes = sub_bytes;
    out_total = total;
    return SERVAL_OK;
}

[[nodiscard]] serval_status_t compute_dec_total_ws(const ResolvedConfig& cfg,
                                                   size_t& out_hdr_aligned,
                                                   size_t& out_sub_off,
                                                   size_t& out_sub_bytes,
                                                   size_t& out_total) noexcept {
    size_t hdr_al = 0u;
    if (!align_up_64(sizeof(serval_decoder), hdr_al)) {
        return SERVAL_SIZE;
    }
    size_t sub_off = 0u;
    if (!checked_add_sz(hdr_al, cfg.scratch_aligned, sub_off)) {
        return SERVAL_SIZE;
    }
    size_t sub_bytes = 0u;
    serval_status_t st = SERVAL_INVALID;
    if (cfg.kind == BackendKind::General) {
        st = m2_decoder_workspace_bytes(&cfg.v2, &sub_bytes);
    } else if (cfg.kind == BackendKind::Tiny) {
        st = t32_decoder_workspace_bytes(&cfg.v2, &sub_bytes);
    } else {
        st = uep_decoder_workspace_bytes(&cfg.v2, &sub_bytes);
    }
    if (st != SERVAL_OK) {
        return st;
    }
    size_t total = 0u;
    if (!checked_add_sz(sub_off, sub_bytes, total)) {
        return SERVAL_SIZE;
    }
    out_hdr_aligned = hdr_al;
    out_sub_off = sub_off;
    out_sub_bytes = sub_bytes;
    out_total = total;
    return SERVAL_OK;
}

}  // namespace

extern "C" {

// ============================================================================
// Introspection (4)
// ============================================================================

SERVAL_API const char* SERVAL_CALL serval_version(void) {
    return "1.0.0";
}

SERVAL_API const char* SERVAL_CALL serval_status_string(serval_status_t status) {
    switch (status) {
        case SERVAL_OK:           return "SERVAL_OK";
        case SERVAL_EMPTY:        return "SERVAL_EMPTY";
        case SERVAL_DRAIN:        return "SERVAL_DRAIN";
        case SERVAL_DEFERRED:     return "SERVAL_DEFERRED";
        case SERVAL_DUPLICATE:    return "SERVAL_DUPLICATE";
        case SERVAL_DEPENDENT:    return "SERVAL_DEPENDENT";
        case SERVAL_EXPIRED:      return "SERVAL_EXPIRED";
        case SERVAL_INVALID:      return "SERVAL_INVALID";
        case SERVAL_SIZE:         return "SERVAL_SIZE";
        case SERVAL_ALIGNMENT:    return "SERVAL_ALIGNMENT";
        case SERVAL_CAPACITY:     return "SERVAL_CAPACITY";
        case SERVAL_INCONSISTENT: return "SERVAL_INCONSISTENT";
        case SERVAL_UNSUPPORTED:  return "SERVAL_UNSUPPORTED";
        case SERVAL_EXHAUSTED:    return "SERVAL_EXHAUSTED";
        case SERVAL_NO_MEMORY:    return "SERVAL_NO_MEMORY";
        default:                  return "SERVAL_UNKNOWN_STATUS";
    }
}

SERVAL_API serval_isa_t SERVAL_CALL serval_active_isa(void) {
    return static_cast<serval_isa_t>(serval::detail::active_isa_level());
}

SERVAL_API int32_t SERVAL_CALL serval_isa_supported(serval_isa_t isa) {
    if (isa > SERVAL_AVX512_GFNI) {
        return 0;
    }
    return serval::isa_supported(static_cast<serval::IsaLevel>(isa)) ? 1 : 0;
}

// ============================================================================
// Configuration & Sizing (3)
// ============================================================================

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_workspace_bytes(
    const serval_options_t* opts,
    size_t* out_bytes) {
    if (opts == nullptr || out_bytes == nullptr) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_INVALID;
    }
    *out_bytes = 0u;
    ResolvedConfig cfg{};
    const serval_status_t rst = resolve_config(*opts, SERVAL_V2_ROLE_ENCODER, cfg);
    if (rst != SERVAL_OK) {
        return rst;
    }
    size_t hdr_al = 0u, sub_off = 0u, sub_b = 0u, total = 0u;
    const serval_status_t wst = compute_enc_total_ws(cfg, hdr_al, sub_off, sub_b, total);
    if (wst != SERVAL_OK) {
        return wst;
    }
    *out_bytes = total;
    return SERVAL_OK;
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_workspace_bytes(
    const serval_options_t* opts,
    size_t* out_bytes) {
    if (opts == nullptr || out_bytes == nullptr) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_INVALID;
    }
    *out_bytes = 0u;
    ResolvedConfig cfg{};
    const serval_status_t rst = resolve_config(*opts, SERVAL_V2_ROLE_DECODER, cfg);
    if (rst != SERVAL_OK) {
        return rst;
    }
    size_t hdr_al = 0u, sub_off = 0u, sub_b = 0u, total = 0u;
    const serval_status_t wst = compute_dec_total_ws(cfg, hdr_al, sub_off, sub_b, total);
    if (wst != SERVAL_OK) {
        return wst;
    }
    *out_bytes = total;
    return SERVAL_OK;
}

SERVAL_API serval_status_t SERVAL_CALL serval_repair_max_bytes(
    const serval_options_t* opts,
    size_t* out_bytes) {
    if (opts == nullptr || out_bytes == nullptr) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_INVALID;
    }
    *out_bytes = 0u;
    ResolvedConfig cfg{};
    const serval_status_t rst = resolve_config(*opts, SERVAL_V2_ROLE_UNSPECIFIED, cfg);
    if (rst != SERVAL_OK) {
        return rst;
    }
    if (cfg.kind == BackendKind::General) {
        *out_bytes = 8u + cfg.coded_bytes;
        return SERVAL_OK;
    }
    if (cfg.kind == BackendKind::Tiny) {
        *out_bytes = kT32WireBytes;
        return SERVAL_OK;
    }
    return uep_repair_max_wire_bytes(&cfg.v2, out_bytes);
}

// ============================================================================
// Encoder (6)
// ============================================================================

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_create(
    const serval_options_t* opts,
    void* workspace,
    size_t workspace_bytes,
    serval_encoder_t** out_enc) {
    if (opts == nullptr || out_enc == nullptr) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_opts{}, sp_out{}, sp_ws{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_enc, sizeof(*out_enc), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_INVALID;
    }
    if (workspace != nullptr) {
        if (!make_span(workspace, workspace_bytes, sp_ws) ||
            spans_overlap(sp_ws, sp_opts) ||
            spans_overlap(sp_ws, sp_out)) {
            return SERVAL_INVALID;
        }
    }
    *out_enc = nullptr;
    if (workspace == nullptr) {
        return SERVAL_INVALID;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_ALIGNMENT;
    }

    ResolvedConfig cfg{};
    const serval_status_t rst = resolve_config(*opts, SERVAL_V2_ROLE_ENCODER, cfg);
    if (rst != SERVAL_OK) {
        return rst;
    }
    size_t hdr_al = 0u, sub_off = 0u, sub_b = 0u, total = 0u;
    const serval_status_t wst = compute_enc_total_ws(cfg, hdr_al, sub_off, sub_b, total);
    if (wst != SERVAL_OK) {
        return wst;
    }
    if (workspace_bytes < total) {
        return SERVAL_SIZE;
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* enc = ::new (static_cast<void*>(base)) serval_encoder{};
    enc->magic = 0u;
    enc->kind = cfg.kind;
    enc->needs_frame_scratch = cfg.needs_frame_scratch;
    enc->has_rolling = cfg.has_r4_profile;
    enc->tail_mode = false;
    enc->fast_general_fixed = (cfg.kind == BackendKind::General && !cfg.needs_frame_scratch && opts->enable_priority == 0u && opts->fixed_size != 0u);
    enc->endpoint_rolling_emits = 0u;
    enc->cauchy_next = 0u;
    enc->rolling_next = 0u;
    enc->pub_opts = *opts;
    enc->window_packets = opts->window_packets;
    enc->ws_base = workspace;
    enc->ws_bytes = workspace_bytes;
    enc->ws_addr = reinterpret_cast<uintptr_t>(workspace);
    enc->ws_end = enc->ws_addr + workspace_bytes;
    enc->frame_scratch = cfg.needs_frame_scratch ? (base + hdr_al) : nullptr;
    enc->coded_bytes = cfg.coded_bytes;

    void* sub_ws = base + sub_off;
    const size_t sub_ws_cap = workspace_bytes - sub_off;
    serval_status_t cst = SERVAL_INVALID;
    if (cfg.kind == BackendKind::General) {
        cst = r4_encoder_create(&cfg.v2, sub_ws, sub_ws_cap, &enc->r4);
    } else if (cfg.kind == BackendKind::Tiny) {
        cst = t32_encoder_create(&cfg.v2, sub_ws, sub_ws_cap, &enc->t32);
    } else {
        cst = uep_encoder_create(&cfg.v2, sub_ws, sub_ws_cap, &enc->uep);
    }
    if (cst != SERVAL_OK) {
        return cst;
    }
    enc->magic = kUnifiedEncMagic;
    *out_enc = enc;
    return SERVAL_OK;
}

SERVAL_API void SERVAL_CALL serval_encoder_destroy(serval_encoder_t* enc) {
    if (enc == nullptr || enc->magic != kUnifiedEncMagic) {
        return;
    }
    if (enc->kind == BackendKind::General) {
        r4_encoder_destroy(enc->r4);
    } else if (enc->kind == BackendKind::Tiny) {
        t32_encoder_destroy(enc->t32);
    } else {
        uep_encoder_destroy(enc->uep);
    }
    enc->magic = 0u;
    enc->ws_base = nullptr;
    enc->ws_bytes = 0u;
}

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_reset(
    serval_encoder_t* enc,
    uint64_t epoch) {
    if (enc == nullptr || enc->magic != kUnifiedEncMagic) {
        return SERVAL_INVALID;
    }
    serval_status_t st = SERVAL_INVALID;
    if (enc->kind == BackendKind::General) {
        st = r4_encoder_reset(enc->r4, epoch);
    } else if (enc->kind == BackendKind::Tiny) {
        st = t32_encoder_reset(enc->t32, epoch);
    } else {
        st = uep_encoder_reset(enc->uep, epoch);
    }
    if (st == SERVAL_OK) {
        if (enc->pub_opts.epoch != epoch) enc->pub_opts.epoch = epoch;
        enc->tail_mode = false;
        enc->endpoint_rolling_emits = 0u;
        enc->cauchy_next = 0u;
        enc->rolling_next = 0u;
    }
    return st;
}

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_add_source(
    serval_encoder_t* enc,
    uint64_t seq,
    serval_priority_t priority,
    const uint8_t* data,
    size_t bytes) {
    if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kUnifiedEncMagic)) {
        return SERVAL_INVALID;
    }
    if (SERVAL_LIKELY(enc->fast_general_fixed)) {
        if (SERVAL_UNLIKELY(priority != SERVAL_HIGH)) {
            return (priority > SERVAL_LOW) ? SERVAL_INVALID : SERVAL_UNSUPPORTED;
        }
        if (SERVAL_UNLIKELY(data == nullptr || bad_or_ws_overlap(enc->ws_addr, enc->ws_end, data, bytes))) {
            return SERVAL_INVALID;
        }
        if (SERVAL_UNLIKELY(bytes != enc->coded_bytes)) {
            return SERVAL_SIZE;
        }
        const serval_status_t st = r4_encoder_add_source(enc->r4, seq, data, bytes);
        if (SERVAL_LIKELY(st == SERVAL_OK)) {
            if (enc->endpoint_rolling_emits != 0u) {
                enc->endpoint_rolling_emits = 0u;
            }
            if (enc->cauchy_next != 0u) {
                enc->cauchy_next = 0u;
            }
            if (enc->tail_mode) {
                enc->tail_mode = false;
            }
        }
        return st;
    }
    if (priority > SERVAL_LOW) {
        return SERVAL_INVALID;
    }
    if (enc->pub_opts.enable_priority == 0u && priority != SERVAL_HIGH) {
        return SERVAL_UNSUPPORTED;
    }
    if (bytes > 0u && data == nullptr) {
        return SERVAL_INVALID;
    }
    if (bytes > 0u && SERVAL_UNLIKELY(bad_or_ws_overlap(enc->ws_addr, enc->ws_end, data, bytes))) {
        return SERVAL_INVALID;
    }
    if (enc->pub_opts.fixed_size != 0u) {
        if (bytes != static_cast<size_t>(enc->pub_opts.max_packet_bytes)) {
            return SERVAL_SIZE;
        }
    } else if (bytes > static_cast<size_t>(enc->pub_opts.max_packet_bytes)) {
        return SERVAL_SIZE;
    }

    if (enc->kind == BackendKind::Tiny) {
        return t32_encoder_add_source(enc->t32, seq, data, bytes);
    }
    if (enc->kind == BackendKind::Priority) {
        return uep_encoder_add_source(enc->uep, seq, priority, data, bytes);
    }

    const uint8_t* coded_ptr = data;
    if (enc->needs_frame_scratch) {
        if (enc->pub_opts.fixed_size == 0u) {
            store_le32(enc->frame_scratch, static_cast<uint32_t>(bytes));
            if (bytes > 0u) {
                std::memcpy(enc->frame_scratch + 4u, data, bytes);
            }
            const size_t used = 4u + bytes;
            if (used < enc->coded_bytes) {
                std::memset(enc->frame_scratch + used, 0, enc->coded_bytes - used);
            }
        } else {
            if (bytes > 0u) {
                std::memcpy(enc->frame_scratch, data, bytes);
            }
            if (bytes < enc->coded_bytes) {
                std::memset(enc->frame_scratch + bytes, 0, enc->coded_bytes - bytes);
            }
        }
        coded_ptr = enc->frame_scratch;
    }

    const serval_status_t st =
        r4_encoder_add_source(enc->r4, seq, coded_ptr, enc->coded_bytes);
    if (st == SERVAL_OK) {
        enc->endpoint_rolling_emits = 0u;
        enc->cauchy_next = 0u;
        enc->tail_mode = false;
    }
    return st;
}

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_emit_repair(
    serval_encoder_t* enc,
    serval_request_t request,
    uint8_t* dst,
    size_t capacity,
    serval_frame_t* out_frame) {
    if (enc == nullptr || enc->magic != kUnifiedEncMagic || out_frame == nullptr) {
        return SERVAL_INVALID;
    }
    if (capacity > 0u && dst == nullptr) {
        return SERVAL_INVALID;
    }
    if (SERVAL_UNLIKELY(bad_or_ws_overlap(enc->ws_addr, enc->ws_end, out_frame, sizeof(*out_frame)))) {
        return SERVAL_INVALID;
    }
    if (capacity > 0u) {
        const uintptr_t dp = reinterpret_cast<uintptr_t>(dst);
        const uintptr_t fp = reinterpret_cast<uintptr_t>(out_frame);
        if (SERVAL_UNLIKELY(bad_or_ws_overlap(enc->ws_addr, enc->ws_end, dst, capacity) ||
                             (dp < fp + sizeof(*out_frame) && fp < dp + capacity))) {
            return SERVAL_INVALID;
        }
    }
    out_frame->end = 0u;
    out_frame->bytes = 0u;

    if (SERVAL_UNLIKELY(request.scope > SERVAL_TAIL)) {
        return SERVAL_INVALID;
    }
    if (SERVAL_LIKELY(enc->fast_general_fixed)) {
        if (SERVAL_UNLIKELY(request.span != 0u || request.max_source_bytes != 0u ||
                             request.scope == SERVAL_HIGH_ONLY || request.scope == SERVAL_HIGH_MED)) {
            return SERVAL_UNSUPPORTED;
        }
        const uint64_t sc = r4_encoder_source_count(enc->r4);
        if (SERVAL_UNLIKELY(sc == 0u)) {
            return SERVAL_EMPTY;
        }
        const size_t wire_len = 8u + enc->coded_bytes;
        if (SERVAL_UNLIKELY(dst == nullptr || capacity < wire_len)) {
            out_frame->end = sc;
            out_frame->bytes = wire_len;
            return SERVAL_SIZE;
        }
        const bool want_tail = enc->tail_mode || (request.scope == SERVAL_TAIL);
        const uint32_t max_rolling_here = static_cast<uint32_t>(
            std::min<uint64_t>(4u, std::min<uint64_t>(sc, enc->window_packets)));
        const bool use_rolling =
            enc->has_rolling && !want_tail &&
            (enc->endpoint_rolling_emits < max_rolling_here) &&
            (enc->rolling_next < (uint64_t{1u} << 63u));
        if (SERVAL_LIKELY(use_rolling)) {
            const uint64_t ord = enc->rolling_next;
            size_t body_wr = 0u;
            const serval_status_t st =
                r4_encoder_emit_repair(enc->r4, ord, dst + 8u, capacity - 8u, &body_wr);
            if (SERVAL_UNLIKELY(st != SERVAL_OK)) {
                return st;
            }
            store_be64(dst, ord);
            ++enc->rolling_next;
            ++enc->endpoint_rolling_emits;
        } else {
            if (SERVAL_UNLIKELY(enc->cauchy_next >= 0x80000000u)) {
                return SERVAL_EXHAUSTED;
            }
            const uint32_t ck = enc->cauchy_next;
            const serval_status_t st =
                r4_encoder_emit_cauchy_overflow(enc->r4, ck, dst + 8u, capacity - 8u);
            if (SERVAL_UNLIKELY(st != SERVAL_OK)) {
                return st;
            }
            store_be64(dst, (uint64_t{1u} << 63u) | static_cast<uint64_t>(ck));
            ++enc->cauchy_next;
            enc->tail_mode = true;
        }
        out_frame->end = sc;
        out_frame->bytes = wire_len;
        return SERVAL_OK;
    }
    if (enc->pub_opts.enable_priority == 0u) {
        if (request.span != 0u || request.max_source_bytes != 0u ||
            request.scope == SERVAL_HIGH_ONLY || request.scope == SERVAL_HIGH_MED) {
            return SERVAL_UNSUPPORTED;
        }
    }

    if (enc->kind == BackendKind::Priority) {
        const uint64_t sc = uep_encoder_source_count(enc->uep);
        if (sc == 0u) {
            return SERVAL_EMPTY;
        }
        size_t written = 0u;
        const serval_status_t st =
            uep_encoder_emit_request(enc->uep, &request, dst, capacity, &written);
        if (st == SERVAL_OK || st == SERVAL_SIZE) {
            out_frame->end = sc;
            out_frame->bytes = written;
        }
        return st;
    }

    if (enc->kind == BackendKind::Tiny) {
        const uint64_t sc = t32_encoder_source_count(enc->t32);
        if (sc == 0u) {
            return SERVAL_EMPTY;
        }
        if (dst == nullptr || capacity < kT32WireBytes) {
            out_frame->end = sc;
            out_frame->bytes = kT32WireBytes;
            return SERVAL_SIZE;
        }
        size_t written = 0u;
        const serval_status_t st =
            t32_encoder_emit_next_repair(enc->t32, dst, capacity, &written);
        if (st == SERVAL_OK) {
            out_frame->end = sc;
            out_frame->bytes = written;
        }
        return st;
    }

    // General Hybrid Rolling R4 + GF(2^32) Cauchy Overflow
    const uint64_t sc = r4_encoder_source_count(enc->r4);
    if (sc == 0u) {
        return SERVAL_EMPTY;
    }
    const size_t wire_len = 8u + enc->coded_bytes;
    if (dst == nullptr || capacity < wire_len) {
        out_frame->end = sc;
        out_frame->bytes = wire_len;
        return SERVAL_SIZE;
    }

    const bool want_tail = enc->tail_mode || (request.scope == SERVAL_TAIL);
    const uint32_t max_rolling_here = static_cast<uint32_t>(
        std::min<uint64_t>(4u, std::min<uint64_t>(sc, enc->pub_opts.window_packets)));
    const bool use_rolling =
        enc->has_rolling && !want_tail &&
        (enc->endpoint_rolling_emits < max_rolling_here) &&
        (enc->rolling_next < (uint64_t{1u} << 63u));

    if (use_rolling) {
        const uint64_t ord = enc->rolling_next;
        size_t body_wr = 0u;
        const serval_status_t st =
            r4_encoder_emit_repair(enc->r4, ord, dst + 8u, capacity - 8u, &body_wr);
        if (st != SERVAL_OK) {
            return st;
        }
        store_be64(dst, ord);
        ++enc->rolling_next;
        ++enc->endpoint_rolling_emits;
    } else {
        if (enc->cauchy_next >= 0x80000000u) {
            return SERVAL_EXHAUSTED;
        }
        const uint32_t ck = enc->cauchy_next;
        const serval_status_t st =
            r4_encoder_emit_cauchy_overflow(enc->r4, ck, dst + 8u, capacity - 8u);
        if (st != SERVAL_OK) {
            return st;
        }
        if (request.scope == SERVAL_TAIL) {
            enc->tail_mode = true;
        }
        store_be64(dst, (uint64_t{1u} << 63u) | static_cast<uint64_t>(ck));
        ++enc->cauchy_next;
    }

    out_frame->end = sc;
    out_frame->bytes = wire_len;
    return SERVAL_OK;
}

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_emit_repair_batch(
    serval_encoder_t* enc,
    serval_request_t request,
    uint8_t* dst,
    size_t capacity,
    size_t stride,
    serval_frame_t* out_frames,
    size_t count,
    size_t* out_done) {
    if (enc == nullptr || enc->magic != kUnifiedEncMagic || out_done == nullptr) {
        return SERVAL_INVALID;
    }
    if ((count > 0u && out_frames == nullptr) || (capacity > 0u && dst == nullptr)) {
        return SERVAL_INVALID;
    }
    size_t frames_bytes = 0u;
    if (!checked_mul_sz(count, sizeof(serval_frame_t), frames_bytes)) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_ws{}, sp_done{}, sp_fr{}, sp_dst{};
    if (!make_span(enc->ws_base, enc->ws_bytes, sp_ws) ||
        !make_span(out_done, sizeof(*out_done), sp_done) ||
        !make_span(out_frames, frames_bytes, sp_fr) ||
        !make_span(dst, capacity, sp_dst) ||
        spans_overlap(sp_ws, sp_done) ||
        spans_overlap(sp_ws, sp_fr) ||
        spans_overlap(sp_ws, sp_dst) ||
        spans_overlap(sp_done, sp_fr) ||
        spans_overlap(sp_done, sp_dst) ||
        spans_overlap(sp_fr, sp_dst)) {
        return SERVAL_INVALID;
    }
    *out_done = 0u;
    if (count == 0u) {
        return SERVAL_OK;
    }
    if (stride == 0u || dst == nullptr) {
        return SERVAL_SIZE;
    }
    size_t last_off = 0u;
    if (!checked_mul_sz(count - 1u, stride, last_off) || last_off >= capacity) {
        return SERVAL_SIZE;
    }

    for (size_t i = 0u; i < count; ++i) {
        const size_t off = i * stride;
        const size_t rem = capacity - off;
        const size_t slot_cap = (i + 1u < count) ? std::min(stride, rem) : rem;
        const serval_status_t st =
            serval_encoder_emit_repair(enc, request, dst + off, slot_cap, &out_frames[i]);
        if (st != SERVAL_OK) {
            return st;
        }
        *out_done = i + 1u;
    }
    return SERVAL_OK;
}

// ============================================================================
// Decoder (9)
// ============================================================================

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_create(
    const serval_options_t* opts,
    void* workspace,
    size_t workspace_bytes,
    serval_decoder_t** out_dec) {
    if (opts == nullptr || out_dec == nullptr) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_opts{}, sp_out{}, sp_ws{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_dec, sizeof(*out_dec), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_INVALID;
    }
    if (workspace != nullptr) {
        if (!make_span(workspace, workspace_bytes, sp_ws) ||
            spans_overlap(sp_ws, sp_opts) ||
            spans_overlap(sp_ws, sp_out)) {
            return SERVAL_INVALID;
        }
    }
    *out_dec = nullptr;
    if (workspace == nullptr) {
        return SERVAL_INVALID;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_ALIGNMENT;
    }

    ResolvedConfig cfg{};
    const serval_status_t rst = resolve_config(*opts, SERVAL_V2_ROLE_DECODER, cfg);
    if (rst != SERVAL_OK) {
        return rst;
    }
    size_t hdr_al = 0u, sub_off = 0u, sub_b = 0u, total = 0u;
    const serval_status_t wst = compute_dec_total_ws(cfg, hdr_al, sub_off, sub_b, total);
    if (wst != SERVAL_OK) {
        return wst;
    }
    if (workspace_bytes < total) {
        return SERVAL_SIZE;
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* dec = ::new (static_cast<void*>(base)) serval_decoder{};
    dec->magic = 0u;
    dec->kind = cfg.kind;
    dec->needs_frame_scratch = cfg.needs_frame_scratch;
    dec->has_r4_profile = cfg.has_r4_profile;
    dec->fast_general_fixed = (cfg.kind == BackendKind::General && !cfg.needs_frame_scratch && opts->enable_priority == 0u && opts->fixed_size != 0u && cfg.has_r4_profile);
    dec->pub_opts = *opts;
    dec->ws_base = workspace;
    dec->ws_bytes = workspace_bytes;
    dec->ws_addr = reinterpret_cast<uintptr_t>(workspace);
    dec->ws_end = dec->ws_addr + workspace_bytes;
    dec->frame_scratch = cfg.needs_frame_scratch ? (base + hdr_al) : nullptr;
    dec->coded_bytes = cfg.coded_bytes;
    dec->expired_count = 0u;
    dec->extra_inconsistent = 0u;

    void* sub_ws = base + sub_off;
    const size_t sub_ws_cap = workspace_bytes - sub_off;
    serval_status_t cst = SERVAL_INVALID;
    if (cfg.kind == BackendKind::General) {
        cst = m2_decoder_create(&cfg.v2, sub_ws, sub_ws_cap, &dec->m2);
    } else if (cfg.kind == BackendKind::Tiny) {
        cst = t32_decoder_create(&cfg.v2, sub_ws, sub_ws_cap, &dec->t32);
    } else {
        cst = uep_decoder_create(&cfg.v2, sub_ws, sub_ws_cap, &dec->uep);
    }
    if (cst != SERVAL_OK) {
        return cst;
    }
    dec->m2_fast_empty = (cfg.kind == BackendKind::General) && m2_decoder_is_fast_empty(dec->m2);
    dec->magic = kUnifiedDecMagic;
    *out_dec = dec;
    return SERVAL_OK;
}

SERVAL_API void SERVAL_CALL serval_decoder_destroy(serval_decoder_t* dec) {
    if (dec == nullptr || dec->magic != kUnifiedDecMagic) {
        return;
    }
    if (dec->kind == BackendKind::General) {
        m2_decoder_destroy(dec->m2);
    } else if (dec->kind == BackendKind::Tiny) {
        t32_decoder_destroy(dec->t32);
    } else {
        uep_decoder_destroy(dec->uep);
    }
    dec->magic = 0u;
    dec->ws_base = nullptr;
    dec->ws_bytes = 0u;
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_reset(
    serval_decoder_t* dec,
    uint64_t epoch) {
    if (dec == nullptr || dec->magic != kUnifiedDecMagic) {
        return SERVAL_INVALID;
    }
    serval_status_t st = SERVAL_INVALID;
    if (dec->kind == BackendKind::General) {
        st = m2_decoder_reset(dec->m2, epoch);
        dec->m2_fast_empty = m2_decoder_is_fast_empty(dec->m2);
    } else if (dec->kind == BackendKind::Tiny) {
        st = t32_decoder_reset(dec->t32, epoch);
    } else {
        st = uep_decoder_reset(dec->uep, epoch);
    }
    if (st == SERVAL_OK) {
        if (dec->pub_opts.epoch != epoch) dec->pub_opts.epoch = epoch;
        dec->expired_count = 0u;
        dec->extra_inconsistent = 0u;
    }
    return st;
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_source(
    serval_decoder_t* dec,
    uint64_t seq,
    serval_priority_t priority,
    const uint8_t* data,
    size_t bytes) {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kUnifiedDecMagic)) {
        return SERVAL_INVALID;
    }
    if (SERVAL_LIKELY(dec->fast_general_fixed)) {
        if (SERVAL_UNLIKELY(priority != SERVAL_HIGH)) {
            return (priority > SERVAL_LOW) ? SERVAL_INVALID : SERVAL_UNSUPPORTED;
        }
        if (SERVAL_UNLIKELY(data == nullptr || bad_or_ws_overlap(dec->ws_addr, dec->ws_end, data, bytes))) {
            return SERVAL_INVALID;
        }
        if (SERVAL_UNLIKELY(bytes != dec->coded_bytes)) {
            return SERVAL_SIZE;
        }
        const serval_status_t st =
            m2_decoder_add_source_fast(dec->m2, seq, data, dec->m2_fast_empty);
        if (SERVAL_UNLIKELY(st == SERVAL_EXPIRED)) {
            ++dec->expired_count;
        }
        return st;
    }
    if (priority > SERVAL_LOW) {
        return SERVAL_INVALID;
    }
    if (dec->pub_opts.enable_priority == 0u && priority != SERVAL_HIGH) {
        return SERVAL_UNSUPPORTED;
    }
    if (bytes > 0u && data == nullptr) {
        return SERVAL_INVALID;
    }
    if (bytes > 0u && SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, data, bytes))) {
        return SERVAL_INVALID;
    }
    if (dec->pub_opts.fixed_size != 0u) {
        if (bytes != static_cast<size_t>(dec->pub_opts.max_packet_bytes)) {
            return SERVAL_SIZE;
        }
    } else if (bytes > static_cast<size_t>(dec->pub_opts.max_packet_bytes)) {
        return SERVAL_SIZE;
    }

    serval_status_t st = SERVAL_INVALID;
    if (dec->kind == BackendKind::Tiny) {
        st = t32_decoder_add_source(dec->t32, seq, data, bytes);
    } else if (dec->kind == BackendKind::Priority) {
        st = uep_decoder_add_source(dec->uep, seq, priority, data, bytes);
    } else {
        const uint8_t* coded_ptr = data;
        if (dec->needs_frame_scratch) {
            if (dec->pub_opts.fixed_size == 0u) {
                store_le32(dec->frame_scratch, static_cast<uint32_t>(bytes));
                if (bytes > 0u) {
                    std::memcpy(dec->frame_scratch + 4u, data, bytes);
                }
                const size_t used = 4u + bytes;
                if (used < dec->coded_bytes) {
                    std::memset(dec->frame_scratch + used, 0, dec->coded_bytes - used);
                }
            } else {
                if (bytes > 0u) {
                    std::memcpy(dec->frame_scratch, data, bytes);
                }
                if (bytes < dec->coded_bytes) {
                    std::memset(dec->frame_scratch + bytes, 0, dec->coded_bytes - bytes);
                }
            }
            coded_ptr = dec->frame_scratch;
        }
        st = m2_decoder_add_source(dec->m2, seq, coded_ptr, dec->coded_bytes);
        dec->m2_fast_empty = m2_decoder_is_fast_empty(dec->m2);
    }
    if (st == SERVAL_EXPIRED && dec->kind != BackendKind::Priority) {
        ++dec->expired_count;
    }
    return st;
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_repair(
    serval_decoder_t* dec,
    uint64_t end,
    const uint8_t* wire,
    size_t bytes) {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kUnifiedDecMagic ||
                         wire == nullptr || end == 0u)) {
        return SERVAL_INVALID;
    }
    if (SERVAL_LIKELY(dec->fast_general_fixed)) {
        if (SERVAL_UNLIKELY(bytes != 8u + dec->coded_bytes)) {
            return SERVAL_SIZE;
        }
        if (SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, wire, bytes))) {
            return SERVAL_INVALID;
        }
        const uint64_t tagged_id = load_be64(wire);
        if (SERVAL_UNLIKELY((tagged_id >> 63u) != 0u &&
                             (tagged_id & 0x7FFFFFFF80000000ULL) != 0u)) {
            ++dec->extra_inconsistent;
            return SERVAL_INCONSISTENT;
        }
        const serval_status_t st =
            m2_decoder_add_repair_fast_fixed(dec->m2, tagged_id, end - 1u, wire + 8u, dec->m2_fast_empty);
        if (SERVAL_UNLIKELY(st == SERVAL_EXPIRED)) {
            ++dec->expired_count;
        }
        return st;
    }
    if (bytes == 0u) {
        return SERVAL_SIZE;
    }
    if (SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, wire, bytes))) {
        return SERVAL_INVALID;
    }

    const uint64_t newest_seq = end - 1u;
    serval_status_t st = SERVAL_INVALID;
    if (dec->kind == BackendKind::Tiny) {
        st = t32_decoder_add_repair_wire(dec->t32, newest_seq, wire, bytes);
    } else if (dec->kind == BackendKind::Priority) {
        st = uep_decoder_add_repair_wire(dec->uep, newest_seq, wire, bytes);
    } else {
        const size_t expected_wire = 8u + dec->coded_bytes;
        if (bytes != expected_wire) {
            return SERVAL_SIZE;
        }
        const uint64_t tagged_id = load_be64(wire);
        const bool is_cauchy = (tagged_id >> 63u) != 0u;
        if (is_cauchy) {
            if ((tagged_id & 0x7FFFFFFF80000000ULL) != 0u) {
                ++dec->extra_inconsistent;
                return SERVAL_INCONSISTENT;
            }
        } else if (!dec->has_r4_profile) {
            ++dec->extra_inconsistent;
            return SERVAL_INCONSISTENT;
        }
        st = m2_decoder_add_repair(dec->m2, tagged_id, newest_seq, wire + 8u, dec->coded_bytes);
        dec->m2_fast_empty = m2_decoder_is_fast_empty(dec->m2);
    }
    if (st == SERVAL_EXPIRED && dec->kind != BackendKind::Priority) {
        ++dec->expired_count;
    }
    return st;
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_repair_batch(
    serval_decoder_t* dec,
    const uint8_t* src,
    size_t capacity,
    size_t stride,
    const serval_frame_t* frames,
    size_t count,
    size_t* out_done) {
    if (dec == nullptr || dec->magic != kUnifiedDecMagic || out_done == nullptr) {
        return SERVAL_INVALID;
    }
    if ((count > 0u && frames == nullptr) || (capacity > 0u && src == nullptr)) {
        return SERVAL_INVALID;
    }
    size_t frames_bytes = 0u;
    if (!checked_mul_sz(count, sizeof(serval_frame_t), frames_bytes)) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_ws{}, sp_done{}, sp_fr{}, sp_src{};
    if (!make_span(dec->ws_base, dec->ws_bytes, sp_ws) ||
        !make_span(out_done, sizeof(*out_done), sp_done) ||
        !make_span(frames, frames_bytes, sp_fr) ||
        !make_span(src, capacity, sp_src) ||
        spans_overlap(sp_ws, sp_done) ||
        spans_overlap(sp_ws, sp_fr) ||
        spans_overlap(sp_ws, sp_src) ||
        spans_overlap(sp_done, sp_fr) ||
        spans_overlap(sp_done, sp_src)) {
        return SERVAL_INVALID;
    }
    *out_done = 0u;
    if (count == 0u) {
        return SERVAL_OK;
    }
    if (stride == 0u || src == nullptr) {
        return SERVAL_SIZE;
    }
    size_t last_off = 0u;
    if (!checked_mul_sz(count - 1u, stride, last_off) || last_off > capacity) {
        return SERVAL_SIZE;
    }

    for (size_t i = 0u; i < count; ++i) {
        const size_t off = i * stride;
        const size_t rem = capacity - off;
        const size_t slot_lim = (i + 1u < count) ? std::min(stride, rem) : rem;
        if (frames[i].bytes > slot_lim) {
            return SERVAL_SIZE;
        }
        const serval_status_t st =
            serval_decoder_add_repair(dec, frames[i].end, src + off, frames[i].bytes);
        if (st == SERVAL_OK ||
            st == SERVAL_DEFERRED ||
            st == SERVAL_DUPLICATE ||
            st == SERVAL_DEPENDENT ||
            st == SERVAL_EXPIRED) {
            *out_done = i + 1u;
            continue;
        }
        return st;
    }
    return SERVAL_OK;
}

namespace {

[[nodiscard]] SERVAL_NOINLINE serval_status_t pop_recovered_non_general(
    serval_decoder_t* dec,
    uint8_t* dst,
    size_t capacity,
    serval_packet_t* out_packet) noexcept {
    uint64_t seq = 0u;
    size_t bytes = 0u;
    serval_priority_t pri = SERVAL_HIGH;
    serval_status_t st = SERVAL_EMPTY;
    if (dec->kind == BackendKind::Tiny) {
        st = t32_decoder_pop_recovered(dec->t32, &seq, &pri, dst, capacity, &bytes);
    } else {
        st = uep_decoder_pop_recovered(dec->uep, &seq, &pri, dst, capacity, &bytes);
    }

    if (st == SERVAL_OK || st == SERVAL_SIZE) {
        out_packet->seq = seq;
        out_packet->bytes = bytes;
        out_packet->priority = pri;
    } else {
        out_packet->seq = 0u;
        out_packet->bytes = 0u;
        out_packet->priority = SERVAL_HIGH;
    }
    return st;
}

}  // namespace

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_pop_recovered(
    serval_decoder_t* dec,
    uint8_t* dst,
    size_t capacity,
    serval_packet_t* out_packet) {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kUnifiedDecMagic || out_packet == nullptr)) {
        return SERVAL_INVALID;
    }
    if (SERVAL_UNLIKELY(capacity > 0u && dst == nullptr)) {
        return SERVAL_INVALID;
    }
    if (SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, out_packet, sizeof(*out_packet)))) {
        return SERVAL_INVALID;
    }
    if (SERVAL_LIKELY(capacity > 0u)) {
        const uintptr_t dp = reinterpret_cast<uintptr_t>(dst);
        const uintptr_t pp = reinterpret_cast<uintptr_t>(out_packet);
        if (SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, dst, capacity) ||
                             (dp < pp + sizeof(*out_packet) && pp < dp + capacity))) {
            return SERVAL_INVALID;
        }
    }

    if (SERVAL_LIKELY(dec->kind == BackendKind::General)) {
        if (SERVAL_LIKELY(dec->m2_fast_empty)) {
            out_packet->seq = 0u;
            out_packet->bytes = 0u;
            out_packet->priority = SERVAL_HIGH;
            return SERVAL_EMPTY;
        }
        return m2_decoder_pop_packet(dec->m2, dst, capacity, out_packet, dec->m2_fast_empty);
    }
    return pop_recovered_non_general(dec, dst, capacity, out_packet);
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_flush(
    serval_decoder_t* dec) {
    if (dec == nullptr || dec->magic != kUnifiedDecMagic) {
        return SERVAL_INVALID;
    }
    if (dec->kind == BackendKind::General) {
        const serval_status_t fst = m2_decoder_flush_horizon(dec->m2);
        dec->m2_fast_empty = m2_decoder_is_fast_empty(dec->m2);
        return fst;
    }
    if (dec->kind == BackendKind::Tiny) {
        return t32_decoder_flush(dec->t32);
    }
    return uep_decoder_flush(dec->uep);
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_stats(
    const serval_decoder_t* dec,
    serval_stats_t* out_stats) {
    if (dec == nullptr || dec->magic != kUnifiedDecMagic || out_stats == nullptr) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_ws{}, sp_st{};
    if (!make_span(dec->ws_base, dec->ws_bytes, sp_ws) ||
        !make_span(out_stats, sizeof(*out_stats), sp_st) ||
        spans_overlap(sp_ws, sp_st)) {
        return SERVAL_INVALID;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));

    if (dec->kind == BackendKind::General) {
        const M2DecStats s = m2_decoder_stats(dec->m2);
        out_stats->recovered = s.total_recovered;
        out_stats->dependent = s.dependent_repairs;
        out_stats->inconsistent = s.inconsistent_rejected + dec->extra_inconsistent;
        out_stats->expired = dec->expired_count;
        out_stats->projected = s.projected_vars;
        out_stats->pivots = s.active_pivots;
        out_stats->variables = s.active_vars;
        out_stats->deferred = s.deferred_count;
        out_stats->queued = s.pending_deliveries;
        return SERVAL_OK;
    }
    if (dec->kind == BackendKind::Tiny) {
        const T32DecStats s = t32_decoder_stats(dec->t32);
        out_stats->recovered = s.total_recovered;
        out_stats->dependent = s.dependent_repairs;
        out_stats->inconsistent = s.inconsistent_rejected + dec->extra_inconsistent;
        out_stats->expired = dec->expired_count;
        out_stats->projected = s.projected_vars;
        out_stats->pivots = s.active_body_pivots;
        out_stats->variables = s.active_vars;
        out_stats->deferred = s.deferred_count;
        out_stats->queued = s.pending_deliveries;
        return SERVAL_OK;
    }

    const UepDecoderStats s = uep_decoder_get_stats(dec->uep);
    out_stats->recovered = s.total_recoveries;
    out_stats->dependent = s.dependent_repairs;
    out_stats->inconsistent = s.inconsistent_rejected + dec->extra_inconsistent;
    out_stats->expired = s.late_packets_dropped + dec->expired_count;
    out_stats->projected = s.projected_vars;
    out_stats->pivots = s.active_pivots;
    out_stats->variables = s.active_vars;
    out_stats->deferred = 0u;
    out_stats->queued = s.pending_deliveries;
    return SERVAL_OK;
}

}  // extern "C"
