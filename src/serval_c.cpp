// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified Single-Codec Serval Streaming FEC C99 ABI (21 exports, SERVAL_1.0):
//   - Priority (SERVAL_MODE_PRIORITY / PRIORITY_8 / PRIORITY_16): 3-tier UEP over GF(2^8)
//     normalized Cauchy (16 <= W <= 176 auto, <= 224 explicit PRIORITY_8) with lossless
//     GF(2^8) -> GF(2^32) tail/overflow promotion, or native GF(2^16) 3-tier Cauchy (W <= 256).
//   - Tiny (SERVAL_MODE_TINY, or SERVAL_MODE_AUTO with max_packet_bytes <= 64 && W <= 128):
//     67-byte self-describing 1-byte marker shifted-Cauchy T32 with continuous label renewal.
//   - General (SERVAL_MODE_GENERAL, or SERVAL_MODE_AUTO outside Tiny): Hybrid Rolling R4
//     (all integer windows W = 1..16384: 1..63 GF(2^32) Cauchy, 64..16384 tiered CRT R4) + GF(2^32) Cauchy
//     overflow + sticky SERVAL_TAIL + M2-DEC (supporting max_active_erasures <= 16384).

#include "serval/serval.h"

#include <algorithm>
#include <cassert>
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

#include <type_traits>

static_assert(std::is_same_v<serval_recovered_fn,
                             void (SERVAL_CALL *)(void*, serval_packet_t, const uint8_t*) noexcept>,
              "serval_recovered_fn must carry noexcept in C++17+ builds (including MSVC _MSVC_LANG)");

namespace {

using namespace serval::v2;
using namespace serval::v2::stream;

inline constexpr uint64_t kUnifiedEncMagic = 0x53455256454E4332ULL;  // "SERVENC2"
inline constexpr uint64_t kUnifiedDecMagic = 0x5345525644454332ULL;  // "SERVDEC2"

enum class BackendKind : uint8_t {
    General  = 0u,
    Tiny     = 1u,
    Priority = 2u,
};

struct ResolvedConfig {
    BackendKind kind = BackendKind::General;
    serval_mode_t resolved_mode = SERVAL_MODE_GENERAL;
    serval_isa_t resolved_pub_isa = SERVAL_SCALAR;
    InternalStreamOptions v2{};
    size_t coded_bytes = 0u;
    size_t cb_scratch_aligned = 0u;
    bool has_r4_profile = false;
    bool write_varlen_hdr = false;
    bool needs_general_framing = false;
};

[[nodiscard]] inline bool raw_overlaps_span_safe(const void* ptr,
                                                  size_t len,
                                                  const ByteSpan& sp) noexcept {
    if (ptr == nullptr || len == 0u || sp.lo >= sp.hi) {
        return false;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const size_t safe_len = std::min<size_t>(len, std::numeric_limits<uintptr_t>::max() - p);
    return (p < sp.hi) && (sp.lo < p + safe_len);
}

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

[[nodiscard]] inline uint32_t resolve_limit_with_zero_default(uint32_t raw,
                                                              uint32_t def_val) noexcept {
    if (raw == 0u) {
        return def_val;
    }
    if (raw == SERVAL_NONE) {
        return 0u;
    }
    return raw;
}

[[nodiscard]] inline uint64_t pack_general_wire_hdr(bool is_cauchy,
                                                    uint64_t win_end,
                                                    uint32_t ord31) noexcept {
    const uint64_t end32 = win_end & 0xFFFFFFFFULL;
    return (is_cauchy ? (uint64_t{1u} << 63u) : 0ULL) |
           (end32 << 31u) |
           static_cast<uint64_t>(ord31 & 0x7FFFFFFFu);
}

[[nodiscard]] inline bool unpack_general_wire_hdr(uint64_t wire_be64,
                                                  bool has_any_event,
                                                  uint64_t ref_end,
                                                  bool& out_is_cauchy,
                                                  uint64_t& out_tagged_id,
                                                  uint64_t& out_win_end) noexcept {
    out_is_cauchy = (wire_be64 >> 63u) != 0u;
    const uint32_t end_lo32 = static_cast<uint32_t>((wire_be64 >> 31u) & 0xFFFFFFFFULL);
    const uint32_t ord31 = static_cast<uint32_t>(wire_be64 & 0x7FFFFFFFULL);
    out_tagged_id = (out_is_cauchy ? (uint64_t{1u} << 63u) : 0ULL) | static_cast<uint64_t>(ord31);
    if (!has_any_event) {
        out_win_end = (end_lo32 == 0u) ? (uint64_t{1u} << 32u) : static_cast<uint64_t>(end_lo32);
        return true;
    }
    const int64_t sdelta = static_cast<int64_t>(static_cast<int32_t>(
        end_lo32 - static_cast<uint32_t>(ref_end & 0xFFFFFFFFULL)));
    if (sdelta < 0) {
        const uint64_t back = static_cast<uint64_t>(-sdelta);
        if (ref_end <= back) {
            return false;
        }
        out_win_end = ref_end - back;
    } else {
        const uint64_t fwd = static_cast<uint64_t>(sdelta);
        if (std::numeric_limits<uint64_t>::max() - ref_end < fwd) {
            return false;
        }
        out_win_end = ref_end + fwd;
    }
    return true;
}

[[nodiscard]] inline bool unpack_tiny_wire_hdr(const uint8_t wire[2],
                                               bool has_any_event,
                                               uint64_t ref_end,
                                               uint64_t& out_win_end) noexcept {
    if ((wire[0] & 0x80u) == 0u) {
        return false;
    }
    const uint8_t end_lo8 = wire[1];
    if (!has_any_event) {
        if (end_lo8 == 0u || end_lo8 > 128u) {
            return false;
        }
        out_win_end = static_cast<uint64_t>(end_lo8);
        return true;
    }
    const uint32_t udelta =
        static_cast<uint32_t>(static_cast<uint8_t>(end_lo8 - static_cast<uint8_t>(ref_end & 0xFFu)));
    if (udelta <= 128u) {
        const uint64_t fwd = static_cast<uint64_t>(udelta);
        if (std::numeric_limits<uint64_t>::max() - ref_end < fwd) {
            return false;
        }
        out_win_end = ref_end + fwd;
    } else {
        const uint64_t back = static_cast<uint64_t>(256u - udelta);
        if (ref_end <= back) {
            return false;
        }
        out_win_end = ref_end - back;
    }
    return true;
}

[[nodiscard]] serval_status_t resolve_config(const serval_stream_params_t& params,
                                             const serval_decoder_limits_t* limits,
                                             uint32_t role,
                                             ResolvedConfig& out) noexcept {
    if (params.mode > SERVAL_MODE_PRIORITY_16 || params.framing > SERVAL_FIXED_SIZE) {
        return SERVAL_INVALID;
    }
    const serval_isa_t req_isa = (limits != nullptr) ? limits->isa : static_cast<serval_isa_t>(SERVAL_AUTO);
    uint32_t internal_isa = SERVAL_V2_ISA_AUTO;
    serval_isa_t resolved_pub_isa = SERVAL_SCALAR;
    if (req_isa == SERVAL_AUTO) {
        const auto host_lvl = serval::detail::active_isa_level();
        internal_isa = SERVAL_V2_ISA_AUTO;
        resolved_pub_isa = static_cast<serval_isa_t>(host_lvl) + 1u;
    } else {
        if (req_isa > SERVAL_WASM_SIMD128) {
            return SERVAL_INVALID;
        }
        if (req_isa > SERVAL_V2_ISA_MAX + 1u) {
            return SERVAL_UNSUPPORTED;
        }
        const auto lvl = static_cast<serval::IsaLevel>(req_isa - 1u);
        if (!serval::isa_supported(lvl)) {
            return SERVAL_UNSUPPORTED;
        }
        internal_isa = static_cast<uint32_t>(lvl);
        resolved_pub_isa = req_isa;
    }

    const uint32_t w = (params.window_packets == 0u) ? 128u : params.window_packets;
    const uint32_t s_max = (params.max_packet_bytes == 0u) ? 1408u : params.max_packet_bytes;
    const uint32_t fixed_sz = (params.framing == SERVAL_FIXED_SIZE) ? 1u : 0u;

    const uint32_t raw_u = (limits != nullptr) ? limits->max_active_erasures : 0u;
    const uint32_t raw_j = (limits != nullptr) ? limits->reorder_packets : 0u;
    const uint32_t raw_q = (limits != nullptr) ? limits->pending_repairs : 0u;

    serval_mode_t eff_mode = params.mode;
    if (eff_mode == SERVAL_MODE_AUTO) {
        eff_mode = (s_max <= 64u && w <= 128u) ? SERVAL_MODE_TINY : SERVAL_MODE_GENERAL;
    } else if (eff_mode == SERVAL_MODE_PRIORITY) {
        if (w < 16u || w > 256u) {
            return SERVAL_INVALID;
        }
        eff_mode = (w <= 176u) ? SERVAL_MODE_PRIORITY_8 : SERVAL_MODE_PRIORITY_16;
    }

    out = ResolvedConfig{};
    out.resolved_mode = eff_mode;
    out.resolved_pub_isa = resolved_pub_isa;
    out.v2.role = role;
    out.v2.isa = internal_isa;
    out.v2.w = w;
    out.v2.fixed_size = fixed_sz;
    out.v2.session_epoch = params.epoch;
    std::memcpy(out.v2.code_seed, params.code_seed, 32u);

    if (limits != nullptr && limits->on_recovered != nullptr) {
        if (!align_up_64(std::max<size_t>(64u, static_cast<size_t>(s_max)), out.cb_scratch_aligned)) {
            return SERVAL_SIZE;
        }
    }

    if (eff_mode == SERVAL_MODE_PRIORITY_8 || eff_mode == SERVAL_MODE_PRIORITY_16) {
        const uint32_t max_w = (eff_mode == SERVAL_MODE_PRIORITY_8) ? 224u : 256u;
        if (w < 16u || w > max_w) {
            return SERVAL_INVALID;
        }
        if (s_max > 16383u) {
            return SERVAL_SIZE;
        }
        if (raw_u == SERVAL_NONE) {
            return SERVAL_INVALID;
        }
        const uint32_t u_cap = (raw_u == 0u) ? 64u : raw_u;
        if (u_cap == 0u || u_cap > 256u) {
            return SERVAL_INVALID;
        }
        const uint32_t v_max = std::min<uint32_t>(std::max<uint32_t>(2u * u_cap, 128u), 512u);
        const uint32_t j_cap = resolve_limit_with_zero_default(raw_j, 32u);
        const uint32_t q_req = resolve_limit_with_zero_default(raw_q, 0u);
        if (j_cap > 64u || q_req > 64u) {
            return SERVAL_INVALID;
        }

        out.kind = BackendKind::Priority;
        out.v2.profile = SERVAL_WIRE_V2_STREAM_UEP;
        out.v2.coding_law = (eff_mode == SERVAL_MODE_PRIORITY_16)
                                ? SERVAL_V2_LAW_UEP_GF16_CAUCHY
                                : SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
        out.v2.packet_bytes = s_max;
        out.v2.max_source_bytes = s_max;
        out.v2.u_cap = u_cap;
        out.v2.v_max = std::max(u_cap, v_max);
        out.v2.reorder_capacity = j_cap;
        out.v2.pending_capacity = 0u;
        return SERVAL_OK;
    }

    if (eff_mode == SERVAL_MODE_TINY) {
        if (w > 128u) {
            return SERVAL_INVALID;
        }
        if (s_max > 64u) {
            return SERVAL_SIZE;
        }
        if (raw_u == SERVAL_NONE) {
            return SERVAL_INVALID;
        }
        const uint32_t u_cap = (raw_u == 0u) ? 32u : raw_u;
        if (u_cap == 0u || u_cap > 128u) {
            return SERVAL_INVALID;
        }
        const uint32_t v_max = std::min<uint32_t>(std::max<uint32_t>(2u * u_cap, 64u), 128u);
        const uint32_t j_cap = resolve_limit_with_zero_default(raw_j, 16u);
        const uint32_t q_cap = resolve_limit_with_zero_default(raw_q, 16u);
        if (j_cap > 64u || q_cap > 64u) {
            return SERVAL_INVALID;
        }

        out.kind = BackendKind::Tiny;
        out.v2.profile = SERVAL_WIRE_V2_STREAM_T32;
        out.v2.coding_law = SERVAL_V2_LAW_DEFAULT;
        out.v2.packet_bytes = 64u;
        out.v2.max_source_bytes = s_max;
        out.v2.u_cap = u_cap;
        out.v2.v_max = std::max(u_cap, v_max);
        out.v2.reorder_capacity = j_cap;
        out.v2.pending_capacity = q_cap;
        out.coded_bytes = 64u;
        return SERVAL_OK;
    }

    // General Streaming Mode (Hybrid Rolling R4 + GF(2^32) Cauchy Overflow + M2-DEC)
    if (w > 16384u) {
        return SERVAL_INVALID;
    }
    if (s_max > 65536u) {
        return SERVAL_SIZE;
    }
    if (raw_u == SERVAL_NONE) {
        return SERVAL_INVALID;
    }
    const uint32_t u_cap = (raw_u == 0u) ? 256u : raw_u;
    if (u_cap == 0u || u_cap > 16384u) {
        return SERVAL_INVALID;
    }
    const uint32_t j_cap = resolve_limit_with_zero_default(raw_j, 64u);
    const uint32_t q_cap = resolve_limit_with_zero_default(raw_q, 64u);
    if (j_cap > 64u || q_cap > 64u) {
        return SERVAL_INVALID;
    }
    // S-22: Bound active variable slots by the retention horizon ring_cap = w + j_cap + 128!
    const uint32_t ring_bound = w + j_cap + 128u;
    const uint32_t v_max = std::min<uint32_t>(
        {2u * u_cap, std::max<uint32_t>(u_cap, ring_bound), 32768u});

    size_t coded_b = 0u;
    uint32_t flags = 0u;
    bool write_varlen = false;
    bool needs_framing = false;
    if (fixed_sz == 0u) {
        coded_b = (static_cast<size_t>(s_max) + 4u + 3u) & ~size_t{3u};
        flags |= SERVAL_V2_FLAG_FRAMED_VARLEN;
        write_varlen = true;
        needs_framing = true;
    } else if ((s_max & 3u) == 0u) {
        coded_b = static_cast<size_t>(s_max);
    } else {
        coded_b = (static_cast<size_t>(s_max) + 3u) & ~size_t{3u};
        flags |= SERVAL_V2_FLAG_FIXED_PADDED;
        needs_framing = true;
    }

    R4ProfileParams pp{};
    out.kind = BackendKind::General;
    out.has_r4_profile = r4_get_profile_params(w, pp);
    out.v2.profile = SERVAL_WIRE_V2_STREAM_R4;
    out.v2.coding_law = SERVAL_V2_LAW_DEFAULT;
    out.v2.flags = flags;
    out.v2.packet_bytes = static_cast<uint32_t>(coded_b);
    out.v2.max_source_bytes = s_max;
    out.v2.u_cap = u_cap;
    out.v2.v_max = v_max;
    out.v2.reorder_capacity = j_cap;
    out.v2.pending_capacity = q_cap;
    out.coded_bytes = coded_b;
    out.write_varlen_hdr = write_varlen;
    out.needs_general_framing = needs_framing;
    return SERVAL_OK;
}

}  // namespace

struct alignas(64) serval_encoder {
    // Hot Cache Line 0 (<= 64 B): every field touched on General, Tiny & Priority add_source / emit_repair
    uint64_t magic = 0u;
    union {
        R4Encoder* r4;
        T32Encoder* t32;
        UepEncoder* uep;
    };
    uintptr_t ws_addr = 0u;
    uintptr_t ws_end = 0u;
    uint64_t next_seq = 0u;
    uint32_t coded_bytes = 0u;
    uint32_t max_packet_bytes = 0u;
    uint32_t rolling_next = 0u;
    uint32_t cauchy_cursor = 0u;
    uint16_t window_packets = 0u;
    uint8_t endpoint_rolling_emits = 0u;
    BackendKind kind = BackendKind::General;
    bool fast_general_fixed = false;
    bool write_varlen_hdr = false;
    bool has_rolling = false;
    bool tail_mode = false;

    // Cache Line 1+ (cold / Cauchy overflow / metadata)
    uint32_t endpoint_cauchy_emits = 0u;
    bool needs_general_framing = false;
    bool is_priority = false;
    bool is_fixed = false;
    void* ws_base = nullptr;
    size_t ws_bytes = 0u;
    serval_stream_params_t params{};
};
static_assert(offsetof(serval_encoder, tail_mode) < 64u,
              "serval_encoder hot fastpath fields must reside in cache line 0");

struct alignas(64) serval_decoder {
    // Hot Cache Line 0 (<= 64 B): every field touched on General, Tiny & Priority add_source / add_repair / pop
    uint64_t magic = 0u;
    union {
        M2Decoder* m2;
        T32Decoder* t32;
        UepDecoder* uep;
    };
    uintptr_t ws_addr = 0u;
    uintptr_t ws_end = 0u;
    uint64_t high_end_seen = 0u;
    uint32_t coded_bytes = 0u;
    uint32_t max_packet_bytes = 0u;
    BackendKind kind = BackendKind::General;
    bool fast_general_fixed = false;
    bool needs_general_framing = false;
    bool write_varlen_hdr = false;
    bool has_r4_profile = false;
    bool m2_fast_empty = true;
    bool has_any_seen = false;
    bool is_priority = false;
    bool is_fixed = false;
    bool has_callback = false;
    bool in_callback = false;
    bool m2_cold_pf = false;

    // Cold Cache Line 1+ (exact 192 B total on 64-bit, matching baseline workspace footprint!)
    serval_recovered_fn on_recovered = nullptr;
    void* user_context = nullptr;
    uint8_t* cb_scratch = nullptr;
    void* ws_base = nullptr;
    size_t ws_bytes = 0u;
    uint64_t callback_delivered = 0u;
    uint64_t expired_count = 0u;
    uint64_t extra_inconsistent = 0u;
    bool* cb_destroyed_flag = nullptr;
    serval_stream_params_t params{};
};
static_assert(offsetof(serval_decoder, m2_cold_pf) < 64u,
              "serval_decoder hot fastpath fields must reside in cache line 0");
static_assert((sizeof(void*) != 8u) || (sizeof(serval_decoder) == 192u),
              "serval_decoder must remain 192 B (3 cache lines) on 64-bit ABIs");

namespace {

[[nodiscard]] serval_status_t compute_enc_total_ws(const ResolvedConfig& cfg,
                                                   size_t& out_hdr_aligned,
                                                   size_t& out_sub_bytes,
                                                   size_t& out_total) noexcept {
    size_t hdr_al = 0u;
    if (!align_up_64(sizeof(serval_encoder), hdr_al)) {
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
    if (!checked_add_sz(hdr_al, sub_bytes, total)) {
        return SERVAL_SIZE;
    }
    out_hdr_aligned = hdr_al;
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
    if (!checked_add_sz(hdr_al, cfg.cb_scratch_aligned, sub_off)) {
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

[[nodiscard]] serval_status_t compute_max_repair_bytes(const ResolvedConfig& cfg,
                                                       size_t& out_bytes) noexcept {
    if (cfg.kind == BackendKind::Tiny) {
        out_bytes = kT32WireBytes;
        return SERVAL_OK;
    }
    if (cfg.kind == BackendKind::Priority) {
        return uep_repair_max_wire_bytes(&cfg.v2, &out_bytes);
    }
    return checked_add_sz(8u, cfg.coded_bytes, out_bytes) ? SERVAL_OK : SERVAL_SIZE;
}

[[nodiscard]] SERVAL_NOINLINE serval_status_t pop_recovered_internal(
    serval_decoder_t* dec,
    uint8_t* dst,
    size_t capacity,
    serval_packet_t* out_packet) noexcept {
    if (dec->kind == BackendKind::General) {
        if (dec->m2_fast_empty) {
            out_packet->seq = 0u;
            out_packet->bytes = 0u;
            out_packet->priority = SERVAL_HIGH;
            return SERVAL_EMPTY;
        }
        return m2_decoder_pop_packet(dec->m2, dst, capacity, out_packet, dec->m2_fast_empty);
    }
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
        out_packet->bytes = static_cast<uint32_t>(bytes);
        out_packet->priority = pri;
    } else {
        out_packet->seq = 0u;
        out_packet->bytes = 0u;
        out_packet->priority = SERVAL_HIGH;
    }
    return st;
}

SERVAL_NOINLINE serval_status_t drain_recovered_to_callback(serval_decoder_t* dec,
                                                            bool take_pending_error = true) noexcept {
    for (;;) {
        serval_packet_t pkt{};
        const serval_status_t pst =
            pop_recovered_internal(dec, dec->cb_scratch, dec->max_packet_bytes, &pkt);
        if (pst == SERVAL_OK) {
            ++dec->callback_delivered;
            bool destroyed_here = false;
            bool* const prev_flag = dec->cb_destroyed_flag;
            dec->cb_destroyed_flag = &destroyed_here;
            dec->in_callback = true;
            dec->on_recovered(dec->user_context, pkt, dec->cb_scratch);
            if (SERVAL_UNLIKELY(destroyed_here)) {
                return SERVAL_INVALID;
            }
            dec->in_callback = false;
            dec->cb_destroyed_flag = prev_flag;
            continue;
        }
        if (pst == SERVAL_EMPTY) {
            if (take_pending_error && dec->kind == BackendKind::General) {
                return m2_decoder_take_pending_error(dec->m2, dec->m2_fast_empty);
            }
            return SERVAL_OK;
        }
        return pst;
    }
}

}  // namespace

#if defined(__GNUC__) || defined(__clang__)
#define SERVAL_C_HOT_ALIGN64 __attribute__((aligned(64)))
#else
#define SERVAL_C_HOT_ALIGN64
#endif

extern "C" {

// ============================================================================
// Introspection (4)
// ============================================================================

SERVAL_API const char* SERVAL_CALL serval_version(void) {
    return "3.0.0";
}

SERVAL_API const char* SERVAL_CALL serval_status_string(serval_status_t status) {
    switch (status) {
        case SERVAL_OK:           return "SERVAL_OK";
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
        case SERVAL_EMPTY:        return "SERVAL_EMPTY";
        case SERVAL_DRAIN:        return "SERVAL_DRAIN";
        default:                  return "SERVAL_UNKNOWN_STATUS";
    }
}

SERVAL_API serval_isa_t SERVAL_CALL serval_active_isa(void) {
    return static_cast<serval_isa_t>(serval::detail::active_isa_level()) + 1u;
}

SERVAL_API int32_t SERVAL_CALL serval_isa_supported(serval_isa_t isa) {
    if (isa == SERVAL_AUTO) {
        return 1;
    }
    if (isa > SERVAL_V2_ISA_MAX + 1u) {
        return 0;
    }
    return serval::isa_supported(static_cast<serval::IsaLevel>(isa - 1u)) ? 1 : 0;
}

// ============================================================================
// Configuration & Sizing (1)
// ============================================================================

SERVAL_API serval_status_t SERVAL_CALL serval_plan(
    const serval_stream_params_t* params,
    const serval_decoder_limits_t* limits,
    serval_plan_t* out_plan) {
    if (params == nullptr || out_plan == nullptr) {
        return SERVAL_INVALID;
    }
    ByteSpan sp_p{}, sp_l{}, sp_out{};
    if (!make_span(params, sizeof(*params), sp_p) ||
        !make_span(out_plan, sizeof(*out_plan), sp_out) ||
        spans_overlap(sp_p, sp_out)) {
        return SERVAL_INVALID;
    }
    if (limits != nullptr) {
        if (!make_span(limits, sizeof(*limits), sp_l) ||
            spans_overlap(sp_l, sp_out)) {
            return SERVAL_INVALID;
        }
    }
    std::memset(out_plan, 0, sizeof(*out_plan));

    ResolvedConfig enc_cfg{}, dec_cfg{};
    serval_decoder_limits_t enc_lim{};
    if (limits != nullptr) {
        enc_lim.isa = limits->isa;
    }
    serval_status_t st = resolve_config(*params, &enc_lim, SERVAL_V2_ROLE_ENCODER, enc_cfg);
    if (st != SERVAL_OK) {
        return st;
    }
    st = resolve_config(*params, limits, SERVAL_V2_ROLE_DECODER, dec_cfg);
    if (st != SERVAL_OK) {
        return st;
    }
    assert(enc_cfg.resolved_mode == dec_cfg.resolved_mode);
    if (SERVAL_UNLIKELY(enc_cfg.resolved_mode != dec_cfg.resolved_mode)) {
        return SERVAL_INVALID;
    }

    size_t eh = 0u, es = 0u, etot = 0u;
    st = compute_enc_total_ws(enc_cfg, eh, es, etot);
    if (st != SERVAL_OK) {
        return st;
    }
    size_t dh = 0u, doff = 0u, ds = 0u, dtot = 0u;
    st = compute_dec_total_ws(dec_cfg, dh, doff, ds, dtot);
    if (st != SERVAL_OK) {
        return st;
    }
    size_t max_rep = 0u;
    st = compute_max_repair_bytes(dec_cfg, max_rep);
    if (st != SERVAL_OK) {
        return st;
    }

    out_plan->encoder_workspace_bytes = etot;
    out_plan->decoder_workspace_bytes = dtot;
    out_plan->max_repair_bytes = max_rep;
    out_plan->window_packets = dec_cfg.v2.w;
    out_plan->max_packet_bytes = dec_cfg.v2.max_source_bytes;
    out_plan->resolved_mode = dec_cfg.resolved_mode;
    out_plan->framing = params->framing;
    out_plan->max_active_erasures = dec_cfg.v2.u_cap;
    out_plan->reorder_packets = dec_cfg.v2.reorder_capacity;
    out_plan->pending_repairs = dec_cfg.v2.pending_capacity;
    out_plan->resolved_isa = dec_cfg.resolved_pub_isa;
    return SERVAL_OK;
}

// ============================================================================
// Encoder (6)
// ============================================================================

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_create(
    const serval_stream_params_t* params,
    serval_isa_t isa,
    void* workspace,
    size_t workspace_bytes,
    serval_encoder_t** out_enc) {
    ByteSpan sp_p{}, sp_out{}, sp_ws{};
    if (out_enc == nullptr || !make_span(out_enc, sizeof(*out_enc), sp_out)) {
        return SERVAL_INVALID;
    }
    if (params != nullptr) {
        if (!make_span(params, sizeof(*params), sp_p) || spans_overlap(sp_p, sp_out)) {
            return SERVAL_INVALID;
        }
    }
    if (raw_overlaps_span_safe(workspace, workspace_bytes, sp_out)) {
        return SERVAL_INVALID;
    }
    *out_enc = nullptr;
    if (params == nullptr) {
        return SERVAL_INVALID;
    }
    if (workspace == nullptr || !make_span(workspace, workspace_bytes, sp_ws) ||
        spans_overlap(sp_ws, sp_p)) {
        return SERVAL_INVALID;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_ALIGNMENT;
    }

    serval_decoder_limits_t enc_lim{};
    enc_lim.isa = isa;
    ResolvedConfig cfg{};
    const serval_status_t rst = resolve_config(*params, &enc_lim, SERVAL_V2_ROLE_ENCODER, cfg);
    if (rst != SERVAL_OK) {
        return rst;
    }
    size_t hdr_al = 0u, sub_b = 0u, total = 0u;
    const serval_status_t wst = compute_enc_total_ws(cfg, hdr_al, sub_b, total);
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
    enc->needs_general_framing = cfg.needs_general_framing;
    enc->write_varlen_hdr = cfg.write_varlen_hdr;
    enc->has_rolling = cfg.has_r4_profile;
    enc->tail_mode = false;
    enc->is_priority = (cfg.kind == BackendKind::Priority);
    enc->is_fixed = (cfg.v2.fixed_size != 0u);
    enc->fast_general_fixed = (cfg.kind == BackendKind::General && !cfg.needs_general_framing && enc->is_fixed);
    enc->endpoint_rolling_emits = 0u;
    enc->endpoint_cauchy_emits = 0u;
    enc->cauchy_cursor = 0u;
    enc->rolling_next = 0u;
    enc->next_seq = 0u;
    enc->params = *params;
    enc->window_packets = static_cast<uint16_t>(cfg.v2.w);
    enc->max_packet_bytes = cfg.v2.max_source_bytes;
    enc->ws_base = workspace;
    enc->ws_bytes = workspace_bytes;
    enc->ws_addr = reinterpret_cast<uintptr_t>(workspace);
    enc->ws_end = enc->ws_addr + workspace_bytes;
    enc->coded_bytes = static_cast<uint32_t>(cfg.coded_bytes);

    void* sub_ws = base + hdr_al;
    const size_t sub_ws_cap = workspace_bytes - hdr_al;
    serval_status_t cst = SERVAL_INVALID;
    if (cfg.kind == BackendKind::General) {
        enc->r4 = nullptr;
        cst = r4_encoder_create(&cfg.v2, sub_ws, sub_ws_cap, &enc->r4);
    } else if (cfg.kind == BackendKind::Tiny) {
        enc->t32 = nullptr;
        cst = t32_encoder_create(&cfg.v2, sub_ws, sub_ws_cap, &enc->t32);
    } else {
        enc->uep = nullptr;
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
        enc->params.epoch = epoch;
        enc->tail_mode = false;
        enc->endpoint_rolling_emits = 0u;
        enc->endpoint_cauchy_emits = 0u;
        enc->cauchy_cursor = 0u;
        enc->rolling_next = 0u;
        enc->next_seq = 0u;
    }
    return st;
}

SERVAL_C_HOT_ALIGN64 SERVAL_API serval_status_t SERVAL_CALL serval_encoder_add_source(
    serval_encoder_t* enc,
    const uint8_t* data,
    size_t bytes,
    serval_priority_t priority,
    uint64_t* out_seq) {
    if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kUnifiedEncMagic)) {
        return SERVAL_INVALID;
    }
    if (out_seq != nullptr) {
        if (SERVAL_UNLIKELY(bad_or_ws_overlap(enc->ws_addr, enc->ws_end, out_seq, sizeof(*out_seq)))) {
            return SERVAL_INVALID;
        }
        if (bytes > 0u && data != nullptr) {
            const uintptr_t dp = reinterpret_cast<uintptr_t>(data);
            const uintptr_t sp = reinterpret_cast<uintptr_t>(out_seq);
            if (SERVAL_UNLIKELY(dp < sp + sizeof(*out_seq) && sp < dp + bytes)) {
                return SERVAL_INVALID;
            }
        }
    }
    const uint64_t seq = enc->next_seq;
    if (SERVAL_UNLIKELY(seq == std::numeric_limits<uint64_t>::max())) {
        return SERVAL_EXHAUSTED;
    }

    if (SERVAL_LIKELY(enc->fast_general_fixed)) {
        if (SERVAL_UNLIKELY(priority != SERVAL_HIGH)) {
            return (priority > SERVAL_LOW) ? SERVAL_INVALID : SERVAL_UNSUPPORTED;
        }
        if (SERVAL_UNLIKELY(bytes > 0u &&
                            (data == nullptr || bad_or_ws_overlap(enc->ws_addr, enc->ws_end, data, bytes)))) {
            return SERVAL_INVALID;
        }
        if (SERVAL_UNLIKELY(bytes != enc->coded_bytes)) {
            return SERVAL_SIZE;
        }
        const serval_status_t st = r4_encoder_add_source(enc->r4, seq, data, bytes, true);
        if (SERVAL_LIKELY(st == SERVAL_OK)) {
            if (out_seq != nullptr) {
                *out_seq = seq;
            }
            enc->next_seq = seq + 1u;
            if (enc->endpoint_rolling_emits != 0u) {
                enc->endpoint_rolling_emits = 0u;
            }
            if (SERVAL_UNLIKELY(enc->tail_mode)) {
                enc->tail_mode = false;
            }
            if (SERVAL_UNLIKELY(enc->endpoint_cauchy_emits != 0u)) {
                enc->endpoint_cauchy_emits = 0u;
            }
        }
        return st;
    }

    if (priority > SERVAL_LOW) {
        return SERVAL_INVALID;
    }
    if (!enc->is_priority && priority != SERVAL_HIGH) {
        return SERVAL_UNSUPPORTED;
    }
    if (bytes > 0u && data == nullptr) {
        return SERVAL_INVALID;
    }
    if (bytes > 0u && SERVAL_UNLIKELY(bad_or_ws_overlap(enc->ws_addr, enc->ws_end, data, bytes))) {
        return SERVAL_INVALID;
    }
    if (enc->is_fixed) {
        if (bytes != static_cast<size_t>(enc->max_packet_bytes)) {
            return SERVAL_SIZE;
        }
    } else if (bytes > static_cast<size_t>(enc->max_packet_bytes)) {
        return SERVAL_SIZE;
    }

    serval_status_t st = SERVAL_INVALID;
    if (enc->kind == BackendKind::Tiny) {
        st = t32_encoder_add_source(enc->t32, seq, data, bytes, true);
    } else if (enc->kind == BackendKind::Priority) {
        st = uep_encoder_add_source(enc->uep, seq, priority, data, bytes, true);
    } else {
        st = r4_encoder_add_source_framed(enc->r4, seq, data, bytes, enc->write_varlen_hdr, true);
        if (st == SERVAL_OK) {
            enc->endpoint_rolling_emits = 0u;
            enc->endpoint_cauchy_emits = 0u;
            enc->tail_mode = false;
        }
    }
    if (st == SERVAL_OK) {
        if (out_seq != nullptr) {
            *out_seq = seq;
        }
        enc->next_seq = seq + 1u;
    }
    return st;
}

SERVAL_C_HOT_ALIGN64 SERVAL_API serval_status_t SERVAL_CALL serval_encoder_emit_repair(
    serval_encoder_t* enc,
    const serval_request_t* request,
    uint8_t* dst,
    size_t capacity,
    serval_frame_t* out_frame) {
    if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kUnifiedEncMagic || out_frame == nullptr)) {
        return SERVAL_INVALID;
    }
    if (SERVAL_UNLIKELY(capacity > 0u && dst == nullptr)) {
        return SERVAL_INVALID;
    }
    const uintptr_t fp = reinterpret_cast<uintptr_t>(out_frame);
    if (SERVAL_UNLIKELY(bad_or_ws_overlap(enc->ws_addr, enc->ws_end, out_frame, sizeof(*out_frame)))) {
        return SERVAL_INVALID;
    }
    if (capacity > 0u) {
        const uintptr_t dp = reinterpret_cast<uintptr_t>(dst);
        if (SERVAL_UNLIKELY(bad_or_ws_overlap(enc->ws_addr, enc->ws_end, dst, capacity) ||
                             (dp < fp + sizeof(*out_frame) && fp < dp + capacity))) {
            return SERVAL_INVALID;
        }
    }
    serval_request_t eff_req{SERVAL_NORMAL, 0u, 0u};
    if (request != nullptr) {
        const uintptr_t rp = reinterpret_cast<uintptr_t>(request);
        if (SERVAL_UNLIKELY(bad_or_ws_overlap(enc->ws_addr, enc->ws_end, request, sizeof(*request)) ||
                             (rp < fp + sizeof(*out_frame) && fp < rp + sizeof(*request)) ||
                             (capacity > 0u && reinterpret_cast<uintptr_t>(dst) < rp + sizeof(*request) &&
                              rp < reinterpret_cast<uintptr_t>(dst) + capacity))) {
            return SERVAL_INVALID;
        }
        eff_req = *request;
        if (SERVAL_UNLIKELY(eff_req.scope > SERVAL_TAIL)) {
            *out_frame = serval_frame_t{};
            return SERVAL_INVALID;
        }
    }

    const uint64_t sc = enc->next_seq;
    if (enc->kind == BackendKind::General) {
        if (SERVAL_UNLIKELY(eff_req.span != 0u || eff_req.max_source_bytes != 0u ||
                             eff_req.scope == SERVAL_HIGH_ONLY || eff_req.scope == SERVAL_HIGH_MED)) {
            *out_frame = serval_frame_t{};
            return SERVAL_UNSUPPORTED;
        }
        if (SERVAL_UNLIKELY(sc == 0u)) {
            *out_frame = serval_frame_t{};
            return SERVAL_EMPTY;
        }
        const size_t wire_len = 8u + enc->coded_bytes;
        if (SERVAL_UNLIKELY(dst == nullptr || capacity < wire_len)) {
            out_frame->end = sc;
            out_frame->bytes = static_cast<uint32_t>(wire_len);
            out_frame->flags = 0u;
            return SERVAL_SIZE;
        }
        const bool want_tail = enc->tail_mode || (eff_req.scope == SERVAL_TAIL);
        const uint32_t max_rolling_here = static_cast<uint32_t>(
            std::min<uint64_t>(4u, std::min<uint64_t>(sc, enc->window_packets)));
        const bool use_rolling =
            enc->has_rolling && !want_tail &&
            (enc->endpoint_rolling_emits < max_rolling_here) &&
            (enc->rolling_next < (uint32_t{1u} << 31u));
        uint32_t flags = 0u;
        if (SERVAL_LIKELY(use_rolling)) {
            const uint64_t ord = enc->rolling_next;
            size_t body_wr = 0u;
            const serval_status_t st =
                r4_encoder_emit_repair(enc->r4, ord, dst + 8u, capacity - 8u, &body_wr, true);
            if (SERVAL_UNLIKELY(st != SERVAL_OK)) {
                *out_frame = serval_frame_t{};
                return st;
            }
            store_be64(dst, pack_general_wire_hdr(false, sc, static_cast<uint32_t>(ord)));
            ++enc->rolling_next;
            ++enc->endpoint_rolling_emits;
        } else {
            if (SERVAL_UNLIKELY(enc->endpoint_cauchy_emits >= 0x80000000u)) {
                *out_frame = serval_frame_t{};
                return SERVAL_EXHAUSTED;
            }
            const uint32_t ck = enc->cauchy_cursor & 0x7FFFFFFFu;
            const serval_status_t st =
                r4_encoder_emit_cauchy_overflow(enc->r4, ck, dst + 8u, capacity - 8u);
            if (SERVAL_UNLIKELY(st != SERVAL_OK)) {
                *out_frame = serval_frame_t{};
                return st;
            }
            store_be64(dst, pack_general_wire_hdr(true, sc, ck));
            enc->cauchy_cursor = (ck + 1u) & 0x7FFFFFFFu;
            ++enc->endpoint_cauchy_emits;
            if (eff_req.scope == SERVAL_TAIL) {
                enc->tail_mode = true;
            }
            flags = 1u;
        }
        out_frame->end = sc;
        out_frame->bytes = static_cast<uint32_t>(wire_len);
        out_frame->flags = flags;
        return SERVAL_OK;
    }

    if (enc->kind == BackendKind::Priority) {
        if (SERVAL_UNLIKELY(sc == 0u)) {
            *out_frame = serval_frame_t{};
            return SERVAL_EMPTY;
        }
        size_t written = 0u;
        const serval_status_t st =
            uep_encoder_emit_request(enc->uep, &eff_req, dst, capacity, &written, true);
        if (SERVAL_LIKELY(st == SERVAL_OK || st == SERVAL_SIZE)) {
            out_frame->end = sc;
            out_frame->bytes = static_cast<uint32_t>(written);
            out_frame->flags = 0u;
        } else {
            *out_frame = serval_frame_t{};
        }
        return st;
    }

    // Tiny T32
    if (SERVAL_UNLIKELY(eff_req.span != 0u || eff_req.max_source_bytes != 0u ||
                        eff_req.scope == SERVAL_HIGH_ONLY || eff_req.scope == SERVAL_HIGH_MED)) {
        *out_frame = serval_frame_t{};
        return SERVAL_UNSUPPORTED;
    }
    if (SERVAL_UNLIKELY(sc == 0u)) {
        *out_frame = serval_frame_t{};
        return SERVAL_EMPTY;
    }
    if (SERVAL_UNLIKELY(dst == nullptr || capacity < kT32WireBytes)) {
        out_frame->end = sc;
        out_frame->bytes = static_cast<uint32_t>(kT32WireBytes);
        out_frame->flags = 0u;
        return SERVAL_SIZE;
    }
    size_t written = 0u;
    const serval_status_t st =
        t32_encoder_emit_next_repair(enc->t32, dst, capacity, &written, true);
    if (SERVAL_LIKELY(st == SERVAL_OK)) {
        out_frame->end = sc;
        out_frame->bytes = static_cast<uint32_t>(written);
        out_frame->flags = 0u;
    } else {
        *out_frame = serval_frame_t{};
    }
    return st;
}

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_emit_repair_batch(
    serval_encoder_t* enc,
    const serval_request_t* request,
    const serval_mut_span_t* dst_spans,
    size_t count,
    serval_frame_t* out_frames,
    size_t* out_emitted) {
    ByteSpan sp_ws{}, sp_done{}, sp_sp{}, sp_fr{}, sp_req{};
    if (out_emitted == nullptr || !make_span(out_emitted, sizeof(*out_emitted), sp_done)) {
        return SERVAL_INVALID;
    }
    // Validate that sp_done (out_emitted) does NOT overlap ANY input/workspace/output buffer
    // BEFORE zeroing *out_emitted on any early-error or success path (A-05 / R2-A3 P1-3)!
    if (request != nullptr && raw_overlaps_span_safe(request, sizeof(*request), sp_done)) {
        return SERVAL_INVALID;
    }
    const bool enc_valid = (enc != nullptr && enc->magic == kUnifiedEncMagic);
    if (enc_valid && (!make_span(enc->ws_base, enc->ws_bytes, sp_ws) || spans_overlap(sp_ws, sp_done))) {
        return SERVAL_INVALID;
    }
    size_t spans_bytes = 0u, frames_bytes = 0u;
    if (!checked_mul_sz(count, sizeof(serval_mut_span_t), spans_bytes)) {
        return SERVAL_INVALID;
    }
    if (count > 0u && dst_spans != nullptr) {
        if (!make_span(dst_spans, spans_bytes, sp_sp) || spans_overlap(sp_sp, sp_done)) {
            return SERVAL_INVALID;
        }
        for (size_t i = 0u; i < count; ++i) {
            if (raw_overlaps_span_safe(dst_spans[i].data, dst_spans[i].bytes, sp_done)) {
                return SERVAL_INVALID;
            }
        }
    }
    if (out_frames != nullptr) {
        if (!checked_mul_sz(count, sizeof(serval_frame_t), frames_bytes)) {
            return SERVAL_INVALID;
        }
        if (count > 0u && (!make_span(out_frames, frames_bytes, sp_fr) || spans_overlap(sp_fr, sp_done))) {
            return SERVAL_INVALID;
        }
    }

    // sp_done is now verified disjoint from all caller & workspace spans; safe to zero *out_emitted!
    *out_emitted = 0u;
    if (!enc_valid) {
        return SERVAL_INVALID;
    }
    if (request != nullptr) {
        if (!make_span(request, sizeof(*request), sp_req) || spans_overlap(sp_ws, sp_req)) {
            return SERVAL_INVALID;
        }
    }
    if (count > 0u && dst_spans == nullptr) {
        return SERVAL_INVALID;
    }
    if (!make_span(dst_spans, spans_bytes, sp_sp) ||
        spans_overlap(sp_ws, sp_sp) ||
        (request != nullptr && spans_overlap(sp_req, sp_sp))) {
        return SERVAL_INVALID;
    }
    if (out_frames != nullptr) {
        if (!make_span(out_frames, frames_bytes, sp_fr) ||
            spans_overlap(sp_ws, sp_fr) ||
            spans_overlap(sp_sp, sp_fr) ||
            (request != nullptr && spans_overlap(sp_fr, sp_req))) {
            return SERVAL_INVALID;
        }
    }
    if (count == 0u) {
        return SERVAL_OK;
    }

    // Validate all destination spans up-front for pointer validity, metadata non-overlap,
    // and full-batch pairwise destination non-overlap across chunks (A-04)!
    uintptr_t prev_hi = 0u;
    bool monotonic_spans = true;
    for (size_t i = 0u; i < count; ++i) {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(i));
#endif
        if (dst_spans[i].bytes > 0u && dst_spans[i].data == nullptr) {
            return SERVAL_INVALID;
        }
        ByteSpan di{};
        if (!make_span(dst_spans[i].data, dst_spans[i].bytes, di) ||
            spans_overlap(sp_ws, di) ||
            spans_overlap(sp_sp, di) ||
            (out_frames != nullptr && spans_overlap(sp_fr, di)) ||
            (request != nullptr && spans_overlap(sp_req, di))) {
            return SERVAL_INVALID;
        }
        if (di.lo < di.hi) {
            if (SERVAL_LIKELY(monotonic_spans && di.lo >= prev_hi)) {
                prev_hi = di.hi;
            } else {
                monotonic_spans = false;
                for (size_t prev = 0u; prev < i; ++prev) {
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(prev));
#endif
                    ByteSpan dp{};
                    (void)make_span(dst_spans[prev].data, dst_spans[prev].bytes, dp);
                    if (spans_overlap(dp, di)) {
                        return SERVAL_INVALID;
                    }
                }
            }
        }
    }

    const serval_request_t eff_req = (request != nullptr) ? *request : serval_request_t{SERVAL_NORMAL, 0u, 0u};
    if (eff_req.scope > SERVAL_TAIL) {
        return SERVAL_INVALID;
    }

    // S-14: L1D-strip-mined GF(2^32) Cauchy/tail batch emission across General repair bursts!
    size_t i = 0u;
    if (enc->kind == BackendKind::General && count >= 2u) {
        if (eff_req.span != 0u || eff_req.max_source_bytes != 0u ||
            eff_req.scope == SERVAL_HIGH_ONLY || eff_req.scope == SERVAL_HIGH_MED) {
            return SERVAL_UNSUPPORTED;
        }
        const uint64_t sc = r4_encoder_source_count(enc->r4);
        if (sc == 0u) {
            return SERVAL_EMPTY;
        }
        const size_t wire_len = 8u + enc->coded_bytes;

        // First emit any eligible Rolling R4 rows (0..4) sequentially.
        while (i < count) {
            const bool want_tail = enc->tail_mode || (eff_req.scope == SERVAL_TAIL);
            const uint32_t max_rolling_here = static_cast<uint32_t>(
                std::min<uint64_t>(4u, std::min<uint64_t>(sc, enc->window_packets)));
            const bool use_rolling =
                enc->has_rolling && !want_tail &&
                (enc->endpoint_rolling_emits < max_rolling_here) &&
                (enc->rolling_next < (uint32_t{1u} << 31u));
            if (!use_rolling) {
                break;
            }
            serval_frame_t fr{};
            const serval_status_t st = serval_encoder_emit_repair(
                enc, &eff_req, dst_spans[i].data, dst_spans[i].bytes, &fr);
            if (st != SERVAL_OK) {
                if (out_frames != nullptr && st == SERVAL_SIZE) {
                    out_frames[i] = fr;
                }
                return st;
            }
            if (out_frames != nullptr) {
                out_frames[i] = fr;
            }
            ++i;
            *out_emitted = i;
        }

        // Emit remaining Cauchy rows in up-to-64-row L1D-strip-mined chunks when destination spans are disjoint!
        while (i + 2u <= count) {
            const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(64u, count - i));
            bool can_gemm = true;
            for (uint32_t r = 0u; r < chunk; ++r) {
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(r));
#endif
                if (dst_spans[i + r].data == nullptr || dst_spans[i + r].bytes < wire_len) {
                    can_gemm = false;
                    break;
                }
            }
            if (!can_gemm) {
                break;
            }
            if (enc->endpoint_cauchy_emits > 0x80000000u - chunk) {
                break;
            }
            uint32_t ks[64];
            uint8_t* bodies[64];
            for (uint32_t r = 0u; r < chunk; ++r) {
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(r));
#endif
                ks[r] = (enc->cauchy_cursor + r) & 0x7FFFFFFFu;
                bodies[r] = dst_spans[i + r].data + 8u;
            }
            const serval_status_t bst = r4_encoder_emit_cauchy_batch(enc->r4, ks, bodies, chunk, /*prevalidated=*/true);
            if (bst != SERVAL_OK) {
                return bst;
            }
            for (uint32_t r = 0u; r < chunk; ++r) {
                store_be64(dst_spans[i + r].data, pack_general_wire_hdr(true, sc, ks[r]));
                if (out_frames != nullptr) {
                    out_frames[i + r].end = sc;
                    out_frames[i + r].bytes = static_cast<uint32_t>(wire_len);
                    out_frames[i + r].flags = 1u;
                }
            }
            enc->cauchy_cursor = (enc->cauchy_cursor + chunk) & 0x7FFFFFFFu;
            enc->endpoint_cauchy_emits += chunk;
            if (eff_req.scope == SERVAL_TAIL) {
                enc->tail_mode = true;
            }
            i += chunk;
            *out_emitted = i;
        }
    }

    for (; i < count; ++i) {
        serval_frame_t fr{};
        const serval_status_t st = serval_encoder_emit_repair(
            enc, request, dst_spans[i].data, dst_spans[i].bytes, &fr);
        if (st != SERVAL_OK) {
            if (out_frames != nullptr && st == SERVAL_SIZE) {
                out_frames[i] = fr;
            }
            return st;
        }
        if (out_frames != nullptr) {
            out_frames[i] = fr;
        }
        *out_emitted = i + 1u;
    }
    return SERVAL_OK;
}

// ============================================================================
// Decoder (10)
// ============================================================================

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_create(
    const serval_stream_params_t* params,
    const serval_decoder_limits_t* limits,
    void* workspace,
    size_t workspace_bytes,
    serval_decoder_t** out_dec) {
    ByteSpan sp_p{}, sp_l{}, sp_out{}, sp_ws{};
    if (out_dec == nullptr || !make_span(out_dec, sizeof(*out_dec), sp_out)) {
        return SERVAL_INVALID;
    }
    if (params != nullptr) {
        if (!make_span(params, sizeof(*params), sp_p) || spans_overlap(sp_p, sp_out)) {
            return SERVAL_INVALID;
        }
    }
    if (limits != nullptr) {
        if (!make_span(limits, sizeof(*limits), sp_l) || spans_overlap(sp_l, sp_out)) {
            return SERVAL_INVALID;
        }
    }
    if (raw_overlaps_span_safe(workspace, workspace_bytes, sp_out)) {
        return SERVAL_INVALID;
    }
    *out_dec = nullptr;
    if (params == nullptr) {
        return SERVAL_INVALID;
    }
    if (workspace == nullptr || !make_span(workspace, workspace_bytes, sp_ws) ||
        spans_overlap(sp_ws, sp_p) ||
        (limits != nullptr && spans_overlap(sp_ws, sp_l))) {
        return SERVAL_INVALID;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_ALIGNMENT;
    }

    ResolvedConfig cfg{};
    const serval_status_t rst = resolve_config(*params, limits, SERVAL_V2_ROLE_DECODER, cfg);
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
    dec->needs_general_framing = cfg.needs_general_framing;
    dec->write_varlen_hdr = cfg.write_varlen_hdr;
    dec->has_r4_profile = cfg.has_r4_profile;
    dec->m2_fast_empty = true;
    dec->has_any_seen = false;
    dec->high_end_seen = 0u;
    dec->is_priority = (cfg.kind == BackendKind::Priority);
    dec->is_fixed = (cfg.v2.fixed_size != 0u);
    dec->fast_general_fixed = (cfg.kind == BackendKind::General && !cfg.needs_general_framing &&
                               dec->is_fixed && (limits == nullptr || limits->on_recovered == nullptr));
    dec->on_recovered = (limits != nullptr) ? limits->on_recovered : nullptr;
    dec->user_context = (limits != nullptr) ? limits->user_context : nullptr;
    dec->has_callback = (dec->on_recovered != nullptr);
    dec->cb_scratch = dec->has_callback ? (base + hdr_al) : nullptr;
    dec->max_packet_bytes = cfg.v2.max_source_bytes;
    dec->params = *params;
    dec->ws_base = workspace;
    dec->ws_bytes = workspace_bytes;
    dec->ws_addr = reinterpret_cast<uintptr_t>(workspace);
    dec->ws_end = dec->ws_addr + workspace_bytes;
    dec->coded_bytes = static_cast<uint32_t>(cfg.coded_bytes);
    dec->callback_delivered = 0u;
    dec->expired_count = 0u;
    dec->extra_inconsistent = 0u;

    void* sub_ws = base + sub_off;
    const size_t sub_ws_cap = workspace_bytes - sub_off;
    serval_status_t cst = SERVAL_INVALID;
    if (cfg.kind == BackendKind::General) {
        dec->m2 = nullptr;
        cst = m2_decoder_create(&cfg.v2, sub_ws, sub_ws_cap, &dec->m2);
        if (cst == SERVAL_OK) dec->m2_cold_pf = m2_decoder_has_cold_pf(dec->m2);
    } else if (cfg.kind == BackendKind::Tiny) {
        dec->t32 = nullptr;
        cst = t32_decoder_create(&cfg.v2, sub_ws, sub_ws_cap, &dec->t32);
    } else {
        dec->uep = nullptr;
        cst = uep_decoder_create(&cfg.v2, sub_ws, sub_ws_cap, &dec->uep);
    }
    if (cst != SERVAL_OK) {
        return cst;
    }
    dec->magic = kUnifiedDecMagic;
    *out_dec = dec;
    return SERVAL_OK;
}

SERVAL_API void SERVAL_CALL serval_decoder_destroy(serval_decoder_t* dec) {
    if (dec == nullptr || dec->magic != kUnifiedDecMagic) {
        return;
    }
    const bool was_in_cb = dec->in_callback;
    bool* const cb_flag = dec->cb_destroyed_flag;
    if (dec->kind == BackendKind::General) {
        m2_decoder_destroy(dec->m2);
    } else if (dec->kind == BackendKind::Tiny) {
        t32_decoder_destroy(dec->t32);
    } else {
        uep_decoder_destroy(dec->uep);
    }
    dec->in_callback = false;
    dec->cb_destroyed_flag = nullptr;
    dec->magic = 0u;
    dec->ws_base = nullptr;
    dec->ws_bytes = 0u;
    if (SERVAL_UNLIKELY(was_in_cb && cb_flag != nullptr)) {
        *cb_flag = true;
    }
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_reset(
    serval_decoder_t* dec,
    uint64_t epoch) {
    if (dec == nullptr || dec->magic != kUnifiedDecMagic || dec->in_callback) {
        return SERVAL_INVALID;
    }
    serval_status_t st = SERVAL_INVALID;
    if (dec->kind == BackendKind::General) {
        st = m2_decoder_reset(dec->m2, epoch);
        if (st == SERVAL_OK) dec->m2_cold_pf = m2_decoder_has_cold_pf(dec->m2);
    } else if (dec->kind == BackendKind::Tiny) {
        st = t32_decoder_reset(dec->t32, epoch);
    } else {
        st = uep_decoder_reset(dec->uep, epoch);
    }
    if (st == SERVAL_OK) {
        dec->params.epoch = epoch;
        dec->callback_delivered = 0u;
        dec->expired_count = 0u;
        dec->extra_inconsistent = 0u;
        dec->m2_fast_empty = true;
        dec->has_any_seen = false;
        dec->high_end_seen = 0u;
    }
    return st;
}

namespace {

SERVAL_NOINLINE serval_status_t decoder_add_source_slow(
    serval_decoder_t* dec,
    uint64_t seq,
    const uint8_t* data,
    size_t bytes,
    serval_priority_t priority) noexcept {
    if (priority > SERVAL_LOW || seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_INVALID;
    }
    if (!dec->is_priority && priority != SERVAL_HIGH) {
        return SERVAL_UNSUPPORTED;
    }
    if (bytes > 0u && data == nullptr) {
        return SERVAL_INVALID;
    }
    if (bytes > 0u && SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, data, bytes))) {
        return SERVAL_INVALID;
    }
    if (dec->is_fixed) {
        if (bytes != static_cast<size_t>(dec->max_packet_bytes)) {
            return SERVAL_SIZE;
        }
    } else if (bytes > static_cast<size_t>(dec->max_packet_bytes)) {
        return SERVAL_SIZE;
    }

    auto ingest_once = [&]() noexcept -> serval_status_t {
        if (dec->kind == BackendKind::Tiny) {
            return t32_decoder_add_source(dec->t32, seq, data, bytes);
        }
        if (dec->kind == BackendKind::Priority) {
            return uep_decoder_add_source(dec->uep, seq, priority, data, bytes);
        }
        if (dec->needs_general_framing) {
            return m2_decoder_add_source_framed(
                dec->m2, seq, data, bytes, dec->write_varlen_hdr, dec->m2_fast_empty);
        }
        return m2_decoder_add_source_fast(dec->m2, seq, data, dec->m2_fast_empty);
    };

    serval_status_t st = ingest_once();
    for (uint32_t tries = 0u; dec->has_callback && st == SERVAL_DRAIN && tries < 4096u; ++tries) {
        const serval_status_t dst = drain_recovered_to_callback(dec);
        if (dst != SERVAL_OK) return dst;
        st = ingest_once();
    }
    if (st >= 0) {
        if (!dec->has_any_seen || seq + 1u > dec->high_end_seen) {
            dec->has_any_seen = true;
            dec->high_end_seen = seq + 1u;
        }
    }
    if (st == SERVAL_EXPIRED && dec->kind != BackendKind::Priority) {
        ++dec->expired_count;
    }
    if (dec->has_callback) {
        const serval_status_t dst = drain_recovered_to_callback(dec, st >= 0);
        if (dst != SERVAL_OK) return dst;
    }
    return st;
}

}  // namespace

SERVAL_C_HOT_ALIGN64 SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_source(
    serval_decoder_t* dec,
    uint64_t seq,
    const uint8_t* data,
    size_t bytes,
    serval_priority_t priority) {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kUnifiedDecMagic ||
                        seq == std::numeric_limits<uint64_t>::max())) {
        return SERVAL_INVALID;
    }
    // fast_general_fixed is only set when !has_callback, so in_callback is guaranteed false on this path.
    if (SERVAL_LIKELY(dec->fast_general_fixed)) {
        if (SERVAL_UNLIKELY(priority != SERVAL_HIGH)) {
            return (priority > SERVAL_LOW) ? SERVAL_INVALID : SERVAL_UNSUPPORTED;
        }
        if (SERVAL_UNLIKELY(bytes > 0u &&
                            (data == nullptr || bad_or_ws_overlap(dec->ws_addr, dec->ws_end, data, bytes)))) {
            return SERVAL_INVALID;
        }
        if (SERVAL_UNLIKELY(bytes != dec->coded_bytes)) {
            return SERVAL_SIZE;
        }
        const serval_status_t st = m2_decoder_add_source_fast(dec->m2, seq, data, dec->m2_fast_empty);
        if (SERVAL_UNLIKELY(st == SERVAL_EXPIRED)) {
            ++dec->expired_count;
        }
        return st;
    }
    if (SERVAL_LIKELY(dec->kind == BackendKind::General && !dec->has_callback)) {
        if (SERVAL_UNLIKELY(priority != SERVAL_HIGH)) {
            return (priority > SERVAL_LOW) ? SERVAL_INVALID : SERVAL_UNSUPPORTED;
        }
        if (SERVAL_UNLIKELY(bytes > 0u &&
                            (data == nullptr || bad_or_ws_overlap(dec->ws_addr, dec->ws_end, data, bytes)))) {
            return SERVAL_INVALID;
        }
        if (dec->is_fixed) {
            if (SERVAL_UNLIKELY(bytes != static_cast<size_t>(dec->max_packet_bytes))) {
                return SERVAL_SIZE;
            }
        } else if (SERVAL_UNLIKELY(bytes > static_cast<size_t>(dec->max_packet_bytes))) {
            return SERVAL_SIZE;
        }
        const serval_status_t st =
            m2_decoder_add_source_framed(dec->m2, seq, data, bytes, dec->write_varlen_hdr, dec->m2_fast_empty, true);
        if (SERVAL_UNLIKELY(st == SERVAL_EXPIRED)) {
            ++dec->expired_count;
        }
        return st;
    }
    if (dec->kind == BackendKind::Tiny && SERVAL_LIKELY(!dec->has_callback)) {
        if (SERVAL_UNLIKELY(priority != SERVAL_HIGH)) {
            return (priority > SERVAL_LOW) ? SERVAL_INVALID : SERVAL_UNSUPPORTED;
        }
        if (SERVAL_UNLIKELY(bytes > 0u &&
                            (data == nullptr || bad_or_ws_overlap(dec->ws_addr, dec->ws_end, data, bytes)))) {
            return SERVAL_INVALID;
        }
        if (dec->is_fixed) {
            if (SERVAL_UNLIKELY(bytes != static_cast<size_t>(dec->max_packet_bytes))) {
                return SERVAL_SIZE;
            }
        } else if (SERVAL_UNLIKELY(bytes > static_cast<size_t>(dec->max_packet_bytes))) {
            return SERVAL_SIZE;
        }
        const serval_status_t st = t32_decoder_add_source(dec->t32, seq, data, bytes);
        if (SERVAL_UNLIKELY(st == SERVAL_EXPIRED)) {
            ++dec->expired_count;
        }
        return st;
    }
    if (SERVAL_UNLIKELY(dec->in_callback)) {
        return SERVAL_INVALID;
    }
    return decoder_add_source_slow(dec, seq, data, bytes, priority);
}

namespace {

[[nodiscard]] SERVAL_FORCE_INLINE uint64_t effective_general_high_end(
    const serval_decoder_t* dec, bool& out_has_any) noexcept {
    const uint64_t m2_hi = m2_decoder_high_end(dec->m2);
    if (!dec->has_any_seen) {
        out_has_any = (m2_hi != 0u);
        return m2_hi;
    }
    out_has_any = true;
    return (m2_hi > dec->high_end_seen) ? m2_hi : dec->high_end_seen;
}

[[nodiscard]] SERVAL_FORCE_INLINE uint64_t effective_tiny_high_end(
    const serval_decoder_t* dec, bool& out_has_any) noexcept {
    const uint64_t t32_hi = t32_decoder_high_end(dec->t32);
    if (!dec->has_any_seen) {
        out_has_any = (t32_hi != 0u);
        return t32_hi;
    }
    out_has_any = true;
    return (t32_hi > dec->high_end_seen) ? t32_hi : dec->high_end_seen;
}

SERVAL_NOINLINE serval_status_t decoder_add_repair_slow(
    serval_decoder_t* dec,
    const uint8_t* wire,
    size_t bytes) noexcept {
    if (SERVAL_UNLIKELY(bytes == 0u)) {
        return SERVAL_SIZE;
    }
    if (SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, wire, bytes))) {
        return SERVAL_INVALID;
    }
    if (SERVAL_LIKELY(!dec->has_callback) && dec->kind == BackendKind::Priority) {
        return uep_decoder_add_repair_wire(dec->uep, wire, bytes);
    }

    uint64_t resolved_end = 0u;
    auto ingest_once = [&]() noexcept -> serval_status_t {
        if (dec->kind == BackendKind::Tiny) {
            if (bytes != kT32WireBytes) {
                return SERVAL_SIZE;
            }
            bool ref_any = false;
            const uint64_t ref_end = effective_tiny_high_end(dec, ref_any);
            if (!unpack_tiny_wire_hdr(wire, ref_any, ref_end, resolved_end)) {
                ++dec->extra_inconsistent;
                return SERVAL_INCONSISTENT;
            }
            return t32_decoder_add_repair_wire(dec->t32, resolved_end - 1u, wire, bytes, true);
        }
        if (dec->kind == BackendKind::Priority) {
            return uep_decoder_add_repair_wire(dec->uep, wire, bytes);
        }
        const size_t expected_wire = 8u + dec->coded_bytes;
        if (bytes != expected_wire) {
            return SERVAL_SIZE;
        }
        const uint64_t wire_hdr = load_be64(wire);
        bool is_cauchy = false;
        uint64_t tagged_id = 0u;
        bool ref_any = false;
        const uint64_t ref_end = effective_general_high_end(dec, ref_any);
        if (!unpack_general_wire_hdr(
                wire_hdr, ref_any, ref_end, is_cauchy, tagged_id, resolved_end) ||
            (!is_cauchy && !dec->has_r4_profile)) {
            ++dec->extra_inconsistent;
            return SERVAL_INCONSISTENT;
        }
        const serval_status_t gst =
            m2_decoder_add_repair(dec->m2, tagged_id, resolved_end - 1u, wire + 8u, dec->coded_bytes);
        dec->m2_fast_empty = m2_decoder_is_fast_empty(dec->m2);
        return gst;
    };

    serval_status_t st = ingest_once();
    for (uint32_t tries = 0u; dec->has_callback && st == SERVAL_DRAIN && tries < 4096u; ++tries) {
        const serval_status_t dst = drain_recovered_to_callback(dec);
        if (dst != SERVAL_OK) return dst;
        st = ingest_once();
    }
    if (st >= 0 && (dec->kind == BackendKind::General || dec->kind == BackendKind::Tiny) &&
        (!dec->has_any_seen || resolved_end > dec->high_end_seen)) {
        dec->has_any_seen = true;
        dec->high_end_seen = resolved_end;
    }
    if (st == SERVAL_EXPIRED && dec->kind != BackendKind::Priority) {
        ++dec->expired_count;
    }
    if (dec->has_callback) {
        const serval_status_t dst = drain_recovered_to_callback(dec, st >= 0);
        if (dst != SERVAL_OK) return dst;
    }
    return st;
}

}  // namespace

SERVAL_C_HOT_ALIGN64 SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_repair(
    serval_decoder_t* dec,
    const uint8_t* wire,
    size_t bytes) {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kUnifiedDecMagic || wire == nullptr)) {
        return SERVAL_INVALID;
    }
    // General repair wire layout is identical for fixed and varlen framing when !has_callback.
    // !has_callback guarantees in_callback is false on this path.
    if (SERVAL_LIKELY(dec->kind == BackendKind::General && !dec->has_callback)) {
        if (SERVAL_UNLIKELY(bytes != 8u + dec->coded_bytes)) {
            if (bytes > 0u && bad_or_ws_overlap(dec->ws_addr, dec->ws_end, wire, bytes)) {
                return SERVAL_INVALID;
            }
            return SERVAL_SIZE;
        }
        if (SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, wire, bytes))) {
            return SERVAL_INVALID;
        }
        const uint64_t wire_hdr = load_be64(wire);
        bool is_cauchy = false;
        uint64_t tagged_id = 0u;
        uint64_t win_end = 0u;
        bool ref_any = false;
        const uint64_t ref_end = effective_general_high_end(dec, ref_any);
        if (SERVAL_UNLIKELY(!unpack_general_wire_hdr(
                wire_hdr, ref_any, ref_end, is_cauchy, tagged_id, win_end) ||
                (!is_cauchy && !dec->has_r4_profile))) {
            ++dec->extra_inconsistent;
            return SERVAL_INCONSISTENT;
        }
        const serval_status_t st =
            m2_decoder_add_repair_fast_fixed(dec->m2, tagged_id, win_end - 1u, wire + 8u, dec->m2_fast_empty);
        if (SERVAL_LIKELY(st >= 0)) {
            const uint64_t cur_end = dec->high_end_seen;
            dec->high_end_seen = (win_end > cur_end) ? win_end : cur_end;
            dec->has_any_seen = true;
        }
        if (SERVAL_UNLIKELY(st == SERVAL_EXPIRED)) {
            ++dec->expired_count;
        }
        return st;
    }
    if (SERVAL_UNLIKELY(dec->in_callback)) {
        return SERVAL_INVALID;
    }
    if (dec->kind == BackendKind::Tiny && SERVAL_LIKELY(!dec->has_callback)) {
        if (SERVAL_UNLIKELY(bytes == 0u)) {
            return SERVAL_SIZE;
        }
        if (SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, wire, bytes))) {
            return SERVAL_INVALID;
        }
        if (SERVAL_UNLIKELY(bytes != kT32WireBytes)) {
            return SERVAL_SIZE;
        }
        uint64_t resolved_end = 0u;
        bool ref_any = false;
        const uint64_t ref_end = effective_tiny_high_end(dec, ref_any);
        if (SERVAL_UNLIKELY(!unpack_tiny_wire_hdr(wire, ref_any, ref_end, resolved_end))) {
            ++dec->extra_inconsistent;
            return SERVAL_INCONSISTENT;
        }
        const serval_status_t st = t32_decoder_add_repair_wire(dec->t32, resolved_end - 1u, wire, bytes, true);
        if (SERVAL_LIKELY(st >= 0)) {
            const uint64_t cur_end = dec->high_end_seen;
            dec->high_end_seen = (resolved_end > cur_end) ? resolved_end : cur_end;
            dec->has_any_seen = true;
        }
        if (SERVAL_UNLIKELY(st == SERVAL_EXPIRED)) {
            ++dec->expired_count;
        }
        return st;
    }

    return decoder_add_repair_slow(dec, wire, bytes);
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_repair_batch(
    serval_decoder_t* dec,
    const serval_span_t* repairs,
    size_t count,
    serval_status_t* out_statuses,
    size_t* out_consumed) {
    ByteSpan sp_ws{}, sp_cons{}, sp_rep{}, sp_sts{};
    if (out_consumed == nullptr || !make_span(out_consumed, sizeof(*out_consumed), sp_cons)) {
        return SERVAL_INVALID;
    }
    // Validate that sp_cons (out_consumed) does NOT overlap ANY input/workspace/output buffer
    // BEFORE zeroing *out_consumed on any early-error or success path (A-05 / R2-A3 P1-3)!
    const bool dec_valid = (dec != nullptr && dec->magic == kUnifiedDecMagic);
    if (dec_valid && (!make_span(dec->ws_base, dec->ws_bytes, sp_ws) || spans_overlap(sp_ws, sp_cons))) {
        return SERVAL_INVALID;
    }
    size_t rep_bytes = 0u, st_bytes = 0u;
    if (!checked_mul_sz(count, sizeof(serval_span_t), rep_bytes)) {
        return SERVAL_INVALID;
    }
    if (count > 0u && repairs != nullptr) {
        if (!make_span(repairs, rep_bytes, sp_rep) || spans_overlap(sp_rep, sp_cons)) {
            return SERVAL_INVALID;
        }
        for (size_t i = 0u; i < count; ++i) {
            if (raw_overlaps_span_safe(repairs[i].data, repairs[i].bytes, sp_cons)) {
                return SERVAL_INVALID;
            }
        }
    }
    if (out_statuses != nullptr) {
        if (!checked_mul_sz(count, sizeof(serval_status_t), st_bytes)) {
            return SERVAL_INVALID;
        }
        if (count > 0u && (!make_span(out_statuses, st_bytes, sp_sts) || spans_overlap(sp_sts, sp_cons))) {
            return SERVAL_INVALID;
        }
    }

    // sp_cons is now verified disjoint from all caller & workspace spans; safe to zero *out_consumed!
    *out_consumed = 0u;
    if (!dec_valid || dec->in_callback) {
        return SERVAL_INVALID;
    }
    if (count > 0u && repairs == nullptr) {
        return SERVAL_INVALID;
    }
    if (!make_span(repairs, rep_bytes, sp_rep) || spans_overlap(sp_ws, sp_rep)) {
        return SERVAL_INVALID;
    }
    if (out_statuses != nullptr) {
        if (!make_span(out_statuses, st_bytes, sp_sts) ||
            spans_overlap(sp_ws, sp_sts) ||
            spans_overlap(sp_rep, sp_sts)) {
            return SERVAL_INVALID;
        }
    }
    for (size_t i = 0u; i < count; ++i) {
        if (out_statuses != nullptr && raw_overlaps_span_safe(repairs[i].data, repairs[i].bytes, sp_sts)) {
            return SERVAL_INVALID;
        }
    }
    if (count == 0u) {
        return SERVAL_OK;
    }

    if (dec->kind == BackendKind::General && count >= 32u) {
        bool all_spans_valid = true;
        for (size_t i = 0u; i < count; ++i) {
            ByteSpan ri{};
            if (repairs[i].data == nullptr || repairs[i].bytes == 0u ||
                !make_span(repairs[i].data, repairs[i].bytes, ri) ||
                spans_overlap(sp_ws, ri) ||
                spans_overlap(sp_cons, ri) ||
                (out_statuses != nullptr && spans_overlap(sp_sts, ri))) {
                all_spans_valid = false;
                break;
            }
        }
        if (all_spans_valid) {
            if (dec->has_callback && !dec->m2_fast_empty) {
                const serval_status_t dst = drain_recovered_to_callback(dec);
                if (dst != SERVAL_OK) {
                    if (out_statuses != nullptr) {
                        out_statuses[0] = dst;
                    }
                    return dst;
                }
            }
            uint64_t resolved_end = 0u;
            serval_status_t bst = SERVAL_OK;
            bool ref_any = false;
            const uint64_t ref_end = effective_general_high_end(dec, ref_any);
            if (m2_decoder_try_cauchy_batch(dec->m2, repairs, count,
                                            ref_any, ref_end,
                                            resolved_end, bst, dec->m2_fast_empty)) {
                if (!dec->has_any_seen || resolved_end > dec->high_end_seen) {
                    dec->has_any_seen = true;
                    dec->high_end_seen = resolved_end;
                }
                if (out_statuses != nullptr) {
                    for (size_t i = 0u; i < count; ++i) {
                        out_statuses[i] = SERVAL_OK;
                    }
                }
                *out_consumed = count;
                if (dec->has_callback) {
                    const serval_status_t dst = drain_recovered_to_callback(dec);
                    if (dst != SERVAL_OK) return dst;
                }
                return bst;
            }
        }
    }

    for (size_t i = 0u; i < count; ++i) {
        if (repairs[i].data != nullptr && repairs[i].bytes > 0u) {
            ByteSpan ri{};
            if (!make_span(repairs[i].data, repairs[i].bytes, ri) ||
                spans_overlap(sp_ws, ri)) {
                if (out_statuses != nullptr) {
                    out_statuses[i] = SERVAL_INVALID;
                }
                return SERVAL_INVALID;
            }
        }
        const serval_status_t st =
            serval_decoder_add_repair(dec, repairs[i].data, repairs[i].bytes);
        if (out_statuses != nullptr) {
            out_statuses[i] = st;
        }
        if (st >= 0) {
            *out_consumed = i + 1u;
            continue;
        }
        return st;
    }
    return SERVAL_OK;
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_peek_recovered(
    const serval_decoder_t* dec,
    serval_packet_t* out_packet) {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kUnifiedDecMagic || out_packet == nullptr)) {
        return SERVAL_INVALID;
    }
    if (SERVAL_UNLIKELY(bad_or_ws_overlap(dec->ws_addr, dec->ws_end, out_packet, sizeof(*out_packet)))) {
        return SERVAL_INVALID;
    }
    if (SERVAL_LIKELY(dec->kind == BackendKind::General)) {
        if (SERVAL_LIKELY(dec->m2_fast_empty)) {
            out_packet->seq = 0u;
            out_packet->bytes = 0u;
            out_packet->priority = SERVAL_HIGH;
            return SERVAL_EMPTY;
        }
        return m2_decoder_peek_packet(dec->m2, out_packet);
    }
    if (dec->kind == BackendKind::Tiny) {
        return t32_decoder_peek_recovered(dec->t32, out_packet);
    }
    return uep_decoder_peek_recovered(dec->uep, out_packet);
}

SERVAL_C_HOT_ALIGN64 SERVAL_API serval_status_t SERVAL_CALL serval_decoder_pop_recovered(
    serval_decoder_t* dec,
    uint8_t* dst,
    size_t capacity,
    serval_packet_t* out_packet) {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kUnifiedDecMagic ||
                        dec->in_callback || out_packet == nullptr)) {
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
            if (SERVAL_UNLIKELY(dec->m2_cold_pf)) {
                m2_decoder_prefetch_next_slot(dec->m2);
            }
            out_packet->seq = 0u;
            out_packet->bytes = 0u;
            out_packet->priority = SERVAL_HIGH;
            return SERVAL_EMPTY;
        }
        return m2_decoder_pop_packet(dec->m2, dst, capacity, out_packet, dec->m2_fast_empty);
    }
    return pop_recovered_internal(dec, dst, capacity, out_packet);
}

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_flush(
    serval_decoder_t* dec) {
    if (dec == nullptr || dec->magic != kUnifiedDecMagic || dec->in_callback) {
        return SERVAL_INVALID;
    }
    auto flush_once = [&]() noexcept -> serval_status_t {
        if (dec->kind == BackendKind::General) {
            const serval_status_t fst = m2_decoder_flush_horizon(dec->m2);
            dec->m2_fast_empty = m2_decoder_is_fast_empty(dec->m2);
            return fst;
        }
        if (dec->kind == BackendKind::Tiny) {
            return t32_decoder_flush(dec->t32);
        }
        return uep_decoder_flush(dec->uep);
    };

    serval_status_t st = flush_once();
    for (uint32_t tries = 0u; dec->has_callback && st == SERVAL_DRAIN && tries < 4096u; ++tries) {
        const serval_status_t dst = drain_recovered_to_callback(dec);
        if (dst != SERVAL_OK) return dst;
        st = flush_once();
    }
    if (dec->has_callback) {
        const serval_status_t dst = drain_recovered_to_callback(dec, st >= 0);
        if (dst != SERVAL_OK) return dst;
    }
    return st;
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
    out_stats->inconsistent = s.inconsistent_rejected;
    out_stats->expired = s.late_packets_dropped;
    out_stats->projected = s.projected_vars;
    out_stats->pivots = s.active_pivots;
    out_stats->variables = s.active_vars;
    out_stats->deferred = 0u;
    out_stats->queued = s.pending_deliveries;
    return SERVAL_OK;
}

}  // extern "C"
