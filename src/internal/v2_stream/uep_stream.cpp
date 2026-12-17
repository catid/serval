// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Experimental Serval v2 Variable-Length & Causal Multi-Tier UEP Streaming Profile
// (SERVAL_WIRE_V2_STREAM_UEP = 101u, compiled only when SERVAL_ENABLE_EXPERIMENTAL_V2=ON).
// Strictly baseline-ISA pure, zero hot-path heap allocations, < 4 KiB stack frames.

#include "internal/v2_stream/uep_stream.hpp"

#include <algorithm>
#include <cstring>

#include "internal/kernels/kernels.hpp"
#include "serval/tower.hpp"

namespace serval::v2::stream {

#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2

namespace {

inline constexpr uint8_t kUepHdrModeAll = 0xA0u;
inline constexpr uint8_t kUepHdrModeMask64 = 0xA1u;
inline constexpr uint8_t kUepHdrModeRuns4 = 0xA2u;

[[nodiscard]] inline uint16_t load_le16_u(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline void store_le16_u(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

[[nodiscard]] inline uint64_t load_le64_u(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8u * i);
    }
    return v;
}

[[nodiscard]] uint16_t uep_crc16_step(uint16_t crc, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0u; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1u);
        }
    }
    return crc;
}

[[nodiscard]] uint16_t compute_uep_hdr_crc16(const uint8_t hdr14[14],
                                             uint64_t session_epoch,
                                             uint64_t repair_ord,
                                             uint64_t newest_seq) noexcept {
    uint16_t crc = uep_crc16_step(0xFFFFu, hdr14, 14u);
    uint8_t aux[24]{};
    store_le64(aux + 0u, session_epoch);
    store_le64(aux + 8u, repair_ord);
    store_le64(aux + 16u, newest_seq);
    return uep_crc16_step(crc, aux, sizeof(aux));
}

// Disjoint Cauchy evaluation coordinate over GF(2^32):
//   - X_r has bit 31 == 1 via odd multiplicative bijection mod 2^31.
//   - Y_s has bit 31 == 0 (seq & 0x7FFFFFFFu).
// Guarantees X_r != Y_s, pairwise distinct X_r across 2^31 repairs, and
// 100% non-singular Cauchy minors over GF(2^32) (ShiftedCauchy.lean).
[[nodiscard]] uint32_t uep_cauchy_coeff(uint64_t session_epoch,
                                        uint64_t repair_ord,
                                        uint64_t source_seq) noexcept {
    const uint64_t r_mix = ((repair_ord ^ (session_epoch * 0x9E3779B97F4A7C15ULL)) * 0x5851F42D4C957F2DULL) +
                           (session_epoch ^ 0x14057B7EF767814FULL);
    const uint32_t x_r = 0x80000000u | static_cast<uint32_t>((r_mix >> 17u) & 0x7FFFFFFFu);
    const uint32_t y_s = static_cast<uint32_t>(source_seq & 0x7FFFFFFFu);
    return serval::gf32_inv(x_r ^ y_s);
}

// Fixed-stride 4-byte word-interleaved planar SIMD helpers:
//   plane[0] = base + 0*P  (byte 4k + 0)
//   plane[1] = base + 2*P  (byte 4k + 2, tower hi-half of pair A)
//   plane[2] = base + 1*P  (byte 4k + 1, tower lo-half of pair B)
//   plane[3] = base + 3*P  (byte 4k + 3, tower hi-half of pair B)
// Every plane base is 64B-aligned (`P % 64 == 0`), and `q_simd` (`<= P`, multiple of 64)
// clamps SIMD work to the active high-water mark!
void pack_logical_to_planar(uint8_t* slot_base,
                            size_t plane_stride,
                            const uint8_t* data,
                            uint16_t actual_len,
                            uint16_t& out_qwire) noexcept {
    uint8_t* p0 = slot_base;
    uint8_t* p2 = slot_base + plane_stride;
    uint8_t* p1 = slot_base + 2u * plane_stride;
    uint8_t* p3 = slot_base + 3u * plane_stride;
    std::memset(slot_base, 0, 4u * plane_stride);

    const size_t total_logical = 2u + static_cast<size_t>(actual_len);
    const uint16_t qw = static_cast<uint16_t>((total_logical + 3u) >> 2u);
    out_qwire = qw;

    for (size_t b = 0u; b < total_logical; ++b) {
        const uint8_t val = (b == 0u)
                                ? static_cast<uint8_t>(actual_len & 0xFFu)
                                : ((b == 1u) ? static_cast<uint8_t>((actual_len >> 8u) & 0xFFu)
                                             : data[b - 2u]);
        const size_t k = b >> 2u;
        switch (b & 3u) {
            case 0u: p0[k] = val; break;
            case 1u: p2[k] = val; break;
            case 2u: p1[k] = val; break;
            default: p3[k] = val; break;
        }
    }
}

[[nodiscard]] bool unpack_planar_to_logical(const uint8_t* slot_base,
                                            size_t plane_stride,
                                            uint32_t max_packet_bytes,
                                            uint8_t* out_data,
                                            size_t out_cap,
                                            size_t& out_actual_len) noexcept {
    const uint8_t* p0 = slot_base;
    const uint8_t* p2 = slot_base + plane_stride;
    const uint8_t* p1 = slot_base + 2u * plane_stride;
    const uint8_t* p3 = slot_base + 3u * plane_stride;

    const uint16_t actual_len = static_cast<uint16_t>(p0[0]) | (static_cast<uint16_t>(p2[0]) << 8u);
    if (actual_len == 0u || actual_len > max_packet_bytes) {
        return false;
    }
    out_actual_len = actual_len;
    if (out_data == nullptr) {
        return true;
    }
    if (out_cap < actual_len) {
        return false;
    }
    for (size_t i = 0u; i < actual_len; ++i) {
        const size_t b = i + 2u;
        const size_t k = b >> 2u;
        switch (b & 3u) {
            case 0u: out_data[i] = p0[k]; break;
            case 1u: out_data[i] = p2[k]; break;
            case 2u: out_data[i] = p1[k]; break;
            default: out_data[i] = p3[k]; break;
        }
    }
    return true;
}

inline void planar_mul_add_gf32(const serval::KernelTable& kt,
                                uint8_t* dst_base,
                                const uint8_t* src_base,
                                size_t plane_stride,
                                uint32_t c,
                                size_t q_simd) noexcept {
    if (c == 0u || q_simd == 0u) return;
    uint8_t* const d[4] = {
        dst_base,
        dst_base + 2u * plane_stride,
        dst_base + plane_stride,
        dst_base + 3u * plane_stride,
    };
    const uint8_t* const s[4] = {
        src_base,
        src_base + 2u * plane_stride,
        src_base + plane_stride,
        src_base + 3u * plane_stride,
    };
    if (c == 1u) {
        for (uint32_t p = 0u; p < 4u; ++p) kt.xor_buf(d[p], s[p], q_simd);
        return;
    }
    if (c < 256u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t p = 0u; p < 4u; ++p) kt.mul_add_gf8(d[p], s[p], c8, q_simd);
        return;
    }
    if (c < 65536u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        kt.mul_add_gf16(d[0], d[1], s[0], s[1], c16, q_simd);
        kt.mul_add_gf16(d[2], d[3], s[2], s[3], c16, q_simd);
        return;
    }
    kt.mul_add_gf32(d, s, c, q_simd);
}

inline void planar_scale_gf32(const serval::KernelTable& kt,
                              uint8_t* dst_base,
                              size_t plane_stride,
                              uint32_t c,
                              size_t q_simd) noexcept {
    if (c == 1u || q_simd == 0u) return;
    if (c == 0u) {
        std::memset(dst_base, 0, 4u * plane_stride);
        return;
    }
    uint8_t* const d[4] = {
        dst_base,
        dst_base + 2u * plane_stride,
        dst_base + plane_stride,
        dst_base + 3u * plane_stride,
    };
    const uint8_t* const s[4] = {d[0], d[1], d[2], d[3]};
    if (c < 256u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t p = 0u; p < 4u; ++p) kt.scale_gf8(d[p], s[p], c8, q_simd);
        return;
    }
    if (c < 65536u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        kt.scale_gf16(d[0], d[1], s[0], s[1], c16, q_simd);
        kt.scale_gf16(d[2], d[3], s[2], s[3], c16, q_simd);
        return;
    }
    kt.scale_gf32(d, s, c, q_simd);
}

[[nodiscard]] inline size_t round_qwire_to_qsimd(uint16_t q_wire, size_t plane_stride) noexcept {
    const size_t q = ((static_cast<size_t>(q_wire) + 63u) / 64u) * 64u;
    return (q == 0u) ? 64u : std::min(q, plane_stride);
}

struct EncLayout {
    size_t plane_stride = 0u;
    size_t slot_bytes = 0u;
    uint32_t ring_cap = 0u;
    size_t off_planar = 0u;
    size_t off_work = 0u;
    size_t off_qwire = 0u;
    size_t off_tier = 0u;
    size_t total_bytes = 0u;
};

}  // namespace

struct UepEncoder {
    uint64_t magic = kUepEncMagicTag;
    serval_v2_options_t opts{};
    const serval::KernelTable* kt = nullptr;
    EncLayout layout{};
    uint64_t session_epoch = 0u;
    uint64_t next_seq = 0u;
    uint8_t* ring_planar = nullptr;
    uint8_t* work_planar = nullptr;
    uint16_t* ring_qwire = nullptr;
    uint8_t* ring_tier = nullptr;
};

namespace {

[[nodiscard]] bool compute_enc_layout(const serval_v2_options_t& opts, EncLayout& out) noexcept {
    if (opts.w < 16u || opts.w > 256u || opts.packet_bytes == 0u || opts.packet_bytes > 16384u) {
        return false;
    }
    out.plane_stride = ((static_cast<size_t>(opts.packet_bytes) + 2u + 255u) / 256u) * 64u;
    out.slot_bytes = 4u * out.plane_stride;
    out.ring_cap = opts.w;

    size_t cur = 0u;
    if (!align_up_64(sizeof(UepEncoder), cur)) return false;
    out.off_planar = cur;
    size_t ring_planar_b = 0u;
    if (!checked_mul_sz(out.ring_cap, out.slot_bytes, ring_planar_b)) return false;
    if (!checked_add_sz(cur, ring_planar_b, cur) || !align_up_64(cur, cur)) return false;

    out.off_work = cur;
    if (!checked_add_sz(cur, out.slot_bytes, cur) || !align_up_64(cur, cur)) return false;

    out.off_qwire = cur;
    if (!checked_add_sz(cur, static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), cur) ||
        !align_up_64(cur, cur)) {
        return false;
    }
    out.off_tier = cur;
    if (!checked_add_sz(cur, static_cast<size_t>(out.ring_cap), cur) || !align_up_64(cur, cur)) {
        return false;
    }
    out.total_bytes = cur;
    return true;
}

}  // namespace

namespace {

struct DecLayout {
    size_t plane_stride = 0u;
    size_t slot_bytes = 0u;
    uint32_t ring_cap = 0u;
    uint32_t u_cap = 0u;
    uint32_t v_max = 0u;
    size_t off_ring_planar = 0u;
    size_t off_piv_planar = 0u;
    size_t off_work_planar = 0u;
    size_t off_ring_seq = 0u;
    size_t off_ring_qwire = 0u;
    size_t off_ring_state = 0u;
    size_t off_var_seq = 0u;
    size_t off_var_piv = 0u;
    size_t off_var_used = 0u;
    size_t off_piv_coeffs = 0u;
    size_t off_piv_lead = 0u;
    size_t off_piv_qsimd = 0u;
    size_t off_piv_used = 0u;
    size_t off_work_coeffs = 0u;
    size_t off_active_seqs = 0u;
    size_t off_deliv_seq = 0u;
    size_t total_bytes = 0u;
};

}  // namespace

struct UepDecoder {
    uint64_t magic = kUepDecMagicTag;
    serval_v2_options_t opts{};
    const serval::KernelTable* kt = nullptr;
    DecLayout layout{};
    uint64_t session_epoch = 0u;
    uint64_t highest_seq_seen = 0u;
    bool has_seen_any = false;
    uint32_t deliv_head = 0u;
    uint32_t deliv_count = 0u;

    uint8_t* ring_planar = nullptr;
    uint8_t* piv_planar = nullptr;
    uint8_t* work_planar = nullptr;
    uint64_t* ring_seq = nullptr;
    uint16_t* ring_qwire = nullptr;
    uint8_t* ring_state = nullptr;

    uint64_t* var_seq = nullptr;
    int32_t* var_piv = nullptr;
    uint8_t* var_used = nullptr;

    uint32_t* piv_coeffs = nullptr;
    int32_t* piv_lead = nullptr;
    uint16_t* piv_qsimd = nullptr;
    uint8_t* piv_used = nullptr;

    uint32_t* work_coeffs = nullptr;
    uint64_t* active_seqs = nullptr;
    uint64_t* deliv_seq = nullptr;
};

namespace {

[[nodiscard]] bool compute_dec_layout(const serval_v2_options_t& opts, DecLayout& out) noexcept {
    if (opts.w < 16u || opts.w > 256u || opts.packet_bytes == 0u || opts.packet_bytes > 16384u) {
        return false;
    }
    if (opts.u_cap == 0u || opts.u_cap > 256u || opts.v_max < opts.u_cap || opts.v_max > 512u ||
        opts.reorder_capacity > 64u) {
        return false;
    }
    out.plane_stride = ((static_cast<size_t>(opts.packet_bytes) + 2u + 255u) / 256u) * 64u;
    out.slot_bytes = 4u * out.plane_stride;
    out.ring_cap = opts.w + opts.reorder_capacity + 64u;
    out.u_cap = opts.u_cap;
    out.v_max = opts.v_max;

    size_t cur = 0u;
    auto bump = [&](size_t bytes, size_t& off_out) noexcept -> bool {
        if (!align_up_64(cur, cur)) return false;
        off_out = cur;
        return checked_add_sz(cur, bytes, cur);
    };

    cur = sizeof(UepDecoder);
    size_t sz = 0u;
    if (!checked_mul_sz(out.ring_cap, out.slot_bytes, sz) || !bump(sz, out.off_ring_planar)) return false;
    if (!checked_mul_sz(out.u_cap, out.slot_bytes, sz) || !bump(sz, out.off_piv_planar)) return false;
    if (!bump(out.slot_bytes, out.off_work_planar)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(uint64_t), out.off_ring_seq)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_ring_qwire)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap), out.off_ring_state)) return false;
    if (!bump(static_cast<size_t>(out.v_max) * sizeof(uint64_t), out.off_var_seq)) return false;
    if (!bump(static_cast<size_t>(out.v_max) * sizeof(int32_t), out.off_var_piv)) return false;
    if (!bump(static_cast<size_t>(out.v_max), out.off_var_used)) return false;
    if (!checked_mul_sz(static_cast<size_t>(out.u_cap) * out.v_max, sizeof(uint32_t), sz) ||
        !bump(sz, out.off_piv_coeffs)) {
        return false;
    }
    if (!bump(static_cast<size_t>(out.u_cap) * sizeof(int32_t), out.off_piv_lead)) return false;
    if (!bump(static_cast<size_t>(out.u_cap) * sizeof(uint16_t), out.off_piv_qsimd)) return false;
    if (!bump(static_cast<size_t>(out.u_cap), out.off_piv_used)) return false;
    if (!bump(static_cast<size_t>(out.v_max) * sizeof(uint32_t), out.off_work_coeffs)) return false;
    if (!bump(256u * sizeof(uint64_t), out.off_active_seqs)) return false;
    if (!bump((static_cast<size_t>(out.v_max) + 16u) * sizeof(uint64_t), out.off_deliv_seq)) return false;
    if (!align_up_64(cur, out.total_bytes)) return false;
    return true;
}

}  // namespace

serval_status_t uep_encoder_workspace_bytes(const serval_v2_options_t* opts,
                                            size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    EncLayout lay{};
    if (!compute_enc_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    *out_bytes = lay.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_create(const serval_v2_options_t* opts,
                                   void* workspace,
                                   size_t workspace_bytes,
                                   UepEncoder** out_enc) noexcept {
    if (opts == nullptr || workspace == nullptr || out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_enc = nullptr;
    if (!is_aligned_64(workspace)) return SERVAL_STATUS_BAD_ALIGNMENT;
    EncLayout lay{};
    if (!compute_enc_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    if (workspace_bytes < lay.total_bytes) return SERVAL_STATUS_WORKSPACE_TOO_SMALL;

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) return kst;

    auto* base = static_cast<uint8_t*>(workspace);
    std::memset(base, 0, lay.total_bytes);
    auto* enc = reinterpret_cast<UepEncoder*>(base);
    enc->magic = kUepEncMagicTag;
    enc->opts = *opts;
    enc->kt = kt;
    enc->layout = lay;
    enc->session_epoch = opts->session_epoch;
    enc->next_seq = 0u;
    enc->ring_planar = base + lay.off_planar;
    enc->work_planar = base + lay.off_work;
    enc->ring_qwire = reinterpret_cast<uint16_t*>(base + lay.off_qwire);
    enc->ring_tier = base + lay.off_tier;

    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_reset(UepEncoder* enc, uint64_t session_epoch) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag) return SERVAL_STATUS_INVALID_ARGUMENT;
    enc->session_epoch = session_epoch;
    enc->next_seq = 0u;
    std::memset(enc->ring_qwire, 0, static_cast<size_t>(enc->layout.ring_cap) * sizeof(uint16_t));
    std::memset(enc->ring_tier, 0, enc->layout.ring_cap);
    return SERVAL_STATUS_OK;
}

void uep_encoder_destroy(UepEncoder* enc) noexcept {
    if (enc != nullptr && enc->magic == kUepEncMagicTag) {
        enc->magic = 0u;
    }
}

serval_status_t uep_encoder_add_source(UepEncoder* enc,
                                       uint64_t seq,
                                       const uint8_t* data,
                                       size_t data_bytes) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes == 0u || data_bytes > enc->opts.packet_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (seq != enc->next_seq) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t slot = static_cast<uint32_t>(seq % enc->layout.ring_cap);
    uint8_t tier = 0u;
    if ((enc->opts.flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0u) {
        tier = (data[0] <= 2u) ? data[0] : 2u;
    }
    uint16_t qw = 0u;
    pack_logical_to_planar(
        enc->ring_planar + static_cast<size_t>(slot) * enc->layout.slot_bytes,
        enc->layout.plane_stride,
        data,
        static_cast<uint16_t>(data_bytes),
        qw);
    enc->ring_qwire[slot] = qw;
    enc->ring_tier[slot] = tier;
    enc->next_seq = seq + 1u;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_emit_repair(UepEncoder* enc,
                                        uint64_t repair_ord,
                                        uint8_t* out_wire,
                                        size_t out_cap,
                                        size_t* out_written) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag || out_wire == nullptr || out_written == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_written = 0u;
    if (enc->next_seq == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    const uint64_t newest_seq = enc->next_seq - 1u;
    const uint32_t avail = static_cast<uint32_t>(
        std::min<uint64_t>(enc->next_seq, enc->layout.ring_cap));
    const uint64_t win_start = newest_seq + 1u - avail;

    // Determine target maximum priority tier included in this repair equation:
    //   directive = (repair_ord >> 56) & 0x3:
    //     1 -> H only (tier <= 0)
    //     2 -> H + M  (tier <= 1)
    //     3 -> Full   (tier <= 2)
    //     0 -> law default:
    //            LAW_DEFAULT       -> Full (tier <= 2)
    //            LAW_UEP_2TIER_EGS -> even ord: H-only (0), odd ord: Full (2)
    //            LAW_UEP_3TIER_EGS -> mod 3 == 0: H (0), mod 3 == 1: H+M (1), mod 3 == 2: Full (2)
    const uint32_t directive = static_cast<uint32_t>((repair_ord >> 56u) & 0x7u);
    const bool scoped_single_h_run = (directive == 4u);
    uint8_t max_tier = 2u;
    if (directive == 1u || directive == 4u) {
        max_tier = 0u;
    } else if (directive == 2u) {
        max_tier = 1u;
    } else if (directive == 3u) {
        max_tier = 2u;
    } else if (enc->opts.coding_law == SERVAL_V2_LAW_UEP_2TIER_EGS) {
        max_tier = ((repair_ord & 1u) == 0u) ? 0u : 2u;
    } else if (enc->opts.coding_law == SERVAL_V2_LAW_UEP_3TIER_EGS) {
        const uint32_t m3 = static_cast<uint32_t>(repair_ord % 3u);
        max_tier = (m3 == 0u) ? 0u : ((m3 == 1u) ? 1u : 2u);
    }

    // Build active column set & select exact stateless header representation
    uint8_t hdr_mode = kUepHdrModeAll;
    uint64_t mask_or_runs = 0u;
    uint16_t max_qwire = 0u;
    uint32_t active_cnt = 0u;

    if (max_tier >= 2u || (enc->opts.flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) == 0u) {
        hdr_mode = kUepHdrModeAll;
        for (uint32_t i = 0u; i < avail; ++i) {
            const uint32_t sl = static_cast<uint32_t>((win_start + i) % enc->layout.ring_cap);
            if (enc->ring_qwire[sl] > max_qwire) max_qwire = enc->ring_qwire[sl];
            active_cnt += 1u;
        }
    } else if (avail <= 64u && !scoped_single_h_run) {
        hdr_mode = kUepHdrModeMask64;
        uint64_t mask64 = 0u;
        for (uint32_t i = 0u; i < avail; ++i) {
            const uint32_t sl = static_cast<uint32_t>((win_start + i) % enc->layout.ring_cap);
            if (enc->ring_tier[sl] <= max_tier) {
                mask64 |= (uint64_t{1u} << i);
                if (enc->ring_qwire[sl] > max_qwire) max_qwire = enc->ring_qwire[sl];
                active_cnt += 1u;
            }
        }
        if (active_cnt == 0u) {
            // Fallback to full window if no H packets exist in current window
            hdr_mode = kUepHdrModeAll;
            for (uint32_t i = 0u; i < avail; ++i) {
                const uint32_t sl = static_cast<uint32_t>((win_start + i) % enc->layout.ring_cap);
                if (enc->ring_qwire[sl] > max_qwire) max_qwire = enc->ring_qwire[sl];
                active_cnt += 1u;
            }
        } else {
            mask_or_runs = mask64;
        }
    } else {
        // Mode 2: pack up to 4 most-recent contiguous runs of (tier <= max_tier) across W <= 256
        struct RunDesc { uint8_t off; uint8_t len; };
        RunDesc runs[4]{};
        uint32_t n_runs = 0u;
        int32_t i = static_cast<int32_t>(avail) - 1;
        const uint32_t max_runs_cap = scoped_single_h_run ? 1u : 4u;
        while (i >= 0 && n_runs < max_runs_cap) {
            const uint32_t sl = static_cast<uint32_t>((win_start + static_cast<uint32_t>(i)) % enc->layout.ring_cap);
            if (enc->ring_tier[sl] <= max_tier) {
                const int32_t end_i = i;
                while (i >= 0) {
                    const uint32_t sl2 = static_cast<uint32_t>((win_start + static_cast<uint32_t>(i)) % enc->layout.ring_cap);
                    if (enc->ring_tier[sl2] > max_tier) break;
                    --i;
                }
                const uint32_t start_i = static_cast<uint32_t>(i + 1);
                const uint32_t rlen = std::min<uint32_t>(255u, static_cast<uint32_t>(end_i) - start_i + 1u);
                runs[n_runs++] = {static_cast<uint8_t>(start_i), static_cast<uint8_t>(rlen)};
            } else {
                --i;
            }
        }
        if (n_runs == 0u) {
            hdr_mode = kUepHdrModeAll;
            for (uint32_t k = 0u; k < avail; ++k) {
                const uint32_t sl = static_cast<uint32_t>((win_start + k) % enc->layout.ring_cap);
                if (enc->ring_qwire[sl] > max_qwire) max_qwire = enc->ring_qwire[sl];
                active_cnt += 1u;
            }
        } else {
            hdr_mode = kUepHdrModeRuns4;
            uint8_t rbytes[8]{};
            for (uint32_t r = 0u; r < n_runs; ++r) {
                rbytes[2u * r + 0u] = runs[r].off;
                rbytes[2u * r + 1u] = runs[r].len;
                for (uint32_t k = 0u; k < runs[r].len; ++k) {
                    const uint32_t idx = static_cast<uint32_t>(runs[r].off) + k;
                    const uint32_t sl = static_cast<uint32_t>((win_start + idx) % enc->layout.ring_cap);
                    if (enc->ring_qwire[sl] > max_qwire) max_qwire = enc->ring_qwire[sl];
                    active_cnt += 1u;
                }
            }
            mask_or_runs = load_le64_u(rbytes);
        }
    }

    const size_t total_wire = kUepWireHeaderBytes + 4u * static_cast<size_t>(max_qwire);
    if (out_cap < total_wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t q_simd = round_qwire_to_qsimd(max_qwire, enc->layout.plane_stride);
    std::memset(enc->work_planar, 0, 4u * enc->layout.plane_stride);

    auto accum_offset = [&](uint32_t rel_idx) noexcept {
        const uint64_t s_seq = win_start + rel_idx;
        const uint32_t sl = static_cast<uint32_t>(s_seq % enc->layout.ring_cap);
        const uint32_t coef = uep_cauchy_coeff(enc->session_epoch, repair_ord, s_seq);
        planar_mul_add_gf32(
            *enc->kt,
            enc->work_planar,
            enc->ring_planar + static_cast<size_t>(sl) * enc->layout.slot_bytes,
            enc->layout.plane_stride,
            coef,
            q_simd);
    };

    if (hdr_mode == kUepHdrModeAll) {
        for (uint32_t i = 0u; i < avail; ++i) accum_offset(i);
    } else if (hdr_mode == kUepHdrModeMask64) {
        for (uint32_t i = 0u; i < avail; ++i) {
            if ((mask_or_runs >> i) & 1ULL) accum_offset(i);
        }
    } else {
        uint8_t rbytes[8]{};
        store_le64(rbytes, mask_or_runs);
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t roff = rbytes[2u * r + 0u];
            const uint32_t rlen = rbytes[2u * r + 1u];
            for (uint32_t k = 0u; k < rlen; ++k) accum_offset(roff + k);
        }
    }

    // Serialize 16B authenticated header + 4 * max_qwire unpadded planes
    out_wire[0] = hdr_mode;
    out_wire[1] = static_cast<uint8_t>(enc->session_epoch & 0xFFu);
    store_le16_u(out_wire + 2u, max_qwire);
    store_le16_u(out_wire + 4u, static_cast<uint16_t>(avail));
    store_le64(out_wire + 6u, mask_or_runs);
    const uint16_t crc = compute_uep_hdr_crc16(out_wire, enc->session_epoch, repair_ord, newest_seq);
    store_le16_u(out_wire + 14u, crc);

    uint8_t* body = out_wire + kUepWireHeaderBytes;
    const size_t P = enc->layout.plane_stride;
    std::memcpy(body + 0u * max_qwire, enc->work_planar + 0u * P, max_qwire);
    std::memcpy(body + 1u * max_qwire, enc->work_planar + 1u * P, max_qwire);
    std::memcpy(body + 2u * max_qwire, enc->work_planar + 2u * P, max_qwire);
    std::memcpy(body + 3u * max_qwire, enc->work_planar + 3u * P, max_qwire);

    *out_written = total_wire;
    return SERVAL_STATUS_OK;
}

// ============================================================================
// UEP Rectangular GF(2^32) RREF Decoder
// ============================================================================

namespace {

void enqueue_delivery(UepDecoder* dec, uint64_t seq) noexcept {
    const uint32_t cap = dec->layout.v_max + 16u;
    if (dec->deliv_count >= cap) return;
    const uint32_t tail = (dec->deliv_head + dec->deliv_count) % cap;
    dec->deliv_seq[tail] = seq;
    dec->deliv_count += 1u;
}

[[nodiscard]] bool ring_has_seq(const UepDecoder* dec, uint64_t seq, uint32_t& out_slot) noexcept {
    const uint32_t sl = static_cast<uint32_t>(seq % dec->layout.ring_cap);
    if (dec->ring_state[sl] != 0u && dec->ring_seq[sl] == seq) {
        out_slot = sl;
        return true;
    }
    return false;
}

[[nodiscard]] int32_t find_var_slot(const UepDecoder* dec, uint64_t seq) noexcept {
    for (uint32_t v = 0u; v < dec->layout.v_max; ++v) {
        if (dec->var_used[v] != 0u && dec->var_seq[v] == seq) {
            return static_cast<int32_t>(v);
        }
    }
    return -1;
}

// Existentially project out expired variables strictly older than `min_keep_seq`
void project_expired_vars(UepDecoder* dec, uint64_t min_keep_seq) noexcept {
    const uint32_t U = dec->layout.u_cap;
    const uint32_t V = dec->layout.v_max;
    const size_t P = dec->layout.plane_stride;

    for (uint32_t v = 0u; v < V; ++v) {
        if (dec->var_used[v] == 0u || dec->var_seq[v] >= min_keep_seq) continue;

        int32_t elim_r = dec->var_piv[v];
        if (elim_r < 0) {
            for (uint32_t r = 0u; r < U; ++r) {
                if (dec->piv_used[r] != 0u && dec->piv_coeffs[r * V + v] != 0u) {
                    elim_r = static_cast<int32_t>(r);
                    break;
                }
            }
        }
        if (elim_r >= 0) {
            const uint32_t er = static_cast<uint32_t>(elim_r);
            const uint32_t inv = serval::gf32_inv(dec->piv_coeffs[er * V + v]);
            for (uint32_t j = 0u; j < V; ++j) {
                dec->piv_coeffs[er * V + j] = serval::gf32_mul(dec->piv_coeffs[er * V + j], inv);
            }
            planar_scale_gf32(
                *dec->kt,
                dec->piv_planar + static_cast<size_t>(er) * dec->layout.slot_bytes,
                P,
                inv,
                dec->piv_qsimd[er]);

            for (uint32_t r2 = 0u; r2 < U; ++r2) {
                if (r2 == er || dec->piv_used[r2] == 0u) continue;
                const uint32_t f = dec->piv_coeffs[r2 * V + v];
                if (f != 0u) {
                    for (uint32_t j = 0u; j < V; ++j) {
                        dec->piv_coeffs[r2 * V + j] ^= serval::gf32_mul(f, dec->piv_coeffs[er * V + j]);
                    }
                    const uint16_t q_max = std::max(dec->piv_qsimd[r2], dec->piv_qsimd[er]);
                    dec->piv_qsimd[r2] = q_max;
                    planar_mul_add_gf32(
                        *dec->kt,
                        dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes,
                        dec->piv_planar + static_cast<size_t>(er) * dec->layout.slot_bytes,
                        P,
                        f,
                        q_max);
                }
            }
            const int32_t old_lead = dec->piv_lead[er];
            if (old_lead >= 0 && static_cast<uint32_t>(old_lead) < V) {
                dec->var_piv[old_lead] = -1;
            }
            dec->piv_used[er] = 0u;
            dec->piv_lead[er] = -1;
        }
        dec->var_used[v] = 0u;
        dec->var_piv[v] = -1;
    }
}

void harvest_determined_variables(UepDecoder* dec) noexcept {
    const uint32_t U = dec->layout.u_cap;
    const uint32_t V = dec->layout.v_max;
    const size_t P = dec->layout.plane_stride;

    bool progress = true;
    while (progress) {
        progress = false;
        for (uint32_t r = 0u; r < U; ++r) {
            if (dec->piv_used[r] == 0u) continue;
            uint32_t nnz = 0u;
            int32_t sole_v = -1;
            for (uint32_t v = 0u; v < V; ++v) {
                if (dec->piv_coeffs[r * V + v] != 0u) {
                    nnz += 1u;
                    sole_v = static_cast<int32_t>(v);
                    if (nnz > 1u) break;
                }
            }
            if (nnz == 0u) {
                const int32_t ld = dec->piv_lead[r];
                if (ld >= 0) dec->var_piv[ld] = -1;
                dec->piv_used[r] = 0u;
                dec->piv_lead[r] = -1;
                continue;
            }
            if (nnz == 1u && sole_v >= 0) {
                const uint32_t sv = static_cast<uint32_t>(sole_v);
                const uint32_t cf = dec->piv_coeffs[r * V + sv];
                uint8_t* row_pl = dec->piv_planar + static_cast<size_t>(r) * dec->layout.slot_bytes;
                if (cf != 1u) {
                    planar_scale_gf32(*dec->kt, row_pl, P, serval::gf32_inv(cf), dec->piv_qsimd[r]);
                    dec->piv_coeffs[r * V + sv] = 1u;
                }

                // Commit recovered packet into source ring
                const uint64_t gseq = dec->var_seq[sv];
                const uint32_t rslot = static_cast<uint32_t>(gseq % dec->layout.ring_cap);
                uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(rslot) * dec->layout.slot_bytes;
                std::memcpy(dst_pl, row_pl, dec->layout.slot_bytes);
                size_t actual_b = 0u;
                if (unpack_planar_to_logical(dst_pl, P, dec->opts.packet_bytes, nullptr, 0u, actual_b)) {
                    dec->ring_seq[rslot] = gseq;
                    dec->ring_qwire[rslot] = static_cast<uint16_t>((actual_b + 2u + 3u) >> 2u);
                    dec->ring_state[rslot] = 1u;
                    enqueue_delivery(dec, gseq);
                }

                // Back-substitute into all other active pivot rows
                for (uint32_t r2 = 0u; r2 < U; ++r2) {
                    if (r2 == r || dec->piv_used[r2] == 0u) continue;
                    const uint32_t f = dec->piv_coeffs[r2 * V + sv];
                    if (f != 0u) {
                        const uint16_t qm = std::max(dec->piv_qsimd[r2], dec->piv_qsimd[r]);
                        dec->piv_qsimd[r2] = qm;
                        planar_mul_add_gf32(
                            *dec->kt,
                            dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes,
                            dst_pl,
                            P,
                            f,
                            qm);
                        dec->piv_coeffs[r2 * V + sv] = 0u;
                    }
                }

                dec->piv_coeffs[r * V + sv] = 0u;
                dec->piv_used[r] = 0u;
                dec->piv_lead[r] = -1;
                dec->var_used[sv] = 0u;
                dec->var_piv[sv] = -1;
                progress = true;
            }
        }
    }
}

void substitute_known_source_into_pivots(UepDecoder* dec, uint32_t var_idx, const uint8_t* src_planar, uint16_t src_qsimd) noexcept {
    const uint32_t U = dec->layout.u_cap;
    const uint32_t V = dec->layout.v_max;
    const size_t P = dec->layout.plane_stride;

    for (uint32_t r = 0u; r < U; ++r) {
        if (dec->piv_used[r] == 0u) continue;
        const uint32_t f = dec->piv_coeffs[r * V + var_idx];
        if (f != 0u) {
            const uint16_t qm = std::max(dec->piv_qsimd[r], src_qsimd);
            dec->piv_qsimd[r] = qm;
            planar_mul_add_gf32(
                *dec->kt,
                dec->piv_planar + static_cast<size_t>(r) * dec->layout.slot_bytes,
                src_planar,
                P,
                f,
                qm);
            dec->piv_coeffs[r * V + var_idx] = 0u;
        }
    }

    const int32_t old_piv = dec->var_piv[var_idx];
    dec->var_used[var_idx] = 0u;
    dec->var_piv[var_idx] = -1;

    // Re-pivot row `old_piv` onto its next non-zero non-pivot column if any remains
    if (old_piv >= 0) {
        const uint32_t pr = static_cast<uint32_t>(old_piv);
        dec->piv_lead[pr] = -1;
        int32_t new_lead = -1;
        for (uint32_t j = 0u; j < V; ++j) {
            if (dec->piv_coeffs[pr * V + j] != 0u) {
                if (dec->var_piv[j] >= 0 && static_cast<uint32_t>(dec->var_piv[j]) != pr) {
                    const uint32_t er = static_cast<uint32_t>(dec->var_piv[j]);
                    const uint32_t f = dec->piv_coeffs[pr * V + j];
                    for (uint32_t u = 0u; u < V; ++u) {
                        dec->piv_coeffs[pr * V + u] ^= serval::gf32_mul(f, dec->piv_coeffs[er * V + u]);
                    }
                    const uint16_t qm = std::max(dec->piv_qsimd[pr], dec->piv_qsimd[er]);
                    dec->piv_qsimd[pr] = qm;
                    planar_mul_add_gf32(
                        *dec->kt,
                        dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                        dec->piv_planar + static_cast<size_t>(er) * dec->layout.slot_bytes,
                        P,
                        f,
                        qm);
                }
            }
        }
        for (uint32_t j = 0u; j < V; ++j) {
            if (dec->piv_coeffs[pr * V + j] != 0u) {
                new_lead = static_cast<int32_t>(j);
                break;
            }
        }
        if (new_lead < 0) {
            dec->piv_used[pr] = 0u;
        } else {
            const uint32_t nl = static_cast<uint32_t>(new_lead);
            const uint32_t inv = serval::gf32_inv(dec->piv_coeffs[pr * V + nl]);
            for (uint32_t u = 0u; u < V; ++u) {
                dec->piv_coeffs[pr * V + u] = serval::gf32_mul(dec->piv_coeffs[pr * V + u], inv);
            }
            planar_scale_gf32(
                *dec->kt,
                dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                P,
                inv,
                dec->piv_qsimd[pr]);
            for (uint32_t r2 = 0u; r2 < U; ++r2) {
                if (r2 == pr || dec->piv_used[r2] == 0u) continue;
                const uint32_t f = dec->piv_coeffs[r2 * V + nl];
                if (f != 0u) {
                    for (uint32_t u = 0u; u < V; ++u) {
                        dec->piv_coeffs[r2 * V + u] ^= serval::gf32_mul(f, dec->piv_coeffs[pr * V + u]);
                    }
                    const uint16_t qm = std::max(dec->piv_qsimd[r2], dec->piv_qsimd[pr]);
                    dec->piv_qsimd[r2] = qm;
                    planar_mul_add_gf32(
                        *dec->kt,
                        dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes,
                        dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                        P,
                        f,
                        qm);
                }
            }
            dec->piv_lead[pr] = new_lead;
            dec->var_piv[nl] = static_cast<int32_t>(pr);
        }
    }
    harvest_determined_variables(dec);
}

}  // namespace

serval_status_t uep_decoder_workspace_bytes(const serval_v2_options_t* opts,
                                            size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    DecLayout lay{};
    if (!compute_dec_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    *out_bytes = lay.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_create(const serval_v2_options_t* opts,
                                   void* workspace,
                                   size_t workspace_bytes,
                                   UepDecoder** out_dec) noexcept {
    if (opts == nullptr || workspace == nullptr || out_dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_dec = nullptr;
    if (!is_aligned_64(workspace)) return SERVAL_STATUS_BAD_ALIGNMENT;
    DecLayout lay{};
    if (!compute_dec_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    if (workspace_bytes < lay.total_bytes) return SERVAL_STATUS_WORKSPACE_TOO_SMALL;

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) return kst;

    auto* base = static_cast<uint8_t*>(workspace);
    std::memset(base, 0, lay.total_bytes);
    auto* dec = reinterpret_cast<UepDecoder*>(base);
    dec->magic = kUepDecMagicTag;
    dec->opts = *opts;
    dec->kt = kt;
    dec->layout = lay;
    dec->session_epoch = opts->session_epoch;
    dec->ring_planar = base + lay.off_ring_planar;
    dec->piv_planar = base + lay.off_piv_planar;
    dec->work_planar = base + lay.off_work_planar;
    dec->ring_seq = reinterpret_cast<uint64_t*>(base + lay.off_ring_seq);
    dec->ring_qwire = reinterpret_cast<uint16_t*>(base + lay.off_ring_qwire);
    dec->ring_state = base + lay.off_ring_state;
    dec->var_seq = reinterpret_cast<uint64_t*>(base + lay.off_var_seq);
    dec->var_piv = reinterpret_cast<int32_t*>(base + lay.off_var_piv);
    dec->var_used = base + lay.off_var_used;
    dec->piv_coeffs = reinterpret_cast<uint32_t*>(base + lay.off_piv_coeffs);
    dec->piv_lead = reinterpret_cast<int32_t*>(base + lay.off_piv_lead);
    dec->piv_qsimd = reinterpret_cast<uint16_t*>(base + lay.off_piv_qsimd);
    dec->piv_used = base + lay.off_piv_used;
    dec->work_coeffs = reinterpret_cast<uint32_t*>(base + lay.off_work_coeffs);
    dec->active_seqs = reinterpret_cast<uint64_t*>(base + lay.off_active_seqs);
    dec->deliv_seq = reinterpret_cast<uint64_t*>(base + lay.off_deliv_seq);

    for (uint32_t v = 0u; v < lay.v_max; ++v) dec->var_piv[v] = -1;
    for (uint32_t r = 0u; r < lay.u_cap; ++r) dec->piv_lead[r] = -1;

    *out_dec = dec;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_reset(UepDecoder* dec, uint64_t session_epoch) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag) return SERVAL_STATUS_INVALID_ARGUMENT;
    dec->session_epoch = session_epoch;
    dec->highest_seq_seen = 0u;
    dec->has_seen_any = false;
    dec->deliv_head = 0u;
    dec->deliv_count = 0u;
    std::memset(dec->ring_state, 0, dec->layout.ring_cap);
    std::memset(dec->var_used, 0, dec->layout.v_max);
    std::memset(dec->piv_used, 0, dec->layout.u_cap);
    for (uint32_t v = 0u; v < dec->layout.v_max; ++v) dec->var_piv[v] = -1;
    for (uint32_t r = 0u; r < dec->layout.u_cap; ++r) dec->piv_lead[r] = -1;
    return SERVAL_STATUS_OK;
}

void uep_decoder_destroy(UepDecoder* dec) noexcept {
    if (dec != nullptr && dec->magic == kUepDecMagicTag) {
        dec->magic = 0u;
    }
}

serval_status_t uep_decoder_add_source(UepDecoder* dec,
                                       uint64_t seq,
                                       const uint8_t* data,
                                       size_t data_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes == 0u || data_bytes > dec->opts.packet_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    if (!dec->has_seen_any || seq > dec->highest_seq_seen) {
        dec->highest_seq_seen = seq;
        dec->has_seen_any = true;
        const uint64_t keep_span = static_cast<uint64_t>(dec->opts.w) + dec->opts.reorder_capacity;
        if (seq > keep_span) {
            project_expired_vars(dec, seq - keep_span);
        }
    } else {
        const uint64_t keep_span = static_cast<uint64_t>(dec->opts.w) + dec->opts.reorder_capacity;
        if (dec->highest_seq_seen > keep_span && seq < dec->highest_seq_seen - keep_span) {
            return SERVAL_STATUS_OK;  // Late packet outside active horizon
        }
    }

    uint32_t existing_slot = 0u;
    if (ring_has_seq(dec, seq, existing_slot)) {
        return SERVAL_STATUS_OK;  // Duplicate source
    }

    const uint32_t sl = static_cast<uint32_t>(seq % dec->layout.ring_cap);
    uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(sl) * dec->layout.slot_bytes;
    uint16_t qw = 0u;
    pack_logical_to_planar(dst_pl, dec->layout.plane_stride, data, static_cast<uint16_t>(data_bytes), qw);
    dec->ring_seq[sl] = seq;
    dec->ring_qwire[sl] = qw;
    dec->ring_state[sl] = 1u;

    const int32_t v_idx = find_var_slot(dec, seq);
    if (v_idx >= 0) {
        const uint16_t qs = static_cast<uint16_t>(round_qwire_to_qsimd(qw, dec->layout.plane_stride));
        substitute_known_source_into_pivots(dec, static_cast<uint32_t>(v_idx), dst_pl, qs);
    }
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_add_repair(UepDecoder* dec,
                                       uint64_t repair_ord,
                                       uint64_t newest_seq,
                                       const uint8_t* wire_data,
                                       size_t wire_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || wire_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (wire_bytes < kUepWireHeaderBytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint8_t hdr_mode = wire_data[0];
    const uint8_t epoch8 = wire_data[1];
    if (hdr_mode != kUepHdrModeAll && hdr_mode != kUepHdrModeMask64 && hdr_mode != kUepHdrModeRuns4) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (epoch8 != static_cast<uint8_t>(dec->session_epoch & 0xFFu)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint16_t q_wire = load_le16_u(wire_data + 2u);
    const uint16_t win_span = load_le16_u(wire_data + 4u);
    const uint64_t mask_or_runs = load_le64_u(wire_data + 6u);
    const uint16_t got_crc = load_le16_u(wire_data + 14u);
    const uint16_t exp_crc = compute_uep_hdr_crc16(wire_data, dec->session_epoch, repair_ord, newest_seq);
    if (got_crc != exp_crc) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    if (win_span == 0u || win_span > dec->opts.w || win_span > newest_seq + 1u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (q_wire > dec->layout.plane_stride ||
        wire_bytes != kUepWireHeaderBytes + 4u * static_cast<size_t>(q_wire)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    if (!dec->has_seen_any || newest_seq > dec->highest_seq_seen) {
        dec->highest_seq_seen = newest_seq;
        dec->has_seen_any = true;
    }
    const uint64_t keep_span = static_cast<uint64_t>(dec->opts.w) + dec->opts.reorder_capacity;
    if (dec->highest_seq_seen > keep_span) {
        project_expired_vars(dec, dec->highest_seq_seen - keep_span);
    }

    const uint64_t win_start = newest_seq + 1u - win_span;
    uint32_t n_active = 0u;
    if (hdr_mode == kUepHdrModeAll) {
        for (uint32_t i = 0u; i < win_span; ++i) dec->active_seqs[n_active++] = win_start + i;
    } else if (hdr_mode == kUepHdrModeMask64) {
        if (win_span > 64u) return SERVAL_STATUS_INVALID_ARGUMENT;
        for (uint32_t i = 0u; i < win_span; ++i) {
            if ((mask_or_runs >> i) & 1ULL) dec->active_seqs[n_active++] = win_start + i;
        }
    } else {
        uint8_t rbytes[8]{};
        store_le64(rbytes, mask_or_runs);
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t roff = rbytes[2u * r + 0u];
            const uint32_t rlen = rbytes[2u * r + 1u];
            if (rlen == 0u) continue;
            if (roff + rlen > win_span || n_active + rlen > 256u) return SERVAL_STATUS_INVALID_ARGUMENT;
            for (uint32_t k = 0u; k < rlen; ++k) {
                dec->active_seqs[n_active++] = win_start + roff + k;
            }
        }
    }

    // If any referenced active column is already older than our retention floor and NOT in ring, drop stale equation
    const uint64_t min_keep = (dec->highest_seq_seen > keep_span) ? (dec->highest_seq_seen - keep_span) : 0u;
    for (uint32_t i = 0u; i < n_active; ++i) {
        uint32_t rsl = 0u;
        if (!ring_has_seq(dec, dec->active_seqs[i], rsl) && dec->active_seqs[i] < min_keep) {
            return SERVAL_STATUS_OK;
        }
    }

    // Unpack wire planes into `work_planar`
    const size_t P = dec->layout.plane_stride;
    std::memset(dec->work_planar, 0, dec->layout.slot_bytes);
    const uint8_t* body = wire_data + kUepWireHeaderBytes;
    std::memcpy(dec->work_planar + 0u * P, body + 0u * q_wire, q_wire);
    std::memcpy(dec->work_planar + 1u * P, body + 1u * q_wire, q_wire);
    std::memcpy(dec->work_planar + 2u * P, body + 2u * q_wire, q_wire);
    std::memcpy(dec->work_planar + 3u * P, body + 3u * q_wire, q_wire);

    uint16_t cur_qsimd = static_cast<uint16_t>(round_qwire_to_qsimd(q_wire, P));
    const uint32_t V = dec->layout.v_max;
    const uint32_t U = dec->layout.u_cap;
    std::memset(dec->work_coeffs, 0, static_cast<size_t>(V) * sizeof(uint32_t));

    // Subtract known sources and bind unknown variable slots
    for (uint32_t i = 0u; i < n_active; ++i) {
        const uint64_t s_seq = dec->active_seqs[i];
        const uint32_t coef = uep_cauchy_coeff(dec->session_epoch, repair_ord, s_seq);
        uint32_t rsl = 0u;
        if (ring_has_seq(dec, s_seq, rsl)) {
            const uint16_t sqs = static_cast<uint16_t>(round_qwire_to_qsimd(dec->ring_qwire[rsl], P));
            if (sqs > cur_qsimd) cur_qsimd = sqs;
            planar_mul_add_gf32(
                *dec->kt,
                dec->work_planar,
                dec->ring_planar + static_cast<size_t>(rsl) * dec->layout.slot_bytes,
                P,
                coef,
                cur_qsimd);
        } else {
            int32_t vi = find_var_slot(dec, s_seq);
            if (vi < 0) {
                for (uint32_t v = 0u; v < V; ++v) {
                    if (dec->var_used[v] == 0u) {
                        dec->var_used[v] = 1u;
                        dec->var_seq[v] = s_seq;
                        dec->var_piv[v] = -1;
                        vi = static_cast<int32_t>(v);
                        break;
                    }
                }
                if (vi < 0) return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            dec->work_coeffs[vi] ^= coef;
        }
    }

    // Eliminate existing pivots
    for (uint32_t v = 0u; v < V; ++v) {
        const uint32_t f = dec->work_coeffs[v];
        if (f != 0u && dec->var_piv[v] >= 0) {
            const uint32_t pr = static_cast<uint32_t>(dec->var_piv[v]);
            for (uint32_t u = 0u; u < V; ++u) {
                dec->work_coeffs[u] ^= serval::gf32_mul(f, dec->piv_coeffs[pr * V + u]);
            }
            if (dec->piv_qsimd[pr] > cur_qsimd) cur_qsimd = dec->piv_qsimd[pr];
            planar_mul_add_gf32(
                *dec->kt,
                dec->work_planar,
                dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                P,
                f,
                cur_qsimd);
        }
    }

    int32_t lead_v = -1;
    for (uint32_t v = 0u; v < V; ++v) {
        if (dec->work_coeffs[v] != 0u) {
            lead_v = static_cast<int32_t>(v);
            break;
        }
    }
    if (lead_v < 0) {
        return SERVAL_STATUS_OK;  // Dependent repair equation
    }

    // Find a free pivot row slot
    int32_t free_r = -1;
    for (uint32_t r = 0u; r < U; ++r) {
        if (dec->piv_used[r] == 0u) {
            free_r = static_cast<int32_t>(r);
            break;
        }
    }
    if (free_r < 0) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    const uint32_t nr = static_cast<uint32_t>(free_r);
    const uint32_t lv = static_cast<uint32_t>(lead_v);
    const uint32_t inv = serval::gf32_inv(dec->work_coeffs[lv]);
    for (uint32_t u = 0u; u < V; ++u) {
        dec->piv_coeffs[nr * V + u] = serval::gf32_mul(dec->work_coeffs[u], inv);
    }
    uint8_t* nr_pl = dec->piv_planar + static_cast<size_t>(nr) * dec->layout.slot_bytes;
    std::memcpy(nr_pl, dec->work_planar, dec->layout.slot_bytes);
    planar_scale_gf32(*dec->kt, nr_pl, P, inv, cur_qsimd);
    dec->piv_used[nr] = 1u;
    dec->piv_lead[nr] = lead_v;
    dec->piv_qsimd[nr] = cur_qsimd;
    dec->var_piv[lv] = free_r;

    // Back-reduce all existing pivot rows on column `lv` (maintaining full RREF!)
    for (uint32_t r2 = 0u; r2 < U; ++r2) {
        if (r2 == nr || dec->piv_used[r2] == 0u) continue;
        const uint32_t f = dec->piv_coeffs[r2 * V + lv];
        if (f != 0u) {
            for (uint32_t u = 0u; u < V; ++u) {
                dec->piv_coeffs[r2 * V + u] ^= serval::gf32_mul(f, dec->piv_coeffs[nr * V + u]);
            }
            const uint16_t qm = std::max(dec->piv_qsimd[r2], cur_qsimd);
            dec->piv_qsimd[r2] = qm;
            planar_mul_add_gf32(
                *dec->kt,
                dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes,
                nr_pl,
                P,
                f,
                qm);
        }
    }

    harvest_determined_variables(dec);
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_pop_recovered(UepDecoder* dec,
                                          uint64_t* out_seq,
                                          uint8_t* out_data,
                                          size_t out_cap,
                                          size_t* out_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || out_seq == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t cap = dec->layout.v_max + 16u;
    while (dec->deliv_count > 0u) {
        const uint64_t seq = dec->deliv_seq[dec->deliv_head];
        uint32_t rsl = 0u;
        if (!ring_has_seq(dec, seq, rsl)) {
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        const uint8_t* slot_pl = dec->ring_planar + static_cast<size_t>(rsl) * dec->layout.slot_bytes;
        size_t actual_len = 0u;
        if (!unpack_planar_to_logical(slot_pl, dec->layout.plane_stride, dec->opts.packet_bytes, nullptr, 0u, actual_len)) {
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        if (out_data != nullptr && out_cap < actual_len) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (out_data != nullptr) {
            (void)unpack_planar_to_logical(
                slot_pl, dec->layout.plane_stride, dec->opts.packet_bytes, out_data, out_cap, actual_len);
        }
        *out_seq = seq;
        *out_bytes = (out_data != nullptr) ? actual_len : 0u;
        dec->deliv_head = (dec->deliv_head + 1u) % cap;
        dec->deliv_count -= 1u;
        return SERVAL_STATUS_OK;
    }
    *out_bytes = 0u;
    return SERVAL_STATUS_NEED_MORE_PACKETS;
}


#else  // !SERVAL_ENABLE_EXPERIMENTAL_V2

serval_status_t uep_encoder_workspace_bytes(const serval_v2_options_t*, size_t* out_bytes) noexcept {
    if (out_bytes != nullptr) *out_bytes = 0u;
    return SERVAL_STATUS_UNSUPPORTED;
}
serval_status_t uep_encoder_create(const serval_v2_options_t*, void*, size_t, UepEncoder** out_enc) noexcept {
    if (out_enc != nullptr) *out_enc = nullptr;
    return SERVAL_STATUS_UNSUPPORTED;
}
serval_status_t uep_encoder_reset(UepEncoder*, uint64_t) noexcept { return SERVAL_STATUS_UNSUPPORTED; }
void uep_encoder_destroy(UepEncoder*) noexcept {}
serval_status_t uep_encoder_add_source(UepEncoder*, uint64_t, const uint8_t*, size_t) noexcept {
    return SERVAL_STATUS_UNSUPPORTED;
}
serval_status_t uep_encoder_emit_repair(UepEncoder*, uint64_t, uint8_t*, size_t, size_t*) noexcept {
    return SERVAL_STATUS_UNSUPPORTED;
}
serval_status_t uep_decoder_workspace_bytes(const serval_v2_options_t*, size_t* out_bytes) noexcept {
    if (out_bytes != nullptr) *out_bytes = 0u;
    return SERVAL_STATUS_UNSUPPORTED;
}
serval_status_t uep_decoder_create(const serval_v2_options_t*, void*, size_t, UepDecoder** out_dec) noexcept {
    if (out_dec != nullptr) *out_dec = nullptr;
    return SERVAL_STATUS_UNSUPPORTED;
}
serval_status_t uep_decoder_reset(UepDecoder*, uint64_t) noexcept { return SERVAL_STATUS_UNSUPPORTED; }
void uep_decoder_destroy(UepDecoder*) noexcept {}
serval_status_t uep_decoder_add_source(UepDecoder*, uint64_t, const uint8_t*, size_t) noexcept {
    return SERVAL_STATUS_UNSUPPORTED;
}
serval_status_t uep_decoder_add_repair(UepDecoder*, uint64_t, uint64_t, const uint8_t*, size_t) noexcept {
    return SERVAL_STATUS_UNSUPPORTED;
}
serval_status_t uep_decoder_pop_recovered(UepDecoder*, uint64_t*, uint8_t*, size_t, size_t*) noexcept {
    return SERVAL_STATUS_UNSUPPORTED;
}

#endif  // SERVAL_ENABLE_EXPERIMENTAL_V2

}  // namespace serval::v2::stream
