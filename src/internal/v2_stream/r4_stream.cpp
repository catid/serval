// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Serval v3 Unified Sliding-Window Sender:
//   - SlideExact 3-Bank Tiered Coprime Pure-XOR CRT:
//       Tier 0 (64 <= W <= 256):    (15, 16, 17), parity-folded 46 stored CRT slots
//       Tier 1 (257 <= W <= 2048):  (63, 64, 65), 192 stored CRT slots, 48-read strided emit
//       Tier 2 (2049 <= W <= 16384):(127, 128, 129), 384 stored CRT slots, 48-read strided emit
//   - 4 Global Unshifted Odd-Power GF(2^16) Moments {y_s^1, y_s^3, y_s^5, y_s^7}
//     (zero Horner origin-shifting, zero background bank-warmup scans, flat O(1) p99 emit)
//   - Deterministic GF(2^32) Top-Bit Cauchy Overflow / Tail (1 <= W <= 16384)

#include "internal/v2_stream/r4_stream.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

#if defined(_WIN32)
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#elif __has_include(<unistd.h>)
# include <unistd.h>
#endif

namespace serval::v2::stream {

namespace {

[[nodiscard]] inline size_t workspace_page_size() noexcept {
#if defined(_WIN32)
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwPageSize;
#elif defined(_SC_PAGESIZE)
    const long page_size = sysconf(_SC_PAGESIZE);
    return page_size > 0 ? static_cast<size_t>(page_size) : 0u;
#else
    return 0u;
#endif
}

template <typename T>
[[nodiscard]] inline T* start_trivial_array(uint8_t* ptr, size_t count) noexcept {
    static_assert(std::is_trivial_v<T>);
    if (count == 0u) {
        return nullptr;
    }
    return ::new (static_cast<void*>(ptr)) T[count];
}

inline constexpr uint64_t kR4EncMagic = 0x5356335234454E43ULL;  // "SV3R4ENC"

struct R4EncLayout {
    R4ProfileParams r4{};
    V3CrtTier crt{};
    bool has_rolling = false;
    size_t coded_bytes = 0u;
    size_t hdr_off = 0u;
    size_t raw_off = 0u;
    size_t crt_off = 0u;
    size_t moments_off = 0u;
    size_t scratch_off = 0u;
    size_t total_bytes = 0u;
};

}  // namespace

struct alignas(64) R4Encoder {
    uint64_t magic = 0u;
    InternalStreamOptions opts{};
    R4ProfileParams r4{};
    V3CrtTier crt{};
    const serval::KernelTable* kt = nullptr;
    const serval::Gf16LogExpTables* gf16_tbl = nullptr;

    void* workspace_base = nullptr;
    size_t workspace_bytes = 0u;
    size_t coded_bytes = 0u;

    uint8_t* raw_data = nullptr;
    uint8_t* crt_data = nullptr;
    uint8_t* moments_data = nullptr;
    uint8_t* scratch_data = nullptr;

    uint64_t base_seq = 0u;
    uint64_t next_seq = 0u;
    uint64_t t_count = 0u;
    uint64_t next_repair_ord = 0u;

    uint32_t raw_cursor = 0u;
    uint32_t last_emit_scans = 0u;
    uint32_t last_emit_folds = 0u;

    bool has_rolling = false;
    bool has_emitted = false;
    bool banks_dirty = false;
    bool eval_rev = false;
    StreamIsa dispatch_isa = StreamIsa::Scalar;
};

namespace {

[[nodiscard]] bool compute_r4_enc_layout(const InternalStreamOptions& opts, R4EncLayout& out) noexcept {
    if (validate_stream_options(&opts, SERVAL_V2_ROLE_ENCODER) != SERVAL_STATUS_OK ||
        opts.profile != SERVAL_WIRE_V2_STREAM_R4) {
        return false;
    }
    R4ProfileParams pp{};
    const bool has_rolling = r4_get_profile_params(opts.w, pp);
    if (!has_rolling) {
        pp = R4ProfileParams{};
        pp.w = opts.w;
    }
    const V3CrtTier ct = v3_crt_tier_for_w(opts.w);
    const size_t coded_bytes = static_cast<size_t>(opts.packet_bytes);

    out = R4EncLayout{};
    out.r4 = pp;
    out.crt = ct;
    out.has_rolling = has_rolling;
    out.coded_bytes = coded_bytes;

    size_t cur = 0u;
    auto alloc = [&](size_t bytes, size_t& off) noexcept -> bool {
        size_t aligned = 0u;
        if (!align_up_64(bytes, aligned)) {
            return false;
        }
        off = cur;
        return checked_add_sz(cur, aligned, cur);
    };

    size_t sz = 0u;
    if (!alloc(sizeof(R4Encoder), out.hdr_off)) return false;
    if (!checked_mul_sz(opts.w, coded_bytes, sz) || !alloc(sz, out.raw_off)) return false;

    if (!has_rolling) {
        out.crt_off = cur;
        out.moments_off = cur;
        out.scratch_off = cur;
    } else {
        if (!checked_mul_sz(ct.crt_slots, coded_bytes, sz) || !alloc(sz, out.crt_off)) return false;
        if (!checked_mul_sz(4u, coded_bytes, sz) || !alloc(sz, out.moments_off)) return false;
        if (!alloc(coded_bytes, out.scratch_off)) return false;
    }

    out.total_bytes = cur;
    return true;
}

[[nodiscard]] inline uint8_t* raw_slot(R4Encoder* enc, uint32_t phys) noexcept {
    return enc->raw_data + static_cast<size_t>(phys) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* crt_slot(R4Encoder* enc, uint32_t slot) noexcept {
    return enc->crt_data + static_cast<size_t>(slot) * enc->coded_bytes;
}

inline void reset_r4_enc_state(R4Encoder* enc, uint64_t session_epoch, bool force_zero_banks) noexcept {
    enc->opts.session_epoch = session_epoch;
    enc->base_seq = 0u;
    enc->next_seq = 0u;
    enc->t_count = 0u;
    enc->next_repair_ord = 0u;
    enc->raw_cursor = 0u;
    enc->last_emit_scans = 0u;
    enc->last_emit_folds = 0u;
    enc->has_emitted = false;
    enc->eval_rev = false;
    if (enc->has_rolling && (force_zero_banks || enc->banks_dirty)) {
        std::memset(enc->crt_data, 0, static_cast<size_t>(enc->crt.crt_slots) * enc->coded_bytes);
        std::memset(enc->moments_data, 0, 4u * enc->coded_bytes);
        enc->banks_dirty = false;
    }
}

}  // namespace

serval_status_t r4_encoder_workspace_bytes(const InternalStreamOptions* opts,
                                           size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    R4EncLayout layout{};
    if (!compute_r4_enc_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_bytes = layout.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_create(const InternalStreamOptions* opts,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  R4Encoder** out_enc) noexcept {
    if (opts == nullptr || out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_opts{}, sp_out{};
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

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) {
        return kst;
    }

    R4EncLayout layout{};
    if (!compute_r4_enc_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (workspace == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_STATUS_BAD_ALIGNMENT;
    }
    if (workspace_bytes < layout.total_bytes) {
        return SERVAL_STATUS_WORKSPACE_TOO_SMALL;
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* enc = ::new (static_cast<void*>(base)) R4Encoder{};
    enc->magic = kR4EncMagic;
    enc->opts = *opts;
    enc->r4 = layout.r4;
    enc->crt = layout.crt;
    enc->kt = kt;
    enc->dispatch_isa = resolve_stream_isa(kt->isa);
    enc->gf16_tbl = &serval::gf16_log_exp_tables();
    enc->workspace_base = workspace;
    enc->workspace_bytes = workspace_bytes;
    enc->coded_bytes = layout.coded_bytes;
    enc->has_rolling = layout.has_rolling;

    if (const size_t stride = workspace_page_size(); stride != 0u) {
        for (size_t off = layout.raw_off; off < layout.total_bytes;) {
            base[off] = 0u;
            if (layout.total_bytes - off <= stride) break;
            off += stride;
        }
        base[layout.total_bytes - 1u] = 0u;
    }

    enc->raw_data = start_trivial_array<uint8_t>(
        base + layout.raw_off, static_cast<size_t>(layout.r4.w) * layout.coded_bytes);
    if (layout.has_rolling) {
        enc->crt_data = start_trivial_array<uint8_t>(
            base + layout.crt_off, static_cast<size_t>(layout.crt.crt_slots) * layout.coded_bytes);
        enc->moments_data = start_trivial_array<uint8_t>(
            base + layout.moments_off, 4u * layout.coded_bytes);
        enc->scratch_data = start_trivial_array<uint8_t>(
            base + layout.scratch_off, layout.coded_bytes);
    }

    reset_r4_enc_state(enc, opts->session_epoch, /*force_zero_banks=*/true);
    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_reset(R4Encoder* enc, uint64_t session_epoch) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    reset_r4_enc_state(enc, session_epoch, /*force_zero_banks=*/false);
    return SERVAL_STATUS_OK;
}

void r4_encoder_destroy(R4Encoder* enc) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic) {
        return;
    }
    enc->magic = 0u;
    enc->workspace_base = nullptr;
    enc->workspace_bytes = 0u;
}

serval_status_t r4_encoder_add_source(R4Encoder* enc,
                                      uint64_t seq,
                                      const uint8_t* data,
                                      size_t data_bytes,
                                      bool prevalidated) noexcept {
    if (!prevalidated) {
        if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kR4EncMagic ||
                            data == nullptr || seq == std::numeric_limits<uint64_t>::max())) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (SERVAL_UNLIKELY(data_bytes != static_cast<size_t>(enc->opts.packet_bytes))) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    if (enc->t_count == 0u) {
        if (seq != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        enc->base_seq = 0u;
        enc->next_seq = 0u;
    } else if (seq != enc->next_seq) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t W = enc->r4.w;
    const uint32_t phys = enc->raw_cursor;
    if (++enc->raw_cursor == W) {
        enc->raw_cursor = 0u;
    }
    const size_t S = enc->coded_bytes;
    uint8_t* const raw_p = raw_slot(enc, phys);

    if (!enc->has_rolling) {
        if (raw_p != data) {
            std::memcpy(raw_p, data, S);
        }
        ++enc->t_count;
        enc->next_seq = enc->base_seq + enc->t_count;
        return SERVAL_STATUS_OK;
    }

    enc->banks_dirty = true;
    uint16_t in_s0 = 0u, in_s1 = 0u, in_s2 = 0u;
    v3_crt_stored_slots(enc->crt, seq, in_s0, in_s1, in_s2);
    uint8_t* const in_b0 = crt_slot(enc, in_s0);
    uint8_t* const in_b1 = (in_s1 != kV3SkipSlot) ? crt_slot(enc, in_s1) : nullptr;
    uint8_t* const in_b2 = (in_s2 != kV3SkipSlot) ? crt_slot(enc, in_s2) : nullptr;
    uint16_t in_yp[4];
    v3_ypows4(enc->crt, *enc->gf16_tbl, seq, in_yp);

    if (enc->t_count < static_cast<uint64_t>(W)) {
        if (raw_p != data) {
            std::memcpy(raw_p, data, S);
        }
        const uint8_t* const p_src = data;
        dispatch_stream_v3_patch_cache_batch(
            enc->dispatch_isa, enc->crt_data, enc->moments_data,
            &p_src, &in_s0, &in_s1, &in_s2, in_yp, 1u, S);
    } else {
#if defined(__GNUC__) || defined(__clang__)
        if (W >= 256u) {
            const uint8_t* const next_raw = raw_slot(enc, enc->raw_cursor);
            __builtin_prefetch(next_raw, 0, 1);
            __builtin_prefetch(next_raw + (S >> 1u), 0, 1);
        }
#endif
        const uint64_t ev_seq = seq - static_cast<uint64_t>(W);
        uint16_t ev_s0 = 0u, ev_s1 = 0u, ev_s2 = 0u;
        v3_crt_stored_slots(enc->crt, ev_seq, ev_s0, ev_s1, ev_s2);
        uint8_t* const ev_b0 = crt_slot(enc, ev_s0);
        uint8_t* const ev_b1 = (ev_s1 != kV3SkipSlot) ? crt_slot(enc, ev_s1) : nullptr;
        uint8_t* const ev_b2 = (ev_s2 != kV3SkipSlot) ? crt_slot(enc, ev_s2) : nullptr;
        uint16_t ev_yp[4];
        v3_ypows4(enc->crt, *enc->gf16_tbl, ev_seq, ev_yp);

        dispatch_stream_v3_add_src_slide(
            enc->dispatch_isa, raw_p,
            ev_b0, ev_b1, ev_b2,
            in_b0, in_b1, in_b2,
            enc->moments_data, data, ev_yp, in_yp, S);
    }

    ++enc->t_count;
    enc->next_seq = enc->base_seq + enc->t_count;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_add_source_framed(R4Encoder* enc,
                                             uint64_t seq,
                                             const uint8_t* raw_data,
                                             size_t raw_bytes,
                                             bool write_len_header,
                                             bool prevalidated) noexcept {
    const size_t hdr_b = write_len_header ? 4u : 0u;
    if (!prevalidated) {
        if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kR4EncMagic ||
                            (raw_bytes > 0u && raw_data == nullptr) ||
                            seq == std::numeric_limits<uint64_t>::max())) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const size_t S_chk = enc->coded_bytes;
        if (SERVAL_UNLIKELY(hdr_b > S_chk || raw_bytes > (S_chk - hdr_b) ||
                            raw_bytes > static_cast<size_t>(enc->opts.max_source_bytes) ||
                            (!write_len_header && enc->opts.fixed_size != 0u &&
                             raw_bytes != static_cast<size_t>(enc->opts.max_source_bytes)))) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    const size_t S = enc->coded_bytes;
    if (enc->t_count == 0u) {
        if (seq != 0u) return SERVAL_STATUS_INVALID_ARGUMENT;
        enc->base_seq = 0u;
        enc->next_seq = 0u;
    } else if (seq != enc->next_seq) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    auto write_framed = [&](uint8_t* dst) noexcept {
        if (write_len_header) {
            store_le32(dst, static_cast<uint32_t>(raw_bytes));
        }
        if (raw_bytes > 0u) {
            std::memcpy(dst + hdr_b, raw_data, raw_bytes);
        }
        const size_t used = hdr_b + raw_bytes;
        if (used < S) {
            std::memset(dst + used, 0, S - used);
        }
    };

    if (!enc->has_rolling || enc->t_count < static_cast<uint64_t>(enc->r4.w)) {
        // Warmup or Cauchy-only: frame directly into raw_slot (zero scratch copy!)
        uint8_t* const dst = raw_slot(enc, enc->raw_cursor);
        write_framed(dst);
        return r4_encoder_add_source(enc, seq, dst, S, true);
    }

    write_framed(enc->scratch_data);
    return r4_encoder_add_source(enc, seq, enc->scratch_data, S, true);
}

serval_status_t r4_encoder_emit_repair(R4Encoder* enc,
                                       uint64_t repair_ord,
                                       uint8_t* out_wire,
                                       size_t out_cap,
                                       size_t* out_written,
                                       bool prevalidated) noexcept {
    if (!prevalidated) {
        if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kR4EncMagic || !enc->has_rolling ||
                            out_wire == nullptr || out_written == nullptr ||
                            repair_ord == std::numeric_limits<uint64_t>::max())) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (SERVAL_UNLIKELY(out_cap < static_cast<size_t>(enc->opts.packet_bytes))) {
            *out_written = static_cast<size_t>(enc->opts.packet_bytes);
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    if (enc->has_emitted && repair_ord < enc->next_repair_ord) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const size_t S = enc->coded_bytes;
    if (enc->t_count == 0u) {
        enc->last_emit_scans = 0u;
        enc->last_emit_folds = 0u;
        enc->has_emitted = true;
        enc->next_repair_ord = repair_ord + 1u;
        std::memset(out_wire, 0, S);
        *out_written = S;
        return SERVAL_STATUS_OK;
    }

    uint16_t e_slots[48];
    uint8_t e_coeffs[48];
    uint16_t e_wm16[4];
    r4_row_moments(enc->crt, enc->opts.code_seed,
                        enc->opts.session_epoch, repair_ord, e_slots, e_coeffs, e_wm16);

    const bool rev = enc->eval_rev;
    enc->eval_rev = !rev;
    const StreamIsa isa = enc->dispatch_isa;
    const uint32_t n_folds = static_cast<uint32_t>(enc->crt.taps) * 3u;
    const uint8_t* c_ptrs[48];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t i = 0u; i < n_folds; ++i) {
        c_ptrs[i] = crt_slot(enc, e_slots[i]);
    }
    dispatch_stream_v3_eval_cache(isa, out_wire, nullptr, enc->crt_data, c_ptrs,
                                  e_coeffs, n_folds, enc->moments_data, e_wm16,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, 0u, S, rev);

    enc->last_emit_scans = 0u;
    enc->last_emit_folds = n_folds;
    enc->has_emitted = true;
    enc->next_repair_ord = repair_ord + 1u;
    *out_written = S;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_emit_cauchy_overflow(R4Encoder* enc,
                                                uint32_t cauchy_k,
                                                uint8_t* out_body,
                                                size_t out_cap) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic || out_body == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < enc->coded_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteSpan sp_ws{}, sp_out{};
    if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
        !make_span(out_body, enc->coded_bytes, sp_out) ||
        spans_overlap(sp_ws, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (enc->t_count == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    const uint32_t W = enc->r4.w;
    const size_t S = enc->coded_bytes;
    const uint64_t win_lo = (enc->t_count > static_cast<uint64_t>(W))
                                ? (enc->next_seq - static_cast<uint64_t>(W))
                                : enc->base_seq;
    uint32_t phys = (enc->t_count > static_cast<uint64_t>(W)) ? enc->raw_cursor : 0u;

    const uint8_t* ptrs[64];
    uint32_t coeffs[64];
    bool acc = false;
    uint64_t s = win_lo;
    while (s < enc->next_seq) {
        const uint32_t chunk =
            static_cast<uint32_t>(std::min<uint64_t>(64u, enc->next_seq - s));
        for (uint32_t i = 0u; i < chunk; ++i) {
            ptrs[i] = raw_slot(enc, phys);
            coeffs[i] = cauchy_coeff_gf32(*enc->gf16_tbl, cauchy_k, s + i);
            if (++phys == W) {
                phys = 0u;
            }
        }
        dispatch_stream_dot_gf32_1dst(enc->dispatch_isa, out_body, ptrs, coeffs, chunk, S, acc);
        acc = true;
        s += chunk;
    }
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_emit_cauchy_batch(R4Encoder* enc,
                                             const uint32_t* cauchy_ks,
                                             uint8_t* const* out_bodies,
                                             uint32_t batch_count,
                                             bool prevalidated) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic ||
        cauchy_ks == nullptr || out_bodies == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (batch_count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (!prevalidated) {
        size_t ks_bytes = 0u;
        size_t ptrs_bytes = 0u;
        ByteSpan sp_ws{}, sp_ks{}, sp_ptrs{};
        if (!checked_mul_sz(static_cast<size_t>(batch_count), sizeof(uint32_t), ks_bytes) ||
            !checked_mul_sz(static_cast<size_t>(batch_count), sizeof(uint8_t*), ptrs_bytes) ||
            !make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
            !make_span(cauchy_ks, ks_bytes, sp_ks) ||
            !make_span(out_bodies, ptrs_bytes, sp_ptrs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        uintptr_t prev_hi = 0u;
        bool monotonic = true;
        for (uint32_t r = 0u; r < batch_count; ++r) {
            ByteSpan sp_r{};
            if (out_bodies[r] == nullptr ||
                !make_span(out_bodies[r], enc->coded_bytes, sp_r) ||
                spans_overlap(sp_ws, sp_r) ||
                spans_overlap(sp_ks, sp_r) ||
                spans_overlap(sp_ptrs, sp_r)) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
            if (sp_r.lo < sp_r.hi) {
                if (monotonic && sp_r.lo >= prev_hi) {
                    prev_hi = sp_r.hi;
                } else {
                    monotonic = false;
                    for (uint32_t prev = 0u; prev < r; ++prev) {
                        ByteSpan sp_prev{};
                        (void)make_span(out_bodies[prev], enc->coded_bytes, sp_prev);
                        if (spans_overlap(sp_prev, sp_r)) {
                            return SERVAL_STATUS_INVALID_ARGUMENT;
                        }
                    }
                }
            }
        }
    }
    if (batch_count == 1u) {
        return r4_encoder_emit_cauchy_overflow(enc, cauchy_ks[0], out_bodies[0], enc->coded_bytes);
    }
    if (enc->t_count == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    const uint32_t W = enc->r4.w;
    const size_t S = enc->coded_bytes;
    const auto& tbl = *enc->gf16_tbl;
    const uint64_t win_lo = (enc->t_count > static_cast<uint64_t>(W))
                                ? (enc->next_seq - static_cast<uint64_t>(W))
                                : enc->base_seq;
    uint32_t phys = (enc->t_count > static_cast<uint64_t>(W)) ? enc->raw_cursor : 0u;

    const uint32_t strip_cap = (S <= 1536u) ? 32u : ((S <= 4096u) ? 16u : 8u);
    bool acc = false;
    uint64_t s = win_lo;
    while (s < enc->next_seq) {
        const uint32_t sc = static_cast<uint32_t>(std::min<uint64_t>(strip_cap, enc->next_seq - s));
        const uint8_t* ptrs[32];
        for (uint32_t i = 0u; i < sc; ++i) {
            ptrs[i] = raw_slot(enc, phys);
            if (++phys == W) phys = 0u;
        }
        for (uint32_t r = 0u; r < batch_count; ++r) {
            const uint32_t ck = cauchy_ks[r];
            uint32_t coeffs[32];
            for (uint32_t i = 0u; i < sc; ++i) {
                coeffs[i] = cauchy_coeff_gf32(tbl, ck, s + i);
            }
            dispatch_stream_dot_gf32_1dst(
                enc->dispatch_isa, out_bodies[r], ptrs, coeffs, sc, S, acc);
        }
        acc = true;
        s += sc;
    }
    return SERVAL_STATUS_OK;
}

uint64_t r4_encoder_source_count(const R4Encoder* enc) noexcept {
    return (enc != nullptr && enc->magic == kR4EncMagic) ? enc->t_count : 0u;
}

}  // namespace serval::v2::stream
