// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Zero-dependency C99 / C11 FFI Mode-2 Streaming wrappers for Serval (cheetah-rateless).
// Compiled strictly at baseline ISA with -fno-exceptions -fno-rtti; zero fountain dependency.

#include "internal/c_api/serval_c_internal.hpp"
#include "serval/stream.hpp"

using namespace serval::c_api_detail;

namespace {

static_assert(sizeof(serval_stream_config_t) == sizeof(size_t) + 32u,
              "serval_stream_config_t must have zero implicit padding");
static_assert(offsetof(serval_stream_config_t, packet_bytes) == 0u);
static_assert(offsetof(serval_stream_config_t, window_size) == sizeof(size_t));
static_assert(offsetof(serval_stream_config_t, parity_field) == sizeof(size_t) + 4u);
static_assert(offsetof(serval_stream_config_t, chunk_schedule) == sizeof(size_t) + 8u);
static_assert(offsetof(serval_stream_config_t, max_chunk_size) == sizeof(size_t) + 12u);
static_assert(offsetof(serval_stream_config_t, key_seed) == sizeof(size_t) + 16u);
static_assert(offsetof(serval_stream_config_t, decoder_history_windows) == sizeof(size_t) + 20u);
static_assert(offsetof(serval_stream_config_t, decoder_max_active_repairs) == sizeof(size_t) + 24u);
static_assert(offsetof(serval_stream_config_t, num_threads) == sizeof(size_t) + 28u);

static_assert(sizeof(serval_stream_repair_header_t) == SERVAL_STREAM_REPAIR_HEADER_BYTES);
static_assert(sizeof(serval_stream_repair_header_t) == sizeof(serval::RepairHeader));
static_assert(offsetof(serval_stream_repair_header_t, win_start) == 0u);
static_assert(offsetof(serval_stream_repair_header_t, win_end_exclusive) == 8u);
static_assert(offsetof(serval_stream_repair_header_t, repair_seq) == 16u);
static_assert(offsetof(serval_stream_repair_header_t, repair_coord) == 24u);
static_assert(offsetof(serval_stream_repair_header_t, flags) == 28u);
static_assert(offsetof(serval_stream_repair_header_t, reserved) == 30u);

static_assert(sizeof(serval_stream_compact_frame_t) == 48u,
              "serval_stream_compact_frame_t must be 48 bytes with zero implicit padding");
static_assert(offsetof(serval_stream_compact_frame_t, kind) == 0u);
static_assert(offsetof(serval_stream_compact_frame_t, reserved) == 4u);
static_assert(offsetof(serval_stream_compact_frame_t, source_seq) == 8u);
static_assert(offsetof(serval_stream_compact_frame_t, repair) == 16u);


static_assert(SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES == serval::RepairHeader::kMinCompactBytes);
static_assert(SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES == serval::RepairHeader::kMaxCompactBytes);
static_assert(SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES == serval::StreamCompactFrame::kMinBytes);
static_assert(SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES == serval::StreamCompactFrame::kMaxBytes);
static_assert(SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES == serval::RepairHeader::kRelativeGf16Bytes);
static_assert(SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES == serval::RepairHeader::kRelativeGf32Bytes);
static_assert(SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN == serval::RepairHeader::kRelativeMaxSpan);
static_assert(SERVAL_STREAM_FRAME_SHORT_MIN_BYTES == serval::StreamShortFrame::kMinBytes);
static_assert(SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES == serval::StreamShortFrame::kMinRepairBytes);
static_assert(SERVAL_STREAM_FRAME_SHORT_MAX_BYTES == serval::StreamShortFrame::kMaxBytes);
static_assert(SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW == serval::StreamShortFrame::kShortRepairMaxWindow);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES == serval::StreamRelativeFrame::kMinBytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES == serval::StreamRelativeFrame::kSourceBytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES ==
              serval::StreamRelativeFrame::kTinyRepairBytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES ==
              serval::StreamRelativeFrame::kFullGf16Bytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES ==
              serval::StreamRelativeFrame::kFullGf32Bytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES == serval::StreamRelativeFrame::kMaxBytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN == serval::StreamRelativeFrame::kMaxSpan);

static_assert(sizeof(serval_stream_decoder_stats_t) == 72u);
static_assert(offsetof(serval_stream_decoder_stats_t, source_received) == 0u);
static_assert(offsetof(serval_stream_decoder_stats_t, singular_holds) == 64u);


static_assert(static_cast<uint32_t>(serval::StreamParityField::GF16) == SERVAL_STREAM_PARITY_GF16);
static_assert(static_cast<uint32_t>(serval::StreamParityField::GF32) == SERVAL_STREAM_PARITY_GF32);
static_assert(static_cast<uint32_t>(serval::StreamChunkSchedule::Flat256) == SERVAL_STREAM_CHUNK_FLAT256);
static_assert(static_cast<uint32_t>(serval::StreamChunkSchedule::DyadicRamp) == SERVAL_STREAM_CHUNK_DYADIC_RAMP);
static_assert(static_cast<uint32_t>(serval::StreamCompactFrame::Kind::Source) == SERVAL_STREAM_FRAME_SOURCE);
static_assert(static_cast<uint32_t>(serval::StreamCompactFrame::Kind::Repair) == SERVAL_STREAM_FRAME_REPAIR);


inline bool to_cpp_parity_field(serval_stream_parity_field_t f, serval::StreamParityField& out) noexcept {
    switch (f) {
        case SERVAL_STREAM_PARITY_GF16: out = serval::StreamParityField::GF16; return true;
        case SERVAL_STREAM_PARITY_GF32: out = serval::StreamParityField::GF32; return true;
        default: return false;
    }
}

inline bool to_cpp_chunk_schedule(serval_stream_chunk_schedule_t s, serval::StreamChunkSchedule& out) noexcept {
    switch (s) {
        case SERVAL_STREAM_CHUNK_FLAT256:     out = serval::StreamChunkSchedule::Flat256; return true;
        case SERVAL_STREAM_CHUNK_DYADIC_RAMP: out = serval::StreamChunkSchedule::DyadicRamp; return true;
        default: return false;
    }
}


inline serval::RepairHeader to_cpp_repair_header(
    const serval_stream_repair_header_t& h,
    bool read_repair_seq = true) noexcept {
    serval::RepairHeader out{};
    out.win_start = h.win_start;
    out.win_end_exclusive = h.win_end_exclusive;
    out.repair_seq = read_repair_seq ? h.repair_seq : 0u;
    out.repair_coord = h.repair_coord;
    out.flags = h.flags;
    out.reserved = h.reserved;
    return out;
}

// Decoder ingestion never consumes repair_seq (which compact/short/relative wire profiles omit).
inline serval::RepairHeader to_cpp_decoder_repair_header(
    const serval_stream_repair_header_t& h) noexcept {
    return to_cpp_repair_header(h, false);
}

inline serval_stream_repair_header_t to_c_repair_header(const serval::RepairHeader& h) noexcept {
    serval_stream_repair_header_t out{};
    out.win_start = h.win_start;
    out.win_end_exclusive = h.win_end_exclusive;
    out.repair_seq = h.repair_seq;
    out.repair_coord = h.repair_coord;
    out.flags = h.flags;
    out.reserved = h.reserved;
    return out;
}


inline bool stream_coord_collides_with_window(uint32_t repair_coord,
                                              uint64_t win_start,
                                              uint64_t win_end) noexcept {
    if (repair_coord >= serval::kStreamSourceDomainSize) {
        return false;
    }
    const uint64_t len = win_end - win_start;
    if (len >= serval::kStreamSourceDomainSize) {
        return true;
    }
    const uint32_t start_mod = static_cast<uint32_t>(win_start & serval::kStreamSourceCoordMask);
    const uint32_t end_mod = static_cast<uint32_t>((win_end - 1u) & serval::kStreamSourceCoordMask);
    if (start_mod <= end_mod) {
        return repair_coord >= start_mod && repair_coord <= end_mod;
    }
    return repair_coord >= start_mod || repair_coord <= end_mod;
}

inline bool is_valid_stream_repair_header_fields(uint64_t win_start,
                                                 uint64_t win_end_exclusive,
                                                 uint32_t repair_coord,
                                                 uint16_t flags,
                                                 uint16_t reserved) noexcept {
    if ((flags & ~serval::kRepairFlagParityGf32) != 0u || reserved != 0u) {
        return false;
    }
    if (win_end_exclusive < win_start) {
        return false;
    }
    const uint64_t win_len = win_end_exclusive - win_start;
    if (win_len >= serval::kStreamSourceDomainSize) {
        return false;
    }
    const bool is_gf32 = ((flags & serval::kRepairFlagParityGf32) != 0u);
    if (is_gf32) {
        if (repair_coord >= serval::kMaxDomainSize) {
            return false;
        }
    } else {
        if (repair_coord >= 65536u) {
            return false;
        }
    }
    if (win_len > 0u &&
        stream_coord_collides_with_window(repair_coord, win_start, win_end_exclusive)) {
        return false;
    }
    return true;
}


inline bool stream_config_equal(const serval::StreamConfig& a,
                                const serval::StreamConfig& b) noexcept {
    return a.window_size == b.window_size &&
           a.packet_bytes == b.packet_bytes &&
           a.parity_field == b.parity_field &&
           a.chunk_schedule == b.chunk_schedule &&
           a.max_chunk_size == b.max_chunk_size &&
           a.key_seed == b.key_seed &&
           a.decoder_history_windows == b.decoder_history_windows &&
           a.decoder_max_active_repairs == b.decoder_max_active_repairs &&
           a.verify_wire_consistency == b.verify_wire_consistency;
}


inline serval_stream_config_t default_c_stream_config() noexcept {
    const serval::StreamConfig def{};
    serval_stream_config_t out{};
    out.packet_bytes = def.packet_bytes;
    out.window_size = def.window_size;
    out.parity_field = static_cast<serval_stream_parity_field_t>(static_cast<uint8_t>(def.parity_field));
    out.chunk_schedule = static_cast<serval_stream_chunk_schedule_t>(static_cast<uint8_t>(def.chunk_schedule));
    out.max_chunk_size = def.max_chunk_size;
    out.key_seed = def.key_seed;
    out.decoder_history_windows = def.decoder_history_windows;
    out.decoder_max_active_repairs = def.decoder_max_active_repairs;
    out.num_threads = 1u;
    return out;
}

inline serval_status_t parse_stream_config(const serval_stream_config_t& c_cfg,
                                           serval::StreamConfig& out_cpp,
                                           uint32_t& out_eff_threads) noexcept {
    if (c_cfg.num_threads > SERVAL_MAX_THREADS) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    serval::StreamParityField pf{};
    if (!to_cpp_parity_field(c_cfg.parity_field, pf)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    serval::StreamChunkSchedule cs{};
    if (!to_cpp_chunk_schedule(c_cfg.chunk_schedule, cs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    serval::StreamConfig cfg{};
    cfg.window_size = c_cfg.window_size;
    cfg.packet_bytes = c_cfg.packet_bytes;
    cfg.parity_field = pf;
    cfg.chunk_schedule = cs;
    cfg.max_chunk_size = c_cfg.max_chunk_size;
    cfg.key_seed = c_cfg.key_seed;
    cfg.decoder_history_windows = c_cfg.decoder_history_windows;
    cfg.decoder_max_active_repairs = c_cfg.decoder_max_active_repairs;
    if (!serval::validate_stream_config(cfg)) {
        return (cfg.packet_bytes == 0u) ? SERVAL_STATUS_INVALID_SIZE : SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (serval::stream_repair_wire_bytes(cfg.packet_bytes, cfg.parity_field) == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    out_cpp = cfg;
    out_eff_threads = (c_cfg.num_threads <= 1u) ? 1u : c_cfg.num_threads;
    return SERVAL_STATUS_OK;
}


}  // namespace

struct serval_stream_encoder {
    serval::Workspace ws;
    serval::Workspace scratch;
    serval::StreamEncoder impl;
    CThreadPool* owned_pool = nullptr;
    serval_thread_pool* shared_pool = nullptr;
    serval_stream_config_t c_cfg = default_c_stream_config();
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    size_t repair_wire = 0u;
    AlignedArray<uint8_t*> out_ptrs_buf;
    AlignedArray<serval::RepairHeader> hdrs_buf;

    ~serval_stream_encoder() noexcept {
        impl = serval::StreamEncoder{};
        c_pool_destroy(owned_pool);
        owned_pool = nullptr;
        serval_thread_pool::release(shared_pool);
        shared_pool = nullptr;
    }

    serval::ParallelForFn parallel_for() noexcept {
        if (shared_pool != nullptr) {
            return shared_pool->parallel_for();
        }
        return (owned_pool != nullptr) ? c_pool_parallel_for_fn(owned_pool) : serval::ParallelForFn{};
    }

    const CThreadPool* active_pool() const noexcept {
        return (shared_pool != nullptr) ? shared_pool->pool : owned_pool;
    }
};

struct serval_stream_decoder {
    serval::Workspace ws;
    serval::Workspace scratch;
    serval::StreamDecoder impl;
    CThreadPool* owned_pool = nullptr;
    serval_thread_pool* shared_pool = nullptr;
    serval_stream_config_t c_cfg = default_c_stream_config();
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    size_t repair_wire = 0u;
    serval_stream_recover_fn user_cb = nullptr;
    void* user_ctx = nullptr;
    bool in_callback = false;
    bool verify_wire_consistency = false;
    AlignedArray<serval::RepairHeader> hdrs_buf;
    AlignedArray<const uint8_t*> ptrs_buf;
    AlignedArray<size_t> lens_buf;

    ~serval_stream_decoder() noexcept {
        impl = serval::StreamDecoder{};
        c_pool_destroy(owned_pool);
        owned_pool = nullptr;
        serval_thread_pool::release(shared_pool);
        shared_pool = nullptr;
    }

    serval::ParallelForFn parallel_for() noexcept {
        if (shared_pool != nullptr) {
            return shared_pool->parallel_for();
        }
        return (owned_pool != nullptr) ? c_pool_parallel_for_fn(owned_pool) : serval::ParallelForFn{};
    }

    const CThreadPool* active_pool() const noexcept {
        return (shared_pool != nullptr) ? shared_pool->pool : owned_pool;
    }

    inline serval::StreamRecoverCallback make_cpp_callback() noexcept;
};

namespace {

void stream_recover_trampoline(void* raw_ctx,
                               uint64_t seq,
                               const uint8_t* data,
                               size_t packet_bytes) noexcept {
    auto* self = static_cast<serval_stream_decoder*>(raw_ctx);
    serval_stream_recover_fn cb = self->user_cb;
    void* uctx = self->user_ctx;
    if (cb == nullptr) {
        return;
    }
    self->in_callback = true;
    cb(uctx, seq, data, packet_bytes);
    self->in_callback = false;
}

}  // namespace

inline serval::StreamRecoverCallback serval_stream_decoder::make_cpp_callback() noexcept {
    if (user_cb == nullptr) {
        return serval::StreamRecoverCallback{};
    }
    return serval::StreamRecoverCallback{&stream_recover_trampoline, this};
}


extern "C" {

// ============================================================================
// Mode 2: Pure Helpers & Framing
// ============================================================================

SERVAL_C_API void SERVAL_CALL serval_stream_config_default(serval_stream_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    *out_cfg = default_c_stream_config();
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_wire_bytes(
    size_t packet_bytes,
    serval_stream_parity_field_t parity_field) {
    serval::StreamParityField pf{};
    if (!to_cpp_parity_field(parity_field, pf)) {
        return 0u;
    }
    const size_t max_pad = (pf == serval::StreamParityField::GF32) ? 3u : 1u;
    if (packet_bytes == 0u || packet_bytes > std::numeric_limits<size_t>::max() - max_pad) {
        return 0u;
    }
    return serval::stream_repair_wire_bytes(packet_bytes, pf);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_REPAIR_HEADER_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st =
        check_disjoint_ranges(hdr, sizeof(*hdr), out_buf, SERVAL_STREAM_REPAIR_HEADER_BYTES);
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }
    const uint64_t ws = hdr->win_start;
    const uint64_t we = hdr->win_end_exclusive;
    const uint64_t rs = hdr->repair_seq;
    const uint32_t rc = hdr->repair_coord;
    const uint16_t fl = hdr->flags;
    const uint16_t rv = hdr->reserved;
    if (!is_valid_stream_repair_header_fields(ws, we, rc, fl, rv)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    put_le64(out_buf + 0u, ws);
    put_le64(out_buf + 8u, we);
    put_le64(out_buf + 16u, rs);
    put_le32(out_buf + 24u, rc);
    put_le16(out_buf + 28u, fl);
    put_le16(out_buf + 30u, rv);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_repair_header_t* out_hdr) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < SERVAL_STREAM_REPAIR_HEADER_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st =
        check_disjoint_ranges(in_buf, SERVAL_STREAM_REPAIR_HEADER_BYTES, out_hdr, sizeof(*out_hdr));
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }
    const uint64_t ws = get_le64(in_buf + 0u);
    const uint64_t we = get_le64(in_buf + 8u);
    const uint64_t rs = get_le64(in_buf + 16u);
    const uint32_t rc = get_le32(in_buf + 24u);
    const uint16_t fl = get_le16(in_buf + 28u);
    const uint16_t rv = get_le16(in_buf + 30u);
    if (!is_valid_stream_repair_header_fields(ws, we, rc, fl, rv)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    out_hdr->win_start = ws;
    out_hdr->win_end_exclusive = we;
    out_hdr->repair_seq = rs;
    out_hdr->repair_coord = rc;
    out_hdr->flags = fl;
    out_hdr->reserved = rv;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_stream_repair_header_is_canonical_anchored(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0;
    }
    return to_cpp_repair_header(*hdr, false).is_canonical_anchored_repair() ? 1 : 0;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_header_compact_size(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return to_cpp_repair_header(*hdr, false).compact_serialized_size();
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize_compact(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_repair_header(*hdr, false);
    const size_t need = cpp_hdr.compact_serialized_size();
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st =
        cpp_hdr.serialize_compact(serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize_compact(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_repair_header_t* out_hdr,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_hdr, sizeof(*out_hdr)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uint8_t tag = in_buf[0];
    const uint32_t hi = static_cast<uint32_t>(tag >> 6u);
    size_t total = 0u;
    if (hi < 3u) {
        const size_t meta_bytes = ((tag & 0x20u) != 0u) ? 4u : 3u;
        const size_t ws_bytes = (hi == 0u) ? 4u : ((hi == 1u) ? 6u : 8u);
        total = 1u + meta_bytes + ws_bytes;
        if (in_bytes < total) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    } else if (tag != 0xC0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    } else {
        if (in_bytes < 11u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        total = ((in_buf[10] & 0x80u) != 0u) ? 14u : 13u;
        if (in_bytes < total) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_hdr, sizeof(*out_hdr), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::RepairHeader cpp_hdr{};
    size_t consumed = 0u;
    const serval::Status st = serval::RepairHeader::deserialize_compact(
        serval::ConstByteSpan{in_buf, in_bytes}, cpp_hdr, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_hdr = to_c_repair_header(cpp_hdr);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_header_relative_size(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return to_cpp_repair_header(*hdr, false).relative_serialized_size();
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize_relative(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_repair_header(*hdr, false);
    const size_t need = cpp_hdr.relative_serialized_size();
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st =
        cpp_hdr.serialize_relative(serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize_relative(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint64_t min_win_start,
    uint64_t max_win_start,
    serval_stream_repair_header_t* out_hdr,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_hdr, sizeof(*out_hdr)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t total = ((in_buf[0] & 0x80u) != 0u)
                             ? SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES
                             : SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES;
    if (in_bytes < total) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_hdr, sizeof(*out_hdr), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::RepairHeader cpp_hdr{};
    size_t consumed = 0u;
    const serval::Status st = serval::RepairHeader::deserialize_relative(
        serval::ConstByteSpan{in_buf, in_bytes}, min_win_start, max_win_start, cpp_hdr, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_hdr = to_c_repair_header(cpp_hdr);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_compact_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len) {
    if (prefix == nullptr || prefix_len == 0u || range_wraps(prefix, prefix_len)) {
        return 0u;
    }
    return serval::StreamCompactFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{prefix, prefix_len});
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_compact_frame_source_size(uint64_t seq) {
    return serval::StreamCompactFrame::source_serialized_size(seq);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(out_buf, out_cap) || range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t need = serval::StreamCompactFrame::source_serialized_size(seq);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamCompactFrame::serialize_source(
        seq, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    return serval_stream_repair_header_serialize_compact(hdr, out_buf, out_cap, out_written);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_frame == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_frame, sizeof(*out_frame)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uint8_t tag = in_buf[0];
    size_t total = 0u;
    if (tag == 0xC1u || tag == 0xC2u || tag == 0xC3u) {
        total = (tag == 0xC1u) ? 5u : ((tag == 0xC2u) ? 7u : 9u);
        if (in_bytes < total) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    } else if (tag > 0xC0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    } else {
        if (tag == 0xC0u && in_bytes < 11u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        total = serval::StreamCompactFrame::encoded_size_from_prefix(
            serval::ConstByteSpan{in_buf, in_bytes});
        if (total == 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (in_bytes < total) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_frame, sizeof(*out_frame), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::StreamCompactFrame cpp_frame{};
    size_t consumed = 0u;
    const serval::Status st = serval::StreamCompactFrame::deserialize(
        serval::ConstByteSpan{in_buf, in_bytes}, cpp_frame, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    out_frame->kind = (cpp_frame.kind == serval::StreamCompactFrame::Kind::Repair)
                          ? static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_REPAIR)
                          : static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_SOURCE);
    out_frame->reserved = 0u;
    out_frame->source_seq = cpp_frame.source_seq;
    out_frame->repair = to_c_repair_header(cpp_frame.repair);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len) {
    if (prefix == nullptr || prefix_len == 0u || range_wraps(prefix, prefix_len)) {
        return 0u;
    }
    return serval::StreamShortFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{prefix, prefix_len});
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_source_size(uint64_t seq) {
    return serval::StreamShortFrame::source_serialized_size(seq);
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_repair_size(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return serval::StreamShortFrame::repair_serialized_size(to_cpp_repair_header(*hdr, false));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_SHORT_MIN_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(out_buf, out_cap) || range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t need = serval::StreamShortFrame::source_serialized_size(seq);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamShortFrame::serialize_source(
        seq, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_repair_header(*hdr, false);
    const size_t need = serval::StreamShortFrame::repair_serialized_size(cpp_hdr);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamShortFrame::serialize_repair(
        cpp_hdr, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_frame == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_frame, sizeof(*out_frame)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (in_buf[0] == 0xC0u && in_bytes < 11u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t total = serval::StreamShortFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{in_buf, in_bytes});
    if (total == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < total) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_frame, sizeof(*out_frame), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::StreamShortFrame cpp_frame{};
    size_t consumed = 0u;
    const serval::Status st = serval::StreamShortFrame::deserialize(
        serval::ConstByteSpan{in_buf, in_bytes}, cpp_frame, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    out_frame->kind = (cpp_frame.kind == serval::StreamShortFrame::Kind::Repair)
                          ? static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_REPAIR)
                          : static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_SOURCE);
    out_frame->reserved = 0u;
    out_frame->source_seq = cpp_frame.source_seq;
    out_frame->repair = to_c_repair_header(cpp_frame.repair);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len) {
    if (prefix == nullptr || prefix_len == 0u || range_wraps(prefix, prefix_len)) {
        return 0u;
    }
    return serval::StreamRelativeFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{prefix, prefix_len});
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_source_size(uint64_t seq) {
    return serval::StreamRelativeFrame::source_serialized_size(seq);
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_repair_size(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return serval::StreamRelativeFrame::repair_serialized_size(to_cpp_repair_header(*hdr, false));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(out_buf, out_cap) || range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t need = serval::StreamRelativeFrame::source_serialized_size(seq);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t ov = check_disjoint_ranges(out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamRelativeFrame::serialize_source(
        seq, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_repair_header(*hdr, false);
    const size_t need = serval::StreamRelativeFrame::repair_serialized_size(cpp_hdr);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamRelativeFrame::serialize_repair(
        cpp_hdr, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint64_t min_seq,
    uint64_t max_seq,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_frame == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_frame, sizeof(*out_frame)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t total = serval::StreamRelativeFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{in_buf, in_bytes});
    if (total == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < total) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_frame, sizeof(*out_frame), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::StreamRelativeFrame cpp_frame{};
    size_t consumed = 0u;
    const serval::Status st = serval::StreamRelativeFrame::deserialize(
        serval::ConstByteSpan{in_buf, in_bytes}, min_seq, max_seq, cpp_frame, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    out_frame->kind = (cpp_frame.kind == serval::StreamRelativeFrame::Kind::Repair)
                          ? static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_REPAIR)
                          : static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_SOURCE);
    out_frame->reserved = 0u;
    out_frame->source_seq = cpp_frame.source_seq;
    out_frame->repair = to_c_repair_header(cpp_frame.repair);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

// ============================================================================
// Mode 2: Stream Encoder
// ============================================================================

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_create_with_pool(
    const serval_stream_config_t* cfg,
    serval_thread_pool_t* pool,
    serval_stream_encoder_t** out_enc) {
    if (out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (sizeof(*out_enc) >
        std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(out_enc)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (cfg != nullptr) {
        const serval_status_t ov_st =
            check_disjoint_ranges(out_enc, sizeof(*out_enc), cfg, sizeof(*cfg));
        if (ov_st != SERVAL_STATUS_OK) {
            return ov_st;
        }
    }
    if (pool != nullptr) {
        const serval_status_t ov_p =
            check_disjoint_ranges(out_enc, sizeof(*out_enc), pool, sizeof(*pool));
        if (ov_p != SERVAL_STATUS_OK) {
            return ov_p;
        }
    }
    *out_enc = nullptr;
    if (cfg == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const serval_stream_config_t c_cfg = *cfg;
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_stream_config(c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (pool != nullptr) {
        eff_threads = pool->eff_threads;
    }

    const size_t req_ws = serval::StreamEncoder::required_workspace_bytes(cpp_cfg);
    const size_t req_scratch = serval::StreamEncoder::required_scratch_bytes(cpp_cfg);
    if (req_ws == 0u || req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    serval_stream_encoder_t* enc = alloc_handle<serval_stream_encoder_t>();
    if (enc == nullptr) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    if (pool != nullptr) {
        if (!pool->try_retain()) {
            free_handle(enc);
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        enc->shared_pool = pool;
    }

    if (!enc->ws.reserve(req_ws) || !enc->scratch.reserve(req_scratch)) {
        free_handle(enc);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    constexpr size_t kStreamBatchPrealloc = 256u;
    if (enc->out_ptrs_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK ||
        enc->hdrs_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK) {
        free_handle(enc);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    if (pool == nullptr && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        enc->owned_pool = c_pool_create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            free_handle(enc);
            return pool_st;
        }
    }

    const serval::Status st = enc->impl.reset(cpp_cfg, enc->ws);
    if (st != serval::Status::Ok) {
        free_handle(enc);
        return to_c_status(st);
    }

    enc->c_cfg = c_cfg;
    enc->cpp_cfg = cpp_cfg;
    enc->eff_threads = eff_threads;
    enc->repair_wire = enc->impl.repair_wire_bytes();
    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_create(
    const serval_stream_config_t* cfg,
    serval_stream_encoder_t** out_enc) {
    return serval_stream_encoder_create_with_pool(cfg, nullptr, out_enc);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_destroy(
    serval_stream_encoder_t* enc) {
    free_handle(enc);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_reset(
    serval_stream_encoder_t* enc,
    const serval_stream_config_t* cfg) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Copy effective config by value onto the stack before touching any arena state.
    const serval_stream_config_t c_cfg = (cfg != nullptr) ? *cfg : enc->c_cfg;
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_stream_config(c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (enc->shared_pool != nullptr) {
        eff_threads = enc->shared_pool->eff_threads;
    }

    const size_t req_ws = serval::StreamEncoder::required_workspace_bytes(cpp_cfg);
    const size_t req_scratch = serval::StreamEncoder::required_scratch_bytes(cpp_cfg);
    if (req_ws == 0u || req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const bool same_layout =
        (stream_config_equal(cpp_cfg, enc->cpp_cfg) && req_ws <= enc->ws.capacity());
    const bool stage_new_ws = !same_layout;
    const bool need_new_scratch = (req_scratch > enc->scratch.capacity());
    const bool need_new_pool = (enc->shared_pool == nullptr) && (eff_threads != enc->eff_threads);

    serval::Workspace new_ws;
    if (stage_new_ws && !new_ws.reserve(req_ws)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    serval::Workspace new_scratch;
    if (need_new_scratch && !new_scratch.reserve(req_scratch)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    CThreadPool* new_pool = nullptr;
    if (need_new_pool && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        new_pool = c_pool_create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            return pool_st;
        }
    }

    if (stage_new_ws) {
        serval::StreamEncoder new_impl;
        const serval::Status st = new_impl.reset(cpp_cfg, new_ws);
        if (st != serval::Status::Ok) {
            c_pool_destroy(new_pool);
            return to_c_status(st);
        }
        enc->impl = std::move(new_impl);
        enc->ws = std::move(new_ws);
    } else {
        enc->impl = serval::StreamEncoder{};
        enc->ws.reset();
        const serval::Status st = enc->impl.reset(cpp_cfg, enc->ws);
        if (st != serval::Status::Ok) {
            c_pool_destroy(new_pool);
            return to_c_status(st);
        }
    }

    if (need_new_scratch) {
        enc->scratch = std::move(new_scratch);
    } else {
        enc->scratch.reset();
    }

    if (need_new_pool) {
        c_pool_destroy(enc->owned_pool);
        enc->owned_pool = new_pool;
    }

    enc->c_cfg = c_cfg;
    enc->cpp_cfg = cpp_cfg;
    enc->eff_threads = eff_threads;
    enc->repair_wire = enc->impl.repair_wire_bytes();
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_add_source_packet(
    serval_stream_encoder_t* enc,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes) {
    if (enc == nullptr || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes != enc->cpp_cfg.packet_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    return to_c_status(enc->impl.add_source_packet(seq, data));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_advance_window(
    serval_stream_encoder_t* enc,
    uint64_t new_win_start) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return to_c_status(enc->impl.advance_window(new_win_start));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair(
    serval_stream_encoder_t* enc,
    uint8_t* out,
    size_t out_cap,
    serval_stream_repair_header_t* out_header) {
    if (enc == nullptr || out == nullptr || out_header == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < enc->repair_wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[2];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 2u, out, enc->repair_wire, true) ||
        !push_interval(ivs, n_ivs, 2u, out_header, sizeof(serval_stream_repair_header_t), true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    enc->scratch.reset();
    serval::RepairHeader cpp_hdr{};
    const serval::Status st = enc->impl.emit_repair(out, &cpp_hdr, enc->scratch, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_header = to_c_repair_header(cpp_hdr);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair_batch(
    serval_stream_encoder_t* enc,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    serval_stream_repair_header_t* out_headers) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (out_ptrs == nullptr || out_headers == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t ptr_arr_bytes = 0u;
    size_t caps_arr_bytes = 0u;
    size_t hdrs_arr_bytes = 0u;
    if (check_array_extent(out_ptrs, count, sizeof(uint8_t*), ptr_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_caps, count, sizeof(size_t), caps_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_headers, count, sizeof(serval_stream_repair_header_t), hdrs_arr_bytes) !=
            SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (out_caps != nullptr && out_caps[i] < enc->repair_wire) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (range_wraps(out_ptrs[i], enc->repair_wire)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    ByteInterval fixed_ivs[3];
    size_t n_fixed = 0u;
    if (!push_interval(fixed_ivs, n_fixed, 3u, out_ptrs, ptr_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 3u, out_caps, caps_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 3u, out_headers, hdrs_arr_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st = check_write_disjoint_readonly(
        fixed_ivs,
        n_fixed,
        static_cast<size_t>(count),
        [&](size_t i, ByteInterval& out) noexcept {
            return make_interval(out_ptrs[i], enc->repair_wire, true, out);
        },
        0u,
        empty_interval_fetcher);
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }

    // Preflight sequence wrap & non-empty window across the FULL count upfront, then emit in
    // bounded <= 256-entry (2 * kStreamCosetSize) chunks using the preallocated staging buffer
    // so count > 256 performs ZERO hot-path heap allocations.
    const serval::Status pf_st = enc->impl.preflight_emit_repair_batch_count(count);
    if (pf_st != serval::Status::Ok) {
        return to_c_status(pf_st);
    }
    const uint32_t chunk_cap = static_cast<uint32_t>(enc->hdrs_buf.capacity());
    if (chunk_cap == 0u) {
        return SERVAL_STATUS_INTERNAL_ERROR;
    }
    serval::RepairHeader* stage_hdrs = enc->hdrs_buf.data();
    for (uint32_t base_i = 0u; base_i < count; base_i += chunk_cap) {
        const uint32_t rem = count - base_i;
        const uint32_t take = (rem < chunk_cap) ? rem : chunk_cap;
        enc->scratch.reset();
        const serval::Status st = enc->impl.emit_repair_batch(
            take, out_ptrs + base_i, stage_hdrs, enc->scratch, enc->parallel_for());
        if (st != serval::Status::Ok) {
            return to_c_status(st);
        }
        for (uint32_t j = 0u; j < take; ++j) {
            out_headers[base_i + j] = to_c_repair_header(stage_hdrs[j]);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair_batch_contiguous(
    serval_stream_encoder_t* enc,
    uint32_t count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t row_stride,
    serval_stream_repair_header_t* out_headers) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (out_data == nullptr || out_headers == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const size_t wire = enc->repair_wire;
    const size_t stride = (row_stride == 0u) ? wire : row_stride;
    if (stride < wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    size_t hdrs_arr_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(count - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, wire, required_bytes) ||
        out_bytes < required_bytes ||
        check_array_extent(out_headers, count, sizeof(serval_stream_repair_header_t), hdrs_arr_bytes) !=
            SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[2];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 2u, out_data, required_bytes, true) ||
        !push_interval(ivs, n_ivs, 2u, out_headers, hdrs_arr_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    // Preflight sequence wrap & non-empty window across the FULL count upfront, then emit in
    // bounded <= 256-entry chunks using preallocated out_ptrs_buf & hdrs_buf (0 hot-path allocs).
    const serval::Status pf_st = enc->impl.preflight_emit_repair_batch_count(count);
    if (pf_st != serval::Status::Ok) {
        return to_c_status(pf_st);
    }
    const size_t raw_cap = (enc->out_ptrs_buf.capacity() < enc->hdrs_buf.capacity())
                               ? enc->out_ptrs_buf.capacity()
                               : enc->hdrs_buf.capacity();
    const uint32_t chunk_cap = static_cast<uint32_t>(raw_cap);
    if (chunk_cap == 0u) {
        return SERVAL_STATUS_INTERNAL_ERROR;
    }
    uint8_t** ptrs = enc->out_ptrs_buf.data();
    serval::RepairHeader* stage_hdrs = enc->hdrs_buf.data();
    const uint32_t clear_n = (count < chunk_cap) ? count : chunk_cap;
    ScopedZeroArray<uint8_t*> clear_ptrs(ptrs, clear_n);
    for (uint32_t base_i = 0u; base_i < count; base_i += chunk_cap) {
        const uint32_t rem = count - base_i;
        const uint32_t take = (rem < chunk_cap) ? rem : chunk_cap;
        for (uint32_t j = 0u; j < take; ++j) {
            ptrs[j] = out_data + static_cast<size_t>(base_i + j) * stride;
        }
        enc->scratch.reset();
        const serval::Status st = enc->impl.emit_repair_batch(
            take, ptrs, stage_hdrs, enc->scratch, enc->parallel_for());
        if (st != serval::Status::Ok) {
            return to_c_status(st);
        }
        for (uint32_t j = 0u; j < take; ++j) {
            out_headers[base_i + j] = to_c_repair_header(stage_hdrs[j]);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_encoder_packet_bytes(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->cpp_cfg.packet_bytes : 0u;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_encoder_repair_wire_bytes(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->repair_wire : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_window_size(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->cpp_cfg.window_size : 0u;
}

SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_window_start(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.window_start() : 0u;
}

SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_window_end_exclusive(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.window_end_exclusive() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_active_window_count(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.active_window_count() : 0u;
}

SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_next_repair_seq(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.next_repair_seq() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_num_threads(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->eff_threads : 0u;
}

// ============================================================================
// Mode 2: Stream Decoder
// ============================================================================

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_create_with_pool(
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx,
    serval_thread_pool_t* pool,
    serval_stream_decoder_t** out_dec) {
    if (out_dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (sizeof(*out_dec) >
        std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(out_dec)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (cfg != nullptr) {
        const serval_status_t ov_st =
            check_disjoint_ranges(out_dec, sizeof(*out_dec), cfg, sizeof(*cfg));
        if (ov_st != SERVAL_STATUS_OK) {
            return ov_st;
        }
    }
    if (pool != nullptr) {
        const serval_status_t ov_p =
            check_disjoint_ranges(out_dec, sizeof(*out_dec), pool, sizeof(*pool));
        if (ov_p != SERVAL_STATUS_OK) {
            return ov_p;
        }
    }
    *out_dec = nullptr;
    if (cfg == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const serval_stream_config_t c_cfg = *cfg;
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_stream_config(c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (pool != nullptr) {
        eff_threads = pool->eff_threads;
    }

    const size_t req_ws = serval::StreamDecoder::required_workspace_bytes(cpp_cfg);
    const size_t req_scratch = serval::StreamDecoder::required_scratch_bytes(cpp_cfg);
    if (req_ws == 0u || req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    serval_stream_decoder_t* dec = alloc_handle<serval_stream_decoder_t>();
    if (dec == nullptr) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    if (pool != nullptr) {
        if (!pool->try_retain()) {
            free_handle(dec);
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        dec->shared_pool = pool;
    }

    if (!dec->ws.reserve(req_ws) || !dec->scratch.reserve(req_scratch)) {
        free_handle(dec);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    constexpr size_t kStreamBatchPrealloc = 256u;
    if (dec->hdrs_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK ||
        dec->ptrs_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK ||
        dec->lens_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK) {
        free_handle(dec);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    if (pool == nullptr && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        dec->owned_pool = c_pool_create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            free_handle(dec);
            return pool_st;
        }
    }

    dec->user_cb = on_recover;
    dec->user_ctx = (on_recover != nullptr) ? user_ctx : nullptr;
    const serval::Status st = dec->impl.reset(cpp_cfg, dec->ws, dec->make_cpp_callback());
    if (st != serval::Status::Ok) {
        free_handle(dec);
        return to_c_status(st);
    }

    dec->c_cfg = c_cfg;
    dec->cpp_cfg = cpp_cfg;
    dec->eff_threads = eff_threads;
    dec->repair_wire = dec->impl.repair_wire_bytes();
    *out_dec = dec;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_create(
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx,
    serval_stream_decoder_t** out_dec) {
    return serval_stream_decoder_create_with_pool(cfg, on_recover, user_ctx, nullptr, out_dec);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_destroy(
    serval_stream_decoder_t* dec) {
    if (dec == nullptr) {
        return SERVAL_STATUS_OK;
    }
    if (dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    free_handle(dec);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_reset(
    serval_stream_decoder_t* dec,
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Copy effective config by value onto the stack before touching any arena state.
    const serval_stream_config_t c_cfg = (cfg != nullptr) ? *cfg : dec->c_cfg;
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_stream_config(c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    cpp_cfg.verify_wire_consistency = dec->verify_wire_consistency;
    if (dec->shared_pool != nullptr) {
        eff_threads = dec->shared_pool->eff_threads;
    }

    const size_t req_ws = serval::StreamDecoder::required_workspace_bytes(cpp_cfg);
    const size_t req_scratch = serval::StreamDecoder::required_scratch_bytes(cpp_cfg);
    if (req_ws == 0u || req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const bool same_layout =
        (stream_config_equal(cpp_cfg, dec->cpp_cfg) && req_ws <= dec->ws.capacity());
    const bool stage_new_ws = !same_layout;
    const bool need_new_scratch = (req_scratch > dec->scratch.capacity());
    const bool need_new_pool = (dec->shared_pool == nullptr) && (eff_threads != dec->eff_threads);

    serval::Workspace new_ws;
    if (stage_new_ws && !new_ws.reserve(req_ws)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    serval::Workspace new_scratch;
    if (need_new_scratch && !new_scratch.reserve(req_scratch)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    CThreadPool* new_pool = nullptr;
    if (need_new_pool && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        new_pool = c_pool_create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            return pool_st;
        }
    }

    const serval::StreamRecoverCallback next_cb =
        (on_recover != nullptr)
            ? serval::StreamRecoverCallback{&stream_recover_trampoline, dec}
            : serval::StreamRecoverCallback{};

    if (stage_new_ws) {
        serval::StreamDecoder new_impl;
        const serval::Status st = new_impl.reset(cpp_cfg, new_ws, next_cb);
        if (st != serval::Status::Ok) {
            c_pool_destroy(new_pool);
            return to_c_status(st);
        }
        dec->impl = std::move(new_impl);
        dec->ws = std::move(new_ws);
    } else {
        dec->impl = serval::StreamDecoder{};
        dec->ws.reset();
        const serval::Status st = dec->impl.reset(cpp_cfg, dec->ws, next_cb);
        if (st != serval::Status::Ok) {
            c_pool_destroy(new_pool);
            return to_c_status(st);
        }
    }

    if (need_new_scratch) {
        dec->scratch = std::move(new_scratch);
    } else {
        dec->scratch.reset();
    }

    if (need_new_pool) {
        c_pool_destroy(dec->owned_pool);
        dec->owned_pool = new_pool;
    }

    dec->c_cfg = c_cfg;
    dec->cpp_cfg = cpp_cfg;
    dec->eff_threads = eff_threads;
    dec->repair_wire = dec->impl.repair_wire_bytes();
    dec->user_cb = on_recover;
    dec->user_ctx = (on_recover != nullptr) ? user_ctx : nullptr;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_set_recover_callback(
    serval_stream_decoder_t* dec,
    serval_stream_recover_fn on_recover,
    void* user_ctx) {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    dec->user_cb = on_recover;
    dec->user_ctx = (on_recover != nullptr) ? user_ctx : nullptr;
    dec->impl.set_recover_callback(dec->make_cpp_callback());
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_set_verify_wire_consistency(
    serval_stream_decoder_t* dec,
    uint8_t enable) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const bool flag = (enable != 0u);
    const serval::Status st = dec->impl.set_verify_wire_consistency(flag);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    dec->verify_wire_consistency = flag;
    dec->cpp_cfg.verify_wire_consistency = flag;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_stream_decoder_get_verify_wire_consistency(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr && dec->verify_wire_consistency) ? 1 : 0;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_source_packet(
    serval_stream_decoder_t* dec,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes) {
    if (dec == nullptr || dec->in_callback || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes != dec->cpp_cfg.packet_bytes || range_wraps(data, data_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    dec->scratch.reset();
    return to_c_status(dec->impl.add_source_packet(seq, data, dec->scratch, dec->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_packet(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdr,
    const uint8_t* repair_data,
    size_t repair_bytes) {
    if (dec == nullptr || dec->in_callback || hdr == nullptr || repair_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (repair_bytes != dec->repair_wire || range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(repair_data, repair_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_decoder_repair_header(*hdr);
    dec->scratch.reset();
    return to_c_status(dec->impl.add_repair_packet(
        cpp_hdr, repair_data, repair_bytes, dec->scratch, dec->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_batch(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdrs,
    const uint8_t* const* repair_ptrs,
    const size_t* repair_bytes_arr,
    uint32_t count) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (hdrs == nullptr || repair_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    size_t hdrs_bytes = 0u;
    size_t ptrs_bytes = 0u;
    size_t lens_bytes = 0u;
    if (check_array_extent(hdrs, count, sizeof(serval_stream_repair_header_t), hdrs_bytes) !=
            SERVAL_STATUS_OK ||
        check_array_extent(repair_ptrs, count, sizeof(const uint8_t*), ptrs_bytes) !=
            SERVAL_STATUS_OK ||
        check_array_extent(repair_bytes_arr, count, sizeof(size_t), lens_bytes) !=
            SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (repair_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (repair_bytes_arr != nullptr && repair_bytes_arr[i] != dec->repair_wire) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const uintptr_t base = reinterpret_cast<uintptr_t>(repair_ptrs[i]);
        if (dec->repair_wire > std::numeric_limits<uintptr_t>::max() - base) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    // Validate ALL repair headers upfront across 0..count-1 before mutating decoder state, then
    // ingest in bounded <= 256-entry (4 * kBatchChunkSize) chunks with ZERO hot-path allocations.
    for (uint32_t i = 0u; i < count; ++i) {
        const serval::RepairHeader cpp_h = to_cpp_decoder_repair_header(hdrs[i]);
        const serval::Status vs = dec->impl.validate_repair_batch_header(cpp_h, dec->repair_wire);
        if (vs != serval::Status::Ok) {
            return to_c_status(vs);
        }
    }
    const size_t raw_cap = (dec->hdrs_buf.capacity() < dec->lens_buf.capacity())
                               ? dec->hdrs_buf.capacity()
                               : dec->lens_buf.capacity();
    const uint32_t chunk_cap = static_cast<uint32_t>(raw_cap);
    if (chunk_cap == 0u) {
        return SERVAL_STATUS_INTERNAL_ERROR;
    }
    if (repair_bytes_arr == nullptr) {
        size_t* dst_lens = dec->lens_buf.data();
        const uint32_t fill_n = (count < chunk_cap) ? count : chunk_cap;
        for (uint32_t j = 0u; j < fill_n; ++j) {
            dst_lens[j] = dec->repair_wire;
        }
    }
    serval::RepairHeader* dst_hdrs = dec->hdrs_buf.data();
    for (uint32_t base_i = 0u; base_i < count; base_i += chunk_cap) {
        const uint32_t rem = count - base_i;
        const uint32_t take = (rem < chunk_cap) ? rem : chunk_cap;
        for (uint32_t j = 0u; j < take; ++j) {
            dst_hdrs[j] = to_cpp_decoder_repair_header(hdrs[base_i + j]);
        }
        const size_t* chunk_lens =
            (repair_bytes_arr != nullptr) ? (repair_bytes_arr + base_i) : dec->lens_buf.data();
        dec->scratch.reset();
        const serval::Status st = dec->impl.add_repair_batch(
            dst_hdrs, repair_ptrs + base_i, chunk_lens, take, dec->scratch, dec->parallel_for());
        if (st != serval::Status::Ok) {
            return to_c_status(st);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_batch_contiguous(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdrs,
    const uint8_t* repairs_data,
    size_t repairs_bytes,
    size_t row_stride,
    uint32_t count) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (hdrs == nullptr || repairs_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    size_t hdrs_bytes = 0u;
    if (check_array_extent(hdrs, count, sizeof(serval_stream_repair_header_t), hdrs_bytes) !=
        SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t wire = dec->repair_wire;
    const size_t stride = (row_stride == 0u) ? wire : row_stride;
    if (stride < wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(count - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, wire, required_bytes) ||
        repairs_bytes < required_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(repairs_data);
    if (required_bytes > std::numeric_limits<uintptr_t>::max() - base) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Validate ALL repair headers upfront across 0..count-1 before mutating decoder state, then
    // ingest in bounded <= 256-entry (4 * kBatchChunkSize) chunks with ZERO hot-path allocations.
    for (uint32_t i = 0u; i < count; ++i) {
        const serval::RepairHeader cpp_h = to_cpp_decoder_repair_header(hdrs[i]);
        const serval::Status vs = dec->impl.validate_repair_batch_header(cpp_h, wire);
        if (vs != serval::Status::Ok) {
            return to_c_status(vs);
        }
    }
    size_t raw_cap = dec->hdrs_buf.capacity();
    if (dec->ptrs_buf.capacity() < raw_cap) raw_cap = dec->ptrs_buf.capacity();
    if (dec->lens_buf.capacity() < raw_cap) raw_cap = dec->lens_buf.capacity();
    const uint32_t chunk_cap = static_cast<uint32_t>(raw_cap);
    if (chunk_cap == 0u) {
        return SERVAL_STATUS_INTERNAL_ERROR;
    }

    serval::RepairHeader* dst_hdrs = dec->hdrs_buf.data();
    const uint8_t** dst_ptrs = dec->ptrs_buf.data();
    size_t* dst_lens = dec->lens_buf.data();
    const uint32_t fill_n = (count < chunk_cap) ? count : chunk_cap;
    ScopedZeroArray<const uint8_t*> clear_ptrs(dst_ptrs, fill_n);
    for (uint32_t j = 0u; j < fill_n; ++j) {
        dst_lens[j] = wire;
    }
    for (uint32_t base_i = 0u; base_i < count; base_i += chunk_cap) {
        const uint32_t rem = count - base_i;
        const uint32_t take = (rem < chunk_cap) ? rem : chunk_cap;
        for (uint32_t j = 0u; j < take; ++j) {
            dst_hdrs[j] = to_cpp_decoder_repair_header(hdrs[base_i + j]);
            dst_ptrs[j] = repairs_data + static_cast<size_t>(base_i + j) * stride;
        }
        dec->scratch.reset();
        const serval::Status st = dec->impl.add_repair_batch(
            dst_hdrs, dst_ptrs, dst_lens, take, dec->scratch, dec->parallel_for());
        if (st != serval::Status::Ok) {
            return to_c_status(st);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_recovered_count(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.pending_recovered_count() : 0u;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_pop_recovered(
    serval_stream_decoder_t* dec,
    uint64_t* out_seq,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_written) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const size_t pkt_bytes = dec->cpp_cfg.packet_bytes;
    if (out_data != nullptr && out_cap < pkt_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[3];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 3u, out_seq, sizeof(uint64_t), true) ||
        !push_interval(ivs, n_ivs, 3u, out_data, pkt_bytes, true) ||
        !push_interval(ivs, n_ivs, 3u, out_written, sizeof(size_t), true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    uint64_t seq = 0u;
    if (!dec->impl.pop_recovered(&seq, out_data)) {
        if (out_written != nullptr) {
            *out_written = 0u;
        }
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    if (out_seq != nullptr) {
        *out_seq = seq;
    }
    if (out_written != nullptr) {
        *out_written = (out_data != nullptr) ? pkt_bytes : 0u;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_stream_decoder_has_source_packet(
    const serval_stream_decoder_t* dec,
    uint64_t seq) {
    return (dec != nullptr && dec->impl.has_source_packet(seq)) ? 1 : 0;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_copy_source_packet(
    const serval_stream_decoder_t* dec,
    uint64_t seq,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_written) {
    if (dec == nullptr || out_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const size_t pkt_bytes = dec->cpp_cfg.packet_bytes;
    if (out_cap < pkt_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[2];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 2u, out_data, pkt_bytes, true) ||
        !push_interval(ivs, n_ivs, 2u, out_written, sizeof(size_t), true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const serval::Status st = dec->impl.copy_source_packet(seq, out_data);
    if (st != serval::Status::Ok) {
        if (out_written != nullptr) {
            *out_written = 0u;
        }
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = pkt_bytes;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_packet_bytes(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->cpp_cfg.packet_bytes : 0u;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_repair_wire_bytes(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->repair_wire : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_window_size(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->cpp_cfg.window_size : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_active_equation_count(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.active_equation_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_unresolved_erasure_count(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.unresolved_erasure_count() : 0u;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_stats(
    const serval_stream_decoder_t* dec,
    serval_stream_decoder_stats_t* out_stats) {
    if (dec == nullptr || out_stats == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_stats, sizeof(*out_stats))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::StreamDecoderStats st = dec->impl.stats();
    out_stats->source_received = st.source_received;
    out_stats->repairs_received = st.repairs_received;
    out_stats->packets_recovered = st.packets_recovered;
    out_stats->stage1_chunk_cancellations = st.stage1_chunk_cancellations;
    out_stats->stage2_chunk_cancellations = st.stage2_chunk_cancellations;
    out_stats->stage3_deg1_peels = st.stage3_deg1_peels;
    out_stats->stage3_dense_cauchy_solves = st.stage3_dense_cauchy_solves;
    out_stats->stage3_staircase_pivots = st.stage3_staircase_pivots;
    out_stats->singular_holds = st.singular_holds;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_num_threads(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->eff_threads : 0u;
}


#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
uint32_t serval_c_test_stream_encoder_pool_workers(const serval_stream_encoder_t* enc) {
    const CThreadPool* p = (enc != nullptr) ? enc->active_pool() : nullptr;
    return (p != nullptr) ? c_pool_started_workers(p) : 0u;
}

uint32_t serval_c_test_stream_decoder_pool_workers(const serval_stream_decoder_t* dec) {
    const CThreadPool* p = (dec != nullptr) ? dec->active_pool() : nullptr;
    return (p != nullptr) ? c_pool_started_workers(p) : 0u;
}


int serval_c_test_stream_encoder_ptrs_cleared(const serval_stream_encoder_t* enc) {
    if (enc == nullptr) {
        return 1;
    }
    return buf_is_all_zero(enc->out_ptrs_buf.data(),
                           enc->out_ptrs_buf.capacity() * sizeof(uint8_t*))
               ? 1
               : 0;
}

int serval_c_test_stream_decoder_ptrs_cleared(const serval_stream_decoder_t* dec) {
    if (dec == nullptr) {
        return 1;
    }
    return (buf_is_all_zero(dec->ptrs_buf.data(),
                            dec->ptrs_buf.capacity() * sizeof(const uint8_t*)) &&
            (dec->user_cb != nullptr || dec->user_ctx == nullptr))
               ? 1
               : 0;
}

void serval_c_test_stream_decoder_callback_state(const serval_stream_decoder_t* dec,
                                                 serval_stream_recover_fn* out_cb,
                                                 void** out_ctx) {
    if (out_cb != nullptr) {
        *out_cb = (dec != nullptr) ? dec->user_cb : nullptr;
    }
    if (out_ctx != nullptr) {
        *out_ctx = (dec != nullptr) ? dec->user_ctx : nullptr;
    }
}

#endif

}  // extern "C"
