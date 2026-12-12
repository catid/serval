// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 2 (Causal Sliding-Window Streaming) real-UDP codec adapters:
//   - serval  (cheetah-rateless StreamEncoder / StreamDecoder, GF16 & GF32,
//              compact M2-Var StreamCompactFrame / legacy32 / transport-anchored M2-R)
//   - siamese (catid/siamese sliding-window GF(2^8), W <= 15,872 continuous,
//              native 1..3 B SerializeHeader_PacketNum varint, 2^22 seq horizon)
//   - ccat    (catid/CauchyCaterpillar sliding-window GF(2^8), W <= 192,
//              native LEB128 varint + packed RecoveryRow header, deterministic virtual clock)

#include "adapters/sim_codecs.hpp"

#include "cheetah_rateless/stream.hpp"
#include "cheetah_rateless/types.hpp"
#include "cheetah_rateless/workspace.hpp"

#if SERVAL_SIM_HAS_SIAMESE
#include "siamese.h"
extern "C" {
SiameseResult siamese_decoder_init_origin_original(SiameseDecoder decoder,
                                                   const SiameseOriginalPacket* packet,
                                                   unsigned initPhysStart);
SiameseResult siamese_decoder_init_origin_recovery(SiameseDecoder decoder,
                                                   const SiameseRecoveryPacket* packet,
                                                   unsigned initPhysStart);
SiameseResult siamese_decoder_unpad_origin(SiameseDecoder decoder,
                                           unsigned newElemOrigin,
                                           unsigned oldElemOrigin,
                                           unsigned isSource,
                                           unsigned recElemStart,
                                           unsigned recElemEnd,
                                           unsigned* didUnpadOut);
SiameseResult siamese_decoder_expire_before(SiameseDecoder decoder, unsigned minElem);
SiameseResult siamese_decoder_window_state(SiameseDecoder decoder,
                                           unsigned* columnStartOut,
                                           unsigned* nextExpectedElemOut,
                                           unsigned* countOut,
                                           unsigned* hasPendingRecOut,
                                           unsigned* tailElemEndOut);
SiameseResult siamese_decoder_can_admit_recovery(SiameseDecoder decoder,
                                                 unsigned elemStart,
                                                 unsigned elemEnd,
                                                 unsigned colStart,
                                                 unsigned* canAdmitOut);
SiameseResult siamese_decoder_retire_keep(SiameseDecoder decoder, unsigned keepColumns);
}
#endif

#if SERVAL_SIM_HAS_CCAT
#include "ccat.h"
extern "C" {
void ccat_sim_set_virtual_time_us(uint64_t now_us);
void ccat_sim_use_wall_clock(void);
}
#endif

#include <time.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

namespace serval_sim {

namespace {

// POSIX per-thread CPU clock (ns) for consistent CPU-time accounting across all Mode 2 codecs.
struct CpuClock {
    using time_point = uint64_t;
    static time_point now() noexcept {
        timespec ts{};
        if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
            return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
                   static_cast<uint64_t>(ts.tv_nsec);
        }
        return 0u;
    }
};

inline double elapsed_us(CpuClock::time_point t0, CpuClock::time_point t1) noexcept {
    return (t1 >= t0) ? (static_cast<double>(t1 - t0) / 1000.0) : 0.0;
}

// Captures CPU time from function entry (before clearing output) until exit (after swaps & diagnostics).
struct ScopedCpuTimer {
    CpuClock::time_point t0;
    double& out_us;
    explicit ScopedCpuTimer(double& target) noexcept : t0(CpuClock::now()), out_us(target) {}
    ~ScopedCpuTimer() noexcept { out_us = elapsed_us(t0, CpuClock::now()); }
};

inline void set_err(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
}

inline constexpr bool is_valid_mode2_codec(Mode2CodecId c) noexcept {
    switch (c) {
        case Mode2CodecId::Serval:
        case Mode2CodecId::Siamese:
        case Mode2CodecId::CCat:
            return true;
    }
    return false;
}

inline constexpr bool is_valid_mode2_framing(Mode2Framing f) noexcept {
    switch (f) {
        case Mode2Framing::Compact:
        case Mode2Framing::Short:
        case Mode2Framing::Legacy32:
        case Mode2Framing::Relative:
        case Mode2Framing::RelativeF2:
            return true;
    }
    return false;
}

inline constexpr bool is_valid_mode2_field(Mode2Field f) noexcept {
    switch (f) {
        case Mode2Field::GF16:
        case Mode2Field::GF32:
            return true;
    }
    return false;
}

inline void put_le32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline uint32_t get_le32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

inline void put_le64(uint8_t* dst, uint64_t v) noexcept {
    for (size_t i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

inline uint64_t get_le64(const uint8_t* src) noexcept {
    uint64_t v = 0u;
    for (size_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8u);
    }
    return v;
}

inline serval::StreamParityField to_serval_field(Mode2Field f) noexcept {
    return (f == Mode2Field::GF32) ? serval::StreamParityField::GF32
                                   : serval::StreamParityField::GF16;
}

inline serval::StreamConfig make_serval_stream_cfg(const Mode2Config& cfg) noexcept {
    serval::StreamConfig sc{};
    sc.window_size = cfg.window_packets;
    sc.packet_bytes = cfg.packet_bytes;
    sc.parity_field = to_serval_field(cfg.field);
    sc.key_seed = cfg.key_seed;
    sc.decoder_history_windows = 2u;
    return sc;
}

// ============================================================================
// 1. Serval Mode 2 Adapter (StreamEncoder / StreamDecoder)
// ============================================================================

class ServalMode2Encoder final : public IMode2Encoder {
public:
    explicit ServalMode2Encoder(const Mode2Config& cfg) : cfg_(cfg), scfg_(make_serval_stream_cfg(cfg)) {}

    CodecStatus init(std::string* err) {
        const size_t ws_need = serval::StreamEncoder::required_workspace_bytes(scfg_);
        const size_t scr_need = serval::StreamEncoder::required_scratch_bytes(scfg_);
        if (ws_need == 0u || scr_need == 0u) {
            set_err(err, "Serval StreamEncoder workspace/scratch sizing failed");
            return CodecStatus::InvalidArgument;
        }
        if (!ws_.ensure(ws_need + 4096u) || !scr_.ensure(scr_need + 4096u)) {
            set_err(err, "Serval StreamEncoder workspace allocation failed");
            return CodecStatus::InternalError;
        }
        ws_bytes_ = static_cast<uint64_t>(ws_.capacity()) + static_cast<uint64_t>(scr_.capacity());

        const serval::Status st = enc_.reset(scfg_, ws_);
        if (st != serval::Status::Ok) {
            set_err(err, std::string("StreamEncoder::reset failed: ") + serval::status_string(st));
            return CodecStatus::InternalError;
        }
        repair_buf_.resize(enc_.repair_wire_bytes());
        return CodecStatus::Ok;
    }

    size_t source_datagram_bytes(uint64_t seq) const noexcept override {
        size_t hdr_len = 0u;
        switch (cfg_.framing) {
            case Mode2Framing::Compact: {
                std::array<uint8_t, 16> tmp{};
                if (serval::StreamCompactFrame::serialize_source(
                        seq, serval::ByteSpan(tmp.data(), tmp.size()), hdr_len) != serval::Status::Ok) {
                    hdr_len = 9u;
                }
                break;
            }
            case Mode2Framing::Short: {
                const size_t sz = serval::StreamShortFrame::source_serialized_size(seq);
                hdr_len = (sz != 0u) ? sz : 9u;
                break;
            }
            case Mode2Framing::Legacy32:
                hdr_len = 9u;
                break;
            case Mode2Framing::Relative:
                hdr_len = (seq < (uint64_t{1u} << 32u)) ? 5u : 9u;
                break;
            case Mode2Framing::RelativeF2: {
                const size_t sz = serval::StreamRelativeFrame::source_serialized_size(seq);
                hdr_len = (sz != 0u) ? sz : serval::StreamRelativeFrame::kSourceBytes;
                break;
            }
            default:
                return 0u;
        }
        return hdr_len + static_cast<size_t>(cfg_.packet_bytes);
    }

    CodecStatus emit_source(uint64_t seq,
                            const uint8_t* payload,
                            size_t payload_bytes,
                            Mode2WirePacket& out,
                            std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        if (payload == nullptr || payload_bytes != cfg_.packet_bytes) {
            set_err(err, "ServalMode2Encoder::emit_source payload size mismatch");
            return CodecStatus::InvalidArgument;
        }
        std::array<uint8_t, 16> hdr_buf{};
        size_t hdr_len = 0u;
        switch (cfg_.framing) {
            case Mode2Framing::Compact: {
                const serval::Status fst = serval::StreamCompactFrame::serialize_source(
                    seq, serval::ByteSpan(hdr_buf.data(), hdr_buf.size()), hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamCompactFrame::serialize_source failed: ") +
                                     serval::status_string(fst));
                    return CodecStatus::InvalidArgument;
                }
                break;
            }
            case Mode2Framing::Short: {
                const serval::Status fst = serval::StreamShortFrame::serialize_source(
                    seq, serval::ByteSpan(hdr_buf.data(), hdr_buf.size()), hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamShortFrame::serialize_source failed: ") +
                                     serval::status_string(fst));
                    return CodecStatus::InvalidArgument;
                }
                break;
            }
            case Mode2Framing::Legacy32:
                hdr_buf[0] = 0x00u;
                put_le64(hdr_buf.data() + 1u, seq);
                hdr_len = 9u;
                break;
            case Mode2Framing::Relative:
                if (seq < (uint64_t{1u} << 32u)) {
                    hdr_buf[0] = 0x00u;
                    put_le32(hdr_buf.data() + 1u, static_cast<uint32_t>(seq));
                    hdr_len = 5u;
                } else {
                    hdr_buf[0] = 0x02u;
                    put_le64(hdr_buf.data() + 1u, seq);
                    hdr_len = 9u;
                }
                break;
            case Mode2Framing::RelativeF2: {
                const serval::Status fst = serval::StreamRelativeFrame::serialize_source(
                    seq, serval::ByteSpan(hdr_buf.data(), hdr_buf.size()), hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamRelativeFrame::serialize_source failed: ") +
                                     serval::status_string(fst));
                    return CodecStatus::InvalidArgument;
                }
                break;
            }
            default:
                set_err(err, "Unknown Mode2Framing");
                return CodecStatus::UnsupportedFraming;
        }
        if (cfg_.packet_bytes > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "Serval Mode 2 source datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        const serval::Status st = enc_.add_source_packet(seq, payload);
        if (st != serval::Status::Ok) {
            set_err(err, std::string("StreamEncoder::add_source_packet failed: ") + serval::status_string(st));
            return CodecStatus::InvalidArgument;
        }

        out.is_repair = false;
        out.source_seq = seq;
        out.repair_win_start = 0u;
        out.repair_win_end_excl = 0u;
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = cfg_.packet_bytes;
        out.datagram.resize(hdr_len + cfg_.packet_bytes);
        std::memcpy(out.datagram.data(), hdr_buf.data(), hdr_len);
        std::memcpy(out.datagram.data() + hdr_len, payload, cfg_.packet_bytes);
        out.encode_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    CodecStatus emit_repair(Mode2WirePacket& out, std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        scr_.reset();
        serval::RepairHeader rhdr{};
        const serval::Status st = enc_.emit_repair(
            serval::ByteSpan(repair_buf_.data(), repair_buf_.size()), rhdr, scr_);
        if (st == serval::Status::NeedMorePackets) {
            set_err(err, "StreamEncoder active window is empty");
            return CodecStatus::NeedMore;
        }
        if (st != serval::Status::Ok) {
            set_err(err, std::string("StreamEncoder::emit_repair failed: ") + serval::status_string(st));
            return CodecStatus::InternalError;
        }

        std::array<uint8_t, 36> hdr_buf{};
        size_t hdr_len = 0u;
        switch (cfg_.framing) {
            case Mode2Framing::Compact: {
                const serval::Status fst = serval::StreamCompactFrame::serialize_repair(
                    rhdr, serval::ByteSpan(hdr_buf.data(), hdr_buf.size()), hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamCompactFrame::serialize_repair failed: ") +
                                     serval::status_string(fst));
                    return CodecStatus::InternalError;
                }
                break;
            }
            case Mode2Framing::Short: {
                const serval::Status fst = serval::StreamShortFrame::serialize_repair(
                    rhdr, serval::ByteSpan(hdr_buf.data(), hdr_buf.size()), hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamShortFrame::serialize_repair failed: ") +
                                     serval::status_string(fst));
                    return CodecStatus::InternalError;
                }
                break;
            }
            case Mode2Framing::Legacy32: {
                hdr_buf[0] = 0x01u;
                const serval::Status fst = rhdr.serialize(
                    serval::ByteSpan(hdr_buf.data() + 1u, serval::RepairHeader::kEncodedBytes));
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("RepairHeader::serialize failed: ") +
                                     serval::status_string(fst));
                    return CodecStatus::InternalError;
                }
                hdr_len = 1u + serval::RepairHeader::kEncodedBytes;
                break;
            }
            case Mode2Framing::Relative: {
                hdr_buf[0] = 0x01u;
                size_t rel_len = 0u;
                const serval::Status fst = rhdr.serialize_relative(
                    serval::ByteSpan(hdr_buf.data() + 1u, hdr_buf.size() - 1u), rel_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("RepairHeader::serialize_relative failed: ") +
                                     serval::status_string(fst));
                    return CodecStatus::InternalError;
                }
                hdr_len = 1u + rel_len;
                break;
            }
            case Mode2Framing::RelativeF2: {
                const serval::Status fst = serval::StreamRelativeFrame::serialize_repair(
                    rhdr, serval::ByteSpan(hdr_buf.data(), hdr_buf.size()), hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamRelativeFrame::serialize_repair failed: ") +
                                     serval::status_string(fst));
                    return CodecStatus::InternalError;
                }
                break;
            }
            default:
                set_err(err, "Unknown Mode2Framing");
                return CodecStatus::UnsupportedFraming;
        }

        const size_t rep_wire = repair_buf_.size();
        if (rep_wire > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "Serval Mode 2 repair datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        out.is_repair = true;
        out.source_seq = 0u;
        out.repair_win_start = rhdr.win_start;
        out.repair_win_end_excl = rhdr.win_end_exclusive;
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = static_cast<uint32_t>(rep_wire);
        out.datagram.resize(hdr_len + rep_wire);
        std::memcpy(out.datagram.data(), hdr_buf.data(), hdr_len);
        std::memcpy(out.datagram.data() + hdr_len, repair_buf_.data(), rep_wire);
        out.encode_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    CodecStatus advance_window(uint64_t new_win_start, std::string* err) override {
        const serval::Status st = enc_.advance_window(new_win_start);
        if (st != serval::Status::Ok) {
            set_err(err, std::string("StreamEncoder::advance_window failed: ") + serval::status_string(st));
            return CodecStatus::InvalidArgument;
        }
        return CodecStatus::Ok;
    }

    bool supports_window_advance() const noexcept override { return true; }
    uint64_t workspace_bytes() const noexcept override { return ws_bytes_; }
    bool workspace_bytes_exact() const noexcept override { return true; }
    const Mode2Config& config() const noexcept override { return cfg_; }
    std::string variant_name() const override {
        return std::string(mode2_field_name(cfg_.field)) + "/" + mode2_framing_name(cfg_.framing);
    }

private:
    Mode2Config cfg_{};
    serval::StreamConfig scfg_{};
    serval::StreamEncoder enc_{};
    serval::Workspace ws_{};
    serval::Workspace scr_{};
    std::vector<uint8_t> repair_buf_;
    uint64_t ws_bytes_ = 0u;
};

class ServalMode2Decoder final : public IMode2Decoder {
public:
    explicit ServalMode2Decoder(const Mode2Config& cfg) : cfg_(cfg), scfg_(make_serval_stream_cfg(cfg)) {}

    CodecStatus init(std::string* err) {
        const size_t ws_need = serval::StreamDecoder::required_workspace_bytes(scfg_);
        const size_t scr_need = serval::StreamDecoder::required_scratch_bytes(scfg_);
        if (ws_need == 0u || scr_need == 0u) {
            set_err(err, "Serval StreamDecoder workspace/scratch sizing failed");
            return CodecStatus::InvalidArgument;
        }
        if (!ws_.ensure(ws_need + 4096u) || !scr_.ensure(scr_need + 4096u)) {
            set_err(err, "Serval StreamDecoder workspace allocation failed");
            return CodecStatus::InternalError;
        }
        ws_bytes_ = static_cast<uint64_t>(ws_.capacity()) + static_cast<uint64_t>(scr_.capacity());

        const serval::StreamRecoverCallback cb(&ServalMode2Decoder::on_recover_trampoline, this);
        const serval::Status st = dec_.reset(scfg_, ws_, cb);
        if (st != serval::Status::Ok) {
            set_err(err, std::string("StreamDecoder::reset failed: ") + serval::status_string(st));
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    CodecStatus feed_datagram(const uint8_t* datagram,
                              size_t datagram_bytes,
                              Mode2FeedResult& out,
                              const RelativeAnchor* relative_anchor,
                              std::string* err) override {
        ScopedCpuTimer cpu_timer(out.decode_cpu_us);
        out.status = CodecStatus::Ok;
        out.is_repair = false;
        out.duplicate = false;
        out.source_seq = 0u;
        out.source_payload.clear();
        out.repair_win_start = 0u;
        out.repair_win_end_excl = 0u;
        out.header_bytes = 0u;
        out.payload_wire_bytes = 0u;
        out.decode_cpu_us = 0.0;
        out.recovered.clear();
        pending_recovered_.clear();

        if (datagram == nullptr || datagram_bytes == 0u) {
            set_err(err, "Empty Mode 2 datagram");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }

        // Fail closed on entry to Mode2Framing::Relative / RelativeF2 BEFORE tag dispatch (#1040 P1-6, S7).
        if (cfg_.framing == Mode2Framing::Relative || cfg_.framing == Mode2Framing::RelativeF2) {
            const bool is_f2 = (cfg_.framing == Mode2Framing::RelativeF2);
            const uint64_t max_span = is_f2 ? serval::StreamRelativeFrame::kMaxSpan
                                            : serval::RepairHeader::kRelativeMaxSpan;
            if (relative_anchor == nullptr) {
                set_err(err, is_f2
                                 ? "Mode2Framing::RelativeF2 (F2) requires an explicit transport-authenticated "
                                   "RelativeAnchor [min_win_start, max_win_start] with span < 32,768; "
                                   "use --framing compact (M2-Var) or --framing short (M2-Short) on bare UDP"
                                 : "Mode2Framing::Relative (M2-R) requires an explicit transport-authenticated "
                                   "RelativeAnchor [min_win_start, max_win_start] with span < 262,144; "
                                   "use --framing compact (M2-Var) or --framing short (M2-Short) on bare UDP");
                out.status = CodecStatus::MissingRelativeAnchor;
                return out.status;
            }
            if (relative_anchor->max_win_start < relative_anchor->min_win_start) {
                set_err(err, "RelativeAnchor inverted interval (max_win_start < min_win_start)");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }
            if ((relative_anchor->max_win_start - relative_anchor->min_win_start) >= max_span) {
                set_err(err, is_f2
                                 ? "RelativeAnchor span >= 32,768 (exceeds F2 2^15 anti-aliasing bound)"
                                 : "RelativeAnchor span >= 262,144 (exceeds M2-R 2^18 anti-aliasing bound)");
                out.status = CodecStatus::MissingRelativeAnchor;
                return out.status;
            }
        }

        bool is_repair = false;
        uint64_t source_seq = 0u;
        serval::RepairHeader rhdr{};
        size_t hdr_len = 0u;

        switch (cfg_.framing) {
            case Mode2Framing::Compact: {
                serval::StreamCompactFrame frame{};
                const serval::Status fst = serval::StreamCompactFrame::deserialize(
                    serval::ConstByteSpan(datagram, datagram_bytes), frame, hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamCompactFrame::deserialize failed: ") +
                                     serval::status_string(fst));
                    out.status = CodecStatus::InvalidArgument;
                    return out.status;
                }
                if (frame.kind == serval::StreamCompactFrame::Kind::Source) {
                    is_repair = false;
                    source_seq = frame.source_seq;
                } else {
                    is_repair = true;
                    rhdr = frame.repair;
                }
                break;
            }
            case Mode2Framing::Short: {
                serval::StreamShortFrame frame{};
                const serval::Status fst = serval::StreamShortFrame::deserialize(
                    serval::ConstByteSpan(datagram, datagram_bytes), frame, hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamShortFrame::deserialize failed: ") +
                                     serval::status_string(fst));
                    out.status = CodecStatus::InvalidArgument;
                    return out.status;
                }
                if (frame.kind == serval::StreamShortFrame::Kind::Source) {
                    is_repair = false;
                    source_seq = frame.source_seq;
                } else {
                    is_repair = true;
                    rhdr = frame.repair;
                }
                break;
            }
            case Mode2Framing::Legacy32: {
                const uint8_t tag = datagram[0];
                if (tag == 0x00u) {
                    if (datagram_bytes < 9u) {
                        set_err(err, "Truncated Legacy32 source datagram");
                        out.status = CodecStatus::InvalidArgument;
                        return out.status;
                    }
                    is_repair = false;
                    source_seq = get_le64(datagram + 1u);
                    hdr_len = 9u;
                } else if (tag == 0x01u) {
                    if (datagram_bytes < 1u + serval::RepairHeader::kEncodedBytes) {
                        set_err(err, "Truncated Legacy32 repair datagram");
                        out.status = CodecStatus::InvalidArgument;
                        return out.status;
                    }
                    const serval::Status fst = serval::RepairHeader::deserialize(
                        serval::ConstByteSpan(datagram + 1u, serval::RepairHeader::kEncodedBytes), rhdr);
                    if (fst != serval::Status::Ok) {
                        set_err(err, std::string("RepairHeader::deserialize failed: ") +
                                         serval::status_string(fst));
                        out.status = CodecStatus::InvalidArgument;
                        return out.status;
                    }
                    is_repair = true;
                    hdr_len = 1u + serval::RepairHeader::kEncodedBytes;
                } else {
                    set_err(err, "Invalid Legacy32 Mode 2 tag");
                    out.status = CodecStatus::InvalidArgument;
                    return out.status;
                }
                break;
            }
            case Mode2Framing::Relative: {
                const uint8_t tag = datagram[0];
                if (tag == 0x00u) {
                    if (datagram_bytes < 5u) {
                        set_err(err, "Truncated Relative source(32) datagram");
                        out.status = CodecStatus::InvalidArgument;
                        return out.status;
                    }
                    is_repair = false;
                    source_seq = get_le32(datagram + 1u);
                    hdr_len = 5u;
                } else if (tag == 0x02u) {
                    if (datagram_bytes < 9u) {
                        set_err(err, "Truncated Relative source(64) datagram");
                        out.status = CodecStatus::InvalidArgument;
                        return out.status;
                    }
                    is_repair = false;
                    source_seq = get_le64(datagram + 1u);
                    hdr_len = 9u;
                } else if (tag == 0x01u) {
                    size_t rel_len = 0u;
                    const serval::Status fst = serval::RepairHeader::deserialize_relative(
                        serval::ConstByteSpan(datagram + 1u, datagram_bytes - 1u),
                        relative_anchor->min_win_start,
                        relative_anchor->max_win_start,
                        rhdr,
                        rel_len);
                    if (fst != serval::Status::Ok) {
                        set_err(err, std::string("RepairHeader::deserialize_relative failed: ") +
                                         serval::status_string(fst));
                        out.status = CodecStatus::InvalidArgument;
                        return out.status;
                    }
                    is_repair = true;
                    hdr_len = 1u + rel_len;
                } else {
                    set_err(err, "Invalid Relative Mode 2 tag");
                    out.status = CodecStatus::InvalidArgument;
                    return out.status;
                }
                break;
            }
            case Mode2Framing::RelativeF2: {
                serval::StreamRelativeFrame frame{};
                const serval::Status fst = serval::StreamRelativeFrame::deserialize(
                    serval::ConstByteSpan(datagram, datagram_bytes),
                    relative_anchor->min_win_start,
                    relative_anchor->max_win_start,
                    frame,
                    hdr_len);
                if (fst != serval::Status::Ok) {
                    set_err(err, std::string("StreamRelativeFrame::deserialize failed: ") +
                                     serval::status_string(fst));
                    out.status = CodecStatus::InvalidArgument;
                    return out.status;
                }
                if (frame.kind == serval::StreamRelativeFrame::Kind::Source) {
                    is_repair = false;
                    source_seq = frame.source_seq;
                } else {
                    is_repair = true;
                    rhdr = frame.repair;
                }
                break;
            }
            default:
                set_err(err, "Unknown Mode2Framing");
                out.status = CodecStatus::UnsupportedFraming;
                return out.status;
        }

        const uint8_t* const payload_ptr = datagram + hdr_len;
        const size_t payload_rem = datagram_bytes - hdr_len;
        out.is_repair = is_repair;
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = static_cast<uint32_t>(payload_rem);

        scr_.reset();
        if (!is_repair) {
            if (payload_rem != cfg_.packet_bytes) {
                set_err(err, "Serval Mode 2 source payload size mismatch");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }
            out.source_seq = source_seq;
            out.source_payload.assign(payload_ptr, payload_ptr + cfg_.packet_bytes);
            out.duplicate = dec_.has_source_packet(source_seq);

            const serval::Status ast = dec_.add_source_packet(
                source_seq, serval::ConstByteSpan(payload_ptr, payload_rem), scr_);
            if (ast != serval::Status::Ok) {
                set_err(err, std::string("StreamDecoder::add_source_packet failed: ") +
                                 serval::status_string(ast));
                out.status = CodecStatus::InternalError;
                return out.status;
            }
        } else {
            if (payload_rem != dec_.repair_wire_bytes()) {
                set_err(err, "Serval Mode 2 repair payload size mismatch");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }
            out.repair_win_start = rhdr.win_start;
            out.repair_win_end_excl = rhdr.win_end_exclusive;

            const serval::Status ast = dec_.add_repair_packet(
                rhdr, serval::ConstByteSpan(payload_ptr, payload_rem), scr_);
            if (ast != serval::Status::Ok) {
                set_err(err, std::string("StreamDecoder::add_repair_packet failed: ") +
                                 serval::status_string(ast));
                out.status = CodecStatus::InternalError;
                return out.status;
            }
        }

        out.recovered.swap(pending_recovered_);
        out.status = out.duplicate ? CodecStatus::DuplicatePacket : CodecStatus::Ok;
        return out.status;
    }

    Mode2DecoderMetrics metrics() const override {
        const auto s = dec_.stats();
        Mode2DecoderMetrics m{};
        m.codec_name = "serval";
        m.variant_name = std::string(mode2_field_name(cfg_.field)) + "/" + mode2_framing_name(cfg_.framing);
        m.source_received = s.source_received;
        m.repairs_received = s.repairs_received;
        m.packets_recovered = s.packets_recovered;
        m.stage3_dense_solves = s.stage3_dense_cauchy_solves;
        m.stage3_staircase_pivots = s.stage3_staircase_pivots;
        m.singular_holds = s.singular_holds;
        m.workspace_bytes = ws_bytes_;
        m.workspace_bytes_exact = true;
        return m;
    }

    uint64_t workspace_bytes() const noexcept override { return ws_bytes_; }
    bool workspace_bytes_exact() const noexcept override { return true; }
    const Mode2Config& config() const noexcept override { return cfg_; }

private:
    static void on_recover_trampoline(void* user_ctx,
                                      uint64_t seq,
                                      const uint8_t* data,
                                      size_t packet_bytes) noexcept {
        auto* self = static_cast<ServalMode2Decoder*>(user_ctx);
        Mode2RecoveredPacket pkt;
        pkt.seq = seq;
        pkt.payload.assign(data, data + packet_bytes);
        self->pending_recovered_.push_back(std::move(pkt));
    }

    Mode2Config cfg_{};
    serval::StreamConfig scfg_{};
    serval::StreamDecoder dec_{};
    serval::Workspace ws_{};
    serval::Workspace scr_{};
    uint64_t ws_bytes_ = 0u;
    std::vector<Mode2RecoveredPacket> pending_recovered_;
};

// ============================================================================
// 2. Siamese Mode 2 Adapter (Isolated Shared Library + Native Varint Framing)
// ============================================================================

#if SERVAL_SIM_HAS_SIAMESE

// Native Siamese lazy subwindow compaction threshold: kEncoderRemoveThreshold = 2 * 64 = 128.
// Continuous unmodified sliding windows up to 16,000 - 128 = 15,872 always have compaction headroom.
inline constexpr uint32_t kSiameseEncoderRemoveThreshold = 128u;
inline constexpr uint32_t kSiameseMaxContinuousWindow =
    SIAMESE_MAX_PACKETS - kSiameseEncoderRemoveThreshold;  // 15,872
inline constexpr uint32_t kSiameseMaxRecoveryFooterBytes = 8u;

inline uint32_t siamese_length_prefix_bytes(uint32_t pkt_bytes) noexcept {
    // Matches SiameseSerializers.h::SerializeHeader_PacketLength (1/2/3/4 B).
    if (pkt_bytes <= 0x7Fu) return 1u;
    if (pkt_bytes <= 0x3FFFu) return 2u;
    if (pkt_bytes <= 0x1FFFFFu) return 3u;
    return 4u;
}

// Exact native SiameseSerializers.h::SerializeHeader_PacketNum (1..3 B for 0..0x3FFFFF).
inline size_t siamese_encode_pnum_varint(uint32_t pnum, uint8_t out[3]) noexcept {
    if (pnum <= 0x7Fu) {
        out[0] = static_cast<uint8_t>(pnum);
        return 1u;
    }
    if (pnum <= 0x3FFFu) {
        out[0] = static_cast<uint8_t>(0x80u | (pnum >> 8u));
        out[1] = static_cast<uint8_t>(pnum & 0xFFu);
        return 2u;
    }
    out[0] = static_cast<uint8_t>(0xC0u | (pnum >> 16u));
    out[1] = static_cast<uint8_t>((pnum >> 8u) & 0xFFu);
    out[2] = static_cast<uint8_t>(pnum & 0xFFu);
    return 3u;
}

inline bool siamese_decode_pnum_varint(const uint8_t* src,
                                       size_t len,
                                       uint32_t& pnum_out,
                                       size_t& consumed_out) noexcept {
    if (src == nullptr || len < 1u) {
        return false;
    }
    const uint8_t b0 = src[0];
    if ((b0 & 0x80u) == 0u) {
        pnum_out = b0;
        consumed_out = 1u;
        return true;
    }
    if ((b0 & 0xC0u) == 0x80u) {
        if (len < 2u) return false;
        const uint32_t v = (static_cast<uint32_t>(b0 & 0x3Fu) << 8u) | static_cast<uint32_t>(src[1]);
        if (v <= 0x7Fu) return false;  // Reject non-canonical 2-byte encoding
        pnum_out = v;
        consumed_out = 2u;
        return true;
    }
    if (len < 3u) return false;
    const uint32_t v = (static_cast<uint32_t>(b0 & 0x3Fu) << 16u) |
                       (static_cast<uint32_t>(src[1]) << 8u) |
                       static_cast<uint32_t>(src[2]);
    if (v <= 0x3FFFu || v > SIAMESE_PACKET_NUM_MAX) {
        return false;  // Reject non-canonical or reserved > 22-bit values
    }
    pnum_out = v;
    consumed_out = 3u;
    return true;
}

// Mirrors SiameseSerializers.h::DeserializeFooter_RecoveryMetadata to report exact native
// repair coverage [ColumnStart, ColumnStart + SumCount) (#1040 P1-8).
struct SiameseFooterInfo {
    uint32_t column_start = 0u;
    uint32_t sum_count = 0u;
    uint32_t ldpc_count = 0u;
    uint32_t row = 0u;
};

inline size_t siamese_encode_length_prefix(uint32_t length, uint8_t out[4]) noexcept {
    if (length <= 0x7Fu) {
        out[0] = static_cast<uint8_t>(length);
        return 1u;
    }
    if (length <= 0x3FFFu) {
        out[0] = static_cast<uint8_t>(0x80u | (length >> 8u));
        out[1] = static_cast<uint8_t>(length & 0xFFu);
        return 2u;
    }
    if (length <= 0x1FFFFFu) {
        out[0] = static_cast<uint8_t>(0xC0u | (length >> 16u));
        out[1] = static_cast<uint8_t>((length >> 8u) & 0xFFu);
        out[2] = static_cast<uint8_t>(length & 0xFFu);
        return 3u;
    }
    out[0] = static_cast<uint8_t>(0xE0u | (length >> 24u));
    out[1] = static_cast<uint8_t>((length >> 16u) & 0xFFu);
    out[2] = static_cast<uint8_t>((length >> 8u) & 0xFFu);
    out[3] = static_cast<uint8_t>(length & 0xFFu);
    return 4u;
}

inline bool siamese_parse_footer_count(const uint8_t* buf, size_t& rem, uint32_t& val_out) noexcept {
    if (rem < 1u) return false;
    const uint8_t last = buf[--rem];
    if ((last & 0x80u) == 0u) {
        val_out = last;
        return true;
    }
    if (rem < 1u) return false;
    const uint8_t prev = buf[--rem];
    const uint32_t v = (static_cast<uint32_t>(last & 0x7Fu) << 8u) | static_cast<uint32_t>(prev);
    if (v <= 127u) return false;  // Reject non-minimal 2-byte count encoding (#1131 R3-1B-P1-4)
    val_out = v;
    return true;
}

inline bool siamese_parse_footer_pnum(const uint8_t* buf, size_t& rem, uint32_t& val_out) noexcept {
    if (rem < 1u) return false;
    const uint8_t b0 = buf[--rem];
    if ((b0 & 0x80u) == 0u) {
        val_out = b0;
        return true;
    }
    if (rem < 1u) return false;
    const uint8_t b1 = buf[--rem];
    if ((b0 & 0x40u) == 0u) {
        const uint32_t v = (static_cast<uint32_t>(b0 & 0x3Fu) << 8u) | static_cast<uint32_t>(b1);
        if (v <= 0x7Fu) return false;  // Reject non-minimal 2-byte pnum encoding
        val_out = v;
        return true;
    }
    if (rem < 1u) return false;
    const uint8_t b2 = buf[--rem];
    const uint32_t v = (static_cast<uint32_t>(b0 & 0x3Fu) << 16u) |
                       (static_cast<uint32_t>(b1) << 8u) |
                       static_cast<uint32_t>(b2);
    if (v <= 0x3FFFu || v > SIAMESE_PACKET_NUM_MAX) return false;  // Reject non-minimal or > 22-bit
    val_out = v;
    return true;
}

inline bool siamese_parse_recovery_footer(const uint8_t* data,
                                          size_t data_bytes,
                                          SiameseFooterInfo& info,
                                          size_t& footer_bytes_out) noexcept {
    info = {};
    footer_bytes_out = 0u;
    if (data == nullptr || data_bytes < 2u) return false;
    size_t rem = data_bytes;
    uint32_t sum_m1 = 0u;
    if (!siamese_parse_footer_count(data, rem, sum_m1)) return false;
    info.sum_count = sum_m1 + 1u;
    if (!siamese_parse_footer_pnum(data, rem, info.column_start)) return false;
    if (info.sum_count <= 1u) {
        info.ldpc_count = 1u;
        info.row = 0u;
        footer_bytes_out = data_bytes - rem;
        return true;
    }
    if (!siamese_parse_footer_count(data, rem, info.ldpc_count)) return false;
    if (info.sum_count < info.ldpc_count || rem < 1u) return false;
    info.row = data[--rem];
    footer_bytes_out = data_bytes - rem;
    return true;
}

bool ensure_siamese_init(std::string* err) {
    static std::once_flag once;
    static int init_rc = -1;
    std::call_once(once, []() {
        init_rc = siamese_init();
    });
    if (init_rc != 0) {
        set_err(err, "siamese_init() failed: rc=" + std::to_string(init_rc));
        return false;
    }
    return true;
}

class SiameseMode2Encoder final : public IMode2Encoder {
public:
    explicit SiameseMode2Encoder(const Mode2Config& cfg) : cfg_(cfg) {}
    ~SiameseMode2Encoder() override {
        if (enc_ != nullptr) {
            siamese_encoder_free(enc_);
            enc_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        if (!ensure_siamese_init(err)) {
            return CodecStatus::InternalError;
        }
        enc_ = siamese_encoder_create();
        if (enc_ == nullptr) {
            set_err(err, "siamese_encoder_create() failed");
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    size_t source_datagram_bytes(uint64_t seq) const noexcept override {
        const size_t vlen = (seq <= 0x7Fu) ? 1u : ((seq <= 0x3FFFu) ? 2u : 3u);
        return 1u + vlen + static_cast<size_t>(cfg_.packet_bytes);
    }

    CodecStatus emit_source(uint64_t seq,
                            const uint8_t* payload,
                            size_t payload_bytes,
                            Mode2WirePacket& out,
                            std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        if (payload == nullptr || payload_bytes != cfg_.packet_bytes) {
            set_err(err, "SiameseMode2Encoder::emit_source payload size mismatch");
            return CodecStatus::InvalidArgument;
        }
        if (seq != next_seq_) {
            set_err(err, "SiameseMode2Encoder requires monotonic seq starting at 0");
            return CodecStatus::InvalidArgument;
        }
        // Fail closed BEFORE mutating native Siamese state at 2^22 packet-number horizon (#1040 P0-4).
        if (seq >= SIAMESE_PACKET_NUM_COUNT) {
            set_err(err, "Siamese 22-bit PacketNum horizon reached (seq >= 4,194,304)");
            return CodecStatus::UnsupportedHorizon;
        }
        // Advance retirement boundary BEFORE adding when window is full.
        if (next_seq_ >= cfg_.window_packets) {
            const uint64_t target_start = (next_seq_ + 1u) - cfg_.window_packets;
            if (target_start > win_start_) {
                const SiameseResult rr = siamese_encoder_remove_before(
                    enc_, static_cast<unsigned>(target_start));
                if (rr != Siamese_Success) {
                    set_err(err, "siamese_encoder_remove_before failed: rc=" +
                                     std::to_string(static_cast<int>(rr)));
                    return CodecStatus::InternalError;
                }
                win_start_ = target_start;
            }
        }

        SiameseOriginalPacket orig{};
        orig.PacketNum = static_cast<unsigned>(seq);
        orig.Data = payload;
        orig.DataBytes = cfg_.packet_bytes;
        SiameseResult r = siamese_encoder_add(enc_, &orig);
        if (r == Siamese_MaxPacketsReached) {
            // Native Siamese only compacts retired subwindows during siamese_encode() once
            // FirstUnremovedElement >= kEncoderRemoveThreshold (128). On long source-only runs
            // (--repair-rate 0), compact once on demand without altering normal repair streams.
            SiameseRecoveryPacket compact_dummy{};
            const SiameseResult cr = siamese_encode(enc_, &compact_dummy);
            if (cr != Siamese_Success && cr != Siamese_NeedMoreData) {
                set_err(err, "Siamese window compaction failed: rc=" +
                                 std::to_string(static_cast<int>(cr)));
                return CodecStatus::InternalError;
            }
            r = siamese_encoder_add(enc_, &orig);
        }
        if (r != Siamese_Success) {
            set_err(err, "siamese_encoder_add failed: rc=" + std::to_string(static_cast<int>(r)));
            return CodecStatus::InternalError;
        }
        next_seq_++;

        // Steelman native Siamese compact framing: 1 B mux tag (0x00) + 1..3 B SerializeHeader_PacketNum.
        uint8_t varint_buf[3]{};
        const size_t vlen = siamese_encode_pnum_varint(static_cast<uint32_t>(orig.PacketNum), varint_buf);
        const size_t hdr_len = 1u + vlen;
        if (cfg_.packet_bytes > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "Siamese source datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        out.is_repair = false;
        out.source_seq = seq;
        out.repair_win_start = 0u;
        out.repair_win_end_excl = 0u;
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = cfg_.packet_bytes;
        out.datagram.resize(hdr_len + cfg_.packet_bytes);
        out.datagram[0] = 0x00u;
        std::memcpy(out.datagram.data() + 1u, varint_buf, vlen);
        std::memcpy(out.datagram.data() + hdr_len, payload, cfg_.packet_bytes);
        out.encode_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    CodecStatus emit_repair(Mode2WirePacket& out, std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        SiameseRecoveryPacket rec{};
        const SiameseResult r = siamese_encode(enc_, &rec);
        if (r == Siamese_NeedMoreData) {
            set_err(err, "siamese_encode: active window is empty");
            return CodecStatus::NeedMore;
        }
        if (r != Siamese_Success || rec.Data == nullptr || rec.DataBytes == 0u) {
            set_err(err, "siamese_encode failed: rc=" + std::to_string(static_cast<int>(r)));
            return CodecStatus::InternalError;
        }
        if (rec.DataBytes > kMaxUdpPayloadBytes - 1u) {
            set_err(err, "Siamese repair datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        SiameseFooterInfo finfo{};
        size_t footer_bytes = 0u;
        if (siamese_parse_recovery_footer(rec.Data, rec.DataBytes, finfo, footer_bytes)) {
            out.repair_win_start = finfo.column_start;
            out.repair_win_end_excl = static_cast<uint64_t>(finfo.column_start) + finfo.sum_count;
        } else {
            out.repair_win_start = win_start_;
            out.repair_win_end_excl = next_seq_;
        }

        // 1 B mux tag (0x01) + rec.Data[0..rec.DataBytes-1] (includes Siamese length prefix + footer).
        out.is_repair = true;
        out.source_seq = 0u;
        out.payload_wire_bytes = std::min<uint32_t>(cfg_.packet_bytes, rec.DataBytes);
        out.header_bytes = static_cast<uint32_t>((1u + rec.DataBytes) - out.payload_wire_bytes);
        out.datagram.resize(1u + rec.DataBytes);
        out.datagram[0] = 0x01u;
        std::memcpy(out.datagram.data() + 1u, rec.Data, rec.DataBytes);
        out.encode_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    CodecStatus advance_window(uint64_t new_win_start, std::string* err) override {
        const uint64_t clamped = std::min(new_win_start, next_seq_);
        if (clamped > win_start_) {
            const SiameseResult rr = siamese_encoder_remove_before(
                enc_, static_cast<unsigned>(clamped));
            if (rr != Siamese_Success) {
                set_err(err, "siamese_encoder_remove_before failed: rc=" +
                                 std::to_string(static_cast<int>(rr)));
                return CodecStatus::InternalError;
            }
            win_start_ = clamped;
        }
        return CodecStatus::Ok;
    }

    bool supports_window_advance() const noexcept override { return true; }
    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode2Config& config() const noexcept override { return cfg_; }
    std::string variant_name() const override { return "gf256/native"; }

private:
    Mode2Config cfg_{};
    SiameseEncoder enc_ = nullptr;
    uint64_t next_seq_ = 0u;
    uint64_t win_start_ = 0u;
};

class SiameseMode2Decoder final : public IMode2Decoder {
public:
    explicit SiameseMode2Decoder(const Mode2Config& cfg) : cfg_(cfg) {}
    ~SiameseMode2Decoder() override {
        if (dec_ != nullptr) {
            siamese_decoder_free(dec_);
            dec_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        if (!ensure_siamese_init(err)) {
            return CodecStatus::InternalError;
        }
        dec_ = siamese_decoder_create();
        if (dec_ == nullptr) {
            set_err(err, "siamese_decoder_create() failed");
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    CodecStatus feed_datagram(const uint8_t* datagram,
                              size_t datagram_bytes,
                              Mode2FeedResult& out,
                              const RelativeAnchor* /*relative_anchor*/,
                              std::string* err) override {
        ScopedCpuTimer cpu_timer(out.decode_cpu_us);
        out.status = CodecStatus::Ok;
        out.is_repair = false;
        out.duplicate = false;
        out.source_seq = 0u;
        out.source_payload.clear();
        out.repair_win_start = 0u;
        out.repair_win_end_excl = 0u;
        out.header_bytes = 0u;
        out.payload_wire_bytes = 0u;
        out.decode_cpu_us = 0.0;
        out.recovered.clear();

        if (datagram == nullptr || datagram_bytes < 2u) {
            set_err(err, "Empty/truncated Siamese datagram");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }

        static constexpr uint32_t kSiameseHalfRange = SIAMESE_PACKET_NUM_COUNT / 2u;  // 2^21
        static constexpr uint32_t kSiameseMaxReceiveSpan = 2u * SIAMESE_MAX_PACKETS;  // 32,000
        static constexpr uint32_t kSiameseCauchyThreshold = 64u;
        static constexpr uint32_t kSiameseCauchyMaxRows = 256u - kSiameseCauchyThreshold;  // 192
        static constexpr uint32_t kSiameseRowPeriod = 255u;
        const uint8_t tag = datagram[0];

        if (tag == 0x00u) {
            uint32_t pnum22 = 0u;
            size_t vlen = 0u;
            if (!siamese_decode_pnum_varint(datagram + 1u, datagram_bytes - 1u, pnum22, vlen)) {
                set_err(err, "Malformed/non-canonical Siamese PacketNum varint");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }
            const size_t hdr_len = 1u + vlen;
            if (datagram_bytes != hdr_len + cfg_.packet_bytes) {
                set_err(err, "Siamese source datagram size mismatch");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }

            // Lift wire columns into one monotonic 64-bit coordinate space relative to the
            // established receive base (#1173 R4-1B-P1-1, R4-1B-P1-5, P2-9).
            int64_t lifted_pnum = 0;
            if (!has_accepted_any_) {
                if (pnum22 >= kSiameseHalfRange) {
                    set_err(err, "Siamese fresh decoder cannot join at packet_num >= 2^21 (half-range wrap)");
                    out.status = CodecStatus::UnsupportedHorizon;
                    return out.status;
                }
                lifted_pnum = static_cast<int64_t>(pnum22);
            } else {
                sync_window_state_from_native();
                const int64_t eff_base = effective_base_lifted();
                if (!lift_wire_col(pnum22, eff_base, lifted_pnum)) {
                    set_err(err, "Siamese source packet_num lies at ambiguous 2^21 half-range");
                    out.status = CodecStatus::UnsupportedHorizon;
                    return out.status;
                }
                const int64_t lifted_src_end = lifted_pnum + 1;
                if (lifted_src_end > phys_base_lifted_ + static_cast<int64_t>(kSiameseMaxReceiveSpan)) {
                    set_err(err, "Siamese decoder receive-window span exceeded");
                    out.status = CodecStatus::UnsupportedHorizon;
                    return out.status;
                }
            }

            if (lifted_pnum < 0) {
                set_err(err, "Siamese source packet_num lifts before sequence 0");
                out.status = CodecStatus::UnsupportedHorizon;
                return out.status;
            }

            const uint8_t* payload_ptr = datagram + hdr_len;

            out.is_repair = false;
            out.source_seq = static_cast<uint64_t>(lifted_pnum);
            out.header_bytes = static_cast<uint32_t>(hdr_len);
            out.payload_wire_bytes = cfg_.packet_bytes;
            out.source_payload.assign(payload_ptr, payload_ptr + cfg_.packet_bytes);

            // Ignore expired stragglers so we never double-mark GotCount on an expired hole (#1227 R5-1B-P1-3).
            if (has_accepted_any_ && lifted_pnum < expired_before_lifted_) {
                out.duplicate = true;
                out.status = CodecStatus::DuplicatePacket;
                return out.status;
            }

            // Reordered start-of-stream sources arriving in [committed_floor, logical_origin)
            // unpad their tentative origin slot when Head-safe, or are retained in deferred_sources_
            // until the live head/frontier allows unpadding (#1227 R5-1B-P1-2, #1246 R6-1B-P1-2,
            // #1263 P2 trimmed tentative suffix).
            if (has_accepted_any_ && lifted_pnum < logical_origin_lifted_) {
                if (lifted_pnum < committed_floor_lifted()) {
                    out.duplicate = true;
                    out.status = CodecStatus::DuplicatePacket;
                    return out.status;
                }
                for (const auto& existing : deferred_sources_) {
                    if (existing.lifted_seq == lifted_pnum) {
                        out.duplicate = true;
                        out.status = CodecStatus::DuplicatePacket;
                        return out.status;
                    }
                }
                const unsigned new_elem = static_cast<unsigned>(lifted_pnum - phys_base_lifted_);
                const unsigned old_elem = static_cast<unsigned>(logical_origin_lifted_ - phys_base_lifted_);
                unsigned did_unpad = 0u;
                const SiameseResult ur = siamese_decoder_unpad_origin(
                    dec_, new_elem, old_elem, /*isSource=*/1u,
                    /*recElemStart=*/new_elem, /*recElemEnd=*/new_elem + 1u, &did_unpad);
                if (ur != Siamese_Success) {
                    set_err(err, "siamese_decoder_unpad_origin(source) failed: rc=" +
                                     std::to_string(static_cast<int>(ur)));
                    out.status = CodecStatus::InternalError;
                    return out.status;
                }
                if (did_unpad != 0u) {
                    logical_origin_lifted_ = lifted_pnum;
                    sync_window_state_from_native();
                } else {
                    // Temporarily blocked by live RecoveryPackets.Head: retain for later replay
                    // without losing the real source payload or double-counting source_received_.
                    source_received_++;
                    if (deferred_sources_.size() >= kMaxDeferredSources) {
                        deferred_sources_.pop_front();
                    }
                    DeferredSource ds;
                    ds.lifted_seq = lifted_pnum;
                    ds.pnum22 = pnum22;
                    ds.payload.assign(payload_ptr, payload_ptr + cfg_.packet_bytes);
                    deferred_sources_.push_back(std::move(ds));
                    max_seen_lifted_ = std::max(max_seen_lifted_, lifted_pnum);
                    out.status = CodecStatus::Ok;
                    return out.status;
                }
            }

            SiameseOriginalPacket orig{};
            orig.PacketNum = pnum22;
            orig.Data = payload_ptr;
            orig.DataBytes = cfg_.packet_bytes;
            // On source-first join, anchor start-of-stream losses <= W at phys=0 so dropped seq=0..pnum-1
            // remain recoverable; mid-stream joins align to (pnum22 & ~7u) (#1173 R4-1B-P1-1, #1227 R5-1B-P1-2).
            const uint32_t init_phys22 = (pnum22 <= cfg_.window_packets) ? 0u : (pnum22 & ~7u);
            const SiameseResult dr = (!has_accepted_any_)
                                         ? siamese_decoder_init_origin_original(dec_, &orig, init_phys22)
                                         : siamese_decoder_add_original(dec_, &orig);
            if (dr == Siamese_DuplicateData) {
                out.duplicate = true;
            } else if (dr == Siamese_Success) {
                source_received_++;
                if (!has_accepted_any_) {
                    has_accepted_any_ = true;
                    phys_base_lifted_ = static_cast<int64_t>(init_phys22);
                    logical_origin_lifted_ = static_cast<int64_t>(pnum22);
                    expired_before_lifted_ = phys_base_lifted_;
                    max_seen_lifted_ = lifted_pnum;
                    absorb_deferred_repair_watermarks();
                } else {
                    max_seen_lifted_ = std::max(max_seen_lifted_, lifted_pnum);
                }
                sync_window_state_from_native();
            } else if (dr == Siamese_InvalidInput) {
                set_err(err, "siamese_decoder_add_original rejected malformed input");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            } else if (dr != Siamese_NeedMoreData) {
                set_err(err, "siamese_decoder_add_original failed: rc=" + std::to_string(static_cast<int>(dr)));
                out.status = CodecStatus::InternalError;
                return out.status;
            }

            // Always drain newly recovered packets and flush any newly eligible deferred repairs.
            const CodecStatus dst = drain_and_flush_deferred(out.recovered, err);
            if (dst != CodecStatus::Ok) {
                out.status = dst;
                return dst;
            }

            // Expire encoder-retired unrecoverable bursts and retire old subwindows (#1227 R5-1B-P1-3).
            const CodecStatus rst = maybe_expire_and_retire(out.recovered, err);
            if (rst != CodecStatus::Ok) {
                out.status = rst;
                return rst;
            }

            out.status = out.duplicate ? CodecStatus::DuplicatePacket
                                       : ((dr == Siamese_NeedMoreData && out.recovered.empty())
                                              ? CodecStatus::NeedMore
                                              : CodecStatus::Ok);
            return out.status;
        }

        if (tag == 0x01u) {
            const size_t rec_bytes = datagram_bytes - 1u;
            const uint8_t* const rec_data = datagram + 1u;
            uint8_t expected_len_prefix[4]{};
            const size_t expected_len_prefix_bytes =
                siamese_encode_length_prefix(cfg_.packet_bytes, expected_len_prefix);
            const size_t expected_coded_bytes =
                expected_len_prefix_bytes + static_cast<size_t>(cfg_.packet_bytes);
            SiameseFooterInfo finfo{};
            size_t footer_bytes = 0u;

            // Strictly validate canonical footer widths, coding-mode Row/LDPC bounds, coded body
            // length, and singleton canonical length prefix BEFORE native ingestion so malformed
            // packets NEVER trip native Siamese's permanent EmergencyDisabled (#1131 R3-1B-P1-4).
            // Allows 22-bit modular wraparound (column_start + sum_count > 2^22) on decode (#1173 R4-1B-P1-5).
            bool valid_recovery =
                siamese_parse_recovery_footer(rec_data, rec_bytes, finfo, footer_bytes) &&
                finfo.sum_count >= 1u && finfo.sum_count <= SIAMESE_MAX_PACKETS &&
                finfo.column_start <= SIAMESE_PACKET_NUM_MAX &&
                rec_bytes > footer_bytes &&
                (rec_bytes - footer_bytes) == expected_coded_bytes;
            if (valid_recovery) {
                if (finfo.sum_count == 1u) {
                    // Singleton duplicate recovery: must carry exact canonical PacketLength == S.
                    valid_recovery = (finfo.ldpc_count == 1u && finfo.row == 0u &&
                                      std::memcmp(rec_data, expected_len_prefix, expected_len_prefix_bytes) == 0);
                } else if (finfo.sum_count <= kSiameseCauchyThreshold) {
                    // Short Cauchy / parity code: LDPCCount == SumCount, Row in [0..192] (0=parity, 1..192=Cauchy).
                    valid_recovery = (finfo.ldpc_count == finfo.sum_count &&
                                      finfo.row <= kSiameseCauchyMaxRows);
                } else {
                    // Full Siamese sum + LDPC code: 1 <= LDPCCount <= SumCount, Row in [0..254].
                    valid_recovery = (finfo.ldpc_count >= 1u &&
                                      finfo.ldpc_count <= finfo.sum_count &&
                                      finfo.row < kSiameseRowPeriod);
                }
            }
            if (!valid_recovery) {
                set_err(err, "Malformed Siamese recovery footer, coding-mode bounds, or length prefix");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }

            int64_t lifted_start = 0;
            int64_t lifted_rec_end = 0;
            if (!has_accepted_any_) {
                // Apply fresh half-range check to the last covered column on both source & recovery (P2-9).
                const uint64_t last_covered_col =
                    static_cast<uint64_t>(finfo.column_start) + static_cast<uint64_t>(finfo.sum_count - 1u);
                if (last_covered_col >= kSiameseHalfRange) {
                    set_err(err, "Siamese fresh decoder cannot join on recovery covering >= 2^21");
                    out.status = CodecStatus::UnsupportedHorizon;
                    return out.status;
                }
                lifted_start = static_cast<int64_t>(finfo.column_start);
                lifted_rec_end = lifted_start + static_cast<int64_t>(finfo.sum_count);
            } else {
                sync_window_state_from_native();
                const int64_t eff_base = effective_base_lifted();
                if (!lift_wire_col(finfo.column_start, eff_base, lifted_start)) {
                    set_err(err, "Siamese recovery column_start lies at ambiguous 2^21 half-range");
                    out.status = CodecStatus::UnsupportedHorizon;
                    return out.status;
                }
                lifted_rec_end = lifted_start + static_cast<int64_t>(finfo.sum_count);
                if (lifted_rec_end > phys_base_lifted_ + static_cast<int64_t>(kSiameseMaxReceiveSpan)) {
                    set_err(err, "Siamese recovery span exceeds decoder receive window");
                    out.status = CodecStatus::UnsupportedHorizon;
                    return out.status;
                }
            }

            if (lifted_start < 0 || lifted_rec_end < 0) {
                set_err(err, "Siamese recovery window lifts before sequence 0");
                out.status = CodecStatus::UnsupportedHorizon;
                return out.status;
            }

            out.repair_win_start = static_cast<uint64_t>(lifted_start);
            out.repair_win_end_excl = static_cast<uint64_t>(lifted_rec_end);
            out.is_repair = true;
            out.payload_wire_bytes = cfg_.packet_bytes;
            out.header_bytes = static_cast<uint32_t>(datagram_bytes - out.payload_wire_bytes);

            // Track encoder progression across repairs for safe burst-hole expiry (#1227 R5-1B-P1-3).
            if (has_accepted_any_) {
                record_repair_watermark(lifted_start, lifted_rec_end);
            }

            // Ignore repairs covering already-expired holes (#1227 R5-1B-P1-3).
            if (has_accepted_any_) {
                if (lifted_rec_end <= expired_before_lifted_) {
                    out.duplicate = true;
                    out.status = CodecStatus::DuplicatePacket;
                    return out.status;
                }
                if (finfo.sum_count > 1u && lifted_start < expired_before_lifted_) {
                    repairs_received_++;
                    const CodecStatus rst = maybe_expire_and_retire(out.recovered, err);
                    if (rst != CodecStatus::Ok) {
                        out.status = rst;
                        return rst;
                    }
                    out.status = out.recovered.empty() ? CodecStatus::NeedMore : CodecStatus::Ok;
                    return out.status;
                }
            }

            const int64_t lifted_ldpc_start = lifted_rec_end - static_cast<int64_t>(finfo.ldpc_count);

            // Unpad tentative start-of-stream origin slots when a full-coverage repair
            // (sum_count == 1 or ldpc_count == sum_count) safely covers [committed_floor, logical_origin);
            // otherwise retain tentative-pre-origin repairs for replay
            // (#1227 R5-1B-P1-2, #1244/#1246 R6-1B-P1-1, R6-1B-P1-2, R6-1B-P1-5, #1263 P2).
            if (has_accepted_any_ && lifted_start < logical_origin_lifted_) {
                const int64_t floor = committed_floor_lifted();
                if (lifted_start < floor) {
                    if (lifted_rec_end <= logical_origin_lifted_) {
                        out.duplicate = true;
                        out.status = CodecStatus::DuplicatePacket;
                        return out.status;
                    }
                    if (finfo.sum_count > 1u) {
                        repairs_received_++;
                        const CodecStatus rst = maybe_expire_and_retire(out.recovered, err);
                        if (rst != CodecStatus::Ok) {
                            out.status = rst;
                            return rst;
                        }
                        out.status = out.recovered.empty() ? CodecStatus::NeedMore : CodecStatus::Ok;
                        return out.status;
                    }
                }
                bool unpadded = false;
                if (lifted_start >= floor &&
                    (finfo.sum_count == 1u || finfo.ldpc_count == finfo.sum_count)) {
                    const unsigned new_elem = static_cast<unsigned>(lifted_start - phys_base_lifted_);
                    const unsigned old_elem = static_cast<unsigned>(logical_origin_lifted_ - phys_base_lifted_);
                    const unsigned rec_elem_start = static_cast<unsigned>(lifted_ldpc_start - phys_base_lifted_);
                    const unsigned rec_elem_end = static_cast<unsigned>(lifted_rec_end - phys_base_lifted_);
                    unsigned did_unpad = 0u;
                    const SiameseResult ur = siamese_decoder_unpad_origin(
                        dec_, new_elem, old_elem, (finfo.sum_count == 1u) ? 1u : 0u,
                        rec_elem_start, rec_elem_end, &did_unpad);
                    if (ur != Siamese_Success) {
                        set_err(err, "siamese_decoder_unpad_origin(repair) failed: rc=" +
                                         std::to_string(static_cast<int>(ur)));
                        out.status = CodecStatus::InternalError;
                        return out.status;
                    }
                    if (did_unpad != 0u) {
                        logical_origin_lifted_ = lifted_start;
                        sync_window_state_from_native();
                        unpadded = true;
                    }
                }
                if (!unpadded) {
                    return queue_deferred_repair_and_maintain(
                        lifted_start, lifted_ldpc_start, lifted_rec_end, finfo.column_start,
                        finfo.sum_count, finfo.ldpc_count, rec_data, rec_bytes, out, err);
                }
            }

            // Unified prospective-head admission check (#1173 R4-1B-P1-3, #1224 R5-1B-P1-1):
            // guarantees no missing column precedes RecoveryPackets.Head->ElementStart under
            // monotonic-start/end RecoveryPacketList::Insert ordering while admitting all safe
            // overlapping, equal-end (wide-before-narrow), and adjacent equations immediately.
            // Note: native Siamese's BackSubstitution requires solving the frontier packet first
            // (!iterateNextExpected -> EmergencyDisabled), so strictly contained rows whose ElementEnd
            // precedes a pending Head stay deferred until the frontier advances; monotonic sliding-
            // window SiameseMode2Encoder never emits shrinking ElementEnd.
            if (!can_admit_lifted_recovery(lifted_ldpc_start, lifted_rec_end, finfo.column_start,
                                           finfo.sum_count, finfo.ldpc_count)) {
                return queue_deferred_repair_and_maintain(
                    lifted_start, lifted_ldpc_start, lifted_rec_end, finfo.column_start,
                    finfo.sum_count, finfo.ldpc_count, rec_data, rec_bytes, out, err);
            }

            SiameseRecoveryPacket rec{};
            rec.Data = rec_data;
            rec.DataBytes = static_cast<unsigned>(rec_bytes);
            // Apply the identical startup-origin rule (col_start <= W -> phys_base = 0) on
            // repair-first joins so delayed startup packets remain recoverable (#1246 R6-1B-P1-4).
            const uint32_t init_phys22 =
                (finfo.column_start <= cfg_.window_packets) ? 0u : (finfo.column_start & ~7u);
            const SiameseResult dr = (!has_accepted_any_)
                                         ? siamese_decoder_init_origin_recovery(dec_, &rec, init_phys22)
                                         : siamese_decoder_add_recovery(dec_, &rec);
            if (dr == Siamese_DuplicateData) {
                out.duplicate = true;
            } else if (dr == Siamese_Success) {
                repairs_received_++;
                if (!has_accepted_any_) {
                    has_accepted_any_ = true;
                    phys_base_lifted_ = static_cast<int64_t>(init_phys22);
                    logical_origin_lifted_ = static_cast<int64_t>(finfo.column_start);
                    expired_before_lifted_ = phys_base_lifted_;
                    max_seen_lifted_ = lifted_rec_end - 1;
                    max_repair_col_start_lifted_ = lifted_start;
                    has_seen_repair_col_start_ = true;
                    absorb_deferred_repair_watermarks();
                }
                if (finfo.sum_count > 1u) {
                    active_repair_starts_.insert(lifted_start);
                }
                sync_window_state_from_native();
            } else if (dr == Siamese_InvalidInput) {
                set_err(err, "siamese_decoder_add_recovery rejected malformed input");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            } else if (dr != Siamese_NeedMoreData) {
                set_err(err, "siamese_decoder_add_recovery failed: rc=" + std::to_string(static_cast<int>(dr)));
                out.status = CodecStatus::InternalError;
                return out.status;
            }

            const CodecStatus dst = drain_and_flush_deferred(out.recovered, err);
            if (dst != CodecStatus::Ok) {
                out.status = dst;
                return dst;
            }

            // Expire encoder-retired unrecoverable bursts and retire old subwindows (#1227 R5-1B-P1-3).
            const CodecStatus rst = maybe_expire_and_retire(out.recovered, err);
            if (rst != CodecStatus::Ok) {
                out.status = rst;
                return rst;
            }

            out.status = out.duplicate ? CodecStatus::DuplicatePacket
                                       : ((dr == Siamese_NeedMoreData && out.recovered.empty())
                                              ? CodecStatus::NeedMore
                                              : CodecStatus::Ok);
            return out.status;
        }

        set_err(err, "Invalid Siamese wire tag");
        out.status = CodecStatus::InvalidArgument;
        return out.status;
    }

    Mode2DecoderMetrics metrics() const override {
        Mode2DecoderMetrics m{};
        m.codec_name = "siamese";
        m.variant_name = "gf256/native";
        m.source_received = source_received_;
        m.repairs_received = repairs_received_;
        m.packets_recovered = packets_recovered_;
        m.workspace_bytes = 0u;
        m.workspace_bytes_exact = false;
        return m;
    }

    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode2Config& config() const noexcept override { return cfg_; }

private:
    static constexpr uint32_t kSiameseHalfRangeConst = SIAMESE_PACKET_NUM_COUNT / 2u;  // 2^21
    static constexpr uint32_t kSiameseMaxReceiveSpanConst = 2u * SIAMESE_MAX_PACKETS;  // 32,000

    struct DeferredSource {
        int64_t lifted_seq = 0;
        uint32_t pnum22 = 0u;
        std::vector<uint8_t> payload;
    };
    static constexpr size_t kMaxDeferredSources = 1024u;

    struct DeferredRepair {
        int64_t lifted_start = 0;
        int64_t lifted_ldpc_start = 0;
        int64_t lifted_rec_end = 0;
        uint32_t col_start22 = 0u;
        uint32_t sum_count = 0u;
        uint32_t ldpc_count = 0u;
        std::vector<uint8_t> raw;
    };
    static constexpr size_t kMaxDeferredRepairs = 1024u;

    int64_t committed_floor_lifted() const noexcept {
        return std::max(phys_base_lifted_, expired_before_lifted_);
    }

    void record_repair_watermark(int64_t lifted_start, int64_t lifted_rec_end) noexcept {
        if (lifted_rec_end - 1 > max_seen_lifted_) {
            max_seen_lifted_ = lifted_rec_end - 1;
        }
        if (lifted_start >= committed_floor_lifted()) {
            if (!has_seen_repair_col_start_ || lifted_start > max_repair_col_start_lifted_) {
                max_repair_col_start_lifted_ = lifted_start;
                has_seen_repair_col_start_ = true;
            }
        }
    }

    void absorb_deferred_repair_watermarks() noexcept {
        // Only absorb watermarks from rows inside the established 32,000-column receive span and
        // at or above the committed floor so pre-init out-of-span rows cannot poison expiry before
        // independent progress brings them into range (#1263 R7-1B-P1-2, #1278 R9-1B-P1-1).
        const int64_t floor = committed_floor_lifted();
        const int64_t span_limit = phys_base_lifted_ + static_cast<int64_t>(kSiameseMaxReceiveSpanConst);
        for (const auto& d : deferred_repairs_) {
            if (d.lifted_rec_end > span_limit || d.lifted_start < floor) {
                continue;
            }
            record_repair_watermark(d.lifted_start, d.lifted_rec_end);
        }
    }

    CodecStatus queue_deferred_repair_and_maintain(int64_t lifted_start,
                                                   int64_t lifted_ldpc_start,
                                                   int64_t lifted_rec_end,
                                                   uint32_t col_start22,
                                                   uint32_t sum_count,
                                                   uint32_t ldpc_count,
                                                   const uint8_t* rec_data,
                                                   size_t rec_bytes,
                                                   Mode2FeedResult& out,
                                                   std::string* err) {
        // Deduplicate identical deferred raw datagrams before counting or evicting (#1173 R4-1B-P1-4).
        for (const auto& existing : deferred_repairs_) {
            if (existing.raw.size() == rec_bytes &&
                std::memcmp(existing.raw.data(), rec_data, rec_bytes) == 0) {
                out.duplicate = true;
                out.status = CodecStatus::DuplicatePacket;
                return out.status;
            }
        }
        repairs_received_++;
        if (deferred_repairs_.size() >= kMaxDeferredRepairs) {
            deferred_repairs_.pop_front();
        }
        DeferredRepair dr_entry;
        dr_entry.lifted_start = lifted_start;
        dr_entry.lifted_ldpc_start = lifted_ldpc_start;
        dr_entry.lifted_rec_end = lifted_rec_end;
        dr_entry.col_start22 = col_start22;
        dr_entry.sum_count = sum_count;
        dr_entry.ldpc_count = ldpc_count;
        dr_entry.raw.assign(rec_data, rec_data + rec_bytes);
        deferred_repairs_.push_back(std::move(dr_entry));

        // Deferred repairs can advance max_seen_lifted_ / max_repair_col_start_lifted_ enough to
        // expire an unrecoverable hole and unlock queued repairs immediately (#1246 R6-1B-P1-5).
        if (has_accepted_any_) {
            const CodecStatus rst = maybe_expire_and_retire(out.recovered, err);
            if (rst != CodecStatus::Ok) {
                out.status = rst;
                return rst;
            }
        }
        out.status = out.recovered.empty() ? CodecStatus::NeedMore : CodecStatus::Ok;
        return out.status;
    }

    int64_t effective_base_lifted() const noexcept {
        return std::max(phys_base_lifted_, logical_origin_lifted_);
    }

    static bool lift_wire_col(uint32_t col22, int64_t ref_lifted, int64_t& lifted_out) noexcept {
        constexpr int64_t kPeriod = static_cast<int64_t>(SIAMESE_PACKET_NUM_COUNT);
        int64_t rem = ref_lifted % kPeriod;
        if (rem < 0) {
            rem += kPeriod;
        }
        const uint32_t ref22 = static_cast<uint32_t>(rem);
        const uint32_t fwd = (col22 - ref22) & SIAMESE_PACKET_NUM_MAX;
        if (fwd == kSiameseHalfRangeConst) {
            return false;  // Exact 2^21 half-range is ambiguous
        }
        if (fwd < kSiameseHalfRangeConst) {
            lifted_out = ref_lifted + static_cast<int64_t>(fwd);
        } else {
            lifted_out = ref_lifted - static_cast<int64_t>(SIAMESE_PACKET_NUM_COUNT - fwd);
        }
        return true;
    }

    bool can_admit_lifted_recovery(int64_t lifted_ldpc_start,
                                   int64_t lifted_rec_end,
                                   uint32_t col_start22,
                                   uint32_t sum_count,
                                   uint32_t ldpc_count) const noexcept {
        if (sum_count <= 1u) {
            return true;
        }
        if (!has_accepted_any_) {
            return (ldpc_count == sum_count);
        }
        if (lifted_rec_end <= contiguous_next_lifted_) {
            return true;  // Already completely received; native skips without mutating Head
        }
        if (lifted_ldpc_start < phys_base_lifted_) {
            return true;  // Clipped LDPC; native skips without inserting into RecoveryPackets
        }
        const unsigned elem_start = static_cast<unsigned>(lifted_ldpc_start - phys_base_lifted_);
        const unsigned elem_end = static_cast<unsigned>(lifted_rec_end - phys_base_lifted_);
        unsigned can_admit = 0u;
        const SiameseResult rc =
            siamese_decoder_can_admit_recovery(dec_, elem_start, elem_end, col_start22, &can_admit);
        return (rc == Siamese_Success && can_admit != 0u);
    }

    void sync_window_state_from_native() noexcept {
        unsigned col_start = 0u;
        unsigned next_exp_elem = 0u;
        unsigned count = 0u;
        unsigned has_pending = 0u;
        unsigned tail_elem_end = 0u;
        if (siamese_decoder_window_state(dec_, &col_start, &next_exp_elem, &count, &has_pending,
                                         &tail_elem_end) == Siamese_Success) {
            if (has_accepted_any_) {
                const uint32_t cur_base22 = static_cast<uint32_t>(
                    static_cast<uint64_t>(phys_base_lifted_) & SIAMESE_PACKET_NUM_MAX);
                const uint32_t adv = (col_start - cur_base22) & SIAMESE_PACKET_NUM_MAX;
                if (adv < kSiameseHalfRangeConst) {
                    phys_base_lifted_ += static_cast<int64_t>(adv);
                }
                contiguous_next_lifted_ = phys_base_lifted_ + static_cast<int64_t>(next_exp_elem);
            }
            native_has_pending_recoveries_ = (has_pending != 0u);
            if (!native_has_pending_recoveries_) {
                active_repair_starts_.clear();
            } else if (!active_repair_starts_.empty()) {
                active_repair_starts_.erase(
                    active_repair_starts_.begin(),
                    active_repair_starts_.upper_bound(contiguous_next_lifted_));
            }
        }
    }

    CodecStatus maybe_expire_and_retire(std::vector<Mode2RecoveredPacket>& recovered, std::string* err) {
        if (!has_accepted_any_) {
            return CodecStatus::Ok;
        }
        // Advance expiry in steps so a single jump past a solvable deferred or admitted block
        // unlocks and decodes it before continuing past genuinely unrecoverable holes, and
        // re-check newly in-span deferred watermarks after physical retirement completes
        // (#1227 R5-1B-P1-3, #1263 R7-1B-P1-1/2, #1268 R8-1B-P1-1/2).
        const int64_t grace = static_cast<int64_t>(std::max<uint32_t>(2u * cfg_.window_packets, 128u));
        while (true) {
            const int64_t prev_phys = phys_base_lifted_;
            absorb_deferred_repair_watermarks();
            int64_t expire_to = max_seen_lifted_ - static_cast<int64_t>(SIAMESE_MAX_PACKETS);
            if (has_seen_repair_col_start_) {
                const int64_t soft_floor = std::min(max_seen_lifted_ - grace, max_repair_col_start_lifted_);
                expire_to = std::max(expire_to, soft_floor);
            }
            const int64_t max_expire = phys_base_lifted_ + static_cast<int64_t>(kSiameseMaxReceiveSpanConst) - 1;
            const int64_t target_expire = std::min(expire_to, max_expire);
            if (target_expire > contiguous_next_lifted_ && target_expire > phys_base_lifted_) {
                int64_t step_expire = target_expire;
                const int64_t span_limit = phys_base_lifted_ + static_cast<int64_t>(kSiameseMaxReceiveSpanConst);
                for (const auto& d : deferred_repairs_) {
                    if (d.lifted_rec_end > span_limit) {
                        continue;
                    }
                    if (d.lifted_start > contiguous_next_lifted_ && d.lifted_start < step_expire) {
                        step_expire = d.lifted_start;
                    }
                }
                const auto active_it = active_repair_starts_.upper_bound(contiguous_next_lifted_);
                if (active_it != active_repair_starts_.end() && *active_it < step_expire) {
                    step_expire = *active_it;
                }
                const int64_t prev_contiguous = contiguous_next_lifted_;
                const unsigned min_elem = static_cast<unsigned>(step_expire - phys_base_lifted_);
                const SiameseResult er = siamese_decoder_expire_before(dec_, min_elem);
                if (er != Siamese_Success) {
                    set_err(err, "siamese_decoder_expire_before failed: rc=" + std::to_string(static_cast<int>(er)));
                    return CodecStatus::InternalError;
                }
                expired_before_lifted_ = std::max(expired_before_lifted_, step_expire);
                sync_window_state_from_native();
                const CodecStatus fst = drain_and_flush_deferred(recovered, err);
                if (fst != CodecStatus::Ok) {
                    return fst;
                }
                if (step_expire < target_expire && contiguous_next_lifted_ > prev_contiguous) {
                    continue;
                }
            }

            const CodecStatus rst = retire_history(err);
            if (rst != CodecStatus::Ok) {
                return rst;
            }
            if (phys_base_lifted_ <= prev_phys) {
                break;
            }
            absorb_deferred_repair_watermarks();
            const CodecStatus fst = drain_and_flush_deferred(recovered, err);
            if (fst != CodecStatus::Ok) {
                return fst;
            }
        }
        return CodecStatus::Ok;
    }

    CodecStatus retire_history(std::string* err) {
        if (!has_accepted_any_) {
            return CodecStatus::Ok;
        }
        // After committed expiry, retain only the live post-expiry suffix (capped at 16,000) so
        // expired subwindows physically retire instead of pinning phys_base_lifted_ at the 32,000
        // receive-span boundary (#1246 R6-1B-P1-6).
        unsigned keep_columns = SIAMESE_MAX_PACKETS;
        if (expired_before_lifted_ > phys_base_lifted_ && contiguous_next_lifted_ >= expired_before_lifted_) {
            const int64_t live_after_expiry = contiguous_next_lifted_ - expired_before_lifted_;
            keep_columns = static_cast<unsigned>(
                std::max<int64_t>(1, std::min<int64_t>(static_cast<int64_t>(SIAMESE_MAX_PACKETS), live_after_expiry)));
        }
        const SiameseResult rr = siamese_decoder_retire_keep(dec_, keep_columns);
        if (rr != Siamese_Success) {
            set_err(err, "siamese_decoder_retire_keep failed: rc=" + std::to_string(static_cast<int>(rr)));
            return CodecStatus::InternalError;
        }
        sync_window_state_from_native();
        const int64_t floor = committed_floor_lifted();
        if (!deferred_sources_.empty()) {
            deferred_sources_.erase(
                std::remove_if(deferred_sources_.begin(), deferred_sources_.end(),
                               [&](const DeferredSource& s) {
                                   return s.lifted_seq < floor;
                               }),
                deferred_sources_.end());
        }
        return CodecStatus::Ok;
    }

    CodecStatus drain_and_flush_deferred(std::vector<Mode2RecoveredPacket>& recovered, std::string* err) {
        CodecStatus st = drain_recovered(recovered, err);
        if (st != CodecStatus::Ok) {
            return st;
        }
        sync_window_state_from_native();

        if (!has_accepted_any_) {
            return CodecStatus::Ok;
        }
        while (!deferred_sources_.empty() || !deferred_repairs_.empty()) {
            bool made_progress = false;
            const int64_t floor = committed_floor_lifted();

            // Prune only against committed expiry/physical retirement or genuinely covered
            // post-origin ranges, preserving surviving tentative suffix [floor, logical_origin)
            // (#1246 R6-1B-P1-2, R6-1B-P1-3, #1263 P2).
            if (!deferred_sources_.empty()) {
                deferred_sources_.erase(
                    std::remove_if(deferred_sources_.begin(), deferred_sources_.end(),
                                   [&](const DeferredSource& s) {
                                       return s.lifted_seq < floor;
                                   }),
                    deferred_sources_.end());
            }
            if (!deferred_repairs_.empty()) {
                deferred_repairs_.erase(
                    std::remove_if(deferred_repairs_.begin(), deferred_repairs_.end(),
                                   [&](const DeferredRepair& d) {
                                       const bool expired_or_retired = (d.lifted_start < floor);
                                       const bool already_covered =
                                           (d.lifted_start >= logical_origin_lifted_) &&
                                           (d.lifted_rec_end <= contiguous_next_lifted_);
                                       return expired_or_retired || already_covered;
                                   }),
                    deferred_repairs_.end());
            }

            // Pass 1: Flush retained pre-origin sources (highest lifted_seq first so contiguous
            // step-downs cascade even while a live RecoveryPackets.Head is present).
            if (!deferred_sources_.empty()) {
                auto best_src = deferred_sources_.end();
                for (auto it = deferred_sources_.begin(); it != deferred_sources_.end(); ++it) {
                    if (it->lifted_seq >= phys_base_lifted_ + static_cast<int64_t>(kSiameseMaxReceiveSpanConst)) {
                        continue;
                    }
                    if (best_src == deferred_sources_.end() || it->lifted_seq > best_src->lifted_seq) {
                        best_src = it;
                    }
                }
                if (best_src != deferred_sources_.end()) {
                    bool ready_src = true;
                    if (best_src->lifted_seq < logical_origin_lifted_) {
                        const unsigned new_elem =
                            static_cast<unsigned>(best_src->lifted_seq - phys_base_lifted_);
                        const unsigned old_elem =
                            static_cast<unsigned>(logical_origin_lifted_ - phys_base_lifted_);
                        unsigned did_unpad = 0u;
                        const SiameseResult ur = siamese_decoder_unpad_origin(
                            dec_, new_elem, old_elem, /*isSource=*/1u,
                            /*recElemStart=*/new_elem, /*recElemEnd=*/new_elem + 1u, &did_unpad);
                        if (ur != Siamese_Success) {
                            set_err(err, "deferred siamese_decoder_unpad_origin(source) failed: rc=" +
                                             std::to_string(static_cast<int>(ur)));
                            return CodecStatus::InternalError;
                        }
                        if (did_unpad != 0u) {
                            logical_origin_lifted_ = best_src->lifted_seq;
                            sync_window_state_from_native();
                        } else {
                            ready_src = false;
                        }
                    }
                    if (ready_src) {
                        DeferredSource sitem = std::move(*best_src);
                        deferred_sources_.erase(best_src);
                        SiameseOriginalPacket orig{};
                        orig.PacketNum = sitem.pnum22;
                        orig.Data = sitem.payload.data();
                        orig.DataBytes = static_cast<unsigned>(sitem.payload.size());
                        const SiameseResult dr = siamese_decoder_add_original(dec_, &orig);
                        if (dr != Siamese_Success && dr != Siamese_DuplicateData && dr != Siamese_NeedMoreData) {
                            set_err(err, "deferred siamese_decoder_add_original failed: rc=" +
                                             std::to_string(static_cast<int>(dr)));
                            return CodecStatus::InternalError;
                        }
                        st = drain_recovered(recovered, err);
                        if (st != CodecStatus::Ok) {
                            return st;
                        }
                        sync_window_state_from_native();
                        made_progress = true;
                    }
                }
            }
            if (made_progress) {
                continue;
            }

            // Pass 2: Retry full-coverage tentative-pre-origin deferred repairs in monotonic order.
            if (floor < logical_origin_lifted_ && !deferred_repairs_.empty()) {
                std::vector<size_t> pre_indices;
                for (size_t idx = 0; idx < deferred_repairs_.size(); ++idx) {
                    const auto& d = deferred_repairs_[idx];
                    if (d.lifted_start < logical_origin_lifted_ &&
                        d.lifted_start >= floor &&
                        d.lifted_rec_end <= phys_base_lifted_ + static_cast<int64_t>(kSiameseMaxReceiveSpanConst) &&
                        (d.sum_count == 1u || d.ldpc_count == d.sum_count)) {
                        pre_indices.push_back(idx);
                    }
                }
                std::sort(pre_indices.begin(), pre_indices.end(), [&](size_t a, size_t b) {
                    const auto& da = deferred_repairs_[a];
                    const auto& db = deferred_repairs_[b];
                    if (da.lifted_rec_end != db.lifted_rec_end) {
                        return da.lifted_rec_end < db.lifted_rec_end;
                    }
                    return da.lifted_start < db.lifted_start;
                });
                for (size_t idx : pre_indices) {
                    const auto& d = deferred_repairs_[idx];
                    const unsigned new_elem = static_cast<unsigned>(d.lifted_start - phys_base_lifted_);
                    const unsigned old_elem = static_cast<unsigned>(logical_origin_lifted_ - phys_base_lifted_);
                    const unsigned rec_elem_start = static_cast<unsigned>(d.lifted_ldpc_start - phys_base_lifted_);
                    const unsigned rec_elem_end = static_cast<unsigned>(d.lifted_rec_end - phys_base_lifted_);
                    unsigned did_unpad = 0u;
                    const SiameseResult ur = siamese_decoder_unpad_origin(
                        dec_, new_elem, old_elem, (d.sum_count == 1u) ? 1u : 0u,
                        rec_elem_start, rec_elem_end, &did_unpad);
                    if (ur != Siamese_Success) {
                        set_err(err, "deferred siamese_decoder_unpad_origin(repair) failed: rc=" +
                                         std::to_string(static_cast<int>(ur)));
                        return CodecStatus::InternalError;
                    }
                    if (did_unpad != 0u) {
                        logical_origin_lifted_ = d.lifted_start;
                        sync_window_state_from_native();
                        DeferredRepair item = std::move(deferred_repairs_[idx]);
                        deferred_repairs_.erase(deferred_repairs_.begin() + static_cast<std::ptrdiff_t>(idx));
                        record_repair_watermark(item.lifted_start, item.lifted_rec_end);
                        SiameseRecoveryPacket rec{};
                        rec.Data = item.raw.data();
                        rec.DataBytes = static_cast<unsigned>(item.raw.size());
                        const SiameseResult dr = siamese_decoder_add_recovery(dec_, &rec);
                        if (dr != Siamese_Success && dr != Siamese_DuplicateData && dr != Siamese_NeedMoreData) {
                            set_err(err, "deferred pre-origin siamese_decoder_add_recovery failed: rc=" +
                                             std::to_string(static_cast<int>(dr)));
                            return CodecStatus::InternalError;
                        }
                        if (dr == Siamese_Success && item.sum_count > 1u) {
                            active_repair_starts_.insert(item.lifted_start);
                        }
                        st = drain_recovered(recovered, err);
                        if (st != CodecStatus::Ok) {
                            return st;
                        }
                        sync_window_state_from_native();
                        made_progress = true;
                        break;
                    }
                }
            }
            if (made_progress) {
                continue;
            }

            // Pass 3: Admit post-origin deferred repairs whose prospective Head is gap-free.
            auto best = deferred_repairs_.end();
            for (auto it = deferred_repairs_.begin(); it != deferred_repairs_.end(); ++it) {
                if (it->lifted_start < logical_origin_lifted_) {
                    continue;
                }
                if (it->lifted_rec_end > phys_base_lifted_ + static_cast<int64_t>(kSiameseMaxReceiveSpanConst)) {
                    continue;
                }
                const bool eligible = can_admit_lifted_recovery(
                    it->lifted_ldpc_start, it->lifted_rec_end, it->col_start22, it->sum_count, it->ldpc_count);
                if (eligible) {
                    const bool better =
                        (best == deferred_repairs_.end()) ||
                        (it->lifted_rec_end < best->lifted_rec_end) ||
                        (it->lifted_rec_end == best->lifted_rec_end && it->lifted_start < best->lifted_start);
                    if (better) {
                        best = it;
                    }
                }
            }
            if (best == deferred_repairs_.end()) {
                break;
            }
            DeferredRepair item = std::move(*best);
            deferred_repairs_.erase(best);
            record_repair_watermark(item.lifted_start, item.lifted_rec_end);

            SiameseRecoveryPacket rec{};
            rec.Data = item.raw.data();
            rec.DataBytes = static_cast<unsigned>(item.raw.size());
            const SiameseResult dr = siamese_decoder_add_recovery(dec_, &rec);
            if (dr != Siamese_Success && dr != Siamese_DuplicateData && dr != Siamese_NeedMoreData) {
                set_err(err, "deferred siamese_decoder_add_recovery failed: rc=" +
                                 std::to_string(static_cast<int>(dr)));
                return CodecStatus::InternalError;
            }
            if (dr == Siamese_Success && item.sum_count > 1u) {
                active_repair_starts_.insert(item.lifted_start);
            }
            st = drain_recovered(recovered, err);
            if (st != CodecStatus::Ok) {
                return st;
            }
            sync_window_state_from_native();
        }
        return CodecStatus::Ok;
    }

    CodecStatus drain_recovered(std::vector<Mode2RecoveredPacket>& recovered, std::string* err) {
        while (siamese_decoder_is_ready(dec_) == Siamese_Success) {
            SiameseOriginalPacket* pkts = nullptr;
            unsigned count = 0u;
            const SiameseResult dr = siamese_decode(dec_, &pkts, &count);
            if (dr == Siamese_Success) {
                for (unsigned i = 0u; i < count; ++i) {
                    if (pkts[i].Data == nullptr || pkts[i].DataBytes != cfg_.packet_bytes) {
                        set_err(err, "Siamese recovered packet size mismatch");
                        return CodecStatus::InternalError;
                    }
                    Mode2RecoveredPacket rp;
                    const uint32_t rec_pnum = static_cast<uint32_t>(pkts[i].PacketNum & SIAMESE_PACKET_NUM_MAX);
                    int64_t lifted_rec = 0;
                    if (!has_accepted_any_ || !lift_wire_col(rec_pnum, phys_base_lifted_, lifted_rec) ||
                        lifted_rec < 0) {
                        set_err(err, "Siamese recovered packet column could not be lifted to a nonnegative sequence");
                        return CodecStatus::InternalError;
                    }
                    rp.seq = static_cast<uint64_t>(lifted_rec);
                    rp.payload.assign(pkts[i].Data, pkts[i].Data + pkts[i].DataBytes);
                    recovered.push_back(std::move(rp));
                    packets_recovered_++;
                }
            } else if (dr == Siamese_NeedMoreData) {
                break;
            } else {
                set_err(err, "siamese_decode failed: rc=" + std::to_string(static_cast<int>(dr)));
                return CodecStatus::InternalError;
            }
        }
        return CodecStatus::Ok;
    }

    Mode2Config cfg_{};
    SiameseDecoder dec_ = nullptr;
    bool has_accepted_any_ = false;
    bool has_seen_repair_col_start_ = false;
    int64_t phys_base_lifted_ = 0;
    int64_t logical_origin_lifted_ = 0;
    int64_t expired_before_lifted_ = 0;
    int64_t contiguous_next_lifted_ = 0;
    int64_t max_seen_lifted_ = 0;
    int64_t max_repair_col_start_lifted_ = 0;
    bool native_has_pending_recoveries_ = false;
    std::set<int64_t> active_repair_starts_;
    std::deque<DeferredSource> deferred_sources_;
    std::deque<DeferredRepair> deferred_repairs_;
    uint64_t source_received_ = 0u;
    uint64_t repairs_received_ = 0u;
    uint64_t packets_recovered_ = 0u;
};

#endif  // SERVAL_SIM_HAS_SIAMESE

// ============================================================================
// 3. CauchyCaterpillar (CCat) Mode 2 Adapter
//    Native LEB128 varint + packed RecoveryRow header (CCat README.md:147,161)
//    + deterministic virtual clock via libsim_ccat.so gettimeofday wrap.
// ============================================================================

#if SERVAL_SIM_HAS_CCAT

inline size_t ccat_encode_leb128(uint64_t v, uint8_t out[10]) noexcept {
    size_t n = 0u;
    do {
        uint8_t byte = static_cast<uint8_t>(v & 0x7Fu);
        v >>= 7u;
        if (v != 0u) {
            byte |= 0x80u;
        }
        out[n++] = byte;
    } while (v != 0u);
    return n;
}

inline bool ccat_decode_leb128(const uint8_t* src,
                               size_t len,
                               uint64_t& val_out,
                               size_t& consumed_out) noexcept {
    val_out = 0u;
    consumed_out = 0u;
    if (src == nullptr || len == 0u) return false;
    uint64_t result = 0u;
    unsigned shift = 0u;
    for (size_t i = 0u; i < len && i < 10u; ++i) {
        const uint8_t byte = src[i];
        if (i == 9u && (byte & 0xFEu) != 0u) {
            return false;  // Overflow beyond uint64_t
        }
        // Reject non-canonical trailing 0x00 byte for multi-byte encoding.
        if (i > 0u && byte == 0x00u) {
            return false;
        }
        result |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0u) {
            val_out = result;
            consumed_out = i + 1u;
            return true;
        }
        shift += 7u;
    }
    return false;
}

// Serialize native CCat GF256 initialization across concurrent encoder/decoder factories (#1092 R2-1B-P1-6).
inline std::mutex& ccat_factory_mutex() noexcept {
    static std::mutex m;
    return m;
}

struct ScopedCcatClock {
    explicit ScopedCcatClock(bool use_virtual, uint64_t now_us) noexcept {
        if (use_virtual) {
            ccat_sim_set_virtual_time_us(now_us);
        } else {
            ccat_sim_use_wall_clock();
        }
    }
    ~ScopedCcatClock() noexcept { ccat_sim_use_wall_clock(); }
};

class CCatMode2Encoder final : public IMode2Encoder {
public:
    explicit CCatMode2Encoder(const Mode2Config& cfg) : cfg_(cfg) {}
    ~CCatMode2Encoder() override {
        if (enc_ != nullptr) {
            ccat_destroy(enc_);
            enc_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        CCatSettings sc{};
        sc.WindowPackets = cfg_.window_packets;
        sc.WindowMsec = cfg_.ccat_window_msec;
        sc.AppContextPtr = nullptr;
        sc.OnRecoveredData = nullptr;
        CCatResult r = CCat_Success;
        {
            std::lock_guard<std::mutex> lk(ccat_factory_mutex());
            r = ccat_create(&sc, &enc_);
        }
        if (CCAT_FAILED(r) || enc_ == nullptr) {
            set_err(err, "ccat_create(encoder) failed: rc=" + std::to_string(static_cast<int>(r)));
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    void set_virtual_time_us(uint64_t now_us) noexcept override {
        has_virtual_time_ = true;
        virtual_time_us_ = now_us;
    }

    size_t source_datagram_bytes(uint64_t seq) const noexcept override {
        uint8_t leb[10]{};
        const size_t vlen = ccat_encode_leb128(seq, leb);
        return 1u + vlen + static_cast<size_t>(cfg_.packet_bytes);
    }

    CodecStatus emit_source(uint64_t seq,
                            const uint8_t* payload,
                            size_t payload_bytes,
                            Mode2WirePacket& out,
                            std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        if (payload == nullptr || payload_bytes != cfg_.packet_bytes) {
            set_err(err, "CCatMode2Encoder::emit_source payload size mismatch");
            return CodecStatus::InvalidArgument;
        }
        if (seq != next_seq_) {
            set_err(err, "CCatMode2Encoder requires monotonic seq starting at 0");
            return CodecStatus::InvalidArgument;
        }

        ScopedCcatClock clk(has_virtual_time_, virtual_time_us_);

        uint8_t leb[10]{};
        const size_t vlen = ccat_encode_leb128(seq, leb);
        const size_t hdr_len = 1u + vlen;
        if (cfg_.packet_bytes > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "CCat source datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        CCatOriginal orig{};
        orig.Data = payload;
        orig.Bytes = cfg_.packet_bytes;
        orig.SequenceNumber = seq;
        const CCatResult r = ccat_encode_original(enc_, &orig);
        if (CCAT_FAILED(r)) {
            set_err(err, "ccat_encode_original failed: rc=" + std::to_string(static_cast<int>(r)));
            return CodecStatus::InternalError;
        }
        next_seq_++;

        // Steelman CCat compact framing (CCat README.md:147): 0x00 tag + canonical LEB128 seq.
        out.is_repair = false;
        out.source_seq = seq;
        out.repair_win_start = 0u;
        out.repair_win_end_excl = 0u;
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = cfg_.packet_bytes;
        out.datagram.resize(hdr_len + cfg_.packet_bytes);
        out.datagram[0] = 0x00u;
        std::memcpy(out.datagram.data() + 1u, leb, vlen);
        std::memcpy(out.datagram.data() + hdr_len, payload, cfg_.packet_bytes);
        out.encode_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    CodecStatus emit_repair(Mode2WirePacket& out, std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        ScopedCcatClock clk(has_virtual_time_, virtual_time_us_);

        CCatRecovery rec{};
        const CCatResult r = ccat_encode_recovery(enc_, &rec);
        if (r == CCat_NeedsMoreData) {
            set_err(err, "ccat_encode_recovery: active window is empty");
            return CodecStatus::NeedMore;
        }
        if (CCAT_FAILED(r) || rec.Data == nullptr || rec.Bytes == 0u) {
            set_err(err, "ccat_encode_recovery failed: rc=" + std::to_string(static_cast<int>(r)));
            return CodecStatus::InternalError;
        }

        // Steelman CCat repair framing (CCat README.md:147,161):
        //   byte 0: 0x80 | (RecoveryRow & 0x3F), byte 1: Count, bytes 2..: LEB128 SequenceStart.
        uint8_t leb[10]{};
        const size_t vlen = ccat_encode_leb128(rec.SequenceStart, leb);
        const size_t hdr_len = 2u + vlen;
        if (rec.Bytes > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "CCat repair datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        // CCat prepends 2 internal length bytes inside rec.Data; count them honestly in header_bytes.
        out.is_repair = true;
        out.source_seq = 0u;
        out.repair_win_start = rec.SequenceStart;
        out.repair_win_end_excl = rec.SequenceStart + static_cast<uint64_t>(rec.Count);
        out.payload_wire_bytes = std::min<uint32_t>(cfg_.packet_bytes, rec.Bytes);
        out.header_bytes = static_cast<uint32_t>((hdr_len + rec.Bytes) - out.payload_wire_bytes);
        out.datagram.resize(hdr_len + rec.Bytes);
        out.datagram[0] = static_cast<uint8_t>(0x80u | (rec.RecoveryRow & 0x3Fu));
        out.datagram[1] = rec.Count;
        std::memcpy(out.datagram.data() + 2u, leb, vlen);
        std::memcpy(out.datagram.data() + hdr_len, rec.Data, rec.Bytes);
        out.encode_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    CodecStatus advance_window(uint64_t /*new_win_start*/, std::string* /*err*/) override {
        return CodecStatus::Ok;  // Fixed-window codec (supports_window_advance() == false)
    }

    bool supports_window_advance() const noexcept override { return false; }
    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode2Config& config() const noexcept override { return cfg_; }
    std::string variant_name() const override { return "gf256/native"; }

private:
    Mode2Config cfg_{};
    CCatCodec enc_ = nullptr;
    uint64_t next_seq_ = 0u;
    bool has_virtual_time_ = false;
    uint64_t virtual_time_us_ = 0u;
};

class CCatMode2Decoder final : public IMode2Decoder {
public:
    explicit CCatMode2Decoder(const Mode2Config& cfg) : cfg_(cfg) {}
    ~CCatMode2Decoder() override {
        if (dec_ != nullptr) {
            ccat_destroy(dec_);
            dec_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        CCatSettings sc{};
        sc.WindowPackets = cfg_.window_packets;
        sc.WindowMsec = cfg_.ccat_window_msec;
        sc.AppContextPtr = this;
        sc.OnRecoveredData = &CCatMode2Decoder::on_recovered_trampoline;
        CCatResult r = CCat_Success;
        {
            std::lock_guard<std::mutex> lk(ccat_factory_mutex());
            r = ccat_create(&sc, &dec_);
        }
        if (CCAT_FAILED(r) || dec_ == nullptr) {
            set_err(err, "ccat_create(decoder) failed: rc=" + std::to_string(static_cast<int>(r)));
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    CodecStatus feed_datagram(const uint8_t* datagram,
                              size_t datagram_bytes,
                              Mode2FeedResult& out,
                              const RelativeAnchor* /*relative_anchor*/,
                              std::string* err) override {
        ScopedCpuTimer cpu_timer(out.decode_cpu_us);
        out.status = CodecStatus::Ok;
        out.is_repair = false;
        out.duplicate = false;
        out.source_seq = 0u;
        out.source_payload.clear();
        out.repair_win_start = 0u;
        out.repair_win_end_excl = 0u;
        out.header_bytes = 0u;
        out.payload_wire_bytes = 0u;
        out.decode_cpu_us = 0.0;
        out.recovered.clear();
        pending_recovered_.clear();
        callback_size_error_ = false;

        if (datagram == nullptr || datagram_bytes < 2u) {
            set_err(err, "Empty/truncated CCat datagram");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }

        const uint8_t tag = datagram[0];
        CCatResult dr = CCat_Success;

        if (tag == 0x00u) {
            uint64_t seq = 0u;
            size_t vlen = 0u;
            if (!ccat_decode_leb128(datagram + 1u, datagram_bytes - 1u, seq, vlen)) {
                set_err(err, "Malformed/non-canonical CCat source LEB128 seq");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }
            const size_t hdr_len = 1u + vlen;
            if (datagram_bytes != hdr_len + cfg_.packet_bytes) {
                set_err(err, "CCat source datagram size mismatch");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }
            const uint8_t* payload_ptr = datagram + hdr_len;

            out.is_repair = false;
            out.source_seq = seq;
            out.header_bytes = static_cast<uint32_t>(hdr_len);
            out.payload_wire_bytes = cfg_.packet_bytes;
            out.source_payload.assign(payload_ptr, payload_ptr + cfg_.packet_bytes);
            out.duplicate = !mark_seen_seq(seq);

            CCatOriginal orig{};
            orig.Data = payload_ptr;
            orig.Bytes = cfg_.packet_bytes;
            orig.SequenceNumber = seq;
            dr = ccat_decode_original(dec_, &orig);
            if (dr != CCat_Success && dr != CCat_NeedsMoreData) {
                set_err(err, "ccat_decode_original failed: rc=" + std::to_string(static_cast<int>(dr)));
                out.status = CodecStatus::InternalError;
                return out.status;
            }
            if (!out.duplicate) {
                source_received_++;
            }
        } else if ((tag & 0xC0u) == 0x80u) {
            // Repair packet: byte 0 = 0x80 | row (bit 6 must be 0), byte 1 = count, bytes 2.. = LEB128 seq_start.
            if (datagram_bytes < 4u) {
                set_err(err, "Truncated CCat repair datagram");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }
            const uint8_t row = static_cast<uint8_t>(tag & 0x3Fu);
            const uint8_t count = datagram[1];
            uint64_t seq_start = 0u;
            size_t vlen = 0u;
            if (!ccat_decode_leb128(datagram + 2u, datagram_bytes - 2u, seq_start, vlen)) {
                set_err(err, "Malformed/non-canonical CCat repair LEB128 SequenceStart");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }
            const size_t hdr_len = 2u + vlen;
            const size_t rem = datagram_bytes - hdr_len;

            const uint32_t max_count = std::min<uint32_t>(cfg_.window_packets, CCAT_MAX_WINDOW_PACKETS);
            if (rem != static_cast<size_t>(cfg_.packet_bytes) + 2u ||
                count == 0u || static_cast<uint32_t>(count) > max_count ||
                row > CCAT_MAX_RECOVERY_ROW ||
                seq_start > std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(count)) {
                set_err(err, "Invalid CCat repair header/body bounds (exact S+2 body, 1<=count<=W, row<=63 required)");
                out.status = CodecStatus::InvalidArgument;
                return out.status;
            }

            out.is_repair = true;
            out.repair_win_start = seq_start;
            out.repair_win_end_excl = seq_start + static_cast<uint64_t>(count);
            out.payload_wire_bytes = cfg_.packet_bytes;
            out.header_bytes = static_cast<uint32_t>(datagram_bytes - cfg_.packet_bytes);

            CCatRecovery rec{};
            rec.SequenceStart = seq_start;
            rec.Data = datagram + hdr_len;
            rec.Bytes = static_cast<unsigned>(rem);
            rec.Count = count;
            rec.RecoveryRow = row;
            dr = ccat_decode_recovery(dec_, &rec);
            if (dr != CCat_Success && dr != CCat_NeedsMoreData) {
                set_err(err, "ccat_decode_recovery failed: rc=" + std::to_string(static_cast<int>(dr)));
                out.status = CodecStatus::InternalError;
                return out.status;
            }
            repairs_received_++;
        } else {
            set_err(err, "Invalid CCat wire tag (expected 0x00 source or 0x80..0xBF repair)");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }

        if (callback_size_error_) {
            set_err(err, "CCat recovered packet size mismatch");
            out.status = CodecStatus::InternalError;
            return out.status;
        }

        out.recovered.swap(pending_recovered_);
        out.status = out.duplicate
                         ? CodecStatus::DuplicatePacket
                         : ((dr == CCat_NeedsMoreData && out.recovered.empty())
                                ? CodecStatus::NeedMore
                                : CodecStatus::Ok);
        return out.status;
    }

    Mode2DecoderMetrics metrics() const override {
        Mode2DecoderMetrics m{};
        m.codec_name = "ccat";
        m.variant_name = "gf256/native";
        m.source_received = source_received_;
        m.repairs_received = repairs_received_;
        m.packets_recovered = packets_recovered_;
        m.workspace_bytes = 0u;
        m.workspace_bytes_exact = false;
        return m;
    }

    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode2Config& config() const noexcept override { return cfg_; }

private:
    bool mark_seen_seq(uint64_t seq) {
        if (seq > max_seen_seq_) {
            max_seen_seq_ = seq;
            if (seen_seqs_.size() > static_cast<size_t>(cfg_.window_packets) * 8u) {
                const uint64_t keep_floor = (max_seen_seq_ > static_cast<uint64_t>(cfg_.window_packets) * 4u)
                                                ? (max_seen_seq_ - static_cast<uint64_t>(cfg_.window_packets) * 4u)
                                                : 0u;
                for (auto it = seen_seqs_.begin(); it != seen_seqs_.end();) {
                    if (*it < keep_floor) {
                        it = seen_seqs_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
        }
        return seen_seqs_.insert(seq).second;
    }

    static void on_recovered_trampoline(CCatOriginal orig, CCatAppContext context) {
        auto* self = static_cast<CCatMode2Decoder*>(context);
        if (orig.Data == nullptr || orig.Bytes != self->cfg_.packet_bytes) {
            self->callback_size_error_ = true;
            return;
        }
        self->mark_seen_seq(orig.SequenceNumber);
        Mode2RecoveredPacket rp;
        rp.seq = orig.SequenceNumber;
        rp.payload.assign(orig.Data, orig.Data + orig.Bytes);
        self->pending_recovered_.push_back(std::move(rp));
        self->packets_recovered_++;
    }

    Mode2Config cfg_{};
    CCatCodec dec_ = nullptr;
    std::unordered_set<uint64_t> seen_seqs_;
    uint64_t max_seen_seq_ = 0u;
    std::vector<Mode2RecoveredPacket> pending_recovered_;
    bool callback_size_error_ = false;
    uint64_t source_received_ = 0u;
    uint64_t repairs_received_ = 0u;
    uint64_t packets_recovered_ = 0u;
};

#endif  // SERVAL_SIM_HAS_CCAT

}  // namespace

// ============================================================================
// Public Mode 2 Parsers, Validation & Factory Functions
// ============================================================================

bool parse_mode2_codec(std::string_view s, Mode2CodecId& out) noexcept {
    if (s == "serval" || s == "cheetah" || s == "cheetah-rateless") {
        out = Mode2CodecId::Serval;
        return true;
    }
    if (s == "siamese") {
        out = Mode2CodecId::Siamese;
        return true;
    }
    if (s == "ccat" || s == "cauchycaterpillar" || s == "cauchy_caterpillar") {
        out = Mode2CodecId::CCat;
        return true;
    }
    return false;
}

const char* mode2_codec_name(Mode2CodecId id) noexcept {
    switch (id) {
        case Mode2CodecId::Serval:  return "serval";
        case Mode2CodecId::Siamese: return "siamese";
        case Mode2CodecId::CCat:    return "ccat";
    }
    return "unknown";
}

bool mode2_codec_available(Mode2CodecId id) noexcept {
    switch (id) {
        case Mode2CodecId::Serval:  return true;
        case Mode2CodecId::Siamese: return SERVAL_SIM_HAS_SIAMESE != 0;
        case Mode2CodecId::CCat:    return SERVAL_SIM_HAS_CCAT != 0;
    }
    return false;
}

bool parse_mode2_framing(std::string_view s, Mode2Framing& out) noexcept {
    if (s == "compact" || s == "m2-var" || s == "m2var") {
        out = Mode2Framing::Compact;
        return true;
    }
    if (s == "short" || s == "m2-short" || s == "m2short") {
        out = Mode2Framing::Short;
        return true;
    }
    if (s == "legacy32") {
        out = Mode2Framing::Legacy32;
        return true;
    }
    if (s == "relative" || s == "relative_v1" || s == "relative-v1" || s == "m2-r" || s == "m2r") {
        out = Mode2Framing::Relative;
        return true;
    }
    if (s == "relative_f2" || s == "relative-f2" || s == "relative15" || s == "f2" || s == "m2-f2" || s == "m2f2") {
        out = Mode2Framing::RelativeF2;
        return true;
    }
    return false;
}

const char* mode2_framing_name(Mode2Framing f) noexcept {
    switch (f) {
        case Mode2Framing::Compact:    return "compact";
        case Mode2Framing::Short:      return "short";
        case Mode2Framing::Legacy32:   return "legacy32";
        case Mode2Framing::Relative:   return "relative";
        case Mode2Framing::RelativeF2: return "relative_f2";
    }
    return "unknown";
}

bool parse_mode2_field(std::string_view s, Mode2Field& out) noexcept {
    if (s == "gf16" || s == "GF16") {
        out = Mode2Field::GF16;
        return true;
    }
    if (s == "gf32" || s == "GF32") {
        out = Mode2Field::GF32;
        return true;
    }
    return false;
}

const char* mode2_field_name(Mode2Field f) noexcept {
    switch (f) {
        case Mode2Field::GF16: return "gf16";
        case Mode2Field::GF32: return "gf32";
    }
    return "unknown";
}

bool peek_mode2_source_datagram(const Mode2Config& cfg,
                                const uint8_t* datagram,
                                size_t datagram_bytes,
                                const RelativeAnchor* relative_anchor,
                                uint64_t& source_seq_out,
                                const uint8_t*& payload_out) noexcept {
    source_seq_out = 0u;
    payload_out = nullptr;
    if (datagram == nullptr || datagram_bytes == 0u || cfg.packet_bytes == 0u) {
        return false;
    }
    const size_t pkt_bytes = static_cast<size_t>(cfg.packet_bytes);
    switch (cfg.codec) {
        case Mode2CodecId::Serval: {
            switch (cfg.framing) {
                case Mode2Framing::Compact: {
                    serval::StreamCompactFrame frame{};
                    size_t hdr_len = 0u;
                    if (serval::StreamCompactFrame::deserialize(
                            serval::ConstByteSpan(datagram, datagram_bytes), frame, hdr_len) != serval::Status::Ok) {
                        return false;
                    }
                    if (frame.kind != serval::StreamCompactFrame::Kind::Source ||
                        datagram_bytes != hdr_len + pkt_bytes) {
                        return false;
                    }
                    source_seq_out = frame.source_seq;
                    payload_out = datagram + hdr_len;
                    return true;
                }
                case Mode2Framing::Short: {
                    serval::StreamShortFrame frame{};
                    size_t hdr_len = 0u;
                    if (serval::StreamShortFrame::deserialize(
                            serval::ConstByteSpan(datagram, datagram_bytes), frame, hdr_len) != serval::Status::Ok) {
                        return false;
                    }
                    if (frame.kind != serval::StreamShortFrame::Kind::Source ||
                        datagram_bytes != hdr_len + pkt_bytes) {
                        return false;
                    }
                    source_seq_out = frame.source_seq;
                    payload_out = datagram + hdr_len;
                    return true;
                }
                case Mode2Framing::Legacy32: {
                    if (datagram[0] == 0x00u && datagram_bytes == 9u + pkt_bytes) {
                        const uint64_t seq = get_le64(datagram + 1u);
                        if (seq > serval::kStreamMaxSequence) {
                            return false;
                        }
                        source_seq_out = seq;
                        payload_out = datagram + 9u;
                        return true;
                    }
                    return false;
                }
                case Mode2Framing::Relative: {
                    if (relative_anchor == nullptr ||
                        relative_anchor->max_win_start < relative_anchor->min_win_start ||
                        (relative_anchor->max_win_start - relative_anchor->min_win_start) >=
                            kMode2RelativeMaxSpan) {
                        return false;
                    }
                    if (datagram[0] == 0x00u && datagram_bytes == 5u + pkt_bytes) {
                        source_seq_out = static_cast<uint64_t>(get_le32(datagram + 1u));
                        payload_out = datagram + 5u;
                        return true;
                    }
                    if (datagram[0] == 0x02u && datagram_bytes == 9u + pkt_bytes) {
                        const uint64_t seq = get_le64(datagram + 1u);
                        if (seq > serval::kStreamMaxSequence) {
                            return false;
                        }
                        source_seq_out = seq;
                        payload_out = datagram + 9u;
                        return true;
                    }
                    return false;
                }
                case Mode2Framing::RelativeF2: {
                    if (relative_anchor == nullptr ||
                        relative_anchor->max_win_start < relative_anchor->min_win_start ||
                        (relative_anchor->max_win_start - relative_anchor->min_win_start) >=
                            serval::StreamRelativeFrame::kMaxSpan) {
                        return false;
                    }
                    serval::StreamRelativeFrame frame{};
                    size_t hdr_len = 0u;
                    if (serval::StreamRelativeFrame::deserialize(
                            serval::ConstByteSpan(datagram, datagram_bytes),
                            relative_anchor->min_win_start,
                            relative_anchor->max_win_start,
                            frame,
                            hdr_len) != serval::Status::Ok) {
                        return false;
                    }
                    if (frame.kind != serval::StreamRelativeFrame::Kind::Source ||
                        datagram_bytes != hdr_len + pkt_bytes) {
                        return false;
                    }
                    source_seq_out = frame.source_seq;
                    payload_out = datagram + hdr_len;
                    return true;
                }
            }
            return false;
        }
        case Mode2CodecId::Siamese: {
#if SERVAL_SIM_HAS_SIAMESE
            if (datagram[0] != 0x00u || datagram_bytes < 2u) {
                return false;
            }
            uint32_t pnum22 = 0u;
            size_t vlen = 0u;
            if (!siamese_decode_pnum_varint(datagram + 1u, datagram_bytes - 1u, pnum22, vlen)) {
                return false;
            }
            const size_t hdr_len = 1u + vlen;
            if (datagram_bytes != hdr_len + pkt_bytes) {
                return false;
            }
            source_seq_out = static_cast<uint64_t>(pnum22);
            payload_out = datagram + hdr_len;
            return true;
#else
            return false;
#endif
        }
        case Mode2CodecId::CCat: {
#if SERVAL_SIM_HAS_CCAT
            if (datagram[0] != 0x00u || datagram_bytes < 2u) {
                return false;
            }
            uint64_t seq = 0u;
            size_t vlen = 0u;
            if (!ccat_decode_leb128(datagram + 1u, datagram_bytes - 1u, seq, vlen)) {
                return false;
            }
            const size_t hdr_len = 1u + vlen;
            if (datagram_bytes != hdr_len + pkt_bytes) {
                return false;
            }
            source_seq_out = seq;
            payload_out = datagram + hdr_len;
            return true;
#else
            return false;
#endif
        }
    }
    return false;
}

CodecStatus validate_mode2_config(const Mode2Config& cfg, std::string* err) {
    if (!is_valid_mode2_codec(cfg.codec)) {
        set_err(err, "Unknown Mode2CodecId enum value");
        return CodecStatus::UnsupportedCodec;
    }
    if (!is_valid_mode2_framing(cfg.framing)) {
        set_err(err, "Unknown Mode2Framing enum value");
        return CodecStatus::UnsupportedFraming;
    }
    if (!is_valid_mode2_field(cfg.field)) {
        set_err(err, "Unknown Mode2Field enum value");
        return CodecStatus::UnsupportedFraming;
    }
    if (!mode2_codec_available(cfg.codec)) {
        set_err(err, std::string("Mode 2 codec '") + mode2_codec_name(cfg.codec) +
                         "' is not enabled in this build (missing competitor dependency)");
        return CodecStatus::UnsupportedCodec;
    }
    if (cfg.packet_bytes == 0u) {
        set_err(err, "packet_bytes must be >= 1");
        return CodecStatus::UnsupportedS;
    }

    switch (cfg.codec) {
        case Mode2CodecId::Serval: {
            if (cfg.window_packets < serval::kStreamMinWindow ||
                cfg.window_packets > serval::kStreamMaxWindow) {
                set_err(err, "Serval Mode 2 supports W in [16, 16,384]");
                return CodecStatus::UnsupportedW;
            }
            // Validate max reachable source and repair datagram sizes SEPARATELY (#1036 P1-16, #1092 R2-1B-P1-5).
            // StreamCompactFrame and StreamShortFrame (via canonical M2-Var fallback when W > 256,
            // win_start >= 2^32, or GF32) share the same worst-case field-specific repair header bounds:
            // 13 B GF16 escape, 14 B GF32 escape. StreamRelativeFrame (F2) uses 2 B source and 5/6/7 B repair.
            size_t max_src_hdr = 9u;
            size_t max_rep_hdr = 0u;
            switch (cfg.framing) {
                case Mode2Framing::Legacy32:
                    max_src_hdr = 9u;
                    max_rep_hdr = 1u + serval::RepairHeader::kEncodedBytes;
                    break;
                case Mode2Framing::Compact:
                case Mode2Framing::Short:
                    max_src_hdr = 9u;
                    max_rep_hdr = (cfg.field == Mode2Field::GF32) ? size_t{14u} : size_t{13u};
                    break;
                case Mode2Framing::Relative:
                    max_src_hdr = 9u;
                    max_rep_hdr = 1u + ((cfg.field == Mode2Field::GF32)
                                            ? serval::RepairHeader::kRelativeGf32Bytes
                                            : serval::RepairHeader::kRelativeGf16Bytes);
                    break;
                case Mode2Framing::RelativeF2:
                    max_src_hdr = serval::StreamRelativeFrame::kSourceBytes;
                    max_rep_hdr = (cfg.field == Mode2Field::GF32)
                                      ? serval::StreamRelativeFrame::kFullGf32Bytes
                                      : ((cfg.window_packets <= serval::StreamRelativeFrame::kTinyRepairMaxWindow)
                                             ? serval::StreamRelativeFrame::kTinyRepairBytes
                                             : serval::StreamRelativeFrame::kFullGf16Bytes);
                    break;
            }
            const size_t rep_wire =
                serval::stream_repair_wire_bytes(cfg.packet_bytes, to_serval_field(cfg.field));
            if (cfg.packet_bytes > kMaxUdpPayloadBytes - max_src_hdr ||
                rep_wire == 0u ||
                rep_wire > static_cast<size_t>(kMaxUdpPayloadBytes - max_rep_hdr)) {
                set_err(err, "Serval Mode 2 source or repair datagram exceeds IPv4 UDP 65,507 B limit");
                return CodecStatus::UnsupportedS;
            }
            return CodecStatus::Ok;
        }

        case Mode2CodecId::Siamese: {
#if SERVAL_SIM_HAS_SIAMESE
            if (cfg.framing != Mode2Framing::Compact) {
                set_err(err, "siamese uses native wire framing; pass --framing compact");
                return CodecStatus::UnsupportedFraming;
            }
            if (cfg.field != Mode2Field::GF16) {
                set_err(err, "siamese operates in GF(2^8); --field gf32 is Serval-only");
                return CodecStatus::UnsupportedFraming;
            }
            if (cfg.window_packets == 0u || cfg.window_packets > kSiameseMaxContinuousWindow) {
                set_err(err, "Siamese unmodified lazy subwindow compaction supports continuous W in [1, " +
                                 std::to_string(kSiameseMaxContinuousWindow) + "]");
                return CodecStatus::UnsupportedW;
            }
            // Bound mux (1 B), native source-length prefix (1..4 B), and max recovery footer (8 B)
            // separately (#1040 P1-7).
            const uint32_t max_src_overhead = 4u;  // 1 B mux + 3 B max PacketNum varint
            const uint32_t max_rep_overhead =
                1u + siamese_length_prefix_bytes(cfg.packet_bytes) + kSiameseMaxRecoveryFooterBytes;
            if (cfg.packet_bytes > kMaxUdpPayloadBytes - max_src_overhead ||
                cfg.packet_bytes > kMaxUdpPayloadBytes - max_rep_overhead) {
                set_err(err, "Siamese packet_bytes + native length prefix + footer exceeds IPv4 UDP 65,507 B limit");
                return CodecStatus::UnsupportedS;
            }
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }

        case Mode2CodecId::CCat: {
#if SERVAL_SIM_HAS_CCAT
            if (cfg.framing != Mode2Framing::Compact) {
                set_err(err, "ccat uses native wire framing; pass --framing compact");
                return CodecStatus::UnsupportedFraming;
            }
            if (cfg.field != Mode2Field::GF16) {
                set_err(err, "ccat operates in GF(2^8); --field gf32 is Serval-only");
                return CodecStatus::UnsupportedFraming;
            }
            if (cfg.window_packets == 0u || cfg.window_packets > CCAT_MAX_WINDOW_PACKETS) {
                set_err(err, "CauchyCaterpillar (ccat) supports W in [1, " +
                                 std::to_string(CCAT_MAX_WINDOW_PACKETS) + "]");
                return CodecStatus::UnsupportedW;
            }
            if (cfg.ccat_window_msec < CCAT_MIN_WINDOW_MSEC || cfg.ccat_window_msec > 2000000u) {
                set_err(err, "CCat ccat_window_msec must be in [10, 2,000,000] ms (avoids 32-bit limitUsec overflow)");
                return CodecStatus::InvalidArgument;
            }
            // Worst-case CCat datagrams:
            //   source: 1 B tag + 10 B LEB128 seq + S = 11 + S
            //   repair: 1 B tag/row + 1 B count + 10 B LEB128 seq_start + 2 B internal len + S = 14 + S
            if (cfg.packet_bytes > kMaxUdpPayloadBytes - 14u) {
                set_err(err, "CCat packet_bytes + header + 2B internal overhead exceeds IPv4 UDP 65,507 B limit");
                return CodecStatus::UnsupportedS;
            }
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
    }
    return CodecStatus::InvalidArgument;
}

CodecStatus create_mode2_encoder(const Mode2Config& cfg,
                                 std::unique_ptr<IMode2Encoder>& out,
                                 std::string* err) {
    out.reset();
    const CodecStatus vst = validate_mode2_config(cfg, err);
    if (vst != CodecStatus::Ok) {
        return vst;
    }
    switch (cfg.codec) {
        case Mode2CodecId::Serval: {
            auto p = std::make_unique<ServalMode2Encoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
        }
        case Mode2CodecId::Siamese: {
#if SERVAL_SIM_HAS_SIAMESE
            auto p = std::make_unique<SiameseMode2Encoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
        case Mode2CodecId::CCat: {
#if SERVAL_SIM_HAS_CCAT
            auto p = std::make_unique<CCatMode2Encoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
    }
    return CodecStatus::InvalidArgument;
}

CodecStatus create_mode2_decoder(const Mode2Config& cfg,
                                 std::unique_ptr<IMode2Decoder>& out,
                                 std::string* err) {
    out.reset();
    const CodecStatus vst = validate_mode2_config(cfg, err);
    if (vst != CodecStatus::Ok) {
        return vst;
    }
    switch (cfg.codec) {
        case Mode2CodecId::Serval: {
            auto p = std::make_unique<ServalMode2Decoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
        }
        case Mode2CodecId::Siamese: {
#if SERVAL_SIM_HAS_SIAMESE
            auto p = std::make_unique<SiameseMode2Decoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
        case Mode2CodecId::CCat: {
#if SERVAL_SIM_HAS_CCAT
            auto p = std::make_unique<CCatMode2Decoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
    }
    return CodecStatus::InvalidArgument;
}

}  // namespace serval_sim
