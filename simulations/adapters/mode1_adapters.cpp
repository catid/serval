// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 1 (Block Fountain) real-UDP codec adapters:
//   - serval      (cheetah-rateless FountainEncoder/Decoder, exact MDS, 2^32 horizon)
//   - wirehair    (catid/wirehair V1 legacy API, reuseOpt with double-buffered input)
//   - wirehair_v2 (catid/wirehair V2 serialized profile + BorrowedImmutable API)
//   - raptorq     (cberner/raptorq RFC 6330 via self-contained persistent-decoder Rust FFI)

#include "adapters/sim_codecs.hpp"

#include "cheetah_rateless/fountain.hpp"
#include "cheetah_rateless/types.hpp"
#include "cheetah_rateless/workspace.hpp"

#if SERVAL_SIM_HAS_WIREHAIR
#include <wirehair/wirehair.h>
#endif

#if SERVAL_SIM_HAS_RAPTORQ
#include "raptorq_sim_ffi.h"
#endif

#include <time.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace serval_sim {

namespace {

// POSIX per-thread CPU clock (ns) for consistent CPU-time accounting across all Mode 1 codecs.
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

// Accumulates complete thread-CPU operation time across all exit paths (fixes D-08 timing scope).
struct ScopedAccumCpuTimer {
    CpuClock::time_point t0;
    double& accum_us;
    explicit ScopedAccumCpuTimer(double& target) noexcept : t0(CpuClock::now()), accum_us(target) {}
    ~ScopedAccumCpuTimer() noexcept { accum_us += elapsed_us(t0, CpuClock::now()); }
};

inline void set_err(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
}

[[maybe_unused]] inline void put_le32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

[[maybe_unused]] inline uint32_t get_le32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

[[maybe_unused]] inline void put_le16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

[[maybe_unused]] inline uint16_t get_le16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(src[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(src[1]) << 8u);
}

inline constexpr bool is_valid_mode1_codec(Mode1CodecId c) noexcept {
    switch (c) {
        case Mode1CodecId::Serval:
        case Mode1CodecId::Wirehair:
        case Mode1CodecId::WirehairV2:
        case Mode1CodecId::RaptorQ:
            return true;
    }
    return false;
}

inline constexpr bool is_valid_mode1_framing(Mode1Framing f) noexcept {
    switch (f) {
        case Mode1Framing::Legacy16:
        case Mode1Framing::Compact:
        case Mode1Framing::Session4:
        case Mode1Framing::Session6:
        case Mode1Framing::Session8:
            return true;
    }
    return false;
}

inline constexpr bool is_valid_mode1_policy(Mode1Policy p) noexcept {
    switch (p) {
        case Mode1Policy::Full:
        case Mode1Policy::NoDfs:
        case Mode1Policy::Minimal:
            return true;
    }
    return false;
}

inline uint64_t block_total_bytes_u64(uint32_t k, uint32_t s) noexcept {
    return static_cast<uint64_t>(k) * static_cast<uint64_t>(s);
}

inline CodecStatus check_block_id_for_framing(Mode1Framing f, uint32_t block_id, std::string* err) {
    if (!is_valid_mode1_framing(f)) {
        set_err(err, "Unknown Mode1Framing enum value");
        return CodecStatus::UnsupportedFraming;
    }
    if (f == Mode1Framing::Session4 && block_id != 0u) {
        set_err(err, "session4 framing carries no block_id and requires block_id == 0");
        return CodecStatus::UnsupportedFraming;
    }
    if (f == Mode1Framing::Session6 && block_id > 0xFFFFu) {
        set_err(err, "session6 framing requires block_id <= 65535");
        return CodecStatus::UnsupportedFraming;
    }
    return CodecStatus::Ok;
}

inline uint32_t worst_case_mode1_header_bytes(Mode1Framing f) noexcept {
    switch (f) {
        case Mode1Framing::Legacy16: return 16u;
        case Mode1Framing::Compact:  return 16u;
        case Mode1Framing::Session4: return 4u;
        case Mode1Framing::Session6: return 6u;
        case Mode1Framing::Session8: return 8u;
    }
    return 16u;
}

inline serval::FountainCachePolicy to_serval_policy(Mode1Policy p) noexcept {
    switch (p) {
        case Mode1Policy::Full:    return serval::FountainCachePolicy::Full;
        case Mode1Policy::NoDfs:   return serval::FountainCachePolicy::NoDfs;
        case Mode1Policy::Minimal: return serval::FountainCachePolicy::Minimal;
    }
    return serval::FountainCachePolicy::Full;
}

// ============================================================================
// Fair Competitor Framing Helper (1:1 Byte-Width Parity With Serval Profiles)
// ============================================================================
struct GenericMode1Header {
    uint32_t block_id = 0u;
    uint32_t packet_id = 0u;
    uint32_t k = 0u;
    uint32_t payload_bytes = 0u;
};

[[maybe_unused]] [[nodiscard]] bool serialize_competitor_mode1_header(Mode1Framing framing,
                                                                      const GenericMode1Header& h,
                                                                      uint8_t out[16],
                                                                      size_t& out_len,
                                                                      std::string* err) {
    if (h.k == 0u || h.payload_bytes == 0u) {
        set_err(err, "Invalid Mode 1 header (k == 0 or payload_bytes == 0)");
        return false;
    }
    switch (framing) {
        case Mode1Framing::Legacy16:
            put_le32(out + 0u, h.block_id);
            put_le32(out + 4u, h.packet_id);
            put_le32(out + 8u, h.k);
            put_le32(out + 12u, h.payload_bytes);
            out_len = 16u;
            return true;

        case Mode1Framing::Compact: {
            const uint32_t blk_code = (h.block_id == 0u)
                                          ? 0u
                                          : ((h.block_id <= 0xFFu)
                                                 ? 1u
                                                 : ((h.block_id <= 0xFFFFu) ? 2u : 3u));
            const uint32_t pid_code = (h.packet_id <= 0xFFu)
                                          ? 0u
                                          : ((h.packet_id <= 0xFFFFu)
                                                 ? 1u
                                                 : ((h.packet_id <= 0xFFFFFFu) ? 2u : 3u));
            const uint32_t k_m1 = h.k - 1u;
            if (k_m1 > 0xFFFFFFu) {
                set_err(err, "Compact framing requires k <= 16,777,216");
                return false;
            }
            const uint32_t k_code = (k_m1 <= 0xFFu) ? 0u : ((k_m1 <= 0xFFFFu) ? 1u : 2u);
            const uint32_t s_m1 = h.payload_bytes - 1u;
            const uint32_t s_code = (s_m1 <= 0xFFu)
                                        ? 0u
                                        : ((s_m1 <= 0xFFFFu)
                                               ? 1u
                                               : ((s_m1 <= 0xFFFFFFu) ? 2u : 3u));
            out[0] = static_cast<uint8_t>(
                blk_code | (pid_code << 2u) | (k_code << 4u) | (s_code << 6u));
            size_t pos = 1u;
            auto put_var = [&](uint32_t v, size_t n) noexcept {
                for (size_t i = 0u; i < n; ++i) {
                    out[pos++] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
                }
            };
            const size_t blk_bytes = (blk_code == 3u) ? size_t{4u} : static_cast<size_t>(blk_code);
            put_var(h.block_id, blk_bytes);
            put_var(h.packet_id, static_cast<size_t>(pid_code) + 1u);
            put_var(k_m1, static_cast<size_t>(k_code) + 1u);
            put_var(s_m1, static_cast<size_t>(s_code) + 1u);
            out_len = pos;
            return true;
        }

        case Mode1Framing::Session4:
            if (h.block_id != 0u) {
                set_err(err, "session4 framing requires block_id == 0");
                return false;
            }
            put_le32(out, h.packet_id);
            out_len = 4u;
            return true;

        case Mode1Framing::Session6:
            if (h.block_id > 0xFFFFu) {
                set_err(err, "session6 framing requires block_id <= 65535");
                return false;
            }
            put_le16(out, static_cast<uint16_t>(h.block_id));
            put_le32(out + 2u, h.packet_id);
            out_len = 6u;
            return true;

        case Mode1Framing::Session8:
            put_le32(out, h.block_id);
            put_le32(out + 4u, h.packet_id);
            out_len = 8u;
            return true;
    }
    set_err(err, "Unknown Mode1Framing");
    return false;
}

[[nodiscard]] bool deserialize_competitor_mode1_header(Mode1Framing framing,
                                                       const uint8_t* src,
                                                       size_t len,
                                                       uint32_t session_block_id,
                                                       uint32_t session_k,
                                                       uint32_t session_s,
                                                       GenericMode1Header& out,
                                                       size_t& consumed,
                                                       std::string* err) {
    if (src == nullptr) {
        set_err(err, "Null Mode 1 datagram buffer");
        return false;
    }
    switch (framing) {
        case Mode1Framing::Legacy16:
            if (len < 16u) {
                set_err(err, "Truncated Legacy16 Mode 1 datagram");
                return false;
            }
            out.block_id = get_le32(src + 0u);
            out.packet_id = get_le32(src + 4u);
            out.k = get_le32(src + 8u);
            out.payload_bytes = get_le32(src + 12u);
            if (out.k == 0u || out.payload_bytes == 0u || out.payload_bytes > kMaxUdpPayloadBytes) {
                set_err(err, "Invalid Legacy16 Mode 1 header geometry (k == 0 or payload_bytes out of range)");
                return false;
            }
            consumed = 16u;
            return true;

        case Mode1Framing::Compact: {
            if (len < 4u) {
                set_err(err, "Truncated Compact Mode 1 datagram");
                return false;
            }
            const uint8_t tag = src[0];
            const uint32_t blk_code = static_cast<uint32_t>(tag & 0x03u);
            const uint32_t pid_code = static_cast<uint32_t>((tag >> 2u) & 0x03u);
            const uint32_t k_code = static_cast<uint32_t>((tag >> 4u) & 0x03u);
            const uint32_t s_code = static_cast<uint32_t>((tag >> 6u) & 0x03u);
            if (k_code == 3u) {
                set_err(err, "Invalid reserved k_code in Compact Mode 1 header");
                return false;
            }
            const size_t blk_bytes = (blk_code == 3u) ? size_t{4u} : static_cast<size_t>(blk_code);
            const size_t pid_bytes = static_cast<size_t>(pid_code) + 1u;
            const size_t k_bytes = static_cast<size_t>(k_code) + 1u;
            const size_t s_bytes = static_cast<size_t>(s_code) + 1u;
            const size_t need = 1u + blk_bytes + pid_bytes + k_bytes + s_bytes;
            if (len < need) {
                set_err(err, "Truncated Compact Mode 1 header bytes");
                return false;
            }
            size_t pos = 1u;
            auto get_var = [&](size_t n) noexcept -> uint32_t {
                uint32_t v = 0u;
                for (size_t i = 0u; i < n; ++i) {
                    v |= static_cast<uint32_t>(src[pos++]) << (i * 8u);
                }
                return v;
            };
            const uint32_t blk = get_var(blk_bytes);
            const uint32_t pid = get_var(pid_bytes);
            const uint32_t k_m1 = get_var(k_bytes);
            const uint32_t s_m1 = get_var(s_bytes);
            if ((blk_code == 1u && blk == 0u) ||
                (blk_code == 2u && blk < 0x100u) ||
                (blk_code == 3u && blk < 0x10000u) ||
                (pid_code == 1u && pid < 0x100u) ||
                (pid_code == 2u && pid < 0x10000u) ||
                (pid_code == 3u && pid < 0x1000000u) ||
                (k_code == 1u && k_m1 < 0x100u) ||
                (k_code == 2u && k_m1 < 0x10000u) ||
                (s_code == 1u && s_m1 < 0x100u) ||
                (s_code == 2u && s_m1 < 0x10000u) ||
                (s_code == 3u && s_m1 < 0x1000000u) ||
                s_m1 == std::numeric_limits<uint32_t>::max()) {
                set_err(err, "Non-canonical Compact Mode 1 header");
                return false;
            }
            out.block_id = blk;
            out.packet_id = pid;
            out.k = k_m1 + 1u;
            out.payload_bytes = s_m1 + 1u;
            consumed = need;
            return true;
        }

        case Mode1Framing::Session4:
            if (session_block_id != 0u) {
                set_err(err, "session4 framing requires session_block_id == 0");
                return false;
            }
            if (len < 4u) {
                set_err(err, "Truncated Session4 Mode 1 datagram");
                return false;
            }
            out.block_id = 0u;
            out.packet_id = get_le32(src);
            out.k = session_k;
            out.payload_bytes = session_s;
            consumed = 4u;
            return true;

        case Mode1Framing::Session6:
            if (session_block_id > 0xFFFFu) {
                set_err(err, "session6 framing requires session_block_id <= 65535");
                return false;
            }
            if (len < 6u) {
                set_err(err, "Truncated Session6 Mode 1 datagram");
                return false;
            }
            out.block_id = get_le16(src);
            out.packet_id = get_le32(src + 2u);
            out.k = session_k;
            out.payload_bytes = session_s;
            consumed = 6u;
            return true;

        case Mode1Framing::Session8:
            if (len < 8u) {
                set_err(err, "Truncated Session8 Mode 1 datagram");
                return false;
            }
            out.block_id = get_le32(src);
            out.packet_id = get_le32(src + 4u);
            out.k = session_k;
            out.payload_bytes = session_s;
            consumed = 8u;
            return true;
    }
    set_err(err, "Unknown Mode1Framing");
    return false;
}

// ============================================================================
// 1. Serval Mode 1 Adapter (cheetah-rateless FountainEncoder / FountainDecoder)
// ============================================================================

class ServalMode1Encoder final : public IMode1Encoder {
public:
    explicit ServalMode1Encoder(const Mode1Config& cfg) : cfg_(cfg) {
        cfg_.max_threads = std::max<uint32_t>(1u, cfg_.max_threads);
        fcfg_.max_parallel_threads = cfg_.max_threads;
        fcfg_.incremental_epoch_rebase = cfg_.incremental_epoch_rebase;
    }

    CodecStatus init(std::string* err) {
        const auto policy = to_serval_policy(cfg_.policy);
        const size_t ws_need = serval::FountainEncoder::required_workspace_bytes(
            cfg_.k, cfg_.packet_bytes, fcfg_, policy);
        const size_t scr_need = serval::FountainEncoder::required_emit_scratch_bytes(
            cfg_.k, cfg_.packet_bytes, fcfg_.max_parallel_threads, policy);
        if (ws_need == 0u || scr_need == 0u) {
            set_err(err, "Serval FountainEncoder workspace/scratch sizing failed");
            return CodecStatus::InvalidArgument;
        }
        if (!ws_.ensure(ws_need + 4096u) || !scr_.ensure(scr_need + 4096u)) {
            set_err(err, "Serval FountainEncoder workspace allocation failed");
            return CodecStatus::InternalError;
        }
        ws_bytes_ = static_cast<uint64_t>(ws_.capacity()) + static_cast<uint64_t>(scr_.capacity());
        const uint64_t expected64 = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        source_copy_.resize(static_cast<size_t>(expected64));
        src_ptrs_.resize(cfg_.k);
        return CodecStatus::Ok;
    }

    CodecStatus prepare_block(uint32_t block_id,
                              const uint8_t* block_data,
                              size_t block_bytes,
                              std::string* err) override {
        const uint64_t expected64 = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (block_data == nullptr || static_cast<uint64_t>(block_bytes) != expected64) {
            set_err(err, "ServalMode1Encoder::prepare_block size mismatch");
            return CodecStatus::InvalidArgument;
        }
        const CodecStatus fst = check_block_id_for_framing(cfg_.framing, block_id, err);
        if (fst != CodecStatus::Ok) {
            return fst;
        }

        std::memcpy(source_copy_.data(), block_data, static_cast<size_t>(expected64));
        for (uint32_t i = 0u; i < cfg_.k; ++i) {
            src_ptrs_[i] = source_copy_.data() + static_cast<size_t>(i) * cfg_.packet_bytes;
        }

        ws_.reset();
        const serval::Status st = enc_.reset(
            cfg_.k, cfg_.packet_bytes, ws_, fcfg_, to_serval_policy(cfg_.policy));
        if (st != serval::Status::Ok) {
            set_err(err, std::string("FountainEncoder::reset failed: ") + serval::status_string(st));
            return CodecStatus::InternalError;
        }
        const serval::Status est = enc_.encode_block(src_ptrs_.data());
        if (est != serval::Status::Ok) {
            set_err(err, std::string("FountainEncoder::encode_block failed: ") + serval::status_string(est));
            return CodecStatus::InternalError;
        }
        block_id_ = block_id;
        prepared_ = true;
        return CodecStatus::Ok;
    }

    CodecStatus emit_packet(uint32_t packet_id, Mode1WirePacket& out, std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        if (!prepared_) {
            set_err(err, "ServalMode1Encoder::emit_packet called before prepare_block");
            return CodecStatus::InvalidArgument;
        }
        if (!serval::FountainEncoder::is_valid_packet_id(cfg_.k, packet_id)) {
            set_err(err, "packet_id exceeds Serval 2^32 coordinate horizon");
            return CodecStatus::UnsupportedHorizon;
        }

        serval::FountainPacketHeader hdr{};
        if (!serval::FountainPacketHeader::make(block_id_, packet_id, cfg_.k, cfg_.packet_bytes, hdr)) {
            set_err(err, "FountainPacketHeader::make failed");
            return CodecStatus::InvalidArgument;
        }

        std::array<uint8_t, serval::FountainPacketHeader::kEncodedBytes> hdr_buf{};
        size_t hdr_len = 0u;
        serval::Status hst = serval::Status::Ok;
        switch (cfg_.framing) {
            case Mode1Framing::Legacy16:
                hdr.serialize(hdr_buf.data());
                hdr_len = serval::FountainPacketHeader::kEncodedBytes;
                break;
            case Mode1Framing::Compact:
                hst = hdr.serialize_compact(serval::ByteSpan(hdr_buf.data(), hdr_buf.size()), hdr_len);
                break;
            case Mode1Framing::Session4:
                hst = hdr.serialize_session_id4(serval::ByteSpan(hdr_buf.data(), hdr_buf.size()));
                hdr_len = serval::FountainPacketHeader::kSessionId4Bytes;
                break;
            case Mode1Framing::Session6:
                hst = hdr.serialize_session_blk16_id4(serval::ByteSpan(hdr_buf.data(), hdr_buf.size()));
                hdr_len = serval::FountainPacketHeader::kSessionBlk16Id4Bytes;
                break;
            case Mode1Framing::Session8:
                hst = hdr.serialize_session_blk32_id4(serval::ByteSpan(hdr_buf.data(), hdr_buf.size()));
                hdr_len = serval::FountainPacketHeader::kSessionBlk32Id4Bytes;
                break;
        }
        if (hst != serval::Status::Ok) {
            set_err(err, std::string("FountainPacketHeader serialize failed: ") + serval::status_string(hst));
            return CodecStatus::InvalidArgument;
        }

        const size_t wire_payload_len =
            serval::FountainEncoder::packet_wire_bytes(cfg_.packet_bytes, cfg_.k, packet_id);
        if (wire_payload_len == 0u || wire_payload_len > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "Encoded Serval datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        out.block_id = block_id_;
        out.packet_id = packet_id;
        out.is_repair = (packet_id >= cfg_.k);
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = static_cast<uint32_t>(wire_payload_len);
        out.datagram.resize(hdr_len + wire_payload_len);
        std::memcpy(out.datagram.data(), hdr_buf.data(), hdr_len);

        if (!out.is_repair) {
            std::memcpy(out.datagram.data() + hdr_len,
                        source_copy_.data() + static_cast<size_t>(packet_id) * cfg_.packet_bytes,
                        cfg_.packet_bytes);
        } else {
            const uint32_t repair_idx = packet_id - cfg_.k;
            scr_.reset();
            size_t written = 0u;
            const serval::Status est = enc_.emit_repair(
                repair_idx,
                serval::ByteSpan(out.datagram.data() + hdr_len, wire_payload_len),
                scr_,
                &written);
            if (est != serval::Status::Ok || written != wire_payload_len) {
                out.datagram.clear();
                set_err(err, std::string("FountainEncoder::emit_repair failed: ") + serval::status_string(est));
                return (est == serval::Status::CapacityExceeded) ? CodecStatus::UnsupportedHorizon
                                                                 : CodecStatus::InternalError;
            }
        }
        out.emit_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    const std::vector<uint8_t>& block_session_metadata() const noexcept override { return empty_meta_; }

    uint32_t max_packet_id() const noexcept override {
        const uint32_t max_rep = serval::FountainEncoder::max_repair_count(cfg_.k);
        const uint64_t m = static_cast<uint64_t>(cfg_.k) + static_cast<uint64_t>(max_rep) - 1u;
        return static_cast<uint32_t>(std::min<uint64_t>(m, std::numeric_limits<uint32_t>::max()));
    }

    uint64_t workspace_bytes() const noexcept override { return ws_bytes_; }
    bool workspace_bytes_exact() const noexcept override { return true; }
    const Mode1Config& config() const noexcept override { return cfg_; }
    std::string variant_name() const override {
        std::string name = std::string(mode1_policy_name(cfg_.policy)) + "/" + mode1_framing_name(cfg_.framing);
        if (cfg_.incremental_epoch_rebase) {
            name += "+inc_rebase";
        }
        return name;
    }

private:
    Mode1Config cfg_{};
    serval::FountainConfig fcfg_{};
    serval::FountainEncoder enc_{};
    serval::Workspace ws_{};
    serval::Workspace scr_{};
    uint64_t ws_bytes_ = 0u;
    std::vector<uint8_t> source_copy_;
    std::vector<const uint8_t*> src_ptrs_;
    std::vector<uint8_t> empty_meta_;
    uint32_t block_id_ = 0u;
    bool prepared_ = false;
};

class ServalMode1Decoder final : public IMode1Decoder {
public:
    explicit ServalMode1Decoder(const Mode1Config& cfg) : cfg_(cfg) {
        cfg_.max_threads = std::max<uint32_t>(1u, cfg_.max_threads);
        fcfg_.max_parallel_threads = cfg_.max_threads;
    }

    CodecStatus init(std::string* err) {
        const size_t ws_need = serval::FountainDecoder::required_workspace_bytes(
            cfg_.k, cfg_.packet_bytes, fcfg_, fcfg_.max_parallel_threads);
        if (ws_need == 0u) {
            set_err(err, "Serval FountainDecoder workspace sizing failed");
            return CodecStatus::InvalidArgument;
        }
        if (!ws_.ensure(ws_need + 4096u)) {
            set_err(err, "Serval FountainDecoder workspace allocation failed");
            return CodecStatus::InternalError;
        }
        ws_bytes_ = static_cast<uint64_t>(ws_.capacity());
        out_ptrs_.resize(cfg_.k);
        return CodecStatus::Ok;
    }

    CodecStatus reset_block(uint32_t block_id,
                            const uint8_t* /*session_metadata*/,
                            size_t /*session_metadata_bytes*/,
                            std::string* err) override {
        const CodecStatus fst = check_block_id_for_framing(cfg_.framing, block_id, err);
        if (fst != CodecStatus::Ok) {
            return fst;
        }
        const auto t0 = CpuClock::now();
        ws_.reset();
        const serval::Status st = dec_.reset(cfg_.k, cfg_.packet_bytes, ws_, fcfg_);
        if (st != serval::Status::Ok) {
            set_err(err, std::string("FountainDecoder::reset failed: ") + serval::status_string(st));
            return CodecStatus::InternalError;
        }
        block_id_ = block_id;
        unique_received_ = 0u;
        decode_attempts_ = 0u;
        ready_ = false;
        recovered_cached_ = false;
        active_regime_ = "None";
        active_tier_ = 0u;
        const double r_us = elapsed_us(t0, CpuClock::now());
        reset_block_us_ = r_us;
        solve_us_ = 0.0;
        total_decode_cpu_us_ = r_us;
        return CodecStatus::Ok;
    }

    CodecStatus feed_datagram(const uint8_t* datagram,
                              size_t datagram_bytes,
                              Mode1FeedResult& out,
                              std::string* err) override {
        ScopedAccumCpuTimer cpu_timer(total_decode_cpu_us_);
        out = {};
        serval::FountainPacketHeader hdr{};
        size_t hdr_len = 0u;
        size_t rem = 0u;
        const CodecStatus pst = parse_and_validate_datagram(
            datagram, datagram_bytes, hdr, hdr_len, rem, err);
        if (pst == CodecStatus::StaleBlock) {
            out.block_id = hdr.block_id;
            out.packet_id = hdr.packet_id;
            out.header_bytes = static_cast<uint32_t>(hdr_len);
            out.payload_wire_bytes = static_cast<uint32_t>(rem);
            out.ready_to_recover = ready_;
            out.status = CodecStatus::StaleBlock;
            return out.status;
        }
        if (pst != CodecStatus::Ok) {
            out.status = pst;
            return out.status;
        }

        out.block_id = hdr.block_id;
        out.packet_id = hdr.packet_id;
        out.is_repair = (hdr.packet_id >= cfg_.k);
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = static_cast<uint32_t>(rem);

        if (ready_) {
            out.accepted = false;
            out.ready_to_recover = true;
            out.status = CodecStatus::Ok;
            return CodecStatus::Ok;
        }

        const serval::Status ast = dec_.add_packet(
            hdr.packet_id, serval::ConstByteSpan(datagram + hdr_len, rem));

        if (ast == serval::Status::DuplicatePacket) {
            out.accepted = false;
            out.ready_to_recover = dec_.can_decode();
            out.status = CodecStatus::DuplicatePacket;
            return out.status;
        }
        if (ast == serval::Status::CapacityExceeded) {
            set_err(err, "packet_id exceeds Serval horizon");
            out.status = CodecStatus::UnsupportedHorizon;
            return out.status;
        }
        if (ast != serval::Status::Ok) {
            set_err(err, std::string("FountainDecoder::add_packet failed: ") + serval::status_string(ast));
            out.status = CodecStatus::InternalError;
            return out.status;
        }

        unique_received_++;
        ready_ = dec_.can_decode();
        out.accepted = true;
        out.ready_to_recover = ready_;
        out.status = ready_ ? CodecStatus::Ok : CodecStatus::NeedMore;
        return out.status;
    }

    CodecStatus verify_extra_datagram(const uint8_t* datagram,
                                      size_t datagram_bytes,
                                      Mode1VerifyExtraResult& out,
                                      std::string* err) override {
        out = {};
        ScopedAccumCpuTimer cpu_timer(out.verify_cpu_us);
        serval::FountainPacketHeader hdr{};
        size_t hdr_len = 0u;
        size_t rem = 0u;
        const CodecStatus pst = parse_and_validate_datagram(
            datagram, datagram_bytes, hdr, hdr_len, rem, err);
        if (pst == CodecStatus::StaleBlock) {
            out.block_id = hdr.block_id;
            out.packet_id = hdr.packet_id;
            out.header_bytes = static_cast<uint32_t>(hdr_len);
            out.payload_wire_bytes = static_cast<uint32_t>(rem);
            out.status = CodecStatus::StaleBlock;
            return out.status;
        }
        if (pst != CodecStatus::Ok) {
            out.status = pst;
            return out.status;
        }

        out.block_id = hdr.block_id;
        out.packet_id = hdr.packet_id;
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = static_cast<uint32_t>(rem);

        if (!ready_) {
            set_err(err, "ServalMode1Decoder::verify_extra_datagram called before K unique packets received");
            out.status = CodecStatus::NeedMore;
            return out.status;
        }

        if (!verify_scr_ready_) {
            const size_t vscr_need = serval::FountainDecoder::required_verify_extra_scratch_bytes(
                cfg_.k, cfg_.packet_bytes, fcfg_, fcfg_.max_parallel_threads);
            if (vscr_need == 0u || vscr_need > std::numeric_limits<size_t>::max() - 4096u) {
                set_err(err, "Serval FountainDecoder verify_extra_packet scratch sizing failed");
                out.status = CodecStatus::InternalError;
                return out.status;
            }
            if (!verify_scr_.ensure(vscr_need + 4096u)) {
                set_err(err, "Serval FountainDecoder verify_extra_packet scratch allocation failed");
                out.status = CodecStatus::InternalError;
                return out.status;
            }
            ws_bytes_ += static_cast<uint64_t>(verify_scr_.capacity());
            verify_scr_ready_ = true;
        }

        verify_scr_.reset();
        // Preflight errors leave `consistent` untouched; only algebraic syndrome mismatch flips it to false.
        bool consistent = true;
        const serval::Status vst = dec_.verify_extra_packet(
            hdr.packet_id,
            serval::ConstByteSpan(datagram + hdr_len, rem),
            verify_scr_,
            &consistent);

        if (vst == serval::Status::Ok) {
            out.syndrome_evaluated = true;
            out.consistent = consistent;
            out.status = consistent ? CodecStatus::Ok : CodecStatus::InternalError;
            return out.status;
        }
        if (vst == serval::Status::InvalidArgument && !consistent) {
            out.syndrome_evaluated = true;
            out.consistent = false;
            set_err(err, "Wave D 7.4a barycentric syndrome mismatch: wire corruption detected");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }
        if (vst == serval::Status::DuplicatePacket) {
            out.consistent = false;
            out.status = CodecStatus::DuplicatePacket;
            return out.status;
        }
        if (vst == serval::Status::CapacityExceeded) {
            out.consistent = false;
            set_err(err, "packet_id exceeds Serval horizon");
            out.status = CodecStatus::UnsupportedHorizon;
            return out.status;
        }
        out.consistent = false;
        set_err(err, std::string("FountainDecoder::verify_extra_packet failed: ") + serval::status_string(vst));
        out.status = CodecStatus::InternalError;
        return out.status;
    }

    CodecStatus recover_block(uint8_t* out_block, size_t out_block_bytes, std::string* err) override {
        const uint64_t expected64 = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (!ready_) {
            set_err(err, "ServalMode1Decoder::recover_block called before K unique packets received");
            return CodecStatus::NeedMore;
        }
        if (out_block == nullptr || static_cast<uint64_t>(out_block_bytes) < expected64) {
            set_err(err, "Output block buffer too small");
            return CodecStatus::InvalidArgument;
        }
        if (recovered_cached_) {
            std::memcpy(out_block, recovered_cache_.data(), static_cast<size_t>(expected64));
            return CodecStatus::Ok;
        }

        const auto t_total0 = CpuClock::now();
        recovered_cache_.resize(static_cast<size_t>(expected64));
        for (uint32_t i = 0u; i < cfg_.k; ++i) {
            out_ptrs_[i] = recovered_cache_.data() + static_cast<size_t>(i) * cfg_.packet_bytes;
        }

        const auto t_solve0 = CpuClock::now();
        const serval::Status st = dec_.decode(out_ptrs_.data());
        const auto t_solve1 = CpuClock::now();
        solve_us_ += elapsed_us(t_solve0, t_solve1);
        decode_attempts_++;

        if (st != serval::Status::Ok) {
            total_decode_cpu_us_ += elapsed_us(t_total0, CpuClock::now());
            set_err(err, std::string("FountainDecoder::decode failed: ") + serval::status_string(st));
            return CodecStatus::InternalError;
        }

        const auto& stats = dec_.last_stats();
        active_regime_ = serval::fountain_regime_name(stats.regime);
        switch (stats.active_tier) {
            case serval::Tier::Tier8:  active_tier_ = 8u; break;
            case serval::Tier::Tier16: active_tier_ = 16u; break;
            case serval::Tier::Tier32: active_tier_ = 32u; break;
        }
        recovered_cached_ = true;
        std::memcpy(out_block, recovered_cache_.data(), static_cast<size_t>(expected64));
        total_decode_cpu_us_ += elapsed_us(t_total0, CpuClock::now());
        return CodecStatus::Ok;
    }

    bool is_ready() const noexcept override { return ready_; }

    Mode1DecodeMetrics metrics() const override {
        Mode1DecodeMetrics m{};
        m.codec_name = "serval";
        m.variant_name = std::string(mode1_policy_name(cfg_.policy)) + "/" + mode1_framing_name(cfg_.framing);
        m.active_regime = active_regime_;
        m.active_tier = active_tier_;
        m.unique_packets_received = unique_received_;
        m.extra_packets_above_k = (unique_received_ > cfg_.k) ? (unique_received_ - cfg_.k) : 0u;
        m.decode_attempts = decode_attempts_;
        m.reset_block_us = reset_block_us_;
        m.solve_us = solve_us_;
        m.total_decode_cpu_us = total_decode_cpu_us_;
        m.decoder_workspace_bytes = ws_bytes_;
        m.workspace_bytes_exact = true;
        m.session_descriptor_bytes = 0u;
        return m;
    }

    uint64_t workspace_bytes() const noexcept override { return ws_bytes_; }
    bool workspace_bytes_exact() const noexcept override { return true; }
    const Mode1Config& config() const noexcept override { return cfg_; }

private:
    CodecStatus parse_and_validate_datagram(const uint8_t* datagram,
                                            size_t datagram_bytes,
                                            serval::FountainPacketHeader& hdr,
                                            size_t& hdr_len,
                                            size_t& rem,
                                            std::string* err) const {
        if (datagram == nullptr || datagram_bytes == 0u) {
            set_err(err, "Empty Mode 1 datagram");
            return CodecStatus::InvalidArgument;
        }
        serval::Status hst = serval::Status::Ok;
        const serval::ConstByteSpan in(datagram, datagram_bytes);
        switch (cfg_.framing) {
            case Mode1Framing::Legacy16:
                if (!serval::FountainPacketHeader::deserialize(in, hdr)) {
                    hst = serval::Status::InvalidSize;
                } else {
                    hdr_len = serval::FountainPacketHeader::kEncodedBytes;
                }
                break;
            case Mode1Framing::Compact:
                hst = serval::FountainPacketHeader::deserialize_compact(in, hdr, hdr_len);
                break;
            case Mode1Framing::Session4:
                hst = serval::FountainPacketHeader::deserialize_session_id4(
                    in, block_id_, cfg_.k, cfg_.packet_bytes, hdr);
                hdr_len = serval::FountainPacketHeader::kSessionId4Bytes;
                break;
            case Mode1Framing::Session6:
                hst = serval::FountainPacketHeader::deserialize_session_blk16_id4(
                    in, cfg_.k, cfg_.packet_bytes, hdr);
                hdr_len = serval::FountainPacketHeader::kSessionBlk16Id4Bytes;
                break;
            case Mode1Framing::Session8:
                hst = serval::FountainPacketHeader::deserialize_session_blk32_id4(
                    in, cfg_.k, cfg_.packet_bytes, hdr);
                hdr_len = serval::FountainPacketHeader::kSessionBlk32Id4Bytes;
                break;
        }
        if (hst != serval::Status::Ok) {
            set_err(err, std::string("FountainPacketHeader deserialize failed: ") + serval::status_string(hst));
            return CodecStatus::InvalidArgument;
        }
        if (!hdr.validate()) {
            set_err(err, "Malformed Serval Mode 1 packet header");
            return CodecStatus::InvalidArgument;
        }
        rem = datagram_bytes - hdr_len;
        const size_t expected_wire =
            serval::FountainEncoder::packet_wire_bytes(hdr.payload_bytes, hdr.k, hdr.packet_id);
        if (expected_wire == 0u || rem != expected_wire) {
            set_err(err, "Serval Mode 1 datagram payload size mismatch");
            return CodecStatus::InvalidArgument;
        }
        if (hdr.block_id != block_id_ || hdr.k != cfg_.k || hdr.payload_bytes != cfg_.packet_bytes) {
            return CodecStatus::StaleBlock;
        }
        return CodecStatus::Ok;
    }

    Mode1Config cfg_{};
    serval::FountainConfig fcfg_{};
    serval::FountainDecoder dec_{};
    serval::Workspace ws_{};
    serval::Workspace verify_scr_{};
    bool verify_scr_ready_ = false;
    uint64_t ws_bytes_ = 0u;
    std::vector<uint8_t*> out_ptrs_;
    uint32_t block_id_ = 0u;
    uint32_t unique_received_ = 0u;
    uint32_t decode_attempts_ = 0u;
    double reset_block_us_ = 0.0;
    double solve_us_ = 0.0;
    double total_decode_cpu_us_ = 0.0;
    bool ready_ = false;
    bool recovered_cached_ = false;
    std::vector<uint8_t> recovered_cache_;
    std::string active_regime_ = "None";
    uint32_t active_tier_ = 0u;
};

// ============================================================================
// 2. Wirehair V1 & V2 Adapters (Optional Competitor)
// ============================================================================

#if SERVAL_SIM_HAS_WIREHAIR

constexpr uint32_t kWirehairMinK = 2u;
constexpr uint32_t kWirehairMaxK = 64000u;

bool ensure_wirehair_init(std::string* err) {
    static std::once_flag once;
    static WirehairResult init_res = Wirehair_Error;
    std::call_once(once, []() {
        init_res = wirehair_init();
    });
    if (init_res != Wirehair_Success) {
        set_err(err, std::string("wirehair_init() failed: ") + wirehair_result_string(init_res));
        return false;
    }
    return true;
}

class WirehairV1Mode1Encoder final : public IMode1Encoder {
public:
    explicit WirehairV1Mode1Encoder(const Mode1Config& cfg) : cfg_(cfg) {}
    ~WirehairV1Mode1Encoder() override {
        if (enc_ != nullptr) {
            wirehair_free(enc_);
            enc_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        if (!ensure_wirehair_init(err)) {
            return CodecStatus::InternalError;
        }
        const size_t sz = static_cast<size_t>(block_total_bytes_u64(cfg_.k, cfg_.packet_bytes));
        source_buf_[0].resize(sz);
        source_buf_[1].resize(sz);
        return CodecStatus::Ok;
    }

    CodecStatus prepare_block(uint32_t block_id,
                              const uint8_t* block_data,
                              size_t block_bytes,
                              std::string* err) override {
        const uint64_t expected64 = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (block_data == nullptr || static_cast<uint64_t>(block_bytes) != expected64) {
            set_err(err, "WirehairV1Mode1Encoder::prepare_block size mismatch");
            return CodecStatus::InvalidArgument;
        }
        const CodecStatus fst = check_block_id_for_framing(cfg_.framing, block_id, err);
        if (fst != CodecStatus::Ok) {
            return fst;
        }
        // Double-buffer staging: keep source_buf_[active_buf_] immutable while prior enc_ is reused.
        const size_t next_buf = 1u - active_buf_;
        std::memcpy(source_buf_[next_buf].data(), block_data, static_cast<size_t>(expected64));
        WirehairCodec prev = enc_;
        enc_ = nullptr;
        const WirehairResult r = wirehair_encoder_create_ex(
            prev, source_buf_[next_buf].data(), expected64, cfg_.packet_bytes, &enc_);
        if (r != Wirehair_Success || enc_ == nullptr) {
            prepared_ = false;
            set_err(err, std::string("wirehair_encoder_create_ex failed: ") + wirehair_result_string(r));
            return CodecStatus::InternalError;
        }
        active_buf_ = next_buf;
        block_id_ = block_id;
        prepared_ = true;
        return CodecStatus::Ok;
    }

    CodecStatus emit_packet(uint32_t packet_id, Mode1WirePacket& out, std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        if (!prepared_ || enc_ == nullptr) {
            set_err(err, "WirehairV1Mode1Encoder::emit_packet called before prepare_block");
            return CodecStatus::InvalidArgument;
        }
        uint8_t hdr_buf[16]{};
        size_t hdr_len = 0u;
        GenericMode1Header h{block_id_, packet_id, cfg_.k, cfg_.packet_bytes};
        if (!serialize_competitor_mode1_header(cfg_.framing, h, hdr_buf, hdr_len, err)) {
            return CodecStatus::UnsupportedFraming;
        }
        if (cfg_.packet_bytes > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "Wirehair V1 datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        out.block_id = block_id_;
        out.packet_id = packet_id;
        out.is_repair = (packet_id >= cfg_.k);
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = cfg_.packet_bytes;
        out.datagram.resize(hdr_len + cfg_.packet_bytes);
        std::memcpy(out.datagram.data(), hdr_buf, hdr_len);

        uint32_t written = 0u;
        const WirehairResult r = wirehair_encode(
            enc_, packet_id, out.datagram.data() + hdr_len, cfg_.packet_bytes, &written);
        if (r != Wirehair_Success || written != cfg_.packet_bytes) {
            out.datagram.clear();
            set_err(err, std::string("wirehair_encode failed: ") + wirehair_result_string(r));
            return CodecStatus::InternalError;
        }
        out.emit_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    const std::vector<uint8_t>& block_session_metadata() const noexcept override { return empty_meta_; }
    uint32_t max_packet_id() const noexcept override { return std::numeric_limits<uint32_t>::max(); }
    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode1Config& config() const noexcept override { return cfg_; }
    std::string variant_name() const override {
        return std::string("v1/") + mode1_framing_name(cfg_.framing);
    }

private:
    Mode1Config cfg_{};
    WirehairCodec enc_ = nullptr;
    std::vector<uint8_t> source_buf_[2];
    size_t active_buf_ = 0u;
    std::vector<uint8_t> empty_meta_;
    uint32_t block_id_ = 0u;
    bool prepared_ = false;
};

class WirehairV1Mode1Decoder final : public IMode1Decoder {
public:
    explicit WirehairV1Mode1Decoder(const Mode1Config& cfg) : cfg_(cfg) {}
    ~WirehairV1Mode1Decoder() override {
        if (dec_ != nullptr) {
            wirehair_free(dec_);
            dec_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        if (!ensure_wirehair_init(err)) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    CodecStatus reset_block(uint32_t block_id,
                            const uint8_t* /*session_metadata*/,
                            size_t /*session_metadata_bytes*/,
                            std::string* err) override {
        const CodecStatus fst = check_block_id_for_framing(cfg_.framing, block_id, err);
        if (fst != CodecStatus::Ok) {
            return fst;
        }
        const auto t0 = CpuClock::now();
        const uint64_t msg_bytes = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        WirehairCodec prev = dec_;
        dec_ = nullptr;
        const WirehairResult r = wirehair_decoder_create_ex(prev, msg_bytes, cfg_.packet_bytes, &dec_);
        if (r != Wirehair_Success || dec_ == nullptr) {
            set_err(err, std::string("wirehair_decoder_create_ex failed: ") + wirehair_result_string(r));
            return CodecStatus::InternalError;
        }
        block_id_ = block_id;
        seen_ids_.clear();
        seen_ids_.reserve(static_cast<size_t>(cfg_.k) + 32u);
        unique_received_ = 0u;
        decode_attempts_ = 0u;
        ready_ = false;
        recovered_cached_ = false;
        const double r_us = elapsed_us(t0, CpuClock::now());
        reset_block_us_ = r_us;
        solve_us_ = 0.0;
        total_decode_cpu_us_ = r_us;
        return CodecStatus::Ok;
    }

    CodecStatus feed_datagram(const uint8_t* datagram,
                              size_t datagram_bytes,
                              Mode1FeedResult& out,
                              std::string* err) override {
        ScopedAccumCpuTimer cpu_timer(total_decode_cpu_us_);
        out = {};
        if (dec_ == nullptr || datagram == nullptr || datagram_bytes == 0u) {
            set_err(err, "WirehairV1Mode1Decoder invalid state/input");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }

        GenericMode1Header h{};
        size_t hdr_len = 0u;
        if (!deserialize_competitor_mode1_header(
                cfg_.framing, datagram, datagram_bytes, block_id_, cfg_.k, cfg_.packet_bytes, h, hdr_len, err)) {
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }
        const size_t rem = datagram_bytes - hdr_len;
        if (h.k == 0u || h.payload_bytes == 0u || rem != h.payload_bytes) {
            set_err(err, "Wirehair V1 datagram payload size mismatch");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }
        if (h.block_id != block_id_ || h.k != cfg_.k || h.payload_bytes != cfg_.packet_bytes) {
            out.block_id = h.block_id;
            out.packet_id = h.packet_id;
            out.header_bytes = static_cast<uint32_t>(hdr_len);
            out.payload_wire_bytes = static_cast<uint32_t>(rem);
            out.ready_to_recover = ready_;
            out.status = CodecStatus::StaleBlock;
            return out.status;
        }

        out.block_id = h.block_id;
        out.packet_id = h.packet_id;
        out.is_repair = (h.packet_id >= cfg_.k);
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = static_cast<uint32_t>(rem);

        if (ready_) {
            out.accepted = false;
            out.ready_to_recover = true;
            out.status = CodecStatus::Ok;
            return CodecStatus::Ok;
        }
        if (!seen_ids_.insert(h.packet_id).second) {
            out.accepted = false;
            out.ready_to_recover = false;
            out.status = CodecStatus::DuplicatePacket;
            return CodecStatus::DuplicatePacket;
        }

        const bool timing_solve = (unique_received_ + 1u >= cfg_.k);
        const auto ts0 = timing_solve ? CpuClock::now() : CpuClock::time_point{};
        const WirehairResult r = wirehair_decode(dec_, h.packet_id, datagram + hdr_len, cfg_.packet_bytes);
        if (timing_solve) {
            solve_us_ += elapsed_us(ts0, CpuClock::now());
            decode_attempts_++;
        }
        unique_received_++;

        if (r == Wirehair_Success) {
            ready_ = true;
            out.accepted = true;
            out.ready_to_recover = true;
            out.status = CodecStatus::Ok;
            return CodecStatus::Ok;
        }
        if (r == Wirehair_NeedMore) {
            out.accepted = true;
            out.ready_to_recover = false;
            out.status = CodecStatus::NeedMore;
            return CodecStatus::NeedMore;
        }
        set_err(err, std::string("wirehair_decode failed: ") + wirehair_result_string(r));
        out.status = CodecStatus::InternalError;
        return CodecStatus::InternalError;
    }

    CodecStatus recover_block(uint8_t* out_block, size_t out_block_bytes, std::string* err) override {
        const uint64_t msg_bytes = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (!ready_) {
            set_err(err, "WirehairV1Mode1Decoder::recover_block called before decode ready");
            return CodecStatus::NeedMore;
        }
        if (out_block == nullptr || static_cast<uint64_t>(out_block_bytes) < msg_bytes) {
            set_err(err, "Output block buffer too small");
            return CodecStatus::InvalidArgument;
        }
        if (recovered_cached_) {
            std::memcpy(out_block, recovered_cache_.data(), static_cast<size_t>(msg_bytes));
            return CodecStatus::Ok;
        }
        const auto t_total0 = CpuClock::now();
        recovered_cache_.resize(static_cast<size_t>(msg_bytes));
        const auto ts0 = CpuClock::now();
        const WirehairResult r = wirehair_recover(dec_, recovered_cache_.data(), msg_bytes);
        const auto ts1 = CpuClock::now();
        solve_us_ += elapsed_us(ts0, ts1);
        if (r != Wirehair_Success) {
            total_decode_cpu_us_ += elapsed_us(t_total0, CpuClock::now());
            set_err(err, std::string("wirehair_recover failed: ") + wirehair_result_string(r));
            return CodecStatus::InternalError;
        }
        recovered_cached_ = true;
        std::memcpy(out_block, recovered_cache_.data(), static_cast<size_t>(msg_bytes));
        total_decode_cpu_us_ += elapsed_us(t_total0, CpuClock::now());
        return CodecStatus::Ok;
    }

    bool is_ready() const noexcept override { return ready_; }

    Mode1DecodeMetrics metrics() const override {
        Mode1DecodeMetrics m{};
        m.codec_name = "wirehair";
        m.variant_name = std::string("v1/") + mode1_framing_name(cfg_.framing);
        m.active_regime = "WirehairV1";
        m.active_tier = 8u;
        m.unique_packets_received = unique_received_;
        m.extra_packets_above_k = (unique_received_ > cfg_.k) ? (unique_received_ - cfg_.k) : 0u;
        m.decode_attempts = decode_attempts_;
        m.reset_block_us = reset_block_us_;
        m.solve_us = solve_us_;
        m.total_decode_cpu_us = total_decode_cpu_us_;
        m.decoder_workspace_bytes = 0u;
        m.workspace_bytes_exact = false;
        m.session_descriptor_bytes = 0u;
        return m;
    }

    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode1Config& config() const noexcept override { return cfg_; }

private:
    Mode1Config cfg_{};
    WirehairCodec dec_ = nullptr;
    std::unordered_set<uint32_t> seen_ids_;
    uint32_t block_id_ = 0u;
    uint32_t unique_received_ = 0u;
    uint32_t decode_attempts_ = 0u;
    double reset_block_us_ = 0.0;
    double solve_us_ = 0.0;
    double total_decode_cpu_us_ = 0.0;
    bool ready_ = false;
    bool recovered_cached_ = false;
    std::vector<uint8_t> recovered_cache_;
};

class WirehairV2Mode1Encoder final : public IMode1Encoder {
public:
    explicit WirehairV2Mode1Encoder(const Mode1Config& cfg) : cfg_(cfg) {}
    ~WirehairV2Mode1Encoder() override {
        if (enc_ != nullptr) {
            wirehair_v2_free(enc_);
            enc_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        if (!ensure_wirehair_init(err)) {
            return CodecStatus::InternalError;
        }
        source_copy_.resize(static_cast<size_t>(block_total_bytes_u64(cfg_.k, cfg_.packet_bytes)));
        session_meta_.assign(WIREHAIR_V2_PROFILE_SERIALIZED_BYTES, 0u);
        return CodecStatus::Ok;
    }

    CodecStatus prepare_block(uint32_t block_id,
                              const uint8_t* block_data,
                              size_t block_bytes,
                              std::string* err) override {
        const uint64_t expected64 = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (block_data == nullptr || static_cast<uint64_t>(block_bytes) != expected64) {
            set_err(err, "WirehairV2Mode1Encoder::prepare_block size mismatch");
            return CodecStatus::InvalidArgument;
        }
        const CodecStatus fst = check_block_id_for_framing(cfg_.framing, block_id, err);
        if (fst != CodecStatus::Ok) {
            return fst;
        }
        if (enc_ != nullptr) {
            wirehair_v2_free(enc_);
            enc_ = nullptr;
        }
        std::memcpy(source_copy_.data(), block_data, static_cast<size_t>(expected64));

        WirehairV2EncoderOptions opts = WIREHAIR_V2_ENCODER_OPTIONS_INIT;
        opts.source_policy = WirehairV2EncoderSource_BorrowedImmutable;
        uint32_t profile_bytes = 0u;
        const WirehairV2Result r = wirehair_v2_encoder_create_with_options(
            source_copy_.data(),
            expected64,
            cfg_.packet_bytes,
            &opts,
            session_meta_.data(),
            static_cast<uint32_t>(session_meta_.size()),
            &profile_bytes,
            &enc_);
        if (r != WirehairV2_Success || enc_ == nullptr ||
            profile_bytes != WIREHAIR_V2_PROFILE_SERIALIZED_BYTES) {
            prepared_ = false;
            set_err(err, std::string("wirehair_v2_encoder_create_with_options failed: ") +
                             wirehair_v2_result_string(r));
            return CodecStatus::InternalError;
        }
        block_id_ = block_id;
        prepared_ = true;
        return CodecStatus::Ok;
    }

    CodecStatus emit_packet(uint32_t packet_id, Mode1WirePacket& out, std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        if (!prepared_ || enc_ == nullptr) {
            set_err(err, "WirehairV2Mode1Encoder::emit_packet called before prepare_block");
            return CodecStatus::InvalidArgument;
        }
        uint8_t hdr_buf[16]{};
        size_t hdr_len = 0u;
        GenericMode1Header h{block_id_, packet_id, cfg_.k, cfg_.packet_bytes};
        if (!serialize_competitor_mode1_header(cfg_.framing, h, hdr_buf, hdr_len, err)) {
            return CodecStatus::UnsupportedFraming;
        }
        if (cfg_.packet_bytes > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "Wirehair V2 datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        out.block_id = block_id_;
        out.packet_id = packet_id;
        out.is_repair = (packet_id >= cfg_.k);
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = cfg_.packet_bytes;
        out.datagram.resize(hdr_len + cfg_.packet_bytes);
        std::memcpy(out.datagram.data(), hdr_buf, hdr_len);

        uint32_t written = 0u;
        const WirehairV2Result r = wirehair_v2_encode(
            enc_, packet_id, out.datagram.data() + hdr_len, cfg_.packet_bytes, &written);
        if (r != WirehairV2_Success || written != cfg_.packet_bytes) {
            out.datagram.clear();
            set_err(err, std::string("wirehair_v2_encode failed: ") + wirehair_v2_result_string(r));
            return CodecStatus::InternalError;
        }
        out.emit_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    const std::vector<uint8_t>& block_session_metadata() const noexcept override { return session_meta_; }
    uint32_t max_packet_id() const noexcept override { return std::numeric_limits<uint32_t>::max(); }
    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode1Config& config() const noexcept override { return cfg_; }
    std::string variant_name() const override {
        return std::string("v2_borrowed/") + mode1_framing_name(cfg_.framing);
    }

private:
    Mode1Config cfg_{};
    WirehairV2Codec enc_ = nullptr;
    std::vector<uint8_t> source_copy_;
    std::vector<uint8_t> session_meta_;
    uint32_t block_id_ = 0u;
    bool prepared_ = false;
};

class WirehairV2Mode1Decoder final : public IMode1Decoder {
public:
    explicit WirehairV2Mode1Decoder(const Mode1Config& cfg) : cfg_(cfg) {}
    ~WirehairV2Mode1Decoder() override {
        if (dec_ != nullptr) {
            wirehair_v2_free(dec_);
            dec_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        if (!ensure_wirehair_init(err)) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    CodecStatus reset_block(uint32_t block_id,
                            const uint8_t* session_metadata,
                            size_t session_metadata_bytes,
                            std::string* err) override {
        const CodecStatus fst = check_block_id_for_framing(cfg_.framing, block_id, err);
        if (fst != CodecStatus::Ok) {
            return fst;
        }
        if (session_metadata == nullptr ||
            session_metadata_bytes != WIREHAIR_V2_PROFILE_SERIALIZED_BYTES) {
            set_err(err, "WirehairV2Mode1Decoder requires 32-byte serialized WirehairV2Profile metadata");
            return CodecStatus::InvalidArgument;
        }
        const auto t0 = CpuClock::now();
        WirehairV2Profile parsed_profile{};
        const WirehairV2Result pr = wirehair_v2_profile_deserialize(
            session_metadata, static_cast<uint32_t>(session_metadata_bytes), &parsed_profile);
        const uint64_t expected_msg_bytes = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (pr != WirehairV2_Success ||
            parsed_profile.message_bytes != expected_msg_bytes ||
            parsed_profile.block_bytes != cfg_.packet_bytes) {
            set_err(err, "WirehairV2Profile descriptor validation/dimension mismatch");
            return CodecStatus::InvalidArgument;
        }
        if (dec_ != nullptr) {
            wirehair_v2_free(dec_);
            dec_ = nullptr;
        }
        const WirehairV2Result r = wirehair_v2_decoder_create(
            session_metadata, static_cast<uint32_t>(session_metadata_bytes), &dec_);
        if (r != WirehairV2_Success || dec_ == nullptr) {
            set_err(err, std::string("wirehair_v2_decoder_create failed: ") + wirehair_v2_result_string(r));
            return CodecStatus::InternalError;
        }
        block_id_ = block_id;
        seen_ids_.clear();
        seen_ids_.reserve(static_cast<size_t>(cfg_.k) + 32u);
        unique_received_ = 0u;
        decode_attempts_ = 0u;
        ready_ = false;
        recovered_cached_ = false;
        const double r_us = elapsed_us(t0, CpuClock::now());
        reset_block_us_ = r_us;
        solve_us_ = 0.0;
        total_decode_cpu_us_ = r_us;
        return CodecStatus::Ok;
    }

    CodecStatus feed_datagram(const uint8_t* datagram,
                              size_t datagram_bytes,
                              Mode1FeedResult& out,
                              std::string* err) override {
        ScopedAccumCpuTimer cpu_timer(total_decode_cpu_us_);
        out = {};
        if (dec_ == nullptr || datagram == nullptr || datagram_bytes == 0u) {
            set_err(err, "WirehairV2Mode1Decoder invalid state/input");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }

        GenericMode1Header h{};
        size_t hdr_len = 0u;
        if (!deserialize_competitor_mode1_header(
                cfg_.framing, datagram, datagram_bytes, block_id_, cfg_.k, cfg_.packet_bytes, h, hdr_len, err)) {
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }
        const size_t rem = datagram_bytes - hdr_len;
        if (h.k == 0u || h.payload_bytes == 0u || rem != h.payload_bytes) {
            set_err(err, "Wirehair V2 datagram payload size mismatch");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }
        if (h.block_id != block_id_ || h.k != cfg_.k || h.payload_bytes != cfg_.packet_bytes) {
            out.block_id = h.block_id;
            out.packet_id = h.packet_id;
            out.header_bytes = static_cast<uint32_t>(hdr_len);
            out.payload_wire_bytes = static_cast<uint32_t>(rem);
            out.ready_to_recover = ready_;
            out.status = CodecStatus::StaleBlock;
            return out.status;
        }

        out.block_id = h.block_id;
        out.packet_id = h.packet_id;
        out.is_repair = (h.packet_id >= cfg_.k);
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = static_cast<uint32_t>(rem);

        if (ready_) {
            out.accepted = false;
            out.ready_to_recover = true;
            out.status = CodecStatus::Ok;
            return CodecStatus::Ok;
        }
        if (!seen_ids_.insert(h.packet_id).second) {
            out.accepted = false;
            out.ready_to_recover = false;
            out.status = CodecStatus::DuplicatePacket;
            return CodecStatus::DuplicatePacket;
        }

        const bool timing_solve = (unique_received_ + 1u >= cfg_.k);
        const auto ts0 = timing_solve ? CpuClock::now() : CpuClock::time_point{};
        const WirehairV2Result r = wirehair_v2_decode(dec_, h.packet_id, datagram + hdr_len, cfg_.packet_bytes);
        if (timing_solve) {
            solve_us_ += elapsed_us(ts0, CpuClock::now());
            decode_attempts_++;
        }
        unique_received_++;

        if (r == WirehairV2_Success) {
            ready_ = true;
            out.accepted = true;
            out.ready_to_recover = true;
            out.status = CodecStatus::Ok;
            return CodecStatus::Ok;
        }
        if (r == WirehairV2_NeedMore) {
            out.accepted = true;
            out.ready_to_recover = false;
            out.status = CodecStatus::NeedMore;
            return CodecStatus::NeedMore;
        }
        set_err(err, std::string("wirehair_v2_decode failed: ") + wirehair_v2_result_string(r));
        out.status = CodecStatus::InternalError;
        return CodecStatus::InternalError;
    }

    CodecStatus recover_block(uint8_t* out_block, size_t out_block_bytes, std::string* err) override {
        const uint64_t msg_bytes = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (!ready_) {
            set_err(err, "WirehairV2Mode1Decoder::recover_block called before decode ready");
            return CodecStatus::NeedMore;
        }
        if (out_block == nullptr || static_cast<uint64_t>(out_block_bytes) < msg_bytes) {
            set_err(err, "Output block buffer too small");
            return CodecStatus::InvalidArgument;
        }
        if (recovered_cached_) {
            std::memcpy(out_block, recovered_cache_.data(), static_cast<size_t>(msg_bytes));
            return CodecStatus::Ok;
        }
        const auto t_total0 = CpuClock::now();
        recovered_cache_.resize(static_cast<size_t>(msg_bytes));
        uint64_t bytes_out = 0u;
        const auto ts0 = CpuClock::now();
        const WirehairV2Result r = wirehair_v2_recover(
            dec_, recovered_cache_.data(), msg_bytes, &bytes_out);
        const auto ts1 = CpuClock::now();
        solve_us_ += elapsed_us(ts0, ts1);
        if (r != WirehairV2_Success || bytes_out != msg_bytes) {
            total_decode_cpu_us_ += elapsed_us(t_total0, CpuClock::now());
            set_err(err, std::string("wirehair_v2_recover failed: ") + wirehair_v2_result_string(r));
            return CodecStatus::InternalError;
        }
        recovered_cached_ = true;
        std::memcpy(out_block, recovered_cache_.data(), static_cast<size_t>(msg_bytes));
        total_decode_cpu_us_ += elapsed_us(t_total0, CpuClock::now());
        return CodecStatus::Ok;
    }

    bool is_ready() const noexcept override { return ready_; }

    Mode1DecodeMetrics metrics() const override {
        Mode1DecodeMetrics m{};
        m.codec_name = "wirehair_v2";
        m.variant_name = std::string("v2_borrowed/") + mode1_framing_name(cfg_.framing);
        m.active_regime = "WirehairV2";
        m.active_tier = 8u;
        m.unique_packets_received = unique_received_;
        m.extra_packets_above_k = (unique_received_ > cfg_.k) ? (unique_received_ - cfg_.k) : 0u;
        m.decode_attempts = decode_attempts_;
        m.reset_block_us = reset_block_us_;
        m.solve_us = solve_us_;
        m.total_decode_cpu_us = total_decode_cpu_us_;
        m.decoder_workspace_bytes = 0u;
        m.workspace_bytes_exact = false;
        m.session_descriptor_bytes = WIREHAIR_V2_PROFILE_SERIALIZED_BYTES;
        return m;
    }

    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode1Config& config() const noexcept override { return cfg_; }

private:
    Mode1Config cfg_{};
    WirehairV2Codec dec_ = nullptr;
    std::unordered_set<uint32_t> seen_ids_;
    uint32_t block_id_ = 0u;
    uint32_t unique_received_ = 0u;
    uint32_t decode_attempts_ = 0u;
    double reset_block_us_ = 0.0;
    double solve_us_ = 0.0;
    double total_decode_cpu_us_ = 0.0;
    bool ready_ = false;
    bool recovered_cached_ = false;
    std::vector<uint8_t> recovered_cache_;
};

#endif  // SERVAL_SIM_HAS_WIREHAIR

// ============================================================================
// 3. RaptorQ Adapter (Persistent SourceBlockDecoder + 8-bit SBN + 1-ESI Emit)
// ============================================================================

#if SERVAL_SIM_HAS_RAPTORQ

class RaptorQMode1Encoder final : public IMode1Encoder {
public:
    explicit RaptorQMode1Encoder(const Mode1Config& cfg) : cfg_(cfg) {}
    ~RaptorQMode1Encoder() override {
        if (enc_ != nullptr) {
            raptorq_sim_encoder_free(enc_);
            enc_ = nullptr;
        }
        if (plan_ != nullptr) {
            raptorq_sim_plan_free(plan_);
            plan_ = nullptr;
        }
    }

    CodecStatus init(std::string* err) {
        max_esi_ = raptorq_sim_max_esi();
        max_sbn_ = raptorq_sim_max_sbn();
        const auto tp0 = CpuClock::now();
        plan_ = raptorq_sim_plan_generate(static_cast<uint16_t>(cfg_.k));
        plan_setup_us_ = elapsed_us(tp0, CpuClock::now());
        if (plan_ == nullptr) {
            set_err(err, "raptorq_sim_plan_generate failed for K=" + std::to_string(cfg_.k));
            return CodecStatus::UnsupportedK;
        }
        source_copy_.resize(static_cast<size_t>(block_total_bytes_u64(cfg_.k, cfg_.packet_bytes)));
        return CodecStatus::Ok;
    }

    CodecStatus prepare_block(uint32_t block_id,
                              const uint8_t* block_data,
                              size_t block_bytes,
                              std::string* err) override {
        const uint64_t expected64 = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (block_data == nullptr || static_cast<uint64_t>(block_bytes) != expected64) {
            set_err(err, "RaptorQMode1Encoder::prepare_block size mismatch");
            return CodecStatus::InvalidArgument;
        }
        const CodecStatus fst = check_block_id_for_framing(cfg_.framing, block_id, err);
        if (fst != CodecStatus::Ok) {
            return fst;
        }
        if (block_id > max_sbn_) {
            set_err(err, "RaptorQ RFC 6330 8-bit SBN limit exceeded (block_id=" +
                             std::to_string(block_id) + " > " + std::to_string(max_sbn_) + ")");
            return CodecStatus::UnsupportedHorizon;
        }
        if (enc_ != nullptr) {
            raptorq_sim_encoder_free(enc_);
            enc_ = nullptr;
        }
        std::memcpy(source_copy_.data(), block_data, static_cast<size_t>(expected64));
        enc_ = raptorq_sim_encoder_create(
            plan_,
            static_cast<uint8_t>(block_id),
            static_cast<uint16_t>(cfg_.k),
            static_cast<uint16_t>(cfg_.packet_bytes),
            source_copy_.data(),
            source_copy_.size());
        if (enc_ == nullptr) {
            prepared_ = false;
            set_err(err, "raptorq_sim_encoder_create failed");
            return CodecStatus::InternalError;
        }
        block_id_ = block_id;
        prepared_ = true;
        return CodecStatus::Ok;
    }

    CodecStatus emit_packet(uint32_t packet_id, Mode1WirePacket& out, std::string* err) override {
        const auto t0 = CpuClock::now();
        out = {};
        if (!prepared_ || enc_ == nullptr) {
            set_err(err, "RaptorQMode1Encoder::emit_packet called before prepare_block");
            return CodecStatus::InvalidArgument;
        }
        if (packet_id > max_esi_) {
            set_err(err, "RaptorQ RFC 6330 24-bit ESI horizon exceeded (packet_id=" +
                             std::to_string(packet_id) + " > " + std::to_string(max_esi_) + ")");
            return CodecStatus::UnsupportedHorizon;
        }

        uint8_t hdr_buf[16]{};
        size_t hdr_len = 0u;
        GenericMode1Header h{block_id_, packet_id, cfg_.k, cfg_.packet_bytes};
        if (!serialize_competitor_mode1_header(cfg_.framing, h, hdr_buf, hdr_len, err)) {
            return CodecStatus::UnsupportedFraming;
        }
        if (cfg_.packet_bytes > kMaxUdpPayloadBytes - hdr_len) {
            set_err(err, "RaptorQ datagram exceeds IPv4 UDP 65,507 B limit");
            return CodecStatus::UnsupportedS;
        }

        out.block_id = block_id_;
        out.packet_id = packet_id;
        out.is_repair = (packet_id >= cfg_.k);
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = cfg_.packet_bytes;
        out.datagram.resize(hdr_len + cfg_.packet_bytes);
        std::memcpy(out.datagram.data(), hdr_buf, hdr_len);

        if (!out.is_repair) {
            std::memcpy(out.datagram.data() + hdr_len,
                        source_copy_.data() + static_cast<size_t>(packet_id) * cfg_.packet_bytes,
                        cfg_.packet_bytes);
            out.emit_cpu_us = elapsed_us(t0, CpuClock::now());
            return CodecStatus::Ok;
        }

        // Emit exactly ONE ESI per call for honest per-packet emit latency percentiles (no prefetch cache).
        const int rc = raptorq_sim_encoder_repair_one(
            enc_, packet_id, out.datagram.data() + hdr_len, cfg_.packet_bytes);
        if (rc == RAPTORQ_SIM_UNSUPPORTED_ESI) {
            out.datagram.clear();
            set_err(err, "RaptorQ 24-bit ESI horizon exceeded");
            return CodecStatus::UnsupportedHorizon;
        }
        if (rc != RAPTORQ_SIM_OK) {
            out.datagram.clear();
            set_err(err, "raptorq_sim_encoder_repair_one failed: rc=" + std::to_string(rc));
            return CodecStatus::InternalError;
        }
        out.emit_cpu_us = elapsed_us(t0, CpuClock::now());
        return CodecStatus::Ok;
    }

    const std::vector<uint8_t>& block_session_metadata() const noexcept override { return empty_meta_; }
    uint32_t max_packet_id() const noexcept override { return max_esi_; }
    double plan_setup_us() const noexcept override { return plan_setup_us_; }
    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode1Config& config() const noexcept override { return cfg_; }
    std::string variant_name() const override {
        return std::string("rfc6330/") + mode1_framing_name(cfg_.framing);
    }

private:
    Mode1Config cfg_{};
    RaptorqSimPlan* plan_ = nullptr;
    RaptorqSimEncoder* enc_ = nullptr;
    uint32_t max_esi_ = (uint32_t{1u} << 24u) - 1u;
    uint8_t max_sbn_ = 255u;
    double plan_setup_us_ = 0.0;
    std::vector<uint8_t> source_copy_;
    std::vector<uint8_t> empty_meta_;
    uint32_t block_id_ = 0u;
    bool prepared_ = false;
};

class RaptorQMode1Decoder final : public IMode1Decoder {
public:
    explicit RaptorQMode1Decoder(const Mode1Config& cfg) : cfg_(cfg) {}
    ~RaptorQMode1Decoder() override {
        if (dec_ != nullptr) {
            raptorq_sim_decoder_free(dec_);
            dec_ = nullptr;
        }
    }

    CodecStatus init(std::string* /*err*/) {
        max_esi_ = raptorq_sim_max_esi();
        max_sbn_ = raptorq_sim_max_sbn();
        return CodecStatus::Ok;
    }

    CodecStatus reset_block(uint32_t block_id,
                            const uint8_t* /*session_metadata*/,
                            size_t /*session_metadata_bytes*/,
                            std::string* err) override {
        const CodecStatus fst = check_block_id_for_framing(cfg_.framing, block_id, err);
        if (fst != CodecStatus::Ok) {
            return fst;
        }
        if (block_id > max_sbn_) {
            set_err(err, "RaptorQ RFC 6330 8-bit SBN limit exceeded (block_id=" +
                             std::to_string(block_id) + " > " + std::to_string(max_sbn_) + ")");
            return CodecStatus::UnsupportedHorizon;
        }
        const auto t0 = CpuClock::now();
        const size_t blk_bytes = static_cast<size_t>(block_total_bytes_u64(cfg_.k, cfg_.packet_bytes));
        if (recovered_buf_.size() != blk_bytes) {
            recovered_buf_.resize(blk_bytes);
        }
        if (dec_ != nullptr) {
            raptorq_sim_decoder_free(dec_);
            dec_ = nullptr;
        }
        dec_ = raptorq_sim_decoder_create(
            static_cast<uint8_t>(block_id),
            static_cast<uint16_t>(cfg_.k),
            static_cast<uint16_t>(cfg_.packet_bytes));
        if (dec_ == nullptr) {
            set_err(err, "raptorq_sim_decoder_create failed");
            return CodecStatus::InternalError;
        }
        block_id_ = block_id;
        seen_ids_.clear();
        seen_ids_.reserve(static_cast<size_t>(cfg_.k) + 32u);
        unique_received_ = 0u;
        decode_attempts_ = 0u;
        ready_ = false;
        recovered_copied_once_ = false;
        const double r_us = elapsed_us(t0, CpuClock::now());
        reset_block_us_ = r_us;
        solve_us_ = 0.0;
        total_decode_cpu_us_ = r_us;
        return CodecStatus::Ok;
    }

    CodecStatus feed_datagram(const uint8_t* datagram,
                              size_t datagram_bytes,
                              Mode1FeedResult& out,
                              std::string* err) override {
        ScopedAccumCpuTimer cpu_timer(total_decode_cpu_us_);
        out = {};
        if (dec_ == nullptr || datagram == nullptr || datagram_bytes == 0u) {
            set_err(err, "Empty/uninitialized RaptorQ decoder");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }

        GenericMode1Header h{};
        size_t hdr_len = 0u;
        if (!deserialize_competitor_mode1_header(
                cfg_.framing, datagram, datagram_bytes, block_id_, cfg_.k, cfg_.packet_bytes, h, hdr_len, err)) {
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }
        const size_t rem = datagram_bytes - hdr_len;
        if (h.k == 0u || h.payload_bytes == 0u || rem != h.payload_bytes) {
            set_err(err, "RaptorQ datagram payload size mismatch");
            out.status = CodecStatus::InvalidArgument;
            return out.status;
        }
        if (h.block_id != block_id_ || h.k != cfg_.k || h.payload_bytes != cfg_.packet_bytes) {
            out.block_id = h.block_id;
            out.packet_id = h.packet_id;
            out.header_bytes = static_cast<uint32_t>(hdr_len);
            out.payload_wire_bytes = static_cast<uint32_t>(rem);
            out.ready_to_recover = ready_;
            out.status = CodecStatus::StaleBlock;
            return out.status;
        }
        if (h.packet_id > max_esi_) {
            set_err(err, "RaptorQ 24-bit ESI horizon exceeded");
            out.status = CodecStatus::UnsupportedHorizon;
            return out.status;
        }

        out.block_id = h.block_id;
        out.packet_id = h.packet_id;
        out.is_repair = (h.packet_id >= cfg_.k);
        out.header_bytes = static_cast<uint32_t>(hdr_len);
        out.payload_wire_bytes = static_cast<uint32_t>(rem);

        if (ready_) {
            out.accepted = false;
            out.ready_to_recover = true;
            out.status = CodecStatus::Ok;
            return CodecStatus::Ok;
        }
        if (!seen_ids_.insert(h.packet_id).second) {
            out.accepted = false;
            out.ready_to_recover = false;
            out.status = CodecStatus::DuplicatePacket;
            return CodecStatus::DuplicatePacket;
        }

        // Persistent SourceBlockDecoder: feed exact 1 packet once (zero prefix replay).
        const bool timing_solve = (unique_received_ + 1u >= cfg_.k);
        const auto ts0 = timing_solve ? CpuClock::now() : CpuClock::time_point{};
        const int rc = raptorq_sim_decoder_add_packet(
            dec_,
            h.packet_id,
            datagram + hdr_len,
            cfg_.packet_bytes,
            recovered_buf_.data(),
            recovered_buf_.size());
        if (timing_solve) {
            solve_us_ += elapsed_us(ts0, CpuClock::now());
            decode_attempts_++;
        }
        unique_received_++;

        if (rc == RAPTORQ_SIM_OK) {
            ready_ = true;
            out.accepted = true;
            out.ready_to_recover = true;
            out.status = CodecStatus::Ok;
            return CodecStatus::Ok;
        }
        if (rc == RAPTORQ_SIM_NEED_MORE) {
            out.accepted = true;
            out.ready_to_recover = false;
            out.status = CodecStatus::NeedMore;
            return CodecStatus::NeedMore;
        }
        if (rc == RAPTORQ_SIM_UNSUPPORTED_ESI) {
            set_err(err, "RaptorQ 24-bit ESI horizon exceeded during decode");
            out.status = CodecStatus::UnsupportedHorizon;
            return out.status;
        }
        set_err(err, "raptorq_sim_decoder_add_packet failed: rc=" + std::to_string(rc));
        out.status = CodecStatus::InternalError;
        return out.status;
    }

    CodecStatus recover_block(uint8_t* out_block, size_t out_block_bytes, std::string* err) override {
        const uint64_t expected64 = block_total_bytes_u64(cfg_.k, cfg_.packet_bytes);
        if (!ready_) {
            set_err(err, "RaptorQMode1Decoder::recover_block called before decode ready");
            return CodecStatus::NeedMore;
        }
        if (out_block == nullptr || static_cast<uint64_t>(out_block_bytes) < expected64) {
            set_err(err, "Output block buffer too small");
            return CodecStatus::InvalidArgument;
        }
        const auto t0 = CpuClock::now();
        std::memcpy(out_block, recovered_buf_.data(), static_cast<size_t>(expected64));
        if (!recovered_copied_once_) {
            total_decode_cpu_us_ += elapsed_us(t0, CpuClock::now());
            recovered_copied_once_ = true;
        }
        return CodecStatus::Ok;
    }

    bool is_ready() const noexcept override { return ready_; }

    Mode1DecodeMetrics metrics() const override {
        Mode1DecodeMetrics m{};
        m.codec_name = "raptorq";
        m.variant_name = std::string("rfc6330/") + mode1_framing_name(cfg_.framing);
        m.active_regime = "RaptorQ";
        m.active_tier = 8u;
        m.unique_packets_received = unique_received_;
        m.extra_packets_above_k = (unique_received_ > cfg_.k) ? (unique_received_ - cfg_.k) : 0u;
        m.decode_attempts = decode_attempts_;
        m.reset_block_us = reset_block_us_;
        m.solve_us = solve_us_;
        m.total_decode_cpu_us = total_decode_cpu_us_;
        m.decoder_workspace_bytes = 0u;
        m.workspace_bytes_exact = false;
        m.session_descriptor_bytes = 0u;
        return m;
    }

    uint64_t workspace_bytes() const noexcept override { return 0u; }
    bool workspace_bytes_exact() const noexcept override { return false; }
    const Mode1Config& config() const noexcept override { return cfg_; }

private:
    Mode1Config cfg_{};
    RaptorqSimDecoder* dec_ = nullptr;
    uint32_t max_esi_ = (uint32_t{1u} << 24u) - 1u;
    uint8_t max_sbn_ = 255u;
    uint32_t block_id_ = 0u;
    std::unordered_set<uint32_t> seen_ids_;
    std::vector<uint8_t> recovered_buf_;
    uint32_t unique_received_ = 0u;
    uint32_t decode_attempts_ = 0u;
    double reset_block_us_ = 0.0;
    double solve_us_ = 0.0;
    double total_decode_cpu_us_ = 0.0;
    bool ready_ = false;
    bool recovered_copied_once_ = false;
};

#endif  // SERVAL_SIM_HAS_RAPTORQ

}  // namespace

// ============================================================================
// Public Mode 1 Parsers, Validation & Factory Functions
// ============================================================================

bool parse_mode1_codec(std::string_view s, Mode1CodecId& out) noexcept {
    if (s == "serval" || s == "cheetah" || s == "cheetah-rateless") {
        out = Mode1CodecId::Serval;
        return true;
    }
    if (s == "wirehair" || s == "wirehair_v1" || s == "wirehair-v1") {
        out = Mode1CodecId::Wirehair;
        return true;
    }
    if (s == "wirehair_v2" || s == "wirehair-v2" || s == "whv2") {
        out = Mode1CodecId::WirehairV2;
        return true;
    }
    if (s == "raptorq" || s == "rq") {
        out = Mode1CodecId::RaptorQ;
        return true;
    }
    return false;
}

const char* mode1_codec_name(Mode1CodecId id) noexcept {
    switch (id) {
        case Mode1CodecId::Serval:     return "serval";
        case Mode1CodecId::Wirehair:   return "wirehair";
        case Mode1CodecId::WirehairV2: return "wirehair_v2";
        case Mode1CodecId::RaptorQ:    return "raptorq";
    }
    return "unknown";
}

bool mode1_codec_available(Mode1CodecId id) noexcept {
    switch (id) {
        case Mode1CodecId::Serval:
            return true;
        case Mode1CodecId::Wirehair:
        case Mode1CodecId::WirehairV2:
            return SERVAL_SIM_HAS_WIREHAIR != 0;
        case Mode1CodecId::RaptorQ:
            return SERVAL_SIM_HAS_RAPTORQ != 0;
    }
    return false;
}

bool parse_mode1_framing(std::string_view s, Mode1Framing& out) noexcept {
    if (s == "legacy16") { out = Mode1Framing::Legacy16; return true; }
    if (s == "compact")  { out = Mode1Framing::Compact;  return true; }
    if (s == "session4") { out = Mode1Framing::Session4; return true; }
    if (s == "session6") { out = Mode1Framing::Session6; return true; }
    if (s == "session8") { out = Mode1Framing::Session8; return true; }
    return false;
}

const char* mode1_framing_name(Mode1Framing f) noexcept {
    switch (f) {
        case Mode1Framing::Legacy16: return "legacy16";
        case Mode1Framing::Compact:  return "compact";
        case Mode1Framing::Session4: return "session4";
        case Mode1Framing::Session6: return "session6";
        case Mode1Framing::Session8: return "session8";
    }
    return "unknown";
}

bool parse_mode1_policy(std::string_view s, Mode1Policy& out) noexcept {
    if (s == "full")    { out = Mode1Policy::Full;    return true; }
    if (s == "nodfs")   { out = Mode1Policy::NoDfs;   return true; }
    if (s == "minimal") { out = Mode1Policy::Minimal; return true; }
    return false;
}

const char* mode1_policy_name(Mode1Policy p) noexcept {
    switch (p) {
        case Mode1Policy::Full:    return "full";
        case Mode1Policy::NoDfs:   return "nodfs";
        case Mode1Policy::Minimal: return "minimal";
    }
    return "unknown";
}

CodecStatus peek_mode1_datagram_header(Mode1Framing framing,
                                       const uint8_t* datagram,
                                       size_t datagram_bytes,
                                       uint32_t session_block_id,
                                       uint32_t session_k,
                                       uint32_t session_s,
                                       Mode1HeaderPreview& out,
                                       std::string* err) {
    out = {};
    const CodecStatus fst = check_block_id_for_framing(framing, session_block_id, err);
    if (fst != CodecStatus::Ok) {
        return fst;
    }
    GenericMode1Header h{};
    size_t consumed = 0u;
    if (!deserialize_competitor_mode1_header(
            framing, datagram, datagram_bytes, session_block_id, session_k, session_s, h, consumed, err)) {
        return CodecStatus::InvalidArgument;
    }
    if (h.k == 0u || h.payload_bytes == 0u || h.payload_bytes > kMaxUdpPayloadBytes) {
        set_err(err, "Invalid Mode 1 header geometry (k == 0 or payload_bytes out of range)");
        return CodecStatus::InvalidArgument;
    }
    out.block_id = h.block_id;
    out.packet_id = h.packet_id;
    out.k = h.k;
    out.payload_bytes = h.payload_bytes;
    out.header_bytes = static_cast<uint32_t>(consumed);
    return CodecStatus::Ok;
}

CodecStatus validate_mode1_config(const Mode1Config& cfg,
                                  uint32_t max_expected_packet_id,
                                  uint32_t max_block_id,
                                  std::string* err) {
    if (!is_valid_mode1_codec(cfg.codec)) {
        set_err(err, "Unknown Mode1CodecId enum value");
        return CodecStatus::UnsupportedCodec;
    }
    if (!is_valid_mode1_framing(cfg.framing)) {
        set_err(err, "Unknown Mode1Framing enum value");
        return CodecStatus::UnsupportedFraming;
    }
    if (!is_valid_mode1_policy(cfg.policy)) {
        set_err(err, "Unknown Mode1Policy enum value");
        return CodecStatus::UnsupportedFraming;
    }
    if (!mode1_codec_available(cfg.codec)) {
        set_err(err, std::string("Mode 1 codec '") + mode1_codec_name(cfg.codec) +
                         "' is not enabled in this build (missing competitor dependency)");
        return CodecStatus::UnsupportedCodec;
    }
    if (cfg.packet_bytes == 0u) {
        set_err(err, "packet_bytes must be >= 1");
        return CodecStatus::UnsupportedS;
    }
    const CodecStatus b_st = check_block_id_for_framing(cfg.framing, max_block_id, err);
    if (b_st != CodecStatus::Ok) {
        return b_st;
    }
    if (cfg.codec != Mode1CodecId::Serval && cfg.policy != Mode1Policy::Full) {
        set_err(err, std::string("--policy ") + mode1_policy_name(cfg.policy) +
                         " is specific to serval; omit or pass --policy full for competitors");
        return CodecStatus::UnsupportedFraming;
    }
    if (cfg.codec != Mode1CodecId::Serval && cfg.incremental_epoch_rebase) {
        set_err(err, "--incremental-epoch-rebase (Wave D F3-Alt) is specific to serval; omit for competitors");
        return CodecStatus::UnsupportedFraming;
    }
    if (cfg.k > 0u &&
        block_total_bytes_u64(cfg.k, cfg.packet_bytes) > std::numeric_limits<size_t>::max()) {
        set_err(err, "k * packet_bytes overflows size_t");
        return CodecStatus::UnsupportedK;
    }

    const uint32_t max_hdr = worst_case_mode1_header_bytes(cfg.framing);
    switch (cfg.codec) {
        case Mode1CodecId::Serval: {
            if (cfg.k == 0u || cfg.k > serval::FountainEncoder::kMaxK) {
                set_err(err, "Serval supports K in [1, 16,777,215]");
                return CodecStatus::UnsupportedK;
            }
            const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(cfg.packet_bytes);
            if (max_wire == 0u || max_wire > static_cast<size_t>(kMaxUdpPayloadBytes - max_hdr)) {
                set_err(err, "Serval packet_bytes + header exceeds IPv4 UDP 65,507 B datagram limit");
                return CodecStatus::UnsupportedS;
            }
            if (max_expected_packet_id > 0u &&
                !serval::FountainEncoder::is_valid_packet_id(cfg.k, max_expected_packet_id)) {
                set_err(err, "Requested packet_id exceeds Serval 2^32 coordinate horizon for this K");
                return CodecStatus::UnsupportedHorizon;
            }
            return CodecStatus::Ok;
        }

        case Mode1CodecId::Wirehair:
        case Mode1CodecId::WirehairV2: {
#if SERVAL_SIM_HAS_WIREHAIR
            if (cfg.k < kWirehairMinK || cfg.k > kWirehairMaxK) {
                set_err(err, std::string(mode1_codec_name(cfg.codec)) +
                                 " supports K in [2, 64,000]");
                return CodecStatus::UnsupportedK;
            }
            if (cfg.packet_bytes > kMaxUdpPayloadBytes - max_hdr) {
                set_err(err, "Wirehair packet_bytes + header exceeds IPv4 UDP 65,507 B datagram limit");
                return CodecStatus::UnsupportedS;
            }
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }

        case Mode1CodecId::RaptorQ: {
#if SERVAL_SIM_HAS_RAPTORQ
            const uint32_t max_k = raptorq_sim_max_k();
            const uint32_t max_esi = raptorq_sim_max_esi();
            const uint8_t max_sbn = raptorq_sim_max_sbn();
            if (cfg.k == 0u || cfg.k > max_k) {
                set_err(err, "RaptorQ supports K in [1, " + std::to_string(max_k) + "]");
                return CodecStatus::UnsupportedK;
            }
            if (cfg.packet_bytes > 65535u || cfg.packet_bytes > kMaxUdpPayloadBytes - max_hdr) {
                set_err(err, "RaptorQ packet_bytes + header exceeds IPv4 UDP 65,507 B datagram limit");
                return CodecStatus::UnsupportedS;
            }
            if (block_total_bytes_u64(cfg.k, cfg.packet_bytes) >
                static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
                set_err(err, "RaptorQ k * packet_bytes exceeds signed Rust slice limit (isize::MAX)");
                return CodecStatus::UnsupportedK;
            }
            if (max_block_id > max_sbn) {
                set_err(err, "RaptorQ RFC 6330 8-bit SBN limit exceeded (max_block_id=" +
                                 std::to_string(max_block_id) + " > " + std::to_string(max_sbn) + ")");
                return CodecStatus::UnsupportedHorizon;
            }
            if (max_expected_packet_id > max_esi) {
                set_err(err, "RaptorQ RFC 6330 24-bit ESI wall exceeded (requested packet_id=" +
                                 std::to_string(max_expected_packet_id) + " > " +
                                 std::to_string(max_esi) + ")");
                return CodecStatus::UnsupportedHorizon;
            }
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
    }
    return CodecStatus::InvalidArgument;
}

CodecStatus create_mode1_encoder(const Mode1Config& cfg,
                                 std::unique_ptr<IMode1Encoder>& out,
                                 std::string* err) {
    out.reset();
    const CodecStatus vst = validate_mode1_config(cfg, 0u, 0u, err);
    if (vst != CodecStatus::Ok) {
        return vst;
    }
    switch (cfg.codec) {
        case Mode1CodecId::Serval: {
            auto p = std::make_unique<ServalMode1Encoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
        }
        case Mode1CodecId::Wirehair: {
#if SERVAL_SIM_HAS_WIREHAIR
            auto p = std::make_unique<WirehairV1Mode1Encoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
        case Mode1CodecId::WirehairV2: {
#if SERVAL_SIM_HAS_WIREHAIR
            auto p = std::make_unique<WirehairV2Mode1Encoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
        case Mode1CodecId::RaptorQ: {
#if SERVAL_SIM_HAS_RAPTORQ
            auto p = std::make_unique<RaptorQMode1Encoder>(cfg);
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

CodecStatus create_mode1_decoder(const Mode1Config& cfg,
                                 std::unique_ptr<IMode1Decoder>& out,
                                 std::string* err) {
    out.reset();
    const CodecStatus vst = validate_mode1_config(cfg, 0u, 0u, err);
    if (vst != CodecStatus::Ok) {
        return vst;
    }
    switch (cfg.codec) {
        case Mode1CodecId::Serval: {
            auto p = std::make_unique<ServalMode1Decoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
        }
        case Mode1CodecId::Wirehair: {
#if SERVAL_SIM_HAS_WIREHAIR
            auto p = std::make_unique<WirehairV1Mode1Decoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
        case Mode1CodecId::WirehairV2: {
#if SERVAL_SIM_HAS_WIREHAIR
            auto p = std::make_unique<WirehairV2Mode1Decoder>(cfg);
            const CodecStatus st = p->init(err);
            if (st != CodecStatus::Ok) return st;
            out = std::move(p);
            return CodecStatus::Ok;
#else
            return CodecStatus::UnsupportedCodec;
#endif
        }
        case Mode1CodecId::RaptorQ: {
#if SERVAL_SIM_HAS_RAPTORQ
            auto p = std::make_unique<RaptorQMode1Decoder>(cfg);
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
