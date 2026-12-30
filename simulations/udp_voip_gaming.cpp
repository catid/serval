// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Use Case 4: Tiny-Packet VoIP / Multiplayer Game State over Lossy UDP.
//
// Simulates 50–1000 Hz tiny UDP packets (64 B / 128 B Opus voice frames or
// 64–128 Hz multiplayer game ticks) over real Linux AF_INET / SOCK_DGRAM
// loopback sockets with deterministic loss, burst, jitter, reordering, and
// strict capture-anchored playout-deadline enforcement (--deadline-ms 20|50).
//
// Compares Serval Mode 2 (compact M2-Var [default on bare UDP], short M2-Short
// [stateless 2..9 B src / 6..8 B short repair], legacy32, and opt-in relative M2-R
// & relative_f2 F2 wrapped in an explicit per-datagram 24 B authenticated transport
// envelope using OS CSPRNG key + RFC 2104 HMAC-SHA256 + sliding anti-replay window)
// against Siamese and CauchyCaterpillar (ccat) under identical seeds, measuring
// playout-deadline hit rate, preemptive FEC saves, tiny-packet header overhead %,
// recovery latency, and 100% byte-exact verification.

#include "adapters/sim_codecs.hpp"
#include "common/udp_channel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef SERVAL_SIM_BUILD_TYPE
#define SERVAL_SIM_BUILD_TYPE "unknown"
#endif

namespace {

using namespace serval_sim;

// Explicit per-datagram authenticated transport envelope used when
// --framing relative (M2-R) / relative_f2 (F2) or --transport authenticated24 is selected:
//   [0..7]   LE unique monotonic auth_dgram_seq (anti-replay protected)
//   [8..15]  LE auth_anchor_seq (binds this datagram's win_start interval)
//   [16..23] 8 B truncated RFC 2104 HMAC-SHA256(os_csprng_key, header[0..15] || inner)
inline constexpr size_t kSimAuthHeaderBytes = 24u;
inline constexpr uint64_t kMaxSimulatedPackets = 10'000'000u;

enum class TransportMode : uint8_t {
    Auto = 0,
    Bare,
    Authenticated24,
};

inline bool parse_transport_mode(std::string_view s, TransportMode& out) noexcept {
    if (s == "auto") {
        out = TransportMode::Auto;
        return true;
    }
    if (s == "bare") {
        out = TransportMode::Bare;
        return true;
    }
    if (s == "authenticated24" || s == "auth24") {
        out = TransportMode::Authenticated24;
        return true;
    }
    return false;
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

inline size_t ccat_leb128_bytes(uint64_t v) noexcept {
    size_t n = 1u;
    while (v >= 0x80u) {
        v >>= 7u;
        n++;
    }
    return n;
}

// Exact cumulative repair schedule (eliminates repeated binary64 addition drift, BUG-26/D-04).
struct RepairAccumulator {
    uint64_t sources_seen = 0u;
    uint64_t emitted = 0u;

    uint32_t step(double repair_rate) noexcept {
        sources_seen++;
        if (repair_rate <= 0.0) {
            return 0u;
        }
        const double exact_prod = static_cast<double>(sources_seen) * repair_rate;
        const double exact_target = exact_prod + 1e-12 * std::max(1.0, exact_prod);
        const uint64_t target = (exact_target > 0.0)
                                    ? static_cast<uint64_t>(std::floor(exact_target))
                                    : 0u;
        if (target <= emitted) {
            return 0u;
        }
        const uint64_t delta = target - emitted;
        emitted = target;
        return static_cast<uint32_t>(delta);
    }
};

inline bool schedule_emits_any_repair(uint64_t total_sources,
                                      double repair_rate,
                                      uint32_t tail_flush) noexcept {
    if (tail_flush > 0u) {
        return true;
    }
    if (total_sources == 0u || repair_rate <= 0.0) {
        return false;
    }
    const double exact_prod = static_cast<double>(total_sources) * repair_rate;
    return std::floor(exact_prod + 1e-12 * std::max(1.0, exact_prod)) >= 1.0;
}

inline bool is_serval_relative_framing(const Mode2Config& cfg) noexcept {
    return cfg.codec == Mode2CodecId::Serval &&
           (cfg.framing == Mode2Framing::Relative || cfg.framing == Mode2Framing::RelativeF2);
}

inline size_t siamese_len_prefix_bytes_est(uint32_t pkt_bytes) noexcept {
    if (pkt_bytes < 0x80u) return 1u;
    if (pkt_bytes < 0x4000u) return 2u;
    if (pkt_bytes < 0x200000u) return 3u;
    return 4u;
}

const char* effective_field_name(const Mode2Config& cfg) noexcept {
    if (cfg.codec != Mode2CodecId::Serval) {
        return "gf256";
    }
    return mode2_field_name(cfg.field);
}

const char* effective_framing_name(const Mode2Config& cfg) noexcept {
    if (cfg.codec != Mode2CodecId::Serval) {
        return "native";
    }
    return mode2_framing_name(cfg.framing);
}

struct VoipGamingCli {
    Mode2Config m2{};
    ChannelConfig ch{};
    TransportMode transport_mode = TransportMode::Auto;
    bool explicit_framing = false;
    bool explicit_field = false;
    double pps = 50.0;
    double duration_sec = 10.0;
    uint32_t packets = 0u;  // 0 -> derive from pps * duration_sec
    double deadline_ms = 50.0;
    double repair_rate = 0.25;
    uint32_t tail_flush_repairs = 0u;
    uint32_t ccat_window_msec = 0u;  // 0 = auto-size to fit W packets in [60000, 2000000] ms
    bool json_output = false;
    bool help = false;
};

const char* effective_transport_name(const VoipGamingCli& cli) noexcept {
    const bool auth = (cli.transport_mode == TransportMode::Authenticated24) ||
                      (cli.transport_mode == TransportMode::Auto && is_serval_relative_framing(cli.m2));
    return auth ? "authenticated24" : "bare";
}

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s [options]\n"
        "  Use Case 4: Tiny-Packet VoIP / Multiplayer Game State over Lossy UDP\n\n"
        "  Stream & codec flags:\n"
        "    --codec <serval|siamese|ccat>      FEC codec (default: serval)\n"
        "    --framing <compact|short|legacy32|relative|relative_f2>\n"
        "                                       Serval framing (default: compact M2-Var stateless;\n"
        "                                       short M2-Short stateless F1 2..9 B src / 6..8 B GF16 W<=256 rep;\n"
        "                                       relative M2-R & relative_f2 F2 require 24 B authenticated\n"
        "                                       HMAC-SHA256 + anti-replay envelope on the wire)\n"
        "    --transport <auto|bare|authenticated24>\n"
        "                                       Outer transport envelope (default: auto = authenticated24\n"
        "                                       for relative/relative_f2, bare otherwise)\n"
        "    --field <gf16|gf32>                Serval parity field (default: gf16)\n"
        "    --window <W>                       Sliding window packets (default: 64)\n"
        "    --packet-bytes <S>                 Tiny payload bytes/pkt (default: 64)\n"
        "    --pps <float>                      Packets per second, e.g. 50..1000 (default: 50)\n"
        "    --duration-sec <float>             Stream duration in seconds (default: 10)\n"
        "    --packets <N>                      Exact source packet count (overrides --duration-sec)\n"
        "    --deadline-ms <ms>                 Playout deadline from capture time (default: 50)\n"
        "    --repair-rate <float>              Repair packets per source packet (default: 0.25)\n"
        "    --tail-flush-repairs <N>           Extra trailing repairs at stream end (default: 0)\n"
        "    --key-seed <u32>                   Serval keyed coset seed (default: 0)\n"
        "    --ccat-window-msec <ms>            CCat virtual-clock window [10..2000000] (0=auto)\n"
        "    --json                             Emit strict one-line JSON summary\n"
        "    -h, --help                         Show this help\n\n"
        "%s",
        prog,
        channel_flags_help());
}

bool parse_cli(int argc, char** argv, VoipGamingCli& cli, std::string& err) {
    cli.m2.codec = Mode2CodecId::Serval;
    cli.m2.framing = Mode2Framing::Compact;
    cli.m2.field = Mode2Field::GF16;
    cli.m2.window_packets = 64u;
    cli.m2.packet_bytes = 64u;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            cli.help = true;
            return true;
        }
        if (arg == "--json") {
            cli.json_output = true;
            continue;
        }

        const int ch_rc = parse_channel_flag(argc, argv, i, cli.ch, err);
        if (ch_rc < 0) {
            return false;
        }
        if (ch_rc > 0) {
            continue;
        }

        auto need_val = [&](const char*& val) -> bool {
            if (i + 1 >= argc) {
                err = std::string("Missing value for ") + std::string(arg);
                return false;
            }
            val = argv[++i];
            return true;
        };

        const char* val = nullptr;
        if (arg == "--codec") {
            if (!need_val(val)) return false;
            if (!parse_mode2_codec(val, cli.m2.codec)) {
                err = std::string("Unknown --codec: ") + val + " (expected serval|siamese|ccat)";
                return false;
            }
        } else if (arg == "--framing") {
            if (!need_val(val)) return false;
            if (!parse_mode2_framing(val, cli.m2.framing)) {
                err = std::string("Unknown --framing: ") + val +
                      " (expected compact|short|legacy32|relative|relative_f2)";
                return false;
            }
            cli.explicit_framing = true;
        } else if (arg == "--transport") {
            if (!need_val(val)) return false;
            if (!parse_transport_mode(val, cli.transport_mode)) {
                err = std::string("Unknown --transport: ") + val +
                      " (expected auto|bare|authenticated24)";
                return false;
            }
        } else if (arg == "--field") {
            if (!need_val(val)) return false;
            if (!parse_mode2_field(val, cli.m2.field)) {
                err = std::string("Unknown --field: ") + val + " (expected gf16|gf32)";
                return false;
            }
            cli.explicit_field = true;
        } else if (arg == "--window") {
            if (!need_val(val) || !parse_u32_arg(val, cli.m2.window_packets)) {
                err = std::string("Invalid --window: ") + (val ? val : "");
                return false;
            }
        } else if (arg == "--packet-bytes") {
            if (!need_val(val) || !parse_u32_arg(val, cli.m2.packet_bytes)) {
                err = std::string("Invalid --packet-bytes: ") + (val ? val : "");
                return false;
            }
        } else if (arg == "--pps") {
            if (!need_val(val) || !parse_double_arg(val, cli.pps) || cli.pps <= 0.0 || cli.pps > 1e7) {
                err = std::string("Invalid --pps (must be in (0, 1e7]): ") + (val ? val : "");
                return false;
            }
        } else if (arg == "--duration-sec") {
            if (!need_val(val) || !parse_double_arg(val, cli.duration_sec) ||
                cli.duration_sec <= 0.0 || cli.duration_sec > 86400.0) {
                err = std::string("Invalid --duration-sec (must be in (0, 86400]): ") + (val ? val : "");
                return false;
            }
        } else if (arg == "--packets") {
            if (!need_val(val) || !parse_u32_arg(val, cli.packets) ||
                cli.packets == 0u || cli.packets > kMaxSimulatedPackets) {
                err = std::string("Invalid --packets (must be in [1, 10000000]): ") + (val ? val : "");
                return false;
            }
        } else if (arg == "--deadline-ms") {
            if (!need_val(val) || !parse_double_arg(val, cli.deadline_ms) ||
                cli.deadline_ms <= 0.0 || cli.deadline_ms > kMaxDelayMs) {
                err = std::string("Invalid --deadline-ms: ") + (val ? val : "");
                return false;
            }
        } else if (arg == "--repair-rate") {
            if (!need_val(val) || !parse_double_arg(val, cli.repair_rate) ||
                cli.repair_rate < 0.0 || cli.repair_rate > 4.0) {
                err = std::string("Invalid --repair-rate: ") + (val ? val : "") + " (expected [0, 4])";
                return false;
            }
        } else if (arg == "--tail-flush-repairs") {
            if (!need_val(val) || !parse_u32_arg(val, cli.tail_flush_repairs) ||
                cli.tail_flush_repairs > 1000000u) {
                err = std::string("Invalid --tail-flush-repairs: ") + (val ? val : "");
                return false;
            }
        } else if (arg == "--key-seed") {
            if (!need_val(val) || !parse_u32_arg(val, cli.m2.key_seed)) {
                err = std::string("Invalid --key-seed: ") + (val ? val : "");
                return false;
            }
        } else if (arg == "--ccat-window-msec") {
            if (!need_val(val) || !parse_u32_arg(val, cli.ccat_window_msec) ||
                (cli.ccat_window_msec != 0u &&
                 (cli.ccat_window_msec < 10u || cli.ccat_window_msec > 2000000u))) {
                err = std::string("Invalid --ccat-window-msec (0 or [10, 2000000]): ") + (val ? val : "");
                return false;
            }
        } else {
            err = std::string("Unknown argument: ") + std::string(arg);
            return false;
        }
    }

    if (cli.packets == 0u) {
        const double raw_pkts = cli.pps * cli.duration_sec;
        if (!std::isfinite(raw_pkts) || raw_pkts < 0.5 ||
            raw_pkts > static_cast<double>(kMaxSimulatedPackets)) {
            err = "Derived packet count (pps * duration_sec) out of valid range [1, 10000000]";
            return false;
        }
        const uint64_t rounded = static_cast<uint64_t>(std::llround(raw_pkts));
        if (rounded == 0u || rounded > kMaxSimulatedPackets) {
            err = "Derived packet count out of valid range [1, 10000000]";
            return false;
        }
        cli.packets = static_cast<uint32_t>(rounded);
    }
    return true;
}

bool is_unsupported_status(CodecStatus st) noexcept {
    switch (st) {
        case CodecStatus::UnsupportedCodec:
        case CodecStatus::UnsupportedK:
        case CodecStatus::UnsupportedS:
        case CodecStatus::UnsupportedW:
        case CodecStatus::UnsupportedHorizon:
        case CodecStatus::UnsupportedFraming:
            return true;
        default:
            return false;
    }
}

void emit_unsupported(const VoipGamingCli& cli,
                      CodecStatus st,
                      const std::string& reason,
                      uint64_t kernel_udp_drops = 0u,
                      uint64_t udp_sent_datagrams = 0u,
                      uint64_t udp_recv_datagrams = 0u,
                      uint64_t source_packets_sent = 0u,
                      uint64_t repair_packets_sent = 0u) {
    if (cli.json_output) {
        JsonLine j;
        j.kv_str("app", "udp_voip_gaming")
            .kv_str("status", codec_status_tag(st))
            .kv_str("build_type", SERVAL_SIM_BUILD_TYPE)
            .kv_str("error", reason)
            .kv_str("codec", mode2_codec_name(cli.m2.codec))
            .kv_str("framing", effective_framing_name(cli.m2))
            .kv_str("field", effective_field_name(cli.m2))
            .kv_str("transport_mode", effective_transport_name(cli))
            .kv_u64("key_seed", (cli.m2.codec == Mode2CodecId::Serval) ? cli.m2.key_seed : 0u)
            .kv_u64("window", cli.m2.window_packets)
            .kv_u64("packet_bytes", cli.m2.packet_bytes)
            .kv_dbl_exact("pps", cli.pps)
            .kv_u64("packets_total", cli.packets)
            .kv_dbl_exact("deadline_ms", cli.deadline_ms)
            .kv_dbl_exact("repair_rate", cli.repair_rate)
            .kv_u64("tail_flush_repairs", cli.tail_flush_repairs);
        append_channel_config_json(j, cli.ch, /*independent_loss_per_rx=*/false);
        j.kv_u64("source_packets_sent", source_packets_sent)
            .kv_u64("repair_packets_sent", repair_packets_sent)
            .kv_u64("udp_sent_datagrams", udp_sent_datagrams)
            .kv_u64("udp_recv_datagrams", udp_recv_datagrams)
            .kv_bool("byte_exact_verified", false)
            .kv_u64("kernel_udp_drops", kernel_udp_drops);
        std::printf("%s\n", j.str().c_str());
    } else {
        KvTable t("UDP VoIP / Gaming Simulation (Unsupported Config)");
        t.add("Status", codec_status_tag(st));
        t.add("Codec", mode2_codec_name(cli.m2.codec));
        t.add("Framing", effective_framing_name(cli.m2));
        t.add("Field", effective_field_name(cli.m2));
        t.add_u64("Window (W)", cli.m2.window_packets);
        t.add_u64("Packet bytes (S)", cli.m2.packet_bytes);
        t.add("Reason", reason);
        std::printf("%s", t.render().c_str());
    }
}

struct PktTrack {
    uint64_t tx_index = 0u;
    uint64_t capture_time_us = 0u;
    uint64_t send_time_us = 0u;
    uint64_t raw_arrival_us = 0u;
    double post_fec_direct_done_us = std::numeric_limits<double>::infinity();
    double post_fec_recov_done_us = std::numeric_limits<double>::infinity();
    bool eligible = false;
    bool raw_direct_rx = false;
    bool post_fec_direct_rx = false;
    bool recovered_fec = false;
};

}  // namespace

int main(int argc, char** argv) {
    VoipGamingCli cli;
    std::string err;
    if (!parse_cli(argc, argv, cli, err)) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
        print_usage(argv[0]);
        return 2;
    }
    if (cli.help) {
        print_usage(argv[0]);
        return 0;
    }

    if (!validate_channel_config(cli.ch, err)) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
        return 2;
    }

    if (cli.m2.codec != Mode2CodecId::Serval) {
        if (cli.explicit_field) {
            emit_unsupported(
                cli,
                CodecStatus::UnsupportedFraming,
                std::string(mode2_codec_name(cli.m2.codec)) +
                    " uses native GF(2^8); explicit --field override is Serval-only");
            return 0;
        }
        if (cli.explicit_framing && cli.m2.framing != Mode2Framing::Compact) {
            emit_unsupported(
                cli,
                CodecStatus::UnsupportedFraming,
                std::string(mode2_codec_name(cli.m2.codec)) +
                    " uses native framing; --framing " + mode2_framing_name(cli.m2.framing) +
                    " is Serval-only");
            return 0;
        }
    }

    if (cli.transport_mode == TransportMode::Bare && is_serval_relative_framing(cli.m2)) {
        emit_unsupported(
            cli,
            CodecStatus::UnsupportedFraming,
            std::string("Mode 2 --framing ") + mode2_framing_name(cli.m2.framing) +
                " requires transport authentication; use --transport authenticated24 or --framing compact/short on bare UDP");
        return 0;
    }

    CodecStatus st = validate_mode2_config(cli.m2, &err);
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] Invalid Mode 2 config (%s): %s\n", codec_status_name(st), err.c_str());
        return 2;
    }

    const uint64_t total_source_pkts = cli.packets;
    const bool use_auth_envelope =
        (cli.transport_mode == TransportMode::Authenticated24) ||
        (cli.transport_mode == TransportMode::Auto && is_serval_relative_framing(cli.m2));
    if (use_auth_envelope) {
        size_t max_src_hdr = 9u;
        size_t max_rep_hdr = 14u;
        size_t repair_wire = static_cast<size_t>(cli.m2.packet_bytes);
        if (cli.m2.codec == Mode2CodecId::Serval) {
            repair_wire = (cli.m2.field == Mode2Field::GF32)
                              ? (4u * ((static_cast<size_t>(cli.m2.packet_bytes) + 3u) / 4u))
                              : (2u * ((static_cast<size_t>(cli.m2.packet_bytes) + 1u) / 2u));
            switch (cli.m2.framing) {
                case Mode2Framing::Relative:
                    max_src_hdr = (total_source_pkts > (uint64_t{1u} << 32u)) ? 9u : 5u;
                    max_rep_hdr = (cli.m2.field == Mode2Field::GF32) ? 8u : 7u;
                    break;
                case Mode2Framing::RelativeF2: {
                    const uint64_t eff_win = std::min<uint64_t>(cli.m2.window_packets, total_source_pkts);
                    max_src_hdr = 2u;
                    max_rep_hdr = (cli.m2.field == Mode2Field::GF32)
                                      ? 7u
                                      : ((eff_win <= 256u) ? 5u : 6u);
                    break;
                }
                case Mode2Framing::Legacy32:
                    max_src_hdr = 9u;
                    max_rep_hdr = 33u;
                    break;
                case Mode2Framing::Compact:
                case Mode2Framing::Short:
                    max_src_hdr = 9u;
                    max_rep_hdr = (cli.m2.field == Mode2Field::GF32) ? 14u : 13u;
                    break;
            }
        } else if (cli.m2.codec == Mode2CodecId::Siamese) {
            max_src_hdr = 4u;
            max_rep_hdr = 1u + siamese_len_prefix_bytes_est(cli.m2.packet_bytes) + 8u;
        } else {
            max_src_hdr = 11u;
            max_rep_hdr = 14u;
        }
        const size_t max_src_dgram = kSimAuthHeaderBytes + max_src_hdr + static_cast<size_t>(cli.m2.packet_bytes);
        const bool will_emit_repairs =
            schedule_emits_any_repair(total_source_pkts, cli.repair_rate, cli.tail_flush_repairs);
        const size_t max_rep_dgram = kSimAuthHeaderBytes + max_rep_hdr + repair_wire;
        if (max_src_dgram > kMaxUdpDatagramBytes ||
            (will_emit_repairs && max_rep_dgram > kMaxUdpDatagramBytes)) {
            emit_unsupported(
                cli,
                CodecStatus::UnsupportedS,
                "Source or repair datagram + 24 B authenticated transport envelope exceeds 65,507 B IPv4 UDP limit");
            return 0;
        }
    }

    // Configure deterministic virtual-clock window for CCat so accelerated == realtime bit-for-bit.
    if (cli.m2.codec == Mode2CodecId::CCat) {
        if (cli.ccat_window_msec != 0u) {
            cli.m2.ccat_window_msec = cli.ccat_window_msec;
        } else {
            const double span_ms =
                (static_cast<double>(cli.m2.window_packets) / cli.pps) * 1000.0 + 1000.0;
            const double clamped = std::clamp(std::ceil(span_ms), 60000.0, 2000000.0);
            cli.m2.ccat_window_msec = static_cast<uint32_t>(clamped);
        }
    }

    std::array<uint8_t, 32> auth_session_key{};
    if (use_auth_envelope) {
        if (!fill_os_random(auth_session_key.data(), auth_session_key.size(), &err)) {
            std::fprintf(stderr, "[ERROR] Failed to initialize CSPRNG session key: %s\n", err.c_str());
            return 1;
        }
    }

    std::unique_ptr<IMode2Encoder> enc;
    std::unique_ptr<IMode2Decoder> dec;
    st = create_mode2_encoder(cli.m2, enc, &err);
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] create_mode2_encoder failed (%s): %s\n", codec_status_name(st), err.c_str());
        return 1;
    }
    st = create_mode2_decoder(cli.m2, dec, &err);
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] create_mode2_decoder failed (%s): %s\n", codec_status_name(st), err.c_str());
        return 1;
    }

    UdpChannel channel;
    if (!channel.open(cli.ch, /*num_receivers=*/1u, &err)) {
        std::fprintf(stderr, "[ERROR] UdpChannel::open failed: %s\n", err.c_str());
        return 1;
    }

    const double pkt_interval_us = 1e6 / cli.pps;
    const uint64_t payload_seed = mix_seed(cli.ch.seed, 0x564F495047414D45ULL);

    std::vector<PktTrack> pkts(total_source_pkts);
    std::vector<uint8_t> src_buf(cli.m2.packet_bytes);
    std::vector<uint8_t> expected_buf(cli.m2.packet_bytes);
    std::vector<uint8_t> wrapped_tx_buf;
    std::vector<double> emit_repair_us;
    std::vector<double> decode_feed_us;
    emit_repair_us.reserve(static_cast<size_t>(total_source_pkts * (cli.repair_rate + 0.05)) + 16u);
    decode_feed_us.reserve(static_cast<size_t>(total_source_pkts * (1.0 + cli.repair_rate + 0.05)) + 16u);

    ReplayWindow auth_replay_win(16384u);
    uint64_t next_auth_dgram_seq = 0u;
    uint64_t source_packets_sent = 0u;
    uint64_t repair_packets_sent = 0u;
    uint64_t emit_repair_need_more = 0u;
    uint64_t observed_win_samples = 0u;
    uint64_t observed_win_min = std::numeric_limits<uint64_t>::max();
    uint64_t observed_win_max = 0u;
    CodecStatus runtime_unsupported_status = CodecStatus::Ok;
    std::string runtime_unsupported_err;
    uint64_t source_header_bytes_total = 0u;
    uint64_t repair_header_bytes_total = 0u;
    uint64_t transport_auth_header_bytes_total = 0u;
    uint64_t repair_payload_wire_bytes_total = 0u;
    uint64_t verified_packets = 0u;
    uint64_t dup_packets_ignored = 0u;
    uint64_t dup_source_packets_ignored = 0u;
    uint64_t dup_repair_packets_ignored = 0u;
    uint64_t transport_dup_source_datagrams = 0u;
    uint64_t transport_dup_repair_datagrams = 0u;
    uint64_t auth_replays_rejected = 0u;
    uint64_t auth_mac_failures = 0u;
    uint64_t preemptive_fec_recoveries = 0u;
    uint64_t backpressure_retries = 0u;
    uint64_t backpressure_pre_drains = 0u;
    double decoder_free_us = 0.0;
    bool byte_exact_ok = true;

    auto verify_payload_ptr_exact = [&](uint64_t seq, const uint8_t* ptr, size_t len, const char* how) -> bool {
        if (seq >= total_source_pkts || ptr == nullptr || len != cli.m2.packet_bytes) {
            std::fprintf(stderr, "[FATAL] %s packet seq=%llu invalid length=%zu (expected %u)\n",
                         how, static_cast<unsigned long long>(seq), len, cli.m2.packet_bytes);
            byte_exact_ok = false;
            return false;
        }
        fill_deterministic_payload(expected_buf.data(), cli.m2.packet_bytes, payload_seed, seq);
        if (std::memcmp(expected_buf.data(), ptr, cli.m2.packet_bytes) != 0) {
            std::fprintf(stderr, "[FATAL] Byte-exact verification FAILED for %s seq=%llu!\n",
                         how, static_cast<unsigned long long>(seq));
            byte_exact_ok = false;
            return false;
        }
        verified_packets++;
        return true;
    };

    auto verify_payload_exact = [&](uint64_t seq, const std::vector<uint8_t>& got, const char* how) -> bool {
        return verify_payload_ptr_exact(seq, got.data(), got.size(), how);
    };

    auto finalize_runtime_unsupported = [&](CodecStatus ust, const std::string& uerr) -> int {
        std::string ferr;
        if (!channel.flush_all(&ferr)) {
            std::fprintf(stderr, "[FATAL] UdpChannel::flush_all failed during unsupported exit: %s\n",
                         ferr.c_str());
            return 1;
        }
        if (!channel.verify_no_kernel_drops(&ferr)) {
            std::fprintf(stderr, "[FATAL] Kernel UDP drop check failed during unsupported exit: %s\n",
                         ferr.c_str());
            return 1;
        }
        const ChannelStats ch_st = channel.stats(0u);
        emit_unsupported(cli, ust, uerr, ch_st.kernel_udp_drops,
                         ch_st.udp_sent_datagrams, ch_st.udp_recv_datagrams,
                         source_packets_sent, repair_packets_sent);
        return 0;
    };

    auto record_repair_coverage = [&](const Mode2WirePacket& rw) {
        if (rw.repair_win_end_excl >= rw.repair_win_start) {
            const uint64_t cov = rw.repair_win_end_excl - rw.repair_win_start;
            observed_win_samples++;
            observed_win_min = std::min(observed_win_min, cov);
            observed_win_max = std::max(observed_win_max, cov);
        }
    };

    auto drain_receiver = [&]() -> bool {
        ReceivedDatagram rd;
        while (channel.poll_recv(rd)) {
            const uint8_t* inner_ptr = rd.payload.data();
            size_t inner_len = rd.payload.size();
            RelativeAnchor anchor{};
            const RelativeAnchor* anchor_ptr = nullptr;

            if (use_auth_envelope) {
                if (rd.payload.size() < kSimAuthHeaderBytes + 1u) {
                    auth_mac_failures++;
                    std::fprintf(stderr, "[FATAL] Truncated authenticated relative datagram\n");
                    return false;
                }
                const uint64_t dseq = get_le64(rd.payload.data() + 0u);
                const uint64_t auth_anchor_seq = get_le64(rd.payload.data() + 8u);
                inner_ptr = rd.payload.data() + kSimAuthHeaderBytes;
                inner_len = rd.payload.size() - kSimAuthHeaderBytes;
                const auto expected_mac = hmac_sha256(
                    auth_session_key.data(), auth_session_key.size(),
                    rd.payload.data(), 16u,
                    inner_ptr, inner_len);
                if (!constant_time_equal(rd.payload.data() + 16u, expected_mac.data(), 8u)) {
                    auth_mac_failures++;
                    std::fprintf(stderr, "[FATAL] Authenticated transport HMAC-SHA256 mismatch\n");
                    return false;
                }
                anchor.min_win_start =
                    (auth_anchor_seq > cli.m2.window_packets) ? (auth_anchor_seq - cli.m2.window_packets) : 0u;
                anchor.max_win_start = auth_anchor_seq;
                anchor_ptr = &anchor;
                if (!auth_replay_win.accept(dseq)) {
                    // Record first authentic source arrival on the raw baseline even when the
                    // transport anti-replay window rejects a stale arrival before FEC decoding
                    // (uses this datagram's MAC-verified anchor so F2 & all framings decode cleanly).
                    uint64_t stale_seq = 0u;
                    const uint8_t* stale_payload = nullptr;
                    if (peek_mode2_source_datagram(cli.m2, inner_ptr, inner_len, anchor_ptr,
                                                   stale_seq, stale_payload) &&
                        stale_seq < total_source_pkts) {
                        auto& tr = pkts[stale_seq];
                        if (!tr.raw_direct_rx) {
                            if (!verify_payload_ptr_exact(stale_seq, stale_payload,
                                                          cli.m2.packet_bytes, "direct-stale-raw")) {
                                return false;
                            }
                            tr.raw_direct_rx = true;
                            tr.raw_arrival_us = rd.arrival_time_us;
                        }
                    }
                    auth_replays_rejected++;
                    continue;
                }
            }

            Mode2FeedResult fres{};
            std::string ferr;
            const CodecStatus fst = dec->feed_datagram(
                inner_ptr, inner_len, fres, anchor_ptr, &ferr);
            decode_feed_us.push_back(fres.decode_cpu_us);

            const double dec_start_us = std::max<double>(static_cast<double>(rd.arrival_time_us), decoder_free_us);
            const double dec_done_us = dec_start_us + fres.decode_cpu_us;
            decoder_free_us = dec_done_us;

            // InternalError is strictly FATAL for ALL codecs;
            // explicit protocol horizon limits propagate cleanly as structured unsupported results.
            if (fst != CodecStatus::Ok && fst != CodecStatus::NeedMore && fst != CodecStatus::DuplicatePacket) {
                if (is_unsupported_status(fst)) {
                    runtime_unsupported_status = fst;
                    runtime_unsupported_err = ferr;
                    return false;
                }
                std::fprintf(stderr, "[FATAL] feed_datagram failed (%s): %s\n",
                             codec_status_name(fst), ferr.c_str());
                return false;
            }

            // Count decoder-admitted transport duplicates (after replay-window rejection when auth is active).
            if (rd.was_duplicated) {
                if (fres.is_repair) {
                    transport_dup_repair_datagrams++;
                } else {
                    transport_dup_source_datagrams++;
                }
            }

            if (!fres.is_repair) {
                if (fres.source_seq >= total_source_pkts) {
                    std::fprintf(stderr, "[FATAL] Direct source_seq=%llu out of range\n",
                                 static_cast<unsigned long long>(fres.source_seq));
                    return false;
                }
                auto& tr = pkts[fres.source_seq];
                const bool need_verify = !tr.raw_direct_rx || !tr.post_fec_direct_rx;
                if (need_verify) {
                    if (!verify_payload_exact(fres.source_seq, fres.source_payload,
                                              (fst == CodecStatus::DuplicatePacket) ? "direct-late" : "direct")) {
                        return false;
                    }
                }
                if (!tr.raw_direct_rx) {
                    tr.raw_direct_rx = true;
                    tr.raw_arrival_us = rd.arrival_time_us;
                }
                if (!tr.post_fec_direct_rx) {
                    tr.post_fec_direct_rx = true;
                    tr.post_fec_direct_done_us = dec_done_us;
                    if (tr.recovered_fec) {
                        preemptive_fec_recoveries++;
                    }
                } else if (fst == CodecStatus::DuplicatePacket) {
                    dup_source_packets_ignored++;
                    dup_packets_ignored++;
                }
            } else if (fst == CodecStatus::DuplicatePacket) {
                dup_repair_packets_ignored++;
                dup_packets_ignored++;
            }

            // Always verify and drain fres.recovered across ALL nonfatal statuses.
            for (const auto& rec : fres.recovered) {
                if (!verify_payload_exact(rec.seq, rec.payload, "recovered")) {
                    return false;
                }
                auto& tr = pkts[rec.seq];
                if (!tr.recovered_fec) {
                    tr.recovered_fec = true;
                    tr.post_fec_recov_done_us = dec_done_us;
                }
            }
        }
        return true;
    };

    // Pre-drain before CCat virtual-clock prediction ONLY when UdpChannel's exact non-mutating
    // admission check predicts recoverable backpressure (matching send()'s real impairment drops,
    // duplicates, late-join gates, due-packet subtraction, and byte+packet headroom). Loops until
    // projected admitted copies actually fit, and tracks proactive pre-drains separately from
    // rejected-send `backpressure_retries`.
    auto ensure_ccat_send_headroom = [&](size_t est_inner_len,
                                         uint64_t& submit_us,
                                         uint64_t& pred_dep_us,
                                         std::string* herr) -> bool {
        if (cli.m2.codec != Mode2CodecId::CCat) {
            pred_dep_us = submit_us;
            return true;
        }
        const size_t pred_len = std::min(
            est_inner_len + (use_auth_envelope ? kSimAuthHeaderBytes : 0u), kMaxUdpDatagramBytes);
        for (;;) {
            UdpChannel::SendAdmissionCheck chk{};
            if (!channel.check_send_admission(pred_len, submit_us, chk, herr)) {
                return false;
            }
            if (chk.would_admit) {
                pred_dep_us = chk.paced_departure_us;
                return true;
            }
            if (!chk.backpressured || chk.next_drain_time_us == 0u) {
                pred_dep_us = chk.paced_departure_us;
                return true;
            }
            const uint64_t step_us = std::max(channel.current_sim_time_us(), chk.next_drain_time_us);
            if (!channel.advance_clock_and_pump(step_us, herr)) {
                return false;
            }
            if (!drain_receiver()) {
                return false;
            }
            backpressure_pre_drains++;
            submit_us = std::max(submit_us, channel.current_sim_time_us());
        }
    };

    // Recoverable UdpChannel backpressure loop (BUG-09 / S9): preserves already-encoded datagram
    // and single-issued authenticated envelope across retries without double-counting auth bytes.
    auto send_wire_datagram = [&](const std::vector<uint8_t>& inner,
                                  uint64_t auth_anchor_seq,
                                  uint64_t send_us,
                                  std::string* send_err) -> bool {
        const uint8_t* tx_ptr = inner.data();
        size_t tx_len = inner.size();
        if (use_auth_envelope) {
            const uint64_t dseq = next_auth_dgram_seq++;
            wrapped_tx_buf.resize(kSimAuthHeaderBytes + inner.size());
            put_le64(wrapped_tx_buf.data() + 0u, dseq);
            put_le64(wrapped_tx_buf.data() + 8u, auth_anchor_seq);
            const auto mac = hmac_sha256(
                auth_session_key.data(), auth_session_key.size(),
                wrapped_tx_buf.data(), 16u,
                inner.data(), inner.size());
            std::memcpy(wrapped_tx_buf.data() + 16u, mac.data(), 8u);
            if (!inner.empty()) {
                std::memcpy(wrapped_tx_buf.data() + kSimAuthHeaderBytes, inner.data(), inner.size());
            }
            tx_ptr = wrapped_tx_buf.data();
            tx_len = wrapped_tx_buf.size();
        }
        uint64_t attempt_us = send_us;
        for (;;) {
            if (channel.send(tx_ptr, tx_len, attempt_us, send_err)) {
                if (use_auth_envelope) {
                    transport_auth_header_bytes_total += kSimAuthHeaderBytes;
                }
                return true;
            }
            if (!channel.last_send_backpressured()) {
                return false;
            }
            uint64_t dep_us = attempt_us;
            (void)channel.predict_departure_time_us(tx_len, attempt_us, dep_us, nullptr);
            uint64_t next_arr_us = 0u;
            if (!channel.peek_earliest_pending_arrival_after_us(dep_us, next_arr_us) &&
                !channel.peek_earliest_pending_arrival_us(next_arr_us)) {
                return false;
            }
            const uint64_t step_us = std::max(channel.current_sim_time_us(), next_arr_us);
            if (!channel.advance_clock_and_pump(step_us, send_err)) {
                return false;
            }
            if (!drain_receiver()) {
                return false;
            }
            backpressure_retries++;
            attempt_us = std::max(attempt_us, channel.current_sim_time_us());
        }
    };

    const uint64_t wall_t0_ns = steady_now_ns();
    RepairAccumulator repair_acc{};
    uint64_t last_send_us = 0u;
    uint64_t latest_emitted_seq = 0u;
    Mode2WirePacket wire;
    Mode2WirePacket rep_wire;

    for (uint64_t seq = 0; seq < total_source_pkts; ++seq) {
        const double cap_dbl = static_cast<double>(seq) * pkt_interval_us;
        if (!std::isfinite(cap_dbl) || cap_dbl > static_cast<double>(kMaxSimTimeUs)) {
            std::fprintf(stderr, "[ERROR] Packet capture timestamp overflows simulated clock\n");
            return 2;
        }
        uint64_t capture_us = static_cast<uint64_t>(std::llround(cap_dbl));
        uint64_t submit_us = std::max({capture_us, last_send_us, channel.current_sim_time_us()});

        fill_deterministic_payload(src_buf.data(), cli.m2.packet_bytes, payload_seed, seq);
        uint64_t pred_src_dep_us = submit_us;
        if (cli.m2.codec == Mode2CodecId::CCat) {
            size_t est_src_len = enc->source_datagram_bytes(seq);
            if (est_src_len == 0u) {
                est_src_len = 1u + ccat_leb128_bytes(seq) + static_cast<size_t>(cli.m2.packet_bytes);
            }
            if (!ensure_ccat_send_headroom(est_src_len, submit_us, pred_src_dep_us, &err)) {
                if (is_unsupported_status(runtime_unsupported_status)) {
                    return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
                }
                std::fprintf(stderr, "[FATAL] CCat pre-drain failed: %s\n", err.c_str());
                return 1;
            }
        }
        last_send_us = std::max(last_send_us, submit_us);
        enc->set_virtual_time_us(pred_src_dep_us);
        st = enc->emit_source(seq, src_buf.data(), cli.m2.packet_bytes, wire, &err);
        if (st != CodecStatus::Ok) {
            if (is_unsupported_status(st)) {
                return finalize_runtime_unsupported(st, err);
            }
            std::fprintf(stderr, "[FATAL] emit_source(seq=%llu) failed (%s): %s\n",
                         static_cast<unsigned long long>(seq), codec_status_name(st), err.c_str());
            return 1;
        }

        const uint64_t tx_idx = channel.sender_stats().tx_submitted;
        if (!send_wire_datagram(wire.datagram, seq, submit_us, &err)) {
            if (is_unsupported_status(runtime_unsupported_status)) {
                return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
            }
            std::fprintf(stderr, "[FATAL] UdpChannel::send(source) failed: %s\n", err.c_str());
            return 1;
        }
        source_packets_sent++;
        source_header_bytes_total += wire.header_bytes;
        latest_emitted_seq = seq;
        const uint64_t actual_send_us = channel.sender_stats().last_send_time_us;
        last_send_us = std::max(last_send_us, actual_send_us);
        auto& tr = pkts[seq];
        tr.tx_index = tx_idx;
        tr.capture_time_us = capture_us;
        tr.send_time_us = actual_send_us;
        tr.eligible = !channel.last_send_dropped_late_join(0u);

        if (!drain_receiver()) {
            if (is_unsupported_status(runtime_unsupported_status)) {
                return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
            }
            return 1;
        }

        const uint32_t scheduled_repairs = repair_acc.step(cli.repair_rate);
        for (uint32_t ri = 0; ri < scheduled_repairs; ++ri) {
            uint64_t rep_submit_us = std::max(last_send_us, channel.current_sim_time_us());
            uint64_t pred_rep_dep_us = rep_submit_us;
            if (cli.m2.codec == Mode2CodecId::CCat) {
                const uint64_t est_ws = (latest_emitted_seq + 1u > cli.m2.window_packets)
                                            ? (latest_emitted_seq + 1u - cli.m2.window_packets)
                                            : 0u;
                const size_t est_rep_len = 2u + ccat_leb128_bytes(est_ws) + 2u +
                                           static_cast<size_t>(cli.m2.packet_bytes);
                if (!ensure_ccat_send_headroom(est_rep_len, rep_submit_us, pred_rep_dep_us, &err)) {
                    if (is_unsupported_status(runtime_unsupported_status)) {
                        return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
                    }
                    std::fprintf(stderr, "[FATAL] CCat pre-drain(repair) failed: %s\n", err.c_str());
                    return 1;
                }
            }
            enc->set_virtual_time_us(pred_rep_dep_us);
            st = enc->emit_repair(rep_wire, &err);
            if (st == CodecStatus::NeedMore) {
                emit_repair_need_more++;
                continue;
            }
            if (st != CodecStatus::Ok) {
                if (is_unsupported_status(st)) {
                    return finalize_runtime_unsupported(st, err);
                }
                std::fprintf(stderr, "[FATAL] emit_repair failed (%s): %s\n",
                             codec_status_name(st), err.c_str());
                return 1;
            }

            if (!send_wire_datagram(rep_wire.datagram, latest_emitted_seq, rep_submit_us, &err)) {
                if (is_unsupported_status(runtime_unsupported_status)) {
                    return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
                }
                std::fprintf(stderr, "[FATAL] UdpChannel::send(repair) failed: %s\n", err.c_str());
                return 1;
            }
            record_repair_coverage(rep_wire);
            emit_repair_us.push_back(rep_wire.encode_cpu_us);
            repair_packets_sent++;
            repair_header_bytes_total += rep_wire.header_bytes;
            repair_payload_wire_bytes_total += rep_wire.payload_wire_bytes;
            last_send_us = std::max(last_send_us, channel.sender_stats().last_send_time_us);
            if (!drain_receiver()) {
                if (is_unsupported_status(runtime_unsupported_status)) {
                    return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
                }
                return 1;
            }
        }
    }

    for (uint32_t t = 0; t < cli.tail_flush_repairs; ++t) {
        uint64_t tail_us = std::max(last_send_us + 500u, channel.current_sim_time_us());
        uint64_t pred_tail_dep_us = tail_us;
        if (cli.m2.codec == Mode2CodecId::CCat) {
            const uint64_t est_ws = (latest_emitted_seq + 1u > cli.m2.window_packets)
                                        ? (latest_emitted_seq + 1u - cli.m2.window_packets)
                                        : 0u;
            const size_t est_rep_len = 2u + ccat_leb128_bytes(est_ws) + 2u +
                                       static_cast<size_t>(cli.m2.packet_bytes);
            if (!ensure_ccat_send_headroom(est_rep_len, tail_us, pred_tail_dep_us, &err)) {
                if (is_unsupported_status(runtime_unsupported_status)) {
                    return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
                }
                std::fprintf(stderr, "[FATAL] CCat pre-drain(tail) failed: %s\n", err.c_str());
                return 1;
            }
        }
        enc->set_virtual_time_us(pred_tail_dep_us);
        st = enc->emit_repair(rep_wire, &err);
        if (st == CodecStatus::NeedMore) {
            emit_repair_need_more++;
            continue;
        }
        if (st != CodecStatus::Ok) {
            if (is_unsupported_status(st)) {
                return finalize_runtime_unsupported(st, err);
            }
            std::fprintf(stderr, "[FATAL] tail emit_repair failed (%s): %s\n",
                         codec_status_name(st), err.c_str());
            return 1;
        }
        if (!send_wire_datagram(rep_wire.datagram, latest_emitted_seq, tail_us, &err)) {
            if (is_unsupported_status(runtime_unsupported_status)) {
                return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
            }
            std::fprintf(stderr, "[FATAL] UdpChannel::send(tail repair) failed: %s\n", err.c_str());
            return 1;
        }
        record_repair_coverage(rep_wire);
        emit_repair_us.push_back(rep_wire.encode_cpu_us);
        repair_packets_sent++;
        repair_header_bytes_total += rep_wire.header_bytes;
        repair_payload_wire_bytes_total += rep_wire.payload_wire_bytes;
        last_send_us = std::max(last_send_us, channel.sender_stats().last_send_time_us);
        if (!drain_receiver()) {
            if (is_unsupported_status(runtime_unsupported_status)) {
                return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
            }
            return 1;
        }
    }

    if (!channel.flush_all(&err)) {
        std::fprintf(stderr, "[FATAL] UdpChannel::flush_all failed: %s\n", err.c_str());
        return 1;
    }
    if (!drain_receiver()) {
        if (is_unsupported_status(runtime_unsupported_status)) {
            return finalize_runtime_unsupported(runtime_unsupported_status, runtime_unsupported_err);
        }
        return 1;
    }
    if (!channel.verify_no_kernel_drops(&err)) {
        std::fprintf(stderr, "[FATAL] %s\n", err.c_str());
        return 1;
    }
    const double wall_ms = static_cast<double>(steady_now_ns() - wall_t0_ns) / 1e6;

    // Aggregate raw vs serialized post-FEC deadlines and preemptive FEC saves (anchored at capture_time_us).
    uint64_t src_eligible = 0u;
    uint64_t src_raw_direct = 0u;
    uint64_t src_post_fec_direct = 0u;
    uint64_t raw_on_time = 0u;
    uint64_t dropped_recov_on_time = 0u;
    uint64_t dropped_recov_late = 0u;
    uint64_t preemptive_deadline_saves = 0u;
    uint64_t post_fec_on_time = 0u;
    uint64_t unrecovered = 0u;

    std::vector<double> g2g_ms;
    std::vector<double> fec_recov_ms;
    g2g_ms.reserve(total_source_pkts);

    for (uint64_t seq = 0; seq < total_source_pkts; ++seq) {
        const auto& tr = pkts[seq];
        if (!tr.eligible) {
            continue;
        }
        src_eligible++;

        if (tr.recovered_fec) {
            const double fec_lat_ms =
                std::max(0.0, tr.post_fec_recov_done_us - static_cast<double>(tr.capture_time_us)) / 1000.0;
            fec_recov_ms.push_back(fec_lat_ms);
        }

        // Raw baseline: pure network arrival from capture time (ZERO FEC decode time charged,
        // and unaffected by transport anti-replay rejection of stale authentic packets).
        bool raw_hit = false;
        if (tr.raw_direct_rx) {
            src_raw_direct++;
            const double raw_lat_ms =
                (tr.raw_arrival_us >= tr.capture_time_us
                     ? static_cast<double>(tr.raw_arrival_us - tr.capture_time_us)
                     : 0.0) / 1000.0;
            raw_hit = (raw_lat_ms <= cli.deadline_ms);
            if (raw_hit) {
                raw_on_time++;
            }
        }

        // Post-FEC timeline: earliest of serialized admitted direct completion or serialized FEC recovery.
        if (tr.post_fec_direct_rx) {
            src_post_fec_direct++;
            double eff_done_us = tr.post_fec_direct_done_us;
            if (tr.recovered_fec) {
                eff_done_us = std::min(eff_done_us, tr.post_fec_recov_done_us);
            }
            const double eff_lat_ms =
                std::max(0.0, eff_done_us - static_cast<double>(tr.capture_time_us)) / 1000.0;
            g2g_ms.push_back(eff_lat_ms);
            if (eff_lat_ms <= cli.deadline_ms) {
                post_fec_on_time++;
                if (!raw_hit && tr.recovered_fec) {
                    preemptive_deadline_saves++;
                }
            }
        } else if (tr.recovered_fec) {
            const double lat_ms =
                std::max(0.0, tr.post_fec_recov_done_us - static_cast<double>(tr.capture_time_us)) / 1000.0;
            g2g_ms.push_back(lat_ms);
            if (lat_ms <= cli.deadline_ms) {
                post_fec_on_time++;
                if (!tr.raw_direct_rx) {
                    dropped_recov_on_time++;
                } else if (!raw_hit) {
                    preemptive_deadline_saves++;
                }
            } else {
                dropped_recov_late++;
            }
        } else {
            unrecovered++;
        }
    }

    const uint64_t total_fec_on_time_saves = dropped_recov_on_time + preemptive_deadline_saves;
    const uint64_t src_dropped_raw = src_eligible - src_raw_direct;
    const uint64_t post_fec_delivered = src_eligible - unrecovered;

    const double raw_loss_pct =
        (src_eligible > 0u) ? (100.0 * static_cast<double>(src_dropped_raw) / static_cast<double>(src_eligible)) : 0.0;
    const double post_fec_loss_pct =
        (src_eligible > 0u) ? (100.0 * static_cast<double>(unrecovered) / static_cast<double>(src_eligible)) : 0.0;
    const double raw_deadline_hit_pct =
        (src_eligible > 0u) ? (100.0 * static_cast<double>(raw_on_time) / static_cast<double>(src_eligible)) : 0.0;
    const double deadline_hit_rate_pct =
        (src_eligible > 0u) ? (100.0 * static_cast<double>(post_fec_on_time) / static_cast<double>(src_eligible)) : 0.0;
    const double post_fec_delivery_pct =
        (src_eligible > 0u) ? (100.0 * static_cast<double>(post_fec_delivered) / static_cast<double>(src_eligible)) : 0.0;

    const auto g2g_lat = compute_latency_stats(g2g_ms);
    const auto fec_lat = compute_latency_stats(fec_recov_ms);
    const auto enc_lat = compute_latency_stats(emit_repair_us);
    const auto dec_lat = compute_latency_stats(decode_feed_us);

    const ChannelStats ch_st = channel.stats(0u);
    const SenderStats s_st = channel.sender_stats();
    const uint64_t raw_payload_bytes_total = source_packets_sent * static_cast<uint64_t>(cli.m2.packet_bytes);
    const uint64_t ip_udp_header_bytes_total =
        (source_packets_sent + repair_packets_sent) * static_cast<uint64_t>(kIpv4UdpHeaderBytes);
    const uint64_t codec_header_bytes_total = source_header_bytes_total + repair_header_bytes_total;
    const double avg_src_hdr =
        (source_packets_sent > 0u) ? (static_cast<double>(source_header_bytes_total) / static_cast<double>(source_packets_sent)) : 0.0;
    const double avg_rep_hdr =
        (repair_packets_sent > 0u) ? (static_cast<double>(repair_header_bytes_total) / static_cast<double>(repair_packets_sent)) : 0.0;
    const double codec_header_overhead_pct =
        (raw_payload_bytes_total > 0u)
            ? (100.0 * static_cast<double>(codec_header_bytes_total) / static_cast<double>(raw_payload_bytes_total))
            : 0.0;
    const double total_wire_overhead_pct =
        (raw_payload_bytes_total > 0u)
            ? (100.0 * (static_cast<double>(s_st.tx_wire_bytes) - static_cast<double>(raw_payload_bytes_total)) /
               static_cast<double>(raw_payload_bytes_total))
            : 0.0;

    const double nominal_duration_s = static_cast<double>(total_source_pkts) / cli.pps;
    const uint64_t actual_tx_span_us =
        (s_st.tx_submitted > 0u && s_st.last_send_time_us >= s_st.first_send_time_us)
            ? (s_st.last_send_time_us - s_st.first_send_time_us)
            : 0u;
    const double actual_tx_span_s = static_cast<double>(actual_tx_span_us) / 1e6;
    const bool has_achieved_span = (actual_tx_span_us > 0u);
    const double requested_media_kbps =
        (nominal_duration_s > 0.0) ? ((static_cast<double>(raw_payload_bytes_total) * 8.0) / (nominal_duration_s * 1000.0)) : 0.0;
    const double nominal_wire_kbps =
        (nominal_duration_s > 0.0) ? ((static_cast<double>(s_st.tx_wire_bytes) * 8.0) / (nominal_duration_s * 1000.0)) : 0.0;
    const double achieved_wire_kbps =
        has_achieved_span ? ((static_cast<double>(s_st.tx_wire_bytes) * 8.0) / (actual_tx_span_s * 1000.0)) : 0.0;

    if (cli.json_output) {
        JsonLine j;
        j.kv_str("app", "udp_voip_gaming")
            .kv_str("status", "ok")
            .kv_str("build_type", SERVAL_SIM_BUILD_TYPE)
            .kv_str("codec", mode2_codec_name(cli.m2.codec))
            .kv_str("variant", enc->variant_name())
            .kv_str("framing", effective_framing_name(cli.m2))
            .kv_str("field", effective_field_name(cli.m2))
            .kv_str("transport_mode", effective_transport_name(cli))
            .kv_str("relative_anchor_mode",
                    use_auth_envelope ? "per_datagram_hmac_sha256_replay_window_24b" : "none")
            .kv_u64("key_seed", (cli.m2.codec == Mode2CodecId::Serval) ? cli.m2.key_seed : 0u)
            .kv_u64("window", cli.m2.window_packets)
            .kv_u64("configured_window_packets", cli.m2.window_packets)
            .kv_u64("ccat_window_msec",
                    (cli.m2.codec == Mode2CodecId::CCat) ? cli.m2.ccat_window_msec : 0u)
            .kv_u64("observed_repair_window_samples", observed_win_samples)
            .kv_opt_u64("observed_repair_window_min", observed_win_samples > 0u, observed_win_min)
            .kv_opt_u64("observed_repair_window_max", observed_win_samples > 0u, observed_win_max)
            .kv_opt_u64("effective_window_packets", observed_win_samples > 0u, observed_win_max)
            .kv_u64("packet_bytes", cli.m2.packet_bytes)
            .kv_dbl_exact("pps", cli.pps)
            .kv_u64("packets_total", total_source_pkts)
            .kv_dbl_exact("deadline_ms", cli.deadline_ms)
            .kv_dbl_exact("repair_rate", cli.repair_rate)
            .kv_u64("tail_flush_repairs", cli.tail_flush_repairs);
        append_channel_config_json(j, cli.ch, /*independent_loss_per_rx=*/false);
        j.kv_u64("source_packets_sent", source_packets_sent)
            .kv_u64("repair_packets_sent", repair_packets_sent)
            .kv_u64("emit_repair_need_more", emit_repair_need_more)
            .kv_u64("source_packets_eligible", src_eligible)
            .kv_u64("source_packets_direct", src_raw_direct)
            .kv_u64("source_packets_post_fec_direct", src_post_fec_direct)
            .kv_u64("raw_on_time_count", raw_on_time)
            .kv_u64("recovered_on_time_count", total_fec_on_time_saves)
            .kv_u64("dropped_recovered_on_time_count", dropped_recov_on_time)
            .kv_u64("preemptive_fec_deadline_saves", preemptive_deadline_saves)
            .kv_u64("recovered_late_count", dropped_recov_late)
            .kv_u64("post_fec_on_time_count", post_fec_on_time)
            .kv_u64("unrecovered_count", unrecovered)
            .kv_dbl("raw_packet_loss_pct", raw_loss_pct, 4)
            .kv_dbl("post_fec_packet_loss_pct", post_fec_loss_pct, 4)
            .kv_dbl("raw_deadline_hit_pct", raw_deadline_hit_pct, 4)
            .kv_dbl("deadline_hit_rate_pct", deadline_hit_rate_pct, 4)
            .kv_dbl("post_fec_delivery_pct", post_fec_delivery_pct, 4)
            .kv_u64("g2g_samples", g2g_lat.count)
            .kv_opt_dbl("g2g_p50_ms", g2g_lat.count > 0u, g2g_lat.p50, 4)
            .kv_opt_dbl("g2g_p99_ms", g2g_lat.count > 0u, g2g_lat.p99, 4)
            .kv_opt_dbl("g2g_p999_ms", g2g_lat.count > 0u, g2g_lat.p999, 4)
            .kv_u64("fec_recovery_samples", fec_lat.count)
            .kv_opt_dbl("fec_recovery_p50_ms", fec_lat.count > 0u, fec_lat.p50, 4)
            .kv_opt_dbl("fec_recovery_p99_ms", fec_lat.count > 0u, fec_lat.p99, 4)
            .kv_opt_dbl("fec_recovery_p999_ms", fec_lat.count > 0u, fec_lat.p999, 4)
            .kv_u64("emit_repair_samples", enc_lat.count)
            .kv_opt_dbl("emit_repair_p50_us", enc_lat.count > 0u, enc_lat.p50, 3)
            .kv_opt_dbl("emit_repair_p99_us", enc_lat.count > 0u, enc_lat.p99, 3)
            .kv_u64("decode_feed_samples", dec_lat.count)
            .kv_opt_dbl("decode_feed_p50_us", dec_lat.count > 0u, dec_lat.p50, 3)
            .kv_opt_dbl("decode_feed_p99_us", dec_lat.count > 0u, dec_lat.p99, 3)
            .kv_u64("raw_payload_bytes_total", raw_payload_bytes_total)
            .kv_u64("ip_udp_header_bytes_total", ip_udp_header_bytes_total)
            .kv_u64("codec_header_bytes_total", codec_header_bytes_total)
            .kv_u64("transport_auth_header_bytes_total", transport_auth_header_bytes_total)
            .kv_dbl("avg_source_header_bytes", avg_src_hdr, 2)
            .kv_dbl("avg_repair_header_bytes", avg_rep_hdr, 2)
            .kv_u64("repair_payload_wire_bytes_total", repair_payload_wire_bytes_total)
            .kv_u64("udp_tx_wire_bytes", s_st.tx_wire_bytes)
            .kv_u64("total_udp_wire_bytes", s_st.tx_wire_bytes)
            .kv_u64("udp_rx_wire_bytes", ch_st.rx_wire_bytes)
            .kv_dbl("codec_header_overhead_pct", codec_header_overhead_pct, 4)
            .kv_dbl("total_wire_overhead_pct", total_wire_overhead_pct, 4)
            .kv_dbl_exact("nominal_duration_s", nominal_duration_s)
            .kv_u64("first_departure_us", s_st.first_send_time_us)
            .kv_u64("last_departure_us", s_st.last_send_time_us)
            .kv_dbl_exact("actual_tx_span_s", actual_tx_span_s)
            .kv_dbl_exact("requested_media_kbps", requested_media_kbps)
            .kv_dbl_exact("nominal_wire_kbps", nominal_wire_kbps)
            .kv_opt_dbl_exact("achieved_wire_kbps", has_achieved_span, achieved_wire_kbps)
            .kv_opt_dbl_exact("wire_kbps", has_achieved_span, achieved_wire_kbps)
            .kv_u64("udp_sent_datagrams", ch_st.udp_sent_datagrams)
            .kv_u64("udp_recv_datagrams", ch_st.udp_recv_datagrams)
            .kv_u64("dropped_impairment", ch_st.dropped_impairment)
            .kv_u64("dropped_late_join", ch_st.dropped_late_join)
            .kv_u64("reordered_datagrams", ch_st.reordered_datagrams)
            .kv_u64("duplicated_datagrams", ch_st.duplicated_datagrams)
            .kv_u64("dup_packets_ignored", dup_packets_ignored)
            .kv_u64("dup_source_packets_ignored", dup_source_packets_ignored)
            .kv_u64("dup_repair_packets_ignored", dup_repair_packets_ignored)
            .kv_u64("transport_dup_source_datagrams", transport_dup_source_datagrams)
            .kv_u64("transport_dup_repair_datagrams", transport_dup_repair_datagrams)
            .kv_u64("preemptive_fec_recoveries", preemptive_fec_recoveries)
            .kv_u64("auth_replays_rejected", auth_replays_rejected)
            .kv_u64("auth_mac_failures", auth_mac_failures)
            .kv_u64("backpressure_retries", backpressure_retries)
            .kv_u64("backpressure_pre_drains", backpressure_pre_drains)
            .kv_opt_u64("encoder_workspace_bytes", enc->workspace_bytes_exact(), enc->workspace_bytes())
            .kv_bool("encoder_workspace_bytes_exact", enc->workspace_bytes_exact())
            .kv_opt_u64("decoder_workspace_bytes", dec->workspace_bytes_exact(), dec->workspace_bytes())
            .kv_bool("decoder_workspace_bytes_exact", dec->workspace_bytes_exact())
            .kv_u64("kernel_udp_drops", ch_st.kernel_udp_drops)
            .kv_u64("verified_packets", verified_packets)
            .kv_bool("byte_exact_verified", byte_exact_ok)
            .kv_u64("sender_port", channel.sender_port())
            .kv_u64("receiver_port", channel.receiver_port(0u))
            .kv_dbl("wall_elapsed_ms", wall_ms, 3);
        std::printf("%s\n", j.str().c_str());
    } else {
        KvTable t("UDP VoIP / Multiplayer Gaming Simulation");
        t.add("Codec / Variant", std::string(mode2_codec_name(cli.m2.codec)) + " (" + enc->variant_name() + ")");
        t.add("Framing / Field", std::string(effective_framing_name(cli.m2)) + " / " + effective_field_name(cli.m2));
        if (use_auth_envelope) {
            t.add("Authenticated Transport", "24 B HMAC-SHA256 + anti-replay envelope (OS CSPRNG key, on wire)");
        }
        t.add("Stream", std::to_string(total_source_pkts) + " pkts @ " + std::to_string(static_cast<int>(std::llround(cli.pps))) +
                            " pps, S=" + std::to_string(cli.m2.packet_bytes) + " B, W=" +
                            std::to_string(cli.m2.window_packets) + ", deadline=" + std::to_string(cli.deadline_ms) + " ms");
        t.add("UDP Loopback Ports", std::to_string(channel.sender_port()) + " -> " + std::to_string(channel.receiver_port(0u)));
        t.add_dbl("Raw Packet Loss", raw_loss_pct, 3, "%");
        t.add_dbl("Post-FEC Packet Loss", post_fec_loss_pct, 3, "%");
        t.add_dbl("Raw Deadline Hit Rate", raw_deadline_hit_pct, 3, "%");
        t.add_dbl("Post-FEC Deadline Hit Rate", deadline_hit_rate_pct, 3, "%");
        t.add("FEC Saves (drop/preempt/late)", std::to_string(dropped_recov_on_time) + " / " +
                                                   std::to_string(preemptive_deadline_saves) + " / " +
                                                   std::to_string(dropped_recov_late));
        t.add("G2G Latency (ms)", g2g_lat.count > 0u
                                      ? ("p50=" + std::to_string(g2g_lat.p50) + "  p99=" + std::to_string(g2g_lat.p99))
                                      : "n/a (0 samples)");
        t.add("FEC Recovery Latency (ms)", fec_lat.count > 0u
                                               ? ("p50=" + std::to_string(fec_lat.p50) + "  p99=" + std::to_string(fec_lat.p99))
                                               : "n/a (0 samples)");
        t.add("Avg Codec Hdr (src/rep)", std::to_string(avg_src_hdr) + " B / " + std::to_string(avg_rep_hdr) + " B");
        t.add_u64("Total UDP Wire Bytes", s_st.tx_wire_bytes);
        t.add_dbl("Codec Header Overhead", codec_header_overhead_pct, 3, "%");
        t.add_dbl("Total UDP Wire Overhead", total_wire_overhead_pct, 3, "%");
        if (has_achieved_span) {
            t.add_dbl("Achieved Wire Bitrate", achieved_wire_kbps, 2, "kbps");
        } else {
            t.add("Achieved Wire Bitrate", "n/a (0 span)");
        }
        t.add_u64("Kernel UDP Drops", ch_st.kernel_udp_drops);
        t.add("Byte-Exact Verified", byte_exact_ok ? ("YES (" + std::to_string(verified_packets) + " pkts)") : "NO");
        t.add_dbl("Wall Elapsed", wall_ms, 2, "ms");
        std::printf("%s", t.render().c_str());
    }

    return byte_exact_ok ? 0 : 1;
}
