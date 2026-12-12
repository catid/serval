// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Use Case 2: One-Way Optical Data Diode / Continuous Fountain Carousel.
//
// Streams continuous rateless repair datagrams over real Linux AF_INET /
// SOCK_DGRAM loopback UDP sockets starting from `--start-repair-id` (e.g.
// 0, 1M, 4B) at `--rate-mbps` with ZERO backchannel to N asynchronous
// receivers joining at staggered `--join-times` (e.g. 0,200,500 ms).
//
// Proves Serval's 2^32 horizon and 0-extra-packet exact-MDS decode (including
// Tier 2->3 and 65,536-packet epoch-straddle boundaries) vs Wirehair V1/V2
// and RaptorQ's hard RFC 6330 2^24 ESI wall, with mandatory memcmp + SHA-256
// verification on every receiver.

#include "adapters/sim_codecs.hpp"
#include "common/udp_channel.hpp"

#include "cheetah_rateless/fountain.hpp"

#include <time.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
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
using SteadyClock = std::chrono::steady_clock;

inline double wall_elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1) noexcept {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

inline uint64_t thread_cpu_ns() noexcept {
    timespec ts{};
    if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
               static_cast<uint64_t>(ts.tv_nsec);
    }
    return 0u;
}

inline double cpu_elapsed_us(uint64_t t0_ns, uint64_t t1_ns) noexcept {
    return (t1_ns >= t0_ns) ? (static_cast<double>(t1_ns - t0_ns) / 1000.0) : 0.0;
}

inline uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
    const uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

inline uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    const uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (a == 0u || b == 0u) return 0u;
    return (a > kMax / b) ? kMax : (a * b);
}

inline uint64_t checked_ceil_u64(double x) noexcept {
    if (std::isnan(x) || x <= 0.0) {
        return 0u;
    }
    if (std::isinf(x)) {
        return std::numeric_limits<uint64_t>::max();
    }
    const long double lx = std::ceil(static_cast<long double>(x));
    constexpr long double kTwoPow64 = 18446744073709551616.0L;
    if (lx >= kTwoPow64) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(lx);
}

// Strict ASCII unsigned decimal with optional single-letter K/M/B/G decimal suffix.
bool parse_u64_with_suffix(const char* s, uint64_t& out) noexcept {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    uint64_t base = 0u;
    const char* p = s;
    bool saw_digit = false;
    while (*p >= '0' && *p <= '9') {
        saw_digit = true;
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        if (base > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            return false;
        }
        base = base * 10u + digit;
        ++p;
    }
    if (!saw_digit) {
        return false;
    }
    uint64_t mult = 1u;
    if (*p != '\0') {
        if (p[1] != '\0') {
            return false;
        }
        switch (*p) {
            case 'k': case 'K': mult = 1000ULL; break;
            case 'm': case 'M': mult = 1000000ULL; break;
            case 'b': case 'B':
            case 'g': case 'G': mult = 1000000000ULL; break;
            default: return false;
        }
    }
    if (base > std::numeric_limits<uint64_t>::max() / mult) {
        return false;
    }
    out = base * mult;
    return true;
}

bool parse_join_times_ms(const char* s, std::vector<double>& out, std::string& err) {
    out.clear();
    if (s == nullptr || *s == '\0') {
        err = "Empty --join-times value";
        return false;
    }
    std::string_view sv(s);
    size_t pos = 0u;
    while (pos <= sv.size()) {
        const size_t comma = sv.find(',', pos);
        const std::string token(
            sv.substr(pos, (comma == std::string_view::npos) ? sv.size() - pos : comma - pos));
        double ms = 0.0;
        if (!parse_double_arg(token.c_str(), ms) || ms < 0.0 || ms > kMaxDelayMs) {
            err = "Invalid join time ms in --join-times (must be finite in [0, 1e9]): '" + token + "'";
            return false;
        }
        out.push_back(ms);
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1u;
    }
    if (out.empty()) {
        err = "--join-times requires at least one receiver join time";
        return false;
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

uint32_t min_mode1_header_bytes(Mode1Framing framing) noexcept {
    switch (framing) {
        case Mode1Framing::Legacy16: return 16u;
        case Mode1Framing::Compact:  return 4u;
        case Mode1Framing::Session4: return 4u;
        case Mode1Framing::Session6: return 6u;
        case Mode1Framing::Session8: return 8u;
    }
    return 4u;
}

struct DataDiodeCli {
    Mode1Config m1{};
    ChannelConfig ch{};
    uint64_t start_repair_id = 0u;
    std::vector<double> join_times_ms{0.0, 200.0, 500.0};
    bool join_times_explicit = false;
    bool join_delay_explicit = false;
    bool shared_loss = false;
    bool include_systematic = false;
    uint64_t max_tx_packets = 0u;  // 0 -> auto generous cap
    bool json_output = false;
    bool help = false;
};

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s [options]\n"
        "  Use Case 2: One-Way Optical Data Diode / Continuous Fountain Carousel\n\n"
        "  Diode & codec flags:\n"
        "    --codec <serval|wirehair|wirehair_v2|raptorq>\n"
        "                                       FEC codec (default: serval)\n"
        "    --framing <legacy16|compact|session4|session6|session8>\n"
        "                                       Wire packet framing (default: compact)\n"
        "    --policy <full|nodfs|minimal>      Serval encoder cache policy (default: full)\n"
        "    --incremental-epoch-rebase         Serval Wave D F3-Alt: amortize Tier-3 epoch rebase latency\n"
        "    --k <K>                            Object source packet count (default: 1024)\n"
        "    --packet-bytes <S>                 Source payload bytes/pkt (default: 1408)\n"
        "    --start-repair-id <u64[K|M|B]>     Starting 0-based repair index (default: 0; e.g. 0, 1M, 4B)\n"
        "    --join-times <t0,t1,...>           Comma-separated receiver join times in ms (default: 0,200,500)\n"
        "    --shared-loss                      Share one impairment trace across all receivers (default: independent)\n"
        "    --include-systematic               Start at packet_id=0 when start-repair-id==0 (default: pure repair carousel)\n"
        "    --max-packets <N>                  Safety carousel packet cap (0 = auto)\n"
        "    --json                             Emit strict one-line JSON summary\n"
        "    -h, --help                         Show this help\n\n"
        "  Note: --rate-mbps defaults to 100.0 Mbps for realistic carousel pacing (pass --rate-mbps 0 for unpaced).\n"
        "        --join-delay-ms sets a single receiver's join delay and cannot be combined with --join-times.\n"
        "        --join-after-packets applies uniformly to every configured receiver.\n\n"
        "%s",
        prog,
        channel_flags_help());
}

bool parse_cli(int argc, char** argv, DataDiodeCli& cli, std::string& err) {
    cli.m1.codec = Mode1CodecId::Serval;
    cli.m1.framing = Mode1Framing::Compact;
    cli.m1.policy = Mode1Policy::Full;
    cli.m1.k = 1024u;
    cli.m1.packet_bytes = 1408u;
    cli.ch.rate_mbps = 100.0;  // Realistic default optical diode bitrate for staggered join-times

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
        if (arg == "--shared-loss") {
            cli.shared_loss = true;
            continue;
        }
        if (arg == "--include-systematic") {
            cli.include_systematic = true;
            continue;
        }
        if (arg == "--incremental-epoch-rebase") {
            cli.m1.incremental_epoch_rebase = true;
            continue;
        }

        const bool is_join_delay = (arg == "--join-delay-ms");
        const int ch_rc = parse_channel_flag(argc, argv, i, cli.ch, err);
        if (ch_rc < 0) {
            return false;
        }
        if (ch_rc > 0) {
            if (is_join_delay) {
                cli.join_delay_explicit = true;
            }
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
            if (!parse_mode1_codec(val, cli.m1.codec)) {
                err = std::string("Invalid --codec: ") + val + " (expected serval|wirehair|wirehair_v2|raptorq)";
                return false;
            }
        } else if (arg == "--framing") {
            if (!need_val(val)) return false;
            if (!parse_mode1_framing(val, cli.m1.framing)) {
                err = std::string("Invalid --framing: ") + val +
                      " (expected legacy16|compact|session4|session6|session8)";
                return false;
            }
        } else if (arg == "--policy") {
            if (!need_val(val)) return false;
            if (!parse_mode1_policy(val, cli.m1.policy)) {
                err = std::string("Invalid --policy: ") + val + " (expected full|nodfs|minimal)";
                return false;
            }
        } else if (arg == "--k") {
            if (!need_val(val)) return false;
            if (!parse_u32_arg(val, cli.m1.k) || cli.m1.k == 0u) {
                err = std::string("Invalid --k: ") + val;
                return false;
            }
        } else if (arg == "--packet-bytes") {
            if (!need_val(val)) return false;
            if (!parse_u32_arg(val, cli.m1.packet_bytes) || cli.m1.packet_bytes == 0u) {
                err = std::string("Invalid --packet-bytes: ") + val;
                return false;
            }
        } else if (arg == "--start-repair-id") {
            if (!need_val(val)) return false;
            if (!parse_u64_with_suffix(val, cli.start_repair_id)) {
                err = std::string("Invalid --start-repair-id: ") + val;
                return false;
            }
        } else if (arg == "--join-times" || arg == "--join-times-ms") {
            if (!need_val(val)) return false;
            if (!parse_join_times_ms(val, cli.join_times_ms, err)) {
                return false;
            }
            cli.join_times_explicit = true;
        } else if (arg == "--max-packets") {
            if (!need_val(val)) return false;
            if (!parse_u64_arg(val, cli.max_tx_packets)) {
                err = std::string("Invalid --max-packets: ") + val;
                return false;
            }
        } else {
            err = std::string("Unknown argument: ") + std::string(arg);
            return false;
        }
    }

    // Reconcile --join-times vs --join-delay-ms explicitly (#1040 P1-12 / #1036 P1-17).
    if (cli.join_times_explicit && cli.join_delay_explicit) {
        err = "Cannot specify both --join-times and --join-delay-ms; use --join-times for per-receiver delays";
        return false;
    }
    if (!cli.join_times_explicit && cli.join_delay_explicit) {
        if (!std::isfinite(cli.ch.join_delay_ms) ||
            cli.ch.join_delay_ms < 0.0 ||
            cli.ch.join_delay_ms > kMaxDelayMs) {
            err = "Invalid --join-delay-ms (must be finite in [0, 1e9])";
            return false;
        }
        cli.join_times_ms = {cli.ch.join_delay_ms};
    }
    return true;
}

std::string format_join_times_json(const std::vector<double>& join_times_ms) {
    std::string out;
    out.push_back('[');
    char buf[64];
    for (size_t i = 0u; i < join_times_ms.size(); ++i) {
        if (i > 0u) out.push_back(',');
        const double v = (join_times_ms[i] == 0.0) ? 0.0 : join_times_ms[i];
        const auto res = std::to_chars(buf, buf + sizeof(buf), v);
        if (res.ec == std::errc{}) {
            out.append(buf, static_cast<size_t>(res.ptr - buf));
        } else {
            out.append("0");
        }
    }
    out.push_back(']');
    return out;
}

void kv_opt_u64(JsonLine& j, std::string_view key, bool present, uint64_t val) {
    if (present) {
        j.kv_u64(key, val);
    } else {
        j.kv_raw(key, "null");
    }
}

void kv_opt_dbl(JsonLine& j, std::string_view key, bool present, double val, int precision) {
    if (present) {
        j.kv_dbl(key, val, precision);
    } else {
        j.kv_raw(key, "null");
    }
}

struct DiodePostSendSnapshot {
    bool has_transport = false;
    uint64_t tx_packets = 0u;
    uint64_t tx_wire_bytes = 0u;
    uint64_t session_descriptor_bytes = 0u;
    bool has_tx_range = false;
    uint32_t first_tx_packet_id = 0u;
    uint32_t final_tx_packet_id = 0u;
    size_t completed_receivers = 0u;
    uint64_t stale_datagrams_ignored = 0u;
    uint64_t total_kernel_drops = 0u;
};

void emit_terminal_status(const DataDiodeCli& cli,
                          const char* status_tag,
                          const std::string& reason,
                          const DiodePostSendSnapshot& snap = {}) {
    if (cli.json_output) {
        JsonLine j;
        j.kv_str("app", "udp_data_diode")
            .kv_str("status", status_tag)
            .kv_str("error", reason)
            .kv_str("build_type", SERVAL_SIM_BUILD_TYPE)
            .kv_str("codec", mode1_codec_name(cli.m1.codec))
            .kv_str("framing", mode1_framing_name(cli.m1.framing))
            .kv_str("policy", mode1_policy_name(cli.m1.policy))
            .kv_bool("incremental_epoch_rebase", cli.m1.incremental_epoch_rebase)
            .kv_u64("k", cli.m1.k)
            .kv_u64("packet_bytes", cli.m1.packet_bytes)
            .kv_u64("start_repair_id", cli.start_repair_id);
        kv_opt_u64(j, "first_tx_packet_id", snap.has_tx_range, snap.first_tx_packet_id);
        kv_opt_u64(j, "final_tx_packet_id", snap.has_tx_range, snap.final_tx_packet_id);
        j.kv_u64("num_receivers", cli.join_times_ms.size())
            .kv_u64("completed_receivers", snap.completed_receivers)
            .kv_bool("shared_loss", cli.shared_loss)
            .kv_bool("include_systematic", cli.include_systematic)
            .kv_raw("join_times_ms", format_join_times_json(cli.join_times_ms));
        append_channel_config_json(j, cli.ch, /*independent_loss_per_rx=*/!cli.shared_loss);
        j.kv_u64("total_tx_packets", snap.tx_packets)
            .kv_u64("total_tx_wire_bytes", snap.tx_wire_bytes)
            .kv_u64("session_descriptor_bytes", snap.session_descriptor_bytes)
            .kv_u64("total_tx_wire_bytes_incl_descriptor", snap.tx_wire_bytes + snap.session_descriptor_bytes)
            .kv_u64("stale_datagrams_ignored", snap.stale_datagrams_ignored)
            .kv_bool("byte_exact_verified", false)
            .kv_u64("kernel_udp_drops", snap.total_kernel_drops);
        std::printf("%s\n", j.str().c_str());
    } else {
        KvTable t("UDP Data Diode Carousel Simulation (Unsupported Config)");
        t.add("Status", status_tag);
        t.add("Build Type", SERVAL_SIM_BUILD_TYPE);
        t.add("Codec", mode1_codec_name(cli.m1.codec));
        t.add("Framing", mode1_framing_name(cli.m1.framing));
        t.add("Policy", mode1_policy_name(cli.m1.policy));
        t.add_u64("K", cli.m1.k);
        t.add_u64("Packet Bytes (S)", cli.m1.packet_bytes);
        t.add_u64("Start Repair ID", cli.start_repair_id);
        if (snap.has_transport) {
            t.add("Receivers Completed",
                  std::to_string(snap.completed_receivers) + " / " + std::to_string(cli.join_times_ms.size()));
            t.add_u64("Total Carousel TX Pkts", snap.tx_packets);
            t.add_u64("Kernel UDP Drops", snap.total_kernel_drops);
        }
        t.add("Reason", reason);
        std::printf("%s", t.render().c_str());
    }
}

void emit_unsupported(const DataDiodeCli& cli,
                      CodecStatus st,
                      const std::string& reason,
                      const DiodePostSendSnapshot& snap = {}) {
    emit_terminal_status(cli, codec_status_tag(st), reason, snap);
}

// Checked, saturating TX cap derived from loss rate, periodic/single blackout survival,
// minimum reachable wire size, and initial pacing burst credit (#1040 P0-9/P1-13, #1092 R2-1A-P1-3).
uint64_t compute_auto_max_tx(const DataDiodeCli& cli) noexcept {
    double max_join_ms = 0.0;
    for (double jt : cli.join_times_ms) {
        max_join_ms = std::max(max_join_ms, jt);
    }
    const double min_wire_pkt =
        static_cast<double>(min_mode1_header_bytes(cli.m1.framing)) +
        static_cast<double>(cli.m1.packet_bytes) +
        static_cast<double>(kIpv4UdpHeaderBytes);
    const double debit_wire_pkt =
        cli.ch.multicast_pacing
            ? min_wire_pkt
            : (min_wire_pkt * static_cast<double>(cli.join_times_ms.size()));
    const double pkt_us = (cli.ch.rate_mbps > 0.0)
                              ? ((debit_wire_pkt * 8.0) / cli.ch.rate_mbps)
                              : static_cast<double>(kDefaultUnpacedStepUs);
    const uint64_t join_time_pkts =
        checked_ceil_u64((max_join_ms * 1000.0) / std::max(1e-6, pkt_us));
    const uint64_t burst_credit =
        (cli.ch.rate_mbps > 0.0)
            ? checked_ceil_u64(static_cast<double>(kMaxIpv4PacketBytes) / std::max(1.0, debit_wire_pkt))
            : 0u;
    const uint64_t join_pkts = sat_add_u64(
        sat_add_u64(sat_add_u64(join_time_pkts, burst_credit), cli.ch.join_after_packets), 512u);

    // Use direct Gilbert state survival probability so tiny positive survival (e.g. p_bg=1e-16)
    // never suffers 1 - eff_loss cancellation to 0 (#1173 R4-1A-P1-1).
    double surv = 1.0;
    if (cli.ch.loss_model == LossModel::Random) {
        surv = 1.0 - std::clamp(cli.ch.loss_rate, 0.0, 1.0);
    } else if (cli.ch.loss_model == LossModel::Gilbert) {
        GilbertParams gp{};
        std::string gerr;
        surv = derive_and_validate_gilbert(cli.ch, gp, gerr)
                   ? gp.effective_survival_rate
                   : (1.0 - std::clamp(cli.ch.loss_rate, 0.0, 1.0));
    }
    const uint64_t needed_survivors = (surv > 0.0)
        ? sat_add_u64(checked_ceil_u64((static_cast<double>(cli.m1.k) * 3.0) / surv), 512u)
        : sat_add_u64(static_cast<uint64_t>(cli.m1.k), 512u);
    uint64_t tail_pkts = needed_survivors;
    const uint64_t eff_blackout = resolve_effective_blackout_len(cli.ch);
    const bool permanent_blackout =
        (cli.ch.blackout_period > 0u && eff_blackout >= cli.ch.blackout_period);
    if (eff_blackout > 0u && !permanent_blackout) {
        if (cli.ch.blackout_period == 0u) {
            tail_pkts = sat_add_u64(tail_pkts, sat_mul_u64(eff_blackout, 2u));
        } else {
            // Tight saturating worst-phase periodic blackout bound: N + E * ceil(N / (P - E)) (#1131 R3-1A-P1-2).
            const uint64_t surv_per_period = cli.ch.blackout_period - eff_blackout;
            const uint64_t blackout_hits =
                (needed_survivors / surv_per_period) +
                ((needed_survivors % surv_per_period) != 0u ? 1u : 0u);
            tail_pkts = sat_add_u64(
                needed_survivors,
                sat_mul_u64(eff_blackout, blackout_hits));
        }
    }
    uint64_t budget = sat_add_u64(join_pkts, tail_pkts);
    // Permanent blackout (P > 0 && E >= P, independent of loss_model): clamp AFTER join allowances
    // to blackout_start so zero datagrams are submitted into permanent loss (#1224 R5-1A-P1-1).
    if (permanent_blackout) {
        budget = std::min(budget, cli.ch.blackout_start);
    }
    return budget;
}

struct ReceiverState {
    double join_ms = 0.0;
    uint64_t join_us = 0u;
    uint64_t join_after_packets = 0u;
    double effective_join_ms = 0.0;
    std::unique_ptr<IMode1Decoder> decoder;
    bool completed = false;
    bool verified = false;
    bool has_packet = false;
    uint32_t first_packet_id = 0u;
    uint32_t last_packet_id = 0u;
    uint64_t min_coord = std::numeric_limits<uint64_t>::max();
    uint64_t max_coord = 0u;
    bool straddled_epoch = false;
    uint64_t rx_packets_needed = 0u;
    uint64_t rx_wire_bytes_needed = 0u;
    uint64_t rx_header_bytes_needed = 0u;
    uint64_t stale_datagrams_ignored = 0u;
    uint64_t first_arrival_us = 0u;
    uint64_t complete_time_us = 0u;
    double join_to_complete_ms = 0.0;
    Mode1DecodeMetrics dm{};
};

}  // namespace

int main(int argc, char** argv) {
    DataDiodeCli cli;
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

    // Checked object_bytes sizing before allocation (#1040 P1-13).
    if (static_cast<uint64_t>(cli.m1.k) >
        std::numeric_limits<size_t>::max() / static_cast<uint64_t>(cli.m1.packet_bytes)) {
        std::fprintf(stderr, "[ERROR] k * packet_bytes overflows size_t\n");
        return 2;
    }
    const size_t object_bytes =
        static_cast<size_t>(cli.m1.k) * static_cast<size_t>(cli.m1.packet_bytes);

    // Checked horizon preflight BEFORE adding k + start_repair_id (#1040 P0-7).
    uint32_t base_packet_id = 0u;
    if (cli.include_systematic && cli.start_repair_id == 0u) {
        base_packet_id = 0u;
    } else {
        if (cli.start_repair_id >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - static_cast<uint64_t>(cli.m1.k)) {
            emit_unsupported(cli, CodecStatus::UnsupportedHorizon,
                             "k + start_repair_id exceeds 32-bit packet_id space");
            return 0;
        }
        base_packet_id = static_cast<uint32_t>(static_cast<uint64_t>(cli.m1.k) + cli.start_repair_id);
    }

    // Pre-flight check catches RaptorQ's 2^24 ESI wall and Wirehair/Serval K/S limits cleanly.
    CodecStatus st = validate_mode1_config(
        cli.m1, base_packet_id, /*max_block_id=*/0u, &err);
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] Invalid Mode 1 config (%s): %s\n", codec_status_name(st), err.c_str());
        return 2;
    }

    std::unique_ptr<IMode1Encoder> enc;
    st = create_mode1_encoder(cli.m1, enc, &err);
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] create_mode1_encoder failed (%s): %s\n", codec_status_name(st), err.c_str());
        return 1;
    }

    const uint32_t max_pid = enc->max_packet_id();
    if (base_packet_id > max_pid) {
        emit_unsupported(cli, CodecStatus::UnsupportedHorizon,
                         "base_packet_id exceeds codec max_packet_id=" + std::to_string(max_pid));
        return 0;
    }

    std::vector<uint8_t> object_src(object_bytes);
    for (uint32_t p = 0u; p < cli.m1.k; ++p) {
        fill_deterministic_payload(
            object_src.data() + static_cast<size_t>(p) * cli.m1.packet_bytes,
            cli.m1.packet_bytes,
            cli.ch.seed,
            p);
    }
    const std::string expected_sha = sha256_hex(object_src.data(), object_src.size());

    const uint64_t setup_t0 = thread_cpu_ns();
    st = enc->prepare_block(/*block_id=*/0u, object_src.data(), object_src.size(), &err);
    const uint64_t setup_t1 = thread_cpu_ns();
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] prepare_block failed: %s\n", err.c_str());
        return 1;
    }
    const double encoder_setup_us = cpu_elapsed_us(setup_t0, setup_t1);
    const auto& session_meta = enc->block_session_metadata();

    // Configure N asynchronous receivers joining at staggered --join-times + global --join-after-packets (#1040 P1-12).
    const size_t num_rx = cli.join_times_ms.size();
    std::vector<ReceiverJoinSpec> rx_specs(num_rx);
    std::vector<ReceiverState> rx_states(num_rx);
    for (size_t r = 0u; r < num_rx; ++r) {
        rx_specs[r].name = "rx" + std::to_string(r);
        rx_specs[r].join_delay_ms = cli.join_times_ms[r];
        rx_specs[r].join_after_packets = cli.ch.join_after_packets;
        rx_specs[r].independent_loss = !cli.shared_loss;

        rx_states[r].join_ms = cli.join_times_ms[r];
        rx_states[r].join_us = static_cast<uint64_t>(std::llround(cli.join_times_ms[r] * 1000.0));
        rx_states[r].join_after_packets = cli.ch.join_after_packets;
        st = create_mode1_decoder(cli.m1, rx_states[r].decoder, &err);
        if (st != CodecStatus::Ok) {
            std::fprintf(stderr, "[ERROR] create_mode1_decoder(rx%zu) failed: %s\n", r, err.c_str());
            return 1;
        }
        st = rx_states[r].decoder->reset_block(
            /*block_id=*/0u,
            session_meta.empty() ? nullptr : session_meta.data(),
            session_meta.size(),
            &err);
        if (st != CodecStatus::Ok) {
            std::fprintf(stderr, "[ERROR] reset_block(rx%zu) failed: %s\n", r, err.c_str());
            return 1;
        }
    }

    UdpChannel channel;
    if (!channel.open(cli.ch, rx_specs, &err)) {
        std::fprintf(stderr, "[ERROR] UdpChannel::open failed: %s\n", err.c_str());
        return 1;
    }

    const uint64_t max_tx = (cli.max_tx_packets > 0u) ? cli.max_tx_packets : compute_auto_max_tx(cli);

    std::vector<uint8_t> recovered_buf(object_bytes);
    std::vector<double> emit_cpu_samples_us;
    Mode1WirePacket wire_pkt;
    Mode1FeedResult feed_res;
    ReceivedDatagram dg;

    size_t completed_count = 0u;
    uint32_t final_packet_id = base_packet_id;
    uint64_t tx_sent = 0u;
    uint64_t prev_tx_coord = 0u;
    uint64_t epoch_crossings = 0u;
    double epoch_crossing_emit_max_us = 0.0;
    bool pkt_gate_opened = (cli.ch.join_after_packets == 0u);
    uint64_t pkt_gate_open_us = 0u;
    uint64_t total_stale_datagrams_ignored = 0u;
    bool hit_horizon = false;
    CodecStatus horizon_status = CodecStatus::UnsupportedHorizon;
    std::string horizon_err;
    bool fatal_err = false;
    std::string fatal_msg;

    auto coord_of = [&](uint32_t pid) noexcept -> uint64_t {
        if (cli.m1.codec == Mode1CodecId::Serval) {
            return serval::FountainEncoder::packet_id_to_coord64(cli.m1.k, pid);
        }
        return static_cast<uint64_t>(pid);
    };

    auto drain_all_receivers = [&]() -> bool {
        for (size_t r = 0u; r < num_rx; ++r) {
            auto& rs = rx_states[r];
            while (channel.poll_recv(r, dg)) {
                if (rs.completed) {
                    continue;  // Already recovered; drain cleanly without growing queue.
                }
                // Single-pass header deserialization & stale-block filtering inside decoder (#1040 P1-16, S1).
                const CodecStatus fst = rs.decoder->feed_datagram(
                    dg.payload.data(), dg.payload.size(), feed_res, &err);
                if (fst == CodecStatus::StaleBlock) {
                    rs.stale_datagrams_ignored++;
                    total_stale_datagrams_ignored++;
                    continue;
                }
                if (fst != CodecStatus::Ok &&
                    fst != CodecStatus::NeedMore &&
                    fst != CodecStatus::DuplicatePacket) {
                    if (is_unsupported_status(fst)) {
                        hit_horizon = true;
                        horizon_status = fst;
                        horizon_err = err;
                        return false;
                    }
                    fatal_err = true;
                    fatal_msg = "rx" + std::to_string(r) + " feed_datagram failed: " + err;
                    return false;
                }

                rs.rx_packets_needed++;
                rs.rx_wire_bytes_needed += dg.wire_bytes;
                rs.rx_header_bytes_needed += feed_res.header_bytes;
                if (!rs.has_packet) {
                    rs.has_packet = true;
                    rs.first_packet_id = feed_res.packet_id;
                    rs.first_arrival_us = dg.arrival_time_us;
                }
                rs.last_packet_id = feed_res.packet_id;
                const uint64_t c = coord_of(feed_res.packet_id);
                rs.min_coord = std::min(rs.min_coord, c);
                rs.max_coord = std::max(rs.max_coord, c);

                if (rs.decoder->is_ready()) {
                    rs.complete_time_us = dg.arrival_time_us;
                    const uint64_t eff_join_us = std::max(rs.join_us, pkt_gate_open_us);
                    rs.effective_join_ms = static_cast<double>(eff_join_us) / 1000.0;
                    rs.join_to_complete_ms = (rs.complete_time_us >= eff_join_us)
                                                 ? (static_cast<double>(rs.complete_time_us - eff_join_us) / 1000.0)
                                                 : 0.0;
                    rs.straddled_epoch = ((rs.min_coord >> 16u) != (rs.max_coord >> 16u));

                    std::fill(recovered_buf.begin(), recovered_buf.end(), uint8_t{0});
                    const CodecStatus rst = rs.decoder->recover_block(
                        recovered_buf.data(), recovered_buf.size(), &err);
                    if (rst != CodecStatus::Ok) {
                        fatal_err = true;
                        fatal_msg = "rx" + std::to_string(r) + " recover_block failed: " + err;
                        return false;
                    }

                    const bool mem_ok =
                        (std::memcmp(recovered_buf.data(), object_src.data(), object_bytes) == 0);
                    const std::string rec_sha = sha256_hex(recovered_buf.data(), recovered_buf.size());
                    if (!mem_ok || rec_sha != expected_sha) {
                        fatal_err = true;
                        fatal_msg = "rx" + std::to_string(r) + " verification FAILED (memcmp=" +
                                    (mem_ok ? "1" : "0") + ", sha=" + rec_sha + " != " + expected_sha + ")";
                        return false;
                    }
                    rs.dm = rs.decoder->metrics();
                    rs.completed = true;
                    rs.verified = true;
                    completed_count++;
                }
            }
        }
        return true;
    };

    const uint64_t eff_blackout_len = resolve_effective_blackout_len(cli.ch);
    // Channel blackout overlay applies independently of loss_model (#1224 R5-1A-P1-1).
    const bool permanent_blackout =
        (cli.ch.blackout_period > 0u && eff_blackout_len >= cli.ch.blackout_period);
    bool stopped_permanent_blackout = false;

    const auto wall_t0 = SteadyClock::now();
    const size_t min_dgram_bytes =
        static_cast<size_t>(min_mode1_header_bytes(cli.m1.framing)) +
        static_cast<size_t>(cli.m1.packet_bytes);

    // Incrementally drain pending arrivals due at or before the predicted automatic departure
    // timestamp of a candidate datagram across all receivers, rechecking completion after each
    // arrival timestamp so the sender never commits an extra packet after all receivers finish (a63-5 B-01).
    auto pump_due_before_auto_send = [&](size_t candidate_len) -> bool {
        while (completed_count < num_rx) {
            uint64_t target_dep_us = 0u;
            if (!channel.predict_departure_time_us(candidate_len, kAutoSendTime, target_dep_us, &err)) {
                fatal_err = true;
                fatal_msg = "UdpChannel::predict_departure_time_us failed: " + err;
                return false;
            }
            uint64_t next_arr_us = 0u;
            if (!channel.peek_earliest_pending_arrival_us(next_arr_us) ||
                next_arr_us > target_dep_us) {
                break;
            }
            const uint64_t step_us = std::max(channel.current_sim_time_us(), next_arr_us);
            if (!channel.advance_clock_and_pump(step_us, &err)) {
                fatal_err = true;
                fatal_msg = "UdpChannel::advance_clock_and_pump failed: " + err;
                return false;
            }
            if (!drain_all_receivers()) {
                return false;
            }
        }
        return true;
    };

    while (completed_count < num_rx && tx_sent < max_tx) {
        // Drain arrivals due at or before the lower-bound automatic departure time before
        // emitting or tripping blackout/horizon guards so completed runs transmit zero extra packets.
        if (!pump_due_before_auto_send(min_dgram_bytes)) {
            break;
        }
        if (completed_count >= num_rx) {
            break;
        }
        // Stop transmission (both auto and explicit caps) once global index reaches permanent blackout (#1224 R5-1A-P1-1).
        if (permanent_blackout && channel.sender_stats().tx_submitted >= cli.ch.blackout_start) {
            stopped_permanent_blackout = true;
            break;
        }
        // Checked horizon bound before adding base_packet_id + tx_sent (#1040 P0-7).
        if (static_cast<uint64_t>(max_pid) < static_cast<uint64_t>(base_packet_id) ||
            tx_sent > static_cast<uint64_t>(max_pid) - static_cast<uint64_t>(base_packet_id)) {
            hit_horizon = true;
            horizon_status = CodecStatus::UnsupportedHorizon;
            horizon_err = "Carousel exceeded codec max_packet_id=" + std::to_string(max_pid) +
                          " before all receivers completed";
            break;
        }
        const uint32_t pid = static_cast<uint32_t>(static_cast<uint64_t>(base_packet_id) + tx_sent);
        st = enc->emit_packet(pid, wire_pkt, &err);
        if (st != CodecStatus::Ok) {
            if (is_unsupported_status(st)) {
                hit_horizon = true;
                horizon_status = st;
                horizon_err = err;
                break;
            }
            std::fprintf(stderr, "[ERROR] emit_packet(pid=%u) failed: %s\n", pid, err.c_str());
            return 1;
        }

        // Send with exact-length pre-send completion drain (a63-5 B-01) and recoverable queue
        // backpressure handling (#1173 R4-1A-P1-2): advance to due/earliest pending arrivals across
        // all receivers, drain, and commit the packet only if any receiver still needs data.
        bool packet_committed = false;
        while (completed_count < num_rx) {
            if (!pump_due_before_auto_send(wire_pkt.datagram.size())) {
                break;
            }
            if (completed_count >= num_rx) {
                break;
            }
            if (channel.send(wire_pkt.datagram.data(), wire_pkt.datagram.size(), kAutoSendTime, &err)) {
                packet_committed = true;
                break;
            }
            if (!channel.last_send_backpressured()) {
                std::fprintf(stderr, "[ERROR] UdpChannel::send failed: %s\n", err.c_str());
                return 1;
            }
            uint64_t next_arr_us = 0u;
            if (!channel.peek_earliest_pending_arrival_us(next_arr_us)) {
                std::fprintf(stderr, "[ERROR] UdpChannel backpressure with empty pending queue: %s\n", err.c_str());
                return 1;
            }
            const uint64_t step_us = std::max(channel.current_sim_time_us(), next_arr_us);
            if (!channel.advance_clock_and_pump(step_us, &err)) {
                std::fprintf(stderr, "[ERROR] UdpChannel::advance_clock_and_pump failed: %s\n", err.c_str());
                return 1;
            }
            if (!drain_all_receivers()) {
                break;
            }
        }
        if (fatal_err || hit_horizon) {
            break;
        }
        if (!packet_committed) {
            break;  // All receivers completed while draining due arrivals or backpressure; leave uncommitted packet unsent
        }

        final_packet_id = pid;
        emit_cpu_samples_us.push_back(wire_pkt.emit_cpu_us);
        const uint64_t sent_tx_idx = tx_sent;
        const uint64_t tx_coord = coord_of(pid);
        if (sent_tx_idx > 0u && (tx_coord >> 16u) != (prev_tx_coord >> 16u)) {
            epoch_crossings++;
            epoch_crossing_emit_max_us = std::max(epoch_crossing_emit_max_us, wire_pkt.emit_cpu_us);
        }
        prev_tx_coord = tx_coord;
        tx_sent++;
        if (!pkt_gate_opened && sent_tx_idx == cli.ch.join_after_packets) {
            pkt_gate_open_us = channel.sender_stats().last_send_time_us;
            pkt_gate_opened = true;
        }

        if (!drain_all_receivers()) {
            break;
        }
    }

    if (fatal_err) {
        std::fprintf(stderr, "[FATAL] %s\n", fatal_msg.c_str());
        return 1;
    }

    // ALWAYS flush remaining in-flight packets and verify zero kernel UDP drops BEFORE deciding
    // completion vs horizon exhaustion (#1040 P0-8).
    if (!channel.flush_all(&err)) {
        std::fprintf(stderr, "[ERROR] UdpChannel::flush_all failed: %s\n", err.c_str());
        return 1;
    }
    if (!drain_all_receivers() && fatal_err) {
        std::fprintf(stderr, "[FATAL] %s\n", fatal_msg.c_str());
        return 1;
    }
    if (!channel.verify_no_kernel_drops(&err)) {
        std::fprintf(stderr, "[FATAL] Real-UDP transport integrity check failed: %s\n", err.c_str());
        return 1;
    }

    const auto wall_t1 = SteadyClock::now();
    const double wall_elapsed_ms = wall_elapsed_us(wall_t0, wall_t1) / 1000.0;

    uint64_t total_kernel_drops = 0u;
    for (size_t r = 0u; r < num_rx; ++r) {
        total_kernel_drops += channel.stats(r).kernel_udp_drops;
    }

    if (completed_count != num_rx) {
        // Recompute whether global permanent-blackout boundary was reached; takes precedence over
        // inferred next-packet horizon when loop exited on auto/explicit cap (#1224 R5-1A-P1-2).
        const bool reached_permanent_blackout =
            stopped_permanent_blackout ||
            (permanent_blackout && channel.sender_stats().tx_submitted >= cli.ch.blackout_start);
        // If TX cap coincided with the final legal packet_id, report unsupported_horizon (#1092 R2-1A-P1-2).
        if (!hit_horizon && !reached_permanent_blackout &&
            (static_cast<uint64_t>(max_pid) < static_cast<uint64_t>(base_packet_id) ||
             tx_sent > static_cast<uint64_t>(max_pid) - static_cast<uint64_t>(base_packet_id))) {
            hit_horizon = true;
            horizon_status = CodecStatus::UnsupportedHorizon;
            horizon_err = "Carousel exceeded codec max_packet_id=" + std::to_string(max_pid) +
                          " before all receivers completed";
        }
        const SenderStats ss = channel.sender_stats();
        DiodePostSendSnapshot snap{};
        snap.has_transport = true;
        snap.tx_packets = ss.tx_submitted;
        snap.tx_wire_bytes = ss.tx_wire_bytes;
        snap.session_descriptor_bytes = session_meta.size();
        snap.has_tx_range = (tx_sent > 0u);
        snap.first_tx_packet_id = base_packet_id;
        snap.final_tx_packet_id = final_packet_id;
        snap.completed_receivers = completed_count;
        snap.stale_datagrams_ignored = total_stale_datagrams_ignored;
        snap.total_kernel_drops = total_kernel_drops;
        if (hit_horizon) {
            emit_unsupported(cli, horizon_status, horizon_err, snap);
            return 0;
        }
        const std::string cap_reason = reached_permanent_blackout
            ? ("Permanent blackout (E >= P) reached blackout_start=" +
               std::to_string(cli.ch.blackout_start) + " (" +
               std::to_string(completed_count) + " / " + std::to_string(num_rx) + " receivers completed)")
            : ("Only " + std::to_string(completed_count) + " / " + std::to_string(num_rx) +
               " receivers completed within max_tx=" + std::to_string(max_tx) + " packets");
        if (cli.json_output) {
            emit_terminal_status(cli, "tx_cap_exhausted", cap_reason, snap);
        } else {
            std::fprintf(stderr, "[ERROR] %s\n", cap_reason.c_str());
        }
        return 1;
    }

    // Aggregate per-receiver statistics.
    std::vector<double> solve_samples_us;
    std::vector<double> cpu_samples_us;
    std::vector<double> straddle_solve_samples_us;
    double sum_join_to_complete_ms = 0.0;
    double max_join_to_complete_ms = 0.0;
    uint64_t sum_extra_pkts = 0u;
    uint32_t max_extra_pkts = 0u;
    double sum_rx_wire_overhead_pct = 0.0;
    double sum_rx_wire_overhead_incl_desc_pct = 0.0;
    double sum_rx_wire_needed_overhead_pct = 0.0;
    double sum_rx_wire_needed_overhead_incl_desc_pct = 0.0;
    uint32_t straddle_count = 0u;
    uint32_t max_tier = 0u;
    bool all_verified = true;

    std::ostringstream rx_json_arr;
    rx_json_arr << '[';
    for (size_t r = 0u; r < num_rx; ++r) {
        const auto& rs = rx_states[r];
        const ChannelStats cstats = channel.stats(r);
        all_verified = all_verified && rs.verified;

        // Actual UDP wire bytes received strictly from UdpChannel (#1092 R2-1A-P1-1),
        // alongside recovery-consumed efficiency bytes (rx_wire_bytes_needed).
        const uint64_t rx_wire_actual = cstats.rx_wire_bytes;
        const uint64_t rx_wire_incl_desc = cstats.rx_wire_bytes + session_meta.size();
        const double rx_wire_ov_pct =
            100.0 * (static_cast<double>(rx_wire_actual) - static_cast<double>(object_bytes)) /
            static_cast<double>(object_bytes);
        const double rx_wire_ov_incl_desc_pct =
            100.0 * (static_cast<double>(rx_wire_incl_desc) - static_cast<double>(object_bytes)) /
            static_cast<double>(object_bytes);

        const uint64_t rx_wire_needed = rs.rx_wire_bytes_needed;
        const uint64_t rx_wire_needed_incl_desc = rs.rx_wire_bytes_needed + session_meta.size();
        const double rx_wire_needed_ov_pct =
            100.0 * (static_cast<double>(rx_wire_needed) - static_cast<double>(object_bytes)) /
            static_cast<double>(object_bytes);
        const double rx_wire_needed_ov_incl_desc_pct =
            100.0 * (static_cast<double>(rx_wire_needed_incl_desc) - static_cast<double>(object_bytes)) /
            static_cast<double>(object_bytes);

        sum_join_to_complete_ms += rs.join_to_complete_ms;
        max_join_to_complete_ms = std::max(max_join_to_complete_ms, rs.join_to_complete_ms);
        sum_extra_pkts += rs.dm.extra_packets_above_k;
        max_extra_pkts = std::max(max_extra_pkts, rs.dm.extra_packets_above_k);
        sum_rx_wire_overhead_pct += rx_wire_ov_pct;
        sum_rx_wire_overhead_incl_desc_pct += rx_wire_ov_incl_desc_pct;
        sum_rx_wire_needed_overhead_pct += rx_wire_needed_ov_pct;
        sum_rx_wire_needed_overhead_incl_desc_pct += rx_wire_needed_ov_incl_desc_pct;
        solve_samples_us.push_back(rs.dm.solve_us);
        cpu_samples_us.push_back(rs.dm.total_decode_cpu_us);
        if (rs.straddled_epoch) {
            straddle_count++;
            straddle_solve_samples_us.push_back(rs.dm.solve_us);
        }
        max_tier = std::max(max_tier, rs.dm.active_tier);

        if (r > 0u) {
            rx_json_arr << ',';
        }
        JsonLine rj;
        rj.kv_str("name", "rx" + std::to_string(r))
            .kv_dbl_exact("join_ms", rs.join_ms)
            .kv_u64("join_after_packets", rs.join_after_packets)
            .kv_dbl("effective_join_ms", rs.effective_join_ms, 3)
            .kv_bool("completed", rs.completed)
            .kv_bool("verified", rs.verified)
            .kv_dbl("join_to_complete_ms", rs.join_to_complete_ms, 3)
            .kv_u64("rx_packets_received", cstats.udp_recv_datagrams)
            .kv_u64("rx_packets_needed", rs.rx_packets_needed)
            .kv_u64("unique_packets_used", rs.dm.unique_packets_received)
            .kv_u64("extra_packets_above_k", rs.dm.extra_packets_above_k)
            .kv_u64("rx_wire_bytes", rx_wire_actual)
            .kv_dbl("rx_wire_overhead_pct", rx_wire_ov_pct, 4)
            .kv_u64("rx_wire_bytes_incl_descriptor", rx_wire_incl_desc)
            .kv_dbl("rx_wire_overhead_incl_descriptor_pct", rx_wire_ov_incl_desc_pct, 4)
            .kv_u64("rx_wire_bytes_needed", rx_wire_needed)
            .kv_dbl("rx_wire_needed_overhead_pct", rx_wire_needed_ov_pct, 4)
            .kv_u64("rx_wire_bytes_needed_incl_descriptor", rx_wire_needed_incl_desc)
            .kv_dbl("rx_wire_needed_overhead_incl_descriptor_pct", rx_wire_needed_ov_incl_desc_pct, 4)
            .kv_u64("stale_datagrams_ignored", rs.stale_datagrams_ignored);
        kv_opt_u64(rj, "first_packet_id", rs.has_packet, rs.first_packet_id);
        kv_opt_u64(rj, "last_packet_id", rs.has_packet, rs.last_packet_id);
        rj.kv_bool("straddled_epoch", rs.straddled_epoch)
            .kv_dbl("solve_us", rs.dm.solve_us, 2)
            .kv_dbl("decode_cpu_us", rs.dm.total_decode_cpu_us, 2)
            .kv_str("active_regime", rs.dm.active_regime)
            .kv_u64("active_tier", rs.dm.active_tier);
        rx_json_arr << rj.str();
    }
    rx_json_arr << ']';

    const SenderStats sstats = channel.sender_stats();
    const LatencyStats emit_lat = compute_latency_stats(emit_cpu_samples_us);
    const LatencyStats solve_lat = compute_latency_stats(solve_samples_us);
    const LatencyStats cpu_lat = compute_latency_stats(cpu_samples_us);
    const LatencyStats straddle_lat = compute_latency_stats(straddle_solve_samples_us);
    const char* session_meta_model =
        (!session_meta.empty()) ? "preprovisioned_session_descriptor" : "none";

    const double mean_j2c_ms = sum_join_to_complete_ms / static_cast<double>(num_rx);
    const double mean_extra = static_cast<double>(sum_extra_pkts) / static_cast<double>(num_rx);
    const double mean_rx_ov_pct = sum_rx_wire_overhead_pct / static_cast<double>(num_rx);
    const double mean_rx_ov_incl_desc_pct =
        sum_rx_wire_overhead_incl_desc_pct / static_cast<double>(num_rx);
    const double mean_rx_needed_ov_pct =
        sum_rx_wire_needed_overhead_pct / static_cast<double>(num_rx);
    const double mean_rx_needed_ov_incl_desc_pct =
        sum_rx_wire_needed_overhead_incl_desc_pct / static_cast<double>(num_rx);

    const bool dec_ws_exact = rx_states[0].decoder->workspace_bytes_exact();
    const uint64_t dec_ws_bytes = rx_states[0].decoder->workspace_bytes();

    if (cli.json_output) {
        JsonLine j;
        j.kv_str("app", "udp_data_diode")
            .kv_str("status", "ok")
            .kv_str("build_type", SERVAL_SIM_BUILD_TYPE)
            .kv_str("codec", mode1_codec_name(cli.m1.codec))
            .kv_str("variant", enc->variant_name())
            .kv_str("framing", mode1_framing_name(cli.m1.framing))
            .kv_str("policy", mode1_policy_name(cli.m1.policy))
            .kv_bool("incremental_epoch_rebase", cli.m1.incremental_epoch_rebase)
            .kv_u64("k", cli.m1.k)
            .kv_u64("packet_bytes", cli.m1.packet_bytes)
            .kv_u64("object_bytes", object_bytes)
            .kv_u64("start_repair_id", cli.start_repair_id);
        kv_opt_u64(j, "first_tx_packet_id", tx_sent > 0u, base_packet_id);
        kv_opt_u64(j, "final_tx_packet_id", tx_sent > 0u, final_packet_id);
        j.kv_u64("num_receivers", num_rx)
            .kv_u64("completed_receivers", completed_count)
            .kv_bool("shared_loss", cli.shared_loss)
            .kv_bool("include_systematic", cli.include_systematic)
            .kv_raw("join_times_ms", format_join_times_json(cli.join_times_ms));
        append_channel_config_json(j, cli.ch, /*independent_loss_per_rx=*/!cli.shared_loss);
        j.kv_str("sha256_expected", expected_sha)
            .kv_bool("byte_exact_verified", all_verified)
            .kv_u64("kernel_udp_drops", total_kernel_drops)
            .kv_u64("stale_datagrams_ignored", total_stale_datagrams_ignored)
            .kv_u64("total_tx_packets", sstats.tx_submitted)
            .kv_u64("total_tx_wire_bytes", sstats.tx_wire_bytes)
            .kv_u64("session_descriptor_bytes", session_meta.size())
            .kv_str("session_metadata_model", session_meta_model)
            .kv_u64("total_tx_wire_bytes_incl_descriptor", sstats.tx_wire_bytes + session_meta.size())
            .kv_dbl("plan_setup_us", enc->plan_setup_us(), 2)
            .kv_dbl("encoder_setup_us", encoder_setup_us, 2)
            .kv_dbl("emit_p50_us", emit_lat.p50, 2)
            .kv_dbl("emit_p99_us", emit_lat.p99, 2)
            .kv_dbl("emit_p999_us", emit_lat.p999, 2)
            .kv_dbl("emit_max_us", emit_lat.max, 2)
            .kv_u64("epoch_crossings", epoch_crossings);
        kv_opt_dbl(j, "epoch_crossing_emit_max_us", epoch_crossings > 0u, epoch_crossing_emit_max_us, 2);
        j.kv_bool("encoder_workspace_bytes_exact", enc->workspace_bytes_exact())
            .kv_bool("decoder_workspace_bytes_exact", dec_ws_exact);
        kv_opt_u64(j, "encoder_workspace_bytes", enc->workspace_bytes_exact(), enc->workspace_bytes());
        kv_opt_u64(j, "decoder_workspace_bytes", dec_ws_exact, dec_ws_bytes);
        j.kv_dbl("wall_elapsed_ms", wall_elapsed_ms, 3)
            .kv_dbl("mean_join_to_complete_ms", mean_j2c_ms, 3)
            .kv_dbl("max_join_to_complete_ms", max_join_to_complete_ms, 3)
            .kv_dbl("mean_extra_packets_above_k", mean_extra, 4)
            .kv_u64("max_extra_packets_above_k", max_extra_pkts)
            .kv_dbl("mean_rx_wire_overhead_pct", mean_rx_ov_pct, 4)
            .kv_dbl("mean_rx_wire_overhead_incl_descriptor_pct", mean_rx_ov_incl_desc_pct, 4)
            .kv_dbl("mean_rx_wire_needed_overhead_pct", mean_rx_needed_ov_pct, 4)
            .kv_dbl("mean_rx_wire_needed_overhead_incl_descriptor_pct", mean_rx_needed_ov_incl_desc_pct, 4)
            .kv_dbl("decode_solve_p50_us", solve_lat.p50, 2)
            .kv_dbl("decode_solve_p99_us", solve_lat.p99, 2)
            .kv_dbl("decode_cpu_p50_us", cpu_lat.p50, 2)
            .kv_dbl("decode_cpu_p99_us", cpu_lat.p99, 2)
            .kv_u64("epoch_straddle_receivers", straddle_count)
            .kv_dbl("epoch_straddle_decode_p50_us", straddle_lat.p50, 2)
            .kv_u64("active_tier", max_tier)
            .kv_raw("receivers", rx_json_arr.str());
        std::printf("%s\n", j.str().c_str());
    } else {
        KvTable t("UDP One-Way Data Diode Carousel Simulation (Mode 1 Real Loopback UDP)");
        t.add("Status", "ok");
        t.add("Build Type", SERVAL_SIM_BUILD_TYPE);
        t.add("Codec / Variant", std::string(mode1_codec_name(cli.m1.codec)) + " (" + enc->variant_name() + ")");
        t.add("Incremental Rebase", cli.m1.incremental_epoch_rebase ? "enabled (Wave D F3-Alt)" : "disabled");
        t.add("Object Shape", "K=" + std::to_string(cli.m1.k) + ", S=" + std::to_string(cli.m1.packet_bytes) +
                              " B (" + std::to_string(object_bytes) + " B)");
        t.add("Carousel Horizon", "start_repair_id=" + std::to_string(cli.start_repair_id) +
                                  " (packet_id " + std::to_string(base_packet_id) + " .. " +
                                  std::to_string(final_packet_id) + ")");
        t.add_dbl("Diode Bitrate", cli.ch.rate_mbps, 2, "Mbps");
        t.add("Receivers Completed", std::to_string(completed_count) + " / " + std::to_string(num_rx) +
                                     (all_verified ? " (ALL SHA-256 + memcmp PASS)" : " (FAIL)"));
        t.add_u64("Total Carousel TX Pkts", sstats.tx_submitted);
        t.add_u64("Kernel UDP Drops", total_kernel_drops);
        t.add_dbl("Mean Join-to-Complete", mean_j2c_ms, 3, "ms");
        t.add_dbl("Max Join-to-Complete", max_join_to_complete_ms, 3, "ms");
        t.add_dbl("Extra Pkts Above K (avg)", mean_extra, 3, "pkts");
        t.add_u64("Extra Pkts Above K (max)", max_extra_pkts);
        t.add_dbl("Mean RX Wire Overhead", mean_rx_ov_pct, 3, "%");
        t.add_dbl("Mean RX Needed Ovh", mean_rx_needed_ov_pct, 3, "%");
        if (!session_meta.empty()) {
            t.add_u64("Session Descriptor Bytes", session_meta.size());
            t.add_dbl("Mean RX Ovh (incl. Desc.)", mean_rx_ov_incl_desc_pct, 3, "%");
            t.add_dbl("Mean RX Needed (incl. D.)", mean_rx_needed_ov_incl_desc_pct, 3, "%");
        }
        if (enc->plan_setup_us() > 0.0) {
            t.add_dbl("One-Time Plan Setup", enc->plan_setup_us(), 1, "us");
        }
        t.add_dbl("Emit p50 / p99 / p999 / max", emit_lat.p50, 2,
                  ("us (p99=" + std::to_string(emit_lat.p99) +
                   ", p999=" + std::to_string(emit_lat.p999) +
                   ", max=" + std::to_string(emit_lat.max) + " us)").c_str());
        if (epoch_crossings > 0u) {
            t.add_dbl("Epoch-Crossing Emit Max", epoch_crossing_emit_max_us, 2,
                      ("us (" + std::to_string(epoch_crossings) + " crossings)").c_str());
        }
        t.add_dbl("Decode Solve p50 / p99", solve_lat.p50, 1,
                  ("us (p99=" + std::to_string(static_cast<uint64_t>(std::llround(solve_lat.p99))) + " us)").c_str());
        t.add_u64("Epoch-Straddle Receivers", straddle_count);
        if (straddle_count > 0u) {
            t.add_dbl("Epoch-Straddle Solve p50", straddle_lat.p50, 1, "us");
        }
        t.add_dbl("Wall Elapsed", wall_elapsed_ms, 3, "ms");
        std::printf("%s", t.render().c_str());

        std::printf("\n  Per-Receiver Breakdown:\n");
        for (size_t r = 0u; r < num_rx; ++r) {
            const auto& rs = rx_states[r];
            const ChannelStats cstats = channel.stats(r);
            const double rx_ov =
                100.0 * (static_cast<double>(cstats.rx_wire_bytes) - static_cast<double>(object_bytes)) /
                static_cast<double>(object_bytes);
            const double rx_needed_ov =
                100.0 * (static_cast<double>(rs.rx_wire_bytes_needed) - static_cast<double>(object_bytes)) /
                static_cast<double>(object_bytes);
            std::printf("    rx%zu (join=%6.1f ms, eff=%6.1f ms): j2c=%7.2f ms | pkts=%u (+%u) | "
                        "wire_ov=%5.2f%% (needed=%5.2f%%) | pids=[%u..%u]%s | solve=%.1f us (%s, T%u) | PASS\n",
                        r, rs.join_ms, rs.effective_join_ms, rs.join_to_complete_ms,
                        rs.dm.unique_packets_received, rs.dm.extra_packets_above_k,
                        rx_ov, rx_needed_ov,
                        rs.first_packet_id, rs.last_packet_id,
                        rs.straddled_epoch ? " [EPOCH-STRADDLE]" : "",
                        rs.dm.solve_us, rs.dm.active_regime.c_str(), rs.dm.active_tier);
        }
    }

    return 0;
}
