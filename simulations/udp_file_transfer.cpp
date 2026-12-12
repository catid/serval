// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Use Case 1: Real-UDP Multi-Block File / Object Transfer.
//
// Transfers a multi-block file over real Linux AF_INET / SOCK_DGRAM loopback
// UDP sockets under configurable random, Gilbert-Elliott, or blackout loss,
// reordering, duplication, jitter, bandwidth pacing, and late-join delay.
//
// Compares Serval Mode 1 (legacy16 / compact M1-Var / session4 / session6 /
// session8; full / nodfs / minimal cache policies) against Wirehair V1,
// Wirehair V2, and RaptorQ (RFC 6330) on identical deterministic payloads and
// channel traces, verifying 100% bit-exact memcmp + per-block & whole-file
// SHA-256 reconstruction.

#include "adapters/sim_codecs.hpp"
#include "common/udp_channel.hpp"

#include <time.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct FileTransferCli {
    Mode1Config m1{};
    ChannelConfig ch{};
    uint32_t blocks = 4u;
    uint64_t start_repair_id = 0u;
    uint64_t max_tx_per_block = 0u;  // 0 -> auto generous cap
    bool verify_extra_packet = false;  // Wave D 7.4a opt-in K+1 syndrome check
    bool inject_bitflip = false;       // Self-check: flip 1 bit in (K+1)-th UDP payload & assert catch
    bool json_output = false;
    bool help = false;
};

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s [options]\n"
        "  Use Case 1: Real-UDP Multi-Block File / Object Transfer\n\n"
        "  Transfer & codec flags:\n"
        "    --codec <serval|wirehair|wirehair_v2|raptorq>\n"
        "                                       FEC codec (default: serval)\n"
        "    --framing <legacy16|compact|session4|session6|session8>\n"
        "                                       Wire packet framing (default: compact)\n"
        "    --policy <full|nodfs|minimal>      Serval encoder cache policy (default: full)\n"
        "    --incremental-epoch-rebase         Serval Wave D F3-Alt: amortize Tier-3 epoch rebase latency\n"
        "    --verify-extra-packet              Serval Wave D 7.4a: K+1 syndrome check on (K+1)-th UDP packet\n"
        "    --inject-bitflip                   With --verify-extra-packet: flip 1 bit in (K+1)-th UDP payload\n"
        "                                       and assert deterministic corruption catch alongside authentic verify\n"
        "    --k <K>                            Source packets per block (default: 1024)\n"
        "    --packet-bytes <S>                 Source payload bytes/pkt (default: 1408)\n"
        "    --blocks <N>                       Number of sequential blocks (default: 4)\n"
        "    --start-repair-id <u64[K|M|B]>     Starting repair index after 0..K-1 (default: 0)\n"
        "    --max-tx-per-block <N>             Safety TX cap per block (0 = auto)\n"
        "    --json                             Emit strict one-line JSON summary\n"
        "    -h, --help                         Show this help\n\n"
        "%s",
        prog,
        channel_flags_help());
}

bool parse_cli(int argc, char** argv, FileTransferCli& cli, std::string& err) {
    cli.m1.codec = Mode1CodecId::Serval;
    cli.m1.framing = Mode1Framing::Compact;
    cli.m1.policy = Mode1Policy::Full;
    cli.m1.k = 1024u;
    cli.m1.packet_bytes = 1408u;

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
        if (arg == "--incremental-epoch-rebase") {
            cli.m1.incremental_epoch_rebase = true;
            continue;
        }
        if (arg == "--verify-extra-packet") {
            cli.verify_extra_packet = true;
            continue;
        }
        if (arg == "--inject-bitflip") {
            cli.inject_bitflip = true;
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
        } else if (arg == "--blocks") {
            if (!need_val(val)) return false;
            if (!parse_u32_arg(val, cli.blocks) || cli.blocks == 0u) {
                err = std::string("Invalid --blocks: ") + val;
                return false;
            }
        } else if (arg == "--start-repair-id") {
            if (!need_val(val)) return false;
            if (!parse_u64_with_suffix(val, cli.start_repair_id)) {
                err = std::string("Invalid --start-repair-id: ") + val;
                return false;
            }
        } else if (arg == "--max-tx-per-block") {
            if (!need_val(val)) return false;
            if (!parse_u64_arg(val, cli.max_tx_per_block)) {
                err = std::string("Invalid --max-tx-per-block: ") + val;
                return false;
            }
        } else {
            err = std::string("Unknown argument: ") + std::string(arg);
            return false;
        }
    }
    if (cli.inject_bitflip && !cli.verify_extra_packet) {
        err = "--inject-bitflip requires --verify-extra-packet";
        return false;
    }
    return true;
}

struct PostSendSnapshot {
    bool has_transport = false;
    uint32_t blocks_completed = 0u;
    uint64_t tx_packets = 0u;
    uint64_t rx_packets = 0u;
    uint64_t tx_wire_bytes = 0u;
    uint64_t dropped_impairment = 0u;
    uint64_t dropped_late_join = 0u;
    uint64_t kernel_udp_drops = 0u;
};

void emit_terminal_status(const FileTransferCli& cli,
                          const char* status_tag,
                          const std::string& reason,
                          const PostSendSnapshot& snap = {}) {
    if (cli.json_output) {
        JsonLine j;
        j.kv_str("app", "udp_file_transfer")
            .kv_str("status", status_tag)
            .kv_str("error", reason)
            .kv_str("build_type", SERVAL_SIM_BUILD_TYPE)
            .kv_str("codec", mode1_codec_name(cli.m1.codec))
            .kv_str("framing", mode1_framing_name(cli.m1.framing))
            .kv_str("policy", mode1_policy_name(cli.m1.policy))
            .kv_bool("incremental_epoch_rebase", cli.m1.incremental_epoch_rebase)
            .kv_bool("verify_extra_packet", cli.verify_extra_packet)
            .kv_bool("inject_bitflip", cli.inject_bitflip)
            .kv_u64("k", cli.m1.k)
            .kv_u64("packet_bytes", cli.m1.packet_bytes)
            .kv_u64("blocks", cli.blocks)
            .kv_u64("blocks_completed", snap.blocks_completed)
            .kv_u64("start_repair_id", cli.start_repair_id);
        append_channel_config_json(j, cli.ch, /*independent_loss_per_rx=*/false);
        j.kv_u64("tx_packets", snap.tx_packets)
            .kv_u64("rx_packets", snap.rx_packets)
            .kv_u64("tx_wire_bytes", snap.tx_wire_bytes)
            .kv_u64("dropped_impairment", snap.dropped_impairment)
            .kv_u64("dropped_late_join", snap.dropped_late_join)
            .kv_bool("byte_exact_verified", false)
            .kv_u64("kernel_udp_drops", snap.kernel_udp_drops);
        std::printf("%s\n", j.str().c_str());
    } else {
        KvTable t("UDP File Transfer Simulation (Unsupported Config)");
        t.add("Status", status_tag);
        t.add("Build Type", SERVAL_SIM_BUILD_TYPE);
        t.add("Codec", mode1_codec_name(cli.m1.codec));
        t.add("Framing", mode1_framing_name(cli.m1.framing));
        t.add("Policy", mode1_policy_name(cli.m1.policy));
        t.add_u64("K", cli.m1.k);
        t.add_u64("Packet Bytes (S)", cli.m1.packet_bytes);
        t.add_u64("Blocks", cli.blocks);
        if (snap.has_transport) {
            t.add_u64("Blocks Completed", snap.blocks_completed);
            t.add("UDP Packets TX / RX", std::to_string(snap.tx_packets) + " / " + std::to_string(snap.rx_packets));
            t.add_u64("Kernel UDP Drops", snap.kernel_udp_drops);
        }
        t.add("Reason", reason);
        std::printf("%s", t.render().c_str());
    }
}

void emit_unsupported(const FileTransferCli& cli,
                      CodecStatus st,
                      const std::string& reason,
                      const PostSendSnapshot& snap = {}) {
    emit_terminal_status(cli, codec_status_tag(st), reason, snap);
}

// Checked, saturating TX cap derived from direct survival probability, periodic/single blackout
// survival, minimum reachable wire size, and initial pacing burst credit.
uint64_t compute_auto_max_tx(const FileTransferCli& cli,
                             uint32_t block_idx,
                             uint64_t global_tx_submitted) noexcept {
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

    uint64_t budget = needed_survivors;
    const uint64_t eff_blackout = resolve_effective_blackout_len(cli.ch);
    const bool permanent_blackout =
        (cli.ch.blackout_period > 0u && eff_blackout >= cli.ch.blackout_period);
    if (eff_blackout > 0u && !permanent_blackout) {
        if (cli.ch.blackout_period == 0u) {
            budget = sat_add_u64(budget, sat_mul_u64(eff_blackout, 2u));
        } else {
            // Tight saturating worst-phase periodic blackout bound: N + E * ceil(N / (P - E)) (#1131 R3-1A-P1-2).
            const uint64_t surv_per_period = cli.ch.blackout_period - eff_blackout;
            const uint64_t blackout_hits =
                (needed_survivors / surv_per_period) +
                ((needed_survivors % surv_per_period) != 0u ? 1u : 0u);
            budget = sat_add_u64(
                needed_survivors,
                sat_mul_u64(eff_blackout, blackout_hits));
        }
    }

    if (block_idx == 0u) {
        budget = sat_add_u64(budget, cli.ch.join_after_packets);
        if (cli.ch.join_delay_ms > 0.0) {
            const double min_wire_pkt =
                static_cast<double>(min_mode1_header_bytes(cli.m1.framing)) +
                static_cast<double>(cli.m1.packet_bytes) +
                static_cast<double>(kIpv4UdpHeaderBytes);
            const double pkt_us = (cli.ch.rate_mbps > 0.0)
                                      ? ((min_wire_pkt * 8.0) / cli.ch.rate_mbps)
                                      : static_cast<double>(kDefaultUnpacedStepUs);
            const uint64_t join_pkts = checked_ceil_u64(
                (cli.ch.join_delay_ms * 1000.0) / std::max(1e-6, pkt_us));
            const uint64_t burst_credit = (cli.ch.rate_mbps > 0.0)
                                              ? checked_ceil_u64(static_cast<double>(kMaxIpv4PacketBytes) /
                                                                 std::max(1.0, min_wire_pkt))
                                              : 0u;
            budget = sat_add_u64(budget, sat_add_u64(sat_add_u64(join_pkts, burst_credit), 256u));
        }
    }

    // Permanent blackout (P > 0 && E >= P, independent of loss_model): clamp AFTER join allowances
    // to remaining global pre-blackout packets so zero datagrams are submitted into permanent loss (#1224 R5-1A-P1-1).
    if (permanent_blackout) {
        const uint64_t rem_pre_blackout = (cli.ch.blackout_start > global_tx_submitted)
                                              ? (cli.ch.blackout_start - global_tx_submitted)
                                              : 0u;
        budget = std::min(budget, rem_pre_blackout);
    }
    return budget;
}

void kv_opt_u64(JsonLine& j, std::string_view key, bool exact, uint64_t val) {
    if (exact) {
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

}  // namespace

int main(int argc, char** argv) {
    FileTransferCli cli;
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

    // Checked block & total-file byte sizing before any allocation (#1040 P1-13).
    if (static_cast<uint64_t>(cli.m1.k) >
        std::numeric_limits<size_t>::max() / static_cast<uint64_t>(cli.m1.packet_bytes)) {
        std::fprintf(stderr, "[ERROR] k * packet_bytes overflows size_t\n");
        return 2;
    }
    const size_t block_bytes = static_cast<size_t>(cli.m1.k) * static_cast<size_t>(cli.m1.packet_bytes);
    if (static_cast<uint64_t>(cli.blocks) >
        std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(block_bytes)) {
        std::fprintf(stderr, "[ERROR] blocks * k * packet_bytes overflows uint64_t\n");
        return 2;
    }
    const uint64_t total_source_bytes =
        static_cast<uint64_t>(cli.blocks) * static_cast<uint64_t>(block_bytes);

    // Checked horizon preflight BEFORE adding k + start_repair_id (#1040 P0-7).
    uint32_t expected_first_repair_id = 0u;
    if (cli.start_repair_id > 0u || cli.verify_extra_packet) {
        if (cli.start_repair_id >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - static_cast<uint64_t>(cli.m1.k)) {
            emit_unsupported(cli, CodecStatus::UnsupportedHorizon,
                             "k + start_repair_id exceeds 32-bit packet_id space");
            return 0;
        }
        expected_first_repair_id = static_cast<uint32_t>(static_cast<uint64_t>(cli.m1.k) + cli.start_repair_id);
    }

    CodecStatus st = validate_mode1_config(cli.m1, expected_first_repair_id, cli.blocks - 1u, &err);
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] Invalid Mode 1 config (%s): %s\n", codec_status_name(st), err.c_str());
        return 2;
    }
    if (cli.verify_extra_packet && cli.m1.codec != Mode1CodecId::Serval) {
        emit_unsupported(cli, CodecStatus::UnsupportedFraming,
                         "--verify-extra-packet (Wave D 7.4a) is specific to serval; omit for competitors");
        return 0;
    }

    std::unique_ptr<IMode1Encoder> enc;
    std::unique_ptr<IMode1Decoder> dec;
    st = create_mode1_encoder(cli.m1, enc, &err);
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] create_mode1_encoder failed (%s): %s\n", codec_status_name(st), err.c_str());
        return 1;
    }
    st = create_mode1_decoder(cli.m1, dec, &err);
    if (st != CodecStatus::Ok) {
        if (is_unsupported_status(st)) {
            emit_unsupported(cli, st, err);
            return 0;
        }
        std::fprintf(stderr, "[ERROR] create_mode1_decoder failed (%s): %s\n", codec_status_name(st), err.c_str());
        return 1;
    }

    // Re-check start_repair_id against encoder's concrete max_packet_id() before opening sockets.
    const uint32_t max_pid = enc->max_packet_id();
    if (cli.start_repair_id > 0u || cli.verify_extra_packet) {
        if (static_cast<uint64_t>(max_pid) < static_cast<uint64_t>(cli.m1.k) ||
            cli.start_repair_id > static_cast<uint64_t>(max_pid) - static_cast<uint64_t>(cli.m1.k)) {
            emit_unsupported(cli, CodecStatus::UnsupportedHorizon,
                             "k + start_repair_id exceeds codec max_packet_id=" + std::to_string(max_pid));
            return 0;
        }
    }

    UdpChannel channel;
    if (!channel.open(cli.ch, /*num_receivers=*/1u, &err)) {
        std::fprintf(stderr, "[ERROR] UdpChannel::open failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<uint8_t> block_src(block_bytes);
    std::vector<uint8_t> block_rec(block_bytes);
    Mode1WirePacket wire_pkt;
    Mode1FeedResult feed_res;
    ReceivedDatagram dg;

    Sha256 expected_sha;
    Sha256 recovered_sha;

    std::vector<double> encode_setup_samples_us;
    std::vector<double> emit_cpu_samples_us;
    std::vector<double> decode_solve_samples_us;
    std::vector<double> decode_cpu_samples_us;
    std::vector<double> verify_extra_cpu_samples_us;
    encode_setup_samples_us.reserve(cli.blocks);
    decode_solve_samples_us.reserve(cli.blocks);
    decode_cpu_samples_us.reserve(cli.blocks);
    if (cli.verify_extra_packet) {
        verify_extra_cpu_samples_us.reserve(cli.blocks);
    }

    uint64_t tx_codec_header_bytes = 0u;
    uint64_t tx_payload_wire_bytes = 0u;
    uint64_t session_descriptor_bytes_total = 0u;
    uint64_t total_extra_packets = 0u;
    uint32_t max_extra_packets = 0u;
    uint64_t total_decode_attempts = 0u;
    uint64_t tail_datagrams_after_ack = 0u;
    uint64_t stale_datagrams_ignored = 0u;
    uint32_t blocks_completed = 0u;
    uint32_t verify_extra_blocks_checked = 0u;
    uint32_t verify_extra_bitflips_injected = 0u;
    uint32_t verify_extra_bitflips_caught = 0u;
    double verify_extra_cpu_total_us = 0.0;
    uint64_t last_verified_block_complete_us = 0u;
    bool all_memcmp_ok = true;
    std::string last_regime = "None";
    uint32_t max_active_tier = 0u;

    auto make_post_send_snapshot = [&]() -> PostSendSnapshot {
        const ChannelStats cs = channel.stats(0u);
        const SenderStats ss = channel.sender_stats();
        PostSendSnapshot snap{};
        snap.has_transport = true;
        snap.blocks_completed = blocks_completed;
        snap.tx_packets = ss.tx_submitted;
        snap.rx_packets = cs.udp_recv_datagrams;
        snap.tx_wire_bytes = ss.tx_wire_bytes;
        snap.dropped_impairment = cs.dropped_impairment;
        snap.dropped_late_join = cs.dropped_late_join;
        snap.kernel_udp_drops = cs.kernel_udp_drops;
        return snap;
    };

    uint64_t phase_payload_gen_ns = 0u;
    uint64_t phase_codec_encode_ns = 0u;
    uint64_t phase_channel_io_ns = 0u;
    uint64_t phase_codec_decode_ns = 0u;
    uint64_t phase_verify_ns = 0u;
    double encode_setup_total_us = 0.0;
    double emit_cpu_total_us = 0.0;
    double decode_cpu_total_us = 0.0;

    auto add_elapsed_ns = [](uint64_t& acc, SteadyClock::time_point t0) noexcept {
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count();
        if (dt > 0) {
            acc += static_cast<uint64_t>(dt);
        }
    };

    const auto wall_t0 = SteadyClock::now();

    for (uint32_t blk = 0u; blk < cli.blocks; ++blk) {
        // Fill deterministic source block payload and hash both per-block and whole-file reference.
        const auto gen_t0 = SteadyClock::now();
        for (uint32_t p = 0u; p < cli.m1.k; ++p) {
            const uint64_t pkt_seq = static_cast<uint64_t>(blk) * cli.m1.k + p;
            fill_deterministic_payload(
                block_src.data() + static_cast<size_t>(p) * cli.m1.packet_bytes,
                cli.m1.packet_bytes,
                cli.ch.seed,
                pkt_seq);
        }
        const std::string block_expected_sha = sha256_hex(block_src.data(), block_src.size());
        expected_sha.update(block_src.data(), block_src.size());
        add_elapsed_ns(phase_payload_gen_ns, gen_t0);

        const auto enc_prep_t0 = SteadyClock::now();
        const uint64_t setup_t0 = thread_cpu_ns();
        st = enc->prepare_block(blk, block_src.data(), block_src.size(), &err);
        const uint64_t setup_t1 = thread_cpu_ns();
        add_elapsed_ns(phase_codec_encode_ns, enc_prep_t0);
        if (st != CodecStatus::Ok) {
            if (is_unsupported_status(st)) {
                std::string flush_err;
                if (!channel.flush_all(&flush_err) || !channel.verify_no_kernel_drops(&flush_err)) {
                    std::fprintf(stderr, "[FATAL] Real-UDP transport integrity check failed: %s\n", flush_err.c_str());
                    return 1;
                }
                emit_unsupported(cli, st, err, make_post_send_snapshot());
                return 0;
            }
            std::fprintf(stderr, "[ERROR] prepare_block(%u) failed: %s\n", blk, err.c_str());
            return 1;
        }
        const double setup_us = cpu_elapsed_us(setup_t0, setup_t1);
        encode_setup_samples_us.push_back(setup_us);
        encode_setup_total_us += setup_us;

        const auto& meta = enc->block_session_metadata();
        session_descriptor_bytes_total += meta.size();
        const auto dec_reset_t0 = SteadyClock::now();
        st = dec->reset_block(blk, meta.empty() ? nullptr : meta.data(), meta.size(), &err);
        add_elapsed_ns(phase_codec_decode_ns, dec_reset_t0);
        if (st != CodecStatus::Ok) {
            if (is_unsupported_status(st)) {
                std::string flush_err;
                if (!channel.flush_all(&flush_err) || !channel.verify_no_kernel_drops(&flush_err)) {
                    std::fprintf(stderr, "[FATAL] Real-UDP transport integrity check failed: %s\n", flush_err.c_str());
                    return 1;
                }
                emit_unsupported(cli, st, err, make_post_send_snapshot());
                return 0;
            }
            std::fprintf(stderr, "[ERROR] reset_block(%u) failed: %s\n", blk, err.c_str());
            return 1;
        }

        const uint64_t max_tx = (cli.max_tx_per_block > 0u)
                                    ? cli.max_tx_per_block
                                    : compute_auto_max_tx(cli, blk, channel.sender_stats().tx_submitted);

        bool block_ready_recorded = false;
        bool block_extra_verified = !cli.verify_extra_packet;
        uint64_t block_complete_arrival_us = 0u;
        Mode1VerifyExtraResult verify_res{};

        auto block_done = [&]() noexcept -> bool {
            return dec->is_ready() && block_extra_verified;
        };

        // Single-pass header deserialization inside dec->feed_datagram() eliminates redundant
        // peek_mode1_datagram_header() work (a63-8 S1) while preserving stale-block filtering.
        // When --verify-extra-packet (Wave D 7.4a) is enabled, the first distinct (K+1)-th
        // datagram arriving after dec->is_ready() runs FountainDecoder::verify_extra_packet().
        auto drain_receiver_for_block = [&]() -> CodecStatus {
            for (;;) {
                const auto poll_t0 = SteadyClock::now();
                const bool got = channel.poll_recv(0u, dg);
                add_elapsed_ns(phase_channel_io_ns, poll_t0);
                if (!got) {
                    break;
                }
                if (block_done()) {
                    tail_datagrams_after_ack++;
                    continue;
                }
                if (!dec->is_ready()) {
                    const auto feed_t0 = SteadyClock::now();
                    const CodecStatus fst = dec->feed_datagram(
                        dg.payload.data(), dg.payload.size(), feed_res, &err);
                    add_elapsed_ns(phase_codec_decode_ns, feed_t0);
                    if (fst == CodecStatus::StaleBlock) {
                        stale_datagrams_ignored++;
                        continue;
                    }
                    if (fst != CodecStatus::Ok &&
                        fst != CodecStatus::NeedMore &&
                        fst != CodecStatus::DuplicatePacket) {
                        return fst;
                    }
                    if (!block_ready_recorded && block_done()) {
                        block_ready_recorded = true;
                        block_complete_arrival_us = dg.arrival_time_us;
                    }
                    continue;
                }

                // Wave D 7.4a: K distinct packets are staged; run K+1 syndrome check on this extra datagram.
                std::string verify_err;
                const auto ver_extra_t0 = SteadyClock::now();
                const CodecStatus vst = dec->verify_extra_datagram(
                    dg.payload.data(), dg.payload.size(), verify_res, &verify_err);
                add_elapsed_ns(phase_codec_decode_ns, ver_extra_t0);
                verify_extra_cpu_total_us += verify_res.verify_cpu_us;
                if (vst == CodecStatus::StaleBlock) {
                    stale_datagrams_ignored++;
                    continue;
                }
                if (vst == CodecStatus::DuplicatePacket) {
                    continue;  // Duplicate of one of the canonical K resident packets; wait for distinct K+1.
                }
                if (vst != CodecStatus::Ok || !verify_res.syndrome_evaluated || !verify_res.consistent) {
                    err = "Wave D 7.4a verify_extra_datagram failed on block " + std::to_string(blk) +
                          " (pid=" + std::to_string(verify_res.packet_id) +
                          ", status=" + codec_status_name(vst) +
                          ", syndrome_evaluated=" + (verify_res.syndrome_evaluated ? "true" : "false") +
                          ", consistent=" + (verify_res.consistent ? "true" : "false") + ")" +
                          (verify_err.empty() ? "" : (": " + verify_err));
                    return (vst == CodecStatus::Ok) ? CodecStatus::InternalError : vst;
                }
                verify_extra_cpu_samples_us.push_back(verify_res.verify_cpu_us);
                verify_extra_blocks_checked++;

                if (cli.inject_bitflip) {
                    const auto flip_t0 = SteadyClock::now();
                    std::vector<uint8_t> corrupted = dg.payload;
                    const size_t hdr_b = static_cast<size_t>(verify_res.header_bytes);
                    const size_t pkt_b = static_cast<size_t>(cli.m1.packet_bytes);
                    if (hdr_b > corrupted.size() || pkt_b > corrupted.size() - hdr_b) {
                        add_elapsed_ns(phase_verify_ns, flip_t0);
                        err = "Wave D 7.4a inject_bitflip bounds check failed on block " + std::to_string(blk) +
                              " (hdr=" + std::to_string(hdr_b) + ", packet_bytes=" + std::to_string(pkt_b) +
                              ", datagram_bytes=" + std::to_string(corrupted.size()) + ")";
                        return CodecStatus::InternalError;
                    }
                    const size_t flip_off = hdr_b + (static_cast<size_t>(blk) % pkt_b);
                    corrupted[flip_off] ^= uint8_t{0x01u};
                    Mode1VerifyExtraResult flip_res{};
                    std::string flip_err;
                    const CodecStatus fst = dec->verify_extra_datagram(
                        corrupted.data(), corrupted.size(), flip_res, &flip_err);
                    add_elapsed_ns(phase_verify_ns, flip_t0);
                    verify_extra_bitflips_injected++;
                    if (fst != CodecStatus::InvalidArgument || !flip_res.syndrome_evaluated || flip_res.consistent) {
                        err = "Wave D 7.4a verify_extra_packet FAILED to catch injected 1-bit flip on block " +
                              std::to_string(blk) + " (pid=" + std::to_string(verify_res.packet_id) +
                              ", status=" + codec_status_name(fst) +
                              ", syndrome_evaluated=" + (flip_res.syndrome_evaluated ? "true" : "false") +
                              ", consistent=" + (flip_res.consistent ? "true" : "false") + ")" +
                              (flip_err.empty() ? "" : (": " + flip_err));
                        return CodecStatus::InternalError;
                    }
                    verify_extra_bitflips_caught++;
                }

                block_extra_verified = true;
                block_ready_recorded = true;
                block_complete_arrival_us = dg.arrival_time_us;
            }
            return CodecStatus::Ok;
        };

        const uint64_t eff_blackout_len = resolve_effective_blackout_len(cli.ch);
        // Channel blackout overlay applies independently of loss_model (#1224 R5-1A-P1-1).
        const bool permanent_blackout =
            (cli.ch.blackout_period > 0u && eff_blackout_len >= cli.ch.blackout_period);

        uint64_t sent_this_block = 0u;
        uint64_t next_repair_offset = cli.start_repair_id;
        bool hit_horizon = false;
        bool stopped_permanent_blackout = false;
        CodecStatus horizon_status = CodecStatus::UnsupportedHorizon;
        std::string horizon_reason;
        const size_t min_dgram_bytes =
            static_cast<size_t>(min_mode1_header_bytes(cli.m1.framing)) +
            static_cast<size_t>(cli.m1.packet_bytes);
        bool fatal_pre_drain_err = false;
        std::string fatal_pre_drain_msg;

        // Incrementally drain any pending arrivals due at or before the predicted automatic
        // departure timestamp of a candidate datagram, rechecking block completion after each
        // arrival timestamp so the sender never commits a packet after completion (a63-5 B-01)
        // and future delayed duplicates stay queued for stale-block routing (#1131 R3-1A-P1-3).
        auto pump_due_before_auto_send = [&](size_t candidate_len) -> bool {
            while (!block_done()) {
                uint64_t target_dep_us = 0u;
                const auto pred_t0 = SteadyClock::now();
                const bool pred_ok = channel.predict_departure_time_us(
                    candidate_len, kAutoSendTime, target_dep_us, &err);
                add_elapsed_ns(phase_channel_io_ns, pred_t0);
                if (!pred_ok) {
                    fatal_pre_drain_err = true;
                    fatal_pre_drain_msg = "UdpChannel::predict_departure_time_us failed: " + err;
                    return false;
                }
                uint64_t next_arr_us = 0u;
                if (!channel.peek_earliest_pending_arrival_us(next_arr_us) ||
                    next_arr_us > target_dep_us) {
                    break;
                }
                const uint64_t step_us = std::max(channel.current_sim_time_us(), next_arr_us);
                const auto pump_t0 = SteadyClock::now();
                const bool pump_ok = channel.advance_clock_and_pump(step_us, &err);
                add_elapsed_ns(phase_channel_io_ns, pump_t0);
                if (!pump_ok) {
                    fatal_pre_drain_err = true;
                    fatal_pre_drain_msg = "UdpChannel::advance_clock_and_pump failed: " + err;
                    return false;
                }
                const CodecStatus pre_st = drain_receiver_for_block();
                if (pre_st != CodecStatus::Ok) {
                    if (is_unsupported_status(pre_st)) {
                        hit_horizon = true;
                        horizon_status = pre_st;
                        horizon_reason = err;
                        return false;
                    }
                    fatal_pre_drain_err = true;
                    fatal_pre_drain_msg =
                        "receiver drain failed (pre-send) on block " + std::to_string(blk) +
                        ": " + err;
                    return false;
                }
            }
            return true;
        };

        while (!block_done() && sent_this_block < max_tx) {
            // Drain arrivals due at or before the lower-bound automatic departure time before
            // emitting or tripping blackout/horizon guards so completed blocks transmit zero extra packets.
            if (!pump_due_before_auto_send(min_dgram_bytes)) {
                if (fatal_pre_drain_err) {
                    std::fprintf(stderr, "[ERROR] %s\n", fatal_pre_drain_msg.c_str());
                    return 1;
                }
                break;
            }
            if (block_done()) {
                break;
            }
            // Stop transmission (both auto and explicit caps) once global index reaches permanent blackout (#1224 R5-1A-P1-1).
            if (permanent_blackout && channel.sender_stats().tx_submitted >= cli.ch.blackout_start) {
                stopped_permanent_blackout = true;
                break;
            }
            const bool is_repair_tx = (sent_this_block >= cli.m1.k);
            uint32_t pid = 0u;
            if (!is_repair_tx) {
                pid = static_cast<uint32_t>(sent_this_block);
            } else {
                // Checked horizon guard before addition (#1040 P0-7).
                if (static_cast<uint64_t>(max_pid) < static_cast<uint64_t>(cli.m1.k) ||
                    next_repair_offset > static_cast<uint64_t>(max_pid) - static_cast<uint64_t>(cli.m1.k)) {
                    hit_horizon = true;
                    horizon_status = CodecStatus::UnsupportedHorizon;
                    horizon_reason = "Exceeded codec max_packet_id=" + std::to_string(max_pid) +
                                     " during block " + std::to_string(blk);
                    break;
                }
                pid = static_cast<uint32_t>(static_cast<uint64_t>(cli.m1.k) + next_repair_offset);
            }

            const auto emit_t0 = SteadyClock::now();
            st = enc->emit_packet(pid, wire_pkt, &err);
            add_elapsed_ns(phase_codec_encode_ns, emit_t0);
            if (st != CodecStatus::Ok) {
                if (is_unsupported_status(st)) {
                    hit_horizon = true;
                    horizon_status = st;
                    horizon_reason = err;
                    break;
                }
                std::fprintf(stderr, "[ERROR] emit_packet(blk=%u, pid=%u) failed: %s\n", blk, pid, err.c_str());
                return 1;
            }

            // Send with exact-length pre-send completion drain (a63-5 B-01) and recoverable queue
            // backpressure handling (#1173 R4-1A-P1-2): advance to due/earliest pending arrivals,
            // drain, and commit the packet only if the block has not already decoded.
            bool packet_committed = false;
            while (!block_done()) {
                if (!pump_due_before_auto_send(wire_pkt.datagram.size())) {
                    if (fatal_pre_drain_err) {
                        std::fprintf(stderr, "[ERROR] %s\n", fatal_pre_drain_msg.c_str());
                        return 1;
                    }
                    break;
                }
                if (block_done()) {
                    break;
                }
                const auto send_t0 = SteadyClock::now();
                const bool sent_ok =
                    channel.send(wire_pkt.datagram.data(), wire_pkt.datagram.size(), kAutoSendTime, &err);
                add_elapsed_ns(phase_channel_io_ns, send_t0);
                if (sent_ok) {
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
                const auto pump_t0 = SteadyClock::now();
                const bool pump_ok = channel.advance_clock_and_pump(step_us, &err);
                add_elapsed_ns(phase_channel_io_ns, pump_t0);
                if (!pump_ok) {
                    std::fprintf(stderr, "[ERROR] UdpChannel::advance_clock_and_pump failed: %s\n", err.c_str());
                    return 1;
                }
                const CodecStatus bp_st = drain_receiver_for_block();
                if (bp_st != CodecStatus::Ok) {
                    if (is_unsupported_status(bp_st)) {
                        hit_horizon = true;
                        horizon_status = bp_st;
                        horizon_reason = err;
                        break;
                    }
                    std::fprintf(stderr, "[ERROR] receiver drain failed (backpressure) on block %u: %s\n",
                                 blk, err.c_str());
                    return 1;
                }
            }
            if (hit_horizon) {
                break;
            }
            if (!packet_committed) {
                break;  // Block completed while draining due arrivals or backpressure; leave uncommitted packet unsent
            }

            emit_cpu_samples_us.push_back(wire_pkt.emit_cpu_us);
            emit_cpu_total_us += wire_pkt.emit_cpu_us;
            tx_codec_header_bytes += wire_pkt.header_bytes;
            tx_payload_wire_bytes += wire_pkt.payload_wire_bytes;
            sent_this_block++;
            if (is_repair_tx) {
                next_repair_offset++;
            }

            const CodecStatus dr_st = drain_receiver_for_block();
            if (dr_st != CodecStatus::Ok) {
                if (is_unsupported_status(dr_st)) {
                    hit_horizon = true;
                    horizon_status = dr_st;
                    horizon_reason = err;
                    break;
                }
                std::fprintf(stderr, "[ERROR] receiver drain failed on block %u: %s\n", blk, err.c_str());
                return 1;
            }
        }

        // Step incrementally through pending arrivals ONLY when the block has NOT yet decoded
        // (e.g., hit cap or horizon with packets in flight). Stopping at the exact completing
        // arrival timestamp leaves future delayed duplicates queued for stale-block routing
        // instead of advancing the sender clock past them (#1131 R3-1A-P1-3).
        while (!block_done()) {
            uint64_t next_arrival_us = 0u;
            if (!channel.peek_next_pending_arrival_us(0u, next_arrival_us)) {
                break;
            }
            const uint64_t step_us = std::max(channel.current_sim_time_us(), next_arrival_us);
            const auto post_pump_t0 = SteadyClock::now();
            const bool post_pump_ok = channel.advance_clock_and_pump(step_us, &err);
            add_elapsed_ns(phase_channel_io_ns, post_pump_t0);
            if (!post_pump_ok) {
                std::fprintf(stderr, "[ERROR] UdpChannel::advance_clock_and_pump failed: %s\n", err.c_str());
                return 1;
            }
            const CodecStatus fl_st = drain_receiver_for_block();
            if (fl_st != CodecStatus::Ok) {
                if (is_unsupported_status(fl_st)) {
                    std::string flush_err;
                    if (!channel.flush_all(&flush_err) || !channel.verify_no_kernel_drops(&flush_err)) {
                        std::fprintf(stderr, "[FATAL] Real-UDP transport integrity check failed: %s\n", flush_err.c_str());
                        return 1;
                    }
                    emit_unsupported(cli, fl_st, err, make_post_send_snapshot());
                    return 0;
                }
                std::fprintf(stderr, "[ERROR] receiver drain failed (post-step) on block %u: %s\n", blk, err.c_str());
                return 1;
            }
        }

        if (!block_done()) {
            if (!channel.flush_all(&err) || !channel.verify_no_kernel_drops(&err)) {
                std::fprintf(stderr, "[FATAL] Real-UDP transport integrity check failed: %s\n", err.c_str());
                return 1;
            }
            // Recompute whether global permanent-blackout boundary was reached; takes precedence over
            // inferred next-packet horizon when loop exited on auto/explicit cap (#1224 R5-1A-P1-2).
            const bool reached_permanent_blackout =
                stopped_permanent_blackout ||
                (permanent_blackout && channel.sender_stats().tx_submitted >= cli.ch.blackout_start);
            // If TX cap coincided with the final legal packet_id, report unsupported_horizon (#1092 R2-1A-P1-2).
            if (!hit_horizon && !reached_permanent_blackout) {
                const bool next_exceeds_horizon =
                    (sent_this_block < cli.m1.k)
                        ? (sent_this_block > static_cast<uint64_t>(max_pid))
                        : (static_cast<uint64_t>(max_pid) < static_cast<uint64_t>(cli.m1.k) ||
                           next_repair_offset > static_cast<uint64_t>(max_pid) - static_cast<uint64_t>(cli.m1.k));
                if (next_exceeds_horizon) {
                    hit_horizon = true;
                    horizon_status = CodecStatus::UnsupportedHorizon;
                    horizon_reason = "Exceeded codec max_packet_id=" + std::to_string(max_pid) +
                                     " during block " + std::to_string(blk);
                }
            }
            if (hit_horizon) {
                emit_unsupported(cli, horizon_status, horizon_reason, make_post_send_snapshot());
                return 0;
            }
            const std::string cap_reason = reached_permanent_blackout
                ? ("Permanent blackout (E >= P) reached blackout_start=" +
                   std::to_string(cli.ch.blackout_start) + " on block " + std::to_string(blk))
                : ("Block " + std::to_string(blk) + " did not complete within max_tx=" +
                   std::to_string(max_tx) + " packets");
            if (cli.json_output) {
                emit_terminal_status(cli, "tx_cap_exhausted", cap_reason, make_post_send_snapshot());
            } else {
                std::fprintf(stderr, "[ERROR] %s\n", cap_reason.c_str());
            }
            return 1;
        }

        const auto pre_rec_t0 = SteadyClock::now();
        std::fill(block_rec.begin(), block_rec.end(), uint8_t{0});
        add_elapsed_ns(phase_verify_ns, pre_rec_t0);

        const auto rec_t0 = SteadyClock::now();
        st = dec->recover_block(block_rec.data(), block_rec.size(), &err);
        add_elapsed_ns(phase_codec_decode_ns, rec_t0);
        if (st != CodecStatus::Ok) {
            std::fprintf(stderr, "[ERROR] recover_block(%u) failed: %s\n", blk, err.c_str());
            return 1;
        }

        // Mandatory bit-exact memcmp AND per-block SHA-256 verification before completing block (#1040 P1-15).
        const auto ver_t0 = SteadyClock::now();
        if (std::memcmp(block_rec.data(), block_src.data(), block_bytes) != 0) {
            all_memcmp_ok = false;
            std::fprintf(stderr, "[FATAL] memcmp verification FAILED on block %u!\n", blk);
            return 1;
        }
        const std::string block_rec_sha = sha256_hex(block_rec.data(), block_rec.size());
        if (block_rec_sha != block_expected_sha) {
            all_memcmp_ok = false;
            std::fprintf(stderr, "[FATAL] Per-block SHA-256 mismatch on block %u: expected=%s recovered=%s\n",
                         blk, block_expected_sha.c_str(), block_rec_sha.c_str());
            return 1;
        }
        recovered_sha.update(block_rec.data(), block_rec.size());
        add_elapsed_ns(phase_verify_ns, ver_t0);

        const Mode1DecodeMetrics dm = dec->metrics();
        total_extra_packets += dm.extra_packets_above_k;
        max_extra_packets = std::max(max_extra_packets, dm.extra_packets_above_k);
        total_decode_attempts += dm.decode_attempts;
        decode_solve_samples_us.push_back(dm.solve_us);
        decode_cpu_samples_us.push_back(dm.total_decode_cpu_us);
        decode_cpu_total_us += dm.total_decode_cpu_us;
        last_regime = dm.active_regime;
        max_active_tier = std::max(max_active_tier, dm.active_tier);
        last_verified_block_complete_us =
            std::max(last_verified_block_complete_us, block_complete_arrival_us);
        blocks_completed++;

        // Advance sender virtual clock to at least this block's completion time before next block (#1040 P1-14).
        if (blk + 1u < cli.blocks) {
            const uint64_t next_floor_us =
                std::max(channel.current_sim_time_us(), block_complete_arrival_us);
            const auto inter_t0 = SteadyClock::now();
            const bool inter_ok = channel.advance_clock_and_pump(next_floor_us, &err);
            add_elapsed_ns(phase_channel_io_ns, inter_t0);
            if (!inter_ok) {
                std::fprintf(stderr, "[ERROR] UdpChannel::advance_clock_and_pump failed: %s\n", err.c_str());
                return 1;
            }
        }
    }

    const auto flush_t0 = SteadyClock::now();
    if (!channel.flush_all(&err)) {
        std::fprintf(stderr, "[FATAL] Real-UDP transport flush failed: %s\n", err.c_str());
        return 1;
    }
    while (channel.poll_recv(0u, dg)) {
        tail_datagrams_after_ack++;
    }
    if (!channel.verify_no_kernel_drops(&err)) {
        std::fprintf(stderr, "[FATAL] Real-UDP transport integrity check failed: %s\n", err.c_str());
        return 1;
    }
    add_elapsed_ns(phase_channel_io_ns, flush_t0);

    const auto fin_sha_t0 = SteadyClock::now();
    const std::string sha_expected = expected_sha.final_hex();
    const std::string sha_recovered = recovered_sha.final_hex();
    const bool sha_match = (sha_expected == sha_recovered);
    add_elapsed_ns(phase_verify_ns, fin_sha_t0);
    if (!sha_match || !all_memcmp_ok) {
        std::fprintf(stderr, "[FATAL] File SHA-256 mismatch: expected=%s recovered=%s\n",
                     sha_expected.c_str(), sha_recovered.c_str());
        return 1;
    }

    const auto wall_t1 = SteadyClock::now();
    const double wall_elapsed_ms = wall_elapsed_us(wall_t0, wall_t1) / 1000.0;
    const double phase_payload_gen_ms = static_cast<double>(phase_payload_gen_ns) / 1e6;
    const double phase_codec_encode_ms = static_cast<double>(phase_codec_encode_ns) / 1e6;
    const double phase_channel_io_ms = static_cast<double>(phase_channel_io_ns) / 1e6;
    const double phase_codec_decode_ms = static_cast<double>(phase_codec_decode_ns) / 1e6;
    const double phase_verify_ms = static_cast<double>(phase_verify_ns) / 1e6;
    const double transfer_only_wall_ms =
        phase_codec_encode_ms + phase_channel_io_ms + phase_codec_decode_ms;
    const double transfer_only_goodput_mbs =
        (transfer_only_wall_ms > 0.0)
            ? (static_cast<double>(total_source_bytes) / (transfer_only_wall_ms * 1000.0))
            : 0.0;

    const ChannelStats cstats = channel.stats(0u);
    const SenderStats sstats = channel.sender_stats();

    // Actual UDP wire counters strictly from UdpChannel; modeled descriptor totals reported separately (#1040 P0-11).
    const uint64_t tx_wire_bytes_actual = sstats.tx_wire_bytes;
    const uint64_t tx_wire_bytes_incl_desc = sstats.tx_wire_bytes + session_descriptor_bytes_total;
    const double wire_overhead_pct =
        100.0 * (static_cast<double>(tx_wire_bytes_actual) - static_cast<double>(total_source_bytes)) /
        static_cast<double>(total_source_bytes);
    const double wire_overhead_incl_desc_pct =
        100.0 * (static_cast<double>(tx_wire_bytes_incl_desc) - static_cast<double>(total_source_bytes)) /
        static_cast<double>(total_source_bytes);
    const double udp_payload_overhead_pct =
        100.0 * (static_cast<double>(sstats.tx_payload_bytes) - static_cast<double>(total_source_bytes)) /
        static_cast<double>(total_source_bytes);
    const double udp_payload_overhead_incl_desc_pct =
        100.0 * (static_cast<double>(sstats.tx_payload_bytes + session_descriptor_bytes_total) -
                 static_cast<double>(total_source_bytes)) /
        static_cast<double>(total_source_bytes);

    // Completion goodput strictly from final verified block's completion arrival timestamp (#1040 P1-14).
    const bool has_sim_goodput = (last_verified_block_complete_us > 0u);
    const double sim_elapsed_ms = static_cast<double>(last_verified_block_complete_us) / 1000.0;
    const double sim_goodput_mbps = has_sim_goodput
                                        ? ((static_cast<double>(total_source_bytes) * 8.0) /
                                           (sim_elapsed_ms * 1000.0))
                                        : 0.0;
    const double wall_goodput_mbs = (wall_elapsed_ms > 0.0)
                                        ? (static_cast<double>(total_source_bytes) / (wall_elapsed_ms * 1000.0))
                                        : 0.0;
    const double wall_goodput_mbps = wall_goodput_mbs * 8.0;
    const double mean_extra_pkts =
        static_cast<double>(total_extra_packets) / static_cast<double>(blocks_completed);

    const LatencyStats setup_lat = compute_latency_stats(encode_setup_samples_us);
    const LatencyStats emit_lat = compute_latency_stats(emit_cpu_samples_us);
    const LatencyStats solve_lat = compute_latency_stats(decode_solve_samples_us);
    const LatencyStats cpu_lat = compute_latency_stats(decode_cpu_samples_us);
    const LatencyStats verify_extra_lat = compute_latency_stats(verify_extra_cpu_samples_us);
    const char* session_meta_model =
        (session_descriptor_bytes_total > 0u) ? "preprovisioned_session_descriptor" : "none";

    if (cli.json_output) {
        JsonLine j;
        j.kv_str("app", "udp_file_transfer")
            .kv_str("status", "ok")
            .kv_str("build_type", SERVAL_SIM_BUILD_TYPE)
            .kv_str("codec", mode1_codec_name(cli.m1.codec))
            .kv_str("variant", enc->variant_name())
            .kv_str("framing", mode1_framing_name(cli.m1.framing))
            .kv_str("policy", mode1_policy_name(cli.m1.policy))
            .kv_bool("incremental_epoch_rebase", cli.m1.incremental_epoch_rebase)
            .kv_bool("verify_extra_packet", cli.verify_extra_packet)
            .kv_bool("inject_bitflip", cli.inject_bitflip)
            .kv_u64("k", cli.m1.k)
            .kv_u64("packet_bytes", cli.m1.packet_bytes)
            .kv_u64("blocks", cli.blocks)
            .kv_u64("blocks_completed", blocks_completed)
            .kv_u64("start_repair_id", cli.start_repair_id);
        append_channel_config_json(j, cli.ch, /*independent_loss_per_rx=*/false);
        j.kv_u64("total_source_bytes", total_source_bytes)
            .kv_str("sha256_expected", sha_expected)
            .kv_str("sha256_recovered", sha_recovered)
            .kv_bool("sha256_match", sha_match)
            .kv_bool("byte_exact_verified", all_memcmp_ok && sha_match)
            .kv_u64("tx_packets", sstats.tx_submitted)
            .kv_u64("rx_packets", cstats.udp_recv_datagrams)
            .kv_u64("dropped_impairment", cstats.dropped_impairment)
            .kv_u64("dropped_late_join", cstats.dropped_late_join)
            .kv_u64("reordered_packets", cstats.reordered_datagrams)
            .kv_u64("duplicated_packets", cstats.duplicated_datagrams)
            .kv_u64("tail_datagrams_after_ack", tail_datagrams_after_ack)
            .kv_u64("stale_datagrams_ignored", stale_datagrams_ignored)
            .kv_u64("kernel_udp_drops", cstats.kernel_udp_drops)
            .kv_u64("total_extra_packets_above_k", total_extra_packets)
            .kv_dbl("mean_extra_packets_above_k", mean_extra_pkts, 4)
            .kv_u64("max_extra_packets_above_k", max_extra_packets)
            .kv_u64("total_decode_attempts", total_decode_attempts)
            .kv_u64("tx_udp_payload_bytes", sstats.tx_payload_bytes)
            .kv_u64("tx_codec_header_bytes", tx_codec_header_bytes)
            .kv_u64("tx_payload_wire_bytes", tx_payload_wire_bytes)
            .kv_u64("tx_wire_bytes", tx_wire_bytes_actual)
            .kv_u64("session_descriptor_bytes_total", session_descriptor_bytes_total)
            .kv_str("session_metadata_model", session_meta_model)
            .kv_u64("tx_wire_bytes_incl_descriptor", tx_wire_bytes_incl_desc)
            .kv_dbl("udp_payload_overhead_pct", udp_payload_overhead_pct, 4)
            .kv_dbl("udp_payload_overhead_incl_descriptor_pct", udp_payload_overhead_incl_desc_pct, 4)
            .kv_dbl("wire_overhead_pct", wire_overhead_pct, 4)
            .kv_dbl("wire_overhead_incl_descriptor_pct", wire_overhead_incl_desc_pct, 4)
            .kv_dbl("sim_elapsed_ms", sim_elapsed_ms, 3)
            .kv_dbl("wall_elapsed_ms", wall_elapsed_ms, 3);
        kv_opt_dbl(j, "sim_goodput_mbps", has_sim_goodput, sim_goodput_mbps, 3);
        j.kv_dbl("wall_goodput_mbs", wall_goodput_mbs, 3)
            .kv_dbl("wall_goodput_mbps", wall_goodput_mbps, 3)
            .kv_dbl("phase_payload_gen_ms", phase_payload_gen_ms, 3)
            .kv_dbl("phase_codec_encode_ms", phase_codec_encode_ms, 3)
            .kv_dbl("phase_channel_io_ms", phase_channel_io_ms, 3)
            .kv_dbl("phase_codec_decode_ms", phase_codec_decode_ms, 3)
            .kv_dbl("phase_verify_ms", phase_verify_ms, 3)
            .kv_dbl("transfer_only_wall_ms", transfer_only_wall_ms, 3)
            .kv_dbl("transfer_only_goodput_mbs", transfer_only_goodput_mbs, 3)
            .kv_dbl("plan_setup_us", enc->plan_setup_us(), 2)
            .kv_dbl("encode_setup_total_us", encode_setup_total_us, 2)
            .kv_dbl("encode_setup_p50_us", setup_lat.p50, 2)
            .kv_dbl("encode_setup_p99_us", setup_lat.p99, 2)
            .kv_dbl("emit_cpu_total_us", emit_cpu_total_us, 2)
            .kv_dbl("emit_p50_us", emit_lat.p50, 2)
            .kv_dbl("emit_p99_us", emit_lat.p99, 2)
            .kv_dbl("emit_max_us", emit_lat.max, 2)
            .kv_dbl("decode_solve_p50_us", solve_lat.p50, 2)
            .kv_dbl("decode_solve_p99_us", solve_lat.p99, 2)
            .kv_dbl("decode_cpu_total_us", decode_cpu_total_us, 2)
            .kv_dbl("decode_cpu_p50_us", cpu_lat.p50, 2)
            .kv_dbl("decode_cpu_p99_us", cpu_lat.p99, 2)
            .kv_u64("verify_extra_blocks_checked", verify_extra_blocks_checked)
            .kv_u64("verify_extra_bitflips_injected", verify_extra_bitflips_injected)
            .kv_u64("verify_extra_bitflips_caught", verify_extra_bitflips_caught)
            .kv_dbl("verify_extra_cpu_total_us", verify_extra_cpu_total_us, 2);
        kv_opt_dbl(j, "verify_extra_cpu_p50_us", verify_extra_lat.count > 0u, verify_extra_lat.p50, 2);
        kv_opt_dbl(j, "verify_extra_cpu_p99_us", verify_extra_lat.count > 0u, verify_extra_lat.p99, 2);
        j.kv_str("active_regime", last_regime)
            .kv_u64("active_tier", max_active_tier)
            .kv_bool("encoder_workspace_bytes_exact", enc->workspace_bytes_exact())
            .kv_bool("decoder_workspace_bytes_exact", dec->workspace_bytes_exact());
        kv_opt_u64(j, "encoder_workspace_bytes", enc->workspace_bytes_exact(), enc->workspace_bytes());
        kv_opt_u64(j, "decoder_workspace_bytes", dec->workspace_bytes_exact(), dec->workspace_bytes());
        std::printf("%s\n", j.str().c_str());
    } else {
        KvTable t("UDP File Transfer Simulation (Mode 1 Real Loopback UDP)");
        t.add("Status", "ok");
        t.add("Build Type", SERVAL_SIM_BUILD_TYPE);
        t.add("Codec / Variant", std::string(mode1_codec_name(cli.m1.codec)) + " (" + enc->variant_name() + ")");
        t.add("Incremental Rebase", cli.m1.incremental_epoch_rebase ? "enabled (Wave D F3-Alt)" : "disabled");
        t.add("Block Shape", "K=" + std::to_string(cli.m1.k) + ", S=" + std::to_string(cli.m1.packet_bytes) +
                             " B, blocks=" + std::to_string(cli.blocks));
        t.add("Loss Model", std::string(loss_model_name(cli.ch.loss_model)) +
                            " (rate=" + std::to_string(cli.ch.loss_rate) +
                            ", burst=" + std::to_string(resolve_effective_mean_burst(cli.ch)) +
                            ", reorder=" + std::to_string(cli.ch.reorder_prob) + ")");
        t.add_u64("Total Source Bytes", total_source_bytes);
        t.add("SHA-256 Verified", sha_match ? ("PASS (" + sha_recovered.substr(0, 16) + "...)") : "FAIL");
        t.add("UDP Packets TX / RX", std::to_string(sstats.tx_submitted) + " / " +
                                     std::to_string(cstats.udp_recv_datagrams));
        t.add_u64("Dropped (Impair / Join)", cstats.dropped_impairment + cstats.dropped_late_join);
        t.add_u64("Kernel UDP Drops", cstats.kernel_udp_drops);
        t.add_dbl("Extra Pkts Above K (avg)", mean_extra_pkts, 3, "pkts/block");
        t.add_u64("Extra Pkts Above K (max)", max_extra_packets);
        t.add_u64("Actual UDP Wire Bytes", tx_wire_bytes_actual);
        t.add_dbl("Actual Wire Overhead", wire_overhead_pct, 3, "%");
        if (session_descriptor_bytes_total > 0u) {
            t.add_u64("Session Descriptor Bytes", session_descriptor_bytes_total);
            t.add_dbl("Overhead (incl. Desc.)", wire_overhead_incl_desc_pct, 3, "%");
        }
        t.add_dbl("Wall Elapsed", wall_elapsed_ms, 3, "ms");
        t.add_dbl("Wall Goodput", wall_goodput_mbs, 2, "MB/s");
        t.add_dbl("Transfer-Only Wall", transfer_only_wall_ms, 3, "ms");
        t.add_dbl("Transfer-Only Goodput", transfer_only_goodput_mbs, 2, "MB/s");
        t.add("Phase Breakdown (ms)",
              "gen=" + std::to_string(phase_payload_gen_ms) +
              " enc=" + std::to_string(phase_codec_encode_ms) +
              " io=" + std::to_string(phase_channel_io_ms) +
              " dec=" + std::to_string(phase_codec_decode_ms) +
              " ver=" + std::to_string(phase_verify_ms));
        t.add_dbl("Sim Elapsed", sim_elapsed_ms, 3, "ms");
        if (has_sim_goodput) {
            t.add_dbl("Sim Goodput", sim_goodput_mbps, 2, "Mbps");
        } else {
            t.add("Sim Goodput", "N/A (0.000 ms sim duration)");
        }
        if (enc->plan_setup_us() > 0.0) {
            t.add_dbl("One-Time Plan Setup", enc->plan_setup_us(), 1, "us");
        }
        t.add_dbl("Encode Setup p50", setup_lat.p50, 1, "us");
        t.add_dbl("Decode Solve p50 / p99", solve_lat.p50, 1,
                  ("us (p99=" + std::to_string(static_cast<uint64_t>(std::llround(solve_lat.p99))) + " us)").c_str());
        t.add_dbl("Decode CPU p50 / p99", cpu_lat.p50, 1,
                  ("us (p99=" + std::to_string(static_cast<uint64_t>(std::llround(cpu_lat.p99))) + " us)").c_str());
        if (cli.verify_extra_packet) {
            t.add("7.4a K+1 Verify",
                  std::to_string(verify_extra_blocks_checked) + "/" + std::to_string(cli.blocks) +
                  " blocks PASS (p50=" + std::to_string(verify_extra_lat.p50) +
                  ", p99=" + std::to_string(verify_extra_lat.p99) + " us" +
                  (cli.inject_bitflip
                       ? (", bitflips caught=" + std::to_string(verify_extra_bitflips_caught) + "/" +
                          std::to_string(verify_extra_bitflips_injected))
                       : "") +
                  ")");
        }
        t.add("Active Regime / Tier", last_regime + " (Tier " + std::to_string(max_active_tier) + ")");
        std::printf("%s", t.render().c_str());
    }

    return 0;
}
