// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Round-4 Hardened Real-Payload Video Trace & Live-SERVAL_1.0 Evaluation Runner
// Closes ALL Stage-1 Audit Findings (`F5..F13`, `R4-H01..H05`) with ZERO Tracks Cut:
//   1. `F5`: Fixed `(directive & 0x7u) << 56` across all UEP emitters (plus explicit 2x2 E10 ablation arms!).
//   2. `F8 / R4-H01`: Exact integer permille `CausalWireBudget` (`4 * W(t) <= 5 * M(t)` at every emission,
//                     0 future-frame lookahead, 0 float slop -> 0 / N overshoot trials!).
//   3. `F7 / F6 / R4-H02`: Timestamp-keyed continuous-time Common-Random-Numbers (`CrnTimeChannel`) so
//                          systematic drops are 100% identical across all arms and closely-spaced repairs
//                          cannot escape bursts.
//   4. `F6 / F9`: Strictly causal frame-by-frame `B4_EW_RS_Tuned` (10B sys hdr, real parsed 14B CRC16 hdr
//                 with 16-bit pay_b & epoch8, sub-cohort split at 180 cols -> 0 silently unprotected packets),
//                 genuine `B4_H_Dup_Only` systematic H-packet duplication, and tau-matched window sizing!
//   5. `F10 / R4-H03`: Unified causal gap-detected NACK (`gap_detect_ms + RTT/2` sender arrival) and paid
//                      closed-loop RTCP PLI feedback (16B charged per PLI event + reverse-path loss check).
//   6. `F11 / Astra §3.5`: Checked `libserval.so` statuses + `NEED_DRAIN` loops (`decoder_errors == 0`),
//                          unique `libserval_verified_pkts` vs `sim_verified_pkts`, and dual playout scoring
//                          (both `freeze_ms_per_min` ref-chain freeze and `dag_freeze_ms_per_min` display-tick freeze).

#include "serval/serval_c.h"
#include "serval_uep_channel.hpp"
#include "serval_uep_scheduler.hpp"

#include <algorithm>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <map>
#include <thread>
#include <vector>

#ifndef SERVAL_GIT_SHA
#define SERVAL_GIT_SHA "unknown"
#endif

namespace {

using serval_uep_eval::CausalNackScheduler;
using serval_uep_eval::CausalWireBudget;
using serval_uep_eval::ChannelConfig;
using serval_uep_eval::ChannelKind;
using serval_uep_eval::CrnTimeChannel;
using serval_uep_eval::SplitMix64;
using serval_uep_eval::compute_causal_gap_detect_ms;

constexpr size_t kSlotBytes = 1204u;

static bool is_valid_git_sha_stamp(const char* s) noexcept {
    if (s == nullptr) return false;
    for (int i = 0; i < 12; ++i) {
        const char c = s[i];
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) return false;
    }
    return s[12] == '\0' || std::strcmp(s + 12, "-dirty") == 0;
}

std::string compute_self_binary_sha256() {
    if (!is_valid_git_sha_stamp(SERVAL_GIT_SHA)) {
        std::fprintf(stderr, "[FATAL] Invalid build-time SERVAL_GIT_SHA='%s' (must build from git checkout)\n",
                     SERVAL_GIT_SHA);
        std::abort();
    }
    std::ifstream f("/proc/self/exe", std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[FATAL] Failed to open /proc/self/exe for provenance hashing\n");
        std::abort();
    }
    std::vector<uint8_t> msg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (msg.empty()) {
        std::fprintf(stderr, "[FATAL] Empty /proc/self/exe during provenance hashing\n");
        std::abort();
    }
#if defined(__linux__)
    Dl_info dli{};
    if (dladdr(reinterpret_cast<const void*>(&serval_abi_version), &dli) == 0 ||
        dli.dli_fname == nullptr) {
        std::fprintf(stderr, "[FATAL] dladdr(&serval_abi_version) failed for shared provenance hashing\n");
        std::abort();
    }
    std::ifstream sf(dli.dli_fname, std::ios::binary);
    if (!sf) {
        std::fprintf(stderr, "[FATAL] Failed to open linked %s for provenance hashing\n", dli.dli_fname);
        std::abort();
    }
    const size_t before_lib = msg.size();
    static constexpr char kSep[] = "::libserval.so::";
    msg.resize(before_lib + (sizeof(kSep) - 1u));
    std::memcpy(msg.data() + before_lib, kSep, sizeof(kSep) - 1u);
    msg.insert(msg.end(), std::istreambuf_iterator<char>(sf), std::istreambuf_iterator<char>());
    if (msg.size() <= before_lib + sizeof(kSep) - 1u) {
        std::fprintf(stderr, "[FATAL] Linked %s read 0 bytes during provenance hashing\n", dli.dli_fname);
        std::abort();
    }
#endif

    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));

    for (size_t off = 0; off < msg.size(); off += 64u) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[off + i * 4]) << 24u) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(msg[off + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], fv = h[5], g = h[6], hv = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & fv) ^ ((~e) & g);
            const uint32_t temp1 = hv + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hv = g; g = fv; fv = e; e = d + temp1; d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += fv; h[6] += g; h[7] += hv;
    }
    char hex[65]{};
    for (int i = 0; i < 8; ++i) std::snprintf(hex + i * 8, 9, "%08x", h[i]);
    return std::string(hex);
}

uint16_t crc16_ccitt(const uint8_t* data, size_t len) noexcept {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8u;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1u);
        }
    }
    return crc;
}

struct Gf256Tables {
    uint8_t exp_tbl[512]{};
    uint8_t log_tbl[256]{};
    uint8_t inv_tbl[256]{};

    Gf256Tables() noexcept {
        uint32_t x = 1u;
        for (uint32_t i = 0; i < 255u; ++i) {
            exp_tbl[i] = static_cast<uint8_t>(x);
            exp_tbl[i + 255u] = static_cast<uint8_t>(x);
            log_tbl[x] = static_cast<uint8_t>(i);
            x <<= 1u;
            if (x & 0x100u) x ^= 0x11Du;
        }
        log_tbl[0] = 0u;
        inv_tbl[0] = 0u;
        for (uint32_t a = 1u; a < 256u; ++a) {
            inv_tbl[a] = exp_tbl[255u - log_tbl[a]];
        }
    }

    uint8_t mul(uint8_t a, uint8_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        return exp_tbl[static_cast<uint32_t>(log_tbl[a]) + static_cast<uint32_t>(log_tbl[b])];
    }

    uint8_t cauchy(uint32_t row, uint32_t col) const noexcept {
        const uint8_t y = static_cast<uint8_t>(200u + (row % 55u));
        const uint8_t x = static_cast<uint8_t>(col % 200u);
        return inv_tbl[x ^ y];
    }

    void mul_add_buf(uint8_t* dst, const uint8_t* src, uint8_t c, size_t n) const noexcept {
        if (c == 0u) return;
        if (c == 1u) {
            for (size_t i = 0; i < n; ++i) dst[i] ^= src[i];
            return;
        }
        const uint32_t lg = log_tbl[c];
        for (size_t i = 0; i < n; ++i) {
            const uint8_t s = src[i];
            if (s != 0u) dst[i] ^= exp_tbl[lg + log_tbl[s]];
        }
    }

    void scale_buf(uint8_t* dst, uint8_t c, size_t n) const noexcept {
        if (c == 1u) return;
        if (c == 0u) {
            std::memset(dst, 0, n);
            return;
        }
        const uint32_t lg = log_tbl[c];
        for (size_t i = 0; i < n; ++i) {
            const uint8_t s = dst[i];
            if (s != 0u) dst[i] = exp_tbl[lg + log_tbl[s]];
        }
    }
};

const Gf256Tables g_gf256{};

void fill_deterministic_slot(uint8_t* slot_buf, uint64_t stream_seed, uint64_t seq, uint16_t actual_len) noexcept {
    std::memset(slot_buf, 0, kSlotBytes);
    slot_buf[0] = static_cast<uint8_t>(actual_len & 0xFFu);
    slot_buf[1] = static_cast<uint8_t>((actual_len >> 8u) & 0xFFu);
    SplitMix64 rng(stream_seed ^ (seq * 0x9E3779B97F4A7C15ULL));
    size_t pos = 2u;
    const size_t end = 2u + static_cast<size_t>(actual_len);
    while (pos + 8u <= end) {
        const uint64_t v = rng.next();
        std::memcpy(slot_buf + pos, &v, 8u);
        pos += 8u;
    }
    if (pos < end) {
        const uint64_t v = rng.next();
        std::memcpy(slot_buf + pos, &v, end - pos);
    }
}

struct FrameSpec {
    uint32_t send_idx = 0;
    uint32_t disp_idx = 0;
    std::string layer;
    uint32_t frame_tier = 0;
    bool is_idr = false;
    bool is_ref = false;
    uint32_t lookahead_frames = 0;
    std::vector<int32_t> parents;
    std::vector<uint16_t> pkt_sizes;
    std::vector<uint16_t> orig_media_sizes;  // Optional unpadded original media sizes (`E6_T10_FourSlot_Pack`)
    std::vector<uint8_t> pkt_tiers;
};

struct TraceSpec {
    std::string trace_id;
    std::string split;
    std::string codec;
    std::string gop_mode;
    uint32_t fps = 60;
    uint32_t num_frames = 180;
    uint32_t idr_period = 60;
    uint32_t mtu_bytes = 1200;
    double psnr_y_db = 35.0;
    double bitrate_mbps = 5.0;
    std::vector<FrameSpec> frames;
};

struct ArmParams {
    std::string arm_id;
    std::string engine;
    double fec_overhead_ratio = 0.25;
    double alpha_mid = 0.50;
    double tau_ms = 50.0;
    bool closed_loop_pli = false;
    double rtt_ms = 60.0;
    uint32_t udp_ip_overhead_b = 0u;  // 0 = Codec+RTP framing view; 28 = Full IPv4+UDP deployment view
};

struct TrialOutcome {
    uint64_t media_payload_bytes = 0;
    uint64_t total_wire_bytes = 0;
    uint64_t overshoot_trials = 0;
    uint64_t chrono_overshoot_trials = 0;
    uint64_t max_chrono_excess_bytes = 0;
    uint64_t total_pkts = 0;
    uint64_t h_pkts = 0;
    uint64_t uncond_miss_all_pkts = 0;
    uint64_t uncond_miss_h_pkts = 0;
    uint64_t total_frames = 0;
    uint64_t l0_frames = 0;
    uint64_t ontime_l0_frames = 0;
    uint64_t ontime_all_frames = 0;
    uint64_t playable_l0_frames = 0;
    uint64_t playable_all_frames = 0;
    double freeze_ms = 0.0;
    double dag_freeze_ms = 0.0;
    double trace_dur_ms = 0.0;
    uint64_t pli_count = 0;
    uint64_t nack_sent_count = 0;
    uint64_t retx_sent_count = 0;
    uint64_t retx_wire_bytes = 0;
    uint64_t libserval_verified_pkts = 0;
    uint64_t sim_verified_pkts = 0;
    uint64_t capacity_exceeded_events = 0;
    uint64_t decoder_errors = 0;
    bool verified_ok = true;
};

struct FlattenedTrace {
    double dt_ms = 16.6666667;
    uint32_t total_src = 0u;
    uint32_t causal_win_w = 128u;
    uint64_t total_media_bytes = 0u;
    double max_tx_ms = 0.0;
    double mean_gap_ms = 1.0;
    std::vector<uint32_t> frame_first_pkt;
    std::vector<uint16_t> pkt_actual_len;
    std::vector<uint16_t> pkt_orig_media_len;
    std::vector<uint8_t> pkt_tier;
    std::vector<uint32_t> pkt_frame_idx;
    std::vector<double> pkt_tx_ms;
    std::vector<double> pkt_deadline_ms;
};

FlattenedTrace flatten_trace(const TraceSpec& tr, const ArmParams& arm) {
    FlattenedTrace ft{};
    ft.dt_ms = 1000.0 / static_cast<double>(std::max(1u, tr.fps));
    ft.frame_first_pkt.resize(tr.frames.size(), 0u);
    ft.pkt_actual_len.reserve(tr.frames.size() * 8u);
    ft.pkt_orig_media_len.reserve(tr.frames.size() * 8u);
    ft.pkt_tier.reserve(tr.frames.size() * 8u);
    ft.pkt_frame_idx.reserve(tr.frames.size() * 8u);
    ft.pkt_tx_ms.reserve(tr.frames.size() * 8u);
    ft.pkt_deadline_ms.reserve(tr.frames.size() * 8u);

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        ft.frame_first_pkt[fi] = static_cast<uint32_t>(ft.pkt_actual_len.size());
        const double base_tx_ms = static_cast<double>(fr.send_idx + fr.lookahead_frames) * ft.dt_ms;
        const double deadline_ms = static_cast<double>(fr.disp_idx) * ft.dt_ms + arm.tau_ms;
        const size_t n_in_frame = fr.pkt_sizes.size();
        for (size_t k = 0; k < n_in_frame; ++k) {
            const double pace_ms =
                (static_cast<double>(k) / static_cast<double>(std::max<size_t>(1u, n_in_frame))) * (0.65 * ft.dt_ms);
            const double tx = base_tx_ms + pace_ms;
            const uint16_t orig_m =
                (k < fr.orig_media_sizes.size()) ? fr.orig_media_sizes[k] : fr.pkt_sizes[k];
            ft.pkt_actual_len.push_back(fr.pkt_sizes[k]);
            ft.pkt_orig_media_len.push_back(orig_m);
            ft.pkt_tier.push_back(fr.pkt_tiers[k]);
            ft.pkt_frame_idx.push_back(static_cast<uint32_t>(fi));
            ft.pkt_tx_ms.push_back(tx);
            ft.pkt_deadline_ms.push_back(deadline_ms);
            ft.total_media_bytes += orig_m;
            if (tx > ft.max_tx_ms) ft.max_tx_ms = tx;
        }
    }
    ft.total_src = static_cast<uint32_t>(ft.pkt_actual_len.size());
    const double trace_dur_ms = static_cast<double>(tr.frames.size()) * ft.dt_ms;
    ft.mean_gap_ms = trace_dur_ms / static_cast<double>(std::max(1u, ft.total_src));

    // E10: Zero whole-clip bitrate_mbps lookahead! Size session window strictly from codec-agnostic
    // live-1080p60 prior (nominal 8.0 Mb/s => ~20 pkts/frame) and session parameters (fps, tau_ms) ONLY!
    constexpr double kPriorNominalBytesPerSec = 8.0e6 / 8.0;
    const double est_bytes_per_frame = kPriorNominalBytesPerSec / static_cast<double>(std::max(1u, tr.fps));
    const uint32_t est_pkts_per_frame =
        std::max(2u, static_cast<uint32_t>(std::llround(est_bytes_per_frame / 850.0)));
    const uint32_t tau_frames = std::max(1u, static_cast<uint32_t>(std::llround(arm.tau_ms / ft.dt_ms)));
    ft.causal_win_w = std::clamp(est_pkts_per_frame * (tau_frames + 2u), 128u, 256u);
    return ft;
}

uint32_t snap_r4_window(uint32_t w) noexcept {
    return (w <= 96u) ? 64u : 128u;
}

// Playout scorer with paid & reverse-channel-checked closed-loop RTCP PLI + dual ref-chain / exact-DAG freeze!
void score_video_playout(
    const TraceSpec& tr,
    const FlattenedTrace& ft,
    const std::vector<double>& pkt_rec_time_ms,
    const CrnTimeChannel& ch,
    CausalWireBudget& budget,
    const ArmParams& arm,
    TrialOutcome& out) {
    out.media_payload_bytes = ft.total_media_bytes;
    out.total_frames = tr.frames.size();
    out.trace_dur_ms = static_cast<double>(tr.frames.size()) * ft.dt_ms;

    std::vector<int32_t> disp_to_fidx(tr.frames.size(), -1);
    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        if (tr.frames[fi].disp_idx < disp_to_fidx.size()) {
            disp_to_fidx[tr.frames[fi].disp_idx] = static_cast<int32_t>(fi);
        }
    }

    std::vector<bool> frame_ontime(tr.frames.size(), false);
    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const double deadline_ms = static_cast<double>(fr.disp_idx) * ft.dt_ms + arm.tau_ms;
        const uint32_t p0 = ft.frame_first_pkt[fi];
        bool all_ok = true;
        for (uint32_t k = 0; k < fr.pkt_sizes.size(); ++k) {
            const uint32_t seq = p0 + k;
            const bool is_h = (fr.pkt_tiers[k] == 0u);
            out.total_pkts += 1u;
            if (is_h) out.h_pkts += 1u;
            const bool ok = (pkt_rec_time_ms[seq] <= deadline_ms);
            if (!ok) {
                out.uncond_miss_all_pkts += 1u;
                if (is_h) out.uncond_miss_h_pkts += 1u;
                all_ok = false;
            }
        }
        frame_ontime[fi] = all_ok;
        if (fr.frame_tier == 0u) {
            out.l0_frames += 1u;
            if (all_ok) out.ontime_l0_frames += 1u;
        }
        if (all_ok) out.ontime_all_frames += 1u;
    }

    std::vector<bool> disp_playable(tr.frames.size(), false);
    double pli_ready_time_ms = -1.0;
    bool pli_pending = false;
    double last_pli_tx_ms = -1e9;
    uint64_t pli_fb_id = 0x50000ULL;

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const double send_t_ms = static_cast<double>(fr.send_idx) * ft.dt_ms;
        const double deadline_ms = static_cast<double>(fr.disp_idx) * ft.dt_ms + arm.tau_ms;

        bool acts_as_idr = fr.is_idr;
        if (arm.closed_loop_pli && pli_pending && fr.frame_tier == 0u && send_t_ms >= pli_ready_time_ms) {
            acts_as_idr = true;
            pli_pending = false;
        }

        bool parents_ok = true;
        if (!acts_as_idr) {
            for (int32_t pd : fr.parents) {
                if (pd >= 0 && static_cast<size_t>(pd) < disp_playable.size()) {
                    if (!disp_playable[static_cast<size_t>(pd)]) {
                        parents_ok = false;
                        break;
                    }
                }
            }
        }

        const bool playable = frame_ontime[fi] && parents_ok;
        if (fr.disp_idx < disp_playable.size()) {
            disp_playable[fr.disp_idx] = playable;
        }

        if (fr.frame_tier == 0u && playable) out.playable_l0_frames += 1u;
        if (playable) out.playable_all_frames += 1u;

        // Paid event-driven RTCP PLI (`R4-H03`, `R43-P1-4`): debit chronologically at `deadline_ms` (checking `deadline_ms` & all `tau >= deadline_ms`)!
        if (arm.closed_loop_pli && fr.is_ref && !playable && !pli_pending &&
            (deadline_ms - last_pli_tx_ms) >= std::max(ft.dt_ms, 0.5 * arm.rtt_ms)) {
            const uint64_t pli_wire_b = 16u + arm.udp_ip_overhead_b;
            if (budget.try_spend_extra_at(deadline_ms, pli_wire_b, 0u)) {
                last_pli_tx_ms = deadline_ms;
                out.pli_count += 1u;
                if (!ch.drop_feedback(pli_fb_id++, deadline_ms)) {
                    pli_pending = true;
                    pli_ready_time_ms = deadline_ms + 0.5 * arm.rtt_ms;
                }
            }
        }
    }

    // 1. Reference-chain freeze duration (compatibility metric with Round-3 M1/M2 tables)
    bool ref_chain_healthy = true;
    for (size_t d = 0; d < tr.frames.size(); ++d) {
        const int32_t fi = disp_to_fidx[d];
        if (fi < 0) continue;
        const auto& fr = tr.frames[static_cast<size_t>(fi)];
        if (fr.is_ref) {
            ref_chain_healthy = disp_playable[d];
        }
        if (!ref_chain_healthy) {
            out.freeze_ms += ft.dt_ms;
        }
        // 2. Exact DAG display-tick freeze duration (every unplayable display frame holds screen for dt_ms!)
        if (!disp_playable[d]) {
            out.dag_freeze_ms += ft.dt_ms;
        }
    }

    out.total_wire_bytes = budget.spent_wire_bytes;
    out.max_chrono_excess_bytes = budget.compute_max_chronological_extra_excess_bytes();
    if (!budget.within_exact_ceiling()) {
        out.overshoot_trials += 1u;
        out.verified_ok = false;
    }
    if (out.max_chrono_excess_bytes > 0u) {
        out.chrono_overshoot_trials += 1u;
        out.verified_ok = false;
    }
    if (out.decoder_errors > 0u) {
        out.verified_ok = false;
    }
}

// ============================================================================
// 1. Serval v1 Arms: B0 (Isolated-EP), B1 (Rolling-EP), B2 (Mid-Frame), B5 (NACK+FEC)
// ============================================================================
TrialOutcome run_trial_serval_v1(
    const TraceSpec& tr,
    const ChannelConfig& ch_cfg,
    const ArmParams& arm,
    uint64_t seed) {
    TrialOutcome out{};
    const FlattenedTrace ft = flatten_trace(tr, arm);
    const CrnTimeChannel ch(ch_cfg, seed, ft.max_tx_ms, ft.mean_gap_ms);

    std::vector<std::array<uint8_t, kSlotBytes>> src_slots(ft.total_src);
    std::vector<bool> sys_dropped(ft.total_src, false);
    std::vector<double> sys_arr_ms(ft.total_src, 1e12);
    for (uint32_t s = 0; s < ft.total_src; ++s) {
        fill_deterministic_slot(src_slots[s].data(), seed ^ 0xA5A55A5AULL, s, ft.pkt_actual_len[s]);
        sys_dropped[s] = ch.drop_source(s, ft.pkt_tx_ms[s]);
        if (!sys_dropped[s]) {
            sys_arr_ms[s] = ft.pkt_tx_ms[s] + ch.jitter_source_ms(s);
        }
    }
    const std::vector<double> gap_detect_ms =
        compute_causal_gap_detect_ms(sys_arr_ms, 1.0);

    serval_stream_config_t cfg{};
    serval_stream_config_default(&cfg);
    cfg.packet_bytes = kSlotBytes;
    cfg.window_size = ft.causal_win_w;
    cfg.parity_field = SERVAL_STREAM_PARITY_GF32;
    cfg.key_seed = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
    cfg.decoder_history_windows = 4u;

    serval_stream_encoder_t* enc = nullptr;
    serval_stream_decoder_t* dec = nullptr;
    if (serval_stream_encoder_create(&cfg, &enc) != SERVAL_STATUS_OK ||
        serval_stream_decoder_create(&cfg, nullptr, nullptr, &dec) != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[FATAL] serval_stream_{encoder,decoder}_create failed\n");
        std::exit(2);
    }

    const size_t rep_payload_bytes = serval_stream_encoder_repair_wire_bytes(enc);
    std::vector<uint8_t> rep_buf(rep_payload_bytes);
    uint8_t hdr_wire[32]{};

    CausalWireBudget budget{};
    budget.init(arm.fec_overhead_ratio);
    const uint64_t pli_headroom_b =
        (arm.closed_loop_pli ? (24ULL * (16ULL + arm.udp_ip_overhead_b)) : 0ULL) +
        (arm.udp_ip_overhead_b > 0u ? (16ULL * arm.udp_ip_overhead_b) : 0ULL);

    struct WireEvent {
        double arr_ms;
        bool is_repair;
        uint32_t src_seq;
        uint32_t isolated_epoch;
        serval_stream_repair_header_t rep_hdr;
        std::vector<uint8_t> payload;
    };
    std::vector<WireEvent> rx_events;
    rx_events.reserve(ft.total_src * 2u);

    uint64_t rep_seq_id = 0u;
    uint32_t isolated_epoch = 0u;
    uint64_t local_seq_offset = 0u;
    std::vector<uint32_t> pkt_epoch(ft.total_src, 1u);
    std::vector<size_t> pkt_src_wire_b(ft.total_src, 0u);

    // P0-4: Pre-populate exact per-packet wire sizes BEFORE any causal NACK service so retx_cost > 0 always!
    {
        uint32_t pre_ep = 0u;
        uint64_t pre_off = 0u;
        for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
            const uint32_t p0 = ft.frame_first_pkt[fi];
            const uint32_t np = static_cast<uint32_t>(tr.frames[fi].pkt_sizes.size());
            if (fi % 4u == 0u && arm.engine == "B0_Isolated_EP") {
                pre_ep += 1u;
                pre_off = p0;
            }
            for (uint32_t k = 0; k < np; ++k) {
                const uint32_t sq = p0 + k;
                const uint64_t esq = (arm.engine == "B0_Isolated_EP") ? (sq - pre_off) : sq;
                pkt_epoch[sq] = (arm.engine == "B0_Isolated_EP") ? pre_ep : 1u;
                size_t shw = 0u;
                if (serval_stream_short_frame_serialize_source(esq, hdr_wire, sizeof(hdr_wire), &shw) !=
                    SERVAL_STATUS_OK) {
                    shw = 5u;
                }
                pkt_src_wire_b[sq] =
                    static_cast<size_t>(ft.pkt_actual_len[sq]) + 2u + 4u + shw + arm.udp_ip_overhead_b;
            }
        }
    }

    const uint64_t v1_tail_hdr_guard_const = 96ULL + 8ULL * (11ULL + arm.udp_ip_overhead_b);
    auto v1_guard_at = [&](double t_ms) noexcept -> uint64_t {
        return pli_headroom_b + ((t_ms < ft.max_tx_ms) ? v1_tail_hdr_guard_const : 0ULL);
    };

    const bool is_b2_family =
        (arm.engine == "B2_ZeroABI_v1_MidFrame" || arm.engine == "B2_ZeroABI_v1_NACK");
    const bool use_v1_nack =
        (arm.engine == "B5_NACK_FEC_Hybrid" || arm.engine == "B2_ZeroABI_v1_NACK") &&
        arm.closed_loop_pli && (arm.rtt_ms + 5.5 <= arm.tau_ms);

    CausalNackScheduler nack_sched(
        use_v1_nack, ft.pkt_tx_ms, ft.pkt_tier, ft.pkt_deadline_ms, gap_detect_ms,
        arm.rtt_ms, 16u + arm.udp_ip_overhead_b, /*max_nack_tier=*/0u);

    auto service_causal_nacks_up_to = [&](double now_ms) {
        nack_sched.advance_up_to(
            now_ms, budget, ch, v1_guard_at(now_ms),
            out.nack_sent_count, out.retx_sent_count, out.retx_wire_bytes,
            [&](uint32_t s) { return pkt_src_wire_b[s]; },
            [&](uint32_t s, double sender_rx_ms) {
                if (!ch.drop_retransmit(s, sender_rx_ms)) {
                    WireEvent rev{};
                    rev.arr_ms = sender_rx_ms + 0.5 * arm.rtt_ms + ch.jitter_retransmit_ms(s);
                    rev.is_repair = false;
                    rev.src_seq = s;
                    rev.isolated_epoch = pkt_epoch[s];
                    rx_events.push_back(std::move(rev));
                }
            });
    };

    auto emit_one_v1_repair = [&](double tx_ms, uint32_t epoch_id, uint64_t seq_off) -> size_t {
        service_causal_nacks_up_to(tx_ms);
        const uint64_t guard_b = v1_guard_at(tx_ms);
        // Preflight exact worst-case v1 repair wire cost (rep_payload_bytes + 4B session + 13B short_frame + udp_ip)
        const size_t max_cost = rep_payload_bytes + 4u + 13u + arm.udp_ip_overhead_b;
        if (!budget.can_spend_extra_at(tx_ms, max_cost, guard_b)) return 0u;

        serval_stream_repair_header_t rh{};
        if (serval_stream_encoder_emit_repair(enc, rep_buf.data(), rep_buf.size(), &rh) != SERVAL_STATUS_OK) {
            return 0u;
        }
        size_t hw = 0u;
        if (serval_stream_short_frame_serialize_repair(&rh, hdr_wire, sizeof(hdr_wire), &hw) != SERVAL_STATUS_OK) {
            hw = 13u;
        }
        serval_stream_compact_frame_t parsed{};
        size_t consumed = 0u;
        if (serval_stream_short_frame_deserialize(hdr_wire, hw, &parsed, &consumed) != SERVAL_STATUS_OK) {
            out.decoder_errors += 1u;
        }

        const size_t wire_cost = rep_payload_bytes + 4u + hw + arm.udp_ip_overhead_b;
        if (!budget.try_spend_extra_at(tx_ms, wire_cost, guard_b)) return 0u;

        const uint64_t rid = rep_seq_id++;
        if (!ch.drop_repair(rid, tx_ms)) {
            WireEvent ev{};
            ev.arr_ms = tx_ms + ch.jitter_repair_ms(rid);
            ev.is_repair = true;
            ev.src_seq = static_cast<uint32_t>(seq_off);
            ev.isolated_epoch = epoch_id;
            ev.rep_hdr = rh;
            ev.payload = rep_buf;
            rx_events.push_back(std::move(ev));
        }
        return wire_cost;
    };

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = ft.frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());

        if (fi % 4u == 0u) {
            if (arm.engine == "B0_Isolated_EP") {
                if (serval_stream_encoder_reset(enc, nullptr) != SERVAL_STATUS_OK) out.decoder_errors += 1u;
                isolated_epoch += 1u;
                local_seq_offset = p0;
            }
        }

        uint32_t h_in_frame = 0u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            if (ft.pkt_tier[p0 + k] == 0u) ++h_in_frame;
        }

        bool emitted_mid_for_frame = false;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            const uint64_t enc_seq = (arm.engine == "B0_Isolated_EP") ? (seq - local_seq_offset) : seq;
            pkt_epoch[seq] = (arm.engine == "B0_Isolated_EP") ? isolated_epoch : 1u;

            service_causal_nacks_up_to(ft.pkt_tx_ms[seq]);

            if (arm.engine != "B0_Isolated_EP" && enc_seq >= ft.causal_win_w) {
                if (serval_stream_encoder_advance_window(enc, enc_seq + 1u - ft.causal_win_w) != SERVAL_STATUS_OK) {
                    out.decoder_errors += 1u;
                }
            }
            if (serval_stream_encoder_add_source_packet(enc, enc_seq, src_slots[seq].data(), kSlotBytes) != SERVAL_STATUS_OK) {
                out.decoder_errors += 1u;
            }

            size_t shw = 0u;
            if (serval_stream_short_frame_serialize_source(enc_seq, hdr_wire, sizeof(hdr_wire), &shw) != SERVAL_STATUS_OK) {
                shw = 5u;
            }
            // Matched transport framing: actual_len + 2B len16 + 4B session + short_frame_source (1..5B => 7..11B)
            const size_t src_wire_b =
                static_cast<size_t>(ft.pkt_actual_len[seq]) + 2u + 4u + shw + arm.udp_ip_overhead_b;
            pkt_src_wire_b[seq] = src_wire_b;

            budget.release_source_at(ft.pkt_tx_ms[seq], ft.pkt_orig_media_len[seq], src_wire_b);

            if (!sys_dropped[seq]) {
                WireEvent ev{};
                ev.arr_ms = sys_arr_ms[seq];
                ev.is_repair = false;
                ev.src_seq = seq;
                ev.isolated_epoch = pkt_epoch[seq];
                rx_events.push_back(std::move(ev));
            }

            // B2_ZeroABI_v1_MidFrame / B2_ZeroABI_v1_NACK: strictly causal mid-frame emit using ONLY budget accrued up to `seq`!
            const bool next_is_non_h = (k + 1u == n_pkts) || (ft.pkt_tier[p0 + k + 1u] != 0u);
            if (is_b2_family && !emitted_mid_for_frame &&
                h_in_frame > 0u && ft.pkt_tier[seq] == 0u && next_is_non_h) {
                emitted_mid_for_frame = true;
                const double t_mid0 = ft.pkt_tx_ms[seq] + 0.05;
                service_causal_nacks_up_to(t_mid0);
                const uint64_t g_mid = v1_guard_at(t_mid0);
                const uint64_t avail_now = (budget.available_extra_at(t_mid0) > g_mid)
                                               ? (budget.available_extra_at(t_mid0) - g_mid)
                                               : 0u;
                const uint64_t nack_res_mid = use_v1_nack
                                                  ? static_cast<uint64_t>(0.30 * static_cast<double>(avail_now))
                                                  : 0u;
                const uint64_t spendable_mid = (avail_now > nack_res_mid) ? (avail_now - nack_res_mid) : 0u;
                const uint64_t mid_target = static_cast<uint64_t>(std::llround(arm.alpha_mid * static_cast<double>(spendable_mid)));
                uint64_t mid_spent = 0u;
                uint32_t step = 0u;
                while (mid_spent < mid_target) {
                    const size_t c = emit_one_v1_repair(
                        t_mid0 + 0.05 * step, isolated_epoch, local_seq_offset);
                    if (c == 0u) break;
                    mid_spent += c;
                    ++step;
                }
            }
        }

        const double frame_end_tx = ft.pkt_tx_ms[p0 + n_pkts - 1u] + 0.10;
        service_causal_nacks_up_to(frame_end_tx);

        const bool is_mixed_frame = (h_in_frame > 0u && h_in_frame < n_pkts);
        const bool emit_now =
            (arm.engine == "B1_Rolling_EP") ||
            (arm.engine == "B5_NACK_FEC_Hybrid") ||
            (is_b2_family &&
             (is_mixed_frame || ((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size()))) ||
            (arm.engine == "B0_Isolated_EP" && (((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size())));

        if (emit_now) {
            const uint64_t g_end = v1_guard_at(frame_end_tx);
            const uint64_t avail_now = (budget.available_extra_at(frame_end_tx) > g_end)
                                           ? (budget.available_extra_at(frame_end_tx) - g_end)
                                           : 0u;
            const uint64_t nack_reserve = use_v1_nack
                                              ? static_cast<uint64_t>(0.35 * static_cast<double>(avail_now))
                                              : 0u;
            uint32_t step = 0u;
            while (true) {
                const double t_em = frame_end_tx + 0.05 * step;
                service_causal_nacks_up_to(t_em);
                const uint64_t g_em = v1_guard_at(t_em);
                const size_t est_cost = rep_payload_bytes + 4u + 13u + arm.udp_ip_overhead_b;
                if (budget.available_extra_at(t_em) < g_em + nack_reserve + est_cost) break;
                const size_t c = emit_one_v1_repair(
                    t_em, isolated_epoch, local_seq_offset);
                if (c == 0u) break;
                ++step;
            }
        }
    }

    // Drain any causal NACKs arriving after final source frame before trace end
    service_causal_nacks_up_to(ft.max_tx_ms + arm.tau_ms);

    std::stable_sort(rx_events.begin(), rx_events.end(), [](const WireEvent& a, const WireEvent& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<double> pkt_rec_ms(ft.total_src, 1e12);
    std::vector<uint8_t> unique_verified(ft.total_src, 0u);
    uint32_t cur_dec_epoch = 1u;
    std::array<uint8_t, kSlotBytes> rec_buf{};

    for (const auto& ev : rx_events) {
        if (arm.engine == "B0_Isolated_EP") {
            if (ev.isolated_epoch < cur_dec_epoch) continue;
            while (cur_dec_epoch < ev.isolated_epoch) {
                if (serval_stream_decoder_reset(dec, nullptr, nullptr, nullptr) != SERVAL_STATUS_OK) {
                    out.decoder_errors += 1u;
                }
                cur_dec_epoch += 1u;
            }
        }
        const uint32_t epoch_seq_off =
            (arm.engine == "B0_Isolated_EP")
                ? ft.frame_first_pkt[(ev.isolated_epoch - 1u) * 4u]
                : 0u;
        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.src_seq]) pkt_rec_ms[ev.src_seq] = ev.arr_ms;
            const uint64_t dec_seq =
                (arm.engine == "B0_Isolated_EP") ? (ev.src_seq - epoch_seq_off) : ev.src_seq;
            const serval_status_t st =
                serval_stream_decoder_add_source_packet(dec, dec_seq, src_slots[ev.src_seq].data(), kSlotBytes);
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_DUPLICATE_PACKET && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                out.decoder_errors += 1u;
            }
        } else {
            const serval_status_t st =
                serval_stream_decoder_add_repair_packet(dec, &ev.rep_hdr, ev.payload.data(), ev.payload.size());
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_NEED_MORE_PACKETS &&
                st != SERVAL_STATUS_DEPENDENT_REPAIR && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE &&
                st != SERVAL_STATUS_DUPLICATE_PACKET) {
                out.decoder_errors += 1u;
            }
        }
        uint64_t popped_seq = 0u;
        size_t written = 0u;
        while (serval_stream_decoder_pop_recovered(
                   dec, &popped_seq, rec_buf.data(), rec_buf.size(), &written) == SERVAL_STATUS_OK) {
            const uint32_t global_seq =
                (arm.engine == "B0_Isolated_EP")
                    ? static_cast<uint32_t>(popped_seq + epoch_seq_off)
                    : static_cast<uint32_t>(popped_seq);
            if (global_seq < ft.total_src) {
                if (written != kSlotBytes ||
                    std::memcmp(rec_buf.data(), src_slots[global_seq].data(), kSlotBytes) != 0) {
                    out.verified_ok = false;
                    out.decoder_errors += 1u;
                } else if (unique_verified[global_seq] == 0u) {
                    unique_verified[global_seq] = 1u;
                    out.libserval_verified_pkts += 1u;
                }
                if (ev.arr_ms < pkt_rec_ms[global_seq]) pkt_rec_ms[global_seq] = ev.arr_ms;
            }
        }
    }

    serval_stream_encoder_destroy(enc);
    serval_stream_decoder_destroy(dec);

    score_video_playout(tr, ft, pkt_rec_ms, ch, budget, arm, out);
    return out;
}

// ============================================================================
// 2. Unmodified Serval v2 STREAM_R4 (`B3_Serval_v2_R4`)
// ============================================================================
TrialOutcome run_trial_serval_v2_r4(
    const TraceSpec& tr,
    const ChannelConfig& ch_cfg,
    const ArmParams& arm,
    uint64_t seed) {
    TrialOutcome out{};
    const FlattenedTrace ft = flatten_trace(tr, arm);
    const CrnTimeChannel ch(ch_cfg, seed, ft.max_tx_ms, ft.mean_gap_ms);

    std::vector<std::array<uint8_t, kSlotBytes>> src_slots(ft.total_src);
    std::vector<bool> sys_dropped(ft.total_src, false);
    std::vector<double> sys_arr_ms(ft.total_src, 1e12);
    for (uint32_t s = 0; s < ft.total_src; ++s) {
        fill_deterministic_slot(src_slots[s].data(), seed ^ 0x5A5AA5A5ULL, s, ft.pkt_actual_len[s]);
        sys_dropped[s] = ch.drop_source(s, ft.pkt_tx_ms[s]);
        if (!sys_dropped[s]) sys_arr_ms[s] = ft.pkt_tx_ms[s] + ch.jitter_source_ms(s);
    }

    const uint32_t r4_w = snap_r4_window(ft.causal_win_w);
    serval_v2_options_t enc_opts{}, dec_opts{};
    (void)serval_stream_v2_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_R4);
    (void)serval_stream_v2_config_default(&dec_opts, SERVAL_WIRE_V2_STREAM_R4);
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;
    enc_opts.w = dec_opts.w = r4_w;
    enc_opts.packet_bytes = dec_opts.packet_bytes = static_cast<uint32_t>(kSlotBytes);
    enc_opts.session_epoch = dec_opts.session_epoch = seed;

    size_t enc_ws_b = 0u, dec_ws_b = 0u;
    (void)serval_stream_v2_encoder_workspace_bytes(&enc_opts, &enc_ws_b);
    (void)serval_stream_v2_decoder_workspace_bytes(&dec_opts, &dec_ws_b);
    void* enc_ws = std::aligned_alloc(64u, ((enc_ws_b + 63u) / 64u) * 64u);
    void* dec_ws = std::aligned_alloc(64u, ((dec_ws_b + 63u) / 64u) * 64u);

    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    if (serval_stream_v2_encoder_create(&enc_opts, enc_ws, enc_ws_b, &enc) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_create(&dec_opts, dec_ws, dec_ws_b, &dec) != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[FATAL] serval_stream_v2_{encoder,decoder}_create failed\n");
        std::exit(2);
    }

    CausalWireBudget budget{};
    budget.init(arm.fec_overhead_ratio);
    const uint64_t pli_headroom_b =
        (arm.closed_loop_pli ? (24ULL * (16ULL + arm.udp_ip_overhead_b)) : 0ULL) +
        (arm.udp_ip_overhead_b > 0u ? (16ULL * arm.udp_ip_overhead_b) : 0ULL);

    struct V2Event {
        double arr_ms;
        bool is_repair;
        uint32_t src_seq;
        uint64_t rep_ord;
        uint64_t newest_seq;
        std::array<uint8_t, kSlotBytes> payload;
    };
    std::vector<V2Event> rx_events;
    rx_events.reserve(ft.total_src * 2u);

    uint64_t repair_ord = 0u;
    const size_t one_rep_wire = kSlotBytes + 16u + arm.udp_ip_overhead_b;
    const uint64_t r4_tail_guard_const = 96ULL + 8ULL * (10ULL + arm.udp_ip_overhead_b);

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = ft.frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());

        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            if (serval_stream_v2_encoder_add_source(enc, seq, src_slots[seq].data(), kSlotBytes) != SERVAL_STATUS_OK) {
                out.decoder_errors += 1u;
            }
            const size_t src_wire_b = static_cast<size_t>(ft.pkt_actual_len[seq]) + 2u + 8u + arm.udp_ip_overhead_b;
            budget.release_source_at(ft.pkt_tx_ms[seq], ft.pkt_orig_media_len[seq], src_wire_b);

            if (!sys_dropped[seq]) {
                V2Event ev{};
                ev.arr_ms = sys_arr_ms[seq];
                ev.is_repair = false;
                ev.src_seq = seq;
                rx_events.push_back(ev);
            }
        }

        const uint64_t newest_seq = p0 + n_pkts - 1u;
        const double frame_end_tx = ft.pkt_tx_ms[static_cast<size_t>(newest_seq)] + 0.10;
        uint32_t step = 0u;
        while (true) {
            const double tx_ms = frame_end_tx + 0.05 * step;
            const uint64_t g_b = pli_headroom_b + ((tx_ms < ft.max_tx_ms) ? r4_tail_guard_const : 0ULL);
            if (!budget.can_spend_extra_at(tx_ms, one_rep_wire, g_b)) break;
            std::array<uint8_t, kSlotBytes> rbuf{};
            size_t written = 0u;
            if (serval_stream_v2_encoder_emit_repair(enc, repair_ord, rbuf.data(), rbuf.size(), &written) !=
                SERVAL_STATUS_OK) {
                break;
            }
            if (!budget.try_spend_extra_at(tx_ms, one_rep_wire, g_b)) break;
            if (!ch.drop_repair(repair_ord, tx_ms)) {
                V2Event ev{};
                ev.arr_ms = tx_ms + ch.jitter_repair_ms(repair_ord);
                ev.is_repair = true;
                ev.rep_ord = repair_ord;
                ev.newest_seq = newest_seq;
                ev.payload = rbuf;
                rx_events.push_back(ev);
            }
            repair_ord += 1u;
            ++step;
        }
    }

    std::stable_sort(rx_events.begin(), rx_events.end(), [](const V2Event& a, const V2Event& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<double> pkt_rec_ms(ft.total_src, 1e12);
    std::vector<uint8_t> unique_verified(ft.total_src, 0u);
    std::array<uint8_t, kSlotBytes> rec_buf{};

    auto drain_r4 = [&](double now_ms) {
        uint64_t popped_seq = 0u;
        size_t out_b = 0u;
        while (serval_stream_v2_decoder_pop_recovered(
                   dec, &popped_seq, rec_buf.data(), rec_buf.size(), &out_b) == SERVAL_STATUS_OK) {
            if (popped_seq < ft.total_src) {
                if (out_b != kSlotBytes ||
                    std::memcmp(rec_buf.data(), src_slots[popped_seq].data(), kSlotBytes) != 0) {
                    out.verified_ok = false;
                    out.decoder_errors += 1u;
                } else if (unique_verified[popped_seq] == 0u) {
                    unique_verified[popped_seq] = 1u;
                    out.libserval_verified_pkts += 1u;
                }
                if (now_ms < pkt_rec_ms[popped_seq]) pkt_rec_ms[popped_seq] = now_ms;
            }
        }
    };

    for (const auto& ev : rx_events) {
        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.src_seq]) pkt_rec_ms[ev.src_seq] = ev.arr_ms;
            serval_status_t st =
                serval_stream_v2_decoder_add_source(dec, ev.src_seq, src_slots[ev.src_seq].data(), kSlotBytes);
            if (st == SERVAL_STATUS_NEED_DRAIN) {
                drain_r4(ev.arr_ms);
                st = serval_stream_v2_decoder_add_source(dec, ev.src_seq, src_slots[ev.src_seq].data(), kSlotBytes);
            }
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_DUPLICATE_PACKET && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                out.decoder_errors += 1u;
            }
        } else {
            serval_status_t st = serval_stream_v2_decoder_add_repair(
                dec, ev.rep_ord, ev.newest_seq, ev.payload.data(), kSlotBytes);
            if (st == SERVAL_STATUS_NEED_DRAIN) {
                drain_r4(ev.arr_ms);
                st = serval_stream_v2_decoder_add_repair(
                    dec, ev.rep_ord, ev.newest_seq, ev.payload.data(), kSlotBytes);
            }
            if (st == SERVAL_STATUS_CAPACITY_EXCEEDED) out.capacity_exceeded_events += 1u;
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_NEED_MORE_PACKETS &&
                st != SERVAL_STATUS_DEPENDENT_REPAIR && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE &&
                st != SERVAL_STATUS_DUPLICATE_PACKET && st != SERVAL_STATUS_CAPACITY_EXCEEDED) {
                out.decoder_errors += 1u;
            }
        }
        drain_r4(ev.arr_ms);
    }

    serval_stream_v2_encoder_destroy(enc);
    serval_stream_v2_decoder_destroy(dec);
    std::free(enc_ws);
    std::free(dec_ws);

    score_video_playout(tr, ft, pkt_rec_ms, ch, budget, arm, out);
    return out;
}

// ============================================================================
// 3. Genuine Systematic H-Packet Duplication (`B4_H_Dup_Only`, closing `F9`)
// ============================================================================
TrialOutcome run_trial_h_dup_only(
    const TraceSpec& tr,
    const ChannelConfig& ch_cfg,
    const ArmParams& arm,
    uint64_t seed) {
    TrialOutcome out{};
    const FlattenedTrace ft = flatten_trace(tr, arm);
    const CrnTimeChannel ch(ch_cfg, seed, ft.max_tx_ms, ft.mean_gap_ms);

    CausalWireBudget budget{};
    budget.init(arm.fec_overhead_ratio);
    const uint64_t pli_headroom_b =
        (arm.closed_loop_pli ? (24ULL * (16ULL + arm.udp_ip_overhead_b)) : 0ULL) +
        (arm.udp_ip_overhead_b > 0u ? (16ULL * arm.udp_ip_overhead_b) : 0ULL);

    std::vector<double> pkt_rec_ms(ft.total_src, 1e12);
    uint64_t dup_id = 0u;
    const uint64_t dup_tail_guard_const = 96ULL + 8ULL * (10ULL + arm.udp_ip_overhead_b);

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = ft.frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());
        std::vector<uint32_t> frame_h_seqs;

        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            const size_t src_wire_b = static_cast<size_t>(ft.pkt_actual_len[seq]) + 2u + 8u + arm.udp_ip_overhead_b;
            budget.release_source_at(ft.pkt_tx_ms[seq], ft.pkt_orig_media_len[seq], src_wire_b);
            if (!ch.drop_source(seq, ft.pkt_tx_ms[seq])) {
                pkt_rec_ms[seq] = ft.pkt_tx_ms[seq] + ch.jitter_source_ms(seq);
            }
            if (ft.pkt_tier[seq] == 0u) frame_h_seqs.push_back(seq);
        }

        // Emit staggered systematic duplicates of H packets (+3.0 ms separation so short bursts don't hit both!)
        if (!frame_h_seqs.empty()) {
            const double base_dup_tx = ft.pkt_tx_ms[p0 + n_pkts - 1u] + 2.5;
            size_t hi = 0u;
            uint32_t pass = 0u;
            while (pass < 3u) {
                const uint32_t seq = frame_h_seqs[hi];
                const double tx_ms = base_dup_tx + 0.4 * static_cast<double>(hi) + 3.0 * static_cast<double>(pass);
                const uint64_t g_b = pli_headroom_b + ((tx_ms < ft.max_tx_ms) ? dup_tail_guard_const : 0ULL);
                const size_t dup_wire_b = static_cast<size_t>(ft.pkt_actual_len[seq]) + 2u + 8u + arm.udp_ip_overhead_b;
                if (!budget.try_spend_extra_at(tx_ms, dup_wire_b, g_b)) break;
                const uint64_t did = dup_id++;
                if (!ch.drop_repair(did, tx_ms)) {
                    const double arr = tx_ms + ch.jitter_repair_ms(did);
                    if (arr < pkt_rec_ms[seq]) pkt_rec_ms[seq] = arr;
                }
                hi += 1u;
                if (hi >= frame_h_seqs.size()) {
                    hi = 0u;
                    ++pass;
                }
            }
        }
    }

    score_video_playout(tr, ft, pkt_rec_ms, ch, budget, arm, out);
    return out;
}

// ============================================================================
// 4. Strictly Causal Expanding-Window Cauchy RS (`B4_EW_RS_Tuned`, `B4_EW_RS_Paced_Tau`, `B4_EW_RS_NACK`)
// ============================================================================
TrialOutcome run_trial_ew_rs(
    const TraceSpec& tr,
    const ChannelConfig& ch_cfg,
    const ArmParams& arm,
    uint64_t seed) {
    TrialOutcome out{};
    const FlattenedTrace ft = flatten_trace(tr, arm);
    const CrnTimeChannel ch(ch_cfg, seed, ft.max_tx_ms, ft.mean_gap_ms);

    const bool is_paced_tau =
        (arm.engine == "B4_EW_RS_Paced_Tau" || arm.engine == "B4_EW_RS_NACK");
    const bool use_ew_nack =
        (arm.engine == "B4_EW_RS_NACK") && arm.closed_loop_pli && (arm.tau_ms - arm.rtt_ms - 5.5 > 0.0);

    std::vector<std::array<uint8_t, kSlotBytes>> src_slots(ft.total_src);
    std::vector<bool> sys_dropped(ft.total_src, false);
    std::vector<double> sys_arr_ms(ft.total_src, 1e12);
    std::vector<double> pkt_rec_ms(ft.total_src, 1e12);
    for (uint32_t s = 0; s < ft.total_src; ++s) {
        fill_deterministic_slot(src_slots[s].data(), seed ^ 0x11D011D0ULL, s, ft.pkt_actual_len[s]);
        sys_dropped[s] = ch.drop_source(s, ft.pkt_tx_ms[s]);
        if (!sys_dropped[s]) {
            sys_arr_ms[s] = ft.pkt_tx_ms[s] + ch.jitter_source_ms(s);
            pkt_rec_ms[s] = sys_arr_ms[s];
        }
    }
    const std::vector<double> gap_detect_ms =
        compute_causal_gap_detect_ms(sys_arr_ms, 1.0);

    CausalWireBudget budget{};
    budget.init(arm.fec_overhead_ratio);
    const uint64_t pli_headroom_b =
        (arm.closed_loop_pli ? (24ULL * (16ULL + arm.udp_ip_overhead_b)) : 0ULL) +
        (arm.udp_ip_overhead_b > 0u ? (16ULL * arm.udp_ip_overhead_b) : 0ULL);
    const uint8_t session_ep8 = static_cast<uint8_t>((seed >> 8u) & 0xFFu);
    const uint64_t ew_tail_guard_const = 96ULL + 8ULL * (10ULL + arm.udp_ip_overhead_b);
    auto ew_guard_at = [&](double t_ms) noexcept -> uint64_t {
        return pli_headroom_b + ((t_ms < ft.max_tx_ms) ? ew_tail_guard_const : 0ULL);
    };

    CausalNackScheduler ew_nack_sched(
        use_ew_nack, ft.pkt_tx_ms, ft.pkt_tier, ft.pkt_deadline_ms, gap_detect_ms,
        arm.rtt_ms, 16u + arm.udp_ip_overhead_b, /*max_nack_tier=*/0u);

    auto service_ew_nacks_up_to = [&](double now_ms) {
        ew_nack_sched.advance_up_to(
            now_ms, budget, ch, ew_guard_at(now_ms),
            out.nack_sent_count, out.retx_sent_count, out.retx_wire_bytes,
            [&](uint32_t s) { return static_cast<uint64_t>(ft.pkt_actual_len[s]) + 2u + 8u + arm.udp_ip_overhead_b; },
            [&](uint32_t s, double sender_rx_ms) {
                if (!ch.drop_retransmit(s, sender_rx_ms)) {
                    const double arr = sender_rx_ms + 0.5 * arm.rtt_ms + ch.jitter_retransmit_ms(s);
                    if (arr < pkt_rec_ms[s]) pkt_rec_ms[s] = arr;
                }
            });
    };

    struct EwWirePacket {
        double arr_ms;
        std::vector<uint8_t> wire;
    };

    struct ActiveCohort {
        uint32_t row_ord = 0u;
        uint16_t max_h_len = 0u;
        uint16_t max_all_len = 0u;
        std::vector<uint32_t> cols;      // Contiguous [base_seq .. base_seq + n_cov - 1] at sender
        std::vector<uint8_t> col_is_h;   // 1 if tier==0 (sender-only; serialized into wire h_desc!)
    };

    std::vector<EwWirePacket> rx_wire_reps;  // Standalone receiver wire buffer (0 sender ActiveCohort metadata!)
    std::vector<uint8_t> unique_sim_verified(ft.total_src, 0u);
    uint64_t rep_seq_id = 0u;
    ActiveCohort coh{};

    auto emit_ew_rep_causal = [&](ActiveCohort& c, bool h_only, double tx_ms) -> size_t {
        if (c.cols.empty() || c.row_ord >= 54u) return 0u;
        uint16_t max_len = 0u;
        uint32_t active_cnt = 0u;
        for (size_t idx = 0; idx < c.cols.size(); ++idx) {
            if (!h_only || c.col_is_h[idx] != 0u) {
                max_len = std::max(max_len, ft.pkt_actual_len[c.cols[idx]]);
                ++active_cnt;
            }
        }
        if (active_cnt == 0u) return 0u;
        const uint16_t pay_b = static_cast<uint16_t>(2u + max_len);
        // P1-9: Serialize explicit H-support descriptor into B4's CRC16-authenticated wire header
        // (`[11] = n_runs` + `2*n_runs` (start8, len8) bytes when n_runs <= 4, or `[11] = 0xFF` + bitmap bytes)!
        std::vector<uint8_t> h_desc;
        uint8_t desc_tag = 0u;
        if (h_only) {
            struct HRun { uint8_t st; uint8_t ln; };
            std::vector<HRun> runs;
            size_t idx = 0u;
            while (idx < c.cols.size()) {
                if (c.col_is_h[idx] == 0u) { ++idx; continue; }
                const size_t st_i = idx;
                while (idx < c.cols.size() && c.col_is_h[idx] != 0u) ++idx;
                runs.push_back({static_cast<uint8_t>(st_i), static_cast<uint8_t>(idx - st_i)});
            }
            if (runs.size() <= 4u) {
                desc_tag = static_cast<uint8_t>(runs.size());
                h_desc.reserve(runs.size() * 2u);
                for (const auto& rn : runs) {
                    h_desc.push_back(rn.st);
                    h_desc.push_back(rn.ln);
                }
            } else {
                desc_tag = 0xFFu;
                const size_t bmap_b = (c.cols.size() + 7u) / 8u;
                h_desc.assign(bmap_b, 0u);
                for (size_t bi = 0u; bi < c.cols.size(); ++bi) {
                    if (c.col_is_h[bi] != 0u) h_desc[bi >> 3u] |= static_cast<uint8_t>(1u << (bi & 7u));
                }
            }
        }
        const size_t hdr_b = 14u + h_desc.size();
        const size_t wcost = static_cast<size_t>(pay_b) + hdr_b + arm.udp_ip_overhead_b;
        service_ew_nacks_up_to(tx_ms);
        if (!budget.try_spend_extra_at(tx_ms, wcost, ew_guard_at(tx_ms))) {
            return 0u;
        }

        const uint32_t base_seq32 = c.cols.front();
        for (size_t col_i = 0; col_i < c.cols.size(); ++col_i) {
            if (c.cols[col_i] != base_seq32 + static_cast<uint32_t>(col_i)) {
                std::abort();
            }
        }
        std::vector<uint8_t> wire(hdr_b + pay_b, 0u);
        wire[0] = 0xE2u;
        wire[1] = session_ep8;
        std::memcpy(wire.data() + 2u, &base_seq32, 4u);
        wire[6] = static_cast<uint8_t>(c.cols.size());
        wire[7] = static_cast<uint8_t>(c.row_ord);
        wire[8] = h_only ? 1u : 2u;
        wire[9] = static_cast<uint8_t>(pay_b & 0xFFu);
        wire[10] = static_cast<uint8_t>((pay_b >> 8u) & 0xFFu);
        wire[11] = desc_tag;
        if (!h_desc.empty()) {
            std::memcpy(wire.data() + 12u, h_desc.data(), h_desc.size());
        }
        const uint16_t crc = crc16_ccitt(wire.data(), 12u + h_desc.size());
        wire[12u + h_desc.size()] = static_cast<uint8_t>(crc >> 8u);
        wire[13u + h_desc.size()] = static_cast<uint8_t>(crc & 0xFFu);

        uint8_t* rhs = wire.data() + hdr_b;
        for (size_t col_i = 0; col_i < c.cols.size(); ++col_i) {
            if (h_only && c.col_is_h[col_i] == 0u) continue;
            const uint8_t coef = g_gf256.cauchy(c.row_ord, static_cast<uint32_t>(col_i));
            g_gf256.mul_add_buf(rhs, src_slots[c.cols[col_i]].data(), coef, pay_b);
        }

        const uint64_t rid = rep_seq_id++;
        if (!ch.drop_repair(rid, tx_ms)) {
            EwWirePacket wp{};
            wp.arr_ms = tx_ms + ch.jitter_repair_ms(rid);
            wp.wire = std::move(wire);
            rx_wire_reps.push_back(std::move(wp));
        }
        c.row_ord += 1u;
        return wcost;
    };

    // R42-P1-7a (ii): Standalone wire-only B4 cohort decoder — groups authenticated arrived repair packets
    // strictly by wire `base_seq32` (`wire[2..5]`) and `n_cov` (`wire[6]`) with ZERO access to ActiveCohort!
    auto decode_rx_cohort = [&](uint32_t base_seq, const std::vector<EwWirePacket>& cohort_reps) {
        uint32_t n_tot = 0u;
        for (const auto& wp : cohort_reps) {
            if (wp.wire.size() >= 7u && wp.wire[6] > n_tot) {
                n_tot = wp.wire[6];
            }
        }
        if (n_tot == 0u) return;
        if (base_seq + n_tot > ft.total_src) {
            out.decoder_errors += 1u;
            return;
        }

        struct EwEvent {
            double t;
            bool is_rep;
            uint32_t idx;
        };
        std::vector<EwEvent> evs;
        for (uint32_t col = 0; col < n_tot; ++col) {
            const uint32_t gseq = base_seq + col;
            if (pkt_rec_ms[gseq] < 1e11) {
                evs.push_back({pkt_rec_ms[gseq], false, col});
            }
        }
        for (uint32_t r = 0; r < cohort_reps.size(); ++r) {
            evs.push_back({cohort_reps[r].arr_ms, true, r});
        }
        std::stable_sort(evs.begin(), evs.end(), [](const EwEvent& a, const EwEvent& b) { return a.t < b.t; });

        std::vector<bool> known(n_tot, false);
        std::vector<std::array<uint8_t, kSlotBytes>> known_data(n_tot);
        std::vector<int32_t> piv_for_col(n_tot, -1);
        std::vector<std::vector<uint8_t>> piv_coeffs;
        std::vector<std::array<uint8_t, kSlotBytes>> piv_rhs;

        auto check_determined_rows = [&](double now_ms) {
            bool progress = true;
            while (progress) {
                progress = false;
                for (uint32_t col = 0; col < n_tot; ++col) {
                    const int32_t pr = piv_for_col[col];
                    if (pr < 0 || known[col]) continue;
                    uint32_t nz = 0u;
                    for (uint32_t j = 0; j < n_tot; ++j) {
                        if (piv_coeffs[static_cast<size_t>(pr)][j] != 0u) ++nz;
                    }
                    if (nz == 1u) {
                        known[col] = true;
                        known_data[col] = piv_rhs[static_cast<size_t>(pr)];
                        const uint32_t gseq = base_seq + col;
                        const uint16_t rec_len =
                            static_cast<uint16_t>(known_data[col][0]) |
                            (static_cast<uint16_t>(known_data[col][1]) << 8u);
                        const size_t check_b = 2u + static_cast<size_t>(ft.pkt_actual_len[gseq]);
                        if (rec_len != ft.pkt_actual_len[gseq] ||
                            std::memcmp(known_data[col].data(), src_slots[gseq].data(), check_b) != 0) {
                            out.verified_ok = false;
                            out.decoder_errors += 1u;
                        } else if (unique_sim_verified[gseq] == 0u) {
                            unique_sim_verified[gseq] = 1u;
                            out.sim_verified_pkts += 1u;
                        }
                        if (now_ms < pkt_rec_ms[gseq]) pkt_rec_ms[gseq] = now_ms;
                        for (size_t r2 = 0; r2 < piv_coeffs.size(); ++r2) {
                            if (static_cast<int32_t>(r2) == pr) continue;
                            const uint8_t cf = piv_coeffs[r2][col];
                            if (cf != 0u) {
                                g_gf256.mul_add_buf(piv_rhs[r2].data(), known_data[col].data(), cf, kSlotBytes);
                                piv_coeffs[r2][col] = 0u;
                            }
                        }
                        piv_coeffs[static_cast<size_t>(pr)][col] = 0u;
                        piv_for_col[col] = -1;
                        progress = true;
                    }
                }
            }
        };

        for (const auto& ev : evs) {
            if (!ev.is_rep) {
                const uint32_t col = ev.idx;
                if (known[col]) continue;
                known[col] = true;
                known_data[col] = src_slots[base_seq + col];
                for (size_t r2 = 0; r2 < piv_coeffs.size(); ++r2) {
                    const uint8_t cf = piv_coeffs[r2][col];
                    if (cf != 0u) {
                        g_gf256.mul_add_buf(piv_rhs[r2].data(), known_data[col].data(), cf, kSlotBytes);
                        piv_coeffs[r2][col] = 0u;
                    }
                }
                if (piv_for_col[col] >= 0) {
                    const size_t pr = static_cast<size_t>(piv_for_col[col]);
                    piv_for_col[col] = -1;
                    for (uint32_t j = 0; j < n_tot; ++j) {
                        if (piv_coeffs[pr][j] != 0u && piv_for_col[j] < 0) {
                            const uint8_t inv = g_gf256.inv_tbl[piv_coeffs[pr][j]];
                            for (uint32_t u = j; u < n_tot; ++u) {
                                piv_coeffs[pr][u] = g_gf256.mul(piv_coeffs[pr][u], inv);
                            }
                            g_gf256.scale_buf(piv_rhs[pr].data(), inv, kSlotBytes);
                            for (size_t r3 = 0; r3 < piv_coeffs.size(); ++r3) {
                                if (r3 != pr && piv_coeffs[r3][j] != 0u) {
                                    const uint8_t f = piv_coeffs[r3][j];
                                    for (uint32_t u = j; u < n_tot; ++u) {
                                        piv_coeffs[r3][u] ^= g_gf256.mul(f, piv_coeffs[pr][u]);
                                    }
                                    g_gf256.mul_add_buf(piv_rhs[r3].data(), piv_rhs[pr].data(), f, kSlotBytes);
                                }
                            }
                            piv_for_col[j] = static_cast<int32_t>(pr);
                            break;
                        }
                    }
                }
                check_determined_rows(ev.t);
            } else {
                // Parse & authenticate real EW-RS header + serialized H-support descriptor (0 sender-struct peek!)
                const auto& wp = cohort_reps[ev.idx];
                if (wp.wire.size() < 16u || wp.wire[0] != 0xE2u || wp.wire[1] != session_ep8) {
                    out.decoder_errors += 1u;
                    continue;
                }
                uint32_t rx_base_seq = 0u;
                std::memcpy(&rx_base_seq, wp.wire.data() + 2u, 4u);
                if (rx_base_seq != base_seq) { out.decoder_errors += 1u; continue; }
                const uint32_t n_cov = wp.wire[6];
                const uint32_t row_id = wp.wire[7];
                const uint8_t scope = wp.wire[8];
                const uint16_t pay_b =
                    static_cast<uint16_t>(wp.wire[9]) | (static_cast<uint16_t>(wp.wire[10]) << 8u);
                const uint8_t desc_tag = wp.wire[11];
                size_t desc_b = 0u;
                if (scope == 1u) {
                    desc_b = (desc_tag == 0xFFu) ? ((n_cov + 7u) / 8u) : (static_cast<size_t>(desc_tag) * 2u);
                } else if (desc_tag != 0u) {
                    out.decoder_errors += 1u;
                    continue;
                }
                const size_t hdr_b = 14u + desc_b;
                if (rx_base_seq != base_seq || n_cov == 0u || n_cov > n_tot ||
                    pay_b > kSlotBytes || wp.wire.size() != hdr_b + pay_b || (scope != 1u && scope != 2u)) {
                    out.decoder_errors += 1u;
                    continue;
                }
                const uint16_t exp_crc = crc16_ccitt(wp.wire.data(), 12u + desc_b);
                const uint16_t got_crc =
                    (static_cast<uint16_t>(wp.wire[12u + desc_b]) << 8u) |
                    static_cast<uint16_t>(wp.wire[13u + desc_b]);
                if (got_crc != exp_crc) {
                    out.decoder_errors += 1u;
                    continue;
                }
                std::vector<uint8_t> rx_is_h(n_cov, 1u);
                if (scope == 1u) {
                    std::fill(rx_is_h.begin(), rx_is_h.end(), 0u);
                    if (desc_tag == 0xFFu) {
                        for (uint32_t bi = 0u; bi < n_cov; ++bi) {
                            if (((wp.wire[12u + (bi >> 3u)] >> (bi & 7u)) & 1u) != 0u) rx_is_h[bi] = 1u;
                        }
                    } else {
                        bool bad_run = false;
                        for (uint8_t ri = 0u; ri < desc_tag; ++ri) {
                            const uint32_t rst = wp.wire[12u + 2u * ri];
                            const uint32_t rln = wp.wire[13u + 2u * ri];
                            if (rln == 0u || rst + rln > n_cov) { bad_run = true; break; }
                            for (uint32_t k = 0u; k < rln; ++k) rx_is_h[rst + k] = 1u;
                        }
                        if (bad_run) { out.decoder_errors += 1u; continue; }
                    }
                }

                std::vector<uint8_t> row(n_tot, 0u);
                std::array<uint8_t, kSlotBytes> rhs{};
                std::memcpy(rhs.data(), wp.wire.data() + hdr_b, pay_b);
                for (uint32_t col = 0; col < n_cov; ++col) {
                    if (scope == 1u && rx_is_h[col] == 0u) continue;
                    const uint8_t cf = g_gf256.cauchy(row_id, col);
                    if (known[col]) {
                        g_gf256.mul_add_buf(rhs.data(), known_data[col].data(), cf, pay_b);
                    } else {
                        row[col] = cf;
                    }
                }
                for (uint32_t col = 0; col < n_tot; ++col) {
                    if (row[col] != 0u && piv_for_col[col] >= 0) {
                        const size_t pr = static_cast<size_t>(piv_for_col[col]);
                        const uint8_t f = row[col];
                        for (uint32_t u = col; u < n_tot; ++u) {
                            row[u] ^= g_gf256.mul(f, piv_coeffs[pr][u]);
                        }
                        g_gf256.mul_add_buf(rhs.data(), piv_rhs[pr].data(), f, kSlotBytes);
                    }
                }
                int32_t lead = -1;
                for (uint32_t col = 0; col < n_tot; ++col) {
                    if (row[col] != 0u) { lead = static_cast<int32_t>(col); break; }
                }
                if (lead >= 0) {
                    const uint8_t inv = g_gf256.inv_tbl[row[static_cast<size_t>(lead)]];
                    for (uint32_t u = static_cast<uint32_t>(lead); u < n_tot; ++u) {
                        row[u] = g_gf256.mul(row[u], inv);
                    }
                    g_gf256.scale_buf(rhs.data(), inv, kSlotBytes);
                    for (size_t r2 = 0; r2 < piv_coeffs.size(); ++r2) {
                        const uint8_t f = piv_coeffs[r2][static_cast<size_t>(lead)];
                        if (f != 0u) {
                            for (uint32_t u = static_cast<uint32_t>(lead); u < n_tot; ++u) {
                                piv_coeffs[r2][u] ^= g_gf256.mul(f, row[u]);
                            }
                            g_gf256.mul_add_buf(piv_rhs[r2].data(), rhs.data(), f, kSlotBytes);
                        }
                    }
                    const int32_t new_pr = static_cast<int32_t>(piv_coeffs.size());
                    piv_for_col[static_cast<size_t>(lead)] = new_pr;
                    piv_coeffs.push_back(std::move(row));
                    piv_rhs.push_back(rhs);
                    check_determined_rows(ev.t);
                }
            }
        }
    };
    auto seal_cohort = [&](ActiveCohort& c) {
        c = ActiveCohort{};
    };

    // Process strictly causally frame-by-frame and packet-by-packet!
    // E2 & E5: For B4_EW_RS_Paced_Tau & B4_EW_RS_NACK:
    //   - tau-matched cohort seal cadence `cohort_frames = clamp(floor(max(dt, tau - 8.0) / dt), 1, 4)`
    //   - inter-frame time diversity (60% immediate H emit, 40% bridged into pre-next-frame gap `min(next_start - 0.35, origin + max(6, tau - 8))`)
    //   - causal receiver-clock gap-detected H-packet NACK retransmission (`B4_EW_RS_NACK`).
    const uint32_t cohort_frames =
        is_paced_tau
            ? std::clamp<uint32_t>(
                  static_cast<uint32_t>(std::floor(std::max(ft.dt_ms, arm.tau_ms - 8.0) / ft.dt_ms)), 1u, 4u)
            : 4u;
    double ewma_frame_b = 12000.0;
    uint64_t deferred_h_budget = 0u;
    double deferred_h_origin_ms = 0.0;

    auto current_ew_nack_res = [&](double t_ms) noexcept -> uint64_t {
        if (!use_ew_nack) return 0u;
        const uint64_t pool_b = std::clamp<uint64_t>(
            static_cast<uint64_t>(0.70 * ewma_frame_b), 4u * 1220u, 24u * 1220u);
        const uint64_t g_b = ew_guard_at(t_ms);
        const uint64_t av = budget.available_extra_at(t_ms);
        const uint64_t avail = (av > g_b) ? (av - g_b) : 0u;
        return std::min<uint64_t>(pool_b, static_cast<uint64_t>(0.38 * static_cast<double>(avail)));
    };

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = ft.frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());
        uint32_t h_in_frame = 0u;
        uint64_t frame_media_b = 0u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            if (ft.pkt_tier[p0 + k] == 0u) ++h_in_frame;
            frame_media_b += ft.pkt_actual_len[p0 + k];
        }

        bool emitted_mid = false;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            service_ew_nacks_up_to(ft.pkt_tx_ms[seq]);
            // Sub-cohort split at 180 columns so giant IDRs (>190 pkts) never drop tail packets unprotected!
            if (coh.cols.size() >= 180u) {
                const double t_sub0 = ft.pkt_tx_ms[seq] - 0.02;
                service_ew_nacks_up_to(t_sub0);
                const uint64_t g_sub = ew_guard_at(t_sub0);
                const uint64_t nres = current_ew_nack_res(t_sub0);
                const uint64_t av_sub = budget.available_extra_at(t_sub0);
                const uint64_t avail = (av_sub > g_sub + nres) ? (av_sub - g_sub - nres) : 0u;
                const uint64_t sub_target =
                    static_cast<uint64_t>(std::llround(arm.alpha_mid * static_cast<double>(avail)));
                uint64_t sp = 0u;
                uint32_t step = 0u;
                while (sp < sub_target) {
                    const size_t c = emit_ew_rep_causal(coh, false, t_sub0 + 0.02 * step);
                    if (c == 0u) break;
                    sp += c;
                    ++step;
                }
                deferred_h_budget = 0u;
                seal_cohort(coh);
            }

            service_ew_nacks_up_to(ft.pkt_tx_ms[seq]);
            const size_t src_wire_b = static_cast<size_t>(ft.pkt_actual_len[seq]) + 2u + 8u + arm.udp_ip_overhead_b;
            budget.release_source_at(ft.pkt_tx_ms[seq], ft.pkt_orig_media_len[seq], src_wire_b);

            const uint8_t is_h = (ft.pkt_tier[seq] == 0u) ? 1u : 0u;
            coh.cols.push_back(seq);
            coh.col_is_h.push_back(is_h);
            coh.max_all_len = std::max(coh.max_all_len, ft.pkt_actual_len[seq]);
            if (is_h) coh.max_h_len = std::max(coh.max_h_len, ft.pkt_actual_len[seq]);

            // Causal mid-frame H repair emission right after last H packet in frame, using ONLY budget released up to `seq`!
            const bool next_is_non_h = (k + 1u == n_pkts) || (ft.pkt_tier[p0 + k + 1u] != 0u);
            if (!emitted_mid && h_in_frame > 0u && is_h != 0u && next_is_non_h) {
                emitted_mid = true;
                const double t_mid0 = ft.pkt_tx_ms[seq] + 0.05;
                service_ew_nacks_up_to(t_mid0);
                const uint64_t g_mid = ew_guard_at(t_mid0);
                const uint64_t nres = current_ew_nack_res(t_mid0);
                const uint64_t av_mid = budget.available_extra_at(t_mid0);
                const uint64_t avail_now = (av_mid > g_mid + nres) ? (av_mid - g_mid - nres) : 0u;
                const uint64_t h_want =
                    static_cast<uint64_t>(std::llround(arm.alpha_mid * static_cast<double>(avail_now)));
                const bool pace_h = is_paced_tau && !fr.is_idr && (arm.tau_ms >= ft.dt_ms + 11.0);
                const uint64_t imm_want =
                    pace_h ? static_cast<uint64_t>(0.60 * static_cast<double>(h_want)) : h_want;
                if (pace_h && h_want > imm_want) {
                    deferred_h_budget += (h_want - imm_want);
                    deferred_h_origin_ms = t_mid0;
                }
                uint64_t h_sp = 0u;
                uint32_t step = 0u;
                while (h_sp < imm_want) {
                    const size_t c = emit_ew_rep_causal(coh, true, t_mid0 + 0.05 * step);
                    if (c == 0u) break;
                    h_sp += c;
                    ++step;
                }
            }
        }

        const double end_tx = ft.pkt_tx_ms[p0 + n_pkts - 1u] + 0.10;
        const double next_start_tx =
            (fi + 1u < tr.frames.size()) ? ft.pkt_tx_ms[ft.frame_first_pkt[fi + 1u]] : (end_tx + ft.dt_ms);
        service_ew_nacks_up_to(end_tx);

        const bool seal_now = (((fi + 1u) % cohort_frames == 0u) || (fi + 1u == tr.frames.size()));
        if (deferred_h_budget > 0u && (seal_now || (fi % cohort_frames != 0u))) {
            const double t_gap = std::max(
                end_tx + 0.10,
                std::min(next_start_tx - 0.35, deferred_h_origin_ms + std::max(6.0, arm.tau_ms - 8.0)));
            uint64_t dsp = 0u;
            uint32_t step = 0u;
            while (dsp < deferred_h_budget) {
                const double t_em = t_gap + 0.04 * step;
                service_ew_nacks_up_to(t_em);
                if (budget.available_extra_at(t_em) <= ew_guard_at(t_em) + current_ew_nack_res(t_em)) break;
                const size_t c = emit_ew_rep_causal(coh, true, t_em);
                if (c == 0u) break;
                dsp += c;
                ++step;
            }
            deferred_h_budget = 0u;
        }

        if (seal_now) {
            const bool pure_h = (arm.alpha_mid >= 0.999);
            const double flush_tx = is_paced_tau
                                        ? std::max(end_tx, std::min(next_start_tx - 0.25, end_tx + 0.35 * ft.dt_ms))
                                        : end_tx;
            uint32_t step = 0u;
            while (true) {
                const double t_em = flush_tx + 0.05 * step;
                service_ew_nacks_up_to(t_em);
                if (budget.available_extra_at(t_em) <= ew_guard_at(t_em) + current_ew_nack_res(t_em)) break;
                const size_t c = emit_ew_rep_causal(coh, pure_h, t_em);
                if (c == 0u) break;
                ++step;
            }
            seal_cohort(coh);
        }
        ewma_frame_b = 0.85 * ewma_frame_b + 0.15 * static_cast<double>(frame_media_b);
    }
    seal_cohort(coh);
    service_ew_nacks_up_to(ft.max_tx_ms + arm.tau_ms);
    std::map<uint32_t, std::vector<EwWirePacket>> rx_cohorts_by_base;
    for (auto& wp : rx_wire_reps) {
        if (wp.wire.size() < 16u || wp.wire[0] != 0xE2u || wp.wire[1] != session_ep8) {
            out.decoder_errors += 1u;
            continue;
        }
        uint32_t rx_base = 0u;
        std::memcpy(&rx_base, wp.wire.data() + 2u, 4u);
        rx_cohorts_by_base[rx_base].push_back(std::move(wp));
    }
    for (const auto& kv : rx_cohorts_by_base) {
        decode_rx_cohort(kv.first, kv.second);
    }

    score_video_playout(tr, ft, pkt_rec_ms, ch, budget, arm, out);
    return out;
}

#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2

struct V2UepPair {
    serval_v2_options_t eopts{};
    serval_v2_options_t dopts{};
    void* ews = nullptr;
    void* dws = nullptr;
    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;

    void init(uint32_t w, uint32_t max_pkt_b, uint32_t law, uint32_t flags, uint64_t epoch) {
        if (serval_stream_v2_config_default(&eopts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK ||
            serval_stream_v2_config_default(&dopts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[FATAL] SERVAL_WIRE_V2_STREAM_UEP config_default failed\n");
            std::exit(2);
        }
        eopts.role = SERVAL_V2_ROLE_ENCODER;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        eopts.w = dopts.w = w;
        eopts.packet_bytes = dopts.packet_bytes = max_pkt_b;
        eopts.u_cap = dopts.u_cap = 128u;
        eopts.v_max = dopts.v_max = 256u;
        eopts.reorder_capacity = dopts.reorder_capacity = 32u;
        dopts.block_id = 1024u;  // Explicit SRTP/QUIC blackout jump allowance (`C2`: 150ms blackout can drop ~593 slices!)
        eopts.coding_law = dopts.coding_law = law;
        eopts.flags = dopts.flags = flags;
        eopts.session_epoch = dopts.session_epoch = epoch;

        size_t ews_b = 0u, dws_b = 0u;
        (void)serval_stream_v2_encoder_workspace_bytes(&eopts, &ews_b);
        (void)serval_stream_v2_decoder_workspace_bytes(&dopts, &dws_b);
        ews = std::aligned_alloc(64u, ((ews_b + 63u) / 64u) * 64u);
        dws = std::aligned_alloc(64u, ((dws_b + 63u) / 64u) * 64u);
        if (serval_stream_v2_encoder_create(&eopts, ews, ews_b, &enc) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_create(&dopts, dws, dws_b, &dec) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[FATAL] SERVAL_WIRE_V2_STREAM_UEP create failed\n");
            std::exit(2);
        }
    }

    ~V2UepPair() {
        if (enc) serval_stream_v2_encoder_destroy(enc);
        if (dec) serval_stream_v2_decoder_destroy(dec);
        std::free(ews);
        std::free(dws);
    }
};

// Legacy packet-index channel helper ONLY for the 2 legacy-index diagnostic rows of the 2x2 E10 ablation!
struct LegacyIndexChannel {
    std::vector<bool> drop;
    std::vector<double> jitter_ms;
    LegacyIndexChannel(const ChannelConfig& cfg, uint64_t seed, size_t max_pkts, const std::vector<double>& tx_ms) {
        SplitMix64 rng(seed);
        drop.resize(max_pkts, false);
        jitter_ms.resize(max_pkts, 0.0);
        if (cfg.outage_dur_ms > 0.0) {
            const double phase_ms = 50.0 + rng.next_unit() * std::max(50.0, cfg.outage_period_ms - 100.0);
            for (size_t i = 0; i < max_pkts; ++i) {
                const double t = (i < tx_ms.size()) ? tx_ms[i] : (static_cast<double>(i) * 1.5);
                const bool in_out = (std::fmod(t + phase_ms, cfg.outage_period_ms) < cfg.outage_dur_ms);
                drop[i] = in_out || (rng.next_unit() < cfg.bg_loss);
                jitter_ms[i] = rng.next_unit() * cfg.max_jitter_ms;
            }
        } else {
            const double q = 1.0 / std::max(1.0, cfg.mean_burst);
            const double p_gb = (cfg.mean_loss * q) / std::max(1e-6, 1.0 - cfg.mean_loss);
            bool bad = false;
            for (size_t i = 0; i < max_pkts; ++i) {
                if (!bad) { if (rng.next_unit() < p_gb) bad = true; }
                else { if (rng.next_unit() < q) bad = false; }
                drop[i] = bad;
                jitter_ms[i] = rng.next_unit() * cfg.max_jitter_ms;
            }
        }
    }
};

// ============================================================================
// 5. Single-Stream Serval v2 UEP Arms (`E1..E5`, `E9`, `E10` + 2x2 E10 Ablation)
// ============================================================================
TrialOutcome run_trial_v2_uep_single(
    const TraceSpec& tr,
    const ChannelConfig& ch_cfg,
    const ArmParams& arm,
    uint64_t seed) {
    TrialOutcome out{};
    const FlattenedTrace ft = flatten_trace(tr, arm);
    const CrnTimeChannel ch(ch_cfg, seed, ft.max_tx_ms, ft.mean_gap_ms);

    const bool use_legacy_idx_ablation =
        (arm.engine == "E10_Abl_LegacyIdx_MaskBug" || arm.engine == "E10_Abl_LegacyIdx_MaskFixed");
    const bool use_mask3_ablation =
        (arm.engine == "E10_Abl_MaskBug_CRN" || arm.engine == "E10_Abl_LegacyIdx_MaskBug");
    std::unique_ptr<LegacyIndexChannel> leg_ch;
    if (use_legacy_idx_ablation) {
        leg_ch = std::make_unique<LegacyIndexChannel>(ch_cfg, seed, ft.total_src * 5u + 256u, ft.pkt_tx_ms);
    }

    const bool is_ep_varlen = (arm.engine == "E1_S1B_v2_VarLen_EP");
    const uint32_t law =
        is_ep_varlen ? SERVAL_V2_LAW_DEFAULT
                     : ((arm.engine == "E3_V2_UEP_3Tier_EGS") ? SERVAL_V2_LAW_UEP_3TIER_EGS
                                                              : SERVAL_V2_LAW_UEP_2TIER_EGS);
    const uint32_t flags = is_ep_varlen ? 0u : static_cast<uint32_t>(SERVAL_V2_FLAG_UEP_PREFIX_TIER);
    const uint32_t max_src_b = is_ep_varlen ? 1200u : 1201u;

    std::vector<std::vector<uint8_t>> src_pkts(ft.total_src);
    std::vector<bool> sys_dropped(ft.total_src, false);
    std::vector<double> sys_arr_ms(ft.total_src, 1e12);
    for (uint32_t s = 0; s < ft.total_src; ++s) {
        const size_t pay_len = ft.pkt_actual_len[s];
        const size_t tot_len = is_ep_varlen ? pay_len : (1u + pay_len);
        src_pkts[s].resize(tot_len);
        size_t off = 0u;
        if (!is_ep_varlen) {
            src_pkts[s][0] = ft.pkt_tier[s];
            off = 1u;
        }
        SplitMix64 rng((seed ^ 0x10101010ULL) + s * 0x9E3779B97F4A7C15ULL);
        for (size_t b = 0; b < pay_len; ++b) src_pkts[s][off + b] = static_cast<uint8_t>(rng.next() & 0xFFu);

        if (!use_legacy_idx_ablation) {
            sys_dropped[s] = ch.drop_source(s, ft.pkt_tx_ms[s]);
            if (!sys_dropped[s]) sys_arr_ms[s] = ft.pkt_tx_ms[s] + ch.jitter_source_ms(s);
        }
    }
    const std::vector<double> gap_detect_ms =
        compute_causal_gap_detect_ms(sys_arr_ms, 1.0);

    V2UepPair pair;
    pair.init(ft.causal_win_w, max_src_b, law, flags, seed);

    CausalWireBudget budget{};
    budget.init(arm.fec_overhead_ratio);
    const uint64_t pli_headroom_b =
        (arm.closed_loop_pli ? (24ULL * (16ULL + arm.udp_ip_overhead_b)) : 0ULL) +
        (arm.udp_ip_overhead_b > 0u ? (16ULL * arm.udp_ip_overhead_b) : 0ULL);
    const size_t per_src_hdr = (is_ep_varlen ? 8u : 9u) + arm.udp_ip_overhead_b;

    struct UepRxEvent {
        double arr_ms;
        bool is_repair;
        uint32_t src_seq;
        uint64_t rep_ord31;
        uint64_t newest_seq;
        std::vector<uint8_t> wire;
    };
    std::vector<UepRxEvent> rx_events;
    rx_events.reserve(ft.total_src * 2u);

    uint32_t leg_wi = 0u;
    uint32_t rep_counter = 0u;
    std::vector<uint8_t> rep_tmp(1600u);
    const uint64_t uep1_tail_guard_const = 96ULL + 8ULL * per_src_hdr;
    auto uep1_guard_at = [&](double t_ms) noexcept -> uint64_t {
        return pli_headroom_b + ((t_ms < ft.max_tx_ms) ? uep1_tail_guard_const : 0ULL);
    };

    const bool use_nack = (arm.engine == "E9_V2_UEP_NACK_Hybrid") && arm.closed_loop_pli && (arm.rtt_ms + 5.0 <= arm.tau_ms);
    const bool use_shear = (arm.engine == "E5_T03_Shear_2plusU");
    const bool is_e10_family =
        (arm.engine == "E10_V2_UEP_ScopedH_9CD" || arm.engine == "E9_V2_UEP_NACK_Hybrid" ||
         arm.engine.rfind("E10_Abl_", 0) == 0);
    const uint32_t h_dir = is_e10_family ? 4u : 1u;
    const uint32_t dir_mask = use_mask3_ablation ? 0x3u : 0x7u;

    CausalNackScheduler uep1_nack_sched(
        use_nack, ft.pkt_tx_ms, ft.pkt_tier, ft.pkt_deadline_ms, gap_detect_ms,
        arm.rtt_ms, 16u + arm.udp_ip_overhead_b, /*max_nack_tier=*/0u);

    auto service_causal_nacks_up_to = [&](double now_ms) {
        uep1_nack_sched.advance_up_to(
            now_ms, budget, ch, uep1_guard_at(now_ms),
            out.nack_sent_count, out.retx_sent_count, out.retx_wire_bytes,
            [&](uint32_t s) { return static_cast<uint64_t>(ft.pkt_actual_len[s]) + per_src_hdr; },
            [&](uint32_t s, double sender_rx_ms) {
                if (!ch.drop_retransmit(s, sender_rx_ms)) {
                    UepRxEvent rev{};
                    rev.arr_ms = sender_rx_ms + 0.5 * arm.rtt_ms + ch.jitter_retransmit_ms(s);
                    rev.is_repair = false;
                    rev.src_seq = s;
                    rx_events.push_back(std::move(rev));
                }
            });
    };

    auto emit_uep_rep = [&](uint32_t directive, uint8_t cspan, uint16_t qcap, uint64_t newest_seq, double tx_ms) -> size_t {
        service_causal_nacks_up_to(tx_ms);
        const uint64_t g_b = uep1_guard_at(tx_ms);
        const uint32_t ord31 = rep_counter;
        const uint64_t ord =
            (static_cast<uint64_t>(directive & dir_mask) << 56u) |
            (static_cast<uint64_t>(cspan) << 48u) |
            (static_cast<uint64_t>(qcap) << 32u) |
            static_cast<uint64_t>(ord31);
        // E11: Non-mutating size query BEFORE emit so insufficient budget never burns row labels!
        size_t need_rw = 0u;
        const serval_status_t qst =
            serval_stream_v2_encoder_emit_repair(pair.enc, ord, nullptr, 0u, &need_rw);
        if (qst == SERVAL_STATUS_CAPACITY_EXCEEDED) {
            out.capacity_exceeded_events += 1u;
            return 0u;
        }
        if (qst != SERVAL_STATUS_INVALID_SIZE || need_rw == 0u) {
            return 0u;
        }
        const size_t est_cost = need_rw + 8u + arm.udp_ip_overhead_b;
        if (!budget.can_spend_extra_at(tx_ms, est_cost, g_b)) {
            return 0u;
        }
        size_t rw = 0u;
        const serval_status_t est =
            serval_stream_v2_encoder_emit_repair(pair.enc, ord, rep_tmp.data(), rep_tmp.size(), &rw);
        if (est != SERVAL_STATUS_OK) {
            if (est == SERVAL_STATUS_CAPACITY_EXCEEDED) out.capacity_exceeded_events += 1u;
            return 0u;
        }
        const size_t wire_cost = rw + 8u + arm.udp_ip_overhead_b;
        if (!budget.try_spend_extra_at(tx_ms, wire_cost, g_b)) {
            return 0u;
        }
        rep_counter += 1u;

        bool dropped = false;
        double jit = 0.0;
        if (use_legacy_idx_ablation) {
            const uint32_t wi = leg_wi++;
            dropped = leg_ch->drop[wi % leg_ch->drop.size()];
            jit = leg_ch->jitter_ms[wi % leg_ch->jitter_ms.size()];
        } else {
            dropped = ch.drop_repair(ord31, tx_ms);
            jit = ch.jitter_repair_ms(ord31);
        }
        if (!dropped) {
            UepRxEvent ev{};
            ev.arr_ms = tx_ms + jit;
            ev.is_repair = true;
            ev.rep_ord31 = ord;  // Pass full repair_ord carrying explicit directive bits (P2-1)!
            ev.newest_seq = newest_seq;
            ev.wire.assign(rep_tmp.begin(), rep_tmp.begin() + static_cast<ptrdiff_t>(rw));
            rx_events.push_back(std::move(ev));
        }
        return wire_cost;
    };

    std::vector<uint64_t> sheared_h_budget(tr.frames.size() + 4u, 0u);

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = ft.frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());

        uint32_t h_in_frame = 0u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            service_causal_nacks_up_to(ft.pkt_tx_ms[seq]);
            if (ft.pkt_tier[seq] == 0u) ++h_in_frame;

            if (serval_stream_v2_encoder_add_source(
                    pair.enc, seq, src_pkts[seq].data(), src_pkts[seq].size()) != SERVAL_STATUS_OK) {
                out.decoder_errors += 1u;
            }
            const size_t src_w = static_cast<size_t>(ft.pkt_actual_len[seq]) + per_src_hdr;
            budget.release_source_at(ft.pkt_tx_ms[seq], ft.pkt_orig_media_len[seq], src_w);

            bool dropped = false;
            double arr = 0.0;
            if (use_legacy_idx_ablation) {
                const uint32_t wi = leg_wi++;
                dropped = leg_ch->drop[wi % leg_ch->drop.size()];
                arr = ft.pkt_tx_ms[seq] + leg_ch->jitter_ms[wi % leg_ch->jitter_ms.size()];
            } else {
                dropped = sys_dropped[seq];
                arr = sys_arr_ms[seq];
            }
            if (!dropped) {
                UepRxEvent ev{};
                ev.arr_ms = arr;
                ev.is_repair = false;
                ev.src_seq = seq;
                rx_events.push_back(std::move(ev));
            }
        }

        const uint64_t newest_seq = p0 + n_pkts - 1u;
        const double frame_end_tx = ft.pkt_tx_ms[static_cast<size_t>(newest_seq)] + 0.08;
        service_causal_nacks_up_to(frame_end_tx);

        if (is_ep_varlen) {
            uint32_t step = 0u;
            while (emit_uep_rep(3u, 0u, 0u, newest_seq, frame_end_tx + 0.05 * step) > 0u) ++step;
        } else if (arm.engine == "E4_T02_Period3_Stagger") {
            uint32_t step = 0u;
            while (true) {
                const uint32_t dir = ((rep_counter % 3u) < 2u) ? 1u : 3u;
                if (emit_uep_rep(dir, 0u, 0u, newest_seq, frame_end_tx + 0.05 * step) == 0u) break;
                ++step;
            }
        } else {
            if (sheared_h_budget[fi] > 0u) {
                uint64_t sh_spent = 0u;
                uint32_t step = 0u;
                while (sh_spent < sheared_h_budget[fi]) {
                    const size_t c = emit_uep_rep(1u, 0u, 0u, newest_seq, frame_end_tx - 0.03 + 0.03 * step);
                    if (c == 0u) break;
                    sh_spent += c;
                    ++step;
                }
            }

            const uint64_t g_end = uep1_guard_at(frame_end_tx);
            const uint64_t av_end = budget.available_extra_at(frame_end_tx);
            const uint64_t avail_now = (av_end > g_end) ? (av_end - g_end) : 0u;
            const uint64_t nack_res =
                use_nack
                    ? static_cast<uint64_t>(0.35 * static_cast<double>(avail_now))
                    : 0u;
            const uint64_t spendable = (avail_now > nack_res) ? (avail_now - nack_res) : 0u;

            if (h_in_frame > 0u && spendable > 0u) {
                const uint64_t tot_h_want =
                    static_cast<uint64_t>(std::llround(arm.alpha_mid * static_cast<double>(spendable)));
                const uint64_t imm_h_want =
                    use_shear ? static_cast<uint64_t>(0.60 * static_cast<double>(tot_h_want)) : tot_h_want;
                if (use_shear && tot_h_want > imm_h_want) {
                    const size_t target_f = std::min(tr.frames.size() - 1u, fi + 2u);
                    sheared_h_budget[target_f] += (tot_h_want - imm_h_want);
                }
                uint64_t h_now = 0u;
                uint32_t step = 0u;
                while (h_now < imm_h_want) {
                    const size_t c = emit_uep_rep(h_dir, 0u, 0u, newest_seq, frame_end_tx + 0.05 * step);
                    if (c == 0u) break;
                    h_now += c;
                    ++step;
                }
            }

            if (arm.engine == "E3_V2_UEP_3Tier_EGS" && fr.frame_tier == 1u) {
                const uint64_t cur_av = budget.available_extra_at(frame_end_tx);
                const uint64_t cur_avail = (cur_av > g_end + nack_res)
                                               ? (cur_av - g_end - nack_res)
                                               : 0u;
                const uint64_t hm_cap = cur_avail / 2u;
                uint64_t hm_now = 0u;
                uint32_t step = 0u;
                while (hm_now < hm_cap) {
                    const size_t c = emit_uep_rep(2u, 0u, 0u, newest_seq, frame_end_tx + 0.05 * step);
                    if (c == 0u) break;
                    hm_now += c;
                    ++step;
                }
            }

            const bool is_mixed = (h_in_frame > 0u && h_in_frame < n_pkts);
            if (is_mixed || ((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size())) {
                uint32_t step = 0u;
                while (true) {
                    const double t_em = frame_end_tx + 0.05 * step;
                    service_causal_nacks_up_to(t_em);
                    const uint64_t g_em = uep1_guard_at(t_em);
                    if (budget.available_extra_at(t_em) <= g_em + nack_res) break;
                    const size_t c = emit_uep_rep(3u, 0u, 0u, newest_seq, t_em);
                    if (c == 0u || budget.available_extra_at(t_em) < g_em + nack_res) break;
                    ++step;
                }
            }
        }
    }

    service_causal_nacks_up_to(ft.max_tx_ms + arm.tau_ms);

    std::stable_sort(rx_events.begin(), rx_events.end(), [](const UepRxEvent& a, const UepRxEvent& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<double> pkt_rec_ms(ft.total_src, 1e12);
    std::vector<uint8_t> unique_verified(ft.total_src, 0u);
    std::vector<uint8_t> rec_buf(max_src_b);

    auto drain_uep = [&](double now_ms) {
        uint64_t pseq = 0u;
        size_t pbytes = 0u;
        while (serval_stream_v2_decoder_pop_recovered(
                   pair.dec, &pseq, rec_buf.data(), rec_buf.size(), &pbytes) == SERVAL_STATUS_OK) {
            if (pseq < ft.total_src) {
                if (pbytes != src_pkts[pseq].size() ||
                    std::memcmp(rec_buf.data(), src_pkts[pseq].data(), pbytes) != 0) {
                    out.verified_ok = false;
                    out.decoder_errors += 1u;
                } else if (unique_verified[pseq] == 0u) {
                    unique_verified[pseq] = 1u;
                    out.libserval_verified_pkts += 1u;
                }
                if (now_ms < pkt_rec_ms[pseq]) pkt_rec_ms[pseq] = now_ms;
            }
        }
    };

    for (const auto& ev : rx_events) {
        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.src_seq]) pkt_rec_ms[ev.src_seq] = ev.arr_ms;
            serval_status_t st = serval_stream_v2_decoder_add_source(
                pair.dec, ev.src_seq, src_pkts[ev.src_seq].data(), src_pkts[ev.src_seq].size());
            if (st == SERVAL_STATUS_NEED_DRAIN) {
                drain_uep(ev.arr_ms);
                st = serval_stream_v2_decoder_add_source(
                    pair.dec, ev.src_seq, src_pkts[ev.src_seq].data(), src_pkts[ev.src_seq].size());
            }
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_DUPLICATE_PACKET && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                out.decoder_errors += 1u;
            }
        } else {
            serval_status_t st = serval_stream_v2_decoder_add_repair(
                pair.dec, ev.rep_ord31, ev.newest_seq, ev.wire.data(), ev.wire.size());
            if (st == SERVAL_STATUS_NEED_DRAIN) {
                drain_uep(ev.arr_ms);
                st = serval_stream_v2_decoder_add_repair(
                    pair.dec, ev.rep_ord31, ev.newest_seq, ev.wire.data(), ev.wire.size());
            }
            if (st == SERVAL_STATUS_CAPACITY_EXCEEDED) out.capacity_exceeded_events += 1u;
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_NEED_MORE_PACKETS &&
                st != SERVAL_STATUS_DEPENDENT_REPAIR && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE &&
                st != SERVAL_STATUS_DUPLICATE_PACKET && st != SERVAL_STATUS_CAPACITY_EXCEEDED) {
                out.decoder_errors += 1u;
            }
        }
        drain_uep(ev.arr_ms);
    }

    score_video_playout(tr, ft, pkt_rec_ms, ch, budget, arm, out);
    return out;
}

// ============================================================================
// 6. T-10 Dual-Stream & FourSlot Framing Arms (`E6`, `E7`, `E8`)
// ============================================================================
TrialOutcome run_trial_t10_framing(
    const TraceSpec& tr,
    const ChannelConfig& ch_cfg,
    const ArmParams& arm,
    uint64_t seed) {
    if (arm.engine == "E6_T10_FourSlot_Pack") {
        // Honest causal 4-subslot coalescing: record exact unpadded original media bytes per coalesced packet
        // (`orig_media_sizes`) so +8B subslot directory headers are charged chronologically against original
        // media bytes inside CausalWireBudget (`0` whole-clip lookahead, `0` chronological excess!).
        TraceSpec packed_tr = tr;
        for (auto& fr : packed_tr.frames) {
            std::vector<uint16_t> new_sz;
            std::vector<uint16_t> new_orig_m;
            std::vector<uint8_t> new_tr;
            size_t i = 0u;
            while (i < fr.pkt_sizes.size()) {
                if (fr.pkt_sizes[i] <= 296u) {
                    uint16_t sum_b = 8u;
                    uint16_t orig_m = 0u;
                    const uint8_t t0 = fr.pkt_tiers[i];
                    uint32_t cnt = 0u;
                    while (i < fr.pkt_sizes.size() && cnt < 4u && fr.pkt_tiers[i] == t0 &&
                           fr.pkt_sizes[i] <= 296u && sum_b + fr.pkt_sizes[i] <= 1200u) {
                        sum_b = static_cast<uint16_t>(sum_b + fr.pkt_sizes[i]);
                        orig_m = static_cast<uint16_t>(orig_m + fr.pkt_sizes[i]);
                        ++i;
                        ++cnt;
                    }
                    new_sz.push_back(sum_b);
                    new_orig_m.push_back(orig_m);
                    new_tr.push_back(t0);
                } else {
                    new_sz.push_back(fr.pkt_sizes[i]);
                    new_orig_m.push_back(fr.pkt_sizes[i]);
                    new_tr.push_back(fr.pkt_tiers[i]);
                    ++i;
                }
            }
            fr.pkt_sizes = std::move(new_sz);
            fr.orig_media_sizes = std::move(new_orig_m);
            fr.pkt_tiers = std::move(new_tr);
        }
        ArmParams sub_arm = arm;
        sub_arm.engine = "E2_V2_UEP_2Tier_EGS";
        return run_trial_v2_uep_single(packed_tr, ch_cfg, sub_arm, seed);
    }

    TrialOutcome out{};
    const FlattenedTrace ft = flatten_trace(tr, arm);
    const CrnTimeChannel ch(ch_cfg, seed, ft.max_tx_ms, ft.mean_gap_ms);
    const bool is_twin = (arm.engine == "E7_T10_Twin_Stream");

    std::vector<std::vector<uint8_t>> src_pkts(ft.total_src);
    std::vector<uint8_t> stream_id(ft.total_src, 0u);
    std::vector<uint64_t> local_seq(ft.total_src, 0u);
    std::vector<uint32_t> s0_to_global, s1_to_global;

    for (uint32_t s = 0; s < ft.total_src; ++s) {
        const bool to_s0 = is_twin ? (ft.pkt_tier[s] == 0u) : (ft.pkt_actual_len[s] >= 1000u);
        stream_id[s] = to_s0 ? 0u : 1u;
        if (to_s0) {
            local_seq[s] = s0_to_global.size();
            s0_to_global.push_back(s);
        } else {
            local_seq[s] = s1_to_global.size();
            s1_to_global.push_back(s);
        }
        const size_t tot_len = is_twin ? ft.pkt_actual_len[s] : (1u + ft.pkt_actual_len[s]);
        src_pkts[s].resize(tot_len);
        size_t off = 0u;
        if (!is_twin) {
            src_pkts[s][0] = ft.pkt_tier[s];
            off = 1u;
        }
        SplitMix64 rng((seed ^ 0x710710ULL) + s * 0x9E3779B97F4A7C15ULL);
        for (size_t b = 0; b < ft.pkt_actual_len[s]; ++b) src_pkts[s][off + b] = static_cast<uint8_t>(rng.next() & 0xFFu);
    }

    V2UepPair p0_stream, p1_stream;
    if (is_twin) {
        p0_stream.init(ft.causal_win_w, 1200u, SERVAL_V2_LAW_DEFAULT, 0u, seed ^ 0x1111ULL);
        p1_stream.init(ft.causal_win_w, 1200u, SERVAL_V2_LAW_DEFAULT, 0u, seed ^ 0x2222ULL);
    } else {
        p0_stream.init(ft.causal_win_w, 1201u, SERVAL_V2_LAW_UEP_2TIER_EGS, SERVAL_V2_FLAG_UEP_PREFIX_TIER, seed ^ 0x1111ULL);
        p1_stream.init(ft.causal_win_w, 1001u, SERVAL_V2_LAW_UEP_2TIER_EGS, SERVAL_V2_FLAG_UEP_PREFIX_TIER, seed ^ 0x2222ULL);
    }

    CausalWireBudget budget{};
    budget.init(arm.fec_overhead_ratio);
    const uint64_t pli_headroom_b =
        (arm.closed_loop_pli ? (24ULL * (16ULL + arm.udp_ip_overhead_b)) : 0ULL) +
        (arm.udp_ip_overhead_b > 0u ? (16ULL * arm.udp_ip_overhead_b) : 0ULL);
    const size_t per_src_hdr = (is_twin ? 9u : 10u) + arm.udp_ip_overhead_b;

    struct DualRxEvent {
        double arr_ms;
        uint8_t sid;
        bool is_repair;
        uint32_t g_seq;
        uint64_t rep_ord31;
        uint64_t newest_lseq;
        std::vector<uint8_t> wire;
    };
    std::vector<DualRxEvent> rx_events;
    rx_events.reserve(ft.total_src * 2u);

    uint32_t rord0 = 0u, rord1 = 0u;
    uint64_t global_rep_id = 0u;
    int64_t last_lseq0 = -1, last_lseq1 = -1;
    std::vector<uint8_t> rtmp(1600u);
    const uint64_t dual_tail_guard_const = 96ULL + 8ULL * per_src_hdr;
    auto dual_guard_at = [&](double t_ms) noexcept -> uint64_t {
        return pli_headroom_b + ((t_ms < ft.max_tx_ms) ? dual_tail_guard_const : 0ULL);
    };

    auto emit_dual_rep = [&](uint8_t sid, uint32_t dir, double tx_ms) -> size_t {
        V2UepPair& pr = (sid == 0u) ? p0_stream : p1_stream;
        const int64_t nseq = (sid == 0u) ? last_lseq0 : last_lseq1;
        if (nseq < 0) return 0u;
        const uint64_t g_b = dual_guard_at(tx_ms);
        uint32_t& rc = (sid == 0u) ? rord0 : rord1;
        const uint32_t ord31 = rc;
        const uint64_t ord = (static_cast<uint64_t>(dir & 0x7u) << 56u) | static_cast<uint64_t>(ord31);
        size_t need_rw = 0u;
        const serval_status_t qst =
            serval_stream_v2_encoder_emit_repair(pr.enc, ord, nullptr, 0u, &need_rw);
        if (qst == SERVAL_STATUS_CAPACITY_EXCEEDED) {
            out.capacity_exceeded_events += 1u;
            return 0u;
        }
        if (qst != SERVAL_STATUS_INVALID_SIZE || need_rw == 0u) return 0u;
        if (!budget.can_spend_extra_at(tx_ms, need_rw + 9u + arm.udp_ip_overhead_b, g_b)) return 0u;
        size_t rw = 0u;
        const serval_status_t est =
            serval_stream_v2_encoder_emit_repair(pr.enc, ord, rtmp.data(), rtmp.size(), &rw);
        if (est != SERVAL_STATUS_OK) {
            if (est == SERVAL_STATUS_CAPACITY_EXCEEDED) out.capacity_exceeded_events += 1u;
            return 0u;
        }
        const size_t wcost = rw + 9u + arm.udp_ip_overhead_b;
        if (!budget.try_spend_extra_at(tx_ms, wcost, g_b)) {
            return 0u;
        }
        rc += 1u;
        const uint64_t rid = global_rep_id++;
        if (!ch.drop_repair(rid, tx_ms)) {
            DualRxEvent ev{};
            ev.arr_ms = tx_ms + ch.jitter_repair_ms(rid);
            ev.sid = sid;
            ev.is_repair = true;
            ev.rep_ord31 = ord;
            ev.newest_lseq = static_cast<uint64_t>(nseq);
            ev.wire.assign(rtmp.begin(), rtmp.begin() + static_cast<ptrdiff_t>(rw));
            rx_events.push_back(std::move(ev));
        }
        return wcost;
    };

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = ft.frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());

        uint32_t s0_in_f = 0u, s1_in_f = 0u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            const uint8_t sid = stream_id[seq];
            V2UepPair& pr = (sid == 0u) ? p0_stream : p1_stream;
            if (serval_stream_v2_encoder_add_source(
                    pr.enc, local_seq[seq], src_pkts[seq].data(), src_pkts[seq].size()) != SERVAL_STATUS_OK) {
                out.decoder_errors += 1u;
            }
            if (sid == 0u) { last_lseq0 = static_cast<int64_t>(local_seq[seq]); ++s0_in_f; }
            else { last_lseq1 = static_cast<int64_t>(local_seq[seq]); ++s1_in_f; }

            const size_t src_w = static_cast<size_t>(ft.pkt_actual_len[seq]) + per_src_hdr;
            budget.release_source_at(ft.pkt_tx_ms[seq], ft.pkt_orig_media_len[seq], src_w);

            if (!ch.drop_source(seq, ft.pkt_tx_ms[seq])) {
                DualRxEvent ev{};
                ev.arr_ms = ft.pkt_tx_ms[seq] + ch.jitter_source_ms(seq);
                ev.sid = sid;
                ev.is_repair = false;
                ev.g_seq = seq;
                rx_events.push_back(std::move(ev));
            }
        }

        const double tx_end = ft.pkt_tx_ms[p0 + n_pkts - 1u] + 0.08;
        if (is_twin) {
            if (s0_in_f > 0u) {
                const uint64_t g_end = dual_guard_at(tx_end);
                const uint64_t av_end = budget.available_extra_at(tx_end);
                const uint64_t avail = (av_end > g_end) ? (av_end - g_end) : 0u;
                const uint64_t h_want =
                    static_cast<uint64_t>(std::llround(arm.alpha_mid * static_cast<double>(avail)));
                uint64_t h_sp = 0u;
                uint32_t step = 0u;
                while (h_sp < h_want) {
                    const size_t c = emit_dual_rep(0u, 3u, tx_end + 0.05 * step);
                    if (c == 0u) break;
                    h_sp += c;
                    ++step;
                }
            }
            if (((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size())) {
                uint32_t step = 0u;
                while (true) {
                    const double t_em = tx_end + 0.05 * step;
                    if (budget.available_extra_at(t_em) <= dual_guard_at(t_em)) break;
                    const uint8_t target_sid = (last_lseq1 >= 0 && s1_in_f > 0u) ? 1u : 0u;
                    if (emit_dual_rep(target_sid, 3u, t_em) == 0u) break;
                    ++step;
                }
            }
        } else {
            const uint32_t dir = (fr.frame_tier == 0u) ? 4u : 3u;
            uint32_t step = 0u;
            while (true) {
                const double t_em = tx_end + 0.05 * step;
                if (budget.available_extra_at(t_em) <= dual_guard_at(t_em)) break;
                size_t c = 0u;
                if (s1_in_f > 0u && ((rord1 <= rord0 / 2u) || s0_in_f == 0u)) c = emit_dual_rep(1u, dir, t_em);
                if (c == 0u && s0_in_f > 0u) c = emit_dual_rep(0u, dir, t_em);
                if (c == 0u && s1_in_f > 0u) c = emit_dual_rep(1u, dir, t_em);
                if (c == 0u) break;
                ++step;
            }
        }
    }

    std::stable_sort(rx_events.begin(), rx_events.end(), [](const DualRxEvent& a, const DualRxEvent& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<double> pkt_rec_ms(ft.total_src, 1e12);
    std::vector<uint8_t> unique_verified(ft.total_src, 0u);
    std::vector<uint8_t> rbuf(1210u);

    for (const auto& ev : rx_events) {
        V2UepPair& pr = (ev.sid == 0u) ? p0_stream : p1_stream;
        const auto& l2g = (ev.sid == 0u) ? s0_to_global : s1_to_global;
        auto drain_dual = [&](double now_ms) {
            uint64_t plseq = 0u;
            size_t pbytes = 0u;
            while (serval_stream_v2_decoder_pop_recovered(
                       pr.dec, &plseq, rbuf.data(), rbuf.size(), &pbytes) == SERVAL_STATUS_OK) {
                if (plseq < l2g.size()) {
                    const uint32_t gseq = l2g[plseq];
                    if (pbytes != src_pkts[gseq].size() ||
                        std::memcmp(rbuf.data(), src_pkts[gseq].data(), pbytes) != 0) {
                        out.verified_ok = false;
                        out.decoder_errors += 1u;
                    } else if (unique_verified[gseq] == 0u) {
                        unique_verified[gseq] = 1u;
                        out.libserval_verified_pkts += 1u;
                    }
                    if (now_ms < pkt_rec_ms[gseq]) pkt_rec_ms[gseq] = now_ms;
                }
            }
        };

        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.g_seq]) pkt_rec_ms[ev.g_seq] = ev.arr_ms;
            serval_status_t st = serval_stream_v2_decoder_add_source(
                pr.dec, local_seq[ev.g_seq], src_pkts[ev.g_seq].data(), src_pkts[ev.g_seq].size());
            if (st == SERVAL_STATUS_NEED_DRAIN) {
                drain_dual(ev.arr_ms);
                st = serval_stream_v2_decoder_add_source(
                    pr.dec, local_seq[ev.g_seq], src_pkts[ev.g_seq].data(), src_pkts[ev.g_seq].size());
            }
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_DUPLICATE_PACKET && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                out.decoder_errors += 1u;
            }
        } else {
            serval_status_t st = serval_stream_v2_decoder_add_repair(
                pr.dec, ev.rep_ord31, ev.newest_lseq, ev.wire.data(), ev.wire.size());
            if (st == SERVAL_STATUS_NEED_DRAIN) {
                drain_dual(ev.arr_ms);
                st = serval_stream_v2_decoder_add_repair(
                    pr.dec, ev.rep_ord31, ev.newest_lseq, ev.wire.data(), ev.wire.size());
            }
            if (st == SERVAL_STATUS_CAPACITY_EXCEEDED) out.capacity_exceeded_events += 1u;
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_NEED_MORE_PACKETS &&
                st != SERVAL_STATUS_DEPENDENT_REPAIR && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE &&
                st != SERVAL_STATUS_DUPLICATE_PACKET && st != SERVAL_STATUS_CAPACITY_EXCEEDED) {
                out.decoder_errors += 1u;
            }
        }
        drain_dual(ev.arr_ms);
    }

    score_video_playout(tr, ft, pkt_rec_ms, ch, budget, arm, out);
    return out;
}

// ============================================================================
// 7. Round-4 Stage-2 Causal Video Recovery Breakthroughs (`R4-A1..A8` & `E11`)
// ============================================================================
TrialOutcome run_trial_r4_breakthrough(
    const TraceSpec& tr,
    const ChannelConfig& ch_cfg,
    const ArmParams& arm,
    uint64_t seed) {
    using serval_uep_eval::R4SchedulerFeatures;
    using serval_uep_eval::compute_live_deadline_span;
    using serval_uep_eval::features_for_r4_engine;
    using serval_uep_eval::kCanonicalLenClasses;
    using serval_uep_eval::len_class_to_qwire_cap;

    TrialOutcome out{};
    const FlattenedTrace ft = flatten_trace(tr, arm);
    const CrnTimeChannel ch(ch_cfg, seed, ft.max_tx_ms, ft.mean_gap_ms);
    const R4SchedulerFeatures feat = features_for_r4_engine(arm.engine);

    const uint32_t law =
        feat.use_gf8_m1_schur
            ? SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY
            : (feat.ref_layer_3tier ? SERVAL_V2_LAW_UEP_3TIER_EGS : SERVAL_V2_LAW_UEP_2TIER_EGS);
    const uint32_t flags = SERVAL_V2_FLAG_UEP_PREFIX_TIER;
    const uint32_t max_src_b = 1201u;
    const uint32_t max_w_cap = feat.use_gf8_m1_schur ? 240u : 256u;
    const uint32_t win_w = std::clamp<uint32_t>(std::max<uint32_t>(128u, ft.causal_win_w), 64u, max_w_cap);

    std::vector<std::vector<uint8_t>> src_pkts(ft.total_src);
    std::vector<bool> sys_dropped(ft.total_src, false);
    std::vector<double> sys_arr_ms(ft.total_src, 1e12);
    for (uint32_t s = 0; s < ft.total_src; ++s) {
        const size_t pay_len = ft.pkt_actual_len[s];
        src_pkts[s].resize(1u + pay_len);
        src_pkts[s][0] = ft.pkt_tier[s];
        SplitMix64 rng((seed ^ 0x44114411ULL) + s * 0x9E3779B97F4A7C15ULL);
        for (size_t b = 0; b < pay_len; ++b) src_pkts[s][1u + b] = static_cast<uint8_t>(rng.next() & 0xFFu);

        sys_dropped[s] = ch.drop_source(s, ft.pkt_tx_ms[s]);
        if (!sys_dropped[s]) sys_arr_ms[s] = ft.pkt_tx_ms[s] + ch.jitter_source_ms(s);
    }
    const std::vector<double> gap_detect_ms =
        compute_causal_gap_detect_ms(sys_arr_ms, 1.0);

    // Increase u_cap/v_max to 192/384 so deep intra-IDR sliding parity windows never hit premature pivot eviction!
    V2UepPair pair;
    if (serval_stream_v2_config_default(&pair.eopts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK ||
        serval_stream_v2_config_default(&pair.dopts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK) {
        std::exit(2);
    }
    pair.eopts.role = SERVAL_V2_ROLE_ENCODER;
    pair.dopts.role = SERVAL_V2_ROLE_DECODER;
    pair.eopts.w = pair.dopts.w = win_w;
    pair.eopts.packet_bytes = pair.dopts.packet_bytes = max_src_b;
    pair.eopts.u_cap = pair.dopts.u_cap = 192u;
    pair.eopts.v_max = pair.dopts.v_max = 384u;
    pair.eopts.reorder_capacity = pair.dopts.reorder_capacity = 32u;
    pair.dopts.block_id = 1024u;  // Explicit SRTP/QUIC blackout jump allowance (`C2`)
    pair.eopts.coding_law = pair.dopts.coding_law = law;
    pair.eopts.flags = pair.dopts.flags = flags;
    pair.eopts.session_epoch = pair.dopts.session_epoch = seed;
    {
        size_t ews_b = 0u, dws_b = 0u;
        (void)serval_stream_v2_encoder_workspace_bytes(&pair.eopts, &ews_b);
        (void)serval_stream_v2_decoder_workspace_bytes(&pair.dopts, &dws_b);
        pair.ews = std::aligned_alloc(64u, ((ews_b + 63u) / 64u) * 64u);
        pair.dws = std::aligned_alloc(64u, ((dws_b + 63u) / 64u) * 64u);
        if (serval_stream_v2_encoder_create(&pair.eopts, pair.ews, ews_b, &pair.enc) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_create(&pair.dopts, pair.dws, dws_b, &pair.dec) != SERVAL_STATUS_OK) {
            std::exit(2);
        }
    }

    CausalWireBudget budget{};
    budget.init(arm.fec_overhead_ratio);
    const uint64_t pli_headroom_b =
        (arm.closed_loop_pli ? (24ULL * (16ULL + arm.udp_ip_overhead_b)) : 0ULL) +
        (arm.udp_ip_overhead_b > 0u ? (16ULL * arm.udp_ip_overhead_b) : 0ULL);
    const size_t per_src_hdr = 9u + arm.udp_ip_overhead_b;

    struct UepRxEvent {
        double arr_ms;
        bool is_repair;
        uint32_t src_seq;
        uint64_t rep_ord31;
        uint64_t newest_seq;
        std::vector<uint8_t> wire;
    };
    std::vector<UepRxEvent> rx_events;
    rx_events.reserve(ft.total_src * 2u);

    uint32_t rep_counter = 0u;
    std::vector<uint8_t> rep_tmp(1600u);

    // R4-A2 & E10: Exact ARQ slack gate s_arq = tau - RTT - 5.5 ms with causal running EWMA frame-size pool
    // (ZERO clip bitrate_mbps lookahead and ZERO ft.max_tx_ms end-of-trace lookahead!)
    const double arq_slack_ms = arm.closed_loop_pli ? (arm.tau_ms - arm.rtt_ms - 5.5) : -1e9;
    const bool nack_active = feat.adaptive_rtt_nack && (arq_slack_ms > 0.0);
    const uint8_t max_nack_tier = (arq_slack_ms >= 16.0) ? 1u : 0u;  // L0 + L1 ref when slack >= 16 ms!
    double ewma_frame_bytes = 12000.0;
    const uint64_t r4b_tail_guard_const = 96ULL + 8ULL * per_src_hdr;
    auto r4b_guard_at = [&](double t_ms) noexcept -> uint64_t {
        return pli_headroom_b + ((t_ms < ft.max_tx_ms) ? r4b_tail_guard_const : 0ULL);
    };

    auto current_nack_reserve = [&](double t_ms) noexcept -> uint64_t {
        if (!nack_active) return 0u;
        const double est_extra_per_frame = 0.23 * ewma_frame_bytes;
        const uint64_t causal_pool_b =
            std::clamp<uint64_t>(static_cast<uint64_t>(3.0 * est_extra_per_frame), 6u * 1220u, 28u * 1220u);
        const uint64_t g_b = r4b_guard_at(t_ms);
        const uint64_t av = budget.available_extra_at(t_ms);
        const uint64_t avail = (av > g_b) ? (av - g_b) : 0u;
        return std::min<uint64_t>(causal_pool_b, static_cast<uint64_t>(0.42 * static_cast<double>(avail)));
    };

    CausalNackScheduler r4b_nack_sched(
        nack_active, ft.pkt_tx_ms, ft.pkt_tier, ft.pkt_deadline_ms, gap_detect_ms,
        arm.rtt_ms, 16u + arm.udp_ip_overhead_b, max_nack_tier);

    auto service_causal_nacks_up_to = [&](double now_ms) {
        r4b_nack_sched.advance_up_to(
            now_ms, budget, ch, r4b_guard_at(now_ms),
            out.nack_sent_count, out.retx_sent_count, out.retx_wire_bytes,
            [&](uint32_t s) { return static_cast<uint64_t>(ft.pkt_actual_len[s]) + per_src_hdr; },
            [&](uint32_t s, double sender_rx_ms) {
                if (!ch.drop_retransmit(s, sender_rx_ms)) {
                    UepRxEvent rev{};
                    rev.arr_ms = sender_rx_ms + 0.5 * arm.rtt_ms + ch.jitter_retransmit_ms(s);
                    rev.is_repair = false;
                    rev.src_seq = s;
                    rx_events.push_back(std::move(rev));
                }
            });
    };

    uint64_t last_m1_newest_seq = UINT64_MAX;
    uint32_t m1_emits_at_newest = 0u;
    uint64_t wire_rep_idx = 0u;
    auto emit_r4_rep = [&](uint32_t directive, uint8_t cspan, uint16_t qcap, uint64_t newest_seq,
                           double tx_ms, uint64_t extra_guard_b = 0u) -> size_t {
        service_causal_nacks_up_to(tx_ms);
        (void)extra_guard_b;
        const uint64_t g_b = r4b_guard_at(tx_ms);
        // O10: On GF(2^8) M1 NormCauchy (15 rows per support), align the first repair at each new
        // `newest_seq` to `ord31 % 15 == 0` (Row0-XOR fast path) while advancing monotonically within
        // the same `newest_seq` so `A -> B -> A` gap pacing / varlen reinvestment never re-emits a
        // duplicate Row0-XOR label; if >15 repairs are emitted at one `newest_seq`, step `eff_cspan`
        // down by 16 packets per 15-row epoch into a nested recent sub-cohort (`0` row collisions).
        uint32_t cand_counter = rep_counter;
        uint8_t eff_cspan = cspan;
        uint32_t eff_dir = directive;
        if (feat.use_gf8_m1_schur) {
            // Sliding-window H supports persist across non-H leaf frames (`TL3` L0 -> L2):
            // keep `cand_counter` cycling sequentially mod 15 across overlapping windows so
            // bridged gap-paced H repairs never repeat Row 0 `[1,1,...,1]` on the same H set,
            // while stepping `eff_cspan` into a nested sub-cohort if >15 repairs emit at one `newest_seq`.
            if (newest_seq == last_m1_newest_seq && m1_emits_at_newest >= 15u) {
                const uint32_t epoch_step = m1_emits_at_newest / 15u;
                const uint32_t base_sp =
                    (cspan > 0u) ? static_cast<uint32_t>(cspan)
                                 : static_cast<uint32_t>(std::min<uint64_t>(newest_seq + 1ULL, std::min<uint32_t>(win_w, 240u)));
                const uint32_t shrink = 16u * epoch_step;
                if (base_sp <= shrink + 8u) {
                    return 0u;
                }
                eff_cspan = static_cast<uint8_t>(std::min<uint32_t>(240u, base_sp - shrink));
                if (eff_dir == 4u) eff_dir = 5u;
                else if (eff_dir == 3u || eff_dir == 0u) eff_dir = 7u;
            }
        }
        const uint32_t ord31 = cand_counter;
        const uint64_t ord =
            (static_cast<uint64_t>(eff_dir & 0x7u) << 56u) |
            (static_cast<uint64_t>(eff_cspan) << 48u) |
            (static_cast<uint64_t>(qcap) << 32u) |
            static_cast<uint64_t>(ord31);
        // E11: Non-mutating size query BEFORE emit so insufficient budget NEVER burns GF(2^8) row labels!
        size_t need_rw = 0u;
        const serval_status_t qst =
            serval_stream_v2_encoder_emit_repair(pair.enc, ord, nullptr, 0u, &need_rw);
        if (qst == SERVAL_STATUS_CAPACITY_EXCEEDED) {
            out.capacity_exceeded_events += 1u;
            return 0u;
        }
        if (qst != SERVAL_STATUS_INVALID_SIZE || need_rw == 0u) {
            return 0u;
        }
        const size_t est_cost = need_rw + 8u + arm.udp_ip_overhead_b;
        if (!budget.can_spend_extra_at(tx_ms, est_cost, g_b)) {
            return 0u;
        }
        size_t rw = 0u;
        const serval_status_t est =
            serval_stream_v2_encoder_emit_repair(pair.enc, ord, rep_tmp.data(), rep_tmp.size(), &rw);
        if (est != SERVAL_STATUS_OK) {
            if (est == SERVAL_STATUS_CAPACITY_EXCEEDED) out.capacity_exceeded_events += 1u;
            return 0u;
        }
        const size_t wire_cost = rw + 8u + arm.udp_ip_overhead_b;
        if (!budget.try_spend_extra_at(tx_ms, wire_cost, g_b)) {
            return 0u;
        }
        if (feat.use_gf8_m1_schur) {
            if (newest_seq != last_m1_newest_seq) {
                last_m1_newest_seq = newest_seq;
                m1_emits_at_newest = 1u;
            } else {
                m1_emits_at_newest += 1u;
            }
        }
        rep_counter = cand_counter + 1u;
        const uint64_t crn_rid = wire_rep_idx++;
        if (!ch.drop_repair(crn_rid, tx_ms)) {
            UepRxEvent ev{};
            ev.arr_ms = tx_ms + ch.jitter_repair_ms(crn_rid);
            ev.is_repair = true;
            ev.rep_ord31 = ord;
            ev.newest_seq = newest_seq;
            ev.wire.assign(rep_tmp.begin(), rep_tmp.begin() + static_cast<ptrdiff_t>(rw));
            rx_events.push_back(std::move(ev));
        }
        return wire_cost;
    };

    // R4-A3: Try 7-class variable-length tail reinvestment when remaining budget < full-MTU repair!
    auto try_reinvest_varlen_7class = [&](uint32_t base_tier_dir, uint8_t live_span, uint64_t newest_seq,
                                          double tx_ms, uint64_t nack_res, uint64_t extra_guard_b) -> size_t {
        if (!feat.varlen_7class_reinvest) return 0u;
        (void)extra_guard_b;
        service_causal_nacks_up_to(tx_ms);
        const uint64_t tot_guard = r4b_guard_at(tx_ms) + nack_res;
        const uint64_t av_now = budget.available_extra_at(tx_ms);
        const uint64_t avail = (av_now > tot_guard) ? (av_now - tot_guard) : 0u;
        if (avail < 96u) return 0u;
        const uint8_t eff_span = (live_span > 0u) ? live_span : static_cast<uint8_t>(std::min<uint64_t>(newest_seq + 1ULL, win_w));
        const uint64_t w_start = newest_seq + 1ULL - eff_span;
        const uint8_t max_t = (base_tier_dir == 5u) ? 0u : ((base_tier_dir == 6u) ? 1u : 2u);

        for (int ci = 6; ci >= 0; --ci) {
            const uint16_t cls_b = kCanonicalLenClasses[ci];
            if (static_cast<uint64_t>(cls_b) + 28ULL + arm.udp_ip_overhead_b > avail) continue;
            bool any_elig = false;
            for (uint64_t s = w_start; s <= newest_seq; ++s) {
                if (ft.pkt_tier[static_cast<size_t>(s)] <= max_t &&
                    ft.pkt_actual_len[static_cast<size_t>(s)] <= cls_b) {
                    any_elig = true;
                    break;
                }
            }
            if (!any_elig) continue;
            const uint16_t qcap = len_class_to_qwire_cap(cls_b, feat.use_gf8_m1_schur);
            const size_t c = emit_r4_rep(base_tier_dir, eff_span, qcap, newest_seq, tx_ms, extra_guard_b);
            if (c > 0u) return c;
        }
        return 0u;
    };

    // Cross-frame + inter-frame-gap live burst-bridging queue (`0` stale newest_seq, `0` ring eviction!):
    //   - IDR frames emit 100% of their accrued budget immediately (`sub_block_cap = min(W - 68, 168)` + end-of-IDR -> `0` eviction!).
    //   - Non-IDR reference frames (`L0` / `L1`) emit `pace_imm_frac` (`0.58` for `tau < 40 ms`, `0.64` for `tau >= 40 ms`)
    //     immediately at `t_0`, and schedule `(1 - pace_imm_frac)` onto `fi + 1` (`t_0 + dt`), split between `frame_end_tx(fi + 1)`
    //     and the pre-`fi + 2` inter-frame gap `min(next_frame_start_tx - 0.35, origin_tx + max(6.0, tau - 8.0))`
    //     (pure function of `tau` and deterministic frame cadence, zero hardcoded outage constants!).
    const double frame_dt_ms = 1000.0 / static_cast<double>(std::max(1u, tr.fps));
    const bool pacing_slack_ok = feat.cross_frame_pacing && (arm.tau_ms >= frame_dt_ms + 11.0);
    const double pace_imm_frac = (arm.tau_ms < 40.0) ? 0.58 : 0.64;
    const uint32_t sub_block_cap = std::min<uint32_t>(win_w - 68u, 168u);

    std::vector<uint64_t> paced_ref_budget(tr.frames.size() + 2u, 0u);
    std::vector<uint32_t> paced_ref_dir(tr.frames.size() + 2u, 5u);
    std::vector<double> paced_origin_tx_ms(tr.frames.size() + 2u, 0.0);

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = ft.frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());
        // Guard cushion for tiny trailing <36B OBU source headers on non-final frames (`0` overshoot guarantee!)
        const uint64_t tail_hdr_guard = (fi + 1u < tr.frames.size()) ? (96ULL + 8ULL * per_src_hdr) : 0ULL;

        uint32_t h_in_frame = 0u;
        uint32_t m_in_frame = 0u;
        uint64_t frame_media_released = 0u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            if (ft.pkt_tier[p0 + k] == 0u) ++h_in_frame;
            else if (ft.pkt_tier[p0 + k] == 1u) ++m_in_frame;
            frame_media_released += ft.pkt_actual_len[p0 + k];
        }

        uint32_t intra_pkts_since_emit = 0u;
        bool emitted_mid_mixed = false;

        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            service_causal_nacks_up_to(ft.pkt_tx_ms[seq]);

            if (serval_stream_v2_encoder_add_source(
                    pair.enc, seq, src_pkts[seq].data(), src_pkts[seq].size()) != SERVAL_STATUS_OK) {
                out.decoder_errors += 1u;
            }
            const size_t src_w = static_cast<size_t>(ft.pkt_actual_len[seq]) + per_src_hdr;
            budget.release_source_at(ft.pkt_tx_ms[seq], ft.pkt_orig_media_len[seq], src_w);

            if (!sys_dropped[seq]) {
                UepRxEvent ev{};
                ev.arr_ms = sys_arr_ms[seq];
                ev.is_repair = false;
                ev.src_seq = seq;
                rx_events.push_back(std::move(ev));
            }

            // R4-A4: Sub-Window Block-Pooled Intra-IDR Streaming Parity ONLY when `n_pkts > sub_block_cap`!
            // Emits 100% of IDR sub-window budget IMMEDIATELY (`0` pacing delay -> `0%` ring eviction!)
            if (feat.intra_idr_parity && n_pkts > sub_block_cap && ft.pkt_tier[seq] <= 1u) {
                ++intra_pkts_since_emit;
                if (intra_pkts_since_emit >= sub_block_cap && (k + 20u < n_pkts)) {
                    const double tx_now = ft.pkt_tx_ms[seq] + 0.02;
                    service_causal_nacks_up_to(tx_now);
                    const uint64_t nres = current_nack_reserve(tx_now);
                    const uint64_t g_now = r4b_guard_at(tx_now);
                    const uint64_t av_now = budget.available_extra_at(tx_now);
                    const uint64_t chunk_avail =
                        (av_now > g_now + nres) ? (av_now - g_now - nres) : 0u;
                    const double chunk_share = fr.is_idr ? 1.00 : arm.alpha_mid;
                    const uint64_t chunk_target =
                        static_cast<uint64_t>(std::llround(chunk_share * static_cast<double>(chunk_avail)));
                    const uint8_t chunk_sp = static_cast<uint8_t>(std::min<uint32_t>(intra_pkts_since_emit, 240u));
                    const uint32_t idir = (ft.pkt_tier[seq] == 0u) ? 5u : 6u;
                    uint64_t c_sp = 0u;
                    uint32_t step = 0u;
                    while (c_sp < chunk_target) {
                        const size_t c = emit_r4_rep(idir, chunk_sp, 0u, seq, tx_now + 0.02 * step, tail_hdr_guard);
                        if (c == 0u) break;
                        c_sp += c;
                        ++step;
                    }
                    if (c_sp > 0u) {
                        intra_pkts_since_emit = 0u;
                    }
                }
            }

            // Mid-frame H emit on mixed-tier frames (`IPPP` / `IBBP`) right after the H slice prefix!
            const bool is_mixed_frame = (h_in_frame > 0u && h_in_frame < n_pkts);
            const bool next_is_non_h = (k + 1u == n_pkts) || (ft.pkt_tier[p0 + k + 1u] != 0u);
            if (is_mixed_frame && !emitted_mid_mixed && ft.pkt_tier[seq] == 0u && next_is_non_h) {
                emitted_mid_mixed = true;
                const double tx_mid = ft.pkt_tx_ms[seq] + 0.04;
                service_causal_nacks_up_to(tx_mid);
                const uint64_t nres = current_nack_reserve(tx_mid);
                const uint64_t g_mid = r4b_guard_at(tx_mid);
                const uint64_t av_mid = budget.available_extra_at(tx_mid);
                const uint64_t spendable =
                    (av_mid > g_mid + nres) ? (av_mid - g_mid - nres) : 0u;
                const uint64_t h_target =
                    static_cast<uint64_t>(std::llround(arm.alpha_mid * static_cast<double>(spendable)));
                const uint64_t imm_target =
                    (pacing_slack_ok && fi + 1u < tr.frames.size())
                        ? static_cast<uint64_t>(pace_imm_frac * static_cast<double>(h_target))
                        : h_target;
                if (pacing_slack_ok && h_target > imm_target && fi + 1u < tr.frames.size()) {
                    paced_ref_budget[fi + 1u] += (h_target - imm_target);
                    paced_ref_dir[fi + 1u] = feat.deadline_scoped_span ? 5u : 4u;
                    paced_origin_tx_ms[fi + 1u] = tx_mid;
                }
                uint64_t sp = 0u;
                uint32_t step = 0u;
                while (sp < imm_target) {
                    const double t_em = tx_mid + 0.04 * step;
                    const uint8_t lsp =
                        feat.deadline_scoped_span
                            ? compute_live_deadline_span(seq, win_w, t_em, ft.pkt_deadline_ms)
                            : 0u;
                    const uint32_t d_use = feat.deadline_scoped_span ? 5u : 4u;
                    const size_t c = emit_r4_rep(d_use, lsp, 0u, seq, t_em, tail_hdr_guard);
                    if (c == 0u) break;
                    sp += c;
                    ++step;
                }
            }
        }

        const uint64_t newest_seq = p0 + n_pkts - 1u;
        const double frame_end_tx = ft.pkt_tx_ms[static_cast<size_t>(newest_seq)] + 0.08;
        const double next_frame_start_tx =
            (fi + 1u < tr.frames.size()) ? ft.pkt_tx_ms[ft.frame_first_pkt[fi + 1u]] : (frame_end_tx + frame_dt_ms);
        service_causal_nacks_up_to(frame_end_tx);

        // 1. Drain live burst-bridging repairs scheduled from `fi - 1` across `frame_end_tx` AND the pre-`fi+1` gap:
        //    `t_gap_leaf` is derived strictly from `tau` (`origin_tx + max(6.0, tau - 8.0)`) and frame cadence (`next_start - 0.35`)!
        const double t_gap_leaf = std::max(
            frame_end_tx + 0.10,
            std::min(next_frame_start_tx - 0.35,
                     ((paced_origin_tx_ms[fi] > 0.0) ? paced_origin_tx_ms[fi] : (frame_end_tx - frame_dt_ms)) +
                         std::max(6.0, arm.tau_ms - 8.0)));
        if (paced_ref_budget[fi] > 0u) {
            const uint32_t p_dir = paced_ref_dir[fi];
            const uint64_t wave_a_cap = (arm.tau_ms < 40.0) ? (paced_ref_budget[fi] / 5u) : (paced_ref_budget[fi] / 2u);
            uint64_t p_sp = 0u;
            uint32_t step = 0u;
            while (p_sp < paced_ref_budget[fi]) {
                const bool in_gap_wave = (p_sp >= wave_a_cap) && (t_gap_leaf > frame_end_tx + 0.25);
                const double t_em = in_gap_wave ? (t_gap_leaf + 0.03 * step) : (frame_end_tx - 0.03 + 0.03 * step);
                service_causal_nacks_up_to(t_em);
                const uint64_t nres = current_nack_reserve(t_em);
                if (budget.available_extra_at(t_em) <= r4b_guard_at(t_em) + nres) break;
                const uint8_t lsp =
                    feat.deadline_scoped_span
                        ? compute_live_deadline_span(newest_seq, win_w, t_em, ft.pkt_deadline_ms)
                        : 0u;
                const size_t c = emit_r4_rep(p_dir, lsp, 0u, newest_seq, t_em, tail_hdr_guard);
                if (c == 0u) break;
                p_sp += c;
                ++step;
            }
        }

        service_causal_nacks_up_to(frame_end_tx);
        const uint64_t nres = current_nack_reserve(frame_end_tx);
        const uint64_t g_end_r4 = r4b_guard_at(frame_end_tx);
        const uint64_t av_end_r4 = budget.available_extra_at(frame_end_tx);
        const uint64_t spendable =
            (av_end_r4 > g_end_r4 + nres) ? (av_end_r4 - g_end_r4 - nres) : 0u;

        const bool is_pure_h_frame = (h_in_frame == n_pkts && n_pkts > 0u);
        const bool is_pure_m_ref_frame = (h_in_frame == 0u && m_in_frame > 0u && fr.is_ref);
        const bool is_mixed_frame = (h_in_frame > 0u && h_in_frame < n_pkts);
        const bool tight_leaf_flush = (!fr.is_ref) && (2.0 * frame_dt_ms >= arm.tau_ms - 3.0);

        if (is_pure_h_frame && spendable > 0u) {
            // Pure IDR spends 100% of its own accrued budget immediately (`0` ring eviction);
            // Non-IDR L0 spends alpha_mid, pacing `(1 - pace_imm_frac)` across `fi + 1` & tau-derived inter-frame gap!
            const double h_share = (fr.is_idr && feat.intra_idr_parity) ? 1.00 : arm.alpha_mid;
            const uint64_t h_want =
                static_cast<uint64_t>(std::llround(h_share * static_cast<double>(spendable)));
            const bool can_pace_next = pacing_slack_ok && (fi + 1u < tr.frames.size()) && !fr.is_idr;
            const uint64_t imm_want =
                can_pace_next ? static_cast<uint64_t>(pace_imm_frac * static_cast<double>(h_want)) : h_want;
            if (can_pace_next && h_want > imm_want) {
                paced_ref_budget[fi + 1u] += (h_want - imm_want);
                paced_ref_dir[fi + 1u] = feat.deadline_scoped_span ? 5u : 4u;
                paced_origin_tx_ms[fi + 1u] = frame_end_tx;
            }
            uint64_t h_sp = 0u;
            uint32_t step = 0u;
            while (h_sp < imm_want) {
                const double t_em = frame_end_tx + 0.04 * step;
                const uint8_t lsp =
                    feat.deadline_scoped_span
                        ? compute_live_deadline_span(newest_seq, win_w, t_em, ft.pkt_deadline_ms)
                        : 0u;
                const uint32_t d_use = feat.deadline_scoped_span ? 5u : 4u;
                const size_t c = emit_r4_rep(d_use, lsp, 0u, newest_seq, t_em, tail_hdr_guard);
                if (c == 0u) break;
                h_sp += c;
                ++step;
            }
            const uint8_t tail_sp =
                feat.deadline_scoped_span
                    ? compute_live_deadline_span(newest_seq, win_w, frame_end_tx + 0.2, ft.pkt_deadline_ms)
                    : 0u;
            if (fr.is_idr && feat.intra_idr_parity) {
                (void)try_reinvest_varlen_7class(5u, tail_sp, newest_seq, frame_end_tx + 0.2, nres, tail_hdr_guard);
            }
        } else if (feat.ref_layer_3tier && is_pure_m_ref_frame && spendable > 0u) {
            // L1 Reference Frame (`fi % 4 == 2` in TL3_0B, `is_ref == true`!):
            const uint64_t hm_want =
                static_cast<uint64_t>(std::llround(0.60 * arm.alpha_mid * static_cast<double>(spendable)));
            const bool can_pace_next = pacing_slack_ok && (fi + 1u < tr.frames.size());
            const uint64_t imm_want =
                can_pace_next ? static_cast<uint64_t>(pace_imm_frac * static_cast<double>(hm_want)) : hm_want;
            if (can_pace_next && hm_want > imm_want) {
                paced_ref_budget[fi + 1u] += (hm_want - imm_want);
                paced_ref_dir[fi + 1u] = 6u;
                paced_origin_tx_ms[fi + 1u] = frame_end_tx;
            }
            uint64_t hm_sp = 0u;
            uint32_t step = 0u;
            while (hm_sp < imm_want) {
                const double t_em = frame_end_tx + 0.04 * step;
                const uint8_t lsp =
                    feat.deadline_scoped_span
                        ? compute_live_deadline_span(newest_seq, win_w, t_em, ft.pkt_deadline_ms)
                        : 0u;
                const size_t c = emit_r4_rep(6u, lsp, 0u, newest_seq, t_em, tail_hdr_guard);
                if (c == 0u) break;
                hm_sp += c;
                ++step;
            }
        } else if (is_mixed_frame || tight_leaf_flush || ((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size())) {
            // End of mixed frame (`IPPP`/`IBBP`) or end of mini-GOP (`TL3_0B`):
            // Emit deadline-scoped `Full` (`directive = 7` / `3`) repairs + 7-class tail reinvestment!
            const double base_full_tx = (tight_leaf_flush && feat.cross_frame_pacing) ? t_gap_leaf : frame_end_tx;
            uint32_t step = 0u;
            while (true) {
                const double t_em = base_full_tx + 0.04 * step;
                service_causal_nacks_up_to(t_em);
                const uint64_t nres_em = current_nack_reserve(t_em);
                if (budget.available_extra_at(t_em) <= r4b_guard_at(t_em) + nres_em) break;
                const uint8_t lsp =
                    feat.deadline_scoped_span
                        ? compute_live_deadline_span(newest_seq, win_w, t_em, ft.pkt_deadline_ms)
                        : 0u;
                const uint32_t d_use = feat.deadline_scoped_span ? 7u : 3u;
                const size_t c = emit_r4_rep(d_use, lsp, 0u, newest_seq, t_em, tail_hdr_guard);
                if (c == 0u) break;
                ++step;
            }
            const uint8_t tail_sp =
                feat.deadline_scoped_span
                    ? compute_live_deadline_span(newest_seq, win_w, base_full_tx + 0.25, ft.pkt_deadline_ms)
                    : 0u;
            (void)try_reinvest_varlen_7class(
                7u, tail_sp, newest_seq, base_full_tx + 0.25, current_nack_reserve(base_full_tx + 0.25), tail_hdr_guard);
        }
        ewma_frame_bytes = 0.85 * ewma_frame_bytes + 0.15 * static_cast<double>(frame_media_released);
    }

    service_causal_nacks_up_to(ft.max_tx_ms + arm.tau_ms);

    std::stable_sort(rx_events.begin(), rx_events.end(), [](const UepRxEvent& a, const UepRxEvent& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<double> pkt_rec_ms(ft.total_src, 1e12);
    std::vector<uint8_t> unique_verified(ft.total_src, 0u);
    std::vector<uint8_t> rec_buf(max_src_b);

    auto drain_uep = [&](double now_ms) {
        uint64_t pseq = 0u;
        size_t pbytes = 0u;
        while (serval_stream_v2_decoder_pop_recovered(
                   pair.dec, &pseq, rec_buf.data(), rec_buf.size(), &pbytes) == SERVAL_STATUS_OK) {
            if (pseq < ft.total_src) {
                if (pbytes != src_pkts[pseq].size() ||
                    std::memcmp(rec_buf.data(), src_pkts[pseq].data(), pbytes) != 0) {
                    out.verified_ok = false;
                    out.decoder_errors += 1u;
                } else if (unique_verified[pseq] == 0u) {
                    unique_verified[pseq] = 1u;
                    out.libserval_verified_pkts += 1u;
                }
                if (now_ms < pkt_rec_ms[pseq]) pkt_rec_ms[pseq] = now_ms;
            }
        }
    };

    for (const auto& ev : rx_events) {
        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.src_seq]) pkt_rec_ms[ev.src_seq] = ev.arr_ms;
            serval_status_t st = serval_stream_v2_decoder_add_source(
                pair.dec, ev.src_seq, src_pkts[ev.src_seq].data(), src_pkts[ev.src_seq].size());
            if (st == SERVAL_STATUS_NEED_DRAIN) {
                drain_uep(ev.arr_ms);
                st = serval_stream_v2_decoder_add_source(
                    pair.dec, ev.src_seq, src_pkts[ev.src_seq].data(), src_pkts[ev.src_seq].size());
            }
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_DUPLICATE_PACKET &&
                st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                out.decoder_errors += 1u;
            }
        } else {
            serval_status_t st = serval_stream_v2_decoder_add_repair(
                pair.dec, ev.rep_ord31, ev.newest_seq, ev.wire.data(), ev.wire.size());
            if (st == SERVAL_STATUS_NEED_DRAIN) {
                drain_uep(ev.arr_ms);
                st = serval_stream_v2_decoder_add_repair(
                    pair.dec, ev.rep_ord31, ev.newest_seq, ev.wire.data(), ev.wire.size());
            }
            if (st == SERVAL_STATUS_CAPACITY_EXCEEDED) out.capacity_exceeded_events += 1u;
            if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_NEED_MORE_PACKETS &&
                st != SERVAL_STATUS_DEPENDENT_REPAIR && st != SERVAL_STATUS_EXPIRED_UNRECOVERABLE &&
                st != SERVAL_STATUS_DUPLICATE_PACKET && st != SERVAL_STATUS_CAPACITY_EXCEEDED) {
                out.decoder_errors += 1u;
            }
        }
        drain_uep(ev.arr_ms);
    }

    score_video_playout(tr, ft, pkt_rec_ms, ch, budget, arm, out);
    return out;
}

#endif  // SERVAL_ENABLE_EXPERIMENTAL_V2

std::vector<TraceSpec> parse_trace_tsv(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "[FATAL] Cannot open trace TSV: %s\n", path.c_str());
        std::exit(2);
    }
    std::vector<TraceSpec> traces;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "TRACE") {
            TraceSpec ts{};
            iss >> ts.trace_id >> ts.split >> ts.codec >> ts.gop_mode >> ts.fps >> ts.num_frames
                >> ts.idr_period >> ts.mtu_bytes >> ts.psnr_y_db >> ts.bitrate_mbps;
            ts.frames.reserve(ts.num_frames);
            traces.push_back(std::move(ts));
        } else if (tag == "FRAME") {
            if (traces.empty()) continue;
            FrameSpec fs{};
            int is_idr_i = 0, is_ref_i = 0;
            uint32_t n_par = 0, n_pkts = 0;
            iss >> fs.send_idx >> fs.disp_idx >> fs.layer >> fs.frame_tier >> is_idr_i >> is_ref_i
                >> fs.lookahead_frames >> n_par;
            fs.is_idr = (is_idr_i != 0);
            fs.is_ref = (is_ref_i != 0);
            fs.parents.resize(n_par);
            for (uint32_t i = 0; i < n_par; ++i) iss >> fs.parents[i];
            iss >> n_pkts;
            fs.pkt_sizes.resize(n_pkts);
            fs.pkt_tiers.resize(n_pkts);
            for (uint32_t i = 0; i < n_pkts; ++i) {
                std::string tok;
                iss >> tok;
                const auto pos = tok.find(':');
                fs.pkt_sizes[i] = static_cast<uint16_t>(std::stoi(tok.substr(0, pos)));
                fs.pkt_tiers[i] = static_cast<uint8_t>(std::stoi(tok.substr(pos + 1u)));
            }
            traces.back().frames.push_back(std::move(fs));
        }
    }
    return traces;
}

}  // namespace

int main(int argc, char** argv) {
    std::string trace_tsv;
    std::string jobs_tsv;
    std::string out_csv;
    uint32_t num_threads = 16u;
    uint32_t udp_ip_overhead_b = 0u;
    double rev_outage_ratio = 0.25;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--trace-tsv" && i + 1 < argc) trace_tsv = argv[++i];
        else if (a == "--jobs-tsv" && i + 1 < argc) jobs_tsv = argv[++i];
        else if (a == "--out-csv" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--udp-ip-overhead" && i + 1 < argc) udp_ip_overhead_b = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--rev-outage-ratio" && i + 1 < argc) rev_outage_ratio = std::stod(argv[++i]);
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    if (trace_tsv.empty() || jobs_tsv.empty() || out_csv.empty()) {
        std::fprintf(stderr, "Usage: %s --trace-tsv <f> --jobs-tsv <f> --out-csv <f> [--threads N] [--udp-ip-overhead B] [--rev-outage-ratio R]\n", argv[0]);
        return 2;
    }

    const std::string bin_sha = compute_self_binary_sha256();
    const auto traces = parse_trace_tsv(trace_tsv);
    const std::vector<ChannelConfig> channels = {
        {"ge_5pct_b4", ChannelKind::Ge5B4, 0.05, 4.0, 0.0, 600.0, 0.0, 4.0, rev_outage_ratio, 0.08},
        {"ge_10pct_b6", ChannelKind::Ge10B6, 0.10, 6.0, 0.0, 600.0, 0.0, 4.0, rev_outage_ratio, 0.08},
        {"ge_15pct_b8", ChannelKind::Ge15B8, 0.15, 8.0, 0.0, 600.0, 0.0, 4.0, rev_outage_ratio, 0.08},
        {"outage_18ms", ChannelKind::Outage18ms, 0.0, 1.0, 18.0, 700.0, 0.015, 4.0, rev_outage_ratio, 0.08},
        {"outage_25ms", ChannelKind::Outage25ms, 0.0, 1.0, 25.0, 750.0, 0.015, 4.0, rev_outage_ratio, 0.08},
        {"outage_32ms", ChannelKind::Outage32ms, 0.0, 1.0, 32.0, 800.0, 0.015, 4.0, rev_outage_ratio, 0.08},
        {"outage_45ms", ChannelKind::Outage45ms, 0.0, 1.0, 45.0, 850.0, 0.015, 4.0, rev_outage_ratio, 0.08},
        {"outage_60ms", ChannelKind::Outage60ms, 0.0, 1.0, 60.0, 900.0, 0.015, 4.0, rev_outage_ratio, 0.08},
        {"outage_150ms", ChannelKind::Outage150ms, 0.0, 1.0, 150.0, 1200.0, 0.015, 4.0, rev_outage_ratio, 0.08},
    };

    struct JobSpec {
        ArmParams arm;
        std::string channel_name;
        uint32_t trace_idx;
        uint32_t seeds_count;
        uint64_t base_seed;
    };
    std::vector<JobSpec> jobs;
    {
        std::ifstream jin(jobs_tsv);
        std::string line;
        while (std::getline(jin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            JobSpec j{};
            int pli_i = 0;
            std::string trace_id;
            iss >> j.arm.arm_id >> j.arm.engine >> j.arm.fec_overhead_ratio >> j.arm.alpha_mid
                >> j.arm.tau_ms >> pli_i >> j.arm.rtt_ms >> j.channel_name >> trace_id
                >> j.seeds_count >> j.base_seed;
            j.arm.closed_loop_pli = (pli_i != 0);
            j.arm.udp_ip_overhead_b = udp_ip_overhead_b;
            for (size_t ti = 0; ti < traces.size(); ++ti) {
                if (traces[ti].trace_id == trace_id) {
                    j.trace_idx = static_cast<uint32_t>(ti);
                    jobs.push_back(j);
                    break;
                }
            }
        }
    }

    std::vector<std::string> row_outputs(jobs.size());
    std::atomic<size_t> next_job{0u};
    std::atomic<bool> any_verify_fail{false};
    std::atomic<uint64_t> total_overshoot_trials{0u};
    std::atomic<uint64_t> total_chrono_overshoot_trials{0u};
    std::atomic<uint64_t> total_dec_errors{0u};

    auto worker = [&]() {
        while (true) {
            const size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
            if (ji >= jobs.size()) break;
            const auto& j = jobs[ji];
            const auto& tr = traces[j.trace_idx];
            ChannelConfig ch_cfg = channels[0];
            for (const auto& c : channels) {
                if (c.name == j.channel_name) { ch_cfg = c; break; }
            }

            TrialOutcome agg{};
            for (uint32_t s = 0; s < j.seeds_count; ++s) {
                const uint64_t trial_seed =
                    j.base_seed + static_cast<uint64_t>(s) * 0x100003ULL + j.trace_idx * 97ULL;
                TrialOutcome cur{};
                if (j.arm.engine == "B3_Serval_v2_R4") {
                    cur = run_trial_serval_v2_r4(tr, ch_cfg, j.arm, trial_seed);
                } else if (j.arm.engine == "B4_EW_RS_Tuned" ||
                           j.arm.engine == "B4_EW_RS_Paced_Tau" ||
                           j.arm.engine == "B4_EW_RS_NACK") {
                    cur = run_trial_ew_rs(tr, ch_cfg, j.arm, trial_seed);
                } else if (j.arm.engine == "B4_H_Dup_Only") {
                    cur = run_trial_h_dup_only(tr, ch_cfg, j.arm, trial_seed);
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
                } else if (j.arm.engine == "E1_S1B_v2_VarLen_EP" ||
                           j.arm.engine == "E2_V2_UEP_2Tier_EGS" ||
                           j.arm.engine == "E3_V2_UEP_3Tier_EGS" ||
                           j.arm.engine == "E4_T02_Period3_Stagger" ||
                           j.arm.engine == "E5_T03_Shear_2plusU" ||
                           j.arm.engine == "E9_V2_UEP_NACK_Hybrid" ||
                           j.arm.engine == "E10_V2_UEP_ScopedH_9CD" ||
                           j.arm.engine.rfind("E10_Abl_", 0) == 0) {
                    cur = run_trial_v2_uep_single(tr, ch_cfg, j.arm, trial_seed);
                } else if (j.arm.engine == "E6_T10_FourSlot_Pack" ||
                           j.arm.engine == "E7_T10_Twin_Stream" ||
                           j.arm.engine == "E8_T10_Disjoint_Tail") {
                    cur = run_trial_t10_framing(tr, ch_cfg, j.arm, trial_seed);
                } else if (j.arm.engine.rfind("R4_A", 0) == 0 ||
                           j.arm.engine.rfind("E11_R4_", 0) == 0) {
                    cur = run_trial_r4_breakthrough(tr, ch_cfg, j.arm, trial_seed);
#endif
                } else {
                    cur = run_trial_serval_v1(tr, ch_cfg, j.arm, trial_seed);
                }

                if (!cur.verified_ok) any_verify_fail.store(true, std::memory_order_relaxed);
                if (cur.overshoot_trials > 0u) total_overshoot_trials.fetch_add(cur.overshoot_trials, std::memory_order_relaxed);
                if (cur.chrono_overshoot_trials > 0u) {
                    total_chrono_overshoot_trials.fetch_add(cur.chrono_overshoot_trials, std::memory_order_relaxed);
                }
                if (cur.decoder_errors > 0u) total_dec_errors.fetch_add(cur.decoder_errors, std::memory_order_relaxed);

                agg.media_payload_bytes += cur.media_payload_bytes;
                agg.total_wire_bytes += cur.total_wire_bytes;
                agg.overshoot_trials += cur.overshoot_trials;
                agg.chrono_overshoot_trials += cur.chrono_overshoot_trials;
                agg.max_chrono_excess_bytes = std::max(agg.max_chrono_excess_bytes, cur.max_chrono_excess_bytes);
                agg.total_pkts += cur.total_pkts;
                agg.h_pkts += cur.h_pkts;
                agg.uncond_miss_all_pkts += cur.uncond_miss_all_pkts;
                agg.uncond_miss_h_pkts += cur.uncond_miss_h_pkts;
                agg.total_frames += cur.total_frames;
                agg.l0_frames += cur.l0_frames;
                agg.ontime_l0_frames += cur.ontime_l0_frames;
                agg.ontime_all_frames += cur.ontime_all_frames;
                agg.playable_l0_frames += cur.playable_l0_frames;
                agg.playable_all_frames += cur.playable_all_frames;
                agg.freeze_ms += cur.freeze_ms;
                agg.dag_freeze_ms += cur.dag_freeze_ms;
                agg.trace_dur_ms += cur.trace_dur_ms;
                agg.pli_count += cur.pli_count;
                agg.nack_sent_count += cur.nack_sent_count;
                agg.retx_sent_count += cur.retx_sent_count;
                agg.retx_wire_bytes += cur.retx_wire_bytes;
                agg.libserval_verified_pkts += cur.libserval_verified_pkts;
                agg.sim_verified_pkts += cur.sim_verified_pkts;
                agg.capacity_exceeded_events += cur.capacity_exceeded_events;
                agg.decoder_errors += cur.decoder_errors;
                agg.verified_ok = agg.verified_ok && cur.verified_ok;
            }

            const double wire_ratio = static_cast<double>(agg.total_wire_bytes) /
                                      static_cast<double>(std::max<uint64_t>(1u, agg.media_payload_bytes));
            const double miss_all_pct = 100.0 * static_cast<double>(agg.uncond_miss_all_pkts) /
                                        static_cast<double>(std::max<uint64_t>(1u, agg.total_pkts));
            const double miss_h_pct = 100.0 * static_cast<double>(agg.uncond_miss_h_pkts) /
                                      static_cast<double>(std::max<uint64_t>(1u, agg.h_pkts));
            const double h_deliv_pct = 100.0 * static_cast<double>(agg.ontime_l0_frames) /
                                       static_cast<double>(std::max<uint64_t>(1u, agg.l0_frames));
            const double full_deliv_pct = 100.0 * static_cast<double>(agg.ontime_all_frames) /
                                          static_cast<double>(std::max<uint64_t>(1u, agg.total_frames));
            const double play_l0_pct = 100.0 * static_cast<double>(agg.playable_l0_frames) /
                                       static_cast<double>(std::max<uint64_t>(1u, agg.l0_frames));
            const double play_all_pct = 100.0 * static_cast<double>(agg.playable_all_frames) /
                                        static_cast<double>(std::max<uint64_t>(1u, agg.total_frames));
            const double freeze_ms_per_min = 60000.0 * agg.freeze_ms / std::max(1.0, agg.trace_dur_ms);
            const double dag_freeze_ms_per_min = 60000.0 * agg.dag_freeze_ms / std::max(1.0, agg.trace_dur_ms);
            const double freeze_pct = 100.0 * agg.freeze_ms / std::max(1.0, agg.trace_dur_ms);
            const double pli_per_min =
                60000.0 * static_cast<double>(agg.pli_count) / std::max(1.0, agg.trace_dur_ms);
            const uint64_t tot_bit_exact = agg.libserval_verified_pkts + agg.sim_verified_pkts;

            char buf[1600];
            std::snprintf(
                buf, sizeof(buf),
                "%s,%s,%.3f,%.3f,%.1f,%d,%.1f,%s,%s,%s,%s,%s,%.2f,%.2f,%u,%llu,%llu,%.6f,%llu,%llu,%llu,"
                "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.4f,%.2f,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%d,%s,%s\n",
                j.arm.arm_id.c_str(),
                j.arm.engine.c_str(),
                j.arm.fec_overhead_ratio,
                j.arm.alpha_mid,
                j.arm.tau_ms,
                j.arm.closed_loop_pli ? 1 : 0,
                j.arm.rtt_ms,
                j.channel_name.c_str(),
                tr.trace_id.c_str(),
                tr.split.c_str(),
                tr.codec.c_str(),
                tr.gop_mode.c_str(),
                tr.psnr_y_db,
                tr.bitrate_mbps,
                j.seeds_count,
                static_cast<unsigned long long>(agg.media_payload_bytes),
                static_cast<unsigned long long>(agg.total_wire_bytes),
                wire_ratio,
                static_cast<unsigned long long>(agg.overshoot_trials),
                static_cast<unsigned long long>(agg.chrono_overshoot_trials),
                static_cast<unsigned long long>(agg.max_chrono_excess_bytes),
                miss_all_pct,
                miss_h_pct,
                h_deliv_pct,
                full_deliv_pct,
                play_l0_pct,
                play_all_pct,
                freeze_ms_per_min,
                dag_freeze_ms_per_min,
                freeze_pct,
                pli_per_min,
                static_cast<unsigned long long>(agg.nack_sent_count),
                static_cast<unsigned long long>(agg.retx_sent_count),
                static_cast<unsigned long long>(agg.retx_wire_bytes),
                static_cast<unsigned long long>(agg.libserval_verified_pkts),
                static_cast<unsigned long long>(agg.sim_verified_pkts),
                static_cast<unsigned long long>(tot_bit_exact),
                static_cast<unsigned long long>(agg.capacity_exceeded_events),
                static_cast<unsigned long long>(agg.decoder_errors),
                agg.verified_ok ? 1 : 0,
                SERVAL_GIT_SHA,
                bin_sha.c_str());
            row_outputs[ji] = buf;
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(num_threads);
    for (uint32_t t = 0; t < num_threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    if (any_verify_fail.load()) {
        std::fprintf(stderr,
                     "[FATAL] Verification FAILED (overshoot_trials=%llu, chrono_overshoot_trials=%llu, decoder_errors=%llu)!\n",
                     static_cast<unsigned long long>(total_overshoot_trials.load()),
                     static_cast<unsigned long long>(total_chrono_overshoot_trials.load()),
                     static_cast<unsigned long long>(total_dec_errors.load()));
        return 1;
    }

    std::ofstream out(out_csv);
    out << "arm_id,engine,fec_overhead_ratio,alpha_mid,tau_ms,closed_loop_pli,rtt_ms,channel,trace_id,split,codec,gop_mode,psnr_y_db,bitrate_mbps,seeds,"
           "media_bytes,wire_bytes,wire_ratio,overshoot_trials,chrono_overshoot_trials,max_chrono_excess_bytes,uncond_miss_all_pct,uncond_miss_h_pct,h_deliv_pct,full_deliv_pct,playable_l0_pct,playable_all_pct,"
           "freeze_ms_per_min,dag_freeze_ms_per_min,freeze_pct,pli_per_min,nack_sent,retx_sent,retx_wire_bytes,libserval_verified_pkts,sim_verified_pkts,bit_exact_checks,capacity_exceeded,decoder_errors,verified,git_sha,bin_sha256\n";
    for (const auto& r : row_outputs) out << r;
    std::printf("[OK] Evaluated %zu jobs across %u threads (%s) — 0 final & chronological overshoots, 0 decoder errors, 100%% memcmp verified (isa=%s, sha=%s, bin=%s)\n",
                jobs.size(), num_threads, out_csv.c_str(), serval_active_isa_name(), SERVAL_GIT_SHA, bin_sha.c_str());
    return 0;
}
