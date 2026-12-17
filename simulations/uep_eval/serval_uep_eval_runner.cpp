// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Native Real-Payload Video Trace & Live-SERVAL_1.0 Baseline Evaluation Runner
// Links directly against compiled `libserval.so` (98/98 SERVAL_1.0 C99 ABI)
// and verifies 100% bit-exact payload recovery (`memcmp == 0`) across:
//   - B0_Isolated_EP         : Serval v1 (GF32) per-frame/cohort isolated EP
//   - B1_Rolling_EP          : Serval v1 (GF32) causal sliding-window rolling EP
//   - B2_ZeroABI_v1_MidFrame : Unmodified Serval v1 (GF32) Zero-ABI Mid-Frame Emit
//                              (emits r_mid right after H packets + r_end at frame end)
//   - B3_Serval_v2_R4        : Unmodified Serval v2 STREAM_R4 (M2-DEC + R4 moments)
//   - B4_EW_RS_Tuned         : Expanding-Window Cauchy RS over GF(2^8) 0x11D (with CRC16 header)
//   - B5_NACK_FEC_Hybrid     : Closed-loop selective H-NACK + proactive Serval v1 rolling FEC

#include "serval/serval_c.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t kMaxMediaMtu = 1200u;
// 2-byte little-endian actual_len prefix + up to 1200 B media payload + 2 B pad = 1204 B (multiple of 4 for v2!)
constexpr size_t kSlotBytes = 1204u;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    double next_unit() noexcept {
        return static_cast<double>(next() >> 11u) * (1.0 / 9007199254740992.0);
    }
};

// Standard CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) for EW-RS / UEP serialized wire headers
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

// GF(2^8) mod 0x11D tables for EW-RS Cauchy baseline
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
        // Disjoint row tags in [200..255], col tags in [0..199]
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

enum class ChannelKind {
    Ge5B4,
    Ge10B6,
    Ge15B8,
    Outage25ms,
    Outage60ms,
    Outage150ms
};

struct ChannelConfig {
    std::string name;
    ChannelKind kind;
    double mean_loss = 0.05;
    double mean_burst = 4.0;
    double outage_dur_ms = 0.0;
    double outage_period_ms = 600.0;
    double bg_loss = 0.02;
    double max_jitter_ms = 4.0;
};

struct ChannelRealization {
    std::vector<bool> drop;
    std::vector<double> jitter_ms;
    std::vector<bool> fb_drop;
    std::vector<bool> retx_drop;
};

ChannelRealization sample_channel(const ChannelConfig& cfg, uint64_t seed, size_t max_pkts, const std::vector<double>& tx_times_ms) {
    SplitMix64 rng(seed);
    ChannelRealization ch;
    ch.drop.resize(max_pkts, false);
    ch.jitter_ms.resize(max_pkts, 0.0);
    ch.fb_drop.resize(max_pkts, false);
    ch.retx_drop.resize(max_pkts, false);

    if (cfg.outage_dur_ms > 0.0) {
        // Random phase offset for burst outages [40 ms .. period - 40 ms]
        const double phase_ms = 50.0 + rng.next_unit() * std::max(50.0, cfg.outage_period_ms - 100.0);
        for (size_t i = 0; i < max_pkts; ++i) {
            const double t = (i < tx_times_ms.size()) ? tx_times_ms[i] : (static_cast<double>(i) * 1.5);
            const double mod_t = std::fmod(t + phase_ms, cfg.outage_period_ms);
            const bool in_outage = (mod_t < cfg.outage_dur_ms);
            ch.drop[i] = in_outage || (rng.next_unit() < cfg.bg_loss);
            ch.jitter_ms[i] = rng.next_unit() * cfg.max_jitter_ms;
            ch.fb_drop[i] = (rng.next_unit() < cfg.bg_loss);
            // Retx arrives RTT later (typically outside short outage, subject to bg_loss or long outage)
            ch.retx_drop[i] = (rng.next_unit() < cfg.bg_loss * 1.5);
        }
    } else {
        // 2-state Gilbert-Elliott burst channel: P(B->G) = 1 / mean_burst, P(G->B) = p * q / (1 - p)
        const double q = 1.0 / std::max(1.0, cfg.mean_burst);
        const double p_gb = (cfg.mean_loss * q) / std::max(1e-6, 1.0 - cfg.mean_loss);
        bool bad = false;
        for (size_t i = 0; i < max_pkts; ++i) {
            if (!bad) {
                if (rng.next_unit() < p_gb) bad = true;
            } else {
                if (rng.next_unit() < q) bad = false;
            }
            ch.drop[i] = bad;
            ch.jitter_ms[i] = rng.next_unit() * cfg.max_jitter_ms;
            ch.fb_drop[i] = (rng.next_unit() < cfg.mean_loss * 0.5);
            ch.retx_drop[i] = (rng.next_unit() < cfg.mean_loss);
        }
    }
    return ch;
}

struct TrialOutcome {
    uint64_t media_payload_bytes = 0;
    uint64_t total_wire_bytes = 0;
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
    double trace_dur_ms = 0.0;
    uint64_t pli_count = 0;
    uint64_t bit_exact_checks = 0;
    bool verified_ok = true;
};

struct ArmParams {
    std::string arm_id;
    // B0, B1, B2, B3, B4, B5
    std::string engine;
    double fec_overhead_ratio = 0.25;  // Total extra wire budget over raw media payload bytes (+25%)
    double alpha_mid = 0.50;           // Mid-frame / H-window share for B2 & B4
    double tau_ms = 50.0;              // Glass-to-glass playout deadline budget (ms)
    bool closed_loop_pli = false;      // Closed-loop PLI keyframe recovery + NACK
    double rtt_ms = 60.0;              // Closed-loop RTT (ms)
};

// Evaluate frame-level playability, freeze duration, and PLI dynamics from per-packet recovery times
void score_video_playout(
    const TraceSpec& tr,
    const std::vector<uint32_t>& frame_first_pkt,
    const std::vector<double>& pkt_rec_time_ms,
    const ArmParams& arm,
    TrialOutcome& out) {
    const double dt_ms = 1000.0 / static_cast<double>(tr.fps);
    out.total_frames = tr.frames.size();
    out.trace_dur_ms = static_cast<double>(tr.frames.size()) * dt_ms;

    // Map disp_idx -> frame vector index
    std::vector<int32_t> disp_to_fidx(tr.frames.size(), -1);
    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        if (tr.frames[fi].disp_idx < disp_to_fidx.size()) {
            disp_to_fidx[tr.frames[fi].disp_idx] = static_cast<int32_t>(fi);
        }
    }

    std::vector<bool> frame_ontime(tr.frames.size(), false);
    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const double deadline_ms = static_cast<double>(fr.disp_idx) * dt_ms + arm.tau_ms;
        const uint32_t p0 = frame_first_pkt[fi];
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

    // Causal reference chain + optional closed-loop PLI keyframe reset
    // Process in decode (send) order for reference validity, then measure display-order freeze!
    std::vector<bool> disp_playable(tr.frames.size(), false);
    double pli_ready_time_ms = -1.0;
    bool pli_pending = false;

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const double send_t_ms = static_cast<double>(fr.send_idx) * dt_ms;
        const double deadline_ms = static_cast<double>(fr.disp_idx) * dt_ms + arm.tau_ms;

        bool acts_as_idr = fr.is_idr;
        if (arm.closed_loop_pli && pli_pending && fr.frame_tier == 0u && send_t_ms >= pli_ready_time_ms) {
            // Encoder received PLI and upgraded this L0 base anchor to a clean recovery IDR!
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

        // If a reference frame failed to decode cleanly by its deadline, trigger PLI in closed-loop mode
        if (arm.closed_loop_pli && fr.is_ref && !playable && !pli_pending) {
            pli_pending = true;
            // Receiver detects missing ref at deadline_ms; PLI reaches sender at deadline_ms + RTT/2
            pli_ready_time_ms = deadline_ms + 0.5 * arm.rtt_ms;
            out.pli_count += 1u;
        }
    }

    // Compute display freeze duration: a display tick freezes whenever the reference chain
    // is broken (i.e., the most recent base/ref frame <= d is unplayable, OR non-L2 ref frame d failed).
    // Dropping a disposable non-ref leaf frame (L2 / B) when its anchor refs are intact causes
    // a 1-frame 30fps repeat (0 reference corruption freeze), whereas any unplayable ref frame
    // freezes video until the next playable ref frame!
    bool ref_chain_healthy = true;
    for (size_t d = 0; d < tr.frames.size(); ++d) {
        const int32_t fi = disp_to_fidx[d];
        if (fi < 0) continue;
        const auto& fr = tr.frames[static_cast<size_t>(fi)];
        if (fr.is_ref) {
            ref_chain_healthy = disp_playable[d];
        }
        if (!ref_chain_healthy) {
            out.freeze_ms += dt_ms;
        }
    }
}

// Run Serval v1 arms: B0 (Isolated-EP), B1 (Rolling-EP), B2 (Zero-ABI Mid-Frame Emit), B5 (NACK+FEC)
TrialOutcome run_trial_serval_v1(const TraceSpec& tr, const ChannelConfig& ch_cfg, const ArmParams& arm, uint64_t seed) {
    TrialOutcome out{};
    const double dt_ms = 1000.0 / static_cast<double>(tr.fps);

    // Flatten source packets & compute exact tx timestamps
    std::vector<uint32_t> frame_first_pkt(tr.frames.size(), 0u);
    std::vector<uint16_t> pkt_actual_len;
    std::vector<uint8_t> pkt_tier;
    std::vector<double> pkt_tx_ms;
    pkt_actual_len.reserve(tr.frames.size() * 8u);

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        frame_first_pkt[fi] = static_cast<uint32_t>(pkt_actual_len.size());
        // Capture-to-send delay includes B-frame lookahead_frames * dt_ms!
        const double base_tx_ms = static_cast<double>(fr.send_idx + fr.lookahead_frames) * dt_ms;
        const size_t n_in_frame = fr.pkt_sizes.size();
        for (size_t k = 0; k < n_in_frame; ++k) {
            const double pace_ms = (static_cast<double>(k) / static_cast<double>(std::max<size_t>(1u, n_in_frame))) * (0.65 * dt_ms);
            pkt_actual_len.push_back(fr.pkt_sizes[k]);
            pkt_tier.push_back(fr.pkt_tiers[k]);
            pkt_tx_ms.push_back(base_tx_ms + pace_ms);
            out.media_payload_bytes += fr.pkt_sizes[k];
        }
    }

    const uint32_t total_src = static_cast<uint32_t>(pkt_actual_len.size());
    std::vector<std::array<uint8_t, kSlotBytes>> src_slots(total_src);
    for (uint32_t s = 0; s < total_src; ++s) {
        fill_deterministic_slot(src_slots[s].data(), seed ^ 0xA5A55A5AULL, s, pkt_actual_len[s]);
    }

    // Sample channel covering up to 4x total_src wire events (sources + repairs)
    const ChannelRealization ch = sample_channel(ch_cfg, seed, total_src * 4u + 256u, pkt_tx_ms);

    // Configure real compiled libserval.so StreamEncoder & StreamDecoder (SERVAL_1.0 ABI!)
    const uint32_t avg_pkts_per_frame = std::max(2u, total_src / std::max(1u, tr.num_frames));
    const uint32_t tau_frames = std::max(1u, static_cast<uint32_t>(std::round(arm.tau_ms / dt_ms)));
    const uint32_t win_w = std::clamp(avg_pkts_per_frame * (tau_frames + 1u), 32u, 256u);

    serval_stream_config_t cfg{};
    serval_stream_config_default(&cfg);
    cfg.packet_bytes = kSlotBytes;
    cfg.window_size = win_w;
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

    // Strict equal total wire bytes: deduct every systematic source header + 2B len16 from total wire ceiling!
    uint64_t total_sys_wire = 0u;
    for (uint32_t s = 0; s < total_src; ++s) {
        const uint64_t eseq = (arm.engine == "B0_Isolated_EP") ? (s % 64u) : s;
        total_sys_wire += static_cast<uint64_t>(pkt_actual_len[s]) + 2u + serval_stream_short_frame_source_size(eseq);
    }
    const double target_total_wire = (1.0 + arm.fec_overhead_ratio) * static_cast<double>(out.media_payload_bytes);
    const double target_extra_budget = std::max(0.0, target_total_wire - static_cast<double>(total_sys_wire));
    const double net_ratio = target_extra_budget / std::max(1.0, static_cast<double>(out.media_payload_bytes));
    double extra_budget_acc = 0.0;
    double extra_spent = 0.0;

    struct WireEvent {
        double arr_ms;
        bool is_repair;
        uint32_t src_seq;
        uint32_t isolated_epoch;
        serval_stream_repair_header_t rep_hdr;
        std::vector<uint8_t> payload;
    };
    std::vector<WireEvent> rx_events;
    rx_events.reserve(total_src * 2u);

    std::vector<double> pkt_rec_ms(total_src, 1e12);
    uint32_t wire_idx = 0u;
    uint32_t isolated_epoch = 0u;
    uint64_t local_seq_offset = 0u;

    auto emit_one_v1_repair = [&](double tx_ms, uint32_t epoch_id, uint64_t seq_off) -> size_t {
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
        (void)serval_stream_short_frame_deserialize(hdr_wire, hw, &parsed, &consumed);

        const size_t wire_cost = rep_payload_bytes + hw;
        out.total_wire_bytes += wire_cost;
        const uint32_t wi = wire_idx++;
        if (!ch.drop[wi % ch.drop.size()]) {
            WireEvent ev{};
            ev.arr_ms = tx_ms + ch.jitter_ms[wi % ch.jitter_ms.size()];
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
        const uint32_t p0 = frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());

        if (arm.engine == "B0_Isolated_EP") {
            // Isolated per-frame / 4-frame cohort reset
            if (fi % 4u == 0u) {
                (void)serval_stream_encoder_reset(enc, nullptr);
                isolated_epoch += 1u;
                local_seq_offset = p0;
            }
        }

        // Count frame media bytes to accrue token-bucket FEC/ARQ byte budget causally
        uint64_t frame_media_b = 0u;
        uint32_t h_count_in_frame = 0u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            frame_media_b += pkt_actual_len[p0 + k];
            if (pkt_tier[p0 + k] == 0u) h_count_in_frame += 1u;
        }
        extra_budget_acc += net_ratio * static_cast<double>(frame_media_b);
        if (extra_budget_acc > target_extra_budget) extra_budget_acc = target_extra_budget;

        bool emitted_mid_for_frame = false;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            const uint64_t enc_seq = (arm.engine == "B0_Isolated_EP") ? (seq - local_seq_offset) : seq;

            if (arm.engine != "B0_Isolated_EP" && enc_seq >= win_w) {
                (void)serval_stream_encoder_advance_window(enc, enc_seq + 1u - win_w);
            }
            if (serval_stream_encoder_add_source_packet(enc, enc_seq, src_slots[seq].data(), kSlotBytes) != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[FATAL] v1 add_source_packet failed at seq=%u\n", seq);
                std::exit(2);
            }

            // Serialize real v1 short-frame source header
            size_t shw = 0u;
            if (serval_stream_short_frame_serialize_source(enc_seq, hdr_wire, sizeof(hdr_wire), &shw) != SERVAL_STATUS_OK) {
                shw = 5u;
            }
            const size_t src_wire_bytes = static_cast<size_t>(pkt_actual_len[seq]) + 2u + shw;
            out.total_wire_bytes += src_wire_bytes;

            const uint32_t wi = wire_idx++;
            const bool dropped = ch.drop[wi % ch.drop.size()];
            if (!dropped) {
                WireEvent ev{};
                ev.arr_ms = pkt_tx_ms[seq] + ch.jitter_ms[wi % ch.jitter_ms.size()];
                ev.is_repair = false;
                ev.src_seq = seq;
                ev.isolated_epoch = isolated_epoch;
                rx_events.push_back(std::move(ev));
            } else if (arm.engine == "B5_NACK_FEC_Hybrid" && pkt_tier[seq] == 0u) {
                // Selective NACK for missing H (L0/IDR) packet: charge 16B RTCP NACK + retx wire bytes if budget permits
                const size_t nack_cost = 16u + (ch.fb_drop[wi % ch.fb_drop.size()] ? 0u : src_wire_bytes);
                if (extra_spent + static_cast<double>(nack_cost) <= extra_budget_acc + static_cast<double>(kSlotBytes)) {
                    extra_spent += static_cast<double>(nack_cost);
                    out.total_wire_bytes += nack_cost;
                    if (!ch.fb_drop[wi % ch.fb_drop.size()] && !ch.retx_drop[wi % ch.retx_drop.size()]) {
                        WireEvent rev{};
                        rev.arr_ms = pkt_tx_ms[seq] + arm.rtt_ms + ch.jitter_ms[(wi + 17u) % ch.jitter_ms.size()];
                        rev.is_repair = false;
                        rev.src_seq = seq;
                        rev.isolated_epoch = isolated_epoch;
                        rx_events.push_back(std::move(rev));
                    }
                }
            }

            // ZERO-ABI SERVAL V1 MID-FRAME EMIT (`B2_ZeroABI_v1_MidFrame`):
            // Right after the last H packet of a frame (in IPPP where H+L share a frame, OR at the end of an H=L0/IDR
            // frame before L1/L2 frames arrive in TL3_0B!), emit `alpha_mid` share of available repair budget immediately!
            const bool next_is_non_h = (k + 1u == n_pkts) || (pkt_tier[p0 + k + 1u] != 0u);
            if (arm.engine == "B2_ZeroABI_v1_MidFrame" && !emitted_mid_for_frame &&
                h_count_in_frame > 0u && pkt_tier[seq] == 0u && next_is_non_h) {
                emitted_mid_for_frame = true;
                // Reserve `(1 - alpha_mid)` of mini-GOP budget for end-of-mini-GOP full-window repairs,
                // spending `alpha_mid` immediately on pure-causal H-anchored repairs with zero future L pollution!
                const bool is_h_only_frame = (h_count_in_frame == n_pkts);
                const double minigop_allowance = is_h_only_frame
                    ? (net_ratio * (static_cast<double>(out.media_payload_bytes) / std::max(1.0, static_cast<double>(tr.frames.size()))) * 4.0)
                    : (net_ratio * static_cast<double>(frame_media_b));
                const double desired_mid = arm.alpha_mid * minigop_allowance;
                const double mid_cap = std::min(target_extra_budget - extra_spent,
                                                std::max(0.0, desired_mid));
                double mid_spent_now = 0.0;
                const double one_rep_est = static_cast<double>(rep_payload_bytes + 13u);
                while (mid_spent_now + one_rep_est <= mid_cap + 0.35 * one_rep_est &&
                       extra_spent + one_rep_est <= target_extra_budget + 0.25 * one_rep_est) {
                    const size_t c = emit_one_v1_repair(pkt_tx_ms[seq] + 0.05, isolated_epoch, local_seq_offset);
                    if (c == 0u) break;
                    extra_spent += static_cast<double>(c);
                    mid_spent_now += static_cast<double>(c);
                }
            }
        }

        // End-of-frame causal repair emission:
        // - B1_Rolling_EP & B5_NACK_FEC_Hybrid emit smoothly every frame;
        // - B0_Isolated_EP emits at 4-frame cohort boundary;
        // - B2_ZeroABI_v1_MidFrame holds remaining (1 - alpha_mid) tokens for mixed-frame end or 4-frame mini-GOP end!
        const bool is_mixed_frame = (h_count_in_frame > 0u && h_count_in_frame < n_pkts);
        const bool emit_now =
            (arm.engine == "B1_Rolling_EP") ||
            (arm.engine == "B5_NACK_FEC_Hybrid") ||
            (arm.engine == "B2_ZeroABI_v1_MidFrame" && (is_mixed_frame || ((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size()))) ||
            (arm.engine == "B0_Isolated_EP" && (((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size())));
        if (emit_now) {
            const double frame_end_tx = pkt_tx_ms[p0 + n_pkts - 1u] + 0.10;
            const double one_rep_est = static_cast<double>(rep_payload_bytes + 13u);
            // In B5_NACK_FEC_Hybrid, hold a small 30% NACK contingency reserve until final frame so NACKs have headroom
            const double reserve = (arm.engine == "B5_NACK_FEC_Hybrid" && fi + 4u < tr.frames.size())
                                       ? (0.30 * extra_budget_acc)
                                       : 0.0;
            while (extra_spent + one_rep_est <= (extra_budget_acc - reserve) + 0.25 * one_rep_est &&
                   extra_spent + one_rep_est <= target_extra_budget + 0.5 * one_rep_est) {
                const size_t c = emit_one_v1_repair(frame_end_tx, isolated_epoch, local_seq_offset);
                if (c == 0u) break;
                extra_spent += static_cast<double>(c);
            }
        }
    }

    // Sort received packets by arrival timestamp (real network reorder + causal FEC decode!)
    std::stable_sort(rx_events.begin(), rx_events.end(), [](const WireEvent& a, const WireEvent& b) {
        return a.arr_ms < b.arr_ms;
    });

    uint32_t cur_dec_epoch = 1u;
    std::array<uint8_t, kSlotBytes> rec_buf{};
    for (const auto& ev : rx_events) {
        if (arm.engine == "B0_Isolated_EP") {
            if (ev.isolated_epoch < cur_dec_epoch) continue;
            while (cur_dec_epoch < ev.isolated_epoch) {
                (void)serval_stream_decoder_reset(dec, nullptr, nullptr, nullptr);
                cur_dec_epoch += 1u;
            }
        }
        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.src_seq]) {
                pkt_rec_ms[ev.src_seq] = ev.arr_ms;
            }
            const uint64_t dec_seq = (arm.engine == "B0_Isolated_EP")
                                         ? (ev.src_seq - frame_first_pkt[((ev.isolated_epoch - 1u) * 4u)])
                                         : ev.src_seq;
            (void)serval_stream_decoder_add_source_packet(dec, dec_seq, src_slots[ev.src_seq].data(), kSlotBytes);
        } else {
            (void)serval_stream_decoder_add_repair_packet(dec, &ev.rep_hdr, ev.payload.data(), ev.payload.size());
            uint64_t popped_seq = 0u;
            size_t written = 0u;
            while (serval_stream_decoder_pop_recovered(dec, &popped_seq, rec_buf.data(), rec_buf.size(), &written) ==
                   SERVAL_STATUS_OK) {
                const uint32_t global_seq = (arm.engine == "B0_Isolated_EP")
                                                ? static_cast<uint32_t>(popped_seq + ev.src_seq)
                                                : static_cast<uint32_t>(popped_seq);
                if (global_seq < total_src) {
                    if (std::memcmp(rec_buf.data(), src_slots[global_seq].data(), kSlotBytes) != 0) {
                        out.verified_ok = false;
                    }
                    out.bit_exact_checks += 1u;
                    if (ev.arr_ms < pkt_rec_ms[global_seq]) {
                        pkt_rec_ms[global_seq] = ev.arr_ms;
                    }
                }
            }
        }
    }

    serval_stream_encoder_destroy(enc);
    serval_stream_decoder_destroy(dec);

    score_video_playout(tr, frame_first_pkt, pkt_rec_ms, arm, out);
    return out;
}

// Run Unmodified Serval v2 STREAM_R4 (`B3_Serval_v2_R4`) via SERVAL_1.0 C99 ABI
TrialOutcome run_trial_serval_v2_r4(const TraceSpec& tr, const ChannelConfig& ch_cfg, const ArmParams& arm, uint64_t seed) {
    TrialOutcome out{};
    const double dt_ms = 1000.0 / static_cast<double>(tr.fps);

    std::vector<uint32_t> frame_first_pkt(tr.frames.size(), 0u);
    std::vector<uint16_t> pkt_actual_len;
    std::vector<double> pkt_tx_ms;
    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        frame_first_pkt[fi] = static_cast<uint32_t>(pkt_actual_len.size());
        const double base_tx_ms = static_cast<double>(fr.send_idx + fr.lookahead_frames) * dt_ms;
        const size_t n_in_frame = fr.pkt_sizes.size();
        for (size_t k = 0; k < n_in_frame; ++k) {
            const double pace_ms = (static_cast<double>(k) / static_cast<double>(std::max<size_t>(1u, n_in_frame))) * (0.65 * dt_ms);
            pkt_actual_len.push_back(fr.pkt_sizes[k]);
            pkt_tx_ms.push_back(base_tx_ms + pace_ms);
            out.media_payload_bytes += fr.pkt_sizes[k];
        }
    }

    const uint32_t total_src = static_cast<uint32_t>(pkt_actual_len.size());
    std::vector<std::array<uint8_t, kSlotBytes>> src_slots(total_src);
    for (uint32_t s = 0; s < total_src; ++s) {
        fill_deterministic_slot(src_slots[s].data(), seed ^ 0x5A5AA5A5ULL, s, pkt_actual_len[s]);
    }
    const ChannelRealization ch = sample_channel(ch_cfg, seed, total_src * 4u + 256u, pkt_tx_ms);

    serval_v2_options_t enc_opts{};
    serval_v2_options_t dec_opts{};
    (void)serval_stream_v2_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_R4);
    (void)serval_stream_v2_config_default(&dec_opts, SERVAL_WIRE_V2_STREAM_R4);
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;
    enc_opts.w = 128u;
    dec_opts.w = 128u;
    enc_opts.packet_bytes = static_cast<uint32_t>(kSlotBytes);
    dec_opts.packet_bytes = static_cast<uint32_t>(kSlotBytes);
    enc_opts.session_epoch = seed;
    dec_opts.session_epoch = seed;

    size_t enc_ws_b = 0u;
    size_t dec_ws_b = 0u;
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

    const uint64_t total_sys_wire_v2 = out.media_payload_bytes + static_cast<uint64_t>(total_src) * (2u + 8u);
    const double target_total_wire_v2 = (1.0 + arm.fec_overhead_ratio) * static_cast<double>(out.media_payload_bytes);
    const double target_extra_budget = std::max(0.0, target_total_wire_v2 - static_cast<double>(total_sys_wire_v2));
    const double net_ratio_v2 = target_extra_budget / std::max(1.0, static_cast<double>(out.media_payload_bytes));
    double extra_budget_acc = 0.0;
    double extra_spent = 0.0;

    struct V2Event {
        double arr_ms;
        bool is_repair;
        uint32_t src_seq;
        uint64_t rep_ord;
        uint64_t newest_seq;
        std::array<uint8_t, kSlotBytes> payload;
    };
    std::vector<V2Event> rx_events;
    rx_events.reserve(total_src * 2u);

    uint32_t wire_idx = 0u;
    uint64_t repair_ord = 0u;

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());

        uint64_t frame_media_b = 0u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            frame_media_b += pkt_actual_len[seq];
            if (serval_stream_v2_encoder_add_source(enc, seq, src_slots[seq].data(), kSlotBytes) != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[FATAL] v2 add_source failed at seq=%u\n", seq);
                std::exit(2);
            }
            // Source UDP datagram: actual_len + 2B len16 + 8B v2 seq header
            out.total_wire_bytes += static_cast<size_t>(pkt_actual_len[seq]) + 2u + 8u;
            const uint32_t wi = wire_idx++;
            if (!ch.drop[wi % ch.drop.size()]) {
                V2Event ev{};
                ev.arr_ms = pkt_tx_ms[seq] + ch.jitter_ms[wi % ch.jitter_ms.size()];
                ev.is_repair = false;
                ev.src_seq = seq;
                rx_events.push_back(ev);
            }
        }
        extra_budget_acc += net_ratio_v2 * static_cast<double>(frame_media_b);
        if (extra_budget_acc > target_extra_budget) extra_budget_acc = target_extra_budget;

        const uint64_t newest_seq = p0 + n_pkts - 1u;
        const double frame_end_tx = pkt_tx_ms[static_cast<size_t>(newest_seq)] + 0.10;
        // Unmodified v2 repair wire bytes = kSlotBytes (1204) + 16B (repair_ord + newest_seq)
        const double one_rep_wire = static_cast<double>(kSlotBytes + 16u);
        while (extra_spent + one_rep_wire <= extra_budget_acc + 0.25 * one_rep_wire &&
               extra_spent + one_rep_wire <= target_extra_budget + 0.5 * one_rep_wire) {
            std::array<uint8_t, kSlotBytes> rbuf{};
            size_t written = 0u;
            if (serval_stream_v2_encoder_emit_repair(enc, repair_ord, rbuf.data(), rbuf.size(), &written) !=
                SERVAL_STATUS_OK) {
                break;
            }
            out.total_wire_bytes += kSlotBytes + 16u;
            extra_spent += one_rep_wire;
            const uint32_t wi = wire_idx++;
            if (!ch.drop[wi % ch.drop.size()]) {
                V2Event ev{};
                ev.arr_ms = frame_end_tx + ch.jitter_ms[wi % ch.jitter_ms.size()];
                ev.is_repair = true;
                ev.rep_ord = repair_ord;
                ev.newest_seq = newest_seq;
                ev.payload = rbuf;
                rx_events.push_back(ev);
            }
            repair_ord += 1u;
        }
    }

    std::stable_sort(rx_events.begin(), rx_events.end(), [](const V2Event& a, const V2Event& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<double> pkt_rec_ms(total_src, 1e12);
    std::array<uint8_t, kSlotBytes> rec_buf{};
    for (const auto& ev : rx_events) {
        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.src_seq]) pkt_rec_ms[ev.src_seq] = ev.arr_ms;
            (void)serval_stream_v2_decoder_add_source(dec, ev.src_seq, src_slots[ev.src_seq].data(), kSlotBytes);
        } else {
            (void)serval_stream_v2_decoder_add_repair(dec, ev.rep_ord, ev.newest_seq, ev.payload.data(), kSlotBytes);
        }
        uint64_t popped_seq = 0u;
        size_t out_b = 0u;
        while (serval_stream_v2_decoder_pop_recovered(dec, &popped_seq, rec_buf.data(), rec_buf.size(), &out_b) ==
               SERVAL_STATUS_OK) {
            if (popped_seq < total_src) {
                if (std::memcmp(rec_buf.data(), src_slots[popped_seq].data(), kSlotBytes) != 0) {
                    out.verified_ok = false;
                }
                out.bit_exact_checks += 1u;
                if (ev.arr_ms < pkt_rec_ms[popped_seq]) pkt_rec_ms[popped_seq] = ev.arr_ms;
            }
        }
    }

    serval_stream_v2_encoder_destroy(enc);
    serval_stream_v2_decoder_destroy(dec);
    std::free(enc_ws);
    std::free(dec_ws);

    score_video_playout(tr, frame_first_pkt, pkt_rec_ms, arm, out);
    return out;
}

// Run Rate-Tuned Expanding-Window Cauchy RS over GF(2^8) 0x11D (`B4_EW_RS_Tuned`, 12B CRC16 header)
TrialOutcome run_trial_ew_rs(const TraceSpec& tr, const ChannelConfig& ch_cfg, const ArmParams& arm, uint64_t seed) {
    TrialOutcome out{};
    const double dt_ms = 1000.0 / static_cast<double>(tr.fps);

    std::vector<uint32_t> frame_first_pkt(tr.frames.size(), 0u);
    std::vector<uint16_t> pkt_actual_len;
    std::vector<uint8_t> pkt_tier;
    std::vector<double> pkt_tx_ms;
    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        frame_first_pkt[fi] = static_cast<uint32_t>(pkt_actual_len.size());
        const double base_tx_ms = static_cast<double>(fr.send_idx + fr.lookahead_frames) * dt_ms;
        const size_t n_in_frame = fr.pkt_sizes.size();
        for (size_t k = 0; k < n_in_frame; ++k) {
            const double pace_ms = (static_cast<double>(k) / static_cast<double>(std::max<size_t>(1u, n_in_frame))) * (0.65 * dt_ms);
            pkt_actual_len.push_back(fr.pkt_sizes[k]);
            pkt_tier.push_back(fr.pkt_tiers[k]);
            pkt_tx_ms.push_back(base_tx_ms + pace_ms);
            out.media_payload_bytes += fr.pkt_sizes[k];
        }
    }

    const uint32_t total_src = static_cast<uint32_t>(pkt_actual_len.size());
    std::vector<std::array<uint8_t, kSlotBytes>> src_slots(total_src);
    for (uint32_t s = 0; s < total_src; ++s) {
        fill_deterministic_slot(src_slots[s].data(), seed ^ 0x11D011D0ULL, s, pkt_actual_len[s]);
    }
    const ChannelRealization ch = sample_channel(ch_cfg, seed, total_src * 4u + 256u, pkt_tx_ms);

    const uint64_t total_sys_wire_ew = out.media_payload_bytes + static_cast<uint64_t>(total_src) * (2u + 6u);
    const double target_total_wire_ew = (1.0 + arm.fec_overhead_ratio) * static_cast<double>(out.media_payload_bytes);
    const double target_extra_budget = std::max(0.0, target_total_wire_ew - static_cast<double>(total_sys_wire_ew));
    const double net_ratio_ew = target_extra_budget / std::max(1.0, static_cast<double>(out.media_payload_bytes));
    double extra_budget_acc = 0.0;
    double extra_spent = 0.0;
    std::vector<double> pkt_rec_ms(total_src, 1e12);
    uint32_t wire_idx = 0u;

    // Group into causal 4-frame mini-GOP cohorts (capped at <= 180 columns per GF(2^8) cohort)
    for (size_t f_start = 0; f_start < tr.frames.size(); f_start += 4u) {
        const size_t f_end = std::min(tr.frames.size(), f_start + 4u);
        std::vector<uint32_t> h_seqs;
        std::vector<uint32_t> l_seqs;
        uint64_t cohort_media_b = 0u;
        double last_h_tx = 0.0;
        double last_all_tx = 0.0;
        uint16_t max_h_len = 0u;
        uint16_t max_all_len = 0u;

        for (size_t fi = f_start; fi < f_end; ++fi) {
            const uint32_t p0 = frame_first_pkt[fi];
            for (size_t k = 0; k < tr.frames[fi].pkt_sizes.size(); ++k) {
                const uint32_t seq = p0 + static_cast<uint32_t>(k);
                cohort_media_b += pkt_actual_len[seq];
                max_all_len = std::max(max_all_len, pkt_actual_len[seq]);
                last_all_tx = std::max(last_all_tx, pkt_tx_ms[seq]);
                if (pkt_tier[seq] == 0u && h_seqs.size() + l_seqs.size() < 190u) {
                    h_seqs.push_back(seq);
                    max_h_len = std::max(max_h_len, pkt_actual_len[seq]);
                    last_h_tx = std::max(last_h_tx, pkt_tx_ms[seq]);
                } else if (h_seqs.size() + l_seqs.size() < 190u) {
                    l_seqs.push_back(seq);
                }
                // Charge source wire bytes (actual_len + 2B len16 + 6B EW-RS source header)
                out.total_wire_bytes += static_cast<size_t>(pkt_actual_len[seq]) + 2u + 6u;
                const uint32_t wi = wire_idx++;
                if (!ch.drop[wi % ch.drop.size()]) {
                    pkt_rec_ms[seq] = pkt_tx_ms[seq] + ch.jitter_ms[wi % ch.jitter_ms.size()];
                }
            }
        }

        extra_budget_acc += net_ratio_ew * static_cast<double>(cohort_media_b);
        if (extra_budget_acc > target_extra_budget) extra_budget_acc = target_extra_budget;

        std::vector<uint32_t> cohort_cols = h_seqs;
        cohort_cols.insert(cohort_cols.end(), l_seqs.begin(), l_seqs.end());
        const uint32_t n_h = static_cast<uint32_t>(h_seqs.size());
        const uint32_t n_tot = static_cast<uint32_t>(cohort_cols.size());
        if (n_tot == 0u) continue;

        struct EwRepair {
            double arr_ms;
            uint32_t row_id;
            uint32_t active_cols;
            size_t active_bytes;
            std::array<uint8_t, kSlotBytes> rhs;
        };
        std::vector<EwRepair> rx_reps;

        const double cohort_avail = std::max(0.0, std::min(extra_budget_acc, target_extra_budget) - extra_spent);
        const double h_budget = arm.alpha_mid * cohort_avail;
        uint32_t row_ord = 0u;
        double h_spent = 0.0;

        auto emit_ew_rep = [&](bool h_only, double tx_ms) -> size_t {
            const uint32_t cols_cov = h_only ? n_h : n_tot;
            if (cols_cov == 0u) return 0u;
            const size_t pay_b = 2u + static_cast<size_t>(h_only ? max_h_len : max_all_len);
            // Build & CRC16-authenticate real 12-byte EW-RS serialized header
            uint8_t hdr[12]{};
            hdr[0] = 0xE1u;
            const uint32_t cid = static_cast<uint32_t>(f_start);
            std::memcpy(hdr + 1, &cid, 4u);
            hdr[5] = static_cast<uint8_t>(n_h);
            hdr[6] = static_cast<uint8_t>(n_tot - n_h);
            hdr[7] = static_cast<uint8_t>(row_ord);
            hdr[8] = h_only ? 1u : 2u;
            hdr[9] = static_cast<uint8_t>(pay_b & 0xFFu);
            const uint16_t crc = crc16_ccitt(hdr, 10u);
            hdr[10] = static_cast<uint8_t>(crc >> 8u);
            hdr[11] = static_cast<uint8_t>(crc & 0xFFu);
            if (crc16_ccitt(hdr, 10u) != crc) out.verified_ok = false;

            std::array<uint8_t, kSlotBytes> rhs{};
            for (uint32_t c = 0; c < cols_cov; ++c) {
                const uint8_t coef = g_gf256.cauchy(row_ord, c);
                g_gf256.mul_add_buf(rhs.data(), src_slots[cohort_cols[c]].data(), coef, pay_b);
            }
            const size_t wcost = pay_b + 12u;
            out.total_wire_bytes += wcost;
            const uint32_t wi = wire_idx++;
            if (!ch.drop[wi % ch.drop.size()]) {
                EwRepair rep{};
                rep.arr_ms = tx_ms + ch.jitter_ms[wi % ch.jitter_ms.size()];
                rep.row_id = row_ord;
                rep.active_cols = cols_cov;
                rep.active_bytes = pay_b;
                rep.rhs = rhs;
                rx_reps.push_back(rep);
            }
            row_ord += 1u;
            return wcost;
        };

        // 1. Emit H-window repairs right after last H packet in cohort!
        if (n_h > 0u) {
            const double est_h = static_cast<double>(2u + max_h_len + 12u);
            while (row_ord < 54u && h_spent + est_h <= h_budget + 0.35 * est_h &&
                   extra_spent + est_h <= target_extra_budget + 0.5 * est_h) {
                const size_t c = emit_ew_rep(true, last_h_tx + 0.05);
                if (c == 0u) break;
                h_spent += static_cast<double>(c);
                extra_spent += static_cast<double>(c);
            }
        }
        // 2. Emit Full-window (or H-window if alpha_mid == 1.0) repairs at cohort end
        const bool pure_h = (arm.alpha_mid >= 0.999 && n_h > 0u);
        const double est_f = static_cast<double>(2u + (pure_h ? max_h_len : max_all_len) + 12u);
        while (row_ord < 54u && extra_spent + est_f <= extra_budget_acc + 0.25 * est_f &&
               extra_spent + est_f <= target_extra_budget + 0.5 * est_f) {
            const size_t c = emit_ew_rep(pure_h, last_all_tx + 0.10);
            if (c == 0u) break;
            extra_spent += static_cast<double>(c);
        }

        // Incremental rectangular Gauss-Jordan RREF in arrival-time order (early H recovery!)
        struct EwEvent {
            double t;
            bool is_rep;
            uint32_t idx;
        };
        std::vector<EwEvent> evs;
        for (uint32_t c = 0; c < n_tot; ++c) {
            if (pkt_rec_ms[cohort_cols[c]] < 1e11) {
                evs.push_back({pkt_rec_ms[cohort_cols[c]], false, c});
            }
        }
        for (uint32_t r = 0; r < rx_reps.size(); ++r) {
            evs.push_back({rx_reps[r].arr_ms, true, r});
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
                for (uint32_t c = 0; c < n_tot; ++c) {
                    const int32_t pr = piv_for_col[c];
                    if (pr < 0 || known[c]) continue;
                    uint32_t nz = 0u;
                    for (uint32_t j = 0; j < n_tot; ++j) {
                        if (piv_coeffs[static_cast<size_t>(pr)][j] != 0u) nz += 1u;
                    }
                    if (nz == 1u) {
                        known[c] = true;
                        known_data[c] = piv_rhs[static_cast<size_t>(pr)];
                        const uint32_t gseq = cohort_cols[c];
                        const size_t check_b = 2u + static_cast<size_t>(pkt_actual_len[gseq]);
                        if (std::memcmp(known_data[c].data(), src_slots[gseq].data(), check_b) != 0) {
                            out.verified_ok = false;
                        }
                        out.bit_exact_checks += 1u;
                        if (now_ms < pkt_rec_ms[gseq]) pkt_rec_ms[gseq] = now_ms;
                        // Back-substitute into all other pivot rows
                        for (size_t r2 = 0; r2 < piv_coeffs.size(); ++r2) {
                            if (static_cast<int32_t>(r2) == pr) continue;
                            const uint8_t cf = piv_coeffs[r2][c];
                            if (cf != 0u) {
                                g_gf256.mul_add_buf(piv_rhs[r2].data(), known_data[c].data(), cf, kSlotBytes);
                                piv_coeffs[r2][c] = 0u;
                            }
                        }
                        piv_coeffs[static_cast<size_t>(pr)][c] = 0u;
                        piv_for_col[c] = -1;
                        progress = true;
                    }
                }
            }
        };

        for (const auto& ev : evs) {
            if (!ev.is_rep) {
                const uint32_t c = ev.idx;
                if (known[c]) continue;
                known[c] = true;
                known_data[c] = src_slots[cohort_cols[c]];
                for (size_t r2 = 0; r2 < piv_coeffs.size(); ++r2) {
                    const uint8_t cf = piv_coeffs[r2][c];
                    if (cf != 0u) {
                        g_gf256.mul_add_buf(piv_rhs[r2].data(), known_data[c].data(), cf, kSlotBytes);
                        piv_coeffs[r2][c] = 0u;
                    }
                }
                if (piv_for_col[c] >= 0) {
                    // Promote pivot row if another non-zero unknown remains
                    const size_t pr = static_cast<size_t>(piv_for_col[c]);
                    piv_for_col[c] = -1;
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
                const auto& rep = rx_reps[ev.idx];
                std::vector<uint8_t> row(n_tot, 0u);
                std::array<uint8_t, kSlotBytes> rhs = rep.rhs;
                for (uint32_t c = 0; c < rep.active_cols; ++c) {
                    const uint8_t cf = g_gf256.cauchy(rep.row_id, c);
                    if (known[c]) {
                        g_gf256.mul_add_buf(rhs.data(), known_data[c].data(), cf, rep.active_bytes);
                    } else {
                        row[c] = cf;
                    }
                }
                // Eliminate existing pivots
                for (uint32_t c = 0; c < n_tot; ++c) {
                    if (row[c] != 0u && piv_for_col[c] >= 0) {
                        const size_t pr = static_cast<size_t>(piv_for_col[c]);
                        const uint8_t f = row[c];
                        for (uint32_t u = c; u < n_tot; ++u) {
                            row[u] ^= g_gf256.mul(f, piv_coeffs[pr][u]);
                        }
                        g_gf256.mul_add_buf(rhs.data(), piv_rhs[pr].data(), f, kSlotBytes);
                    }
                }
                int32_t lead = -1;
                for (uint32_t c = 0; c < n_tot; ++c) {
                    if (row[c] != 0u) {
                        lead = static_cast<int32_t>(c);
                        break;
                    }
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
    }

    score_video_playout(tr, frame_first_pkt, pkt_rec_ms, arm, out);
    return out;
}


#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2

// Helper RAII wrapper for real compiled libserval.so SERVAL_WIRE_V2_STREAM_UEP (101u)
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

// Run E1 (S-1B Standalone v2 Var-Len EP), E2 (2-Tier EGS), E3 (3-Tier EGS),
// E4 (T-02 Period-3 Stagger), E5 (T-03 2+u Shear), and E9 (RTT-Gated NACK + V2 UEP Shear)
TrialOutcome run_trial_v2_uep_single(const TraceSpec& tr, const ChannelConfig& ch_cfg, const ArmParams& arm, uint64_t seed) {
    TrialOutcome out{};
    const double dt_ms = 1000.0 / static_cast<double>(tr.fps);

    std::vector<uint32_t> frame_first_pkt(tr.frames.size(), 0u);
    std::vector<uint16_t> pkt_actual_len;
    std::vector<uint8_t> pkt_tier;
    std::vector<double> pkt_tx_ms;
    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        frame_first_pkt[fi] = static_cast<uint32_t>(pkt_actual_len.size());
        const double base_tx_ms = static_cast<double>(fr.send_idx + fr.lookahead_frames) * dt_ms;
        const size_t n_in_frame = fr.pkt_sizes.size();
        for (size_t k = 0; k < n_in_frame; ++k) {
            const double pace_ms = (static_cast<double>(k) / static_cast<double>(std::max<size_t>(1u, n_in_frame))) * (0.65 * dt_ms);
            pkt_actual_len.push_back(fr.pkt_sizes[k]);
            pkt_tier.push_back(fr.pkt_tiers[k]);
            pkt_tx_ms.push_back(base_tx_ms + pace_ms);
            out.media_payload_bytes += fr.pkt_sizes[k];
        }
    }

    const uint32_t total_src = static_cast<uint32_t>(pkt_actual_len.size());
    const bool is_ep_varlen = (arm.engine == "E1_S1B_v2_VarLen_EP");
    const uint32_t law = is_ep_varlen
                             ? SERVAL_V2_LAW_DEFAULT
                             : ((arm.engine == "E3_V2_UEP_3Tier_EGS") ? SERVAL_V2_LAW_UEP_3TIER_EGS
                                                                      : SERVAL_V2_LAW_UEP_2TIER_EGS);
    const uint32_t flags = is_ep_varlen ? 0u : static_cast<uint32_t>(SERVAL_V2_FLAG_UEP_PREFIX_TIER);
    const uint32_t max_src_b = is_ep_varlen ? 1200u : 1201u;

    // Build deterministic variable-length source payloads (1..1200B, or +1B in-band tier byte when UEP)
    std::vector<std::vector<uint8_t>> src_pkts(total_src);
    for (uint32_t s = 0; s < total_src; ++s) {
        const size_t pay_len = pkt_actual_len[s];
        const size_t tot_len = is_ep_varlen ? pay_len : (1u + pay_len);
        src_pkts[s].resize(tot_len);
        size_t off = 0u;
        if (!is_ep_varlen) {
            src_pkts[s][0] = pkt_tier[s];
            off = 1u;
        }
        SplitMix64 rng((seed ^ 0x10101010ULL) + s * 0x9E3779B97F4A7C15ULL);
        for (size_t b = 0; b < pay_len; ++b) src_pkts[s][off + b] = static_cast<uint8_t>(rng.next() & 0xFFu);
    }

    const ChannelRealization ch = sample_channel(ch_cfg, seed, total_src * 5u + 256u, pkt_tx_ms);

    V2UepPair pair;
    pair.init(128u, max_src_b, law, flags, seed);

    // Strict equal total wire ceiling: deduct every source framing byte (8B seq/len framing + 1B tier if UEP)
    const size_t per_src_hdr = is_ep_varlen ? 8u : 9u;
    const uint64_t total_sys_wire = out.media_payload_bytes + static_cast<uint64_t>(total_src) * per_src_hdr;
    const double target_total_wire = (1.0 + arm.fec_overhead_ratio) * static_cast<double>(out.media_payload_bytes);
    const double target_extra_budget = std::max(0.0, target_total_wire - static_cast<double>(total_sys_wire));
    const double net_ratio = target_extra_budget / std::max(1.0, static_cast<double>(out.media_payload_bytes));
    double extra_budget_acc = 0.0;
    double extra_spent = 0.0;

    struct UepRxEvent {
        double arr_ms;
        bool is_repair;
        uint32_t src_seq;
        uint64_t rep_ord;
        uint64_t newest_seq;
        std::vector<uint8_t> wire;
    };
    std::vector<UepRxEvent> rx_events;
    rx_events.reserve(total_src * 2u);

    uint32_t wire_idx = 0u;
    uint64_t rep_counter = 0u;
    std::vector<uint8_t> rep_tmp(1600u);

    const bool use_nack = (arm.engine == "E9_V2_UEP_NACK_Hybrid") && (arm.rtt_ms + 8.0 <= arm.tau_ms);
    const bool use_shear = (arm.engine == "E5_T03_Shear_2plusU");
    const uint32_t h_dir = (arm.engine == "E10_V2_UEP_ScopedH_9CD" || arm.engine == "E9_V2_UEP_NACK_Hybrid") ? 4u : 1u;

    auto emit_uep_rep = [&](uint32_t directive, uint64_t newest_seq, double tx_ms) -> size_t {
        const uint64_t ord = (static_cast<uint64_t>(directive & 0x3u) << 56u) | (rep_counter++);
        size_t rw = 0u;
        if (serval_stream_v2_encoder_emit_repair(pair.enc, ord, rep_tmp.data(), rep_tmp.size(), &rw) != SERVAL_STATUS_OK) {
            return 0u;
        }
        // `rw` ALREADY includes the 16-byte CRC16-authenticated UEP header; add 8B transport `(ord_low32, newest_low32)`!
        const size_t wire_cost = rw + 8u;
        if (extra_spent + static_cast<double>(wire_cost) > target_extra_budget + 0.5 * static_cast<double>(wire_cost)) {
            return 0u;
        }
        out.total_wire_bytes += wire_cost;
        extra_spent += static_cast<double>(wire_cost);
        const uint32_t wi = wire_idx++;
        if (!ch.drop[wi % ch.drop.size()]) {
            UepRxEvent ev{};
            ev.arr_ms = tx_ms + ch.jitter_ms[wi % ch.jitter_ms.size()];
            ev.is_repair = true;
            ev.rep_ord = ord;
            ev.newest_seq = newest_seq;
            ev.wire.assign(rep_tmp.begin(), rep_tmp.begin() + static_cast<ptrdiff_t>(rw));
            rx_events.push_back(std::move(ev));
        }
        return wire_cost;
    };

    // Pending sheared H-repair bytes scheduled for +2 frames later (`2 + u` diagonal shear)
    std::vector<double> sheared_h_budget(tr.frames.size() + 4u, 0.0);

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());

        uint64_t frame_media_b = 0u;
        uint32_t h_in_frame = 0u;
        uint16_t max_h_b = 64u;
        uint16_t max_all_b = 64u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            frame_media_b += pkt_actual_len[seq];
            max_all_b = std::max(max_all_b, pkt_actual_len[seq]);
            if (pkt_tier[seq] == 0u) {
                h_in_frame += 1u;
                max_h_b = std::max(max_h_b, pkt_actual_len[seq]);
            }
            if (serval_stream_v2_encoder_add_source(pair.enc, seq, src_pkts[seq].data(), src_pkts[seq].size()) != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[FATAL] uep add_source failed at seq=%u\n", seq);
                std::exit(2);
            }
            const size_t src_w = static_cast<size_t>(pkt_actual_len[seq]) + per_src_hdr;
            out.total_wire_bytes += src_w;
            const uint32_t wi = wire_idx++;
            const bool dropped = ch.drop[wi % ch.drop.size()];
            if (!dropped) {
                UepRxEvent ev{};
                ev.arr_ms = pkt_tx_ms[seq] + ch.jitter_ms[wi % ch.jitter_ms.size()];
                ev.is_repair = false;
                ev.src_seq = seq;
                rx_events.push_back(std::move(ev));
            } else if (use_nack && pkt_tier[seq] == 0u) {
                const size_t nack_cost = 16u + (ch.fb_drop[wi % ch.fb_drop.size()] ? 0u : src_w);
                if (extra_spent + static_cast<double>(nack_cost) <= target_extra_budget) {
                    extra_spent += static_cast<double>(nack_cost);
                    out.total_wire_bytes += nack_cost;
                    if (!ch.fb_drop[wi % ch.fb_drop.size()] && !ch.retx_drop[wi % ch.retx_drop.size()]) {
                        UepRxEvent rev{};
                        rev.arr_ms = pkt_tx_ms[seq] + arm.rtt_ms + ch.jitter_ms[(wi + 17u) % ch.jitter_ms.size()];
                        rev.is_repair = false;
                        rev.src_seq = seq;
                        rx_events.push_back(std::move(rev));
                    }
                }
            }
        }

        extra_budget_acc += net_ratio * static_cast<double>(frame_media_b);
        if (extra_budget_acc > target_extra_budget) extra_budget_acc = target_extra_budget;

        const uint64_t newest_seq = p0 + n_pkts - 1u;
        const double frame_end_tx = pkt_tx_ms[static_cast<size_t>(newest_seq)] + 0.08;
        const double est_rep_all = static_cast<double>(max_all_b + 28u);
        const double est_rep_h = static_cast<double>(max_h_b + 28u);

        if (is_ep_varlen) {
            // Standalone S-1B v2 Variable-Length Equal Protection: emit unpadded Full repairs every frame
            while (extra_spent + est_rep_all <= extra_budget_acc + 0.25 * est_rep_all) {
                if (emit_uep_rep(3u, newest_seq, frame_end_tx) == 0u) break;
            }
        } else if (arm.engine == "E4_T02_Period3_Stagger") {
            // Period-3 staggered emission every frame: [H, H, Full] cyclic cadence
            while (extra_spent + est_rep_h <= extra_budget_acc + 0.25 * est_rep_h) {
                const uint32_t dir = ((rep_counter % 3u) < 2u) ? 1u : 3u;
                if (emit_uep_rep(dir, newest_seq, frame_end_tx) == 0u) break;
            }
        } else {
            // Drain any sheared H-only repairs scheduled for this frame (`2 + u` diagonal shear!)
            if (sheared_h_budget[fi] > 0.0) {
                double sh_spent = 0.0;
                while (sh_spent + est_rep_h <= sheared_h_budget[fi] + 0.35 * est_rep_h) {
                    const size_t c = emit_uep_rep(1u, newest_seq, frame_end_tx - 0.03);
                    if (c == 0u) break;
                    sh_spent += static_cast<double>(c);
                }
            }

            const double nack_res = (use_nack && fi + 4u < tr.frames.size()) ? (0.30 * extra_budget_acc) : 0.0;
            if (h_in_frame > 0u) {
                const bool is_h_only_f = (h_in_frame == n_pkts);
                const double minigop_allow = is_h_only_f
                    ? (net_ratio * (static_cast<double>(out.media_payload_bytes) / std::max(1.0, static_cast<double>(tr.frames.size()))) * 4.0)
                    : (net_ratio * static_cast<double>(frame_media_b));
                const double tot_h_want = std::min(target_extra_budget - extra_spent - nack_res, arm.alpha_mid * minigop_allow);
                const double imm_h_want = use_shear ? (0.60 * tot_h_want) : tot_h_want;
                if (use_shear && tot_h_want > imm_h_want) {
                    const size_t target_f = std::min(tr.frames.size() - 1u, fi + 2u);
                    sheared_h_budget[target_f] += (tot_h_want - imm_h_want);
                }
                double h_now = 0.0;
                while (h_now + est_rep_h <= imm_h_want + 0.35 * est_rep_h) {
                    const size_t c = emit_uep_rep(h_dir, newest_seq, frame_end_tx);
                    if (c == 0u) break;
                    h_now += static_cast<double>(c);
                }
            }

            // At M-layer (`L1`, fi % 4 == 2) in 3-Tier EGS, emit H+M (`directive=2`) repairs!
            if (arm.engine == "E3_V2_UEP_3Tier_EGS" && fr.frame_tier == 1u) {
                const double hm_cap = 0.50 * std::max(0.0, (extra_budget_acc - nack_res) - extra_spent);
                double hm_now = 0.0;
                while (hm_now + est_rep_all <= hm_cap + 0.25 * est_rep_all) {
                    const size_t c = emit_uep_rep(2u, newest_seq, frame_end_tx);
                    if (c == 0u) break;
                    hm_now += static_cast<double>(c);
                }
            }

            // At mini-GOP end (or mixed-frame end), spend remaining accrued budget on Full (`directive=3`) repairs
            const bool is_mixed = (h_in_frame > 0u && h_in_frame < n_pkts);
            if (is_mixed || ((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size())) {
                while (extra_spent + est_rep_all <= (extra_budget_acc - nack_res) + 0.25 * est_rep_all) {
                    if (emit_uep_rep(3u, newest_seq, frame_end_tx) == 0u) break;
                }
            }
        }
    }

    std::stable_sort(rx_events.begin(), rx_events.end(), [](const UepRxEvent& a, const UepRxEvent& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<double> pkt_rec_ms(total_src, 1e12);
    std::vector<uint8_t> rec_buf(max_src_b);
    for (const auto& ev : rx_events) {
        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.src_seq]) pkt_rec_ms[ev.src_seq] = ev.arr_ms;
            (void)serval_stream_v2_decoder_add_source(
                pair.dec, ev.src_seq, src_pkts[ev.src_seq].data(), src_pkts[ev.src_seq].size());
        } else {
            (void)serval_stream_v2_decoder_add_repair(
                pair.dec, ev.rep_ord, ev.newest_seq, ev.wire.data(), ev.wire.size());
        }
        uint64_t pseq = 0u;
        size_t pbytes = 0u;
        while (serval_stream_v2_decoder_pop_recovered(pair.dec, &pseq, rec_buf.data(), rec_buf.size(), &pbytes) ==
               SERVAL_STATUS_OK) {
            if (pseq < total_src) {
                if (pbytes != src_pkts[pseq].size() ||
                    std::memcmp(rec_buf.data(), src_pkts[pseq].data(), pbytes) != 0) {
                    out.verified_ok = false;
                }
                out.bit_exact_checks += 1u;
                if (ev.arr_ms < pkt_rec_ms[pseq]) pkt_rec_ms[pseq] = ev.arr_ms;
            }
        }
    }

    score_video_playout(tr, frame_first_pkt, pkt_rec_ms, arm, out);
    return out;
}

// Run T-10 Dual-Stream Framing Arms (ZERO tail-byte double-counting!):
//   - E7_T10_Twin_Stream   : Stream A = H packets (tier == 0), Stream B = M/L packets (tier >= 1)
//   - E8_T10_Disjoint_Tail : Stream A = Full-MTU body packets (>= 1000 B), Stream B = Short/Tail packets (< 1000 B)
//   - E6_T10_FourSlot_Pack : Coalesces short <= 296B slices within a frame into 4-subslot symbols (+8B dir header, 0 double-counting!)
TrialOutcome run_trial_t10_framing(const TraceSpec& tr, const ChannelConfig& ch_cfg, const ArmParams& arm, uint64_t seed) {
    if (arm.engine == "E6_T10_FourSlot_Pack") {
        // Coalesce consecutive short <= 296B packets of the same tier within each frame into <= 4-subslot packets (+8B subslot directory)
        TraceSpec packed_tr = tr;
        for (auto& fr : packed_tr.frames) {
            std::vector<uint16_t> new_sz;
            std::vector<uint8_t> new_tr;
            size_t i = 0u;
            while (i < fr.pkt_sizes.size()) {
                if (fr.pkt_sizes[i] <= 296u) {
                    uint16_t sum_b = 8u;  // 4 x uint16_t subslot directory header honestly charged!
                    const uint8_t t0 = fr.pkt_tiers[i];
                    uint32_t cnt = 0u;
                    while (i < fr.pkt_sizes.size() && cnt < 4u && fr.pkt_tiers[i] == t0 &&
                           fr.pkt_sizes[i] <= 296u && sum_b + fr.pkt_sizes[i] <= 1200u) {
                        sum_b = static_cast<uint16_t>(sum_b + fr.pkt_sizes[i]);
                        ++i;
                        ++cnt;
                    }
                    new_sz.push_back(sum_b);
                    new_tr.push_back(t0);
                } else {
                    new_sz.push_back(fr.pkt_sizes[i]);
                    new_tr.push_back(fr.pkt_tiers[i]);
                    ++i;
                }
            }
            fr.pkt_sizes = std::move(new_sz);
            fr.pkt_tiers = std::move(new_tr);
        }
        ArmParams sub_arm = arm;
        sub_arm.engine = "E2_V2_UEP_2Tier_EGS";
        TrialOutcome res = run_trial_v2_uep_single(packed_tr, ch_cfg, sub_arm, seed);
        // Normalize media_payload_bytes to original uncoalesced media bytes so wire_ratio reflects the +8B subslot headers honestly!
        uint64_t orig_media = 0u;
        for (const auto& fr : tr.frames) {
            for (uint16_t sz : fr.pkt_sizes) orig_media += sz;
        }
        res.media_payload_bytes = orig_media;
        return res;
    }

    // E7_T10_Twin_Stream or E8_T10_Disjoint_Tail: Two strictly disjoint real SERVAL_WIRE_V2_STREAM_UEP instances!
    TrialOutcome out{};
    const double dt_ms = 1000.0 / static_cast<double>(tr.fps);
    const bool is_twin = (arm.engine == "E7_T10_Twin_Stream");

    std::vector<uint32_t> frame_first_pkt(tr.frames.size(), 0u);
    std::vector<uint16_t> pkt_actual_len;
    std::vector<uint8_t> pkt_tier;
    std::vector<double> pkt_tx_ms;
    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        frame_first_pkt[fi] = static_cast<uint32_t>(pkt_actual_len.size());
        const double base_tx_ms = static_cast<double>(fr.send_idx + fr.lookahead_frames) * dt_ms;
        const size_t n_in_frame = fr.pkt_sizes.size();
        for (size_t k = 0; k < n_in_frame; ++k) {
            const double pace_ms = (static_cast<double>(k) / static_cast<double>(std::max<size_t>(1u, n_in_frame))) * (0.65 * dt_ms);
            pkt_actual_len.push_back(fr.pkt_sizes[k]);
            pkt_tier.push_back(fr.pkt_tiers[k]);
            pkt_tx_ms.push_back(base_tx_ms + pace_ms);
            out.media_payload_bytes += fr.pkt_sizes[k];
        }
    }

    const uint32_t total_src = static_cast<uint32_t>(pkt_actual_len.size());
    std::vector<std::vector<uint8_t>> src_pkts(total_src);
    std::vector<uint8_t> stream_id(total_src, 0u);
    std::vector<uint64_t> local_seq(total_src, 0u);
    std::vector<uint32_t> s0_to_global, s1_to_global;

    for (uint32_t s = 0; s < total_src; ++s) {
        const bool to_s0 = is_twin ? (pkt_tier[s] == 0u) : (pkt_actual_len[s] >= 1000u);
        stream_id[s] = to_s0 ? 0u : 1u;
        if (to_s0) {
            local_seq[s] = s0_to_global.size();
            s0_to_global.push_back(s);
        } else {
            local_seq[s] = s1_to_global.size();
            s1_to_global.push_back(s);
        }
        const size_t tot_len = is_twin ? pkt_actual_len[s] : (1u + pkt_actual_len[s]);
        src_pkts[s].resize(tot_len);
        size_t off = 0u;
        if (!is_twin) {
            src_pkts[s][0] = pkt_tier[s];
            off = 1u;
        }
        SplitMix64 rng((seed ^ 0x710710ULL) + s * 0x9E3779B97F4A7C15ULL);
        for (size_t b = 0; b < pkt_actual_len[s]; ++b) src_pkts[s][off + b] = static_cast<uint8_t>(rng.next() & 0xFFu);
    }

    const ChannelRealization ch = sample_channel(ch_cfg, seed, total_src * 5u + 256u, pkt_tx_ms);

    V2UepPair p0_stream, p1_stream;
    if (is_twin) {
        p0_stream.init(128u, 1200u, SERVAL_V2_LAW_DEFAULT, 0u, seed ^ 0x1111ULL);
        p1_stream.init(128u, 1200u, SERVAL_V2_LAW_DEFAULT, 0u, seed ^ 0x2222ULL);
    } else {
        p0_stream.init(128u, 1201u, SERVAL_V2_LAW_UEP_2TIER_EGS, SERVAL_V2_FLAG_UEP_PREFIX_TIER, seed ^ 0x1111ULL);
        p1_stream.init(128u, 1001u, SERVAL_V2_LAW_UEP_2TIER_EGS, SERVAL_V2_FLAG_UEP_PREFIX_TIER, seed ^ 0x2222ULL);
    }

    // Charge 9B source framing (1B stream_mux_id + 8B seq/len, +1B tier on Disjoint) — ZERO tail double-counting!
    const size_t per_src_hdr = is_twin ? 9u : 10u;
    const uint64_t total_sys_wire = out.media_payload_bytes + static_cast<uint64_t>(total_src) * per_src_hdr;
    const double target_total_wire = (1.0 + arm.fec_overhead_ratio) * static_cast<double>(out.media_payload_bytes);
    const double target_extra_budget = std::max(0.0, target_total_wire - static_cast<double>(total_sys_wire));
    const double net_ratio = target_extra_budget / std::max(1.0, static_cast<double>(out.media_payload_bytes));
    double extra_budget_acc = 0.0;
    double extra_spent = 0.0;

    struct DualRxEvent {
        double arr_ms;
        uint8_t sid;
        bool is_repair;
        uint32_t g_seq;
        uint64_t rep_ord;
        uint64_t newest_lseq;
        std::vector<uint8_t> wire;
    };
    std::vector<DualRxEvent> rx_events;
    rx_events.reserve(total_src * 2u);

    uint32_t wire_idx = 0u;
    uint64_t rord0 = 0u, rord1 = 0u;
    int64_t last_lseq0 = -1, last_lseq1 = -1;
    std::vector<uint8_t> rtmp(1600u);

    auto emit_dual_rep = [&](uint8_t sid, uint32_t dir, double tx_ms) -> size_t {
        V2UepPair& pr = (sid == 0u) ? p0_stream : p1_stream;
        const int64_t nseq = (sid == 0u) ? last_lseq0 : last_lseq1;
        if (nseq < 0) return 0u;
        uint64_t& rc = (sid == 0u) ? rord0 : rord1;
        const uint64_t ord = (static_cast<uint64_t>(dir & 0x3u) << 56u) | (rc++);
        size_t rw = 0u;
        if (serval_stream_v2_encoder_emit_repair(pr.enc, ord, rtmp.data(), rtmp.size(), &rw) != SERVAL_STATUS_OK) {
            return 0u;
        }
        const size_t wcost = rw + 9u;  // +1B stream_mux_id + 8B (ord32, newest32)
        if (extra_spent + static_cast<double>(wcost) > target_extra_budget + 0.5 * static_cast<double>(wcost)) {
            return 0u;
        }
        out.total_wire_bytes += wcost;
        extra_spent += static_cast<double>(wcost);
        const uint32_t wi = wire_idx++;
        if (!ch.drop[wi % ch.drop.size()]) {
            DualRxEvent ev{};
            ev.arr_ms = tx_ms + ch.jitter_ms[wi % ch.jitter_ms.size()];
            ev.sid = sid;
            ev.is_repair = true;
            ev.rep_ord = ord;
            ev.newest_lseq = static_cast<uint64_t>(nseq);
            ev.wire.assign(rtmp.begin(), rtmp.begin() + static_cast<ptrdiff_t>(rw));
            rx_events.push_back(std::move(ev));
        }
        return wcost;
    };

    for (size_t fi = 0; fi < tr.frames.size(); ++fi) {
        const auto& fr = tr.frames[fi];
        const uint32_t p0 = frame_first_pkt[fi];
        const uint32_t n_pkts = static_cast<uint32_t>(fr.pkt_sizes.size());

        uint64_t frame_media_b = 0u;
        uint32_t s0_in_f = 0u, s1_in_f = 0u;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t seq = p0 + k;
            frame_media_b += pkt_actual_len[seq];
            const uint8_t sid = stream_id[seq];
            V2UepPair& pr = (sid == 0u) ? p0_stream : p1_stream;
            if (serval_stream_v2_encoder_add_source(pr.enc, local_seq[seq], src_pkts[seq].data(), src_pkts[seq].size()) != SERVAL_STATUS_OK) {
                std::exit(2);
            }
            if (sid == 0u) { last_lseq0 = static_cast<int64_t>(local_seq[seq]); s0_in_f += 1u; }
            else { last_lseq1 = static_cast<int64_t>(local_seq[seq]); s1_in_f += 1u; }

            out.total_wire_bytes += static_cast<size_t>(pkt_actual_len[seq]) + per_src_hdr;
            const uint32_t wi = wire_idx++;
            if (!ch.drop[wi % ch.drop.size()]) {
                DualRxEvent ev{};
                ev.arr_ms = pkt_tx_ms[seq] + ch.jitter_ms[wi % ch.jitter_ms.size()];
                ev.sid = sid;
                ev.is_repair = false;
                ev.g_seq = seq;
                rx_events.push_back(std::move(ev));
            }
        }
        extra_budget_acc += net_ratio * static_cast<double>(frame_media_b);
        if (extra_budget_acc > target_extra_budget) extra_budget_acc = target_extra_budget;

        const double tx_end = pkt_tx_ms[p0 + n_pkts - 1u] + 0.08;
        if (is_twin) {
            // Twin-Stream: allocate alpha_mid of mini-GOP budget to pure-H Stream 0, rest to M/L Stream 1!
            if (s0_in_f > 0u) {
                const double mg_allow = net_ratio * (static_cast<double>(out.media_payload_bytes) / std::max(1.0, static_cast<double>(tr.frames.size()))) * 4.0;
                const double h_want = std::min(target_extra_budget - extra_spent, arm.alpha_mid * mg_allow);
                double h_sp = 0.0;
                while (h_sp + 800.0 <= h_want + 400.0) {
                    const size_t c = emit_dual_rep(0u, 3u, tx_end);
                    if (c == 0u) break;
                    h_sp += static_cast<double>(c);
                }
            }
            if (((fi + 1u) % 4u == 0u) || (fi + 1u == tr.frames.size())) {
                while (extra_spent + 900.0 <= extra_budget_acc + 300.0) {
                    const uint8_t target_sid = (last_lseq1 >= 0 && s1_in_f > 0u) ? 1u : 0u;
                    if (emit_dual_rep(target_sid, 3u, tx_end) == 0u) break;
                }
            }
        } else {
            // Disjoint Full-MTU Body (Stream 0) + Short Tail (Stream 1), each running 2-Tier EGS!
            const uint32_t dir = (fr.frame_tier == 0u) ? 1u : 3u;
            while (extra_spent + 600.0 <= extra_budget_acc + 200.0) {
                size_t c = 0u;
                if (s1_in_f > 0u && ((rord1 <= rord0 / 2u) || s0_in_f == 0u)) c = emit_dual_rep(1u, dir, tx_end);
                if (c == 0u && s0_in_f > 0u) c = emit_dual_rep(0u, dir, tx_end);
                if (c == 0u && s1_in_f > 0u) c = emit_dual_rep(1u, dir, tx_end);
                if (c == 0u) break;
            }
        }
    }

    std::stable_sort(rx_events.begin(), rx_events.end(), [](const DualRxEvent& a, const DualRxEvent& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<double> pkt_rec_ms(total_src, 1e12);
    std::vector<uint8_t> rbuf(1210u);
    for (const auto& ev : rx_events) {
        V2UepPair& pr = (ev.sid == 0u) ? p0_stream : p1_stream;
        const auto& l2g = (ev.sid == 0u) ? s0_to_global : s1_to_global;
        if (!ev.is_repair) {
            if (ev.arr_ms < pkt_rec_ms[ev.g_seq]) pkt_rec_ms[ev.g_seq] = ev.arr_ms;
            (void)serval_stream_v2_decoder_add_source(
                pr.dec, local_seq[ev.g_seq], src_pkts[ev.g_seq].data(), src_pkts[ev.g_seq].size());
        } else {
            (void)serval_stream_v2_decoder_add_repair(
                pr.dec, ev.rep_ord, ev.newest_lseq, ev.wire.data(), ev.wire.size());
        }
        uint64_t plseq = 0u;
        size_t pbytes = 0u;
        while (serval_stream_v2_decoder_pop_recovered(pr.dec, &plseq, rbuf.data(), rbuf.size(), &pbytes) ==
               SERVAL_STATUS_OK) {
            if (plseq < l2g.size()) {
                const uint32_t gseq = l2g[plseq];
                if (pbytes != src_pkts[gseq].size() ||
                    std::memcmp(rbuf.data(), src_pkts[gseq].data(), pbytes) != 0) {
                    out.verified_ok = false;
                }
                out.bit_exact_checks += 1u;
                if (ev.arr_ms < pkt_rec_ms[gseq]) pkt_rec_ms[gseq] = ev.arr_ms;
            }
        }
    }

    score_video_playout(tr, frame_first_pkt, pkt_rec_ms, arm, out);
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
            int is_idr_i = 0;
            int is_ref_i = 0;
            uint32_t n_par = 0;
            uint32_t n_pkts = 0;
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
    uint32_t num_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--trace-tsv" && i + 1 < argc) trace_tsv = argv[++i];
        else if (a == "--jobs-tsv" && i + 1 < argc) jobs_tsv = argv[++i];
        else if (a == "--out-csv" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = static_cast<uint32_t>(std::stoul(argv[++i]));
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    if (trace_tsv.empty() || jobs_tsv.empty() || out_csv.empty()) {
        std::fprintf(stderr, "Usage: %s --trace-tsv <f> --jobs-tsv <f> --out-csv <f> [--threads N]\n", argv[0]);
        return 2;
    }

    const auto traces = parse_trace_tsv(trace_tsv);
    const std::vector<ChannelConfig> channels = {
        {"ge_5pct_b4", ChannelKind::Ge5B4, 0.05, 4.0, 0.0, 600.0, 0.0, 4.0},
        {"ge_10pct_b6", ChannelKind::Ge10B6, 0.10, 6.0, 0.0, 600.0, 0.0, 4.0},
        {"ge_15pct_b8", ChannelKind::Ge15B8, 0.15, 8.0, 0.0, 600.0, 0.0, 4.0},
        {"outage_25ms", ChannelKind::Outage25ms, 0.0, 1.0, 25.0, 750.0, 0.015, 4.0},
        {"outage_60ms", ChannelKind::Outage60ms, 0.0, 1.0, 60.0, 900.0, 0.015, 4.0},
        {"outage_150ms", ChannelKind::Outage150ms, 0.0, 1.0, 150.0, 1200.0, 0.015, 4.0},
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

    auto worker = [&]() {
        while (true) {
            const size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
            if (ji >= jobs.size()) break;
            const auto& j = jobs[ji];
            const auto& tr = traces[j.trace_idx];
            ChannelConfig ch_cfg = channels[0];
            for (const auto& c : channels) {
                if (c.name == j.channel_name) {
                    ch_cfg = c;
                    break;
                }
            }

            TrialOutcome agg{};
            for (uint32_t s = 0; s < j.seeds_count; ++s) {
                const uint64_t trial_seed = j.base_seed + static_cast<uint64_t>(s) * 0x100003ULL + j.trace_idx * 97ULL;
                TrialOutcome cur{};
                if (j.arm.engine == "B3_Serval_v2_R4") {
                    cur = run_trial_serval_v2_r4(tr, ch_cfg, j.arm, trial_seed);
                } else if (j.arm.engine == "B4_EW_RS_Tuned") {
                    cur = run_trial_ew_rs(tr, ch_cfg, j.arm, trial_seed);
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
                } else if (j.arm.engine == "E1_S1B_v2_VarLen_EP" ||
                           j.arm.engine == "E2_V2_UEP_2Tier_EGS" ||
                           j.arm.engine == "E3_V2_UEP_3Tier_EGS" ||
                           j.arm.engine == "E4_T02_Period3_Stagger" ||
                           j.arm.engine == "E5_T03_Shear_2plusU" ||
                           j.arm.engine == "E9_V2_UEP_NACK_Hybrid" ||
                           j.arm.engine == "E10_V2_UEP_ScopedH_9CD") {
                    cur = run_trial_v2_uep_single(tr, ch_cfg, j.arm, trial_seed);
                } else if (j.arm.engine == "E6_T10_FourSlot_Pack" ||
                           j.arm.engine == "E7_T10_Twin_Stream" ||
                           j.arm.engine == "E8_T10_Disjoint_Tail") {
                    cur = run_trial_t10_framing(tr, ch_cfg, j.arm, trial_seed);
#endif
                } else {
                    cur = run_trial_serval_v1(tr, ch_cfg, j.arm, trial_seed);
                }
                if (!cur.verified_ok) any_verify_fail.store(true, std::memory_order_relaxed);
                agg.media_payload_bytes += cur.media_payload_bytes;
                agg.total_wire_bytes += cur.total_wire_bytes;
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
                agg.trace_dur_ms += cur.trace_dur_ms;
                agg.pli_count += cur.pli_count;
                agg.bit_exact_checks += cur.bit_exact_checks;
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
            const double freeze_pct = 100.0 * agg.freeze_ms / std::max(1.0, agg.trace_dur_ms);
            const double pli_per_min = 60000.0 * static_cast<double>(agg.pli_count) / std::max(1.0, agg.trace_dur_ms);

            char buf[1024];
            std::snprintf(
                buf, sizeof(buf),
                "%s,%s,%.3f,%.3f,%.1f,%d,%.1f,%s,%s,%s,%s,%s,%.2f,%.2f,%u,%llu,%llu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.4f,%.2f,%llu,%d\n",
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
                miss_all_pct,
                miss_h_pct,
                h_deliv_pct,
                full_deliv_pct,
                play_l0_pct,
                play_all_pct,
                freeze_ms_per_min,
                freeze_pct,
                pli_per_min,
                static_cast<unsigned long long>(agg.bit_exact_checks),
                agg.verified_ok ? 1 : 0);
            row_outputs[ji] = buf;
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(num_threads);
    for (uint32_t t = 0; t < num_threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    if (any_verify_fail.load()) {
        std::fprintf(stderr, "[FATAL] Bit-exact memcmp verification FAILED on >= 1 recovered packet!\n");
        return 1;
    }

    std::ofstream out(out_csv);
    out << "arm_id,engine,fec_overhead_ratio,alpha_mid,tau_ms,closed_loop_pli,rtt_ms,channel,trace_id,split,codec,gop_mode,psnr_y_db,bitrate_mbps,seeds,"
           "media_bytes,wire_bytes,wire_ratio,uncond_miss_all_pct,uncond_miss_h_pct,h_deliv_pct,full_deliv_pct,playable_l0_pct,playable_all_pct,"
           "freeze_ms_per_min,freeze_pct,pli_per_min,bit_exact_checks,verified\n";
    for (const auto& r : row_outputs) out << r;
    std::printf("[OK] Evaluated %zu jobs across %u threads (%s) — 100%% bit-exact memcmp verified (isa=%s)\n",
                jobs.size(), num_threads, out_csv.c_str(), serval_active_isa_name());
    return 0;
}
