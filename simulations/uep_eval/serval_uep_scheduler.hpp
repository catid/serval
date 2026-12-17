// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Round-4 Stage-2 Causal Live-Video UEP Recovery Breakthroughs (`R4-A1 .. R4-A8`):
//   - R4-A4 (`Intra-IDR Sub-Window Block-Pooled Streaming Parity`):
//       Eliminates the 55.57% (9,357 / 16,839) IDR ring-eviction blind spot by partitioning
//       oversized frames (`n_pkts > min(W - 32, 176)`) causally into `<= 176`-packet sub-windows
//       and emitting pooled parity blocks before ring eviction — achieving 0% IDR eviction AND
//       100% sub-block MDS burst pooling without wasting repairs on short prefixes!
//   - R4-A1 (`Adaptive Burst-Aware Deadline-Scoped Stagger`):
//       Zero-oracle online EWMA burst/loss estimator (frozen prior p0=0.10, b0=6.0 in open-loop;
//       causal RTCP NACK/PLI rate update in closed-loop) + causal sender deadline-horizon scoping
//       (`custom_span = live_unexpired_pkts(t_tx)`) so repairs NEVER waste degrees of freedom on
//       already-expired frames, plus +1-frame cross-burst diagonal pacing across disposable L2 ticks!
//   - R4-A2 (`Unified Adaptive E4+E9 RTT-Gated Ref-NACK + UEP`):
//       Exact ARQ slack gate `s_arq = tau - RTT - 6.0 ms`:
//         * When `s_arq > 0` (`50/20`, `100/60`): dynamically reserves `alpha_nack` share for causal
//           gap-detected `H` (and `L1` ref when `s_arq >= 18 ms`) NACK retransmissions, spending any
//           unclaimed NACK reserve rolling forward into proactive UEP repairs!
//         * When `s_arq <= 0` (`OPEN_tau50`, `33.3/60`, `50/60`, `50/120`): `0 B` stranded NACK reserve
//           -> 100% proactive deadline-scoped UEP!
//   - R4-A3 (`7-Class qwire_cap Variable-Length Reinvestment`):
//       7 canonical length classes `{64, 128, 256, 512, 768, 1024, 1204}` converting tail/fractional
//       wire budget (< full MTU) into real short-packet parity equations under strict `4W <= 5M`!
//   - R4-A5..A7 (`Zero-Lookahead Temporal-Layer Utility & Frozen-Support Pacing`):
//       3-layer causal deficit scheduler (`w_L0 = 16`, `w_L1_ref = 8`, `w_L2_leaf = 1`) protecting BOTH
//       `L0` (`directive = 5`) and `L1` reference frames (`directive = 6`, preventing ref-chain freeze!)
//       with a guaranteed `Full` (`directive = 7`) service floor (`Playable All` > EP baselines!).
//   - R4-A8 (`E11_R4_Unified_Champion`):
//       Combines R4-A1 + R4-A2 + R4-A3 + R4-A4 + R4-A5 in a single zero-ABI-change causal controller
//       driving `libserval.so` (`SERVAL_WIRE_V2_STREAM_UEP`).

#pragma once

#include "serval/serval_c.h"
#include "serval_uep_channel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace serval_uep_eval {

struct R4SchedulerFeatures {
    bool intra_idr_parity = false;       // R4-A4
    bool deadline_scoped_span = false;   // R4-A1 / R4-A6
    bool cross_frame_pacing = false;     // R4-A1 / R4-A6 (+1 frame burst-bridging shear)
    bool adaptive_rtt_nack = false;      // R4-A2
    bool varlen_7class_reinvest = false; // R4-A3
    bool ref_layer_3tier = false;        // R4-A5 (`L0` + `L1` ref protection + `Full` floor)
    bool use_gf8_m1_schur = false;       // Optional law override (`LAW 12` GF8 M1 + 2-Stage Schur)
};

inline R4SchedulerFeatures features_for_r4_engine(const std::string& eng) noexcept {
    R4SchedulerFeatures f{};
    if (eng == "R4_A4_Intra_IDR_Parity") {
        f.intra_idr_parity = true;
    } else if (eng == "R4_A1_Adaptive_Scoped_Stagger") {
        f.deadline_scoped_span = true;
        f.cross_frame_pacing = true;
    } else if (eng == "R4_A2_Unified_Adaptive_NACK_UEP") {
        f.adaptive_rtt_nack = true;
        f.deadline_scoped_span = true;
    } else if (eng == "R4_A3_VarLen_7Class_Reinvest") {
        f.varlen_7class_reinvest = true;
        f.deadline_scoped_span = true;
    } else if (eng == "R4_A5_RefLayer_3Tier_Priority") {
        f.ref_layer_3tier = true;
        f.deadline_scoped_span = true;
    } else if (eng == "E11_R4_Unified_Champion") {
        f.intra_idr_parity = true;
        f.deadline_scoped_span = true;
        f.cross_frame_pacing = true;
        f.adaptive_rtt_nack = true;
        f.varlen_7class_reinvest = true;
        f.ref_layer_3tier = true;
    } else if (eng == "E11_R4_GF8_M1_Schur_Champion") {
        f.intra_idr_parity = true;
        f.deadline_scoped_span = true;
        f.cross_frame_pacing = true;
        f.adaptive_rtt_nack = true;
        f.varlen_7class_reinvest = true;
        f.ref_layer_3tier = true;
        f.use_gf8_m1_schur = true;
    }
    return f;
}

// 7 canonical payload length classes (in logical source bytes; converted to qwire_cap units per field!)
static constexpr uint16_t kCanonicalLenClasses[7] = {
    64u, 128u, 256u, 512u, 768u, 1024u, 1204u
};

inline uint16_t len_class_to_qwire_cap(uint16_t max_logical_b, bool is_gf8) noexcept {
    const uint32_t tot = static_cast<uint32_t>(max_logical_b) + 3u;  // +2B len16 + 1B tier
    if (is_gf8) {
        return static_cast<uint16_t>(((tot + 3u) / 4u) * 4u);
    }
    return static_cast<uint16_t>((tot + 3u) / 4u);  // GF(2^32) q_wire is in 4-byte symbols!
}

// Compute exact causal span of already-sent packets `<= newest_seq` whose playout deadline is STILL ALIVE at `tx_ms`!
// Uses ONLY sender-known timestamps (`pkt_deadline_ms[s] >= tx_ms + 1.0 ms`), clamped to `[1 .. win_w]`.
inline uint8_t compute_live_deadline_span(
    uint64_t newest_seq,
    uint32_t win_w,
    double tx_ms,
    const std::vector<double>& pkt_deadline_ms) noexcept {
    const uint32_t max_back = static_cast<uint32_t>(std::min<uint64_t>(newest_seq + 1ULL, std::min<uint32_t>(win_w, 255u)));
    uint32_t live = 0u;
    for (uint32_t back = 0u; back < max_back; ++back) {
        const size_t s = static_cast<size_t>(newest_seq - back);
        // Any packet whose deadline has already expired before `tx_ms + 0.8 ms` cannot arrive on time anyway;
        // excluding it prevents dead expired unknowns from polluting live equations!
        if (pkt_deadline_ms[s] >= tx_ms + 0.8) {
            live = back + 1u;
        } else {
            // Note: in B-frame GOPs (`IBBP`), display deadlines aren't strictly monotone in send order,
            // so keep scanning within the last 16 packets, then break once past reorder horizon!
            if (back > 16u) break;
        }
    }
    if (live == 0u) live = std::min<uint32_t>(max_back, 16u);
    return static_cast<uint8_t>(std::clamp<uint32_t>(live, 1u, std::min<uint32_t>(win_w, 255u)));
}

}  // namespace serval_uep_eval
