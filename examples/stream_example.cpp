// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 2 Example: Zero-Delay Causal Sliding-Window Streaming FEC
//   Demonstrates:
//     1. Zero-buffering-delay causal systematic ingestion & on-demand repair emission
//     2. Mid-burst early causal recovery via StreamRecoverCallback
//     3. Pull-based FIFO recovery (`pop_recovered`) & contiguous burst recovery
//     4. Receiver ACK window advancement (`advance_window`) and bit-exact verification

#include "cheetah_rateless.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct RecoveryTracker {
    size_t packet_bytes = 0u;
    const uint8_t* truth_base = nullptr;
    uint64_t total_packets = 0u;
    uint64_t callback_count = 0u;
    uint64_t mismatch_count = 0u;
    std::vector<uint8_t> recovered_mask;
};

void on_packet_recovered(void* ctx,
                         uint64_t seq,
                         const uint8_t* data,
                         size_t packet_bytes) noexcept {
    auto* tracker = static_cast<RecoveryTracker*>(ctx);
    ++tracker->callback_count;
    if (seq >= tracker->total_packets || packet_bytes != tracker->packet_bytes) {
        ++tracker->mismatch_count;
        return;
    }
    const uint8_t* expected = tracker->truth_base + static_cast<size_t>(seq) * packet_bytes;
    if (std::memcmp(expected, data, packet_bytes) != 0) {
        ++tracker->mismatch_count;
        return;
    }
    tracker->recovered_mask[static_cast<size_t>(seq)] = 1u;
}

}  // namespace

int main() {
    using namespace cheetah;

    StreamConfig cfg{};
    cfg.window_size = 256u;
    cfg.packet_bytes = 1409u;  // Arbitrary odd payload size
    cfg.parity_field = StreamParityField::GF16;
    cfg.chunk_schedule = StreamChunkSchedule::Flat256;
    cfg.key_seed = 0x2026u;

    const uint64_t kTotalPackets = 512u;
    const size_t S = cfg.packet_bytes;
    const size_t repair_wire = stream_repair_wire_bytes(S, cfg.parity_field);

    // Prepare deterministic stream payloads and erasure schedule:
    //   - Burst 1: [40..47]   (8 packets)
    //   - Burst 2: [56..67]   (12 packets, staggered with Burst 1)
    //   - Burst 3: [280..311] (32-packet contiguous burst)
    std::vector<uint8_t> truth(static_cast<size_t>(kTotalPackets) * S);
    std::vector<uint8_t> dropped(static_cast<size_t>(kTotalPackets), 0u);
    uint64_t total_dropped = 0u;
    for (uint64_t seq = 0u; seq < kTotalPackets; ++seq) {
        uint8_t* p = truth.data() + static_cast<size_t>(seq) * S;
        for (size_t b = 0u; b < S; ++b) {
            p[b] = static_cast<uint8_t>(((seq * 97u) ^ (b * 31u) ^ 0xA5u) & 0xFFu);
        }
        const bool is_lost =
            (seq >= 40u && seq < 48u) ||
            (seq >= 56u && seq < 68u) ||
            (seq >= 280u && seq < 312u);
        if (is_lost) {
            dropped[static_cast<size_t>(seq)] = 1u;
            ++total_dropped;
        }
    }

    // Allocate reusable workspaces (zero hot-path heap allocations).
    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_scratch(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_scratch(StreamDecoder::required_scratch_bytes(cfg));

    StreamEncoder encoder;
    if (const Status st = encoder.reset(cfg, enc_ws); st != Status::Ok) {
        std::fprintf(stderr, "StreamEncoder::reset failed: %s\n", status_string(st));
        return 1;
    }

    RecoveryTracker tracker{};
    tracker.packet_bytes = S;
    tracker.truth_base = truth.data();
    tracker.total_packets = kTotalPackets;
    tracker.recovered_mask.assign(static_cast<size_t>(kTotalPackets), 0u);

    StreamDecoder decoder;
    if (const Status st = decoder.reset(
            cfg, dec_ws, StreamRecoverCallback{&on_packet_recovered, &tracker});
        st != Status::Ok) {
        std::fprintf(stderr, "StreamDecoder::reset failed: %s\n", status_string(st));
        return 1;
    }

    std::vector<uint8_t> repair_buf(repair_wire);
    uint64_t early_recovered_before_burst2_end = 0u;
    uint64_t fifo_popped = 0u;
    std::vector<uint8_t> fifo_tmp(S);

    auto drain_fifo = [&]() -> bool {
        uint64_t seq = 0u;
        while (decoder.pop_recovered(&seq, fifo_tmp.data())) {
            const uint8_t* expected = truth.data() + static_cast<size_t>(seq) * S;
            if (std::memcmp(expected, fifo_tmp.data(), S) != 0) {
                std::fprintf(stderr, "FIFO mismatch at seq=%llu!\n",
                             static_cast<unsigned long long>(seq));
                return false;
            }
            ++fifo_popped;
        }
        return true;
    };

    auto send_repairs = [&](uint32_t count) -> bool {
        if (count == 1u) {
            RepairHeader hdr{};
            if (const Status st = encoder.emit_repair(repair_buf.data(), &hdr, enc_scratch);
                st != Status::Ok) {
                std::fprintf(stderr, "emit_repair failed: %s\n", status_string(st));
                return false;
            }
            if (const Status st = decoder.add_repair_packet(
                    hdr, repair_buf.data(), repair_wire, dec_scratch);
                st != Status::Ok) {
                std::fprintf(stderr, "add_repair_packet failed: %s\n", status_string(st));
                return false;
            }
            return drain_fifo();
        }

        std::vector<uint8_t> batch_buf(static_cast<size_t>(count) * repair_wire);
        std::vector<uint8_t*> enc_ptrs(count);
        std::vector<const uint8_t*> dec_ptrs(count);
        std::vector<size_t> lens(count, repair_wire);
        std::vector<RepairHeader> hdrs(count);
        for (uint32_t i = 0u; i < count; ++i) {
            enc_ptrs[i] = batch_buf.data() + static_cast<size_t>(i) * repair_wire;
            dec_ptrs[i] = enc_ptrs[i];
        }
        if (const Status st = encoder.emit_repair_batch(
                count, enc_ptrs.data(), hdrs.data(), enc_scratch);
            st != Status::Ok) {
            std::fprintf(stderr, "emit_repair_batch(%u) failed: %s\n", count, status_string(st));
            return false;
        }
        if (const Status st = decoder.add_repair_batch(
                hdrs.data(), dec_ptrs.data(), lens.data(), count, dec_scratch);
            st != Status::Ok) {
            std::fprintf(stderr, "add_repair_batch(%u) failed: %s\n", count, status_string(st));
            return false;
        }
        return drain_fifo();
    };

    // Stream packets causally one by one with zero block-buffering latency.
    for (uint64_t seq = 0u; seq < kTotalPackets; ++seq) {
        const uint8_t* pkt = truth.data() + static_cast<size_t>(seq) * S;
        if (const Status st = encoder.add_source_packet(seq, pkt); st != Status::Ok) {
            std::fprintf(stderr, "encoder.add_source_packet(%llu) failed: %s\n",
                         static_cast<unsigned long long>(seq), status_string(st));
            return 1;
        }
        if (!dropped[static_cast<size_t>(seq)]) {
            if (const Status st = decoder.add_source_packet(seq, pkt, dec_scratch);
                st != Status::Ok) {
                std::fprintf(stderr, "decoder.add_source_packet(%llu) failed: %s\n",
                             static_cast<unsigned long long>(seq), status_string(st));
                return 1;
            }
            if (!drain_fifo()) {
                return 1;
            }
        }

        // At seq == 50 (after Burst 1, before Burst 2 even starts): emit 8 repairs
        // -> recovers Burst 1 immediately via causal callback!
        if (seq == 50u) {
            for (uint32_t r = 0u; r < 8u; ++r) {
                if (!send_repairs(1u)) {
                    return 1;
                }
            }
            early_recovered_before_burst2_end = tracker.callback_count;
        }

        // At seq == 72 (after Burst 2): emit 12 repairs -> recovers Burst 2.
        if (seq == 72u) {
            if (!send_repairs(12u)) {
                return 1;
            }
            // Receiver ACKs up to seq 73 -> encoder retires old packets cleanly.
            if (const Status st = encoder.advance_window(73u); st != Status::Ok) {
                std::fprintf(stderr, "encoder.advance_window failed: %s\n", status_string(st));
                return 1;
            }
        }

        // At seq == 320 (after 32-packet Burst 3): emit batched repairs -> Stage 1/2 + Stage 3b.
        if (seq == 320u) {
            if (!send_repairs(32u)) {
                return 1;
            }
        }
    }

    if (tracker.mismatch_count != 0u || tracker.callback_count != total_dropped ||
        fifo_popped != total_dropped || early_recovered_before_burst2_end != 8u) {
        std::fprintf(stderr,
                     "Verification failed: callbacks=%llu fifo=%llu expected=%llu "
                     "early=%llu mismatches=%llu\n",
                     static_cast<unsigned long long>(tracker.callback_count),
                     static_cast<unsigned long long>(fifo_popped),
                     static_cast<unsigned long long>(total_dropped),
                     static_cast<unsigned long long>(early_recovered_before_burst2_end),
                     static_cast<unsigned long long>(tracker.mismatch_count));
        return 1;
    }

    for (uint64_t seq = 0u; seq < kTotalPackets; ++seq) {
        if (dropped[static_cast<size_t>(seq)] && !tracker.recovered_mask[static_cast<size_t>(seq)]) {
            std::fprintf(stderr, "Lost packet seq=%llu was not recovered!\n",
                         static_cast<unsigned long long>(seq));
            return 1;
        }
    }

    const StreamDecoderStats st = decoder.stats();
    std::printf("stream_example: PASS — W=%u, %llu pkts x %zu B (GF16, repair=%zu B) via %s | "
                "recovered %llu/%llu lost pkts (early_burst1=%llu, stage1=%llu, dense_cauchy=%llu, "
                "deg1_peels=%llu) | 100%% bit-exact verified!\n",
                cfg.window_size,
                static_cast<unsigned long long>(kTotalPackets), S, repair_wire,
                isa_level_name(active_isa()),
                static_cast<unsigned long long>(st.packets_recovered),
                static_cast<unsigned long long>(total_dropped),
                static_cast<unsigned long long>(early_recovered_before_burst2_end),
                static_cast<unsigned long long>(st.stage1_chunk_cancellations),
                static_cast<unsigned long long>(st.stage3_dense_cauchy_solves),
                static_cast<unsigned long long>(st.stage3_deg1_peels));
    return 0;
}
