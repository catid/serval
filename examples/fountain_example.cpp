// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 1 Example: Horizon-Free Exact-MDS Block Fountain
//   Demonstrates:
//     1. Streaming online source ingestion (`add_source_packet` + `finalize_source`)
//     2. Zero-shuffle lazy Tier 1 -> Tier 2 -> Tier 3 repair emission (Theorem 1.1)
//     3. Odd payload length S = 1409 bytes wire framing
//     4. Exact-MDS 0.000% overhead horizon-free decoding from mixed Tier 1/2/3 repairs

#include "cheetah_rateless.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    using namespace cheetah;

    const uint32_t K = 100u;         // Non-power-of-two source block (T = 128)
    const size_t S = 1409u;          // Arbitrary odd payload size in bytes
    const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

    // 1. Prepare deterministic source packets.
    std::vector<uint8_t> src_storage(static_cast<size_t>(K) * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* row = src_storage.data() + static_cast<size_t>(i) * S;
        for (size_t b = 0u; b < S; ++b) {
            row[b] = static_cast<uint8_t>(((i * 131u) ^ (b * 17u) ^ 0x5Au) & 0xFFu);
        }
        src_ptrs[i] = row;
    }

    // 2. Allocate reusable zero-heap-alloc workspaces and reset encoder.
    Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
    Workspace enc_scratch(FountainEncoder::required_emit_scratch_bytes(K, S));

    FountainEncoder encoder;
    if (const Status st = encoder.reset(K, S, enc_ws); st != Status::Ok) {
        std::fprintf(stderr, "encoder.reset failed: %s\n", status_string(st));
        return 1;
    }

    // 3. Stream source packets incrementally (online ctz(idx+1) tournament IFFT).
    for (uint32_t i = 0u; i < K; ++i) {
        if (const Status st = encoder.add_source_packet(i, src_ptrs[i]); st != Status::Ok) {
            std::fprintf(stderr, "add_source_packet(%u) failed: %s\n", i, status_string(st));
            return 1;
        }
    }
    if (const Status st = encoder.finalize_source(); st != Status::Ok) {
        std::fprintf(stderr, "finalize_source failed: %s\n", status_string(st));
        return 1;
    }

    // 4. Lazily emit 60 repairs spanning ALL THREE field tiers without re-encoding:
    //    - 20 Tier 1 repairs: repair_idx 0..19       -> coords 128..147       (wire = 1409 B)
    //    - 20 Tier 2 repairs: repair_idx 128..147    -> coords 256..275       (wire = 1412 B)
    //    - 20 Tier 3 repairs: repair_idx 100000..119 -> coords 100128..100147 (wire = 1412 B)
    struct RepairSpec {
        uint32_t start_idx;
        uint32_t count;
        Tier expected_tier;
    };
    const RepairSpec specs[3] = {
        {0u, 20u, Tier::Tier8},
        {128u, 20u, Tier::Tier16},
        {100000u, 20u, Tier::Tier32},
    };

    struct WirePacket {
        uint32_t packet_id = 0u;
        std::vector<uint8_t> bytes;
    };
    std::vector<WirePacket> repairs;
    repairs.reserve(60u);

    for (const RepairSpec& sp : specs) {
        for (uint32_t j = 0u; j < sp.count; ++j) {
            const uint32_t r_idx = sp.start_idx + j;
            WirePacket pkt{};
            pkt.packet_id = FountainEncoder::repair_packet_id(K, r_idx);
            pkt.bytes.resize(max_wire);
            size_t written = 0u;
            if (const Status st = encoder.emit_repair(r_idx, pkt.bytes.data(), enc_scratch, &written);
                st != Status::Ok) {
                std::fprintf(stderr, "emit_repair(%u) failed: %s\n", r_idx, status_string(st));
                return 1;
            }
            pkt.bytes.resize(written);
            repairs.push_back(std::move(pkt));
        }
        if (encoder.active_tier() != sp.expected_tier) {
            std::fprintf(stderr, "Unexpected active tier %s (expected %s)\n",
                         tier_name(encoder.active_tier()), tier_name(sp.expected_tier));
            return 1;
        }
        std::printf("  emitted %u repairs starting at repair_idx=%u (coord=%u) -> %s, wire=%zu B\n",
                    sp.count, sp.start_idx, FountainEncoder::repair_coord(K, sp.start_idx),
                    tier_name(encoder.active_tier()), repairs.back().bytes.size());
    }

    // 5. Simulate 60% systematic packet loss: keep 40 source packets + 60 mixed-tier repairs
    //    (exact K = 100 received packets -> 0.000% reception overhead!).
    Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
    FountainDecoder decoder;
    if (const Status st = decoder.reset(K, S, dec_ws); st != Status::Ok) {
        std::fprintf(stderr, "decoder.reset failed: %s\n", status_string(st));
        return 1;
    }

    uint32_t kept_sources = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if ((i % 5u) < 2u) {  // 40% surviving source packets
            if (const Status st = decoder.add_packet(i, src_ptrs[i], S); st != Status::Ok) {
                std::fprintf(stderr, "decoder.add_packet(src=%u) failed: %s\n", i, status_string(st));
                return 1;
            }
            ++kept_sources;
        }
    }
    for (const WirePacket& rp : repairs) {
        if (const Status st = decoder.add_packet(rp.packet_id, rp.bytes.data(), rp.bytes.size());
            st != Status::Ok) {
            std::fprintf(stderr, "decoder.add_packet(id=%u) failed: %s\n",
                         rp.packet_id, status_string(st));
            return 1;
        }
    }

    if (!decoder.can_decode()) {
        std::fprintf(stderr, "decoder.can_decode() expected true (received=%u/%u)\n",
                     decoder.received_count(), K);
        return 1;
    }

    std::vector<uint8_t> recovered_storage(static_cast<size_t>(K) * S, 0u);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = recovered_storage.data() + static_cast<size_t>(i) * S;
    }

    if (const Status st = decoder.decode(out_ptrs.data()); st != Status::Ok) {
        std::fprintf(stderr, "decoder.decode failed: %s\n", status_string(st));
        return 1;
    }

    // 6. Verify bit-exact reconstruction of all K source packets.
    for (uint32_t i = 0u; i < K; ++i) {
        if (std::memcmp(src_ptrs[i], out_ptrs[i], S) != 0) {
            std::fprintf(stderr, "Verification mismatch at source packet %u!\n", i);
            return 1;
        }
    }

    const FountainDecodeStats& st = decoder.last_stats();
    std::printf("fountain_example: PASS — K=%u (T=%u) x %zu B via %s | kept %u src + %u mixed-tier repairs "
                "(max_coord=%u, %s, regime=%s) | 100%% bit-exact verified!\n",
                K, encoder.domain_size(), S, isa_level_name(active_isa()),
                kept_sources, st.repair_used_count, st.max_coord,
                tier_name(st.active_tier), fountain_regime_name(st.regime));
    return 0;
}
