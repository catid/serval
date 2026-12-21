// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified Serval Streaming FEC Example:
//   - Demonstrates variable-length zero-delay causal sliding-window streaming FEC
//     across staggered bursts and frozen-window tail recovery using serval/serval.hpp.

#include "serval/serval.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    serval::Options opts{};
    opts.window_packets = 128u;
    opts.max_packet_bytes = 1409u;  // Arbitrary variable-length max payload

    size_t max_repair = 0u;
    if (opts.repair_max_bytes(max_repair) != SERVAL_OK) {
        std::fprintf(stderr, "repair_max_bytes failed\n");
        return 1;
    }

    serval::Encoder enc(opts);
    serval::Decoder dec(opts);
    if (!enc || !dec) {
        std::fprintf(stderr, "Failed to initialize Serval handles\n");
        return 1;
    }

    constexpr uint64_t kTotalPackets = 320u;
    std::vector<std::vector<uint8_t>> truth(kTotalPackets);
    std::vector<uint8_t> received(kTotalPackets, 0u);
    std::vector<uint8_t> repair_buf(max_repair);
    std::vector<uint8_t> rx_buf(opts.max_packet_bytes);

    auto drain_recovered = [&]() -> bool {
        for (;;) {
            serval::Packet pkt{};
            const serval::Status pst = dec.pop_recovered(rx_buf, pkt);
            if (pst == SERVAL_EMPTY) {
                return true;
            }
            if (pst != SERVAL_OK || pkt.seq >= kTotalPackets ||
                pkt.bytes != truth[pkt.seq].size() ||
                (pkt.bytes > 0u &&
                 std::memcmp(rx_buf.data(), truth[pkt.seq].data(), pkt.bytes) != 0)) {
                std::fprintf(stderr, "Recovered mismatch at seq=%llu st=%s\n",
                             static_cast<unsigned long long>(pkt.seq),
                             serval::status_string(pst));
                return false;
            }
            received[pkt.seq] = 1u;
        }
    };

    uint64_t dropped = 0u;
    for (uint64_t seq = 0u; seq < kTotalPackets; ++seq) {
        const size_t len = (seq % 17u == 0u) ? 0u : (100u + static_cast<size_t>((seq * 73u) % 1309u));
        truth[seq].resize(len);
        for (size_t i = 0u; i < len; ++i) {
            truth[seq][i] = static_cast<uint8_t>((seq * 97u) ^ (i * 31u) ^ 0xA5u);
        }

        if (enc.add_source(seq, truth[seq]) != SERVAL_OK) {
            std::fprintf(stderr, "enc.add_source failed\n");
            return 1;
        }

        const bool lost = (seq >= 40u && seq < 46u) || (seq >= 180u && seq < 192u);
        if (lost) {
            ++dropped;
        } else {
            if (dec.add_source(seq, truth[seq]) != SERVAL_OK || !drain_recovered()) {
                return 1;
            }
            received[seq] = 1u;
        }

        if ((seq & 1u) == 1u) {
            serval::Frame fr{};
            if (enc.emit_repair(repair_buf, fr) != SERVAL_OK) {
                return 1;
            }
            const serval::Status ast =
                dec.add_repair(fr.end, {repair_buf.data(), fr.bytes});
            if (ast < 0 || !drain_recovered()) {
                return 1;
            }
        }
    }

    for (uint64_t seq = 0u; seq < kTotalPackets; ++seq) {
        if (received[seq] == 0u) {
            std::fprintf(stderr, "Unrecovered packet seq=%llu\n",
                         static_cast<unsigned long long>(seq));
            return 1;
        }
    }

    serval::Stats st{};
    (void)dec.stats(st);
    std::printf("Serval v%s (ISA=%u): %llu/%llu lost variable-length packets recovered bit-exact!\n",
                serval::version(), static_cast<unsigned>(serval::active_isa()),
                static_cast<unsigned long long>(st.recovered),
                static_cast<unsigned long long>(dropped));
    return 0;
}
