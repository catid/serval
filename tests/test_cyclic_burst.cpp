// SPDX-License-Identifier: BSD-3-Clause
#include "serval/serval.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr uint32_t kSources = 200, kPackets = 512, kBurst = kPackets - kSources;
constexpr uint32_t kBytes = 16;
using Payload = std::array<uint8_t, kBytes>;

void check(bool ok, uint32_t start, const char* operation) {
    if (!ok) {
        std::fprintf(stderr, "Cyclic burst start %u, length %u failed at %s\n", start, kBurst, operation);
        std::abort();
    }
}

struct Recovery {
    std::array<Payload, kSources> source{};
    std::array<bool, kSources> missing{};
    uint32_t start = 0;
    uint32_t count = 0;

    static void SERVAL_CALL recovered(void* context, serval_packet_t packet, const uint8_t* data) noexcept {
        auto& r = *static_cast<Recovery*>(context);
        check(packet.seq < kSources && r.missing[packet.seq], r.start, "unexpected recovery");
        check(packet.bytes == kBytes && packet.priority == SERVAL_HIGH &&
              std::memcmp(data, r.source[packet.seq].data(), kBytes) == 0, r.start, "payload");
        r.missing[packet.seq] = false;
        ++r.count;
    }
};

struct alignas(64) Block { uint8_t data[64]; };
} // namespace

int main() {
    Recovery r;
    serval_stream_params_t params{};
    serval_stream_params_default(&params);
    params.window_packets = 256;
    params.max_packet_bytes = kBytes;
    params.mode = SERVAL_MODE_GENERAL;
    params.framing = SERVAL_FIXED_SIZE;
    serval_decoder_limits_t limits{};
    serval_decoder_limits_default(&limits);
    limits.max_active_erasures = kSources;
    limits.on_recovered = Recovery::recovered;
    limits.user_context = &r;
    serval_plan_t plan{};
    check(serval_plan(&params, &limits, &plan) == SERVAL_OK, 0, "plan");
    std::vector<Block> enc_mem((plan.encoder_workspace_bytes + 63) / 64);
    std::vector<Block> dec_mem((plan.decoder_workspace_bytes + 63) / 64);
    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    check(serval_encoder_create(&params, SERVAL_AUTO, enc_mem.data(), plan.encoder_workspace_bytes, &enc)
          == SERVAL_OK, 0, "encoder");
    check(serval_decoder_create(&params, &limits, dec_mem.data(), plan.decoder_workspace_bytes, &dec)
          == SERVAL_OK, 0, "decoder");
    check(serval_encoder_reset(enc, 1) == SERVAL_OK, 0, "encoder reset");
    for (uint32_t i = 0; i < kSources; ++i) {
        for (uint32_t j = 0; j < kBytes; ++j)
            r.source[i][j] = static_cast<uint8_t>((i + 1) * (j + 17) + (i ^ j));
        uint64_t seq = 0;
        check(serval_encoder_add_source(enc, r.source[i].data(), kBytes, SERVAL_HIGH, &seq)
              == SERVAL_OK && seq == i, 0, "encode source");
    }
    const serval_request_t request{SERVAL_TAIL, 0, 0};
    std::vector<uint8_t> repairs(kBurst * plan.max_repair_bytes);
    std::array<serval_frame_t, kBurst> frames{};
    auto repair = [&](uint32_t i) { return repairs.data() + i * plan.max_repair_bytes; };
    for (uint32_t i = 0; i < kBurst; ++i)
        check(serval_encoder_emit_repair(enc, &request, repair(i), plan.max_repair_bytes, &frames[i])
              == SERVAL_OK, 0, "encode repair");

    // Exactly K packets survive. A full-rank set also certifies every shorter
    // burst at this start, since none of these equations is then removed.
    // The dense tail solver reports live variables and independent pivots.
    uint32_t peak = 0;
    for (r.start = 0; r.start < kPackets; ++r.start) {
        check(serval_decoder_reset(dec, 1) == SERVAL_OK, r.start, "decoder reset");
        auto lost = [&](uint32_t id) { return (id + kPackets - r.start) % kPackets < kBurst; };
        uint32_t missing = 0;
        r.count = 0;
        for (uint32_t id = 0; id < kSources; ++id) {
            r.missing[id] = lost(id);
            if (r.missing[id]) ++missing;
            else check(serval_decoder_add_source(dec, id, r.source[id].data(), kBytes, SERVAL_HIGH)
                       == SERVAL_OK, r.start, "receive source");
        }
        std::array<serval_span_t, kSources> spans;
        size_t rows = 0;
        for (uint32_t i = 0; i < kBurst; ++i) {
            if (!lost(kSources + i)) spans[rows++] = {repair(i), frames[i].bytes};
        }
        check(rows == missing, r.start, "surviving equations");
        if (r.start == 0) {
            // Observe every pivot of the largest system on the incremental
            // path. Batch inversion need not materialize live pivots.
            for (size_t i = 0; i < rows; ++i) {
                check(serval_decoder_add_repair(dec, spans[i].data, spans[i].bytes) >= 0, r.start, "row");
                serval_stats_t stats{};
                check(serval_decoder_stats(dec, &stats) == SERVAL_OK, r.start, "statistics");
                check(stats.variables <= missing && stats.pivots <= stats.variables, r.start, "occupancy");
                if (stats.variables > peak) peak = stats.variables;
                check(stats.pivots + r.count == i + 1, r.start, "rank");
            }
        } else if (rows != 0) {
            size_t consumed = 0;
            check(serval_decoder_add_repair_batch(dec, spans.data(), rows, nullptr, &consumed) >= 0 &&
                  consumed == rows, r.start, "batch");
        }
        check(r.count == missing, r.start, "recovery count");
    }
    check(peak == kSources, 0, "maximum live variables");
    std::printf("All %u starts recovered, burst %u, maximum live variables %u\n", kPackets, kBurst, peak);
    serval_decoder_destroy(dec);
    serval_encoder_destroy(enc);
}
