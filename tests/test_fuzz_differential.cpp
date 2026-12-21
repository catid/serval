// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Randomized Cross-ISA Differential Oracle for Unified Serval Codec:
//   Compares every host-supported SIMD ISA against SERVAL_SCALAR bit-for-bit on wire
//   AND verifies end-to-end packet recovery across General, Tiny, and Priority UEP.

#include "serval/serval.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
};

void* alloc_aligned64(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 64u, n == 0u ? 64u : n) != 0) return nullptr;
    return p;
}

void run_differential_regime(int regime, serval_isa_t simd_isa, uint32_t trials) {
    SplitMix64 rng(0xD1FF0000ULL + static_cast<uint64_t>(regime) * 1337ULL + simd_isa);

    for (uint32_t tr = 0u; tr < trials; ++tr) {
        serval_options_t ref_opts;
        serval_options_default(&ref_opts);
        ref_opts.epoch = tr + 1u;
        for (int b = 0; b < 32; ++b) ref_opts.code_seed[b] = static_cast<uint8_t>(rng.next());

        if (regime == 0) {
            // General (mix of profile W=64/128 and non-profile W=40, fixed & varlen)
            const uint32_t ws[3] = {64u, 128u, 40u};
            ref_opts.window_packets = ws[tr % 3u];
            ref_opts.max_packet_bytes = 200u;
            ref_opts.fixed_size = (tr & 1u);
        } else if (regime == 1) {
            // Tiny
            const uint32_t ws[4] = {16u, 64u, 96u, 128u};
            ref_opts.window_packets = ws[tr % 4u];
            ref_opts.max_packet_bytes = 64u;
            ref_opts.fixed_size = 0u;
        } else {
            // Priority UEP
            ref_opts.window_packets = (tr % 4u == 3u) ? 245u : 64u;
            ref_opts.max_packet_bytes = 256u;
            ref_opts.enable_priority = 1u;
            ref_opts.fixed_size = 0u;
        }

        ref_opts.isa = SERVAL_SCALAR;
        serval_options_t dut_opts = ref_opts;
        dut_opts.isa = simd_isa;

        size_t ews_r = 0u, ews_d = 0u, dws_d = 0u, max_rep = 0u;
        CHECK(serval_encoder_workspace_bytes(&ref_opts, &ews_r) == SERVAL_OK);
        CHECK(serval_encoder_workspace_bytes(&dut_opts, &ews_d) == SERVAL_OK);
        CHECK(serval_decoder_workspace_bytes(&dut_opts, &dws_d) == SERVAL_OK);
        CHECK(serval_repair_max_bytes(&dut_opts, &max_rep) == SERVAL_OK);

        void* eb_r = alloc_aligned64(ews_r);
        void* eb_d = alloc_aligned64(ews_d);
        void* db_d = alloc_aligned64(dws_d);
        serval_encoder_t *enc_r = nullptr, *enc_d = nullptr;
        serval_decoder_t* dec_d = nullptr;
        CHECK(serval_encoder_create(&ref_opts, eb_r, ews_r, &enc_r) == SERVAL_OK);
        CHECK(serval_encoder_create(&dut_opts, eb_d, ews_d, &enc_d) == SERVAL_OK);
        CHECK(serval_decoder_create(&dut_opts, db_d, dws_d, &dec_d) == SERVAL_OK);

        std::map<uint64_t, std::vector<uint8_t>> dropped_pkts;
        std::vector<uint8_t> wr_r(max_rep), wr_d(max_rep), out(ref_opts.max_packet_bytes);
        std::map<uint64_t, std::vector<uint8_t>> rec_pkts;

        auto drain = [&]() {
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec_d, out.data(), out.size(), &pkt) == SERVAL_OK) {
                rec_pkts[pkt.seq] = std::vector<uint8_t>(out.data(), out.data() + pkt.bytes);
            }
        };

        const uint32_t n_srcs = 48u;
        for (uint32_t s = 0u; s < n_srcs; ++s) {
            const size_t plen = ref_opts.fixed_size
                                    ? ref_opts.max_packet_bytes
                                    : static_cast<size_t>(rng.next() % (ref_opts.max_packet_bytes + 1u));
            std::vector<uint8_t> p(plen);
            for (size_t i = 0u; i < plen; ++i) p[i] = static_cast<uint8_t>(rng.next());
            const serval_priority_t pr = ref_opts.enable_priority
                                             ? static_cast<serval_priority_t>(rng.next() % 3u)
                                             : static_cast<serval_priority_t>(SERVAL_HIGH);

            CHECK(serval_encoder_add_source(enc_r, s, pr, plen ? p.data() : nullptr, plen) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc_d, s, pr, plen ? p.data() : nullptr, plen) == SERVAL_OK);

            const bool in_tail_win = (s + ref_opts.window_packets >= n_srcs);
            const bool drop = in_tail_win && (dropped_pkts.size() < 8u) && ((rng.next() % 4u) == 0u);
            if (drop) {
                dropped_pkts[s] = std::move(p);
            } else {
                serval_status_t ast = serval_decoder_add_source(dec_d, s, pr, plen ? p.data() : nullptr, plen);
                if (ast == SERVAL_DRAIN) {
                    drain();
                    ast = serval_decoder_add_source(dec_d, s, pr, plen ? p.data() : nullptr, plen);
                }
                CHECK(ast == SERVAL_OK);
                drain();
            }

            if ((s % 6u) == 5u) {
                serval_frame_t fr{}, fd{};
                const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
                CHECK(serval_encoder_emit_repair(enc_r, req, wr_r.data(), max_rep, &fr) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(enc_d, req, wr_d.data(), max_rep, &fd) == SERVAL_OK);
                CHECK(fr.end == fd.end && fr.bytes == fd.bytes);
                CHECK(std::memcmp(wr_r.data(), wr_d.data(), fr.bytes) == 0);

                serval_status_t rst = serval_decoder_add_repair(dec_d, fd.end, wr_d.data(), fd.bytes);
                if (rst == SERVAL_DRAIN) {
                    drain();
                    rst = serval_decoder_add_repair(dec_d, fd.end, wr_d.data(), fd.bytes);
                }
                CHECK(rst >= 0);
                drain();
            }
        }

        // Tail burst to finish any remaining dropped packets
        for (uint32_t t = 0u; t < 10u; ++t) {
            serval_frame_t fr{}, fd{};
            const serval_request_t req{SERVAL_TAIL, 0u, 0u};
            CHECK(serval_encoder_emit_repair(enc_r, req, wr_r.data(), max_rep, &fr) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc_d, req, wr_d.data(), max_rep, &fd) == SERVAL_OK);
            CHECK(fr.end == fd.end && fr.bytes == fd.bytes);
            CHECK(std::memcmp(wr_r.data(), wr_d.data(), fr.bytes) == 0);

            serval_status_t rst = serval_decoder_add_repair(dec_d, fd.end, wr_d.data(), fd.bytes);
            if (rst == SERVAL_DRAIN) {
                drain();
                rst = serval_decoder_add_repair(dec_d, fd.end, wr_d.data(), fd.bytes);
            }
            CHECK(rst >= 0);
            drain();
        }

        for (const auto& [seq, exp] : dropped_pkts) {
            CHECK(rec_pkts.count(seq) == 1u && rec_pkts[seq] == exp);
        }

        serval_encoder_destroy(enc_r);
        serval_encoder_destroy(enc_d);
        serval_decoder_destroy(dec_d);
        std::free(eb_r);
        std::free(eb_d);
        std::free(db_d);
    }
}

}  // namespace

int main() {
    std::vector<serval_isa_t> isas;
    for (serval_isa_t isa = SERVAL_SCALAR; isa <= SERVAL_AVX512_GFNI; ++isa) {
        if (serval_isa_supported(isa) == 1) {
            isas.push_back(isa);
        }
    }
    CHECK(!isas.empty());
    for (serval_isa_t isa : isas) {
        for (int regime = 0; regime < 3; ++regime) {
            run_differential_regime(regime, isa, 16u);
        }
    }
    std::printf("[PASS] Differential SIMD-vs-Scalar stream oracle across %zu ISAs x 3 regimes\n", isas.size());
    return 0;
}
