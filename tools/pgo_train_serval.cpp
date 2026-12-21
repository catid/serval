// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Deterministic Multi-ISA Memory-Bounded PGO Training Driver for Unified Serval.

#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__POPCNT__) || defined(__PCLMUL__) || defined(__AVX__) || defined(__AVX2__) || \
    defined(__GFNI__) || defined(__AVX512F__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__)
# error "tools/pgo_train_serval.cpp must be compiled strictly with baseline ISA flags"
#endif
#endif

#include "serval/serval.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

bool run_one_mode(serval_isa_t isa, uint32_t w, uint32_t max_b, uint32_t pri) noexcept {
    serval::Options opts{};
    opts.isa = isa;
    opts.window_packets = w;
    opts.max_packet_bytes = max_b;
    opts.enable_priority = pri;
    opts.fixed_size = (pri == 0u && max_b >= 512u) ? 1u : 0u;

    size_t max_rep = 0u;
    if (opts.repair_max_bytes(max_rep) != SERVAL_OK) {
        return false;
    }
    serval::Encoder enc(opts);
    serval::Decoder dec(opts);
    if (!enc || !dec) {
        return false;
    }

    std::vector<uint8_t> src(max_b, 0x5Au);
    std::vector<uint8_t> rep(max_rep);
    std::vector<uint8_t> out(max_b);
    for (uint64_t s = 0u; s < static_cast<uint64_t>(w) * 2u; ++s) {
        src[0] = static_cast<uint8_t>(s & 0xFFu);
        const serval_priority_t p =
            (pri != 0u) ? static_cast<serval_priority_t>(s % 3u) : static_cast<serval_priority_t>(SERVAL_HIGH);
        if (enc.add_source(s, src, p) != SERVAL_OK) return false;
        if ((s % 7u) != 3u && (s % 7u) != 4u) {
            if (dec.add_source(s, src, p) != SERVAL_OK) return false;
        } else {
            for (int r = 0; r < 2; ++r) {
                serval::Frame fr{};
                if (enc.emit_repair(rep, fr) != SERVAL_OK) return false;
                if (dec.add_repair(fr.end, {rep.data(), fr.bytes}) < 0) return false;
                for (;;) {
                    serval::Packet pkt{};
                    const serval::Status pst = dec.pop_recovered(out, pkt);
                    if (pst == SERVAL_EMPTY) break;
                    if (pst != SERVAL_OK) return false;
                }
            }
        }
    }
    return true;
}

}  // namespace

int main() {
    for (uint32_t code = SERVAL_SCALAR; code <= SERVAL_AVX512_GFNI; ++code) {
        const auto isa = static_cast<serval_isa_t>(code);
        if (!serval_isa_supported(isa)) {
            continue;
        }
        if (!run_one_mode(isa, 128u, 1408u, 0u) ||
            !run_one_mode(isa, 64u, 48u, 0u) ||
            !run_one_mode(isa, 128u, 1200u, 1u)) {
            std::fprintf(stderr, "pgo_train_serval failed on isa=%u\n", code);
            return 1;
        }
    }
    std::printf("pgo_train_serval PASS\n");
    return 0;
}
