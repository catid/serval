// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Verifies clean unified namespace `serval`, zero legacy header leakage,
// and peaceful coexistence with external user namespaces (`cheetah`, `v1`, `v2`).

#if __has_include("cheetah_rateless.hpp") || __has_include("cheetah_rateless/cheetah_rateless.hpp")
# error "Legacy cheetah_rateless headers must not exist in unified Serval"
#endif
#if __has_include("serval/serval_c.h") || __has_include("serval/stream.hpp") || __has_include("serval/workspace.hpp")
# error "Legacy separate v1/v2 headers must not exist in unified Serval"
#endif

namespace cheetah { struct CustomCodec { int x = 42; }; }
namespace v1 { struct LegacyUserType { int y = 7; }; }
namespace v2 { struct LegacyUserType2 { int z = 9; }; }

#include "serval/serval.h"
#include "serval/serval.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main() {
    cheetah::CustomCodec cc{};
    v1::LegacyUserType u1{};
    v2::LegacyUserType2 u2{};
    if (cc.x != 42 || u1.y != 7 || u2.z != 9) {
        return 1;
    }

    serval::Options opts;
    opts.window_packets = 64u;
    opts.max_packet_bytes = 64u;
    serval::Encoder enc(opts);
    serval::Decoder dec(opts);
    if (!enc || !dec || enc.status() != SERVAL_OK || dec.status() != SERVAL_OK) {
        std::fprintf(stderr, "Encoder/Decoder create failed\n");
        return 1;
    }

    const uint8_t msg[19] = "serval-unified-abi";
    if (enc.add_source(0u, serval::In(msg, sizeof(msg))) != SERVAL_OK) return 1;
    uint8_t wire[128]{};
    serval::Frame frame{};
    if (enc.emit_repair(serval::Out(wire, sizeof(wire)), frame) != SERVAL_OK) return 1;
    if (dec.add_repair(frame.end, serval::In(wire, frame.bytes)) != SERVAL_OK) return 1;
    uint8_t rec[64]{};
    serval::Packet pkt{};
    if (dec.pop_recovered(serval::Out(rec, sizeof(rec)), pkt) != SERVAL_OK) return 1;
    if (pkt.seq != 0u || pkt.bytes != sizeof(msg) || std::memcmp(rec, msg, sizeof(msg)) != 0) {
        return 1;
    }
    std::printf("[PASS] test_namespace_coexistence\n");
    return 0;
}
