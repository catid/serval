// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive unit, constexpr, canonicality, boundary, overlap, truncation &
// live codec roundtrip tests for opt-in Mode 2 framing profiles:
//   - F1: serval::StreamShortFrame    (stateless absolute, 2..9 B src / 6..14 B rep)
//   - F2: serval::StreamRelativeFrame (b=15 authenticated interval, 2 B src / 5/6/7 B rep)
//   - Regression guard proving StreamCompactFrame (M2-Var) remains 100% untouched.

#include "serval/serval.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#if defined(__linux__)
# include <sched.h>
#endif

namespace {

using serval::ByteSpan;
using serval::ConstByteSpan;
using serval::RepairHeader;
using serval::Status;
using serval::StreamCompactFrame;
using serval::StreamConfig;
using serval::StreamDecoder;
using serval::StreamEncoder;
using serval::StreamParityField;
using serval::StreamRelativeFrame;
using serval::StreamShortFrame;
using serval::Workspace;

int g_failures = 0;
uint64_t g_assertions = 0u;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_assertions;                                                                 \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);      \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

#define REQUIRE(expr)                                                                   \
    do {                                                                                \
        ++g_assertions;                                                                 \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FATAL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);     \
            ++g_failures;                                                               \
            return;                                                                     \
        }                                                                               \
    } while (0)

constexpr RepairHeader make_hdr(uint64_t ws,
                                uint64_t win_len,
                                uint32_t coord,
                                bool gf32 = false,
                                uint64_t rseq = 12345u) noexcept {
    RepairHeader h{};
    h.win_start = ws;
    h.win_end_exclusive = ws + win_len;
    h.repair_seq = rseq;
    h.repair_coord = coord;
    h.flags = gf32 ? serval::kRepairFlagParityGf32 : uint16_t{0u};
    h.reserved = 0u;
    return h;
}

constexpr bool repair_eq_no_seq(const RepairHeader& a, const RepairHeader& b) noexcept {
    return a.win_start == b.win_start &&
           a.win_end_exclusive == b.win_end_exclusive &&
           a.repair_coord == b.repair_coord &&
           a.flags == b.flags &&
           a.reserved == b.reserved &&
           b.repair_seq == 0u;
}

template <typename T>
void snapshot_bytes(const T& obj, uint8_t* dst) noexcept {
    std::memcpy(dst, static_cast<const void*>(&obj), sizeof(T));
}

template <typename T>
bool bytes_unchanged(const T& obj, const uint8_t* snap) noexcept {
    return std::memcmp(static_cast<const void*>(&obj), snap, sizeof(T)) == 0;
}

// ============================================================================
// Compile-Time constexpr Proofs (Exercises std::is_constant_evaluated() Paths)
// ============================================================================

constexpr bool verify_constexpr_short_frame() noexcept {
    uint8_t buf[16]{};
    size_t w = 0u;
    size_t c = 0u;
    StreamShortFrame out{};

    // Source across all 6 canonical widths
    constexpr uint64_t seqs[6] = {
        0u,
        256u,
        65536u,
        16777216u,
        uint64_t{1u} << 32u,
        uint64_t{1u} << 48u,
    };
    constexpr size_t exp_sizes[6] = {2u, 3u, 4u, 5u, 7u, 9u};
    constexpr uint8_t exp_tags[6] = {0xC4u, 0xC5u, 0xC6u, 0xC1u, 0xC2u, 0xC3u};
    for (size_t i = 0u; i < 6u; ++i) {
        if (StreamShortFrame::source_serialized_size(seqs[i]) != exp_sizes[i]) {
            return false;
        }
        if (StreamShortFrame::serialize_source(seqs[i], ByteSpan{buf, sizeof(buf)}, w) !=
            Status::Ok) {
            return false;
        }
        if (w != exp_sizes[i] || buf[0] != exp_tags[i]) {
            return false;
        }
        if (StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{buf, 1u}) != exp_sizes[i]) {
            return false;
        }
        if (StreamShortFrame::deserialize(ConstByteSpan{buf, w}, out, c) != Status::Ok) {
            return false;
        }
        if (c != exp_sizes[i] || out.kind != StreamShortFrame::Kind::Source ||
            out.source_seq != seqs[i]) {
            return false;
        }
    }

    // Short anchored GF16 repair (0xC7/C8/C9) + M2-Var fallback (W=257, GF32, 0xC0)
    const RepairHeader r_c7 = make_hdr(42u, 64u, 0x8007u, false);
    const RepairHeader r_c8 = make_hdr(70000u, 256u, 0xFFFFu, false);
    const RepairHeader r_c9 = make_hdr(0x01000000ULL, 1u, 0x8000u, false);
    const RepairHeader r_fb = make_hdr(42u, 257u, 0x8007u, false);
    const RepairHeader r_32 = make_hdr(42u, 64u, 0x800007u, true);
    const RepairHeader reps[5] = {r_c7, r_c8, r_c9, r_fb, r_32};
    const size_t rep_sz[5] = {6u, 7u, 8u, 8u, 9u};
    for (size_t i = 0u; i < 5u; ++i) {
        if (StreamShortFrame::repair_serialized_size(reps[i]) != rep_sz[i]) {
            return false;
        }
        if (StreamShortFrame::serialize_repair(reps[i], ByteSpan{buf, sizeof(buf)}, w) !=
            Status::Ok) {
            return false;
        }
        if (w != rep_sz[i]) {
            return false;
        }
        if (StreamShortFrame::deserialize(ConstByteSpan{buf, w}, out, c) != Status::Ok) {
            return false;
        }
        if (c != rep_sz[i] || out.kind != StreamShortFrame::Kind::Repair ||
            !repair_eq_no_seq(reps[i], out.repair)) {
            return false;
        }
    }

    // Reject M2-Var encoding when 0xC7 applies
    if (r_c7.serialize_compact(ByteSpan{buf, sizeof(buf)}, w) != Status::Ok || w != 8u) {
        return false;
    }
    if (StreamShortFrame::deserialize(ConstByteSpan{buf, w}, out, c) != Status::InvalidArgument) {
        return false;
    }

    // Reject reserved tag 0xCA and meta bit 23 == 1
    const uint8_t res_tag[2] = {0xCAu, 0x00u};
    if (StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{res_tag, 1u}) != 0u) {
        return false;
    }
    if (StreamShortFrame::deserialize(ConstByteSpan{res_tag, 2u}, out, c) !=
        Status::InvalidArgument) {
        return false;
    }
    const uint8_t bad_meta[6] = {0xC7u, 0x01u, 0x00u, 0x00u, 0x00u, 0x80u};
    if (StreamShortFrame::deserialize(ConstByteSpan{bad_meta, 6u}, out, c) !=
        Status::InvalidArgument) {
        return false;
    }

    // Asymmetric literal wire vectors for 0xC7 (6 B), 0xC8 (7 B), and 0xC9 (8 B)
    {
        const RepairHeader lit_c7 = make_hdr(0x1234u, 0x56u, 0xAB4Au, false);
        const uint8_t exp_c7[6] = {0xC7u, 0x34u, 0x12u, 0x55u, 0x4Au, 0x2Bu};
        if (StreamShortFrame::serialize_repair(lit_c7, ByteSpan{buf, sizeof(buf)}, w) != Status::Ok ||
            w != 6u) {
            return false;
        }
        for (size_t i = 0u; i < 6u; ++i) {
            if (buf[i] != exp_c7[i]) {
                return false;
            }
        }
        if (StreamShortFrame::deserialize(ConstByteSpan{exp_c7, 6u}, out, c) != Status::Ok ||
            c != 6u || out.kind != StreamShortFrame::Kind::Repair ||
            !repair_eq_no_seq(lit_c7, out.repair)) {
            return false;
        }

        const RepairHeader lit_c8 = make_hdr(0x051234u, 0xABu, 0xD319u, false);
        const uint8_t exp_c8[7] = {0xC8u, 0x34u, 0x12u, 0x05u, 0xAAu, 0x19u, 0x53u};
        if (StreamShortFrame::serialize_repair(lit_c8, ByteSpan{buf, sizeof(buf)}, w) != Status::Ok ||
            w != 7u) {
            return false;
        }
        for (size_t i = 0u; i < 7u; ++i) {
            if (buf[i] != exp_c8[i]) {
                return false;
            }
        }
        if (StreamShortFrame::deserialize(ConstByteSpan{exp_c8, 7u}, out, c) != Status::Ok ||
            c != 7u || !repair_eq_no_seq(lit_c8, out.repair)) {
            return false;
        }

        const RepairHeader lit_c9 = make_hdr(0x07051234u, 256u, 0x9234u, false);
        const uint8_t exp_c9[8] = {0xC9u, 0x34u, 0x12u, 0x05u, 0x07u, 0xFFu, 0x34u, 0x12u};
        if (StreamShortFrame::serialize_repair(lit_c9, ByteSpan{buf, sizeof(buf)}, w) != Status::Ok ||
            w != 8u) {
            return false;
        }
        for (size_t i = 0u; i < 8u; ++i) {
            if (buf[i] != exp_c9[i]) {
                return false;
            }
        }
        if (StreamShortFrame::deserialize(ConstByteSpan{exp_c9, 8u}, out, c) != Status::Ok ||
            c != 8u || !repair_eq_no_seq(lit_c9, out.repair)) {
            return false;
        }
    }

    // Portable zero-cast constexpr count_aliases_self & aliasing checks (LP64 & ILP32)
    {
        uint8_t src_wire[16]{};
        size_t sw = 0u;
        if (StreamShortFrame::serialize_source(42u, ByteSpan{src_wire, sizeof(src_wire)}, sw) !=
            Status::Ok) {
            return false;
        }
        StreamShortFrame sf_alias{};
        sf_alias.kind = StreamShortFrame::Kind::Repair;
        sf_alias.source_seq = 0xCAFEBABEULL;
        sf_alias.repair = r_c7;
        RepairHeader rh_alias = r_c7;
        size_t unrelated = 0u;
        if (sf_alias.count_aliases_self(unrelated)) {
            return false;
        }
        auto check_short_alias = [&](auto& sf_al, auto& rh_al) constexpr -> bool {
            if constexpr (std::is_same_v<size_t, uint64_t>) {
                if (!sf_al.count_aliases_self(sf_al.source_seq) ||
                    !sf_al.count_aliases_self(sf_al.repair.win_start) ||
                    !rh_al.count_aliases_self(rh_al.win_start)) {
                    return false;
                }
                if (StreamShortFrame::deserialize(ConstByteSpan{src_wire, sw}, sf_al,
                                                  sf_al.source_seq) != Status::InvalidArgument ||
                    sf_al.source_seq != 0xCAFEBABEULL ||
                    sf_al.kind != StreamShortFrame::Kind::Repair) {
                    return false;
                }
                if (StreamShortFrame::deserialize(ConstByteSpan{src_wire, sw}, sf_al,
                                                  sf_al.repair.win_start) !=
                        Status::InvalidArgument ||
                    sf_al.repair.win_start != r_c7.win_start) {
                    return false;
                }
                uint8_t out_alias[16]{0x55u, 0x55u, 0x55u, 0x55u, 0x55u, 0x55u};
                if (StreamShortFrame::serialize_repair(
                        rh_al, ByteSpan{out_alias, sizeof(out_alias)}, rh_al.win_start) !=
                        Status::InvalidArgument ||
                    rh_al.win_start != r_c7.win_start || out_alias[0] != 0x55u) {
                    return false;
                }
            } else if constexpr (std::is_same_v<size_t, uint32_t>) {
                if (!sf_al.count_aliases_self(sf_al.repair.repair_coord) ||
                    !rh_al.count_aliases_self(rh_al.repair_coord)) {
                    return false;
                }
                if (StreamShortFrame::deserialize(ConstByteSpan{src_wire, sw}, sf_al,
                                                  sf_al.repair.repair_coord) !=
                        Status::InvalidArgument ||
                    sf_al.repair.repair_coord != r_c7.repair_coord) {
                    return false;
                }
                uint8_t out_alias[16]{0x55u, 0x55u, 0x55u, 0x55u, 0x55u, 0x55u};
                if (StreamShortFrame::serialize_repair(
                        rh_al, ByteSpan{out_alias, sizeof(out_alias)}, rh_al.repair_coord) !=
                        Status::InvalidArgument ||
                    rh_al.repair_coord != r_c7.repair_coord || out_alias[0] != 0x55u) {
                    return false;
                }
            }
            return true;
        };
        if (!check_short_alias(sf_alias, rh_alias)) {
            return false;
        }
    }
    return true;
}

constexpr bool verify_constexpr_relative_frame() noexcept {
    uint8_t buf[16]{};
    size_t w = 0u;
    size_t c = 0u;
    StreamRelativeFrame out{};

    // 2 B source across 32,768 wraparound
    if (StreamRelativeFrame::serialize_source(32770u, ByteSpan{buf, sizeof(buf)}, w) != Status::Ok) {
        return false;
    }
    if (w != 2u || buf[0] != 0x00u || buf[1] != 0x02u) {
        return false;
    }
    if (StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 32760u, 32780u, out, c) !=
        Status::Ok) {
        return false;
    }
    if (c != 2u || out.kind != StreamRelativeFrame::Kind::Source || out.source_seq != 32770u) {
        return false;
    }

    // 5 B tiny GF16 witness (ws=0, W=1, coord=0x8000 -> C0 00 00 00 00)
    const RepairHeader r_tiny = make_hdr(0u, 1u, 0x8000u, false);
    if (StreamRelativeFrame::serialize_repair(r_tiny, ByteSpan{buf, sizeof(buf)}, w) != Status::Ok) {
        return false;
    }
    if (w != 5u || buf[0] != 0xC0u || buf[1] != 0u || buf[2] != 0u || buf[3] != 0u || buf[4] != 0u) {
        return false;
    }
    if (StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 0u, 100u, out, c) != Status::Ok ||
        c != 5u || !repair_eq_no_seq(r_tiny, out.repair)) {
        return false;
    }

    // 6 B full GF16 (W=257) + reject 6 B alias witness (80 00 00 00 00 00)
    const RepairHeader r_full16 = make_hdr(32765u, 257u, 0xFFFFu, false);
    if (StreamRelativeFrame::serialize_repair(r_full16, ByteSpan{buf, sizeof(buf)}, w) !=
            Status::Ok ||
        w != 6u) {
        return false;
    }
    if (StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 32700u, 32900u, out, c) !=
            Status::Ok ||
        c != 6u || !repair_eq_no_seq(r_full16, out.repair)) {
        return false;
    }
    const uint8_t alias6[6] = {0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u};
    if (StreamRelativeFrame::deserialize(ConstByteSpan{alias6, 6u}, 0u, 100u, out, c) !=
        Status::InvalidArgument) {
        return false;
    }

    // 7 B full GF32 (W=1) + reserved 1001xxxx / 1011xxxx rejection
    const RepairHeader r_gf32 = make_hdr(999u, 1u, 0xFFFFFFu, true);
    if (StreamRelativeFrame::serialize_repair(r_gf32, ByteSpan{buf, sizeof(buf)}, w) !=
            Status::Ok ||
        w != 7u) {
        return false;
    }
    if (StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 900u, 1100u, out, c) !=
            Status::Ok ||
        c != 7u || !repair_eq_no_seq(r_gf32, out.repair)) {
        return false;
    }
    const uint8_t res9[7] = {0x90u, 0u, 0u, 0u, 0u, 0u, 0u};
    const uint8_t resB[7] = {0xB0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (StreamRelativeFrame::deserialize(ConstByteSpan{res9, 7u}, 0u, 100u, out, c) !=
            Status::InvalidArgument ||
        StreamRelativeFrame::deserialize(ConstByteSpan{resB, 7u}, 0u, 100u, out, c) !=
            Status::InvalidArgument) {
        return false;
    }

    // Asymmetric literal wire vectors for 5 B tiny GF16, 6 B full GF16, and 7 B full GF32
    {
        const RepairHeader lit5 = make_hdr(0x15A3u, 0x4Eu, 0xAB19u, false);
        const uint8_t exp5[5] = {0xCAu, 0xD1u, 0xABu, 0x19u, 0x4Du};
        if (StreamRelativeFrame::serialize_repair(lit5, ByteSpan{buf, sizeof(buf)}, w) !=
                Status::Ok ||
            w != 5u) {
            return false;
        }
        for (size_t i = 0u; i < 5u; ++i) {
            if (buf[i] != exp5[i]) {
                return false;
            }
        }
        if (StreamRelativeFrame::deserialize(ConstByteSpan{exp5, 5u}, 0x1500u, 0x1600u, out, c) !=
                Status::Ok ||
            c != 5u || !repair_eq_no_seq(lit5, out.repair)) {
            return false;
        }

        const RepairHeader lit6 = make_hdr(0x35A3u, 0x0247u, 0xDB19u, false);
        const uint8_t exp6[6] = {0x86u, 0xB4u, 0x61u, 0x23u, 0x5Bu, 0x19u};
        if (StreamRelativeFrame::serialize_repair(lit6, ByteSpan{buf, sizeof(buf)}, w) !=
                Status::Ok ||
            w != 6u) {
            return false;
        }
        for (size_t i = 0u; i < 6u; ++i) {
            if (buf[i] != exp6[i]) {
                return false;
            }
        }
        if (StreamRelativeFrame::deserialize(ConstByteSpan{exp6, 6u}, 0x3500u, 0x3600u, out, c) !=
                Status::Ok ||
            c != 6u || !repair_eq_no_seq(lit6, out.repair)) {
            return false;
        }

        const RepairHeader lit7 = make_hdr(0x2A55u, 0x0135u, 0xB5A7C9u, true);
        const uint8_t exp7[7] = {0xA5u, 0x4Au, 0xA0u, 0x9Au, 0x35u, 0xA7u, 0xC9u};
        if (StreamRelativeFrame::serialize_repair(lit7, ByteSpan{buf, sizeof(buf)}, w) !=
                Status::Ok ||
            w != 7u) {
            return false;
        }
        for (size_t i = 0u; i < 7u; ++i) {
            if (buf[i] != exp7[i]) {
                return false;
            }
        }
        if (StreamRelativeFrame::deserialize(ConstByteSpan{exp7, 7u}, 0x2A00u, 0x2B00u, out, c) !=
                Status::Ok ||
            c != 7u || !repair_eq_no_seq(lit7, out.repair)) {
            return false;
        }
    }

    // Portable zero-cast constexpr count_aliases_self & aliasing checks (LP64 & ILP32)
    {
        uint8_t src_wire[8]{};
        size_t sw = 0u;
        if (StreamRelativeFrame::serialize_source(10u, ByteSpan{src_wire, sizeof(src_wire)}, sw) !=
            Status::Ok) {
            return false;
        }
        StreamRelativeFrame rf_alias{};
        rf_alias.kind = StreamRelativeFrame::Kind::Repair;
        rf_alias.source_seq = 0xCAFEBABEULL;
        rf_alias.repair = r_tiny;
        RepairHeader rh_alias = r_tiny;
        size_t unrelated = 0u;
        if (rf_alias.count_aliases_self(unrelated)) {
            return false;
        }
        auto check_rel_alias = [&](auto& rf_al, auto& rh_al) constexpr -> bool {
            if constexpr (std::is_same_v<size_t, uint64_t>) {
                if (!rf_al.count_aliases_self(rf_al.source_seq) ||
                    !rf_al.count_aliases_self(rf_al.repair.win_start)) {
                    return false;
                }
                if (StreamRelativeFrame::deserialize(ConstByteSpan{src_wire, sw}, 0u, 100u, rf_al,
                                                     rf_al.source_seq) != Status::InvalidArgument ||
                    rf_al.source_seq != 0xCAFEBABEULL ||
                    rf_al.kind != StreamRelativeFrame::Kind::Repair) {
                    return false;
                }
                if (StreamRelativeFrame::deserialize(ConstByteSpan{src_wire, sw}, 0u, 100u, rf_al,
                                                     rf_al.repair.win_start) !=
                        Status::InvalidArgument ||
                    rf_al.repair.win_start != r_tiny.win_start) {
                    return false;
                }
                uint8_t out_alias[8]{0x55u, 0x55u, 0x55u, 0x55u, 0x55u};
                if (StreamRelativeFrame::serialize_repair(
                        rh_al, ByteSpan{out_alias, sizeof(out_alias)}, rh_al.win_start) !=
                        Status::InvalidArgument ||
                    rh_al.win_start != r_tiny.win_start || out_alias[0] != 0x55u) {
                    return false;
                }
            } else if constexpr (std::is_same_v<size_t, uint32_t>) {
                if (!rf_al.count_aliases_self(rf_al.repair.repair_coord)) {
                    return false;
                }
                if (StreamRelativeFrame::deserialize(ConstByteSpan{src_wire, sw}, 0u, 100u, rf_al,
                                                     rf_al.repair.repair_coord) !=
                        Status::InvalidArgument ||
                    rf_al.repair.repair_coord != r_tiny.repair_coord) {
                    return false;
                }
                uint8_t out_alias[8]{0x55u, 0x55u, 0x55u, 0x55u, 0x55u};
                if (StreamRelativeFrame::serialize_repair(
                        rh_al, ByteSpan{out_alias, sizeof(out_alias)}, rh_al.repair_coord) !=
                        Status::InvalidArgument ||
                    rh_al.repair_coord != r_tiny.repair_coord || out_alias[0] != 0x55u) {
                    return false;
                }
            }
            return true;
        };
        if (!check_rel_alias(rf_alias, rh_alias)) {
            return false;
        }
    }
    return true;
}

static_assert(verify_constexpr_short_frame(), "StreamShortFrame constexpr verification failed");
static_assert(verify_constexpr_relative_frame(), "StreamRelativeFrame constexpr verification failed");
static_assert(StreamCompactFrame::kMinBytes == 5u && StreamCompactFrame::kMaxBytes == 14u,
              "StreamCompactFrame M2-Var constants must remain untouched");
static_assert(StreamShortFrame::kMinBytes == 2u &&
                  StreamShortFrame::kMinRepairBytes == 6u &&
                  StreamShortFrame::kMaxBytes == 14u &&
                  StreamShortFrame::kShortRepairMaxWindow == 256u &&
                  StreamShortFrame::kShortRepairMaxWinStart == (uint64_t{1u} << 32u),
              "StreamShortFrame public constants mismatch");
static_assert(StreamRelativeFrame::kMinBytes == 2u &&
                  StreamRelativeFrame::kSourceBytes == 2u &&
                  StreamRelativeFrame::kTinyRepairBytes == 5u &&
                  StreamRelativeFrame::kFullGf16Bytes == 6u &&
                  StreamRelativeFrame::kFullGf32Bytes == 7u &&
                  StreamRelativeFrame::kMaxBytes == 7u &&
                  StreamRelativeFrame::kTinyRepairMaxWindow == 256u &&
                  StreamRelativeFrame::kMaxSpan == 32768u,
              "StreamRelativeFrame public constants mismatch");
static_assert(std::is_same_v<cheetah_rateless::StreamShortFrame, serval::StreamShortFrame>,
              "cheetah_rateless::StreamShortFrame alias mismatch");
static_assert(std::is_same_v<cheetah_rateless::StreamRelativeFrame, serval::StreamRelativeFrame>,
              "cheetah_rateless::StreamRelativeFrame alias mismatch");
#if !defined(SERVAL_NO_CHEETAH_ALIAS)
static_assert(std::is_same_v<cheetah::StreamShortFrame, serval::StreamShortFrame>,
              "cheetah::StreamShortFrame alias mismatch");
static_assert(std::is_same_v<cheetah::StreamRelativeFrame, serval::StreamRelativeFrame>,
              "cheetah::StreamRelativeFrame alias mismatch");
#endif

// ============================================================================
// 1. StreamCompactFrame (M2-Var) Untouched Regression Guard (F3 = NO-GO)
// ============================================================================

void test_compact_frame_untouched() {
    CHECK(StreamCompactFrame::kMinBytes == 5u);
    CHECK(StreamCompactFrame::kMaxBytes == 14u);
    CHECK(StreamCompactFrame::source_serialized_size(0u) == 5u);
    CHECK(StreamCompactFrame::source_serialized_size(42u) == 5u);
    // 0xC4..0xFF must ALL remain rejected by StreamCompactFrame!
    for (uint32_t t = 0xC4u; t <= 0xFFu; ++t) {
        uint8_t raw[16]{};
        raw[0] = static_cast<uint8_t>(t);
        CHECK(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{raw, 1u}) == 0u);
        StreamCompactFrame out{};
        size_t consumed = 999u;
        CHECK(StreamCompactFrame::deserialize(ConstByteSpan{raw, sizeof(raw)}, out, consumed) ==
              Status::InvalidArgument);
        CHECK(consumed == 999u);
    }
}

// ============================================================================
// 2. Exhaustive StreamShortFrame (F1) Runtime Tests
// ============================================================================

void test_short_frame_exhaustive() {
    // 2a. All-256-tag prefix inspection
    for (uint32_t t = 0u; t <= 0xFFu; ++t) {
        uint8_t b1 = static_cast<uint8_t>(t);
        const size_t sz1 = StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{&b1, 1u});
        if (t < 0xC0u) {
            const uint32_t hi = t >> 6u;
            const size_t meta_b = ((t & 0x20u) != 0u) ? 4u : 3u;
            const size_t ws_b = (hi == 0u) ? 4u : ((hi == 1u) ? 6u : 8u);
            CHECK(sz1 == 1u + meta_b + ws_b);
        } else if (t == 0xC0u) {
            // 11-byte prefix contract retained for 0xC0
            CHECK(sz1 == 0u);
            uint8_t c0[14]{};
            c0[0] = 0xC0u;
            for (size_t plen = 1u; plen <= 10u; ++plen) {
                CHECK(StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{c0, plen}) == 0u);
            }
            c0[10] = 0x00u;
            CHECK(StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{c0, 11u}) == 13u);
            c0[10] = 0x80u;
            CHECK(StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{c0, 11u}) == 14u);
        } else if (t == 0xC1u) {
            CHECK(sz1 == 5u);
        } else if (t == 0xC2u) {
            CHECK(sz1 == 7u);
        } else if (t == 0xC3u) {
            CHECK(sz1 == 9u);
        } else if (t == 0xC4u) {
            CHECK(sz1 == 2u);
        } else if (t == 0xC5u) {
            CHECK(sz1 == 3u);
        } else if (t == 0xC6u) {
            CHECK(sz1 == 4u);
        } else if (t == 0xC7u) {
            CHECK(sz1 == 6u);
        } else if (t == 0xC8u) {
            CHECK(sz1 == 7u);
        } else if (t == 0xC9u) {
            CHECK(sz1 == 8u);
        } else {
            // 0xCA..0xFF reserved
            CHECK(sz1 == 0u);
            uint8_t bad[16]{};
            bad[0] = static_cast<uint8_t>(t);
            StreamShortFrame out{};
            std::memset(static_cast<void*>(&out), 0xA5, sizeof(out));
            uint8_t snap[sizeof(out)]{};
            snapshot_bytes(out, snap);
            size_t consumed = 777u;
            CHECK(StreamShortFrame::deserialize(ConstByteSpan{bad, 1u}, out, consumed) ==
                  Status::InvalidArgument);
            CHECK(StreamShortFrame::deserialize(ConstByteSpan{bad, sizeof(bad)}, out, consumed) ==
                  Status::InvalidArgument);
            CHECK(bytes_unchanged(out, snap));
            CHECK(consumed == 777u);
        }
    }

    // 2b. Source boundaries across all 6 canonical widths + out-of-range rejection
    struct SrcCase {
        uint64_t seq;
        size_t size;
        uint8_t tag;
    };
    const SrcCase src_cases[] = {
        {0u, 2u, 0xC4u},
        {1u, 2u, 0xC4u},
        {255u, 2u, 0xC4u},
        {256u, 3u, 0xC5u},
        {65535u, 3u, 0xC5u},
        {65536u, 4u, 0xC6u},
        {16777215u, 4u, 0xC6u},
        {16777216u, 5u, 0xC1u},
        {0xFFFFFFFFULL, 5u, 0xC1u},
        {0x100000000ULL, 7u, 0xC2u},
        {0xFFFFFFFFFFFFULL, 7u, 0xC2u},
        {0x1000000000000ULL, 9u, 0xC3u},
        {serval::kStreamMaxSequence, 9u, 0xC3u},
    };
    for (const SrcCase& sc : src_cases) {
        CHECK(StreamShortFrame::source_serialized_size(sc.seq) == sc.size);
        uint8_t buf[16]{};
        std::memset(buf, 0xEE, sizeof(buf));
        size_t written = 999u;
        REQUIRE(StreamShortFrame::serialize_source(sc.seq, ByteSpan{buf, sizeof(buf)}, written) ==
                Status::Ok);
        CHECK(written == sc.size);
        CHECK(buf[0] == sc.tag);
        // Trailing bytes beyond `written` remain untouched
        CHECK(buf[written] == 0xEEu);

        // Exact-size deserialize + trailing-bytes deserialize
        for (size_t in_len : {written, sizeof(buf)}) {
            StreamShortFrame decoded{};
            std::memset(static_cast<void*>(&decoded), 0x5A, sizeof(decoded));
            size_t consumed = 0u;
            REQUIRE(StreamShortFrame::deserialize(ConstByteSpan{buf, in_len}, decoded, consumed) ==
                    Status::Ok);
            CHECK(consumed == sc.size);
            CHECK(decoded.kind == StreamShortFrame::Kind::Source);
            CHECK(decoded.source_seq == sc.seq);
            CHECK(decoded.repair.win_start == 0u && decoded.repair.win_end_exclusive == 0u);
        }

        // Every truncation [0..written-1] -> InvalidSize without output mutation
        for (size_t trunc = 0u; trunc < written; ++trunc) {
            StreamShortFrame decoded{};
            std::memset(static_cast<void*>(&decoded), 0x5A, sizeof(decoded));
            uint8_t snap[sizeof(decoded)]{};
            snapshot_bytes(decoded, snap);
            size_t consumed = 888u;
            CHECK(StreamShortFrame::deserialize(ConstByteSpan{buf, trunc}, decoded, consumed) ==
                  Status::InvalidSize);
            CHECK(bytes_unchanged(decoded, snap));
            CHECK(consumed == 888u);
        }

        // Output buffer 1 byte too small -> InvalidSize without mutation
        {
            uint8_t small_buf[16]{};
            std::memset(small_buf, 0xCC, sizeof(small_buf));
            size_t w2 = 555u;
            CHECK(StreamShortFrame::serialize_source(
                      sc.seq, ByteSpan{small_buf, sc.size - 1u}, w2) == Status::InvalidSize);
            CHECK(small_buf[0] == 0xCCu);
            CHECK(w2 == 555u);
        }
    }

    // Reject seq > kStreamMaxSequence on both serialize & deserialize
    for (uint64_t bad_seq : {serval::kStreamMaxSequence + 1u, std::numeric_limits<uint64_t>::max()}) {
        CHECK(StreamShortFrame::source_serialized_size(bad_seq) == 0u);
        uint8_t buf[16]{};
        std::memset(buf, 0xAA, sizeof(buf));
        size_t w = 444u;
        CHECK(StreamShortFrame::serialize_source(bad_seq, ByteSpan{buf, sizeof(buf)}, w) ==
              Status::InvalidArgument);
        CHECK(buf[0] == 0xAAu && w == 444u);

        // Forge 0xC3 with bad_seq
        uint8_t wire[9]{};
        wire[0] = 0xC3u;
        for (size_t i = 0u; i < 8u; ++i) {
            wire[1u + i] = static_cast<uint8_t>((bad_seq >> (i * 8u)) & 0xFFu);
        }
        StreamShortFrame out{};
        size_t c = 333u;
        CHECK(StreamShortFrame::deserialize(ConstByteSpan{wire, sizeof(wire)}, out, c) ==
              Status::InvalidArgument);
        CHECK(c == 333u);
    }

    // Reject non-canonical over-wide source tags (0xC5/C6/C1/C2/C3 encoding smaller values)
    struct NonCanonSrc {
        uint8_t tag;
        size_t len;
        uint64_t val;
    };
    const NonCanonSrc non_canon_srcs[] = {
        {0xC5u, 3u, 0u},
        {0xC5u, 3u, 255u},
        {0xC6u, 4u, 65535u},
        {0xC1u, 5u, 16777215u},
        {0xC2u, 7u, 0xFFFFFFFFULL},
        {0xC3u, 9u, 0xFFFFFFFFFFFFULL},
    };
    for (const NonCanonSrc& nc : non_canon_srcs) {
        uint8_t wire[9]{};
        wire[0] = nc.tag;
        for (size_t i = 0u; i < nc.len - 1u; ++i) {
            wire[1u + i] = static_cast<uint8_t>((nc.val >> (i * 8u)) & 0xFFu);
        }
        StreamShortFrame out{};
        std::memset(static_cast<void*>(&out), 0x33, sizeof(out));
        uint8_t snap[sizeof(out)]{};
        snapshot_bytes(out, snap);
        size_t c = 222u;
        CHECK(StreamShortFrame::deserialize(ConstByteSpan{wire, nc.len}, out, c) ==
              Status::InvalidArgument);
        CHECK(bytes_unchanged(out, snap));
        CHECK(c == 222u);
    }

    // 2c. Short anchored GF16 repair boundaries (0xC7/C8/C9) + M2-Var canonicality rejection
    const uint64_t short_ws[] = {0u, 255u, 256u, 65535u, 65536u, 16777215u, 16777216u, 0xFFFFFFFFULL};
    const uint64_t short_lens[] = {1u, 2u, 16u, 64u, 128u, 255u, 256u};
    const uint32_t gf16_coords[] = {0x8000u, 0x8001u, 0xBFFFu, 0xFFFFu};
    for (uint64_t ws : short_ws) {
        const size_t exp_sz = (ws < 65536u) ? 6u : ((ws < 16777216u) ? 7u : 8u);
        const uint8_t exp_tag = (exp_sz == 6u) ? 0xC7u : ((exp_sz == 7u) ? 0xC8u : 0xC9u);
        for (uint64_t wl : short_lens) {
            for (uint32_t rc : gf16_coords) {
                const RepairHeader h = make_hdr(ws, wl, rc, false, 777u);
                CHECK(StreamShortFrame::is_short_repair(h));
                CHECK(StreamShortFrame::repair_serialized_size(h) == exp_sz);

                uint8_t buf[16]{};
                size_t w = 0u;
                REQUIRE(StreamShortFrame::serialize_repair(h, ByteSpan{buf, sizeof(buf)}, w) ==
                        Status::Ok);
                CHECK(w == exp_sz);
                CHECK(buf[0] == exp_tag);
                CHECK((buf[w - 1u] & 0x80u) == 0u);  // meta bit 23 == 0

                StreamShortFrame out{};
                size_t c = 0u;
                REQUIRE(StreamShortFrame::deserialize(ConstByteSpan{buf, w}, out, c) == Status::Ok);
                CHECK(c == exp_sz);
                CHECK(out.kind == StreamShortFrame::Kind::Repair);
                CHECK(out.source_seq == 0u);
                CHECK(repair_eq_no_seq(h, out.repair));

                // Flipping meta bit 23 -> MUST reject!
                buf[w - 1u] |= 0x80u;
                size_t c_bad = 666u;
                CHECK(StreamShortFrame::deserialize(ConstByteSpan{buf, w}, out, c_bad) ==
                      Status::InvalidArgument);
                CHECK(c_bad == 666u);

                // Encoding the SAME header via M2-Var MUST be rejected by StreamShortFrame!
                uint8_t m2var[16]{};
                size_t m2w = 0u;
                REQUIRE(h.serialize_compact(ByteSpan{m2var, sizeof(m2var)}, m2w) == Status::Ok);
                StreamCompactFrame cf{};
                size_t cfc = 0u;
                CHECK(StreamCompactFrame::deserialize(ConstByteSpan{m2var, m2w}, cf, cfc) ==
                      Status::Ok);
                StreamShortFrame sf_reject{};
                std::memset(static_cast<void*>(&sf_reject), 0x77, sizeof(sf_reject));
                uint8_t sf_snap[sizeof(sf_reject)]{};
                snapshot_bytes(sf_reject, sf_snap);
                size_t sfc = 555u;
                CHECK(StreamShortFrame::deserialize(ConstByteSpan{m2var, m2w}, sf_reject, sfc) ==
                      Status::InvalidArgument);
                CHECK(bytes_unchanged(sf_reject, sf_snap));
                CHECK(sfc == 555u);
            }
        }
    }

    // Reject non-canonical over-wide 0xC8 (ws < 2^16) and 0xC9 (ws < 2^24)
    {
        const uint8_t bad_c8[7] = {0xC8u, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x00u};
        const uint8_t bad_c9[8] = {0xC9u, 0xFFu, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x00u};
        StreamShortFrame out{};
        size_t c = 444u;
        CHECK(StreamShortFrame::deserialize(ConstByteSpan{bad_c8, sizeof(bad_c8)}, out, c) ==
              Status::InvalidArgument);
        CHECK(StreamShortFrame::deserialize(ConstByteSpan{bad_c9, sizeof(bad_c9)}, out, c) ==
              Status::InvalidArgument);
        CHECK(c == 444u);
    }

    // 2d. Canonical M2-Var fallback acceptance (W >= 257 GF16, ws >= 2^32 GF16, GF32, 0xC0 escape)
    struct FallbackRep {
        RepairHeader hdr;
        size_t exp_size;
    };
    const FallbackRep fallbacks[] = {
        {make_hdr(0u, 257u, 0x8003u, false), 8u},
        {make_hdr(100u, 16384u, 0xFFFFu, false), 8u},
        {make_hdr(0x100000000ULL, 64u, 0x8003u, false), 10u},
        {make_hdr(0x1000000000000ULL, 1u, 0x8000u, false), 12u},
        {make_hdr(0u, 1u, 0x800000u, true), 9u},
        {make_hdr(100u, 256u, 0xFFFFFFu, true), 9u},
        {make_hdr(0x100000000ULL, 16384u, 0x800005u, true), 11u},
        {make_hdr(0x1000000000000ULL, 16u, 0x800005u, true), 13u},
        // 0xC0 general escapes: empty window, non-anchored coord, window > 16384
        {make_hdr(50u, 0u, 0x8003u, false), 13u},
        {make_hdr(50u, 0u, 0x800003u, true), 14u},
        {make_hdr(50u, 16u, 0x0001u, false), 13u},
        {make_hdr(50u, 16385u, 0x800003u, true), 14u},
    };
    for (const FallbackRep& fb : fallbacks) {
        CHECK(!StreamShortFrame::is_short_repair(fb.hdr));
        CHECK(StreamShortFrame::repair_serialized_size(fb.hdr) == fb.exp_size);
        uint8_t buf[16]{};
        size_t w = 0u;
        REQUIRE(StreamShortFrame::serialize_repair(fb.hdr, ByteSpan{buf, sizeof(buf)}, w) ==
                Status::Ok);
        CHECK(w == fb.exp_size);
        StreamShortFrame out{};
        size_t c = 0u;
        REQUIRE(StreamShortFrame::deserialize(ConstByteSpan{buf, w}, out, c) == Status::Ok);
        CHECK(c == fb.exp_size);
        CHECK(out.kind == StreamShortFrame::Kind::Repair);
        CHECK(repair_eq_no_seq(fb.hdr, out.repair));

        // Truncations on fallback (including 0xC0 lengths 0..13)
        for (size_t trunc = 0u; trunc < w; ++trunc) {
            size_t c_tr = 999u;
            CHECK(StreamShortFrame::deserialize(ConstByteSpan{buf, trunc}, out, c_tr) ==
                  Status::InvalidSize);
            CHECK(c_tr == 999u);
        }
    }

    // 2e. Null, size-before-validity, second-stage out_cap < need, wrap, and overlap checks
    {
        size_t w = 111u;
        uint8_t buf[16]{};
        std::memset(buf, 0xA5, sizeof(buf));
        const uint8_t buf_snap[16] = {
            0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u,
            0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u,
        };
        const RepairHeader good = make_hdr(10u, 16u, 0x8001u, false);
        RepairHeader invalid_hdr = good;
        invalid_hdr.reserved = 1u;

        StreamShortFrame clean_f{};
        std::memset(static_cast<void*>(&clean_f), 0x5Au, sizeof(clean_f));
        uint8_t f_snap[sizeof(clean_f)]{};
        snapshot_bytes(clean_f, f_snap);

        CHECK(StreamShortFrame::serialize_source(1u, ByteSpan{}, w) == Status::InvalidArgument);
        CHECK(StreamShortFrame::serialize_repair(good, ByteSpan{}, w) == Status::InvalidArgument);
        // Size-before-validity precedence: out_cap < min_bytes beats invalid seq / invalid hdr!
        CHECK(StreamShortFrame::serialize_source(serval::kStreamMaxSequence + 1u, ByteSpan{buf, 1u},
                                                 w) == Status::InvalidSize);
        CHECK(StreamShortFrame::serialize_repair(invalid_hdr, ByteSpan{buf, 5u}, w) ==
              Status::InvalidSize);
        CHECK(StreamShortFrame::serialize_repair(invalid_hdr, ByteSpan{buf, sizeof(buf)}, w) ==
              Status::InvalidArgument);
        // Second-stage out_cap < need where out_cap >= min_repair_bytes across EVERY tier (7..14 B)
        const RepairHeader tier_reps[] = {
            make_hdr(65536u, 64u, 0x8003u, false),               // 7 B (0xC8)
            make_hdr(16777216u, 64u, 0x8003u, false),            // 8 B (0xC9)
            make_hdr(100u, 257u, 0x8003u, false),                // 8 B M2-Var GF16
            make_hdr(100u, 64u, 0x800003u, true),                // 9 B M2-Var GF32 (< 2^32)
            make_hdr(0x100000000ULL, 64u, 0x8003u, false),       // 10 B M2-Var GF16 (< 2^48)
            make_hdr(0x100000000ULL, 64u, 0x800003u, true),      // 11 B M2-Var GF32 (< 2^48)
            make_hdr(0x1000000000000ULL, 64u, 0x8003u, false),   // 12 B M2-Var GF16 (>= 2^48)
            make_hdr(0x1000000000000ULL, 64u, 0x800003u, true),  // 13 B M2-Var GF32 (>= 2^48)
            make_hdr(50u, 0u, 0x8003u, false),                   // 13 B 0xC0 GF16
            make_hdr(50u, 0u, 0x800003u, true),                  // 14 B 0xC0 GF32
        };
        const size_t tier_need[] = {7u, 8u, 8u, 9u, 10u, 11u, 12u, 13u, 13u, 14u};
        for (size_t i = 0u; i < 10u; ++i) {
            CHECK(StreamShortFrame::repair_serialized_size(tier_reps[i]) == tier_need[i]);
            CHECK(StreamShortFrame::serialize_repair(
                      tier_reps[i], ByteSpan{buf, tier_need[i] - 1u}, w) == Status::InvalidSize);
        }
        CHECK(StreamShortFrame::serialize_source(256u, ByteSpan{buf, 2u}, w) ==
              Status::InvalidSize);
        CHECK(std::memcmp(buf, buf_snap, sizeof(buf)) == 0 && w == 111u);

        CHECK(StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{}) == 0u);
        CHECK(StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{buf, 0u}) == 0u);
        CHECK(StreamShortFrame::deserialize(ConstByteSpan{}, clean_f, w) ==
              Status::InvalidArgument);
        CHECK(bytes_unchanged(clean_f, f_snap) && w == 111u);

        // Overlap out with out_written (placement-new inside a real byte array -> zero span UB!)
        alignas(size_t) uint8_t sz_store[64]{};
        std::memset(sz_store, 0xA5, sizeof(sz_store));
        auto* sz_p = new (sz_store) size_t(111u);
        uint8_t sz_snap[sizeof(sz_store)]{};
        std::memcpy(sz_snap, sz_store, sizeof(sz_store));
        CHECK(StreamShortFrame::serialize_source(1u, ByteSpan{sz_store, 16u}, *sz_p) ==
              Status::InvalidArgument);
        CHECK(StreamShortFrame::serialize_repair(good, ByteSpan{sz_store, 16u}, *sz_p) ==
              Status::InvalidArgument);
        CHECK(std::memcmp(sz_store, sz_snap, sizeof(sz_store)) == 0 && *sz_p == 111u);

        // Overlap hdr with out (placement-new inside a real byte array -> zero span UB!)
        alignas(RepairHeader) uint8_t hdr_store[64]{};
        std::memset(hdr_store, 0xA5, sizeof(hdr_store));
        auto* hdr_p = new (hdr_store) RepairHeader(good);
        uint8_t hdr_snap[sizeof(hdr_store)]{};
        std::memcpy(hdr_snap, hdr_store, sizeof(hdr_store));
        CHECK(StreamShortFrame::serialize_repair(*hdr_p, ByteSpan{hdr_store, 16u}, w) ==
              Status::InvalidArgument);
        CHECK(std::memcmp(hdr_store, hdr_snap, sizeof(hdr_store)) == 0 && w == 111u);
        hdr_p->~RepairHeader();

        // Overlap in with out / out_consumed on deserialize (zero-init byte 0 = 0x00 -> valid 8 B tag)
        alignas(StreamShortFrame) uint8_t frame_store[sizeof(StreamShortFrame) + 16u]{};
        auto* frame_p = new (frame_store) StreamShortFrame{};
        uint8_t fb_snap[sizeof(frame_store)]{};
        std::memcpy(fb_snap, frame_store, sizeof(frame_store));
        size_t w_hold = 333u;
        CHECK(StreamShortFrame::deserialize(ConstByteSpan{frame_store, 8u}, *frame_p, w_hold) ==
              Status::InvalidArgument);
        CHECK(std::memcmp(frame_store, fb_snap, sizeof(frame_store)) == 0 && w_hold == 333u);
        frame_p->~StreamShortFrame();

        alignas(size_t) uint8_t sz_in_store[64]{};
        auto* sz_in_p = new (sz_in_store) size_t(0u);
        uint8_t sz_in_snap[sizeof(sz_in_store)]{};
        std::memcpy(sz_in_snap, sz_in_store, sizeof(sz_in_store));
        CHECK(StreamShortFrame::deserialize(ConstByteSpan{sz_in_store, 8u}, clean_f, *sz_in_p) ==
              Status::InvalidArgument);
        CHECK(bytes_unchanged(clean_f, f_snap) &&
              std::memcmp(sz_in_store, sz_in_snap, sizeof(sz_in_store)) == 0 && *sz_in_p == 0u);

        REQUIRE(StreamShortFrame::serialize_source(42u, ByteSpan{buf, sizeof(buf)}, w) ==
                Status::Ok);

        // Portable zero-cast runtime count-aliasing checks (no reinterpret_cast!)
        auto check_short_rt_alias = [&](auto& f_al, auto& rh_al) {
            uint8_t out_al[16]{};
            std::memset(out_al, 0xA5, sizeof(out_al));
            if constexpr (std::is_same_v<size_t, uint64_t>) {
                CHECK(StreamShortFrame::deserialize(ConstByteSpan{buf, w}, f_al, f_al.source_seq) ==
                      Status::InvalidArgument);
                CHECK(bytes_unchanged(f_al, f_snap));
                CHECK(StreamShortFrame::deserialize(ConstByteSpan{buf, w}, f_al,
                                                    f_al.repair.win_start) ==
                      Status::InvalidArgument);
                CHECK(bytes_unchanged(f_al, f_snap));
                CHECK(StreamShortFrame::serialize_repair(rh_al, ByteSpan{out_al, sizeof(out_al)},
                                                         rh_al.win_start) ==
                      Status::InvalidArgument);
                CHECK(std::memcmp(out_al, buf_snap, sizeof(out_al)) == 0 &&
                      rh_al.win_start == good.win_start);
            } else if constexpr (std::is_same_v<size_t, uint32_t>) {
                CHECK(StreamShortFrame::deserialize(ConstByteSpan{buf, w}, f_al,
                                                    f_al.repair.repair_coord) ==
                      Status::InvalidArgument);
                CHECK(bytes_unchanged(f_al, f_snap));
                CHECK(StreamShortFrame::serialize_repair(rh_al, ByteSpan{out_al, sizeof(out_al)},
                                                         rh_al.repair_coord) ==
                      Status::InvalidArgument);
                CHECK(std::memcmp(out_al, buf_snap, sizeof(out_al)) == 0 &&
                      rh_al.repair_coord == good.repair_coord);
            }
        };
        RepairHeader rh_rt_short = good;
        check_short_rt_alias(clean_f, rh_rt_short);

        // Zero-UB pointer wraparound verification directly on serval::detail::stream_range_wraps
        // and stream_check_disjoint_ranges{,3} using a real stack buffer + oversized length
        {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(buf);
            const size_t max_no_wrap = std::numeric_limits<uintptr_t>::max() - addr;
            CHECK(!serval::detail::stream_range_wraps(nullptr, std::numeric_limits<size_t>::max()));
            CHECK(!serval::detail::stream_range_wraps(buf, 0u));
            CHECK(!serval::detail::stream_range_wraps(buf, sizeof(buf)));
            CHECK(!serval::detail::stream_range_wraps(buf, max_no_wrap));
            if (max_no_wrap < std::numeric_limits<size_t>::max()) {
                CHECK(serval::detail::stream_range_wraps(buf, max_no_wrap + 1u));
            }
            CHECK(serval::detail::stream_range_wraps(buf, std::numeric_limits<size_t>::max()));
            CHECK(serval::detail::stream_check_disjoint_ranges(
                      buf, std::numeric_limits<size_t>::max(), &w, sizeof(w)) ==
                  Status::InvalidSize);
            CHECK(serval::detail::stream_check_disjoint_ranges3(
                      buf, sizeof(buf), &clean_f, std::numeric_limits<size_t>::max(), &w,
                      sizeof(w)) == Status::InvalidSize);
        }
    }
}

// ============================================================================
// 3. Exhaustive StreamRelativeFrame (F2, b = 15) Runtime Tests
// ============================================================================

void test_relative_frame_exhaustive() {
    // 3a. Exhaustive 1-byte encoded_size_from_prefix across all 256 tag bytes
    for (uint32_t t = 0u; t <= 0xFFu; ++t) {
        const uint8_t b = static_cast<uint8_t>(t);
        const size_t sz = StreamRelativeFrame::encoded_size_from_prefix(ConstByteSpan{&b, 1u});
        if (t < 0x80u) {
            CHECK(sz == 2u);
        } else if (t < 0x90u) {
            CHECK(sz == 6u);
        } else if (t < 0xA0u) {
            CHECK(sz == 0u);  // 1001xxxx reserved
        } else if (t < 0xB0u) {
            CHECK(sz == 7u);
        } else if (t < 0xC0u) {
            CHECK(sz == 0u);  // 1011xxxx reserved
        } else {
            CHECK(sz == 5u);  // 11xxxxxx tiny GF16
        }

        if (sz == 0u) {
            uint8_t bad[8]{};
            bad[0] = b;
            StreamRelativeFrame out{};
            std::memset(static_cast<void*>(&out), 0xA5, sizeof(out));
            uint8_t snap[sizeof(out)]{};
            snapshot_bytes(out, snap);
            size_t c = 777u;
            CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{bad, 1u}, 0u, 100u, out, c) ==
                  Status::InvalidArgument);
            CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{bad, 8u}, 0u, 100u, out, c) ==
                  Status::InvalidArgument);
            CHECK(bytes_unchanged(out, snap));
            CHECK(c == 777u);
        }
    }

    // 3b. Source roundtrip + interval wraparound + max span (32,767 ok, 32,768 rejected)
    const uint64_t src_seqs[] = {
        0u,
        1u,
        0x7FFFu,
        0x8000u,
        32767u,
        32768u,
        32769u,
        0x123456789ABCULL,
        serval::kStreamMaxSequence - 1u,
        serval::kStreamMaxSequence,
    };
    for (uint64_t seq : src_seqs) {
        CHECK(StreamRelativeFrame::source_serialized_size(seq) == 2u);
        uint8_t buf[8]{};
        std::memset(buf, 0xEE, sizeof(buf));
        size_t w = 0u;
        REQUIRE(StreamRelativeFrame::serialize_source(seq, ByteSpan{buf, sizeof(buf)}, w) ==
                Status::Ok);
        CHECK(w == 2u);
        CHECK((buf[0] & 0x80u) == 0u);
        CHECK(buf[2] == 0xEEu);

        // Tight [seq, seq] AND max-span [min, min + 32767] straddling 32,768 boundary
        const uint64_t min_s = (seq >= 10000u) ? (seq - 10000u) : 0u;
        const uint64_t max_s = (min_s <= std::numeric_limits<uint64_t>::max() - 32767u)
                                   ? (min_s + 32767u)
                                   : std::numeric_limits<uint64_t>::max();
        StreamRelativeFrame out{};
        size_t c = 0u;
        REQUIRE(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, seq, seq, out, c) ==
                Status::Ok);
        CHECK(c == 2u && out.kind == StreamRelativeFrame::Kind::Source && out.source_seq == seq);

        REQUIRE(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, min_s, max_s, out, c) ==
                Status::Ok);
        CHECK(c == 2u && out.kind == StreamRelativeFrame::Kind::Source && out.source_seq == seq);

        // Illegal spans: inverted and width == 32,768
        size_t c_bad = 444u;
        if (seq > 0u) {
            CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, seq, seq - 1u, out,
                                                   c_bad) == Status::InvalidArgument);
        }
        if (min_s <= std::numeric_limits<uint64_t>::max() - 32768u) {
            CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, min_s, min_s + 32768u,
                                                   out, c_bad) == Status::InvalidArgument);
        }
        // Out-of-interval residue
        if (seq < serval::kStreamMaxSequence - 10u) {
            CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, seq + 1u, seq + 10u, out,
                                                   c_bad) == Status::InvalidArgument);
        }
        CHECK(c_bad == 444u);
    }

    // Source > kStreamMaxSequence rejected on BOTH serialize and deserialize!
    {
        const uint64_t over = serval::kStreamMaxSequence + 1u;
        CHECK(StreamRelativeFrame::source_serialized_size(over) == 0u);
        uint8_t buf[8]{};
        size_t w = 333u;
        CHECK(StreamRelativeFrame::serialize_source(over, ByteSpan{buf, sizeof(buf)}, w) ==
              Status::InvalidArgument);
        CHECK(w == 333u);

        // Craft 2 B frame with residue of (kStreamMaxSequence + 1) inside [kStreamMaxSequence, UINT64_MAX]
        const uint32_t over15 = static_cast<uint32_t>(over & serval::kStreamSourceCoordMask);
        buf[0] = static_cast<uint8_t>((over15 >> 8u) & 0x7Fu);
        buf[1] = static_cast<uint8_t>(over15 & 0xFFu);
        StreamRelativeFrame out{};
        size_t c = 222u;
        CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, 2u}, serval::kStreamMaxSequence,
                                               std::numeric_limits<uint64_t>::max(), out, c) ==
              Status::InvalidArgument);
        CHECK(c == 222u);
    }

    // 3c. Exact 5 B tiny GF16, 6 B full GF16, and 7 B full GF32 repair bit-exact roundtrip
    {
        // All-ones tiny GF16 witness (ws15=0x7FFF, coord15=0x7FFF, lm1=255 -> FF FF FF FF FF)
        const RepairHeader r_all1 = make_hdr(0x7FFFu, 256u, 0xFFFFu, false);
        uint8_t buf[8]{};
        size_t w = 0u;
        REQUIRE(StreamRelativeFrame::serialize_repair(r_all1, ByteSpan{buf, sizeof(buf)}, w) ==
                Status::Ok);
        CHECK(w == 5u);
        for (size_t i = 0u; i < 5u; ++i) {
            CHECK(buf[i] == 0xFFu);
        }

        // Comprehensive matrix across all 3 repair encodings
        const uint64_t ws_vals[] = {0u, 1u, 32767u, 32768u, 0x100000000ULL + 32765u};
        const uint64_t lens_gf16[] = {1u, 2u, 64u, 255u, 256u, 257u, 1024u, 16384u};
        const uint32_t coords16[] = {0x8000u, 0x8001u, 0xA5A5u, 0xFFFFu};
        for (uint64_t ws : ws_vals) {
            const uint64_t min_s = (ws >= 500u) ? (ws - 500u) : 0u;
            const uint64_t max_s = min_s + 32767u;
            for (uint64_t wl : lens_gf16) {
                const size_t exp_sz = (wl <= 256u) ? 5u : 6u;
                for (uint32_t rc : coords16) {
                    const RepairHeader h = make_hdr(ws, wl, rc, false, 999u);
                    CHECK(StreamRelativeFrame::repair_serialized_size(h) == exp_sz);
                    REQUIRE(StreamRelativeFrame::serialize_repair(
                                h, ByteSpan{buf, sizeof(buf)}, w) == Status::Ok);
                    CHECK(w == exp_sz);
                    CHECK(StreamRelativeFrame::encoded_size_from_prefix(ConstByteSpan{buf, 1u}) ==
                          exp_sz);

                    StreamRelativeFrame out{};
                    size_t c = 0u;
                    REQUIRE(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, min_s, max_s,
                                                             out, c) == Status::Ok);
                    CHECK(c == exp_sz && out.kind == StreamRelativeFrame::Kind::Repair);
                    CHECK(out.source_seq == 0u);
                    CHECK(repair_eq_no_seq(h, out.repair));

                    // Every truncation [0..w-1] -> InvalidSize
                    for (size_t trunc = 0u; trunc < w; ++trunc) {
                        size_t c_tr = 919u;
                        CHECK(StreamRelativeFrame::deserialize(
                                  ConstByteSpan{buf, trunc}, min_s, max_s, out, c_tr) ==
                              Status::InvalidSize);
                        CHECK(c_tr == 919u);
                    }
                }
            }

            // GF32: ALL window lengths 1..16384 encode as 7 B
            const uint64_t lens_gf32[] = {1u, 64u, 256u, 257u, 16384u};
            const uint32_t coords32[] = {0x800000u, 0x800001u, 0xC5A5A5u, 0xFFFFFFu};
            for (uint64_t wl : lens_gf32) {
                for (uint32_t rc : coords32) {
                    const RepairHeader h = make_hdr(ws, wl, rc, true, 888u);
                    CHECK(StreamRelativeFrame::repair_serialized_size(h) == 7u);
                    REQUIRE(StreamRelativeFrame::serialize_repair(
                                h, ByteSpan{buf, sizeof(buf)}, w) == Status::Ok);
                    CHECK(w == 7u);
                    CHECK((buf[0] & 0xF0u) == 0xA0u);
                    StreamRelativeFrame out{};
                    size_t c = 0u;
                    REQUIRE(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, min_s, max_s,
                                                             out, c) == Status::Ok);
                    CHECK(c == 7u && out.kind == StreamRelativeFrame::Kind::Repair);
                    CHECK(repair_eq_no_seq(h, out.repair));
                }
            }
        }
    }

    // 3d. CRITICAL canonicality guard (#1354 / #1364): 6 B full GF16 MUST reject ALL W in [1..256]!
    for (uint32_t lm1 = 0u; lm1 <= 255u; ++lm1) {
        const uint64_t ws15 = 123u;
        const uint64_t coord15 = 0x1234u;
        const uint64_t v =
            (uint64_t{0x8u} << 44u) | (ws15 << 29u) | (static_cast<uint64_t>(lm1) << 15u) | coord15;
        uint8_t raw[6] = {
            static_cast<uint8_t>((v >> 40u) & 0xFFu),
            static_cast<uint8_t>((v >> 32u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>(v & 0xFFu),
        };
        StreamRelativeFrame out{};
        std::memset(static_cast<void*>(&out), 0x66, sizeof(out));
        uint8_t snap[sizeof(out)]{};
        snapshot_bytes(out, snap);
        size_t c = 515u;
        CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{raw, 6u}, 0u, 1000u, out, c) ==
              Status::InvalidArgument);
        CHECK(bytes_unchanged(out, snap));
        CHECK(c == 515u);
    }

    // 3d-bis. F2 repair-specific out-of-interval rejection across all 3 repair widths (5/6/7 B)
    {
        const RepairHeader ooi_reps[3] = {
            make_hdr(1u, 16u, 0x8003u, false),      // 5 B tiny GF16 (ws_low = 1)
            make_hdr(1u, 257u, 0x8003u, false),     // 6 B full GF16 (ws_low = 1)
            make_hdr(1u, 16u, 0x800003u, true),     // 7 B full GF32 (ws_low = 1)
        };
        const size_t ooi_exp[3] = {5u, 6u, 7u};
        for (size_t i = 0u; i < 3u; ++i) {
            uint8_t buf[8]{};
            size_t w = 0u;
            REQUIRE(StreamRelativeFrame::serialize_repair(ooi_reps[i], ByteSpan{buf, sizeof(buf)},
                                                          w) == Status::Ok);
            CHECK(w == ooi_exp[i]);
            StreamRelativeFrame out{};
            std::memset(static_cast<void*>(&out), 0x5Cu, sizeof(out));
            uint8_t snap[sizeof(out)]{};
            snapshot_bytes(out, snap);
            size_t c = 808u;
            // Interval [32767, 32768] has span 1 (valid < 32768), but ws_low = 1 reconstructs
            // 32769 which is strictly outside [32767, 32768] -> MUST reject with InvalidArgument!
            CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 32767u, 32768u, out, c) ==
                  Status::InvalidArgument);
            CHECK(bytes_unchanged(out, snap) && c == 808u);
            // Sanity: [32767, 32769] accepts it and reconstructs ws = 32769
            CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 32767u, 32769u, out, c) ==
                  Status::Ok);
            CHECK(c == ooi_exp[i] && out.repair.win_start == 32769u);
        }
    }

    // 3e. 64-bit win_start + win_len overflow boundary + non-anchored rejection
    {
        const uint64_t max64 = std::numeric_limits<uint64_t>::max();
        const RepairHeader exact_top = make_hdr(max64 - 10u, 10u, 0x8003u, false);
        uint8_t buf[8]{};
        size_t w = 0u;
        REQUIRE(StreamRelativeFrame::serialize_repair(exact_top, ByteSpan{buf, sizeof(buf)}, w) ==
                Status::Ok);
        CHECK(w == 5u);
        StreamRelativeFrame out{};
        size_t c = 0u;
        REQUIRE(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, max64 - 100u, max64, out,
                                                 c) == Status::Ok);
        CHECK(out.repair.win_start == max64 - 10u && out.repair.win_end_exclusive == max64);

        // Craft ws = max64 - 5 with win_len = 10 -> overflows uint64_t -> InvalidArgument!
        const uint64_t ws_ov = max64 - 5u;
        const uint64_t ws15 = ws_ov & serval::kStreamSourceCoordMask;
        const uint64_t v = (uint64_t{0x3u} << 38u) | (ws15 << 23u) | (uint64_t{3u} << 8u) | 9u;
        buf[0] = static_cast<uint8_t>((v >> 32u) & 0xFFu);
        buf[1] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        buf[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        buf[3] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        buf[4] = static_cast<uint8_t>(v & 0xFFu);
        size_t c_bad = 616u;
        CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, 5u}, max64 - 100u, max64, out,
                                               c_bad) == Status::InvalidArgument);
        CHECK(c_bad == 616u);

        // Non-anchored, empty, or W > 16384 rejected by serialize_repair
        const RepairHeader non_anc = make_hdr(10u, 16u, 0x0001u, false);
        const RepairHeader empty_h = make_hdr(10u, 0u, 0x8003u, false);
        const RepairHeader big_h = make_hdr(10u, 16385u, 0x8003u, false);
        for (const RepairHeader& bh : {non_anc, empty_h, big_h}) {
            CHECK(StreamRelativeFrame::repair_serialized_size(bh) == 0u);
            size_t wb = 717u;
            CHECK(StreamRelativeFrame::serialize_repair(bh, ByteSpan{buf, sizeof(buf)}, wb) ==
                  Status::InvalidArgument);
            CHECK(wb == 717u);
        }
    }

    // 3f. Null, size-before-validity, second-stage out_cap < need & overlap checks
    {
        const RepairHeader good = make_hdr(10u, 16u, 0x8001u, false);
        const RepairHeader full16 = make_hdr(10u, 257u, 0x8001u, false);
        const RepairHeader full32 = make_hdr(10u, 16u, 0x800001u, true);
        RepairHeader invalid_hdr = good;
        invalid_hdr.reserved = 1u;

        size_t w = 111u;
        uint8_t buf[8]{};
        std::memset(buf, 0xA5, sizeof(buf));
        const uint8_t buf_snap[8] = {0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u, 0xA5u};
        StreamRelativeFrame clean_rf{};
        std::memset(static_cast<void*>(&clean_rf), 0x5Au, sizeof(clean_rf));
        uint8_t rf_snap[sizeof(clean_rf)]{};
        snapshot_bytes(clean_rf, rf_snap);

        CHECK(StreamRelativeFrame::serialize_source(1u, ByteSpan{}, w) == Status::InvalidArgument);
        CHECK(StreamRelativeFrame::serialize_source(1u, ByteSpan{buf, 1u}, w) ==
              Status::InvalidSize);
        // Size-before-validity precedence: out_cap < min_bytes beats invalid seq / invalid hdr!
        CHECK(StreamRelativeFrame::serialize_source(serval::kStreamMaxSequence + 1u,
                                                    ByteSpan{buf, 1u}, w) == Status::InvalidSize);
        CHECK(StreamRelativeFrame::serialize_repair(good, ByteSpan{}, w) ==
              Status::InvalidArgument);
        CHECK(StreamRelativeFrame::serialize_repair(good, ByteSpan{buf, 4u}, w) ==
              Status::InvalidSize);
        CHECK(StreamRelativeFrame::serialize_repair(invalid_hdr, ByteSpan{buf, 4u}, w) ==
              Status::InvalidSize);
        // Second-stage out_cap < need where out_cap >= kTinyRepairBytes (5 B)
        CHECK(StreamRelativeFrame::serialize_repair(full16, ByteSpan{buf, 5u}, w) ==
              Status::InvalidSize);
        CHECK(StreamRelativeFrame::serialize_repair(full32, ByteSpan{buf, 6u}, w) ==
              Status::InvalidSize);
        CHECK(std::memcmp(buf, buf_snap, sizeof(buf)) == 0 && w == 111u);

        CHECK(StreamRelativeFrame::encoded_size_from_prefix(ConstByteSpan{}) == 0u);
        CHECK(StreamRelativeFrame::encoded_size_from_prefix(ConstByteSpan{buf, 0u}) == 0u);
        CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{}, 0u, 100u, clean_rf, w) ==
              Status::InvalidArgument);
        CHECK(bytes_unchanged(clean_rf, rf_snap) && w == 111u);

        // Placement-new inside real byte arrays -> zero C++20 std::span array-range UB!
        alignas(size_t) uint8_t sz_store[64]{};
        std::memset(sz_store, 0xA5, sizeof(sz_store));
        auto* sz_p = new (sz_store) size_t(222u);
        uint8_t sz_snap[sizeof(sz_store)]{};
        std::memcpy(sz_snap, sz_store, sizeof(sz_store));
        CHECK(StreamRelativeFrame::serialize_source(1u, ByteSpan{sz_store, 8u}, *sz_p) ==
              Status::InvalidArgument);
        CHECK(StreamRelativeFrame::serialize_repair(good, ByteSpan{sz_store, 8u}, *sz_p) ==
              Status::InvalidArgument);
        CHECK(std::memcmp(sz_store, sz_snap, sizeof(sz_store)) == 0 && *sz_p == 222u);

        alignas(RepairHeader) uint8_t hdr_store[64]{};
        std::memset(hdr_store, 0xA5, sizeof(hdr_store));
        auto* hdr_p = new (hdr_store) RepairHeader(good);
        uint8_t hdr_snap[sizeof(hdr_store)]{};
        std::memcpy(hdr_snap, hdr_store, sizeof(hdr_store));
        CHECK(StreamRelativeFrame::serialize_repair(*hdr_p, ByteSpan{hdr_store, 8u}, w) ==
              Status::InvalidArgument);
        CHECK(std::memcmp(hdr_store, hdr_snap, sizeof(hdr_store)) == 0 && w == 111u);
        hdr_p->~RepairHeader();

        // Overlap in with out / out_consumed on deserialize (zero-init byte 0 = 0x00 -> valid 2 B src)
        alignas(StreamRelativeFrame) uint8_t frame_store[sizeof(StreamRelativeFrame) + 16u]{};
        auto* frame_p = new (frame_store) StreamRelativeFrame{};
        uint8_t fb_snap[sizeof(frame_store)]{};
        std::memcpy(fb_snap, frame_store, sizeof(frame_store));
        size_t w_hold = 444u;
        CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{frame_store, 2u}, 0u, 100u, *frame_p,
                                               w_hold) == Status::InvalidArgument);
        CHECK(std::memcmp(frame_store, fb_snap, sizeof(frame_store)) == 0 && w_hold == 444u);
        frame_p->~StreamRelativeFrame();

        alignas(size_t) uint8_t sz_in_store[64]{};
        auto* sz_in_p = new (sz_in_store) size_t(0u);
        uint8_t sz_in_snap[sizeof(sz_in_store)]{};
        std::memcpy(sz_in_snap, sz_in_store, sizeof(sz_in_store));
        CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{sz_in_store, 2u}, 0u, 100u, clean_rf,
                                               *sz_in_p) == Status::InvalidArgument);
        CHECK(bytes_unchanged(clean_rf, rf_snap) &&
              std::memcmp(sz_in_store, sz_in_snap, sizeof(sz_in_store)) == 0 && *sz_in_p == 0u);

        REQUIRE(StreamRelativeFrame::serialize_source(10u, ByteSpan{buf, sizeof(buf)}, w) ==
                Status::Ok);

        // Portable zero-cast runtime count-aliasing checks (no reinterpret_cast!)
        auto check_rel_rt_alias = [&](auto& rf_al, auto& rh_al) {
            uint8_t out_al[8]{};
            std::memset(out_al, 0xA5, sizeof(out_al));
            if constexpr (std::is_same_v<size_t, uint64_t>) {
                CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 0u, 100u, rf_al,
                                                       rf_al.source_seq) ==
                      Status::InvalidArgument);
                CHECK(bytes_unchanged(rf_al, rf_snap));
                CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 0u, 100u, rf_al,
                                                       rf_al.repair.win_start) ==
                      Status::InvalidArgument);
                CHECK(bytes_unchanged(rf_al, rf_snap));
                CHECK(StreamRelativeFrame::serialize_repair(
                          rh_al, ByteSpan{out_al, sizeof(out_al)}, rh_al.win_start) ==
                      Status::InvalidArgument);
                CHECK(std::memcmp(out_al, buf_snap, sizeof(out_al)) == 0 &&
                      rh_al.win_start == good.win_start);
            } else if constexpr (std::is_same_v<size_t, uint32_t>) {
                CHECK(StreamRelativeFrame::deserialize(ConstByteSpan{buf, w}, 0u, 100u, rf_al,
                                                       rf_al.repair.repair_coord) ==
                      Status::InvalidArgument);
                CHECK(bytes_unchanged(rf_al, rf_snap));
                CHECK(StreamRelativeFrame::serialize_repair(
                          rh_al, ByteSpan{out_al, sizeof(out_al)}, rh_al.repair_coord) ==
                      Status::InvalidArgument);
                CHECK(std::memcmp(out_al, buf_snap, sizeof(out_al)) == 0 &&
                      rh_al.repair_coord == good.repair_coord);
            }
        };
        RepairHeader rh_rt_rel = good;
        check_rel_rt_alias(clean_rf, rh_rt_rel);
    }
}

// ============================================================================
// 4. End-to-End Live StreamEncoder -> F1 / F2 Framing -> StreamDecoder Test
// ============================================================================

void test_live_stream_framing_roundtrip() {
    struct ProfileCase {
        uint32_t win;
        size_t s;
        StreamParityField field;
        uint64_t start_seq;
        size_t exp_short_rep_sz;
        size_t exp_rel_rep_sz;
    };
    const ProfileCase cases[] = {
        {64u, 64u, StreamParityField::GF16, 0u, 6u, 5u},
        {512u, 128u, StreamParityField::GF16, 32750u, 8u, 6u},
        {64u, 64u, StreamParityField::GF32, 32750u, 9u, 7u},
    };
    for (const ProfileCase& pc : cases) {
        StreamConfig cfg{};
        cfg.window_size = pc.win;
        cfg.packet_bytes = pc.s;
        cfg.parity_field = pc.field;

        Workspace enc_ws;
        Workspace enc_sc;
        Workspace dec_ws;
        Workspace dec_sc;
        REQUIRE(enc_ws.reserve(StreamEncoder::required_workspace_bytes(cfg)));
        REQUIRE(enc_sc.reserve(StreamEncoder::required_scratch_bytes(cfg)));
        REQUIRE(dec_ws.reserve(StreamDecoder::required_workspace_bytes(cfg)));
        REQUIRE(dec_sc.reserve(StreamDecoder::required_scratch_bytes(cfg)));

        StreamEncoder enc;
        StreamDecoder dec_short;
        StreamDecoder dec_rel;
        Workspace dec_ws2;
        REQUIRE(dec_ws2.reserve(StreamDecoder::required_workspace_bytes(cfg)));
        REQUIRE(enc.reset(cfg, enc_ws) == Status::Ok);
        REQUIRE(dec_short.reset(cfg, dec_ws) == Status::Ok);
        REQUIRE(dec_rel.reset(cfg, dec_ws2) == Status::Ok);

        const uint32_t count = (pc.win < 300u) ? 48u : 300u;
        std::vector<uint8_t> src(count * pc.s);
        for (uint32_t p = 0u; p < count; ++p) {
            const uint64_t seq = pc.start_seq + p;
            for (size_t b = 0u; b < pc.s; ++b) {
                src[p * pc.s + b] = static_cast<uint8_t>(
                    ((p * 73u) ^ (b * 131u) ^ static_cast<size_t>(seq * 29u) ^ pc.win ^ 0x5Au) &
                    0xFFu);
            }
        }

        // Send all source packets except a 4-packet loss burst [10..13]
        for (uint32_t i = 0u; i < count; ++i) {
            const uint64_t seq = pc.start_seq + i;
            const uint8_t* pkt = src.data() + i * pc.s;
            REQUIRE(enc.add_source_packet(seq, pkt) == Status::Ok);
            if (i >= 10u && i < 14u) {
                continue;
            }
            uint8_t wbuf[16]{};
            size_t wn = 0u;
            size_t cn = 0u;
            // F1 short source framing
            REQUIRE(StreamShortFrame::serialize_source(seq, ByteSpan{wbuf, sizeof(wbuf)}, wn) ==
                    Status::Ok);
            StreamShortFrame sf{};
            REQUIRE(StreamShortFrame::deserialize(ConstByteSpan{wbuf, wn}, sf, cn) == Status::Ok);
            CHECK(cn == wn && sf.kind == StreamShortFrame::Kind::Source && sf.source_seq == seq);
            dec_sc.reset();
            REQUIRE(dec_short.add_source_packet(sf.source_seq, pkt, dec_sc) == Status::Ok);

            // F2 relative source framing
            REQUIRE(StreamRelativeFrame::serialize_source(seq, ByteSpan{wbuf, sizeof(wbuf)}, wn) ==
                    Status::Ok);
            CHECK(wn == 2u);
            StreamRelativeFrame rf{};
            REQUIRE(StreamRelativeFrame::deserialize(ConstByteSpan{wbuf, wn}, pc.start_seq,
                                                     pc.start_seq + count, rf, cn) == Status::Ok);
            CHECK(cn == 2u && rf.kind == StreamRelativeFrame::Kind::Source && rf.source_seq == seq);
            dec_sc.reset();
            REQUIRE(dec_rel.add_source_packet(rf.source_seq, pkt, dec_sc) == Status::Ok);
        }

        // Emit 4 repairs, frame through BOTH F1 and F2, and verify 100% recovery!
        const size_t rwire = enc.repair_wire_bytes();
        std::vector<uint8_t> rbuf(rwire, 0u);
        for (uint32_t r = 0u; r < 4u; ++r) {
            RepairHeader hdr{};
            enc_sc.reset();
            REQUIRE(enc.emit_repair(rbuf.data(), &hdr, enc_sc) == Status::Ok);

            uint8_t wbuf[16]{};
            size_t wn = 0u;
            size_t cn = 0u;
            REQUIRE(StreamShortFrame::serialize_repair(hdr, ByteSpan{wbuf, sizeof(wbuf)}, wn) ==
                    Status::Ok);
            CHECK(wn == pc.exp_short_rep_sz);
            StreamShortFrame sf{};
            REQUIRE(StreamShortFrame::deserialize(ConstByteSpan{wbuf, wn}, sf, cn) == Status::Ok);
            CHECK(cn == wn && sf.kind == StreamShortFrame::Kind::Repair);
            dec_sc.reset();
            REQUIRE(dec_short.add_repair_packet(sf.repair, rbuf.data(), rwire, dec_sc) ==
                    Status::Ok);

            REQUIRE(StreamRelativeFrame::serialize_repair(hdr, ByteSpan{wbuf, sizeof(wbuf)}, wn) ==
                    Status::Ok);
            CHECK(wn == pc.exp_rel_rep_sz);
            StreamRelativeFrame rf{};
            REQUIRE(StreamRelativeFrame::deserialize(ConstByteSpan{wbuf, wn}, pc.start_seq,
                                                     pc.start_seq + count, rf, cn) == Status::Ok);
            CHECK(cn == wn && rf.kind == StreamRelativeFrame::Kind::Repair);
            dec_sc.reset();
            REQUIRE(dec_rel.add_repair_packet(rf.repair, rbuf.data(), rwire, dec_sc) == Status::Ok);
        }

        CHECK(dec_short.pending_recovered_count() == 4u);
        CHECK(dec_rel.pending_recovered_count() == 4u);
        for (uint32_t lost = 10u; lost < 14u; ++lost) {
            const uint64_t seq = pc.start_seq + lost;
            std::vector<uint8_t> got1(pc.s, 0u);
            std::vector<uint8_t> got2(pc.s, 0u);
            CHECK(dec_short.copy_source_packet(seq, ByteSpan{got1.data(), got1.size()}) ==
                  Status::Ok);
            CHECK(dec_rel.copy_source_packet(seq, ByteSpan{got2.data(), got2.size()}) ==
                  Status::Ok);
            CHECK(std::memcmp(got1.data(), src.data() + lost * pc.s, pc.s) == 0);
            CHECK(std::memcmp(got2.data(), src.data() + lost * pc.s, pc.s) == 0);
        }
    }
}

void test_wave_c4_public_header_fixes() {
    // 1. BUG-13 / 7A-P2-06: alias_free_row_stride preserves min_align for 128/256/512 and >= 1024.
    static_assert(serval::alias_free_row_stride(0u, 64u) == 0u);
    static_assert(serval::alias_free_row_stride(1024u, 64u) == 1088u);
    static_assert(serval::alias_free_row_stride(1024u, 128u) == 1152u);
    static_assert(serval::alias_free_row_stride(1024u, 256u) == 1280u);
    static_assert(serval::alias_free_row_stride(4096u, 512u) == 4608u);
    static_assert(serval::alias_free_row_stride(1024u, 1024u) == 1024u);
    static_assert(serval::alias_free_row_stride(2049u, 2048u) == 4096u);
    static_assert(serval::alias_free_row_stride(1024u, 96u) == 1088u);
    static_assert(serval::alias_free_row_stride(std::numeric_limits<size_t>::max(), 64u) == 0u);
    static_assert(serval::alias_free_row_stride(std::numeric_limits<size_t>::max() - 126u, 128u) ==
                  0u);
    static_assert(serval::alias_free_row_stride(std::numeric_limits<size_t>::max() - 127u, 128u) ==
                  std::numeric_limits<size_t>::max() - 127u);
    static_assert(serval::alias_free_row_stride(std::numeric_limits<size_t>::max() - 510u, 512u) ==
                  0u);
    static_assert(serval::alias_free_row_stride(std::numeric_limits<size_t>::max() - 1023u, 512u) ==
                  std::numeric_limits<size_t>::max() - 511u);

    for (size_t align : {size_t{64u}, size_t{128u}, size_t{256u}, size_t{512u}}) {
        for (size_t mult = 1u; mult <= 8u; ++mult) {
            const size_t n = mult * serval::kAliasConflictModulus;
            const size_t stride = serval::alias_free_row_stride(n, align);
            CHECK(stride == n + align);
            CHECK((stride % align) == 0u);
            CHECK((stride % serval::kAliasConflictModulus) != 0u);
        }
    }
    for (size_t align : {size_t{1024u}, size_t{2048u}, size_t{4096u}}) {
        const size_t stride = serval::alias_free_row_stride(align, align);
        CHECK(stride == align);
        CHECK((stride % align) == 0u);
    }

    // 2. a63-1 A6: FountainEncoder::emit_repair ByteSpan overloads reject out / out_bytes overlap
    //    BEFORE touching out or *out_bytes, and accept tightly adjacent non-overlapping storage.
    {
        constexpr uint32_t kK = 4u;
        constexpr size_t kS = 64u;
        Workspace enc_ws(serval::FountainEncoder::required_workspace_bytes(kK, kS));
        Workspace scr(serval::FountainEncoder::required_emit_scratch_bytes(kK, kS, 1u));
        serval::FountainEncoder enc;
        REQUIRE(enc.reset(kK, kS, enc_ws) == Status::Ok);
        uint8_t src[kK][kS]{};
        const uint8_t* sptrs[kK]{};
        for (uint32_t i = 0u; i < kK; ++i) {
            for (size_t b = 0u; b < kS; ++b) {
                src[i][b] = static_cast<uint8_t>((i * 29u + b * 7u + 3u) & 0xFFu);
            }
            sptrs[i] = src[i];
        }
        REQUIRE(enc.encode_block(sptrs) == Status::Ok);
        const serval::FountainEncoder& cenc = enc;
        const size_t wire_len = serval::FountainEncoder::repair_wire_bytes_for_index(kS, kK, 0u);
        REQUIRE(wire_len == kS);

        // Allocate aligned storage holding both the wire buffer and an overlapping / adjacent size_t.
        alignas(size_t) uint8_t buf[kS + 2u * sizeof(size_t)]{};
        std::memset(buf, 0xA5, sizeof(buf));
        auto* ob_inside = ::new (buf + sizeof(size_t)) size_t{0x12345678u};
        uint8_t snap[sizeof(buf)]{};
        std::memcpy(snap, buf, sizeof(buf));

        const serval::ParallelForFn empty_pf{};
        CHECK(enc.emit_repair(0u, ByteSpan{buf, wire_len}, scr, ob_inside) ==
              Status::InvalidArgument);
        CHECK(enc.emit_repair(0u, ByteSpan{buf, wire_len}, scr, ob_inside, empty_pf) ==
              Status::InvalidArgument);
        CHECK(cenc.emit_repair(0u, ByteSpan{buf, wire_len}, scr, ob_inside) ==
              Status::InvalidArgument);
        CHECK(cenc.emit_repair(0u, ByteSpan{buf, wire_len}, scr, ob_inside, empty_pf) ==
              Status::InvalidArgument);
        CHECK(std::memcmp(buf, snap, sizeof(buf)) == 0);

        // Adjacent non-overlapping size_t right at buf + wire_len MUST succeed for all 4 overloads.
        auto* ob_adj = ::new (buf + wire_len) size_t{0u};
        uint8_t ref[kS]{};
        REQUIRE(cenc.emit_repair(0u, ref, scr) == Status::Ok);

        std::memset(buf, 0x33, wire_len);
        *ob_adj = 0u;
        CHECK(enc.emit_repair(0u, ByteSpan{buf, wire_len}, scr, ob_adj) == Status::Ok);
        CHECK(*ob_adj == wire_len && std::memcmp(buf, ref, wire_len) == 0);

        std::memset(buf, 0x33, wire_len);
        *ob_adj = 0u;
        CHECK(enc.emit_repair(0u, ByteSpan{buf, wire_len}, scr, ob_adj, empty_pf) == Status::Ok);
        CHECK(*ob_adj == wire_len && std::memcmp(buf, ref, wire_len) == 0);

        std::memset(buf, 0x33, wire_len);
        *ob_adj = 0u;
        CHECK(cenc.emit_repair(0u, ByteSpan{buf, wire_len}, scr, ob_adj) == Status::Ok);
        CHECK(*ob_adj == wire_len && std::memcmp(buf, ref, wire_len) == 0);

        std::memset(buf, 0x33, wire_len);
        *ob_adj = 0u;
        CHECK(cenc.emit_repair(0u, ByteSpan{buf, wire_len}, scr, ob_adj, empty_pf) == Status::Ok);
        CHECK(*ob_adj == wire_len && std::memcmp(buf, ref, wire_len) == 0);

        // Zero-UB address-wrap & disjointness checks directly on detail::fountain_check_out_bytes_disjoint
        // (avoids violating C++20 [span.cons]/4 on std::span while testing both out_bytes == nullptr and
        // non-null out_bytes across ALL builds including _GLIBCXX_DEBUG + UBSan).
        {
            const uintptr_t buf_addr = reinterpret_cast<uintptr_t>(buf);
            const size_t max_no_wrap = std::numeric_limits<uintptr_t>::max() - buf_addr;
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(nullptr, wire_len, nullptr) ==
                  Status::InvalidArgument);
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(buf, wire_len, nullptr) ==
                  Status::Ok);
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(buf, wire_len, ob_inside) ==
                  Status::InvalidArgument);
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(buf, wire_len, ob_adj) ==
                  Status::Ok);
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(buf, max_no_wrap, nullptr) ==
                  Status::Ok);
            if (max_no_wrap < std::numeric_limits<size_t>::max()) {
                CHECK(serval::detail::fountain_check_out_bytes_disjoint(
                          buf, max_no_wrap + 1u, nullptr) == Status::InvalidSize);
                CHECK(serval::detail::fountain_check_out_bytes_disjoint(
                          buf, max_no_wrap + 1u, ob_adj) == Status::InvalidSize);
            }
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(
                      buf, std::numeric_limits<size_t>::max(), nullptr) == Status::InvalidSize);
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(
                      buf, std::numeric_limits<size_t>::max(), ob_adj) == Status::InvalidSize);

            volatile uintptr_t wrap_raw = std::numeric_limits<uintptr_t>::max() - 1u;
            const auto* wrap_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(wrap_raw));
            const auto* wrap_ob = reinterpret_cast<const size_t*>(static_cast<uintptr_t>(wrap_raw));
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(wrap_ptr, wire_len, nullptr) ==
                  Status::InvalidSize);
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(wrap_ptr, wire_len, ob_adj) ==
                  Status::InvalidSize);
            CHECK(serval::detail::fountain_check_out_bytes_disjoint(buf, wire_len, wrap_ob) ==
                  Status::InvalidSize);
        }
    }

    // 3. StreamConfig::verify_wire_consistency + StreamDecoder setter/getter
    //    (covers both all-known repair checks and retained duplicate source mismatch 1A).
    {
        StreamConfig def_cfg{};
        CHECK(!def_cfg.verify_wire_consistency);
        StreamDecoder uninit_dec;
        CHECK(!uninit_dec.verify_wire_consistency());
        CHECK(uninit_dec.set_verify_wire_consistency(true) == Status::InvalidArgument);

        StreamConfig cfg{};
        cfg.window_size = 16u;
        cfg.packet_bytes = 24u;
        cfg.parity_field = StreamParityField::GF16;
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        StreamDecoder dec;
        REQUIRE(enc.reset(cfg, ews) == Status::Ok);

        struct CbState {
            StreamDecoder* dec = nullptr;
            Status reentrant_st = Status::Ok;
            uint32_t calls = 0u;
        } cb_st{&dec, Status::Ok, 0u};
        auto on_rec = [](void* ctx, uint64_t, const uint8_t*, size_t) noexcept {
            auto* s = static_cast<CbState*>(ctx);
            ++s->calls;
            s->reentrant_st = s->dec->set_verify_wire_consistency(true);
        };
        REQUIRE(dec.reset(cfg, dws, serval::StreamRecoverCallback{on_rec, &cb_st}) == Status::Ok);
        CHECK(!dec.verify_wire_consistency());
        CHECK(!dec.config().verify_wire_consistency);

        // Trigger callback on seq 0 recovery and confirm setter rejects re-entrant toggle.
        uint8_t pkt0[24]{};
        for (size_t i = 0u; i < sizeof(pkt0); ++i) pkt0[i] = static_cast<uint8_t>(i + 1u);
        REQUIRE(enc.add_source_packet(0u, pkt0) == Status::Ok);
        std::vector<uint8_t> rep(enc.repair_wire_bytes(), 0u);
        RepairHeader rh{};
        REQUIRE(enc.emit_repair(rep.data(), &rh, escr) == Status::Ok);
        REQUIRE(dec.add_repair_packet(rh, rep.data(), rep.size(), dscr) == Status::Ok);
        CHECK(cb_st.calls == 1u);
        CHECK(cb_st.reentrant_st == Status::InvalidArgument);
        CHECK(!dec.verify_wire_consistency());

        // Outside callback: default false drops redundant all-known repair & conflicting duplicate
        // source packet in O(1); opt-in true rejects both; toggling back to false restores O(1).
        std::vector<uint8_t> bad_rep = rep;
        bad_rep[0] ^= 0x5Au;
        uint8_t bad_pkt0[24]{};
        std::memcpy(bad_pkt0, pkt0, sizeof(pkt0));
        bad_pkt0[0] ^= 0xA5u;
        uint8_t got0[24]{};

        dscr.reset();
        CHECK(dec.add_repair_packet(rh, bad_rep.data(), bad_rep.size(), dscr) == Status::Ok);
        dscr.reset();
        CHECK(dec.add_source_packet(0u, bad_pkt0, dscr) == Status::Ok);
        REQUIRE(dec.copy_source_packet(0u, got0) == Status::Ok);
        CHECK(std::memcmp(got0, pkt0, sizeof(pkt0)) == 0);

        CHECK(dec.set_verify_wire_consistency(true) == Status::Ok);
        CHECK(dec.verify_wire_consistency());
        CHECK(dec.config().verify_wire_consistency);
        dscr.reset();
        CHECK(dec.add_repair_packet(rh, bad_rep.data(), bad_rep.size(), dscr) ==
              Status::InvalidArgument);
        dscr.reset();
        CHECK(dec.add_source_packet(0u, bad_pkt0, dscr) == Status::InvalidArgument);
        REQUIRE(dec.copy_source_packet(0u, got0) == Status::Ok);
        CHECK(std::memcmp(got0, pkt0, sizeof(pkt0)) == 0);

        CHECK(dec.set_verify_wire_consistency(false) == Status::Ok);
        CHECK(!dec.verify_wire_consistency());
        dscr.reset();
        CHECK(dec.add_repair_packet(rh, bad_rep.data(), bad_rep.size(), dscr) == Status::Ok);
        dscr.reset();
        CHECK(dec.add_source_packet(0u, bad_pkt0, dscr) == Status::Ok);
        REQUIRE(dec.copy_source_packet(0u, got0) == Status::Ok);
        CHECK(std::memcmp(got0, pkt0, sizeof(pkt0)) == 0);
    }

    // 3b. Wave C-4.5 #3.1: FountainDecoder::required_disjoint_decode_block_workspace_bytes
    //     omits the K*S overlap-staging arena reserved by stateful required_workspace_bytes.
    {
        using serval::FountainConfig;
        using serval::FountainDecoder;
        CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(0u, 64u) == 0u);
        CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(8u, 0u) == 0u);
        FountainConfig bad_cfg{};
        bad_cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max();
        CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(8u, 64u, bad_cfg) == 0u);

        CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(64u, 1408u, FountainConfig{}, 0u) ==
              FountainDecoder::required_disjoint_decode_block_workspace_bytes(64u, 1408u, FountainConfig{}, 1u));

        const size_t full_1k = FountainDecoder::required_workspace_bytes(1024u, 1408u, FountainConfig{}, 1u);
        const size_t disj_1k =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(1024u, 1408u, FountainConfig{}, 1u);
        CHECK(disj_1k > 0u && disj_1k < full_1k);
        CHECK(full_1k - disj_1k >= size_t{1024u} * 1408u);

        const size_t full_16k = FountainDecoder::required_workspace_bytes(16384u, 65536u, FountainConfig{}, 1u);
        const size_t disj_16k =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(16384u, 65536u, FountainConfig{}, 1u);
#if SIZE_MAX > UINT32_MAX
        CHECK(disj_16k > 0u && disj_16k < full_16k);
        CHECK(full_16k - disj_16k >= size_t{16384u} * 65536u);
#else
        // On ILP32, 4 * 16384 * 4 * 16384 == 2^32 overflows size_t -> documented 0 sentinel.
        CHECK(full_16k == 0u && disj_16k == 0u);
#endif
    }

    // 3c. P1-H5: ParallelForFn::run passes prvalue (uint32_t, size_t, size_t) matching
    //     std::is_invocable_v<Fn&, uint32_t, size_t, size_t> across inline AND pooled paths.
    {
        struct RvalueWorkerFn {
            std::atomic<uint32_t>* hits;
            void operator()(size_t, size_t) noexcept {}
            void operator()(uint32_t&& wid, size_t b, size_t e) noexcept {
                (void)wid;
                for (size_t i = b; i < e; ++i) {
                    hits[i].fetch_add(1u, std::memory_order_relaxed);
                }
            }
        };
        std::atomic<uint32_t> inline_hits[4]{};
        serval::ParallelForFn{}.run(size_t{4u}, RvalueWorkerFn{inline_hits});
        for (size_t i = 0u; i < 4u; ++i) {
            CHECK(inline_hits[i].load(std::memory_order_relaxed) == 1u);
        }
        std::atomic<uint32_t> pool_hits[16]{};
        serval::ThreadPool rval_pool(2u);
        rval_pool.parallel_for_fn().run(size_t{16u}, RvalueWorkerFn{pool_hits});
        for (size_t i = 0u; i < 16u; ++i) {
            CHECK(pool_hits[i].load(std::memory_order_relaxed) == 1u);
        }
    }

    // 4. BUG-14: ThreadPool affinity policies select and pin expected CPUs on Linux & dispatch cleanly.
    {
#if defined(__linux__)
        auto query_thread_cpus = []() -> std::vector<int> {
            std::vector<int> cpus;
            for (size_t cap = 1024u; cap <= 65536u; cap <<= 1u) {
                cpu_set_t* mask = CPU_ALLOC(cap);
                if (mask == nullptr) break;
                const size_t sz = CPU_ALLOC_SIZE(cap);
                CPU_ZERO_S(sz, mask);
                const int rc = sched_getaffinity(0, sz, mask);
                if (rc == 0) {
                    for (int c = 0; c < static_cast<int>(cap); ++c) {
                        if (CPU_ISSET_S(static_cast<size_t>(c), sz, mask)) {
                            cpus.push_back(c);
                        }
                    }
                    CPU_FREE(mask);
                    break;
                }
                CPU_FREE(mask);
            }
            return cpus;
        };
        const std::vector<int> proc_allowed = query_thread_cpus();
        // Mirror ThreadPool's PhysicalFirst ordering on proc_allowed to verify worker pinning.
        std::vector<int> expected_phys;
        {
            struct CpuKey {
                int cpu;
                int pkg;
                int core;
            };
            std::vector<CpuKey> keys;
            for (int cpu : proc_allowed) {
                int pkg = 0;
                int core = cpu;
                char path[128];
                std::snprintf(path, sizeof(path),
                              "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
                if (FILE* f = std::fopen(path, "r")) {
                    int v = 0;
                    if (std::fscanf(f, "%d", &v) == 1) pkg = v;
                    std::fclose(f);
                }
                std::snprintf(path, sizeof(path),
                              "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
                if (FILE* f = std::fopen(path, "r")) {
                    int v = 0;
                    if (std::fscanf(f, "%d", &v) == 1) core = v;
                    std::fclose(f);
                }
                keys.push_back(CpuKey{cpu, pkg, core});
            }
            std::vector<int> primary, smt;
            for (size_t i = 0u; i < keys.size(); ++i) {
                bool seen = false;
                for (size_t j = 0u; j < i; ++j) {
                    if (keys[j].pkg == keys[i].pkg && keys[j].core == keys[i].core) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) primary.push_back(keys[i].cpu);
                else smt.push_back(keys[i].cpu);
            }
            expected_phys = primary;
            expected_phys.insert(expected_phys.end(), smt.begin(), smt.end());
        }
        // P1-H6: Probe whether this environment permits pthread_setaffinity_np() (containers /
        // seccomp sandboxes may allow sched_getaffinity while returning EPERM on setaffinity).
        bool can_pin = false;
        if (!proc_allowed.empty()) {
            const int max_cpu = proc_allowed.back();
            const size_t ncpus = static_cast<size_t>(max_cpu) + 64u;
            cpu_set_t* orig_mask = CPU_ALLOC(ncpus);
            cpu_set_t* probe_mask = CPU_ALLOC(ncpus);
            if (orig_mask != nullptr && probe_mask != nullptr) {
                const size_t msz = CPU_ALLOC_SIZE(ncpus);
                CPU_ZERO_S(msz, orig_mask);
                CPU_ZERO_S(msz, probe_mask);
                for (int c : proc_allowed) CPU_SET_S(static_cast<size_t>(c), msz, orig_mask);
                CPU_SET_S(static_cast<size_t>(proc_allowed[0]), msz, probe_mask);
                if (pthread_setaffinity_np(pthread_self(), msz, probe_mask) == 0) {
                    can_pin = true;
                    (void)pthread_setaffinity_np(pthread_self(), msz, orig_mask);
                }
            }
            if (orig_mask != nullptr) CPU_FREE(orig_mask);
            if (probe_mask != nullptr) CPU_FREE(probe_mask);
        }
#endif
        for (serval::AffinityPolicy pol :
             {serval::AffinityPolicy::None,
              serval::AffinityPolicy::PhysicalFirst,
              serval::AffinityPolicy::Sequential}) {
            serval::ThreadPool pool(2u, pol);
            uint32_t marks[16]{};
#if defined(__linux__)
            std::atomic<int> helper_cpu_count{-1};
            std::atomic<int> helper_first_cpu{-1};
#endif
            pool.parallel_for(0u, 16u, [&](uint32_t wid, size_t b, size_t e) noexcept {
#if defined(__linux__)
                if (wid == 1u) {
                    const std::vector<int> wcpus = query_thread_cpus();
                    helper_cpu_count.store(static_cast<int>(wcpus.size()),
                                           std::memory_order_relaxed);
                    helper_first_cpu.store(wcpus.empty() ? -1 : wcpus[0],
                                           std::memory_order_relaxed);
                }
#else
                (void)wid;
#endif
                for (size_t i = b; i < e; ++i) marks[i] = static_cast<uint32_t>(i + 1u);
            });
            for (size_t i = 0u; i < 16u; ++i) CHECK(marks[i] == static_cast<uint32_t>(i + 1u));
#if defined(__linux__)
            if (!proc_allowed.empty()) {
                const int wcnt = helper_cpu_count.load(std::memory_order_relaxed);
                const int wcpu = helper_first_cpu.load(std::memory_order_relaxed);
                if (pol == serval::AffinityPolicy::None) {
                    CHECK(wcnt == static_cast<int>(proc_allowed.size()));
                } else if (can_pin) {
                    if (pol == serval::AffinityPolicy::Sequential) {
                        CHECK(wcnt == 1);
                        CHECK(wcpu == proc_allowed[1u % proc_allowed.size()]);
                    } else {
                        CHECK(wcnt == 1);
                        CHECK(wcpu == expected_phys[1u % expected_phys.size()]);
                    }
                } else {
                    CHECK(wcnt >= 1);
                }
            }
#endif
        }
    }
}

}  // namespace

int main() {
    test_compact_frame_untouched();
    test_short_frame_exhaustive();
    test_relative_frame_exhaustive();
    test_live_stream_framing_roundtrip();
    test_wave_c4_public_header_fixes();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_headers: FAILED (%d failures across %llu assertions)\n",
                     g_failures, static_cast<unsigned long long>(g_assertions));
        return 1;
    }
    std::printf("test_headers: PASS (%llu assertions)\n",
                static_cast<unsigned long long>(g_assertions));
    return 0;
}
