// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Streaming C99 ABI (include/serval/serval_c.h).
// Covers:
//   - Version/status/tier/ISA introspection & pure Mode 2 helper parity
//   - Mode 2 legacy 32 B, M2-Var compact (8..14 B), M2-R relative (6/7 B),
//     StreamCompactFrame (5..14 B), F1 StreamShortFrame (2..14 B), and F2
//     StreamRelativeFrame (2/5/6/7 B) C ABI serdes vs C++20 1:1 parity + anti-aliasing
//   - Shared serval_thread_pool_t (create/destroy/num_threads), stream *_create_with_pool,
//     refcounted pool destroy-before-handle lifetime, and multi-thread CThreadPool
//   - Mode 2 serval_stream_decoder_{set,get}_verify_wire_consistency (false vs true, reset
//     persistence, callback reentrancy guard), sampled W=1024 & tiny zero-cache
//   - Hostile NULL/overlapping/wrapping/misaligned inputs, invalid enums, re-entrancy guards

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#include "serval.hpp"
#include "serval/serval_c.h"

namespace {

[[noreturn]] void fuzz_fail(const char* expr, int line) noexcept {
    std::fprintf(stderr, "fuzz_c_api invariant violation at line %d: %s\n", line, expr);
    std::fflush(stderr);
    std::abort();
}

#define FUZZ_CHECK(cond)                      \
    do {                                      \
        if (!(cond)) {                        \
            fuzz_fail(#cond, __LINE__);       \
        }                                     \
    } while (false)

struct PoolGuard {
    serval_thread_pool_t* ptr = nullptr;
    ~PoolGuard() noexcept {
        if (ptr != nullptr) {
            FUZZ_CHECK(serval_thread_pool_destroy(ptr) == SERVAL_STATUS_OK);
        }
    }
    void release_early() noexcept {
        if (ptr != nullptr) {
            FUZZ_CHECK(serval_thread_pool_destroy(ptr) == SERVAL_STATUS_OK);
            ptr = nullptr;
        }
    }
};

struct StreamEncGuard {
    serval_stream_encoder_t* ptr = nullptr;
    ~StreamEncGuard() noexcept {
        FUZZ_CHECK(serval_stream_encoder_destroy(ptr) == SERVAL_STATUS_OK);
    }
};

struct StreamDecGuard {
    serval_stream_decoder_t* ptr = nullptr;
    ~StreamDecGuard() noexcept {
        FUZZ_CHECK(serval_stream_decoder_destroy(ptr) == SERVAL_STATUS_OK);
    }
};

uint64_t splitmix64(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

void fill_deterministic_packet(uint8_t* dst, size_t len, uint64_t seed) noexcept {
    uint64_t s = seed;
    size_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = splitmix64(s);
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < len) {
        const uint64_t v = splitmix64(s);
        std::memcpy(dst + i, &v, len - i);
    }
}

void check_all_filled(const uint8_t* p, size_t n, uint8_t val) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        FUZZ_CHECK(p[i] == val);
    }
}

// ----------------------------------------------------------------------------
// 1. Introspection, Pure Helpers & ALL Mode 2 C ABI Header Serdes
//    (Legacy 32 B, M2-Var, M2-R, StreamCompactFrame, Short, Relative + Wraps)
// ----------------------------------------------------------------------------
void fuzz_c_helpers_and_headers(FuzzedDataProvider& fdp) noexcept {
    FUZZ_CHECK(serval_abi_version() == SERVAL_C_ABI_VERSION);
    FUZZ_CHECK(serval_version_string() != nullptr);
    FUZZ_CHECK(std::strcmp(serval_version_string(), serval::version_string()) == 0);
    FUZZ_CHECK(serval_active_isa_name() != nullptr);
    FUZZ_CHECK(serval_host_max_isa_name() != nullptr);
    FUZZ_CHECK(serval_active_isa() == static_cast<serval_isa_t>(serval::active_isa()));
    FUZZ_CHECK(serval_host_max_isa() == static_cast<serval_isa_t>(serval::supported_isa()));
    FUZZ_CHECK((serval_has_forced_isa() != 0) == serval::has_forced_isa());

    const int32_t raw_st = fdp.ConsumeIntegral<int32_t>();
    const uint32_t raw_tier = fdp.ConsumeIntegral<uint32_t>();
    const uint32_t raw_isa = fdp.ConsumeIntegral<uint32_t>();
    FUZZ_CHECK(serval_status_string(raw_st) != nullptr);
    FUZZ_CHECK(serval_tier_name(raw_tier) != nullptr);
    FUZZ_CHECK(serval_isa_name(raw_isa) != nullptr);
    const int isa_sup = serval_isa_supported(raw_isa);
    FUZZ_CHECK(isa_sup == 0 || isa_sup == 1);
    if (raw_isa > SERVAL_ISA_AVX512_GFNI) {
        FUZZ_CHECK(isa_sup == 0);
        FUZZ_CHECK(serval_set_forced_isa(raw_isa) == SERVAL_STATUS_INVALID_ARGUMENT);
    }

    // Shared thread pool basic error/wrap/NULL checks
    {
        FUZZ_CHECK(serval_thread_pool_destroy(nullptr) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_thread_pool_num_threads(nullptr) == 0u);
        FUZZ_CHECK(serval_thread_pool_create(1u, nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);
        alignas(16) uint8_t slot[16]{};
        auto* p = reinterpret_cast<serval_thread_pool_t*>(slot);
        FUZZ_CHECK(serval_thread_pool_create(SERVAL_MAX_THREADS + 1u, &p) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(p == nullptr);
        // Hostile wrapping out_pool pointer -> SERVAL_STATUS_INVALID_SIZE without deref!
        const auto wrap_u = std::numeric_limits<uintptr_t>::max() - uintptr_t{2u};
        auto** wrap_pp = reinterpret_cast<serval_thread_pool_t**>(wrap_u);
        FUZZ_CHECK(serval_thread_pool_create(1u, wrap_pp) == SERVAL_STATUS_INVALID_SIZE);
    }

    const size_t s = fdp.ConsumeIntegralInRange<size_t>(0u, 65536u);
    // Pure Mode 2 wire helper vs C++20
    const uint32_t pf = fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u);
    const size_t c_m2_wire = serval_stream_repair_wire_bytes(s, pf);
    if (pf == SERVAL_STREAM_PARITY_GF16) {
        FUZZ_CHECK(c_m2_wire == serval::stream_repair_wire_bytes(s, serval::StreamParityField::GF16));
    } else if (pf == SERVAL_STREAM_PARITY_GF32) {
        FUZZ_CHECK(c_m2_wire == serval::stream_repair_wire_bytes(s, serval::StreamParityField::GF32));
    } else {
        FUZZ_CHECK(c_m2_wire == 0u);
    }

    // Mode 2 Legacy 32 B + M2-Var + M2-R + StreamCompactFrame Serdes vs C++20!
    {
        const std::vector<uint8_t> raw = fdp.ConsumeBytes<uint8_t>(36u);
        const uint8_t* rp = raw.empty() ? nullptr : raw.data();
        const serval::ConstByteSpan rspan =
            raw.empty() ? serval::ConstByteSpan{} : serval::ConstByteSpan{raw.data(), raw.size()};

        // Legacy 32 B parity
        serval_stream_repair_header_t ch{};
        serval::RepairHeader cpph{};
        const serval_status_t cst = serval_stream_repair_header_deserialize(rp, raw.size(), &ch);
        const serval::Status cppst = serval::RepairHeader::deserialize(rspan, cpph);
        FUZZ_CHECK(cst == static_cast<serval_status_t>(cppst));
        if (cst == SERVAL_STATUS_OK) {
            FUZZ_CHECK(ch.win_start == cpph.win_start &&
                       ch.win_end_exclusive == cpph.win_end_exclusive &&
                       ch.repair_seq == cpph.repair_seq &&
                       ch.repair_coord == cpph.repair_coord &&
                       ch.flags == cpph.flags &&
                       ch.reserved == cpph.reserved);
            FUZZ_CHECK((serval_stream_repair_header_is_canonical_anchored(&ch) != 0) ==
                       cpph.is_canonical_anchored_repair());
            FUZZ_CHECK(serval_stream_repair_header_compact_size(&ch) ==
                       cpph.compact_serialized_size());
            FUZZ_CHECK(serval_stream_repair_header_relative_size(&ch) ==
                       cpph.relative_serialized_size());

            std::array<uint8_t, 32u> cb{};
            std::array<uint8_t, 32u> cppb{};
            FUZZ_CHECK(serval_stream_repair_header_serialize(&ch, cb.data(), cb.size()) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(cpph.serialize(serval::ByteSpan{cppb.data(), cppb.size()}) ==
                       serval::Status::Ok);
            FUZZ_CHECK(std::memcmp(cb.data(), cppb.data(), 32u) == 0);
        }

        // M2-Var raw deserialize parity
        serval_stream_repair_header_t ch_c{};
        serval::RepairHeader cpph_c{};
        size_t c_cons = 0u;
        size_t cpp_cons = 0u;
        const serval_status_t st_m2c = serval_stream_repair_header_deserialize_compact(
            rp, raw.size(), &ch_c, &c_cons);
        const serval::Status st_cpp2c =
            serval::RepairHeader::deserialize_compact(rspan, cpph_c, cpp_cons);
        FUZZ_CHECK(st_m2c == static_cast<serval_status_t>(st_cpp2c));
        if (st_m2c == SERVAL_STATUS_OK) {
            FUZZ_CHECK(c_cons == cpp_cons);
            std::array<uint8_t, 16u> rb{};
            size_t rw = 0u;
            FUZZ_CHECK(serval_stream_repair_header_serialize_compact(
                           &ch_c, rb.data(), rb.size(), &rw) == SERVAL_STATUS_OK);
            FUZZ_CHECK(rw == c_cons && std::memcmp(rb.data(), rp, c_cons) == 0);
        }

        // M2-R relative deserialize parity (both valid & >= 2^18 adversarial spans)
        const uint64_t min_ws = fdp.ConsumeIntegralInRange<uint64_t>(0u, 1000000u);
        const uint64_t span = fdp.ConsumeIntegralInRange<uint64_t>(
            0u, SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN + 8u);
        const uint64_t max_ws = min_ws + span;
        serval_stream_repair_header_t ch_r{};
        serval::RepairHeader cpph_r{};
        size_t cr_cons = 0u;
        size_t cppr_cons = 0u;
        const serval_status_t st_m2r = serval_stream_repair_header_deserialize_relative(
            rp, raw.size(), min_ws, max_ws, &ch_r, &cr_cons);
        const serval::Status st_cpp2r = serval::RepairHeader::deserialize_relative(
            rspan, min_ws, max_ws, cpph_r, cppr_cons);
        FUZZ_CHECK(st_m2r == static_cast<serval_status_t>(st_cpp2r));
        if (st_m2r == SERVAL_STATUS_OK) {
            FUZZ_CHECK(cr_cons == cppr_cons);
            FUZZ_CHECK(ch_r.win_start == cpph_r.win_start &&
                       ch_r.win_end_exclusive == cpph_r.win_end_exclusive &&
                       ch_r.repair_seq == cpph_r.repair_seq &&
                       ch_r.repair_coord == cpph_r.repair_coord &&
                       ch_r.flags == cpph_r.flags &&
                       ch_r.reserved == cpph_r.reserved);
            std::array<uint8_t, 8u> rb{};
            size_t rw = 0u;
            FUZZ_CHECK(serval_stream_repair_header_serialize_relative(
                           &ch_r, rb.data(), rb.size(), &rw) == SERVAL_STATUS_OK);
            FUZZ_CHECK(rw == cr_cons && std::memcmp(rb.data(), rp, cr_cons) == 0);
        }

        // StreamCompactFrame prefix/source/repair/deserialize parity
        FUZZ_CHECK(serval_stream_compact_frame_size_from_prefix(rp, raw.size()) ==
                   serval::StreamCompactFrame::encoded_size_from_prefix(rspan));
        const uint64_t seq = fdp.ConsumeIntegral<uint64_t>();
        FUZZ_CHECK(serval_stream_compact_frame_source_size(seq) ==
                   serval::StreamCompactFrame::source_serialized_size(seq));
        std::array<uint8_t, 16u> sfb{};
        size_t sfw = 0u;
        const serval_status_t st_sfs =
            serval_stream_compact_frame_serialize_source(seq, sfb.data(), sfb.size(), &sfw);
        if (seq <= serval::kStreamMaxSequence) {
            FUZZ_CHECK(st_sfs == SERVAL_STATUS_OK);
            serval_stream_compact_frame_t cf{};
            size_t cfc = 0u;
            FUZZ_CHECK(serval_stream_compact_frame_deserialize(sfb.data(), sfw, &cf, &cfc) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(cfc == sfw && cf.kind == SERVAL_STREAM_FRAME_SOURCE &&
                       cf.reserved == 0u && cf.source_seq == seq);
        } else {
            FUZZ_CHECK(st_sfs == SERVAL_STATUS_INVALID_ARGUMENT);
        }

        serval_stream_compact_frame_t cf_raw{};
        serval::StreamCompactFrame cppf_raw{};
        size_t fc_c = 0u;
        size_t fc_cpp = 0u;
        const serval_status_t st_fd =
            serval_stream_compact_frame_deserialize(rp, raw.size(), &cf_raw, &fc_c);
        const serval::Status st_cppfd =
            serval::StreamCompactFrame::deserialize(rspan, cppf_raw, fc_cpp);
        FUZZ_CHECK(st_fd == static_cast<serval_status_t>(st_cppfd));
        if (st_fd == SERVAL_STATUS_OK) {
            FUZZ_CHECK(fc_c == fc_cpp && cf_raw.reserved == 0u);
            const serval_stream_compact_frame_kind_t exp_kind =
                (cppf_raw.kind == serval::StreamCompactFrame::Kind::Source)
                    ? SERVAL_STREAM_FRAME_SOURCE
                    : SERVAL_STREAM_FRAME_REPAIR;
            FUZZ_CHECK(cf_raw.kind == exp_kind &&
                       cf_raw.source_seq == cppf_raw.source_seq &&
                       cf_raw.repair.win_start == cppf_raw.repair.win_start &&
                       cf_raw.repair.win_end_exclusive == cppf_raw.repair.win_end_exclusive &&
                       cf_raw.repair.repair_seq == cppf_raw.repair.repair_seq &&
                       cf_raw.repair.repair_coord == cppf_raw.repair.repair_coord &&
                       cf_raw.repair.flags == cppf_raw.repair.flags &&
                       cf_raw.repair.reserved == cppf_raw.repair.reserved);
            if (cf_raw.kind == SERVAL_STREAM_FRAME_REPAIR) {
                std::array<uint8_t, 16u> rfb{};
                size_t rfw = 0u;
                FUZZ_CHECK(serval_stream_compact_frame_serialize_repair(
                               &cf_raw.repair, rfb.data(), rfb.size(), &rfw) == SERVAL_STATUS_OK);
                FUZZ_CHECK(rfw == fc_c && std::memcmp(rfb.data(), rp, fc_c) == 0);
            }
        }

        // F1 StreamShortFrame (6 additive C ABI symbols) vs C++20 1:1 parity!
        {
            FUZZ_CHECK(serval_stream_short_frame_size_from_prefix(rp, raw.size()) ==
                       serval::StreamShortFrame::encoded_size_from_prefix(rspan));
            FUZZ_CHECK(serval_stream_short_frame_source_size(seq) ==
                       serval::StreamShortFrame::source_serialized_size(seq));
            FUZZ_CHECK(serval_stream_short_frame_repair_size(nullptr) == 0u);

            std::array<uint8_t, 16u> f1_sb{};
            std::array<uint8_t, 16u> cpp_f1_sb{};
            f1_sb.fill(0xA5u);
            cpp_f1_sb.fill(0xA5u);
            size_t f1_sw = 0x5555u;
            size_t cpp_f1_sw = 0x5555u;
            const serval_status_t st_f1s =
                serval_stream_short_frame_serialize_source(seq, f1_sb.data(), f1_sb.size(), &f1_sw);
            const serval::Status st_cpp_f1s = serval::StreamShortFrame::serialize_source(
                seq, serval::ByteSpan{cpp_f1_sb.data(), cpp_f1_sb.size()}, cpp_f1_sw);
            FUZZ_CHECK(st_f1s == static_cast<serval_status_t>(st_cpp_f1s));
            if (st_f1s == SERVAL_STATUS_OK) {
                FUZZ_CHECK(f1_sw == cpp_f1_sw && f1_sw <= f1_sb.size());
                FUZZ_CHECK(std::memcmp(f1_sb.data(), cpp_f1_sb.data(), f1_sw) == 0);
                serval_stream_compact_frame_t f1_rt{};
                size_t f1_c = 0x7777u;
                const bool pass_f1_c = fdp.ConsumeBool();
                FUZZ_CHECK(serval_stream_short_frame_deserialize(
                               f1_sb.data(), f1_sw, &f1_rt, pass_f1_c ? &f1_c : nullptr) ==
                           SERVAL_STATUS_OK);
                if (pass_f1_c) {
                    FUZZ_CHECK(f1_c == f1_sw);
                } else {
                    FUZZ_CHECK(f1_c == 0x7777u);
                }
                FUZZ_CHECK(f1_rt.kind == SERVAL_STREAM_FRAME_SOURCE && f1_rt.reserved == 0u &&
                           f1_rt.source_seq == seq);
            } else {
                check_all_filled(f1_sb.data(), f1_sb.size(), 0xA5u);
                FUZZ_CHECK(f1_sw == 0x5555u);
            }

            // Raw bytes F1 deserialize vs C++20 1:1 parity + untouched failure sentinels
            serval_stream_compact_frame_t f1_sent{};
            f1_sent.kind = 0xDEADBEEFu;
            f1_sent.reserved = 0xCAFEBABEu;
            f1_sent.source_seq = 0x1122334455667788ull;
            f1_sent.repair.win_start = 0x2233445566778899ull;
            f1_sent.repair.win_end_exclusive = 0x33445566778899AAull;
            f1_sent.repair.repair_seq = 0x445566778899AABBull;
            f1_sent.repair.repair_coord = 0x55667788u;
            f1_sent.repair.flags = 0x99AAu;
            f1_sent.repair.reserved = 0xBBCCu;

            serval_stream_compact_frame_t f1_raw = f1_sent;
            serval::StreamShortFrame cpp_f1_raw{};
            size_t f1_rc = 0x3333u;
            size_t cpp_f1_rc = 0x3333u;
            const serval_status_t st_f1d =
                serval_stream_short_frame_deserialize(rp, raw.size(), &f1_raw, &f1_rc);
            const serval::Status st_cpp_f1d =
                serval::StreamShortFrame::deserialize(rspan, cpp_f1_raw, cpp_f1_rc);
            FUZZ_CHECK(st_f1d == static_cast<serval_status_t>(st_cpp_f1d));
            if (st_f1d == SERVAL_STATUS_OK) {
                FUZZ_CHECK(f1_rc == cpp_f1_rc && f1_raw.reserved == 0u && f1_rc <= raw.size());
                if (f1_raw.kind == SERVAL_STREAM_FRAME_REPAIR) {
                    FUZZ_CHECK(cpp_f1_raw.kind == serval::StreamShortFrame::Kind::Repair);
                    FUZZ_CHECK(f1_raw.repair.win_start == cpp_f1_raw.repair.win_start &&
                               f1_raw.repair.win_end_exclusive == cpp_f1_raw.repair.win_end_exclusive &&
                               f1_raw.repair.repair_coord == cpp_f1_raw.repair.repair_coord &&
                               f1_raw.repair.flags == cpp_f1_raw.repair.flags &&
                               f1_raw.repair.repair_seq == cpp_f1_raw.repair.repair_seq &&
                               f1_raw.repair.reserved == cpp_f1_raw.repair.reserved);
                    FUZZ_CHECK(serval_stream_short_frame_repair_size(&f1_raw.repair) == f1_rc);
                    std::array<uint8_t, 16u> f1_rb{};
                    size_t f1_rw = 0u;
                    FUZZ_CHECK(serval_stream_short_frame_serialize_repair(
                                   &f1_raw.repair, f1_rb.data(), f1_rb.size(), &f1_rw) ==
                               SERVAL_STATUS_OK);
                    FUZZ_CHECK(f1_rw == f1_rc && std::memcmp(f1_rb.data(), rp, f1_rc) == 0);
                } else {
                    FUZZ_CHECK(f1_raw.kind == SERVAL_STREAM_FRAME_SOURCE &&
                               cpp_f1_raw.kind == serval::StreamShortFrame::Kind::Source &&
                               f1_raw.source_seq == cpp_f1_raw.source_seq);
                }
            } else {
                FUZZ_CHECK(f1_rc == 0x3333u);
                FUZZ_CHECK(f1_raw.kind == f1_sent.kind &&
                           f1_raw.reserved == f1_sent.reserved &&
                           f1_raw.source_seq == f1_sent.source_seq &&
                           f1_raw.repair.win_start == f1_sent.repair.win_start &&
                           f1_raw.repair.win_end_exclusive == f1_sent.repair.win_end_exclusive &&
                           f1_raw.repair.repair_seq == f1_sent.repair.repair_seq &&
                           f1_raw.repair.repair_coord == f1_sent.repair.repair_coord &&
                           f1_raw.repair.flags == f1_sent.repair.flags &&
                           f1_raw.repair.reserved == f1_sent.repair.reserved);
            }

            // Structured F1 repair serialize/deserialize parity across short (W<=256) vs M2-Var fallback
            // (feed nonzero repair_seq to verify canonical 0 decode!)
            serval_stream_repair_header_t f1_hdr{};
            f1_hdr.win_start = fdp.ConsumeBool() ? fdp.ConsumeIntegralInRange<uint64_t>(0u, 70000u)
                                                 : (uint64_t{1u} << 32u);
            const uint64_t f1_len = fdp.ConsumeBool() ? fdp.ConsumeIntegralInRange<uint64_t>(1u, 256u)
                                                      : fdp.ConsumeIntegralInRange<uint64_t>(257u, 1024u);
            f1_hdr.win_end_exclusive = f1_hdr.win_start + f1_len;
            f1_hdr.repair_seq = fdp.ConsumeIntegral<uint64_t>() | 1ull;
            const bool f1_gf32 = fdp.ConsumeBool();
            f1_hdr.flags = f1_gf32 ? SERVAL_STREAM_REPAIR_FLAG_GF32 : uint16_t{0u};
            f1_hdr.reserved = 0u;
            f1_hdr.repair_coord = f1_gf32 ? (0x800000u | fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFFFu))
                                          : (0x8000u | fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFu));
            serval::RepairHeader cpp_f1_h{f1_hdr.win_start, f1_hdr.win_end_exclusive, f1_hdr.repair_seq,
                                          f1_hdr.repair_coord, f1_hdr.flags, f1_hdr.reserved};
            FUZZ_CHECK(serval_stream_short_frame_repair_size(&f1_hdr) ==
                       serval::StreamShortFrame::repair_serialized_size(cpp_f1_h));
            std::array<uint8_t, 16u> f1_rb{};
            std::array<uint8_t, 16u> cpp_f1_rb{};
            size_t f1_rw = 0u, cpp_f1_rw = 0u;
            FUZZ_CHECK(serval_stream_short_frame_serialize_repair(
                           &f1_hdr, f1_rb.data(), f1_rb.size(), &f1_rw) == SERVAL_STATUS_OK);
            FUZZ_CHECK(serval::StreamShortFrame::serialize_repair(
                           cpp_f1_h, serval::ByteSpan{cpp_f1_rb.data(), cpp_f1_rb.size()}, cpp_f1_rw) ==
                       serval::Status::Ok);
            FUZZ_CHECK(f1_rw == cpp_f1_rw && std::memcmp(f1_rb.data(), cpp_f1_rb.data(), f1_rw) == 0);
            serval_stream_compact_frame_t f1_rdec{};
            size_t f1_rcons = 0u;
            FUZZ_CHECK(serval_stream_short_frame_deserialize(f1_rb.data(), f1_rw, &f1_rdec, &f1_rcons) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(f1_rcons == f1_rw && f1_rdec.kind == SERVAL_STREAM_FRAME_REPAIR &&
                       f1_rdec.repair.win_start == f1_hdr.win_start &&
                       f1_rdec.repair.win_end_exclusive == f1_hdr.win_end_exclusive &&
                       f1_rdec.repair.repair_coord == f1_hdr.repair_coord &&
                       f1_rdec.repair.flags == f1_hdr.flags &&
                       f1_rdec.repair.repair_seq == 0u);
        }

        // F2 StreamRelativeFrame (6 additive C ABI symbols, b = 15) vs C++20 1:1 parity!
        {
            FUZZ_CHECK(serval_stream_relative_frame_size_from_prefix(rp, raw.size()) ==
                       serval::StreamRelativeFrame::encoded_size_from_prefix(rspan));
            FUZZ_CHECK(serval_stream_relative_frame_source_size(seq) ==
                       serval::StreamRelativeFrame::source_serialized_size(seq));
            FUZZ_CHECK(serval_stream_relative_frame_repair_size(nullptr) == 0u);

            std::array<uint8_t, 8u> f2_sb{};
            std::array<uint8_t, 8u> cpp_f2_sb{};
            f2_sb.fill(0xA5u);
            cpp_f2_sb.fill(0xA5u);
            size_t f2_sw = 0x5555u;
            size_t cpp_f2_sw = 0x5555u;
            const serval_status_t st_f2s =
                serval_stream_relative_frame_serialize_source(seq, f2_sb.data(), f2_sb.size(), &f2_sw);
            const serval::Status st_cpp_f2s = serval::StreamRelativeFrame::serialize_source(
                seq, serval::ByteSpan{cpp_f2_sb.data(), cpp_f2_sb.size()}, cpp_f2_sw);
            FUZZ_CHECK(st_f2s == static_cast<serval_status_t>(st_cpp_f2s));
            if (st_f2s == SERVAL_STATUS_OK) {
                FUZZ_CHECK(f2_sw == cpp_f2_sw && f2_sw == 2u);
                FUZZ_CHECK(std::memcmp(f2_sb.data(), cpp_f2_sb.data(), f2_sw) == 0);
                const uint64_t f2_back = std::min<uint64_t>(seq, 1024u);
                const uint64_t f2_min = seq - f2_back;
                const uint64_t f2_max = seq;
                serval_stream_compact_frame_t f2_rt{};
                size_t f2_c = 0u;
                FUZZ_CHECK(serval_stream_relative_frame_deserialize(
                               f2_sb.data(), f2_sw, f2_min, f2_max, &f2_rt, &f2_c) == SERVAL_STATUS_OK);
                FUZZ_CHECK(f2_c == 2u && f2_rt.kind == SERVAL_STREAM_FRAME_SOURCE &&
                           f2_rt.reserved == 0u && f2_rt.source_seq == seq);
            } else {
                check_all_filled(f2_sb.data(), f2_sb.size(), 0xA5u);
                FUZZ_CHECK(f2_sw == 0x5555u);
            }

            // Raw bytes F2 deserialize vs C++20 1:1 parity + untouched failure sentinels
            const uint64_t f2_min_ws = fdp.ConsumeIntegralInRange<uint64_t>(0u, 1000000u);
            const uint64_t f2_span = fdp.ConsumeIntegralInRange<uint64_t>(
                0u, serval::StreamRelativeFrame::kMaxSpan + 8u);
            const uint64_t f2_max_ws = f2_min_ws + f2_span;

            serval_stream_compact_frame_t f2_sent{};
            f2_sent.kind = 0xDEADBEEFu;
            f2_sent.reserved = 0xCAFEBABEu;
            f2_sent.source_seq = 0x1122334455667788ull;
            f2_sent.repair.win_start = 0x2233445566778899ull;
            f2_sent.repair.win_end_exclusive = 0x33445566778899AAull;
            f2_sent.repair.repair_seq = 0x445566778899AABBull;
            f2_sent.repair.repair_coord = 0x55667788u;
            f2_sent.repair.flags = 0x99AAu;
            f2_sent.repair.reserved = 0xBBCCu;

            serval_stream_compact_frame_t f2_raw = f2_sent;
            serval::StreamRelativeFrame cpp_f2_raw{};
            size_t f2_rc = 0x3333u;
            size_t cpp_f2_rc = 0x3333u;
            const serval_status_t st_f2d = serval_stream_relative_frame_deserialize(
                rp, raw.size(), f2_min_ws, f2_max_ws, &f2_raw, &f2_rc);
            const serval::Status st_cpp_f2d = serval::StreamRelativeFrame::deserialize(
                rspan, f2_min_ws, f2_max_ws, cpp_f2_raw, cpp_f2_rc);
            FUZZ_CHECK(st_f2d == static_cast<serval_status_t>(st_cpp_f2d));
            if (st_f2d == SERVAL_STATUS_OK) {
                FUZZ_CHECK(f2_rc == cpp_f2_rc && f2_raw.reserved == 0u && f2_rc <= raw.size());
                if (f2_raw.kind == SERVAL_STREAM_FRAME_REPAIR) {
                    FUZZ_CHECK(cpp_f2_raw.kind == serval::StreamRelativeFrame::Kind::Repair);
                    // Direct decoded field comparison against C++20 catches any +-32,768 shift!
                    FUZZ_CHECK(f2_raw.repair.win_start == cpp_f2_raw.repair.win_start &&
                               f2_raw.repair.win_end_exclusive == cpp_f2_raw.repair.win_end_exclusive &&
                               f2_raw.repair.repair_coord == cpp_f2_raw.repair.repair_coord &&
                               f2_raw.repair.flags == cpp_f2_raw.repair.flags &&
                               f2_raw.repair.repair_seq == cpp_f2_raw.repair.repair_seq &&
                               f2_raw.repair.reserved == cpp_f2_raw.repair.reserved);
                    FUZZ_CHECK(serval_stream_relative_frame_repair_size(&f2_raw.repair) == f2_rc);
                    std::array<uint8_t, 8u> f2_rb{};
                    size_t f2_rw = 0u;
                    FUZZ_CHECK(serval_stream_relative_frame_serialize_repair(
                                   &f2_raw.repair, f2_rb.data(), f2_rb.size(), &f2_rw) ==
                               SERVAL_STATUS_OK);
                    FUZZ_CHECK(f2_rw == f2_rc && std::memcmp(f2_rb.data(), rp, f2_rc) == 0);
                } else {
                    FUZZ_CHECK(f2_raw.kind == SERVAL_STREAM_FRAME_SOURCE &&
                               cpp_f2_raw.kind == serval::StreamRelativeFrame::Kind::Source &&
                               f2_raw.source_seq == cpp_f2_raw.source_seq);
                }
            } else {
                FUZZ_CHECK(f2_rc == 0x3333u);
                FUZZ_CHECK(f2_raw.kind == f2_sent.kind &&
                           f2_raw.reserved == f2_sent.reserved &&
                           f2_raw.source_seq == f2_sent.source_seq &&
                           f2_raw.repair.win_start == f2_sent.repair.win_start &&
                           f2_raw.repair.win_end_exclusive == f2_sent.repair.win_end_exclusive &&
                           f2_raw.repair.repair_seq == f2_sent.repair.repair_seq &&
                           f2_raw.repair.repair_coord == f2_sent.repair.repair_coord &&
                           f2_raw.repair.flags == f2_sent.repair.flags &&
                           f2_raw.repair.reserved == f2_sent.repair.reserved);
            }

            // Structured F2 repair (5 B tiny GF16 / 6 B full GF16 / 7 B GF32) parity
            // (feed nonzero repair_seq to verify canonical 0 decode!)
            serval_stream_repair_header_t f2_hdr{};
            f2_hdr.win_start = fdp.ConsumeIntegralInRange<uint64_t>(0u, 1000000u);
            const uint64_t f2_len = fdp.ConsumeBool() ? fdp.ConsumeIntegralInRange<uint64_t>(1u, 256u)
                                                      : fdp.ConsumeIntegralInRange<uint64_t>(257u, 16384u);
            f2_hdr.win_end_exclusive = f2_hdr.win_start + f2_len;
            f2_hdr.repair_seq = fdp.ConsumeIntegral<uint64_t>() | 1ull;
            const bool f2_gf32 = fdp.ConsumeBool();
            f2_hdr.flags = f2_gf32 ? SERVAL_STREAM_REPAIR_FLAG_GF32 : uint16_t{0u};
            f2_hdr.reserved = 0u;
            f2_hdr.repair_coord = f2_gf32 ? (0x800000u | fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFFFu))
                                          : (0x8000u | fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFu));
            serval::RepairHeader cpp_f2_h{f2_hdr.win_start, f2_hdr.win_end_exclusive, f2_hdr.repair_seq,
                                          f2_hdr.repair_coord, f2_hdr.flags, f2_hdr.reserved};
            FUZZ_CHECK(serval_stream_relative_frame_repair_size(&f2_hdr) ==
                       serval::StreamRelativeFrame::repair_serialized_size(cpp_f2_h));
            std::array<uint8_t, 8u> f2_rb{};
            std::array<uint8_t, 8u> cpp_f2_rb{};
            size_t f2_rw = 0u, cpp_f2_rw = 0u;
            FUZZ_CHECK(serval_stream_relative_frame_serialize_repair(
                           &f2_hdr, f2_rb.data(), f2_rb.size(), &f2_rw) == SERVAL_STATUS_OK);
            FUZZ_CHECK(serval::StreamRelativeFrame::serialize_repair(
                           cpp_f2_h, serval::ByteSpan{cpp_f2_rb.data(), cpp_f2_rb.size()}, cpp_f2_rw) ==
                       serval::Status::Ok);
            FUZZ_CHECK(f2_rw == cpp_f2_rw && std::memcmp(f2_rb.data(), cpp_f2_rb.data(), f2_rw) == 0);
            serval_stream_compact_frame_t f2_rdec{};
            size_t f2_rcons = 0u;
            const uint64_t f2_lo = (f2_hdr.win_start >= 1000u) ? (f2_hdr.win_start - 1000u) : 0u;
            FUZZ_CHECK(serval_stream_relative_frame_deserialize(
                           f2_rb.data(), f2_rw, f2_lo, f2_lo + 32767u, &f2_rdec, &f2_rcons) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(f2_rcons == f2_rw && f2_rdec.kind == SERVAL_STREAM_FRAME_REPAIR &&
                       f2_rdec.repair.win_start == f2_hdr.win_start &&
                       f2_rdec.repair.win_end_exclusive == f2_hdr.win_end_exclusive &&
                       f2_rdec.repair.repair_coord == f2_hdr.repair_coord &&
                       f2_rdec.repair.flags == f2_hdr.flags &&
                       f2_rdec.repair.repair_seq == 0u);
        }

        // Overlap & pointer-wrap checks on Mode 2 compact/relative/F1/F2 C API
        FUZZ_CHECK(serval_stream_repair_header_serialize(
                       &ch, reinterpret_cast<uint8_t*>(&ch), sizeof(ch)) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        {
            alignas(serval_stream_repair_header_t) uint8_t raw_h[sizeof(serval_stream_repair_header_t)]{};
            auto* ph = new (raw_h) serval_stream_repair_header_t{};
            ph->win_start = 10u;
            ph->win_end_exclusive = 26u;
            ph->repair_coord = 0x8001u;
            FUZZ_CHECK(serval_stream_short_frame_serialize_repair(ph, raw_h, sizeof(raw_h), nullptr) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(serval_stream_relative_frame_serialize_repair(ph, raw_h, sizeof(raw_h), nullptr) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
        }
        const auto wrap_u = std::numeric_limits<uintptr_t>::max() - uintptr_t{3u};
        auto* wrap_p = reinterpret_cast<uint8_t*>(wrap_u);
        FUZZ_CHECK(serval_stream_repair_header_serialize_compact(&ch, wrap_p, 16u, nullptr) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_stream_compact_frame_deserialize(wrap_p, 16u, &cf_raw, nullptr) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_stream_short_frame_serialize_source(1u, wrap_p, 16u, nullptr) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_stream_short_frame_deserialize(wrap_p, 16u, &cf_raw, nullptr) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_stream_relative_frame_serialize_source(1u, wrap_p, 8u, nullptr) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_stream_relative_frame_deserialize(wrap_p, 8u, 0u, 100u, &cf_raw, nullptr) ==
                   SERVAL_STATUS_INVALID_SIZE);
    }
}

// ----------------------------------------------------------------------------
// 3. Mode 2 C ABI End-to-End + Shared Pool + C++20 Wire Identity + Re-Entrancy
// ----------------------------------------------------------------------------
struct CStreamCbCtx {
    serval_stream_decoder_t* dec = nullptr;
    uint64_t seq_base = 0u;
    size_t S = 0u;
    const std::vector<uint8_t>* truth = nullptr;
    size_t truth_count = 0u;
    bool test_reentrancy = false;
    uint64_t fires = 0u;
    std::vector<uint64_t> recovered_seqs{};
};

void SERVAL_CALL c_stream_on_recover(void* user_ctx,
                                     uint64_t seq,
                                     const uint8_t* data,
                                     size_t packet_bytes) {
    auto* ctx = static_cast<CStreamCbCtx*>(user_ctx);
    FUZZ_CHECK(data != nullptr && packet_bytes == ctx->S);
    FUZZ_CHECK(seq >= ctx->seq_base);
    const uint64_t rel = seq - ctx->seq_base;
    FUZZ_CHECK(rel < ctx->truth_count);
    FUZZ_CHECK(std::memcmp(data, ctx->truth->data() + static_cast<size_t>(rel) * ctx->S, ctx->S) == 0);
    ++ctx->fires;
    ctx->recovered_seqs.push_back(seq);

    if (ctx->test_reentrancy) {
        FUZZ_CHECK(serval_stream_decoder_destroy(ctx->dec) == SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_stream_decoder_reset(ctx->dec, nullptr, nullptr, nullptr) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        const int prev_v = serval_stream_decoder_get_verify_wire_consistency(ctx->dec);
        FUZZ_CHECK(serval_stream_decoder_set_verify_wire_consistency(
                       ctx->dec, prev_v ? uint8_t{0u} : uint8_t{1u}) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_stream_decoder_get_verify_wire_consistency(ctx->dec) == prev_v);
        FUZZ_CHECK(serval_stream_decoder_add_source_packet(ctx->dec, seq, data, packet_bytes) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        uint64_t ps = 0u;
        FUZZ_CHECK(serval_stream_decoder_pop_recovered(ctx->dec, &ps, nullptr, 0u, nullptr) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_stream_decoder_has_source_packet(ctx->dec, seq) == 1);
    }
}

void fuzz_c_mode2(FuzzedDataProvider& fdp) noexcept {
    FUZZ_CHECK(serval_stream_encoder_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_decoder_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_encoder_packet_bytes(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_encoder_window_size(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_encoder_next_repair_seq(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_decoder_window_size(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_decoder_packet_bytes(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_decoder_recovered_count(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_decoder_active_equation_count(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_decoder_unresolved_erasure_count(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_decoder_get_verify_wire_consistency(nullptr) == 0);
    FUZZ_CHECK(serval_stream_decoder_set_verify_wire_consistency(nullptr, uint8_t{1u}) ==
               SERVAL_STATUS_INVALID_ARGUMENT);
    FUZZ_CHECK(serval_stream_decoder_copy_source_packet(nullptr, 0u, nullptr, 0u, nullptr) ==
               SERVAL_STATUS_INVALID_ARGUMENT);
    {
        alignas(16) uint8_t sentinel_slot[16]{};
        auto* e = reinterpret_cast<serval_stream_encoder_t*>(sentinel_slot);
        FUZZ_CHECK(serval_stream_encoder_create(nullptr, &e) == SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(e == nullptr);
        serval_stream_config_t bad{};
        serval_stream_config_default(&bad);
        bad.parity_field = 99u;
        e = reinterpret_cast<serval_stream_encoder_t*>(sentinel_slot);
        FUZZ_CHECK(serval_stream_encoder_create(&bad, &e) == SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(e == nullptr);
        auto* d = reinterpret_cast<serval_stream_decoder_t*>(sentinel_slot);
        FUZZ_CHECK(serval_stream_decoder_create(&bad, nullptr, nullptr, &d) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(d == nullptr);
    }

    serval_stream_config_t c_cfg{};
    serval_stream_config_default(&c_cfg);
    const uint8_t env_sel = fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u);
    c_cfg.parity_field = fdp.ConsumeBool() ? SERVAL_STREAM_PARITY_GF16 : SERVAL_STREAM_PARITY_GF32;
    if (env_sel == 0u) {
        // Expanded Mode 2 envelope: W = 1024 reaches Item 3 in-place IFFT4 leaves & g_max = 256!
        c_cfg.window_size = 1024u;
        c_cfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(1u, 17u);
    } else if (env_sel == 1u) {
        // #3.3 exact tiny-packet zero-cache boundary (W = 128, L = 64 -> S = 128 GF16 / 256 GF32)!
        c_cfg.window_size = 128u;
        c_cfg.packet_bytes = (c_cfg.parity_field == SERVAL_STREAM_PARITY_GF32) ? 256u : 128u;
    } else {
        c_cfg.window_size = fdp.ConsumeIntegralInRange<uint32_t>(16u, 128u);
        c_cfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(1u, 256u);
    }
    c_cfg.chunk_schedule =
        fdp.ConsumeBool() ? SERVAL_STREAM_CHUNK_FLAT256 : SERVAL_STREAM_CHUNK_DYADIC_RAMP;
    static constexpr uint32_t kChunks[] = {16u, 32u, 64u, 128u, 256u};
    c_cfg.max_chunk_size = fdp.PickValueInArray(kChunks);
    c_cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
    c_cfg.decoder_history_windows = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    c_cfg.decoder_max_active_repairs = 0u;
    const bool spawn_mt = ((fdp.ConsumeIntegral<uint8_t>() & 0x3Fu) == 0u);
    c_cfg.num_threads = spawn_mt ? 2u : 1u;

    const size_t S = c_cfg.packet_bytes;
    const size_t wire_bytes = serval_stream_repair_wire_bytes(S, c_cfg.parity_field);
    FUZZ_CHECK(wire_bytes > 0u);

    const bool use_shared_pool = fdp.ConsumeBool();
    PoolGuard shared_pool;
    uint32_t eff_threads = c_cfg.num_threads;
    if (use_shared_pool) {
        const uint32_t pt = spawn_mt ? 2u : 1u;
        FUZZ_CHECK(serval_thread_pool_create(pt, &shared_pool.ptr) == SERVAL_STATUS_OK);
        eff_threads = serval_thread_pool_num_threads(shared_pool.ptr);
    }

    StreamEncGuard c_enc;
    StreamDecGuard c_dec;
    constexpr size_t kMaxSrc = 64u;
    std::vector<uint8_t> truth(kMaxSrc * S);
    const uint64_t seq_base = fdp.ConsumeBool() ? 0ull : ((uint64_t{1u} << 32u) - 8ull);
    CStreamCbCtx cb_ctx{nullptr, seq_base, S, &truth, 0u, fdp.ConsumeBool(), 0u, {}};

    if (use_shared_pool) {
        FUZZ_CHECK(serval_stream_encoder_create_with_pool(&c_cfg, shared_pool.ptr, &c_enc.ptr) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_stream_decoder_create_with_pool(
                       &c_cfg, &c_stream_on_recover, &cb_ctx, shared_pool.ptr, &c_dec.ptr) ==
                   SERVAL_STATUS_OK);
        if (fdp.ConsumeBool()) {
            // Refcounted pool destroy-before-handle lifetime verification!
            shared_pool.release_early();
        }
    } else {
        FUZZ_CHECK(serval_stream_encoder_create(&c_cfg, &c_enc.ptr) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_stream_decoder_create(
                       &c_cfg, &c_stream_on_recover, &cb_ctx, &c_dec.ptr) == SERVAL_STATUS_OK);
    }
    cb_ctx.dec = c_dec.ptr;
    FUZZ_CHECK(serval_stream_encoder_window_size(c_enc.ptr) == c_cfg.window_size);
    FUZZ_CHECK(serval_stream_encoder_packet_bytes(c_enc.ptr) == S);
    FUZZ_CHECK(serval_stream_encoder_repair_wire_bytes(c_enc.ptr) == wire_bytes);
    FUZZ_CHECK(serval_stream_decoder_window_size(c_dec.ptr) == c_cfg.window_size);
    FUZZ_CHECK(serval_stream_decoder_packet_bytes(c_dec.ptr) == S);
    FUZZ_CHECK(serval_stream_decoder_repair_wire_bytes(c_dec.ptr) == wire_bytes);
    FUZZ_CHECK(serval_stream_encoder_num_threads(c_enc.ptr) == eff_threads);
    FUZZ_CHECK(serval_stream_decoder_num_threads(c_dec.ptr) == eff_threads);

    // Wave C-4.5 verify_wire_consistency: default MUST be 0 (trust transport); exercise full
    // 0 -> nonzero (normalizes to 1) -> 0 (disabling!) -> chosen verify_flag transitions!
    FUZZ_CHECK(serval_stream_decoder_get_verify_wire_consistency(c_dec.ptr) == 0);
    const uint8_t probe_nz = fdp.ConsumeIntegralInRange<uint8_t>(1u, 255u);
    FUZZ_CHECK(serval_stream_decoder_set_verify_wire_consistency(c_dec.ptr, probe_nz) ==
               SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_decoder_get_verify_wire_consistency(c_dec.ptr) == 1);
    FUZZ_CHECK(serval_stream_decoder_set_verify_wire_consistency(c_dec.ptr, uint8_t{0u}) ==
               SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_decoder_get_verify_wire_consistency(c_dec.ptr) == 0);
    const uint8_t raw_enable = fdp.ConsumeBool() ? uint8_t{0u}
                                                 : fdp.ConsumeIntegralInRange<uint8_t>(1u, 255u);
    const int want_verify = (raw_enable != 0u) ? 1 : 0;
    FUZZ_CHECK(serval_stream_decoder_set_verify_wire_consistency(c_dec.ptr, raw_enable) ==
               SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_decoder_get_verify_wire_consistency(c_dec.ptr) == want_verify);

    serval::StreamConfig cpp_cfg{};
    cpp_cfg.window_size = c_cfg.window_size;
    cpp_cfg.packet_bytes = c_cfg.packet_bytes;
    cpp_cfg.parity_field = (c_cfg.parity_field == SERVAL_STREAM_PARITY_GF32)
                               ? serval::StreamParityField::GF32
                               : serval::StreamParityField::GF16;
    cpp_cfg.chunk_schedule = (c_cfg.chunk_schedule == SERVAL_STREAM_CHUNK_DYADIC_RAMP)
                                 ? serval::StreamChunkSchedule::DyadicRamp
                                 : serval::StreamChunkSchedule::Flat256;
    cpp_cfg.max_chunk_size = c_cfg.max_chunk_size;
    cpp_cfg.key_seed = c_cfg.key_seed;
    cpp_cfg.decoder_history_windows = c_cfg.decoder_history_windows;
    cpp_cfg.decoder_max_active_repairs = c_cfg.decoder_max_active_repairs;

    serval::Workspace cpp_ws(serval::StreamEncoder::required_workspace_bytes(cpp_cfg));
    serval::Workspace cpp_scr(serval::StreamEncoder::required_scratch_bytes(cpp_cfg));
    serval::StreamEncoder cpp_enc;
    FUZZ_CHECK(cpp_enc.reset(cpp_cfg, cpp_ws) == serval::Status::Ok);

    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    const uint32_t steps = fdp.ConsumeIntegralInRange<uint32_t>(4u, 64u);
    uint64_t next_seq = seq_base;
    std::vector<uint8_t> pop_buf(S, 0u);

    // Mandatory 1-erasure recovery prefix so cb_ctx.fires >= 1 and re-entrancy guards execute reliably!
    {
        for (uint32_t i = 0u; i < 2u; ++i) {
            const size_t rel = cb_ctx.truth_count++;
            uint8_t* row = truth.data() + rel * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(rel) * 0x9E3779B97F4A7C15ull));
            const uint64_t seq = next_seq++;
            FUZZ_CHECK(serval_stream_encoder_add_source_packet(c_enc.ptr, seq, row, S) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(cpp_enc.add_source_packet(seq, serval::ConstByteSpan{row, S}) ==
                       serval::Status::Ok);
            if (i == 0u) {
                FUZZ_CHECK(serval_stream_decoder_add_source_packet(c_dec.ptr, seq, row, S) ==
                           SERVAL_STATUS_OK);
            }
        }
        std::vector<uint8_t> r0(wire_bytes, 0xAAu);
        std::vector<uint8_t> cpp_r0(wire_bytes, 0x55u);
        serval_stream_repair_header_t h0{};
        serval::RepairHeader cpp_h0{};
        FUZZ_CHECK(serval_stream_encoder_emit_repair(c_enc.ptr, r0.data(), r0.size(), &h0) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(cpp_enc.emit_repair(serval::ByteSpan{cpp_r0.data(), cpp_r0.size()}, cpp_h0, cpp_scr) ==
                   serval::Status::Ok);
        FUZZ_CHECK(std::memcmp(r0.data(), cpp_r0.data(), wire_bytes) == 0);
        FUZZ_CHECK(serval_stream_decoder_add_repair_packet(c_dec.ptr, &h0, r0.data(), r0.size()) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(cb_ctx.fires == 1u);
        FUZZ_CHECK(serval_stream_decoder_recovered_count(c_dec.ptr) == 1u);
    }

    uint64_t total_popped = 0u;
    std::vector<uint64_t> popped_seqs;
    popped_seqs.reserve(kMaxSrc);

    for (uint32_t step = 0u; step < steps && fdp.remaining_bytes() > 0u; ++step) {
        const uint8_t act = fdp.ConsumeIntegralInRange<uint8_t>(0u, 5u);
        if (act <= 2u && cb_ctx.truth_count < kMaxSrc) {
            const size_t rel = cb_ctx.truth_count++;
            uint8_t* row = truth.data() + rel * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(rel) * 0x9E3779B97F4A7C15ull));
            const uint64_t seq = next_seq++;
            FUZZ_CHECK(serval_stream_encoder_add_source_packet(c_enc.ptr, seq, row, S) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(cpp_enc.add_source_packet(seq, serval::ConstByteSpan{row, S}) ==
                       serval::Status::Ok);
            if (fdp.ConsumeBool()) {
                FUZZ_CHECK(serval_stream_decoder_add_source_packet(c_dec.ptr, seq, row, S) ==
                           SERVAL_STATUS_OK);
            }
        } else if (act == 3u && serval_stream_encoder_active_window_count(c_enc.ptr) > 0u) {
            std::vector<uint8_t> c_rep(wire_bytes, 0xAAu);
            std::vector<uint8_t> cpp_rep(wire_bytes, 0x55u);
            serval_stream_repair_header_t c_hdr{};
            serval::RepairHeader cpp_hdr{};
            FUZZ_CHECK(serval_stream_encoder_emit_repair(
                           c_enc.ptr, c_rep.data(), c_rep.size(), &c_hdr) == SERVAL_STATUS_OK);
            FUZZ_CHECK(cpp_enc.emit_repair(
                           serval::ByteSpan{cpp_rep.data(), cpp_rep.size()}, cpp_hdr, cpp_scr) ==
                       serval::Status::Ok);
            FUZZ_CHECK(c_hdr.win_start == cpp_hdr.win_start &&
                       c_hdr.win_end_exclusive == cpp_hdr.win_end_exclusive &&
                       c_hdr.repair_seq == cpp_hdr.repair_seq &&
                       c_hdr.repair_coord == cpp_hdr.repair_coord &&
                       c_hdr.flags == cpp_hdr.flags &&
                       c_hdr.reserved == cpp_hdr.reserved);
            FUZZ_CHECK(std::memcmp(c_rep.data(), cpp_rep.data(), wire_bytes) == 0);

            const serval_status_t rst = serval_stream_decoder_add_repair_packet(
                c_dec.ptr, &c_hdr, c_rep.data(), c_rep.size());
            FUZZ_CHECK(rst == SERVAL_STATUS_OK || rst == SERVAL_STATUS_CAPACITY_EXCEEDED);
        } else if (act == 4u && serval_stream_encoder_active_window_count(c_enc.ptr) > 0u) {
            const uint32_t bn = fdp.ConsumeIntegralInRange<uint32_t>(1u, 6u);
            std::vector<uint8_t> c_buf(static_cast<size_t>(bn) * wire_bytes, 0u);
            std::vector<serval_stream_repair_header_t> c_hdrs(bn);
            if (fdp.ConsumeBool()) {
                FUZZ_CHECK(serval_stream_encoder_emit_repair_batch_contiguous(
                               c_enc.ptr, bn, c_buf.data(), c_buf.size(), 0u, c_hdrs.data()) ==
                           SERVAL_STATUS_OK);
            } else {
                std::vector<uint8_t*> bptrs(bn);
                std::vector<size_t> bcaps(bn, wire_bytes);
                for (uint32_t i = 0u; i < bn; ++i) {
                    bptrs[i] = c_buf.data() + static_cast<size_t>(i) * wire_bytes;
                }
                FUZZ_CHECK(serval_stream_encoder_emit_repair_batch(
                               c_enc.ptr, bn, bptrs.data(), bcaps.data(), c_hdrs.data()) ==
                           SERVAL_STATUS_OK);
            }

            std::vector<uint8_t> cpp_buf(static_cast<size_t>(bn) * wire_bytes, 0u);
            std::vector<uint8_t*> cpp_ptrs(bn);
            std::vector<serval::RepairHeader> cpp_hdrs(bn);
            for (uint32_t i = 0u; i < bn; ++i) {
                cpp_ptrs[i] = cpp_buf.data() + static_cast<size_t>(i) * wire_bytes;
            }
            FUZZ_CHECK(cpp_enc.emit_repair_batch(bn, cpp_ptrs.data(), cpp_hdrs.data(), cpp_scr) ==
                       serval::Status::Ok);
            for (uint32_t i = 0u; i < bn; ++i) {
                FUZZ_CHECK(c_hdrs[i].win_start == cpp_hdrs[i].win_start &&
                           c_hdrs[i].win_end_exclusive == cpp_hdrs[i].win_end_exclusive &&
                           c_hdrs[i].repair_seq == cpp_hdrs[i].repair_seq &&
                           c_hdrs[i].repair_coord == cpp_hdrs[i].repair_coord &&
                           c_hdrs[i].flags == cpp_hdrs[i].flags &&
                           c_hdrs[i].reserved == cpp_hdrs[i].reserved);
            }
            FUZZ_CHECK(std::memcmp(c_buf.data(), cpp_buf.data(), c_buf.size()) == 0);

            serval_status_t bst = SERVAL_STATUS_OK;
            if (fdp.ConsumeBool()) {
                bst = serval_stream_decoder_add_repair_batch_contiguous(
                    c_dec.ptr, c_hdrs.data(), c_buf.data(), c_buf.size(), 0u, bn);
            } else {
                std::vector<const uint8_t*> cptrs(bn);
                for (uint32_t i = 0u; i < bn; ++i) {
                    cptrs[i] = c_buf.data() + static_cast<size_t>(i) * wire_bytes;
                }
                bst = serval_stream_decoder_add_repair_batch(
                    c_dec.ptr, c_hdrs.data(), cptrs.data(), nullptr, bn);
            }
            FUZZ_CHECK(bst == SERVAL_STATUS_OK || bst == SERVAL_STATUS_CAPACITY_EXCEEDED);
        } else {
            const uint64_t ws = serval_stream_encoder_window_start(c_enc.ptr);
            const uint64_t we = serval_stream_encoder_window_end_exclusive(c_enc.ptr);
            if (we > ws) {
                const uint64_t target = ws + fdp.ConsumeIntegralInRange<uint64_t>(0u, we - ws);
                FUZZ_CHECK(serval_stream_encoder_advance_window(c_enc.ptr, target) ==
                           SERVAL_STATUS_OK);
                FUZZ_CHECK(cpp_enc.advance_window(target) == serval::Status::Ok);
            }
            uint64_t pseq = 0u;
            size_t pw = 0u;
            while (serval_stream_decoder_pop_recovered(
                       c_dec.ptr, &pseq, pop_buf.data(), pop_buf.size(), &pw) == SERVAL_STATUS_OK) {
                FUZZ_CHECK(pw == S && pseq >= seq_base && (pseq - seq_base) < cb_ctx.truth_count);
                FUZZ_CHECK(std::memcmp(
                               pop_buf.data(),
                               truth.data() + static_cast<size_t>(pseq - seq_base) * S,
                               S) == 0);
                FUZZ_CHECK(std::find(popped_seqs.begin(), popped_seqs.end(), pseq) ==
                           popped_seqs.end());
                popped_seqs.push_back(pseq);
                ++total_popped;
            }
        }
    }

    uint64_t pseq = 0u;
    size_t pw = 0u;
    if (serval_stream_decoder_recovered_count(c_dec.ptr) > 0u) {
        if (S > 1u) {
            FUZZ_CHECK(serval_stream_decoder_pop_recovered(
                           c_dec.ptr, &pseq, pop_buf.data(), S - 1u, &pw) ==
                       SERVAL_STATUS_INVALID_SIZE);
        }
        if (S <= sizeof(pseq)) {
            FUZZ_CHECK(serval_stream_decoder_pop_recovered(
                           c_dec.ptr,
                           &pseq,
                           reinterpret_cast<uint8_t*>(&pseq),
                           sizeof(pseq),
                           &pw) == SERVAL_STATUS_INVALID_ARGUMENT);
        }
    }
    while (serval_stream_decoder_pop_recovered(
               c_dec.ptr, &pseq, pop_buf.data(), pop_buf.size(), &pw) == SERVAL_STATUS_OK) {
        FUZZ_CHECK(pw == S && pseq >= seq_base && (pseq - seq_base) < cb_ctx.truth_count);
        FUZZ_CHECK(std::memcmp(
                       pop_buf.data(),
                       truth.data() + static_cast<size_t>(pseq - seq_base) * S,
                       S) == 0);
        FUZZ_CHECK(std::find(popped_seqs.begin(), popped_seqs.end(), pseq) == popped_seqs.end());
        popped_seqs.push_back(pseq);
        ++total_popped;
    }
    FUZZ_CHECK(serval_stream_decoder_pop_recovered(c_dec.ptr, &pseq, pop_buf.data(), S, &pw) ==
               SERVAL_STATUS_NEED_MORE_PACKETS);
    FUZZ_CHECK(pw == 0u);
    FUZZ_CHECK(total_popped <= cb_ctx.fires);
    for (uint64_t rseq : cb_ctx.recovered_seqs) {
        const bool was_popped =
            (std::find(popped_seqs.begin(), popped_seqs.end(), rseq) != popped_seqs.end());
        if (!was_popped) {
            // Only an entry evicted from the retained history ring may be skipped on pop!
            FUZZ_CHECK(serval_stream_decoder_has_source_packet(c_dec.ptr, rseq) == 0);
        }
    }
    if (cb_ctx.truth_count <=
        static_cast<size_t>(c_cfg.window_size) * static_cast<size_t>(c_cfg.decoder_history_windows)) {
        FUZZ_CHECK(total_popped == cb_ctx.fires);
    }

    serval_stream_decoder_stats_t dstats{};
    FUZZ_CHECK(serval_stream_decoder_stats(c_dec.ptr, &dstats) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_encoder_next_repair_seq(c_enc.ptr) == cpp_enc.next_repair_seq());
    (void)serval_stream_decoder_active_equation_count(c_dec.ptr);
    (void)serval_stream_decoder_unresolved_erasure_count(c_dec.ptr);
    if (cb_ctx.truth_count > 0u) {
        const size_t check_i = cb_ctx.truth_count - 1u;
        const uint64_t cseq = seq_base + check_i;
        std::vector<uint8_t> copy_buf(S, 0x42u);
        if (serval_stream_decoder_has_source_packet(c_dec.ptr, cseq) == 1) {
            size_t cpw = 0u;
            FUZZ_CHECK(serval_stream_decoder_copy_source_packet(
                           c_dec.ptr, cseq, copy_buf.data(), copy_buf.size(), &cpw) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(cpw == S);
            FUZZ_CHECK(std::memcmp(copy_buf.data(), truth.data() + check_i * S, S) == 0);
            if (S > 1u) {
                cpw = 0x5555u;
                FUZZ_CHECK(serval_stream_decoder_copy_source_packet(
                               c_dec.ptr, cseq, copy_buf.data(), S - 1u, &cpw) ==
                           SERVAL_STATUS_INVALID_SIZE);
                FUZZ_CHECK(cpw == 0x5555u);  // Fail-closed: out_written untouched on INVALID_SIZE.
            }
            const uint64_t absent_seq = seq_base + static_cast<uint64_t>(kMaxSrc) + 1024ull;
            FUZZ_CHECK(serval_stream_decoder_copy_source_packet(
                           c_dec.ptr, absent_seq, copy_buf.data(), copy_buf.size(), &cpw) ==
                       SERVAL_STATUS_NEED_MORE_PACKETS);
            FUZZ_CHECK(cpw == 0u);
        }
    }

    // Clear the ground-truth callback BEFORE feeding adversarial corrupted repair/source data.
    FUZZ_CHECK(serval_stream_decoder_set_recover_callback(c_dec.ptr, nullptr, nullptr) ==
               SERVAL_STATUS_OK);

    // Verify verify_wire_consistency behavioral split (1A retained dup source + empty-window
    // always-on rejection) in BOTH 0 (trust-transport) and 1 (strict) modes!
    if (cb_ctx.truth_count > 0u) {
        const uint64_t check_seq = seq_base + (cb_ctx.truth_count - 1u);
        if (serval_stream_decoder_has_source_packet(c_dec.ptr, check_seq) == 1) {
            std::vector<uint8_t> flipped(S);
            std::memcpy(flipped.data(), truth.data() + (cb_ctx.truth_count - 1u) * S, S);
            flipped[0] ^= 0xFFu;
            const serval_status_t dup_st = serval_stream_decoder_add_source_packet(
                c_dec.ptr, check_seq, flipped.data(), S);
            FUZZ_CHECK(dup_st == (want_verify ? SERVAL_STATUS_INVALID_ARGUMENT : SERVAL_STATUS_OK));
            // Original retained payload MUST stay untouched regardless of mode!
            std::vector<uint8_t> chk_buf(S, 0u);
            size_t chk_w = 0u;
            FUZZ_CHECK(serval_stream_decoder_copy_source_packet(
                           c_dec.ptr, check_seq, chk_buf.data(), S, &chk_w) == SERVAL_STATUS_OK);
            FUZZ_CHECK(chk_w == S &&
                       std::memcmp(chk_buf.data(), truth.data() + (cb_ctx.truth_count - 1u) * S, S) == 0);
        }
    }
    // Always-on empty-window nonzero payload rejection (BOTH verify_wire_consistency 0 & 1!).
    {
        serval_stream_repair_header_t empty_h{};
        empty_h.win_start = seq_base;
        empty_h.win_end_exclusive = seq_base;
        empty_h.repair_coord = (c_cfg.parity_field == SERVAL_STREAM_PARITY_GF32) ? 0x800000u : 0x8000u;
        empty_h.flags = (c_cfg.parity_field == SERVAL_STREAM_PARITY_GF32) ? SERVAL_STREAM_REPAIR_FLAG_GF32 : 0u;
        std::vector<uint8_t> nz_rep(wire_bytes, 0u);
        nz_rep[0] = 1u;
        FUZZ_CHECK(serval_stream_decoder_add_repair_packet(
                       c_dec.ptr, &empty_h, nz_rep.data(), nz_rep.size()) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
    }

    serval_stream_repair_header_t bad_hdr{};
    bad_hdr.win_start = fdp.ConsumeIntegral<uint64_t>();
    bad_hdr.win_end_exclusive = fdp.ConsumeIntegral<uint64_t>();
    bad_hdr.repair_coord = fdp.ConsumeIntegral<uint32_t>();
    bad_hdr.flags = fdp.ConsumeIntegral<uint16_t>();
    bad_hdr.reserved = fdp.ConsumeIntegral<uint16_t>();
    std::vector<uint8_t> junk(wire_bytes, 0x33u);
    (void)serval_stream_decoder_add_repair_packet(c_dec.ptr, &bad_hdr, junk.data(), junk.size());

    // Verify transactional reset(NULL or &cfg_alt with changed packet_bytes to exercise
    // replacement-workspace reallocation) preserves attached shared pool's thread count AND
    // preserves verify_wire_consistency (both getter AND actual post-reset duplicate behavior)!
    serval_stream_config_t scfg_alt = c_cfg;
    scfg_alt.num_threads = 1u;
    scfg_alt.packet_bytes = (S == 1u) ? 17u : (S - 1u);
    const bool pass_scfg = fdp.ConsumeBool();
    const uint32_t exp_st = (use_shared_pool || !pass_scfg) ? eff_threads : 1u;
    const size_t post_s = pass_scfg ? scfg_alt.packet_bytes : S;
    FUZZ_CHECK(serval_stream_encoder_reset(c_enc.ptr, pass_scfg ? &scfg_alt : nullptr) ==
               SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_encoder_num_threads(c_enc.ptr) == exp_st);
    FUZZ_CHECK(serval_stream_encoder_packet_bytes(c_enc.ptr) == post_s);
    FUZZ_CHECK(serval_stream_decoder_reset(
                   c_dec.ptr, pass_scfg ? &scfg_alt : nullptr, nullptr, nullptr) ==
               SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_decoder_num_threads(c_dec.ptr) == exp_st);
    FUZZ_CHECK(serval_stream_decoder_packet_bytes(c_dec.ptr) == post_s);
    FUZZ_CHECK(serval_stream_decoder_get_verify_wire_consistency(c_dec.ptr) == want_verify);
    {
        std::vector<uint8_t> post_pkt(post_s, 0x3Cu);
        std::vector<uint8_t> post_flip = post_pkt;
        post_flip[0] ^= 0x01u;
        FUZZ_CHECK(serval_stream_decoder_add_source_packet(
                       c_dec.ptr, 0u, post_pkt.data(), post_pkt.size()) == SERVAL_STATUS_OK);
        const serval_status_t dup_post = serval_stream_decoder_add_source_packet(
            c_dec.ptr, 0u, post_flip.data(), post_flip.size());
        FUZZ_CHECK(dup_post == (want_verify ? SERVAL_STATUS_INVALID_ARGUMENT : SERVAL_STATUS_OK));
        std::vector<uint8_t> post_chk(post_s, 0u);
        size_t post_w = 0u;
        FUZZ_CHECK(serval_stream_decoder_copy_source_packet(
                       c_dec.ptr, 0u, post_chk.data(), post_chk.size(), &post_w) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(post_w == post_s &&
                   std::memcmp(post_chk.data(), post_pkt.data(), post_s) == 0);
    }
}

void maybe_apply_startup_isa_override() noexcept {
    const char* env = std::getenv("SERVAL_FUZZ_ISA");
    if (env == nullptr || env[0] == '\0') {
        serval_clear_forced_isa();
        FUZZ_CHECK(serval_has_forced_isa() == 0);
        return;
    }
    static constexpr serval_isa_t kIsas[] = {
        SERVAL_ISA_SCALAR,
        SERVAL_ISA_NEON,
        SERVAL_ISA_SSSE3,
        SERVAL_ISA_AVX128,
        SERVAL_ISA_AVX2,
        SERVAL_ISA_AVX2_GFNI,
        SERVAL_ISA_AVX512,
        SERVAL_ISA_AVX512_GFNI,
    };
    for (serval_isa_t isa : kIsas) {
        if (std::strcmp(env, serval_isa_name(isa)) == 0) {
            if (serval_set_forced_isa(isa) != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "fuzz_c_api: host does not support SERVAL_FUZZ_ISA=%s\n", env);
                std::abort();
            }
            return;
        }
    }
    std::fprintf(stderr, "fuzz_c_api: unknown SERVAL_FUZZ_ISA=%s\n", env);
    std::abort();
}

}  // namespace

extern "C" int LLVMFuzzerInitialize(int* /*argc*/, char*** /*argv*/) {
    maybe_apply_startup_isa_override();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size == 0u) {
        return 0;
    }
    FuzzedDataProvider fdp(data, size);
    const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 1u);
    if (mode == 0u) {
        fuzz_c_helpers_and_headers(fdp);
    } else {
        fuzz_c_mode2(fdp);
    }
    return 0;
}
