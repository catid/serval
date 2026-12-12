// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: C99 ABI (include/serval/serval_c.h) — ALL 200 serval_* symbols.
// Covers:
//   - Version/status/tier/ISA/random-index-mode introspection & pure Mode 1 / Mode 2 helper parity
//   - Mode 1 legacy 16 B, M1-Var compact (4..16 B), and M1-S4/M1-B6/M1-B8 session
//     C ABI header serdes vs C++20 1:1 parity + wrap/overlap/NULL checks
//   - Mode 2 legacy 32 B, M2-Var compact (8..14 B), M2-R relative (6/7 B),
//     StreamCompactFrame (5..14 B), F1 StreamShortFrame (2..14 B), and F2
//     StreamRelativeFrame (2/5/6/7 B) C ABI serdes vs C++20 1:1 parity + anti-aliasing
//   - Shared serval_thread_pool_t (create/destroy/num_threads), all 4 *_create_with_pool,
//     refcounted pool destroy-before-handle lifetime, and multi-thread CThreadPool (W4-b)
//   - Mode 1 FountainCachePolicy (Full/NoDfs/Minimal), sampled K >= 257 NoDfs 1C+, all 5
//     emit_*_const + 3 sizing helpers, stateless serval_fountain_decode_block[_contiguous]
//     + #3.1 reduced disjoint scratch sizing + 7A-P2-02 scratch-untouched overlap preflight
//   - Wave D Mode 1 C99 ABI (32 additive symbols): F3-Alt incremental_epoch_rebase (_ex create/
//     reset/workspace/getter), F2-A FountainRandomRepairIndex (Balanced/Fast/Compact, borrowed-
//     encoder lifetime, concurrent const emit), 7.4a verify_extra_packet (canonical-K invariance,
//     displaced surplus, single-bit corruption catch, error precedence), and 7.5a FountainDecodePlan
//     (multi-stripe decode_stripe[_contiguous], nullable surviving outputs, concurrent decode)
//   - Mode 2 serval_stream_decoder_{set,get}_verify_wire_consistency (false vs true, reset
//     persistence, callback reentrancy guard), sampled W=1024 Item 3 & #3.3 tiny zero-cache
//   - Hostile NULL/overlapping/wrapping/misaligned/undersized scratch, count == 0 /
//     packet_count == 0, invalid enums, re-entrancy guards, and zero-leak RAII guards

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

struct FountainEncGuard {
    serval_fountain_encoder_t* ptr = nullptr;
    ~FountainEncGuard() noexcept {
        FUZZ_CHECK(serval_fountain_encoder_destroy(ptr) == SERVAL_STATUS_OK);
    }
};

struct FountainDecGuard {
    serval_fountain_decoder_t* ptr = nullptr;
    ~FountainDecGuard() noexcept {
        FUZZ_CHECK(serval_fountain_decoder_destroy(ptr) == SERVAL_STATUS_OK);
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

struct RandomIndexGuard {
    serval_fountain_random_repair_index_t* ptr = nullptr;
    ~RandomIndexGuard() noexcept {
        FUZZ_CHECK(serval_fountain_random_repair_index_destroy(ptr) == SERVAL_STATUS_OK);
    }
};

struct DecodePlanGuard {
    serval_fountain_decode_plan_t* ptr = nullptr;
    ~DecodePlanGuard() noexcept {
        FUZZ_CHECK(serval_fountain_decode_plan_destroy(ptr) == SERVAL_STATUS_OK);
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
// 1. Introspection, Pure Helpers & ALL Mode 1 / Mode 2 C ABI Header Serdes
//    (Legacy, M1-Var, M1-S4/B6/B8, M2-Var, M2-R, StreamCompactFrame + Wraps)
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
    const uint32_t raw_regime = fdp.ConsumeIntegral<uint32_t>();
    FUZZ_CHECK(serval_status_string(raw_st) != nullptr);
    FUZZ_CHECK(serval_tier_name(raw_tier) != nullptr);
    FUZZ_CHECK(serval_isa_name(raw_isa) != nullptr);
    FUZZ_CHECK(serval_fountain_regime_name(raw_regime) != nullptr);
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

    // Pure Mode 1 helpers vs C++20 1:1 parity
    const uint32_t k = fdp.ConsumeIntegral<uint32_t>();
    const uint32_t pid = fdp.ConsumeIntegral<uint32_t>();
    const uint32_t ridx = fdp.ConsumeIntegral<uint32_t>();
    const size_t s = fdp.ConsumeIntegralInRange<size_t>(0u, 65536u);
    FUZZ_CHECK(serval_fountain_domain_size(k) == serval::FountainEncoder::domain_size(k));
    FUZZ_CHECK(serval_fountain_max_repair_count(k) == serval::FountainEncoder::max_repair_count(k));
    FUZZ_CHECK((serval_fountain_is_source_packet(k, pid) != 0) ==
               serval::FountainEncoder::is_source_packet(k, pid));
    FUZZ_CHECK((serval_fountain_is_valid_packet_id(k, pid) != 0) ==
               serval::FountainEncoder::is_valid_packet_id(k, pid));
    FUZZ_CHECK(serval_fountain_repair_packet_id(k, ridx) ==
               serval::FountainEncoder::repair_packet_id(k, ridx));
    FUZZ_CHECK(serval_fountain_repair_coord(k, ridx) ==
               serval::FountainEncoder::repair_coord(k, ridx));
    FUZZ_CHECK(serval_fountain_packet_id_to_coord(k, pid) ==
               serval::FountainEncoder::packet_id_to_coord64(k, pid));
    if (serval::FountainEncoder::is_valid_packet_id(k, pid)) {
        FUZZ_CHECK(serval_fountain_packet_tier(k, pid) ==
                   static_cast<serval_tier_t>(serval::FountainEncoder::packet_tier(k, pid)));
    } else {
        FUZZ_CHECK(serval_fountain_packet_tier(k, pid) == SERVAL_TIER_INVALID);
    }
    FUZZ_CHECK(serval_fountain_max_repair_wire_bytes(s) ==
               serval::FountainEncoder::max_repair_wire_bytes(s));
    FUZZ_CHECK(serval_fountain_packet_wire_bytes(s, k, pid) ==
               serval::FountainEncoder::packet_wire_bytes(s, k, pid));
    FUZZ_CHECK(serval_fountain_repair_wire_bytes_for_index(s, k, ridx) ==
               serval::FountainEncoder::repair_wire_bytes_for_index(s, k, ridx));

    // Mode 1 policy-aware & const scratch sizing helpers vs C++20
    const uint32_t pol_raw = fdp.ConsumeIntegralInRange<uint32_t>(0u, 4u);
    const uint32_t mt = fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
    const uint32_t small_k = fdp.ConsumeIntegralInRange<uint32_t>(0u, 512u);
    const size_t small_s = fdp.ConsumeIntegralInRange<size_t>(0u, 2048u);
    const size_t c_ws_pol = serval_fountain_encoder_workspace_bytes_with_policy(
        small_k, small_s, nullptr, pol_raw);
    const size_t c_scr_pol = serval_fountain_encoder_emit_scratch_bytes_with_policy(
        small_k, small_s, mt, pol_raw);
    if (pol_raw <= SERVAL_FOUNTAIN_CACHE_MINIMAL) {
        const auto cpp_pol = static_cast<serval::FountainCachePolicy>(pol_raw);
        FUZZ_CHECK(c_ws_pol == serval::FountainEncoder::required_workspace_bytes(small_k, small_s, cpp_pol));
        FUZZ_CHECK(c_scr_pol == serval::FountainEncoder::required_emit_scratch_bytes(small_k, small_s, mt, cpp_pol));
    } else {
        FUZZ_CHECK(c_ws_pol == 0u && c_scr_pol == 0u);
    }
    const size_t ce_sb = serval_fountain_encoder_const_emit_scratch_bytes(small_k, small_s, mt);
    const size_t cb_sb = serval_fountain_encoder_const_emit_batch_scratch_bytes(small_k, small_s, 0u, mt);
    const size_t cs_sb0 = serval_fountain_encoder_const_emit_set_scratch_bytes(small_k, small_s, 0u, mt);
    const size_t cs_sb4 = serval_fountain_encoder_const_emit_set_scratch_bytes(small_k, small_s, 4u, mt);
    const size_t db_sb = serval_fountain_decode_block_scratch_bytes(small_k, small_s, 0u, nullptr, mt);
    if (small_k >= 1u && small_s >= 1u) {
        FUZZ_CHECK(ce_sb >= 64u && cb_sb >= 64u && cs_sb0 == 0u && cs_sb4 >= 64u && db_sb >= 64u);
    } else {
        FUZZ_CHECK(ce_sb == 0u && cb_sb == 0u && cs_sb0 == 0u && cs_sb4 == 0u && db_sb == 0u);
    }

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

    // Mode 1 16 B Legacy + M1-Var Compact + M1-S4/B6/B8 Session Header Serdes vs C++20!
    {
        const uint8_t tag = fdp.ConsumeIntegral<uint8_t>();
        FUZZ_CHECK(serval_fountain_header_compact_size_from_tag(tag) ==
                   serval::FountainPacketHeader::compact_encoded_size_from_tag(tag));

        serval_fountain_packet_header_t ch{};
        ch.block_id = fdp.ConsumeIntegral<uint32_t>();
        ch.packet_id = fdp.ConsumeIntegral<uint32_t>();
        ch.k = fdp.ConsumeBool() ? fdp.ConsumeIntegralInRange<uint32_t>(1u, 1024u)
                                 : fdp.ConsumeIntegral<uint32_t>();
        ch.payload_bytes = fdp.ConsumeBool() ? fdp.ConsumeIntegralInRange<uint32_t>(1u, 65536u)
                                             : fdp.ConsumeIntegral<uint32_t>();
        serval::FountainPacketHeader cpph{};
        const bool legacy_valid = serval::FountainPacketHeader::make(
            ch.block_id, ch.packet_id, ch.k, static_cast<size_t>(ch.payload_bytes), cpph);
        serval::FountainPacketHeader cpph_raw{ch.block_id, ch.packet_id, ch.k, ch.payload_bytes};

        FUZZ_CHECK((serval_fountain_header_validate(&ch) != 0) == cpph_raw.validate());
        FUZZ_CHECK(serval_fountain_header_validate(nullptr) == 0);
        FUZZ_CHECK(serval_fountain_header_compact_size(&ch) == cpph_raw.compact_serialized_size());
        FUZZ_CHECK(serval_fountain_header_compact_size(nullptr) == 0u);

        // Legacy 16 B
        std::array<uint8_t, 20u> cbuf{};
        cbuf.fill(0xA5u);
        const serval_status_t cst = serval_fountain_header_serialize(&ch, cbuf.data(), cbuf.size());
        if (legacy_valid) {
            FUZZ_CHECK(cst == SERVAL_STATUS_OK);
            uint8_t cppbuf[16];
            cpph.serialize(cppbuf);
            FUZZ_CHECK(std::memcmp(cbuf.data(), cppbuf, 16u) == 0);
            serval_fountain_packet_header_t out_ch{};
            FUZZ_CHECK(serval_fountain_header_deserialize(cbuf.data(), cbuf.size(), &out_ch) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(out_ch.block_id == ch.block_id && out_ch.packet_id == ch.packet_id &&
                       out_ch.k == ch.k && out_ch.payload_bytes == ch.payload_bytes);
        } else {
            FUZZ_CHECK(cst == SERVAL_STATUS_INVALID_ARGUMENT);
        }

        // M1-Var compact serialize + deserialize (both non-NULL & NULL out_written/out_consumed)
        std::array<uint8_t, 20u> c_comp{};
        std::array<uint8_t, 20u> cpp_comp{};
        c_comp.fill(0xA5u);
        cpp_comp.fill(0xA5u);
        size_t cw = 0x5555u;
        size_t cppw = 0x5555u;
        const bool pass_w = fdp.ConsumeBool();
        const serval_status_t st_cc = serval_fountain_header_serialize_compact(
            &ch, c_comp.data(), c_comp.size(), pass_w ? &cw : nullptr);
        const serval::Status st_cppc = cpph_raw.serialize_compact(
            serval::ByteSpan{cpp_comp.data(), cpp_comp.size()}, cppw);
        FUZZ_CHECK(st_cc == static_cast<serval_status_t>(st_cppc));
        if (st_cc == SERVAL_STATUS_OK) {
            if (pass_w) {
                FUZZ_CHECK(cw == cppw);
            }
            FUZZ_CHECK(std::memcmp(c_comp.data(), cpp_comp.data(), cppw) == 0);
            serval_fountain_packet_header_t rt{};
            size_t cc = 0u;
            const bool pass_cc = fdp.ConsumeBool();
            FUZZ_CHECK(serval_fountain_header_deserialize_compact(
                           c_comp.data(), cppw, &rt, pass_cc ? &cc : nullptr) ==
                       SERVAL_STATUS_OK);
            if (pass_cc) {
                FUZZ_CHECK(cc == cppw);
            }
            FUZZ_CHECK(rt.block_id == ch.block_id && rt.packet_id == ch.packet_id &&
                       rt.k == ch.k && rt.payload_bytes == ch.payload_bytes);

            // Session profiles M1-S4 / M1-B6 / M1-B8 round-trips + C++20 wire parity
            std::array<uint8_t, 12u> sbuf{};
            std::array<uint8_t, 12u> cpp_sbuf{};
            FUZZ_CHECK(serval_fountain_header_serialize_session_id4(&ch, sbuf.data(), sbuf.size()) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(cpph_raw.serialize_session_id4(
                           serval::ByteSpan{cpp_sbuf.data(), cpp_sbuf.size()}) == serval::Status::Ok);
            FUZZ_CHECK(std::memcmp(sbuf.data(), cpp_sbuf.data(), 4u) == 0);
            serval_fountain_packet_header_t srt{};
            FUZZ_CHECK(serval_fountain_header_deserialize_session_id4(
                           sbuf.data(), 4u, ch.block_id, ch.k, ch.payload_bytes, &srt) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(srt.packet_id == ch.packet_id && srt.block_id == ch.block_id &&
                       srt.k == ch.k && srt.payload_bytes == ch.payload_bytes);

            const serval_status_t b16 =
                serval_fountain_header_serialize_session_blk16_id4(&ch, sbuf.data(), sbuf.size());
            if (ch.block_id <= 0xFFFFu) {
                FUZZ_CHECK(b16 == SERVAL_STATUS_OK);
                FUZZ_CHECK(cpph_raw.serialize_session_blk16_id4(
                               serval::ByteSpan{cpp_sbuf.data(), cpp_sbuf.size()}) ==
                           serval::Status::Ok);
                FUZZ_CHECK(std::memcmp(sbuf.data(), cpp_sbuf.data(), 6u) == 0);
                FUZZ_CHECK(serval_fountain_header_deserialize_session_blk16_id4(
                               sbuf.data(), 6u, ch.k, ch.payload_bytes, &srt) == SERVAL_STATUS_OK);
                FUZZ_CHECK(srt.block_id == ch.block_id && srt.packet_id == ch.packet_id &&
                           srt.k == ch.k && srt.payload_bytes == ch.payload_bytes);
            } else {
                FUZZ_CHECK(b16 == SERVAL_STATUS_INVALID_ARGUMENT);
            }

            FUZZ_CHECK(serval_fountain_header_serialize_session_blk32_id4(&ch, sbuf.data(), sbuf.size()) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(cpph_raw.serialize_session_blk32_id4(
                           serval::ByteSpan{cpp_sbuf.data(), cpp_sbuf.size()}) == serval::Status::Ok);
            FUZZ_CHECK(std::memcmp(sbuf.data(), cpp_sbuf.data(), 8u) == 0);
            FUZZ_CHECK(serval_fountain_header_deserialize_session_blk32_id4(
                           sbuf.data(), 8u, ch.k, ch.payload_bytes, &srt) == SERVAL_STATUS_OK);
            FUZZ_CHECK(srt.block_id == ch.block_id && srt.packet_id == ch.packet_id &&
                       srt.k == ch.k && srt.payload_bytes == ch.payload_bytes);
        } else {
            check_all_filled(c_comp.data(), c_comp.size(), 0xA5u);
        }

        // Null / short / overlap / pointer-wrap checks
        FUZZ_CHECK(serval_fountain_header_serialize(nullptr, cbuf.data(), 16u) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_header_serialize(&ch, cbuf.data(), 15u) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_fountain_header_serialize(
                       &ch, reinterpret_cast<uint8_t*>(&ch), sizeof(ch)) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_header_serialize_compact(
                       &ch, reinterpret_cast<uint8_t*>(&ch), sizeof(ch), nullptr) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        const auto wrap_u = std::numeric_limits<uintptr_t>::max() - uintptr_t{3u};
        auto* wrap_p = reinterpret_cast<uint8_t*>(wrap_u);
        FUZZ_CHECK(serval_fountain_header_serialize_compact(&ch, wrap_p, 16u, nullptr) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_fountain_header_deserialize_compact(wrap_p, 16u, &ch, nullptr) ==
                   SERVAL_STATUS_INVALID_SIZE);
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
// 2. Mode 1 C ABI End-to-End: Shared Pool + Refcount Destroy-Before-Handle +
//    FountainCachePolicy + All 5 emit_*_const + Stateless decode_block[_contiguous]
// ----------------------------------------------------------------------------
void fuzz_c_mode1(FuzzedDataProvider& fdp) noexcept {
    FUZZ_CHECK(serval_fountain_encoder_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_fountain_decoder_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_fountain_encoder_source_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_encoder_base_tier(nullptr) == SERVAL_TIER_INVALID);
    FUZZ_CHECK(serval_fountain_encoder_cache_policy(nullptr, nullptr) ==
               SERVAL_STATUS_INVALID_ARGUMENT);
    FUZZ_CHECK(serval_fountain_decoder_can_decode(nullptr) == 0);
    FUZZ_CHECK(serval_fountain_decoder_active_tier(nullptr) == SERVAL_TIER_INVALID);
    FUZZ_CHECK(serval_fountain_decoder_last_stats(nullptr, nullptr) ==
               SERVAL_STATUS_INVALID_ARGUMENT);

    {
        alignas(16) uint8_t sentinel_slot[16]{};
        serval_fountain_config_t bad_cfg{};
        serval_fountain_config_default(&bad_cfg);
        bad_cfg.num_threads = SERVAL_MAX_THREADS + 1u;
        auto* enc = reinterpret_cast<serval_fountain_encoder_t*>(sentinel_slot);
        FUZZ_CHECK(serval_fountain_encoder_create(4u, 64u, &bad_cfg, &enc) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(enc == nullptr);
        enc = reinterpret_cast<serval_fountain_encoder_t*>(sentinel_slot);
        FUZZ_CHECK(serval_fountain_encoder_create_with_policy(4u, 64u, nullptr, 99u, &enc) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(enc == nullptr);
        auto* dec = reinterpret_cast<serval_fountain_decoder_t*>(sentinel_slot);
        const serval_status_t d_st = serval_fountain_decoder_create(4u, 0u, nullptr, &dec);
        FUZZ_CHECK(d_st == SERVAL_STATUS_INVALID_SIZE || d_st == SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(dec == nullptr);
    }

    // #3.1 reduced disjoint stateless decode scratch sizing invariant + 7A-P2-02 read-only overlap
    // preflight leaving 0xA5-sentinel caller scratch untouched (K=1/S=1 and shuffled K=160 > 128)!
    {
        const size_t sc_1k =
            serval_fountain_decode_block_scratch_bytes(1024u, 1408u, 1024u, nullptr, 1u);
        const size_t sc_16k =
            serval_fountain_decode_block_scratch_bytes(16384u, 65536u, 16384u, nullptr, 1u);
        FUZZ_CHECK(sc_1k > 0u && sc_1k < size_t{8u} * 1024u * 1024u);
#if SIZE_MAX > UINT32_MAX
        FUZZ_CHECK(sc_16k > 0u && sc_16k < size_t{128u} * 1024u * 1024u);
#else
        FUZZ_CHECK(sc_16k == 0u);
#endif

        uint8_t b1 = 0x42u;
        uint32_t pid0 = 0u;
        const uint8_t* inp0 = &b1;
        uint8_t* outp0 = &b1;
        const size_t sc1 = serval_fountain_decode_block_scratch_bytes(1u, 1u, 1u, nullptr, 1u);
        std::vector<uint8_t> sc_raw(sc1 + 64u, 0xA5u);
        serval_fountain_decode_stats_t st_snap{};
        std::memset(&st_snap, 0x5Au, sizeof(st_snap));
        serval_fountain_decode_stats_t st_chk = st_snap;
        FUZZ_CHECK(serval_fountain_decode_block(
                       1u, 1u, nullptr, &pid0, &inp0, nullptr, 1u, &outp0, 1u, nullptr,
                       sc_raw.data(), sc1, &st_chk) == SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(b1 == 0x42u && std::memcmp(&st_chk, &st_snap, sizeof(st_snap)) == 0);
        check_all_filled(sc_raw.data(), sc_raw.size(), 0xA5u);

        if ((fdp.ConsumeIntegral<uint8_t>() & 0x07u) == 0u) {
            constexpr uint32_t kOvK = 160u;
            constexpr size_t kOvS = 17u;
            std::vector<uint8_t> ov_in(kOvK * kOvS, 0x33u);
            std::vector<uint8_t> ov_out(kOvK * kOvS, 0x77u);
            std::vector<uint32_t> ov_pids(kOvK);
            std::vector<const uint8_t*> ov_ip(kOvK);
            std::vector<uint8_t*> ov_op(kOvK);
            for (uint32_t i = 0u; i < kOvK; ++i) {
                const uint32_t perm = (i * 37u + 11u) % kOvK;
                ov_pids[i] = i;
                ov_ip[i] = ov_in.data() + static_cast<size_t>(perm) * kOvS;
                ov_op[i] = ov_out.data() + static_cast<size_t>(perm) * kOvS;
            }
            const size_t ov_sc_req =
                serval_fountain_decode_block_scratch_bytes(kOvK, kOvS, kOvK, nullptr, 1u);
            std::vector<uint8_t> ov_sc(ov_sc_req + 64u, 0xA5u);
            uint8_t* saved155 = ov_op[155];
            ov_op[155] = ov_op[3] + 5u;  // Cross-chunk (> 128) duplicate output overlap!
            FUZZ_CHECK(serval_fountain_decode_block(
                           kOvK, kOvS, nullptr, ov_pids.data(), ov_ip.data(), nullptr, kOvK,
                           ov_op.data(), kOvK, nullptr, ov_sc.data(), ov_sc_req, nullptr) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            check_all_filled(ov_sc.data(), ov_sc.size(), 0xA5u);
            ov_op[155] = saved155;
        }
    }

    // Expanded sampled Mode 1 envelope: 1/8 reach K in {257, 300, 513} (NoDfs 1C+ T >= 512)!
    const bool large_m1 = ((fdp.ConsumeIntegral<uint8_t>() & 0x07u) == 0u);
    static constexpr uint32_t kLargeM1Ks[] = {257u, 300u, 513u};
    const uint32_t K = large_m1 ? fdp.PickValueInArray(kLargeM1Ks)
                                : fdp.ConsumeIntegralInRange<uint32_t>(1u, 128u);
    const size_t S = large_m1 ? fdp.ConsumeIntegralInRange<size_t>(1u, 64u)
                              : fdp.ConsumeIntegralInRange<size_t>(1u, 512u);
    const size_t max_wire = serval_fountain_max_repair_wire_bytes(S);
    const uint32_t max_r = serval_fountain_max_repair_count(K);
    const serval_fountain_cache_policy_t pol =
        (large_m1 && fdp.ConsumeBool())
            ? SERVAL_FOUNTAIN_CACHE_NO_DFS
            : fdp.ConsumeIntegralInRange<serval_fountain_cache_policy_t>(
                  SERVAL_FOUNTAIN_CACHE_FULL, SERVAL_FOUNTAIN_CACHE_MINIMAL);

    serval_fountain_config_t cfg{};
    serval_fountain_config_default(&cfg);
    cfg.direct_cauchy_max_erasures =
        fdp.ConsumeBool() ? SERVAL_FOUNTAIN_AUTO_THRESHOLD : fdp.ConsumeIntegralInRange<uint32_t>(0u, 16u);
    cfg.residual_fastpath_max_erasures =
        fdp.ConsumeBool() ? SERVAL_FOUNTAIN_AUTO_THRESHOLD : fdp.ConsumeIntegralInRange<uint32_t>(0u, 16u);
    cfg.dense_block_min_packets = fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
    cfg.sparse_direct_max_count = fdp.ConsumeIntegralInRange<uint32_t>(0u, 16u);
    cfg.single_emit_cache_rows = fdp.ConsumeIntegralInRange<uint32_t>(0u, 32u);
    const bool spawn_mt = ((fdp.ConsumeIntegral<uint8_t>() & 0x3Fu) == 0u);
    // Vary cfg.num_threads independently from shared pool_t to verify pool precedence on reset(&cfg)!
    cfg.num_threads = spawn_mt ? (fdp.ConsumeBool() ? 1u : 2u) : 1u;

    // Exercise shared serval_thread_pool_t + *_create_with_pool + refcounted early destroy!
    const bool use_shared_pool = fdp.ConsumeBool();
    PoolGuard shared_pool;
    uint32_t effective_threads = cfg.num_threads;
    if (use_shared_pool) {
        const uint32_t pool_t = spawn_mt ? 2u : fdp.ConsumeIntegralInRange<uint32_t>(0u, 1u);
        FUZZ_CHECK(serval_thread_pool_create(pool_t, &shared_pool.ptr) == SERVAL_STATUS_OK);
        effective_threads = serval_thread_pool_num_threads(shared_pool.ptr);
        FUZZ_CHECK(effective_threads == ((pool_t <= 1u) ? 1u : pool_t));
    }

    FountainEncGuard c_enc;
    FountainDecGuard c_dec;
    if (use_shared_pool) {
        FUZZ_CHECK(serval_fountain_encoder_create_with_pool(
                       K, S, &cfg, pol, shared_pool.ptr, &c_enc.ptr) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_decoder_create_with_pool(
                       K, S, &cfg, shared_pool.ptr, &c_dec.ptr) == SERVAL_STATUS_OK);
        // Optional refcounted pool destroy-before-handle lifetime test!
        const bool destroy_pool_early = fdp.ConsumeBool();
        if (destroy_pool_early) {
            shared_pool.release_early();
        }
    } else if (fdp.ConsumeBool()) {
        FUZZ_CHECK(serval_fountain_encoder_create_with_policy(K, S, &cfg, pol, &c_enc.ptr) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_decoder_create(K, S, &cfg, &c_dec.ptr) == SERVAL_STATUS_OK);
    } else {
        FUZZ_CHECK(serval_fountain_encoder_create(K, S, &cfg, &c_enc.ptr) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_decoder_create(K, S, &cfg, &c_dec.ptr) == SERVAL_STATUS_OK);
    }

    FUZZ_CHECK(c_enc.ptr != nullptr && c_dec.ptr != nullptr);
    FUZZ_CHECK(serval_fountain_encoder_domain_size(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_source_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_domain_size(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_packet_bytes(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_received_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_received_source_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_received_repair_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_missing_source_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_reset(nullptr, K, S, nullptr) ==
               SERVAL_STATUS_INVALID_ARGUMENT);
    FUZZ_CHECK(serval_fountain_encoder_source_count(c_enc.ptr) == K);
    FUZZ_CHECK(serval_fountain_encoder_domain_size(c_enc.ptr) == serval_fountain_domain_size(K));
    FUZZ_CHECK(serval_fountain_encoder_packet_bytes(c_enc.ptr) == S);
    FUZZ_CHECK(serval_fountain_encoder_base_tier(c_enc.ptr) != SERVAL_TIER_INVALID);
    FUZZ_CHECK(serval_fountain_encoder_num_threads(c_enc.ptr) == effective_threads);
    FUZZ_CHECK(serval_fountain_decoder_source_count(c_dec.ptr) == K);
    FUZZ_CHECK(serval_fountain_decoder_domain_size(c_dec.ptr) == serval_fountain_domain_size(K));
    FUZZ_CHECK(serval_fountain_decoder_packet_bytes(c_dec.ptr) == S);
    FUZZ_CHECK(serval_fountain_decoder_active_tier(c_dec.ptr) ==
               serval_fountain_encoder_base_tier(c_enc.ptr));
    FUZZ_CHECK(serval_fountain_decoder_num_threads(c_dec.ptr) == effective_threads);

    // Transactional reset_with_policy (invalid policy must fail without mutating; valid must switch!).
    const serval_fountain_cache_policy_t pol2 =
        static_cast<serval_fountain_cache_policy_t>((pol + 1u) % 3u);
    serval_fountain_cache_policy_t got_before = 99u;
    FUZZ_CHECK(serval_fountain_encoder_cache_policy(c_enc.ptr, &got_before) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_fountain_encoder_reset_with_policy(c_enc.ptr, K, S, nullptr, 77u) ==
               SERVAL_STATUS_INVALID_ARGUMENT);
    serval_fountain_cache_policy_t got_after = 99u;
    FUZZ_CHECK(serval_fountain_encoder_cache_policy(c_enc.ptr, &got_after) == SERVAL_STATUS_OK);
    FUZZ_CHECK(got_after == got_before);
    if (fdp.ConsumeBool()) {
        FUZZ_CHECK(serval_fountain_encoder_reset_with_policy(c_enc.ptr, K, S, nullptr, pol2) ==
                   SERVAL_STATUS_OK);
        serval_fountain_cache_policy_t got_p = 99u;
        FUZZ_CHECK(serval_fountain_encoder_cache_policy(c_enc.ptr, &got_p) == SERVAL_STATUS_OK);
        FUZZ_CHECK(got_p == pol2);
        // Reset with cfg == NULL OR &cfg retains cache policy & attached shared pool thread count!
        serval_fountain_config_t cfg_alt = cfg;
        cfg_alt.num_threads = 1u;
        const bool pass_cfg_alt = fdp.ConsumeBool();
        FUZZ_CHECK(serval_fountain_encoder_reset(
                       c_enc.ptr, K, S, pass_cfg_alt ? &cfg_alt : nullptr) == SERVAL_STATUS_OK);
        const uint32_t exp_enc_t = (use_shared_pool || !pass_cfg_alt) ? effective_threads : 1u;
        FUZZ_CHECK(serval_fountain_encoder_num_threads(c_enc.ptr) == exp_enc_t);
        FUZZ_CHECK(serval_fountain_encoder_cache_policy(c_enc.ptr, &got_p) == SERVAL_STATUS_OK);
        FUZZ_CHECK(got_p == pol2);
    }

    // Prepare K source packets.
    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    const size_t stride = S + fdp.ConsumeIntegralInRange<size_t>(0u, 8u);
    std::vector<uint8_t> src_contig(static_cast<size_t>(K) * stride, 0xEEu);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* row = src_contig.data() + static_cast<size_t>(i) * stride;
        fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
        src_ptrs[i] = row;
    }

    const uint8_t enc_path = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
    if (enc_path == 0u) {
        for (uint32_t i = 0u; i < K; ++i) {
            FUZZ_CHECK(serval_fountain_encoder_add_source_packet(c_enc.ptr, i, src_ptrs[i], S) ==
                       SERVAL_STATUS_OK);
        }
        FUZZ_CHECK(serval_fountain_encoder_added_source_count(c_enc.ptr) == K);
        FUZZ_CHECK(serval_fountain_encoder_finalize_source(c_enc.ptr) == SERVAL_STATUS_OK);
    } else if (enc_path == 1u) {
        FUZZ_CHECK(serval_fountain_encoder_encode_block(c_enc.ptr, src_ptrs.data(), K) ==
                   SERVAL_STATUS_OK);
    } else {
        FUZZ_CHECK(serval_fountain_encoder_encode_block_contiguous(
                       c_enc.ptr, src_contig.data(), src_contig.size(), stride) == SERVAL_STATUS_OK);
    }
    FUZZ_CHECK(serval_fountain_encoder_finalized(c_enc.ptr) == 1);

    // Parallel C++20 encoder for exact wire identity verification!
    serval::FountainConfig cpp_cfg{};
    serval::Workspace cpp_ws(serval::FountainEncoder::required_workspace_bytes(K, S, cpp_cfg));
    serval::Workspace cpp_scr(serval::FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
    serval::FountainEncoder cpp_enc;
    FUZZ_CHECK(cpp_enc.reset(K, S, cpp_ws, cpp_cfg) == serval::Status::Ok);
    FUZZ_CHECK(cpp_enc.encode_block(src_ptrs.data()) == serval::Status::Ok);

    const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(0u, K);
    const uint32_t total_r = std::max<uint32_t>(e0, 1u);
    const uint32_t base_r = fdp.ConsumeIntegralInRange<uint32_t>(
        0u, (max_r > total_r) ? (max_r - total_r) : 0u);
    std::vector<uint32_t> r_idx(total_r);
    const bool contig_r = fdp.ConsumeBool();
    for (uint32_t i = 0u; i < total_r; ++i) {
        r_idx[i] = contig_r ? (base_r + i) : ((base_r + i * 7u) % max_r);
    }
    if (!contig_r) {
        std::sort(r_idx.begin(), r_idx.end());
        r_idx.erase(std::unique(r_idx.begin(), r_idx.end()), r_idx.end());
        uint32_t fill = 0u;
        while (r_idx.size() < total_r) {
            if (std::find(r_idx.begin(), r_idx.end(), fill) == r_idx.end()) {
                r_idx.push_back(fill);
            }
            ++fill;
        }
    }

    const size_t r_stride = max_wire + fdp.ConsumeIntegralInRange<size_t>(0u, 8u);
    std::vector<uint8_t> r_storage(static_cast<size_t>(total_r) * r_stride, 0xCCu);
    std::vector<uint8_t*> r_ptrs(total_r);
    std::vector<size_t> r_caps(total_r, max_wire);
    std::vector<size_t> r_written(total_r, 0u);
    for (uint32_t i = 0u; i < total_r; ++i) {
        r_ptrs[i] = r_storage.data() + static_cast<size_t>(i) * r_stride;
    }

    // Exercise ALL 10 emit APIs: 5 mutable + 5 Wave B-3D lock-free const (w/ misaligned scratch & NULL scratch)!
    const uint8_t emit_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 9u);
    const bool use_const_api = (emit_mode >= 5u);
    const uint8_t sub_emit = emit_mode % 5u;
    const serval_tier_t tier_before = serval_fountain_encoder_active_tier(c_enc.ptr);
    const uint64_t emitted_before = serval_fountain_encoder_emitted_repairs(c_enc.ptr);
    const uint32_t cpool_t =
        (shared_pool.ptr != nullptr) ? serval_thread_pool_num_threads(shared_pool.ptr) : 1u;

    if (!use_const_api) {
        if (sub_emit == 0u) {
            for (uint32_t i = 0u; i < total_r; ++i) {
                FUZZ_CHECK(serval_fountain_encoder_emit_repair(
                               c_enc.ptr, r_idx[i], r_ptrs[i], max_wire, &r_written[i]) ==
                           SERVAL_STATUS_OK);
            }
        } else if (sub_emit == 1u && contig_r) {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch(
                           c_enc.ptr, r_idx[0], total_r, r_ptrs.data(), r_caps.data(), r_written.data()) ==
                       SERVAL_STATUS_OK);
        } else if (sub_emit == 2u && contig_r) {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch_contiguous(
                           c_enc.ptr, r_idx[0], total_r, r_storage.data(), r_storage.size(), r_stride,
                           r_written.data()) == SERVAL_STATUS_OK);
        } else if (sub_emit == 3u) {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_set(
                           c_enc.ptr, r_idx.data(), total_r, r_ptrs.data(), r_caps.data(), r_written.data()) ==
                       SERVAL_STATUS_OK);
        } else {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_set_contiguous(
                           c_enc.ptr, r_idx.data(), total_r, r_storage.data(), r_storage.size(), r_stride,
                           r_written.data()) == SERVAL_STATUS_OK);
        }
    } else {
        // Wave B-3D lock-free const emit_*_const with either misaligned caller scratch OR NULL scratch!
        const bool pass_scratch = fdp.ConsumeBool();
        const size_t align_skew = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        size_t req_sb = 0u;
        if (sub_emit == 0u) {
            req_sb = serval_fountain_encoder_const_emit_scratch_bytes(K, S, 1u);
        } else if ((sub_emit == 1u || sub_emit == 2u) && contig_r) {
            req_sb = serval_fountain_encoder_const_emit_batch_scratch_bytes(K, S, total_r, cpool_t);
        } else {
            req_sb = serval_fountain_encoder_const_emit_set_scratch_bytes(K, S, total_r, cpool_t);
        }
        FUZZ_CHECK(req_sb >= 64u);
        std::vector<uint8_t> scr_backing;
        void* scr_ptr = nullptr;
        size_t scr_sz = 0u;
        if (pass_scratch) {
            scr_backing.assign(req_sb + align_skew, 0xCCu);
            scr_ptr = scr_backing.data() + align_skew;
            scr_sz = req_sb;
        }

        // Hostile const-emit checks: scratch == NULL && scratch_bytes != 0 -> INVALID_ARGUMENT;
        // count == 0 -> OK; undersized scratch -> WORKSPACE_TOO_SMALL (when K > 1).
        FUZZ_CHECK(serval_fountain_encoder_emit_repair_const(
                       c_enc.ptr, r_idx[0], r_ptrs[0], max_wire, nullptr, nullptr, 64u) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch_const(
                       c_enc.ptr, 0u, 0u, nullptr, nullptr, nullptr, shared_pool.ptr, nullptr, 0u) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_emit_repair_set_const(
                       c_enc.ptr, nullptr, 0u, nullptr, nullptr, nullptr, shared_pool.ptr, nullptr, 0u) ==
                   SERVAL_STATUS_OK);
        if (K > 1u) {
            uint8_t tiny_scr[32]{};
            std::vector<uint8_t> sent(max_wire, 0x77u);
            size_t sent_w = 0x1234u;
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_const(
                           c_enc.ptr, r_idx[0], sent.data(), sent.size(), &sent_w, tiny_scr, sizeof(tiny_scr)) ==
                       SERVAL_STATUS_WORKSPACE_TOO_SMALL);
            check_all_filled(sent.data(), sent.size(), 0x77u);
            FUZZ_CHECK(sent_w == 0x1234u);
        }
        // Overlap check: scratch overlapping output buffer -> INVALID_ARGUMENT!
        FUZZ_CHECK(serval_fountain_encoder_emit_repair_const(
                       c_enc.ptr, r_idx[0], r_ptrs[0], max_wire, nullptr, r_ptrs[0], max_wire) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        // 7A-P2-02: Read-only output-output overlap preflight on const batch/set MUST leave
        // 0xA5-sentinel caller scratch untouched (sized specifically for batch/set total_r)!
        if (total_r >= 2u) {
            std::vector<uint8_t*> ov_ptrs = r_ptrs;
            ov_ptrs[1] = ov_ptrs[0];
            const bool use_batch_ov = ((sub_emit == 1u || sub_emit == 2u) && contig_r);
            const size_t ov_req = use_batch_ov
                                      ? serval_fountain_encoder_const_emit_batch_scratch_bytes(
                                            K, S, total_r, cpool_t)
                                      : serval_fountain_encoder_const_emit_set_scratch_bytes(
                                            K, S, total_r, cpool_t);
            FUZZ_CHECK(ov_req >= 64u);
            std::vector<uint8_t> ov_sc(ov_req + 64u, 0xA5u);
            if (use_batch_ov) {
                FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch_const(
                               c_enc.ptr, r_idx[0], total_r, ov_ptrs.data(), nullptr, nullptr,
                               shared_pool.ptr, ov_sc.data(), ov_req) ==
                           SERVAL_STATUS_INVALID_ARGUMENT);
            } else {
                FUZZ_CHECK(serval_fountain_encoder_emit_repair_set_const(
                               c_enc.ptr, r_idx.data(), total_r, ov_ptrs.data(), nullptr, nullptr,
                               shared_pool.ptr, ov_sc.data(), ov_req) ==
                           SERVAL_STATUS_INVALID_ARGUMENT);
            }
            check_all_filled(ov_sc.data(), ov_sc.size(), 0xA5u);
        }

        if (sub_emit == 0u) {
            for (uint32_t i = 0u; i < total_r; ++i) {
                FUZZ_CHECK(serval_fountain_encoder_emit_repair_const(
                               c_enc.ptr, r_idx[i], r_ptrs[i], max_wire, &r_written[i],
                               scr_ptr, scr_sz) == SERVAL_STATUS_OK);
            }
        } else if (sub_emit == 1u && contig_r) {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch_const(
                           c_enc.ptr, r_idx[0], total_r, r_ptrs.data(), r_caps.data(),
                           r_written.data(), shared_pool.ptr, scr_ptr, scr_sz) == SERVAL_STATUS_OK);
        } else if (sub_emit == 2u && contig_r) {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch_contiguous_const(
                           c_enc.ptr, r_idx[0], total_r, r_storage.data(), r_storage.size(), r_stride,
                           r_written.data(), shared_pool.ptr, scr_ptr, scr_sz) == SERVAL_STATUS_OK);
        } else if (sub_emit == 3u) {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_set_const(
                           c_enc.ptr, r_idx.data(), total_r, r_ptrs.data(), r_caps.data(),
                           r_written.data(), shared_pool.ptr, scr_ptr, scr_sz) == SERVAL_STATUS_OK);
        } else {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_set_contiguous_const(
                           c_enc.ptr, r_idx.data(), total_r, r_storage.data(), r_storage.size(), r_stride,
                           r_written.data(), shared_pool.ptr, scr_ptr, scr_sz) == SERVAL_STATUS_OK);
        }

        // Const emission MUST NEVER mutate active_tier or emitted_repairs!
        FUZZ_CHECK(serval_fountain_encoder_active_tier(c_enc.ptr) == tier_before);
        FUZZ_CHECK(serval_fountain_encoder_emitted_repairs(c_enc.ptr) == emitted_before);
    }

    // P1-3: Validate EVERY API-reported r_written[i] against expected wire bytes & <= max_wire
    // BEFORE constructing rx_lens or memcpy'ing into rx_contig (zero OOB reads/writes!).
    for (uint32_t i = 0u; i < total_r; ++i) {
        const size_t exp_w = serval_fountain_repair_wire_bytes_for_index(S, K, r_idx[i]);
        FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire);
        FUZZ_CHECK(r_written[i] == exp_w);
    }

    // Verify C ABI <-> C++20 wire identity on sampled repairs!
    {
        const uint32_t check_n = std::min<uint32_t>(total_r, 4u);
        std::vector<uint8_t> cpp_rep(max_wire, 0u);
        for (uint32_t i = 0u; i < check_n; ++i) {
            size_t cpp_w = 0u;
            FUZZ_CHECK(std::as_const(cpp_enc).emit_repair(
                           r_idx[i], serval::ByteSpan{cpp_rep.data(), cpp_rep.size()}, cpp_scr, &cpp_w) ==
                       serval::Status::Ok);
            FUZZ_CHECK(r_written[i] == cpp_w);
            FUZZ_CHECK(std::memcmp(r_ptrs[i], cpp_rep.data(), cpp_w) == 0);
        }
    }

    // Assemble K received packets (surviving sources + e0 repairs).
    std::vector<uint32_t> rx_ids;
    std::vector<const uint8_t*> rx_ptrs;
    std::vector<size_t> rx_lens;
    rx_ids.reserve(K);
    rx_ptrs.reserve(K);
    rx_lens.reserve(K);
    for (uint32_t i = e0; i < K; ++i) {
        rx_ids.push_back(i);
        rx_ptrs.push_back(src_ptrs[i]);
        rx_lens.push_back(S);
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        rx_ids.push_back(serval_fountain_repair_packet_id(K, r_idx[i]));
        rx_ptrs.push_back(r_ptrs[i]);
        rx_lens.push_back(r_written[i]);
    }

    const size_t out_stride = S + fdp.ConsumeIntegralInRange<size_t>(0u, 8u);
    std::vector<uint8_t> out_contig(static_cast<size_t>(K) * out_stride, 0x5Au);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_contig.data() + static_cast<size_t>(i) * out_stride;
    }

    // Exercise ALL 6 decode APIs: 4 stateful + 2 Wave B-3D stateless serval_fountain_decode_block[_contiguous]!
    const uint8_t dec_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 5u);
    serval_fountain_decode_stats_t st{};
    st.k = 0xDEADBEEFu;

    if (dec_mode <= 1u) {
        for (size_t i = 0u; i < rx_ids.size(); ++i) {
            FUZZ_CHECK(serval_fountain_decoder_add_packet(
                           c_dec.ptr, rx_ids[i], rx_ptrs[i], rx_lens[i]) == SERVAL_STATUS_OK);
        }
        FUZZ_CHECK(serval_fountain_decoder_can_decode(c_dec.ptr) == 1);
        FUZZ_CHECK(serval_fountain_decoder_received_count(c_dec.ptr) == K);
        FUZZ_CHECK(serval_fountain_decoder_received_source_count(c_dec.ptr) == K - e0);
        FUZZ_CHECK(serval_fountain_decoder_received_repair_count(c_dec.ptr) == e0);
        FUZZ_CHECK(serval_fountain_decoder_missing_source_count(c_dec.ptr) == e0);
        if (dec_mode == 0u) {
            FUZZ_CHECK(serval_fountain_decoder_decode(c_dec.ptr, out_ptrs.data(), K) ==
                       SERVAL_STATUS_OK);
        } else {
            FUZZ_CHECK(serval_fountain_decoder_decode_contiguous(
                           c_dec.ptr, out_contig.data(), out_contig.size(), out_stride) ==
                       SERVAL_STATUS_OK);
        }
        FUZZ_CHECK(serval_fountain_decoder_last_stats(c_dec.ptr, &st) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_decoder_last_regime(c_dec.ptr) == st.regime);
    } else if (dec_mode == 2u) {
        FUZZ_CHECK(serval_fountain_decoder_decode_block(
                       c_dec.ptr,
                       rx_ids.data(),
                       rx_ptrs.data(),
                       fdp.ConsumeBool() ? rx_lens.data() : nullptr,
                       static_cast<uint32_t>(rx_ids.size()),
                       out_ptrs.data(),
                       K) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_decoder_last_stats(c_dec.ptr, &st) == SERVAL_STATUS_OK);
    } else if (dec_mode == 3u) {
        std::vector<uint8_t> rx_contig(static_cast<size_t>(K) * max_wire, 0u);
        for (size_t i = 0u; i < K; ++i) {
            std::memcpy(rx_contig.data() + i * max_wire, rx_ptrs[i], rx_lens[i]);
        }
        FUZZ_CHECK(serval_fountain_decoder_decode_block_contiguous(
                       c_dec.ptr,
                       rx_ids.data(),
                       rx_contig.data(),
                       rx_contig.size(),
                       max_wire,
                       rx_lens.data(),
                       K,
                       out_contig.data(),
                       out_contig.size(),
                       out_stride) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_decoder_last_stats(c_dec.ptr, &st) == SERVAL_STATUS_OK);
    } else {
        // Wave B-3D stateless serval_fountain_decode_block[_contiguous]!
        const size_t db_req =
            serval_fountain_decode_block_scratch_bytes(K, S, K, &cfg, cpool_t);
        FUZZ_CHECK(db_req >= 64u);
        const bool pass_scratch = fdp.ConsumeBool();
        const size_t skew = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        std::vector<uint8_t> db_scr_backing;
        void* db_scr = nullptr;
        size_t db_scr_sz = 0u;
        if (pass_scratch) {
            db_scr_backing.assign(db_req + skew, 0xCCu);
            db_scr = db_scr_backing.data() + skew;
            db_scr_sz = db_req;
        }

        // Hostile stateless decode checks: packet_count == 0 -> NEED_MORE_PACKETS;
        // scratch == NULL && scratch_bytes != 0 -> INVALID_ARGUMENT;
        // scratch overlapping out_stats -> INVALID_ARGUMENT (out_stats untouched!).
        FUZZ_CHECK(serval_fountain_decode_block(
                       K, S, &cfg, nullptr, nullptr, nullptr, 0u, out_ptrs.data(), K,
                       shared_pool.ptr, nullptr, 0u, &st) == SERVAL_STATUS_NEED_MORE_PACKETS);
        FUZZ_CHECK(st.k == 0xDEADBEEFu);
        FUZZ_CHECK(serval_fountain_decode_block(
                       K, S, &cfg, rx_ids.data(), rx_ptrs.data(), rx_lens.data(), K,
                       out_ptrs.data(), K, shared_pool.ptr, nullptr, 64u, &st) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(st.k == 0xDEADBEEFu);
        FUZZ_CHECK(serval_fountain_decode_block(
                       K, S, &cfg, rx_ids.data(), rx_ptrs.data(), rx_lens.data(), K,
                       out_ptrs.data(), K, shared_pool.ptr, &st, sizeof(st), &st) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(st.k == 0xDEADBEEFu);
        // Exact req - 1 scratch boundary check (including K == 1!) at misaligned residue ->
        // WORKSPACE_TOO_SMALL leaving st, caller scratch, and out_contig completely untouched!
        if (db_req > 1u) {
            std::vector<uint8_t> short_b(db_req + 16u, 0xA5u);
            const serval_status_t short_st = serval_fountain_decode_block(
                K, S, &cfg, rx_ids.data(), rx_ptrs.data(), rx_lens.data(), K,
                out_ptrs.data(), K, shared_pool.ptr, short_b.data() + 1u, db_req - 1u, &st);
            FUZZ_CHECK(short_st == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
            FUZZ_CHECK(st.k == 0xDEADBEEFu);
            check_all_filled(short_b.data(), short_b.size(), 0xA5u);
            check_all_filled(out_contig.data(), out_contig.size(), 0x5Au);
        }

        if (dec_mode == 4u) {
            FUZZ_CHECK(serval_fountain_decode_block(
                           K, S, &cfg, rx_ids.data(), rx_ptrs.data(),
                           fdp.ConsumeBool() ? rx_lens.data() : nullptr,
                           K, out_ptrs.data(), K, shared_pool.ptr, db_scr, db_scr_sz, &st) ==
                       SERVAL_STATUS_OK);
        } else {
            std::vector<uint8_t> rx_contig(static_cast<size_t>(K) * max_wire, 0u);
            for (size_t i = 0u; i < K; ++i) {
                std::memcpy(rx_contig.data() + i * max_wire, rx_ptrs[i], rx_lens[i]);
            }
            FUZZ_CHECK(serval_fountain_decode_block_contiguous(
                           K, S, &cfg, rx_ids.data(), rx_contig.data(), rx_contig.size(),
                           max_wire, rx_lens.data(), K, out_contig.data(), out_contig.size(),
                           out_stride, shared_pool.ptr, db_scr, db_scr_sz, &st) ==
                       SERVAL_STATUS_OK);
        }
    }

    for (uint32_t i = 0u; i < K; ++i) {
        FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
    }
    FUZZ_CHECK(st.k == K && st.lost_source_count == e0 && st.reserved == 0u);

    // Adversarial: out_count mismatch, short cap check, & transactional decoder reset (retains pool!)
    FUZZ_CHECK(serval_fountain_decoder_decode(c_dec.ptr, out_ptrs.data(), K + 1u) ==
               SERVAL_STATUS_INVALID_SIZE);
    FUZZ_CHECK(serval_fountain_encoder_emit_repair(c_enc.ptr, 0u, r_ptrs[0], 0u, nullptr) ==
               SERVAL_STATUS_INVALID_SIZE);
    FUZZ_CHECK(serval_fountain_decoder_reset(c_dec.ptr, K, S, nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_fountain_decoder_num_threads(c_dec.ptr) == effective_threads);
    FUZZ_CHECK(serval_fountain_decoder_received_count(c_dec.ptr) == 0u);
    FUZZ_CHECK(serval_fountain_decoder_missing_source_count(c_dec.ptr) == K);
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

// ----------------------------------------------------------------------------
// 4. Wave D Mode 1 C99 ABI: F3-Alt (_ex), F2-A (RandomRepairIndex),
//    7.4a (verify_extra_packet), and 7.5a (FountainDecodePlan) — 32 Symbols
// ----------------------------------------------------------------------------
void fuzz_c_wave_d(FuzzedDataProvider& fdp) noexcept {
    const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);

    // Introspection & NULL-safety checks on every Wave-D call (fast O(1))
    FUZZ_CHECK(serval_random_repair_index_mode_name(SERVAL_RANDOM_REPAIR_INDEX_BALANCED) != nullptr);
    FUZZ_CHECK(serval_random_repair_index_mode_name(SERVAL_RANDOM_REPAIR_INDEX_FAST) != nullptr);
    FUZZ_CHECK(serval_random_repair_index_mode_name(SERVAL_RANDOM_REPAIR_INDEX_COMPACT) != nullptr);
    FUZZ_CHECK(serval_random_repair_index_mode_name(99u) != nullptr);
    FUZZ_CHECK(std::strcmp(serval_random_repair_index_mode_name(SERVAL_RANDOM_REPAIR_INDEX_BALANCED),
                           serval_random_repair_index_mode_name(SERVAL_RANDOM_REPAIR_INDEX_FAST)) != 0);
    FUZZ_CHECK(serval_fountain_encoder_incremental_epoch_rebase(nullptr) == 0);
    FUZZ_CHECK(serval_fountain_random_repair_index_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_fountain_random_repair_index_source_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_random_repair_index_domain_size(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_random_repair_index_packet_bytes(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_fountain_decode_plan_source_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_domain_size(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_input_packet_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_lost_source_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_dense_block_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_sparse_repair_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_active_tier(nullptr) == SERVAL_TIER_INVALID);
    FUZZ_CHECK(serval_fountain_decode_plan_plan_stripe_scratch_bytes(nullptr, 64u, 1u) == 0u);

    serval_fountain_config_t cfg{};
    serval_fountain_config_default(&cfg);
    cfg.direct_cauchy_max_erasures =
        fdp.ConsumeBool() ? SERVAL_FOUNTAIN_AUTO_THRESHOLD : fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
    cfg.residual_fastpath_max_erasures =
        fdp.ConsumeBool() ? SERVAL_FOUNTAIN_AUTO_THRESHOLD : fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
    cfg.dense_block_min_packets = fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
    cfg.sparse_direct_max_count = fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
    cfg.single_emit_cache_rows = fdp.ConsumeIntegralInRange<uint32_t>(0u, 32u);
    const bool use_mt = ((fdp.ConsumeIntegral<uint8_t>() & 0x1Fu) == 0u);
    cfg.num_threads = 1u;

    PoolGuard shared_pool;
    uint32_t pool_t = 1u;
    if (fdp.ConsumeBool()) {
        pool_t = use_mt ? 2u : 1u;
        FUZZ_CHECK(serval_thread_pool_create(pool_t, &shared_pool.ptr) == SERVAL_STATUS_OK);
    }

    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();

    if (sub == 0u) {
        // --- 4A: F3-Alt (incremental_epoch_rebase _ex create/reset/workspace/getter + multi-epoch) ---
        static constexpr uint32_t kKs[] = {1u, 16u, 64u, 257u, 513u};
        const uint32_t K = fdp.PickValueInArray(kKs);
        const size_t S = (K >= 257u) ? fdp.ConsumeIntegralInRange<size_t>(1u, 33u)
                                     : fdp.ConsumeIntegralInRange<size_t>(1u, 65u);
        const uint32_t T = serval_fountain_domain_size(K);
        const size_t max_wire = serval_fountain_max_repair_wire_bytes(S);
        const serval_fountain_cache_policy_t pol =
            fdp.ConsumeIntegralInRange<serval_fountain_cache_policy_t>(
                SERVAL_FOUNTAIN_CACHE_FULL, SERVAL_FOUNTAIN_CACHE_MINIMAL);
        const int inc_flag = fdp.ConsumeBool() ? 1 : 0;

        // Sizing invariants & strict 0/1 bool validation
        const size_t ws_leg = serval_fountain_encoder_workspace_bytes_with_policy(K, S, &cfg, pol);
        const size_t ws_off = serval_fountain_encoder_workspace_bytes_ex(K, S, &cfg, pol, 0);
        const size_t ws_on = serval_fountain_encoder_workspace_bytes_ex(K, S, &cfg, pol, 1);
        FUZZ_CHECK(ws_leg > 0u && ws_off == ws_leg && ws_on >= ws_off);
        if (pol == SERVAL_FOUNTAIN_CACHE_MINIMAL) {
            FUZZ_CHECK(ws_on == ws_off);
        }
        FUZZ_CHECK(serval_fountain_encoder_workspace_bytes_ex(K, S, &cfg, pol, 2) == 0u);
        FUZZ_CHECK(serval_fountain_encoder_workspace_bytes_ex(K, S, &cfg, pol, -1) == 0u);
        FUZZ_CHECK(serval_fountain_encoder_workspace_bytes_ex(0u, S, &cfg, pol, 1) == 0u);
        FUZZ_CHECK(serval_fountain_encoder_workspace_bytes_ex(K, 0u, &cfg, pol, 1) == 0u);
        FUZZ_CHECK(serval_fountain_encoder_workspace_bytes_ex(K, S, &cfg, 99u, 1) == 0u);

        // Hostile create_ex checks: invalid bool, NULL out_enc, cfg/out_enc overlap
        {
            alignas(16) uint8_t sent[16]{};
            auto* e = reinterpret_cast<serval_fountain_encoder_t*>(sent);
            FUZZ_CHECK(serval_fountain_encoder_create_ex(K, S, &cfg, pol, 2, shared_pool.ptr, &e) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(e == nullptr);
            e = reinterpret_cast<serval_fountain_encoder_t*>(sent);
            FUZZ_CHECK(serval_fountain_encoder_create_ex(K, S, &cfg, pol, -1, nullptr, &e) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(e == nullptr);
            FUZZ_CHECK(serval_fountain_encoder_create_ex(K, S, &cfg, pol, 1, nullptr, nullptr) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            alignas(16) union {
                serval_fountain_config_t c;
                serval_fountain_encoder_t* p;
            } ov{};
            serval_fountain_config_default(&ov.c);
            uint8_t saved[sizeof(ov.c)]{};
            std::memcpy(saved, &ov.c, sizeof(saved));
            FUZZ_CHECK(serval_fountain_encoder_create_ex(K, S, &ov.c, pol, 1, nullptr, &ov.p) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(std::memcmp(saved, &ov.c, sizeof(saved)) == 0);
        }

        FountainEncGuard enc;
        FUZZ_CHECK(serval_fountain_encoder_create_ex(
                       K, S, &cfg, pol, inc_flag, shared_pool.ptr, &enc.ptr) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_incremental_epoch_rebase(enc.ptr) == inc_flag);
        serval_fountain_cache_policy_t got_pol = 99u;
        FUZZ_CHECK(serval_fountain_encoder_cache_policy(enc.ptr, &got_pol) == SERVAL_STATUS_OK &&
                   got_pol == pol);

        // Hostile reset_ex passing DIFFERENT pol2 must leave prior policy & incremental_epoch_rebase intact!
        const int toggled = 1 - inc_flag;
        const serval_fountain_cache_policy_t pol2 =
            static_cast<serval_fountain_cache_policy_t>((pol + 1u) % 3u);
        FUZZ_CHECK(serval_fountain_encoder_reset_ex(nullptr, K, S, &cfg, pol2, 1) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_encoder_reset_ex(enc.ptr, K, S, nullptr, pol2, 2) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_encoder_reset_ex(enc.ptr, K, S, nullptr, pol2, -1) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_encoder_incremental_epoch_rebase(enc.ptr) == inc_flag);
        FUZZ_CHECK(serval_fountain_encoder_cache_policy(enc.ptr, &got_pol) == SERVAL_STATUS_OK &&
                   got_pol == pol);

        // Toggle 0 <-> 1 via reset_ex and confirm legacy reset[_with_policy] preserve flag & policy!
        FUZZ_CHECK(serval_fountain_encoder_reset_ex(enc.ptr, K, S, nullptr, pol2, toggled) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_incremental_epoch_rebase(enc.ptr) == toggled);
        FUZZ_CHECK(serval_fountain_encoder_cache_policy(enc.ptr, &got_pol) == SERVAL_STATUS_OK &&
                   got_pol == pol2);
        FUZZ_CHECK(serval_fountain_encoder_reset(enc.ptr, K, S, nullptr) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_incremental_epoch_rebase(enc.ptr) == toggled);
        FUZZ_CHECK(serval_fountain_encoder_cache_policy(enc.ptr, &got_pol) == SERVAL_STATUS_OK &&
                   got_pol == pol2);
        FUZZ_CHECK(serval_fountain_encoder_reset_with_policy(enc.ptr, K, S, nullptr, pol) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_incremental_epoch_rebase(enc.ptr) == toggled);
        FUZZ_CHECK(serval_fountain_encoder_cache_policy(enc.ptr, &got_pol) == SERVAL_STATUS_OK &&
                   got_pol == pol);
        FUZZ_CHECK(serval_fountain_encoder_reset_ex(enc.ptr, K, S, &cfg, pol, 1) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_incremental_epoch_rebase(enc.ptr) == 1);
        FUZZ_CHECK(serval_fountain_encoder_cache_policy(enc.ptr, &got_pol) == SERVAL_STATUS_OK &&
                   got_pol == pol);

        // Encode block & verify multi-epoch Tier-3 emission bit-exact vs C++20 reference!
        std::vector<uint8_t> src(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            src_ptrs[i] = row;
        }
        FUZZ_CHECK(serval_fountain_encoder_encode_block(enc.ptr, src_ptrs.data(), K) ==
                   SERVAL_STATUS_OK);

        serval::FountainConfig cpp_cfg{};
        cpp_cfg.incremental_epoch_rebase = false;
        serval::Workspace cpp_ws(serval::FountainEncoder::required_workspace_bytes(
            K, S, cpp_cfg, serval::FountainCachePolicy::Minimal));
        serval::Workspace cpp_scr(serval::FountainEncoder::required_emit_scratch_bytes(
            K, S, 1u, serval::FountainCachePolicy::Minimal));
        serval::FountainEncoder cpp_ref;
        FUZZ_CHECK(cpp_ref.reset(K, S, cpp_ws, cpp_cfg, serval::FountainCachePolicy::Minimal) ==
                   serval::Status::Ok);
        FUZZ_CHECK(cpp_ref.encode_block(src_ptrs.data()) == serval::Status::Ok);

        // Pick active rebase epoch: should_use_epoch_rebase(log_t, ep) is active at ep >= 1
        // for T >= 512 (log_t >= 9), and at ep >= 32 for T < 512 (K <= 256).
        const uint32_t base_ep = (T >= 512u) ? 1u : 32u;
        const uint32_t ep1 = base_ep * 65536u - T;
        const uint32_t ep2 = (base_ep + 1u) * 65536u - T;
        const uint32_t ep3 = (base_ep + 2u) * 65536u - T;
        std::vector<uint8_t> c_rep(max_wire, 0xCCu);
        std::vector<uint8_t> cpp_rep(max_wire, 0x55u);
        auto check_c_batch = [&](uint32_t start_r, uint32_t count) noexcept {
            std::vector<uint8_t> b_buf(static_cast<size_t>(count) * max_wire, 0xCCu);
            std::vector<uint8_t*> b_ptrs(count);
            std::vector<size_t> b_caps(count, max_wire);
            std::vector<size_t> b_lens(count, 0u);
            for (uint32_t i = 0u; i < count; ++i) {
                b_ptrs[i] = b_buf.data() + static_cast<size_t>(i) * max_wire;
            }
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch(
                           enc.ptr, start_r, count, b_ptrs.data(), b_caps.data(), b_lens.data()) ==
                       SERVAL_STATUS_OK);
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t r = start_r + i;
                const size_t exp_w = serval_fountain_repair_wire_bytes_for_index(S, K, r);
                size_t cppw = 0u;
                FUZZ_CHECK(std::as_const(cpp_ref).emit_repair(
                               r, serval::ByteSpan{cpp_rep.data(), cpp_rep.size()}, cpp_scr, &cppw) ==
                           serval::Status::Ok);
                FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire && b_lens[i] == exp_w && cppw == exp_w &&
                           std::memcmp(b_ptrs[i], cpp_rep.data(), exp_w) == 0);
            }
        };
        // Drive full incremental epoch lifecycle through C99 ABI batches:
        // ep1 init -> mid-ep1 step -> ep1->ep2 straddle swap -> mid-ep2 step -> ep2->ep3 straddle swap!
        check_c_batch(ep1, 16u);
        check_c_batch(ep1 + 32768u, 16u);
        check_c_batch(ep2 - 8u, 16u);
        check_c_batch(ep2 + 32768u, 16u);
        check_c_batch(ep3 - 8u, 16u);

        const uint32_t probe_r[] = {
            0u,
            ep1 + 17u,
            ep2 + 31u,
            ep3 + fdp.ConsumeIntegralInRange<uint32_t>(16u, 255u),
        };
        for (uint32_t r : probe_r) {
            const size_t exp_w = serval_fountain_repair_wire_bytes_for_index(S, K, r);
            size_t cw = 0u;
            size_t cppw = 0u;
            FUZZ_CHECK(serval_fountain_encoder_emit_repair(
                           enc.ptr, r, c_rep.data(), c_rep.size(), &cw) == SERVAL_STATUS_OK);
            FUZZ_CHECK(std::as_const(cpp_ref).emit_repair(
                           r, serval::ByteSpan{cpp_rep.data(), cpp_rep.size()}, cpp_scr, &cppw) ==
                       serval::Status::Ok);
            FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire && cw == exp_w && cppw == exp_w &&
                       std::memcmp(c_rep.data(), cpp_rep.data(), exp_w) == 0);
        }
        return;
    }

    if (sub == 1u) {
        // --- 4B: F2-A (FountainRandomRepairIndex — all 11 symbols, 3 modes, concurrent const emit) ---
        static constexpr uint32_t kKs[] = {1u, 16u, 256u, 257u, 513u};
        const uint32_t K = fdp.PickValueInArray(kKs);
        const size_t S = (K >= 257u) ? fdp.ConsumeIntegralInRange<size_t>(1u, 33u)
                                     : fdp.ConsumeIntegralInRange<size_t>(1u, 65u);
        const uint32_t T = serval_fountain_domain_size(K);
        const uint32_t max_r = serval_fountain_max_repair_count(K);
        const size_t max_wire = serval_fountain_max_repair_wire_bytes(S);
        const serval_random_repair_index_mode_t mode =
            fdp.ConsumeIntegralInRange<serval_random_repair_index_mode_t>(
                SERVAL_RANDOM_REPAIR_INDEX_BALANCED, SERVAL_RANDOM_REPAIR_INDEX_COMPACT);

        // Sizing helpers & invalid arg validation
        FUZZ_CHECK(serval_fountain_random_repair_index_workspace_bytes(0u, S, mode) == 0u);
        FUZZ_CHECK(serval_fountain_random_repair_index_workspace_bytes(K, 0u, mode) == 0u);
        FUZZ_CHECK(serval_fountain_random_repair_index_workspace_bytes(K, S, 3u) == 0u);
        FUZZ_CHECK(serval_fountain_random_repair_index_init_scratch_bytes(
                       K, S, mode, SERVAL_MAX_THREADS + 1u) == 0u);
        FUZZ_CHECK(serval_fountain_random_repair_index_emit_scratch_bytes(
                       K, S, mode, SERVAL_MAX_THREADS + 1u) == 0u);

        const size_t ws_bal = serval_fountain_random_repair_index_workspace_bytes(
            K, S, SERVAL_RANDOM_REPAIR_INDEX_BALANCED);
        const size_t ws_fast = serval_fountain_random_repair_index_workspace_bytes(
            K, S, SERVAL_RANDOM_REPAIR_INDEX_FAST);
        const size_t ws_cmp = serval_fountain_random_repair_index_workspace_bytes(
            K, S, SERVAL_RANDOM_REPAIR_INDEX_COMPACT);
        FUZZ_CHECK(ws_bal > 0u && ws_fast > 0u && ws_cmp > 0u);
        if (T >= 512u) {
            FUZZ_CHECK(ws_cmp < ws_bal && ws_bal < ws_fast);
        }
        const size_t init_req = serval_fountain_random_repair_index_init_scratch_bytes(
            K, S, mode, pool_t);
        const size_t emit_req = serval_fountain_random_repair_index_emit_scratch_bytes(
            K, S, mode, pool_t);
        FUZZ_CHECK(init_req >= 64u && emit_req >= 64u);

        // Declare parent enc BEFORE idx so idx is always destroyed before enc (borrowed lifetime!)
        FountainEncGuard enc;
        FUZZ_CHECK(serval_fountain_encoder_create_with_policy(
                       K, S, &cfg, SERVAL_FOUNTAIN_CACHE_MINIMAL, &enc.ptr) == SERVAL_STATUS_OK);

        // Hostile create on unfinalized encoder / NULL / bad mode / bad scratch / overlap!
        {
            alignas(16) uint8_t sent[16]{};
            auto* raw_idx = reinterpret_cast<serval_fountain_random_repair_index_t*>(sent);
            FUZZ_CHECK(serval_fountain_random_repair_index_create(
                           nullptr, mode, nullptr, nullptr, 0u, &raw_idx) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(raw_idx == nullptr);
            raw_idx = reinterpret_cast<serval_fountain_random_repair_index_t*>(sent);
            FUZZ_CHECK(serval_fountain_random_repair_index_create(
                           enc.ptr, mode, nullptr, nullptr, 0u, &raw_idx) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);  // unfinalized!
            FUZZ_CHECK(raw_idx == nullptr);
        }

        std::vector<uint8_t> src(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            src_ptrs[i] = row;
        }
        FUZZ_CHECK(serval_fountain_encoder_encode_block(enc.ptr, src_ptrs.data(), K) ==
                   SERVAL_STATUS_OK);

        {
            alignas(16) uint8_t sent[16]{};
            auto* raw_idx = reinterpret_cast<serval_fountain_random_repair_index_t*>(sent);
            FUZZ_CHECK(serval_fountain_random_repair_index_create(
                           enc.ptr, 3u, nullptr, nullptr, 0u, &raw_idx) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(raw_idx == nullptr);
            raw_idx = reinterpret_cast<serval_fountain_random_repair_index_t*>(sent);
            FUZZ_CHECK(serval_fountain_random_repair_index_create(
                           enc.ptr, mode, nullptr, nullptr, 64u, &raw_idx) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(raw_idx == nullptr);
            // Tight init_req - 1 misaligned scratch leaves 0xA5 untouched!
            std::vector<uint8_t> tiny_sc(init_req + 16u, 0xA5u);
            raw_idx = reinterpret_cast<serval_fountain_random_repair_index_t*>(sent);
            FUZZ_CHECK(serval_fountain_random_repair_index_create(
                           enc.ptr, mode, shared_pool.ptr, tiny_sc.data() + 1u, init_req - 1u,
                           &raw_idx) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
            FUZZ_CHECK(raw_idx == nullptr);
            check_all_filled(tiny_sc.data(), tiny_sc.size(), 0xA5u);
            // out_index aliasing full init_req-sized init_scratch -> INVALID_ARGUMENT leaving *out_index untouched!
            auto* const sent_ptr = reinterpret_cast<serval_fountain_random_repair_index_t*>(sent);
            const size_t ov_elems = (init_req + sizeof(sent_ptr) - 1u) / sizeof(sent_ptr) + 1u;
            std::vector<serval_fountain_random_repair_index_t*> ov_ptrs(ov_elems, sent_ptr);
            FUZZ_CHECK(serval_fountain_random_repair_index_create(
                           enc.ptr, mode, shared_pool.ptr, static_cast<void*>(ov_ptrs.data()),
                           ov_ptrs.size() * sizeof(ov_ptrs[0]), &ov_ptrs[0]) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(ov_ptrs[0] == sent_ptr && ov_ptrs[ov_elems - 1u] == sent_ptr);
        }

        const bool pass_init_sc = fdp.ConsumeBool();
        const size_t skew = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        std::vector<uint8_t> init_sc_mem;
        void* init_sc = nullptr;
        size_t init_sc_sz = 0u;
        if (pass_init_sc) {
            init_sc_mem.assign(init_req + skew, 0xCCu);
            init_sc = init_sc_mem.data() + skew;
            init_sc_sz = init_req;
        }

        RandomIndexGuard idx;
        FUZZ_CHECK(serval_fountain_random_repair_index_create(
                       enc.ptr, mode, shared_pool.ptr, init_sc, init_sc_sz, &idx.ptr) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(idx.ptr != nullptr);
        FUZZ_CHECK(serval_fountain_random_repair_index_source_count(idx.ptr) == K);
        FUZZ_CHECK(serval_fountain_random_repair_index_domain_size(idx.ptr) == T);
        FUZZ_CHECK(serval_fountain_random_repair_index_packet_bytes(idx.ptr) == S);

        serval_random_repair_index_mode_t got_m = 99u;
        FUZZ_CHECK(serval_fountain_random_repair_index_mode(nullptr, &got_m) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_random_repair_index_mode(idx.ptr, nullptr) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_random_repair_index_mode(
                       idx.ptr, reinterpret_cast<serval_random_repair_index_mode_t*>(idx.ptr)) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_random_repair_index_mode(idx.ptr, &got_m) == SERVAL_STATUS_OK);
        FUZZ_CHECK(got_m == mode);

        // Hostile emit_repair checks
        std::vector<uint8_t> out_b(max_wire, 0x77u);
        std::vector<uint8_t> ref_b(max_wire, 0x33u);
        size_t out_w = 0x1234u;
        FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                       nullptr, 0u, out_b.data(), out_b.size(), &out_w, nullptr, nullptr, 0u) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                       idx.ptr, max_r, out_b.data(), out_b.size(), &out_w, nullptr, nullptr, 0u) ==
                   SERVAL_STATUS_CAPACITY_EXCEEDED);
        const size_t w0 = serval_fountain_repair_wire_bytes_for_index(S, K, 0u);
        FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                       idx.ptr, 0u, out_b.data(), w0 - 1u, &out_w, nullptr, nullptr, 0u) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                       idx.ptr, 0u, out_b.data(), out_b.size(), &out_w, nullptr, nullptr, 64u) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        {
            std::vector<uint8_t> ov_emit(std::max<size_t>(emit_req, max_wire), 0x66u);
            size_t ov_w = 0x1234u;
            FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                           idx.ptr, 0u, ov_emit.data(), max_wire, &ov_w, shared_pool.ptr,
                           ov_emit.data(), ov_emit.size()) == SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(ov_w == 0x1234u);
            check_all_filled(ov_emit.data(), ov_emit.size(), 0x66u);
        }
        {
            std::vector<uint8_t> short_es(emit_req + 16u, 0xA5u);
            FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                           idx.ptr, 0u, out_b.data(), out_b.size(), &out_w, shared_pool.ptr,
                           short_es.data() + 1u, emit_req - 1u) ==
                       SERVAL_STATUS_WORKSPACE_TOO_SMALL);
            FUZZ_CHECK(out_w == 0x1234u);
            check_all_filled(out_b.data(), out_b.size(), 0x77u);
            check_all_filled(short_es.data(), short_es.size(), 0xA5u);
        }

        // Valid random Tier 1/2/3/terminal queries bit-exact vs emit_repair_const!
        const uint32_t queries[] = {
            0u,
            fdp.ConsumeIntegralInRange<uint32_t>(0u, std::min<uint32_t>(max_r - 1u, 1024u)),
            (max_r > 65536u) ? (65536u - T + fdp.ConsumeIntegralInRange<uint32_t>(0u, 511u)) : 0u,
            fdp.ConsumeIntegralInRange<uint32_t>(0u, max_r - 1u),
            max_r - 1u,
        };
        const bool pass_emit_sc = fdp.ConsumeBool();
        std::vector<uint8_t> emit_sc_mem;
        void* emit_sc = nullptr;
        size_t emit_sc_sz = 0u;
        if (pass_emit_sc) {
            emit_sc_mem.assign(emit_req + skew, 0xCCu);
            emit_sc = emit_sc_mem.data() + skew;
            emit_sc_sz = emit_req;
        }
        for (uint32_t r : queries) {
            const size_t exp_w = serval_fountain_repair_wire_bytes_for_index(S, K, r);
            size_t rw_idx = 0u;
            size_t rw_ref = 0u;
            FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                           idx.ptr, r, out_b.data(), out_b.size(), &rw_idx, shared_pool.ptr,
                           emit_sc, emit_sc_sz) == SERVAL_STATUS_OK);
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_const(
                           enc.ptr, r, ref_b.data(), ref_b.size(), &rw_ref, nullptr, 0u) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire && rw_idx == exp_w && rw_ref == exp_w &&
                       std::memcmp(out_b.data(), ref_b.data(), exp_w) == 0);
        }

        // Sampled 2-thread real std::thread lock-free concurrent const emit_repair!
        if (fdp.remaining_bytes() > 0u && (fdp.ConsumeIntegral<uint8_t>() & 0x07u) == 0u) {
            const uint32_t q0 = queries[1];
            const uint32_t q1 = queries[3];
            const size_t exp_w0 = serval_fountain_repair_wire_bytes_for_index(S, K, q0);
            const size_t exp_w1 = serval_fountain_repair_wire_bytes_for_index(S, K, q1);
            std::vector<uint8_t> t0_out(max_wire, 0u), t1_out(max_wire, 0u);
            std::vector<uint8_t> t0_ref(max_wire, 0u), t1_ref(max_wire, 0u);
            size_t t0_w = 0u, t1_w = 0u, r0_w = 0u, r1_w = 0u;
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_const(
                           enc.ptr, q0, t0_ref.data(), t0_ref.size(), &r0_w, nullptr, 0u) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(serval_fountain_encoder_emit_repair_const(
                           enc.ptr, q1, t1_ref.data(), t1_ref.size(), &r1_w, nullptr, 0u) ==
                       SERVAL_STATUS_OK);
            const size_t sc1t = serval_fountain_random_repair_index_emit_scratch_bytes(K, S, mode, 1u);
            const serval_fountain_random_repair_index_t* cidx = idx.ptr;
            std::thread th0([&]() {
                std::vector<uint8_t> sc(sc1t + 3u, 0xCCu);
                FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                               cidx, q0, t0_out.data(), t0_out.size(), &t0_w, nullptr,
                               sc.data() + 3u, sc1t) == SERVAL_STATUS_OK);
            });
            std::thread th1([&]() {
                std::vector<uint8_t> sc(sc1t + 5u, 0xCCu);
                FUZZ_CHECK(serval_fountain_random_repair_index_emit_repair(
                               cidx, q1, t1_out.data(), t1_out.size(), &t1_w, nullptr,
                               sc.data() + 5u, sc1t) == SERVAL_STATUS_OK);
            });
            th0.join();
            th1.join();
            FUZZ_CHECK(exp_w0 > 0u && exp_w0 <= max_wire && t0_w == exp_w0 && r0_w == exp_w0 &&
                       std::memcmp(t0_out.data(), t0_ref.data(), exp_w0) == 0);
            FUZZ_CHECK(exp_w1 > 0u && exp_w1 <= max_wire && t1_w == exp_w1 && r1_w == exp_w1 &&
                       std::memcmp(t1_out.data(), t1_ref.data(), exp_w1) == 0);
        }
        return;
    }

    if (sub == 2u) {
        // --- 4C: 7.4a (verify_extra_scratch_bytes & verify_extra_packet) ---
        const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 96u);
        const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 129u);
        const uint32_t T = serval_fountain_domain_size(K);
        const uint32_t max_r = serval_fountain_max_repair_count(K);
        const size_t max_wire = serval_fountain_max_repair_wire_bytes(S);

        FUZZ_CHECK(serval_fountain_decoder_verify_extra_scratch_bytes(0u, S, &cfg, 1u) == 0u);
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_scratch_bytes(K, 0u, &cfg, 1u) == 0u);
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_scratch_bytes(
                       K, S, &cfg, SERVAL_MAX_THREADS + 1u) == 0u);
        const size_t v_req =
            serval_fountain_decoder_verify_extra_scratch_bytes(K, S, &cfg, pool_t);
        FUZZ_CHECK(v_req >= 64u);

        FountainEncGuard enc;
        FountainDecGuard dec;
        FUZZ_CHECK(serval_fountain_encoder_create_with_policy(
                       K, S, &cfg, SERVAL_FOUNTAIN_CACHE_MINIMAL, &enc.ptr) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_decoder_create(K, S, &cfg, &dec.ptr) == SERVAL_STATUS_OK);

        std::vector<uint8_t> src(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            src_ptrs[i] = row;
        }
        FUZZ_CHECK(serval_fountain_encoder_encode_block(enc.ptr, src_ptrs.data(), K) ==
                   SERVAL_STATUS_OK);

        // Emit 3 distinct repairs: r_lo < r_mid < r_hi (spanning Tier 1/2/3)
        const uint32_t r_lo = fdp.ConsumeIntegralInRange<uint32_t>(0u, 32u);
        const uint32_t r_mid = r_lo + fdp.ConsumeIntegralInRange<uint32_t>(1u, 512u);
        const uint32_t r_hi =
            (max_r > 70000u && fdp.ConsumeBool())
                ? (65536u - T + fdp.ConsumeIntegralInRange<uint32_t>(0u, 511u))
                : std::min<uint32_t>(max_r - 1u, r_mid + fdp.ConsumeIntegralInRange<uint32_t>(1u, 1024u));
        std::vector<uint8_t> rep_lo(max_wire), rep_mid(max_wire), rep_hi(max_wire);
        size_t w_lo = 0u, w_mid = 0u, w_hi = 0u;
        FUZZ_CHECK(serval_fountain_encoder_emit_repair(enc.ptr, r_lo, rep_lo.data(), max_wire, &w_lo) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_emit_repair(enc.ptr, r_mid, rep_mid.data(), max_wire, &w_mid) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_emit_repair(enc.ptr, r_hi, rep_hi.data(), max_wire, &w_hi) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(w_lo == serval_fountain_repair_wire_bytes_for_index(S, K, r_lo) &&
                   w_mid == serval_fountain_repair_wire_bytes_for_index(S, K, r_mid) &&
                   w_hi == serval_fountain_repair_wire_bytes_for_index(S, K, r_hi));
        const uint32_t pid_lo = serval_fountain_repair_packet_id(K, r_lo);
        const uint32_t pid_mid = serval_fountain_repair_packet_id(K, r_mid);
        const uint32_t pid_hi = serval_fountain_repair_packet_id(K, r_hi);

        // Unready (< K) check: NEED_MORE_PACKETS BEFORE scratch sizing, *out_consistent untouched!
        int consistent = 0x55;
        uint8_t tiny1 = 0xA5u;
        for (uint32_t i = 1u; i < K; ++i) {
            FUZZ_CHECK(serval_fountain_decoder_add_packet(dec.ptr, i, src_ptrs[i], S) ==
                       SERVAL_STATUS_OK);
        }
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                       dec.ptr, pid_mid, rep_mid.data(), w_mid, &consistent, nullptr, &tiny1, 1u) ==
                   SERVAL_STATUS_NEED_MORE_PACKETS);
        FUZZ_CHECK(consistent == 0x55 && tiny1 == 0xA5u);

        // Arrival-order invariance: add r_hi first (reaches K), then add r_lo (displaces r_hi!).
        FUZZ_CHECK(serval_fountain_decoder_add_packet(dec.ptr, pid_hi, rep_hi.data(), w_hi) ==
                   SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_decoder_add_packet(dec.ptr, pid_lo, rep_lo.data(), w_lo) ==
                   SERVAL_STATUS_OK);

        // Preflight error precedence checks (all leave consistent == 0x55 untouched!):
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                       nullptr, pid_mid, rep_mid.data(), w_mid, &consistent, nullptr, nullptr, 0u) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(consistent == 0x55);
        if (K < T) {
            const uint32_t bad_pid = K + max_r;
            FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                           dec.ptr, bad_pid, rep_mid.data(), w_mid, &consistent, nullptr, &tiny1, 1u) ==
                       SERVAL_STATUS_CAPACITY_EXCEEDED);
            FUZZ_CHECK(consistent == 0x55 && tiny1 == 0xA5u);
        }
        // Canonical resident packet (pid_lo) -> DUPLICATE_PACKET!
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                       dec.ptr, pid_lo, rep_lo.data(), w_lo, &consistent, nullptr, &tiny1, 1u) ==
                   SERVAL_STATUS_DUPLICATE_PACKET);
        FUZZ_CHECK(consistent == 0x55 && tiny1 == 0xA5u);
        // Invalid size -> INVALID_SIZE (allocate max_wire + 1 B so buffer covers stated length)!
        {
            std::vector<uint8_t> over_mid(max_wire + 1u, 0x33u);
            std::memcpy(over_mid.data(), rep_mid.data(), w_mid);
            FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                           dec.ptr, pid_mid, over_mid.data(), over_mid.size(), &consistent, nullptr,
                           &tiny1, 1u) == SERVAL_STATUS_INVALID_SIZE);
            FUZZ_CHECK(consistent == 0x55 && tiny1 == 0xA5u);
        }
        // (NULL, 64) scratch & full v_req-sized out_consistent aliasing -> INVALID_ARGUMENT!
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                       dec.ptr, pid_mid, rep_mid.data(), w_mid, &consistent, nullptr, nullptr, 64u) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(consistent == 0x55);
        {
            const size_t ov_ints = (v_req + sizeof(int) - 1u) / sizeof(int) + 1u;
            std::vector<int> ov_vsc(ov_ints, 0x55);
            FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                           dec.ptr, pid_mid, rep_mid.data(), w_mid, &ov_vsc[0], shared_pool.ptr,
                           static_cast<void*>(ov_vsc.data()), ov_vsc.size() * sizeof(int)) ==
                       SERVAL_STATUS_INVALID_ARGUMENT);
            FUZZ_CHECK(ov_vsc[0] == 0x55 && ov_vsc[ov_ints - 1u] == 0x55);
        }
        // Tight v_req - 1 misaligned scratch -> WORKSPACE_TOO_SMALL leaving 0xA5 & 0x55 untouched!
        {
            std::vector<uint8_t> short_vs(v_req + 16u, 0xA5u);
            FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                           dec.ptr, pid_mid, rep_mid.data(), w_mid, &consistent, shared_pool.ptr,
                           short_vs.data() + 1u, v_req - 1u) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
            FUZZ_CHECK(consistent == 0x55);
            check_all_filled(short_vs.data(), short_vs.size(), 0xA5u);
        }

        // Displaced surplus repair pid_hi MUST be accepted (consistent == 1)!
        const size_t skew = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        std::vector<uint8_t> v_sc_mem(v_req + skew, 0xCCu);
        void* v_sc = fdp.ConsumeBool() ? static_cast<void*>(v_sc_mem.data() + skew) : nullptr;
        const size_t v_sc_sz = (v_sc != nullptr) ? v_req : 0u;
        consistent = 0;
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                       dec.ptr, pid_hi, rep_hi.data(), w_hi, &consistent, shared_pool.ptr,
                       v_sc, v_sc_sz) == SERVAL_STATUS_OK);
        FUZZ_CHECK(consistent == 1);

        // True arrival-order invariance: clean reversed-order peer decoder (pid_lo -> pid_hi)
        // MUST yield identical canonical DUPLICATE_PACKET on pid_lo and OK (consistent == 1) on pid_hi!
        {
            FountainDecGuard dec_rev;
            FUZZ_CHECK(serval_fountain_decoder_create(K, S, &cfg, &dec_rev.ptr) == SERVAL_STATUS_OK);
            for (uint32_t i = 1u; i < K; ++i) {
                FUZZ_CHECK(serval_fountain_decoder_add_packet(dec_rev.ptr, i, src_ptrs[i], S) ==
                           SERVAL_STATUS_OK);
            }
            FUZZ_CHECK(serval_fountain_decoder_add_packet(dec_rev.ptr, pid_lo, rep_lo.data(), w_lo) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(serval_fountain_decoder_add_packet(dec_rev.ptr, pid_hi, rep_hi.data(), w_hi) ==
                       SERVAL_STATUS_OK);
            int rev_c = 0x55;
            FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                           dec_rev.ptr, pid_lo, rep_lo.data(), w_lo, &rev_c, nullptr, &tiny1, 1u) ==
                       SERVAL_STATUS_DUPLICATE_PACKET);
            FUZZ_CHECK(rev_c == 0x55 && tiny1 == 0xA5u);
            rev_c = 0;
            FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                           dec_rev.ptr, pid_hi, rep_hi.data(), w_hi, &rev_c, shared_pool.ptr,
                           v_sc, v_sc_sz) == SERVAL_STATUS_OK);
            FUZZ_CHECK(rev_c == 1);
        }

        // Missing source 0 with out_consistent == nullptr (and odd-S slack tolerance!)
        std::vector<uint8_t> s0_pad(max_wire, 0xFFu);
        std::memcpy(s0_pad.data(), src_ptrs[0], S);
        const size_t s0_len = fdp.ConsumeBool() ? S : max_wire;
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                       dec.ptr, 0u, s0_pad.data(), s0_len, nullptr, shared_pool.ptr,
                       v_sc, v_sc_sz) == SERVAL_STATUS_OK);

        // 1-bit flip corruption catch -> INVALID_ARGUMENT + consistent == 0!
        std::vector<uint8_t> bad_mid = rep_mid;
        const size_t flip_byte = fdp.ConsumeIntegralInRange<size_t>(0u, w_mid - 1u);
        const uint8_t flip_bit = static_cast<uint8_t>(1u << fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u));
        bad_mid[flip_byte] ^= flip_bit;
        consistent = 1;
        FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                       dec.ptr, pid_mid, bad_mid.data(), w_mid, &consistent, shared_pool.ptr,
                       v_sc, v_sc_sz) == SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(consistent == 0);

        // Decode + post-decode quiescent concurrent 2-thread verify_extra_packet!
        std::vector<uint8_t> out_dec(static_cast<size_t>(K) * S, 0x5Au);
        FUZZ_CHECK(serval_fountain_decoder_decode_contiguous(
                       dec.ptr, out_dec.data(), out_dec.size(), S) == SERVAL_STATUS_OK);
        FUZZ_CHECK(std::memcmp(out_dec.data(), src.data(), src.size()) == 0);
        if (fdp.remaining_bytes() > 0u && (fdp.ConsumeIntegral<uint8_t>() & 0x07u) == 0u) {
            const size_t v1t = serval_fountain_decoder_verify_extra_scratch_bytes(K, S, &cfg, 1u);
            const serval_fountain_decoder_t* cdec = dec.ptr;
            int c0 = 0, c1 = 1;
            std::thread th0([&]() {
                std::vector<uint8_t> sc(v1t + 3u, 0xCCu);
                FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                               cdec, pid_mid, rep_mid.data(), w_mid, &c0, nullptr,
                               sc.data() + 3u, v1t) == SERVAL_STATUS_OK);
            });
            std::thread th1([&]() {
                std::vector<uint8_t> sc(v1t + 5u, 0xCCu);
                FUZZ_CHECK(serval_fountain_decoder_verify_extra_packet(
                               cdec, pid_mid, bad_mid.data(), w_mid, &c1, nullptr,
                               sc.data() + 5u, v1t) == SERVAL_STATUS_INVALID_ARGUMENT);
            });
            th0.join();
            th1.join();
            FUZZ_CHECK(c0 == 1 && c1 == 0);
        }
        return;
    }

    // --- 4D: 7.5a (FountainDecodePlan — all 15 symbols, multi-stripe, nullable outputs, concurrent) ---
    static constexpr uint32_t kPlanKs[] = {1u, 3u, 9u, 16u, 33u, 65u, 129u};
    const uint32_t K = fdp.ConsumeBool() ? fdp.PickValueInArray(kPlanKs)
                                         : fdp.ConsumeIntegralInRange<uint32_t>(1u, 96u);
    const size_t S1 = fdp.ConsumeIntegralInRange<size_t>(1u, 65u);
    const size_t S2 = (S1 == 1u) ? 17u : (S1 + 13u);
    const uint32_t T = serval_fountain_domain_size(K);
    const uint32_t max_r = serval_fountain_max_repair_count(K);
    const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(0u, K);
    const uint32_t extra_r = fdp.ConsumeIntegralInRange<uint32_t>(0u, 2u);
    const uint32_t total_r = e0 + extra_r;

    std::vector<uint32_t> r_idx;
    r_idx.reserve(total_r);
    uint64_t rng = seed ^ 0xA5A5A5A512345678ull;
    const uint32_t range_cap = std::min<uint32_t>(max_r, (fdp.ConsumeBool() ? 256u : 80000u));
    for (uint32_t i = 0u; i < total_r; ++i) {
        uint32_t cand = static_cast<uint32_t>(splitmix64(rng) % range_cap);
        while (std::find(r_idx.begin(), r_idx.end(), cand) != r_idx.end()) {
            cand = (cand + 1u) % range_cap;
        }
        r_idx.push_back(cand);
    }

    std::vector<uint32_t> rx_ids;
    rx_ids.reserve(static_cast<size_t>(K) + extra_r);
    for (uint32_t i = e0; i < K; ++i) {
        rx_ids.push_back(i);
    }
    for (uint32_t r : r_idx) {
        rx_ids.push_back(serval_fountain_repair_packet_id(K, r));
    }
    const uint32_t pkt_cnt = static_cast<uint32_t>(rx_ids.size());

    // Hostile sizing & create checks
    FUZZ_CHECK(serval_fountain_decode_plan_workspace_bytes(0u, rx_ids.data(), pkt_cnt, &cfg) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_workspace_bytes(K, nullptr, pkt_cnt, &cfg) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_init_scratch_bytes(
                   K, rx_ids.data(), pkt_cnt, &cfg, SERVAL_MAX_THREADS + 1u) == 0u);
    FUZZ_CHECK(serval_fountain_decode_plan_stripe_scratch_bytes(
                   K, S1, pkt_cnt, &cfg, SERVAL_MAX_THREADS + 1u) == 0u);
    const size_t p_ws = serval_fountain_decode_plan_workspace_bytes(K, rx_ids.data(), pkt_cnt, &cfg);
    const size_t p_init =
        serval_fountain_decode_plan_init_scratch_bytes(K, rx_ids.data(), pkt_cnt, &cfg, pool_t);
    const size_t cons_s1 =
        serval_fountain_decode_plan_stripe_scratch_bytes(K, S1, pkt_cnt, &cfg, pool_t);
    const size_t cons_s2 =
        serval_fountain_decode_plan_stripe_scratch_bytes(K, S2, pkt_cnt, &cfg, pool_t);
    FUZZ_CHECK(p_ws > 0u && p_init >= 64u && cons_s1 >= 64u && cons_s2 >= 64u);

    {
        alignas(16) uint8_t sent[16]{};
        auto* raw_p = reinterpret_cast<serval_fountain_decode_plan_t*>(sent);
        FUZZ_CHECK(serval_fountain_decode_plan_create(
                       K, nullptr, pkt_cnt, &cfg, nullptr, nullptr, 0u, &raw_p) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(raw_p == nullptr);
        if (K >= 2u) {
            raw_p = reinterpret_cast<serval_fountain_decode_plan_t*>(sent);
            FUZZ_CHECK(serval_fountain_decode_plan_create(
                           K, rx_ids.data(), K - 1u, &cfg, nullptr, nullptr, 0u, &raw_p) ==
                       SERVAL_STATUS_NEED_MORE_PACKETS);
            FUZZ_CHECK(raw_p == nullptr);
        }
        {
            uint32_t dup_ids[2] = {rx_ids[0], rx_ids[0]};
            raw_p = reinterpret_cast<serval_fountain_decode_plan_t*>(sent);
            FUZZ_CHECK(serval_fountain_decode_plan_create(
                           K, dup_ids, 2u, &cfg, nullptr, nullptr, 0u, &raw_p) ==
                       SERVAL_STATUS_DUPLICATE_PACKET);
            FUZZ_CHECK(raw_p == nullptr);
        }
        if (K < T) {
            uint32_t oob_id = K + max_r;
            raw_p = reinterpret_cast<serval_fountain_decode_plan_t*>(sent);
            FUZZ_CHECK(serval_fountain_decode_plan_create(
                           K, &oob_id, 1u, &cfg, nullptr, nullptr, 0u, &raw_p) ==
                       SERVAL_STATUS_CAPACITY_EXCEEDED);
            FUZZ_CHECK(raw_p == nullptr);
        }
        raw_p = reinterpret_cast<serval_fountain_decode_plan_t*>(sent);
        FUZZ_CHECK(serval_fountain_decode_plan_create(
                       K, rx_ids.data(), pkt_cnt, &cfg, nullptr, nullptr, 64u, &raw_p) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(raw_p == nullptr);
        std::vector<uint8_t> short_is(p_init + 16u, 0xA5u);
        raw_p = reinterpret_cast<serval_fountain_decode_plan_t*>(sent);
        FUZZ_CHECK(serval_fountain_decode_plan_create(
                       K, rx_ids.data(), pkt_cnt, &cfg, shared_pool.ptr,
                       short_is.data() + 1u, p_init - 1u, &raw_p) ==
                   SERVAL_STATUS_WORKSPACE_TOO_SMALL);
        FUZZ_CHECK(raw_p == nullptr);
        check_all_filled(short_is.data(), short_is.size(), 0xA5u);
    }

    const size_t skew = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
    std::vector<uint8_t> init_sc_mem;
    void* init_sc = nullptr;
    size_t init_sc_sz = 0u;
    if (fdp.ConsumeBool()) {
        init_sc_mem.assign(p_init + skew, 0xCCu);
        init_sc = init_sc_mem.data() + skew;
        init_sc_sz = p_init;
    }

    DecodePlanGuard plan;
    FUZZ_CHECK(serval_fountain_decode_plan_create(
                   K, rx_ids.data(), pkt_cnt, &cfg, shared_pool.ptr, init_sc, init_sc_sz,
                   &plan.ptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(plan.ptr != nullptr);
    FUZZ_CHECK(serval_fountain_decode_plan_source_count(plan.ptr) == K);
    FUZZ_CHECK(serval_fountain_decode_plan_domain_size(plan.ptr) == T);
    FUZZ_CHECK(serval_fountain_decode_plan_input_packet_count(plan.ptr) == pkt_cnt);
    FUZZ_CHECK(serval_fountain_decode_plan_lost_source_count(plan.ptr) == e0);
    const uint32_t plan_dense = serval_fountain_decode_plan_dense_block_count(plan.ptr);
    const uint32_t plan_sparse = serval_fountain_decode_plan_sparse_repair_count(plan.ptr);
    const serval_tier_t plan_tier = serval_fountain_decode_plan_active_tier(plan.ptr);
    FUZZ_CHECK(plan_tier != SERVAL_TIER_INVALID);
    auto check_plan_stats = [&](const serval_fountain_decode_stats_t& st) noexcept {
        FUZZ_CHECK(st.k == K);
        FUZZ_CHECK(st.domain_t == T);
        FUZZ_CHECK(st.lost_source_count == e0);
        FUZZ_CHECK(st.repair_used_count == e0);
        FUZZ_CHECK(st.dense_block_count == plan_dense);
        FUZZ_CHECK(st.sparse_repair_count == plan_sparse);
        FUZZ_CHECK(st.active_tier == plan_tier);
        FUZZ_CHECK(st.reserved == 0u);
    };

    const size_t tight_s1 =
        serval_fountain_decode_plan_plan_stripe_scratch_bytes(plan.ptr, S1, pool_t);
    const size_t tight_s2 =
        serval_fountain_decode_plan_plan_stripe_scratch_bytes(plan.ptr, S2, pool_t);
    FUZZ_CHECK(tight_s1 >= 64u && tight_s1 <= cons_s1);
    FUZZ_CHECK(tight_s2 >= 64u && tight_s2 <= cons_s2);

    // Helper to encode one stripe of size S and prepare aligned rx buffers matching rx_ids
    auto build_stripe = [&](size_t S, uint64_t s_seed,
                            std::vector<uint8_t>& truth_buf,
                            std::vector<uint8_t>& rep_buf,
                            std::vector<const uint8_t*>& pkt_ptrs,
                            std::vector<size_t>& pkt_lens,
                            size_t& max_w) {
        max_w = serval_fountain_max_repair_wire_bytes(S);
        truth_buf.resize(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> sp(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = truth_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, s_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            sp[i] = row;
        }
        FountainEncGuard e;
        FUZZ_CHECK(serval_fountain_encoder_create_with_policy(
                       K, S, &cfg, SERVAL_FOUNTAIN_CACHE_MINIMAL, &e.ptr) == SERVAL_STATUS_OK);
        FUZZ_CHECK(serval_fountain_encoder_encode_block(e.ptr, sp.data(), K) == SERVAL_STATUS_OK);
        rep_buf.resize(static_cast<size_t>(total_r) * max_w);
        pkt_ptrs.clear();
        pkt_lens.clear();
        pkt_ptrs.reserve(pkt_cnt);
        pkt_lens.reserve(pkt_cnt);
        for (uint32_t i = e0; i < K; ++i) {
            pkt_ptrs.push_back(sp[i]);
            pkt_lens.push_back(S);
        }
        for (uint32_t i = 0u; i < total_r; ++i) {
            uint8_t* dst = rep_buf.data() + static_cast<size_t>(i) * max_w;
            size_t rw = 0u;
            FUZZ_CHECK(serval_fountain_encoder_emit_repair(e.ptr, r_idx[i], dst, max_w, &rw) ==
                       SERVAL_STATUS_OK);
            const size_t exp_rw = serval_fountain_repair_wire_bytes_for_index(S, K, r_idx[i]);
            FUZZ_CHECK(exp_rw > 0u && exp_rw <= max_w && rw == exp_rw);
            pkt_ptrs.push_back(dst);
            pkt_lens.push_back(rw);
        }
    };

    // Stripe 1: pointer-form decode_stripe with nullable surviving outputs & hostile checks!
    std::vector<uint8_t> s1_truth, s1_reps;
    std::vector<const uint8_t*> s1_ptrs;
    std::vector<size_t> s1_lens;
    size_t s1_mw = 0u;
    build_stripe(S1, seed ^ 0x1111ull, s1_truth, s1_reps, s1_ptrs, s1_lens, s1_mw);

    std::vector<uint8_t> s1_out(static_cast<size_t>(K) * S1, 0x5Au);
    std::vector<uint8_t*> s1_op(K, nullptr);
    for (uint32_t i = 0u; i < K; ++i) {
        if (i < e0 || fdp.ConsumeBool()) {
            s1_op[i] = s1_out.data() + static_cast<size_t>(i) * S1;
        }
    }
    serval_fountain_decode_stats_t pst{};
    std::memset(&pst, 0xA5, sizeof(pst));
    uint8_t pst_saved[sizeof(pst)]{};
    std::memcpy(pst_saved, &pst, sizeof(pst));

    // Hostile decode_stripe checks (allocate +1 elements for +1 count tests; verify full 0xA5 stats untouched!)
    {
        std::vector<const uint8_t*> ptrs_p1 = s1_ptrs;
        ptrs_p1.push_back(s1_ptrs[0]);
        std::vector<size_t> lens_p1 = s1_lens;
        lens_p1.push_back(s1_lens[0]);
        FUZZ_CHECK(serval_fountain_decode_plan_decode_stripe(
                       plan.ptr, S1, ptrs_p1.data(), lens_p1.data(), pkt_cnt + 1u,
                       s1_op.data(), K, nullptr, nullptr, 0u, &pst) == SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(std::memcmp(&pst, pst_saved, sizeof(pst)) == 0);
        std::vector<uint8_t*> op_p1 = s1_op;
        op_p1.push_back(nullptr);
        FUZZ_CHECK(serval_fountain_decode_plan_decode_stripe(
                       plan.ptr, S1, s1_ptrs.data(), s1_lens.data(), pkt_cnt,
                       op_p1.data(), K + 1u, nullptr, nullptr, 0u, &pst) == SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(std::memcmp(&pst, pst_saved, sizeof(pst)) == 0);
    }
    if (e0 > 0u) {
        uint8_t* saved0 = s1_op[0];
        s1_op[0] = nullptr;  // NULL lost-source output -> INVALID_ARGUMENT!
        FUZZ_CHECK(serval_fountain_decode_plan_decode_stripe(
                       plan.ptr, S1, s1_ptrs.data(), s1_lens.data(), pkt_cnt,
                       s1_op.data(), K, nullptr, nullptr, 0u, &pst) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(std::memcmp(&pst, pst_saved, sizeof(pst)) == 0);
        s1_op[0] = saved0;
    }
    {
        std::vector<uint8_t> short_ss(tight_s1 + 16u, 0xA5u);
        FUZZ_CHECK(serval_fountain_decode_plan_decode_stripe(
                       plan.ptr, S1, s1_ptrs.data(), s1_lens.data(), pkt_cnt,
                       s1_op.data(), K, shared_pool.ptr, short_ss.data() + 1u, tight_s1 - 1u,
                       &pst) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
        FUZZ_CHECK(std::memcmp(&pst, pst_saved, sizeof(pst)) == 0);
        check_all_filled(short_ss.data(), short_ss.size(), 0xA5u);
        check_all_filled(s1_out.data(), s1_out.size(), 0x5Au);
    }

    std::vector<uint8_t> sc1_mem(tight_s1 + skew, 0xCCu);
    void* sc1_p = fdp.ConsumeBool() ? static_cast<void*>(sc1_mem.data() + skew) : nullptr;
    FUZZ_CHECK(serval_fountain_decode_plan_decode_stripe(
                   plan.ptr, S1, s1_ptrs.data(), fdp.ConsumeBool() ? s1_lens.data() : nullptr,
                   pkt_cnt, s1_op.data(), K, shared_pool.ptr, sc1_p,
                   (sc1_p != nullptr) ? tight_s1 : 0u, &pst) == SERVAL_STATUS_OK);
    check_plan_stats(pst);
    for (uint32_t i = 0u; i < K; ++i) {
        if (s1_op[i] != nullptr) {
            FUZZ_CHECK(std::memcmp(s1_op[i], s1_truth.data() + static_cast<size_t>(i) * S1, S1) == 0);
        }
    }

    // Stripe 2: contiguous-form decode_stripe_contiguous with DIFFERENT S2 & custom strides!
    std::vector<uint8_t> s2_truth, s2_reps;
    std::vector<const uint8_t*> s2_ptrs;
    std::vector<size_t> s2_lens;
    size_t s2_mw = 0u;
    build_stripe(S2, seed ^ 0x2222ull, s2_truth, s2_reps, s2_ptrs, s2_lens, s2_mw);

    const size_t in_st = s2_mw + fdp.ConsumeIntegralInRange<size_t>(0u, 8u);
    const size_t out_st = S2 + fdp.ConsumeIntegralInRange<size_t>(0u, 8u);
    std::vector<uint8_t> in_contig(static_cast<size_t>(pkt_cnt) * in_st, 0xEEu);
    for (uint32_t i = 0u; i < pkt_cnt; ++i) {
        std::memcpy(in_contig.data() + static_cast<size_t>(i) * in_st, s2_ptrs[i], s2_lens[i]);
    }
    std::vector<uint8_t> out_contig(static_cast<size_t>(K) * out_st, 0x5Au);
    std::vector<uint8_t> sc2_mem(tight_s2 + skew, 0xCCu);
    void* sc2_p = fdp.ConsumeBool() ? static_cast<void*>(sc2_mem.data() + skew) : nullptr;
    serval_fountain_decode_stats_t pst2{};
    std::memset(&pst2, 0xA5, sizeof(pst2));
    FUZZ_CHECK(serval_fountain_decode_plan_decode_stripe_contiguous(
                   plan.ptr, S2, in_contig.data(), in_contig.size(), in_st,
                   fdp.ConsumeBool() ? s2_lens.data() : nullptr, pkt_cnt,
                   out_contig.data(), out_contig.size(), out_st, shared_pool.ptr,
                   sc2_p, (sc2_p != nullptr) ? tight_s2 : 0u, &pst2) == SERVAL_STATUS_OK);
    check_plan_stats(pst2);
    for (uint32_t i = 0u; i < K; ++i) {
        FUZZ_CHECK(std::memcmp(out_contig.data() + static_cast<size_t>(i) * out_st,
                               s2_truth.data() + static_cast<size_t>(i) * S2, S2) == 0);
    }

    // Sampled 2-thread real std::thread lock-free concurrent decode_stripe on SAME const plan!
    if (fdp.remaining_bytes() > 0u && (fdp.ConsumeIntegral<uint8_t>() & 0x07u) == 0u) {
        const size_t sc_t1 = serval_fountain_decode_plan_plan_stripe_scratch_bytes(plan.ptr, S1, 1u);
        const size_t sc_t2 = serval_fountain_decode_plan_plan_stripe_scratch_bytes(plan.ptr, S2, 1u);
        std::vector<uint8_t> o1(static_cast<size_t>(K) * S1, 0u);
        std::vector<uint8_t> o2(static_cast<size_t>(K) * S2, 0u);
        std::vector<uint8_t*> op1(K), op2(K);
        for (uint32_t i = 0u; i < K; ++i) {
            op1[i] = o1.data() + static_cast<size_t>(i) * S1;
            op2[i] = o2.data() + static_cast<size_t>(i) * S2;
        }
        const serval_fountain_decode_plan_t* cplan = plan.ptr;
        std::thread th0([&]() {
            std::vector<uint8_t> sc(sc_t1 + 3u, 0xCCu);
            FUZZ_CHECK(serval_fountain_decode_plan_decode_stripe(
                           cplan, S1, s1_ptrs.data(), s1_lens.data(), pkt_cnt,
                           op1.data(), K, nullptr, sc.data() + 3u, sc_t1, nullptr) ==
                       SERVAL_STATUS_OK);
        });
        std::thread th1([&]() {
            std::vector<uint8_t> sc(sc_t2 + 5u, 0xCCu);
            FUZZ_CHECK(serval_fountain_decode_plan_decode_stripe(
                           cplan, S2, s2_ptrs.data(), s2_lens.data(), pkt_cnt,
                           op2.data(), K, nullptr, sc.data() + 5u, sc_t2, nullptr) ==
                       SERVAL_STATUS_OK);
        });
        th0.join();
        th1.join();
        FUZZ_CHECK(o1 == s1_truth && o2 == s2_truth);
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
    const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
    if (mode == 0u) {
        fuzz_c_helpers_and_headers(fdp);
    } else if (mode == 1u) {
        fuzz_c_mode1(fdp);
    } else if (mode == 2u) {
        fuzz_c_mode2(fdp);
    } else {
        fuzz_c_wave_d(fdp);
    }
    return 0;
}
