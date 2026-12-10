// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: C99 ABI (include/serval/serval_c.h) end-to-end & adversarial.
// Covers:
//   - Version/status/tier/ISA introspection & pure Mode 1 / Mode 2 helper parity
//   - Mode 1 & Mode 2 header serdes (null, short, overlap, invalid fields, C++20 identity)
//   - Mode 1 C API encoder/decoder (streaming, bulk, contiguous, repair batch/set,
//     decode_block, reset, accessors) + bit-exact C ABI <-> C++20 wire identity
//   - Mode 2 C API stream encoder/decoder (emit_repair, batch, contiguous, callback,
//     pop_recovered, copy_source_packet, stats, re-entrancy guards) + C++20 wire identity
//   - Adversarial null/invalid-enum/short/overlap inputs verifying zero leaks/crashes/UB

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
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

// ----------------------------------------------------------------------------
// 1. Introspection, Pure Helpers & Header Serdes (C ABI <-> C++20 Identity)
// ----------------------------------------------------------------------------
void fuzz_c_helpers_and_headers(FuzzedDataProvider& fdp) noexcept {
    FUZZ_CHECK(serval_abi_version() == SERVAL_C_ABI_VERSION);
    FUZZ_CHECK(serval_version_string() != nullptr);
    FUZZ_CHECK(std::strcmp(serval_version_string(), serval::version_string()) == 0);
    FUZZ_CHECK(serval_active_isa_name() != nullptr);
    FUZZ_CHECK(serval_host_max_isa_name() != nullptr);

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

    // Mode 1 16 B Header Serdes vs C++20
    {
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

        // Null / short / overlap checks
        FUZZ_CHECK(serval_fountain_header_serialize(nullptr, cbuf.data(), 16u) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_header_serialize(&ch, nullptr, 16u) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_header_serialize(&ch, cbuf.data(), 15u) ==
                   SERVAL_STATUS_INVALID_SIZE);
        FUZZ_CHECK(serval_fountain_header_serialize(
                       &ch, reinterpret_cast<uint8_t*>(&ch), sizeof(ch)) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_header_deserialize(nullptr, 16u, &ch) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_fountain_header_deserialize(cbuf.data(), 15u, &ch) ==
                   SERVAL_STATUS_INVALID_SIZE);
    }

    // Mode 2 32 B RepairHeader Serdes vs C++20
    {
        const std::vector<uint8_t> raw = fdp.ConsumeBytes<uint8_t>(36u);
        serval_stream_repair_header_t ch{};
        serval::RepairHeader cpph{};
        const serval_status_t cst = serval_stream_repair_header_deserialize(
            raw.empty() ? nullptr : raw.data(), raw.size(), &ch);
        const serval::Status cppst = serval::RepairHeader::deserialize(
            raw.empty() ? serval::ConstByteSpan{} : serval::ConstByteSpan{raw.data(), raw.size()},
            cpph);
        FUZZ_CHECK(cst == static_cast<serval_status_t>(cppst));
        if (cst == SERVAL_STATUS_OK) {
            FUZZ_CHECK(ch.win_start == cpph.win_start &&
                       ch.win_end_exclusive == cpph.win_end_exclusive &&
                       ch.repair_seq == cpph.repair_seq &&
                       ch.repair_coord == cpph.repair_coord &&
                       ch.flags == cpph.flags &&
                       ch.reserved == cpph.reserved);
            std::array<uint8_t, 32u> cb{};
            std::array<uint8_t, 32u> cppb{};
            FUZZ_CHECK(serval_stream_repair_header_serialize(&ch, cb.data(), cb.size()) ==
                       SERVAL_STATUS_OK);
            FUZZ_CHECK(cpph.serialize(serval::ByteSpan{cppb.data(), cppb.size()}) ==
                       serval::Status::Ok);
            FUZZ_CHECK(std::memcmp(cb.data(), cppb.data(), 32u) == 0);
        }
        // Overlap check
        FUZZ_CHECK(serval_stream_repair_header_serialize(
                       &ch, reinterpret_cast<uint8_t*>(&ch), sizeof(ch)) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
    }
}

// ----------------------------------------------------------------------------
// 2. Mode 1 C ABI End-to-End + C++20 Wire Identity + Adversarial
// ----------------------------------------------------------------------------
void fuzz_c_mode1(FuzzedDataProvider& fdp) noexcept {
    // NULL-handle safety checks
    FUZZ_CHECK(serval_fountain_encoder_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_fountain_decoder_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_fountain_encoder_source_count(nullptr) == 0u);
    FUZZ_CHECK(serval_fountain_encoder_base_tier(nullptr) == SERVAL_TIER_INVALID);
    FUZZ_CHECK(serval_fountain_decoder_can_decode(nullptr) == 0);
    FUZZ_CHECK(serval_fountain_decoder_active_tier(nullptr) == SERVAL_TIER_INVALID);
    FUZZ_CHECK(serval_fountain_decoder_last_stats(nullptr, nullptr) ==
               SERVAL_STATUS_INVALID_ARGUMENT);

    // Invalid creation parameters -> clean error & *out = NULL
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
        FUZZ_CHECK(serval_fountain_encoder_create(0u, 64u, nullptr, &enc) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(enc == nullptr);
        auto* dec = reinterpret_cast<serval_fountain_decoder_t*>(sentinel_slot);
        const serval_status_t d_st = serval_fountain_decoder_create(4u, 0u, nullptr, &dec);
        FUZZ_CHECK(d_st == SERVAL_STATUS_INVALID_SIZE || d_st == SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(dec == nullptr);
    }

    const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 128u);
    const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 512u);
    const size_t max_wire = serval_fountain_max_repair_wire_bytes(S);
    const uint32_t max_r = serval_fountain_max_repair_count(K);

    serval_fountain_config_t cfg{};
    serval_fountain_config_default(&cfg);
    cfg.direct_cauchy_max_erasures =
        fdp.ConsumeBool() ? SERVAL_FOUNTAIN_AUTO_THRESHOLD : fdp.ConsumeIntegralInRange<uint32_t>(0u, 16u);
    cfg.residual_fastpath_max_erasures =
        fdp.ConsumeBool() ? SERVAL_FOUNTAIN_AUTO_THRESHOLD : fdp.ConsumeIntegralInRange<uint32_t>(0u, 16u);
    cfg.dense_block_min_packets = fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
    cfg.sparse_direct_max_count = fdp.ConsumeIntegralInRange<uint32_t>(0u, 16u);
    cfg.single_emit_cache_rows = fdp.ConsumeIntegralInRange<uint32_t>(0u, 32u);
    // Exercise private per-handle worker pool occasionally without destroying exec/s.
    cfg.num_threads = ((fdp.ConsumeIntegral<uint8_t>() & 0x3Fu) == 0u) ? 2u : 1u;

    FountainEncGuard c_enc;
    FUZZ_CHECK(serval_fountain_encoder_create(K, S, &cfg, &c_enc.ptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(c_enc.ptr != nullptr);
    FUZZ_CHECK(serval_fountain_encoder_source_count(c_enc.ptr) == K);
    FUZZ_CHECK(serval_fountain_encoder_packet_bytes(c_enc.ptr) == S);
    FUZZ_CHECK(serval_fountain_encoder_num_threads(c_enc.ptr) == cfg.num_threads);

    // Transactional reset with bad args MUST preserve initialized state.
    FUZZ_CHECK(serval_fountain_encoder_reset(c_enc.ptr, 0u, S, nullptr) ==
               SERVAL_STATUS_INVALID_ARGUMENT);
    FUZZ_CHECK(serval_fountain_encoder_source_count(c_enc.ptr) == K);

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

    // Encode via C ABI (choose streaming vs bulk vs contiguous).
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
    serval::Workspace cpp_scr(serval::FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
    serval::FountainEncoder cpp_enc;
    FUZZ_CHECK(cpp_enc.reset(K, S, cpp_ws, cpp_cfg) == serval::Status::Ok);
    FUZZ_CHECK(cpp_enc.encode_block(src_ptrs.data()) == serval::Status::Ok);

    // Choose loss count & distinct repair indices.
    const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(0u, K);
    const uint32_t total_r = std::max<uint32_t>(e0, 1u);
    const uint32_t base_r = fdp.ConsumeIntegralInRange<uint32_t>(
        0u, (max_r > total_r) ? (max_r - total_r) : 0u);
    std::vector<uint32_t> r_idx(total_r);
    const bool contig_r = fdp.ConsumeBool();
    for (uint32_t i = 0u; i < total_r; ++i) {
        r_idx[i] = contig_r ? (base_r + i)
                            : ((base_r + i * 7u) % max_r);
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

    const uint8_t emit_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 4u);
    if (emit_mode == 0u) {
        for (uint32_t i = 0u; i < total_r; ++i) {
            FUZZ_CHECK(serval_fountain_encoder_emit_repair(
                           c_enc.ptr, r_idx[i], r_ptrs[i], max_wire, &r_written[i]) ==
                       SERVAL_STATUS_OK);
        }
    } else if (emit_mode == 1u && contig_r) {
        FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch(
                       c_enc.ptr, r_idx[0], total_r, r_ptrs.data(), r_caps.data(), r_written.data()) ==
                   SERVAL_STATUS_OK);
    } else if (emit_mode == 2u && contig_r) {
        FUZZ_CHECK(serval_fountain_encoder_emit_repair_batch_contiguous(
                       c_enc.ptr,
                       r_idx[0],
                       total_r,
                       r_storage.data(),
                       r_storage.size(),
                       r_stride,
                       r_written.data()) == SERVAL_STATUS_OK);
    } else if (emit_mode == 3u) {
        FUZZ_CHECK(serval_fountain_encoder_emit_repair_set(
                       c_enc.ptr, r_idx.data(), total_r, r_ptrs.data(), r_caps.data(), r_written.data()) ==
                   SERVAL_STATUS_OK);
    } else {
        FUZZ_CHECK(serval_fountain_encoder_emit_repair_set_contiguous(
                       c_enc.ptr,
                       r_idx.data(),
                       total_r,
                       r_storage.data(),
                       r_storage.size(),
                       r_stride,
                       r_written.data()) == SERVAL_STATUS_OK);
    }

    // Verify C ABI <-> C++20 wire identity on sampled repairs!
    {
        const uint32_t check_n = std::min<uint32_t>(total_r, 4u);
        std::vector<uint8_t> cpp_rep(max_wire, 0u);
        for (uint32_t i = 0u; i < check_n; ++i) {
            size_t cpp_w = 0u;
            FUZZ_CHECK(cpp_enc.emit_repair(
                           r_idx[i], serval::ByteSpan{cpp_rep.data(), cpp_rep.size()}, cpp_scr, &cpp_w) ==
                       serval::Status::Ok);
            FUZZ_CHECK(r_written[i] == cpp_w);
            FUZZ_CHECK(std::memcmp(r_ptrs[i], cpp_rep.data(), cpp_w) == 0);
        }
    }

    // Decode via C ABI (stateful decode / decode_contiguous OR one-shot decode_block / contiguous).
    FountainDecGuard c_dec;
    FUZZ_CHECK(serval_fountain_decoder_create(K, S, &cfg, &c_dec.ptr) == SERVAL_STATUS_OK);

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

    const uint8_t dec_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
    if (dec_mode == 0u || dec_mode == 1u) {
        for (size_t i = 0u; i < rx_ids.size(); ++i) {
            FUZZ_CHECK(serval_fountain_decoder_add_packet(
                           c_dec.ptr, rx_ids[i], rx_ptrs[i], rx_lens[i]) == SERVAL_STATUS_OK);
        }
        FUZZ_CHECK(serval_fountain_decoder_can_decode(c_dec.ptr) == 1);
        if (dec_mode == 0u) {
            FUZZ_CHECK(serval_fountain_decoder_decode(c_dec.ptr, out_ptrs.data(), K) ==
                       SERVAL_STATUS_OK);
        } else {
            FUZZ_CHECK(serval_fountain_decoder_decode_contiguous(
                           c_dec.ptr, out_contig.data(), out_contig.size(), out_stride) ==
                       SERVAL_STATUS_OK);
        }
    } else if (dec_mode == 2u) {
        FUZZ_CHECK(serval_fountain_decoder_decode_block(
                       c_dec.ptr,
                       rx_ids.data(),
                       rx_ptrs.data(),
                       fdp.ConsumeBool() ? rx_lens.data() : nullptr,
                       static_cast<uint32_t>(rx_ids.size()),
                       out_ptrs.data(),
                       K) == SERVAL_STATUS_OK);
    } else {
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
    }

    for (uint32_t i = 0u; i < K; ++i) {
        FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
    }
    serval_fountain_decode_stats_t st{};
    FUZZ_CHECK(serval_fountain_decoder_last_stats(c_dec.ptr, &st) == SERVAL_STATUS_OK);
    FUZZ_CHECK(st.k == K && st.lost_source_count == e0 && st.reserved == 0u);
    FUZZ_CHECK(serval_fountain_decoder_last_regime(c_dec.ptr) == st.regime);

    // Adversarial: out_count mismatch & short cap check
    FUZZ_CHECK(serval_fountain_decoder_decode(c_dec.ptr, out_ptrs.data(), K + 1u) ==
               SERVAL_STATUS_INVALID_SIZE);
    FUZZ_CHECK(serval_fountain_encoder_emit_repair(c_enc.ptr, 0u, r_ptrs[0], 0u, nullptr) ==
               SERVAL_STATUS_INVALID_SIZE);
}

// ----------------------------------------------------------------------------
// 3. Mode 2 C ABI End-to-End + C++20 Wire Identity + Re-Entrancy + Adversarial
// ----------------------------------------------------------------------------
struct CStreamCbCtx {
    serval_stream_decoder_t* dec = nullptr;
    uint64_t seq_base = 0u;
    size_t S = 0u;
    const std::vector<uint8_t>* truth = nullptr;
    size_t truth_count = 0u;
    bool test_reentrancy = false;
    uint64_t fires = 0u;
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

    if (ctx->test_reentrancy) {
        FUZZ_CHECK(serval_stream_decoder_destroy(ctx->dec) == SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_stream_decoder_reset(ctx->dec, nullptr, nullptr, nullptr) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        FUZZ_CHECK(serval_stream_decoder_add_source_packet(ctx->dec, seq, data, packet_bytes) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        uint64_t ps = 0u;
        FUZZ_CHECK(serval_stream_decoder_pop_recovered(ctx->dec, &ps, nullptr, 0u, nullptr) ==
                   SERVAL_STATUS_INVALID_ARGUMENT);
        // Permitted read-only queries inside callback:
        FUZZ_CHECK(serval_stream_decoder_has_source_packet(ctx->dec, seq) == 1);
    }
}

void fuzz_c_mode2(FuzzedDataProvider& fdp) noexcept {
    // NULL-handle & invalid-config checks
    FUZZ_CHECK(serval_stream_encoder_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_decoder_destroy(nullptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_encoder_packet_bytes(nullptr) == 0u);
    FUZZ_CHECK(serval_stream_decoder_recovered_count(nullptr) == 0u);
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
    c_cfg.window_size = fdp.ConsumeIntegralInRange<uint32_t>(16u, 128u);
    c_cfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(1u, 256u);
    c_cfg.parity_field = fdp.ConsumeBool() ? SERVAL_STREAM_PARITY_GF16 : SERVAL_STREAM_PARITY_GF32;
    c_cfg.chunk_schedule =
        fdp.ConsumeBool() ? SERVAL_STREAM_CHUNK_FLAT256 : SERVAL_STREAM_CHUNK_DYADIC_RAMP;
    static constexpr uint32_t kChunks[] = {16u, 32u, 64u, 128u, 256u};
    c_cfg.max_chunk_size = fdp.PickValueInArray(kChunks);
    c_cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
    c_cfg.decoder_history_windows = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    c_cfg.decoder_max_active_repairs = 0u;
    c_cfg.num_threads = ((fdp.ConsumeIntegral<uint8_t>() & 0x3Fu) == 0u) ? 2u : 1u;

    const size_t S = c_cfg.packet_bytes;
    const size_t wire_bytes = serval_stream_repair_wire_bytes(S, c_cfg.parity_field);
    FUZZ_CHECK(wire_bytes > 0u);

    StreamEncGuard c_enc;
    StreamDecGuard c_dec;
    FUZZ_CHECK(serval_stream_encoder_create(&c_cfg, &c_enc.ptr) == SERVAL_STATUS_OK);
    FUZZ_CHECK(serval_stream_encoder_repair_wire_bytes(c_enc.ptr) == wire_bytes);

    constexpr size_t kMaxSrc = 64u;
    std::vector<uint8_t> truth(kMaxSrc * S);
    const uint64_t seq_base = fdp.ConsumeBool() ? 0ull : ((uint64_t{1u} << 32u) - 8ull);
    CStreamCbCtx cb_ctx{nullptr, seq_base, S, &truth, 0u, fdp.ConsumeBool(), 0u};

    FUZZ_CHECK(serval_stream_decoder_create(
                   &c_cfg, &c_stream_on_recover, &cb_ctx, &c_dec.ptr) == SERVAL_STATUS_OK);
    cb_ctx.dec = c_dec.ptr;
    FUZZ_CHECK(serval_stream_decoder_repair_wire_bytes(c_dec.ptr) == wire_bytes);

    // Parallel C++20 StreamEncoder for exact wire identity!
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
            // Single repair emit + C ABI <-> C++20 wire identity + feed decoder!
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

            FUZZ_CHECK(serval_stream_decoder_add_repair_packet(
                           c_dec.ptr, &c_hdr, c_rep.data(), c_rep.size()) == SERVAL_STATUS_OK);
        } else if (act == 4u && serval_stream_encoder_active_window_count(c_enc.ptr) > 0u) {
            // Contiguous batch emit + batch ingest + C++20 identity!
            const uint32_t bn = fdp.ConsumeIntegralInRange<uint32_t>(1u, 6u);
            std::vector<uint8_t> c_buf(static_cast<size_t>(bn) * wire_bytes, 0u);
            std::vector<serval_stream_repair_header_t> c_hdrs(bn);
            FUZZ_CHECK(serval_stream_encoder_emit_repair_batch_contiguous(
                           c_enc.ptr, bn, c_buf.data(), c_buf.size(), 0u, c_hdrs.data()) ==
                       SERVAL_STATUS_OK);

            std::vector<uint8_t> cpp_buf(static_cast<size_t>(bn) * wire_bytes, 0u);
            std::vector<uint8_t*> cpp_ptrs(bn);
            std::vector<serval::RepairHeader> cpp_hdrs(bn);
            for (uint32_t i = 0u; i < bn; ++i) {
                cpp_ptrs[i] = cpp_buf.data() + static_cast<size_t>(i) * wire_bytes;
            }
            FUZZ_CHECK(cpp_enc.emit_repair_batch(bn, cpp_ptrs.data(), cpp_hdrs.data(), cpp_scr) ==
                       serval::Status::Ok);
            FUZZ_CHECK(std::memcmp(c_buf.data(), cpp_buf.data(), c_buf.size()) == 0);

            if (fdp.ConsumeBool()) {
                FUZZ_CHECK(serval_stream_decoder_add_repair_batch_contiguous(
                               c_dec.ptr, c_hdrs.data(), c_buf.data(), c_buf.size(), 0u, bn) ==
                           SERVAL_STATUS_OK);
            } else {
                std::vector<const uint8_t*> cptrs(bn);
                for (uint32_t i = 0u; i < bn; ++i) {
                    cptrs[i] = c_buf.data() + static_cast<size_t>(i) * wire_bytes;
                }
                FUZZ_CHECK(serval_stream_decoder_add_repair_batch(
                               c_dec.ptr, c_hdrs.data(), cptrs.data(), nullptr, bn) ==
                           SERVAL_STATUS_OK);
            }
        } else {
            // Advance window on both encoders identically & poll FIFO.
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
            }
        }
    }

    // Drain FIFO & verify stats + adversarial short/overlap pop & corrupted repair rejection.
    uint64_t pseq = 0u;
    size_t pw = 0u;
    if (serval_stream_decoder_recovered_count(c_dec.ptr) > 0u) {
        // Short buffer & overlap checks MUST reject WITHOUT losing the queued packet!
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
    }
    FUZZ_CHECK(serval_stream_decoder_pop_recovered(c_dec.ptr, &pseq, pop_buf.data(), S, &pw) ==
               SERVAL_STATUS_NEED_MORE_PACKETS);
    FUZZ_CHECK(pw == 0u);

    serval_stream_decoder_stats_t dstats{};
    FUZZ_CHECK(serval_stream_decoder_stats(c_dec.ptr, &dstats) == SERVAL_STATUS_OK);

    // Clear the ground-truth callback BEFORE feeding adversarial corrupted repair data so
    // a structurally valid corrupted repair cannot trigger ground-truth checks inside the callback.
    FUZZ_CHECK(serval_stream_decoder_set_recover_callback(c_dec.ptr, nullptr, nullptr) ==
               SERVAL_STATUS_OK);

    // Feed an adversarial corrupted repair header into C stream decoder.
    serval_stream_repair_header_t bad_hdr{};
    bad_hdr.win_start = fdp.ConsumeIntegral<uint64_t>();
    bad_hdr.win_end_exclusive = fdp.ConsumeIntegral<uint64_t>();
    bad_hdr.repair_coord = fdp.ConsumeIntegral<uint32_t>();
    bad_hdr.flags = fdp.ConsumeIntegral<uint16_t>();
    bad_hdr.reserved = fdp.ConsumeIntegral<uint16_t>();
    std::vector<uint8_t> junk(wire_bytes, 0x33u);
    (void)serval_stream_decoder_add_repair_packet(c_dec.ptr, &bad_hdr, junk.data(), junk.size());

    // Verify transactional reset(cfg == NULL).
    FUZZ_CHECK(serval_stream_decoder_reset(c_dec.ptr, nullptr, nullptr, nullptr) ==
               SERVAL_STATUS_OK);
}

void maybe_apply_startup_isa_override() noexcept {
    const char* env = std::getenv("SERVAL_FUZZ_ISA");
    if (env == nullptr || env[0] == '\0') {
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
    const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
    if (mode == 0u) {
        fuzz_c_helpers_and_headers(fdp);
    } else if (mode == 1u) {
        fuzz_c_mode1(fdp);
    } else {
        fuzz_c_mode2(fdp);
    }
    return 0;
}
