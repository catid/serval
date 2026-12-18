// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// LibFuzzer target for Serval v2 Streaming C99 API (SERVAL_WIRE_V2_STREAM_R4 Mode 2A/2B
// & SERVAL_WIRE_V2_STREAM_T32 67-byte 1-byte variable-length marker codec).

#include "serval/serval_c.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

namespace {

struct FuzzReader {
    const uint8_t* ptr;
    size_t rem;

    uint8_t u8() noexcept {
        if (rem == 0u) {
            return 0u;
        }
        const uint8_t v = *ptr++;
        --rem;
        return v;
    }

    uint16_t u16() noexcept {
        const uint16_t lo = u8();
        const uint16_t hi = u8();
        return static_cast<uint16_t>(lo | (hi << 8u));
    }

    void bytes(uint8_t* out, size_t n) noexcept {
        const size_t take = (n < rem) ? n : rem;
        if (take > 0u) {
            std::memcpy(out, ptr, take);
            ptr += take;
            rem -= take;
        }
        if (take < n) {
            std::memset(out + take, 0, n - take);
        }
    }
};

struct AlignedWorkspace {
    void* ptr = nullptr;
    size_t cap = 0u;

    bool ensure(size_t n) noexcept {
        const size_t need = ((n + 63u) / 64u) * 64u;
        if (need <= cap && ptr != nullptr) {
            return true;
        }
        std::free(ptr);
        ptr = nullptr;
        cap = 0u;
        if (posix_memalign(&ptr, 64u, need == 0u ? 64u : need) != 0) {
            ptr = nullptr;
            return false;
        }
        cap = need;
        return true;
    }

    ~AlignedWorkspace() {
        std::free(ptr);
    }
};

void fuzz_r4(FuzzReader& r) noexcept {
    serval_v2_options_t opts{};
    if (serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) != SERVAL_STATUS_OK) {
        std::abort();
    }

    const uint8_t cfg_b = r.u8();
    const uint32_t w_choices[2] = {64u, 128u};
    opts.w = w_choices[cfg_b & 1u];
    const uint32_t s_choices[3] = {4u, 16u, 64u};
    opts.packet_bytes = s_choices[(cfg_b >> 1u) % 3u];
    opts.u_cap = 16u + ((cfg_b >> 3u) & 15u);
    opts.v_max = opts.u_cap + 16u;
    opts.reorder_capacity = 8u;
    opts.pending_capacity = 8u;

    const uint8_t law_sel = r.u8() % 3u;
    if (law_sel == 0u) {
        opts.coding_law = SERVAL_V2_LAW_DEFAULT;
    } else if (law_sel == 1u) {
        opts.coding_law = SERVAL_V2_LAW_R4_D5;
    } else {
        opts.coding_law = SERVAL_V2_LAW_R6_ORTHO;
    }

    const uint8_t flg = r.u8();
    if ((flg & 1u) != 0u) {
        opts.flags |= SERVAL_V2_FLAG_LAZY_FULL_SCAN;
    }
    if ((flg & 2u) != 0u) {
        opts.flags |= SERVAL_V2_FLAG_REF_SHAKE128;
    }
    opts.session_epoch = r.u16();
    r.bytes(opts.code_seed, 32u);
    if ((opts.flags & SERVAL_V2_FLAG_REF_SHAKE128) == 0u) {
        opts.code_seed[0] |= 1u;  // ensure non-zero seed in keyed mode
    }

    size_t esz = 0u, dsz = 0u;
    if (serval_stream_v2_encoder_workspace_bytes(&opts, &esz) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) != SERVAL_STATUS_OK) {
        return;
    }
    if (esz > 1024u * 1024u || dsz > 1024u * 1024u) {
        return;
    }

    static thread_local AlignedWorkspace ews;
    static thread_local AlignedWorkspace dws;
    if (!ews.ensure(esz) || !dws.ensure(dsz)) {
        return;
    }

    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    if (serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) != SERVAL_STATUS_OK) {
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
        return;
    }

    const size_t S = opts.packet_bytes;
    uint64_t next_src_seq = 0u;
    uint64_t next_rep_ord = 0u;
    bool injected_corruption = false;
    std::map<uint64_t, std::vector<uint8_t>> truth;
    std::vector<uint8_t> pkt(S);
    std::vector<uint8_t> wire(S);
    std::vector<uint8_t> rec(S);

    auto drain_dec = [&]() {
        for (uint32_t guard = 0u; guard < 128u; ++guard) {
            uint64_t rseq = 0u;
            size_t rlen = 0u;
            const serval_status_t pst =
                serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rec.data(), S, &rlen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) {
                break;
            }
            if (pst != SERVAL_STATUS_OK) {
                std::abort();
            }
            if (rlen != S) {
                std::abort();
            }
            if (!injected_corruption) {
                const auto it = truth.find(rseq);
                if (it == truth.end() || std::memcmp(it->second.data(), rec.data(), S) != 0) {
                    std::abort();
                }
            }
        }
    };

    const uint32_t ops = 1u + (r.u8() % 96u);
    for (uint32_t op_i = 0u; op_i < ops && r.rem > 0u; ++op_i) {
        const uint8_t kind = r.u8() % 7u;
        if (kind <= 2u) {
            // Add genuine source to encoder (and optionally deliver/drop to decoder).
            r.bytes(pkt.data(), S);
            if (serval_stream_v2_encoder_add_source(enc, next_src_seq, SERVAL_UEP_TIER_HIGH, pkt.data(), S) != SERVAL_STATUS_OK) {
                std::abort();
            }
            truth[next_src_seq] = pkt;
            if ((r.u8() & 3u) != 0u) {
                drain_dec();
                const serval_status_t st =
                    serval_stream_v2_decoder_add_source(dec, next_src_seq, SERVAL_UEP_TIER_HIGH, pkt.data(), S);
                if (st == SERVAL_STATUS_NEED_DRAIN) {
                    drain_dec();
                    (void)serval_stream_v2_decoder_add_source(dec, next_src_seq, SERVAL_UEP_TIER_HIGH, pkt.data(), S);
                }
            }
            ++next_src_seq;
        } else if (kind == 3u) {
            // Emit genuine repair and deliver (possibly mutated!).
            size_t wr = 0u;
            if (serval_stream_v2_encoder_emit_repair(enc, next_rep_ord, wire.data(), S, &wr) ==
                SERVAL_STATUS_OK) {
                if (next_src_seq > 0u) {
                    uint64_t newest = next_src_seq - 1u;
                    const uint8_t mut = r.u8();
                    if ((mut & 15u) == 0u) {
                        wire[mut % S] ^= 0x5Au;
                        injected_corruption = true;
                    }
                    drain_dec();
                    const serval_status_t st =
                        serval_stream_v2_decoder_add_repair(dec, next_rep_ord, newest, wire.data(), S);
                    if (st == SERVAL_STATUS_NEED_DRAIN) {
                        drain_dec();
                        (void)serval_stream_v2_decoder_add_repair(dec, next_rep_ord, newest, wire.data(), S);
                    }
                    drain_dec();
                }
                ++next_rep_ord;
            }
        } else if (kind == 4u) {
            // Arbitrary out-of-order/duplicate/corrupted repair probe.
            const uint64_t ro = r.u16();
            const uint64_t ns = (next_src_seq > 0u) ? (r.u16() % (next_src_seq + 8u)) : r.u8();
            r.bytes(wire.data(), S);
            injected_corruption = true;
            drain_dec();
            (void)serval_stream_v2_decoder_add_repair(dec, ro, ns, wire.data(), S);
            drain_dec();
        } else if (kind == 5u) {
            // Late / duplicate source delivery.
            if (!truth.empty()) {
                const uint64_t pick = r.u16() % next_src_seq;
                const auto it = truth.find(pick);
                if (it != truth.end()) {
                    drain_dec();
                    (void)serval_stream_v2_decoder_add_source(dec, pick, SERVAL_UEP_TIER_HIGH, it->second.data(), S);
                    drain_dec();
                }
            }
        } else {
            // Transactional reset!
            const uint64_t ep = r.u16();
            if (serval_stream_v2_encoder_reset(enc, ep) != SERVAL_STATUS_OK ||
                serval_stream_v2_decoder_reset(dec, ep) != SERVAL_STATUS_OK) {
                std::abort();
            }
            next_src_seq = 0u;
            next_rep_ord = 0u;
            injected_corruption = false;
            truth.clear();
        }
    }

    drain_dec();
    serval_stream_v2_encoder_destroy(enc);
    serval_stream_v2_decoder_destroy(dec);
}

void fuzz_t32(FuzzReader& r) noexcept {
    serval_v2_options_t opts{};
    if (serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) != SERVAL_STATUS_OK) {
        std::abort();
    }
    const uint8_t cfg_b = r.u8();
    opts.w = ((cfg_b & 1u) != 0u) ? 128u : 64u;
    opts.u_cap = (opts.w == 128u && (cfg_b & 2u) != 0u) ? 64u : 32u;
    opts.v_max = opts.w;
    opts.session_epoch = r.u16();

    size_t esz = 0u, dsz = 0u;
    if (serval_stream_v2_encoder_workspace_bytes(&opts, &esz) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) != SERVAL_STATUS_OK) {
        std::abort();
    }

    static thread_local AlignedWorkspace ews;
    static thread_local AlignedWorkspace dws;
    if (!ews.ensure(esz) || !dws.ensure(dsz)) {
        return;
    }

    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    if (serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) != SERVAL_STATUS_OK) {
        std::abort();
    }

    uint64_t next_src_seq = 0u;
    uint64_t next_rep_ord = r.u8() & 63u;
    bool injected_corruption = false;
    std::map<uint64_t, std::vector<uint8_t>> truth;

    auto drain_dec = [&]() {
        uint8_t rec[64]{};
        for (uint32_t guard = 0u; guard < 128u; ++guard) {
            uint64_t rseq = 0u;
            size_t rlen = 0u;
            const serval_status_t pst =
                serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rec, 64u, &rlen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) {
                break;
            }
            if (pst != SERVAL_STATUS_OK || rlen > 64u) {
                std::abort();
            }
            if (!injected_corruption) {
                const auto it = truth.find(rseq);
                if (it == truth.end() || it->second.size() != rlen) {
                    std::abort();
                }
                if (rlen > 0u && std::memcmp(it->second.data(), rec, rlen) != 0) {
                    std::abort();
                }
            }
        }
    };

    const uint32_t ops = 1u + (r.u8() % 140u);
    for (uint32_t op_i = 0u; op_i < ops && r.rem > 0u; ++op_i) {
        const uint8_t kind = r.u8() % 7u;
        if (kind <= 2u) {
            const size_t len = r.u8() % 65u;
            std::vector<uint8_t> pkt(len);
            if (len > 0u) {
                r.bytes(pkt.data(), len);
            }
            if (serval_stream_v2_encoder_add_source(
                    enc, next_src_seq, SERVAL_UEP_TIER_HIGH, len ? pkt.data() : nullptr, len) != SERVAL_STATUS_OK) {
                std::abort();
            }
            truth[next_src_seq] = pkt;
            if ((r.u8() & 3u) != 0u) {
                (void)serval_stream_v2_decoder_add_source(
                    dec, next_src_seq, SERVAL_UEP_TIER_HIGH, len ? pkt.data() : nullptr, len);
                drain_dec();
            }
            ++next_src_seq;
        } else if (kind == 3u) {
            uint8_t wire[67]{};
            size_t wr = 0u;
            const serval_status_t est =
                serval_stream_v2_encoder_emit_repair(enc, next_rep_ord, wire, 67u, &wr);
            if (est == SERVAL_STATUS_OK && next_src_seq > 0u) {
                const uint64_t newest = next_src_seq - 1u;
                const uint8_t mut = r.u8();
                if ((mut & 15u) == 0u) {
                    wire[mut % 67u] ^= 0x3Cu;
                    injected_corruption = true;
                }
                (void)serval_stream_v2_decoder_add_repair(dec, next_rep_ord, newest, wire, 67u);
                drain_dec();
            }
            ++next_rep_ord;
        } else if (kind == 4u) {
            // Raw fuzzed 67B repair packet (including valid/invalid headers & marker bytes!).
            uint8_t wire[72]{};
            const size_t wlen = (r.u8() & 7u) == 0u ? (r.u8() % 72u) : 67u;
            r.bytes(wire, wlen);
            const uint64_t ro = r.u16();
            const uint64_t ns = (next_src_seq > 0u) ? (r.u16() % (next_src_seq + 4u)) : r.u8();
            if ((r.u8() & 1u) != 0u && wlen == 67u) {
                wire[0] = static_cast<uint8_t>(0x80u | (ro & 0x7Fu));
                wire[1] = static_cast<uint8_t>((ns + 1u) & 0xFFu);
            }
            injected_corruption = true;
            (void)serval_stream_v2_decoder_add_repair(dec, ro, ns, wire, wlen);
            drain_dec();
        } else if (kind == 5u) {
            // Out-of-order late source arrival + retryable small-cap pop probe.
            if (next_src_seq > 0u) {
                const uint64_t pick = r.u16() % next_src_seq;
                const auto it = truth.find(pick);
                if (it != truth.end()) {
                    (void)serval_stream_v2_decoder_add_source(
                        dec, pick, SERVAL_UEP_TIER_HIGH, it->second.empty() ? nullptr : it->second.data(), it->second.size());
                    uint64_t rseq = 0u;
                    uint8_t tiny[4]{};
                    size_t rlen = 0u;
                    (void)serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, tiny, 2u, &rlen);
                    drain_dec();
                }
            }
        } else {
            const uint64_t ep = r.u16();
            if (serval_stream_v2_encoder_reset(enc, ep) != SERVAL_STATUS_OK ||
                serval_stream_v2_decoder_reset(dec, ep) != SERVAL_STATUS_OK) {
                std::abort();
            }
            next_src_seq = 0u;
            next_rep_ord = 0u;
            injected_corruption = false;
            truth.clear();
        }
    }

    drain_dec();
    serval_stream_v2_encoder_destroy(enc);
    serval_stream_v2_decoder_destroy(dec);
}


void fuzz_uep(FuzzReader& r) {
    static AlignedWorkspace enc_ws;
    static AlignedWorkspace dec_ws;

    serval_v2_options_t enc_opts{};
    serval_v2_options_t dec_opts{};
    if (serval_stream_v2_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK ||
        serval_stream_v2_config_default(&dec_opts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK) {
        std::abort();
    }

    static constexpr uint32_t kLaws[6] = {
        SERVAL_V2_LAW_DEFAULT,
        SERVAL_V2_LAW_UEP_2TIER_EGS,
        SERVAL_V2_LAW_UEP_3TIER_EGS,
        SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,
        SERVAL_V2_LAW_UEP_GF16_CAUCHY,
        SERVAL_V2_LAW_UEP_GF8_SR_COHORT,
    };
    const uint32_t law = kLaws[r.u8() % 6u];
    const uint32_t eff_law =
        (law == SERVAL_V2_LAW_DEFAULT) ? static_cast<uint32_t>(SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) : law;
    const bool is_gf8 =
        (eff_law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY || eff_law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT);
    static constexpr uint32_t kWindowsGf32[4] = {16u, 32u, 64u, 128u};
    static constexpr uint32_t kWindowsGf8[4] = {16u, 32u, 64u, 240u};
    const uint32_t w = is_gf8 ? kWindowsGf8[r.u8() % 4u] : kWindowsGf32[r.u8() % 4u];
    const uint32_t s_max = 1u + (r.u16() % 320u);
    const uint64_t epoch = r.u16();
    const uint32_t flags =
        ((r.u8() & 1u) != 0u ? SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK : 0u);
    const uint32_t attempt = (law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT && (r.u8() & 1u) != 0u) ? 6u : 4u;

    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.w = w;
    enc_opts.packet_bytes = s_max;
    enc_opts.coding_law = law;
    enc_opts.flags = flags;
    enc_opts.attempt = attempt;
    enc_opts.session_epoch = epoch;

    dec_opts = enc_opts;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;
    dec_opts.u_cap = 4u + (r.u8() % 29u);
    dec_opts.v_max = std::min<uint32_t>(256u, std::max<uint32_t>(dec_opts.u_cap, w));
    dec_opts.reorder_capacity = r.u8() % 33u;

    size_t enc_need = 0u;
    size_t dec_need = 0u;
    if (serval_stream_v2_encoder_workspace_bytes(&enc_opts, &enc_need) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_workspace_bytes(&dec_opts, &dec_need) != SERVAL_STATUS_OK) {
        return;
    }
    if (!enc_ws.ensure(enc_need) || !dec_ws.ensure(dec_need)) {
        return;
    }

    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    if (serval_stream_v2_encoder_create(&enc_opts, enc_ws.ptr, enc_need, &enc) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_create(&dec_opts, dec_ws.ptr, dec_need, &dec) != SERVAL_STATUS_OK) {
        return;
    }

    struct UepTruth {
        serval_uep_tier_t tier;
        std::vector<uint8_t> data;
    };
    std::map<uint64_t, UepTruth> truth;
    std::map<uint64_t, uint8_t> known_in_dec;
    struct DeferredSrc {
        uint64_t seq;
        serval_uep_tier_t tier;
        std::vector<uint8_t> data;
    };
    std::vector<DeferredSrc> reorder_q;
    uint64_t next_src_seq = 0u;
    uint32_t next_rep_ord = 0u;
    uint64_t dec_frontier = 0u;
    bool has_dec_frontier = false;
    bool injected_corruption = false;

    auto note_dec_known = [&](uint64_t s_seq, bool advances_frontier) {
        known_in_dec[s_seq] = 1u;
        if (advances_frontier && (!has_dec_frontier || s_seq > dec_frontier)) {
            dec_frontier = s_seq;
            has_dec_frontier = true;
        }
    };
    auto note_dec_frontier = [&](uint64_t s_seq) {
        if (!has_dec_frontier || s_seq > dec_frontier) {
            dec_frontier = s_seq;
            has_dec_frontier = true;
        }
    };

    std::vector<uint8_t> pkt(s_max);
    std::vector<uint8_t> wire(s_max + 96u);
    std::vector<uint8_t> out(s_max);

    auto uep_hdr_crc16 = [&](const uint8_t* hdr14, uint64_t sess_ep, uint64_t rep_ord, uint64_t newest_s) -> uint16_t {
        auto step = [](uint16_t crc, const uint8_t* d, size_t n) -> uint16_t {
            for (size_t i = 0u; i < n; ++i) {
                crc ^= static_cast<uint16_t>(d[i]) << 8u;
                for (uint32_t b = 0u; b < 8u; ++b) {
                    crc = ((crc & 0x8000u) != 0u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                                  : static_cast<uint16_t>(crc << 1u);
                }
            }
            return crc;
        };
        auto put_le32 = [](uint8_t* p, uint32_t v) {
            p[0] = static_cast<uint8_t>(v & 0xFFu);
            p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        };
        auto put_le64 = [](uint8_t* p, uint64_t v) {
            for (uint32_t b = 0u; b < 8u; ++b) {
                p[b] = static_cast<uint8_t>((v >> (8u * b)) & 0xFFu);
            }
        };
        uint8_t aux[28]{};
        const uint32_t law32 = eff_law;
        const uint64_t ord31_64 = rep_ord & 0x7FFFFFFFULL;
        put_le32(aux + 0u, law32);
        put_le64(aux + 4u, sess_ep);
        put_le64(aux + 12u, ord31_64);
        put_le64(aux + 20u, newest_s);
        return step(step(0xFFFFu, hdr14, 14u), aux, sizeof(aux));
    };

    auto drain_dec = [&]() {
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = 99u;
        size_t rlen = 0u;
        while (serval_stream_v2_decoder_pop_recovered(
                   dec, &rseq, &rtier, out.data(), out.size(), &rlen) == SERVAL_STATUS_OK) {
            if (rlen > s_max || rtier > SERVAL_UEP_TIER_LOW) {
                std::abort();
            }
            known_in_dec[rseq] = 1u;
            if (!injected_corruption) {
                const auto it = truth.find(rseq);
                if (it == truth.end() || it->second.tier != rtier || it->second.data.size() != rlen ||
                    (rlen > 0u && std::memcmp(it->second.data.data(), out.data(), rlen) != 0)) {
                    std::abort();
                }
            }
        }
    };

    uint64_t cur_epoch = epoch;
    const uint32_t steps = 1u + (r.u8() % 64u);
    for (uint32_t step = 0u; step < steps && r.rem > 0u; ++step) {
        const uint8_t kind = r.u8() % 10u;
        if (kind <= 2u) {
            // Optional bounded forward sequence jump (1..6) on encoder+decoder stream
            if (kind == 2u && next_src_seq > 0u && (r.u8() & 7u) == 0u) {
                const uint32_t jmp = 1u + (r.u8() % 5u);
                for (uint32_t j = 0u; j < jmp; ++j) {
                    const uint64_t jseq = next_src_seq++;
                    const size_t jlen = 1u + (r.u16() % s_max);
                    const serval_uep_tier_t jtier = static_cast<serval_uep_tier_t>(r.u8() % 3u);
                    r.bytes(pkt.data(), jlen);
                    truth[jseq] = UepTruth{jtier, std::vector<uint8_t>(pkt.data(), pkt.data() + jlen)};
                    if (serval_stream_v2_encoder_add_source(enc, jseq, jtier, pkt.data(), jlen) != SERVAL_STATUS_OK) {
                        std::abort();
                    }
                }
            }
            const uint64_t seq = next_src_seq++;
            const size_t len = 1u + (r.u16() % s_max);
            const serval_uep_tier_t tier = static_cast<serval_uep_tier_t>(r.u8() % 3u);
            r.bytes(pkt.data(), len);
            truth[seq] = UepTruth{tier, std::vector<uint8_t>(pkt.data(), pkt.data() + len)};
            if (serval_stream_v2_encoder_add_source(enc, seq, tier, pkt.data(), len) != SERVAL_STATUS_OK) {
                std::abort();
            }
            const uint8_t act = r.u8() & 7u;
            if (act >= 3u) {
                serval_status_t st = serval_stream_v2_decoder_add_source(dec, seq, tier, pkt.data(), len);
                if (st == SERVAL_STATUS_NEED_DRAIN) {
                    drain_dec();
                    st = serval_stream_v2_decoder_add_source(dec, seq, tier, pkt.data(), len);
                }
                if (st == SERVAL_STATUS_OK) note_dec_known(seq, true);
                drain_dec();
            } else if (act == 2u && reorder_q.size() < 8u) {
                // Out-of-order source delivery queue (truth[rseq] invariant preserved!)
                reorder_q.push_back(DeferredSrc{seq, tier, truth[seq].data});
            }
            if (!reorder_q.empty() && (r.u8() & 1u) != 0u) {
                const size_t pick = r.u8() % reorder_q.size();
                const DeferredSrc ds = std::move(reorder_q[pick]);
                reorder_q.erase(reorder_q.begin() + static_cast<std::ptrdiff_t>(pick));
                serval_status_t st = serval_stream_v2_decoder_add_source(dec, ds.seq, ds.tier, ds.data.data(), ds.data.size());
                if (st == SERVAL_STATUS_NEED_DRAIN) {
                    drain_dec();
                    st = serval_stream_v2_decoder_add_source(dec, ds.seq, ds.tier, ds.data.data(), ds.data.size());
                }
                if (st == SERVAL_STATUS_OK) note_dec_known(ds.seq, true);
                drain_dec();
            }
        } else if (kind <= 4u) {
            if (next_src_seq == 0u) continue;
            const uint32_t ord = next_rep_ord++;
            const uint64_t dir = static_cast<uint64_t>(r.u8() & 7u) << 56u;
            const uint64_t cspan = static_cast<uint64_t>(r.u8() % (w + 2u)) << 48u;
            const uint64_t qcap = static_cast<uint64_t>(r.u16() % 380u) << 32u;
            const uint64_t rep_ord = static_cast<uint64_t>(ord) | dir | cspan | qcap;
            size_t wbytes = 0u;
            const serval_status_t est =
                serval_stream_v2_encoder_emit_repair(enc, rep_ord, wire.data(), wire.size(), &wbytes);
            if (est == SERVAL_STATUS_OK && (r.u8() & 7u) != 0u) {
                const uint64_t dec_ord = ((r.u8() & 1u) != 0u) ? rep_ord : (rep_ord & 0x7FFFFFFFULL);
                serval_status_t dst = serval_stream_v2_decoder_add_repair(
                    dec, dec_ord, next_src_seq - 1u, wire.data(), wbytes);
                if (dst == SERVAL_STATUS_NEED_DRAIN) {
                    drain_dec();
                    dst = serval_stream_v2_decoder_add_repair(
                        dec, dec_ord, next_src_seq - 1u, wire.data(), wbytes);
                }
                if (dst == SERVAL_STATUS_OK || dst == SERVAL_STATUS_DEPENDENT_REPAIR) {
                    note_dec_frontier(next_src_seq - 1u);
                }
                drain_dec();
            }
        } else if (kind == 5u) {
            // [R43-P1-3 / R42-P1-6] Run deterministic 2-erasure {m0, m1} corrupted-repair rejection +
            // clean follow-up recovery & delivery check on an isolated clean decoder fixture (with verified
            // step-by-step frontier & prefill admissions so legal W=16, reorder=0 jumps or saturated live
            // pivots never cause a false abort!).
            if (dec_opts.u_cap >= 2u && dec_opts.v_max >= 4u) {
                serval_v2_options_t chk_opts = dec_opts;
                chk_opts.session_epoch = cur_epoch;
                size_t chk_ws_b = 0u;
                if (serval_stream_v2_decoder_workspace_bytes(&chk_opts, &chk_ws_b) != SERVAL_STATUS_OK) {
                    std::abort();
                }
                std::vector<uint8_t> chk_ws(chk_ws_b + 64u, 0u);
                void* chk_ptr = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(chk_ws.data()) + 63u) & ~uintptr_t{63u});
                serval_stream_v2_decoder_t* chk_dec = nullptr;
                if (serval_stream_v2_decoder_create(&chk_opts, chk_ptr, chk_ws_b, &chk_dec) != SERVAL_STATUS_OK) {
                    std::abort();
                }

                // Walk frontier cleanly in <= w steps up to win_base, then prefill [win_base, next_src_seq)
                const uint64_t win_base = (next_src_seq > w) ? (next_src_seq - w) : 0u;
                bool prefill_ok = true;
                for (uint64_t anchor = 0u; anchor < win_base; anchor += w) {
                    const auto it = truth.find(anchor);
                    if (it == truth.end() ||
                        serval_stream_v2_decoder_add_source(
                            chk_dec, anchor, it->second.tier, it->second.data.data(), it->second.data.size()) != SERVAL_STATUS_OK) {
                        prefill_ok = false;
                        break;
                    }
                }
                for (uint64_t ps = win_base; prefill_ok && ps < next_src_seq; ++ps) {
                    const auto it = truth.find(ps);
                    if (it == truth.end() ||
                        serval_stream_v2_decoder_add_source(
                            chk_dec, ps, it->second.tier, it->second.data.data(), it->second.data.size()) != SERVAL_STATUS_OK) {
                        prefill_ok = false;
                        break;
                    }
                }
                if (!prefill_ok) {
                    std::abort();
                }

                const uint64_t m0 = next_src_seq++;
                const uint64_t m1 = next_src_seq++;
                for (uint64_t ms : {m0, m1}) {
                    const size_t mlen = 1u + (r.u16() % s_max);
                    const serval_uep_tier_t mtier = static_cast<serval_uep_tier_t>(r.u8() % 3u);
                    r.bytes(pkt.data(), mlen);
                    truth[ms] = UepTruth{mtier, std::vector<uint8_t>(pkt.data(), pkt.data() + mlen)};
                    if (serval_stream_v2_encoder_add_source(enc, ms, mtier, pkt.data(), mlen) != SERVAL_STATUS_OK) {
                        std::abort();
                    }
                }
                if (eff_law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT) {
                    next_rep_ord = ((next_rep_ord + 11u) / 12u) * 12u;
                } else if (eff_law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) {
                    next_rep_ord = ((next_rep_ord + 14u) / 15u) * 15u;
                }
                const uint64_t r0_ord = static_cast<uint64_t>(next_rep_ord++) | (3ULL << 56u);
                const uint64_t r1_ord = static_cast<uint64_t>(next_rep_ord++) | (3ULL << 56u);
                std::vector<uint8_t> w0_clean(wire.size()), w0_bad(wire.size()), w1_clean(wire.size());
                size_t l0 = 0u, l1 = 0u;
                if (serval_stream_v2_encoder_emit_repair(enc, r0_ord, w0_clean.data(), w0_clean.size(), &l0) !=
                        SERVAL_STATUS_OK ||
                    serval_stream_v2_encoder_emit_repair(enc, r1_ord, w1_clean.data(), w1_clean.size(), &l1) !=
                        SERVAL_STATUS_OK ||
                    l0 <= 16u) {
                    std::abort();
                }

                if (serval_stream_v2_decoder_add_repair(chk_dec, r0_ord, m1, w0_clean.data(), l0) != SERVAL_STATUS_OK) {
                    std::abort();
                }
                w0_bad = w0_clean;
                const size_t body0 = l0 - 16u;
                {
                    const size_t tier_off = is_gf8
                                                ? 18u
                                                : ((eff_law == SERVAL_V2_LAW_UEP_GF16_CAUCHY) ? 17u
                                                                                              : (16u + 2u * (body0 / 4u)));
                    if (tier_off >= l0) std::abort();
                    w0_bad[tier_off] ^= 0xFCu;
                }
                if (serval_stream_v2_decoder_add_repair(chk_dec, r0_ord, m1, w0_bad.data(), l0) !=
                    SERVAL_STATUS_INCONSISTENT_EQUATION) {
                    std::abort();
                }
                uint64_t cseq = 0u;
                serval_uep_tier_t ctier = 99u;
                size_t clen = 0u;
                if (serval_stream_v2_decoder_pop_recovered(chk_dec, &cseq, &ctier, out.data(), out.size(), &clen) !=
                    SERVAL_STATUS_NEED_MORE_PACKETS) {
                    std::abort();
                }
                if (serval_stream_v2_decoder_add_repair(chk_dec, r1_ord, m1, w1_clean.data(), l1) != SERVAL_STATUS_OK) {
                    std::abort();
                }
                uint32_t rec_mask = 0u;
                while (serval_stream_v2_decoder_pop_recovered(
                           chk_dec, &cseq, &ctier, out.data(), out.size(), &clen) == SERVAL_STATUS_OK) {
                    const auto it = truth.find(cseq);
                    if (it == truth.end() || it->second.tier != ctier || it->second.data.size() != clen ||
                        (clen > 0u && std::memcmp(it->second.data.data(), out.data(), clen) != 0)) {
                        std::abort();
                    }
                    if (cseq == m0) rec_mask |= 1u;
                    if (cseq == m1) rec_mask |= 2u;
                }
                if (rec_mask != 3u) {
                    std::abort();
                }
                serval_stream_v2_decoder_destroy(chk_dec);
            }

            // [R43-P2-3] Live-decoder controlled dependent-equation (`n_unk == 0`, `custom_span = 1`) mutation across
            // ALL fields (`GF8`, `GF16`, `GF32`) with guaranteed `INCONSISTENT_EQUATION` rejection & intact shadow oracle!
            if (next_src_seq == 0u) continue;
            const uint64_t ns = next_src_seq - 1u;
            const uint64_t max_jump = static_cast<uint64_t>(w) + 2ULL * dec_opts.reorder_capacity;
            if (!has_dec_frontier || (ns > dec_frontier && (ns - dec_frontier) > max_jump)) {
                uint64_t walk = has_dec_frontier ? dec_frontier : 0u;
                while (walk < ns) {
                    const uint64_t nxt = std::min<uint64_t>(ns, walk + w);
                    const auto it_w = truth.find(nxt);
                    if (it_w == truth.end()) break;
                    serval_status_t wst =
                        serval_stream_v2_decoder_add_source(dec, nxt, it_w->second.tier, it_w->second.data.data(), it_w->second.data.size());
                    if (wst == SERVAL_STATUS_NEED_DRAIN) {
                        drain_dec();
                        wst = serval_stream_v2_decoder_add_source(dec, nxt, it_w->second.tier, it_w->second.data.data(), it_w->second.data.size());
                    }
                    if (wst == SERVAL_STATUS_OK || wst == SERVAL_STATUS_DUPLICATE_PACKET) {
                        note_dec_known(nxt, wst == SERVAL_STATUS_OK);
                    }
                    drain_dec();
                    if (nxt == walk) break;
                    walk = nxt;
                }
            }
            if (known_in_dec.find(ns) == known_in_dec.end()) {
                const auto it_ns = truth.find(ns);
                if (it_ns != truth.end()) {
                    serval_status_t nst =
                        serval_stream_v2_decoder_add_source(dec, ns, it_ns->second.tier, it_ns->second.data.data(), it_ns->second.data.size());
                    if (nst == SERVAL_STATUS_NEED_DRAIN) {
                        drain_dec();
                        nst = serval_stream_v2_decoder_add_source(dec, ns, it_ns->second.tier, it_ns->second.data.data(), it_ns->second.data.size());
                    }
                    if (nst == SERVAL_STATUS_OK || nst == SERVAL_STATUS_DUPLICATE_PACKET) {
                        note_dec_known(ns, nst == SERVAL_STATUS_OK);
                    }
                    drain_dec();
                }
            }
            if (known_in_dec.find(ns) != known_in_dec.end()) {
                if (is_gf8) {
                    next_rep_ord = ((next_rep_ord + 14u) / 15u) * 15u;
                }
                const uint32_t ord = next_rep_ord++;
                // [R44-P2-6] Use custom-span-capable directive 7 (Full, custom_span = 1) and assert emission succeeds!
                const uint64_t rep_ord = static_cast<uint64_t>(ord) | (7ULL << 56u) | (1ULL << 48u);
                size_t wbytes = 0u;
                if (serval_stream_v2_encoder_emit_repair(enc, rep_ord, wire.data(), wire.size(), &wbytes) !=
                        SERVAL_STATUS_OK ||
                    wbytes <= 16u) {
                    std::abort();
                }
                {
                    const uint8_t flip = static_cast<uint8_t>(0x40u | (1u + (r.u8() % 63u)));
                    const size_t body_b = wbytes - 16u;
                    if (s_max <= 254u) {
                        const size_t len_hi_off =
                            is_gf8 ? 17u
                                   : ((eff_law == SERVAL_V2_LAW_UEP_GF16_CAUCHY) ? (16u + (body_b / 2u))
                                                                                 : (16u + (body_b / 4u)));
                        wire[std::min(len_hi_off, wbytes - 1u)] ^= flip;
                    } else {
                        const size_t tier_off =
                            is_gf8 ? 18u
                                   : ((eff_law == SERVAL_V2_LAW_UEP_GF16_CAUCHY) ? 17u : (16u + 2u * (body_b / 4u)));
                        wire[std::min(tier_off, wbytes - 1u)] ^= 0xFCu;
                    }
                    const uint64_t stripped_ord = rep_ord & 0x7FFFFFFFULL;
                    serval_status_t dst =
                        serval_stream_v2_decoder_add_repair(dec, stripped_ord, ns, wire.data(), wbytes);
                    if (dst == SERVAL_STATUS_NEED_DRAIN) {
                        drain_dec();
                        dst = serval_stream_v2_decoder_add_repair(dec, stripped_ord, ns, wire.data(), wbytes);
                    }
                    const serval_status_t exp_live_dst =
                        ((flags & SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK) != 0u)
                            ? SERVAL_STATUS_INCONSISTENT_EQUATION
                            : SERVAL_STATUS_DEPENDENT_REPAIR;
                    if (!injected_corruption && dst != exp_live_dst) {
                        std::abort();
                    }
                    if (!injected_corruption && (flags & SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK) == 0u) {
                        const auto it_ns = truth.find(ns);
                        if (it_ns == truth.end()) std::abort();
                        serval_v2_options_t strict_opts = dec_opts;
                        strict_opts.flags |= SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK;
                        strict_opts.source_id = ns;
                        strict_opts.session_epoch = cur_epoch;
                        size_t s_ws_b = 0u;
                        if (serval_stream_v2_decoder_workspace_bytes(&strict_opts, &s_ws_b) != SERVAL_STATUS_OK) {
                            std::abort();
                        }
                        std::vector<uint8_t> s_ws(s_ws_b + 64u, 0u);
                        void* s_ptr = reinterpret_cast<void*>(
                            (reinterpret_cast<uintptr_t>(s_ws.data()) + 63u) & ~uintptr_t{63u});
                        serval_stream_v2_decoder_t* s_dec = nullptr;
                        if (serval_stream_v2_decoder_create(&strict_opts, s_ptr, s_ws_b, &s_dec) != SERVAL_STATUS_OK) {
                            std::abort();
                        }
                        if (serval_stream_v2_decoder_add_source(
                                s_dec, ns, it_ns->second.tier, it_ns->second.data.data(), it_ns->second.data.size()) != SERVAL_STATUS_OK) {
                            std::abort();
                        }
                        if (serval_stream_v2_decoder_add_repair(
                                s_dec, stripped_ord, ns, wire.data(), wbytes) !=
                            SERVAL_STATUS_INCONSISTENT_EQUATION) {
                            std::abort();
                        }
                        serval_stream_v2_decoder_destroy(s_dec);
                    }
                    drain_dec();

                    for (uint32_t fu = 0u; fu < 2u; ++fu) {
                        const uint64_t clean_ord = static_cast<uint64_t>(next_rep_ord++) | (3ULL << 56u);
                        size_t cw = 0u;
                        if (serval_stream_v2_encoder_emit_repair(enc, clean_ord, wire.data(), wire.size(), &cw) !=
                            SERVAL_STATUS_OK) {
                            std::abort();
                        }
                        serval_status_t cst =
                            serval_stream_v2_decoder_add_repair(dec, clean_ord & 0x7FFFFFFFULL, ns, wire.data(), cw);
                        if (cst == SERVAL_STATUS_NEED_DRAIN) {
                            drain_dec();
                            cst = serval_stream_v2_decoder_add_repair(
                                dec, clean_ord & 0x7FFFFFFFULL, ns, wire.data(), cw);
                        }
                        if (cst == SERVAL_STATUS_OK || cst == SERVAL_STATUS_DEPENDENT_REPAIR) {
                            note_dec_frontier(ns);
                        }
                        drain_dec();
                    }
                }
            }
        } else if (kind == 6u) {
            // [E13] Mutate valid repair header fields AND restamp valid header CRC-16 so parser & RREF
            // reach deep canonical-framing / matrix checks without waiting 65,536 tries for random CRC16!
            if (next_src_seq == 0u) continue;
            const uint32_t ord = next_rep_ord++;
            const uint64_t rep_ord = static_cast<uint64_t>(ord) | (static_cast<uint64_t>(r.u8() & 7u) << 56u);
            size_t wbytes = 0u;
            if (serval_stream_v2_encoder_emit_repair(enc, rep_ord, wire.data(), wire.size(), &wbytes) ==
                    SERVAL_STATUS_OK &&
                wbytes >= 16u) {
                injected_corruption = true;
                const uint8_t hpos = r.u8() % 14u;
                wire[hpos] ^= static_cast<uint8_t>(1u + (r.u8() % 255u));
                const uint64_t ns = next_src_seq - 1u;
                const uint16_t crc = uep_hdr_crc16(wire.data(), cur_epoch, rep_ord, ns);
                wire[14] = static_cast<uint8_t>(crc & 0xFFu);
                wire[15] = static_cast<uint8_t>((crc >> 8u) & 0xFFu);
                (void)serval_stream_v2_decoder_add_repair(dec, rep_ord, ns, wire.data(), wbytes);
                drain_dec();
            }
        } else if (kind == 7u) {
            const size_t wlen = r.u16() % wire.size();
            r.bytes(wire.data(), wlen);
            const uint64_t ro = r.u16() | (static_cast<uint64_t>(r.u8()) << 56u);
            const uint64_t ns = (next_src_seq > 0u) ? (r.u16() % (next_src_seq + 8u)) : r.u16();
            injected_corruption = true;
            (void)serval_stream_v2_decoder_add_repair(dec, ro, ns, wire.data(), wlen);
            drain_dec();
        } else if (kind == 8u) {
            // [P1-8 / C2] Explicit non-mutating illegal jump (> max_jump) AND late packet EXPIRED_UNRECOVERABLE
            // assertions WITHOUT disabling the byte-exact shadow oracle!
            const size_t len = 1u + (r.u16() % s_max);
            const serval_uep_tier_t tier = static_cast<serval_uep_tier_t>(r.u8() % 3u);
            r.bytes(pkt.data(), len);
            const uint64_t max_jump = static_cast<uint64_t>(w) + 2ULL * dec_opts.reorder_capacity;
            const uint64_t illegal_seq = next_src_seq + max_jump + 5ULL + (r.u8() % 64u);
            if (serval_stream_v2_decoder_add_source(dec, illegal_seq, tier, pkt.data(), len) !=
                SERVAL_STATUS_INVALID_ARGUMENT) {
                std::abort();
            }
            const uint64_t keep_span = static_cast<uint64_t>(w) + dec_opts.reorder_capacity;
            if (!injected_corruption && has_dec_frontier && dec_frontier > keep_span) {
                const uint64_t exp_lim = dec_frontier - keep_span;
                for (uint64_t cand = 0u; cand < exp_lim; ++cand) {
                    if (known_in_dec.find(cand) == known_in_dec.end()) {
                        const serval_status_t lst =
                            serval_stream_v2_decoder_add_source(dec, cand, tier, pkt.data(), len);
                        if (lst != SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                            std::abort();
                        }
                        break;
                    }
                }
            }
            drain_dec();
        } else {
            const uint64_t ep = r.u16();
            if (serval_stream_v2_encoder_reset(enc, ep) != SERVAL_STATUS_OK ||
                serval_stream_v2_decoder_reset(dec, ep) != SERVAL_STATUS_OK) {
                std::abort();
            }
            cur_epoch = ep;
            next_src_seq = 0u;
            next_rep_ord = 0u;
            dec_frontier = 0u;
            has_dec_frontier = false;
            injected_corruption = false;
            reorder_q.clear();
            truth.clear();
            known_in_dec.clear();
        }
    }

    drain_dec();
    serval_stream_v2_encoder_destroy(enc);
    serval_stream_v2_decoder_destroy(dec);
}

void fuzz_uep_separate_tier(FuzzReader& r) {
    static AlignedWorkspace enc_ws;
    static AlignedWorkspace dec_ws;

    static constexpr uint32_t kLaws[6] = {
        SERVAL_V2_LAW_DEFAULT,
        SERVAL_V2_LAW_UEP_2TIER_EGS,
        SERVAL_V2_LAW_UEP_3TIER_EGS,
        SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,
        SERVAL_V2_LAW_UEP_GF16_CAUCHY,
        SERVAL_V2_LAW_UEP_GF8_SR_COHORT,
    };
    const uint32_t law = kLaws[r.u8() % 6u];
    serval_v2_options_t enc_opts{};
    if (serval_stream_v2_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK) {
        std::abort();
    }
    enc_opts.coding_law = law;
    const bool is_gf8 =
        (law == SERVAL_V2_LAW_DEFAULT || law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY ||
         law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT);
    static constexpr uint32_t kWindowsGf32[4] = {16u, 32u, 64u, 128u};
    static constexpr uint32_t kWindowsGf8[4] = {16u, 32u, 64u, 240u};
    enc_opts.w = is_gf8 ? kWindowsGf8[r.u8() % 4u] : kWindowsGf32[r.u8() % 4u];
    enc_opts.packet_bytes = 1u + (r.u16() % 320u);
    enc_opts.session_epoch = r.u16();
    if ((r.u8() & 1u) != 0u) {
        enc_opts.flags |= SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK;
    }
    if (law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT && (r.u8() & 1u) != 0u) {
        enc_opts.attempt = 6u;
    }

    serval_v2_options_t dec_opts = enc_opts;
    dec_opts.u_cap = 4u + (r.u8() % 29u);
    dec_opts.v_max = std::min<uint32_t>(256u, std::max<uint32_t>(dec_opts.u_cap, enc_opts.w));
    dec_opts.reorder_capacity = r.u8() % 33u;

    size_t enc_need = 0u, dec_need = 0u, max_wire = 0u;
    if (serval_stream_v2_repair_max_wire_bytes(&enc_opts, &max_wire) != SERVAL_STATUS_OK ||
        serval_stream_v2_encoder_workspace_bytes(&enc_opts, &enc_need) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_workspace_bytes(&dec_opts, &dec_need) != SERVAL_STATUS_OK) {
        return;
    }
    if (!enc_ws.ensure(enc_need) || !dec_ws.ensure(dec_need)) {
        return;
    }

    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    if (serval_stream_v2_encoder_create(&enc_opts, enc_ws.ptr, enc_need, &enc) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_create(&dec_opts, dec_ws.ptr, dec_need, &dec) != SERVAL_STATUS_OK) {
        return;
    }

    struct TruthEntry {
        serval_uep_tier_t tier;
        std::vector<uint8_t> payload;
    };
    std::map<uint64_t, TruthEntry> truth;
    std::vector<uint8_t> wire(max_wire);
    std::vector<uint8_t> out(enc_opts.packet_bytes);
    uint64_t next_seq = 0u;
    uint32_t next_ord = 0u;
    bool injected_corruption = false;

    // PUB-P3-6: Bounded deterministic prefill when W > 64 so typed separate-tier UEP
    // exercises Runs4 and AnchorMask48 descriptors (win_span > 64).
    if (enc_opts.w > 64u && r.rem > 0u && (r.u8() & 1u) != 0u) {
        const uint32_t prefill = 66u + (r.u8() % 32u);
        const uint32_t high_stride = 2u + (r.u8() % 7u);
        const uint32_t drop_mod = 11u + (r.u8() % 13u);
        for (uint32_t p = 0u; p < prefill; ++p) {
            const size_t len = (p % 5u == 0u) ? 0u : (1u + ((p * 19u) % enc_opts.packet_bytes));
            const serval_uep_tier_t tier =
                (p % high_stride == 0u) ? SERVAL_UEP_TIER_HIGH
                                        : ((p % 3u == 0u) ? SERVAL_UEP_TIER_MID : SERVAL_UEP_TIER_LOW);
            std::vector<uint8_t> pkt(len);
            for (size_t i = 0u; i < len; ++i) {
                pkt[i] = static_cast<uint8_t>((p * 29u + i * 7u) ^ 0x5Au);
            }
            const uint8_t* ptr = pkt.empty() ? nullptr : pkt.data();
            if (serval_stream_v2_encoder_add_source(enc, next_seq, tier, ptr, len) != SERVAL_STATUS_OK) {
                std::abort();
            }
            truth[next_seq] = TruthEntry{tier, pkt};
            if ((p % drop_mod) != 0u) {
                (void)serval_stream_v2_decoder_add_source(dec, next_seq, tier, ptr, len);
            }
            ++next_seq;
        }
    }

    const uint32_t steps = 4u + (r.u8() % 40u);
    for (uint32_t step = 0u; step < steps && r.rem > 0u; ++step) {
        const uint8_t op = r.u8() % 4u;
        if (op <= 1u || next_seq == 0u) {
            const size_t len = r.u16() % (enc_opts.packet_bytes + 1u);
            const serval_uep_tier_t tier = static_cast<serval_uep_tier_t>(r.u8() % 3u);
            std::vector<uint8_t> pkt(len);
            for (size_t i = 0u; i < len; ++i) {
                pkt[i] = static_cast<uint8_t>(r.u8() ^ static_cast<uint8_t>(next_seq * 17u + i));
            }
            const uint8_t* ptr = pkt.empty() ? nullptr : pkt.data();
            if (serval_stream_v2_encoder_add_source(enc, next_seq, tier, ptr, len) != SERVAL_STATUS_OK) {
                std::abort();
            }
            truth[next_seq] = TruthEntry{tier, pkt};
            if ((r.u8() & 3u) != 0u) {
                (void)serval_stream_v2_decoder_add_source(dec, next_seq, tier, ptr, len);
            }
            ++next_seq;
        } else if (op == 2u) {
            const serval_uep_directive_t dir = static_cast<serval_uep_directive_t>(r.u8() % 8u);
            const uint8_t cspan = (dir >= 5u) ? static_cast<uint8_t>(1u + (r.u8() % 32u)) : 0u;
            const uint16_t qcap = (dir >= 5u && (r.u8() & 1u) != 0u) ? static_cast<uint16_t>(16u + (r.u8() % 128u)) : 0u;
            size_t wr = 0u;
            uint64_t packed_ord = 0u;
            if (serval_stream_v2_pack_uep_repair_ord(next_ord, dir, cspan, qcap, &packed_ord) == SERVAL_STATUS_OK &&
                serval_stream_v2_encoder_emit_repair(
                    enc, packed_ord, wire.data(), wire.size(), &wr) == SERVAL_STATUS_OK) {
                if ((r.u8() % 16u) == 0u && wr > 0u) {
                    wire[r.u16() % wr] ^= static_cast<uint8_t>(1u + (r.u8() % 255u));
                    injected_corruption = true;
                }
                const uint64_t dec_ord = ((r.u8() & 1u) != 0u) ? packed_ord : static_cast<uint64_t>(next_ord);
                (void)serval_stream_v2_decoder_add_repair(dec, dec_ord, next_seq - 1u, wire.data(), wr);
            }
            ++next_ord;
        }
        while (true) {
            uint64_t rseq = 0u;
            serval_uep_tier_t rtier = 99u;
            size_t rlen = 0u;
            const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(
                dec, &rseq, &rtier, out.data(), out.size(), &rlen);
            if (pst != SERVAL_STATUS_OK) break;
            if (!injected_corruption) {
                auto it = truth.find(rseq);
                if (it == truth.end() || it->second.tier != rtier || it->second.payload.size() != rlen ||
                    (rlen > 0u && std::memcmp(out.data(), it->second.payload.data(), rlen) != 0)) {
                    std::abort();
                }
            }
        }
    }

    serval_uep_decoder_stats_t st_out{};
    if (serval_stream_v2_uep_decoder_stats(dec, &st_out) != SERVAL_STATUS_OK) {
        std::abort();
    }
    serval_stream_v2_encoder_destroy(enc);
    serval_stream_v2_decoder_destroy(dec);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 4u) {
        return 0;
    }
    FuzzReader r{data, size};
    const uint8_t mode = r.u8();
    (void)serval_wire_profile_name(static_cast<serval_wire_profile_t>(mode));
    (void)serval_status_string(static_cast<serval_status_t>(static_cast<int8_t>(r.u8())));
    const uint8_t sub = static_cast<uint8_t>(mode & 3u);
    if (sub == 0u) {
        fuzz_r4(r);
    } else if (sub == 1u) {
        fuzz_t32(r);
    } else if (sub == 2u) {
        fuzz_uep(r);
    } else {
        fuzz_uep_separate_tier(r);
    }
    return 0;
}
