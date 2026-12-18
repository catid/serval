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
                serval_stream_v2_decoder_pop_recovered(dec, &rseq, rec.data(), S, &rlen);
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
            if (serval_stream_v2_encoder_add_source(enc, next_src_seq, pkt.data(), S) != SERVAL_STATUS_OK) {
                std::abort();
            }
            truth[next_src_seq] = pkt;
            if ((r.u8() & 3u) != 0u) {
                drain_dec();
                const serval_status_t st =
                    serval_stream_v2_decoder_add_source(dec, next_src_seq, pkt.data(), S);
                if (st == SERVAL_STATUS_NEED_DRAIN) {
                    drain_dec();
                    (void)serval_stream_v2_decoder_add_source(dec, next_src_seq, pkt.data(), S);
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
                    (void)serval_stream_v2_decoder_add_source(dec, pick, it->second.data(), S);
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
                serval_stream_v2_decoder_pop_recovered(dec, &rseq, rec, 64u, &rlen);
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
                    enc, next_src_seq, len ? pkt.data() : nullptr, len) != SERVAL_STATUS_OK) {
                std::abort();
            }
            truth[next_src_seq] = pkt;
            if ((r.u8() & 3u) != 0u) {
                (void)serval_stream_v2_decoder_add_source(
                    dec, next_src_seq, len ? pkt.data() : nullptr, len);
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
                        dec, pick, it->second.empty() ? nullptr : it->second.data(), it->second.size());
                    uint64_t rseq = 0u;
                    uint8_t tiny[4]{};
                    size_t rlen = 0u;
                    (void)serval_stream_v2_decoder_pop_recovered(dec, &rseq, tiny, 2u, &rlen);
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


#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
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
    const bool is_gf8 =
        (law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY || law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT);
    static constexpr uint32_t kWindowsGf32[4] = {16u, 32u, 64u, 128u};
    static constexpr uint32_t kWindowsGf8[4] = {16u, 32u, 64u, 240u};
    const uint32_t w = is_gf8 ? kWindowsGf8[r.u8() % 4u] : kWindowsGf32[r.u8() % 4u];
    const uint32_t s_max = 1u + (r.u16() % 320u);
    const uint64_t epoch = r.u16();
    const uint32_t flags =
        ((r.u8() & 1u) != 0u ? SERVAL_V2_FLAG_UEP_PREFIX_TIER : 0u) |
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

    std::map<uint64_t, std::vector<uint8_t>> truth;
    struct DeferredSrc {
        uint64_t seq;
        std::vector<uint8_t> data;
    };
    std::vector<DeferredSrc> reorder_q;
    uint64_t next_src_seq = 0u;
    uint32_t next_rep_ord = 0u;
    bool injected_corruption = false;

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
        uint8_t aux[28]{};
        const uint32_t law32 = law;
        const uint64_t ord31_64 = rep_ord & 0x7FFFFFFFULL;
        std::memcpy(aux + 0u, &law32, 4u);
        std::memcpy(aux + 4u, &sess_ep, 8u);
        std::memcpy(aux + 12u, &ord31_64, 8u);
        std::memcpy(aux + 20u, &newest_s, 8u);
        return step(step(0xFFFFu, hdr14, 14u), aux, sizeof(aux));
    };

    auto drain_dec = [&]() {
        uint64_t rseq = 0u;
        size_t rlen = 0u;
        while (serval_stream_v2_decoder_pop_recovered(
                   dec, &rseq, out.data(), out.size(), &rlen) == SERVAL_STATUS_OK) {
            if (rlen == 0u || rlen > s_max) {
                std::abort();
            }
            if ((flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0u && out[0] > 2u) {
                std::abort();
            }
            if (!injected_corruption) {
                const auto it = truth.find(rseq);
                if (it == truth.end() || it->second.size() != rlen ||
                    std::memcmp(it->second.data(), out.data(), rlen) != 0) {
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
                    r.bytes(pkt.data(), jlen);
                    if ((flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0u) pkt[0] = static_cast<uint8_t>(pkt[0] % 3u);
                    truth[jseq] = std::vector<uint8_t>(pkt.data(), pkt.data() + jlen);
                    if (serval_stream_v2_encoder_add_source(enc, jseq, pkt.data(), jlen) != SERVAL_STATUS_OK) {
                        std::abort();
                    }
                }
            }
            const uint64_t seq = next_src_seq++;
            const size_t len = 1u + (r.u16() % s_max);
            r.bytes(pkt.data(), len);
            if ((flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0u) {
                pkt[0] = static_cast<uint8_t>(pkt[0] % 3u);
            }
            truth[seq] = std::vector<uint8_t>(pkt.data(), pkt.data() + len);
            if (serval_stream_v2_encoder_add_source(enc, seq, pkt.data(), len) != SERVAL_STATUS_OK) {
                std::abort();
            }
            const uint8_t act = r.u8() & 7u;
            if (act >= 3u) {
                serval_status_t st = serval_stream_v2_decoder_add_source(dec, seq, pkt.data(), len);
                if (st == SERVAL_STATUS_NEED_DRAIN) {
                    drain_dec();
                    (void)serval_stream_v2_decoder_add_source(dec, seq, pkt.data(), len);
                }
                drain_dec();
            } else if (act == 2u && reorder_q.size() < 8u) {
                // Out-of-order source delivery queue (truth[rseq] invariant preserved!)
                reorder_q.push_back(DeferredSrc{seq, truth[seq]});
            }
            if (!reorder_q.empty() && (r.u8() & 1u) != 0u) {
                const size_t pick = r.u8() % reorder_q.size();
                const DeferredSrc ds = std::move(reorder_q[pick]);
                reorder_q.erase(reorder_q.begin() + static_cast<std::ptrdiff_t>(pick));
                serval_status_t st = serval_stream_v2_decoder_add_source(dec, ds.seq, ds.data.data(), ds.data.size());
                if (st == SERVAL_STATUS_NEED_DRAIN) {
                    drain_dec();
                    (void)serval_stream_v2_decoder_add_source(dec, ds.seq, ds.data.data(), ds.data.size());
                }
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
                    (void)serval_stream_v2_decoder_add_repair(
                        dec, dec_ord, next_src_seq - 1u, wire.data(), wbytes);
                }
                drain_dec();
            }
        } else if (kind == 5u) {
            // [P1-8 / E13 / C1] Rejectable body corruption + forced clean follow-up recovery WITH
            // byte-exact `truth[rseq]` shadow oracle ACTIVE (`injected_corruption` stays false!)!
            if (next_src_seq == 0u) continue;
            const uint32_t ord = next_rep_ord++;
            const uint64_t rep_ord = static_cast<uint64_t>(ord) | (3ULL << 56u);
            size_t wbytes = 0u;
            if (serval_stream_v2_encoder_emit_repair(enc, rep_ord, wire.data(), wire.size(), &wbytes) ==
                    SERVAL_STATUS_OK &&
                wbytes > 18u) {
                const uint8_t flip = static_cast<uint8_t>(0x40u | (1u + (r.u8() % 63u)));
                const size_t body_b = wbytes - 16u;
                // Corrupt len16 high byte when s_max <= 255 (plane 1 byte 0 in GF32/GF16, byte 1 in GF8)
                // OR tier byte high bits (> 2) when PREFIX_TIER is enabled -> 100% algebraically invalid!
                bool rejectable_flip = false;
                if (s_max <= 255u) {
                    if (is_gf8) {
                        wire[17] ^= flip;
                        rejectable_flip = true;
                    } else if (law == SERVAL_V2_LAW_UEP_GF16_CAUCHY && (body_b % 2u == 0u) && (body_b / 2u >= 1u)) {
                        wire[16u + (body_b / 2u)] ^= flip;
                        rejectable_flip = true;
                    } else if (!is_gf8 && law != SERVAL_V2_LAW_UEP_GF16_CAUCHY && (body_b % 4u == 0u) && (body_b / 4u >= 1u)) {
                        wire[16u + (body_b / 4u)] ^= flip;
                        rejectable_flip = true;
                    }
                } else if ((flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0u) {
                    const size_t tier_off = is_gf8 ? 18u : (16u + 2u * (body_b / ((law == SERVAL_V2_LAW_UEP_GF16_CAUCHY) ? 2u : 4u)));
                    if (tier_off < wbytes) {
                        wire[tier_off] ^= 0xFCu;
                        rejectable_flip = true;
                    }
                }
                if (!rejectable_flip) {
                    injected_corruption = true;
                    wire[16u + (r.u16() % body_b)] ^= flip;
                }
                const uint64_t ns = next_src_seq - 1u;
                serval_status_t dst = serval_stream_v2_decoder_add_repair(dec, rep_ord, ns, wire.data(), wbytes);
                if (dst == SERVAL_STATUS_NEED_DRAIN) {
                    drain_dec();
                    (void)serval_stream_v2_decoder_add_repair(dec, rep_ord, ns, wire.data(), wbytes);
                }
                drain_dec();

                // Forced clean follow-up recovery (`P1-8`): emit & feed 2 clean repairs (triggering 2-strike
                // eviction if the poisoned repair entered as a dormant pivot!) while shadow oracle checks memcmp==0!
                for (uint32_t fu = 0u; fu < 2u; ++fu) {
                    const uint64_t clean_ord = static_cast<uint64_t>(next_rep_ord++) | (3ULL << 56u);
                    size_t cw = 0u;
                    if (serval_stream_v2_encoder_emit_repair(enc, clean_ord, wire.data(), wire.size(), &cw) ==
                        SERVAL_STATUS_OK) {
                        serval_status_t cst = serval_stream_v2_decoder_add_repair(dec, clean_ord, ns, wire.data(), cw);
                        if (cst == SERVAL_STATUS_NEED_DRAIN) {
                            drain_dec();
                            (void)serval_stream_v2_decoder_add_repair(dec, clean_ord, ns, wire.data(), cw);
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
            r.bytes(pkt.data(), len);
            if ((flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0u) pkt[0] = static_cast<uint8_t>(pkt[0] % 3u);
            const uint64_t max_jump = static_cast<uint64_t>(w) + 2ULL * dec_opts.reorder_capacity;
            const uint64_t illegal_seq = next_src_seq + max_jump + 5ULL + (r.u8() % 64u);
            if (serval_stream_v2_decoder_add_source(dec, illegal_seq, pkt.data(), len) !=
                SERVAL_STATUS_INVALID_ARGUMENT) {
                std::abort();
            }
            const uint64_t keep_span = static_cast<uint64_t>(w) + dec_opts.reorder_capacity;
            if (next_src_seq > keep_span + 1ULL) {
                const uint64_t late_seq = (r.u8() % static_cast<uint32_t>(next_src_seq - keep_span - 1ULL));
                const serval_status_t lst =
                    serval_stream_v2_decoder_add_source(dec, late_seq, pkt.data(), len);
                if (lst != SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                    std::abort();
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
            injected_corruption = false;
            reorder_q.clear();
            truth.clear();
        }
    }

    drain_dec();
    serval_stream_v2_encoder_destroy(enc);
    serval_stream_v2_decoder_destroy(dec);
}
#endif

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 4u) {
        return 0;
    }
    FuzzReader r{data, size};
    const uint8_t mode = r.u8();
    (void)serval_wire_profile_name(static_cast<serval_wire_profile_t>(mode));
    (void)serval_status_string(static_cast<serval_status_t>(static_cast<int8_t>(r.u8())));
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    const uint8_t sub = static_cast<uint8_t>(mode % 3u);
    if (sub == 0u) {
        fuzz_r4(r);
    } else if (sub == 1u) {
        fuzz_t32(r);
    } else {
        fuzz_uep(r);
    }
#else
    if ((mode & 1u) == 0u) {
        fuzz_r4(r);
    } else {
        fuzz_t32(r);
    }
#endif
    return 0;
}
