// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/v2_common/v2_primitives.hpp"

#include <cstring>

namespace serval::v2 {

namespace {

[[nodiscard]] inline uint64_t rotl64(uint64_t x, uint32_t b) noexcept {
    return (x << b) | (x >> (64u - b));
}

inline void sipround(uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3) noexcept {
    v0 += v1;
    v1 = rotl64(v1, 13u);
    v1 ^= v0;
    v0 = rotl64(v0, 32u);
    v2 += v3;
    v3 = rotl64(v3, 16u);
    v3 ^= v2;
    v0 += v3;
    v3 = rotl64(v3, 21u);
    v3 ^= v0;
    v2 += v1;
    v1 = rotl64(v1, 17u);
    v1 ^= v2;
    v2 = rotl64(v2, 32u);
}

}  // namespace

uint64_t siphash24(uint64_t k0, uint64_t k1, const uint8_t* msg, size_t len) noexcept {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    const size_t full_blocks = len & ~size_t{7u};
    for (size_t off = 0u; off < full_blocks; off += 8u) {
        const uint64_t m = load_le64(msg + off);
        v3 ^= m;
        sipround(v0, v1, v2, v3);
        sipround(v0, v1, v2, v3);
        v0 ^= m;
    }

    uint64_t b = static_cast<uint64_t>(len & 0xFFu) << 56u;
    const uint8_t* tail = msg + full_blocks;
    switch (len & 7u) {
        case 7u: b |= static_cast<uint64_t>(tail[6]) << 48u; [[fallthrough]];
        case 6u: b |= static_cast<uint64_t>(tail[5]) << 40u; [[fallthrough]];
        case 5u: b |= static_cast<uint64_t>(tail[4]) << 32u; [[fallthrough]];
        case 4u: b |= static_cast<uint64_t>(tail[3]) << 24u; [[fallthrough]];
        case 3u: b |= static_cast<uint64_t>(tail[2]) << 16u; [[fallthrough]];
        case 2u: b |= static_cast<uint64_t>(tail[1]) << 8u;  [[fallthrough]];
        case 1u: b |= static_cast<uint64_t>(tail[0]);        [[fallthrough]];
        default: break;
    }

    v3 ^= b;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    v0 ^= b;

    v2 ^= 0xFFULL;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

uint64_t siphash24_key16(const uint8_t key[16], const uint8_t* msg, size_t len) noexcept {
    return siphash24(load_le64(key), load_le64(key + 8u), msg, len);
}

bool r4_get_profile_params(uint32_t w, R4ProfileParams& out) noexcept {
    if (w < 64u || w > 16384u) {
        return false;
    }
    const V3CrtTier ct = v3_crt_tier_for_w(w);
    out.w = w;
    if (ct.tier == 0u) {
        out.L = 15u;
        out.A = 5u;
        out.d = 3u;
        out.B_period = 16u;
        out.base_scale = 257u;
        out.scan_steps = 46u;
    } else if (ct.tier == 1u) {
        out.L = 85u;
        out.A = 17u;
        out.d = 5u;
        out.B_period = 24u;
        out.base_scale = 1u;
        out.scan_steps = 48u;
    } else {
        out.L = 255u;
        out.A = 51u;
        out.d = 5u;
        out.B_period = 68u;
        out.base_scale = 1u;
        out.scan_steps = 48u;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    out.omega = tbl.exp_table[65535u / out.L];
    const uint16_t rho16 = tbl.exp_table[(65535u / out.L) * out.A];
    out.rho = static_cast<uint8_t>(rho16 & 0xFFu);
    return true;
}

uint32_t r4_bank_base_freq(const R4ProfileParams& p, uint64_t q_bank) noexcept {
    if (p.B_period == 0u) {
        return 0u;
    }
    uint32_t q_mod = 0u;
    if (p.B_period == 16u) {
        q_mod = static_cast<uint32_t>(q_bank) & 15u;
    } else {
        const uint32_t hi = static_cast<uint32_t>(q_bank >> 32u) % p.B_period;
        const uint32_t rem_2_32 = static_cast<uint32_t>((UINT64_C(0x100000000)) % p.B_period);
        const uint32_t lo = static_cast<uint32_t>(q_bank) % p.B_period;
        q_mod = (hi * rem_2_32 + lo) % p.B_period;
    }
    return p.base_scale * (1u + q_mod);
}

uint32_t r4_freq(const R4ProfileParams& p, uint64_t repair_ord) noexcept {
    if (p.L == 0u) {
        return 0u;
    }
    const uint32_t j = mod65535_u64(repair_ord) % p.L;
    const uint32_t period = p.L * p.B_period;
    const uint32_t hi = static_cast<uint32_t>(repair_ord >> 32u) % period;
    const uint32_t rem_2_32 = static_cast<uint32_t>((UINT64_C(0x100000000)) % period);
    const uint32_t lo = static_cast<uint32_t>(repair_ord) % period;
    const uint32_t ord_mod = (hi * rem_2_32 + lo) % period;
    const uint32_t q_mod = ord_mod / p.L;
    return p.base_scale * (1u + q_mod) + j * (65535u / p.L);
}

namespace {

// 4-way ILP SipHash-2-4 sharing the 2-block (session_epoch, repair_ord) prefix across 4 tags!
// Bit-for-bit identical to 4 calls to siphash24_key16(key, LE64(m0)||LE64(m1)||tag_i, 17).
SERVAL_FORCE_INLINE void siphash24_prefix16_4tags(const uint8_t key[16],
                                                  uint64_t m0,
                                                  uint64_t m1,
                                                  uint8_t t0,
                                                  uint8_t t1,
                                                  uint8_t t2,
                                                  uint8_t t3,
                                                  uint64_t& out0,
                                                  uint64_t& out1,
                                                  uint64_t& out2,
                                                  uint64_t& out3) noexcept {
    const uint64_t k0 = load_le64(key);
    const uint64_t k1 = load_le64(key + 8u);
    uint64_t pv0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t pv1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t pv2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t pv3 = 0x7465646279746573ULL ^ k1;

    pv3 ^= m0;
    sipround(pv0, pv1, pv2, pv3);
    sipround(pv0, pv1, pv2, pv3);
    pv0 ^= m0;

    pv3 ^= m1;
    sipround(pv0, pv1, pv2, pv3);
    sipround(pv0, pv1, pv2, pv3);
    pv0 ^= m1;

    const uint64_t b0 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t0);
    const uint64_t b1 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t1);
    const uint64_t b2 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t2);
    const uint64_t b3 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t3);

    uint64_t a0 = pv0, a1 = pv1, a2 = pv2, a3 = pv3 ^ b0;
    uint64_t c0_s = pv0, c1_s = pv1, c2_s = pv2, c3_s = pv3 ^ b1;
    uint64_t d0 = pv0, d1 = pv1, d2 = pv2, d3 = pv3 ^ b2;
    uint64_t e0 = pv0, e1 = pv1, e2 = pv2, e3 = pv3 ^ b3;

    for (int r = 0; r < 2; ++r) {
        sipround(a0, a1, a2, a3);
        sipround(c0_s, c1_s, c2_s, c3_s);
        sipround(d0, d1, d2, d3);
        sipround(e0, e1, e2, e3);
    }
    a0 ^= b0; a2 ^= 0xFFULL;
    c0_s ^= b1; c2_s ^= 0xFFULL;
    d0 ^= b2; d2 ^= 0xFFULL;
    e0 ^= b3; e2 ^= 0xFFULL;

    for (int r = 0; r < 4; ++r) {
        sipround(a0, a1, a2, a3);
        sipround(c0_s, c1_s, c2_s, c3_s);
        sipround(d0, d1, d2, d3);
        sipround(e0, e1, e2, e3);
    }
    out0 = a0 ^ a1 ^ a2 ^ a3;
    out1 = c0_s ^ c1_s ^ c2_s ^ c3_s;
    out2 = d0 ^ d1 ^ d2 ^ d3;
    out3 = e0 ^ e1 ^ e2 ^ e3;
}

inline void derive_v3_raw8_and_wm16(const V3CrtTier& ct,
                                    const uint8_t code_seed[32],
                                    uint64_t session_epoch,
                                    uint64_t repair_ord,
                                    uint8_t raw8[48],
                                    uint16_t out_wm16[4]) noexcept {
    const uint64_t pmask = UINT64_C(0x0101010101010101) << (static_cast<uint32_t>(repair_ord) & 7u);
    uint64_t hm_lo = 0u, hm_hi = 0u;
    if (ct.taps <= 5u) {
        auto sip2 = [&](const uint8_t key[16], uint8_t t0, uint8_t t1, uint64_t& o0, uint64_t& o1) noexcept {
            const uint64_t k0 = load_le64(key);
            const uint64_t k1 = load_le64(key + 8u);
            uint64_t pv0 = 0x736f6d6570736575ULL ^ k0;
            uint64_t pv1 = 0x646f72616e646f6dULL ^ k1;
            uint64_t pv2 = 0x6c7967656e657261ULL ^ k0;
            uint64_t pv3 = 0x7465646279746573ULL ^ k1;
            pv3 ^= session_epoch; sipround(pv0, pv1, pv2, pv3); sipround(pv0, pv1, pv2, pv3); pv0 ^= session_epoch;
            pv3 ^= repair_ord;    sipround(pv0, pv1, pv2, pv3); sipround(pv0, pv1, pv2, pv3); pv0 ^= repair_ord;
            const uint64_t b0 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t0);
            const uint64_t b1 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t1);
            uint64_t a0 = pv0, a1 = pv1, a2 = pv2, a3 = pv3 ^ b0;
            uint64_t c0 = pv0, c1 = pv1, c2 = pv2, c3 = pv3 ^ b1;
            for (int r = 0; r < 2; ++r) { sipround(a0, a1, a2, a3); sipround(c0, c1, c2, c3); }
            a0 ^= b0; a2 ^= 0xFFULL;
            c0 ^= b1; c2 ^= 0xFFULL;
            for (int r = 0; r < 4; ++r) { sipround(a0, a1, a2, a3); sipround(c0, c1, c2, c3); }
            o0 = a0 ^ a1 ^ a2 ^ a3;
            o1 = c0 ^ c1 ^ c2 ^ c3;
        };
        auto sip1 = [&](const uint8_t key[16], uint8_t t0) noexcept -> uint64_t {
            const uint64_t k0 = load_le64(key);
            const uint64_t k1 = load_le64(key + 8u);
            uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
            uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
            uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
            uint64_t v3 = 0x7465646279746573ULL ^ k1;
            v3 ^= session_epoch; sipround(v0, v1, v2, v3); sipround(v0, v1, v2, v3); v0 ^= session_epoch;
            v3 ^= repair_ord;    sipround(v0, v1, v2, v3); sipround(v0, v1, v2, v3); v0 ^= repair_ord;
            const uint64_t b = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t0);
            v3 ^= b;
            sipround(v0, v1, v2, v3); sipround(v0, v1, v2, v3);
            v0 ^= b; v2 ^= 0xFFULL;
            for (int r = 0; r < 4; ++r) sipround(v0, v1, v2, v3);
            return v0 ^ v1 ^ v2 ^ v3;
        };
        uint64_t h0 = 0u;
        sip2(code_seed, 0x10u, 0x20u, h0, hm_lo);
        store_le64(raw8 + 0u, h0 | pmask);
        if (3u * static_cast<uint32_t>(ct.taps) <= 8u) {
            hm_hi = sip1(code_seed + 16u, 0x21u);
        } else {
            uint64_t h1 = 0u;
            sip2(code_seed + 16u, 0x11u, 0x21u, h1, hm_hi);
            store_le64(raw8 + 8u, h1 | pmask);
        }
    } else if (3u * static_cast<uint32_t>(ct.taps) <= 24u) {
        auto sip3 = [&](const uint8_t key[16], uint8_t t0, uint8_t t1, uint8_t t2,
                        uint64_t& o0, uint64_t& o1, uint64_t& o2) noexcept {
            const uint64_t k0 = load_le64(key);
            const uint64_t k1 = load_le64(key + 8u);
            uint64_t pv0 = 0x736f6d6570736575ULL ^ k0;
            uint64_t pv1 = 0x646f72616e646f6dULL ^ k1;
            uint64_t pv2 = 0x6c7967656e657261ULL ^ k0;
            uint64_t pv3 = 0x7465646279746573ULL ^ k1;
            pv3 ^= session_epoch; sipround(pv0, pv1, pv2, pv3); sipround(pv0, pv1, pv2, pv3); pv0 ^= session_epoch;
            pv3 ^= repair_ord;    sipround(pv0, pv1, pv2, pv3); sipround(pv0, pv1, pv2, pv3); pv0 ^= repair_ord;
            const uint64_t b0 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t0);
            const uint64_t b1 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t1);
            const uint64_t b2 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t2);
            uint64_t a0 = pv0, a1 = pv1, a2 = pv2, a3 = pv3 ^ b0;
            uint64_t c0 = pv0, c1 = pv1, c2 = pv2, c3 = pv3 ^ b1;
            uint64_t d0 = pv0, d1 = pv1, d2 = pv2, d3 = pv3 ^ b2;
            for (int r = 0; r < 2; ++r) { sipround(a0, a1, a2, a3); sipround(c0, c1, c2, c3); sipround(d0, d1, d2, d3); }
            a0 ^= b0; a2 ^= 0xFFULL;
            c0 ^= b1; c2 ^= 0xFFULL;
            d0 ^= b2; d2 ^= 0xFFULL;
            for (int r = 0; r < 4; ++r) { sipround(a0, a1, a2, a3); sipround(c0, c1, c2, c3); sipround(d0, d1, d2, d3); }
            o0 = a0 ^ a1 ^ a2 ^ a3;
            o1 = c0 ^ c1 ^ c2 ^ c3;
            o2 = d0 ^ d1 ^ d2 ^ d3;
        };
        auto sip2 = [&](const uint8_t key[16], uint8_t t0, uint8_t t1, uint64_t& o0, uint64_t& o1) noexcept {
            const uint64_t k0 = load_le64(key);
            const uint64_t k1 = load_le64(key + 8u);
            uint64_t pv0 = 0x736f6d6570736575ULL ^ k0;
            uint64_t pv1 = 0x646f72616e646f6dULL ^ k1;
            uint64_t pv2 = 0x6c7967656e657261ULL ^ k0;
            uint64_t pv3 = 0x7465646279746573ULL ^ k1;
            pv3 ^= session_epoch; sipround(pv0, pv1, pv2, pv3); sipround(pv0, pv1, pv2, pv3); pv0 ^= session_epoch;
            pv3 ^= repair_ord;    sipround(pv0, pv1, pv2, pv3); sipround(pv0, pv1, pv2, pv3); pv0 ^= repair_ord;
            const uint64_t b0 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t0);
            const uint64_t b1 = (UINT64_C(17) << 56u) | static_cast<uint64_t>(t1);
            uint64_t a0 = pv0, a1 = pv1, a2 = pv2, a3 = pv3 ^ b0;
            uint64_t c0 = pv0, c1 = pv1, c2 = pv2, c3 = pv3 ^ b1;
            for (int r = 0; r < 2; ++r) { sipround(a0, a1, a2, a3); sipround(c0, c1, c2, c3); }
            a0 ^= b0; a2 ^= 0xFFULL;
            c0 ^= b1; c2 ^= 0xFFULL;
            for (int r = 0; r < 4; ++r) { sipround(a0, a1, a2, a3); sipround(c0, c1, c2, c3); }
            o0 = a0 ^ a1 ^ a2 ^ a3;
            o1 = c0 ^ c1 ^ c2 ^ c3;
        };
        uint64_t h0 = 0u, h2 = 0u, h1 = 0u;
        sip3(code_seed, 0x10u, 0x12u, 0x20u, h0, h2, hm_lo);
        sip2(code_seed + 16u, 0x11u, 0x21u, h1, hm_hi);
        store_le64(raw8 + 0u,  h0 | pmask);
        store_le64(raw8 + 8u,  h1 | pmask);
        store_le64(raw8 + 16u, h2 | pmask);
    } else {
        uint64_t h0, h2, h4;
        uint64_t h1, h3, h5;
        siphash24_prefix16_4tags(code_seed, session_epoch, repair_ord,
                                 0x10u, 0x12u, 0x14u, 0x20u, h0, h2, h4, hm_lo);
        siphash24_prefix16_4tags(code_seed + 16u, session_epoch, repair_ord,
                                 0x11u, 0x13u, 0x15u, 0x21u, h1, h3, h5, hm_hi);
        store_le64(raw8 + 0u,  h0 | pmask);
        store_le64(raw8 + 8u,  h1 | pmask);
        store_le64(raw8 + 16u, h2 | pmask);
        store_le64(raw8 + 24u, h3 | pmask);
        store_le64(raw8 + 32u, h4 | pmask);
        store_le64(raw8 + 40u, h5 | pmask);
    }

    const uint64_t hm = hm_lo ^ rotl64(hm_hi, 1u);
    if (ct.tier == 0u) {
        // Tier 0 Pure-GF(2^8) moments M_0..M_3 evaluated once per repair with Galois non-cube
        // GF(2^16) weights wm16[j] = alpha_j | (beta_j << 8), guaranteeing 0 single-erasure zeros
        // across all 255 coordinates and full GF(2^16) multi-repair rank.
        const uint8_t beta  = serval::kGf8Tables.exp_table[static_cast<uint32_t>((hm >> 32u) & 0xFFu) % 255u];
        const uint8_t gamma = static_cast<uint8_t>((hm >> 40u) & 0xFFu);
        const uint32_t q    = static_cast<uint32_t>((hm >> 48u) & 0xFFu) % 85u;
        const uint32_t rem  = 1u + static_cast<uint32_t>((hm >> 56u) & 1u);
        const uint8_t delta = serval::kGf8Tables.exp_table[3u * q + rem];
        const auto& mul8 = serval::detail::kSharedGf8Mul.row;
        const uint8_t g2 = mul8[gamma][gamma];
        const uint8_t g3 = mul8[g2][gamma];
        const uint8_t bs[4] = {
            mul8[beta][static_cast<uint8_t>(g3 ^ delta)],
            mul8[beta][g2],
            mul8[beta][gamma],
            beta,
        };
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint8_t a = static_cast<uint8_t>((hm >> (8u * j)) & 0xFFu);
            out_wm16[j] = static_cast<uint16_t>(a) | (static_cast<uint16_t>(bs[j]) << 8u);
        }
    } else {
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint16_t wm = static_cast<uint16_t>((hm >> (16u * j)) & 0xFFFFu);
            if ((wm >> 8u) == 0u) wm = static_cast<uint16_t>(wm | static_cast<uint16_t>(0x0100u << (j & 7u)));
            out_wm16[j] = wm;
        }
    }
}

}  // namespace

static inline uint32_t v3_mod_m0(const V3CrtTier& ct, uint32_t x) noexcept {
    if (ct.tier == 0u) return (ct.m0 == 7u) ? v3_barrett_mod7(x) : v3_barrett_mod15(x);
    return (ct.tier == 1u) ? v3_barrett_mod63(x) : v3_barrett_mod127(x);
}

static inline uint32_t v3_mod_m2(const V3CrtTier& ct, uint32_t x) noexcept {
    if (ct.tier == 0u) return (ct.m0 == 7u) ? v3_barrett_mod9(x) : v3_barrett_mod17(x);
    return (ct.tier == 1u) ? v3_barrett_mod65(x) : v3_barrett_mod129(x);
}

static inline uint32_t v3_tier_step(const V3CrtTier& ct) noexcept {
    return (ct.tier == 0u) ? ((ct.m0 == 7u) ? 5u : 7u) : 17u;
}

static inline uint32_t v3_ctz64(uint64_t x) noexcept {
    return serval::baseline_ctz64(x);
}

static inline void v3_fill_sorted_emit_slots(const V3CrtTier& ct,
                                             uint32_t base0,
                                             uint32_t base1,
                                             uint32_t base2,
                                             const uint8_t* raw8,
                                             uint16_t out_slots[48],
                                             uint8_t out_coeffs[48],
                                             uint8_t* opt_w0 = nullptr,
                                             uint8_t* opt_w1 = nullptr,
                                             uint8_t* opt_w2 = nullptr) noexcept {
    const uint32_t taps = ct.taps;
    const uint32_t m1_mask = static_cast<uint32_t>(ct.m1) - 1u;
    if (ct.tier == 0u) {
        std::memcpy(out_coeffs, raw8, 3u * taps);
        for (uint32_t i = 0u; i < taps; ++i) {
            const uint32_t s0 = v3_mod_m0(ct, (base0 + i) * ct.s0);
            const uint32_t s1 = ((base1 + i) * ct.s1) & m1_mask;
            const uint32_t s2 = v3_mod_m2(ct, (base2 + i) * ct.s2);
            if (opt_w0 != nullptr) {
                opt_w0[s0] = raw8[i];
                opt_w1[s1] = raw8[taps + i];
                opt_w2[s2] = raw8[2u * taps + i];
            }
            out_slots[i]             = static_cast<uint16_t>(s0);
            out_slots[taps + i]      = static_cast<uint16_t>(ct.off1 + s1);
            out_slots[2u * taps + i] = static_cast<uint16_t>(ct.off2 + s2);
        }
        return;
    }
    uint8_t stk_w0[128], stk_w1[128], stk_w2[130];
    uint8_t* const w0 = (opt_w0 != nullptr) ? opt_w0 : stk_w0;
    uint8_t* const w1 = (opt_w1 != nullptr) ? opt_w1 : stk_w1;
    uint8_t* const w2 = (opt_w2 != nullptr) ? opt_w2 : stk_w2;
    uint64_t bm0[2]{}, bm1[2]{}, bm2[3]{};

    uint32_t s0 = v3_mod_m0(ct, base0 * ct.s0);
    uint32_t s1 = (base1 * ct.s1) & m1_mask;
    uint32_t s2 = v3_mod_m2(ct, base2 * ct.s2);
    const uint32_t m0_u = ct.m0, m2_u = ct.m2, st0 = ct.s0, st1 = ct.s1, st2 = ct.s2;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t i = 0u; i < taps; ++i) {
        w0[s0] = raw8[i];
        w1[s1] = raw8[taps + i];
        w2[s2] = raw8[2u * taps + i];
        bm0[s0 >> 6u] |= (UINT64_C(1) << (s0 & 63u));
        bm1[s1 >> 6u] |= (UINT64_C(1) << (s1 & 63u));
        bm2[s2 >> 6u] |= (UINT64_C(1) << (s2 & 63u));
        s0 += st0; if (s0 >= m0_u) s0 -= m0_u;
        s1 = (s1 + st1) & m1_mask;
        s2 += st2; if (s2 >= m2_u) s2 -= m2_u;
    }

    uint32_t k = 0u;
    auto drain = [&](const uint64_t* bm, uint32_t nw, const uint8_t* w, uint16_t off) noexcept {
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            uint64_t b = bm[wi];
            const uint32_t base = wi << 6u;
            while (b != 0u) {
                const uint32_t bit = v3_ctz64(b);
                b &= (b - 1ULL);
                const uint32_t idx = base + bit;
                out_slots[k] = static_cast<uint16_t>(off + idx);
                out_coeffs[k] = w[idx];
                ++k;
            }
        }
    };
    const uint32_t nw01 = (ct.tier <= 1u) ? 1u : 2u;
    const uint32_t nw2  = (ct.tier == 0u) ? 1u : ((ct.tier == 1u) ? 2u : 3u);
    drain(bm0, nw01, w0, 0u);
    drain(bm1, nw01, w1, ct.off1);
    drain(bm2, nw2,  w2, ct.off2);
}

SERVAL_NOINLINE_NOVEC void v3_make_emit_coeffs(const V3CrtTier& ct,
                         const uint8_t code_seed[32],
                         uint64_t session_epoch,
                         uint64_t repair_ord,
                         uint16_t out_slots[48],
                         uint8_t out_coeffs[48],
                         uint16_t out_wm16[4]) noexcept {
    uint8_t raw8[48];
    derive_v3_raw8_and_wm16(ct, code_seed, session_epoch, repair_ord, raw8, out_wm16);

    uint32_t ord_r0 = 0u, ord_r1 = 0u, ord_r2 = 0u;
    v3_crt_residues(ct, repair_ord, ord_r0, ord_r1, ord_r2);
    const uint32_t taps = ct.taps;
    const uint32_t m1_mask = static_cast<uint32_t>(ct.m1) - 1u;
    const uint32_t base0 = v3_mod_m0(ct, ord_r0 * v3_tier_step(ct));
    const uint32_t base1 = (ord_r1 * v3_tier_step(ct)) & m1_mask;
    const uint32_t base2 = v3_mod_m2(ct, ord_r2 * v3_tier_step(ct));

    (void)taps;
    v3_fill_sorted_emit_slots(ct, base0, base1, base2, raw8, out_slots, out_coeffs);
}

SERVAL_NOINLINE_NOVEC uint16_t v3_make_emit_and_1coeff(const V3CrtTier& ct,
                                 const uint8_t code_seed[32],
                                 uint64_t session_epoch,
                                 uint64_t repair_ord,
                                 uint64_t target_seq,
                                 const serval::Gf16LogExpTables& tbl,
                                 uint16_t out_slots[48],
                                 uint8_t out_coeffs[48],
                                 uint16_t out_wm16[4]) noexcept {
    uint8_t raw8[48];
    derive_v3_raw8_and_wm16(ct, code_seed, session_epoch, repair_ord, raw8, out_wm16);

    uint32_t ord_r0 = 0u, ord_r1 = 0u, ord_r2 = 0u;
    v3_crt_residues(ct, repair_ord, ord_r0, ord_r1, ord_r2);
    const uint32_t taps = ct.taps;
    const uint32_t m1_mask = static_cast<uint32_t>(ct.m1) - 1u;
    const uint32_t base0 = v3_mod_m0(ct, ord_r0 * v3_tier_step(ct));
    const uint32_t base1 = (ord_r1 * v3_tier_step(ct)) & m1_mask;
    const uint32_t base2 = v3_mod_m2(ct, ord_r2 * v3_tier_step(ct));

    (void)taps;
    v3_fill_sorted_emit_slots(ct, base0, base1, base2, raw8, out_slots, out_coeffs);

    uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
    v3_crt_residues(ct, target_seq, r0, r1, r2);
    const uint32_t u0 = v3_mod_m0(ct, r0 * ct.inv_s0);
    const uint32_t u1 = (r1 * ct.inv_s1) & m1_mask;
    const uint32_t u2 = v3_mod_m2(ct, r2 * ct.inv_s2);
    const uint32_t d0 = (u0 >= base0) ? (u0 - base0) : (u0 + ct.m0 - base0);
    const uint32_t d1 = (u1 - base1) & m1_mask;
    const uint32_t d2 = (u2 >= base2) ? (u2 - base2) : (u2 + ct.m2 - base2);

    uint8_t c_crt = 0u;
    if (d0 < taps) c_crt ^= raw8[d0];
    if (d1 < taps) c_crt ^= raw8[taps + d1];
    if (d2 < taps) c_crt ^= raw8[2u * taps + d2];

    if (ct.tier == 0u) {
        const uint32_t pk = kV3Gf8OddPows.p[mod255_from_m16(mod65535_u64(target_seq)) + 1u];
        return static_cast<uint16_t>(
            static_cast<uint16_t>(c_crt) ^
            v3_gf16_mul_gf8_fast(out_wm16[0], static_cast<uint8_t>(pk & 0xFFu)) ^
            v3_gf16_mul_gf8_fast(out_wm16[1], static_cast<uint8_t>((pk >> 8u) & 0xFFu)) ^
            v3_gf16_mul_gf8_fast(out_wm16[2], static_cast<uint8_t>((pk >> 16u) & 0xFFu)) ^
            v3_gf16_mul_gf8_fast(out_wm16[3], static_cast<uint8_t>(pk >> 24u)));
    }
    uint16_t yp[4];
    v3_ypows4(ct, tbl, target_seq, yp);
    uint8_t c_lo = c_crt;
    uint8_t c_hi = 0u;
    const uint32_t l_a20 = kV3Gf16FastPow.log_z[0x20u];
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint16_t wv = out_wm16[j];
        const uint16_t av = yp[j];
        const uint8_t w0 = static_cast<uint8_t>(wv & 0xFFu), w1 = static_cast<uint8_t>(wv >> 8u);
        const uint8_t a0 = static_cast<uint8_t>(av & 0xFFu), a1 = static_cast<uint8_t>(av >> 8u);
        const uint8_t w1_a20 = kV3Gf16FastPow.exp_z[l_a20 + kV3Gf16FastPow.log_z[w1]];
        const uint8_t p0 = kV3Gf16FastPow.exp_z[kV3Gf16FastPow.log_z[w0] + kV3Gf16FastPow.log_z[a0]];
        const uint8_t p1 = kV3Gf16FastPow.exp_z[kV3Gf16FastPow.log_z[w1_a20] + kV3Gf16FastPow.log_z[a1]];
        const uint8_t p2 = kV3Gf16FastPow.exp_z[kV3Gf16FastPow.log_z[static_cast<uint8_t>(w0 ^ w1)] +
                                                kV3Gf16FastPow.log_z[static_cast<uint8_t>(a0 ^ a1)]];
        c_lo ^= static_cast<uint8_t>(p0 ^ p1);
        c_hi ^= static_cast<uint8_t>(p0 ^ p2);
    }
    return static_cast<uint16_t>(c_lo) | static_cast<uint16_t>(static_cast<uint16_t>(c_hi) << 8u);
}

SERVAL_NOINLINE_NOVEC void v3_make_row_coeffs(const V3CrtTier& ct,
                        const uint8_t code_seed[32],
                        uint64_t session_epoch,
                        uint64_t repair_ord,
                        const serval::Gf16LogExpTables& tbl,
                        V3RowPlan& plan) noexcept {
    uint8_t raw8[48];
    derive_v3_raw8_and_wm16(ct, code_seed, session_epoch, repair_ord, raw8, plan.wm16);

    uint32_t ord_r0 = 0u, ord_r1 = 0u, ord_r2 = 0u;
    v3_crt_residues(ct, repair_ord, ord_r0, ord_r1, ord_r2);
    const uint32_t taps = ct.taps;
    const uint32_t m1_mask = static_cast<uint32_t>(ct.m1) - 1u;
    const uint32_t base0 = v3_mod_m0(ct, ord_r0 * v3_tier_step(ct));
    const uint32_t base1 = (ord_r1 * v3_tier_step(ct)) & m1_mask;
    const uint32_t base2 = v3_mod_m2(ct, ord_r2 * v3_tier_step(ct));
    plan.base0 = static_cast<uint16_t>(base0);
    plan.base1 = static_cast<uint16_t>(base1);
    plan.base2 = static_cast<uint16_t>(base2);

    if (ct.tier == 0u) {
        std::memset(plan.slot_w0, 0, 16u);
        std::memset(plan.slot_w1, 0, 16u);
        std::memset(plan.slot_w2, 0, 18u);
    } else if (ct.tier == 1u) {
        std::memset(plan.slot_w0, 0, 64u);
        std::memset(plan.slot_w1, 0, 64u);
        std::memset(plan.slot_w2, 0, 66u);
    } else {
        std::memset(plan.slot_w0, 0, 128u);
        std::memset(plan.slot_w1, 0, 128u);
        std::memset(plan.slot_w2, 0, 130u);
    }
    (void)taps;
    v3_fill_sorted_emit_slots(ct, base0, base1, base2, raw8, plan.eval_slots, plan.eval_coeffs, plan.slot_w0, plan.slot_w1, plan.slot_w2);

    if (ct.tier != 0u) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            plan.log_wm16[j] = tbl.log_table[plan.wm16[j]];
        }
    }
}

uint32_t r4_coeff(uint32_t m_mom,
                  const R4ProfileParams& p,
                  const uint8_t code_seed[32],
                  uint64_t session_epoch,
                  uint64_t repair_ord,
                  uint64_t source_seq) noexcept {
    (void)m_mom;
    const auto& tbl = serval::gf16_log_exp_tables();
    const V3CrtTier ct = v3_crt_tier_for_w(p.w);
    uint16_t slots[48];
    uint8_t coeffs[48];
    uint16_t wm16[4];
    return static_cast<uint32_t>(v3_make_emit_and_1coeff(ct, code_seed, session_epoch, repair_ord, source_seq, tbl, slots, coeffs, wm16));
}

serval_status_t resolve_v2_kernels(uint32_t isa, const serval::KernelTable*& out_kt) noexcept {
    if (isa == SERVAL_V2_ISA_AUTO) {
        out_kt = &serval::get_kernels();
        return SERVAL_STATUS_OK;
    }
    if (isa > SERVAL_V2_ISA_MAX) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const auto level = static_cast<serval::IsaLevel>(isa);
    if (!serval::isa_supported(level)) {
        return SERVAL_STATUS_UNSUPPORTED;
    }
    out_kt = &serval::get_kernels_for_isa(level);
    return SERVAL_STATUS_OK;
}

SERVAL_NOINLINE void packet_xor(const serval::KernelTable& kt,
                                uint8_t* dst,
                                const uint8_t* src,
                                size_t coded_bytes) noexcept {
    kt.xor_buf(dst, src, coded_bytes);
}

serval_status_t validate_stream_options(const InternalStreamOptions* opts,
                                        uint32_t expected_role) noexcept {
    if (opts == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->role > SERVAL_V2_ROLE_DECODER) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (expected_role == SERVAL_V2_ROLE_ENCODER && opts->role == SERVAL_V2_ROLE_DECODER) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (expected_role == SERVAL_V2_ROLE_DECODER && opts->role == SERVAL_V2_ROLE_ENCODER) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->isa != SERVAL_V2_ISA_AUTO && opts->isa > SERVAL_V2_ISA_MAX) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->fixed_size > 1u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    if (opts->profile == SERVAL_WIRE_V2_STREAM_R4) {
        constexpr uint32_t kValidFlags =
            SERVAL_V2_FLAG_FRAMED_VARLEN | SERVAL_V2_FLAG_FIXED_PADDED;
        if ((opts->flags & ~kValidFlags) != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->coding_law != SERVAL_V2_LAW_DEFAULT) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->w == 0u || opts->w > 16384u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->packet_bytes == 0u || opts->packet_bytes > 65540u || (opts->packet_bytes % 4u) != 0u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (opts->u_cap == 0u || opts->u_cap > 16384u ||
            opts->v_max < opts->u_cap || opts->v_max > 32768u ||
            opts->reorder_capacity > 64u || opts->pending_capacity > 64u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        return SERVAL_STATUS_OK;
    }

    if (opts->profile == SERVAL_WIRE_V2_STREAM_UEP) {
        if (opts->flags != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t eff_law = effective_uep_law(opts->coding_law);
        const bool is_gf8_law = (eff_law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY);
        if (eff_law != SERVAL_V2_LAW_UEP_GF16_CAUCHY &&
            eff_law != SERVAL_V2_LAW_UEP_GF32_CAUCHY &&
            !is_gf8_law) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t max_w = is_gf8_law ? 224u : 256u;
        if (opts->w < 16u || opts->w > max_w) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (is_gf8_law && (opts->w + 2u * opts->pending_capacity > 240u)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->packet_bytes == 0u || opts->packet_bytes > 16383u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (opts->u_cap == 0u || opts->u_cap > 256u ||
            opts->v_max < opts->u_cap || opts->v_max > 512u ||
            opts->reorder_capacity > 64u || opts->pending_capacity > 64u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        return SERVAL_STATUS_OK;
    }

    if (opts->profile == SERVAL_WIRE_V2_STREAM_T32) {
        if (opts->flags != 0u || opts->coding_law != SERVAL_V2_LAW_DEFAULT) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->w == 0u || opts->w > 128u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->max_source_bytes == 0u || opts->max_source_bytes > 64u || opts->packet_bytes != 64u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (opts->u_cap == 0u || opts->u_cap > 128u ||
            opts->v_max < opts->u_cap || opts->v_max > 128u ||
            opts->reorder_capacity > 64u || opts->pending_capacity > 64u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        return SERVAL_STATUS_OK;
    }

    return SERVAL_STATUS_INVALID_ARGUMENT;
}

}  // namespace serval::v2
