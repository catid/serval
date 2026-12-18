// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/v2_common/v2_primitives.hpp"

#include <cstring>

namespace serval::v2 {

namespace {

[[nodiscard]] inline uint64_t rotl64(uint64_t x, uint32_t b) noexcept {
    return (x << b) | (x >> (64u - b));
}

[[nodiscard]] inline uint32_t rotr32(uint32_t x, uint32_t b) noexcept {
    return (x >> b) | (x << (32u - b));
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

inline constexpr uint64_t kKeccakRC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808AULL, 0x8000000080008000ULL,
    0x000000000000808BULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008AULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000AULL,
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800AULL, 0x800000008000000AULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

inline constexpr uint32_t kKeccakRot[24] = {
    1u, 3u, 6u, 10u, 15u, 21u, 28u, 36u, 45u, 55u, 2u, 14u,
    27u, 41u, 56u, 8u, 25u, 43u, 62u, 18u, 39u, 61u, 20u, 44u,
};

inline constexpr uint32_t kKeccakPi[24] = {
    10u, 7u, 11u, 17u, 18u, 3u, 5u, 16u, 8u, 21u, 24u, 4u,
    15u, 23u, 19u, 13u, 12u, 2u, 20u, 14u, 22u, 9u, 6u, 1u,
};

void keccak_f1600(uint64_t st[25]) noexcept {
    for (uint32_t round = 0u; round < 24u; ++round) {
        uint64_t bc[5];
        for (uint32_t i = 0u; i < 5u; ++i) {
            bc[i] = st[i] ^ st[i + 5u] ^ st[i + 10u] ^ st[i + 15u] ^ st[i + 20u];
        }
        for (uint32_t i = 0u; i < 5u; ++i) {
            const uint64_t t = bc[(i + 4u) % 5u] ^ rotl64(bc[(i + 1u) % 5u], 1u);
            for (uint32_t j = 0u; j < 25u; j += 5u) {
                st[j + i] ^= t;
            }
        }
        uint64_t t = st[1];
        for (uint32_t i = 0u; i < 24u; ++i) {
            const uint32_t j = kKeccakPi[i];
            bc[0] = st[j];
            st[j] = rotl64(t, kKeccakRot[i]);
            t = bc[0];
        }
        for (uint32_t j = 0u; j < 25u; j += 5u) {
            for (uint32_t i = 0u; i < 5u; ++i) {
                bc[i] = st[j + i];
            }
            for (uint32_t i = 0u; i < 5u; ++i) {
                st[j + i] ^= (~bc[(i + 1u) % 5u]) & bc[(i + 2u) % 5u];
            }
        }
        st[0] ^= kKeccakRC[round];
    }
}

inline constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

struct Sha256Ctx {
    uint32_t h[8]{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64]{};
    size_t buf_len = 0u;
    uint64_t total_len = 0u;
};

void sha256_compress(uint32_t h[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (uint32_t i = 0u; i < 16u; ++i) {
        w[i] = (static_cast<uint32_t>(block[4u * i + 0u]) << 24u) |
               (static_cast<uint32_t>(block[4u * i + 1u]) << 16u) |
               (static_cast<uint32_t>(block[4u * i + 2u]) << 8u) |
               static_cast<uint32_t>(block[4u * i + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

void sha256_update(Sha256Ctx& ctx, const uint8_t* data, size_t len) noexcept {
    if (len == 0u) {
        return;
    }
    ctx.total_len += static_cast<uint64_t>(len);
    size_t off = 0u;
    if (ctx.buf_len > 0u) {
        const size_t take = (64u - ctx.buf_len < len) ? (64u - ctx.buf_len) : len;
        std::memcpy(ctx.buf + ctx.buf_len, data, take);
        ctx.buf_len += take;
        off += take;
        if (ctx.buf_len == 64u) {
            sha256_compress(ctx.h, ctx.buf);
            ctx.buf_len = 0u;
        }
    }
    while (off + 64u <= len) {
        sha256_compress(ctx.h, data + off);
        off += 64u;
    }
    if (off < len) {
        ctx.buf_len = len - off;
        std::memcpy(ctx.buf, data + off, ctx.buf_len);
    }
}

void sha256_final(Sha256Ctx& ctx, uint8_t out[32]) noexcept {
    const uint64_t bit_len = ctx.total_len << 3u;
    ctx.buf[ctx.buf_len++] = 0x80u;
    if (ctx.buf_len > 56u) {
        std::memset(ctx.buf + ctx.buf_len, 0, 64u - ctx.buf_len);
        sha256_compress(ctx.h, ctx.buf);
        ctx.buf_len = 0u;
    }
    std::memset(ctx.buf + ctx.buf_len, 0, 56u - ctx.buf_len);
    for (uint32_t i = 0u; i < 8u; ++i) {
        ctx.buf[56u + i] = static_cast<uint8_t>((bit_len >> (56u - 8u * i)) & 0xFFu);
    }
    sha256_compress(ctx.h, ctx.buf);
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[4u * i + 0u] = static_cast<uint8_t>((ctx.h[i] >> 24u) & 0xFFu);
        out[4u * i + 1u] = static_cast<uint8_t>((ctx.h[i] >> 16u) & 0xFFu);
        out[4u * i + 2u] = static_cast<uint8_t>((ctx.h[i] >> 8u) & 0xFFu);
        out[4u * i + 3u] = static_cast<uint8_t>(ctx.h[i] & 0xFFu);
    }
}

void hmac_sha256_parts(const uint8_t* key,
                       size_t key_len,
                       const uint8_t* p1,
                       size_t p1_len,
                       const uint8_t* p2,
                       size_t p2_len,
                       const uint8_t* p3,
                       size_t p3_len,
                       uint8_t out[32]) noexcept {
    uint8_t kblock[64]{};
    if (key_len > 64u) {
        sha256(key, key_len, kblock);
    } else if (key_len > 0u) {
        std::memcpy(kblock, key, key_len);
    }
    uint8_t pad[64];
    for (uint32_t i = 0u; i < 64u; ++i) {
        pad[i] = static_cast<uint8_t>(kblock[i] ^ 0x36u);
    }
    Sha256Ctx inner{};
    sha256_update(inner, pad, 64u);
    sha256_update(inner, p1, p1_len);
    sha256_update(inner, p2, p2_len);
    sha256_update(inner, p3, p3_len);
    uint8_t inner_hash[32];
    sha256_final(inner, inner_hash);

    for (uint32_t i = 0u; i < 64u; ++i) {
        pad[i] = static_cast<uint8_t>(kblock[i] ^ 0x5Cu);
    }
    Sha256Ctx outer{};
    sha256_update(outer, pad, 64u);
    sha256_update(outer, inner_hash, 32u);
    sha256_final(outer, out);
}

// Decimal formatter for SHAKE128 reference label "R{m}/41789/{r}" (zero stdio/locale overhead).
size_t format_u64_dec(uint64_t v, char* buf) noexcept {
    char tmp[24];
    size_t n = 0u;
    do {
        tmp[n++] = static_cast<char>('0' + (v % 10u));
        v /= 10u;
    } while (v != 0u);
    for (size_t i = 0u; i < n; ++i) {
        buf[i] = tmp[n - 1u - i];
    }
    return n;
}

[[nodiscard]] bool reserved_is_all_zero(const uint8_t res[32]) noexcept {
    uint8_t acc = 0u;
    for (uint32_t i = 0u; i < 32u; ++i) {
        acc = static_cast<uint8_t>(acc | res[i]);
    }
    return acc == 0u;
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

void shake128(const uint8_t* in, size_t in_len, uint8_t* out, size_t out_len) noexcept {
    constexpr size_t kRate = 168u;
    uint64_t st[25]{};
    uint8_t block[kRate]{};
    size_t pos = 0u;

    for (size_t i = 0u; i < in_len; ++i) {
        block[pos++] = in[i];
        if (pos == kRate) {
            for (size_t w = 0u; w < kRate / 8u; ++w) {
                st[w] ^= load_le64(block + 8u * w);
            }
            keccak_f1600(st);
            pos = 0u;
        }
    }
    std::memset(block + pos, 0, kRate - pos);
    block[pos] = 0x1Fu;
    block[kRate - 1u] |= 0x80u;
    for (size_t w = 0u; w < kRate / 8u; ++w) {
        st[w] ^= load_le64(block + 8u * w);
    }
    keccak_f1600(st);

    size_t out_off = 0u;
    while (out_off < out_len) {
        for (size_t w = 0u; w < kRate / 8u; ++w) {
            store_le64(block + 8u * w, st[w]);
        }
        const size_t take = (out_len - out_off < kRate) ? (out_len - out_off) : kRate;
        std::memcpy(out + out_off, block, take);
        out_off += take;
        if (out_off < out_len) {
            keccak_f1600(st);
        }
    }
}

void sha256(const uint8_t* in, size_t in_len, uint8_t out[32]) noexcept {
    Sha256Ctx ctx{};
    sha256_update(ctx, in, in_len);
    sha256_final(ctx, out);
}

void hkdf_sha256(const uint8_t* salt,
                 size_t salt_len,
                 const uint8_t* ikm,
                 size_t ikm_len,
                 const uint8_t* info,
                 size_t info_len,
                 uint8_t* okm,
                 size_t okm_len) noexcept {
    uint8_t zero_salt[32]{};
    const uint8_t* eff_salt = (salt != nullptr && salt_len > 0u) ? salt : zero_salt;
    const size_t eff_salt_len = (salt != nullptr && salt_len > 0u) ? salt_len : 32u;

    uint8_t prk[32];
    hmac_sha256_parts(eff_salt, eff_salt_len, ikm, ikm_len, nullptr, 0u, nullptr, 0u, prk);

    uint8_t t[32]{};
    size_t t_len = 0u;
    size_t produced = 0u;
    uint8_t ctr = 1u;
    while (produced < okm_len) {
        hmac_sha256_parts(prk, 32u, t, t_len, info, info_len, &ctr, 1u, t);
        t_len = 32u;
        const size_t take = (okm_len - produced < 32u) ? (okm_len - produced) : 32u;
        std::memcpy(okm + produced, t, take);
        produced += take;
        ++ctr;
    }
}

bool r4_get_profile_params(uint32_t w, R4ProfileParams& out) noexcept {
    switch (w) {
        case 64u:
        case 128u:
            out.w = w;
            out.L = 15u;
            out.A = 5u;
            out.d = 3u;
            out.B_period = 16u;
            out.base_scale = 257u;
            out.scan_steps = 12u;  // last 3 steps fold 2,2,1 = 5 classes
            break;
        case 1024u:
            out.w = w;
            out.L = 85u;
            out.A = 17u;
            out.d = 5u;
            out.B_period = 24u;
            out.base_scale = 1u;
            out.scan_steps = 76u;  // last 9 steps fold 2*8 + 1 = 17 classes
            break;
        case 4096u:
        case 8192u:
        case 16384u:
            out.w = w;
            out.L = 255u;
            out.A = 51u;
            out.d = 5u;
            out.B_period = 68u;
            out.base_scale = 1u;
            out.scan_steps = 229u; // last 26 steps fold <= 2 classes each (25*2 + 1 = 51)
            break;
        default:
            return false;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    out.omega = tbl.exp_table[65535u / out.L];
    const uint16_t rho16 = tbl.exp_table[(65535u / out.L) * out.A];
    out.rho = static_cast<uint8_t>(rho16 & 0xFFu);
    return true;
}

uint32_t r4_bank_base_freq(const R4ProfileParams& p, uint64_t q_bank) noexcept {
    const uint32_t q_mod = static_cast<uint32_t>(q_bank % static_cast<uint64_t>(p.B_period));
    return p.base_scale * (1u + q_mod);
}

uint32_t r4_freq(const R4ProfileParams& p, uint64_t repair_ord) noexcept {
    const uint64_t q = repair_ord / static_cast<uint64_t>(p.L);
    const uint32_t j = static_cast<uint32_t>(repair_ord % static_cast<uint64_t>(p.L));
    return r4_bank_base_freq(p, q) + j * (65535u / p.L);
}

void r4_row_moments(bool ref_shake128,
                    uint32_t m_mom,
                    const uint8_t code_seed[32],
                    uint64_t session_epoch,
                    uint64_t repair_ord,
                    uint32_t out_a[6]) noexcept {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out_a[i] = 0u;
    }
    if (ref_shake128) {
        char label[48];
        size_t pos = 0u;
        label[pos++] = 'R';
        label[pos++] = static_cast<char>('0' + m_mom);
        label[pos++] = '/';
        label[pos++] = '4';
        label[pos++] = '1';
        label[pos++] = '7';
        label[pos++] = '8';
        label[pos++] = '9';
        label[pos++] = '/';
        pos += format_u64_dec(repair_ord, label + pos);
        uint8_t digest[24]{};
        shake128(reinterpret_cast<const uint8_t*>(label), pos, digest, static_cast<size_t>(m_mom) * 4u);
        for (uint32_t i = 0u; i < m_mom; ++i) {
            out_a[i] = load_le32(digest + 4u * i);
        }
        return;
    }
    uint8_t msg[17];
    store_le64(msg, session_epoch);
    store_le64(msg + 8u, repair_ord);

    msg[16] = 0x00u;
    const uint64_t h0 = siphash24_key16(code_seed, msg, 17u);
    out_a[0] = static_cast<uint32_t>(h0);
    out_a[1] = static_cast<uint32_t>(h0 >> 32u);

    msg[16] = 0x01u;
    const uint64_t h1 = siphash24_key16(code_seed + 16u, msg, 17u);
    out_a[2] = static_cast<uint32_t>(h1);
    out_a[3] = static_cast<uint32_t>(h1 >> 32u);

    if (m_mom > 4u) {
        msg[16] = 0x02u;
        const uint64_t h2 = siphash24_key16(code_seed, msg, 17u);
        out_a[4] = static_cast<uint32_t>(h2);
        out_a[5] = static_cast<uint32_t>(h2 >> 32u);
    }
}

uint32_t r4_coeff(bool ref_shake128,
                  uint32_t m_mom,
                  const R4ProfileParams& p,
                  const uint8_t code_seed[32],
                  uint64_t session_epoch,
                  uint64_t repair_ord,
                  uint64_t source_seq) noexcept {
    const uint32_t fr = r4_freq(p, repair_ord);
    const uint32_t s_mod = static_cast<uint32_t>(source_seq % 65535ULL);
    const uint32_t exp_idx = static_cast<uint32_t>((static_cast<uint64_t>(fr) * s_mod) % 65535ULL);
    uint32_t v = static_cast<uint32_t>(serval::gf16_log_exp_tables().exp_table[exp_idx]);

    uint32_t a[6];
    r4_row_moments(ref_shake128, m_mom, code_seed, session_epoch, repair_ord, a);
    const uint16_t y_s = static_cast<uint16_t>(source_seq % static_cast<uint64_t>(p.w));
    uint16_t yp = 1u;
    for (uint32_t i = 0u; i < m_mom; ++i) {
        v ^= gf32_mul_gf16(a[i], yp);
        yp = serval::gf16_mul_log(yp, y_s);
    }
    return v;
}

serval_status_t resolve_v2_kernels(uint32_t isa, const serval::KernelTable*& out_kt) noexcept {
    if (isa == SERVAL_V2_ISA_AUTO) {
        out_kt = &serval::get_kernels();
        return SERVAL_STATUS_OK;
    }
    if (isa > SERVAL_ISA_AVX512_GFNI) {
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

SERVAL_NOINLINE void packet_scale_gf8(const serval::KernelTable& kt,
                                      uint8_t* dst,
                                      const uint8_t* src,
                                      uint8_t c,
                                      size_t coded_bytes) noexcept {
    if (c == 0u) {
        std::memset(dst, 0, coded_bytes);
        return;
    }
    if (c == 1u) {
        if (dst != src) {
            std::memcpy(dst, src, coded_bytes);
        }
        return;
    }
    kt.scale_gf8(dst, src, c, coded_bytes);
}

SERVAL_NOINLINE void packet_mul_add_gf8(const serval::KernelTable& kt,
                                        uint8_t* dst,
                                        const uint8_t* src,
                                        uint8_t c,
                                        size_t coded_bytes) noexcept {
    if (c == 0u) {
        return;
    }
    if (c == 1u) {
        kt.xor_buf(dst, src, coded_bytes);
        return;
    }
    kt.mul_add_gf8(dst, src, c, coded_bytes);
}

SERVAL_NOINLINE void packet_scale_gf16(const serval::KernelTable& kt,
                                       uint8_t* dst,
                                       const uint8_t* src,
                                       uint16_t c,
                                       size_t coded_bytes) noexcept {
    if (c == 0u) {
        std::memset(dst, 0, coded_bytes);
        return;
    }
    if (c == 1u) {
        if (dst != src) {
            std::memcpy(dst, src, coded_bytes);
        }
        return;
    }
    if (c < 256u) {
        kt.scale_gf8(dst, src, static_cast<uint8_t>(c), coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    kt.scale_gf16(dst, dst + half, src, src + half, c, half);
}

SERVAL_NOINLINE void packet_mul_add_gf16(const serval::KernelTable& kt,
                                         uint8_t* dst,
                                         const uint8_t* src,
                                         uint16_t c,
                                         size_t coded_bytes) noexcept {
    if (c == 0u) {
        return;
    }
    if (c == 1u) {
        kt.xor_buf(dst, src, coded_bytes);
        return;
    }
    if (c < 256u) {
        kt.mul_add_gf8(dst, src, static_cast<uint8_t>(c), coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    kt.mul_add_gf16(dst, dst + half, src, src + half, c, half);
}

SERVAL_NOINLINE void packet_scale_gf32(const serval::KernelTable& kt,
                                       uint8_t* dst,
                                       const uint8_t* src,
                                       uint32_t c,
                                       size_t coded_bytes) noexcept {
    if (c == 0u) {
        std::memset(dst, 0, coded_bytes);
        return;
    }
    if (c == 1u) {
        if (dst != src) {
            std::memcpy(dst, src, coded_bytes);
        }
        return;
    }
    if (c < 256u) {
        kt.scale_gf8(dst, src, static_cast<uint8_t>(c), coded_bytes);
        return;
    }
    if (c < 65536u) {
        const size_t half = coded_bytes >> 1u;
        kt.scale_gf16(dst, dst + half, src, src + half, static_cast<uint16_t>(c), half);
        return;
    }
    const size_t q = coded_bytes >> 2u;
    uint8_t* const d[4] = {dst, dst + 2u * q, dst + q, dst + 3u * q};
    const uint8_t* const s[4] = {src, src + 2u * q, src + q, src + 3u * q};
    kt.scale_gf32(d, s, c, q);
}

SERVAL_NOINLINE void packet_mul_add_gf32(const serval::KernelTable& kt,
                                         uint8_t* dst,
                                         const uint8_t* src,
                                         uint32_t c,
                                         size_t coded_bytes) noexcept {
    if (c == 0u) {
        return;
    }
    if (c == 1u) {
        kt.xor_buf(dst, src, coded_bytes);
        return;
    }
    if (c < 256u) {
        kt.mul_add_gf8(dst, src, static_cast<uint8_t>(c), coded_bytes);
        return;
    }
    if (c < 65536u) {
        const size_t half = coded_bytes >> 1u;
        kt.mul_add_gf16(dst, dst + half, src, src + half, static_cast<uint16_t>(c), half);
        return;
    }
    const size_t q = coded_bytes >> 2u;
    uint8_t* const d[4] = {dst, dst + 2u * q, dst + q, dst + 3u * q};
    const uint8_t* const s[4] = {src, src + 2u * q, src + q, src + 3u * q};
    kt.mul_add_gf32(d, s, c, q);
}

namespace detail {

const char* wire_profile_name_impl(serval_wire_profile_t profile) noexcept {
    switch (profile) {
        case SERVAL_WIRE_V1:                      return "V1";
        case SERVAL_WIRE_V2_STREAM_R4:            return "V2_STREAM_R4";
        case SERVAL_WIRE_V2_STREAM_T32:           return "V2_STREAM_T32";
        case SERVAL_WIRE_V2_STREAM_T64:           return "V2_STREAM_T64";
        case SERVAL_WIRE_V2_STREAM_UEP:           return "V2_STREAM_UEP";
        default:                                  return "UnknownProfile";
    }
}

}  // namespace detail

serval_status_t stream_config_default(serval_v2_options_t* out_opts,
                                      serval_wire_profile_t profile,
                                      bool experimental_enabled) noexcept {
    if (out_opts == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (profile == SERVAL_WIRE_V1) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (profile == SERVAL_WIRE_V2_STREAM_T64) {
        if (!experimental_enabled) {
            return SERVAL_STATUS_UNSUPPORTED;
        }
    } else if (profile != SERVAL_WIRE_V2_STREAM_R4 &&
               profile != SERVAL_WIRE_V2_STREAM_T32 &&
               profile != SERVAL_WIRE_V2_STREAM_UEP) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    std::memset(out_opts, 0, sizeof(*out_opts));
    out_opts->struct_size = static_cast<uint32_t>(sizeof(*out_opts));
    out_opts->abi_version = SERVAL_C_ABI_VERSION;
    out_opts->profile = profile;
    out_opts->flags = 0u;
    out_opts->stripe_group_count = 1u;
    out_opts->role = SERVAL_V2_ROLE_UNSPECIFIED;
    out_opts->isa = SERVAL_V2_ISA_AUTO;
    out_opts->coding_law = SERVAL_V2_LAW_DEFAULT;
    out_opts->attempt = 0u;

    if (profile == SERVAL_WIRE_V2_STREAM_R4) {
        out_opts->w = 1024u;
        out_opts->packet_bytes = 1408u;
        out_opts->u_cap = 256u;
        out_opts->v_max = 512u;
        out_opts->reorder_capacity = 64u;
        out_opts->pending_capacity = 64u;
    } else if (profile == SERVAL_WIRE_V2_STREAM_UEP) {
        out_opts->w = 128u;
        out_opts->packet_bytes = 1408u;
        out_opts->u_cap = 64u;
        out_opts->v_max = 128u;
        out_opts->reorder_capacity = 32u;
        out_opts->pending_capacity = 32u;
    } else {
        // STREAM_T32 or STREAM_T64
        out_opts->w = 64u;
        out_opts->packet_bytes = 64u;
        out_opts->u_cap = 32u;
        out_opts->v_max = 64u;
        out_opts->reorder_capacity = 16u;
        out_opts->pending_capacity = 16u;
    }
    return SERVAL_STATUS_OK;
}

serval_status_t stream_uep_config_default(serval_v2_options_t* out_opts,
                                          serval_v2_coding_law_t coding_law) noexcept {
    if (out_opts == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (coding_law != SERVAL_V2_LAW_DEFAULT &&
        coding_law != SERVAL_V2_LAW_UEP_2TIER_EGS &&
        coding_law != SERVAL_V2_LAW_UEP_3TIER_EGS &&
        coding_law != SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY &&
        coding_law != SERVAL_V2_LAW_UEP_GF16_CAUCHY &&
        coding_law != SERVAL_V2_LAW_UEP_GF8_SR_COHORT) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t st = stream_config_default(out_opts, SERVAL_WIRE_V2_STREAM_UEP, true);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    out_opts->coding_law = coding_law;
    out_opts->flags = SERVAL_V2_FLAG_UEP_SEPARATE_TIER;
    return SERVAL_STATUS_OK;
}

serval_status_t validate_stream_options(const serval_v2_options_t* opts,
                                        uint32_t expected_role,
                                        bool experimental_enabled) noexcept {
    if (opts == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->struct_size != sizeof(serval_v2_options_t) ||
        opts->abi_version != SERVAL_C_ABI_VERSION) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!reserved_is_all_zero(opts->reserved)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->profile == SERVAL_WIRE_V1) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->profile == SERVAL_WIRE_V2_STREAM_T64) {
        if (!experimental_enabled) {
            return SERVAL_STATUS_UNSUPPORTED;
        }
    } else if (opts->profile != SERVAL_WIRE_V2_STREAM_R4 &&
               opts->profile != SERVAL_WIRE_V2_STREAM_T32 &&
               opts->profile != SERVAL_WIRE_V2_STREAM_UEP) {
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
    if (opts->isa != SERVAL_V2_ISA_AUTO && opts->isa > SERVAL_ISA_AVX512_GFNI) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->attempt > 15u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->stripe_group_count != 1u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->k != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    if (opts->profile == SERVAL_WIRE_V2_STREAM_R4) {
        constexpr uint32_t kValidFlags =
            SERVAL_V2_FLAG_LAZY_FULL_SCAN | SERVAL_V2_FLAG_REF_SHAKE128 |
            SERVAL_V2_FLAG_M2_LAZY_HORIZON;
        if ((opts->flags & ~kValidFlags) != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->coding_law != SERVAL_V2_LAW_DEFAULT &&
            opts->coding_law != SERVAL_V2_LAW_R4_D5 &&
            opts->coding_law != SERVAL_V2_LAW_R6_ORTHO) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        R4ProfileParams pp{};
        if (!r4_get_profile_params(opts->w, pp)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->packet_bytes == 0u || opts->packet_bytes > 65536u || (opts->packet_bytes % 4u) != 0u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (opts->u_cap == 0u || opts->u_cap > 256u ||
            opts->v_max < opts->u_cap || opts->v_max > 512u ||
            opts->reorder_capacity > 64u || opts->pending_capacity > 64u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    } else if (opts->profile == SERVAL_WIRE_V2_STREAM_UEP) {
        constexpr uint32_t kValidUepFlags =
            SERVAL_V2_FLAG_UEP_PREFIX_TIER |
            SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK |
            SERVAL_V2_FLAG_UEP_SEPARATE_TIER;
        if ((opts->flags & ~kValidUepFlags) != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if ((opts->flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0u &&
            (opts->flags & SERVAL_V2_FLAG_UEP_SEPARATE_TIER) != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const bool is_gf8_law =
            (opts->coding_law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY ||
             opts->coding_law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT);
        if (opts->coding_law != SERVAL_V2_LAW_DEFAULT &&
            opts->coding_law != SERVAL_V2_LAW_UEP_2TIER_EGS &&
            opts->coding_law != SERVAL_V2_LAW_UEP_3TIER_EGS &&
            opts->coding_law != SERVAL_V2_LAW_UEP_GF16_CAUCHY &&
            !is_gf8_law) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t max_w = is_gf8_law ? 240u : 256u;
        if (opts->w < 16u || opts->w > max_w) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t max_pkt =
            ((opts->flags & SERVAL_V2_FLAG_UEP_SEPARATE_TIER) != 0u) ? 16383u : 16384u;
        if (opts->packet_bytes == 0u || opts->packet_bytes > max_pkt) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (opts->u_cap == 0u || opts->u_cap > 256u ||
            opts->v_max < opts->u_cap || opts->v_max > 512u ||
            opts->reorder_capacity > 64u || opts->pending_capacity > 64u ||
            opts->block_id > 4096ULL) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    } else {
        // STREAM_T32 (or experimental STREAM_T64)
        if (opts->flags != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->coding_law != SERVAL_V2_LAW_DEFAULT) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (opts->profile == SERVAL_WIRE_V2_STREAM_T32) {
            if (opts->w != 64u && opts->w != 128u) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
        } else {
            if (opts->w != 64u) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
        }
        if (opts->packet_bytes != 64u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (opts->u_cap == 0u || opts->u_cap > 64u ||
            opts->v_max < opts->u_cap || opts->v_max > 128u ||
            opts->reorder_capacity > 64u || opts->pending_capacity > 64u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    return SERVAL_STATUS_OK;
}

}  // namespace serval::v2
