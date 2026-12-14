// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure-baseline PRF, HKDF-SHA256, SipHash-2-4, SHAKE128, exact Python MT19937,
// frozen 16-attempt PC6/PC5 support sampler, and dynamic precode/tag builder.
// ZERO SIMD intrinsics, ZERO tzcnt/lzcnt/popcnt, ZERO .init_array, ZERO heap.

#include "internal/v2_fountain/v2_fountain_internal.hpp"

#include <cstring>
#include <new>
#include <type_traits>

namespace serval {
namespace v2 {
namespace fountain {

namespace {

inline constexpr uint64_t kMask48 = (uint64_t{1u} << 48u) - 1u;

[[nodiscard]] inline uint64_t rotl64(uint64_t x, uint32_t b) noexcept {
    return (x << b) | (x >> (64u - b));
}

[[nodiscard]] inline uint32_t rotr32(uint32_t x, uint32_t b) noexcept {
    return (x >> b) | (x << (32u - b));
}

[[nodiscard]] inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(load_le32(p)) |
           (static_cast<uint64_t>(load_le32(p + 4)) << 32u);
}

[[nodiscard]] inline uint32_t load_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void store_le64(uint8_t* p, uint64_t v) noexcept {
    store_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    store_le32(p + 4, static_cast<uint32_t>(v >> 32u));
}

inline void store_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void store_be64(uint8_t* p, uint64_t v) noexcept {
    store_be32(p, static_cast<uint32_t>(v >> 32u));
    store_be32(p + 4, static_cast<uint32_t>(v & 0xFFFFFFFFu));
}

inline size_t align_up_64(size_t v) noexcept {
    return (v + 63u) & ~size_t{63u};
}

template <typename T>
inline T* start_trivial_array(void* raw, size_t count) noexcept {
    static_assert(std::is_trivially_default_constructible_v<T> &&
                      std::is_trivially_destructible_v<T>,
                  "start_trivial_array requires trivial types");
    return ::new (raw) T[count];
}

// ============================================================================
// SipHash-2-4 Core
// ============================================================================

inline void sipround(uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3) noexcept {
    v0 += v1;
    v1 = rotl64(v1, 13u) ^ v0;
    v0 = rotl64(v0, 32u);
    v2 += v3;
    v3 = rotl64(v3, 16u) ^ v2;
    v0 += v3;
    v3 = rotl64(v3, 21u) ^ v0;
    v2 += v1;
    v1 = rotl64(v1, 17u) ^ v2;
    v2 = rotl64(v2, 32u);
}

// ============================================================================
// FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256
// ============================================================================

inline constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

struct Sha256State {
    uint32_t h[8];
    uint64_t total_bytes;
    uint8_t  buf[64];
    size_t   buf_len;
};

void sha256_compress(uint32_t h[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (uint32_t i = 0u; i < 16u; ++i) {
        w[i] = load_be32(block + static_cast<size_t>(i) * 4u);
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

    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

void sha256_init(Sha256State* st) noexcept {
    st->h[0] = 0x6a09e667u; st->h[1] = 0xbb67ae85u;
    st->h[2] = 0x3c6ef372u; st->h[3] = 0xa54ff53au;
    st->h[4] = 0x510e527fu; st->h[5] = 0x9b05688cu;
    st->h[6] = 0x1f83d9abu; st->h[7] = 0x5be0cd19u;
    st->total_bytes = 0u;
    st->buf_len = 0u;
}

void sha256_update(Sha256State* st, const uint8_t* data, size_t len) noexcept {
    st->total_bytes += static_cast<uint64_t>(len);
    size_t pos = 0u;
    if (st->buf_len > 0u) {
        const size_t take = (64u - st->buf_len < len) ? (64u - st->buf_len) : len;
        std::memcpy(st->buf + st->buf_len, data, take);
        st->buf_len += take;
        pos += take;
        if (st->buf_len == 64u) {
            sha256_compress(st->h, st->buf);
            st->buf_len = 0u;
        }
    }
    while (pos + 64u <= len) {
        sha256_compress(st->h, data + pos);
        pos += 64u;
    }
    if (pos < len) {
        st->buf_len = len - pos;
        std::memcpy(st->buf, data + pos, st->buf_len);
    }
}

void sha256_final(Sha256State* st, uint8_t out[32]) noexcept {
    const uint64_t total_bits = st->total_bytes * 8u;
    st->buf[st->buf_len++] = 0x80u;
    if (st->buf_len > 56u) {
        std::memset(st->buf + st->buf_len, 0, 64u - st->buf_len);
        sha256_compress(st->h, st->buf);
        st->buf_len = 0u;
    }
    std::memset(st->buf + st->buf_len, 0, 56u - st->buf_len);
    store_be64(st->buf + 56u, total_bits);
    sha256_compress(st->h, st->buf);
    for (uint32_t i = 0u; i < 8u; ++i) {
        store_be32(out + static_cast<size_t>(i) * 4u, st->h[i]);
    }
}

void hmac_sha256(const uint8_t* key,
                 size_t key_len,
                 const uint8_t* msg1,
                 size_t msg1_len,
                 const uint8_t* msg2,
                 size_t msg2_len,
                 uint8_t out[32]) noexcept {
    uint8_t kblock[64];
    std::memset(kblock, 0, 64u);
    if (key_len > 64u) {
        sha256_hash(key, key_len, kblock);
    } else if (key_len > 0u) {
        std::memcpy(kblock, key, key_len);
    }

    uint8_t ipad[64];
    uint8_t opad[64];
    for (size_t i = 0u; i < 64u; ++i) {
        ipad[i] = static_cast<uint8_t>(kblock[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(kblock[i] ^ 0x5Cu);
    }

    uint8_t inner[32];
    Sha256State st;
    sha256_init(&st);
    sha256_update(&st, ipad, 64u);
    if (msg1_len > 0u) sha256_update(&st, msg1, msg1_len);
    if (msg2_len > 0u) sha256_update(&st, msg2, msg2_len);
    sha256_final(&st, inner);

    sha256_init(&st);
    sha256_update(&st, opad, 64u);
    sha256_update(&st, inner, 32u);
    sha256_final(&st, out);
}

// ============================================================================
// FIPS 202 Keccak-f[1600] / SHAKE128
// ============================================================================

inline constexpr uint64_t kKeccakRC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

inline constexpr uint32_t kKeccakRot[24] = {
    1u, 3u, 6u, 10u, 15u, 21u, 28u, 36u, 45u, 55u, 2u, 14u,
    27u, 41u, 56u, 8u, 25u, 43u, 62u, 18u, 39u, 61u, 20u, 44u
};

inline constexpr uint32_t kKeccakPi[24] = {
    10u, 7u, 11u, 17u, 18u, 3u, 5u, 16u, 8u, 21u, 24u, 4u,
    15u, 23u, 19u, 13u, 12u, 2u, 20u, 14u, 22u, 9u, 6u, 1u
};

void keccak_f1600(uint64_t s[25]) noexcept {
    for (uint32_t round = 0u; round < 24u; ++round) {
        uint64_t bc[5];
        for (uint32_t i = 0u; i < 5u; ++i) {
            bc[i] = s[i] ^ s[i + 5u] ^ s[i + 10u] ^ s[i + 15u] ^ s[i + 20u];
        }
        for (uint32_t i = 0u; i < 5u; ++i) {
            const uint64_t t = bc[(i + 4u) % 5u] ^ rotl64(bc[(i + 1u) % 5u], 1u);
            for (uint32_t j = 0u; j < 25u; j += 5u) {
                s[j + i] ^= t;
            }
        }
        uint64_t t = s[1];
        for (uint32_t i = 0u; i < 24u; ++i) {
            const uint32_t j = kKeccakPi[i];
            const uint64_t tmp = s[j];
            s[j] = rotl64(t, kKeccakRot[i]);
            t = tmp;
        }
        for (uint32_t j = 0u; j < 25u; j += 5u) {
            for (uint32_t i = 0u; i < 5u; ++i) bc[i] = s[j + i];
            for (uint32_t i = 0u; i < 5u; ++i) {
                s[j + i] ^= (~bc[(i + 1u) % 5u]) & bc[(i + 2u) % 5u];
            }
        }
        s[0] ^= kKeccakRC[round];
    }
}

// ============================================================================
// CPython-Exact MT19937 (strictly for SERVAL_V2_FLAG_REF_SHAKE128 reference mode)
// ============================================================================

struct PyMt19937 {
    static constexpr uint32_t N = 624u;
    static constexpr uint32_t M = 397u;
    uint32_t mt[N];
    uint32_t idx;

    void init_seed_u32(uint32_t seed) noexcept {
        mt[0] = 19650218u;
        for (uint32_t i = 1u; i < N; ++i) {
            mt[i] = 1812433253u * (mt[i - 1u] ^ (mt[i - 1u] >> 30u)) + i;
        }
        idx = N;

        uint32_t i = 1u;
        uint32_t j = 0u;
        const uint32_t init_key[1] = {seed};
        for (uint32_t k = N; k > 0u; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1u] ^ (mt[i - 1u] >> 30u)) * 1664525u)) + init_key[j] + j;
            ++i;
            ++j;
            if (i >= N) {
                mt[0] = mt[N - 1u];
                i = 1u;
            }
            if (j >= 1u) j = 0u;
        }
        for (uint32_t k = N - 1u; k > 0u; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1u] ^ (mt[i - 1u] >> 30u)) * 1566083941u)) - i;
            ++i;
            if (i >= N) {
                mt[0] = mt[N - 1u];
                i = 1u;
            }
        }
        mt[0] = 0x80000000u;
    }

    uint32_t next_u32() noexcept {
        if (idx >= N) {
            for (uint32_t kk = 0u; kk < N - M; ++kk) {
                const uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1u] & 0x7FFFFFFFu);
                mt[kk] = mt[kk + M] ^ (y >> 1u) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
            }
            for (uint32_t kk = N - M; kk < N - 1u; ++kk) {
                const uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1u] & 0x7FFFFFFFu);
                mt[kk] = mt[kk + M - N] ^ (y >> 1u) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
            }
            const uint32_t y = (mt[N - 1u] & 0x80000000u) | (mt[0] & 0x7FFFFFFFu);
            mt[N - 1u] = mt[M - 1u] ^ (y >> 1u) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
            idx = 0u;
        }
        uint32_t y = mt[idx++];
        y ^= (y >> 11u);
        y ^= (y << 7u) & 0x9D2C5680u;
        y ^= (y << 15u) & 0xEFC60000u;
        y ^= (y >> 18u);
        return y;
    }

    uint32_t getrandbits_le32(uint32_t bits) noexcept {
        if (bits == 0u) return 0u;
        return next_u32() >> (32u - bits);
    }

    Tag96 getrandbits_96() noexcept {
        const uint32_t w0 = next_u32();
        const uint32_t w1 = next_u32();
        const uint32_t w2 = next_u32();
        const uint64_t lo64 = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32u);
        Tag96 t;
        t.a = lo64 & kMask48;
        t.b = (lo64 >> 48u) | (static_cast<uint64_t>(w2) << 16u);
        return t;
    }

    uint32_t randbelow(uint32_t bound) noexcept {
        const uint32_t bits = portable_bit_length64(static_cast<uint64_t>(bound));
        uint32_t r = getrandbits_le32(bits);
        while (r >= bound) {
            r = getrandbits_le32(bits);
        }
        return r;
    }
};

// Format decimal uint32_t into buf without libc locale overhead.
size_t format_u32(char* buf, uint32_t v) noexcept {
    char tmp[16];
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

// Exact multiply-high (a * b) >> 64 without relying on non-standard types if unavailable.
[[nodiscard]] inline uint64_t mulhi_u64(uint64_t a, uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64u);
#else
    const uint64_t a_lo = a & 0xFFFFFFFFu;
    const uint64_t a_hi = a >> 32u;
    const uint64_t b_lo = b & 0xFFFFFFFFu;
    const uint64_t b_hi = b >> 32u;
    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;
    const uint64_t mid = (p0 >> 32u) + (p1 & 0xFFFFFFFFu) + (p2 & 0xFFFFFFFFu);
    return p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
#endif
}

// SipHash-2-4 counter stream helper for production precode & tag generation.
struct SipStream {
    uint64_t k0;
    uint64_t k1;
    uint64_t ctr;

    uint64_t next_u64() noexcept {
        return siphash24_u64(k0, k1, ctr++);
    }

    uint32_t next_uniform(uint32_t bound) noexcept {
        // Exact 32-bit Lemire rejection on bound > 0 (division-free fast path).
        for (;;) {
            const uint32_t x = static_cast<uint32_t>(next_u64());
            const uint64_t m = static_cast<uint64_t>(x) * static_cast<uint64_t>(bound);
            const uint32_t l = static_cast<uint32_t>(m);
            if (l < bound) {
                const uint32_t threshold = static_cast<uint32_t>((uint64_t{1u} << 32u) % bound);
                if (l < threshold) {
                    continue;
                }
            }
            return static_cast<uint32_t>(m >> 32u);
        }
    }
};

struct SipStreamBatch {
    uint64_t k0;
    uint64_t k1;
    uint64_t ctr;
    const V2FountainKernelTable* kt;
    uint32_t pos;
    uint64_t buf[64];

    void init(uint64_t key0, uint64_t key1, const V2FountainKernelTable* table) noexcept {
        k0 = key0;
        k1 = key1;
        ctr = 0u;
        kt = table;
        pos = 64u;
    }

    uint64_t next_u64() noexcept {
        if (pos == 64u) {
            uint64_t msgs[64];
            for (uint32_t i = 0u; i < 64u; ++i) {
                msgs[i] = ctr + i;
            }
            ctr += 64u;
            kt->siphash24_batch(k0, k1, msgs, buf, 64u);
            pos = 0u;
        }
        return buf[pos++];
    }

    uint32_t next_uniform(uint32_t bound) noexcept {
        for (;;) {
            const uint32_t x = static_cast<uint32_t>(next_u64());
            const uint64_t m = static_cast<uint64_t>(x) * static_cast<uint64_t>(bound);
            const uint32_t l = static_cast<uint32_t>(m);
            if (l < bound) {
                const uint32_t threshold = static_cast<uint32_t>((uint64_t{1u} << 32u) % bound);
                if (l < threshold) {
                    continue;
                }
            }
            return static_cast<uint32_t>(m >> 32u);
        }
    }
};

}  // namespace

// ============================================================================
// Portable Bit Helpers (ZERO tzcnt / lzcnt / popcnt in BASELINE TUs)
// ============================================================================

uint32_t portable_ctz64(uint64_t x) noexcept {
    if (x == 0u) return 64u;
#if !defined(_M_ARM64EC) && !defined(__arm64ec__) && \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    // Plain baseline x86-64 BSFQ (48 0f bc, NO f3 0f bc tzcnt/rep-bsf under -mtune=znver5!).
    uint64_t r = 0u;
    __asm__("{bsfq %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x));
    return static_cast<uint32_t>(r);
#else
    static constexpr uint8_t kDeBruijn64Table[64] = {
         0u,  1u, 48u,  2u, 57u, 49u, 28u,  3u,
        61u, 58u, 50u, 42u, 38u, 29u, 17u,  4u,
        62u, 55u, 59u, 36u, 53u, 51u, 43u, 22u,
        45u, 39u, 33u, 30u, 24u, 18u, 12u,  5u,
        63u, 47u, 56u, 27u, 60u, 41u, 37u, 16u,
        54u, 35u, 52u, 21u, 44u, 32u, 23u, 11u,
        46u, 26u, 40u, 15u, 34u, 20u, 31u, 10u,
        25u, 14u, 19u,  9u, 13u,  8u,  7u,  6u
    };
    const uint64_t lsb = x & (0u - x);
    return static_cast<uint32_t>(
        kDeBruijn64Table[(lsb * 0x03F79D71B4CB0A89ULL) >> 58u]);
#endif
}

uint32_t portable_bit_length64(uint64_t x) noexcept {
    if (x == 0u) return 0u;
    uint32_t r = 1u;
    if (x >= (uint64_t{1u} << 32u)) { x >>= 32u; r += 32u; }
    if (x >= (uint64_t{1u} << 16u)) { x >>= 16u; r += 16u; }
    if (x >= (uint64_t{1u} <<  8u)) { x >>=  8u; r +=  8u; }
    if (x >= (uint64_t{1u} <<  4u)) { x >>=  4u; r +=  4u; }
    if (x >= (uint64_t{1u} <<  2u)) { x >>=  2u; r +=  2u; }
    if (x >= (uint64_t{1u} <<  1u)) { r += 1u; }
    return r;
}

uint32_t portable_popcount32(uint32_t x) noexcept {
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    x = (x + (x >> 4u)) & 0x0F0F0F0Fu;
    return (x * 0x01010101u) >> 24u;
}

uint32_t portable_popcount64(uint64_t x) noexcept {
    x = x - ((x >> 1u) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2u) & 0x3333333333333333ULL);
    x = (x + (x >> 4u)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<uint32_t>((x * 0x0101010101010101ULL) >> 56u);
}

// ============================================================================
// Parameters & Public PRF Helpers
// ============================================================================

bool get_pc_params(uint32_t k, PcParams* out) noexcept {
    if (out == nullptr) return false;
    if (k == 1024u) {
        *out = PcParams{1024u, 72u, 48u, 1144u, 104u, 1040u, 67u, 2u, 1u, 1u, 20u, 192u, 6u};
        return true;
    }
    if (k == 4096u) {
        *out = PcParams{4096u, 355u, 48u, 4499u, 253u, 4246u, 87u, 2u, 1u, 2u, 24u, 416u, 5u};
        return true;
    }
    if (k == 16384u) {
        *out = PcParams{16384u, 1622u, 48u, 18054u, 253u, 17801u, 80u, 3u, 2u, 1u, 24u, 800u, 5u};
        return true;
    }
    return false;
}

uint64_t siphash24_u64(uint64_t k0, uint64_t k1, uint64_t msg_le) noexcept {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    v3 ^= msg_le;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    v0 ^= msg_le;

    const uint64_t b = uint64_t{8u} << 56u;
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

uint64_t siphash24_bytes(uint64_t k0, uint64_t k1, const uint8_t* data, size_t len) noexcept {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    const size_t full_blocks = len & ~size_t{7u};
    for (size_t i = 0u; i < full_blocks; i += 8u) {
        const uint64_t m = load_le64(data + i);
        v3 ^= m;
        sipround(v0, v1, v2, v3);
        sipround(v0, v1, v2, v3);
        v0 ^= m;
    }

    uint64_t b = static_cast<uint64_t>(len & 0xFFu) << 56u;
    const size_t rem = len - full_blocks;
    for (size_t i = 0u; i < rem; ++i) {
        b |= static_cast<uint64_t>(data[full_blocks + i]) << (8u * i);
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

void sha256_hash(const uint8_t* data, size_t len, uint8_t out[32]) noexcept {
    Sha256State st;
    sha256_init(&st);
    if (len > 0u) sha256_update(&st, data, len);
    sha256_final(&st, out);
}

void hkdf_sha256_expand_16(const uint8_t salt[32],
                           const uint8_t ikm[32],
                           const uint8_t* info,
                           size_t info_len,
                           uint8_t out_okm[16]) noexcept {
    uint8_t prk[32];
    hmac_sha256(salt, 32u, ikm, 32u, nullptr, 0u, prk);
    const uint8_t one = 0x01u;
    uint8_t t1[32];
    hmac_sha256(prk, 32u, info, info_len, &one, 1u, t1);
    std::memcpy(out_okm, t1, 16u);
}

void shake128_digest(const uint8_t* input, size_t input_len, uint8_t* out, size_t out_len) noexcept {
    static constexpr size_t kRate = 168u;  // 1344 bits
    uint64_t state[25];
    std::memset(state, 0, sizeof(state));

    size_t pos = 0u;
    while (pos + kRate <= input_len) {
        for (size_t i = 0u; i < kRate / 8u; ++i) {
            state[i] ^= load_le64(input + pos + i * 8u);
        }
        keccak_f1600(state);
        pos += kRate;
    }

    uint8_t block[kRate];
    std::memset(block, 0, kRate);
    const size_t rem = input_len - pos;
    if (rem > 0u) {
        std::memcpy(block, input + pos, rem);
    }
    block[rem] ^= 0x1Fu;
    block[kRate - 1u] ^= 0x80u;
    for (size_t i = 0u; i < kRate / 8u; ++i) {
        state[i] ^= load_le64(block + i * 8u);
    }
    keccak_f1600(state);

    size_t out_pos = 0u;
    while (out_pos < out_len) {
        uint8_t squeezed[kRate];
        for (size_t i = 0u; i < kRate / 8u; ++i) {
            store_le64(squeezed + i * 8u, state[i]);
        }
        const size_t take = (out_len - out_pos < kRate) ? (out_len - out_pos) : kRate;
        std::memcpy(out + out_pos, squeezed, take);
        out_pos += take;
        if (out_pos < out_len) {
            keccak_f1600(state);
        }
    }
}

void derive_pc_prf_keys(const Options& opts, PcPrfKeys* out) noexcept {
    out->use_ref_shake128 = (opts.flags & kFlagRefShake128) != 0u;
    if (out->use_ref_shake128) {
        out->sup_k0 = out->sup_k1 = 0u;
        out->chk_k0 = out->chk_k1 = 0u;
        out->tag_k0 = out->tag_k1 = 0u;
        return;
    }

    uint8_t zero_salt[32];
    std::memset(zero_salt, 0, sizeof(zero_salt));

    auto derive_one = [&](const char tag17[17], uint64_t* k0, uint64_t* k1) noexcept {
        uint8_t info[37];
        std::memcpy(info, tag17, 17u);  // includes trailing NUL
        store_le32(info + 17u, opts.profile);
        store_le32(info + 21u, opts.k);
        store_le64(info + 25u, opts.session_epoch);
        store_le32(info + 33u, opts.attempt);
        uint8_t okm[16];
        hkdf_sha256_expand_16(zero_salt, opts.code_seed, info, sizeof(info), okm);
        *k0 = load_le64(okm);
        *k1 = load_le64(okm + 8u);
    };

    // Exact frozen 37-byte domain strings
    derive_one("SERVAL-V2-PC-SUP", &out->sup_k0, &out->sup_k1);
    derive_one("SERVAL-V2-PC-CHK", &out->chk_k0, &out->chk_k1);
    derive_one("SERVAL-V2-PC-TAG", &out->tag_k0, &out->tag_k1);
}

// ============================================================================
// Frozen PC6/PC5 support(K, id) Sampler (Production SipHash + Ref SHAKE128)
// ============================================================================

int32_t sample_pc_support(const PcParams& pm,
                          const PcPrfKeys& keys,
                          uint32_t pkt_id,
                          uint16_t out_cols[6],
                          uint8_t* out_deg,
                          uint32_t* out_retry_used) noexcept {
    if (keys.use_ref_shake128) {
        // Canonical reference SHAKE128("90210/{k}/{i}") -> 7 x u64 LE
        char msg[40];
        size_t pos = 0u;
        std::memcpy(msg, "90210/", 6u);
        pos += 6u;
        pos += format_u32(msg + pos, pm.k);
        msg[pos++] = '/';
        pos += format_u32(msg + pos, pkt_id);

        uint8_t dig[56];
        shake128_digest(reinterpret_cast<const uint8_t*>(msg), pos, dig, sizeof(dig));
        uint64_t b[7];
        for (uint32_t i = 0u; i < 7u; ++i) {
            b[i] = load_le64(dig + static_cast<size_t>(i) * 8u);
        }

        const uint32_t sel = static_cast<uint32_t>(b[6] & 31u);
        uint32_t d = 0u, hp = 0u;
        if (pm.k == 1024u) {
            if (sel < 17u)      { d = 2u; hp = 4u; }
            else if (sel < 20u) { d = 3u; hp = 2u; }
            else                { d = 6u; hp = 0u; }
        } else if (pm.k == 4096u) {
            if (sel < 15u)      { d = 2u; hp = 3u; }
            else if (sel < 19u) { d = 3u; hp = 2u; }
            else                { d = 5u; hp = 0u; }
        } else {
            if (sel < 15u)      { d = 2u; hp = 3u; }
            else if (sel < 20u) { d = 3u; hp = 2u; }
            else                { d = 5u; hp = 0u; }
        }

        uint32_t cnt = 0u;
        const uint32_t bases[2] = {0u, pm.a};
        const uint32_t pops[2]  = {pm.a, pm.p};
        const uint32_t take[2]  = {d, hp};

        for (uint32_t seg = 0u; seg < 2u; ++seg) {
            const uint32_t base = bases[seg];
            const uint32_t m    = pops[seg];
            const uint32_t t    = take[seg];
            for (uint32_t j = m - t; j < m; ++j) {
                const uint32_t x = base + static_cast<uint32_t>(mulhi_u64(b[cnt], static_cast<uint64_t>(j + 1u)));
                bool exists = false;
                for (uint32_t prev = 0u; prev < cnt; ++prev) {
                    if (out_cols[prev] == static_cast<uint16_t>(x)) {
                        exists = true;
                        break;
                    }
                }
                out_cols[cnt++] = static_cast<uint16_t>(exists ? (base + j) : x);
            }
        }
        *out_deg = static_cast<uint8_t>(cnt);
        if (out_retry_used != nullptr) *out_retry_used = 0u;
        return kStatusOk;
    }

    // Production keyed mode (16 total attempts: retry in 0..15).
    const uint32_t w = pm.draw_w;  // 20 (K=1024) or 24 (K=4096/16384)
    const uint64_t w_pow = uint64_t{1u} << w;
    const uint64_t w_mask = w_pow - 1u;

    uint32_t d = 0u, hp = 0u;
    const uint32_t bases[2] = {0u, pm.a};
    const uint32_t pops[2]  = {pm.a, pm.p};

    for (uint32_t retry = 0u; retry < 16u; ++retry) {
        const uint64_t m0 = static_cast<uint64_t>(pkt_id) | (static_cast<uint64_t>(2u * retry) << 32u);
        const uint64_t m1 = static_cast<uint64_t>(pkt_id) | (static_cast<uint64_t>(2u * retry + 1u) << 32u);
        const uint64_t lo = siphash24_u64(keys.sup_k0, keys.sup_k1, m0);
        const uint64_t hi = siphash24_u64(keys.sup_k0, keys.sup_k1, m1);

        if (retry == 0u) {
            const uint32_t sel = static_cast<uint32_t>(lo & 0x1Fu);
            if (pm.k == 1024u) {
                if (sel < 17u)      { d = 2u; hp = 4u; }
                else if (sel < 20u) { d = 3u; hp = 2u; }
                else                { d = 6u; hp = 0u; }
            } else if (pm.k == 4096u) {
                if (sel < 15u)      { d = 2u; hp = 3u; }
                else if (sel < 19u) { d = 3u; hp = 2u; }
                else                { d = 5u; hp = 0u; }
            } else {
                if (sel < 15u)      { d = 2u; hp = 3u; }
                else if (sel < 20u) { d = 3u; hp = 2u; }
                else                { d = 5u; hp = 0u; }
            }
        }

        const uint32_t take[2] = {d, hp};
        uint32_t cnt = 0u;
        bool group_ok = true;

        for (uint32_t seg = 0u; seg < 2u; ++seg) {
            const uint32_t base = bases[seg];
            const uint32_t m    = pops[seg];
            const uint32_t t_cnt = take[seg];
            for (uint32_t j = m - t_cnt; j < m; ++j) {
                const uint32_t bit_off = 5u + cnt * w;
                uint64_t x_t = 0u;
                if (bit_off < 64u) {
                    x_t = lo >> bit_off;
                    if (bit_off + w > 64u) {
                        x_t |= hi << (64u - bit_off);
                    }
                } else {
                    x_t = hi >> (bit_off - 64u);
                }
                x_t &= w_mask;

                const uint64_t R_t = static_cast<uint64_t>(j + 1u);
                const uint64_t prod = x_t * R_t;
                const uint64_t rem = prod & w_mask;
                if (rem < R_t && rem < (w_pow % R_t)) {
                    group_ok = false;
                }
                const uint32_t pos = base + static_cast<uint32_t>(prod >> w);
                bool exists = false;
                for (uint32_t prev = 0u; prev < cnt; ++prev) {
                    if (out_cols[prev] == static_cast<uint16_t>(pos)) {
                        exists = true;
                        break;
                    }
                }
                out_cols[cnt++] = static_cast<uint16_t>(exists ? (base + j) : pos);
            }
        }

        if (group_ok) {
            *out_deg = static_cast<uint8_t>(cnt);
            if (out_retry_used != nullptr) *out_retry_used = retry;
            return kStatusOk;
        }
    }

    return kStatusInternalError;
}

int32_t sample_pc_support_batch(const PcParams& pm,
                                const PcPrfKeys& keys,
                                const V2FountainKernelTable& kt,
                                const uint32_t* pkt_ids,
                                uint32_t id_base,
                                size_t count,
                                uint16_t* out_supp) noexcept {
    const uint32_t stride = pm.max_supp_deg;
    if (keys.use_ref_shake128) {
        for (size_t i = 0u; i < count; ++i) {
            uint16_t tmp_cols[6] = {};
            uint8_t deg = 0u;
            const uint32_t id = (pkt_ids != nullptr) ? pkt_ids[i] : (id_base + static_cast<uint32_t>(i));
            const int32_t rc = sample_pc_support(pm, keys, id, tmp_cols, &deg);
            if (rc != kStatusOk) return rc;
            uint16_t* dst = out_supp + i * stride;
            for (uint32_t j = 0u; j < deg; ++j) dst[j] = tmp_cols[j];
            if (stride == 6u && deg == 5u) dst[5] = 0xFFFFu;
        }
        return kStatusOk;
    }

    const uint32_t w = pm.draw_w;
    const uint64_t w_pow = uint64_t{1u} << w;
    const uint64_t w_mask = w_pow - 1u;
    const uint32_t bases[2] = {0u, pm.a};
    const uint32_t pops[2]  = {pm.a, pm.p};

    constexpr size_t kChunk = 32u;
    uint64_t msgs[kChunk * 2u];
    uint64_t outs[kChunk * 2u];

    size_t idx = 0u;
    while (idx < count) {
        const size_t n = (count - idx < kChunk) ? (count - idx) : kChunk;
        for (size_t b = 0u; b < n; ++b) {
            const uint32_t id = (pkt_ids != nullptr)
                ? pkt_ids[idx + b]
                : (id_base + static_cast<uint32_t>(idx + b));
            msgs[2u * b + 0u] = static_cast<uint64_t>(id);
            msgs[2u * b + 1u] = static_cast<uint64_t>(id) | (uint64_t{1u} << 32u);
        }
        kt.siphash24_batch(keys.sup_k0, keys.sup_k1, msgs, outs, 2u * n);

        for (size_t b = 0u; b < n; ++b) {
            const uint64_t lo = outs[2u * b + 0u];
            const uint64_t hi = outs[2u * b + 1u];
            const uint32_t sel = static_cast<uint32_t>(lo & 0x1Fu);
            uint32_t d = 0u, hp = 0u;
            if (pm.k == 1024u) {
                if (sel < 17u)      { d = 2u; hp = 4u; }
                else if (sel < 20u) { d = 3u; hp = 2u; }
                else                { d = 6u; hp = 0u; }
            } else if (pm.k == 4096u) {
                if (sel < 15u)      { d = 2u; hp = 3u; }
                else if (sel < 19u) { d = 3u; hp = 2u; }
                else                { d = 5u; hp = 0u; }
            } else {
                if (sel < 15u)      { d = 2u; hp = 3u; }
                else if (sel < 20u) { d = 3u; hp = 2u; }
                else                { d = 5u; hp = 0u; }
            }

            uint16_t* dst = out_supp + (idx + b) * stride;
            const uint32_t take[2] = {d, hp};
            uint32_t cnt = 0u;
            bool group_ok = true;

            for (uint32_t seg = 0u; seg < 2u; ++seg) {
                const uint32_t base = bases[seg];
                const uint32_t m    = pops[seg];
                const uint32_t t_cnt = take[seg];
                for (uint32_t j = m - t_cnt; j < m; ++j) {
                    const uint32_t bit_off = 5u + cnt * w;
                    uint64_t x_t = 0u;
                    if (bit_off < 64u) {
                        x_t = lo >> bit_off;
                        if (bit_off + w > 64u) {
                            x_t |= hi << (64u - bit_off);
                        }
                    } else {
                        x_t = hi >> (bit_off - 64u);
                    }
                    x_t &= w_mask;

                    const uint64_t R_t = static_cast<uint64_t>(j + 1u);
                    const uint64_t prod = x_t * R_t;
                    const uint64_t rem = prod & w_mask;
                    if (rem < R_t && rem < (w_pow % R_t)) {
                        group_ok = false;
                        break;
                    }
                    const uint16_t pos = static_cast<uint16_t>(base + static_cast<uint32_t>(prod >> w));
                    bool exists = false;
                    for (uint32_t prev = 0u; prev < cnt; ++prev) {
                        if (dst[prev] == pos) {
                            exists = true;
                            break;
                        }
                    }
                    dst[cnt++] = exists ? static_cast<uint16_t>(base + j) : pos;
                }
                if (!group_ok) break;
            }

            if (group_ok) {
                if (stride == 6u && cnt == 5u) dst[5] = 0xFFFFu;
            } else {
                uint16_t tmp_cols[6] = {};
                uint8_t deg = 0u;
                const uint32_t id = (pkt_ids != nullptr)
                    ? pkt_ids[idx + b]
                    : (id_base + static_cast<uint32_t>(idx + b));
                const int32_t rc = sample_pc_support(pm, keys, id, tmp_cols, &deg);
                if (rc != kStatusOk) return rc;
                for (uint32_t j = 0u; j < deg; ++j) dst[j] = tmp_cols[j];
                if (stride == 6u && deg == 5u) dst[5] = 0xFFFFu;
            }
        }
        idx += n;
    }
    return kStatusOk;
}

// ============================================================================
// Dynamic Precode CSR & Latin/Triple Tag Builder
// ============================================================================

size_t build_pc_precode_scratch_bytes(const PcParams& pm) noexcept {
    // Pass 1 (precode CSR build): col_deg[n] (u8) + col_rows[n * (c0+c1)] (u16) + row_deg[s] (u32) + cursor[s] (u32)
    const size_t max_col_deg = static_cast<size_t>(pm.c0 + pm.c1);
    const size_t pass1 = align_up_64(static_cast<size_t>(pm.n)) +
                         align_up_64(static_cast<size_t>(pm.n) * max_col_deg * sizeof(uint16_t)) +
                         align_up_64(static_cast<size_t>(pm.s) * sizeof(uint32_t)) +
                         align_up_64(static_cast<size_t>(pm.s) * sizeof(uint32_t));
    // Pass 2 (tag sampling without replacement):
    //   K=1024 (pop=4489): 8,978 B uint16_t pool (or 568 B bitset in reference mode)
    //   K=4096 (pop=7569): 15,138 B uint16_t pool
    //   K=16384 (pop=512000): 64,000 B bitset
    size_t pass2 = 0u;
    if (pm.tag_dim == 2u) {
        const size_t pop = static_cast<size_t>(pm.tag_m) * static_cast<size_t>(pm.tag_m);
        pass2 = align_up_64(pop * sizeof(uint16_t));
    } else {
        const size_t pop = static_cast<size_t>(pm.tag_m) * static_cast<size_t>(pm.tag_m) *
                           static_cast<size_t>(pm.tag_m);
        pass2 = align_up_64((pop + 7u) / 8u);
    }
    return (pass1 > pass2) ? pass1 : pass2;
}

int32_t build_pc_precode_and_tags_kt(const PcParams& pm,
                                     const PcPrfKeys& keys,
                                     const V2FountainKernelTable& kt,
                                     uint32_t* precode_offsets,
                                     uint16_t* precode_cols,
                                     uint32_t* out_nnz,
                                     uint16_t* tag_coords_latin,
                                     uint8_t* tag_coords_triple,
                                     Tag96* tag_R,
                                     void* scratch,
                                     size_t scratch_bytes) noexcept {
    if (keys.use_ref_shake128) {
        return build_pc_precode_and_tags(pm, keys, precode_offsets, precode_cols, out_nnz,
                                         tag_coords_latin, tag_coords_triple, tag_R,
                                         scratch, scratch_bytes);
    }
    if (scratch_bytes < build_pc_precode_scratch_bytes(pm)) {
        return kStatusWorkspaceTooSmall;
    }

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const uint32_t max_d = pm.c0 + pm.c1;

    size_t off = 0u;
    uint8_t* col_deg = start_trivial_array<uint8_t>(base + off, static_cast<size_t>(pm.n));
    off += align_up_64(static_cast<size_t>(pm.n));
    uint16_t* col_rows = start_trivial_array<uint16_t>(
        base + off, static_cast<size_t>(pm.n) * static_cast<size_t>(max_d));
    off += align_up_64(static_cast<size_t>(pm.n) * static_cast<size_t>(max_d) * sizeof(uint16_t));
    uint32_t* row_deg = start_trivial_array<uint32_t>(base + off, static_cast<size_t>(pm.s));
    off += align_up_64(static_cast<size_t>(pm.s) * sizeof(uint32_t));
    uint32_t* row_cur = start_trivial_array<uint32_t>(base + off, static_cast<size_t>(pm.s));

    std::memset(row_deg, 0, static_cast<size_t>(pm.s) * sizeof(uint32_t));

    SipStreamBatch rng;
    rng.init(keys.chk_k0, keys.chk_k1, &kt);
    const uint32_t c1_mask = (uint32_t{1u} << pm.c1) - 1u;
    for (uint32_t i = 0u; i < pm.n; ++i) {
        const uint32_t bits = static_cast<uint32_t>(rng.next_u64()) & c1_mask;
        const uint32_t draws = pm.c0 + portable_popcount32(bits);
        uint16_t chosen[8];
        uint32_t cnt = 0u;
        for (uint32_t t = 0u; t < draws; ++t) {
            const uint16_t r = static_cast<uint16_t>(rng.next_uniform(pm.s));
            bool removed = false;
            for (uint32_t p = 0u; p < cnt; ++p) {
                if (chosen[p] == r) {
                    chosen[p] = chosen[--cnt];
                    removed = true;
                    break;
                }
            }
            if (!removed) {
                chosen[cnt++] = r;
            }
        }
        col_deg[i] = static_cast<uint8_t>(cnt);
        for (uint32_t p = 0u; p < cnt; ++p) {
            col_rows[static_cast<size_t>(i) * max_d + p] = chosen[p];
            row_deg[chosen[p]] += 1u;
        }
    }

    uint32_t total_nnz = 0u;
    for (uint32_t r = 0u; r < pm.s; ++r) {
        precode_offsets[r] = total_nnz;
        row_cur[r] = total_nnz;
        total_nnz += row_deg[r];
    }
    precode_offsets[pm.s] = total_nnz;
    *out_nnz = total_nnz;

    for (uint32_t i = 0u; i < pm.n; ++i) {
        const uint32_t cnt = col_deg[i];
        for (uint32_t p = 0u; p < cnt; ++p) {
            const uint16_t r = col_rows[static_cast<size_t>(i) * max_d + p];
            precode_cols[row_cur[r]++] = static_cast<uint16_t>(i);
        }
    }

    const uint32_t m = pm.tag_m;
    const uint32_t m3 = 3u * m;
    rng.init(keys.tag_k0, keys.tag_k1, &kt);
    for (uint32_t i = 0u; i < m3; ++i) {
        const uint64_t w0 = rng.next_u64();
        const uint64_t w1 = rng.next_u64();
        tag_R[i].a = w0 & kMask48;
        tag_R[i].b = ((w0 >> 48u) | (w1 << 16u)) & kMask48;
    }
    if (pm.tag_dim == 2u) {
        const uint32_t pop = m * m;
        uint16_t* pool = start_trivial_array<uint16_t>(scratch, pop);
        for (uint32_t i = 0u; i < pop; ++i) {
            pool[i] = static_cast<uint16_t>(i);
        }
        for (uint32_t i = 0u; i < pm.n; ++i) {
            const uint32_t j = rng.next_uniform(pop - i);
            tag_coords_latin[i] = pool[j];
            pool[j] = pool[pop - i - 1u];
        }
    } else {
        const uint32_t pop = m * m * m;
        const size_t bits_bytes = (static_cast<size_t>(pop) + 7u) / 8u;
        uint8_t* seen = start_trivial_array<uint8_t>(scratch, bits_bytes);
        std::memset(seen, 0, bits_bytes);
        for (uint32_t i = 0u; i < pm.n; ++i) {
            uint32_t j = rng.next_uniform(pop);
            while ((seen[j >> 3u] & (uint8_t{1u} << (j & 7u))) != 0u) {
                j = rng.next_uniform(pop);
            }
            seen[j >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (j & 7u));
            const uint32_t x = j / (m * m);
            const uint32_t rem = j - x * (m * m);
            const uint32_t y = rem / m;
            const uint32_t z = rem - y * m;
            tag_coords_triple[static_cast<size_t>(i) * 3u + 0u] = static_cast<uint8_t>(x);
            tag_coords_triple[static_cast<size_t>(i) * 3u + 1u] = static_cast<uint8_t>(y);
            tag_coords_triple[static_cast<size_t>(i) * 3u + 2u] = static_cast<uint8_t>(z);
        }
    }
    return kStatusOk;
}

int32_t build_pc_precode_and_tags(const PcParams& pm,
                                  const PcPrfKeys& keys,
                                  uint32_t* precode_offsets,
                                  uint16_t* precode_cols,
                                  uint32_t* out_nnz,
                                  uint16_t* tag_coords_latin,
                                  uint8_t* tag_coords_triple,
                                  Tag96* tag_R,
                                  void* scratch,
                                  size_t scratch_bytes) noexcept {
    if (scratch_bytes < build_pc_precode_scratch_bytes(pm)) {
        return kStatusWorkspaceTooSmall;
    }

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const uint32_t max_d = pm.c0 + pm.c1;

    // --- Pass 1: Build dynamic sparse precode CSR (reference maxima 36/40/46; supports any weight <= n) ---
    size_t off = 0u;
    uint8_t* col_deg = start_trivial_array<uint8_t>(base + off, static_cast<size_t>(pm.n));
    off += align_up_64(static_cast<size_t>(pm.n));
    uint16_t* col_rows = start_trivial_array<uint16_t>(
        base + off, static_cast<size_t>(pm.n) * static_cast<size_t>(max_d));
    off += align_up_64(static_cast<size_t>(pm.n) * static_cast<size_t>(max_d) * sizeof(uint16_t));
    uint32_t* row_deg = start_trivial_array<uint32_t>(base + off, static_cast<size_t>(pm.s));
    off += align_up_64(static_cast<size_t>(pm.s) * sizeof(uint32_t));
    uint32_t* row_cur = start_trivial_array<uint32_t>(base + off, static_cast<size_t>(pm.s));

    std::memset(row_deg, 0, static_cast<size_t>(pm.s) * sizeof(uint32_t));

    if (keys.use_ref_shake128) {
        // Canonical reference precode generator: MT19937(90210 + 311 * k)
        PyMt19937 rng;
        rng.init_seed_u32(90210u + 311u * pm.k);
        // Advance past n initial 96-bit draws (3 u32 words per column).
        for (uint32_t i = 0u; i < pm.n; ++i) {
            (void)rng.getrandbits_96();
        }
        for (uint32_t i = 0u; i < pm.n; ++i) {
            const uint32_t extra = portable_popcount32(rng.getrandbits_le32(pm.c1));
            const uint32_t draws = pm.c0 + extra;
            uint16_t chosen[8];
            uint32_t cnt = 0u;
            for (uint32_t t = 0u; t < draws; ++t) {
                const uint16_t r = static_cast<uint16_t>(rng.randbelow(pm.s));
                // Symmetric difference (toggle membership mod 2)
                bool removed = false;
                for (uint32_t p = 0u; p < cnt; ++p) {
                    if (chosen[p] == r) {
                        chosen[p] = chosen[--cnt];
                        removed = true;
                        break;
                    }
                }
                if (!removed) {
                    chosen[cnt++] = r;
                }
            }
            col_deg[i] = static_cast<uint8_t>(cnt);
            for (uint32_t p = 0u; p < cnt; ++p) {
                col_rows[static_cast<size_t>(i) * max_d + p] = chosen[p];
                row_deg[chosen[p]] += 1u;
            }
        }
    } else {
        SipStream rng{keys.chk_k0, keys.chk_k1, 0u};
        for (uint32_t i = 0u; i < pm.n; ++i) {
            const uint32_t bits = static_cast<uint32_t>(rng.next_u64()) & ((uint32_t{1u} << pm.c1) - 1u);
            const uint32_t draws = pm.c0 + portable_popcount32(bits);
            uint16_t chosen[8];
            uint32_t cnt = 0u;
            for (uint32_t t = 0u; t < draws; ++t) {
                const uint16_t r = static_cast<uint16_t>(rng.next_uniform(pm.s));
                bool removed = false;
                for (uint32_t p = 0u; p < cnt; ++p) {
                    if (chosen[p] == r) {
                        chosen[p] = chosen[--cnt];
                        removed = true;
                        break;
                    }
                }
                if (!removed) {
                    chosen[cnt++] = r;
                }
            }
            col_deg[i] = static_cast<uint8_t>(cnt);
            for (uint32_t p = 0u; p < cnt; ++p) {
                col_rows[static_cast<size_t>(i) * max_d + p] = chosen[p];
                row_deg[chosen[p]] += 1u;
            }
        }
    }

    uint32_t total_nnz = 0u;
    for (uint32_t r = 0u; r < pm.s; ++r) {
        precode_offsets[r] = total_nnz;
        row_cur[r] = total_nnz;
        total_nnz += row_deg[r];
    }
    precode_offsets[pm.s] = total_nnz;
    *out_nnz = total_nnz;

    for (uint32_t i = 0u; i < pm.n; ++i) {
        const uint32_t cnt = col_deg[i];
        for (uint32_t p = 0u; p < cnt; ++p) {
            const uint16_t r = col_rows[static_cast<size_t>(i) * max_d + p];
            precode_cols[row_cur[r]++] = static_cast<uint16_t>(i);
        }
    }

    // --- Pass 2: Build Latin/Triple 96-bit Heavy Tags (reusing scratch from base) ---
    const uint32_t m = pm.tag_m;
    const uint32_t m3 = 3u * m;

    if (keys.use_ref_shake128) {
        // Canonical reference tag generator: MT19937(5053 * k + 90210)
        PyMt19937 rng;
        rng.init_seed_u32(5053u * pm.k + 90210u);
        for (uint32_t i = 0u; i < m3; ++i) {
            tag_R[i] = rng.getrandbits_96();
        }
        if (pm.tag_dim == 2u) {
            const uint32_t pop = m * m;
            if (pm.k == 4096u) {
                // CPython random.sample pool branch (pop=7569 <= setsize=16405)
                uint16_t* pool = start_trivial_array<uint16_t>(scratch, pop);
                for (uint32_t i = 0u; i < pop; ++i) {
                    pool[i] = static_cast<uint16_t>(i);
                }
                for (uint32_t i = 0u; i < pm.n; ++i) {
                    const uint32_t j = rng.randbelow(pop - i);
                    tag_coords_latin[i] = pool[j];
                    pool[j] = pool[pop - i - 1u];
                }
            } else {
                // CPython random.sample set branch (K=1024: pop=4489 > setsize=4117)
                const size_t bits_bytes = (static_cast<size_t>(pop) + 7u) / 8u;
                uint8_t* seen = start_trivial_array<uint8_t>(scratch, bits_bytes);
                std::memset(seen, 0, bits_bytes);
                for (uint32_t i = 0u; i < pm.n; ++i) {
                    uint32_t j = rng.randbelow(pop);
                    while ((seen[j >> 3u] & (uint8_t{1u} << (j & 7u))) != 0u) {
                        j = rng.randbelow(pop);
                    }
                    seen[j >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (j & 7u));
                    tag_coords_latin[i] = static_cast<uint16_t>(j);
                }
            }
        } else {
            // Triple m=80 (pop=512000 > setsize=65557): CPython set branch
            const uint32_t pop = m * m * m;
            const size_t bits_bytes = (static_cast<size_t>(pop) + 7u) / 8u;
            uint8_t* seen = start_trivial_array<uint8_t>(scratch, bits_bytes);
            std::memset(seen, 0, bits_bytes);
            for (uint32_t i = 0u; i < pm.n; ++i) {
                uint32_t j = rng.randbelow(pop);
                while ((seen[j >> 3u] & (uint8_t{1u} << (j & 7u))) != 0u) {
                    j = rng.randbelow(pop);
                }
                seen[j >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (j & 7u));
                const uint32_t x = j / (m * m);
                const uint32_t rem = j - x * (m * m);
                const uint32_t y = rem / m;
                const uint32_t z = rem - y * m;
                tag_coords_triple[static_cast<size_t>(i) * 3u + 0u] = static_cast<uint8_t>(x);
                tag_coords_triple[static_cast<size_t>(i) * 3u + 1u] = static_cast<uint8_t>(y);
                tag_coords_triple[static_cast<size_t>(i) * 3u + 2u] = static_cast<uint8_t>(z);
            }
        }
    } else {
        SipStream rng{keys.tag_k0, keys.tag_k1, 0u};
        for (uint32_t i = 0u; i < m3; ++i) {
            const uint64_t w0 = rng.next_u64();
            const uint64_t w1 = rng.next_u64();
            tag_R[i].a = w0 & kMask48;
            tag_R[i].b = ((w0 >> 48u) | (w1 << 16u)) & kMask48;
        }
        if (pm.tag_dim == 2u) {
            const uint32_t pop = m * m;
            uint16_t* pool = start_trivial_array<uint16_t>(scratch, pop);
            for (uint32_t i = 0u; i < pop; ++i) {
                pool[i] = static_cast<uint16_t>(i);
            }
            for (uint32_t i = 0u; i < pm.n; ++i) {
                const uint32_t j = rng.next_uniform(pop - i);
                tag_coords_latin[i] = pool[j];
                pool[j] = pool[pop - i - 1u];
            }
        } else {
            const uint32_t pop = m * m * m;
            const size_t bits_bytes = (static_cast<size_t>(pop) + 7u) / 8u;
            uint8_t* seen = start_trivial_array<uint8_t>(scratch, bits_bytes);
            std::memset(seen, 0, bits_bytes);
            for (uint32_t i = 0u; i < pm.n; ++i) {
                uint32_t j = rng.next_uniform(pop);
                while ((seen[j >> 3u] & (uint8_t{1u} << (j & 7u))) != 0u) {
                    j = rng.next_uniform(pop);
                }
                seen[j >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (j & 7u));
                const uint32_t x = j / (m * m);
                const uint32_t rem = j - x * (m * m);
                const uint32_t y = rem / m;
                const uint32_t z = rem - y * m;
                tag_coords_triple[static_cast<size_t>(i) * 3u + 0u] = static_cast<uint8_t>(x);
                tag_coords_triple[static_cast<size_t>(i) * 3u + 1u] = static_cast<uint8_t>(y);
                tag_coords_triple[static_cast<size_t>(i) * 3u + 2u] = static_cast<uint8_t>(z);
            }
        }
    }

    return kStatusOk;
}

Tag96 eval_original_tag(const PcParams& pm,
                        uint32_t col,
                        const uint16_t* tag_coords_latin,
                        const uint8_t* tag_coords_triple,
                        const Tag96* tag_R) noexcept {
    const uint32_t m = pm.tag_m;
    if (pm.tag_dim == 2u) {
        const uint32_t x = static_cast<uint32_t>(tag_coords_latin[col]);
        const uint32_t r0 = x / m;
        const uint32_t r1 = x - r0 * m;
        uint32_t r2 = r0 + r1;
        if (r2 >= m) r2 -= m;
        const Tag96& t0 = tag_R[r0];
        const Tag96& t1 = tag_R[m + r1];
        const Tag96& t2 = tag_R[2u * m + r2];
        return Tag96{t0.a ^ t1.a ^ t2.a, t0.b ^ t1.b ^ t2.b};
    } else {
        const uint32_t r0 = static_cast<uint32_t>(tag_coords_triple[static_cast<size_t>(col) * 3u + 0u]);
        const uint32_t r1 = static_cast<uint32_t>(tag_coords_triple[static_cast<size_t>(col) * 3u + 1u]);
        const uint32_t r2 = static_cast<uint32_t>(tag_coords_triple[static_cast<size_t>(col) * 3u + 2u]);
        const Tag96& t0 = tag_R[r0];
        const Tag96& t1 = tag_R[m + r1];
        const Tag96& t2 = tag_R[2u * m + r2];
        return Tag96{t0.a ^ t1.a ^ t2.a, t0.b ^ t1.b ^ t2.b};
    }
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
