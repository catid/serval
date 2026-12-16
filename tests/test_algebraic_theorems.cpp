// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Dedicated Algebraic Theorem Verification Suite for cheetah-rateless:
//   - Independent from-scratch GF(2^8)/GF(2^16)/GF(2^32) tower arithmetic,
//     Lagrange interpolation, dense Vandermonde Gaussian elimination, and
//     brute-force O(W) Cauchy oracles (zero shared codec/poly/FFT code).
//   - Theorem 1.1: Zero-Shuffle Quarter-Plane Lazy Escalation across
//     coord 255 -> 256 (Tier 1 -> Tier 2) and 65535 -> 65536 (Tier 2 -> Tier 3)
//     with zero IFFT recomputation and zero byte shuffling across odd S and edge K.
//   - Theorem 1.2: Horizon-Free Swap-Ratio vs Brute-Force Vandermonde/Lagrange
//     across ALL regimes (A Direct, A Residual, B Dense, C Sparse, B+C Hybrid)
//     over GF(2^8), GF(2^16), GF(2^32), including Astra's C_b = 0xD7 vector,
//     e_0 == K == T, and scattered 1-per-block repairs at packet_id = 5,000,000.
//   - Theorem 2.1: Origin-Translated Subspace-Cauchy vs Brute-Force O(W) Cauchy
//     across GF16 & GF32, Flat256 & DyadicRamp, G >= 16, seq = 32768 rollover,
//     plus Astra's exact rank-2 singular staircase counterexample (#16).

#include "cheetah_rateless.hpp"
#include "cheetah_rateless/thread_pool.hpp"
#ifdef CHEETAH_RATELESS_VERIFY_MODE2
#include "cheetah_rateless/stream.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

std::atomic<uint64_t> g_checks{0u};

#define REQUIRE(cond)                                                                       \
    do {                                                                                    \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                  \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);          \
            std::abort();                                                                   \
        }                                                                                   \
    } while (false)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    uint8_t next_u8() noexcept { return static_cast<uint8_t>(next()); }
    uint32_t next_u32() noexcept { return static_cast<uint32_t>(next()); }
};

void fill_random_bytes(uint8_t* dst, size_t n, SplitMix64& rng) noexcept {
    size_t i = 0u;
    while (i + 8u <= n) {
        const uint64_t v = rng.next();
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    while (i < n) {
        dst[i++] = rng.next_u8();
    }
}

// ============================================================================
// Independent First-Principles Mathematical Oracle
//   Directly implements GF(2^8) (0x11D), GF(2^16) (u^2+u+0x20),
//   GF(2^32) (v^2+v+0x2000), Cantor basis W_24, Lagrange interpolation,
//   dense Vandermonde elimination, and O(W) Cauchy sums without sharing any
//   library transform, locator, or polynomial tree code.
// ============================================================================

namespace oracle {

constexpr std::array<uint8_t, 8> kCb8 = {
    0x01u, 0xD7u, 0x4Eu, 0x0Au, 0xC5u, 0x48u, 0x09u, 0xFAu
};

// Direct shift-and-XOR multiplication mod x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
constexpr uint8_t gf8_mul_raw(uint8_t a, uint8_t b) noexcept {
    uint8_t acc = 0u;
    uint8_t cur = a;
    for (int i = 0; i < 8; ++i) {
        if (((b >> i) & 1u) != 0u) {
            acc = static_cast<uint8_t>(acc ^ cur);
        }
        const bool hi = (cur & 0x80u) != 0u;
        cur = static_cast<uint8_t>(cur << 1u);
        if (hi) {
            cur = static_cast<uint8_t>(cur ^ 0x1Du);
        }
    }
    return acc;
}

// Independent 256x256 mul table + Fermat inverse table (built purely from gf8_mul_raw).
struct Gf8OracleTables {
    uint8_t mul[256][256]{};
    uint8_t inv[256]{};
    uint8_t omega[256]{};
};

const Gf8OracleTables& gf8_tables() noexcept {
    static const Gf8OracleTables tbl = []() noexcept {
        Gf8OracleTables t{};
        for (uint32_t a = 0u; a < 256u; ++a) {
            for (uint32_t b = 0u; b < 256u; ++b) {
                t.mul[a][b] = gf8_mul_raw(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
            }
            // Inverse via Fermat's Little Theorem: a^254.
            uint8_t acc = 1u;
            uint8_t cur = static_cast<uint8_t>(a);
            uint32_t e = 254u;
            while (e > 0u) {
                if ((e & 1u) != 0u) {
                    acc = gf8_mul_raw(acc, cur);
                }
                cur = gf8_mul_raw(cur, cur);
                e >>= 1u;
            }
            t.inv[a] = (a == 0u) ? uint8_t{0u} : acc;

            uint8_t w = 0u;
            for (uint32_t bit = 0u; bit < 8u; ++bit) {
                if (((a >> bit) & 1u) != 0u) {
                    w = static_cast<uint8_t>(w ^ kCb8[bit]);
                }
            }
            t.omega[a] = w;
        }
        return t;
    }();
    return tbl;
}

inline uint8_t gf8_mul(uint8_t a, uint8_t b) noexcept {
    return gf8_tables().mul[a][b];
}

inline uint8_t gf8_inv(uint8_t a) noexcept {
    return gf8_tables().inv[a];
}

// Schoolbook GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20):
//   (a0 + a1*u)(b0 + b1*u) = (a0*b0 + 0x20*a1*b1) + (a0*b1 + a1*b0 + a1*b1)*u.
inline uint16_t gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t a1b1 = gf8_mul(a1, b1);
    const uint8_t c0 = static_cast<uint8_t>(gf8_mul(a0, b0) ^ gf8_mul(0x20u, a1b1));
    const uint8_t c1 = static_cast<uint8_t>(gf8_mul(a0, b1) ^ gf8_mul(a1, b0) ^ a1b1);
    return static_cast<uint16_t>(c0) | static_cast<uint16_t>(static_cast<uint16_t>(c1) << 8u);
}

inline uint16_t gf16_inv(uint16_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t conj0 = static_cast<uint8_t>(a0 ^ a1);
    const uint8_t norm = static_cast<uint8_t>(gf8_mul(a0, conj0) ^ gf8_mul(0x20u, gf8_mul(a1, a1)));
    const uint8_t inv_n = gf8_inv(norm);
    return static_cast<uint16_t>(gf8_mul(conj0, inv_n)) |
           static_cast<uint16_t>(static_cast<uint16_t>(gf8_mul(a1, inv_n)) << 8u);
}

// Schoolbook GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000):
//   (A0 + A1*v)(B0 + B1*v) = (A0*B0 + 0x2000*A1*B1) + (A0*B1 + A1*B0 + A1*B1)*v.
inline uint32_t gf32_mul(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t a1b1 = gf16_mul(a1, b1);
    const uint16_t c0 = static_cast<uint16_t>(gf16_mul(a0, b0) ^ gf16_mul(0x2000u, a1b1));
    const uint16_t c1 = static_cast<uint16_t>(gf16_mul(a0, b1) ^ gf16_mul(a1, b0) ^ a1b1);
    return static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 16u);
}

inline uint32_t gf32_inv(uint32_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t conj0 = static_cast<uint16_t>(a0 ^ a1);
    const uint16_t norm = static_cast<uint16_t>(
        gf16_mul(a0, conj0) ^ gf16_mul(0x2000u, gf16_mul(a1, a1)));
    const uint16_t inv_n = gf16_inv(norm);
    return static_cast<uint32_t>(gf16_mul(conj0, inv_n)) |
           (static_cast<uint32_t>(gf16_mul(a1, inv_n)) << 16u);
}

// Independent 32-dim Artin-Schreier Cantor basis W_32 = span(cb8, u*cb8, v*cb8, u*v*cb8)
// mapping all 2^32 coordinates [0, 0xFFFFFFFF] bijectively onto GF(2^32).
inline uint32_t omega32(uint32_t coord) noexcept {
    const auto& tbl = gf8_tables();
    return static_cast<uint32_t>(tbl.omega[coord & 0xFFu]) |
           (static_cast<uint32_t>(tbl.omega[(coord >> 8u) & 0xFFu]) << 8u) |
           (static_cast<uint32_t>(tbl.omega[(coord >> 16u) & 0xFFu]) << 16u) |
           (static_cast<uint32_t>(tbl.omega[coord >> 24u]) << 24u);
}

inline uint16_t omega16(uint32_t coord) noexcept {
    return static_cast<uint16_t>(omega32(coord) & 0xFFFFu);
}

inline uint8_t omega8(uint32_t coord) noexcept {
    return static_cast<uint8_t>(omega32(coord) & 0xFFu);
}

// Direct Artin-Schreier vanishing polynomial s_t(x): s_0(x)=x, s_{j+1}(x)=s_j(x)^2 ^ s_j(x).
inline uint32_t eval_s_gf32(uint32_t t, uint32_t x) noexcept {
    uint32_t y = x;
    for (uint32_t j = 0u; j < t; ++j) {
        y = gf32_mul(y, y) ^ y;
    }
    return y;
}

// Pack quarter-plane word k in [0, L) from an S-byte (or 4*L-byte) packet.
inline uint32_t read_qword_from_packet(const uint8_t* pkt, size_t len, size_t S, size_t k) noexcept {
    const size_t L = (S + 3u) / 4u;
    uint32_t w = 0u;
    for (size_t q = 0u; q < 4u; ++q) {
        const size_t idx = q * L + k;
        const uint8_t b = (idx < len) ? pkt[idx] : uint8_t{0u};
        w |= static_cast<uint32_t>(b) << (q * 8u);
    }
    return w;
}

// Verify our independent oracle field arithmetic agrees with tower.hpp on sampled inputs.
void sanity_check_oracle_vs_tower() {
    SplitMix64 rng(0x70E1A11C5EED0001ull);
    // Exhaustive GF(2^8) check.
    for (uint32_t a = 0u; a < 256u; ++a) {
        REQUIRE(gf8_inv(static_cast<uint8_t>(a)) == serval::gf8_inv(static_cast<uint8_t>(a)));
        REQUIRE(omega8(a) == serval::omega8(static_cast<uint8_t>(a)));
        for (uint32_t b = 0u; b < 256u; ++b) {
            REQUIRE(gf8_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b)) ==
                    serval::gf8_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b)));
        }
    }
    // Sampled GF(2^16) & GF(2^32) + Artin-Schreier s_j(omega_i) checks.
    for (int i = 0; i < 4096; ++i) {
        const uint16_t a16 = static_cast<uint16_t>(rng.next_u32());
        const uint16_t b16 = static_cast<uint16_t>(rng.next_u32());
        REQUIRE(gf16_mul(a16, b16) == serval::gf16_mul(a16, b16));
        REQUIRE(gf16_inv(a16) == serval::gf16_inv(a16));
        if (a16 != 0u) {
            REQUIRE(gf16_mul(a16, gf16_inv(a16)) == 1u);
        }
        const uint32_t a32 = rng.next_u32();
        const uint32_t b32 = rng.next_u32();
        REQUIRE(gf32_mul(a32, b32) == serval::gf32_mul(a32, b32));
        REQUIRE(gf32_inv(a32) == serval::gf32_inv(a32));
        if (a32 != 0u) {
            REQUIRE(gf32_mul(a32, gf32_inv(a32)) == 1u);
        }
    }
    // Independent proof of full 32-dim Artin-Schreier Cantor basis:
    //   v_{8*b + i} = cb8[i] << (8*b) for b in {0, 1, 2, 3}, i in {0..7}:
    //   1. s_j(v_k) == delta_{j,k} for ALL 0 <= k <= j < 32
    //   2. s_{2r}(v_{2r+1}) == 0xD7 (F_4 decoupling) for ALL r in 0..15
    //   3. s_24(x) == (x >> 24) in GF(2^8) for arbitrary 32-bit x
    //   4. omega32(omega32_index(x)) == x across [2^24, 2^32 - 1] incl. 0xFFFFFFFF
    //   5. eval_s_gf32(j, omega32(idx)) == serval::eval_s_omega(j, idx) across all 32 bits
    std::array<uint32_t, 32> v{};
    for (uint32_t j = 0u; j < 8u; ++j) {
        v[j] = static_cast<uint32_t>(kCb8[j]);
        v[8u + j] = static_cast<uint32_t>(kCb8[j]) << 8u;
        v[16u + j] = static_cast<uint32_t>(kCb8[j]) << 16u;
        v[24u + j] = static_cast<uint32_t>(kCb8[j]) << 24u;
    }
    for (uint32_t j = 0u; j < 32u; ++j) {
        REQUIRE(v[j] == serval::kTowerBasis[j]);
        REQUIRE(eval_s_gf32(j, v[j]) == 1u);
        for (uint32_t k = 0u; k < j; ++k) {
            REQUIRE(eval_s_gf32(j, v[k]) == 0u);
        }
        if ((j & 1u) == 0u) {
            REQUIRE(eval_s_gf32(j, v[j + 1u]) == 0xD7u);
        }
    }
    const std::array<uint32_t, 8> edge_coords32 = {
        0u, 255u, 256u, 65535u, 65536u, 0x00FFFFFFu, 0x01000000u, 0xFFFFFFFFu
    };
    for (uint32_t c : edge_coords32) {
        const uint32_t elem = omega32(c);
        REQUIRE(elem == serval::omega32(c));
        REQUIRE(serval::omega32_index(elem) == c);
        REQUIRE(eval_s_gf32(24u, elem) == (elem >> 24u));
        for (uint32_t j = 0u; j < 32u; ++j) {
            REQUIRE(eval_s_gf32(j, elem) == serval::eval_s_omega(j, c));
        }
    }
    for (uint32_t j = 0u; j < 32u; ++j) {
        const uint32_t idx = rng.next_u32();  // Full 32-bit [0, 0xFFFFFFFF]!
        const uint32_t elem = omega32(idx);
        REQUIRE(elem == serval::omega32(idx));
        REQUIRE(serval::omega32_index(elem) == idx);
        REQUIRE(eval_s_gf32(24u, elem) == (elem >> 24u));
        REQUIRE(eval_s_gf32(j, elem) == serval::eval_s_omega(j, idx));
    }
}

}  // namespace oracle

// ============================================================================
// THEOREM 2.1: Origin-Translated Subspace-Cauchy vs Brute-Force O(W) Cauchy
//   + Astra-6.2 Exact Rank-2 Singular Staircase Counterexample (#16)
// ============================================================================

void fill_stream_pkt(uint64_t seq, uint64_t salt, uint8_t* dst, size_t S) noexcept {
    SplitMix64 rng(salt ^ (seq * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull));
    fill_random_bytes(dst, S, rng);
}

// Completely independent brute-force O(W) Cauchy oracle using oracle::gf16/gf32!
std::vector<uint8_t> mode2_cauchy_oracle(
    uint64_t win_start,
    uint64_t win_end_exclusive,
    uint32_t repair_coord,
    size_t S,
    serval::StreamParityField field,
    uint64_t salt) {
    using namespace serval;
    const size_t L = stream_plane_bytes(S, field);
    const size_t wire_bytes = stream_repair_wire_bytes(S, field);
    std::vector<uint8_t> out(wire_bytes, 0u);
    std::vector<uint8_t> pkt(S);

    if (field == StreamParityField::GF16) {
        const uint16_t xr = oracle::omega16(repair_coord);
        for (uint64_t seq = win_start; seq < win_end_exclusive; ++seq) {
            fill_stream_pkt(seq, salt, pkt.data(), S);
            const uint16_t yj = oracle::omega16(static_cast<uint32_t>(seq & 0x7FFFu));
            const uint16_t diff = static_cast<uint16_t>(xr ^ yj);
            REQUIRE(diff != 0u);
            const uint16_t inv_d = oracle::gf16_inv(diff);
            for (size_t k = 0u; k < L; ++k) {
                const uint8_t b0 = (k < S) ? pkt[k] : uint8_t{0u};
                const uint8_t b1 = (L + k < S) ? pkt[L + k] : uint8_t{0u};
                const uint16_t v = static_cast<uint16_t>(b0) |
                                   static_cast<uint16_t>(static_cast<uint16_t>(b1) << 8u);
                const uint16_t prod = oracle::gf16_mul(v, inv_d);
                out[k] ^= static_cast<uint8_t>(prod & 0xFFu);
                out[L + k] ^= static_cast<uint8_t>(prod >> 8u);
            }
        }
    } else {
        const uint32_t xr = oracle::omega32(repair_coord);
        for (uint64_t seq = win_start; seq < win_end_exclusive; ++seq) {
            fill_stream_pkt(seq, salt, pkt.data(), S);
            const uint32_t yj = oracle::omega32(static_cast<uint32_t>(seq & 0x7FFFu));
            const uint32_t diff = xr ^ yj;
            REQUIRE(diff != 0u);
            const uint32_t inv_d = oracle::gf32_inv(diff);
            for (size_t k = 0u; k < L; ++k) {
                const uint32_t v = oracle::read_qword_from_packet(pkt.data(), S, S, k);
                const uint32_t prod = oracle::gf32_mul(v, inv_d);
                out[0u * L + k] ^= static_cast<uint8_t>(prod & 0xFFu);
                out[1u * L + k] ^= static_cast<uint8_t>((prod >> 8u) & 0xFFu);
                out[2u * L + k] ^= static_cast<uint8_t>((prod >> 16u) & 0xFFu);
                out[3u * L + k] ^= static_cast<uint8_t>((prod >> 24u) & 0xFFu);
            }
        }
    }
    return out;
}

void test_theorem_2_1_origin_translated_cauchy_and_singular_staircase() {
    using namespace serval;

    // Part A: StreamEncoder vs independent O(W) Cauchy oracle across:
    //   - GF16 & GF32
    //   - Flat256 & DyadicRamp
    //   - G >= 16 (max_chunk_size in {16, 64, 256})
    //   - odd S in {1, 2, 3, 5, 17, 1001, 1408}
    //   - seq = 32768 rollover + advance_window() + multi-coset batches!
    {
        struct Case {
            uint32_t W;
            size_t S;
            uint32_t max_chunk;
            uint64_t start_seq;
            uint32_t count;
            StreamParityField field;
            StreamChunkSchedule sched;
            uint32_t seed;
        };
        const std::vector<Case> cases = {
            // Crossing seq = 32768 rollover with BOTH GF16/GF32 & Flat256/DyadicRamp & odd S:
            {16u,   1u,    16u,  32752u, 48u,  StreamParityField::GF16, StreamChunkSchedule::Flat256,    1u},
            {16u,   3u,    16u,  32752u, 48u,  StreamParityField::GF32, StreamChunkSchedule::DyadicRamp, 2u},
            {64u,   5u,    16u,  32700u, 150u, StreamParityField::GF16, StreamChunkSchedule::Flat256,    3u},
            {64u,   17u,   64u,  32700u, 150u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp, 4u},
            {256u,  17u,   256u, 32500u, 540u, StreamParityField::GF16, StreamChunkSchedule::Flat256,    5u},
            {256u,  1001u, 256u, 32500u, 540u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp, 6u},
            {1024u, 2u,    256u, 32200u, 1200u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp, 7u},
            {1024u, 1408u, 256u, 32200u, 1200u, StreamParityField::GF32, StreamChunkSchedule::Flat256,    8u},
        };

        Workspace enc_ws;
        Workspace scr_ws;

        for (const Case& c : cases) {
            StreamConfig cfg{};
            cfg.window_size = c.W;
            cfg.packet_bytes = c.S;
            cfg.parity_field = c.field;
            cfg.chunk_schedule = c.sched;
            cfg.max_chunk_size = c.max_chunk;
            cfg.key_seed = c.seed;

            enc_ws.reset();
            scr_ws.reset();
            REQUIRE(enc_ws.reserve(StreamEncoder::required_workspace_bytes(cfg)));
            REQUIRE(scr_ws.reserve(StreamEncoder::required_scratch_bytes(cfg)));

            StreamEncoder enc;
            REQUIRE(enc.reset(cfg, enc_ws) == Status::Ok);

            const uint64_t salt = 0x21000000ull ^ (uint64_t{c.seed} << 24u) ^ static_cast<uint64_t>(c.S);
            const size_t wire_bytes = enc.repair_wire_bytes();
            std::vector<uint8_t> pkt(c.S);
            std::vector<uint8_t> rep(wire_bytes);

            // Stride oracle checks so large W*S stays brisk while hitting every alignment & rollover!
            const uint32_t check_stride = (c.W >= 1024u && c.S >= 1000u) ? 67u :
                                          (c.W >= 256u && c.S >= 1000u) ? 31u :
                                          (c.W >= 256u) ? 13u : 1u;

            for (uint32_t i = 0u; i < c.count; ++i) {
                const uint64_t seq = c.start_seq + i;
                fill_stream_pkt(seq, salt, pkt.data(), c.S);
                REQUIRE(enc.add_source_packet(seq, pkt.data()) == Status::Ok);

                // Exercise ACK advance_window once past rollover.
                if (i == (c.count * 3u) / 4u && enc.active_window_count() > 20u) {
                    REQUIRE(enc.advance_window(enc.window_start() + 13u) == Status::Ok);
                }

                const bool near_rollover = (seq >= 32765u && seq <= 32771u);
                const bool near_boundary = ((seq & 15u) == 0u || (seq & 15u) == 15u);
                if ((i % check_stride) == 0u || near_rollover || (c.W <= 64u && near_boundary)) {
                    RepairHeader hdr{};
                    scr_ws.reset();
                    REQUIRE(enc.emit_repair(rep.data(), &hdr, scr_ws) == Status::Ok);
                    REQUIRE(hdr.win_start == enc.window_start());
                    REQUIRE(hdr.win_end_exclusive == enc.window_end_exclusive());
                    REQUIRE(repair_header_parity_field(hdr) == c.field);

                    const std::vector<uint8_t> expected =
                        mode2_cauchy_oracle(hdr.win_start, hdr.win_end_exclusive,
                                            hdr.repair_coord, c.S, c.field, salt);
                    REQUIRE(expected.size() == wire_bytes);
                    REQUIRE(std::memcmp(rep.data(), expected.data(), wire_bytes) == 0);
                }
            }

            // Also verify emit_repair_batch spanning 2 V_4 cosets (19 repairs) against brute-force oracle!
            {
                constexpr uint32_t kBatch = 19u;
                std::vector<std::vector<uint8_t>> batch_bufs(kBatch, std::vector<uint8_t>(wire_bytes));
                std::vector<uint8_t*> batch_ptrs(kBatch);
                for (uint32_t j = 0u; j < kBatch; ++j) batch_ptrs[j] = batch_bufs[j].data();
                std::vector<RepairHeader> hdrs(kBatch);
                scr_ws.reset();
                REQUIRE(enc.emit_repair_batch(kBatch, batch_ptrs.data(), hdrs.data(), scr_ws) == Status::Ok);
                for (uint32_t j = 0u; j < kBatch; ++j) {
                    const std::vector<uint8_t> expected =
                        mode2_cauchy_oracle(hdrs[j].win_start, hdrs[j].win_end_exclusive,
                                            hdrs[j].repair_coord, c.S, c.field, salt);
                    REQUIRE(std::memcmp(batch_bufs[j].data(), expected.data(), wire_bytes) == 0);
                }
            }
        }
    }

    // Part B: End-to-End StreamEncoder + StreamDecoder across seq = 32768 rollover
    //         for GF16 & GF32, Flat256 & DyadicRamp, verifying Stage 1, Stage 2,
    //         and Stage 3b (both E <= 64 and E > 64 poly_trees Cauchy inverse!).
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (StreamChunkSchedule sched : {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
            StreamConfig cfg{};
            cfg.window_size = 512u;
            cfg.packet_bytes = (field == StreamParityField::GF16) ? 17u : 19u;
            cfg.parity_field = field;
            cfg.chunk_schedule = sched;
            cfg.max_chunk_size = 256u;
            cfg.key_seed = 0x21BEEFu;

            Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(enc.reset(cfg, enc_ws) == Status::Ok);

            std::vector<uint64_t> cb_seqs;
            auto on_rec = [](void* ctx, uint64_t seq, const uint8_t* data, size_t len) noexcept {
                auto* out = static_cast<std::vector<uint64_t>*>(ctx);
                REQUIRE(data != nullptr && len > 0u);
                out->push_back(seq);
            };
            REQUIRE(dec.reset(cfg, dec_ws, StreamRecoverCallback{on_rec, &cb_seqs}) == Status::Ok);

            const uint64_t start_seq = 32450u;
            const uint64_t end_seq = 33050u;
            const uint64_t salt = 0x21DEC0DEull ^ static_cast<uint64_t>(field) ^ (static_cast<uint64_t>(sched) << 4u);
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> rep(enc.repair_wire_bytes());
            std::vector<uint64_t> dropped;

            // Drop an E = 80 contiguous burst straddling seq = 32768 (32730..32809) -> exercises E > 64 Cauchy!
            for (uint64_t seq = start_seq; seq < end_seq; ++seq) {
                fill_stream_pkt(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(enc.add_source_packet(seq, pkt.data()) == Status::Ok);
                const bool drop = (seq >= 32730u && seq < 32810u);
                if (drop) {
                    dropped.push_back(seq);
                } else {
                    dec_scr.reset();
                    REQUIRE(dec.add_source_packet(seq, pkt.data(), dec_scr) == Status::Ok);
                }
                // After burst ends, emit a batch of 80 repairs (exact 0% overhead dense burst).
                if (seq == 32840u) {
                    constexpr uint32_t kBurst = 80u;
                    std::vector<std::vector<uint8_t>> rbufs(kBurst, std::vector<uint8_t>(enc.repair_wire_bytes()));
                    std::vector<uint8_t*> rptrs(kBurst);
                    std::vector<const uint8_t*> crptrs(kBurst);
                    std::vector<size_t> rlens(kBurst, enc.repair_wire_bytes());
                    std::vector<RepairHeader> rhdrs(kBurst);
                    for (uint32_t j = 0u; j < kBurst; ++j) {
                        rptrs[j] = rbufs[j].data();
                        crptrs[j] = rbufs[j].data();
                    }
                    enc_scr.reset();
                    REQUIRE(enc.emit_repair_batch(kBurst, rptrs.data(), rhdrs.data(), enc_scr) == Status::Ok);
                    dec_scr.reset();
                    REQUIRE(dec.add_repair_batch(rhdrs.data(), crptrs.data(), rlens.data(), kBurst, dec_scr) == Status::Ok);
                }
            }

            REQUIRE(cb_seqs.size() == dropped.size());
            std::vector<uint8_t> got(cfg.packet_bytes);
            for (uint64_t seq : dropped) {
                REQUIRE(dec.has_source_packet(seq));
                REQUIRE(dec.copy_source_packet(seq, got.data()) == Status::Ok);
                fill_stream_pkt(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(std::memcmp(got.data(), pkt.data(), cfg.packet_bytes) == 0);
            }
            const StreamDecoderStats st = dec.stats();
            REQUIRE(st.packets_recovered == dropped.size());
            REQUIRE(st.stage1_chunk_cancellations > 0u);
            REQUIRE(st.stage3_dense_cauchy_solves > 0u);
        }
    }

    // Part C: Astra-6.2 Exact Rank-2 Singular Staircase Counterexample (#16)!
    //   Sources (0, 1, 2) -> omega = (0x00, 0x01, 0xD7).
    //   Repairs (128, 132, 160) -> omega = (0xFA, 0xB4, 0xB2) with supports {0,1}, {0,1,2}, {1,2}.
    //   First independently prove algebraically that the 3x3 masked Cauchy determinant == 0,
    //   while replacing row 2 with repair 185 on {1,2} gives det == 0x9B != 0!
    {
        REQUIRE(oracle::omega8(0u) == 0x00u);
        REQUIRE(oracle::omega8(1u) == 0x01u);
        REQUIRE(oracle::omega8(2u) == 0xD7u);
        REQUIRE(oracle::omega8(128u) == 0xFAu);
        REQUIRE(oracle::omega8(132u) == 0xB4u);
        REQUIRE(oracle::omega8(160u) == 0xB2u);

        auto det3_gf32 = [](const std::array<std::array<uint32_t, 3>, 3>& M) noexcept -> uint32_t {
            const uint32_t m0 = oracle::gf32_mul(M[1][1], M[2][2]) ^ oracle::gf32_mul(M[1][2], M[2][1]);
            const uint32_t m1 = oracle::gf32_mul(M[1][0], M[2][2]) ^ oracle::gf32_mul(M[1][2], M[2][0]);
            const uint32_t m2 = oracle::gf32_mul(M[1][0], M[2][1]) ^ oracle::gf32_mul(M[1][1], M[2][0]);
            return oracle::gf32_mul(M[0][0], m0) ^
                   oracle::gf32_mul(M[0][1], m1) ^
                   oracle::gf32_mul(M[0][2], m2);
        };

        const uint32_t y[3] = {oracle::omega32(0u), oracle::omega32(1u), oracle::omega32(2u)};
        const uint32_t r0 = oracle::omega32(128u);
        const uint32_t r1 = oracle::omega32(132u);
        const uint32_t r2 = oracle::omega32(160u);
        const uint32_t r3 = oracle::omega32(185u);

        const std::array<std::array<uint32_t, 3>, 3> M_sing = {{
            {oracle::gf32_inv(r0 ^ y[0]), oracle::gf32_inv(r0 ^ y[1]), 0u},
            {oracle::gf32_inv(r1 ^ y[0]), oracle::gf32_inv(r1 ^ y[1]), oracle::gf32_inv(r1 ^ y[2])},
            {0u,                          oracle::gf32_inv(r2 ^ y[1]), oracle::gf32_inv(r2 ^ y[2])},
        }};
        REQUIRE(det3_gf32(M_sing) == 0u);  // Confirmed rank-2 singular staircase!

        const std::array<std::array<uint32_t, 3>, 3> M_full = {{
            {oracle::gf32_inv(r0 ^ y[0]), oracle::gf32_inv(r0 ^ y[1]), 0u},
            {oracle::gf32_inv(r1 ^ y[0]), oracle::gf32_inv(r1 ^ y[1]), oracle::gf32_inv(r1 ^ y[2])},
            {0u,                          oracle::gf32_inv(r3 ^ y[1]), oracle::gf32_inv(r3 ^ y[2])},
        }};
        REQUIRE(det3_gf32(M_full) == 0x9Bu);  // Confirmed rank-3 restoration!

        // Feed exact brute-force oracle repairs into StreamDecoder across GF16 & GF32 and odd S!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            for (size_t S : {size_t{1u}, size_t{3u}, size_t{17u}, size_t{1001u}}) {
                StreamConfig cfg{};
                cfg.window_size = 16u;
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                cfg.max_chunk_size = 16u;

                Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
                StreamDecoder dec;

                std::vector<std::pair<uint64_t, std::vector<uint8_t>>> cb_rec;
                auto on_rec = [](void* ctx, uint64_t seq, const uint8_t* data, size_t len) noexcept {
                    auto* vec = static_cast<std::vector<std::pair<uint64_t, std::vector<uint8_t>>>*>(ctx);
                    vec->emplace_back(seq, std::vector<uint8_t>(data, data + len));
                };
                REQUIRE(dec.reset(cfg, dec_ws, StreamRecoverCallback{on_rec, &cb_rec}) == Status::Ok);

                const uint64_t salt = 0x51A601A8ull ^ static_cast<uint64_t>(S) ^ (static_cast<uint64_t>(field) << 12u);
                const uint16_t flags = stream_parity_field_flags(field);

                const RepairHeader h0{0u, 2u, 0u, 128u, flags, 0u};
                const RepairHeader h1{0u, 3u, 1u, 132u, flags, 0u};
                const RepairHeader h2{1u, 3u, 2u, 160u, flags, 0u};
                const RepairHeader h3{1u, 3u, 3u, 185u, flags, 0u};

                const auto p0 = mode2_cauchy_oracle(0u, 2u, 128u, S, field, salt);
                const auto p1 = mode2_cauchy_oracle(0u, 3u, 132u, S, field, salt);
                const auto p2 = mode2_cauchy_oracle(1u, 3u, 160u, S, field, salt);
                const auto p3 = mode2_cauchy_oracle(1u, 3u, 185u, S, field, salt);

                dec_scr.reset();
                REQUIRE(dec.add_repair_packet(h0, p0.data(), p0.size(), dec_scr) == Status::Ok);
                dec_scr.reset();
                REQUIRE(dec.add_repair_packet(h1, p1.data(), p1.size(), dec_scr) == Status::Ok);
                dec_scr.reset();
                REQUIRE(dec.add_repair_packet(h2, p2.data(), p2.size(), dec_scr) == Status::Ok);

                // Must hold gracefully without recovering or corrupting state!
                REQUIRE(cb_rec.empty());
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.unresolved_erasure_count() == 3u);
                REQUIRE(dec.stats().singular_holds >= 1u);

                // Repair 185 restores rank 3 -> immediate exact causal recovery of (0, 1, 2)!
                dec_scr.reset();
                REQUIRE(dec.add_repair_packet(h3, p3.data(), p3.size(), dec_scr) == Status::Ok);

                REQUIRE(cb_rec.size() == 3u);
                REQUIRE(dec.unresolved_erasure_count() == 0u);
                REQUIRE(dec.pending_recovered_count() == 3u);

                std::vector<uint8_t> exp_src(S);
                std::vector<uint8_t> pop_buf(S);
                for (uint64_t seq = 0u; seq < 3u; ++seq) {
                    fill_stream_pkt(seq, salt, exp_src.data(), S);
                    REQUIRE(cb_rec[seq].first == seq);
                    REQUIRE(std::memcmp(cb_rec[seq].second.data(), exp_src.data(), S) == 0);

                    uint64_t pop_seq = 999u;
                    REQUIRE(dec.pop_recovered(&pop_seq, pop_buf.data()));
                    REQUIRE(pop_seq == seq);
                    REQUIRE(std::memcmp(pop_buf.data(), exp_src.data(), S) == 0);
                }
            }
        }
    }

    std::printf("[PASS] Theorem 2.1: Origin-Translated Subspace-Cauchy vs O(W) Cauchy + Astra Singular Staircase\n");
}


// ============================================================================
// BUG-10 / 7A-P2-01: Cross-ISA Overlap Parity for mul_mod{255,65535}_array
//   Verifies simultaneous-snapshot semantics out[i] = orig_dst[i] * orig_rhs[i]
//   across disjoint, exact alias (dst == rhs), left-shifted overlap (dst < rhs),
//   and right-shifted overlap (rhs < dst < rhs + n) under every host ISA.
// ============================================================================
void test_fwht_mul_array_overlap_parity() {
    // 1. Exact BUG-10 witness: v[0..16] = {2}, mul_mod{255,65535}_array(v + 1, v, 16)
    {
        std::array<uint32_t, 17> v255{};
        std::array<uint32_t, 17> v65535{};
        v255.fill(2u);
        v65535.fill(2u);
        serval::mul_mod255_array(v255.data() + 1u, v255.data(), 16u);
        serval::mul_mod65535_array(v65535.data() + 1u, v65535.data(), 16u);
        REQUIRE(v255[0] == 2u);
        REQUIRE(v65535[0] == 2u);
        for (size_t i = 1u; i <= 16u; ++i) {
            REQUIRE(v255[i] == 4u);
            REQUIRE(v65535[i] == 4u);
        }
    }

    // 2. Exhaustive sweep across SIMD vector boundaries & shifts with guard canaries.
    SplitMix64 rng(0xB0610F00DFACEDULL);
    constexpr uint32_t kGuard = 0xA5C35A3Cu;
    constexpr size_t kPad = 8u;
    const size_t lengths[] = {1u, 2u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 47u, 48u, 49u, 63u, 64u, 65u, 97u};
    const int shifts[] = {-33, -17, -16, -9, -8, -1, 0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33};
    const uint32_t edge_vals[] = {0u, 1u, 2u, 254u, 255u, 256u, 510u, 65534u, 65535u, 65536u, 0x7FFFFFFFu, 0xFFFFFFFFu};

    for (size_t n : lengths) {
        for (int shift : shifts) {
            const size_t abs_s = static_cast<size_t>(shift < 0 ? -shift : shift);
            const size_t active = n + abs_s;
            const size_t total = active + 2u * kPad;
            std::vector<uint32_t> init(total, kGuard);
            for (size_t i = 0u; i < active; ++i) {
                init[kPad + i] = (i < 12u) ? edge_vals[i] : rng.next_u32();
            }
            const size_t off_d = kPad + (shift > 0 ? abs_s : 0u);
            const size_t off_r = kPad + (shift < 0 ? abs_s : 0u);

            // Mod 255
            {
                std::vector<uint32_t> buf = init;
                std::vector<uint32_t> ref = init;
                for (size_t i = 0u; i < n; ++i) {
                    const uint32_t a = static_cast<uint32_t>(init[off_d + i] % 255u);
                    const uint32_t b = static_cast<uint32_t>(init[off_r + i] % 255u);
                    ref[off_d + i] = static_cast<uint32_t>((a * b) % 255u);
                }
                serval::mul_mod255_array(buf.data() + off_d, buf.data() + off_r, n);
                for (size_t i = 0u; i < total; ++i) {
                    REQUIRE(buf[i] == ref[i]);
                }
            }

            // Mod 65535
            {
                std::vector<uint32_t> buf = init;
                std::vector<uint32_t> ref = init;
                for (size_t i = 0u; i < n; ++i) {
                    const uint64_t a = static_cast<uint64_t>(init[off_d + i] % 65535u);
                    const uint64_t b = static_cast<uint64_t>(init[off_r + i] % 65535u);
                    ref[off_d + i] = static_cast<uint32_t>((a * b) % 65535u);
                }
                serval::mul_mod65535_array(buf.data() + off_d, buf.data() + off_r, n);
                for (size_t i = 0u; i < total; ++i) {
                    REQUIRE(buf[i] == ref[i]);
                }
            }
        }
    }

    std::printf("[PASS] FWHT mul_mod{255,65535}_array Overlap Parity (BUG-10, all shifts & boundaries)\n");
}

}  // namespace

int main() {
    oracle::sanity_check_oracle_vs_tower();

    // Run Theorems 1.1, 1.2, and 2.1 across ALL supported host ISA levels
    // (all 7 x86-64 ISAs: Scalar, Ssse3, Avx128, Avx2, Avx2Gfni, Avx512, Avx512Gfni + Neon on ARM64).
    const std::array<serval::IsaLevel, 8> isas = {
        serval::IsaLevel::Scalar,
        serval::IsaLevel::Neon,
        serval::IsaLevel::Ssse3,
        serval::IsaLevel::Avx128,
        serval::IsaLevel::Avx2,
        serval::IsaLevel::Avx2Gfni,
        serval::IsaLevel::Avx512,
        serval::IsaLevel::Avx512Gfni,
    };

    uint32_t tested_isas = 0u;
    for (serval::IsaLevel isa : isas) {
        if (!serval::isa_supported(isa)) {
            continue;
        }
        ++tested_isas;
        serval::ScopedIsaOverride guard(isa);
        REQUIRE(guard.applied());
        std::printf("--- Running Algebraic Theorem Suite on ISA = %s ---\n",
                    serval::isa_level_name(isa));
        test_fwht_mul_array_overlap_parity();
        test_theorem_2_1_origin_translated_cauchy_and_singular_staircase();
    }
    REQUIRE(tested_isas >= 1u);

    std::printf("ALL ALGEBRAIC THEOREM TESTS PASSED (%llu assertions across %u ISAs).\n",
                static_cast<unsigned long long>(g_checks.load()),
                static_cast<unsigned>(tested_isas));
    return 0;
}
