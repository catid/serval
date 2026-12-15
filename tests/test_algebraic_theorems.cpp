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
#include "cheetah_rateless/fountain.hpp"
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

namespace serval::detail {
void fountain_diag_set_enabled(bool enabled) noexcept;
void fountain_diag_reset() noexcept;
uint64_t fountain_diag_get(uint32_t id) noexcept;
}  // namespace serval::detail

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

inline void write_qword_to_4planes(uint32_t w, size_t L, size_t k, std::vector<uint8_t>& out_4l) noexcept {
    for (size_t q = 0u; q < 4u; ++q) {
        out_4l[q * L + k] = static_cast<uint8_t>((w >> (q * 8u)) & 0xFFu);
    }
}

// Brute-force quarter-plane Lagrange evaluation at coord >= T:
//   P(x) = s_t(x) * sum_{m=0}^{K-1} D_m / (x ^ omega_m)  in GF(2^32).
// By Theorem 1.1, because GF(2^8) subset GF(2^16) subset GF(2^32) as subfields,
// this single GF(2^32) formula evaluates exact Tier 1 (x in GF(2^8)), Tier 2 (x in GF(2^16)),
// and Tier 3 (x in GF(2^32)) simultaneously on the unshuffled quarter-planes!
std::vector<uint8_t> fountain_repair_oracle_4l(
    const std::vector<const uint8_t*>& src_ptrs,
    uint32_t K,
    size_t S,
    uint32_t coord) {
    const uint32_t log_t = serval::FountainEncoder::domain_log2(K);
    const size_t L = (S + 3u) / 4u;
    const uint32_t x = omega32(coord);
    const uint32_t st_x = eval_s_gf32(log_t, x);

    // Precompute coeff[m] = s_t(x) / (x ^ omega_m) for m in [0, K).
    std::vector<uint32_t> coeff(K);
    for (uint32_t m = 0u; m < K; ++m) {
        const uint32_t diff = x ^ omega32(m);
        REQUIRE(diff != 0u);
        coeff[m] = gf32_mul(st_x, gf32_inv(diff));
    }

    std::vector<uint8_t> out(4u * L, 0u);
    for (size_t k = 0u; k < L; ++k) {
        uint32_t acc = 0u;
        for (uint32_t m = 0u; m < K; ++m) {
            const uint32_t dm = read_qword_from_packet(src_ptrs[m], S, S, k);
            acc ^= gf32_mul(coeff[m], dm);
        }
        write_qword_to_4planes(acc, L, k, out);
    }
    return out;
}

// Independent textbook Lagrange interpolation over GF(2^32) (which is exact for
// GF(2^8) and GF(2^16) too since they are subfields of GF(2^32))!
// Given K received packets `(coords[j], pkts[j], effective_lens[j])` and domain T >= K,
// reconstructs EVERY lost source packet `lost_idx` in `lost_indices` using ONLY
// the textbook Lagrange formula over the T distinct points U = received U [K, T).
std::vector<std::vector<uint8_t>> fountain_lagrange_decode_oracle(
    uint32_t K,
    size_t S,
    const std::vector<uint32_t>& rx_coords,
    const std::vector<const uint8_t*>& rx_ptrs,
    const std::vector<size_t>& rx_eff_lens,
    const std::vector<uint32_t>& lost_indices) {
    REQUIRE(rx_coords.size() == K);
    const uint32_t T = serval::FountainEncoder::domain_size(K);
    const size_t L = (S + 3u) / 4u;

    // Build full T-point interpolation node set U = rx_coords U [K, T).
    std::vector<uint32_t> u_x;
    u_x.reserve(T);
    for (uint32_t c : rx_coords) {
        u_x.push_back(omega32(c));
    }
    for (uint32_t pad = K; pad < T; ++pad) {
        u_x.push_back(omega32(pad));
    }
    REQUIRE(u_x.size() == T);

    // Precompute barycentric denominators d_j = prod_{i != j} (x_j ^ x_i) for j in [0, K).
    std::vector<uint32_t> inv_d(K);
    for (uint32_t j = 0u; j < K; ++j) {
        uint32_t prod = 1u;
        for (uint32_t i = 0u; i < T; ++i) {
            if (i == j) continue;
            const uint32_t diff = u_x[j] ^ u_x[i];
            REQUIRE(diff != 0u);
            prod = gf32_mul(prod, diff);
        }
        inv_d[j] = gf32_inv(prod);
    }

    // For each lost source index l, compute Lagrange weights w[l][j] = W(omega_l) / (d_j * (omega_l ^ x_j)).
    std::vector<std::vector<uint8_t>> recovered(lost_indices.size(), std::vector<uint8_t>(S, 0u));
    std::vector<uint32_t> weights(K);
    std::vector<uint8_t> tmp_4l(4u * L);

    for (size_t li = 0u; li < lost_indices.size(); ++li) {
        const uint32_t xl = omega32(lost_indices[li]);
        uint32_t W_xl = 1u;
        for (uint32_t i = 0u; i < T; ++i) {
            const uint32_t diff = xl ^ u_x[i];
            REQUIRE(diff != 0u);
            W_xl = gf32_mul(W_xl, diff);
        }
        for (uint32_t j = 0u; j < K; ++j) {
            weights[j] = gf32_mul(gf32_mul(W_xl, inv_d[j]), gf32_inv(xl ^ u_x[j]));
        }

        std::fill(tmp_4l.begin(), tmp_4l.end(), uint8_t{0u});
        for (size_t k = 0u; k < L; ++k) {
            uint32_t acc = 0u;
            for (uint32_t j = 0u; j < K; ++j) {
                const uint32_t yj = read_qword_from_packet(rx_ptrs[j], rx_eff_lens[j], S, k);
                acc ^= gf32_mul(weights[j], yj);
            }
            write_qword_to_4planes(acc, L, k, tmp_4l);
        }
        // Mathematical sanity: recovered source must have 0 in padded tail [S, 4*L)!
        for (size_t b = S; b < 4u * L; ++b) {
            REQUIRE(tmp_4l[b] == 0u);
        }
        std::memcpy(recovered[li].data(), tmp_4l.data(), S);
    }
    return recovered;
}

// Independent Dense T x T Vandermonde Gaussian Elimination Oracle (for small T <= 32).
// Explicitly constructs V[i][deg] = x_i^deg over GF(2^32), inverts V, and evaluates
// monomial polynomial P(omega_l) = sum_{deg=0}^{T-1} c_deg * omega_l^deg.
std::vector<std::vector<uint8_t>> fountain_vandermonde_decode_oracle(
    uint32_t K,
    size_t S,
    const std::vector<uint32_t>& rx_coords,
    const std::vector<const uint8_t*>& rx_ptrs,
    const std::vector<size_t>& rx_eff_lens,
    const std::vector<uint32_t>& lost_indices) {
    const uint32_t T = serval::FountainEncoder::domain_size(K);
    const size_t L = (S + 3u) / 4u;
    REQUIRE(T <= 32u);
    REQUIRE(rx_coords.size() == K);

    std::vector<uint32_t> u_x;
    u_x.reserve(T);
    for (uint32_t c : rx_coords) u_x.push_back(omega32(c));
    for (uint32_t pad = K; pad < T; ++pad) u_x.push_back(omega32(pad));

    // Build [V | I] of size T x 2T and compute V^{-1} via Gauss-Jordan over GF(2^32).
    std::vector<std::vector<uint32_t>> mat(T, std::vector<uint32_t>(2u * T, 0u));
    for (uint32_t r = 0u; r < T; ++r) {
        uint32_t xp = 1u;
        for (uint32_t c = 0u; c < T; ++c) {
            mat[r][c] = xp;
            xp = gf32_mul(xp, u_x[r]);
        }
        mat[r][T + r] = 1u;
    }

    for (uint32_t col = 0u; col < T; ++col) {
        uint32_t piv = col;
        while (piv < T && mat[piv][col] == 0u) ++piv;
        REQUIRE(piv < T);
        if (piv != col) std::swap(mat[piv], mat[col]);
        const uint32_t inv_p = gf32_inv(mat[col][col]);
        for (uint32_t c = col; c < 2u * T; ++c) {
            mat[col][c] = gf32_mul(mat[col][c], inv_p);
        }
        for (uint32_t r = 0u; r < T; ++r) {
            if (r == col || mat[r][col] == 0u) continue;
            const uint32_t f = mat[r][col];
            for (uint32_t c = col; c < 2u * T; ++c) {
                mat[r][c] ^= gf32_mul(f, mat[col][c]);
            }
        }
    }

    // Reconstruct monomial coefficients for each quarter-plane lane k and evaluate at omega_l.
    std::vector<std::vector<uint8_t>> recovered(lost_indices.size(), std::vector<uint8_t>(S, 0u));
    std::vector<std::vector<uint8_t>> tmp_4l(lost_indices.size(), std::vector<uint8_t>(4u * L, 0u));
    std::vector<uint32_t> y(K);
    std::vector<uint32_t> coeffs(T);

    for (size_t k = 0u; k < L; ++k) {
        for (uint32_t j = 0u; j < K; ++j) {
            y[j] = read_qword_from_packet(rx_ptrs[j], rx_eff_lens[j], S, k);
        }
        for (uint32_t deg = 0u; deg < T; ++deg) {
            uint32_t c = 0u;
            for (uint32_t j = 0u; j < K; ++j) {
                c ^= gf32_mul(mat[deg][T + j], y[j]);
            }
            coeffs[deg] = c;
        }
        for (size_t li = 0u; li < lost_indices.size(); ++li) {
            const uint32_t xl = omega32(lost_indices[li]);
            // Horner evaluation of P(xl).
            uint32_t val = 0u;
            for (uint32_t deg = T; deg-- > 0u;) {
                val = gf32_mul(val, xl) ^ coeffs[deg];
            }
            write_qword_to_4planes(val, L, k, tmp_4l[li]);
        }
    }
    for (size_t li = 0u; li < lost_indices.size(); ++li) {
        for (size_t b = S; b < 4u * L; ++b) {
            REQUIRE(tmp_4l[li][b] == 0u);
        }
        std::memcpy(recovered[li].data(), tmp_4l[li].data(), S);
    }
    return recovered;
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
// Helper: Build deterministic Mode 1 test block
// ============================================================================

struct Mode1Block {
    uint32_t K = 0u;
    size_t S = 0u;
    std::vector<uint8_t> storage;
    std::vector<const uint8_t*> ptrs;

    void init(uint32_t k, size_t s, uint64_t seed) {
        K = k;
        S = s;
        storage.resize(static_cast<size_t>(K) * S);
        SplitMix64 rng(seed);
        fill_random_bytes(storage.data(), storage.size(), rng);
        ptrs.resize(K);
        for (uint32_t i = 0u; i < K; ++i) {
            ptrs[i] = storage.data() + static_cast<size_t>(i) * S;
        }
    }
};

// ============================================================================
// THEOREM 1.1: Zero-Shuffle Quarter-Plane Lazy Escalation
//   Proves bit-exact equality across packet coordinates 255 -> 256
//   (Tier 1 -> Tier 2) and 65535 -> 65536 (Tier 2 -> Tier 3) with ZERO IFFT
//   recomputation and ZERO byte shuffling, across odd S in {1,2,3,5,17,1001,1408}
//   and K in {1,2,127,255,256,257,1000}.
// ============================================================================

void test_theorem_1_1_zero_shuffle_lazy_escalation() {
    using namespace serval;

    const std::array<size_t, 7> sizes = {1u, 2u, 3u, 5u, 17u, 1001u, 1408u};
    const std::array<uint32_t, 7> ks = {1u, 2u, 127u, 255u, 256u, 257u, 1000u};

    Workspace enc_ws;
    Workspace scratch_ws;
    Workspace dec_ws;

    for (uint32_t K : ks) {
        const uint32_t T = FountainEncoder::domain_size(K);
        for (size_t S : sizes) {
            const size_t L = quarter_plane_bytes(S);
            const size_t wire_4l = FountainEncoder::max_repair_wire_bytes(S);
            REQUIRE(wire_4l == 4u * L);

            Mode1Block blk;
            blk.init(K, S, 0x11000000ull ^ (uint64_t{K} << 16u) ^ static_cast<uint64_t>(S));

            FountainConfig cfg{};
            const size_t need_enc = FountainEncoder::required_workspace_bytes(K, S, cfg);
            const size_t need_scr = FountainEncoder::required_emit_scratch_bytes(K, S, 1u);
            enc_ws.reset();
            scratch_ws.reset();
            REQUIRE(enc_ws.reserve(need_enc));
            REQUIRE(scratch_ws.reserve(need_scr));

            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws, cfg) == Status::Ok);
            REQUIRE(enc.encode_block(blk.ptrs.data()) == Status::Ok);

            // Snapshot the ENTIRE polynomial quarter-plane slab immediately after encode_block().
            const ConstQuarterPlaneView poly0 = enc.polynomial_planes();
            REQUIRE(poly0.plane_bytes == L);
            const size_t one_plane_total = static_cast<size_t>(T) * poly0.stride_bytes;
            std::array<std::vector<uint8_t>, 4> poly_snapshot;
            for (size_t q = 0u; q < 4u; ++q) {
                REQUIRE(poly0.plane[q] != nullptr);
                poly_snapshot[q].assign(poly0.plane[q], poly0.plane[q] + one_plane_total);
            }

            // Also verify streaming add_source_packet + finalize_source produces bit-exact planes.
            if (K <= 257u && S <= 17u) {
                Workspace stream_ws(need_enc);
                FountainEncoder stream_enc;
                REQUIRE(stream_enc.reset(K, S, stream_ws, cfg) == Status::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(stream_enc.add_source_packet(i, blk.ptrs[i]) == Status::Ok);
                }
                REQUIRE(stream_enc.finalize_source() == Status::Ok);
                const ConstQuarterPlaneView sp = stream_enc.polynomial_planes();
                for (size_t q = 0u; q < 4u; ++q) {
                    REQUIRE(std::memcmp(sp.plane[q], poly_snapshot[q].data(), one_plane_total) == 0);
                }
            }

            // Build critical boundary coordinates:
            //   - Tier 1 -> Tier 2 crossing: 254, 255 -> 256, 257 (when T <= 256)
            //   - Tier 2 -> Tier 3 crossing: 65534, 65535 -> 65536, 65537 (all K)
            std::vector<uint32_t> check_coords;
            if (T < 256u) {
                check_coords.push_back(T);
                if (254u >= T) check_coords.push_back(254u);
                if (255u >= T) check_coords.push_back(255u);
                check_coords.push_back(256u);
                check_coords.push_back(257u);
            } else {
                check_coords.push_back(T);
                check_coords.push_back(T + 1u);
            }
            check_coords.push_back(65534u);
            check_coords.push_back(65535u);
            check_coords.push_back(65536u);
            check_coords.push_back(65537u);
            // Full 2^32 horizon boundary crossings (2^24 - 1 -> 2^24, 2^31, and 2^32 - 1)!
            check_coords.push_back(0x00FFFFFFu);
            check_coords.push_back(0x01000000u);
            check_coords.push_back(0x80000000u);
            check_coords.push_back(0xFFFFFFFEu);
            check_coords.push_back(0xFFFFFFFFu);
            std::sort(check_coords.begin(), check_coords.end());
            check_coords.erase(std::unique(check_coords.begin(), check_coords.end()), check_coords.end());

            std::vector<uint8_t> emitted(wire_4l);
            for (uint32_t coord : check_coords) {
                const uint32_t r_idx = coord - T;
                const uint32_t pkt_id = K + r_idx;
                const Tier expected_tier = FountainEncoder::packet_tier(K, pkt_id);
                const size_t expected_wire = FountainEncoder::packet_wire_bytes(S, K, pkt_id);

                std::fill(emitted.begin(), emitted.end(), uint8_t{0xCCu});
                size_t written = 0u;
                scratch_ws.reset();
                REQUIRE(enc.emit_repair(r_idx, emitted.data(), scratch_ws, &written) == Status::Ok);
                REQUIRE(written == expected_wire);
                REQUIRE(static_cast<uint8_t>(enc.active_tier()) >= static_cast<uint8_t>(expected_tier));
                if (coord == 255u && T < 256u) {
                    REQUIRE(enc.active_tier() == Tier::Tier8);
                    REQUIRE(written == S);
                } else if (coord == 256u && T <= 256u) {
                    REQUIRE(enc.active_tier() == Tier::Tier16);
                    REQUIRE(written == wire_4l);
                } else if (coord == 65535u) {
                    REQUIRE(enc.active_tier() == Tier::Tier16);
                    REQUIRE(written == wire_4l);
                } else if (coord == 65536u) {
                    REQUIRE(enc.active_tier() == Tier::Tier32);
                    REQUIRE(written == wire_4l);
                }

                // Compare against independent brute-force Lagrange quarter-plane oracle!
                const std::vector<uint8_t> expected_4l =
                    oracle::fountain_repair_oracle_4l(blk.ptrs, K, S, coord);

                if (expected_tier == Tier::Tier8) {
                    // In GF(2^8), tail bytes [S, 4*L) MUST stay identically zero!
                    for (size_t b = S; b < wire_4l; ++b) {
                        REQUIRE(expected_4l[b] == 0u);
                    }
                    REQUIRE(std::memcmp(emitted.data(), expected_4l.data(), S) == 0);
                } else {
                    REQUIRE(std::memcmp(emitted.data(), expected_4l.data(), wire_4l) == 0);
                }

                // Also verify Tier 2 independence: in GF(2^16), planes (P0,P1) never mix with (P2,P3)!
                if (expected_tier == Tier::Tier16) {
                    const uint32_t log_t = FountainEncoder::domain_log2(K);
                    const uint16_t x16 = oracle::omega16(coord);
                    const uint16_t st16 = static_cast<uint16_t>(oracle::eval_s_gf32(log_t, x16));
                    for (size_t k = 0u; k < std::min<size_t>(L, 8u); ++k) {
                        uint16_t acc_lo = 0u;
                        uint16_t acc_hi = 0u;
                        for (uint32_t m = 0u; m < K; ++m) {
                            const uint32_t dm = oracle::read_qword_from_packet(blk.ptrs[m], S, S, k);
                            const uint16_t c16 = oracle::gf16_mul(
                                st16, oracle::gf16_inv(static_cast<uint16_t>(x16 ^ oracle::omega16(m))));
                            acc_lo ^= oracle::gf16_mul(c16, static_cast<uint16_t>(dm & 0xFFFFu));
                            acc_hi ^= oracle::gf16_mul(c16, static_cast<uint16_t>(dm >> 16u));
                        }
                        REQUIRE(emitted[0u * L + k] == static_cast<uint8_t>(acc_lo & 0xFFu));
                        REQUIRE(emitted[1u * L + k] == static_cast<uint8_t>(acc_lo >> 8u));
                        REQUIRE(emitted[2u * L + k] == static_cast<uint8_t>(acc_hi & 0xFFu));
                        REQUIRE(emitted[3u * L + k] == static_cast<uint8_t>(acc_hi >> 8u));
                    }
                }
            }

            // Straddling batch emit across 255 -> 256 (when T <= 128) and across 65535 -> 65536 (all K).
            {
                auto verify_straddle_batch = [&](uint32_t start_coord, uint32_t cnt) {
                    const uint32_t start_r = start_coord - T;
                    std::vector<std::vector<uint8_t>> bufs(cnt, std::vector<uint8_t>(wire_4l, 0xEEu));
                    std::vector<uint8_t*> ptrs(cnt);
                    for (uint32_t i = 0u; i < cnt; ++i) ptrs[i] = bufs[i].data();
                    scratch_ws.reset();
                    REQUIRE(enc.emit_repair_batch(start_r, cnt, ptrs.data(), scratch_ws) == Status::Ok);
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t c = start_coord + i;
                        const size_t wlen = FountainEncoder::packet_wire_bytes(S, K, K + start_r + i);
                        const std::vector<uint8_t> exp4l =
                            oracle::fountain_repair_oracle_4l(blk.ptrs, K, S, c);
                        REQUIRE(std::memcmp(bufs[i].data(), exp4l.data(), wlen) == 0);
                    }
                };
                if (T <= 128u) {
                    verify_straddle_batch(254u, 4u);  // 254, 255 (Tier 1) -> 256, 257 (Tier 2)
                }
                verify_straddle_batch(65534u, 4u);        // 65534, 65535 (Tier 2) -> 65536, 65537 (Tier 3)
                verify_straddle_batch(0x00FFFFFEu, 4u);   // Straddle 2^24 boundary!
                verify_straddle_batch(0xFFFFFFFCu, 4u);   // Final 4 coords ending at 0xFFFFFFFF!

                // Verify unsorted, sparse, cross-tier, duplicate emit_repair_set up to 0xFFFFFFFF!
                std::vector<uint32_t> set_coords;
                set_coords.push_back(0xFFFFFFFFu);
                if (T <= 128u) set_coords.push_back(255u);
                set_coords.push_back(0x01000000u);
                set_coords.push_back(65535u);
                set_coords.push_back(0x80000001u);
                set_coords.push_back(65536u);
                set_coords.push_back(0xFFFFFFFFu);  // Intentional duplicate at max coord
                if (T <= 128u) set_coords.push_back(256u);

                std::vector<uint32_t> set_ridxs(set_coords.size());
                std::vector<std::vector<uint8_t>> set_bufs(set_coords.size(), std::vector<uint8_t>(wire_4l, 0xDDu));
                std::vector<uint8_t*> set_ptrs(set_coords.size());
                for (size_t i = 0u; i < set_coords.size(); ++i) {
                    set_ridxs[i] = set_coords[i] - T;
                    set_ptrs[i] = set_bufs[i].data();
                }
                const size_t need_set_scr = FountainEncoder::required_emit_set_scratch_bytes(
                    K, S, static_cast<uint32_t>(set_ridxs.size()), 1u);
                scratch_ws.reset();
                REQUIRE(scratch_ws.reserve(need_set_scr));
                REQUIRE(enc.emit_repair_set(set_ridxs.data(), static_cast<uint32_t>(set_ridxs.size()),
                                            set_ptrs.data(), scratch_ws) == Status::Ok);
                for (size_t i = 0u; i < set_coords.size(); ++i) {
                    const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, set_ridxs[i]);
                    const std::vector<uint8_t> exp4l =
                        oracle::fountain_repair_oracle_4l(blk.ptrs, K, S, set_coords[i]);
                    REQUIRE(std::memcmp(set_bufs[i].data(), exp4l.data(), wlen) == 0);
                }
            }

            // PROVE ZERO IFFT RECOMPUTATION & ZERO BYTE SHUFFLING:
            // Every single byte of polynomial_planes() must be bit-for-bit identical after all escalations!
            const ConstQuarterPlaneView poly_after = enc.polynomial_planes();
            REQUIRE(poly_after.plane_bytes == poly0.plane_bytes);
            REQUIRE(poly_after.stride_bytes == poly0.stride_bytes);
            for (size_t q = 0u; q < 4u; ++q) {
                REQUIRE(poly_after.plane[q] == poly0.plane[q]);
                REQUIRE(std::memcmp(poly_after.plane[q], poly_snapshot[q].data(), one_plane_total) == 0);
            }

            // Cross-tier decode verification: mix surviving sources + Tier 1 (255) + Tier 2 (256) + Tier 3 (65536)
            // with deliberate non-zero slack bytes in [S, align_up(S,4)) on source & Tier 1 packets!
            if (K >= 3u && T < 256u) {
                const uint32_t mix_coords[3] = {255u, 256u, 65536u};
                std::vector<std::vector<uint8_t>> rep_bufs(3, std::vector<uint8_t>(wire_4l, 0xA5u));
                for (int i = 0; i < 3; ++i) {
                    scratch_ws.reset();
                    size_t wlen = 0u;
                    REQUIRE(enc.emit_repair(mix_coords[i] - T, rep_bufs[i].data(), scratch_ws, &wlen) == Status::Ok);
                    // For Tier 1 repair (coord 255), bytes [S, wire_4l) intentionally retain 0xA5 slack!
                }

                const size_t need_dec = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
                dec_ws.reset();
                REQUIRE(dec_ws.reserve(need_dec));
                FountainDecoder dec;
                REQUIRE(dec.reset(K, S, dec_ws, cfg) == Status::Ok);

                std::vector<uint8_t> padded_src(wire_4l, 0x5Au);
                // Drop sources {0, K/2, K-1}; feed all other sources with non-zero slack [S, 4*L).
                for (uint32_t m = 0u; m < K; ++m) {
                    if (m == 0u || m == K / 2u || m == K - 1u) continue;
                    std::fill(padded_src.begin(), padded_src.end(), uint8_t{0x5Au});
                    std::memcpy(padded_src.data(), blk.ptrs[m], S);
                    REQUIRE(dec.add_packet(m, padded_src.data(), wire_4l) == Status::Ok);
                }
                for (int i = 0; i < 3; ++i) {
                    const uint32_t pid = K + (mix_coords[i] - T);
                    REQUIRE(dec.add_packet(pid, rep_bufs[i].data(), wire_4l) == Status::Ok);
                }
                REQUIRE(dec.can_decode());

                std::vector<uint8_t> out_storage(static_cast<size_t>(K) * S, 0u);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t m = 0u; m < K; ++m) {
                    out_ptrs[m] = out_storage.data() + static_cast<size_t>(m) * S;
                }
                REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
                REQUIRE(dec.active_tier() == Tier::Tier32);
                REQUIRE(std::memcmp(out_storage.data(), blk.storage.data(), blk.storage.size()) == 0);
            }
        }
    }

    std::printf("[PASS] Theorem 1.1: Zero-Shuffle Quarter-Plane Lazy Escalation (49 K x S pairs)\n");
}

// ============================================================================
// Helper: Run Mode 1 Decode and Cross-Check BOTH Against Original Sources
//         AND Against Independent Brute-Force Lagrange (+ Vandermonde if T<=32)
// ============================================================================

struct Mode1OracleCheckResult {
    serval::FountainDecodeStats stats{};
};

Mode1OracleCheckResult verify_mode1_against_oracles(
    const Mode1Block& blk,
    const std::vector<uint8_t>& lost_mask,
    const std::vector<uint32_t>& repair_coords,
    const serval::FountainConfig& cfg,
    bool also_check_vandermonde = false) {
    using namespace serval;

    const uint32_t K = blk.K;
    const size_t S = blk.S;
    const uint32_t T = FountainEncoder::domain_size(K);
    const size_t wire_4l = FountainEncoder::max_repair_wire_bytes(S);

    std::vector<uint32_t> lost_indices;
    for (uint32_t m = 0u; m < K; ++m) {
        if (lost_mask[m]) lost_indices.push_back(m);
    }
    REQUIRE(repair_coords.size() >= lost_indices.size());

    // Encode with FountainEncoder.
    Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
    Workspace scr_ws(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
    FountainEncoder enc;
    REQUIRE(enc.reset(K, S, enc_ws, cfg) == Status::Ok);
    REQUIRE(enc.encode_block(blk.ptrs.data()) == Status::Ok);

    std::vector<std::vector<uint8_t>> rep_data(repair_coords.size(), std::vector<uint8_t>(wire_4l, 0u));
    std::vector<size_t> rep_lens(repair_coords.size(), 0u);
    for (size_t i = 0u; i < repair_coords.size(); ++i) {
        REQUIRE(repair_coords[i] >= T);
        const uint32_t r_idx = repair_coords[i] - T;
        scr_ws.reset();
        REQUIRE(enc.emit_repair(r_idx, rep_data[i].data(), scr_ws, &rep_lens[i]) == Status::Ok);
        REQUIRE(rep_lens[i] == FountainEncoder::packet_wire_bytes(S, K, K + r_idx));
    }

    // Decode with FountainDecoder.
    Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, 1u));
    FountainDecoder dec;
    REQUIRE(dec.reset(K, S, dec_ws, cfg) == Status::Ok);

    std::vector<uint32_t> rx_coords;
    std::vector<const uint8_t*> rx_ptrs;
    std::vector<size_t> rx_eff_lens;
    rx_coords.reserve(K);
    rx_ptrs.reserve(K);
    rx_eff_lens.reserve(K);

    for (uint32_t m = 0u; m < K; ++m) {
        if (!lost_mask[m]) {
            REQUIRE(dec.add_packet(m, blk.ptrs[m], S) == Status::Ok);
            rx_coords.push_back(m);
            rx_ptrs.push_back(blk.ptrs[m]);
            rx_eff_lens.push_back(S);
        }
    }
    for (size_t i = 0u; i < repair_coords.size(); ++i) {
        const uint32_t pid = K + (repair_coords[i] - T);
        REQUIRE(dec.add_packet(pid, rep_data[i].data(), rep_lens[i]) == Status::Ok);
        if (rx_coords.size() < K) {
            rx_coords.push_back(repair_coords[i]);
            rx_ptrs.push_back(rep_data[i].data());
            rx_eff_lens.push_back(rep_lens[i]);
        }
    }
    REQUIRE(dec.can_decode());

    std::vector<uint8_t> out_storage(static_cast<size_t>(K) * S, 0xCCu);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t m = 0u; m < K; ++m) {
        out_ptrs[m] = out_storage.data() + static_cast<size_t>(m) * S;
    }
    REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);

    // 1. Exact bit equality with original sources.
    REQUIRE(std::memcmp(out_storage.data(), blk.storage.data(), blk.storage.size()) == 0);

    // 2. Direct comparison against independent brute-force Lagrange interpolation oracle!
    const auto lagrange_rec =
        oracle::fountain_lagrange_decode_oracle(K, S, rx_coords, rx_ptrs, rx_eff_lens, lost_indices);
    for (size_t li = 0u; li < lost_indices.size(); ++li) {
        const uint32_t m = lost_indices[li];
        REQUIRE(std::memcmp(out_ptrs[m], lagrange_rec[li].data(), S) == 0);
    }

    // 3. Direct comparison against dense Vandermonde Gaussian elimination oracle when T <= 32.
    if (also_check_vandermonde && T <= 32u) {
        const auto vdm_rec =
            oracle::fountain_vandermonde_decode_oracle(K, S, rx_coords, rx_ptrs, rx_eff_lens, lost_indices);
        for (size_t li = 0u; li < lost_indices.size(); ++li) {
            const uint32_t m = lost_indices[li];
            REQUIRE(std::memcmp(out_ptrs[m], vdm_rec[li].data(), S) == 0);
        }
    }

    return Mode1OracleCheckResult{dec.last_stats()};
}

// ============================================================================
// THEOREM 1.2: Horizon-Free Swap-Ratio vs Brute-Force Vandermonde/Lagrange
//   Verifies Mode 1 FountainDecoder (Regimes A, Residual, B, C, B+C) against
//   independent Lagrange/Vandermonde interpolation over GF(2^8), GF(2^16),
//   and GF(2^32), including Astra's C_b = 0xD7 vector, e_0 == K == T, and
//   scattered 1-per-block repairs at packet_id = 5,000,000.
// ============================================================================

void test_theorem_1_2_swap_ratio_vs_lagrange_vandermonde() {
    using namespace serval;

    // 1. Astra-6.2 Golden Vector: T=2, K=2, D_0=1, D_1=0, erase D_0, repair coord=4
    //    (omega_4 = 0x4E, C_b = s_1(0x4E) = 0xD7, R_4 = 0x4F).
    //    Buggy C_b^-1 scaling yields 0xD7; exact C_b^-2 scaling yields 0x01!
    {
        REQUIRE(oracle::omega8(4u) == 0x4Eu);
        REQUIRE(oracle::eval_s_gf32(1u, 0x4Eu) == 0xD7u);

        Mode1Block astra;
        astra.K = 2u;
        astra.S = 1u;
        astra.storage = {0x01u, 0x00u};
        astra.ptrs = {&astra.storage[0], &astra.storage[1]};

        const auto exp4l = oracle::fountain_repair_oracle_4l(astra.ptrs, 2u, 1u, 4u);
        REQUIRE(exp4l[0] == 0x4Fu);
        REQUIRE(exp4l[1] == 0u && exp4l[2] == 0u && exp4l[3] == 0u);

        std::vector<uint8_t> lost = {1u, 0u};
        std::vector<uint32_t> reps = {4u};

        // Force RegimeA_Direct
        {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 32u;
            const auto res = verify_mode1_against_oracles(astra, lost, reps, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeA_Direct);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
        }
        // Force RegimeA_Residual
        {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 8u;
            const auto res = verify_mode1_against_oracles(astra, lost, reps, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeA_Residual);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
        }
        // Force RegimeB_Dense (specifically tests dense-block C_b^-2 = 0xD7^-2!)
        {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 1u;
            const auto res = verify_mode1_against_oracles(astra, lost, reps, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
        }
        // Force RegimeC_Sparse
        {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 100u;
            const auto res = verify_mode1_against_oracles(astra, lost, reps, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeC_Sparse);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
        }

        // Odd-S extension of Astra's C_b = 0xD7 vector (S=5 across all 4 quarter planes, GF(2^8), GF(2^16), GF(2^32)).
        Mode1Block astra_s5;
        astra_s5.init(2u, 5u, 0xA574A005ull);
        for (uint32_t coord : {4u, 256u + 4u, 65536u + 4u}) {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 1u;
            const auto res = verify_mode1_against_oracles(astra_s5, {1u, 0u}, {coord}, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
        }
    }

    // 2. Small-T Vandermonde + Lagrange cross-check across ALL 3 tiers (T = 16, K = 11, odd S = 13).
    {
        Mode1Block blk;
        blk.init(11u, 13u, 0x12000011ull);
        std::vector<uint8_t> lost(11u, 0u);
        lost[0] = 1u; lost[3] = 1u; lost[5] = 1u; lost[8] = 1u; lost[10] = 1u;  // e_0 = 5

        // Tier 1 (GF8, blk=2 C_b!=1), Tier 2 (GF16, blk=20), Tier 3 (GF32, scattered up to 5,000,000)
        const std::array<std::pair<Tier, std::vector<uint32_t>>, 3> tier_cases = {{
            {Tier::Tier8,  {32u, 33u, 35u, 39u, 45u}},
            {Tier::Tier16, {320u, 321u, 325u, 330u, 335u}},
            {Tier::Tier32, {70000u, 140000u, 1000000u, 3000000u, 5000000u}},
        }};
        for (const auto& [exp_tier, coords] : tier_cases) {
            // Direct A
            {
                FountainConfig cfg{};
                cfg.direct_cauchy_max_erasures = 32u;
                const auto res = verify_mode1_against_oracles(blk, lost, coords, cfg, true);
                REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeA_Direct);
                REQUIRE(res.stats.active_tier == exp_tier);
            }
            // Residual A (when repairs lie in 1 block)
            if (exp_tier != Tier::Tier32) {
                FountainConfig cfg{};
                cfg.direct_cauchy_max_erasures = 2u;
                cfg.residual_fastpath_max_erasures = 8u;
                const auto res = verify_mode1_against_oracles(blk, lost, coords, cfg, true);
                REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeA_Residual);
                REQUIRE(res.stats.active_tier == exp_tier);
            }
            // Dense B (when repairs lie in 1 block)
            if (exp_tier != Tier::Tier32) {
                FountainConfig cfg{};
                cfg.direct_cauchy_max_erasures = 2u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = 2u;
                const auto res = verify_mode1_against_oracles(blk, lost, coords, cfg, true);
                REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
                REQUIRE(res.stats.active_tier == exp_tier);
            }
            // Sparse C (both direct sparse and subproduct-tree sparse!)
            {
                FountainConfig cfg{};
                cfg.direct_cauchy_max_erasures = 2u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = 100u;
                cfg.sparse_direct_max_count = 2u;  // Force frequency-cached SubproductTree merge!
                const auto res = verify_mode1_against_oracles(blk, lost, coords, cfg, true);
                REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeC_Sparse);
                REQUIRE(res.stats.active_tier == exp_tier);
            }
        }
    }

    // 3. All 5 Regimes across GF(2^8), GF(2^16), GF(2^32) at realistic block sizes vs Lagrange!
    {
        // 3a. GF(2^8): K = 60 (T = 64), S = 17, e_0 = 20
        Mode1Block blk8;
        blk8.init(60u, 17u, 0x12080060ull);
        std::vector<uint8_t> lost8(60u, 0u);
        for (uint32_t i = 0u; i < 20u; ++i) lost8[i * 3u] = 1u;

        // RegimeA_Residual (2 repair blocks blk=1 & blk=2)
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 10u; ++i) reps.push_back(64u + i * 5u);
            for (uint32_t i = 0u; i < 10u; ++i) reps.push_back(128u + i * 5u);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 8u;
            cfg.residual_fastpath_max_erasures = 32u;
            const auto res = verify_mode1_against_oracles(blk8, lost8, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeA_Residual);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
        }
        // RegimeB_Dense across 2 blocks with C_b != 1 (blk=2 & blk=3)
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 10u; ++i) reps.push_back(128u + i * 4u);
            for (uint32_t i = 0u; i < 10u; ++i) reps.push_back(192u + i * 4u);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 8u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 4u;
            const auto res = verify_mode1_against_oracles(blk8, lost8, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
            REQUIRE(res.stats.dense_block_count == 2u);
        }
        // RegimeBC_Hybrid in GF(2^8): 16 dense in blk=2 + 4 sparse in blk=1,3
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 16u; ++i) reps.push_back(128u + i * 3u);
            reps.push_back(64u + 1u);
            reps.push_back(64u + 50u);
            reps.push_back(192u + 7u);
            reps.push_back(192u + 59u);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 8u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 6u;
            cfg.sparse_direct_max_count = 2u;  // Exercises SubproductTree inside Hybrid!
            const auto res = verify_mode1_against_oracles(blk8, lost8, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
            REQUIRE(res.stats.dense_block_count == 1u);
            REQUIRE(res.stats.sparse_repair_count == 4u);
        }

        // 3b. GF(2^16): K = 180 (T = 256), S = 17, e_0 = 40
        Mode1Block blk16;
        blk16.init(180u, 17u, 0x12160180ull);
        std::vector<uint8_t> lost16(180u, 0u);
        for (uint32_t i = 0u; i < 40u; ++i) lost16[i * 4u + 1u] = 1u;

        // RegimeA_Residual in GF(2^16) (blk=2 with C_b != 1)
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 40u; ++i) reps.push_back(512u + i * 5u);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 16u;
            cfg.residual_fastpath_max_erasures = 64u;
            const auto res = verify_mode1_against_oracles(blk16, lost16, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeA_Residual);
            REQUIRE(res.stats.active_tier == Tier::Tier16);
        }
        // RegimeB_Dense in GF(2^16) across 3 blocks (blk=1, 2, 5)
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 14u; ++i) reps.push_back(256u + i * 11u);
            for (uint32_t i = 0u; i < 14u; ++i) reps.push_back(512u + i * 13u);
            for (uint32_t i = 0u; i < 12u; ++i) reps.push_back(1280u + i * 17u);
            FountainConfig cfg{};
            const auto res = verify_mode1_against_oracles(blk16, lost16, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier16);
            REQUIRE(res.stats.dense_block_count == 3u);
        }
        // RegimeC_Sparse in GF(2^16): 40 scattered 1-per-block repairs (> sparse_direct_max_count=32!)
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 40u; ++i) {
                reps.push_back(256u * (1u + i * 6u) + ((i * 29u) & 255u));
            }
            FountainConfig cfg{};
            const auto res = verify_mode1_against_oracles(blk16, lost16, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeC_Sparse);
            REQUIRE(res.stats.active_tier == Tier::Tier16);
            REQUIRE(res.stats.sparse_repair_count == 40u);
        }

        // 3c. GF(2^32): Scattered 1-per-block repairs reaching packet_id = 5,000,000!
        //     K = 100 (T = 128), S = 19 (odd!), e_0 = 40 (hits Regime C SubproductTree payload merge!)
        Mode1Block blk32;
        blk32.init(100u, 19u, 0x12325000ull);
        std::vector<uint8_t> lost32(100u, 0u);
        for (uint32_t i = 0u; i < 40u; ++i) lost32[i * 2u + (i & 1u)] = 1u;

        // Pure RegimeC_Sparse up to exact packet_id == 5,000,000 (coord = 128 + (5,000,000 - 100) = 5,000,028)!
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 39u; ++i) {
                const uint32_t blk_id = 512u + i * 950u;  // Strictly >= 65536 and 1 per block
                reps.push_back(blk_id * 128u + ((i * 37u) & 127u));
            }
            const uint32_t pid_5m_coord = FountainEncoder::packet_id_to_coord(100u, 5000000u);
            reps.push_back(pid_5m_coord);

            FountainConfig cfg{};  // Default: direct<=32, sparse_direct<=32 -> e_0=40 hits SubproductTree!
            const auto res = verify_mode1_against_oracles(blk32, lost32, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeC_Sparse);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.sparse_repair_count == 40u);
            REQUIRE(res.stats.max_coord == pid_5m_coord);
        }

        // RegimeBC_Hybrid in GF(2^32): 16 dense repairs in blk=514 (C_b != 1) + 40 scattered up to packet_id = 5,000,000!
        {
            std::vector<uint8_t> lost56(100u, 0u);
            for (uint32_t i = 0u; i < 56u; ++i) lost56[i] = 1u;
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 16u; ++i) reps.push_back(514u * 128u + i * 7u);
            for (uint32_t i = 0u; i < 39u; ++i) {
                const uint32_t blk_id = 600u + i * 900u;
                reps.push_back(blk_id * 128u + ((i * 19u) & 127u));
            }
            const uint32_t pid_5m_coord = FountainEncoder::packet_id_to_coord(100u, 5000000u);
            reps.push_back(pid_5m_coord);

            FountainConfig cfg{};
            const auto res = verify_mode1_against_oracles(blk32, lost56, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.dense_block_count == 1u);
            REQUIRE(res.stats.sparse_repair_count == 40u);
            REQUIRE(res.stats.max_coord == pid_5m_coord);
        }
    }

    // 4. Full 100% Systematic Loss: e_0 == K == T (tests T+1 degree monic locator folding!).
    {
        // 4a. K = T = 16 (GF8), blk=2 (single full block C_b!=1) & multi-block blk=1+3 (Vandermonde + Lagrange)
        Mode1Block b16;
        b16.init(16u, 7u, 0xE0160001ull);
        std::vector<uint8_t> all16(16u, 1u);
        {
            std::vector<uint32_t> reps(16u);
            for (uint32_t i = 0u; i < 16u; ++i) reps[i] = 32u + i;
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            const auto res = verify_mode1_against_oracles(b16, all16, reps, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
        }
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 8u; ++i) reps.push_back(16u + i * 2u);
            for (uint32_t i = 0u; i < 8u; ++i) reps.push_back(48u + i * 2u + 1u);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            const auto res = verify_mode1_against_oracles(b16, all16, reps, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
            REQUIRE(res.stats.dense_block_count == 2u);
        }

        // 4b. K = T = 64 (GF8 & GF16 & GF32), e_0 == 64 (single complete block, multi-block, and Hybrid B+C)
        Mode1Block b64;
        b64.init(64u, 11u, 0xE0640002ull);
        std::vector<uint8_t> all64(64u, 1u);
        // GF(2^8): single complete block blk=2 (C_b != 1)
        {
            std::vector<uint32_t> reps(64u);
            for (uint32_t i = 0u; i < 64u; ++i) reps[i] = 128u + i;
            const auto res = verify_mode1_against_oracles(b64, all64, reps, {});
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
        }
        // GF(2^8): 2 partial blocks blk=1 & blk=3
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(64u + i * 2u);
            for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(192u + i * 2u + 1u);
            const auto res = verify_mode1_against_oracles(b64, all64, reps, {});
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier8);
            REQUIRE(res.stats.dense_block_count == 2u);
        }
        // GF(2^16): multi-block blk=5 & blk=9
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(5u * 64u + i * 2u);
            for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(9u * 64u + i * 2u + 1u);
            const auto res = verify_mode1_against_oracles(b64, all64, reps, {});
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier16);
        }
        // GF(2^32): Hybrid B+C with e_0 == K == T == 64 (24 dense in blk=1026 + 40 sparse up to packet_id=5,000,000!)
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 24u; ++i) reps.push_back(1026u * 64u + i * 2u);
            for (uint32_t i = 0u; i < 39u; ++i) {
                reps.push_back((1100u + i * 1900u) * 64u + ((i * 13u) & 63u));
            }
            reps.push_back(FountainEncoder::packet_id_to_coord(64u, 5000000u));
            const auto res = verify_mode1_against_oracles(b64, all64, reps, {});
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
        }

        // 4c. K = T = 256 (GF16 & GF32), e_0 == 256
        Mode1Block b256;
        b256.init(256u, 5u, 0xE2560003ull);
        std::vector<uint8_t> all256(256u, 1u);
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 128u; ++i) reps.push_back(512u + i * 2u);
            for (uint32_t i = 0u; i < 128u; ++i) reps.push_back(768u + i * 2u + 1u);
            const auto res = verify_mode1_against_oracles(b256, all256, reps, {});
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier16);
        }
        {
            std::vector<uint32_t> reps(256u);
            for (uint32_t i = 0u; i < 256u; ++i) reps[i] = 65536u + 512u + i;  // blk = 258, C_b != 1
            const auto res = verify_mode1_against_oracles(b256, all256, reps, {});
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
        }
    }

    // 5. Full 2^32 Rateless Horizon ([2^24, 2^32 - 1], explicitly including coord = 0xFFFFFFFF):
    //    Verify ALL 5 regimes + e_0 == K == T + emit_repair_set against Vandermonde & Lagrange oracles!
    {
        // 5a. Coordinate mapping boundary checks at 2^32 - 1
        REQUIRE(FountainEncoder::is_valid_packet_id(100u, 0xFFFFFFE3u));
        REQUIRE(FountainEncoder::packet_id_to_coord64(100u, 0xFFFFFFE3u) == 0xFFFFFFFFull);
        REQUIRE(!FountainEncoder::is_valid_packet_id(100u, 0xFFFFFFE4u));
        REQUIRE(FountainEncoder::is_valid_packet_id(64u, 0xFFFFFFFFu));
        REQUIRE(FountainEncoder::packet_id_to_coord64(64u, 0xFFFFFFFFu) == 0xFFFFFFFFull);

        // 5b. Small-T (T=16, K=11, odd S=13) checked against BOTH Vandermonde AND Lagrange across [2^24, 0xFFFFFFFF]!
        Mode1Block b11;
        b11.init(11u, 13u, 0x32000011ull);
        std::vector<uint8_t> lost11(11u, 0u);
        lost11[0] = 1u; lost11[2] = 1u; lost11[5] = 1u; lost11[7] = 1u; lost11[10] = 1u;  // e_0 = 5

        // Dense high block ending at 0xFFFFFFFF (blk = 0x0FFFFFFF, coords 0xFFFFFFF0..0xFFFFFFFF)
        const std::vector<uint32_t> hi_dense = {0xFFFFFFF0u, 0xFFFFFFF2u, 0xFFFFFFF7u, 0xFFFFFFFBu, 0xFFFFFFFFu};
        // Scattered across [2^24, 0xFFFFFFFF]
        const std::vector<uint32_t> hi_sparse = {0x01000001u, 0x20000007u, 0x7FFFFFF3u, 0xC000000Bu, 0xFFFFFFFFu};

        {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 32u;
            const auto res = verify_mode1_against_oracles(b11, lost11, hi_sparse, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeA_Direct);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.max_coord == 0xFFFFFFFFu);
        }
        {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 2u;
            cfg.residual_fastpath_max_erasures = 8u;
            const auto res = verify_mode1_against_oracles(b11, lost11, hi_dense, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeA_Residual);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.max_coord == 0xFFFFFFFFu);
        }
        {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 2u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 2u;
            const auto res = verify_mode1_against_oracles(b11, lost11, hi_dense, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.max_coord == 0xFFFFFFFFu);
        }
        {
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 2u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 100u;
            cfg.sparse_direct_max_count = 2u;  // Force frequency-cached SubproductTree above 2^24!
            const auto res = verify_mode1_against_oracles(b11, lost11, hi_sparse, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeC_Sparse);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.max_coord == 0xFFFFFFFFu);
        }

        // 5c. Realistic K=100 (T=128), odd S=19: Regime C (40 scattered 1-per-block across [2^24, 0xFFFFFFFF])
        //     and Hybrid B+C (16 dense in high block + 40 scattered ending at 0xFFFFFFFF) vs Lagrange!
        Mode1Block b100;
        b100.init(100u, 19u, 0x32FFFFFFull);
        {
            std::vector<uint8_t> lost40(100u, 0u);
            for (uint32_t i = 0u; i < 40u; ++i) lost40[i * 2u + (i & 1u)] = 1u;
            std::vector<uint32_t> reps;
            reps.reserve(40u);
            for (uint32_t i = 0u; i < 39u; ++i) {
                // Distinct blocks strictly in [2^24, 2^32 - 128)
                const uint32_t blk_id = 0x00020000u + i * 0x0007C000u;  // blk*128 spans 0x01000000 .. ~0xFA000000
                reps.push_back((blk_id << 7u) | ((i * 29u) & 127u));
            }
            reps.push_back(0xFFFFFFFFu);
            FountainConfig cfg{};
            const auto res = verify_mode1_against_oracles(b100, lost40, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeC_Sparse);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.sparse_repair_count == 40u);
            REQUIRE(res.stats.max_coord == 0xFFFFFFFFu);
        }
        {
            std::vector<uint8_t> lost56(100u, 0u);
            for (uint32_t i = 0u; i < 56u; ++i) lost56[i] = 1u;
            std::vector<uint32_t> reps;
            reps.reserve(56u);
            // 16 dense repairs in penultimate high block [0xFFFFFF00, 0xFFFFFF7F]
            for (uint32_t i = 0u; i < 16u; ++i) reps.push_back(0xFFFFFF00u + i * 7u);
            // 40 scattered 1-per-block repairs spanning [2^24, 0xFFFFFFFF]
            for (uint32_t i = 0u; i < 39u; ++i) {
                const uint32_t blk_id = 0x00020100u + i * 0x0007B000u;
                reps.push_back((blk_id << 7u) | ((i * 17u) & 127u));
            }
            reps.push_back(0xFFFFFFFFu);
            FountainConfig cfg{};
            const auto res = verify_mode1_against_oracles(b100, lost56, reps, cfg);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.dense_block_count == 1u);
            REQUIRE(res.stats.sparse_repair_count == 40u);
            REQUIRE(res.stats.max_coord == 0xFFFFFFFFu);
        }

        // 5d. Full 100% Systematic Loss e_0 == K == T == 64 on the final GF(2^32) block [0xFFFFFFC0..0xFFFFFFFF]
        //     and 2 high blocks [0x01000000..0x0100003F] + [0xFFFFFFC0..0xFFFFFFFF] vs Lagrange!
        Mode1Block b64_hi;
        b64_hi.init(64u, 9u, 0x32E064FFull);
        std::vector<uint8_t> all64_hi(64u, 1u);
        {
            std::vector<uint32_t> reps(64u);
            for (uint32_t i = 0u; i < 64u; ++i) reps[i] = 0xFFFFFFC0u + i;
            const auto res = verify_mode1_against_oracles(b64_hi, all64_hi, reps, {});
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.max_coord == 0xFFFFFFFFu);
        }
        {
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(0x01000000u + i * 2u);
            for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(0xFFFFFFC0u + i * 2u + 1u);
            const auto res = verify_mode1_against_oracles(b64_hi, all64_hi, reps, {});
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.dense_block_count == 2u);
            REQUIRE(res.stats.max_coord == 0xFFFFFFFFu);
        }
    }

    // 6. Horizon-Free Data-Diode Upgrade 2 Verification (runs across ALL supported host ISAs!):
    //    - 4-block intra-epoch AdditiveRebasePlan cross-checked against Vandermonde + Lagrange oracles
    //    - Non-Pow2 K < T (K = 1000, T = 1024) Late-Join known-zero duality (0 Block-0 IFFTs!)
    //      across S in {1, 13, 1408, 1409}, id = 1M & id = 4B, borrowed decode_block() & staged decode()
    //    - Pow2 K = 256 & K = 1024: complete_block_fastpath (T-aligned id=1M & id=4B), unaligned 3-block
    //      LateJoin 50%, Mixed 50% (num_sys > 0 + rebase), Mixed 10% (fft_targets_gf16 + rebase),
    //      2-Epoch Boundary (straddling 0x00100000), Hybrid B+C full-stride rebase, and 4T wave rebase
    //    - Asymmetric T_enc != T_dec (1T -> 4T and 4T -> 1T) bit-exact recovery!
    {
        // 6a. Small-T (K = 11, T = 16, odd S = 13) Non-Pow2 Late-Join across 4 intra-epoch blocks
        //     in the final 65,536-epoch [0xFFFF0000..0xFFFF003F] (guaranteed AdditiveRebasePlan ON
        //     for BOTH GFNI and non-GFNI ISAs!) verified vs Vandermonde AND Lagrange oracles!
        {
            Mode1Block b11_diode;
            b11_diode.init(11u, 13u, 0xD10DE011ull);
            std::vector<uint8_t> all11(11u, 1u);
            const std::vector<uint32_t> reps_4blk = {
                0xFFFF0001u, 0xFFFF0005u, 0xFFFF000Cu,
                0xFFFF0012u, 0xFFFF0019u, 0xFFFF001Eu,
                0xFFFF0020u, 0xFFFF0027u, 0xFFFF002Du,
                0xFFFF0033u, 0xFFFF003Fu,
            };
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 1u;
            const auto res = verify_mode1_against_oracles(b11_diode, all11, reps_4blk, cfg, true);
            REQUIRE(res.stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(res.stats.active_tier == Tier::Tier32);
            REQUIRE(res.stats.dense_block_count == 4u);
        }

        // Helper verifying BOTH borrowed decode_block() AND staged add_packet()/decode()
        // against ground-truth source payloads (with optional asymmetric ThreadPool T_enc != T_dec).
        auto verify_diode_case = [](uint32_t K,
                                    size_t S,
                                    const std::vector<uint32_t>& keep_sys,
                                    const std::vector<uint32_t>& rep_coords,
                                    const FountainConfig& dec_cfg,
                                    FountainDecodeRegime exp_regime,
                                    ParallelForFn enc_par,
                                    ParallelForFn dec_par,
                                    uint64_t seed) {
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t e0 = static_cast<uint32_t>(rep_coords.size());
            REQUIRE(keep_sys.size() + rep_coords.size() == K);

            Mode1Block blk;
            blk.init(K, S, seed);

            const uint32_t enc_threads = enc_par.enabled() ? enc_par.num_threads : 1u;
            const uint32_t dec_threads = dec_par.enabled() ? dec_par.num_threads : 1u;

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(blk.ptrs.data(), enc_par) == Status::Ok);

            std::vector<uint32_t> ridx(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                REQUIRE(rep_coords[i] >= T);
                ridx[i] = rep_coords[i] - T;
            }
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> rep_buf(static_cast<size_t>(e0) * max_w, 0xCCu);
            std::vector<uint8_t*> rptrs(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                rptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_w;
            }
            Workspace emit_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, enc_threads));
            REQUIRE(enc.emit_repair_set(ridx.data(), e0, rptrs.data(), emit_ws, enc_par) == Status::Ok);

            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            std::vector<size_t> plens;
            pids.reserve(K);
            pptrs.reserve(K);
            plens.reserve(K);
            for (uint32_t m : keep_sys) {
                pids.push_back(m);
                pptrs.push_back(blk.ptrs[m]);
                plens.push_back(S);
            }
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[i]);
                pids.push_back(pid);
                pptrs.push_back(rptrs[i]);
                plens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
            }

            // (i) One-shot borrowed decode_block()
            {
                std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0xA5u);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                }
                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, dec_cfg, dec_threads));
                FountainDecoder dec;
                REQUIRE(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(), K,
                                         out_ptrs.data(), dec_ws, dec_par, dec_cfg) == Status::Ok);
                REQUIRE(dec.last_stats().active_tier == Tier::Tier32);
                REQUIRE(dec.last_stats().regime == exp_regime);
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], S) == 0);
                }
            }

            // (ii) Staged add_packet() + decode()
            {
                std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                }
                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, dec_cfg, dec_threads));
                FountainDecoder dec;
                REQUIRE(dec.reset(K, S, dec_ws, dec_cfg) == Status::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(dec.add_packet(pids[i], pptrs[i], plens[i]) == Status::Ok);
                }
                REQUIRE(dec.can_decode());
                REQUIRE(dec.decode(out_ptrs.data(), dec_par) == Status::Ok);
                REQUIRE(dec.last_stats().active_tier == Tier::Tier32);
                REQUIRE(dec.last_stats().regime == exp_regime);
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], S) == 0);
                }
            }
        };

        ThreadPool pool(4u);

        // 6b. Non-Pow2 K = 1000 (T = 1024) Late-Join known-zero duality across S in {1, 13, 1408, 1409}
        //     at BOTH id = 1M (unaligned 3-block 50% loss) AND id = 4B (0xFFFF0333, 3-block 50% loss)!
        for (size_t S : {size_t{1u}, size_t{13u}, size_t{1408u}, size_t{1409u}}) {
            for (uint32_t base_c : {uint32_t{1000333u}, uint32_t{0xFFFF0333u}}) {
                std::vector<uint32_t> reps;
                reps.reserve(1000u);
                for (uint32_t i = 0u; i < 1000u; ++i) {
                    reps.push_back(base_c + i * 2u);  // 50% loss -> spans ~2000 coords across 3 blocks!
                }
                verify_diode_case(1000u, S, {}, reps, FountainConfig{},
                                  FountainDecodeRegime::RegimeB_Dense, {}, {},
                                  0xD10DE1000ull ^ S ^ base_c);
            }
        }

        // 6c. K = 1024: T-aligned complete_block_fastpath (id=1M & id=4B), unaligned 3-blk LateJoin 50%,
        //     Mixed 50% (num_sys > 0 + rebase), Mixed 10% (fft_targets_gf16 + rebase), 2-Epoch Boundary,
        //     and Hybrid B+C (full-stride rebase + sparse finisher)!
        {
            // T-aligned complete_block_fastpath at id=1M (0x00100000) and id=4B (0xFFFFF800)
            for (uint32_t base_c : {uint32_t{0x00100000u}, uint32_t{0xFFFFF800u}}) {
                std::vector<uint32_t> reps(1024u);
                for (uint32_t i = 0u; i < 1024u; ++i) reps[i] = base_c + i;
                verify_diode_case(1024u, 1409u, {}, reps, FountainConfig{},
                                  FountainDecodeRegime::RegimeB_Dense, {}, {},
                                  0xD10DE0001ull ^ base_c);
            }

            // Unaligned 3-block LateJoin 50% at id=4B (0xFFFF0333)
            {
                std::vector<uint32_t> reps(1024u);
                for (uint32_t i = 0u; i < 1024u; ++i) reps[i] = 0xFFFF0333u + i * 2u;
                verify_diode_case(1024u, 1408u, {}, reps, FountainConfig{},
                                  FountainDecodeRegime::RegimeB_Dense, {}, {},
                                  0xD10DE0002ull);
            }

            // Mixed 50% (num_sys = 512 > 0, 2-3 intra-epoch dense blocks at 0xFFFF0333 -> rebase + Block-0 XOR!)
            {
                std::vector<uint32_t> keep(512u), reps(512u);
                for (uint32_t i = 0u; i < 512u; ++i) {
                    keep[i] = i * 2u;
                    reps[i] = 0xFFFF0333u + i * 2u;
                }
                verify_diode_case(1024u, 1409u, keep, reps, FountainConfig{},
                                  FountainDecodeRegime::RegimeB_Dense, {}, {},
                                  0xD10DE0003ull);
            }

            // Mixed sparse-L0 with forced RegimeB_Dense + fft_targets_gf16 (non-rebased path:
            // e0 = 64 in 8 leaves <= 16, 2 intra-epoch blocks at 0xFFFF0000 & 0xFFFF0400)
            {
                std::vector<uint8_t> is_lost(1024u, 0u);
                for (uint32_t lf = 0u; lf < 8u; ++lf) {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        is_lost[lf * 16u + j] = 1u;
                    }
                }
                std::vector<uint32_t> keep, reps;
                for (uint32_t i = 0u; i < 1024u; ++i) {
                    if (!is_lost[i]) keep.push_back(i);
                }
                for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(0xFFFF0000u + i * 4u);
                for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(0xFFFF0400u + i * 4u);
                FountainConfig fcfg{};
                fcfg.direct_cauchy_max_erasures = 0u;
                fcfg.residual_fastpath_max_erasures = 0u;
                fcfg.dense_block_min_packets = 1u;
                verify_diode_case(1024u, 1409u, keep, reps, fcfg,
                                  FountainDecodeRegime::RegimeB_Dense, {}, {},
                                  0xD10DE0004ull);
            }

            // Mixed sparse-L0 clearing BOTH use_fft_targets_regb AND want_epoch_rebase on ALL ISAs
            // (including GFNI): T = 2048, e0 = 504 in 32 contiguous 16-row leaves (32*4<=128, 504*4<2048),
            // 2 top-epoch blocks 0xFFFF0000 (252) + 0xFFFF0800 (252) -> savings (49+47)*1008 = 96,768 > 47*2048!
            {
                std::vector<uint32_t> keep, reps;
                keep.reserve(2048u - 504u);
                reps.reserve(504u);
                for (uint32_t i = 504u; i < 2048u; ++i) keep.push_back(i);
                for (uint32_t i = 0u; i < 252u; ++i) reps.push_back(0xFFFF0000u + i * 8u);
                for (uint32_t i = 0u; i < 252u; ++i) reps.push_back(0xFFFF0800u + i * 8u + 3u);
                FountainConfig fcfg{};
                fcfg.direct_cauchy_max_erasures = 0u;
                fcfg.residual_fastpath_max_erasures = 0u;
                fcfg.dense_block_min_packets = 1u;
                verify_diode_case(2048u, 65u, keep, reps, fcfg,
                                  FountainDecodeRegime::RegimeB_Dense, {}, {},
                                  0xD10DE2048ull);
            }

            // 2-Epoch Boundary (straddling 0x00100000: blocks 0x000FFC00 and 0x00100000 -> no rebase,
            // mixed non-rebased ifft_gf32 on Dual-Group layout + Block-0 fft_gf16!)
            {
                std::vector<uint32_t> reps(1024u);
                for (uint32_t i = 0u; i < 512u; ++i) reps[i] = 0x000FFC00u + i * 2u;
                for (uint32_t i = 0u; i < 512u; ++i) reps[512u + i] = 0x00100000u + i * 2u + 1u;
                verify_diode_case(1024u, 1409u, {}, reps, FountainConfig{},
                                  FountainDecodeRegime::RegimeB_Dense, {}, {},
                                  0xD10DE0005ull);
            }

            // Hybrid B+C full-stride intra-epoch rebase (K = 256, S = 13: 3 intra-epoch dense blocks at
            // 0xFFFF0000..0xFFFF02FF + 10 scattered sparse repairs + surviving sources!)
            {
                std::vector<uint32_t> keep, reps;
                for (uint32_t i = 160u; i < 256u; ++i) keep.push_back(i);  // 96 survivors, e0 = 160
                for (uint32_t b = 0u; b < 3u; ++b) {
                    for (uint32_t i = 0u; i < 50u; ++i) {
                        reps.push_back(0xFFFF0000u + b * 256u + i * 5u);
                    }
                }
                // 10 scattered sparse repairs in other blocks (different epochs too!)
                for (uint32_t i = 0u; i < 10u; ++i) {
                    reps.push_back(0x01000000u + i * 0x00040000u + (i * 17u));
                }
                FountainConfig hcfg{};
                hcfg.direct_cauchy_max_erasures = 0u;
                hcfg.residual_fastpath_max_erasures = 0u;
                hcfg.dense_block_min_packets = 16u;
                verify_diode_case(256u, 13u, keep, reps, hcfg,
                                  FountainDecodeRegime::RegimeBC_Hybrid, {}, {},
                                  0xD10DE0006ull);
            }

            // > 16 dense blocks shared-mask streaming 4-plane rebase + survivor addition
            // (K = T = 256, S = 19: 17 blocks x 8 repairs in top epoch 0xFFFF + 120 surviving sources;
            //  unrounded savings >= 17 * 24 * 32 = 13,056 > 44 * 256 = 11,264 on ALL ISAs!)
            {
                std::vector<uint32_t> keep, reps;
                keep.reserve(120u);
                reps.reserve(136u);
                for (uint32_t i = 0u; i < 120u; ++i) keep.push_back(i);
                for (uint32_t b = 0u; b < 17u; ++b) {
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        reps.push_back(0xFFFF0000u + b * 256u + i * 29u);
                    }
                }
                FountainConfig scfg{};
                scfg.direct_cauchy_max_erasures = 0u;
                scfg.residual_fastpath_max_erasures = 0u;
                scfg.dense_block_min_packets = 8u;
                verify_diode_case(256u, 19u, keep, reps, scfg,
                                  FountainDecodeRegime::RegimeB_Dense, {}, {},
                                  0xD10DE0017ull);
            }

            // Multi-block parallel wave (can_par_blocks == true) with full-stride rebase (K = 256, S = 64, 4T)!
            {
                std::vector<uint32_t> keep, reps;
                for (uint32_t i = 180u; i < 256u; ++i) keep.push_back(i);  // 76 survivors, e0 = 180
                for (uint32_t b = 0u; b < 3u; ++b) {
                    for (uint32_t i = 0u; i < 60u; ++i) {
                        reps.push_back(0xFFFF0000u + b * 256u + i * 4u);
                    }
                }
                FountainConfig wcfg{};
                wcfg.direct_cauchy_max_erasures = 0u;
                wcfg.residual_fastpath_max_erasures = 0u;
                wcfg.parallel_min_work_bytes = 0u;
                verify_diode_case(256u, 64u, keep, reps, wcfg,
                                  FountainDecodeRegime::RegimeB_Dense, {}, pool.parallel_for_fn(),
                                  0xD10DE0007ull);
            }
        }

        // 6d. Asymmetric T_enc != T_dec (4T -> 1T and 1T -> 4T) on Non-Pow2 K = 1000, S = 1409 @ id = 4B!
        {
            std::vector<uint32_t> reps(1000u);
            for (uint32_t i = 0u; i < 1000u; ++i) reps[i] = 0xFFFF0333u + i * 2u;
            FountainConfig mt_cfg{};
            mt_cfg.parallel_min_work_bytes = 0u;
            verify_diode_case(1000u, 1409u, {}, reps, mt_cfg,
                              FountainDecodeRegime::RegimeB_Dense,
                              pool.parallel_for_fn(), {}, 0xD10DE4101ull);
            verify_diode_case(1000u, 1409u, {}, reps, mt_cfg,
                              FountainDecodeRegime::RegimeB_Dense,
                              {}, pool.parallel_for_fn(), 0xD10DE1402ull);
        }
    }

    // 7. Straddling Decode Upgrade B Verification (runs across ALL 7 supported host ISAs!):
    //    - T1->T2 (255->256 & Clip-3 mixed Tier-8/16), T2 32K straddle (K=256 & K=1024), T2->T3
    //      65536 straddle (ep=0 tie-break & ep=1 anchor + ep=0 tail), Mid-Ep 32K @ 4B, 2-Ep 0xFFFF0000
    //    - Compact B + C1 Direct-Wire Cauchy Fusion across ALL 3 tiers (Tier8, Tier16 Dual-Group,
    //      Tier32 Dual-Group + Anchor-Epoch) with k_s in {1, 3, 5, 16} (explicitly asserting
    //      last_stats().sparse_repair_count!), mixed Tier-8/16/32 wire packets, odd S in {1, 13, 1409},
    //      BOTH full FFT and fft_targets_gf32 with multi-tile width change (S=2053 -> tiles 512, 2/64!)
    //    - Occupancy-gated anchor selection regression (Astra SB-P1-2 singleton counterexample)
    //    - 3-Epoch Chained Rebase (Compact Dual-Group, genuine 4T multi-slab dispatch_chunks=4,
    //      Full-Stride fused dense_masks, AND >16-block 18-blk streaming 4-plane with 2 chained
    //      rebases + minor tail) guaranteed to trigger >= 2 qualifying non-anchor rebases on ALL
    //      7 ISAs including AVX2+GFNI & AVX-512+GFNI
    //    - Tight-workspace verification: multi-slab 4T>1T min-1T budget AND observable Compact->
    //      Full-Stride workspace fallback (kDiagRegbFullStride == 2, kDiagRegbCompact == 0)
    //    - Asymmetric T_enc != T_dec (4T->1T, 1T->4T, 4T->4T) with dispatch_chunks > 1 on BOTH
    //      Tier32 Clip-5 (k_s = 5) AND 3-Epoch Chained Rebase + C1!
    {
        constexpr uint32_t kDiagRegbCompact = 2u;
        constexpr uint32_t kDiagRegbFullStride = 3u;
        constexpr uint32_t kDiagRegbFftTargets = 0u;
        static constexpr uint32_t kAnySparseCount = 0xFFFFFFFFu;

        struct ScopedDiagReset {
            ScopedDiagReset() noexcept {
                serval::detail::fountain_diag_reset();
                serval::detail::fountain_diag_set_enabled(true);
            }
            ~ScopedDiagReset() noexcept {
                serval::detail::fountain_diag_set_enabled(false);
            }
        };

        auto verify_straddle_case = [](uint32_t K,
                                       size_t S,
                                       const std::vector<uint32_t>& keep_sys,
                                       const std::vector<uint32_t>& rep_coords,
                                       const FountainConfig& dec_cfg,
                                       FountainDecodeRegime exp_regime,
                                       Tier exp_tier,
                                       ParallelForFn enc_par,
                                       ParallelForFn dec_par,
                                       bool expect_compact,
                                       bool expect_fft_targets,
                                       uint64_t seed,
                                       uint32_t exp_sparse = 0xFFFFFFFFu) {
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t e0 = static_cast<uint32_t>(rep_coords.size());
            REQUIRE(keep_sys.size() + rep_coords.size() == K);

            Mode1Block blk;
            blk.init(K, S, seed);

            const uint32_t enc_threads = enc_par.enabled() ? enc_par.num_threads : 1u;
            const uint32_t dec_threads = dec_par.enabled() ? dec_par.num_threads : 1u;

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(blk.ptrs.data(), enc_par) == Status::Ok);

            std::vector<uint32_t> ridx(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                REQUIRE(rep_coords[i] >= T);
                ridx[i] = rep_coords[i] - T;
            }
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> rep_buf(static_cast<size_t>(e0) * max_w, 0xCCu);
            std::vector<uint8_t*> rptrs(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                rptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_w;
            }
            Workspace emit_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, enc_threads));
            REQUIRE(enc.emit_repair_set(ridx.data(), e0, rptrs.data(), emit_ws, enc_par) == Status::Ok);

            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            std::vector<size_t> plens;
            pids.reserve(K);
            pptrs.reserve(K);
            plens.reserve(K);
            for (uint32_t m : keep_sys) {
                pids.push_back(m);
                pptrs.push_back(blk.ptrs[m]);
                plens.push_back(S);
            }
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[i]);
                pids.push_back(pid);
                pptrs.push_back(rptrs[i]);
                plens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
            }

            ScopedDiagReset diag_guard;

            // (i) One-shot borrowed decode_block()
            {
                std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0xA5u);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                }
                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, dec_cfg, dec_threads));
                FountainDecoder dec;
                REQUIRE(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(), K,
                                         out_ptrs.data(), dec_ws, dec_par, dec_cfg) == Status::Ok);
                REQUIRE(dec.last_stats().active_tier == exp_tier);
                REQUIRE(dec.last_stats().regime == exp_regime);
                if (exp_sparse != kAnySparseCount) {
                    REQUIRE(dec.last_stats().sparse_repair_count == exp_sparse);
                }
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], S) == 0);
                }
            }

            // (ii) Staged add_packet() + decode()
            {
                std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                }
                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, dec_cfg, dec_threads));
                FountainDecoder dec;
                REQUIRE(dec.reset(K, S, dec_ws, dec_cfg) == Status::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(dec.add_packet(pids[i], pptrs[i], plens[i]) == Status::Ok);
                }
                REQUIRE(dec.can_decode());
                REQUIRE(dec.decode(out_ptrs.data(), dec_par) == Status::Ok);
                REQUIRE(dec.last_stats().active_tier == exp_tier);
                REQUIRE(dec.last_stats().regime == exp_regime);
                if (exp_sparse != kAnySparseCount) {
                    REQUIRE(dec.last_stats().sparse_repair_count == exp_sparse);
                }
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], S) == 0);
                }
            }

            if (expect_compact) {
                REQUIRE(serval::detail::fountain_diag_get(kDiagRegbCompact) == 2u);
                REQUIRE(serval::detail::fountain_diag_get(kDiagRegbFullStride) == 0u);
            } else {
                REQUIRE(serval::detail::fountain_diag_get(kDiagRegbFullStride) == 2u);
                REQUIRE(serval::detail::fountain_diag_get(kDiagRegbCompact) == 0u);
            }
            if (expect_fft_targets) {
                REQUIRE(serval::detail::fountain_diag_get(kDiagRegbFftTargets) == 2u);
            }
        };

        ThreadPool spool(4u);

        // 7a. T1->T2 Straddles (255->256 LJ 50% c=160 & c=251 with 3 mixed Tier-8/16 sparse packets!)
        for (size_t S : {size_t{1u}, size_t{13u}, size_t{1409u}}) {
            {
                std::vector<uint32_t> reps(128u);
                for (uint32_t i = 0u; i < 128u; ++i) reps[i] = 160u + i * 2u;
                verify_straddle_case(128u, S, {}, reps, FountainConfig{},
                                     FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                     {}, {}, true, false, 0x57A10001ull ^ S, 0u);
            }
            {
                // 3 sparse packets in blk 1 ([251, 253, 255] -> Tier-8 wire len S!), rest in blk 2..3 (Tier-16!)
                std::vector<uint32_t> reps(128u);
                for (uint32_t i = 0u; i < 128u; ++i) reps[i] = 251u + i * 2u;
                verify_straddle_case(128u, S, {}, reps, FountainConfig{},
                                     FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier16,
                                     {}, {}, true, false, 0x57A10002ull ^ S, 3u);
            }
        }

        // 7b. Tier2 32K Straddle (K = 256 small-domain AND K = 1024 large-domain!)
        //     + T2->T3 65536 Straddle (ep=0 tie-break & ep=1 anchor + ep=0 tail)
        {
            // T2 32K straddle: K=256, 32600 + 2*i crosses 32,768 across 3 blocks
            std::vector<uint32_t> reps256(256u);
            for (uint32_t i = 0u; i < 256u; ++i) reps256[i] = 32600u + i * 2u;
            verify_straddle_case(256u, 1409u, {}, reps256, FountainConfig{},
                                 FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                 {}, {}, true, false, 0x57A20001ull, 0u);

            // T2 32K straddle: K=1024, 31900 + 2*i (max coord 33946 < 65536 -> Tier16!)
            // crosses 32,768 across 3 blocks exercising large-domain mask-cost partition!
            std::vector<uint32_t> reps1024_32k(1024u);
            for (uint32_t i = 0u; i < 1024u; ++i) reps1024_32k[i] = 31900u + i * 2u;
            verify_straddle_case(1024u, 1409u, {}, reps1024_32k, FountainConfig{},
                                 FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                 {}, {}, true, false, 0x57A20010ull, 0u);

            // T2->T3 65536 straddle (ep=0 tie-break: 1 blk in ep=0 + 1 blk in ep=1)
            std::vector<uint32_t> reps_tie(256u);
            for (uint32_t i = 0u; i < 128u; ++i) reps_tie[i] = 65280u + i * 2u;
            for (uint32_t i = 0u; i < 128u; ++i) reps_tie[128u + i] = 65536u + i * 2u + 1u;
            verify_straddle_case(256u, 1409u, {}, reps_tie, FountainConfig{},
                                 FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                 {}, {}, true, false, 0x57A20002ull, 0u);

            // T2->T3 65536 straddle (K=1000: 1 blk in ep=0 + 2 blks in ep=1)
            std::vector<uint32_t> reps_e1(1000u);
            for (uint32_t i = 0u; i < 1000u; ++i) reps_e1[i] = 64800u + i * 2u;
            verify_straddle_case(1000u, 1409u, {}, reps_e1, FountainConfig{},
                                 FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                 {}, {}, true, false, 0x57A20003ull, 0u);
        }

        // 7c. Mid-Ep 32K @ 4B (0xFFFF8000 straddle) & 2-Ep 0xFFFF0000 (3-blk)
        //     + Occupancy-aware singleton anchor regression (Astra SB-P1-2!)
        {
            std::vector<uint32_t> reps_mid(256u);
            for (uint32_t i = 0u; i < 256u; ++i) reps_mid[i] = 0xFFFF7F00u + i * 2u;
            verify_straddle_case(256u, 1409u, {}, reps_mid, FountainConfig{},
                                 FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                 {}, {}, true, false, 0x57A30001ull, 0u);

            std::vector<uint32_t> reps_2ep(1000u);
            for (uint32_t i = 0u; i < 1000u; ++i) reps_2ep[i] = 0xFFFEF900u + i * 2u;
            verify_straddle_case(1000u, 1409u, {}, reps_2ep, FountainConfig{},
                                 FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                 {}, {}, true, false, 0x57A30002ull, 0u);

            // Astra SB-P1-2 singleton counterexample: K=T=1024, 2 losses, 1022 survivors,
            // 1 repair each in 0xFFFF0000 and 0xFFFF0400 (occupancy-gated anchor_ep == 0!).
            std::vector<uint32_t> keep_s;
            for (uint32_t i = 2u; i < 1024u; ++i) keep_s.push_back(i);
            std::vector<uint32_t> reps_s = {0xFFFF0000u, 0xFFFF0400u};
            FountainConfig scfg{};
            scfg.direct_cauchy_max_erasures = 0u;
            scfg.residual_fastpath_max_erasures = 0u;
            scfg.dense_block_min_packets = 1u;
            verify_straddle_case(1024u, 1409u, keep_s, reps_s, scfg,
                                 FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                 {}, {}, true, true, 0x57A30003ull, 0u);
        }

        // 7d. Compact B + C1 Direct-Wire Cauchy Fusion across ALL 3 tiers (k_s = 1, 3, 5, 16, mixed-tier odd S!)
        {
            // (i) Tier 8 Compact B + C1 (K = 60, T = 64, odd S in {1, 13}, k_s = 3)
            for (size_t S : {size_t{1u}, size_t{13u}}) {
                std::vector<uint32_t> keep, reps;
                for (uint32_t i = 20u; i < 60u; ++i) keep.push_back(i);  // e0 = 20
                for (uint32_t i = 0u; i < 17u; ++i) reps.push_back(128u + i * 3u);  // blk 2 dense
                reps.push_back(65u);
                reps.push_back(195u);
                reps.push_back(250u);  // 3 sparse in blks 1 & 3
                FountainConfig cfg{};
                cfg.direct_cauchy_max_erasures = 8u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = 8u;
                verify_straddle_case(60u, S, keep, reps, cfg,
                                     FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier8,
                                     {}, {}, true, false, 0x57A40008ull ^ S, 3u);
            }

            // (ii) Tier 16 Dual-Group Compact B + C1 (K = 256, S = 1409 straddling L inside w_slab, k_s = 16)
            {
                std::vector<uint32_t> keep, reps;
                for (uint32_t i = 116u; i < 256u; ++i) keep.push_back(i);  // e0 = 116
                for (uint32_t i = 0u; i < 50u; ++i) reps.push_back(512u + i * 5u);
                for (uint32_t i = 0u; i < 50u; ++i) reps.push_back(768u + i * 5u + 1u);
                // 16 scattered sparse repairs across distinct blocks
                for (uint32_t j = 0u; j < 16u; ++j) {
                    reps.push_back((10u + j * 3u) * 256u + ((j * 13u) & 255u));
                }
                FountainConfig cfg{};
                cfg.direct_cauchy_max_erasures = 0u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = 16u;
                verify_straddle_case(256u, 1409u, keep, reps, cfg,
                                     FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier16,
                                     {}, {}, true, false, 0x57A40016ull, 16u);
            }

            // (iii) Tier 32 Dual-Group Clip-1 (k_s = 1), Clip-5 (k_s = 5, plus 4T asymmetric!),
            //       and Mixed-Tier k_s = 16 (Tier-8 wire len S + Tier-16 + Tier-32 4B!)
            for (size_t S : {size_t{1u}, size_t{13u}, size_t{1409u}}) {
                // Clip-1 @ 0xFFFF0000 - 1 (K = 256, k_s = 1)
                std::vector<uint32_t> reps_c1(256u);
                reps_c1[0] = 0xFFFEFFFFu;
                for (uint32_t i = 1u; i < 256u; ++i) reps_c1[i] = 0xFFFF0000u + i * 2u;
                FountainConfig cfg_c1{};
                cfg_c1.dense_block_min_packets = 8u;
                verify_straddle_case(256u, S, {}, reps_c1, cfg_c1,
                                     FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                     {}, {}, true, false, 0x57A40100ull ^ S, 1u);

                // Real Tier32 Clip-5 (K = 256, exact k_s = 5 in 0xFFFEFF00 + 251 dense in 0xFFFF!)
                std::vector<uint32_t> reps_c5(256u);
                for (uint32_t j = 0u; j < 5u; ++j) reps_c5[j] = 0xFFFEFFF7u + j * 2u;
                for (uint32_t i = 5u; i < 256u; ++i) reps_c5[i] = 0xFFFF0000u + (i - 5u) * 2u;
                FountainConfig cfg_c5{};
                cfg_c5.dense_block_min_packets = 8u;
                verify_straddle_case(256u, S, {}, reps_c5, cfg_c5,
                                     FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                     {}, {}, true, false, 0x57A40150ull ^ S, 5u);
                if (S == 1409u) {
                    // Genuine multi-slab parallel Compact B+C1 (min_slab = 64 -> dispatch_chunks = 4!)
                    // across asymmetric T_enc != T_dec (4T->1T, 1T->4T, 4T->4T) on Clip-5!
                    FountainConfig mt_c5 = cfg_c5;
                    mt_c5.parallel_min_work_bytes = 0u;
                    mt_c5.parallel_min_slab_bytes = 64u;
                    verify_straddle_case(256u, S, {}, reps_c5, mt_c5,
                                         FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                         spool.parallel_for_fn(), {}, true, false,
                                         0x57A40151ull, 5u);
                    verify_straddle_case(256u, S, {}, reps_c5, mt_c5,
                                         FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                         {}, spool.parallel_for_fn(), true, false,
                                         0x57A40152ull, 5u);
                    verify_straddle_case(256u, S, {}, reps_c5, mt_c5,
                                         FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                         spool.parallel_for_fn(), spool.parallel_for_fn(),
                                         true, false, 0x57A40153ull, 5u);
                }

                // Mixed-Tier k_s = 16 (K = 120, T = 128: Tier-8 + Tier-16 + Tier-32 sparse + top-epoch dense!)
                std::vector<uint32_t> keep_m, reps_m;
                for (uint32_t i = 100u; i < 120u; ++i) keep_m.push_back(i);  // 20 survivors, e0 = 100
                // 84 dense across 3 blocks in epoch 0xFFFF
                for (uint32_t b = 0u; b < 3u; ++b) {
                    for (uint32_t i = 0u; i < 28u; ++i) {
                        reps_m.push_back(0xFFFF0000u + b * 128u + i * 4u);
                    }
                }
                // 16 sparse: 1 in Tier-8 (< 256, wire len S!), 5 in Tier-16, 10 across Tier-32 epochs!
                reps_m.push_back(200u);  // blk 1 (< 256 -> Tier-8 wire packet!)
                for (uint32_t j = 0u; j < 5u; ++j) reps_m.push_back((10u + j * 11u) * 128u + j * 7u);
                for (uint32_t j = 0u; j < 10u; ++j) {
                    reps_m.push_back(0x01000000u + j * 0x00110000u + j * 9u);
                }
                FountainConfig cfg_m{};
                cfg_m.direct_cauchy_max_erasures = 0u;
                cfg_m.residual_fastpath_max_erasures = 0u;
                cfg_m.dense_block_min_packets = 16u;
                verify_straddle_case(120u, S, keep_m, reps_m, cfg_m,
                                     FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                     {}, {}, true, false, 0x57A40200ull ^ S, 16u);
            }

            // (iv) Pure Regime C1 inside Compact (num_sys > 0, num_dense_blocks == 0, k_s <= tau_c1)
            {
                std::vector<uint32_t> keep, reps;
                for (uint32_t i = 6u; i < 64u; ++i) keep.push_back(i);
                for (uint32_t j = 0u; j < 6u; ++j) reps.push_back(0xFFFF0000u + j * 256u + j * 5u);
                FountainConfig cfg{};
                cfg.direct_cauchy_max_erasures = 2u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = 100u;
                verify_straddle_case(64u, 1409u, keep, reps, cfg,
                                     FountainDecodeRegime::RegimeC_Sparse, Tier::Tier32,
                                     {}, {}, true, true, 0x57A40300ull, 6u);
            }
        }

        // 7e. Anchor-Epoch != 0 + num_sys > 0 + fft_targets_gf32 WITH genuine multi-tile width change!
        //     BOTH Pure-B (k_s = 0) AND Compact B + C1 (k_s = 4, mixed-tier!)
        //     T = 2048, S = 2053 (L = 514, simd = 576, w_slab = 512 -> borrowed tiles [512, 2],
        //     staged tiles [512, 64] -> exercises out_ptrs[2..3] +w rebinding on shorter 2nd tile!)
        for (uint32_t extra_sparse : {0u, 4u}) {
            std::vector<uint32_t> keep, reps;
            const uint32_t e0 = 504u;
            for (uint32_t i = e0; i < 2048u; ++i) keep.push_back(i);  // 32 contiguous 16-row leaves
            const uint32_t per_blk = (e0 - extra_sparse) / 2u;
            for (uint32_t i = 0u; i < per_blk; ++i) reps.push_back(0xFFFF0000u + i * 8u);
            for (uint32_t i = 0u; i < (e0 - extra_sparse) - per_blk; ++i) {
                reps.push_back(0xFFFF0800u + i * 8u + 3u);
            }
            for (uint32_t j = 0u; j < extra_sparse; ++j) {
                // Mix Tier-16 and Tier-32 sparse packets
                reps.push_back((j == 0u) ? 4097u : (0x02000000u + j * 0x00020000u + j * 13u));
            }
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 16u;
            verify_straddle_case(2048u, 2053u, keep, reps, cfg,
                                 (extra_sparse == 0u) ? FountainDecodeRegime::RegimeB_Dense
                                                      : FountainDecodeRegime::RegimeBC_Hybrid,
                                 Tier::Tier32, {}, {}, true, true, 0x57A50000ull ^ extra_sparse,
                                 extra_sparse);
        }

        // 7f. 3-Epoch Chained Rebase (guaranteed >= 2 occupancy-weighted qualifying non-anchor
        //     rebases on ALL 7 ISAs incl. AVX2+GFNI & AVX-512+GFNI!):
        //     K = T = 512 (log_t = 9, full_bfly = 2304): GFNI thresh = 126*2304 = 290,304;
        //     32 pkts/blk -> pruned_bfly = 1760 -> 4 blks/ep = 4*43*1760 = 302,720 > 290,304!
        //     - Epoch 0x0001 (4 blks, qualifying non-anchor #1) -> Epoch 0x1234 (4 blks, #2)
        //       -> Epoch 0xFFFF (5 blks, anchor_ep = 378,400 > origin_bonus = 183,481!)
        //       + Epoch 0x7777 (1 blk, 75,680 <= 149,760 -> non-qualifying minor tail!)
        //       + 61 survivors + k_s = 3 mixed-tier sparse (14 dense blks <= 16 -> Compact!)
        {
            std::vector<uint32_t> keep, reps;
            // 14 dense blocks x 32 repairs = 448 + 3 sparse = 451 -> 61 survivors!
            for (uint32_t i = 0u; i < 61u; ++i) keep.push_back(i * 8u);
            // 4 blocks in epoch 0x0001
            for (uint32_t b = 0u; b < 4u; ++b) {
                for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(0x00010000u + b * 512u + i * 15u);
            }
            // 4 blocks in epoch 0x1234
            for (uint32_t b = 0u; b < 4u; ++b) {
                for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(0x12340000u + b * 512u + i * 15u + 1u);
            }
            // 1 minor tail block in epoch 0x7777 (non-qualifying direct ifft_gf32!)
            for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(0x77770000u + i * 15u + 2u);
            // 5 blocks in epoch 0xFFFF (dominant anchor_ep -> 0 rebases!)
            for (uint32_t b = 0u; b < 5u; ++b) {
                for (uint32_t i = 0u; i < 32u; ++i) reps.push_back(0xFFFF0000u + b * 512u + i * 15u + 3u);
            }
            // 3 sparse packets across distinct epochs (including Tier-16 coord!)
            reps.push_back(20u * 512u + 5u);
            reps.push_back(0x22220000u + 7u);
            reps.push_back(0xFFFFFFFFu);

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 16u;

            // (i) 1T Compact (14 dense blocks + 3 sparse + 2 chained rebases + 1 minor tail + survivors!)
            verify_straddle_case(512u, 1409u, keep, reps, cfg,
                                 FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                 {}, {}, true, false, 0x57A60001ull, 3u);

            // (ii) Genuine multi-slab parallel Compact (min_slab=64 -> dispatch_chunks=4!) across
            //      asymmetric T_enc != T_dec (4T->1T, 1T->4T, 4T->4T) on same 3-epoch chained + C1!
            FountainConfig mt_cfg = cfg;
            mt_cfg.parallel_min_work_bytes = 0u;
            mt_cfg.parallel_min_slab_bytes = 64u;
            verify_straddle_case(512u, 1409u, keep, reps, mt_cfg,
                                 FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                 spool.parallel_for_fn(), {}, true, false, 0x57A60002ull, 3u);
            verify_straddle_case(512u, 1409u, keep, reps, mt_cfg,
                                 FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                 {}, spool.parallel_for_fn(), true, false, 0x57A60003ull, 3u);
            verify_straddle_case(512u, 1409u, keep, reps, mt_cfg,
                                 FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                 spool.parallel_for_fn(), spool.parallel_for_fn(), true, false,
                                 0x57A60004ull, 3u);

            // (iii) Full-Stride fused dense_masks chained 4-plane rebase (k_s = 3 > sparse_direct_max_count = 1!)
            FountainConfig fs_cfg = cfg;
            fs_cfg.sparse_direct_max_count = 1u;
            verify_straddle_case(512u, 19u, keep, reps, fs_cfg,
                                 FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                 {}, {}, false, false, 0x57A60005ull, 3u);
        }

        // 7g. > 16 dense blocks streaming 4-plane chained rebase with **2** chained streaming
        //     rebases + minor tail on ALL 7 ISAs incl. GFNI!
        //     K = T = 512 (log_t = 9, full_bfly = 2304): 18 dense blks x 24 pkts (pruned_bfly = 1640):
        //       5 blks in 0x0001 (352,600 > 290,304) -> 5 blks in 0x1234 (352,600 > 290,304)
        //       -> 7 blks in 0xFFFF (anchor = 493,640) + 1 minor tail in 0x7777 (70,520 <= 149,760)!
        {
            std::vector<uint32_t> keep, reps;
            for (uint32_t i = 0u; i < 80u; ++i) keep.push_back(i * 6u);  // e0 = 432 = 18 * 24
            for (uint32_t b = 0u; b < 5u; ++b) {
                for (uint32_t i = 0u; i < 24u; ++i) reps.push_back(0x00010000u + b * 512u + i * 19u);
            }
            for (uint32_t b = 0u; b < 5u; ++b) {
                for (uint32_t i = 0u; i < 24u; ++i) reps.push_back(0x12340000u + b * 512u + i * 19u + 1u);
            }
            for (uint32_t i = 0u; i < 24u; ++i) reps.push_back(0x77770000u + i * 19u + 2u);
            for (uint32_t b = 0u; b < 7u; ++b) {
                for (uint32_t i = 0u; i < 24u; ++i) reps.push_back(0xFFFF0000u + b * 512u + i * 19u + 3u);
            }
            FountainConfig scfg{};
            scfg.direct_cauchy_max_erasures = 0u;
            scfg.residual_fastpath_max_erasures = 0u;
            scfg.dense_block_min_packets = 16u;
            verify_straddle_case(512u, 19u, keep, reps, scfg,
                                 FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                 {}, {}, false, false, 0x57A70018ull, 0u);
        }

        // 7h. Tight-workspace verification:
        //     (i)  Genuine multi-slab 4T > 1T budget check: decode 4T (dispatch_chunks = 4) inside
        //          exact minimum 1T required_workspace_bytes (forces multi-worker shrink/fit check!)
        //     (ii) Observable Compact -> Full-Stride workspace fallback: K = 2048, S = 13, e0 = 1500,
        //          k_s = 1400, sparse_direct_max_count = 1400 -> c1_mat (8.4 MiB) exceeds 1T scratch
        //          budget -> Compact rewinds cleanly and falls back to 2D-tiled Full-Stride
        //          (explicitly asserted via kDiagRegbFullStride == 2 && kDiagRegbCompact == 0!).
        {
            // (i) Multi-slab 4T > 1T exact min-1T budget test
            const uint32_t K = 512u;
            const size_t S = 2053u;
            std::vector<uint32_t> keep, reps;
            for (uint32_t i = 0u; i < 152u; ++i) keep.push_back(i * 3u);  // e0 = 360
            for (uint32_t b = 0u; b < 4u; ++b) {
                for (uint32_t i = 0u; i < 44u; ++i) reps.push_back(0x12340000u + b * 512u + i * 11u);
            }
            for (uint32_t b = 0u; b < 4u; ++b) {
                for (uint32_t i = 0u; i < 44u; ++i) reps.push_back(0xFFFF0000u + b * 512u + i * 11u + 1u);
            }
            for (uint32_t j = 0u; j < 8u; ++j) reps.push_back(0x40000000u + j * 0x00020000u + j * 3u);

            FountainConfig par_tight{};
            par_tight.direct_cauchy_max_erasures = 0u;
            par_tight.residual_fastpath_max_erasures = 0u;
            par_tight.dense_block_min_packets = 16u;
            par_tight.parallel_min_work_bytes = 0u;
            par_tight.parallel_min_slab_bytes = 64u;
            const size_t ws_1t = FountainDecoder::required_workspace_bytes(K, S, par_tight, 1u);
            const size_t ws_4t = FountainDecoder::required_workspace_bytes(K, S, par_tight, 4u);
            REQUIRE(ws_1t > 0u);
            REQUIRE(ws_4t > ws_1t);

            Mode1Block blk;
            blk.init(K, S, 0x57A80001ull);
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(blk.ptrs.data()) == Status::Ok);
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t e0 = static_cast<uint32_t>(reps.size());
            std::vector<uint32_t> ridx(e0);
            for (uint32_t i = 0u; i < e0; ++i) ridx[i] = reps[i] - T;
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> rep_buf(static_cast<size_t>(e0) * max_w, 0xCCu);
            std::vector<uint8_t*> rptrs(e0);
            for (uint32_t i = 0u; i < e0; ++i) rptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_w;
            Workspace emit_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, 1u));
            REQUIRE(enc.emit_repair_set(ridx.data(), e0, rptrs.data(), emit_ws) == Status::Ok);
            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            std::vector<size_t> plens;
            for (uint32_t m : keep) { pids.push_back(m); pptrs.push_back(blk.ptrs[m]); plens.push_back(S); }
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[i]);
                pids.push_back(pid); pptrs.push_back(rptrs[i]);
                plens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
            }
            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x99u);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
            Workspace dec_ws(ws_1t);
            FountainDecoder dec;
            REQUIRE(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(), K,
                                     out_ptrs.data(), dec_ws, spool.parallel_for_fn(),
                                     par_tight) == Status::Ok);
            REQUIRE(dec.last_stats().sparse_repair_count == 8u);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], S) == 0);
            }

            // (ii) Observable Compact -> Full-Stride workspace fallback via oversized c1_mat:
            //      K = 2048, S = 13, 100 dense + 1400 sparse, sparse_direct_max_count = 1400 ->
            //      c1_mat (8.4 MiB) exceeds 1T scratch -> Compact cleanly declines & falls back!
            std::vector<uint32_t> keep_fb, reps_fb;
            for (uint32_t i = 1500u; i < 2048u; ++i) keep_fb.push_back(i);  // 548 survivors, e0 = 1500
            for (uint32_t i = 0u; i < 100u; ++i) reps_fb.push_back(0xFFFF0000u + i * 19u);
            for (uint32_t j = 0u; j < 1400u; ++j) {
                reps_fb.push_back(0x01000000u + j * 2048u + ((j * 17u) & 2047u));
            }
            FountainConfig fb_cfg{};
            fb_cfg.direct_cauchy_max_erasures = 0u;
            fb_cfg.residual_fastpath_max_erasures = 0u;
            fb_cfg.dense_block_min_packets = 16u;
            fb_cfg.sparse_direct_max_count = 1400u;
            verify_straddle_case(2048u, 13u, keep_fb, reps_fb, fb_cfg,
                                 FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                 {}, {}, false, false, 0x57A80002ull, 1400u);
        }
    }

    std::printf("[PASS] Theorem 1.2: Horizon-Free Swap-Ratio vs Brute-Force Vandermonde/Lagrange (GF8/GF16/GF32 up to 2^32 - 1)\n");
}

#ifdef CHEETAH_RATELESS_VERIFY_MODE2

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

#endif  // CHEETAH_RATELESS_VERIFY_MODE2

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
        test_theorem_1_1_zero_shuffle_lazy_escalation();
        test_theorem_1_2_swap_ratio_vs_lagrange_vandermonde();
#ifdef CHEETAH_RATELESS_VERIFY_MODE2
        test_theorem_2_1_origin_translated_cauchy_and_singular_staircase();
#endif
    }
    REQUIRE(tested_isas >= 1u);

    std::printf("ALL ALGEBRAIC THEOREM TESTS PASSED (%llu assertions across %u ISAs).\n",
                static_cast<unsigned long long>(g_checks.load()),
                static_cast<unsigned>(tested_isas));
    return 0;
}
