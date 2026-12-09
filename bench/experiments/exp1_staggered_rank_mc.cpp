// Experiment 1: Mode 2 Staggered Staircase Rank Monte Carlo
//
// Evaluates 100,000 sliding-window loss+repair trials per configuration across:
//   - W in {256, 1024, 4096}
//   - loss rates in {5%, 15%, 30%}
//   - interleaved staggered multi-burst staircases with E in {16, 64, 128}
//   - parity micro-coset sizes B_p in {1, 4, 8, 16}
//   - Field A: GF(2^16) parity anchors (gamma_m in v_15 ^ V_15)
//   - Field B: GF(2^32) parity anchors (gamma_m in W_24 \ V_16; source IFFTs stay in GF(2^8))
//
// Also tests:
//   - Continuous fine-grained sliding-window staircases (100,000 trials/config)
//   - Diagnostic: naive random-hash gamma_m (quantifying 2048-coset birthday cliff in GF(2^16))
//
// Every trial passes exact Glover/Hall structural-rank verification (generic rank == E)
// so reported stalls measure PURE algebraic rank deficiency, never structural Hall insufficiency.

#include "exp_tower.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace exp1_simd {
void elim_row_gf16_gfni(uint8_t* dst0, uint8_t* dst1,
                        const uint8_t* piv0, const uint8_t* piv1,
                        uint8_t k0, uint8_t k1, uint8_t k2,
                        size_t off, size_t len) noexcept;

void elim_row_gf32_gfni(uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3,
                        const uint8_t* piv0, const uint8_t* piv1, const uint8_t* piv2, const uint8_t* piv3,
                        const uint8_t k[9],
                        size_t off, size_t len) noexcept;
}  // namespace exp1_simd

namespace {

using namespace exp_tower;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline uint32_t next_u32() noexcept { return static_cast<uint32_t>(next() >> 32); }
    inline uint32_t uniform(uint32_t n) noexcept {
        return n ? static_cast<uint32_t>((static_cast<uint64_t>(next_u32()) * n) >> 32) : 0u;
    }
};

// Exact Glover's greedy matching for convex (interval) bipartite graph:
// returns true iff maximum matching size == E (exact generic/structural rank == E).
bool has_full_structural_rank(int E, const int* l, const int* u, int R) noexcept {
    if (R < E) return false;
    std::array<int, 130> head{};
    std::array<int, 260> next_row{};
    head.fill(-1);
    for (int r = 0; r < R; ++r) {
        if (l[r] > u[r] || l[r] >= E || u[r] < 0) continue;
        int lo = std::max(0, l[r]);
        next_row[r] = head[lo];
        head[lo] = r;
    }
    int heap[260];
    int hsz = 0;
    auto push = [&](int val) {
        int i = hsz++;
        heap[i] = val;
        while (i > 0) {
            int p = (i - 1) >> 1;
            if (heap[p] <= heap[i]) break;
            std::swap(heap[p], heap[i]);
            i = p;
        }
    };
    auto pop = [&]() -> int {
        int ret = heap[0];
        heap[0] = heap[--hsz];
        int i = 0;
        while (true) {
            int c1 = 2 * i + 1;
            int c2 = c1 + 1;
            if (c1 >= hsz) break;
            int best = (c2 < hsz && heap[c2] < heap[c1]) ? c2 : c1;
            if (heap[i] <= heap[best]) break;
            std::swap(heap[i], heap[best]);
            i = best;
        }
        return ret;
    };

    for (int col = 0; col < E; ++col) {
        for (int r = head[col]; r != -1; r = next_row[r]) push(u[r]);
        while (hsz > 0 && heap[0] < col) pop();
        if (hsz == 0) return false;
        pop();
    }
    return true;
}

// ============================================================================
// Exact Banded-Range Planar SIMD Rank Checkers (GF(2^16) and GF(2^32))
// ============================================================================

struct RankBasis16 {
    static constexpr int kMaxE = 128;
    alignas(32) uint8_t b0[kMaxE][kMaxE]{};
    alignas(32) uint8_t b1[kMaxE][kMaxE]{};
    uint16_t inv_piv[kMaxE]{};
    uint8_t has_piv[kMaxE]{};
    int piv_hi[kMaxE]{};
    int E = 0;
    size_t P = 0;
    int rank = 0;

    void reset(int e) noexcept {
        E = e;
        P = static_cast<size_t>((e + 31) & ~31);
        rank = 0;
        std::memset(has_piv, 0, static_cast<size_t>(e));
    }

    bool insert_row(uint16_t x_r, const uint16_t* y, int lo, int hi, const GF16Tables& t) noexcept {
        alignas(32) uint8_t r0[kMaxE];
        alignas(32) uint8_t r1[kMaxE];
        std::memset(r0, 0, P);
        std::memset(r1, 0, P);
        for (int j = lo; j <= hi; ++j) {
            const uint16_t diff = static_cast<uint16_t>(x_r ^ y[j]);
            const uint16_t inv_d = t.inv[diff];
            r0[j] = static_cast<uint8_t>(inv_d & 0xFFu);
            r1[j] = static_cast<uint8_t>(inv_d >> 8);
        }
        int cur_hi = hi;
        for (int col = lo; col <= cur_hi; ++col) {
            const uint16_t val = gf16_pack(r0[col], r1[col]);
            if (val == 0) continue;
            if (!has_piv[col]) {
                std::memcpy(b0[col], r0, P);
                std::memcpy(b1[col], r1, P);
                inv_piv[col] = t.inv[val];
                piv_hi[col] = cur_hi;
                has_piv[col] = 1;
                ++rank;
                return true;
            }
            const uint16_t factor = t.mul16_fast(val, inv_piv[col]);
            const uint8_t c0 = gf16_lo(factor);
            const uint8_t c1 = gf16_hi(factor);
            const uint8_t k0 = c0;
            const uint8_t k1 = kGF8.mul_alpha[c1];
            const uint8_t k2 = static_cast<uint8_t>(c0 ^ c1);
            if (piv_hi[col] > cur_hi) cur_hi = piv_hi[col];
            const size_t off = static_cast<size_t>(col) & ~size_t(31);
            const size_t end = static_cast<size_t>((cur_hi + 32) & ~31);
            exp1_simd::elim_row_gf16_gfni(r0, r1, b0[col], b1[col], k0, k1, k2, off, std::min(end, P));
        }
        return false;
    }
};

struct RankBasis32 {
    static constexpr int kMaxE = 128;
    alignas(32) uint8_t b0[kMaxE][kMaxE]{};
    alignas(32) uint8_t b1[kMaxE][kMaxE]{};
    alignas(32) uint8_t b2[kMaxE][kMaxE]{};
    alignas(32) uint8_t b3[kMaxE][kMaxE]{};
    uint32_t inv_piv[kMaxE]{};
    uint8_t has_piv[kMaxE]{};
    int piv_hi[kMaxE]{};
    int E = 0;
    size_t P = 0;
    int rank = 0;

    void reset(int e) noexcept {
        E = e;
        P = static_cast<size_t>((e + 31) & ~31);
        rank = 0;
        std::memset(has_piv, 0, static_cast<size_t>(e));
    }

    static inline void prefold_gf32(uint32_t c, uint8_t k[9]) noexcept {
        const uint16_t c0 = gf32_lo(c);
        const uint16_t c1 = gf32_hi(c);
        const uint16_t K0 = c0;
        const uint16_t K1 = gf16_mul_beta(c1);
        const uint16_t K2 = static_cast<uint16_t>(c0 ^ c1);
        auto fold16 = [](uint16_t w, uint8_t* out) {
            const uint8_t w0 = gf16_lo(w);
            const uint8_t w1 = gf16_hi(w);
            out[0] = w0;
            out[1] = kGF8.mul_alpha[w1];
            out[2] = static_cast<uint8_t>(w0 ^ w1);
        };
        fold16(K0, k + 0);
        fold16(K1, k + 3);
        fold16(K2, k + 6);
    }

    static inline uint32_t inv_w24_diff(uint32_t x_r, uint16_t y_j, const GF16Tables& t) noexcept {
        const uint16_t a0 = static_cast<uint16_t>(gf32_lo(x_r) ^ y_j);
        const uint8_t a2 = static_cast<uint8_t>((x_r >> 16) & 0xFFu);
        if (a2 == 0) return static_cast<uint32_t>(t.inv[a0]);
        const uint16_t a0_xor_a1 = static_cast<uint16_t>(a0 ^ static_cast<uint16_t>(a2));
        const uint16_t beta_a1sq = static_cast<uint16_t>(
            static_cast<uint16_t>(kGF8.mul_alpha[kGF8.sq[a2]]) << 8);
        const uint16_t norm = static_cast<uint16_t>(t.mul16_fast(a0, a0_xor_a1) ^ beta_a1sq);
        const uint16_t inv_n = t.inv[norm];
        const uint16_t r0 = t.mul16_fast(a0_xor_a1, inv_n);
        const uint16_t r1 = gf16_pack(gf8_mul(a2, gf16_lo(inv_n)), gf8_mul(a2, gf16_hi(inv_n)));
        return gf32_pack(r0, r1);
    }

    bool insert_row(uint32_t x_r, const uint16_t* y, int lo, int hi, const GF16Tables& t) noexcept {
        alignas(32) uint8_t r0[kMaxE], r1[kMaxE], r2[kMaxE], r3[kMaxE];
        std::memset(r0, 0, P);
        std::memset(r1, 0, P);
        std::memset(r2, 0, P);
        std::memset(r3, 0, P);
        for (int j = lo; j <= hi; ++j) {
            const uint32_t inv_d = inv_w24_diff(x_r, y[j], t);
            r0[j] = static_cast<uint8_t>(inv_d & 0xFFu);
            r1[j] = static_cast<uint8_t>((inv_d >> 8) & 0xFFu);
            r2[j] = static_cast<uint8_t>((inv_d >> 16) & 0xFFu);
            r3[j] = static_cast<uint8_t>((inv_d >> 24) & 0xFFu);
        }
        int cur_hi = hi;
        for (int col = lo; col <= cur_hi; ++col) {
            const uint32_t val = static_cast<uint32_t>(r0[col]) |
                                 (static_cast<uint32_t>(r1[col]) << 8) |
                                 (static_cast<uint32_t>(r2[col]) << 16) |
                                 (static_cast<uint32_t>(r3[col]) << 24);
            if (val == 0) continue;
            if (!has_piv[col]) {
                std::memcpy(b0[col], r0, P);
                std::memcpy(b1[col], r1, P);
                std::memcpy(b2[col], r2, P);
                std::memcpy(b3[col], r3, P);
                inv_piv[col] = t.inv32_fast(val);
                piv_hi[col] = cur_hi;
                has_piv[col] = 1;
                ++rank;
                return true;
            }
            const uint32_t factor = gf32_mul(val, inv_piv[col]);
            uint8_t k[9];
            prefold_gf32(factor, k);
            if (piv_hi[col] > cur_hi) cur_hi = piv_hi[col];
            const size_t off = static_cast<size_t>(col) & ~size_t(31);
            const size_t end = static_cast<size_t>((cur_hi + 32) & ~31);
            exp1_simd::elim_row_gf32_gfni(r0, r1, r2, r3,
                                          b0[col], b1[col], b2[col], b3[col],
                                          k, off, std::min(end, P));
        }
        return false;
    }
};

// ============================================================================
// Exact Algebraic & Payload Correctness Gate
// ============================================================================

void run_correctness_gate() {
    verify_tower_invariants();
    const auto& t = tables();

    XorShift64 rng(0x123456789ABCDEF0ULL);
    for (int i = 0; i < 4096; ++i) {
        uint32_t x = t.omega24(0x10000u + (rng.next_u32() % 0xFF0000u));
        uint16_t y = t.omega16(rng.next_u32() & 0x7FFFu);
        uint32_t fast = RankBasis32::inv_w24_diff(x, y, t);
        uint32_t exact = gf32_inv(x ^ static_cast<uint32_t>(y));
        EXP_CHECK(fast == exact);
        EXP_CHECK(gf32_mul(x ^ static_cast<uint32_t>(y), fast) == 1u);
    }

    // Astra-6.2's exact 3x3 rank-2 singular staircase counterexample (#16)
    {
        uint16_t y[3] = {t.omega16(0), t.omega16(1), t.omega16(2)};
        EXP_CHECK(y[0] == 0x00 && y[1] == 0x01 && y[2] == 0xBC);
        uint32_t x[4] = {t.omega24(128), t.omega24(132), t.omega24(160), t.omega24(185)};
        EXP_CHECK(x[0] == 0x84 && x[1] == 0xD8 && x[2] == 0xDE);
        int l[4] = {0, 0, 1, 1};
        int u[4] = {1, 2, 2, 2};
        EXP_CHECK(has_full_structural_rank(3, l, u, 3));

        RankBasis16 b16;
        b16.reset(3);
        for (int r = 0; r < 3; ++r) b16.insert_row(static_cast<uint16_t>(x[r]), y, l[r], u[r], t);
        EXP_CHECK(b16.rank == 2);
        b16.insert_row(static_cast<uint16_t>(x[3]), y, l[3], u[3], t);
        EXP_CHECK(b16.rank == 3);

        RankBasis32 b32;
        b32.reset(3);
        for (int r = 0; r < 3; ++r) b32.insert_row(x[r], y, l[r], u[r], t);
        EXP_CHECK(b32.rank == 2);
        b32.insert_row(x[3], y, l[3], u[3], t);
        EXP_CHECK(b32.rank == 3);
    }

    // Theorem 2.1 Mode 2 Origin-Translated GF(2^8) IFFT -> GF(2^32) parity identity
    // (including BOTH g >= p and g < p sub-coset denominator split per #16/#17) + memcmp decode!
    for (int g : {3, 4}) {  // g=3 (G=8 < B_p=16!) and g=4 (G=16 == B_p=16)
        const int G = 1 << g;
        constexpr int S = 64;
        constexpr int L = S / 4;
        std::vector<std::array<uint8_t, S>> src(static_cast<size_t>(G));
        for (int i = 0; i < G; ++i)
            for (int b = 0; b < S; ++b)
                src[static_cast<size_t>(i)][static_cast<size_t>(b)] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);

        auto d_tilde = src;
        for (int st = 0; st < g; ++st) {
            const int half = 1 << st;
            for (int base = 0; base < G; base += 2 * half) {
                const uint8_t w = static_cast<uint8_t>(
                    t.eval_s_j_omega(static_cast<uint32_t>(st), static_cast<uint32_t>(base)));
                for (int i = 0; i < half; ++i) {
                    for (int b = 0; b < S; ++b) {
                        const uint8_t x = d_tilde[static_cast<size_t>(base + i)][static_cast<size_t>(b)];
                        const uint8_t y = d_tilde[static_cast<size_t>(base + half + i)][static_cast<size_t>(b)];
                        const uint8_t ny = static_cast<uint8_t>(x ^ y);
                        const uint8_t nx = static_cast<uint8_t>(x ^ gf8_mul(w, ny));
                        d_tilde[static_cast<size_t>(base + i)][static_cast<size_t>(b)] = nx;
                        d_tilde[static_cast<size_t>(base + half + i)][static_cast<size_t>(b)] = ny;
                    }
                }
            }
        }

        const uint32_t d_shift = t.omega24(256);
        const uint32_t gamma_m = t.omega24(0x800000u + 48);
        const uint32_t h = gamma_m ^ d_shift;
        for (int u = 0; u < 16; ++u) {
            const uint32_t x_r = gamma_m ^ t.omega24(static_cast<uint32_t>(u));
            const uint32_t Z = h ^ t.omega24(static_cast<uint32_t>(u));
            // For g < p, s_g(h ^ omega_u) varies per sub-coset k = u >> g!
            const uint32_t inv_sg_Z = t.inv32_fast(t.eval_s_j(static_cast<uint32_t>(g), Z));

            uint32_t direct[L]{};
            for (int i = 0; i < G; ++i) {
                const uint32_t y_i = d_shift ^ t.omega24(static_cast<uint32_t>(i));
                const uint32_t inv_d = t.inv32_fast(x_r ^ y_i);
                for (int lane = 0; lane < L; ++lane) {
                    const uint32_t sym = static_cast<uint32_t>(src[static_cast<size_t>(i)][static_cast<size_t>(lane)]) |
                                         (static_cast<uint32_t>(src[static_cast<size_t>(i)][static_cast<size_t>(L + lane)]) << 8) |
                                         (static_cast<uint32_t>(src[static_cast<size_t>(i)][static_cast<size_t>(2 * L + lane)]) << 16) |
                                         (static_cast<uint32_t>(src[static_cast<size_t>(i)][static_cast<size_t>(3 * L + lane)]) << 24);
                    direct[lane] ^= gf32_mul(sym, inv_d);
                }
            }

            uint32_t s_vals[4];
            for (int j = 0; j < g; ++j) s_vals[j] = t.eval_s_j(static_cast<uint32_t>(j), Z);
            uint32_t fast[L]{};
            for (int k = 0; k < G; ++k) {
                uint32_t Xk = 1;
                for (int j = 0; j < g; ++j) {
                    if ((k >> j) & 1) Xk = gf32_mul(Xk, s_vals[j]);
                }
                const uint32_t wt = gf32_mul(Xk, inv_sg_Z);
                for (int lane = 0; lane < L; ++lane) {
                    const uint32_t coeff = static_cast<uint32_t>(d_tilde[static_cast<size_t>(k)][static_cast<size_t>(lane)]) |
                                           (static_cast<uint32_t>(d_tilde[static_cast<size_t>(k)][static_cast<size_t>(L + lane)]) << 8) |
                                           (static_cast<uint32_t>(d_tilde[static_cast<size_t>(k)][static_cast<size_t>(2 * L + lane)]) << 16) |
                                           (static_cast<uint32_t>(d_tilde[static_cast<size_t>(k)][static_cast<size_t>(3 * L + lane)]) << 24);
                    fast[lane] ^= gf32_mul(coeff, wt);
                }
            }
            EXP_CHECK(std::memcmp(direct, fast, sizeof(direct)) == 0);
        }

        if (g == 4) {
            // 4x4 payload decode + memcmp check
            const int erased[4] = {1, 5, 10, 14};
            uint32_t M[4][4]{}, rhs[4][L]{};
            for (int r = 0; r < 4; ++r) {
                const uint32_t xr = gamma_m ^ t.omega24(static_cast<uint32_t>(r));
                for (int e = 0; e < 4; ++e) {
                    M[r][e] = t.inv32_fast(xr ^ (d_shift ^ t.omega24(static_cast<uint32_t>(erased[e]))));
                    for (int lane = 0; lane < L; ++lane) {
                        const uint32_t sym =
                            static_cast<uint32_t>(src[static_cast<size_t>(erased[e])][static_cast<size_t>(lane)]) |
                            (static_cast<uint32_t>(src[static_cast<size_t>(erased[e])][static_cast<size_t>(L + lane)]) << 8) |
                            (static_cast<uint32_t>(src[static_cast<size_t>(erased[e])][static_cast<size_t>(2 * L + lane)]) << 16) |
                            (static_cast<uint32_t>(src[static_cast<size_t>(erased[e])][static_cast<size_t>(3 * L + lane)]) << 24);
                        rhs[r][lane] ^= gf32_mul(sym, M[r][e]);
                    }
                }
            }
            for (int col = 0; col < 4; ++col) {
                int piv = col;
                while (piv < 4 && M[piv][col] == 0) ++piv;
                EXP_CHECK(piv < 4);
                if (piv != col) {
                    for (int c = 0; c < 4; ++c) std::swap(M[piv][c], M[col][c]);
                    for (int lane = 0; lane < L; ++lane) std::swap(rhs[piv][lane], rhs[col][lane]);
                }
                const uint32_t inv_p = t.inv32_fast(M[col][col]);
                for (int c = col; c < 4; ++c) M[col][c] = gf32_mul(M[col][c], inv_p);
                for (int lane = 0; lane < L; ++lane) rhs[col][lane] = gf32_mul(rhs[col][lane], inv_p);
                for (int r = 0; r < 4; ++r) {
                    if (r == col || M[r][col] == 0) continue;
                    const uint32_t f = M[r][col];
                    for (int c = col; c < 4; ++c) M[r][c] ^= gf32_mul(f, M[col][c]);
                    for (int lane = 0; lane < L; ++lane) rhs[r][lane] ^= gf32_mul(f, rhs[col][lane]);
                }
            }
            uint8_t recovered[S]{};
            for (int e = 0; e < 4; ++e) {
                for (int lane = 0; lane < L; ++lane) {
                    recovered[lane] = static_cast<uint8_t>(rhs[e][lane] & 0xFFu);
                    recovered[L + lane] = static_cast<uint8_t>((rhs[e][lane] >> 8) & 0xFFu);
                    recovered[2 * L + lane] = static_cast<uint8_t>((rhs[e][lane] >> 16) & 0xFFu);
                    recovered[3 * L + lane] = static_cast<uint8_t>((rhs[e][lane] >> 24) & 0xFFu);
                }
                EXP_CHECK(std::memcmp(recovered, src[static_cast<size_t>(erased[e])].data(), S) == 0);
            }
        }
    }

    std::printf("[VERIFY] Tower invariants, Astra 3x3 rank-2 staircase counterexample, "
                "Mode 2 Theorem 2.1 (g=3<p & g=4>=p) GF(2^8)-IFFT->GF(2^32) identity, and memcmp payload decode: PASS\n");
}

// ============================================================================
// Staircase Generators (Multi-Burst & Fine-Grained Continuous)
// ============================================================================

enum class StaircaseShape {
    MultiBurst = 0,          // 4 staggered overlapping bursts spanning ~2.5*W
    FineContinuous = 1,      // Smoothly distributed losses across ~2.5*W with continuous sliding window
};

struct StaircaseTrial {
    int E;
    uint16_t y[128];
    int lo[130];          // 0..E-1 (+0), E (causal-tail +1), E+1 (covering +1)
    int hi[130];
    uint32_t rep_idx[130];
};

void generate_staircase(XorShift64& rng, int W, int p_pct, int E, StaircaseShape shape,
                        const GF16Tables& t, StaircaseTrial& out) {
    out.E = E;
    const uint32_t seq_base = rng.uniform(32768u);
    int erased_seq[128];
    int e_pos = 0;

    if (shape == StaircaseShape::MultiBurst) {
        constexpr int kBursts = 4;
        int burst_e[kBursts];
        int rem = E;
        for (int b = 0; b < kBursts - 1; ++b) {
            int mean = rem / (kBursts - b);
            int jitter = (mean >= 4) ? static_cast<int>(rng.uniform(static_cast<uint32_t>(mean / 2 + 1))) - mean / 4 : 0;
            burst_e[b] = std::max(2, std::min(rem - 2 * (kBursts - 1 - b), mean + jitter));
            rem -= burst_e[b];
        }
        burst_e[kBursts - 1] = rem;

        const int step_w = std::max(32, (W * 55) / 100);
        const int max_bw = std::max(burst_e[0] + 2, (W * 30) / 100);
        for (int b = 0; b < kBursts; ++b) {
            int jitter_w = static_cast<int>(rng.uniform(static_cast<uint32_t>(std::max(1, W / 10))));
            int b_start = b * step_w + jitter_w;
            int desired_bw = std::min(max_bw, std::max(burst_e[b], (burst_e[b] * 100) / std::max(p_pct, 5)));
            if (desired_bw < burst_e[b]) desired_bw = burst_e[b];
            if (e_pos > 0 && b_start <= erased_seq[e_pos - 1]) b_start = erased_seq[e_pos - 1] + 1;
            if (desired_bw == burst_e[b]) {
                for (int i = 0; i < burst_e[b]; ++i) erased_seq[e_pos++] = b_start + i;
            } else {
                int picked = 0;
                for (int i = 0; i < desired_bw && picked < burst_e[b]; ++i) {
                    if (static_cast<int>(rng.uniform(static_cast<uint32_t>(desired_bw - i))) < (burst_e[b] - picked)) {
                        erased_seq[e_pos++] = b_start + i;
                        ++picked;
                    }
                }
            }
        }
    } else {
        // Fine-grained continuous losses spread smoothly across ~2.4*W
        const int span = std::max(E * 2, (W * 24) / 10);
        int picked = 0;
        for (int i = 0; i < span && picked < E; ++i) {
            if (static_cast<int>(rng.uniform(static_cast<uint32_t>(span - i))) < (E - picked)) {
                erased_seq[e_pos++] = i;
                ++picked;
            }
        }
    }
    EXP_CHECK(e_pos == E);

    for (int j = 0; j < E; ++j) {
        out.y[j] = t.omega16((seq_base + static_cast<uint32_t>(erased_seq[j])) & 0x7FFFu);
    }

    int t_rep[130];
    const int base_stride = std::max(1, 100 / p_pct);
    const uint32_t rep_start_ord = rng.uniform(16384u);

    auto build_rep_ordinals = [&]() {
        // Simulate stream repair emission with realistic repair packet drops at rate p_pct
        uint32_t ord = rep_start_ord;
        for (int r = 0; r <= E + 1; ++r) {
            out.rep_idx[r] = ord;
            uint32_t step = 1u;
            // Geometric skip for dropped repairs (probability p_pct / 100)
            while (rng.uniform(100u) < static_cast<uint32_t>(p_pct) && step < 8u) ++step;
            ord += step;
        }
    };

    for (int attempt = 0; attempt < 8; ++attempt) {
        int prev_t = erased_seq[0];
        for (int r = 0; r < E; ++r) {
            int earliest = erased_seq[r];
            int latest = erased_seq[r] + W - 1;
            int target_lag = (W * (35 + static_cast<int>(rng.uniform(55)))) / 100;
            int cand = earliest + target_lag;
            int mono_min = std::max(earliest, prev_t + static_cast<int>(rng.uniform(static_cast<uint32_t>(base_stride + 1))));
            if (mono_min <= latest) {
                cand = std::max(cand, mono_min);
                if (cand > latest) cand = latest - static_cast<int>(rng.uniform(static_cast<uint32_t>(std::max(1, (latest - mono_min) / 2 + 1))));
            } else {
                cand = std::min(latest, std::max(earliest, prev_t));
            }
            t_rep[r] = std::clamp(cand, earliest, latest);
            prev_t = t_rep[r];
        }
        std::sort(t_rep, t_rep + E);

        // Slot E: causal next repair emitted right after tail of staircase
        t_rep[E] = std::min(erased_seq[E - 1] + W - 1, t_rep[E - 1] + base_stride);
        // Slot E+1: covering +1 repair (emitted inside window of first failed column if stall occurs)
        t_rep[E + 1] = t_rep[E];

        bool all_valid = true;
        for (int r = 0; r <= E; ++r) {
            int win_lo = t_rep[r] - W + 1;
            int win_hi = t_rep[r];
            int lo_idx = static_cast<int>(std::lower_bound(erased_seq, erased_seq + E, win_lo) - erased_seq);
            int hi_idx = static_cast<int>(std::upper_bound(erased_seq, erased_seq + E, win_hi) - erased_seq) - 1;
            if (lo_idx > hi_idx) {
                all_valid = false;
                break;
            }
            out.lo[r] = lo_idx;
            out.hi[r] = hi_idx;
        }
        if (all_valid && has_full_structural_rank(E, out.lo, out.hi, E)) {
            build_rep_ordinals();
            return;
        }
    }
    for (int r = 0; r < E; ++r) {
        int tr = erased_seq[r] + (W * 60) / 100;
        int win_lo = tr - W + 1;
        out.lo[r] = static_cast<int>(std::lower_bound(erased_seq, erased_seq + E, win_lo) - erased_seq);
        out.hi[r] = static_cast<int>(std::upper_bound(erased_seq, erased_seq + E, tr) - erased_seq) - 1;
    }
    out.lo[E] = out.lo[E - 1];
    out.hi[E] = out.hi[E - 1];
    build_rep_ordinals();
    EXP_CHECK(has_full_structural_rank(E, out.lo, out.hi, E));
}

enum class AnchorPolicy {
    KeyedBijection = 0,
    RandomHash = 1,
};

struct TrialResult {
    uint64_t stalls_gf16_p0 = 0;
    uint64_t stalls_gf16_p1_causal = 0;
    uint64_t stalls_gf16_p1_cover = 0;
    uint64_t stalls_gf32_p0 = 0;
    uint64_t stalls_gf32_p1_causal = 0;
    uint64_t stalls_gf32_p1_cover = 0;
    uint64_t irreducible_count = 0;
};

TrialResult run_mc_config(int W, int p_pct, int E, int B_p, uint64_t num_trials,
                          StaircaseShape shape, AnchorPolicy policy,
                          int num_threads, uint64_t base_seed) {
    const auto& t = tables();
    const int p_bits = std::countr_zero(static_cast<unsigned>(B_p));
    const uint32_t coset_mask16 = (32768u >> p_bits) - 1u;
    const uint32_t mask23 = (8388608u >> p_bits) - 1u;
    const uint32_t num_cosets32 = (16777216u - 65536u) >> p_bits;

    std::vector<TrialResult> per_thread(static_cast<size_t>(num_threads));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(num_threads));

    for (int tid = 0; tid < num_threads; ++tid) {
        const uint64_t t_start = (num_trials * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(num_threads);
        const uint64_t t_end = (num_trials * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(num_threads);
        threads.emplace_back([&, tid, t_start, t_end]() {
            XorShift64 rng(base_seed ^ (static_cast<uint64_t>(tid + 1) * 0xBF58476D1CE4E5B9ULL));
            RankBasis16 b16;
            RankBasis32 b32;
            StaircaseTrial st;
            TrialResult res{};

            uint32_t hash_coset16[1024];
            uint32_t hash_coset32[1024];

            for (uint64_t tr = t_start; tr < t_end; ++tr) {
                generate_staircase(rng, W, p_pct, E, shape, t, st);

                bool is_full_cauchy = true;
                for (int r = 0; r < E; ++r) {
                    if (st.lo[r] > 0 || st.hi[r] < E - 1) {
                        is_full_cauchy = false;
                        break;
                    }
                }
                if (!is_full_cauchy) ++res.irreducible_count;

                const uint32_t odd16 = (rng.next_u32() | 1u);
                const uint32_t off16 = rng.next_u32();
                const uint32_t stride32 = (rng.next_u32() | 1u);
                const uint32_t off32 = rng.next_u32();

                const uint32_t base_batch = st.rep_idx[0] >> p_bits;
                const uint32_t max_batches = ((st.rep_idx[E + 1] >> p_bits) - base_batch) + 1u;
                if (policy == AnchorPolicy::RandomHash) {
                    for (uint32_t m = 0; m < max_batches && m < 1024u; ++m) {
                        hash_coset16[m] = rng.next_u32() & coset_mask16;
                        hash_coset32[m] = rng.uniform(num_cosets32);
                    }
                }

                auto get_x16 = [&](uint32_t r_ord) -> uint16_t {
                    const uint32_t batch = r_ord >> p_bits;
                    const uint32_t sub = r_ord & static_cast<uint32_t>(B_p - 1);
                    const uint32_t c_id = (policy == AnchorPolicy::KeyedBijection)
                                              ? ((odd16 * batch + off16) & coset_mask16)
                                              : hash_coset16[(batch - base_batch) & 1023u];
                    return t.omega16(0x8000u | (c_id << p_bits) | sub);
                };

                auto get_x32 = [&](uint32_t r_ord) -> uint32_t {
                    const uint32_t batch = r_ord >> p_bits;
                    const uint32_t sub = r_ord & static_cast<uint32_t>(B_p - 1);
                    if (policy == AnchorPolicy::KeyedBijection) {
                        const uint32_t c_id = (stride32 * batch + off32) & mask23;
                        return t.omega24(0x800000u | (c_id << p_bits) | sub);
                    }
                    const uint32_t c_id = hash_coset32[(batch - base_batch) & 1023u];
                    return t.omega24(0x10000u + ((c_id << p_bits) | sub));
                };

                // --- Field A: GF(2^16) ---
                b16.reset(E);
                for (int r = 0; r < E; ++r) {
                    b16.insert_row(get_x16(st.rep_idx[r]), st.y, st.lo[r], st.hi[r], t);
                }
                if (b16.rank < E) {
                    ++res.stalls_gf16_p0;
                    if (b16.rank < E - 1) {
                        ++res.stalls_gf16_p1_causal;
                        ++res.stalls_gf16_p1_cover;
                    } else {
                        // Find the exact missing pivot column (active stalled sub-block)
                        int miss_col = E - 1;
                        for (int c = 0; c < E; ++c) {
                            if (!b16.has_piv[c]) { miss_col = c; break; }
                        }
                        // Find a repair window in the staircase covering miss_col
                        int cov_r = E - 1;
                        for (int r = 0; r < E; ++r) {
                            if (st.lo[r] <= miss_col && miss_col <= st.hi[r]) { cov_r = r; break; }
                        }
                        RankBasis16 b16_cov = b16;
                        b16.insert_row(get_x16(st.rep_idx[E]), st.y, st.lo[E], st.hi[E], t);
                        if (b16.rank < E) ++res.stalls_gf16_p1_causal;
                        b16_cov.insert_row(get_x16(st.rep_idx[E]), st.y,
                                           st.lo[cov_r], st.hi[cov_r], t);
                        if (b16_cov.rank < E) ++res.stalls_gf16_p1_cover;
                    }
                }

                // --- Field B: GF(2^32) ---
                b32.reset(E);
                for (int r = 0; r < E; ++r) {
                    b32.insert_row(get_x32(st.rep_idx[r]), st.y, st.lo[r], st.hi[r], t);
                }
                if (b32.rank < E) {
                    ++res.stalls_gf32_p0;
                    if (b32.rank < E - 1) {
                        ++res.stalls_gf32_p1_causal;
                        ++res.stalls_gf32_p1_cover;
                    } else {
                        int miss_col = E - 1;
                        for (int c = 0; c < E; ++c) {
                            if (!b32.has_piv[c]) { miss_col = c; break; }
                        }
                        int cov_r = E - 1;
                        for (int r = 0; r < E; ++r) {
                            if (st.lo[r] <= miss_col && miss_col <= st.hi[r]) { cov_r = r; break; }
                        }
                        RankBasis32 b32_cov = b32;
                        b32.insert_row(get_x32(st.rep_idx[E]), st.y, st.lo[E], st.hi[E], t);
                        if (b32.rank < E) ++res.stalls_gf32_p1_causal;
                        b32_cov.insert_row(get_x32(st.rep_idx[E]), st.y,
                                           st.lo[cov_r], st.hi[cov_r], t);
                        if (b32_cov.rank < E) ++res.stalls_gf32_p1_cover;
                    }
                }
            }
            per_thread[static_cast<size_t>(tid)] = res;
        });
    }
    for (auto& th : threads) th.join();

    TrialResult total{};
    for (const auto& r : per_thread) {
        total.stalls_gf16_p0 += r.stalls_gf16_p0;
        total.stalls_gf16_p1_causal += r.stalls_gf16_p1_causal;
        total.stalls_gf16_p1_cover += r.stalls_gf16_p1_cover;
        total.stalls_gf32_p0 += r.stalls_gf32_p0;
        total.stalls_gf32_p1_causal += r.stalls_gf32_p1_causal;
        total.stalls_gf32_p1_cover += r.stalls_gf32_p1_cover;
        total.irreducible_count += r.irreducible_count;
    }
    return total;
}

}  // namespace

int main(int argc, char** argv) {
    uint64_t num_trials = 100000;
    if (argc >= 2) {
        num_trials = static_cast<uint64_t>(std::strtoull(argv[1], nullptr, 10));
    }

    run_correctness_gate();

    auto ccds = discover_physical_ccds();
    int num_phys = 0;
    for (const auto& c : ccds) num_phys += static_cast<int>(c.size());
    if (num_phys <= 0) num_phys = static_cast<int>(std::thread::hardware_concurrency());
    int num_threads = std::min(num_phys, 64);

    std::printf("Running Experiment 1 (Mode 2 Staggered Staircase Rank MC): %llu trials/config on %d threads\n\n",
                static_cast<unsigned long long>(num_trials), num_threads);

    const double t0 = now_sec();
    const int Ws[] = {256, 1024, 4096};
    const int Ls[] = {5, 15, 30};
    const int Es[] = {16, 64, 128};
    const int Bps[] = {1, 4, 8, 16};

    std::printf("=== PART 1A: STAGGERED MULTI-BURST STAIRCASES — KEYED BIJECTION (%llu trials/row) ===\n",
                static_cast<unsigned long long>(num_trials));
    std::printf("| %4s | %4s | %3s | %3s | %10s | %10s | %10s | %10s | %10s |\n",
                "W", "Loss", "E", "B_p", "GF16 +0", "GF16 +1csl", "GF16 +1cov", "GF32 +0", "GF32 +1cov");
    std::printf("|------|------|-----|-----|------------|------------|------------|------------|------------|\n");

    uint64_t agg_gf16_p0[17]{}, agg_gf16_p1c[17]{}, agg_gf16_p1v[17]{};
    uint64_t agg_gf32_p0[17]{}, agg_gf32_p1c[17]{}, agg_gf32_p1v[17]{}, agg_trials[17]{};
    double max_gf16_bp16_p0 = 0.0;
    double max_gf32_bp16_p0 = 0.0;

    uint64_t seed_ctr = 0xA1B2C3D4E5F60718ULL;
    for (int W : Ws) {
        for (int p_pct : Ls) {
            for (int E : Es) {
                for (int Bp : Bps) {
                    auto r = run_mc_config(W, p_pct, E, Bp, num_trials,
                                           StaircaseShape::MultiBurst, AnchorPolicy::KeyedBijection,
                                           num_threads, seed_ctr++);
                    const double nt = static_cast<double>(num_trials);
                    const double gf16_0 = static_cast<double>(r.stalls_gf16_p0) / nt;
                    const double gf16_1c = static_cast<double>(r.stalls_gf16_p1_causal) / nt;
                    const double gf16_1v = static_cast<double>(r.stalls_gf16_p1_cover) / nt;
                    const double gf32_0 = static_cast<double>(r.stalls_gf32_p0) / nt;
                    const double gf32_1v = static_cast<double>(r.stalls_gf32_p1_cover) / nt;

                    agg_gf16_p0[Bp] += r.stalls_gf16_p0;
                    agg_gf16_p1c[Bp] += r.stalls_gf16_p1_causal;
                    agg_gf16_p1v[Bp] += r.stalls_gf16_p1_cover;
                    agg_gf32_p0[Bp] += r.stalls_gf32_p0;
                    agg_gf32_p1c[Bp] += r.stalls_gf32_p1_causal;
                    agg_gf32_p1v[Bp] += r.stalls_gf32_p1_cover;
                    agg_trials[Bp] += num_trials;

                    if (Bp == 16) {
                        max_gf16_bp16_p0 = std::max(max_gf16_bp16_p0, gf16_0);
                        max_gf32_bp16_p0 = std::max(max_gf32_bp16_p0, gf32_0);
                    }

                    std::printf("| %4d | %3d%% | %3d | %3d | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e |\n",
                                W, p_pct, E, Bp, gf16_0, gf16_1c, gf16_1v, gf32_0, gf32_1v);
                }
            }
        }
    }

    std::printf("\n=== AGGREGATE PART 1A BY B_p (KEYED BIJECTION, %llu TOTAL TRIALS PER B_p) ===\n",
                static_cast<unsigned long long>(agg_trials[16]));
    std::printf("| %3s | %16s | %16s | %16s | %16s | %16s |\n",
                "B_p", "GF16 +0 (cnt)", "GF16 +1csl (cnt)", "GF16 +1cov (cnt)",
                "GF32 +0 (cnt)", "GF32 +1cov (cnt)");
    std::printf("|-----|------------------|------------------|------------------|------------------|------------------|\n");
    for (int Bp : Bps) {
        const double nt = static_cast<double>(agg_trials[Bp]);
        std::printf("| %3d | %.3e (%5llu) | %.3e (%5llu) | %.3e (%5llu) | %.3e (%5llu) | %.3e (%5llu) |\n",
                    Bp,
                    static_cast<double>(agg_gf16_p0[Bp]) / nt, static_cast<unsigned long long>(agg_gf16_p0[Bp]),
                    static_cast<double>(agg_gf16_p1c[Bp]) / nt, static_cast<unsigned long long>(agg_gf16_p1c[Bp]),
                    static_cast<double>(agg_gf16_p1v[Bp]) / nt, static_cast<unsigned long long>(agg_gf16_p1v[Bp]),
                    static_cast<double>(agg_gf32_p0[Bp]) / nt, static_cast<unsigned long long>(agg_gf32_p0[Bp]),
                    static_cast<double>(agg_gf32_p1v[Bp]) / nt, static_cast<unsigned long long>(agg_gf32_p1v[Bp]));
    }

    std::printf("\n=== PART 1B: FINE-GRAINED CONTINUOUS SLIDING-WINDOW STAIRCASE — KEYED BIJECTION (%llu trials/row) ===\n",
                static_cast<unsigned long long>(num_trials));
    std::printf("| %4s | %4s | %3s | %3s | %10s | %10s | %10s | %10s |\n",
                "W", "Loss", "E", "B_p", "GF16 +0", "GF16 +1csl", "GF16 +1cov", "GF32 +0");
    std::printf("|------|------|-----|-----|------------|------------|------------|------------|\n");
    for (int W : Ws) {
        for (int E : Es) {
            for (int Bp : {1, 16}) {
                auto r = run_mc_config(W, 15, E, Bp, num_trials,
                                       StaircaseShape::FineContinuous, AnchorPolicy::KeyedBijection,
                                       num_threads, seed_ctr++);
                const double nt = static_cast<double>(num_trials);
                if (Bp == 16) {
                    max_gf16_bp16_p0 = std::max(max_gf16_bp16_p0, static_cast<double>(r.stalls_gf16_p0) / nt);
                    max_gf32_bp16_p0 = std::max(max_gf32_bp16_p0, static_cast<double>(r.stalls_gf32_p0) / nt);
                }
                std::printf("| %4d |  15%% | %3d | %3d | %10.3e | %10.3e | %10.3e | %10.3e |\n",
                            W, E, Bp,
                            static_cast<double>(r.stalls_gf16_p0) / nt,
                            static_cast<double>(r.stalls_gf16_p1_causal) / nt,
                            static_cast<double>(r.stalls_gf16_p1_cover) / nt,
                            static_cast<double>(r.stalls_gf32_p0) / nt);
            }
        }
    }

    std::printf("\n=== PART 2 (DIAGNOSTIC): NAIVE RANDOM-HASH ANCHORS (W=1024, Loss=15%%, %llu trials/row) ===\n",
                static_cast<unsigned long long>(num_trials));
    std::printf("| %4s | %4s | %3s | %3s | %10s | %10s | %10s | %10s |\n",
                "W", "Loss", "E", "B_p", "GF16 +0", "GF16 +1csl", "GF32 +0", "GF32 +1csl");
    std::printf("|------|------|-----|-----|------------|------------|------------|------------|\n");
    for (int E : Es) {
        for (int Bp : Bps) {
            auto r = run_mc_config(1024, 15, E, Bp, num_trials,
                                   StaircaseShape::MultiBurst, AnchorPolicy::RandomHash,
                                   num_threads, seed_ctr++);
            const double nt = static_cast<double>(num_trials);
            std::printf("| %4d |  15%% | %3d | %3d | %10.3e | %10.3e | %10.3e | %10.3e |\n",
                        1024, E, Bp,
                        static_cast<double>(r.stalls_gf16_p0) / nt,
                        static_cast<double>(r.stalls_gf16_p1_causal) / nt,
                        static_cast<double>(r.stalls_gf32_p0) / nt,
                        static_cast<double>(r.stalls_gf32_p1_causal) / nt);
        }
    }

    const double elapsed = now_sec() - t0;
    std::printf("\nElapsed: %.2f s\n", elapsed);
    std::printf("DECISION GATE SUMMARY (Keyed Bijection, B_p=16):\n");
    std::printf("  Worst-case GF(2^16) +0 stall rate = %.4e (gate > 1.0e-3 = 0.1%%)\n", max_gf16_bp16_p0);
    std::printf("  Worst-case GF(2^32) +0 stall rate = %.4e (gate < 1.0e-5)\n", max_gf32_bp16_p0);
    std::printf("  Aggregate  GF(2^16) +0 stall rate = %.4e (%llu / %llu)\n",
                static_cast<double>(agg_gf16_p0[16]) / static_cast<double>(agg_trials[16]),
                static_cast<unsigned long long>(agg_gf16_p0[16]),
                static_cast<unsigned long long>(agg_trials[16]));
    std::printf("  Aggregate  GF(2^32) +0 stall rate = %.4e (%llu / %llu)\n",
                static_cast<double>(agg_gf32_p0[16]) / static_cast<double>(agg_trials[16]),
                static_cast<unsigned long long>(agg_gf32_p0[16]),
                static_cast<unsigned long long>(agg_trials[16]));
    return 0;
}
