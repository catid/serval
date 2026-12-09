#pragma once

// Self-contained exact Artin-Schreier finite-field tower matching catid/cheetah:
//   GF(2^8)  = F_2[x] / (x^8 + x^4 + x^3 + x + 1) (0x11B)
//              Cantor basis cb8 = {0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84}
//   GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20)
//   GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000)
//   W_24     = span(cb8, u*cb8, v*cb8) subset GF(2^32)
//   s_0(x)=x, s_{j+1}(x) = s_j(x)^2 ^ s_j(x), rho_j = kappa_j = s'_j(x) = 1 (j=0..23)

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#define EXP_CHECK(cond)                                                              \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "EXP_CHECK FAILED at %s:%d: %s\n", __FILE__,        \
                         __LINE__, #cond);                                           \
            std::abort();                                                            \
        }                                                                            \
    } while (0)

namespace exp_tower {

// ============================================================================
// GF(2^8) (0x11B)
// ============================================================================

inline constexpr uint16_t kGF8Poly = 0x11B;
inline constexpr uint8_t kGF8Gen = 0x03;
inline constexpr uint8_t kTowerAlpha = 0x20;
inline constexpr uint16_t kTowerBeta = 0x2000;  // alpha * u

inline constexpr std::array<uint8_t, 8> kCb8 = {
    0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84
};

constexpr uint8_t gf8_mul_slow(uint8_t a, uint8_t b) noexcept {
    uint8_t acc = 0;
    uint8_t cur = a;
    for (int i = 0; i < 8; ++i) {
        if ((b >> i) & 1u) acc ^= cur;
        const bool hi = (cur & 0x80u) != 0;
        cur = static_cast<uint8_t>(cur << 1);
        if (hi) cur ^= 0x1Bu;
    }
    return acc;
}

struct GF8Tables {
    uint8_t exp[512]{};
    uint8_t log[256]{};
    uint8_t inv[256]{};
    uint8_t sq[256]{};
    uint8_t mul_alpha[256]{};
};

constexpr GF8Tables make_gf8_tables() noexcept {
    GF8Tables t{};
    uint8_t cur = 1;
    for (int i = 0; i < 255; ++i) {
        t.exp[i] = cur;
        t.exp[i + 255] = cur;
        t.log[cur] = static_cast<uint8_t>(i);
        cur = gf8_mul_slow(cur, kGF8Gen);
    }
    t.exp[510] = t.exp[0];
    t.exp[511] = t.exp[1];
    t.log[0] = 0;
    t.inv[0] = 0;
    for (int a = 1; a < 256; ++a) {
        t.inv[a] = t.exp[255 - t.log[a]];
    }
    for (int a = 0; a < 256; ++a) {
        t.sq[a] = gf8_mul_slow(static_cast<uint8_t>(a), static_cast<uint8_t>(a));
        t.mul_alpha[a] = gf8_mul_slow(static_cast<uint8_t>(a), kTowerAlpha);
    }
    return t;
}

inline constexpr GF8Tables kGF8 = make_gf8_tables();

inline constexpr uint8_t gf8_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    return kGF8.exp[static_cast<uint16_t>(kGF8.log[a]) + static_cast<uint16_t>(kGF8.log[b])];
}

inline constexpr uint8_t gf8_sq(uint8_t a) noexcept { return kGF8.sq[a]; }
inline constexpr uint8_t gf8_inv(uint8_t a) noexcept { return kGF8.inv[a]; }

inline constexpr uint8_t gf8_div(uint8_t a, uint8_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    return kGF8.exp[static_cast<uint16_t>(kGF8.log[a]) + 255u - static_cast<uint16_t>(kGF8.log[b])];
}

// ============================================================================
// GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20)
// a = a0 + a1*u  <->  uint16_t(a0) | (uint16_t(a1) << 8)
// ============================================================================

inline constexpr uint16_t gf16_pack(uint8_t a0, uint8_t a1) noexcept {
    return static_cast<uint16_t>(a0) | (static_cast<uint16_t>(a1) << 8);
}
inline constexpr uint8_t gf16_lo(uint16_t a) noexcept { return static_cast<uint8_t>(a & 0xFFu); }
inline constexpr uint8_t gf16_hi(uint16_t a) noexcept { return static_cast<uint8_t>(a >> 8); }

inline constexpr uint16_t gf16_frobenius(uint16_t a) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    return gf16_pack(static_cast<uint8_t>(a0 ^ a1), a1);
}

inline constexpr uint8_t gf16_norm(uint16_t a) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    return static_cast<uint8_t>(gf8_mul(a0, static_cast<uint8_t>(a0 ^ a1)) ^ kGF8.mul_alpha[kGF8.sq[a1]]);
}

inline constexpr uint16_t gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    const uint8_t b0 = gf16_lo(b);
    const uint8_t b1 = gf16_hi(b);
    const uint8_t p0 = gf8_mul(a0, b0);
    const uint8_t p1 = kGF8.mul_alpha[gf8_mul(a1, b1)];
    const uint8_t p2 = gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

inline constexpr uint16_t gf16_sq(uint16_t a) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    const uint8_t s0 = kGF8.sq[a0];
    const uint8_t s1 = kGF8.sq[a1];
    return gf16_pack(static_cast<uint8_t>(s0 ^ kGF8.mul_alpha[s1]), s1);
}

inline constexpr uint16_t gf16_inv(uint16_t a) noexcept {
    if (a == 0) return 0;
    const uint8_t inv_n = kGF8.inv[gf16_norm(a)];
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    return gf16_pack(gf8_mul(static_cast<uint8_t>(a0 ^ a1), inv_n), gf8_mul(a1, inv_n));
}

inline constexpr uint16_t gf16_div(uint16_t a, uint16_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    return gf16_mul(a, gf16_inv(b));
}

// Multiply GF(2^16) by beta = 0x2000 = alpha * u:
//   (a0 + a1*u) * (alpha*u) = alpha^2 * a1 + alpha * (a0 ^ a1) * u
inline constexpr uint16_t gf16_mul_beta(uint16_t a) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    const uint8_t r0 = kGF8.mul_alpha[kGF8.mul_alpha[a1]];
    const uint8_t r1 = kGF8.mul_alpha[static_cast<uint8_t>(a0 ^ a1)];
    return gf16_pack(r0, r1);
}

// ============================================================================
// GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000)
// a = A0 + A1*v  <->  uint32_t(A0) | (uint32_t(A1) << 16)
// ============================================================================

inline constexpr uint32_t gf32_pack(uint16_t a0, uint16_t a1) noexcept {
    return static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
}
inline constexpr uint16_t gf32_lo(uint32_t a) noexcept { return static_cast<uint16_t>(a & 0xFFFFu); }
inline constexpr uint16_t gf32_hi(uint32_t a) noexcept { return static_cast<uint16_t>(a >> 16); }

inline constexpr uint32_t gf32_frobenius16(uint32_t a) noexcept {
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    return gf32_pack(static_cast<uint16_t>(a0 ^ a1), a1);
}

inline constexpr uint32_t gf32_frobenius8(uint32_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8) & 0xFFu);
    const uint8_t a2 = static_cast<uint8_t>((a >> 16) & 0xFFu);
    const uint8_t a3 = static_cast<uint8_t>((a >> 24) & 0xFFu);
    const uint8_t r0 = static_cast<uint8_t>(a0 ^ a1 ^ kGF8.mul_alpha[a3]);
    const uint8_t r1 = static_cast<uint8_t>(a1 ^ a2);
    const uint8_t r2 = static_cast<uint8_t>(a2 ^ a3);
    const uint8_t r3 = a3;
    return static_cast<uint32_t>(r0) |
           (static_cast<uint32_t>(r1) << 8) |
           (static_cast<uint32_t>(r2) << 16) |
           (static_cast<uint32_t>(r3) << 24);
}

inline constexpr uint32_t gf32_mul(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    const uint16_t b0 = gf32_lo(b);
    const uint16_t b1 = gf32_hi(b);
    const uint16_t p0 = gf16_mul(a0, b0);
    const uint16_t p1 = gf16_mul_beta(gf16_mul(a1, b1));
    const uint16_t p2 = gf16_mul(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

inline constexpr uint32_t gf32_sq(uint32_t a) noexcept {
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    const uint16_t s0 = gf16_sq(a0);
    const uint16_t s1 = gf16_sq(a1);
    return gf32_pack(static_cast<uint16_t>(s0 ^ gf16_mul_beta(s1)), s1);
}

inline constexpr uint32_t gf32_inv(uint32_t a) noexcept {
    if (a == 0) return 0;
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    const uint16_t norm = static_cast<uint16_t>(
        gf16_mul(a0, static_cast<uint16_t>(a0 ^ a1)) ^ gf16_mul_beta(gf16_sq(a1)));
    const uint16_t inv_n = gf16_inv(norm);
    return gf32_pack(gf16_mul(static_cast<uint16_t>(a0 ^ a1), inv_n), gf16_mul(a1, inv_n));
}

inline constexpr uint32_t gf32_div(uint32_t a, uint32_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    return gf32_mul(a, gf32_inv(b));
}

// ============================================================================
// Runtime GF(2^16) Log/Exp/Inv Tables & Fast Omega / Vanishing Polynomials
// ============================================================================

struct GF16Tables {
    std::vector<uint16_t> exp;   // size 131072 (doubled for wrap-free add)
    std::vector<uint16_t> log;   // size 65536
    std::vector<uint16_t> inv;   // size 65536
    uint8_t byte_to_cantor[256]{};
    uint8_t cantor_to_byte[256]{};
    uint32_t basis24[24]{};
    uint32_t s_basis[25][24]{};  // s_j(v_k) for j=0..24, k=0..23

    GF16Tables() : exp(131072, 0), log(65536, 0), inv(65536, 0) {
        // Find a primitive element of GF(2^16)* (order 65535 = 3 * 5 * 17 * 257).
        uint16_t gen = 0;
        constexpr uint32_t factors[4] = {3, 5, 17, 257};
        auto pow16 = [](uint16_t base, uint32_t e) {
            uint16_t r = 1, c = base;
            while (e) {
                if (e & 1u) r = gf16_mul(r, c);
                c = gf16_sq(c);
                e >>= 1;
            }
            return r;
        };
        for (uint32_t cand = 2; cand < 65536; ++cand) {
            bool ok = true;
            for (uint32_t f : factors) {
                if (pow16(static_cast<uint16_t>(cand), 65535u / f) == 1u) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                gen = static_cast<uint16_t>(cand);
                break;
            }
        }
        EXP_CHECK(gen != 0);
        uint16_t cur = 1;
        for (uint32_t i = 0; i < 65535; ++i) {
            exp[i] = cur;
            exp[i + 65535] = cur;
            log[cur] = static_cast<uint16_t>(i);
            cur = gf16_mul(cur, gen);
        }
        exp[131070] = exp[0];
        exp[131071] = exp[1];
        inv[0] = 0;
        for (uint32_t a = 1; a < 65536; ++a) {
            inv[a] = exp[65535u - log[a]];
        }

        // Byte Cantor map: i in [0..255] -> XOR_{j:(i>>j)&1} cb8[j]
        for (uint32_t i = 0; i < 256; ++i) {
            uint8_t v = 0;
            for (int j = 0; j < 8; ++j) {
                if ((i >> j) & 1u) v ^= kCb8[static_cast<size_t>(j)];
            }
            byte_to_cantor[i] = v;
            cantor_to_byte[v] = static_cast<uint8_t>(i);
        }

        // 24-dim basis W_24 = span(cb8, u*cb8, v*cb8)
        for (int j = 0; j < 8; ++j) {
            basis24[j] = static_cast<uint32_t>(kCb8[static_cast<size_t>(j)]);
            basis24[8 + j] = static_cast<uint32_t>(kCb8[static_cast<size_t>(j)]) << 8;
            basis24[16 + j] = static_cast<uint32_t>(kCb8[static_cast<size_t>(j)]) << 16;
        }

        // Precompute s_j(v_k)
        for (int k = 0; k < 24; ++k) {
            uint32_t val = basis24[k];
            s_basis[0][k] = val;
            for (int j = 0; j < 24; ++j) {
                val = gf32_sq(val) ^ val;
                s_basis[j + 1][k] = val;
            }
        }
    }

    inline uint16_t mul16_fast(uint16_t a, uint16_t b) const noexcept {
        if (a == 0 || b == 0) return 0;
        return exp[static_cast<uint32_t>(log[a]) + static_cast<uint32_t>(log[b])];
    }

    inline uint16_t inv16_fast(uint16_t a) const noexcept {
        return inv[a];
    }

    inline uint32_t inv32_fast(uint32_t a) const noexcept {
        if (a == 0) return 0;
        const uint16_t a0 = gf32_lo(a);
        const uint16_t a1 = gf32_hi(a);
        const uint16_t norm = static_cast<uint16_t>(
            mul16_fast(a0, static_cast<uint16_t>(a0 ^ a1)) ^ gf16_mul_beta(gf16_sq(a1)));
        const uint16_t inv_n = inv[norm];
        return gf32_pack(mul16_fast(static_cast<uint16_t>(a0 ^ a1), inv_n), mul16_fast(a1, inv_n));
    }

    // Fast omega_i in W_24 for any i in [0, 2^24)
    inline uint32_t omega24(uint32_t idx) const noexcept {
        const uint32_t b0 = byte_to_cantor[idx & 0xFFu];
        const uint32_t b1 = byte_to_cantor[(idx >> 8) & 0xFFu];
        const uint32_t b2 = byte_to_cantor[(idx >> 16) & 0xFFu];
        return b0 | (b1 << 8) | (b2 << 16);
    }

    inline uint16_t omega16(uint32_t idx) const noexcept {
        return static_cast<uint16_t>(
            static_cast<uint32_t>(byte_to_cantor[idx & 0xFFu]) |
            (static_cast<uint32_t>(byte_to_cantor[(idx >> 8) & 0xFFu]) << 8));
    }

    inline uint8_t omega8(uint32_t idx) const noexcept {
        return byte_to_cantor[idx & 0xFFu];
    }

    // Evaluate s_j(x) for arbitrary x in GF(2^32) and j in [0..24]
    inline uint32_t eval_s_j(uint32_t j, uint32_t x) const noexcept {
        uint32_t cur = x;
        for (uint32_t r = 0; r < j; ++r) {
            cur = gf32_sq(cur) ^ cur;
        }
        return cur;
    }

    // Fast linear evaluation of s_j(omega_idx) via basis24 images
    inline uint32_t eval_s_j_omega(uint32_t j, uint32_t idx) const noexcept {
        uint32_t acc = 0;
        uint32_t rem = idx >> j;
        uint32_t bit = j;
        while (rem) {
            if (rem & 1u) acc ^= s_basis[j][bit];
            rem >>= 1;
            ++bit;
        }
        return acc;
    }
};

inline const GF16Tables& tables() {
    static const GF16Tables tbl;
    return tbl;
}

inline void verify_tower_invariants() {
    const auto& t = tables();
    // 1. Verify s_j(v_k) == delta_{j,k} for 0 <= k <= j < 24
    for (int j = 0; j < 24; ++j) {
        for (int k = 0; k <= j; ++k) {
            const uint32_t expected = (j == k) ? 1u : 0u;
            if (t.s_basis[j][k] != expected) {
                std::fprintf(stderr, "TOWER ERROR: s_%d(v_%d) = 0x%08x != 0x%08x\n",
                             j, k, t.s_basis[j][k], expected);
                std::abort();
            }
        }
    }
    // 2. Verify composition identities s_{8+r} = s_r o s_8 and s_{16+r} = s_r o s_16 on random W_24 points
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    for (int trial = 0; trial < 256; ++trial) {
        const uint32_t idx = next_u32() & 0xFFFFFFu;
        const uint32_t x = t.omega24(idx);
        const uint32_t s8x = t.eval_s_j(8, x);
        const uint32_t s16x = t.eval_s_j(16, x);
        for (uint32_t r = 0; r < 8; ++r) {
            EXP_CHECK(t.eval_s_j(8 + r, x) == t.eval_s_j(r, s8x));
            EXP_CHECK(t.eval_s_j(16 + r, x) == t.eval_s_j(r, s16x));
        }
        // Check field inverses
        const uint16_t a16 = static_cast<uint16_t>(next_u32() & 0xFFFFu);
        if (a16 != 0) {
            EXP_CHECK(gf16_mul(a16, gf16_inv(a16)) == 1u);
            EXP_CHECK(t.mul16_fast(a16, t.inv16_fast(a16)) == 1u);
        }
        const uint32_t a32 = next_u32();
        if (a32 != 0) {
            EXP_CHECK(gf32_mul(a32, gf32_inv(a32)) == 1u);
            EXP_CHECK(gf32_mul(a32, t.inv32_fast(a32)) == 1u);
        }
    }
}

// ============================================================================
// High-Resolution Timer & Thread Pinning / CCD Discovery Helpers
// ============================================================================

inline constexpr size_t pad_row_stride(size_t L) noexcept {
    size_t s = (L + 31u) & ~size_t(31);
    if (s == 0) s = 32u;
    // Avoid 1 KB / 2 KB / 4 KB / 64 KB L1d & L2 set-associativity conflict thrashing on power-of-two S
    if ((s & 1023u) == 0u) s += 64u;
    return s;
}

inline double now_sec() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline uint64_t now_ns() noexcept {
    using clock = std::chrono::steady_clock;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count());
}

inline bool pin_current_thread(int cpu_id) noexcept {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

// Parse Threadripper / Linux L3 CCD topology: returns list of CCDs, each containing
// its physical (lowest-ID per core) CPU IDs.
inline std::vector<std::vector<int>> discover_physical_ccds() {
    std::vector<std::vector<int>> ccds;
#ifdef __linux__
    std::vector<std::string> seen_lists;
    for (int cpu = 0; cpu < 256; ++cpu) {
        std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                           "/cache/index3/shared_cpu_list";
        std::ifstream f(path);
        if (!f.good()) break;
        std::string line;
        std::getline(f, line);
        if (line.empty()) continue;
        if (std::find(seen_lists.begin(), seen_lists.end(), line) != seen_lists.end()) continue;
        seen_lists.push_back(line);

        // Parse comma-separated ranges like "0-7,64-71", keeping only first SMT sibling per core
        // (verified via topology/thread_siblings_list).
        std::vector<int> all_cpus;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            auto dash = tok.find('-');
            if (dash == std::string::npos) {
                all_cpus.push_back(std::stoi(tok));
            } else {
                int lo = std::stoi(tok.substr(0, dash));
                int hi = std::stoi(tok.substr(dash + 1));
                for (int c = lo; c <= hi; ++c) all_cpus.push_back(c);
            }
        }
        std::vector<int> phys_cpus;
        for (int c : all_cpus) {
            std::string sib_path = "/sys/devices/system/cpu/cpu" + std::to_string(c) +
                                   "/topology/thread_siblings_list";
            std::ifstream sf(sib_path);
            int first_sib = c;
            if (sf.good()) {
                std::string sline;
                std::getline(sf, sline);
                if (!sline.empty()) first_sib = std::stoi(sline);
            }
            if (c == first_sib) phys_cpus.push_back(c);
        }
        std::sort(phys_cpus.begin(), phys_cpus.end());
        if (!phys_cpus.empty()) ccds.push_back(std::move(phys_cpus));
    }
#endif
    return ccds;
}

}  // namespace exp_tower
