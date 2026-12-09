// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA precomputed tower tables:
//   - GF(2^8) split-nibble LUTs (lo/hi 16B tables for AVX2 vpshufb)
//   - GF(2^8) 64-bit GFNI affine multiplication matrices (vgf2p8affineqb)
//   - GF(2^16) cached multiplicative log/exp tables (size 65536 / 131072)

#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__PCLMUL__) || defined(__POPCNT__) || defined(__BMI__) || defined(__BMI2__) ||   \
    defined(__LZCNT__) || defined(__MOVBE__) || defined(__FMA__) || defined(__F16C__) ||     \
    defined(__AVX__) || defined(__AVX2__) || defined(__GFNI__) || defined(__VPCLMULQDQ__) || \
    defined(__AVX512F__)
# error "src/internal/core/tower_tables.cpp must be compiled at strict baseline ISA"
#endif

#include "cheetah_rateless/tower.hpp"

#include <array>
#include <atomic>
#include <cstdint>

#if defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
# include <sched.h>
# include <time.h>
#endif

namespace cheetah {

namespace {

constexpr Gf8NibbleTableSet build_all_nibble_tables() noexcept {
    Gf8NibbleTableSet t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        for (uint32_t n = 0u; n < 16u; ++n) {
            t.lo[c][n] = gf8_mul(static_cast<uint8_t>(c), static_cast<uint8_t>(n));
            t.hi[c][n] = gf8_mul(static_cast<uint8_t>(c), static_cast<uint8_t>(n << 4u));
        }
    }
    return t;
}

constexpr std::array<uint64_t, 256> build_all_affine_mul_tables() noexcept {
    std::array<uint64_t, 256> t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        t[c] = gf8_affine_matrix(static_cast<uint8_t>(c));
    }
    return t;
}

constexpr Gf8NibbleTableSet kAllGf8NibbleTables = build_all_nibble_tables();
constexpr std::array<uint64_t, 256> kAllGf8AffineMulTables = build_all_affine_mul_tables();

// Find the smallest primitive element >= 256 in GF(2^16) = GF(2^8)[u]/(u^2 + u + 0x20),
// matching catid/cheetah's canonical generator selection.
uint16_t find_primitive_gf16() noexcept {
    constexpr uint32_t kPrimeFactors[4] = {3u, 5u, 17u, 257u};
    for (uint32_t cand = 256u; cand < 65536u; ++cand) {
        bool ok = true;
        for (uint32_t p : kPrimeFactors) {
            if (gf16_pow(static_cast<uint16_t>(cand), kMod65535 / p) == 1u) {
                ok = false;
                break;
            }
        }
        if (ok) {
            return static_cast<uint16_t>(cand);
        }
    }
    return 0u;
}

Gf16LogExpTables g_gf16_tables{};
// 0 = uninitialized, 1 = initializing, 2 = published.
std::atomic<uint32_t> g_gf16_tables_state{0u};

}  // namespace

const Gf8NibbleTableSet& gf8_nibble_tables() noexcept {
    return kAllGf8NibbleTables;
}

const std::array<uint64_t, 256>& gf8_affine_mul_table() noexcept {
    return kAllGf8AffineMulTables;
}

const Gf16LogExpTables& gf16_log_exp_tables() noexcept {
    if (g_gf16_tables_state.load(std::memory_order_acquire) == 2u) {
        return g_gf16_tables;
    }

    uint32_t expected = 0u;
    if (g_gf16_tables_state.compare_exchange_strong(
            expected, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
        const uint16_t gen = find_primitive_gf16();
        g_gf16_tables.generator = gen;
        g_gf16_tables.log_table[0] = 0u;
        uint16_t cur = 1u;
        for (uint32_t i = 0u; i < kMod65535; ++i) {
            g_gf16_tables.exp_table[i] = cur;
            g_gf16_tables.exp_table[i + kMod65535] = cur;
            g_gf16_tables.log_table[cur] = static_cast<uint16_t>(i);
            cur = gf16_mul(cur, gen);
        }
        // Pad final two tail slots cleanly (exp_table[131070..131071]).
        g_gf16_tables.exp_table[131070] = g_gf16_tables.exp_table[0];
        g_gf16_tables.exp_table[131071] = g_gf16_tables.exp_table[1];

        g_gf16_tables_state.store(2u, std::memory_order_release);
    } else {
        // Nonthrowing 3-tier wait: short CPU pause spin -> brief OS yield -> 100 us
        // OS sleep (prevents starvation under RT/SCHED_FIFO pinning and avoids
        // libstdc++ std::atomic::wait -> std::__throw_system_error imports).
        uint32_t spins = 0u;
        while (g_gf16_tables_state.load(std::memory_order_acquire) != 2u) {
            ++spins;
            if (spins < 64u) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
                __builtin_ia32_pause();
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
                __asm__ __volatile__("yield" ::: "memory");
#endif
            } else if (spins < 80u) {
#if defined(_WIN32)
                SwitchToThread();
#elif defined(__unix__) || defined(__APPLE__)
                (void)sched_yield();
#endif
            } else {
#if defined(_WIN32)
                Sleep(1u);
#elif defined(__unix__) || defined(__APPLE__)
                const struct timespec ts{0, 100000L};
                (void)nanosleep(&ts, nullptr);
#endif
                spins = 80u;
            }
        }
    }

    return g_gf16_tables;
}

}  // namespace cheetah
