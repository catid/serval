// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive algebraic verification for Serval primitive RS 0x11D tower fields:
//   1. Concurrent lazy publication of GF(2^16) log/exp tables
//   2. Field axioms, Karatsuba twiddles, Frobenius, log/exp, GFNI affine matrix,
//      split-nibble LUTs, and zero-safe Montgomery batch inversion (all 3 tiers)
//   3. GF(2^32) Cauchy overflow coordinate separation across 2^31 wraps & CPUID dispatch.

#include "serval/serval.h"
#include "internal/core/tower.hpp"
#include "internal/serval_cpuid.hpp"
#include "internal/v2_common/v2_primitives.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#if !defined(__wasm__) || defined(__wasm_atomics__)
#include <thread>
#endif
#include <vector>

#if defined(SERVAL_ENABLE_TEST_HOOKS) && SERVAL_ENABLE_TEST_HOOKS
namespace serval::detail {
void test_build_gf16_log_exp_tables(Gf16LogExpTables& out, bool force_fallback) noexcept;
}  // namespace serval::detail
#endif

namespace {

std::atomic<uint64_t> g_checks{0u};

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                 \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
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
    uint32_t next_u32() noexcept { return static_cast<uint32_t>(next()); }
    uint16_t next_u16() noexcept { return static_cast<uint16_t>(next()); }
    uint8_t next_u8() noexcept { return static_cast<uint8_t>(next()); }
};

// ============================================================================
// Test 0: Concurrent First-Publication of gf16_log_exp_tables() (Fresh Process)
// ============================================================================
void test_gf16_tables_concurrent_first_init() {
    using namespace serval;
    constexpr uint32_t kWorkers = 8u;
    auto check_tables = [](uint32_t w) {
        const Gf16LogExpTables& tbl = gf16_log_exp_tables();
        REQUIRE(tbl.generator >= 256u);
        REQUIRE(tbl.exp_table[0] == 1u);
        REQUIRE(tbl.log_table[0] == 0u);
        REQUIRE(tbl.exp_table[131070] == tbl.exp_table[0]);
        REQUIRE(tbl.exp_table[131071] == tbl.exp_table[1]);
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint16_t a = static_cast<uint16_t>((w * 7919u + i * 257u + 1u) & 0xFFFFu);
            const uint16_t b = static_cast<uint16_t>((w * 4099u + i * 131u + 3u) & 0xFFFFu);
            // Validate published log/exp entries directly against constexpr scalar gf16_mul.
            const uint16_t via_tbl = (a == 0u || b == 0u)
                ? uint16_t{0u}
                : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a]) + tbl.log_table[b]];
            REQUIRE(via_tbl == gf16_mul(a, b));
            REQUIRE(tbl.exp_table[tbl.log_table[a | 1u]] == static_cast<uint16_t>(a | 1u));
        }
    };
#if defined(__wasm__) && !defined(__wasm_atomics__)
    // A single-thread WASI reactor cannot create workers. Exercise all the
    // same inputs against first initialization and the published cache.
    constexpr const char* execution = "serial";
    for (uint32_t w = 0u; w < kWorkers; ++w) check_tables(w);
#else
    constexpr const char* execution = "concurrent";
    std::atomic<uint32_t> ready{0u};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (uint32_t w = 0u; w < kWorkers; ++w) {
        threads.emplace_back([w, &ready, &go, check_tables]() {
            ready.fetch_add(1u, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            check_tables(w);
        });
    }
    while (ready.load(std::memory_order_acquire) < kWorkers) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& th : threads) {
        th.join();
    }
#endif

    // Build exact serial reference via direct gf16_mul(cur, gen) and verify all
    // 65,536 log_table + 131,072 exp_table entries bit-for-bit (Astra #1300 Safeguard 1).
    auto ref = std::make_unique<Gf16LogExpTables>();
    constexpr uint16_t kExpectedGen = 0x0104u;
    ref->generator = kExpectedGen;
    ref->log_table[0] = 0u;
    uint16_t cur = 1u;
    for (uint32_t i = 0u; i < kMod65535; ++i) {
        ref->exp_table[i] = cur;
        ref->exp_table[i + kMod65535] = cur;
        ref->log_table[cur] = static_cast<uint16_t>(i);
        cur = gf16_mul(cur, kExpectedGen);
    }
    REQUIRE(cur == 1u);
    ref->exp_table[131070] = 1u;
    ref->exp_table[131071] = kExpectedGen;

    auto verify_tables_exact = [&](const Gf16LogExpTables& got) {
        REQUIRE(got.generator == kExpectedGen);
        REQUIRE(got.log_table[0] == 0u);
        REQUIRE(got.log_table[1] == 0u);
        REQUIRE(got.exp_table[0] == 1u);
        REQUIRE(got.exp_table[1] == kExpectedGen);
        REQUIRE(got.exp_table[65534] == gf16_inv(kExpectedGen));
        REQUIRE(got.exp_table[65535] == 1u);
        REQUIRE(got.exp_table[131069] == got.exp_table[65534]);
        REQUIRE(got.exp_table[131070] == 1u);
        REQUIRE(got.exp_table[131071] == kExpectedGen);
        for (uint32_t i = 0u; i < 65536u; ++i) {
            REQUIRE(got.log_table[i] == ref->log_table[i]);
        }
        for (uint32_t i = 0u; i < 131072u; ++i) {
            REQUIRE(got.exp_table[i] == ref->exp_table[i]);
        }
    };

    const Gf16LogExpTables& live_tbl = gf16_log_exp_tables();
    verify_tables_exact(live_tbl);

#if defined(SERVAL_ENABLE_TEST_HOOKS) && SERVAL_ENABLE_TEST_HOOKS
    // Verify 256-lane scale_gf16 builder across ALL supported host ISAs + local non-log fallback,
    // starting from 0xAA-poisoned tables so every single entry (incl. log_table[0..1], tail slots)
    // is proven explicitly written (never relying on zero-initialized BSS).
    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
#if defined(__wasm__)
        IsaLevel::WasmSimd128,
#endif
    };
    auto probe = std::make_unique<Gf16LogExpTables>();
    auto poison_tables = [](Gf16LogExpTables& t) {
        t.generator = 0xAAAAu;
        std::memset(t.log_table, 0xAA, sizeof(t.log_table));
        std::memset(t.exp_table, 0xAA, sizeof(t.exp_table));
    };
    uint32_t checked_isas = 0u;
    for (IsaLevel isa : all_isas) {
        if (!isa_supported(isa)) {
            continue;
        }
        ScopedIsaOverride guard(isa);
        REQUIRE(detail::active_isa_level() == isa);
        poison_tables(*probe);
        serval::detail::test_build_gf16_log_exp_tables(*probe, /*force_fallback=*/false);
        verify_tables_exact(*probe);
        ++checked_isas;
    }
    REQUIRE(checked_isas >= 1u);
    REQUIRE(!has_forced_isa());

    // Local non-log split-nibble fallback (used in partial tower-only builds without kernels.cmake).
    poison_tables(*probe);
    serval::detail::test_build_gf16_log_exp_tables(*probe, /*force_fallback=*/true);
    verify_tables_exact(*probe);

    std::printf("[PASS] gf16_log_exp_tables() first publication (%s, %u workers; "
                "all 65536 log + 131072 exp verified bit-exact across %u ISAs + local fallback)\n",
                execution, kWorkers, checked_isas);
#else
    std::printf("[PASS] gf16_log_exp_tables() first publication (%s, %u workers; "
                "all 65536 log + 131072 exp verified bit-exact)\n",
                execution, kWorkers);
#endif
}

// ============================================================================
// Test 1: Full 32-Dim Cantor Basis, W_32 = GF(2^32) Map, Vanishing Polys s_j(x)

void test_field_axioms_and_tables() {
    using namespace serval;

    // --- GF(2^8) exhaustive (all 256 x 256 pairs) ---
    const auto& nib_tbl = gf8_nibble_tables();
    const auto& aff_tbl = gf8_affine_mul_table();
    for (uint32_t a = 0u; a < 256u; ++a) {
        const uint8_t ua = static_cast<uint8_t>(a);
        const uint64_t mat = gf8_affine_matrix(ua);
        REQUIRE(mat == aff_tbl[a]);
        const Gf8NibbleTables nt = gf8_mul_lo_hi_tables(ua);
        for (uint32_t n = 0u; n < 16u; ++n) {
            REQUIRE(nt.lo[n] == nib_tbl.lo[a][n]);
            REQUIRE(nt.hi[n] == nib_tbl.hi[a][n]);
        }
        REQUIRE(gf8_trace(ua) == gf8_trace_slow(ua));
        REQUIRE(gf8_square(ua) == gf8_mul_slow(ua, ua));
        if (ua != 0u) {
            REQUIRE(gf8_mul(ua, gf8_inv(ua)) == 1u);
            REQUIRE(gf8_exp(gf8_log(ua)) == ua);
            REQUIRE(gf8_pow(ua, 255u) == 1u);
        } else {
            REQUIRE(gf8_inv(0u) == 0u);
        }
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint8_t ub = static_cast<uint8_t>(b);
            const uint8_t prod = gf8_mul_slow(ua, ub);
            REQUIRE(gf8_mul(ua, ub) == prod);
            REQUIRE(gf8_mul(ub, ua) == prod);
            REQUIRE(gf8_affine_eval_scalar(ub, mat, 0u) == prod);
            const uint8_t via_nib = static_cast<uint8_t>(nt.lo[ub & 0x0Fu] ^ nt.hi[ub >> 4u]);
            REQUIRE(via_nib == prod);
            if (ub != 0u) {
                REQUIRE(gf8_div(prod, ub) == ua);
            }
        }
    }

    // --- GF(2^16) exhaustive unary + Karatsuba + Frobenius + Log/Exp ---
    const uint16_t u = gf16_pack(0u, 1u);
    REQUIRE(gf16_add(gf16_add(gf16_square(u), u), static_cast<uint16_t>(kTowerAlpha)) == 0u);

    const auto& tbl16 = gf16_log_exp_tables();
    REQUIRE(tbl16.generator >= 256u);
    std::vector<uint8_t> seen_exp16(65536u, 0u);
    std::array<uint32_t, 15> tw16_kind_counts{};
    for (uint32_t x = 0u; x < 65536u; ++x) {
        const uint16_t a = static_cast<uint16_t>(x);
        const uint16_t f = gf16_frobenius(a);
        REQUIRE(f == gf16_pow(a, 256u));
        REQUIRE(gf16_frobenius(f) == a);
        REQUIRE(gf16_mul(a, f) == static_cast<uint16_t>(gf16_norm(a)));
        REQUIRE(gf16_square(a) == gf16_mul(a, a));

        const Tower16Twiddle tw = make_gf16_twiddle(a);
        ++tw16_kind_counts[static_cast<size_t>(tw.kind)];
        const uint16_t probe = static_cast<uint16_t>((x * 2654435761u) >> 16u);
        REQUIRE(gf16_mul_twiddle(probe, tw) == gf16_mul(probe, a));

        if (a != 0u) {
            const uint16_t inv = gf16_inv(a);
            REQUIRE(gf16_mul(a, inv) == 1u);
            REQUIRE(gf16_inv_log(a) == inv);
            const uint16_t lg = gf16_log(a);
            REQUIRE(lg < kMod65535);
            REQUIRE(gf16_exp(lg) == a);
            REQUIRE(tbl16.exp_table[lg + kMod65535] == a);
            REQUIRE(seen_exp16[a] == 0u);
            seen_exp16[a] = 1u;
        } else {
            REQUIRE(gf16_inv(0u) == 0u);
            REQUIRE(gf16_inv_log(0u) == 0u);
        }
    }
    // Every one of the 15 specialized Twiddle16Kind loci must be covered.
    for (size_t k = 0u; k < 15u; ++k) {
        REQUIRE(tw16_kind_counts[k] > 0u);
    }

    SplitMix64 rng(0xFEEDFACEBADC0FFEull);
    for (uint32_t t = 0u; t < 20000u; ++t) {
        const uint16_t a = rng.next_u16();
        const uint16_t b = rng.next_u16();
        const uint16_t c = rng.next_u16();
        const uint16_t ab = gf16_mul(a, b);
        REQUIRE(ab == gf16_mul(b, a));
        REQUIRE(ab == gf16_mul_log(a, b));
        REQUIRE(ab == gf16_mul_twiddle(a, make_gf16_twiddle(b)));
        REQUIRE(gf16_mul(ab, c) == gf16_mul(a, gf16_mul(b, c)));
        REQUIRE(gf16_mul(a, gf16_add(b, c)) == gf16_add(gf16_mul(a, b), gf16_mul(a, c)));
        if (b != 0u) {
            REQUIRE(gf16_div(ab, b) == a);
            REQUIRE(gf16_div_log(ab, b) == a);
        }
    }

    // --- GF(2^32) axioms, Frobenius, Karatsuba twiddles, LinTw32 ---
    const uint32_t v = gf32_pack(0u, 1u);
    REQUIRE(gf32_add(gf32_add(gf32_square(v), v), static_cast<uint32_t>(kTower32Beta)) == 0u);

    std::array<uint32_t, 7> tw32_kind_counts{};
    // Explicitly test representatives of all 7 Twiddle32Kind categories + 20,000 random triples.
    const std::array<uint32_t, 8> kind_probes = {
        0u, 1u, 0x0000005Au, 0x0000A35Au, 0x12340000u, 0x12341234u, 0xDEADBEEFu, 0x00200000u
    };
    for (uint32_t t = 0u; t < 20000u + kind_probes.size(); ++t) {
        const uint32_t a = rng.next_u32();
        const uint32_t b = (t < kind_probes.size()) ? kind_probes[t] : rng.next_u32();
        const uint32_t c = rng.next_u32();

        const Tower32Twiddle tw = make_gf32_twiddle(b);
        ++tw32_kind_counts[static_cast<size_t>(tw.kind)];

        const uint32_t ab = gf32_mul(a, b);
        REQUIRE(ab == gf32_mul(b, a));
        REQUIRE(ab == gf32_mul_log(a, b));
        REQUIRE(ab == gf32_mul_twiddle(a, tw));
        REQUIRE(gf32_mul(ab, c) == gf32_mul(a, gf32_mul(b, c)));
        REQUIRE(gf32_mul(a, gf32_add(b, c)) == gf32_add(gf32_mul(a, b), gf32_mul(a, c)));
        REQUIRE(gf32_square(a) == gf32_mul(a, a));

        // Verify LinTw32 2-level Karatsuba formula matches gf32_mul bit-for-bit.
        const LinTw32 ltw = make_lin_tw32(b);
        auto mul16_lin = [](uint8_t x0, uint8_t x1, uint8_t k0, uint8_t k1, uint8_t k2) -> uint16_t {
            const uint8_t p0 = gf8_mul(x0, k0);
            const uint8_t p1 = gf8_mul(x1, k1);
            const uint8_t p2 = gf8_mul(static_cast<uint8_t>(x0 ^ x1), k2);
            return gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
        };
        const uint8_t a0 = gf32_byte(a, 0u), a1 = gf32_byte(a, 1u);
        const uint8_t a2 = gf32_byte(a, 2u), a3 = gf32_byte(a, 3u);
        const uint16_t P0 = mul16_lin(a0, a1, ltw.k[0], ltw.k[1], ltw.k[2]);
        const uint16_t P1 = mul16_lin(a2, a3, ltw.k[3], ltw.k[4], ltw.k[5]);
        const uint16_t P2 = mul16_lin(static_cast<uint8_t>(a0 ^ a2),
                                      static_cast<uint8_t>(a1 ^ a3),
                                      ltw.k[6], ltw.k[7], ltw.k[8]);
        REQUIRE(gf32_pack(static_cast<uint16_t>(P0 ^ P1), static_cast<uint16_t>(P0 ^ P2)) == ab);

        if (t < 512u) {
            const uint32_t f16 = gf32_frobenius16(a);
            REQUIRE(f16 == gf32_pow(a, 65536ull));
            REQUIRE(gf32_frobenius16(f16) == a);
            REQUIRE(gf32_mul(a, f16) == static_cast<uint32_t>(gf32_norm16(a)));
        }
        if (b != 0u) {
            const uint32_t inv_b = gf32_inv(b);
            REQUIRE(inv_b == gf32_inv_log(b));
            REQUIRE(gf32_mul(b, inv_b) == 1u);
            REQUIRE(gf32_div(ab, b) == a);
        }
    }
    // Explicitly test gf32_mul_log 3-log sum >= 131070 boundary (reuses `tbl16`, no shadowing for MSVC /W4 /WX).
    {
        const uint16_t max_log_el = tbl16.exp_table[kMod65535 - 1u];
        const uint32_t hi_max = gf32_pack(0x1234u, max_log_el);
        const uint32_t hi_max2 = gf32_pack(0xABCDu, tbl16.exp_table[kMod65535 - 2u]);
        REQUIRE(gf32_mul_log(hi_max, hi_max) == gf32_mul(hi_max, hi_max));
        REQUIRE(gf32_mul_log(hi_max, hi_max2) == gf32_mul(hi_max, hi_max2));
        // Exact 3-log sum == 131070 golden vector (Astra-6.2 #186, 0x11D generator 0x0104).
        REQUIRE(static_cast<uint32_t>(tbl16.log_table[0xA40Eu]) +
                static_cast<uint32_t>(tbl16.log_table[0x83EFu]) +
                static_cast<uint32_t>(tbl16.log_table[0x2000u]) == 131070u);
        REQUIRE(gf32_mul(0xA40E0000u, 0x83EF0000u) == 0xE9E90001u);
        REQUIRE(gf32_mul_log(0xA40E0000u, 0x83EF0000u) == 0xE9E90001u);
        REQUIRE(gf32_mul_log(0xFFFFFFFFu, 0xFFFFFFFFu) == gf32_mul(0xFFFFFFFFu, 0xFFFFFFFFu));
        REQUIRE(gf32_mul_log(0x00010000u, 0xFFFF0000u) == gf32_mul(0x00010000u, 0xFFFF0000u));
        REQUIRE(gf32_inv_log(0u) == 0u);
        REQUIRE(gf32_inv_log(0xFFFFFFFFu) == gf32_inv(0xFFFFFFFFu));
    }
    for (size_t k = 0u; k < 7u; ++k) {
        REQUIRE(tw32_kind_counts[k] > 0u);
    }

    // --- Zero-safe Montgomery batch inversion across all 3 tiers ---
    const std::array<size_t, 9> sizes = {0u, 1u, 2u, 3u, 7u, 16u, 63u, 256u, 1025u};
    for (size_t n : sizes) {
        for (int zero_mode = 0; zero_mode < 4; ++zero_mode) {
            // Tier 8
            std::vector<uint8_t> in8(n), out8(n), ip8(n), scr8(n);
            // Tier 16
            std::vector<uint16_t> in16(n), out16(n), ip16(n), scr16(n);
            // Tier 32
            std::vector<uint32_t> in32(n), out32(n), ip32(n), scr32(n);

            for (size_t i = 0u; i < n; ++i) {
                const bool force_zero =
                    (zero_mode == 1) ||
                    (zero_mode == 2 && (i == 0u || i == n / 2u || i + 1u == n)) ||
                    (zero_mode == 3 && (rng.next_u32() % 5u == 0u));
                if (force_zero) {
                    in8[i] = 0u;
                    in16[i] = 0u;
                    in32[i] = 0u;
                } else {
                    uint8_t v8 = rng.next_u8();
                    if (zero_mode == 0 && v8 == 0u) v8 = 1u;
                    uint16_t v16 = rng.next_u16();
                    if (zero_mode == 0 && v16 == 0u) v16 = 1u;
                    uint32_t v32 = rng.next_u32();
                    if (zero_mode == 0 && v32 == 0u) v32 = 1u;
                    in8[i] = v8;
                    in16[i] = v16;
                    in32[i] = v32;
                }
            }
            ip8 = in8;
            ip16 = in16;
            ip32 = in32;

            batch_inv_gf8(in8.data(), out8.data(), n);
            batch_inv_inplace_gf8(ip8.data(), scr8.data(), n);
            batch_inv_gf16(in16.data(), out16.data(), n);
            batch_inv_inplace_gf16(ip16.data(), scr16.data(), n);
            batch_inv_gf32(in32.data(), out32.data(), n);
            batch_inv_inplace_gf32(ip32.data(), scr32.data(), n);

            for (size_t i = 0u; i < n; ++i) {
                REQUIRE(out8[i] == gf8_inv(in8[i]));
                REQUIRE(ip8[i] == out8[i]);
                REQUIRE(out16[i] == gf16_inv(in16[i]));
                REQUIRE(ip16[i] == out16[i]);
                REQUIRE(out32[i] == gf32_inv(in32[i]));
                REQUIRE(ip32[i] == out32[i]);
            }
        }
    }

    // Exhaustive GF(2^8) (256) & GF(2^16) (65536) batch_inv + alias (out==in) + null-scratch/null-ptr checks
    {
        std::vector<uint8_t> all8(256u), out8(256u);
        for (uint32_t i = 0u; i < 256u; ++i) all8[i] = static_cast<uint8_t>(i);
        batch_inv_gf8(all8.data(), out8.data(), 256u);
        for (uint32_t i = 0u; i < 256u; ++i) REQUIRE(out8[i] == gf8_inv(static_cast<uint8_t>(i)));
        std::vector<uint8_t> alias8 = all8;
        batch_inv_gf8(alias8.data(), alias8.data(), 256u);
        REQUIRE(alias8 == out8);
        std::vector<uint8_t> ip8_null = all8;
        batch_inv_inplace_gf8(ip8_null.data(), nullptr, 256u);
        REQUIRE(ip8_null == out8);

        std::vector<uint16_t> all16(65536u), out16(65536u);
        for (uint32_t i = 0u; i < 65536u; ++i) all16[i] = static_cast<uint16_t>(i);
        batch_inv_gf16(all16.data(), out16.data(), 65536u);
        for (uint32_t i = 0u; i < 65536u; ++i) REQUIRE(out16[i] == gf16_inv(static_cast<uint16_t>(i)));
        std::vector<uint16_t> alias16 = all16;
        batch_inv_gf16(alias16.data(), alias16.data(), 65536u);
        REQUIRE(alias16 == out16);
        std::vector<uint16_t> ip16_null = all16;
        batch_inv_inplace_gf16(ip16_null.data(), nullptr, 65536u);
        REQUIRE(ip16_null == out16);

        // Shifted overlap safety (both right-shifted out > in and left-shifted out < in)
        {
            uint8_t r8[3] = {1u, 0u, 0u};
            batch_inv_gf8(r8, r8 + 1, 2u);
            REQUIRE(r8[1] == 1u && r8[2] == 0u);
            uint8_t l8[5] = {0x99u, 0u, 1u, 0x57u, 0xA3u};
            batch_inv_gf8(l8 + 1, l8, 4u);
            REQUIRE(l8[0] == 0u && l8[1] == 1u && l8[2] == gf8_inv(0x57u) && l8[3] == gf8_inv(0xA3u));

            uint16_t r16[5] = {1u, 0u, 0x1234u, 0xABCDu, 0u};
            batch_inv_gf16(r16, r16 + 1, 4u);
            REQUIRE(r16[1] == 1u && r16[2] == 0u &&
                    r16[3] == gf16_inv(0x1234u) && r16[4] == gf16_inv(0xABCDu));
            uint16_t l16[5] = {0x9999u, 0u, 1u, 0x1234u, 0xABCDu};
            batch_inv_gf16(l16 + 1, l16, 4u);
            REQUIRE(l16[0] == 0u && l16[1] == 1u &&
                    l16[2] == gf16_inv(0x1234u) && l16[3] == gf16_inv(0xABCDu));
        }

        // Null pointer guards (must be safe no-ops)
        batch_inv_gf8(nullptr, out8.data(), 4u);
        batch_inv_gf8(all8.data(), nullptr, 4u);
        batch_inv_inplace_gf8(nullptr, nullptr, 4u);
        batch_inv_gf16(nullptr, out16.data(), 4u);
        batch_inv_gf16(all16.data(), nullptr, 4u);
        batch_inv_inplace_gf16(nullptr, nullptr, 4u);
        batch_inv_gf32(nullptr, nullptr, 4u);
        batch_inv_inplace_gf32(nullptr, nullptr, 4u);
    }

    // Verify gf*_div(a, 0) == 0 safely across all 3 tiers (no debug assert abort)
    for (uint32_t dv : {0u, 1u, 0x57u, 0xFFu}) {
        REQUIRE(gf8_div(static_cast<uint8_t>(dv), 0u) == 0u);
    }
    for (uint32_t dv : {0u, 1u, 0x1234u, 0xFFFFu}) {
        REQUIRE(gf16_div(static_cast<uint16_t>(dv), 0u) == 0u);
        REQUIRE(gf16_div_log(static_cast<uint16_t>(dv), 0u) == 0u);
    }
    for (uint32_t dv : {0u, 1u, 0x12345678u, 0xFFFFFFFFu}) {
        REQUIRE(gf32_div(dv, 0u) == 0u);
    }

    std::printf("[PASS] Field axioms, GFNI/vpshufb tables, Karatsuba, Frobenius, log/exp, batch inv\n");
}


void test_cauchy_gf32_coordinates_and_cpuid() {
    using namespace serval;
    using namespace serval::v2;

    const uint64_t wrap = (uint64_t{1u} << 31u);
    const uint64_t seqs[] = {0u, 1u, 16383u, wrap - 1u, wrap, wrap + 1u, wrap + 16383u, ~uint64_t{0u} - 5u};
    const uint32_t ords[] = {0u, 1u, 60u, 61u, 1024u, 0x7FFFFFFEu, 0x7FFFFFFFu};

    for (uint32_t k : ords) {
        for (uint64_t s : seqs) {
            const uint32_t c = cauchy_coeff_gf32(k, s);
            REQUIRE(c != 0u);
            const uint32_t x_k = 0x80000000u | (k & 0x7FFFFFFFu);
            const uint32_t y_s = static_cast<uint32_t>(s & 0x7FFFFFFFu);
            REQUIRE((x_k ^ y_s) != 0u);
            REQUIRE(gf32_mul(c, x_k ^ y_s) == 1u);
        }
    }
    const uint64_t base_seq = wrap - 8192u;
    for (uint32_t i = 1u; i < 16384u; ++i) {
        const uint32_t yi = static_cast<uint32_t>((base_seq + i) & 0x7FFFFFFFu);
        const uint32_t y0 = static_cast<uint32_t>(base_seq & 0x7FFFFFFFu);
        REQUIRE(yi != y0);
    }

    const IsaLevel active = detail::active_isa_level();
    REQUIRE(isa_supported(IsaLevel::Scalar));
    REQUIRE(isa_supported(active));
    REQUIRE(serval_isa_supported(SERVAL_SCALAR) == 1);
    REQUIRE(serval_isa_supported(serval_active_isa()) == 1);
    std::printf("[PASS] GF(2^32) Cauchy coordinate separation & CPUID ISA dispatch\n");
}

}  // namespace

int main() {
    test_gf16_tables_concurrent_first_init();
    test_field_axioms_and_tables();
    test_cauchy_gf32_coordinates_and_cpuid();
    std::printf("ALL TOWER TESTS PASSED (%llu checks)\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
