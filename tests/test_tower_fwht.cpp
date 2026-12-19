// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive algebraic & systems verification for cheetah-rateless foundation:
//   1. 24-dim Artin-Schreier Cantor basis & s_j(v_k) = delta_{j,k} (0 <= k <= j < 24)
//   2. Subfield-collapse identities s_{8+r}(x) = s_r(s_8(x)), s_{16+r}(x) = s_r(s_{16}(x))
//   3. Field axioms, Karatsuba twiddles, Frobenius, log/exp, GFNI affine matrix,
//      vpshufb split-nibble LUTs, and zero-safe Montgomery batch inversion (all 3 tiers)
//   4. End-around-carry FWHT mod 255 & mod 65535 (Scalar vs AVX2 vs brute-force
//      locator L(omega_m) and L'(omega_l), including coset-shifted evaluation)
//   5. CPUID dispatch override, 64B aligned Workspace arena, and 64-core ThreadPool.

// Compile-test BOTH umbrella header spellings:
//   - include/cheetah_rateless/cheetah_rateless.hpp -> ../cheetah_rateless.hpp
//   - include/serval/serval.hpp                     -> ../serval.hpp -> serval/*.hpp
#include "cheetah_rateless/cheetah_rateless.hpp"
#include "serval/serval.hpp"

#include <type_traits>

// Permanent alias: cheetah_rateless:: is ::serval.
static_assert(std::is_same_v<serval::IsaLevel, cheetah_rateless::IsaLevel>);
static_assert(std::is_same_v<serval::Workspace, cheetah_rateless::Workspace>);
// Legacy alias: cheetah:: is ::serval only when neither catid/cheetah (CHEETAH_RS_H) nor the
// SERVAL_NO_CHEETAH_ALIAS opt-out is present.
#if !defined(CHEETAH_RS_H) && !defined(SERVAL_NO_CHEETAH_ALIAS)
static_assert(std::is_same_v<cheetah::IsaLevel, serval::IsaLevel>);
static_assert(std::is_same_v<cheetah::Tier, serval::Tier>);
static_assert(std::is_same_v<cheetah::Status, serval::Status>);
static_assert(std::is_same_v<cheetah::Workspace, serval::Workspace>);
static_assert(std::is_same_v<cheetah::ThreadPool, serval::ThreadPool>);
#if __has_include("cheetah_rateless/stream.hpp")
static_assert(std::is_same_v<cheetah::StreamEncoder, serval::StreamEncoder>);
static_assert(std::is_same_v<cheetah::StreamDecoder, serval::StreamDecoder>);
#endif
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cstdint>
#if defined(__linux__)
# include <sys/mman.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#if __has_include("serval/serval_c.h")
# include "serval/serval_c.h"
# define CHEETAH_TEST_HAS_SERVAL_C_H 1
#else
# define CHEETAH_TEST_HAS_SERVAL_C_H 0
#endif

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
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

std::atomic<uint64_t> g_free_fn_acc{0u};
void test_free_parallel_fn(size_t b, size_t e) noexcept {
    uint64_t s = 0u;
    for (size_t i = b; i < e; ++i) s += (i + 1u);
    g_free_fn_acc.fetch_add(s, std::memory_order_relaxed);
}

// Allocator test hooks (installed only around single-threaded Workspace probes).
[[maybe_unused]] uint32_t g_advise_calls = 0u;
[[maybe_unused]] size_t g_advise_len = 0u;
[[maybe_unused]] void* g_advise_ptr = nullptr;
[[maybe_unused]] void record_advise_hook(void* ptr, size_t len) noexcept {
    ++g_advise_calls;
    g_advise_len = len;
    g_advise_ptr = ptr;
}
[[maybe_unused]] uint32_t g_attempt_count = 0u;
[[maybe_unused]] size_t g_attempt_align[8]{};
[[maybe_unused]] bool fail_huge_align_hook(size_t /*bytes*/, size_t alignment) noexcept {
    if (g_attempt_count < 8u) {
        g_attempt_align[g_attempt_count] = alignment;
    }
    ++g_attempt_count;
    return alignment >= (size_t{2u} << 20u);
}
[[maybe_unused]] bool fail_all_hook(size_t /*bytes*/, size_t /*alignment*/) noexcept {
    return true;
}

// Detects whether Workspace::alloc_uninit<T> is callable (dependent requires-expression).
template <typename T>
constexpr bool kCanAllocUninit = requires(serval::Workspace& w) { w.alloc_uninit<T>(size_t{1u}); };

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
    std::atomic<uint32_t> ready{0u};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (uint32_t w = 0u; w < kWorkers; ++w) {
        threads.emplace_back([w, &ready, &go]() {
            ready.fetch_add(1u, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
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
        });
    }
    while (ready.load(std::memory_order_acquire) < kWorkers) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& th : threads) {
        th.join();
    }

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

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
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
        REQUIRE(active_isa() == isa);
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

    std::printf("[PASS] Concurrent first publication of gf16_log_exp_tables() (%u threads; "
                "all 65536 log + 131072 exp verified bit-exact across %u ISAs + local fallback)\n",
                kWorkers, checked_isas);
#else
    std::printf("[PASS] Concurrent first publication of gf16_log_exp_tables() (%u threads; "
                "all 65536 log + 131072 exp verified bit-exact)\n",
                kWorkers);
#endif
}

// ============================================================================
// Test 1: Full 32-Dim Cantor Basis, W_32 = GF(2^32) Map, Vanishing Polys s_j(x)
// ============================================================================
void test_cantor_basis_and_vanishing_polys() {
    using namespace serval;

    // Verify exact Cantor-8 constants matching catid/cheetah + full 32-dim extension.
    constexpr uint8_t kExpectedCb8[8] = {0x01, 0xD7, 0x4E, 0x0A, 0xC5, 0x48, 0x09, 0xFA};
    static_assert(kMaxTowerDim == 32u);
    static_assert(kMaxTransformDim == 24u);
    static_assert(kMaxDomainSize == (uint32_t{1u} << 24u));
    static_assert(kMaxCoordCount == (uint64_t{1u} << 32u));
    for (uint32_t j = 0u; j < 8u; ++j) {
        REQUIRE(kCantor8[j] == kExpectedCb8[j]);
        REQUIRE(kTowerBasis[j] == kExpectedCb8[j]);
        REQUIRE(kTowerBasis[8u + j] == (static_cast<uint32_t>(kExpectedCb8[j]) << 8u));
        REQUIRE(kTowerBasis[16u + j] == (static_cast<uint32_t>(kExpectedCb8[j]) << 16u));
        REQUIRE(kTowerBasis[24u + j] == (static_cast<uint32_t>(kExpectedCb8[j]) << 24u));
    }

    // (1) Exhaustively verify s_j(v_k) = delta_{j,k} for ALL 0 <= k <= j < 32 (528 pairs)
    //     using direct Artin-Schreier recurrence s_{j+1}(x) = s_j(x)^2 ^ s_j(x).
    for (uint32_t j = 0u; j < 32u; ++j) {
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint32_t direct = eval_s_direct_gf32(j, kTowerBasis[k]);
            const uint32_t fast = eval_s_gf32(j, kTowerBasis[k]);
            const uint32_t via_omega = eval_s_omega(j, uint32_t{1u} << k);
            REQUIRE(direct == fast);
            REQUIRE(direct == via_omega);
            REQUIRE(direct == kTowerLchTables.s_basis[j][k]);
            if (k < j) {
                REQUIRE(direct == 0u);
            } else if (k == j) {
                REQUIRE(direct == 1u);
            }
        }
    }

    // Verify F_4 pairing on all 16 even stage pairs (2r, 2r+1), r = 0..15.
    for (uint32_t r = 0u; r < 16u; ++r) {
        REQUIRE(eval_s_direct_gf32(2u * r, kTowerBasis[2u * r + 1u]) == kF4_W);
    }

    // Verify rho_j = kappa_j = s'_j(x) = 1 across ALL 32 stages:
    uint32_t c_j = 1u;
    for (uint32_t j = 0u; j < 32u; ++j) {
        const uint32_t b_j = eval_s_direct_gf32(j, kTowerBasis[j]);
        REQUIRE(b_j == 1u);
        REQUIRE(c_j == 1u);
        c_j = gf32_mul(b_j, c_j);
    }
    REQUIRE(c_j == 1u);

    // Verify omega_i bijection and linearity across full 32-bit indices:
    // omega_0 = 0, omega_i ^ omega_e = omega_{i ^ e}, omega32_index(omega32(i)) == i.
    REQUIRE(omega8(0u) == 0u);
    REQUIRE(omega16(0u) == 0u);
    REQUIRE(omega32(0u) == 0u);
    constexpr uint32_t kCornerIdx[] = {
        0u, 1u, 0x00FFFFFFu, 0x01000000u, 0x7FFFFFFFu,
        0x80000000u, 0xDEADBEEFu, 0xFFFFFFF0u, 0xFFFFFFFFu,
    };
    for (uint32_t idx : kCornerIdx) {
        const uint32_t w = omega32(idx);
        REQUIRE(omega32_index(w) == idx);
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t s_dir = eval_s_direct_gf32(j, w);
            REQUIRE(eval_s_gf32(j, w) == s_dir);
            REQUIRE(eval_s_omega(j, idx) == s_dir);
        }
    }

    std::array<bool, 256> seen8{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint8_t w = omega8(static_cast<uint8_t>(i));
        REQUIRE(!seen8[w]);
        seen8[w] = true;
        REQUIRE(omega8_index(w) == i);
    }

    SplitMix64 rng(0x123456789ABCDEF0ull);
    for (uint32_t t = 0u; t < 4096u; ++t) {
        const uint32_t i = rng.next_u32();
        const uint32_t e = rng.next_u32();
        const uint32_t wi = omega32(i);
        const uint32_t we = omega32(e);
        REQUIRE((wi ^ we) == omega32(i ^ e));
        REQUIRE(omega32_index(wi) == i);
        REQUIRE(omega16_index(omega16(static_cast<uint16_t>(i))) == static_cast<uint16_t>(i));

        // Verify F_2-linearity of s_j on arbitrary GF(2^32) elements across all 32 stages
        const uint32_t x = rng.next_u32();
        const uint32_t y = rng.next_u32();
        const uint32_t j = t % 32u;
        REQUIRE(eval_s_gf32(j, x ^ y) == (eval_s_gf32(j, x) ^ eval_s_gf32(j, y)));
        REQUIRE(eval_s_omega(j, i) == eval_s_direct_gf32(j, wi));
    }

    // Verify incremental twiddle recurrence tw_diff across all 32 stages & cosets (no shift-by-32 UB).
    for (uint32_t st = 0u; st < 32u; ++st) {
        const uint32_t shift_elem = rng.next_u32();
        uint32_t tw = lch_twiddle_gf32(st, shift_elem, 0u);
        if (st == 31u) {
            REQUIRE(tw == eval_s_gf32(31u, shift_elem));
            continue;
        }
        const uint32_t max_g = (st < 25u) ? 64u : (uint32_t{1u} << (31u - st));
        for (uint32_t g = 0u; g < max_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
            }
            const uint32_t blk = g << (st + 1u);
            REQUIRE(tw == lch_twiddle_gf32(st, shift_elem, blk));
        }
    }

    // Verify dynamic subfield-collapse tiers for PhiLCH16 & PhiLCH32 with shift = 0
    // and with high-byte shift (coord >= 2^24, where byte-3 is nonzero).
    for (uint32_t st = 0u; st < 16u; ++st) {
        const Tier t16 = stage_tier_for_shift(st, 0u, 16u);
        REQUIRE(t16 == (st >= 8u ? Tier::Tier8 : Tier::Tier16));
    }
    for (uint32_t st = 0u; st < 24u; ++st) {
        const Tier t32 = stage_tier_for_shift(st, 0u, 24u);
        if (st >= 16u) {
            REQUIRE(t32 == Tier::Tier8);
        } else if (st >= 8u) {
            REQUIRE(t32 == Tier::Tier16);
        } else {
            REQUIRE(t32 == Tier::Tier32);
        }
    }
    // With high-byte shift omega32(0xFF000000u), s_16(shift) = 0x..00u in GF(2^16)\GF(2^8),
    // so stage 16..23 must stay in Tier16 (never falsely collapse to Tier8).
    const uint32_t hi_shift = omega32(0xFF000000u);
    REQUIRE(stage_tier_for_shift(16u, hi_shift, 24u) == Tier::Tier16);
    REQUIRE(stage_tier_for_shift(24u, hi_shift, 32u) == Tier::Tier8);

    // Regression test for lch_twiddle_idx stage bounds (incl. st=31 & st=UINT32_MAX wraparound).
    REQUIRE(lch_twiddle_idx(31u, 0xFFFFFFFFu) == 0u);
    REQUIRE(lch_twiddle_idx(32u, 0xFFFFFFFFu) == 0u);
    REQUIRE(lch_twiddle_idx(0xFFFFFFFFu, 0xFFFFFFFFu) == 0u);

    std::printf("[PASS] Cantor basis, full W_32=GF(2^32), vanishing polys s_j(v_k)=delta_{j,k} (32 dims), twiddle diffs\n");
}

// ============================================================================
// Test 2: Subfield-Collapse Identities s_{8+r}, s_{16+r}, and s_{24+r}(x) = s_r(x >> 24)
// ============================================================================
void test_subfield_collapse_identities() {
    using namespace serval;

    // Exhaustive over ALL 65,536 elements of GF(2^16):
    //   s_8(a0 + a1*u) == a1, and s_{8+r}(x) == s_r(s_8(x)) for all r in [0..7].
    for (uint32_t x = 0u; x < 65536u; ++x) {
        const uint16_t a = static_cast<uint16_t>(x);
        const uint16_t s8_direct = eval_s_direct_gf16(8u, a);
        REQUIRE(s8_direct == static_cast<uint16_t>(gf16_hi(a)));
        REQUIRE(eval_s_gf16(8u, a) == s8_direct);
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint16_t lhs = eval_s_direct_gf16(8u + r, a);
            const uint16_t rhs = eval_s_direct_gf8(r, static_cast<uint8_t>(s8_direct));
            REQUIRE(lhs == rhs);
            REQUIRE(eval_s_gf16(8u + r, a) == lhs);
        }
        REQUIRE(eval_s_direct_gf16(16u, a) == 0u);
    }

    // All 32 F_2-basis vectors of GF(2^32) + 4,096 random GF(2^32) elements:
    //   s_{16}(A0 + A1*v) == A1, s_{24}(x) == x >> 24, s_{32}(x) == 0,
    //   s_{8+r}(x) == s_r(s_8(x)), s_{16+r}(x) == s_r(s_{16}(x)), s_{24+r}(x) == s_r(s_{24}(x)).
    SplitMix64 rng(0xCAFEBABE00112233ull);
    for (uint32_t idx = 0u; idx < 32u + 4096u; ++idx) {
        const uint32_t x = (idx < 32u) ? (uint32_t{1u} << idx) : rng.next_u32();
        const uint32_t s8 = eval_s_direct_gf32(8u, x);
        const uint32_t s16 = eval_s_direct_gf32(16u, x);
        const uint32_t s24 = eval_s_direct_gf32(24u, x);
        REQUIRE(s16 == static_cast<uint32_t>(gf32_hi16(x)));
        REQUIRE(eval_s_gf32(16u, x) == s16);
        REQUIRE(s24 == (x >> 24u));
        REQUIRE(eval_s_gf32(24u, x) == s24);
        REQUIRE(eval_s_direct_gf32(32u, x) == 0u);
        REQUIRE(eval_s_gf32(32u, x) == 0u);
        for (uint32_t r = 0u; r < 8u; ++r) {
            REQUIRE(eval_s_direct_gf32(8u + r, x) == eval_s_direct_gf32(r, s8));
            REQUIRE(eval_s_direct_gf32(16u + r, x) == eval_s_direct_gf32(r, s16));
            REQUIRE(eval_s_gf32(16u + r, x) == eval_s_direct_gf32(16u + r, x));
            const uint32_t s24r_dir = eval_s_direct_gf32(24u + r, x);
            REQUIRE(s24r_dir == static_cast<uint32_t>(eval_s_direct_gf8(r, static_cast<uint8_t>(s24))));
            REQUIRE(eval_s_gf32(24u + r, x) == s24r_dir);
        }
    }

    std::printf("[PASS] Subfield-collapse identities s_{8+r}, s_{16+r}, s_{24+r}(x)=s_r(x>>24), s_32(x)=0\n");
}

// ============================================================================
// Test 3: Field Axioms, Karatsuba, Frobenius, Log/Exp, GFNI/vpshufb, Batch Inv
// ============================================================================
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

// ============================================================================
// Test 4: End-Around-Carry FWHT mod 255 & mod 65535 (Scalar vs AVX2 vs Brute Force)
// ============================================================================
void test_fwht_and_locators() {
    using namespace serval;

    // 4a. Exhaustive mod-255 arithmetic verification
    for (uint32_t a = 0u; a < 255u; ++a) {
        for (uint32_t b = 0u; b < 255u; ++b) {
            REQUIRE(add_mod255(a, b) == ((a + b) % 255u));
            REQUIRE(sub_mod255(a, b) == ((a + 255u - b) % 255u));
            REQUIRE(mul_mod255(a, b) == ((a * b) % 255u));
        }
    }
    const std::array<uint32_t, 12> edge_vals = {
        0u, 1u, 254u, 255u, 256u, 510u, 65534u, 65535u, 65536u, 131070u, 0xFFFFFFFEu, 0xFFFFFFFFu
    };
    for (uint32_t v : edge_vals) {
        REQUIRE(canon_mod255(v) == (v % 255u));
        REQUIRE(canon_mod65535(v) == (v % 65535u));
    }

    // 4b. Mod-65535 arithmetic boundary + random verification
    const std::array<uint32_t, 9> m16_edges = {
        0u, 1u, 2u, 255u, 257u, 32767u, 32768u, 65533u, 65534u
    };
    for (uint32_t a : m16_edges) {
        for (uint32_t b : m16_edges) {
            REQUIRE(add_mod65535(a, b) == ((a + b) % 65535u));
            REQUIRE(sub_mod65535(a, b) == ((a + 65535u - b) % 65535u));
            REQUIRE(mul_mod65535(a, b) == static_cast<uint32_t>((uint64_t{a} * b) % 65535ull));
        }
    }
    SplitMix64 rng(0xABCD0123456789EFull);
    for (uint32_t t = 0u; t < 20000u; ++t) {
        const uint32_t a = rng.next_u32() % 65535u;
        const uint32_t b = rng.next_u32() % 65535u;
        REQUIRE(add_mod65535(a, b) == ((a + b) % 65535u));
        REQUIRE(sub_mod65535(a, b) == ((a + 65535u - b) % 65535u));
        REQUIRE(mul_mod65535(a, b) == static_cast<uint32_t>((uint64_t{a} * b) % 65535ull));
    }
    for (uint32_t k = 0u; k <= 16u; ++k) {
        const size_t n = size_t{1u} << k;
        REQUIRE(mul_mod255(canon_mod255(static_cast<uint32_t>(n)), inv_pow2_mod255(n)) == 1u);
        REQUIRE(mul_mod65535(canon_mod65535(static_cast<uint32_t>(n)), inv_pow2_mod65535(n)) == 1u);
    }

    // 4c. Scalar vs NEON / AVX2 / AVX-512 bit-exact parity for FWHT & mul_mod across all power-of-two sizes
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    const bool host_has_avx2 = isa_supported(IsaLevel::Avx2);
# if defined(CHEETAH_RATELESS_HAS_FWHT_AVX512) && CHEETAH_RATELESS_HAS_FWHT_AVX512
    const bool run_fwht_avx512_native = isa_supported(IsaLevel::Avx512);
    const bool run_fwht_avx512_stub = false;
# else
    const bool run_fwht_avx512_native = false;
    const bool run_fwht_avx512_stub = true;
# endif
#elif defined(__aarch64__) || defined(_M_ARM64)
    const bool host_has_neon = isa_supported(IsaLevel::Neon);
#endif
    for (uint32_t k = 0u; k <= 8u; ++k) {
        const size_t n = size_t{1u} << k;
        std::vector<uint32_t> a_s(n), a_v(n), a_z(n), b(n);
        for (size_t i = 0u; i < n; ++i) {
            // Mix canonical and non-canonical (255, 0xFFFFFFFF) inputs
            const uint32_t val = (i % 13u == 0u) ? 255u : ((i % 17u == 0u) ? 0xFFFFFFFFu : rng.next_u32());
            a_s[i] = val;
            a_v[i] = val;
            a_z[i] = val;
            b[i] = (i % 11u == 0u) ? 255u : rng.next_u32();
        }
        fwht_mod255_scalar(a_s.data(), n);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            fwht_mod255_avx2(a_v.data(), n);
            REQUIRE(a_s == a_v);
        }
        if (run_fwht_avx512_native) {
            // Native AVX-512 FWHT leaf parity (requires both host AVX-512 & compiled fwht_avx512.cpp)
            fwht_mod255_avx512(a_z.data(), n);
            REQUIRE(a_s == a_z);
        } else if (run_fwht_avx512_stub) {
            // Forwarding-stub parity (fwht_avx512.cpp not compiled in)
            fwht_mod255_avx512(a_z.data(), n);
            REQUIRE(a_s == a_z);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            fwht_mod255_neon(a_v.data(), n);
            REQUIRE(a_s == a_v);
        }
#endif
        for (size_t i = 0u; i < n; ++i) {
            REQUIRE(a_s[i] < 255u);
        }
        mul_mod255_array_scalar(a_s.data(), b.data(), n);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            mul_mod255_array_avx2(a_v.data(), b.data(), n);
            REQUIRE(a_s == a_v);
        }
        if (run_fwht_avx512_native || run_fwht_avx512_stub) {
            mul_mod255_array_avx512(a_z.data(), b.data(), n);
            REQUIRE(a_s == a_z);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            mul_mod255_array_neon(a_v.data(), b.data(), n);
            REQUIRE(a_s == a_v);
        }
#endif
    }

    for (uint32_t k = 0u; k <= 16u; ++k) {
        const size_t n = size_t{1u} << k;
        std::vector<uint32_t> a_s(n), a_v(n), a_z(n), b(n);
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t val = (i % 29u == 0u) ? 65535u : ((i % 31u == 0u) ? 0xFFFFFFFFu : rng.next_u32());
            a_s[i] = val;
            a_v[i] = val;
            a_z[i] = val;
            b[i] = (i % 23u == 0u) ? 65535u : rng.next_u32();
        }
        fwht_mod65535_scalar(a_s.data(), n);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            fwht_mod65535_avx2(a_v.data(), n);
            REQUIRE(a_s == a_v);
        }
        if (run_fwht_avx512_native || run_fwht_avx512_stub) {
            fwht_mod65535_avx512(a_z.data(), n);
            REQUIRE(a_s == a_z);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            fwht_mod65535_neon(a_v.data(), n);
            REQUIRE(a_s == a_v);
        }
#endif
        for (size_t i = 0u; i < n; ++i) {
            REQUIRE(a_s[i] < 65535u);
        }
        mul_mod65535_array_scalar(a_s.data(), b.data(), n);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            mul_mod65535_array_avx2(a_v.data(), b.data(), n);
            REQUIRE(a_s == a_v);
        }
        if (run_fwht_avx512_native || run_fwht_avx512_stub) {
            mul_mod65535_array_avx512(a_z.data(), b.data(), n);
            REQUIRE(a_s == a_z);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            mul_mod65535_array_neon(a_v.data(), b.data(), n);
            REQUIRE(a_s == a_v);
        }
#endif
    }

    // Worst-case FWHT overflow stress: all-254 (size 256 & 8192 > 4096 tile) and all-65534 (size 65536),
    // where unreduced sums would exceed INT32_MAX (65534 * 65536 = 4,294,836,224).
    // Exact mathematical FWHT of constant vector [c, c, ..., c] is [N*c mod M, 0, 0, ..., 0].
    {
        std::vector<uint32_t> c8_s(256u, 254u), c8_v(256u, 254u), c8_z(256u, 254u);
        fwht_mod255_scalar(c8_s.data(), 256u);
        REQUIRE(c8_s[0] == 254u);  // 256 * 254 == 1 * 254 (mod 255)
        for (size_t i = 1u; i < 256u; ++i) REQUIRE(c8_s[i] == 0u);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            fwht_mod255_avx2(c8_v.data(), 256u);
            REQUIRE(c8_s == c8_v);
        }
        if (run_fwht_avx512_native || run_fwht_avx512_stub) {
            fwht_mod255_avx512(c8_z.data(), 256u);
            REQUIRE(c8_s == c8_z);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            fwht_mod255_neon(c8_v.data(), 256u);
            REQUIRE(c8_s == c8_v);
        }
#endif

        // > 4096 tile test for mod-255 FWHT (size 8192)
        std::vector<uint32_t> big8_s(8192u), big8_v(8192u), big8_z(8192u);
        for (size_t i = 0u; i < 8192u; ++i) {
            big8_s[i] = big8_v[i] = big8_z[i] = rng.next_u32();
        }
        fwht_mod255_scalar(big8_s.data(), 8192u);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            fwht_mod255_avx2(big8_v.data(), 8192u);
            REQUIRE(big8_s == big8_v);
        }
        if (run_fwht_avx512_native || run_fwht_avx512_stub) {
            fwht_mod255_avx512(big8_z.data(), 8192u);
            REQUIRE(big8_s == big8_z);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            fwht_mod255_neon(big8_v.data(), 8192u);
            REQUIRE(big8_s == big8_v);
        }
#endif

        std::vector<uint32_t> c16_s(65536u, 65534u), c16_v(65536u, 65534u), c16_z(65536u, 65534u);
        fwht_mod65535_scalar(c16_s.data(), 65536u);
        REQUIRE(c16_s[0] == 65534u);  // 65536 * 65534 == 1 * 65534 (mod 65535)
        for (size_t i = 1u; i < 65536u; ++i) REQUIRE(c16_s[i] == 0u);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            fwht_mod65535_avx2(c16_v.data(), 65536u);
            REQUIRE(c16_s == c16_v);
        }
        if (run_fwht_avx512_native || run_fwht_avx512_stub) {
            fwht_mod65535_avx512(c16_z.data(), 65536u);
            REQUIRE(c16_s == c16_z);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            fwht_mod65535_neon(c16_v.data(), 65536u);
            REQUIRE(c16_s == c16_v);
        }
#endif
    }

    // Aliased mul_mod*_array(p, p, n) & non-pow2 lengths (1, 7, 8, 9, 15, 16, 17, 31, 33)
    for (size_t len : {size_t{1}, size_t{7}, size_t{8}, size_t{9}, size_t{15}, size_t{16}, size_t{17}, size_t{31}, size_t{33}}) {
        std::vector<uint32_t> p8_s(len), p8_v(len), p8_z(len), p16_s(len), p16_v(len), p16_z(len);
        for (size_t i = 0u; i < len; ++i) {
            p8_s[i] = p8_v[i] = p8_z[i] = rng.next_u32();
            p16_s[i] = p16_v[i] = p16_z[i] = rng.next_u32();
        }
        mul_mod255_array_scalar(p8_s.data(), p8_s.data(), len);
        mul_mod65535_array_scalar(p16_s.data(), p16_s.data(), len);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            mul_mod255_array_avx2(p8_v.data(), p8_v.data(), len);
            mul_mod65535_array_avx2(p16_v.data(), p16_v.data(), len);
            REQUIRE(p8_s == p8_v);
            REQUIRE(p16_s == p16_v);
        }
        if (run_fwht_avx512_native || run_fwht_avx512_stub) {
            mul_mod255_array_avx512(p8_z.data(), p8_z.data(), len);
            mul_mod65535_array_avx512(p16_z.data(), p16_z.data(), len);
            REQUIRE(p8_s == p8_z);
            REQUIRE(p16_s == p16_z);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            mul_mod255_array_neon(p8_v.data(), p8_v.data(), len);
            mul_mod65535_array_neon(p16_v.data(), p16_v.data(), len);
            REQUIRE(p8_s == p8_v);
            REQUIRE(p16_s == p16_v);
        }
#endif
    }

    // Shifted partial-overlap mul_mod*_array parity (left-shifted & right-shifted by 1..7 lanes)
    for (size_t shift : {size_t{1}, size_t{3}, size_t{4}, size_t{7}}) {
        for (size_t len : {size_t{5}, size_t{16}, size_t{19}, size_t{35}}) {
            std::vector<uint32_t> init(len + shift);
            for (size_t i = 0u; i < init.size(); ++i) init[i] = rng.next_u32();
            // Right-shifted overlap (dst = buf + shift, rhs = buf)
            {
                auto s8 = init, d8 = init, s16 = init, d16 = init;
                mul_mod255_array_scalar(s8.data() + shift, s8.data(), len);
                mul_mod255_array(d8.data() + shift, d8.data(), len);
                REQUIRE(s8 == d8);
                mul_mod65535_array_scalar(s16.data() + shift, s16.data(), len);
                mul_mod65535_array(d16.data() + shift, d16.data(), len);
                REQUIRE(s16 == d16);
#if defined(__aarch64__) || defined(_M_ARM64)
                if (host_has_neon) {
                    auto n8 = init, n16 = init;
                    mul_mod255_array_neon(n8.data() + shift, n8.data(), len);
                    REQUIRE(s8 == n8);
                    mul_mod65535_array_neon(n16.data() + shift, n16.data(), len);
                    REQUIRE(s16 == n16);
                }
#endif
            }
            // Left-shifted overlap (dst = buf, rhs = buf + shift)
            {
                auto s8 = init, d8 = init, s16 = init, d16 = init;
                mul_mod255_array_scalar(s8.data(), s8.data() + shift, len);
                mul_mod255_array(d8.data(), d8.data() + shift, len);
                REQUIRE(s8 == d8);
                mul_mod65535_array_scalar(s16.data(), s16.data() + shift, len);
                mul_mod65535_array(d16.data(), d16.data() + shift, len);
                REQUIRE(s16 == d16);
#if defined(__aarch64__) || defined(_M_ARM64)
                if (host_has_neon) {
                    auto n8 = init, n16 = init;
                    mul_mod255_array_neon(n8.data(), n8.data() + shift, len);
                    REQUIRE(s8 == n8);
                    mul_mod65535_array_neon(n16.data(), n16.data() + shift, len);
                    REQUIRE(s16 == n16);
                }
#endif
            }
        }
    }

    // Large-size (32768, 131072) parity: mixed noncanonical inputs AND a nonzero impulse whose exact
    // transform is out[k] = c * (-1)^{popcount(k & p)} (mod M), for both mod 255 and mod 65535.
    for (size_t n : {size_t{32768u}, size_t{131072u}}) {
        for (int modsel = 0; modsel < 2; ++modsel) {
            const uint32_t M = (modsel == 0) ? 255u : 65535u;
            auto run_scalar = [&](uint32_t* d) {
                if (modsel == 0) fwht_mod255_scalar(d, n); else fwht_mod65535_scalar(d, n);
            };
            // (a) Mixed noncanonical inputs (M, 0xFFFFFFFF, 2^16, random) across all backends.
            std::vector<uint32_t> m_s(n), m_v(n), m_z(n);
            for (size_t i = 0u; i < n; ++i) {
                const uint32_t sel = static_cast<uint32_t>(i % 7u);
                const uint32_t val = (sel == 0u) ? M : (sel == 1u) ? 0xFFFFFFFFu
                                   : (sel == 2u) ? 65536u : rng.next_u32();
                m_s[i] = m_v[i] = m_z[i] = val;
            }
            uint64_t raw_sum = 0u;
            for (size_t i = 0u; i < n; ++i) raw_sum += m_s[i];
            std::vector<uint32_t> m_d = m_s;
            run_scalar(m_s.data());
            for (size_t i = 0u; i < n; ++i) REQUIRE(m_s[i] < M);
            // Independent check: FWHT bin 0 is the sum of all inputs (mod M).
            REQUIRE(m_s[0] == static_cast<uint32_t>(raw_sum % M));
            // Runtime dispatcher agrees with scalar on mixed inputs (also on scalar-only targets).
            if (modsel == 0) fwht_mod255(m_d.data(), n); else fwht_mod65535(m_d.data(), n);
            REQUIRE(m_d == m_s);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
            if (host_has_avx2) {
                if (modsel == 0) fwht_mod255_avx2(m_v.data(), n); else fwht_mod65535_avx2(m_v.data(), n);
                REQUIRE(m_s == m_v);
            }
            if (run_fwht_avx512_native || run_fwht_avx512_stub) {
                if (modsel == 0) fwht_mod255_avx512(m_z.data(), n); else fwht_mod65535_avx512(m_z.data(), n);
                REQUIRE(m_s == m_z);
            }
#elif defined(__aarch64__) || defined(_M_ARM64)
            if (host_has_neon) {
                if (modsel == 0) fwht_mod255_neon(m_v.data(), n); else fwht_mod65535_neon(m_v.data(), n);
                REQUIRE(m_s == m_v);
            }
#endif
            // (b) Nonzero impulse (noncanonical value) vs closed form, across all backends.
            const size_t p = static_cast<size_t>(rng.next_u32()) & (n - 1u);
            const uint32_t raw = M + 1u + (rng.next_u32() % (M - 1u));  // noncanonical, nonzero mod M
            const uint32_t c = raw % M;
            std::vector<uint32_t> i_s(n, 0u), i_v(n, 0u), i_z(n, 0u);
            i_s[p] = i_v[p] = i_z[p] = raw;
            run_scalar(i_s.data());
            for (size_t k = 0u; k < n; ++k) {
                const bool neg = (std::popcount(static_cast<uint64_t>(k & p)) & 1) != 0;
                REQUIRE(i_s[k] == (neg ? (M - c) % M : c));
            }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
            if (host_has_avx2) {
                if (modsel == 0) fwht_mod255_avx2(i_v.data(), n); else fwht_mod65535_avx2(i_v.data(), n);
                REQUIRE(i_s == i_v);
            }
            if (run_fwht_avx512_native || run_fwht_avx512_stub) {
                if (modsel == 0) fwht_mod255_avx512(i_z.data(), n); else fwht_mod65535_avx512(i_z.data(), n);
                REQUIRE(i_s == i_z);
            }
#elif defined(__aarch64__) || defined(_M_ARM64)
            if (host_has_neon) {
                if (modsel == 0) fwht_mod255_neon(i_v.data(), n); else fwht_mod65535_neon(i_v.data(), n);
                REQUIRE(i_s == i_v);
            }
#endif
            // Runtime dispatcher agrees with scalar on the impulse.
            std::vector<uint32_t> i_d(n, 0u);
            i_d[p] = raw;
            if (modsel == 0) fwht_mod255(i_d.data(), n); else fwht_mod65535(i_d.data(), n);
            REQUIRE(i_d == i_s);
        }
    }

    // Non-pow2 FWHT safety guard (must be a safe no-op without OOB!)
    {
        std::array<uint32_t, 5> guard = {11u, 22u, 33u, 44u, 55u};
        auto copy = guard;
        fwht_mod255(copy.data(), 3u);
        REQUIRE(copy == guard);
        fwht_mod65535(copy.data(), 3u);
        REQUIRE(copy == guard);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (host_has_avx2) {
            fwht_mod255_avx2(copy.data(), 3u);
            fwht_mod65535_avx2(copy.data(), 3u);
            REQUIRE(copy == guard);
        }
        if (run_fwht_avx512_native || run_fwht_avx512_stub) {
            fwht_mod255_avx512(copy.data(), 3u);
            fwht_mod65535_avx512(copy.data(), 3u);
            REQUIRE(copy == guard);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (host_has_neon) {
            fwht_mod255_neon(copy.data(), 3u);
            fwht_mod65535_neon(copy.data(), 3u);
            REQUIRE(copy == guard);
        }
#endif
    }

    // Direct fwht_convolve_mod255 & fwht_convolve_mod65535 vs brute-force XOR-convolution
    for (size_t n : {size_t{1}, size_t{4}, size_t{16}, size_t{64}}) {
        std::vector<uint32_t> f8(n), g8(n), scr(n), exp8(n, 0u);
        std::vector<uint32_t> f16(n), g16(n), exp16(n, 0u);
        for (size_t i = 0u; i < n; ++i) {
            f8[i] = rng.next_u32() % 255u;
            g8[i] = rng.next_u32() % 255u;
            f16[i] = rng.next_u32() % 65535u;
            g16[i] = rng.next_u32() % 65535u;
        }
        for (size_t m = 0u; m < n; ++m) {
            uint32_t s8 = 0u, s16 = 0u;
            for (size_t e = 0u; e < n; ++e) {
                s8 = add_mod255(s8, mul_mod255(f8[e], g8[m ^ e]));
                s16 = add_mod65535(s16, mul_mod65535(f16[e], g16[m ^ e]));
            }
            exp8[m] = s8;
            exp16[m] = s16;
        }
        fwht_convolve_mod255(f8.data(), g8.data(), scr.data(), n);
        fwht_convolve_mod65535(f16.data(), g16.data(), scr.data(), n);
        REQUIRE(f8 == exp8);
        REQUIRE(f16 == exp16);
    }

    // 4d. Exact GF(2^8) locator L(x_m) & L'(x_l) vs brute-force product
    //     across Scalar & AVX2, all domain sizes 1..256, and zero/overlapping/disjoint shifts.
    const std::array<IsaLevel, 3> test_isas = {IsaLevel::Scalar, IsaLevel::Neon, IsaLevel::Avx2};
    for (IsaLevel isa : test_isas) {
        if (!isa_supported(isa)) {
            continue;
        }
        ScopedIsaOverride guard(isa);
        REQUIRE(guard.applied());
        REQUIRE(active_isa() == isa);

        for (uint32_t k = 0u; k <= 8u; ++k) {
            const size_t n = size_t{1u} << k;
            std::vector<uint8_t> shifts = {0u};
            if (n < 256u) {
                shifts.push_back(omega8(static_cast<uint8_t>(n)));            // disjoint coset
                shifts.push_back(omega8(static_cast<uint8_t>(255u)));         // high disjoint coset
            }
            if (n >= 2u) {
                shifts.push_back(omega8(static_cast<uint8_t>(n / 2u)));       // overlapping coset
            }

            for (uint8_t eval_shift : shifts) {
                std::vector<uint32_t> ker_hat(n);
                build_locator_fwht_kernel_gf8(n, eval_shift, ker_hat.data());

                for (int pat = 0; pat < 5; ++pat) {
                    std::vector<uint8_t> mask(n, 0u);
                    if (pat == 0) {
                        // empty root set: L(x) = 1
                    } else if (pat == 1) {
                        mask[0] = 1u;  // single root at omega_0 = 0
                    } else if (pat == 2) {
                        mask[n - 1u] = 1u;  // single root at last slot
                    } else if (pat == 3) {
                        for (size_t i = 0u; i < n; ++i) mask[i] = 1u;  // all roots
                    } else {
                        for (size_t i = 0u; i < n; ++i) mask[i] = static_cast<uint8_t>(rng.next_u32() & 1u);
                    }

                    std::vector<uint8_t> out_direct(n), out_pre(n);
                    std::vector<uint32_t> scr2(2u * n), scr1(n);
                    eval_locator_gf8_fwht(mask.data(), n, eval_shift, out_direct.data(), scr2.data());
                    eval_locator_gf8_fwht_precomputed(mask.data(), n, ker_hat.data(), out_pre.data(), scr1.data());
                    REQUIRE(out_direct == out_pre);

                    // Brute-force product verification of every single evaluation point!
                    for (size_t m = 0u; m < n; ++m) {
                        const uint8_t xm = static_cast<uint8_t>(eval_shift ^ omega8(static_cast<uint8_t>(m)));
                        uint8_t expected = 1u;
                        for (size_t e = 0u; e < n; ++e) {
                            if (mask[e] == 0u) continue;
                            const uint8_t diff = static_cast<uint8_t>(xm ^ omega8(static_cast<uint8_t>(e)));
                            if (diff != 0u) {
                                expected = gf8_mul(expected, diff);
                            }
                        }
                        REQUIRE(out_direct[m] == expected);
                    }
                }
            }
        }

        // 4e. Exact GF(2^16) locator L(x_m) & L'(x_l) vs brute-force product
        //     including coset-shifted evaluation up to full 65536 domain!
        const std::array<size_t, 8> gf16_domains = {1u, 2u, 4u, 16u, 64u, 256u, 1024u, 4096u};
        for (size_t n : gf16_domains) {
            std::vector<uint16_t> shifts = {0u};
            if (n < 65536u) {
                shifts.push_back(omega16(static_cast<uint16_t>(n)));          // disjoint coset
                shifts.push_back(omega16(static_cast<uint16_t>(0xD5A7u)));    // arbitrary shifted coset
            }
            if (n >= 2u) {
                shifts.push_back(omega16(static_cast<uint16_t>(n / 2u)));     // overlapping coset
            }

            for (uint16_t eval_shift : shifts) {
                std::vector<uint32_t> ker_hat(n);
                build_locator_fwht_kernel_gf16(n, eval_shift, ker_hat.data());

                for (int pat = 0; pat < 3; ++pat) {
                    std::vector<uint8_t> mask(n, 0u);
                    std::vector<uint16_t> roots;
                    if (pat == 0) {
                        // empty
                    } else if (pat == 1) {
                        mask[0] = 1u;
                        roots.push_back(omega16(0u));
                        if (n > 1u) {
                            mask[n - 1u] = 1u;
                            roots.push_back(omega16(static_cast<uint16_t>(n - 1u)));
                        }
                    } else {
                        const uint32_t stride = (n > 512u) ? 7u : 2u;
                        for (size_t i = 0u; i < n; ++i) {
                            if ((rng.next_u32() % stride) == 0u) {
                                mask[i] = 1u;
                                roots.push_back(omega16(static_cast<uint16_t>(i)));
                            }
                        }
                    }

                    std::vector<uint16_t> out_direct(n), out_pre(n);
                    std::vector<uint32_t> scr2(2u * n), scr1(n);
                    eval_locator_gf16_fwht(mask.data(), n, eval_shift, out_direct.data(), scr2.data());
                    eval_locator_gf16_fwht_precomputed(mask.data(), n, ker_hat.data(), out_pre.data(), scr1.data());
                    REQUIRE(out_direct == out_pre);

                    // Brute-force verify all points for n <= 512, and 256 deterministic points for n > 512.
                    const size_t step = (n <= 512u) ? 1u : (n / 256u);
                    for (size_t m = 0u; m < n; m += step) {
                        const uint16_t xm = static_cast<uint16_t>(eval_shift ^ omega16(static_cast<uint16_t>(m)));
                        uint16_t expected = 1u;
                        for (uint16_t r : roots) {
                            const uint16_t diff = static_cast<uint16_t>(xm ^ r);
                            if (diff != 0u) {
                                expected = gf16_mul_log(expected, diff);
                            }
                        }
                        REQUIRE(out_direct[m] == expected);
                    }
                }
            }
        }

        // Full 65,536-point GF(2^16) FWHT locator sanity + sampled brute-force verification
        {
            constexpr size_t kN = 65536u;
            std::vector<uint8_t> mask(kN, 0u);
            std::vector<uint16_t> roots;
            for (size_t i = 0u; i < kN; i += 257u) {
                mask[i] = 1u;
            }
            mask[0] = 1u;
            mask[65535] = 1u;
            for (size_t i = 0u; i < kN; ++i) {
                if (mask[i] != 0u) {
                    roots.push_back(omega16(static_cast<uint16_t>(i)));
                }
            }

            std::vector<uint16_t> out(kN);
            std::vector<uint32_t> scr(2u * kN);
            const uint16_t shift = omega16(12345u);
            eval_locator_gf16_fwht(mask.data(), kN, shift, out.data(), scr.data());

            for (size_t probe = 0u; probe < 128u; ++probe) {
                const size_t m = (probe == 0u) ? 0u : ((probe == 1u) ? 65535u : ((probe * 509u) & 65535u));
                const uint16_t xm = static_cast<uint16_t>(shift ^ omega16(static_cast<uint16_t>(m)));
                uint16_t expected = 1u;
                for (uint16_t r : roots) {
                    const uint16_t diff = static_cast<uint16_t>(xm ^ r);
                    if (diff != 0u) {
                        expected = gf16_mul_log(expected, diff);
                    }
                }
                REQUIRE(out[m] == expected);
            }
        }
    }

    std::printf("[PASS] End-around-carry FWHT mod 255 & mod 65535 (Scalar vs AVX2 vs brute-force L/L' + shifts)\n");
}

// ============================================================================
// Test 5: CPUID Dispatch Override, Aligned Workspace Arena, and ThreadPool
// ============================================================================
void test_dispatch_workspace_and_thread_pool() {
    using namespace serval;

    // --- CPUID dispatch override ---
    clear_forced_isa();
    REQUIRE(!has_forced_isa());
    const IsaLevel host_isa = supported_isa();
    REQUIRE(active_isa() == host_isa);
    REQUIRE(isa_supported(IsaLevel::Scalar));

    REQUIRE(set_forced_isa(IsaLevel::Scalar));
    REQUIRE(has_forced_isa());
    REQUIRE(active_isa() == IsaLevel::Scalar);

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };
    for (IsaLevel lvl : all_isas) {
        if (isa_supported(lvl)) {
            REQUIRE(set_forced_isa(lvl));
            REQUIRE(active_isa() == lvl);
            REQUIRE(std::strcmp(isa_name(lvl), isa_level_name(lvl)) == 0);
        } else {
            REQUIRE(!set_forced_isa(lvl));
        }
    }
    REQUIRE(set_forced_isa(IsaLevel::Scalar));
    REQUIRE(active_isa() == IsaLevel::Scalar);

    {
        ScopedIsaOverride s1(IsaLevel::Scalar);
        REQUIRE(active_isa() == IsaLevel::Scalar);
        if (isa_supported(IsaLevel::Avx2)) {
            ScopedIsaOverride s2(IsaLevel::Avx2);
            REQUIRE(active_isa() == IsaLevel::Avx2);
        }
        REQUIRE(active_isa() == IsaLevel::Scalar);
    }
    clear_forced_isa();
    REQUIRE(!has_forced_isa());
    REQUIRE(active_isa() == host_isa);

    // --- Workspace 64B alignment, Scope rewind, zero hot-loop heap allocations ---
    Workspace ws;
    REQUIRE(ws.empty());
    REQUIRE(ws.reserve(16384u));
    REQUIRE(ws.heap_allocations() == 1u);
    REQUIRE(is_aligned(ws.data(), 64u));

    const uint64_t allocs_after_reserve = ws.heap_allocations();
    for (int iter = 0; iter < 1000; ++iter) {
        Workspace::Scope scope(ws);
        uint8_t* a = ws.alloc_zeroed(137u, 64u);
        uint32_t* b = ws.alloc<uint32_t>(512u, 64u);
        auto sp = ws.alloc_span<uint16_t>(257u, 32u);
        REQUIRE(a != nullptr && is_aligned(a, 64u));
        REQUIRE(b != nullptr && is_aligned(b, 64u));
        REQUIRE(sp.data() != nullptr && sp.size() == 257u && is_aligned(sp.data(), 32u));
        // Reserve while live allocations exist must fail safely without dangling pointers.
        REQUIRE(!ws.reserve(ws.capacity() * 2u));
        // Zero check
        REQUIRE(a[0] == 0u && a[136] == 0u);
        a[0] = 0xAAu;
    }
    REQUIRE(ws.used() == 0u);
    REQUIRE(ws.heap_allocations() == allocs_after_reserve);
    REQUIRE(ws.high_water_mark() > 0u);
    // Growing when used == 0 succeeds cleanly.
    REQUIRE(ws.reserve(65536u));
    REQUIRE(ws.heap_allocations() == allocs_after_reserve + 1u);

    // External non-owning workspace, over-alignment, overflow, exhausted external & stale mark
    alignas(64) std::array<uint8_t, 4096> stack_buf{};
    Workspace ext = Workspace::from_external(stack_buf.data() + 7u, stack_buf.size() - 7u);
    REQUIRE(ext.is_external());
    REQUIRE(is_aligned(ext.data(), 64u));
    void* over_aligned = ext.alloc_bytes(128u, 256u);
    REQUIRE(over_aligned != nullptr && is_aligned(over_aligned, 256u));
    REQUIRE(ext.alloc_bytes(std::numeric_limits<size_t>::max(), 64u) == nullptr);
    REQUIRE(!ext.reserve(8192u));

    // Alignment-exhausted external workspace must stay external and refuse heap fallback!
    Workspace ext_tiny = Workspace::from_external(stack_buf.data() + 1u, 10u);
    REQUIRE(ext_tiny.is_external());
    REQUIRE(ext_tiny.capacity() == 0u);
    REQUIRE(!ext_tiny.reserve(128u));
    REQUIRE(ext_tiny.heap_allocations() == 0u);

    // Stale mark safety across release() / reserve() / reset() / clear() / move-assign
    {
        // Each stale mark has offset < current used(), so only the generation check can reject it.
        Workspace st_ws(512u);
        REQUIRE(st_ws.alloc_bytes(64u) != nullptr);
        const Workspace::Mark stale_release = st_ws.mark();
        st_ws.release();
        REQUIRE(st_ws.reserve(1024u));
        REQUIRE(st_ws.mark().generation != stale_release.generation);
        REQUIRE(st_ws.alloc_bytes(128u) != nullptr);
        REQUIRE(st_ws.used() > stale_release.offset);
        st_ws.rewind(stale_release);
        REQUIRE(st_ws.used() == 128u);  // stale mark ignored after release/reserve

        const Workspace::Mark stale_reset = st_ws.mark();
        st_ws.reset();
        REQUIRE(st_ws.mark().generation != stale_reset.generation);
        REQUIRE(st_ws.alloc_bytes(192u) != nullptr);
        REQUIRE(st_ws.alloc_bytes(64u) != nullptr);
        REQUIRE(st_ws.used() > stale_reset.offset);
        st_ws.rewind(stale_reset);
        REQUIRE(st_ws.used() == 256u);  // stale mark ignored after reset()

        const Workspace::Mark stale_clear = st_ws.mark();
        st_ws.clear();
        REQUIRE(st_ws.mark().generation != stale_clear.generation);
        REQUIRE(st_ws.alloc_bytes(320u) != nullptr);
        REQUIRE(st_ws.used() > stale_clear.offset);
        st_ws.rewind(stale_clear);
        REQUIRE(st_ws.used() == 320u);  // stale mark ignored after clear()

        Workspace src_ws(1024u);
        REQUIRE(src_ws.alloc_bytes(128u) != nullptr);
        const Workspace::Mark dst_old_mark = st_ws.mark();  // offset 320
        st_ws = std::move(src_ws);
        REQUIRE(st_ws.mark().generation != dst_old_mark.generation);
        REQUIRE(st_ws.alloc_bytes(256u) != nullptr);
        const size_t used_before = st_ws.used();
        REQUIRE(used_before > dst_old_mark.offset);
        st_ws.rewind(dst_old_mark);
        REQUIRE(st_ws.used() == used_before);  // old dst mark cannot match moved-in generation
    }

    // Typed value-initialization in Workspace::alloc_zeroed<T> AND uninitialized Workspace::alloc_uninit<T>
    {
        struct NonZeroInitPod {
            uint32_t a = 0x12345678u;
            uint32_t b = 0u;
        };
        static_assert(std::is_trivially_copyable_v<NonZeroInitPod>);
        Workspace init_ws(4096u);
        std::memset(init_ws.data(), 0xCC, init_ws.capacity());
        NonZeroInitPod* arr = init_ws.alloc_zeroed<NonZeroInitPod>(8u);
        REQUIRE(arr != nullptr);
        for (size_t i = 0u; i < 8u; ++i) {
            REQUIRE(arr[i].a == 0x12345678u);
            REQUIRE(arr[i].b == 0u);
        }

        // alloc_uninit<T> starts T[count] lifetime via trivial default-init with zero runtime writes!
        struct TrivialPod {
            uint32_t a;
            uint32_t b;
        };
        struct NonTrivialDefault {
            NonTrivialDefault() noexcept : x(0u) {}
            NonTrivialDefault(const NonTrivialDefault&) = delete;
            NonTrivialDefault& operator=(const NonTrivialDefault&) = default;
            ~NonTrivialDefault() = default;
            uint32_t x;
        };
        static_assert(std::is_trivially_default_constructible_v<TrivialPod> &&
                      std::is_trivially_destructible_v<TrivialPod>);
        // The API constraint itself (not just the fixture trait) must reject NonTrivialDefault.
        static_assert(kCanAllocUninit<TrivialPod>);
        static_assert(kCanAllocUninit<uint64_t>);
        static_assert(!kCanAllocUninit<NonTrivialDefault>);
        static_assert(!kCanAllocUninit<NonZeroInitPod>);
        static_assert(!kCanAllocUninit<const uint32_t>);  // cannot default-initialize const scalars
        struct EmptyTag {};
        static_assert(kCanAllocUninit<EmptyTag>);
        static_assert(!kCanAllocUninit<const EmptyTag>);  // const element arrays are never writable
        init_ws.reset();
        TrivialPod* raw_arr = init_ws.alloc_uninit<TrivialPod>(8u);
        REQUIRE(raw_arr != nullptr);
        // Write every field before its first read (no indeterminate-value evaluation).
        for (size_t i = 0u; i < 8u; ++i) {
            raw_arr[i].a = static_cast<uint32_t>(i + 1u);
            raw_arr[i].b = static_cast<uint32_t>(i + 100u);
        }
        for (size_t i = 0u; i < 8u; ++i) {
            REQUIRE(raw_arr[i].a == static_cast<uint32_t>(i + 1u));
            REQUIRE(raw_arr[i].b == static_cast<uint32_t>(i + 100u));
        }
        REQUIRE(init_ws.alloc_uninit<TrivialPod>(0u) == nullptr);
        REQUIRE(init_ws.alloc_uninit<TrivialPod>(std::numeric_limits<size_t>::max()) == nullptr);

        // Non-power-of-two alignment rejection (< alignof(T) and > alignof(T)), plus alignment == 0 clamping.
        REQUIRE(init_ws.alloc<uint64_t>(1u, 3u) == nullptr);
        REQUIRE(init_ws.alloc<uint64_t>(1u, 6u) == nullptr);
        REQUIRE(init_ws.alloc<uint64_t>(1u, 12u) == nullptr);
        REQUIRE(init_ws.alloc_zeroed<uint64_t>(1u, 3u) == nullptr);
        REQUIRE(init_ws.alloc_zeroed<uint64_t>(1u, 6u) == nullptr);
        REQUIRE(init_ws.alloc_uninit<uint64_t>(1u, 3u) == nullptr);
        REQUIRE(init_ws.alloc_uninit<uint64_t>(1u, 6u) == nullptr);
        REQUIRE(aligned_alloc_bytes(64u, 3u) == nullptr);
        REQUIRE(aligned_alloc_bytes(64u, 6u) == nullptr);

        uint64_t* a0 = init_ws.alloc<uint64_t>(1u, 0u);
        uint64_t* z0 = init_ws.alloc_zeroed<uint64_t>(1u, 0u);
        uint64_t* u0 = init_ws.alloc_uninit<uint64_t>(1u, 0u);
        void* raw0 = aligned_alloc_bytes(64u, 0u);
        REQUIRE(a0 != nullptr && (reinterpret_cast<uintptr_t>(a0) % alignof(uint64_t)) == 0u);
        REQUIRE(z0 != nullptr && (reinterpret_cast<uintptr_t>(z0) % alignof(uint64_t)) == 0u && *z0 == 0u);
        REQUIRE(u0 != nullptr && (reinterpret_cast<uintptr_t>(u0) % alignof(uint64_t)) == 0u);
        *u0 = 0xDEADBEEFCAFEBABEull;
        REQUIRE(*u0 == 0xDEADBEEFCAFEBABEull);
        REQUIRE(raw0 != nullptr && (reinterpret_cast<uintptr_t>(raw0) % sizeof(void*)) == 0u);
        aligned_free_bytes(raw0);
    }

    // Workspace::reserve() & ensure() observable behavior (dirty fit/grow/fail, stale marks, ensure(0))
    {
        Workspace empty_ws;
        REQUIRE(empty_ws.ensure(0u));
        REQUIRE(empty_ws.capacity() == 0u && empty_ws.used() == 0u && empty_ws.heap_allocations() == 0u);

        Workspace ens_ws(1024u);
        const uint64_t allocs0 = ens_ws.heap_allocations();
        uint8_t* const base0 = ens_ws.data();
        const size_t cap0 = ens_ws.capacity();
        REQUIRE(ens_ws.alloc_bytes(256u) != nullptr);
        REQUIRE(ens_ws.used() == 256u);
        // reserve() with live allocations succeeds when capacity suffices, fails when growth is required.
        REQUIRE(ens_ws.reserve(cap0));
        REQUIRE(ens_ws.used() == 256u && ens_ws.data() == base0);
        REQUIRE(!ens_ws.reserve(cap0 + 4096u));
        REQUIRE(ens_ws.used() == 256u && ens_ws.data() == base0);

        // ensure(0) on dirty arena resets cursor & bumps generation without reallocating.
        const Workspace::Mark dirty_mark0 = ens_ws.mark();
        REQUIRE(ens_ws.ensure(0u));
        REQUIRE(ens_ws.used() == 0u && ens_ws.data() == base0 && ens_ws.capacity() == cap0 &&
                ens_ws.heap_allocations() == allocs0);
        REQUIRE(ens_ws.mark().generation != dirty_mark0.generation);
        REQUIRE(ens_ws.alloc_bytes(64u) != nullptr);
        ens_ws.rewind(dirty_mark0);
        REQUIRE(ens_ws.used() == 64u);

        // Same/smaller capacity: rewinds used() to 0 with 0 reallocations!
        REQUIRE(ens_ws.ensure(512u));
        REQUIRE(ens_ws.used() == 0u);
        REQUIRE(ens_ws.heap_allocations() == allocs0);
        // Larger capacity even after live allocations: rewinds and grows!
        REQUIRE(ens_ws.alloc_bytes(128u) != nullptr);
        REQUIRE(ens_ws.ensure(4096u));
        REQUIRE(ens_ws.used() == 0u);
        REQUIRE(ens_ws.capacity() >= 4096u);
        REQUIRE(ens_ws.heap_allocations() == allocs0 + 1u);

        // Dirty owned ensure(SIZE_MAX) failure: preserves base/cap/allocs, resets cursor, invalidates old mark.
        uint8_t* const base1 = ens_ws.data();
        const size_t cap1 = ens_ws.capacity();
        const uint64_t allocs1 = ens_ws.heap_allocations();
        REQUIRE(ens_ws.alloc_bytes(192u) != nullptr);
        const Workspace::Mark dirty_mark1 = ens_ws.mark();
        REQUIRE(!ens_ws.ensure(std::numeric_limits<size_t>::max()));
        REQUIRE(ens_ws.data() == base1 && ens_ws.capacity() == cap1 &&
                ens_ws.heap_allocations() == allocs1 && ens_ws.used() == 0u);
        REQUIRE(ens_ws.mark().generation != dirty_mark1.generation);
        REQUIRE(ens_ws.alloc_bytes(64u) != nullptr);
        ens_ws.rewind(dirty_mark1);
        REQUIRE(ens_ws.used() == 64u);

        // External buffer: dirty ensure within capacity succeeds; dirty ensure above capacity fails
        // while preserving base/cap/allocs, resetting cursor to 0, and invalidating prior marks.
        alignas(64) std::array<uint8_t, 512> ext_buf{};
        Workspace ext_ens = Workspace::from_external(ext_buf.data(), ext_buf.size());
        uint8_t* const ext_base = ext_ens.data();
        const size_t ext_cap = ext_ens.capacity();
        REQUIRE(ext_ens.alloc_bytes(64u) != nullptr);
        REQUIRE(ext_ens.ensure(256u));
        REQUIRE(ext_ens.used() == 0u && ext_ens.data() == ext_base);
        REQUIRE(ext_ens.alloc_bytes(128u) != nullptr);
        const Workspace::Mark ext_mark = ext_ens.mark();
        REQUIRE(!ext_ens.ensure(2048u));
        REQUIRE(ext_ens.data() == ext_base && ext_ens.capacity() == ext_cap &&
                ext_ens.heap_allocations() == 0u && ext_ens.used() == 0u);
        REQUIRE(ext_ens.mark().generation != ext_mark.generation);
        REQUIRE(ext_ens.alloc_bytes(64u) != nullptr);
        ext_ens.rewind(ext_mark);
        REQUIRE(ext_ens.used() == 64u);
    }

    // Best-effort Linux 2 MiB THP alignment & whole-2-MiB prefix advice (observed via test hooks),
    // forced preferred-alignment fallback, and forced OOM on a valid dirty-arena growth request.
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    {
        constexpr size_t kHugePage = size_t{2u} << 20u;
        using serval::detail::AlignedAllocTestHooks;
        using serval::detail::set_aligned_alloc_test_hooks;
        const size_t sizes[3] = {kHugePage - 64u, kHugePage, kHugePage + 1u};
        for (size_t req : sizes) {
            g_advise_calls = 0u;
            g_advise_len = 0u;
            g_advise_ptr = nullptr;
            set_aligned_alloc_test_hooks(AlignedAllocTestHooks{nullptr, &record_advise_hook});
            Workspace thp_ws(req);
            set_aligned_alloc_test_hooks(AlignedAllocTestHooks{});
            REQUIRE(thp_ws.data() != nullptr);
            REQUIRE(thp_ws.capacity() == align_up(req, kWorkspaceAlignment));
            REQUIRE((reinterpret_cast<uintptr_t>(thp_ws.data()) % kWorkspaceAlignment) == 0u);
            thp_ws.data()[0] = 0x5Au;
            thp_ws.data()[thp_ws.capacity() - 1u] = 0xA5u;
            REQUIRE(thp_ws.data()[0] == 0x5Au && thp_ws.data()[thp_ws.capacity() - 1u] == 0xA5u);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
            if (req < kHugePage) {
                REQUIRE(g_advise_calls == 0u);  // no THP advice below 2 MiB
            } else {
                // Preferred 2 MiB alignment succeeded on this host: exactly one advice of
                // the whole-2-MiB prefix (2 MiB for both 2 MiB and 2 MiB + 1 B requests).
                REQUIRE(g_advise_calls == 1u);
                REQUIRE(g_advise_len == kHugePage);
                REQUIRE(g_advise_ptr == thp_ws.data());
                REQUIRE((reinterpret_cast<uintptr_t>(thp_ws.data()) % kHugePage) == 0u);
            }

            // Force the preferred 2 MiB-aligned attempt to fail: 64B fallback, no advice.
            // The attempted alignment sequence must be exactly [2 MiB, 64 B] for eligible sizes
            // and [64 B] below 2 MiB.
            g_advise_calls = 0u;
            g_attempt_count = 0u;
            set_aligned_alloc_test_hooks(AlignedAllocTestHooks{&fail_huge_align_hook, &record_advise_hook});
            void* fb = aligned_alloc_bytes(req, kWorkspaceAlignment);
            set_aligned_alloc_test_hooks(AlignedAllocTestHooks{});
            REQUIRE(fb != nullptr);
            REQUIRE((reinterpret_cast<uintptr_t>(fb) % kWorkspaceAlignment) == 0u);
            REQUIRE(g_advise_calls == 0u);
            if (req < kHugePage) {
                REQUIRE(g_attempt_count == 1u && g_attempt_align[0] == kWorkspaceAlignment);
            } else {
                REQUIRE(g_attempt_count == 2u);
                REQUIRE(g_attempt_align[0] == kHugePage && g_attempt_align[1] == kWorkspaceAlignment);
            }
            static_cast<uint8_t*>(fb)[req - 1u] = 0x11u;
            aligned_free_bytes(fb);
#endif
        }

        // Forced OOM on a valid dirty-arena growth request: ensure() returns false, preserves the
        // old base/capacity/allocation count, resets the cursor, and invalidates prior marks.
        Workspace oom_ws(4096u);
        uint8_t* const oom_base = oom_ws.data();
        const size_t oom_cap = oom_ws.capacity();
        const uint64_t oom_allocs = oom_ws.heap_allocations();
        REQUIRE(oom_ws.alloc_bytes(1024u) != nullptr);
        const Workspace::Mark oom_mark = oom_ws.mark();
        set_aligned_alloc_test_hooks(AlignedAllocTestHooks{&fail_all_hook, nullptr});
        const bool oom_ok = oom_ws.ensure(65536u);
        set_aligned_alloc_test_hooks(AlignedAllocTestHooks{});
        REQUIRE(!oom_ok);
        REQUIRE(oom_ws.data() == oom_base && oom_ws.capacity() == oom_cap &&
                oom_ws.heap_allocations() == oom_allocs && oom_ws.used() == 0u);
        REQUIRE(oom_ws.mark().generation != oom_mark.generation);
        REQUIRE(oom_ws.alloc_bytes(2048u) != nullptr);
        oom_ws.rewind(oom_mark);
        REQUIRE(oom_ws.used() == 2048u);
        // Hooks removed: the same growth now succeeds.
        REQUIRE(oom_ws.ensure(65536u));
        REQUIRE(oom_ws.capacity() >= 65536u && oom_ws.heap_allocations() == oom_allocs + 1u);
    }
#endif

    // Library version constants, CMake metadata drift check, & optional C ABI header parity
    static_assert(kVersionMajor == 0u && kVersionMinor == 1u && kVersionPatch == 0u);
#ifdef CHEETAH_RATELESS_CMAKE_VERSION_MAJOR
    static_assert(kVersionMajor == CHEETAH_RATELESS_CMAKE_VERSION_MAJOR);
    static_assert(kVersionMinor == CHEETAH_RATELESS_CMAKE_VERSION_MINOR);
    static_assert(kVersionPatch == CHEETAH_RATELESS_CMAKE_VERSION_PATCH);
    REQUIRE(std::strcmp(version_string(), CHEETAH_RATELESS_CMAKE_VERSION_STR) == 0);
#endif
#if CHEETAH_TEST_HAS_SERVAL_C_H
    static_assert(kVersionMajor == SERVAL_VERSION_MAJOR);
    static_assert(kVersionMinor == SERVAL_VERSION_MINOR);
    static_assert(kVersionPatch == SERVAL_VERSION_PATCH);
#endif
    REQUIRE(std::strcmp(version_string(), "0.1.0") == 0);
    REQUIRE(serval::kVersionMajor == kVersionMajor);
    REQUIRE(serval::kVersionMinor == kVersionMinor);
    REQUIRE(serval::kVersionPatch == kVersionPatch);
    REQUIRE(std::strcmp(serval::version_string(), "0.1.0") == 0);

    // Overflow & UB boundary guards in types.hpp / tower.hpp
    REQUIRE(next_pow2(0x80000001u) == 0u);
    REQUIRE(next_pow2(0xFFFFFFFFu) == 0u);
    REQUIRE(gf32_byte(0x12345678u, 4u) == 0u);
    REQUIRE(quarter_plane_bytes(std::numeric_limits<size_t>::max()) ==
            (std::numeric_limits<size_t>::max() >> 2u) + 1u);
    REQUIRE(align_up(std::numeric_limits<size_t>::max(), 64u) == 0u);
    REQUIRE(!is_aligned(stack_buf.data(), 0u));
    REQUIRE(!is_aligned(stack_buf.data(), 3u));

    // --- ThreadPool scaling (including 64 threads & PhysicalFirst pinning) ---
    const std::array<uint32_t, 4> thread_counts = {1u, 4u, 16u, 64u};
    for (uint32_t nt : thread_counts) {
        const AffinityPolicy pol = (nt == 64u) ? AffinityPolicy::PhysicalFirst : AffinityPolicy::None;
        ThreadPool pool(nt, pol);
        REQUIRE(pool.num_threads() == nt);

        constexpr size_t kItems = 10000u;
        std::vector<uint64_t> out(kItems, 0u);
        std::vector<std::atomic<uint32_t>> worker_hits(nt);
        for (uint32_t w = 0u; w < nt; ++w) {
            worker_hits[w].store(0u, std::memory_order_relaxed);
        }

        const ParallelForFn pfor = pool.parallel_for_fn();
        REQUIRE(pfor.num_threads == nt);
        pfor.run(kItems, [&](uint32_t wid, size_t b, size_t e) noexcept {
            REQUIRE(wid < nt);
            worker_hits[wid].fetch_add(1u, std::memory_order_relaxed);
            for (size_t i = b; i < e; ++i) {
                out[i] = static_cast<uint64_t>(i) * 3ull + 7ull;
            }
        });

        for (size_t i = 0u; i < kItems; ++i) {
            REQUIRE(out[i] == static_cast<uint64_t>(i) * 3ull + 7ull);
        }
        uint32_t total_hits = 0u;
        for (uint32_t w = 0u; w < nt; ++w) {
            total_hits += worker_hits[w].load(std::memory_order_relaxed);
        }
        REQUIRE(total_hits == nt);

        // Stress rapid back-to-back dispatches (Dekker wake/join verification)
        if (nt == 16u) {
            std::atomic<uint64_t> sum{0u};
            for (uint32_t iter = 0u; iter < 500u; ++iter) {
                pfor.run(size_t{64u}, [&](size_t b, size_t e) noexcept {
                    uint64_t local = 0u;
                    for (size_t i = b; i < e; ++i) {
                        local += static_cast<uint64_t>(i + 1u);
                    }
                    sum.fetch_add(local, std::memory_order_relaxed);
                });
            }
            REQUIRE(sum.load(std::memory_order_relaxed) == 500ull * (64ull * 65ull / 2ull));

            // Free-function callback check on ParallelForFn::run
            g_free_fn_acc.store(0u, std::memory_order_relaxed);
            pfor.run(size_t{200u}, test_free_parallel_fn);
            REQUIRE(g_free_fn_acc.load(std::memory_order_relaxed) == (200ull * 201ull / 2ull));
        }
    }

    // Verify the cheetah_rateless:: (and, when enabled, legacy cheetah::) aliases agree at runtime
#if !defined(CHEETAH_RS_H) && !defined(SERVAL_NO_CHEETAH_ALIAS)
    REQUIRE(cheetah::active_isa() == serval::active_isa());
#endif
    REQUIRE(cheetah_rateless::active_isa() == serval::active_isa());
    REQUIRE(serval::alias_free_row_stride(16384u) == 16448u);

    std::printf("[PASS] CPUID dispatch override (host=%s), Workspace arena (0 hot allocs), ThreadPool (1..64T)\n",
                isa_level_name(host_isa));
}

}  // namespace

int main() {
    // Must execute first before any serial test warms gf16_log_exp_tables().
    test_gf16_tables_concurrent_first_init();
    test_cantor_basis_and_vanishing_polys();
    test_subfield_collapse_identities();
    test_field_axioms_and_tables();
    test_fwht_and_locators();
    test_dispatch_workspace_and_thread_pool();
    std::printf("ALL TESTS PASSED (%llu assertions verified).\n",
                static_cast<unsigned long long>(g_checks.load(std::memory_order_relaxed)));
    return 0;
}
