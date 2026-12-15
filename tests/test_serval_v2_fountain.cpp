// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Comprehensive Wave-1 S-4a (Serval v2 Mode-1 Fountain PC6/PC5) unit, witness,
// differential-ISA, workspace-ceiling, and C99 ABI contract test suite.

#include "serval/serval_c.h"
#if !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)
#include "internal/v2_fountain/v2_fountain_internal.hpp"
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
# define SERVAL_V2_TEST_UNDER_SANITIZER 1
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
     __has_feature(memory_sanitizer)
#  define SERVAL_V2_TEST_UNDER_SANITIZER 1
# else
#  define SERVAL_V2_TEST_UNDER_SANITIZER 0
# endif
#else
# define SERVAL_V2_TEST_UNDER_SANITIZER 0
#endif

#if (defined(__linux__) || defined(__APPLE__)) && !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)
# include <pthread.h>
#endif

namespace {

uint64_t g_checks = 0u;

#define REQUIRE(cond)                                                                          \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond);             \
            std::abort();                                                                      \
        }                                                                                      \
    } while (0)

struct AlignedBuf {
    std::vector<uint8_t> raw;
    uint8_t* ptr = nullptr;
    size_t   len = 0u;

    void resize(size_t bytes, uint8_t fill = 0u) {
        len = bytes;
        raw.assign(bytes + 128u, fill);
        uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        uintptr_t a = (p + 63u) & ~uintptr_t{63u};
        ptr = reinterpret_cast<uint8_t*>(a);
    }
};

// Simple deterministic PRNG for test payload / matrix generation (SplitMix64).
struct TestRng {
    uint64_t state;
    explicit TestRng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() noexcept {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }
    uint64_t bits(uint32_t b) noexcept {
        if (b >= 64u) return next_u64();
        return next_u64() & ((uint64_t{1u} << b) - 1u);
    }
};

// CPython-exact MT19937 for reproducing check.py:390 trial packet IDs bit-for-bit.
struct TestPyMt {
    static constexpr uint32_t N = 624u;
    static constexpr uint32_t M = 397u;
    uint32_t mt[N];
    uint32_t idx = N;

    explicit TestPyMt(uint32_t seed) noexcept {
        mt[0] = 19650218u;
        for (uint32_t i = 1u; i < N; ++i) {
            mt[i] = 1812433253u * (mt[i - 1u] ^ (mt[i - 1u] >> 30u)) + i;
        }
        uint32_t i = 1u, j = 0u;
        for (uint32_t k = N; k > 0u; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1u] ^ (mt[i - 1u] >> 30u)) * 1664525u)) + seed + j;
            if (++i >= N) { mt[0] = mt[N - 1u]; i = 1u; }
            if (++j >= 1u) j = 0u;
        }
        for (uint32_t k = N - 1u; k > 0u; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1u] ^ (mt[i - 1u] >> 30u)) * 1566083941u)) - i;
            if (++i >= N) { mt[0] = mt[N - 1u]; i = 1u; }
        }
        mt[0] = 0x80000000u;
    }

    uint32_t next_u32() noexcept {
        if (idx >= N) {
            for (uint32_t kk = 0u; kk < N - M; ++kk) {
                uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1u] & 0x7FFFFFFFu);
                mt[kk] = mt[kk + M] ^ (y >> 1u) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
            }
            for (uint32_t kk = N - M; kk < N - 1u; ++kk) {
                uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1u] & 0x7FFFFFFFu);
                mt[kk] = mt[kk + M - N] ^ (y >> 1u) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
            }
            uint32_t y = (mt[N - 1u] & 0x80000000u) | (mt[0] & 0x7FFFFFFFu);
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

    double random_f64() noexcept {
        const uint32_t a = next_u32() >> 5u;
        const uint32_t b = next_u32() >> 6u;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) * (1.0 / 9007199254740992.0);
    }
};

std::vector<uint32_t> generate_check_py_trial_ids(uint32_t k, uint32_t loss_pct, uint32_t trial) {
    TestPyMt rng(k * 1024u + loss_pct * 1000003u + trial);
    const double log_p = std::log(static_cast<double>(loss_pct) / 100.0);
    std::vector<uint32_t> ids;
    ids.reserve(k + 2u);
    int64_t cur = -1;
    for (uint32_t t = 0u; t < k + 2u; ++t) {
        const double r = rng.random_f64();
        const int64_t step = 1 + static_cast<int64_t>(std::log1p(-r) / log_p);
        cur += step;
        ids.push_back(static_cast<uint32_t>(cur));
    }
    return ids;
}

std::vector<uint32_t> host_test_isas() {
    std::vector<uint32_t> isas;
    isas.push_back(SERVAL_ISA_SCALAR);
    if (serval_isa_supported(SERVAL_ISA_AVX2) != 0) {
        isas.push_back(SERVAL_ISA_AVX2);
    }
    if (serval_isa_supported(SERVAL_ISA_AVX2_GFNI) != 0) {
        isas.push_back(SERVAL_ISA_AVX2_GFNI);
    }
    if (serval_isa_supported(SERVAL_ISA_AVX512) != 0) {
        isas.push_back(SERVAL_ISA_AVX512);
    }
    if (serval_isa_supported(SERVAL_ISA_AVX512_GFNI) != 0) {
        isas.push_back(SERVAL_ISA_AVX512_GFNI);
    }
    return isas;
}

#if !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)

// ============================================================================
// [Test 1] Permanent PRF, HKDF+SipHash Retry-1, SHAKE128 a+j & Precode CSR KATs
// ============================================================================

void test_1_prf_and_precode_kats() {
    using namespace serval::v2::fountain;
    std::printf("[Test 1] Permanent PRF KATs (SipHash raw, HKDF retry-1, SHAKE128 a+j, CSR max weights)...\n");

    // 1a. Raw SipHash-2-4 KAT: key = 00..0f, msg = 0x0706050403020100 -> 0x93f5f5799a932462
    const uint64_t raw_k0 = 0x0706050403020100ULL;
    const uint64_t raw_k1 = 0x0f0e0d0c0b0a0908ULL;
    const uint64_t raw_h  = siphash24_u64(raw_k0, raw_k1, 0x0706050403020100ULL);
    REQUIRE(raw_h == 0x93f5f5799a932462ULL);

    // Also verify byte-oriented siphash24_bytes agrees on 8-byte LE input
    uint8_t msg8[8] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07};
    REQUIRE(siphash24_bytes(raw_k0, raw_k1, msg8, 8u) == 0x93f5f5799a932462ULL);

    // 1b. Permanent HKDF-SHA256 + 16-attempt fixed-selector retry-1 KAT (RECONCILED_SPEC.md §4.3.1):
    //     code_seed = 00..1f, profile = 3 (BLOCK_PC), K = 1024, epoch = 1, attempt = 0, id = 1235
    //     -> retry 0 sel = 26 rejects, retry 1 ignores raw & 31 == 15 and accepts [4, 346, 877, 788, 1031, 91]
    Options opts{};
    REQUIRE(pc_config_default_internal(&opts, kProfileBlockPc) == kStatusOk);
    opts.k = 1024u;
    opts.session_epoch = 1u;
    opts.attempt = 0u;
    for (uint32_t i = 0u; i < 32u; ++i) opts.code_seed[i] = static_cast<uint8_t>(i);
    PcParams pm1024{};
    REQUIRE(get_pc_params(1024u, &pm1024));
    PcPrfKeys keys{};
    derive_pc_prf_keys(opts, &keys);
    uint16_t cols[6] = {};
    uint8_t deg = 0u;
    uint32_t retry_used = 99u;
    REQUIRE(sample_pc_support(pm1024, keys, 1235u, cols, &deg, &retry_used) == kStatusOk);
    REQUIRE(retry_used == 1u);
    REQUIRE(deg == 6u);
    const uint16_t expected_retry1[6] = {4u, 346u, 877u, 788u, 1031u, 91u};
    for (uint32_t i = 0u; i < 6u; ++i) {
        REQUIRE(cols[i] == expected_retry1[i]);
    }

    // 1c. Permanent SHAKE128 collision-substitution KATs (active AND permanent a+j segments!)
    opts.flags |= kFlagRefShake128;
    derive_pc_prf_keys(opts, &keys);
    // Active segment (K=1024, id=1175 -> sel=28 (6,0): [906, 882, 580, 390, 1038, 833])
    REQUIRE(sample_pc_support(pm1024, keys, 1175u, cols, &deg, &retry_used) == kStatusOk);
    REQUIRE(deg == 6u);
    const uint16_t expected_1175[6] = {906u, 882u, 580u, 390u, 1038u, 833u};
    for (uint32_t i = 0u; i < 6u; ++i) {
        REQUIRE(cols[i] == expected_1175[i]);
    }
    // Permanent segment a+j collision (K=1024, id=1038 -> [686, 149, 1106, 1122, 1107, 1143], 1040+103=1143)
    REQUIRE(sample_pc_support(pm1024, keys, 1038u, cols, &deg, &retry_used) == kStatusOk);
    REQUIRE(deg == 6u);
    const uint16_t expected_1038[6] = {686u, 149u, 1106u, 1122u, 1107u, 1143u};
    for (uint32_t i = 0u; i < 6u; ++i) {
        REQUIRE(cols[i] == expected_1038[i]);
    }
    // Permanent segment a+j collision (K=4096, id=4131 -> [3403, 1400, 4260, 4246, 4498], 4246+252=4498)
    {
        PcParams pm4096{};
        REQUIRE(get_pc_params(4096u, &pm4096));
        REQUIRE(sample_pc_support(pm4096, keys, 4131u, cols, &deg, &retry_used) == kStatusOk);
        REQUIRE(deg == 5u);
        const uint16_t expected_4131[5] = {3403u, 1400u, 4260u, 4246u, 4498u};
        for (uint32_t i = 0u; i < 5u; ++i) {
            REQUIRE(cols[i] == expected_4131[i]);
        }
    }

    // 1d. Dynamic precode CSR exact max row weights matching check.py:197-220 (36 @ row 3, 40 @ row 195, 46 @ row 1601)
    struct ExpectedCsr { uint32_t k, row, wt; };
    const ExpectedCsr csr_cases[3] = {
        {1024u,  3u,    36u},
        {4096u,  195u,  40u},
        {16384u, 1601u, 46u},
    };
    for (const auto& cc : csr_cases) {
        PcParams pm{};
        REQUIRE(get_pc_params(cc.k, &pm));
        Options ro{};
        REQUIRE(pc_config_default_internal(&ro, kProfileBlockPc) == kStatusOk);
        ro.k = cc.k;
        ro.flags |= kFlagRefShake128;
        PcPrfKeys rkeys{};
        derive_pc_prf_keys(ro, &rkeys);

        std::vector<uint32_t> pre_off(pm.s + 1u);
        std::vector<uint16_t> pre_cols(static_cast<size_t>(pm.c0 + pm.c1) * pm.n);
        std::vector<uint16_t> tag_l(pm.tag_dim == 2u ? pm.n : 1u);
        std::vector<uint8_t>  tag_t(pm.tag_dim == 3u ? 3u * pm.n : 1u);
        std::vector<Tag96>    tag_R(3u * pm.tag_m);
        AlignedBuf scr;
        scr.resize(build_pc_precode_scratch_bytes(pm));
        uint32_t nnz = 0u;
        REQUIRE(build_pc_precode_and_tags(
            pm, rkeys, pre_off.data(), pre_cols.data(), &nnz,
            tag_l.data(), tag_t.data(), tag_R.data(), scr.ptr, scr.len) == kStatusOk);
        REQUIRE(nnz == pre_off[pm.s]);

        uint32_t max_w = 0u;
        for (uint32_t r = 0u; r < pm.s; ++r) {
            const uint32_t w = pre_off[r + 1u] - pre_off[r];
            if (w > max_w) max_w = w;
        }
        const uint32_t observed_row_w = pre_off[cc.row + 1u] - pre_off[cc.row];
        REQUIRE(observed_row_w == cc.wt);
        REQUIRE(max_w == cc.wt);
    }

    // 1e. 32,768 production SipHash support samples per K in {1024, 4096, 16384}: distinct, valid ranges, 0 aborts
    for (uint32_t k_val : {1024u, 4096u, 16384u}) {
        PcParams pm{};
        REQUIRE(get_pc_params(k_val, &pm));
        Options po{};
        REQUIRE(pc_config_default_internal(&po, kProfileBlockPc) == kStatusOk);
        po.k = k_val;
        po.session_epoch = 42u;
        for (uint32_t i = 0u; i < 32u; ++i) po.code_seed[i] = static_cast<uint8_t>(0xA0u + i);
        PcPrfKeys pkeys{};
        derive_pc_prf_keys(po, &pkeys);

        uint32_t c_mix0 = 0u, c_mix1 = 0u, c_mix2 = 0u;
        for (uint32_t id = 0u; id < 32768u; ++id) {
            uint16_t c[6];
            uint8_t d = 0u;
            REQUIRE(sample_pc_support(pm, pkeys, id, c, &d) == kStatusOk);
            REQUIRE(d == 5u || d == 6u);
            uint32_t act = 0u, perm = 0u;
            for (uint32_t a = 0u; a < d; ++a) {
                REQUIRE(c[a] < pm.n);
                if (c[a] < pm.a) ++act; else ++perm;
                for (uint32_t b = a + 1u; b < d; ++b) {
                    REQUIRE(c[a] != c[b]);
                }
            }
            if (act == 2u) {
                REQUIRE(perm == (pm.k == 1024u ? 4u : 3u));
                ++c_mix0;
            } else if (act == 3u) {
                REQUIRE(perm == 2u);
                ++c_mix1;
            } else {
                REQUIRE(act == (pm.k == 1024u ? 6u : 5u) && perm == 0u);
                ++c_mix2;
            }
        }
        REQUIRE(c_mix0 + c_mix1 + c_mix2 == 32768u);
        REQUIRE(c_mix0 > 13000u && c_mix1 > 2000u && c_mix2 > 10000u);
    }
}

// ============================================================================
// [Test 2] GF(2^64) & Krylov Pencil Corpus (478 Full-Rank + 76 Rect Inconsistent)
// ============================================================================

void test_2_krylov_pencil_corpus() {
    using namespace serval::v2::fountain;
    std::printf("[Test 2] GF(2^64) & Krylov Pencil (478 full-rank + 76 rect inconsistent + adversarial)...\n");

    static_assert(sizeof(PencilSchedule) == 2432u, "PencilSchedule must be exact 2,432 bytes");
    REQUIRE(sizeof(PencilSchedule) == 2432u);

    // Verify GF(2^64) inverse on edge & random values
    TestRng rng(20260613ULL);
    REQUIRE(gf64_mul_scalar(1u, 1u) == 1u);
    REQUIRE(gf64_inv_scalar(1u) == 1u);
    REQUIRE(gf64_mul_scalar(2u, gf64_inv_scalar(2u)) == 1u);
    for (uint32_t i = 0u; i < 100u; ++i) {
        const uint64_t a = rng.next_u64() | 1u;
        const uint64_t inv = gf64_inv_scalar(a);
        REQUIRE(gf64_mul_scalar(a, inv) == 1u);
    }

    const auto isas = host_test_isas();
    AlignedBuf rhs_buf, x_true_buf, x_rec_buf, scratch_buf;
    rhs_buf.resize(48u * 64u);
    x_true_buf.resize(48u * 64u);
    x_rec_buf.resize(48u * 64u);
    scratch_buf.resize((2u * 48u + 2u) * 64u);

    auto eval_pencil_rhs = [&](const uint64_t A[48], const uint64_t B[48], uint32_t f,
                               const uint8_t* x_true, uint8_t* rhs_out) {
        for (uint32_t r = 0u; r < 48u; ++r) {
            uint64_t lane_acc[8] = {};
            for (uint32_t c = 0u; c < f; ++c) {
                const bool has_a = ((A[r] >> c) & 1u) != 0u;
                const bool has_b = ((B[r] >> c) & 1u) != 0u;
                if (!has_a && !has_b) continue;
                for (uint32_t l = 0u; l < 8u; ++l) {
                    uint64_t xv = 0u;
                    std::memcpy(&xv, x_true + c * 64u + l * 8u, 8u);
                    if (has_a) lane_acc[l] ^= xv;
                    if (has_b) lane_acc[l] ^= gf64_mul_scalar(2u, xv);
                }
            }
            std::memcpy(rhs_out + r * 64u, lane_acc, 64u);
        }
    };

    auto verify_pencil_case = [&](const uint64_t A[48], const uint64_t B[48], uint32_t f,
                                  PencilSchedule* out_sched) {
        for (uint32_t i = 0u; i < f * 8u; ++i) {
            const uint64_t v = rng.next_u64();
            std::memcpy(x_true_buf.ptr + i * 8u, &v, 8u);
        }
        eval_pencil_rhs(A, B, f, x_true_buf.ptr, rhs_buf.ptr);

        PencilSchedule sched{};
        REQUIRE(compile_pencil_schedule(A, B, 48u, f, &sched));
        REQUIRE(sched.total_shifts <= 94u);
        for (uint32_t isa : isas) {
            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
            REQUIRE(kt != nullptr);
            std::memset(x_rec_buf.ptr, 0xCC, 48u * 64u);
            REQUIRE(execute_pencil_schedule_64(sched, A, B, *kt, rhs_buf.ptr, x_rec_buf.ptr, scratch_buf.ptr));
            if (f > 0u) {
                REQUIRE(std::memcmp(x_rec_buf.ptr, x_true_buf.ptr, static_cast<size_t>(f) * 64u) == 0);
            }
        }
        if (out_sched != nullptr) *out_sched = sched;
    };

    // Adversarial 1: A = B = I_48 (48 degree-1 chains, 0 shifts)
    uint64_t I48[48] = {};
    for (uint32_t i = 0u; i < 48u; ++i) I48[i] = uint64_t{1u} << i;
    {
        PencilSchedule s{};
        verify_pencil_case(I48, I48, 48u, &s);
        REQUIRE(s.core_dim == 48u && s.num_chains == 48u && s.total_shifts == 0u);
    }

    // Adversarial 2: Nilpotent T (1 degree-48 chain, exact 94 shifts)
    uint64_t T_nil[48] = {};
    for (uint32_t i = 1u; i < 48u; ++i) T_nil[i] = uint64_t{1u} << (i - 1u);
    {
        PencilSchedule s{};
        verify_pencil_case(T_nil, I48, 48u, &s);
        REQUIRE(s.core_dim == 48u && s.num_chains == 1u && s.total_shifts == 94u);
    }

    // Adversarial 3: Rank-12 B' (invertible lower-tri A', rank-12 B' -> >= 36 recursive pivots + <= 12-dim core)
    {
        uint64_t A_lt[48] = {};
        uint64_t B_r12[48] = {};
        for (uint32_t i = 0u; i < 48u; ++i) {
            A_lt[i] = (uint64_t{1u} << i) ^ (i > 0u ? rng.bits(i) : 0u);
            B_r12[i] = rng.bits(12u);
        }
        PencilSchedule s{};
        verify_pencil_case(A_lt, B_r12, 48u, &s);
        REQUIRE(s.num_rec >= 36u && s.core_dim <= 12u && s.num_rec + s.core_dim == 48u);
    }

    // Adversarial 4: Pure binary B' = 0, invertible A' -> 48 recursive pivots, 0-dim core, 0 shifts
    {
        uint64_t Z48[48] = {};
        uint64_t A_lt[48] = {};
        for (uint32_t i = 0u; i < 48u; ++i) {
            A_lt[i] = (uint64_t{1u} << i) ^ (i > 0u ? rng.bits(i) : 0u);
        }
        PencilSchedule s{};
        verify_pencil_case(A_lt, Z48, 48u, &s);
        REQUIRE(s.num_rec == 48u && s.core_dim == 0u && s.total_shifts == 0u);
    }

    // Remaining 474 full-rank cases (total 478 full-rank cases across square & rectangular f in 1..48!)
    const uint32_t rect_fs[9] = {1u, 2u, 7u, 16u, 19u, 32u, 33u, 47u, 48u};
    uint32_t full_passed = 4u;
    while (full_passed < 478u) {
        const uint32_t f = (full_passed < 300u) ? 48u : rect_fs[full_passed % 9u];
        uint64_t A[48] = {};
        uint64_t B[48] = {};
        for (uint32_t r = 0u; r < 48u; ++r) {
            A[r] = rng.bits(f);
            B[r] = rng.bits(f);
        }
        PencilSchedule probe{};
        if (!compile_pencil_schedule(A, B, 48u, f, &probe)) continue;
        verify_pencil_case(A, B, f, nullptr);
        ++full_passed;
    }
    REQUIRE(full_passed == 478u);

    // 76 Rectangular Inconsistent-RHS cases (f in 0..47, 1-bit flip in an arbitrary row) -> MUST fail!
    uint32_t rect_incons = 0u;
    const uint32_t incons_fs[8] = {0u, 1u, 5u, 12u, 24u, 36u, 44u, 47u};
    while (rect_incons < 76u) {
        const uint32_t f = incons_fs[rect_incons % 8u];
        uint64_t A[48] = {};
        uint64_t B[48] = {};
        for (uint32_t r = 0u; r < 48u; ++r) {
            A[r] = (f > 0u) ? rng.bits(f) : 0u;
            B[r] = (f > 0u) ? rng.bits(f) : 0u;
        }
        PencilSchedule sched{};
        if (!compile_pencil_schedule(A, B, 48u, f, &sched)) continue;

        for (uint32_t i = 0u; i < f * 8u; ++i) {
            const uint64_t v = rng.next_u64();
            std::memcpy(x_true_buf.ptr + i * 8u, &v, 8u);
        }
        eval_pencil_rhs(A, B, f, x_true_buf.ptr, rhs_buf.ptr);
        // Corrupt 1 bit in an unused/arbitrary row and lane
        const uint32_t bad_row = (f < 48u) ? (f + (rect_incons % (48u - f))) : 0u;
        const uint32_t bad_byte = rect_incons % 64u;
        rhs_buf.ptr[bad_row * 64u + bad_byte] ^= static_cast<uint8_t>(1u << (rect_incons & 7u));

        for (uint32_t isa : isas) {
            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
            REQUIRE(kt != nullptr);
            REQUIRE(!execute_pencil_schedule_64(sched, A, B, *kt, rhs_buf.ptr, x_rec_buf.ptr, scratch_buf.ptr));
        }
        ++rect_incons;
    }
    REQUIRE(rect_incons == 76u);

    // Singular pencil rejection (1: zeroed col 0 in A and B; 2: duplicate columns col 1 == col 0)
    {
        uint64_t A_s[48], B_s[48];
        for (uint32_t r = 0u; r < 48u; ++r) {
            A_s[r] = I48[r] & ~uint64_t{1u};
            B_s[r] = I48[r] & ~uint64_t{1u};
        }
        PencilSchedule s{};
        REQUIRE(!compile_pencil_schedule(A_s, B_s, 48u, 48u, &s));

        // Duplicate column: col 1 identical to col 0 in both A and B
        for (uint32_t r = 0u; r < 48u; ++r) {
            A_s[r] = rng.bits(48u);
            B_s[r] = rng.bits(48u);
            const uint64_t a0 = A_s[r] & 1u;
            const uint64_t b0 = B_s[r] & 1u;
            A_s[r] = (A_s[r] & ~uint64_t{2u}) | (a0 << 1u);
            B_s[r] = (B_s[r] & ~uint64_t{2u}) | (b0 << 1u);
        }
        REQUIRE(!compile_pencil_schedule(A_s, B_s, 48u, 48u, &s));
    }

    // f = 0 edge case: zero RHS passes, any 1-bit nonzero RHS fails across all ISAs
    {
        uint64_t A0[48] = {};
        uint64_t B0[48] = {};
        PencilSchedule s0{};
        REQUIRE(compile_pencil_schedule(A0, B0, 48u, 0u, &s0));
        REQUIRE(s0.valid == 1u && s0.f_cols == 0u);
        std::memset(rhs_buf.ptr, 0, 48u * 64u);
        for (uint32_t isa : isas) {
            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
            REQUIRE(kt != nullptr);
            REQUIRE(execute_pencil_schedule_64(s0, A0, B0, *kt, rhs_buf.ptr, x_rec_buf.ptr, scratch_buf.ptr));
        }
        rhs_buf.ptr[47u * 64u + 63u] = 0x80u;
        for (uint32_t isa : isas) {
            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
            REQUIRE(kt != nullptr);
            REQUIRE(!execute_pencil_schedule_64(s0, A0, B0, *kt, rhs_buf.ptr, x_rec_buf.ptr, scratch_buf.ptr));
        }
    }
}

// ============================================================================
// [Test 3] Differential SIMD Kernel Parity (Scalar == AVX2_GFNI == AVX512_GFNI)
// ============================================================================

void test_3_simd_kernel_parity() {
    using namespace serval::v2::fountain;
    std::printf("[Test 3] Differential SIMD Kernel Parity (transpose, GFNI panel, VPCLMUL GF64)...\n");

    const auto isas = host_test_isas();
    const V2FountainKernelTable* ref = select_v2_fountain_kernels(SERVAL_ISA_SCALAR);
    REQUIRE(ref != nullptr);

    TestRng rng(0x53494D44ULL);

    // 3a-0. or_reduce_64 exact numerical 0u/1u cross-ISA parity (zero, all 512 single bits, mixed)
    {
        AlignedBuf z64;
        z64.resize(64u, 0u);
        for (uint32_t isa : isas) {
            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
            REQUIRE(kt != nullptr);
            REQUIRE(kt->or_reduce_64(z64.ptr) == 0u);
        }
        for (uint32_t bit = 0u; bit < 512u; ++bit) {
            std::memset(z64.ptr, 0, 64u);
            z64.ptr[bit >> 3u] = static_cast<uint8_t>(1u << (bit & 7u));
            const uint64_t expected = ref->or_reduce_64(z64.ptr);
            REQUIRE(expected == 1u);
            for (uint32_t isa : isas) {
                const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                REQUIRE(kt != nullptr);
                REQUIRE(kt->or_reduce_64(z64.ptr) == expected);
            }
        }
        for (size_t i = 0u; i < 64u; ++i) z64.ptr[i] = static_cast<uint8_t>(rng.next_u64());
        z64.ptr[0] |= 2u;
        for (uint32_t isa : isas) {
            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
            REQUIRE(kt != nullptr);
            REQUIRE(kt->or_reduce_64(z64.ptr) == 1u);
        }
    }

    // 3a. transpose_8x64 involution & ISA parity
    AlignedBuf orig, work, ref_tr;
    orig.resize(512u);
    work.resize(512u);
    ref_tr.resize(512u);
    for (size_t i = 0u; i < 512u; ++i) orig.ptr[i] = static_cast<uint8_t>(rng.next_u64());
    std::memcpy(ref_tr.ptr, orig.ptr, 512u);
    ref->transpose_8x64(ref_tr.ptr);
    std::memcpy(work.ptr, ref_tr.ptr, 512u);
    ref->transpose_8x64(work.ptr);
    REQUIRE(std::memcmp(work.ptr, orig.ptr, 512u) == 0);

    for (uint32_t isa : isas) {
        const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
        REQUIRE(kt != nullptr);
        std::memcpy(work.ptr, orig.ptr, 512u);
        kt->transpose_8x64(work.ptr);
        REQUIRE(std::memcmp(work.ptr, ref_tr.ptr, 512u) == 0);
        kt->transpose_8x64(work.ptr);
        REQUIRE(std::memcmp(work.ptr, orig.ptr, 512u) == 0);
    }

    // 3b. panel_matvec_64 & panel_matvec_xor_64 exact matrix-vector parity against naive GF(2)
    const uint32_t out_blk = 5u;
    const uint32_t in_blk  = 7u;
    const uint32_t out_rows = out_blk * 8u;
    const uint32_t in_rows  = in_blk * 8u;

    AlignedBuf src_rows, src_tr, dst_ref, dst_cur, dst_init;
    src_rows.resize(in_rows * 64u);
    src_tr.resize(in_rows * 64u);
    dst_ref.resize(out_rows * 64u);
    dst_cur.resize(out_rows * 64u);
    dst_init.resize(out_rows * 64u);

    for (size_t i = 0u; i < in_rows * 64u; ++i) src_rows.ptr[i] = static_cast<uint8_t>(rng.next_u64());
    for (size_t i = 0u; i < out_rows * 64u; ++i) dst_init.ptr[i] = static_cast<uint8_t>(rng.next_u64());

    std::vector<uint64_t> M_bits(out_rows, 0u);
    std::vector<uint64_t> gfni_blocks(out_blk * in_blk, 0u);
    for (uint32_t r = 0u; r < out_rows; ++r) {
        M_bits[r] = rng.bits(in_rows);
    }
    // Also force one zero block to test zero-skip path
    for (uint32_t bi = 0u; bi < out_blk; ++bi) {
        for (uint32_t bj = 0u; bj < in_blk; ++bj) {
            if (bi == 2u && bj == 3u) {
                for (uint32_t ri = 0u; ri < 8u; ++ri) {
                    M_bits[bi * 8u + ri] &= ~(uint64_t{0xFFu} << (bj * 8u));
                }
            }
            uint64_t mat = 0u;
            for (uint32_t ri = 0u; ri < 8u; ++ri) {
                const uint8_t mask = static_cast<uint8_t>((M_bits[bi * 8u + ri] >> (bj * 8u)) & 0xFFu);
                mat |= static_cast<uint64_t>(mask) << ((7u - ri) * 8u);
            }
            gfni_blocks[bi * in_blk + bj] = mat;
        }
    }

    // Naive reference out = M * src_rows
    std::memset(dst_ref.ptr, 0, out_rows * 64u);
    for (uint32_t r = 0u; r < out_rows; ++r) {
        for (uint32_t c = 0u; c < in_rows; ++c) {
            if (((M_bits[r] >> c) & 1u) != 0u) {
                for (size_t b = 0u; b < 64u; ++b) {
                    dst_ref.ptr[r * 64u + b] ^= src_rows.ptr[c * 64u + b];
                }
            }
        }
    }

    for (uint32_t isa : isas) {
        const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
        REQUIRE(kt != nullptr);

        std::memcpy(src_tr.ptr, src_rows.ptr, in_rows * 64u);
        for (uint32_t bj = 0u; bj < in_blk; ++bj) kt->transpose_8x64(src_tr.ptr + bj * 512u);

        // Test overwrite mode
        kt->panel_matvec_64(dst_cur.ptr, src_tr.ptr, gfni_blocks.data(), out_blk, in_blk);
        for (uint32_t bi = 0u; bi < out_blk; ++bi) kt->transpose_8x64(dst_cur.ptr + bi * 512u);
        REQUIRE(std::memcmp(dst_cur.ptr, dst_ref.ptr, out_rows * 64u) == 0);

        // Test accumulate (XOR) mode
        std::memcpy(dst_cur.ptr, dst_init.ptr, out_rows * 64u);
        for (uint32_t bi = 0u; bi < out_blk; ++bi) kt->transpose_8x64(dst_cur.ptr + bi * 512u);
        kt->panel_matvec_xor_64(dst_cur.ptr, src_tr.ptr, gfni_blocks.data(), out_blk, in_blk);
        for (uint32_t bi = 0u; bi < out_blk; ++bi) kt->transpose_8x64(dst_cur.ptr + bi * 512u);
        for (size_t i = 0u; i < out_rows * 64u; ++i) {
            REQUIRE(dst_cur.ptr[i] == static_cast<uint8_t>(dst_init.ptr[i] ^ dst_ref.ptr[i]));
        }
    }

    // 3c. GF(2^64) VPCLMUL & theta-shift parity
    AlignedBuf a64, b64, r_ref, r_cur;
    a64.resize(64u); b64.resize(64u); r_ref.resize(64u); r_cur.resize(64u);
    for (uint32_t iter = 0u; iter < 64u; ++iter) {
        for (size_t i = 0u; i < 64u; ++i) {
            a64.ptr[i] = static_cast<uint8_t>(rng.next_u64());
            b64.ptr[i] = static_cast<uint8_t>(rng.next_u64());
        }
        const uint64_t scalar = (iter == 0u) ? 0u : ((iter == 1u) ? 1u : rng.next_u64());
        for (uint32_t isa : isas) {
            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
            REQUIRE(kt != nullptr);

            ref->gf64_mul_64(r_ref.ptr, a64.ptr, scalar);
            kt->gf64_mul_64(r_cur.ptr, a64.ptr, scalar);
            REQUIRE(std::memcmp(r_cur.ptr, r_ref.ptr, 64u) == 0);

            ref->gf64_xt_64(r_ref.ptr, a64.ptr);
            kt->gf64_xt_64(r_cur.ptr, a64.ptr);
            REQUIRE(std::memcmp(r_cur.ptr, r_ref.ptr, 64u) == 0);

            std::memcpy(r_ref.ptr, a64.ptr, 64u);
            std::memcpy(r_cur.ptr, a64.ptr, 64u);
            ref->gf64_xt_xor_64(r_ref.ptr, b64.ptr);
            kt->gf64_xt_xor_64(r_cur.ptr, b64.ptr);
            REQUIRE(std::memcmp(r_cur.ptr, r_ref.ptr, 64u) == 0);

            std::memcpy(r_ref.ptr, a64.ptr, 64u);
            std::memcpy(r_cur.ptr, a64.ptr, 64u);
            ref->gf64_xor_xt_64(r_ref.ptr, b64.ptr);
            kt->gf64_xor_xt_64(r_cur.ptr, b64.ptr);
            REQUIRE(std::memcmp(r_cur.ptr, r_ref.ptr, 64u) == 0);
        }
    }

    // 3d. [M1-C1-R1-P1-7] GF(2^16) & GF(2^32) odd-tail truncation & zero/one scalar parity
    {
        static constexpr size_t kOddLens[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 15u, 31u, 33u, 63u, 65u, 67u, 129u};
        static constexpr uint16_t kSc16[]  = {0u, 1u, 0x0002u, 0x2001u, 0xA55Au, 0xFFFFu};
        static constexpr uint32_t kSc32[]  = {0u, 1u, 0x00000002u, 0x20000001u, 0xCAFEBABEu, 0xFFFFFFFFu};
        AlignedBuf src_o, dst_init_o, dst_ref_o, dst_cur_o;
        src_o.resize(192u); dst_init_o.resize(192u); dst_ref_o.resize(192u); dst_cur_o.resize(192u);
        for (size_t i = 0u; i < 192u; ++i) {
            src_o.ptr[i] = static_cast<uint8_t>(rng.next_u64());
            dst_init_o.ptr[i] = static_cast<uint8_t>(rng.next_u64());
        }
        for (size_t len : kOddLens) {
            for (uint16_t sc : kSc16) {
                std::memcpy(dst_ref_o.ptr, dst_init_o.ptr, 192u);
                ref->gf16_mul_add(dst_ref_o.ptr, src_o.ptr, len, sc);
                // Trailing odd byte & sentinel beyond len must be untouched
                for (size_t b = (len & ~size_t{1u}); b < 192u; ++b) {
                    REQUIRE(dst_ref_o.ptr[b] == dst_init_o.ptr[b]);
                }
                for (uint32_t isa : isas) {
                    const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                    REQUIRE(kt != nullptr);
                    std::memcpy(dst_cur_o.ptr, dst_init_o.ptr, 192u);
                    kt->gf16_mul_add(dst_cur_o.ptr, src_o.ptr, len, sc);
                    REQUIRE(std::memcmp(dst_cur_o.ptr, dst_ref_o.ptr, 192u) == 0);
                }
                std::memcpy(dst_ref_o.ptr, dst_init_o.ptr, 192u);
                ref->gf16_scale(dst_ref_o.ptr, len, sc);
                for (size_t b = (len & ~size_t{1u}); b < 192u; ++b) {
                    REQUIRE(dst_ref_o.ptr[b] == dst_init_o.ptr[b]);
                }
                for (uint32_t isa : isas) {
                    const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                    std::memcpy(dst_cur_o.ptr, dst_init_o.ptr, 192u);
                    kt->gf16_scale(dst_cur_o.ptr, len, sc);
                    REQUIRE(std::memcmp(dst_cur_o.ptr, dst_ref_o.ptr, 192u) == 0);
                }
            }
            for (uint32_t sc : kSc32) {
                std::memcpy(dst_ref_o.ptr, dst_init_o.ptr, 192u);
                ref->gf32_mul_add(dst_ref_o.ptr, src_o.ptr, len, sc);
                for (size_t b = (len & ~size_t{3u}); b < 192u; ++b) {
                    REQUIRE(dst_ref_o.ptr[b] == dst_init_o.ptr[b]);
                }
                for (uint32_t isa : isas) {
                    const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                    std::memcpy(dst_cur_o.ptr, dst_init_o.ptr, 192u);
                    kt->gf32_mul_add(dst_cur_o.ptr, src_o.ptr, len, sc);
                    REQUIRE(std::memcmp(dst_cur_o.ptr, dst_ref_o.ptr, 192u) == 0);
                }
                std::memcpy(dst_ref_o.ptr, dst_init_o.ptr, 192u);
                ref->gf32_scale(dst_ref_o.ptr, len, sc);
                for (size_t b = (len & ~size_t{3u}); b < 192u; ++b) {
                    REQUIRE(dst_ref_o.ptr[b] == dst_init_o.ptr[b]);
                }
                for (uint32_t isa : isas) {
                    const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                    std::memcpy(dst_cur_o.ptr, dst_init_o.ptr, 192u);
                    kt->gf32_scale(dst_cur_o.ptr, len, sc);
                    REQUIRE(std::memcmp(dst_cur_o.ptr, dst_ref_o.ptr, 192u) == 0);
                }
            }
        }
    }

    // 3e. [M1-C1-R1-P1-7] m4ri_nibble_sweep q==0 / blk_cnt==0 safe no-op across all ISAs
    {
        uint32_t dummy_cols[4] = {0u, 1u, 2u, 3u};
        for (uint32_t isa : isas) {
            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
            REQUIRE(kt != nullptr);
            kt->m4ri_nibble_sweep(nullptr, nullptr, 0u, 4u, 0u, 2u, dummy_cols);
            kt->m4ri_nibble_sweep(nullptr, nullptr, 8u, 4u, 0u, 0u, dummy_cols);
            kt->m4ri_nibble_sweep(nullptr, nullptr, 0u, 0u, 0u, 0u, nullptr);
        }
    }
}

// ============================================================================
// [Test 4] Permanent Peeling Witnesses (u=148 Trial 384, u>=152, 10,020 SHAKE128)
// ============================================================================

void test_4_peeling_witnesses_and_shake_sweep() {
    using namespace serval::v2::fountain;
    std::printf("[Test 4] Permanent witnesses (u=148 Trial 384, u>=152 cap/retry, 10,020 check.py trials)...\n");

    // 4a. Exact K=1024 99%-loss Trial 384 -> u = 148 (+0), 146 (+1), 147 (+2)
    {
        const auto ids384 = generate_check_py_trial_ids(1024u, 99u, 384u);
        REQUIRE(ids384[0] == 4u && ids384[1] == 113u && ids384[9] == 884u);

        Options opts{};
        REQUIRE(pc_config_default_internal(&opts, kProfileBlockPc) == kStatusOk);
        opts.k = 1024u;
        opts.flags |= kFlagRefShake128;
        size_t ws_sz = 0u;
        REQUIRE(pc_workspace_bytes_internal(opts, &ws_sz) == kStatusOk);
        AlignedBuf ws;
        ws.resize(ws_sz);

        uint32_t u0 = 0u, u1 = 0u, u2 = 0u;
        bool ok0 = false, ok1 = false, ok2 = false;
        REQUIRE(pc_peel_only_for_verify(opts, ids384.data(), 1024u, &u0, nullptr, nullptr, &ok0, ws.ptr, ws.len) == kStatusOk);
        REQUIRE(pc_peel_only_for_verify(opts, ids384.data(), 1025u, &u1, nullptr, nullptr, &ok1, ws.ptr, ws.len) == kStatusOk);
        REQUIRE(pc_peel_only_for_verify(opts, ids384.data(), 1026u, &u2, nullptr, nullptr, &ok2, ws.ptr, ws.len) == kStatusOk);
        REQUIRE(u0 == 148u && ok0);
        REQUIRE(u1 == 146u && ok1);
        REQUIRE(u2 == 147u && ok2);

        // Verify explicit u_cap=140 rejection leaves buffers 100% untouched, while u_cap=192 & FULL_SPILL succeed!
        serval_v2_options_t c_opts{};
        REQUIRE(serval_fountain_v2_config_default(&c_opts, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
        c_opts.k = 1024u;
        c_opts.packet_bytes = 64u;
        c_opts.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR | SERVAL_V2_FLAG_REF_SHAKE128;
        c_opts.u_cap = 192u;

        size_t enc_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&c_opts, &enc_ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf enc_ws;
        enc_ws.resize(enc_ws_sz);

        TestRng rng(384u);
        AlignedBuf src_arena;
        src_arena.resize(1024u * 64u);
        for (size_t i = 0u; i < src_arena.len; ++i) src_arena.ptr[i] = static_cast<uint8_t>(rng.next_u64());
        std::vector<const uint8_t*> src_ptrs(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) src_ptrs[i] = src_arena.ptr + i * 64u;

        // Collect needed repair IDs from ids384[0..1023]
        std::vector<uint32_t> rep_ids;
        for (uint32_t i = 0u; i < 1024u; ++i) {
            if (ids384[i] >= 1024u) rep_ids.push_back(ids384[i]);
        }
        AlignedBuf rep_arena;
        rep_arena.resize(rep_ids.size() * 64u);
        std::vector<uint8_t*> rep_ptrs(rep_ids.size());
        for (size_t r = 0u; r < rep_ids.size(); ++r) rep_ptrs[r] = rep_arena.ptr + r * 64u;

        REQUIRE(serval_fountain_v2_encode_block(
            &c_opts, src_ptrs.data(), rep_ids.data(), rep_ptrs.data(), rep_ids.size(),
            enc_ws.ptr, enc_ws.len) == SERVAL_STATUS_OK);

        // Assemble K+2 borrowed slots & separate outputs
        AlignedBuf slot_arena, slot_snap, out_arena, out_snap;
        slot_arena.resize(1026u * 64u, 0x5A);
        out_arena.resize(1024u * 64u, 0xA5);
        std::vector<uint8_t*> slots(1026u);
        std::vector<uint8_t*> outs(1024u);
        for (uint32_t i = 0u; i < 1026u; ++i) slots[i] = slot_arena.ptr + i * 64u;
        for (uint32_t i = 0u; i < 1024u; ++i) outs[i] = out_arena.ptr + i * 64u;
        size_t r_cur = 0u;
        for (uint32_t i = 0u; i < 1024u; ++i) {
            if (ids384[i] < 1024u) {
                std::memcpy(slots[i], src_ptrs[ids384[i]], 64u);
            } else {
                std::memcpy(slots[i], rep_ptrs[r_cur++], 64u);
            }
        }
        slot_snap.resize(slot_arena.len);
        out_snap.resize(out_arena.len);
        std::memcpy(slot_snap.ptr, slot_arena.ptr, slot_arena.len);
        std::memcpy(out_snap.ptr, out_arena.ptr, out_arena.len);

        // Tight cap u_cap = 140 < 148 -> CAPACITY_EXCEEDED with ZERO mutations!
        c_opts.u_cap = 140u;
        REQUIRE(serval_fountain_v2_decode_block(
            &c_opts, ids384.data(), slots.data(), 1024u, outs.data(),
            enc_ws.ptr, enc_ws.len) == SERVAL_STATUS_CAPACITY_EXCEEDED);
        REQUIRE(std::memcmp(slot_arena.ptr, slot_snap.ptr, slot_arena.len) == 0);
        REQUIRE(std::memcmp(out_arena.ptr, out_snap.ptr, out_arena.len) == 0);

        // Retry with u_cap = 192 -> OK and bit-exact!
        c_opts.u_cap = 192u;
        REQUIRE(serval_fountain_v2_decode_block(
            &c_opts, ids384.data(), slots.data(), 1024u, outs.data(),
            enc_ws.ptr, enc_ws.len) == SERVAL_STATUS_OK);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            REQUIRE(std::memcmp(outs[i], src_ptrs[i], 64u) == 0);
        }

        // Also test FULL_SPILL ignoring small u_cap=140
        std::memcpy(slot_arena.ptr, slot_snap.ptr, slot_arena.len);
        std::memset(out_arena.ptr, 0xCC, out_arena.len);
        c_opts.u_cap = 140u;
        c_opts.flags |= SERVAL_V2_FLAG_FULL_SPILL;
        size_t spill_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&c_opts, &spill_ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf spill_ws;
        spill_ws.resize(spill_ws_sz);
        REQUIRE(serval_fountain_v2_decode_block(
            &c_opts, ids384.data(), slots.data(), 1024u, outs.data(),
            spill_ws.ptr, spill_ws.len) == SERVAL_STATUS_OK);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            REQUIRE(std::memcmp(outs[i], src_ptrs[i], 64u) == 0);
        }
    }

    // 4b. Exact u == 152 witness at K=1024 (proving u_cap=148 rejects CAPACITY_EXCEEDED with 0 mutations,
    //     while u_cap=152 and u_cap=192 solve cleanly!)
    {
        Options opts{};
        REQUIRE(pc_config_default_internal(&opts, kProfileBlockPc) == kStatusOk);
        opts.k = 1024u;
        opts.u_cap = 192u;
        opts.flags |= kFlagRefShake128;
        size_t ws_sz = 0u;
        REQUIRE(pc_workspace_bytes_internal(opts, &ws_sz) == kStatusOk);
        AlignedBuf ws;
        ws.resize(ws_sz);

        // Deterministic K=1024 exact u == 152 witness (484 degree-(6,0) + 540 degree-(2,4) repairs)
        PcParams pm{};
        REQUIRE(get_pc_params(1024u, &pm));
        PcPrfKeys rk{};
        derive_pc_prf_keys(opts, &rk);
        std::vector<uint32_t> deg6_repairs, deg24_repairs;
        for (uint32_t id = 1024u; deg6_repairs.size() < 484u || deg24_repairs.size() < 540u; ++id) {
            uint16_t c[6];
            uint8_t d = 0u;
            REQUIRE(sample_pc_support(pm, rk, id, c, &d) == kStatusOk);
            uint32_t act = 0u;
            for (uint32_t j = 0u; j < d; ++j) if (c[j] < pm.a) ++act;
            if (act == 6u && deg6_repairs.size() < 484u) deg6_repairs.push_back(id);
            else if (act == 2u && deg24_repairs.size() < 540u) deg24_repairs.push_back(id);
        }
        std::vector<uint32_t> ids152;
        ids152.reserve(1024u);
        ids152.insert(ids152.end(), deg6_repairs.begin(), deg6_repairs.end());
        ids152.insert(ids152.end(), deg24_repairs.begin(), deg24_repairs.end());
        for (size_t a = 1u; a < ids152.size(); ++a) {
            const uint32_t key = ids152[a];
            size_t b = a;
            while (b > 0u && ids152[b - 1u] > key) { ids152[b] = ids152[b - 1u]; --b; }
            ids152[b] = key;
        }

        uint32_t u_chk = 0u;
        bool ok_hi = false;
        opts.u_cap = 148u;
        REQUIRE(pc_peel_only_for_verify(opts, ids152.data(), 1024u, &u_chk, nullptr, nullptr, nullptr, ws.ptr, ws.len) ==
                kStatusCapacityExceeded);
        REQUIRE(u_chk == 152u);
        opts.u_cap = 152u;
        REQUIRE(pc_peel_only_for_verify(opts, ids152.data(), 1024u, &u_chk, nullptr, nullptr, &ok_hi, ws.ptr, ws.len) ==
                kStatusOk);
        REQUIRE(ok_hi && u_chk == 152u);
        opts.u_cap = 192u;
        REQUIRE(pc_peel_only_for_verify(opts, ids152.data(), 1024u, &u_chk, nullptr, nullptr, &ok_hi, ws.ptr, ws.len) ==
                kStatusOk);
        REQUIRE(ok_hi && u_chk == 152u);
        std::printf("  [OK] K=1024 exact u=152 witness verified (rejected @ u_cap=148, solved @ u_cap=152 & 192)\n");
    }

    // 4c. Complete 10,020-trial check.py SHAKE128 symbolic sweep (K=1024: 3000x3, K=4096: 300x3, K=16384: 40x3)
    struct SweepSpec { uint32_t k, trials_per_loss; };
    const SweepSpec specs[3] = {{1024u, 3000u}, {4096u, 300u}, {16384u, 40u}};
    uint32_t total_trials = 0u;
    uint32_t total_fails_plus0 = 0u;
    uint32_t total_fails_plus2 = 0u;

    for (const auto& sp : specs) {
        Options opts{};
        REQUIRE(pc_config_default_internal(&opts, kProfileBlockPc) == kStatusOk);
        opts.k = sp.k;
        opts.u_cap = 0u;  // auto 192 / 416 / 800
        opts.flags |= kFlagRefShake128;
        size_t ws_sz = 0u;
        REQUIRE(pc_workspace_bytes_internal(opts, &ws_sz) == kStatusOk);
        AlignedBuf ws;
        ws.resize(ws_sz);

        for (uint32_t loss : {5u, 50u, 99u}) {
            uint32_t max_u = 0u;
            for (uint32_t tr = 0u; tr < sp.trials_per_loss; ++tr) {
                const auto ids = generate_check_py_trial_ids(sp.k, loss, tr);
                ++total_trials;
                if (ids[sp.k - 1u] == sp.k - 1u) continue;  // zero-loss trial
                uint32_t u = 0u;
                bool ok = false;
                const int32_t rc0 = pc_peel_only_for_verify(opts, ids.data(), sp.k, &u, nullptr, nullptr, &ok, ws.ptr, ws.len);
                if (u > max_u) max_u = u;
                if (rc0 != kStatusOk || !ok) {
                    ++total_fails_plus0;
                    const int32_t rc2 = pc_peel_only_for_verify(opts, ids.data(), sp.k + 2u, &u, nullptr, nullptr, &ok, ws.ptr, ws.len);
                    if (rc2 != kStatusOk || !ok) ++total_fails_plus2;
                }
            }
            PcParams pm{};
            REQUIRE(get_pc_params(sp.k, &pm));
            REQUIRE(max_u <= pm.default_ucap);
        }
    }
    REQUIRE(total_trials == 10020u);
    REQUIRE(total_fails_plus0 == 0u);
    REQUIRE(total_fails_plus2 == 0u);
    std::printf("  [OK] 10,020/10,020 check.py SHAKE128 trials PASSED at +0 (0 failures, all u <= u_cap)!\n");
}

#endif  // !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)

// ============================================================================
// [Test 5] <= 1.15x RAM Budget, FULL_SPILL Ceilings & Measured Systematic Plan
// ============================================================================

void test_5_memory_budgets() {
    std::printf("[Test 5] Exact <= 1.15x RAM budget, FULL_SPILL ceilings & measured systematic plan...\n");

    struct MemSpec {
        uint32_t k;
        uint32_t u_cap;
        size_t   spec_peak_bytes;
        size_t   full_spill_ceil_bytes;
        size_t   cached_plan_ceil_bytes;
    };
    const MemSpec specs[3] = {
        {1024u,  192u, 1594240u,   2004032u,    32128u},
        {4096u,  416u, 6271616u,   13564928u,   115072u},
        {16384u, 800u, 25742080u,  146153472u,  473152u},
    };

    for (const auto& sp : specs) {
        serval_v2_options_t opts{};
        REQUIRE(serval_fountain_v2_config_default(&opts, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
        opts.k = sp.k;
        opts.packet_bytes = 1408u;
        opts.stripe_group_count = 1u;
        opts.u_cap = 0u;  // auto 192 / 416 / 800
        opts.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;

        size_t ws_bytes = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);

        // Verify explicit u_cap gives identical workspace size
        opts.u_cap = sp.u_cap;
        size_t ws_explicit = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&opts, &ws_explicit) == SERVAL_STATUS_OK);
        REQUIRE(ws_explicit == ws_bytes);

        const size_t payload_bytes = static_cast<size_t>(sp.k) * 1408u;
        const size_t borrowed_slots = static_cast<size_t>(sp.k + 2u) * 1408u;
        const size_t total_ram = borrowed_slots + ws_bytes;
        const double ratio = static_cast<double>(total_ram) / static_cast<double>(payload_bytes);
        REQUIRE(ratio <= 1.15);
        REQUIRE(total_ram <= sp.spec_peak_bytes);

        // Non-borrowing mode adds exact (K+2) * row_bytes staging
        opts.flags = 0u;
        size_t ws_nonborrow = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&opts, &ws_nonborrow) == SERVAL_STATUS_OK);
        REQUIRE(ws_nonborrow == ws_bytes + borrowed_slots);

        // Tight S=8 non-borrowing staging adds (K+2) * 8 (aligned up to 64 B), not (K+2) * 64!
        {
            serval_v2_options_t o8 = opts;
            o8.packet_bytes = 8u;
            o8.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
            size_t ws8_b = 0u, ws8_nb = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o8, &ws8_b) == SERVAL_STATUS_OK);
            o8.flags = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o8, &ws8_nb) == SERVAL_STATUS_OK);
            const size_t tight_staging = (static_cast<size_t>(sp.k + 2u) * 8u + 63u) & ~size_t{63u};
            REQUIRE(ws8_nb == ws8_b + tight_staging);
        }

        // FULL_SPILL workspace + borrowed slots strictly <= 1.912 / 12.937 / 139.383 MiB ceilings!
        opts.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR | SERVAL_V2_FLAG_FULL_SPILL;
        size_t ws_spill = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&opts, &ws_spill) == SERVAL_STATUS_OK);
        REQUIRE(ws_spill > ws_bytes);
        const size_t spill_total = borrowed_slots + ws_spill;
        const double spill_mib = static_cast<double>(spill_total) / (1024.0 * 1024.0);
        REQUIRE(spill_total <= sp.full_spill_ceil_bytes);

#if !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)
        // Non-tautological measured compiled systematic plan footprint (production HKDF & REF_SHAKE128)
        size_t meas_prod = 0u, meas_ref = 0u;
        {
            using namespace serval::v2::fountain;
            Options iopts{};
            REQUIRE(pc_config_default_internal(&iopts, kProfileBlockPc) == kStatusOk);
            iopts.k = sp.k;
            iopts.u_cap = sp.u_cap;
            for (uint32_t i = 0u; i < 32u; ++i) iopts.code_seed[i] = static_cast<uint8_t>(0x30u + i);
            AlignedBuf plan_ws;
            plan_ws.resize(ws_bytes);
            REQUIRE(pc_measure_compiled_systematic_plan_bytes(iopts, plan_ws.ptr, plan_ws.len, &meas_prod) == kStatusOk);
            REQUIRE(meas_prod > 0u && meas_prod <= sp.cached_plan_ceil_bytes);

            iopts.flags |= kFlagRefShake128;
            REQUIRE(pc_measure_compiled_systematic_plan_bytes(iopts, plan_ws.ptr, plan_ws.len, &meas_ref) == kStatusOk);
            REQUIRE(meas_ref > 0u && meas_ref <= sp.cached_plan_ceil_bytes);
        }
        std::printf("  K=%5u u_cap=%3u: ord=%8zu B (%.5fx), spill=%9zu B (%.3f MiB <= %zu), plan=%6zu/%6zu B (<= %zu)\n",
                    sp.k, sp.u_cap, total_ram, ratio, spill_total, spill_mib, sp.full_spill_ceil_bytes,
                    meas_prod, meas_ref, sp.cached_plan_ceil_bytes);
#else
        std::printf("  K=%5u u_cap=%3u: ord=%8zu B (%.5fx), spill=%9zu B (%.3f MiB <= %zu)\n",
                    sp.k, sp.u_cap, total_ram, ratio, spill_total, spill_mib, sp.full_spill_ceil_bytes);
#endif
    }
}

// ============================================================================
// [Test 6] End-to-End Public C99 API Round-Trip Across K, Loss, g=1..32, ISAs
// ============================================================================

void run_roundtrip_case(uint32_t k,
                        uint32_t packet_bytes,
                        uint32_t g,
                        uint32_t coding_law,
                        uint32_t flags,
                        uint32_t loss_pct,
                        uint32_t overhead,
                        uint32_t isa,
                        uint64_t seed_id,
                        bool in_place_aliases) {
    serval_v2_options_t opts{};
    REQUIRE(serval_fountain_v2_config_default(&opts, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
    opts.k = k;
    opts.packet_bytes = packet_bytes;
    opts.stripe_group_count = g;
    opts.u_cap = 0u;
    opts.coding_law = coding_law;
    opts.flags = flags;
    opts.isa = isa;
    opts.session_epoch = 0x100u + seed_id;
    opts.attempt = static_cast<uint32_t>(seed_id & 15u);
    for (uint32_t i = 0u; i < 32u; ++i) {
        opts.code_seed[i] = static_cast<uint8_t>((seed_id * 17u + i * 31u + 5u) & 0xFFu);
    }

    const size_t row_bytes = static_cast<size_t>(g) * static_cast<size_t>(packet_bytes);
    const size_t slot_stride = (row_bytes + 63u) & ~size_t{63u};

    size_t ws_bytes = 0u;
    REQUIRE(serval_fountain_v2_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    AlignedBuf ws;
    ws.resize(ws_bytes, 0xCC);

    TestRng rng(0xB10C0000ULL ^ (seed_id << 16u) ^ k ^ (loss_pct << 8u));
    AlignedBuf src_arena;
    src_arena.resize(static_cast<size_t>(k) * slot_stride);
    for (size_t i = 0u; i < src_arena.len; ++i) src_arena.ptr[i] = static_cast<uint8_t>(rng.next_u64());
    std::vector<const uint8_t*> src_ptrs(k);
    for (uint32_t i = 0u; i < k; ++i) src_ptrs[i] = src_arena.ptr + static_cast<size_t>(i) * slot_stride;

    // Pick received packet IDs (strictly increasing)
    const uint32_t pkt_count = k + overhead;
    std::vector<uint32_t> pkt_ids;
    pkt_ids.reserve(pkt_count);
    if (loss_pct == 0u) {
        for (uint32_t i = 0u; i < k; ++i) pkt_ids.push_back(i);
        for (uint32_t r = 0u; r < overhead; ++r) pkt_ids.push_back(k + 50u + r * 7u);
    } else if (loss_pct == 100u) {
        for (uint32_t r = 0u; r < pkt_count; ++r) pkt_ids.push_back(k + 1000u + r * 13u);
    } else {
        auto trial = generate_check_py_trial_ids(k, loss_pct, static_cast<uint32_t>(seed_id & 0xFFu));
        pkt_ids.assign(trial.begin(), trial.begin() + pkt_count);
    }

    std::vector<uint32_t> rep_ids;
    for (uint32_t id : pkt_ids) {
        if (id >= k) rep_ids.push_back(id);
    }
    AlignedBuf rep_arena;
    rep_arena.resize((rep_ids.empty() ? 1u : rep_ids.size()) * slot_stride, 0xEE);
    std::vector<uint8_t*> rep_ptrs(rep_ids.size());
    for (size_t r = 0u; r < rep_ids.size(); ++r) {
        rep_ptrs[r] = rep_arena.ptr + r * slot_stride;
    }

    REQUIRE(serval_fountain_v2_encode_block(
        &opts, src_ptrs.data(), rep_ids.data(), rep_ptrs.data(), rep_ids.size(),
        ws.ptr, ws.len) == SERVAL_STATUS_OK);

    // Build K+2 slots
    AlignedBuf slot_arena;
    slot_arena.resize(static_cast<size_t>(k + 2u) * slot_stride, 0x77);
    std::vector<uint8_t*> pkt_slots(k + 2u);
    for (uint32_t i = 0u; i < k + 2u; ++i) pkt_slots[i] = slot_arena.ptr + static_cast<size_t>(i) * slot_stride;

    std::vector<bool> is_surv(k, false);
    std::vector<uint32_t> surv_slot(k, 0u);
    std::vector<uint32_t> nonsys_slots;
    size_t r_idx = 0u;
    for (uint32_t i = 0u; i < pkt_count; ++i) {
        if (pkt_ids[i] < k) {
            std::memcpy(pkt_slots[i], src_ptrs[pkt_ids[i]], row_bytes);
            is_surv[pkt_ids[i]] = true;
            surv_slot[pkt_ids[i]] = i;
        } else {
            std::memcpy(pkt_slots[i], rep_ptrs[r_idx++], row_bytes);
            nonsys_slots.push_back(i);
        }
    }
    for (uint32_t i = pkt_count; i < k + 2u; ++i) {
        nonsys_slots.push_back(i);
    }

    AlignedBuf out_arena;
    std::vector<uint8_t*> out_sources(k);
    if (in_place_aliases) {
        // Canonical <= 1.15x in-place aliasing: surviving -> own slot; missing -> scrambled non-sys slots!
        size_t ns_pos = nonsys_slots.size();
        for (uint32_t i = 0u; i < k; ++i) {
            if (is_surv[i]) {
                out_sources[i] = pkt_slots[surv_slot[i]];
            } else {
                // Assign in reverse order to deliberately test non-monotone slot mapping!
                out_sources[i] = pkt_slots[nonsys_slots[--ns_pos]];
            }
        }
    } else {
        out_arena.resize(static_cast<size_t>(k) * slot_stride, 0x33);
        for (uint32_t i = 0u; i < k; ++i) {
            out_sources[i] = out_arena.ptr + static_cast<size_t>(i) * slot_stride;
        }
    }

    const serval_status_t drc = serval_fountain_v2_decode_block(
        &opts, pkt_ids.data(), pkt_slots.data(), pkt_count, out_sources.data(), ws.ptr, ws.len);
    REQUIRE(drc == SERVAL_STATUS_OK);

    for (uint32_t i = 0u; i < k; ++i) {
        REQUIRE(std::memcmp(out_sources[i], src_ptrs[i], row_bytes) == 0);
    }
}

void test_6_e2e_public_api_matrix() {
    std::printf("[Test 6] End-to-end public C99 API round-trip (K=1024/4096/16384, loss 0..100%%, g=1..32, ISAs)...\n");
    const uint32_t borrow = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
    const auto isas = host_test_isas();

    // All K in {1024, 4096, 16384} at canonical S=1408 with in-place borrowing (<= 1.15x RAM!)
    run_roundtrip_case(1024u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 99u, 0u, SERVAL_V2_ISA_AUTO, 1u, true);
    run_roundtrip_case(1024u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow | SERVAL_V2_FLAG_REF_SHAKE128, 99u, 1u, SERVAL_V2_ISA_AUTO, 2u, true);
    run_roundtrip_case(1024u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 0u,  0u, SERVAL_V2_ISA_AUTO, 3u, true);
    run_roundtrip_case(1024u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 0u,  2u, SERVAL_V2_ISA_AUTO, 4u, false);
    run_roundtrip_case(1024u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 5u,  0u, SERVAL_V2_ISA_AUTO, 5u, true);
    run_roundtrip_case(1024u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 50u, 0u, SERVAL_V2_ISA_AUTO, 6u, true);
    run_roundtrip_case(1024u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 100u, 0u, SERVAL_V2_ISA_AUTO, 7u, true);
    run_roundtrip_case(1024u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, 0u,     99u, 2u, SERVAL_V2_ISA_AUTO, 8u, false);

    // Non-64B-multiple tail strip sizes (S = 8, 72 B)
    run_roundtrip_case(1024u,  8u,    1u, SERVAL_V2_LAW_DEFAULT, borrow, 99u, 0u, SERVAL_V2_ISA_AUTO, 9u, true);
    run_roundtrip_case(1024u,  72u,   1u, SERVAL_V2_LAW_DEFAULT, borrow, 50u, 1u, SERVAL_V2_ISA_AUTO, 10u, false);

    // Shared-erasure batching g in {1, 2, 4, 8, 16, 32} at S=64B
    for (uint32_t g : {1u, 2u, 4u, 8u, 16u, 32u}) {
        run_roundtrip_case(1024u, 64u, g, SERVAL_V2_LAW_DEFAULT, borrow, 99u, 0u, SERVAL_V2_ISA_AUTO, 100u + g, true);
    }

    // K=4096 (both LAW_DEFAULT and LAW_PC5) and K=16384 (both LAW_DEFAULT and LAW_PC5)
    run_roundtrip_case(4096u,  1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 99u, 0u, SERVAL_V2_ISA_AUTO, 20u, true);
    run_roundtrip_case(4096u,  64u,   1u, SERVAL_V2_LAW_PC5,     borrow, 50u, 1u, SERVAL_V2_ISA_AUTO, 21u, true);
    run_roundtrip_case(16384u, 1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 99u, 0u, SERVAL_V2_ISA_AUTO, 30u, true);
    run_roundtrip_case(16384u, 64u,   1u, SERVAL_V2_LAW_PC5,     borrow | SERVAL_V2_FLAG_REF_SHAKE128, 99u, 0u, SERVAL_V2_ISA_AUTO, 31u, false);

    // Differential ISA parity on encode & decode (Scalar == AVX2_GFNI == AVX512_GFNI)
    for (uint32_t isa : isas) {
        run_roundtrip_case(1024u, 1408u, 1u, SERVAL_V2_LAW_DEFAULT, borrow, 99u, 2u, isa, 55u, true);
    }

    // Verify exact bit-identity of encoded repairs across all supported ISAs
    if (isas.size() > 1u) {
        serval_v2_options_t o{};
        REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
        o.k = 1024u;
        o.packet_bytes = 256u;
        for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>(i + 7u);
        size_t ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf ws, src_a, rep_ref, rep_cur;
        ws.resize(ws_sz);
        src_a.resize(1024u * 256u);
        TestRng rng(999u);
        for (size_t i = 0u; i < src_a.len; ++i) src_a.ptr[i] = static_cast<uint8_t>(rng.next_u64());
        std::vector<const uint8_t*> sp(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) sp[i] = src_a.ptr + i * 256u;
        uint32_t rids[8] = {1024u, 1025u, 1235u, 5000u, 99999u, 1000000u, 2000000000u, 0xFFFFFFFFu};
        rep_ref.resize(8u * 256u);
        rep_cur.resize(8u * 256u);
        uint8_t* rp_ref[8];
        uint8_t* rp_cur[8];
        for (uint32_t r = 0u; r < 8u; ++r) {
            rp_ref[r] = rep_ref.ptr + r * 256u;
            rp_cur[r] = rep_cur.ptr + r * 256u;
        }
        o.isa = SERVAL_ISA_SCALAR;
        REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids, rp_ref, 8u, ws.ptr, ws.len) == SERVAL_STATUS_OK);
        for (uint32_t isa : isas) {
            o.isa = isa;
            std::memset(rep_cur.ptr, 0, rep_cur.len);
            REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids, rp_cur, 8u, ws.ptr, ws.len) == SERVAL_STATUS_OK);
            REQUIRE(std::memcmp(rep_cur.ptr, rep_ref.ptr, 8u * 256u) == 0);
        }
    }

    // Canonical little-endian GF(2^64) golden wire vector (host-endian independent across all ISAs):
    // K=1024, REF_SHAKE128, S=64, source[0][0]=0x80 (all other bytes 0) -> repair 1024[0..7] == 23 04 08 5a 22 2c cd a6
    {
        serval_v2_options_t le_o{};
        REQUIRE(serval_fountain_v2_config_default(&le_o, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
        le_o.k = 1024u;
        le_o.packet_bytes = 64u;
        le_o.flags |= SERVAL_V2_FLAG_REF_SHAKE128;
        size_t le_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&le_o, &le_ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf le_ws, le_src, le_rep;
        le_ws.resize(le_ws_sz);
        le_src.resize(1024u * 64u, 0u);
        le_src.ptr[0] = 0x80u;
        le_rep.resize(64u, 0u);
        std::vector<const uint8_t*> le_sp(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) le_sp[i] = le_src.ptr + static_cast<size_t>(i) * 64u;
        const uint32_t le_rid = 1024u;
        uint8_t* le_rp = le_rep.ptr;
        const uint8_t expected_le[8] = {0x23u, 0x04u, 0x08u, 0x5au, 0x22u, 0x2cu, 0xcdu, 0xa6u};
        for (uint32_t isa : isas) {
            le_o.isa = isa;
            std::memset(le_rep.ptr, 0, 64u);
            REQUIRE(serval_fountain_v2_encode_block(&le_o, le_sp.data(), &le_rid, &le_rp, 1u, le_ws.ptr, le_ws.len) ==
                    SERVAL_STATUS_OK);
            REQUIRE(std::memcmp(le_rep.ptr, expected_le, 8u) == 0);
        }
    }
}

// ============================================================================
// [Test 7] ABI Preflight, Aliasing, Corruption Atomicity & Negative Error Matrix
// ============================================================================

void test_7_abi_contracts_and_corruption() {
    std::printf("[Test 7] ABI preflight, aliasing, protected systematics & corruption atomicity...\n");

    serval_v2_options_t o{};
    size_t ws_sz = 0u;

    // 7a. config_default contracts
    REQUIRE(serval_fountain_v2_config_default(nullptr, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_INVALID_ARGUMENT);
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V1) == SERVAL_STATUS_INVALID_ARGUMENT);
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_INVALID_ARGUMENT);
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_INVALID_ARGUMENT);
    REQUIRE(serval_fountain_v2_config_default(&o, 9999u) == SERVAL_STATUS_INVALID_ARGUMENT);

    std::memset(&o, 0xFF, sizeof(o));
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
    REQUIRE(o.struct_size == 160u && o.abi_version == SERVAL_C_ABI_VERSION);
    REQUIRE(o.profile == SERVAL_WIRE_V2_BLOCK_PC && o.k == 1024u && o.packet_bytes == 1408u);
    REQUIRE(o.u_cap == 192u && o.stripe_group_count == 1u && o.isa == SERVAL_V2_ISA_AUTO);
    REQUIRE(o.flags == (SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR));
    REQUIRE(o.role == SERVAL_V2_ROLE_UNSPECIFIED && o.coding_law == SERVAL_V2_LAW_DEFAULT && o.attempt == 0u);

    // P32 config_default & workspace_bytes both succeed in Cycle 1!
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_P32) == SERVAL_STATUS_OK);
    REQUIRE(o.u_cap == 0u && o.k == 1024u);
    REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
    REQUIRE(ws_sz > 0u);

    // Experimental profiles gated cleanly
#if !defined(SERVAL_ENABLE_EXPERIMENTAL_V2) || !SERVAL_ENABLE_EXPERIMENTAL_V2
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL) == SERVAL_STATUS_UNSUPPORTED);
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_B32_HEAVY) == SERVAL_STATUS_UNSUPPORTED);
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT) == SERVAL_STATUS_UNSUPPORTED);
#endif

    // 7b. Options validation matrix
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
    {
        serval_v2_options_t bad = o;
        bad.struct_size = 159u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.abi_version = 999u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.reserved[31] = 1u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.flags |= SERVAL_V2_FLAG_LAZY_FULL_SCAN;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.flags |= (1u << 15);
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.coding_law = SERVAL_V2_LAW_PC5;  // Rejected at K=1024!
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.coding_law = SERVAL_V2_LAW_R4_D5;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.k = 2048u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.attempt = 16u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.packet_bytes = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_SIZE);

        bad = o; bad.packet_bytes = 65u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_SIZE);

        bad = o; bad.stripe_group_count = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.stripe_group_count = 33u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.u_cap = 47u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.u_cap = 1145u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        bad = o; bad.isa = 99u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

#if defined(__x86_64__) || defined(_M_X64)
        bad = o; bad.isa = SERVAL_ISA_NEON;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_UNSUPPORTED);
#endif

        bad = o; bad.role = 3u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&bad, &ws_sz) == SERVAL_STATUS_INVALID_ARGUMENT);

        // opts overlapping out_bytes rejected
        {
            serval_v2_options_t tmp = o;
            REQUIRE(serval_fountain_v2_workspace_bytes(&tmp, reinterpret_cast<size_t*>(tmp.reserved)) ==
                    SERVAL_STATUS_INVALID_ARGUMENT);
        }
    }

    // 7c. Fixture for aliasing, alignment, role mismatch, duplicate IDs, and INCONSISTENT_EQUATION atomicity
    o.k = 1024u;
    o.packet_bytes = 128u;  // 2 strips of 64 B so we can corrupt strip 1 (bytes 64..127)!
    o.u_cap = 192u;
    o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
    REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
    AlignedBuf ws;
    ws.resize(ws_sz);

    TestRng rng(0xAB1777ULL);
    AlignedBuf src_a;
    src_a.resize(1024u * 128u);
    for (size_t i = 0u; i < src_a.len; ++i) src_a.ptr[i] = static_cast<uint8_t>(rng.next_u64());
    std::vector<const uint8_t*> sp(1024u);
    for (uint32_t i = 0u; i < 1024u; ++i) sp[i] = src_a.ptr + i * 128u;

    // Role mismatch & repair_id < K & misalignment & workspace too small
    uint32_t bad_rids[1] = {1023u};
    uint32_t ok_rids[52] = {};
    for (uint32_t r = 0u; r < 52u; ++r) ok_rids[r] = 1024u + r * 3u;
    AlignedBuf rep_a;
    rep_a.resize(52u * 128u);
    std::vector<uint8_t*> rp(52u);
    for (uint32_t r = 0u; r < 52u; ++r) rp[r] = rep_a.ptr + r * 128u;

    {
        serval_v2_options_t dec_role = o;
        dec_role.role = SERVAL_V2_ROLE_DECODER;
        REQUIRE(serval_fountain_v2_encode_block(&dec_role, sp.data(), ok_rids, rp.data(), 1u, ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }
    REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), bad_rids, rp.data(), 1u, ws.ptr, ws.len) ==
            SERVAL_STATUS_INVALID_ARGUMENT);
    REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), ok_rids, rp.data(), 1u, ws.ptr + 1u, ws.len - 1u) ==
            SERVAL_STATUS_BAD_ALIGNMENT);
    REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), ok_rids, rp.data(), 1u, ws.ptr, ws.len - 1u) ==
            SERVAL_STATUS_WORKSPACE_TOO_SMALL);
    // 0-repair encode succeeds cleanly
    REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), nullptr, nullptr, 0u, ws.ptr, ws.len) ==
            SERVAL_STATUS_OK);
    // out_repairs overlapping opts, repair_ids, or out_repairs table rejected
    {
        std::vector<uint8_t*> bad_rp = rp;
        bad_rp[0] = reinterpret_cast<uint8_t*>(&o);
        REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), ok_rids, bad_rp.data(), 1u, ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
        bad_rp[0] = reinterpret_cast<uint8_t*>(ok_rids);
        REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), ok_rids, bad_rp.data(), 1u, ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
        bad_rp[0] = reinterpret_cast<uint8_t*>(bad_rp.data());
        REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), ok_rids, bad_rp.data(), 1u, ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
        // opts inside workspace rejected
        serval_v2_options_t* ws_opts = reinterpret_cast<serval_v2_options_t*>(ws.ptr + 64u);
        std::memcpy(ws_opts, &o, sizeof(o));
        REQUIRE(serval_fountain_v2_encode_block(ws_opts, sp.data(), ok_rids, rp.data(), 1u, ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }
    REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), ok_rids, rp.data(), 52u, ws.ptr, ws.len) ==
            SERVAL_STATUS_OK);

    // Construct 974 surviving systematics (drop 0..49) + 52 repairs = 1026 packets (overhead +2!)
    std::vector<uint32_t> pids;
    for (uint32_t i = 50u; i < 1024u; ++i) pids.push_back(i);
    for (uint32_t r = 0u; r < 52u; ++r) pids.push_back(ok_rids[r]);
    REQUIRE(pids.size() == 1026u);

    AlignedBuf slot_a, out_a, slot_snap, out_snap;
    slot_a.resize(1026u * 128u);
    out_a.resize(1024u * 128u, 0x99);
    std::vector<uint8_t*> slots(1026u), outs(1024u);
    for (uint32_t i = 0u; i < 1026u; ++i) slots[i] = slot_a.ptr + i * 128u;
    for (uint32_t i = 0u; i < 1024u; ++i) outs[i] = out_a.ptr + i * 128u;
    for (uint32_t i = 0u; i < 974u; ++i) std::memcpy(slots[i], sp[50u + i], 128u);
    for (uint32_t r = 0u; r < 52u; ++r) std::memcpy(slots[974u + r], rp[r], 128u);
    slot_snap.resize(slot_a.len);
    out_snap.resize(out_a.len);
    std::memcpy(slot_snap.ptr, slot_a.ptr, slot_a.len);
    std::memcpy(out_snap.ptr, out_a.ptr, out_a.len);

    // Role mismatch, pkt_count < K, pkt_count > K+2, duplicate ID, unsorted ID, misaligned slot
    {
        serval_v2_options_t enc_role = o;
        enc_role.role = SERVAL_V2_ROLE_ENCODER;
        REQUIRE(serval_fountain_v2_decode_block(&enc_role, pids.data(), slots.data(), 1026u, outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }
    REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1023u, outs.data(), ws.ptr, ws.len) ==
            SERVAL_STATUS_NEED_MORE_PACKETS);
    REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1027u, outs.data(), ws.ptr, ws.len) ==
            SERVAL_STATUS_INVALID_ARGUMENT);
    {
        std::vector<uint32_t> dup = pids;
        dup[10] = dup[9];
        REQUIRE(serval_fountain_v2_decode_block(&o, dup.data(), slots.data(), 1026u, outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_DUPLICATE_PACKET);
        dup[10] = dup[9] - 1u;
        REQUIRE(serval_fountain_v2_decode_block(&o, dup.data(), slots.data(), 1026u, outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }
    {
        std::vector<uint8_t*> bad_slots = slots;
        bad_slots[5] = slots[5] + 8u;
        REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), bad_slots.data(), 1026u, outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_BAD_ALIGNMENT);
    }

    // Forbidden aliases in borrowing mode:
    // (1) partial overlap (+64 B into 128 B slot)
    {
        std::vector<uint8_t*> bad_outs = outs;
        bad_outs[0] = slots[974] + 64u;
        REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1026u, bad_outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }
    // (2) missing source aliasing a surviving systematic slot (slot 0 holds sys ID 50!)
    {
        std::vector<uint8_t*> bad_outs = outs;
        bad_outs[0] = slots[0];
        REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1026u, bad_outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }
    // (3) surviving source 51 aliasing surviving source 50's slot
    {
        std::vector<uint8_t*> bad_outs = outs;
        bad_outs[51] = slots[0];
        REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1026u, bad_outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }
    // (4) non-borrowing mode rejecting even surviving identity alias
    {
        serval_v2_options_t nb = o;
        nb.flags = 0u;
        size_t nb_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&nb, &nb_ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf nb_ws;
        nb_ws.resize(nb_ws_sz);
        std::vector<uint8_t*> alias_outs = outs;
        alias_outs[50] = slots[0];
        REQUIRE(serval_fountain_v2_decode_block(&nb, pids.data(), slots.data(), 1026u, alias_outs.data(), nb_ws.ptr, nb_ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }
    // Confirm ZERO bytes touched by all preflight rejections!
    REQUIRE(std::memcmp(slot_a.ptr, slot_snap.ptr, slot_a.len) == 0);
    REQUIRE(std::memcmp(out_a.ptr, out_snap.ptr, out_a.len) == 0);

    // 7d. Corruption atomicity: flip 1 bit in strip 1 (byte 77 of repair slot 975, so strip 0 passes and strip 1 fails!)
    slots[975][77] ^= 0x04u;
    REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1026u, outs.data(), ws.ptr, ws.len) ==
            SERVAL_STATUS_INCONSISTENT_EQUATION);
    // Surviving systematic slots [0..973] AND disjoint out_sources[0..1023] MUST remain 100% untouched!
    REQUIRE(std::memcmp(slot_a.ptr, slot_snap.ptr, 974u * 128u) == 0);
    REQUIRE(std::memcmp(out_a.ptr, out_snap.ptr, out_a.len) == 0);

    // Also test non-borrowing corruption atomicity (BOTH pkt_slots and out_sources 100% untouched!)
    {
        std::memcpy(slot_a.ptr, slot_snap.ptr, slot_a.len);
        slots[975][77] ^= 0x04u;
        AlignedBuf corrupt_snap;
        corrupt_snap.resize(slot_a.len);
        std::memcpy(corrupt_snap.ptr, slot_a.ptr, slot_a.len);

        serval_v2_options_t nb = o;
        nb.flags = 0u;
        size_t nb_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&nb, &nb_ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf nb_ws;
        nb_ws.resize(nb_ws_sz);
        REQUIRE(serval_fountain_v2_decode_block(&nb, pids.data(), slots.data(), 1026u, outs.data(), nb_ws.ptr, nb_ws.len) ==
                SERVAL_STATUS_INCONSISTENT_EQUATION);
        REQUIRE(std::memcmp(slot_a.ptr, corrupt_snap.ptr, slot_a.len) == 0);
        REQUIRE(std::memcmp(out_a.ptr, out_snap.ptr, out_a.len) == 0);
    }

    // Restore clean repair -> succeeds bit-exact!
    std::memcpy(slot_a.ptr, slot_snap.ptr, slot_a.len);
    REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1026u, outs.data(), ws.ptr, ws.len) ==
            SERVAL_STATUS_OK);
    for (uint32_t i = 0u; i < 1024u; ++i) {
        REQUIRE(std::memcmp(outs[i], sp[i], 128u) == 0);
    }

    // 7e. Partial borrow flags (BORROW_SOURCE alone / BORROW_REPAIR alone) use non-borrowing staging,
    //     reject any aliasing, AND accept +1 B unaligned pkt_slots / out_sources!
    for (uint32_t partial_flag : {SERVAL_V2_FLAG_BORROW_SOURCE, SERVAL_V2_FLAG_BORROW_REPAIR}) {
        serval_v2_options_t pb = o;
        pb.flags = partial_flag;
        size_t pb_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&pb, &pb_ws_sz) == SERVAL_STATUS_OK);
        REQUIRE(pb_ws_sz == ws_sz + 1026u * 128u);
        AlignedBuf pb_ws;
        pb_ws.resize(pb_ws_sz);

        // Rejects identity alias under partial borrow
        std::vector<uint8_t*> alias_outs = outs;
        alias_outs[50] = slots[0];
        REQUIRE(serval_fountain_v2_decode_block(&pb, pids.data(), slots.data(), 1026u,
                                                alias_outs.data(), pb_ws.ptr, pb_ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);

        // Accepts unaligned (+1 B) buffers cleanly
        std::vector<uint8_t> unal_slots_raw(1026u * 129u + 16u, 0u);
        std::vector<uint8_t> unal_outs_raw(1024u * 129u + 16u, 0x55u);
        std::vector<uint8_t*> u_slots(1026u), u_outs(1024u);
        for (uint32_t i = 0u; i < 1026u; ++i) {
            u_slots[i] = unal_slots_raw.data() + 1u + static_cast<size_t>(i) * 129u;
            std::memcpy(u_slots[i], slot_snap.ptr + static_cast<size_t>(i) * 128u, 128u);
        }
        for (uint32_t i = 0u; i < 1024u; ++i) {
            u_outs[i] = unal_outs_raw.data() + 1u + static_cast<size_t>(i) * 129u;
        }
        REQUIRE(serval_fountain_v2_decode_block(&pb, pids.data(), u_slots.data(), 1026u,
                                                u_outs.data(), pb_ws.ptr, pb_ws.len) ==
                SERVAL_STATUS_OK);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            REQUIRE(std::memcmp(u_outs[i], sp[i], 128u) == 0);
        }
    }

    // 7f. Zero-loss + 2 redundant repairs (pkt_count = K+2, num_surv_sys = K): verifies both repairs!
    {
        std::vector<uint32_t> z_pids;
        for (uint32_t i = 0u; i < 1024u; ++i) z_pids.push_back(i);
        z_pids.push_back(ok_rids[0]);
        z_pids.push_back(ok_rids[1]);

        AlignedBuf z_slot_a, z_out_a, z_out_snap;
        z_slot_a.resize(1026u * 128u);
        z_out_a.resize(1024u * 128u, 0xAA);
        z_out_snap.resize(1024u * 128u, 0xAA);
        std::vector<uint8_t*> z_slots(1026u), z_outs(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            z_slots[i] = z_slot_a.ptr + static_cast<size_t>(i) * 128u;
            std::memcpy(z_slots[i], sp[i], 128u);
            z_outs[i] = z_out_a.ptr + static_cast<size_t>(i) * 128u;
        }
        z_slots[1024] = z_slot_a.ptr + 1024u * 128u;
        z_slots[1025] = z_slot_a.ptr + 1025u * 128u;
        std::memcpy(z_slots[1024], rp[0], 128u);
        std::memcpy(z_slots[1025], rp[1], 128u);

        // Corrupt redundant repair 1 on strip 1 -> INCONSISTENT_EQUATION with 0 mutations!
        z_slots[1025][88] ^= 0x80u;
        REQUIRE(serval_fountain_v2_decode_block(&o, z_pids.data(), z_slots.data(), 1026u,
                                                z_outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_INCONSISTENT_EQUATION);
        REQUIRE(std::memcmp(z_out_a.ptr, z_out_snap.ptr, z_out_a.len) == 0);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            REQUIRE(std::memcmp(z_slots[i], sp[i], 128u) == 0);
        }

        // Clean redundant repairs -> OK!
        z_slots[1025][88] ^= 0x80u;
        REQUIRE(serval_fountain_v2_decode_block(&o, z_pids.data(), z_slots.data(), 1026u,
                                                z_outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_OK);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            REQUIRE(std::memcmp(z_outs[i], sp[i], 128u) == 0);
        }

        // opts overlapping workspace / pkt_slots / out_sources rejected in decode_block
        serval_v2_options_t* ws_opts = reinterpret_cast<serval_v2_options_t*>(ws.ptr + 64u);
        std::memcpy(ws_opts, &o, sizeof(o));
        REQUIRE(serval_fountain_v2_decode_block(ws_opts, z_pids.data(), z_slots.data(), 1026u,
                                                z_outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_INVALID_ARGUMENT);
    }

    // 7g. Non-borrowing read/read input overlap permitted (shared zero buffer + pkt_slots overlapping pkt_ids),
    //     while writable out_sources overlapping any shared input slot is STILL rejected!
    {
        serval_v2_options_t nb = o;
        nb.flags = 0u;
        nb.packet_bytes = 64u;
        size_t nb_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&nb, &nb_ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf nb_ws, shared_zero, rep_buf, nb_out;
        nb_ws.resize(nb_ws_sz);
        shared_zero.resize(64u, 0u);
        rep_buf.resize(16u * 64u, 0u);
        nb_out.resize(1024u * 64u, 0xCCu);

        // Source 0..1022 are all identical zeros sharing ONE buffer; source 1023 shares read-only bytes with pkt_ids!
        std::vector<uint32_t> r_pids(1024u);
        for (uint32_t i = 0u; i < 1008u; ++i) r_pids[i] = i;
        for (uint32_t r = 0u; r < 16u; ++r) r_pids[1008u + r] = 1024u + r;

        std::vector<const uint8_t*> enc_sp(1024u, shared_zero.ptr);
        enc_sp[0] = reinterpret_cast<const uint8_t*>(r_pids.data());  // read-only overlap with pkt_ids!
        std::vector<uint32_t> enc_rids(16u);
        std::vector<uint8_t*> enc_rp(16u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            enc_rids[r] = 1024u + r;
            enc_rp[r] = rep_buf.ptr + static_cast<size_t>(r) * 64u;
        }
        REQUIRE(serval_fountain_v2_encode_block(&nb, enc_sp.data(), enc_rids.data(), enc_rp.data(), 16u,
                                                nb_ws.ptr, nb_ws.len) == SERVAL_STATUS_OK);

        std::vector<uint8_t*> r_slots(1024u);
        r_slots[0] = reinterpret_cast<uint8_t*>(r_pids.data());       // overlaps read-only pkt_ids!
        for (uint32_t i = 1u; i < 1008u; ++i) r_slots[i] = shared_zero.ptr;  // 1007 duplicate read-only pointers!
        for (uint32_t r = 0u; r < 16u; ++r) r_slots[1008u + r] = enc_rp[r];
        std::vector<uint8_t*> r_outs(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) r_outs[i] = nb_out.ptr + static_cast<size_t>(i) * 64u;

        // Writable out_sources aliasing shared_zero STILL rejected!
        {
            std::vector<uint8_t*> bad_outs = r_outs;
            bad_outs[5] = shared_zero.ptr;
            REQUIRE(serval_fountain_v2_decode_block(&nb, r_pids.data(), r_slots.data(), 1024u,
                                                    bad_outs.data(), nb_ws.ptr, nb_ws.len) ==
                    SERVAL_STATUS_INVALID_ARGUMENT);
        }

        // Shared read-only inputs decode bit-exact!
        REQUIRE(serval_fountain_v2_decode_block(&nb, r_pids.data(), r_slots.data(), 1024u,
                                                r_outs.data(), nb_ws.ptr, nb_ws.len) == SERVAL_STATUS_OK);
        REQUIRE(std::memcmp(r_outs[0], r_pids.data(), 64u) == 0);
        for (uint32_t i = 1u; i < 1024u; ++i) {
            REQUIRE(std::memcmp(r_outs[i], shared_zero.ptr, 64u) == 0);
        }
    }

    // 7h. In-place aliased borrowing INCONSISTENT_EQUATION: surviving systematic slots stay 100% untouched!
    {
        std::memcpy(slot_a.ptr, slot_snap.ptr, slot_a.len);
        std::vector<uint8_t*> alias_outs(1024u);
        for (uint32_t i = 0u; i < 974u; ++i) alias_outs[50u + i] = slots[i];        // surviving identity
        for (uint32_t i = 0u; i < 50u; ++i)  alias_outs[i] = slots[974u + 49u - i]; // missing -> repair slots
        slots[975][77] ^= 0x04u;  // strip-1 corruption
        REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1026u,
                                                alias_outs.data(), ws.ptr, ws.len) ==
                SERVAL_STATUS_INCONSISTENT_EQUATION);
        // All 974 surviving systematic slots [0..973] MUST remain 100% bit-exact untouched!
        REQUIRE(std::memcmp(slot_a.ptr, slot_snap.ptr, 974u * 128u) == 0);
    }

    // 7i. Public decode_block symbolic NEED_MORE_PACKETS (free_f=49 > 48, 0 mutations) AND
    //     direct binary Q_bot_panels consistency failure (q_chk=1 -> INCONSISTENT_EQUATION)!
#if !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)
    {
        using namespace serval::v2::fountain;
        serval_v2_options_t qo{};
        REQUIRE(serval_fountain_v2_config_default(&qo, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
        qo.k = 1024u;
        qo.packet_bytes = 64u;
        qo.u_cap = 192u;
        qo.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR | SERVAL_V2_FLAG_REF_SHAKE128;

        PcParams pm{};
        REQUIRE(get_pc_params(1024u, &pm));
        Options io{};
        REQUIRE(pc_config_default_internal(&io, kProfileBlockPc) == kStatusOk);
        io.k = 1024u;
        io.u_cap = 192u;
        io.flags = kFlagBorrowSource | kFlagBorrowRepair | kFlagRefShake128;
        PcPrfKeys rk{};
        derive_pc_prf_keys(io, &rk);

        // Select first 1,025 repairs >= 1024 avoiding active columns [956, 1040)
        std::vector<uint32_t> q_ids;
        q_ids.reserve(1025u);
        for (uint32_t id = 1024u; q_ids.size() < 1025u; ++id) {
            uint16_t c[6];
            uint8_t d = 0u;
            REQUIRE(sample_pc_support(pm, rk, id, c, &d) == kStatusOk);
            bool avoid = false;
            for (uint32_t j = 0u; j < d; ++j) {
                if (c[j] >= 956u && c[j] < 1040u) { avoid = true; break; }
            }
            if (!avoid) q_ids.push_back(id);
        }
        REQUIRE(q_ids.size() == 1025u && q_ids[1023] == 2388u && q_ids[1024] == 2389u && q_ids[2] == 1027u);

        size_t q_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&qo, &q_ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf q_ws, q_src, q_slot_a, q_slot_snap, q_out_a, q_out_snap;
        q_ws.resize(q_ws_sz);
        q_src.resize(1024u * 64u);
        for (size_t i = 0u; i < q_src.len; ++i) q_src.ptr[i] = static_cast<uint8_t>(rng.next_u64());
        std::vector<const uint8_t*> q_sp(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) q_sp[i] = q_src.ptr + static_cast<size_t>(i) * 64u;

        q_slot_a.resize(1026u * 64u, 0x5Au);
        std::vector<uint8_t*> q_slots(1026u);
        for (uint32_t i = 0u; i < 1026u; ++i) q_slots[i] = q_slot_a.ptr + static_cast<size_t>(i) * 64u;
        REQUIRE(serval_fountain_v2_encode_block(&qo, q_sp.data(), q_ids.data(), q_slots.data(), 1025u,
                                                q_ws.ptr, q_ws.len) == SERVAL_STATUS_OK);

        q_slot_snap.resize(q_slot_a.len);
        std::memcpy(q_slot_snap.ptr, q_slot_a.ptr, q_slot_a.len);
        q_out_a.resize(1024u * 64u, 0x3Cu);
        q_out_snap.resize(1024u * 64u, 0x3Cu);
        std::vector<uint8_t*> q_outs(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) q_outs[i] = q_out_a.ptr + static_cast<size_t>(i) * 64u;

        // Verify exact symbolic dimensions: 1,024 pkts -> u=152, rank=103, free=49 -> NEED_MORE_PACKETS!
        uint32_t u1 = 0u, r1 = 0u, f1 = 0u;
        REQUIRE(pc_peel_only_for_verify(io, q_ids.data(), 1024u, &u1, &r1, &f1, nullptr, q_ws.ptr, q_ws.len) ==
                kStatusNeedMorePackets);
        REQUIRE(u1 == 152u && r1 == 103u && f1 == 49u);

        // Public decode_block returns NEED_MORE_PACKETS with ZERO payload mutation!
        REQUIRE(serval_fountain_v2_decode_block(&qo, q_ids.data(), q_slots.data(), 1024u,
                                                q_outs.data(), q_ws.ptr, q_ws.len) ==
                SERVAL_STATUS_NEED_MORE_PACKETS);
        REQUIRE(std::memcmp(q_slot_a.ptr, q_slot_snap.ptr, q_slot_a.len) == 0);
        REQUIRE(std::memcmp(q_out_a.ptr, q_out_snap.ptr, q_out_a.len) == 0);

        // 1,025 pkts -> u=152, q=105, rank=104, free=48, q_chk=1 -> clean decode succeeds!
        uint32_t u2 = 0u, r2 = 0u, f2 = 0u;
        REQUIRE(pc_peel_only_for_verify(io, q_ids.data(), 1025u, &u2, &r2, &f2, nullptr, q_ws.ptr, q_ws.len) ==
                kStatusOk);
        REQUIRE(u2 == 152u && r2 == 104u && f2 == 48u);

        REQUIRE(serval_fountain_v2_decode_block(&qo, q_ids.data(), q_slots.data(), 1025u,
                                                q_outs.data(), q_ws.ptr, q_ws.len) == SERVAL_STATUS_OK);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            REQUIRE(std::memcmp(q_outs[i], q_sp[i], 64u) == 0);
        }

        // Flip 1 bit in pkt idx 2 (id=1027) -> triggers binary Q_bot_panels check -> INCONSISTENT_EQUATION!
        std::memcpy(q_slot_a.ptr, q_slot_snap.ptr, q_slot_a.len);
        std::memcpy(q_out_a.ptr, q_out_snap.ptr, q_out_a.len);
        q_slots[2][17] ^= 0x01u;
        REQUIRE(serval_fountain_v2_decode_block(&qo, q_ids.data(), q_slots.data(), 1025u,
                                                q_outs.data(), q_ws.ptr, q_ws.len) ==
                SERVAL_STATUS_INCONSISTENT_EQUATION);
        REQUIRE(std::memcmp(q_out_a.ptr, q_out_snap.ptr, q_out_a.len) == 0);
    }
#endif
}

// ============================================================================
// [Test 8] S-4b BLOCK_P32 (profile = 4, h = 32): Ref Mhashes, Prod KATs, RAM & Parity
// ============================================================================

void test_8_block_p32_kats_ram_and_parity() {
    std::printf("[Test 8] S-4b BLOCK_P32 (h=32): pack_2b Mhashes, prod KATs, RAM budgets & ISA parity...\n");

    const auto isas = host_test_isas();

#if !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY) && \
    defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    // 8a. Exact reproduction of ALL 3 pack_2b:670-674 reference Mhashes + compiled plan ceilings!
    {
        struct RefExpect { uint32_t k; const char* mhash; size_t plan_lim; };
        const RefExpect refs[3] = {
            { 1024u, "2d4d983f42996f5031141627",  23360u},
            { 4096u, "d4306ed0a4f81a1f20c6ea5d",  95744u},
            {16384u, "ea278ad40898e4fb29c3c7cd", 377792u},
        };
        for (const auto& re : refs) {
            AlignedBuf ws;
            ws.resize(size_t{4u} * 1024u * 1024u);
            for (uint32_t isa : isas) {
                char hex[25] = {};
                bool hot_eq = false;
                size_t plan_b = 0u;
                const int32_t rc = serval::v2::fountain::p32_verify_ref_mhash_for_verify(
                    re.k, isa, hex, &hot_eq, &plan_b, ws.ptr, ws.len);
                REQUIRE(rc == 0);
                REQUIRE(hot_eq);
                REQUIRE(plan_b <= re.plan_lim);
                if (std::strcmp(hex, re.mhash) != 0) {
                    std::fprintf(stderr, "P32 ref Mhash mismatch K=%u isa=%u: got %s expected %s\n",
                                 re.k, isa, hex, re.mhash);
                    REQUIRE(false);
                }
            }
            std::printf("  [OK] P32-REF K=%5u: Mhash=%s EXACT MATCH across %zu ISAs!\n",
                        re.k, re.mhash, isas.size());
        }
    }
#endif

    // 8b. Exact decoder RAM budgets (<= 1,588,224 / 6,282,240 / 25,758,976 B) & Production HKDF+SipHash KATs!
    struct ProdExpect {
        uint32_t k;
        uint32_t u_cap;
        size_t   ram_limit;
        uint32_t first_rep_id;
        uint64_t first_rep_lane0;
    };
    const ProdExpect prods[3] = {
        { 1024u, 192u,  1588224u,  1041u, UINT64_C(0x48504f4441c2be49)},
        { 4096u, 416u,  6282240u,  4113u, UINT64_C(0x3631fc5339642955)},
        {16384u, 800u, 25758976u, 16401u, UINT64_C(0xddc0e332b6565639)},
    };

    for (const auto& pe : prods) {
        serval_v2_options_t o{};
        REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_P32) == SERVAL_STATUS_OK);
        o.k = pe.k;
        o.packet_bytes = 1408u;
        o.stripe_group_count = 1u;
        o.u_cap = pe.u_cap;
        o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
        o.session_epoch = 1u;
        o.attempt = 0u;
        for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>(i);

        size_t ws_1408 = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_1408) == SERVAL_STATUS_OK);
        const size_t ord_ram = ws_1408 + (static_cast<size_t>(pe.k) + 2u) * 1408u;
        std::printf("  P32 K=%5u u_cap=%3u: ws=%7zu B, total_ram=%8zu B (%.5fx <= %zu B)\n",
                    pe.k, pe.u_cap, ws_1408, ord_ram,
                    static_cast<double>(ord_ram) / static_cast<double>(static_cast<size_t>(pe.k) * 1408u),
                    pe.ram_limit);
        REQUIRE(ord_ram <= pe.ram_limit);

        // Exact production HKDF+SipHash KAT (S=64 B, lane0 deterministic payload matching oracle_s4b_p32.py:1116!)
        o.packet_bytes = 64u;
        size_t ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf ws, src_buf, rep_buf, slot_buf, out_buf;
        ws.resize(ws_sz);
        src_buf.resize(static_cast<size_t>(pe.k) * 64u, 0u);
        std::vector<const uint8_t*> sp(pe.k);
        for (uint32_t i = 0u; i < pe.k; ++i) {
            const uint64_t v = (UINT64_C(0x9E3779B97F4A7C15) * (static_cast<uint64_t>(i) + 1u)) ^
                               (static_cast<uint64_t>(pe.k) << 16u);
            uint8_t* p = src_buf.ptr + static_cast<size_t>(i) * 64u;
            for (uint32_t b = 0u; b < 8u; ++b) p[b] = static_cast<uint8_t>((v >> (8u * b)) & 0xFFu);
            for (uint32_t b = 8u; b < 64u; ++b) p[b] = static_cast<uint8_t>((v >> (b & 56u)) ^ (i + b));
            sp[i] = p;
        }

        // 1% surviving systematics (every 100th packet) + 99% repairs starting at pe.first_rep_id
        std::vector<uint32_t> surv_ids;
        for (uint32_t i = 0u; i < pe.k; i += 100u) surv_ids.push_back(i);
        const uint32_t nrep = pe.k - static_cast<uint32_t>(surv_ids.size()) + 1u;  // +1 for corruption test
        std::vector<uint32_t> rids(nrep);
        rep_buf.resize(static_cast<size_t>(nrep) * 64u, 0u);
        std::vector<uint8_t*> rptrs(nrep);
        for (uint32_t r = 0u; r < nrep; ++r) {
            rids[r] = pe.first_rep_id + 3u * r;
            rptrs[r] = rep_buf.ptr + static_cast<size_t>(r) * 64u;
        }

        // Encode under every ISA and verify exact first_repair_lane0 KAT & cross-ISA bit identity!
        AlignedBuf rep_ref;
        rep_ref.resize(rep_buf.len, 0u);
        for (size_t ii = 0u; ii < isas.size(); ++ii) {
            o.isa = isas[ii];
            std::memset(rep_buf.ptr, 0, rep_buf.len);
            REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rptrs.data(),
                                                    nrep, ws.ptr, ws.len) == SERVAL_STATUS_OK);
            uint64_t got_lane0 = 0u;
            for (uint32_t b = 0u; b < 8u; ++b) got_lane0 |= static_cast<uint64_t>(rptrs[0][b]) << (8u * b);
            if (got_lane0 != pe.first_rep_lane0) {
                std::fprintf(stderr, "P32-PROD K=%u isa=%u rep0 mismatch: got 0x%016llx exp 0x%016llx\n",
                             pe.k, o.isa, static_cast<unsigned long long>(got_lane0),
                             static_cast<unsigned long long>(pe.first_rep_lane0));
                REQUIRE(false);
            }
            if (ii == 0u) std::memcpy(rep_ref.ptr, rep_buf.ptr, rep_buf.len);
            else REQUIRE(std::memcmp(rep_ref.ptr, rep_buf.ptr, rep_buf.len) == 0);
        }

        // Decode at +0 (exact K packets, 99% loss) across all ISAs!
        const uint32_t m_plus0 = pe.k;
        slot_buf.resize(static_cast<size_t>(pe.k + 2u) * 64u, 0u);
        out_buf.resize(static_cast<size_t>(pe.k) * 64u, 0xCCu);
        std::vector<uint32_t> pids(pe.k + 1u);
        std::vector<uint8_t*> slots(pe.k + 2u), outs(pe.k);
        for (uint32_t m = 0u; m < pe.k + 2u; ++m) slots[m] = slot_buf.ptr + static_cast<size_t>(m) * 64u;
        for (uint32_t i = 0u; i < pe.k; ++i) outs[i] = out_buf.ptr + static_cast<size_t>(i) * 64u;

        for (uint32_t isa : isas) {
            o.isa = isa;
            uint32_t cur = 0u;
            for (uint32_t sid : surv_ids) {
                pids[cur] = sid;
                std::memcpy(slots[cur], sp[sid], 64u);
                ++cur;
            }
            for (uint32_t r = 0u; r < nrep - 1u; ++r) {
                pids[cur] = rids[r];
                std::memcpy(slots[cur], rptrs[r], 64u);
                ++cur;
            }
            REQUIRE(cur == m_plus0);
            std::memset(out_buf.ptr, 0xCC, out_buf.len);
            REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), m_plus0,
                                                    outs.data(), ws.ptr, ws.len) == SERVAL_STATUS_OK);
            for (uint32_t i = 0u; i < pe.k; ++i) {
                REQUIRE(std::memcmp(outs[i], sp[i], 64u) == 0);
            }
        }

        // 1-bit flip rejection at +1 packet (atomicity: out_buf untouched!)
        {
            o.isa = isas.back();
            uint32_t cur = 0u;
            for (uint32_t sid : surv_ids) { pids[cur] = sid; std::memcpy(slots[cur], sp[sid], 64u); ++cur; }
            for (uint32_t r = 0u; r < nrep; ++r) { pids[cur] = rids[r]; std::memcpy(slots[cur], rptrs[r], 64u); ++cur; }
            slots[cur - 1u][0] ^= 0x01u;
            std::memset(out_buf.ptr, 0x5Au, out_buf.len);
            REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), cur,
                                                    outs.data(), ws.ptr, ws.len) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            for (size_t b = 0u; b < out_buf.len; ++b) REQUIRE(out_buf.ptr[b] == 0x5Au);
        }
    }

    // 8c. Multi-strip S=1408 B + low-loss (10% loss) + non-borrowing round-trip @ K=1024
    {
        serval_v2_options_t o{};
        REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_P32) == SERVAL_STATUS_OK);
        o.k = 1024u;
        o.packet_bytes = 1408u;
        o.stripe_group_count = 1u;
        o.flags = 0u;  // Non-borrowing!
        o.session_epoch = 7u;
        for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>(i * 3u + 11u);
        size_t ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf ws, src_buf, rep_buf, out_buf;
        ws.resize(ws_sz);
        src_buf.resize(1024u * 1408u);
        for (size_t i = 0u; i < src_buf.len; ++i) src_buf.ptr[i] = static_cast<uint8_t>(i * 73u + 5u);
        std::vector<const uint8_t*> sp(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) sp[i] = src_buf.ptr + static_cast<size_t>(i) * 1408u;
        const uint32_t lost = 102u;
        std::vector<uint32_t> rids(lost);
        rep_buf.resize(static_cast<size_t>(lost) * 1408u);
        std::vector<uint8_t*> rptrs(lost);
        for (uint32_t r = 0u; r < lost; ++r) { rids[r] = 1024u + r; rptrs[r] = rep_buf.ptr + static_cast<size_t>(r) * 1408u; }
        REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rptrs.data(),
                                                lost, ws.ptr, ws.len) == SERVAL_STATUS_OK);
        std::vector<uint32_t> pids(1024u);
        std::vector<uint8_t*> slots(1024u), outs(1024u);
        out_buf.resize(1024u * 1408u, 0xEEu);
        for (uint32_t i = 0u; i < 1024u; ++i) outs[i] = out_buf.ptr + static_cast<size_t>(i) * 1408u;
        uint32_t cur = 0u;
        for (uint32_t i = lost; i < 1024u; ++i) {
            pids[cur] = i;
            slots[cur] = const_cast<uint8_t*>(sp[i]);
            ++cur;
        }
        for (uint32_t r = 0u; r < lost; ++r) { pids[cur] = rids[r]; slots[cur] = rptrs[r]; ++cur; }
        REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1024u,
                                                outs.data(), ws.ptr, ws.len) == SERVAL_STATUS_OK);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            REQUIRE(std::memcmp(outs[i], sp[i], 1408u) == 0);
        }
    }
}

struct TestPyMt19937 {
    static constexpr uint32_t N = 624u;
    static constexpr uint32_t M = 397u;
    uint32_t mt[N];
    uint32_t idx;

    void init_seed_u32(uint32_t seed) noexcept {
        uint32_t key[1] = {seed};
        mt[0] = 19650218u;
        for (uint32_t mti = 1u; mti < N; ++mti) {
            mt[mti] = 1812433253u * (mt[mti - 1u] ^ (mt[mti - 1u] >> 30u)) + mti;
        }
        uint32_t i = 1u, j = 0u;
        for (uint32_t kk = N; kk > 0u; --kk) {
            mt[i] = (mt[i] ^ ((mt[i - 1u] ^ (mt[i - 1u] >> 30u)) * 1664525u)) + key[j] + j;
            ++i; ++j;
            if (i >= N) { mt[0] = mt[N - 1u]; i = 1u; }
            if (j >= 1u) j = 0u;
        }
        for (uint32_t kk = N - 1u; kk > 0u; --kk) {
            mt[i] = (mt[i] ^ ((mt[i - 1u] ^ (mt[i - 1u] >> 30u)) * 1566083941u)) - i;
            ++i;
            if (i >= N) { mt[0] = mt[N - 1u]; i = 1u; }
        }
        mt[0] = 0x80000000u;
        idx = N;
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

    uint32_t getrandbits(uint32_t bits) noexcept {
        return next_u32() >> (32u - bits);
    }
};

void test_9_s5_experimental_profiles_and_g_batching() {
    std::printf("[Test 9] S-5 Experimental Profiles (101/102/103) & g=1..32 Batching...\n");

    // 9a. g in {1, 2, 4, 8, 16, 22, 32} @ S=64 B RAM accounting & bit-exact parity (always active!)
    {
        struct GBudget { uint32_t k; uint32_t g; size_t max_total; };
        const GBudget kGBudgets[] = {
            {1024u,  1u,  215296u}, {1024u,  8u,  674944u}, {1024u, 16u, 1200256u},
            {1024u, 22u, 1594240u}, {1024u, 32u, 2250880u},
            {4096u,  1u,  763904u}, {4096u,  8u, 2599808u}, {4096u, 16u, 4697984u},
            {4096u, 22u, 6271616u}, {4096u, 32u, 8894336u},
            {16384u, 1u, 3719296u}, {16384u, 8u, 11060224u}, {16384u, 16u, 19449856u},
            {16384u, 22u, 25742080u}, {16384u, 32u, 36229120u},
        };
        for (const auto& gb : kGBudgets) {
            serval_v2_options_t o{};
            REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
            o.k = gb.k;
            o.packet_bytes = 64u;
            o.stripe_group_count = gb.g;
            o.u_cap = 0u;
            size_t ws = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws) == SERVAL_STATUS_OK);
            const size_t total = ws + (static_cast<size_t>(gb.k) + 2u) * 64u * gb.g;
            REQUIRE(total <= gb.max_total);
        }
        // Verify bit-exact g=22 @ S=64 B == g=1 @ S=1408 B on BLOCK_P32!
        serval_v2_options_t o1{}, o22{};
        REQUIRE(serval_fountain_v2_config_default(&o1, SERVAL_WIRE_V2_BLOCK_P32) == SERVAL_STATUS_OK);
        o1.k = 1024u; o1.packet_bytes = 1408u; o1.stripe_group_count = 1u; o1.session_epoch = 3u;
        o22 = o1; o22.packet_bytes = 64u; o22.stripe_group_count = 22u;
        size_t ws1 = 0u, ws22 = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o1, &ws1) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_v2_workspace_bytes(&o22, &ws22) == SERVAL_STATUS_OK);
        REQUIRE(ws1 == ws22);
        AlignedBuf wbuf, src_b, r1_b, r22_b;
        wbuf.resize(ws1);
        src_b.resize(1024u * 1408u);
        for (size_t i = 0u; i < src_b.len; ++i) src_b.ptr[i] = static_cast<uint8_t>(i * 19u + 7u);
        std::vector<const uint8_t*> sp(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) sp[i] = src_b.ptr + static_cast<size_t>(i) * 1408u;
        uint32_t rids[4] = {1024u, 1025u, 1026u, 1027u};
        r1_b.resize(4u * 1408u); r22_b.resize(4u * 1408u);
        uint8_t* rp1[4] = {r1_b.ptr, r1_b.ptr + 1408u, r1_b.ptr + 2816u, r1_b.ptr + 4224u};
        uint8_t* rp22[4] = {r22_b.ptr, r22_b.ptr + 1408u, r22_b.ptr + 2816u, r22_b.ptr + 4224u};
        REQUIRE(serval_fountain_v2_encode_block(&o1, sp.data(), rids, rp1, 4u, wbuf.ptr, wbuf.len) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_v2_encode_block(&o22, sp.data(), rids, rp22, 4u, wbuf.ptr, wbuf.len) == SERVAL_STATUS_OK);
        REQUIRE(std::memcmp(r1_b.ptr, r22_b.ptr, 4u * 1408u) == 0);
    }

#if !(defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2)
    // When SERVAL_ENABLE_EXPERIMENTAL_V2=OFF, profiles 101/102/103 MUST fail closed with UNSUPPORTED!
    const uint32_t exp_profs[3] = {
        SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL,
        SERVAL_WIRE_V2_BLOCK_B32_HEAVY,
        SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT,
    };
    for (uint32_t p : exp_profs) {
        serval_v2_options_t o{};
        REQUIRE(serval_fountain_v2_config_default(&o, p) == SERVAL_STATUS_UNSUPPORTED);
        o.struct_size = sizeof(serval_v2_options_t);
        o.abi_version = SERVAL_C_ABI_VERSION;
        o.profile = p;
        o.k = (p == SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL) ? 128u : 1024u;
        o.packet_bytes = 64u;
        o.stripe_group_count = 1u;
        o.isa = SERVAL_V2_ISA_AUTO;
        size_t ws = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws) == SERVAL_STATUS_UNSUPPORTED);
        AlignedBuf dummy_ws; dummy_ws.resize(4096u);
        REQUIRE(serval_fountain_v2_encode_block(&o, nullptr, nullptr, nullptr, 0u, dummy_ws.ptr, dummy_ws.len) == SERVAL_STATUS_UNSUPPORTED);
        REQUIRE(serval_fountain_v2_decode_block(&o, nullptr, nullptr, 0u, nullptr, dummy_ws.ptr, dummy_ws.len) == SERVAL_STATUS_UNSUPPORTED);
    }
    std::printf("  [OK] Experimental S-5 profiles cleanly gated OFF (SERVAL_STATUS_UNSUPPORTED).\n");
#else
    const auto kTestIsas = host_test_isas();

#if !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY) && \
    defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    // 9b. Exhaustive GF16 (all 65,535) + GF32 inverses + SIMD GF16/GF32 kernel parity!
    REQUIRE(serval::v2::fountain::s5_verify_gf16_gf32_inverses_for_verify());
    {
        const auto& kSc = *serval::v2::fountain::select_v2_fountain_kernels(SERVAL_ISA_SCALAR);
        const size_t lens[3] = {64u, 72u, 132u};
        for (size_t len : lens) {
            AlignedBuf src, dst_ref, dst_cur;
            src.resize(256u); dst_ref.resize(256u); dst_cur.resize(256u);
            for (size_t i = 0u; i < 256u; ++i) {
                src.ptr[i] = static_cast<uint8_t>(i * 37u + 13u);
                dst_ref.ptr[i] = static_cast<uint8_t>(i * 53u + 91u);
            }
            const uint16_t s16 = 0xA573u;
            const uint32_t s32 = 0xDEADBEEFu;
            AlignedBuf dst_ref2, dst_cur2;
            dst_ref2.resize(256u); dst_cur2.resize(256u);
            std::memcpy(dst_ref2.ptr, dst_ref.ptr, 256u);
            kSc.gf16_mul_add(dst_ref.ptr, src.ptr, len, s16);
            kSc.gf16_scale(dst_ref.ptr, len, 0x3C91u);
            kSc.gf32_mul_add(dst_ref2.ptr, src.ptr, len, s32);
            kSc.gf32_scale(dst_ref2.ptr, len, 0x7123CAFEu);

            for (uint32_t isa : kTestIsas) {
                if (!serval_isa_supported(isa)) continue;
                const auto* kt = serval::v2::fountain::select_v2_fountain_kernels(isa);
                REQUIRE(kt != nullptr);
                for (size_t i = 0u; i < 256u; ++i) dst_cur.ptr[i] = static_cast<uint8_t>(i * 53u + 91u);
                std::memcpy(dst_cur2.ptr, dst_cur.ptr, 256u);
                kt->gf16_mul_add(dst_cur.ptr, src.ptr, len, s16);
                kt->gf16_scale(dst_cur.ptr, len, 0x3C91u);
                kt->gf32_mul_add(dst_cur2.ptr, src.ptr, len, s32);
                kt->gf32_scale(dst_cur2.ptr, len, 0x7123CAFEu);
                REQUIRE(std::memcmp(dst_cur.ptr, dst_ref.ptr, len) == 0);
                REQUIRE(std::memcmp(dst_cur2.ptr, dst_ref2.ptr, len) == 0);
            }
        }
    }
    std::printf("  [OK] All 65,535 GF16 inverses + GF32 inverses + GFNI SIMD parity PASS.\n");
#endif

    // 9c. BLOCK_CAUCHY_SMALL (101): K in {64, 128, 200, 256}, exact KATs, <= 70*K + 512 B RAM!
    {
        struct SmallKat { uint32_t k; uint32_t rep0_id; uint16_t rep0_lane0; size_t ram_cap; };
        const SmallKat kKats[4] = {
            { 64u, 65283u, 0xc70cu,  4992u},
            {128u, 65027u, 0x240cu,  9472u},
            {200u, 64739u, 0x1560u, 14512u},
            {256u, 64515u, 0x6011u, 18432u},
        };
        for (const auto& kc : kKats) {
            serval_v2_options_t o{};
            REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL) == SERVAL_STATUS_OK);
            o.k = kc.k;
            o.packet_bytes = 64u;
            o.stripe_group_count = 1u;
            size_t ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
            const size_t total_ram = ws_sz + static_cast<size_t>(kc.k) * 64u;
            REQUIRE(total_ram <= kc.ram_cap);
            std::printf("  [CAUCHY_SMALL 101] K=%3u: ws=%5zu B, total=%5zu B (<= %5zu B)\n",
                        kc.k, ws_sz, total_ram, kc.ram_cap);

            // Reproduce exact oracle_s5_s64b.py MT19937 source vector & 100%-loss high-ID repairs!
            TestPyMt19937 rng;
            rng.init_seed_u32(101000u + kc.k);
            AlignedBuf src_buf, rep_buf, out_buf, ws;
            src_buf.resize(static_cast<size_t>(kc.k) * 64u);
            rep_buf.resize(static_cast<size_t>(kc.k + 1u) * 64u);
            out_buf.resize(static_cast<size_t>(kc.k) * 64u);
            ws.resize(ws_sz);
            std::vector<const uint8_t*> sp(kc.k);
            for (uint32_t i = 0u; i < kc.k; ++i) {
                uint8_t* p = src_buf.ptr + static_cast<size_t>(i) * 64u;
                for (size_t b = 0u; b < 64u; ++b) p[b] = static_cast<uint8_t>((i * 17u + b * 11u) & 0xFFu);
                const uint16_t lane0 = static_cast<uint16_t>(rng.getrandbits(16u));
                p[0] = static_cast<uint8_t>(lane0 & 0xFFu);
                p[1] = static_cast<uint8_t>(lane0 >> 8u);
                sp[i] = p;
            }
            std::vector<uint32_t> rids(kc.k + 1u);
            std::vector<uint8_t*> rptrs(kc.k + 1u);
            for (uint32_t j = 0u; j < kc.k; ++j) {
                rids[j] = 65535u - kc.k + 1u - 3u * (kc.k - 1u - j);
                rptrs[j] = rep_buf.ptr + static_cast<size_t>(j) * 64u;
            }
            rids[kc.k] = kc.k + 7u;
            rptrs[kc.k] = rep_buf.ptr + static_cast<size_t>(kc.k) * 64u;
            REQUIRE(rids[0] == kc.rep0_id);

            for (uint32_t isa : kTestIsas) {
                if (!serval_isa_supported(isa)) continue;
                o.isa = isa;
                o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
                REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rptrs.data(),
                                                        kc.k + 1u, ws.ptr, ws.len) == SERVAL_STATUS_OK);
                const uint16_t got_lane0 = static_cast<uint16_t>(rptrs[0][0]) |
                                           (static_cast<uint16_t>(rptrs[0][1]) << 8u);
                REQUIRE(got_lane0 == kc.rep0_lane0);

                // 100% loss strictly in-place borrowing (out_sources[i] == slots[i])!
                AlignedBuf work_slots;
                work_slots.resize(static_cast<size_t>(kc.k) * 64u);
                std::memcpy(work_slots.ptr, rep_buf.ptr, static_cast<size_t>(kc.k) * 64u);
                std::vector<uint8_t*> slots(kc.k);
                for (uint32_t j = 0u; j < kc.k; ++j) slots[j] = work_slots.ptr + static_cast<size_t>(j) * 64u;
                REQUIRE(serval_fountain_v2_decode_block(&o, rids.data(), slots.data(), kc.k,
                                                        slots.data(), ws.ptr, ws.len) == SERVAL_STATUS_OK);
                for (uint32_t i = 0u; i < kc.k; ++i) {
                    REQUIRE(std::memcmp(slots[i], sp[i], 64u) == 0);
                }

                // 50% loss +1 non-borrowing + 1-bit flip rejection atomicity!
                o.flags = 0u;
                size_t nb_ws_sz = 0u;
                REQUIRE(serval_fountain_v2_workspace_bytes(&o, &nb_ws_sz) == SERVAL_STATUS_OK);
                AlignedBuf nb_ws; nb_ws.resize(nb_ws_sz);
                const uint32_t e = kc.k / 2u;
                std::vector<uint32_t> pids;
                std::vector<uint8_t*> pslots, outs(kc.k);
                for (uint32_t i = 0u; i < kc.k; ++i) outs[i] = out_buf.ptr + static_cast<size_t>(i) * 64u;
                for (uint32_t i = e; i < kc.k; ++i) { pids.push_back(i); pslots.push_back(const_cast<uint8_t*>(sp[i])); }
                for (uint32_t j = 0u; j < e + 1u; ++j) { pids.push_back(rids[j]); pslots.push_back(rptrs[j]); }
                REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), pslots.data(), pids.size(),
                                                        outs.data(), nb_ws.ptr, nb_ws.len) == SERVAL_STATUS_OK);
                for (uint32_t i = 0u; i < kc.k; ++i) REQUIRE(std::memcmp(outs[i], sp[i], 64u) == 0);
                // Flip 1 bit in extra repair -> INCONSISTENT_EQUATION & untouched out_buf!
                rptrs[e][17] ^= 0x04u;
                std::memset(out_buf.ptr, 0x5Au, out_buf.len);
                REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), pslots.data(), pids.size(),
                                                        outs.data(), nb_ws.ptr, nb_ws.len) == SERVAL_STATUS_INCONSISTENT_EQUATION);
                for (size_t b = 0u; b < out_buf.len; ++b) REQUIRE(out_buf.ptr[b] == 0x5Au);
                rptrs[e][17] ^= 0x04u;
            }
        }
    }

    // 9d. BLOCK_CAUCHY32_EXACT (103): K=4096 exact 295,936 B (1.12890625x) + KAT 0xbc5f4120 + K=96 100% loss!
    {
        serval_v2_options_t o{};
        REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT) == SERVAL_STATUS_OK);
        REQUIRE(o.k == 4096u && o.packet_bytes == 64u);
        size_t ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
        REQUIRE(ws_sz == 33792u);
        const size_t total_ram = ws_sz + 4096u * 64u;
        REQUIRE(total_ram == 295936u);
        std::printf("  [CAUCHY32_EXACT 103] K=4096: ws=%zu B, total=%zu B (1.12890625x EXACT!)\n",
                    ws_sz, total_ram);

        // Exact oracle_s5_s64b.py K=4096 e=64 KAT (rep_ids = 0xFFFF0000 + 7*j, lane0 = 0xbc5f4120!)
        TestPyMt19937 rng;
        rng.init_seed_u32(103000u);
        AlignedBuf src_buf, rep_buf, work_buf, ws;
        src_buf.resize(4096u * 64u);
        rep_buf.resize(65u * 64u);
        work_buf.resize(4096u * 64u);
        ws.resize(ws_sz);
        std::vector<const uint8_t*> sp(4096u);
        for (uint32_t i = 0u; i < 4096u; ++i) {
            uint8_t* p = src_buf.ptr + static_cast<size_t>(i) * 64u;
            for (size_t b = 0u; b < 64u; ++b) p[b] = static_cast<uint8_t>((i * 29u + b * 7u) & 0xFFu);
            const uint32_t lane0 = rng.next_u32();
            std::memcpy(p, &lane0, 4u);
            sp[i] = p;
        }
        uint32_t rids[65];
        uint8_t* rptrs[65];
        for (uint32_t j = 0u; j < 64u; ++j) {
            rids[j] = 0xFFFF0000u + 7u * j;
            rptrs[j] = rep_buf.ptr + static_cast<size_t>(j) * 64u;
        }
        rids[64] = 0xFFFFFFF0u;
        rptrs[64] = rep_buf.ptr + 64u * 64u;

        for (uint32_t isa : kTestIsas) {
            if (!serval_isa_supported(isa)) continue;
            o.isa = isa;
            REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids, rptrs, 64u, ws.ptr, ws.len) == SERVAL_STATUS_OK);
            uint32_t got0 = 0u;
            std::memcpy(&got0, rptrs[0], 4u);
            REQUIRE(got0 == 0xbc5f4120u);

            // In-place borrowing decode (64 holes spread across 0..4095)
            std::memcpy(work_buf.ptr, src_buf.ptr, 4096u * 64u);
            std::vector<uint32_t> pids(4096u);
            std::vector<uint8_t*> slots(4096u);
            for (uint32_t i = 0u; i < 4096u; ++i) {
                pids[i] = i;
                slots[i] = work_buf.ptr + static_cast<size_t>(i) * 64u;
            }
            for (uint32_t j = 0u; j < 64u; ++j) {
                const uint32_t hole = j * 63u + 5u;
                pids[hole] = rids[j];
                std::memcpy(slots[hole], rptrs[j], 64u);
            }
            REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 4096u,
                                                    slots.data(), ws.ptr, ws.len) == SERVAL_STATUS_OK);
            REQUIRE(std::memcmp(work_buf.ptr, src_buf.ptr, 4096u * 64u) == 0);
        }

        // Full 100% loss at K=96 with 2^32 horizon repair IDs
        o.k = 96u; o.isa = SERVAL_V2_ISA_AUTO;
        size_t ws96_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws96_sz) == SERVAL_STATUS_OK);
        AlignedBuf ws96, rep96, slot96;
        ws96.resize(ws96_sz); rep96.resize(96u * 64u); slot96.resize(96u * 64u);
        uint32_t r96[96]; uint8_t* rp96[96]; uint8_t* sl96[96];
        for (uint32_t j = 0u; j < 96u; ++j) {
            r96[j] = 0xFFFFFF00u + j;
            rp96[j] = rep96.ptr + static_cast<size_t>(j) * 64u;
            sl96[j] = slot96.ptr + static_cast<size_t>(j) * 64u;
        }
        REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), r96, rp96, 96u, ws96.ptr, ws96.len) == SERVAL_STATUS_OK);
        std::memcpy(slot96.ptr, rep96.ptr, 96u * 64u);
        REQUIRE(serval_fountain_v2_decode_block(&o, r96, sl96, 96u, sl96, ws96.ptr, ws96.len) == SERVAL_STATUS_OK);
        REQUIRE(std::memcmp(slot96.ptr, src_buf.ptr, 96u * 64u) == 0);
    }

    // 9e. BLOCK_B32_HEAVY (102): K in {1024, 4096}, exact <= 92,160 / 391,680 B RAM,
    //     99%-loss +0/+1/+2 decode, in-place cycle aliasing, 1-bit flip atomicity & ISA parity!
    {
        struct B32Case { uint32_t k; size_t ram_cap; };
        const B32Case kCases[2] = {{1024u, 92160u}, {4096u, 391680u}};
        for (const auto& bc : kCases) {
            serval_v2_options_t o{};
            REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_B32_HEAVY) == SERVAL_STATUS_OK);
            o.k = bc.k;
            o.packet_bytes = 64u;
            o.stripe_group_count = 1u;
            o.session_epoch = 11u;
            for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>(i * 9u + 5u);
            size_t ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
            const size_t total_ram = ws_sz + (static_cast<size_t>(bc.k) + 2u) * 64u;
            REQUIRE(total_ram <= bc.ram_cap);
            std::printf("  [B32_HEAVY 102] K=%4u: ws=%6zu B, total=%6zu B (%.5fx <= %6zu B)\n",
                        bc.k, ws_sz, total_ram,
                        static_cast<double>(total_ram) / static_cast<double>(static_cast<size_t>(bc.k) * 64u),
                        bc.ram_cap);

            AlignedBuf ws, src_buf, rep_buf, ref_rep;
            ws.resize(ws_sz);
            src_buf.resize(static_cast<size_t>(bc.k) * 64u);
            for (size_t i = 0u; i < src_buf.len; ++i) src_buf.ptr[i] = static_cast<uint8_t>((i * 41u + 13u) & 0xFFu);
            std::vector<const uint8_t*> sp(bc.k);
            for (uint32_t i = 0u; i < bc.k; ++i) sp[i] = src_buf.ptr + static_cast<size_t>(i) * 64u;

            const uint32_t surv = bc.k / 100u;  // 99% loss!
            const uint32_t need_r = bc.k - surv + 2u;
            rep_buf.resize(static_cast<size_t>(need_r) * 64u);
            ref_rep.resize(static_cast<size_t>(need_r) * 64u);
            std::vector<uint32_t> rids(need_r);
            std::vector<uint8_t*> rptrs(need_r);
            for (uint32_t r = 0u; r < need_r; ++r) {
                rids[r] = bc.k + r;
                rptrs[r] = rep_buf.ptr + static_cast<size_t>(r) * 64u;
            }

            bool have_ref = false;
            for (uint32_t isa : kTestIsas) {
                if (!serval_isa_supported(isa)) continue;
                o.isa = isa;
                o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
                REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rptrs.data(),
                                                        need_r, ws.ptr, ws.len) == SERVAL_STATUS_OK);
                if (!have_ref) {
                    std::memcpy(ref_rep.ptr, rep_buf.ptr, rep_buf.len);
                    have_ref = true;
                } else {
                    REQUIRE(std::memcmp(rep_buf.ptr, ref_rep.ptr, rep_buf.len) == 0);
                }

                // Test +0, +1, +2 borrowing decode (with in-place aliased out_sources exercising cycle swaps!)
                for (uint32_t ovh = 0u; ovh <= 2u; ++ovh) {
                    const uint32_t pkt_cnt = bc.k + ovh;
                    AlignedBuf slot_buf;
                    slot_buf.resize(static_cast<size_t>(pkt_cnt) * 64u);
                    std::vector<uint32_t> pids(pkt_cnt);
                    std::vector<uint8_t*> slots(pkt_cnt);
                    std::vector<uint8_t*> outs(bc.k);
                    uint32_t cur = 0u;
                    for (uint32_t i = 0u; i < surv; ++i) {
                        pids[cur] = i;
                        slots[cur] = slot_buf.ptr + static_cast<size_t>(cur) * 64u;
                        std::memcpy(slots[cur], sp[i], 64u);
                        outs[i] = slots[cur];  // surviving sys aliases its own slot
                        ++cur;
                    }
                    for (uint32_t r = 0u; r < bc.k - surv + ovh; ++r) {
                        pids[cur] = rids[r];
                        slots[cur] = slot_buf.ptr + static_cast<size_t>(cur) * 64u;
                        std::memcpy(slots[cur], rptrs[r], 64u);
                        if (r < bc.k - surv) {
                            // Alias missing sys in reverse order to force non-trivial cycle swaps!
                            outs[bc.k - 1u - r] = slots[cur];
                        }
                        ++cur;
                    }
                    int32_t drc = serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), pkt_cnt,
                                                                  outs.data(), ws.ptr, ws.len);
                    if (ovh == 0u && drc == SERVAL_STATUS_NEED_MORE_PACKETS) {
                        // Rare B32 +0 rank deficiency (0.1-0.9%) -> allowed at +0, must succeed by +1/+2
                        continue;
                    }
                    REQUIRE(drc == SERVAL_STATUS_OK);
                    for (uint32_t i = 0u; i < bc.k; ++i) {
                        REQUIRE(std::memcmp(outs[i], sp[i], 64u) == 0);
                    }
                }
            }

            // Non-borrowing +2 1-bit flip rejection & atomic out_buf preservation + g=22 multi-strip!
            {
                o.isa = SERVAL_V2_ISA_AUTO;
                o.flags = 0u;
                size_t nb_ws_sz = 0u;
                REQUIRE(serval_fountain_v2_workspace_bytes(&o, &nb_ws_sz) == SERVAL_STATUS_OK);
                AlignedBuf nb_ws, out_buf;
                nb_ws.resize(nb_ws_sz);
                out_buf.resize(static_cast<size_t>(bc.k) * 64u, 0x5Au);
                const uint32_t pkt_cnt = bc.k + 2u;
                std::vector<uint32_t> pids(pkt_cnt);
                std::vector<uint8_t*> slots(pkt_cnt), outs(bc.k);
                for (uint32_t i = 0u; i < bc.k; ++i) outs[i] = out_buf.ptr + static_cast<size_t>(i) * 64u;
                uint32_t cur = 0u;
                for (uint32_t i = 0u; i < surv; ++i) { pids[cur] = i; slots[cur] = const_cast<uint8_t*>(sp[i]); ++cur; }
                for (uint32_t r = 0u; r < bc.k - surv + 2u; ++r) { pids[cur] = rids[r]; slots[cur] = rptrs[r]; ++cur; }
                // Flip 1 bit in last repair -> MUST return INCONSISTENT_EQUATION and leave out_buf == 0x5A!
                rptrs[bc.k - surv + 1u][33] ^= 0x08u;
                REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), pkt_cnt,
                                                        outs.data(), nb_ws.ptr, nb_ws.len) == SERVAL_STATUS_INCONSISTENT_EQUATION);
                for (size_t b = 0u; b < out_buf.len; ++b) REQUIRE(out_buf.ptr[b] == 0x5Au);
                rptrs[bc.k - surv + 1u][33] ^= 0x08u;
                REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), pkt_cnt,
                                                        outs.data(), nb_ws.ptr, nb_ws.len) == SERVAL_STATUS_OK);
                for (uint32_t i = 0u; i < bc.k; ++i) REQUIRE(std::memcmp(outs[i], sp[i], 64u) == 0);
            }

            // Explicit g=22 multi-strip round-trip on B32_HEAVY (K=1024, S=64, row=1408 B)
            if (bc.k == 1024u) {
                serval_v2_options_t og{};
                REQUIRE(serval_fountain_v2_config_default(&og, SERVAL_WIRE_V2_BLOCK_B32_HEAVY) == SERVAL_STATUS_OK);
                og.k = 1024u;
                og.packet_bytes = 64u;
                og.stripe_group_count = 22u;
                og.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
                og.session_epoch = 12u;
                for (uint32_t i = 0u; i < 32u; ++i) og.code_seed[i] = static_cast<uint8_t>(i * 11u + 7u);
                const size_t rb = size_t{64u} * 22u;
                size_t gws_sz = 0u;
                REQUIRE(serval_fountain_v2_workspace_bytes(&og, &gws_sz) == SERVAL_STATUS_OK);
                AlignedBuf gws, gsrc, grep, gslot;
                gws.resize(gws_sz);
                gsrc.resize(size_t{1024u} * rb);
                for (size_t i = 0u; i < gsrc.len; ++i) gsrc.ptr[i] = static_cast<uint8_t>((i * 53u + 19u) & 0xFFu);
                std::vector<const uint8_t*> gsp(1024u);
                for (uint32_t i = 0u; i < 1024u; ++i) gsp[i] = gsrc.ptr + static_cast<size_t>(i) * rb;
                const uint32_t gsurv = 10u;  // 99% loss (matching B32_HEAVY design regime!)
                const uint32_t gneed = 1024u - gsurv + 2u;
                grep.resize(static_cast<size_t>(gneed) * rb);
                std::vector<uint32_t> grids(gneed);
                std::vector<uint8_t*> grptrs(gneed);
                for (uint32_t r = 0u; r < gneed; ++r) {
                    grids[r] = 1024u + r;
                    grptrs[r] = grep.ptr + static_cast<size_t>(r) * rb;
                }
                REQUIRE(serval_fountain_v2_encode_block(&og, gsp.data(), grids.data(), grptrs.data(),
                                                        gneed, gws.ptr, gws.len) == SERVAL_STATUS_OK);
                const uint32_t gpkt = 1026u;
                gslot.resize(static_cast<size_t>(gpkt) * rb);
                std::vector<uint32_t> gpids(gpkt);
                std::vector<uint8_t*> gslots(gpkt), gouts(1024u);
                uint32_t cur = 0u;
                for (uint32_t i = 0u; i < gsurv; ++i) {
                    gpids[cur] = i;
                    gslots[cur] = gslot.ptr + static_cast<size_t>(cur) * rb;
                    std::memcpy(gslots[cur], gsp[i], rb);
                    gouts[i] = gslots[cur];
                    ++cur;
                }
                for (uint32_t r = 0u; r < gneed; ++r) {
                    gpids[cur] = grids[r];
                    gslots[cur] = gslot.ptr + static_cast<size_t>(cur) * rb;
                    std::memcpy(gslots[cur], grptrs[r], rb);
                    if (r < 1024u - gsurv) gouts[gsurv + r] = gslots[cur];
                    ++cur;
                }
                REQUIRE(serval_fountain_v2_decode_block(&og, gpids.data(), gslots.data(), gpkt,
                                                        gouts.data(), gws.ptr, gws.len) == SERVAL_STATUS_OK);
                for (uint32_t i = 0u; i < 1024u; ++i) REQUIRE(std::memcmp(gouts[i], gsp[i], rb) == 0);
            }
        }
    }
#endif
}

// ============================================================================
// [Test 10] R2 Dual-Review Regression Suite (All 5 P0s + 11 P1s Verified)
// ============================================================================

void test_10_r2_audit_regressions() {
    std::printf("[Test 10] R2 Audit Regressions (PC slack, single-flag borrow, P32 u_cap & mid-loss, S-5 P0/P1)...\n");

    // 10a. [M1-C1-R1-P1-1] BLOCK_PC encode with non-64B-aligned workspace slack (+1..+63 B)
    {
        serval_v2_options_t o{};
        REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_OK);
        o.k = 1024u;
        o.packet_bytes = 64u;
        o.role = SERVAL_V2_ROLE_ENCODER;
        for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>(i * 3u + 1u);
        size_t ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);

        AlignedBuf ws, src, rep;
        ws.resize(ws_sz + 128u);
        src.resize(size_t{1024u} * 64u);
        rep.resize(size_t{1024u} * 64u);
        for (size_t i = 0u; i < src.len; ++i) src.ptr[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
        std::vector<const uint8_t*> sp(1024u);
        std::vector<uint32_t> rids(1024u);
        std::vector<uint8_t*> rp(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            sp[i] = src.ptr + static_cast<size_t>(i) * 64u;
            rids[i] = 1024u + i;
            rp[i] = rep.ptr + static_cast<size_t>(i) * 64u;
        }
        // Test every slack residue mod 64 (specifically including 1..63!)
        for (size_t extra : {size_t{0u}, size_t{1u}, size_t{12u}, size_t{31u}, size_t{56u}, size_t{63u}}) {
            REQUIRE(serval_fountain_v2_encode_block(
                &o, sp.data(), rids.data(), rp.data(), 1024u, ws.ptr, ws_sz + extra) == SERVAL_STATUS_OK);
        }
    }

    // 10b. [M1-C1-R1-P0-3] Single-flag BORROW_SOURCE or BORROW_REPAIR must stay non-borrowing!
    {
        auto check_single_flag_non_borrow = [&](uint32_t profile, uint32_t K, uint32_t S) {
            serval_v2_options_t base{};
            REQUIRE(serval_fountain_v2_config_default(&base, profile) == SERVAL_STATUS_OK);
            base.k = K;
            base.packet_bytes = S;
            base.stripe_group_count = 1u;
            base.session_epoch = 5u;
            for (uint32_t i = 0u; i < 32u; ++i) base.code_seed[i] = static_cast<uint8_t>(i * 7u + 3u);

            size_t nb_ws = 0u, full_b_ws = 0u;
            base.flags = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&base, &nb_ws) == SERVAL_STATUS_OK);
            base.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
            REQUIRE(serval_fountain_v2_workspace_bytes(&base, &full_b_ws) == SERVAL_STATUS_OK);
            REQUIRE(nb_ws > full_b_ws);

            AlignedBuf ws, src, rep, rep_snap, out;
            ws.resize(nb_ws);
            src.resize(static_cast<size_t>(K) * S);
            for (size_t i = 0u; i < src.len; ++i) src.ptr[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
            std::vector<const uint8_t*> sp(K);
            for (uint32_t i = 0u; i < K; ++i) sp[i] = src.ptr + static_cast<size_t>(i) * S;

            const uint32_t surv = K / 2u;
            const uint32_t nrep = K - surv + 2u;
            rep.resize(static_cast<size_t>(nrep) * S);
            rep_snap.resize(rep.len);
            std::vector<uint32_t> rids(nrep);
            std::vector<uint8_t*> rp(nrep);
            for (uint32_t r = 0u; r < nrep; ++r) {
                rids[r] = K + r;
                rp[r] = rep.ptr + static_cast<size_t>(r) * S;
            }
            base.flags = 0u;
            REQUIRE(serval_fountain_v2_encode_block(&base, sp.data(), rids.data(), rp.data(), nrep,
                                                    ws.ptr, ws.len) == SERVAL_STATUS_OK);
            std::memcpy(rep_snap.ptr, rep.ptr, rep.len);

            for (uint32_t sflag : {uint32_t{SERVAL_V2_FLAG_BORROW_SOURCE}, uint32_t{SERVAL_V2_FLAG_BORROW_REPAIR}}) {
                serval_v2_options_t o = base;
                o.flags = sflag;
                size_t sf_ws = 0u;
                REQUIRE(serval_fountain_v2_workspace_bytes(&o, &sf_ws) == SERVAL_STATUS_OK);
                REQUIRE(sf_ws == nb_ws);

                // Pass exact pkt_count == K slots (NO K..K+1 spare slots — would ASan OOB if misclassified!)
                const uint32_t pkt_cnt = (profile == SERVAL_WIRE_V2_BLOCK_B32_HEAVY) ? (K + 1u) : K;
                std::vector<uint32_t> pids(pkt_cnt);
                std::vector<uint8_t*> slots(pkt_cnt);
                for (uint32_t i = 0u; i < surv; ++i) {
                    pids[i] = i * 2u;
                    slots[i] = const_cast<uint8_t*>(sp[i * 2u]);
                }
                for (uint32_t r = 0u; r < pkt_cnt - surv; ++r) {
                    pids[surv + r] = rids[r];
                    slots[surv + r] = rp[r];
                }
                out.resize(static_cast<size_t>(K) * S, 0xCCu);
                std::vector<uint8_t*> outs(K);
                for (uint32_t i = 0u; i < K; ++i) outs[i] = out.ptr + static_cast<size_t>(i) * S;
                REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), pkt_cnt,
                                                        outs.data(), ws.ptr, ws.len) == SERVAL_STATUS_OK);
                for (uint32_t i = 0u; i < K; ++i) REQUIRE(std::memcmp(outs[i], sp[i], S) == 0);
                // Repair buffers MUST remain 100% untouched (not borrowed)!
                REQUIRE(std::memcmp(rep.ptr, rep_snap.ptr, rep.len) == 0);
            }
        };
        check_single_flag_non_borrow(SERVAL_WIRE_V2_BLOCK_P32, 1024u, 64u);
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        check_single_flag_non_borrow(SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL, 64u, 64u);
        check_single_flag_non_borrow(SERVAL_WIRE_V2_BLOCK_B32_HEAVY, 1024u, 64u);
        check_single_flag_non_borrow(SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT, 128u, 64u);
#endif
    }

    // 10c. [M1-C1-Carbon-P0-1] BLOCK_P32 K=1024 100% loss exact ws_bytes across u_cap sweep
    {
        serval_v2_options_t o{};
        REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_P32) == SERVAL_STATUS_OK);
        o.k = 1024u;
        o.packet_bytes = 64u;
        o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
        for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>(i * 5u + 9u);

        AlignedBuf src, rep;
        src.resize(size_t{1024u} * 64u);
        rep.resize(size_t{1026u} * 64u);
        for (size_t i = 0u; i < src.len; ++i) src.ptr[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);
        std::vector<const uint8_t*> sp(1024u);
        std::vector<uint32_t> rids(1026u);
        std::vector<uint8_t*> rp(1026u);
        for (uint32_t i = 0u; i < 1024u; ++i) sp[i] = src.ptr + static_cast<size_t>(i) * 64u;
        for (uint32_t r = 0u; r < 1026u; ++r) { rids[r] = 1024u + r; rp[r] = rep.ptr + static_cast<size_t>(r) * 64u; }

        size_t enc_ws_sz = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &enc_ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf enc_ws; enc_ws.resize(enc_ws_sz);
        REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rp.data(), 1026u,
                                                enc_ws.ptr, enc_ws.len) == SERVAL_STATUS_OK);

        for (uint32_t ucap : {0u, 144u, 160u, 176u, 192u, 256u, 512u}) {
            o.u_cap = ucap;
            size_t ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
            AlignedBuf ws, slot_b;
            ws.resize(ws_sz);
            slot_b.resize(size_t{1026u} * 64u);
            std::memcpy(slot_b.ptr, rep.ptr, size_t{1026u} * 64u);
            std::vector<uint8_t*> slots(1026u), outs(1024u);
            for (uint32_t i = 0u; i < 1026u; ++i) slots[i] = slot_b.ptr + static_cast<size_t>(i) * 64u;
            for (uint32_t i = 0u; i < 1024u; ++i) outs[i] = slots[i];
            const serval_status_t st = serval_fountain_v2_decode_block(
                &o, rids.data(), slots.data(), 1026u, outs.data(), ws.ptr, ws.len);
            REQUIRE(st == SERVAL_STATUS_OK);
            for (uint32_t i = 0u; i < 1024u; ++i) REQUIRE(std::memcmp(outs[i], sp[i], 64u) == 0);
        }
    }

    // 10d. [M1-C1-Carbon-P0-2] BLOCK_P32 mid-loss IID & alternating/interleaved matrix (K=1024, 4096, 16384)
    {
        struct MidCase { uint32_t k; uint32_t s; uint32_t u_cap; uint32_t loss_pct; bool interleaved; };
        const MidCase cases[] = {
            { 1024u,   64u,   0u, 50u, true  },  // Carbon exact K=1024 50% interleaved with config_default (u_cap=0)!
            { 1024u,   64u,   0u, 10u, false },
            { 1024u,   64u,   0u, 30u, false },
            { 1024u,   64u,   0u, 50u, false },
            { 1024u,   64u,   0u, 70u, false },
            { 1024u,   64u,   0u, 90u, false },
            { 1024u,   64u,   0u, 99u, false },
            { 4096u, 1408u,   0u, 50u, false },  // Carbon exact bench_serval_v2 --suite p32 --k 4096 --s 1408 --loss 50!
            { 4096u,   64u,   0u, 50u, true  },
            { 4096u,   64u,   0u, 35u, false },
            { 4096u,   64u,   0u, 65u, false },
            {16384u,   64u,   0u, 50u, false },
            {16384u,   64u,   0u, 50u, true  },
        };
        for (const auto& mc : cases) {
            serval_v2_options_t o{};
            REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_P32) == SERVAL_STATUS_OK);
            o.k = mc.k;
            o.packet_bytes = mc.s;
            o.u_cap = mc.u_cap;
            o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
            o.session_epoch = 1u;
            for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>(i * 13u + 1u);

            size_t ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
            const size_t stride = (static_cast<size_t>(mc.s) + 63u) & ~size_t{63u};
            AlignedBuf ws, src, slot_b;
            ws.resize(ws_sz);
            src.resize(static_cast<size_t>(mc.k) * stride);
            for (size_t i = 0u; i < src.len; ++i) src.ptr[i] = static_cast<uint8_t>((i * 43u + 17u) & 0xFFu);
            std::vector<const uint8_t*> sp(mc.k);
            for (uint32_t i = 0u; i < mc.k; ++i) sp[i] = src.ptr + static_cast<size_t>(i) * stride;

            std::vector<uint8_t> lost(mc.k, 0u);
            uint32_t lost_cnt = 0u;
            if (mc.interleaved) {
                for (uint32_t i = 0u; i < mc.k; i += 2u) { lost[i] = 1u; ++lost_cnt; }
            } else {
                const uint32_t want = (mc.k * mc.loss_pct + 50u) / 100u;
                std::vector<uint32_t> perm(mc.k);
                for (uint32_t i = 0u; i < mc.k; ++i) perm[i] = i;
                TestRng prng(UINT64_C(0x53455256414C3030) ^ mc.k ^ (uint64_t{mc.loss_pct} << 20));
                for (uint32_t i = 0u; i < want; ++i) {
                    const uint32_t j = i + static_cast<uint32_t>(prng.next_u64() % (mc.k - i));
                    const uint32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
                    lost[perm[i]] = 1u;
                }
                lost_cnt = want;
            }
            const uint32_t rep_cnt = lost_cnt;
            std::vector<uint32_t> rids(rep_cnt);
            AlignedBuf rep; rep.resize(static_cast<size_t>(rep_cnt) * stride);
            std::vector<uint8_t*> rp(rep_cnt);
            for (uint32_t r = 0u; r < rep_cnt; ++r) {
                rids[r] = mc.k + r;
                rp[r] = rep.ptr + static_cast<size_t>(r) * stride;
            }
            REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rp.data(), rep_cnt,
                                                    ws.ptr, ws.len) == SERVAL_STATUS_OK);

            slot_b.resize(static_cast<size_t>(mc.k + 2u) * stride);
            std::vector<uint32_t> pids(mc.k);
            std::vector<uint8_t*> slots(mc.k + 2u), outs(mc.k);
            for (uint32_t i = 0u; i < mc.k + 2u; ++i) slots[i] = slot_b.ptr + static_cast<size_t>(i) * stride;
            uint32_t cur = 0u;
            for (uint32_t i = 0u; i < mc.k; ++i) {
                if (!lost[i]) {
                    pids[cur] = i;
                    std::memcpy(slots[cur], sp[i], mc.s);
                    outs[i] = slots[cur];
                    ++cur;
                }
            }
            uint32_t r_cur = 0u;
            for (uint32_t i = 0u; i < mc.k; ++i) {
                if (lost[i]) {
                    pids[cur] = rids[r_cur];
                    std::memcpy(slots[cur], rp[r_cur], mc.s);
                    outs[i] = slots[cur];
                    ++cur;
                    ++r_cur;
                }
            }
            REQUIRE(cur == mc.k);
            const serval_status_t st = serval_fountain_v2_decode_block(
                &o, pids.data(), slots.data(), mc.k, outs.data(), ws.ptr, ws.len);
            REQUIRE(st == SERVAL_STATUS_OK);
            for (uint32_t i = 0u; i < mc.k; ++i) REQUIRE(std::memcmp(outs[i], sp[i], mc.s) == 0);
        }
        std::printf("  [OK] P32 mid-loss IID & interleaved matrix (K=1024, 4096@1408B, 16384): 13/13 PASS!\n");
    }

    // 10e. [M1-C1-Carbon-P1-1] & [M1-C1-R1-P1-3] Borrowing 64B alignment + metadata overlap rejection
    {
        auto check_align_and_meta = [&](uint32_t profile, uint32_t K, uint32_t S) {
            serval_v2_options_t o{};
            REQUIRE(serval_fountain_v2_config_default(&o, profile) == SERVAL_STATUS_OK);
            o.k = K;
            o.packet_bytes = S;
            o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
            size_t ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
            AlignedBuf ws, slot_b, out_b;
            ws.resize(ws_sz);
            const size_t nslots = static_cast<size_t>(K) + 2u;
            slot_b.resize(nslots * 128u + 128u);
            out_b.resize(static_cast<size_t>(K) * 128u + 128u);
            std::vector<uint32_t> pids(K);
            std::vector<uint8_t*> slots(nslots), outs(K);
            for (uint32_t i = 0u; i < K; ++i) pids[i] = i;
            for (size_t i = 0u; i < nslots; ++i) slots[i] = slot_b.ptr + i * 128u;
            for (uint32_t i = 0u; i < K; ++i) outs[i] = out_b.ptr + static_cast<size_t>(i) * 128u;

            // Unaligned pkt_slots[0] in borrowing mode -> BAD_ALIGNMENT
            slots[0] = slot_b.ptr + 8u;
            REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), K, outs.data(),
                                                    ws.ptr, ws.len) == SERVAL_STATUS_BAD_ALIGNMENT);
            slots[0] = slot_b.ptr;

            // Unaligned out_sources[0] in borrowing mode -> BAD_ALIGNMENT
            outs[0] = out_b.ptr + 8u;
            REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), K, outs.data(),
                                                    ws.ptr, ws.len) == SERVAL_STATUS_BAD_ALIGNMENT);
            outs[0] = out_b.ptr;

            // Metadata overlap: out_sources[0] overlapping pkt_ids -> INVALID_ARGUMENT (non-borrow too!)
            o.flags = 0u;
            size_t nb_ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &nb_ws_sz) == SERVAL_STATUS_OK);
            AlignedBuf nb_ws; nb_ws.resize(nb_ws_sz);
            outs[0] = reinterpret_cast<uint8_t*>(pids.data());
            REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), K, outs.data(),
                                                    nb_ws.ptr, nb_ws.len) == SERVAL_STATUS_INVALID_ARGUMENT);
            outs[0] = out_b.ptr;

            // Encode metadata overlap: out_repairs[0] overlapping repair_ids -> INVALID_ARGUMENT
            std::vector<const uint8_t*> sp(K);
            for (uint32_t i = 0u; i < K; ++i) sp[i] = slots[i];
            std::vector<uint32_t> rids(16u, K);
            for (uint32_t r = 0u; r < 16u; ++r) rids[r] = K + r;
            uint8_t* rp_bad[1] = { reinterpret_cast<uint8_t*>(rids.data()) };
            REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rp_bad, 1u,
                                                    nb_ws.ptr, nb_ws.len) == SERVAL_STATUS_INVALID_ARGUMENT);
        };
        check_align_and_meta(SERVAL_WIRE_V2_BLOCK_P32, 1024u, 64u);
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        check_align_and_meta(SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL, 64u, 64u);
        check_align_and_meta(SERVAL_WIRE_V2_BLOCK_B32_HEAVY, 1024u, 64u);
        check_align_and_meta(SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT, 64u, 64u);
#endif
    }

#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    // 10f. [M1-C1-R1-P0-1] 102 BLOCK_B32_HEAVY sub-64B packet sizes (S = 8..56, 64, 72, 128 B)
    {
        for (uint32_t S : {8u, 16u, 24u, 32u, 40u, 48u, 56u, 64u, 72u, 128u}) {
            serval_v2_options_t o{};
            REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_B32_HEAVY) == SERVAL_STATUS_OK);
            o.k = 1024u;
            o.packet_bytes = S;
            o.stripe_group_count = 1u;
            o.session_epoch = 7u;
            for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>(i * 3u + S);

            o.flags = 0u;
            size_t nb_ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &nb_ws_sz) == SERVAL_STATUS_OK);
            AlignedBuf ws, src, rep, out;
            ws.resize(nb_ws_sz);
            src.resize(size_t{1024u} * S);
            for (size_t i = 0u; i < src.len; ++i) src.ptr[i] = static_cast<uint8_t>((i * 61u + S) & 0xFFu);
            std::vector<const uint8_t*> sp(1024u);
            for (uint32_t i = 0u; i < 1024u; ++i) sp[i] = src.ptr + static_cast<size_t>(i) * S;

            const uint32_t surv = 16u;
            const uint32_t nrep = 1024u - surv + 2u;
            rep.resize(static_cast<size_t>(nrep) * S);
            std::vector<uint32_t> rids(nrep);
            std::vector<uint8_t*> rp(nrep);
            for (uint32_t r = 0u; r < nrep; ++r) { rids[r] = 1024u + r; rp[r] = rep.ptr + static_cast<size_t>(r) * S; }
            REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rp.data(), nrep,
                                                    ws.ptr, ws.len) == SERVAL_STATUS_OK);

            std::vector<uint32_t> pids(1026u);
            std::vector<uint8_t*> slots(1026u), outs(1024u);
            out.resize(size_t{1024u} * S, 0x77u);
            for (uint32_t i = 0u; i < 1024u; ++i) outs[i] = out.ptr + static_cast<size_t>(i) * S;
            uint32_t cur = 0u;
            for (uint32_t i = 0u; i < surv; ++i) { pids[cur] = i; slots[cur] = const_cast<uint8_t*>(sp[i]); ++cur; }
            for (uint32_t r = 0u; r < nrep; ++r) { pids[cur] = rids[r]; slots[cur] = rp[r]; ++cur; }
            REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1026u,
                                                    outs.data(), ws.ptr, ws.len) == SERVAL_STATUS_OK);
            for (uint32_t i = 0u; i < 1024u; ++i) REQUIRE(std::memcmp(outs[i], sp[i], S) == 0);
        }
        std::printf("  [OK] B32_HEAVY sub-64B & >64B sweep (S=8..128 B): 10/10 bit-exact!\n");
    }

    // 10g. [M1-C1-R1-P0-2] 101/102/103 borrowing mode must reject surviving out_sources[s] aliasing repair slot
    {
        for (uint32_t prof : {uint32_t{SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL},
                              uint32_t{SERVAL_WIRE_V2_BLOCK_B32_HEAVY},
                              uint32_t{SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT}}) {
            const uint32_t K = (prof == SERVAL_WIRE_V2_BLOCK_B32_HEAVY) ? 1024u : 64u;
            serval_v2_options_t o{};
            REQUIRE(serval_fountain_v2_config_default(&o, prof) == SERVAL_STATUS_OK);
            o.k = K;
            o.packet_bytes = 64u;
            o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
            size_t ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
            AlignedBuf ws, slot_b, out_b;
            ws.resize(ws_sz);
            slot_b.resize(static_cast<size_t>(K) * 64u);
            out_b.resize(static_cast<size_t>(K) * 64u);
            std::vector<uint32_t> pids(K);
            std::vector<uint8_t*> slots(K), outs(K);
            // Surviving: 0 and 2..K-1; missing: 1; repair K in slot 1!
            for (uint32_t i = 0u; i < K; ++i) {
                pids[i] = (i == 1u) ? K : i;
                slots[i] = slot_b.ptr + static_cast<size_t>(i) * 64u;
                outs[i] = out_b.ptr + static_cast<size_t>(i) * 64u;
            }
            // Surviving systematic output 0 aliases repair slot 1 -> MUST be rejected!
            outs[0] = slots[1];
            REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), K, outs.data(),
                                                    ws.ptr, ws.len) == SERVAL_STATUS_INVALID_ARGUMENT);
        }
    }

    // 10h. [M1-C1-R1-P1-9] Profile 103 non-borrowing RAM == 295,936 B (1.12890625x) exact & 100%-loss decode!
    {
        serval_v2_options_t o{};
        REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT) == SERVAL_STATUS_OK);
        o.k = 4096u;
        o.packet_bytes = 64u;
        o.stripe_group_count = 1u;
        o.flags = 0u;
        size_t nb_ws = 0u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &nb_ws) == SERVAL_STATUS_OK);
        REQUIRE(nb_ws == 295936u);  // 33,792 + 4096*64 == 1.12890625x EXACT!

        // Full 100%-loss non-borrowing decode at K=128 with exact k*row_bytes staging (no +2 slack)
        o.k = 128u;
        REQUIRE(serval_fountain_v2_workspace_bytes(&o, &nb_ws) == SERVAL_STATUS_OK);
        AlignedBuf ws, src, rep, out;
        ws.resize(nb_ws);
        src.resize(size_t{128u} * 64u);
        rep.resize(size_t{130u} * 64u);
        out.resize(size_t{128u} * 64u);
        for (size_t i = 0u; i < src.len; ++i) src.ptr[i] = static_cast<uint8_t>((i * 19u + 5u) & 0xFFu);
        std::vector<const uint8_t*> sp(128u);
        std::vector<uint32_t> rids(130u);
        std::vector<uint8_t*> rp(130u), outs(128u);
        for (uint32_t i = 0u; i < 128u; ++i) {
            sp[i] = src.ptr + static_cast<size_t>(i) * 64u;
            outs[i] = out.ptr + static_cast<size_t>(i) * 64u;
        }
        for (uint32_t r = 0u; r < 130u; ++r) { rids[r] = 128u + r; rp[r] = rep.ptr + static_cast<size_t>(r) * 64u; }
        REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rp.data(), 130u,
                                                ws.ptr, ws.len) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_v2_decode_block(&o, rids.data(), rp.data(), 130u, outs.data(),
                                                ws.ptr, ws.len) == SERVAL_STATUS_OK);
        for (uint32_t i = 0u; i < 128u; ++i) REQUIRE(std::memcmp(outs[i], sp[i], 64u) == 0);
    }
#endif
    std::printf("  [OK] All R2 Audit Regressions PASSED!\n");
}

// ============================================================================
// [Test 11] Cycle-2 Targeted Kernel, Pencil-Panel, Reindex & 5-ISA Parity Tests
// ============================================================================

void test_11_cycle2_kernels_and_5isa_parity() {
    std::printf("[Test 11] Cycle-2 Targeted Regressions (5-ISA PencilPanels, Cauchy/B32/XorMany, Odd Tails)...\n");
    const auto isas = host_test_isas();
    TestRng rng(0xC25E24A1ULL);

#if !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)
    {
        using namespace serval::v2::fountain;
        const V2FountainKernelTable* ref = select_v2_fountain_kernels(SERVAL_ISA_SCALAR);
        REQUIRE(ref != nullptr);

        // 11a. pack_pencil_gfni_panels + execute_pencil_64_panels across ALL 5 ISAs:
        //      covers h in {32, 48}, f == h & f < h, singular B' (num_rec > 0), consistent & 1-bit inconsistent RHS.
        AlignedBuf x_true, rhs, x_ref, x_cur, scr;
        x_true.resize(48u * 64u);
        rhs.resize(48u * 64u);
        x_ref.resize(48u * 64u);
        x_cur.resize(48u * 64u);
        scr.resize(128u * 64u);
        uint32_t tested_rec = 0u, tested_rect = 0u;
        for (uint32_t h : {32u, 48u}) {
            const uint32_t f_cases[3] = {h, h - 1u, h - 5u};
            for (uint32_t f : f_cases) {
                for (uint32_t mode = 0u; mode < 2u; ++mode) {
                    uint64_t A[48] = {}, B[48] = {};
                    PencilSchedule sched{};
                    bool ok = false;
                    for (uint32_t tries = 0u; tries < 64u && !ok; ++tries) {
                        for (uint32_t r = 0u; r < h; ++r) {
                            A[r] = rng.bits(f);
                            B[r] = rng.bits(f);
                        }
                        if (mode == 1u) {
                            // Force singular B' with 2 rank-deficient rows so num_rec > 0!
                            B[0] = 0u;
                            B[1] = 0u;
                            A[0] |= 1u;
                            A[1] |= 2u;
                        }
                        if (f < h) {
                            // Make row h-1 provably redundant (row0 ^ row1) so any 1-bit RHS flip on
                            // row h-1 is mathematically guaranteed inconsistent.
                            A[h - 1u] = A[0] ^ A[1];
                            B[h - 1u] = B[0] ^ B[1];
                        }
                        ok = compile_pencil_schedule(A, B, h, f, &sched);
                        if (ok && mode == 1u && sched.num_rec == 0u) ok = false;
                    }
                    REQUIRE(ok);
                    if (sched.num_rec > 0u) ++tested_rec;
                    if (f < h) ++tested_rect;

                    PencilGfniPanels panels{};
                    pack_pencil_gfni_panels(sched, A, B, &panels);
                    REQUIRE(panels.valid == 1u);

                    for (size_t i = 0u; i < size_t{f} * 64u; ++i) x_true.ptr[i] = static_cast<uint8_t>(rng.next_u64());
                    // Compute rhs = A*x ^ theta*(B*x)
                    std::memset(rhs.ptr, 0, size_t{h} * 64u);
                    for (uint32_t r = 0u; r < h; ++r) {
                        alignas(64) uint8_t bacc[64] = {};
                        for (uint32_t c = 0u; c < f; ++c) {
                            if (((A[r] >> c) & 1u) != 0u) ref->xor_64(rhs.ptr + size_t{r} * 64u, x_true.ptr + size_t{c} * 64u);
                            if (((B[r] >> c) & 1u) != 0u) ref->xor_64(bacc, x_true.ptr + size_t{c} * 64u);
                        }
                        ref->gf64_xor_xt_64(rhs.ptr + size_t{r} * 64u, bacc);
                    }

                    std::memset(x_ref.ptr, 0xCC, size_t{f} * 64u);
                    REQUIRE(ref->execute_pencil_64(&sched, A, B, rhs.ptr, x_ref.ptr, scr.ptr));
                    REQUIRE(std::memcmp(x_ref.ptr, x_true.ptr, size_t{f} * 64u) == 0);
                    for (uint32_t isa : isas) {
                        const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                        REQUIRE(kt != nullptr);
                        std::memset(x_cur.ptr, 0xCC, size_t{f} * 64u);
                        REQUIRE(kt->execute_pencil_64_panels(&sched, &panels, A, B, rhs.ptr, x_cur.ptr, scr.ptr));
                        REQUIRE(std::memcmp(x_cur.ptr, x_true.ptr, size_t{f} * 64u) == 0);
                    }
                    // Corrupt 1 bit on row h-1:
                    //   - For f < h (rectangular overdetermined): MUST fail across all ISAs!
                    //   - For f == h (square invertible): MUST solve to identical perturbed x != x_true!
                    rhs.ptr[(h - 1u) * 64u + 17u] ^= 0x04u;
                    const bool ref_ok = ref->execute_pencil_64(&sched, A, B, rhs.ptr, x_ref.ptr, scr.ptr);
                    if (f < h) {
                        REQUIRE(!ref_ok);
                    } else {
                        REQUIRE(ref_ok);
                        REQUIRE(std::memcmp(x_ref.ptr, x_true.ptr, size_t{f} * 64u) != 0);
                    }
                    for (uint32_t isa : isas) {
                        const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                        REQUIRE(kt != nullptr);
                        const bool cur_ok = kt->execute_pencil_64_panels(&sched, &panels, A, B, rhs.ptr, x_cur.ptr, scr.ptr);
                        REQUIRE(cur_ok == ref_ok);
                        if (ref_ok) {
                            REQUIRE(std::memcmp(x_cur.ptr, x_ref.ptr, size_t{f} * 64u) == 0);
                        }
                    }
                }
            }
        }
        REQUIRE(tested_rec >= 6u && tested_rect >= 8u);

        // 11b. xor_many_rows, gf16_cauchy_accum, gf32_cauchy_accum, b32_dense_accum_64 across ALL 5 ISAs
        {
            static constexpr size_t kXorLens[] = {0u, 1u, 7u, 31u, 64u, 73u, 255u, 256u, 513u};
            AlignedBuf src_pool, d_init, d_ref, d_cur;
            src_pool.resize(16u * 576u);
            d_init.resize(576u); d_ref.resize(576u); d_cur.resize(576u);
            for (size_t i = 0u; i < src_pool.len; ++i) src_pool.ptr[i] = static_cast<uint8_t>(rng.next_u64());
            for (size_t i = 0u; i < d_init.len; ++i) d_init.ptr[i] = static_cast<uint8_t>(rng.next_u64());
            const uint8_t* sp[16];
            for (size_t i = 0u; i < 16u; ++i) sp[i] = src_pool.ptr + i * 576u;

            for (size_t bytes : kXorLens) {
                for (size_t sc : {size_t{0u}, size_t{1u}, size_t{2u}, size_t{3u}, size_t{7u}, size_t{16u}}) {
                    for (bool z : {false, true}) {
                        std::memcpy(d_ref.ptr, d_init.ptr, 576u);
                        ref->xor_many_rows(d_ref.ptr, sp, sc, bytes, z);
                        for (size_t b = bytes; b < 576u; ++b) REQUIRE(d_ref.ptr[b] == d_init.ptr[b]);
                        for (uint32_t isa : isas) {
                            const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                            std::memcpy(d_cur.ptr, d_init.ptr, 576u);
                            kt->xor_many_rows(d_cur.ptr, sp, sc, bytes, z);
                            REQUIRE(std::memcmp(d_cur.ptr, d_ref.ptr, 576u) == 0);
                        }
                    }
                }
            }
        }
        {
            static constexpr size_t kCauchyLens[] = {0u, 1u, 2u, 3u, 4u, 14u, 33u, 64u, 67u, 128u, 196u, 256u, 325u, 576u};
            const size_t max_src = 35u, max_dst = 5u, stride = 640u;
            AlignedBuf src_pool, dst_init, dst_ref, dst_cur;
            src_pool.resize(max_src * stride);
            dst_init.resize(max_dst * stride);
            dst_ref.resize(max_dst * stride);
            dst_cur.resize(max_dst * stride);
            for (size_t i = 0u; i < src_pool.len; ++i) src_pool.ptr[i] = static_cast<uint8_t>(rng.next_u64());
            for (size_t i = 0u; i < dst_init.len; ++i) dst_init.ptr[i] = static_cast<uint8_t>(rng.next_u64());
            std::vector<const uint8_t*> sptrs(max_src);
            std::vector<uint8_t*> dptrs_ref(max_dst), dptrs_cur(max_dst);
            for (size_t s = 0u; s < max_src; ++s) sptrs[s] = src_pool.ptr + s * stride;
            for (size_t d = 0u; d < max_dst; ++d) {
                dptrs_ref[d] = dst_ref.ptr + d * stride;
                dptrs_cur[d] = dst_cur.ptr + d * stride;
            }
            std::vector<uint16_t> c16(max_dst * max_src);
            std::vector<uint32_t> c32(max_dst * max_src);
            for (size_t i = 0u; i < c16.size(); ++i) {
                c16[i] = (i % 17u == 0u) ? 0u : ((i % 19u == 0u) ? 1u : static_cast<uint16_t>(rng.next_u64()));
                c32[i] = (i % 17u == 0u) ? 0u : ((i % 19u == 0u) ? 1u : static_cast<uint32_t>(rng.next_u64()));
            }
            for (size_t len : kCauchyLens) {
                for (size_t sc : {size_t{0u}, size_t{1u}, size_t{5u}, size_t{35u}}) {
                    for (size_t dc : {size_t{1u}, size_t{2u}, size_t{5u}}) {
                        for (bool z : {false, true}) {
                            std::memcpy(dst_ref.ptr, dst_init.ptr, dst_init.len);
                            ref->gf16_cauchy_accum(dptrs_ref.data(), dc, sptrs.data(), sc, c16.data(), max_src, 8u, len, z);
                            for (size_t d = 0u; d < dc; ++d) {
                                for (size_t b = 8u + (len & ~size_t{1u}); b < stride; ++b) {
                                    REQUIRE(dptrs_ref[d][b] == dst_init.ptr[d * stride + b]);
                                }
                            }
                            for (uint32_t isa : isas) {
                                const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                                std::memcpy(dst_cur.ptr, dst_init.ptr, dst_init.len);
                                kt->gf16_cauchy_accum(dptrs_cur.data(), dc, sptrs.data(), sc, c16.data(), max_src, 8u, len, z);
                                REQUIRE(std::memcmp(dst_cur.ptr, dst_ref.ptr, dst_init.len) == 0);
                            }

                            std::memcpy(dst_ref.ptr, dst_init.ptr, dst_init.len);
                            ref->gf32_cauchy_accum(dptrs_ref.data(), dc, sptrs.data(), sc, c32.data(), max_src, 8u, len, z);
                            for (size_t d = 0u; d < dc; ++d) {
                                for (size_t b = 8u + (len & ~size_t{3u}); b < stride; ++b) {
                                    REQUIRE(dptrs_ref[d][b] == dst_init.ptr[d * stride + b]);
                                }
                            }
                            for (uint32_t isa : isas) {
                                const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                                std::memcpy(dst_cur.ptr, dst_init.ptr, dst_init.len);
                                kt->gf32_cauchy_accum(dptrs_cur.data(), dc, sptrs.data(), sc, c32.data(), max_src, 8u, len, z);
                                REQUIRE(std::memcmp(dst_cur.ptr, dst_ref.ptr, dst_init.len) == 0);
                            }
                        }
                    }
                }
            }
        }
        {
            // b32_dense_accum_64 two-batch parity across ALL 5 ISAs
            const size_t cnt = 25u;
            AlignedBuf src_pool, ra_ref, rb_ref, ra_cur, rb_cur;
            src_pool.resize(cnt * 128u);
            ra_ref.resize(2048u); rb_ref.resize(2048u);
            ra_cur.resize(2048u); rb_cur.resize(2048u);
            for (size_t i = 0u; i < src_pool.len; ++i) src_pool.ptr[i] = static_cast<uint8_t>(rng.next_u64());
            std::vector<uint64_t> tags(cnt);
            std::vector<const uint8_t*> ptrs(cnt);
            for (size_t i = 0u; i < cnt; ++i) {
                tags[i] = (i == 3u) ? 0u : rng.next_u64();
                ptrs[i] = src_pool.ptr + i * 128u;
            }
            for (size_t slen : {size_t{8u}, size_t{17u}, size_t{56u}, size_t{64u}}) {
                std::memset(ra_ref.ptr, 0x55, 2048u);
                std::memset(rb_ref.ptr, 0xAA, 2048u);
                ref->b32_dense_accum_64(ra_ref.ptr, rb_ref.ptr, tags.data(), ptrs.data(), 11u, 16u, slen, true, false);
                ref->b32_dense_accum_64(ra_ref.ptr, rb_ref.ptr, tags.data() + 11u, ptrs.data() + 11u, cnt - 11u, 16u, slen, false, true);
                for (uint32_t isa : isas) {
                    const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                    std::memset(ra_cur.ptr, 0x55, 2048u);
                    std::memset(rb_cur.ptr, 0xAA, 2048u);
                    kt->b32_dense_accum_64(ra_cur.ptr, rb_cur.ptr, tags.data(), ptrs.data(), 11u, 16u, slen, true, false);
                    kt->b32_dense_accum_64(ra_cur.ptr, rb_cur.ptr, tags.data() + 11u, ptrs.data() + 11u, cnt - 11u, 16u, slen, false, true);
                    REQUIRE(std::memcmp(ra_cur.ptr, ra_ref.ptr, 2048u) == 0);
                }
            }
        }
        // 11b-extra. R2 hardening checks: p32_solve_strip_64 Z_J fail-closed, sample_pc_support_retry0
        //            chunked fallback (count=17 >= 9), and m4ri_rref clamped tbl_max_entries (< 16)!
        {
            // (i) P1-3B: p32_solve_strip_64 MUST fail closed if num_surv_sys > 0 && shared_stage_bytes < 8192!
            P32DecodeStripPlan bad_plan{};
            bad_plan.num_surv_sys = 1u;
            bad_plan.shared_stage_bytes = 4096u;
            AlignedBuf dummy; dummy.resize(4096u);
            for (uint32_t isa : isas) {
                const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                REQUIRE(kt != nullptr);
                REQUIRE(!kt->p32_solve_strip_64(&bad_plan, nullptr, 0u, 64u,
                                                dummy.ptr, dummy.ptr, dummy.ptr, dummy.ptr));
            }
            // (i-b) P1-3A: Unpooled (p[3] == 0xFFFF) duplicate systematic leaf L[pos] == L[pos-8] == future pivot
            //       must parity-cancel before touching d_stripe across ALL 5 ISAs!
            {
                const uint32_t syn_n = 40u;
                uint32_t syn_pids[2] = {0u, 1u};
                uint16_t syn_rep[10] = {
                    static_cast<uint16_t>((1u << 8u) | 1u), 0u, 0u, 0xFFFFu, 0u,
                    static_cast<uint16_t>((2u << 8u) | 2u), 0u, 0u, 0xFFFFu, 0u,
                };
                uint16_t syn_o2s[16] = {};
                syn_o2s[0] = 0u; syn_o2s[1] = 1u;
                uint16_t syn_L[16] = {};
                syn_L[0] = 1u; syn_L[8] = 1u; syn_L[1] = 1u;
                uint16_t syn_P0[16] = {};
                syn_P0[0] = 8u; syn_P0[1] = 1u;
                uint64_t syn_xi[4] = {};
                uint16_t syn_C[40] = {};
                for (uint32_t ci = 0u; ci < syn_n; ++ci) syn_C[ci] = static_cast<uint16_t>(ci);
                uint16_t syn_O[2] = {0u, 1u};
                uint8_t syn_tc[80] = {};
                uint64_t syn_R[8] = {};
                uint64_t syn_AB[32] = {};
                PencilSchedule syn_pen{};
                syn_pen.h_rows = 32u; syn_pen.f_cols = 0u; syn_pen.valid = 1u;

                P32DecodeStripPlan syn{};
                syn.pkt_ids = syn_pids; syn.rep_supp = syn_rep; syn.out_to_slot = syn_o2s;
                syn.L = syn_L; syn.P0 = syn_P0; syn.xi_words = syn_xi;
                syn.C = syn_C; syn.O = syn_O; syn.tag_coords = syn_tc;
                syn.R_panels = syn_R; syn.pencil = &syn_pen;
                syn.orig_A = syn_AB; syn.orig_B = syn_AB;
                syn.k = 16u; syn.n = syn_n; syn.J = 8u; syn.pkt_count = 2u; syn.num_surv_sys = 2u;
                syn.max_supp_deg = 5u; syn.tag_dim = 2u; syn.tag_m = 2u; syn.p0 = 2u; syn.m3_blk = 1u;
                syn.shared_stage_bytes = 8192u;

                AlignedBuf in0, in1, d_buf, w_buf, sh_buf, ab_buf;
                in0.resize(64u); in1.resize(64u);
                for (size_t b = 0u; b < 64u; ++b) {
                    in0.ptr[b] = static_cast<uint8_t>(0x31u + b);
                    in1.ptr[b] = static_cast<uint8_t>(0x97u - b);
                }
                const uint8_t* iptrs[2] = {in0.ptr, in1.ptr};
                d_buf.resize(size_t{syn_n} * 64u);
                w_buf.resize(512u);
                sh_buf.resize(8192u);
                ab_buf.resize(4096u);
                for (uint32_t isa : isas) {
                    const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                    std::memset(d_buf.ptr, 0x00, d_buf.len);
                    std::memset(d_buf.ptr + 64u, 0xDD, 64u);  // future pivot col 1 poisoned before step 0
                    REQUIRE(kt->p32_solve_strip_64(&syn, iptrs, 0u, 64u, d_buf.ptr, w_buf.ptr, sh_buf.ptr, ab_buf.ptr));
                    REQUIRE(std::memcmp(d_buf.ptr + 0u, in0.ptr, 64u) == 0);
                    REQUIRE(std::memcmp(d_buf.ptr + 64u, in1.ptr, 64u) == 0);
                }
            }
            // (ii) P1-5.1: sample_pc_support_retry0 fallback with draw_w=22, max_supp_deg=6, count=17 (>= 9)!
            std::vector<uint32_t> ids(17u);
            for (uint32_t j = 0u; j < 17u; ++j) ids[j] = 1024u + j * 13u;
            std::vector<uint16_t> sup_ref(17u * 6u, 0u), sup_cur(17u * 6u, 0u);
            std::vector<uint32_t> rej_ref(17u, 0u), rej_cur(17u, 0u);
            size_t rcnt_ref = 0u, rcnt_cur = 0u;
            ref->sample_pc_support_retry0(UINT64_C(0x1122334455667788), UINT64_C(0x99AABBCCDDEEFF01),
                                          1024u, 1040u, 104u, 22u, 6u,
                                          ids.data(), 0u, 17u, sup_ref.data(), rej_ref.data(), &rcnt_ref);
            for (uint32_t isa : isas) {
                const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                std::fill(sup_cur.begin(), sup_cur.end(), uint16_t{0xBEEFu});
                std::fill(rej_cur.begin(), rej_cur.end(), uint32_t{0u});
                rcnt_cur = 999u;
                kt->sample_pc_support_retry0(UINT64_C(0x1122334455667788), UINT64_C(0x99AABBCCDDEEFF01),
                                             1024u, 1040u, 104u, 22u, 6u,
                                             ids.data(), 0u, 17u, sup_cur.data(), rej_cur.data(), &rcnt_cur);
                REQUIRE(rcnt_cur == rcnt_ref);
                for (size_t j = 0u; j < rcnt_ref; ++j) REQUIRE(rej_cur[j] == rej_ref[j]);
                for (size_t j = 0u; j < 17u; ++j) {
                    bool is_rej = false;
                    for (size_t r = 0u; r < rcnt_ref; ++r) {
                        if (rej_ref[r] == j) { is_rej = true; break; }
                    }
                    if (!is_rej) {
                        REQUIRE(std::memcmp(sup_cur.data() + j * 6u, sup_ref.data() + j * 6u, 6u * sizeof(uint16_t)) == 0);
                    }
                }
            }
            // (iii) P1-5.2: m4ri_rref clamped tbl_max_entries in {0, 1, 2, 4, 8, 16, 64}!
            const uint32_t q_m = 20u, u_m = 18u, rw_m = 2u;
            std::vector<uint64_t> H_orig(size_t{q_m} * rw_m, 0u);
            for (uint32_t r = 0u; r < q_m; ++r) {
                H_orig[size_t{r} * rw_m + 0u] = rng.bits(u_m);
                H_orig[size_t{r} * rw_m + 1u] = uint64_t{1u} << r;
            }
            std::vector<uint64_t> H_ref = H_orig;
            std::vector<uint64_t> tbl(size_t{64u} * rw_m, 0u);
            std::vector<uint8_t> ip_ref(u_m, 0u);
            std::vector<uint16_t> pc_ref(q_m, 0u);
            const uint32_t rk_ref = ref->m4ri_rref(H_ref.data(), tbl.data(), 16u, ip_ref.data(), pc_ref.data(), q_m, u_m, rw_m);
            REQUIRE(rk_ref > 0u);
            for (uint32_t isa : isas) {
                const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
                for (uint32_t cap : {0u, 1u, 2u, 4u, 8u, 16u, 64u}) {
                    std::vector<uint64_t> H_cur = H_orig;
                    std::vector<uint64_t> small_tbl(size_t{cap > 0u ? cap : 1u} * rw_m, 0u);
                    std::vector<uint8_t> ip_cur(u_m, 0u);
                    std::vector<uint16_t> pc_cur(q_m, 0u);
                    const uint32_t rk = kt->m4ri_rref(H_cur.data(), cap > 0u ? small_tbl.data() : nullptr,
                                                      cap, ip_cur.data(), pc_cur.data(), q_m, u_m, rw_m);
                    if (cap < 2u) {
                        REQUIRE(rk == 0u);
                    } else {
                        REQUIRE(rk == rk_ref);
                        REQUIRE(ip_cur == ip_ref);
                        REQUIRE(std::memcmp(pc_cur.data(), pc_ref.data(), size_t{rk} * sizeof(uint16_t)) == 0);
                        REQUIRE(H_cur == H_ref);
                    }
                }
            }
        }
    }
#endif

    // 11c. Public C99 API 5-ISA bit-exact parity for odd-tail S in {64, 72, 136, 1408}
    //      across BLOCK_PC, BLOCK_P32 (incl. compact_w K=4096 @ S=64), and S-5 (101/102/103)!
    {
        auto verify_5isa_profile = [&](uint32_t prof, uint32_t K, uint32_t S, uint32_t loss_pct, uint32_t ovh, bool borrow) {
            const uint32_t lost = (K * loss_pct) / 100u;
            const uint32_t surv = K - lost;
            const uint32_t nrep = lost + ovh;
            const size_t stride = (size_t{S} + 63u) & ~size_t{63u};
            AlignedBuf src_b, rep_ref_b, rep_cur_b, slot_b, out_b;
            src_b.resize(size_t{K} * stride);
            rep_ref_b.resize(size_t{nrep} * stride);
            rep_cur_b.resize(size_t{nrep} * stride);
            const size_t nslots = borrow ? size_t{K + 2u} : size_t{surv + nrep};
            slot_b.resize(nslots * stride);
            out_b.resize(size_t{K} * stride);
            for (size_t i = 0u; i < src_b.len; ++i) src_b.ptr[i] = static_cast<uint8_t>(rng.next_u64());
            std::vector<const uint8_t*> sp(K);
            for (uint32_t i = 0u; i < K; ++i) sp[i] = src_b.ptr + size_t{i} * stride;
            std::vector<uint32_t> rids(nrep);
            std::vector<uint8_t*> rp_ref(nrep), rp_cur(nrep);
            for (uint32_t r = 0u; r < nrep; ++r) {
                rids[r] = K + r;
                rp_ref[r] = rep_ref_b.ptr + size_t{r} * stride;
                rp_cur[r] = rep_cur_b.ptr + size_t{r} * stride;
            }
            for (size_t ii = 0u; ii < isas.size(); ++ii) {
                serval_v2_options_t o{};
                REQUIRE(serval_fountain_v2_config_default(&o, prof) == SERVAL_STATUS_OK);
                o.k = K; o.packet_bytes = S; o.isa = isas[ii];
                o.flags = borrow ? (SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR) : 0u;
                for (uint32_t b = 0u; b < 32u; ++b) o.code_seed[b] = static_cast<uint8_t>(b * 7u + prof + S);
                size_t ws_sz = 0u;
                REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
                AlignedBuf ws; ws.resize(ws_sz);
                uint8_t** rp = (ii == 0u) ? rp_ref.data() : rp_cur.data();
                REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rp, nrep, ws.ptr, ws.len) == SERVAL_STATUS_OK);
                if (ii > 0u) {
                    for (uint32_t r = 0u; r < nrep; ++r) REQUIRE(std::memcmp(rp_cur[r], rp_ref[r], S) == 0);
                }
                std::vector<uint32_t> pids(nslots, 0u);
                std::vector<uint8_t*> slots(nslots, nullptr), outs(K, nullptr);
                for (size_t s = 0u; s < nslots; ++s) slots[s] = slot_b.ptr + s * stride;
                for (uint32_t i = 0u; i < surv; ++i) { pids[i] = i; std::memcpy(slots[i], sp[i], S); }
                for (uint32_t r = 0u; r < nrep; ++r) { pids[surv + r] = rids[r]; std::memcpy(slots[surv + r], rp[r], S); }
                for (uint32_t i = 0u; i < K; ++i) outs[i] = borrow ? slots[i] : (out_b.ptr + size_t{i} * stride);
                o.role = SERVAL_V2_ROLE_DECODER;
                REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
                ws.resize(ws_sz);
                REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), surv + nrep,
                                                        outs.data(), ws.ptr, ws.len) == SERVAL_STATUS_OK);
                for (uint32_t i = 0u; i < K; ++i) REQUIRE(std::memcmp(outs[i], sp[i], S) == 0);
            }
        };

        // BLOCK_PC odd-tail S={64, 72, 136, 1408}
        for (uint32_t S : {64u, 72u, 136u, 1408u}) {
            verify_5isa_profile(SERVAL_WIRE_V2_BLOCK_PC, 1024u, S, 99u, 0u, (S & 63u) == 0u);
            verify_5isa_profile(SERVAL_WIRE_V2_BLOCK_P32, 1024u, S, 50u, 0u, (S & 63u) == 0u);
        }
        // BLOCK_P32 compact_w high-loss K=4096 @ S=64 across all 5 ISAs
        verify_5isa_profile(SERVAL_WIRE_V2_BLOCK_P32, 4096u, 64u, 99u, 1u, true);
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        for (uint32_t S : {64u, 72u, 136u, 320u, 1408u}) {
            verify_5isa_profile(SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL, 64u, S, 50u, 0u, false);
            verify_5isa_profile(SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT, 64u, S, 50u, 0u, false);
        }
        for (uint32_t S : {64u, 72u, 136u}) {
            verify_5isa_profile(SERVAL_WIRE_V2_BLOCK_B32_HEAVY, 1024u, S, 95u, 2u, false);
        }
        // B32_HEAVY K=4096 multi-strip (S=64 single-strip + S=128 & S=320 multi-strip streaming) across all 5 ISAs!
        for (uint32_t S : {64u, 128u, 320u}) {
            verify_5isa_profile(SERVAL_WIRE_V2_BLOCK_B32_HEAVY, 4096u, S, 95u, 2u, (S & 63u) == 0u);
        }
#endif
    }

    // 11d. [R2 P0-1 & P2-1] BLOCK_P32 compact_w multi-strip (e_bytes < shared_compact_bytes < extra)
    //      exact reproducer: K=1024, PB=128, u_cap=0, keep first 4 of every 8 sys + 512 repairs, s=53,
    //      across ALL 5 ISAs and both exact workspace & +32 B non-64B-aligned slack!
    {
        for (uint32_t pb : {128u, 256u}) {
            serval_v2_options_t o{};
            REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_P32) == SERVAL_STATUS_OK);
            o.k = 1024u;
            o.packet_bytes = pb;
            o.u_cap = 0u;
            o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
            o.session_epoch = 53u;
            for (uint32_t i = 0u; i < 32u; ++i) o.code_seed[i] = static_cast<uint8_t>((53u * 37u + i * 13u + 4u) & 0xFFu);

            size_t ws_sz = 0u;
            REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);
            AlignedBuf src_b, rep_b, slot_b, ws;
            src_b.resize(size_t{1024u} * pb);
            rep_b.resize(size_t{512u} * pb);
            slot_b.resize(size_t{1026u} * pb);
            ws.resize(ws_sz + 64u);
            for (size_t i = 0u; i < src_b.len; ++i) src_b.ptr[i] = static_cast<uint8_t>((i * 31u + 17u) & 0xFFu);
            std::vector<const uint8_t*> sp(1024u);
            for (uint32_t i = 0u; i < 1024u; ++i) sp[i] = src_b.ptr + size_t{i} * pb;
            std::vector<uint32_t> rids(512u);
            std::vector<uint8_t*> rp(512u);
            for (uint32_t r = 0u; r < 512u; ++r) { rids[r] = 1024u + r; rp[r] = rep_b.ptr + size_t{r} * pb; }
            o.isa = SERVAL_ISA_SCALAR;
            REQUIRE(serval_fountain_v2_encode_block(&o, sp.data(), rids.data(), rp.data(), 512u, ws.ptr, ws_sz) == SERVAL_STATUS_OK);

            for (uint32_t isa : isas) {
                for (size_t extra_slack : {size_t{0u}, size_t{32u}}) {
                    o.isa = isa;
                    std::vector<uint32_t> pids(1024u);
                    std::vector<uint8_t*> slots(1026u), outs(1024u);
                    for (uint32_t i = 0u; i < 1026u; ++i) slots[i] = slot_b.ptr + size_t{i} * pb;
                    uint32_t cur = 0u;
                    for (uint32_t i = 0u; i < 1024u; ++i) {
                        if ((i & 7u) < 4u) {
                            pids[cur] = i;
                            std::memcpy(slots[cur], sp[i], pb);
                            outs[i] = slots[cur];
                            ++cur;
                        }
                    }
                    uint32_t r_cur = 0u;
                    for (uint32_t i = 0u; i < 1024u; ++i) {
                        if ((i & 7u) >= 4u) {
                            pids[cur] = rids[r_cur];
                            std::memcpy(slots[cur], rp[r_cur], pb);
                            outs[i] = slots[cur];
                            ++cur;
                            ++r_cur;
                        }
                    }
                    REQUIRE(cur == 1024u);
                    REQUIRE(serval_fountain_v2_decode_block(&o, pids.data(), slots.data(), 1024u,
                                                            outs.data(), ws.ptr, ws_sz + extra_slack) == SERVAL_STATUS_OK);
                    for (uint32_t i = 0u; i < 1024u; ++i) REQUIRE(std::memcmp(outs[i], sp[i], pb) == 0);
                }
            }
        }
    }

#if (defined(__linux__) || defined(__APPLE__)) && \
    !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY) && \
    !SERVAL_V2_TEST_UNDER_SANITIZER && \
    defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    // 11e. [R2 P1-1] B32_HEAVY 64 KiB worker-thread stack regression (K=1024 & K=4096 @ S in {64, 128})!
    {
        struct B32StackArg {
            serval_v2_options_t opt;
            const uint8_t* const* sp;
            const uint32_t* rids;
            uint8_t* const* rp;
            size_t nrep;
            const uint32_t* pids;
            uint8_t* const* slots;
            size_t pkt_cnt;
            uint8_t* const* outs;
            void* ws;
            size_t ws_sz;
            int32_t enc_rc;
            int32_t dec_rc;
        };
        auto worker = [](void* raw) -> void* {
            auto* a = static_cast<B32StackArg*>(raw);
            a->enc_rc = serval_fountain_v2_encode_block(&a->opt, a->sp, a->rids, a->rp, a->nrep, a->ws, a->ws_sz);
            if (a->enc_rc == SERVAL_STATUS_OK) {
                for (size_t r = 0u; r < a->nrep; ++r) {
                    const size_t surv = a->opt.k - (a->nrep - 2u);
                    std::memcpy(a->slots[surv + r], a->rp[r], a->opt.packet_bytes);
                }
                a->dec_rc = serval_fountain_v2_decode_block(&a->opt, a->pids, a->slots, a->pkt_cnt,
                                                            a->outs, a->ws, a->ws_sz);
            }
            return nullptr;
        };
        size_t want_stk = 65536u;
#if defined(PTHREAD_STACK_MIN)
        if (static_cast<size_t>(PTHREAD_STACK_MIN) > want_stk) {
            want_stk = static_cast<size_t>(PTHREAD_STACK_MIN);
        }
#endif
        for (uint32_t K : {1024u, 4096u}) {
            for (uint32_t S : {64u, 128u}) {
                serval_v2_options_t o{};
                REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_B32_HEAVY) == SERVAL_STATUS_OK);
                o.k = K;
                o.packet_bytes = S;
                o.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
                o.session_epoch = 29u;
                for (uint32_t b = 0u; b < 32u; ++b) o.code_seed[b] = static_cast<uint8_t>(b * 17u + K + S);
                size_t ws_sz = 0u;
                REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_OK);

                const uint32_t surv = K / 100u;
                const uint32_t nrep = K - surv + 2u;
                AlignedBuf src_b, rep_b, slot_b, ws;
                src_b.resize(size_t{K} * S);
                rep_b.resize(size_t{nrep} * S);
                slot_b.resize(size_t{K + 2u} * S);
                ws.resize(ws_sz);
                for (size_t i = 0u; i < src_b.len; ++i) src_b.ptr[i] = static_cast<uint8_t>((i * 47u + 11u) & 0xFFu);
                std::vector<const uint8_t*> sp(K);
                for (uint32_t i = 0u; i < K; ++i) sp[i] = src_b.ptr + size_t{i} * S;
                std::vector<uint32_t> rids(nrep), pids(K + 2u);
                std::vector<uint8_t*> rp(nrep), slots(K + 2u), outs(K);
                for (uint32_t r = 0u; r < nrep; ++r) { rids[r] = K + r; rp[r] = rep_b.ptr + size_t{r} * S; }
                for (uint32_t i = 0u; i < K + 2u; ++i) slots[i] = slot_b.ptr + size_t{i} * S;
                for (uint32_t i = 0u; i < surv; ++i) { pids[i] = i; std::memcpy(slots[i], sp[i], S); outs[i] = slots[i]; }
                for (uint32_t r = 0u; r < nrep; ++r) {
                    pids[surv + r] = rids[r];
                    if (r < K - surv) outs[surv + r] = slots[surv + r];
                }

                B32StackArg arg{o, sp.data(), rids.data(), rp.data(), nrep,
                                pids.data(), slots.data(), K + 2u, outs.data(),
                                ws.ptr, ws_sz, -999, -999};
                pthread_attr_t attr;
                REQUIRE(pthread_attr_init(&attr) == 0);
                REQUIRE(pthread_attr_setstacksize(&attr, want_stk) == 0);
                pthread_t tid{};
                REQUIRE(pthread_create(&tid, &attr, worker, &arg) == 0);
                REQUIRE(pthread_join(tid, nullptr) == 0);
                REQUIRE(pthread_attr_destroy(&attr) == 0);
                REQUIRE(arg.enc_rc == SERVAL_STATUS_OK);
                REQUIRE(arg.dec_rc == SERVAL_STATUS_OK);
                for (uint32_t i = 0u; i < K; ++i) REQUIRE(std::memcmp(outs[i], sp[i], S) == 0);
            }
        }
    }
#endif
    std::printf("  [OK] Cycle-2 Targeted Regressions & 5-ISA Parity PASSED (%zu ISAs)!\n", isas.size());
}

}  // namespace

int main() {
#if defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)
    std::printf("=== Serval v2 Mode-1 Fountain Public Shared-Lib Test Suite (host=%s) ===\n",
                serval_host_max_isa_name());
    test_5_memory_budgets();
    test_6_e2e_public_api_matrix();
    test_7_abi_contracts_and_corruption();
    test_8_block_p32_kats_ram_and_parity();
    test_9_s5_experimental_profiles_and_g_batching();
    test_10_r2_audit_regressions();
    test_11_cycle2_kernels_and_5isa_parity();
    std::printf("ALL SERVAL V2 FOUNTAIN SHARED-LIB TESTS PASSED (%llu assertions verified).\n",
                static_cast<unsigned long long>(g_checks));
#else
    std::printf("=== Serval v2 Mode-1 Fountain (PC6/PC5 S-4a + P32 S-4b + S-5) Test Suite (host=%s) ===\n",
                serval_host_max_isa_name());
    test_1_prf_and_precode_kats();
    test_2_krylov_pencil_corpus();
    test_3_simd_kernel_parity();
    test_4_peeling_witnesses_and_shake_sweep();
    test_5_memory_budgets();
    test_6_e2e_public_api_matrix();
    test_7_abi_contracts_and_corruption();
    test_8_block_p32_kats_ram_and_parity();
    test_9_s5_experimental_profiles_and_g_batching();
    test_10_r2_audit_regressions();
    test_11_cycle2_kernels_and_5isa_parity();
    std::printf("ALL SERVAL V2 FOUNTAIN TESTS PASSED (%llu assertions verified).\n",
                static_cast<unsigned long long>(g_checks));
#endif
    return 0;
}
