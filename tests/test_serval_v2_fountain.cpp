// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Comprehensive Wave-1 S-4a (Serval v2 Mode-1 Fountain PC6/PC5) unit, witness,
// differential-ISA, workspace-ceiling, and C99 ABI contract test suite.

#include "serval/serval_c.h"
#if !defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)
#include "internal/v2_fountain/v2_fountain_internal.hpp"
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
    if (serval_isa_supported(SERVAL_ISA_AVX2_GFNI) != 0) {
        isas.push_back(SERVAL_ISA_AVX2_GFNI);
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

    // P32 config_default works; workspace returns UNSUPPORTED in Wave 1
    REQUIRE(serval_fountain_v2_config_default(&o, SERVAL_WIRE_V2_BLOCK_P32) == SERVAL_STATUS_OK);
    REQUIRE(o.u_cap == 192u && o.k == 1024u);
    REQUIRE(serval_fountain_v2_workspace_bytes(&o, &ws_sz) == SERVAL_STATUS_UNSUPPORTED);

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

}  // namespace

int main() {
#if defined(SERVAL_V2_FOUNTAIN_PUBLIC_API_ONLY)
    std::printf("=== Serval v2 Mode-1 Fountain Public Shared-Lib Test Suite (host=%s) ===\n",
                serval_host_max_isa_name());
    test_5_memory_budgets();
    test_6_e2e_public_api_matrix();
    test_7_abi_contracts_and_corruption();
    std::printf("ALL SERVAL V2 FOUNTAIN SHARED-LIB TESTS PASSED (%llu assertions verified).\n",
                static_cast<unsigned long long>(g_checks));
#else
    std::printf("=== Serval v2 Mode-1 Fountain (PC6/PC5 S-4a) Test Suite (host=%s) ===\n",
                serval_host_max_isa_name());
    test_1_prf_and_precode_kats();
    test_2_krylov_pencil_corpus();
    test_3_simd_kernel_parity();
    test_4_peeling_witnesses_and_shake_sweep();
    test_5_memory_budgets();
    test_6_e2e_public_api_matrix();
    test_7_abi_contracts_and_corruption();
    std::printf("ALL SERVAL V2 FOUNTAIN TESTS PASSED (%llu assertions verified).\n",
                static_cast<unsigned long long>(g_checks));
#endif
    return 0;
}
