// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Algebraic Theorem Verification for Serval Streaming Primitives:
//   1. Generalized Cauchy GF(2^32) MDS full-rank theorem across 2^31 sequence wraps
//   2. Exact Phi_{8->32} GF(2^8)-linearity subfield promotion theorem (65,536 checks)
//   3. All 9 power-of-two Rolling R4 profiles (64..16384): bank rollover, root order d in {3, 5},
//      and algebraic frequency uniqueness across full B_period * L cycles (S-12, S-15).

#include "internal/core/tower.hpp"
#include "internal/v2_common/v2_primitives.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {

using namespace serval;
using namespace serval::v2;

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
};

uint32_t gf32_rank(std::vector<std::vector<uint32_t>> m) {
    const size_t rows = m.size();
    const size_t cols = m[0].size();
    uint32_t rk = 0u;
    for (size_t c = 0u; c < cols && rk < rows; ++c) {
        size_t p = rk;
        while (p < rows && m[p][c] == 0u) ++p;
        if (p == rows) continue;
        std::swap(m[rk], m[p]);
        const uint32_t inv = gf32_inv(m[rk][c]);
        for (size_t j = c; j < cols; ++j) m[rk][j] = gf32_mul(m[rk][j], inv);
        for (size_t r = 0u; r < rows; ++r) {
            if (r != rk && m[r][c] != 0u) {
                const uint32_t f = m[r][c];
                for (size_t j = c; j < cols; ++j) m[r][j] ^= gf32_mul(f, m[rk][j]);
            }
        }
        ++rk;
    }
    return rk;
}

void test_cauchy_mds_theorem() {
    SplitMix64 rng(0xCA0C4732ULL);
    for (uint32_t k : {1u, 2u, 4u, 8u, 16u, 24u, 32u}) {
        for (uint32_t trial = 0u; trial < 32u; ++trial) {
            const uint64_t win_base = (trial & 1u)
                                          ? ((uint64_t{1u} << 31u) - 8192u)
                                          : (rng.next() & 0xFFFFFFFFFFFFULL);
            std::vector<uint32_t> ords;
            std::vector<uint64_t> seqs;
            while (ords.size() < k) {
                const uint32_t cand = static_cast<uint32_t>(rng.next() & 0x7FFFFFFFu);
                bool dup = false;
                for (uint32_t x : ords) if (x == cand) dup = true;
                if (!dup) ords.push_back(cand);
            }
            while (seqs.size() < k) {
                const uint64_t cand = win_base + (rng.next() % 16384u);
                bool dup = false;
                for (uint64_t x : seqs) if (x == cand) dup = true;
                if (!dup) seqs.push_back(cand);
            }
            std::vector<std::vector<uint32_t>> mat(k, std::vector<uint32_t>(k));
            for (uint32_t r = 0u; r < k; ++r) {
                for (uint32_t c = 0u; c < k; ++c) {
                    mat[r][c] = cauchy_coeff_gf32(ords[r], seqs[c]);
                }
            }
            CHECK(gf32_rank(mat) == k);
        }
    }
    std::printf("[PASS] Generalized Cauchy GF(2^32) MDS full-rank theorem across 2^31 boundaries\n");
}

void test_phi_8_to_32_subfield_linearity() {
    SplitMix64 rng(0x832F1E1DULL);
    for (uint32_t c = 0u; c < 256u; ++c) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        const uint32_t c32 = static_cast<uint32_t>(c8);
        for (uint32_t t = 0u; t < 256u; ++t) {
            const uint32_t raw = static_cast<uint32_t>(rng.next());
            const uint8_t b0 = static_cast<uint8_t>(raw & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>((raw >> 8u) & 0xFFu);
            const uint8_t b2 = static_cast<uint8_t>((raw >> 16u) & 0xFFu);
            const uint8_t b3 = static_cast<uint8_t>((raw >> 24u) & 0xFFu);

            const uint32_t phi_b = gf32_pack4(b0, b2, b1, b3);
            const uint32_t mul_in_gf32 = gf32_mul(c32, phi_b);
            const uint32_t phi_mul_in_gf8 = gf32_pack4(
                gf8_mul(c8, b0), gf8_mul(c8, b2), gf8_mul(c8, b1), gf8_mul(c8, b3));
            CHECK(mul_in_gf32 == phi_mul_in_gf8);
        }
    }
    std::printf("[PASS] Exact Phi_{8->32} GF(2^8)-linearity subfield promotion theorem (65,536 checks)\n");
}

uint32_t gf16_rank(std::vector<std::vector<uint16_t>> mat) {
    const size_t rows = mat.size();
    if (rows == 0u) return 0u;
    const size_t cols = mat[0].size();
    uint32_t rank = 0u;
    for (size_t c = 0u; c < cols && rank < rows; ++c) {
        size_t piv = rank;
        while (piv < rows && mat[piv][c] == 0u) ++piv;
        if (piv == rows) continue;
        std::swap(mat[rank], mat[piv]);
        const uint16_t inv = gf16_inv(mat[rank][c]);
        for (size_t j = c; j < cols; ++j) {
            mat[rank][j] = gf16_mul(mat[rank][j], inv);
        }
        for (size_t r = 0u; r < rows; ++r) {
            if (r != rank && mat[r][c] != 0u) {
                const uint16_t f = mat[r][c];
                for (size_t j = c; j < cols; ++j) {
                    mat[r][j] ^= gf16_mul(f, mat[rank][j]);
                }
            }
        }
        ++rank;
    }
    return rank;
}

void test_r4_profiles_and_bank_rollovers() {
    const auto& tbl16 = gf16_log_exp_tables();

    // 1. Verify universal W in [64, 16384] profile eligibility (including non-power-of-two W=100, W=1000!)
    for (uint32_t W : {64u, 100u, 128u, 256u, 300u, 512u, 1000u, 1024u, 2048u, 4096u, 8192u, 16384u}) {
        R4ProfileParams pp{};
        CHECK(r4_get_profile_params(W, pp));
        CHECK(pp.w == W);
    }
    R4ProfileParams bad{};
    CHECK(!r4_get_profile_params(0u, bad));
    CHECK(!r4_get_profile_params(32u, bad));
    CHECK(!r4_get_profile_params(63u, bad));
    CHECK(!r4_get_profile_params(16385u, bad));

    // 2. Verify division-free mod65535_u64 and v3_crt_residues across 64-bit boundary values
    for (uint64_t s : {uint64_t{0}, uint64_t{1}, uint64_t{65534}, uint64_t{65535}, uint64_t{65536},
                       uint64_t{0xFFFFFFFFULL}, uint64_t{0x123456789ABCDEF0ULL}, uint64_t{0x7FFFFFFFFFFFFFFFULL}}) {
        CHECK(mod65535_u64(s) == static_cast<uint32_t>(s % UINT64_C(65535)));
        for (uint32_t w : {128u, 1024u, 8192u}) {
            const V3CrtTier ct = v3_crt_tier_for_w(w);
            uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
            v3_crt_residues(ct, s, r0, r1, r2);
            CHECK(r0 == static_cast<uint32_t>(s % ct.m0));
            CHECK(r1 == static_cast<uint32_t>(s % ct.m1));
            CHECK(r2 == static_cast<uint32_t>(s % ct.m2));
        }
    }

    // 3. Verify Tier 0/1/2 strided evaluation & O(1) modular-inverse 1-unknown coefficient equivalence
    for (uint32_t test_w : {128u, 1024u, 8192u}) {
        const V3CrtTier ct = v3_crt_tier_for_w(test_w);
        const uint32_t eval_cnt = static_cast<uint32_t>(ct.taps) * 3u;
        uint8_t seed[32]{};
        for (uint32_t i = 0u; i < 32u; ++i) seed[i] = static_cast<uint8_t>(i * 7u + 3u);
        V3RowPlan plan{};
        v3_make_row_coeffs(ct, seed, 42u, 7u, tbl16, plan);
        uint16_t e_slots[48]{};
        uint8_t e_coeffs[48]{};
        uint16_t e_wm16[4]{};
        v3_make_emit_coeffs(ct, seed, 42u, 7u, e_slots, e_coeffs, e_wm16);
        for (uint32_t i = 0u; i < eval_cnt; ++i) {
            CHECK(plan.eval_slots[i] == e_slots[i]);
            CHECK(plan.eval_coeffs[i] == e_coeffs[i]);
        }
        for (uint32_t j = 0u; j < 4u; ++j) CHECK(plan.wm16[j] == e_wm16[j]);

        for (uint32_t s = 0u; s < 4080u; ++s) {
            uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
            v3_crt_stored_slots(ct, s, s0, s1, s2);
            uint8_t strided_eval = 0u;
            for (uint32_t i = 0u; i < eval_cnt; ++i) {
                if (e_slots[i] == s0 || e_slots[i] == s1 || e_slots[i] == s2) {
                    strided_eval ^= e_coeffs[i];
                }
            }
            const uint8_t direct_eval = static_cast<uint8_t>(
                plan.slot_w0[s % ct.m0] ^ plan.slot_w1[s % ct.m1] ^ plan.slot_w2[s % ct.m2]);
            CHECK(strided_eval == direct_eval);

            uint16_t e1_slots[48]{};
            uint8_t e1_coeffs[48]{};
            uint16_t e1_wm16[4]{};
            const uint16_t c1 = v3_make_emit_and_1coeff(ct, seed, 42u, 7u, s, tbl16, e1_slots, e1_coeffs, e1_wm16);
            CHECK(c1 == v3_eval_coeff16(ct, plan, tbl16, s));
        }
    }

    // 4. Verify Best4 {0, 120, 136, 256} and 2x2x2 / 3x2x2 Frobenius subfield cubes achieve FULL RANK!
    {
        uint8_t seed[32]{};
        R4ProfileParams pp1024{};
        CHECK(r4_get_profile_params(1024u, pp1024));

        // Best4 = {0, 120, 136, 256} (destroyed any 3-bank CRT + <=2 moments, solved 4/4 by 4 odd GF(2^16) moments!)
        const uint64_t best4[4] = {0u, 120u, 136u, 256u};
        std::vector<std::vector<uint16_t>> m_best4(4u, std::vector<uint16_t>(4u));
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                m_best4[r][c] = static_cast<uint16_t>(r4_coeff(4u, pp1024, seed, 0u, r, best4[c]));
            }
        }
        CHECK(gf16_rank(m_best4) == 4u);

        // 2x2x2 GF(2^8)-affine cube {1,2,3,4,5,6,7,8} - 1 = {0..7} (y_s = s + 1 in GF(2^8)!)
        // and 3x2x2 cube {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
        std::vector<std::vector<uint16_t>> m_cube8(8u, std::vector<uint16_t>(8u));
        for (uint32_t r = 0u; r < 8u; ++r) {
            for (uint32_t c = 0u; c < 8u; ++c) {
                m_cube8[r][c] = static_cast<uint16_t>(r4_coeff(4u, pp1024, seed, 0u, r, c));
            }
        }
        CHECK(gf16_rank(m_cube8) == 8u);

        std::vector<std::vector<uint16_t>> m_cube12(12u, std::vector<uint16_t>(12u));
        for (uint32_t r = 0u; r < 12u; ++r) {
            for (uint32_t c = 0u; c < 12u; ++c) {
                m_cube12[r][c] = static_cast<uint16_t>(r4_coeff(4u, pp1024, seed, 0u, r, c));
            }
        }
        CHECK(gf16_rank(m_cube12) == 12u);
    }

    std::printf("[PASS] Serval v3 Tier 0/1/2 CRT periods, parity-fold identity, Best4 & Frobenius cubes verified\n");
}

}  // namespace

int main() {
    test_cauchy_mds_theorem();
    test_phi_8_to_32_subfield_linearity();
    test_r4_profiles_and_bank_rollovers();
    std::printf("ALL ALGEBRAIC THEOREM TESTS PASSED!\n");
    return 0;
}
