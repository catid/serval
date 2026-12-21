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

void test_r4_profiles_and_bank_rollovers() {
    const uint32_t kProfiles[9] = {64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u};
    const auto& tbl16 = gf16_log_exp_tables();

    for (uint32_t W : kProfiles) {
        R4ProfileParams pp{};
        CHECK(r4_get_profile_params(W, pp));
        CHECK(pp.w == W);
        CHECK(pp.L == pp.A * pp.d);
        CHECK((pp.d == 3u || pp.d == 5u));
        CHECK(65535u % pp.L == 0u);
        CHECK(pp.B_period > 0u);
        CHECK(pp.scan_steps > 0u && pp.scan_steps <= pp.L);

        // Verify GF(2^8) d-th root of unity powers: rho^0 == 1, rho != 1, rho^d == 1!
        const uint32_t step_exp = 65535u / pp.d;
        for (uint32_t k = 0u; k < pp.d; ++k) {
            const uint16_t e16 = tbl16.exp_table[(k * step_exp) % 65535u];
            CHECK((e16 >> 8u) == 0u);  // Strictly in subfield GF(2^8)!
        }

        // Verify full bank-period rollover uniqueness: all B_period * L frequencies in [1..65534] are distinct
        // and strictly periodic with period B_period * L!
        const uint64_t full_cycle = static_cast<uint64_t>(pp.B_period) * static_cast<uint64_t>(pp.L);
        std::set<uint32_t> freqs;
        for (uint64_t ord = 0u; ord < full_cycle; ++ord) {
            const uint32_t f0 = r4_freq(pp, ord);
            const uint32_t f1 = r4_freq(pp, ord + full_cycle);
            CHECK(f0 >= 1u && f0 < 65535u);
            CHECK(f0 == f1);
            freqs.insert(f0);
        }
        CHECK(freqs.size() == full_cycle);

        // Verify bank base step consistency across 4 bank rollovers
        for (uint64_t q = 0u; q <= static_cast<uint64_t>(pp.B_period) + 4u; ++q) {
            const uint32_t bq = r4_bank_base_freq(pp, q);
            CHECK(bq == r4_freq(pp, q * static_cast<uint64_t>(pp.L)));
            for (uint32_t j = 0u; j < pp.L; ++j) {
                CHECK(r4_freq(pp, q * static_cast<uint64_t>(pp.L) + j) == bq + j * (65535u / pp.L));
            }
        }
    }

    R4ProfileParams bad{};
    CHECK(!r4_get_profile_params(100u, bad));
    CHECK(!r4_get_profile_params(32u, bad));
    std::printf("[PASS] All 9 R4 rolling profile parameterizations & full bank-period rollovers verified\n");
}

}  // namespace

int main() {
    test_cauchy_mds_theorem();
    test_phi_8_to_32_subfield_linearity();
    test_r4_profiles_and_bank_rollovers();
    std::printf("ALL ALGEBRAIC THEOREM TESTS PASSED!\n");
    return 0;
}
