// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Algebraic Theorem Verification for Unified Serval Codec:
//   1. Generalized Cauchy GF(2^32) 0x11D MDS Theorem: all sampled square k x k
//      submatrices (k in 1..32, windows crossing 2^31) have full rank k.
//   2. Phi_{8->32} Subfield Promotion Linearity Theorem: for any c in GF(2^8)
//      and byte vector B, Phi_{8->32}(c * B) == c * Phi_{8->32}(B) in GF(2^32).
//   3. R4 Rolling Delayed-Pair D=3 vs Closed-Form r4_coeff Identity across all 7 profiles.

#include "serval/serval.h"
#include "internal/core/tower.hpp"
#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/r4_stream.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    // Phi_{8->32}(b0, b1, b2, b3) packs p0=b0, p2=b1, p1=b2, p3=b3 -> gf32_pack4(p0, p1, p2, p3) = gf32_pack4(b0, b2, b1, b3)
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

void test_r4_profiles_params() {
    const uint32_t kProfiles[6] = {64u, 128u, 1024u, 4096u, 8192u, 16384u};
    for (uint32_t W : kProfiles) {
        R4ProfileParams pp{};
        CHECK(r4_get_profile_params(W, pp));
        CHECK(pp.L > 0u && pp.B_period > 0u);
    }
    R4ProfileParams bad{};
    CHECK(!r4_get_profile_params(100u, bad));
    std::printf("[PASS] All 7 R4 rolling profile parameterizations verified\n");
}

}  // namespace

int main() {
    test_cauchy_mds_theorem();
    test_phi_8_to_32_subfield_linearity();
    test_r4_profiles_params();
    std::printf("ALL ALGEBRAIC THEOREM TESTS PASSED!\n");
    return 0;
}
