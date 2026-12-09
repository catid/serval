// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive algebraic verification, differential multi-ISA parity across all supported ISAs
// (Scalar, NEON, SSSE3, AVX128, AVX2, AVX2+GFNI, AVX-512, AVX-512+GFNI),
// and throughput microbenchmark for cheetah-rateless compute kernels.

#include "kernels/kernels.hpp"
#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/tower.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace serval;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
            std::fflush(stderr);                                                                \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    uint32_t next32() noexcept { return static_cast<uint32_t>(next()); }
    uint16_t next16() noexcept { return static_cast<uint16_t>(next()); }
    uint8_t next8() noexcept { return static_cast<uint8_t>(next()); }
};

void fill_random(std::vector<uint8_t>& buf, SplitMix64& rng) {
    size_t i = 0u;
    for (; i + 8u <= buf.size(); i += 8u) {
        const uint64_t v = rng.next();
        std::memcpy(buf.data() + i, &v, 8u);
    }
    for (; i < buf.size(); ++i) {
        buf[i] = rng.next8();
    }
}

std::vector<const KernelTable*> collect_available_kernels() {
    std::vector<const KernelTable*> out;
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
    for (IsaLevel isa : all_isas) {
        const KernelTable& kt = get_kernels_for_isa(isa);
        if (kt.isa == isa) {
            out.push_back(&kt);
        }
    }
    return out;
}

// ============================================================================
// Independent Brute-Force Algebraic Oracles
// ============================================================================

uint8_t eval_novel_bruteforce_gf8(const uint8_t* coeffs, uint32_t len, uint8_t x) noexcept {
    uint8_t s_vals[8];
    for (uint32_t j = 0u; j < 8u; ++j) s_vals[j] = eval_s_direct_gf8(j, x);
    uint8_t sum = 0u;
    for (uint32_t k = 0u; k < len; ++k) {
        if (coeffs[k] == 0u) continue;
        uint8_t basis = 1u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (((k >> j) & 1u) != 0u) basis = gf8_mul(basis, s_vals[j]);
        }
        sum = static_cast<uint8_t>(sum ^ gf8_mul(coeffs[k], basis));
    }
    return sum;
}

uint16_t eval_novel_bruteforce_gf16(const uint16_t* coeffs, uint32_t len, uint16_t x) noexcept {
    uint16_t s_vals[16];
    for (uint32_t j = 0u; j < 16u; ++j) s_vals[j] = eval_s_direct_gf16(j, x);
    uint16_t sum = 0u;
    for (uint32_t k = 0u; k < len; ++k) {
        if (coeffs[k] == 0u) continue;
        uint16_t basis = 1u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            if (((k >> j) & 1u) != 0u) basis = gf16_mul(basis, s_vals[j]);
        }
        sum = static_cast<uint16_t>(sum ^ gf16_mul(coeffs[k], basis));
    }
    return sum;
}

uint32_t eval_novel_bruteforce_gf32(const uint32_t* coeffs, uint32_t len, uint32_t x) noexcept {
    uint32_t s_vals[24];
    for (uint32_t j = 0u; j < 24u; ++j) s_vals[j] = eval_s_direct_gf32(j, x);
    uint32_t sum = 0u;
    for (uint32_t k = 0u; k < len; ++k) {
        if (coeffs[k] == 0u) continue;
        uint32_t basis = 1u;
        for (uint32_t j = 0u; j < 24u; ++j) {
            if (((k >> j) & 1u) != 0u) basis = gf32_mul(basis, s_vals[j]);
        }
        sum ^= gf32_mul(coeffs[k], basis);
    }
    return sum;
}

// Brute-force formal derivative of novel-basis polynomial in characteristic 2 via product rule:
//   d/dx [prod_{j in S} s_j(x)] = sum_{m in S} (s'_m(x) * prod_{j in S \ {m}} s_j(x))
//   and s'_m(x) == 1 identically!
// Independent check via direct monomial expansion of s_j(x) for small len (<= 65):
//   s_0(x) = x, s_{j+1}(x) = s_j(x)^2 + s_j(x).
//   In F_2[x], s_j(x) = sum_{r=0..j} C(j, r) x^{2^r} (actually exact F_2 poly: square shifts powers x->x^2!).
//   And its monomial derivative is d/dx [x^{2^0}] = 1, d/dx [x^{2^r}] = 0 for r >= 1, so s'_j(x) = 1!
//   Let's expand the ENTIRE polynomial P(x) into standard monomials c_0 + c_1 x + ... + c_{d} x^d,
//   differentiate term-by-term (d/dx x^k = (k & 1) ? x^{k-1} : 0), and evaluate at x!
template <typename Elem, typename MulFn>
Elem eval_monomial_deriv_of_novel(const Elem* coeffs, uint32_t len, Elem x, MulFn mul_fn) {
    // Build monomial polynomials for s_j(X) in F_2[X] (coefficients in {0,1}) up to degree < len.
    uint32_t max_bits = 0u;
    while ((uint32_t{1u} << max_bits) < len) ++max_bits;
    std::vector<std::vector<uint8_t>> s_poly(max_bits + 1u);
    s_poly[0] = {0u, 1u};  // s_0(X) = X
    for (uint32_t j = 0u; j < max_bits; ++j) {
        const auto& prev = s_poly[j];
        const size_t deg = (prev.size() - 1u) * 2u;
        s_poly[j + 1u].assign(deg + 1u, 0u);
        for (size_t d = 0u; d < prev.size(); ++d) {
            if (prev[d]) {
                s_poly[j + 1u][d] ^= 1u;
                s_poly[j + 1u][2u * d] ^= 1u;
            }
        }
    }
    std::vector<Elem> mono(len + 1u, Elem{0});
    for (uint32_t k = 0u; k < len; ++k) {
        if (coeffs[k] == Elem{0}) continue;
        std::vector<uint8_t> basis = {1u};
        for (uint32_t j = 0u; j <= max_bits; ++j) {
            if (((k >> j) & 1u) != 0u) {
                std::vector<uint8_t> next(basis.size() + s_poly[j].size() - 1u, 0u);
                for (size_t a = 0u; a < basis.size(); ++a) {
                    if (!basis[a]) continue;
                    for (size_t b = 0u; b < s_poly[j].size(); ++b) {
                        if (s_poly[j][b]) next[a + b] ^= 1u;
                    }
                }
                basis.swap(next);
            }
        }
        for (size_t d = 0u; d < basis.size() && d < mono.size(); ++d) {
            if (basis[d]) mono[d] = static_cast<Elem>(mono[d] ^ coeffs[k]);
        }
    }
    // Formal derivative in char 2: P'(x) = sum_{d odd} mono[d] * x^{d-1}
    Elem acc = Elem{0};
    Elem xpow = Elem{1};
    for (size_t d = 1u; d < mono.size(); ++d) {
        if ((d & 1u) != 0u) {
            acc = static_cast<Elem>(acc ^ mul_fn(mono[d], xpow));
        }
        xpow = mul_fn(xpow, x);
    }
    return acc;
}

// ============================================================================
// Test 1: Dispatcher & ScopedIsaOverride
// ============================================================================

void test_dispatch(const std::vector<const KernelTable*>& kernels) {
    const IsaLevel orig = active_isa();
    for (const KernelTable* kt : kernels) {
        ScopedIsaOverride guard(kt->isa);
        CHECK(get_kernels().isa == kt->isa);
        CHECK(std::strcmp(get_kernels().name, kt->name) == 0);
    }
    CHECK(active_isa() == orig);
    CHECK(get_kernels_for_isa(IsaLevel::Scalar).isa == IsaLevel::Scalar);
#if defined(__x86_64__) || defined(_M_X64)
    CHECK(get_kernels_for_isa(IsaLevel::Neon).isa == IsaLevel::Scalar);
#elif defined(__aarch64__) || defined(_M_ARM64)
    CHECK(get_kernels_for_isa(IsaLevel::Avx512Gfni).isa == IsaLevel::Scalar);
#endif
    std::printf("[PASS] test_dispatch (%zu ISA backends active:", kernels.size());
    for (const KernelTable* kt : kernels) std::printf(" %s", kt->name);
    std::printf(")\n");
}

// ============================================================================
// Test 2: Exhaustive 256x256 vgf2p8affineqb == vgf2p8mulb + Arbitrary Affine
// ============================================================================

void test_affine_and_gf8_primitives(const std::vector<const KernelTable*>& kernels) {
    uint8_t all_bytes[256];
    for (uint32_t i = 0u; i < 256u; ++i) all_bytes[i] = static_cast<uint8_t>(i);

    // Exhaustive 256 x 256: apply_affine_gf8(gf8_affine_matrix(c)) == scale_gf8(c) == gf8_mul(c, x)
    uint8_t out_aff[256];
    uint8_t out_mul[256];
    for (const KernelTable* kt : kernels) {
        for (uint32_t c = 0u; c < 256u; ++c) {
            const uint8_t c8 = static_cast<uint8_t>(c);
            const uint64_t mat = gf8_affine_matrix(c8);
            kt->apply_affine_gf8(out_aff, all_bytes, mat, 256u);
            kt->scale_gf8(out_mul, all_bytes, c8, 256u);
            for (uint32_t x = 0u; x < 256u; ++x) {
                const uint8_t ref = gf8_mul(c8, static_cast<uint8_t>(x));
                CHECK(out_aff[x] == ref);
                CHECK(out_mul[x] == ref);
            }
        }
    }

    // Arbitrary non-multiplication F_2-linear map: x -> x^2 ^ x (Artin-Schreier s_1)
    std::array<uint8_t, 8> cols{};
    for (int k = 0; k < 8; ++k) {
        const uint8_t bk = static_cast<uint8_t>(1u << k);
        cols[static_cast<size_t>(k)] = static_cast<uint8_t>(gf8_square(bk) ^ bk);
    }
    const uint64_t as_mat = gf8_cols_to_affine_mat(cols);

    SplitMix64 rng(0x1111222233334444ull);
    const size_t lengths[] = {0u, 1u, 7u, 15u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 257u};
    for (size_t n : lengths) {
        std::vector<uint8_t> src(n + 16u);
        fill_random(src, rng);
        std::vector<uint8_t> ref(n);
        for (size_t i = 0u; i < n; ++i) {
            ref[i] = static_cast<uint8_t>(gf8_square(src[i]) ^ src[i]);
        }
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> dst(n);
            kt->apply_affine_gf8(dst.data(), src.data(), as_mat, n);
            CHECK(dst == ref);
            // In-place aliasing check
            std::vector<uint8_t> inp(src.begin(), src.begin() + static_cast<ptrdiff_t>(n));
            kt->apply_affine_gf8(inp.data(), inp.data(), as_mat, n);
            CHECK(inp == ref);
        }
    }
    std::printf("[PASS] test_affine_and_gf8_primitives (256x256 affine==mul + Artin-Schreier)\n");
}

// ============================================================================
// Test 3: All 15 Twiddle16Kind + 7 Twiddle32Kind Vector & R2 Butterfly Parity
// ============================================================================

void test_vector_and_r2_primitives(const std::vector<const KernelTable*>& kernels) {
    // Collect one concrete representative for EVERY Twiddle16Kind (all 15!)
    uint16_t rep16[15]{};
    bool found16[15]{};
    for (uint32_t w = 0u; w < 65536u; ++w) {
        const uint8_t kind = static_cast<uint8_t>(make_gf16_twiddle(static_cast<uint16_t>(w)).kind);
        if (!found16[kind]) {
            found16[kind] = true;
            rep16[kind] = static_cast<uint16_t>(w);
        }
    }
    for (int k = 0; k < 15; ++k) CHECK(found16[k]);

    // Collect one concrete representative for EVERY Twiddle32Kind (all 7!)
    const uint32_t rep32[7] = {
        0x00000000u,  // Zero
        0x00000001u,  // One
        0x0000005Au,  // GF256
        0x0000A53Cu,  // GF65536
        0x5C3A0000u,  // ImaginaryV
        0x7E417E41u,  // DiagonalV
        0x9B4217E3u,  // General32
    };
    for (uint32_t k = 0u; k < 7u; ++k) {
        CHECK(static_cast<uint32_t>(make_gf32_twiddle(rep32[k]).kind) == k);
    }

    SplitMix64 rng(0xDEADBEEFCAFEBABEull);
    const size_t lengths[] = {0u, 1u, 7u, 31u, 32u, 33u, 63u, 64u, 65u, 97u, 128u, 131u, 513u};
    const KernelTable* ref_kt = kernels[0];

    for (size_t n : lengths) {
        // GF(2^8) scale, mul_add, bfly_r2_{fwd,inv}
        const uint8_t c8s[] = {0x00u, 0x01u, 0x02u, 0x20u, 0xBCu, 0xFFu};
        for (uint8_t c : c8s) {
            std::vector<uint8_t> s(n), d_init(n);
            fill_random(s, rng);
            fill_random(d_init, rng);

            std::vector<uint8_t> ref_sc(n), ref_ma = d_init, ref_x = d_init, ref_y = s;
            ref_kt->scale_gf8(ref_sc.data(), s.data(), c, n);
            ref_kt->mul_add_gf8(ref_ma.data(), s.data(), c, n);
            ref_kt->bfly_r2_fwd_gf8(ref_x.data(), ref_y.data(), c, n);

            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> sc(n), sc_in = s, ma = d_init, bx = d_init, by = s;
                kt->scale_gf8(sc.data(), s.data(), c, n);
                kt->scale_gf8(sc_in.data(), sc_in.data(), c, n);
                kt->mul_add_gf8(ma.data(), s.data(), c, n);
                kt->bfly_r2_fwd_gf8(bx.data(), by.data(), c, n);
                CHECK(sc == ref_sc);
                CHECK(sc_in == ref_sc);
                CHECK(ma == ref_ma);
                CHECK(bx == ref_x);
                CHECK(by == ref_y);
                kt->bfly_r2_inv_gf8(bx.data(), by.data(), c, n);
                CHECK(bx == d_init);
                CHECK(by == s);
            }
        }

        // GF(2^16) across all 15 Twiddle16Kind classes
        for (int k = 0; k < 15; ++k) {
            const uint16_t c = rep16[k];
            std::vector<uint8_t> s0(n), s1(n), d0(n), d1(n);
            fill_random(s0, rng);
            fill_random(s1, rng);
            fill_random(d0, rng);
            fill_random(d1, rng);

            std::vector<uint8_t> r_sc0(n), r_sc1(n), r_ma0 = d0, r_ma1 = d1;
            std::vector<uint8_t> r_x0 = d0, r_x1 = d1, r_y0 = s0, r_y1 = s1;
            ref_kt->scale_gf16(r_sc0.data(), r_sc1.data(), s0.data(), s1.data(), c, n);
            ref_kt->mul_add_gf16(r_ma0.data(), r_ma1.data(), s0.data(), s1.data(), c, n);
            ref_kt->bfly_r2_fwd_gf16(r_x0.data(), r_x1.data(), r_y0.data(), r_y1.data(), c, n);

            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> sc0(n), sc1(n), in0 = s0, in1 = s1;
                std::vector<uint8_t> ma0 = d0, ma1 = d1;
                std::vector<uint8_t> bx0 = d0, bx1 = d1, by0 = s0, by1 = s1;
                kt->scale_gf16(sc0.data(), sc1.data(), s0.data(), s1.data(), c, n);
                kt->scale_gf16(in0.data(), in1.data(), in0.data(), in1.data(), c, n);
                kt->mul_add_gf16(ma0.data(), ma1.data(), s0.data(), s1.data(), c, n);
                kt->bfly_r2_fwd_gf16(bx0.data(), bx1.data(), by0.data(), by1.data(), c, n);
                CHECK(sc0 == r_sc0 && sc1 == r_sc1);
                CHECK(in0 == r_sc0 && in1 == r_sc1);
                CHECK(ma0 == r_ma0 && ma1 == r_ma1);
                CHECK(bx0 == r_x0 && bx1 == r_x1 && by0 == r_y0 && by1 == r_y1);
                kt->bfly_r2_inv_gf16(bx0.data(), bx1.data(), by0.data(), by1.data(), c, n);
                CHECK(bx0 == d0 && bx1 == d1 && by0 == s0 && by1 == s1);
            }
        }

        // GF(2^32) across all 7 Twiddle32Kind classes
        for (int k = 0; k < 7; ++k) {
            const uint32_t c = rep32[k];
            std::vector<uint8_t> s[4], d[4];
            for (int q = 0; q < 4; ++q) {
                s[q].resize(n);
                d[q].resize(n);
                fill_random(s[q], rng);
                fill_random(d[q], rng);
            }
            const uint8_t* sp[4] = {s[0].data(), s[1].data(), s[2].data(), s[3].data()};
            std::vector<uint8_t> r_sc[4], r_ma[4], r_x[4], r_y[4];
            uint8_t* r_scp[4];
            uint8_t* r_map[4];
            uint8_t* r_xp[4];
            uint8_t* r_yp[4];
            for (int q = 0; q < 4; ++q) {
                r_sc[q].resize(n);
                r_ma[q] = d[q];
                r_x[q] = d[q];
                r_y[q] = s[q];
                r_scp[q] = r_sc[q].data();
                r_map[q] = r_ma[q].data();
                r_xp[q] = r_x[q].data();
                r_yp[q] = r_y[q].data();
            }
            ref_kt->scale_gf32(r_scp, sp, c, n);
            ref_kt->mul_add_gf32(r_map, sp, c, n);
            ref_kt->bfly_r2_fwd_gf32(r_xp, r_yp, c, n);

            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> sc[4], inp[4], ma[4], bx[4], by[4];
                uint8_t* scp[4];
                uint8_t* inpp[4];
                const uint8_t* cinpp[4];
                uint8_t* map[4];
                uint8_t* bxp[4];
                uint8_t* byp[4];
                for (int q = 0; q < 4; ++q) {
                    sc[q].resize(n);
                    inp[q] = s[q];
                    ma[q] = d[q];
                    bx[q] = d[q];
                    by[q] = s[q];
                    scp[q] = sc[q].data();
                    inpp[q] = inp[q].data();
                    cinpp[q] = inp[q].data();
                    map[q] = ma[q].data();
                    bxp[q] = bx[q].data();
                    byp[q] = by[q].data();
                }
                kt->scale_gf32(scp, sp, c, n);
                kt->scale_gf32(inpp, cinpp, c, n);
                kt->mul_add_gf32(map, sp, c, n);
                kt->bfly_r2_fwd_gf32(bxp, byp, c, n);
                for (int q = 0; q < 4; ++q) {
                    CHECK(sc[q] == r_sc[q]);
                    CHECK(inp[q] == r_sc[q]);
                    CHECK(ma[q] == r_ma[q]);
                    CHECK(bx[q] == r_x[q]);
                    CHECK(by[q] == r_y[q]);
                }
                kt->bfly_r2_inv_gf32(bxp, byp, c, n);
                for (int q = 0; q < 4; ++q) {
                    CHECK(bx[q] == d[q]);
                    CHECK(by[q] == s[q]);
                }
            }
        }
    }
    std::printf("[PASS] test_vector_and_r2_primitives (15 GF16 kinds + 7 GF32 kinds, odd/in-place)\n");
}

// ============================================================================
// Test 4: L2-Tiled Dense & Cauchy Matmul (GF8 / GF16 / GF32)
// ============================================================================

void test_matmul(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x5555AAAA6666BBBBull);
    const KernelTable* ref_kt = kernels[0];
    const uint32_t dst_counts[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 13u};
    const uint32_t src_counts[] = {0u, 1u, 2u, 5u, 31u, 32u, 33u, 49u};

    // GF(2^8) Cauchy matmul
    for (uint32_t nr : dst_counts) {
        for (uint32_t nc : src_counts) {
            const size_t L = 611u;  // crosses 512B slab + odd tail
            const size_t sb = 17u;
            const size_t se = 593u;
            std::vector<uint8_t> src_buf(static_cast<size_t>(nc) * L);
            std::vector<uint8_t> dst_init(static_cast<size_t>(nr) * L);
            fill_random(src_buf, rng);
            fill_random(dst_init, rng);
            std::vector<uint8_t> mat(static_cast<size_t>(nr) * nc);
            for (uint32_t r = 0u; r < nr; ++r) {
                for (uint32_t c = 0u; c < nc; ++c) {
                    mat[static_cast<size_t>(r) * nc + c] =
                        gf8_inv(static_cast<uint8_t>(omega8(static_cast<uint8_t>(r)) ^
                                                     omega8(static_cast<uint8_t>(128u + c))));
                }
            }
            std::vector<const uint8_t*> sp(nc);
            for (uint32_t c = 0u; c < nc; ++c) sp[c] = src_buf.data() + static_cast<size_t>(c) * L;

            for (int acc_i = 0; acc_i < 2; ++acc_i) {
                const bool acc = (acc_i != 0);
                std::vector<uint8_t> ref_dst = dst_init;
                std::vector<uint8_t*> rdp(nr);
                for (uint32_t r = 0u; r < nr; ++r) rdp[r] = ref_dst.data() + static_cast<size_t>(r) * L;
                ref_kt->matmul_gf8(rdp.data(), nr, sp.data(), nc, mat.data(), sb, se, acc);

                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> dst = dst_init;
                    std::vector<uint8_t*> dp(nr);
                    for (uint32_t r = 0u; r < nr; ++r) dp[r] = dst.data() + static_cast<size_t>(r) * L;
                    kt->matmul_gf8(dp.data(), nr, sp.data(), nc, mat.data(), sb, se, acc);
                    CHECK(dst == ref_dst);
                }
            }
        }
    }

    // GF(2^16) & GF(2^32) matmul (both split-plane and single-strided PlaneRows)
    const uint32_t dst2[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 9u};
    const uint32_t src2[] = {0u, 1u, 2u, 7u, 32u, 35u};
    for (uint32_t nr : dst2) {
        for (uint32_t nc : src2) {
            const size_t L = 581u;
            const size_t sb = 13u;
            const size_t se = 569u;

            // GF16 (strided quarter-plane layout: each row has 2*L bytes)
            {
                std::vector<uint8_t> src_buf(static_cast<size_t>(nc) * 2u * L);
                std::vector<uint8_t> dst_init(static_cast<size_t>(nr) * 2u * L);
                fill_random(src_buf, rng);
                fill_random(dst_init, rng);
                std::vector<uint16_t> mat(static_cast<size_t>(nr) * nc);
                for (uint32_t r = 0u; r < nr; ++r) {
                    for (uint32_t c = 0u; c < nc; ++c) {
                        mat[static_cast<size_t>(r) * nc + c] =
                            gf16_inv(static_cast<uint16_t>(omega16(static_cast<uint16_t>(r)) ^
                                                           omega16(static_cast<uint16_t>(4096u + c))));
                    }
                }
                std::vector<const uint8_t*> sp0(nc), sp1(nc);
                for (uint32_t c = 0u; c < nc; ++c) {
                    sp0[c] = src_buf.data() + static_cast<size_t>(c) * 2u * L;
                    sp1[c] = sp0[c] + L;
                }
                for (int mode = 0; mode < 2; ++mode) {
                    for (int acc_i = 0; acc_i < 2; ++acc_i) {
                        const bool acc = (acc_i != 0);
                        const ConstPlaneRows s_pr =
                            (mode == 0) ? make_const_plane_rows_strided(sp0.data(), L)
                                        : make_const_plane_rows2(sp0.data(), sp1.data());
                        std::vector<uint8_t> ref_dst = dst_init;
                        std::vector<uint8_t*> rdp0(nr), rdp1(nr);
                        for (uint32_t r = 0u; r < nr; ++r) {
                            rdp0[r] = ref_dst.data() + static_cast<size_t>(r) * 2u * L;
                            rdp1[r] = rdp0[r] + L;
                        }
                        const PlaneRows r_pr = (mode == 0) ? make_plane_rows_strided(rdp0.data(), L)
                                                           : make_plane_rows2(rdp0.data(), rdp1.data());
                        ref_kt->matmul_gf16(r_pr, nr, s_pr, nc, mat.data(), sb, se, acc);

                        for (const KernelTable* kt : kernels) {
                            std::vector<uint8_t> dst = dst_init;
                            std::vector<uint8_t*> dp0(nr), dp1(nr);
                            for (uint32_t r = 0u; r < nr; ++r) {
                                dp0[r] = dst.data() + static_cast<size_t>(r) * 2u * L;
                                dp1[r] = dp0[r] + L;
                            }
                            const PlaneRows d_pr = (mode == 0) ? make_plane_rows_strided(dp0.data(), L)
                                                               : make_plane_rows2(dp0.data(), dp1.data());
                            kt->matmul_gf16(d_pr, nr, s_pr, nc, mat.data(), sb, se, acc);
                            CHECK(dst == ref_dst);
                        }
                    }
                }
            }

            // GF32 (4 planes)
            {
                std::vector<uint8_t> src_buf(static_cast<size_t>(nc) * 4u * L);
                std::vector<uint8_t> dst_init(static_cast<size_t>(nr) * 4u * L);
                fill_random(src_buf, rng);
                fill_random(dst_init, rng);
                std::vector<uint32_t> mat(static_cast<size_t>(nr) * nc);
                for (uint32_t r = 0u; r < nr; ++r) {
                    for (uint32_t c = 0u; c < nc; ++c) {
                        mat[static_cast<size_t>(r) * nc + c] =
                            gf32_inv(omega32(r) ^ omega32(0x10000u + c) ^ 0x5A000000u);
                    }
                }
                std::vector<const uint8_t*> sp[4];
                for (int q = 0; q < 4; ++q) sp[q].resize(nc);
                for (uint32_t c = 0u; c < nc; ++c) {
                    for (int q = 0; q < 4; ++q) {
                        sp[q][c] = src_buf.data() + (static_cast<size_t>(c) * 4u + static_cast<size_t>(q)) * L;
                    }
                }
                for (int mode = 0; mode < 2; ++mode) {
                    const ConstPlaneRows s_pr =
                        (mode == 0)
                            ? make_const_plane_rows_strided(sp[0].data(), L)
                            : make_const_plane_rows4(sp[0].data(), sp[1].data(), sp[2].data(), sp[3].data());
                    for (int acc_i = 0; acc_i < 2; ++acc_i) {
                        const bool acc = (acc_i != 0);
                        std::vector<uint8_t> ref_dst = dst_init;
                        std::vector<uint8_t*> rdp[4];
                        for (int q = 0; q < 4; ++q) rdp[q].resize(nr);
                        for (uint32_t r = 0u; r < nr; ++r) {
                            for (int q = 0; q < 4; ++q) {
                                rdp[q][r] = ref_dst.data() +
                                            (static_cast<size_t>(r) * 4u + static_cast<size_t>(q)) * L;
                            }
                        }
                        const PlaneRows r_pr =
                            (mode == 0)
                                ? make_plane_rows_strided(rdp[0].data(), L)
                                : make_plane_rows4(rdp[0].data(), rdp[1].data(), rdp[2].data(), rdp[3].data());
                        ref_kt->matmul_gf32(r_pr, nr, s_pr, nc, mat.data(), sb, se, acc);

                        for (const KernelTable* kt : kernels) {
                            std::vector<uint8_t> dst = dst_init;
                            std::vector<uint8_t*> dp[4];
                            for (int q = 0; q < 4; ++q) dp[q].resize(nr);
                            for (uint32_t r = 0u; r < nr; ++r) {
                                for (int q = 0; q < 4; ++q) {
                                    dp[q][r] = dst.data() +
                                               (static_cast<size_t>(r) * 4u + static_cast<size_t>(q)) * L;
                                }
                            }
                            const PlaneRows d_pr =
                                (mode == 0)
                                    ? make_plane_rows_strided(dp[0].data(), L)
                                    : make_plane_rows4(dp[0].data(), dp[1].data(), dp[2].data(), dp[3].data());
                            kt->matmul_gf32(d_pr, nr, s_pr, nc, mat.data(), sb, se, acc);
                            CHECK(dst == ref_dst);
                        }
                    }
                }
            }
        }
    }
    // GF(2^16) multi-tile parity (num_dst = 16, 17, 35 across 2+ consecutive 8-row tiles,
    // num_src = 33, both accumulate modes, odd byte slice [19, 2132) crossing 2048 B)
    {
        const uint32_t wide_dst[] = {16u, 17u, 35u};
        const uint32_t nc = 33u;
        const size_t L = 2200u;
        const size_t sb = 19u;
        const size_t se = 2132u;  // 2113 B odd slice strictly crossing 2048 B

        std::vector<uint8_t> src_buf(static_cast<size_t>(nc) * 2u * L);
        fill_random(src_buf, rng);
        std::vector<const uint8_t*> sp0(nc), sp1(nc);
        for (uint32_t c = 0u; c < nc; ++c) {
            sp0[c] = src_buf.data() + static_cast<size_t>(c) * 2u * L;
            sp1[c] = sp0[c] + L;
        }
        for (uint32_t nr : wide_dst) {
            std::vector<uint8_t> dst_init(static_cast<size_t>(nr) * 2u * L);
            fill_random(dst_init, rng);
            std::vector<uint16_t> mat(static_cast<size_t>(nr) * nc);
            for (uint32_t r = 0u; r < nr; ++r) {
                for (uint32_t c = 0u; c < nc; ++c) {
                    mat[static_cast<size_t>(r) * nc + c] = gf16_inv(static_cast<uint16_t>(
                        omega16(static_cast<uint16_t>(r)) ^ omega16(static_cast<uint16_t>(8192u + c))));
                }
            }
            for (int mode = 0; mode < 2; ++mode) {
                const ConstPlaneRows s_pr =
                    (mode == 0) ? make_const_plane_rows_strided(sp0.data(), L)
                                : make_const_plane_rows2(sp0.data(), sp1.data());
                for (int acc_i = 0; acc_i < 2; ++acc_i) {
                    const bool acc = (acc_i != 0);
                    std::vector<uint8_t> ref_dst = dst_init;
                    std::vector<uint8_t*> rdp0(nr), rdp1(nr);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        rdp0[r] = ref_dst.data() + static_cast<size_t>(r) * 2u * L;
                        rdp1[r] = rdp0[r] + L;
                    }
                    const PlaneRows r_pr = (mode == 0) ? make_plane_rows_strided(rdp0.data(), L)
                                                       : make_plane_rows2(rdp0.data(), rdp1.data());
                    ref_kt->matmul_gf16(r_pr, nr, s_pr, nc, mat.data(), sb, se, acc);

                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> dst = dst_init;
                        std::vector<uint8_t*> dp0(nr), dp1(nr);
                        for (uint32_t r = 0u; r < nr; ++r) {
                            dp0[r] = dst.data() + static_cast<size_t>(r) * 2u * L;
                            dp1[r] = dp0[r] + L;
                        }
                        const PlaneRows d_pr = (mode == 0) ? make_plane_rows_strided(dp0.data(), L)
                                                           : make_plane_rows2(dp0.data(), dp1.data());
                        kt->matmul_gf16(d_pr, nr, s_pr, nc, mat.data(), sb, se, acc);
                        CHECK(dst == ref_dst);
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_matmul (GF8/GF16/GF32 Cauchy, split & strided PlaneRows, sub-slab)\n");
}

// ============================================================================
// Test 5: Full FFT & IFFT (Brute-Force Poly Eval + Invertibility + ISA Parity)
// ============================================================================

void test_full_fft_ifft(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x123456789ABCDEF0ull);
    const KernelTable* ref_kt = kernels[0];

    // --- Tier 1: GF(2^8), log_n = 0..8 ---
    {
        const uint8_t shifts[] = {0x00u, 0x01u, 0x5Au, 0xBCu, 0xFFu};
        for (uint32_t log_n = 0u; log_n <= 8u; ++log_n) {
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = (log_n <= 5u) ? 73u : 301u;
            std::vector<uint8_t> orig(static_cast<size_t>(n) * L);
            fill_random(orig, rng);

            for (uint8_t sh : shifts) {
                std::vector<uint8_t> ref_fwd = orig;
                ref_kt->fft_gf8(ref_fwd.data(), L, log_n, sh, 0u, L);

                // Verify against brute-force novel-basis polynomial evaluation on byte column 0 & last
                if (log_n <= 6u) {
                    for (size_t col : {size_t{0u}, L - 1u}) {
                        std::vector<uint8_t> coeffs(n);
                        for (uint32_t r = 0u; r < n; ++r) coeffs[r] = orig[static_cast<size_t>(r) * L + col];
                        for (uint32_t i = 0u; i < n; ++i) {
                            const uint8_t x = static_cast<uint8_t>(sh ^ omega8(static_cast<uint8_t>(i)));
                            const uint8_t expected = eval_novel_bruteforce_gf8(coeffs.data(), n, x);
                            CHECK(ref_fwd[static_cast<size_t>(i) * L + col] == expected);
                        }
                    }
                }

                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> buf = orig;
                    kt->fft_gf8(buf.data(), L, log_n, sh, 0u, L);
                    CHECK(buf == ref_fwd);
                    kt->ifft_gf8(buf.data(), L, log_n, sh, 0u, L);
                    CHECK(buf == orig);

                    // Slab-slicing invariance (3 disjoint slices!)
                    std::vector<uint8_t> sliced = orig;
                    const size_t s1 = L / 3u;
                    const size_t s2 = (2u * L) / 3u;
                    kt->fft_gf8(sliced.data(), L, log_n, sh, 0u, s1);
                    kt->fft_gf8(sliced.data(), L, log_n, sh, s1, s2);
                    kt->fft_gf8(sliced.data(), L, log_n, sh, s2, L);
                    CHECK(sliced == ref_fwd);
                }
            }
        }
    }

    // --- Tier 2: PhiLCH16, log_n = 0..14 (plane-major & row-major quarter-plane!) ---
    {
        const uint16_t shifts[] = {0x0000u, 0x005Au, 0x2000u, 0x5A3Cu, 0xFFFFu};
        for (uint32_t log_n = 0u; log_n <= 14u; ++log_n) {
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = (log_n <= 8u) ? 97u : ((log_n <= 11u) ? 67u : 37u);
            const bool row_major = (log_n & 1u) != 0u;
            const size_t stride = row_major ? (2u * L) : L;
            std::vector<uint8_t> orig(static_cast<size_t>(n) * 2u * L);
            fill_random(orig, rng);

            auto make_slab = [&](std::vector<uint8_t>& v) -> PlaneSlab {
                if (row_major) {
                    return make_slab2(v.data(), v.data() + L, stride);
                }
                return make_slab2(v.data(), v.data() + static_cast<size_t>(n) * L, stride);
            };

            const size_t num_sh = (log_n <= 10u) ? 5u : 2u;
            for (size_t si = 0u; si < num_sh; ++si) {
                const uint16_t sh = shifts[si];
                std::vector<uint8_t> ref_fwd = orig;
                ref_kt->fft_gf16(make_slab(ref_fwd), log_n, sh, 0u, L);

                // Brute-force novel-basis evaluation check on small sizes
                if (log_n <= 6u) {
                    const PlaneSlab s_orig = make_slab(orig);
                    const PlaneSlab s_fwd = make_slab(ref_fwd);
                    for (size_t col : {size_t{0u}, L - 1u}) {
                        std::vector<uint16_t> coeffs(n);
                        for (uint32_t r = 0u; r < n; ++r) {
                            coeffs[r] = gf16_pack(s_orig.p[0][static_cast<size_t>(r) * stride + col],
                                                  s_orig.p[1][static_cast<size_t>(r) * stride + col]);
                        }
                        for (uint32_t i = 0u; i < n; ++i) {
                            const uint16_t x = static_cast<uint16_t>(sh ^ omega16(static_cast<uint16_t>(i)));
                            const uint16_t expected = eval_novel_bruteforce_gf16(coeffs.data(), n, x);
                            const uint16_t got = gf16_pack(s_fwd.p[0][static_cast<size_t>(i) * stride + col],
                                                           s_fwd.p[1][static_cast<size_t>(i) * stride + col]);
                            CHECK(got == expected);
                        }
                    }
                }

                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> buf = orig;
                    kt->fft_gf16(make_slab(buf), log_n, sh, 0u, L);
                    CHECK(buf == ref_fwd);
                    kt->ifft_gf16(make_slab(buf), log_n, sh, 0u, L);
                    CHECK(buf == orig);
                }
            }
        }
    }

    // --- Tier 3: PhiLCH32, log_n = 0..12 + log_n = 17 double-collapse smoke check ---
    {
        const uint32_t shifts[] = {0x00000000u, 0x0000005Au, 0x0000A53Cu, 0x005C2011u, 0x9B4217E3u};
        for (uint32_t log_n = 0u; log_n <= 12u; ++log_n) {
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = (log_n <= 8u) ? 71u : 37u;
            const bool row_major = (log_n & 1u) != 0u;
            const size_t stride = row_major ? (4u * L) : L;
            std::vector<uint8_t> orig(static_cast<size_t>(n) * 4u * L);
            fill_random(orig, rng);

            auto make_slab = [&](std::vector<uint8_t>& v) -> PlaneSlab {
                if (row_major) {
                    return make_slab4(v.data(), v.data() + L, v.data() + 2u * L, v.data() + 3u * L,
                                      stride);
                }
                const size_t plane = static_cast<size_t>(n) * L;
                return make_slab4(v.data(), v.data() + plane, v.data() + 2u * plane,
                                  v.data() + 3u * plane, stride);
            };

            const size_t num_sh = (log_n <= 9u) ? 5u : 2u;
            for (size_t si = 0u; si < num_sh; ++si) {
                const uint32_t sh = shifts[si];
                std::vector<uint8_t> ref_fwd = orig;
                ref_kt->fft_gf32(make_slab(ref_fwd), log_n, sh, 0u, L);

                if (log_n <= 5u) {
                    const PlaneSlab s_orig = make_slab(orig);
                    const PlaneSlab s_fwd = make_slab(ref_fwd);
                    for (size_t col : {size_t{0u}, L - 1u}) {
                        std::vector<uint32_t> coeffs(n);
                        for (uint32_t r = 0u; r < n; ++r) {
                            const size_t off = static_cast<size_t>(r) * stride + col;
                            coeffs[r] = gf32_pack4(s_orig.p[0][off], s_orig.p[1][off],
                                                   s_orig.p[2][off], s_orig.p[3][off]);
                        }
                        for (uint32_t i = 0u; i < n; ++i) {
                            const uint32_t x = sh ^ omega32(i);
                            const uint32_t expected = eval_novel_bruteforce_gf32(coeffs.data(), n, x);
                            const size_t off = static_cast<size_t>(i) * stride + col;
                            const uint32_t got = gf32_pack4(s_fwd.p[0][off], s_fwd.p[1][off],
                                                            s_fwd.p[2][off], s_fwd.p[3][off]);
                            CHECK(got == expected);
                        }
                    }
                }

                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> buf = orig;
                    kt->fft_gf32(make_slab(buf), log_n, sh, 0u, L);
                    CHECK(buf == ref_fwd);
                    kt->ifft_gf32(make_slab(buf), log_n, sh, 0u, L);
                    CHECK(buf == orig);
                }
            }
        }

        // Direct scalar parity at log_n = 13, 14 (crossing split_l3 = 12) for GF32 fft, ifft,
        // and full-OOP fft_subcoset (sub_log_n == log_n) with nonzero byte_begin, distinct
        // strides, guard bytes, and full-vector + odd tail interval [13, 148) (135 B).
        for (uint32_t log_n : {13u, 14u}) {
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t sb = 13u;
            const size_t len = 135u;  // > 128 B: 2 full 64B ZMMs / 4 full 32B YMMs + 7 tail bytes
            const size_t se = sb + len;
            const size_t src_stride = 173u;
            const size_t dst_stride = 197u;
            const uint8_t guard_byte = 0xA5u;
            const uint32_t sh = (log_n == 13u) ? 0x0013A75Cu : 0x7E219B4Du;
            const size_t sp = static_cast<size_t>(n) * src_stride;
            const size_t dp = static_cast<size_t>(n) * dst_stride;

            std::vector<uint8_t> orig(4u * sp, guard_byte);
            for (size_t q = 0u; q < 4u; ++q) {
                for (uint32_t r = 0u; r < n; ++r) {
                    for (size_t b = sb; b < se; ++b) {
                        orig[q * sp + static_cast<size_t>(r) * src_stride + b] = rng.next8();
                    }
                }
            }
            const std::vector<uint8_t> orig_copy = orig;
            auto mk_src = [&](std::vector<uint8_t>& v) -> PlaneSlab {
                return make_slab4(v.data(), v.data() + sp, v.data() + 2u * sp, v.data() + 3u * sp,
                                  src_stride);
            };
            auto mk_dst = [&](std::vector<uint8_t>& v) -> PlaneSlab {
                return make_slab4(v.data(), v.data() + dp, v.data() + 2u * dp, v.data() + 3u * dp,
                                  dst_stride);
            };

            std::vector<uint8_t> ref_fwd = orig;
            ref_kt->fft_gf32(mk_src(ref_fwd), log_n, sh, sb, se);

            std::vector<uint8_t> ref_oop(4u * dp, guard_byte);
            for (size_t q = 0u; q < 4u; ++q) {
                for (uint32_t r = 0u; r < n; ++r) {
                    std::memcpy(ref_oop.data() + q * dp + static_cast<size_t>(r) * dst_stride + sb,
                                ref_fwd.data() + q * sp + static_cast<size_t>(r) * src_stride + sb,
                                len);
                }
            }

            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> buf = orig;
                kt->fft_gf32(mk_src(buf), log_n, sh, sb, se);
                CHECK(buf == ref_fwd);
                kt->ifft_gf32(mk_src(buf), log_n, sh, sb, se);
                CHECK(buf == orig);

                std::vector<uint8_t> oop(4u * dp, guard_byte);
                kt->fft_subcoset_gf32(mk_dst(oop), as_const_slab(mk_src(orig)), log_n, log_n, 0u,
                                      sh, sb, se);
                CHECK(orig == orig_copy);
                CHECK(oop == ref_oop);
            }
        }

        // Double subfield collapse test across all 3 tiers simultaneously: log_n = 17!
        // Stage 16 = Tier8, stages 15..8 = Tier16, stages 7..0 = Tier32!
        {
            const uint32_t log_n = 17u;
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = 32u;
            std::vector<uint8_t> orig(static_cast<size_t>(n) * 4u * L);
            fill_random(orig, rng);
            auto make_slab = [&](std::vector<uint8_t>& v) -> PlaneSlab {
                const size_t plane = static_cast<size_t>(n) * L;
                return make_slab4(v.data(), v.data() + plane, v.data() + 2u * plane,
                                  v.data() + 3u * plane, L);
            };
            const uint32_t sh = 0x0013A75Cu;
            std::vector<uint8_t> ref_fwd = orig;
            ref_kt->fft_gf32(make_slab(ref_fwd), log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> buf = orig;
                kt->fft_gf32(make_slab(buf), log_n, sh, 0u, L);
                CHECK(buf == ref_fwd);
                kt->ifft_gf32(make_slab(buf), log_n, sh, 0u, L);
                CHECK(buf == orig);
            }
        }
    }

    std::printf("[PASS] test_full_fft_ifft (GF8 0..8, PhiLCH16 0..14, PhiLCH32 0..12 & 17, brute-force oracle)\n");
}

// ============================================================================
// Test 6: Input-Pruned IFFT (Prefix + Sparse Mask with Poisoned Inactive Rows)
// ============================================================================

void test_ifft_pruned(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0xFEEDFACECAFE1234ull);
    const KernelTable* ref_kt = kernels[0];

    // GF8
    {
        const uint32_t log_n = 7u;
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 69u;
        const uint8_t sh = 0x3Du;
        const uint32_t vcs[] = {0u, 1u, 3u, 7u, 63u, 64u, 65u, 127u, 128u};
        for (uint32_t vc : vcs) {
            std::vector<uint8_t> padded(static_cast<size_t>(n) * L, 0u);
            std::vector<uint8_t> poisoned(static_cast<size_t>(n) * L);
            fill_random(poisoned, rng);
            for (uint32_t r = 0u; r < vc; ++r) {
                std::memcpy(padded.data() + static_cast<size_t>(r) * L,
                            poisoned.data() + static_cast<size_t>(r) * L, L);
            }
            ref_kt->ifft_gf8(padded.data(), L, log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> work = poisoned;
                kt->ifft_pruned_gf8(work.data(), L, log_n, sh, vc, nullptr, 0u, L);
                CHECK(work == padded);
            }
        }
        // Sparse mask
        for (int trial = 0; trial < 4; ++trial) {
            std::vector<uint8_t> mask(n, 0u);
            if (trial == 1) mask[0] = 1u;
            else if (trial == 2) { mask[13] = 1u; mask[99] = 1u; }
            else if (trial == 3) { for (uint32_t r = 0u; r < n; ++r) mask[r] = (rng.next8() & 3u) == 0u ? 1u : 0u; }
            std::vector<uint8_t> poisoned(static_cast<size_t>(n) * L);
            fill_random(poisoned, rng);
            std::vector<uint8_t> padded(static_cast<size_t>(n) * L, 0u);
            for (uint32_t r = 0u; r < n; ++r) {
                if (mask[r]) {
                    std::memcpy(padded.data() + static_cast<size_t>(r) * L,
                                poisoned.data() + static_cast<size_t>(r) * L, L);
                }
            }
            ref_kt->ifft_gf8(padded.data(), L, log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> work = poisoned;
                kt->ifft_pruned_gf8(work.data(), L, log_n, sh, n, mask.data(), 0u, L);
                CHECK(work == padded);
            }
        }
    }

    // GF16
    {
        const uint32_t log_n = 10u;
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 67u;
        const uint16_t sh = 0x6A41u;
        const uint32_t vcs[] = {0u, 1u, 17u, 511u, 512u, 513u, 1023u, 1024u};
        auto mk = [&](std::vector<uint8_t>& v) {
            return make_slab2(v.data(), v.data() + static_cast<size_t>(n) * L, L);
        };
        for (uint32_t vc : vcs) {
            std::vector<uint8_t> poisoned(static_cast<size_t>(n) * 2u * L);
            fill_random(poisoned, rng);
            std::vector<uint8_t> padded(static_cast<size_t>(n) * 2u * L, 0u);
            for (uint32_t r = 0u; r < vc; ++r) {
                std::memcpy(padded.data() + static_cast<size_t>(r) * L,
                            poisoned.data() + static_cast<size_t>(r) * L, L);
                std::memcpy(padded.data() + (static_cast<size_t>(n) + r) * L,
                            poisoned.data() + (static_cast<size_t>(n) + r) * L, L);
            }
            ref_kt->ifft_gf16(mk(padded), log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> work = poisoned;
                kt->ifft_pruned_gf16(mk(work), log_n, sh, vc, nullptr, 0u, L);
                CHECK(work == padded);
            }
        }
    }

    // GF32
    {
        const uint32_t log_n = 9u;
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 51u;
        const uint32_t sh = 0x73219B4Du;
        const uint32_t vcs[] = {0u, 1u, 19u, 255u, 256u, 257u, 511u, 512u};
        auto mk = [&](std::vector<uint8_t>& v) {
            const size_t plane = static_cast<size_t>(n) * L;
            return make_slab4(v.data(), v.data() + plane, v.data() + 2u * plane,
                              v.data() + 3u * plane, L);
        };
        for (uint32_t vc : vcs) {
            std::vector<uint8_t> poisoned(static_cast<size_t>(n) * 4u * L);
            fill_random(poisoned, rng);
            std::vector<uint8_t> padded(static_cast<size_t>(n) * 4u * L, 0u);
            const size_t plane = static_cast<size_t>(n) * L;
            for (uint32_t r = 0u; r < vc; ++r) {
                for (size_t q = 0u; q < 4u; ++q) {
                    std::memcpy(padded.data() + q * plane + static_cast<size_t>(r) * L,
                                poisoned.data() + q * plane + static_cast<size_t>(r) * L, L);
                }
            }
            ref_kt->ifft_gf32(mk(padded), log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> work = poisoned;
                kt->ifft_pruned_gf32(mk(work), log_n, sh, vc, nullptr, 0u, L);
                CHECK(work == padded);
            }
        }
    }

    // Exhaustive partial-mask leaf oracle (all 256 8-row masks on GF8; all 16 4-row masks +
    // 8-row partial masks on GF16 & GF32 across Tier8/Tier16/Tier32 shifts incl. byte3 != 0)
    {
        const size_t L = 37u;
        // All 256 8-row masks on GF8
        {
            const uint32_t n = 8u;
            const uint8_t sh = 0x5Au;
            std::vector<uint8_t> poisoned(n * L);
            fill_random(poisoned, rng);
            for (uint32_t bm = 0u; bm < 256u; ++bm) {
                uint8_t mask[8];
                std::vector<uint8_t> padded(n * L, 0u);
                for (uint32_t r = 0u; r < n; ++r) {
                    mask[r] = static_cast<uint8_t>((bm >> r) & 1u);
                    if (mask[r]) std::memcpy(padded.data() + r * L, poisoned.data() + r * L, L);
                }
                ref_kt->ifft_gf8(padded.data(), L, 3u, sh, 0u, L);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work = poisoned;
                    kt->ifft_pruned_gf8(work.data(), L, 3u, sh, n, mask, 0u, L);
                    CHECK(work == padded);
                }
            }
        }
        // All 16 4-row masks on GF16 (Tier8 shift + Tier16 shift) and GF32 (Tier8/16/32 shifts)
        for (uint16_t sh16 : {uint16_t{0x0047u}, uint16_t{0xB219u}}) {
            const uint32_t n = 4u;
            const size_t pl = n * L;
            std::vector<uint8_t> poisoned(2u * pl);
            fill_random(poisoned, rng);
            auto mk2 = [&](std::vector<uint8_t>& v) { return make_slab2(v.data(), v.data() + pl, L); };
            for (uint32_t bm = 0u; bm < 16u; ++bm) {
                uint8_t mask[4];
                std::vector<uint8_t> padded(2u * pl, 0u);
                for (uint32_t r = 0u; r < n; ++r) {
                    mask[r] = static_cast<uint8_t>((bm >> r) & 1u);
                    if (mask[r]) {
                        std::memcpy(padded.data() + r * L, poisoned.data() + r * L, L);
                        std::memcpy(padded.data() + pl + r * L, poisoned.data() + pl + r * L, L);
                    }
                }
                ref_kt->ifft_gf16(mk2(padded), 2u, sh16, 0u, L);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work = poisoned;
                    kt->ifft_pruned_gf16(mk2(work), 2u, sh16, n, mask, 0u, L);
                    CHECK(work == padded);
                }
            }
        }
        for (uint32_t sh32 : {uint32_t{0x0000003Bu}, uint32_t{0x00009142u}, uint32_t{0xF3814219u}}) {
            const uint32_t n = 8u;
            const size_t pl = n * L;
            std::vector<uint8_t> poisoned(4u * pl);
            fill_random(poisoned, rng);
            auto mk4 = [&](std::vector<uint8_t>& v) {
                return make_slab4(v.data(), v.data() + pl, v.data() + 2u * pl, v.data() + 3u * pl, L);
            };
            const uint32_t bms[] = {0x00u, 0x01u, 0x0Au, 0x0Fu, 0x55u, 0x81u, 0xAAu, 0xF0u, 0xFEu, 0xFFu};
            for (uint32_t bm : bms) {
                uint8_t mask[8];
                std::vector<uint8_t> padded(4u * pl, 0u);
                for (uint32_t r = 0u; r < n; ++r) {
                    mask[r] = static_cast<uint8_t>((bm >> r) & 1u);
                    if (mask[r]) {
                        for (size_t q = 0u; q < 4u; ++q) {
                            std::memcpy(padded.data() + q * pl + r * L,
                                        poisoned.data() + q * pl + r * L, L);
                        }
                    }
                }
                ref_kt->ifft_gf32(mk4(padded), 3u, sh32, 0u, L);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work = poisoned;
                    kt->ifft_pruned_gf32(mk4(work), 3u, sh32, n, mask, 0u, L);
                    CHECK(work == padded);
                }
            }
        }
    }

    // Burst-empty-half masks (lo_act > 0 && hi_act == 0, lo_act == 0 && hi_act > 0), non-binary
    // mask bytes (0x02/0x7F/0xFF), and log_n=16 (cq=15 recursion + K=50,000 prefix) with poisoned
    // inactive rows.
    {
        // GF16 log_n=10 burst-half & non-binary mask bytes
        const uint32_t log_n = 10u;
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 37u;
        const size_t pl = static_cast<size_t>(n) * L;
        const uint16_t sh = 0x9C35u;
        auto mk2 = [&](std::vector<uint8_t>& v) { return make_slab2(v.data(), v.data() + pl, L); };
        for (int pat = 0; pat < 3; ++pat) {
            std::vector<uint8_t> mask(n, 0u);
            for (uint32_t r = 0u; r < n; ++r) {
                const uint8_t nz = static_cast<uint8_t>(1u + (r % 255u));
                if (pat == 0 && r < n / 2u && (r % 3u) != 0u) mask[r] = nz;           // hi empty, lo ~67%
                else if (pat == 1 && r >= n / 2u && (r % 3u) != 0u) mask[r] = nz;     // lo empty, hi ~67%
                else if (pat == 2 && (r < 300u || r == 900u)) mask[r] = nz;           // dense across both
            }
            std::vector<uint8_t> poisoned(2u * pl);
            fill_random(poisoned, rng);
            std::vector<uint8_t> padded(2u * pl, 0u);
            for (uint32_t r = 0u; r < n; ++r) {
                if (mask[r]) {
                    std::memcpy(padded.data() + r * L, poisoned.data() + r * L, L);
                    std::memcpy(padded.data() + pl + r * L, poisoned.data() + pl + r * L, L);
                }
            }
            ref_kt->ifft_gf16(mk2(padded), log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> work = poisoned;
                kt->ifft_pruned_gf16(mk2(work), log_n, sh, n, mask.data(), 0u, L);
                CHECK(work == padded);
            }
        }
        // GF16 log_n=16: (a) K=50,000 prefix-shortened (active_mask == nullptr),
        // (b) cq=15 recursive dense handoff (12,909 in lo + 500 in hi = 13,409 < 16,384 so root
        // splits and lo child cq=15 hits dense!), (c) K=50,000 shortened prefix WITH explicit
        // exact-sized mask[50000].
        {
            const uint32_t ln16 = 16u;
            const uint32_t n16 = uint32_t{1u} << ln16;
            const size_t L16 = 33u;
            const size_t pl16 = static_cast<size_t>(n16) * L16;
            const uint16_t sh16 = 0x51A7u;
            auto mk16 = [&](std::vector<uint8_t>& v) {
                return make_slab2(v.data(), v.data() + pl16, L16);
            };
            std::vector<uint8_t> poisoned(2u * pl16);
            fill_random(poisoned, rng);

            // (a) K = 50,000 prefix (active_mask == nullptr)
            {
                const uint32_t vc = 50000u;
                std::vector<uint8_t> padded(2u * pl16, 0u);
                std::memcpy(padded.data(), poisoned.data(), static_cast<size_t>(vc) * L16);
                std::memcpy(padded.data() + pl16, poisoned.data() + pl16,
                            static_cast<size_t>(vc) * L16);
                ref_kt->ifft_gf16(mk16(padded), ln16, sh16, 0u, L16);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work = poisoned;
                    kt->ifft_pruned_gf16(mk16(work), ln16, sh16, vc, nullptr, 0u, L16);
                    CHECK(work == padded);
                }
            }
            // (b) cq=15 recursive handoff with poisoned inactive rows (tests lifted cq<=14 cap)
            {
                std::vector<uint8_t> mask(n16, 0u);
                std::vector<uint8_t> padded(2u * pl16, 0u);
                for (uint32_t r = 0u; r < 32768u; ++r) {
                    if ((r % 3u) == 0u || (r % 11u) == 0u) {
                        mask[r] = static_cast<uint8_t>(1u + (r & 0x7Fu));
                    }
                }
                for (uint32_t r = 32768u; r < 32768u + 500u; ++r) {
                    mask[r] = 0xA5u;
                }
                for (uint32_t r = 0u; r < n16; ++r) {
                    if (mask[r]) {
                        std::memcpy(padded.data() + static_cast<size_t>(r) * L16,
                                    poisoned.data() + static_cast<size_t>(r) * L16, L16);
                        std::memcpy(padded.data() + pl16 + static_cast<size_t>(r) * L16,
                                    poisoned.data() + pl16 + static_cast<size_t>(r) * L16, L16);
                    }
                }
                ref_kt->ifft_gf16(mk16(padded), ln16, sh16, 0u, L16);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work = poisoned;
                    kt->ifft_pruned_gf16(mk16(work), ln16, sh16, n16, mask.data(), 0u, L16);
                    CHECK(work == padded);
                }
            }
            // (c) K = 50,000 shortened prefix WITH explicit exact-sized mask (50% density)
            {
                const uint32_t vc = 50000u;
                std::vector<uint8_t> mask(vc, 0u);
                std::vector<uint8_t> padded(2u * pl16, 0u);
                for (uint32_t r = 0u; r < vc; ++r) {
                    if ((r & 1u) == 0u) {
                        mask[r] = static_cast<uint8_t>(1u + (r % 255u));
                        std::memcpy(padded.data() + static_cast<size_t>(r) * L16,
                                    poisoned.data() + static_cast<size_t>(r) * L16, L16);
                        std::memcpy(padded.data() + pl16 + static_cast<size_t>(r) * L16,
                                    poisoned.data() + pl16 + static_cast<size_t>(r) * L16, L16);
                    }
                }
                ref_kt->ifft_gf16(mk16(padded), ln16, sh16, 0u, L16);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work = poisoned;
                    kt->ifft_pruned_gf16(mk16(work), ln16, sh16, vc, mask.data(), 0u, L16);
                    CHECK(work == padded);
                }
            }
        }
        // GF16 log_n=14 (16,384 rows): 255-chunk counter lane-wrap & exact valid_count-allocated
        // mask regression guards (8,160 / 8,191 / 8,192 / 8,193 + 16,384 all-zero mask).
        {
            const uint32_t ln14 = 14u;
            const uint32_t n14 = uint32_t{1u} << ln14;
            const size_t L14 = 33u;
            const size_t pl14 = static_cast<size_t>(n14) * L14;
            const uint16_t sh14 = 0x3D6Bu;
            auto mk14 = [&](std::vector<uint8_t>& v) {
                return make_slab2(v.data(), v.data() + pl14, L14);
            };
            std::vector<uint8_t> poisoned(2u * pl14);
            fill_random(poisoned, rng);
            for (uint8_t& b : poisoned) {
                if (b == 0u) b = 0x5Au; // guarantee nonzero poisoned input
            }

            // (a) 16,384-byte all-zero mask: catches 255->256 lane wrap where 8,192-byte halves
            // would falsely report "full" and skip zeroing!
            {
                const std::vector<uint8_t> zmask(n14, 0u);
                const std::vector<uint8_t> all_zero(2u * pl14, 0u);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work = poisoned;
                    kt->ifft_pruned_gf16(mk14(work), ln14, sh14, n14, zmask.data(), 0u, L14);
                    CHECK(work == all_zero);
                }
            }
            // (b) Exact valid_count-allocated masks at 8,160 / 8,191 / 8,192 / 8,193 with final 0xFF
            for (uint32_t vc : {8160u, 8191u, 8192u, 8193u}) {
                std::vector<uint8_t> mask(vc, 0u);
                mask[vc - 1u] = 0xFFu;
                std::vector<uint8_t> padded(2u * pl14, 0u);
                std::memcpy(padded.data() + static_cast<size_t>(vc - 1u) * L14,
                            poisoned.data() + static_cast<size_t>(vc - 1u) * L14, L14);
                std::memcpy(padded.data() + pl14 + static_cast<size_t>(vc - 1u) * L14,
                            poisoned.data() + pl14 + static_cast<size_t>(vc - 1u) * L14, L14);
                ref_kt->ifft_gf16(mk14(padded), ln14, sh14, 0u, L14);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work = poisoned;
                    kt->ifft_pruned_gf16(mk14(work), ln14, sh14, vc, mask.data(), 0u, L14);
                    CHECK(work == padded);
                }
            }
            // (c) Multi-slab log_n=2,3 hoisted root leaves (L=4097 > 4096) & dense-root zero-once vs
            // per-slab paths (log_n=10, L=1200 per-slab; log_n=14, L=513 zero-once)
            {
                const size_t L4k = 4097u;
                const uint8_t m8[8] = {1u, 0u, 2u, 0u, 0u, 0xFFu, 1u, 0u};
                const uint8_t m4[4] = {0u, 1u, 0u, 0x7Fu};
                // GF8 log_n=3,2
                for (uint32_t ln : {2u, 3u}) {
                    const uint32_t nr = uint32_t{1u} << ln;
                    const uint8_t* pm = (ln == 3u) ? m8 : m4;
                    std::vector<uint8_t> pois(nr * L4k);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(nr * L4k, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (pm[r]) std::memcpy(pad.data() + r * L4k, pois.data() + r * L4k, L4k);
                    }
                    ref_kt->ifft_gf8(pad.data(), L4k, ln, 0x4Bu, 0u, L4k);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf8(w.data(), L4k, ln, 0x4Bu, nr, pm, 0u, L4k);
                        CHECK(w == pad);
                    }
                }
                // GF16 log_n=3 (GF8 shift) & log_n=2 (GF8 + GF16 shifts)
                for (uint32_t ln : {2u, 3u}) {
                    const uint32_t nr = uint32_t{1u} << ln;
                    const size_t pl = nr * L4k;
                    const uint8_t* pm = (ln == 3u) ? m8 : m4;
                    const uint16_t sh = (ln == 3u) ? uint16_t{0x004Bu} : uint16_t{0xB219u};
                    std::vector<uint8_t> pois(2u * pl);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(2u * pl, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (pm[r]) {
                            std::memcpy(pad.data() + r * L4k, pois.data() + r * L4k, L4k);
                            std::memcpy(pad.data() + pl + r * L4k, pois.data() + pl + r * L4k, L4k);
                        }
                    }
                    ref_kt->ifft_gf16(make_slab2(pad.data(), pad.data() + pl, L4k), ln, sh, 0u, L4k);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf16(make_slab2(w.data(), w.data() + pl, L4k), ln, sh, nr, pm,
                                             0u, L4k);
                        CHECK(w == pad);
                    }
                }
                // GF32 log_n=3 (GF8 shift) & log_n=2 (GF16 shift)
                for (uint32_t ln : {2u, 3u}) {
                    const uint32_t nr = uint32_t{1u} << ln;
                    const size_t pl = nr * L4k;
                    const uint8_t* pm = (ln == 3u) ? m8 : m4;
                    const uint32_t sh = (ln == 3u) ? uint32_t{0x0000004Bu} : uint32_t{0x00009142u};
                    std::vector<uint8_t> pois(4u * pl);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(4u * pl, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (pm[r]) {
                            for (size_t q = 0u; q < 4u; ++q) {
                                std::memcpy(pad.data() + q * pl + r * L4k,
                                            pois.data() + q * pl + r * L4k, L4k);
                            }
                        }
                    }
                    ref_kt->ifft_gf32(make_slab4(pad.data(), pad.data() + pl, pad.data() + 2u * pl,
                                                 pad.data() + 3u * pl, L4k),
                                      ln, sh, 0u, L4k);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf32(make_slab4(w.data(), w.data() + pl, w.data() + 2u * pl,
                                                        w.data() + 3u * pl, L4k),
                                             ln, sh, nr, pm, 0u, L4k);
                        CHECK(w == pad);
                    }
                }
                // Dense-root per-slab (GF16 log_n=10, L=1200) & zero-once (GF16 log_n=14, L=513)
                {
                    const uint32_t nr = 1024u;
                    const size_t Lps = 1200u;
                    const size_t pl = nr * Lps;
                    std::vector<uint8_t> mask(nr, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) mask[r] = static_cast<uint8_t>((r & 1u) ? 0u : 1u);
                    std::vector<uint8_t> pois(2u * pl);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(2u * pl, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (mask[r]) {
                            std::memcpy(pad.data() + r * Lps, pois.data() + r * Lps, Lps);
                            std::memcpy(pad.data() + pl + r * Lps, pois.data() + pl + r * Lps, Lps);
                        }
                    }
                    ref_kt->ifft_gf16(make_slab2(pad.data(), pad.data() + pl, Lps), 10u, 0x2233u, 0u, Lps);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf16(make_slab2(w.data(), w.data() + pl, Lps), 10u, 0x2233u, nr,
                                             mask.data(), 0u, Lps);
                        CHECK(w == pad);
                    }
                }
                {
                    const uint32_t nr = 16384u;
                    const size_t Lzo = 513u;
                    const size_t pl = nr * Lzo;
                    std::vector<uint8_t> mask(nr, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) mask[r] = static_cast<uint8_t>((r & 1u) ? 0u : 1u);
                    std::vector<uint8_t> pois(2u * pl);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(2u * pl, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (mask[r]) {
                            std::memcpy(pad.data() + r * Lzo, pois.data() + r * Lzo, Lzo);
                            std::memcpy(pad.data() + pl + r * Lzo, pois.data() + pl + r * Lzo, Lzo);
                        }
                    }
                    ref_kt->ifft_gf16(make_slab2(pad.data(), pad.data() + pl, Lzo), 14u, 0x5577u, 0u, Lzo);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf16(make_slab2(w.data(), w.data() + pl, Lzo), 14u, 0x5577u, nr,
                                             mask.data(), 0u, Lzo);
                        CHECK(w == pad);
                    }
                }
            }
        }
    }

    std::printf("[PASS] test_ifft_pruned (GF8/GF16/GF32 prefix + sparse mask, poisoned inactive)\n");
}

// ============================================================================
// Test 7: w^1 Subtree-Skipping Output-Pruned FFT (Sub-Coset & Arbitrary Targets)
// ============================================================================

void test_output_pruned_fft(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0xABCDEF0123456789ull);
    const KernelTable* ref_kt = kernels[0];

    // --- 7a: fft_subcoset (GF8, GF16, GF32; out-of-place & in-place) ---
    // GF8
    {
        const uint32_t log_n = 8u;
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 67u;
        const uint8_t sh = 0x91u;
        std::vector<uint8_t> src(static_cast<size_t>(n) * L);
        fill_random(src, rng);
        const std::vector<uint8_t> src_copy = src;
        std::vector<uint8_t> full = src;
        ref_kt->fft_gf8(full.data(), L, log_n, sh, 0u, L);

        const uint32_t sub_logs[] = {0u, 2u, 4u, 6u, 8u};
        for (uint32_t sub_q : sub_logs) {
            const uint32_t sub_n = uint32_t{1u} << sub_q;
            const uint32_t dst_rows = (sub_q == log_n) ? n : (n >> 1u);
            for (uint32_t off = 0u; off < n; off += std::max(sub_n, n / 4u)) {
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> dst(static_cast<size_t>(dst_rows) * L, 0xCCu);
                    kt->fft_subcoset_gf8(dst.data(), L, src.data(), L, log_n, sub_q, off, sh, 0u, L);
                    CHECK(src == src_copy);
                    CHECK(std::memcmp(dst.data(), full.data() + static_cast<size_t>(off) * L,
                                      static_cast<size_t>(sub_n) * L) == 0);
                    // In-place check
                    std::vector<uint8_t> inp = src;
                    kt->fft_subcoset_gf8(inp.data(), L, inp.data(), L, log_n, sub_q, off, sh, 0u, L);
                    CHECK(std::memcmp(inp.data(), full.data() + static_cast<size_t>(off) * L,
                                      static_cast<size_t>(sub_n) * L) == 0);
                }
            }
        }
    }

    // GF16 (Mode 1 micro-batch B_emit=64 on T=4096 + Mode 2 parity coset B_emit=16)
    {
        const uint32_t log_n = 12u;
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 53u;
        const uint16_t sh = 0xB742u;
        std::vector<uint8_t> src(static_cast<size_t>(n) * 2u * L);
        fill_random(src, rng);
        const std::vector<uint8_t> src_copy = src;
        std::vector<uint8_t> full = src;
        auto mk = [](std::vector<uint8_t>& v, uint32_t rows, size_t len) {
            return make_slab2(v.data(), v.data() + static_cast<size_t>(rows) * len, len);
        };
        auto mkc = [](const std::vector<uint8_t>& v, uint32_t rows, size_t len) {
            return make_const_slab2(v.data(), v.data() + static_cast<size_t>(rows) * len, len);
        };
        ref_kt->fft_gf16(mk(full, n, L), log_n, sh, 0u, L);

        const std::pair<uint32_t, uint32_t> cases[] = {
            {0u, 0u}, {0u, 3721u}, {4u, 0u}, {4u, 1024u + 48u}, {6u, 64u * 37u}, {12u, 0u}
        };
        for (auto [sub_q, off] : cases) {
            const uint32_t sub_n = uint32_t{1u} << sub_q;
            const uint32_t dst_rows = (sub_q == log_n) ? n : (n >> 1u);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> dst(static_cast<size_t>(dst_rows) * 2u * L, 0xAAu);
                kt->fft_subcoset_gf16(mk(dst, dst_rows, L), mkc(src, n, L), log_n, sub_q, off, sh,
                                      0u, L);
                CHECK(src == src_copy);
                for (uint32_t r = 0u; r < sub_n; ++r) {
                    CHECK(std::memcmp(dst.data() + static_cast<size_t>(r) * L,
                                      full.data() + static_cast<size_t>(off + r) * L, L) == 0);
                    CHECK(std::memcmp(dst.data() + (static_cast<size_t>(dst_rows) + r) * L,
                                      full.data() + (static_cast<size_t>(n) + off + r) * L, L) == 0);
                }
            }
        }
    }

    // GF32
    {
        const uint32_t log_n = 10u;
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 41u;
        const uint32_t sh = 0xE51C7A23u;
        std::vector<uint8_t> src(static_cast<size_t>(n) * 4u * L);
        fill_random(src, rng);
        const std::vector<uint8_t> src_copy = src;
        std::vector<uint8_t> full = src;
        auto mk = [](std::vector<uint8_t>& v, uint32_t rows, size_t len) {
            const size_t pl = static_cast<size_t>(rows) * len;
            return make_slab4(v.data(), v.data() + pl, v.data() + 2u * pl, v.data() + 3u * pl, len);
        };
        auto mkc = [](const std::vector<uint8_t>& v, uint32_t rows, size_t len) {
            const size_t pl = static_cast<size_t>(rows) * len;
            return make_const_slab4(v.data(), v.data() + pl, v.data() + 2u * pl,
                                    v.data() + 3u * pl, len);
        };
        ref_kt->fft_gf32(mk(full, n, L), log_n, sh, 0u, L);

        const std::pair<uint32_t, uint32_t> cases[] = {
            {0u, 777u}, {4u, 320u}, {6u, 640u}, {10u, 0u}
        };
        for (auto [sub_q, off] : cases) {
            const uint32_t sub_n = uint32_t{1u} << sub_q;
            const uint32_t dst_rows = (sub_q == log_n) ? n : (n >> 1u);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> dst(static_cast<size_t>(dst_rows) * 4u * L, 0x55u);
                kt->fft_subcoset_gf32(mk(dst, dst_rows, L), mkc(src, n, L), log_n, sub_q, off, sh,
                                      0u, L);
                CHECK(src == src_copy);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const size_t dpl = static_cast<size_t>(dst_rows) * L;
                    const size_t fpl = static_cast<size_t>(n) * L;
                    CHECK(std::memcmp(dst.data() + q * dpl,
                                      full.data() + q * fpl + static_cast<size_t>(off) * L,
                                      static_cast<size_t>(sub_n) * L) == 0);
                }
            }
        }
    }

    // --- 7b: fft_targets (GF8, GF16, GF32) ---
    {
        const uint32_t log_n = 9u;
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 59u;

        // Test patterns: single lo, single hi, all-in-lo, all-in-hi, sparse scattered, dense (>25%)
        std::vector<std::vector<uint32_t>> target_sets;
        target_sets.push_back({0u});
        target_sets.push_back({n - 1u});
        target_sets.push_back({3u, 17u, 128u, 200u});
        target_sets.push_back({256u, 300u, 450u, 511u});
        target_sets.push_back({1u, 19u, 144u, 255u, 256u, 389u, 509u});
        {
            std::vector<uint32_t> dense;
            for (uint32_t i = 0u; i < n; i += 3u) dense.push_back(i);
            target_sets.push_back(dense);
        }

        // GF8 (log_n = 8)
        {
            const uint32_t n8 = 256u;
            const uint8_t sh = 0xC3u;
            std::vector<uint8_t> src(static_cast<size_t>(n8) * L);
            fill_random(src, rng);
            const std::vector<uint8_t> src_copy = src;
            std::vector<uint8_t> full = src;
            ref_kt->fft_gf8(full.data(), L, 8u, sh, 0u, L);
            const std::vector<std::vector<uint32_t>> sets8 = {
                {0u}, {255u}, {5u, 19u, 77u}, {130u, 200u, 254u}, {1u, 64u, 127u, 128u, 250u},
                {0u, 3u, 6u, 9u, 12u, 15u, 18u, 21u, 24u, 27u, 30u, 33u, 36u, 39u, 42u, 45u,
                 48u, 51u, 54u, 57u, 60u, 63u, 66u, 69u, 72u, 75u, 78u, 81u, 84u, 87u, 90u, 93u,
                 96u, 99u, 102u, 105u, 108u, 111u, 114u, 117u, 120u, 123u, 126u, 129u, 132u, 135u,
                 138u, 141u, 144u, 147u, 150u, 153u, 156u, 159u, 162u, 165u, 168u, 171u, 174u, 177u,
                 180u, 183u, 186u, 189u, 192u, 195u, 198u, 201u, 204u, 207u, 210u, 213u}
            };
            for (const auto& tg : sets8) {
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work(static_cast<size_t>(n8) * L, 0xEEu);
                    std::vector<uint8_t> out_buf(tg.size() * L, 0u);
                    std::vector<uint8_t*> out_ptrs(tg.size());
                    for (size_t k = 0u; k < tg.size(); ++k) out_ptrs[k] = out_buf.data() + k * L;
                    kt->fft_targets_gf8(work.data(), L, src.data(), L, 8u, sh, tg.data(),
                                        static_cast<uint32_t>(tg.size()), out_ptrs.data(), 0u, L);
                    CHECK(src == src_copy);
                    for (size_t k = 0u; k < tg.size(); ++k) {
                        CHECK(std::memcmp(out_ptrs[k], full.data() + static_cast<size_t>(tg[k]) * L,
                                          L) == 0);
                    }
                }
            }
        }

        // GF16 (log_n = 9)
        {
            const uint16_t sh = 0x4E8Du;
            std::vector<uint8_t> src(static_cast<size_t>(n) * 2u * L);
            fill_random(src, rng);
            const std::vector<uint8_t> src_copy = src;
            std::vector<uint8_t> full = src;
            auto mk = [&](std::vector<uint8_t>& v) {
                return make_slab2(v.data(), v.data() + static_cast<size_t>(n) * L, L);
            };
            ref_kt->fft_gf16(mk(full), log_n, sh, 0u, L);
            for (const auto& tg : target_sets) {
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work(static_cast<size_t>(n) * 2u * L, 0xDDu);
                    std::vector<uint8_t> out_buf(tg.size() * 2u * L, 0u);
                    std::vector<uint8_t*> op0(tg.size());
                    for (size_t k = 0u; k < tg.size(); ++k) op0[k] = out_buf.data() + k * 2u * L;
                    kt->fft_targets_gf16(mk(work), as_const_slab(mk(src)), log_n, sh, tg.data(),
                                         static_cast<uint32_t>(tg.size()),
                                         make_plane_rows_strided(op0.data(), L), 0u, L);
                    CHECK(src == src_copy);
                    for (size_t k = 0u; k < tg.size(); ++k) {
                        CHECK(std::memcmp(op0[k], full.data() + static_cast<size_t>(tg[k]) * L, L) ==
                              0);
                        CHECK(std::memcmp(op0[k] + L,
                                          full.data() + (static_cast<size_t>(n) + tg[k]) * L, L) == 0);
                    }
                }
            }
        }

        // GF32 (log_n = 9)
        {
            const uint32_t sh = 0x39A4F102u;
            std::vector<uint8_t> src(static_cast<size_t>(n) * 4u * L);
            fill_random(src, rng);
            const std::vector<uint8_t> src_copy = src;
            std::vector<uint8_t> full = src;
            const size_t pl = static_cast<size_t>(n) * L;
            auto mk = [&](std::vector<uint8_t>& v) {
                return make_slab4(v.data(), v.data() + pl, v.data() + 2u * pl, v.data() + 3u * pl, L);
            };
            ref_kt->fft_gf32(mk(full), log_n, sh, 0u, L);
            for (const auto& tg : target_sets) {
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> work(static_cast<size_t>(n) * 4u * L, 0xBBu);
                    std::vector<uint8_t> out_buf(tg.size() * 4u * L, 0u);
                    std::vector<uint8_t*> op0(tg.size());
                    for (size_t k = 0u; k < tg.size(); ++k) op0[k] = out_buf.data() + k * 4u * L;
                    kt->fft_targets_gf32(mk(work), as_const_slab(mk(src)), log_n, sh, tg.data(),
                                         static_cast<uint32_t>(tg.size()),
                                         make_plane_rows_strided(op0.data(), L), 0u, L);
                    CHECK(src == src_copy);
                    for (size_t k = 0u; k < tg.size(); ++k) {
                        for (size_t q = 0u; q < 4u; ++q) {
                            CHECK(std::memcmp(op0[k] + q * L,
                                              full.data() + q * pl + static_cast<size_t>(tg[k]) * L,
                                              L) == 0);
                        }
                    }
                }
            }
        }
        // Multi-slab (L = 3073 > 3072 GF8 / 1536 GF16 / 768 GF32 slabs) in-place work == src
        // fft_targets across GF8/GF16/GF32
        {
            const uint32_t log_ip = 8u;
            const uint32_t nip = uint32_t{1u} << log_ip;
            const size_t Lip = 3073u;
            const std::vector<std::vector<uint32_t>> ip_sets = {
                {5u, 77u}, {130u, 250u}, {1u, 64u, 128u, 255u},
                {0u, 4u, 8u, 12u, 16u, 20u, 24u, 28u, 32u, 36u, 40u, 44u, 48u, 52u, 56u, 60u,
                 64u, 68u, 72u, 76u, 80u, 84u, 88u, 92u, 96u, 100u, 104u, 108u, 112u, 116u, 120u,
                 124u, 128u, 132u, 136u, 140u, 144u, 148u, 152u, 156u, 160u, 164u, 168u, 172u, 176u,
                 180u, 184u, 188u, 192u, 196u, 200u, 204u, 208u, 212u, 216u, 220u, 224u, 228u, 232u,
                 236u, 240u, 244u, 248u, 252u}
            };

            // GF8 in-place
            {
                const uint8_t sh = 0x5Du;
                std::vector<uint8_t> src(static_cast<size_t>(nip) * Lip);
                fill_random(src, rng);
                std::vector<uint8_t> full = src;
                ref_kt->fft_gf8(full.data(), Lip, log_ip, sh, 0u, Lip);
                for (const auto& tg : ip_sets) {
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> work = src;
                        std::vector<uint8_t> out_buf(tg.size() * Lip, 0u);
                        std::vector<uint8_t*> op(tg.size());
                        for (size_t k = 0u; k < tg.size(); ++k) op[k] = out_buf.data() + k * Lip;
                        kt->fft_targets_gf8(work.data(), Lip, work.data(), Lip, log_ip, sh,
                                            tg.data(), static_cast<uint32_t>(tg.size()), op.data(),
                                            0u, Lip);
                        for (size_t k = 0u; k < tg.size(); ++k) {
                            CHECK(std::memcmp(op[k], full.data() + static_cast<size_t>(tg[k]) * Lip,
                                              Lip) == 0);
                        }
                    }
                }
            }
            // GF16 in-place
            {
                const uint16_t sh = 0x7A13u;
                const size_t pl = static_cast<size_t>(nip) * Lip;
                std::vector<uint8_t> src(2u * pl);
                fill_random(src, rng);
                auto mk = [&](std::vector<uint8_t>& v) {
                    return make_slab2(v.data(), v.data() + pl, Lip);
                };
                std::vector<uint8_t> full = src;
                ref_kt->fft_gf16(mk(full), log_ip, sh, 0u, Lip);
                for (const auto& tg : ip_sets) {
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> work = src;
                        std::vector<uint8_t> out_buf(tg.size() * 2u * Lip, 0u);
                        std::vector<uint8_t*> op0(tg.size());
                        for (size_t k = 0u; k < tg.size(); ++k) op0[k] = out_buf.data() + k * 2u * Lip;
                        const PlaneSlab ws = mk(work);
                        kt->fft_targets_gf16(ws, as_const_slab(ws), log_ip, sh, tg.data(),
                                             static_cast<uint32_t>(tg.size()),
                                             make_plane_rows_strided(op0.data(), Lip), 0u, Lip);
                        for (size_t k = 0u; k < tg.size(); ++k) {
                            CHECK(std::memcmp(op0[k],
                                              full.data() + static_cast<size_t>(tg[k]) * Lip, Lip) == 0);
                            CHECK(std::memcmp(op0[k] + Lip,
                                              full.data() + pl + static_cast<size_t>(tg[k]) * Lip,
                                              Lip) == 0);
                        }
                    }
                }
            }
            // GF32 in-place
            {
                const uint32_t sh = 0xA14C37E9u;
                const size_t pl = static_cast<size_t>(nip) * Lip;
                std::vector<uint8_t> src(4u * pl);
                fill_random(src, rng);
                auto mk = [&](std::vector<uint8_t>& v) {
                    return make_slab4(v.data(), v.data() + pl, v.data() + 2u * pl,
                                      v.data() + 3u * pl, Lip);
                };
                std::vector<uint8_t> full = src;
                ref_kt->fft_gf32(mk(full), log_ip, sh, 0u, Lip);
                for (const auto& tg : ip_sets) {
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> work = src;
                        std::vector<uint8_t> out_buf(tg.size() * 4u * Lip, 0u);
                        std::vector<uint8_t*> op0(tg.size());
                        for (size_t k = 0u; k < tg.size(); ++k) op0[k] = out_buf.data() + k * 4u * Lip;
                        const PlaneSlab ws = mk(work);
                        kt->fft_targets_gf32(ws, as_const_slab(ws), log_ip, sh, tg.data(),
                                             static_cast<uint32_t>(tg.size()),
                                             make_plane_rows_strided(op0.data(), Lip), 0u, Lip);
                        for (size_t k = 0u; k < tg.size(); ++k) {
                            for (size_t q = 0u; q < 4u; ++q) {
                                CHECK(std::memcmp(op0[k] + q * Lip,
                                                  full.data() + q * pl +
                                                      static_cast<size_t>(tg[k]) * Lip,
                                                  Lip) == 0);
                            }
                        }
                    }
                }
            }
        }

        // Disjoint unequal-stride + nonzero byte_begin + 33-byte interval + guard bytes +
        // GF32 subfield R4 shifts + shift=0 (w=0 OOP) + log_n=1 direct OOP ({0}, {1}, {0,1})
        {
            const size_t bb = 11u;
            const size_t be = bb + 33u; // 33-byte interval (1 vector + 1 scalar tail byte)
            const size_t src_stride = 71u;
            const size_t wrk_stride = 89u;
            const size_t out_stride = 67u;
            const uint8_t guard_byte = 0xA7u;

            // (a) log_n = 1 direct-to-output paths ({0}, {1}, {0,1}) with shift=0 and nonzero shift
            const std::vector<std::vector<uint32_t>> sets1 = {{0u}, {1u}, {0u, 1u}};
            for (uint32_t sh_mode = 0u; sh_mode < 2u; ++sh_mode) {
                // GF8 log_n=1
                {
                    const uint8_t sh = (sh_mode == 0u) ? uint8_t{0u} : uint8_t{0x5Cu};
                    std::vector<uint8_t> src(2u * src_stride);
                    fill_random(src, rng);
                    const std::vector<uint8_t> src_copy = src;
                    std::vector<uint8_t> full = src;
                    ref_kt->fft_gf8(full.data(), src_stride, 1u, sh, bb, be);
                    for (const auto& tg : sets1) {
                        for (const KernelTable* kt : kernels) {
                            std::vector<uint8_t> work(2u * wrk_stride, 0xCCu);
                            std::vector<uint8_t> out_buf(tg.size() * out_stride, guard_byte);
                            std::vector<uint8_t*> op(tg.size());
                            for (size_t k = 0u; k < tg.size(); ++k) op[k] = out_buf.data() + k * out_stride;
                            kt->fft_targets_gf8(work.data(), wrk_stride, src.data(), src_stride, 1u,
                                                sh, tg.data(), static_cast<uint32_t>(tg.size()),
                                                op.data(), bb, be);
                            CHECK(src == src_copy);
                            for (size_t k = 0u; k < tg.size(); ++k) {
                                for (size_t j = 0u; j < bb; ++j) CHECK(op[k][j] == guard_byte);
                                CHECK(std::memcmp(op[k] + bb,
                                                  full.data() + static_cast<size_t>(tg[k]) * src_stride + bb,
                                                  be - bb) == 0);
                                for (size_t j = be; j < out_stride; ++j) CHECK(op[k][j] == guard_byte);
                            }
                        }
                    }
                }
                // GF16 log_n=1
                {
                    const uint16_t sh = (sh_mode == 0u) ? uint16_t{0u} : uint16_t{0x8345u};
                    const size_t sp = 2u * src_stride;
                    const size_t wp = 2u * wrk_stride;
                    std::vector<uint8_t> src(2u * sp);
                    fill_random(src, rng);
                    const std::vector<uint8_t> src_copy = src;
                    std::vector<uint8_t> full = src;
                    ref_kt->fft_gf16(make_slab2(full.data(), full.data() + sp, src_stride), 1u, sh,
                                     bb, be);
                    for (const auto& tg : sets1) {
                        for (const KernelTable* kt : kernels) {
                            std::vector<uint8_t> work(2u * wp, 0xCCu);
                            std::vector<uint8_t> out_buf(tg.size() * 2u * out_stride, guard_byte);
                            std::vector<uint8_t*> op0(tg.size());
                            for (size_t k = 0u; k < tg.size(); ++k) op0[k] = out_buf.data() + k * 2u * out_stride;
                            kt->fft_targets_gf16(
                                make_slab2(work.data(), work.data() + wp, wrk_stride),
                                as_const_slab(make_slab2(src.data(), src.data() + sp, src_stride)),
                                1u, sh, tg.data(), static_cast<uint32_t>(tg.size()),
                                make_plane_rows_strided(op0.data(), out_stride), bb, be);
                            CHECK(src == src_copy);
                            for (size_t k = 0u; k < tg.size(); ++k) {
                                for (size_t q = 0u; q < 2u; ++q) {
                                    const uint8_t* got = op0[k] + q * out_stride;
                                    const uint8_t* exp =
                                        full.data() + q * sp + static_cast<size_t>(tg[k]) * src_stride;
                                    for (size_t j = 0u; j < bb; ++j) CHECK(got[j] == guard_byte);
                                    CHECK(std::memcmp(got + bb, exp + bb, be - bb) == 0);
                                    for (size_t j = be; j < out_stride; ++j) CHECK(got[j] == guard_byte);
                                }
                            }
                        }
                    }
                }
                // GF32 log_n=1
                {
                    const uint32_t sh = (sh_mode == 0u) ? uint32_t{0u} : uint32_t{0xB7419235u};
                    const size_t sp = 2u * src_stride;
                    const size_t wp = 2u * wrk_stride;
                    std::vector<uint8_t> src(4u * sp);
                    fill_random(src, rng);
                    const std::vector<uint8_t> src_copy = src;
                    std::vector<uint8_t> full = src;
                    ref_kt->fft_gf32(make_slab4(full.data(), full.data() + sp,
                                                full.data() + 2u * sp, full.data() + 3u * sp,
                                                src_stride),
                                     1u, sh, bb, be);
                    for (const auto& tg : sets1) {
                        for (const KernelTable* kt : kernels) {
                            std::vector<uint8_t> work(4u * wp, 0xCCu);
                            std::vector<uint8_t> out_buf(tg.size() * 4u * out_stride, guard_byte);
                            std::vector<uint8_t*> op0(tg.size());
                            for (size_t k = 0u; k < tg.size(); ++k) op0[k] = out_buf.data() + k * 4u * out_stride;
                            kt->fft_targets_gf32(
                                make_slab4(work.data(), work.data() + wp, work.data() + 2u * wp,
                                           work.data() + 3u * wp, wrk_stride),
                                as_const_slab(make_slab4(src.data(), src.data() + sp,
                                                         src.data() + 2u * sp, src.data() + 3u * sp,
                                                         src_stride)),
                                1u, sh, tg.data(), static_cast<uint32_t>(tg.size()),
                                make_plane_rows_strided(op0.data(), out_stride), bb, be);
                            CHECK(src == src_copy);
                            for (size_t k = 0u; k < tg.size(); ++k) {
                                for (size_t q = 0u; q < 4u; ++q) {
                                    const uint8_t* got = op0[k] + q * out_stride;
                                    const uint8_t* exp =
                                        full.data() + q * sp + static_cast<size_t>(tg[k]) * src_stride;
                                    for (size_t j = 0u; j < bb; ++j) CHECK(got[j] == guard_byte);
                                    CHECK(std::memcmp(got + bb, exp + bb, be - bb) == 0);
                                    for (size_t j = be; j < out_stride; ++j) CHECK(got[j] == guard_byte);
                                }
                            }
                        }
                    }
                }
            }

            // (b) log_n = 5 (32 rows), dense (16 targets across both halves) & sparse unequal-stride
            // OOP across GF8, GF16 (GF8-tier + GF16-tier shifts), and GF32 (GF8/GF16/GF32 shifts)
            const uint32_t ln5 = 5u;
            const uint32_t n5 = 32u;
            const std::vector<uint32_t> dense_tg = {0u, 2u, 4u, 6u, 8u, 10u, 12u, 14u,
                                                    17u, 19u, 21u, 23u, 25u, 27u, 29u, 31u};
            const std::vector<uint32_t> skew_tg = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 31u};
            const std::vector<std::vector<uint32_t>> tg5_list = {dense_tg, skew_tg};
            const size_t sp5 = static_cast<size_t>(n5) * src_stride;
            const size_t wp5 = static_cast<size_t>(n5) * wrk_stride;

            // GF8 unequal-stride + shift=0 (w=0 OOP) & nonzero shift
            for (uint8_t sh : {uint8_t{0u}, uint8_t{0x6Du}}) {
                std::vector<uint8_t> src(sp5);
                fill_random(src, rng);
                const std::vector<uint8_t> src_copy = src;
                std::vector<uint8_t> full = src;
                ref_kt->fft_gf8(full.data(), src_stride, ln5, sh, bb, be);
                for (const auto& tg : tg5_list) {
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> work(wp5, 0xEEu);
                        std::vector<uint8_t> out_buf(tg.size() * out_stride, guard_byte);
                        std::vector<uint8_t*> op(tg.size());
                        for (size_t k = 0u; k < tg.size(); ++k) op[k] = out_buf.data() + k * out_stride;
                        kt->fft_targets_gf8(work.data(), wrk_stride, src.data(), src_stride, ln5,
                                            sh, tg.data(), static_cast<uint32_t>(tg.size()),
                                            op.data(), bb, be);
                        CHECK(src == src_copy);
                        for (size_t k = 0u; k < tg.size(); ++k) {
                            for (size_t j = 0u; j < bb; ++j) CHECK(op[k][j] == guard_byte);
                            CHECK(std::memcmp(op[k] + bb,
                                              full.data() + static_cast<size_t>(tg[k]) * src_stride + bb,
                                              be - bb) == 0);
                            for (size_t j = be; j < out_stride; ++j) CHECK(op[k][j] == guard_byte);
                        }
                    }
                }
            }
            // GF16 unequal-stride (GF8 subfield R4 + GF16 R4 shifts)
            for (uint16_t sh : {uint16_t{0x0000u}, uint16_t{0x004Au}, uint16_t{0xC391u}}) {
                std::vector<uint8_t> src(2u * sp5);
                fill_random(src, rng);
                const std::vector<uint8_t> src_copy = src;
                std::vector<uint8_t> full = src;
                ref_kt->fft_gf16(make_slab2(full.data(), full.data() + sp5, src_stride), ln5, sh,
                                 bb, be);
                for (const auto& tg : tg5_list) {
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> work(2u * wp5, 0xDDu);
                        std::vector<uint8_t> out_buf(tg.size() * 2u * out_stride, guard_byte);
                        std::vector<uint8_t*> op0(tg.size());
                        for (size_t k = 0u; k < tg.size(); ++k) op0[k] = out_buf.data() + k * 2u * out_stride;
                        kt->fft_targets_gf16(
                            make_slab2(work.data(), work.data() + wp5, wrk_stride),
                            as_const_slab(make_slab2(src.data(), src.data() + sp5, src_stride)),
                            ln5, sh, tg.data(), static_cast<uint32_t>(tg.size()),
                            make_plane_rows_strided(op0.data(), out_stride), bb, be);
                        CHECK(src == src_copy);
                        for (size_t k = 0u; k < tg.size(); ++k) {
                            for (size_t q = 0u; q < 2u; ++q) {
                                const uint8_t* got = op0[k] + q * out_stride;
                                const uint8_t* exp =
                                    full.data() + q * sp5 + static_cast<size_t>(tg[k]) * src_stride;
                                for (size_t j = 0u; j < bb; ++j) CHECK(got[j] == guard_byte);
                                CHECK(std::memcmp(got + bb, exp + bb, be - bb) == 0);
                                for (size_t j = be; j < out_stride; ++j) CHECK(got[j] == guard_byte);
                            }
                        }
                    }
                }
            }
            // GF32 unequal-stride (GF8 R4, GF16 R4, and full GF32 R2 shifts)
            for (uint32_t sh : {uint32_t{0x00000000u}, uint32_t{0x0000005Au}, uint32_t{0x00009C21u},
                                uint32_t{0x39A4F102u}}) {
                std::vector<uint8_t> src(4u * sp5);
                fill_random(src, rng);
                const std::vector<uint8_t> src_copy = src;
                std::vector<uint8_t> full = src;
                ref_kt->fft_gf32(make_slab4(full.data(), full.data() + sp5, full.data() + 2u * sp5,
                                            full.data() + 3u * sp5, src_stride),
                                 ln5, sh, bb, be);
                for (const auto& tg : tg5_list) {
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> work(4u * wp5, 0xBBu);
                        std::vector<uint8_t> out_buf(tg.size() * 4u * out_stride, guard_byte);
                        std::vector<uint8_t*> op0(tg.size());
                        for (size_t k = 0u; k < tg.size(); ++k) op0[k] = out_buf.data() + k * 4u * out_stride;
                        kt->fft_targets_gf32(
                            make_slab4(work.data(), work.data() + wp5, work.data() + 2u * wp5,
                                       work.data() + 3u * wp5, wrk_stride),
                            as_const_slab(make_slab4(src.data(), src.data() + sp5,
                                                     src.data() + 2u * sp5, src.data() + 3u * sp5,
                                                     src_stride)),
                            ln5, sh, tg.data(), static_cast<uint32_t>(tg.size()),
                            make_plane_rows_strided(op0.data(), out_stride), bb, be);
                        CHECK(src == src_copy);
                        for (size_t k = 0u; k < tg.size(); ++k) {
                            for (size_t q = 0u; q < 4u; ++q) {
                                const uint8_t* got = op0[k] + q * out_stride;
                                const uint8_t* exp =
                                    full.data() + q * sp5 + static_cast<size_t>(tg[k]) * src_stride;
                                for (size_t j = 0u; j < bb; ++j) CHECK(got[j] == guard_byte);
                                CHECK(std::memcmp(got + bb, exp + bb, be - bb) == 0);
                                for (size_t j = be; j < out_stride; ++j) CHECK(got[j] == guard_byte);
                            }
                        }
                    }
                }
            }
        }

        // Defensive precondition guards (all 3 ISAs: Scalar, AVX2, AVX2+GFNI)
        for (const KernelTable* kt : kernels) {
            uint8_t dummy[64]{};
            const PlaneSlab ds = make_slab4(dummy, dummy, dummy, dummy, 16u);
            const ConstPlaneSlab cds = as_const_slab(ds);
            const uint32_t oob_t = 16u;
            uint8_t* op[1] = {dummy};
            const PlaneRows opr = make_plane_rows4(op, op, op, op);
            kt->fft_subcoset_gf8(dummy, 16u, dummy, 16u, 2u, 1u, 1u, 0u, 0u, 16u);  // unaligned
            kt->fft_subcoset_gf16(ds, cds, 2u, 1u, 4u, 0u, 0u, 16u);                // OOB
            kt->fft_subcoset_gf32(ds, cds, 2u, 1u, 3u, 0u, 0u, 16u);                // unaligned
            kt->fft_targets_gf8(dummy, 16u, dummy, 16u, 2u, 0u, nullptr, 1u, op, 0u, 16u);
            kt->fft_targets_gf8(dummy, 16u, dummy, 16u, 2u, 0u, &oob_t, 1u, op, 0u, 16u);
            kt->fft_targets_gf16(ds, cds, 2u, 0u, &oob_t, 1u, opr, 0u, 16u);
            kt->fft_targets_gf32(ds, cds, 2u, 0u, &oob_t, 1u, opr, 0u, 16u);
            kt->ifft_online_step_gf8(dummy, 16u, 0xFFFFFFFFu, 8u, 0u, 0u, 16u);
            kt->ifft_online_step_gf16(ds, 0xFFFFFFFFu, 16u, 0u, 0u, 16u);
            kt->ifft_online_step_gf32(ds, 0xFFFFFFFFu, 24u, 0u, 0u, 16u);
            kt->deriv_novel_plane(nullptr, 16u, 4u, 0u, 16u);
        }
    }

    std::printf("[PASS] test_output_pruned_fft (w^1 subcoset & arbitrary targets across GF8/16/32)\n");
}

// ============================================================================
// Test 8: Online Incremental IFFT Step (ctz(idx + 1) Tournament Tree)
// ============================================================================

void test_ifft_online(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x9876543210ABCDEFull);
    const KernelTable* ref_kt = kernels[0];

    // GF8
    for (uint32_t log_n : {1u, 4u, 8u}) {
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 71u;
        const uint8_t sh = 0x67u;
        std::vector<uint8_t> src(static_cast<size_t>(n) * L);
        fill_random(src, rng);
        std::vector<uint8_t> ref = src;
        ref_kt->ifft_gf8(ref.data(), L, log_n, sh, 0u, L);
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> buf(static_cast<size_t>(n) * L, 0xFFu);
            for (uint32_t idx = 0u; idx < n; ++idx) {
                std::memcpy(buf.data() + static_cast<size_t>(idx) * L,
                            src.data() + static_cast<size_t>(idx) * L, L);
                kt->ifft_online_step_gf8(buf.data(), L, idx, log_n, sh, 0u, L);
            }
            CHECK(buf == ref);
        }
    }

    // GF16
    for (uint32_t log_n : {1u, 5u, 10u}) {
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 53u;
        const uint16_t sh = 0x8C29u;
        std::vector<uint8_t> src(static_cast<size_t>(n) * 2u * L);
        fill_random(src, rng);
        const size_t pl = static_cast<size_t>(n) * L;
        auto mk = [&](std::vector<uint8_t>& v) { return make_slab2(v.data(), v.data() + pl, L); };
        std::vector<uint8_t> ref = src;
        ref_kt->ifft_gf16(mk(ref), log_n, sh, 0u, L);
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> buf(static_cast<size_t>(n) * 2u * L, 0xEEu);
            const PlaneSlab sb = mk(buf);
            for (uint32_t idx = 0u; idx < n; ++idx) {
                std::memcpy(sb.p[0] + static_cast<size_t>(idx) * L,
                            src.data() + static_cast<size_t>(idx) * L, L);
                std::memcpy(sb.p[1] + static_cast<size_t>(idx) * L,
                            src.data() + pl + static_cast<size_t>(idx) * L, L);
                kt->ifft_online_step_gf16(sb, idx, log_n, sh, 0u, L);
            }
            CHECK(buf == ref);
        }
    }

    // GF32
    for (uint32_t log_n : {1u, 5u, 9u}) {
        const uint32_t n = uint32_t{1u} << log_n;
        const size_t L = 43u;
        const uint32_t sh = 0x41B90E7Du;
        std::vector<uint8_t> src(static_cast<size_t>(n) * 4u * L);
        fill_random(src, rng);
        const size_t pl = static_cast<size_t>(n) * L;
        auto mk = [&](std::vector<uint8_t>& v) {
            return make_slab4(v.data(), v.data() + pl, v.data() + 2u * pl, v.data() + 3u * pl, L);
        };
        std::vector<uint8_t> ref = src;
        ref_kt->ifft_gf32(mk(ref), log_n, sh, 0u, L);
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> buf(static_cast<size_t>(n) * 4u * L, 0xDDu);
            const PlaneSlab sb = mk(buf);
            for (uint32_t idx = 0u; idx < n; ++idx) {
                for (size_t q = 0u; q < 4u; ++q) {
                    std::memcpy(sb.p[q] + static_cast<size_t>(idx) * L,
                                src.data() + q * pl + static_cast<size_t>(idx) * L, L);
                }
                kt->ifft_online_step_gf32(sb, idx, log_n, sh, 0u, L);
            }
            CHECK(buf == ref);
        }
    }

    std::printf("[PASS] test_ifft_online (GF8/GF16/GF32 ctz tournament tree == full IFFT)\n");
}

// ============================================================================
// Test 9: Zero-Multiply Novel-Basis Formal Derivative (Arbitrary len incl. T+1)
// ============================================================================

void test_deriv_novel(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x777788889999AAAAull);
    const KernelTable* ref_kt = kernels[0];

    const uint32_t lens[] = {0u,  1u,  2u,  3u,  4u,  5u,  6u,  7u,  8u,  9u,  10u, 11u, 12u,
                             13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u,
                             26u, 27u, 28u, 29u, 30u, 31u, 32u, 33u, 65u, 129u, 257u};
    for (uint32_t len : lens) {
        const size_t L = 73u;
        std::vector<uint8_t> orig(static_cast<size_t>(std::max(len, 1u)) * L);
        fill_random(orig, rng);

        std::vector<uint8_t> ref = orig;
        ref_kt->deriv_novel_plane(ref.data(), L, len, 0u, L);

        // Verify exact mathematical agreement against independent monomial expansion & d/dx!
        if (len >= 1u && len <= 65u) {
            // Check GF(2^8) polynomial (byte column 0)
            std::vector<uint8_t> p8(len), dp8(len);
            for (uint32_t k = 0u; k < len; ++k) {
                p8[k] = orig[static_cast<size_t>(k) * L];
                dp8[k] = ref[static_cast<size_t>(k) * L];
            }
            for (int t = 0; t < 8; ++t) {
                const uint8_t x = rng.next8();
                const uint8_t got = eval_novel_bruteforce_gf8(dp8.data(), len, x);
                const uint8_t expected = eval_monomial_deriv_of_novel<uint8_t>(
                    p8.data(), len, x, [](uint8_t a, uint8_t b) { return gf8_mul(a, b); });
                CHECK(got == expected);
            }

            // Check GF(2^16) polynomial (combining columns 0 and 1 as planes 0 and 1!)
            std::vector<uint16_t> p16(len), dp16(len);
            for (uint32_t k = 0u; k < len; ++k) {
                p16[k] = gf16_pack(orig[static_cast<size_t>(k) * L], orig[static_cast<size_t>(k) * L + 1u]);
                dp16[k] = gf16_pack(ref[static_cast<size_t>(k) * L], ref[static_cast<size_t>(k) * L + 1u]);
            }
            for (int t = 0; t < 4; ++t) {
                const uint16_t x = rng.next16();
                const uint16_t got = eval_novel_bruteforce_gf16(dp16.data(), len, x);
                const uint16_t expected = eval_monomial_deriv_of_novel<uint16_t>(
                    p16.data(), len, x, [](uint16_t a, uint16_t b) { return gf16_mul(a, b); });
                CHECK(got == expected);
            }

            // Check GF(2^32) polynomial (combining columns 0..3 as planes 0..3!)
            std::vector<uint32_t> p32(len), dp32(len);
            for (uint32_t k = 0u; k < len; ++k) {
                const size_t base = static_cast<size_t>(k) * L;
                p32[k] = gf32_pack4(orig[base], orig[base + 1u], orig[base + 2u], orig[base + 3u]);
                dp32[k] = gf32_pack4(ref[base], ref[base + 1u], ref[base + 2u], ref[base + 3u]);
            }
            for (int t = 0; t < 4; ++t) {
                const uint32_t x = rng.next32();
                const uint32_t got = eval_novel_bruteforce_gf32(dp32.data(), len, x);
                const uint32_t expected = eval_monomial_deriv_of_novel<uint32_t>(
                    p32.data(), len, x, [](uint32_t a, uint32_t b) { return gf32_mul(a, b); });
                CHECK(got == expected);
            }
        }

        // Differential ISA parity + sub-slab check
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> buf = orig;
            kt->deriv_novel_plane(buf.data(), L, len, 0u, L);
            CHECK(buf == ref);

            std::vector<uint8_t> sub = orig;
            kt->deriv_novel_plane(sub.data(), L, len, 7u, 53u);
            for (uint32_t r = 0u; r < len; ++r) {
                for (size_t c = 0u; c < L; ++c) {
                    const size_t idx = static_cast<size_t>(r) * L + c;
                    CHECK(sub[idx] == ((c >= 7u && c < 53u) ? ref[idx] : orig[idx]));
                }
            }
        }
    }

    // Verify inline multi-plane wrappers deriv_novel_gf{8,16,32}
    {
        const uint32_t len = 17u;  // T + 1
        const size_t L = 64u;
        std::vector<uint8_t> b4(static_cast<size_t>(len) * 4u * L);
        fill_random(b4, rng);
        const size_t pl = static_cast<size_t>(len) * L;
        std::vector<uint8_t> ref = b4;
        deriv_novel_gf32(*ref_kt,
                         make_slab4(ref.data(), ref.data() + pl, ref.data() + 2u * pl,
                                    ref.data() + 3u * pl, L),
                         len, 0u, L);
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> cur = b4;
            deriv_novel_gf32(*kt,
                             make_slab4(cur.data(), cur.data() + pl, cur.data() + 2u * pl,
                                        cur.data() + 3u * pl, L),
                             len, 0u, L);
            CHECK(cur == ref);
        }
    }

    std::printf("[PASS] test_deriv_novel (arbitrary len incl. T+1, monomial d/dx oracle GF8/16/32)\n");
}

// ============================================================================
// Test 10: Guard Bands, Negative Postconditions & Boundary Edge Coverage
// ============================================================================

void test_guard_bands_and_edge_cases(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x5A17C0DECAFEBABEull);
    const KernelTable* ref_kt = kernels[0];

    // 1. Direct xor_buf, in-place mul_add (dst == src), and deriv_novel_gf{8,16} wrappers
    for (size_t n : {size_t{0u}, size_t{1u}, size_t{7u}, size_t{31u}, size_t{32u}, size_t{33u},
                     size_t{127u}, size_t{128u}, size_t{129u}, size_t{257u}}) {
        std::vector<uint8_t> a(n), b(n);
        fill_random(a, rng);
        fill_random(b, rng);
        std::vector<uint8_t> ref_xor = a;
        for (size_t i = 0u; i < n; ++i) ref_xor[i] ^= b[i];
        std::vector<uint8_t> ref_ma8 = a;
        ref_kt->mul_add_gf8(ref_ma8.data(), a.data(), 0x5Au, n);
        std::vector<uint8_t> a1(n);
        fill_random(a1, rng);
        std::vector<uint8_t> r16_0 = a, r16_1 = a1;
        ref_kt->mul_add_gf16(r16_0.data(), r16_1.data(), a.data(), a1.data(), 0xA53Cu, n);
        std::vector<uint8_t> a2(n), a3(n);
        fill_random(a2, rng);
        fill_random(a3, rng);
        std::vector<uint8_t> r32[4] = {a, a1, a2, a3};
        uint8_t* r32p[4] = {r32[0].data(), r32[1].data(), r32[2].data(), r32[3].data()};
        const uint8_t* c32p[4] = {a.data(), a1.data(), a2.data(), a3.data()};
        ref_kt->mul_add_gf32(r32p, c32p, 0x9B4217E3u, n);

        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> xv = a;
            kt->xor_buf(xv.data(), b.data(), n);
            CHECK(xv == ref_xor);
            // In-place mul_add (dst == src)
            std::vector<uint8_t> ma8 = a;
            kt->mul_add_gf8(ma8.data(), ma8.data(), 0x5Au, n);
            CHECK(ma8 == ref_ma8);
            std::vector<uint8_t> m16_0 = a, m16_1 = a1;
            kt->mul_add_gf16(m16_0.data(), m16_1.data(), m16_0.data(), m16_1.data(), 0xA53Cu, n);
            CHECK(m16_0 == r16_0 && m16_1 == r16_1);
            std::vector<uint8_t> m32[4] = {a, a1, a2, a3};
            uint8_t* m32p[4] = {m32[0].data(), m32[1].data(), m32[2].data(), m32[3].data()};
            const uint8_t* cm32p[4] = {m32[0].data(), m32[1].data(), m32[2].data(), m32[3].data()};
            kt->mul_add_gf32(m32p, cm32p, 0x9B4217E3u, n);
            for (int q = 0; q < 4; ++q) CHECK(m32[q] == r32[q]);
        }
    }
    // Independent deriv_novel_gf8 & deriv_novel_gf16 wrappers
    {
        const uint32_t len = 19u;
        const size_t L = 67u;
        std::vector<uint8_t> b1(len * L), b2(2u * len * L);
        fill_random(b1, rng);
        fill_random(b2, rng);
        std::vector<uint8_t> r1 = b1, r2 = b2;
        deriv_novel_gf8(*ref_kt, r1.data(), L, len, 0u, L);
        deriv_novel_gf16(*ref_kt, make_slab2(r2.data(), r2.data() + len * L, L), len, 0u, L);
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> c1 = b1, c2 = b2;
            deriv_novel_gf8(*kt, c1.data(), L, len, 0u, L);
            deriv_novel_gf16(*kt, make_slab2(c2.data(), c2.data() + len * L, L), len, 0u, L);
            CHECK(c1 == r1 && c2 == r2);
        }
    }

    // 2. Nonzero guard-band canaries on both ends across unaligned byte_begin in {1,3,15,31,63},
    //    odd/16B/32B/64B/128B tail lengths, equal/reversed intervals, and rejected invalid calls
    {
        const size_t stride = 256u;
        const uint32_t log_n = 4u;
        const uint32_t n = 16u;
        const size_t begins[] = {1u, 3u, 15u, 31u, 63u};
        const size_t lens[] = {0u, 1u, 7u, 15u, 16u, 17u, 31u, 33u, 63u, 64u, 65u, 127u, 129u};
        for (size_t sb : begins) {
            for (size_t ln : lens) {
                const size_t se = sb + ln;
                const size_t pl = n * stride;
                std::vector<uint8_t> src4(4u * pl, 0xA5u);
                for (size_t q = 0u; q < 4u; ++q) {
                    for (uint32_t r = 0u; r < n; ++r) {
                        for (size_t b = sb; b < se; ++b) {
                            src4[q * pl + r * stride + b] = rng.next8();
                        }
                    }
                }
                auto mk4 = [&](std::vector<uint8_t>& v) {
                    return make_slab4(v.data(), v.data() + pl, v.data() + 2u * pl,
                                      v.data() + 3u * pl, stride);
                };
                std::vector<uint8_t> ref_f = src4;
                ref_kt->fft_gf32(mk4(ref_f), log_n, 0x13572468u, sb, se);

                for (const KernelTable* kt : kernels) {
                    // Check FFT/IFFT preserve all [0, sb) and [se, stride) 0xA5 canaries!
                    std::vector<uint8_t> buf = src4;
                    kt->fft_gf32(mk4(buf), log_n, 0x13572468u, sb, se);
                    CHECK(buf == ref_f);
                    for (size_t q = 0u; q < 4u; ++q) {
                        for (uint32_t r = 0u; r < n; ++r) {
                            for (size_t b = 0u; b < sb; ++b) CHECK(buf[q * pl + r * stride + b] == 0xA5u);
                            for (size_t b = se; b < stride; ++b) CHECK(buf[q * pl + r * stride + b] == 0xA5u);
                        }
                    }
                    // Equal & reversed intervals must be strict no-ops (postcondition checked!)
                    const std::vector<uint8_t> snap = buf;
                    kt->fft_gf8(buf.data(), stride, log_n, 0x11u, se, se);
                    kt->fft_gf8(buf.data(), stride, log_n, 0x11u, se + 1u, sb);
                    kt->fft_gf16(make_slab2(buf.data(), buf.data() + pl, stride), log_n, 0x2222u,
                                 se + 1u, sb);
                    kt->fft_gf32(mk4(buf), log_n, 0x33333333u, se + 1u, sb);
                    kt->deriv_novel_plane(buf.data(), stride, n, se + 1u, sb);
                    CHECK(buf == snap);
                }
            }
        }

        // Negative precondition postcondition checks with distinct non-zero buffers
        const size_t pl = n * stride;
        std::vector<uint8_t> src_canary(4u * pl, 0x3Cu);
        std::vector<uint8_t> dst_canary(4u * pl, 0xC3u);
        std::vector<uint8_t> out_canary(4u * stride, 0x7Eu);
        uint8_t* out_r[4][1] = {
            {out_canary.data()},
            {out_canary.data() + stride},
            {out_canary.data() + 2u * stride},
            {out_canary.data() + 3u * stride},
        };
        const PlaneRows out_pr = make_plane_rows4(out_r[0], out_r[1], out_r[2], out_r[3]);
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> dst = dst_canary;
            std::vector<uint8_t> out = out_canary;
            uint8_t* orp[4][1] = {
                {out.data()}, {out.data() + stride},
                {out.data() + 2u * stride}, {out.data() + 3u * stride},
            };
            const PlaneRows opr = make_plane_rows4(orp[0], orp[1], orp[2], orp[3]);
            const PlaneSlab ds = make_slab4(dst.data(), dst.data() + pl, dst.data() + 2u * pl,
                                            dst.data() + 3u * pl, stride);
            const ConstPlaneSlab cs = make_const_slab4(
                src_canary.data(), src_canary.data() + pl, src_canary.data() + 2u * pl,
                src_canary.data() + 3u * pl, stride);
            const uint32_t oob_t = n;
            const uint32_t valid_t = 0u;
            // All rejected calls MUST leave dst and out 100% bit-identical to canaries!
            kt->fft_gf32(ds, 32u, 0u, 0u, stride);  // invalid log_n = 32
            kt->ifft_gf32(ds, 32u, 0u, 0u, stride);
            kt->fft_subcoset_gf8(dst.data(), stride, src_canary.data(), stride, log_n, 2u, 1u, 0u,
                                 0u, stride);  // unaligned sub_offset
            kt->fft_subcoset_gf16(ds, cs, log_n, 2u, n, 0u, 0u, stride);       // OOB sub_offset
            kt->fft_subcoset_gf32(ds, cs, log_n, 2u, 3u, 0u, 0u, stride);      // unaligned
            kt->fft_targets_gf8(dst.data(), stride, src_canary.data(), stride, log_n, 0u, &valid_t,
                                0u, orp[0], 0u, stride);                       // num_targets == 0
            kt->fft_targets_gf16(ds, cs, log_n, 0u, &oob_t, 1u, opr, 0u, stride);
            kt->fft_targets_gf32(ds, cs, log_n, 0u, &oob_t, 1u, opr, 0u, stride);
            kt->ifft_online_step_gf8(dst.data(), stride, 0xFFFFFFFFu, 8u, 0u, 0u, stride);
            kt->ifft_online_step_gf16(ds, 0xFFFFFFFFu, 16u, 0u, 0u, stride);
            kt->ifft_online_step_gf32(ds, 0xFFFFFFFFu, 24u, 0u, 0u, stride);
            kt->deriv_novel_plane(nullptr, stride, n, 0u, stride);
            CHECK(dst == dst_canary);
            CHECK(out == out_canary);
            (void)out_pr;

            // Strict ascending target validation across all ISAs (Scalar, AVX2, AVX2+GFNI)
            const uint32_t unsorted[2] = {5u, 5u};
            const uint32_t reversed[2] = {7u, 2u};
            kt->fft_targets_gf8(dst.data(), stride, src_canary.data(), stride, log_n, 0u,
                                unsorted, 2u, orp[0], 0u, stride);
            kt->fft_targets_gf16(ds, cs, log_n, 0u, reversed, 2u, opr, 0u, stride);
            kt->fft_targets_gf32(ds, cs, log_n, 0u, unsorted, 2u, opr, 0u, stride);
            CHECK(dst == dst_canary);
            CHECK(out == out_canary);
        }
    }

    // 3. Non-prefix sparse masks & valid_count > n on GF16 & GF32 ifft_pruned
    {
        const uint32_t log_n = 7u;
        const uint32_t n = 128u;
        const size_t L = 37u;
        std::vector<uint8_t> mask(n, 0u);
        mask[3] = 1u; mask[41] = 1u; mask[64] = 1u; mask[127] = 1u;

        // GF16 sparse mask + valid_count > n
        {
            const uint16_t sh = 0x51A9u;
            const size_t pl = n * L;
            std::vector<uint8_t> poisoned(2u * pl), padded(2u * pl, 0u);
            fill_random(poisoned, rng);
            for (uint32_t r = 0u; r < n; ++r) {
                if (mask[r]) {
                    std::memcpy(padded.data() + r * L, poisoned.data() + r * L, L);
                    std::memcpy(padded.data() + pl + r * L, poisoned.data() + pl + r * L, L);
                }
            }
            auto mk = [&](std::vector<uint8_t>& v) { return make_slab2(v.data(), v.data() + pl, L); };
            ref_kt->ifft_gf16(mk(padded), log_n, sh, 0u, L);
            std::vector<uint8_t> full_ref = poisoned;
            ref_kt->ifft_gf16(mk(full_ref), log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> w1 = poisoned, w2 = poisoned;
                kt->ifft_pruned_gf16(mk(w1), log_n, sh, n + 77u, mask.data(), 0u, L);
                kt->ifft_pruned_gf16(mk(w2), log_n, sh, n + 77u, nullptr, 0u, L);
                CHECK(w1 == padded);
                CHECK(w2 == full_ref);
            }
        }
        // GF32 sparse mask + valid_count > n
        {
            const uint32_t sh = 0x823194FBu;
            const size_t pl = n * L;
            std::vector<uint8_t> poisoned(4u * pl), padded(4u * pl, 0u);
            fill_random(poisoned, rng);
            for (uint32_t r = 0u; r < n; ++r) {
                if (mask[r]) {
                    for (size_t q = 0u; q < 4u; ++q) {
                        std::memcpy(padded.data() + q * pl + r * L,
                                    poisoned.data() + q * pl + r * L, L);
                    }
                }
            }
            auto mk = [&](std::vector<uint8_t>& v) {
                return make_slab4(v.data(), v.data() + pl, v.data() + 2u * pl, v.data() + 3u * pl, L);
            };
            ref_kt->ifft_gf32(mk(padded), log_n, sh, 0u, L);
            std::vector<uint8_t> full_ref = poisoned;
            ref_kt->ifft_gf32(mk(full_ref), log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> w1 = poisoned, w2 = poisoned;
                kt->ifft_pruned_gf32(mk(w1), log_n, sh, n + 99u, mask.data(), 0u, L);
                kt->ifft_pruned_gf32(mk(w2), log_n, sh, n + 99u, nullptr, 0u, L);
                CHECK(w1 == padded);
                CHECK(w2 == full_ref);
            }
        }
    }

    // 4. In-place dst == src GF16 & GF32 fft_subcoset + full & split-plane fft_targets
    {
        const uint32_t log_n = 6u;
        const uint32_t n = 64u;
        const size_t L = 41u;
        const size_t pl = n * L;
        std::vector<uint32_t> all_t(n);
        for (uint32_t i = 0u; i < n; ++i) all_t[i] = i;

        // GF16
        {
            const uint16_t sh = 0xC419u;
            std::vector<uint8_t> src(2u * pl);
            fill_random(src, rng);
            auto mk = [&](std::vector<uint8_t>& v) { return make_slab2(v.data(), v.data() + pl, L); };
            std::vector<uint8_t> full = src;
            ref_kt->fft_gf16(mk(full), log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                // In-place subcoset
                std::vector<uint8_t> inp = src;
                kt->fft_subcoset_gf16(mk(inp), as_const_slab(mk(inp)), log_n, 3u, 24u, sh, 0u, L);
                CHECK(std::memcmp(inp.data(), full.data() + 24u * L, 8u * L) == 0);
                CHECK(std::memcmp(inp.data() + pl, full.data() + pl + 24u * L, 8u * L) == 0);
                // Full (num_targets == n) split-plane fft_targets
                std::vector<uint8_t> work(2u * pl, 0xEEu), ob(2u * pl, 0u);
                std::vector<uint8_t*> p0(n), p1(n);
                for (uint32_t i = 0u; i < n; ++i) { p0[i] = ob.data() + i * L; p1[i] = ob.data() + pl + i * L; }
                kt->fft_targets_gf16(mk(work), as_const_slab(mk(src)), log_n, sh, all_t.data(), n,
                                     make_plane_rows2(p0.data(), p1.data()), 0u, L);
                CHECK(ob == full);
            }
        }
        // GF32
        {
            const uint32_t sh = 0x7712A4BCu;
            std::vector<uint8_t> src(4u * pl);
            fill_random(src, rng);
            auto mk = [&](std::vector<uint8_t>& v) {
                return make_slab4(v.data(), v.data() + pl, v.data() + 2u * pl, v.data() + 3u * pl, L);
            };
            std::vector<uint8_t> full = src;
            ref_kt->fft_gf32(mk(full), log_n, sh, 0u, L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> inp = src;
                kt->fft_subcoset_gf32(mk(inp), as_const_slab(mk(inp)), log_n, 3u, 40u, sh, 0u, L);
                for (size_t q = 0u; q < 4u; ++q) {
                    CHECK(std::memcmp(inp.data() + q * pl, full.data() + q * pl + 40u * L, 8u * L) == 0);
                }
                std::vector<uint8_t> work(4u * pl, 0xEEu), ob(4u * pl, 0u);
                std::vector<uint8_t*> pq[4];
                for (size_t q = 0u; q < 4u; ++q) {
                    pq[q].resize(n);
                    for (uint32_t i = 0u; i < n; ++i) pq[q][i] = ob.data() + q * pl + i * L;
                }
                kt->fft_targets_gf32(mk(work), as_const_slab(mk(src)), log_n, sh, all_t.data(), n,
                                     make_plane_rows4(pq[0].data(), pq[1].data(), pq[2].data(), pq[3].data()),
                                     0u, L);
                CHECK(ob == full);
            }
        }
    }

    // 5. ifft_online_step capped at max_levels < ctz(idx + 1)
    {
        const uint32_t n = 16u;
        const size_t L = 37u;
        std::vector<uint8_t> src(n * L);
        fill_random(src, rng);
        // Feed 0..15 with max_levels = 2 -> folds four independent 4-row IFFTs!
        std::vector<uint8_t> ref = src;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint8_t sub_sh = static_cast<uint8_t>(0x35u ^ omega8(static_cast<uint8_t>(b * 4u)));
            ref_kt->ifft_gf8(ref.data() + b * 4u * L, L, 2u, sub_sh, 0u, L);
        }
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> buf(n * L, 0xFFu);
            for (uint32_t idx = 0u; idx < n; ++idx) {
                std::memcpy(buf.data() + idx * L, src.data() + idx * L, L);
                kt->ifft_online_step_gf8(buf.data(), L, idx, 2u, 0x35u, 0u, L);
            }
            CHECK(buf == ref);
        }
    }

    // 6. 1-byte max-dimension boundary checks: GF16 log_n = 16 (full FFT/IFFT + sparse oracle)
    //    and GF32 log_n = 24 (sparse 6-term fft_subcoset_gf32 vs brute-force polynomial eval!)
    {
        // GF16 log_n = 16 (65536 rows x 2 planes x 1B = 128 KiB)
        const uint32_t n16 = 65536u;
        std::vector<uint8_t> orig16(2u * n16, 0u);
        const uint32_t sparse_idx[6] = {0u, 1u, 255u, 256u, 4097u, 65535u};
        const uint16_t sparse_val[6] = {0x1234u, 0x5678u, 0x9ABCu, 0xDEF0u, 0x3141u, 0x5926u};
        for (int k = 0; k < 6; ++k) {
            orig16[sparse_idx[k]] = gf16_lo(sparse_val[k]);
            orig16[n16 + sparse_idx[k]] = gf16_hi(sparse_val[k]);
        }
        auto eval_sparse16 = [&](uint16_t x) noexcept -> uint16_t {
            uint16_t s[16];
            for (uint32_t j = 0u; j < 16u; ++j) s[j] = eval_s_direct_gf16(j, x);
            uint16_t acc = 0u;
            for (int k = 0; k < 6; ++k) {
                uint16_t b = 1u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (((sparse_idx[k] >> j) & 1u) != 0u) b = gf16_mul(b, s[j]);
                }
                acc = static_cast<uint16_t>(acc ^ gf16_mul(sparse_val[k], b));
            }
            return acc;
        };
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> buf = orig16;
            const PlaneSlab sb = make_slab2(buf.data(), buf.data() + n16, 1u);
            kt->fft_gf16(sb, 16u, 0xA5C3u, 0u, 1u);
            for (uint32_t pt : {0u, 1u, 257u, 32768u, 65535u}) {
                const uint16_t got = gf16_pack(buf[pt], buf[n16 + pt]);
                const uint16_t exp = eval_sparse16(static_cast<uint16_t>(0xA5C3u ^ omega16(static_cast<uint16_t>(pt))));
                CHECK(got == exp);
            }
            kt->ifft_gf16(sb, 16u, 0xA5C3u, 0u, 1u);
            CHECK(buf == orig16);
        }

        // GF32 log_n = 24 (16M x 4 planes x 1B = 64 MiB): 1-point fft_subcoset_gf32 vs sparse oracle!
        const uint32_t n24 = uint32_t{1u} << 24u;
        const uint32_t s24_idx[5] = {0u, 1u, 256u, 65536u, n24 - 1u};
        const uint32_t s24_val[5] = {0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF01u, 0xCAFEBABEu};
        const uint32_t sh24 = 0x93A15C27u;
        const uint32_t target24 = 0x00A53C19u;
        uint32_t expected24 = 0u;
        {
            const uint32_t x = sh24 ^ omega32(target24);
            uint32_t s[24];
            for (uint32_t j = 0u; j < 24u; ++j) s[j] = eval_s_direct_gf32(j, x);
            for (int k = 0; k < 5; ++k) {
                uint32_t b = 1u;
                for (uint32_t j = 0u; j < 24u; ++j) {
                    if (((s24_idx[k] >> j) & 1u) != 0u) b = gf32_mul(b, s[j]);
                }
                expected24 ^= gf32_mul(s24_val[k], b);
            }
        }
        std::vector<uint8_t> src24(size_t{4u} * n24, 0u);
        for (int k = 0; k < 5; ++k) {
            for (size_t q = 0u; q < 4u; ++q) {
                src24[q * n24 + s24_idx[k]] = gf32_byte(s24_val[k], static_cast<uint32_t>(q));
            }
        }
        const size_t h24 = n24 >> 1u;
        std::vector<uint8_t> dst24(size_t{4u} * h24, 0u);
        const ConstPlaneSlab cs24 = make_const_slab4(
            src24.data(), src24.data() + n24, src24.data() + 2u * n24, src24.data() + 3u * n24, 1u);
        const PlaneSlab ds24 = make_slab4(
            dst24.data(), dst24.data() + h24, dst24.data() + 2u * h24, dst24.data() + 3u * h24, 1u);
        for (const KernelTable* kt : kernels) {
            kt->fft_subcoset_gf32(ds24, cs24, 24u, 0u, target24, sh24, 0u, 1u);
            const uint32_t got = gf32_pack4(dst24[0], dst24[h24], dst24[2u * h24], dst24[3u * h24]);
            CHECK(got == expected24);
        }
    }

    // 7. GF32 single-packet PlaneRows mode (`rows[0] != nullptr && rows[1] == nullptr`)
    //    must ignore non-null auxiliary `rows[2]` / `rows[3]` in both srcs and dsts.
    {
        const size_t pstride = 64u;
        const size_t L = 37u;
        std::vector<uint8_t> src_pkt(4u * pstride, 0u);
        for (size_t q = 0u; q < 4u; ++q) {
            std::memset(src_pkt.data() + q * pstride, static_cast<int>(q + 1u), L);
        }
        std::vector<uint8_t> aux_src2(pstride, 0x5Du);
        std::vector<uint8_t> aux_src3(pstride, 0x6Eu);
        std::vector<uint8_t> aux_dst2_init(pstride, 0xA7u);
        std::vector<uint8_t> aux_dst3_init(pstride, 0xB8u);

        const uint8_t* s_r0[1] = {src_pkt.data()};
        const uint8_t* s_r2[1] = {aux_src2.data()};
        const uint8_t* s_r3[1] = {aux_src3.data()};
        ConstPlaneRows srcs{{s_r0, nullptr, s_r2, s_r3}, pstride};

        // Direct plane_row_ptr contract check (ConstPlaneRows & PlaneRows)
        for (uint32_t q = 0u; q < 4u; ++q) {
            CHECK(plane_row_ptr(srcs, q, 0u) == src_pkt.data() + static_cast<size_t>(q) * pstride);
        }

        const uint32_t mat_id[1] = {1u};
        for (const KernelTable* kt : kernels) {
            std::vector<uint8_t> dst_pkt(4u * pstride, 0xEEu);
            std::vector<uint8_t> aux_dst2 = aux_dst2_init;
            std::vector<uint8_t> aux_dst3 = aux_dst3_init;
            uint8_t* d_r0[1] = {dst_pkt.data()};
            uint8_t* d_r2[1] = {aux_dst2.data()};
            uint8_t* d_r3[1] = {aux_dst3.data()};
            PlaneRows dsts{{d_r0, nullptr, d_r2, d_r3}, pstride};
            for (uint32_t q = 0u; q < 4u; ++q) {
                CHECK(plane_row_ptr(dsts, q, 0u) == dst_pkt.data() + static_cast<size_t>(q) * pstride);
            }

            // matmul_gf32 c = 1 (overwrite): must copy [1,2,3,4], never read/write aux_src/aux_dst
            kt->matmul_gf32(dsts, 1u, srcs, 1u, mat_id, 0u, L, false);
            for (size_t q = 0u; q < 4u; ++q) {
                for (size_t b = 0u; b < L; ++b) {
                    CHECK(dst_pkt[q * pstride + b] == static_cast<uint8_t>(q + 1u));
                }
            }
            CHECK(aux_dst2 == aux_dst2_init);
            CHECK(aux_dst3 == aux_dst3_init);

            // matmul_gf32 c = 1 (accumulate): XOR with itself -> zero; aux_dst still untouched
            kt->matmul_gf32(dsts, 1u, srcs, 1u, mat_id, 0u, L, true);
            for (size_t q = 0u; q < 4u; ++q) {
                for (size_t b = 0u; b < L; ++b) {
                    CHECK(dst_pkt[q * pstride + b] == 0u);
                }
            }
            CHECK(aux_dst2 == aux_dst2_init);
            CHECK(aux_dst3 == aux_dst3_init);

            // fft_targets_gf32 single-packet output with non-null rows[2]/rows[3]
            std::vector<uint8_t> work(4u * pstride, 0xCCu);
            const ConstPlaneSlab cs1 = make_const_slab4(
                src_pkt.data(), src_pkt.data() + pstride,
                src_pkt.data() + 2u * pstride, src_pkt.data() + 3u * pstride, pstride);
            const PlaneSlab ws1 = make_slab4(
                work.data(), work.data() + pstride,
                work.data() + 2u * pstride, work.data() + 3u * pstride, pstride);
            const uint32_t t0[1] = {0u};
            kt->fft_targets_gf32(ws1, cs1, 0u, 0u, t0, 1u, dsts, 0u, L);
            for (size_t q = 0u; q < 4u; ++q) {
                for (size_t b = 0u; b < L; ++b) {
                    CHECK(dst_pkt[q * pstride + b] == static_cast<uint8_t>(q + 1u));
                }
            }
            CHECK(aux_dst2 == aux_dst2_init);
            CHECK(aux_dst3 == aux_dst3_init);
        }
    }

    std::printf("[PASS] test_guard_bands_and_edge_cases (canaries, unaligned/odd/reversed, log_n=16/24)\n");
}

// ============================================================================
// Test 11: Single-Core Throughput Microbenchmark (GB/s)
// ============================================================================

void run_microbench(const std::vector<const KernelTable*>& kernels) {
    using Clock = std::chrono::steady_clock;
    SplitMix64 rng(0xBADC0FFEE0DDF00Dull);

    std::printf("\n--- Single-Core Kernel Microbenchmark (GB/s payload processed) ---\n");
    for (const KernelTable* kt : kernels) {
        // 1. GF(2^8) FFT: N=256, L=4096 (1 MiB)
        double gbps_gf8 = 0.0;
        {
            const uint32_t log_n = 8u;
            const size_t L = 4096u;
            const size_t total = (size_t{1u} << log_n) * L;
            std::vector<uint8_t> buf(total);
            fill_random(buf, rng);
            const int iters = (kt->isa == IsaLevel::Scalar) ? 2 : 20;
            kt->fft_gf8(buf.data(), L, log_n, 0u, 0u, L);
            const auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) kt->fft_gf8(buf.data(), L, log_n, 0u, 0u, L);
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            gbps_gf8 = (static_cast<double>(total) * iters) / (sec * 1e9);
        }

        // 2. PhiLCH16 FFT: N=4096, 2 planes x L=1024 (8 MiB)
        double gbps_gf16 = 0.0;
        {
            const uint32_t log_n = 12u;
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = 1024u;
            const size_t total = static_cast<size_t>(n) * 2u * L;
            std::vector<uint8_t> buf(total);
            fill_random(buf, rng);
            const PlaneSlab slab = make_slab2(buf.data(), buf.data() + static_cast<size_t>(n) * L, L);
            const int iters = (kt->isa == IsaLevel::Scalar) ? 1 : 6;
            kt->fft_gf16(slab, log_n, 0u, 0u, L);
            const auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) kt->fft_gf16(slab, log_n, 0u, 0u, L);
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            gbps_gf16 = (static_cast<double>(total) * iters) / (sec * 1e9);
        }

        // 3. PhiLCH32 FFT: N=4096, 4 planes x L=512 (8 MiB, non-zero W24 shift hitting Tier32!)
        double gbps_gf32 = 0.0;
        {
            const uint32_t log_n = 12u;
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = 512u;
            const size_t pl = static_cast<size_t>(n) * L;
            const size_t total = 4u * pl;
            std::vector<uint8_t> buf(total);
            fill_random(buf, rng);
            const PlaneSlab slab =
                make_slab4(buf.data(), buf.data() + pl, buf.data() + 2u * pl, buf.data() + 3u * pl, L);
            const int iters = (kt->isa == IsaLevel::Scalar) ? 1 : 4;
            kt->fft_gf32(slab, log_n, 0x00130000u, 0u, L);
            const auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) kt->fft_gf32(slab, log_n, 0x00130000u, 0u, L);
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            gbps_gf32 = (static_cast<double>(total) * iters) / (sec * 1e9);
        }

        // 4. Cauchy matmul_gf16: 32 x 32, 2 planes x L=4096 (256 KiB output)
        double gbps_mm16 = 0.0;
        {
            const uint32_t nr = 32u, nc = 32u;
            const size_t L = 4096u;
            std::vector<uint8_t> src(static_cast<size_t>(nc) * 2u * L);
            std::vector<uint8_t> dst(static_cast<size_t>(nr) * 2u * L);
            fill_random(src, rng);
            std::vector<uint16_t> mat(static_cast<size_t>(nr) * nc);
            for (uint32_t r = 0u; r < nr; ++r) {
                for (uint32_t c = 0u; c < nc; ++c) {
                    mat[static_cast<size_t>(r) * nc + c] =
                        gf16_inv(static_cast<uint16_t>(omega16(static_cast<uint16_t>(r)) ^
                                                       omega16(static_cast<uint16_t>(1024u + c))));
                }
            }
            std::vector<const uint8_t*> sp0(nc);
            std::vector<uint8_t*> dp0(nr);
            for (uint32_t c = 0u; c < nc; ++c) sp0[c] = src.data() + static_cast<size_t>(c) * 2u * L;
            for (uint32_t r = 0u; r < nr; ++r) dp0[r] = dst.data() + static_cast<size_t>(r) * 2u * L;
            const ConstPlaneRows spr = make_const_plane_rows_strided(sp0.data(), L);
            const PlaneRows dpr = make_plane_rows_strided(dp0.data(), L);
            const int iters = (kt->isa == IsaLevel::Scalar) ? 2 : 40;
            kt->matmul_gf16(dpr, nr, spr, nc, mat.data(), 0u, L, false);
            const auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) kt->matmul_gf16(dpr, nr, spr, nc, mat.data(), 0u, L, false);
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            gbps_mm16 = (static_cast<double>(dst.size()) * iters) / (sec * 1e9);
        }

        std::printf("  %-12s | GF8 FFT(256): %6.2f GB/s | PhiLCH16(4K): %5.2f GB/s | PhiLCH32(4K): %5.2f GB/s | MatMul16(32x32): %5.2f GB/s\n",
                    kt->name, gbps_gf8, gbps_gf16, gbps_gf32, gbps_mm16);
    }
}

}  // namespace

int main() {
    const auto kernels = collect_available_kernels();
    CHECK(!kernels.empty());
    test_dispatch(kernels);
    test_affine_and_gf8_primitives(kernels);
    test_vector_and_r2_primitives(kernels);
    test_matmul(kernels);
    test_full_fft_ifft(kernels);
    test_ifft_pruned(kernels);
    test_output_pruned_fft(kernels);
    test_ifft_online(kernels);
    test_deriv_novel(kernels);
    test_guard_bands_and_edge_cases(kernels);
    run_microbench(kernels);
    std::printf("\nALL KERNEL TESTS PASSED!\n");
    return 0;
}
