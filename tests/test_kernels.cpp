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
#include <limits>
#include <memory>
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

std::vector<const KernelTable*> collect_all_testable_kernels() {
    std::vector<const KernelTable*> out = collect_available_kernels();
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(CHEETAH_RATELESS_HAS_NEON_KERNELS)
    if (isa_supported(IsaLevel::Neon)) {
        const KernelTable* base_neon = &detail::get_kernels_neon();
        if (std::find(out.begin(), out.end(), base_neon) == out.end()) {
            out.push_back(base_neon);
        }
#if defined(CHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS)
        if (detail::arm64_has_sha3()) {
            const KernelTable* sha3_neon = &detail::get_kernels_neon_sha3();
            if (std::find(out.begin(), out.end(), sha3_neon) == out.end()) {
                out.push_back(sha3_neon);
            }
        }
#endif
    }
#endif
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
// Test 2: Exhaustive 256x256 apply_affine_gf8 (vgf2p8affineqb) == scale_gf8 == gf8_mul (0x11D) + Arbitrary Affine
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
                    const size_t pl_sub = nr * L4k;
                    const uint8_t* pm = (ln == 3u) ? m8 : m4;
                    const uint16_t sh_sub = (ln == 3u) ? uint16_t{0x004Bu} : uint16_t{0xB219u};
                    std::vector<uint8_t> pois(2u * pl_sub);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(2u * pl_sub, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (pm[r]) {
                            std::memcpy(pad.data() + r * L4k, pois.data() + r * L4k, L4k);
                            std::memcpy(pad.data() + pl_sub + r * L4k, pois.data() + pl_sub + r * L4k, L4k);
                        }
                    }
                    ref_kt->ifft_gf16(make_slab2(pad.data(), pad.data() + pl_sub, L4k), ln, sh_sub, 0u, L4k);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf16(make_slab2(w.data(), w.data() + pl_sub, L4k), ln, sh_sub, nr, pm,
                                             0u, L4k);
                        CHECK(w == pad);
                    }
                }
                // GF32 log_n=3 (GF8 shift) & log_n=2 (GF16 shift)
                for (uint32_t ln : {2u, 3u}) {
                    const uint32_t nr = uint32_t{1u} << ln;
                    const size_t pl_sub = nr * L4k;
                    const uint8_t* pm = (ln == 3u) ? m8 : m4;
                    const uint32_t sh_sub = (ln == 3u) ? uint32_t{0x0000004Bu} : uint32_t{0x00009142u};
                    std::vector<uint8_t> pois(4u * pl_sub);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(4u * pl_sub, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (pm[r]) {
                            for (size_t q = 0u; q < 4u; ++q) {
                                std::memcpy(pad.data() + q * pl_sub + r * L4k,
                                            pois.data() + q * pl_sub + r * L4k, L4k);
                            }
                        }
                    }
                    ref_kt->ifft_gf32(make_slab4(pad.data(), pad.data() + pl_sub, pad.data() + 2u * pl_sub,
                                                 pad.data() + 3u * pl_sub, L4k),
                                      ln, sh_sub, 0u, L4k);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf32(make_slab4(w.data(), w.data() + pl_sub, w.data() + 2u * pl_sub,
                                                        w.data() + 3u * pl_sub, L4k),
                                             ln, sh_sub, nr, pm, 0u, L4k);
                        CHECK(w == pad);
                    }
                }
                // Dense-root per-slab (GF16 log_n=10, L=1200) & zero-once (GF16 log_n=14, L=513)
                {
                    const uint32_t nr = 1024u;
                    const size_t Lps = 1200u;
                    const size_t pl_ps = nr * Lps;
                    std::vector<uint8_t> mask(nr, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) mask[r] = static_cast<uint8_t>((r & 1u) ? 0u : 1u);
                    std::vector<uint8_t> pois(2u * pl_ps);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(2u * pl_ps, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (mask[r]) {
                            std::memcpy(pad.data() + r * Lps, pois.data() + r * Lps, Lps);
                            std::memcpy(pad.data() + pl_ps + r * Lps, pois.data() + pl_ps + r * Lps, Lps);
                        }
                    }
                    ref_kt->ifft_gf16(make_slab2(pad.data(), pad.data() + pl_ps, Lps), 10u, 0x2233u, 0u, Lps);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf16(make_slab2(w.data(), w.data() + pl_ps, Lps), 10u, 0x2233u, nr,
                                             mask.data(), 0u, Lps);
                        CHECK(w == pad);
                    }
                }
                {
                    const uint32_t nr = 16384u;
                    const size_t Lzo = 513u;
                    const size_t pl_zo = nr * Lzo;
                    std::vector<uint8_t> mask(nr, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) mask[r] = static_cast<uint8_t>((r & 1u) ? 0u : 1u);
                    std::vector<uint8_t> pois(2u * pl_zo);
                    fill_random(pois, rng);
                    std::vector<uint8_t> pad(2u * pl_zo, 0u);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        if (mask[r]) {
                            std::memcpy(pad.data() + r * Lzo, pois.data() + r * Lzo, Lzo);
                            std::memcpy(pad.data() + pl_zo + r * Lzo, pois.data() + pl_zo + r * Lzo, Lzo);
                        }
                    }
                    ref_kt->ifft_gf16(make_slab2(pad.data(), pad.data() + pl_zo, Lzo), 14u, 0x5577u, 0u, Lzo);
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> w = pois;
                        kt->ifft_pruned_gf16(make_slab2(w.data(), w.data() + pl_zo, Lzo), 14u, 0x5577u, nr,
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
        std::vector<uint8_t> dst24(size_t{4u} * h24, 0xCCu);
        const ConstPlaneSlab cs24 = make_const_slab4(
            src24.data(), src24.data() + n24, src24.data() + 2u * n24, src24.data() + 3u * n24, 1u);
        const PlaneSlab ds24 = make_slab4(
            dst24.data(), dst24.data() + h24, dst24.data() + 2u * h24, dst24.data() + 3u * h24, 1u);
        for (const KernelTable* kt : kernels) {
            for (size_t q = 0u; q < 4u; ++q) {
                dst24[q * h24] = static_cast<uint8_t>(
                    gf32_byte(expected24, static_cast<uint32_t>(q)) ^ 0xA5u);
            }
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
// Element-wise 1D Field Kernels: batch_inv_gf{16,32} + lch_{fft,ifft}_1d_gf16
// ============================================================================
void test_elementwise_1d_kernels(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x1D1D1D1DF00DBA5Eull);
    // (1) batch_inv_gf16: all 65,536 elements, odd tails, unaligned offsets, out-of-place +
    //     exact in-place alias, guard canaries around the written range.
    std::vector<uint16_t> all16(65536u + 8u);
    for (uint32_t i = 0u; i < 65536u; ++i) all16[i] = static_cast<uint16_t>(i);
    for (uint32_t i = 65536u; i < all16.size(); ++i) all16[i] = static_cast<uint16_t>(rng.next16());
    std::vector<uint16_t> inv16_ref(65536u);
    for (uint32_t i = 0u; i < 65536u; ++i) inv16_ref[i] = gf16_inv(static_cast<uint16_t>(i));
    const size_t tails16[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u,
        31u, 32u, 33u, 63u, 64u, 65u, 129u, 65536u,
    };
    for (const KernelTable* kt : kernels) {
        CHECK(kt->batch_inv_gf16 != nullptr && kt->batch_inv_gf32 != nullptr);
        CHECK(kt->lch_fft_1d_gf16 != nullptr && kt->lch_ifft_1d_gf16 != nullptr);
        kt->batch_inv_gf16(nullptr, nullptr, 0u);  // n == 0 never dereferences
        kt->batch_inv_gf32(nullptr, nullptr, 0u);
        kt->lch_fft_1d_gf16(nullptr, 4u, 0u);
        kt->lch_ifft_1d_gf16(nullptr, 4u, 0u);
        for (size_t n : tails16) {
            for (size_t off : {size_t{0u}, size_t{3u}}) {
                if (off + n > 65536u) continue;
                std::vector<uint16_t> out(65536u + 16u, 0xA5A5u);
                kt->batch_inv_gf16(all16.data() + off, out.data() + 1u, n);
                for (size_t i = 0u; i < out.size(); ++i) {
                    const uint16_t exp = (i >= 1u && i < 1u + n) ? inv16_ref[all16[off + i - 1u]]
                                                                  : static_cast<uint16_t>(0xA5A5u);
                    CHECK(out[i] == exp);
                }
                std::vector<uint16_t> inplace(all16);
                kt->batch_inv_gf16(inplace.data() + off, inplace.data() + off, n);
                for (size_t i = 0u; i < inplace.size(); ++i) {
                    const bool in_range = (i >= off && i < off + n);
                    CHECK(inplace[i] == (in_range ? inv16_ref[all16[i]] : all16[i]));
                }
            }
        }
        // Exact-sized heap buffers for n = 1..17 with mixed zero & non-zero lanes (ASan over-read check).
        for (size_t n = 1u; n <= 17u; ++n) {
            auto exact_in = std::make_unique<uint16_t[]>(n);
            auto exact_out = std::make_unique<uint16_t[]>(n);
            for (size_t i = 0u; i < n; ++i) {
                exact_in[i] = ((i & 2u) == 0u) ? 0u : static_cast<uint16_t>((rng.next16() | 1u));
            }
            kt->batch_inv_gf16(exact_in.get(), exact_out.get(), n);
            for (size_t i = 0u; i < n; ++i) {
                CHECK(exact_out[i] == inv16_ref[exact_in[i]]);
            }
        }
    }
    // (2) batch_inv_gf32: random + subfield / imaginary / diagonal / zero / unit edge values.
    const size_t n32 = 4099u;
    std::vector<uint32_t> in32(n32);
    for (size_t i = 0u; i < n32; ++i) {
        uint32_t v = rng.next32();
        switch (i % 11u) {
            case 0u: v = 0u; break;
            case 1u: v = 1u; break;
            case 2u: v &= 0xFFu; break;
            case 3u: v &= 0xFFFFu; break;
            case 4u: v &= 0xFFFF0000u; break;
            case 5u: v = (v & 0xFFFFu) * 0x10001u; break;
            case 6u: v |= 0xFFFFFFFFu; break;
            default: break;
        }
        in32[i] = v;
    }
    std::vector<uint32_t> inv32_ref(n32);
    for (size_t i = 0u; i < n32; ++i) {
        inv32_ref[i] = gf32_inv(in32[i]);
        CHECK(in32[i] == 0u || gf32_mul(in32[i], inv32_ref[i]) == 1u);
    }
    const size_t tails32[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u,
        31u, 32u, 33u, 63u, 64u, 65u, 129u, 4096u, 4098u,
    };
    for (const KernelTable* kt : kernels) {
        for (size_t n : tails32) {
            std::vector<uint32_t> out(n32 + 4u, 0xDEADBEEFu);
            kt->batch_inv_gf32(in32.data() + 1u, out.data() + 2u, n);
            for (size_t i = 0u; i < out.size(); ++i) {
                const uint32_t exp = (i >= 2u && i < 2u + n) ? inv32_ref[i - 1u] : 0xDEADBEEFu;
                CHECK(out[i] == exp);
            }
            std::vector<uint32_t> inplace(in32);
            kt->batch_inv_gf32(inplace.data() + 1u, inplace.data() + 1u, n);
            for (size_t i = 0u; i < n32; ++i) {
                const bool in_range = (i >= 1u && i < 1u + n);
                CHECK(inplace[i] == (in_range ? inv32_ref[i] : in32[i]));
            }
        }
        for (size_t n = 1u; n <= 17u; ++n) {
            auto exact_in = std::make_unique<uint32_t[]>(n);
            auto exact_out = std::make_unique<uint32_t[]>(n);
            for (size_t i = 0u; i < n; ++i) {
                exact_in[i] = ((i & 1u) == 0u) ? 0u : (rng.next32() | 1u);
            }
            kt->batch_inv_gf32(exact_in.get(), exact_out.get(), n);
            for (size_t i = 0u; i < n; ++i) {
                CHECK(exact_out[i] == gf32_inv(exact_in[i]));
            }
        }
    }
    // (3) lch_{fft,ifft}_1d_gf16 == 2-plane fft_gf16 / ifft_gf16 (1-byte rows), log_n = 0..16,
    //     several shifts, unaligned base, canaries; IFFT(FFT(x)) == x.
    const KernelTable& scalar = detail::get_kernels_scalar();
    for (uint32_t log_n = 0u; log_n <= 16u; ++log_n) {
        const size_t n = size_t{1u} << log_n;
        const uint16_t shifts[] = {0u, 1u, 0x00BCu, 0x5A3Cu, 0x8000u, 0xFFFFu, rng.next16()};
        for (uint16_t sh : shifts) {
            std::vector<uint16_t> src(n);
            for (auto& v : src) v = rng.next16();
            std::vector<uint8_t> p0(n), p1(n);
            for (size_t i = 0u; i < n; ++i) {
                p0[i] = static_cast<uint8_t>(src[i]);
                p1[i] = static_cast<uint8_t>(src[i] >> 8u);
            }
            const PlaneSlab slab = make_slab2(p0.data(), p1.data(), 1u);
            scalar.fft_gf16(slab, log_n, sh, 0u, 1u);
            std::vector<uint16_t> fwd_ref(n);
            for (size_t i = 0u; i < n; ++i) fwd_ref[i] = static_cast<uint16_t>(p0[i] | (p1[i] << 8u));
            scalar.ifft_gf16(slab, log_n, sh, 0u, 1u);  // back to src (log_n > 0)
            for (const KernelTable* kt : kernels) {
                std::vector<uint16_t> buf(n + 3u, 0x7E7Eu);
                std::memcpy(buf.data() + 1u, src.data(), n * sizeof(uint16_t));
                kt->lch_fft_1d_gf16(buf.data() + 1u, log_n, sh);
                CHECK(buf[0] == 0x7E7Eu && buf[n + 1u] == 0x7E7Eu && buf[n + 2u] == 0x7E7Eu);
                for (size_t i = 0u; i < n; ++i) {
                    CHECK(buf[1u + i] == (log_n == 0u ? src[i] : fwd_ref[i]));
                }
                kt->lch_ifft_1d_gf16(buf.data() + 1u, log_n, sh);
                CHECK(buf[0] == 0x7E7Eu && buf[n + 1u] == 0x7E7Eu);
                for (size_t i = 0u; i < n; ++i) CHECK(buf[1u + i] == src[i]);
            }
        }
    }
    // log_n > 16 is a no-op.
    for (const KernelTable* kt : kernels) {
        uint16_t tiny[4] = {1u, 2u, 3u, 4u};
        kt->lch_fft_1d_gf16(tiny, 17u, 0u);
        kt->lch_ifft_1d_gf16(tiny, 31u, 0u);
        CHECK(tiny[0] == 1u && tiny[1] == 2u && tiny[2] == 3u && tiny[3] == 4u);
    }
    std::printf("[PASS] test_elementwise_1d_kernels (batch_inv_gf16 all 65536, batch_inv_gf32, "
                "1D LCH-FFT/IFFT log_n 0..16 == fft_gf16)\n");
}

// ============================================================================
// Phase 4B-Kernels: Dispatch Slot Check + Track W-1 / W-2 / W-3 / W-5 Matrix
// ============================================================================

// Compile-time verification that KernelTable stays pure-POD and matches the
// canonical 51-slot manifest (zero silent trailing defaults).
static_assert(kKernelTableSlotCount == 51u, "Expected 51 KernelTable function slots");
static_assert(std::is_standard_layout_v<KernelTable>);
static_assert(std::is_trivially_copyable_v<KernelTable>);
static_assert(detail::verify_kernel_table_manifest());

void verify_phase4b_dispatch_slots(const std::vector<const KernelTable*>& kernels,
                                   bool require_native_simd) {
    const KernelTable& scalar = detail::get_kernels_scalar();
    auto is_allowlisted_scalar_slot = [](IsaLevel isa, const char* slot_name) -> bool {
        if (isa == IsaLevel::Scalar) return true;
        // AVX2_GFNI, AVX512_GFNI, NEON, and NEON_SHA3 bind 0 scalar slots (51/51 native SIMD):
        if (isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Neon) {
            return false;
        }
        // Intentionally scalar-backed 1D slots on non-GFNI x86 backends (SSSE3/AVX128/AVX2/AVX512):
        if (std::strcmp(slot_name, "batch_inv_gf16") == 0 ||
            std::strcmp(slot_name, "batch_inv_gf32") == 0 ||
            std::strcmp(slot_name, "lch_fft_1d_gf16") == 0 ||
            std::strcmp(slot_name, "lch_ifft_1d_gf16") == 0 ||
            std::strcmp(slot_name, "mul_vec_gf32") == 0) {
            return true;
        }
        // Intentionally scalar-backed W-1 slots on x86 128-bit backends (SSSE3/AVX128):
        const bool is_x86_128bit = (isa == IsaLevel::Ssse3 || isa == IsaLevel::Avx128);
        if (is_x86_128bit &&
            (std::strcmp(slot_name, "eval_point_gf8") == 0 ||
             std::strcmp(slot_name, "eval_point_gf16") == 0 ||
             std::strcmp(slot_name, "eval_point_gf32") == 0 ||
             std::strcmp(slot_name, "eval_subcoset_small_gf8") == 0 ||
             std::strcmp(slot_name, "eval_subcoset_small_gf16") == 0 ||
             std::strcmp(slot_name, "eval_subcoset_small_gf32") == 0)) {
            return true;
        }
        return false;
    };

    auto max_scalar_slots_for_isa = [](IsaLevel isa) -> size_t {
        switch (isa) {
        case IsaLevel::Scalar:     return kKernelTableSlotCount;
        case IsaLevel::Ssse3:      return 11u;
        case IsaLevel::Avx128:     return 11u;
        case IsaLevel::Avx2:       return 5u;
        case IsaLevel::Avx512:     return 5u;
        case IsaLevel::Avx2Gfni:   return 0u;
        case IsaLevel::Avx512Gfni: return 0u;
        case IsaLevel::Neon:       return 0u;
        default:                   return 0u;
        }
    };

    for (const KernelTable* kt : kernels) {
        CHECK(kt != nullptr);
        CHECK(kt->name != nullptr);
        size_t checked_slots = 0u;
        size_t scalar_slots = 0u;
#define SERVAL_TEST_CHECK_SLOT(slot)                                                           \
        do {                                                                                   \
            CHECK(kt->slot != nullptr);                                                        \
            ++checked_slots;                                                                   \
            const bool any_scalar = detail::is_any_scalar_table_fn(scalar, kt->slot);          \
            if (any_scalar) {                                                                  \
                CHECK(kt->slot == scalar.slot);                                                \
                ++scalar_slots;                                                                \
            }                                                                                  \
            if (require_native_simd && kt->isa != IsaLevel::Scalar &&                          \
                !is_allowlisted_scalar_slot(kt->isa, #slot)) {                                 \
                CHECK(!any_scalar);                                                            \
            }                                                                                  \
        } while (false);
        SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_TEST_CHECK_SLOT)
#undef SERVAL_TEST_CHECK_SLOT
        CHECK(checked_slots == kKernelTableSlotCount);
        if (require_native_simd) {
            CHECK(scalar_slots <= max_scalar_slots_for_isa(kt->isa));
        }
    }

    // Negative fixture (P1-4): cross-slot scalar substitution (e.g. binding scalar_lch_ifft_1d_gf16
    // into lch_fft_1d_gf16 or scalar.bfly_r2_inv_gf8 into bfly_r2_fwd_gf8) MUST be detected as a
    // scalar entry point and rejected by both consteval and runtime classifiers.
    {
#if !defined(__GNUC__) || defined(__clang__)
#define SERVAL_TEST_BIND_SCALAR_SLOT_CE(slot) , &detail::scalar_##slot
        constexpr KernelTable kFullScalarManifestCe{
            IsaLevel::Scalar, "Scalar" SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_TEST_BIND_SCALAR_SLOT_CE)};
#undef SERVAL_TEST_BIND_SCALAR_SLOT_CE
        static_assert(detail::kernel_table_slots_complete(kFullScalarManifestCe),
                      "Full 51-slot scalar manifest must pass kernel_table_slots_complete");
        static_assert(detail::kernel_table_any_scalar_slot_count(kFullScalarManifestCe) ==
                          kKernelTableSlotCount,
                      "Full 51-slot scalar manifest must count all 51 scalar slots");
        constexpr auto verify_cross_slot_rejected_ce = [](KernelTable base) consteval {
            KernelTable bad_core = base;
            bad_core.bfly_r2_fwd_gf8 = bad_core.bfly_r2_inv_gf8;
            KernelTable bad_ext = base;
            bad_ext.lch_fft_1d_gf16 = bad_ext.lch_ifft_1d_gf16;
            return !detail::kernel_table_slots_complete(bad_core) &&
                   !detail::kernel_table_no_cross_slot_scalar(bad_core) &&
                   !detail::kernel_table_slots_complete(bad_ext) &&
                   !detail::kernel_table_no_cross_slot_scalar(bad_ext);
        };
        static_assert(verify_cross_slot_rejected_ce(kFullScalarManifestCe),
                      "Both core and ext cross-slot scalar substitutions must fail full-table consteval validation");
#endif
        KernelTable mutated = scalar;
        mutated.isa = IsaLevel::Avx2;
        mutated.lch_fft_1d_gf16 = scalar.lch_ifft_1d_gf16;
        mutated.bfly_r2_fwd_gf8 = scalar.bfly_r2_inv_gf8;
        CHECK(detail::is_any_scalar_table_fn(scalar, mutated.lch_fft_1d_gf16));
        CHECK(mutated.lch_fft_1d_gf16 != scalar.lch_fft_1d_gf16);
        CHECK(detail::is_any_scalar_table_fn(scalar, mutated.bfly_r2_fwd_gf8));
        CHECK(mutated.bfly_r2_fwd_gf8 != scalar.bfly_r2_fwd_gf8);
    }

    for (const KernelTable* kt : kernels) {

        if (require_native_simd && kt->isa != IsaLevel::Scalar) {
            // Explicit BUG-08 non-regression checks: EVERY SIMD ISA (including SSSE3, AVX128, NEON)
            // MUST bind native SIMD implementations for all 4 Section 11 row-wise GF32 ops!
            CHECK(kt->scale_rows_gf32 != scalar.scale_rows_gf32);
            CHECK(kt->mul_add_rows_gf32 != scalar.mul_add_rows_gf32);
            CHECK(kt->mac4_rows_gf32 != scalar.mac4_rows_gf32);
            CHECK(kt->mac4_dual_rows_gf32 != scalar.mac4_dual_rows_gf32);
            const bool is_wide_x86 =
                (kt->isa == IsaLevel::Avx2 || kt->isa == IsaLevel::Avx2Gfni ||
                 kt->isa == IsaLevel::Avx512 || kt->isa == IsaLevel::Avx512Gfni);
            if (is_wide_x86) {
                CHECK(kt->eval_point_gf8 != scalar.eval_point_gf8);
                CHECK(kt->eval_point_gf16 != scalar.eval_point_gf16);
                CHECK(kt->eval_point_gf32 != scalar.eval_point_gf32);
                CHECK(kt->eval_subcoset_small_gf8 != scalar.eval_subcoset_small_gf8);
                CHECK(kt->eval_subcoset_small_gf16 != scalar.eval_subcoset_small_gf16);
                CHECK(kt->eval_subcoset_small_gf32 != scalar.eval_subcoset_small_gf32);
            }
            if (kt->isa == IsaLevel::Avx2Gfni || kt->isa == IsaLevel::Avx512Gfni ||
                kt->isa == IsaLevel::Neon) {
                CHECK(kt->mul_vec_gf32 != scalar.mul_vec_gf32);
            }
            if (kt->isa == IsaLevel::Neon) {
                CHECK(kt->batch_inv_gf16 != scalar.batch_inv_gf16);
                CHECK(kt->batch_inv_gf32 != scalar.batch_inv_gf32);
                CHECK(kt->lch_fft_1d_gf16 != scalar.lch_fft_1d_gf16);
                CHECK(kt->lch_ifft_1d_gf16 != scalar.lch_ifft_1d_gf16);
                CHECK(kt->eval_point_gf8 != scalar.eval_point_gf8);
                CHECK(kt->eval_point_gf16 != scalar.eval_point_gf16);
                CHECK(kt->eval_point_gf32 != scalar.eval_point_gf32);
                CHECK(kt->eval_subcoset_small_gf8 != scalar.eval_subcoset_small_gf8);
                CHECK(kt->eval_subcoset_small_gf16 != scalar.eval_subcoset_small_gf16);
                CHECK(kt->eval_subcoset_small_gf32 != scalar.eval_subcoset_small_gf32);
            }
        }
    }
    std::printf("[PASS] verify_phase4b_dispatch_slots (51-slot manifest, require_native_simd=%d)\n",
                require_native_simd ? 1 : 0);
}

void test_w1_eval_point_and_small_subcoset(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x5731503543414E44ull);
    const KernelTable& scalar = detail::get_kernels_scalar();

    // 1. Guard & null-pointer no-op checks (G2: checked before any shift or pointer arithmetic).
    {
        uint8_t guard[64];
        std::memset(guard, 0xA5, sizeof(guard));
        uint8_t expect[64];
        std::memset(expect, 0xA5, sizeof(expect));
        uint8_t src_dummy[64]{};
        uint8_t* dst4[4] = {guard, guard, guard, guard};
        uint8_t* dst4_p3null[4] = {guard, guard, guard, nullptr};
        const PlaneSlab dslab2 = make_slab2(guard, guard, 16u);
        const PlaneSlab dslab2_p1null = make_slab2(guard, nullptr, 16u);
        const PlaneSlab dslab4 = make_slab4(guard, guard, guard, guard, 16u);
        const PlaneSlab dslab4_p3null = make_slab4(guard, guard, guard, nullptr, 16u);
        const ConstPlaneSlab sslab2 = make_const_slab2(src_dummy, src_dummy, 16u);
        const ConstPlaneSlab sslab2_p1null = make_const_slab2(src_dummy, nullptr, 16u);
        const ConstPlaneSlab sslab4 =
            make_const_slab4(src_dummy, src_dummy, src_dummy, src_dummy, 16u);
        const ConstPlaneSlab sslab4_p3null =
            make_const_slab4(src_dummy, src_dummy, src_dummy, nullptr, 16u);
        const ConstPlaneSlab null_slab{};
        const PlaneSlab null_dslab{};
        for (const KernelTable* kt : kernels) {
            kt->eval_point_gf8(nullptr, nullptr, 16u, 4u, 0x33u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf8(guard, nullptr, 16u, 4u, 0x33u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf8(guard, src_dummy, 16u, 9u, 0x33u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf8(guard, src_dummy, 16u, 3u, 0x33u, kEvalNoShortening, 8u, 8u);
            kt->eval_point_gf8(guard, src_dummy, 16u, 3u, 0x33u, kEvalNoShortening, 9u, 8u);
            kt->eval_point_gf16(nullptr, guard, sslab2, 4u, 0x1234u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf16(guard, nullptr, sslab2, 4u, 0x1234u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf16(guard, guard, sslab2_p1null, 4u, 0x1234u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf16(guard, guard, null_slab, 4u, 0x1234u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf16(guard, guard, sslab2, 17u, 0x1234u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf32(nullptr, sslab4, 4u, 0x12345678u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf32(dst4_p3null, sslab4, 4u, 0x12345678u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf32(dst4, sslab4_p3null, 4u, 0x12345678u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf32(dst4, null_slab, 4u, 0x12345678u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf32(dst4, sslab4, 25u, 0x12345678u, kEvalNoShortening, 0u, 8u);
            kt->eval_point_gf32(dst4, sslab4, 4u, 0x12345678u, kEvalNoShortening, 8u, 4u);

            // Out-of-range sub_log_n > 4, sub_log_n > log_n, unaligned sub_offset, sub_offset >= n,
            // plus isolated single-null-plane guards.
            kt->eval_subcoset_small_gf8(guard, 16u, src_dummy, 16u, 6u, 5u, 0u, 0u,
                                        kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf8(guard, 16u, src_dummy, 16u, 2u, 3u, 0u, 0u,
                                        kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf8(guard, 16u, src_dummy, 16u, 4u, 2u, 2u, 0u,
                                        kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf8(guard, 16u, src_dummy, 16u, 4u, 2u, 16u, 0u,
                                        kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf8(guard, 16u, src_dummy, 16u, 32u, 0u, 0u, 0u,
                                        kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf16(dslab2, sslab2, 6u, 5u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf16(dslab2, sslab2, 32u, 1u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf16(null_dslab, sslab2, 4u, 2u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf16(dslab2_p1null, sslab2, 4u, 2u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf16(dslab2, sslab2_p1null, 4u, 2u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf32(dslab4, sslab4, 6u, 5u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf32(dslab4, sslab4, 25u, 2u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf32(dslab4, sslab4, 4u, 2u, 3u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf32(dslab4, null_slab, 4u, 2u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf32(dslab4_p3null, sslab4, 4u, 2u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            kt->eval_subcoset_small_gf32(dslab4, sslab4_p3null, 4u, 2u, 0u, 0u, kEvalNoShortening, 0u, 8u);
            CHECK(std::memcmp(guard, expect, sizeof(guard)) == 0);
        }
    }

    // 2. GF8 eval_point (full Cand 1b + shortened Cand 1d) & eval_subcoset_small (Cand P5 + 1d+P5).
    {
        const size_t lens[] = {1u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 129u, 353u};
        for (uint32_t log_n = 0u; log_n <= 8u; ++log_n) {
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = lens[log_n % (sizeof(lens) / sizeof(lens[0]))];
            const size_t bb = (log_n & 1u) ? size_t{3u} : size_t{0u};
            const size_t stride = bb + L + 11u;
            std::vector<uint8_t> poly(static_cast<size_t>(n) * stride);
            fill_random(poly, rng);

            const uint8_t shifts[] = {uint8_t{0u}, uint8_t{1u}, omega8(static_cast<uint8_t>(log_n * 19u + 7u))};
            for (uint8_t sh : shifts) {
                std::vector<uint8_t> fft_ref = poly;
                if (log_n > 0u) {
                    scalar.fft_gf8(fft_ref.data(), stride, log_n, sh, bb, bb + L);
                }
                const uint32_t pts[] = {0u, (n > 1u) ? 1u : 0u, (n > 3u) ? (n - 1u) : 0u};
                for (uint32_t idx : pts) {
                    const uint8_t x = static_cast<uint8_t>(sh ^ omega8(static_cast<uint8_t>(idx)));
                    for (const KernelTable* kt : kernels) {
                        std::vector<uint8_t> out(stride, 0xE7u);
                        kt->eval_point_gf8(out.data(), poly.data(), stride, log_n, x,
                                           kEvalNoShortening, bb, bb + L);
                        for (size_t b = 0u; b < stride; ++b) {
                            const uint8_t exp = (b >= bb && b < bb + L)
                                                    ? fft_ref[static_cast<size_t>(idx) * stride + b]
                                                    : uint8_t{0xE7u};
                            CHECK(out[b] == exp);
                        }
                    }
                }
                for (uint32_t c = 0u; c <= std::min<uint32_t>(kEvalSmallSubcosetMaxLog, log_n); ++c) {
                    const uint32_t m = uint32_t{1u} << c;
                    const uint32_t sub_off = ((n > m) ? (n - m) : 0u);
                    const size_t dstride = bb + L + 7u;
                    for (const KernelTable* kt : kernels) {
                        // Exact m-row heap allocation (G6: proves 0 writes past row m-1 under ASan).
                        std::unique_ptr<uint8_t[]> exact_dst(new uint8_t[static_cast<size_t>(m) * dstride]);
                        std::memset(exact_dst.get(), 0x5Au, static_cast<size_t>(m) * dstride);
                        kt->eval_subcoset_small_gf8(exact_dst.get(), dstride, poly.data(), stride,
                                                    log_n, c, sub_off, sh, kEvalNoShortening, bb, bb + L);
                        for (uint32_t r = 0u; r < m; ++r) {
                            for (size_t b = 0u; b < dstride; ++b) {
                                const uint8_t exp =
                                    (b >= bb && b < bb + L)
                                        ? fft_ref[static_cast<size_t>(sub_off + r) * stride + b]
                                        : uint8_t{0x5Au};
                                CHECK(exact_dst[static_cast<size_t>(r) * dstride + b] == exp);
                            }
                        }
                    }
                }
            }

            // Cand 1d & gated 1d+P5 for log_n >= 2 (G6: K in {0, h, h+1, h+Q}, q in {0, 1, p-1}, c == q & c == q+1).
            if (log_n >= 2u) {
                const uint32_t p = log_n - 1u;
                const uint32_t h = uint32_t{1u} << p;
                for (uint32_t q = 0u; q < p; ++q) {
                    if (p > 4u && q > 2u && q + 1u < p) continue;
                    const uint32_t q_rows = uint32_t{1u} << q;
                    const uint32_t ks[] = {0u, h, h + 1u, h + q_rows};
                    for (uint32_t k_val : ks) {
                        std::vector<uint8_t> time_buf(static_cast<size_t>(n) * stride, 0u);
                        for (uint32_t r = 0u; r < k_val; ++r) {
                            for (size_t b = bb; b < bb + L; ++b) {
                                time_buf[static_cast<size_t>(r) * stride + b] = rng.next8();
                            }
                        }
                        std::vector<uint8_t> coeffs = time_buf;
                        scalar.ifft_pruned_gf8(coeffs.data(), stride, log_n, 0u, k_val, nullptr,
                                               bb, bb + L);
                        std::vector<uint8_t> poisoned = coeffs;
                        for (uint32_t r = h; r < 2u * h - q_rows; ++r) {
                            std::memset(poisoned.data() + static_cast<size_t>(r) * stride + bb, 0xCC, L);
                        }
                        const uint8_t eval_sh =
                            (log_n < 8u) ? omega8(static_cast<uint8_t>(n)) : uint8_t{0x3Du};
                        std::vector<uint8_t> fft_ref = coeffs;
                        scalar.fft_gf8(fft_ref.data(), stride, log_n, eval_sh, bb, bb + L);
                        // Point eval on systematic (0 -> time_buf[0]), x=1 -> time_buf[1], and
                        // independent FFT-row repair point (all with poisoned middle rows!).
                        for (const KernelTable* kt : kernels) {
                            std::vector<uint8_t> out0(stride, 0x33u);
                            kt->eval_point_gf8(out0.data(), poisoned.data(), stride, log_n, uint8_t{0u},
                                               q, bb, bb + L);
                            for (size_t b = 0u; b < stride; ++b) {
                                const uint8_t exp = (b >= bb && b < bb + L) ? time_buf[b] : uint8_t{0x33u};
                                CHECK(out0[b] == exp);
                            }
                            std::vector<uint8_t> out1(stride, 0x33u);
                            kt->eval_point_gf8(out1.data(), poisoned.data(), stride, log_n, uint8_t{1u},
                                               q, bb, bb + L);
                            for (size_t b = 0u; b < stride; ++b) {
                                const uint8_t exp = (b >= bb && b < bb + L) ? time_buf[stride + b] : uint8_t{0x33u};
                                CHECK(out1[b] == exp);
                            }
                            const uint8_t x_rep = static_cast<uint8_t>(eval_sh ^ omega8(static_cast<uint8_t>(n - 1u)));
                            std::vector<uint8_t> out_r(stride, 0x33u);
                            kt->eval_point_gf8(out_r.data(), poisoned.data(), stride, log_n, x_rep,
                                               q, bb, bb + L);
                            for (size_t b = 0u; b < stride; ++b) {
                                const uint8_t exp = (b >= bb && b < bb + L)
                                                        ? fft_ref[static_cast<size_t>(n - 1u) * stride + b]
                                                        : uint8_t{0x33u};
                                CHECK(out_r[b] == exp);
                            }
                        }
                        // Gated 1d+P5: c in {0, q, q+1} (c <= q uses poisoned middle rows; c > q falls back!).
                        const uint32_t cs[] = {0u, q, q + 1u};
                        for (uint32_t c : cs) {
                            if (c > kEvalSmallSubcosetMaxLog || c > log_n) continue;
                            const uint32_t m = uint32_t{1u} << c;
                            const uint32_t sub_off = (n > m) ? m : 0u;
                            const uint8_t* use_src = (c <= q) ? poisoned.data() : coeffs.data();
                            for (const KernelTable* kt : kernels) {
                                std::unique_ptr<uint8_t[]> dst(
                                    new uint8_t[static_cast<size_t>(m) * stride]);
                                std::memset(dst.get(), 0x77, static_cast<size_t>(m) * stride);
                                kt->eval_subcoset_small_gf8(dst.get(), stride, use_src, stride,
                                                            log_n, c, sub_off, eval_sh, q, bb, bb + L);
                                for (uint32_t r = 0u; r < m; ++r) {
                                    for (size_t b = 0u; b < stride; ++b) {
                                        const uint8_t exp =
                                            (b >= bb && b < bb + L)
                                                ? fft_ref[static_cast<size_t>(sub_off + r) * stride + b]
                                                : uint8_t{0x77u};
                                        CHECK(dst[static_cast<size_t>(r) * stride + b] == exp);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. GF16 eval_point & eval_subcoset_small (incl. Cand 1d K=1025/8193, c==q vs c==q+1, warm epoch_dual_ +L).
    {
        const uint32_t dims16[] = {0u, 1u, 2u, 3u, 4u, 5u, 8u, 9u, 11u, 14u};
        const size_t lens16[] = {1u, 15u, 16u, 17u, 31u, 32u, 33u, 64u, 65u, 129u};
        for (size_t di = 0u; di < sizeof(dims16) / sizeof(dims16[0]); ++di) {
            const uint32_t log_n = dims16[di];
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = (log_n >= 11u) ? size_t{65u} : lens16[di];
            const size_t bb = (di & 1u) ? size_t{5u} : size_t{0u};
            const size_t stride = bb + L + 9u;
            std::vector<uint8_t> p0(static_cast<size_t>(n) * stride);
            std::vector<uint8_t> p1(static_cast<size_t>(n) * stride);
            fill_random(p0, rng);
            fill_random(p1, rng);
            const ConstPlaneSlab csrc = make_const_slab2(p0.data(), p1.data(), stride);

            const uint16_t sh = (log_n < 16u)
                                    ? static_cast<uint16_t>(omega16(static_cast<uint16_t>(n)) ^ 0x3A00u)
                                    : uint16_t{0xA5C3u};
            std::vector<uint8_t> r0 = p0;
            std::vector<uint8_t> r1 = p1;
            if (log_n > 0u) {
                scalar.fft_gf16(make_slab2(r0.data(), r1.data(), stride), log_n, sh, bb, bb + L);
            }
            const uint32_t idx = (n > 5u) ? (n - 3u) : 0u;
            const uint16_t x = static_cast<uint16_t>(sh ^ omega16(static_cast<uint16_t>(idx)));
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> d0(stride, 0xD1u), d1(stride, 0xD2u);
                kt->eval_point_gf16(d0.data(), d1.data(), csrc, log_n, x, kEvalNoShortening, bb, bb + L);
                for (size_t b = 0u; b < stride; ++b) {
                    const uint8_t e0 = (b >= bb && b < bb + L) ? r0[static_cast<size_t>(idx) * stride + b] : uint8_t{0xD1u};
                    const uint8_t e1 = (b >= bb && b < bb + L) ? r1[static_cast<size_t>(idx) * stride + b] : uint8_t{0xD2u};
                    CHECK(d0[b] == e0 && d1[b] == e1);
                }
            }
            for (uint32_t c = 0u; c <= std::min<uint32_t>(kEvalSmallSubcosetMaxLog, log_n); ++c) {
                if (log_n >= 11u && c != 0u && c != 4u) continue;
                const uint32_t m = uint32_t{1u} << c;
                const uint32_t sub_off = (n > m) ? (n - m) : 0u;
                for (const KernelTable* kt : kernels) {
                    std::unique_ptr<uint8_t[]> d0(new uint8_t[static_cast<size_t>(m) * stride]);
                    std::unique_ptr<uint8_t[]> d1(new uint8_t[static_cast<size_t>(m) * stride]);
                    std::memset(d0.get(), 0x41, static_cast<size_t>(m) * stride);
                    std::memset(d1.get(), 0x42, static_cast<size_t>(m) * stride);
                    kt->eval_subcoset_small_gf16(make_slab2(d0.get(), d1.get(), stride), csrc,
                                                 log_n, c, sub_off, sh, kEvalNoShortening, bb, bb + L);
                    for (uint32_t row = 0u; row < m; ++row) {
                        for (size_t b = 0u; b < stride; ++b) {
                            const uint8_t e0 =
                                (b >= bb && b < bb + L) ? r0[static_cast<size_t>(sub_off + row) * stride + b] : uint8_t{0x41u};
                            const uint8_t e1 =
                                (b >= bb && b < bb + L) ? r1[static_cast<size_t>(sub_off + row) * stride + b] : uint8_t{0x42u};
                            CHECK(d0[static_cast<size_t>(row) * stride + b] == e0);
                            CHECK(d1[static_cast<size_t>(row) * stride + b] == e1);
                        }
                    }
                }
            }

            // Cand 1d & gated 1d+P5 (G6: K in {0, h, h+1, h+Q}, direct eval_point_gf16 vs FFT oracle,
            // K=1025 @ log_n=11, K=8193 @ log_n=14, q in {0, 1, 2}).
            if (log_n == 2u || log_n == 3u || log_n == 5u || log_n == 11u || log_n == 14u) {
                const uint32_t p = log_n - 1u;
                const uint32_t h = uint32_t{1u} << p;
                const uint32_t qs[] = {0u, 1u, 2u};
                for (uint32_t q : qs) {
                    if (q >= p) continue;
                    const uint32_t q_rows = uint32_t{1u} << q;
                    std::vector<uint32_t> ks;
                    if (log_n <= 5u) {
                        ks = {0u, h, h + 1u, h + q_rows};
                    } else {
                        ks = {(q == 0u) ? 0u : h, (q == 0u) ? (h + 1u) : (h + q_rows)};
                    }
                    for (uint32_t k_val : ks) {
                        std::vector<uint8_t> t0(static_cast<size_t>(n) * stride, 0u);
                        std::vector<uint8_t> t1(static_cast<size_t>(n) * stride, 0u);
                        for (uint32_t row = 0u; row < k_val; ++row) {
                            for (size_t b = bb; b < bb + L; ++b) {
                                t0[static_cast<size_t>(row) * stride + b] = rng.next8();
                                t1[static_cast<size_t>(row) * stride + b] = rng.next8();
                            }
                        }
                        std::vector<uint8_t> c0 = t0, c1 = t1;
                        scalar.ifft_pruned_gf16(make_slab2(c0.data(), c1.data(), stride), log_n, 0u,
                                                k_val, nullptr, bb, bb + L);
                        std::vector<uint8_t> po0 = c0, po1 = c1;
                        for (uint32_t row = h; row < 2u * h - q_rows; ++row) {
                            std::memset(po0.data() + static_cast<size_t>(row) * stride + bb, 0xCC, L);
                            std::memset(po1.data() + static_cast<size_t>(row) * stride + bb, 0xCC, L);
                        }
                        const ConstPlaneSlab clean_s = make_const_slab2(c0.data(), c1.data(), stride);
                        const ConstPlaneSlab pois_s = make_const_slab2(po0.data(), po1.data(), stride);
                        const uint16_t eval_sh = omega16(static_cast<uint16_t>(n));
                        std::vector<uint8_t> ref_f0 = c0, ref_f1 = c1;
                        scalar.fft_gf16(make_slab2(ref_f0.data(), ref_f1.data(), stride), log_n, eval_sh,
                                        bb, bb + L);
                        // Direct shortened eval_point_gf16 vs independent FFT-row & systematic-0 oracle!
                        const uint32_t rep_idx = n - 1u;
                        const uint16_t x_rep =
                            static_cast<uint16_t>(eval_sh ^ omega16(static_cast<uint16_t>(rep_idx)));
                        for (const KernelTable* kt : kernels) {
                            std::vector<uint8_t> pd0(stride, 0x71u), pd1(stride, 0x72u);
                            kt->eval_point_gf16(pd0.data(), pd1.data(), pois_s, log_n, x_rep, q, bb, bb + L);
                            for (size_t b = 0u; b < stride; ++b) {
                                const uint8_t e0 = (b >= bb && b < bb + L)
                                                       ? ref_f0[static_cast<size_t>(rep_idx) * stride + b]
                                                       : uint8_t{0x71u};
                                const uint8_t e1 = (b >= bb && b < bb + L)
                                                       ? ref_f1[static_cast<size_t>(rep_idx) * stride + b]
                                                       : uint8_t{0x72u};
                                CHECK(pd0[b] == e0 && pd1[b] == e1);
                            }
                            std::vector<uint8_t> z0(stride, 0x73u), z1(stride, 0x74u);
                            kt->eval_point_gf16(z0.data(), z1.data(), pois_s, log_n, uint16_t{0u}, q, bb, bb + L);
                            for (size_t b = 0u; b < stride; ++b) {
                                const uint8_t e0 = (b >= bb && b < bb + L) ? t0[b] : uint8_t{0x73u};
                                const uint8_t e1 = (b >= bb && b < bb + L) ? t1[b] : uint8_t{0x74u};
                                CHECK(z0[b] == e0 && z1[b] == e1);
                            }
                        }
                        for (uint32_t c : {uint32_t{0u}, q, q + 1u}) {
                            if (c > kEvalSmallSubcosetMaxLog || c > log_n) continue;
                            const uint32_t m = uint32_t{1u} << c;
                            const uint32_t sub_off = (n > m) ? m : 0u;
                            const ConstPlaneSlab use_s = (c <= q) ? pois_s : clean_s;
                            for (const KernelTable* kt : kernels) {
                                std::unique_ptr<uint8_t[]> d0(new uint8_t[static_cast<size_t>(m) * stride]);
                                std::unique_ptr<uint8_t[]> d1(new uint8_t[static_cast<size_t>(m) * stride]);
                                std::memset(d0.get(), 0x61, static_cast<size_t>(m) * stride);
                                std::memset(d1.get(), 0x62, static_cast<size_t>(m) * stride);
                                kt->eval_subcoset_small_gf16(make_slab2(d0.get(), d1.get(), stride),
                                                             use_s, log_n, c, sub_off, eval_sh, q,
                                                             bb, bb + L);
                                for (uint32_t row = 0u; row < m; ++row) {
                                    for (size_t b = 0u; b < stride; ++b) {
                                        const uint8_t e0 =
                                            (b >= bb && b < bb + L) ? ref_f0[static_cast<size_t>(sub_off + row) * stride + b] : uint8_t{0x61u};
                                        const uint8_t e1 =
                                            (b >= bb && b < bb + L) ? ref_f1[static_cast<size_t>(sub_off + row) * stride + b] : uint8_t{0x62u};
                                        CHECK(d0[static_cast<size_t>(row) * stride + b] == e0);
                                        CHECK(d1[static_cast<size_t>(row) * stride + b] == e1);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Warm epoch_dual_ unaligned +L (L = 353 odd) split with dst.row_stride != src.row_stride.
        const uint32_t log_e = 6u;
        const uint32_t n_e = uint32_t{1u} << log_e;
        const size_t L_odd = 353u;
        const size_t dual_stride = 768u;
        const size_t cache_stride = 384u;
        std::vector<uint8_t> ed0(static_cast<size_t>(n_e) * dual_stride);
        std::vector<uint8_t> ed1(static_cast<size_t>(n_e) * dual_stride);
        fill_random(ed0, rng);
        fill_random(ed1, rng);
        const uint16_t sh16 = 0x5B21u;
        std::vector<uint8_t> ref_d0 = ed0, ref_d1 = ed1;
        scalar.fft_gf16(make_slab2(ref_d0.data(), ref_d1.data(), dual_stride), log_e, sh16,
                        0u, 2u * L_odd);
        for (uint32_t c : {uint32_t{0u}, uint32_t{4u}}) {
            const uint32_t m = uint32_t{1u} << c;
            const uint32_t sub_off = 16u;
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> cp0(static_cast<size_t>(m) * cache_stride, 0x91u);
                std::vector<uint8_t> cp1(static_cast<size_t>(m) * cache_stride, 0x92u);
                std::vector<uint8_t> cp2(static_cast<size_t>(m) * cache_stride, 0x93u);
                std::vector<uint8_t> cp3(static_cast<size_t>(m) * cache_stride, 0x94u);
                kt->eval_subcoset_small_gf16(make_slab2(cp0.data(), cp1.data(), cache_stride),
                                             make_const_slab2(ed0.data(), ed1.data(), dual_stride),
                                             log_e, c, sub_off, sh16, kEvalNoShortening, 0u, L_odd);
                kt->eval_subcoset_small_gf16(
                    make_slab2(cp2.data(), cp3.data(), cache_stride),
                    make_const_slab2(ed0.data() + L_odd, ed1.data() + L_odd, dual_stride),
                    log_e, c, sub_off, sh16, kEvalNoShortening, 0u, L_odd);
                for (uint32_t row = 0u; row < m; ++row) {
                    const size_t croff = static_cast<size_t>(row) * cache_stride;
                    const size_t droff = static_cast<size_t>(sub_off + row) * dual_stride;
                    CHECK(std::memcmp(cp0.data() + croff, ref_d0.data() + droff, L_odd) == 0);
                    CHECK(std::memcmp(cp1.data() + croff, ref_d1.data() + droff, L_odd) == 0);
                    CHECK(std::memcmp(cp2.data() + croff, ref_d0.data() + droff + L_odd, L_odd) == 0);
                    CHECK(std::memcmp(cp3.data() + croff, ref_d1.data() + droff + L_odd, L_odd) == 0);
                    for (size_t b = L_odd; b < cache_stride; ++b) {
                        CHECK(cp0[croff + b] == 0x91u && cp1[croff + b] == 0x92u &&
                              cp2[croff + b] == 0x93u && cp3[croff + b] == 0x94u);
                    }
                }
            }
        }
    }

    // 4. GF32 eval_point & eval_subcoset_small (incl. K=16385 c_log=4 > q=0 trap + log_n=17 s>=16 collapse!).
    {
        const uint32_t dims32[] = {0u, 1u, 2u, 3u, 4u, 5u, 9u, 15u, 17u};
        for (uint32_t log_n : dims32) {
            const uint32_t n = uint32_t{1u} << log_n;
            const size_t L = (log_n >= 15u) ? size_t{17u} : ((log_n == 9u) ? size_t{65u} : size_t{33u});
            const size_t bb = (log_n & 1u) ? size_t{3u} : size_t{0u};
            const size_t stride = bb + L + 7u;
            std::vector<uint8_t> p[4];
            for (int q = 0; q < 4; ++q) {
                p[q].resize(static_cast<size_t>(n) * stride);
                fill_random(p[q], rng);
            }
            const ConstPlaneSlab csrc =
                make_const_slab4(p[0].data(), p[1].data(), p[2].data(), p[3].data(), stride);
            const uint32_t sh = (log_n >= 15u) ? 0x13579BDFu : 0x0013A75Cu;
            // For log_n <= 15 check against full fft_gf32; for log_n == 17 check against fft_subcoset_gf32.
            if (log_n <= 15u) {
                std::vector<uint8_t> ref[4] = {p[0], p[1], p[2], p[3]};
                if (log_n > 0u) {
                    scalar.fft_gf32(make_slab4(ref[0].data(), ref[1].data(), ref[2].data(),
                                               ref[3].data(), stride),
                                    log_n, sh, bb, bb + L);
                }
                const uint32_t idx = (n > 7u) ? (n - 5u) : 0u;
                const uint32_t x = sh ^ omega32(idx);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> d[4];
                    uint8_t* dp[4];
                    for (int q = 0; q < 4; ++q) {
                        d[q].assign(stride, static_cast<uint8_t>(0xB0u + q));
                        dp[q] = d[q].data();
                    }
                    kt->eval_point_gf32(dp, csrc, log_n, x, kEvalNoShortening, bb, bb + L);
                    for (int q = 0; q < 4; ++q) {
                        for (size_t b = 0u; b < stride; ++b) {
                            const uint8_t exp = (b >= bb && b < bb + L)
                                                    ? ref[q][static_cast<size_t>(idx) * stride + b]
                                                    : static_cast<uint8_t>(0xB0u + q);
                            CHECK(d[q][b] == exp);
                        }
                    }
                }
                // Subcoset checks (c = 0..4 for small dims, c = 0, 4 for log_n = 15).
                for (uint32_t c = 0u; c <= std::min<uint32_t>(kEvalSmallSubcosetMaxLog, log_n); ++c) {
                    if (log_n >= 9u && c != 0u && c != 4u) continue;
                    const uint32_t m = uint32_t{1u} << c;
                    const uint32_t sub_off = (n > m) ? (n - m) : 0u;
                    for (const KernelTable* kt : kernels) {
                        std::unique_ptr<uint8_t[]> d[4];
                        for (int q = 0; q < 4; ++q) {
                            d[q].reset(new uint8_t[static_cast<size_t>(m) * stride]);
                            std::memset(d[q].get(), 0xC0 + q, static_cast<size_t>(m) * stride);
                        }
                        kt->eval_subcoset_small_gf32(
                            make_slab4(d[0].get(), d[1].get(), d[2].get(), d[3].get(), stride),
                            csrc, log_n, c, sub_off, sh, kEvalNoShortening, bb, bb + L);
                        for (uint32_t row = 0u; row < m; ++row) {
                            for (int q = 0; q < 4; ++q) {
                                for (size_t b = 0u; b < stride; ++b) {
                                    const uint8_t exp =
                                        (b >= bb && b < bb + L)
                                            ? ref[q][static_cast<size_t>(sub_off + row) * stride + b]
                                            : static_cast<uint8_t>(0xC0u + q);
                                    CHECK(d[q][static_cast<size_t>(row) * stride + b] == exp);
                                }
                            }
                        }
                    }
                }
            } else {
                // log_n == 17 (131,072 rows, hits s >= 16 GF16 subfield collapse!).
                const uint32_t sub_off = 32768u;
                std::vector<uint8_t> sc_ref[4];
                for (int q = 0; q < 4; ++q) sc_ref[q].resize(static_cast<size_t>(n >> 1u) * stride);
                scalar.fft_subcoset_gf32(
                    make_slab4(sc_ref[0].data(), sc_ref[1].data(), sc_ref[2].data(), sc_ref[3].data(), stride),
                    csrc, log_n, 4u, sub_off, sh, bb, bb + L);
                const uint32_t x = sh ^ omega32(sub_off + 7u);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> dp_buf[4];
                    uint8_t* dp[4];
                    for (int q = 0; q < 4; ++q) {
                        dp_buf[q].assign(stride, 0x3Eu);
                        dp[q] = dp_buf[q].data();
                    }
                    kt->eval_point_gf32(dp, csrc, log_n, x, kEvalNoShortening, bb, bb + L);
                    for (int q = 0; q < 4; ++q) {
                        for (size_t b = 0u; b < stride; ++b) {
                            const uint8_t exp = (b >= bb && b < bb + L)
                                                    ? sc_ref[q][size_t{7u} * stride + b]
                                                    : uint8_t{0x3Eu};
                            CHECK(dp_buf[q][b] == exp);
                        }
                    }
                    std::unique_ptr<uint8_t[]> ds[4];
                    for (int q = 0; q < 4; ++q) {
                        ds[q].reset(new uint8_t[size_t{16u} * stride]);
                        std::memset(ds[q].get(), 0x4Fu, size_t{16u} * stride);
                    }
                    kt->eval_subcoset_small_gf32(
                        make_slab4(ds[0].get(), ds[1].get(), ds[2].get(), ds[3].get(), stride),
                        csrc, log_n, 4u, sub_off, sh, kEvalNoShortening, bb, bb + L);
                    for (uint32_t row = 0u; row < 16u; ++row) {
                        for (int q = 0; q < 4; ++q) {
                            for (size_t b = 0u; b < stride; ++b) {
                                const uint8_t exp = (b >= bb && b < bb + L)
                                                        ? sc_ref[q][static_cast<size_t>(row) * stride + b]
                                                        : uint8_t{0x4Fu};
                                CHECK(ds[q][static_cast<size_t>(row) * stride + b] == exp);
                            }
                        }
                    }
                }
            }

            // Explicit Cand 1d & K=16385 (q=0, sub_log_n=4 > q) guardrail witness + log_n=17 Cand 1d!
            // G6: direct eval_point_gf32 vs FFT oracle, K in {0, h, h+1, h+Q}, q in {0, 1, 2, p-1}, c = q + 1!
            if (log_n == 5u || log_n == 15u || log_n == 17u) {
                const uint32_t p_dim = log_n - 1u;
                const uint32_t h = uint32_t{1u} << p_dim;
                std::vector<uint32_t> qs = {0u, 1u, 2u, p_dim - 1u};
                for (uint32_t q_dim : qs) {
                    const uint32_t q_rows = uint32_t{1u} << q_dim;
                    std::vector<uint32_t> ks;
                    if (log_n == 5u) {
                        ks = {0u, h, h + 1u, h + q_rows};
                    } else if (log_n == 15u && q_dim == 0u) {
                        ks = {0u, h, h + 1u};
                    } else {
                        ks = {(q_dim == 0u) ? (h + 1u) : (h + q_rows)};
                    }
                    for (uint32_t k_val : ks) {
                        std::vector<uint8_t> t_buf[4];
                        for (int q = 0; q < 4; ++q) {
                            t_buf[q].assign(static_cast<size_t>(n) * stride, 0u);
                            for (uint32_t row = 0u; row < k_val; ++row) {
                                for (size_t b = bb; b < bb + L; ++b) {
                                    t_buf[q][static_cast<size_t>(row) * stride + b] = rng.next8();
                                }
                            }
                        }
                        std::vector<uint8_t> c_buf[4] = {t_buf[0], t_buf[1], t_buf[2], t_buf[3]};
                        scalar.ifft_pruned_gf32(
                            make_slab4(c_buf[0].data(), c_buf[1].data(), c_buf[2].data(), c_buf[3].data(), stride),
                            log_n, 0u, k_val, nullptr, bb, bb + L);
                        std::vector<uint8_t> po[4] = {c_buf[0], c_buf[1], c_buf[2], c_buf[3]};
                        for (uint32_t row = h; row < 2u * h - q_rows; ++row) {
                            for (int q = 0; q < 4; ++q) {
                                std::memset(po[q].data() + static_cast<size_t>(row) * stride + bb, 0xCC, L);
                            }
                        }
                        const ConstPlaneSlab clean4 = make_const_slab4(
                            c_buf[0].data(), c_buf[1].data(), c_buf[2].data(), c_buf[3].data(), stride);
                        const ConstPlaneSlab pois4 =
                            make_const_slab4(po[0].data(), po[1].data(), po[2].data(), po[3].data(), stride);
                        const uint32_t eval_sh = omega32(n) ^ 0x24680000u;
                        const uint32_t sub_off = 16u;
                        std::vector<uint8_t> sc_ref[4];
                        for (int q = 0; q < 4; ++q) sc_ref[q].resize(static_cast<size_t>(n >> 1u) * stride);
                        scalar.fft_subcoset_gf32(
                            make_slab4(sc_ref[0].data(), sc_ref[1].data(), sc_ref[2].data(), sc_ref[3].data(), stride),
                            clean4, log_n, 4u, sub_off, eval_sh, bb, bb + L);
                        // Direct shortened eval_point_gf32 vs independent fft_subcoset row-5 & x=0 oracle!
                        const uint32_t x_pt = eval_sh ^ omega32(sub_off + 5u);
                        for (const KernelTable* kt : kernels) {
                            std::vector<uint8_t> pd_buf[4], z_buf[4];
                            uint8_t* pd[4];
                            uint8_t* pz[4];
                            for (int q = 0; q < 4; ++q) {
                                pd_buf[q].assign(stride, static_cast<uint8_t>(0x80u + q));
                                z_buf[q].assign(stride, static_cast<uint8_t>(0x84u + q));
                                pd[q] = pd_buf[q].data();
                                pz[q] = z_buf[q].data();
                            }
                            kt->eval_point_gf32(pd, pois4, log_n, x_pt, q_dim, bb, bb + L);
                            kt->eval_point_gf32(pz, pois4, log_n, 0u, q_dim, bb, bb + L);
                            for (int q = 0; q < 4; ++q) {
                                for (size_t b = 0u; b < stride; ++b) {
                                    const uint8_t ep = (b >= bb && b < bb + L)
                                                           ? sc_ref[q][size_t{5u} * stride + b]
                                                           : static_cast<uint8_t>(0x80u + q);
                                    const uint8_t ez = (b >= bb && b < bb + L)
                                                           ? t_buf[q][b]
                                                           : static_cast<uint8_t>(0x84u + q);
                                    CHECK(pd_buf[q][b] == ep && z_buf[q][b] == ez);
                                }
                            }
                        }
                        for (uint32_t c : {uint32_t{0u}, q_dim, q_dim + 1u, uint32_t{4u}}) {
                            if (c > kEvalSmallSubcosetMaxLog || c > log_n) continue;
                            const uint32_t m = uint32_t{1u} << c;
                            const ConstPlaneSlab use4 = (c <= q_dim) ? pois4 : clean4;
                            for (const KernelTable* kt : kernels) {
                                std::unique_ptr<uint8_t[]> ds[4];
                                for (int q = 0; q < 4; ++q) {
                                    ds[q].reset(new uint8_t[static_cast<size_t>(m) * stride]);
                                    std::memset(ds[q].get(), 0x55, static_cast<size_t>(m) * stride);
                                }
                                kt->eval_subcoset_small_gf32(
                                    make_slab4(ds[0].get(), ds[1].get(), ds[2].get(), ds[3].get(), stride),
                                    use4, log_n, c, sub_off, eval_sh, q_dim, bb, bb + L);
                                for (uint32_t row = 0u; row < m; ++row) {
                                    for (int q = 0; q < 4; ++q) {
                                        for (size_t b = 0u; b < stride; ++b) {
                                            const uint8_t exp =
                                                (b >= bb && b < bb + L)
                                                    ? sc_ref[q][static_cast<size_t>(row) * stride + b]
                                                    : uint8_t{0x55u};
                                            CHECK(ds[q][static_cast<size_t>(row) * stride + b] == exp);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5. Differential c > q full-fallback proof (GF8/GF16/GF32): two full polynomials differing
        //    ONLY in a middle row r_mid in [h, 2h - Q) MUST yield distinct outputs matching their
        //    respective full fft_subcoset oracles when called with c = q + 1 and shortened_log_q = q.
        {
            const uint32_t log_n = 5u;
            const uint32_t n = 32u;
            const uint32_t q_dim = 1u;
            const uint32_t c_dim = 2u;  // c == q + 1 > q
            const uint32_t m = 4u;
            const uint32_t r_mid = 17u;  // strictly inside [h=16, 2h-Q=30)
            const uint32_t sub_off = 4u;
            const size_t L = 33u;
            const size_t stride = 40u;

            // GF8
            {
                std::vector<uint8_t> pa(n * stride), pb;
                fill_random(pa, rng);
                pb = pa;
                for (size_t b = 0u; b < L; ++b) pb[r_mid * stride + b] ^= 0xFFu;
                std::vector<uint8_t> ra((n >> 1u) * stride), rb((n >> 1u) * stride);
                scalar.fft_subcoset_gf8(ra.data(), stride, pa.data(), stride, log_n, c_dim, sub_off, 0xA5u, 0u, L);
                scalar.fft_subcoset_gf8(rb.data(), stride, pb.data(), stride, log_n, c_dim, sub_off, 0xA5u, 0u, L);
                CHECK(std::memcmp(ra.data(), rb.data(), m * stride) != 0);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> oa(m * stride, 0u), ob(m * stride, 0u);
                    kt->eval_subcoset_small_gf8(oa.data(), stride, pa.data(), stride, log_n, c_dim, sub_off, 0xA5u, q_dim, 0u, L);
                    kt->eval_subcoset_small_gf8(ob.data(), stride, pb.data(), stride, log_n, c_dim, sub_off, 0xA5u, q_dim, 0u, L);
                    for (uint32_t r = 0u; r < m; ++r) {
                        CHECK(std::memcmp(oa.data() + r * stride, ra.data() + r * stride, L) == 0);
                        CHECK(std::memcmp(ob.data() + r * stride, rb.data() + r * stride, L) == 0);
                    }
                    CHECK(oa != ob);
                }
            }
            // GF16
            {
                std::vector<uint8_t> pa0(n * stride), pa1(n * stride);
                fill_random(pa0, rng);
                fill_random(pa1, rng);
                std::vector<uint8_t> pb0 = pa0, pb1 = pa1;
                for (size_t b = 0u; b < L; ++b) pb0[r_mid * stride + b] ^= 0xFFu;
                std::vector<uint8_t> ra0((n >> 1u) * stride), ra1((n >> 1u) * stride);
                std::vector<uint8_t> rb0((n >> 1u) * stride), rb1((n >> 1u) * stride);
                scalar.fft_subcoset_gf16(make_slab2(ra0.data(), ra1.data(), stride),
                                         make_const_slab2(pa0.data(), pa1.data(), stride),
                                         log_n, c_dim, sub_off, 0x5A3Cu, 0u, L);
                scalar.fft_subcoset_gf16(make_slab2(rb0.data(), rb1.data(), stride),
                                         make_const_slab2(pb0.data(), pb1.data(), stride),
                                         log_n, c_dim, sub_off, 0x5A3Cu, 0u, L);
                CHECK(std::memcmp(ra0.data(), rb0.data(), m * stride) != 0 ||
                      std::memcmp(ra1.data(), rb1.data(), m * stride) != 0);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> oa0(m * stride, 0u), oa1(m * stride, 0u);
                    std::vector<uint8_t> ob0(m * stride, 0u), ob1(m * stride, 0u);
                    kt->eval_subcoset_small_gf16(make_slab2(oa0.data(), oa1.data(), stride),
                                                 make_const_slab2(pa0.data(), pa1.data(), stride),
                                                 log_n, c_dim, sub_off, 0x5A3Cu, q_dim, 0u, L);
                    kt->eval_subcoset_small_gf16(make_slab2(ob0.data(), ob1.data(), stride),
                                                 make_const_slab2(pb0.data(), pb1.data(), stride),
                                                 log_n, c_dim, sub_off, 0x5A3Cu, q_dim, 0u, L);
                    for (uint32_t r = 0u; r < m; ++r) {
                        CHECK(std::memcmp(oa0.data() + r * stride, ra0.data() + r * stride, L) == 0);
                        CHECK(std::memcmp(oa1.data() + r * stride, ra1.data() + r * stride, L) == 0);
                        CHECK(std::memcmp(ob0.data() + r * stride, rb0.data() + r * stride, L) == 0);
                        CHECK(std::memcmp(ob1.data() + r * stride, rb1.data() + r * stride, L) == 0);
                    }
                    CHECK(oa0 != ob0 || oa1 != ob1);
                }
            }
            // GF32
            {
                std::vector<uint8_t> pa[4], pb[4];
                for (int q = 0; q < 4; ++q) { pa[q].resize(n * stride); fill_random(pa[q], rng); pb[q] = pa[q]; }
                for (size_t b = 0u; b < L; ++b) pb[0][r_mid * stride + b] ^= 0xFFu;
                std::vector<uint8_t> ra[4], rb[4];
                for (int q = 0; q < 4; ++q) { ra[q].resize((n >> 1u) * stride); rb[q].resize((n >> 1u) * stride); }
                scalar.fft_subcoset_gf32(make_slab4(ra[0].data(), ra[1].data(), ra[2].data(), ra[3].data(), stride),
                                         make_const_slab4(pa[0].data(), pa[1].data(), pa[2].data(), pa[3].data(), stride),
                                         log_n, c_dim, sub_off, 0x13579BDFu, 0u, L);
                scalar.fft_subcoset_gf32(make_slab4(rb[0].data(), rb[1].data(), rb[2].data(), rb[3].data(), stride),
                                         make_const_slab4(pb[0].data(), pb[1].data(), pb[2].data(), pb[3].data(), stride),
                                         log_n, c_dim, sub_off, 0x13579BDFu, 0u, L);
                bool diff_ref = false;
                for (int q = 0; q < 4; ++q) if (std::memcmp(ra[q].data(), rb[q].data(), m * stride) != 0) diff_ref = true;
                CHECK(diff_ref);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> oa[4], ob[4];
                    for (int q = 0; q < 4; ++q) { oa[q].assign(m * stride, 0u); ob[q].assign(m * stride, 0u); }
                    kt->eval_subcoset_small_gf32(make_slab4(oa[0].data(), oa[1].data(), oa[2].data(), oa[3].data(), stride),
                                                 make_const_slab4(pa[0].data(), pa[1].data(), pa[2].data(), pa[3].data(), stride),
                                                 log_n, c_dim, sub_off, 0x13579BDFu, q_dim, 0u, L);
                    kt->eval_subcoset_small_gf32(make_slab4(ob[0].data(), ob[1].data(), ob[2].data(), ob[3].data(), stride),
                                                 make_const_slab4(pb[0].data(), pb[1].data(), pb[2].data(), pb[3].data(), stride),
                                                 log_n, c_dim, sub_off, 0x13579BDFu, q_dim, 0u, L);
                    bool diff_out = false;
                    for (int q = 0; q < 4; ++q) {
                        for (uint32_t r = 0u; r < m; ++r) {
                            CHECK(std::memcmp(oa[q].data() + r * stride, ra[q].data() + r * stride, L) == 0);
                            CHECK(std::memcmp(ob[q].data() + r * stride, rb[q].data() + r * stride, L) == 0);
                        }
                        if (oa[q] != ob[q]) diff_out = true;
                    }
                    CHECK(diff_out);
                }
            }
        }
    }

    std::printf("[PASS] test_w1_eval_point_and_small_subcoset (GF8/16/32 Cand 1b + 1d + P5 + 1d+P5 + epoch_dual)\n");
}

void test_w2_sparse_and_decoupling_kernels(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x5732535041525345ull);
    const KernelTable& scalar = detail::get_kernels_scalar();

    // 1. mul_vec_gf32: exact-sized heap allocations (`new uint32_t[n]`) for EVERY n = 1..65
    //    (all rem = 1..63!) + 127/128/129/513/1025 + n = 0 + all 5 alias modes (ASan/UBSan P0-2 gate!).
    {
        std::vector<size_t> ns;
        for (size_t n = 1u; n <= 65u; ++n) ns.push_back(n);
        ns.push_back(127u);
        ns.push_back(128u);
        ns.push_back(129u);
        ns.push_back(513u);
        ns.push_back(1025u);
        for (const KernelTable* kt : kernels) {
            kt->mul_vec_gf32(nullptr, nullptr, nullptr, 0u);
            uint32_t nz_dst[2] = {0xCAFEBABEu, 0xDEADBEEFu};
            const uint32_t nz_a[2] = {0x11223344u, 0x55667788u};
            const uint32_t nz_b[2] = {0x99AABBCCu, 0xDDEEFF01u};
            kt->mul_vec_gf32(nz_dst, nz_a, nz_b, 0u);
            CHECK(nz_dst[0] == 0xCAFEBABEu && nz_dst[1] == 0xDEADBEEFu);
            uint32_t dummy = 0x12345678u;
            kt->mul_vec_gf32(&dummy, nullptr, &dummy, 1u);
            CHECK(dummy == 0x12345678u);
            for (size_t n : ns) {
                std::unique_ptr<uint32_t[]> a(new uint32_t[n]);
                std::unique_ptr<uint32_t[]> b(new uint32_t[n]);
                std::unique_ptr<uint32_t[]> dst(new uint32_t[n]);
                std::unique_ptr<uint32_t[]> ref(new uint32_t[n]);
                for (size_t i = 0u; i < n; ++i) {
                    uint32_t av = rng.next32();
                    uint32_t bv = rng.next32();
                    if (i % 13u == 0u) av = 0u;
                    else if (i % 13u == 1u) bv = 0u;
                    else if (i % 13u == 2u) av = 1u;
                    else if (i % 13u == 3u) av &= 0xFFu;
                    else if (i % 13u == 4u) bv &= 0xFFFFu;
                    a[i] = av;
                    b[i] = bv;
                    ref[i] = gf32_mul(av, bv);
                }
                // (a) Disjoint (pre-fill dst with ~ref[i] so skipped tail stores fail deterministically!)
                for (size_t i = 0u; i < n; ++i) dst[i] = ~ref[i];
                kt->mul_vec_gf32(dst.get(), a.get(), b.get(), n);
                for (size_t i = 0u; i < n; ++i) CHECK(dst[i] == ref[i]);
                // (b) dst == a
                std::unique_ptr<uint32_t[]> alias_a(new uint32_t[n]);
                std::memcpy(alias_a.get(), a.get(), n * sizeof(uint32_t));
                kt->mul_vec_gf32(alias_a.get(), alias_a.get(), b.get(), n);
                for (size_t i = 0u; i < n; ++i) CHECK(alias_a[i] == ref[i]);
                // (c) dst == b
                std::unique_ptr<uint32_t[]> alias_b(new uint32_t[n]);
                std::memcpy(alias_b.get(), b.get(), n * sizeof(uint32_t));
                kt->mul_vec_gf32(alias_b.get(), a.get(), alias_b.get(), n);
                for (size_t i = 0u; i < n; ++i) CHECK(alias_b[i] == ref[i]);
                // (d) a == b (disjoint dst, pre-filled with ~sq)
                for (size_t i = 0u; i < n; ++i) dst[i] = ~gf32_mul(a[i], a[i]);
                kt->mul_vec_gf32(dst.get(), a.get(), a.get(), n);
                for (size_t i = 0u; i < n; ++i) CHECK(dst[i] == gf32_mul(a[i], a[i]));
                // (e) dst == a == b
                std::memcpy(alias_a.get(), a.get(), n * sizeof(uint32_t));
                kt->mul_vec_gf32(alias_a.get(), alias_a.get(), alias_a.get(), n);
                for (size_t i = 0u; i < n; ++i) CHECK(alias_a[i] == gf32_mul(a[i], a[i]));
            }
        }
    }

    // 2. scale_rows_gf32, mul_add_rows_gf32, mac4_rows_gf32 (disjoint + exact alias + P1-2 Scalar check).
    {
        const uint32_t row_counts[] = {0u, 1u, 2u, 3u, 7u, 16u, 33u};
        const size_t lens[] = {0u, 1u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 129u, 352u};
        for (size_t li = 0u; li < sizeof(lens) / sizeof(lens[0]); ++li) {
            const size_t L = lens[li];
            const uint32_t nr = row_counts[li % (sizeof(row_counts) / sizeof(row_counts[0]))];
            const size_t bb = (li % 3u == 1u) ? size_t{3u} : ((li % 3u == 2u) ? size_t{17u} : size_t{0u});
            const size_t dstride = bb + L + 13u;
            const size_t sstride = bb + L + 29u;
            const size_t alloc_rows = std::max<size_t>(size_t{1u}, nr);
            std::vector<uint8_t> sbuf[4][4];
            for (int k = 0; k < 4; ++k) {
                for (int q = 0; q < 4; ++q) {
                    sbuf[k][q].resize(alloc_rows * sstride);
                    fill_random(sbuf[k][q], rng);
                }
            }
            std::vector<uint32_t> c[4];
            for (int k = 0; k < 4; ++k) {
                c[k].resize(alloc_rows);
                for (size_t r = 0u; r < alloc_rows; ++r) {
                    uint32_t cv = rng.next32();
                    switch ((r + static_cast<size_t>(k)) % 7u) {
                        case 0u: cv = 0u; break;
                        case 1u: cv = 1u; break;
                        case 2u: cv &= 0xFFu; break;
                        case 3u: cv &= 0xFFFFu; break;
                        default: break;
                    }
                    c[k][r] = cv;
                }
            }
            // Force an explicit all-zero row (c0=c1=c2=c3=0) and an all-one row when available.
            if (nr >= 3u) {
                for (int k = 0; k < 4; ++k) c[k][0] = 0u;
                for (int k = 0; k < 4; ++k) c[k][1] = 1u;
            }
            auto make_cs = [&](int k) {
                return make_const_slab4(sbuf[k][0].data(), sbuf[k][1].data(),
                                        sbuf[k][2].data(), sbuf[k][3].data(), sstride);
            };
            std::vector<uint8_t> d_init[4];
            for (int q = 0; q < 4; ++q) {
                d_init[q].assign(alloc_rows * dstride, static_cast<uint8_t>(0xA0u + q));
            }
            // Compute scalar reference for scale_rows, mul_add_rows, mac4_rows.
            std::vector<uint8_t> ref_sc[4] = {d_init[0], d_init[1], d_init[2], d_init[3]};
            std::vector<uint8_t> ref_ma[4] = {d_init[0], d_init[1], d_init[2], d_init[3]};
            std::vector<uint8_t> ref_m4[4] = {d_init[0], d_init[1], d_init[2], d_init[3]};
            for (uint32_t r = 0u; r < nr; ++r) {
                for (size_t b = bb; b < bb + L; ++b) {
                    const size_t od = static_cast<size_t>(r) * dstride + b;
                    const size_t os = static_cast<size_t>(r) * sstride + b;
                    const uint32_t v0 = gf32_pack4(sbuf[0][0][os], sbuf[0][1][os], sbuf[0][2][os], sbuf[0][3][os]);
                    const uint32_t v1 = gf32_pack4(sbuf[1][0][os], sbuf[1][1][os], sbuf[1][2][os], sbuf[1][3][os]);
                    const uint32_t v2 = gf32_pack4(sbuf[2][0][os], sbuf[2][1][os], sbuf[2][2][os], sbuf[2][3][os]);
                    const uint32_t v3 = gf32_pack4(sbuf[3][0][os], sbuf[3][1][os], sbuf[3][2][os], sbuf[3][3][os]);
                    const uint32_t prev = gf32_pack4(d_init[0][od], d_init[1][od], d_init[2][od], d_init[3][od]);
                    const uint32_t sc = gf32_mul(c[0][r], v0);
                    const uint32_t ma = prev ^ sc;
                    const uint32_t m4 = gf32_mul(c[0][r], v0) ^ gf32_mul(c[1][r], v1) ^
                                        gf32_mul(c[2][r], v2) ^ gf32_mul(c[3][r], v3);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        ref_sc[q][od] = gf32_byte(sc, q);
                        ref_ma[q][od] = gf32_byte(ma, q);
                        ref_m4[q][od] = gf32_byte(m4, q);
                    }
                }
            }
            for (const KernelTable* kt : kernels) {
                // Disjoint scale_rows, mul_add_rows, mac4_rows
                std::vector<uint8_t> dsc[4] = {d_init[0], d_init[1], d_init[2], d_init[3]};
                std::vector<uint8_t> dma[4] = {d_init[0], d_init[1], d_init[2], d_init[3]};
                std::vector<uint8_t> dm4[4] = {d_init[0], d_init[1], d_init[2], d_init[3]};
                kt->scale_rows_gf32(make_slab4(dsc[0].data(), dsc[1].data(), dsc[2].data(), dsc[3].data(), dstride),
                                    make_cs(0), nr, c[0].data(), bb, bb + L);
                kt->mul_add_rows_gf32(make_slab4(dma[0].data(), dma[1].data(), dma[2].data(), dma[3].data(), dstride),
                                      make_cs(0), nr, c[0].data(), bb, bb + L);
                kt->mac4_rows_gf32(make_slab4(dm4[0].data(), dm4[1].data(), dm4[2].data(), dm4[3].data(), dstride),
                                   make_cs(0), make_cs(1), make_cs(2), make_cs(3), nr,
                                   c[0].data(), c[1].data(), c[2].data(), c[3].data(), bb, bb + L);
                for (int q = 0; q < 4; ++q) {
                    CHECK(dsc[q] == ref_sc[q]);
                    CHECK(dma[q] == ref_ma[q]);
                    CHECK(dm4[q] == ref_m4[q]);
                }
                // In-place exact alias: dst == src (scale/mul_add) and s0 == dst (mac4).
                std::vector<uint8_t> ip_sc[4] = {sbuf[0][0], sbuf[0][1], sbuf[0][2], sbuf[0][3]};
                std::vector<uint8_t> ip_ma[4] = {sbuf[0][0], sbuf[0][1], sbuf[0][2], sbuf[0][3]};
                std::vector<uint8_t> ip_m4[4] = {sbuf[0][0], sbuf[0][1], sbuf[0][2], sbuf[0][3]};
                const PlaneSlab sl_sc = make_slab4(ip_sc[0].data(), ip_sc[1].data(), ip_sc[2].data(), ip_sc[3].data(), sstride);
                const PlaneSlab sl_ma = make_slab4(ip_ma[0].data(), ip_ma[1].data(), ip_ma[2].data(), ip_ma[3].data(), sstride);
                const PlaneSlab sl_m4 = make_slab4(ip_m4[0].data(), ip_m4[1].data(), ip_m4[2].data(), ip_m4[3].data(), sstride);
                kt->scale_rows_gf32(sl_sc, as_const_slab(sl_sc), nr, c[0].data(), bb, bb + L);
                kt->mul_add_rows_gf32(sl_ma, as_const_slab(sl_ma), nr, c[0].data(), bb, bb + L);
                kt->mac4_rows_gf32(sl_m4, as_const_slab(sl_m4), make_cs(1), make_cs(2), make_cs(3), nr,
                                   c[0].data(), c[1].data(), c[2].data(), c[3].data(), bb, bb + L);
                for (uint32_t r = 0u; r < nr; ++r) {
                    for (size_t b = 0u; b < sstride; ++b) {
                        const size_t os = static_cast<size_t>(r) * sstride + b;
                        const size_t od = static_cast<size_t>(r) * dstride + b;
                        if (b >= bb && b < bb + L) {
                            const uint32_t v0 = gf32_pack4(sbuf[0][0][os], sbuf[0][1][os], sbuf[0][2][os], sbuf[0][3][os]);
                            const uint32_t exp_ma = v0 ^ gf32_mul(c[0][r], v0);
                            for (uint32_t q = 0u; q < 4u; ++q) {
                                CHECK(ip_sc[q][os] == ref_sc[q][od]);
                                CHECK(ip_ma[q][os] == gf32_byte(exp_ma, q));
                                CHECK(ip_m4[q][os] == ref_m4[q][od]);
                            }
                        } else {
                            for (int q = 0; q < 4; ++q) {
                                CHECK(ip_sc[q][os] == sbuf[0][q][os]);
                                CHECK(ip_ma[q][os] == sbuf[0][q][os]);
                                CHECK(ip_m4[q][os] == sbuf[0][q][os]);
                            }
                        }
                    }
                }
            }
        }
        // Contract-conforming exact `s0 == dst` alias witness across ALL ISAs (`kernels.hpp:781-783`):
        // `s0 == dst` with `s1..s3` and `c0..c3` strictly disjoint from written `dst` bytes must
        // read all original `s0` planes before storing each strip/lane (vector + tail + canary).
        for (const KernelTable* kt : kernels) {
            for (size_t test_len : {size_t{7u}, size_t{16u}, size_t{23u}}) {
                uint8_t p[4][32];
                uint8_t zbuf[32]{};
                const PlaneSlab d_al = make_slab4(p[0], p[1], p[2], p[3], 32u);
                const ConstPlaneSlab z_sl = make_const_slab4(zbuf, zbuf, zbuf, zbuf, 32u);
                const uint32_t c0_id[1] = {1u}, c_zero[1] = {0u};
                for (int q = 0; q < 4; ++q) {
                    std::memset(p[q], 0xB0 + q, 32u);
                    std::memset(p[q], (q == 0) ? 1 : 0, test_len);
                }
                kt->mac4_rows_gf32(d_al, as_const_slab(d_al), z_sl, z_sl, z_sl, 1u, c0_id, c_zero,
                                   c_zero, c_zero, 0u, test_len);
                for (size_t i = 0u; i < test_len; ++i) {
                    CHECK(p[0][i] == 1u && p[1][i] == 0u && p[2][i] == 0u && p[3][i] == 0u);
                }
                for (size_t i = test_len; i < 32u; ++i) {
                    for (int q = 0; q < 4; ++q) CHECK(p[q][i] == static_cast<uint8_t>(0xB0 + q));
                }

                // Non-unit 4-way `s0 == dst` with strictly disjoint `s1..s3`.
                uint8_t orig0[4][32];
                uint8_t s1b[4][32];
                uint8_t s2b[4][32];
                uint8_t s3b[4][32];
                for (int q = 0; q < 4; ++q) {
                    for (size_t i = 0u; i < 32u; ++i) {
                        orig0[q][i] = static_cast<uint8_t>((i * 13u + static_cast<size_t>(q) * 37u + 5u) & 0xFFu);
                        p[q][i] = orig0[q][i];
                        s1b[q][i] = static_cast<uint8_t>((i * 29u + static_cast<size_t>(q) * 19u + 11u) & 0xFFu);
                        s2b[q][i] = static_cast<uint8_t>((i * 43u + static_cast<size_t>(q) * 7u + 17u) & 0xFFu);
                        s3b[q][i] = static_cast<uint8_t>((i * 61u + static_cast<size_t>(q) * 53u + 23u) & 0xFFu);
                    }
                }
                const ConstPlaneSlab s1_sl = make_const_slab4(s1b[0], s1b[1], s1b[2], s1b[3], 32u);
                const ConstPlaneSlab s2_sl = make_const_slab4(s2b[0], s2b[1], s2b[2], s2b[3], 32u);
                const ConstPlaneSlab s3_sl = make_const_slab4(s3b[0], s3b[1], s3b[2], s3b[3], 32u);
                const uint32_t k0[1] = {0x13579BDFu};
                const uint32_t k1[1] = {0x2468ACE1u};
                const uint32_t k2[1] = {0x00000001u};
                const uint32_t k3[1] = {0xCAFEBABEu};
                kt->mac4_rows_gf32(d_al, as_const_slab(d_al), s1_sl, s2_sl, s3_sl, 1u,
                                   k0, k1, k2, k3, 0u, test_len);
                for (size_t i = 0u; i < 32u; ++i) {
                    if (i < test_len) {
                        const uint32_t v0 = gf32_pack4(orig0[0][i], orig0[1][i], orig0[2][i], orig0[3][i]);
                        const uint32_t v1 = gf32_pack4(s1b[0][i], s1b[1][i], s1b[2][i], s1b[3][i]);
                        const uint32_t v2 = gf32_pack4(s2b[0][i], s2b[1][i], s2b[2][i], s2b[3][i]);
                        const uint32_t v3 = gf32_pack4(s3b[0][i], s3b[1][i], s3b[2][i], s3b[3][i]);
                        const uint32_t exp_v = gf32_mul(k0[0], v0) ^ gf32_mul(k1[0], v1) ^
                                               gf32_mul(k2[0], v2) ^ gf32_mul(k3[0], v3);
                        const uint32_t got_v = gf32_pack4(p[0][i], p[1][i], p[2][i], p[3][i]);
                        CHECK(got_v == exp_v);
                    } else {
                        for (int q = 0; q < 4; ++q) CHECK(p[q][i] == orig0[q][i]);
                    }
                }
            }
            // Defensive null-pointer & reversed-range no-op checks for Section 11 row ops.
            uint8_t can[4][32];
            uint8_t exp_can[4][32];
            for (int q = 0; q < 4; ++q) {
                std::memset(can[q], 0xCC - q, 32u);
                std::memcpy(exp_can[q], can[q], 32u);
            }
            const PlaneSlab d_can = make_slab4(can[0], can[1], can[2], can[3], 32u);
            const ConstPlaneSlab s_can = as_const_slab(d_can);
            const PlaneSlab d_null = make_slab4(can[0], can[1], nullptr, can[3], 32u);
            const ConstPlaneSlab s_null = make_const_slab4(can[0], nullptr, can[2], can[3], 32u);
            const uint32_t k_nz[1] = {0x12345678u};
            kt->scale_rows_gf32(d_can, s_can, 0u, k_nz, 0u, 32u);
            kt->scale_rows_gf32(d_can, s_can, 1u, k_nz, 16u, 16u);
            kt->scale_rows_gf32(d_can, s_can, 1u, k_nz, 20u, 16u);
            kt->scale_rows_gf32(d_can, s_can, 1u, nullptr, 0u, 32u);
            kt->scale_rows_gf32(d_null, s_can, 1u, k_nz, 0u, 32u);
            kt->scale_rows_gf32(d_can, s_null, 1u, k_nz, 0u, 32u);
            kt->mul_add_rows_gf32(d_can, s_can, 0u, k_nz, 0u, 32u);
            kt->mul_add_rows_gf32(d_can, s_can, 1u, k_nz, 20u, 16u);
            kt->mul_add_rows_gf32(d_can, s_can, 1u, nullptr, 0u, 32u);
            kt->mul_add_rows_gf32(d_null, s_can, 1u, k_nz, 0u, 32u);
            kt->mul_add_rows_gf32(d_can, s_null, 1u, k_nz, 0u, 32u);
            kt->mac4_rows_gf32(d_can, s_can, s_can, s_can, s_can, 0u, k_nz, k_nz, k_nz, k_nz, 0u,
                               32u);
            kt->mac4_rows_gf32(d_can, s_can, s_can, s_can, s_can, 1u, k_nz, k_nz, k_nz, k_nz, 20u,
                               16u);
            kt->mac4_rows_gf32(d_can, s_can, s_can, s_can, s_can, 1u, k_nz, nullptr, k_nz, k_nz,
                               0u, 32u);
            kt->mac4_rows_gf32(d_null, s_can, s_can, s_can, s_can, 1u, k_nz, k_nz, k_nz, k_nz, 0u,
                               32u);
            kt->mac4_rows_gf32(d_can, s_can, s_can, s_null, s_can, 1u, k_nz, k_nz, k_nz, k_nz, 0u,
                               32u);
            kt->mac4_dual_rows_gf32(d_can, s_can, s_can, s_can, s_can, 1u, k_nz, k_nz, k_nz, k_nz,
                                    k_nz, nullptr, k_nz, k_nz, 16u, 16u);
            kt->mac4_dual_rows_gf32(d_null, s_can, s_can, s_can, s_can, 1u, k_nz, k_nz, k_nz, k_nz,
                                    k_nz, k_nz, k_nz, k_nz, 16u, 16u);
            kt->mac4_dual_rows_gf32(d_can, s_can, s_can, s_can, s_null, 1u, k_nz, k_nz, k_nz, k_nz,
                                    k_nz, k_nz, k_nz, k_nz, 16u, 16u);
            for (int q = 0; q < 4; ++q) CHECK(std::memcmp(can[q], exp_can[q], 32u) == 0);
        }
    }

    // 3. mac4_dual_rows_gf32: exhaustive w=1..16 @ r_off=16, w=1..32 @ r_off=32, general r_off=48,
    //    untouched [w, r_off) gap, s0 == dst, asymmetric-zero coeffs, w > r_off & overflow guards!
    {
        auto run_dual_case = [&](size_t r_off, size_t w, uint32_t nr, size_t dstride) {
            const size_t alloc_rows = std::max<size_t>(size_t{1u}, nr);
            const size_t d_row_bytes = (nr == 1u && dstride == 0u) ? (r_off + w) : dstride;
            // Use distinct source stride (dstride + 16) when nr > 1 to exercise independent slab strides!
            const size_t sstride = (nr == 1u && dstride == 0u) ? 0u : (dstride + 16u);
            const size_t s_row_bytes = (nr == 1u && sstride == 0u) ? (r_off + w) : sstride;
            const size_t d_total_bytes = alloc_rows * d_row_bytes;
            const size_t s_total_bytes = alloc_rows * s_row_bytes;
            CHECK(d_total_bytes > 0u && d_total_bytes <= size_t{65536u});
            CHECK(s_total_bytes > 0u && s_total_bytes <= size_t{65536u});
            std::vector<uint8_t> s[4][4];
            for (int k = 0; k < 4; ++k) {
                for (int q = 0; q < 4; ++q) {
                    s[k][q].resize(s_total_bytes);
                    fill_random(s[k][q], rng);
                }
            }
            std::vector<uint32_t> cL[4], cR[4];
            for (int k = 0; k < 4; ++k) {
                cL[k].resize(alloc_rows);
                cR[k].resize(alloc_rows);
                for (size_t r = 0u; r < alloc_rows; ++r) {
                    cL[k][r] = rng.next32();
                    cR[k][r] = rng.next32();
                }
            }
            // Force asymmetric-zero & all-zero rows on row 0..3 when available.
            if (nr >= 1u) { cL[0][0] = 0u; cR[0][0] = 0x12345678u; cL[1][0] = 0x9ABCDEF1u; cR[1][0] = 0u; }
            if (nr >= 2u) { cL[2][1] = 0u; cR[2][1] = 0u; cL[3][1] = 1u; cR[3][1] = 1u; }
            auto make_cs = [&](int k) {
                return make_const_slab4(s[k][0].data(), s[k][1].data(), s[k][2].data(), s[k][3].data(), sstride);
            };
            std::vector<uint8_t> ref_d[4];
            for (int q = 0; q < 4; ++q) {
                ref_d[q].resize(d_total_bytes);
                std::memset(ref_d[q].data(), 0xD0 + q, d_total_bytes);
            }
            for (uint32_t r = 0u; r < nr; ++r) {
                const size_t db = static_cast<size_t>(r) * dstride;
                const size_t sb = static_cast<size_t>(r) * sstride;
                for (size_t b = 0u; b < w; ++b) {
                    uint32_t accL = 0u, accR = 0u;
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t vL = gf32_pack4(s[k][0][sb + b], s[k][1][sb + b],
                                                       s[k][2][sb + b], s[k][3][sb + b]);
                        const uint32_t vR = gf32_pack4(s[k][0][sb + r_off + b], s[k][1][sb + r_off + b],
                                                       s[k][2][sb + r_off + b], s[k][3][sb + r_off + b]);
                        accL ^= gf32_mul(cL[k][r], vL);
                        accR ^= gf32_mul(cR[k][r], vR);
                    }
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        ref_d[q][db + b] = gf32_byte(accL, q);
                        ref_d[q][db + r_off + b] = gf32_byte(accR, q);
                    }
                }
            }
            for (const KernelTable* kt : kernels) {
                // Disjoint (with distinct dst_stride != src_stride!)
                std::vector<uint8_t> dst[4];
                for (int q = 0; q < 4; ++q) {
                    dst[q].resize(d_total_bytes);
                    std::memset(dst[q].data(), 0xD0 + q, d_total_bytes);
                }
                kt->mac4_dual_rows_gf32(
                    make_slab4(dst[0].data(), dst[1].data(), dst[2].data(), dst[3].data(), dstride),
                    make_cs(0), make_cs(1), make_cs(2), make_cs(3), nr,
                    cL[0].data(), cL[1].data(), cL[2].data(), cL[3].data(),
                    cR[0].data(), cR[1].data(), cR[2].data(), cR[3].data(), w, r_off);
                for (int q = 0; q < 4; ++q) CHECK(dst[q] == ref_d[q]);
                // Exact s0 == dst alias (interior gap [w, r_off) must preserve original s0!)
                std::vector<uint8_t> ip[4] = {s[0][0], s[0][1], s[0][2], s[0][3]};
                const PlaneSlab sl_ip = make_slab4(ip[0].data(), ip[1].data(), ip[2].data(), ip[3].data(), sstride);
                kt->mac4_dual_rows_gf32(
                    sl_ip, as_const_slab(sl_ip), make_cs(1), make_cs(2), make_cs(3), nr,
                    cL[0].data(), cL[1].data(), cL[2].data(), cL[3].data(),
                    cR[0].data(), cR[1].data(), cR[2].data(), cR[3].data(), w, r_off);
                for (uint32_t r = 0u; r < nr; ++r) {
                    const size_t sb = static_cast<size_t>(r) * sstride;
                    const size_t db = static_cast<size_t>(r) * dstride;
                    for (size_t b = 0u; b < s_row_bytes; ++b) {
                        const bool active = (b < w) || (b >= r_off && b < r_off + w);
                        for (int q = 0; q < 4; ++q) {
                            CHECK(ip[q][sb + b] == (active ? ref_d[q][db + b] : s[0][q][sb + b]));
                        }
                    }
                }
            }
        };
        for (size_t w = 1u; w <= 16u; ++w) run_dual_case(16u, w, (w == 16u) ? 7u : 2u, 48u);
        for (size_t w = 1u; w <= 32u; ++w) run_dual_case(32u, w, (w == 32u) ? 7u : 2u, 80u);
        for (size_t w : {size_t{1u}, size_t{15u}, size_t{16u}, size_t{17u}, size_t{32u}, size_t{48u}}) {
            run_dual_case(48u, w, 3u, 112u);
        }
        // Single-row num_rows == 1 with row_stride == 0 and exact [0, r_off + w) allocation (G3!).
        run_dual_case(16u, 13u, 1u, 0u);
        run_dual_case(32u, 32u, 1u, 0u);

        // Defensive no-op checks: num_rows == 0, w == 0, w > r_off (w=17, r_off=16), and r_off + w overflow!
        uint8_t canary[4][64];
        uint8_t expect[4][64];
        for (int q = 0; q < 4; ++q) {
            std::memset(canary[q], 0xEE - q, 64u);
            std::memcpy(expect[q], canary[q], 64u);
        }
        const PlaneSlab d_can = make_slab4(canary[0], canary[1], canary[2], canary[3], 64u);
        const ConstPlaneSlab s_can = as_const_slab(d_can);
        const uint32_t k1[1] = {1u}, k0[1] = {0u};
        for (const KernelTable* kt : kernels) {
            kt->mac4_dual_rows_gf32(d_can, s_can, s_can, s_can, s_can, 0u,
                                    k1, k0, k0, k0, k1, k0, k0, k0, 16u, 16u);
            kt->mac4_dual_rows_gf32(d_can, s_can, s_can, s_can, s_can, 1u,
                                    k0, k0, k0, k0, k1, k0, k0, k0, 0u, 16u);
            kt->mac4_dual_rows_gf32(d_can, s_can, s_can, s_can, s_can, 1u,
                                    k0, k0, k0, k0, k1, k0, k0, k0, 17u, 16u);
            kt->mac4_dual_rows_gf32(d_can, s_can, s_can, s_can, s_can, 1u,
                                    k0, k0, k0, k0, k1, k0, k0, k0, 8u,
                                    std::numeric_limits<size_t>::max() - 4u);
            for (int q = 0; q < 4; ++q) CHECK(std::memcmp(canary[q], expect[q], 64u) == 0);
        }
    }

    // 4. Guarded GF(2^16) plane-pair decoupling in {fft,ifft}_gf32 (G6: log_n = 15, 16 with
    //    shift in {0xFFFF, 0x10000} AND log_n = 17 with shift = 0!).
    {
        struct DecoupleCase { uint32_t log_n; uint32_t shift; size_t L; };
        const DecoupleCase cases[] = {
            {1u, 0x0000FFFFu, 65u},
            {1u, 0x00010000u, 65u},
            {8u, 0x0000BEEFu, 65u},
            {8u, 0x12345678u, 65u},
            {12u, 0x00000000u, 65u},
            {12u, 0x00010000u, 65u},
            {15u, 0x0000FFFFu, 65u},
            {15u, 0x00010000u, 65u},
            {16u, 0x0000FFFFu, 33u},
            {16u, 0x00010000u, 33u},
            {17u, 0x00000000u, 17u},
        };
        for (const auto& tc : cases) {
            const uint32_t n = uint32_t{1u} << tc.log_n;
            const size_t stride = tc.L + 5u;
            std::vector<uint8_t> orig[4];
            for (int q = 0; q < 4; ++q) {
                orig[q].resize(static_cast<size_t>(n) * stride);
                fill_random(orig[q], rng);
            }
            std::vector<uint8_t> ref_fwd[4] = {orig[0], orig[1], orig[2], orig[3]};
            scalar.fft_gf32(make_slab4(ref_fwd[0].data(), ref_fwd[1].data(),
                                       ref_fwd[2].data(), ref_fwd[3].data(), stride),
                            tc.log_n, tc.shift, 2u, 2u + tc.L);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> buf[4] = {orig[0], orig[1], orig[2], orig[3]};
                const PlaneSlab sl =
                    make_slab4(buf[0].data(), buf[1].data(), buf[2].data(), buf[3].data(), stride);
                kt->fft_gf32(sl, tc.log_n, tc.shift, 2u, 2u + tc.L);
                for (int q = 0; q < 4; ++q) CHECK(buf[q] == ref_fwd[q]);
                kt->ifft_gf32(sl, tc.log_n, tc.shift, 2u, 2u + tc.L);
                for (int q = 0; q < 4; ++q) CHECK(buf[q] == orig[q]);
                if (tc.log_n == 12u) {
                    const uint32_t sub_off = 64u;
                    const uint32_t half_rows = n >> 1u;
                    std::vector<uint8_t> sc_out[4];
                    for (int q = 0; q < 4; ++q) sc_out[q].assign(static_cast<size_t>(half_rows) * stride, 0x33u);
                    kt->fft_subcoset_gf32(
                        make_slab4(sc_out[0].data(), sc_out[1].data(), sc_out[2].data(), sc_out[3].data(), stride),
                        make_const_slab4(orig[0].data(), orig[1].data(), orig[2].data(), orig[3].data(), stride),
                        tc.log_n, 4u, sub_off, tc.shift, 2u, 2u + tc.L);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        for (int q = 0; q < 4; ++q) {
                            CHECK(std::memcmp(sc_out[q].data() + static_cast<size_t>(r) * stride + 2u,
                                              ref_fwd[q].data() + static_cast<size_t>(sub_off + r) * stride + 2u,
                                              tc.L) == 0);
                        }
                    }
                }
            }
        }
    }

    // 5. [W2-AVX2-XMM] & < 32 B tail parity sweep: exhaustive nbytes = 0..65 across XOR, scale/MAC,
    //    R2 fwd/inv (incl. w = 0, 1, 2, 0xBC!), FFT/IFFT, and MatMul on all 7 ISAs with canaries!
    {
        for (size_t nb = 0u; nb <= 65u; ++nb) {
            const size_t cap = nb + 8u;
            std::vector<uint8_t> src[4], dst_init[4];
            for (int q = 0; q < 4; ++q) {
                src[q].resize(cap);
                dst_init[q].resize(cap);
                fill_random(src[q], rng);
                fill_random(dst_init[q], rng);
            }
            // xor_buf + GF8 scale/mul_add + GF8 R2 fwd/inv (w in {0, 1, 0xBC})
            {
                std::vector<uint8_t> rx_xor = dst_init[0];
                scalar.xor_buf(rx_xor.data() + 3u, src[0].data() + 1u, nb);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> xbuf = dst_init[0];
                    kt->xor_buf(xbuf.data() + 3u, src[0].data() + 1u, nb);
                    CHECK(xbuf == rx_xor);
                }
            }
            const uint8_t ws8[] = {0u, 1u, 0xBCu};
            for (uint8_t w8 : ws8) {
                std::vector<uint8_t> rx_sc = dst_init[0], rx_ma = dst_init[0];
                std::vector<uint8_t> rx_bf_x = dst_init[0], rx_bf_y = src[0];
                std::vector<uint8_t> rx_bi_x = dst_init[0], rx_bi_y = src[0];
                scalar.scale_gf8(rx_sc.data() + 3u, src[0].data() + 1u, w8, nb);
                scalar.mul_add_gf8(rx_ma.data() + 3u, src[0].data() + 1u, w8, nb);
                scalar.bfly_r2_fwd_gf8(rx_bf_x.data() + 3u, rx_bf_y.data() + 1u, w8, nb);
                scalar.bfly_r2_inv_gf8(rx_bi_x.data() + 3u, rx_bi_y.data() + 1u, w8, nb);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> a = dst_init[0], b = dst_init[0];
                    kt->scale_gf8(a.data() + 3u, src[0].data() + 1u, w8, nb);
                    kt->mul_add_gf8(b.data() + 3u, src[0].data() + 1u, w8, nb);
                    CHECK(a == rx_sc && b == rx_ma);
                    std::vector<uint8_t> fx = dst_init[0], fy = src[0];
                    std::vector<uint8_t> ix = dst_init[0], iy = src[0];
                    kt->bfly_r2_fwd_gf8(fx.data() + 3u, fy.data() + 1u, w8, nb);
                    kt->bfly_r2_inv_gf8(ix.data() + 3u, iy.data() + 1u, w8, nb);
                    CHECK(fx == rx_bf_x && fy == rx_bf_y);
                    CHECK(ix == rx_bi_x && iy == rx_bi_y);
                }
            }
            // GF16/GF32 scale/mul_add + R2 fwd/inv on every nb in 0..65
            const uint16_t w16 = (nb & 1u) ? uint16_t{0x5A3Cu} : uint16_t{0x00BCu};
            const uint32_t w32 = (nb & 1u) ? 0x3A5B7C9Du : 0x00005A3Cu;
            std::vector<uint8_t> r16s0 = dst_init[0], r16s1 = dst_init[1];
            std::vector<uint8_t> r16m0 = dst_init[0], r16m1 = dst_init[1];
            scalar.scale_gf16(r16s0.data() + 1u, r16s1.data() + 1u, src[0].data() + 2u, src[1].data() + 2u, w16, nb);
            scalar.mul_add_gf16(r16m0.data() + 1u, r16m1.data() + 1u, src[0].data() + 2u, src[1].data() + 2u, w16, nb);
            std::vector<uint8_t> r32s[4] = {dst_init[0], dst_init[1], dst_init[2], dst_init[3]};
            std::vector<uint8_t> r32m[4] = {dst_init[0], dst_init[1], dst_init[2], dst_init[3]};
            uint8_t* r32sp[4] = {r32s[0].data() + 1u, r32s[1].data() + 1u, r32s[2].data() + 1u, r32s[3].data() + 1u};
            uint8_t* r32mp[4] = {r32m[0].data() + 1u, r32m[1].data() + 1u, r32m[2].data() + 1u, r32m[3].data() + 1u};
            const uint8_t* s32p[4] = {src[0].data() + 2u, src[1].data() + 2u, src[2].data() + 2u, src[3].data() + 2u};
            scalar.scale_gf32(r32sp, s32p, w32, nb);
            scalar.mul_add_gf32(r32mp, s32p, w32, nb);
            std::vector<uint8_t> r16x0 = dst_init[0], r16x1 = dst_init[1], r16y0 = src[0], r16y1 = src[1];
            scalar.bfly_r2_fwd_gf16(r16x0.data() + 1u, r16x1.data() + 1u,
                                    r16y0.data() + 2u, r16y1.data() + 2u, w16, nb);
            std::vector<uint8_t> r32x[4] = {dst_init[0], dst_init[1], dst_init[2], dst_init[3]};
            std::vector<uint8_t> r32y[4] = {src[0], src[1], src[2], src[3]};
            uint8_t* r32xp[4] = {r32x[0].data() + 1u, r32x[1].data() + 1u, r32x[2].data() + 1u, r32x[3].data() + 1u};
            uint8_t* r32yp[4] = {r32y[0].data() + 2u, r32y[1].data() + 2u, r32y[2].data() + 2u, r32y[3].data() + 2u};
            scalar.bfly_r2_fwd_gf32(r32xp, r32yp, w32, nb);
            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> s0 = dst_init[0], s1 = dst_init[1], m0 = dst_init[0], m1 = dst_init[1];
                kt->scale_gf16(s0.data() + 1u, s1.data() + 1u, src[0].data() + 2u, src[1].data() + 2u, w16, nb);
                kt->mul_add_gf16(m0.data() + 1u, m1.data() + 1u, src[0].data() + 2u, src[1].data() + 2u, w16, nb);
                CHECK(s0 == r16s0 && s1 == r16s1 && m0 == r16m0 && m1 == r16m1);
                std::vector<uint8_t> gs[4] = {dst_init[0], dst_init[1], dst_init[2], dst_init[3]};
                std::vector<uint8_t> gm[4] = {dst_init[0], dst_init[1], dst_init[2], dst_init[3]};
                uint8_t* gsp[4] = {gs[0].data() + 1u, gs[1].data() + 1u, gs[2].data() + 1u, gs[3].data() + 1u};
                uint8_t* gmp[4] = {gm[0].data() + 1u, gm[1].data() + 1u, gm[2].data() + 1u, gm[3].data() + 1u};
                kt->scale_gf32(gsp, s32p, w32, nb);
                kt->mul_add_gf32(gmp, s32p, w32, nb);
                for (int q = 0; q < 4; ++q) CHECK(gs[q] == r32s[q] && gm[q] == r32m[q]);

                std::vector<uint8_t> x0 = dst_init[0], x1 = dst_init[1], y0 = src[0], y1 = src[1];
                kt->bfly_r2_fwd_gf16(x0.data() + 1u, x1.data() + 1u, y0.data() + 2u, y1.data() + 2u, w16, nb);
                CHECK(x0 == r16x0 && x1 == r16x1 && y0 == r16y0 && y1 == r16y1);
                kt->bfly_r2_inv_gf16(x0.data() + 1u, x1.data() + 1u, y0.data() + 2u, y1.data() + 2u, w16, nb);
                CHECK(x0 == dst_init[0] && x1 == dst_init[1] && y0 == src[0] && y1 == src[1]);

                std::vector<uint8_t> gx[4] = {dst_init[0], dst_init[1], dst_init[2], dst_init[3]};
                std::vector<uint8_t> gy[4] = {src[0], src[1], src[2], src[3]};
                uint8_t* gxp[4] = {gx[0].data() + 1u, gx[1].data() + 1u, gx[2].data() + 1u, gx[3].data() + 1u};
                uint8_t* gyp[4] = {gy[0].data() + 2u, gy[1].data() + 2u, gy[2].data() + 2u, gy[3].data() + 2u};
                kt->bfly_r2_fwd_gf32(gxp, gyp, w32, nb);
                for (int q = 0; q < 4; ++q) CHECK(gx[q] == r32x[q] && gy[q] == r32y[q]);
                kt->bfly_r2_inv_gf32(gxp, gyp, w32, nb);
                for (int q = 0; q < 4; ++q) CHECK(gx[q] == dst_init[q] && gy[q] == src[q]);
            }
            // FFT/IFFT (log_n = 3, GF8/16/32) & MatMul (4x4, GF8/16/32) on every nb in 0..65!
            const size_t fstride = nb + 6u;
            std::vector<uint8_t> f_orig[4];
            for (int q = 0; q < 4; ++q) { f_orig[q].resize(size_t{8u} * fstride); fill_random(f_orig[q], rng); }
            std::vector<uint8_t> f8_ref = f_orig[0];
            std::vector<uint8_t> f16_ref0 = f_orig[0], f16_ref1 = f_orig[1];
            std::vector<uint8_t> f32_ref[4] = {f_orig[0], f_orig[1], f_orig[2], f_orig[3]};
            scalar.fft_gf8(f8_ref.data(), fstride, 3u, 0x3Bu, 2u, 2u + nb);
            scalar.fft_gf16(make_slab2(f16_ref0.data(), f16_ref1.data(), fstride), 3u, 0x5A3Cu, 2u, 2u + nb);
            scalar.fft_gf32(make_slab4(f32_ref[0].data(), f32_ref[1].data(), f32_ref[2].data(), f32_ref[3].data(), fstride),
                            3u, 0x13579BDFu, 2u, 2u + nb);

            uint8_t mat8[16];
            uint16_t mat16[16];
            uint32_t mat32[16];
            for (int k = 0; k < 16; ++k) { mat8[k] = rng.next8(); mat16[k] = rng.next16(); mat32[k] = rng.next32(); }
            const uint8_t* ms8[4];
            const uint8_t* ms16_0[4];
            const uint8_t* ms16_1[4];
            const uint8_t* ms32[4][4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                ms8[r] = f_orig[0].data() + static_cast<size_t>(r) * fstride;
                ms16_0[r] = f_orig[0].data() + static_cast<size_t>(r) * fstride;
                ms16_1[r] = f_orig[1].data() + static_cast<size_t>(r) * fstride;
                for (int q = 0; q < 4; ++q) ms32[q][r] = f_orig[q].data() + static_cast<size_t>(r) * fstride;
            }
            const ConstPlaneRows cm16 = make_const_plane_rows2(ms16_0, ms16_1);
            const ConstPlaneRows cm32 = make_const_plane_rows4(ms32[0], ms32[1], ms32[2], ms32[3]);
            std::vector<uint8_t> mm_init[4];
            for (int q = 0; q < 4; ++q) { mm_init[q].resize(size_t{4u} * fstride); fill_random(mm_init[q], rng); }
            const bool mm_acc = ((nb & 1u) != 0u);
            std::vector<uint8_t> mm8_ref = mm_init[0];
            std::vector<uint8_t> mm16_r0 = mm_init[0], mm16_r1 = mm_init[1];
            std::vector<uint8_t> mm32_ref[4] = {mm_init[0], mm_init[1], mm_init[2], mm_init[3]};
            uint8_t* md8[4];
            uint8_t* md16_0[4];
            uint8_t* md16_1[4];
            uint8_t* md32[4][4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                md8[r] = mm8_ref.data() + static_cast<size_t>(r) * fstride;
                md16_0[r] = mm16_r0.data() + static_cast<size_t>(r) * fstride;
                md16_1[r] = mm16_r1.data() + static_cast<size_t>(r) * fstride;
                for (int q = 0; q < 4; ++q) md32[q][r] = mm32_ref[q].data() + static_cast<size_t>(r) * fstride;
            }
            scalar.matmul_gf8(md8, 4u, ms8, 4u, mat8, 2u, 2u + nb, mm_acc);
            scalar.matmul_gf16(make_plane_rows2(md16_0, md16_1), 4u, cm16, 4u, mat16, 2u, 2u + nb, mm_acc);
            scalar.matmul_gf32(make_plane_rows4(md32[0], md32[1], md32[2], md32[3]), 4u, cm32, 4u, mat32, 2u, 2u + nb, mm_acc);

            for (const KernelTable* kt : kernels) {
                std::vector<uint8_t> g8 = f_orig[0];
                kt->fft_gf8(g8.data(), fstride, 3u, 0x3Bu, 2u, 2u + nb);
                CHECK(g8 == f8_ref);
                kt->ifft_gf8(g8.data(), fstride, 3u, 0x3Bu, 2u, 2u + nb);
                CHECK(g8 == f_orig[0]);

                std::vector<uint8_t> g16_0 = f_orig[0], g16_1 = f_orig[1];
                const PlaneSlab sl16 = make_slab2(g16_0.data(), g16_1.data(), fstride);
                kt->fft_gf16(sl16, 3u, 0x5A3Cu, 2u, 2u + nb);
                CHECK(g16_0 == f16_ref0 && g16_1 == f16_ref1);
                kt->ifft_gf16(sl16, 3u, 0x5A3Cu, 2u, 2u + nb);
                CHECK(g16_0 == f_orig[0] && g16_1 == f_orig[1]);

                std::vector<uint8_t> g32[4] = {f_orig[0], f_orig[1], f_orig[2], f_orig[3]};
                const PlaneSlab sl32 = make_slab4(g32[0].data(), g32[1].data(), g32[2].data(), g32[3].data(), fstride);
                kt->fft_gf32(sl32, 3u, 0x13579BDFu, 2u, 2u + nb);
                for (int q = 0; q < 4; ++q) CHECK(g32[q] == f32_ref[q]);
                kt->ifft_gf32(sl32, 3u, 0x13579BDFu, 2u, 2u + nb);
                for (int q = 0; q < 4; ++q) CHECK(g32[q] == f_orig[q]);

                std::vector<uint8_t> o8 = mm_init[0];
                std::vector<uint8_t> o16_0 = mm_init[0], o16_1 = mm_init[1];
                std::vector<uint8_t> o32[4] = {mm_init[0], mm_init[1], mm_init[2], mm_init[3]};
                uint8_t* od8[4];
                uint8_t* od16_0[4];
                uint8_t* od16_1[4];
                uint8_t* od32[4][4];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    od8[r] = o8.data() + static_cast<size_t>(r) * fstride;
                    od16_0[r] = o16_0.data() + static_cast<size_t>(r) * fstride;
                    od16_1[r] = o16_1.data() + static_cast<size_t>(r) * fstride;
                    for (int q = 0; q < 4; ++q) od32[q][r] = o32[q].data() + static_cast<size_t>(r) * fstride;
                }
                kt->matmul_gf8(od8, 4u, ms8, 4u, mat8, 2u, 2u + nb, mm_acc);
                kt->matmul_gf16(make_plane_rows2(od16_0, od16_1), 4u, cm16, 4u, mat16, 2u, 2u + nb, mm_acc);
                kt->matmul_gf32(make_plane_rows4(od32[0], od32[1], od32[2], od32[3]), 4u, cm32, 4u, mat32, 2u, 2u + nb, mm_acc);
                CHECK(o8 == mm8_ref);
                CHECK(o16_0 == mm16_r0 && o16_1 == mm16_r1);
                for (int q = 0; q < 4; ++q) CHECK(o32[q] == mm32_ref[q]);
            }
        }
    }

    std::printf("[PASS] test_w2_sparse_and_decoupling_kernels (mul_vec rem=1..63 exact alloc, row ops, "
                "dual MAC, GF16 decoupling log_n=15..17, 0..65B XMM sweep)\n");
}

void test_w3f_and_w5k_matmul_gf16(const std::vector<const KernelTable*>& kernels) {
    SplitMix64 rng(0x57334657354B4D4Dull);
    const KernelTable& scalar = detail::get_kernels_scalar();

    // 1. Track W-3 W3-F: tile<2u, 4u> 2x64B unroll boundary sweep (explicitly pairing
    //    len in {127, 128, 129, 256} with nr in {4, 5, 12} in both accumulate modes!).
    {
        auto run_w3f_case = [&](uint32_t nr, uint32_t nc, size_t L, size_t bb) {
            const size_t stride = bb + L + 11u;
            std::vector<uint8_t> s0(static_cast<size_t>(nc) * stride);
            std::vector<uint8_t> s1(static_cast<size_t>(nc) * stride);
            std::vector<uint8_t> d_init0(static_cast<size_t>(nr) * stride);
            std::vector<uint8_t> d_init1(static_cast<size_t>(nr) * stride);
            fill_random(s0, rng);
            fill_random(s1, rng);
            fill_random(d_init0, rng);
            fill_random(d_init1, rng);
            std::vector<uint16_t> mat(static_cast<size_t>(nr) * nc);
            for (size_t i = 0u; i < mat.size(); ++i) mat[i] = rng.next16();
            std::vector<const uint8_t*> sp0(nc), sp1(nc);
            for (uint32_t c = 0u; c < nc; ++c) {
                sp0[c] = s0.data() + static_cast<size_t>(c) * stride;
                sp1[c] = s1.data() + static_cast<size_t>(c) * stride;
            }
            const ConstPlaneRows spr = make_const_plane_rows2(sp0.data(), sp1.data());
            for (bool acc : {false, true}) {
                std::vector<uint8_t> r0 = d_init0, r1 = d_init1;
                std::vector<uint8_t*> rp0(nr), rp1(nr);
                for (uint32_t r = 0u; r < nr; ++r) {
                    rp0[r] = r0.data() + static_cast<size_t>(r) * stride;
                    rp1[r] = r1.data() + static_cast<size_t>(r) * stride;
                }
                scalar.matmul_gf16(make_plane_rows2(rp0.data(), rp1.data()), nr, spr, nc,
                                   mat.data(), bb, bb + L, acc);
                for (const KernelTable* kt : kernels) {
                    std::vector<uint8_t> o0 = d_init0, o1 = d_init1;
                    std::vector<uint8_t*> op0(nr), op1(nr);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        op0[r] = o0.data() + static_cast<size_t>(r) * stride;
                        op1[r] = o1.data() + static_cast<size_t>(r) * stride;
                    }
                    kt->matmul_gf16(make_plane_rows2(op0.data(), op1.data()), nr, spr, nc,
                                    mat.data(), bb, bb + L, acc);
                    CHECK(o0 == r0 && o1 == r1);
                }
            }
        };
        const uint32_t dsts[] = {4u, 5u, 8u, 12u, 17u};
        const uint32_t srcs[] = {1u, 2u, 3u, 15u, 16u, 17u, 32u, 33u, 64u};
        const size_t lens[] = {63u, 64u, 65u, 127u, 128u, 129u, 255u, 256u, 257u, 1280u};
        for (size_t li = 0u; li < sizeof(lens) / sizeof(lens[0]); ++li) {
            run_w3f_case(dsts[li % (sizeof(dsts) / sizeof(dsts[0]))],
                         srcs[li % (sizeof(srcs) / sizeof(srcs[0]))],
                         lens[li], (li & 1u) ? size_t{5u} : size_t{0u});
        }
        // Explicit W3-F 4-row tile_u<2, 4> exact unroll boundaries (127/128/129/256 x nr=4/5/12).
        for (size_t L : {size_t{127u}, size_t{128u}, size_t{129u}, size_t{256u}}) {
            for (uint32_t nr : {uint32_t{4u}, uint32_t{5u}, uint32_t{12u}}) {
                run_w3f_case(nr, (L == 128u) ? 33u : 17u, L, (nr == 5u) ? size_t{3u} : size_t{0u});
            }
        }
    }

    // 2. Track W-5 +K: num_dst == 1, len in {31, 32, 33, 63, 64, 65}, odd num_src > 32 up to 513,
    //    accumulate false/true, split & strided PlaneRows, unaligned ptrs, nonzero byte_begin, canaries!
    {
        const size_t lens[] = {31u, 32u, 33u, 63u, 64u, 65u};
        const uint32_t nsrcs[] = {0u, 1u, 2u, 3u, 15u, 16u, 17u, 32u, 33u, 64u, 128u, 129u, 257u, 513u};
        const size_t bbs[] = {0u, 7u, 33u};
        for (size_t L : lens) {
            for (uint32_t nc : nsrcs) {
                const size_t bb = bbs[(L + nc) % (sizeof(bbs) / sizeof(bbs[0]))];
                const size_t align_skew = (nc & 1u) ? size_t{3u} : size_t{1u};
                const size_t pstride = bb + L + 19u;
                const size_t alloc_nc = std::max<size_t>(size_t{1u}, nc);
                std::vector<uint8_t> s_split0(alloc_nc * pstride + align_skew);
                std::vector<uint8_t> s_split1(alloc_nc * pstride + align_skew);
                std::vector<uint8_t> s_strided(alloc_nc * 2u * pstride + align_skew);
                fill_random(s_split0, rng);
                fill_random(s_split1, rng);
                for (uint32_t c = 0u; c < nc; ++c) {
                    std::memcpy(s_strided.data() + align_skew + static_cast<size_t>(c) * 2u * pstride,
                                s_split0.data() + align_skew + static_cast<size_t>(c) * pstride, pstride);
                    std::memcpy(s_strided.data() + align_skew + static_cast<size_t>(c) * 2u * pstride + pstride,
                                s_split1.data() + align_skew + static_cast<size_t>(c) * pstride, pstride);
                }
                std::vector<uint16_t> mat(alloc_nc);
                for (uint32_t c = 0u; c < nc; ++c) {
                    mat[c] = (c % 11u == 0u) ? uint16_t{0u} : ((c % 11u == 1u) ? uint16_t{1u} : rng.next16());
                }
                std::vector<const uint8_t*> sp0(alloc_nc), sp1(alloc_nc), sp_st(alloc_nc);
                for (uint32_t c = 0u; c < nc; ++c) {
                    sp0[c] = s_split0.data() + align_skew + static_cast<size_t>(c) * pstride;
                    sp1[c] = s_split1.data() + align_skew + static_cast<size_t>(c) * pstride;
                    sp_st[c] = s_strided.data() + align_skew + static_cast<size_t>(c) * 2u * pstride;
                }
                const ConstPlaneRows spr_split = make_const_plane_rows2(sp0.data(), sp1.data());
                const ConstPlaneRows spr_strided = make_const_plane_rows_strided(sp_st.data(), pstride);

                std::vector<uint8_t> d_init0(pstride + align_skew, 0xA7u);
                std::vector<uint8_t> d_init1(pstride + align_skew, 0xB8u);
                // Distinct per-byte random values in active [bb, bb + L) so lane-broadcast bugs
                // cannot hide under accumulate = true (fixed 0xA7/0xB8 canaries surround the range!).
                for (size_t b = bb; b < bb + L; ++b) {
                    d_init0[align_skew + b] = rng.next8();
                    d_init1[align_skew + b] = rng.next8();
                }
                for (bool acc : {false, true}) {
                    std::vector<uint8_t> r0 = d_init0, r1 = d_init1;
                    uint8_t* rp0[1] = {r0.data() + align_skew};
                    uint8_t* rp1[1] = {r1.data() + align_skew};
                    scalar.matmul_gf16(make_plane_rows2(rp0, rp1), 1u, spr_split, nc,
                                       mat.data(), bb, bb + L, acc);
                    for (const KernelTable* kt : kernels) {
                        // Split PlaneRows
                        std::vector<uint8_t> o0 = d_init0, o1 = d_init1;
                        uint8_t* op0[1] = {o0.data() + align_skew};
                        uint8_t* op1[1] = {o1.data() + align_skew};
                        kt->matmul_gf16(make_plane_rows2(op0, op1), 1u, spr_split, nc,
                                        mat.data(), bb, bb + L, acc);
                        CHECK(o0 == r0 && o1 == r1);
                        // Strided PlaneRows
                        std::vector<uint8_t> ost(2u * pstride + align_skew, 0x5Cu);
                        std::memcpy(ost.data() + align_skew, d_init0.data() + align_skew, pstride);
                        std::memcpy(ost.data() + align_skew + pstride, d_init1.data() + align_skew, pstride);
                        uint8_t* ostp[1] = {ost.data() + align_skew};
                        kt->matmul_gf16(make_plane_rows_strided(ostp, pstride), 1u, spr_strided, nc,
                                        mat.data(), bb, bb + L, acc);
                        CHECK(std::memcmp(ost.data() + align_skew, r0.data() + align_skew, pstride) == 0);
                        CHECK(std::memcmp(ost.data() + align_skew + pstride, r1.data() + align_skew, pstride) == 0);
                        for (size_t b = 0u; b < align_skew; ++b) CHECK(ost[b] == 0x5Cu);
                    }
                }
            }
        }
    }

    std::printf("[PASS] test_w3f_and_w5k_matmul_gf16 (W3-F 127/128/129 unroll + W-5 +K num_dst=1 len=32/64 split/strided)\n");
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

        // 5. Element-wise 1D kernels: 65,536-element batch inversion + 1D GF(2^16) LCH-FFT (2^16)
        double ginv16 = 0.0;
        double ginv32 = 0.0;
        double us_fft1d = 0.0;
        {
            const size_t n = 65536u;
            std::vector<uint16_t> a16(n);
            std::vector<uint32_t> a32(n);
            for (size_t i = 0u; i < n; ++i) {
                a16[i] = rng.next16();
                a32[i] = rng.next32();
            }
            std::vector<uint16_t> o16(n);
            std::vector<uint32_t> o32(n);
            const int iters = (kt->isa == IsaLevel::Scalar) ? 4 : 64;
            kt->batch_inv_gf16(a16.data(), o16.data(), n);
            auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) kt->batch_inv_gf16(a16.data(), o16.data(), n);
            ginv16 = (static_cast<double>(n) * iters) /
                     (std::chrono::duration<double>(Clock::now() - t0).count() * 1e9);
            kt->batch_inv_gf32(a32.data(), o32.data(), n);
            t0 = Clock::now();
            for (int it = 0; it < iters; ++it) kt->batch_inv_gf32(a32.data(), o32.data(), n);
            ginv32 = (static_cast<double>(n) * iters) /
                     (std::chrono::duration<double>(Clock::now() - t0).count() * 1e9);
            kt->lch_fft_1d_gf16(a16.data(), 16u, 0x1234u);
            t0 = Clock::now();
            for (int it = 0; it < iters; ++it) kt->lch_fft_1d_gf16(a16.data(), 16u, 0x1234u);
            us_fft1d = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / iters;
        }

        std::printf("  %-12s | GF8 FFT(256): %6.2f GB/s | PhiLCH16(4K): %5.2f GB/s | PhiLCH32(4K): %5.2f GB/s | MatMul16(32x32): %5.2f GB/s\n",
                    kt->name, gbps_gf8, gbps_gf16, gbps_gf32, gbps_mm16);
        std::printf("  %-12s | inv16(64K): %6.2f Ginv/s | inv32(64K): %6.2f Ginv/s | FFT1D16(2^16): %8.2f us\n",
                    kt->name, ginv16, ginv32, us_fft1d);
    }
}

void test_baseline_ctz_and_tower_helpers() {
    std::printf("[PASS2] Testing baseline_ctz{32,64,_size} & constexpr/runtime tower helpers...\n");
    static_assert(baseline_ctz32(0u) == 32u);
    static_assert(baseline_ctz32(1u) == 0u);
    static_assert(baseline_ctz32(2u) == 1u);
    static_assert(baseline_ctz32(0x80000000u) == 31u);
    static_assert(baseline_ctz32(0xFFFF0000u) == 16u);
    static_assert(baseline_ctz64(0ull) == 64u);
    static_assert(baseline_ctz64(1ull) == 0u);
    static_assert(baseline_ctz64(uint64_t{1u} << 31u) == 31u);
    static_assert(baseline_ctz64(uint64_t{1u} << 32u) == 32u);
    static_assert(baseline_ctz64(uint64_t{1u} << 63u) == 63u);
    static_assert(baseline_ctz_size(0u) == sizeof(size_t) * 8u);
    static_assert(inv_pow2_mod255(1u) == 1u && inv_pow2_mod255(2u) == 128u &&
                  inv_pow2_mod255(256u) == 1u);
    static_assert(inv_pow2_mod65535(1u) == 1u && inv_pow2_mod65535(2u) == 32768u &&
                  inv_pow2_mod65535(65536u) == 1u);
    static_assert(eval_s_omega(0u, 0x12345678u) == omega32(0x12345678u));

    volatile uint32_t z32 = 0u;
    CHECK(baseline_ctz32(z32) == 32u);
    for (uint32_t b = 0u; b < 32u; ++b) {
        volatile uint32_t v1 = uint32_t{1u} << b;
        volatile uint32_t v2 = (uint32_t{0xA5A5A5A5u} << b) | (uint32_t{1u} << b);
        CHECK(baseline_ctz32(v1) == b);
        CHECK(baseline_ctz32(v2) == b);
    }
    volatile uint64_t z64 = 0ull;
    CHECK(baseline_ctz64(z64) == 64u);
    for (uint32_t b = 0u; b < 64u; ++b) {
        volatile uint64_t v1 = uint64_t{1u} << b;
        volatile uint64_t v2 = (uint64_t{0xA5A5A5A5A5A5A5A5ull} << b) | (uint64_t{1u} << b);
        CHECK(baseline_ctz64(v1) == b);
        CHECK(baseline_ctz64(v2) == b);
    }
    for (uint32_t k = 0u; k < 16u; ++k) {
        volatile size_t n = size_t{1u} << k;
        CHECK(baseline_ctz_size(n) == k);
        CHECK(mul_mod255(canon_mod255(static_cast<uint32_t>(n)), inv_pow2_mod255(n)) == 1u);
        CHECK(mul_mod65535(canon_mod65535(static_cast<uint32_t>(n)), inv_pow2_mod65535(n)) == 1u);
    }
}

void test_gf8_0x11d_exhaustive_cross_isa(const std::vector<const KernelTable*>& kernels) {
    std::printf("[0x11D] Exhaustive 65,536-pair GF(2^8) 0x11D algebraic, involution, PMULL & cross-ISA parity...\n");
    // 1. Direct shift-and-XOR reference for 0x11D (x^8 + x^4 + x^3 + x^2 + 1) and 0x11B.
    auto ref_mul_poly = [](uint8_t a, uint8_t b, uint8_t red) noexcept -> uint8_t {
        uint8_t acc = 0u;
        uint8_t cur = a;
        for (int i = 0; i < 8; ++i) {
            if (((b >> i) & 1u) != 0u) acc ^= cur;
            const bool hi = (cur & 0x80u) != 0u;
            cur = static_cast<uint8_t>(cur << 1u);
            if (hi) cur ^= red;
        }
        return acc;
    };
    auto apply_mat = [](uint64_t mat, uint8_t x) noexcept -> uint8_t {
        uint8_t out = 0u;
        for (uint32_t row = 0u; row < 8u; ++row) {
            const uint8_t m = static_cast<uint8_t>((mat >> (8u * (7u - row))) & 0xFFu);
            uint8_t prod = static_cast<uint8_t>(m & x);
            prod ^= static_cast<uint8_t>(prod >> 4u);
            prod ^= static_cast<uint8_t>(prod >> 2u);
            prod ^= static_cast<uint8_t>(prod >> 1u);
            out = static_cast<uint8_t>(out | ((prod & 1u) << row));
        }
        return out;
    };
    // Exact NEON two-step carryless PMULL.P8 + 16-entry LUT reduction emulator for 0x1D.
    uint8_t pmull_red_lut[16]{};
    for (uint32_t hi = 0u; hi < 16u; ++hi) {
        uint8_t r = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (((hi >> b) & 1u) != 0u) r ^= static_cast<uint8_t>(0x1Du << b);
        }
        pmull_red_lut[hi] = r;
    }
    auto emu_neon_pmull_11d = [&](uint8_t a, uint8_t b) noexcept -> uint8_t {
        uint16_t p = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (((b >> i) & 1u) != 0u) p ^= static_cast<uint16_t>(uint16_t{a} << i);
        }
        const uint8_t p_lo = static_cast<uint8_t>(p & 0xFFu);
        const uint8_t p_hi = static_cast<uint8_t>(p >> 8u);
        const uint8_t mid = pmull_red_lut[p_hi >> 4u];
        const uint8_t t = static_cast<uint8_t>((p_hi & 0x0Fu) ^ (mid >> 4u));
        const uint8_t r_lo = pmull_red_lut[t];
        const uint8_t mid_lo = static_cast<uint8_t>((mid & 0x0Fu) << 4u);
        return static_cast<uint8_t>(p_lo ^ mid_lo ^ r_lo);
    };

    // 2. Algebraic invariants: ord(0x02) == 255, Tr(0x20) == 1, Tr_GF16(0x2000) == 1, 0x53^-1 == 0x8C.
    uint8_t cur = 1u;
    for (uint32_t i = 1u; i < 255u; ++i) {
        cur = gf8_mul(cur, 0x02u);
        CHECK(cur != 1u);
    }
    CHECK(gf8_mul(cur, 0x02u) == 1u);
    uint8_t tr20 = 0u;
    uint8_t sq = 0x20u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        tr20 ^= sq;
        sq = gf8_mul(sq, sq);
    }
    CHECK(tr20 == 1u);
    uint16_t tr16 = 0u;
    uint16_t sq16 = 0x2000u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        tr16 ^= sq16;
        sq16 = gf16_mul(sq16, sq16);
    }
    CHECK(tr16 == 1u);
    CHECK(gf8_inv(0x53u) == 0x8Cu);
    CHECK(gf8_mul(0x57u, 0x83u) == 0x31u);

    // 3. Exhaustive 256-entry inverse + Pascal involution T^2 = I + 65,536-pair checks.
    for (uint32_t a = 0u; a < 256u; ++a) {
        const uint8_t ua = static_cast<uint8_t>(a);
        const uint8_t ta = apply_mat(kPascalIso11B11D, ua);
        CHECK(apply_mat(kPascalIso11B11D, ta) == ua);
        if (a == 0u) {
            CHECK(gf8_inv(0u) == 0u);
        } else {
            CHECK(ref_mul_poly(ua, gf8_inv(ua), 0x1Du) == 1u);
        }
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint8_t ub = static_cast<uint8_t>(b);
            const uint8_t want = ref_mul_poly(ua, ub, 0x1Du);
            CHECK(gf8_mul(ua, ub) == want);
            CHECK(emu_neon_pmull_11d(ua, ub) == want);
            const uint8_t tb = apply_mat(kPascalIso11B11D, ub);
            CHECK(apply_mat(kPascalIso11B11D, ref_mul_poly(ta, tb, 0x1Bu)) == want);
        }
    }

    // 4. Exhaustive 65,536-pair SIMD parity across ALL available host ISAs (scale_gf8 & mul_add_gf8).
    alignas(64) uint8_t all_bytes[256];
    alignas(64) uint8_t base_acc[256];
    for (uint32_t i = 0u; i < 256u; ++i) {
        all_bytes[i] = static_cast<uint8_t>(i);
        base_acc[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }
    for (uint32_t c = 0u; c < 256u; ++c) {
        alignas(64) uint8_t ref_scale[256];
        alignas(64) uint8_t ref_madd[256];
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint8_t p = ref_mul_poly(static_cast<uint8_t>(i), static_cast<uint8_t>(c), 0x1Du);
            ref_scale[i] = p;
            ref_madd[i] = static_cast<uint8_t>(base_acc[i] ^ p);
        }
        for (const KernelTable* kt : kernels) {
            alignas(64) uint8_t got_scale[256];
            alignas(64) uint8_t got_madd[256];
            std::memcpy(got_madd, base_acc, 256u);
            kt->scale_gf8(got_scale, all_bytes, static_cast<uint8_t>(c), 256u);
            kt->mul_add_gf8(got_madd, all_bytes, static_cast<uint8_t>(c), 256u);
            CHECK(std::memcmp(got_scale, ref_scale, 256u) == 0);
            CHECK(std::memcmp(got_madd, ref_madd, 256u) == 0);
        }
    }
    std::printf("  -> PASS (65,536 pairs x %zu ISAs + Pascal T^2=I + NEON PMULL.P8 0x1D oracle)\n",
                kernels.size());
}

}  // namespace

int main() {
    const auto dispatch_kernels = collect_available_kernels();
    const auto kernels = collect_all_testable_kernels();
    CHECK(!dispatch_kernels.empty() && !kernels.empty());
    test_baseline_ctz_and_tower_helpers();
    test_gf8_0x11d_exhaustive_cross_isa(kernels);
    test_dispatch(dispatch_kernels);
    test_affine_and_gf8_primitives(kernels);
    test_vector_and_r2_primitives(kernels);
    test_matmul(kernels);
    test_full_fft_ifft(kernels);
    test_ifft_pruned(kernels);
    test_output_pruned_fft(kernels);
    test_ifft_online(kernels);
    test_deriv_novel(kernels);
    test_guard_bands_and_edge_cases(kernels);
    test_elementwise_1d_kernels(kernels);
    verify_phase4b_dispatch_slots(kernels, /*require_native_simd=*/true);
    test_w1_eval_point_and_small_subcoset(kernels);
    test_w2_sparse_and_decoupling_kernels(kernels);
    test_w3f_and_w5k_matmul_gf16(kernels);
    run_microbench(kernels);
    std::printf("\nALL KERNEL TESTS PASSED!\n");
    return 0;
}
