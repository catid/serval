// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive verification of novel-basis polynomial arithmetic, binary
// subproduct trees, O(k log^2 k) multipoint evaluation & derivatives,
// Mode 1 Swap-Ratio locator synthesis (incl. e0 == K == T & scattered
// coordinates up to 5,000,000), Regime C frequency-cached payload merges,
// and Mode 2 Stage 3 closed-form Cauchy burst weights across GF(2^8),
// GF(2^16), and GF(2^32).

#include "cheetah_rateless.hpp"
#include "poly/poly_trees.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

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

template <typename T>
struct TestField;

template <>
struct TestField<uint8_t> {
    static constexpr serval::Tier kTier = serval::Tier::Tier8;
    static inline uint8_t mul(uint8_t a, uint8_t b) noexcept { return serval::gf8_mul(a, b); }
    static inline uint8_t inv(uint8_t a) noexcept { return serval::gf8_inv(a); }
    static inline uint8_t omega(uint32_t idx) noexcept { return serval::omega8(static_cast<uint8_t>(idx)); }
    static inline uint8_t eval_s(uint32_t j, uint8_t x) noexcept { return serval::eval_s_gf8(j, x); }
    static inline uint8_t rand_elem(SplitMix64& r) noexcept { return r.next_u8(); }
};

template <>
struct TestField<uint16_t> {
    static constexpr serval::Tier kTier = serval::Tier::Tier16;
    static inline uint16_t mul(uint16_t a, uint16_t b) noexcept { return serval::gf16_mul_log(a, b); }
    static inline uint16_t inv(uint16_t a) noexcept { return serval::gf16_inv_log(a); }
    static inline uint16_t omega(uint32_t idx) noexcept { return serval::omega16(static_cast<uint16_t>(idx)); }
    static inline uint16_t eval_s(uint32_t j, uint16_t x) noexcept { return serval::eval_s_gf16(j, x); }
    static inline uint16_t rand_elem(SplitMix64& r) noexcept { return r.next_u16(); }
};

template <>
struct TestField<uint32_t> {
    static constexpr serval::Tier kTier = serval::Tier::Tier32;
    static inline uint32_t mul(uint32_t a, uint32_t b) noexcept { return serval::gf32_mul(a, b); }
    static inline uint32_t inv(uint32_t a) noexcept { return serval::gf32_inv(a); }
    static inline uint32_t omega(uint32_t idx) noexcept { return serval::omega32(idx); }
    static inline uint32_t eval_s(uint32_t j, uint32_t x) noexcept { return serval::eval_s_gf32(j, x); }
    static inline uint32_t rand_elem(SplitMix64& r) noexcept { return r.next_u32(); }
};

template <typename T>
T eval_monomial_horner(const T* m, size_t len, T x) noexcept {
    T acc = 0u;
    for (size_t i = len; i-- > 0u;) {
        acc = static_cast<T>(TestField<T>::mul(acc, x) ^ m[i]);
    }
    return acc;
}

template <typename T>
T eval_novel_bruteforce(const T* c, size_t len, T x) noexcept {
    T acc = 0u;
    for (size_t k = 0u; k < len; ++k) {
        if (c[k] == 0u) continue;
        T basis = T{1};
        size_t bits = k;
        while (bits != 0u) {
            const uint32_t j = static_cast<uint32_t>(std::countr_zero(bits));
            basis = TestField<T>::mul(basis, TestField<T>::eval_s(j, x));
            bits &= bits - 1u;
        }
        acc = static_cast<T>(acc ^ TestField<T>::mul(c[k], basis));
    }
    return acc;
}

// ============================================================================
// Test 1: Basis Switch, Formal Derivative, Coset Folding, Mul & Remainder
// ============================================================================
template <typename T>
void test_poly_primitives_t(const char* name, uint64_t seed) {
    using namespace serval;
    using namespace serval::poly;

    SplitMix64 rng(seed);
    Workspace ws(4u * 1024u * 1024u);
    const uint64_t init_allocs = ws.heap_allocations();

    auto novel_to_mon = [](T* p, size_t n) {
        if constexpr (std::is_same_v<T, uint8_t>) novel_to_monomial_gf8(p, n);
        else if constexpr (std::is_same_v<T, uint16_t>) novel_to_monomial_gf16(p, n);
        else novel_to_monomial_gf32(p, n);
    };
    auto mon_to_novel = [](T* p, size_t n) {
        if constexpr (std::is_same_v<T, uint8_t>) monomial_to_novel_gf8(p, n);
        else if constexpr (std::is_same_v<T, uint16_t>) monomial_to_novel_gf16(p, n);
        else monomial_to_novel_gf32(p, n);
    };
    auto deriv_novel = [](T* p, size_t len) {
        if constexpr (std::is_same_v<T, uint8_t>) deriv_novel_scalar_gf8(p, len);
        else if constexpr (std::is_same_v<T, uint16_t>) deriv_novel_scalar_gf16(p, len);
        else deriv_novel_scalar_gf32(p, len);
    };
    auto eval_single = [](const T* p, size_t len, T x) -> T {
        if constexpr (std::is_same_v<T, uint8_t>) return eval_novel_single_gf8(p, len, x);
        else if constexpr (std::is_same_v<T, uint16_t>) return eval_novel_single_gf16(p, len, x);
        else return eval_novel_single_gf32(p, len, x);
    };
    auto fold_coset = [](const T* p, size_t len, uint32_t q, T sh, T* out) {
        if constexpr (std::is_same_v<T, uint8_t>) fold_poly_to_coset_gf8(p, len, q, sh, out);
        else if constexpr (std::is_same_v<T, uint16_t>) fold_poly_to_coset_gf16(p, len, q, sh, out);
        else fold_poly_to_coset_gf32(p, len, q, sh, out);
    };
    auto lch_fft = [](T* p, uint32_t n, T sh) {
        if constexpr (std::is_same_v<T, uint8_t>) lch_fft_scalar_gf8(p, n, sh);
        else if constexpr (std::is_same_v<T, uint16_t>) lch_fft_scalar_gf16(p, n, sh);
        else lch_fft_scalar_gf32(p, n, sh);
    };
    auto lch_ifft = [](T* p, uint32_t n, T sh) {
        if constexpr (std::is_same_v<T, uint8_t>) lch_ifft_scalar_gf8(p, n, sh);
        else if constexpr (std::is_same_v<T, uint16_t>) lch_ifft_scalar_gf16(p, n, sh);
        else lch_ifft_scalar_gf32(p, n, sh);
    };
    auto poly_mul = [&](const T* a, size_t la, const T* b, size_t lb, T* out) -> bool {
        if constexpr (std::is_same_v<T, uint8_t>) return poly_mul_novel_gf8(a, la, b, lb, out, ws);
        else if constexpr (std::is_same_v<T, uint16_t>) return poly_mul_novel_gf16(a, la, b, lb, out, ws);
        else return poly_mul_novel_gf32(a, la, b, lb, out, ws);
    };
    auto poly_mul_monic = [&](const T* a, size_t da, const T* b, size_t db, T* out) -> bool {
        if constexpr (std::is_same_v<T, uint8_t>) return poly_mul_monic_novel_gf8(a, da, b, db, out, ws);
        else if constexpr (std::is_same_v<T, uint16_t>) return poly_mul_monic_novel_gf16(a, da, b, db, out, ws);
        else return poly_mul_monic_novel_gf32(a, da, b, db, out, ws);
    };
    auto poly_rem = [&](const T* a, size_t la, const T* m, size_t dm, T* out) -> bool {
        if constexpr (std::is_same_v<T, uint8_t>) return poly_rem_novel_gf8(a, la, m, dm, out, ws);
        else if constexpr (std::is_same_v<T, uint16_t>) return poly_rem_novel_gf16(a, la, m, dm, out, ws);
        else return poly_rem_novel_gf32(a, la, m, dm, out, ws);
    };

    // 1a. novel <-> monomial round-trip & evaluation equivalence
    for (size_t n : {size_t{1}, size_t{2}, size_t{4}, size_t{8}, size_t{16}, size_t{64}, size_t{256}}) {
        std::vector<T> orig(n);
        for (size_t i = 0u; i < n; ++i) orig[i] = TestField<T>::rand_elem(rng);
        std::vector<T> mon = orig;
        novel_to_mon(mon.data(), n);

        for (int probe = 0; probe < 8; ++probe) {
            const T x = TestField<T>::rand_elem(rng);
            const T v_nov = eval_single(orig.data(), n, x);
            const T v_mon = eval_monomial_horner(mon.data(), n, x);
            REQUIRE(v_nov == v_mon);
            if (n <= 64u && probe < 2) {
                REQUIRE(v_nov == eval_novel_bruteforce(orig.data(), n, x));
            }
        }
        mon_to_novel(mon.data(), n);
        REQUIRE(mon == orig);
    }

    // 1b. Zero-multiply formal derivative across arbitrary non-pow2 lengths (incl. T + 1!)
    for (size_t len : {size_t{1}, size_t{2}, size_t{3}, size_t{5}, size_t{17}, size_t{65}, size_t{257}}) {
        std::vector<T> p(len);
        for (size_t i = 0u; i < len; ++i) p[i] = TestField<T>::rand_elem(rng);
        std::vector<T> dp = p;
        deriv_novel(dp.data(), len);

        // Reference via monomial derivative: (sum m_k x^k)' = sum m_{2k+1} x^{2k}
        const size_t p2 = static_cast<size_t>(next_pow2(static_cast<uint32_t>(len)));
        std::vector<T> mon(p2, T{0});
        std::memcpy(mon.data(), p.data(), len * sizeof(T));
        novel_to_mon(mon.data(), p2);
        std::vector<T> dmon(p2, T{0});
        for (size_t k = 1u; k < len; k += 2u) {
            dmon[k - 1u] = mon[k];
        }
        mon_to_novel(dmon.data(), p2);
        for (size_t i = 0u; i < len; ++i) {
            REQUIRE(dp[i] == dmon[i]);
        }
    }

    // 1c. LCH FFT <-> IFFT round-trip & fold_poly_to_coset for len < N, len == N+1, len > 2N
    for (uint32_t q : {uint32_t{2}, uint32_t{4}, uint32_t{6}}) {
        const uint32_t N = uint32_t{1u} << q;
        const T shift = TestField<T>::rand_elem(rng);
        for (size_t len : {size_t{N - 1}, size_t{N}, size_t{N + 1}, size_t{3 * N + 5}}) {
            std::vector<T> p(len);
            for (size_t i = 0u; i < len; ++i) p[i] = TestField<T>::rand_elem(rng);
            std::vector<T> coset(N);
            fold_coset(p.data(), len, q, shift, coset.data());
            std::vector<T> evals = coset;
            lch_fft(evals.data(), N, shift);
            for (uint32_t i = 0u; i < N; ++i) {
                const T xi = static_cast<T>(shift ^ TestField<T>::omega(i));
                REQUIRE(evals[i] == eval_single(p.data(), len, xi));
            }
            lch_ifft(evals.data(), N, shift);
            REQUIRE(evals == coset);
        }
    }

    // 1d. General & Monic multiplication (incl. power-of-two monic boundary deg_c == 256 in GF8!)
    const std::array<std::pair<size_t, size_t>, 6> mul_cases = {{
        {1, 1}, {5, 7}, {17, 33}, {64, 64}, {128, 128}, {95, 113}
    }};
    for (auto [da, db] : mul_cases) {
        std::vector<T> a(da + 1u), b(db + 1u);
        for (size_t i = 0u; i < da; ++i) a[i] = TestField<T>::rand_elem(rng);
        for (size_t i = 0u; i < db; ++i) b[i] = TestField<T>::rand_elem(rng);
        a[da] = T{1};
        b[db] = T{1};

        std::vector<T> out_monic(da + db + 1u), out_gen(da + db + 1u);
        REQUIRE(poly_mul_monic(a.data(), da, b.data(), db, out_monic.data()));
        REQUIRE(poly_mul(a.data(), da + 1u, b.data(), db + 1u, out_gen.data()));
        REQUIRE(out_monic == out_gen);
        REQUIRE(out_monic[da + db] == T{1});

        for (int probe = 0; probe < 12; ++probe) {
            const T x = TestField<T>::rand_elem(rng);
            const T va = eval_single(a.data(), da + 1u, x);
            const T vb = eval_single(b.data(), db + 1u, x);
            const T vc = eval_single(out_monic.data(), da + db + 1u, x);
            REQUIRE(vc == TestField<T>::mul(va, vb));
        }
    }

    // 1e. Exact remainder a(x) mod m(x) (both schoolbook <= 32 and Newton > 32!)
    const std::array<std::pair<size_t, size_t>, 6> rem_cases = {{
        {10, 1}, {25, 13}, {80, 32}, {150, 64}, {240, 100}, {320, 128}
    }};
    for (auto [len_a, deg_m] : rem_cases) {
        if constexpr (std::is_same_v<T, uint8_t>) {
            if (len_a > 256u) continue;
        }
        std::vector<T> a(len_a), m(deg_m + 1u), rem(deg_m);
        for (size_t i = 0u; i < len_a; ++i) a[i] = TestField<T>::rand_elem(rng);
        for (size_t i = 0u; i < deg_m; ++i) m[i] = TestField<T>::rand_elem(rng);
        m[deg_m] = T{1};

        REQUIRE(poly_rem(a.data(), len_a, m.data(), deg_m, rem.data()));

        // Verify via monomial division reference: (a - rem) is exact multiple of m!
        const size_t pa = static_cast<size_t>(next_pow2(static_cast<uint32_t>(len_a)));
        const size_t pm = static_cast<size_t>(next_pow2(static_cast<uint32_t>(deg_m + 1u)));
        std::vector<T> am(pa, T{0}), mm(pm, T{0}), rm(pa, T{0});
        std::memcpy(am.data(), a.data(), len_a * sizeof(T));
        std::memcpy(mm.data(), m.data(), (deg_m + 1u) * sizeof(T));
        std::memcpy(rm.data(), rem.data(), deg_m * sizeof(T));
        novel_to_mon(am.data(), pa);
        novel_to_mon(mm.data(), pm);
        novel_to_mon(rm.data(), pa);

        // Subtract rem from a, then synthetic divide by mm: final remainder must be identically 0!
        for (size_t i = 0u; i < deg_m; ++i) {
            am[i] = static_cast<T>(am[i] ^ rm[i]);
        }
        for (size_t i = len_a; i-- > deg_m;) {
            const T coeff = am[i];
            if (coeff == 0u) continue;
            for (size_t j = 0u; j < deg_m; ++j) {
                am[i - deg_m + j] = static_cast<T>(am[i - deg_m + j] ^ TestField<T>::mul(coeff, mm[j]));
            }
            am[i] = 0u;
        }
        for (size_t i = 0u; i < deg_m; ++i) {
            REQUIRE(am[i] == 0u);
        }
    }

    REQUIRE(ws.used() == 0u);
    REQUIRE(ws.heap_allocations() == init_allocs);
    std::printf("[PASS] %s novel-basis primitives (basis switch, deriv, fold, mul, Newton rem)\n", name);
}

// ============================================================================
// Test 2: Binary Subproduct Trees, Multipoint Eval & Derivative at Roots
// ============================================================================
template <typename T>
void test_subproduct_trees_t(const char* name, const std::vector<uint32_t>& sizes, uint32_t coord_cap, uint64_t seed) {
    using namespace serval;
    using namespace serval::poly;

    SplitMix64 rng(seed);

    for (uint32_t k : sizes) {
        Workspace ws;
        const size_t need = subproduct_tree_workspace_bytes(TestField<T>::kTier, k) +
                            static_cast<size_t>(k + 64u) * sizeof(T) * 4u;
        REQUIRE(ws.reserve(need));
        const uint64_t allocs = ws.heap_allocations();

        // Pick k distinct coordinates in [0, coord_cap)
        std::vector<uint32_t> coords;
        coords.reserve(k);
        std::vector<T> elems;
        elems.reserve(k);
        if (k == coord_cap) {
            for (uint32_t i = 0u; i < k; ++i) {
                coords.push_back(i);
                elems.push_back(TestField<T>::omega(i));
            }
        } else {
            // Deterministic collision-free stride across [0, coord_cap) (hits up to 5,000,000 in GF32!)
            const uint32_t step = std::max<uint32_t>(1u, (coord_cap - 1u) / std::max<uint32_t>(1u, k));
            for (uint32_t i = 0u; i < k; ++i) {
                const uint32_t c = (i * step + (rng.next_u32() % std::max<uint32_t>(1u, step))) % coord_cap;
                coords.push_back(c);
                elems.push_back(TestField<T>::omega(c));
            }
            // Ensure strictly unique
            if (coord_cap == 0xFFFFFFFFu && k >= 1u) {
                coords[k - 1u] = 0xFFFFFFFFu;
                if (k >= 2u) {
                    coords[k - 2u] = 0xFFFFFFF0u;
                }
            }
            std::sort(coords.begin(), coords.end());
            coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
            uint32_t fill = 0u;
            while (coords.size() < k) {
                if (!std::binary_search(coords.begin(), coords.end(), fill)) {
                    coords.push_back(fill);
                    std::sort(coords.begin(), coords.end());
                }
                ++fill;
            }
            elems.resize(k);
            for (uint32_t i = 0u; i < k; ++i) elems[i] = TestField<T>::omega(coords[i]);
        }

        Workspace::Scope scope(ws);
        SubproductTree<T> tree{};
        bool ok = false;
        if constexpr (std::is_same_v<T, uint8_t>) {
            ok = build_subproduct_tree_coords_gf8(coords.data(), k, tree, ws);
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            ok = build_subproduct_tree_coords_gf16(coords.data(), k, tree, ws);
        } else {
            ok = build_subproduct_tree_coords_gf32(coords.data(), k, tree, ws);
        }
        REQUIRE(ok);
        REQUIRE(tree.num_roots == k);
        REQUIRE(tree.root_poly()[k] == T{1});

        // Verify root_poly at random points against brute-force product prod(x ^ r_i)
        for (int probe = 0; probe < 12; ++probe) {
            const T x = TestField<T>::rand_elem(rng);
            T expected = T{1};
            for (uint32_t i = 0u; i < k; ++i) {
                expected = TestField<T>::mul(expected, static_cast<T>(x ^ elems[i]));
            }
            T got = 0u;
            if constexpr (std::is_same_v<T, uint8_t>) {
                got = eval_novel_single_gf8(tree.root_poly(), k + 1u, x);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                got = eval_novel_single_gf16(tree.root_poly(), k + 1u, x);
            } else {
                got = eval_novel_single_gf32(tree.root_poly(), k + 1u, x);
            }
            REQUIRE(got == expected);
        }

        // Verify eval_derivative_at_roots against brute-force prod_{j != i} (r_i ^ r_j)
        std::vector<T> deriv_vals(k);
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(eval_derivative_at_roots_gf8(tree, deriv_vals.data(), ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(eval_derivative_at_roots_gf16(tree, deriv_vals.data(), ws));
        } else {
            REQUIRE(eval_derivative_at_roots_gf32(tree, deriv_vals.data(), ws));
        }
        const uint32_t step = (k <= 256u) ? 1u : (k / 64u);
        for (uint32_t i = 0u; i < k; i += step) {
            T expected = T{1};
            for (uint32_t j = 0u; j < k; ++j) {
                if (j != i) {
                    expected = TestField<T>::mul(expected, static_cast<T>(elems[i] ^ elems[j]));
                }
            }
            REQUIRE(deriv_vals[i] == expected);
        }

        // Verify eval_multipoint_with_tree for a random polynomial of degree > k (tests top mod)
        if (k > 0u) {
            const size_t plen = static_cast<size_t>(k) + 19u;
            std::vector<T> poly(plen);
            for (size_t i = 0u; i < plen; ++i) poly[i] = TestField<T>::rand_elem(rng);
            std::vector<T> mp_out(k);
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(eval_multipoint_with_tree_gf8(poly.data(), plen, tree, mp_out.data(), ws));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                REQUIRE(eval_multipoint_with_tree_gf16(poly.data(), plen, tree, mp_out.data(), ws));
            } else {
                REQUIRE(eval_multipoint_with_tree_gf32(poly.data(), plen, tree, mp_out.data(), ws));
            }
            for (uint32_t i = 0u; i < k; i += step) {
                T expected = 0u;
                if constexpr (std::is_same_v<T, uint8_t>) {
                    expected = eval_novel_single_gf8(poly.data(), plen, elems[i]);
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    expected = eval_novel_single_gf16(poly.data(), plen, elems[i]);
                } else {
                    expected = eval_novel_single_gf32(poly.data(), plen, elems[i]);
                }
                REQUIRE(mp_out[i] == expected);
            }
        }

        REQUIRE(ws.heap_allocations() == allocs);
    }

    std::printf("[PASS] %s subproduct trees, O(k log^2 k) multipoint eval & derivative (coord_cap=%u)\n",
                name, coord_cap);
}

// ============================================================================
// Test 3: Mode 1 Swap-Ratio Locator Synthesis (incl. e0 == K == T & 5M coords)
// ============================================================================
template <typename T>
void verify_swap_ratio_case(uint32_t T_domain,
                            const std::vector<uint32_t>& lost_sys,
                            const std::vector<uint32_t>& repair_coords,
                            bool full_bruteforce = true) {
    using namespace serval;
    using namespace serval::poly;

    const uint32_t e0 = static_cast<uint32_t>(lost_sys.size());
    REQUIRE(repair_coords.size() == e0);

    Workspace ws;
    const size_t req = swap_ratio_locators_workspace_bytes(TestField<T>::kTier, T_domain, e0);
    REQUIRE(ws.reserve(req));
    const uint64_t allocs = ws.heap_allocations();

    SwapRatioLocators<T> loc{};
    bool ok = false;
    if constexpr (std::is_same_v<T, uint8_t>) {
        ok = compute_swap_ratio_locators_gf8(T_domain, lost_sys.data(), repair_coords.data(), e0, loc, ws);
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        ok = compute_swap_ratio_locators_gf16(T_domain, lost_sys.data(), repair_coords.data(), e0, loc, ws);
    } else {
        ok = compute_swap_ratio_locators_gf32(T_domain, lost_sys.data(), repair_coords.data(), e0, loc, ws);
    }
    REQUIRE(ok);
    REQUIRE(ws.heap_allocations() == allocs);

    std::vector<T> l_elems(e0), r_elems(e0);
    for (uint32_t i = 0u; i < e0; ++i) {
        l_elems[i] = TestField<T>::omega(lost_sys[i]);
        r_elems[i] = TestField<T>::omega(repair_coords[i]);
    }

    const uint32_t m_step = full_bruteforce ? 1u : std::max<uint32_t>(1u, T_domain / 64u);
    auto check_sys_slot = [&](uint32_t m) {
        const T xm = TestField<T>::omega(m);
        T exp_l = T{1};
        T exp_r = T{1};
        for (uint32_t i = 0u; i < e0; ++i) {
            const T dl = static_cast<T>(xm ^ l_elems[i]);
            if (dl != 0u) exp_l = TestField<T>::mul(exp_l, dl);
            exp_r = TestField<T>::mul(exp_r, static_cast<T>(xm ^ r_elems[i]));
        }
        REQUIRE(loc.L_sys[m] == exp_l);
        REQUIRE(loc.R_sys[m] == exp_r);
    };
    for (uint32_t m = 0u; m < T_domain; m += m_step) {
        check_sys_slot(m);
    }
    if (!full_bruteforce && e0 > 0u) {
        // Explicitly verify erased roots in lost_sys (all for e0 <= 256, strided + endpoints for huge e0).
        const uint32_t l_step = (e0 <= 256u) ? 1u : (e0 / 32u);
        for (uint32_t j = 0u; j < e0; j += l_step) {
            check_sys_slot(lost_sys[j]);
        }
        check_sys_slot(lost_sys[e0 - 1u]);
    }

    const uint32_t r_step = full_bruteforce ? 1u : std::max<uint32_t>(1u, e0 / 32u);
    auto check_rep_slot = [&](uint32_t j) {
        const T xj = r_elems[j];
        T exp_l = T{1};
        T exp_rd = T{1};
        for (uint32_t i = 0u; i < e0; ++i) {
            exp_l = TestField<T>::mul(exp_l, static_cast<T>(xj ^ l_elems[i]));
            if (i != j) {
                exp_rd = TestField<T>::mul(exp_rd, static_cast<T>(xj ^ r_elems[i]));
            }
        }
        REQUIRE(loc.L_rep[j] == exp_l);
        REQUIRE(loc.R_deriv_rep[j] == exp_rd);
    };
    for (uint32_t j = 0u; j < e0; j += r_step) {
        check_rep_slot(j);
    }
    if (!full_bruteforce && e0 > 0u) {
        check_rep_slot(e0 - 1u);
    }
}

void test_swap_ratio_locators() {
    using namespace serval;
    using namespace serval::poly;
    SplitMix64 rng(0x777788889999AAAAull);

    // 3a. Tier 1 (GF(2^8)): single-block, 2-block, multi-block, and e0 == K == T == 128!
    {
        // T = 1 boundary cases (e0 = 0 and e0 = 1 across all 3 tiers)
        verify_swap_ratio_case<uint8_t>(1u, {}, {});
        verify_swap_ratio_case<uint8_t>(1u, {0u}, {1u});
        verify_swap_ratio_case<uint16_t>(1u, {0u}, {0xFFFFu});
        verify_swap_ratio_case<uint32_t>(1u, {0u}, {0xFFFFFFFFu});
        // e0 = 0
        verify_swap_ratio_case<uint8_t>(64u, {}, {});
        // e0 = 1 (golden T=2, erase 0, repair r=4!)
        verify_swap_ratio_case<uint8_t>(2u, {0u}, {4u});
        // e0 = 40, T = 64, single block (blk=1 cached ks1_hat + blk=2 uncached), run twice for immutability!
        {
            std::vector<uint32_t> L, R1, R2;
            for (uint32_t i = 0u; i < 40u; ++i) {
                L.push_back(i);
                R1.push_back(64u + i);
                R2.push_back(128u + i);
            }
            verify_swap_ratio_case<uint8_t>(64u, L, R1);
            verify_swap_ratio_case<uint8_t>(64u, L, R1);
            verify_swap_ratio_case<uint8_t>(64u, L, R2);
        }
        // e0 = 40, T = 64, 2 blocks: (blk=1, blk=3) AND (blk=2, blk=3 -> blk0^blk1==1 cached krel_hat!)
        {
            std::vector<uint32_t> L, R, R23;
            for (uint32_t i = 0u; i < 20u; ++i) {
                L.push_back(i * 2u);
                R.push_back(64u + i);
                R23.push_back(128u + i);
            }
            for (uint32_t i = 0u; i < 20u; ++i) {
                L.push_back(i * 2u + 1u);
                R.push_back(192u + i * 2u);
                R23.push_back(192u + i * 2u);
            }
            verify_swap_ratio_case<uint8_t>(64u, L, R);
            verify_swap_ratio_case<uint8_t>(64u, L, R);
            verify_swap_ratio_case<uint8_t>(64u, L, R23);
            verify_swap_ratio_case<uint8_t>(64u, L, R23);
        }
        // e0 = 45, T = 64, 3 blocks (blk=1, 2, 3 -> subproduct tree path)
        {
            std::vector<uint32_t> L, R;
            for (uint32_t i = 0u; i < 45u; ++i) L.push_back(i + 5u);
            for (uint32_t i = 0u; i < 15u; ++i) R.push_back(64u + i * 3u);
            for (uint32_t i = 0u; i < 15u; ++i) R.push_back(128u + i * 2u + 1u);
            for (uint32_t i = 0u; i < 15u; ++i) R.push_back(192u + i * 4u);
            verify_swap_ratio_case<uint8_t>(64u, L, R);
        }
        // e0 == K == T == 128 (100% systematic loss!)
        {
            std::vector<uint32_t> L(128u), R(128u);
            for (uint32_t i = 0u; i < 128u; ++i) { L[i] = i; R[i] = 128u + i; }
            verify_swap_ratio_case<uint8_t>(128u, L, R);
        }
    }

    // 3b. Tier 2 (GF(2^16)): Regime A, single-block FWHT, 2-block FWHT, multi-block tree, e0 == T!
    {
        verify_swap_ratio_case<uint16_t>(256u, {}, {});
        // Single block (T = 256, e0 = 100) + K=1024 workloads (direct e0=24, 1-block blk=1 cached, blk=2 uncached)
        {
            std::vector<uint32_t> L, R;
            for (uint32_t i = 0u; i < 100u; ++i) { L.push_back((i * 2u) % 256u); R.push_back(256u * 17u + i); }
            verify_swap_ratio_case<uint16_t>(256u, L, R);

            // Direct log-domain fastpath (e0 = 24 <= 32, T = 1024)
            std::vector<uint32_t> L24(24u), R24(24u);
            for (uint32_t i = 0u; i < 24u; ++i) { L24[i] = i * 41u + 3u; R24[i] = 1024u + i * 37u; }
            verify_swap_ratio_case<uint16_t>(1024u, L24, R24);

            // Exact K=1024 50% workload: T=1024, e0=507, blk=1 (cached k0_hat & ks1_hat) + blk=2!
            std::vector<uint32_t> L507(507u), R507_b1(507u), R507_b2(507u);
            for (uint32_t i = 0u; i < 507u; ++i) {
                L507[i] = i * 2u + (i & 1u);
                R507_b1[i] = 1024u + i * 2u;
                R507_b2[i] = 2048u + i * 2u;
            }
            verify_swap_ratio_case<uint16_t>(1024u, L507, R507_b1);
            verify_swap_ratio_case<uint16_t>(1024u, L507, R507_b1);
            verify_swap_ratio_case<uint16_t>(1024u, L507, R507_b2);
        }
        // Two blocks (T = 256, e0 = 100): (blk=5,91), (blk=1,5), (blk=5,1), and (blk=2,3 -> blk0^blk1==1!)
        {
            std::vector<uint32_t> L, R;
            for (uint32_t i = 0u; i < 50u; ++i) { L.push_back(i); R.push_back(256u * 5u + i * 3u); }
            for (uint32_t i = 0u; i < 50u; ++i) { L.push_back(100u + i); R.push_back(256u * 91u + i * 2u + 1u); }
            verify_swap_ratio_case<uint16_t>(256u, L, R);

            std::vector<uint32_t> R15(100u), R51(100u), R23(100u);
            for (uint32_t i = 0u; i < 50u; ++i) {
                R15[i] = 256u * 1u + i * 3u;
                R15[50u + i] = 256u * 5u + i * 2u + 1u;
                R51[i] = 256u * 5u + i * 3u;
                R51[50u + i] = 256u * 1u + i * 2u + 1u;
                R23[i] = 256u * 2u + i * 3u;
                R23[50u + i] = 256u * 3u + i * 2u + 1u;
            }
            verify_swap_ratio_case<uint16_t>(256u, L, R15);
            verify_swap_ratio_case<uint16_t>(256u, L, R15);
            verify_swap_ratio_case<uint16_t>(256u, L, R51);
            verify_swap_ratio_case<uint16_t>(256u, L, R51);
            verify_swap_ratio_case<uint16_t>(256u, L, R23);
            verify_swap_ratio_case<uint16_t>(256u, L, R23);
        }
        // Two blocks with OVERLAPPING local offsets (tests 1C log-domain sum at identical u in blk0 & blk1!)
        {
            std::vector<uint32_t> L, R;
            for (uint32_t i = 0u; i < 60u; ++i) { L.push_back(i * 3u % 256u); R.push_back(256u * 5u + i); }
            for (uint32_t i = 0u; i < 60u; ++i) { L.push_back((i * 3u + 1u) % 256u); R.push_back(256u * 91u + i); }
            verify_swap_ratio_case<uint16_t>(256u, L, R);
        }
        // Two blocks with e0 == T == 256 (1C 9-FWHT e0==T path!)
        {
            std::vector<uint32_t> L(256u), R(256u);
            for (uint32_t i = 0u; i < 256u; ++i) {
                L[i] = i;
                R[i] = (i < 128u) ? (256u * 3u + i) : (256u * 77u + (i - 128u));
            }
            verify_swap_ratio_case<uint16_t>(256u, L, R);
        }
        // Scattered across 100 distinct blocks (T = 256, e0 = 100)
        {
            std::vector<uint32_t> L, R;
            for (uint32_t i = 0u; i < 100u; ++i) {
                L.push_back(i * 2u + 1u);
                R.push_back(256u * (i * 2u + 3u) + (rng.next_u32() & 255u));
            }
            verify_swap_ratio_case<uint16_t>(256u, L, R);
        }
        // e0 == K == T == 256 across 4 distinct blocks!
        {
            std::vector<uint32_t> L(256u), R(256u);
            for (uint32_t i = 0u; i < 256u; ++i) {
                L[i] = i;
                R[i] = 256u * (10u + (i & 3u) * 7u) + i;
            }
            verify_swap_ratio_case<uint16_t>(256u, L, R);
        }
    }

    // 3c. Tier 3 (GF(2^32)): 1A (T<=65536), 1B (T=131072..262144), scattered up to 0xFFFFFFFF, e0==T!
    {
        // Verify subfield-collapsed lch_fft_scalar_gf32_from_gf16 across shifts blk=1, 2, 0xFFFF0000, 0xFFFFFFFF.
        {
            constexpr uint32_t kShifts[] = {
                0u, omega32(0x00010000u), omega32(0x00020000u),
                omega32(0xFF000000u), omega32(0xFFFF0000u), 0xFFFFFFFFu,
            };
            for (uint32_t sz : {1u, 2u, 16u, 256u, 1024u}) {
                std::vector<uint16_t> p16(sz);
                for (uint32_t i = 0u; i < sz; ++i) p16[i] = rng.next_u16();
                std::vector<uint32_t> fast32(sz), ref32(sz);
                for (uint32_t sh : kShifts) {
                    lch_fft_scalar_gf32_from_gf16(p16.data(), fast32.data(), sz, sh);
                    for (uint32_t i = 0u; i < sz; ++i) ref32[i] = static_cast<uint32_t>(p16[i]);
                    lch_fft_scalar_gf32(ref32.data(), sz, sh);
                    REQUIRE(fast32 == ref32);
                    // Spot check against direct eval_novel_single_gf32
                    for (uint32_t probe : {0u, sz - 1u, sz / 2u}) {
                        const uint32_t pt = sh ^ omega32(probe);
                        std::vector<uint32_t> p32(sz);
                        for (uint32_t i = 0u; i < sz; ++i) p32[i] = p16[i];
                        REQUIRE(fast32[probe] == eval_novel_single_gf32(p32.data(), sz, pt));
                    }
                }
            }
        }

        // 1A: T = 256, 1-block & 2-block (overlapping local offsets + top-of-2^32 blk = 0xFFFFFF) + full coset!
        {
            // 1-block at top of 2^32 horizon (0xFFFFFF00..0xFFFFFFFF, e0 = 128 -> exercises 1A!)
            std::vector<uint32_t> L(128u), R(128u);
            for (uint32_t i = 0u; i < 128u; ++i) {
                L[i] = i * 2u;
                R[i] = 0xFFFFFF00u + (i * 2u + 1u);
            }
            verify_swap_ratio_case<uint32_t>(256u, L, R);

            // 1-block FULL COSET (e0 == c0 == T == 256 at 0xFFFFFF00..0xFFFFFFFF!)
            std::vector<uint32_t> LF(256u), RF(256u);
            for (uint32_t i = 0u; i < 256u; ++i) {
                LF[i] = i;
                RF[i] = 0xFFFFFF00u + i;
            }
            verify_swap_ratio_case<uint32_t>(256u, LF, RF);

            // 2-block 1A with overlapping local offsets & full 32-bit rel_shift (blk 0x12345 & 0xFFFFFF)
            std::vector<uint32_t> L2(140u), R2(140u);
            for (uint32_t i = 0u; i < 70u; ++i) {
                L2[i] = i;
                R2[i] = (0x12345u << 8u) + i;
            }
            for (uint32_t i = 0u; i < 70u; ++i) {
                L2[70u + i] = 100u + i;
                R2[70u + i] = 0xFFFFFF00u + (i == 69u ? 255u : i);  // overlaps local 0..68 & hits 0xFFFFFFFF!
            }
            verify_swap_ratio_case<uint32_t>(256u, L2, R2);
        }

        // 1A at T = 65536, e0 = 32768 (50% loss, blk = 1 -> zero full GF32 muls in FFT!) + timing check
        {
            std::vector<uint32_t> L(32768u), R(32768u);
            for (uint32_t i = 0u; i < 32768u; ++i) {
                L[i] = i * 2u + (i & 1u);
                R[i] = 65536u + i * 2u;
            }
            const auto t0 = std::chrono::steady_clock::now();
            verify_swap_ratio_case<uint32_t>(65536u, L, R, /*full_bruteforce=*/false);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            std::printf("  [INFO] 1A T=65536 e0=32768 (blk=1) locator+oracle check: %.2f ms\n", ms);
        }

        // 1A at T = 65536, e0 == T == 65536 (1-block full coset at 0xFFFF0000..0xFFFFFFFF!)
        {
            std::vector<uint32_t> L(65536u), R(65536u);
            for (uint32_t i = 0u; i < 65536u; ++i) {
                L[i] = i;
                R[i] = 0xFFFF0000u + i;
            }
            verify_swap_ratio_case<uint32_t>(65536u, L, R, /*full_bruteforce=*/false);
        }

        // 1B at T = 131072 (C = 2): 1-block WITH ONE FULL V_16 SUB-COSET + partial sub-coset (blk reaching 0xFFFFFFFF),
        // PLUS 2-block (C=2, B=2), PLUS full-T (e0 == 131072, 1-blk and 2-blk)!
        {
            std::vector<uint32_t> L, R;
            L.reserve(70000u);
            R.reserve(70000u);
            // Full V_16 sub-coset c=0 in both L and R, plus 4464 in sub-coset c=1 (ending at 0xFFFFFFFF!)
            for (uint32_t u = 0u; u < 65536u; ++u) {
                L.push_back(u);
                R.push_back(0xFFFE0000u + u);
            }
            for (uint32_t u = 0u; u < 4464u; ++u) {
                L.push_back(65536u + u * 13u);
                R.push_back(0xFFFF0000u + (u == 4463u ? 65535u : (u * 13u + 1u)));
            }
            verify_swap_ratio_case<uint32_t>(131072u, L, R, /*full_bruteforce=*/false);

            // C = 2, B = 2 (overlapping local offsets across blk=1 and blk=0x7FFF)
            std::vector<uint32_t> L2(20000u), R2(20000u);
            for (uint32_t i = 0u; i < 10000u; ++i) {
                L2[i] = i * 5u;
                R2[i] = 131072u + i * 7u;
            }
            for (uint32_t i = 0u; i < 10000u; ++i) {
                L2[10000u + i] = 65536u + i * 5u;
                R2[10000u + i] = (i == 9999u) ? 0xFFFFFFFFu : (0xFFFE0000u + i * 7u);
            }
            verify_swap_ratio_case<uint32_t>(131072u, L2, R2, /*full_bruteforce=*/false);

            // C = 2, full-T (e0 == T == 131072): both 1-block (full coset) and 2-block!
            std::vector<uint32_t> LF(131072u), RF1(131072u), RF2(131072u);
            for (uint32_t i = 0u; i < 131072u; ++i) {
                LF[i] = i;
                RF1[i] = 0xFFFE0000u + i;
                RF2[i] = (i < 65536u) ? (131072u + i) : (0xFFFE0000u + i);
            }
            verify_swap_ratio_case<uint32_t>(131072u, LF, RF1, /*full_bruteforce=*/false);
            verify_swap_ratio_case<uint32_t>(131072u, LF, RF2, /*full_bruteforce=*/false);
        }

        // 1B at T = 262144 (C = 4): 1-block 50% loss (e0 = 131072, blk = 1), full V_16 subcoset in C=4,
        // 2-block (blk = 1 & 0x3FFF), and full-T (1-blk)!
        {
            std::vector<uint32_t> L(131072u), R(131072u);
            for (uint32_t i = 0u; i < 131072u; ++i) {
                L[i] = i * 2u;
                R[i] = 262144u + i * 2u + 1u;
            }
            const auto t0 = std::chrono::steady_clock::now();
            verify_swap_ratio_case<uint32_t>(262144u, L, R, /*full_bruteforce=*/false);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            std::printf("  [INFO] 1B T=262144 e0=131072 (C=4, blk=1) locator+oracle check: %.2f ms\n", ms);

            // C = 4 with one FULL V_16 sub-coset (c = 1) + partial sub-coset (c = 3)
            std::vector<uint32_t> Lsub, Rsub;
            Lsub.reserve(66000u);
            Rsub.reserve(66000u);
            for (uint32_t u = 0u; u < 65536u; ++u) {
                Lsub.push_back(65536u + u);
                Rsub.push_back(0xFFFD0000u + u);
            }
            for (uint32_t u = 0u; u < 464u; ++u) {
                Lsub.push_back(196608u + u * 97u);
                Rsub.push_back(0xFFFF0000u + (u == 463u ? 65535u : u * 97u));
            }
            verify_swap_ratio_case<uint32_t>(262144u, Lsub, Rsub, /*full_bruteforce=*/false);

            // 2-block 1B across blk = 1 and top-of-2^32 blk = 0x3FFF (reaching 0xFFFFFFFF!)
            std::vector<uint32_t> L2(32000u), R2(32000u);
            for (uint32_t i = 0u; i < 16000u; ++i) {
                L2[i] = i * 7u;
                R2[i] = 262144u + i * 11u;
            }
            for (uint32_t i = 0u; i < 16000u; ++i) {
                L2[16000u + i] = 131072u + i * 7u;
                R2[16000u + i] = (i == 15999u) ? 0xFFFFFFFFu : (0xFFFC0000u + i * 11u);
            }
            verify_swap_ratio_case<uint32_t>(262144u, L2, R2, /*full_bruteforce=*/false);

            // C = 4 full-T (e0 == T == 262144, 1-block full coset at 0xFFFC0000..0xFFFFFFFF!)
            std::vector<uint32_t> LF4(262144u), RF4(262144u);
            for (uint32_t i = 0u; i < 262144u; ++i) {
                LF4[i] = i;
                RF4[i] = 0xFFFC0000u + i;
            }
            verify_swap_ratio_case<uint32_t>(262144u, LF4, RF4, /*full_bruteforce=*/false);
        }

        // T = 256, e0 = 96, repairs scattered out to coord = 5,000,000 (multi-block SubproductTree + actual payload merge via reused out_r_tree!)
        {
            std::vector<uint32_t> L(96u), R(96u);
            for (uint32_t i = 0u; i < 96u; ++i) {
                L[i] = i * 2u;
                R[i] = 100000u + i * 51000u + (rng.next_u32() & 255u);
            }
            verify_swap_ratio_case<uint32_t>(256u, L, R);

            // Export `out_r_tree`, build `SparsePayloadTree` from it (0 tree rebuild), AND run actual payload merge!
            Workspace ws;
            REQUIRE(ws.reserve(swap_ratio_locators_workspace_bytes(Tier::Tier32, 256u, 96u) +
                               sparse_payload_tree_workspace_bytes(Tier::Tier32, 96u)));
            SwapRatioLocators<uint32_t> loc{};
            SubproductTree<uint32_t> r_tree{};
            REQUIRE(compute_swap_ratio_locators_gf32(256u, L.data(), R.data(), 96u, loc, ws, &r_tree));
            REQUIRE(r_tree.valid());
            REQUIRE(r_tree.num_roots == 96u);
            SparsePayloadTree<uint32_t> sp_from_tree{};
            REQUIRE(build_sparse_payload_tree_from_tree_gf32(r_tree, sp_from_tree, ws));
            REQUIRE(sp_from_tree.valid());
            REQUIRE(sp_from_tree.A_sp_len() == 97u);

            constexpr size_t kStride = 64u;
            constexpr size_t kWidth = 37u;
            std::vector<uint8_t> in_p(4u * 96u * kStride);
            for (uint8_t& v : in_p) v = rng.next_u8();
            std::vector<const uint8_t*> in_r[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                in_r[q].resize(96u);
                for (uint32_t i = 0u; i < 96u; ++i) {
                    in_r[q][i] = in_p.data() + (static_cast<size_t>(q) * 96u + i) * kStride;
                }
            }
            const kernels::ConstPlaneRows rows = kernels::make_const_plane_rows4(
                in_r[0].data(), in_r[1].data(), in_r[2].data(), in_r[3].data());
            std::vector<uint8_t> out_p(4u * 96u * kStride, 0u);
            const kernels::PlaneSlab out_slab = kernels::make_slab4(
                out_p.data(), out_p.data() + 96u * kStride,
                out_p.data() + 192u * kStride, out_p.data() + 288u * kStride, kStride);
            Workspace scr_ws(sparse_payload_merge_scratch_bytes(Tier::Tier32, 96u, kWidth));
            REQUIRE(merge_sparse_payload_slab_gf32(
                sp_from_tree, rows, out_slab, 0u, kWidth, scr_ws, &kernels::get_kernels()));
            // Verify merged polynomial at 4 Block-0 points against brute-force sum w_i / (x ^ omega_{R[i]})
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t xl = omega32(l);
                const uint32_t inv_a = gf32_inv_log(eval_novel_single_gf32(sp_from_tree.A_sp_poly(), 97u, xl));
                std::vector<uint32_t> col_poly(96u);
                for (size_t b = 0u; b < kWidth; b += 7u) {
                    for (uint32_t r = 0u; r < 96u; ++r) {
                        col_poly[r] = gf32_pack4(
                            out_p[r * kStride + b], out_p[(96u + r) * kStride + b],
                            out_p[(192u + r) * kStride + b], out_p[(288u + r) * kStride + b]);
                    }
                    const uint32_t got = gf32_mul_log(eval_novel_single_gf32(col_poly.data(), 96u, xl), inv_a);
                    uint32_t expected = 0u;
                    for (uint32_t i = 0u; i < 96u; ++i) {
                        const uint32_t wi = gf32_pack4(
                            in_p[i * kStride + b], in_p[(96u + i) * kStride + b],
                            in_p[(192u + i) * kStride + b], in_p[(288u + i) * kStride + b]);
                        expected ^= gf32_mul_log(wi, gf32_inv_log(xl ^ omega32(R[i])));
                    }
                    REQUIRE(got == expected);
                }
            }
        }
        // T = 256, e0 = 96, full 2^32 horizon repairs including 0x80000000, 0xFFFFFFF0, 0xFFFFFFFF!
        {
            std::vector<uint32_t> L(96u), R(96u);
            for (uint32_t i = 0u; i < 96u; ++i) {
                L[i] = i * 2u + 1u;
                R[i] = (i == 95u) ? 0xFFFFFFFFu :
                       (i == 94u) ? 0xFFFFFFF0u :
                       (i == 48u) ? 0x80000000u :
                                    (0x01000000u + i * 44000000u + (rng.next_u32() & 255u));
            }
            verify_swap_ratio_case<uint32_t>(256u, L, R);
        }
        // T = 256, e0 == K == T == 256 with scattered repairs reaching 0xFFFFFFFF (tests eval_s_omega full 32-bit)!
        {
            std::vector<uint32_t> L(256u), R(256u);
            for (uint32_t i = 0u; i < 256u; ++i) {
                L[i] = i;
                R[i] = (i == 255u) ? 0xFFFFFFFFu : (0x01000000u + i * 16700000u);
            }
            verify_swap_ratio_case<uint32_t>(256u, L, R);
        }
        // Large Tier 3 domain T = 131072 (> 65536, small e0 = 64 -> exercises full GF32 L_tree path!), coords > 3B up to 0xFFFFFFFF
        {
            std::vector<uint32_t> L(64u), R(64u);
            for (uint32_t i = 0u; i < 64u; ++i) {
                L[i] = i * 1777u + 13u;
                R[i] = (i == 63u) ? 0xFFFFFFFFu : (3000000000u + i * 20000000u);
            }
            verify_swap_ratio_case<uint32_t>(131072u, L, R, /*full_bruteforce=*/false);
        }
    }

    // 3d. End-to-end Astra-6.2 Golden Regression Vector (T=2, D0=1, D1=0, erase D0, repair r=4 -> C_b=0xBC)
    {
        using namespace serval::poly;
        // Encode P(omega_0)=1, P(omega_1)=0 -> IFFT_0([1, 0]) = [1, 1] -> P(x) = 1 ^ x
        uint8_t poly0[2] = {1u, 0u};
        lch_ifft_scalar_gf8(poly0, 2u, 0u);
        const uint8_t R_r = eval_novel_single_gf8(poly0, 2u, omega8(4u));  // 1 ^ 0x5C = 0x5D
        REQUIRE(R_r == 0x5Du);
        const uint8_t C_b = eval_s_gf8(1u, omega8(4u));  // s_1(0x5C) = 0xBC
        REQUIRE(C_b == 0xBCu);

        Workspace ws(4096u);
        uint32_t lost[1] = {0u};
        uint32_t rep[1] = {4u};
        SwapRatioLocators<uint8_t> loc{};
        REQUIRE(compute_swap_ratio_locators_gf8(2u, lost, rep, 1u, loc, ws));

        // Dense-block C_b^-2 absorption: w_tilde = R_r * L(r) / (C_b^2 * R'(r))
        const uint8_t inv_cb2 = gf8_inv(gf8_mul(C_b, C_b));
        const uint8_t w_tilde = gf8_mul(gf8_mul(R_r, loc.L_rep[0]),
                                        gf8_mul(inv_cb2, gf8_inv(loc.R_deriv_rep[0])));
        uint8_t blk_buf[2] = {w_tilde, 0u};
        lch_ifft_scalar_gf8(blk_buf, 2u, omega8(4u));
        // Block 0 survivor z_1 = 0 -> deriv = 0; evaluate blk_buf at omega_0 = 0
        lch_fft_scalar_gf8(blk_buf, 2u, 0u);
        const uint8_t D0_rec = gf8_mul(gf8_div(loc.R_sys[0], loc.L_sys[0]), blk_buf[0]);
        REQUIRE(D0_rec == 1u);
    }

    std::printf("[PASS] Swap-Ratio locators (GF8/GF16/GF32, FWHT + tree, e0==T, 2^32 horizon 0xFFFFFFFF, Astra C_b^-2 vector)\n");
}

// ============================================================================
// Test 4: Regime C Frequency-Cached Payload Subproduct Merge
// ============================================================================
template <typename T>
void test_sparse_payload_merge_t(const char* name, uint32_t k_s, uint32_t base_coord, uint32_t step_coord, uint64_t seed) {
    using namespace serval;
    using namespace serval::poly;

    SplitMix64 rng(seed);
    constexpr uint32_t kPlanes = (sizeof(T) == 1u) ? 1u : ((sizeof(T) == 2u) ? 2u : 4u);
    constexpr size_t kTotalStride = 96u;
    constexpr size_t kByteBegin = 13u;
    constexpr size_t kByteEnd = 79u;  // odd unaligned slab width = 66 bytes

    std::vector<uint32_t> coords(k_s);
    for (uint32_t i = 0u; i < k_s; ++i) {
        coords[i] = base_coord + i * step_coord;
    }

    // Generate k_s random weighted payload rows in plane-major storage
    std::vector<uint8_t> in_buf(static_cast<size_t>(kPlanes) * k_s * kTotalStride, 0xCCu);
    std::vector<const uint8_t*> in_ptrs[4];
    for (uint32_t q = 0u; q < kPlanes; ++q) {
        in_ptrs[q].resize(k_s);
        for (uint32_t i = 0u; i < k_s; ++i) {
            uint8_t* row = in_buf.data() + (static_cast<size_t>(q) * k_s + i) * kTotalStride;
            for (size_t b = 0u; b < kTotalStride; ++b) {
                row[b] = rng.next_u8();
            }
            in_ptrs[q][i] = row;
        }
    }

    Workspace tree_ws, scratch_ws;
    REQUIRE(tree_ws.reserve(sparse_payload_tree_workspace_bytes(TestField<T>::kTier, k_s)));
    REQUIRE(scratch_ws.reserve(sparse_payload_merge_scratch_bytes(TestField<T>::kTier, k_s, kByteEnd - kByteBegin)));
    const uint64_t tree_allocs = tree_ws.heap_allocations();
    const uint64_t scr_allocs = scratch_ws.heap_allocations();

    SparsePayloadTree<T> sp_tree{};
    if constexpr (std::is_same_v<T, uint8_t>) {
        REQUIRE(build_sparse_payload_tree_gf8(coords.data(), k_s, sp_tree, tree_ws));
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        REQUIRE(build_sparse_payload_tree_gf16(coords.data(), k_s, sp_tree, tree_ws));
    } else {
        REQUIRE(build_sparse_payload_tree_gf32(coords.data(), k_s, sp_tree, tree_ws));
    }
    REQUIRE(sp_tree.valid());
    if (k_s <= SparsePayloadTree<T>::kMaxLeaf) {
        REQUIRE(sp_tree.freq_pool == nullptr);
    }
    std::vector<uint8_t> out_buf(static_cast<size_t>(kPlanes) * k_s * kTotalStride, 0x55u);

    for (int use_kt = 0; use_kt < 2; ++use_kt) {
        const kernels::KernelTable* kt = (use_kt == 0) ? nullptr : &kernels::get_kernels();
        std::fill(out_buf.begin(), out_buf.end(), uint8_t{0x55u});

        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(merge_sparse_payload_slab_gf8(
                sp_tree, in_ptrs[0].data(), out_buf.data(), kTotalStride,
                kByteBegin, kByteEnd, scratch_ws, kt));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            const kernels::ConstPlaneRows rows = kernels::make_const_plane_rows2(
                in_ptrs[0].data(), in_ptrs[1].data());
            const kernels::PlaneSlab out_slab = kernels::make_slab2(
                out_buf.data(), out_buf.data() + static_cast<size_t>(k_s) * kTotalStride, kTotalStride);
            REQUIRE(merge_sparse_payload_slab_gf16(
                sp_tree, rows, out_slab, kByteBegin, kByteEnd, scratch_ws, kt));
        } else {
            const kernels::ConstPlaneRows rows = kernels::make_const_plane_rows4(
                in_ptrs[0].data(), in_ptrs[1].data(), in_ptrs[2].data(), in_ptrs[3].data());
            const kernels::PlaneSlab out_slab = kernels::make_slab4(
                out_buf.data(),
                out_buf.data() + static_cast<size_t>(k_s) * kTotalStride,
                out_buf.data() + static_cast<size_t>(2u * k_s) * kTotalStride,
                out_buf.data() + static_cast<size_t>(3u * k_s) * kTotalStride,
                kTotalStride);
            REQUIRE(merge_sparse_payload_slab_gf32(
                sp_tree, rows, out_slab, kByteBegin, kByteEnd, scratch_ws, kt));
        }

        REQUIRE(scratch_ws.heap_allocations() == scr_allocs);
        REQUIRE(scratch_ws.used() == 0u);

        // Guard-band preservation check: bytes outside [kByteBegin, kByteEnd) must stay untouched (0x55)!
        for (uint32_t q = 0u; q < kPlanes; ++q) {
            for (uint32_t r = 0u; r < k_s; ++r) {
                const uint8_t* row = out_buf.data() + (static_cast<size_t>(q) * k_s + r) * kTotalStride;
                for (size_t b = 0u; b < kByteBegin; ++b) REQUIRE(row[b] == 0x55u);
                for (size_t b = kByteEnd; b < kTotalStride; ++b) REQUIRE(row[b] == 0x55u);
            }
        }

        auto pack_sym = [&](const uint8_t* base, uint32_t row_idx, size_t b) -> T {
            if constexpr (std::is_same_v<T, uint8_t>) {
                return base[static_cast<size_t>(row_idx) * kTotalStride + b];
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                const uint8_t b0 = base[static_cast<size_t>(row_idx) * kTotalStride + b];
                const uint8_t b1 = base[(static_cast<size_t>(k_s) + row_idx) * kTotalStride + b];
                return gf16_pack(b0, b1);
            } else {
                const uint8_t b0 = base[static_cast<size_t>(row_idx) * kTotalStride + b];
                const uint8_t b1 = base[(static_cast<size_t>(k_s) + row_idx) * kTotalStride + b];
                const uint8_t b2 = base[(static_cast<size_t>(2u * k_s) + row_idx) * kTotalStride + b];
                const uint8_t b3 = base[(static_cast<size_t>(3u * k_s) + row_idx) * kTotalStride + b];
                return gf32_pack4(b0, b1, b2, b3);
            }
        };

        for (uint32_t l = 0u; l < 8u; ++l) {
            const T xl = TestField<T>::omega(l);
            T a_val = 0u;
            if constexpr (std::is_same_v<T, uint8_t>) {
                a_val = eval_novel_single_gf8(sp_tree.A_sp_poly(), sp_tree.A_sp_len(), xl);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                a_val = eval_novel_single_gf16(sp_tree.A_sp_poly(), sp_tree.A_sp_len(), xl);
            } else {
                a_val = eval_novel_single_gf32(sp_tree.A_sp_poly(), sp_tree.A_sp_len(), xl);
            }
            REQUIRE(a_val != 0u);
            const T inv_a = TestField<T>::inv(a_val);

            std::vector<T> col_poly(k_s);
            for (size_t b = kByteBegin; b < kByteEnd; ++b) {
                for (uint32_t r = 0u; r < k_s; ++r) {
                    col_poly[r] = pack_sym(out_buf.data(), r, b);
                }
                T n_val = 0u;
                if constexpr (std::is_same_v<T, uint8_t>) {
                    n_val = eval_novel_single_gf8(col_poly.data(), k_s, xl);
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    n_val = eval_novel_single_gf16(col_poly.data(), k_s, xl);
                } else {
                    n_val = eval_novel_single_gf32(col_poly.data(), k_s, xl);
                }
                const T got = TestField<T>::mul(n_val, inv_a);

                T expected = 0u;
                for (uint32_t i = 0u; i < k_s; ++i) {
                    const T wi = pack_sym(in_buf.data(), i, b);
                    const T denom = static_cast<T>(xl ^ TestField<T>::omega(coords[i]));
                    expected = static_cast<T>(expected ^ TestField<T>::mul(wi, TestField<T>::inv(denom)));
                }
                REQUIRE(got == expected);
            }
        }
    }
    REQUIRE(tree_ws.heap_allocations() == tree_allocs);

    std::printf("[PASS] %s Regime C frequency-cached payload merge (k_s=%u, max_coord=%u)\n",
                name, k_s, coords.back());
}

// ============================================================================
// Test 5: Mode 2 Stage 3 Closed-Form Cauchy Burst Weights (C^{-1} * C == I_E)
// ============================================================================
template <typename T>
void test_cauchy_burst_weights_t(const char* name, const std::vector<uint32_t>& e_sizes, uint64_t seed) {
    using namespace serval;
    using namespace serval::poly;

    SplitMix64 rng(seed);
    for (uint32_t E : e_sizes) {
        std::vector<T> y(E), x(E);
        for (uint32_t i = 0u; i < E; ++i) {
            // Keep y in low half and x in disjoint high half (like Mode 2 V_15 vs v_15 ^ V_15)
            y[i] = TestField<T>::omega(i);
            if constexpr (std::is_same_v<T, uint8_t>) {
                x[i] = TestField<T>::omega(128u + i);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                x[i] = TestField<T>::omega(32768u + i * 17u);
            } else {
                x[i] = TestField<T>::omega(1000000u + i * 7919u);
            }
        }

        Workspace ws;
        REQUIRE(ws.reserve(cauchy_burst_weights_workspace_bytes(TestField<T>::kTier, E)));
        const uint64_t allocs = ws.heap_allocations();

        CauchyBurstWeights<T> w{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(compute_cauchy_burst_weights_gf8(y.data(), x.data(), E, w, ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, w, ws));
        } else {
            REQUIRE(compute_cauchy_burst_weights_gf32(y.data(), x.data(), E, w, ws));
        }
        REQUIRE(ws.heap_allocations() == allocs);

        // Directly verify all 6 output arrays against brute-force products on sampled rows (all rows for E <= 64)
        const uint32_t row_step = (E <= 64u) ? 1u : (E / 16u);
        for (uint32_t i = 0u; i < E; i += row_step) {
            T ref_ay = T{1}, ref_bdy = T{1}, ref_bx = T{1}, ref_adx = T{1};
            for (uint32_t k = 0u; k < E; ++k) {
                ref_ay = TestField<T>::mul(ref_ay, static_cast<T>(y[i] ^ x[k]));
                ref_bx = TestField<T>::mul(ref_bx, static_cast<T>(x[i] ^ y[k]));
                if (k != i) {
                    ref_bdy = TestField<T>::mul(ref_bdy, static_cast<T>(y[i] ^ y[k]));
                    ref_adx = TestField<T>::mul(ref_adx, static_cast<T>(x[i] ^ x[k]));
                }
            }
            REQUIRE(w.A_at_y[i] == ref_ay);
            REQUIRE(w.B_deriv_at_y[i] == ref_bdy);
            REQUIRE(w.row_scale[i] == TestField<T>::mul(ref_ay, TestField<T>::inv(ref_bdy)));
            REQUIRE(w.B_at_x[i] == ref_bx);
            REQUIRE(w.A_deriv_at_x[i] == ref_adx);
            REQUIRE(w.col_scale[i] == TestField<T>::mul(ref_bx, TestField<T>::inv(ref_adx)));
        }

        // Verify exact Cauchy inverse C^{-1} * C == I_E on random rows (or all rows for E <= 64)
        for (uint32_t b = 0u; b < E; b += row_step) {
            for (uint32_t c = 0u; c < E; ++c) {
                T dot = 0u;
                for (uint32_t a = 0u; a < E; ++a) {
                    const T c_inv_ba = TestField<T>::mul(
                        TestField<T>::mul(w.row_scale[b], w.col_scale[a]),
                        TestField<T>::inv(static_cast<T>(x[a] ^ y[b])));
                    const T c_ac = TestField<T>::inv(static_cast<T>(x[a] ^ y[c]));
                    dot = static_cast<T>(dot ^ TestField<T>::mul(c_inv_ba, c_ac));
                }
                REQUIRE(dot == ((b == c) ? T{1} : T{0}));
            }
        }

        // Also test valid x[0] == 0u by swapping (x, y) on E = 57 (or E = 16)
        if (E == 57u || E == 16u) {
            Workspace ws_swap;
            REQUIRE(ws_swap.reserve(cauchy_burst_weights_workspace_bytes(TestField<T>::kTier, E)));
            CauchyBurstWeights<T> w_swap{};
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(compute_cauchy_burst_weights_gf8(x.data(), y.data(), E, w_swap, ws_swap));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                REQUIRE(compute_cauchy_burst_weights_gf16(x.data(), y.data(), E, w_swap, ws_swap));
            } else {
                REQUIRE(compute_cauchy_burst_weights_gf32(x.data(), y.data(), E, w_swap, ws_swap));
            }
            for (uint32_t i = 0u; i < E; ++i) {
                REQUIRE(w_swap.A_at_y[i] == w.B_at_x[i]);
                REQUIRE(w_swap.B_at_x[i] == w.A_at_y[i]);
                REQUIRE(w_swap.B_deriv_at_y[i] == w.A_deriv_at_x[i]);
                REQUIRE(w_swap.A_deriv_at_x[i] == w.B_deriv_at_y[i]);
                REQUIRE(w_swap.row_scale[i] == w.col_scale[i]);
                REQUIRE(w_swap.col_scale[i] == w.row_scale[i]);
            }
        }
    }
    std::printf("[PASS] %s Mode 2 Stage 3 Cauchy burst weights (C^-1 * C == I_E verified)\n", name);
}

// ============================================================================
// Test 6: Hardening, Error Handling, OOM Rollback, Concurrency & Edge Cases
// ============================================================================
void test_hardening_and_concurrency() {
    using namespace serval;
    using namespace serval::poly;

    // 6a. Empty operand & alias safety in poly_mul_novel / poly_mul_monic_novel / poly_rem_novel
    {
        Workspace ws(8192u);
        uint8_t a[4] = {0x11u, 0x22u, 0x33u, 0x01u};
        uint8_t b[4] = {0x44u, 0x55u, 0x01u, 0x00u};
        uint8_t out[8] = {0xAAu, 0xAAu, 0xAAu, 0xAAu, 0xAAu, 0xAAu, 0xAAu, 0xAAu};
        REQUIRE(!poly_mul_novel_gf8(a, 0u, b, 3u, out, ws));
        REQUIRE(!poly_mul_novel_gf8(a, 3u, b, 0u, out, ws));
        REQUIRE(!poly_mul_novel_gf8(nullptr, 2u, b, 2u, out, ws));

        // Alias out == a / out == b on deg == 0 shortcut in poly_mul_monic_novel
        uint8_t one[1] = {1u};
        uint8_t alias_buf[4] = {0x12u, 0x34u, 0x56u, 0x01u};
        REQUIRE(poly_mul_monic_novel_gf8(one, 0u, alias_buf, 3u, alias_buf, ws));
        REQUIRE(alias_buf[0] == 0x12u && alias_buf[3] == 0x01u);
        REQUIRE(poly_mul_monic_novel_gf8(alias_buf, 3u, one, 0u, alias_buf, ws));
        REQUIRE(alias_buf[0] == 0x12u && alias_buf[3] == 0x01u);

        // Alias rem_out == a on len_a <= deg_m + non-monic divisor rejection
        uint8_t mod_monic[4] = {0x07u, 0x19u, 0x2Au, 0x01u};
        uint8_t mod_bad[4] = {0x07u, 0x19u, 0x2Au, 0x02u};
        uint8_t rem_alias[4] = {0xABu, 0xCDu, 0xEFu, 0x00u};
        REQUIRE(poly_rem_novel_gf8(rem_alias, 3u, mod_monic, 3u, rem_alias, ws));
        REQUIRE(rem_alias[0] == 0xABu && rem_alias[1] == 0xCDu && rem_alias[2] == 0xEFu);
        REQUIRE(!poly_rem_novel_gf8(a, 4u, mod_bad, 3u, rem_alias, ws));

        // Non-pow2 lch_fft/ifft safety no-op
        uint8_t guard3[3] = {0x11u, 0x22u, 0x33u};
        lch_fft_scalar_gf8(guard3, 3u, 0u);
        lch_ifft_scalar_gf8(guard3, 3u, 0u);
        REQUIRE(guard3[0] == 0x11u && guard3[1] == 0x22u && guard3[2] == 0x33u);
    }

    // 6b. Out-of-tier coordinate rejection & OOM rollback in subproduct / sparse payload trees
    {
        Workspace ws(65536u);
        REQUIRE(ws.alloc_bytes(64u) != nullptr);
        const size_t baseline_used = ws.used();

        uint32_t bad_gf8[2] = {10u, 256u};
        SubproductTree<uint8_t> t8{};
        REQUIRE(!build_subproduct_tree_coords_gf8(bad_gf8, 2u, t8, ws));
        REQUIRE(!t8.valid());
        REQUIRE(ws.used() == baseline_used);

        uint32_t bad_gf16[2] = {100u, 65536u};
        SubproductTree<uint16_t> t16{};
        REQUIRE(!build_subproduct_tree_coords_gf16(bad_gf16, 2u, t16, ws));
        REQUIRE(!t16.valid());
        REQUIRE(ws.used() == baseline_used);

        REQUIRE(!build_subproduct_tree_coords_gf8(nullptr, 2u, t8, ws));
        REQUIRE(!build_subproduct_tree_gf8(nullptr, 2u, t8, ws));
        REQUIRE(ws.used() == baseline_used);

        // OOM rollback on build_subproduct_tree_gf16 & build_sparse_payload_tree_gf16
        Workspace tiny_ws(256u);
        REQUIRE(tiny_ws.alloc_bytes(64u) != nullptr);
        const size_t tiny_used = tiny_ws.used();
        std::vector<uint16_t> elems(64u);
        std::vector<uint32_t> coords(64u);
        for (uint32_t i = 0u; i < 64u; ++i) {
            elems[i] = omega16(static_cast<uint16_t>(256u + i));
            coords[i] = 256u + i;
        }
        SubproductTree<uint16_t> oom_t{};
        REQUIRE(!build_subproduct_tree_gf16(elems.data(), 64u, oom_t, tiny_ws));
        REQUIRE(!oom_t.valid());
        REQUIRE(tiny_ws.used() == tiny_used);

        SparsePayloadTree<uint16_t> oom_sp{};
        REQUIRE(!build_sparse_payload_tree_gf16(coords.data(), 64u, oom_sp, tiny_ws));
        REQUIRE(!oom_sp.valid());
        REQUIRE(tiny_ws.used() == tiny_used);

        // Partially constructed SparsePayloadTree must report valid() == false
        SparsePayloadTree<uint16_t> bad_sp{};
        bad_sp.scalar_tree.num_roots = 4u;
        bad_sp.scalar_tree.num_nodes = 7u;
        REQUIRE(!bad_sp.valid());

        // Regression tests for Astra-6.2 #186 P1 #4, P1 #5, and P2 self-alias:
        // (1) Inconsistent metadata (node_end[0] != num_roots) must be rejected cleanly
        {
            uint32_t c4[4] = {1u, 2u, 3u, 4u};
            SubproductTree<uint8_t> st4{};
            REQUIRE(build_subproduct_tree_coords_gf8(c4, 4u, st4, ws));
            SubproductTree<uint8_t> corrupt = st4;
            corrupt.num_roots = 1u;  // inconsistent with node_end[0] == 4!
            SparsePayloadTree<uint8_t> sp_bad{};
            REQUIRE(!build_sparse_payload_tree_from_tree_gf8(corrupt, sp_bad, ws));
            REQUIRE(!sp_bad.valid());

            // (2) Skewed (non-midpoint) SubproductTree must be rejected cleanly
            uint32_t c10[10] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u};
            SubproductTree<uint8_t> st10{};
            REQUIRE(build_subproduct_tree_coords_gf8(c10, 10u, st10, ws));
            // Mutate midpoint split [0,5)+[5,10) -> skewed [0,2)+[2,10)
            st10.node_end[st10.left_child[0]] = 2u;
            st10.node_begin[st10.right_child[0]] = 2u;
            REQUIRE(!build_sparse_payload_tree_from_tree_gf8(st10, sp_bad, ws));
            REQUIRE(!sp_bad.valid());

            // (3) Self-aliasing build_sparse_payload_tree_from_tree_gf8(sp.scalar_tree, sp, ws) works cleanly
            SparsePayloadTree<uint8_t> sp_alias{};
            REQUIRE(build_sparse_payload_tree_from_tree_gf8(st4, sp_alias, ws));
            REQUIRE(sp_alias.valid());
            REQUIRE(build_sparse_payload_tree_from_tree_gf8(sp_alias.scalar_tree, sp_alias, ws));
            REQUIRE(sp_alias.valid());
        }
    }

    // 6c. Swap-Ratio duplicate-root & null rejection across ALL dispatch paths
    {
        Workspace ws(1u << 20u);
        REQUIRE(ws.alloc_bytes(64u) != nullptr);
        const size_t base_used = ws.used();

        SwapRatioLocators<uint8_t> loc8{};
        REQUIRE(!compute_swap_ratio_locators_gf8(64u, nullptr, nullptr, 4u, loc8, ws));
        REQUIRE(ws.used() == base_used);

        // Direct path duplicate lost_sys & duplicate repair_coords
        uint32_t dup_l[4] = {1u, 2u, 2u, 4u};
        uint32_t ok_r[4] = {64u, 65u, 66u, 67u};
        uint32_t ok_l[4] = {1u, 2u, 3u, 4u};
        uint32_t dup_r[4] = {64u, 65u, 65u, 67u};
        REQUIRE(!compute_swap_ratio_locators_gf8(64u, dup_l, ok_r, 4u, loc8, ws));
        REQUIRE(ws.used() == base_used);
        REQUIRE(!compute_swap_ratio_locators_gf8(64u, ok_l, dup_r, 4u, loc8, ws));
        REQUIRE(ws.used() == base_used);

        // 1-block FWHT duplicate repair_coords (e0 = 40 > 32)
        std::vector<uint32_t> L40(40u), R40(40u);
        for (uint32_t i = 0u; i < 40u; ++i) { L40[i] = i; R40[i] = 128u + i; }
        R40[39] = R40[7];
        REQUIRE(!compute_swap_ratio_locators_gf8(64u, L40.data(), R40.data(), 40u, loc8, ws));
        REQUIRE(ws.used() == base_used);

        // 2-block FWHT duplicate repair_coords
        R40[39] = 192u + 5u;
        R40[38] = 192u + 5u;
        REQUIRE(!compute_swap_ratio_locators_gf8(64u, L40.data(), R40.data(), 40u, loc8, ws));
        REQUIRE(ws.used() == base_used);

        // Multi-block tree path duplicate repair_coords
        R40[37] = 64u + 3u;
        REQUIRE(!compute_swap_ratio_locators_gf8(64u, L40.data(), R40.data(), 40u, loc8, ws));
        REQUIRE(ws.used() == base_used);

        // GF32 e0 == T_domain duplicate lost_sys
        SwapRatioLocators<uint32_t> loc32{};
        std::vector<uint32_t> L64(64u), R64(64u);
        for (uint32_t i = 0u; i < 64u; ++i) { L64[i] = i; R64[i] = 70000u + i * 100u; }
        L64[63] = L64[0];
        REQUIRE(!compute_swap_ratio_locators_gf32(64u, L64.data(), R64.data(), 64u, loc32, ws));
        REQUIRE(ws.used() == base_used);
        L64[63] = 63u;
        R64[63] = R64[10];
        SubproductTree<uint32_t> bad_rt{};
        REQUIRE(!compute_swap_ratio_locators_gf32(64u, L64.data(), R64.data(), 64u, loc32, ws, &bad_rt));
        REQUIRE(!bad_rt.valid());
        REQUIRE(ws.used() == base_used);

        // GF32 1A 1-block & 2-block duplicate repair rejection + exact rollback
        std::vector<uint32_t> L80(80u), R80(80u);
        for (uint32_t i = 0u; i < 80u; ++i) { L80[i] = i; R80[i] = 0xFFFFFF00u + i; }
        R80[79] = R80[5];
        REQUIRE(!compute_swap_ratio_locators_gf32(256u, L80.data(), R80.data(), 80u, loc32, ws));
        REQUIRE(ws.used() == base_used);
        R80[79] = 0xFFFFFE00u + 7u;
        R80[78] = 0xFFFFFE00u + 7u;
        REQUIRE(!compute_swap_ratio_locators_gf32(256u, L80.data(), R80.data(), 80u, loc32, ws));
        REQUIRE(ws.used() == base_used);
    }

    // 6d. Singular Cauchy burst weights rejection (duplicate x, duplicate y, x & y overlap, E > 128 in GF8)
    {
        Workspace ws(cauchy_burst_weights_workspace_bytes(Tier::Tier16, 1025u) + 1024u);
        REQUIRE(ws.alloc_bytes(64u) != nullptr);
        const size_t base_used = ws.used();
        auto require_cw_empty = [](const auto& cw) {
            REQUIRE(cw.E == 0u);
            REQUIRE(cw.A_at_y == nullptr);
            REQUIRE(cw.A_deriv_at_x == nullptr);
            REQUIRE(cw.B_at_x == nullptr);
            REQUIRE(cw.B_deriv_at_y == nullptr);
            REQUIRE(cw.row_scale == nullptr);
            REQUIRE(cw.col_scale == nullptr);
        };

        CauchyBurstWeights<uint8_t> cw8{};
        std::vector<uint8_t> y129(129u), x129(129u);
        for (uint32_t i = 0u; i < 129u; ++i) { y129[i] = omega8(static_cast<uint8_t>(i)); x129[i] = omega8(static_cast<uint8_t>(i + 127u)); }
        REQUIRE(!compute_cauchy_burst_weights_gf8(y129.data(), x129.data(), 129u, cw8, ws));
        require_cw_empty(cw8);
        REQUIRE(ws.used() == base_used);

        // Test GF8 log-domain singularity rejection (E = 1, 57, 128) + exact ws rollback
        for (uint32_t E : {1u, 57u, 128u}) {
            std::vector<uint8_t> y(E), x(E);
            for (uint32_t i = 0u; i < E; ++i) {
                y[i] = omega8(static_cast<uint8_t>(i));
                x[i] = omega8(static_cast<uint8_t>(128u + i));
            }
            // Overlap x & y (valid even for E == 1)
            x[0] = y[0];
            REQUIRE(!compute_cauchy_burst_weights_gf8(y.data(), x.data(), E, cw8, ws));
            require_cw_empty(cw8);
            REQUIRE(ws.used() == base_used);
            if (E >= 2u) {
                x[0] = omega8(128u);
                x[E - 1u] = x[0];
                REQUIRE(!compute_cauchy_burst_weights_gf8(y.data(), x.data(), E, cw8, ws));
                require_cw_empty(cw8);
                REQUIRE(ws.used() == base_used);
                x[E - 1u] = omega8(static_cast<uint8_t>(128u + E - 1u));
                y[E - 1u] = y[0];
                REQUIRE(!compute_cauchy_burst_weights_gf8(y.data(), x.data(), E, cw8, ws));
                require_cw_empty(cw8);
                REQUIRE(ws.used() == base_used);
            }
        }

        // Test GF16 log-domain (E = 1, 8, 57, 256, 1024) AND SubproductTree (E = 1025) singularity rejection
        for (uint32_t E : {1u, 8u, 57u, 256u, 1024u, 1025u}) {
            std::vector<uint16_t> y(E), x(E);
            for (uint32_t i = 0u; i < E; ++i) {
                y[i] = omega16(static_cast<uint16_t>(i));
                x[i] = omega16(static_cast<uint16_t>(32768u + i));
            }
            CauchyBurstWeights<uint16_t> cw16{};
            // Overlap x & y (valid even for E == 1)
            x[0] = y[(E > 3u) ? 3u : 0u];
            REQUIRE(!compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, cw16, ws));
            require_cw_empty(cw16);
            REQUIRE(ws.used() == base_used);
            if (E >= 2u) {
                // Duplicate x
                x[0] = omega16(32768u);
                x[E - 1u] = x[0];
                REQUIRE(!compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, cw16, ws));
                require_cw_empty(cw16);
                REQUIRE(ws.used() == base_used);
                // Duplicate y
                x[E - 1u] = omega16(static_cast<uint16_t>(32768u + E - 1u));
                y[E - 1u] = y[1];
                REQUIRE(!compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, cw16, ws));
                require_cw_empty(cw16);
                REQUIRE(ws.used() == base_used);
            }
        }
    }

    // 6e. Checked overflow saturation & non-wrapping in all 5 workspace/scratch estimators
    {
        const size_t kMaxS = std::numeric_limits<size_t>::max();
        const size_t kSat = kMaxS & ~(kWorkspaceAlignment - 1u);
        REQUIRE(sparse_payload_merge_scratch_bytes(Tier::Tier16, 1u, kMaxS) == 0u);
        REQUIRE(sparse_payload_merge_scratch_bytes(Tier::Tier16, 64u, 0u) == 0u);
        REQUIRE(sparse_payload_merge_scratch_bytes(Tier::Tier16, 512u, kMaxS) == kSat);
        REQUIRE(sparse_payload_merge_scratch_bytes(Tier::Tier16, 512u, kMaxS / 1024u) == kSat);
        // Must never wrap via 32-bit next_pow2(0x80000001u) == 0 back down to 16384!
        REQUIRE(sparse_payload_merge_scratch_bytes(Tier::Tier32, 0x80000001u, 1024u) >=
                (size_t{1u} << 30u));
        REQUIRE(subproduct_tree_workspace_bytes(Tier::Tier32, 0xFFFFFFFFu) >=
                (size_t{1u} << 30u));
        REQUIRE(sparse_payload_tree_workspace_bytes(Tier::Tier32, 0xFFFFFFFFu) >=
                (size_t{1u} << 30u));
        REQUIRE(swap_ratio_locators_workspace_bytes(Tier::Tier32, 0xFFFFFFFFu, 0xFFFFFFFFu) >=
                (size_t{1u} << 30u));
        REQUIRE(cauchy_burst_weights_workspace_bytes(Tier::Tier32, 0xFFFFFFFFu) >=
                (size_t{1u} << 30u));
    }

    // 6f. GF(2^8) boundary k_s = 256 sparse payload tree + concurrent 4-thread multi-slab merge
    {
        constexpr uint32_t kS = 37u;
        constexpr size_t kStride = 512u;
        std::vector<uint32_t> coords(kS);
        for (uint32_t i = 0u; i < kS; ++i) coords[i] = 1024u + i * 733u;

        Workspace tree_ws(sparse_payload_tree_workspace_bytes(Tier::Tier16, kS));
        SparsePayloadTree<uint16_t> tree{};
        REQUIRE(build_sparse_payload_tree_gf16(coords.data(), kS, tree, tree_ws));
        REQUIRE(tree.valid());

        SplitMix64 rng(0xFEEDFACEull);
        std::vector<uint8_t> in_buf(size_t{2u} * kS * kStride);
        for (uint8_t& v : in_buf) v = rng.next_u8();
        std::vector<const uint8_t*> r0(kS), r1(kS);
        for (uint32_t i = 0u; i < kS; ++i) {
            r0[i] = in_buf.data() + static_cast<size_t>(i) * kStride;
            r1[i] = in_buf.data() + static_cast<size_t>(kS + i) * kStride;
        }
        const kernels::ConstPlaneRows in_rows = kernels::make_const_plane_rows2(r0.data(), r1.data());

        // Single-threaded reference merge over [0, kStride)
        std::vector<uint8_t> ref_out(size_t{2u} * kS * kStride, 0u);
        Workspace ref_scr(sparse_payload_merge_scratch_bytes(Tier::Tier16, kS, kStride));
        const kernels::PlaneSlab ref_slab = kernels::make_slab2(
            ref_out.data(), ref_out.data() + static_cast<size_t>(kS) * kStride, kStride);
        REQUIRE(merge_sparse_payload_slab_gf16(tree, in_rows, ref_slab, 0u, kStride, ref_scr, &kernels::get_kernels()));

        // Concurrent 4-thread merge sharing read-only `tree` across 4 disjoint 128B slabs
        std::vector<uint8_t> par_out(size_t{2u} * kS * kStride, 0u);
        const kernels::PlaneSlab par_slab = kernels::make_slab2(
            par_out.data(), par_out.data() + static_cast<size_t>(kS) * kStride, kStride);
        constexpr uint32_t kThreads = 4u;
        const size_t slab_w = kStride / kThreads;
        std::vector<Workspace> worker_scr;
        worker_scr.reserve(kThreads);
        for (uint32_t w = 0u; w < kThreads; ++w) {
            worker_scr.emplace_back(sparse_payload_merge_scratch_bytes(Tier::Tier16, kS, slab_w));
        }
        ThreadPool pool(kThreads);
        pool.parallel_for(size_t{kThreads}, [&](uint32_t wid, size_t b, size_t e) noexcept {
            for (size_t s = b; s < e; ++s) {
                const bool ok = merge_sparse_payload_slab_gf16(
                    tree, in_rows, par_slab, s * slab_w, (s + 1u) * slab_w,
                    worker_scr[wid], &kernels::get_kernels());
                REQUIRE(ok);
            }
        });
        REQUIRE(par_out == ref_out);

        // GF(2^8) k_s = 256 boundary sparse payload tree build
        std::vector<uint32_t> c256(256u);
        for (uint32_t i = 0u; i < 256u; ++i) c256[i] = i;
        Workspace ws256(sparse_payload_tree_workspace_bytes(Tier::Tier8, 256u));
        SparsePayloadTree<uint8_t> sp256{};
        REQUIRE(build_sparse_payload_tree_gf8(c256.data(), 256u, sp256, ws256));
        REQUIRE(sp256.valid());
        REQUIRE(sp256.A_sp_len() == 257u);
        // prod_{i=0}^{255} (x ^ omega_i) == s_8(x) == X_bar_256(x) -> coeff[256] == 1, coeff[0..255] == 0!
        for (uint32_t k = 0u; k < 256u; ++k) REQUIRE(sp256.A_sp_poly()[k] == 0u);
        REQUIRE(sp256.A_sp_poly()[256] == 1u);
    }

    // 6g. Concurrent 8-thread FWHT kernel cache initialization & lookup race test (T=2048)
    //     Verified against an independent direct field-product oracle (NOT the cached FWHT path!).
    {
        constexpr uint32_t kThreads = 8u;
        constexpr uint32_t kT = 2048u;
        constexpr uint32_t kE = 400u;
        std::vector<uint32_t> L(kE), R1(kE), R2(kE);
        for (uint32_t i = 0u; i < kE; ++i) {
            L[i] = i * 5u;
            R1[i] = kT + i * 5u + 1u;
            R2[i] = (i < 200u) ? (kT + i * 3u) : (kT * 3u + (i - 200u) * 3u);
        }

        std::vector<Workspace> worker_ws;
        worker_ws.reserve(kThreads);
        const size_t need = swap_ratio_locators_workspace_bytes(Tier::Tier16, kT, kE);
        for (uint32_t w = 0u; w < kThreads; ++w) {
            worker_ws.emplace_back(need);
        }
        std::vector<std::vector<uint16_t>> got_lsys(kThreads), got_rsys(kThreads),
                                           got_lrep(kThreads), got_rdrv(kThreads);
        ThreadPool pool(kThreads);
        pool.parallel_for(size_t{kThreads}, [&](uint32_t wid, size_t b, size_t e) noexcept {
            for (size_t idx = b; idx < e; ++idx) {
                worker_ws[wid].reset();
                SwapRatioLocators<uint16_t> loc{};
                const auto& R = ((idx & 1u) == 0u) ? R1 : R2;
                REQUIRE(compute_swap_ratio_locators_gf16(kT, L.data(), R.data(), kE, loc, worker_ws[wid]));
                got_lsys[idx].assign(loc.L_sys, loc.L_sys + kT);
                got_rsys[idx].assign(loc.R_sys, loc.R_sys + kT);
                got_lrep[idx].assign(loc.L_rep, loc.L_rep + kE);
                got_rdrv[idx].assign(loc.R_deriv_rep, loc.R_deriv_rep + kE);
            }
        });

        // Build independent brute-force field-product oracle for both R1 and R2 across all 4 outputs!
        auto compute_direct_oracle = [&](const std::vector<uint32_t>& R,
                                         std::vector<uint16_t>& ref_lsys,
                                         std::vector<uint16_t>& ref_rsys,
                                         std::vector<uint16_t>& ref_lrep,
                                         std::vector<uint16_t>& ref_rdrv) {
            ref_lsys.resize(kT);
            ref_rsys.resize(kT);
            ref_lrep.resize(kE);
            ref_rdrv.resize(kE);
            for (uint32_t m = 0u; m < kT; ++m) {
                const uint16_t xm = omega16(static_cast<uint16_t>(m));
                uint16_t pl = 1u, pr = 1u;
                for (uint32_t i = 0u; i < kE; ++i) {
                    const uint16_t dl = static_cast<uint16_t>(xm ^ omega16(static_cast<uint16_t>(L[i])));
                    if (dl != 0u) pl = gf16_mul_log(pl, dl);
                    pr = gf16_mul_log(pr, static_cast<uint16_t>(xm ^ omega16(static_cast<uint16_t>(R[i]))));
                }
                ref_lsys[m] = pl;
                ref_rsys[m] = pr;
            }
            for (uint32_t j = 0u; j < kE; ++j) {
                const uint16_t xj = omega16(static_cast<uint16_t>(R[j]));
                uint16_t pl = 1u, prd = 1u;
                for (uint32_t i = 0u; i < kE; ++i) {
                    pl = gf16_mul_log(pl, static_cast<uint16_t>(xj ^ omega16(static_cast<uint16_t>(L[i]))));
                    if (i != j) {
                        prd = gf16_mul_log(prd, static_cast<uint16_t>(xj ^ omega16(static_cast<uint16_t>(R[i]))));
                    }
                }
                ref_lrep[j] = pl;
                ref_rdrv[j] = prd;
            }
        };
        std::vector<uint16_t> r1_lsys, r1_rsys, r1_lrep, r1_rdrv;
        std::vector<uint16_t> r2_lsys, r2_rsys, r2_lrep, r2_rdrv;
        compute_direct_oracle(R1, r1_lsys, r1_rsys, r1_lrep, r1_rdrv);
        compute_direct_oracle(R2, r2_lsys, r2_rsys, r2_lrep, r2_rdrv);
        for (uint32_t idx = 0u; idx < kThreads; ++idx) {
            const bool even = ((idx & 1u) == 0u);
            REQUIRE(got_lsys[idx] == (even ? r1_lsys : r2_lsys));
            REQUIRE(got_rsys[idx] == (even ? r1_rsys : r2_rsys));
            REQUIRE(got_lrep[idx] == (even ? r1_lrep : r2_lrep));
            REQUIRE(got_rdrv[idx] == (even ? r1_rdrv : r2_rdrv));
        }
    }

    std::printf("[PASS] Hardening: OOM rollback, duplicate/singular/out-of-tier rejection, overflow sat, 4T shared merge, 8T kernel cache\n");
}

// ============================================================================
// 7. Wave 2 Multipoint Evaluation (Adjoint + Bostan-LS Fallback + GF16 1-FFT) & 1B Gate
// ============================================================================

void test_wave2_multipoint_and_1b() {
    using namespace serval;
    using namespace serval::poly;
    SplitMix64 rng(0xB057A400ull);

    // 7a. Arbitrary roots incl. 0, in-V_q, duplicates, 0xFFFFFFFF, poly_len == n+1 (monic & non-monic),
    //     poly_len > n+1, and poly == A_0 (zero remainder!) across GF(2^16) and GF(2^32).
    {
        auto verify_gf32_case = [&](const std::vector<uint32_t>& roots) {
            const uint32_t n = static_cast<uint32_t>(roots.size());
            Workspace ws(subproduct_tree_workspace_bytes(Tier::Tier32, n) * 2u + 65536u);
            SubproductTree<uint32_t> tree{};
            REQUIRE(build_subproduct_tree_gf32(roots.data(), n, tree, ws));
            std::vector<uint32_t> got(n);

            // (i) poly_len == n (deg < n)
            std::vector<uint32_t> p1(n);
            for (uint32_t& v : p1) v = rng.next_u32();
            REQUIRE(eval_multipoint_with_tree_gf32(p1.data(), p1.size(), tree, got.data(), ws));
            for (uint32_t i = 0u; i < n; ++i) {
                REQUIRE(got[i] == eval_novel_single_gf32(p1.data(), p1.size(), roots[i]));
            }

            // (ii) poly_len == n + 1 (monic c_top == 1 and non-monic c_top != 1)
            for (uint32_t c_top : {1u, 0xA5A51234u}) {
                std::vector<uint32_t> p2(static_cast<size_t>(n) + 1u);
                for (uint32_t i = 0u; i < n; ++i) p2[i] = rng.next_u32();
                p2[n] = c_top;
                REQUIRE(eval_multipoint_with_tree_gf32(p2.data(), p2.size(), tree, got.data(), ws));
                for (uint32_t i = 0u; i < n; ++i) {
                    REQUIRE(got[i] == eval_novel_single_gf32(p2.data(), p2.size(), roots[i]));
                }
            }

            // (iii) poly_len == n + 19 (> n + 1)
            std::vector<uint32_t> p3(static_cast<size_t>(n) + 19u);
            for (uint32_t& v : p3) v = rng.next_u32();
            REQUIRE(eval_multipoint_with_tree_gf32(p3.data(), p3.size(), tree, got.data(), ws));
            for (uint32_t i = 0u; i < n; ++i) {
                REQUIRE(got[i] == eval_novel_single_gf32(p3.data(), p3.size(), roots[i]));
            }

            // (iv) poly == A_0 -> identically zero at all roots!
            REQUIRE(eval_multipoint_with_tree_gf32(tree.root_poly(), tree.root_poly_len(), tree, got.data(), ws));
            for (uint32_t i = 0u; i < n; ++i) {
                REQUIRE(got[i] == 0u);
            }
        };

        // Roots strictly outside V_6 (sigma == 0, root-elided adjoint path)
        std::vector<uint32_t> r_out(63u);
        for (uint32_t i = 0u; i < 63u; ++i) {
            r_out[i] = (i == 0u) ? 0xFFFFFFFFu : omega32(64u + i * 7777u);
        }
        verify_gf32_case(r_out);

        // Roots inside V_6 including 0 AND duplicates (sigma != 0 shifted adjoint path)
        std::vector<uint32_t> r_in(65u);
        r_in[0] = 0u;
        r_in[1] = 0u;
        r_in[2] = omega32(1u);
        r_in[3] = omega32(1u);
        r_in[4] = 0xFFFFFFFFu;
        r_in[5] = 0xFFFFFFFFu;
        for (uint32_t i = 6u; i < 65u; ++i) {
            r_in[i] = omega32(i % 40u);
        }
        verify_gf32_case(r_in);
    }

    // 7b. Explicit Monomial Bostan-LS fallback test in GF(2^16):
    //     n = 2048 roots occupying ALL 32 V_11-cosets -> empty_c == 0xFFFFFFFF -> exercises bostan_ls_eval_rec!
    {
        constexpr uint32_t kN = 2048u;
        std::vector<uint16_t> roots(kN);
        for (uint32_t c = 0u; c < 32u; ++c) {
            for (uint32_t j = 0u; j < 64u; ++j) {
                const uint32_t idx = (c << 11u) | (j * 17u);
                roots[c * 64u + j] = omega16(static_cast<uint16_t>(idx));
            }
        }
        // Inject a duplicate root and 0 while still keeping all 32 cosets occupied
        roots[0] = 0u;
        roots[1] = 0u;
        Workspace ws(subproduct_tree_workspace_bytes(Tier::Tier16, kN) * 2u + 65536u);
        SubproductTree<uint16_t> tree{};
        REQUIRE(build_subproduct_tree_gf16(roots.data(), kN, tree, ws));

        // Test poly_len == 0 (null poly allowed), null poly rejection when len > 0,
        // and lengths kN, kN + 1 (non-monic), and kN + 33 (general remainder) on occupied-coset Bostan-LS!
        std::vector<uint16_t> got(kN, 0x5555u);
        REQUIRE(eval_multipoint_with_tree_gf16(nullptr, 0u, tree, got.data(), ws));
        for (uint16_t v : got) REQUIRE(v == 0u);
        REQUIRE(!eval_multipoint_with_tree_gf16(nullptr, 5u, tree, got.data(), ws));

        for (size_t plen : {static_cast<size_t>(kN), static_cast<size_t>(kN) + 1u, static_cast<size_t>(kN) + 33u}) {
            std::vector<uint16_t> poly(plen);
            for (uint16_t& v : poly) v = static_cast<uint16_t>(rng.next_u32());
            poly[plen - 1u] = 0x5A3Cu;  // non-monic, nonzero top term!

            Workspace eval_ws(multipoint_eval_workspace_bytes(Tier::Tier16, kN, plen));
            REQUIRE(eval_multipoint_with_tree_gf16(poly.data(), poly.size(), tree, got.data(), eval_ws));
            for (uint32_t i = 0u; i < 16u; ++i) {
                REQUIRE(got[i] == eval_novel_single_gf16(poly.data(), poly.size(), roots[i]));
            }
            for (uint32_t i = 0u; i < kN; i += 16u) {
                REQUIRE(got[i] == eval_novel_single_gf16(poly.data(), poly.size(), roots[i]));
            }
            REQUIRE(got[kN - 1u] == eval_novel_single_gf16(poly.data(), poly.size(), roots[kN - 1u]));
        }

        // Malformed wrapping child split (mid = kN + 1 > hi = kN) MUST be rejected by Bostan-LS!
        {
            const uint32_t lc = tree.left_child[0];
            const uint32_t rc = tree.right_child[0];
            const uint32_t orig_mid = tree.node_end[lc];
            tree.node_end[lc] = kN + 1u;
            tree.node_begin[rc] = kN + 1u;
            std::vector<uint16_t> poly(kN, 0x1234u);
            REQUIRE(!eval_multipoint_with_tree_gf16(poly.data(), poly.size(), tree, got.data(), ws));
            tree.node_end[lc] = orig_mid;
            tree.node_begin[rc] = orig_mid;
        }
    }

    // 7c. Explicit GF(2^16) >= 4096 1-FFT fastpath (incl. full-field > 65536 folding + tight-ws fallback)
    {
        constexpr uint32_t kN = 4321u;
        std::vector<uint16_t> roots(kN);
        for (uint32_t i = 0u; i < kN; ++i) {
            roots[i] = omega16(static_cast<uint16_t>((i * 13u) & 0xFFFFu));
        }
        roots[0] = 0u;
        roots[1] = 0u;
        std::vector<uint16_t> poly(500u);
        for (uint16_t& v : poly) v = static_cast<uint16_t>(rng.next_u32());

        Workspace ws(subproduct_tree_workspace_bytes(Tier::Tier16, kN) + 262144u);
        std::vector<uint16_t> got_one(kN), got_tree(kN);
        REQUIRE(eval_multipoint_gf16(poly.data(), poly.size(), roots.data(), kN, got_one.data(), ws));
        SubproductTree<uint16_t> tree{};
        REQUIRE(build_subproduct_tree_gf16(roots.data(), kN, tree, ws));
        REQUIRE(eval_multipoint_with_tree_gf16(poly.data(), poly.size(), tree, got_tree.data(), ws));
        REQUIRE(got_one == got_tree);
        for (uint32_t i = 0u; i < kN; i += 43u) {
            REQUIRE(got_one[i] == eval_novel_single_gf16(poly.data(), poly.size(), roots[i]));
        }
        REQUIRE(got_one[0] == eval_novel_single_gf16(poly.data(), poly.size(), roots[0]));
        REQUIRE(got_one[kN - 1u] == eval_novel_single_gf16(poly.data(), poly.size(), roots[kN - 1u]));

        // Full-field GF16 poly_len == 65537 (nonzero low term + s_16(x) which vanishes everywhere on GF16!)
        {
            std::vector<uint16_t> p_s16(65537u, 0u);
            p_s16[0] = 0x1357u;
            p_s16[7] = 0x2468u;
            p_s16[16] = 0x0F0Fu;  // trimmed length 17 > 16 -> full-field 65536-pt FFT dispatch
            p_s16[65536] = 0xBEEFu;
            std::vector<uint16_t> got_s16(kN);
            REQUIRE(eval_multipoint_with_tree_gf16(p_s16.data(), p_s16.size(), tree, got_s16.data(), ws));
            for (uint32_t i = 0u; i < kN; i += 41u) {
                REQUIRE(got_s16[i] == eval_novel_single_gf16(p_s16.data(), 17u, roots[i]));
            }
            REQUIRE(got_s16[kN - 1u] == eval_novel_single_gf16(p_s16.data(), 17u, roots[kN - 1u]));
            // Same cardinality cap on small n = 64 tree with tight workspace (no huge remainder alloc!)
            Workspace small_ws(subproduct_tree_workspace_bytes(Tier::Tier16, 64u));
            SubproductTree<uint16_t> t64{};
            REQUIRE(build_subproduct_tree_gf16(roots.data(), 64u, t64, small_ws));
            std::vector<uint16_t> p_only_s16(65537u, 0u);
            p_only_s16[0] = 0x4242u;
            p_only_s16[65536] = 0x9999u;
            std::vector<uint16_t> g64(64u);
            REQUIRE(eval_multipoint_with_tree_gf16(p_only_s16.data(), p_only_s16.size(), t64, g64.data(), small_ws));
            for (uint16_t v : g64) REQUIRE(v == 0x4242u);
        }

        // Tight-workspace fallback when 65536-pt GF16 1-FFT buffer (128 KiB) does not fit:
        // n = 4096 roots restricted to V_12 (so 15 cosets are empty -> adjoint needs < 64 KiB scratch!).
        {
            constexpr uint32_t kN4 = 4096u;
            std::vector<uint16_t> r4(kN4);
            for (uint32_t i = 0u; i < kN4; ++i) {
                r4[i] = omega16(static_cast<uint16_t>(i));
            }
            Workspace tws(subproduct_tree_workspace_bytes(Tier::Tier16, kN4));
            SubproductTree<uint16_t> t4{};
            REQUIRE(build_subproduct_tree_gf16(r4.data(), kN4, t4, tws));
            Workspace tight_eval_ws(65536u);  // < 131,072 B needed by 65536-pt 1-FFT!
            std::vector<uint16_t> g_tight(kN4);
            REQUIRE(eval_multipoint_with_tree_gf16(poly.data(), poly.size(), t4, g_tight.data(), tight_eval_ws));
            for (uint32_t i = 0u; i < kN4; i += 64u) {
                REQUIRE(g_tight[i] == eval_novel_single_gf16(poly.data(), poly.size(), r4[i]));
            }
        }
    }

    // 7d. New Fastpath 1B gate: verify exact threshold via `out_r_tree.valid()` AND direct-product oracle!
    {
        auto verify_1b = [&](uint32_t T, uint32_t e0, uint32_t nblks, bool expect_tree) {
            const uint32_t t = floor_log2(T);
            std::vector<uint32_t> L(e0), R(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                L[i] = (i * 17u) & (T - 1u);
                const uint32_t blk = (nblks == 1u) ? 3u : ((i & 1u) ? 5u : 2u);
                R[i] = (blk << t) | ((i * 19u + 7u) & (T - 1u));
            }
            Workspace ws(swap_ratio_locators_workspace_bytes(Tier::Tier32, T, e0));
            SwapRatioLocators<uint32_t> loc{};
            SubproductTree<uint32_t> r_tree{};
            REQUIRE(compute_swap_ratio_locators_gf32(T, L.data(), R.data(), e0, loc, ws, &r_tree));
            REQUIRE(r_tree.valid() == expect_tree);
            // Independent direct product oracle on sampled indices (covering L_sys, R_sys, L_rep, R_deriv_rep)
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t m = (s < 4u) ? L[s * (e0 / 5u)] : ((s * 19391u) & (T - 1u));
                const uint32_t xm = omega32(m);
                uint32_t ref_l = 1u, ref_r = 1u;
                for (uint32_t i = 0u; i < e0; ++i) {
                    const uint32_t dl = xm ^ omega32(L[i]);
                    if (dl != 0u) ref_l = gf32_mul_log(ref_l, dl);
                    ref_r = gf32_mul_log(ref_r, xm ^ omega32(R[i]));
                }
                REQUIRE(loc.L_sys[m] == ref_l);
                REQUIRE(loc.R_sys[m] == ref_r);

                const uint32_t j = (s * (e0 / 8u)) % e0;
                const uint32_t xj = omega32(R[j]);
                uint32_t ref_lr = 1u, ref_rd = 1u;
                for (uint32_t i = 0u; i < e0; ++i) {
                    ref_lr = gf32_mul_log(ref_lr, xj ^ omega32(L[i]));
                    if (i != j) ref_rd = gf32_mul_log(ref_rd, xj ^ omega32(R[i]));
                }
                REQUIRE(loc.L_rep[j] == ref_lr);
                REQUIRE(loc.R_deriv_rep[j] == ref_rd);
            }
        };
        // Exact boundary checks for both block counts and both domains (128K: 4096/5461; 256K: 8192/10922)
        verify_1b(131072u, 4095u, 1u, true);
        verify_1b(131072u, 4096u, 1u, false);
        verify_1b(131072u, 5460u, 2u, true);
        verify_1b(131072u, 5461u, 2u, false);
        verify_1b(262144u, 8191u, 1u, true);
        verify_1b(262144u, 8192u, 1u, false);
        verify_1b(262144u, 10921u, 2u, true);
        verify_1b(262144u, 10922u, 2u, false);
        verify_1b(262144u, 13259u, 1u, false);
        verify_1b(262144u, 13259u, 2u, false);
    }

    // 7e. Round-2 regressions:
    //     (i)   Malformed wrapping child split on GF32 adjoint & Bostan-LS
    //     (ii)  Block-split above-limit Bostan-LS (fft_limit=64) + GF8 above-256 poly_mul_novel
    //     (iii) multipoint_eval_workspace_bytes for long poly_len (n=64, poly_len=16384)
    //     (iv)  Overlap-safe eval_multipoint* & eval_multipoint_with_tree* (out==poly, out==roots, shifted)
    {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
        // (i) + (ii): GF32 n = 128 block-split Bostan-LS with fft_limit = 64 (B = 32)
        constexpr uint32_t kN128 = 128u;
        std::vector<uint32_t> r128(kN128);
        for (uint32_t i = 0u; i < kN128; ++i) {
            r128[i] = (i == 0u) ? 0u : ((i == 1u) ? 0xFFFFFFFFu : rng.next_u32());
        }
        Workspace ws128(multipoint_eval_workspace_bytes(Tier::Tier32, kN128, 256u));
        SubproductTree<uint32_t> tree128{};
        REQUIRE(build_subproduct_tree_gf32(r128.data(), kN128, tree128, ws128));
        for (size_t plen : {size_t{128u}, size_t{129u}, size_t{160u}}) {
            std::vector<uint32_t> poly(plen);
            for (uint32_t& v : poly) v = rng.next_u32();
            poly[plen - 1u] = 0xA55A1234u;
            std::vector<uint32_t> got(kN128);
            REQUIRE(serval::poly::detail::test_eval_multipoint_bostan_limit_gf32(
                poly.data(), poly.size(), tree128, got.data(), ws128, 64u));
            for (uint32_t i = 0u; i < kN128; ++i) {
                REQUIRE(got[i] == eval_novel_single_gf32(poly.data(), poly.size(), r128[i]));
            }
        }

        // Malformed wrapping child split (mid = 129 > hi = 128) rejected on BOTH adjoint and Bostan-LS!
        {
            const uint32_t lc = tree128.left_child[0];
            const uint32_t rc = tree128.right_child[0];
            const uint32_t orig_mid = tree128.node_end[lc];
            tree128.node_end[lc] = kN128 + 1u;
            tree128.node_begin[rc] = kN128 + 1u;
            std::vector<uint32_t> poly(kN128, 0x77777777u);
            std::vector<uint32_t> got(kN128);
            REQUIRE(!eval_multipoint_with_tree_gf32(poly.data(), poly.size(), tree128, got.data(), ws128));
            REQUIRE(!serval::poly::detail::test_eval_multipoint_bostan_limit_gf32(
                poly.data(), poly.size(), tree128, got.data(), ws128, 64u));
            tree128.node_end[lc] = orig_mid;
            tree128.node_begin[rc] = orig_mid;
        }

#endif
        // GF8 poly_mul_novel_gf8 above 256 (len_a=200, len_b=200 -> out_len=399, block-split size-256 FFT)
        {
            std::vector<uint8_t> a(200u), b(200u), c(399u);
            for (uint8_t& v : a) v = rng.next_u8();
            for (uint8_t& v : b) v = rng.next_u8();
            Workspace ws8(65536u);
            REQUIRE(poly_mul_novel_gf8(a.data(), a.size(), b.data(), b.size(), c.data(), ws8));
            // Verify by exact monomial expansion & evaluation across GF(2^8)
            std::vector<uint8_t> ma(512u, 0u), mb(512u, 0u), mc_ref(512u, 0u), mc_got(512u, 0u);
            std::memcpy(ma.data(), a.data(), a.size());
            std::memcpy(mb.data(), b.data(), b.size());
            std::memcpy(mc_got.data(), c.data(), c.size());
            novel_to_monomial_gf8(ma.data(), 256u);
            novel_to_monomial_gf8(mb.data(), 256u);
            novel_to_monomial_gf8(mc_got.data(), 512u);
            for (size_t i = 0u; i < 200u; ++i) {
                for (size_t j = 0u; j < 200u; ++j) {
                    mc_ref[i + j] ^= gf8_mul(ma[i], mb[j]);
                }
            }
            for (size_t i = 0u; i < 399u; ++i) {
                REQUIRE(mc_got[i] == mc_ref[i]);
            }
        }

        // (iii) multipoint_eval_workspace_bytes for long polynomial (GF32 n = 64, poly_len = 16384)
        {
            constexpr uint32_t kN64 = 64u;
            constexpr size_t kLongLen = 16384u;
            std::vector<uint32_t> r64(kN64);
            for (uint32_t i = 0u; i < kN64; ++i) r64[i] = omega32(i * 19u + 5u);
            std::vector<uint32_t> long_p(kLongLen);
            for (uint32_t& v : long_p) v = rng.next_u32();
            long_p[kLongLen - 1u] = 0x13579BDFu;
            // One-shot sizing: stack-only paths need 0 bytes; general paths match the tree estimate.
            REQUIRE(multipoint_eval_one_shot_workspace_bytes(Tier::Tier32, 1u << 24, 17u) == 0u);
            REQUIRE(multipoint_eval_one_shot_workspace_bytes(Tier::Tier32, 24u, 1u << 20) == 0u);
            REQUIRE(multipoint_eval_one_shot_workspace_bytes(Tier::Tier8, 200u, 200u) == 0u);
            REQUIRE(multipoint_eval_one_shot_workspace_bytes(Tier::Tier16, 4096u, 40u) ==
                    multipoint_eval_workspace_bytes(Tier::Tier16, 4096u, 40u));
            REQUIRE(multipoint_eval_one_shot_workspace_bytes(Tier::Tier32, kN64, kLongLen) ==
                    multipoint_eval_workspace_bytes(Tier::Tier32, kN64, kLongLen));
            REQUIRE(multipoint_eval_workspace_bytes(Tier::Tier32, 16u, 1u << 20) == 0u);
            const size_t est = multipoint_eval_one_shot_workspace_bytes(Tier::Tier32, kN64, kLongLen);
            REQUIRE(est > subproduct_tree_workspace_bytes(Tier::Tier32, kN64));
            std::vector<uint8_t> ext_mem(est + 64u, 0u);
            Workspace exact_ws = Workspace::from_external(ext_mem.data(), ext_mem.size());
            std::vector<uint32_t> got_one(kN64), got_tree(kN64);
            REQUIRE(eval_multipoint_gf32(long_p.data(), long_p.size(), r64.data(), kN64, got_one.data(), exact_ws));
            exact_ws.reset();
            SubproductTree<uint32_t> t64{};
            REQUIRE(build_subproduct_tree_gf32(r64.data(), kN64, t64, exact_ws));
            REQUIRE(eval_multipoint_with_tree_gf32(long_p.data(), long_p.size(), t64, got_tree.data(), exact_ws));
            REQUIRE(got_one == got_tree);
            for (uint32_t i = 0u; i < kN64; i += 7u) {
                REQUIRE(got_one[i] == eval_novel_single_gf32(long_p.data(), long_p.size(), r64[i]));
            }
        }

        // (iv) Overlap-safe eval_multipoint* & eval_multipoint_with_tree* (out==poly, out==roots, left/right shifts)
        {
            Workspace ov_ws(1u << 20u);
            auto check_overlap_gf32 = [&](uint32_t n_pts, size_t plen) {
                std::vector<uint32_t> poly(plen), pts(n_pts), ref(n_pts);
                for (uint32_t& v : poly) v = rng.next_u32();
                for (uint32_t i = 0u; i < n_pts; ++i) pts[i] = omega32(i * 13u + 3u);
                for (uint32_t i = 0u; i < n_pts; ++i) {
                    ref[i] = eval_novel_single_gf32(poly.data(), poly.size(), pts[i]);
                }
                // out == poly
                {
                    std::vector<uint32_t> buf(std::max<size_t>(plen, n_pts), 0u);
                    std::memcpy(buf.data(), poly.data(), plen * sizeof(uint32_t));
                    REQUIRE(eval_multipoint_gf32(buf.data(), plen, pts.data(), n_pts, buf.data(), ov_ws));
                    for (uint32_t i = 0u; i < n_pts; ++i) REQUIRE(buf[i] == ref[i]);
                }
                // out right-shifted over eval_elems: eval_elems = buf, out = buf + 3
                {
                    std::vector<uint32_t> buf(n_pts + 5u, 0u);
                    std::memcpy(buf.data(), pts.data(), n_pts * sizeof(uint32_t));
                    REQUIRE(eval_multipoint_gf32(poly.data(), plen, buf.data(), n_pts, buf.data() + 3u, ov_ws));
                    for (uint32_t i = 0u; i < n_pts; ++i) REQUIRE(buf[3u + i] == ref[i]);
                }
                // out left-shifted over eval_elems: eval_elems = buf + 3, out = buf
                {
                    std::vector<uint32_t> buf(n_pts + 5u, 0u);
                    std::memcpy(buf.data() + 3u, pts.data(), n_pts * sizeof(uint32_t));
                    REQUIRE(eval_multipoint_gf32(poly.data(), plen, buf.data() + 3u, n_pts, buf.data(), ov_ws));
                    for (uint32_t i = 0u; i < n_pts; ++i) REQUIRE(buf[i] == ref[i]);
                }
                // eval_multipoint_with_tree: out == poly & right-shifted over tree.roots copy
                ov_ws.reset();
                SubproductTree<uint32_t> tree{};
                REQUIRE(build_subproduct_tree_gf32(pts.data(), n_pts, tree, ov_ws));
                {
                    std::vector<uint32_t> buf(std::max<size_t>(plen, n_pts), 0u);
                    std::memcpy(buf.data(), poly.data(), plen * sizeof(uint32_t));
                    REQUIRE(eval_multipoint_with_tree_gf32(buf.data(), plen, tree, buf.data(), ov_ws));
                    for (uint32_t i = 0u; i < n_pts; ++i) REQUIRE(buf[i] == ref[i]);
                }
                if (n_pts <= 16u || plen <= 16u) {
                    std::vector<uint32_t> rbuf(n_pts + 5u, 0u);
                    std::memcpy(rbuf.data(), pts.data(), n_pts * sizeof(uint32_t));
                    SubproductTree<uint32_t> t_alias = tree;
                    t_alias.roots = rbuf.data();
                    REQUIRE(eval_multipoint_with_tree_gf32(poly.data(), plen, t_alias, rbuf.data() + 3u, ov_ws));
                    for (uint32_t i = 0u; i < n_pts; ++i) REQUIRE(rbuf[3u + i] == ref[i]);
                }
            };
            check_overlap_gf32(12u, 12u);   // small n & small poly
            check_overlap_gf32(12u, 40u);   // small n & large poly
            check_overlap_gf32(40u, 12u);   // large n & small poly
            check_overlap_gf32(64u, 64u);   // large adjoint path

            // GF8 1-FFT right-shifted overlap (n = 48)
            {
                constexpr uint32_t kN8 = 48u;
                std::vector<uint8_t> p8(40u), r8(kN8), ref8(kN8);
                for (uint8_t& v : p8) v = rng.next_u8();
                for (uint32_t i = 0u; i < kN8; ++i) {
                    r8[i] = omega8(static_cast<uint8_t>(i * 3u + 1u));
                    ref8[i] = eval_novel_single_gf8(p8.data(), p8.size(), r8[i]);
                }
                std::vector<uint8_t> buf(kN8 + 5u, 0u);
                std::memcpy(buf.data(), r8.data(), kN8);
                REQUIRE(eval_multipoint_gf8(p8.data(), p8.size(), buf.data(), kN8, buf.data() + 3u, ov_ws));
                for (uint32_t i = 0u; i < kN8; ++i) REQUIRE(buf[3u + i] == ref8[i]);
            }
            // GF16 1-FFT right-shifted overlap (n = 4100)
            {
                constexpr uint32_t kN16 = 4100u;
                std::vector<uint16_t> p16(40u), r16(kN16);
                for (uint16_t& v : p16) v = static_cast<uint16_t>(rng.next_u32());
                for (uint32_t i = 0u; i < kN16; ++i) r16[i] = omega16(static_cast<uint16_t>(i * 7u));
                std::vector<uint16_t> buf(kN16 + 5u, 0u);
                std::memcpy(buf.data(), r16.data(), kN16 * sizeof(uint16_t));
                REQUIRE(eval_multipoint_gf16(p16.data(), p16.size(), buf.data(), kN16, buf.data() + 3u, ov_ws));
                for (uint32_t i = 0u; i < kN16; i += 67u) {
                    REQUIRE(buf[3u + i] == eval_novel_single_gf16(p16.data(), p16.size(), r16[i]));
                }
            }
            // GF16 shifted out = roots + 1 overlap when the 128 KiB full-field FFT allocation fails
            // (120 KiB eval scratch): both the adjoint path (roots in V_12) and the coset-exhausted
            // Bostan-LS path (all 16 V_12-cosets occupied) must stage outputs and stay exact.
            for (int variant = 0; variant < 2; ++variant) {
                constexpr uint32_t kN4 = 4096u;
                std::vector<uint16_t> rbuf(kN4 + 1u, 0u);
                for (uint32_t i = 0u; i < kN4; ++i) {
                    const uint32_t idx = (variant == 0) ? i : (((i & 15u) << 12u) | (i >> 4u));
                    rbuf[i] = omega16(static_cast<uint16_t>(idx));
                }
                std::vector<uint16_t> p40(40u);
                for (uint16_t& v : p40) v = static_cast<uint16_t>(rng.next_u32());
                p40[39] = 0x2B2Bu;
                std::vector<uint16_t> ref4(kN4);
                for (uint32_t i = 0u; i < kN4; ++i) {
                    ref4[i] = eval_novel_single_gf16(p40.data(), p40.size(), rbuf[i]);
                }
                Workspace tws(subproduct_tree_workspace_bytes(Tier::Tier16, kN4));
                SubproductTree<uint16_t> t4{};
                REQUIRE(build_subproduct_tree_gf16(rbuf.data(), kN4, t4, tws));
                SubproductTree<uint16_t> t_alias = t4;
                t_alias.roots = rbuf.data();
                Workspace ews(120u * 1024u);
                REQUIRE(eval_multipoint_with_tree_gf16(p40.data(), p40.size(), t_alias, rbuf.data() + 1u, ews));
                for (uint32_t i = 0u; i < kN4; ++i) {
                    REQUIRE(rbuf[1u + i] == ref4[i]);
                }
            }
        }
    }

    std::printf("[PASS] Wave 2 multipoint eval (adjoint + Bostan-LS + block-split + overlap + GF16 1-FFT) & 1B gate\n");
}

// ============================================================================
// 8. Wave 2 Transposed Sparse Payload Evaluation (eval_sparse_payload_slab_gf*)
// ============================================================================

template <typename T>
void test_transposed_sparse_eval_tier(const char* label,
                                      const std::vector<uint32_t>& T_list,
                                      uint64_t seed) {
    using namespace serval;
    using namespace serval::poly;
    SplitMix64 rng(seed);
    const kernels::KernelTable* kts[2] = {nullptr, &kernels::get_kernels()};
    constexpr uint32_t kPlanes = static_cast<uint32_t>(tier_planes(TestField<T>::kTier));
    auto fft_fn = [](T* buf, uint32_t n, T shift) {
        if constexpr (std::is_same_v<T, uint8_t>) lch_fft_scalar_gf8(buf, n, shift);
        else if constexpr (std::is_same_v<T, uint16_t>) lch_fft_scalar_gf16(buf, n, shift);
        else lch_fft_scalar_gf32(buf, n, shift);
    };
    auto eval_single_fn = [](const T* poly, size_t len, T x) -> T {
        if constexpr (std::is_same_v<T, uint8_t>) return eval_novel_single_gf8(poly, len, x);
        else if constexpr (std::is_same_v<T, uint16_t>) return eval_novel_single_gf16(poly, len, x);
        else return eval_novel_single_gf32(poly, len, x);
    };

    for (uint32_t T_domain : T_list) {
        const uint32_t log_t = floor_log2(T_domain);
        std::vector<uint32_t> ks_list;
        for (uint32_t cand : {1u, 2u, 7u, 8u, 9u, T_domain / 2u, T_domain / 2u + 1u, T_domain - 1u, T_domain}) {
            if (cand >= 1u && cand <= T_domain) {
                if constexpr (std::is_same_v<T, uint8_t>) {
                    if (T_domain + cand > 256u) continue;
                }
                if (std::find(ks_list.begin(), ks_list.end(), cand) == ks_list.end()) {
                    ks_list.push_back(cand);
                }
            }
        }

        for (uint32_t k_s : ks_list) {
            std::vector<uint32_t> coords(k_s);
            for (uint32_t i = 0u; i < k_s; ++i) {
                if constexpr (std::is_same_v<T, uint8_t>) {
                    coords[i] = T_domain + i;
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    coords[i] = T_domain + ((i * 19u + 3u) % (65536u - T_domain));
                } else {
                    if (i == 0u) {
                        coords[i] = 0xFFFFFFFFu;
                    } else if (i == 1u && k_s >= 4u) {
                        coords[i] = 0xFFFFFFFFu;  // deliberate duplicate outside V_t!
                    } else {
                        coords[i] = T_domain + i * 100003u + 7u;
                    }
                }
            }

            Workspace tree_ws(sparse_payload_tree_workspace_bytes(TestField<T>::kTier, k_s) +
                              sparse_eval_scales_workspace_bytes(TestField<T>::kTier, T_domain, k_s));
            SparsePayloadTree<T> tree{};
            SparseEvalScales<T> scales{};
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(build_sparse_payload_tree_gf8(coords.data(), k_s, tree, tree_ws));
                REQUIRE(build_sparse_eval_scales_gf8(tree, T_domain, scales, tree_ws));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                REQUIRE(build_sparse_payload_tree_gf16(coords.data(), k_s, tree, tree_ws));
                REQUIRE(build_sparse_eval_scales_gf16(tree, T_domain, scales, tree_ws));
            } else {
                REQUIRE(build_sparse_payload_tree_gf32(coords.data(), k_s, tree, tree_ws));
                REQUIRE(build_sparse_eval_scales_gf32(tree, T_domain, scales, tree_ws));
            }
            REQUIRE(tree.valid());
            REQUIRE(scales.valid());

            // Test BOTH unaligned non-64B slab [13, 79) (width 66) AND 64B-aligned [64, 192) (width 128)
            const std::pair<size_t, size_t> slabs[2] = {{13u, 79u}, {64u, 192u}};
            for (int si = 0; si < 2; ++si) {
                const size_t byte_begin = slabs[si].first;
                const size_t byte_end = slabs[si].second;
                const size_t kStride = 208u;

                // Build random polynomial P[0..T-1] in novel basis across byte positions [0..kStride)
                std::vector<uint8_t> in_novel(size_t{kPlanes} * T_domain * kStride, 0x3Au);
                for (uint32_t z = 0u; z < T_domain; ++z) {
                    for (uint32_t q = 0u; q < kPlanes; ++q) {
                        for (size_t b = byte_begin; b < byte_end; ++b) {
                            in_novel[(static_cast<size_t>(q) * T_domain + z) * kStride + b] = rng.next_u8();
                        }
                    }
                }
                // Precompute systematic evaluations P(omega_z) for input_is_evals == true test
                std::vector<uint8_t> in_evals = in_novel;
                for (size_t b = byte_begin; b < byte_end; ++b) {
                    std::vector<T> col(T_domain);
                    for (uint32_t z = 0u; z < T_domain; ++z) {
                        T val = 0u;
                        for (uint32_t q = 0u; q < kPlanes; ++q) {
                            val = static_cast<T>(
                                val | (static_cast<T>(in_novel[(static_cast<size_t>(q) * T_domain + z) * kStride + b]) << (8u * q)));
                        }
                        col[z] = val;
                    }
                    if (T_domain > 1u) {
                        fft_fn(col.data(), T_domain, T{0});
                    }
                    for (uint32_t z = 0u; z < T_domain; ++z) {
                        for (uint32_t q = 0u; q < kPlanes; ++q) {
                            in_evals[(static_cast<size_t>(q) * T_domain + z) * kStride + b] =
                                static_cast<uint8_t>((col[z] >> (8u * q)) & 0xFFu);
                        }
                    }
                }

                // Compute brute-force expected P(x_i) on [byte_begin, byte_end)
                std::vector<T> ref_vals(static_cast<size_t>(k_s) * (byte_end - byte_begin));
                std::vector<T> poly_col(T_domain);
                for (size_t b = byte_begin; b < byte_end; ++b) {
                    for (uint32_t z = 0u; z < T_domain; ++z) {
                        T val = 0u;
                        for (uint32_t q = 0u; q < kPlanes; ++q) {
                            val = static_cast<T>(
                                val | (static_cast<T>(in_novel[(static_cast<size_t>(q) * T_domain + z) * kStride + b]) << (8u * q)));
                        }
                        poly_col[z] = val;
                    }
                    for (uint32_t i = 0u; i < k_s; ++i) {
                        ref_vals[static_cast<size_t>(i) * (byte_end - byte_begin) + (b - byte_begin)] =
                            eval_single_fn(poly_col.data(), T_domain, tree.scalar_tree.roots[i]);
                    }
                }

                Workspace scr_ws(sparse_payload_eval_scratch_bytes(
                    TestField<T>::kTier, T_domain, k_s, byte_end - byte_begin));

                for (bool input_is_evals : {false, true}) {
                    const auto& in_buf = input_is_evals ? in_evals : in_novel;
                    for (const kernels::KernelTable* kt : kts) {
                        // Test split PlaneRows (and strided PlaneRows for si == 1 on multi-plane tiers)
                        const bool use_strided = (kPlanes > 1u && si == 1 && kt != nullptr);
                        std::vector<uint8_t> out_buf(size_t{kPlanes} * k_s * kStride, 0x55u);
                        std::vector<uint8_t*> out_ptrs[4];
                        for (uint32_t q = 0u; q < kPlanes; ++q) {
                            out_ptrs[q].resize(k_s);
                            for (uint32_t i = 0u; i < k_s; ++i) {
                                if (use_strided) {
                                    out_ptrs[0][i] = out_buf.data() + static_cast<size_t>(i) * kPlanes * kStride;
                                } else {
                                    out_ptrs[q][i] = out_buf.data() + (static_cast<size_t>(q) * k_s + i) * kStride;
                                }
                            }
                        }

                        scr_ws.reset();
                        bool ok = false;
                        if constexpr (std::is_same_v<T, uint8_t>) {
                            ok = eval_sparse_payload_slab_gf8(
                                tree, scales, in_buf.data(), kStride, input_is_evals,
                                out_ptrs[0].data(), byte_begin, byte_end, scr_ws, kt);
                        } else if constexpr (std::is_same_v<T, uint16_t>) {
                            const auto in_slab = kernels::make_const_slab2(
                                in_buf.data(), in_buf.data() + static_cast<size_t>(T_domain) * kStride, kStride);
                            const auto out_r = use_strided
                                ? kernels::make_plane_rows_strided(out_ptrs[0].data(), kStride)
                                : kernels::make_plane_rows2(out_ptrs[0].data(), out_ptrs[1].data());
                            ok = eval_sparse_payload_slab_gf16(
                                tree, scales, in_slab, input_is_evals, out_r, byte_begin, byte_end, scr_ws, kt);
                        } else {
                            const auto in_slab = kernels::make_const_slab4(
                                in_buf.data(),
                                in_buf.data() + static_cast<size_t>(T_domain) * kStride,
                                in_buf.data() + static_cast<size_t>(2u * T_domain) * kStride,
                                in_buf.data() + static_cast<size_t>(3u * T_domain) * kStride,
                                kStride);
                            const auto out_r = use_strided
                                ? kernels::make_plane_rows_strided(out_ptrs[0].data(), kStride)
                                : kernels::make_plane_rows4(out_ptrs[0].data(), out_ptrs[1].data(),
                                                            out_ptrs[2].data(), out_ptrs[3].data());
                            ok = eval_sparse_payload_slab_gf32(
                                tree, scales, in_slab, input_is_evals, out_r, byte_begin, byte_end, scr_ws, kt);
                        }
                        REQUIRE(ok);

                        // Verify exact bit-match on [byte_begin, byte_end) AND untouched 0x55 guard bands!
                        for (uint32_t i = 0u; i < k_s; ++i) {
                            for (uint32_t q = 0u; q < kPlanes; ++q) {
                                const uint8_t* row_q = use_strided
                                    ? (out_ptrs[0][i] + static_cast<size_t>(q) * kStride)
                                    : out_ptrs[q][i];
                                for (size_t b = 0u; b < byte_begin; ++b) {
                                    REQUIRE(row_q[b] == 0x55u);
                                }
                                for (size_t b = byte_end; b < kStride; ++b) {
                                    REQUIRE(row_q[b] == 0x55u);
                                }
                            }
                            for (size_t b = byte_begin; b < byte_end; ++b) {
                                T got = 0u;
                                for (uint32_t q = 0u; q < kPlanes; ++q) {
                                    const uint8_t* row_q = use_strided
                                        ? (out_ptrs[0][i] + static_cast<size_t>(q) * kStride)
                                        : out_ptrs[q][i];
                                    got = static_cast<T>(got | (static_cast<T>(row_q[b]) << (8u * q)));
                                }
                                REQUIRE(got == ref_vals[static_cast<size_t>(i) * (byte_end - byte_begin) + (b - byte_begin)]);
                            }
                        }
                    }
                }
            }
        }
        (void)log_t;
    }

    std::printf("[PASS] %s transposed sparse payload eval (T=1..max, leaf/non-elided/elided, evals/novel, SIMD/scalar, guards)\n",
                label);
}

void test_transposed_sparse_eval_hardening_and_parallel() {
    using namespace serval;
    using namespace serval::poly;

    // 8a. Reject in-V_t coordinates, k_s > T_domain, T_domain > max_dom, OOM rollback, mismatched scales
    {
        Workspace ws(1u << 20u);
        REQUIRE(ws.alloc_bytes(64u) != nullptr);
        const size_t base_used = ws.used();

        // GF8: coordinate inside V_4 (coord = 7 < 16) must be rejected with exact ws rollback!
        const uint32_t bad_coords[3] = {16u, 7u, 19u};
        SparsePayloadTree<uint8_t> bad_tree{};
        REQUIRE(build_sparse_payload_tree_gf8(bad_coords, 3u, bad_tree, ws));
        const size_t after_tree = ws.used();
        SparseEvalScales<uint8_t> sc8{};
        REQUIRE(!build_sparse_eval_scales_gf8(bad_tree, 16u, sc8, ws));
        REQUIRE(!sc8.valid());
        REQUIRE(ws.used() == after_tree);

        // GF8: T = 256 has no elements outside V_8 -> must reject!
        const uint32_t c256[1] = {200u};
        SparsePayloadTree<uint8_t> t256{};
        REQUIRE(build_sparse_payload_tree_gf8(c256, 1u, t256, ws));
        const size_t m256 = ws.used();
        REQUIRE(!build_sparse_eval_scales_gf8(t256, 256u, sc8, ws));
        REQUIRE(ws.used() == m256);

        // k_s > T_domain must be rejected
        const uint32_t c_big[5] = {8u, 9u, 10u, 11u, 12u};
        SparsePayloadTree<uint8_t> t_big{};
        REQUIRE(build_sparse_payload_tree_gf8(c_big, 5u, t_big, ws));
        REQUIRE(!build_sparse_eval_scales_gf8(t_big, 4u, sc8, ws));

        // OOM rollback on build_sparse_eval_scales_gf32:
        // (a) 1st alloc failure, AND (b) 3rd alloc (`a_eval`) failure after BOTH resident arrays succeed!
        const uint32_t c32[16] = {
            64u, 65u, 66u, 67u, 68u, 69u, 70u, 71u,
            72u, 73u, 74u, 75u, 76u, 77u, 78u, 79u
        };
        SparsePayloadTree<uint32_t> t32{};
        REQUIRE(build_sparse_payload_tree_gf32(c32, 16u, t32, ws));
        Workspace tiny_ws(64u);
        SparseEvalScales<uint32_t> sc32{};
        REQUIRE(!build_sparse_eval_scales_gf32(t32, 64u, sc32, tiny_ws));
        REQUIRE(!sc32.valid());
        REQUIRE(tiny_ws.used() == 0u);

        // 3rd-alloc (`a_eval`) failure: inv_A (64*4=256B) + s_at_x (16*4=64B) fit after a 64B prefix,
        // but a_eval (256B) overflows 448B capacity -> MUST rewind cleanly to pre-call 64B mark!
        {
            alignas(64) std::array<uint8_t, 448> exact_buf{};
            Workspace third_ws = Workspace::from_external(exact_buf.data(), exact_buf.size());
            REQUIRE(third_ws.alloc_bytes(64u) != nullptr);
            const size_t mark_before = third_ws.used();
            SparseEvalScales<uint32_t> sc_fail{};
            REQUIRE(!build_sparse_eval_scales_gf32(t32, 64u, sc_fail, third_ws));
            REQUIRE(!sc_fail.valid());
            REQUIRE(third_ws.used() == mark_before);
            // Pins the failure at the 3rd allocation: 64 (prefix) + 256 (inv_A) + 64 (s_at_x).
            REQUIRE(third_ws.high_water_mark() == 384u);
        }

        // Deep recursive OOM failure in eval_sparse_payload_slab_gf32: w_buf fits, internal buf_r fails ->
        // MUST return false and rewind scratch_ws to exact entry mark!
        {
            SparseEvalScales<uint32_t> sc_ok{};
            REQUIRE(build_sparse_eval_scales_gf32(t32, 64u, sc_ok, ws));
            std::vector<uint8_t> in_mem(size_t{4u} * 64u * 64u, 0x11u);
            std::vector<uint8_t> out_mem(size_t{4u} * 16u * 64u, 0x22u);
            std::vector<uint8_t*> op[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                op[q].resize(16u);
                for (uint32_t i = 0u; i < 16u; ++i) op[q][i] = out_mem.data() + (static_cast<size_t>(q) * 16u + i) * 64u;
            }
            const auto in_s = kernels::make_const_slab4(
                in_mem.data(), in_mem.data() + 4096u, in_mem.data() + 8192u, in_mem.data() + 12288u, 64u);
            const auto out_r = kernels::make_plane_rows4(op[0].data(), op[1].data(), op[2].data(), op[3].data());
            // w_buf needs 4 * 64 * 64 = 16384B; root buf_r needs 4 * 16 * 64 = 4096B -> 18432B fails inside rec!
            Workspace deep_ws(18432u);
            REQUIRE(deep_ws.alloc_bytes(64u) != nullptr);
            const size_t before_rec = deep_ws.used();
            REQUIRE(!eval_sparse_payload_slab_gf32(t32, sc_ok, in_s, false, out_r, 0u, 64u, deep_ws, nullptr));
            REQUIRE(deep_ws.used() == before_rec);
            // Pins the failure inside recursion: 64 + 16384 (w_buf) + 1024 (first right plane).
            REQUIRE(deep_ws.high_water_mark() == 17472u);
        }

        // Valid empty tree (k_s == 0) + valid empty scales with nullptr payload pointers -> succeeds!
        {
            SparsePayloadTree<uint8_t> et8{};
            SparseEvalScales<uint8_t> es8{};
            REQUIRE(build_sparse_payload_tree_gf8(nullptr, 0u, et8, ws));
            REQUIRE(build_sparse_eval_scales_gf8(et8, 16u, es8, ws));
            REQUIRE(et8.valid() && es8.valid());
            Workspace empty_scr;
            REQUIRE(eval_sparse_payload_slab_gf8(et8, es8, nullptr, 0u, false, nullptr, 0u, 64u, empty_scr, nullptr));

            SparsePayloadTree<uint32_t> et32{};
            SparseEvalScales<uint32_t> es32{};
            REQUIRE(build_sparse_payload_tree_gf32(nullptr, 0u, et32, ws));
            REQUIRE(build_sparse_eval_scales_gf32(et32, 16u, es32, ws));
            REQUIRE(et32.valid() && es32.valid());
            REQUIRE(eval_sparse_payload_slab_gf32(
                et32, es32, kernels::ConstPlaneSlab{}, false, kernels::PlaneRows{}, 0u, 64u, empty_scr, nullptr));
        }

        // Same-size, different-root scales mismatch (GF8 T=2: coords {2} vs {3}; plus GF32) MUST return false!
        {
            const uint32_t ca[1] = {2u}, cb[1] = {3u};
            SparsePayloadTree<uint8_t> ta{}, tb{};
            SparseEvalScales<uint8_t> sa{};
            REQUIRE(build_sparse_payload_tree_gf8(ca, 1u, ta, ws));
            REQUIRE(build_sparse_payload_tree_gf8(cb, 1u, tb, ws));
            REQUIRE(build_sparse_eval_scales_gf8(ta, 2u, sa, ws));
            uint8_t in8[2] = {0u, 1u};
            uint8_t out8_val = 0xAAu;
            uint8_t* out8_ptr[1] = {&out8_val};
            Workspace s_ws(4096u);
            REQUIRE(!eval_sparse_payload_slab_gf8(tb, sa, in8, 1u, false, out8_ptr, 0u, 1u, s_ws, nullptr));

            const uint32_t ca32[1] = {100u}, cb32[1] = {200u};
            SparsePayloadTree<uint32_t> ta32{}, tb32{};
            SparseEvalScales<uint32_t> sa32{};
            REQUIRE(build_sparse_payload_tree_gf32(ca32, 1u, ta32, ws));
            REQUIRE(build_sparse_payload_tree_gf32(cb32, 1u, tb32, ws));
            REQUIRE(build_sparse_eval_scales_gf32(ta32, 2u, sa32, ws));
            uint8_t in32[8]{}, out32[4]{};
            uint8_t* op32[4] = {&out32[0], &out32[1], &out32[2], &out32[3]};
            const auto in32_s = kernels::make_const_slab4(in32, in32 + 2, in32 + 4, in32 + 6, 1u);
            const auto out32_r = kernels::make_plane_rows4(&op32[0], &op32[1], &op32[2], &op32[3]);
            REQUIRE(!eval_sparse_payload_slab_gf32(tb32, sa32, in32_s, false, out32_r, 0u, 1u, s_ws, nullptr));
        }

        // Malformed SparsePayloadTree (tampered node_fft_size[0]=2 on 10-root tree, out-of-range child,
        // and wrapping child midpoint) MUST be rejected by BOTH merge and eval!
        {
            const uint32_t c10[10] = {16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u};
            SparsePayloadTree<uint8_t> t10{};
            SparseEvalScales<uint8_t> s10{};
            REQUIRE(build_sparse_payload_tree_gf8(c10, 10u, t10, ws));
            REQUIRE(build_sparse_eval_scales_gf8(t10, 16u, s10, ws));
            std::vector<uint8_t> in_rows_mem(10u * 64u, 1u), out_n_mem(10u * 64u, 0u), in_poly(16u * 64u, 2u);
            std::vector<const uint8_t*> in_ptrs(10u);
            std::vector<uint8_t*> out_ptrs(10u);
            for (uint32_t i = 0u; i < 10u; ++i) {
                in_ptrs[i] = in_rows_mem.data() + i * 64u;
                out_ptrs[i] = out_n_mem.data() + i * 64u;
            }
            Workspace scr10(65536u);
            // (1) Tampered cached FFT size (2 instead of 16)
            const uint32_t orig_s = t10.node_fft_size[0];
            t10.node_fft_size[0] = 2u;
            REQUIRE(!merge_sparse_payload_slab_gf8(t10, in_ptrs.data(), out_n_mem.data(), 64u, 0u, 64u, scr10, nullptr));
            REQUIRE(!eval_sparse_payload_slab_gf8(t10, s10, in_poly.data(), 64u, false, out_ptrs.data(), 0u, 64u, scr10, nullptr));
            t10.node_fft_size[0] = orig_s;
            // (2) Out-of-range child index
            const uint32_t orig_lc = t10.scalar_tree.left_child[0];
            t10.scalar_tree.left_child[0] = 999u;
            REQUIRE(!merge_sparse_payload_slab_gf8(t10, in_ptrs.data(), out_n_mem.data(), 64u, 0u, 64u, scr10, nullptr));
            REQUIRE(!eval_sparse_payload_slab_gf8(t10, s10, in_poly.data(), 64u, false, out_ptrs.data(), 0u, 64u, scr10, nullptr));
            t10.scalar_tree.left_child[0] = orig_lc;
            // (3) Wrapping child midpoint (mid = 11 > hi = 10)
            const uint32_t rc10 = t10.scalar_tree.right_child[0];
            const uint32_t orig_mid = t10.scalar_tree.node_end[orig_lc];
            t10.scalar_tree.node_end[orig_lc] = 11u;
            t10.scalar_tree.node_begin[rc10] = 11u;
            REQUIRE(!merge_sparse_payload_slab_gf8(t10, in_ptrs.data(), out_n_mem.data(), 64u, 0u, 64u, scr10, nullptr));
            REQUIRE(!eval_sparse_payload_slab_gf8(t10, s10, in_poly.data(), 64u, false, out_ptrs.data(), 0u, 64u, scr10, nullptr));
            t10.scalar_tree.node_end[orig_lc] = orig_mid;
            t10.scalar_tree.node_begin[rc10] = orig_mid;
            // (4) In-range midpoint disagreeing with the builder midpoint (boundary 6 instead of 5).
            //     Both resulting leaf matrices (6x5 = 30 at offset 0, 4x3 = 12 at offset 20) still fit
            //     the 40-element pool, so only the midpoint check can reject this descriptor.
            REQUIRE(orig_mid == 5u);
            REQUIRE(t10.leaf_mat_pool_elems == 40u);
            t10.scalar_tree.node_end[orig_lc] = 6u;
            t10.scalar_tree.node_begin[rc10] = 6u;
            REQUIRE(!merge_sparse_payload_slab_gf8(t10, in_ptrs.data(), out_n_mem.data(), 64u, 0u, 64u, scr10, nullptr));
            REQUIRE(!eval_sparse_payload_slab_gf8(t10, s10, in_poly.data(), 64u, false, out_ptrs.data(), 0u, 64u, scr10, nullptr));
            t10.scalar_tree.node_end[orig_lc] = orig_mid;
            t10.scalar_tree.node_begin[rc10] = orig_mid;
            // (5) Corrupt cached pool offsets (leaf matrix & frequency vectors) with a correct shape
            const size_t orig_leaf_off = t10.leaf_mat_offset[rc10];
            t10.leaf_mat_offset[rc10] = t10.leaf_mat_pool_elems - 1u;
            REQUIRE(!merge_sparse_payload_slab_gf8(t10, in_ptrs.data(), out_n_mem.data(), 64u, 0u, 64u, scr10, nullptr));
            REQUIRE(!eval_sparse_payload_slab_gf8(t10, s10, in_poly.data(), 64u, false, out_ptrs.data(), 0u, 64u, scr10, nullptr));
            t10.leaf_mat_offset[rc10] = orig_leaf_off;
            const size_t orig_fl = t10.freq_left_offset[0];
            t10.freq_left_offset[0] = std::numeric_limits<size_t>::max() - 3u;
            REQUIRE(!merge_sparse_payload_slab_gf8(t10, in_ptrs.data(), out_n_mem.data(), 64u, 0u, 64u, scr10, nullptr));
            t10.freq_left_offset[0] = orig_fl;
            const size_t orig_fr = t10.freq_right_offset[0];
            t10.freq_right_offset[0] = t10.freq_pool_elems - 1u;
            REQUIRE(!eval_sparse_payload_slab_gf8(t10, s10, in_poly.data(), 64u, false, out_ptrs.data(), 0u, 64u, scr10, nullptr));
            t10.freq_right_offset[0] = orig_fr;
            // Restored descriptor still works end to end.
            REQUIRE(merge_sparse_payload_slab_gf8(t10, in_ptrs.data(), out_n_mem.data(), 64u, 0u, 64u, scr10, nullptr));
            REQUIRE(eval_sparse_payload_slab_gf8(t10, s10, in_poly.data(), 64u, false, out_ptrs.data(), 0u, 64u, scr10, nullptr));
        }

        // Exact-capacity 64-offset (`used() % 64 == 0..63`) external workspace sweep for BOTH merge & eval!
        {
            constexpr uint32_t kT = 32u, kKs = 19u;
            constexpr size_t kSlab = 66u;
            std::vector<uint32_t> c19(kKs);
            for (uint32_t i = 0u; i < kKs; ++i) c19[i] = 100u + i;
            SparsePayloadTree<uint32_t> t19{};
            SparseEvalScales<uint32_t> s19{};
            REQUIRE(build_sparse_payload_tree_gf32(c19.data(), kKs, t19, ws));
            REQUIRE(build_sparse_eval_scales_gf32(t19, kT, s19, ws));

            const size_t merge_need = sparse_payload_merge_scratch_bytes(Tier::Tier32, kKs, kSlab);
            const size_t eval_need = sparse_payload_eval_scratch_bytes(Tier::Tier32, kT, kKs, kSlab);
            std::vector<uint8_t> m_backing(merge_need + 128u, 0u);
            std::vector<uint8_t> e_backing(eval_need + 128u, 0u);
            std::vector<uint8_t> w_in(size_t{4u} * kKs * kSlab, 0x3Cu);
            std::vector<uint8_t> n_out(size_t{4u} * kKs * kSlab, 0u);
            std::vector<uint8_t> p_in(size_t{4u} * kT * kSlab, 0x5Au);
            std::vector<uint8_t> r_out(size_t{4u} * kKs * kSlab, 0u);
            std::vector<const uint8_t*> wp_in[4];
            std::vector<uint8_t*> rp_out[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                wp_in[q].resize(kKs);
                rp_out[q].resize(kKs);
                for (uint32_t i = 0u; i < kKs; ++i) {
                    wp_in[q][i] = w_in.data() + (static_cast<size_t>(q) * kKs + i) * kSlab;
                    rp_out[q][i] = r_out.data() + (static_cast<size_t>(q) * kKs + i) * kSlab;
                }
            }
            const auto w_rows = kernels::make_const_plane_rows4(wp_in[0].data(), wp_in[1].data(), wp_in[2].data(), wp_in[3].data());
            const auto n_slab = kernels::make_slab4(n_out.data(), n_out.data() + kKs * kSlab,
                                                    n_out.data() + 2u * kKs * kSlab, n_out.data() + 3u * kKs * kSlab, kSlab);
            const auto p_slab = kernels::make_const_slab4(p_in.data(), p_in.data() + kT * kSlab,
                                                          p_in.data() + 2u * kT * kSlab, p_in.data() + 3u * kT * kSlab, kSlab);
            const auto e_rows = kernels::make_plane_rows4(rp_out[0].data(), rp_out[1].data(), rp_out[2].data(), rp_out[3].data());
            for (size_t off = 0u; off < 64u; ++off) {
                const uintptr_t base_m = (reinterpret_cast<uintptr_t>(m_backing.data()) + 63u) & ~uintptr_t{63u};
                Workspace mws_tight = Workspace::from_external(reinterpret_cast<void*>(base_m), merge_need + off);
                if (off > 0u) REQUIRE(mws_tight.alloc_bytes(off, 1u) != nullptr);
                REQUIRE(mws_tight.used() == off && mws_tight.remaining() == merge_need);
                REQUIRE(merge_sparse_payload_slab_gf32(t19, w_rows, n_slab, 0u, kSlab, mws_tight, &kernels::get_kernels()));

                const uintptr_t base_e = (reinterpret_cast<uintptr_t>(e_backing.data()) + 63u) & ~uintptr_t{63u};
                Workspace ews_tight = Workspace::from_external(reinterpret_cast<void*>(base_e), eval_need + off);
                if (off > 0u) REQUIRE(ews_tight.alloc_bytes(off, 1u) != nullptr);
                REQUIRE(ews_tight.used() == off && ews_tight.remaining() == eval_need);
                REQUIRE(eval_sparse_payload_slab_gf32(t19, s19, p_slab, false, e_rows, 0u, kSlab, ews_tight, &kernels::get_kernels()));
            }
        }

        // Workspace/scratch estimators reject invalid tiers/domains and saturate cleanly
        REQUIRE(sparse_eval_scales_workspace_bytes(Tier::Tier8, 512u, 10u) == 0u);
        REQUIRE(sparse_eval_scales_workspace_bytes(Tier::Tier16, 65536u, 0u) == 0u);
        REQUIRE(sparse_eval_scales_workspace_bytes(Tier::Tier32, 16u, 17u) == 0u);
        REQUIRE(sparse_payload_eval_scratch_bytes(Tier::Tier8, 512u, 10u, 64u) == 0u);
        REQUIRE(sparse_payload_eval_scratch_bytes(Tier::Tier16, 64u, 0u, 64u) == 0u);
        REQUIRE(sparse_payload_eval_scratch_bytes(Tier::Tier16, 64u, 16u, 0u) == 0u);
        const size_t kMaxS = std::numeric_limits<size_t>::max();
        const size_t kSat = kMaxS & ~(kWorkspaceAlignment - 1u);
        REQUIRE(sparse_payload_eval_scratch_bytes(Tier::Tier32, 64u, 32u, kMaxS) == kSat);
        REQUIRE(sparse_payload_eval_scratch_bytes(Tier::Tier32, 512u, 256u, kMaxS / 1024u) == kSat);
        (void)base_used;
    }

    // 8b. 129B exact-end slab (padded XOR branch nbytes >= 128), L2-tile-crossing (T=1024, k_s=600, 1024B),
    //     and odd-cut 4-thread parallel slab evaluation verifying scalar oracle + resident immutability!
    {
        // (i) 129B exact-end unpadded source & output buffers (ASan covers the external planes; internal scratch rows are 64B-padded)
        {
            constexpr uint32_t kT = 64u, kS = 37u;
            constexpr size_t kExactBytes = 129u;
            std::vector<uint32_t> coords(kS);
            for (uint32_t i = 0u; i < kS; ++i) coords[i] = 1000u + i * 31u;
            Workspace tws(sparse_payload_tree_workspace_bytes(Tier::Tier16, kS) +
                          sparse_eval_scales_workspace_bytes(Tier::Tier16, kT, kS));
            SparsePayloadTree<uint16_t> tree{};
            SparseEvalScales<uint16_t> scales{};
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), kS, tree, tws));
            REQUIRE(build_sparse_eval_scales_gf16(tree, kT, scales, tws));
            SplitMix64 rng(0x129129ull);
            std::vector<uint8_t> in0(kT * kExactBytes), in1(kT * kExactBytes);
            for (uint8_t& v : in0) v = rng.next_u8();
            for (uint8_t& v : in1) v = rng.next_u8();
            std::vector<uint8_t> out0(kS * kExactBytes, 0u), out1(kS * kExactBytes, 0u);
            std::vector<uint8_t> ref0(kS * kExactBytes, 0u), ref1(kS * kExactBytes, 0u);
            std::vector<uint8_t*> op0(kS), op1(kS), rp0(kS), rp1(kS);
            for (uint32_t i = 0u; i < kS; ++i) {
                op0[i] = out0.data() + i * kExactBytes;
                op1[i] = out1.data() + i * kExactBytes;
                rp0[i] = ref0.data() + i * kExactBytes;
                rp1[i] = ref1.data() + i * kExactBytes;
            }
            const auto in_s = kernels::make_const_slab2(in0.data(), in1.data(), kExactBytes);
            const auto out_r = kernels::make_plane_rows2(op0.data(), op1.data());
            const auto ref_r = kernels::make_plane_rows2(rp0.data(), rp1.data());
            Workspace sws(sparse_payload_eval_scratch_bytes(Tier::Tier16, kT, kS, kExactBytes));
            REQUIRE(eval_sparse_payload_slab_gf16(tree, scales, in_s, false, out_r, 0u, kExactBytes, sws, &kernels::get_kernels()));
            sws.reset();
            REQUIRE(eval_sparse_payload_slab_gf16(tree, scales, in_s, false, ref_r, 0u, kExactBytes, sws, nullptr));
            REQUIRE(out0 == ref0 && out1 == ref1);
            // Independent single-point oracle at the padded-XOR tail byte (128) and byte 0.
            {
                std::vector<uint16_t> pcol(kT);
                for (size_t b : {size_t{0u}, size_t{127u}, size_t{128u}}) {
                    for (uint32_t z = 0u; z < kT; ++z) {
                        pcol[z] = static_cast<uint16_t>(in0[z * kExactBytes + b] |
                                                        (static_cast<uint16_t>(in1[z * kExactBytes + b]) << 8u));
                    }
                    for (uint32_t i = 0u; i < kS; ++i) {
                        const uint16_t got = static_cast<uint16_t>(out0[i * kExactBytes + b] |
                                                                   (static_cast<uint16_t>(out1[i * kExactBytes + b]) << 8u));
                        REQUIRE(got == eval_novel_single_gf16(pcol.data(), kT, tree.scalar_tree.roots[i]));
                    }
                }
            }
        }

        // (ii) L2-tile-crossing case (T=1024, k_s=600, nbytes=1024 -> 600 KiB > 256 KiB L2 subset-XOR tile!)
        {
            constexpr uint32_t kT = 2048u, kS = 600u;  // un-elided 1024-row child transforms > 512 KiB tile
            constexpr size_t kW = 1024u;
            std::vector<uint32_t> coords(kS);
            for (uint32_t i = 0u; i < kS; ++i) coords[i] = 2048u + i * 17u;
            Workspace tws(sparse_payload_tree_workspace_bytes(Tier::Tier16, kS) +
                          sparse_eval_scales_workspace_bytes(Tier::Tier16, kT, kS));
            SparsePayloadTree<uint16_t> tree{};
            SparseEvalScales<uint16_t> scales{};
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), kS, tree, tws));
            REQUIRE(build_sparse_eval_scales_gf16(tree, kT, scales, tws));
            SplitMix64 rng(0x12711Eull);
            std::vector<uint8_t> in0(kT * kW), in1(kT * kW);
            for (uint8_t& v : in0) v = rng.next_u8();
            for (uint8_t& v : in1) v = rng.next_u8();
            std::vector<uint8_t> out0(kS * kW, 0u), out1(kS * kW, 0u);
            std::vector<uint8_t*> op0(kS), op1(kS);
            for (uint32_t i = 0u; i < kS; ++i) {
                op0[i] = out0.data() + i * kW;
                op1[i] = out1.data() + i * kW;
            }
            const auto in_s = kernels::make_const_slab2(in0.data(), in1.data(), kW);
            const auto out_r = kernels::make_plane_rows2(op0.data(), op1.data());
            Workspace sws(sparse_payload_eval_scratch_bytes(Tier::Tier16, kT, kS, kW));
            REQUIRE(eval_sparse_payload_slab_gf16(tree, scales, in_s, false, out_r, 0u, kW, sws, &kernels::get_kernels()));
            // Verify sampled byte columns across [0, kW) against exact scalar single-point oracle!
            std::vector<uint16_t> pcol(kT);
            for (size_t b : {size_t{0u}, size_t{63u}, size_t{511u}, size_t{1023u}}) {
                for (uint32_t z = 0u; z < kT; ++z) {
                    pcol[z] = static_cast<uint16_t>(in0[z * kW + b] | (static_cast<uint16_t>(in1[z * kW + b]) << 8u));
                }
                for (uint32_t i : {0u, 7u, 299u, 599u}) {
                    const uint16_t got = static_cast<uint16_t>(out0[i * kW + b] | (static_cast<uint16_t>(out1[i * kW + b]) << 8u));
                    REQUIRE(got == eval_novel_single_gf16(pcol.data(), kT, tree.scalar_tree.roots[i]));
                }
            }
        }

        // (iii) Odd-cut 4-thread parallel slab evaluation ({0, 13, 142, 271, 400}) + scalar oracle + immutability check!
        constexpr uint32_t kT = 128u;
        constexpr uint32_t kS = 97u;  // root-elided (S_0 == 128 == kT)!
        constexpr size_t kStride = 400u;
        const size_t cuts[5] = {0u, 13u, 142u, 271u, 400u};
        std::vector<uint32_t> coords(kS);
        for (uint32_t i = 0u; i < kS; ++i) {
            coords[i] = (i == 0u) ? 0xFFFFFFFFu : (100000u + i * 7919u);
        }

        Workspace tree_ws(sparse_payload_tree_workspace_bytes(Tier::Tier32, kS) +
                          sparse_eval_scales_workspace_bytes(Tier::Tier32, kT, kS));
        // Initialize the whole arena so alignment padding between resident arrays is defined.
        std::memset(tree_ws.data(), 0, tree_ws.capacity());
        SparsePayloadTree<uint32_t> tree{};
        SparseEvalScales<uint32_t> scales{};
        REQUIRE(build_sparse_payload_tree_gf32(coords.data(), kS, tree, tree_ws));
        REQUIRE(build_sparse_eval_scales_gf32(tree, kT, scales, tree_ws));

        // Snapshot entire read-only tree+scales workspace before parallel execution to prove immutability!
        const size_t resident_bytes = tree_ws.used();
        std::vector<uint8_t> resident_snapshot(tree_ws.data(), tree_ws.data() + resident_bytes);

        SplitMix64 rng(0xCAFEBABEull);
        std::vector<uint8_t> in_buf(size_t{4u} * kT * kStride);
        for (uint8_t& v : in_buf) v = rng.next_u8();
        const auto in_slab = kernels::make_const_slab4(
            in_buf.data(),
            in_buf.data() + static_cast<size_t>(kT) * kStride,
            in_buf.data() + static_cast<size_t>(2u * kT) * kStride,
            in_buf.data() + static_cast<size_t>(3u * kT) * kStride,
            kStride);

        std::vector<uint8_t> ref_out(size_t{4u} * kS * kStride, 0u);
        std::vector<uint8_t> par_out(size_t{4u} * kS * kStride, 0u);
        std::vector<uint8_t*> ref_p[4], par_p[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            ref_p[q].resize(kS);
            par_p[q].resize(kS);
            for (uint32_t i = 0u; i < kS; ++i) {
                ref_p[q][i] = ref_out.data() + (static_cast<size_t>(q) * kS + i) * kStride;
                par_p[q][i] = par_out.data() + (static_cast<size_t>(q) * kS + i) * kStride;
            }
        }
        const auto ref_rows = kernels::make_plane_rows4(ref_p[0].data(), ref_p[1].data(), ref_p[2].data(), ref_p[3].data());
        const auto par_rows = kernels::make_plane_rows4(par_p[0].data(), par_p[1].data(), par_p[2].data(), par_p[3].data());

        // Reference via scalar fallback (`kt == nullptr`)!
        Workspace ref_scr(sparse_payload_eval_scratch_bytes(Tier::Tier32, kT, kS, kStride));
        REQUIRE(eval_sparse_payload_slab_gf32(tree, scales, in_slab, false, ref_rows, 0u, kStride, ref_scr, nullptr));

        constexpr uint32_t kThreads = 4u;
        std::vector<Workspace> worker_scr;
        worker_scr.reserve(kThreads);
        for (uint32_t w = 0u; w < kThreads; ++w) {
            worker_scr.emplace_back(sparse_payload_eval_scratch_bytes(Tier::Tier32, kT, kS, 129u));
        }
        ThreadPool pool(kThreads);
        pool.parallel_for(size_t{kThreads}, [&](uint32_t wid, size_t b, size_t e) noexcept {
            for (size_t s = b; s < e; ++s) {
                worker_scr[wid].reset();
                const bool ok = eval_sparse_payload_slab_gf32(
                    tree, scales, in_slab, false, par_rows,
                    cuts[s], cuts[s + 1u], worker_scr[wid], &kernels::get_kernels());
                REQUIRE(ok);
            }
        });
        REQUIRE(par_out == ref_out);
        REQUIRE(std::memcmp(tree_ws.data(), resident_snapshot.data(), resident_bytes) == 0);
        // Independent single-point oracle on both sides of every worker cut.
        {
            std::vector<uint32_t> pcol(kT);
            for (size_t b : {size_t{0u}, size_t{12u}, size_t{13u}, size_t{141u}, size_t{142u},
                             size_t{270u}, size_t{271u}, size_t{399u}}) {
                for (uint32_t z = 0u; z < kT; ++z) {
                    uint32_t v = 0u;
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        v |= static_cast<uint32_t>(in_buf[(static_cast<size_t>(q) * kT + z) * kStride + b]) << (8u * q);
                    }
                    pcol[z] = v;
                }
                for (uint32_t i : {0u, 1u, 48u, kS - 1u}) {
                    uint32_t got = 0u;
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        got |= static_cast<uint32_t>(par_p[q][i][b]) << (8u * q);
                    }
                    REQUIRE(got == eval_novel_single_gf32(pcol.data(), kT, tree.scalar_tree.roots[i]));
                }
            }
        }
    }

    std::printf("[PASS] Transposed sparse eval hardening (in-V/OOM/overflow rejection) & 4T parallel slab eval\n");
}

}  // namespace

// ============================================================================
// Test 8: Fastpath 1A-MW (<= 4 dyadic windows + direct points; intra-epoch multi-block and
// 32768 / 65536 / epoch / 0xFFFF0000 straddles) — exact parity against the general
// SubproductTree fallback for GF(2^16) and GF(2^32).
// ============================================================================
template <typename T>
struct RefLocators {
    std::vector<T> L_sys, R_sys, L_rep, R_deriv_rep;
};

template <typename T>
struct MwTreeOps;
template <>
struct MwTreeOps<uint16_t> {
    static bool build(const uint32_t* c, uint32_t n, serval::poly::SubproductTree<uint16_t>& t, serval::Workspace& ws) {
        return serval::poly::build_subproduct_tree_coords_gf16(c, n, t, ws);
    }
    static bool deriv(const serval::poly::SubproductTree<uint16_t>& t, uint16_t* o, serval::Workspace& ws) {
        return serval::poly::eval_derivative_at_roots_gf16(t, o, ws);
    }
    static void fold(const uint16_t* p, size_t len, uint32_t q, uint16_t* o) {
        serval::poly::fold_poly_to_coset_gf16(p, len, q, uint16_t{0u}, o);
    }
    static void fft(uint16_t* b, uint32_t n) { serval::poly::lch_fft_scalar_gf16(b, n, uint16_t{0u}); }
    static bool mp(const uint16_t* p, size_t len, const serval::poly::SubproductTree<uint16_t>& t, uint16_t* o,
                   serval::Workspace& ws) {
        return serval::poly::eval_multipoint_with_tree_gf16(p, len, t, o, ws);
    }
    static bool locators(uint32_t T, const uint32_t* L, const uint32_t* R, uint32_t e0,
                         serval::poly::SwapRatioLocators<uint16_t>& loc, serval::Workspace& ws,
                         serval::poly::SubproductTree<uint16_t>* rt) {
        return serval::poly::compute_swap_ratio_locators_gf16(T, L, R, e0, loc, ws, rt);
    }
};
template <>
struct MwTreeOps<uint32_t> {
    static bool build(const uint32_t* c, uint32_t n, serval::poly::SubproductTree<uint32_t>& t, serval::Workspace& ws) {
        return serval::poly::build_subproduct_tree_coords_gf32(c, n, t, ws);
    }
    static bool deriv(const serval::poly::SubproductTree<uint32_t>& t, uint32_t* o, serval::Workspace& ws) {
        return serval::poly::eval_derivative_at_roots_gf32(t, o, ws);
    }
    static void fold(const uint32_t* p, size_t len, uint32_t q, uint32_t* o) {
        serval::poly::fold_poly_to_coset_gf32(p, len, q, 0u, o);
    }
    static void fft(uint32_t* b, uint32_t n) { serval::poly::lch_fft_scalar_gf32(b, n, 0u); }
    static bool mp(const uint32_t* p, size_t len, const serval::poly::SubproductTree<uint32_t>& t, uint32_t* o,
                   serval::Workspace& ws) {
        return serval::poly::eval_multipoint_with_tree_gf32(p, len, t, o, ws);
    }
    static bool locators(uint32_t T, const uint32_t* L, const uint32_t* R, uint32_t e0,
                         serval::poly::SwapRatioLocators<uint32_t>& loc, serval::Workspace& ws,
                         serval::poly::SubproductTree<uint32_t>* rt) {
        return serval::poly::compute_swap_ratio_locators_gf32(T, L, R, e0, loc, ws, rt);
    }
};

// Reference: exactly the general fallback's algebra (subproduct trees, fold + FFT, tree
// derivatives, tree multipoint evaluation), computed independently of every fastpath.
template <typename T>
RefLocators<T> ref_locators_tree(uint32_t Td, const std::vector<uint32_t>& L, const std::vector<uint32_t>& R) {
    using namespace serval;
    using namespace serval::poly;
    const uint32_t e0 = static_cast<uint32_t>(L.size());
    const uint32_t t = floor_log2(Td);
    RefLocators<T> ref;
    ref.L_sys.assign(Td, T{0});
    ref.R_sys.assign(Td, T{0});
    ref.L_rep.assign(e0, T{0});
    ref.R_deriv_rep.assign(e0, T{0});
    Workspace ws;
    REQUIRE(ws.reserve(8u * subproduct_tree_workspace_bytes(TestField<T>::kTier, e0) +
                       size_t{16u} * Td + (size_t{1u} << 20u)));
    SubproductTree<T> r_tree{}, l_tree{};
    REQUIRE(MwTreeOps<T>::build(R.data(), e0, r_tree, ws));
    REQUIRE(MwTreeOps<T>::build(L.data(), e0, l_tree, ws));
    REQUIRE(MwTreeOps<T>::deriv(r_tree, ref.R_deriv_rep.data(), ws));
    MwTreeOps<T>::fold(r_tree.root_poly(), r_tree.root_poly_len(), t, ref.R_sys.data());
    MwTreeOps<T>::fft(ref.R_sys.data(), Td);
    MwTreeOps<T>::fold(l_tree.root_poly(), l_tree.root_poly_len(), t, ref.L_sys.data());
    MwTreeOps<T>::fft(ref.L_sys.data(), Td);
    std::vector<T> dl(e0);
    REQUIRE(MwTreeOps<T>::deriv(l_tree, dl.data(), ws));
    for (uint32_t i = 0u; i < e0; ++i) ref.L_sys[L[i]] = dl[i];
    REQUIRE(MwTreeOps<T>::mp(l_tree.root_poly(), l_tree.root_poly_len(), r_tree, ref.L_rep.data(), ws));
    return ref;
}

enum class MwExpect : uint8_t { Fast, Tree, Any };

template <typename T>
void verify_mw_case(const char* label, uint32_t Td, const std::vector<uint32_t>& L,
                    const std::vector<uint32_t>& R, MwExpect expect) {
    using namespace serval;
    using namespace serval::poly;
    const uint32_t e0 = static_cast<uint32_t>(L.size());
    REQUIRE(R.size() == e0);
    const RefLocators<T> ref = ref_locators_tree<T>(Td, L, R);
    const size_t eb = sizeof(T);
    auto same = [&](const SwapRatioLocators<T>& loc) {
        REQUIRE(std::memcmp(loc.L_sys, ref.L_sys.data(), eb * Td) == 0);
        REQUIRE(std::memcmp(loc.R_sys, ref.R_sys.data(), eb * Td) == 0);
        REQUIRE(std::memcmp(loc.L_rep, ref.L_rep.data(), eb * e0) == 0);
        REQUIRE(std::memcmp(loc.R_deriv_rep, ref.R_deriv_rep.data(), eb * e0) == 0);
    };
    // (a) Exact-budget workspace, no tree export (fastpath or graceful fallback, 0 heap allocs).
    {
        Workspace ws;
        REQUIRE(ws.reserve(swap_ratio_locators_workspace_bytes(TestField<T>::kTier, Td, e0)));
        const uint64_t allocs = ws.heap_allocations();
        SwapRatioLocators<T> loc{};
        REQUIRE(MwTreeOps<T>::locators(Td, L.data(), R.data(), e0, loc, ws, nullptr));
        REQUIRE(ws.heap_allocations() == allocs);
        same(loc);
    }
    // (b) Generous workspace + tree export: fastpaths leave out_r_tree invalid (path probe).
    {
        Workspace ws;
        REQUIRE(ws.reserve(swap_ratio_locators_workspace_bytes(TestField<T>::kTier, Td, e0) +
                           (size_t{4u} << 20u)));
        SwapRatioLocators<T> loc{};
        SubproductTree<T> r_tree{};
        REQUIRE(MwTreeOps<T>::locators(Td, L.data(), R.data(), e0, loc, ws, &r_tree));
        if (expect == MwExpect::Fast) REQUIRE(!r_tree.valid());
        if (expect == MwExpect::Tree) REQUIRE(r_tree.valid());
        same(loc);
    }
    // (c) Independent direct-product oracle on sampled entries (guards the reference itself).
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t m = (s < 2u) ? L[(s * 7919u) % e0] : ((s * 19391u + 5u) & (Td - 1u));
        const T xm = TestField<T>::omega(m);
        T ref_l = T{1}, ref_r = T{1};
        for (uint32_t i = 0u; i < e0; ++i) {
            const T d = static_cast<T>(xm ^ TestField<T>::omega(L[i]));
            if (d != 0u) ref_l = TestField<T>::mul(ref_l, d);
            ref_r = TestField<T>::mul(ref_r, static_cast<T>(xm ^ TestField<T>::omega(R[i])));
        }
        REQUIRE(ref.L_sys[m] == ref_l);
        REQUIRE(ref.R_sys[m] == ref_r);
        const uint32_t j = (s * 104729u) % e0;
        const T xj = TestField<T>::omega(R[j]);
        T ref_lr = T{1}, ref_rd = T{1};
        for (uint32_t i = 0u; i < e0; ++i) {
            ref_lr = TestField<T>::mul(ref_lr, static_cast<T>(xj ^ TestField<T>::omega(L[i])));
            if (i != j) ref_rd = TestField<T>::mul(ref_rd, static_cast<T>(xj ^ TestField<T>::omega(R[i])));
        }
        REQUIRE(ref.L_rep[j] == ref_lr);
        REQUIRE(ref.R_deriv_rep[j] == ref_rd);
    }
    std::printf("  [1A-MW] GF(2^%u) %-44s T=%-6u e0=%-5u %s\n", unsigned(8u * sizeof(T)), label, Td, e0,
                expect == MwExpect::Fast ? "fastpath" : (expect == MwExpect::Tree ? "tree" : "any"));
}

void test_mw_locators() {
    using namespace serval;
    using namespace serval::poly;
    SplitMix64 rng(0x1A3E9C0FFEE0001ull);

    // Keep `n` of the consecutive coords [start, start + span), shuffled (late-join window).
    auto window = [&](uint32_t start, uint32_t span, uint32_t n) {
        std::vector<uint32_t> all(span);
        for (uint32_t i = 0u; i < span; ++i) all[i] = start + i;
        for (uint32_t i = span; i > 1u; --i) std::swap(all[i - 1u], all[rng.next_u32() % i]);
        all.resize(n);
        return all;
    };
    auto lost_prefix = [](uint32_t n) {
        std::vector<uint32_t> v(n);
        for (uint32_t i = 0u; i < n; ++i) v[i] = i;
        return v;
    };
    auto lost_random = [&](uint32_t Td, uint32_t n) {
        std::vector<uint32_t> all(Td);
        for (uint32_t i = 0u; i < Td; ++i) all[i] = i;
        for (uint32_t i = Td; i > 1u; --i) std::swap(all[i - 1u], all[rng.next_u32() % i]);
        all.resize(n);
        return all;
    };
    // Replace the last `k` repairs with far-away strays (distinct epochs), then shuffle.
    auto with_strays = [&](std::vector<uint32_t> R, uint32_t k, uint32_t base_epoch) {
        for (uint32_t i = 0u; i < k; ++i) {
            R[R.size() - 1u - i] = ((base_epoch + 7u * i + 1u) << 16u) | (rng.next_u32() & 0xFFFFu);
        }
        for (size_t i = R.size(); i > 1u; --i) std::swap(R[i - 1u], R[rng.next_u32() % i]);
        return R;
    };
    constexpr uint32_t k4B = 0xEE6B0000u;  // epoch-aligned base near id = 4e9

    // ---- Single-window intra-epoch (former 1A-W coverage) ----
    verify_mw_case<uint32_t>("1-block (id=1M, aligned, 1A)", 1024u, lost_prefix(1024u),
                             window(1000448u, 1024u, 1024u), MwExpect::Fast);
    verify_mw_case<uint32_t>("2-block (id=1M, unaligned, 1A)", 1024u, lost_prefix(1024u),
                             window(1000448u + 333u, 1024u, 1024u), MwExpect::Fast);
    verify_mw_case<uint32_t>("3-block LateJoin 50% (id=1M), e0==T", 1024u, lost_prefix(1024u),
                             window(1000448u + 333u, 2048u, 1024u), MwExpect::Fast);
    verify_mw_case<uint32_t>("3-block Mixed (id=1M), e0<T", 1024u, lost_random(1024u, 700u),
                             window(1000448u + 901u, 2048u, 700u), MwExpect::Fast);
    verify_mw_case<uint32_t>("K=1000 LateJoin 50% (id=1M)", 1024u, lost_prefix(1000u),
                             window(1000448u + 77u, 2000u, 1000u), MwExpect::Fast);
    verify_mw_case<uint32_t>("8-block (T=256, W=2048)", 256u, lost_random(256u, 200u),
                             window(1001472u, 2048u, 200u), MwExpect::Fast);
    verify_mw_case<uint32_t>("64-block (T=64, W=4096)", 64u, lost_prefix(64u),
                             window(1003520u + 5u, 4091u, 64u), MwExpect::Fast);
    verify_mw_case<uint32_t>("3-block top epoch (0xFFFF0000+)", 1024u, lost_prefix(1024u),
                             window(0xFFFF0000u + 555u, 2048u, 1024u), MwExpect::Fast);
    verify_mw_case<uint32_t>("3-block ending at 0xFFFFFFFF", 1024u, lost_random(1024u, 900u),
                             window(0xFFFFFFFFu - 2299u, 2300u, 900u), MwExpect::Fast);
    verify_mw_case<uint32_t>("W-block 0 (T=256, repairs in [256, 2048))", 256u, lost_random(256u, 128u),
                             window(256u, 1792u, 128u), MwExpect::Fast);
    verify_mw_case<uint32_t>("T=8192 3-block (id=1M)", 8192u, lost_prefix(8192u),
                             window(1015808u + 3000u, 16384u, 8192u), MwExpect::Any);
    verify_mw_case<uint32_t>("T=8192 3-block (id=4B)", 8192u, lost_random(8192u, 5000u),
                             window(k4B + 9000u, 16384u, 5000u), MwExpect::Any);

    // ---- Straddles (split windows / multi-epoch buckets) ----
    // T1 -> T2 (255 -> 256) in both Tier 2 and Tier 3 decoders.
    verify_mw_case<uint16_t>("T1->T2 255->256 LJ50 (K=128)", 128u, lost_prefix(128u),
                             window(160u, 256u, 128u), MwExpect::Fast);
    verify_mw_case<uint32_t>("T1->T2 255->256 LJ50 (K=128)", 128u, lost_prefix(128u),
                             window(160u, 256u, 128u), MwExpect::Fast);
    // T2 mid-epoch 32768 straddle and plain 3-block (Tier 2 and Tier 3).
    verify_mw_case<uint16_t>("T2 32K straddle LJ50 (K=256)", 256u, lost_prefix(256u),
                             window(32768u - 300u, 512u, 256u), MwExpect::Fast);
    verify_mw_case<uint32_t>("T2 32K straddle LJ50 (K=256)", 256u, lost_prefix(256u),
                             window(32768u - 300u, 512u, 256u), MwExpect::Fast);
    verify_mw_case<uint16_t>("T2 3-blk unaligned LJ50 (K=1024)", 1024u, lost_prefix(1024u),
                             window(5000u, 2048u, 1024u), MwExpect::Fast);
    verify_mw_case<uint16_t>("T2 32K straddle K=1000", 1024u, lost_prefix(1000u),
                             window(32768u - 1100u, 2000u, 1000u), MwExpect::Fast);
    // T2 -> T3 (65536) straddle: two epoch buckets.
    verify_mw_case<uint32_t>("T2->T3 65536 straddle LJ50 (K=256)", 256u, lost_prefix(256u),
                             window(65536u - 300u, 512u, 256u), MwExpect::Fast);
    verify_mw_case<uint32_t>("T2->T3 65536 straddle LJ50 (K=1000)", 1024u, lost_prefix(1000u),
                             window(65536u - 1200u, 2000u, 1000u), MwExpect::Fast);
    // Mid-epoch 32768 at id ~ 4B; 2-epoch 0xFFFF0000 boundary; 2^20 boundary.
    verify_mw_case<uint32_t>("Mid-Ep 32K @ 4B LJ50 (K=1000)", 1024u, lost_prefix(1000u),
                             window(k4B + 32768u - 900u, 2000u, 1000u), MwExpect::Fast);
    verify_mw_case<uint32_t>("Mid-Ep 32K @ 4B LJ50 (K=128)", 128u, lost_random(128u, 128u),
                             window(k4B + 32768u - 100u, 256u, 128u), MwExpect::Fast);
    verify_mw_case<uint32_t>("2-Ep 0xFFFF0000 LJ50 (K=1000)", 1024u, lost_prefix(1000u),
                             window(0xFFFF0000u - 1000u, 2000u, 1000u), MwExpect::Fast);
    verify_mw_case<uint32_t>("2-Ep 0xFFFF0000 Mixed (K=256, e0<T)", 256u, lost_random(256u, 180u),
                             window(0xFFFF0000u - 200u, 512u, 180u), MwExpect::Fast);
    verify_mw_case<uint32_t>("2^20 boundary LJ50 (K=4096)", 4096u, lost_prefix(4096u),
                             window(1048576u - 5000u, 8192u, 4096u), MwExpect::Fast);
    verify_mw_case<uint32_t>("16384 straddle W split (K=2048)", 2048u, lost_prefix(2048u),
                             window(0x000F8000u - 2000u, 4096u, 2048u), MwExpect::Fast);
    // Clip-1 / Clip-5 strays (far epochs) + Full-window boundary pieces.
    verify_mw_case<uint32_t>("Clip-1 stray + 3-blk (K=1000, id=1M)", 1024u, lost_prefix(1000u),
                             with_strays(window(1000448u + 77u, 2000u, 1000u), 1u, 500u), MwExpect::Fast);
    verify_mw_case<uint32_t>("Clip-5 strays + 2-Ep 0xFFFF0000", 1024u, lost_prefix(1024u),
                             with_strays(window(0xFFFF0000u - 1000u, 2048u, 1024u), 5u, 9000u),
                             MwExpect::Fast);
    verify_mw_case<uint16_t>("Clip-3 strays (Tier 2, 3 far blocks)", 1024u, lost_prefix(1024u),
                             [&] {
                                 std::vector<uint32_t> R = window(20000u, 2048u, 1024u);
                                 R[0] = 60001u; R[1] = 50003u; R[2] = 3333u;
                                 std::sort(R.begin(), R.end());
                                 R.erase(std::unique(R.begin(), R.end()), R.end());
                                 while (R.size() < 1024u) R.push_back(40000u + uint32_t(R.size()));
                                 return R;
                             }(),
                             MwExpect::Any);
    {
        // Full windows: an entire aligned 256-run plus a partial neighbour across 65536.
        std::vector<uint32_t> R;
        for (uint32_t i = 0u; i < 256u; ++i) R.push_back(65536u - 256u + i);   // Full W=256 (epoch 0)
        for (uint32_t i = 0u; i < 400u; ++i) R.push_back(65536u + 3u * i);     // partial (epoch 1)
        verify_mw_case<uint32_t>("Full W=256 + partial across 65536", 1024u, lost_random(1024u, 656u), R,
                                 MwExpect::Fast);
        std::vector<uint32_t> R2;
        for (uint32_t i = 0u; i < 1024u; ++i) R2.push_back(k4B + 4096u + i);   // Full W=1024
        for (uint32_t i = 0u; i < 1024u; ++i) R2.push_back(k4B + 8192u + 3u * i);
        verify_mw_case<uint32_t>("Full W=1024 + partial (T=2048, id=4B)", 2048u, lost_prefix(2048u), R2,
                                 MwExpect::Fast);
    }
    // T = 131072 (K = 65537): 1-epoch, 2-epoch and 3-epoch repair sets (MW, 1B or tree).
    verify_mw_case<uint32_t>("T=131072 1-ep (5000 in 8K, id=1M)", 131072u, lost_random(131072u, 5000u),
                             window(1048576u + 70000u, 8192u, 5000u), MwExpect::Fast);
    verify_mw_case<uint32_t>("T=131072 2-ep (6000 across 0x200000)", 131072u, lost_random(131072u, 6000u),
                             window(0x200000u - 5000u, 10000u, 6000u), MwExpect::Any);
    verify_mw_case<uint32_t>("T=131072 3-ep (6000 over 3 epochs)", 131072u, lost_random(131072u, 6000u),
                             window(0x300000u - 70000u, 140000u, 6000u), MwExpect::Any);

    // ---- Rejections: duplicate repairs in Transform / direct / Full-spoof windows; lost dups ----
    {
        auto expect_reject = [&](uint32_t Td, const std::vector<uint32_t>& L, const std::vector<uint32_t>& R) {
            Workspace ws(swap_ratio_locators_workspace_bytes(Tier::Tier32, Td, uint32_t(L.size())) +
                         (size_t{4u} << 20u));
            SwapRatioLocators<uint32_t> loc{};
            REQUIRE(!compute_swap_ratio_locators_gf32(Td, L.data(), R.data(), uint32_t(L.size()), loc, ws));
            REQUIRE(ws.used() == 0u);
            REQUIRE(loc.L_sys == nullptr);
        };
        std::vector<uint32_t> L = lost_prefix(1024u);
        std::vector<uint32_t> R = window(1000448u + 333u, 2048u, 1024u);
        R[700] = R[3];  // Transform-window duplicate
        expect_reject(1024u, L, R);
        R = with_strays(window(0xFFFF0000u - 1000u, 2048u, 1024u), 5u, 9000u);
        for (uint32_t& r : R) {
            if ((r >> 16u) > 9000u && (r >> 16u) < 0xFFFEu) { r = 0x23290000u | 77u; }  // stray epoch 9001
        }
        expect_reject(1024u, L, R);  // duplicate among direct points
        // Full-window count spoof: epoch bucket {B+0, B+1, B+1, B+3} has count == W == 4.
        R = window(1000448u + 333u, 2048u, 1020u);
        R.push_back(0x00500000u); R.push_back(0x00500001u); R.push_back(0x00500001u); R.push_back(0x00500003u);
        expect_reject(1024u, L, R);
        // Larger spoof: 64 points claiming a Full W=64 window with one duplicate.
        R = window(1000448u + 333u, 2048u, 960u);
        for (uint32_t i = 0u; i < 64u; ++i) R.push_back(0x00600000u + (i == 63u ? 5u : i));
        expect_reject(1024u, L, R);
        // Lost-index duplicate.
        R = window(1000448u + 333u, 2048u, 1024u);
        L[1000] = L[10];
        expect_reject(1024u, L, R);
    }

    // ---- Tight workspace: the smallest arena that succeeds must be served by the tree path
    //      (1A-MW pre-checks its scratch and declines gracefully), still bit-exact. ----
    {
        const uint32_t Td = 1024u, e0 = 1024u;
        std::vector<uint32_t> L = lost_prefix(e0);
        std::vector<uint32_t> R(e0);
        for (uint32_t i = 0u; i < e0; ++i) R[i] = (77u << 16u) + i * 64u + (i & 7u);  // density 1/64, W=65536
        const RefLocators<uint32_t> ref = ref_locators_tree<uint32_t>(Td, L, R);
        auto run = [&](size_t cap, bool& tree_valid) {
            Workspace ws(cap);
            SwapRatioLocators<uint32_t> loc{};
            SubproductTree<uint32_t> rt{};
            const bool ok = compute_swap_ratio_locators_gf32(Td, L.data(), R.data(), e0, loc, ws, &rt);
            tree_valid = rt.valid();
            if (ok) {
                REQUIRE(std::memcmp(loc.L_sys, ref.L_sys.data(), 4u * Td) == 0);
                REQUIRE(std::memcmp(loc.R_sys, ref.R_sys.data(), 4u * Td) == 0);
                REQUIRE(std::memcmp(loc.R_deriv_rep, ref.R_deriv_rep.data(), 4u * e0) == 0);
                REQUIRE(std::memcmp(loc.L_rep, ref.L_rep.data(), 4u * e0) == 0);
            } else {
                REQUIRE(ws.used() == 0u);
            }
            return ok;
        };
        bool tv = false;
        size_t lo = 0u, hi = size_t{8u} << 20u;
        REQUIRE(run(hi, tv));
        REQUIRE(!tv);  // generous arena -> 1A-MW fastpath
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1u);
            if (run(mid, tv)) hi = mid; else lo = mid + 1u;
        }
        REQUIRE(run(hi, tv));
        REQUIRE(tv);  // minimal arena -> graceful DeclineFallback -> tree path
        std::printf("  [1A-MW] tight-arena fallback: minimal successful arena = %zu bytes (tree path)\n", hi);
        verify_mw_case<uint32_t>("64K-wide window (fast when scratch allows)", Td, L, R, MwExpect::Any);
    }

    // ---- Randomized straddle sweep (both tiers): random T, boundary, offsets, fill, strays ----
    for (uint32_t it = 0u; it < 40u; ++it) {
        const uint32_t t = 6u + (rng.next_u32() % 7u);  // T = 64 .. 4096
        const uint32_t Td = 1u << t;
        const uint32_t span = Td * (2u + (rng.next_u32() % 5u));
        const uint32_t e0 = std::max<uint32_t>(64u, Td / 2u + (rng.next_u32() % (Td / 2u + 1u)));
        const bool tier16 = (it % 4u) == 0u;
        uint32_t boundary = 0u;
        switch (rng.next_u32() % 4u) {
            case 0: boundary = 32768u; break;
            case 1: boundary = tier16 ? 16384u : 65536u * (1u + (rng.next_u32() % 60000u)); break;
            case 2: boundary = tier16 ? 49152u : 0xFFFF0000u; break;
            default: boundary = tier16 ? 40000u : (k4B + 32768u); break;
        }
        const uint32_t before = 1u + (rng.next_u32() % (span - 1u));
        uint32_t start = boundary - before;
        if (start < Td) start = Td;
        if (tier16 && start + span > 65536u) start = 65536u - span;
        std::vector<uint32_t> R = window(start, span, e0);
        if (!tier16 && (rng.next_u32() & 1u)) R = with_strays(R, 1u + (rng.next_u32() % 6u), 100u + it * 50u);
        const std::vector<uint32_t> L = (rng.next_u32() & 1u) ? lost_prefix(e0) : lost_random(Td, e0);
        if (tier16) {
            verify_mw_case<uint16_t>("random straddle sweep", Td, L, R, MwExpect::Any);
        } else {
            verify_mw_case<uint32_t>("random straddle sweep", Td, L, R, MwExpect::Any);
        }
    }

    std::printf("[PASS] Fastpath 1A-MW multi-window straddling locators == SubproductTree fallback "
                "(bit-exact, GF(2^16) + GF(2^32))\n");
}

// ============================================================================
// Wave B-1: 7-Host-ISA Bit-Exact Parity, Singularity Rollback & Tight-Arena
// Fallback for Track T1 1D Kernels Wired into poly_trees.cpp & locators.cpp
// ============================================================================
void test_wave_b1_t1_isa_parity() {
    using namespace serval;
    using namespace serval::poly;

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
    std::vector<IsaLevel> active_isas;
    for (IsaLevel isa : all_isas) {
        if (isa_supported(isa)) {
            active_isas.push_back(isa);
        }
    }
    REQUIRE(!active_isas.empty() && active_isas[0] == IsaLevel::Scalar);

    SplitMix64 rng(0xB1012026B1012026ull);

    // 1. 1D GF(2^16) LCH-FFT / IFFT across all q = 0..16, multiple shifts, and invalid no-ops.
    {
        std::vector<uint16_t> orig(65536u);
        for (uint16_t& v : orig) v = rng.next_u16();
        const uint16_t shifts[] = {0x0000u, 0x0001u, 0x00FFu, 0x0100u, 0x1234u, 0xFFFFu};

        for (uint32_t q = 0u; q <= 16u; ++q) {
            const uint32_t sz = uint32_t{1u} << q;
            for (uint16_t sh : shifts) {
                if (q >= 14u && sh != 0x0000u && sh != 0x1234u && sh != 0xFFFFu) {
                    continue;  // keep runtime fast while covering sh=0, mid, max at 16K..64K
                }
                std::vector<uint16_t> ref_fft(orig.begin(), orig.begin() + sz);
                {
                    ScopedIsaOverride guard(IsaLevel::Scalar);
                    REQUIRE(guard.applied());
                    REQUIRE(get_kernels().isa == IsaLevel::Scalar);
                    lch_fft_scalar_gf16(ref_fft.data(), sz, sh);
                    std::vector<uint16_t> rt = ref_fft;
                    lch_ifft_scalar_gf16(rt.data(), sz, sh);
                    REQUIRE(std::memcmp(rt.data(), orig.data(), sz * sizeof(uint16_t)) == 0);
                }
                for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                    const IsaLevel isa = active_isas[idx];
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    REQUIRE(get_kernels().isa == isa);

                    std::vector<uint16_t> got(orig.begin(), orig.begin() + sz);
                    lch_fft_scalar_gf16(got.data(), sz, sh);
                    REQUIRE(got == ref_fft);
                    lch_ifft_scalar_gf16(got.data(), sz, sh);
                    REQUIRE(std::memcmp(got.data(), orig.data(), sz * sizeof(uint16_t)) == 0);
                }
            }
        }

        // Invalid sizes / null pointer must be exact no-ops under every supported ISA.
        for (IsaLevel isa : active_isas) {
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            REQUIRE(get_kernels().isa == isa);
            std::array<uint16_t, 8> canary{0x1111u, 0x2222u, 0x3333u, 0x4444u,
                                           0x5555u, 0x6666u, 0x7777u, 0x8888u};
            const auto expected = canary;
            lch_fft_scalar_gf16(nullptr, 32u, 0x1234u);
            lch_ifft_scalar_gf16(nullptr, 32u, 0x1234u);
            for (uint32_t bad_sz : {0u, 1u, 3u, 6u, 17u, 131072u}) {
                lch_fft_scalar_gf16(canary.data(), bad_sz, 0x5678u);
                REQUIRE(canary == expected);
                lch_ifft_scalar_gf16(canary.data(), bad_sz, 0x5678u);
                REQUIRE(canary == expected);
            }
        }
    }

    // 2. GF(2^16) & GF(2^32) SubproductTree, multipoint eval (with tree + 1-shot), deriv,
    //    and tight-arena fallback at n = 512, 1024 (crossing the GFNI 1-FFT threshold).
    {
        Workspace ws(32u * 1024u * 1024u);
        const uint64_t init_allocs = ws.heap_allocations();

        const uint32_t gf16_ns[] = {16u, 32u, 256u, 512u, 600u, 1024u, 2048u, 4321u};
        for (uint32_t n : gf16_ns) {
            std::vector<uint16_t> roots(n), poly(n);
            for (uint32_t i = 0u; i < n; ++i) {
                roots[i] = omega16(static_cast<uint16_t>((i * 11u + 3u) & 0xFFFFu));
                poly[i] = rng.next_u16();
            }
            roots[0] = 0u;
            roots[1] = 0u;  // duplicate zero root exercise

            std::vector<uint16_t> ref_root_poly(n + 1u), ref_eval(n), ref_1shot(n), ref_deriv(n);
            {
                ScopedIsaOverride guard(IsaLevel::Scalar);
                REQUIRE(guard.applied());
                ws.reset();
                SubproductTree<uint16_t> tree{};
                REQUIRE(build_subproduct_tree_gf16(roots.data(), n, tree, ws));
                std::memcpy(ref_root_poly.data(), tree.root_poly(), (n + 1u) * sizeof(uint16_t));
                REQUIRE(eval_multipoint_with_tree_gf16(poly.data(), n, tree, ref_eval.data(), ws));
                REQUIRE(eval_derivative_at_roots_gf16(tree, ref_deriv.data(), ws));
                ws.reset();
                REQUIRE(eval_multipoint_gf16(poly.data(), n, roots.data(), n, ref_1shot.data(), ws));
                REQUIRE(ref_eval == ref_1shot);
            }
            for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                const IsaLevel isa = active_isas[idx];
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                REQUIRE(get_kernels().isa == isa);

                ws.reset();
                SubproductTree<uint16_t> tree{};
                REQUIRE(build_subproduct_tree_gf16(roots.data(), n, tree, ws));
                REQUIRE(std::memcmp(tree.root_poly(), ref_root_poly.data(), (n + 1u) * sizeof(uint16_t)) == 0);
                std::vector<uint16_t> got_eval(n), got_1shot(n), got_deriv(n);
                REQUIRE(eval_multipoint_with_tree_gf16(poly.data(), n, tree, got_eval.data(), ws));
                REQUIRE(got_eval == ref_eval);
                REQUIRE(eval_derivative_at_roots_gf16(tree, got_deriv.data(), ws));
                REQUIRE(got_deriv == ref_deriv);

                // Exact-budget one-shot workspace check (verifies reconciled estimator at n >= 512).
                const size_t exact_bytes = multipoint_eval_one_shot_workspace_bytes(Tier::Tier16, n, n);
                std::vector<uint8_t> exact_buf(exact_bytes + 64u, 0u);
                Workspace exact_ws = Workspace::from_external(exact_buf.data(), exact_buf.size());
                REQUIRE(eval_multipoint_gf16(poly.data(), n, roots.data(), n, got_1shot.data(), exact_ws));
                REQUIRE(got_1shot == ref_eval);

                // Tight-arena (< 131,072 B) fallback check on GFNI 1-FFT sizes (n = 512, 1024).
                if (n == 512u || n == 1024u) {
                    Workspace tight_eval_ws(65536u);  // < 131,072 B: forces tree fallback!
                    std::vector<uint16_t> got_tight(n);
                    REQUIRE(eval_multipoint_with_tree_gf16(poly.data(), n, tree, got_tight.data(), tight_eval_ws));
                    REQUIRE(got_tight == ref_eval);
                }
            }
        }

        // GF(2^32) SubproductTree + multipoint (adjoint batch_inv_gf32) + deriv across all ISAs.
        for (uint32_t n : {16u, 32u, 256u, 512u}) {
            std::vector<uint32_t> roots(n), poly(n);
            for (uint32_t i = 0u; i < n; ++i) {
                roots[i] = omega32(0x100000u + i * 7u + 1u);
                poly[i] = rng.next_u32();
            }
            std::vector<uint32_t> ref_eval(n), ref_deriv(n);
            {
                ScopedIsaOverride guard(IsaLevel::Scalar);
                ws.reset();
                SubproductTree<uint32_t> tree{};
                REQUIRE(build_subproduct_tree_gf32(roots.data(), n, tree, ws));
                REQUIRE(eval_multipoint_with_tree_gf32(poly.data(), n, tree, ref_eval.data(), ws));
                REQUIRE(eval_derivative_at_roots_gf32(tree, ref_deriv.data(), ws));
            }
            for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                const IsaLevel isa = active_isas[idx];
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                REQUIRE(get_kernels().isa == isa);
                ws.reset();
                SubproductTree<uint32_t> tree{};
                REQUIRE(build_subproduct_tree_gf32(roots.data(), n, tree, ws));
                std::vector<uint32_t> got_eval(n), got_deriv(n);
                REQUIRE(eval_multipoint_with_tree_gf32(poly.data(), n, tree, got_eval.data(), ws));
                REQUIRE(got_eval == ref_eval);
                REQUIRE(eval_derivative_at_roots_gf32(tree, got_deriv.data(), ws));
                REQUIRE(got_deriv == ref_deriv);
            }
        }
        REQUIRE(ws.heap_allocations() == init_allocs);
    }

    // 3. Mode 1 Swap-Ratio Locators (Tier 2 & Tier 3: 1-blk, 1A, 1A-MW, scattered) across all ISAs.
    {
        Workspace ws(32u * 1024u * 1024u);
        const uint64_t init_allocs = ws.heap_allocations();
        struct LocCase {
            bool gf32;
            uint32_t T;
            uint32_t e0;
            uint32_t rep_start;
            uint32_t rep_stride;
        };
        const LocCase cases[] = {
            {false, 1024u, 512u, 1024u, 1u},          // Tier 2 1-blk FWHT
            {false, 1024u, 600u, 1024u, 17u},         // Tier 2 scattered tree (1D GF16 FFT + 1-FFT)
            {true,  1024u, 512u, 65536u, 1u},         // Tier 3 1A (q16_buf / l16_sys 1D GF16 IFFT)
            {true,  1024u, 512u, 65536u + 500u, 3u},  // Tier 3 1A-MW 3-blk
            {true,  1024u, 300u, 131072u, 29u},       // Tier 3 scattered tree (batch_inv_gf32)
        };
        for (const auto& c : cases) {
            std::vector<uint32_t> lost(c.e0), rep(c.e0);
            for (uint32_t i = 0u; i < c.e0; ++i) {
                lost[i] = (i * c.T) / c.e0;
                rep[i] = c.rep_start + i * c.rep_stride;
            }
            if (!c.gf32) {
                std::vector<uint16_t> ref_ls(c.T), ref_rs(c.T), ref_lr(c.e0), ref_rd(c.e0);
                {
                    ScopedIsaOverride guard(IsaLevel::Scalar);
                    ws.reset();
                    SwapRatioLocators<uint16_t> out{};
                    REQUIRE(compute_swap_ratio_locators_gf16(c.T, lost.data(), rep.data(), c.e0, out, ws));
                    std::memcpy(ref_ls.data(), out.L_sys, c.T * sizeof(uint16_t));
                    std::memcpy(ref_rs.data(), out.R_sys, c.T * sizeof(uint16_t));
                    std::memcpy(ref_lr.data(), out.L_rep, c.e0 * sizeof(uint16_t));
                    std::memcpy(ref_rd.data(), out.R_deriv_rep, c.e0 * sizeof(uint16_t));
                }
                for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                    ScopedIsaOverride guard(active_isas[idx]);
                    REQUIRE(guard.applied());
                    ws.reset();
                    SwapRatioLocators<uint16_t> out{};
                    REQUIRE(compute_swap_ratio_locators_gf16(c.T, lost.data(), rep.data(), c.e0, out, ws));
                    REQUIRE(std::memcmp(out.L_sys, ref_ls.data(), c.T * sizeof(uint16_t)) == 0);
                    REQUIRE(std::memcmp(out.R_sys, ref_rs.data(), c.T * sizeof(uint16_t)) == 0);
                    REQUIRE(std::memcmp(out.L_rep, ref_lr.data(), c.e0 * sizeof(uint16_t)) == 0);
                    REQUIRE(std::memcmp(out.R_deriv_rep, ref_rd.data(), c.e0 * sizeof(uint16_t)) == 0);
                }
            } else {
                std::vector<uint32_t> ref_ls(c.T), ref_rs(c.T), ref_lr(c.e0), ref_rd(c.e0);
                {
                    ScopedIsaOverride guard(IsaLevel::Scalar);
                    ws.reset();
                    SwapRatioLocators<uint32_t> out{};
                    REQUIRE(compute_swap_ratio_locators_gf32(c.T, lost.data(), rep.data(), c.e0, out, ws));
                    std::memcpy(ref_ls.data(), out.L_sys, c.T * sizeof(uint32_t));
                    std::memcpy(ref_rs.data(), out.R_sys, c.T * sizeof(uint32_t));
                    std::memcpy(ref_lr.data(), out.L_rep, c.e0 * sizeof(uint32_t));
                    std::memcpy(ref_rd.data(), out.R_deriv_rep, c.e0 * sizeof(uint32_t));
                }
                for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                    ScopedIsaOverride guard(active_isas[idx]);
                    REQUIRE(guard.applied());
                    ws.reset();
                    SwapRatioLocators<uint32_t> out{};
                    REQUIRE(compute_swap_ratio_locators_gf32(c.T, lost.data(), rep.data(), c.e0, out, ws));
                    REQUIRE(std::memcmp(out.L_sys, ref_ls.data(), c.T * sizeof(uint32_t)) == 0);
                    REQUIRE(std::memcmp(out.R_sys, ref_rs.data(), c.T * sizeof(uint32_t)) == 0);
                    REQUIRE(std::memcmp(out.L_rep, ref_lr.data(), c.e0 * sizeof(uint32_t)) == 0);
                    REQUIRE(std::memcmp(out.R_deriv_rep, ref_rd.data(), c.e0 * sizeof(uint32_t)) == 0);
                }
            }
        }
        REQUIRE(ws.heap_allocations() == init_allocs);
    }

    // 4. Regime C SparsePayloadTree + SparseEvalScales (batch_inv_gf{16,32} + 1D GF16 FFT)
    //    parity across all ISAs + singularity rollback preservation.
    {
        Workspace ws(16u * 1024u * 1024u);
        const uint64_t init_allocs = ws.heap_allocations();
        constexpr uint32_t kT = 1024u;
        constexpr uint32_t kKs = 128u;
        std::vector<uint32_t> coords(kKs);
        for (uint32_t i = 0u; i < kKs; ++i) coords[i] = kT + 50u + i * 19u;

        // GF16 parity
        std::vector<uint16_t> ref_inv16(kT), ref_s16(kKs);
        {
            ScopedIsaOverride guard(IsaLevel::Scalar);
            ws.reset();
            SparsePayloadTree<uint16_t> tr{};
            SparseEvalScales<uint16_t> sc{};
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), kKs, tr, ws));
            REQUIRE(build_sparse_eval_scales_gf16(tr, kT, sc, ws));
            std::memcpy(ref_inv16.data(), sc.inv_A_eval, kT * sizeof(uint16_t));
            std::memcpy(ref_s16.data(), sc.s_at_x, kKs * sizeof(uint16_t));
        }
        // GF32 parity
        std::vector<uint32_t> ref_inv32(kT), ref_s32(kKs);
        {
            ScopedIsaOverride guard(IsaLevel::Scalar);
            ws.reset();
            SparsePayloadTree<uint32_t> tr{};
            SparseEvalScales<uint32_t> sc{};
            REQUIRE(build_sparse_payload_tree_gf32(coords.data(), kKs, tr, ws));
            REQUIRE(build_sparse_eval_scales_gf32(tr, kT, sc, ws));
            std::memcpy(ref_inv32.data(), sc.inv_A_eval, kT * sizeof(uint32_t));
            std::memcpy(ref_s32.data(), sc.s_at_x, kKs * sizeof(uint32_t));
        }
        // Singular coordinate inside V_t (coord = 7 < kT)
        std::vector<uint32_t> bad_coords = coords;
        bad_coords[kKs / 2u] = 7u;

        for (IsaLevel isa : active_isas) {
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            REQUIRE(get_kernels().isa == isa);

            ws.reset();
            SparsePayloadTree<uint16_t> tr16{};
            SparseEvalScales<uint16_t> sc16{};
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), kKs, tr16, ws));
            REQUIRE(build_sparse_eval_scales_gf16(tr16, kT, sc16, ws));
            REQUIRE(std::memcmp(sc16.inv_A_eval, ref_inv16.data(), kT * sizeof(uint16_t)) == 0);
            REQUIRE(std::memcmp(sc16.s_at_x, ref_s16.data(), kKs * sizeof(uint16_t)) == 0);

            ws.reset();
            SparsePayloadTree<uint32_t> tr32{};
            SparseEvalScales<uint32_t> sc32{};
            REQUIRE(build_sparse_payload_tree_gf32(coords.data(), kKs, tr32, ws));
            REQUIRE(build_sparse_eval_scales_gf32(tr32, kT, sc32, ws));
            REQUIRE(std::memcmp(sc32.inv_A_eval, ref_inv32.data(), kT * sizeof(uint32_t)) == 0);
            REQUIRE(std::memcmp(sc32.s_at_x, ref_s32.data(), kKs * sizeof(uint32_t)) == 0);

            // Singularity rollback check (GF16 & GF32)
            ws.reset();
            SparsePayloadTree<uint16_t> bad16{};
            REQUIRE(build_sparse_payload_tree_gf16(bad_coords.data(), kKs, bad16, ws));
            const size_t used16 = ws.used();
            SparseEvalScales<uint16_t> fail16{};
            REQUIRE(!build_sparse_eval_scales_gf16(bad16, kT, fail16, ws));
            REQUIRE(!fail16.valid());
            REQUIRE(ws.used() == used16);

            ws.reset();
            SparsePayloadTree<uint32_t> bad32{};
            REQUIRE(build_sparse_payload_tree_gf32(bad_coords.data(), kKs, bad32, ws));
            const size_t used32 = ws.used();
            SparseEvalScales<uint32_t> fail32{};
            REQUIRE(!build_sparse_eval_scales_gf32(bad32, kT, fail32, ws));
            REQUIRE(!fail32.valid());
            REQUIRE(ws.used() == used32);
        }
        REQUIRE(ws.heap_allocations() == init_allocs);
    }

    // 5. Mode 2 Stage 3b CauchyBurstWeights (GF16 & GF32) across all ISAs:
    //    - Crosses GF16 GFNI threshold (512) and Scalar threshold (1024),
    //    - Verifies tight-arena fallback to log-direct for GF16 E = 640, 1024,
    //    - Verifies duplicate/intersecting singularity rollback across all ISAs.
    {
        Workspace ws(32u * 1024u * 1024u);
        const uint64_t init_allocs = ws.heap_allocations();

        for (uint32_t E : {16u, 64u, 512u, 640u, 1024u, 1025u, 1536u}) {
            std::vector<uint16_t> y(E), x(E);
            for (uint32_t i = 0u; i < E; ++i) {
                y[i] = static_cast<uint16_t>(i);
                x[i] = static_cast<uint16_t>(0x8000u + i);
            }
            std::vector<uint16_t> r_ay(E), r_ad(E), r_bx(E), r_bd(E), r_rs(E), r_cs(E);
            {
                ScopedIsaOverride guard(IsaLevel::Scalar);
                ws.reset();
                CauchyBurstWeights<uint16_t> w{};
                REQUIRE(compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, w, ws));
                std::memcpy(r_ay.data(), w.A_at_y, E * sizeof(uint16_t));
                std::memcpy(r_ad.data(), w.A_deriv_at_x, E * sizeof(uint16_t));
                std::memcpy(r_bx.data(), w.B_at_x, E * sizeof(uint16_t));
                std::memcpy(r_bd.data(), w.B_deriv_at_y, E * sizeof(uint16_t));
                std::memcpy(r_rs.data(), w.row_scale, E * sizeof(uint16_t));
                std::memcpy(r_cs.data(), w.col_scale, E * sizeof(uint16_t));
            }
            for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                ScopedIsaOverride guard(active_isas[idx]);
                REQUIRE(guard.applied());
                REQUIRE(get_kernels().isa == active_isas[idx]);

                // Published workspace budget check.
                const size_t pub_bytes = cauchy_burst_weights_workspace_bytes(Tier::Tier16, E);
                std::vector<uint8_t> pub_buf(pub_bytes + 64u, 0u);
                Workspace pub_ws = Workspace::from_external(pub_buf.data(), pub_buf.size());
                CauchyBurstWeights<uint16_t> w{};
                REQUIRE(compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, w, pub_ws));
                REQUIRE(std::memcmp(w.A_at_y, r_ay.data(), E * sizeof(uint16_t)) == 0);
                REQUIRE(std::memcmp(w.A_deriv_at_x, r_ad.data(), E * sizeof(uint16_t)) == 0);
                REQUIRE(std::memcmp(w.B_at_x, r_bx.data(), E * sizeof(uint16_t)) == 0);
                REQUIRE(std::memcmp(w.B_deriv_at_y, r_bd.data(), E * sizeof(uint16_t)) == 0);
                REQUIRE(std::memcmp(w.row_scale, r_rs.data(), E * sizeof(uint16_t)) == 0);
                REQUIRE(std::memcmp(w.col_scale, r_cs.data(), E * sizeof(uint16_t)) == 0);

                // Tight-arena fallback check for E in (512, 1024]: arena fits outputs + log-direct
                // (~32 KiB) but is far too small for 2 SubproductTrees (~200+ KiB).
                if (E == 640u || E == 1024u) {
                    const size_t tight_bytes = static_cast<size_t>(E) * 28u + 4096u;
                    std::vector<uint8_t> tight_buf(tight_bytes, 0u);
                    Workspace tight_ws = Workspace::from_external(tight_buf.data(), tight_buf.size());
                    CauchyBurstWeights<uint16_t> wt{};
                    REQUIRE(compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, wt, tight_ws));
                    REQUIRE(std::memcmp(wt.row_scale, r_rs.data(), E * sizeof(uint16_t)) == 0);
                    REQUIRE(std::memcmp(wt.col_scale, r_cs.data(), E * sizeof(uint16_t)) == 0);

                    // Singularity rollback under tight-arena fallback too!
                    std::vector<uint16_t> x_dup = x;
                    x_dup[E - 1u] = x_dup[0];
                    tight_ws.reset();
                    CauchyBurstWeights<uint16_t> wf{};
                    REQUIRE(!compute_cauchy_burst_weights_gf16(y.data(), x_dup.data(), E, wf, tight_ws));
                    REQUIRE(wf.E == 0u && wf.row_scale == nullptr);
                    REQUIRE(tight_ws.used() == 0u);
                }

                // Singularity rollback under full workspace (duplicate x, duplicate y, x == y).
                if (E == 640u || E == 1025u) {
                    std::vector<uint16_t> x_dup = x;
                    x_dup[E / 2u] = x_dup[0];
                    std::vector<uint16_t> y_dup = y;
                    y_dup[E / 2u] = y_dup[0];
                    std::vector<uint16_t> x_hit = x;
                    x_hit[E / 3u] = y[E / 4u];
                    for (const auto& pair : {std::pair{&y, &x_dup}, std::pair{&y_dup, &x}, std::pair{&y, &x_hit}}) {
                        ws.reset();
                        CauchyBurstWeights<uint16_t> wf{};
                        REQUIRE(!compute_cauchy_burst_weights_gf16(
                            pair.first->data(), pair.second->data(), E, wf, ws));
                        REQUIRE(wf.E == 0u && wf.row_scale == nullptr);
                        REQUIRE(ws.used() == 0u);
                    }
                }
            }
        }

        // GF(2^32) CauchyBurstWeights parity + singularity rollback across all ISAs.
        for (uint32_t E : {16u, 32u, 64u, 256u}) {
            std::vector<uint32_t> y(E), x(E);
            for (uint32_t i = 0u; i < E; ++i) {
                y[i] = i;
                x[i] = 0x00100000u + i;
            }
            std::vector<uint32_t> r_rs(E), r_cs(E);
            {
                ScopedIsaOverride guard(IsaLevel::Scalar);
                ws.reset();
                CauchyBurstWeights<uint32_t> w{};
                REQUIRE(compute_cauchy_burst_weights_gf32(y.data(), x.data(), E, w, ws));
                std::memcpy(r_rs.data(), w.row_scale, E * sizeof(uint32_t));
                std::memcpy(r_cs.data(), w.col_scale, E * sizeof(uint32_t));
            }
            for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                ScopedIsaOverride guard(active_isas[idx]);
                REQUIRE(guard.applied());
                ws.reset();
                CauchyBurstWeights<uint32_t> w{};
                REQUIRE(compute_cauchy_burst_weights_gf32(y.data(), x.data(), E, w, ws));
                REQUIRE(std::memcmp(w.row_scale, r_rs.data(), E * sizeof(uint32_t)) == 0);
                REQUIRE(std::memcmp(w.col_scale, r_cs.data(), E * sizeof(uint32_t)) == 0);

                if (E == 64u) {
                    std::vector<uint32_t> x_hit = x;
                    x_hit[10u] = y[5u];
                    ws.reset();
                    CauchyBurstWeights<uint32_t> wf{};
                    REQUIRE(!compute_cauchy_burst_weights_gf32(y.data(), x_hit.data(), E, wf, ws));
                    REQUIRE(wf.E == 0u && wf.row_scale == nullptr);
                    REQUIRE(ws.used() == 0u);
                }
            }
        }
        REQUIRE(ws.heap_allocations() == init_allocs);
    }

    // Confirm RAII restored native Auto ISA dispatch cleanly.
    REQUIRE(!has_forced_isa());
    std::printf("[PASS] Wave B-1 7-host-ISA bit-exact parity (%zu ISAs), singularity rollback & tight-arena fallback\n",
                active_isas.size());
}

// ============================================================================
// 10. Wave B-2C (R2-U5 Parts 1 & 2): O(d^2) Synthetic-Division Leaf Matrix,
//     Degree-Skipped Streaming Radix-4 Merge & Adjoint Eval, 7-ISA Parity,
//     k_s={33,65,129} Exact-Capacity & Tampered-Supernode Rejection
// ============================================================================
template <typename T>
void verify_synth_div_leaf_matrices_t(uint32_t coord_base, uint32_t coord_step) {
    using namespace serval;
    using namespace serval::poly;
    Workspace ws(1u << 20u);
    for (uint32_t d = 2u; d <= SparsePayloadTree<T>::kMaxLeaf; ++d) {
        std::vector<uint32_t> coords(d);
        for (uint32_t i = 0u; i < d; ++i) {
            // Include root 0 on d == 4 to verify zero-root synthetic division.
            coords[i] = (d == 4u && i == 0u) ? 0u : (coord_base + i * coord_step);
        }
        ws.reset();
        SparsePayloadTree<T> tr{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(build_sparse_payload_tree_gf8(coords.data(), d, tr, ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), d, tr, ws));
        } else {
            REQUIRE(build_sparse_payload_tree_gf32(coords.data(), d, tr, ws));
        }
        const T* mat = tr.checked_leaf_mat(0u, d);
        REQUIRE(mat != nullptr);
        const size_t p2 = static_cast<size_t>(next_pow2(d));
        for (uint32_t k = 0u; k < d; ++k) {
            // Brute-force monic monomial product prod_{i != k} (x ^ r_i) -> novel basis.
            std::vector<T> mon(p2, T{0});
            mon[0] = T{1};
            uint32_t deg_cur = 0u;
            for (uint32_t i = 0u; i < d; ++i) {
                if (i == k) continue;
                const T r = tr.scalar_tree.roots[i];
                mon[deg_cur + 1u] = T{1};
                for (uint32_t j = deg_cur; j > 0u; --j) {
                    mon[j] = static_cast<T>(mon[j - 1u] ^ TestField<T>::mul(mon[j], r));
                }
                mon[0] = TestField<T>::mul(mon[0], r);
                ++deg_cur;
            }
            if constexpr (std::is_same_v<T, uint8_t>) {
                monomial_to_novel_gf8(mon.data(), p2);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                monomial_to_novel_gf16(mon.data(), p2);
            } else {
                monomial_to_novel_gf32(mon.data(), p2);
            }
            REQUIRE(mon[d - 1u] == T{1});
            for (uint32_t j = 0u; j + 1u < d; ++j) {
                REQUIRE(mat[static_cast<size_t>(j) * d + k] == mon[j]);
            }
        }
        // Non-monic tampered SubproductTree leaf must be rejected cleanly with rollback.
        SubproductTree<T> bad_st = tr.scalar_tree;
        T* bad_poly = bad_st.poly_pool + bad_st.poly_offset[0];
        const T orig_lead = bad_poly[d];
        bad_poly[d] = T{0};
        const size_t used_before = ws.used();
        SparsePayloadTree<T> bad_tr{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(!build_sparse_payload_tree_from_tree_gf8(bad_st, bad_tr, ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(!build_sparse_payload_tree_from_tree_gf16(bad_st, bad_tr, ws));
        } else {
            REQUIRE(!build_sparse_payload_tree_from_tree_gf32(bad_st, bad_tr, ws));
        }
        REQUIRE(!bad_tr.valid());
        REQUIRE(ws.used() == used_before);
        bad_poly[d] = orig_lead;
    }
}

template <typename T>
void verify_r4_tier_parity_and_tamper_t(serval::Tier tier,
                                        const std::vector<serval::IsaLevel>& active_isas,
                                        const std::vector<uint32_t>& ks_list,
                                        uint32_t coord_base,
                                        uint32_t coord_step) {
    using namespace serval;
    using namespace serval::poly;
    constexpr uint32_t kPlanes = static_cast<uint32_t>(sizeof(T));
    Workspace tree_ws(32u * 1024u * 1024u);
    Workspace scr_ws(32u * 1024u * 1024u);
    const uint64_t init_tree_allocs = tree_ws.heap_allocations();
    const uint64_t init_scr_allocs = scr_ws.heap_allocations();
    SplitMix64 rng(0xB2C51A09ULL ^ (static_cast<uint64_t>(kPlanes) * 0x9E3779B9ULL));

    // 1. Structural & exact-budget checks across boundary k_s (17, 18, 32, 33, 64, 65, 128, 129, 256, 257).
    for (uint32_t ks : ks_list) {
        std::vector<uint32_t> coords(ks);
        const uint32_t p2 = next_pow2(ks);
        const uint32_t T_dom_elide = p2;
        const bool can_double = (kPlanes > 1u) || (p2 * 2u + ks * coord_step <= 256u);
        const uint32_t T_dom_non = can_double ? (p2 * 2u) : p2;
        const uint32_t safe_base = (coord_base >= T_dom_non) ? coord_base : T_dom_non;
        for (uint32_t i = 0u; i < ks; ++i) {
            coords[i] = safe_base + i * coord_step;
        }

        // Exact published tree workspace check (zero overflow, including k_s = 33, 65, 129 under ASan!).
        const size_t tree_need = sparse_payload_tree_workspace_bytes(tier, ks);
        std::vector<uint8_t> tree_buf(tree_need + 128u, 0xA5u);
        const uintptr_t tbase = (reinterpret_cast<uintptr_t>(tree_buf.data()) + 63u) & ~uintptr_t{63u};
        Workspace exact_tws = Workspace::from_external(reinterpret_cast<void*>(tbase), tree_need);
        SparsePayloadTree<T> tr{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(build_sparse_payload_tree_gf8(coords.data(), ks, tr, exact_tws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), ks, tr, exact_tws));
        } else {
            REQUIRE(build_sparse_payload_tree_gf32(coords.data(), ks, tr, exact_tws));
        }
        REQUIRE(tr.valid());
        REQUIRE(exact_tws.used() <= tree_need);
        for (size_t b = (tbase - reinterpret_cast<uintptr_t>(tree_buf.data())) + tree_need; b < tree_buf.size(); ++b) {
            REQUIRE(tree_buf[b] == 0xA5u);
        }

        // Verify supernode activation & Carbon #1091 #1 / Astra #1095 P1-1 exact freq_pool sizing.
        const uint32_t lc0 = tr.scalar_tree.left_child[0];
        const uint32_t rc0 = tr.scalar_tree.right_child[0];
        if (ks == 17u) {
            // deg_l = 8 (leaf), deg_r = 9 (internal): root MUST remain binary.
            REQUIRE(tr.node_fft_size[0] == 32u);
            REQUIRE(tr.node_fft_size[lc0] == 0u);
            REQUIRE(tr.node_fft_size[rc0] == 16u);
        } else if (ks >= 18u) {
            // Both children are internal and S >= 32 -> root MUST be a Radix-4 supernode!
            REQUIRE(tr.node_fft_size[0] == p2);
            REQUIRE(tr.node_fft_size[lc0] == p2);
            REQUIRE(tr.node_fft_size[rc0] == p2);
            if (ks == 33u) {
                // Exact supernode sizing: 6*64 (root R4) + 2*16 (deg-9 c3 binary) = 416 (vs old 256!).
                REQUIRE(tr.freq_pool_elems == 416u);
            }
        }

        // Verify 7-ISA + kt==nullptr (shifted fallback FFT!) parity for odd & aligned nbytes.
        const size_t test_widths[3] = {17u, 64u, (kPlanes == 1u) ? 131u : 257u};
        const size_t nbytes = test_widths[ks % 3u];
        const size_t stride = nbytes + 7u;  // Deliberately unaligned row stride!
        std::vector<uint8_t> w_mem(static_cast<size_t>(kPlanes) * ks * stride);
        for (uint8_t& b : w_mem) b = rng.next_u8();
        std::vector<const uint8_t*> w_ptrs[4];
        for (uint32_t p = 0u; p < kPlanes; ++p) {
            w_ptrs[p].resize(ks);
            for (uint32_t i = 0u; i < ks; ++i) {
                w_ptrs[p][i] = w_mem.data() + (static_cast<size_t>(p) * ks + i) * stride;
            }
        }

        // Reference merge via kt == nullptr (exercises shifted fallback_fft_slab_gf*!).
        std::vector<uint8_t> ref_merge(static_cast<size_t>(kPlanes) * ks * stride, 0u);
        {
            scr_ws.reset();
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(merge_sparse_payload_slab_gf8(tr, w_ptrs[0].data(), ref_merge.data(), stride,
                                                      0u, nbytes, scr_ws, nullptr));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                const auto wr = kernels::make_const_plane_rows2(w_ptrs[0].data(), w_ptrs[1].data());
                const auto ns = kernels::make_slab2(ref_merge.data(), ref_merge.data() + ks * stride, stride);
                REQUIRE(merge_sparse_payload_slab_gf16(tr, wr, ns, 0u, nbytes, scr_ws, nullptr));
            } else {
                const auto wr = kernels::make_const_plane_rows4(
                    w_ptrs[0].data(), w_ptrs[1].data(), w_ptrs[2].data(), w_ptrs[3].data());
                const auto ns = kernels::make_slab4(
                    ref_merge.data(), ref_merge.data() + ks * stride,
                    ref_merge.data() + 2u * ks * stride, ref_merge.data() + 3u * ks * stride, stride);
                REQUIRE(merge_sparse_payload_slab_gf32(tr, wr, ns, 0u, nbytes, scr_ws, nullptr));
            }
        }

        // Check merge against direct algebraic evaluation at a probe point x_p (byte lane 0 & last).
        {
            const T x_p = TestField<T>::omega(1u);
            const T A_xp = eval_novel_bruteforce<T>(tr.A_sp_poly(), tr.A_sp_len(), x_p);
            for (size_t lane : {size_t{0u}, nbytes - 1u}) {
                T rhs = T{0};
                for (uint32_t i = 0u; i < ks; ++i) {
                    T wi = T{0};
                    for (uint32_t p = 0u; p < kPlanes; ++p) {
                        wi |= static_cast<T>(static_cast<uint32_t>(w_ptrs[p][i][lane]) << (8u * p));
                    }
                    const T denom = static_cast<T>(x_p ^ tr.scalar_tree.roots[i]);
                    REQUIRE(denom != T{0});
                    rhs = static_cast<T>(rhs ^ TestField<T>::mul(wi, TestField<T>::inv(denom)));
                }
                std::vector<T> n_poly(ks, T{0});
                for (uint32_t r = 0u; r < ks; ++r) {
                    T nr = T{0};
                    for (uint32_t p = 0u; p < kPlanes; ++p) {
                        nr |= static_cast<T>(
                            static_cast<uint32_t>(ref_merge[(static_cast<size_t>(p) * ks + r) * stride + lane])
                            << (8u * p));
                    }
                    n_poly[r] = nr;
                }
                const T N_xp = eval_novel_bruteforce<T>(n_poly.data(), ks, x_p);
                REQUIRE(N_xp == TestField<T>::mul(rhs, A_xp));
            }
        }

        // Reference evals (elide_root=true/false x input_is_evals=false/true) via kt == nullptr.
        struct EvalCfg { uint32_t T_dom; bool is_evals; };
        EvalCfg ecfgs[3] = {
            {T_dom_elide, false},
            {T_dom_elide, true},
            {T_dom_non, true},
        };
        const uint32_t num_doms = (T_dom_elide == T_dom_non) ? 2u : 3u;
        for (uint32_t di = 0u; di < num_doms; ++di) {
            const uint32_t T_dom = ecfgs[di].T_dom;
            const bool input_is_evals = ecfgs[di].is_evals;
            if (safe_base < T_dom) continue;
            tree_ws.reset();
            SparseEvalScales<T> sc{};
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(build_sparse_eval_scales_gf8(tr, T_dom, sc, tree_ws));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                REQUIRE(build_sparse_eval_scales_gf16(tr, T_dom, sc, tree_ws));
            } else {
                REQUIRE(build_sparse_eval_scales_gf32(tr, T_dom, sc, tree_ws));
            }
            std::vector<uint8_t> poly_mem(static_cast<size_t>(kPlanes) * T_dom * stride);
            for (uint8_t& b : poly_mem) b = rng.next_u8();
            std::vector<uint8_t> ref_eval(static_cast<size_t>(kPlanes) * ks * stride, 0u);
            std::vector<uint8_t*> out_ptrs[4];
            for (uint32_t p = 0u; p < kPlanes; ++p) {
                out_ptrs[p].resize(ks);
                for (uint32_t i = 0u; i < ks; ++i) {
                    out_ptrs[p][i] = ref_eval.data() + (static_cast<size_t>(p) * ks + i) * stride;
                }
            }
            scr_ws.reset();
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(eval_sparse_payload_slab_gf8(tr, sc, poly_mem.data(), stride, input_is_evals,
                                                     out_ptrs[0].data(), 0u, nbytes, scr_ws, nullptr));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                const auto ps = kernels::make_const_slab2(poly_mem.data(), poly_mem.data() + T_dom * stride, stride);
                const auto er = kernels::make_plane_rows2(out_ptrs[0].data(), out_ptrs[1].data());
                REQUIRE(eval_sparse_payload_slab_gf16(tr, sc, ps, input_is_evals, er, 0u, nbytes, scr_ws, nullptr));
            } else {
                const auto ps = kernels::make_const_slab4(
                    poly_mem.data(), poly_mem.data() + T_dom * stride,
                    poly_mem.data() + 2u * T_dom * stride, poly_mem.data() + 3u * T_dom * stride, stride);
                const auto er = kernels::make_plane_rows4(
                    out_ptrs[0].data(), out_ptrs[1].data(), out_ptrs[2].data(), out_ptrs[3].data());
                REQUIRE(eval_sparse_payload_slab_gf32(tr, sc, ps, input_is_evals, er, 0u, nbytes, scr_ws, nullptr));
            }

            // Direct algebraic oracle on lane 0 when input is novel-basis polynomial (!input_is_evals).
            if (!input_is_evals) {
                std::vector<T> p_lane(T_dom, T{0});
                for (uint32_t r = 0u; r < T_dom; ++r) {
                    T pr = T{0};
                    for (uint32_t p = 0u; p < kPlanes; ++p) {
                        pr |= static_cast<T>(
                            static_cast<uint32_t>(poly_mem[(static_cast<size_t>(p) * T_dom + r) * stride])
                            << (8u * p));
                    }
                    p_lane[r] = pr;
                }
                for (uint32_t i : {uint32_t{0u}, ks / 2u, ks - 1u}) {
                    const T expected = eval_novel_bruteforce<T>(p_lane.data(), T_dom, tr.scalar_tree.roots[i]);
                    T got = T{0};
                    for (uint32_t p = 0u; p < kPlanes; ++p) {
                        got |= static_cast<T>(static_cast<uint32_t>(out_ptrs[p][i][0]) << (8u * p));
                    }
                    REQUIRE(got == expected);
                }
            }

            // Sweep all 7 host ISAs: both merge (on di == 0) and eval MUST match kt == nullptr bit-for-bit!
            std::vector<uint8_t> cur_merge(ref_merge.size(), 0u);
            std::vector<uint8_t> cur_eval(ref_eval.size(), 0u);
            std::vector<uint8_t*> cur_e_ptrs[4];
            for (uint32_t p = 0u; p < kPlanes; ++p) {
                cur_e_ptrs[p].resize(ks);
                for (uint32_t i = 0u; i < ks; ++i) {
                    cur_e_ptrs[p][i] = cur_eval.data() + (static_cast<size_t>(p) * ks + i) * stride;
                }
            }
            for (IsaLevel isa : active_isas) {
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                REQUIRE(get_kernels().isa == isa);
                const kernels::KernelTable* kt = &get_kernels();

                if (di == 0u) {
                    std::fill(cur_merge.begin(), cur_merge.end(), uint8_t{0u});
                    scr_ws.reset();
                    if constexpr (std::is_same_v<T, uint8_t>) {
                        REQUIRE(merge_sparse_payload_slab_gf8(tr, w_ptrs[0].data(), cur_merge.data(), stride,
                                                              0u, nbytes, scr_ws, kt));
                    } else if constexpr (std::is_same_v<T, uint16_t>) {
                        const auto wr = kernels::make_const_plane_rows2(w_ptrs[0].data(), w_ptrs[1].data());
                        const auto ns = kernels::make_slab2(cur_merge.data(), cur_merge.data() + ks * stride, stride);
                        REQUIRE(merge_sparse_payload_slab_gf16(tr, wr, ns, 0u, nbytes, scr_ws, kt));
                    } else {
                        const auto wr = kernels::make_const_plane_rows4(
                            w_ptrs[0].data(), w_ptrs[1].data(), w_ptrs[2].data(), w_ptrs[3].data());
                        const auto ns = kernels::make_slab4(
                            cur_merge.data(), cur_merge.data() + ks * stride,
                            cur_merge.data() + 2u * ks * stride, cur_merge.data() + 3u * ks * stride, stride);
                        REQUIRE(merge_sparse_payload_slab_gf32(tr, wr, ns, 0u, nbytes, scr_ws, kt));
                    }
                    REQUIRE(cur_merge == ref_merge);
                }

                std::fill(cur_eval.begin(), cur_eval.end(), uint8_t{0u});
                scr_ws.reset();
                if constexpr (std::is_same_v<T, uint8_t>) {
                    REQUIRE(eval_sparse_payload_slab_gf8(tr, sc, poly_mem.data(), stride, input_is_evals,
                                                         cur_e_ptrs[0].data(), 0u, nbytes, scr_ws, kt));
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    const auto ps = kernels::make_const_slab2(poly_mem.data(), poly_mem.data() + T_dom * stride, stride);
                    const auto er = kernels::make_plane_rows2(cur_e_ptrs[0].data(), cur_e_ptrs[1].data());
                    REQUIRE(eval_sparse_payload_slab_gf16(tr, sc, ps, input_is_evals, er, 0u, nbytes, scr_ws, kt));
                } else {
                    const auto ps = kernels::make_const_slab4(
                        poly_mem.data(), poly_mem.data() + T_dom * stride,
                        poly_mem.data() + 2u * T_dom * stride, poly_mem.data() + 3u * T_dom * stride, stride);
                    const auto er = kernels::make_plane_rows4(
                        cur_e_ptrs[0].data(), cur_e_ptrs[1].data(), cur_e_ptrs[2].data(), cur_e_ptrs[3].data());
                    REQUIRE(eval_sparse_payload_slab_gf32(tr, sc, ps, input_is_evals, er, 0u, nbytes, scr_ws, kt));
                }
                REQUIRE(cur_eval == ref_eval);
            }
        }
    }

    // 2. Exact-capacity 0..63 misaligned-offset scratch sweep on k_s = {33, 65, 129} (incl. Astra P1-2 0.625*S eval!).
    for (uint32_t ks : {33u, 65u, 129u}) {
        const uint32_t T_dom = next_pow2(ks);
        if (kPlanes == 1u && T_dom > 128u) continue;
        constexpr size_t kSlab = 67u;
        std::vector<uint32_t> coords(ks);
        const uint32_t sbase = (coord_base >= T_dom) ? coord_base : T_dom;
        for (uint32_t i = 0u; i < ks; ++i) coords[i] = sbase + i * coord_step;

        tree_ws.reset();
        SparsePayloadTree<T> tr{};
        SparseEvalScales<T> sc{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(build_sparse_payload_tree_gf8(coords.data(), ks, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf8(tr, T_dom, sc, tree_ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), ks, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf16(tr, T_dom, sc, tree_ws));
        } else {
            REQUIRE(build_sparse_payload_tree_gf32(coords.data(), ks, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf32(tr, T_dom, sc, tree_ws));
        }

        const size_t merge_need = sparse_payload_merge_scratch_bytes(tier, ks, kSlab);
        const size_t eval_need = sparse_payload_eval_scratch_bytes(tier, T_dom, ks, kSlab);
        std::vector<uint8_t> m_back(merge_need + 192u, 0xA5u);
        std::vector<uint8_t> e_back(eval_need + 192u, 0xA5u);
        std::vector<uint8_t> w_in(static_cast<size_t>(kPlanes) * ks * kSlab, 0x3Cu);
        std::vector<uint8_t> n_out(static_cast<size_t>(kPlanes) * ks * kSlab, 0u);
        std::vector<uint8_t> p_in(static_cast<size_t>(kPlanes) * T_dom * kSlab, 0x5Au);
        std::vector<uint8_t> r_out(static_cast<size_t>(kPlanes) * ks * kSlab, 0u);
        std::vector<const uint8_t*> wp[4];
        std::vector<uint8_t*> rp[4];
        for (uint32_t p = 0u; p < kPlanes; ++p) {
            wp[p].resize(ks);
            rp[p].resize(ks);
            for (uint32_t i = 0u; i < ks; ++i) {
                wp[p][i] = w_in.data() + (static_cast<size_t>(p) * ks + i) * kSlab;
                rp[p][i] = r_out.data() + (static_cast<size_t>(p) * ks + i) * kSlab;
            }
        }
        const kernels::KernelTable* kt = &get_kernels();
        for (size_t off = 0u; off < 64u; ++off) {
            const uintptr_t mb = (reinterpret_cast<uintptr_t>(m_back.data()) + 63u) & ~uintptr_t{63u};
            const size_t m_off_in = mb - reinterpret_cast<uintptr_t>(m_back.data());
            Workspace mws = Workspace::from_external(reinterpret_cast<void*>(mb), merge_need + off);
            if (off > 0u) REQUIRE(mws.alloc_bytes(off, 1u) != nullptr);
            REQUIRE(mws.remaining() == merge_need);

            const uintptr_t eb = (reinterpret_cast<uintptr_t>(e_back.data()) + 63u) & ~uintptr_t{63u};
            const size_t e_off_in = eb - reinterpret_cast<uintptr_t>(e_back.data());
            Workspace ews = Workspace::from_external(reinterpret_cast<void*>(eb), eval_need + off);
            if (off > 0u) REQUIRE(ews.alloc_bytes(off, 1u) != nullptr);
            REQUIRE(ews.remaining() == eval_need);

            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(merge_sparse_payload_slab_gf8(tr, wp[0].data(), n_out.data(), kSlab, 0u, kSlab, mws, kt));
                REQUIRE(eval_sparse_payload_slab_gf8(tr, sc, p_in.data(), kSlab, false, rp[0].data(), 0u, kSlab, ews, kt));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                const auto wr = kernels::make_const_plane_rows2(wp[0].data(), wp[1].data());
                const auto ns = kernels::make_slab2(n_out.data(), n_out.data() + ks * kSlab, kSlab);
                const auto ps = kernels::make_const_slab2(p_in.data(), p_in.data() + T_dom * kSlab, kSlab);
                const auto er = kernels::make_plane_rows2(rp[0].data(), rp[1].data());
                REQUIRE(merge_sparse_payload_slab_gf16(tr, wr, ns, 0u, kSlab, mws, kt));
                REQUIRE(eval_sparse_payload_slab_gf16(tr, sc, ps, false, er, 0u, kSlab, ews, kt));
            } else {
                const auto wr = kernels::make_const_plane_rows4(wp[0].data(), wp[1].data(), wp[2].data(), wp[3].data());
                const auto ns = kernels::make_slab4(
                    n_out.data(), n_out.data() + ks * kSlab,
                    n_out.data() + 2u * ks * kSlab, n_out.data() + 3u * ks * kSlab, kSlab);
                const auto ps = kernels::make_const_slab4(
                    p_in.data(), p_in.data() + T_dom * kSlab,
                    p_in.data() + 2u * T_dom * kSlab, p_in.data() + 3u * T_dom * kSlab, kSlab);
                const auto er = kernels::make_plane_rows4(rp[0].data(), rp[1].data(), rp[2].data(), rp[3].data());
                REQUIRE(merge_sparse_payload_slab_gf32(tr, wr, ns, 0u, kSlab, mws, kt));
                REQUIRE(eval_sparse_payload_slab_gf32(tr, sc, ps, false, er, 0u, kSlab, ews, kt));
            }
            for (size_t b = m_off_in + merge_need + off; b < m_back.size(); ++b) REQUIRE(m_back[b] == 0xA5u);
            for (size_t b = e_off_in + eval_need + off; b < e_back.size(); ++b) REQUIRE(e_back[b] == 0xA5u);
        }
    }

    // 3. Strict tampered-supernode rejection (Carbon #1091 #2) in BOTH merge and eval.
    {
        constexpr uint32_t kKs = 33u;
        constexpr uint32_t kT = 64u;
        constexpr size_t kSlab = 64u;
        std::vector<uint32_t> coords(kKs);
        const uint32_t sbase = (coord_base >= kT) ? coord_base : kT;
        for (uint32_t i = 0u; i < kKs; ++i) coords[i] = sbase + i * coord_step;

        tree_ws.reset();
        SparsePayloadTree<T> tr{};
        SparseEvalScales<T> sc{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(build_sparse_payload_tree_gf8(coords.data(), kKs, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf8(tr, kT, sc, tree_ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), kKs, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf16(tr, kT, sc, tree_ws));
        } else {
            REQUIRE(build_sparse_payload_tree_gf32(coords.data(), kKs, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf32(tr, kT, sc, tree_ws));
        }

        std::vector<uint8_t> w_in(static_cast<size_t>(kPlanes) * kKs * kSlab, 0x11u);
        std::vector<uint8_t> n_out(static_cast<size_t>(kPlanes) * kKs * kSlab, 0u);
        std::vector<uint8_t> p_in(static_cast<size_t>(kPlanes) * kT * kSlab, 0x22u);
        std::vector<uint8_t> r_out(static_cast<size_t>(kPlanes) * kKs * kSlab, 0u);
        std::vector<const uint8_t*> wp[4];
        std::vector<uint8_t*> rp[4];
        for (uint32_t p = 0u; p < kPlanes; ++p) {
            wp[p].resize(kKs);
            rp[p].resize(kKs);
            for (uint32_t i = 0u; i < kKs; ++i) {
                wp[p][i] = w_in.data() + (static_cast<size_t>(p) * kKs + i) * kSlab;
                rp[p][i] = r_out.data() + (static_cast<size_t>(p) * kKs + i) * kSlab;
            }
        }
        auto run_merge = [&](const SparsePayloadTree<T>& t, const kernels::KernelTable* kt) noexcept -> bool {
            scr_ws.reset();
            if constexpr (std::is_same_v<T, uint8_t>) {
                return merge_sparse_payload_slab_gf8(t, wp[0].data(), n_out.data(), kSlab, 0u, kSlab, scr_ws, kt);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                const auto wr = kernels::make_const_plane_rows2(wp[0].data(), wp[1].data());
                const auto ns = kernels::make_slab2(n_out.data(), n_out.data() + kKs * kSlab, kSlab);
                return merge_sparse_payload_slab_gf16(t, wr, ns, 0u, kSlab, scr_ws, kt);
            } else {
                const auto wr = kernels::make_const_plane_rows4(wp[0].data(), wp[1].data(), wp[2].data(), wp[3].data());
                const auto ns = kernels::make_slab4(
                    n_out.data(), n_out.data() + kKs * kSlab,
                    n_out.data() + 2u * kKs * kSlab, n_out.data() + 3u * kKs * kSlab, kSlab);
                return merge_sparse_payload_slab_gf32(t, wr, ns, 0u, kSlab, scr_ws, kt);
            }
        };
        auto run_eval = [&](const SparsePayloadTree<T>& t, const SparseEvalScales<T>& s,
                            const kernels::KernelTable* kt) noexcept -> bool {
            scr_ws.reset();
            if constexpr (std::is_same_v<T, uint8_t>) {
                return eval_sparse_payload_slab_gf8(t, s, p_in.data(), kSlab, false, rp[0].data(), 0u, kSlab, scr_ws, kt);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                const auto ps = kernels::make_const_slab2(p_in.data(), p_in.data() + kT * kSlab, kSlab);
                const auto er = kernels::make_plane_rows2(rp[0].data(), rp[1].data());
                return eval_sparse_payload_slab_gf16(t, s, ps, false, er, 0u, kSlab, scr_ws, kt);
            } else {
                const auto ps = kernels::make_const_slab4(
                    p_in.data(), p_in.data() + kT * kSlab,
                    p_in.data() + 2u * kT * kSlab, p_in.data() + 3u * kT * kSlab, kSlab);
                const auto er = kernels::make_plane_rows4(rp[0].data(), rp[1].data(), rp[2].data(), rp[3].data());
                return eval_sparse_payload_slab_gf32(t, s, ps, false, er, 0u, kSlab, scr_ws, kt);
            }
        };
        const kernels::KernelTable* kts[2] = {&get_kernels(), nullptr};

        const uint32_t lc = tr.scalar_tree.left_child[0];
        const uint32_t rc = tr.scalar_tree.right_child[0];
        const uint32_t c0 = tr.scalar_tree.left_child[lc];
        const uint32_t c1 = tr.scalar_tree.right_child[lc];
        const uint32_t c2 = tr.scalar_tree.left_child[rc];
        const uint32_t c3 = tr.scalar_tree.right_child[rc];

        // (a) Partial supernode tag: lc == S while rc != S, and vice versa.
        for (uint32_t child : {lc, rc}) {
            const uint32_t orig = tr.node_fft_size[child];
            tr.node_fft_size[child] = 32u;
            for (const kernels::KernelTable* kt : kts) {
                REQUIRE(!run_merge(tr, kt));
                REQUIRE(!run_eval(tr, sc, kt));
            }
            tr.node_fft_size[child] = orig;
        }
        // (b) Out-of-range / duplicate grandchild index.
        {
            const uint32_t orig_c0 = tr.scalar_tree.left_child[lc];
            tr.scalar_tree.left_child[lc] = 9999u;
            REQUIRE(!run_merge(tr, kts[0]));
            REQUIRE(!run_eval(tr, sc, kts[0]));
            tr.scalar_tree.left_child[lc] = c1;
            REQUIRE(!run_merge(tr, kts[0]));
            REQUIRE(!run_eval(tr, sc, kts[0]));
            tr.scalar_tree.left_child[lc] = orig_c0;
        }
        // (c) Grandchild midpoint mismatch (both left and right halves).
        {
            const uint32_t orig_ml = tr.scalar_tree.node_end[c0];
            tr.scalar_tree.node_end[c0] = orig_ml + 1u;
            tr.scalar_tree.node_begin[c1] = orig_ml + 1u;
            REQUIRE(!run_merge(tr, kts[0]));
            REQUIRE(!run_eval(tr, sc, kts[0]));
            tr.scalar_tree.node_end[c0] = orig_ml;
            tr.scalar_tree.node_begin[c1] = orig_ml;

            const uint32_t orig_mr = tr.scalar_tree.node_end[c2];
            tr.scalar_tree.node_end[c2] = orig_mr - 1u;
            tr.scalar_tree.node_begin[c3] = orig_mr - 1u;
            REQUIRE(!run_merge(tr, kts[0]));
            REQUIRE(!run_eval(tr, sc, kts[0]));
            tr.scalar_tree.node_end[c2] = orig_mr;
            tr.scalar_tree.node_begin[c3] = orig_mr;
        }
        // (d) Out-of-bounds frequency offset in every one of the 6 supernode slots (u, lc, rc).
        for (uint32_t node : {uint32_t{0u}, lc, rc}) {
            const size_t orig_l = tr.freq_left_offset[node];
            tr.freq_left_offset[node] = tr.freq_pool_elems - 1u;
            REQUIRE(!run_merge(tr, kts[0]));
            REQUIRE(!run_eval(tr, sc, kts[0]));
            tr.freq_left_offset[node] = orig_l;

            const size_t orig_r = tr.freq_right_offset[node];
            tr.freq_right_offset[node] = tr.freq_pool_elems - 1u;
            REQUIRE(!run_merge(tr, kts[0]));
            REQUIRE(!run_eval(tr, sc, kts[0]));
            tr.freq_right_offset[node] = orig_r;
        }
        // (e) Restored supernode succeeds on both SIMD & scalar fallback.
        for (const kernels::KernelTable* kt : kts) {
            REQUIRE(run_merge(tr, kt));
            REQUIRE(run_eval(tr, sc, kt));
        }
    }

    // (f) Tampered S < kSparseMinR4Size (k_s = 16, S = 16) and leaf absorbed child (k_s = 17, S = 32).
    for (uint32_t ks_bad : {16u, 17u}) {
        const uint32_t T_dom = next_pow2(ks_bad);
        std::vector<uint32_t> coords(ks_bad);
        const uint32_t sbase = (coord_base >= T_dom) ? coord_base : T_dom;
        for (uint32_t i = 0u; i < ks_bad; ++i) coords[i] = sbase + i * coord_step;

        tree_ws.reset();
        SparsePayloadTree<T> tr{};
        SparseEvalScales<T> sc{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(build_sparse_payload_tree_gf8(coords.data(), ks_bad, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf8(tr, T_dom, sc, tree_ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), ks_bad, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf16(tr, T_dom, sc, tree_ws));
        } else {
            REQUIRE(build_sparse_payload_tree_gf32(coords.data(), ks_bad, tr, tree_ws));
            REQUIRE(build_sparse_eval_scales_gf32(tr, T_dom, sc, tree_ws));
        }
        const uint32_t lc = tr.scalar_tree.left_child[0];
        const uint32_t rc = tr.scalar_tree.right_child[0];
        const uint32_t S = tr.node_fft_size[0];
        tr.node_fft_size[lc] = S;
        tr.node_fft_size[rc] = S;

        constexpr size_t kSlab = 64u;
        std::vector<uint8_t> w_in(static_cast<size_t>(kPlanes) * ks_bad * kSlab, 0x33u);
        std::vector<uint8_t> n_out(static_cast<size_t>(kPlanes) * ks_bad * kSlab, 0u);
        std::vector<uint8_t> p_in(static_cast<size_t>(kPlanes) * T_dom * kSlab, 0x44u);
        std::vector<uint8_t> r_out(static_cast<size_t>(kPlanes) * ks_bad * kSlab, 0u);
        std::vector<const uint8_t*> wp[4];
        std::vector<uint8_t*> rp[4];
        for (uint32_t p = 0u; p < kPlanes; ++p) {
            wp[p].resize(ks_bad);
            rp[p].resize(ks_bad);
            for (uint32_t i = 0u; i < ks_bad; ++i) {
                wp[p][i] = w_in.data() + (static_cast<size_t>(p) * ks_bad + i) * kSlab;
                rp[p][i] = r_out.data() + (static_cast<size_t>(p) * ks_bad + i) * kSlab;
            }
        }
        scr_ws.reset();
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(!merge_sparse_payload_slab_gf8(tr, wp[0].data(), n_out.data(), kSlab, 0u, kSlab, scr_ws, &get_kernels()));
            REQUIRE(!eval_sparse_payload_slab_gf8(tr, sc, p_in.data(), kSlab, false, rp[0].data(), 0u, kSlab, scr_ws, &get_kernels()));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            const auto wr = kernels::make_const_plane_rows2(wp[0].data(), wp[1].data());
            const auto ns = kernels::make_slab2(n_out.data(), n_out.data() + ks_bad * kSlab, kSlab);
            const auto ps = kernels::make_const_slab2(p_in.data(), p_in.data() + T_dom * kSlab, kSlab);
            const auto er = kernels::make_plane_rows2(rp[0].data(), rp[1].data());
            REQUIRE(!merge_sparse_payload_slab_gf16(tr, wr, ns, 0u, kSlab, scr_ws, &get_kernels()));
            REQUIRE(!eval_sparse_payload_slab_gf16(tr, sc, ps, false, er, 0u, kSlab, scr_ws, &get_kernels()));
        } else {
            const auto wr = kernels::make_const_plane_rows4(wp[0].data(), wp[1].data(), wp[2].data(), wp[3].data());
            const auto ns = kernels::make_slab4(
                n_out.data(), n_out.data() + ks_bad * kSlab,
                n_out.data() + 2u * ks_bad * kSlab, n_out.data() + 3u * ks_bad * kSlab, kSlab);
            const auto ps = kernels::make_const_slab4(
                p_in.data(), p_in.data() + T_dom * kSlab,
                p_in.data() + 2u * T_dom * kSlab, p_in.data() + 3u * T_dom * kSlab, kSlab);
            const auto er = kernels::make_plane_rows4(rp[0].data(), rp[1].data(), rp[2].data(), rp[3].data());
            REQUIRE(!merge_sparse_payload_slab_gf32(tr, wr, ns, 0u, kSlab, scr_ws, &get_kernels()));
            REQUIRE(!eval_sparse_payload_slab_gf32(tr, sc, ps, false, er, 0u, kSlab, scr_ws, &get_kernels()));
        }
    }

    REQUIRE(tree_ws.heap_allocations() == init_tree_allocs);
    REQUIRE(scr_ws.heap_allocations() == init_scr_allocs);
}

void test_wave_b2c_r2_u5() {
    using namespace serval;
    using namespace serval::poly;
    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
        IsaLevel::Neon,
    };
    std::vector<IsaLevel> active_isas;
    for (IsaLevel isa : all_isas) {
        if (isa_supported(isa)) {
            active_isas.push_back(isa);
        }
    }
    REQUIRE(!active_isas.empty());

    // 1. O(d^2) novel-basis synthetic division leaf matrix oracle across GF8 / GF16 / GF32.
    verify_synth_div_leaf_matrices_t<uint8_t>(16u, 5u);
    verify_synth_div_leaf_matrices_t<uint16_t>(256u, 137u);
    verify_synth_div_leaf_matrices_t<uint32_t>(0xFFFFF000u, 37u);

    // 2. Streaming Radix-4 merge & adjoint eval: exact freq_pool sizing (k_s = 33 -> 416),
    //    7-ISA + shifted fallback parity, elide_root=true/false, exact 64-offset external
    //    scratch sweeps (k_s = 33, 65), and strict tampered-supernode rejection.
    verify_r4_tier_parity_and_tamper_t<uint8_t>(
        Tier::Tier8, active_isas, {17u, 18u, 19u, 32u, 33u, 64u, 65u, 128u}, 128u, 1u);
    verify_r4_tier_parity_and_tamper_t<uint16_t>(
        Tier::Tier16, active_isas, {17u, 18u, 19u, 32u, 33u, 64u, 65u, 128u, 129u, 256u, 257u}, 1024u, 17u);
    verify_r4_tier_parity_and_tamper_t<uint32_t>(
        Tier::Tier32, active_isas, {17u, 18u, 19u, 32u, 33u, 64u, 65u, 128u, 129u, 256u, 257u}, 0xFFFF0000u, 29u);

    REQUIRE(!has_forced_isa());
    REQUIRE(get_kernels().isa == active_isa());
    std::printf("[PASS] Wave B-2C R2-U5: O(d^2) synth-div leaves, Radix-4 merge/eval (%zu ISAs + shifted fallback), "
                "k_s={33,65,129} exact WS & tampered-supernode guards\n",
                active_isas.size());
}

// ============================================================================
// Wave B-3A: W1 (GF(2^32) -> GF(2^16) Decoupled SIMD 1D FFT/IFFT + 16 KiB
// Cantor 2D Decomposition) & W5+ (Unconditional Internal-Node Z_K J_K
// Cancellation in Sparse Payload & Scalar Adjoint Evaluation)
// ============================================================================
template <typename T>
void verify_w5_payload_eval_tier_t(serval::Tier tier,
                                   const std::vector<serval::IsaLevel>& active_isas,
                                   const std::vector<uint32_t>& ks_list,
                                   uint32_t coord_base,
                                   uint32_t coord_step) {
    using namespace serval;
    using namespace serval::poly;
    constexpr size_t kPlanes = sizeof(T);
    constexpr uint32_t kMaxDom = std::is_same_v<T, uint8_t> ? 256u : 65536u;
    constexpr size_t kNBytes = 19u;
    constexpr size_t kStride = kNBytes + 7u;

    SplitMix64 rng(0xB3A50000ull ^ static_cast<uint64_t>(kPlanes));
    Workspace tree_ws(8u << 20u);
    Workspace scr_ws(8u << 20u);
    const size_t init_tree_allocs = tree_ws.heap_allocations();
    const size_t init_scr_allocs = scr_ws.heap_allocations();

    for (uint32_t ks : ks_list) {
        const uint32_t S_root = next_pow2(ks);
        std::vector<T> roots(ks);
        for (uint32_t i = 0u; i < ks; ++i) {
            const uint32_t cid = coord_base + i * coord_step;
            roots[i] = TestField<T>::omega(cid);
        }

        tree_ws.reset();
        SubproductTree<T> st{};
        SparsePayloadTree<T> spt{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(build_subproduct_tree_gf8(roots.data(), ks, st, tree_ws));
            REQUIRE(build_sparse_payload_tree_from_tree_gf8(st, spt, tree_ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(build_subproduct_tree_gf16(roots.data(), ks, st, tree_ws));
            REQUIRE(build_sparse_payload_tree_from_tree_gf16(st, spt, tree_ws));
        } else {
            REQUIRE(build_subproduct_tree_gf32(roots.data(), ks, st, tree_ws));
            REQUIRE(build_sparse_payload_tree_from_tree_gf32(st, spt, tree_ws));
        }

        std::vector<uint32_t> domains = {S_root};
        if (S_root * 2u <= kMaxDom && S_root * 2u <= coord_base) {
            domains.push_back(S_root * 2u);
        }
        if (S_root * 4u <= kMaxDom && S_root * 4u <= coord_base) {
            domains.push_back(S_root * 4u);
        }

        for (uint32_t T_dom : domains) {
            Workspace::Scope sc_scope(tree_ws);
            SparseEvalScales<T> scales{};
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(build_sparse_eval_scales_gf8(spt, T_dom, scales, tree_ws));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                REQUIRE(build_sparse_eval_scales_gf16(spt, T_dom, scales, tree_ws));
            } else {
                REQUIRE(build_sparse_eval_scales_gf32(spt, T_dom, scales, tree_ws));
            }

            // Random degree < T_dom novel-basis polynomial across kNBytes columns.
            std::vector<uint8_t> poly_planes(kPlanes * T_dom * kStride, 0xCCu);
            for (size_t p = 0u; p < kPlanes; ++p) {
                for (uint32_t r = 0u; r < T_dom; ++r) {
                    for (size_t c = 0u; c < kNBytes; ++c) {
                        poly_planes[(p * T_dom + r) * kStride + c] = rng.next_u8();
                    }
                }
            }

            // Compute exact brute-force oracle P(roots[k]) for every column c in [0, kNBytes).
            std::vector<uint8_t> oracle(kPlanes * ks * kNBytes, 0u);
            std::vector<T> col_poly(T_dom);
            for (size_t c = 0u; c < kNBytes; ++c) {
                for (uint32_t r = 0u; r < T_dom; ++r) {
                    T val = T{0};
                    for (size_t p = 0u; p < kPlanes; ++p) {
                        val = static_cast<T>(
                            val | (static_cast<T>(poly_planes[(p * T_dom + r) * kStride + c]) << (8u * p)));
                    }
                    col_poly[r] = val;
                }
                for (uint32_t k = 0u; k < ks; ++k) {
                    T ev = T{0};
                    if constexpr (std::is_same_v<T, uint8_t>) {
                        ev = eval_novel_single_gf8(col_poly.data(), T_dom, roots[k]);
                    } else if constexpr (std::is_same_v<T, uint16_t>) {
                        ev = eval_novel_single_gf16(col_poly.data(), T_dom, roots[k]);
                    } else {
                        ev = eval_novel_single_gf32(col_poly.data(), T_dom, roots[k]);
                    }
                    for (size_t p = 0u; p < kPlanes; ++p) {
                        oracle[(p * ks + k) * kNBytes + c] = static_cast<uint8_t>((ev >> (8u * p)) & 0xFFu);
                    }
                }
            }

            // Precompute evaluation-domain version (input_is_evals == true) too.
            std::vector<uint8_t> eval_planes = poly_planes;
            for (size_t c = 0u; c < kNBytes; ++c) {
                for (uint32_t r = 0u; r < T_dom; ++r) {
                    T val = T{0};
                    for (size_t p = 0u; p < kPlanes; ++p) {
                        val = static_cast<T>(
                            val | (static_cast<T>(poly_planes[(p * T_dom + r) * kStride + c]) << (8u * p)));
                    }
                    col_poly[r] = val;
                }
                if (T_dom > 1u) {
                    if constexpr (std::is_same_v<T, uint8_t>) {
                        lch_fft_scalar_gf8(col_poly.data(), T_dom, uint8_t{0u});
                    } else if constexpr (std::is_same_v<T, uint16_t>) {
                        lch_fft_scalar_gf16(col_poly.data(), T_dom, uint16_t{0u});
                    } else {
                        lch_fft_scalar_gf32(col_poly.data(), T_dom, uint32_t{0u});
                    }
                }
                for (uint32_t r = 0u; r < T_dom; ++r) {
                    for (size_t p = 0u; p < kPlanes; ++p) {
                        eval_planes[(p * T_dom + r) * kStride + c] =
                            static_cast<uint8_t>((col_poly[r] >> (8u * p)) & 0xFFu);
                    }
                }
            }

            auto run_eval_check = [&](const std::vector<uint8_t>& in_planes,
                                      bool input_is_evals,
                                      const kernels::KernelTable* kt,
                                      Workspace& ws_use) {
                std::vector<uint8_t> out_buf(kPlanes * ks * kNBytes, 0x55u);
                std::vector<uint8_t*> rp[4];
                for (size_t p = 0u; p < kPlanes; ++p) {
                    rp[p].resize(ks);
                    for (uint32_t k = 0u; k < ks; ++k) {
                        rp[p][k] = out_buf.data() + (p * ks + k) * kNBytes;
                    }
                }
                bool ok = false;
                if constexpr (std::is_same_v<T, uint8_t>) {
                    ok = eval_sparse_payload_slab_gf8(
                        spt, scales, in_planes.data(), kStride, input_is_evals,
                        rp[0].data(), 0u, kNBytes, ws_use, kt);
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    const auto cs = kernels::make_const_slab2(
                        in_planes.data(), in_planes.data() + T_dom * kStride, kStride);
                    const auto er = kernels::make_plane_rows2(rp[0].data(), rp[1].data());
                    ok = eval_sparse_payload_slab_gf16(
                        spt, scales, cs, input_is_evals, er, 0u, kNBytes, ws_use, kt);
                } else {
                    const auto cs = kernels::make_const_slab4(
                        in_planes.data(), in_planes.data() + T_dom * kStride,
                        in_planes.data() + 2u * T_dom * kStride,
                        in_planes.data() + 3u * T_dom * kStride, kStride);
                    const auto er = kernels::make_plane_rows4(
                        rp[0].data(), rp[1].data(), rp[2].data(), rp[3].data());
                    ok = eval_sparse_payload_slab_gf32(
                        spt, scales, cs, input_is_evals, er, 0u, kNBytes, ws_use, kt);
                }
                REQUIRE(ok);
                REQUIRE(out_buf == oracle);
            };

            // Verify across all active host ISAs (both input_is_evals=false and true) + kt==nullptr.
            for (IsaLevel isa : active_isas) {
                ScopedIsaOverride guard(isa);
                REQUIRE(get_kernels().isa == isa);
                scr_ws.reset();
                run_eval_check(poly_planes, false, &get_kernels(), scr_ws);
                scr_ws.reset();
                run_eval_check(eval_planes, true, &get_kernels(), scr_ws);
            }
            scr_ws.reset();
            run_eval_check(poly_planes, false, nullptr, scr_ws);
            scr_ws.reset();
            run_eval_check(eval_planes, true, nullptr, scr_ws);

            // Exact-capacity external workspace + 0xA5 guard sentinel check (0 scratch growth!).
            if (ks == 33u || ks == 65u || ks == 129u) {
                const size_t req_eval = sparse_payload_eval_scratch_bytes(tier, T_dom, ks, kNBytes);
                constexpr size_t kGuard = 64u;
                std::vector<uint8_t> raw(req_eval + 2u * kGuard, 0xA5u);
                Workspace ext_ws = Workspace::from_external(raw.data() + kGuard, req_eval);
                run_eval_check(poly_planes, false, &get_kernels(), ext_ws);
                REQUIRE(ext_ws.used() == 0u);
                for (size_t g = 0u; g < kGuard; ++g) {
                    REQUIRE(raw[g] == 0xA5u);
                    REQUIRE(raw[kGuard + req_eval + g] == 0xA5u);
                }
            }
        }

        // Tampered-tree & bounds rejection checks for W5+ UnreversedDomain slicing.
        if (ks == 33u || ks == 65u) {
            Workspace::Scope tamp_scope(tree_ws);
            SparseEvalScales<T> scales{};
            const uint32_t T_dom = S_root;
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(build_sparse_eval_scales_gf8(spt, T_dom, scales, tree_ws));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                REQUIRE(build_sparse_eval_scales_gf16(spt, T_dom, scales, tree_ws));
            } else {
                REQUIRE(build_sparse_eval_scales_gf32(spt, T_dom, scales, tree_ws));
            }
            std::vector<uint8_t> in_planes(kPlanes * T_dom * kNBytes, 0x11u);
            std::vector<uint8_t> out_buf(kPlanes * ks * kNBytes, 0x00u);
            std::vector<uint8_t*> rp[4];
            for (size_t p = 0u; p < kPlanes; ++p) {
                rp[p].resize(ks);
                for (uint32_t k = 0u; k < ks; ++k) {
                    rp[p][k] = out_buf.data() + (p * ks + k) * kNBytes;
                }
            }
            auto call_eval = [&](const SparsePayloadTree<T>& t_use, const SparseEvalScales<T>& s_use) {
                scr_ws.reset();
                if constexpr (std::is_same_v<T, uint8_t>) {
                    return eval_sparse_payload_slab_gf8(
                        t_use, s_use, in_planes.data(), kNBytes, false,
                        rp[0].data(), 0u, kNBytes, scr_ws, &get_kernels());
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    const auto cs = kernels::make_const_slab2(
                        in_planes.data(), in_planes.data() + T_dom * kNBytes, kNBytes);
                    const auto er = kernels::make_plane_rows2(rp[0].data(), rp[1].data());
                    return eval_sparse_payload_slab_gf16(
                        t_use, s_use, cs, false, er, 0u, kNBytes, scr_ws, &get_kernels());
                } else {
                    const auto cs = kernels::make_const_slab4(
                        in_planes.data(), in_planes.data() + T_dom * kNBytes,
                        in_planes.data() + 2u * T_dom * kNBytes,
                        in_planes.data() + 3u * T_dom * kNBytes, kNBytes);
                    const auto er = kernels::make_plane_rows4(
                        rp[0].data(), rp[1].data(), rp[2].data(), rp[3].data());
                    return eval_sparse_payload_slab_gf32(
                        t_use, s_use, cs, false, er, 0u, kNBytes, scr_ws, &get_kernels());
                }
            };

            // (a) Tampered scales.T_domain < next_pow2(k_s) (keep_root > T_domain must reject without underflow!).
            SparseEvalScales<T> bad_scales = scales;
            bad_scales.T_domain = S_root >> 1u;
            REQUIRE(!call_eval(spt, bad_scales));

            // (b) Tampered internal grandchild: left_child != kNoChild but right_child == kNoChild.
            const uint32_t lc0 = spt.scalar_tree.left_child[0];
            REQUIRE(lc0 != SubproductTree<T>::kNoChild);
            const uint32_t c0 = spt.scalar_tree.left_child[lc0];
            REQUIRE(c0 != SubproductTree<T>::kNoChild);
            if (spt.scalar_tree.left_child[c0] != SubproductTree<T>::kNoChild) {
                const uint32_t saved_rc = spt.scalar_tree.right_child[c0];
                spt.scalar_tree.right_child[c0] = SubproductTree<T>::kNoChild;
                REQUIRE(!call_eval(spt, scales));
                spt.scalar_tree.right_child[c0] = saved_rc;
                REQUIRE(call_eval(spt, scales));

                // (c) Tampered node_fft_size[c0] mismatch on UnreversedDomain internal grandchild.
                const uint32_t saved_sz = spt.node_fft_size[c0];
                spt.node_fft_size[c0] = saved_sz >> 1u;
                REQUIRE(!call_eval(spt, scales));
                spt.node_fft_size[c0] = saved_sz;
                REQUIRE(call_eval(spt, scales));
            }
        }
    }

    REQUIRE(tree_ws.heap_allocations() == init_tree_allocs);
    REQUIRE(scr_ws.heap_allocations() == init_scr_allocs);
}

void test_wave_b3a_w1_w5() {
    using namespace serval;
    using namespace serval::poly;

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
    std::vector<IsaLevel> active_isas;
    for (IsaLevel isa : all_isas) {
        if (isa_supported(isa)) {
            active_isas.push_back(isa);
        }
    }
    REQUIRE(!active_isas.empty() && active_isas[0] == IsaLevel::Scalar);

    SplitMix64 rng(0xB3A12026B3A52026ull);

    // 1. W1: Direct GF(2^32) 1D LCH-FFT / IFFT & lch_fft_scalar_gf32_from_gf16 differential parity
    //    strictly against forced-Scalar oracle across size = 1..65536 (incl. all 4 Cantor 2D sizes
    //    8192/16384/32768/65536), GF16 & full-32 shifts, hi16==0 fastpath, single nonzero hi16 in
    //    final element (tile 15), and poisoned-out32 0xDEADBEEF zero-extension + no-op guards.
    {
        const uint32_t sizes[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 256u, 512u, 1024u, 4096u, 8192u, 16384u, 32768u, 65536u};
        const uint32_t shifts[] = {0u, 1u, 0x1234u, 0xFFFFu, 0x10000u, 0x80010001u};

        // Pre-generate max-size random buffers once so the sweep stays fast under ASan.
        std::vector<uint32_t> full_orig(65536u);
        std::vector<uint32_t> lo_only_orig(65536u);
        std::vector<uint16_t> in16_orig(65536u);
        for (uint32_t i = 0u; i < 65536u; ++i) {
            full_orig[i] = rng.next_u32();
            const uint16_t lo = rng.next_u16();
            lo_only_orig[i] = static_cast<uint32_t>(lo);
            in16_orig[i] = lo;
        }

        for (uint32_t n : sizes) {
            for (uint32_t sh : shifts) {
                // Keep large sizes fast on non-decoupled shifts while exhaustively checking all GF16 shifts.
                if (n >= 16384u && (sh == 1u || sh == 0x80010001u)) {
                    continue;
                }
                // Pattern 0: full 32-bit; Pattern 1: hi16 == 0 everywhere;
                // Pattern 2 (Astra #1180): hi16 == 0 everywhere EXCEPT single nonzero hi16 at n - 1!
                for (int pat = 0; pat < 3; ++pat) {
                    if (pat == 2 && n < 16u) {
                        continue;
                    }
                    std::vector<uint32_t> input(n);
                    if (pat == 0) {
                        std::memcpy(input.data(), full_orig.data(), static_cast<size_t>(n) * sizeof(uint32_t));
                    } else {
                        std::memcpy(input.data(), lo_only_orig.data(), static_cast<size_t>(n) * sizeof(uint32_t));
                        if (pat == 2) {
                            input[n - 1u] |= (uint32_t{0xA55Au} << 16u);
                        }
                    }

                    std::vector<uint32_t> ref_fft = input;
                    std::vector<uint32_t> ref_ifft = input;
                    {
                        ScopedIsaOverride guard(IsaLevel::Scalar);
                        REQUIRE(get_kernels().isa == IsaLevel::Scalar);
                        lch_fft_scalar_gf32(ref_fft.data(), n, sh);
                        lch_ifft_scalar_gf32(ref_ifft.data(), n, sh);
                    }
                    for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                        ScopedIsaOverride guard(active_isas[idx]);
                        REQUIRE(get_kernels().isa == active_isas[idx]);
                        std::vector<uint32_t> got_fft = input;
                        std::vector<uint32_t> got_ifft = input;
                        lch_fft_scalar_gf32(got_fft.data(), n, sh);
                        lch_ifft_scalar_gf32(got_ifft.data(), n, sh);
                        REQUIRE(got_fft == ref_fft);
                        REQUIRE(got_ifft == ref_ifft);
                        // Round-trip FFT -> IFFT == input
                        if (n > 1u) {
                            lch_ifft_scalar_gf32(got_fft.data(), n, sh);
                            REQUIRE(got_fft == input);
                        }
                    }
                }

                // lch_fft_scalar_gf32_from_gf16 into poisoned 0xDEADBEEF out32 (Carbon #1174 #1).
                std::vector<uint32_t> ref_from16(n, 0xDEADBEEFu);
                {
                    ScopedIsaOverride guard(IsaLevel::Scalar);
                    REQUIRE(get_kernels().isa == IsaLevel::Scalar);
                    lch_fft_scalar_gf32_from_gf16(in16_orig.data(), ref_from16.data(), n, sh);
                }
                for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                    ScopedIsaOverride guard(active_isas[idx]);
                    REQUIRE(get_kernels().isa == active_isas[idx]);
                    std::vector<uint32_t> got_from16(n, 0xDEADBEEFu);
                    lch_fft_scalar_gf32_from_gf16(in16_orig.data(), got_from16.data(), n, sh);
                    REQUIRE(got_from16 == ref_from16);
                    if ((sh >> 16u) == 0u && n <= 65536u) {
                        for (uint32_t i = 0u; i < n; ++i) {
                            REQUIRE((got_from16[i] >> 16u) == 0u);
                        }
                    }
                }
            }
        }

        // Invalid-argument no-op guards on lch_fft_scalar_gf32_from_gf16 (Astra #1180 #1).
        std::vector<uint32_t> sentinel(32u, 0xCAFEBABEu);
        lch_fft_scalar_gf32_from_gf16(nullptr, sentinel.data(), 16u, 0u);
        lch_fft_scalar_gf32_from_gf16(in16_orig.data(), nullptr, 16u, 0u);
        lch_fft_scalar_gf32_from_gf16(in16_orig.data(), sentinel.data(), 0u, 0u);
        lch_fft_scalar_gf32_from_gf16(in16_orig.data(), sentinel.data(), 12u, 0u);
        lch_fft_scalar_gf32_from_gf16(in16_orig.data(), sentinel.data(), uint32_t{1u} << 25u, 0u);
        for (uint32_t v : sentinel) {
            REQUIRE(v == 0xCAFEBABEu);
        }
    }

    // 2. W5+ Scalar Adjoint Eval (eval_multipoint_with_tree & eval_derivative_at_roots):
    //    covers sigma == 0 (elided root) AND sigma != 0 (non-elided internal root UnreversedDomain!),
    //    plus Astra #1180 P1-1's 17-root tree (8-root left leaf, 9-root internal right) & 2-root leaf (0, 1).
    {
        Workspace ws(16u << 20u);
        const uint32_t counts[] = {1u, 2u, 7u, 8u, 9u, 17u, 18u, 31u, 32u, 33u, 63u, 64u, 65u, 100u, 129u, 257u};

        // Explicit Astra #1180 P1-1 2-root leaf (0, 1) and 17-root mixed leaf/internal tree across GF16 & GF32.
        auto verify_scalar_adjoint_gf32 = [&](const std::vector<uint32_t>& roots, bool include_zero_domain) {
            const uint32_t n = static_cast<uint32_t>(roots.size());
            ws.reset();
            SubproductTree<uint32_t> tree{};
            REQUIRE(build_subproduct_tree_gf32(roots.data(), n, tree, ws));

            // Random polynomial of degree n + 5 (exercises mod-reduction + adjoint eval!).
            const size_t plen = static_cast<size_t>(n) + 5u;
            std::vector<uint32_t> poly(plen);
            for (size_t i = 0u; i < plen; ++i) {
                poly[i] = rng.next_u32();
            }
            std::vector<uint32_t> oracle(n);
            for (uint32_t i = 0u; i < n; ++i) {
                oracle[i] = eval_novel_single_gf32(poly.data(), plen, roots[i]);
            }

            // Brute-force derivative oracle A'(r_i) = prod_{j != i} (r_i ^ r_j).
            std::vector<uint32_t> deriv_oracle(n, 1u);
            for (uint32_t i = 0u; i < n; ++i) {
                uint32_t acc = 1u;
                for (uint32_t j = 0u; j < n; ++j) {
                    if (i != j) {
                        acc = gf32_mul_log(acc, roots[i] ^ roots[j]);
                    }
                }
                deriv_oracle[i] = acc;
            }

            for (IsaLevel isa : active_isas) {
                ScopedIsaOverride guard(isa);
                REQUIRE(get_kernels().isa == isa);
                Workspace::Scope s(ws);
                std::vector<uint32_t> got(n), dgot(n);
                REQUIRE(eval_multipoint_with_tree_gf32(poly.data(), plen, tree, got.data(), ws));
                REQUIRE(got == oracle);
                REQUIRE(eval_derivative_at_roots_gf32(tree, dgot.data(), ws));
                REQUIRE(dgot == deriv_oracle);
            }
            (void)include_zero_domain;
        };

        // 2-root leaf with roots {0, 1} (exact Astra #1180 P1-1 witness!).
        verify_scalar_adjoint_gf32({0u, 1u}, true);
        for (uint32_t n : counts) {
            // (a) Roots disjoint from V_{S0} -> triggers sigma == 0 elide_root = true!
            std::vector<uint32_t> r_sigma0(n);
            for (uint32_t i = 0u; i < n; ++i) {
                r_sigma0[i] = omega32(1000000u + i * 19u);
            }
            verify_scalar_adjoint_gf32(r_sigma0, false);

            // (b) Roots inside V_{S0} (e.g. starting at 0) -> forces sigma != 0 (UnreversedDomain root!).
            std::vector<uint32_t> r_sigmanz(n);
            for (uint32_t i = 0u; i < n; ++i) {
                r_sigmanz[i] = omega32(i);
            }
            verify_scalar_adjoint_gf32(r_sigmanz, true);
        }

        // Also GF(2^16) sigma != 0 & sigma == 0 across {2, 9, 17, 33, 65, 129}.
        for (uint32_t n : {2u, 9u, 17u, 33u, 65u, 129u}) {
            for (uint32_t base : {0u, 2048u}) {
                std::vector<uint16_t> roots16(n);
                for (uint32_t i = 0u; i < n; ++i) {
                    roots16[i] = omega16(static_cast<uint16_t>(base + i));
                }
                ws.reset();
                SubproductTree<uint16_t> tree16{};
                REQUIRE(build_subproduct_tree_gf16(roots16.data(), n, tree16, ws));
                std::vector<uint16_t> poly16(n + 3u);
                for (auto& v : poly16) v = rng.next_u16();
                std::vector<uint16_t> oracle16(n);
                for (uint32_t i = 0u; i < n; ++i) {
                    oracle16[i] = eval_novel_single_gf16(poly16.data(), poly16.size(), roots16[i]);
                }
                for (IsaLevel isa : active_isas) {
                    ScopedIsaOverride guard(isa);
                    Workspace::Scope s(ws);
                    std::vector<uint16_t> got16(n);
                    REQUIRE(eval_multipoint_with_tree_gf16(poly16.data(), poly16.size(), tree16, got16.data(), ws));
                    REQUIRE(got16 == oracle16);
                }
            }
        }

        // Tampered SubproductTree guard: non-monic node_poly[d] != 1 and corrupted d == 1 child.
        {
            std::vector<uint32_t> roots(33u);
            for (uint32_t i = 0u; i < 33u; ++i) roots[i] = omega32(500000u + i * 11u);
            ws.reset();
            SubproductTree<uint32_t> tree{};
            REQUIRE(build_subproduct_tree_gf32(roots.data(), 33u, tree, ws));
            std::vector<uint32_t> poly(40u, 0x12345678u);
            std::vector<uint32_t> out(33u);
            const uint32_t lc0 = tree.left_child[0];
            REQUIRE(lc0 != SubproductTree<uint32_t>::kNoChild);
            const uint32_t d_lc = tree.node_end[lc0] - tree.node_begin[lc0];
            uint32_t* p_lc = tree.poly_pool + tree.poly_offset[lc0];
            p_lc[d_lc] = 0u;
            REQUIRE(!eval_multipoint_with_tree_gf32(poly.data(), poly.size(), tree, out.data(), ws));
            p_lc[d_lc] = 1u;
            REQUIRE(eval_multipoint_with_tree_gf32(poly.data(), poly.size(), tree, out.data(), ws));
        }
    }

    // 3. W5+ Payload Transposed Eval across GF(2^8), GF(2^16), GF(2^32):
    //    pow2 & non-pow2 k_s, T_domain in {S_root, 2*S_root, 4*S_root}, 7 ISAs + kt==nullptr,
    //    exact-WS sentinel checks, and tampered-tree UnreversedDomain guards.
    verify_w5_payload_eval_tier_t<uint8_t>(
        Tier::Tier8, active_isas, {1u, 2u, 7u, 8u, 9u, 17u, 18u, 19u, 31u, 32u, 33u, 63u, 64u, 65u, 100u, 128u},
        128u, 1u);
    verify_w5_payload_eval_tier_t<uint16_t>(
        Tier::Tier16, active_isas,
        {1u, 2u, 7u, 8u, 9u, 17u, 18u, 19u, 31u, 32u, 33u, 63u, 64u, 65u, 100u, 127u, 128u, 129u, 253u, 256u, 257u},
        2048u, 17u);
    verify_w5_payload_eval_tier_t<uint32_t>(
        Tier::Tier32, active_isas,
        {1u, 2u, 7u, 8u, 9u, 17u, 18u, 19u, 31u, 32u, 33u, 63u, 64u, 65u, 100u, 127u, 128u, 129u, 253u, 256u, 257u},
        0xFFFF0000u, 29u);

    REQUIRE(!has_forced_isa());
    REQUIRE(get_kernels().isa == active_isa());
    std::printf("[PASS] Wave B-3A W1 + W5+: GF32->GF16 decoupled 1D/2D Cantor FFT/IFFT (size=1..65536, %zu ISAs) & "
                "unconditional Z_K J_K cancellation (pow2/non-pow2, T=1x/2x/4x, sigma!=0, tampered guards)\n",
                active_isas.size());
}

// ============================================================================
// 11. Wave C-2.5 Track W-2: [W2-S2] 2D Cantor, [W2-S1a/S1b] Fused Tree & Eval,
//     [W2-P1/P2/P3] Payload Merges, [W2-MT] Parallel Helpers & P0-1/P0-3/P1-2/P1-4 Guards
// ============================================================================

void test_wave_c25_w2() {
    using namespace serval;
    using namespace serval::poly;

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
    std::vector<IsaLevel> active_isas;
    for (IsaLevel isa : all_isas) {
        if (isa_supported(isa)) {
            active_isas.push_back(isa);
        }
    }
    REQUIRE(!active_isas.empty());

    SplitMix64 rng(0xC252026Bull);

    // 1. [W2-S2] 2D Cantor planar GF(2^16) & GF(2^32) scalar FFT/IFFT across ALL host ISAs
    //    (covers low-shift non-GFNI AND high/mixed-shift GF(2^32) across size 16..65536).
    {
        for (uint32_t sz : {16u, 128u, 256u, 512u, 1024u, 4096u, 16384u, 65536u}) {
            std::vector<uint16_t> orig16(sz);
            for (uint32_t i = 0u; i < sz; ++i) {
                orig16[i] = rng.next_u16();
            }
            for (uint16_t sh : {uint16_t{0u}, uint16_t{0x5A3Cu}}) {
                std::vector<uint16_t> ref_f = orig16;
                {
                    ScopedIsaOverride guard(IsaLevel::Scalar);
                    lch_fft_scalar_gf16(ref_f.data(), sz, sh);
                }
                for (IsaLevel isa : active_isas) {
                    ScopedIsaOverride guard(isa);
                    std::vector<uint16_t> got = orig16;
                    lch_fft_scalar_gf16(got.data(), sz, sh);
                    REQUIRE(got == ref_f);
                    lch_ifft_scalar_gf16(got.data(), sz, sh);
                    REQUIRE(got == orig16);
                }
            }
        }

        const uint32_t shifts32[] = {0u, 0x0000A53Cu, 0x12340000u, 0xDEAD5678u};
        for (uint32_t sz : {16u, 128u, 256u, 512u, 1024u, 4096u, 16384u, 32768u, 65536u}) {
            std::vector<uint32_t> orig32(sz);
            for (uint32_t i = 0u; i < sz; ++i) {
                orig32[i] = rng.next_u32();
            }
            for (uint32_t sh : shifts32) {
                std::vector<uint32_t> ref_f = orig32;
                {
                    ScopedIsaOverride guard(IsaLevel::Scalar);
                    lch_fft_scalar_gf32(ref_f.data(), sz, sh);
                }
                for (IsaLevel isa : active_isas) {
                    ScopedIsaOverride guard(isa);
                    std::vector<uint32_t> got = orig32;
                    lch_fft_scalar_gf32(got.data(), sz, sh);
                    REQUIRE(got == ref_f);
                    lch_ifft_scalar_gf32(got.data(), sz, sh);
                    REQUIRE(got == orig32);
                }
            }
        }
    }

    // 2. [W2-S1a] + [W2-S1b] Fused tree & simultaneous deriv/cross eval on 0xA5-poisoned WS
    //    across leaf, binary, R4 (d_l <= 24 and d_l > 24), pow2, non-pow2, and odd-K lengths.
    {
        for (uint32_t k_s : {0u, 1u, 2u, 7u, 8u, 9u, 16u, 17u, 32u, 33u, 49u, 64u, 65u, 129u, 256u, 513u}) {
            std::vector<uint32_t> coords(k_s);
            for (uint32_t i = 0u; i < k_s; ++i) {
                coords[i] = (i < (k_s / 3u)) ? (i * 7u + 1u) : (0x10000000u + i * 7919u);
            }
            const size_t tree_ws_bytes = sparse_payload_tree_workspace_bytes(Tier::Tier32, k_s) + 4096u;
            std::vector<uint8_t> raw_ref(tree_ws_bytes, 0xA5u);
            std::vector<uint8_t> raw_fus(tree_ws_bytes, 0xA5u);
            Workspace ws_ref = Workspace::from_external(raw_ref.data(), raw_ref.size());
            Workspace ws_fus = Workspace::from_external(raw_fus.data(), raw_fus.size());

            SparsePayloadTree<uint32_t> t_ref{};
            SparsePayloadTree<uint32_t> t_fus{};
            REQUIRE(build_sparse_payload_tree_gf32(coords.data(), k_s, t_ref, ws_ref));
            REQUIRE(build_sparse_payload_tree_gf32_fused(coords.data(), k_s, t_fus, ws_fus));
            REQUIRE(t_ref.valid() && t_fus.valid());
            REQUIRE(!t_ref.absorbed_r4_polys_omitted);
            REQUIRE(t_fus.absorbed_r4_polys_omitted == (k_s >= 18u));
            REQUIRE(t_fus.A_sp_len() == t_ref.A_sp_len());
            for (size_t i = 0u; i < t_ref.A_sp_len(); ++i) {
                REQUIRE(t_fus.A_sp_poly()[i] == t_ref.A_sp_poly()[i]);
            }
            REQUIRE(t_fus.freq_pool_elems == t_ref.freq_pool_elems);
            for (size_t i = 0u; i < t_ref.freq_pool_elems; ++i) {
                REQUIRE(t_fus.freq_pool[i] == t_ref.freq_pool[i]);
            }
            REQUIRE(t_fus.leaf_mat_pool_elems == t_ref.leaf_mat_pool_elems);
            for (size_t i = 0u; i < t_ref.leaf_mat_pool_elems; ++i) {
                REQUIRE(t_fus.leaf_mat_pool[i] == t_ref.leaf_mat_pool[i]);
            }

            if (k_s == 0u) {
                continue;
            }
            // Test other_len in {0, deg, deg + 1, deg + 2 (odd-K poly_rem_novel)}!
            const size_t lens[] = {0u, static_cast<size_t>(k_s), static_cast<size_t>(k_s) + 1u,
                                   static_cast<size_t>(k_s) + 2u};
            const size_t eval_ws_bytes =
                multipoint_eval_workspace_bytes(Tier::Tier32, k_s, static_cast<size_t>(k_s) + 2u) +
                65536u;
            std::vector<uint8_t> raw_eval(eval_ws_bytes, 0xA5u);
            Workspace ws_eval = Workspace::from_external(raw_eval.data(), raw_eval.size());

            std::vector<uint32_t> ref_d(k_s), ref_c(k_s), got_d(k_s), got_c(k_s);
            {
                Workspace::Scope sc(ws_eval);
                REQUIRE(eval_derivative_at_roots_gf32(t_ref.scalar_tree, ref_d.data(), ws_eval));
            }
            for (size_t olen : lens) {
                std::vector<uint32_t> other(olen);
                for (size_t i = 0u; i < olen; ++i) {
                    other[i] = rng.next_u32();
                }
                if (olen > 0u) {
                    other[olen - 1u] = 1u;
                }
                {
                    Workspace::Scope sc(ws_eval);
                    if (olen == 0u) {
                        std::fill(ref_c.begin(), ref_c.end(), 0u);
                    } else {
                        REQUIRE(eval_multipoint_with_tree_gf32(other.data(), olen, t_ref.scalar_tree,
                                                               ref_c.data(), ws_eval));
                    }
                }
                // Test on BOTH fused and standard trees!
                {
                    Workspace::Scope sc(ws_eval);
                    std::fill(got_d.begin(), got_d.end(), 0xA5A5A5A5u);
                    std::fill(got_c.begin(), got_c.end(), 0xA5A5A5A5u);
                    REQUIRE(eval_deriv_and_cross_with_sparse_tree_gf32(
                        t_fus, olen ? other.data() : nullptr, olen, got_d.data(), got_c.data(),
                        ws_eval));
                    REQUIRE(got_d == ref_d);
                    REQUIRE(got_c == ref_c);
                }
                {
                    Workspace::Scope sc(ws_eval);
                    std::fill(got_d.begin(), got_d.end(), 0x5A5A5A5Au);
                    std::fill(got_c.begin(), got_c.end(), 0x5A5A5A5Au);
                    REQUIRE(eval_deriv_and_cross_with_sparse_tree_gf32(
                        t_ref, olen ? other.data() : nullptr, olen, got_d.data(), got_c.data(),
                        ws_eval));
                    REQUIRE(got_d == ref_d);
                    REQUIRE(got_c == ref_c);
                }
            }

            // P0-1 / P0-C1 Universal Generic Consumer Parity on 0xA5-poisoned t_fus.scalar_tree:
            // verify eval_derivative_at_roots, eval_multipoint_with_tree, Bostan limit hook,
            // and build_sparse_payload_tree_from_tree all succeed bit-exact with ZERO tree mutation!
            if (k_s == 32u || k_s == 64u) {
                const std::vector<uint8_t> raw_fus_snap = raw_fus;
                std::vector<uint32_t> other_g(static_cast<size_t>(k_s) + 1u);
                for (uint32_t& v : other_g) v = rng.next_u32();
                std::vector<uint32_t> ref_dg(k_s), ref_cg(k_s), got_dg(k_s), got_cg(k_s);
                {
                    Workspace::Scope sc(ws_eval);
                    REQUIRE(eval_derivative_at_roots_gf32(t_ref.scalar_tree, ref_dg.data(), ws_eval));
                }
                {
                    Workspace::Scope sc(ws_eval);
                    REQUIRE(eval_multipoint_with_tree_gf32(other_g.data(), other_g.size(),
                                                           t_ref.scalar_tree, ref_cg.data(), ws_eval));
                }
                {
                    Workspace::Scope sc(ws_eval);
                    REQUIRE(eval_derivative_at_roots_gf32(t_fus.scalar_tree, got_dg.data(), ws_eval));
                    REQUIRE(got_dg == ref_dg);
                }
                {
                    Workspace::Scope sc(ws_eval);
                    REQUIRE(eval_multipoint_with_tree_gf32(other_g.data(), other_g.size(),
                                                           t_fus.scalar_tree, got_cg.data(), ws_eval));
                    REQUIRE(got_cg == ref_cg);
                }
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                {
                    Workspace::Scope sc(ws_eval);
                    std::fill(got_cg.begin(), got_cg.end(), 0xA5A5A5A5u);
                    REQUIRE(serval::poly::detail::test_eval_multipoint_bostan_limit_gf32(
                        other_g.data(), other_g.size(), t_fus.scalar_tree, got_cg.data(), ws_eval,
                        64u));
                    REQUIRE(got_cg == ref_cg);
                }
#endif
                {
                    Workspace ws_rebuilt(tree_ws_bytes);
                    SparsePayloadTree<uint32_t> t_rebuilt{};
                    REQUIRE(build_sparse_payload_tree_from_tree_gf32(
                        t_fus.scalar_tree, t_rebuilt, ws_rebuilt));
                    REQUIRE(t_rebuilt.valid());
                    REQUIRE(t_rebuilt.absorbed_r4_polys_omitted == t_fus.absorbed_r4_polys_omitted);
                    Workspace::Scope sc(ws_eval);
                    REQUIRE(eval_deriv_and_cross_with_sparse_tree_gf32(
                        t_rebuilt, other_g.data(), other_g.size(), got_dg.data(), got_cg.data(),
                        ws_eval));
                    REQUIRE(got_dg == ref_dg);
                    REQUIRE(got_cg == ref_cg);
                }
                REQUIRE(raw_fus == raw_fus_snap);
            }
        }

        // Exact Astra #1448 P0-1 witness: coords 0..31, P = X_bar_16 = s_4 (P[16] = 1, P[0..15] = 0).
        {
            constexpr uint32_t kN32 = 32u;
            std::vector<uint32_t> c32(kN32);
            for (uint32_t i = 0u; i < kN32; ++i) c32[i] = i;
            const size_t tws32 = sparse_payload_tree_workspace_bytes(Tier::Tier32, kN32) + 4096u;
            std::vector<uint8_t> raw32(tws32, 0xA5u);
            Workspace ws32 = Workspace::from_external(raw32.data(), raw32.size());
            SparsePayloadTree<uint32_t> t32{};
            REQUIRE(build_sparse_payload_tree_gf32_fused(c32.data(), kN32, t32, ws32));
            REQUIRE(t32.absorbed_r4_polys_omitted);
            const std::vector<uint8_t> raw32_snap = raw32;
            std::vector<uint32_t> p_s4(17u, 0u);
            p_s4[16] = 1u;
            std::vector<uint32_t> got32(kN32, 0xDEADu);
            Workspace ws_ev32(multipoint_eval_workspace_bytes(Tier::Tier32, kN32, 17u) + 8192u);
            REQUIRE(eval_multipoint_with_tree_gf32(p_s4.data(), p_s4.size(), t32.scalar_tree,
                                                   got32.data(), ws_ev32));
            for (uint32_t i = 0u; i < kN32; ++i) {
                const uint32_t exp = eval_novel_single_gf32(p_s4.data(), p_s4.size(), omega32(i));
                REQUIRE(got32[i] == exp);
                if (i < 16u) {
                    REQUIRE(got32[i] == 0u);
                }
            }
            REQUIRE(raw32 == raw32_snap);
        }
    }

    // 3. MANDATORY P0-1 Regression: Exact Astra #1368 K=2048 1,024-Coset-Exhaustion Witness!
    //    Left coords = 1024 * j (occupies ALL 1,024 probed cosets -> forces Bostan fallback!),
    //    Right coords = 2^20 + j. Fused tree lives in 0xA5-poisoned workspace (absorbed R4 child
    //    polys hold 0xA5A5A5A5 in interior [1..deg-1] and the 64-bit magic sentinel pair at
    //    (poly[0], poly[deg])) and MUST remain const (unmodified) while producing bit-exact
    //    deriv & cross outputs!
    {
        constexpr uint32_t kHalf = 1024u;
        std::vector<uint32_t> left_coords(kHalf), right_coords(kHalf);
        for (uint32_t j = 0u; j < kHalf; ++j) {
            left_coords[j] = 1024u * j;
            right_coords[j] = (uint32_t{1u} << 20u) + j;
        }
        const size_t tws = sparse_payload_tree_workspace_bytes(Tier::Tier32, kHalf) + 4096u;
        std::vector<uint8_t> raw_l_fus(tws, 0xA5u);
        std::vector<uint8_t> raw_l_ref(tws, 0xA5u);
        std::vector<uint8_t> raw_r(tws, 0xA5u);
        Workspace ws_l_fus = Workspace::from_external(raw_l_fus.data(), raw_l_fus.size());
        Workspace ws_l_ref = Workspace::from_external(raw_l_ref.data(), raw_l_ref.size());
        Workspace ws_r = Workspace::from_external(raw_r.data(), raw_r.size());

        SparsePayloadTree<uint32_t> t_l_fus{}, t_l_ref{}, t_r{};
        REQUIRE(build_sparse_payload_tree_gf32_fused(left_coords.data(), kHalf, t_l_fus, ws_l_fus));
        REQUIRE(build_sparse_payload_tree_gf32(left_coords.data(), kHalf, t_l_ref, ws_l_ref));
        REQUIRE(build_sparse_payload_tree_gf32_fused(right_coords.data(), kHalf, t_r, ws_r));
        REQUIRE(t_l_fus.absorbed_r4_polys_omitted);

        // Snapshot fused tree backing bytes to prove const-safety (ZERO mutation on Bostan fallback!).
        const std::vector<uint8_t> raw_l_fus_snap = raw_l_fus;

        const size_t ews = multipoint_eval_workspace_bytes(Tier::Tier32, kHalf, kHalf + 1u) + 65536u;
        Workspace ws_eval(ews);
        std::vector<uint32_t> ref_d(kHalf), ref_c(kHalf), got_d(kHalf), got_c(kHalf);
        {
            Workspace::Scope sc(ws_eval);
            REQUIRE(eval_derivative_at_roots_gf32(t_l_ref.scalar_tree, ref_d.data(), ws_eval));
        }
        {
            Workspace::Scope sc(ws_eval);
            REQUIRE(eval_multipoint_with_tree_gf32(t_r.A_sp_poly(), t_r.A_sp_len(),
                                                   t_l_ref.scalar_tree, ref_c.data(), ws_eval));
        }
        {
            Workspace::Scope sc(ws_eval);
            REQUIRE(eval_deriv_and_cross_with_sparse_tree_gf32(
                t_l_fus, t_r.A_sp_poly(), t_r.A_sp_len(), got_d.data(), got_c.data(), ws_eval));
        }
        REQUIRE(got_d == ref_d);
        REQUIRE(got_c == ref_c);
        REQUIRE(raw_l_fus == raw_l_fus_snap);

        // P0-1 / P0-C1 generic SubproductTree consumers on coset-exhausted 0xA5-poisoned t_l_fus:
        {
            std::vector<uint32_t> gd2(kHalf, 0xA5u), gc2(kHalf, 0xA5u);
            {
                Workspace::Scope sc(ws_eval);
                REQUIRE(eval_derivative_at_roots_gf32(t_l_fus.scalar_tree, gd2.data(), ws_eval));
                REQUIRE(gd2 == ref_d);
            }
            {
                Workspace::Scope sc(ws_eval);
                REQUIRE(eval_multipoint_with_tree_gf32(t_r.A_sp_poly(), t_r.A_sp_len(),
                                                       t_l_fus.scalar_tree, gc2.data(), ws_eval));
                REQUIRE(gc2 == ref_c);
            }
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            {
                Workspace::Scope sc(ws_eval);
                std::fill(gc2.begin(), gc2.end(), 0xA5u);
                REQUIRE(serval::poly::detail::test_eval_multipoint_bostan_limit_gf32(
                    t_r.A_sp_poly(), t_r.A_sp_len(), t_l_fus.scalar_tree, gc2.data(), ws_eval,
                    64u));
                REQUIRE(gc2 == ref_c);
            }
#endif
            {
                Workspace ws_reb(tws);
                SparsePayloadTree<uint32_t> t_l_reb{};
                REQUIRE(build_sparse_payload_tree_from_tree_gf32(
                    t_l_fus.scalar_tree, t_l_reb, ws_reb));
                REQUIRE(t_l_reb.valid());
                REQUIRE(t_l_reb.absorbed_r4_polys_omitted);
                Workspace::Scope sc(ws_eval);
                REQUIRE(eval_deriv_and_cross_with_sparse_tree_gf32(
                    t_l_reb, t_r.A_sp_poly(), t_r.A_sp_len(), gd2.data(), gc2.data(), ws_eval));
                REQUIRE(gd2 == ref_d);
                REQUIRE(gc2 == ref_c);
            }
            REQUIRE(raw_l_fus == raw_l_fus_snap);
        }

        // Also verify eval_deriv_and_cross_two_trees_gf32_par handles coset exhaustion cleanly!
        {
            Workspace ws_el(ews), ws_er(ews);
            std::vector<uint32_t> dl2(kHalf), cl2(kHalf), dr2(kHalf), cr2(kHalf);
            ThreadPool pool4(4u);
            REQUIRE(eval_deriv_and_cross_two_trees_gf32_par(
                t_l_fus, t_r, dl2.data(), cl2.data(), dr2.data(), cr2.data(),
                0u, nullptr, nullptr, ws_el, ws_er, pool4.parallel_for_fn(), 4u));
            REQUIRE(dl2 == ref_d);
            REQUIRE(cl2 == ref_c);
            REQUIRE(raw_l_fus == raw_l_fus_snap);
        }

        // P0-1 #2: k_s = 1025 (S0 = 2048 -> R4 levels 2048->512->128->32->8, exercising S=32
        // absorbed children with d_l == 16 <= 24 -> a_l_small / a_r_small override in Bostan!).
        constexpr uint32_t kOddExhaust = 1025u;
        std::vector<uint32_t> ex_coords(kOddExhaust);
        for (uint32_t j = 0u; j < 1024u; ++j) {
            ex_coords[j] = 2048u * j;
        }
        ex_coords[1024u] = 1u;
        const size_t tws2 = sparse_payload_tree_workspace_bytes(Tier::Tier32, kOddExhaust) + 4096u;
        std::vector<uint8_t> raw_ex_fus(tws2, 0xA5u);
        std::vector<uint8_t> raw_ex_ref(tws2, 0xA5u);
        Workspace ws_ex_fus = Workspace::from_external(raw_ex_fus.data(), raw_ex_fus.size());
        Workspace ws_ex_ref = Workspace::from_external(raw_ex_ref.data(), raw_ex_ref.size());
        SparsePayloadTree<uint32_t> t_ex_fus{}, t_ex_ref{};
        REQUIRE(build_sparse_payload_tree_gf32_fused(ex_coords.data(), kOddExhaust, t_ex_fus, ws_ex_fus));
        REQUIRE(build_sparse_payload_tree_gf32(ex_coords.data(), kOddExhaust, t_ex_ref, ws_ex_ref));
        REQUIRE(t_ex_fus.absorbed_r4_polys_omitted);
        const std::vector<uint8_t> raw_ex_snap = raw_ex_fus;

        std::vector<uint32_t> other_ex(kOddExhaust + 1u);
        for (uint32_t i = 0u; i < kOddExhaust; ++i) other_ex[i] = rng.next_u32();
        other_ex[kOddExhaust] = 1u;
        const size_t ews2 =
            multipoint_eval_workspace_bytes(Tier::Tier32, kOddExhaust, other_ex.size()) + 65536u;
        Workspace ws_e2(ews2);
        std::vector<uint32_t> rd2(kOddExhaust), rc2(kOddExhaust), gd2(kOddExhaust), gc2(kOddExhaust);
        {
            Workspace::Scope sc(ws_e2);
            REQUIRE(eval_derivative_at_roots_gf32(t_ex_ref.scalar_tree, rd2.data(), ws_e2));
        }
        {
            Workspace::Scope sc(ws_e2);
            REQUIRE(eval_multipoint_with_tree_gf32(other_ex.data(), other_ex.size(),
                                                   t_ex_ref.scalar_tree, rc2.data(), ws_e2));
        }
        {
            Workspace::Scope sc(ws_e2);
            REQUIRE(eval_deriv_and_cross_with_sparse_tree_gf32(
                t_ex_fus, other_ex.data(), other_ex.size(), gd2.data(), gc2.data(), ws_e2));
        }
        REQUIRE(gd2 == rd2);
        REQUIRE(gc2 == rc2);
        {
            Workspace::Scope sc(ws_e2);
            std::fill(gd2.begin(), gd2.end(), 0xA5u);
            REQUIRE(eval_derivative_at_roots_gf32(t_ex_fus.scalar_tree, gd2.data(), ws_e2));
            REQUIRE(gd2 == rd2);
        }
        {
            Workspace::Scope sc(ws_e2);
            std::fill(gc2.begin(), gc2.end(), 0xA5u);
            REQUIRE(eval_multipoint_with_tree_gf32(other_ex.data(), other_ex.size(),
                                                   t_ex_fus.scalar_tree, gc2.data(), ws_e2));
            REQUIRE(gc2 == rc2);
        }
        REQUIRE(raw_ex_fus == raw_ex_snap);
    }

    // 4. [W2-P1] + [W2-P2] Single-Tree GF(2^32) Payload Merge (quarter-outermost mac4_rows_gf32,
    //    GF(2^16) decoupling, dst_row_cap zero-copy root reuse) across ALL 7 host ISAs + kt==nullptr!
    {
        for (uint32_t k_s : {1u, 2u, 8u, 9u, 17u, 32u, 33u, 64u, 65u, 128u}) {
            std::vector<uint32_t> coords(k_s);
            for (uint32_t i = 0u; i < k_s; ++i) {
                coords[i] = 0x20000000u + i * 257u + 3u;
            }
            Workspace ws_tree(sparse_payload_tree_workspace_bytes(Tier::Tier32, k_s) + 4096u);
            SparsePayloadTree<uint32_t> tree{};
            REQUIRE(build_sparse_payload_tree_gf32_fused(coords.data(), k_s, tree, ws_tree));

            const uint32_t S_root = (k_s <= 1u) ? 1u : next_pow2(k_s);
            for (size_t nbytes : {size_t{1u}, size_t{16u}, size_t{17u}, size_t{64u}, size_t{65u}, size_t{192u}}) {
                const size_t stride = align_up(nbytes, kWorkspaceAlignment);
                std::vector<uint8_t> in_planes[4];
                std::vector<const uint8_t*> in_ptrs[4];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    in_planes[p].resize(static_cast<size_t>(k_s) * stride, 0xCCu);
                    in_ptrs[p].resize(k_s);
                    for (uint32_t r = 0u; r < k_s; ++r) {
                        uint8_t* rp = in_planes[p].data() + static_cast<size_t>(r) * stride;
                        for (size_t b = 0u; b < nbytes; ++b) {
                            rp[b] = rng.next_u8();
                        }
                        in_ptrs[p][r] = rp;
                    }
                }
                const kernels::ConstPlaneRows in_rows = kernels::make_const_plane_rows4(
                    in_ptrs[0].data(), in_ptrs[1].data(), in_ptrs[2].data(), in_ptrs[3].data());

                // Scalar kt == nullptr reference
                std::vector<uint8_t> ref_p[4];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    ref_p[p].assign(static_cast<size_t>(S_root) * stride, 0xA5u);
                }
                const kernels::PlaneSlab ref_slab = kernels::make_slab4(
                    ref_p[0].data(), ref_p[1].data(), ref_p[2].data(), ref_p[3].data(), stride);
                const size_t scr_bytes = sparse_payload_merge_scratch_bytes(Tier::Tier32, k_s, nbytes) + 4096u;
                std::vector<uint8_t> scr_raw(scr_bytes, 0xA5u);
                {
                    Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
                    REQUIRE(merge_sparse_payload_slab_gf32(tree, in_rows, ref_slab, 0u, nbytes, scr,
                                                           nullptr, 0u));
                }

                for (IsaLevel isa : active_isas) {
                    ScopedIsaOverride guard(isa);
                    const kernels::KernelTable& kt = kernels::get_kernels();
                    for (uint32_t cap : {0u, S_root}) {
                        std::vector<uint8_t> got_p[4];
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            got_p[p].assign(static_cast<size_t>(S_root) * stride, 0xA5u);
                        }
                        const kernels::PlaneSlab got_slab = kernels::make_slab4(
                            got_p[0].data(), got_p[1].data(), got_p[2].data(), got_p[3].data(), stride);
                        std::fill(scr_raw.begin(), scr_raw.end(), 0xA5u);
                        Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
                        REQUIRE(merge_sparse_payload_slab_gf32(tree, in_rows, got_slab, 0u, nbytes,
                                                               scr, &kt, cap));
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            for (uint32_t r = 0u; r < k_s; ++r) {
                                REQUIRE(std::memcmp(got_p[p].data() + static_cast<size_t>(r) * stride,
                                                    ref_p[p].data() + static_cast<size_t>(r) * stride,
                                                    nbytes) == 0);
                            }
                        }
                    }
                }
                // Invalid dst_row_cap < k_s must reject when k_s > 1!
                if (k_s > 1u) {
                    Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
                    REQUIRE(!merge_sparse_payload_slab_gf32(tree, in_rows, ref_slab, 0u, nbytes,
                                                            scr, &kernels::get_kernels(), k_s - 1u));
                }
            }
        }
    }

    // 5. [W2-P3] + [W2-MT] Dual-Tree Horizontal L+R Merge (Serial & Parallel) +
    //    P0-3 (S in {1,2,3,5,65} -> w in {1,2,16,17,32} gap zeroing on 0xA5-poisoned scratch) +
    //    P1-2 (w > r_off & r_off + w overflow rejection) + P1-4 (eff=1 inline, exact-WS 8T)!
    {
        ThreadPool pool8(8u);
        ThreadPool pool16(16u);  // Tests task-indexed sub-WS immunity when num_threads > eff_threads!

        // Counting ParallelForFn wrapper to prove eff_threads == 1 NEVER invokes dispatch (P1-4).
        struct CountCtx {
            ThreadPool* pool;
            std::atomic<uint32_t> calls{0u};
        };
        auto counting_dispatch = [](void* raw, size_t b, size_t e, ParallelRangeFn task,
                                    void* tctx) noexcept {
            auto* c = static_cast<CountCtx*>(raw);
            c->calls.fetch_add(1u, std::memory_order_relaxed);
            c->pool->parallel_for(b, e, [&](uint32_t wid, size_t sb, size_t se) noexcept {
                task(tctx, wid, sb, se);
            });
        };
        CountCtx cnt_ctx{&pool8, {0u}};
        const ParallelForFn cnt_pf{counting_dispatch, &cnt_ctx, 8u};

        struct WidthCase {
            size_t w;
            size_t r_off;
        };
        // Covers S in {1, 2, 3, 5, 64, 65, 128} (Tier-32 L = ceil(S/4) in {1, 2, 16, 17, 32}).
        const WidthCase width_cases[] = {
            {1u, 16u},   // S=1..4   (gap [1..16))
            {2u, 16u},   // S=5..8   (gap [2..16))
            {16u, 16u},  // S=64     (no gap)
            {17u, 32u},  // S=65     (gap [17..32) — exact Astra P0-3 witness!)
            {32u, 32u},  // S=128    (no gap)
        };

        for (uint32_t k_s : {1u, 2u, 8u, 9u, 17u, 32u, 64u, 128u, 256u, 512u}) {
            std::vector<uint32_t> l_coords(k_s), r_coords(k_s);
            for (uint32_t i = 0u; i < k_s; ++i) {
                l_coords[i] = 0x30000000u + i * 313u;
                r_coords[i] = 0x40000000u + i * 521u + 7u;
            }
            const size_t tws = sparse_payload_tree_workspace_bytes(Tier::Tier32, k_s) + 4096u;
            Workspace ws_l(tws), ws_r(tws);
            SparsePayloadTree<uint32_t> lt{}, rt{};
            REQUIRE(build_sparse_payload_tree_gf32_fused(l_coords.data(), k_s, lt, ws_l));
            REQUIRE(build_sparse_payload_tree_gf32_fused(r_coords.data(), k_s, rt, ws_r));

            const uint32_t S_root = (k_s <= 1u) ? 1u : next_pow2(k_s);

            for (const WidthCase wc : width_cases) {
                if (k_s >= 256u && wc.w != 16u && wc.w != 17u) {
                    continue;  // Keep test runtime crisp while hitting both gap & no-gap at 256/512!
                }
                const size_t span = wc.r_off + wc.w;
                const size_t stride = align_up(span, kWorkspaceAlignment);
                std::vector<uint8_t> in_p[4];
                std::vector<const uint8_t*> in_ptrs[4];
                std::vector<const uint8_t*> in_ptrs_r[4];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    in_p[p].assign(static_cast<size_t>(k_s) * stride, 0x00u);
                    in_ptrs[p].resize(k_s);
                    in_ptrs_r[p].resize(k_s);
                    for (uint32_t r = 0u; r < k_s; ++r) {
                        uint8_t* rp = in_p[p].data() + static_cast<size_t>(r) * stride;
                        for (size_t b = 0u; b < wc.w; ++b) {
                            rp[b] = rng.next_u8();
                            rp[wc.r_off + b] = rng.next_u8();
                        }
                        in_ptrs[p][r] = rp;
                        in_ptrs_r[p][r] = rp + wc.r_off;
                    }
                }
                const kernels::ConstPlaneRows in_rows = kernels::make_const_plane_rows4(
                    in_ptrs[0].data(), in_ptrs[1].data(), in_ptrs[2].data(), in_ptrs[3].data());
                const kernels::ConstPlaneRows in_rows_r = kernels::make_const_plane_rows4(
                    in_ptrs_r[0].data(), in_ptrs_r[1].data(), in_ptrs_r[2].data(), in_ptrs_r[3].data());

                // Build independent Left & Right single-tree references!
                const size_t ref_stride = align_up(wc.w, kWorkspaceAlignment);
                std::vector<uint8_t> ref_l[4], ref_r[4];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    ref_l[p].assign(static_cast<size_t>(S_root) * ref_stride, 0xA5u);
                    ref_r[p].assign(static_cast<size_t>(S_root) * ref_stride, 0xA5u);
                }
                const kernels::PlaneSlab ref_l_slab = kernels::make_slab4(
                    ref_l[0].data(), ref_l[1].data(), ref_l[2].data(), ref_l[3].data(), ref_stride);
                const kernels::PlaneSlab ref_r_slab = kernels::make_slab4(
                    ref_r[0].data(), ref_r[1].data(), ref_r[2].data(), ref_r[3].data(), ref_stride);
                const size_t exact_scr_bytes =
                    std::max<size_t>(kWorkspaceAlignment,
                                     sparse_payload_merge_scratch_bytes(Tier::Tier32, k_s, span));
                std::vector<uint8_t> scr_raw(exact_scr_bytes, 0xA5u);
                {
                    Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
                    REQUIRE(merge_sparse_payload_slab_gf32(lt, in_rows, ref_l_slab, 0u, wc.w, scr,
                                                           &kernels::get_kernels(), S_root));
                    scr.reset();
                    REQUIRE(merge_sparse_payload_slab_gf32(rt, in_rows_r, ref_r_slab, 0u, wc.w, scr,
                                                           &kernels::get_kernels(), S_root));
                }

                auto check_dual_out = [&](const std::vector<uint8_t> got_p[4]) {
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        for (uint32_t r = 0u; r < k_s; ++r) {
                            const uint8_t* gp = got_p[p].data() + static_cast<size_t>(r) * stride;
                            const uint8_t* rlp = ref_l[p].data() + static_cast<size_t>(r) * ref_stride;
                            const uint8_t* rrp = ref_r[p].data() + static_cast<size_t>(r) * ref_stride;
                            REQUIRE(std::memcmp(gp, rlp, wc.w) == 0);
                            REQUIRE(std::memcmp(gp + wc.r_off, rrp, wc.w) == 0);
                            for (size_t b = wc.w; b < wc.r_off; ++b) {
                                REQUIRE(gp[b] == 0u);  // P0-3 gap verified clean zero!
                            }
                        }
                    }
                };

                // Serial across ALL 7 host ISAs + kt == nullptr on 0xA5-poisoned scratch & dst!
                if (k_s <= 64u) {
                    for (IsaLevel isa : active_isas) {
                        ScopedIsaOverride guard(isa);
                        const kernels::KernelTable& kt = kernels::get_kernels();
                        for (uint32_t cap : {0u, S_root}) {
                            std::vector<uint8_t> got_p[4];
                            for (uint32_t p = 0u; p < 4u; ++p) {
                                got_p[p].assign(static_cast<size_t>(S_root) * stride, 0xA5u);
                            }
                            const kernels::PlaneSlab got_slab = kernels::make_slab4(
                                got_p[0].data(), got_p[1].data(), got_p[2].data(), got_p[3].data(),
                                stride);
                            std::fill(scr_raw.begin(), scr_raw.end(), 0xA5u);
                            Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
                            REQUIRE(merge_sparse_dual_payload_slab_gf32(
                                lt, rt, in_rows, got_slab, wc.w, wc.r_off, scr, &kt, cap));
                            check_dual_out(got_p);
                        }
                    }
                    // Scalar kt == nullptr
                    std::vector<uint8_t> got_p[4];
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        got_p[p].assign(static_cast<size_t>(S_root) * stride, 0xA5u);
                    }
                    const kernels::PlaneSlab got_slab = kernels::make_slab4(
                        got_p[0].data(), got_p[1].data(), got_p[2].data(), got_p[3].data(), stride);
                    std::fill(scr_raw.begin(), scr_raw.end(), 0xA5u);
                    Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
                    REQUIRE(merge_sparse_dual_payload_slab_gf32(
                        lt, rt, in_rows, got_slab, wc.w, wc.r_off, scr, nullptr, S_root));
                    check_dual_out(got_p);
                }

                // Parallel: eff=1 (proves 0 dispatches per P1-4!), eff=4, eff=8 on exact WS,
                // AND 16T pool with eff=8 (proves task-indexed WS immunity)!
                {
                    std::vector<uint8_t> got_p[4];
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        got_p[p].assign(static_cast<size_t>(S_root) * stride, 0xA5u);
                    }
                    const kernels::PlaneSlab got_slab = kernels::make_slab4(
                        got_p[0].data(), got_p[1].data(), got_p[2].data(), got_p[3].data(), stride);
                    std::fill(scr_raw.begin(), scr_raw.end(), 0xA5u);
                    Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
                    cnt_ctx.calls.store(0u, std::memory_order_relaxed);
                    REQUIRE(merge_sparse_dual_payload_slab_par_gf32(
                        lt, rt, in_rows, got_slab, wc.w, wc.r_off, scr, &kernels::get_kernels(),
                        S_root, cnt_pf, 1u));
                    REQUIRE(cnt_ctx.calls.load(std::memory_order_relaxed) == 0u);
                    check_dual_out(got_p);
                }
                for (uint32_t eff_t : {2u, 4u, 8u}) {
                    for (uint32_t cap : {0u, S_root}) {
                        std::vector<uint8_t> got_p[4];
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            got_p[p].assign(static_cast<size_t>(S_root) * stride, 0xA5u);
                        }
                        const kernels::PlaneSlab got_slab = kernels::make_slab4(
                            got_p[0].data(), got_p[1].data(), got_p[2].data(), got_p[3].data(),
                            stride);
                        std::fill(scr_raw.begin(), scr_raw.end(), 0xA5u);
                        Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
                        const ParallelForFn pf = (eff_t == 8u) ? pool16.parallel_for_fn()
                                                               : pool8.parallel_for_fn();
                        REQUIRE(merge_sparse_dual_payload_slab_par_gf32(
                            lt, rt, in_rows, got_slab, wc.w, wc.r_off, scr, &kernels::get_kernels(),
                            cap, pf, eff_t));
                        check_dual_out(got_p);
                    }
                }
            }

            // P1-2 negative guards on dual merge entry points (once at k_s == 64)
            if (k_s == 64u) {
                std::vector<uint8_t> dummy_p[4];
                std::vector<const uint8_t*> dptrs[4];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    dummy_p[p].assign(64u * 64u, 0u);
                    dptrs[p].resize(64u);
                    for (uint32_t r = 0u; r < 64u; ++r) dptrs[p][r] = dummy_p[p].data() + r * 64u;
                }
                const kernels::ConstPlaneRows drows = kernels::make_const_plane_rows4(
                    dptrs[0].data(), dptrs[1].data(), dptrs[2].data(), dptrs[3].data());
                const kernels::PlaneSlab dslab = kernels::make_slab4(
                    dummy_p[0].data(), dummy_p[1].data(), dummy_p[2].data(), dummy_p[3].data(), 64u);
                Workspace dscr(sparse_payload_merge_scratch_bytes(Tier::Tier32, 64u, 64u));
                // w > r_off
                REQUIRE(!merge_sparse_dual_payload_slab_gf32(lt, rt, drows, dslab, 17u, 16u, dscr,
                                                             &kernels::get_kernels(), 64u));
                REQUIRE(!merge_sparse_dual_payload_slab_par_gf32(lt, rt, drows, dslab, 17u, 16u, dscr,
                                                                 &kernels::get_kernels(), 64u,
                                                                 pool8.parallel_for_fn(), 8u));
                // r_off + w size_t wraparound overflow
                REQUIRE(!merge_sparse_dual_payload_slab_gf32(
                    lt, rt, drows, dslab, 8u, std::numeric_limits<size_t>::max() - 4u, dscr,
                    &kernels::get_kernels(), 64u));
                REQUIRE(!merge_sparse_dual_payload_slab_par_gf32(
                    lt, rt, drows, dslab, 8u, std::numeric_limits<size_t>::max() - 4u, dscr,
                    &kernels::get_kernels(), 64u, pool8.parallel_for_fn(), 8u));
                // dst_row_cap < k_s
                REQUIRE(!merge_sparse_dual_payload_slab_gf32(lt, rt, drows, dslab, 16u, 16u, dscr,
                                                             &kernels::get_kernels(), 63u));
                // row_stride < r_off + w
                const kernels::PlaneSlab bad_slab = kernels::make_slab4(
                    dummy_p[0].data(), dummy_p[1].data(), dummy_p[2].data(), dummy_p[3].data(), 24u);
                REQUIRE(!merge_sparse_dual_payload_slab_gf32(lt, rt, drows, bad_slab, 16u, 16u, dscr,
                                                             &kernels::get_kernels(), 64u));

                // P1-2: Singleton (k_s == 1) dual merge MUST reject row_stride < span (16 < 17)
                // without writing OOB byte 16!
                {
                    const uint32_t c1l = 0x31000001u;
                    const uint32_t c1r = 0x41000002u;
                    const size_t tws1 = sparse_payload_tree_workspace_bytes(Tier::Tier32, 1u) + 512u;
                    Workspace ws1l(tws1), ws1r(tws1);
                    SparsePayloadTree<uint32_t> t1l{}, t1r{};
                    REQUIRE(build_sparse_payload_tree_gf32_fused(&c1l, 1u, t1l, ws1l));
                    REQUIRE(build_sparse_payload_tree_gf32_fused(&c1r, 1u, t1r, ws1r));
                    std::vector<uint8_t> in1[4], out1[4];
                    const uint8_t* in1_ptrs[4]{};
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        in1[p].assign(64u, 0x33u);
                        out1[p].assign(64u, 0xA5u);
                        in1_ptrs[p] = in1[p].data();
                    }
                    const kernels::ConstPlaneRows rows1 = kernels::make_const_plane_rows4(
                        &in1_ptrs[0], &in1_ptrs[1], &in1_ptrs[2], &in1_ptrs[3]);
                    // Overallocated 64B backing, declared row_stride = 16 < span = 16 + 1 = 17!
                    const kernels::PlaneSlab bad_s1 = kernels::make_slab4(
                        out1[0].data(), out1[1].data(), out1[2].data(), out1[3].data(), 16u);
                    Workspace scr1(4096u);
                    REQUIRE(!merge_sparse_dual_payload_slab_gf32(
                        t1l, t1r, rows1, bad_s1, 1u, 16u, scr1, &kernels::get_kernels(), 1u));
                    REQUIRE(!merge_sparse_dual_payload_slab_par_gf32(
                        t1l, t1r, rows1, bad_s1, 1u, 16u, scr1, &kernels::get_kernels(), 1u,
                        pool8.parallel_for_fn(), 8u));
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        REQUIRE(out1[p][16u] == 0xA5u);
                    }
                }

                // P1-1 / P1-C2: Tampered root & nested grandchild child indices in parallel dual merge!
                {
                    constexpr uint32_t kT256 = 256u;
                    std::vector<uint32_t> tl_c(kT256), tr_c(kT256);
                    for (uint32_t i = 0u; i < kT256; ++i) {
                        tl_c[i] = 0x51000000u + i * 7u;
                        tr_c[i] = 0x61000000u + i * 11u + 1u;
                    }
                    const size_t tws256 =
                        sparse_payload_tree_workspace_bytes(Tier::Tier32, kT256) + 4096u;
                    Workspace ws256l(tws256), ws256r(tws256);
                    SparsePayloadTree<uint32_t> t256l{}, t256r{};
                    REQUIRE(build_sparse_payload_tree_gf32_fused(tl_c.data(), kT256, t256l, ws256l));
                    REQUIRE(build_sparse_payload_tree_gf32_fused(tr_c.data(), kT256, t256r, ws256r));
                    std::vector<uint8_t> tp[4];
                    std::vector<const uint8_t*> tptrs[4];
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        tp[p].assign(size_t{kT256} * 64u, 0x11u);
                        tptrs[p].resize(kT256);
                        for (uint32_t r = 0u; r < kT256; ++r) {
                            tptrs[p][r] = tp[p].data() + size_t{r} * 64u;
                        }
                    }
                    const kernels::ConstPlaneRows trows = kernels::make_const_plane_rows4(
                        tptrs[0].data(), tptrs[1].data(), tptrs[2].data(), tptrs[3].data());
                    const kernels::PlaneSlab tslab = kernels::make_slab4(
                        tp[0].data(), tp[1].data(), tp[2].data(), tp[3].data(), 64u);
                    Workspace tscr(sparse_payload_merge_scratch_bytes(Tier::Tier32, kT256, 32u));

                    // Root OOB lc index (must NOT dereference stl.node_end[lc]!)
                    const uint32_t orig_lc0 = t256l.scalar_tree.left_child[0];
                    t256l.scalar_tree.left_child[0] = t256l.scalar_tree.num_nodes;
                    REQUIRE(!merge_sparse_dual_payload_slab_par_gf32(
                        t256l, t256r, trows, tslab, 16u, 16u, tscr, &kernels::get_kernels(), kT256,
                        pool8.parallel_for_fn(), 8u));
                    t256l.scalar_tree.left_child[0] = orig_lc0;

                    // Root duplicate lc == rc
                    const uint32_t orig_rc0 = t256l.scalar_tree.right_child[0];
                    t256l.scalar_tree.right_child[0] = orig_lc0;
                    t256r.scalar_tree.right_child[0] = orig_lc0;
                    REQUIRE(!merge_sparse_dual_payload_slab_par_gf32(
                        t256l, t256r, trows, tslab, 16u, 16u, tscr, &kernels::get_kernels(), kT256,
                        pool8.parallel_for_fn(), 8u));
                    t256l.scalar_tree.right_child[0] = orig_rc0;
                    t256r.scalar_tree.right_child[0] = orig_rc0;

                    // Nested grandchild OOB g_lc index (must NOT dereference stl.node_end[g_lc]!)
                    const uint32_t gc0 = t256l.scalar_tree.left_child[orig_lc0];
                    const uint32_t orig_glc = t256l.scalar_tree.left_child[gc0];
                    t256l.scalar_tree.left_child[gc0] = t256l.scalar_tree.num_nodes + 5u;
                    t256r.scalar_tree.left_child[gc0] = t256l.scalar_tree.num_nodes + 5u;
                    REQUIRE(!merge_sparse_dual_payload_slab_par_gf32(
                        t256l, t256r, trows, tslab, 16u, 16u, tscr, &kernels::get_kernels(), kT256,
                        pool8.parallel_for_fn(), 8u));
                    t256l.scalar_tree.left_child[gc0] = orig_glc;
                    t256r.scalar_tree.left_child[gc0] = orig_glc;
                }
            }
        }

        // 6. [W2-MT] build_two_sparse_payload_trees_gf32_par & eval_deriv_and_cross_two_trees_gf32_par
        //    + P1-4 inline eff==1, atomic dual-WS rollback, and T_domain bounds validation!
        const std::pair<uint32_t, uint32_t> pairs[] = {
            {16u, 17u}, {32u, 32u}, {64u, 65u}, {256u, 256u}, {512u, 513u},
        };
        for (size_t pi = 0u; pi < std::size(pairs); ++pi) {
            const uint32_t dl = pairs[pi].first;
            const uint32_t dr = pairs[pi].second;
            std::vector<uint32_t> lc(dl), rc(dr);
            for (uint32_t i = 0u; i < dl; ++i) lc[i] = 0x50000000u + i * 97u;
            for (uint32_t i = 0u; i < dr; ++i) rc[i] = 0x60000000u + i * 101u + 5u;
            // P2-7: Exercise sigma != 0 (8-way Step 3b rebasis_jobs) under 8T!
            if (dl == 256u && dr == 256u) {
                lc[0] = 0u;
                rc[0] = 0u;
            }
            const uint32_t T_dom = next_pow2(dl + dr);
            const size_t wsl_b = sparse_payload_tree_workspace_bytes(Tier::Tier32, dl) + 4096u;
            const size_t wsr_b = sparse_payload_tree_workspace_bytes(Tier::Tier32, dr) + 4096u;
            const size_t evl_b =
                multipoint_eval_workspace_bytes(Tier::Tier32, dl, static_cast<size_t>(dr) + 1u) +
                65536u;
            const size_t evr_b =
                multipoint_eval_workspace_bytes(Tier::Tier32, dr, static_cast<size_t>(dl) + 1u) +
                65536u;

            // Serial reference
            Workspace ws_tl_ref(wsl_b), ws_tr_ref(wsr_b), ws_ev_ref(std::max(evl_b, evr_b));
            SparsePayloadTree<uint32_t> tl_ref{}, tr_ref{};
            REQUIRE(build_sparse_payload_tree_gf32(lc.data(), dl, tl_ref, ws_tl_ref));
            REQUIRE(build_sparse_payload_tree_gf32(rc.data(), dr, tr_ref, ws_tr_ref));
            std::vector<uint32_t> ref_dl(dl), ref_cl(dl), ref_dr(dr), ref_cr(dr);
            std::vector<uint32_t> ref_fl(T_dom, 0u), ref_fr(T_dom, 0u);
            {
                Workspace::Scope sc(ws_ev_ref);
                REQUIRE(eval_derivative_at_roots_gf32(tl_ref.scalar_tree, ref_dl.data(), ws_ev_ref));
            }
            {
                Workspace::Scope sc(ws_ev_ref);
                REQUIRE(eval_multipoint_with_tree_gf32(tr_ref.A_sp_poly(), tr_ref.A_sp_len(),
                                                       tl_ref.scalar_tree, ref_cl.data(), ws_ev_ref));
            }
            {
                Workspace::Scope sc(ws_ev_ref);
                REQUIRE(eval_derivative_at_roots_gf32(tr_ref.scalar_tree, ref_dr.data(), ws_ev_ref));
            }
            {
                Workspace::Scope sc(ws_ev_ref);
                REQUIRE(eval_multipoint_with_tree_gf32(tl_ref.A_sp_poly(), tl_ref.A_sp_len(),
                                                       tr_ref.scalar_tree, ref_cr.data(), ws_ev_ref));
            }
            std::memcpy(ref_fl.data(), tl_ref.A_sp_poly(), tl_ref.A_sp_len() * sizeof(uint32_t));
            lch_fft_scalar_gf32(ref_fl.data(), T_dom, 0u);
            std::memcpy(ref_fr.data(), tr_ref.A_sp_poly(), tr_ref.A_sp_len() * sizeof(uint32_t));
            lch_fft_scalar_gf32(ref_fr.data(), T_dom, 0u);

            for (uint32_t eff_t : {1u, 2u, 4u, 8u}) {
                Workspace ws_tl(wsl_b), ws_tr(wsr_b), ws_el(evl_b), ws_er(evr_b);
                SparsePayloadTree<uint32_t> tl{}, tr{};
                cnt_ctx.calls.store(0u, std::memory_order_relaxed);
                REQUIRE(build_two_sparse_payload_trees_gf32_par(
                    lc.data(), dl, rc.data(), dr, tl, ws_tl, tr, ws_tr, cnt_pf, eff_t));
                if (eff_t == 1u) {
                    REQUIRE(cnt_ctx.calls.load(std::memory_order_relaxed) == 0u);
                }
                REQUIRE(tl.valid() && tr.valid());

                std::vector<uint32_t> got_dl(dl), got_cl(dl), got_dr(dr), got_cr(dr);
                std::vector<uint32_t> got_fl(T_dom), got_fr(T_dom);
                cnt_ctx.calls.store(0u, std::memory_order_relaxed);
                REQUIRE(eval_deriv_and_cross_two_trees_gf32_par(
                    tl, tr, got_dl.data(), got_cl.data(), got_dr.data(), got_cr.data(),
                    T_dom, got_fl.data(), got_fr.data(), ws_el, ws_er, cnt_pf, eff_t));
                if (eff_t == 1u) {
                    REQUIRE(cnt_ctx.calls.load(std::memory_order_relaxed) == 0u);
                }
                REQUIRE(ws_el.used() == 0u);
                REQUIRE(ws_er.used() == 0u);
                REQUIRE(got_dl == ref_dl);
                REQUIRE(got_cl == ref_cl);
                REQUIRE(got_dr == ref_dr);
                REQUIRE(got_cr == ref_cr);
                REQUIRE(got_fl == ref_fl);
                REQUIRE(got_fr == ref_fr);
            }
        }

        // P1-4 Atomic Dual-WS Rollback & T_domain Bounds Validation
        {
            constexpr uint32_t kN = 64u;
            std::vector<uint32_t> lc(kN), rc(kN);
            for (uint32_t i = 0u; i < kN; ++i) {
                lc[i] = 1000u + i;
                rc[i] = 2000u + i;
            }
            const size_t full_b = sparse_payload_tree_workspace_bytes(Tier::Tier32, kN) + 4096u;
            for (uint32_t eff_t : {1u, 2u, 8u}) {
                // ws_left ample, ws_right too small -> BOTH rewound & cleared!
                Workspace ws_l(full_b), ws_r(512u);
                uint64_t* pfx_l = ws_l.alloc<uint64_t>(4u);
                uint64_t* pfx_r = ws_r.alloc<uint64_t>(4u);
                REQUIRE(pfx_l != nullptr && pfx_r != nullptr);
                const size_t used_l0 = ws_l.used();
                const size_t used_r0 = ws_r.used();
                SparsePayloadTree<uint32_t> tl{}, tr{};
                REQUIRE(!build_two_sparse_payload_trees_gf32_par(
                    lc.data(), kN, rc.data(), kN, tl, ws_l, tr, ws_r,
                    pool8.parallel_for_fn(), eff_t));
                REQUIRE(!tl.valid() && !tr.valid());
                REQUIRE(ws_l.used() == used_l0);
                REQUIRE(ws_r.used() == used_r0);

                // ws_left too small, ws_right ample -> BOTH rewound & cleared!
                Workspace ws_l2(512u), ws_r2(full_b);
                REQUIRE(ws_l2.alloc<uint64_t>(4u) != nullptr);
                REQUIRE(ws_r2.alloc<uint64_t>(4u) != nullptr);
                const size_t used_l2 = ws_l2.used();
                const size_t used_r2 = ws_r2.used();
                REQUIRE(!build_two_sparse_payload_trees_gf32_par(
                    lc.data(), kN, rc.data(), kN, tl, ws_l2, tr, ws_r2,
                    pool8.parallel_for_fn(), eff_t));
                REQUIRE(!tl.valid() && !tr.valid());
                REQUIRE(ws_l2.used() == used_l2);
                REQUIRE(ws_r2.used() == used_r2);
            }

            // T_domain validation: A_sp_len == 65 > T_domain == 64 MUST fail before memcpy!
            Workspace ws_l(full_b), ws_r(full_b);
            SparsePayloadTree<uint32_t> tl{}, tr{};
            REQUIRE(build_two_sparse_payload_trees_gf32_par(
                lc.data(), kN, rc.data(), kN, tl, ws_l, tr, ws_r, pool8.parallel_for_fn(), 8u));
            Workspace ws_el(65536u), ws_er(65536u);
            std::vector<uint32_t> dl(kN), cl(kN), dr(kN), cr(kN), fl(128u, 0x77u), fr(128u, 0x77u);
            REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                tl, tr, dl.data(), cl.data(), dr.data(), cr.data(),
                64u, fl.data(), fr.data(), ws_el, ws_er, pool8.parallel_for_fn(), 8u));
            REQUIRE(fl[0] == 0x77u && fr[0] == 0x77u);
            REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                tl, tr, dl.data(), cl.data(), dr.data(), cr.data(),
                96u, fl.data(), fr.data(), ws_el, ws_er, pool8.parallel_for_fn(), 8u));
            REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                tl, tr, dl.data(), cl.data(), dr.data(), cr.data(),
                128u, nullptr, fr.data(), ws_el, ws_er, pool8.parallel_for_fn(), 8u));
            REQUIRE(ws_el.used() == 0u && ws_er.used() == 0u);

            // P1-4: Aliased output trees & overlapping/aliased workspaces MUST be rejected!
            {
                std::vector<uint8_t> shared_raw(full_b * 2u, 0xA5u);
                Workspace ws_ov1 = Workspace::from_external(shared_raw.data(), full_b + 4096u);
                Workspace ws_ov2 = Workspace::from_external(shared_raw.data() + full_b - 4096u, full_b);
                SparsePayloadTree<uint32_t> tx{}, ty{};
                for (uint32_t eff_t : {1u, 8u}) {
                    REQUIRE(!build_two_sparse_payload_trees_gf32_par(
                        lc.data(), kN, rc.data(), kN, tx, ws_l, tx, ws_r,
                        pool8.parallel_for_fn(), eff_t));
                    REQUIRE(!build_two_sparse_payload_trees_gf32_par(
                        lc.data(), kN, rc.data(), kN, tx, ws_l, ty, ws_l,
                        pool8.parallel_for_fn(), eff_t));
                    REQUIRE(!build_two_sparse_payload_trees_gf32_par(
                        lc.data(), kN, rc.data(), kN, tx, ws_ov1, ty, ws_ov2,
                        pool8.parallel_for_fn(), eff_t));
                    REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                        tl, tr, dl.data(), cl.data(), dr.data(), cr.data(),
                        128u, fl.data(), fr.data(), ws_el, ws_el, pool8.parallel_for_fn(), eff_t));
                    REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                        tl, tr, dl.data(), cl.data(), dr.data(), cr.data(),
                        128u, fl.data(), fr.data(), ws_ov1, ws_ov2, pool8.parallel_for_fn(), eff_t));
                }
            }

            // P1-5: Shifted/cross-task output overlap & other_poly aliasing MUST be rejected!
            {
                std::vector<uint32_t> big_buf(512u, 0x33u);
                // Single-tree shifted out_deriv/out_cross overlap
                REQUIRE(!eval_deriv_and_cross_with_sparse_tree_gf32(
                    tl, tr.A_sp_poly(), tr.A_sp_len(), big_buf.data(), big_buf.data() + 1u, ws_el));
                // Single-tree other_poly overlapping out_deriv / out_cross
                REQUIRE(!eval_deriv_and_cross_with_sparse_tree_gf32(
                    tl, big_buf.data(), kN + 1u, big_buf.data() + 4u, cl.data(), ws_el));
                REQUIRE(!eval_deriv_and_cross_with_sparse_tree_gf32(
                    tl, big_buf.data(), kN + 1u, dl.data(), big_buf.data() + 4u, ws_el));
                // Two-tree shifted out_deriv_l/out_cross_l, cross-task out_cross_l==out_deriv_r,
                // shifted out_fft_l/out_fft_r, and out_fft_l overlapping out_deriv_r:
                REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                    tl, tr, big_buf.data(), big_buf.data() + 1u, dr.data(), cr.data(),
                    0u, nullptr, nullptr, ws_el, ws_er, pool8.parallel_for_fn(), 8u));
                REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                    tl, tr, dl.data(), cr.data(), cr.data(), cl.data(),
                    0u, nullptr, nullptr, ws_el, ws_er, pool8.parallel_for_fn(), 8u));
                REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                    tl, tr, dl.data(), cl.data(), dr.data(), cr.data(),
                    128u, big_buf.data(), big_buf.data() + 16u, ws_el, ws_er,
                    pool8.parallel_for_fn(), 8u));
                REQUIRE(!eval_deriv_and_cross_two_trees_gf32_par(
                    tl, tr, dl.data(), cl.data(), big_buf.data() + 10u, cr.data(),
                    128u, big_buf.data(), fr.data(), ws_el, ws_er,
                    pool8.parallel_for_fn(), 8u));
                REQUIRE(ws_el.used() == 0u && ws_er.used() == 0u);
            }
        }

        // 7. P0-4 Large-S Guardrail Test: k_s = 65,537 (S = 131,072, log_s = 17 > 16!),
        //    8T parallel dual merge with w = 1, r_off = 16 (P0-3 gap [1..16) + P0-4 log_s > 16
        //    root IFFT guard!), verified in O(k_s) against exact Lagrange identity at 4 random points!
        {
            constexpr uint32_t kBig = 65537u;
            constexpr uint32_t kBigS = 131072u;
            std::vector<uint32_t> lc(kBig), rc(kBig);
            for (uint32_t i = 0u; i < kBig; ++i) {
                lc[i] = 0x70000000u + i * 17u;
                rc[i] = 0x80000000u + i * 19u + 3u;
            }
            const size_t tws_big = sparse_payload_tree_workspace_bytes(Tier::Tier32, kBig) + 4096u;
            Workspace ws_bl(tws_big), ws_br(tws_big);
            SparsePayloadTree<uint32_t> btl{}, btr{};
            REQUIRE(build_two_sparse_payload_trees_gf32_par(
                lc.data(), kBig, rc.data(), kBig, btl, ws_bl, btr, ws_br,
                pool8.parallel_for_fn(), 8u));
            REQUIRE(btl.valid() && btr.valid());
            REQUIRE(btl.node_fft_size[0] == kBigS);

            constexpr size_t kW = 1u;
            constexpr size_t kROff = 16u;
            constexpr size_t kStride = 64u;
            std::vector<uint8_t> in_p[4], out_p[4];
            std::vector<const uint8_t*> in_ptrs[4];
            for (uint32_t p = 0u; p < 4u; ++p) {
                in_p[p].assign(static_cast<size_t>(kBig) * kStride, 0x00u);
                out_p[p].assign(static_cast<size_t>(kBigS) * kStride, 0xA5u);
                in_ptrs[p].resize(kBig);
                for (uint32_t r = 0u; r < kBig; ++r) {
                    uint8_t* rp = in_p[p].data() + static_cast<size_t>(r) * kStride;
                    rp[0] = rng.next_u8();
                    rp[kROff] = rng.next_u8();
                    in_ptrs[p][r] = rp;
                }
            }
            const kernels::ConstPlaneRows in_rows = kernels::make_const_plane_rows4(
                in_ptrs[0].data(), in_ptrs[1].data(), in_ptrs[2].data(), in_ptrs[3].data());
            const kernels::PlaneSlab out_slab = kernels::make_slab4(
                out_p[0].data(), out_p[1].data(), out_p[2].data(), out_p[3].data(), kStride);
            const size_t scr_big =
                sparse_payload_merge_scratch_bytes(Tier::Tier32, kBig, kROff + kW);
            std::vector<uint8_t> scr_raw(scr_big, 0xA5u);
            Workspace scr = Workspace::from_external(scr_raw.data(), scr_raw.size());
            REQUIRE(merge_sparse_dual_payload_slab_par_gf32(
                btl, btr, in_rows, out_slab, kW, kROff, scr, &kernels::get_kernels(), kBigS,
                pool8.parallel_for_fn(), 8u));

            // Extract N_L[0..kBig-1] and N_R[0..kBig-1], verify P0-3 gap [1..16) == 0, and
            // check exact algebraic identity N(z) == A(z) * sum_i w_i / (z ^ r_i) at 4 random z!
            std::vector<uint32_t> n_l(kBig), n_r(kBig), w_l(kBig), w_r(kBig);
            for (uint32_t r = 0u; r < kBig; ++r) {
                const size_t off = static_cast<size_t>(r) * kStride;
                n_l[r] = gf32_pack4(out_p[0][off], out_p[1][off], out_p[2][off], out_p[3][off]);
                n_r[r] = gf32_pack4(out_p[0][off + kROff], out_p[1][off + kROff],
                                    out_p[2][off + kROff], out_p[3][off + kROff]);
                w_l[r] = gf32_pack4(in_p[0][off], in_p[1][off], in_p[2][off], in_p[3][off]);
                w_r[r] = gf32_pack4(in_p[0][off + kROff], in_p[1][off + kROff],
                                    in_p[2][off + kROff], in_p[3][off + kROff]);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    for (size_t b = kW; b < kROff; ++b) {
                        REQUIRE(out_p[p][off + b] == 0u);
                    }
                }
            }
            const kernels::KernelTable& kt = kernels::get_kernels();
            std::vector<uint32_t> diffs_l(kBig), inv_l(kBig), diffs_r(kBig), inv_r(kBig);
            for (uint32_t probe = 0u; probe < 4u; ++probe) {
                const uint32_t z = omega32(0x10000000u + probe * 104729u + 7u);
                const uint32_t al_z = eval_novel_single_gf32(btl.A_sp_poly(), btl.A_sp_len(), z);
                const uint32_t ar_z = eval_novel_single_gf32(btr.A_sp_poly(), btr.A_sp_len(), z);
                const uint32_t nl_z = eval_novel_single_gf32(n_l.data(), kBig, z);
                const uint32_t nr_z = eval_novel_single_gf32(n_r.data(), kBig, z);
                for (uint32_t i = 0u; i < kBig; ++i) {
                    diffs_l[i] = z ^ btl.scalar_tree.roots[i];
                    diffs_r[i] = z ^ btr.scalar_tree.roots[i];
                }
                kt.batch_inv_gf32(diffs_l.data(), inv_l.data(), kBig);
                kt.batch_inv_gf32(diffs_r.data(), inv_r.data(), kBig);
                uint32_t sum_l = 0u;
                uint32_t sum_r = 0u;
                for (uint32_t i = 0u; i < kBig; ++i) {
                    sum_l ^= gf32_mul_log(w_l[i], inv_l[i]);
                    sum_r ^= gf32_mul_log(w_r[i], inv_r[i]);
                }
                REQUIRE(nl_z == gf32_mul_log(al_z, sum_l));
                REQUIRE(nr_z == gf32_mul_log(ar_z, sum_r));
            }
        }

        // 8. P1-3 True Phase A2c `log_q = 17 > 16` Guard Witness:
        //    k_s = 262,148 (4 equal degree-65,537 grandchildren -> S = 524,288 [log_s = 19],
        //    Q = 131,072 [log_q = 17 > 16] with nested_r4 == true!).
        //    Thin counting KernelTable wrapper proves Phase A2c dispatches 4 ifft_gf32(log=17)
        //    calls, Phase C dispatches 1 ifft_gf32(log=19) call, and 0 ifft_gf16(log > 16) calls!
        {
            const kernels::KernelTable& base_kt = kernels::get_kernels();
            using Ifft16Fn = decltype(base_kt.ifft_gf16);
            using Ifft32Fn = decltype(base_kt.ifft_gf32);
            static std::atomic<uint32_t> s_ifft16_gt16{0u};
            static std::atomic<uint32_t> s_ifft32_log17{0u};
            static std::atomic<uint32_t> s_ifft32_log19{0u};
            static Ifft16Fn s_orig_ifft16 = nullptr;
            static Ifft32Fn s_orig_ifft32 = nullptr;

            s_orig_ifft16 = base_kt.ifft_gf16;
            s_orig_ifft32 = base_kt.ifft_gf32;
            s_ifft16_gt16.store(0u, std::memory_order_relaxed);
            s_ifft32_log17.store(0u, std::memory_order_relaxed);
            s_ifft32_log19.store(0u, std::memory_order_relaxed);

            kernels::KernelTable wrapped_kt = base_kt;
            wrapped_kt.ifft_gf16 = [](kernels::PlaneSlab slab, uint32_t log_n, uint16_t shift,
                                      size_t bb, size_t be) noexcept {
                if (log_n > 16u) {
                    s_ifft16_gt16.fetch_add(1u, std::memory_order_relaxed);
                }
                s_orig_ifft16(slab, log_n, shift, bb, be);
            };
            wrapped_kt.ifft_gf32 = [](kernels::PlaneSlab slab, uint32_t log_n, uint32_t shift,
                                      size_t bb, size_t be) noexcept {
                if (log_n == 17u) {
                    s_ifft32_log17.fetch_add(1u, std::memory_order_relaxed);
                } else if (log_n == 19u) {
                    s_ifft32_log19.fetch_add(1u, std::memory_order_relaxed);
                }
                s_orig_ifft32(slab, log_n, shift, bb, be);
            };

            constexpr uint32_t kA2c = 262148u;
            constexpr uint32_t kA2cS = 524288u;
            std::vector<uint32_t> lc(kA2c), rc(kA2c);
            for (uint32_t i = 0u; i < kA2c; ++i) {
                lc[i] = 0x90000000u + i * 13u;
                rc[i] = 0xA0000000u + i * 17u + 5u;
            }
            const size_t tws_a2c = sparse_payload_tree_workspace_bytes(Tier::Tier32, kA2c) + 4096u;
            Workspace ws_al(tws_a2c), ws_ar(tws_a2c);
            SparsePayloadTree<uint32_t> atl{}, atr{};
            REQUIRE(build_two_sparse_payload_trees_gf32_par(
                lc.data(), kA2c, rc.data(), kA2c, atl, ws_al, atr, ws_ar,
                pool8.parallel_for_fn(), 8u));
            REQUIRE(atl.valid() && atr.valid());
            REQUIRE(atl.node_fft_size[0] == kA2cS);

            constexpr size_t kW = 1u;
            constexpr size_t kROff = 16u;
            constexpr size_t kStride = 64u;
            std::vector<uint8_t> in_p[4], out_p[4];
            std::vector<const uint8_t*> in_ptrs[4];
            for (uint32_t p = 0u; p < 4u; ++p) {
                in_p[p].assign(static_cast<size_t>(kA2c) * kStride, 0x00u);
                out_p[p].assign(static_cast<size_t>(kA2cS) * kStride, 0xA5u);
                in_ptrs[p].resize(kA2c);
                for (uint32_t r = 0u; r < kA2c; ++r) {
                    uint8_t* rp = in_p[p].data() + static_cast<size_t>(r) * kStride;
                    rp[0] = rng.next_u8();
                    rp[kROff] = rng.next_u8();
                    in_ptrs[p][r] = rp;
                }
            }
            const kernels::ConstPlaneRows in_rows = kernels::make_const_plane_rows4(
                in_ptrs[0].data(), in_ptrs[1].data(), in_ptrs[2].data(), in_ptrs[3].data());
            const kernels::PlaneSlab out_slab = kernels::make_slab4(
                out_p[0].data(), out_p[1].data(), out_p[2].data(), out_p[3].data(), kStride);
            Workspace scr(sparse_payload_merge_scratch_bytes(Tier::Tier32, kA2c, kROff + kW));
            REQUIRE(merge_sparse_dual_payload_slab_par_gf32(
                atl, atr, in_rows, out_slab, kW, kROff, scr, &wrapped_kt, kA2cS,
                pool8.parallel_for_fn(), 8u));

            REQUIRE(s_ifft16_gt16.load(std::memory_order_relaxed) == 0u);
            REQUIRE(s_ifft32_log17.load(std::memory_order_relaxed) == 4u);
            REQUIRE(s_ifft32_log19.load(std::memory_order_relaxed) == 1u);

            // Verify exact algebraic Lagrange identity at 2 random points z (O(k_s) oracle)!
            std::vector<uint32_t> n_l(kA2c), n_r(kA2c), w_l(kA2c), w_r(kA2c);
            for (uint32_t r = 0u; r < kA2c; ++r) {
                const size_t off = static_cast<size_t>(r) * kStride;
                n_l[r] = gf32_pack4(out_p[0][off], out_p[1][off], out_p[2][off], out_p[3][off]);
                n_r[r] = gf32_pack4(out_p[0][off + kROff], out_p[1][off + kROff],
                                    out_p[2][off + kROff], out_p[3][off + kROff]);
                w_l[r] = gf32_pack4(in_p[0][off], in_p[1][off], in_p[2][off], in_p[3][off]);
                w_r[r] = gf32_pack4(in_p[0][off + kROff], in_p[1][off + kROff],
                                    in_p[2][off + kROff], in_p[3][off + kROff]);
                if (r < 64u || r + 64u >= kA2c) {
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        for (size_t b = kW; b < kROff; ++b) {
                            REQUIRE(out_p[p][off + b] == 0u);
                        }
                    }
                }
            }
            std::vector<uint32_t> diffs_l(kA2c), inv_l(kA2c), diffs_r(kA2c), inv_r(kA2c);
            for (uint32_t probe = 0u; probe < 2u; ++probe) {
                const uint32_t z = omega32(0x20000000u + probe * 104729u + 11u);
                const uint32_t al_z = eval_novel_single_gf32(atl.A_sp_poly(), atl.A_sp_len(), z);
                const uint32_t ar_z = eval_novel_single_gf32(atr.A_sp_poly(), atr.A_sp_len(), z);
                const uint32_t nl_z = eval_novel_single_gf32(n_l.data(), kA2c, z);
                const uint32_t nr_z = eval_novel_single_gf32(n_r.data(), kA2c, z);
                for (uint32_t i = 0u; i < kA2c; ++i) {
                    diffs_l[i] = z ^ atl.scalar_tree.roots[i];
                    diffs_r[i] = z ^ atr.scalar_tree.roots[i];
                }
                base_kt.batch_inv_gf32(diffs_l.data(), inv_l.data(), kA2c);
                base_kt.batch_inv_gf32(diffs_r.data(), inv_r.data(), kA2c);
                uint32_t sum_l = 0u;
                uint32_t sum_r = 0u;
                for (uint32_t i = 0u; i < kA2c; ++i) {
                    sum_l ^= gf32_mul_log(w_l[i], inv_l[i]);
                    sum_r ^= gf32_mul_log(w_r[i], inv_r[i]);
                }
                REQUIRE(nl_z == gf32_mul_log(al_z, sum_l));
                REQUIRE(nr_z == gf32_mul_log(ar_z, sum_r));
            }
        }
    }

    REQUIRE(!has_forced_isa());
    REQUIRE(get_kernels().isa == active_isa());
    std::printf("[PASS] Wave C-2.5 Track W-2: [W2-S2] 2D Cantor (%zu ISAs), [W2-S1a/S1b] fused tree & "
                "eval + P0-1 K=2048 coset-exhaustion Bostan, [W2-P1/P2/P3/MT] dual merges + "
                "P0-3/P1-2/P1-4 guards\n",
                active_isas.size());
}

// ============================================================================
// Wave C-4 Track C4-3B:
//   - a63-2 P2-1: Prepopulated-output alias rejection cleanup
//   - a63-2 §3.5: Opt-in root-spectrum preservation (GF8/GF16/GF32 + Dual + Par)
//   - a63-2 §3.10 E: Tight 1.75*M in-place merge scratch bound
//   - a63-5 §4.5: Adjoint R4 Q <= 32 batched 4*Q mul_vec_gf32 parity across ISAs
// ============================================================================

template <typename T>
void verify_wave_c4_root_spectrum_tier_t(serval::Tier tier,
                                         const std::vector<serval::IsaLevel>& active_isas,
                                         const std::vector<uint32_t>& ks_list,
                                         uint32_t coord_base,
                                         uint32_t coord_step) {
    using namespace serval;
    using namespace serval::poly;
    constexpr size_t kPlanes = sizeof(T);
    SplitMix64 rng(0xC43B0000ull ^ static_cast<uint64_t>(kPlanes));

    Workspace tree_ws(16u << 20u);
    Workspace scr_ws(16u << 20u);

    for (uint32_t ks : ks_list) {
        std::vector<uint32_t> coords(ks);
        for (uint32_t i = 0u; i < ks; ++i) {
            coords[i] = coord_base + i * coord_step;
        }
        tree_ws.reset();
        SparsePayloadTree<T> tree{};
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(build_sparse_payload_tree_gf8(coords.data(), ks, tree, tree_ws));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(build_sparse_payload_tree_gf16(coords.data(), ks, tree, tree_ws));
        } else {
            REQUIRE(build_sparse_payload_tree_gf32_fused(coords.data(), ks, tree, tree_ws));
        }
        REQUIRE(tree.valid());

        if (ks == 0u) {
            uint8_t dummy[64];
            std::memset(dummy, 0xA5, sizeof(dummy));
            const uint8_t* w0 = nullptr;
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(merge_sparse_payload_slab_root_spectrum_gf8(
                    tree, &w0, dummy, 64u, 0u, 16u, scr_ws, &get_kernels(), 0u));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                const auto wr = kernels::make_const_plane_rows2(&w0, &w0);
                const auto sl = kernels::make_slab2(dummy, dummy, 64u);
                REQUIRE(merge_sparse_payload_slab_root_spectrum_gf16(
                    tree, wr, sl, 0u, 16u, scr_ws, &get_kernels(), 0u));
            } else {
                const auto wr = kernels::make_const_plane_rows4(&w0, &w0, &w0, &w0);
                const auto sl = kernels::make_slab4(dummy, dummy, dummy, dummy, 64u);
                REQUIRE(merge_sparse_payload_slab_root_spectrum_gf32(
                    tree, wr, sl, 0u, 16u, scr_ws, &get_kernels(), 0u));
            }
            for (uint8_t b : dummy) {
                REQUIRE(b == 0xA5u);
            }
            continue;
        }

        const uint32_t M = next_pow2(ks);
        constexpr size_t kNBytes = 19u;
        const size_t kAlignedStride = align_up(kNBytes, kWorkspaceAlignment);

        std::vector<uint8_t> w_buf(kPlanes * ks * kAlignedStride, 0xCCu);
        std::vector<const uint8_t*> wp[4];
        for (size_t p = 0u; p < kPlanes; ++p) {
            wp[p].resize(ks);
            for (uint32_t r = 0u; r < ks; ++r) {
                uint8_t* ptr = w_buf.data() + (p * ks + r) * kAlignedStride;
                for (size_t b = 0u; b < kNBytes; ++b) {
                    ptr[b] = rng.next_u8();
                }
                wp[p][r] = ptr;
            }
        }

        // Reference: standard coefficient-domain merge -> zero-extend to M -> scalar FFT_0(M).
        std::vector<uint8_t> ref_coeff(kPlanes * M * kAlignedStride, 0x00u);
        scr_ws.reset();
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(merge_sparse_payload_slab_gf8(
                tree, wp[0].data(), ref_coeff.data(), kAlignedStride, 0u, kNBytes,
                scr_ws, &get_kernels(), M));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            const auto wr = kernels::make_const_plane_rows2(wp[0].data(), wp[1].data());
            const auto sl = kernels::make_slab2(
                ref_coeff.data(), ref_coeff.data() + M * kAlignedStride, kAlignedStride);
            REQUIRE(merge_sparse_payload_slab_gf16(
                tree, wr, sl, 0u, kNBytes, scr_ws, &get_kernels(), M));
        } else {
            const auto wr = kernels::make_const_plane_rows4(
                wp[0].data(), wp[1].data(), wp[2].data(), wp[3].data());
            const auto sl = kernels::make_slab4(
                ref_coeff.data(),
                ref_coeff.data() + M * kAlignedStride,
                ref_coeff.data() + 2u * M * kAlignedStride,
                ref_coeff.data() + 3u * M * kAlignedStride, kAlignedStride);
            REQUIRE(merge_sparse_payload_slab_gf32(
                tree, wr, sl, 0u, kNBytes, scr_ws, &get_kernels(), M));
        }
        // Explicitly zero rows [ks..M) of ref_coeff (in-place reuse may have dirtied [ks..M)).
        for (size_t p = 0u; p < kPlanes; ++p) {
            for (uint32_t r = ks; r < M; ++r) {
                std::memset(ref_coeff.data() + (p * M + r) * kAlignedStride, 0, kNBytes);
            }
        }

        std::vector<uint8_t> ref_spec(kPlanes * M * kNBytes, 0x00u);
        std::vector<T> col(M);
        for (size_t c = 0u; c < kNBytes; ++c) {
            for (uint32_t r = 0u; r < M; ++r) {
                T val = T{0};
                for (size_t p = 0u; p < kPlanes; ++p) {
                    val = static_cast<T>(
                        val | (static_cast<T>(ref_coeff[(p * M + r) * kAlignedStride + c]) << (8u * p)));
                }
                col[r] = val;
            }
            if (M > 1u) {
                if constexpr (std::is_same_v<T, uint8_t>) {
                    lch_fft_scalar_gf8(col.data(), M, uint8_t{0u});
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    lch_fft_scalar_gf16(col.data(), M, uint16_t{0u});
                } else {
                    lch_fft_scalar_gf32(col.data(), M, uint32_t{0u});
                }
            }
            for (uint32_t r = 0u; r < M; ++r) {
                for (size_t p = 0u; p < kPlanes; ++p) {
                    ref_spec[(p * M + r) * kNBytes + c] =
                        static_cast<uint8_t>((col[r] >> (8u * p)) & 0xFFu);
                }
            }
        }

        // Verify across all active host ISAs + kt == nullptr (in-place reuse AND non-reuse).
        auto run_and_check = [&](const kernels::KernelTable* kt, bool inplace_exact_ws) {
            if (inplace_exact_ws) {
                const size_t req_in = sparse_payload_merge_inplace_scratch_bytes(tier, ks, kNBytes);
                constexpr size_t kGuard = 64u;
                std::vector<uint8_t> raw(req_in + 2u * kGuard, 0xA5u);
                Workspace ext_ws = (req_in > 0u)
                                       ? Workspace::from_external(raw.data() + kGuard, req_in)
                                       : Workspace::from_external(nullptr, 0u);
                std::vector<uint8_t> out(kPlanes * M * kAlignedStride, 0x5Au);
                if constexpr (std::is_same_v<T, uint8_t>) {
                    REQUIRE(merge_sparse_payload_slab_root_spectrum_gf8(
                        tree, wp[0].data(), out.data(), kAlignedStride, 0u, kNBytes, ext_ws, kt, M));
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    const auto wr = kernels::make_const_plane_rows2(wp[0].data(), wp[1].data());
                    const auto sl = kernels::make_slab2(
                        out.data(), out.data() + M * kAlignedStride, kAlignedStride);
                    REQUIRE(merge_sparse_payload_slab_root_spectrum_gf16(
                        tree, wr, sl, 0u, kNBytes, ext_ws, kt, M));
                } else {
                    const auto wr = kernels::make_const_plane_rows4(
                        wp[0].data(), wp[1].data(), wp[2].data(), wp[3].data());
                    const auto sl = kernels::make_slab4(
                        out.data(),
                        out.data() + M * kAlignedStride,
                        out.data() + 2u * M * kAlignedStride,
                        out.data() + 3u * M * kAlignedStride, kAlignedStride);
                    REQUIRE(merge_sparse_payload_slab_root_spectrum_gf32(
                        tree, wr, sl, 0u, kNBytes, ext_ws, kt, M));
                }
                REQUIRE(ext_ws.used() == 0u);
                REQUIRE(ext_ws.heap_allocations() == 0u);
                for (size_t g = 0u; g < kGuard; ++g) {
                    REQUIRE(raw[g] == 0xA5u);
                    REQUIRE(raw[kGuard + req_in + g] == 0xA5u);
                }
                for (size_t p = 0u; p < kPlanes; ++p) {
                    for (uint32_t r = 0u; r < M; ++r) {
                        REQUIRE(std::memcmp(out.data() + (p * M + r) * kAlignedStride,
                                            ref_spec.data() + (p * M + r) * kNBytes, kNBytes) == 0);
                    }
                }
            } else {
                // Non-reuse with unaligned byte_begin = 3, unaligned out_row_stride = byte_end + 7,
                // verifying surrounding poison bytes [0..3) and [byte_end..stride) stay untouched!
                constexpr size_t kBegin = 3u;
                const size_t kEnd = kBegin + kNBytes;
                const size_t kUnalignedStride = kEnd + 7u;
                std::vector<uint8_t> w_off(kPlanes * ks * kUnalignedStride, 0x3Cu);
                std::vector<const uint8_t*> wp_off[4];
                for (size_t p = 0u; p < kPlanes; ++p) {
                    wp_off[p].resize(ks);
                    for (uint32_t r = 0u; r < ks; ++r) {
                        uint8_t* dst = w_off.data() + (p * ks + r) * kUnalignedStride;
                        std::memcpy(dst + kBegin, wp[p][r], kNBytes);
                        wp_off[p][r] = dst;
                    }
                }
                std::vector<uint8_t> out(kPlanes * M * kUnalignedStride, 0xA5u);
                scr_ws.reset();
                if constexpr (std::is_same_v<T, uint8_t>) {
                    REQUIRE(merge_sparse_payload_slab_root_spectrum_gf8(
                        tree, wp_off[0].data(), out.data(), kUnalignedStride,
                        kBegin, kEnd, scr_ws, kt, 0u));
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    const auto wr = kernels::make_const_plane_rows2(wp_off[0].data(), wp_off[1].data());
                    const auto sl = kernels::make_slab2(
                        out.data(), out.data() + M * kUnalignedStride, kUnalignedStride);
                    REQUIRE(merge_sparse_payload_slab_root_spectrum_gf16(
                        tree, wr, sl, kBegin, kEnd, scr_ws, kt, 0u));
                } else {
                    const auto wr = kernels::make_const_plane_rows4(
                        wp_off[0].data(), wp_off[1].data(), wp_off[2].data(), wp_off[3].data());
                    const auto sl = kernels::make_slab4(
                        out.data(),
                        out.data() + M * kUnalignedStride,
                        out.data() + 2u * M * kUnalignedStride,
                        out.data() + 3u * M * kUnalignedStride, kUnalignedStride);
                    REQUIRE(merge_sparse_payload_slab_root_spectrum_gf32(
                        tree, wr, sl, kBegin, kEnd, scr_ws, kt, 0u));
                }
                for (size_t p = 0u; p < kPlanes; ++p) {
                    for (uint32_t r = 0u; r < M; ++r) {
                        const uint8_t* row = out.data() + (p * M + r) * kUnalignedStride;
                        for (size_t b = 0u; b < kBegin; ++b) {
                            REQUIRE(row[b] == 0xA5u);
                        }
                        REQUIRE(std::memcmp(row + kBegin,
                                            ref_spec.data() + (p * M + r) * kNBytes, kNBytes) == 0);
                        for (size_t b = kEnd; b < kUnalignedStride; ++b) {
                            REQUIRE(row[b] == 0xA5u);
                        }
                    }
                }
            }
        };

        // Always verify all ISAs on key representative sizes (and default ISA + Scalar + nullptr on all).
        const bool all_isa_case = (ks <= 65u || ks == 256u || ks == 513u);
        if (all_isa_case) {
            for (IsaLevel isa : active_isas) {
                ScopedIsaOverride guard(isa);
                REQUIRE(get_kernels().isa == isa);
                run_and_check(&get_kernels(), true);
                run_and_check(&get_kernels(), false);
            }
        } else {
            run_and_check(&get_kernels(), true);
            run_and_check(&get_kernels(), false);
        }
        run_and_check(nullptr, true);
        run_and_check(nullptr, false);

        // Validation rejections: dst_row_cap in [ks, M) MUST fail (both byte_begin==0 and >0)!
        if (ks < M) {
            std::vector<uint8_t> out(kPlanes * M * kAlignedStride, 0x5Au);
            for (size_t bb : {size_t{0u}, size_t{2u}}) {
                const size_t be = bb + kNBytes;
                scr_ws.reset();
                if constexpr (std::is_same_v<T, uint8_t>) {
                    REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf8(
                        tree, wp[0].data(), out.data(), kAlignedStride, bb, be, scr_ws,
                        &get_kernels(), ks));
                    REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf8(
                        tree, wp[0].data(), out.data(), kAlignedStride, bb, be, scr_ws,
                        &get_kernels(), M - 1u));
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    const auto wr = kernels::make_const_plane_rows2(wp[0].data(), wp[1].data());
                    const auto sl = kernels::make_slab2(
                        out.data(), out.data() + M * kAlignedStride, kAlignedStride);
                    REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf16(
                        tree, wr, sl, bb, be, scr_ws, &get_kernels(), ks));
                    REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf16(
                        tree, wr, sl, bb, be, scr_ws, &get_kernels(), M - 1u));
                } else {
                    const auto wr = kernels::make_const_plane_rows4(
                        wp[0].data(), wp[1].data(), wp[2].data(), wp[3].data());
                    const auto sl = kernels::make_slab4(
                        out.data(), out.data() + M * kAlignedStride,
                        out.data() + 2u * M * kAlignedStride,
                        out.data() + 3u * M * kAlignedStride, kAlignedStride);
                    REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf32(
                        tree, wr, sl, bb, be, scr_ws, &get_kernels(), ks));
                    REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf32(
                        tree, wr, sl, bb, be, scr_ws, &get_kernels(), M - 1u));
                }
            }
        }
        // Stride < byte_end rejected when M > 1.
        if (M > 1u) {
            std::vector<uint8_t> out(kPlanes * M * kAlignedStride, 0x5Au);
            scr_ws.reset();
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf8(
                    tree, wp[0].data(), out.data(), kNBytes - 1u, 0u, kNBytes, scr_ws,
                    &get_kernels(), M));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                const auto wr = kernels::make_const_plane_rows2(wp[0].data(), wp[1].data());
                const auto sl = kernels::make_slab2(
                    out.data(), out.data() + M * kAlignedStride, kNBytes - 1u);
                REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf16(
                    tree, wr, sl, 0u, kNBytes, scr_ws, &get_kernels(), M));
            } else {
                const auto wr = kernels::make_const_plane_rows4(
                    wp[0].data(), wp[1].data(), wp[2].data(), wp[3].data());
                const auto sl = kernels::make_slab4(
                    out.data(), out.data() + M * kAlignedStride,
                    out.data() + 2u * M * kAlignedStride,
                    out.data() + 3u * M * kAlignedStride, kNBytes - 1u);
                REQUIRE(!merge_sparse_payload_slab_root_spectrum_gf32(
                    tree, wr, sl, 0u, kNBytes, scr_ws, &get_kernels(), M));
            }
        }

        // End-to-end Tier32 Mode 1 upper-half reconstruction oracle (T = 2*M and T = 4*M):
        //   out[0..M) = N(V_M) -> copy to [M..2M) -> IFFT_0(M) -> FFT_{omega(c*M)}(M)
        //   must match FFT_0(zero_extend(coeff, T)) bit-for-bit on ALL T rows!
        if constexpr (std::is_same_v<T, uint32_t>) {
            if (ks == 1u || ks == 3u || ks == 8u || ks == 9u || ks == 17u ||
                ks == 33u || ks == 65u || ks == 257u || ks == 513u) {
                for (uint32_t mult : {2u, 4u}) {
                    const uint32_t T_dom = M * mult;
                    const uint32_t log_m = floor_log2(M);
                    std::vector<uint8_t> buf(4u * T_dom * kAlignedStride, 0xA5u);
                    const auto wr = kernels::make_const_plane_rows4(
                        wp[0].data(), wp[1].data(), wp[2].data(), wp[3].data());
                    const auto sl = kernels::make_slab4(
                        buf.data(), buf.data() + T_dom * kAlignedStride,
                        buf.data() + 2u * T_dom * kAlignedStride,
                        buf.data() + 3u * T_dom * kAlignedStride, kAlignedStride);
                    scr_ws.reset();
                    const KernelTable& kt = get_kernels();
                    REQUIRE(merge_sparse_payload_slab_root_spectrum_gf32(
                        tree, wr, sl, 0u, kNBytes, scr_ws, &kt, T_dom));

                    // Reconstruct cosets c = 1..mult-1 via M-point IFFT_0 + shifted FFTs.
                    std::vector<uint8_t> coeff_m(4u * M * kAlignedStride, 0u);
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        std::memcpy(coeff_m.data() + p * M * kAlignedStride,
                                    sl.p[p], static_cast<size_t>(M) * kAlignedStride);
                    }
                    const auto cm = kernels::make_slab4(
                        coeff_m.data(), coeff_m.data() + M * kAlignedStride,
                        coeff_m.data() + 2u * M * kAlignedStride,
                        coeff_m.data() + 3u * M * kAlignedStride, kAlignedStride);
                    if (log_m > 0u) {
                        kt.ifft_gf16(kernels::make_slab2(cm.p[0], cm.p[1], kAlignedStride),
                                     log_m, uint16_t{0u}, 0u, kNBytes);
                        kt.ifft_gf16(kernels::make_slab2(cm.p[2], cm.p[3], kAlignedStride),
                                     log_m, uint16_t{0u}, 0u, kNBytes);
                    }
                    for (uint32_t c = 1u; c < mult; ++c) {
                        const auto dst_c = kernels::slab_row_offset(sl, static_cast<size_t>(c) * M);
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            std::memcpy(dst_c.p[p], cm.p[p],
                                        static_cast<size_t>(M) * kAlignedStride);
                        }
                        if (log_m > 0u) {
                            const uint16_t sh = static_cast<uint16_t>(omega32(c * M));
                            kt.fft_gf16(kernels::make_slab2(dst_c.p[0], dst_c.p[1], kAlignedStride),
                                        log_m, sh, 0u, kNBytes);
                            kt.fft_gf16(kernels::make_slab2(dst_c.p[2], dst_c.p[3], kAlignedStride),
                                        log_m, sh, 0u, kNBytes);
                        }
                    }

                    // Reference: direct T_dom-point scalar FFT_0 of zero-extended ref_coeff.
                    std::vector<uint32_t> full_col(T_dom);
                    for (size_t b = 0u; b < kNBytes; ++b) {
                        std::fill(full_col.begin(), full_col.end(), 0u);
                        for (uint32_t r = 0u; r < ks; ++r) {
                            full_col[r] = gf32_pack4(
                                ref_coeff[(0u * M + r) * kAlignedStride + b],
                                ref_coeff[(1u * M + r) * kAlignedStride + b],
                                ref_coeff[(2u * M + r) * kAlignedStride + b],
                                ref_coeff[(3u * M + r) * kAlignedStride + b]);
                        }
                        lch_fft_scalar_gf32(full_col.data(), T_dom, uint32_t{0u});
                        for (uint32_t r = 0u; r < T_dom; ++r) {
                            const uint32_t got = gf32_pack4(
                                sl.p[0][r * kAlignedStride + b],
                                sl.p[1][r * kAlignedStride + b],
                                sl.p[2][r * kAlignedStride + b],
                                sl.p[3][r * kAlignedStride + b]);
                            REQUIRE(got == full_col[r]);
                        }
                    }
                }
            }
        }
    }
}

// Helper: build a valid balanced midpoint `SubproductTree<T>` with singleton leaves (`deg == 1`,
// or optional `left_leaf_cap` on the root's left child) to test `build_sparse_payload_tree_from_tree_gf*`
// and universal `sparse_payload_merge_inplace_scratch_bytes` bounds (Astra-6.3 #1622 P0-1).
template <typename T>
struct OwnedSubproductTree {
    std::vector<T> roots;
    std::vector<uint32_t> node_begin;
    std::vector<uint32_t> node_end;
    std::vector<uint32_t> left_child;
    std::vector<uint32_t> right_child;
    std::vector<size_t> poly_offset;
    std::vector<T> poly_pool;
    serval::poly::SubproductTree<T> view{};

    void build_rec(uint32_t u, uint32_t lo, uint32_t hi, uint32_t leaf_cap,
                   serval::Workspace& scratch) {
        node_begin[u] = lo;
        node_end[u] = hi;
        const uint32_t deg = hi - lo;
        if (deg <= leaf_cap) {
            left_child[u] = serval::poly::SubproductTree<T>::kNoChild;
            right_child[u] = serval::poly::SubproductTree<T>::kNoChild;
            poly_offset[u] = poly_pool.size();
            poly_pool.resize(poly_offset[u] + static_cast<size_t>(deg) + 1u, T{0});
            if (deg == 1u) {
                poly_pool[poly_offset[u]] = roots[lo];
                poly_pool[poly_offset[u] + 1u] = T{1};
            } else {
                serval::poly::SubproductTree<T> tmp{};
                serval::Workspace::Scope sc(scratch);
                if constexpr (std::is_same_v<T, uint8_t>) {
                    REQUIRE(serval::poly::build_subproduct_tree_gf8(roots.data() + lo, deg, tmp, scratch));
                } else if constexpr (std::is_same_v<T, uint16_t>) {
                    REQUIRE(serval::poly::build_subproduct_tree_gf16(roots.data() + lo, deg, tmp, scratch));
                } else {
                    REQUIRE(serval::poly::build_subproduct_tree_gf32(roots.data() + lo, deg, tmp, scratch));
                }
                std::memcpy(poly_pool.data() + poly_offset[u], tmp.root_poly(),
                            (static_cast<size_t>(deg) + 1u) * sizeof(T));
            }
            return;
        }
        const uint32_t mid = lo + (deg >> 1u);
        const uint32_t lc = static_cast<uint32_t>(node_begin.size());
        node_begin.push_back(0u);
        node_end.push_back(0u);
        left_child.push_back(serval::poly::SubproductTree<T>::kNoChild);
        right_child.push_back(serval::poly::SubproductTree<T>::kNoChild);
        poly_offset.push_back(0u);
        const uint32_t rc = static_cast<uint32_t>(node_begin.size());
        node_begin.push_back(0u);
        node_end.push_back(0u);
        left_child.push_back(serval::poly::SubproductTree<T>::kNoChild);
        right_child.push_back(serval::poly::SubproductTree<T>::kNoChild);
        poly_offset.push_back(0u);
        left_child[u] = lc;
        right_child[u] = rc;

        build_rec(lc, lo, mid, (u == 0u && leaf_cap > 1u) ? leaf_cap : 1u, scratch);
        build_rec(rc, mid, hi, 1u, scratch);

        poly_offset[u] = poly_pool.size();
        poly_pool.resize(poly_offset[u] + static_cast<size_t>(deg) + 1u, T{0});
        const uint32_t dl = mid - lo;
        const uint32_t dr = hi - mid;
        serval::Workspace::Scope sc(scratch);
        if constexpr (std::is_same_v<T, uint8_t>) {
            REQUIRE(serval::poly::poly_mul_monic_novel_gf8(
                poly_pool.data() + poly_offset[lc], dl,
                poly_pool.data() + poly_offset[rc], dr,
                poly_pool.data() + poly_offset[u], scratch));
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            REQUIRE(serval::poly::poly_mul_monic_novel_gf16(
                poly_pool.data() + poly_offset[lc], dl,
                poly_pool.data() + poly_offset[rc], dr,
                poly_pool.data() + poly_offset[u], scratch));
        } else {
            REQUIRE(serval::poly::poly_mul_monic_novel_gf32(
                poly_pool.data() + poly_offset[lc], dl,
                poly_pool.data() + poly_offset[rc], dr,
                poly_pool.data() + poly_offset[u], scratch));
        }
    }

    void build(const std::vector<T>& r_in, uint32_t root_left_leaf_cap, serval::Workspace& scratch) {
        roots = r_in;
        const uint32_t n = static_cast<uint32_t>(roots.size());
        node_begin.assign(1u, 0u);
        node_end.assign(1u, n);
        left_child.assign(1u, serval::poly::SubproductTree<T>::kNoChild);
        right_child.assign(1u, serval::poly::SubproductTree<T>::kNoChild);
        poly_offset.assign(1u, 0u);
        poly_pool.clear();
        if (root_left_leaf_cap > 1u && n > 1u) {
            const uint32_t mid = n >> 1u;
            node_begin.push_back(0u); node_end.push_back(0u);
            left_child.push_back(serval::poly::SubproductTree<T>::kNoChild);
            right_child.push_back(serval::poly::SubproductTree<T>::kNoChild);
            poly_offset.push_back(0u);
            node_begin.push_back(0u); node_end.push_back(0u);
            left_child.push_back(serval::poly::SubproductTree<T>::kNoChild);
            right_child.push_back(serval::poly::SubproductTree<T>::kNoChild);
            poly_offset.push_back(0u);
            left_child[0] = 1u;
            right_child[0] = 2u;
            build_rec(1u, 0u, mid, root_left_leaf_cap, scratch);
            build_rec(2u, mid, n, 1u, scratch);
            poly_offset[0] = poly_pool.size();
            poly_pool.resize(poly_offset[0] + static_cast<size_t>(n) + 1u, T{0});
            serval::Workspace::Scope sc(scratch);
            if constexpr (std::is_same_v<T, uint8_t>) {
                REQUIRE(serval::poly::poly_mul_monic_novel_gf8(
                    poly_pool.data() + poly_offset[1], mid,
                    poly_pool.data() + poly_offset[2], n - mid,
                    poly_pool.data() + poly_offset[0], scratch));
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                REQUIRE(serval::poly::poly_mul_monic_novel_gf16(
                    poly_pool.data() + poly_offset[1], mid,
                    poly_pool.data() + poly_offset[2], n - mid,
                    poly_pool.data() + poly_offset[0], scratch));
            } else {
                REQUIRE(serval::poly::poly_mul_monic_novel_gf32(
                    poly_pool.data() + poly_offset[1], mid,
                    poly_pool.data() + poly_offset[2], n - mid,
                    poly_pool.data() + poly_offset[0], scratch));
            }
        } else {
            build_rec(0u, 0u, n, 1u, scratch);
        }
        view.num_roots = n;
        view.num_nodes = static_cast<uint32_t>(node_begin.size());
        view.roots = roots.data();
        view.node_begin = node_begin.data();
        view.node_end = node_end.data();
        view.left_child = left_child.data();
        view.right_child = right_child.data();
        view.poly_offset = poly_offset.data();
        view.poly_pool = poly_pool.data();
        REQUIRE(view.valid());
    }
};

void test_wave_c4() {
    using namespace serval;
    using namespace serval::poly;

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
    std::vector<IsaLevel> active_isas;
    for (IsaLevel isa : all_isas) {
        if (isa_supported(isa)) {
            active_isas.push_back(isa);
        }
    }
    REQUIRE(!active_isas.empty() && active_isas[0] == IsaLevel::Scalar);

    ThreadPool pool8(8u);
    SplitMix64 rng(0xC43B2026CAFE0001ull);

    // 1. a63-2 P2-1: Prepopulated-output alias rejection clears BOTH output trees while
    //    leaving caller workspace marks completely untouched (all 3 alias shapes, eff in {1, 8}).
    {
        constexpr uint32_t kN = 64u;
        std::vector<uint32_t> lc(kN), rc(kN);
        for (uint32_t i = 0u; i < kN; ++i) {
            lc[i] = 0x12000000u + i * 11u;
            rc[i] = 0x13000000u + i * 13u + 1u;
        }
        const size_t tws = sparse_payload_tree_workspace_bytes(Tier::Tier32, kN) + 8192u;
        Workspace backing_l(tws), backing_r(tws);
        SparsePayloadTree<uint32_t> proto_l{}, proto_r{};
        REQUIRE(build_sparse_payload_tree_gf32_fused(lc.data(), kN, proto_l, backing_l));
        REQUIRE(build_sparse_payload_tree_gf32_fused(rc.data(), kN, proto_r, backing_r));
        REQUIRE(proto_l.valid() && proto_r.valid());

        auto require_cleared_tree = [](const SparsePayloadTree<uint32_t>& t) {
            REQUIRE(!t.valid());
            REQUIRE(t.scalar_tree.num_roots == 0u);
            REQUIRE(t.scalar_tree.num_nodes == 0u);
            REQUIRE(t.scalar_tree.roots == nullptr);
            REQUIRE(t.scalar_tree.poly_pool == nullptr);
            REQUIRE(t.freq_pool == nullptr);
            REQUIRE(t.leaf_mat_pool == nullptr);
            REQUIRE(t.freq_pool_elems == 0u);
            REQUIRE(t.leaf_mat_pool_elems == 0u);
            REQUIRE(!t.has_multi_leaf);
            REQUIRE(!t.absorbed_r4_polys_omitted);
        };

        for (uint32_t eff_t : {1u, 8u}) {
            // (a) Identical output trees (&left_tree == &right_tree), disjoint workspaces with marks.
            {
                Workspace ws_l(tws), ws_r(tws);
                REQUIRE(ws_l.alloc<uint8_t>(128u) != nullptr);
                REQUIRE(ws_r.alloc<uint8_t>(256u) != nullptr);
                const Workspace::Mark mark_l = ws_l.mark();
                const Workspace::Mark mark_r = ws_r.mark();
                SparsePayloadTree<uint32_t> aliased = proto_l;
                REQUIRE(aliased.valid());
                REQUIRE(!build_two_sparse_payload_trees_gf32_par(
                    lc.data(), kN, rc.data(), kN, aliased, ws_l, aliased, ws_r,
                    pool8.parallel_for_fn(), eff_t));
                require_cleared_tree(aliased);
                REQUIRE(ws_l.mark().offset == mark_l.offset);
                REQUIRE(ws_l.mark().generation == mark_l.generation);
                REQUIRE(ws_r.mark().offset == mark_r.offset);
                REQUIRE(ws_r.mark().generation == mark_r.generation);
            }
            // (b) Identical workspaces (&ws_left == &ws_right), distinct prepopulated valid trees.
            {
                Workspace ws_shared(tws);
                REQUIRE(ws_shared.alloc<uint8_t>(192u) != nullptr);
                const Workspace::Mark mark_s = ws_shared.mark();
                SparsePayloadTree<uint32_t> tl = proto_l;
                SparsePayloadTree<uint32_t> tr = proto_r;
                REQUIRE(tl.valid() && tr.valid());
                REQUIRE(!build_two_sparse_payload_trees_gf32_par(
                    lc.data(), kN, rc.data(), kN, tl, ws_shared, tr, ws_shared,
                    pool8.parallel_for_fn(), eff_t));
                require_cleared_tree(tl);
                require_cleared_tree(tr);
                REQUIRE(ws_shared.mark().offset == mark_s.offset);
                REQUIRE(ws_shared.mark().generation == mark_s.generation);
            }
            // (c) Partially overlapping external workspaces, distinct prepopulated valid trees.
            {
                std::vector<uint8_t> raw(tws * 2u, 0xA5u);
                Workspace ws_ov1 = Workspace::from_external(raw.data(), tws + 4096u);
                Workspace ws_ov2 = Workspace::from_external(raw.data() + tws - 4096u, tws);
                REQUIRE(ws_ov1.alloc<uint8_t>(128u) != nullptr);
                REQUIRE(ws_ov2.alloc<uint8_t>(320u) != nullptr);
                const Workspace::Mark mark_1 = ws_ov1.mark();
                const Workspace::Mark mark_2 = ws_ov2.mark();
                SparsePayloadTree<uint32_t> tl = proto_l;
                SparsePayloadTree<uint32_t> tr = proto_r;
                REQUIRE(tl.valid() && tr.valid());
                REQUIRE(!build_two_sparse_payload_trees_gf32_par(
                    lc.data(), kN, rc.data(), kN, tl, ws_ov1, tr, ws_ov2,
                    pool8.parallel_for_fn(), eff_t));
                require_cleared_tree(tl);
                require_cleared_tree(tr);
                REQUIRE(ws_ov1.mark().offset == mark_1.offset);
                REQUIRE(ws_ov1.mark().generation == mark_1.generation);
                REQUIRE(ws_ov2.mark().offset == mark_2.offset);
                REQUIRE(ws_ov2.mark().generation == mark_2.generation);
            }
        }
    }

    // 2. a63-2 §3.10 E + Astra-6.3 #1622 P0-1: `sparse_payload_merge_inplace_scratch_bytes`
    //    exact bounds across ALL valid balanced midpoint trees (both standard & singleton-leaf
    //    `build_sparse_payload_tree_from_tree_gf*`), exact saturation, invalid tier, GF8/GF16/GF32
    //    output verification with 0xA5 guards!
    {
        REQUIRE(sparse_payload_merge_inplace_scratch_bytes(static_cast<Tier>(99), 64u, 128u) == 0u);
        for (Tier t : {Tier::Tier8, Tier::Tier16, Tier::Tier32}) {
            REQUIRE(sparse_payload_merge_inplace_scratch_bytes(t, 0u, 128u) == 0u);
            REQUIRE(sparse_payload_merge_inplace_scratch_bytes(t, 1u, 128u) == 0u);
            REQUIRE(sparse_payload_merge_inplace_scratch_bytes(t, 64u, 0u) == 0u);
            for (uint32_t ks : {2u, 3u, 8u, 9u, 16u, 17u, 18u, 32u, 33u, 64u, 65u, 128u}) {
                const size_t b_in = sparse_payload_merge_inplace_scratch_bytes(t, ks, 352u);
                const size_t b_gen = sparse_payload_merge_scratch_bytes(t, ks, 352u);
                const size_t S = static_cast<size_t>(next_pow2(ks));
                const size_t exp_rows = (ks < 18u) ? (2u * S - 2u) : ((S >> 2u) * 7u);
                const size_t exp_bytes = align_up(exp_rows * tier_planes(t) * 384u + 16384u,
                                                  kWorkspaceAlignment);
                REQUIRE(b_in == exp_bytes);
                REQUIRE(b_in > 0u);
                REQUIRE(b_in < b_gen);
            }
        }
        // Exact kSatMaxWsBytes overflow saturation check.
        const size_t kExpectedSat = std::numeric_limits<size_t>::max() & ~(kWorkspaceAlignment - 1u);
        REQUIRE(sparse_payload_merge_inplace_scratch_bytes(
                    Tier::Tier32, 1024u, std::numeric_limits<size_t>::max() - 10u) == kExpectedSat);
        REQUIRE(sparse_payload_merge_inplace_scratch_bytes(
                    Tier::Tier32, 1024u, std::numeric_limits<size_t>::max() / 4u) == kExpectedSat);

        // Exact-capacity coefficient-returning in-place merge across GF8, GF16, GF32 with
        // bit-exact output verification and 0xA5 guard bands!
        auto verify_inplace_coeff_tier = [&](auto tag_val, Tier tier,
                                             const std::vector<uint32_t>& ks_vec,
                                             uint32_t base, uint32_t step) {
            using TT = decltype(tag_val);
            constexpr size_t kPlanes = sizeof(TT);
            constexpr size_t kSlab = 13u;
            const size_t kStride = align_up(kSlab, kWorkspaceAlignment);
            Workspace tws_tmp(8u << 20u);
            Workspace ref_scr(8u << 20u);
            for (uint32_t ks : ks_vec) {
                const uint32_t M = next_pow2(ks);
                std::vector<uint32_t> coords(ks);
                for (uint32_t i = 0u; i < ks; ++i) {
                    coords[i] = base + i * step;
                }
                tws_tmp.reset();
                SparsePayloadTree<TT> tr{};
                if constexpr (std::is_same_v<TT, uint8_t>) {
                    REQUIRE(build_sparse_payload_tree_gf8(coords.data(), ks, tr, tws_tmp));
                } else if constexpr (std::is_same_v<TT, uint16_t>) {
                    REQUIRE(build_sparse_payload_tree_gf16(coords.data(), ks, tr, tws_tmp));
                } else {
                    REQUIRE(build_sparse_payload_tree_gf32_fused(coords.data(), ks, tr, tws_tmp));
                }
                std::vector<uint8_t> in_b(kPlanes * ks * kStride, 0u);
                std::vector<const uint8_t*> ip[4];
                for (size_t p = 0u; p < kPlanes; ++p) {
                    ip[p].resize(ks);
                    for (uint32_t r = 0u; r < ks; ++r) {
                        uint8_t* ptr = in_b.data() + (p * ks + r) * kStride;
                        for (size_t b = 0u; b < kSlab; ++b) {
                            ptr[b] = rng.next_u8();
                        }
                        ip[p][r] = ptr;
                    }
                }
                std::vector<uint8_t> ref_out(kPlanes * ks * kStride, 0x33u);
                ref_scr.reset();
                if constexpr (std::is_same_v<TT, uint8_t>) {
                    REQUIRE(merge_sparse_payload_slab_gf8(
                        tr, ip[0].data(), ref_out.data(), kStride, 0u, kSlab, ref_scr, &get_kernels(), 0u));
                } else if constexpr (std::is_same_v<TT, uint16_t>) {
                    const auto wr = kernels::make_const_plane_rows2(ip[0].data(), ip[1].data());
                    const auto sl = kernels::make_slab2(ref_out.data(), ref_out.data() + ks * kStride, kStride);
                    REQUIRE(merge_sparse_payload_slab_gf16(tr, wr, sl, 0u, kSlab, ref_scr, &get_kernels(), 0u));
                } else {
                    const auto wr = kernels::make_const_plane_rows4(
                        ip[0].data(), ip[1].data(), ip[2].data(), ip[3].data());
                    const auto sl = kernels::make_slab4(
                        ref_out.data(), ref_out.data() + ks * kStride,
                        ref_out.data() + 2u * ks * kStride, ref_out.data() + 3u * ks * kStride, kStride);
                    REQUIRE(merge_sparse_payload_slab_gf32(tr, wr, sl, 0u, kSlab, ref_scr, &get_kernels(), 0u));
                }

                std::vector<uint8_t> out_b(kPlanes * M * kStride, 0x77u);
                const size_t req = sparse_payload_merge_inplace_scratch_bytes(tier, ks, kSlab);
                constexpr size_t kGuard = 64u;
                std::vector<uint8_t> raw(req + 2u * kGuard, 0xA5u);
                Workspace ext_ws = (req > 0u) ? Workspace::from_external(raw.data() + kGuard, req)
                                              : Workspace::from_external(nullptr, 0u);
                if constexpr (std::is_same_v<TT, uint8_t>) {
                    REQUIRE(merge_sparse_payload_slab_gf8(
                        tr, ip[0].data(), out_b.data(), kStride, 0u, kSlab, ext_ws, &get_kernels(), M));
                } else if constexpr (std::is_same_v<TT, uint16_t>) {
                    const auto wr = kernels::make_const_plane_rows2(ip[0].data(), ip[1].data());
                    const auto sl = kernels::make_slab2(out_b.data(), out_b.data() + M * kStride, kStride);
                    REQUIRE(merge_sparse_payload_slab_gf16(tr, wr, sl, 0u, kSlab, ext_ws, &get_kernels(), M));
                } else {
                    const auto wr = kernels::make_const_plane_rows4(
                        ip[0].data(), ip[1].data(), ip[2].data(), ip[3].data());
                    const auto sl = kernels::make_slab4(
                        out_b.data(), out_b.data() + M * kStride,
                        out_b.data() + 2u * M * kStride, out_b.data() + 3u * M * kStride, kStride);
                    REQUIRE(merge_sparse_payload_slab_gf32(tr, wr, sl, 0u, kSlab, ext_ws, &get_kernels(), M));
                }
                REQUIRE(ext_ws.used() == 0u);
                REQUIRE(ext_ws.heap_allocations() == 0u);
                for (size_t g = 0u; g < kGuard; ++g) {
                    REQUIRE(raw[g] == 0xA5u);
                    REQUIRE(raw[kGuard + req + g] == 0xA5u);
                }
                for (size_t p = 0u; p < kPlanes; ++p) {
                    for (uint32_t r = 0u; r < ks; ++r) {
                        REQUIRE(std::memcmp(out_b.data() + (p * M + r) * kStride,
                                            ref_out.data() + (p * ks + r) * kStride, kSlab) == 0);
                    }
                }
            }
        };
        verify_inplace_coeff_tier(uint8_t{0}, Tier::Tier8,
                                  {1u, 2u, 8u, 9u, 16u, 17u, 18u, 33u, 65u, 128u}, 128u, 1u);
        verify_inplace_coeff_tier(uint16_t{0}, Tier::Tier16,
                                  {1u, 2u, 8u, 9u, 16u, 17u, 18u, 33u, 65u, 257u}, 1024u, 17u);
        verify_inplace_coeff_tier(uint32_t{0}, Tier::Tier32,
                                  {1u, 2u, 8u, 9u, 16u, 17u, 18u, 32u, 33u, 64u, 65u, 68u, 128u, 257u, 1024u},
                                  0x30000000u, 29u);

        // Astra-6.3 #1622 P0-1 Regression: Singleton-leaf & mixed caller-supplied SubproductTrees
        // via `build_sparse_payload_tree_from_tree_gf*` with EXACT `sparse_payload_merge_inplace_scratch_bytes`!
        auto verify_singleton_tree_exact_inplace = [&](auto tag_val, Tier tier, uint32_t ks,
                                                       size_t slab_bytes, uint32_t left_leaf_cap,
                                                       uint32_t base, uint32_t step) {
            using TT = decltype(tag_val);
            constexpr size_t kPlanes = sizeof(TT);
            const uint32_t M = next_pow2(ks);
            const size_t kStride = align_up(slab_bytes, kWorkspaceAlignment);
            std::vector<TT> roots(ks);
            for (uint32_t i = 0u; i < ks; ++i) {
                roots[i] = TestField<TT>::omega(base + i * step);
            }
            Workspace build_ws(8u << 20u);
            OwnedSubproductTree<TT> st_owned{};
            st_owned.build(roots, left_leaf_cap, build_ws);
            SparsePayloadTree<TT> spt{};
            if constexpr (std::is_same_v<TT, uint8_t>) {
                REQUIRE(build_sparse_payload_tree_from_tree_gf8(st_owned.view, spt, build_ws));
            } else if constexpr (std::is_same_v<TT, uint16_t>) {
                REQUIRE(build_sparse_payload_tree_from_tree_gf16(st_owned.view, spt, build_ws));
            } else {
                REQUIRE(build_sparse_payload_tree_from_tree_gf32(st_owned.view, spt, build_ws));
            }
            REQUIRE(spt.valid());

            std::vector<uint8_t> in_b(kPlanes * ks * kStride, 0u);
            std::vector<const uint8_t*> ip[4];
            for (size_t p = 0u; p < kPlanes; ++p) {
                ip[p].resize(ks);
                for (uint32_t r = 0u; r < ks; ++r) {
                    uint8_t* ptr = in_b.data() + (p * ks + r) * kStride;
                    for (size_t b = 0u; b < slab_bytes; ++b) {
                        ptr[b] = rng.next_u8();
                    }
                    ip[p][r] = ptr;
                }
            }

            Workspace ref_ws(sparse_payload_merge_scratch_bytes(tier, ks, slab_bytes));
            std::vector<uint8_t> ref_c(kPlanes * M * kStride, 0u);
            std::vector<uint8_t> ref_s(kPlanes * M * kStride, 0u);
            if constexpr (std::is_same_v<TT, uint8_t>) {
                REQUIRE(merge_sparse_payload_slab_gf8(
                    spt, ip[0].data(), ref_c.data(), kStride, 0u, slab_bytes, ref_ws, &get_kernels(), M));
                ref_ws.reset();
                REQUIRE(merge_sparse_payload_slab_root_spectrum_gf8(
                    spt, ip[0].data(), ref_s.data(), kStride, 0u, slab_bytes, ref_ws, &get_kernels(), M));
            } else if constexpr (std::is_same_v<TT, uint16_t>) {
                const auto wr = kernels::make_const_plane_rows2(ip[0].data(), ip[1].data());
                const auto sl_c = kernels::make_slab2(ref_c.data(), ref_c.data() + M * kStride, kStride);
                const auto sl_s = kernels::make_slab2(ref_s.data(), ref_s.data() + M * kStride, kStride);
                REQUIRE(merge_sparse_payload_slab_gf16(spt, wr, sl_c, 0u, slab_bytes, ref_ws, &get_kernels(), M));
                ref_ws.reset();
                REQUIRE(merge_sparse_payload_slab_root_spectrum_gf16(spt, wr, sl_s, 0u, slab_bytes, ref_ws, &get_kernels(), M));
            } else {
                const auto wr = kernels::make_const_plane_rows4(
                    ip[0].data(), ip[1].data(), ip[2].data(), ip[3].data());
                const auto sl_c = kernels::make_slab4(
                    ref_c.data(), ref_c.data() + M * kStride,
                    ref_c.data() + 2u * M * kStride, ref_c.data() + 3u * M * kStride, kStride);
                const auto sl_s = kernels::make_slab4(
                    ref_s.data(), ref_s.data() + M * kStride,
                    ref_s.data() + 2u * M * kStride, ref_s.data() + 3u * M * kStride, kStride);
                REQUIRE(merge_sparse_payload_slab_gf32(spt, wr, sl_c, 0u, slab_bytes, ref_ws, &get_kernels(), M));
                ref_ws.reset();
                REQUIRE(merge_sparse_payload_slab_root_spectrum_gf32(spt, wr, sl_s, 0u, slab_bytes, ref_ws, &get_kernels(), M));
            }

            const size_t req = sparse_payload_merge_inplace_scratch_bytes(tier, ks, slab_bytes);
            constexpr size_t kGuard = 64u;
            std::vector<uint8_t> raw(req + 2u * kGuard, 0xA5u);
            for (bool spec_mode : {false, true}) {
                Workspace ext_ws = Workspace::from_external(raw.data() + kGuard, req);
                std::vector<uint8_t> got(kPlanes * M * kStride, 0x5Au);
                if constexpr (std::is_same_v<TT, uint8_t>) {
                    REQUIRE((spec_mode ? merge_sparse_payload_slab_root_spectrum_gf8
                                       : merge_sparse_payload_slab_gf8)(
                        spt, ip[0].data(), got.data(), kStride, 0u, slab_bytes, ext_ws, &get_kernels(), M));
                } else if constexpr (std::is_same_v<TT, uint16_t>) {
                    const auto wr = kernels::make_const_plane_rows2(ip[0].data(), ip[1].data());
                    const auto sl = kernels::make_slab2(got.data(), got.data() + M * kStride, kStride);
                    REQUIRE((spec_mode ? merge_sparse_payload_slab_root_spectrum_gf16
                                       : merge_sparse_payload_slab_gf16)(
                        spt, wr, sl, 0u, slab_bytes, ext_ws, &get_kernels(), M));
                } else {
                    const auto wr = kernels::make_const_plane_rows4(
                        ip[0].data(), ip[1].data(), ip[2].data(), ip[3].data());
                    const auto sl = kernels::make_slab4(
                        got.data(), got.data() + M * kStride,
                        got.data() + 2u * M * kStride, got.data() + 3u * M * kStride, kStride);
                    REQUIRE((spec_mode ? merge_sparse_payload_slab_root_spectrum_gf32
                                       : merge_sparse_payload_slab_gf32)(
                        spt, wr, sl, 0u, slab_bytes, ext_ws, &get_kernels(), M));
                }
                REQUIRE(ext_ws.used() == 0u);
                REQUIRE(ext_ws.heap_allocations() == 0u);
                for (size_t g = 0u; g < kGuard; ++g) {
                    REQUIRE(raw[g] == 0xA5u);
                    REQUIRE(raw[kGuard + req + g] == 0xA5u);
                }
                const uint32_t cmp_rows = spec_mode ? M : ks;
                const auto& ref = spec_mode ? ref_s : ref_c;
                for (size_t p = 0u; p < kPlanes; ++p) {
                    for (uint32_t r = 0u; r < cmp_rows; ++r) {
                        REQUIRE(std::memcmp(got.data() + (p * M + r) * kStride,
                                            ref.data() + (p * M + r) * kStride, slab_bytes) == 0);
                    }
                }
            }
        };
        // Counterexample A: k_s = 2 singleton-leaf binary root across all 3 tiers.
        verify_singleton_tree_exact_inplace(uint8_t{0}, Tier::Tier8, 2u, 64u, 1u, 128u, 1u);
        verify_singleton_tree_exact_inplace(uint16_t{0}, Tier::Tier16, 2u, 64u, 1u, 1024u, 17u);
        verify_singleton_tree_exact_inplace(uint32_t{0}, Tier::Tier32, 2u, 64u, 1u, 0x31000000u, 19u);
        // Counterexample B: k_s = 16, slab = 4096 B singleton-leaf Tier32 (30 live rows) + mixed k_s = 17
        // (8-leaf left + 9-node singleton-leaf right, 62 live rows) + R4 k_s = 18 & k_s = 65!
        verify_singleton_tree_exact_inplace(uint32_t{0}, Tier::Tier32, 16u, 4096u, 1u, 0x32000000u, 23u);
        verify_singleton_tree_exact_inplace(uint32_t{0}, Tier::Tier32, 17u, 4096u, 8u, 0x33000000u, 29u);
        verify_singleton_tree_exact_inplace(uint32_t{0}, Tier::Tier32, 18u, 4096u, 1u, 0x34000000u, 31u);
        verify_singleton_tree_exact_inplace(uint32_t{0}, Tier::Tier32, 65u, 1024u, 1u, 0x35000000u, 37u);
    }

    // 3. a63-2 §3.5: Single-tree root-spectrum preservation across GF8, GF16, GF32
    //    (all tree shapes k_s=0..2049, all host ISAs + nullptr, exact piecewise WS, upper-half oracle).
    verify_wave_c4_root_spectrum_tier_t<uint8_t>(
        Tier::Tier8, active_isas,
        {0u, 1u, 2u, 3u, 7u, 8u, 9u, 16u, 17u, 18u, 31u, 32u, 33u, 64u, 65u, 128u},
        128u, 1u);
    verify_wave_c4_root_spectrum_tier_t<uint16_t>(
        Tier::Tier16, active_isas,
        {0u, 1u, 2u, 3u, 7u, 8u, 9u, 16u, 17u, 18u, 31u, 32u, 33u, 64u, 65u, 256u, 513u},
        1024u, 17u);
    verify_wave_c4_root_spectrum_tier_t<uint32_t>(
        Tier::Tier32, active_isas,
        {0u, 1u, 2u, 3u, 7u, 8u, 9u, 16u, 17u, 18u, 31u, 32u, 33u, 64u, 65u, 256u, 513u, 1025u, 2049u},
        0x40000000u, 37u);

    // 4. a63-2 §3.5: Dual-tree root-spectrum preservation (serial & parallel, P0-3 zero-gap
    //    on ALL M rows, w==0 no-op contract, reuse & non-reuse, tight-WS step-down, all host ISAs).
    {
        const uint32_t ks_dual[] = {
            0u, 1u, 2u, 3u, 7u, 8u, 9u, 16u, 17u, 18u, 31u, 32u, 33u, 64u, 65u, 256u, 513u, 1025u, 2049u};
        Workspace ws_tl(16u << 20u), ws_tr(16u << 20u);
        Workspace scr_ws(64u << 20u);

        for (uint32_t ks : ks_dual) {
            std::vector<uint32_t> lc(ks), rc(ks);
            for (uint32_t i = 0u; i < ks; ++i) {
                lc[i] = 0x50000000u + i * 23u;
                rc[i] = 0x60000000u + i * 31u + 5u;
            }
            ws_tl.reset();
            ws_tr.reset();
            SparsePayloadTree<uint32_t> tl{}, tr{};
            REQUIRE(build_two_sparse_payload_trees_gf32_par(
                lc.data(), ks, rc.data(), ks, tl, ws_tl, tr, ws_tr,
                pool8.parallel_for_fn(), 8u));
            REQUIRE(tl.valid() && tr.valid());

            if (ks == 0u) {
                uint8_t dummy[128];
                std::memset(dummy, 0xA5, sizeof(dummy));
                const uint8_t* w0 = nullptr;
                const auto wr = kernels::make_const_plane_rows4(&w0, &w0, &w0, &w0);
                const auto sl = kernels::make_slab4(dummy, dummy, dummy, dummy, 128u);
                REQUIRE(merge_sparse_dual_payload_slab_root_spectrum_gf32(
                    tl, tr, wr, sl, 17u, 64u, scr_ws, &get_kernels(), 0u));
                REQUIRE(merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                    tl, tr, wr, sl, 17u, 64u, scr_ws, &get_kernels(), 0u,
                    pool8.parallel_for_fn(), 8u));
                // Positive-width empty-tree calls MUST still validate w <= r_off and matching trees!
                REQUIRE(!merge_sparse_dual_payload_slab_root_spectrum_gf32(
                    tl, tr, wr, sl, 65u, 64u, scr_ws, &get_kernels(), 0u));
                REQUIRE(!merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                    tl, tr, wr, sl, 65u, 64u, scr_ws, &get_kernels(), 0u,
                    pool8.parallel_for_fn(), 8u));
                for (uint8_t b : dummy) {
                    REQUIRE(b == 0xA5u);
                }
                continue;
            }

            if (ks == 3u) {
                // Astra-6.3 #1622 P1-2: Explicit w == 0 complete no-op contract on nonempty trees:
                // returns true immediately without validating dst_row_cap/r_off or modifying poisoned output!
                std::vector<uint8_t> poisoned(4u * 4u * 64u, 0xA5u);
                const auto p_sl = kernels::make_slab4(
                    poisoned.data(), poisoned.data() + 256u,
                    poisoned.data() + 512u, poisoned.data() + 768u, 64u);
                const uint8_t* w0 = nullptr;
                const auto wr0 = kernels::make_const_plane_rows4(&w0, &w0, &w0, &w0);
                REQUIRE(merge_sparse_dual_payload_slab_root_spectrum_gf32(
                    tl, tr, wr0, p_sl, 0u, 16u, scr_ws, &get_kernels(), 1u));
                REQUIRE(merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                    tl, tr, wr0, p_sl, 0u, 16u, scr_ws, &get_kernels(), 1u,
                    pool8.parallel_for_fn(), 8u));
                for (uint8_t b : poisoned) {
                    REQUIRE(b == 0xA5u);
                }
            }

            const uint32_t M = next_pow2(ks);
            const size_t widths[] = {1u, 17u, 65u};
            for (size_t w : widths) {
                if (ks > 65u && w != 17u) {
                    continue;
                }
                const size_t r_off = align_up(w, 64u); // strictly > w for w=1,17,65 -> exercises P0-3 gap!
                const size_t span = r_off + w;
                const size_t aligned_stride = align_up(span, kWorkspaceAlignment);

                std::vector<uint8_t> in_p[4];
                std::vector<const uint8_t*> in_ptrs[4];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    in_p[p].assign(static_cast<size_t>(ks) * aligned_stride, 0xEEu);
                    in_ptrs[p].resize(ks);
                    for (uint32_t r = 0u; r < ks; ++r) {
                        uint8_t* row = in_p[p].data() + static_cast<size_t>(r) * aligned_stride;
                        for (size_t b = 0u; b < w; ++b) {
                            row[b] = rng.next_u8();
                            row[r_off + b] = rng.next_u8();
                        }
                        in_ptrs[p][r] = row;
                    }
                }
                const auto in_rows = kernels::make_const_plane_rows4(
                    in_ptrs[0].data(), in_ptrs[1].data(), in_ptrs[2].data(), in_ptrs[3].data());

                // Build exact oracle via independent single-tree root-spectrum merges on L and R!
                std::vector<uint8_t> ref_l(4u * M * aligned_stride, 0x00u);
                std::vector<uint8_t> ref_r(4u * M * aligned_stride, 0x00u);
                const auto sl_l = kernels::make_slab4(
                    ref_l.data(), ref_l.data() + M * aligned_stride,
                    ref_l.data() + 2u * M * aligned_stride,
                    ref_l.data() + 3u * M * aligned_stride, aligned_stride);
                const auto sl_r = kernels::make_slab4(
                    ref_r.data(), ref_r.data() + M * aligned_stride,
                    ref_r.data() + 2u * M * aligned_stride,
                    ref_r.data() + 3u * M * aligned_stride, aligned_stride);
                scr_ws.reset();
                REQUIRE(merge_sparse_payload_slab_root_spectrum_gf32(
                    tl, in_rows, sl_l, 0u, w, scr_ws, &get_kernels(), M));
                scr_ws.reset();
                REQUIRE(merge_sparse_payload_slab_root_spectrum_gf32(
                    tr, in_rows, sl_r, r_off, r_off + w, scr_ws, &get_kernels(), 0u));

                auto verify_dual = [&](bool parallel, uint32_t eff_t, bool reuse_mode,
                                       const kernels::KernelTable* kt, Workspace& ws_use) {
                    const size_t stride = reuse_mode ? aligned_stride : (span + 7u);
                    const uint32_t cap = reuse_mode ? M : 0u;
                    std::vector<uint8_t> out_p[4];
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        out_p[p].assign(static_cast<size_t>(M) * stride, 0xA5u);
                    }
                    const auto out_sl = kernels::make_slab4(
                        out_p[0].data(), out_p[1].data(), out_p[2].data(), out_p[3].data(), stride);
                    if (parallel) {
                        REQUIRE(merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                            tl, tr, in_rows, out_sl, w, r_off, ws_use, kt, cap,
                            pool8.parallel_for_fn(), eff_t));
                    } else {
                        REQUIRE(merge_sparse_dual_payload_slab_root_spectrum_gf32(
                            tl, tr, in_rows, out_sl, w, r_off, ws_use, kt, cap));
                    }
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        for (uint32_t r = 0u; r < M; ++r) {
                            const uint8_t* got = out_p[p].data() + static_cast<size_t>(r) * stride;
                            const uint8_t* rl = ref_l.data() + (p * M + r) * aligned_stride;
                            const uint8_t* rr = ref_r.data() + (p * M + r) * aligned_stride + r_off;
                            REQUIRE(std::memcmp(got, rl, w) == 0);
                            // P0-3 invariant: interior gap [w, r_off) strictly 0 across ALL M rows!
                            for (size_t b = w; b < r_off; ++b) {
                                REQUIRE(got[b] == 0u);
                            }
                            REQUIRE(std::memcmp(got + r_off, rr, w) == 0);
                            if (!reuse_mode) {
                                for (size_t b = span; b < stride; ++b) {
                                    REQUIRE(got[b] == 0xA5u);
                                }
                            }
                        }
                    }
                };

                // Serial + parallel (1T, 4T, 8T) in both reuse and non-reuse modes + kt == nullptr.
                scr_ws.reset();
                verify_dual(false, 1u, true, &get_kernels(), scr_ws);
                scr_ws.reset();
                verify_dual(false, 1u, false, &get_kernels(), scr_ws);
                scr_ws.reset();
                verify_dual(true, 1u, true, &get_kernels(), scr_ws);
                scr_ws.reset();
                verify_dual(true, 4u, true, &get_kernels(), scr_ws);
                scr_ws.reset();
                verify_dual(true, 8u, true, &get_kernels(), scr_ws);
                scr_ws.reset();
                verify_dual(true, 8u, false, &get_kernels(), scr_ws);
                scr_ws.reset();
                verify_dual(false, 1u, true, nullptr, scr_ws);
                scr_ws.reset();
                verify_dual(true, 8u, true, nullptr, scr_ws);

                // All host ISAs on key sizes covering leaf, binary, R4, and nested 16-way R4!
                if (w == 17u && (ks == 3u || ks == 8u || ks == 17u || ks == 33u || ks == 256u)) {
                    for (IsaLevel isa : active_isas) {
                        ScopedIsaOverride guard(isa);
                        REQUIRE(get_kernels().isa == isa);
                        scr_ws.reset();
                        verify_dual(false, 1u, true, &get_kernels(), scr_ws);
                        scr_ws.reset();
                        verify_dual(true, 8u, true, &get_kernels(), scr_ws);
                    }
                }

                // Tight-workspace step-down test on nested 16-way R4 (ks == 256, 513):
                // give exact 1.75*M scratch (smaller than 16-way nested need) -> steps down cleanly!
                if (w == 17u && (ks == 256u || ks == 513u)) {
                    const size_t tight_b =
                        sparse_payload_merge_inplace_scratch_bytes(Tier::Tier32, ks, span);
                    std::vector<uint8_t> raw(tight_b + 128u, 0xA5u);
                    Workspace tight_ws = Workspace::from_external(raw.data() + 64u, tight_b);
                    verify_dual(true, 8u, true, &get_kernels(), tight_ws);
                    REQUIRE(tight_ws.used() == 0u);
                    for (size_t g = 0u; g < 64u; ++g) {
                        REQUIRE(raw[g] == 0xA5u);
                        REQUIRE(raw[64u + tight_b + g] == 0xA5u);
                    }
                }

                // Validation rejections for dual root-spectrum: dst_row_cap in [ks, M) rejected!
                if (w == 17u && ks < M) {
                    std::vector<uint8_t> out_p(4u * M * aligned_stride, 0x5Au);
                    const auto out_sl = kernels::make_slab4(
                        out_p.data(), out_p.data() + M * aligned_stride,
                        out_p.data() + 2u * M * aligned_stride,
                        out_p.data() + 3u * M * aligned_stride, aligned_stride);
                    scr_ws.reset();
                    REQUIRE(!merge_sparse_dual_payload_slab_root_spectrum_gf32(
                        tl, tr, in_rows, out_sl, w, r_off, scr_ws, &get_kernels(), ks));
                    REQUIRE(!merge_sparse_dual_payload_slab_root_spectrum_gf32(
                        tl, tr, in_rows, out_sl, w, r_off, scr_ws, &get_kernels(), M - 1u));
                    REQUIRE(!merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                        tl, tr, in_rows, out_sl, w, r_off, scr_ws, &get_kernels(), ks,
                        pool8.parallel_for_fn(), 8u));
                    REQUIRE(!merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                        tl, tr, in_rows, out_sl, w, r_off, scr_ws, &get_kernels(), M - 1u,
                        pool8.parallel_for_fn(), 8u));
                    // Bad stride / w > r_off rejected!
                    const auto bad_sl = kernels::make_slab4(
                        out_p.data(), out_p.data() + M * aligned_stride,
                        out_p.data() + 2u * M * aligned_stride,
                        out_p.data() + 3u * M * aligned_stride, span - 1u);
                    REQUIRE(!merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                        tl, tr, in_rows, bad_sl, w, r_off, scr_ws, &get_kernels(), M,
                        pool8.parallel_for_fn(), 8u));
                    REQUIRE(!merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                        tl, tr, in_rows, out_sl, r_off + 1u, r_off, scr_ws, &get_kernels(), M,
                        pool8.parallel_for_fn(), 8u));
                }
            }
        }
    }

    // 5. a63-5 §4.5: R4 adjoint Q <= 32 batched mul_vec_gf32 multi-ISA parity
    //    across k_s={18,32,33,64,65,128,129,256,257,513} (hitting Q=8,16,32,64,128) on ALL ISAs!
    {
        const uint32_t ks_adj[] = {18u, 32u, 33u, 64u, 65u, 128u, 129u, 256u, 257u, 513u};
        Workspace wsl(8u << 20u), wsr(8u << 20u), wel(8u << 20u), wer(8u << 20u);
        for (uint32_t ks : ks_adj) {
            const uint32_t T_dom = next_pow2(ks) * 2u;
            std::vector<uint32_t> lc(ks), rc(ks);
            for (uint32_t i = 0u; i < ks; ++i) {
                lc[i] = 0x70000000u + i * 41u;
                rc[i] = 0x80000000u + i * 43u + 7u;
            }
            wsl.reset();
            wsr.reset();
            SparsePayloadTree<uint32_t> tl{}, tr{};
            REQUIRE(build_two_sparse_payload_trees_gf32_par(
                lc.data(), ks, rc.data(), ks, tl, wsl, tr, wsr, pool8.parallel_for_fn(), 8u));

            std::vector<uint32_t> ref_dl(ks), ref_cl(ks), ref_dr(ks), ref_cr(ks), ref_fl(T_dom), ref_fr(T_dom);
            {
                ScopedIsaOverride guard(IsaLevel::Scalar);
                REQUIRE(get_kernels().isa == IsaLevel::Scalar);
                wel.reset();
                wer.reset();
                REQUIRE(eval_deriv_and_cross_two_trees_gf32_par(
                    tl, tr, ref_dl.data(), ref_cl.data(), ref_dr.data(), ref_cr.data(),
                    T_dom, ref_fl.data(), ref_fr.data(), wel, wer, ParallelForFn{}, 1u));
            }
            // Independent brute-force / direct novel-eval oracle (completely independent of
            // `r4_adjoint_quarter_fold_gf32`) for k_s <= 129!
            if (ks <= 129u) {
                for (uint32_t i = 0u; i < ks; ++i) {
                    const uint32_t rl = tl.scalar_tree.roots[i];
                    const uint32_t rr = tr.scalar_tree.roots[i];
                    uint32_t exp_dl = 1u;
                    uint32_t exp_dr = 1u;
                    for (uint32_t j = 0u; j < ks; ++j) {
                        if (j != i) {
                            exp_dl = gf32_mul_log(exp_dl, rl ^ tl.scalar_tree.roots[j]);
                            exp_dr = gf32_mul_log(exp_dr, rr ^ tr.scalar_tree.roots[j]);
                        }
                    }
                    const uint32_t exp_cl = eval_novel_single_gf32(tr.A_sp_poly(), tr.A_sp_len(), rl);
                    const uint32_t exp_cr = eval_novel_single_gf32(tl.A_sp_poly(), tl.A_sp_len(), rr);
                    REQUIRE(ref_dl[i] == exp_dl);
                    REQUIRE(ref_cl[i] == exp_cl);
                    REQUIRE(ref_dr[i] == exp_dr);
                    REQUIRE(ref_cr[i] == exp_cr);
                }
            }
            for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                ScopedIsaOverride guard(active_isas[idx]);
                REQUIRE(get_kernels().isa == active_isas[idx]);
                std::vector<uint32_t> dl(ks), cl(ks), dr(ks), cr(ks), fl(T_dom), fr(T_dom);
                wel.reset();
                REQUIRE(eval_deriv_and_cross_with_sparse_tree_gf32(
                    tl, tr.A_sp_poly(), tr.A_sp_len(), dl.data(), cl.data(), wel));
                REQUIRE(dl == ref_dl);
                REQUIRE(cl == ref_cl);

                wel.reset();
                wer.reset();
                REQUIRE(eval_deriv_and_cross_two_trees_gf32_par(
                    tl, tr, dl.data(), cl.data(), dr.data(), cr.data(),
                    T_dom, fl.data(), fr.data(), wel, wer, pool8.parallel_for_fn(), 8u));
                REQUIRE(dl == ref_dl);
                REQUIRE(cl == ref_cl);
                REQUIRE(dr == ref_dr);
                REQUIRE(cr == ref_cr);
                REQUIRE(fl == ref_fl);
                REQUIRE(fr == ref_fr);
            }
        }
    }

    REQUIRE(!has_forced_isa());
    REQUIRE(get_kernels().isa == active_isa());
    std::printf("[PASS] Wave C-4 Track C4-3B: P2-1 alias cleanup, piecewise 2S-2/1.75*S in-place WS bound, "
                "root-spectrum preservation (GF8/16/32 + dual + 8T par + P0-3 gap + %zu ISAs), "
                "R4 adjoint Q<=32 batching parity\n",
                active_isas.size());
}

// ============================================================================
// Next Wave NW-4 Verification:
//   1. EXP-7 (S6): Blocked in-place Taylor / Lucas-Zeta basis conversion
//      (GF8/16/32, N=1..65536, brute-force Lucas oracle, misaligned buffers,
//       edge/non-pow2 guards, all host ISAs).
//   2. SIMD contiguous recursive `deriv_novel_scalar_gf{8,16,32}` across
//      non-pow2 & pow2 lengths (0..65536), misaligned buffers & all host ISAs.
//   3. R2-1A Mechanism 2A: `eval_ongrid_adjoint_weights_gf32_par` across
//      m in {2,3,4}, K==T & shortened K<T, num_sys=0/1/K/2/K-1, 0xFFFFFFFF,
//      brute-force oracle, 1T/8T & 7-ISA parity, aliasing/singularity/tight-WS.
// ============================================================================
void test_nw4_exp7_and_ongrid_adjoint() {
    using namespace serval;
    using namespace serval::poly;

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
    std::vector<IsaLevel> active_isas;
    for (IsaLevel isa : all_isas) {
        if (isa_supported(isa)) {
            active_isas.push_back(isa);
        }
    }
    REQUIRE(!active_isas.empty());

    SplitMix64 rng(0x4E573401ull);
    ThreadPool pool8(8u);

    // 1. EXP-7 (S6): Blocked in-place Taylor / Lucas-Zeta basis conversion
    auto verify_exp7_tier = [&]<typename T>() {
        auto run_c2m = [](T* p, size_t n) noexcept {
            if constexpr (std::is_same_v<T, uint8_t>) {
                novel_to_monomial_gf8(p, n);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                novel_to_monomial_gf16(p, n);
            } else {
                novel_to_monomial_gf32(p, n);
            }
        };
        auto run_m2c = [](T* p, size_t n) noexcept {
            if constexpr (std::is_same_v<T, uint8_t>) {
                monomial_to_novel_gf8(p, n);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                monomial_to_novel_gf16(p, n);
            } else {
                monomial_to_novel_gf32(p, n);
            }
        };

        // Independent O(N log^2 N) non-blocked bottom-up Lucas-theorem reference oracle:
        // At stage k (half = 2^k), s_k(x) = x^{2^k} ^ XOR_{r<k : (r & k)==r} x^{2^r}.
        // Works for ALL powers of two 2^1..2^16 across GF8/16/32 (including GF8 past 256!).
        auto oracle_c2m_lucas = [](const std::vector<T>& in) -> std::vector<T> {
            std::vector<T> a = in;
            const size_t n = a.size();
            if (n <= 1u) {
                return a;
            }
            const uint32_t log_n = static_cast<uint32_t>(std::countr_zero(n));
            std::vector<T> hi_buf(n >> 1u);
            for (uint32_t k = 0u; k < log_n; ++k) {
                const size_t half = size_t{1u} << k;
                const size_t step = half << 1u;
                for (size_t base = 0u; base < n; base += step) {
                    std::memcpy(hi_buf.data(), a.data() + base + half, half * sizeof(T));
                    for (uint32_t r = 0u; r < k; ++r) {
                        if ((r & k) == r) {
                            const size_t sh = size_t{1u} << r;
                            for (size_t i = 0u; i < half; ++i) {
                                a[base + sh + i] = static_cast<T>(a[base + sh + i] ^ hi_buf[i]);
                            }
                        }
                    }
                }
            }
            return a;
        };

        // Edge / invalid-argument no-op guards
        run_c2m(nullptr, 16u);
        run_m2c(nullptr, 16u);
        {
            std::vector<T> canary(32u);
            for (T& v : canary) v = TestField<T>::rand_elem(rng);
            const std::vector<T> orig = canary;
            for (size_t bad_n : {size_t{0u}, size_t{1u}, size_t{3u}, size_t{5u}, size_t{6u},
                                 size_t{15u}, size_t{17u}, size_t{24u}}) {
                run_c2m(canary.data(), bad_n);
                REQUIRE(canary == orig);
                run_m2c(canary.data(), bad_n);
                REQUIRE(canary == orig);
            }
        }

        // Sweep EVERY power of two 2^0..2^16 across ALL 3 tiers (including GF8 past 256!)
        for (uint32_t p = 0u; p <= 16u; ++p) {
            const size_t n = size_t{1u} << p;
            std::vector<T> orig(n);
            for (T& v : orig) v = TestField<T>::rand_elem(rng);

            const std::vector<T> oracle_mon = oracle_c2m_lucas(orig);

            // Reference Scalar run + exact independent Lucas oracle across ALL 2^0..2^16!
            std::vector<T> mon_ref = orig;
            std::vector<T> nov_ref = orig;
            {
                ScopedIsaOverride guard(IsaLevel::Scalar);
                run_c2m(mon_ref.data(), n);
                REQUIRE(mon_ref == oracle_mon);
                std::vector<T> rt = mon_ref;
                run_m2c(rt.data(), n);
                REQUIRE(rt == orig);

                run_m2c(nov_ref.data(), n);
                REQUIRE(oracle_c2m_lucas(nov_ref) == orig);
                std::vector<T> rt2 = nov_ref;
                run_c2m(rt2.data(), n);
                REQUIRE(rt2 == orig);
            }

            // Independent evaluation oracle: novel(x) == monomial(x) for random x in GF(2^b)!
            if (n <= 512u && (!std::is_same_v<T, uint8_t> || n <= 256u)) {
                for (uint32_t pt = 0u; pt < 6u; ++pt) {
                    const T x = (pt == 0u) ? T{0}
                              : (pt == 1u) ? T{1}
                                           : TestField<T>::rand_elem(rng);
                    REQUIRE(eval_novel_bruteforce(orig.data(), n, x) ==
                            eval_monomial_horner(mon_ref.data(), n, x));
                    REQUIRE(eval_monomial_horner(orig.data(), n, x) ==
                            eval_novel_bruteforce(nov_ref.data(), n, x));
                }
            }

            // Misaligned pointer check (byte offsets 1, 3, 7) on n <= 1024
            if (n >= 16u && n <= 1024u) {
                for (size_t off : {size_t{1u}, size_t{3u}, size_t{7u}}) {
                    std::vector<uint8_t> raw(n * sizeof(T) + off + 16u, 0xA5u);
                    // Use aligned T copy via raw byte offset only when sizeof(T) == 1,
                    // or element-aligned odd offset (1, 3, 7 elements) for uint16_t/uint32_t
                    // to avoid UB from misaligned T* while stressing non-64B/non-16B SIMD offsets!
                    const size_t byte_off = (sizeof(T) == 1u) ? off : (off * sizeof(T));
                    if (byte_off + n * sizeof(T) + 16u > raw.size()) {
                        raw.assign(byte_off + n * sizeof(T) + 16u, 0xA5u);
                    }
                    std::memcpy(raw.data() + byte_off, orig.data(), n * sizeof(T));
                    T* p_ptr = reinterpret_cast<T*>(raw.data() + byte_off);
                    run_c2m(p_ptr, n);
                    REQUIRE(std::memcmp(p_ptr, mon_ref.data(), n * sizeof(T)) == 0);
                    run_m2c(p_ptr, n);
                    REQUIRE(std::memcmp(p_ptr, orig.data(), n * sizeof(T)) == 0);
                    for (size_t g = 0u; g < byte_off; ++g) {
                        REQUIRE(raw[g] == 0xA5u);
                    }
                    for (size_t g = byte_off + n * sizeof(T); g < raw.size(); ++g) {
                        REQUIRE(raw[g] == 0xA5u);
                    }
                }
            }

            // All host ISAs bit-exact parity
            if (n <= 4096u || n == size_t{65536u}) {
                for (size_t idx = 1u; idx < active_isas.size(); ++idx) {
                    ScopedIsaOverride guard(active_isas[idx]);
                    std::vector<T> c = orig;
                    run_c2m(c.data(), n);
                    REQUIRE(c == mon_ref);
                    run_m2c(c.data(), n);
                    REQUIRE(c == orig);

                    std::vector<T> m = orig;
                    run_m2c(m.data(), n);
                    REQUIRE(m == nov_ref);
                    run_c2m(m.data(), n);
                    REQUIRE(m == orig);
                }
            }
        }
    };
    verify_exp7_tier.template operator()<uint8_t>();
    verify_exp7_tier.template operator()<uint16_t>();
    verify_exp7_tier.template operator()<uint32_t>();

    // 2. SIMD contiguous recursive `deriv_novel_scalar_gf{8,16,32}` across pow2 & non-pow2 lengths
    auto verify_deriv_tier = [&]<typename T>() {
        auto run_deriv = [](T* p, size_t len) noexcept {
            if constexpr (std::is_same_v<T, uint8_t>) {
                deriv_novel_scalar_gf8(p, len);
            } else if constexpr (std::is_same_v<T, uint16_t>) {
                deriv_novel_scalar_gf16(p, len);
            } else {
                deriv_novel_scalar_gf32(p, len);
            }
        };
        auto oracle_deriv = [](const std::vector<T>& in) -> std::vector<T> {
            const size_t len = in.size();
            std::vector<T> out(len, T{0});
            for (size_t k = 1u; k < len; ++k) {
                const T ck = in[k];
                if (ck == 0u) continue;
                size_t bits = k;
                while (bits != 0u) {
                    const size_t lsb = bits & (~bits + 1u);
                    out[k ^ lsb] = static_cast<T>(out[k ^ lsb] ^ ck);
                    bits ^= lsb;
                }
            }
            return out;
        };

        run_deriv(nullptr, 16u);
        const size_t lens[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 33u,
                               63u, 64u, 65u, 127u, 128u, 129u, 255u, 256u, 257u, 1025u, 4097u,
                               65535u, 65536u};
        for (size_t len : lens) {
            std::vector<T> orig(len);
            for (T& v : orig) v = TestField<T>::rand_elem(rng);
            const std::vector<T> expected = oracle_deriv(orig);

            for (IsaLevel isa : active_isas) {
                ScopedIsaOverride guard(isa);
                std::vector<T> buf(len + 3u, T{0xA5u});
                if (len > 0u) {
                    std::memcpy(buf.data() + 1u, orig.data(), len * sizeof(T));
                }
                run_deriv(len > 0u ? (buf.data() + 1u) : nullptr, len);
                REQUIRE(buf[0] == T{0xA5u});
                REQUIRE(buf[len + 1u] == T{0xA5u});
                REQUIRE(buf[len + 2u] == T{0xA5u});
                for (size_t i = 0u; i < len; ++i) {
                    REQUIRE(buf[i + 1u] == expected[i]);
                }
            }
        }
    };
    verify_deriv_tier.template operator()<uint8_t>();
    verify_deriv_tier.template operator()<uint16_t>();
    verify_deriv_tier.template operator()<uint32_t>();

    // 3. R2-1A Mechanism 2A: `eval_ongrid_adjoint_weights_gf32_par`
    {
        struct OnGridCase {
            uint32_t T;
            uint32_t K;
            uint32_t m;
            uint32_t num_sys;
            bool include_top32;
        };
        const OnGridCase cases[] = {
            {4u,    4u,    2u, 0u,   false},  // m=2 min T=4, K==T, 100% loss
            {4u,    3u,    2u, 1u,   true},   // m=2 min T=4, shortened K=3, 0xFFFFFFFF
            {8u,    8u,    2u, 4u,   true},   // m=2 T=8, mixed sys+rep
            {16u,   12u,   3u, 0u,   true},   // m=3 min T=16, shortened K=12 <= 3*(T/4), 100% loss
            {16u,   16u,   4u, 0u,   true},   // m=4 min T=16, K==T, 100% loss
            {16u,   11u,   4u, 5u,   true},   // m=4 min T=16, shortened K=11, mixed
            {32u,   32u,   4u, 31u,  false},  // m=4 T=32, single repair (e0=1)
            {64u,   45u,   3u, 20u,  true},   // m=3 T=64, shortened K=45 <= 3*(T/4)
            {256u,  256u,  2u, 0u,   true},   // m=2 T=256, K==T, 100% loss (R4 root)
            {256u,  197u,  4u, 90u,  true},   // m=4 T=256, shortened K=197, mixed
            {1024u, 1024u, 2u, 0u,   true},   // m=2 T=1024, 100% loss (8T R4 split)
            {1024u, 768u,  3u, 100u, true},   // m=3 T=1024, shortened K=768 (8T R4 parallel m=3!)
            {1024u, 1000u, 4u, 128u, true},   // m=4 T=1024, shortened K=1000, mixed (8T R4 split)
            {4096u, 4000u, 2u, 200u, true},   // m=2 T=4096, shortened K=4000 (cross-check)
        };

        Workspace tree_ws(32u << 20u);
        Workspace eval_ws(32u << 20u);
        for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const OnGridCase& tc = cases[ci];
            const uint32_t T = tc.T;
            const uint32_t K = tc.K;
            const uint32_t m = tc.m;
            const uint32_t e0 = K - tc.num_sys;
            REQUIRE(e0 >= 1u);

            // Deterministic partition of [0, K) into S0 (size num_sys) and L0 (size e0).
            std::vector<uint32_t> perm(K);
            for (uint32_t i = 0u; i < K; ++i) perm[i] = i;
            for (uint32_t i = K; i > 1u; --i) {
                std::swap(perm[i - 1u], perm[rng.next_u32() % i]);
            }
            std::vector<uint32_t> S0(perm.begin(), perm.begin() + tc.num_sys);
            std::vector<uint32_t> L0(perm.begin() + tc.num_sys, perm.end());
            std::sort(S0.begin(), S0.end());
            std::sort(L0.begin(), L0.end());

            // Build U = S0 U R (size K), ensuring repairs are distinct & >= T.
            std::vector<uint32_t> U;
            U.reserve(K);
            for (uint32_t s : S0) U.push_back(s);
            for (uint32_t r = 0u; r < e0; ++r) {
                uint32_t coord = (tc.include_top32 && r == e0 - 1u)
                                     ? 0xFFFFFFFFu
                                     : (T + 3u * T * (r + 1u) + ((r * 37u + ci * 13u) & (T - 1u)));
                if (coord < T) coord = T + r;
                U.push_back(coord);
            }
            // Interleave/distribute U across m balanced subtrees, each <= T / (m==2 ? 2 : 4).
            const uint32_t child_cap = (m == 2u) ? (T >> 1u) : (T >> 2u);
            std::vector<std::vector<uint32_t>> sub_u(m);
            for (uint32_t i = 0u; i < K; ++i) {
                sub_u[i % m].push_back(U[i]);
            }
            for (uint32_t i = 0u; i < m; ++i) {
                REQUIRE(!sub_u[i].empty() && sub_u[i].size() <= child_cap);
            }

            tree_ws.reset();
            SparsePayloadTree<uint32_t> trees[4]{};
            const SparsePayloadTree<uint32_t>* tree_ptrs[4]{};
            const uint32_t* coord_ptrs[4]{};
            std::vector<std::vector<uint32_t>> fft_bufs(m, std::vector<uint32_t>(T, 0u));
            const uint32_t* fft_ptrs[4]{};
            for (uint32_t i = 0u; i < m; ++i) {
                REQUIRE(build_sparse_payload_tree_gf32(
                    sub_u[i].data(), static_cast<uint32_t>(sub_u[i].size()), trees[i], tree_ws));
                REQUIRE(trees[i].valid());
                tree_ptrs[i] = &trees[i];
                coord_ptrs[i] = sub_u[i].data();
                std::memcpy(fft_bufs[i].data(), trees[i].A_sp_poly(),
                            trees[i].A_sp_len() * sizeof(uint32_t));
                lch_fft_scalar_gf32(fft_bufs[i].data(), T, 0u);
                fft_ptrs[i] = fft_bufs[i].data();
            }

            // Compute exact D_G(omega_x) = prod_{g=K}^{T-1} (x ^ omega_g) on L0 when K < T.
            std::vector<uint32_t> dg_l0;
            if (K < T) {
                dg_l0.resize(e0, 1u);
                for (uint32_t a = 0u; a < e0; ++a) {
                    const uint32_t x = omega32(L0[a]);
                    uint32_t prod = 1u;
                    for (uint32_t g = K; g < T; ++g) {
                        prod = gf32_mul(prod, x ^ omega32(g));
                    }
                    dg_l0[a] = prod;
                }
            }
            const uint32_t* dg_ptr = (K < T) ? dg_l0.data() : nullptr;

            // Reference 1T Scalar run
            std::vector<std::vector<uint32_t>> ref_out(m);
            uint32_t* ref_ptrs[4]{};
            for (uint32_t i = 0u; i < m; ++i) {
                ref_out[i].assign(sub_u[i].size(), 0xDEADBEEFu);
                ref_ptrs[i] = ref_out[i].data();
            }
            {
                ScopedIsaOverride guard(IsaLevel::Scalar);
                eval_ws.reset();
                REQUIRE(eval_ongrid_adjoint_weights_gf32_par(
                    tree_ptrs, coord_ptrs, m, T, fft_ptrs, L0.data(), e0, dg_ptr,
                    ref_ptrs, eval_ws, ParallelForFn{}, 1u));
                REQUIRE(eval_ws.used() == 0u);
            }

            // Independent brute-force oracle for T <= 1024 (exact product over U\{u} and G=[K,T))!
            if (T <= 1024u) {
                for (uint32_t i = 0u; i < m; ++i) {
                    for (uint32_t r = 0u; r < sub_u[i].size(); ++r) {
                        const uint32_t xu = omega32(sub_u[i][r]);
                        uint32_t expected = 1u;
                        for (uint32_t g = K; g < T; ++g) {
                            expected = gf32_mul(expected, xu ^ omega32(g));
                        }
                        for (uint32_t j = 0u; j < m; ++j) {
                            for (uint32_t s = 0u; s < sub_u[j].size(); ++s) {
                                if (j == i && s == r) continue;
                                expected = gf32_mul(expected, xu ^ omega32(sub_u[j][s]));
                            }
                        }
                        REQUIRE(ref_out[i][r] == expected);
                    }
                }
            } else {
                // For T=4096, cross-check against eval_deriv_and_cross_two_trees_gf32_par * D_G!
                std::vector<uint32_t> dl(sub_u[0].size()), cl(sub_u[0].size());
                std::vector<uint32_t> dr(sub_u[1].size()), cr(sub_u[1].size());
                Workspace w1(16u << 20u), w2(16u << 20u);
                REQUIRE(eval_deriv_and_cross_two_trees_gf32_par(
                    trees[0], trees[1], dl.data(), cl.data(), dr.data(), cr.data(),
                    0u, nullptr, nullptr, w1, w2, pool8.parallel_for_fn(), 8u));
                for (uint32_t i = 0u; i < 2u; ++i) {
                    for (uint32_t r = 0u; r < sub_u[i].size(); ++r) {
                        const uint32_t xu = omega32(sub_u[i][r]);
                        uint32_t dg = 1u;
                        for (uint32_t g = K; g < T; ++g) {
                            dg = gf32_mul(dg, xu ^ omega32(g));
                        }
                        const uint32_t ad = (i == 0u) ? gf32_mul(dl[r], cl[r])
                                                      : gf32_mul(dr[r], cr[r]);
                        REQUIRE(ref_out[i][r] == gf32_mul(dg, ad));
                    }
                }
            }

            // All host ISAs (1T + 8T ThreadPool) bit-exact parity!
            for (IsaLevel isa : active_isas) {
                ScopedIsaOverride guard(isa);
                for (uint32_t nt : {1u, 8u}) {
                    std::vector<std::vector<uint32_t>> got(m);
                    uint32_t* got_ptrs[4]{};
                    for (uint32_t i = 0u; i < m; ++i) {
                        got[i].assign(sub_u[i].size(), 0x5A5A5A5Au);
                        got_ptrs[i] = got[i].data();
                    }
                    eval_ws.reset();
                    const ParallelForFn pf = (nt > 1u) ? pool8.parallel_for_fn() : ParallelForFn{};
                    REQUIRE(eval_ongrid_adjoint_weights_gf32_par(
                        tree_ptrs, coord_ptrs, m, T, fft_ptrs, L0.data(), e0, dg_ptr,
                        got_ptrs, eval_ws, pf, nt));
                    REQUIRE(eval_ws.used() == 0u);
                    for (uint32_t i = 0u; i < m; ++i) {
                        REQUIRE(got[i] == ref_out[i]);
                    }
                }
                // Verify ParallelForFn{} (disabled) with eff_threads = 8 falls back cleanly to serial!
                if (T == 1024u && isa == active_isas.front()) {
                    std::vector<std::vector<uint32_t>> got_np(m);
                    uint32_t* got_np_ptrs[4]{};
                    for (uint32_t i = 0u; i < m; ++i) {
                        got_np[i].assign(sub_u[i].size(), 0x3C3C3C3Cu);
                        got_np_ptrs[i] = got_np[i].data();
                    }
                    eval_ws.reset();
                    REQUIRE(eval_ongrid_adjoint_weights_gf32_par(
                        tree_ptrs, coord_ptrs, m, T, fft_ptrs, L0.data(), e0, dg_ptr,
                        got_np_ptrs, eval_ws, ParallelForFn{}, 8u));
                    REQUIRE(eval_ws.used() == 0u);
                    for (uint32_t i = 0u; i < m; ++i) {
                        REQUIRE(got_np[i] == ref_out[i]);
                    }
                }
            }
        }

        // 3a-bis. All-systematic e0 == 0 (both K == T and shortened K < T, m in {2, 3, 4},
        //         L0 == nullptr, dg_at_L0 == nullptr -> H(X) == s_t(X) => H' == 1 everywhere!)
        {
            const struct { uint32_t T; uint32_t K; uint32_t m; } sys_cases[] = {
                {4u, 4u, 2u}, {4u, 3u, 2u}, {16u, 12u, 3u}, {16u, 16u, 4u}, {64u, 50u, 4u},
            };
            Workspace tws(256u << 10u), ews(64u << 10u);
            REQUIRE(ews.alloc_bytes(64u) != nullptr);
            const size_t base_u = ews.used();
            for (const auto& sc : sys_cases) {
                std::vector<std::vector<uint32_t>> sub_u(sc.m);
                for (uint32_t i = 0u; i < sc.K; ++i) sub_u[i % sc.m].push_back(i);
                tws.reset();
                SparsePayloadTree<uint32_t> trs[4]{};
                const SparsePayloadTree<uint32_t>* tps[4]{};
                const uint32_t* cps[4]{};
                std::vector<std::vector<uint32_t>> ffs(sc.m, std::vector<uint32_t>(sc.T, 0u));
                const uint32_t* fps[4]{};
                std::vector<std::vector<uint32_t>> outs(sc.m);
                uint32_t* ops[4]{};
                for (uint32_t i = 0u; i < sc.m; ++i) {
                    REQUIRE(build_sparse_payload_tree_gf32(
                        sub_u[i].data(), static_cast<uint32_t>(sub_u[i].size()), trs[i], tws));
                    tps[i] = &trs[i];
                    cps[i] = sub_u[i].data();
                    std::memcpy(ffs[i].data(), trs[i].A_sp_poly(), trs[i].A_sp_len() * sizeof(uint32_t));
                    lch_fft_scalar_gf32(ffs[i].data(), sc.T, 0u);
                    fps[i] = ffs[i].data();
                    outs[i].assign(sub_u[i].size(), 0x77777777u);
                    ops[i] = outs[i].data();
                }
                REQUIRE(eval_ongrid_adjoint_weights_gf32_par(
                    tps, cps, sc.m, sc.T, fps, nullptr, 0u, nullptr, ops, ews, {}, 1u));
                REQUIRE(ews.used() == base_u);
                for (uint32_t i = 0u; i < sc.m; ++i) {
                    for (uint32_t v : outs[i]) REQUIRE(v == 1u);
                }
            }
        }

        // 3b. Hardening: invalid arguments, duplicate L0, dg_at_L0==0, mismatched u_coords/e0,
        //     full cross-tree backing-storage aliasing & nonzero-mark tight-WS boundary sweep!
        {
            const uint32_t T = 64u;
            // Build 3 non-trivial internal-node trees (each >= 10 roots so freq_pool & leaf_mat_pool are live!)
            std::vector<uint32_t> u0(16u), u1(16u), u2(12u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                u0[i] = (i < 4u) ? i : (T + 100u + i);
                u1[i] = (i < 4u) ? (4u + i) : (T + 200u + i);
            }
            for (uint32_t i = 0u; i < 12u; ++i) {
                u2[i] = (i < 4u) ? (8u + i) : (T + 300u + i);
            }
            // Total K = 44 (12 sys [0..11], 32 repairs), L0 = [12..43] (e0 = 32), G = [44..63].
            std::vector<uint32_t> L0_ok(32u), dg_ok(32u);
            for (uint32_t a = 0u; a < 32u; ++a) {
                L0_ok[a] = 12u + a;
                const uint32_t x = omega32(L0_ok[a]);
                uint32_t prod = 1u;
                for (uint32_t g = 44u; g < T; ++g) prod = gf32_mul(prod, x ^ omega32(g));
                dg_ok[a] = prod;
            }
            Workspace tws(512u << 10u);
            SparsePayloadTree<uint32_t> tr0{}, tr1{}, tr2{};
            REQUIRE(build_sparse_payload_tree_gf32(u0.data(), 16u, tr0, tws));
            REQUIRE(build_sparse_payload_tree_gf32(u1.data(), 16u, tr1, tws));
            REQUIRE(build_sparse_payload_tree_gf32(u2.data(), 12u, tr2, tws));
            REQUIRE(tr0.freq_pool != nullptr && tr0.leaf_mat_pool != nullptr);
            std::vector<uint32_t> f0(T, 0u), f1(T, 0u), f2(T, 0u);
            std::memcpy(f0.data(), tr0.A_sp_poly(), tr0.A_sp_len() * sizeof(uint32_t));
            std::memcpy(f1.data(), tr1.A_sp_poly(), tr1.A_sp_len() * sizeof(uint32_t));
            std::memcpy(f2.data(), tr2.A_sp_poly(), tr2.A_sp_len() * sizeof(uint32_t));
            lch_fft_scalar_gf32(f0.data(), T, 0u);
            lch_fft_scalar_gf32(f1.data(), T, 0u);
            lch_fft_scalar_gf32(f2.data(), T, 0u);

            const SparsePayloadTree<uint32_t>* tps[3] = {&tr0, &tr1, &tr2};
            const uint32_t* cps[3] = {u0.data(), u1.data(), u2.data()};
            const uint32_t* fps[3] = {f0.data(), f1.data(), f2.data()};
            std::vector<uint32_t> o0(16u), o1(16u), o2(12u);
            uint32_t* ops[3] = {o0.data(), o1.data(), o2.data()};

            Workspace ews(512u << 10u);
            REQUIRE(ews.alloc_bytes(64u) != nullptr);
            const size_t base_u = ews.used();

            // Reference valid run
            REQUIRE(eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));
            REQUIRE(ews.used() == base_u);
            const std::vector<uint32_t> ref0 = o0, ref1 = o1, ref2 = o2;

            // Invalid m, T, e0 mismatch (incl. e0==0 with repairs), nullptr dg_at_L0, OOB L0, singular L0
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 1u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 5u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, 8u, fps, L0_ok.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, 48u, fps, L0_ok.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, nullptr, 0u, nullptr, ops, ews, {}, 1u));  // repairs present!
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_ok.data(), 31u, dg_ok.data(), ops, ews, {}, 1u));
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_ok.data(), 33u, dg_ok.data(), ops, ews, {}, 1u));
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_ok.data(), 32u, nullptr, ops, ews, {}, 1u));

            // Duplicate L0 rejection (incl. Astra's T=K=4 counterexample!)
            std::vector<uint32_t> L0_dup = L0_ok;
            L0_dup[31] = L0_dup[0];
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_dup.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));
            {
                const uint32_t a4[2] = {0u, 4u}, b4[2] = {1u, 5u}, l4_dup[2] = {2u, 2u};
                SparsePayloadTree<uint32_t> ta{}, tb{};
                REQUIRE(build_sparse_payload_tree_gf32(a4, 2u, ta, tws));
                REQUIRE(build_sparse_payload_tree_gf32(b4, 2u, tb, tws));
                uint32_t fa[4]{}, fb[4]{}, oa[2]{}, ob[2]{};
                std::memcpy(fa, ta.A_sp_poly(), ta.A_sp_len() * sizeof(uint32_t));
                std::memcpy(fb, tb.A_sp_poly(), tb.A_sp_len() * sizeof(uint32_t));
                lch_fft_scalar_gf32(fa, 4u, 0u);
                lch_fft_scalar_gf32(fb, 4u, 0u);
                const SparsePayloadTree<uint32_t>* tp4[2] = {&ta, &tb};
                const uint32_t* cp4[2] = {a4, b4};
                const uint32_t* fp4[2] = {fa, fb};
                uint32_t* op4[2] = {oa, ob};
                REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                    tp4, cp4, 2u, 4u, fp4, l4_dup, 2u, nullptr, op4, ews, {}, 1u));
            }

            // dg_at_L0[a] == 0 rejection
            std::vector<uint32_t> dg_zero = dg_ok;
            dg_zero[5] = 0u;
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_ok.data(), 32u, dg_zero.data(), ops, ews, {}, 1u));

            // Mismatched u_coords (omega32(uc[r]) != scalar_tree.roots[r]) rejection
            std::vector<uint32_t> u0_bad = u0;
            u0_bad[5] ^= 1u;
            const uint32_t* cps_bad[3] = {u0_bad.data(), u1.data(), u2.data()};
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps_bad, 3u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));

            // OOB L0 & singular A(L0) == 0 rejection
            std::vector<uint32_t> L0_oob = L0_ok;
            L0_oob[31] = T;
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_oob.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));
            std::vector<uint32_t> L0_sing = L0_ok;
            L0_sing[0] = 0u;  // 0 in u0 -> A(0) == 0!
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_sing.data(), 32u, dg_ok.data(), ops, ews, {}, 1u));
            REQUIRE(ews.used() == base_u);

            // Pairwise output, input, scratch, AND full cross-tree metadata backing aliasing rejections!
            uint32_t* ops_dup[3] = {o0.data(), o0.data() + 1u, o2.data()};
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops_dup, ews, {}, 1u));
            uint32_t* ops_fft[3] = {f0.data(), o1.data(), o2.data()};
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops_fft, ews, {}, 1u));
            uint32_t* ops_ws[3] = {reinterpret_cast<uint32_t*>(ews.data() + ews.used()),
                                   o1.data(), o2.data()};
            REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                tps, cps, 3u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops_ws, ews, {}, 1u));

            // Cross-tree metadata backing overlaps: out_H_deriv[0] aliasing tr1's metadata/pools!
            const void* const tr1_backing[] = {
                tr1.scalar_tree.left_child,
                tr1.scalar_tree.right_child,
                tr1.scalar_tree.node_begin,
                tr1.scalar_tree.node_end,
                tr1.scalar_tree.poly_offset,
                tr1.scalar_tree.poly_pool,
                tr1.freq_left_offset,
                tr1.freq_right_offset,
                tr1.node_fft_size,
                tr1.freq_pool,
                tr1.leaf_mat_offset,
                tr1.leaf_mat_pool,
            };
            for (const void* bk : tr1_backing) {
                REQUIRE(bk != nullptr);
                uint32_t* ops_meta[3] = {
                    const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(bk)),
                    o1.data(), o2.data()};
                REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                    tps, cps, 3u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops_meta, ews, {}, 1u));
                // Also reject ws_free overlapping tr1's backing storage!
                Workspace bad_ws = Workspace::from_external(
                    const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bk)), 128u);
                REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                    tps, cps, 3u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops, bad_ws, {}, 1u));
                REQUIRE(bad_ws.used() == 0u);
            }
            // P2-2: Verify backing-storage ws_free overlap rejection on the zero-scratch e0 == 0
            // fixture (with equal-size 128 B disjoint positive control proving failure is NOT OOM!).
            {
                std::vector<uint32_t> s0(16u), s1(16u), s2(12u);
                for (uint32_t i = 0u; i < 16u; ++i) { s0[i] = i; s1[i] = 16u + i; }
                for (uint32_t i = 0u; i < 12u; ++i) { s2[i] = 32u + i; }
                SparsePayloadTree<uint32_t> st0{}, st1{}, st2{};
                REQUIRE(build_sparse_payload_tree_gf32(s0.data(), 16u, st0, tws));
                REQUIRE(build_sparse_payload_tree_gf32(s1.data(), 16u, st1, tws));
                REQUIRE(build_sparse_payload_tree_gf32(s2.data(), 12u, st2, tws));
                REQUIRE(st1.freq_pool != nullptr && st1.leaf_mat_pool != nullptr);
                std::vector<uint32_t> sf0(T, 0u), sf1(T, 0u), sf2(T, 0u);
                std::memcpy(sf0.data(), st0.A_sp_poly(), st0.A_sp_len() * sizeof(uint32_t));
                std::memcpy(sf1.data(), st1.A_sp_poly(), st1.A_sp_len() * sizeof(uint32_t));
                std::memcpy(sf2.data(), st2.A_sp_poly(), st2.A_sp_len() * sizeof(uint32_t));
                lch_fft_scalar_gf32(sf0.data(), T, 0u);
                lch_fft_scalar_gf32(sf1.data(), T, 0u);
                lch_fft_scalar_gf32(sf2.data(), T, 0u);
                const SparsePayloadTree<uint32_t>* stps[3] = {&st0, &st1, &st2};
                const uint32_t* scps[3] = {s0.data(), s1.data(), s2.data()};
                const uint32_t* sfps[3] = {sf0.data(), sf1.data(), sf2.data()};

                // Equal-size 128 B disjoint positive control MUST succeed!
                alignas(64) uint8_t ok_buf[128]{};
                Workspace ok_ws = Workspace::from_external(ok_buf, sizeof(ok_buf));
                std::fill(o0.begin(), o0.end(), 0u);
                std::fill(o1.begin(), o1.end(), 0u);
                std::fill(o2.begin(), o2.end(), 0u);
                REQUIRE(eval_ongrid_adjoint_weights_gf32_par(
                    stps, scps, 3u, T, sfps, nullptr, 0u, nullptr, ops, ok_ws, {}, 1u));
                REQUIRE(ok_ws.used() == 0u);
                for (uint32_t v : o0) REQUIRE(v == 1u);

                // Same 128 B ws_free overlapping ANY backing array of st1 MUST fail cleanly!
                const void* const st1_backing[] = {
                    st1.scalar_tree.left_child, st1.scalar_tree.right_child,
                    st1.scalar_tree.node_begin, st1.scalar_tree.node_end,
                    st1.scalar_tree.poly_offset, st1.scalar_tree.poly_pool,
                    st1.freq_left_offset, st1.freq_right_offset,
                    st1.node_fft_size, st1.freq_pool,
                    st1.leaf_mat_offset, st1.leaf_mat_pool,
                };
                for (const void* bk : st1_backing) {
                    REQUIRE(bk != nullptr);
                    Workspace alias_ws = Workspace::from_external(
                        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bk)), 128u);
                    REQUIRE(!eval_ongrid_adjoint_weights_gf32_par(
                        stps, scps, 3u, T, sfps, nullptr, 0u, nullptr, ops, alias_ws, {}, 1u));
                    REQUIRE(alias_ws.used() == 0u);
                }
            }
            REQUIRE(ews.used() == base_u);

            // Nonzero-mark tight-workspace boundary sweep: every failure MUST rewind to exact base_mark,
            // and once sufficient capacity is reached, output MUST match exact oracle!
            bool saw_fail = false;
            bool saw_pass = false;
            for (size_t cap = 128u; cap <= 16384u; cap += 256u) {
                std::vector<uint8_t> raw(cap + 192u, 0xA5u);
                const uintptr_t base_addr = reinterpret_cast<uintptr_t>(raw.data() + 64u);
                const size_t align_pad = (64u - (base_addr & 63u)) & 63u;
                uint8_t* const aligned_ptr = raw.data() + 64u + align_pad;
                Workspace tw = Workspace::from_external(aligned_ptr, cap);
                REQUIRE(tw.alloc_bytes(64u) != nullptr);
                const size_t mark_u = tw.used();
                std::fill(o0.begin(), o0.end(), 0x5Au);
                std::fill(o1.begin(), o1.end(), 0x5Au);
                std::fill(o2.begin(), o2.end(), 0x5Au);
                const bool ok = eval_ongrid_adjoint_weights_gf32_par(
                    tps, cps, 3u, T, fps, L0_ok.data(), 32u, dg_ok.data(), ops, tw, {}, 1u);
                REQUIRE(tw.used() == mark_u);
                for (size_t g = 0u; g < 64u + align_pad; ++g) {
                    REQUIRE(raw[g] == 0xA5u);
                }
                for (size_t g = 64u + align_pad + cap; g < raw.size(); ++g) {
                    REQUIRE(raw[g] == 0xA5u);
                }
                if (!ok) {
                    saw_fail = true;
                } else {
                    saw_pass = true;
                    REQUIRE(o0 == ref0 && o1 == ref1 && o2 == ref2);
                }
            }
            REQUIRE(saw_fail && saw_pass);
        }
    }

    REQUIRE(!has_forced_isa());
    REQUIRE(get_kernels().isa == active_isa());
    std::printf("[PASS] Next Wave NW-4: EXP-7 blocked Taylor/Lucas-Zeta (GF8/16/32, N=1..65536, %zu ISAs), "
                "SIMD deriv_novel_scalar (pow2/non-pow2, %zu ISAs), "
                "R2-1A 2A eval_ongrid_adjoint_weights_gf32_par (m=2..4, K==T/K<T, 1T/8T, %zu ISAs, hardening)\n",
                active_isas.size(), active_isas.size(), active_isas.size());
}

int main() {
    test_poly_primitives_t<uint8_t>("GF(2^8)", 0x10101010ull);
    test_poly_primitives_t<uint16_t>("GF(2^16)", 0x20202020ull);
    test_poly_primitives_t<uint32_t>("GF(2^32)", 0x30303030ull);

    test_subproduct_trees_t<uint8_t>("GF(2^8)", {0u, 1u, 2u, 7u, 16u, 33u, 128u, 255u, 256u}, 256u, 0xA1ull);
    test_subproduct_trees_t<uint16_t>("GF(2^16)", {0u, 1u, 2u, 17u, 64u, 257u, 1024u}, 65536u, 0xB2ull);
    test_subproduct_trees_t<uint32_t>("GF(2^32)", {0u, 1u, 2u, 17u, 64u, 257u, 1024u}, 5000000u, 0xC3ull);
    // Full 2^32 coordinate space test (including 0xFFFFFFF0..0xFFFFFFFF).
    test_subproduct_trees_t<uint32_t>("GF(2^32)-full32", {1u, 2u, 17u, 64u, 257u}, 0xFFFFFFFFu, 0xC4ull);

    test_swap_ratio_locators();

    test_sparse_payload_merge_t<uint8_t>("GF(2^8)", 1u, 64u, 3u, 0xD1ull);
    // Single-leaf multi-root trees (2 <= k_s <= kMaxLeaf=8, freq_pool == nullptr!) across all 3 tiers:
    test_sparse_payload_merge_t<uint8_t>("GF(2^8)-leaf2", 2u, 64u, 7u, 0xD11ull);
    test_sparse_payload_merge_t<uint8_t>("GF(2^8)-leaf8", 8u, 64u, 5u, 0xD12ull);
    test_sparse_payload_merge_t<uint8_t>("GF(2^8)", 19u, 64u, 5u, 0xD2ull);
    test_sparse_payload_merge_t<uint16_t>("GF(2^16)-leaf5", 5u, 1024u, 977u, 0xD31ull);
    test_sparse_payload_merge_t<uint16_t>("GF(2^16)-leaf8", 8u, 1024u, 1103u, 0xD32ull);
    test_sparse_payload_merge_t<uint16_t>("GF(2^16)", 37u, 1024u, 1103u, 0xD3ull);
    test_sparse_payload_merge_t<uint32_t>("GF(2^32)-leaf7", 7u, 0xFFFFFF00u, 19u, 0xD41ull);
    test_sparse_payload_merge_t<uint32_t>("GF(2^32)-leaf8", 8u, 0xFFFFFF00u, 17u, 0xD42ull);
    test_sparse_payload_merge_t<uint32_t>("GF(2^32)", 65u, 80000u, 76000u, 0xD4ull);
    // Regime C sparse payload merge at top of 2^32 horizon (ends at 0xFFFFFFFFu exactly).
    test_sparse_payload_merge_t<uint32_t>("GF(2^32)-top32", 33u, 0xFF00001Fu, 0x0007FFFFu, 0xD5ull);

    test_cauchy_burst_weights_t<uint8_t>("GF(2^8)", {0u, 1u, 2u, 16u, 32u, 57u, 64u, 128u}, 0xE1ull);
    test_cauchy_burst_weights_t<uint16_t>("GF(2^16)", {0u, 1u, 2u, 16u, 32u, 57u, 64u, 128u, 256u, 1024u, 1025u}, 0xE2ull);
    test_cauchy_burst_weights_t<uint32_t>("GF(2^32)", {0u, 1u, 2u, 16u, 32u, 64u, 128u, 256u}, 0xE3ull);

    test_hardening_and_concurrency();

    test_wave2_multipoint_and_1b();
    test_mw_locators();
    test_transposed_sparse_eval_tier<uint8_t>("GF(2^8)", {1u, 2u, 8u, 16u, 64u, 128u}, 0xF1ull);
    test_transposed_sparse_eval_tier<uint16_t>("GF(2^16)", {1u, 2u, 8u, 16u, 64u, 256u}, 0xF2ull);
    test_transposed_sparse_eval_tier<uint32_t>("GF(2^32)", {1u, 2u, 8u, 16u, 64u, 256u}, 0xF3ull);
    test_transposed_sparse_eval_hardening_and_parallel();
    test_wave_b1_t1_isa_parity();
    test_wave_b2c_r2_u5();
    test_wave_b3a_w1_w5();
    test_wave_c25_w2();
    test_wave_c4();
    test_nw4_exp7_and_ongrid_adjoint();

    std::printf("ALL POLY_TREES TESTS PASSED (%llu assertions verified).\n",
                static_cast<unsigned long long>(g_checks.load(std::memory_order_relaxed)));
    return 0;
}
