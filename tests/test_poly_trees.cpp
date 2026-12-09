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

    std::printf("ALL POLY_TREES TESTS PASSED (%llu assertions verified).\n",
                static_cast<unsigned long long>(g_checks.load(std::memory_order_relaxed)));
    return 0;
}
