// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Shared internal-linkage in-register fused split-nibble LUT implementation
// for non-GFNI SIMD streaming leaf TUs (AVX-512, AVX2, SSSE3, ARMv8.0-A NEON).
//
// Features:
//   - Zero stack staging buffers (all intermediates stay in SIMD registers!)
//   - Split-once nibble reuse (`Ops::Split`) + 3-op `vpternlogq` FMA on AVX-512
//   - Multi-lane parallel `vpshufb` for 64B T32/T64 leaves (4 pkts/ZMM, 2 pkts/YMM)
//   - Register-tiled `stream_dot_gf16_1dst` & `stream_m2_eval_cache*` (0 redundant dst R/W)
//
// MUST ONLY be included inside an anonymous namespace (`namespace { ... }`) of
// an isolated ISA leaf TU after defining `struct SimdOps`. All helpers, tables,
// and template instantiations therefore have strictly internal linkage (0 COMDAT,
// 0 weak FUNC, 0 .init_array, 0 cross-ISA leakage).

#ifndef SERVAL_NOINLINE_NOCLONE
#if defined(__GNUC__) && !defined(__clang__)
#define SERVAL_NOINLINE_NOCLONE __attribute__((noinline, noclone))
#else
#define SERVAL_NOINLINE_NOCLONE SERVAL_NOINLINE
#endif
#endif

struct alignas(32) NibblePair {
    uint8_t lo[16];
    uint8_t hi[16];
};
static_assert(sizeof(NibblePair) == 32u);

consteval uint8_t gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        if ((b & 1u) != 0u) p ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Du;
        b = static_cast<uint8_t>(b >> 1u);
    }
    return p;
}

struct Gf8CeTables {
    uint8_t exp[512]{};
    uint8_t log[256]{};
};

consteval Gf8CeTables make_gf8_ce_tables() noexcept {
    Gf8CeTables t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp[i] = cur;
        t.exp[i + 255u] = cur;
        t.log[cur] = static_cast<uint8_t>(i);
        cur = gf8_mul_ce(cur, 0x02u);
    }
    t.exp[510] = t.exp[0];
    t.exp[511] = t.exp[1];
    return t;
}

static constexpr Gf8CeTables kGf8Ce = make_gf8_ce_tables();

consteval uint8_t gf8_mul_fast_ce(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kGf8Ce.exp[static_cast<uint32_t>(kGf8Ce.log[a]) + static_cast<uint32_t>(kGf8Ce.log[b])];
}

consteval uint8_t gf8_inv_ce(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    return kGf8Ce.exp[255u - static_cast<uint32_t>(kGf8Ce.log[a])];
}

consteval uint16_t gf16_mul_ce(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = gf8_mul_fast_ce(a0, b0);
    const uint8_t p1 = gf8_mul_fast_ce(0x20u, gf8_mul_fast_ce(a1, b1));
    const uint8_t p2 = gf8_mul_fast_ce(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p1) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p2) << 8u));
}

consteval uint16_t gf16_inv_ce(uint16_t a) noexcept {
    if (a == 0u) return 0u;
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t norm = static_cast<uint8_t>(
        gf8_mul_fast_ce(a0, static_cast<uint8_t>(a0 ^ a1)) ^
        gf8_mul_fast_ce(0x20u, gf8_mul_fast_ce(a1, a1)));
    const uint8_t inv_n = gf8_inv_ce(norm);
    const uint8_t lo = gf8_mul_fast_ce(static_cast<uint8_t>(a0 ^ a1), inv_n);
    const uint8_t hi = gf8_mul_fast_ce(a1, inv_n);
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

consteval uint32_t gf32_inv_ce(uint32_t a) noexcept {
    if (a == 0u) return 0u;
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t norm = static_cast<uint16_t>(
        gf16_mul_ce(a0, static_cast<uint16_t>(a0 ^ a1)) ^
        gf16_mul_ce(0x2000u, gf16_mul_ce(a1, a1)));
    const uint16_t inv_n = gf16_inv_ce(norm);
    const uint16_t lo = gf16_mul_ce(static_cast<uint16_t>(a0 ^ a1), inv_n);
    const uint16_t hi = gf16_mul_ce(a1, inv_n);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}



struct NibbleTable256 {
    NibblePair entry[256]{};
    uint8_t a20[256]{};
    uint8_t a6c[256]{};
};

consteval NibbleTable256 make_nibble_table_ce() noexcept {
    NibbleTable256 t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        const uint8_t cb = static_cast<uint8_t>(c);
        t.a20[c] = gf8_mul_fast_ce(0x20u, cb);
        t.a6c[c] = gf8_mul_fast_ce(0x20u, t.a20[c]);  // alpha^2 * c (0x74 * c mod 0x11D)
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            t.entry[c].lo[nib] = gf8_mul_fast_ce(cb, static_cast<uint8_t>(nib));
            t.entry[c].hi[nib] = gf8_mul_fast_ce(cb, static_cast<uint8_t>(nib << 4u));
        }
    }
    return t;
}

static constexpr NibbleTable256 kNibble = make_nibble_table_ce();

static inline uint8_t gf8_mul_rt(uint8_t a, uint8_t b) noexcept {
    const NibblePair& np = kNibble.entry[b];
    return static_cast<uint8_t>(np.lo[a & 0x0Fu] ^ np.hi[a >> 4u]);
}

struct Tw32Entry {
    uint8_t k[9];
};


consteval Tw32Entry make_tw32_ce(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = gf16_mul_ce(0x2000u, w1);
    const uint16_t ws = static_cast<uint16_t>(w0 ^ w1);
    const uint8_t a0 = static_cast<uint8_t>(w0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(w0 >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(bw1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(bw1 >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(ws & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(ws >> 8u);
    Tw32Entry e{};
    e.k[0] = a0;
    e.k[1] = gf8_mul_fast_ce(0x20u, a1);
    e.k[2] = static_cast<uint8_t>(a0 ^ a1);
    e.k[3] = b0;
    e.k[4] = gf8_mul_fast_ce(0x20u, b1);
    e.k[5] = static_cast<uint8_t>(b0 ^ b1);
    e.k[6] = c0;
    e.k[7] = gf8_mul_fast_ce(0x20u, c1);
    e.k[8] = static_cast<uint8_t>(c0 ^ c1);
    return e;
}

struct TinyTwiddleTables {
    Tw32Entry tw32[128]{};
};

consteval TinyTwiddleTables make_tiny_twiddles_ce() noexcept {
    TinyTwiddleTables tbl{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        const uint32_t c32 = gf32_inv_ce(0x80000000u ^ z);
        tbl.tw32[z] = make_tw32_ce(c32);
    }
    return tbl;
}

static constexpr TinyTwiddleTables kTinyTw = make_tiny_twiddles_ce();

static inline uint16_t gf16_mul_beta_rt(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kNibble.a6c[x1];
    const uint8_t hi = kNibble.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

static inline Tw32Entry make_tw32_rt(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = gf16_mul_beta_rt(w1);
    const uint16_t ws = static_cast<uint16_t>(w0 ^ w1);
    const uint8_t a0 = static_cast<uint8_t>(w0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(w0 >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(bw1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(bw1 >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(ws & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(ws >> 8u);
    Tw32Entry e{};
    e.k[0] = a0;
    e.k[1] = kNibble.a20[a1];
    e.k[2] = static_cast<uint8_t>(a0 ^ a1);
    e.k[3] = b0;
    e.k[4] = kNibble.a20[b1];
    e.k[5] = static_cast<uint8_t>(b0 ^ b1);
    e.k[6] = c0;
    e.k[7] = kNibble.a20[c1];
    e.k[8] = static_cast<uint8_t>(c0 ^ c1);
    return e;
}

// ============================================================================
// Core Hoisted-LUT Vector Helpers (Parameterized on SimdOps)
// ============================================================================

template <typename Ops>
static SERVAL_FORCE_INLINE typename Ops::Lut lut_of(uint8_t c) noexcept {
    return Ops::load_lut(kNibble.entry[c].lo, kNibble.entry[c].hi);
}

template <typename Ops>
static SERVAL_FORCE_INLINE typename Ops::Lut lut_streamed_of(uint8_t c) noexcept {
    return Ops::load_lut_streamed(kNibble.entry[c].lo, kNibble.entry[c].hi);
}

template <typename Ops>
static SERVAL_FORCE_INLINE typename Ops::Lut lut_lanes_of(const uint8_t cs[Ops::kLanes16]) noexcept {
    const uint8_t* lo_p[Ops::kLanes16];
    const uint8_t* hi_p[Ops::kLanes16];
    for (uint32_t l = 0u; l < Ops::kLanes16; ++l) {
        lo_p[l] = kNibble.entry[cs[l]].lo;
        hi_p[l] = kNibble.entry[cs[l]].hi;
    }
    return Ops::load_lut_lanes(lo_p, hi_p);
}

template <typename Ops>
static inline void vec_copy_range(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    if constexpr (requires { Ops::copy_bytes(dst, src, n); }) {
        Ops::copy_bytes(dst, src, n);
    } else {
        if (dst != src && n > 0u) {
            std::memcpy(dst, src, n);
        }
    }
}

template <typename Ops>
static inline void vec_zero_range(uint8_t* dst, size_t n) noexcept {
    if constexpr (requires { Ops::zero_bytes(dst, n); }) {
        Ops::zero_bytes(dst, n);
        return;
    }
    const typename Ops::Vec z = Ops::zero();
    size_t off = 0u;
    for (; off + Ops::kW <= n; off += Ops::kW) {
        Ops::storeu(dst + off, z);
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < n) {
            Ops::mask_storeu(dst + off, Ops::tail_mask(n - off), z);
        }
    } else {
        for (; off < n; ++off) dst[off] = 0u;
    }
}

template <typename Ops>
static inline void vec_xor_range(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    size_t off = 0u;
    for (; off + 2u * Ops::kW <= n; off += 2u * Ops::kW) {
        const auto v0 = Ops::vxor(Ops::loadu(dst + off), Ops::loadu(src + off));
        const auto v1 = Ops::vxor(Ops::loadu(dst + off + Ops::kW), Ops::loadu(src + off + Ops::kW));
        Ops::storeu(dst + off, v0);
        Ops::storeu(dst + off + Ops::kW, v1);
    }
    for (; off + Ops::kW <= n; off += Ops::kW) {
        Ops::storeu(dst + off, Ops::vxor(Ops::loadu(dst + off), Ops::loadu(src + off)));
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < n) {
            const auto m = Ops::tail_mask(n - off);
            Ops::mask_storeu(dst + off, m, Ops::vxor(Ops::maskz_loadu(m, dst + off), Ops::maskz_loadu(m, src + off)));
        }
    } else {
        for (; off + 8u <= n; off += 8u) {
            uint64_t a, b;
            std::memcpy(&a, dst + off, 8u);
            std::memcpy(&b, src + off, 8u);
            a ^= b;
            std::memcpy(dst + off, &a, 8u);
        }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        SERVAL_AVX128_NOVEC_LOOP
#endif
        for (; off < n; ++off) dst[off] ^= src[off];
    }
}

template <typename Ops>
static inline void vec_xor3_range(uint8_t* dst, const uint8_t* sa, const uint8_t* sb, size_t n) noexcept {
    size_t off = 0u;
    for (; off + 2u * Ops::kW <= n; off += 2u * Ops::kW) {
        const auto v0 = Ops::vxor3(Ops::loadu(dst + off), Ops::loadu(sa + off), Ops::loadu(sb + off));
        const auto v1 = Ops::vxor3(Ops::loadu(dst + off + Ops::kW), Ops::loadu(sa + off + Ops::kW), Ops::loadu(sb + off + Ops::kW));
        Ops::storeu(dst + off, v0);
        Ops::storeu(dst + off + Ops::kW, v1);
    }
    for (; off + Ops::kW <= n; off += Ops::kW) {
        Ops::storeu(dst + off, Ops::vxor3(Ops::loadu(dst + off), Ops::loadu(sa + off), Ops::loadu(sb + off)));
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < n) {
            const auto m = Ops::tail_mask(n - off);
            Ops::mask_storeu(dst + off, m, Ops::vxor3(Ops::maskz_loadu(m, dst + off), Ops::maskz_loadu(m, sa + off), Ops::maskz_loadu(m, sb + off)));
        }
    } else {
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#elif defined(__GNUC__) && (__GNUC__ >= 14)
        _Pragma("GCC novector")
#endif
        for (; off < n; ++off) dst[off] ^= static_cast<uint8_t>(sa[off] ^ sb[off]);
    }
}

template <typename Ops>
static SERVAL_NOINLINE void vec_mul_gf8_tail_noinline(uint8_t* dst, const uint8_t* src,
                                                      uint8_t c, size_t rem,
                                                      bool accumulate) noexcept {
    const typename Ops::Lut lut = lut_of<Ops>(c);
    alignas(64) uint8_t ps[Ops::kW];
    vec_zero_range<Ops>(ps, Ops::kW);
    alignas(64) uint8_t pd[Ops::kW];
    uint8_t* psp = ps;
    uint8_t* pdp = pd;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(psp), "+r"(pdp) : : "memory");
#endif
    std::memcpy(psp, src, rem);
    Ops::storeu(pdp, Ops::mul_split(Ops::split(Ops::loadu(psp)), lut));
    if (accumulate) {
        vec_xor_range<Ops>(dst, pdp, rem);
    } else {
        std::memcpy(dst, pdp, rem);
    }
}

template <typename Ops, bool NonTrivial = false>
static SERVAL_NOINLINE void vec_mul_gf8_range(uint8_t* dst, const uint8_t* src, uint8_t c,
                                     size_t n, bool accumulate) noexcept {
    if (n == 0u) return;
    if (!NonTrivial && c == 0u) {
        if (!accumulate) vec_zero_range<Ops>(dst, n);
        return;
    }
    if (!NonTrivial && c == 1u) {
        if (accumulate) {
            vec_xor_range<Ops>(dst, src, n);
        } else if (dst != src) {
            vec_copy_range<Ops>(dst, src, n);
        }
        return;
    }
    const typename Ops::Lut lut = lut_of<Ops>(c);
    size_t off = 0u;
    if (accumulate) {
        for (; off + Ops::kW <= n; off += Ops::kW) {
            const auto s = Ops::split(Ops::loadu(src + off));
            Ops::storeu(dst + off, Ops::madd_split(Ops::loadu(dst + off), s, lut));
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < n) {
                const auto m = Ops::tail_mask(n - off);
                const auto s = Ops::split(Ops::maskz_loadu(m, src + off));
                Ops::mask_storeu(dst + off, m, Ops::madd_split(Ops::maskz_loadu(m, dst + off), s, lut));
            }
        } else if (off < n) {
            vec_mul_gf8_tail_noinline<Ops>(dst + off, src + off, c, n - off, true);
        }
    } else {
        for (; off + Ops::kW <= n; off += Ops::kW) {
            const auto s = Ops::split(Ops::loadu(src + off));
            Ops::storeu(dst + off, Ops::mul_split(s, lut));
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < n) {
                const auto m = Ops::tail_mask(n - off);
                const auto s = Ops::split(Ops::maskz_loadu(m, src + off));
                Ops::mask_storeu(dst + off, m, Ops::mul_split(s, lut));
            }
        } else if (off < n) {
            vec_mul_gf8_tail_noinline<Ops>(dst + off, src + off, c, n - off, false);
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE void vec_mul_gf16_range(uint8_t* d0, uint8_t* d1,
                                                const uint8_t* s0, const uint8_t* s1,
                                                uint8_t k0, uint8_t k1, uint8_t k2,
                                                size_t n, bool accumulate) noexcept {
    if (n == 0u) return;
    if (k0 == 0u && k1 == 0u && k2 == 0u) {
        if (!accumulate) {
            vec_zero_range<Ops>(d0, n);
            vec_zero_range<Ops>(d1, n);
        }
        return;
    }
    if (k1 == 0u && k0 == k2) {
        vec_mul_gf8_range<Ops>(d0, s0, k0, n, accumulate);
        vec_mul_gf8_range<Ops>(d1, s1, k0, n, accumulate);
        return;
    }
    using V = typename Ops::Vec;
    size_t off = 0u;
    if (accumulate) {
        const typename Ops::Lut l0 = lut_streamed_of<Ops>(k0);
        const typename Ops::Lut l1 = lut_streamed_of<Ops>(k1);
        const typename Ops::Lut l2 = lut_streamed_of<Ops>(k2);
        for (; off + Ops::kW <= n; off += Ops::kW) {
            const auto sp0 = Ops::split(Ops::loadu(s0 + off));
            const auto sp1 = Ops::split(Ops::loadu(s1 + off));
            const auto sps = Ops::split_xor(sp0, sp1);
            V a0 = Ops::loadu(d0 + off);
            V a1 = Ops::loadu(d1 + off);
            Ops::madd_split_both(a0, a1, sp0, l0);
            Ops::storeu(d0 + off, Ops::madd_split(a0, sp1, l1));
            Ops::storeu(d1 + off, Ops::madd_split(a1, sps, l2));
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < n) {
                const auto mk = Ops::tail_mask(n - off);
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, s0 + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, s1 + off));
                const auto sps = Ops::split_xor(sp0, sp1);
                V a0 = Ops::maskz_loadu(mk, d0 + off);
                V a1 = Ops::maskz_loadu(mk, d1 + off);
                Ops::madd_split_both(a0, a1, sp0, l0);
                Ops::mask_storeu(d0 + off, mk, Ops::madd_split(a0, sp1, l1));
                Ops::mask_storeu(d1 + off, mk, Ops::madd_split(a1, sps, l2));
            }
        } else {
            for (; off < n; ++off) {
                const uint8_t v0 = s0[off], v1 = s1[off];
                const uint8_t m = gf8_mul_rt(v0, k0);
                d0[off] = static_cast<uint8_t>(d0[off] ^ m ^ gf8_mul_rt(v1, k1));
                d1[off] = static_cast<uint8_t>(d1[off] ^ m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), k2));
            }
        }
    } else {
        const typename Ops::Lut l0 = lut_streamed_of<Ops>(k0);
        const typename Ops::Lut l1 = lut_streamed_of<Ops>(k1);
        const typename Ops::Lut l2 = lut_streamed_of<Ops>(k2);
        for (; off + Ops::kW <= n; off += Ops::kW) {
            const auto sp0 = Ops::split(Ops::loadu(s0 + off));
            const auto sp1 = Ops::split(Ops::loadu(s1 + off));
            const auto sps = Ops::split_xor(sp0, sp1);
            const V m = Ops::mul_split(sp0, l0);
            Ops::storeu(d0 + off, Ops::madd_split(m, sp1, l1));
            Ops::storeu(d1 + off, Ops::madd_split(m, sps, l2));
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < n) {
                const auto mk = Ops::tail_mask(n - off);
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, s0 + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, s1 + off));
                const auto sps = Ops::split_xor(sp0, sp1);
                const V m = Ops::mul_split(sp0, l0);
                Ops::mask_storeu(d0 + off, mk, Ops::madd_split(m, sp1, l1));
                Ops::mask_storeu(d1 + off, mk, Ops::madd_split(m, sps, l2));
            }
        } else {
            for (; off < n; ++off) {
                const uint8_t v0 = s0[off], v1 = s1[off];
                const uint8_t m = gf8_mul_rt(v0, k0);
                d0[off] = static_cast<uint8_t>(m ^ gf8_mul_rt(v1, k1));
                d1[off] = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), k2));
            }
        }
    }
}

template <typename Ops>
static inline void vec_mul_gf16_c16_range(uint8_t* d0, uint8_t* d1,
                                          const uint8_t* s0, const uint8_t* s1,
                                          uint16_t c16, size_t n, bool accumulate) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
    vec_mul_gf16_range<Ops>(d0, d1, s0, s1, b0, kNibble.a20[b1], static_cast<uint8_t>(b0 ^ b1), n, accumulate);
}

// ============================================================================
// 1. T32 & T64 64-Byte Planar Leaves (Multi-Lane Parallel: 4x ZMM, 2x YMM, 1x XMM/NEON)
// ============================================================================

// 4-accumulator GF(2^32) planar MAC (saves 2 ZMMs on T32 and 6 ZMMs on T64 -> 0 spills!):
// Accumulates directly into (y0, y1, y2, y3) where output planes are [y0, y2, y1, y3].
template <typename Ops>
static SERVAL_FORCE_INLINE void gf32_mac_acc4_luts(
    typename Ops::Vec& y0, typename Ops::Vec& y1,
    typename Ops::Vec& y2, typename Ops::Vec& y3,
    typename Ops::Vec v0, typename Ops::Vec v1,
    typename Ops::Vec v2, typename Ops::Vec v3,
    const Tw32Entry tws[Ops::kLanes16]) noexcept {
    using V = typename Ops::Vec;
    uint8_t cs[Ops::kLanes16];

    {
        const auto s0 = Ops::split(v0);
        const auto s1 = Ops::split(v1);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[0];
        const V m = Ops::mul_split(s0, lut_lanes_of<Ops>(cs));
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[1];
        const V p0 = Ops::madd_split(m, s1, lut_lanes_of<Ops>(cs));
        y0 = Ops::vxor(y0, p0);
        y2 = Ops::vxor(y2, p0);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[2];
        const V p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), lut_lanes_of<Ops>(cs));
        y1 = Ops::vxor(y1, p1);
        y3 = Ops::vxor(y3, p1);
    }

    {
        const auto s2 = Ops::split(v2);
        const auto s3 = Ops::split(v3);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[3];
        const V m = Ops::mul_split(s2, lut_lanes_of<Ops>(cs));
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[4];
        y0 = Ops::madd_split(Ops::vxor(y0, m), s3, lut_lanes_of<Ops>(cs));
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[5];
        y1 = Ops::madd_split(Ops::vxor(y1, m), Ops::split_xor(s2, s3), lut_lanes_of<Ops>(cs));
    }

    {
        const auto su0 = Ops::split(Ops::vxor(v0, v2));
        const auto su1 = Ops::split(Ops::vxor(v1, v3));
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[6];
        const V m = Ops::mul_split(su0, lut_lanes_of<Ops>(cs));
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[7];
        y2 = Ops::madd_split(Ops::vxor(y2, m), su1, lut_lanes_of<Ops>(cs));
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[8];
        y3 = Ops::madd_split(Ops::vxor(y3, m), Ops::split_xor(su0, su1), lut_lanes_of<Ops>(cs));
    }
}

template <typename Ops>
static inline void finish_gf32_64b_lanes(uint8_t* dst,
                                         typename Ops::Vec a0, typename Ops::Vec a1,
                                         typename Ops::Vec a2, typename Ops::Vec a3,
                                         bool accumulate) noexcept {
    using V16 = typename Ops::Vec16;
    V16 y0 = Ops::hsum_lanes16(a0);
    V16 y2 = Ops::hsum_lanes16(a2);
    V16 y1 = Ops::hsum_lanes16(a1);
    V16 y3 = Ops::hsum_lanes16(a3);
    if (accumulate) {
        y0 = Ops::vxor16(y0, Ops::loadu16(dst + 0u));
        y2 = Ops::vxor16(y2, Ops::loadu16(dst + 16u));
        y1 = Ops::vxor16(y1, Ops::loadu16(dst + 32u));
        y3 = Ops::vxor16(y3, Ops::loadu16(dst + 48u));
    }
    Ops::storeu16(dst + 0u, y0);
    Ops::storeu16(dst + 16u, y2);
    Ops::storeu16(dst + 32u, y1);
    Ops::storeu16(dst + 48u, y3);
}


template <typename Ops>
SERVAL_FORCE_INLINE void nibble_zero64(uint8_t* dst) noexcept {
    if constexpr (requires { Ops::zero_bytes(dst, 64u); }) {
        Ops::zero_bytes(dst, 64u);
        return;
    }
    const auto z = Ops::zero();
    for (size_t off = 0u; off < 64u; off += Ops::kW) {
        Ops::storeu(dst + off, z);
    }
}

template <typename Ops>
SERVAL_FORCE_INLINE void nibble_copy64(uint8_t* dst, const uint8_t* src) noexcept {
    if constexpr (requires { Ops::copy_bytes(dst, src, 64u); }) {
        Ops::copy_bytes(dst, src, 64u);
        return;
    }
    for (size_t off = 0u; off < 64u; off += Ops::kW) {
        Ops::storeu(dst + off, Ops::loadu(src + off));
    }
}

template <typename Ops>
static inline void impl_tiny_scale_gf32_64b(uint8_t* dst, const uint8_t* src,
                                            uint32_t c32, bool accumulate) noexcept {
    if (c32 == 0u) {
        if (!accumulate) nibble_zero64<Ops>(dst);
        return;
    }
    if (c32 == 1u) {
        if (accumulate) {
            vec_xor_range<Ops>(dst, src, 64u);
        } else if (dst != src) {
            nibble_copy64<Ops>(dst, src);
        }
        return;
    }
    using V = typename Ops::Vec;
    const uint8_t* s_arr[1] = {src};
    Tw32Entry tws[Ops::kLanes16]{};
    tws[0] = make_tw32_rt(c32);
    V y0 = Ops::zero(), y1 = Ops::zero(), y2 = Ops::zero(), y3 = Ops::zero();
    if constexpr (!Ops::kLargeRegFile) {
        gf32_mac_acc4_lanes16_narrow<Ops>(y0, y1, y2, y3, s_arr, 1u, tws);
    } else {
        gf32_mac_acc4_luts<Ops>(y0, y1, y2, y3,
                                Ops::load_pkt_lanes16(s_arr, 1u, 0u),
                                Ops::load_pkt_lanes16(s_arr, 1u, 32u),
                                Ops::load_pkt_lanes16(s_arr, 1u, 16u),
                                Ops::load_pkt_lanes16(s_arr, 1u, 48u), tws);
    }
    finish_gf32_64b_lanes<Ops>(dst, y0, y1, y2, y3, accumulate);
}

template <typename Ops, bool FullLanes = false>
static SERVAL_FORCE_INLINE void gf32_mac_acc4_lanes16_narrow(
    typename Ops::Vec& y0, typename Ops::Vec& y1,
    typename Ops::Vec& y2, typename Ops::Vec& y3,
    const uint8_t* const* srcs, uint32_t rem,
    const Tw32Entry tws[Ops::kLanes16]) noexcept {
    using V = typename Ops::Vec;
    if constexpr (Ops::kLanes16 == 1u) {
        const uint8_t* p = srcs[0];
        const Tw32Entry* twp = &tws[0];
#if defined(__clang__)
        asm volatile("" : "+r"(p), "+r"(twp));
#endif
        {
            const V v0 = Ops::loadu(p + 0u);
            const V v1 = Ops::loadu(p + 32u);
            const V m = Ops::mul_split(Ops::split(v0), lut_of<Ops>(twp->k[0]));
            const V p0 = Ops::madd_split(m, Ops::split(v1), lut_of<Ops>(twp->k[1]));
            y0 = Ops::vxor(y0, p0);
            y2 = Ops::vxor(y2, p0);
            const V p1 = Ops::madd_split(m, Ops::split(Ops::vxor(v0, v1)), lut_of<Ops>(twp->k[2]));
            y1 = Ops::vxor(y1, p1);
            y3 = Ops::vxor(y3, p1);
        }
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
        asm volatile("" : "+x"(y0), "+x"(y1), "+x"(y2), "+x"(y3), "+r"(p), "+r"(twp));
#endif
        V v2 = Ops::loadu(p + 16u);
        V v3 = Ops::loadu(p + 48u);
        {
            const V m = Ops::mul_split(Ops::split(v2), lut_of<Ops>(twp->k[3]));
            y0 = Ops::vxor(y0, m);
            y1 = Ops::vxor(y1, m);
            y0 = Ops::madd_split(y0, Ops::split(v3), lut_of<Ops>(twp->k[4]));
            y1 = Ops::madd_split(y1, Ops::split(Ops::vxor(v2, v3)), lut_of<Ops>(twp->k[5]));
        }
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
        asm volatile("" : "+x"(y0), "+x"(y1), "+x"(v2), "+x"(v3), "+r"(p), "+r"(twp));
#elif defined(__GNUC__)
        asm volatile("" : "+r"(p));
#endif
        {
            const V u0 = Ops::vxor(Ops::loadu(p + 0u), v2);
            const V u1 = Ops::vxor(Ops::loadu(p + 32u), v3);
            const V m = Ops::mul_split(Ops::split(u0), lut_of<Ops>(twp->k[6]));
            y2 = Ops::vxor(y2, m);
            y3 = Ops::vxor(y3, m);
            y2 = Ops::madd_split(y2, Ops::split(u1), lut_of<Ops>(twp->k[7]));
            y3 = Ops::madd_split(y3, Ops::split(Ops::vxor(u0, u1)), lut_of<Ops>(twp->k[8]));
        }
        return;
    }
    const uint8_t* const* sp = srcs;
    const Tw32Entry* twp = tws;
#if defined(__clang__)
    asm volatile("" : "+r"(sp), "+r"(twp));
#endif
    const uint32_t eff_rem = FullLanes ? Ops::kLanes16 : rem;
    auto load_plane = [&](size_t rel_off) noexcept -> V {
        return Ops::load_pkt_lanes16(sp, eff_rem, rel_off);
    };
    auto lut_k = [&](uint32_t ki) noexcept {
        uint8_t cs[Ops::kLanes16];
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = twp[l].k[ki];
        return lut_lanes_of<Ops>(cs);
    };
    // 3-phase register-tight schedule for 16-reg x86 (<= 13/16 live XMM/YMM regs, only 6 loads!):
    // Phase 1 holds (v0, v1) -> frees both before Phase 2; Phase 2 holds (v2, v3) into Phase 3.
    {
        const V v0 = load_plane(0u);
        const V v1 = load_plane(32u);
        const V m = Ops::mul_split(Ops::split(v0), lut_k(0u));
        const V p0 = Ops::madd_split(m, Ops::split(v1), lut_k(1u));
        y0 = Ops::vxor(y0, p0);
        y2 = Ops::vxor(y2, p0);
        const V p1 = Ops::madd_split(m, Ops::split(Ops::vxor(v0, v1)), lut_k(2u));
        y1 = Ops::vxor(y1, p1);
        y3 = Ops::vxor(y3, p1);
    }
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
    asm volatile("" : "+x"(y0), "+x"(y1), "+x"(y2), "+x"(y3), "+r"(sp), "+r"(twp));
#endif
    V v2 = load_plane(16u);
    V v3 = load_plane(48u);
    {
        const V m = Ops::mul_split(Ops::split(v2), lut_k(3u));
        y0 = Ops::vxor(y0, m);
        y1 = Ops::vxor(y1, m);
        y0 = Ops::madd_split(y0, Ops::split(v3), lut_k(4u));
        y1 = Ops::madd_split(y1, Ops::split(Ops::vxor(v2, v3)), lut_k(5u));
    }
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
    asm volatile("" : "+x"(y0), "+x"(y1), "+x"(v2), "+x"(v3), "+r"(sp), "+r"(twp));
#elif defined(__GNUC__)
    asm volatile("" : "+r"(sp));
#endif
    {
        const V u0 = Ops::vxor(load_plane(0u), v2);
        const V u1 = Ops::vxor(load_plane(32u), v3);
        const V m = Ops::mul_split(Ops::split(u0), lut_k(6u));
        y2 = Ops::vxor(y2, m);
        y3 = Ops::vxor(y3, m);
        y2 = Ops::madd_split(y2, Ops::split(u1), lut_k(7u));
        y3 = Ops::madd_split(y3, Ops::split(Ops::vxor(u0, u1)), lut_k(8u));
    }
}

template <typename Ops>
static SERVAL_FORCE_INLINE void gf32_mac_acc4_strided_narrow(
    typename Ops::Vec& y0, typename Ops::Vec& y1,
    typename Ops::Vec& y2, typename Ops::Vec& y3,
    const uint8_t* sp, size_t s1, size_t s2, size_t s3,
    const Tw32Entry& tw) noexcept {
    using V = typename Ops::Vec;
    const Tw32Entry* twp = &tw;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(sp), "+r"(twp));
#endif
    // 3-phase 4-load register-tight schedule for 16-reg x86 (<= 14/16 live XMM/YMM regs, 4 loads, 0 spills):
    V u0 = Ops::loadu(sp);
    V u1 = Ops::loadu(sp + s2);
    {
        V m = Ops::mul_split(Ops::split(u0), lut_streamed_of<Ops>(twp->k[0]));
        const V p0 = Ops::madd_split(m, Ops::split(u1), lut_streamed_of<Ops>(twp->k[1]));
        y0 = Ops::vxor(y0, p0);
        y2 = Ops::vxor(y2, p0);
        const V p1 = Ops::madd_split(m, Ops::split(Ops::vxor(u0, u1)), lut_streamed_of<Ops>(twp->k[2]));
        y1 = Ops::vxor(y1, p1);
        y3 = Ops::vxor(y3, p1);
    }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    asm volatile("" : "+x"(y0), "+x"(y1), "+x"(y2), "+x"(y3), "+x"(u0), "+x"(u1), "+r"(sp), "+r"(twp));
#endif
    {
        const V v2 = Ops::loadu(sp + s1);
        const V v3 = Ops::loadu(sp + s3);
        u0 = Ops::vxor(u0, v2);
        u1 = Ops::vxor(u1, v3);
        const V m = Ops::mul_split(Ops::split(v2), lut_streamed_of<Ops>(twp->k[3]));
        y0 = Ops::vxor(y0, m);
        y1 = Ops::vxor(y1, m);
        y0 = Ops::madd_split(y0, Ops::split(v3), lut_streamed_of<Ops>(twp->k[4]));
        y1 = Ops::madd_split(y1, Ops::split(Ops::vxor(v2, v3)), lut_streamed_of<Ops>(twp->k[5]));
    }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    asm volatile("" : "+x"(y0), "+x"(y1), "+x"(y2), "+x"(y3), "+x"(u0), "+x"(u1), "+r"(twp));
#endif
    {
        const V m = Ops::mul_split(Ops::split(u0), lut_streamed_of<Ops>(twp->k[6]));
        y2 = Ops::vxor(y2, m);
        y3 = Ops::vxor(y3, m);
        y2 = Ops::madd_split(y2, Ops::split(u1), lut_streamed_of<Ops>(twp->k[7]));
        y3 = Ops::madd_split(y3, Ops::split(Ops::vxor(u0, u1)), lut_streamed_of<Ops>(twp->k[8]));
    }
}

template <typename Ops>
static inline void impl_tiny_dot_gf32_64b(uint8_t* dst, const uint8_t* const* srcs,
                                          const uint32_t* coeffs, uint32_t cnt,
                                          bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) nibble_zero64<Ops>(dst);
        return;
    }
    if constexpr (Ops::kLargeRegFile || Ops::kLanes16 > 1u) {
        if (cnt == 1u) {
            impl_tiny_scale_gf32_64b<Ops>(dst, srcs[0], coeffs[0], accumulate);
            return;
        }
    }
    using V = typename Ops::Vec;
    V y0 = Ops::zero(), y1 = Ops::zero(), y2 = Ops::zero(), y3 = Ops::zero();
    if constexpr (Ops::kLargeRegFile) {
        for (uint32_t i = 0u; i < cnt; i += Ops::kLanes16) {
            const uint32_t rem = (cnt - i < Ops::kLanes16) ? (cnt - i) : Ops::kLanes16;
            Tw32Entry tws[Ops::kLanes16];
            for (uint32_t l = 0u; l < rem; ++l) {
                tws[l] = make_tw32_rt(coeffs[i + l]);
            }
            for (uint32_t l = rem; l < Ops::kLanes16; ++l) {
                tws[l] = tws[0];
            }
            gf32_mac_acc4_luts<Ops>(y0, y1, y2, y3,
                                    Ops::load_pkt_lanes16(srcs + i, rem, 0u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 32u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 16u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 48u), tws);
        }
    } else {
        uint32_t i = 0u;
        for (; i + Ops::kLanes16 <= cnt; i += Ops::kLanes16) {
            Tw32Entry tws[Ops::kLanes16];
            for (uint32_t l = 0u; l < Ops::kLanes16; ++l) {
                tws[l] = make_tw32_rt(coeffs[i + l]);
            }
            gf32_mac_acc4_lanes16_narrow<Ops, true>(y0, y1, y2, y3, srcs + i, Ops::kLanes16, tws);
        }
        if constexpr (Ops::kLanes16 > 1u) {
            if (i < cnt) {
                const uint32_t rem = (cnt - i < Ops::kLanes16) ? (cnt - i) : Ops::kLanes16;
                Tw32Entry tws[Ops::kLanes16];
                tws[0] = make_tw32_rt(coeffs[i]);
                for (uint32_t l = 1u; l < Ops::kLanes16; ++l) {
                    tws[l] = (l < rem) ? make_tw32_rt(coeffs[i + l]) : tws[0];
                }
                gf32_mac_acc4_lanes16_narrow<Ops, false>(y0, y1, y2, y3, srcs + i, rem, tws);
            }
        }
    }
    finish_gf32_64b_lanes<Ops>(dst, y0, y1, y2, y3, accumulate);
}

template <typename Ops>
static inline void impl_tiny_dot_gf32_64b_indexed(uint8_t* dst, const uint8_t* const* srcs,
                                                  const uint8_t* z_idx, uint32_t cnt,
                                                  bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) nibble_zero64<Ops>(dst);
        return;
    }
    using V = typename Ops::Vec;
    V y0 = Ops::zero(), y1 = Ops::zero(), y2 = Ops::zero(), y3 = Ops::zero();
    if constexpr (Ops::kLargeRegFile) {
        for (uint32_t i = 0u; i < cnt; i += Ops::kLanes16) {
            const uint32_t rem = (cnt - i < Ops::kLanes16) ? (cnt - i) : Ops::kLanes16;
            Tw32Entry tws[Ops::kLanes16];
            for (uint32_t l = 0u; l < rem; ++l) {
                tws[l] = kTinyTw.tw32[z_idx[i + l] & 127u];
            }
            for (uint32_t l = rem; l < Ops::kLanes16; ++l) {
                tws[l] = tws[0];
            }
            gf32_mac_acc4_luts<Ops>(y0, y1, y2, y3,
                                    Ops::load_pkt_lanes16(srcs + i, rem, 0u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 32u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 16u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 48u), tws);
        }
    } else {
        uint32_t i = 0u;
        for (; i + Ops::kLanes16 <= cnt; i += Ops::kLanes16) {
            if constexpr (Ops::kLanes16 == 1u) {
                const Tw32Entry* twp = &kTinyTw.tw32[z_idx[i] & 127u];
                gf32_mac_acc4_lanes16_narrow<Ops, true>(y0, y1, y2, y3, srcs + i, 1u, twp);
            } else {
                Tw32Entry tws[Ops::kLanes16];
                for (uint32_t l = 0u; l < Ops::kLanes16; ++l) {
                    tws[l] = kTinyTw.tw32[z_idx[i + l] & 127u];
                }
                gf32_mac_acc4_lanes16_narrow<Ops, true>(y0, y1, y2, y3, srcs + i, Ops::kLanes16, tws);
            }
        }
        if constexpr (Ops::kLanes16 > 1u) {
            if (i < cnt) {
                const uint32_t rem = (cnt - i < Ops::kLanes16) ? (cnt - i) : Ops::kLanes16;
                Tw32Entry tws[Ops::kLanes16];
                tws[0] = kTinyTw.tw32[z_idx[i] & 127u];
                for (uint32_t l = 1u; l < Ops::kLanes16; ++l) {
                    tws[l] = (l < rem) ? kTinyTw.tw32[z_idx[i + l] & 127u] : tws[0];
                }
                gf32_mac_acc4_lanes16_narrow<Ops, false>(y0, y1, y2, y3, srcs + i, rem, tws);
            }
        }
    }
    finish_gf32_64b_lanes<Ops>(dst, y0, y1, y2, y3, accumulate);
}

// ============================================================================
// 2. Streaming GF(2^16) 1-Dst Dot-Product
//    32-reg ISAs: 3-src / 2-src fused i-outer hoisted-LUT L1D-slab sweep
//                 (1x LUT load/src, 1x linear src read, 3x less dst R/W, 0 spills!).
//    16-reg ISAs: 2 KiB L1D-slab hoisted-LUT sweep (0 spills, 2 splits/vec).
// ============================================================================

// Cache blocking is per half-plane, independent of OS page size. MTU-sized
// packets fit in one slab on either path, including iOS efficiency cores.
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
// Apple ARM64 (including iOS). Up to 12 x 8 KiB for larger payloads.
static constexpr size_t kNibbleEvalSlab = 8192u;
#else
// Android, Pi and other targets. 12 x 2 KiB leaves 8 KiB of a 32 KiB L1d.
static constexpr size_t kNibbleEvalSlab = 2048u;
#endif

template <typename Ops, bool Accumulate>
static SERVAL_NOINLINE void vec_mul_gf16_2src_range(
    uint8_t* d0, uint8_t* d1,
    const uint8_t* sa, const uint8_t* sb, size_t half,
    uint16_t ca, uint16_t cb, size_t n) noexcept {
    using V = typename Ops::Vec;
    const uint8_t a_b0 = static_cast<uint8_t>(ca & 0xFFu);
    const uint8_t a_b1 = static_cast<uint8_t>(ca >> 8u);
    const uint8_t a_k1 = kNibble.a20[a_b1];
    const uint8_t a_k2 = static_cast<uint8_t>(a_b0 ^ a_b1);
    const uint8_t b_b0 = static_cast<uint8_t>(cb & 0xFFu);
    const uint8_t b_b1 = static_cast<uint8_t>(cb >> 8u);
    const uint8_t b_k1 = kNibble.a20[b_b1];
    const uint8_t b_k2 = static_cast<uint8_t>(b_b0 ^ b_b1);

    const auto la0 = lut_of<Ops>(a_b0);
    const auto la1 = lut_of<Ops>(a_k1);
    const auto la2 = lut_of<Ops>(a_k2);
    const auto lb0 = lut_of<Ops>(b_b0);
    const auto lb1 = lut_of<Ops>(b_k1);
    const auto lb2 = lut_of<Ops>(b_k2);

    size_t off = 0u;
    for (; off + Ops::kW <= n; off += Ops::kW) {
        V a0, a1;
        {
            const auto sp0 = Ops::split(Ops::loadu(sa + off));
            const auto sp1 = Ops::split(Ops::loadu(sa + half + off));
            const auto sps = Ops::split_xor(sp0, sp1);
            if constexpr (Accumulate) {
                a0 = Ops::loadu(d0 + off);
                a1 = Ops::loadu(d1 + off);
                Ops::madd_split_both(a0, a1, sp0, la0);
                a0 = Ops::madd_split(a0, sp1, la1);
                a1 = Ops::madd_split(a1, sps, la2);
            } else {
                const V m = Ops::mul_split(sp0, la0);
                a0 = Ops::madd_split(m, sp1, la1);
                a1 = Ops::madd_split(m, sps, la2);
            }
        }
        {
            const auto sp0 = Ops::split(Ops::loadu(sb + off));
            const auto sp1 = Ops::split(Ops::loadu(sb + half + off));
            const auto sps = Ops::split_xor(sp0, sp1);
            Ops::madd_split_both(a0, a1, sp0, lb0);
            a0 = Ops::madd_split(a0, sp1, lb1);
            a1 = Ops::madd_split(a1, sps, lb2);
        }
        Ops::storeu(d0 + off, a0);
        Ops::storeu(d1 + off, a1);
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < n) {
            const auto mk = Ops::tail_mask(n - off);
            V a0, a1;
            {
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, sa + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, sa + half + off));
                const auto sps = Ops::split_xor(sp0, sp1);
                if constexpr (Accumulate) {
                    a0 = Ops::maskz_loadu(mk, d0 + off);
                    a1 = Ops::maskz_loadu(mk, d1 + off);
                    Ops::madd_split_both(a0, a1, sp0, la0);
                    a0 = Ops::madd_split(a0, sp1, la1);
                    a1 = Ops::madd_split(a1, sps, la2);
                } else {
                    const V m = Ops::mul_split(sp0, la0);
                    a0 = Ops::madd_split(m, sp1, la1);
                    a1 = Ops::madd_split(m, sps, la2);
                }
            }
            {
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, sb + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, sb + half + off));
                const auto sps = Ops::split_xor(sp0, sp1);
                Ops::madd_split_both(a0, a1, sp0, lb0);
                a0 = Ops::madd_split(a0, sp1, lb1);
                a1 = Ops::madd_split(a1, sps, lb2);
            }
            Ops::mask_storeu(d0 + off, mk, a0);
            Ops::mask_storeu(d1 + off, mk, a1);
        }
    } else {
        for (; off < n; ++off) {
            uint8_t a0 = Accumulate ? d0[off] : 0u;
            uint8_t a1 = Accumulate ? d1[off] : 0u;
            {
                const uint8_t v0 = sa[off], v1 = sa[half + off];
                const uint8_t m = gf8_mul_rt(v0, a_b0);
                a0 = static_cast<uint8_t>(a0 ^ m ^ gf8_mul_rt(v1, a_k1));
                a1 = static_cast<uint8_t>(a1 ^ m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), a_k2));
            }
            {
                const uint8_t v0 = sb[off], v1 = sb[half + off];
                const uint8_t m = gf8_mul_rt(v0, b_b0);
                a0 = static_cast<uint8_t>(a0 ^ m ^ gf8_mul_rt(v1, b_k1));
                a1 = static_cast<uint8_t>(a1 ^ m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), b_k2));
            }
            d0[off] = a0;
            d1[off] = a1;
        }
    }
}

template <typename Ops, bool Accumulate>
static SERVAL_NOINLINE void vec_mul_gf16_3src_range(
    uint8_t* d0, uint8_t* d1,
    const uint8_t* sa, const uint8_t* sb, const uint8_t* sc, size_t half,
    uint16_t ca, uint16_t cb, uint16_t cc, size_t n) noexcept {
    using V = typename Ops::Vec;
    const uint8_t a_b0 = static_cast<uint8_t>(ca & 0xFFu);
    const uint8_t a_b1 = static_cast<uint8_t>(ca >> 8u);
    const uint8_t a_k1 = kNibble.a20[a_b1];
    const uint8_t a_k2 = static_cast<uint8_t>(a_b0 ^ a_b1);
    const uint8_t b_b0 = static_cast<uint8_t>(cb & 0xFFu);
    const uint8_t b_b1 = static_cast<uint8_t>(cb >> 8u);
    const uint8_t b_k1 = kNibble.a20[b_b1];
    const uint8_t b_k2 = static_cast<uint8_t>(b_b0 ^ b_b1);
    const uint8_t c_b0 = static_cast<uint8_t>(cc & 0xFFu);
    const uint8_t c_b1 = static_cast<uint8_t>(cc >> 8u);
    const uint8_t c_k1 = kNibble.a20[c_b1];
    const uint8_t c_k2 = static_cast<uint8_t>(c_b0 ^ c_b1);

    const auto la0 = lut_of<Ops>(a_b0);
    const auto la1 = lut_of<Ops>(a_k1);
    const auto la2 = lut_of<Ops>(a_k2);
    const auto lb0 = lut_of<Ops>(b_b0);
    const auto lb1 = lut_of<Ops>(b_k1);
    const auto lb2 = lut_of<Ops>(b_k2);
    const auto lc0 = lut_of<Ops>(c_b0);
    const auto lc1 = lut_of<Ops>(c_k1);
    const auto lc2 = lut_of<Ops>(c_k2);

    auto fence_pair = [](V& x0, V& x1, const uint8_t*& p) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__aarch64__) || defined(_M_ARM64))
        asm volatile("" : "+w"(x0), "+w"(x1), "+r"(p));
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        asm volatile("" : "+x"(x0), "+x"(x1), "+r"(p));
#else
        (void)x0; (void)x1; (void)p;
#endif
    };

    size_t off = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (; off + Ops::kW <= n; off += Ops::kW) {
        const uint8_t* pa = sa + off;
        const uint8_t* pb = sb + off;
        const uint8_t* pc = sc + off;
        V a0, a1;
        {
            const V v0 = Ops::loadu(pa);
            const V v1 = Ops::loadu(pa + half);
            const V vs = Ops::vxor(v0, v1);
            if constexpr (Accumulate) {
                a0 = Ops::loadu(d0 + off);
                a1 = Ops::loadu(d1 + off);
                Ops::madd_split_both(a0, a1, Ops::split(v0), la0);
                fence_pair(a0, a1, pb);
                a0 = Ops::madd_split(a0, Ops::split(v1), la1);
                a1 = Ops::madd_split(a1, Ops::split(vs), la2);
            } else {
                const V m = Ops::mul_split(Ops::split(v0), la0);
                a0 = m;
                a1 = m;
                fence_pair(a0, a1, pb);
                a0 = Ops::madd_split(a0, Ops::split(v1), la1);
                a1 = Ops::madd_split(a1, Ops::split(vs), la2);
            }
            fence_pair(a0, a1, pb);
        }
        {
            const V v0 = Ops::loadu(pb);
            const V v1 = Ops::loadu(pb + half);
            const V vs = Ops::vxor(v0, v1);
            Ops::madd_split_both(a0, a1, Ops::split(v0), lb0);
            fence_pair(a0, a1, pc);
            a0 = Ops::madd_split(a0, Ops::split(v1), lb1);
            a1 = Ops::madd_split(a1, Ops::split(vs), lb2);
            fence_pair(a0, a1, pc);
        }
        {
            const V v0 = Ops::loadu(pc);
            const V v1 = Ops::loadu(pc + half);
            const V vs = Ops::vxor(v0, v1);
            Ops::madd_split_both(a0, a1, Ops::split(v0), lc0);
            fence_pair(a0, a1, pa);
            a0 = Ops::madd_split(a0, Ops::split(v1), lc1);
            a1 = Ops::madd_split(a1, Ops::split(vs), lc2);
        }
        Ops::storeu(d0 + off, a0);
        Ops::storeu(d1 + off, a1);
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < n) {
            const auto mk = Ops::tail_mask(n - off);
            V a0, a1;
            {
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, sa + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, sa + half + off));
                const auto sps = Ops::split_xor(sp0, sp1);
                if constexpr (Accumulate) {
                    a0 = Ops::maskz_loadu(mk, d0 + off);
                    a1 = Ops::maskz_loadu(mk, d1 + off);
                    Ops::madd_split_both(a0, a1, sp0, la0);
                    a0 = Ops::madd_split(a0, sp1, la1);
                    a1 = Ops::madd_split(a1, sps, la2);
                } else {
                    const V m = Ops::mul_split(sp0, la0);
                    a0 = Ops::madd_split(m, sp1, la1);
                    a1 = Ops::madd_split(m, sps, la2);
                }
            }
            {
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, sb + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, sb + half + off));
                const auto sps = Ops::split_xor(sp0, sp1);
                Ops::madd_split_both(a0, a1, sp0, lb0);
                a0 = Ops::madd_split(a0, sp1, lb1);
                a1 = Ops::madd_split(a1, sps, lb2);
            }
            {
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, sc + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, sc + half + off));
                const auto sps = Ops::split_xor(sp0, sp1);
                Ops::madd_split_both(a0, a1, sp0, lc0);
                a0 = Ops::madd_split(a0, sp1, lc1);
                a1 = Ops::madd_split(a1, sps, lc2);
            }
            Ops::mask_storeu(d0 + off, mk, a0);
            Ops::mask_storeu(d1 + off, mk, a1);
        }
    } else {
        for (; off < n; ++off) {
            uint8_t a0 = Accumulate ? d0[off] : 0u;
            uint8_t a1 = Accumulate ? d1[off] : 0u;
            {
                const uint8_t v0 = sa[off], v1 = sa[half + off];
                const uint8_t m = gf8_mul_rt(v0, a_b0);
                a0 = static_cast<uint8_t>(a0 ^ m ^ gf8_mul_rt(v1, a_k1));
                a1 = static_cast<uint8_t>(a1 ^ m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), a_k2));
            }
            {
                const uint8_t v0 = sb[off], v1 = sb[half + off];
                const uint8_t m = gf8_mul_rt(v0, b_b0);
                a0 = static_cast<uint8_t>(a0 ^ m ^ gf8_mul_rt(v1, b_k1));
                a1 = static_cast<uint8_t>(a1 ^ m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), b_k2));
            }
            {
                const uint8_t v0 = sc[off], v1 = sc[half + off];
                const uint8_t m = gf8_mul_rt(v0, c_b0);
                a0 = static_cast<uint8_t>(a0 ^ m ^ gf8_mul_rt(v1, c_k1));
                a1 = static_cast<uint8_t>(a1 ^ m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), c_k2));
            }
            d0[off] = a0;
            d1[off] = a1;
        }
    }
}

template <typename V>
static SERVAL_FORCE_INLINE void nibble_vec_fence([[maybe_unused]] V& v) noexcept {
#if defined(__aarch64__) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+w"(v));
#elif defined(__AVX512F__) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+v"(v));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+x"(v));
#endif
}

template <typename V>
static SERVAL_FORCE_INLINE void nibble_vec_fence2([[maybe_unused]] V& a,
                                                   [[maybe_unused]] V& b) noexcept {
#if defined(__aarch64__) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+w"(a), "+w"(b));
#elif defined(__AVX512F__) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+v"(a), "+v"(b));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+x"(a), "+x"(b));
#endif
}

template <typename Ops>
[[maybe_unused]] static SERVAL_NOINLINE void dot_gf16_small_regfile_2w_leaf(
    uint8_t* SERVAL_RESTRICT d0,
    uint8_t* SERVAL_RESTRICT d1,
    const uint8_t* const* SERVAL_RESTRICT u_s,
    uint32_t n_u,
    const uint8_t* const* SERVAL_RESTRICT g8_s,
    const NibblePair* const* SERVAL_RESTRICT g8_lp,
    uint32_t n_g8,
    const uint8_t* const* SERVAL_RESTRICT g16_s,
    const NibblePair* const (* SERVAL_RESTRICT g16_lp)[3],
    uint32_t n_g16,
    size_t vec_len,
    size_t half,
    bool acc_cur) noexcept {
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
    size_t o = 0u;
#if defined(__clang__)
    _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
    _Pragma("GCC unroll 1")
#endif
    for (; o + 2u * W <= vec_len; o += 2u * W) {
        V a0 = acc_cur ? Ops::loadu(d0 + o) : Ops::zero();
        V a1 = acc_cur ? Ops::loadu(d1 + o) : Ops::zero();
        V b0 = acc_cur ? Ops::loadu(d0 + o + W) : Ops::zero();
        V b1 = acc_cur ? Ops::loadu(d1 + o + W) : Ops::zero();
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (uint32_t i = 0u; i < n_u; ++i) {
            const uint8_t* const sp = u_s[i];
            a0 = Ops::vxor(a0, Ops::loadu(sp + o));
            a1 = Ops::vxor(a1, Ops::loadu(sp + half + o));
            b0 = Ops::vxor(b0, Ops::loadu(sp + o + W));
            b1 = Ops::vxor(b1, Ops::loadu(sp + half + o + W));
        }
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (uint32_t i = 0u; i < n_g8; ++i) {
#if defined(__GNUC__) || defined(__clang__)
            if (i + 3u < n_g8) {
                __builtin_prefetch(g8_s[i + 3u] + o, 0, 3);
                __builtin_prefetch(g8_s[i + 3u] + half + o, 0, 3);
            }
#endif
            const uint8_t* const sp = g8_s[i];
            const auto l0 = Ops::load_lut(g8_lp[i]->lo, g8_lp[i]->hi);
            a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(sp + o)), l0);
            a1 = Ops::madd_split(a1, Ops::split(Ops::loadu(sp + half + o)), l0);
            nibble_vec_fence2(a0, a1);
            b0 = Ops::madd_split(b0, Ops::split(Ops::loadu(sp + o + W)), l0);
            b1 = Ops::madd_split(b1, Ops::split(Ops::loadu(sp + half + o + W)), l0);
            nibble_vec_fence2(b0, b1);
        }
        const NibblePair* const (*kpf)[3] = g16_lp;
        asm volatile("" : "+r"(kpf));
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (uint32_t i = 0u; i < n_g16; ++i) {
#if defined(__GNUC__) || defined(__clang__)
            if (i + 3u < n_g16) {
                __builtin_prefetch(g16_s[i + 3u] + o, 0, 3);
                __builtin_prefetch(g16_s[i + 3u] + half + o, 0, 3);
            }
#endif
            const uint8_t* const sp = g16_s[i];
            const NibblePair* const* const lp = kpf[i];
            V v0_a = Ops::loadu(sp + o);
            V v0_b = Ops::loadu(sp + o + W);
            {
                const auto l0 = Ops::load_lut(lp[0]->lo, lp[0]->hi);
                Ops::madd_split_both(a0, a1, Ops::split(v0_a), l0);
                Ops::madd_split_both(b0, b1, Ops::split(v0_b), l0);
            }
            nibble_vec_fence2(a0, b0);
            {
                const V v1_a = Ops::loadu(sp + half + o);
                const V v1_b = Ops::loadu(sp + half + o + W);
                const auto l1 = Ops::load_lut(lp[1]->lo, lp[1]->hi);
                a0 = Ops::madd_split(a0, Ops::split(v1_a), l1);
                b0 = Ops::madd_split(b0, Ops::split(v1_b), l1);
                v0_a = Ops::vxor(v0_a, v1_a);
                v0_b = Ops::vxor(v0_b, v1_b);
            }
            nibble_vec_fence2(v0_a, v0_b);
            {
                const auto l2 = Ops::load_lut(lp[2]->lo, lp[2]->hi);
                a1 = Ops::madd_split(a1, Ops::split(v0_a), l2);
                b1 = Ops::madd_split(b1, Ops::split(v0_b), l2);
            }
            nibble_vec_fence2(a1, b1);
        }
        Ops::storeu(d0 + o, a0);     Ops::storeu(d1 + o, a1);
        Ops::storeu(d0 + o + W, b0); Ops::storeu(d1 + o + W, b1);
    }
    for (; o + W <= vec_len; o += W) {
        V a0 = acc_cur ? Ops::loadu(d0 + o) : Ops::zero();
        V a1 = acc_cur ? Ops::loadu(d1 + o) : Ops::zero();
        for (uint32_t i = 0u; i < n_u; ++i) {
            a0 = Ops::vxor(a0, Ops::loadu(u_s[i] + o));
            a1 = Ops::vxor(a1, Ops::loadu(u_s[i] + half + o));
        }
        for (uint32_t i = 0u; i < n_g8; ++i) {
            const auto l0 = Ops::load_lut(g8_lp[i]->lo, g8_lp[i]->hi);
            a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(g8_s[i] + o)), l0);
            a1 = Ops::madd_split(a1, Ops::split(Ops::loadu(g8_s[i] + half + o)), l0);
            nibble_vec_fence2(a0, a1);
        }
        const NibblePair* const (*kpf)[3] = g16_lp;
        asm volatile("" : "+r"(kpf));
        for (uint32_t i = 0u; i < n_g16; ++i) {
            const uint8_t* const sp = g16_s[i];
            const NibblePair* const* const lp = kpf[i];
            const auto s0 = Ops::split(Ops::loadu(sp + o));
            Ops::madd_split_both(a0, a1, s0, Ops::load_lut(lp[0]->lo, lp[0]->hi));
            const auto s1 = Ops::split(Ops::loadu(sp + half + o));
            a0 = Ops::madd_split(a0, s1, Ops::load_lut(lp[1]->lo, lp[1]->hi));
            const auto ss = Ops::split_xor(s0, s1);
            a1 = Ops::madd_split(a1, ss, Ops::load_lut(lp[2]->lo, lp[2]->hi));
        }
        Ops::storeu(d0 + o, a0); Ops::storeu(d1 + o, a1);
    }
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void impl_stream_dot_gf16_1dst(uint8_t* dst, const uint8_t* const* srcs,
                                             const uint16_t* coeffs, uint32_t cnt,
                                             size_t coded_bytes, bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    if (SERVAL_UNLIKELY(half == 0u)) {
        if (!accumulate) vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    uint8_t* const dst_hi = dst + half;
    if (cnt == 1u) {
        vec_mul_gf16_c16_range<Ops>(dst, dst_hi, srcs[0], srcs[0] + half, coeffs[0], half, accumulate);
        return;
    }

    bool has_dst_alias = false;
    uint16_t dst_c = accumulate ? 1u : 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst) {
            has_dst_alias = true;
            dst_c = static_cast<uint16_t>(dst_c ^ coeffs[i]);
        }
    }
    if (has_dst_alias) {
        if (dst_c == 0u) {
            accumulate = false;
        } else {
            if (dst_c != 1u) {
                vec_mul_gf16_c16_range<Ops>(dst, dst_hi, dst, dst_hi, dst_c, half, false);
            }
            accumulate = true;
        }
    }

    if constexpr (Ops::kLargeRegFile) {
        static constexpr size_t kSlab =
            (sizeof(typename Ops::Vec) == 16u) ? kNibbleEvalSlab : 2048u;
        for (size_t sl = 0u; sl < half; sl += kSlab) {
            const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
            uint8_t* const d0 = dst + sl;
            uint8_t* const d1 = dst_hi + sl;
            bool acc_cur = accumulate;
            const uint8_t* p_s[3];
            uint16_t p_c[3];
            uint32_t n_p = 0u;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint16_t c = coeffs[i];
                if (c == 0u || srcs[i] == dst) continue;
                const uint8_t* const s0 = srcs[i] + sl;
                if (c == 1u) {
                    if (acc_cur) {
                        vec_xor_range<Ops>(d0, s0, sl_len);
                        vec_xor_range<Ops>(d1, s0 + half, sl_len);
                    } else {
                        if (d0 != s0) vec_copy_range<Ops>(d0, s0, sl_len);
                        if (d1 != s0 + half) vec_copy_range<Ops>(d1, s0 + half, sl_len);
                        acc_cur = true;
                    }
                    continue;
                }
                p_s[n_p] = s0;
                p_c[n_p] = c;
                if (++n_p == 3u) {
                    if (acc_cur) {
                        vec_mul_gf16_3src_range<Ops, true>(d0, d1, p_s[0], p_s[1], p_s[2],
                                                           half, p_c[0], p_c[1], p_c[2], sl_len);
                    } else {
                        vec_mul_gf16_3src_range<Ops, false>(d0, d1, p_s[0], p_s[1], p_s[2],
                                                            half, p_c[0], p_c[1], p_c[2], sl_len);
                        acc_cur = true;
                    }
                    n_p = 0u;
                }
            }
            if (n_p == 2u) {
                if (acc_cur) {
                    vec_mul_gf16_2src_range<Ops, true>(d0, d1, p_s[0], p_s[1],
                                                       half, p_c[0], p_c[1], sl_len);
                } else {
                    vec_mul_gf16_2src_range<Ops, false>(d0, d1, p_s[0], p_s[1],
                                                        half, p_c[0], p_c[1], sl_len);
                    acc_cur = true;
                }
            } else if (n_p == 1u) {
                vec_mul_gf16_c16_range<Ops>(d0, d1, p_s[0], p_s[0] + half, p_c[0], sl_len, acc_cur);
                acc_cur = true;
            }
            if (!acc_cur) {
                vec_zero_range<Ops>(d0, sl_len);
                vec_zero_range<Ops>(d1, sl_len);
            }
        }
        return;
    }

    constexpr size_t W = Ops::kW;
    const size_t vec_len = (half / W) * W;
    static constexpr uint32_t kBatch = 64u;
    bool acc_cur = accumulate;
    bool any_written = false;
    for (uint32_t base = 0u; base < cnt; base += kBatch) {
        const uint32_t lim = (cnt - base > kBatch) ? (base + kBatch) : cnt;
        const uint8_t* u_s[kBatch];
        const uint8_t* g8_s[kBatch];
        const NibblePair* g8_lp[kBatch];
        const uint8_t* g16_s[kBatch];
        const NibblePair* g16_lp_buf[kBatch][3];
        const NibblePair* (*g16_lp)[3] = g16_lp_buf;
        asm volatile("" : "+r"(g16_lp) : : "memory");
        uint32_t n_u = 0u, n_g8 = 0u, n_g16 = 0u;
        for (uint32_t i = base; i < lim; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u || srcs[i] == dst) continue;
            if (c == 1u) {
                u_s[n_u++] = srcs[i];
            } else if ((c >> 8u) == 0u) {
                g8_s[n_g8] = srcs[i];
                g8_lp[n_g8] = &kNibble.entry[c & 0xFFu];
                ++n_g8;
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                g16_s[n_g16] = srcs[i];
                g16_lp[n_g16][0] = &kNibble.entry[b0];
                g16_lp[n_g16][1] = &kNibble.entry[kNibble.a20[b1]];
                g16_lp[n_g16][2] = &kNibble.entry[static_cast<uint8_t>(b0 ^ b1)];
                ++n_g16;
            }
        }
        const uint32_t n_tot = n_u + n_g8 + n_g16;
        if (n_tot == 0u) continue;
        any_written = true;
        if (n_tot == 1u || vec_len == 0u) {
            for (uint32_t i = base; i < lim; ++i) {
                const uint16_t c = coeffs[i];
                if (c == 0u || srcs[i] == dst) continue;
                vec_mul_gf16_c16_range<Ops>(dst, dst_hi, srcs[i], srcs[i] + half, c, half, acc_cur);
                acc_cur = true;
            }
            continue;
        }
        dot_gf16_small_regfile_2w_leaf<Ops>(dst, dst_hi, u_s, n_u, g8_s, g8_lp, n_g8, g16_s, g16_lp, n_g16, vec_len, half, acc_cur);
        if (vec_len < half) {
            const size_t tail = half - vec_len;
            bool acc_t = acc_cur;
            for (uint32_t i = base; i < lim; ++i) {
                const uint16_t c = coeffs[i];
                if (c == 0u || srcs[i] == dst) continue;
                vec_mul_gf16_c16_range<Ops>(dst + vec_len, dst_hi + vec_len, srcs[i] + vec_len, srcs[i] + half + vec_len, c, tail, acc_t);
                acc_t = true;
            }
        }
        acc_cur = true;
    }
    if (!any_written && !accumulate) {
        vec_zero_range<Ops>(dst, half);
        vec_zero_range<Ops>(dst_hi, half);
    }
}

// ============================================================================
// 3. Serval v3 Pure-XOR CRT + GF(2^8) + Odd GF(2^16) Moments Compute Leaves
//    (Zero stack buffers in vector loops, zero register spills, zero %ymm leaks in AVX-128)
// ============================================================================


template <typename Ops>
static inline void impl_stream_xor3_buf(uint8_t* dst,
                                        const uint8_t* src_a,
                                        const uint8_t* src_b,
                                        size_t coded_bytes) noexcept {
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
    constexpr size_t W4 = W * 4u;
    size_t off = 0u;
    for (; off + W4 <= coded_bytes; off += W4) {
        V r0 = Ops::vxor(Ops::loadu(src_a + off), Ops::loadu(src_b + off));
        V r1 = Ops::vxor(Ops::loadu(src_a + off + W), Ops::loadu(src_b + off + W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        nibble_vec_fence2(r0, r1);
#endif
        V r2 = Ops::vxor(Ops::loadu(src_a + off + 2u * W), Ops::loadu(src_b + off + 2u * W));
        V r3 = Ops::vxor(Ops::loadu(src_a + off + 3u * W), Ops::loadu(src_b + off + 3u * W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        nibble_vec_fence2(r2, r3);
#endif
        Ops::storeu(dst + off, r0);
        Ops::storeu(dst + off + W, r1);
        Ops::storeu(dst + off + 2u * W, r2);
        Ops::storeu(dst + off + 3u * W, r3);
    }
    for (; off + W <= coded_bytes; off += W) {
        V r = Ops::vxor(Ops::loadu(src_a + off), Ops::loadu(src_b + off));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        nibble_vec_fence(r);
#endif
        Ops::storeu(dst + off, r);
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < coded_bytes) {
            const auto mk = Ops::tail_mask(coded_bytes - off);
            Ops::mask_storeu(dst + off, mk,
                             Ops::vxor(Ops::maskz_loadu(mk, src_a + off),
                                       Ops::maskz_loadu(mk, src_b + off)));
        }
    } else {
        for (; off + 8u <= coded_bytes; off += 8u) {
            uint64_t a = 0u, b = 0u;
            std::memcpy(&a, src_a + off, 8u);
            std::memcpy(&b, src_b + off, 8u);
            const uint64_t r = a ^ b;
            std::memcpy(dst + off, &r, 8u);
        }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        SERVAL_AVX128_NOVEC_LOOP
#endif
        for (; off < coded_bytes; ++off) {
            dst[off] = static_cast<uint8_t>(src_a[off] ^ src_b[off]);
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void impl_stream_xor_1dst(uint8_t* dst,
                                        const uint8_t* const* srcs,
                                        uint32_t cnt,
                                        size_t coded_bytes,
                                        bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    bool keep_dst = accumulate;
    bool any_alias = false;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t i = 0u; i < cnt; ++i) {
        asm("" : "+r"(i));
        if (srcs[i] == dst) {
            any_alias = true;
            keep_dst = !keep_dst;
        }
    }
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
    constexpr size_t W4 = W * 4u;

    if (!any_alias) {
        size_t off = 0u;
        for (; off + W4 <= coded_bytes; off += W4) {
            V a0, a1, a2, a3;
            uint32_t i = 0u;
            if (accumulate) {
                a0 = Ops::loadu(dst + off);
                a1 = Ops::loadu(dst + off + W);
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a0, a1);
#endif
                a2 = Ops::loadu(dst + off + 2u * W);
                a3 = Ops::loadu(dst + off + 3u * W);
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a2, a3);
#endif
            } else if (cnt >= 2u) {
                const uint8_t* const s0 = srcs[0] + off;
                const uint8_t* const s1 = srcs[1] + off;
                a0 = Ops::vxor(Ops::loadu(s0), Ops::loadu(s1));
                a1 = Ops::vxor(Ops::loadu(s0 + W), Ops::loadu(s1 + W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a0, a1);
#endif
                a2 = Ops::vxor(Ops::loadu(s0 + 2u * W), Ops::loadu(s1 + 2u * W));
                a3 = Ops::vxor(Ops::loadu(s0 + 3u * W), Ops::loadu(s1 + 3u * W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a2, a3);
#endif
                i = 2u;
            } else {
                const uint8_t* const s0 = srcs[0] + off;
                a0 = Ops::loadu(s0);
                a1 = Ops::loadu(s0 + W);
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a0, a1);
#endif
                a2 = Ops::loadu(s0 + 2u * W);
                a3 = Ops::loadu(s0 + 3u * W);
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a2, a3);
#endif
                i = 1u;
            }
            for (; i + 2u <= cnt; i += 2u) {
                const uint8_t* const sa = srcs[i] + off;
                const uint8_t* const sb = srcs[i + 1u] + off;
                a0 = Ops::vxor3(a0, Ops::loadu(sa), Ops::loadu(sb));
                a1 = Ops::vxor3(a1, Ops::loadu(sa + W), Ops::loadu(sb + W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a0, a1);
#endif
                a2 = Ops::vxor3(a2, Ops::loadu(sa + 2u * W), Ops::loadu(sb + 2u * W));
                a3 = Ops::vxor3(a3, Ops::loadu(sa + 3u * W), Ops::loadu(sb + 3u * W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a2, a3);
#endif
            }
            if (i < cnt) {
                const uint8_t* const sa = srcs[i] + off;
                a0 = Ops::vxor(a0, Ops::loadu(sa));
                a1 = Ops::vxor(a1, Ops::loadu(sa + W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a0, a1);
#endif
                a2 = Ops::vxor(a2, Ops::loadu(sa + 2u * W));
                a3 = Ops::vxor(a3, Ops::loadu(sa + 3u * W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a2, a3);
#endif
            }
            Ops::storeu(dst + off, a0);
            Ops::storeu(dst + off + W, a1);
            Ops::storeu(dst + off + 2u * W, a2);
            Ops::storeu(dst + off + 3u * W, a3);
        }
        for (; off + W <= coded_bytes; off += W) {
            V a = accumulate ? Ops::loadu(dst + off) : Ops::loadu(srcs[0] + off);
            for (uint32_t i = accumulate ? 0u : 1u; i < cnt; ++i) {
                a = Ops::vxor(a, Ops::loadu(srcs[i] + off));
            }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence(a);
#endif
            Ops::storeu(dst + off, a);
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < coded_bytes) {
                const auto mk = Ops::tail_mask(coded_bytes - off);
                V a = accumulate ? Ops::maskz_loadu(mk, dst + off) : Ops::maskz_loadu(mk, srcs[0] + off);
                for (uint32_t i = accumulate ? 0u : 1u; i < cnt; ++i) {
                    a = Ops::vxor(a, Ops::maskz_loadu(mk, srcs[i] + off));
                }
                Ops::mask_storeu(dst + off, mk, a);
            }
        } else {
            for (; off + 8u <= coded_bytes; off += 8u) {
                uint64_t acc = 0u;
                if (accumulate) std::memcpy(&acc, dst + off, 8u);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t i = 0u; i < cnt; ++i) {
                    asm("" : "+r"(i));
                    uint64_t v = 0u;
                    std::memcpy(&v, srcs[i] + off, 8u);
                    acc ^= v;
                }
                std::memcpy(dst + off, &acc, 8u);
            }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            SERVAL_AVX128_NOVEC_LOOP
#endif
            for (; off < coded_bytes; ++off) {
                asm volatile("" : "+r"(off));
                uint8_t acc = accumulate ? dst[off] : 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t i = 0u; i < cnt; ++i) { asm("" : "+r"(i)); acc ^= srcs[i][off]; }
                dst[off] = acc;
            }
        }
        return;
    }

    if (!keep_dst) {
        vec_zero_range<Ops>(dst, coded_bytes);
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] != dst) {
            vec_xor_range<Ops>(dst, srcs[i], coded_bytes);
        }
    }
}

template <typename Ops>
static inline void impl_stream_scale_gf8_1src(uint8_t* dst,
                                              const uint8_t* src,
                                              uint8_t c8,
                                              size_t coded_bytes,
                                              bool accumulate) noexcept {
    vec_mul_gf8_range<Ops>(dst, src, c8, coded_bytes, accumulate);
}

template <typename Ops>
static inline void impl_stream_scale_gf16_1src(uint8_t* dst,
                                               const uint8_t* src,
                                               uint16_t c16,
                                               size_t coded_bytes,
                                               bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if ((c16 >> 8u) == 0u) {
        vec_mul_gf8_range<Ops>(dst, src, static_cast<uint8_t>(c16), coded_bytes, accumulate);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    vec_mul_gf16_c16_range<Ops>(dst, dst + half, src, src + half, c16, half, accumulate);
}

template <typename Ops>
static SERVAL_NOINLINE size_t dot_gf8_noalias_vec_core(uint8_t* SERVAL_RESTRICT dst,
                                                       const uint8_t* const* SERVAL_RESTRICT mul_srcs,
                                                       const uint8_t* const* SERVAL_RESTRICT unit_srcs,
                                                       uint32_t n_unit,
                                                       const uint8_t* SERVAL_RESTRICT r_off,
                                                       const uint8_t* SERVAL_RESTRICT r_len,
                                                       const typename Ops::Lut* SERVAL_RESTRICT r_luts,
                                                       uint32_t n_r,
                                                       size_t coded_bytes,
                                                       bool accumulate) noexcept {
    using V = typename Ops::Vec;
    using Lut = typename Ops::Lut;
    constexpr size_t W = Ops::kW;
    size_t off = 0u;
    if constexpr (Ops::kLargeRegFile) {
        constexpr size_t W4 = W * 4u;
        for (; off + W4 <= coded_bytes; off += W4) {
            V a0 = accumulate ? Ops::loadu(dst + off) : Ops::zero();
            V a1 = accumulate ? Ops::loadu(dst + off + W) : Ops::zero();
            V a2 = accumulate ? Ops::loadu(dst + off + 2u * W) : Ops::zero();
            V a3 = accumulate ? Ops::loadu(dst + off + 3u * W) : Ops::zero();
            uint32_t u = 0u;
            for (; u + 2u <= n_unit; u += 2u) {
                const uint8_t* const sa = unit_srcs[u] + off;
                const uint8_t* const sb = unit_srcs[u + 1u] + off;
                a0 = Ops::vxor3(a0, Ops::loadu(sa), Ops::loadu(sb));
                a1 = Ops::vxor3(a1, Ops::loadu(sa + W), Ops::loadu(sb + W));
                a2 = Ops::vxor3(a2, Ops::loadu(sa + 2u * W), Ops::loadu(sb + 2u * W));
                a3 = Ops::vxor3(a3, Ops::loadu(sa + 3u * W), Ops::loadu(sb + 3u * W));
            }
            if (u < n_unit) {
                const uint8_t* const sa = unit_srcs[u] + off;
                a0 = Ops::vxor(a0, Ops::loadu(sa));
                a1 = Ops::vxor(a1, Ops::loadu(sa + W));
                a2 = Ops::vxor(a2, Ops::loadu(sa + 2u * W));
                a3 = Ops::vxor(a3, Ops::loadu(sa + 3u * W));
            }
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t r = 0u; r < n_r; ++r) {
                const uint8_t* const* const rp = mul_srcs + r_off[r];
                const uint32_t len = r_len[r];
                const Lut& lut = r_luts[r];
                const uint8_t* const s0 = rp[0] + off;
                V x0 = Ops::loadu(s0);
                V x1 = Ops::loadu(s0 + W);
                V x2 = Ops::loadu(s0 + 2u * W);
                V x3 = Ops::loadu(s0 + 3u * W);
                uint32_t j = 1u;
                for (; j + 2u <= len; j += 2u) {
                    const uint8_t* const sa = rp[j] + off;
                    const uint8_t* const sb = rp[j + 1u] + off;
                    x0 = Ops::vxor3(x0, Ops::loadu(sa), Ops::loadu(sb));
                    x1 = Ops::vxor3(x1, Ops::loadu(sa + W), Ops::loadu(sb + W));
                    x2 = Ops::vxor3(x2, Ops::loadu(sa + 2u * W), Ops::loadu(sb + 2u * W));
                    x3 = Ops::vxor3(x3, Ops::loadu(sa + 3u * W), Ops::loadu(sb + 3u * W));
                }
                if (j < len) {
                    const uint8_t* const sa = rp[j] + off;
                    x0 = Ops::vxor(x0, Ops::loadu(sa));
                    x1 = Ops::vxor(x1, Ops::loadu(sa + W));
                    x2 = Ops::vxor(x2, Ops::loadu(sa + 2u * W));
                    x3 = Ops::vxor(x3, Ops::loadu(sa + 3u * W));
                }
                a0 = Ops::madd_split(a0, Ops::split(x0), lut);
                a1 = Ops::madd_split(a1, Ops::split(x1), lut);
                a2 = Ops::madd_split(a2, Ops::split(x2), lut);
                a3 = Ops::madd_split(a3, Ops::split(x3), lut);
            }
            Ops::storeu(dst + off, a0);
            Ops::storeu(dst + off + W, a1);
            Ops::storeu(dst + off + 2u * W, a2);
            Ops::storeu(dst + off + 3u * W, a3);
        }
    } else {
        constexpr size_t W4 = W * 4u;
        for (; off + W4 <= coded_bytes; off += W4) {
            V a0 = accumulate ? Ops::loadu(dst + off) : Ops::zero();
            V a1 = accumulate ? Ops::loadu(dst + off + W) : Ops::zero();
            V a2 = accumulate ? Ops::loadu(dst + off + 2u * W) : Ops::zero();
            V a3 = accumulate ? Ops::loadu(dst + off + 3u * W) : Ops::zero();
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a0, a1);
            nibble_vec_fence2(a2, a3);
            SERVAL_AVX128_NOVEC_LOOP
#endif
            for (uint32_t u = 0u; u < n_unit; ++u) {
                const uint8_t* const sa = unit_srcs[u] + off;
                a0 = Ops::vxor(a0, Ops::loadu(sa));
                a1 = Ops::vxor(a1, Ops::loadu(sa + W));
                a2 = Ops::vxor(a2, Ops::loadu(sa + 2u * W));
                a3 = Ops::vxor(a3, Ops::loadu(sa + 3u * W));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a0, a1);
                nibble_vec_fence2(a2, a3);
#endif
            }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t r = 0u; r < n_r; ++r) {
                const uint8_t* const* const rp = mul_srcs + r_off[r];
                const uint32_t len = r_len[r];
                const Lut& lut = r_luts[r];
                {
                    V x0 = Ops::loadu(rp[0] + off);
                    V x1 = Ops::loadu(rp[0] + off + W);
                    for (uint32_t j = 1u; j < len; ++j) {
                        const uint8_t* const sa = rp[j] + off;
                        x0 = Ops::vxor(x0, Ops::loadu(sa));
                        x1 = Ops::vxor(x1, Ops::loadu(sa + W));
                    }
                    a0 = Ops::madd_split(a0, Ops::split(x0), lut);
                    nibble_vec_fence2(a0, x1);
                    a1 = Ops::madd_split(a1, Ops::split(x1), lut);
                }
                nibble_vec_fence2(a0, a1);
                {
                    V x2 = Ops::loadu(rp[0] + off + 2u * W);
                    V x3 = Ops::loadu(rp[0] + off + 3u * W);
                    for (uint32_t j = 1u; j < len; ++j) {
                        const uint8_t* const sa = rp[j] + off;
                        x2 = Ops::vxor(x2, Ops::loadu(sa + 2u * W));
                        x3 = Ops::vxor(x3, Ops::loadu(sa + 3u * W));
                    }
                    a2 = Ops::madd_split(a2, Ops::split(x2), lut);
                    nibble_vec_fence2(a2, x3);
                    a3 = Ops::madd_split(a3, Ops::split(x3), lut);
                }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence2(a2, a3);
#endif
            }
            Ops::storeu(dst + off, a0);
            Ops::storeu(dst + off + W, a1);
            Ops::storeu(dst + off + 2u * W, a2);
            Ops::storeu(dst + off + 3u * W, a3);
        }
    }
    for (; off + W <= coded_bytes; off += W) {
        V a0 = accumulate ? Ops::loadu(dst + off) : Ops::zero();
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        nibble_vec_fence(a0);
        SERVAL_AVX128_NOVEC_LOOP
#endif
        for (uint32_t u = 0u; u < n_unit; ++u) {
            a0 = Ops::vxor(a0, Ops::loadu(unit_srcs[u] + off));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence(a0);
#endif
        }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t r = 0u; r < n_r; ++r) {
            const uint8_t* const* const rp = mul_srcs + r_off[r];
            const uint32_t len = r_len[r];
            V x0 = Ops::loadu(rp[0] + off);
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence(x0);
            SERVAL_AVX128_NOVEC_LOOP
#endif
            for (uint32_t j = 1u; j < len; ++j) {
                x0 = Ops::vxor(x0, Ops::loadu(rp[j] + off));
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                nibble_vec_fence(x0);
#endif
            }
            nibble_vec_fence(x0);
            a0 = Ops::madd_split(a0, Ops::split(x0), r_luts[r]);
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence(a0);
#endif
        }
        Ops::storeu(dst + off, a0);
    }
    return off;
}

template <typename Ops>
static SERVAL_NOINLINE void impl_dot_gf8_batch_noalias(uint8_t* dst,
                                                       const uint8_t* const* mul_srcs,
                                                       const uint8_t* mul_cs,
                                                       uint32_t n_mul,
                                                       const uint8_t* const* unit_srcs,
                                                       uint32_t n_unit,
                                                       size_t coded_bytes,
                                                       bool accumulate) noexcept {
    using Lut = typename Ops::Lut;
    static constexpr uint32_t kMaxBatch = (Ops::kW == 64u) ? 48u : 80u;

    uint8_t r_c[80];
    uint8_t r_off[80];
    uint8_t r_len[80];
    uint32_t n_r = 0u;
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (uint32_t m = 0u; m < n_mul; ++m) {
        const uint8_t c = mul_cs[m];
        if (n_r > 0u && r_c[n_r - 1u] == c) {
            ++r_len[n_r - 1u];
        } else {
            r_c[n_r] = c;
            r_off[n_r] = static_cast<uint8_t>(m);
            r_len[n_r] = 1u;
            ++n_r;
        }
    }

    alignas(64) Lut r_luts_buf[kMaxBatch];
    Lut* r_luts = r_luts_buf;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(r_luts) : : "memory");
#endif
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (uint32_t r = 0u; r < n_r; ++r) {
        asm("" : "+r"(r));
        r_luts[r] = lut_of<Ops>(r_c[r]);
    }

    const size_t off = dot_gf8_noalias_vec_core<Ops>(
        dst, mul_srcs, unit_srcs, n_unit, r_off, r_len, r_luts, n_r, coded_bytes, accumulate);
    if (off < coded_bytes) {
        const size_t rem = coded_bytes - off;
        bool acc_rem = accumulate;
        for (uint32_t u = 0u; u < n_unit; ++u) {
            if (acc_rem) vec_xor_range<Ops>(dst + off, unit_srcs[u] + off, rem);
            else { vec_copy_range<Ops>(dst + off, unit_srcs[u] + off, rem); acc_rem = true; }
        }
        for (uint32_t m = 0u; m < n_mul; ++m) {
            vec_mul_gf8_range<Ops>(dst + off, mul_srcs[m] + off, mul_cs[m], rem, acc_rem);
            acc_rem = true;
        }
        if (!acc_rem) {
            vec_zero_range<Ops>(dst + off, rem);
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void impl_stream_dot_gf8_1dst(uint8_t* dst,
                                            const uint8_t* const* srcs,
                                            const uint8_t* coeffs,
                                            uint32_t cnt,
                                            size_t coded_bytes,
                                            bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    if (cnt == 1u) {
        vec_mul_gf8_range<Ops>(dst, srcs[0], coeffs[0], coded_bytes, accumulate);
        return;
    }
    bool has_alias = false;
    uint8_t dst_c = accumulate ? 1u : 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst) {
            has_alias = true;
            dst_c ^= coeffs[i];
        }
    }
    if (has_alias) {
        if (dst_c == 0u) {
            accumulate = false;
        } else {
            if (dst_c != 1u) {
                vec_mul_gf8_range<Ops>(dst, dst, dst_c, coded_bytes, false);
            }
            accumulate = true;
        }
    }
    static constexpr uint32_t kBatch = (Ops::kW == 64u) ? 48u : 80u;
    bool acc_cur = accumulate;
    bool any_written = false;
    for (uint32_t i0 = 0u; i0 < cnt; i0 += kBatch) {
        const uint32_t end = (cnt - i0 > kBatch) ? (i0 + kBatch) : cnt;
        const uint8_t* mul_srcs[kBatch];
        uint8_t mul_cs[kBatch];
        const uint8_t* unit_srcs[kBatch];
        uint32_t n_mul = 0u, n_unit = 0u;
        for (uint32_t i = i0; i < end; ++i) {
            const uint8_t c = coeffs[i];
            if (c == 0u || srcs[i] == dst) continue;
            if (c == 1u) unit_srcs[n_unit++] = srcs[i];
            else { mul_srcs[n_mul] = srcs[i]; mul_cs[n_mul] = c; ++n_mul; }
        }
        if (n_mul + n_unit == 0u) continue;
        if (n_mul == 0u) {
            impl_stream_xor_1dst<Ops>(dst, unit_srcs, n_unit, coded_bytes, acc_cur);
        } else {
            impl_dot_gf8_batch_noalias<Ops>(dst, mul_srcs, mul_cs, n_mul, unit_srcs, n_unit, coded_bytes, acc_cur);
        }
        acc_cur = true;
        any_written = true;
    }
    if (!any_written && !accumulate) {
        vec_zero_range<Ops>(dst, coded_bytes);
    }
}

template <typename Ops>
static SERVAL_NOINLINE void impl_mul_add_gf8_pair(uint8_t* d0, uint8_t* d1,
                                                  const uint8_t* src,
                                                  uint8_t c0, uint8_t c1,
                                                  size_t n, bool accumulate) noexcept {
    const auto l0 = lut_streamed_of<Ops>(c0);
    const auto l1 = lut_streamed_of<Ops>(c1);
    constexpr size_t W = Ops::kW;
    size_t off = 0u;
    if (accumulate) {
        for (; off + W <= n; off += W) {
            const auto sp = Ops::split(Ops::loadu(src + off));
            Ops::storeu(d0 + off, Ops::madd_split(Ops::loadu(d0 + off), sp, l0));
            Ops::storeu(d1 + off, Ops::madd_split(Ops::loadu(d1 + off), sp, l1));
        }
    } else {
        for (; off + W <= n; off += W) {
            const auto sp = Ops::split(Ops::loadu(src + off));
            Ops::storeu(d0 + off, Ops::mul_split(sp, l0));
            Ops::storeu(d1 + off, Ops::mul_split(sp, l1));
        }
    }
    if (off < n) {
        vec_mul_gf8_range<Ops>(d0 + off, src + off, c0, n - off, accumulate);
        vec_mul_gf8_range<Ops>(d1 + off, src + off, c1, n - off, accumulate);
    }
}

template <typename Ops>
static inline void impl_stream_mul_add_gf8_1src(uint8_t* const* dsts,
                                                uint32_t cnt,
                                                const uint8_t* src,
                                                const uint8_t* coeffs,
                                                size_t coded_bytes,
                                                bool accumulate) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    uint8_t* pair_d[2];
    uint8_t pair_c[2];
    uint32_t p_cnt = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t c = coeffs[i];
        if (c <= 1u) {
            vec_mul_gf8_range<Ops>(dsts[i], src, c, coded_bytes, accumulate);
            continue;
        }
        pair_d[p_cnt] = dsts[i];
        pair_c[p_cnt] = c;
        if (++p_cnt == 2u) {
            impl_mul_add_gf8_pair<Ops>(pair_d[0], pair_d[1], src, pair_c[0], pair_c[1], coded_bytes, accumulate);
            p_cnt = 0u;
        }
    }
    if (p_cnt == 1u) {
        vec_mul_gf8_range<Ops>(pair_d[0], src, pair_c[0], coded_bytes, accumulate);
    }
}

template <typename Ops>
static SERVAL_NOINLINE void impl_mul_add_gf16_pair_large(uint8_t* da, uint8_t* db,
                                                         const uint8_t* src,
                                                         uint16_t ca, uint16_t cb,
                                                         size_t half, bool accumulate) noexcept {
    using V = typename Ops::Vec;
    const uint8_t a0 = static_cast<uint8_t>(ca & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(ca >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(cb & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(cb >> 8u);
    const auto la0 = lut_streamed_of<Ops>(a0);
    const auto la1 = lut_streamed_of<Ops>(kNibble.a20[a1]);
    const auto la2 = lut_streamed_of<Ops>(static_cast<uint8_t>(a0 ^ a1));
    const auto lb0 = lut_streamed_of<Ops>(b0);
    const auto lb1 = lut_streamed_of<Ops>(kNibble.a20[b1]);
    const auto lb2 = lut_streamed_of<Ops>(static_cast<uint8_t>(b0 ^ b1));

    const uint8_t* const s0 = src;
    const uint8_t* const s1 = src + half;
    uint8_t* const da1 = da + half;
    uint8_t* const db1 = db + half;
    constexpr size_t W = Ops::kW;
    size_t off = 0u;
    for (; off + W <= half; off += W) {
        const auto sp0 = Ops::split(Ops::loadu(s0 + off));
        const auto sp1 = Ops::split(Ops::loadu(s1 + off));
        const auto sps = Ops::split_xor(sp0, sp1);
        {
            const V m = Ops::mul_split(sp0, la0);
            V r0 = Ops::madd_split(m, sp1, la1);
            V r1 = Ops::madd_split(m, sps, la2);
            if (accumulate) {
                r0 = Ops::vxor(r0, Ops::loadu(da + off));
                r1 = Ops::vxor(r1, Ops::loadu(da1 + off));
            }
            Ops::storeu(da + off, r0);
            Ops::storeu(da1 + off, r1);
        }
        {
            const V m = Ops::mul_split(sp0, lb0);
            V r0 = Ops::madd_split(m, sp1, lb1);
            V r1 = Ops::madd_split(m, sps, lb2);
            if (accumulate) {
                r0 = Ops::vxor(r0, Ops::loadu(db + off));
                r1 = Ops::vxor(r1, Ops::loadu(db1 + off));
            }
            Ops::storeu(db + off, r0);
            Ops::storeu(db1 + off, r1);
        }
    }
    if (off < half) {
        const size_t rem = half - off;
        vec_mul_gf16_c16_range<Ops>(da + off, da1 + off, s0 + off, s1 + off, ca, rem, accumulate);
        vec_mul_gf16_c16_range<Ops>(db + off, db1 + off, s0 + off, s1 + off, cb, rem, accumulate);
    }
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE size_t mul_add_gf16_4dst_small_core(uint8_t* const* SERVAL_RESTRICT dp,
                                                           const uint8_t* SERVAL_RESTRICT s0,
                                                           const uint8_t* SERVAL_RESTRICT s1,
                                                           const typename Ops::Lut (* SERVAL_RESTRICT klp)[3],
                                                           uint32_t nd_in,
                                                           size_t half_in,
                                                           bool acc) noexcept {
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
    size_t off = 0u;
    for (; off + W <= half_in; off += W) {
        const auto sp0 = Ops::split(Ops::loadu(s0 + off));
        const auto sp1 = Ops::split(Ops::loadu(s1 + off));
        const auto sps = Ops::split_xor(sp0, sp1);
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (uint32_t d = 0u; d < nd_in; ++d) {
            uint8_t* const da0 = dp[d];
            const V m = Ops::mul_split(sp0, klp[d][0]);
            V r0 = Ops::madd_split(m, sp1, klp[d][1]);
            V r1 = Ops::madd_split(m, sps, klp[d][2]);
            if (acc) {
                r0 = Ops::vxor(r0, Ops::loadu(da0 + off));
                r1 = Ops::vxor(r1, Ops::loadu(da0 + half_in + off));
            }
            Ops::storeu(da0 + off, r0);
            Ops::storeu(da0 + half_in + off, r1);
        }
    }
    return off;
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void impl_stream_mul_add_gf16_1src(uint8_t* const* dsts,
                                                          uint32_t cnt,
                                                          const uint8_t* src,
                                                          const uint16_t* coeffs,
                                                          size_t coded_bytes,
                                                          bool accumulate) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    if (cnt == 1u) {
        impl_stream_scale_gf16_1src<Ops>(dsts[0], src, coeffs[0], coded_bytes, accumulate);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    uint8_t* gf8_d[2];
    uint8_t  gf8_c[2];
    uint32_t n_gf8 = 0u;

    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint16_t c = coeffs[i];
        if ((c >> 8u) == 0u) {
            const uint8_t c8 = static_cast<uint8_t>(c);
            if (c8 <= 1u) {
                vec_mul_gf8_range<Ops>(dsts[i], src, c8, coded_bytes, accumulate);
            } else {
                gf8_d[n_gf8] = dsts[i];
                gf8_c[n_gf8] = c8;
                if (++n_gf8 == 2u) {
                    impl_mul_add_gf8_pair<Ops>(gf8_d[0], gf8_d[1], src, gf8_c[0], gf8_c[1], coded_bytes, accumulate);
                    n_gf8 = 0u;
                }
            }
        }
    }
    if (n_gf8 == 1u) vec_mul_gf8_range<Ops>(gf8_d[0], src, gf8_c[0], coded_bytes, accumulate);

    uint8_t* gf16_d[4];
    uint16_t gf16_c[4];
    uint32_t n_gf16 = 0u;
    auto flush_gf16 = [&](uint32_t nd) noexcept {
        if (nd == 1u) {
            vec_mul_gf16_c16_range<Ops>(gf16_d[0], gf16_d[0] + half, src, src + half, gf16_c[0], half, accumulate);
            return;
        }
        if constexpr (Ops::kLargeRegFile) {
            if (nd == 2u) {
                impl_mul_add_gf16_pair_large<Ops>(gf16_d[0], gf16_d[1], src, gf16_c[0], gf16_c[1], half, accumulate);
                return;
            }
        }
        using Lut = typename Ops::Lut;
        alignas(64) Lut kl_buf[4][3];
        Lut (*kl)[3] = kl_buf;
        asm volatile("" : "+r"(kl) : : "memory");
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t d = 0u; d < nd; ++d) {
            asm("" : "+r"(d));
            const uint8_t b0 = static_cast<uint8_t>(gf16_c[d] & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(gf16_c[d] >> 8u);
            kl[d][0] = lut_of<Ops>(b0);
            kl[d][1] = lut_of<Ops>(kNibble.a20[b1]);
            kl[d][2] = lut_of<Ops>(static_cast<uint8_t>(b0 ^ b1));
        }
        const size_t done = mul_add_gf16_4dst_small_core<Ops>(gf16_d, src, src + half, kl, nd, half, accumulate);
        if (done < half) {
            const size_t rem = half - done;
            for (uint32_t d = 0u; d < nd; ++d) {
                vec_mul_gf16_c16_range<Ops>(gf16_d[d] + done, gf16_d[d] + half + done,
                                            src + done, src + half + done, gf16_c[d], rem, accumulate);
            }
        }
    };
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint16_t c = coeffs[i];
        if ((c >> 8u) != 0u) {
            gf16_d[n_gf16] = dsts[i];
            gf16_c[n_gf16] = c;
            if (++n_gf16 == 4u) {
                flush_gf16(4u);
                n_gf16 = 0u;
            }
        }
    }
    if (n_gf16 > 0u) flush_gf16(n_gf16);
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void vec_xor_1src_up_to_3dst(const uint8_t* sp, uint8_t* b0, uint8_t* b1, uint8_t* b2, size_t coded_bytes) noexcept;

template <typename Ops>
static SERVAL_NOINLINE void impl_stream_v3_patch_cache_batch(uint8_t* crt_base, uint8_t* mom_base,
                                                             const uint8_t* const* srcs,
                                                             const uint16_t* slot0s, const uint16_t* slot1s,
                                                             const uint16_t* slot2s, const uint16_t* ypows4_flat,
                                                             uint32_t cnt, size_t coded_bytes) noexcept;


struct V3SmallEvalArgs {
    uint8_t* dst;
    const uint8_t* wire_or_null;
    const uint8_t* mom_base;
    const NibblePair* const* emp;
    const uint8_t* km;
    const uint16_t* wm16;
    const uint8_t* const* u_act;
    uint32_t n_unit;
    const uint8_t* const* p_act;
    const NibblePair* const* cmp;
    const uint8_t* c_act;
    uint32_t n_mul;
    size_t S;
};

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void v3_eval_small_crt_nibble_core(
    const V3SmallEvalArgs* SERVAL_RESTRICT a) noexcept {
    if constexpr (Ops::kLargeRegFile && Ops::kHasMaskedTail) {
        (void)a;
        return;
    } else {
        using V = typename Ops::Vec;
        using Lut = typename Ops::Lut;
        constexpr size_t W = Ops::kW;
        const size_t S = a->S;
        const size_t half = S >> 1u;
        uint8_t* const dst = a->dst;
        const uint8_t* const wire_or_null = a->wire_or_null;
        const uint8_t* const mom_base = a->mom_base;
        const uint8_t* const mp_arr[4] = {mom_base, mom_base + S, mom_base + 2u * S, mom_base + 3u * S};
        const uint32_t n_unit = a->n_unit;
        const uint32_t n_mul = a->n_mul;

        alignas(32) Lut elut_buf[36];
        Lut* elut = elut_buf;
        asm volatile("" : "+r"(elut) : : "memory");
        for (uint32_t c = 0u; c < 12u; ++c) {
            elut[c] = Ops::load_lut(a->emp[c]->lo, a->emp[c]->hi);
        }
        const uint32_t pre_mul = (n_mul <= 24u) ? n_mul : 24u;
        for (uint32_t i = 0u; i < pre_mul; ++i) {
            elut[12u + i] = Ops::load_lut(a->cmp[i]->lo, a->cmp[i]->hi);
        }

        size_t off = 0u;
        for (; off + 2u * W <= half; off += 2u * W) {
            V lo0 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + off) : Ops::zero();
            V lo1 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + off + W) : Ops::zero();
            V hi0 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + half + off) : Ops::zero();
            V hi1 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + half + off + W) : Ops::zero();
            const Lut* el = elut;
            asm volatile("" : "+r"(el));
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t* const mp = mp_arr[j];
                {
                    const auto sp0 = Ops::split(Ops::loadu(mp + off));
                    Ops::madd_split_both(lo0, hi0, sp0, el[3u * j + 0u]);
                    const auto sp1 = Ops::split(Ops::loadu(mp + half + off));
                    lo0 = Ops::madd_split(lo0, sp1, el[3u * j + 1u]);
                    hi0 = Ops::madd_split(hi0, Ops::split_xor(sp0, sp1), el[3u * j + 2u]);
                }
                nibble_vec_fence2(lo0, hi0);
                {
                    const auto sp0 = Ops::split(Ops::loadu(mp + off + W));
                    Ops::madd_split_both(lo1, hi1, sp0, el[3u * j + 0u]);
                    const auto sp1 = Ops::split(Ops::loadu(mp + half + off + W));
                    lo1 = Ops::madd_split(lo1, sp1, el[3u * j + 1u]);
                    hi1 = Ops::madd_split(hi1, Ops::split_xor(sp0, sp1), el[3u * j + 2u]);
                }
                nibble_vec_fence2(lo1, hi1);
            }
            for (uint32_t u = 0u; u < n_unit; ++u) {
                const uint8_t* const p0 = a->u_act[u];
                lo0 = Ops::vxor(lo0, Ops::loadu(p0 + off));
                lo1 = Ops::vxor(lo1, Ops::loadu(p0 + off + W));
                hi0 = Ops::vxor(hi0, Ops::loadu(p0 + half + off));
                hi1 = Ops::vxor(hi1, Ops::loadu(p0 + half + off + W));
            }
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t i = 0u; i < pre_mul; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                if (i + 3u < pre_mul) {
                    __builtin_prefetch(a->p_act[i + 3u] + off, 0, 3);
                    __builtin_prefetch(a->p_act[i + 3u] + half + off, 0, 3);
                }
#endif
                const uint8_t* const p0 = a->p_act[i];
                const Lut lut = el[12u + i];
                lo0 = Ops::madd_split(lo0, Ops::split(Ops::loadu(p0 + off)), lut);
                lo1 = Ops::madd_split(lo1, Ops::split(Ops::loadu(p0 + off + W)), lut);
                hi0 = Ops::madd_split(hi0, Ops::split(Ops::loadu(p0 + half + off)), lut);
                hi1 = Ops::madd_split(hi1, Ops::split(Ops::loadu(p0 + half + off + W)), lut);
            }
            for (uint32_t i = pre_mul; i < n_mul; ++i) {
                const uint8_t* const p0 = a->p_act[i];
                const Lut lut = Ops::load_lut(a->cmp[i]->lo, a->cmp[i]->hi);
                lo0 = Ops::madd_split(lo0, Ops::split(Ops::loadu(p0 + off)), lut);
                lo1 = Ops::madd_split(lo1, Ops::split(Ops::loadu(p0 + off + W)), lut);
                hi0 = Ops::madd_split(hi0, Ops::split(Ops::loadu(p0 + half + off)), lut);
                hi1 = Ops::madd_split(hi1, Ops::split(Ops::loadu(p0 + half + off + W)), lut);
            }
            Ops::storeu(dst + off, lo0);        Ops::storeu(dst + off + W, lo1);
            Ops::storeu(dst + half + off, hi0); Ops::storeu(dst + half + off + W, hi1);
        }
        for (; off + W <= half; off += W) {
            V lo0 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + off) : Ops::zero();
            V hi0 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + half + off) : Ops::zero();
            const Lut* el = elut;
            asm volatile("" : "+r"(el));
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t* const mp = mp_arr[j];
                const auto sp0 = Ops::split(Ops::loadu(mp + off));
                Ops::madd_split_both(lo0, hi0, sp0, el[3u * j + 0u]);
                const auto sp1 = Ops::split(Ops::loadu(mp + half + off));
                lo0 = Ops::madd_split(lo0, sp1, el[3u * j + 1u]);
                hi0 = Ops::madd_split(hi0, Ops::split_xor(sp0, sp1), el[3u * j + 2u]);
                nibble_vec_fence2(lo0, hi0);
            }
            for (uint32_t u = 0u; u < n_unit; ++u) {
                const uint8_t* const p0 = a->u_act[u];
                lo0 = Ops::vxor(lo0, Ops::loadu(p0 + off));
                hi0 = Ops::vxor(hi0, Ops::loadu(p0 + half + off));
            }
            for (uint32_t i = 0u; i < pre_mul; ++i) {
                const uint8_t* const p0 = a->p_act[i];
                const Lut lut = el[12u + i];
                lo0 = Ops::madd_split(lo0, Ops::split(Ops::loadu(p0 + off)), lut);
                hi0 = Ops::madd_split(hi0, Ops::split(Ops::loadu(p0 + half + off)), lut);
            }
            for (uint32_t i = pre_mul; i < n_mul; ++i) {
                const uint8_t* const p0 = a->p_act[i];
                const Lut lut = Ops::load_lut(a->cmp[i]->lo, a->cmp[i]->hi);
                lo0 = Ops::madd_split(lo0, Ops::split(Ops::loadu(p0 + off)), lut);
                hi0 = Ops::madd_split(hi0, Ops::split(Ops::loadu(p0 + half + off)), lut);
            }
            Ops::storeu(dst + off, lo0);
            Ops::storeu(dst + half + off, hi0);
        }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (; off < half; ++off) {
            asm volatile("" : "+r"(off));
            uint8_t alo = (wire_or_null != nullptr) ? wire_or_null[off] : 0u;
            uint8_t ahi = (wire_or_null != nullptr) ? wire_or_null[half + off] : 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (a->wm16[j] == 0u) continue;
                const uint8_t* const mp = mom_base + static_cast<size_t>(j) * S;
                const uint8_t x0 = mp[off], x1 = mp[half + off];
                const uint8_t m = gf8_mul_rt(x0, a->km[3u * j + 0u]);
                alo ^= static_cast<uint8_t>(m ^ gf8_mul_rt(x1, a->km[3u * j + 1u]));
                ahi ^= static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(x0 ^ x1), a->km[3u * j + 2u]));
            }
            for (uint32_t u = 0u; u < n_unit; ++u) {
                asm("" : "+r"(u));
                alo ^= a->u_act[u][off];
                ahi ^= a->u_act[u][half + off];
            }
            for (uint32_t i = 0u; i < n_mul; ++i) {
                asm("" : "+r"(i));
                alo ^= gf8_mul_rt(a->p_act[i][off], a->c_act[i]);
                ahi ^= gf8_mul_rt(a->p_act[i][half + off], a->c_act[i]);
            }
            dst[off] = alo;
            dst[half + off] = ahi;
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE void v3_eval_gf8_fast_nibble_core(uint8_t* SERVAL_RESTRICT dst,
                                                         const uint8_t* wire_or_null,
                                                         const uint8_t* const* SERVAL_RESTRICT ptrs,
                                                         const uint8_t* SERVAL_RESTRICT cs,
                                                         uint32_t n_mul,
                                                         size_t S) noexcept {
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
    if (SERVAL_UNLIKELY(n_mul == 0u)) {
        if (wire_or_null != nullptr) vec_copy_range<Ops>(dst, wire_or_null, S);
        else vec_zero_range<Ops>(dst, S);
        return;
    }
    size_t off = 0u;
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
    _Pragma("GCC unroll 1")
#endif
    for (; off + 4u * W <= S; off += 4u * W) {
        V a0 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + off)          : Ops::zero();
        V a1 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + off + W)      : Ops::zero();
        V a2 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + off + 2u * W) : Ops::zero();
        V a3 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + off + 3u * W) : Ops::zero();
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (uint32_t i = 0u; i < n_mul; ++i) {
            const uint8_t c = cs[i];
            const uint8_t* const p = ptrs[i] + off;
            if (c == 1u) {
                a0 = Ops::vxor(a0, Ops::loadu(p));
                a1 = Ops::vxor(a1, Ops::loadu(p + W));
                a2 = Ops::vxor(a2, Ops::loadu(p + 2u * W));
                a3 = Ops::vxor(a3, Ops::loadu(p + 3u * W));
            } else {
                const auto& e = kNibble.entry[c];
                const auto lut = Ops::load_lut(e.lo, e.hi);
                a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(p)), lut);
                a1 = Ops::madd_split(a1, Ops::split(Ops::loadu(p + W)), lut);
                nibble_vec_fence2(a0, a1);
                a2 = Ops::madd_split(a2, Ops::split(Ops::loadu(p + 2u * W)), lut);
                a3 = Ops::madd_split(a3, Ops::split(Ops::loadu(p + 3u * W)), lut);
                nibble_vec_fence2(a2, a3);
            }
        }
        Ops::storeu(dst + off,          a0);
        nibble_vec_fence2(a1, a2);
        Ops::storeu(dst + off + W,      a1);
        Ops::storeu(dst + off + 2u * W, a2);
        Ops::storeu(dst + off + 3u * W, a3);
    }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#endif
    for (; off + W <= S; off += W) {
        V a0 = (wire_or_null != nullptr) ? Ops::loadu(wire_or_null + off) : Ops::zero();
        for (uint32_t i = 0u; i < n_mul; ++i) {
            const uint8_t c = cs[i];
            const uint8_t* const p = ptrs[i] + off;
            if (c == 1u) {
                a0 = Ops::vxor(a0, Ops::loadu(p));
            } else {
                const auto& e = kNibble.entry[c];
                a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(p)), Ops::load_lut(e.lo, e.hi));
            }
        }
        Ops::storeu(dst + off, a0);
    }
    if (off < S) {
        const size_t rem = S - off;
        bool acc = false;
        if (wire_or_null != nullptr) {
            vec_copy_range<Ops>(dst + off, wire_or_null + off, rem);
            acc = true;
        }
        for (uint32_t i = 0u; i < n_mul; ++i) {
            vec_mul_gf8_range<Ops>(dst + off, ptrs[i] + off, cs[i], rem, acc);
            acc = true;
        }
        if (!acc) vec_zero_range<Ops>(dst + off, rem);
    }
}

template <typename Ops>
static inline void impl_stream_v3_eval_cache_core(uint8_t* dst,
                                                           const uint8_t* wire_or_null,
                                                           uint8_t* crt_base,
                                                           const uint8_t* const* crt_ptrs_or_null,
                                                           const uint8_t* crt_coeffs,
                                                           uint32_t crt_cnt,
                                                           const uint8_t* mom_base,
                                                           const uint16_t* wm16,
                                                           size_t S) noexcept {
    constexpr size_t W = Ops::kW;
    const size_t half = S >> 1u;

    if (((wm16[0] | wm16[1] | wm16[2] | wm16[3]) >> 8u) == 0u) {
        const uint8_t* all_ptrs[104];
        uint8_t all_c[104];
        uint32_t n_all = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint8_t c8 = static_cast<uint8_t>(wm16[j] & 0xFFu);
            if (c8 != 0u) { all_ptrs[n_all] = mom_base + static_cast<size_t>(j) * S; all_c[n_all] = c8; ++n_all; }
        }
        for (uint32_t i = 0u; i < crt_cnt; ++i) {
            const uint8_t* const* cpo = crt_ptrs_or_null;
            asm("" : "+r"(i), "+r"(cpo));
            const uint8_t c8 = crt_coeffs[i];
            if (c8 != 0u && n_all < 104u) {
                all_ptrs[n_all] = (cpo != nullptr) ? cpo[i] : (crt_base + static_cast<size_t>(i) * S);
                all_c[n_all] = c8;
                ++n_all;
            }
        }
        v3_eval_gf8_fast_nibble_core<Ops>(dst, wire_or_null, all_ptrs, all_c, n_all, S);
        return;
    }

    if (SERVAL_UNLIKELY((S & 1u) != 0u || half < W || crt_cnt > 96u)) {
        const uint8_t* ptr_buf[96];
        const uint8_t* const* c_ptrs = crt_ptrs_or_null;
        if (c_ptrs == nullptr && crt_cnt > 0u && crt_cnt <= 96u) {
            for (uint32_t i = 0u; i < crt_cnt; ++i) { asm("" : "+r"(i)); ptr_buf[i] = crt_base + static_cast<size_t>(i) * S; }
            c_ptrs = ptr_buf;
        }
        const uint8_t* m_srcs[5];
        uint16_t m_c16[5];
        uint32_t nm = 0u;
        if (wire_or_null != nullptr) { m_srcs[nm] = wire_or_null; m_c16[nm] = 1u; ++nm; }
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (wm16[j] != 0u) { m_srcs[nm] = mom_base + static_cast<size_t>(j) * S; m_c16[nm] = wm16[j]; ++nm; }
        }
        impl_stream_dot_gf16_1dst<Ops>(dst, m_srcs, m_c16, nm, S, false);
        if (crt_cnt > 0u && c_ptrs != nullptr) impl_stream_dot_gf8_1dst<Ops>(dst, c_ptrs, crt_coeffs, crt_cnt, S, true);
        return;
    }

    const NibblePair* emp[12];
    uint8_t km[12];
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (uint32_t j = 0u; j < 4u; ++j) {
        asm("" : "+r"(j));
        const uint8_t b0 = static_cast<uint8_t>(wm16[j] & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(wm16[j] >> 8u);
        km[3u * j + 0u] = b0;
        km[3u * j + 1u] = kNibble.a20[b1];
        km[3u * j + 2u] = static_cast<uint8_t>(b0 ^ b1);
        emp[3u * j + 0u] = &kNibble.entry[km[3u * j + 0u]];
        emp[3u * j + 1u] = &kNibble.entry[km[3u * j + 1u]];
        emp[3u * j + 2u] = &kNibble.entry[km[3u * j + 2u]];
    }
    const uint8_t* u_act[96];
    const uint8_t* p_act[96];
    const NibblePair* cmp[96];
    uint8_t c_act[96];
    uint32_t n_unit = 0u, n_mul = 0u;
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (uint32_t i = 0u; i < crt_cnt; ++i) {
        const uint8_t* const* cpo = crt_ptrs_or_null;
        asm("" : "+r"(i), "+r"(cpo));
        const uint8_t c = crt_coeffs[i];
        if (c == 0u) continue;
        const uint8_t* const cp = (cpo != nullptr) ? cpo[i] : (crt_base + static_cast<size_t>(i) * S);
        if (c == 1u) {
            u_act[n_unit++] = cp;
        } else {
            p_act[n_mul] = cp;
            cmp[n_mul] = &kNibble.entry[c];
            c_act[n_mul] = c;
            ++n_mul;
        }
    }
    const V3SmallEvalArgs args{dst, wire_or_null, mom_base, emp, km, wm16,
                               u_act, n_unit, p_act, cmp, c_act, n_mul, S};
    v3_eval_small_crt_nibble_core<Ops>(&args);
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void v3_pair_crt_range_core(const uint8_t* const* patch_srcs,
                                                           uint8_t* const* b0p,
                                                           uint8_t* const* b1p,
                                                           uint8_t* const* b2p,
                                                           uint32_t sh02_nn_mask,
                                                           uint32_t sh1_nn_mask,
                                                           uint32_t k_begin,
                                                           uint32_t k_end,
                                                           size_t S) noexcept {
    if constexpr (Ops::kLargeRegFile && Ops::kHasMaskedTail) {
        (void)sh02_nn_mask;
        (void)sh1_nn_mask;
        for (uint32_t k = k_begin; k < k_end; ++k) {
            vec_xor_1src_up_to_3dst<Ops>(patch_srcs[k], b0p[k], b1p[k], b2p[k], S);
        }
        return;
    } else {
        using V = typename Ops::Vec;
        constexpr size_t W = Ops::kW;
        uint32_t k = k_begin;
        auto pf_w_nib = [&](const uint8_t* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
            if (p == nullptr) return;
            for (size_t o = 0u; o < S; o += 256u) __builtin_prefetch(p + o, 1, 3);
#else
            (void)p;
#endif
        };
        for (; k + 2u <= k_end; k += 2u) {
            if (k + 2u < k_end) {
                pf_w_nib(b0p[k + 2u]); pf_w_nib(b1p[k + 2u]); pf_w_nib(b2p[k + 2u]);
                if (k + 3u < k_end) {
                    if (b0p[k + 3u] != b0p[k + 2u]) pf_w_nib(b0p[k + 3u]);
                    if (b1p[k + 3u] != b1p[k + 2u]) pf_w_nib(b1p[k + 3u]);
                    if (b2p[k + 3u] != b2p[k + 2u]) pf_w_nib(b2p[k + 3u]);
                }
            }
            const uint8_t* const sp0 = patch_srcs[k];
            const uint8_t* const sp1 = patch_srcs[k + 1u];
            uint8_t* const d0 = b0p[k]; uint8_t* const e0 = b0p[k + 1u];
            uint8_t* const d1 = b1p[k]; uint8_t* const e1 = b1p[k + 1u];
            uint8_t* const d2 = b2p[k]; uint8_t* const e2 = b2p[k + 1u];
            const uint32_t bit = (UINT32_C(1) << (k >> 1u));
            size_t off = 0u;
            if ((sh02_nn_mask & bit) != 0u) {
                for (; off + 2u * W <= S; off += 2u * W) {
                    const V v0 = Ops::loadu(sp0 + off),     u0 = Ops::loadu(sp1 + off);
                    const V v1 = Ops::loadu(sp0 + off + W), u1 = Ops::loadu(sp1 + off + W);
                    Ops::storeu(d0 + off,     Ops::vxor3(Ops::loadu(d0 + off),     v0, u0));
                    Ops::storeu(d0 + off + W, Ops::vxor3(Ops::loadu(d0 + off + W), v1, u1));
                    Ops::storeu(d2 + off,     Ops::vxor3(Ops::loadu(d2 + off),     v0, u0));
                    Ops::storeu(d2 + off + W, Ops::vxor3(Ops::loadu(d2 + off + W), v1, u1));
                    Ops::storeu(d1 + off,     Ops::vxor(Ops::loadu(d1 + off),     v0));
                    Ops::storeu(d1 + off + W, Ops::vxor(Ops::loadu(d1 + off + W), v1));
                    Ops::storeu(e1 + off,     Ops::vxor(Ops::loadu(e1 + off),     u0));
                    Ops::storeu(e1 + off + W, Ops::vxor(Ops::loadu(e1 + off + W), u1));
                }
                for (; off + W <= S; off += W) {
                    const V v = Ops::loadu(sp0 + off), u = Ops::loadu(sp1 + off);
                    Ops::storeu(d0 + off, Ops::vxor3(Ops::loadu(d0 + off), v, u));
                    Ops::storeu(d2 + off, Ops::vxor3(Ops::loadu(d2 + off), v, u));
                    Ops::storeu(d1 + off, Ops::vxor(Ops::loadu(d1 + off), v));
                    Ops::storeu(e1 + off, Ops::vxor(Ops::loadu(e1 + off), u));
                }
            } else if ((sh1_nn_mask & bit) != 0u) {
                for (; off + 2u * W <= S; off += 2u * W) {
                    const V v0 = Ops::loadu(sp0 + off),     u0 = Ops::loadu(sp1 + off);
                    const V v1 = Ops::loadu(sp0 + off + W), u1 = Ops::loadu(sp1 + off + W);
                    Ops::storeu(d1 + off,     Ops::vxor3(Ops::loadu(d1 + off),     v0, u0));
                    Ops::storeu(d1 + off + W, Ops::vxor3(Ops::loadu(d1 + off + W), v1, u1));
                    Ops::storeu(d0 + off,     Ops::vxor(Ops::loadu(d0 + off),     v0));
                    Ops::storeu(d0 + off + W, Ops::vxor(Ops::loadu(d0 + off + W), v1));
                    Ops::storeu(e0 + off,     Ops::vxor(Ops::loadu(e0 + off),     u0));
                    Ops::storeu(e0 + off + W, Ops::vxor(Ops::loadu(e0 + off + W), u1));
                    Ops::storeu(d2 + off,     Ops::vxor(Ops::loadu(d2 + off),     v0));
                    Ops::storeu(d2 + off + W, Ops::vxor(Ops::loadu(d2 + off + W), v1));
                    Ops::storeu(e2 + off,     Ops::vxor(Ops::loadu(e2 + off),     u0));
                    Ops::storeu(e2 + off + W, Ops::vxor(Ops::loadu(e2 + off + W), u1));
                }
                for (; off + W <= S; off += W) {
                    const V v = Ops::loadu(sp0 + off), u = Ops::loadu(sp1 + off);
                    Ops::storeu(d1 + off, Ops::vxor3(Ops::loadu(d1 + off), v, u));
                    Ops::storeu(d0 + off, Ops::vxor(Ops::loadu(d0 + off), v));
                    Ops::storeu(e0 + off, Ops::vxor(Ops::loadu(e0 + off), u));
                    Ops::storeu(d2 + off, Ops::vxor(Ops::loadu(d2 + off), v));
                    Ops::storeu(e2 + off, Ops::vxor(Ops::loadu(e2 + off), u));
                }
            } else if (d0 && e0 && d1 && e1 && d2 && e2 && d0 != e0 && d1 != e1 && d2 != e2) {
                for (; off + W <= S; off += W) {
                    const V v = Ops::loadu(sp0 + off), u = Ops::loadu(sp1 + off);
                    Ops::storeu(d0 + off, Ops::vxor(Ops::loadu(d0 + off), v));
                    Ops::storeu(e0 + off, Ops::vxor(Ops::loadu(e0 + off), u));
                    Ops::storeu(d1 + off, Ops::vxor(Ops::loadu(d1 + off), v));
                    Ops::storeu(e1 + off, Ops::vxor(Ops::loadu(e1 + off), u));
                    Ops::storeu(d2 + off, Ops::vxor(Ops::loadu(d2 + off), v));
                    Ops::storeu(e2 + off, Ops::vxor(Ops::loadu(e2 + off), u));
                }
            } else {
                for (; off + W <= S; off += W) {
                    const V v = Ops::loadu(sp0 + off), u = Ops::loadu(sp1 + off);
                    if (d0 == e0) { if (d0) Ops::storeu(d0 + off, Ops::vxor3(Ops::loadu(d0 + off), v, u)); }
                    else { if (d0) Ops::storeu(d0 + off, Ops::vxor(Ops::loadu(d0 + off), v)); if (e0) Ops::storeu(e0 + off, Ops::vxor(Ops::loadu(e0 + off), u)); }
                    if (d1 == e1) { if (d1) Ops::storeu(d1 + off, Ops::vxor3(Ops::loadu(d1 + off), v, u)); }
                    else { if (d1) Ops::storeu(d1 + off, Ops::vxor(Ops::loadu(d1 + off), v)); if (e1) Ops::storeu(e1 + off, Ops::vxor(Ops::loadu(e1 + off), u)); }
                    if (d2 == e2) { if (d2) Ops::storeu(d2 + off, Ops::vxor3(Ops::loadu(d2 + off), v, u)); }
                    else { if (d2) Ops::storeu(d2 + off, Ops::vxor(Ops::loadu(d2 + off), v)); if (e2) Ops::storeu(e2 + off, Ops::vxor(Ops::loadu(e2 + off), u)); }
                }
            }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
            _Pragma("clang loop vectorize(disable)")
#endif
            for (; off < S; ++off) {
                asm volatile("" : "+r"(off));
                const uint8_t sv = sp0[off], su = sp1[off];
                if (d0) d0[off] ^= sv;
                if (e0) e0[off] ^= su;
                if (d1) d1[off] ^= sv;
                if (e1) e1[off] ^= su;
                if (d2) d2[off] ^= sv;
                if (e2) e2[off] ^= su;
            }
        }
        if (k < k_end) {
            vec_xor_1src_up_to_3dst<Ops>(patch_srcs[k], b0p[k], b1p[k], b2p[k], S);
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE void v3_patch_gf8_large_core(uint8_t* SERVAL_RESTRICT mom_base,
                                                    const uint8_t* const* SERVAL_RESTRICT patch_srcs,
                                                    uint8_t* const* SERVAL_RESTRICT b0p,
                                                    uint8_t* const* SERVAL_RESTRICT b1p,
                                                    uint8_t* const* SERVAL_RESTRICT b2p,
                                                    const uint16_t* SERVAL_RESTRICT patch_yp4,
                                                    uint32_t sh02_nn_mask,
                                                    bool no_crt_patch,
                                                    uint32_t patch_cnt,
                                                    size_t S) noexcept {
    using V = typename Ops::Vec;
    using Lut = typename Ops::Lut; (void)sizeof(Lut);
    constexpr size_t W = Ops::kW;
    (void)sh02_nn_mask;
    uint8_t* const d0 = mom_base + 0u * S;
    uint8_t* const d1 = mom_base + 1u * S;
    uint8_t* const d2 = mom_base + 2u * S;
    uint8_t* const d3 = mom_base + 3u * S;
    size_t off = 0u;
#if !defined(__aarch64__)
    for (; off + 2u * W <= S; off += 2u * W) {
        V m00 = Ops::loadu(d0 + off), m01 = Ops::loadu(d0 + off + W);
        V m10 = Ops::loadu(d1 + off), m11 = Ops::loadu(d1 + off + W);
        V m20 = Ops::loadu(d2 + off), m21 = Ops::loadu(d2 + off + W);
        V m30 = Ops::loadu(d3 + off), m31 = Ops::loadu(d3 + off + W);
        const uint16_t* yp_base = patch_yp4;
        asm volatile("" : "+r"(yp_base));
        uint32_t k = 0u;
#if defined(__clang__)
        _Pragma("clang loop unroll(disable) vectorize(disable) interleave(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (; k + 2u <= patch_cnt; k += 2u) {
            const uint8_t* const sp0 = patch_srcs[k] + off;
            const uint8_t* const sp1 = patch_srcs[k + 1u] + off;
            const V v0 = Ops::loadu(sp0), v1 = Ops::loadu(sp0 + W);
            const V u0 = Ops::loadu(sp1), u1 = Ops::loadu(sp1 + W);
            if (!no_crt_patch) {
                if ((sh02_nn_mask & (UINT32_C(1) << (k >> 1u))) != 0u) {
                    Ops::storeu(b0p[k] + off,          Ops::vxor3(Ops::loadu(b0p[k] + off),          v0, u0));
                    Ops::storeu(b0p[k] + off + W,      Ops::vxor3(Ops::loadu(b0p[k] + off + W),      v1, u1));
                    Ops::storeu(b2p[k] + off,          Ops::vxor3(Ops::loadu(b2p[k] + off),          v0, u0));
                    Ops::storeu(b2p[k] + off + W,      Ops::vxor3(Ops::loadu(b2p[k] + off + W),      v1, u1));
                    Ops::storeu(b1p[k] + off,          Ops::vxor(Ops::loadu(b1p[k] + off),            v0));
                    Ops::storeu(b1p[k] + off + W,      Ops::vxor(Ops::loadu(b1p[k] + off + W),        v1));
                    Ops::storeu(b1p[k + 1u] + off,     Ops::vxor(Ops::loadu(b1p[k + 1u] + off),       u0));
                    Ops::storeu(b1p[k + 1u] + off + W, Ops::vxor(Ops::loadu(b1p[k + 1u] + off + W),   u1));
                } else {
                    auto upd2 = [&](uint8_t* p, uint8_t* q) noexcept {
                        if (p == q) {
                            if (p) {
                                Ops::storeu(p + off,     Ops::vxor3(Ops::loadu(p + off),     v0, u0));
                                Ops::storeu(p + off + W, Ops::vxor3(Ops::loadu(p + off + W), v1, u1));
                            }
                        } else {
                            if (p) { Ops::storeu(p + off, Ops::vxor(Ops::loadu(p + off), v0)); Ops::storeu(p + off + W, Ops::vxor(Ops::loadu(p + off + W), v1)); }
                            if (q) { Ops::storeu(q + off, Ops::vxor(Ops::loadu(q + off), u0)); Ops::storeu(q + off + W, Ops::vxor(Ops::loadu(q + off + W), u1)); }
                        }
                    };
                    upd2(b0p[k], b0p[k + 1u]);
                    upd2(b1p[k], b1p[k + 1u]);
                    upd2(b2p[k], b2p[k + 1u]);
                }
            }
            const uint16_t* yp = yp_base + 4u * k;
            {
                const auto sv0 = Ops::split(v0), sv1 = Ops::split(v1);
                { const Lut la = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[0])); m00 = Ops::madd_split(m00, sv0, la); m01 = Ops::madd_split(m01, sv1, la); }
                { const Lut la = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[1])); m10 = Ops::madd_split(m10, sv0, la); m11 = Ops::madd_split(m11, sv1, la); }
                { const Lut la = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[2])); m20 = Ops::madd_split(m20, sv0, la); m21 = Ops::madd_split(m21, sv1, la); }
                { const Lut la = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[3])); m30 = Ops::madd_split(m30, sv0, la); m31 = Ops::madd_split(m31, sv1, la); }
            }
            asm("" : "+r"(yp));
            {
                const auto su0 = Ops::split(u0), su1 = Ops::split(u1);
                { const Lut lb = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[4])); m00 = Ops::madd_split(m00, su0, lb); m01 = Ops::madd_split(m01, su1, lb); }
                { const Lut lb = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[5])); m10 = Ops::madd_split(m10, su0, lb); m11 = Ops::madd_split(m11, su1, lb); }
                { const Lut lb = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[6])); m20 = Ops::madd_split(m20, su0, lb); m21 = Ops::madd_split(m21, su1, lb); }
                { const Lut lb = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[7])); m30 = Ops::madd_split(m30, su0, lb); m31 = Ops::madd_split(m31, su1, lb); }
            }
        }
        if (k < patch_cnt) {
            const uint8_t* const sp0 = patch_srcs[k] + off;
            const V v0 = Ops::loadu(sp0), v1 = Ops::loadu(sp0 + W);
            if (!no_crt_patch) {
                if (b0p[k]) { Ops::storeu(b0p[k] + off, Ops::vxor(Ops::loadu(b0p[k] + off), v0)); Ops::storeu(b0p[k] + off + W, Ops::vxor(Ops::loadu(b0p[k] + off + W), v1)); }
                if (b1p[k]) { Ops::storeu(b1p[k] + off, Ops::vxor(Ops::loadu(b1p[k] + off), v0)); Ops::storeu(b1p[k] + off + W, Ops::vxor(Ops::loadu(b1p[k] + off + W), v1)); }
                if (b2p[k]) { Ops::storeu(b2p[k] + off, Ops::vxor(Ops::loadu(b2p[k] + off), v0)); Ops::storeu(b2p[k] + off + W, Ops::vxor(Ops::loadu(b2p[k] + off + W), v1)); }
            }
            const auto sv0 = Ops::split(v0), sv1 = Ops::split(v1);
            const uint16_t* const yp = yp_base + 4u * k;
            { const Lut la = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[0])); m00 = Ops::madd_split(m00, sv0, la); m01 = Ops::madd_split(m01, sv1, la); }
            { const Lut la = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[1])); m10 = Ops::madd_split(m10, sv0, la); m11 = Ops::madd_split(m11, sv1, la); }
            { const Lut la = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[2])); m20 = Ops::madd_split(m20, sv0, la); m21 = Ops::madd_split(m21, sv1, la); }
            { const Lut la = lut_streamed_of<Ops>(static_cast<uint8_t>(yp[3])); m30 = Ops::madd_split(m30, sv0, la); m31 = Ops::madd_split(m31, sv1, la); }
        }
        Ops::storeu(d0 + off, m00); Ops::storeu(d0 + off + W, m01);
        Ops::storeu(d1 + off, m10); Ops::storeu(d1 + off + W, m11);
        Ops::storeu(d2 + off, m20); Ops::storeu(d2 + off + W, m21);
        Ops::storeu(d3 + off, m30); Ops::storeu(d3 + off + W, m31);
    }
#endif
    for (; off + W <= S; off += W) {
        const uint16_t* yp_base = patch_yp4;
        asm volatile("" : "+r"(yp_base));
        V a0 = Ops::loadu(d0 + off), a1 = Ops::loadu(d1 + off), a2 = Ops::loadu(d2 + off), a3 = Ops::loadu(d3 + off);
#if defined(__clang__)
        _Pragma("clang loop unroll(disable) vectorize(disable) interleave(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (uint32_t k = 0u; k < patch_cnt; ++k) {
            const V v = Ops::loadu(patch_srcs[k] + off);
            if (!no_crt_patch) {
                if (b0p[k]) Ops::storeu(b0p[k] + off, Ops::vxor(Ops::loadu(b0p[k] + off), v));
                if (b1p[k]) Ops::storeu(b1p[k] + off, Ops::vxor(Ops::loadu(b1p[k] + off), v));
                if (b2p[k]) Ops::storeu(b2p[k] + off, Ops::vxor(Ops::loadu(b2p[k] + off), v));
            }
            const auto sv = Ops::split(v);
            const uint16_t* yp = yp_base + 4u * k;
            asm volatile("" : "+r"(yp));
            a0 = Ops::madd_split(a0, sv, lut_streamed_of<Ops>(static_cast<uint8_t>(yp[0])));
            asm volatile("" : "+r"(yp));
            a1 = Ops::madd_split(a1, sv, lut_streamed_of<Ops>(static_cast<uint8_t>(yp[1])));
            nibble_vec_fence2(a0, a1);
            asm volatile("" : "+r"(yp));
            a2 = Ops::madd_split(a2, sv, lut_streamed_of<Ops>(static_cast<uint8_t>(yp[2])));
            asm volatile("" : "+r"(yp));
            a3 = Ops::madd_split(a3, sv, lut_streamed_of<Ops>(static_cast<uint8_t>(yp[3])));
            nibble_vec_fence2(a2, a3);
        }
        Ops::storeu(d0 + off, a0); Ops::storeu(d1 + off, a1); Ops::storeu(d2 + off, a2); Ops::storeu(d3 + off, a3);
    }
#if defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (; off < S; ++off) {
        asm volatile("" : "+r"(off));
        uint8_t x0 = d0[off], x1 = d1[off], x2 = d2[off], x3 = d3[off];
#if defined(__clang__)
        _Pragma("clang loop vectorize(disable) interleave(disable)")
#endif
        for (uint32_t k = 0u; k < patch_cnt; ++k) {
            asm volatile("" : "+r"(k));
            const uint8_t sv = patch_srcs[k][off];
            if (!no_crt_patch) {
                if (b0p[k]) b0p[k][off] ^= sv;
                if (b1p[k]) b1p[k][off] ^= sv;
                if (b2p[k]) b2p[k][off] ^= sv;
            }
            x0 ^= gf8_mul_rt(sv, static_cast<uint8_t>(patch_yp4[4u * k + 0u]));
            x1 ^= gf8_mul_rt(sv, static_cast<uint8_t>(patch_yp4[4u * k + 1u]));
            x2 ^= gf8_mul_rt(sv, static_cast<uint8_t>(patch_yp4[4u * k + 2u]));
            x3 ^= gf8_mul_rt(sv, static_cast<uint8_t>(patch_yp4[4u * k + 3u]));
        }
        d0[off] = x0; d1[off] = x1; d2[off] = x2; d3[off] = x3;
    }
}

template <typename Ops>
static SERVAL_NOINLINE void v3_patch_gf8_2mom_2src_crt_core(
    uint8_t* SERVAL_RESTRICT da,
    uint8_t* SERVAL_RESTRICT db,
    const uint8_t* SERVAL_RESTRICT sp0,
    const uint8_t* SERVAL_RESTRICT sp1,
    uint8_t* b0a, uint8_t* b0b,
    uint8_t* b1a, uint8_t* b1b,
    uint8_t* b2a, uint8_t* b2b,
    bool sh02, bool sh1, bool no_crt_patch,
    uint8_t k0a, uint8_t k0b,
    uint8_t k1a, uint8_t k1b,
    size_t S) noexcept {
    using V = typename Ops::Vec;
    using Lut = typename Ops::Lut;
    constexpr size_t W = Ops::kW;
    const Lut l0a = lut_of<Ops>(k0a), l0b = lut_of<Ops>(k0b);
    const Lut l1a = lut_of<Ops>(k1a), l1b = lut_of<Ops>(k1b);
    size_t off = 0u;
    if (SERVAL_LIKELY(!no_crt_patch && sh02)) {
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (; off + W <= S; off += W) {
            const V v = Ops::loadu(sp0 + off);
            V u = Ops::loadu(sp1 + off);
            Ops::storeu(b0a + off, Ops::vxor3(Ops::loadu(b0a + off), v, u));
            Ops::storeu(b2a + off, Ops::vxor3(Ops::loadu(b2a + off), v, u));
            Ops::storeu(b1a + off, Ops::vxor(Ops::loadu(b1a + off), v));
            Ops::storeu(b1b + off, Ops::vxor(Ops::loadu(b1b + off), u));
            V a0, b0;
            {
                V vh = v;
                nibble_vec_fence2(vh, u);
                const auto su = Ops::split(u);
                a0 = Ops::madd_split(Ops::loadu(da + off), su, l1a);
                b0 = Ops::madd_split(Ops::loadu(db + off), su, l1b);
                nibble_vec_fence2(a0, b0);
                const auto sv = Ops::split(vh);
                Ops::storeu(da + off, Ops::madd_split(a0, sv, l0a));
                Ops::storeu(db + off, Ops::madd_split(b0, sv, l0b));
            }
        }
    } else {
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (; off + W <= S; off += W) {
            const V v = Ops::loadu(sp0 + off);
            V u = Ops::loadu(sp1 + off);
            if (!no_crt_patch) {
                if (sh1) {
                    Ops::storeu(b1a + off, Ops::vxor3(Ops::loadu(b1a + off), v, u));
                    Ops::storeu(b0a + off, Ops::vxor(Ops::loadu(b0a + off), v));
                    Ops::storeu(b0b + off, Ops::vxor(Ops::loadu(b0b + off), u));
                    Ops::storeu(b2a + off, Ops::vxor(Ops::loadu(b2a + off), v));
                    Ops::storeu(b2b + off, Ops::vxor(Ops::loadu(b2b + off), u));
                } else {
                    auto upd = [&](uint8_t* p, uint8_t* q) noexcept {
                        if (p == q) { if (p) Ops::storeu(p + off, Ops::vxor3(Ops::loadu(p + off), v, u)); }
                        else {
                            if (p) Ops::storeu(p + off, Ops::vxor(Ops::loadu(p + off), v));
                            if (q) Ops::storeu(q + off, Ops::vxor(Ops::loadu(q + off), u));
                        }
                    };
                    upd(b0a, b0b); upd(b1a, b1b); upd(b2a, b2b);
                }
            }
            V a0, b0;
            {
                V vh = v;
                nibble_vec_fence2(vh, u);
                const auto su = Ops::split(u);
                a0 = Ops::madd_split(Ops::loadu(da + off), su, l1a);
                b0 = Ops::madd_split(Ops::loadu(db + off), su, l1b);
                nibble_vec_fence2(a0, b0);
                const auto sv = Ops::split(vh);
                Ops::storeu(da + off, Ops::madd_split(a0, sv, l0a));
                Ops::storeu(db + off, Ops::madd_split(b0, sv, l0b));
            }
        }
    }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (; off < S; ++off) {
        asm volatile("" : "+r"(off));
        const uint8_t sv = sp0[off], su = sp1[off];
        if (!no_crt_patch) {
            if (b0a) b0a[off] ^= sv;
            if (b0b) b0b[off] ^= su;
            if (b1a) b1a[off] ^= sv;
            if (b1b) b1b[off] ^= su;
            if (b2a) b2a[off] ^= sv;
            if (b2b) b2b[off] ^= su;
        }
        da[off] = static_cast<uint8_t>(da[off] ^ gf8_mul_rt(sv, k0a) ^ gf8_mul_rt(su, k1a));
        db[off] = static_cast<uint8_t>(db[off] ^ gf8_mul_rt(sv, k0b) ^ gf8_mul_rt(su, k1b));
    }
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void v3_patch_gf8_2mom_2src_core(uint8_t* SERVAL_RESTRICT da,
                                                                uint8_t* SERVAL_RESTRICT db,
                                                                const uint8_t* SERVAL_RESTRICT sp0,
                                                                const uint8_t* SERVAL_RESTRICT sp1,
                                                                uint8_t k0a, uint8_t k0b,
                                                                uint8_t k1a, uint8_t k1b,
                                                                size_t S) noexcept {
    using V = typename Ops::Vec;
    using Lut = typename Ops::Lut;
    constexpr size_t W = Ops::kW;
    const Lut l0a = lut_of<Ops>(k0a), l0b = lut_of<Ops>(k0b);
    const Lut l1a = lut_of<Ops>(k1a), l1b = lut_of<Ops>(k1b);
    size_t off = 0u;
    for (; off + 2u * W <= S; off += 2u * W) {
        {
            V a0, b0;
            {
                const auto sv = Ops::split(Ops::loadu(sp0 + off));
                a0 = Ops::madd_split(Ops::loadu(da + off), sv, l0a);
                b0 = Ops::madd_split(Ops::loadu(db + off), sv, l0b);
            }
            nibble_vec_fence2(a0, b0);
            {
                const auto su = Ops::split(Ops::loadu(sp1 + off));
                Ops::storeu(da + off, Ops::madd_split(a0, su, l1a));
                Ops::storeu(db + off, Ops::madd_split(b0, su, l1b));
            }
        }
        {
            V a1, b1;
            {
                const auto sv = Ops::split(Ops::loadu(sp0 + off + W));
                a1 = Ops::madd_split(Ops::loadu(da + off + W), sv, l0a);
                b1 = Ops::madd_split(Ops::loadu(db + off + W), sv, l0b);
            }
            nibble_vec_fence2(a1, b1);
            {
                const auto su = Ops::split(Ops::loadu(sp1 + off + W));
                Ops::storeu(da + off + W, Ops::madd_split(a1, su, l1a));
                Ops::storeu(db + off + W, Ops::madd_split(b1, su, l1b));
            }
        }
    }
    for (; off + W <= S; off += W) {
        V a0, b0;
        {
            const auto sv = Ops::split(Ops::loadu(sp0 + off));
            a0 = Ops::madd_split(Ops::loadu(da + off), sv, l0a);
            b0 = Ops::madd_split(Ops::loadu(db + off), sv, l0b);
        }
        nibble_vec_fence2(a0, b0);
        {
            const auto su = Ops::split(Ops::loadu(sp1 + off));
            Ops::storeu(da + off, Ops::madd_split(a0, su, l1a));
            Ops::storeu(db + off, Ops::madd_split(b0, su, l1b));
        }
    }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (; off < S; ++off) {
        asm volatile("" : "+r"(off));
        const uint8_t sv = sp0[off], su = sp1[off];
        da[off] = static_cast<uint8_t>(da[off] ^ gf8_mul_rt(sv, k0a) ^ gf8_mul_rt(su, k1a));
        db[off] = static_cast<uint8_t>(db[off] ^ gf8_mul_rt(sv, k0b) ^ gf8_mul_rt(su, k1b));
    }
}

template <typename Ops>
static SERVAL_NOINLINE void v3_patch_gf8_2mom_1src_core(uint8_t* SERVAL_RESTRICT da,
                                                        uint8_t* SERVAL_RESTRICT db,
                                                        const uint8_t* SERVAL_RESTRICT sp,
                                                        uint8_t ka, uint8_t kb,
                                                        size_t S) noexcept {
    using Lut = typename Ops::Lut;
    constexpr size_t W = Ops::kW;
    const Lut la = lut_of<Ops>(ka), lb = lut_of<Ops>(kb);
    size_t off = 0u;
    for (; off + W <= S; off += W) {
        const auto sv = Ops::split(Ops::loadu(sp + off));
        Ops::storeu(da + off, Ops::madd_split(Ops::loadu(da + off), sv, la));
        Ops::storeu(db + off, Ops::madd_split(Ops::loadu(db + off), sv, lb));
    }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (; off < S; ++off) {
        asm volatile("" : "+r"(off));
        const uint8_t sv = sp[off];
        da[off] ^= gf8_mul_rt(sv, ka);
        db[off] ^= gf8_mul_rt(sv, kb);
    }
}

struct V3LargeEvalArgs {
    uint8_t* dst;
    const uint8_t* wire_or_null;
    uint8_t* mom_base;
    const uint8_t* const* patch_srcs;
    uint8_t* const* b0p;
    uint8_t* const* b1p;
    uint8_t* const* b2p;
    const NibblePair* const (*kp)[12];
    uint32_t sh02_nn_mask;
    uint32_t sh1_nn_mask;
    bool no_crt_patch;
    uint32_t patch_cnt;
    const NibblePair* const* emp;
    const uint8_t* const* u_act;
    uint32_t n_unit;
    const uint8_t* const* p_act;
    const NibblePair* const* cmp;
    uint32_t n_mul;
    size_t S;
};

template <typename Ops>
static SERVAL_NOINLINE void v3_patch_eval_gf16_large_struct_core(
    const V3LargeEvalArgs* SERVAL_RESTRICT a) noexcept {
    if constexpr (Ops::kLargeRegFile && Ops::kHasMaskedTail) {
        using V = typename Ops::Vec;
        constexpr size_t W = Ops::kW;
        const size_t S = a->S;
        const size_t half = S >> 1u;
        const bool do_eval = (a->dst != nullptr);
        const bool no_crt_patch = a->no_crt_patch;
        const uint32_t patch_cnt = a->patch_cnt;
        uint8_t* const mom_base = a->mom_base;
        uint8_t* const md0 = mom_base + 0u * S;
        uint8_t* const md1 = mom_base + 1u * S;
        uint8_t* const md2 = mom_base + 2u * S;
        uint8_t* const md3 = mom_base + 3u * S;
        auto ld_np = [](const NibblePair* np) noexcept -> typename Ops::Lut {
            return Ops::load_lut(np->lo, np->hi);
        };

        auto run_1w = [&]<bool kMasked>(size_t toff, typename Ops::Mask mk) noexcept {
            auto ld = [&](const uint8_t* p) noexcept -> V {
                if constexpr (kMasked) return Ops::maskz_loadu(mk, p);
                return Ops::loadu(p);
            };
            auto st = [&](uint8_t* p, V v) noexcept {
                if constexpr (kMasked) Ops::mask_storeu(p, mk, v);
                else Ops::storeu(p, v);
            };
            V m00 = ld(md0 + toff), m01 = ld(md0 + half + toff);
            V m10 = ld(md1 + toff), m11 = ld(md1 + half + toff);
            V m20 = ld(md2 + toff), m21 = ld(md2 + half + toff);
            V m30 = ld(md3 + toff), m31 = ld(md3 + half + toff);
            if (patch_cnt > 0u) {
                const uint8_t* const* const srcs = a->patch_srcs;
                uint8_t* const* const b0p = a->b0p;
                uint8_t* const* const b1p = a->b1p;
                uint8_t* const* const b2p = a->b2p;
                const uint32_t sh02 = a->sh02_nn_mask;
                const uint32_t sh1 = a->sh1_nn_mask;
                const NibblePair* const (*kpf)[12] = a->kp;
                asm volatile("" : "+r"(kpf));
                uint32_t k = 0u;
#if defined(__clang__)
                _Pragma("clang loop unroll(disable) vectorize(disable)")
#elif defined(__GNUC__)
                _Pragma("GCC unroll 1")
#endif
                for (; k + 2u <= patch_cnt; k += 2u) {
                    const uint8_t* const sp0 = srcs[k];
                    const uint8_t* const sp1 = srcs[k + 1u];
                    const V v0 = ld(sp0 + toff), v1 = ld(sp0 + half + toff);
                    const V u0 = ld(sp1 + toff), u1 = ld(sp1 + half + toff);
                    if (!no_crt_patch) {
                        const uint32_t bit = (UINT32_C(1) << (k >> 1u));
                        if ((sh1 & bit) != 0u) {
                            st(b1p[k] + toff,             Ops::vxor3(ld(b1p[k] + toff),             v0, u0));
                            st(b1p[k] + half + toff,      Ops::vxor3(ld(b1p[k] + half + toff),      v1, u1));
                            st(b0p[k] + toff,             Ops::vxor(ld(b0p[k] + toff),              v0));
                            st(b0p[k] + half + toff,      Ops::vxor(ld(b0p[k] + half + toff),       v1));
                            st(b0p[k + 1u] + toff,        Ops::vxor(ld(b0p[k + 1u] + toff),         u0));
                            st(b0p[k + 1u] + half + toff, Ops::vxor(ld(b0p[k + 1u] + half + toff),  u1));
                            st(b2p[k] + toff,             Ops::vxor(ld(b2p[k] + toff),              v0));
                            st(b2p[k] + half + toff,      Ops::vxor(ld(b2p[k] + half + toff),       v1));
                            st(b2p[k + 1u] + toff,        Ops::vxor(ld(b2p[k + 1u] + toff),         u0));
                            st(b2p[k + 1u] + half + toff, Ops::vxor(ld(b2p[k + 1u] + half + toff),  u1));
                        } else if ((sh02 & bit) != 0u) {
                            st(b0p[k] + toff,             Ops::vxor3(ld(b0p[k] + toff),             v0, u0));
                            st(b0p[k] + half + toff,      Ops::vxor3(ld(b0p[k] + half + toff),      v1, u1));
                            st(b2p[k] + toff,             Ops::vxor3(ld(b2p[k] + toff),             v0, u0));
                            st(b2p[k] + half + toff,      Ops::vxor3(ld(b2p[k] + half + toff),      v1, u1));
                            st(b1p[k] + toff,             Ops::vxor(ld(b1p[k] + toff),              v0));
                            st(b1p[k] + half + toff,      Ops::vxor(ld(b1p[k] + half + toff),       v1));
                            st(b1p[k + 1u] + toff,        Ops::vxor(ld(b1p[k + 1u] + toff),         u0));
                            st(b1p[k + 1u] + half + toff, Ops::vxor(ld(b1p[k + 1u] + half + toff),  u1));
                        } else {
                            auto upd_h = [&](uint8_t* p, uint8_t* q) noexcept {
                                if (p == q) {
                                    if (p) { st(p + toff, Ops::vxor3(ld(p + toff), v0, u0)); st(p + half + toff, Ops::vxor3(ld(p + half + toff), v1, u1)); }
                                } else {
                                    if (p) { st(p + toff, Ops::vxor(ld(p + toff), v0)); st(p + half + toff, Ops::vxor(ld(p + half + toff), v1)); }
                                    if (q) { st(q + toff, Ops::vxor(ld(q + toff), u0)); st(q + half + toff, Ops::vxor(ld(q + half + toff), u1)); }
                                }
                            };
                            upd_h(b0p[k], b0p[k + 1u]); upd_h(b1p[k], b1p[k + 1u]); upd_h(b2p[k], b2p[k + 1u]);
                        }
                    }
                    {
                        const NibblePair* const* const lp = kpf[k];
                        const auto s0 = Ops::split(v0), s1 = Ops::split(v1), ss = Ops::split_xor(s0, s1);
                        { Ops::madd_split_both(m00, m01, s0, ld_np(lp[0])); m00 = Ops::madd_split(m00, s1, ld_np(lp[1])); m01 = Ops::madd_split(m01, ss, ld_np(lp[2])); }
                        { Ops::madd_split_both(m10, m11, s0, ld_np(lp[3])); m10 = Ops::madd_split(m10, s1, ld_np(lp[4])); m11 = Ops::madd_split(m11, ss, ld_np(lp[5])); }
                        { Ops::madd_split_both(m20, m21, s0, ld_np(lp[6])); m20 = Ops::madd_split(m20, s1, ld_np(lp[7])); m21 = Ops::madd_split(m21, ss, ld_np(lp[8])); }
                        { Ops::madd_split_both(m30, m31, s0, ld_np(lp[9])); m30 = Ops::madd_split(m30, s1, ld_np(lp[10])); m31 = Ops::madd_split(m31, ss, ld_np(lp[11])); }
                    }
                    {
                        const NibblePair* const* const lp = kpf[k + 1u];
                        const auto s0 = Ops::split(u0), s1 = Ops::split(u1), ss = Ops::split_xor(s0, s1);
                        { Ops::madd_split_both(m00, m01, s0, ld_np(lp[0])); m00 = Ops::madd_split(m00, s1, ld_np(lp[1])); m01 = Ops::madd_split(m01, ss, ld_np(lp[2])); }
                        { Ops::madd_split_both(m10, m11, s0, ld_np(lp[3])); m10 = Ops::madd_split(m10, s1, ld_np(lp[4])); m11 = Ops::madd_split(m11, ss, ld_np(lp[5])); }
                        { Ops::madd_split_both(m20, m21, s0, ld_np(lp[6])); m20 = Ops::madd_split(m20, s1, ld_np(lp[7])); m21 = Ops::madd_split(m21, ss, ld_np(lp[8])); }
                        { Ops::madd_split_both(m30, m31, s0, ld_np(lp[9])); m30 = Ops::madd_split(m30, s1, ld_np(lp[10])); m31 = Ops::madd_split(m31, ss, ld_np(lp[11])); }
                    }
                }
                if (k < patch_cnt) {
                    const uint8_t* const sp0 = srcs[k];
                    const V v0 = ld(sp0 + toff), v1 = ld(sp0 + half + toff);
                    if (!no_crt_patch) {
                        uint8_t* const ds[3] = {b0p[k], b1p[k], b2p[k]};
                        for (uint32_t bi = 0u; bi < 3u; ++bi) {
                            if (uint8_t* const p = ds[bi]) {
                                st(p + toff, Ops::vxor(ld(p + toff), v0));
                                st(p + half + toff, Ops::vxor(ld(p + half + toff), v1));
                            }
                        }
                    }
                    const NibblePair* const* const lp = kpf[k];
                    const auto s0 = Ops::split(v0), s1 = Ops::split(v1), ss = Ops::split_xor(s0, s1);
                    { Ops::madd_split_both(m00, m01, s0, ld_np(lp[0])); m00 = Ops::madd_split(m00, s1, ld_np(lp[1])); m01 = Ops::madd_split(m01, ss, ld_np(lp[2])); }
                    { Ops::madd_split_both(m10, m11, s0, ld_np(lp[3])); m10 = Ops::madd_split(m10, s1, ld_np(lp[4])); m11 = Ops::madd_split(m11, ss, ld_np(lp[5])); }
                    { Ops::madd_split_both(m20, m21, s0, ld_np(lp[6])); m20 = Ops::madd_split(m20, s1, ld_np(lp[7])); m21 = Ops::madd_split(m21, ss, ld_np(lp[8])); }
                    { Ops::madd_split_both(m30, m31, s0, ld_np(lp[9])); m30 = Ops::madd_split(m30, s1, ld_np(lp[10])); m31 = Ops::madd_split(m31, ss, ld_np(lp[11])); }
                }
                st(md0 + toff, m00); st(md0 + half + toff, m01);
                st(md1 + toff, m10); st(md1 + half + toff, m11);
                st(md2 + toff, m20); st(md2 + half + toff, m21);
                st(md3 + toff, m30); st(md3 + half + toff, m31);
            }
            if (do_eval) {
                const NibblePair* const* emp_f = a->emp;
                const NibblePair* const* cmp_f = a->cmp;
                asm volatile("" : "+r"(emp_f), "+r"(cmp_f));
                V lo0 = (a->wire_or_null != nullptr) ? ld(a->wire_or_null + toff) : Ops::zero();
                V hi0 = (a->wire_or_null != nullptr) ? ld(a->wire_or_null + half + toff) : Ops::zero();
                auto fold1 = [&](V m0, V m1, uint32_t eo) noexcept {
                    const auto s0 = Ops::split(m0), s1 = Ops::split(m1);
                    Ops::madd_split_both(lo0, hi0, s0, ld_np(emp_f[eo + 0u]));
                    lo0 = Ops::madd_split(lo0, s1, ld_np(emp_f[eo + 1u]));
                    hi0 = Ops::madd_split(hi0, Ops::split_xor(s0, s1), ld_np(emp_f[eo + 2u]));
                };
                fold1(m00, m01, 0u); fold1(m10, m11, 3u); fold1(m20, m21, 6u); fold1(m30, m31, 9u);
                for (uint32_t u = 0u; u < a->n_unit; ++u) {
                    lo0 = Ops::vxor(lo0, ld(a->u_act[u] + toff));
                    hi0 = Ops::vxor(hi0, ld(a->u_act[u] + half + toff));
                }
#if defined(__clang__)
                _Pragma("clang loop unroll(disable) vectorize(disable)")
#elif defined(__GNUC__)
                _Pragma("GCC unroll 1")
#endif
                for (uint32_t i = 0u; i < a->n_mul; ++i) {
                    const auto l0 = ld_np(cmp_f[i]);
                    lo0 = Ops::madd_split(lo0, Ops::split(ld(a->p_act[i] + toff)), l0);
                    hi0 = Ops::madd_split(hi0, Ops::split(ld(a->p_act[i] + half + toff)), l0);
                }
                st(a->dst + toff, lo0); st(a->dst + half + toff, hi0);
            }
        };
        size_t off = 0u;
        for (; off + W <= half; off += W) {
            run_1w.template operator()<false>(off, typename Ops::Mask{});
        }
        if (off < half) {
            run_1w.template operator()<true>(off, Ops::tail_mask(half - off));
        }
    }
}

template <typename Ops>
static SERVAL_FORCE_INLINE void v3_patch_eval_gf16_large_core(
    uint8_t* SERVAL_RESTRICT dst,
    const uint8_t* wire_or_null,
    uint8_t* SERVAL_RESTRICT mom_base,
    const uint8_t* const* SERVAL_RESTRICT patch_srcs,
    uint8_t* const* SERVAL_RESTRICT b0p,
    uint8_t* const* SERVAL_RESTRICT b1p,
    uint8_t* const* SERVAL_RESTRICT b2p,
    const NibblePair* const (* SERVAL_RESTRICT kp)[12],
    uint32_t sh02_nn_mask,
    uint32_t sh1_nn_mask,
    bool no_crt_patch,
    uint32_t patch_cnt,
    const NibblePair* const* SERVAL_RESTRICT emp,
    const uint8_t* const* SERVAL_RESTRICT u_act,
    uint32_t n_unit,
    const uint8_t* const* SERVAL_RESTRICT p_act,
    const NibblePair* const* SERVAL_RESTRICT cmp,
    uint32_t n_mul,
    size_t S) noexcept {
    const V3LargeEvalArgs args{dst, wire_or_null, mom_base, patch_srcs, b0p, b1p, b2p, kp,
                               sh02_nn_mask, sh1_nn_mask, no_crt_patch, patch_cnt,
                               emp, u_act, n_unit, p_act, cmp, n_mul, S};
    v3_patch_eval_gf16_large_struct_core<Ops>(&args);
}

template <typename Ops>
static SERVAL_NOINLINE void v3_patch_2mom_small_core(
    uint8_t* SERVAL_RESTRICT da,
    uint8_t* SERVAL_RESTRICT db,
    const uint8_t* const* SERVAL_RESTRICT srcs,
    const NibblePair* const (* SERVAL_RESTRICT kp)[12],
    uint32_t j_off,
    uint32_t patch_cnt,
    size_t o_beg,
    size_t o_end,
    size_t half) noexcept {
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
#if defined(__clang__)
    _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
    _Pragma("GCC unroll 1")
#endif
    for (size_t o = o_beg; o < o_end; o += W) {
        V a00 = Ops::loadu(da + o), a01 = Ops::loadu(da + half + o);
        V a10 = Ops::loadu(db + o), a11 = Ops::loadu(db + half + o);
        const NibblePair* const (*kpf)[12] = kp;
        asm volatile("" : "+r"(kpf));
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (uint32_t k = 0u; k < patch_cnt; ++k) {
#if defined(__GNUC__) || defined(__clang__)
            if (k + 3u < patch_cnt && (o & (2u * W - 1u)) == 0u) {
                const uint8_t* const pf = srcs[k + 3u];
                __builtin_prefetch(pf + o, 0, 3);
                __builtin_prefetch(pf + half + o, 0, 3);
            }
#endif
            const uint8_t* const sp = srcs[k];
            const NibblePair* const* const lp = kpf[k] + j_off;
            const auto s0 = Ops::split(Ops::loadu(sp + o));
            Ops::madd_split_both(a00, a01, s0, Ops::load_lut(lp[0]->lo, lp[0]->hi));
            Ops::madd_split_both(a10, a11, s0, Ops::load_lut(lp[3]->lo, lp[3]->hi));
            const auto s1 = Ops::split(Ops::loadu(sp + half + o));
            a00 = Ops::madd_split(a00, s1, Ops::load_lut(lp[1]->lo, lp[1]->hi));
            a10 = Ops::madd_split(a10, s1, Ops::load_lut(lp[4]->lo, lp[4]->hi));
            const auto ss = Ops::split_xor(s0, s1);
            a01 = Ops::madd_split(a01, ss, Ops::load_lut(lp[2]->lo, lp[2]->hi));
            a11 = Ops::madd_split(a11, ss, Ops::load_lut(lp[5]->lo, lp[5]->hi));
        }
        Ops::storeu(da + o, a00); Ops::storeu(da + half + o, a01);
        Ops::storeu(db + o, a10); Ops::storeu(db + half + o, a11);
    }
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE bool v3_patch_eval_gf16_nibble_noinline(
    uint8_t* dst,
    const uint8_t* wire_or_null,
    uint8_t* crt_base,
    const uint8_t* const* crt_ptrs_or_null,
    const uint8_t* crt_coeffs,
    uint32_t crt_cnt,
    uint8_t* mom_base,
    const uint16_t* wm16,
    const uint8_t* const* patch_srcs,
    uint8_t* const* b0p,
    uint8_t* const* b1p,
    uint8_t* const* b2p,
    const uint16_t* patch_yp4,
    uint32_t sh02_nn_mask,
    uint32_t sh1_nn_mask,
    bool no_crt_patch,
    uint32_t patch_cnt,
    bool do_eval,
    bool eval_gf8,
    size_t S) noexcept {
    constexpr size_t W = Ops::kW;
    const size_t half = S >> 1u;
    const NibblePair* kp_buf[64][12];
    const NibblePair* (*kp)[12] = kp_buf;
    asm volatile("" : "+r"(kp) : : "memory");
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (uint32_t k = 0u; k < patch_cnt; ++k) {
        asm("" : "+r"(k));
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint16_t c16 = patch_yp4[4u * k + j];
            const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
            kp[k][3u * j + 0u] = &kNibble.entry[b0];
            kp[k][3u * j + 1u] = &kNibble.entry[kNibble.a20[b1]];
            kp[k][3u * j + 2u] = &kNibble.entry[static_cast<uint8_t>(b0 ^ b1)];
        }
    }
    if constexpr (Ops::kLargeRegFile && Ops::kHasMaskedTail) {
        if (do_eval && !eval_gf8 && crt_cnt <= 96u) {
            const NibblePair* emp[12];
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t b0 = static_cast<uint8_t>(wm16[j] & 0xFFu), b1 = static_cast<uint8_t>(wm16[j] >> 8u);
                emp[3u * j + 0u] = &kNibble.entry[b0];
                emp[3u * j + 1u] = &kNibble.entry[kNibble.a20[b1]];
                emp[3u * j + 2u] = &kNibble.entry[static_cast<uint8_t>(b0 ^ b1)];
            }
            const uint8_t* u_act[96];
            const uint8_t* p_act[96];
            const NibblePair* cmp[96];
            uint32_t n_unit = 0u, n_mul = 0u;
            for (uint32_t i = 0u; i < crt_cnt; ++i) {
                asm("" : "+r"(i));
                const uint8_t* const cp = (crt_ptrs_or_null != nullptr) ? crt_ptrs_or_null[i] : (crt_base + static_cast<size_t>(i) * S);
                const uint8_t c = crt_coeffs[i];
                if (c == 1u) { u_act[n_unit++] = cp; }
                else if (c > 1u) { p_act[n_mul] = cp; cmp[n_mul] = &kNibble.entry[c]; ++n_mul; }
            }
            v3_patch_eval_gf16_large_core<Ops>(
                dst, wire_or_null, mom_base, patch_srcs, b0p, b1p, b2p, kp,
                sh02_nn_mask, sh1_nn_mask, no_crt_patch, patch_cnt,
                emp, u_act, n_unit, p_act, cmp, n_mul, S);
            return true;
        }
        v3_patch_eval_gf16_large_core<Ops>(
            nullptr, nullptr, mom_base, patch_srcs, b0p, b1p, b2p, kp,
            sh02_nn_mask, sh1_nn_mask, no_crt_patch, patch_cnt,
            nullptr, nullptr, 0u, nullptr, nullptr, 0u, S);
        return false;
    } else {
        const size_t o_vec_end = (half / W) * W;
        if (patch_cnt > 0u && o_vec_end > 0u) {
            for (uint32_t kb = 0u; kb < patch_cnt; kb += 8u) {
                const uint32_t sub = (patch_cnt - kb > 8u) ? 8u : (patch_cnt - kb);
                v3_patch_2mom_small_core<Ops>(mom_base,          mom_base + S,      patch_srcs + kb, kp + kb, 0u, sub, 0u, o_vec_end, half);
                v3_patch_2mom_small_core<Ops>(mom_base + 2u * S, mom_base + 3u * S, patch_srcs + kb, kp + kb, 6u, sub, 0u, o_vec_end, half);
                if (!no_crt_patch) {
                    v3_pair_crt_range_core<Ops>(patch_srcs, b0p, b1p, b2p, sh02_nn_mask, sh1_nn_mask, kb, kb + sub, S);
                }
            }
        } else if (!no_crt_patch && patch_cnt > 0u) {
            v3_pair_crt_range_core<Ops>(patch_srcs, b0p, b1p, b2p, sh02_nn_mask, sh1_nn_mask, 0u, patch_cnt, S);
        }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (size_t o = o_vec_end; patch_cnt > 0u && o < half; ++o) {
            asm volatile("" : "+r"(o));
            for (uint32_t j = 0u; j < 4u; ++j) {
                asm("" : "+r"(j));
                uint8_t* const dj = mom_base + static_cast<size_t>(j) * S;
                uint8_t x0 = dj[o], x1 = dj[half + o];
                for (uint32_t k = 0u; k < patch_cnt; ++k) {
                    asm("" : "+r"(k));
                    const uint16_t c16 = patch_yp4[4u * k + j];
                    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
                    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
                    const uint8_t r0 = patch_srcs[k][o], r1 = patch_srcs[k][half + o];
                    const uint8_t m = gf8_mul_rt(r0, b0);
                    x0 ^= static_cast<uint8_t>(m ^ gf8_mul_rt(r1, kNibble.a20[b1]));
                    x1 ^= static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(r0 ^ r1), static_cast<uint8_t>(b0 ^ b1)));
                }
                dj[o] = x0; dj[half + o] = x1;
            }
        }
        return false;
    }
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void impl_stream_v3_eval_cache(uint8_t* dst,
                                                      const uint8_t* wire_or_null,
                                                      uint8_t* crt_base,
                                                      const uint8_t* const* crt_ptrs_or_null,
                                                      const uint8_t* crt_coeffs,
                                                      uint32_t crt_cnt,
                                                      uint8_t* mom_base,
                                                      const uint16_t* wm16,
                                                      const uint8_t* const* patch_srcs,
                                                      const uint16_t* patch_s0,
                                                      const uint16_t* patch_s1,
                                                      const uint16_t* patch_s2,
                                                      const uint16_t* patch_yp4,
                                                      uint32_t patch_cnt,
                                                      size_t coded_bytes,
                                                      bool reverse_strips) noexcept {
    (void)reverse_strips;
    if (coded_bytes == 0u) return;

    constexpr size_t W = Ops::kW;
    const size_t S = coded_bytes;
    const size_t half = S >> 1u;

    if (patch_cnt > 64u) {
        impl_stream_v3_patch_cache_batch<Ops>(
            crt_base, mom_base, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, S);
        patch_cnt = 0u;
    }

    const bool do_eval = (dst != nullptr);
    const bool eval_gf8 = do_eval && (((wm16[0] | wm16[1] | wm16[2] | wm16[3]) >> 8u) == 0u);

    if (patch_cnt > 0u) {
        const bool no_crt_patch = (crt_base == nullptr) || (patch_s0 == nullptr && patch_s1 == nullptr && patch_s2 == nullptr);
        uint8_t* b0p[64];
        uint8_t* b1p[64];
        uint8_t* b2p[64];
        uint16_t patch_hi_or = 0u;
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t k = 0u; k < patch_cnt; ++k) {
            const uint16_t *ps0 = patch_s0, *ps1 = patch_s1, *ps2 = patch_s2;
            asm("" : "+r"(k), "+r"(ps0), "+r"(ps1), "+r"(ps2));
            b0p[k] = (!no_crt_patch && ps0 != nullptr && ps0[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(ps0[k]) * S) : nullptr;
            b1p[k] = (!no_crt_patch && ps1 != nullptr && ps1[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(ps1[k]) * S) : nullptr;
            b2p[k] = (!no_crt_patch && ps2 != nullptr && ps2[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(ps2[k]) * S) : nullptr;
            patch_hi_or = static_cast<uint16_t>(patch_hi_or | patch_yp4[4u * k + 0u] | patch_yp4[4u * k + 1u] |
                                                patch_yp4[4u * k + 2u] | patch_yp4[4u * k + 3u]);
        }
        uint32_t sh02_nn_mask = 0u;
        uint32_t sh1_nn_mask = 0u;
        if (!no_crt_patch) {
#if defined(SERVAL_AVX128_NOVEC_LOOP)
            SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
            _Pragma("clang loop vectorize(disable)")
#endif
            for (uint32_t k = 0u; k + 2u <= patch_cnt; k += 2u) {
                asm("" : "+r"(k));
                if (b0p[k] != nullptr && b0p[k] == b0p[k + 1u] &&
                    b2p[k] != nullptr && b2p[k] == b2p[k + 1u] &&
                    b1p[k] != nullptr && b1p[k + 1u] != nullptr && b1p[k] != b1p[k + 1u]) {
                    sh02_nn_mask |= (UINT32_C(1) << (k >> 1u));
                } else if (b1p[k] != nullptr && b1p[k] == b1p[k + 1u] &&
                           b0p[k] != nullptr && b0p[k + 1u] != nullptr && b0p[k] != b0p[k + 1u] &&
                           b2p[k] != nullptr && b2p[k + 1u] != nullptr && b2p[k] != b2p[k + 1u]) {
                    sh1_nn_mask |= (UINT32_C(1) << (k >> 1u));
                }
            }
        }
        const bool patch_gf8 = ((patch_hi_or >> 8u) == 0u);

        if (patch_gf8 && mom_base != nullptr && S >= W) {
            if constexpr (Ops::kLargeRegFile) {
                v3_patch_gf8_large_core<Ops>(mom_base, patch_srcs, b0p, b1p, b2p, patch_yp4, sh02_nn_mask, no_crt_patch, patch_cnt, S);
            } else {
                uint8_t* const d0 = mom_base + 0u * S;
                uint8_t* const d1 = mom_base + 1u * S;
                uint8_t* const d2 = mom_base + 2u * S;
                uint8_t* const d3 = mom_base + 3u * S;
                uint32_t k = 0u;
                for (; k + 2u <= patch_cnt; k += 2u) {
                    const uint32_t bit = (UINT32_C(1) << (k >> 1u));
                    v3_patch_gf8_2mom_2src_crt_core<Ops>(
                        d0, d1, patch_srcs[k], patch_srcs[k + 1u],
                        b0p[k], b0p[k + 1u], b1p[k], b1p[k + 1u], b2p[k], b2p[k + 1u],
                        (sh02_nn_mask & bit) != 0u, (sh1_nn_mask & bit) != 0u, no_crt_patch,
                        static_cast<uint8_t>(patch_yp4[4u * k + 0u]), static_cast<uint8_t>(patch_yp4[4u * k + 1u]),
                        static_cast<uint8_t>(patch_yp4[4u * k + 4u]), static_cast<uint8_t>(patch_yp4[4u * k + 5u]), S);
                    v3_patch_gf8_2mom_2src_core<Ops>(
                        d2, d3, patch_srcs[k], patch_srcs[k + 1u],
                        static_cast<uint8_t>(patch_yp4[4u * k + 2u]), static_cast<uint8_t>(patch_yp4[4u * k + 3u]),
                        static_cast<uint8_t>(patch_yp4[4u * k + 6u]), static_cast<uint8_t>(patch_yp4[4u * k + 7u]), S);
                }
                if (k < patch_cnt) {
                    if (!no_crt_patch) {
                        vec_xor_1src_up_to_3dst<Ops>(patch_srcs[k], b0p[k], b1p[k], b2p[k], S);
                    }
                    v3_patch_gf8_2mom_1src_core<Ops>(d0, d1, patch_srcs[k],
                        static_cast<uint8_t>(patch_yp4[4u * k + 0u]), static_cast<uint8_t>(patch_yp4[4u * k + 1u]), S);
                    v3_patch_gf8_2mom_1src_core<Ops>(d2, d3, patch_srcs[k],
                        static_cast<uint8_t>(patch_yp4[4u * k + 2u]), static_cast<uint8_t>(patch_yp4[4u * k + 3u]), S);
                }
            }
        } else if (!patch_gf8 && mom_base != nullptr && half >= W && (S & 1u) == 0u) {
            if (v3_patch_eval_gf16_nibble_noinline<Ops>(
                    dst, wire_or_null, crt_base, crt_ptrs_or_null, crt_coeffs, crt_cnt,
                    mom_base, wm16, patch_srcs, b0p, b1p, b2p, patch_yp4,
                    sh02_nn_mask, sh1_nn_mask, no_crt_patch, patch_cnt, do_eval, eval_gf8, S)) {
                return;
            }
        } else {
            if (!no_crt_patch) {
                v3_pair_crt_range_core<Ops>(patch_srcs, b0p, b1p, b2p, sh02_nn_mask, sh1_nn_mask, 0u, patch_cnt, S);
            }
            if (mom_base != nullptr) {
                uint8_t* const m_ptrs[4] = {mom_base, mom_base + S, mom_base + 2u * S, mom_base + 3u * S};
                for (uint32_t k = 0u; k < patch_cnt; ++k) {
                    asm("" : "+r"(k));
                    impl_stream_mul_add_gf16_1src<Ops>(m_ptrs, 4u, patch_srcs[k], patch_yp4 + 4u * k, S, true);
                }
            }
        }
    }
    if constexpr (Ops::kLargeRegFile && Ops::kHasMaskedTail) {
        if (do_eval && !eval_gf8 && mom_base != nullptr && half >= W && (S & 1u) == 0u && crt_cnt <= 96u) {
            const NibblePair* emp[12];
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t b0 = static_cast<uint8_t>(wm16[j] & 0xFFu), b1 = static_cast<uint8_t>(wm16[j] >> 8u);
                emp[3u * j + 0u] = &kNibble.entry[b0];
                emp[3u * j + 1u] = &kNibble.entry[kNibble.a20[b1]];
                emp[3u * j + 2u] = &kNibble.entry[static_cast<uint8_t>(b0 ^ b1)];
            }
            const uint8_t* u_act[96];
            const uint8_t* p_act[96];
            const NibblePair* cmp[96];
            uint32_t n_unit = 0u, n_mul = 0u;
            for (uint32_t i = 0u; i < crt_cnt; ++i) {
                asm("" : "+r"(i));
                const uint8_t* const cp = (crt_ptrs_or_null != nullptr) ? crt_ptrs_or_null[i] : (crt_base + static_cast<size_t>(i) * S);
                const uint8_t c = crt_coeffs[i];
                if (c == 1u) { u_act[n_unit++] = cp; }
                else if (c > 1u) { p_act[n_mul] = cp; cmp[n_mul] = &kNibble.entry[c]; ++n_mul; }
            }
            v3_patch_eval_gf16_large_core<Ops>(
                dst, wire_or_null, mom_base, nullptr, nullptr, nullptr, nullptr, nullptr,
                0u, 0u, true, 0u, emp, u_act, n_unit, p_act, cmp, n_mul, S);
            return;
        }
    }

    if (do_eval) {
        impl_stream_v3_eval_cache_core<Ops>(dst, wire_or_null, crt_base, crt_ptrs_or_null, crt_coeffs, crt_cnt, mom_base, wm16, S);
    }
}

template <typename Ops>
static inline void impl_stream_v3_add_src_slide(uint8_t* raw_p,
                                                uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2,
                                                uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2,
                                                uint8_t* mom_base,
                                                const uint8_t* data,
                                                const uint16_t* ev_ypows4,
                                                const uint16_t* in_ypows4,
                                                size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
    if constexpr (Ops::kLargeRegFile) {
        const uint16_t all_y = static_cast<uint16_t>(
            ev_ypows4[0] | ev_ypows4[1] | ev_ypows4[2] | ev_ypows4[3] |
            in_ypows4[0] | in_ypows4[1] | in_ypows4[2] | in_ypows4[3]);
        if (coded_bytes >= W && (all_y >> 8u) == 0u) {
            const uint8_t ec0 = static_cast<uint8_t>(ev_ypows4[0]), ic0 = static_cast<uint8_t>(in_ypows4[0]);
            const uint8_t ec1 = static_cast<uint8_t>(ev_ypows4[1]), ic1 = static_cast<uint8_t>(in_ypows4[1]);
            const uint8_t ec2 = static_cast<uint8_t>(ev_ypows4[2]), ic2 = static_cast<uint8_t>(in_ypows4[2]);
            const uint8_t ec3 = static_cast<uint8_t>(ev_ypows4[3]), ic3 = static_cast<uint8_t>(in_ypows4[3]);
            const auto le0 = lut_of<Ops>(ec0), li0 = lut_of<Ops>(ic0);
            const auto le1 = lut_of<Ops>(ec1), li1 = lut_of<Ops>(ic1);
            const auto le2 = lut_of<Ops>(ec2), li2 = lut_of<Ops>(ic2);
            const auto le3 = lut_of<Ops>(ec3), li3 = lut_of<Ops>(ic3);
            const bool same0 = (ev_b0 == in_b0);
            const bool same1 = (ev_b1 == in_b1);
            const bool same2 = (ev_b2 == in_b2);
            const size_t s1 = coded_bytes, s2 = 2u * coded_bytes, s3 = 3u * coded_bytes;
            size_t off = 0u;
            for (; off + W <= coded_bytes; off += W) {
                const V vo = Ops::loadu(raw_p + off);
                const V vn = Ops::loadu(data + off);
                Ops::storeu(raw_p + off, vn);
                if (same0) { if (ev_b0 != nullptr) Ops::storeu(ev_b0 + off, Ops::vxor3(Ops::loadu(ev_b0 + off), vo, vn)); }
                else {
                    if (ev_b0 != nullptr) Ops::storeu(ev_b0 + off, Ops::vxor(Ops::loadu(ev_b0 + off), vo));
                    if (in_b0 != nullptr) Ops::storeu(in_b0 + off, Ops::vxor(Ops::loadu(in_b0 + off), vn));
                }
                if (same1) { if (ev_b1 != nullptr) Ops::storeu(ev_b1 + off, Ops::vxor3(Ops::loadu(ev_b1 + off), vo, vn)); }
                else {
                    if (ev_b1 != nullptr) Ops::storeu(ev_b1 + off, Ops::vxor(Ops::loadu(ev_b1 + off), vo));
                    if (in_b1 != nullptr) Ops::storeu(in_b1 + off, Ops::vxor(Ops::loadu(in_b1 + off), vn));
                }
                if (same2) { if (ev_b2 != nullptr) Ops::storeu(ev_b2 + off, Ops::vxor3(Ops::loadu(ev_b2 + off), vo, vn)); }
                else {
                    if (ev_b2 != nullptr) Ops::storeu(ev_b2 + off, Ops::vxor(Ops::loadu(ev_b2 + off), vo));
                    if (in_b2 != nullptr) Ops::storeu(in_b2 + off, Ops::vxor(Ops::loadu(in_b2 + off), vn));
                }
                const auto so = Ops::split(vo);
                const auto sn = Ops::split(vn);
                Ops::storeu(mom_base + off,      Ops::madd_split(Ops::madd_split(Ops::loadu(mom_base + off),      so, le0), sn, li0));
                Ops::storeu(mom_base + s1 + off, Ops::madd_split(Ops::madd_split(Ops::loadu(mom_base + s1 + off), so, le1), sn, li1));
                Ops::storeu(mom_base + s2 + off, Ops::madd_split(Ops::madd_split(Ops::loadu(mom_base + s2 + off), so, le2), sn, li2));
                Ops::storeu(mom_base + s3 + off, Ops::madd_split(Ops::madd_split(Ops::loadu(mom_base + s3 + off), so, le3), sn, li3));
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < coded_bytes) {
                    using MaskT = decltype(Ops::tail_mask(0u));
                    const size_t rem = coded_bytes - off;
                    const size_t to = coded_bytes - W;
                    const MaskT mk_hi = static_cast<MaskT>(~((UINT64_C(1) << (W - rem)) - 1ULL));
                    const V vo = Ops::maskz_loadu(mk_hi, raw_p + to);
                    const V vn = Ops::maskz_loadu(mk_hi, data + to);
                    std::memcpy(raw_p + off, data + off, rem);
                    if (same0) { if (ev_b0 != nullptr) Ops::storeu(ev_b0 + to, Ops::vxor3(Ops::loadu(ev_b0 + to), vo, vn)); }
                    else {
                        if (ev_b0 != nullptr) Ops::storeu(ev_b0 + to, Ops::vxor(Ops::loadu(ev_b0 + to), vo));
                        if (in_b0 != nullptr) Ops::storeu(in_b0 + to, Ops::vxor(Ops::loadu(in_b0 + to), vn));
                    }
                    if (same1) { if (ev_b1 != nullptr) Ops::storeu(ev_b1 + to, Ops::vxor3(Ops::loadu(ev_b1 + to), vo, vn)); }
                    else {
                        if (ev_b1 != nullptr) Ops::storeu(ev_b1 + to, Ops::vxor(Ops::loadu(ev_b1 + to), vo));
                        if (in_b1 != nullptr) Ops::storeu(in_b1 + to, Ops::vxor(Ops::loadu(in_b1 + to), vn));
                    }
                    if (same2) { if (ev_b2 != nullptr) Ops::storeu(ev_b2 + to, Ops::vxor3(Ops::loadu(ev_b2 + to), vo, vn)); }
                    else {
                        if (ev_b2 != nullptr) Ops::storeu(ev_b2 + to, Ops::vxor(Ops::loadu(ev_b2 + to), vo));
                        if (in_b2 != nullptr) Ops::storeu(in_b2 + to, Ops::vxor(Ops::loadu(in_b2 + to), vn));
                    }
                    const auto so = Ops::split(vo);
                    const auto sn = Ops::split(vn);
                    Ops::storeu(mom_base + to,      Ops::madd_split(Ops::madd_split(Ops::loadu(mom_base + to),      so, le0), sn, li0));
                    Ops::storeu(mom_base + s1 + to, Ops::madd_split(Ops::madd_split(Ops::loadu(mom_base + s1 + to), so, le1), sn, li1));
                    Ops::storeu(mom_base + s2 + to, Ops::madd_split(Ops::madd_split(Ops::loadu(mom_base + s2 + to), so, le2), sn, li2));
                    Ops::storeu(mom_base + s3 + to, Ops::madd_split(Ops::madd_split(Ops::loadu(mom_base + s3 + to), so, le3), sn, li3));
                }
            } else {
                for (; off < coded_bytes; ++off) {
                    asm volatile("" : "+r"(off));
                    const uint8_t vo = raw_p[off], vn = data[off];
                    raw_p[off] = vn;
                    const uint8_t vd = static_cast<uint8_t>(vo ^ vn);
                    if (same0) { if (ev_b0 != nullptr) ev_b0[off] ^= vd; } else { if (ev_b0 != nullptr) ev_b0[off] ^= vo; if (in_b0 != nullptr) in_b0[off] ^= vn; }
                    if (same1) { if (ev_b1 != nullptr) ev_b1[off] ^= vd; } else { if (ev_b1 != nullptr) ev_b1[off] ^= vo; if (in_b1 != nullptr) in_b1[off] ^= vn; }
                    if (same2) { if (ev_b2 != nullptr) ev_b2[off] ^= vd; } else { if (ev_b2 != nullptr) ev_b2[off] ^= vo; if (in_b2 != nullptr) in_b2[off] ^= vn; }
                    mom_base[off]      ^= static_cast<uint8_t>(gf8_mul_rt(vo, ec0) ^ gf8_mul_rt(vn, ic0));
                    mom_base[s1 + off] ^= static_cast<uint8_t>(gf8_mul_rt(vo, ec1) ^ gf8_mul_rt(vn, ic1));
                    mom_base[s2 + off] ^= static_cast<uint8_t>(gf8_mul_rt(vo, ec2) ^ gf8_mul_rt(vn, ic2));
                    mom_base[s3 + off] ^= static_cast<uint8_t>(gf8_mul_rt(vo, ec3) ^ gf8_mul_rt(vn, ic3));
                }
            }
            return;
        }
    }
    const size_t half = coded_bytes >> 1u;
    const bool fused_moms = (half >= W && (coded_bytes & 1u) == 0u);
    uint8_t* const mom_ptrs[4] = {
        mom_base,
        mom_base + coded_bytes,
        mom_base + 2u * coded_bytes,
        mom_base + 3u * coded_bytes,
    };
    if (fused_moms) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            asm volatile("" : "+r"(j));
            const uint16_t ey = ev_ypows4[j];
            const uint16_t iy = in_ypows4[j];
            if ((ey | iy) == 0u) continue;
            uint8_t* const mp = mom_base + static_cast<size_t>(j) * coded_bytes;
            if (((ey | iy) >> 8u) == 0u) {
                const uint8_t ec = static_cast<uint8_t>(ey & 0xFFu);
                const uint8_t ic = static_cast<uint8_t>(iy & 0xFFu);
                const auto le = lut_of<Ops>(ec);
                const auto li = lut_of<Ops>(ic);
                size_t off = 0u;
                for (; off + W <= coded_bytes; off += W) {
                    V m = Ops::loadu(mp + off);
                    if (ec != 0u) m = Ops::madd_split(m, Ops::split(Ops::loadu(raw_p + off)), le);
                    if (ic != 0u) m = Ops::madd_split(m, Ops::split(Ops::loadu(data + off)), li);
                    Ops::storeu(mp + off, m);
                }
                for (; off < coded_bytes; ++off) {
                    asm volatile("" : "+r"(off));
                    mp[off] ^= static_cast<uint8_t>(gf8_mul_rt(raw_p[off], ec) ^ gf8_mul_rt(data[off], ic));
                }
            } else {
                const uint8_t eb0 = static_cast<uint8_t>(ey & 0xFFu), eb1 = static_cast<uint8_t>(ey >> 8u);
                const uint8_t ib0 = static_cast<uint8_t>(iy & 0xFFu), ib1 = static_cast<uint8_t>(iy >> 8u);
                const uint8_t ek0 = eb0, ek1 = kNibble.a20[eb1], ek2 = static_cast<uint8_t>(eb0 ^ eb1);
                const uint8_t ik0 = ib0, ik1 = kNibble.a20[ib1], ik2 = static_cast<uint8_t>(ib0 ^ ib1);
                size_t off = 0u;
                if constexpr (Ops::kLargeRegFile) {
                    const auto le0 = lut_of<Ops>(ek0), le1 = lut_of<Ops>(ek1), le2 = lut_of<Ops>(ek2);
                    const auto li0 = lut_of<Ops>(ik0), li1 = lut_of<Ops>(ik1), li2 = lut_of<Ops>(ik2);
                    for (; off + W <= half; off += W) {
                        V m0 = Ops::loadu(mp + off), m1 = Ops::loadu(mp + half + off);
                        if (ey != 0u) {
                            const auto s0 = Ops::split(Ops::loadu(raw_p + off)), s1 = Ops::split(Ops::loadu(raw_p + half + off));
                            const V me = Ops::mul_split(s0, le0);
                            m0 = Ops::vxor(m0, Ops::madd_split(me, s1, le1));
                            m1 = Ops::vxor(m1, Ops::madd_split(me, Ops::split_xor(s0, s1), le2));
                        }
                        if (iy != 0u) {
                            const auto s0 = Ops::split(Ops::loadu(data + off)), s1 = Ops::split(Ops::loadu(data + half + off));
                            const V mi = Ops::mul_split(s0, li0);
                            m0 = Ops::vxor(m0, Ops::madd_split(mi, s1, li1));
                            m1 = Ops::vxor(m1, Ops::madd_split(mi, Ops::split_xor(s0, s1), li2));
                        }
                        Ops::storeu(mp + off, m0); Ops::storeu(mp + half + off, m1);
                    }
                } else {
                    for (; off + W <= half; off += W) {
                        V m0 = Ops::loadu(mp + off), m1 = Ops::loadu(mp + half + off);
                        if (ey != 0u) {
                            const auto s0 = Ops::split(Ops::loadu(raw_p + off)), s1 = Ops::split(Ops::loadu(raw_p + half + off));
                            const V me = Ops::mul_split(s0, lut_streamed_of<Ops>(ek0));
                            m0 = Ops::vxor(m0, Ops::madd_split(me, s1, lut_streamed_of<Ops>(ek1)));
                            m1 = Ops::vxor(m1, Ops::madd_split(me, Ops::split_xor(s0, s1), lut_streamed_of<Ops>(ek2)));
                        }
                        if (iy != 0u) {
                            const auto s0 = Ops::split(Ops::loadu(data + off)), s1 = Ops::split(Ops::loadu(data + half + off));
                            const V mi = Ops::mul_split(s0, lut_streamed_of<Ops>(ik0));
                            m0 = Ops::vxor(m0, Ops::madd_split(mi, s1, lut_streamed_of<Ops>(ik1)));
                            m1 = Ops::vxor(m1, Ops::madd_split(mi, Ops::split_xor(s0, s1), lut_streamed_of<Ops>(ik2)));
                        }
                        Ops::storeu(mp + off, m0); Ops::storeu(mp + half + off, m1);
                    }
                }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
                SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
                _Pragma("clang loop vectorize(disable)")
#endif
                for (; off < half; ++off) {
                    asm volatile("" : "+r"(off));
                    const uint8_t o0 = raw_p[off], o1 = raw_p[half + off];
                    const uint8_t n0 = data[off],  n1 = data[half + off];
                    const uint8_t me = gf8_mul_rt(o0, ek0), mi = gf8_mul_rt(n0, ik0);
                    mp[off]        ^= static_cast<uint8_t>(me ^ gf8_mul_rt(o1, ek1) ^ mi ^ gf8_mul_rt(n1, ik1));
                    mp[half + off] ^= static_cast<uint8_t>(me ^ gf8_mul_rt(static_cast<uint8_t>(o0 ^ o1), ek2) ^ mi ^ gf8_mul_rt(static_cast<uint8_t>(n0 ^ n1), ik2));
                }
            }
        }
    } else {
        impl_stream_mul_add_gf16_1src<Ops>(mom_ptrs, 4u, raw_p, ev_ypows4, coded_bytes, true);
    }

    const bool same0 = (ev_b0 == in_b0);
    const bool same1 = (ev_b1 == in_b1);
    const bool same2 = (ev_b2 == in_b2);
    size_t off = 0u;
    for (; off + W <= coded_bytes; off += W) {
        V vo = Ops::loadu(raw_p + off);
        V vn = Ops::loadu(data + off);
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        nibble_vec_fence2(vo, vn);
#endif
        Ops::storeu(raw_p + off, vn);
        if (same0) {
            if (ev_b0 != nullptr) Ops::storeu(ev_b0 + off, Ops::vxor3(Ops::loadu(ev_b0 + off), vo, vn));
        } else {
            if (ev_b0 != nullptr) Ops::storeu(ev_b0 + off, Ops::vxor(Ops::loadu(ev_b0 + off), vo));
            if (in_b0 != nullptr) Ops::storeu(in_b0 + off, Ops::vxor(Ops::loadu(in_b0 + off), vn));
        }
        if (same1) {
            if (ev_b1 != nullptr) Ops::storeu(ev_b1 + off, Ops::vxor3(Ops::loadu(ev_b1 + off), vo, vn));
        } else {
            if (ev_b1 != nullptr) Ops::storeu(ev_b1 + off, Ops::vxor(Ops::loadu(ev_b1 + off), vo));
            if (in_b1 != nullptr) Ops::storeu(in_b1 + off, Ops::vxor(Ops::loadu(in_b1 + off), vn));
        }
        if (same2) {
            if (ev_b2 != nullptr) Ops::storeu(ev_b2 + off, Ops::vxor3(Ops::loadu(ev_b2 + off), vo, vn));
        } else {
            if (ev_b2 != nullptr) Ops::storeu(ev_b2 + off, Ops::vxor(Ops::loadu(ev_b2 + off), vo));
            if (in_b2 != nullptr) Ops::storeu(in_b2 + off, Ops::vxor(Ops::loadu(in_b2 + off), vn));
        }
    }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (; off < coded_bytes; ++off) {
        asm volatile("" : "+r"(off));
        const uint8_t vo = raw_p[off];
        const uint8_t vn = data[off];
        raw_p[off] = vn;
        const uint8_t vd = static_cast<uint8_t>(vo ^ vn);
        if (same0) {
            if (ev_b0 != nullptr) ev_b0[off] ^= vd;
        } else {
            if (ev_b0 != nullptr) ev_b0[off] ^= vo;
            if (in_b0 != nullptr) in_b0[off] ^= vn;
        }
        if (same1) {
            if (ev_b1 != nullptr) ev_b1[off] ^= vd;
        } else {
            if (ev_b1 != nullptr) ev_b1[off] ^= vo;
            if (in_b1 != nullptr) in_b1[off] ^= vn;
        }
        if (same2) {
            if (ev_b2 != nullptr) ev_b2[off] ^= vd;
        } else {
            if (ev_b2 != nullptr) ev_b2[off] ^= vo;
            if (in_b2 != nullptr) in_b2[off] ^= vn;
        }
    }

    if (!fused_moms) {
        impl_stream_mul_add_gf16_1src<Ops>(mom_ptrs, 4u, data, in_ypows4, coded_bytes, true);
    }
}

template <typename Ops>
static SERVAL_NOINLINE_NOCLONE void vec_xor_1src_up_to_3dst(const uint8_t* sp,
                                           uint8_t* b0, uint8_t* b1, uint8_t* b2,
                                           size_t n) noexcept {
    if (b0 == nullptr && b1 == nullptr && b2 == nullptr) return;
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
    size_t off = 0u;
    for (; off + W <= n; off += W) {
        V v = Ops::loadu(sp + off);
#if defined(SERVAL_AVX128_NOVEC_LOOP)
        nibble_vec_fence(v);
#endif
        if (b0 != nullptr) Ops::storeu(b0 + off, Ops::vxor(Ops::loadu(b0 + off), v));
        if (b1 != nullptr) Ops::storeu(b1 + off, Ops::vxor(Ops::loadu(b1 + off), v));
        if (b2 != nullptr) Ops::storeu(b2 + off, Ops::vxor(Ops::loadu(b2 + off), v));
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < n) {
            if (n >= W) {
                using MaskT = decltype(Ops::tail_mask(0u));
                const size_t to = n - W;
                const MaskT mk_hi = static_cast<MaskT>(~((UINT64_C(1) << (W - (n - off))) - 1ULL));
                const V v = Ops::maskz_loadu(mk_hi, sp + to);
                if (b0 != nullptr) Ops::storeu(b0 + to, Ops::vxor(Ops::loadu(b0 + to), v));
                if (b1 != nullptr) Ops::storeu(b1 + to, Ops::vxor(Ops::loadu(b1 + to), v));
                if (b2 != nullptr) Ops::storeu(b2 + to, Ops::vxor(Ops::loadu(b2 + to), v));
                return;
            }
            const auto mk = Ops::tail_mask(n - off);
            const V v = Ops::maskz_loadu(mk, sp + off);
            if (b0 != nullptr) Ops::mask_storeu(b0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, b0 + off), v));
            if (b1 != nullptr) Ops::mask_storeu(b1 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, b1 + off), v));
            if (b2 != nullptr) Ops::mask_storeu(b2 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, b2 + off), v));
            return;
        }
    }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#elif defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; off < n; ++off) {
        const uint8_t sv = sp[off];
        if (b0 != nullptr) b0[off] ^= sv;
        if (b1 != nullptr) b1[off] ^= sv;
        if (b2 != nullptr) b2[off] ^= sv;
    }
}

template <typename Ops>
static SERVAL_NOINLINE void impl_stream_v3_patch_cache_batch(uint8_t* crt_base,
                                                             uint8_t* mom_base,
                                                             const uint8_t* const* srcs,
                                                             const uint16_t* slot0s,
                                                             const uint16_t* slot1s,
                                                             const uint16_t* slot2s,
                                                             const uint16_t* ypows4_flat,
                                                             uint32_t cnt,
                                                             size_t coded_bytes) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    if (SERVAL_UNLIKELY(mom_base == nullptr)) {
        if (crt_base == nullptr) return;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t *s0f = slot0s, *s1f = slot1s, *s2f = slot2s;
            asm("" : "+r"(i), "+r"(s0f), "+r"(s1f), "+r"(s2f));
            uint8_t* const b0 = (s0f && s0f[i] != 0xFFFFu) ? (crt_base + static_cast<size_t>(s0f[i]) * coded_bytes) : nullptr;
            uint8_t* const b1 = (s1f && s1f[i] != 0xFFFFu) ? (crt_base + static_cast<size_t>(s1f[i]) * coded_bytes) : nullptr;
            uint8_t* const b2 = (s2f && s2f[i] != 0xFFFFu) ? (crt_base + static_cast<size_t>(s2f[i]) * coded_bytes) : nullptr;
            vec_xor_1src_up_to_3dst<Ops>(srcs[i], b0, b1, b2, coded_bytes);
        }
        return;
    }
    const uint16_t dummy_wm[4] = {0u, 0u, 0u, 0u};
    for (uint32_t i0 = 0u; i0 < cnt; i0 += 64u) {
        const uint16_t* s0p = slot0s ? (slot0s + i0) : nullptr;
        const uint16_t* s1p = slot1s ? (slot1s + i0) : nullptr;
        const uint16_t* s2p = slot2s ? (slot2s + i0) : nullptr;
        asm("" : "+r"(s0p), "+r"(s1p), "+r"(s2p));
        const uint32_t sub = (cnt - i0 > 64u) ? 64u : (cnt - i0);
        impl_stream_v3_eval_cache<Ops>(
            nullptr, nullptr, crt_base, nullptr, nullptr, 0u, mom_base, dummy_wm,
            srcs + i0,
            s0p, s1p, s2p,
            ypows4_flat + 4u * i0, sub, coded_bytes, false);
    }
}

// ============================================================================
// 9. Direct In-Register Planar GF(2^32) 1-Dst Dot & 1-Src Fan-Out (ZERO stack buffers!)
// ============================================================================

template <typename Ops>
static SERVAL_NOINLINE void vec_mul_gf32_neon_pass1(
    uint8_t* dp, size_t dq, const uint8_t* sp, size_t sq, size_t n, const Tw32Entry& tw, bool accumulate) noexcept {
    using V = typename Ops::Vec;
    const size_t dq2 = dq * 2u, dq3 = dq * 3u;
    const size_t sq2 = sq * 2u, sq3 = sq * 3u;
    if constexpr (!Ops::kLargeRegFile) {
        // 16-reg x86 ISAs (AVX2, AVX128, SSSE3): hoist l0 (2 regs + m0f = 3 invariant regs) and stream
        // remaining LUT pairs from L1D-hot kNibble (<= 10/16 regs even on 2-op SSSE3 -> 0/0 spills!).
        const auto l0 = lut_of<Ops>(tw.k[0]);
        for (size_t off = 0u; off + Ops::kW <= n; off += Ops::kW) {
            V p0, p1;
            {
                auto s0 = Ops::split(Ops::loadu(sp + off));
                V m = Ops::mul_split(s0, l0);
                nibble_vec_fence(m);
                const auto s1 = Ops::split(Ops::loadu(sp + sq2 + off));
                s0 = Ops::split_xor(s0, s1);
                p0 = Ops::madd_split(m, s1, lut_streamed_of<Ops>(tw.k[1]));
                nibble_vec_fence2(m, p0);
                p1 = Ops::madd_split(m, s0, lut_streamed_of<Ops>(tw.k[2]));
            }
            nibble_vec_fence2(p0, p1);
            if (accumulate) {
                Ops::storeu(dp + dq + off, Ops::vxor(Ops::loadu(dp + dq + off), p0));
                Ops::storeu(dp + dq3 + off, Ops::vxor(Ops::loadu(dp + dq3 + off), p1));
            } else {
                Ops::storeu(dp + dq + off, p0);
                Ops::storeu(dp + dq3 + off, p1);
            }
            {
                auto s2 = Ops::split(Ops::loadu(sp + sq + off));
                V m = Ops::mul_split(s2, lut_streamed_of<Ops>(tw.k[3]));
                nibble_vec_fence(m);
                const auto s3 = Ops::split(Ops::loadu(sp + sq3 + off));
                s2 = Ops::split_xor(s2, s3);
                const V q0 = Ops::madd_split(m, s3, lut_streamed_of<Ops>(tw.k[4]));
                Ops::storeu(dp + off, accumulate ? Ops::vxor3(Ops::loadu(dp + off), p0, q0) : Ops::vxor(p0, q0));
                nibble_vec_fence2(m, p1);
                const V q1 = Ops::madd_split(m, s2, lut_streamed_of<Ops>(tw.k[5]));
                Ops::storeu(dp + dq2 + off, accumulate ? Ops::vxor3(Ops::loadu(dp + dq2 + off), p1, q1) : Ops::vxor(p1, q1));
            }
        }
        return;
    }
    // ARM64 NEON / SSSE3 Pass 1 (NEON: 32 Q regs -> 0 spills; SSSE3: 16 XMM regs untouched).
    const auto l0 = lut_of<Ops>(tw.k[0]);
    const auto l1 = lut_of<Ops>(tw.k[1]);
    const auto l2 = lut_of<Ops>(tw.k[2]);
    const auto l3 = lut_of<Ops>(tw.k[3]);
    const auto l4 = lut_of<Ops>(tw.k[4]);
    const auto l5 = lut_of<Ops>(tw.k[5]);
    for (size_t off = 0u; off + Ops::kW <= n; off += Ops::kW) {
        V p0, p1;
        {
            const auto s0 = Ops::split(Ops::loadu(sp + off));
            const auto s1 = Ops::split(Ops::loadu(sp + sq2 + off));
            const V m = Ops::mul_split(s0, l0);
            p0 = Ops::madd_split(m, s1, l1);
            p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), l2);
        }
        V q0, q1;
        {
            const auto s2 = Ops::split(Ops::loadu(sp + sq + off));
            const auto s3 = Ops::split(Ops::loadu(sp + sq3 + off));
            const V m = Ops::mul_split(s2, l3);
            q0 = Ops::madd_split(m, s3, l4);
            q1 = Ops::madd_split(m, Ops::split_xor(s2, s3), l5);
        }
        if (accumulate) {
            Ops::storeu(dp + off, Ops::vxor3(Ops::loadu(dp + off), p0, q0));
            Ops::storeu(dp + dq2 + off, Ops::vxor3(Ops::loadu(dp + dq2 + off), p1, q1));
            Ops::storeu(dp + dq + off, Ops::vxor(Ops::loadu(dp + dq + off), p0));
            Ops::storeu(dp + dq3 + off, Ops::vxor(Ops::loadu(dp + dq3 + off), p1));
        } else {
            Ops::storeu(dp + off, Ops::vxor(p0, q0));
            Ops::storeu(dp + dq2 + off, Ops::vxor(p1, q1));
            Ops::storeu(dp + dq + off, p0);
            Ops::storeu(dp + dq3 + off, p1);
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE void vec_mul_gf32_neon_pass2(
    uint8_t* dp, size_t dq, const uint8_t* sp, size_t sq, size_t n, const Tw32Entry& tw) noexcept {
    using V = typename Ops::Vec;
    const size_t dq3 = dq * 3u;
    const size_t sq2 = sq * 2u, sq3 = sq * 3u;
    if constexpr (!Ops::kLargeRegFile) {
        const auto l6 = lut_of<Ops>(tw.k[6]);
        for (size_t off = 0u; off + Ops::kW <= n; off += Ops::kW) {
            auto su0 = Ops::split(Ops::vxor(Ops::loadu(sp + off), Ops::loadu(sp + sq + off)));
            V m = Ops::mul_split(su0, l6);
            nibble_vec_fence(m);
            const auto su1 = Ops::split(Ops::vxor(Ops::loadu(sp + sq2 + off), Ops::loadu(sp + sq3 + off)));
            su0 = Ops::split_xor(su0, su1);
            const V r0 = Ops::madd_split(m, su1, lut_streamed_of<Ops>(tw.k[7]));
            Ops::storeu(dp + dq + off, Ops::vxor(Ops::loadu(dp + dq + off), r0));
            nibble_vec_fence(m);
            const V r1 = Ops::madd_split(m, su0, lut_streamed_of<Ops>(tw.k[8]));
            Ops::storeu(dp + dq3 + off, Ops::vxor(Ops::loadu(dp + dq3 + off), r1));
        }
        return;
    }
    // ARM64 NEON Pass 2 (3 LUT pairs = 6 Q regs, <= 15 live Q regs -> 0 Q-register spills on Clang & GCC).
    const auto l6 = lut_of<Ops>(tw.k[6]);
    const auto l7 = lut_of<Ops>(tw.k[7]);
    const auto l8 = lut_of<Ops>(tw.k[8]);
    for (size_t off = 0u; off + Ops::kW <= n; off += Ops::kW) {
        const auto su0 = Ops::split(Ops::vxor(Ops::loadu(sp + off), Ops::loadu(sp + sq + off)));
        const auto su1 = Ops::split(Ops::vxor(Ops::loadu(sp + sq2 + off), Ops::loadu(sp + sq3 + off)));
        const V m = Ops::mul_split(su0, l6);
        const V r0 = Ops::madd_split(m, su1, l7);
        const V r1 = Ops::madd_split(m, Ops::split_xor(su0, su1), l8);
        Ops::storeu(dp + dq + off, Ops::vxor(Ops::loadu(dp + dq + off), r0));
        Ops::storeu(dp + dq3 + off, Ops::vxor(Ops::loadu(dp + dq3 + off), r1));
    }
}

template <typename Ops>
static SERVAL_NOINLINE void vec_mul_gf32_hoisted_range(
    uint8_t* dp, const uint8_t* sp, size_t q, size_t n, const Tw32Entry& tw, bool accumulate) noexcept {
    // 32-reg ISAs:
    //   - AVX-512 (kHasMaskedTail): hoist all 9 LUT pairs (18 ZMM regs) ONCE per src/dst,
    //     100% alias-safe (dp == sp), guard-page-safe __mmask64 tail (0 scalar bytes).
    //   - ARM64 NEON (!kHasMaskedTail): split 9 LUT pairs into 6+3 two-pass L1-slab sweeps
    //     (PUB-P2-1) for 0 Q-register spills on both Clang-18/20 and GCC-13.
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    if constexpr (!Ops::kHasMaskedTail) {
        const size_t vec_n = n & ~(Ops::kW - 1u);
        if (vec_n > 0u) {
            if (dp != sp) {
                vec_mul_gf32_neon_pass1<Ops>(dp, q, sp, q, vec_n, tw, accumulate);
                vec_mul_gf32_neon_pass2<Ops>(dp, q, sp, q, vec_n, tw);
            } else {
                static constexpr size_t kTile = 256u;
                alignas(16) uint8_t tmp[4u * kTile];
                uint8_t* tmp_p = tmp;
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(tmp_p));
#endif
                for (size_t off = 0u; off < vec_n; off += kTile) {
                    const size_t chunk = (vec_n - off > kTile) ? kTile : (vec_n - off);
                    vec_mul_gf32_neon_pass1<Ops>(tmp_p, kTile, sp + off, q, chunk, tw, false);
                    vec_mul_gf32_neon_pass2<Ops>(tmp_p, kTile, sp + off, q, chunk, tw);
                    for (uint32_t pl = 0u; pl < 4u; ++pl) {
                        asm("" : "+r"(pl));
                        if (accumulate) vec_xor_range<Ops>(dp + q * pl + off, tmp_p + pl * kTile, chunk);
                        else vec_copy_range<Ops>(dp + q * pl + off, tmp_p + pl * kTile, chunk);
                    }
                }
            }
        }
        for (size_t off = vec_n; off < n; ++off) {
            asm volatile("" : "+r"(off));
            const uint8_t v0 = sp[off], v2 = sp[q + off], v1 = sp[q2 + off], v3 = sp[q3 + off];
            const uint8_t m0 = gf8_mul_rt(v0, tw.k[0]);
            const uint8_t p0 = static_cast<uint8_t>(m0 ^ gf8_mul_rt(v1, tw.k[1]));
            const uint8_t p1 = static_cast<uint8_t>(m0 ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tw.k[2]));
            const uint8_t m1 = gf8_mul_rt(v2, tw.k[3]);
            const uint8_t q0 = static_cast<uint8_t>(m1 ^ gf8_mul_rt(v3, tw.k[4]));
            const uint8_t q1 = static_cast<uint8_t>(m1 ^ gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tw.k[5]));
            const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2);
            const uint8_t u1 = static_cast<uint8_t>(v1 ^ v3);
            const uint8_t m2 = gf8_mul_rt(u0, tw.k[6]);
            const uint8_t r0 = static_cast<uint8_t>(m2 ^ gf8_mul_rt(u1, tw.k[7]));
            const uint8_t r1 = static_cast<uint8_t>(m2 ^ gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tw.k[8]));
            if (accumulate) {
                dp[off] ^= static_cast<uint8_t>(p0 ^ q0);
                dp[q + off] ^= static_cast<uint8_t>(p0 ^ r0);
                dp[q2 + off] ^= static_cast<uint8_t>(p1 ^ q1);
                dp[q3 + off] ^= static_cast<uint8_t>(p1 ^ r1);
            } else {
                dp[off] = static_cast<uint8_t>(p0 ^ q0);
                dp[q + off] = static_cast<uint8_t>(p0 ^ r0);
                dp[q2 + off] = static_cast<uint8_t>(p1 ^ q1);
                dp[q3 + off] = static_cast<uint8_t>(p1 ^ r1);
            }
        }
        return;
    } else {
    using V = typename Ops::Vec;
    const auto l0 = lut_of<Ops>(tw.k[0]);
    const auto l1 = lut_of<Ops>(tw.k[1]);
    const auto l2 = lut_of<Ops>(tw.k[2]);
    const auto l3 = lut_of<Ops>(tw.k[3]);
    const auto l4 = lut_of<Ops>(tw.k[4]);
    const auto l5 = lut_of<Ops>(tw.k[5]);
    const auto l6 = lut_of<Ops>(tw.k[6]);
    const auto l7 = lut_of<Ops>(tw.k[7]);
    const auto l8 = lut_of<Ops>(tw.k[8]);

    size_t off = 0u;
    for (; off + Ops::kW <= n; off += Ops::kW) {
        V u0 = Ops::loadu(sp + off);
        V u1 = Ops::loadu(sp + q2 + off);
        V p0, p1;
        {
            const auto s0 = Ops::split(u0);
            const auto s1 = Ops::split(u1);
            const V m = Ops::mul_split(s0, l0);
            p0 = Ops::madd_split(m, s1, l1);
            p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), l2);
        }
        nibble_vec_fence2(p0, p1);
        {
            const V v2 = Ops::loadu(sp + q + off);
            u0 = Ops::vxor(u0, v2);
            const auto s2 = Ops::split(v2);
            const V v3 = Ops::loadu(sp + q3 + off);
            u1 = Ops::vxor(u1, v3);
            const auto s3 = Ops::split(v3);
            const V m = Ops::mul_split(s2, l3);
            const V q0 = Ops::madd_split(m, s3, l4);
            Ops::storeu(dp + off, accumulate ? Ops::vxor3(Ops::loadu(dp + off), p0, q0) : Ops::vxor(p0, q0));
            const V q1 = Ops::madd_split(m, Ops::split_xor(s2, s3), l5);
            Ops::storeu(dp + q2 + off, accumulate ? Ops::vxor3(Ops::loadu(dp + q2 + off), p1, q1) : Ops::vxor(p1, q1));
        }
        nibble_vec_fence2(u0, u1);
        {
            const auto su0 = Ops::split(u0);
            const auto su1 = Ops::split(u1);
            const V m = Ops::mul_split(su0, l6);
            const V r0 = Ops::madd_split(m, su1, l7);
            Ops::storeu(dp + q + off, accumulate ? Ops::vxor3(Ops::loadu(dp + q + off), p0, r0) : Ops::vxor(p0, r0));
            const V r1 = Ops::madd_split(m, Ops::split_xor(su0, su1), l8);
            Ops::storeu(dp + q3 + off, accumulate ? Ops::vxor3(Ops::loadu(dp + q3 + off), p1, r1) : Ops::vxor(p1, r1));
        }
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < n) {
            const auto mk = Ops::tail_mask(n - off);
            V p0, p1;
            {
                const auto s0 = Ops::split(Ops::maskz_loadu(mk, sp + off));
                const auto s1 = Ops::split(Ops::maskz_loadu(mk, sp + q2 + off));
                const V m = Ops::mul_split(s0, lut_streamed_of<Ops>(tw.k[0]));
                p0 = Ops::madd_split(m, s1, lut_streamed_of<Ops>(tw.k[1]));
                p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), lut_streamed_of<Ops>(tw.k[2]));
            }
            V q0, q1;
            {
                const auto s2 = Ops::split(Ops::maskz_loadu(mk, sp + q + off));
                const auto s3 = Ops::split(Ops::maskz_loadu(mk, sp + q3 + off));
                const V m = Ops::mul_split(s2, lut_streamed_of<Ops>(tw.k[3]));
                q0 = Ops::madd_split(m, s3, lut_streamed_of<Ops>(tw.k[4]));
                q1 = Ops::madd_split(m, Ops::split_xor(s2, s3), lut_streamed_of<Ops>(tw.k[5]));
            }
            const V out0 = accumulate ? Ops::vxor3(Ops::maskz_loadu(mk, dp + off), p0, q0) : Ops::vxor(p0, q0);
            const V out1 = accumulate ? Ops::vxor3(Ops::maskz_loadu(mk, dp + q2 + off), p1, q1) : Ops::vxor(p1, q1);
            const V u0 = Ops::vxor(Ops::maskz_loadu(mk, sp + off), Ops::maskz_loadu(mk, sp + q + off));
            const V u1 = Ops::vxor(Ops::maskz_loadu(mk, sp + q2 + off), Ops::maskz_loadu(mk, sp + q3 + off));
            Ops::mask_storeu(dp + off, mk, out0);
            Ops::mask_storeu(dp + q2 + off, mk, out1);
            {
                const auto su0 = Ops::split(u0);
                const auto su1 = Ops::split(u1);
                const V m = Ops::mul_split(su0, lut_streamed_of<Ops>(tw.k[6]));
                const V r0 = Ops::madd_split(m, su1, lut_streamed_of<Ops>(tw.k[7]));
                const V r1 = Ops::madd_split(m, Ops::split_xor(su0, su1), lut_streamed_of<Ops>(tw.k[8]));
                Ops::mask_storeu(dp + q + off, mk,
                                 accumulate ? Ops::vxor3(Ops::maskz_loadu(mk, dp + q + off), p0, r0) : Ops::vxor(p0, r0));
                Ops::mask_storeu(dp + q3 + off, mk,
                                 accumulate ? Ops::vxor3(Ops::maskz_loadu(mk, dp + q3 + off), p1, r1) : Ops::vxor(p1, r1));
            }
        }
    } else {
        for (; off < n; ++off) {
            const uint8_t v0 = sp[off], v2 = sp[q + off], v1 = sp[q2 + off], v3 = sp[q3 + off];
            const uint8_t m0 = gf8_mul_rt(v0, tw.k[0]);
            const uint8_t p0 = static_cast<uint8_t>(m0 ^ gf8_mul_rt(v1, tw.k[1]));
            const uint8_t p1 = static_cast<uint8_t>(m0 ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tw.k[2]));
            const uint8_t m1 = gf8_mul_rt(v2, tw.k[3]);
            const uint8_t q0 = static_cast<uint8_t>(m1 ^ gf8_mul_rt(v3, tw.k[4]));
            const uint8_t q1 = static_cast<uint8_t>(m1 ^ gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tw.k[5]));
            const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2);
            const uint8_t u1 = static_cast<uint8_t>(v1 ^ v3);
            const uint8_t m2 = gf8_mul_rt(u0, tw.k[6]);
            const uint8_t r0 = static_cast<uint8_t>(m2 ^ gf8_mul_rt(u1, tw.k[7]));
            const uint8_t r1 = static_cast<uint8_t>(m2 ^ gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tw.k[8]));
            if (accumulate) {
                dp[off] ^= static_cast<uint8_t>(p0 ^ q0);
                dp[q + off] ^= static_cast<uint8_t>(p0 ^ r0);
                dp[q2 + off] ^= static_cast<uint8_t>(p1 ^ q1);
                dp[q3 + off] ^= static_cast<uint8_t>(p1 ^ r1);
            } else {
                dp[off] = static_cast<uint8_t>(p0 ^ q0);
                dp[q + off] = static_cast<uint8_t>(p0 ^ r0);
                dp[q2 + off] = static_cast<uint8_t>(p1 ^ q1);
                dp[q3 + off] = static_cast<uint8_t>(p1 ^ r1);
            }
        }
    }
    }
}

template <typename Ops>
static SERVAL_FORCE_INLINE void vec_mul_gf32_c32_slab_impl(uint8_t* dp, const uint8_t* sp,
                                                           size_t q, size_t n, uint32_t c,
                                                           bool accumulate) noexcept {
    if (c == 0u) {
        if (!accumulate) {
            for (uint32_t pl = 0u; pl < 4u; ++pl) { asm("" : "+r"(pl)); vec_zero_range<Ops>(dp + q * pl, n); }
        }
        return;
    }
    if (c == 1u) {
        if (accumulate) {
            for (uint32_t pl = 0u; pl < 4u; ++pl) { asm("" : "+r"(pl)); vec_xor_range<Ops>(dp + q * pl, sp + q * pl, n); }
        } else if (dp != sp) {
            for (uint32_t pl = 0u; pl < 4u; ++pl) { asm("" : "+r"(pl)); vec_copy_range<Ops>(dp + q * pl, sp + q * pl, n); }
        }
        return;
    }
    if ((c >> 8u) == 0u) {
#if defined(__clang__) && (defined(__aarch64__) || defined(_M_ARM64))
        constexpr bool skip_trivial = true;
#else
        constexpr bool skip_trivial = false;
#endif
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t pl = 0u; pl < 4u; ++pl) { asm("" : "+r"(pl)); vec_mul_gf8_range<Ops, skip_trivial>(dp + q * pl, sp + q * pl, c8, n, accumulate); }
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        for (uint32_t pl = 0u; pl < 2u; ++pl) { asm("" : "+r"(pl)); vec_mul_gf16_c16_range<Ops>(dp + q * pl, dp + q * (pl + 2u), sp + q * pl, sp + q * (pl + 2u), c16, n, accumulate); }
        return;
    }
    const Tw32Entry tw = make_tw32_rt(c);
    vec_mul_gf32_hoisted_range<Ops>(dp, sp, q, n, tw, accumulate);
}

template <typename Ops>
static SERVAL_NOINLINE void vec_mul_gf32_c32_slab_noinline(uint8_t* dp, const uint8_t* sp,
                                                           size_t q, size_t n, uint32_t c,
                                                           bool accumulate) noexcept {
    vec_mul_gf32_c32_slab_impl<Ops>(dp, sp, q, n, c, accumulate);
}

template <typename Ops>
static inline void vec_mul_gf32_c32_slab(uint8_t* dp, const uint8_t* sp,
                                         size_t q, size_t n, uint32_t c,
                                         bool accumulate) noexcept {
    vec_mul_gf32_c32_slab_noinline<Ops>(dp, sp, q, n, c, accumulate);
}

template <typename Ops>
static inline void impl_stream_dot_gf32_1dst(uint8_t* dst, const uint8_t* const* srcs,
                                             const uint32_t* coeffs, uint32_t cnt,
                                             size_t coded_bytes, bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    const size_t q = coded_bytes >> 2u;
    if (cnt == 1u) {
        vec_mul_gf32_c32_slab<Ops>(dst, srcs[0], q, q, coeffs[0], accumulate);
        return;
    }

    bool has_dst_alias = false;
    uint32_t dst_c = accumulate ? 1u : 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        asm("" : "+r"(i));
        if (srcs[i] == dst) {
            has_dst_alias = true;
            dst_c ^= coeffs[i];
        }
    }
    if (has_dst_alias) {
        if (dst_c == 0u) {
            accumulate = false;
        } else {
            if (dst_c != 1u) {
                vec_mul_gf32_c32_slab<Ops>(dst, dst, q, q, dst_c, false);
            }
            accumulate = true;
        }
    }

    if constexpr (Ops::kLargeRegFile) {
        // 32-reg ISAs (AVX-512, NEON) for small-cnt large-q slabs: k-outer L1D-slab hoisted-9-LUT sweep.
        static constexpr size_t kSlab = 1024u;
        for (size_t sl = 0u; sl < q; sl += kSlab) {
            const size_t sl_len = (q - sl > kSlab) ? kSlab : (q - sl);
            uint8_t* const dp = dst + sl;
            bool acc_cur = accumulate;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t c = coeffs[i];
                if (c == 0u || srcs[i] == dst) continue;
                vec_mul_gf32_c32_slab<Ops>(dp, srcs[i] + sl, q, sl_len, c, acc_cur);
                acc_cur = true;
            }
            if (!acc_cur) {
                vec_zero_range<Ops>(dp, sl_len);
                vec_zero_range<Ops>(dp + q, sl_len);
                vec_zero_range<Ops>(dp + q * 2u, sl_len);
                vec_zero_range<Ops>(dp + q * 3u, sl_len);
            }
        }
        return;
    }

    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    using V = typename Ops::Vec;

    // Pre-expand up to 8 twiddles (all R4/M2 moment dots have cnt <= 6; chunk larger cnt cleanly).
    for (uint32_t i0 = 0u; i0 < cnt; i0 += 8u) {
        const uint32_t n_sub = (cnt - i0 > 8u) ? 8u : (cnt - i0);
        const bool acc_sub = accumulate || (i0 > 0u);
        Tw32Entry tws[8];
        bool nonzero[8];
        for (uint32_t k = 0u; k < n_sub; ++k) {
            const uint32_t c = (srcs[i0 + k] == dst) ? 0u : coeffs[i0 + k];
            nonzero[k] = (c != 0u);
            if (c != 0u) tws[k] = make_tw32_rt(c);
        }

        size_t off = 0u;
        for (; off + Ops::kW <= q; off += Ops::kW) {
            V y0 = acc_sub ? Ops::loadu(dst + off) : Ops::zero();
            V y2 = acc_sub ? Ops::loadu(dst + q + off) : Ops::zero();
            V y1 = acc_sub ? Ops::loadu(dst + q2 + off) : Ops::zero();
            V y3 = acc_sub ? Ops::loadu(dst + q3 + off) : Ops::zero();
            for (uint32_t k = 0u; k < n_sub; ++k) {
                if (!nonzero[k]) continue;
                const uint8_t* const sp = srcs[i0 + k] + off;
                const Tw32Entry& tw = tws[k];
                if constexpr (!Ops::kLargeRegFile) {
                    gf32_mac_acc4_strided_narrow<Ops>(y0, y1, y2, y3, sp, q, q2, q3, tw);
                } else {
                    const V v0 = Ops::loadu(sp);
                    const V v2 = Ops::loadu(sp + q);
                    const V v1 = Ops::loadu(sp + q2);
                    const V v3 = Ops::loadu(sp + q3);
                    {
                        const auto s0 = Ops::split(v0);
                        const auto s1 = Ops::split(v1);
                        const V m = Ops::mul_split(s0, lut_streamed_of<Ops>(tw.k[0]));
                        const V p0 = Ops::madd_split(m, s1, lut_streamed_of<Ops>(tw.k[1]));
                        y0 = Ops::vxor(y0, p0);
                        y2 = Ops::vxor(y2, p0);
                        const V p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), lut_streamed_of<Ops>(tw.k[2]));
                        y1 = Ops::vxor(y1, p1);
                        y3 = Ops::vxor(y3, p1);
                    }
                    {
                        const auto s2 = Ops::split(v2);
                        const auto s3 = Ops::split(v3);
                        const V m = Ops::mul_split(s2, lut_streamed_of<Ops>(tw.k[3]));
                        y0 = Ops::madd_split(Ops::vxor(y0, m), s3, lut_streamed_of<Ops>(tw.k[4]));
                        y1 = Ops::madd_split(Ops::vxor(y1, m), Ops::split_xor(s2, s3), lut_streamed_of<Ops>(tw.k[5]));
                    }
                    {
                        const auto u0 = Ops::split(Ops::vxor(v0, v2));
                        const auto u1 = Ops::split(Ops::vxor(v1, v3));
                        const V m = Ops::mul_split(u0, lut_streamed_of<Ops>(tw.k[6]));
                        y2 = Ops::madd_split(Ops::vxor(y2, m), u1, lut_streamed_of<Ops>(tw.k[7]));
                        y3 = Ops::madd_split(Ops::vxor(y3, m), Ops::split_xor(u0, u1), lut_streamed_of<Ops>(tw.k[8]));
                    }
                }
            }
            Ops::storeu(dst + off, y0);
            Ops::storeu(dst + q + off, y2);
            Ops::storeu(dst + q2 + off, y1);
            Ops::storeu(dst + q3 + off, y3);
        }

        if constexpr (Ops::kHasMaskedTail) {
            if (off < q) {
                const auto mk = Ops::tail_mask(q - off);
                V y0 = acc_sub ? Ops::maskz_loadu(mk, dst + off) : Ops::zero();
                V y2 = acc_sub ? Ops::maskz_loadu(mk, dst + q + off) : Ops::zero();
                V y1 = acc_sub ? Ops::maskz_loadu(mk, dst + q2 + off) : Ops::zero();
                V y3 = acc_sub ? Ops::maskz_loadu(mk, dst + q3 + off) : Ops::zero();
                for (uint32_t k = 0u; k < n_sub; ++k) {
                    if (!nonzero[k]) continue;
                    const uint8_t* const sp = srcs[i0 + k] + off;
                    const Tw32Entry& tw = tws[k];
                    const V v0 = Ops::maskz_loadu(mk, sp);
                    const V v2 = Ops::maskz_loadu(mk, sp + q);
                    const V v1 = Ops::maskz_loadu(mk, sp + q2);
                    const V v3 = Ops::maskz_loadu(mk, sp + q3);
                    {
                        const auto s0 = Ops::split(v0);
                        const auto s1 = Ops::split(v1);
                        const V m = Ops::mul_split(s0, lut_streamed_of<Ops>(tw.k[0]));
                        const V p0 = Ops::madd_split(m, s1, lut_streamed_of<Ops>(tw.k[1]));
                        y0 = Ops::vxor(y0, p0);
                        y2 = Ops::vxor(y2, p0);
                        const V p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), lut_streamed_of<Ops>(tw.k[2]));
                        y1 = Ops::vxor(y1, p1);
                        y3 = Ops::vxor(y3, p1);
                    }
                    {
                        const auto s2 = Ops::split(v2);
                        const auto s3 = Ops::split(v3);
                        const V m = Ops::mul_split(s2, lut_streamed_of<Ops>(tw.k[3]));
                        y0 = Ops::madd_split(Ops::vxor(y0, m), s3, lut_streamed_of<Ops>(tw.k[4]));
                        y1 = Ops::madd_split(Ops::vxor(y1, m), Ops::split_xor(s2, s3), lut_streamed_of<Ops>(tw.k[5]));
                    }
                    {
                        const auto u0 = Ops::split(Ops::vxor(v0, v2));
                        const auto u1 = Ops::split(Ops::vxor(v1, v3));
                        const V m = Ops::mul_split(u0, lut_streamed_of<Ops>(tw.k[6]));
                        y2 = Ops::madd_split(Ops::vxor(y2, m), u1, lut_streamed_of<Ops>(tw.k[7]));
                        y3 = Ops::madd_split(Ops::vxor(y3, m), Ops::split_xor(u0, u1), lut_streamed_of<Ops>(tw.k[8]));
                    }
                }
                Ops::mask_storeu(dst + off, mk, y0);
                Ops::mask_storeu(dst + q + off, mk, y2);
                Ops::mask_storeu(dst + q2 + off, mk, y1);
                Ops::mask_storeu(dst + q3 + off, mk, y3);
                off = q;
            }
        }

        for (; off < q; ++off) {
            uint8_t p0 = 0u, p1 = 0u, q0 = 0u, q1 = 0u, r0 = 0u, r1 = 0u;
            for (uint32_t k = 0u; k < n_sub; ++k) {
                if (!nonzero[k]) continue;
                const uint8_t* const sp = srcs[i0 + k] + off;
                const Tw32Entry& tw = tws[k];
                const uint8_t v0 = sp[0], v2 = sp[q], v1 = sp[q2], v3 = sp[q3];
                const uint8_t m0 = gf8_mul_rt(v0, tw.k[0]);
                p0 ^= static_cast<uint8_t>(m0 ^ gf8_mul_rt(v1, tw.k[1]));
                p1 ^= static_cast<uint8_t>(m0 ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tw.k[2]));
                const uint8_t m1 = gf8_mul_rt(v2, tw.k[3]);
                q0 ^= static_cast<uint8_t>(m1 ^ gf8_mul_rt(v3, tw.k[4]));
                q1 ^= static_cast<uint8_t>(m1 ^ gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tw.k[5]));
                const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2);
                const uint8_t u1 = static_cast<uint8_t>(v1 ^ v3);
                const uint8_t m2 = gf8_mul_rt(u0, tw.k[6]);
                r0 ^= static_cast<uint8_t>(m2 ^ gf8_mul_rt(u1, tw.k[7]));
                r1 ^= static_cast<uint8_t>(m2 ^ gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tw.k[8]));
            }
            if (acc_sub) {
                dst[off] ^= static_cast<uint8_t>(p0 ^ q0);
                dst[q + off] ^= static_cast<uint8_t>(p0 ^ r0);
                dst[q2 + off] ^= static_cast<uint8_t>(p1 ^ q1);
                dst[q3 + off] ^= static_cast<uint8_t>(p1 ^ r1);
            } else {
                dst[off] = static_cast<uint8_t>(p0 ^ q0);
                dst[q + off] = static_cast<uint8_t>(p0 ^ r0);
                dst[q2 + off] = static_cast<uint8_t>(p1 ^ q1);
                dst[q3 + off] = static_cast<uint8_t>(p1 ^ r1);
            }
        }
    }
}

template <typename Ops>
static inline void vec_mul_gf32_c32_slab_mul_add(uint8_t* dp, const uint8_t* sp,
                                                 size_t q, size_t n, uint32_t c,
                                                 bool accumulate) noexcept {
    if constexpr (Ops::kLargeRegFile) {
        vec_mul_gf32_c32_slab_impl<Ops>(dp, sp, q, n, c, accumulate);
    } else {
        vec_mul_gf32_c32_slab_noinline<Ops>(dp, sp, q, n, c, accumulate);
    }
}

template <typename Ops>
static inline void impl_stream_mul_add_gf32_1src(uint8_t* const* dsts, uint32_t cnt,
                                                 const uint8_t* src, const uint32_t* coeffs,
                                                 size_t coded_bytes, bool accumulate) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t q = coded_bytes >> 2u;

    if constexpr (Ops::kLargeRegFile) {
        // 32-reg ISAs (AVX-512, NEON): k-outer L1D-slab hoisted-9-LUT sweep (1x LUT load/dst,
        // 1x sequential dst stream, L1D-hot src, subfield fastpaths, guard-page-safe __mmask64 tail!).
        static constexpr size_t kSlab = 1024u;
        for (size_t sl = 0u; sl < q; sl += kSlab) {
            const size_t sl_len = (q - sl > kSlab) ? kSlab : (q - sl);
            const uint8_t* const sp = src + sl;
            for (uint32_t k = 0u; k < cnt; ++k) {
                if (k + 1u < cnt) {
                    Ops::prefetch_r(dsts[k + 1u] + sl);
                }
                vec_mul_gf32_c32_slab_mul_add<Ops>(dsts[k] + sl, sp, q, sl_len, coeffs[k], accumulate);
            }
        }
        return;
    }

    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    using V = typename Ops::Vec;

    for (uint32_t i0 = 0u; i0 < cnt; i0 += 16u) {
        const uint32_t n_sub = (cnt - i0 > 16u) ? 16u : (cnt - i0);
        Tw32Entry tws[16];
        bool nonzero[16];
        for (uint32_t k = 0u; k < n_sub; ++k) {
            const uint32_t c = coeffs[i0 + k];
            nonzero[k] = (c != 0u);
            if (c != 0u) tws[k] = make_tw32_rt(c);
        }

        size_t off = 0u;
        // 16-reg ISAs (AVX2, SSSE3): load L1D-hot source planes fresh per Karatsuba phase
        // instead of pinning v0..v3 across k (13/16 regs -> eliminates all 36/37 spills!).
        for (; off + Ops::kW <= q; off += Ops::kW) {
            for (uint32_t k = 0u; k < n_sub; ++k) {
                const uint8_t* sp = src + off;
                uint8_t* const dp = dsts[i0 + k] + off;
                if (!nonzero[k]) {
                    if (!accumulate) {
                        const V z = Ops::zero();
                        Ops::storeu(dp, z);
                        Ops::storeu(dp + q, z);
                        Ops::storeu(dp + q2, z);
                        Ops::storeu(dp + q3, z);
                    }
                    continue;
                }
                const Tw32Entry& tw = tws[k];
                V y0 = accumulate ? Ops::loadu(dp) : Ops::zero();
                V y2 = accumulate ? Ops::loadu(dp + q) : Ops::zero();
                V y1 = accumulate ? Ops::loadu(dp + q2) : Ops::zero();
                V y3 = accumulate ? Ops::loadu(dp + q3) : Ops::zero();
                gf32_mac_acc4_strided_narrow<Ops>(y0, y1, y2, y3, sp, q, q2, q3, tw);
                Ops::storeu(dp, y0);
                Ops::storeu(dp + q, y2);
                Ops::storeu(dp + q2, y1);
                Ops::storeu(dp + q3, y3);
            }
        }

        for (; off < q; ++off) {
            const uint8_t* const sp = src + off;
            const uint8_t v0 = sp[0], v2 = sp[q], v1 = sp[q2], v3 = sp[q3];
            const uint8_t v01 = static_cast<uint8_t>(v0 ^ v1);
            const uint8_t v23 = static_cast<uint8_t>(v2 ^ v3);
            const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2);
            const uint8_t u1 = static_cast<uint8_t>(v1 ^ v3);
            const uint8_t u01 = static_cast<uint8_t>(u0 ^ u1);
            for (uint32_t k = 0u; k < n_sub; ++k) {
                uint8_t* const dp = dsts[i0 + k] + off;
                if (!nonzero[k]) {
                    if (!accumulate) {
                        dp[0] = 0u; dp[q] = 0u; dp[q2] = 0u; dp[q3] = 0u;
                    }
                    continue;
                }
                const Tw32Entry& tw = tws[k];
                const uint8_t ma = gf8_mul_rt(v0, tw.k[0]);
                const uint8_t p0 = static_cast<uint8_t>(ma ^ gf8_mul_rt(v1, tw.k[1]));
                const uint8_t p1 = static_cast<uint8_t>(ma ^ gf8_mul_rt(v01, tw.k[2]));
                const uint8_t mb = gf8_mul_rt(v2, tw.k[3]);
                const uint8_t q0 = static_cast<uint8_t>(mb ^ gf8_mul_rt(v3, tw.k[4]));
                const uint8_t q1 = static_cast<uint8_t>(mb ^ gf8_mul_rt(v23, tw.k[5]));
                const uint8_t mc = gf8_mul_rt(u0, tw.k[6]);
                const uint8_t r0 = static_cast<uint8_t>(mc ^ gf8_mul_rt(u1, tw.k[7]));
                const uint8_t r1 = static_cast<uint8_t>(mc ^ gf8_mul_rt(u01, tw.k[8]));
                if (accumulate) {
                    dp[0] ^= static_cast<uint8_t>(p0 ^ q0);
                    dp[q] ^= static_cast<uint8_t>(p0 ^ r0);
                    dp[q2] ^= static_cast<uint8_t>(p1 ^ q1);
                    dp[q3] ^= static_cast<uint8_t>(p1 ^ r1);
                } else {
                    dp[0] = static_cast<uint8_t>(p0 ^ q0);
                    dp[q] = static_cast<uint8_t>(p0 ^ r0);
                    dp[q2] = static_cast<uint8_t>(p1 ^ q1);
                    dp[q3] = static_cast<uint8_t>(p1 ^ r1);
                }
            }
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE void sub16_partial_half_noinline(
    uint8_t* acc02_dst, uint8_t* acc13_dst,
    const uint8_t* sp, size_t rem, uint8_t a0, uint8_t a1) noexcept {
    using V = typename Ops::Vec;
    static constexpr size_t W = Ops::kW;
    alignas(64) uint8_t pad[2u * W];
    uint8_t* pp = pad;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(pp) : : "memory");
#endif
    vec_zero_range<Ops>(pp, 2u * W);
    vec_copy_range<Ops>(pp, sp, rem);
    V u02, w13;
    Ops::deinterleave_u02_w13_pair(pp, u02, w13);
    const auto su = Ops::split(u02);
    const V m = Ops::mul_split(su, lut_of<Ops>(a0));
    const auto sw = Ops::split(w13);
    const V p02 = Ops::madd_split(m, sw, lut_of<Ops>(kNibble.a20[a1]));
    const V p13 = Ops::madd_split(m, Ops::split_xor(su, sw), lut_of<Ops>(static_cast<uint8_t>(a0 ^ a1)));
    Ops::storeu(acc02_dst, Ops::vxor(Ops::loadu(acc02_dst), p02));
    Ops::storeu(acc13_dst, Ops::vxor(Ops::loadu(acc13_dst), p13));
}

template <typename Ops>
static SERVAL_NOINLINE void impl_stream_uep_gf8_to_gf16sub32_16reg(
    uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8,
    const uint32_t* coeffs, uint32_t cnt, size_t dst_plane_stride,
    size_t dst_qwire, bool accumulate) noexcept {
    using V = typename Ops::Vec;
    static constexpr size_t W = Ops::kW;
    static constexpr size_t kHalfSpan = 2u * W;
    static constexpr size_t kFullSpan = 4u * W;
    const size_t ps = dst_plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;

    static constexpr size_t kMaxBlocks = 16u;
    static constexpr size_t kSlabQ = kMaxBlocks * W;
    alignas(64) uint8_t acc02[2u * kSlabQ];
    alignas(64) uint8_t acc13[2u * kSlabQ];

    for (size_t q_base = 0u; q_base < dst_qwire; q_base += kSlabQ) {
        const size_t q_len = (dst_qwire - q_base > kSlabQ) ? kSlabQ : (dst_qwire - q_base);
        const size_t n_blocks = (q_len + W - 1u) / W;
        const size_t n_halves = 2u * n_blocks;
        const size_t s_base = q_base << 2u;
        const size_t max_s = n_halves * kHalfSpan;

        uint8_t* p_acc02 = acc02;
        uint8_t* p_acc13 = acc13;
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(p_acc02), "+r"(p_acc13) : : "memory");
#endif
        vec_zero_range<Ops>(p_acc02, n_halves * W);
        vec_zero_range<Ops>(p_acc13, n_halves * W);

        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t c = coeffs[i];
            const size_t qs = src_qsimd8[i];
            if (c == 0u || qs <= s_base) continue;
            const size_t rem_total = qs - s_base;
            const size_t avail = (rem_total < max_s) ? rem_total : max_s;
            const uint8_t a0 = static_cast<uint8_t>(c & 0xFFu);
            const uint8_t a1 = static_cast<uint8_t>((c >> 8u) & 0xFFu);
            const uint8_t* const sp_base = srcs[i] + s_base;

            size_t h_off = 0u;
            {
                const auto l0 = lut_of<Ops>(a0);
                const auto l1 = lut_of<Ops>(kNibble.a20[a1]);
                const auto l2 = lut_of<Ops>(static_cast<uint8_t>(a0 ^ a1));
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#endif
                for (; h_off + kHalfSpan <= avail; h_off += kHalfSpan) {
                    const size_t a_off = h_off >> 1u;
                    V u02, w13;
                    Ops::deinterleave_u02_w13_pair(sp_base + h_off, u02, w13);
                    const auto su = Ops::split(u02);
                    V m = Ops::mul_split(su, l0);
                    nibble_vec_fence(m);
                    const auto sw = Ops::split(w13);
                    const V p02 = Ops::madd_split(m, sw, l1);
                    Ops::storeu(p_acc02 + a_off, Ops::vxor(Ops::loadu(p_acc02 + a_off), p02));
                    nibble_vec_fence(m);
                    const V p13 = Ops::madd_split(m, Ops::split_xor(su, sw), l2);
                    Ops::storeu(p_acc13 + a_off, Ops::vxor(Ops::loadu(p_acc13 + a_off), p13));
                }
            }
            if (SERVAL_UNLIKELY(h_off < avail)) {
                sub16_partial_half_noinline<Ops>(
                    p_acc02 + (h_off >> 1u), p_acc13 + (h_off >> 1u),
                    sp_base + h_off, avail - h_off, a0, a1);
            }
        }

        for (size_t b = 0u; b < n_blocks; ++b) {
            const size_t local_q = b * W;
            const size_t p_off = q_base + local_q;
            const size_t a_off = b * (2u * W);
            V y0, y2, y1, y3;
            Ops::unscramble_02(Ops::loadu(p_acc02 + a_off), Ops::loadu(p_acc02 + a_off + W), y0, y2);
            Ops::unscramble_02(Ops::loadu(p_acc13 + a_off), Ops::loadu(p_acc13 + a_off + W), y1, y3);
            if (SERVAL_LIKELY(local_q + W <= q_len)) {
                if (accumulate) {
                    y0 = Ops::vxor(y0, Ops::loadu(dst + p_off));
                    y2 = Ops::vxor(y2, Ops::loadu(dst + ps + p_off));
                    y1 = Ops::vxor(y1, Ops::loadu(dst + ps2 + p_off));
                    y3 = Ops::vxor(y3, Ops::loadu(dst + ps3 + p_off));
                }
                Ops::storeu(dst + p_off, y0);
                Ops::storeu(dst + ps + p_off, y2);
                Ops::storeu(dst + ps2 + p_off, y1);
                Ops::storeu(dst + ps3 + p_off, y3);
            } else {
                const size_t rem_q = q_len - local_q;
                alignas(64) uint8_t td[kFullSpan];
                uint8_t* tdp = td;
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(tdp) : : "memory");
#endif
                Ops::storeu(tdp + 0u * W, y0);
                Ops::storeu(tdp + 1u * W, y2);
                Ops::storeu(tdp + 2u * W, y1);
                Ops::storeu(tdp + 3u * W, y3);
                if (accumulate) {
                    vec_xor_range<Ops>(dst + p_off, tdp + 0u * W, rem_q);
                    vec_xor_range<Ops>(dst + ps + p_off, tdp + 1u * W, rem_q);
                    vec_xor_range<Ops>(dst + ps2 + p_off, tdp + 2u * W, rem_q);
                    vec_xor_range<Ops>(dst + ps3 + p_off, tdp + 3u * W, rem_q);
                } else {
                    vec_copy_range<Ops>(dst + p_off, tdp + 0u * W, rem_q);
                    vec_copy_range<Ops>(dst + ps + p_off, tdp + 1u * W, rem_q);
                    vec_copy_range<Ops>(dst + ps2 + p_off, tdp + 2u * W, rem_q);
                    vec_copy_range<Ops>(dst + ps3 + p_off, tdp + 3u * W, rem_q);
                }
            }
        }
    }
}

template <typename Ops>
static inline void impl_stream_uep_gf8_to_gf32_dot_1dst(
    uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8,
    const uint32_t* coeffs, uint32_t cnt, size_t dst_plane_stride,
    size_t dst_qwire, bool accumulate) noexcept {
    if (dst_qwire == 0u) return;
    const size_t ps = dst_plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;
    if (cnt == 0u) {
        if (!accumulate) {
            vec_zero_range<Ops>(dst, dst_qwire);
            vec_zero_range<Ops>(dst + ps, dst_qwire);
            vec_zero_range<Ops>(dst + ps2, dst_qwire);
            vec_zero_range<Ops>(dst + ps3, dst_qwire);
        }
        return;
    }

    using V = typename Ops::Vec;
    static constexpr size_t kSrcSpan = 4u * Ops::kW;

    if constexpr (!(Ops::kLargeRegFile && Ops::kHasMaskedTail)) {
        bool entire_sub16 = true;
        for (uint32_t i = 0u; i < cnt; ++i) {
            if ((coeffs[i] >> 16u) != 0u) {
                entire_sub16 = false;
                break;
            }
        }
        if (entire_sub16) {
            impl_stream_uep_gf8_to_gf16sub32_16reg<Ops>(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
        }
        // 16-reg ISAs (AVX2, AVX-128, SSSE3, WASM SIMD128): 4-vector L1 tile with k-outer
        // 3-subpass hoisted LUTs (<= 13/16 regs per subpass -> 0 spills, 4x fewer LUT loads!).
        static constexpr size_t kTileV = 4u;
        static constexpr size_t kTileB = kTileV * Ops::kW;
        Tw32Entry tws[32];
        uint16_t qss[32];
        uint32_t idx_map[32];

        for (uint32_t i0 = 0u; i0 < cnt; i0 += 32u) {
            const uint32_t n_raw = (cnt - i0 > 32u) ? 32u : (cnt - i0);
            const bool acc_sub = accumulate || (i0 > 0u);
            uint32_t n_act = 0u;
            for (uint32_t k = 0u; k < n_raw; ++k) {
                const uint32_t c = coeffs[i0 + k];
                if (c == 0u) continue;
                tws[n_act] = make_tw32_rt(c);
                qss[n_act] = src_qsimd8[i0 + k];
                idx_map[n_act] = i0 + k;
                ++n_act;
            }
            if (n_act == 0u) {
                if (!acc_sub) {
                    vec_zero_range<Ops>(dst, dst_qwire);
                    vec_zero_range<Ops>(dst + ps, dst_qwire);
                    vec_zero_range<Ops>(dst + ps2, dst_qwire);
                    vec_zero_range<Ops>(dst + ps3, dst_qwire);
                }
                continue;
            }

            alignas(64) uint8_t acc_tile[4u * kTileB];
            alignas(64) uint8_t s_tile[4u * kTileB];

            for (size_t p_off = 0u; p_off < dst_qwire; p_off += kTileB) {
                const size_t tile_q = (dst_qwire - p_off >= kTileB) ? kTileB : (dst_qwire - p_off);
                const size_t n_vecs = (tile_q + Ops::kW - 1u) / Ops::kW;
                const bool full_tile = (tile_q == kTileB);

                if (acc_sub && full_tile) {
                    vec_copy_range<Ops>(acc_tile + 0u * kTileB, dst + p_off, kTileB);
                    vec_copy_range<Ops>(acc_tile + 1u * kTileB, dst + ps + p_off, kTileB);
                    vec_copy_range<Ops>(acc_tile + 2u * kTileB, dst + ps2 + p_off, kTileB);
                    vec_copy_range<Ops>(acc_tile + 3u * kTileB, dst + ps3 + p_off, kTileB);
                } else {
                    const size_t zbytes = n_vecs * Ops::kW;
                    vec_zero_range<Ops>(acc_tile + 0u * kTileB, zbytes);
                    vec_zero_range<Ops>(acc_tile + 1u * kTileB, zbytes);
                    vec_zero_range<Ops>(acc_tile + 2u * kTileB, zbytes);
                    vec_zero_range<Ops>(acc_tile + 3u * kTileB, zbytes);
                }

                for (uint32_t k = 0u; k < n_act; ++k) {
                    const size_t qs_k = qss[k];
                    const size_t s_base = p_off << 2u;
                    if (qs_k <= s_base) continue;
                    const uint8_t* const sp_base = srcs[idx_map[k]];
                    const size_t avail_s = qs_k - s_base;
                    const size_t k_vecs = ((avail_s + kSrcSpan - 1u) / kSrcSpan < n_vecs)
                                              ? ((avail_s + kSrcSpan - 1u) / kSrcSpan)
                                              : n_vecs;

                    for (size_t v = 0u; v < k_vecs; ++v) {
                        const size_t s_off = s_base + v * kSrcSpan;
                        const size_t rem_s = qs_k - s_off;
                        alignas(64) uint8_t src_pad[kSrcSpan];
                        const uint8_t* sp_eff = sp_base + s_off;
                        if (SERVAL_UNLIKELY(rem_s < kSrcSpan)) {
                            vec_zero_range<Ops>(src_pad, kSrcSpan);
                            vec_copy_range<Ops>(src_pad, sp_eff, rem_s);
                            sp_eff = src_pad;
                        }
                        alignas(64) uint8_t tmp4[kSrcSpan];
                        Ops::deinterleave4_store(tmp4, sp_eff);
                        const size_t vo = v * Ops::kW;
                        V d0 = Ops::loadu(tmp4 + 0u * Ops::kW);
                        V d1 = Ops::loadu(tmp4 + 1u * Ops::kW);
                        V d2 = Ops::loadu(tmp4 + 2u * Ops::kW);
                        V d3 = Ops::loadu(tmp4 + 3u * Ops::kW);
                        nibble_vec_fence2(d0, d1);
                        nibble_vec_fence2(d2, d3);
                        Ops::storeu(s_tile + 0u * kTileB + vo, d0);
                        Ops::storeu(s_tile + 1u * kTileB + vo, d1);
                        Ops::storeu(s_tile + 2u * kTileB + vo, d2);
                        Ops::storeu(s_tile + 3u * kTileB + vo, d3);
                    }

                    const Tw32Entry* twp = &tws[k];
                    uint8_t* ap = acc_tile;
                    uint8_t* stp = s_tile;
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(twp), "+r"(ap), "+r"(stp) : : "memory");
#endif
                    if ((twp->k[3] | twp->k[4] | twp->k[5]) == 0u) {
                        const auto l0 = lut_of<Ops>(twp->k[0]);
                        const auto l1 = lut_of<Ops>(twp->k[1]);
                        const auto l2 = lut_of<Ops>(twp->k[2]);
                        for (size_t v = 0u; v < k_vecs; ++v) {
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+r"(v));
#endif
                            const size_t vo = v * Ops::kW;
                            {
                                const V v0 = Ops::loadu(stp + 0u * kTileB + vo);
                                V m = Ops::mul_split(Ops::split(v0), l0);
                                nibble_vec_fence(m);
                                const V v1 = Ops::loadu(stp + 2u * kTileB + vo);
                                V v01 = Ops::vxor(v0, v1);
                                const V p0 = Ops::madd_split(m, Ops::split(v1), l1);
                                Ops::storeu(ap + 0u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 0u * kTileB + vo), p0));
                                nibble_vec_fence2(m, v01);
                                const V p1 = Ops::madd_split(m, Ops::split(v01), l2);
                                Ops::storeu(ap + 2u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 2u * kTileB + vo), p1));
                            }
                            {
                                const V v2 = Ops::loadu(stp + 1u * kTileB + vo);
                                V m = Ops::mul_split(Ops::split(v2), l0);
                                nibble_vec_fence(m);
                                const V v3 = Ops::loadu(stp + 3u * kTileB + vo);
                                V v23 = Ops::vxor(v2, v3);
                                const V p2 = Ops::madd_split(m, Ops::split(v3), l1);
                                Ops::storeu(ap + 1u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 1u * kTileB + vo), p2));
                                nibble_vec_fence2(m, v23);
                                const V p3 = Ops::madd_split(m, Ops::split(v23), l2);
                                Ops::storeu(ap + 3u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 3u * kTileB + vo), p3));
                            }
                        }
                    } else {
                        {
                            const auto l0 = lut_of<Ops>(twp->k[0]);
                            const auto l1 = lut_of<Ops>(twp->k[1]);
                            const auto l2 = lut_of<Ops>(twp->k[2]);
                            for (size_t v = 0u; v < k_vecs; ++v) {
#if defined(__GNUC__) || defined(__clang__)
                                asm volatile("" : "+r"(v));
#endif
                                const size_t vo = v * Ops::kW;
                                const V v0 = Ops::loadu(stp + 0u * kTileB + vo);
                                V m = Ops::mul_split(Ops::split(v0), l0);
                                nibble_vec_fence(m);
                                const V v1 = Ops::loadu(stp + 2u * kTileB + vo);
                                V v01 = Ops::vxor(v0, v1);
                                const V p0 = Ops::madd_split(m, Ops::split(v1), l1);
                                Ops::storeu(ap + 0u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 0u * kTileB + vo), p0));
                                Ops::storeu(ap + 1u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 1u * kTileB + vo), p0));
                                nibble_vec_fence2(m, v01);
                                const V p1 = Ops::madd_split(m, Ops::split(v01), l2);
                                Ops::storeu(ap + 2u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 2u * kTileB + vo), p1));
                                Ops::storeu(ap + 3u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 3u * kTileB + vo), p1));
                            }
                        }
#if defined(__GNUC__) || defined(__clang__)
                        asm volatile("" : "+r"(twp), "+r"(ap), "+r"(stp) : : "memory");
#endif
                        {
                            const auto l3 = lut_of<Ops>(twp->k[3]);
                            const auto l4 = lut_of<Ops>(twp->k[4]);
                            const auto l5 = lut_of<Ops>(twp->k[5]);
                            for (size_t v = 0u; v < k_vecs; ++v) {
#if defined(__GNUC__) || defined(__clang__)
                                asm volatile("" : "+r"(v));
#endif
                                const size_t vo = v * Ops::kW;
                                const V v2 = Ops::loadu(stp + 1u * kTileB + vo);
                                Ops::storeu(stp + 0u * kTileB + vo, Ops::vxor(Ops::loadu(stp + 0u * kTileB + vo), v2));
                                V m = Ops::mul_split(Ops::split(v2), l3);
                                nibble_vec_fence(m);
                                const V v3 = Ops::loadu(stp + 3u * kTileB + vo);
                                Ops::storeu(stp + 2u * kTileB + vo, Ops::vxor(Ops::loadu(stp + 2u * kTileB + vo), v3));
                                V v23 = Ops::vxor(v2, v3);
                                const V q0 = Ops::madd_split(m, Ops::split(v3), l4);
                                Ops::storeu(ap + 0u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 0u * kTileB + vo), q0));
                                nibble_vec_fence2(m, v23);
                                const V q1 = Ops::madd_split(m, Ops::split(v23), l5);
                                Ops::storeu(ap + 2u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 2u * kTileB + vo), q1));
                            }
                        }
#if defined(__GNUC__) || defined(__clang__)
                        asm volatile("" : "+r"(twp), "+r"(ap), "+r"(stp) : : "memory");
#endif
                        {
                            const auto l6 = lut_of<Ops>(twp->k[6]);
                            const auto l7 = lut_of<Ops>(twp->k[7]);
                            const auto l8 = lut_of<Ops>(twp->k[8]);
                            for (size_t v = 0u; v < k_vecs; ++v) {
#if defined(__GNUC__) || defined(__clang__)
                                asm volatile("" : "+r"(v));
#endif
                                const size_t vo = v * Ops::kW;
                                const V u0 = Ops::loadu(stp + 0u * kTileB + vo);
                                V m = Ops::mul_split(Ops::split(u0), l6);
                                nibble_vec_fence(m);
                                const V u1 = Ops::loadu(stp + 2u * kTileB + vo);
                                V u01 = Ops::vxor(u0, u1);
                                const V r0 = Ops::madd_split(m, Ops::split(u1), l7);
                                Ops::storeu(ap + 1u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 1u * kTileB + vo), r0));
                                nibble_vec_fence2(m, u01);
                                const V r1 = Ops::madd_split(m, Ops::split(u01), l8);
                                Ops::storeu(ap + 3u * kTileB + vo, Ops::vxor(Ops::loadu(ap + 3u * kTileB + vo), r1));
                            }
                        }
                    }
                }

                if (full_tile) {
                    vec_copy_range<Ops>(dst + p_off, acc_tile + 0u * kTileB, kTileB);
                    vec_copy_range<Ops>(dst + ps + p_off, acc_tile + 1u * kTileB, kTileB);
                    vec_copy_range<Ops>(dst + ps2 + p_off, acc_tile + 2u * kTileB, kTileB);
                    vec_copy_range<Ops>(dst + ps3 + p_off, acc_tile + 3u * kTileB, kTileB);
                } else if (acc_sub) {
                    vec_xor_range<Ops>(dst + p_off, acc_tile + 0u * kTileB, tile_q);
                    vec_xor_range<Ops>(dst + ps + p_off, acc_tile + 1u * kTileB, tile_q);
                    vec_xor_range<Ops>(dst + ps2 + p_off, acc_tile + 2u * kTileB, tile_q);
                    vec_xor_range<Ops>(dst + ps3 + p_off, acc_tile + 3u * kTileB, tile_q);
                } else {
                    vec_copy_range<Ops>(dst + p_off, acc_tile + 0u * kTileB, tile_q);
                    vec_copy_range<Ops>(dst + ps + p_off, acc_tile + 1u * kTileB, tile_q);
                    vec_copy_range<Ops>(dst + ps2 + p_off, acc_tile + 2u * kTileB, tile_q);
                    vec_copy_range<Ops>(dst + ps3 + p_off, acc_tile + 3u * kTileB, tile_q);
                }
            }
        }
        return;
    } else {

    for (uint32_t i0 = 0u; i0 < cnt; i0 += 32u) {
        const uint32_t n_sub = (cnt - i0 > 32u) ? 32u : (cnt - i0);
        const bool acc_sub = accumulate || (i0 > 0u);
        Tw32Entry tws[32];
        uint16_t qss[32];
        bool nonzero[32];
        bool all_sub16 = true;
        for (uint32_t k = 0u; k < n_sub; ++k) {
            const uint32_t c = coeffs[i0 + k];
            nonzero[k] = (c != 0u);
            qss[k] = src_qsimd8[i0 + k];
            if (c != 0u) {
                if ((c >> 16u) != 0u) all_sub16 = false;
                tws[k] = make_tw32_rt(c);
            }
        }

        if (all_sub16) {
            static constexpr size_t kHalfSpan = 2u * Ops::kW;
            for (size_t p_off = 0u; p_off < dst_qwire; p_off += Ops::kW) {
                const bool full_out = (p_off + Ops::kW <= dst_qwire);
                const size_t rem_q = full_out ? Ops::kW : (dst_qwire - p_off);
                const size_t s_off = p_off << 2u;
                V acc02_a = Ops::zero(), acc13_a = Ops::zero();
                V acc02_b = Ops::zero(), acc13_b = Ops::zero();
                for (uint32_t k = 0u; k < n_sub; ++k) {
                    const size_t qs_k = qss[k];
                    if (!nonzero[k] || qs_k <= s_off) continue;
                    const uint8_t* const sp = srcs[i0 + k] + s_off;
                    const size_t rem_s = qs_k - s_off;
                    const Tw32Entry& tw = tws[k];
                    const auto l0 = lut_streamed_of<Ops>(tw.k[0]);
                    const auto l1 = lut_streamed_of<Ops>(tw.k[1]);
                    const auto l2 = lut_streamed_of<Ops>(tw.k[2]);
                    {
                        alignas(64) uint8_t pad_a[kHalfSpan];
                        const uint8_t* spa = sp;
                        if (SERVAL_UNLIKELY(rem_s < kHalfSpan)) {
                            const V z = Ops::zero();
                            Ops::storeu(pad_a, z);
                            Ops::storeu(pad_a + Ops::kW, z);
                            vec_copy_range<Ops>(pad_a, sp, rem_s);
                            spa = pad_a;
                        }
                        V u02, w13;
                        Ops::deinterleave_u02_w13_pair(spa, u02, w13);
                        const auto su = Ops::split(u02);
                        const auto sw = Ops::split(w13);
                        const V m = Ops::mul_split(su, l0);
                        acc02_a = Ops::madd_split(Ops::vxor(acc02_a, m), sw, l1);
                        acc13_a = Ops::madd_split(Ops::vxor(acc13_a, m), Ops::split_xor(su, sw), l2);
                    }
                    if (SERVAL_LIKELY(rem_s > kHalfSpan)) {
                        const size_t rem_b = rem_s - kHalfSpan;
                        alignas(64) uint8_t pad_b[kHalfSpan];
                        const uint8_t* spb = sp + kHalfSpan;
                        if (SERVAL_UNLIKELY(rem_b < kHalfSpan)) {
                            const V z = Ops::zero();
                            Ops::storeu(pad_b, z);
                            Ops::storeu(pad_b + Ops::kW, z);
                            vec_copy_range<Ops>(pad_b, spb, rem_b);
                            spb = pad_b;
                        }
                        V u02, w13;
                        Ops::deinterleave_u02_w13_pair(spb, u02, w13);
                        const auto su = Ops::split(u02);
                        const auto sw = Ops::split(w13);
                        const V m = Ops::mul_split(su, l0);
                        acc02_b = Ops::madd_split(Ops::vxor(acc02_b, m), sw, l1);
                        acc13_b = Ops::madd_split(Ops::vxor(acc13_b, m), Ops::split_xor(su, sw), l2);
                    }
                }
                V y0, y2, y1, y3;
                Ops::unscramble_02(acc02_a, acc02_b, y0, y2);
                Ops::unscramble_02(acc13_a, acc13_b, y1, y3);
                if (full_out) {
                    if (acc_sub) {
                        y0 = Ops::vxor(y0, Ops::loadu(dst + p_off));
                        y2 = Ops::vxor(y2, Ops::loadu(dst + ps + p_off));
                        y1 = Ops::vxor(y1, Ops::loadu(dst + ps2 + p_off));
                        y3 = Ops::vxor(y3, Ops::loadu(dst + ps3 + p_off));
                    }
                    Ops::storeu(dst + p_off, y0);
                    Ops::storeu(dst + ps + p_off, y2);
                    Ops::storeu(dst + ps2 + p_off, y1);
                    Ops::storeu(dst + ps3 + p_off, y3);
                } else {
                    const auto mk = Ops::tail_mask(rem_q);
                    if (acc_sub) {
                        y0 = Ops::vxor(y0, Ops::maskz_loadu(mk, dst + p_off));
                        y2 = Ops::vxor(y2, Ops::maskz_loadu(mk, dst + ps + p_off));
                        y1 = Ops::vxor(y1, Ops::maskz_loadu(mk, dst + ps2 + p_off));
                        y3 = Ops::vxor(y3, Ops::maskz_loadu(mk, dst + ps3 + p_off));
                    }
                    Ops::mask_storeu(dst + p_off, mk, y0);
                    Ops::mask_storeu(dst + ps + p_off, mk, y2);
                    Ops::mask_storeu(dst + ps2 + p_off, mk, y1);
                    Ops::mask_storeu(dst + ps3 + p_off, mk, y3);
                }
            }
            continue;
        }

        for (size_t p_off = 0u; p_off < dst_qwire; p_off += Ops::kW) {
            const bool full_out = (p_off + Ops::kW <= dst_qwire);
            const size_t rem_q = full_out ? Ops::kW : (dst_qwire - p_off);
            const size_t s_off = p_off << 2u;

            V y0, y2, y1, y3;
            if (full_out) {
                y0 = acc_sub ? Ops::loadu(dst + p_off) : Ops::zero();
                y2 = acc_sub ? Ops::loadu(dst + ps + p_off) : Ops::zero();
                y1 = acc_sub ? Ops::loadu(dst + ps2 + p_off) : Ops::zero();
                y3 = acc_sub ? Ops::loadu(dst + ps3 + p_off) : Ops::zero();
            } else {
                const auto mk = Ops::tail_mask(rem_q);
                y0 = acc_sub ? Ops::maskz_loadu(mk, dst + p_off) : Ops::zero();
                y2 = acc_sub ? Ops::maskz_loadu(mk, dst + ps + p_off) : Ops::zero();
                y1 = acc_sub ? Ops::maskz_loadu(mk, dst + ps2 + p_off) : Ops::zero();
                y3 = acc_sub ? Ops::maskz_loadu(mk, dst + ps3 + p_off) : Ops::zero();
            }

            for (uint32_t k = 0u; k < n_sub; ++k) {
                const size_t qs_k = qss[k];
                if (!nonzero[k] || qs_k <= s_off) continue;
                const uint8_t* const sp = srcs[i0 + k] + s_off;
                const size_t rem_s = qs_k - s_off;
                alignas(64) uint8_t src_pad[kSrcSpan];
                const uint8_t* sp_eff = sp;
                if (SERVAL_UNLIKELY(rem_s < kSrcSpan)) {
                    const V z = Ops::zero();
                    Ops::storeu(src_pad + 0u * Ops::kW, z);
                    Ops::storeu(src_pad + 1u * Ops::kW, z);
                    Ops::storeu(src_pad + 2u * Ops::kW, z);
                    Ops::storeu(src_pad + 3u * Ops::kW, z);
                    vec_copy_range<Ops>(src_pad, sp, rem_s);
                    sp_eff = src_pad;
                }
                V v0, v2, v1, v3;
                Ops::deinterleave4_vecs(sp_eff, v0, v2, v1, v3);
                const Tw32Entry& tw = tws[k];
                if ((tw.k[3] | tw.k[4] | tw.k[5]) == 0u) {
                    const auto l0 = lut_streamed_of<Ops>(tw.k[0]);
                    const auto l1 = lut_streamed_of<Ops>(tw.k[1]);
                    const auto l2 = lut_streamed_of<Ops>(tw.k[2]);
                    const auto s0 = Ops::split(v0);
                    const auto s1 = Ops::split(v1);
                    const V m0 = Ops::mul_split(s0, l0);
                    y0 = Ops::madd_split(Ops::vxor(y0, m0), s1, l1);
                    y1 = Ops::madd_split(Ops::vxor(y1, m0), Ops::split_xor(s0, s1), l2);
                    const auto s2 = Ops::split(v2);
                    const auto s3 = Ops::split(v3);
                    const V m2 = Ops::mul_split(s2, l0);
                    y2 = Ops::madd_split(Ops::vxor(y2, m2), s3, l1);
                    y3 = Ops::madd_split(Ops::vxor(y3, m2), Ops::split_xor(s2, s3), l2);
                } else {
                    {
                        const auto s0 = Ops::split(v0);
                        const auto s1 = Ops::split(v1);
                        const V m = Ops::mul_split(s0, lut_streamed_of<Ops>(tw.k[0]));
                        const V p0 = Ops::madd_split(m, s1, lut_streamed_of<Ops>(tw.k[1]));
                        y0 = Ops::vxor(y0, p0);
                        y2 = Ops::vxor(y2, p0);
                        const V p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), lut_streamed_of<Ops>(tw.k[2]));
                        y1 = Ops::vxor(y1, p1);
                        y3 = Ops::vxor(y3, p1);
                    }
                    {
                        const auto s2 = Ops::split(v2);
                        const auto s3 = Ops::split(v3);
                        const V m = Ops::mul_split(s2, lut_streamed_of<Ops>(tw.k[3]));
                        y0 = Ops::madd_split(Ops::vxor(y0, m), s3, lut_streamed_of<Ops>(tw.k[4]));
                        y1 = Ops::madd_split(Ops::vxor(y1, m), Ops::split_xor(s2, s3), lut_streamed_of<Ops>(tw.k[5]));
                    }
                    {
                        const auto u0 = Ops::split(Ops::vxor(v0, v2));
                        const auto u1 = Ops::split(Ops::vxor(v1, v3));
                        const V m = Ops::mul_split(u0, lut_streamed_of<Ops>(tw.k[6]));
                        y2 = Ops::madd_split(Ops::vxor(y2, m), u1, lut_streamed_of<Ops>(tw.k[7]));
                        y3 = Ops::madd_split(Ops::vxor(y3, m), Ops::split_xor(u0, u1), lut_streamed_of<Ops>(tw.k[8]));
                    }
                }
            }

            if (full_out) {
                Ops::storeu(dst + p_off, y0);
                Ops::storeu(dst + ps + p_off, y2);
                Ops::storeu(dst + ps2 + p_off, y1);
                Ops::storeu(dst + ps3 + p_off, y3);
            } else {
                const auto mk = Ops::tail_mask(rem_q);
                Ops::mask_storeu(dst + p_off, mk, y0);
                Ops::mask_storeu(dst + ps + p_off, mk, y2);
                Ops::mask_storeu(dst + ps2 + p_off, mk, y1);
                Ops::mask_storeu(dst + ps3 + p_off, mk, y3);
            }
        }
    }
    }
}

template <typename Ops>
static inline void impl_stream_uep_dot_gf32_1dst(uint8_t* dst, const uint8_t* const* srcs,
                                                 const uint32_t* coeffs, uint32_t cnt,
                                                 size_t plane_stride, size_t q_simd,
                                                 bool accumulate) noexcept {
    if (q_simd == 0u) return;
    const size_t ps = plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;
    if (cnt == 0u) {
        if (!accumulate) {
            vec_zero_range<Ops>(dst, q_simd);
            vec_zero_range<Ops>(dst + ps, q_simd);
            vec_zero_range<Ops>(dst + ps2, q_simd);
            vec_zero_range<Ops>(dst + ps3, q_simd);
        }
        return;
    }
    if (cnt == 1u) {
        vec_mul_gf32_c32_slab<Ops>(dst, srcs[0], ps, q_simd, coeffs[0], accumulate);
        return;
    }

    bool has_dst_alias = false;
    uint32_t dst_c = accumulate ? 1u : 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst) {
            has_dst_alias = true;
            dst_c ^= coeffs[i];
        }
    }
    if (has_dst_alias) {
        if (dst_c == 0u) {
            accumulate = false;
        } else {
            if (dst_c != 1u) {
                vec_mul_gf32_c32_slab<Ops>(dst, dst, ps, q_simd, dst_c, false);
            }
            accumulate = true;
        }
    }

    if constexpr (Ops::kLargeRegFile && !Ops::kHasMaskedTail) {
        // ARM64 NEON (32 Q-regs): k-outer L1D-slab hoisted-9-LUT sweep (0 Q-register spills).
        static constexpr size_t kSlab = 1024u;
        for (size_t sl = 0u; sl < q_simd; sl += kSlab) {
            const size_t sl_len = (q_simd - sl > kSlab) ? kSlab : (q_simd - sl);
            uint8_t* const dp = dst + sl;
            bool acc_cur = accumulate;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t c = coeffs[i];
                if (c == 0u || srcs[i] == dst) continue;
                vec_mul_gf32_c32_slab<Ops>(dp, srcs[i] + sl, ps, sl_len, c, acc_cur);
                acc_cur = true;
            }
            if (!acc_cur) {
                vec_zero_range<Ops>(dp, sl_len);
                vec_zero_range<Ops>(dp + ps, sl_len);
                vec_zero_range<Ops>(dp + ps2, sl_len);
                vec_zero_range<Ops>(dp + ps3, sl_len);
            }
        }
        return;
    }

    using V = typename Ops::Vec;
    for (uint32_t i0 = 0u; i0 < cnt; i0 += 8u) {
        const uint32_t n_sub = (cnt - i0 > 8u) ? 8u : (cnt - i0);
        const bool acc_sub = accumulate || (i0 > 0u);
        Tw32Entry tws[8];
        bool nonzero[8];
        for (uint32_t k = 0u; k < n_sub; ++k) {
            const uint32_t c = (srcs[i0 + k] == dst) ? 0u : coeffs[i0 + k];
            nonzero[k] = (c != 0u);
            if (c != 0u) tws[k] = make_tw32_rt(c);
        }

        size_t off = 0u;
        for (; off + Ops::kW <= q_simd; off += Ops::kW) {
            V y0 = acc_sub ? Ops::loadu(dst + off) : Ops::zero();
            V y2 = acc_sub ? Ops::loadu(dst + ps + off) : Ops::zero();
            V y1 = acc_sub ? Ops::loadu(dst + ps2 + off) : Ops::zero();
            V y3 = acc_sub ? Ops::loadu(dst + ps3 + off) : Ops::zero();
            for (uint32_t k = 0u; k < n_sub; ++k) {
                if (!nonzero[k]) continue;
                const uint8_t* const sp = srcs[i0 + k] + off;
                const Tw32Entry& tw = tws[k];
                if constexpr (!Ops::kLargeRegFile) {
                    gf32_mac_acc4_strided_narrow<Ops>(y0, y1, y2, y3, sp, ps, ps2, ps3, tw);
                } else {
                    const V v0 = Ops::loadu(sp);
                    const V v2 = Ops::loadu(sp + ps);
                    const V v1 = Ops::loadu(sp + ps2);
                    const V v3 = Ops::loadu(sp + ps3);
                    {
                        const auto s0 = Ops::split(v0);
                        const auto s1 = Ops::split(v1);
                        const V m = Ops::mul_split(s0, lut_streamed_of<Ops>(tw.k[0]));
                        const V p0 = Ops::madd_split(m, s1, lut_streamed_of<Ops>(tw.k[1]));
                        y0 = Ops::vxor(y0, p0);
                        y2 = Ops::vxor(y2, p0);
                        const V p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), lut_streamed_of<Ops>(tw.k[2]));
                        y1 = Ops::vxor(y1, p1);
                        y3 = Ops::vxor(y3, p1);
                    }
                    {
                        const auto s2 = Ops::split(v2);
                        const auto s3 = Ops::split(v3);
                        const V m = Ops::mul_split(s2, lut_streamed_of<Ops>(tw.k[3]));
                        y0 = Ops::madd_split(Ops::vxor(y0, m), s3, lut_streamed_of<Ops>(tw.k[4]));
                        y1 = Ops::madd_split(Ops::vxor(y1, m), Ops::split_xor(s2, s3), lut_streamed_of<Ops>(tw.k[5]));
                    }
                    {
                        const auto u0 = Ops::split(Ops::vxor(v0, v2));
                        const auto u1 = Ops::split(Ops::vxor(v1, v3));
                        const V m = Ops::mul_split(u0, lut_streamed_of<Ops>(tw.k[6]));
                        y2 = Ops::madd_split(Ops::vxor(y2, m), u1, lut_streamed_of<Ops>(tw.k[7]));
                        y3 = Ops::madd_split(Ops::vxor(y3, m), Ops::split_xor(u0, u1), lut_streamed_of<Ops>(tw.k[8]));
                    }
                }
            }
            Ops::storeu(dst + off, y0);
            Ops::storeu(dst + ps + off, y2);
            Ops::storeu(dst + ps2 + off, y1);
            Ops::storeu(dst + ps3 + off, y3);
        }

        if constexpr (Ops::kHasMaskedTail) {
            if (off < q_simd) {
                const auto mk = Ops::tail_mask(q_simd - off);
                V y0 = acc_sub ? Ops::maskz_loadu(mk, dst + off) : Ops::zero();
                V y2 = acc_sub ? Ops::maskz_loadu(mk, dst + ps + off) : Ops::zero();
                V y1 = acc_sub ? Ops::maskz_loadu(mk, dst + ps2 + off) : Ops::zero();
                V y3 = acc_sub ? Ops::maskz_loadu(mk, dst + ps3 + off) : Ops::zero();
                for (uint32_t k = 0u; k < n_sub; ++k) {
                    if (!nonzero[k]) continue;
                    const uint8_t* const sp = srcs[i0 + k] + off;
                    const Tw32Entry& tw = tws[k];
                    const V v0 = Ops::maskz_loadu(mk, sp);
                    const V v2 = Ops::maskz_loadu(mk, sp + ps);
                    const V v1 = Ops::maskz_loadu(mk, sp + ps2);
                    const V v3 = Ops::maskz_loadu(mk, sp + ps3);
                    {
                        const auto s0 = Ops::split(v0);
                        const auto s1 = Ops::split(v1);
                        const V m = Ops::mul_split(s0, lut_streamed_of<Ops>(tw.k[0]));
                        const V p0 = Ops::madd_split(m, s1, lut_streamed_of<Ops>(tw.k[1]));
                        y0 = Ops::vxor(y0, p0);
                        y2 = Ops::vxor(y2, p0);
                        const V p1 = Ops::madd_split(m, Ops::split_xor(s0, s1), lut_streamed_of<Ops>(tw.k[2]));
                        y1 = Ops::vxor(y1, p1);
                        y3 = Ops::vxor(y3, p1);
                    }
                    {
                        const auto s2 = Ops::split(v2);
                        const auto s3 = Ops::split(v3);
                        const V m = Ops::mul_split(s2, lut_streamed_of<Ops>(tw.k[3]));
                        y0 = Ops::madd_split(Ops::vxor(y0, m), s3, lut_streamed_of<Ops>(tw.k[4]));
                        y1 = Ops::madd_split(Ops::vxor(y1, m), Ops::split_xor(s2, s3), lut_streamed_of<Ops>(tw.k[5]));
                    }
                    {
                        const auto u0 = Ops::split(Ops::vxor(v0, v2));
                        const auto u1 = Ops::split(Ops::vxor(v1, v3));
                        const V m = Ops::mul_split(u0, lut_streamed_of<Ops>(tw.k[6]));
                        y2 = Ops::madd_split(Ops::vxor(y2, m), u1, lut_streamed_of<Ops>(tw.k[7]));
                        y3 = Ops::madd_split(Ops::vxor(y3, m), Ops::split_xor(u0, u1), lut_streamed_of<Ops>(tw.k[8]));
                    }
                }
                Ops::mask_storeu(dst + off, mk, y0);
                Ops::mask_storeu(dst + ps + off, mk, y2);
                Ops::mask_storeu(dst + ps2 + off, mk, y1);
                Ops::mask_storeu(dst + ps3 + off, mk, y3);
                off = q_simd;
            }
        }

        for (; off < q_simd; ++off) {
            uint8_t p0 = 0u, p1 = 0u, q0 = 0u, q1 = 0u, r0 = 0u, r1 = 0u;
            for (uint32_t k = 0u; k < n_sub; ++k) {
                if (!nonzero[k]) continue;
                const uint8_t* const sp = srcs[i0 + k] + off;
                const Tw32Entry& tw = tws[k];
                const uint8_t v0 = sp[0], v2 = sp[ps], v1 = sp[ps2], v3 = sp[ps3];
                const uint8_t m0 = gf8_mul_rt(v0, tw.k[0]);
                p0 ^= static_cast<uint8_t>(m0 ^ gf8_mul_rt(v1, tw.k[1]));
                p1 ^= static_cast<uint8_t>(m0 ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tw.k[2]));
                const uint8_t m1 = gf8_mul_rt(v2, tw.k[3]);
                q0 ^= static_cast<uint8_t>(m1 ^ gf8_mul_rt(v3, tw.k[4]));
                q1 ^= static_cast<uint8_t>(m1 ^ gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tw.k[5]));
                const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2);
                const uint8_t u1 = static_cast<uint8_t>(v1 ^ v3);
                const uint8_t m2 = gf8_mul_rt(u0, tw.k[6]);
                r0 ^= static_cast<uint8_t>(m2 ^ gf8_mul_rt(u1, tw.k[7]));
                r1 ^= static_cast<uint8_t>(m2 ^ gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tw.k[8]));
            }
            if (acc_sub) {
                dst[off] ^= static_cast<uint8_t>(p0 ^ q0);
                dst[ps + off] ^= static_cast<uint8_t>(p0 ^ r0);
                dst[ps2 + off] ^= static_cast<uint8_t>(p1 ^ q1);
                dst[ps3 + off] ^= static_cast<uint8_t>(p1 ^ r1);
            } else {
                dst[off] = static_cast<uint8_t>(p0 ^ q0);
                dst[ps + off] = static_cast<uint8_t>(p0 ^ r0);
                dst[ps2 + off] = static_cast<uint8_t>(p1 ^ q1);
                dst[ps3 + off] = static_cast<uint8_t>(p1 ^ r1);
            }
        }
    }
}

template <typename Ops>
static SERVAL_FORCE_INLINE void nibble_stream_uep_xor_1dst(
    uint8_t* dst, const uint8_t* const* srcs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    if (nbytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, nbytes);
        return;
    }
    using V = typename Ops::Vec;
    constexpr size_t W = Ops::kW;
    constexpr size_t W4 = W * 4u;
    size_t off = 0u;
    for (; off + W4 <= nbytes; off += W4) {
        V a0, a1, a2, a3;
        uint32_t i = 0u;
        if (accumulate) {
            a0 = Ops::loadu(dst + off);
            a1 = Ops::loadu(dst + off + W);
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a0, a1);
#endif
            a2 = Ops::loadu(dst + off + 2u * W);
            a3 = Ops::loadu(dst + off + 3u * W);
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a2, a3);
#endif
        } else if (cnt >= 2u) {
            const uint8_t* const s0 = srcs[0] + off;
            const uint8_t* const s1 = srcs[1] + off;
            a0 = Ops::vxor(Ops::loadu(s0), Ops::loadu(s1));
            a1 = Ops::vxor(Ops::loadu(s0 + W), Ops::loadu(s1 + W));
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a0, a1);
#endif
            a2 = Ops::vxor(Ops::loadu(s0 + 2u * W), Ops::loadu(s1 + 2u * W));
            a3 = Ops::vxor(Ops::loadu(s0 + 3u * W), Ops::loadu(s1 + 3u * W));
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a2, a3);
#endif
            i = 2u;
        } else {
            const uint8_t* const s0 = srcs[0] + off;
            a0 = Ops::loadu(s0);
            a1 = Ops::loadu(s0 + W);
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a0, a1);
#endif
            a2 = Ops::loadu(s0 + 2u * W);
            a3 = Ops::loadu(s0 + 3u * W);
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a2, a3);
#endif
            i = 1u;
        }
        for (; i + 2u <= cnt; i += 2u) {
            const uint8_t* const sa = srcs[i] + off;
            const uint8_t* const sb = srcs[i + 1u] + off;
            a0 = Ops::vxor3(a0, Ops::loadu(sa), Ops::loadu(sb));
            a1 = Ops::vxor3(a1, Ops::loadu(sa + W), Ops::loadu(sb + W));
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a0, a1);
#endif
            a2 = Ops::vxor3(a2, Ops::loadu(sa + 2u * W), Ops::loadu(sb + 2u * W));
            a3 = Ops::vxor3(a3, Ops::loadu(sa + 3u * W), Ops::loadu(sb + 3u * W));
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a2, a3);
#endif
        }
        if (i < cnt) {
            const uint8_t* const sa = srcs[i] + off;
            a0 = Ops::vxor(a0, Ops::loadu(sa));
            a1 = Ops::vxor(a1, Ops::loadu(sa + W));
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a0, a1);
#endif
            a2 = Ops::vxor(a2, Ops::loadu(sa + 2u * W));
            a3 = Ops::vxor(a3, Ops::loadu(sa + 3u * W));
            #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a2, a3);
#endif
        }
        Ops::storeu(dst + off, a0);
        Ops::storeu(dst + off + W, a1);
        #if defined(SERVAL_AVX128_NOVEC_LOOP)
            nibble_vec_fence2(a0, a1);
#endif
        Ops::storeu(dst + off + 2u * W, a2);
        Ops::storeu(dst + off + 3u * W, a3);
    }
    for (; off + W <= nbytes; off += W) {
        V a0;
        uint32_t i = 0u;
        if (accumulate) {
            a0 = Ops::loadu(dst + off);
        } else {
            a0 = Ops::loadu(srcs[0] + off);
            i = 1u;
        }
        for (; i + 2u <= cnt; i += 2u) {
            a0 = Ops::vxor3(a0, Ops::loadu(srcs[i] + off), Ops::loadu(srcs[i + 1u] + off));
        }
        if (i < cnt) {
            a0 = Ops::vxor(a0, Ops::loadu(srcs[i] + off));
        }
        Ops::storeu(dst + off, a0);
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < nbytes) {
            const auto mk = Ops::tail_mask(nbytes - off);
            V a0;
            uint32_t i = 0u;
            if (accumulate) {
                a0 = Ops::maskz_loadu(mk, dst + off);
            } else {
                a0 = Ops::maskz_loadu(mk, srcs[0] + off);
                i = 1u;
            }
            for (; i + 2u <= cnt; i += 2u) {
                a0 = Ops::vxor3(a0, Ops::maskz_loadu(mk, srcs[i] + off),
                                Ops::maskz_loadu(mk, srcs[i + 1u] + off));
            }
            if (i < cnt) {
                a0 = Ops::vxor(a0, Ops::maskz_loadu(mk, srcs[i] + off));
            }
            Ops::mask_storeu(dst + off, mk, a0);
            return;
        }
    }
#if defined(SERVAL_AVX128_NOVEC_LOOP)
    SERVAL_AVX128_NOVEC_LOOP
#endif
    for (; off < nbytes; ++off) {
        uint8_t acc = accumulate ? dst[off] : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            acc ^= srcs[i][off];
        }
        dst[off] = acc;
    }
}

template <typename Ops>
static SERVAL_NOINLINE void nibble_varlen_xor_w32_aligned64(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    using V = typename Ops::Vec;
    size_t off = 0u;
    // Zero-sort off-outer 128B 4-YMM pure XOR (0 boff stalls, 1 dst write pass, 0 spills!).
    for (; off + 128u <= nbytes; off += 128u) {
        V a0 = accumulate ? Ops::loadu(dst + off) : Ops::zero();
        V a1 = accumulate ? Ops::loadu(dst + off + 32u) : Ops::zero();
        V a2 = accumulate ? Ops::loadu(dst + off + 64u) : Ops::zero();
        V a3 = accumulate ? Ops::loadu(dst + off + 96u) : Ops::zero();
        for (uint32_t i = 0u; i < cnt; ++i) {
            const size_t qs_i = src_qsimd8[i];
            if (qs_i <= off) continue;
            const uint8_t* const sp = srcs[i] + off;
            if (SERVAL_LIKELY(qs_i >= off + 128u)) {
                a0 = Ops::vxor(a0, Ops::loadu(sp));
                a1 = Ops::vxor(a1, Ops::loadu(sp + 32u));
                a2 = Ops::vxor(a2, Ops::loadu(sp + 64u));
                a3 = Ops::vxor(a3, Ops::loadu(sp + 96u));
            } else {
                // qs_i is a multiple of 64 and off < qs_i < off + 128 => qs_i == off + 64!
                a0 = Ops::vxor(a0, Ops::loadu(sp));
                a1 = Ops::vxor(a1, Ops::loadu(sp + 32u));
            }
        }
        Ops::storeu(dst + off, a0);
        Ops::storeu(dst + off + 32u, a1);
        Ops::storeu(dst + off + 64u, a2);
        Ops::storeu(dst + off + 96u, a3);
    }
    for (; off + 32u <= nbytes; off += 32u) {
        V a0 = accumulate ? Ops::loadu(dst + off) : Ops::zero();
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (src_qsimd8[i] > off) a0 = Ops::vxor(a0, Ops::loadu(srcs[i] + off));
        }
        Ops::storeu(dst + off, a0);
    }
    for (; off + 8u <= nbytes; off += 8u) {
        uint64_t acc = 0u;
        if (accumulate) std::memcpy(&acc, dst + off, 8u);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (src_qsimd8[i] > off) {
                uint64_t v;
                std::memcpy(&v, srcs[i] + off, 8u);
                acc ^= v;
            }
        }
        std::memcpy(dst + off, &acc, 8u);
    }
    for (; off < nbytes; ++off) {
        uint8_t acc = accumulate ? dst[off] : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (src_qsimd8[i] > off) acc ^= srcs[i][off];
        }
        dst[off] = acc;
    }
}

template <typename Ops>
static SERVAL_NOINLINE void nibble_stream_uep_gf8_varlen_dot_1dst(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, const uint8_t* coeffs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    if (nbytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, nbytes);
        return;
    }

    using V = typename Ops::Vec;
    static constexpr size_t W = Ops::kW;

    if (coeffs == nullptr) {
        if constexpr (W == 32u) {
            uint16_t qs_or = 0u;
            for (uint32_t i = 0u; i < cnt; ++i) qs_or |= src_qsimd8[i];
            if (SERVAL_LIKELY((qs_or & 63u) == 0u)) {
                nibble_varlen_xor_w32_aligned64<Ops>(dst, srcs, src_qsimd8, cnt, nbytes, accumulate);
                return;
            }
        }
        if constexpr (!Ops::kLargeRegFile) {
            bool wrote = accumulate;
            for (uint32_t j = 0u; j < cnt; ++j) {
                const size_t qs = src_qsimd8[j];
                if (qs == 0u) continue;
                const size_t lim = (qs < nbytes) ? qs : nbytes;
                if (!wrote) {
                    vec_copy_range<Ops>(dst, srcs[j], lim);
                    if (lim < nbytes) vec_zero_range<Ops>(dst + lim, nbytes - lim);
                    wrote = true;
                } else {
                    vec_xor_range<Ops>(dst, srcs[j], lim);
                }
            }
            if (!wrote) vec_zero_range<Ops>(dst, nbytes);
        } else {
            size_t off = 0u;
            for (; off + 2u * W <= nbytes; off += 2u * W) {
                V a0 = accumulate ? Ops::loadu(dst + off) : Ops::zero();
                V a1 = accumulate ? Ops::loadu(dst + off + W) : Ops::zero();
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const size_t qs_i = src_qsimd8[i];
                    if (qs_i <= off) continue;
                    const uint8_t* const sp = srcs[i] + off;
                    if (SERVAL_LIKELY(qs_i >= off + 2u * W)) {
                        a0 = Ops::vxor(a0, Ops::loadu(sp));
                        a1 = Ops::vxor(a1, Ops::loadu(sp + W));
                    } else if constexpr (W == 64u) {
                        if (SERVAL_LIKELY(qs_i == off + 64u)) {
                            a0 = Ops::vxor(a0, Ops::loadu(sp));
                        } else {
                            const size_t rem = qs_i - off;
                            a0 = Ops::vxor(a0, Ops::maskz_loadu(Ops::tail_mask(rem), sp));
                            if (rem > 64u) a1 = Ops::vxor(a1, Ops::maskz_loadu(Ops::tail_mask(rem - 64u), sp + 64u));
                        }
                    } else {
                        alignas(64) uint8_t pad[2u * W];
                        uint8_t* pp = pad;
#if defined(__GNUC__) || defined(__clang__)
                        asm volatile("" : "+r"(pp) : : "memory");
#endif
                        vec_zero_range<Ops>(pp, 2u * W);
                        vec_copy_range<Ops>(pp, sp, qs_i - off);
                        a0 = Ops::vxor(a0, Ops::loadu(pp));
                        a1 = Ops::vxor(a1, Ops::loadu(pp + W));
                    }
                }
                Ops::storeu(dst + off, a0);
                Ops::storeu(dst + off + W, a1);
            }
            for (; off + W <= nbytes; off += W) {
                V a0 = accumulate ? Ops::loadu(dst + off) : Ops::zero();
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const size_t qs_i = src_qsimd8[i];
                    if (qs_i <= off) continue;
                    if (SERVAL_LIKELY(qs_i >= off + W)) {
                        a0 = Ops::vxor(a0, Ops::loadu(srcs[i] + off));
                    } else if constexpr (Ops::kHasMaskedTail) {
                        a0 = Ops::vxor(a0, Ops::maskz_loadu(Ops::tail_mask(qs_i - off), srcs[i] + off));
                    } else {
                        alignas(64) uint8_t pad[W];
                        uint8_t* pp = pad;
#if defined(__GNUC__) || defined(__clang__)
                        asm volatile("" : "+r"(pp) : : "memory");
#endif
                        vec_zero_range<Ops>(pp, W);
                        vec_copy_range<Ops>(pp, srcs[i] + off, qs_i - off);
                        a0 = Ops::vxor(a0, Ops::loadu(pp));
                    }
                }
                Ops::storeu(dst + off, a0);
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < nbytes) {
                    const size_t tile = nbytes - off;
                    const auto mk = Ops::tail_mask(tile);
                    V a0 = accumulate ? Ops::maskz_loadu(mk, dst + off) : Ops::zero();
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const size_t qs_i = src_qsimd8[i];
                        if (qs_i <= off) continue;
                        const size_t rem = (qs_i - off < tile) ? (qs_i - off) : tile;
                        a0 = Ops::vxor(a0, Ops::maskz_loadu(Ops::tail_mask(rem), srcs[i] + off));
                    }
                    Ops::mask_storeu(dst + off, mk, a0);
                    return;
                }
            }
            for (; off < nbytes; ++off) {
                uint8_t acc = accumulate ? dst[off] : 0u;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    if (src_qsimd8[i] > off) acc ^= srcs[i][off];
                }
                dst[off] = acc;
            }
        }
        return;
    }

    if constexpr (!Ops::kLargeRegFile) {
        // 16-reg ISAs (AVX2, AVX-128, SSSE3, WASM SIMD128): j-outer over 2048B L1D slab
        // hoisting Lut ONCE per packet, stopping at qs_j, with SIMD-padded < W tail (0 gf8_mul_rt!).
        static constexpr size_t kSlab = 2048u;
        for (size_t sb = 0u; sb < nbytes; sb += kSlab) {
            const size_t len = (nbytes - sb > kSlab) ? kSlab : (nbytes - sb);
            uint8_t* const dp = dst + sb;
            bool wrote = accumulate;

            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint8_t c = coeffs[j];
                const size_t qs = src_qsimd8[j];
                if (c == 0u || qs <= sb) continue;
                const size_t rem_s = qs - sb;
                const size_t lim = (rem_s < len) ? rem_s : len;
                const uint8_t* const sp = srcs[j] + sb;
                size_t pos = 0u;

                if (!wrote) {
                    if (c == 1u) {
                        vec_copy_range<Ops>(dp, sp, lim);
                    } else {
                        const auto l = lut_of<Ops>(c);
                        if constexpr (W == 32u) {
                            for (; pos + 4u * W <= lim; pos += 4u * W) {
                                const V p0 = Ops::mul_split(Ops::split(Ops::loadu(sp + pos)), l);
                                const V p1 = Ops::mul_split(Ops::split(Ops::loadu(sp + pos + W)), l);
                                const V p2 = Ops::mul_split(Ops::split(Ops::loadu(sp + pos + 2u * W)), l);
                                const V p3 = Ops::mul_split(Ops::split(Ops::loadu(sp + pos + 3u * W)), l);
                                Ops::storeu(dp + pos, p0);
                                Ops::storeu(dp + pos + W, p1);
                                Ops::storeu(dp + pos + 2u * W, p2);
                                Ops::storeu(dp + pos + 3u * W, p3);
                            }
                        }
                        for (; pos + 2u * W <= lim; pos += 2u * W) {
                            const V p0 = Ops::mul_split(Ops::split(Ops::loadu(sp + pos)), l);
                            const V p1 = Ops::mul_split(Ops::split(Ops::loadu(sp + pos + W)), l);
                            Ops::storeu(dp + pos, p0);
                            Ops::storeu(dp + pos + W, p1);
                        }
                        for (; pos + W <= lim; pos += W) {
                            Ops::storeu(dp + pos, Ops::mul_split(Ops::split(Ops::loadu(sp + pos)), l));
                        }
                        if (pos < lim) {
                            const size_t rem = lim - pos;
                            alignas(64) uint8_t ps_b[W];
                            alignas(64) uint8_t pd_b[W];
                            uint8_t* psp = ps_b;
                            uint8_t* pdp = pd_b;
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+r"(psp), "+r"(pdp) : : "memory");
#endif
                            std::memcpy(psp, sp + pos, rem);
                            Ops::storeu(pdp, Ops::mul_split(Ops::split(Ops::loadu(psp)), l));
                            std::memcpy(dp + pos, pdp, rem);
                        }
                    }
                    if (lim < len) vec_zero_range<Ops>(dp + lim, len - lim);
                    wrote = true;
                } else if (c == 1u) {
                    vec_xor_range<Ops>(dp, sp, lim);
                } else {
                    const auto l = lut_of<Ops>(c);
                    if constexpr (W == 32u) {
                        for (; pos + 4u * W <= lim; pos += 4u * W) {
                            const V p0 = Ops::madd_split(Ops::loadu(dp + pos), Ops::split(Ops::loadu(sp + pos)), l);
                            const V p1 = Ops::madd_split(Ops::loadu(dp + pos + W), Ops::split(Ops::loadu(sp + pos + W)), l);
                            const V p2 = Ops::madd_split(Ops::loadu(dp + pos + 2u * W), Ops::split(Ops::loadu(sp + pos + 2u * W)), l);
                            const V p3 = Ops::madd_split(Ops::loadu(dp + pos + 3u * W), Ops::split(Ops::loadu(sp + pos + 3u * W)), l);
                            Ops::storeu(dp + pos, p0);
                            Ops::storeu(dp + pos + W, p1);
                            Ops::storeu(dp + pos + 2u * W, p2);
                            Ops::storeu(dp + pos + 3u * W, p3);
                        }
                    }
                    for (; pos + 2u * W <= lim; pos += 2u * W) {
                        const V p0 = Ops::madd_split(Ops::loadu(dp + pos), Ops::split(Ops::loadu(sp + pos)), l);
                        const V p1 = Ops::madd_split(Ops::loadu(dp + pos + W), Ops::split(Ops::loadu(sp + pos + W)), l);
                        Ops::storeu(dp + pos, p0);
                        Ops::storeu(dp + pos + W, p1);
                    }
                    for (; pos + W <= lim; pos += W) {
                        Ops::storeu(dp + pos, Ops::madd_split(Ops::loadu(dp + pos), Ops::split(Ops::loadu(sp + pos)), l));
                    }
                    if (pos < lim) {
                        const size_t rem = lim - pos;
                        alignas(64) uint8_t ps_b[W];
                        alignas(64) uint8_t pd_b[W];
                        uint8_t* psp = ps_b;
                        uint8_t* pdp = pd_b;
#if defined(__GNUC__) || defined(__clang__)
                        asm volatile("" : "+r"(psp), "+r"(pdp) : : "memory");
#endif
                        std::memcpy(psp, sp + pos, rem);
                        Ops::storeu(pdp, Ops::mul_split(Ops::split(Ops::loadu(psp)), l));
                        vec_xor_range<Ops>(dp + pos, pdp, rem);
                    }
                }
            }
            if (!wrote) vec_zero_range<Ops>(dp, len);
        }
        return;
    }

    // 32-reg ISAs (AVX-512, ARM64 NEON): off-outer in-register accumulator path (+32% on AVX-512!).
    static constexpr size_t kStep = 2u * W;
    const uint8_t* sp_act[32];
    uint16_t qs_act[32];
    uint8_t c_act[32];
    bool any_written = accumulate;

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n_raw = (cnt - base > 32u) ? 32u : (cnt - base);
        uint32_t n_live = 0u;
        uint16_t min_qs = 0xFFFFu;
        for (uint32_t i = 0u; i < n_raw; ++i) {
            const uint8_t c = coeffs[base + i];
            const uint16_t qs = src_qsimd8[base + i];
            if (c == 0u || qs == 0u) continue;
            sp_act[n_live] = srcs[base + i];
            qs_act[n_live] = qs;
            c_act[n_live] = c;
            if (qs < min_qs) min_qs = qs;
            ++n_live;
        }
        if (n_live == 0u) continue;
        const bool acc_sub = any_written;
        any_written = true;
        size_t off = 0u;

        for (; off + kStep <= nbytes; off += kStep) {
            V a0 = acc_sub ? Ops::loadu(dst + off) : Ops::zero();
            V a1 = acc_sub ? Ops::loadu(dst + off + W) : Ops::zero();
            if (SERVAL_LIKELY(off + kStep <= min_qs)) {
                for (uint32_t i = 0u; i < n_live; ++i) {
                    const uint8_t* const sp = sp_act[i] + off;
                    const uint8_t c = c_act[i];
                    a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(sp)), lut_streamed_of<Ops>(c));
                    a1 = Ops::madd_split(a1, Ops::split(Ops::loadu(sp + W)), lut_streamed_of<Ops>(c));
                }
            } else {
                uint32_t w_idx = 0u;
                uint16_t next_min = 0xFFFFu;
                for (uint32_t i = 0u; i < n_live; ++i) {
                    const uint16_t qs_i = qs_act[i];
                    if (qs_i <= off) continue;
                    if (w_idx != i) {
                        sp_act[w_idx] = sp_act[i];
                        qs_act[w_idx] = qs_i;
                        c_act[w_idx] = c_act[i];
                    }
                    if (qs_i < next_min) next_min = qs_i;
                    ++w_idx;
                }
                n_live = w_idx;
                min_qs = next_min;
                for (uint32_t i = 0u; i < n_live; ++i) {
                    const size_t qs_i = qs_act[i];
                    const uint8_t* const sp = sp_act[i] + off;
                    const uint8_t c = c_act[i];
                    if (SERVAL_LIKELY(qs_i >= off + kStep)) {
                        a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(sp)), lut_streamed_of<Ops>(c));
                        a1 = Ops::madd_split(a1, Ops::split(Ops::loadu(sp + W)), lut_streamed_of<Ops>(c));
                    } else if constexpr (W == 64u) {
                        if (SERVAL_LIKELY(qs_i == off + 64u)) {
                            a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(sp)), lut_streamed_of<Ops>(c));
                        } else {
                            const size_t rem = qs_i - off;
                            a0 = Ops::madd_split(a0, Ops::split(Ops::maskz_loadu(Ops::tail_mask(rem), sp)), lut_streamed_of<Ops>(c));
                            if (rem > 64u) {
                                a1 = Ops::madd_split(a1, Ops::split(Ops::maskz_loadu(Ops::tail_mask(rem - 64u), sp + 64u)), lut_streamed_of<Ops>(c));
                            }
                        }
                    } else {
                        alignas(64) uint8_t pad[kStep];
                        uint8_t* pp = pad;
#if defined(__GNUC__) || defined(__clang__)
                        asm volatile("" : "+r"(pp) : : "memory");
#endif
                        vec_zero_range<Ops>(pp, kStep);
                        vec_copy_range<Ops>(pp, sp, qs_i - off);
                        a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(pp)), lut_streamed_of<Ops>(c));
                        a1 = Ops::madd_split(a1, Ops::split(Ops::loadu(pp + W)), lut_streamed_of<Ops>(c));
                    }
                }
            }
            Ops::storeu(dst + off, a0);
            Ops::storeu(dst + off + W, a1);
        }

        for (; off + W <= nbytes; off += W) {
            V a0 = acc_sub ? Ops::loadu(dst + off) : Ops::zero();
            for (uint32_t i = 0u; i < n_live; ++i) {
                const size_t qs_i = qs_act[i];
                if (qs_i <= off) continue;
                const uint8_t* const sp = sp_act[i] + off;
                const uint8_t c = c_act[i];
                if (SERVAL_LIKELY(qs_i >= off + W)) {
                    a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(sp)), lut_streamed_of<Ops>(c));
                } else if constexpr (Ops::kHasMaskedTail) {
                    a0 = Ops::madd_split(a0, Ops::split(Ops::maskz_loadu(Ops::tail_mask(qs_i - off), sp)), lut_streamed_of<Ops>(c));
                } else {
                    alignas(64) uint8_t pad[W];
                    uint8_t* pp = pad;
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(pp) : : "memory");
#endif
                    vec_zero_range<Ops>(pp, W);
                    vec_copy_range<Ops>(pp, sp, qs_i - off);
                    a0 = Ops::madd_split(a0, Ops::split(Ops::loadu(pp)), lut_streamed_of<Ops>(c));
                }
            }
            Ops::storeu(dst + off, a0);
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < nbytes) {
                const size_t tile = nbytes - off;
                const auto mk = Ops::tail_mask(tile);
                V a0 = acc_sub ? Ops::maskz_loadu(mk, dst + off) : Ops::zero();
                for (uint32_t i = 0u; i < n_live; ++i) {
                    const size_t qs_i = qs_act[i];
                    if (qs_i <= off) continue;
                    const size_t rem = (qs_i - off < tile) ? (qs_i - off) : tile;
                    const auto smk = Ops::tail_mask(rem);
                    a0 = Ops::madd_split(a0, Ops::split(Ops::maskz_loadu(smk, sp_act[i] + off)), lut_streamed_of<Ops>(c_act[i]));
                }
                Ops::mask_storeu(dst + off, mk, a0);
                continue;
            }
        }
        for (; off < nbytes; ++off) {
            uint8_t acc = acc_sub ? dst[off] : 0u;
            for (uint32_t i = 0u; i < n_live; ++i) {
                if (qs_act[i] <= off) continue;
                acc ^= gf8_mul_rt(sp_act[i][off], c_act[i]);
            }
            dst[off] = acc;
        }
    }
    if (!any_written) {
        std::memset(dst, 0, nbytes);
    }
}
