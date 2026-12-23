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

[[maybe_unused]] consteval uint32_t gf32_mul_ce(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = gf16_mul_ce(a0, b0);
    const uint16_t p1 = gf16_mul_ce(0x2000u, gf16_mul_ce(a1, b1));
    const uint16_t p2 = gf16_mul_ce(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p1)) |
           (static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p2)) << 16u);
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

static inline uint32_t gf32_mul_gamma_rt(uint32_t x) noexcept {
    const uint16_t x0 = static_cast<uint16_t>(x & 0xFFFFu);
    const uint16_t x1 = static_cast<uint16_t>(x >> 16u);
    const uint16_t lo = gf16_mul_beta_rt(gf16_mul_beta_rt(x1));
    const uint16_t hi = gf16_mul_beta_rt(static_cast<uint16_t>(x0 ^ x1));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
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
static SERVAL_FORCE_INLINE typename Ops::Lut lut_ptr_streamed(const NibblePair* np) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(np));
#endif
    return Ops::load_lut(np->lo, np->hi);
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
static inline void vec_mul_gf8_range(uint8_t* dst, const uint8_t* src, uint8_t c,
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

// GF(2^64) 64-byte planar: 8 planes of 8 B ([a0, a2, a1, a3 | b0, b2, b1, b3]).
// 4-accumulator GF(2^32) MAC over 8B lanes (packs `Ops::kLanes16` packets in parallel):
// loads each pair of source planes fresh from L1D inside each Karatsuba phase
// so peak live vector regs stays <= 11/16 (0 loop spills!).
template <typename Ops>
static SERVAL_FORCE_INLINE void gf32_mac_acc4_lanes8_narrow(
    typename Ops::Vec& y0, typename Ops::Vec& y1,
    typename Ops::Vec& y2, typename Ops::Vec& y3,
    const uint8_t* const* srcs, uint32_t rem,
    size_t base_off, bool xor_with_hi32,
    const Tw32Entry tws[Ops::kLanes16]) noexcept {
    using V = typename Ops::Vec;
    uint8_t cs[Ops::kLanes16];
    const Tw32Entry* twp = tws;
    const uint8_t* const* sp = srcs;
    auto fence_step = [&]() noexcept {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(twp), "+r"(sp));
#endif
    };
    auto fence_vec = [&](V& v) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        asm volatile("" : "+x"(v));
#else
        (void)v;
#endif
    };
    auto load_plane = [&](size_t rel_off) noexcept -> V {
        fence_step();
        (void)rem;
        const V v = Ops::load_pkt_lanes8(sp, Ops::kLanes16, base_off + rel_off);
        if (!xor_with_hi32) return v;
        fence_step();
        return Ops::vxor(v, Ops::load_pkt_lanes8(sp, Ops::kLanes16, 32u + rel_off));
    };
    auto lut_k = [&](uint32_t ki) noexcept {
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = twp[l].k[ki];
        fence_step();
        return lut_lanes_of<Ops>(cs);
    };
    // Single-split-at-a-time 11/16-register Karatsuba schedule (0 vector stack refs on AVX2/SSSE3):
    {
        V m = Ops::mul_split(Ops::split(load_plane(0u)), lut_k(0u));
        fence_vec(m);
        V p0 = Ops::madd_split(m, Ops::split(load_plane(16u)), lut_k(1u));
        y0 = Ops::vxor(y0, p0);
        y2 = Ops::vxor(y2, p0);
        fence_vec(y0); fence_vec(y2); fence_vec(m);
        const V v01 = Ops::vxor(load_plane(0u), load_plane(16u));
        V p1 = Ops::madd_split(m, Ops::split(v01), lut_k(2u));
        y1 = Ops::vxor(y1, p1);
        y3 = Ops::vxor(y3, p1);
        fence_vec(y1); fence_vec(y3);
    }
    {
        V m = Ops::mul_split(Ops::split(load_plane(8u)), lut_k(3u));
        y0 = Ops::vxor(y0, m);
        y1 = Ops::vxor(y1, m);
        fence_vec(y0); fence_vec(y1);
        y0 = Ops::madd_split(y0, Ops::split(load_plane(24u)), lut_k(4u));
        fence_vec(y0);
        const V v23 = Ops::vxor(load_plane(8u), load_plane(24u));
        y1 = Ops::madd_split(y1, Ops::split(v23), lut_k(5u));
        fence_vec(y1);
    }
    {
        const V u0 = Ops::vxor(load_plane(0u), load_plane(8u));
        V m = Ops::mul_split(Ops::split(u0), lut_k(6u));
        y2 = Ops::vxor(y2, m);
        y3 = Ops::vxor(y3, m);
        fence_vec(y2); fence_vec(y3);
        const V u1 = Ops::vxor(load_plane(16u), load_plane(24u));
        y2 = Ops::madd_split(y2, Ops::split(u1), lut_k(7u));
        fence_vec(y2);
        const V u01 = Ops::vxor(load_plane(0u), Ops::vxor(load_plane(8u), Ops::vxor(load_plane(16u), load_plane(24u))));
        y3 = Ops::madd_split(y3, Ops::split(u01), lut_k(8u));
        fence_vec(y3);
    }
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

template <typename Ops>
static inline void impl_stream_dot_gf16_1dst(uint8_t* dst, const uint8_t* const* srcs,
                                             const uint16_t* coeffs, uint32_t cnt,
                                             size_t coded_bytes, bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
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
        // 32-reg ISAs (AVX-512, NEON): i-outer 3-source / 2-source fused L1D-slab sweep!
        // Hoists each source's LUTs strictly ONCE, streams each source linearly ONCE,
        // and cuts dst L1D R/W by 3x (<= 27/32 regs -> 0 spills!).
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

    static constexpr size_t kSlab = 2048u;
    for (size_t sl = 0u; sl < half; sl += kSlab) {
        const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
        uint8_t* const d0 = dst + sl;
        uint8_t* const d1 = dst_hi + sl;
        bool acc_cur = accumulate;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u || srcs[i] == dst) continue;
            const uint8_t* const s0 = srcs[i] + sl;
            vec_mul_gf16_c16_range<Ops>(d0, d1, s0, s0 + half, c, sl_len, acc_cur);
            acc_cur = true;
        }
        if (!acc_cur) {
            vec_zero_range<Ops>(d0, sl_len);
            vec_zero_range<Ops>(d1, sl_len);
        }
    }
}

// ============================================================================
// 3. Linear-Streaming L1D-Hoisted M2-DEC Cache Evaluators (0 ZMM Spills!)
// ============================================================================

template <typename Ops>
static SERVAL_NOINLINE void impl_stream_m2_eval_cache_d1(uint8_t* dst, const uint8_t* cache_base,
                                                          uint32_t A, const uint16_t* w16_vec,
                                                          size_t coded_bytes, size_t cache_stride) noexcept {
    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;
    static constexpr size_t kSlab =
        (Ops::kLargeRegFile && sizeof(typename Ops::Vec) == 16u) ? kNibbleEvalSlab : 2048u;
    if constexpr (Ops::kLargeRegFile) {
        for (size_t sl = 0u; sl < half; sl += kSlab) {
            const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
            uint8_t* const d0 = dst + sl;
            uint8_t* const d1 = dst_hi + sl;
            bool acc_cur = false;
            const uint8_t* p_s[3];
            uint16_t p_c[3];
            uint32_t n_p = 0u;
            for (uint32_t a = 0u; a < A; ++a) {
                const uint16_t w = w16_vec[a];
                if (w == 0u) continue;
                const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * cache_stride + sl;
                if (w == 1u) {
                    if (acc_cur) {
                        vec_xor_range<Ops>(d0, base_a, sl_len);
                        vec_xor_range<Ops>(d1, base_a + half, sl_len);
                    } else {
                        vec_copy_range<Ops>(d0, base_a, sl_len);
                        vec_copy_range<Ops>(d1, base_a + half, sl_len);
                        acc_cur = true;
                    }
                    continue;
                }
                p_s[n_p] = base_a;
                p_c[n_p] = w;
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
    for (size_t sl = 0u; sl < half; sl += kSlab) {
        const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * cache_stride + sl;
            vec_mul_gf16_c16_range<Ops>(dst + sl, dst_hi + sl, base_a, base_a + half, w, sl_len, acc_cur);
            acc_cur = true;
        }
        if (!acc_cur) {
            vec_zero_range<Ops>(dst + sl, sl_len);
            vec_zero_range<Ops>(dst_hi + sl, sl_len);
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
static SERVAL_NOINLINE void impl_stream_m2_eval_cache_d3_large(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* cache_base,
    uint32_t A, const uint8_t* c8_vec, const uint16_t* w16_vec,
    size_t half, size_t cache_stride, size_t bank_stride) noexcept {
    // 32-reg ISAs (AVX-512, NEON): fused whole-packet d=3 fold+scale (lc1..lc2 hoisted once, 0 spills).
    using V = typename Ops::Vec;
    const size_t s1 = bank_stride;
    const size_t s2 = bank_stride * 2u;
    const bool all_one = (c8_vec[1] == 1u && c8_vec[2] == 1u);
    const auto lc1 = lut_of<Ops>(c8_vec[1]);
    const auto lc2 = lut_of<Ops>(c8_vec[2]);
    static constexpr size_t kSlab =
        (sizeof(typename Ops::Vec) == 16u) ? kNibbleEvalSlab : 2048u;

    for (size_t sl = 0u; sl < half; sl += kSlab) {
        const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
        uint8_t* const d0 = dst + sl;
        uint8_t* const d1 = dst_hi + sl;
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a) * cache_stride + sl;
            const uint8_t* const p0h = p0 + half;
            const bool acc_a = acc_cur;
            acc_cur = true;
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const auto l0 = lut_of<Ops>(b0);
            const auto l1 = lut_of<Ops>(kNibble.a20[b1]);
            const auto l2 = lut_of<Ops>(static_cast<uint8_t>(b0 ^ b1));

            size_t off = 0u;
            for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                V f0, f1;
                if (all_one) {
                    f0 = Ops::vxor3(Ops::loadu(p0 + off), Ops::loadu(p0 + s1 + off), Ops::loadu(p0 + s2 + off));
                    f1 = Ops::vxor3(Ops::loadu(p0h + off), Ops::loadu(p0h + s1 + off), Ops::loadu(p0h + s2 + off));
                } else {
                    f0 = Ops::madd_split(Ops::madd_split(Ops::loadu(p0 + off), Ops::split(Ops::loadu(p0 + s1 + off)), lc1),
                                         Ops::split(Ops::loadu(p0 + s2 + off)), lc2);
                    nibble_vec_fence(f0);
                    f1 = Ops::madd_split(Ops::madd_split(Ops::loadu(p0h + off), Ops::split(Ops::loadu(p0h + s1 + off)), lc1),
                                         Ops::split(Ops::loadu(p0h + s2 + off)), lc2);
                    nibble_vec_fence(f1);
                }
                if (w == 1u) {
                    Ops::storeu(d0 + off, acc_a ? Ops::vxor(Ops::loadu(d0 + off), f0) : f0);
                    Ops::storeu(d1 + off, acc_a ? Ops::vxor(Ops::loadu(d1 + off), f1) : f1);
                } else {
                    const auto sp0 = Ops::split(f0);
                    const auto sp1 = Ops::split(f1);
                    const auto sps = Ops::split_xor(sp0, sp1);
                    if (acc_a) {
                        V a0 = Ops::loadu(d0 + off);
                        V a1 = Ops::loadu(d1 + off);
                        Ops::madd_split_both(a0, a1, sp0, l0);
                        Ops::storeu(d0 + off, Ops::madd_split(a0, sp1, l1));
                        Ops::storeu(d1 + off, Ops::madd_split(a1, sps, l2));
                    } else {
                        const V m = Ops::mul_split(sp0, l0);
                        Ops::storeu(d0 + off, Ops::madd_split(m, sp1, l1));
                        Ops::storeu(d1 + off, Ops::madd_split(m, sps, l2));
                    }
                }
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < sl_len) {
                    const auto mk = Ops::tail_mask(sl_len - off);
                    V f0, f1;
                    if (all_one) {
                        f0 = Ops::vxor3(Ops::maskz_loadu(mk, p0 + off), Ops::maskz_loadu(mk, p0 + s1 + off),
                                        Ops::maskz_loadu(mk, p0 + s2 + off));
                        f1 = Ops::vxor3(Ops::maskz_loadu(mk, p0h + off), Ops::maskz_loadu(mk, p0h + s1 + off),
                                        Ops::maskz_loadu(mk, p0h + s2 + off));
                    } else {
                        f0 = Ops::madd_split(Ops::madd_split(Ops::maskz_loadu(mk, p0 + off),
                                                             Ops::split(Ops::maskz_loadu(mk, p0 + s1 + off)), lc1),
                                             Ops::split(Ops::maskz_loadu(mk, p0 + s2 + off)), lc2);
                        nibble_vec_fence(f0);
                        f1 = Ops::madd_split(Ops::madd_split(Ops::maskz_loadu(mk, p0h + off),
                                                             Ops::split(Ops::maskz_loadu(mk, p0h + s1 + off)), lc1),
                                             Ops::split(Ops::maskz_loadu(mk, p0h + s2 + off)), lc2);
                        nibble_vec_fence(f1);
                    }
                    if (w == 1u) {
                        Ops::mask_storeu(d0 + off, mk, acc_a ? Ops::vxor(Ops::maskz_loadu(mk, d0 + off), f0) : f0);
                        Ops::mask_storeu(d1 + off, mk, acc_a ? Ops::vxor(Ops::maskz_loadu(mk, d1 + off), f1) : f1);
                    } else {
                        const auto sp0 = Ops::split(f0);
                        const auto sp1 = Ops::split(f1);
                        const auto sps = Ops::split_xor(sp0, sp1);
                        const auto l0t = lut_streamed_of<Ops>(b0);
                        const auto l1t = lut_streamed_of<Ops>(kNibble.a20[b1]);
                        const auto l2t = lut_streamed_of<Ops>(static_cast<uint8_t>(b0 ^ b1));
                        if (acc_a) {
                            V a0 = Ops::maskz_loadu(mk, d0 + off);
                            V a1 = Ops::maskz_loadu(mk, d1 + off);
                            Ops::madd_split_both(a0, a1, sp0, l0t);
                            Ops::mask_storeu(d0 + off, mk, Ops::madd_split(a0, sp1, l1t));
                            Ops::mask_storeu(d1 + off, mk, Ops::madd_split(a1, sps, l2t));
                        } else {
                            const V m = Ops::mul_split(sp0, l0t);
                            Ops::mask_storeu(d0 + off, mk, Ops::madd_split(m, sp1, l1t));
                            Ops::mask_storeu(d1 + off, mk, Ops::madd_split(m, sps, l2t));
                        }
                    }
                }
            } else {
                for (; off < sl_len; ++off) {
                    const uint8_t f0 = static_cast<uint8_t>(p0[off] ^ gf8_mul_rt(p0[s1 + off], c8_vec[1]) ^
                                                            gf8_mul_rt(p0[s2 + off], c8_vec[2]));
                    const uint8_t f1 = static_cast<uint8_t>(p0h[off] ^ gf8_mul_rt(p0h[s1 + off], c8_vec[1]) ^
                                                            gf8_mul_rt(p0h[s2 + off], c8_vec[2]));
                    const uint8_t m = gf8_mul_rt(f0, b0);
                    const uint8_t r0 = static_cast<uint8_t>(m ^ gf8_mul_rt(f1, kNibble.a20[b1]));
                    const uint8_t r1 = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(f0 ^ f1),
                                                                           static_cast<uint8_t>(b0 ^ b1)));
                    d0[off] = acc_a ? static_cast<uint8_t>(d0[off] ^ r0) : r0;
                    d1[off] = acc_a ? static_cast<uint8_t>(d1[off] ^ r1) : r1;
                }
            }
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE void impl_stream_m2_eval_cache_d5_large_all_one(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* cache_base,
    uint32_t A, const uint16_t* w16_vec,
    size_t half, size_t cache_stride, size_t bank_stride) noexcept {
    using V = typename Ops::Vec;
    const size_t s1 = bank_stride;
    const size_t s2 = bank_stride * 2u;
    const size_t s3 = bank_stride * 3u;
    const size_t s4 = bank_stride * 4u;
    static constexpr size_t kSlab =
        (sizeof(typename Ops::Vec) == 16u) ? kNibbleEvalSlab : 2048u;

    for (size_t sl = 0u; sl < half; sl += kSlab) {
        const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
        uint8_t* const d0 = dst + sl;
        uint8_t* const d1 = dst_hi + sl;
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a) * cache_stride + sl;
            const uint8_t* const p0h = p0 + half;
            const bool acc_a = acc_cur;
            acc_cur = true;
            if (w == 1u) {
                size_t off = 0u;
                for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                    const V f0 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0 + off), Ops::loadu(p0 + s1 + off),
                                                       Ops::loadu(p0 + s2 + off)),
                                            Ops::loadu(p0 + s3 + off), Ops::loadu(p0 + s4 + off));
                    const V f1 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0h + off), Ops::loadu(p0h + s1 + off),
                                                       Ops::loadu(p0h + s2 + off)),
                                            Ops::loadu(p0h + s3 + off), Ops::loadu(p0h + s4 + off));
                    Ops::storeu(d0 + off, acc_a ? Ops::vxor(Ops::loadu(d0 + off), f0) : f0);
                    Ops::storeu(d1 + off, acc_a ? Ops::vxor(Ops::loadu(d1 + off), f1) : f1);
                }
                if constexpr (Ops::kHasMaskedTail) {
                    if (off < sl_len) {
                        const auto mk = Ops::tail_mask(sl_len - off);
                        const V f0 = Ops::vxor3(Ops::vxor3(Ops::maskz_loadu(mk, p0 + off), Ops::maskz_loadu(mk, p0 + s1 + off),
                                                           Ops::maskz_loadu(mk, p0 + s2 + off)),
                                                Ops::maskz_loadu(mk, p0 + s3 + off), Ops::maskz_loadu(mk, p0 + s4 + off));
                        const V f1 = Ops::vxor3(Ops::vxor3(Ops::maskz_loadu(mk, p0h + off), Ops::maskz_loadu(mk, p0h + s1 + off),
                                                           Ops::maskz_loadu(mk, p0h + s2 + off)),
                                                Ops::maskz_loadu(mk, p0h + s3 + off), Ops::maskz_loadu(mk, p0h + s4 + off));
                        Ops::mask_storeu(d0 + off, mk, acc_a ? Ops::vxor(Ops::maskz_loadu(mk, d0 + off), f0) : f0);
                        Ops::mask_storeu(d1 + off, mk, acc_a ? Ops::vxor(Ops::maskz_loadu(mk, d1 + off), f1) : f1);
                    }
                } else {
                    for (; off < sl_len; ++off) {
                        const uint8_t f0 = static_cast<uint8_t>(p0[off] ^ p0[s1 + off] ^ p0[s2 + off] ^ p0[s3 + off] ^ p0[s4 + off]);
                        const uint8_t f1 = static_cast<uint8_t>(p0h[off] ^ p0h[s1 + off] ^ p0h[s2 + off] ^ p0h[s3 + off] ^ p0h[s4 + off]);
                        d0[off] = acc_a ? static_cast<uint8_t>(d0[off] ^ f0) : f0;
                        d1[off] = acc_a ? static_cast<uint8_t>(d1[off] ^ f1) : f1;
                    }
                }
                continue;
            }
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const auto l0 = lut_of<Ops>(b0);
            const auto l1 = lut_of<Ops>(kNibble.a20[b1]);
            const auto l2 = lut_of<Ops>(static_cast<uint8_t>(b0 ^ b1));
            size_t off = 0u;
            for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                const V f0 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0 + off), Ops::loadu(p0 + s1 + off),
                                                   Ops::loadu(p0 + s2 + off)),
                                        Ops::loadu(p0 + s3 + off), Ops::loadu(p0 + s4 + off));
                const V f1 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0h + off), Ops::loadu(p0h + s1 + off),
                                                   Ops::loadu(p0h + s2 + off)),
                                        Ops::loadu(p0h + s3 + off), Ops::loadu(p0h + s4 + off));
                const auto sp0 = Ops::split(f0);
                const auto sp1 = Ops::split(f1);
                const auto sps = Ops::split_xor(sp0, sp1);
                if (acc_a) {
                    V a0 = Ops::loadu(d0 + off);
                    V a1 = Ops::loadu(d1 + off);
                    Ops::madd_split_both(a0, a1, sp0, l0);
                    Ops::storeu(d0 + off, Ops::madd_split(a0, sp1, l1));
                    Ops::storeu(d1 + off, Ops::madd_split(a1, sps, l2));
                } else {
                    const V m = Ops::mul_split(sp0, l0);
                    Ops::storeu(d0 + off, Ops::madd_split(m, sp1, l1));
                    Ops::storeu(d1 + off, Ops::madd_split(m, sps, l2));
                }
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < sl_len) {
                    const auto mk = Ops::tail_mask(sl_len - off);
                    const V f0 = Ops::vxor3(Ops::vxor3(Ops::maskz_loadu(mk, p0 + off), Ops::maskz_loadu(mk, p0 + s1 + off),
                                                       Ops::maskz_loadu(mk, p0 + s2 + off)),
                                            Ops::maskz_loadu(mk, p0 + s3 + off), Ops::maskz_loadu(mk, p0 + s4 + off));
                    const V f1 = Ops::vxor3(Ops::vxor3(Ops::maskz_loadu(mk, p0h + off), Ops::maskz_loadu(mk, p0h + s1 + off),
                                                       Ops::maskz_loadu(mk, p0h + s2 + off)),
                                            Ops::maskz_loadu(mk, p0h + s3 + off), Ops::maskz_loadu(mk, p0h + s4 + off));
                    const auto sp0 = Ops::split(f0);
                    const auto sp1 = Ops::split(f1);
                    const auto sps = Ops::split_xor(sp0, sp1);
                    if (acc_a) {
                        V a0 = Ops::maskz_loadu(mk, d0 + off);
                        V a1 = Ops::maskz_loadu(mk, d1 + off);
                        Ops::madd_split_both(a0, a1, sp0, l0);
                        Ops::mask_storeu(d0 + off, mk, Ops::madd_split(a0, sp1, l1));
                        Ops::mask_storeu(d1 + off, mk, Ops::madd_split(a1, sps, l2));
                    } else {
                        const V m = Ops::mul_split(sp0, l0);
                        Ops::mask_storeu(d0 + off, mk, Ops::madd_split(m, sp1, l1));
                        Ops::mask_storeu(d1 + off, mk, Ops::madd_split(m, sps, l2));
                    }
                }
            } else {
                for (; off < sl_len; ++off) {
                    const uint8_t f0 = static_cast<uint8_t>(p0[off] ^ p0[s1 + off] ^ p0[s2 + off] ^ p0[s3 + off] ^ p0[s4 + off]);
                    const uint8_t f1 = static_cast<uint8_t>(p0h[off] ^ p0h[s1 + off] ^ p0h[s2 + off] ^ p0h[s3 + off] ^ p0h[s4 + off]);
                    const uint8_t m = gf8_mul_rt(f0, b0);
                    const uint8_t r0 = static_cast<uint8_t>(m ^ gf8_mul_rt(f1, kNibble.a20[b1]));
                    const uint8_t r1 = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(f0 ^ f1),
                                                                           static_cast<uint8_t>(b0 ^ b1)));
                    d0[off] = acc_a ? static_cast<uint8_t>(d0[off] ^ r0) : r0;
                    d1[off] = acc_a ? static_cast<uint8_t>(d1[off] ^ r1) : r1;
                }
            }
        }
    }
}

template <typename Ops, bool ClassMajor>
static SERVAL_NOINLINE void impl_stream_m2_eval_cache_d5_large_general(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* cache_base,
    uint32_t A, const uint8_t* c8_vec, const uint16_t* w16_vec,
    size_t half, size_t cache_stride, size_t bank_stride) noexcept {
    // 32-reg ISAs (AVX-512, NEON): whole-packet branchless fused d=5 fold+scale (lc1..lc4 hoisted once, 0 spills!).
    using V = typename Ops::Vec;
    const size_t s1 = bank_stride;
    const size_t s2 = bank_stride * 2u;
    const size_t s3 = bank_stride * 3u;
    const size_t s4 = bank_stride * 4u;
    const auto lc1 = lut_of<Ops>(c8_vec[1]);
    const auto lc2 = lut_of<Ops>(c8_vec[2]);
    const auto lc3 = lut_of<Ops>(c8_vec[3]);
    const auto lc4 = lut_of<Ops>(c8_vec[4]);
    static constexpr size_t kSlab =
        (sizeof(typename Ops::Vec) == 16u) ? kNibbleEvalSlab : 2048u;

    for (size_t sl = 0u; sl < half; sl += kSlab) {
        const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
        uint8_t* const d0 = dst + sl;
        uint8_t* const d1 = dst_hi + sl;
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const size_t a_mul = ClassMajor ? static_cast<size_t>(a * 5u) : static_cast<size_t>(a);
            const uint8_t* const p0 = cache_base + a_mul * cache_stride + sl;
            const uint8_t* const p0h = p0 + half;
            const bool acc_a = acc_cur;
            acc_cur = true;
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const auto l0 = lut_of<Ops>(b0);
            const auto l1 = lut_of<Ops>(kNibble.a20[b1]);
            const auto l2 = lut_of<Ops>(static_cast<uint8_t>(b0 ^ b1));

            size_t off = 0u;
            for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                V f0 = Ops::loadu(p0 + off);
                f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s1 + off)), lc1);
                f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s2 + off)), lc2);
                f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s3 + off)), lc3);
                f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s4 + off)), lc4);
                nibble_vec_fence(f0);
                V f1 = Ops::loadu(p0h + off);
                f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s1 + off)), lc1);
                f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s2 + off)), lc2);
                f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s3 + off)), lc3);
                f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s4 + off)), lc4);
                nibble_vec_fence(f1);

                const auto sp0 = Ops::split(f0);
                const auto sp1 = Ops::split(f1);
                const auto sps = Ops::split_xor(sp0, sp1);
                if (acc_a) {
                    V a0 = Ops::loadu(d0 + off);
                    V a1 = Ops::loadu(d1 + off);
                    Ops::madd_split_both(a0, a1, sp0, l0);
                    Ops::storeu(d0 + off, Ops::madd_split(a0, sp1, l1));
                    Ops::storeu(d1 + off, Ops::madd_split(a1, sps, l2));
                } else {
                    const V m = Ops::mul_split(sp0, l0);
                    Ops::storeu(d0 + off, Ops::madd_split(m, sp1, l1));
                    Ops::storeu(d1 + off, Ops::madd_split(m, sps, l2));
                }
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < sl_len) {
                    const auto mk = Ops::tail_mask(sl_len - off);
                    V f0 = Ops::maskz_loadu(mk, p0 + off);
                    f0 = Ops::madd_split(f0, Ops::split(Ops::maskz_loadu(mk, p0 + s1 + off)), lc1);
                    f0 = Ops::madd_split(f0, Ops::split(Ops::maskz_loadu(mk, p0 + s2 + off)), lc2);
                    f0 = Ops::madd_split(f0, Ops::split(Ops::maskz_loadu(mk, p0 + s3 + off)), lc3);
                    f0 = Ops::madd_split(f0, Ops::split(Ops::maskz_loadu(mk, p0 + s4 + off)), lc4);
                    nibble_vec_fence(f0);
                    V f1 = Ops::maskz_loadu(mk, p0h + off);
                    f1 = Ops::madd_split(f1, Ops::split(Ops::maskz_loadu(mk, p0h + s1 + off)), lc1);
                    f1 = Ops::madd_split(f1, Ops::split(Ops::maskz_loadu(mk, p0h + s2 + off)), lc2);
                    f1 = Ops::madd_split(f1, Ops::split(Ops::maskz_loadu(mk, p0h + s3 + off)), lc3);
                    f1 = Ops::madd_split(f1, Ops::split(Ops::maskz_loadu(mk, p0h + s4 + off)), lc4);
                    nibble_vec_fence(f1);

                    const auto sp0 = Ops::split(f0);
                    const auto sp1 = Ops::split(f1);
                    const auto sps = Ops::split_xor(sp0, sp1);
                    const auto l0t = lut_streamed_of<Ops>(b0);
                    const auto l1t = lut_streamed_of<Ops>(kNibble.a20[b1]);
                    const auto l2t = lut_streamed_of<Ops>(static_cast<uint8_t>(b0 ^ b1));
                    if (acc_a) {
                        V a0 = Ops::maskz_loadu(mk, d0 + off);
                        V a1 = Ops::maskz_loadu(mk, d1 + off);
                        Ops::madd_split_both(a0, a1, sp0, l0t);
                        Ops::mask_storeu(d0 + off, mk, Ops::madd_split(a0, sp1, l1t));
                        Ops::mask_storeu(d1 + off, mk, Ops::madd_split(a1, sps, l2t));
                    } else {
                        const V m = Ops::mul_split(sp0, l0t);
                        Ops::mask_storeu(d0 + off, mk, Ops::madd_split(m, sp1, l1t));
                        Ops::mask_storeu(d1 + off, mk, Ops::madd_split(m, sps, l2t));
                    }
                }
            } else {
                for (; off < sl_len; ++off) {
                    uint8_t f0 = p0[off], f1 = p0h[off];
                    for (uint32_t k = 1u; k < 5u; ++k) {
                        f0 = static_cast<uint8_t>(f0 ^ gf8_mul_rt(p0[k * bank_stride + off], c8_vec[k]));
                        f1 = static_cast<uint8_t>(f1 ^ gf8_mul_rt(p0h[k * bank_stride + off], c8_vec[k]));
                    }
                    const uint8_t m = gf8_mul_rt(f0, b0);
                    const uint8_t r0 = static_cast<uint8_t>(m ^ gf8_mul_rt(f1, kNibble.a20[b1]));
                    const uint8_t r1 = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(f0 ^ f1),
                                                                           static_cast<uint8_t>(b0 ^ b1)));
                    d0[off] = acc_a ? static_cast<uint8_t>(d0[off] ^ r0) : r0;
                    d1[off] = acc_a ? static_cast<uint8_t>(d1[off] ^ r1) : r1;
                }
            }
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE void m2_eval_cache_strip_fallback(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* cache_base,
    uint32_t A, uint32_t d_lim, const uint8_t* c8_vec, const uint16_t* w16_vec,
    size_t half, size_t cache_stride, size_t stride_A) noexcept {
    using V = typename Ops::Vec;
    static constexpr size_t kSlab =
        (sizeof(typename Ops::Vec) == 16u) ? kNibbleEvalSlab : 2048u;

    for (size_t sl = 0u; sl < half; sl += kSlab) {
        const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
        uint8_t* const d0 = dst + sl;
        uint8_t* const d1 = dst_hi + sl;
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a) * cache_stride + sl;
            const uint8_t* const p0h = p0 + half;
            const bool acc_a = acc_cur;
            acc_cur = true;
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const auto l0 = lut_streamed_of<Ops>(b0);
            const auto l1 = lut_streamed_of<Ops>(kNibble.a20[b1]);
            const auto l2 = lut_streamed_of<Ops>(static_cast<uint8_t>(b0 ^ b1));

            size_t off = 0u;
            for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                V f0 = Ops::loadu(p0 + off);
                V f1 = Ops::loadu(p0h + off);
                for (uint32_t k = 1u; k < d_lim; ++k) {
                    const uint8_t ck = c8_vec[k];
                    if (ck == 0u) continue;
                    const auto lck = lut_streamed_of<Ops>(ck);
                    const size_t sk = static_cast<size_t>(k) * stride_A + off;
                    f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + sk)), lck);
                    f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + sk)), lck);
                }
                const auto sp0 = Ops::split(f0);
                const auto sp1 = Ops::split(f1);
                const auto sps = Ops::split_xor(sp0, sp1);
                if (acc_a) {
                    V a0 = Ops::loadu(d0 + off);
                    V a1 = Ops::loadu(d1 + off);
                    Ops::madd_split_both(a0, a1, sp0, l0);
                    Ops::storeu(d0 + off, Ops::madd_split(a0, sp1, l1));
                    Ops::storeu(d1 + off, Ops::madd_split(a1, sps, l2));
                } else {
                    const V m = Ops::mul_split(sp0, l0);
                    Ops::storeu(d0 + off, Ops::madd_split(m, sp1, l1));
                    Ops::storeu(d1 + off, Ops::madd_split(m, sps, l2));
                }
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < sl_len) {
                    const auto mk = Ops::tail_mask(sl_len - off);
                    V f0 = Ops::maskz_loadu(mk, p0 + off);
                    V f1 = Ops::maskz_loadu(mk, p0h + off);
                    for (uint32_t k = 1u; k < d_lim; ++k) {
                        const uint8_t ck = c8_vec[k];
                        if (ck == 0u) continue;
                        const auto lck = lut_streamed_of<Ops>(ck);
                        const size_t sk = static_cast<size_t>(k) * stride_A + off;
                        f0 = Ops::madd_split(f0, Ops::split(Ops::maskz_loadu(mk, p0 + sk)), lck);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::maskz_loadu(mk, p0h + sk)), lck);
                    }
                    const auto sp0 = Ops::split(f0);
                    const auto sp1 = Ops::split(f1);
                    const auto sps = Ops::split_xor(sp0, sp1);
                    if (acc_a) {
                        V a0 = Ops::maskz_loadu(mk, d0 + off);
                        V a1 = Ops::maskz_loadu(mk, d1 + off);
                        Ops::madd_split_both(a0, a1, sp0, l0);
                        Ops::mask_storeu(d0 + off, mk, Ops::madd_split(a0, sp1, l1));
                        Ops::mask_storeu(d1 + off, mk, Ops::madd_split(a1, sps, l2));
                    } else {
                        const V m = Ops::mul_split(sp0, l0);
                        Ops::mask_storeu(d0 + off, mk, Ops::madd_split(m, sp1, l1));
                        Ops::mask_storeu(d1 + off, mk, Ops::madd_split(m, sps, l2));
                    }
                }
            } else {
                for (; off < sl_len; ++off) {
                    uint8_t f0 = p0[off], f1 = p0h[off];
                    for (uint32_t k = 1u; k < d_lim; ++k) {
                        const uint8_t ck = c8_vec[k];
                        if (ck == 0u) continue;
                        const size_t sk = static_cast<size_t>(k) * stride_A + off;
                        f0 = static_cast<uint8_t>(f0 ^ gf8_mul_rt(p0[sk], ck));
                        f1 = static_cast<uint8_t>(f1 ^ gf8_mul_rt(p0h[sk], ck));
                    }
                    const uint8_t m = gf8_mul_rt(f0, b0);
                    const uint8_t r0 = static_cast<uint8_t>(m ^ gf8_mul_rt(f1, kNibble.a20[b1]));
                    const uint8_t r1 = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(f0 ^ f1),
                                                                           static_cast<uint8_t>(b0 ^ b1)));
                    d0[off] = acc_a ? static_cast<uint8_t>(d0[off] ^ r0) : r0;
                    d1[off] = acc_a ? static_cast<uint8_t>(d1[off] ^ r1) : r1;
                }
            }
        }
        if (!acc_cur) {
            vec_zero_range<Ops>(d0, sl_len);
            vec_zero_range<Ops>(d1, sl_len);
        }
    }
}

template <typename Ops>
static inline void impl_stream_m2_eval_cache(uint8_t* dst, const uint8_t* cache_base,
                                             uint32_t A, uint32_t d,
                                             const uint8_t* c8_vec, const uint16_t* w16_vec,
                                             size_t coded_bytes, size_t cache_stride) noexcept {
    if (coded_bytes == 0u) return;
    if (d == 0u || A == 0u) {
        vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    if (d == 1u) {
        impl_stream_m2_eval_cache_d1<Ops>(dst, cache_base, A, w16_vec, coded_bytes, cache_stride);
        return;
    }
    bool any_nz = false;
    for (uint32_t a = 0u; a < A; ++a) {
        if (w16_vec[a] != 0u) {
            any_nz = true;
            break;
        }
    }
    if (!any_nz) {
        vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }

    const size_t half = coded_bytes >> 1u;
    const size_t stride_A = static_cast<size_t>(A) * cache_stride;
    uint8_t* const dst_hi = dst + half;
    const uint32_t d_lim = (d < 8u) ? d : 8u;

    if constexpr (Ops::kLargeRegFile) {
        if (d_lim == 3u) {
            impl_stream_m2_eval_cache_d3_large<Ops>(
                dst, dst_hi, cache_base, A, c8_vec, w16_vec, half, cache_stride, stride_A);
            return;
        }
#if defined(__aarch64__) || defined(_M_ARM64)
        static constexpr bool kHas32VecRegsForD5 = (sizeof(typename Ops::Vec) == 16u);
#else
        static constexpr bool kHas32VecRegsForD5 = (sizeof(typename Ops::Vec) == 64u);
#endif
        if constexpr (kHas32VecRegsForD5) {
            if (d_lim == 5u) {
                if (c8_vec[1] == 1u && c8_vec[2] == 1u && c8_vec[3] == 1u && c8_vec[4] == 1u) {
                    impl_stream_m2_eval_cache_d5_large_all_one<Ops>(
                        dst, dst_hi, cache_base, A, w16_vec, half, cache_stride, stride_A);
                } else {
                    impl_stream_m2_eval_cache_d5_large_general<Ops, false>(
                        dst, dst_hi, cache_base, A, c8_vec, w16_vec, half, cache_stride, stride_A);
                }
                return;
            }
        }
    }

    m2_eval_cache_strip_fallback<Ops>(dst, dst_hi, cache_base, A, d_lim, c8_vec, w16_vec, half, cache_stride, stride_A);
}

template <typename Ops>
static inline void impl_stream_m2_eval_cache_cm_d5_large_general(
    uint8_t* dst, const uint8_t* cache_base, uint32_t A,
    const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes, size_t cache_stride) noexcept {
    const size_t half = coded_bytes >> 1u;
    impl_stream_m2_eval_cache_d5_large_general<Ops, true>(
        dst, dst + half, cache_base, A, c8_vec, w16_vec, half, cache_stride, cache_stride);
}

template <typename Ops>
static inline void impl_stream_m2_eval_cache_cm_d5(uint8_t* dst, const uint8_t* cache_base,
                                                   uint32_t A, const uint8_t* c8_vec,
                                                   const uint16_t* w16_vec,
                                                   size_t coded_bytes, size_t cache_stride) noexcept {
    if (coded_bytes == 0u) return;
    if (A == 0u) {
        vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    bool any_nz = false;
    for (uint32_t a = 0u; a < A; ++a) {
        if (w16_vec[a] != 0u) {
            any_nz = true;
            break;
        }
    }
    if (!any_nz) {
        vec_zero_range<Ops>(dst, coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;
    const size_t s1 = cache_stride;
    const size_t s2 = cache_stride * 2u;
    const size_t s3 = cache_stride * 3u;
    const size_t s4 = cache_stride * 4u;
    const bool all_one = (c8_vec[1] == 1u && c8_vec[2] == 1u && c8_vec[3] == 1u && c8_vec[4] == 1u);
    using V = typename Ops::Vec;

    if (all_one) {
        // Class-outer, L1D-slab inner: hoists w16 LUTs ONCE per class, 0 stack buffers, 0 spills!
        static constexpr size_t kSlab =
            (Ops::kLargeRegFile && sizeof(typename Ops::Vec) == 16u) ? kNibbleEvalSlab : 2048u;
        for (size_t sl = 0u; sl < half; sl += kSlab) {
            const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
            uint8_t* const d0 = dst + sl;
            uint8_t* const d1 = dst_hi + sl;
            bool acc_cur = false;
            for (uint32_t a = 0u; a < A; ++a) {
                const uint16_t w = w16_vec[a];
                if (w == 0u) continue;
                const uint8_t* const p0 = cache_base + static_cast<size_t>(a * 5u) * cache_stride + sl;
                const uint8_t* const p0h = p0 + half;
                const bool acc_a = acc_cur;
                acc_cur = true;
                if (w == 1u) {
                    size_t off = 0u;
                    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                        const V f0 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0 + off), Ops::loadu(p0 + s1 + off), Ops::loadu(p0 + s2 + off)),
                                                Ops::loadu(p0 + s3 + off), Ops::loadu(p0 + s4 + off));
                        const V f1 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0h + off), Ops::loadu(p0h + s1 + off), Ops::loadu(p0h + s2 + off)),
                                                Ops::loadu(p0h + s3 + off), Ops::loadu(p0h + s4 + off));
                        Ops::storeu(d0 + off, acc_a ? Ops::vxor(Ops::loadu(d0 + off), f0) : f0);
                        Ops::storeu(d1 + off, acc_a ? Ops::vxor(Ops::loadu(d1 + off), f1) : f1);
                    }
                    for (; off < sl_len; ++off) {
                        const uint8_t f0 = static_cast<uint8_t>(p0[off] ^ p0[s1 + off] ^ p0[s2 + off] ^ p0[s3 + off] ^ p0[s4 + off]);
                        const uint8_t f1 = static_cast<uint8_t>(p0h[off] ^ p0h[s1 + off] ^ p0h[s2 + off] ^ p0h[s3 + off] ^ p0h[s4 + off]);
                        d0[off] = acc_a ? static_cast<uint8_t>(d0[off] ^ f0) : f0;
                        d1[off] = acc_a ? static_cast<uint8_t>(d1[off] ^ f1) : f1;
                    }
                } else {
                    const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                    const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                    const auto l0 = lut_streamed_of<Ops>(b0);
                    const auto l1 = lut_streamed_of<Ops>(kNibble.a20[b1]);
                    const auto l2 = lut_streamed_of<Ops>(static_cast<uint8_t>(b0 ^ b1));
                    size_t off = 0u;
                    if (acc_a) {
                        for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                            const V f0 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0 + off), Ops::loadu(p0 + s1 + off), Ops::loadu(p0 + s2 + off)),
                                                    Ops::loadu(p0 + s3 + off), Ops::loadu(p0 + s4 + off));
                            const V f1 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0h + off), Ops::loadu(p0h + s1 + off), Ops::loadu(p0h + s2 + off)),
                                                    Ops::loadu(p0h + s3 + off), Ops::loadu(p0h + s4 + off));
                            const auto sp0 = Ops::split(f0);
                            const auto sp1 = Ops::split(f1);
                            const V m = Ops::mul_split(sp0, l0);
                            Ops::storeu(d0 + off, Ops::madd_split(Ops::vxor(Ops::loadu(d0 + off), m), sp1, l1));
                            Ops::storeu(d1 + off, Ops::madd_split(Ops::vxor(Ops::loadu(d1 + off), m), Ops::split_xor(sp0, sp1), l2));
                        }
                        for (; off < sl_len; ++off) {
                            const uint8_t f0 = static_cast<uint8_t>(p0[off] ^ p0[s1 + off] ^ p0[s2 + off] ^ p0[s3 + off] ^ p0[s4 + off]);
                            const uint8_t f1 = static_cast<uint8_t>(p0h[off] ^ p0h[s1 + off] ^ p0h[s2 + off] ^ p0h[s3 + off] ^ p0h[s4 + off]);
                            const uint8_t m = gf8_mul_rt(f0, b0);
                            d0[off] = static_cast<uint8_t>(d0[off] ^ m ^ gf8_mul_rt(f1, kNibble.a20[b1]));
                            d1[off] = static_cast<uint8_t>(d1[off] ^ m ^ gf8_mul_rt(static_cast<uint8_t>(f0 ^ f1), static_cast<uint8_t>(b0 ^ b1)));
                        }
                    } else {
                        for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                            const V f0 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0 + off), Ops::loadu(p0 + s1 + off), Ops::loadu(p0 + s2 + off)),
                                                    Ops::loadu(p0 + s3 + off), Ops::loadu(p0 + s4 + off));
                            const V f1 = Ops::vxor3(Ops::vxor3(Ops::loadu(p0h + off), Ops::loadu(p0h + s1 + off), Ops::loadu(p0h + s2 + off)),
                                                    Ops::loadu(p0h + s3 + off), Ops::loadu(p0h + s4 + off));
                            const auto sp0 = Ops::split(f0);
                            const auto sp1 = Ops::split(f1);
                            const V m = Ops::mul_split(sp0, l0);
                            Ops::storeu(d0 + off, Ops::madd_split(m, sp1, l1));
                            Ops::storeu(d1 + off, Ops::madd_split(m, Ops::split_xor(sp0, sp1), l2));
                        }
                        for (; off < sl_len; ++off) {
                            const uint8_t f0 = static_cast<uint8_t>(p0[off] ^ p0[s1 + off] ^ p0[s2 + off] ^ p0[s3 + off] ^ p0[s4 + off]);
                            const uint8_t f1 = static_cast<uint8_t>(p0h[off] ^ p0h[s1 + off] ^ p0h[s2 + off] ^ p0h[s3 + off] ^ p0h[s4 + off]);
                            const uint8_t m = gf8_mul_rt(f0, b0);
                            d0[off] = static_cast<uint8_t>(m ^ gf8_mul_rt(f1, kNibble.a20[b1]));
                            d1[off] = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(f0 ^ f1), static_cast<uint8_t>(b0 ^ b1)));
                        }
                    }
                }
            }
        }
        return;
    }

    if constexpr (Ops::kLargeRegFile) {
        impl_stream_m2_eval_cache_cm_d5_large_general<Ops>(dst, cache_base, A, c8_vec, w16_vec, coded_bytes, cache_stride);
        return;
    }

    // 16-reg ISAs (AVX2, SSSE3) with !all_one:
    // 2-stage L1D-hot 512B/plane strip (1 KiB total): Pass 1 folds lo then hi (8 LUT regs, 0 spills!),
    // Pass 2 scales by w16 into dst (6 LUT regs, 0 spills!). Hoists w16 ONCE per class!
    static constexpr size_t kStrip = 512u;
    alignas(64) uint8_t fold_lo[kStrip];
    alignas(64) uint8_t fold_hi[kStrip];
    uint8_t* fl_ptr = fold_lo;
    uint8_t* fh_ptr = fold_hi;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(fl_ptr), "+r"(fh_ptr));
#endif
    for (size_t sl = 0u; sl < half; sl += kStrip) {
        const size_t sl_len = (half - sl > kStrip) ? kStrip : (half - sl);
        uint8_t* const d0 = dst + sl;
        uint8_t* const d1 = dst_hi + sl;
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a * 5u) * cache_stride + sl;
            const uint8_t* const p0h = p0 + half;
            {
                const auto lc1 = lut_of<Ops>(c8_vec[1]);
                const auto lc2 = lut_of<Ops>(c8_vec[2]);
                const uint8_t c3 = c8_vec[3];
                const uint8_t c4 = c8_vec[4];
                size_t off = 0u;
                if constexpr (Ops::kLargeRegFile) {
                    const auto lc3 = lut_of<Ops>(c3);
                    const auto lc4 = lut_of<Ops>(c4);
                    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                        V f0 = Ops::loadu(p0 + off);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s1 + off)), lc1);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s2 + off)), lc2);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s3 + off)), lc3);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s4 + off)), lc4);
                        Ops::storeu(fl_ptr + off, f0);
                    }
                    off = 0u;
                    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                        V f1 = Ops::loadu(p0h + off);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s1 + off)), lc1);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s2 + off)), lc2);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s3 + off)), lc3);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s4 + off)), lc4);
                        Ops::storeu(fh_ptr + off, f1);
                    }
                } else if constexpr (Ops::kW >= 32u) {
                    const auto lc3 = lut_of<Ops>(c3);
                    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                        V f0 = Ops::loadu(p0 + off);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s1 + off)), lc1);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s2 + off)), lc2);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s3 + off)), lc3);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s4 + off)), lut_streamed_of<Ops>(c4));
                        Ops::storeu(fl_ptr + off, f0);
                    }
                    off = 0u;
                    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                        V f1 = Ops::loadu(p0h + off);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s1 + off)), lc1);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s2 + off)), lc2);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s3 + off)), lc3);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s4 + off)), lut_streamed_of<Ops>(c4));
                        Ops::storeu(fh_ptr + off, f1);
                    }
                } else {
                    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                        V f0 = Ops::loadu(p0 + off);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s1 + off)), lc1);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s2 + off)), lc2);
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s3 + off)), lut_streamed_of<Ops>(c3));
                        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s4 + off)), lut_streamed_of<Ops>(c4));
                        Ops::storeu(fl_ptr + off, f0);
                    }
                    off = 0u;
                    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
                        V f1 = Ops::loadu(p0h + off);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s1 + off)), lc1);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s2 + off)), lc2);
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s3 + off)), lut_streamed_of<Ops>(c3));
                        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s4 + off)), lut_streamed_of<Ops>(c4));
                        Ops::storeu(fh_ptr + off, f1);
                    }
                }
                for (; off < sl_len; ++off) {
                    uint8_t f0 = p0[off], f1 = p0h[off];
                    for (uint32_t k = 1u; k < 5u; ++k) {
                        f0 = static_cast<uint8_t>(f0 ^ gf8_mul_rt(p0[k * cache_stride + off], c8_vec[k]));
                        f1 = static_cast<uint8_t>(f1 ^ gf8_mul_rt(p0h[k * cache_stride + off], c8_vec[k]));
                    }
                    fl_ptr[off] = f0;
                    fh_ptr[off] = f1;
                }
            }
            vec_mul_gf16_c16_range<Ops>(d0, d1, fl_ptr, fh_ptr, w, sl_len, acc_cur);
            acc_cur = true;
        }
        if (!acc_cur) {
            vec_zero_range<Ops>(d0, sl_len);
            vec_zero_range<Ops>(d1, sl_len);
        }
    }
}

// ============================================================================
// 4. Batched Per-Dst GF(2^16) Scale/Mul-Add
// ============================================================================

template <typename Ops>
static inline void impl_stream_batch_mul_add_gf16(uint8_t* const* dsts,
                                                  const uint8_t* const* srcs,
                                                  const uint16_t* c16s,
                                                  uint64_t init_mask,
                                                  uint32_t cnt,
                                                  size_t coded_bytes) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (i + 1u < cnt) {
            Ops::prefetch_r(srcs[i + 1u]);
            Ops::prefetch_r(dsts[i + 1u]);
        }
        const bool is_init = (i < 64u) && (((init_mask >> i) & 1ULL) != 0u);
        vec_mul_gf16_c16_range<Ops>(dsts[i], dsts[i] + half,
                                    srcs[i], srcs[i] + half,
                                    c16s[i], half, !is_init);
    }
}

// ============================================================================
// 5 & 6. In-Register R4 Folded-Bank d-Dst Update & In-Place Class Fold
// ============================================================================

template <typename Ops>
static inline void impl_stream_r4_add_d_gf8(uint8_t* bank_base, const uint8_t* src,
                                            const uint8_t* c8s, uint32_t init_mask,
                                            uint32_t d, size_t coded_bytes) noexcept {
    if (d == 0u || coded_bytes == 0u) return;
    const uint32_t d_lim = (d < 8u) ? d : 8u;
    using V = typename Ops::Vec;

    // Fast fused 1-pass split-once path for d <= 5 (all production R4 laws have d in {1, 3, 5}).
    if (d_lim == 5u) {
        const auto l1 = lut_of<Ops>(c8s[1]);
        const auto l2 = lut_of<Ops>(c8s[2]);
        const auto l3 = lut_of<Ops>(c8s[3]);
        const auto l4 = lut_of<Ops>(c8s[4]);
        const bool c0_one = (c8s[0] == 1u);
        uint8_t* const b0 = bank_base;
        uint8_t* const b1 = bank_base + coded_bytes;
        uint8_t* const b2 = bank_base + 2u * coded_bytes;
        uint8_t* const b3 = bank_base + 3u * coded_bytes;
        uint8_t* const b4 = bank_base + 4u * coded_bytes;
        size_t off = 0u;
        if (c0_one && init_mask == 0u) {
            for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
                const V v = Ops::loadu(src + off);
                const auto sp = Ops::split(v);
                Ops::storeu(b0 + off, Ops::vxor(Ops::loadu(b0 + off), v));
                Ops::storeu(b1 + off, Ops::madd_split(Ops::loadu(b1 + off), sp, l1));
                Ops::storeu(b2 + off, Ops::madd_split(Ops::loadu(b2 + off), sp, l2));
                Ops::storeu(b3 + off, Ops::madd_split(Ops::loadu(b3 + off), sp, l3));
                Ops::storeu(b4 + off, Ops::madd_split(Ops::loadu(b4 + off), sp, l4));
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < coded_bytes) {
                    const auto mk = Ops::tail_mask(coded_bytes - off);
                    const V v = Ops::maskz_loadu(mk, src + off);
                    const auto sp = Ops::split(v);
                    Ops::mask_storeu(b0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, b0 + off), v));
                    Ops::mask_storeu(b1 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, b1 + off), sp, l1));
                    Ops::mask_storeu(b2 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, b2 + off), sp, l2));
                    Ops::mask_storeu(b3 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, b3 + off), sp, l3));
                    Ops::mask_storeu(b4 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, b4 + off), sp, l4));
                }
                return;
            }
        } else {
            for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
                const V v = Ops::loadu(src + off);
                const auto sp = Ops::split(v);
                const V p0 = c0_one ? v : Ops::mul_split(sp, lut_of<Ops>(c8s[0]));
                Ops::storeu(b0 + off, (init_mask & 1u) ? p0 : Ops::vxor(Ops::loadu(b0 + off), p0));
                Ops::storeu(b1 + off, (init_mask & 2u) ? Ops::mul_split(sp, l1) : Ops::madd_split(Ops::loadu(b1 + off), sp, l1));
                Ops::storeu(b2 + off, (init_mask & 4u) ? Ops::mul_split(sp, l2) : Ops::madd_split(Ops::loadu(b2 + off), sp, l2));
                Ops::storeu(b3 + off, (init_mask & 8u) ? Ops::mul_split(sp, l3) : Ops::madd_split(Ops::loadu(b3 + off), sp, l3));
                Ops::storeu(b4 + off, (init_mask & 16u) ? Ops::mul_split(sp, l4) : Ops::madd_split(Ops::loadu(b4 + off), sp, l4));
            }
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t v = src[off];
            for (uint32_t h = 0u; h < 5u; ++h) {
                uint8_t* const bh = bank_base + static_cast<size_t>(h) * coded_bytes + off;
                const uint8_t p = gf8_mul_rt(v, c8s[h]);
                *bh = ((init_mask >> h) & 1u) ? p : static_cast<uint8_t>(*bh ^ p);
            }
        }
        return;
    }

    if (d_lim == 3u) {
        const auto l1 = lut_of<Ops>(c8s[1]);
        const auto l2 = lut_of<Ops>(c8s[2]);
        const bool c0_one = (c8s[0] == 1u);
        uint8_t* const b0 = bank_base;
        uint8_t* const b1 = bank_base + coded_bytes;
        uint8_t* const b2 = bank_base + 2u * coded_bytes;
        size_t off = 0u;
        if (c0_one && init_mask == 0u) {
            for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
                const V v = Ops::loadu(src + off);
                const auto sp = Ops::split(v);
                Ops::storeu(b0 + off, Ops::vxor(Ops::loadu(b0 + off), v));
                Ops::storeu(b1 + off, Ops::madd_split(Ops::loadu(b1 + off), sp, l1));
                Ops::storeu(b2 + off, Ops::madd_split(Ops::loadu(b2 + off), sp, l2));
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < coded_bytes) {
                    const auto mk = Ops::tail_mask(coded_bytes - off);
                    const V v = Ops::maskz_loadu(mk, src + off);
                    const auto sp = Ops::split(v);
                    Ops::mask_storeu(b0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, b0 + off), v));
                    Ops::mask_storeu(b1 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, b1 + off), sp, l1));
                    Ops::mask_storeu(b2 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, b2 + off), sp, l2));
                }
                return;
            }
        } else {
            for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
                const V v = Ops::loadu(src + off);
                const auto sp = Ops::split(v);
                const V p0 = c0_one ? v : Ops::mul_split(sp, lut_of<Ops>(c8s[0]));
                Ops::storeu(b0 + off, (init_mask & 1u) ? p0 : Ops::vxor(Ops::loadu(b0 + off), p0));
                Ops::storeu(b1 + off, (init_mask & 2u) ? Ops::mul_split(sp, l1) : Ops::madd_split(Ops::loadu(b1 + off), sp, l1));
                Ops::storeu(b2 + off, (init_mask & 4u) ? Ops::mul_split(sp, l2) : Ops::madd_split(Ops::loadu(b2 + off), sp, l2));
            }
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t v = src[off];
            for (uint32_t h = 0u; h < 3u; ++h) {
                uint8_t* const bh = bank_base + static_cast<size_t>(h) * coded_bytes + off;
                const uint8_t p = gf8_mul_rt(v, c8s[h]);
                *bh = ((init_mask >> h) & 1u) ? p : static_cast<uint8_t>(*bh ^ p);
            }
        }
        return;
    }

    for (uint32_t h = 0u; h < d_lim; ++h) {
        const bool init = ((init_mask >> h) & 1u) != 0u;
        vec_mul_gf8_range<Ops>(bank_base + static_cast<size_t>(h) * coded_bytes,
                               src, c8s[h], coded_bytes, !init);
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#define SERVAL_NO_TREE_VEC __attribute__((optimize("no-tree-vectorize")))
#else
#define SERVAL_NO_TREE_VEC
#endif

template <typename Ops>
static SERVAL_NOINLINE SERVAL_NO_TREE_VEC void impl_stream_r4_fold_class_gf8_generic(
    uint8_t* class_base, uint32_t d_lim, const uint8_t* rho_pows,
    size_t coded_bytes, size_t cache_stride) noexcept {
    // Non-production fallback for synthetic d not in {3, 5}: scalar loop (0 vector registers, 0 spills).
    if (d_lim > 8u) d_lim = 8u;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable) interleave(disable)
#endif
    for (size_t off = 0u; off < coded_bytes; ++off) {
        uint8_t x[8];
        for (uint32_t k = 0u; k < d_lim; ++k) x[k] = class_base[static_cast<size_t>(k) * cache_stride + off];
        for (uint32_t h = 0u; h < d_lim; ++h) {
            uint8_t fh = x[0];
            uint32_t hk = h;
            for (uint32_t k = 1u; k < d_lim; ++k) {
                fh = static_cast<uint8_t>(fh ^ ((hk == 0u) ? x[k] : gf8_mul_rt(x[k], rho_pows[hk])));
                hk += h;
                if (hk >= d_lim) hk -= d_lim;
            }
            class_base[static_cast<size_t>(h) * cache_stride + off] = fh;
        }
    }
}

template <typename Ops>
static inline void impl_stream_r4_fold_class_gf8(uint8_t* class_base, uint32_t d,
                                                 const uint8_t* rho_pows,
                                                 size_t coded_bytes, size_t cache_stride) noexcept {
    if (d <= 1u || coded_bytes == 0u) return;
    const uint32_t d_lim = (d < 8u) ? d : 8u;
    using V = typename Ops::Vec;

    // Specialized zero-spill in-register Winograd/Rader reduced DFT for production d == 3 (4->1 mul) and d == 5 (16->5 mul)!
    if (d_lim == 5u && ((rho_pows[1] ^ rho_pows[2] ^ rho_pows[3] ^ rho_pows[4]) == 1u)) {
        uint8_t* const c0 = class_base;
        uint8_t* const c1 = class_base + cache_stride;
        uint8_t* const c2 = class_base + 2u * cache_stride;
        uint8_t* const c3 = class_base + 3u * cache_stride;
        uint8_t* const c4 = class_base + 4u * cache_stride;
        const uint8_t kA = static_cast<uint8_t>(rho_pows[1] ^ rho_pows[4]);
        const uint8_t kB = rho_pows[2];
        const uint8_t kC = static_cast<uint8_t>(rho_pows[1] ^ rho_pows[2]);
        const uint8_t kD = static_cast<uint8_t>(rho_pows[4] ^ rho_pows[2]);

        size_t off = 0u;
        if constexpr (Ops::kLargeRegFile) {
            // 32-reg ISAs (AVX-512, NEON): hoist all 4 LUT pairs (<= 16/32 regs live -> 0 spills at -O2 & -O3!).
            const auto lA = lut_of<Ops>(kA);
            const auto lB = lut_of<Ops>(kB);
            const auto lC = lut_of<Ops>(kC);
            const auto lD = lut_of<Ops>(kD);
            for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
                const V x0 = Ops::loadu(c0 + off);
                const V x1 = Ops::loadu(c1 + off);
                const V x2 = Ops::loadu(c2 + off);
                const V x3 = Ops::loadu(c3 + off);
                const V x4 = Ops::loadu(c4 + off);
                const V u1 = Ops::vxor(x1, x4);
                const V u2 = Ops::vxor(x2, x3);
                const V w = Ops::vxor(u1, u2);
                Ops::storeu(c0 + off, Ops::vxor(x0, w));
                const auto sw = Ops::split(w);
                const V p0 = Ops::mul_split(sw, lA);
                V t1 = Ops::madd_split(x0, sw, lB);
                t1 = Ops::madd_split(t1, Ops::split(Ops::vxor(x3, x4)), lA);
                const V f1 = Ops::madd_split(Ops::vxor(t1, x3), Ops::split(u1), lC);
                const V f2 = Ops::madd_split(Ops::vxor(t1, x4), Ops::split(u2), lD);
                Ops::storeu(c1 + off, f1);
                Ops::storeu(c2 + off, f2);
                Ops::storeu(c3 + off, Ops::vxor3(f2, p0, u1));
                Ops::storeu(c4 + off, Ops::vxor3(f1, p0, u2));
            }
            if constexpr (Ops::kHasMaskedTail) {
                if (off < coded_bytes) {
                    const auto mk = Ops::tail_mask(coded_bytes - off);
                    const V x0 = Ops::maskz_loadu(mk, c0 + off);
                    const V x1 = Ops::maskz_loadu(mk, c1 + off);
                    const V x2 = Ops::maskz_loadu(mk, c2 + off);
                    const V x3 = Ops::maskz_loadu(mk, c3 + off);
                    const V x4 = Ops::maskz_loadu(mk, c4 + off);
                    const V u1 = Ops::vxor(x1, x4);
                    const V u2 = Ops::vxor(x2, x3);
                    const V w = Ops::vxor(u1, u2);
                    Ops::mask_storeu(c0 + off, mk, Ops::vxor(x0, w));
                    const auto sw = Ops::split(w);
                    const V p0 = Ops::mul_split(sw, lA);
                    V t1 = Ops::madd_split(x0, sw, lB);
                    t1 = Ops::madd_split(t1, Ops::split(Ops::vxor(x3, x4)), lA);
                    const V f1 = Ops::madd_split(Ops::vxor(t1, x3), Ops::split(u1), lC);
                    const V f2 = Ops::madd_split(Ops::vxor(t1, x4), Ops::split(u2), lD);
                    Ops::mask_storeu(c1 + off, mk, f1);
                    Ops::mask_storeu(c2 + off, mk, f2);
                    Ops::mask_storeu(c3 + off, mk, Ops::vxor3(f2, p0, u1));
                    Ops::mask_storeu(c4 + off, mk, Ops::vxor3(f1, p0, u2));
                }
                return;
            }
        } else {
            // 16-reg ISAs (AVX2, AVX128, SSSE3): single-pass zero-stack-buffer reduced DFT!
            // Hoists lA (2 regs + m0f = 3 invariant regs) and streams kB/kC/kD via volatile GPR barrier
            // from L1D-hot kNibble (<= 12/16 regs live -> 0 spills across GCC & Clang -O2/-O3, 0B stack!).
            const auto lA = lut_of<Ops>(kA);
            for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
                const V x3 = Ops::loadu(c3 + off);
                const V x4 = Ops::loadu(c4 + off);
                const V u1 = Ops::vxor(Ops::loadu(c1 + off), x4);
                const V u2 = Ops::vxor(Ops::loadu(c2 + off), x3);
                V p0, t1;
                {
                    const V x0 = Ops::loadu(c0 + off);
                    const V w = Ops::vxor(u1, u2);
                    Ops::storeu(c0 + off, Ops::vxor(x0, w));
                    const auto sw = Ops::split(w);
                    p0 = Ops::mul_split(sw, lA);
                    t1 = Ops::madd_split(x0, sw, lut_streamed_of<Ops>(kB));
                }
                nibble_vec_fence2(p0, t1);
                t1 = Ops::madd_split(t1, Ops::split(Ops::vxor(x3, x4)), lA);
                V tx3 = Ops::vxor(t1, x3);
                V tx4 = Ops::vxor(t1, x4);
                nibble_vec_fence2(tx3, tx4);
                {
                    const V f1 = Ops::madd_split(tx3, Ops::split(u1), lut_streamed_of<Ops>(kC));
                    Ops::storeu(c1 + off, f1);
                    Ops::storeu(c4 + off, Ops::vxor3(f1, p0, u2));
                }
                nibble_vec_fence(p0);
                {
                    const V f2 = Ops::madd_split(tx4, Ops::split(u2), lut_streamed_of<Ops>(kD));
                    Ops::storeu(c2 + off, f2);
                    Ops::storeu(c3 + off, Ops::vxor3(f2, p0, u1));
                }
            }
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off], x3 = c3[off], x4 = c4[off];
            const uint8_t u1 = static_cast<uint8_t>(x1 ^ x4);
            const uint8_t u2 = static_cast<uint8_t>(x2 ^ x3);
            const uint8_t w = static_cast<uint8_t>(u1 ^ u2);
            const uint8_t p0 = gf8_mul_rt(w, kA);
            const uint8_t t1 = static_cast<uint8_t>(x0 ^ gf8_mul_rt(w, kB) ^ gf8_mul_rt(static_cast<uint8_t>(x3 ^ x4), kA));
            const uint8_t f1 = static_cast<uint8_t>(t1 ^ x3 ^ gf8_mul_rt(u1, kC));
            const uint8_t f2 = static_cast<uint8_t>(t1 ^ x4 ^ gf8_mul_rt(u2, kD));
            c0[off] = static_cast<uint8_t>(x0 ^ w);
            c1[off] = f1;
            c2[off] = f2;
            c3[off] = static_cast<uint8_t>(f2 ^ p0 ^ u1);
            c4[off] = static_cast<uint8_t>(f1 ^ p0 ^ u2);
        }
        return;
    }

    if (d_lim == 3u && ((rho_pows[1] ^ rho_pows[2]) == 1u)) {
        const auto lr1 = lut_of<Ops>(rho_pows[1]);
        uint8_t* const c0 = class_base;
        uint8_t* const c1 = class_base + cache_stride;
        uint8_t* const c2 = class_base + 2u * cache_stride;
        size_t off = 0u;
        for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
            const V x0 = Ops::loadu(c0 + off);
            const V x1 = Ops::loadu(c1 + off);
            const V x2 = Ops::loadu(c2 + off);
            const V u = Ops::vxor(x1, x2);
            const V f1 = Ops::madd_split(Ops::vxor(x0, x2), Ops::split(u), lr1);
            Ops::storeu(c0 + off, Ops::vxor(x0, u));
            Ops::storeu(c1 + off, f1);
            Ops::storeu(c2 + off, Ops::vxor(f1, u));
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < coded_bytes) {
                const auto mk = Ops::tail_mask(coded_bytes - off);
                const V x0 = Ops::maskz_loadu(mk, c0 + off);
                const V x1 = Ops::maskz_loadu(mk, c1 + off);
                const V x2 = Ops::maskz_loadu(mk, c2 + off);
                const V u = Ops::vxor(x1, x2);
                const V f1 = Ops::madd_split(Ops::vxor(x0, x2), Ops::split(u), lr1);
                Ops::mask_storeu(c0 + off, mk, Ops::vxor(x0, u));
                Ops::mask_storeu(c1 + off, mk, f1);
                Ops::mask_storeu(c2 + off, mk, Ops::vxor(f1, u));
            }
            return;
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off];
            const uint8_t u = static_cast<uint8_t>(x1 ^ x2);
            const uint8_t f1 = static_cast<uint8_t>(x0 ^ x2 ^ gf8_mul_rt(u, rho_pows[1]));
            c0[off] = static_cast<uint8_t>(x0 ^ u);
            c1[off] = f1;
            c2[off] = static_cast<uint8_t>(f1 ^ u);
        }
        return;
    }

    // Generic fallback for any other d <= 8 (or synthetic non-root-of-unity test inputs)
    impl_stream_r4_fold_class_gf8_generic<Ops>(class_base, d_lim, rho_pows, coded_bytes, cache_stride);
}

// ============================================================================
// 7. In-Register Fused Steady-State R4 add_source (ZERO stack buffers, ZERO spills!)
// ============================================================================

template <typename Ops, bool AccumEv>
static SERVAL_NOINLINE void r4_add_src_step2_large(
    uint8_t* raw_p, uint8_t* m0, uint8_t* m1, uint8_t* m2, uint8_t* m3,
    uint8_t* old_delay, const uint8_t* data,
    uint8_t z1, uint8_t z2, uint8_t z3, uint16_t ev_c16, size_t half) noexcept {
    using V = typename Ops::Vec;
    const uint8_t eb0 = static_cast<uint8_t>(ev_c16 & 0xFFu);
    const uint8_t eb1 = static_cast<uint8_t>(ev_c16 >> 8u);
    const auto le0 = lut_of<Ops>(eb0);
    const auto le1 = lut_of<Ops>(kNibble.a20[eb1]);
    const auto les = lut_of<Ops>(static_cast<uint8_t>(eb0 ^ eb1));
    const auto lz1 = lut_of<Ops>(z1);
    const auto lz2 = lut_of<Ops>(z2);
    const auto lz3 = lut_of<Ops>(z3);

    size_t off = 0u;
    for (; off + Ops::kW <= half; off += Ops::kW) {
        const size_t oh = half + off;
        const V n0 = Ops::loadu(data + off);
        const V n1 = Ops::loadu(data + oh);
        const V o0 = Ops::loadu(raw_p + off);
        const V o1 = Ops::loadu(raw_p + oh);
        Ops::storeu(raw_p + off, n0);
        Ops::storeu(raw_p + oh, n1);
        {
            const auto so0 = Ops::split(o0);
            const auto so1 = Ops::split(o1);
            if constexpr (AccumEv) {
                V a0 = Ops::loadu(old_delay + off);
                V a1 = Ops::loadu(old_delay + oh);
                Ops::madd_split_both(a0, a1, so0, le0);
                Ops::storeu(old_delay + off, Ops::madd_split(a0, so1, le1));
                Ops::storeu(old_delay + oh, Ops::madd_split(a1, Ops::split_xor(so0, so1), les));
            } else {
                const V mo = Ops::mul_split(so0, le0);
                Ops::storeu(old_delay + off, Ops::madd_split(mo, so1, le1));
                Ops::storeu(old_delay + oh, Ops::madd_split(mo, Ops::split_xor(so0, so1), les));
            }
        }
        const V d0 = Ops::vxor(n0, o0);
        const V d1 = Ops::vxor(n1, o1);
        Ops::storeu(m0 + off, Ops::vxor(Ops::loadu(m0 + off), d0));
        Ops::storeu(m0 + oh, Ops::vxor(Ops::loadu(m0 + oh), d1));
        if (z1 != 0u) {
            const auto sd0 = Ops::split(d0);
            const auto sd1 = Ops::split(d1);
            Ops::storeu(m1 + off, Ops::madd_split(Ops::loadu(m1 + off), sd0, lz1));
            Ops::storeu(m1 + oh, Ops::madd_split(Ops::loadu(m1 + oh), sd1, lz1));
            Ops::storeu(m2 + off, Ops::madd_split(Ops::loadu(m2 + off), sd0, lz2));
            Ops::storeu(m2 + oh, Ops::madd_split(Ops::loadu(m2 + oh), sd1, lz2));
            Ops::storeu(m3 + off, Ops::madd_split(Ops::loadu(m3 + off), sd0, lz3));
            Ops::storeu(m3 + oh, Ops::madd_split(Ops::loadu(m3 + oh), sd1, lz3));
        }
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < half) {
            const auto mk = Ops::tail_mask(half - off);
            const size_t oh = half + off;
            const V n0 = Ops::maskz_loadu(mk, data + off);
            const V n1 = Ops::maskz_loadu(mk, data + oh);
            const V o0 = Ops::maskz_loadu(mk, raw_p + off);
            const V o1 = Ops::maskz_loadu(mk, raw_p + oh);
            Ops::mask_storeu(raw_p + off, mk, n0);
            Ops::mask_storeu(raw_p + oh, mk, n1);
            {
                const auto so0 = Ops::split(o0);
                const auto so1 = Ops::split(o1);
                if constexpr (AccumEv) {
                    V a0 = Ops::maskz_loadu(mk, old_delay + off);
                    V a1 = Ops::maskz_loadu(mk, old_delay + oh);
                    Ops::madd_split_both(a0, a1, so0, lut_streamed_of<Ops>(eb0));
                    Ops::mask_storeu(old_delay + off, mk, Ops::madd_split(a0, so1, lut_streamed_of<Ops>(kNibble.a20[eb1])));
                    Ops::mask_storeu(old_delay + oh, mk, Ops::madd_split(a1, Ops::split_xor(so0, so1), lut_streamed_of<Ops>(static_cast<uint8_t>(eb0 ^ eb1))));
                } else {
                    const V mo = Ops::mul_split(so0, lut_streamed_of<Ops>(eb0));
                    Ops::mask_storeu(old_delay + off, mk, Ops::madd_split(mo, so1, lut_streamed_of<Ops>(kNibble.a20[eb1])));
                    Ops::mask_storeu(old_delay + oh, mk, Ops::madd_split(mo, Ops::split_xor(so0, so1), lut_streamed_of<Ops>(static_cast<uint8_t>(eb0 ^ eb1))));
                }
            }
            const V d0 = Ops::vxor(n0, o0);
            const V d1 = Ops::vxor(n1, o1);
            Ops::mask_storeu(m0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, m0 + off), d0));
            Ops::mask_storeu(m0 + oh, mk, Ops::vxor(Ops::maskz_loadu(mk, m0 + oh), d1));
            if (z1 != 0u) {
                const auto sd0 = Ops::split(d0);
                const auto sd1 = Ops::split(d1);
                const auto lz1t = lut_streamed_of<Ops>(z1);
                Ops::mask_storeu(m1 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m1 + off), sd0, lz1t));
                Ops::mask_storeu(m1 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, m1 + oh), sd1, lz1t));
                const auto lz2t = lut_streamed_of<Ops>(z2);
                Ops::mask_storeu(m2 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m2 + off), sd0, lz2t));
                Ops::mask_storeu(m2 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, m2 + oh), sd1, lz2t));
                const auto lz3t = lut_streamed_of<Ops>(z3);
                Ops::mask_storeu(m3 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m3 + off), sd0, lz3t));
                Ops::mask_storeu(m3 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, m3 + oh), sd1, lz3t));
            }
        }
        return;
    }
    for (; off < half; ++off) {
        const size_t oh = half + off;
        const uint8_t n0 = data[off], n1 = data[oh];
        const uint8_t o0 = raw_p[off], o1 = raw_p[oh];
        raw_p[off] = n0; raw_p[oh] = n1;
        const uint8_t mo = gf8_mul_rt(o0, eb0);
        const uint8_t e0 = static_cast<uint8_t>(mo ^ gf8_mul_rt(o1, kNibble.a20[eb1]));
        const uint8_t e1 = static_cast<uint8_t>(mo ^ gf8_mul_rt(static_cast<uint8_t>(o0 ^ o1), static_cast<uint8_t>(eb0 ^ eb1)));
        if constexpr (AccumEv) {
            old_delay[off] ^= e0;
            old_delay[oh] ^= e1;
        } else {
            old_delay[off] = e0;
            old_delay[oh] = e1;
        }
        const uint8_t d0 = static_cast<uint8_t>(n0 ^ o0);
        const uint8_t d1 = static_cast<uint8_t>(n1 ^ o1);
        m0[off] ^= d0; m0[oh] ^= d1;
        if (z1 != 0u) {
            m1[off] ^= gf8_mul_rt(d0, z1); m1[oh] ^= gf8_mul_rt(d1, z1);
            m2[off] ^= gf8_mul_rt(d0, z2); m2[oh] ^= gf8_mul_rt(d1, z2);
            m3[off] ^= gf8_mul_rt(d0, z3); m3[oh] ^= gf8_mul_rt(d1, z3);
        }
    }
}

template <typename Ops, bool AccumEv>
static SERVAL_FORCE_INLINE void impl_stream_r4_add_src_fused_core(
    uint8_t* raw_p, uint8_t* mom_base,
    uint8_t* old_delay, uint8_t* new_delay,
    const uint8_t* data, uint8_t z_s,
    uint16_t ev_c16, uint16_t in_c16,
    size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t* const m0 = mom_base + 0u * coded_bytes;
    uint8_t* const m1 = mom_base + 1u * coded_bytes;
    uint8_t* const m2 = mom_base + 2u * coded_bytes;
    uint8_t* const m3 = mom_base + 3u * coded_bytes;
    const uint8_t z1 = z_s;
    const uint8_t z2 = gf8_mul_rt(z1, z1);
    const uint8_t z3 = gf8_mul_rt(z2, z1);
    using V = typename Ops::Vec;

    // Step 1: new_delay = in_c16 * data (hoisted 3 LUT pairs = 6 regs, leaves raw_p untouched)
    vec_mul_gf16_c16_range<Ops>(new_delay, new_delay + half, data, data + half, in_c16, half, false);

    if constexpr (Ops::kLargeRegFile) {
        r4_add_src_step2_large<Ops, AccumEv>(raw_p, m0, m1, m2, m3, old_delay, data, z1, z2, z3, ev_c16, half);
        return;
    }
    // 16-reg ISAs (AVX2 / SSSE3): Step 2 = old_delay (accum or overwrite) = ev_c16 * raw_p (6 LUT regs, 0 spills!)
    vec_mul_gf16_c16_range<Ops>(old_delay, old_delay + half, raw_p, raw_p + half, ev_c16, half, AccumEv);

    // Step 3: fused raw_p = data + moments[0..3] with split-once delta (6 LUT regs, 0 spills!)
    if (z1 == 0u) {
        size_t off = 0u;
        for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
            const V n = Ops::loadu(data + off);
            const V o = Ops::loadu(raw_p + off);
            Ops::storeu(raw_p + off, n);
            Ops::storeu(m0 + off, Ops::vxor3(Ops::loadu(m0 + off), n, o));
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t n = data[off], o = raw_p[off];
            raw_p[off] = n;
            m0[off] ^= static_cast<uint8_t>(n ^ o);
        }
        return;
    }

    const auto lz1 = lut_of<Ops>(z1);
    const auto lz2 = lut_of<Ops>(z2);
    const auto lz3 = lut_of<Ops>(z3);
    size_t off = 0u;
    for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
        const V n = Ops::loadu(data + off);
        const V o = Ops::loadu(raw_p + off);
        Ops::storeu(raw_p + off, n);
        const V d = Ops::vxor(n, o);
        const auto sd = Ops::split(d);
        Ops::storeu(m0 + off, Ops::vxor(Ops::loadu(m0 + off), d));
        Ops::storeu(m1 + off, Ops::madd_split(Ops::loadu(m1 + off), sd, lz1));
        Ops::storeu(m2 + off, Ops::madd_split(Ops::loadu(m2 + off), sd, lz2));
        Ops::storeu(m3 + off, Ops::madd_split(Ops::loadu(m3 + off), sd, lz3));
    }
    for (; off < coded_bytes; ++off) {
        const uint8_t n = data[off], o = raw_p[off];
        raw_p[off] = n;
        const uint8_t d = static_cast<uint8_t>(n ^ o);
        m0[off] ^= d;
        m1[off] ^= gf8_mul_rt(d, z1);
        m2[off] ^= gf8_mul_rt(d, z2);
        m3[off] ^= gf8_mul_rt(d, z3);
    }
}

template <typename Ops>
static inline void impl_stream_r4_add_src_fused(uint8_t* raw_p, uint8_t* mom_base,
                                                uint8_t* old_delay, uint8_t* new_delay,
                                                const uint8_t* data, uint8_t z_s,
                                                uint16_t ev_c16, uint16_t in_c16,
                                                size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_fused_core<Ops, true>(raw_p, mom_base, old_delay, new_delay,
                                                 data, z_s, ev_c16, in_c16, coded_bytes);
}

template <typename Ops>
static inline void impl_stream_r4_add_src_r0_fused(uint8_t* raw_p, uint8_t* mom_base,
                                                   uint8_t* ev_dst, uint8_t* in_dst,
                                                   const uint8_t* data, uint8_t z_s,
                                                   uint16_t ev_c16, uint16_t in_c16,
                                                   size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_fused_core<Ops, false>(raw_p, mom_base, ev_dst, in_dst,
                                                  data, z_s, ev_c16, in_c16, coded_bytes);
}

// ============================================================================
// 8. In-Register M2-DEC Cache Rebuild & Matched-Pair Patch Kernels (ZERO stack buffers!)
// ============================================================================

template <typename Ops>
static SERVAL_NOINLINE void m2_rebuild_source_fused_m4(
    uint8_t* bin0, uint8_t* m0, uint8_t* m1, uint8_t* m2, uint8_t* m3,
    const uint8_t* src, size_t half, uint16_t c16, uint8_t z1, uint8_t z2, uint8_t z3) noexcept {
    using V = typename Ops::Vec;
    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
    const auto l0 = lut_streamed_of<Ops>(b0);
    const auto l1 = lut_streamed_of<Ops>(kNibble.a20[b1]);
    const auto ls = lut_streamed_of<Ops>(static_cast<uint8_t>(b0 ^ b1));
    const auto lz1 = lut_streamed_of<Ops>(z1);
    const auto lz2 = lut_streamed_of<Ops>(z2);
    const auto lz3 = lut_streamed_of<Ops>(z3);
    size_t off = 0u;
    for (; off + Ops::kW <= half; off += Ops::kW) {
        const size_t oh = half + off;
        const V s0 = Ops::loadu(src + off);
        const V s1 = Ops::loadu(src + oh);
        const auto sp0 = Ops::split(s0);
        const auto sp1 = Ops::split(s1);
        const auto sps = Ops::split_xor(sp0, sp1);
        V b0v = Ops::loadu(bin0 + off);
        V b1v = Ops::loadu(bin0 + oh);
        Ops::madd_split_both(b0v, b1v, sp0, l0);
        Ops::storeu(bin0 + off, Ops::madd_split(b0v, sp1, l1));
        Ops::storeu(bin0 + oh, Ops::madd_split(b1v, sps, ls));
        Ops::storeu(m0 + off, Ops::vxor(Ops::loadu(m0 + off), s0));
        Ops::storeu(m0 + oh, Ops::vxor(Ops::loadu(m0 + oh), s1));
        Ops::storeu(m1 + off, Ops::madd_split(Ops::loadu(m1 + off), sp0, lz1));
        Ops::storeu(m1 + oh, Ops::madd_split(Ops::loadu(m1 + oh), sp1, lz1));
        Ops::storeu(m2 + off, Ops::madd_split(Ops::loadu(m2 + off), sp0, lz2));
        Ops::storeu(m2 + oh, Ops::madd_split(Ops::loadu(m2 + oh), sp1, lz2));
        Ops::storeu(m3 + off, Ops::madd_split(Ops::loadu(m3 + off), sp0, lz3));
        Ops::storeu(m3 + oh, Ops::madd_split(Ops::loadu(m3 + oh), sp1, lz3));
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < half) {
            const auto mk = Ops::tail_mask(half - off);
            const size_t oh = half + off;
            const V s0 = Ops::maskz_loadu(mk, src + off);
            const V s1 = Ops::maskz_loadu(mk, src + oh);
            const auto sp0 = Ops::split(s0);
            const auto sp1 = Ops::split(s1);
            const auto sps = Ops::split_xor(sp0, sp1);
            V b0v = Ops::maskz_loadu(mk, bin0 + off);
            V b1v = Ops::maskz_loadu(mk, bin0 + oh);
            Ops::madd_split_both(b0v, b1v, sp0, lut_streamed_of<Ops>(b0));
            Ops::mask_storeu(bin0 + off, mk, Ops::madd_split(b0v, sp1, lut_streamed_of<Ops>(kNibble.a20[b1])));
            Ops::mask_storeu(bin0 + oh, mk, Ops::madd_split(b1v, sps, lut_streamed_of<Ops>(static_cast<uint8_t>(b0 ^ b1))));
            Ops::mask_storeu(m0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, m0 + off), s0));
            Ops::mask_storeu(m0 + oh, mk, Ops::vxor(Ops::maskz_loadu(mk, m0 + oh), s1));
            const auto lz1t = lut_streamed_of<Ops>(z1);
            Ops::mask_storeu(m1 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m1 + off), sp0, lz1t));
            Ops::mask_storeu(m1 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, m1 + oh), sp1, lz1t));
            const auto lz2t = lut_streamed_of<Ops>(z2);
            Ops::mask_storeu(m2 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m2 + off), sp0, lz2t));
            Ops::mask_storeu(m2 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, m2 + oh), sp1, lz2t));
            const auto lz3t = lut_streamed_of<Ops>(z3);
            Ops::mask_storeu(m3 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m3 + off), sp0, lz3t));
            Ops::mask_storeu(m3 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, m3 + oh), sp1, lz3t));
        }
        return;
    }
    for (; off < half; ++off) {
        const size_t oh = half + off;
        const uint8_t s0 = src[off], s1 = src[oh];
        const uint8_t mc = gf8_mul_rt(s0, b0);
        bin0[off] = static_cast<uint8_t>(bin0[off] ^ mc ^ gf8_mul_rt(s1, kNibble.a20[b1]));
        bin0[oh] = static_cast<uint8_t>(bin0[oh] ^ mc ^ gf8_mul_rt(static_cast<uint8_t>(s0 ^ s1), static_cast<uint8_t>(b0 ^ b1)));
        m0[off] ^= s0; m0[oh] ^= s1;
        m1[off] ^= gf8_mul_rt(s0, z1); m1[oh] ^= gf8_mul_rt(s1, z1);
        m2[off] ^= gf8_mul_rt(s0, z2); m2[oh] ^= gf8_mul_rt(s1, z2);
        m3[off] ^= gf8_mul_rt(s0, z3); m3[oh] ^= gf8_mul_rt(s1, z3);
    }
}

template <typename Ops>
static inline void impl_stream_m2_rebuild_chunk(uint8_t* cache_base, uint8_t* mom_base,
                                                uint32_t m_mom, const uint8_t* const* srcs,
                                                const uint8_t* dst_bins, const uint16_t* c16s,
                                                const uint8_t* z8s, uint32_t cnt,
                                                size_t coded_bytes, size_t cache_stride) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    const uint32_t m_lim = (m_mom < 6u) ? m_mom : 6u;
    using V = typename Ops::Vec;

    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t* const src = srcs[i];
        uint8_t* const bin0 = cache_base + static_cast<size_t>(dst_bins[i]) * cache_stride;
        const uint8_t z1 = z8s[i];

        if (m_lim == 4u && z1 != 0u) {
            const uint8_t z2 = gf8_mul_rt(z1, z1);
            const uint8_t z3 = gf8_mul_rt(z2, z1);
            uint8_t* const m0 = mom_base;
            uint8_t* const m1 = mom_base + cache_stride;
            uint8_t* const m2 = mom_base + 2u * cache_stride;
            uint8_t* const m3 = mom_base + 3u * cache_stride;

            if constexpr (Ops::kLargeRegFile) {
                m2_rebuild_source_fused_m4<Ops>(bin0, m0, m1, m2, m3, src, half, c16s[i], z1, z2, z3);
                continue;
            }
            // 16-reg ISAs: Pass 1 = bin (6 LUT regs), Pass 2 = split-once m0..m3 (6 LUT regs, 0 spills!)
            vec_mul_gf16_c16_range<Ops>(bin0, bin0 + half, src, src + half, c16s[i], half, true);
            const auto lz1 = lut_of<Ops>(z1);
            const auto lz2 = lut_of<Ops>(z2);
            const auto lz3 = lut_of<Ops>(z3);
            size_t off = 0u;
            for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
                const V s = Ops::loadu(src + off);
                const auto sp = Ops::split(s);
                Ops::storeu(m0 + off, Ops::vxor(Ops::loadu(m0 + off), s));
                Ops::storeu(m1 + off, Ops::madd_split(Ops::loadu(m1 + off), sp, lz1));
                Ops::storeu(m2 + off, Ops::madd_split(Ops::loadu(m2 + off), sp, lz2));
                Ops::storeu(m3 + off, Ops::madd_split(Ops::loadu(m3 + off), sp, lz3));
            }
            for (; off < coded_bytes; ++off) {
                const uint8_t s = src[off];
                m0[off] ^= s;
                m1[off] ^= gf8_mul_rt(s, z1);
                m2[off] ^= gf8_mul_rt(s, z2);
                m3[off] ^= gf8_mul_rt(s, z3);
            }
            continue;
        }

        vec_mul_gf16_c16_range<Ops>(bin0, bin0 + half, src, src + half, c16s[i], half, true);
        if (m_lim > 0u) vec_xor_range<Ops>(mom_base, src, coded_bytes);
        if (z1 != 0u && m_lim > 1u) {
            uint8_t zp = z1;
            for (uint32_t k = 1u; k < m_lim; ++k) {
                vec_mul_gf8_range<Ops>(mom_base + static_cast<size_t>(k) * cache_stride,
                                       src, zp, coded_bytes, true);
                zp = gf8_mul_rt(zp, z1);
            }
        }
    }
}

template <typename Ops>
static SERVAL_NOINLINE void m2_update_moments4_pair(uint8_t* mom_base,
                                                     const uint8_t* sa,
                                                     const uint8_t* sb,
                                                     uint8_t z1,
                                                     size_t coded_bytes, size_t cache_stride) noexcept {
    using V = typename Ops::Vec;
    uint8_t* const m0 = mom_base + 0u * cache_stride;
    if (z1 == 0u) {
        size_t off = 0u;
        for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
            Ops::storeu(m0 + off, Ops::vxor3(Ops::loadu(m0 + off), Ops::loadu(sa + off), Ops::loadu(sb + off)));
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < coded_bytes) {
                const auto mk = Ops::tail_mask(coded_bytes - off);
                Ops::mask_storeu(m0 + off, mk, Ops::vxor3(Ops::maskz_loadu(mk, m0 + off),
                                                          Ops::maskz_loadu(mk, sa + off),
                                                          Ops::maskz_loadu(mk, sb + off)));
            }
        } else {
            for (; off < coded_bytes; ++off) m0[off] ^= static_cast<uint8_t>(sa[off] ^ sb[off]);
        }
        return;
    }
    uint8_t* const m1 = mom_base + 1u * cache_stride;
    uint8_t* const m2 = mom_base + 2u * cache_stride;
    uint8_t* const m3 = mom_base + 3u * cache_stride;
    const uint8_t z2 = gf8_mul_rt(z1, z1);
    const uint8_t z3 = gf8_mul_rt(z2, z1);
    const auto lz1 = lut_of<Ops>(z1);
    const auto lz2 = lut_of<Ops>(z2);
    const auto lz3 = lut_of<Ops>(z3);
    size_t off = 0u;
    for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
        const V del = Ops::vxor(Ops::loadu(sa + off), Ops::loadu(sb + off));
        const auto sd = Ops::split(del);
        Ops::storeu(m0 + off, Ops::vxor(Ops::loadu(m0 + off), del));
        Ops::storeu(m1 + off, Ops::madd_split(Ops::loadu(m1 + off), sd, lz1));
        Ops::storeu(m2 + off, Ops::madd_split(Ops::loadu(m2 + off), sd, lz2));
        Ops::storeu(m3 + off, Ops::madd_split(Ops::loadu(m3 + off), sd, lz3));
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < coded_bytes) {
            const auto mk = Ops::tail_mask(coded_bytes - off);
            const V del = Ops::vxor(Ops::maskz_loadu(mk, sa + off), Ops::maskz_loadu(mk, sb + off));
            const auto sd = Ops::split(del);
            Ops::mask_storeu(m0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, m0 + off), del));
            Ops::mask_storeu(m1 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m1 + off), sd, lz1));
            Ops::mask_storeu(m2 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m2 + off), sd, lz2));
            Ops::mask_storeu(m3 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m3 + off), sd, lz3));
        }
    } else {
        for (; off < coded_bytes; ++off) {
            const uint8_t d = static_cast<uint8_t>(sa[off] ^ sb[off]);
            m0[off] ^= d;
            m1[off] ^= gf8_mul_rt(d, z1);
            m2[off] ^= gf8_mul_rt(d, z2);
            m3[off] ^= gf8_mul_rt(d, z3);
        }
    }
}

template <typename Ops>
static inline void impl_stream_m2_patch_pair_unfolded(uint8_t* cache_base, uint8_t* mom_base,
                                                      const uint8_t* const* srcs_a,
                                                      const uint8_t* const* srcs_b,
                                                      const uint8_t* dst_bins_a,
                                                      const uint8_t* dst_bins_b,
                                                      const uint16_t* c16s_a,
                                                      const uint16_t* c16s_b,
                                                      const uint8_t* z8s, uint32_t pair_cnt,
                                                      size_t coded_bytes, size_t cache_stride) noexcept {
    if (pair_cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;

    for (uint32_t i = 0u; i < pair_cnt; ++i) {
        const uint8_t* const sa = srcs_a[i];
        const uint8_t* const sb = srcs_b[i];
        uint8_t* const ba = cache_base + static_cast<size_t>(dst_bins_a[i]) * cache_stride;
        uint8_t* const bb = cache_base + static_cast<size_t>(dst_bins_b[i]) * cache_stride;
        vec_mul_gf16_c16_range<Ops>(ba, ba + half, sa, sa + half, c16s_a[i], half, true);
        vec_mul_gf16_c16_range<Ops>(bb, bb + half, sb, sb + half, c16s_b[i], half, true);
        m2_update_moments4_pair<Ops>(mom_base, sa, sb, z8s[i], coded_bytes, cache_stride);
    }
}

template <typename Ops>
static inline void add_folded5_scaled(uint8_t* cb, const uint8_t* src, uint16_t c16,
                                      uint8_t k, const uint8_t* rho_pows,
                                      size_t coded_bytes, size_t cache_stride) noexcept {
    const size_t half = coded_bytes >> 1u;
    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
    const auto l0 = lut_of<Ops>(b0);
    const auto l1 = lut_of<Ops>(kNibble.a20[b1]);
    const auto ls = lut_of<Ops>(static_cast<uint8_t>(b0 ^ b1));
    uint8_t* const c0 = cb;
    uint8_t* const c1 = cb + cache_stride;
    uint8_t* const c2 = cb + 2u * cache_stride;
    uint8_t* const c3 = cb + 3u * cache_stride;
    uint8_t* const c4 = cb + 4u * cache_stride;
    using V = typename Ops::Vec;

    if (k == 0u) {
        size_t off = 0u;
        for (; off + Ops::kW <= half; off += Ops::kW) {
            const size_t oh = half + off;
            const auto sp0 = Ops::split(Ops::loadu(src + off));
            const auto sp1 = Ops::split(Ops::loadu(src + oh));
            const V m = Ops::mul_split(sp0, l0);
            const V t0 = Ops::madd_split(m, sp1, l1);
            const V t1 = Ops::madd_split(m, Ops::split_xor(sp0, sp1), ls);
            Ops::storeu(c0 + off, Ops::vxor(Ops::loadu(c0 + off), t0));
            Ops::storeu(c0 + oh, Ops::vxor(Ops::loadu(c0 + oh), t1));
            Ops::storeu(c1 + off, Ops::vxor(Ops::loadu(c1 + off), t0));
            Ops::storeu(c1 + oh, Ops::vxor(Ops::loadu(c1 + oh), t1));
            Ops::storeu(c2 + off, Ops::vxor(Ops::loadu(c2 + off), t0));
            Ops::storeu(c2 + oh, Ops::vxor(Ops::loadu(c2 + oh), t1));
            Ops::storeu(c3 + off, Ops::vxor(Ops::loadu(c3 + off), t0));
            Ops::storeu(c3 + oh, Ops::vxor(Ops::loadu(c3 + oh), t1));
            Ops::storeu(c4 + off, Ops::vxor(Ops::loadu(c4 + off), t0));
            Ops::storeu(c4 + oh, Ops::vxor(Ops::loadu(c4 + oh), t1));
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < half) {
                const auto mk = Ops::tail_mask(half - off);
                const size_t oh = half + off;
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, src + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, src + oh));
                const V m = Ops::mul_split(sp0, l0);
                const V t0 = Ops::madd_split(m, sp1, l1);
                const V t1 = Ops::madd_split(m, Ops::split_xor(sp0, sp1), ls);
                Ops::mask_storeu(c0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, c0 + off), t0));
                Ops::mask_storeu(c0 + oh, mk, Ops::vxor(Ops::maskz_loadu(mk, c0 + oh), t1));
                Ops::mask_storeu(c1 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, c1 + off), t0));
                Ops::mask_storeu(c1 + oh, mk, Ops::vxor(Ops::maskz_loadu(mk, c1 + oh), t1));
                Ops::mask_storeu(c2 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, c2 + off), t0));
                Ops::mask_storeu(c2 + oh, mk, Ops::vxor(Ops::maskz_loadu(mk, c2 + oh), t1));
                Ops::mask_storeu(c3 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, c3 + off), t0));
                Ops::mask_storeu(c3 + oh, mk, Ops::vxor(Ops::maskz_loadu(mk, c3 + oh), t1));
                Ops::mask_storeu(c4 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, c4 + off), t0));
                Ops::mask_storeu(c4 + oh, mk, Ops::vxor(Ops::maskz_loadu(mk, c4 + oh), t1));
            }
            return;
        }
        for (; off < half; ++off) {
            const size_t oh = half + off;
            const uint8_t v0 = src[off], v1 = src[oh];
            const uint8_t m = gf8_mul_rt(v0, b0);
            const uint8_t t0 = static_cast<uint8_t>(m ^ gf8_mul_rt(v1, kNibble.a20[b1]));
            const uint8_t t1 = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), static_cast<uint8_t>(b0 ^ b1)));
            c0[off] ^= t0; c0[oh] ^= t1;
            c1[off] ^= t0; c1[oh] ^= t1;
            c2[off] ^= t0; c2[oh] ^= t1;
            c3[off] ^= t0; c3[oh] ^= t1;
            c4[off] ^= t0; c4[oh] ^= t1;
        }
        return;
    }

    const uint8_t r1 = rho_pows[k % 5u];
    const uint8_t r2 = rho_pows[(2u * k) % 5u];
    const uint8_t r3 = rho_pows[(3u * k) % 5u];
    const uint8_t r4 = rho_pows[(4u * k) % 5u];

    if constexpr (Ops::kLargeRegFile) {
        // 32-reg ISAs: hoist l0,l1,ls (6) + lr1..lr4 (8) = 14 regs -> ZERO spills, 1 pass!
        const auto lr1 = lut_of<Ops>(r1);
        const auto lr2 = lut_of<Ops>(r2);
        const auto lr3 = lut_of<Ops>(r3);
        const auto lr4 = lut_of<Ops>(r4);
        size_t off = 0u;
        for (; off + Ops::kW <= half; off += Ops::kW) {
            const size_t oh = half + off;
            const auto sp0 = Ops::split(Ops::loadu(src + off));
            const auto sp1 = Ops::split(Ops::loadu(src + oh));
            const V m = Ops::mul_split(sp0, l0);
            const V t0 = Ops::madd_split(m, sp1, l1);
            const V t1 = Ops::madd_split(m, Ops::split_xor(sp0, sp1), ls);
            const auto st0 = Ops::split(t0);
            const auto st1 = Ops::split(t1);
            Ops::storeu(c0 + off, Ops::vxor(Ops::loadu(c0 + off), t0));
            Ops::storeu(c0 + oh, Ops::vxor(Ops::loadu(c0 + oh), t1));
            Ops::storeu(c1 + off, Ops::madd_split(Ops::loadu(c1 + off), st0, lr1));
            Ops::storeu(c1 + oh, Ops::madd_split(Ops::loadu(c1 + oh), st1, lr1));
            Ops::storeu(c2 + off, Ops::madd_split(Ops::loadu(c2 + off), st0, lr2));
            Ops::storeu(c2 + oh, Ops::madd_split(Ops::loadu(c2 + oh), st1, lr2));
            Ops::storeu(c3 + off, Ops::madd_split(Ops::loadu(c3 + off), st0, lr3));
            Ops::storeu(c3 + oh, Ops::madd_split(Ops::loadu(c3 + oh), st1, lr3));
            Ops::storeu(c4 + off, Ops::madd_split(Ops::loadu(c4 + off), st0, lr4));
            Ops::storeu(c4 + oh, Ops::madd_split(Ops::loadu(c4 + oh), st1, lr4));
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < half) {
                const auto mk = Ops::tail_mask(half - off);
                const size_t oh = half + off;
                const auto sp0 = Ops::split(Ops::maskz_loadu(mk, src + off));
                const auto sp1 = Ops::split(Ops::maskz_loadu(mk, src + oh));
                const V m = Ops::mul_split(sp0, l0);
                const V t0 = Ops::madd_split(m, sp1, l1);
                const V t1 = Ops::madd_split(m, Ops::split_xor(sp0, sp1), ls);
                const auto st0 = Ops::split(t0);
                const auto st1 = Ops::split(t1);
                Ops::mask_storeu(c0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, c0 + off), t0));
                Ops::mask_storeu(c0 + oh, mk, Ops::vxor(Ops::maskz_loadu(mk, c0 + oh), t1));
                {
                    const auto tr1 = lut_streamed_of<Ops>(r1);
                    Ops::mask_storeu(c1 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, c1 + off), st0, tr1));
                    Ops::mask_storeu(c1 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, c1 + oh), st1, tr1));
                }
                {
                    const auto tr2 = lut_streamed_of<Ops>(r2);
                    Ops::mask_storeu(c2 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, c2 + off), st0, tr2));
                    Ops::mask_storeu(c2 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, c2 + oh), st1, tr2));
                }
                {
                    const auto tr3 = lut_streamed_of<Ops>(r3);
                    Ops::mask_storeu(c3 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, c3 + off), st0, tr3));
                    Ops::mask_storeu(c3 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, c3 + oh), st1, tr3));
                }
                {
                    const auto tr4 = lut_streamed_of<Ops>(r4);
                    Ops::mask_storeu(c4 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, c4 + off), st0, tr4));
                    Ops::mask_storeu(c4 + oh, mk, Ops::madd_split(Ops::maskz_loadu(mk, c4 + oh), st1, tr4));
                }
            }
            return;
        }
        for (; off < half; ++off) {
            const size_t oh = half + off;
            const uint8_t v0 = src[off], v1 = src[oh];
            const uint8_t m = gf8_mul_rt(v0, b0);
            const uint8_t t0 = static_cast<uint8_t>(m ^ gf8_mul_rt(v1, kNibble.a20[b1]));
            const uint8_t t1 = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), static_cast<uint8_t>(b0 ^ b1)));
            c0[off] ^= t0; c0[oh] ^= t1;
            c1[off] ^= gf8_mul_rt(t0, r1); c1[oh] ^= gf8_mul_rt(t1, r1);
            c2[off] ^= gf8_mul_rt(t0, r2); c2[oh] ^= gf8_mul_rt(t1, r2);
            c3[off] ^= gf8_mul_rt(t0, r3); c3[oh] ^= gf8_mul_rt(t1, r3);
            c4[off] ^= gf8_mul_rt(t0, r4); c4[oh] ^= gf8_mul_rt(t1, r4);
        }
        return;
    }

    // 16-reg ISAs: load lr1..lr4 directly from L1D kNibble per vector (0 spills, 1 pass!)
    size_t off = 0u;
    for (; off + Ops::kW <= half; off += Ops::kW) {
        const size_t oh = half + off;
        const auto sp0 = Ops::split(Ops::loadu(src + off));
        const auto sp1 = Ops::split(Ops::loadu(src + oh));
        const V m = Ops::mul_split(sp0, l0);
        const V t0 = Ops::madd_split(m, sp1, l1);
        const V t1 = Ops::madd_split(m, Ops::split_xor(sp0, sp1), ls);
        const auto st0 = Ops::split(t0);
        const auto st1 = Ops::split(t1);
        Ops::storeu(c0 + off, Ops::vxor(Ops::loadu(c0 + off), t0));
        Ops::storeu(c0 + oh, Ops::vxor(Ops::loadu(c0 + oh), t1));
        {
            const auto lr = lut_streamed_of<Ops>(r1);
            Ops::storeu(c1 + off, Ops::madd_split(Ops::loadu(c1 + off), st0, lr));
            Ops::storeu(c1 + oh, Ops::madd_split(Ops::loadu(c1 + oh), st1, lr));
        }
        {
            const auto lr = lut_streamed_of<Ops>(r2);
            Ops::storeu(c2 + off, Ops::madd_split(Ops::loadu(c2 + off), st0, lr));
            Ops::storeu(c2 + oh, Ops::madd_split(Ops::loadu(c2 + oh), st1, lr));
        }
        {
            const auto lr = lut_streamed_of<Ops>(r3);
            Ops::storeu(c3 + off, Ops::madd_split(Ops::loadu(c3 + off), st0, lr));
            Ops::storeu(c3 + oh, Ops::madd_split(Ops::loadu(c3 + oh), st1, lr));
        }
        {
            const auto lr = lut_streamed_of<Ops>(r4);
            Ops::storeu(c4 + off, Ops::madd_split(Ops::loadu(c4 + off), st0, lr));
            Ops::storeu(c4 + oh, Ops::madd_split(Ops::loadu(c4 + oh), st1, lr));
        }
    }
    for (; off < half; ++off) {
        const size_t oh = half + off;
        const uint8_t v0 = src[off], v1 = src[oh];
        const uint8_t m = gf8_mul_rt(v0, b0);
        const uint8_t t0 = static_cast<uint8_t>(m ^ gf8_mul_rt(v1, kNibble.a20[b1]));
        const uint8_t t1 = static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), static_cast<uint8_t>(b0 ^ b1)));
        c0[off] ^= t0; c0[oh] ^= t1;
        c1[off] ^= gf8_mul_rt(t0, r1); c1[oh] ^= gf8_mul_rt(t1, r1);
        c2[off] ^= gf8_mul_rt(t0, r2); c2[oh] ^= gf8_mul_rt(t1, r2);
        c3[off] ^= gf8_mul_rt(t0, r3); c3[oh] ^= gf8_mul_rt(t1, r3);
        c4[off] ^= gf8_mul_rt(t0, r4); c4[oh] ^= gf8_mul_rt(t1, r4);
    }
}

template <typename Ops>
static SERVAL_NOINLINE void m2_update_moments4_single(uint8_t* mom_base,
                                                       const uint8_t* src,
                                                       uint8_t z1,
                                                       size_t coded_bytes, size_t cache_stride) noexcept {
    using V = typename Ops::Vec;
    uint8_t* const m0 = mom_base + 0u * cache_stride;
    if (z1 == 0u) {
        vec_xor_range<Ops>(m0, src, coded_bytes);
        return;
    }
    uint8_t* const m1 = mom_base + 1u * cache_stride;
    uint8_t* const m2 = mom_base + 2u * cache_stride;
    uint8_t* const m3 = mom_base + 3u * cache_stride;
    const uint8_t z2 = gf8_mul_rt(z1, z1);
    const uint8_t z3 = gf8_mul_rt(z2, z1);
    const auto lz1 = lut_of<Ops>(z1);
    const auto lz2 = lut_of<Ops>(z2);
    const auto lz3 = lut_of<Ops>(z3);
    size_t off = 0u;
    for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
        const V s = Ops::loadu(src + off);
        const auto sd = Ops::split(s);
        Ops::storeu(m0 + off, Ops::vxor(Ops::loadu(m0 + off), s));
        Ops::storeu(m1 + off, Ops::madd_split(Ops::loadu(m1 + off), sd, lz1));
        Ops::storeu(m2 + off, Ops::madd_split(Ops::loadu(m2 + off), sd, lz2));
        Ops::storeu(m3 + off, Ops::madd_split(Ops::loadu(m3 + off), sd, lz3));
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < coded_bytes) {
            const auto mk = Ops::tail_mask(coded_bytes - off);
            const V s = Ops::maskz_loadu(mk, src + off);
            const auto sd = Ops::split(s);
            Ops::mask_storeu(m0 + off, mk, Ops::vxor(Ops::maskz_loadu(mk, m0 + off), s));
            Ops::mask_storeu(m1 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m1 + off), sd, lz1));
            Ops::mask_storeu(m2 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m2 + off), sd, lz2));
            Ops::mask_storeu(m3 + off, mk, Ops::madd_split(Ops::maskz_loadu(mk, m3 + off), sd, lz3));
        }
    } else {
        for (; off < coded_bytes; ++off) {
            const uint8_t s = src[off];
            m0[off] ^= s;
            m1[off] ^= gf8_mul_rt(s, z1);
            m2[off] ^= gf8_mul_rt(s, z2);
            m3[off] ^= gf8_mul_rt(s, z3);
        }
    }
}

template <typename Ops>
static inline void impl_stream_m2_patch_folded_d5(uint8_t* cache_base, uint8_t* mom_base,
                                                  const uint8_t* rho_pows,
                                                  const uint8_t* const* srcs,
                                                  const uint8_t* dst_as, const uint8_t* dst_ks,
                                                  const uint16_t* c16s, const uint8_t* z8s,
                                                  uint32_t pair_cnt, uint32_t total_cnt,
                                                  size_t coded_bytes, size_t cache_stride) noexcept {
    if (total_cnt == 0u || coded_bytes == 0u) return;

    const uint32_t pair_end = pair_cnt * 2u;
    for (uint32_t i = 0u; i + 1u < pair_end && i + 1u < total_cnt; i += 2u) {
        const uint8_t* const sa = srcs[i];
        const uint8_t* const sb = srcs[i + 1u];
        add_folded5_scaled<Ops>(cache_base + static_cast<size_t>(dst_as[i]) * 5u * cache_stride,
                                sa, c16s[i], dst_ks[i], rho_pows, coded_bytes, cache_stride);
        add_folded5_scaled<Ops>(cache_base + static_cast<size_t>(dst_as[i + 1u]) * 5u * cache_stride,
                                sb, c16s[i + 1u], dst_ks[i + 1u], rho_pows, coded_bytes, cache_stride);
        m2_update_moments4_pair<Ops>(mom_base, sa, sb, z8s[i], coded_bytes, cache_stride);
    }
    for (uint32_t i = pair_end; i < total_cnt; ++i) {
        const uint8_t* const src = srcs[i];
        add_folded5_scaled<Ops>(cache_base + static_cast<size_t>(dst_as[i]) * 5u * cache_stride,
                                src, c16s[i], dst_ks[i], rho_pows, coded_bytes, cache_stride);
        m2_update_moments4_single<Ops>(mom_base, src, z8s[i], coded_bytes, cache_stride);
    }
}

// ============================================================================
// 9. Direct In-Register Planar GF(2^32) 1-Dst Dot & 1-Src Fan-Out (ZERO stack buffers!)
// ============================================================================

template <typename Ops, bool Accumulate>
static SERVAL_NOINLINE void vec_mul_gf32_neon_pass1(
    uint8_t* dp, size_t dq, const uint8_t* sp, size_t sq, size_t n, const Tw32Entry& tw) noexcept {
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
            if constexpr (Accumulate) {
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
                Ops::storeu(dp + off, Accumulate ? Ops::vxor3(Ops::loadu(dp + off), p0, q0) : Ops::vxor(p0, q0));
                nibble_vec_fence2(m, p1);
                const V q1 = Ops::madd_split(m, s2, lut_streamed_of<Ops>(tw.k[5]));
                Ops::storeu(dp + dq2 + off, Accumulate ? Ops::vxor3(Ops::loadu(dp + dq2 + off), p1, q1) : Ops::vxor(p1, q1));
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
        if constexpr (Accumulate) {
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

template <typename Ops, bool Accumulate>
static SERVAL_NOINLINE void vec_mul_gf32_hoisted_range(
    uint8_t* dp, const uint8_t* sp, size_t q, size_t n, const Tw32Entry& tw) noexcept {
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
                vec_mul_gf32_neon_pass1<Ops, Accumulate>(dp, q, sp, q, vec_n, tw);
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
                    vec_mul_gf32_neon_pass1<Ops, false>(tmp_p, kTile, sp + off, q, chunk, tw);
                    vec_mul_gf32_neon_pass2<Ops>(tmp_p, kTile, sp + off, q, chunk, tw);
                    if constexpr (Accumulate) {
                        vec_xor_range<Ops>(dp + off, tmp_p, chunk);
                        vec_xor_range<Ops>(dp + q + off, tmp_p + kTile, chunk);
                        vec_xor_range<Ops>(dp + q2 + off, tmp_p + 2u * kTile, chunk);
                        vec_xor_range<Ops>(dp + q3 + off, tmp_p + 3u * kTile, chunk);
                    } else {
                        vec_copy_range<Ops>(dp + off, tmp_p, chunk);
                        vec_copy_range<Ops>(dp + q + off, tmp_p + kTile, chunk);
                        vec_copy_range<Ops>(dp + q2 + off, tmp_p + 2u * kTile, chunk);
                        vec_copy_range<Ops>(dp + q3 + off, tmp_p + 3u * kTile, chunk);
                    }
                }
            }
        }
        for (size_t off = vec_n; off < n; ++off) {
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
            if constexpr (Accumulate) {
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
            Ops::storeu(dp + off, Accumulate ? Ops::vxor3(Ops::loadu(dp + off), p0, q0) : Ops::vxor(p0, q0));
            const V q1 = Ops::madd_split(m, Ops::split_xor(s2, s3), l5);
            Ops::storeu(dp + q2 + off, Accumulate ? Ops::vxor3(Ops::loadu(dp + q2 + off), p1, q1) : Ops::vxor(p1, q1));
        }
        nibble_vec_fence2(u0, u1);
        {
            const auto su0 = Ops::split(u0);
            const auto su1 = Ops::split(u1);
            const V m = Ops::mul_split(su0, l6);
            const V r0 = Ops::madd_split(m, su1, l7);
            Ops::storeu(dp + q + off, Accumulate ? Ops::vxor3(Ops::loadu(dp + q + off), p0, r0) : Ops::vxor(p0, r0));
            const V r1 = Ops::madd_split(m, Ops::split_xor(su0, su1), l8);
            Ops::storeu(dp + q3 + off, Accumulate ? Ops::vxor3(Ops::loadu(dp + q3 + off), p1, r1) : Ops::vxor(p1, r1));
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
            const V out0 = Accumulate ? Ops::vxor3(Ops::maskz_loadu(mk, dp + off), p0, q0) : Ops::vxor(p0, q0);
            const V out1 = Accumulate ? Ops::vxor3(Ops::maskz_loadu(mk, dp + q2 + off), p1, q1) : Ops::vxor(p1, q1);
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
                                 Accumulate ? Ops::vxor3(Ops::maskz_loadu(mk, dp + q + off), p0, r0) : Ops::vxor(p0, r0));
                Ops::mask_storeu(dp + q3 + off, mk,
                                 Accumulate ? Ops::vxor3(Ops::maskz_loadu(mk, dp + q3 + off), p1, r1) : Ops::vxor(p1, r1));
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
            if constexpr (Accumulate) {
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
            vec_zero_range<Ops>(dp, n);
            vec_zero_range<Ops>(dp + q, n);
            vec_zero_range<Ops>(dp + q * 2u, n);
            vec_zero_range<Ops>(dp + q * 3u, n);
        }
        return;
    }
    if (c == 1u) {
        if (accumulate) {
            vec_xor_range<Ops>(dp, sp, n);
            vec_xor_range<Ops>(dp + q, sp + q, n);
            vec_xor_range<Ops>(dp + q * 2u, sp + q * 2u, n);
            vec_xor_range<Ops>(dp + q * 3u, sp + q * 3u, n);
        } else if (dp != sp) {
            vec_copy_range<Ops>(dp, sp, n);
            vec_copy_range<Ops>(dp + q, sp + q, n);
            vec_copy_range<Ops>(dp + q * 2u, sp + q * 2u, n);
            vec_copy_range<Ops>(dp + q * 3u, sp + q * 3u, n);
        }
        return;
    }
    if ((c >> 8u) == 0u) {
        // Zero and one were handled above. Rechecking them on each plane
        // makes Clang save the live NEON lookup table across bzero calls.
        // GCC already folds these checks and grows the slab if specialized.
#if defined(__clang__) && (defined(__aarch64__) || defined(_M_ARM64))
        constexpr bool skip_trivial = true;
#else
        constexpr bool skip_trivial = false;
#endif
        const uint8_t c8 = static_cast<uint8_t>(c);
        vec_mul_gf8_range<Ops, skip_trivial>(dp, sp, c8, n, accumulate);
        vec_mul_gf8_range<Ops, skip_trivial>(dp + q, sp + q, c8, n, accumulate);
        vec_mul_gf8_range<Ops, skip_trivial>(dp + q * 2u, sp + q * 2u, c8, n, accumulate);
        vec_mul_gf8_range<Ops, skip_trivial>(dp + q * 3u, sp + q * 3u, c8, n, accumulate);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        vec_mul_gf16_c16_range<Ops>(dp, dp + q * 2u, sp, sp + q * 2u, c16, n, accumulate);
        vec_mul_gf16_c16_range<Ops>(dp + q, dp + q * 3u, sp + q, sp + q * 3u, c16, n, accumulate);
        return;
    }
    const Tw32Entry tw = make_tw32_rt(c);
    if (accumulate) {
        vec_mul_gf32_hoisted_range<Ops, true>(dp, sp, q, n, tw);
    } else {
        vec_mul_gf32_hoisted_range<Ops, false>(dp, sp, q, n, tw);
    }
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
