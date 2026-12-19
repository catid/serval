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

consteval uint32_t gf32_mul_ce(uint32_t a, uint32_t b) noexcept {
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

consteval uint64_t gf64_mul_ce(uint64_t a, uint64_t b) noexcept {
    const uint32_t a0 = static_cast<uint32_t>(a);
    const uint32_t a1 = static_cast<uint32_t>(a >> 32u);
    const uint32_t b0 = static_cast<uint32_t>(b);
    const uint32_t b1 = static_cast<uint32_t>(b >> 32u);
    const uint32_t p0 = gf32_mul_ce(a0, b0);
    const uint32_t p1 = gf32_mul_ce(0x20000000u, gf32_mul_ce(a1, b1));
    const uint32_t p2 = gf32_mul_ce(a0 ^ a1, b0 ^ b1);
    return static_cast<uint64_t>(p0 ^ p1) | (static_cast<uint64_t>(p0 ^ p2) << 32u);
}

consteval uint64_t gf64_inv_ce(uint64_t a) noexcept {
    if (a == 0u) return 0u;
    const uint32_t a0 = static_cast<uint32_t>(a);
    const uint32_t a1 = static_cast<uint32_t>(a >> 32u);
    const uint32_t norm = gf32_mul_ce(a0, a0 ^ a1) ^
                          gf32_mul_ce(0x20000000u, gf32_mul_ce(a1, a1));
    const uint32_t inv_n = gf32_inv_ce(norm);
    const uint32_t lo = gf32_mul_ce(a0 ^ a1, inv_n);
    const uint32_t hi = gf32_mul_ce(a1, inv_n);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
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

struct Tw64Entry {
    Tw32Entry a{};
    Tw32Entry b{};
    Tw32Entry s{};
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
    Tw64Entry tw64[128]{};
};

consteval TinyTwiddleTables make_tiny_twiddles_ce() noexcept {
    TinyTwiddleTables tbl{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        const uint32_t c32 = gf32_inv_ce(0x80000000u ^ z);
        tbl.tw32[z] = make_tw32_ce(c32);
        const uint64_t c64 = gf64_inv_ce((uint64_t{1u} << 63u) ^ static_cast<uint64_t>(z));
        const uint32_t c0 = static_cast<uint32_t>(c64);
        const uint32_t c1 = static_cast<uint32_t>(c64 >> 32u);
        tbl.tw64[z].a = make_tw32_ce(c0);
        tbl.tw64[z].b = make_tw32_ce(gf32_mul_ce(0x20000000u, c1));
        tbl.tw64[z].s = make_tw32_ce(c0 ^ c1);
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
static CHEETAH_FORCE_INLINE typename Ops::Lut lut_of(uint8_t c) noexcept {
    return Ops::load_lut(kNibble.entry[c].lo, kNibble.entry[c].hi);
}

template <typename Ops>
static CHEETAH_FORCE_INLINE typename Ops::Lut lut_streamed_of(uint8_t c) noexcept {
    return Ops::load_lut_streamed(kNibble.entry[c].lo, kNibble.entry[c].hi);
}

template <typename Ops>
static CHEETAH_FORCE_INLINE typename Ops::Lut lut_lanes_of(const uint8_t cs[Ops::kLanes16]) noexcept {
    const uint8_t* lo_p[Ops::kLanes16];
    const uint8_t* hi_p[Ops::kLanes16];
    for (uint32_t l = 0u; l < Ops::kLanes16; ++l) {
        lo_p[l] = kNibble.entry[cs[l]].lo;
        hi_p[l] = kNibble.entry[cs[l]].hi;
    }
    return Ops::load_lut_lanes(lo_p, hi_p);
}

template <typename Ops>
static inline void vec_zero_range(uint8_t* dst, size_t n) noexcept {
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
    for (; off + Ops::kW <= n; off += Ops::kW) {
        Ops::storeu(dst + off, Ops::vxor(Ops::loadu(dst + off), Ops::loadu(src + off)));
    }
    if constexpr (Ops::kHasMaskedTail) {
        if (off < n) {
            const auto m = Ops::tail_mask(n - off);
            Ops::mask_storeu(dst + off, m, Ops::vxor(Ops::maskz_loadu(m, dst + off), Ops::maskz_loadu(m, src + off)));
        }
    } else {
        for (; off < n; ++off) dst[off] ^= src[off];
    }
}

template <typename Ops>
static inline void vec_mul_gf8_range(uint8_t* dst, const uint8_t* src, uint8_t c,
                                     size_t n, bool accumulate) noexcept {
    if (n == 0u) return;
    if (c == 0u) {
        if (!accumulate) std::memset(dst, 0, n);
        return;
    }
    if (c == 1u) {
        if (accumulate) {
            vec_xor_range<Ops>(dst, src, n);
        } else if (dst != src) {
            std::memcpy(dst, src, n);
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
        } else {
            for (; off < n; ++off) dst[off] ^= gf8_mul_rt(src[off], c);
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
        } else {
            for (; off < n; ++off) dst[off] = gf8_mul_rt(src[off], c);
        }
    }
}

template <typename Ops>
static CHEETAH_NOINLINE void vec_mul_gf16_range(uint8_t* d0, uint8_t* d1,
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

template <typename V>
static CHEETAH_FORCE_INLINE void nibble_vec_fence([[maybe_unused]] V& v) noexcept {
#if defined(__aarch64__) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+w"(v));
#elif defined(__AVX512F__) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+v"(v));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+x"(v));
#endif
}

template <typename V>
static CHEETAH_FORCE_INLINE void nibble_vec_fence2([[maybe_unused]] V& a,
                                                   [[maybe_unused]] V& b) noexcept {
#if defined(__aarch64__) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+w"(a), "+w"(b));
#elif defined(__AVX512F__) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+v"(a), "+v"(b));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(_MSC_VER)
    asm volatile("" : "+x"(a), "+x"(b));
#endif
}

// ============================================================================
// 1. T32 & T64 64-Byte Planar Leaves (Multi-Lane Parallel: 4x ZMM, 2x YMM, 1x XMM/NEON)
// ============================================================================

// 4-accumulator GF(2^32) planar MAC (saves 2 ZMMs on T32 and 6 ZMMs on T64 -> 0 spills!):
// Accumulates directly into (y0, y1, y2, y3) where output planes are [y0, y2, y1, y3].
template <typename Ops>
static CHEETAH_FORCE_INLINE void gf32_mac_acc4_luts(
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
static inline void impl_tiny_scale_gf32_64b(uint8_t* dst, const uint8_t* src,
                                            uint32_t c32, bool accumulate) noexcept {
    if (c32 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c32 == 1u) {
        if (accumulate) {
            vec_xor_range<Ops>(dst, src, 64u);
        } else if (dst != src) {
            std::memcpy(dst, src, 64u);
        }
        return;
    }
    using V = typename Ops::Vec;
    const uint8_t* s_arr[1] = {src};
    Tw32Entry tws[Ops::kLanes16]{};
    tws[0] = make_tw32_rt(c32);
    V y0 = Ops::zero(), y1 = Ops::zero(), y2 = Ops::zero(), y3 = Ops::zero();
    gf32_mac_acc4_luts<Ops>(y0, y1, y2, y3,
                            Ops::load_pkt_lanes16(s_arr, 1u, 0u),
                            Ops::load_pkt_lanes16(s_arr, 1u, 32u),
                            Ops::load_pkt_lanes16(s_arr, 1u, 16u),
                            Ops::load_pkt_lanes16(s_arr, 1u, 48u), tws);
    finish_gf32_64b_lanes<Ops>(dst, y0, y1, y2, y3, accumulate);
}

template <typename Ops>
static CHEETAH_FORCE_INLINE void gf32_mac_acc4_lanes16_narrow(
    typename Ops::Vec& y0, typename Ops::Vec& y1,
    typename Ops::Vec& y2, typename Ops::Vec& y3,
    const uint8_t* const* srcs, uint32_t rem,
    const Tw32Entry tws[Ops::kLanes16]) noexcept {
    using V = typename Ops::Vec;
    uint8_t cs[Ops::kLanes16];
    V v0 = Ops::load_pkt_lanes16(srcs, rem, 0u);
    V v1 = Ops::load_pkt_lanes16(srcs, rem, 32u);
    {
        auto s0 = Ops::split(v0);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[0];
        V m = Ops::mul_split(s0, lut_lanes_of<Ops>(cs));
        nibble_vec_fence(m);
        const auto s1 = Ops::split(v1);
        s0 = Ops::split_xor(s0, s1);
        nibble_vec_fence2(s0.lo, s0.hi);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[1];
        const V p0 = Ops::madd_split(m, s1, lut_lanes_of<Ops>(cs));
        y0 = Ops::vxor(y0, p0);
        y2 = Ops::vxor(y2, p0);
        nibble_vec_fence2(y0, y2);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[2];
        const V p1 = Ops::madd_split(m, s0, lut_lanes_of<Ops>(cs));
        y1 = Ops::vxor(y1, p1);
        y3 = Ops::vxor(y3, p1);
    }
    nibble_vec_fence2(y1, y3);
    nibble_vec_fence2(v0, v1);
    {
        const V v2 = Ops::load_pkt_lanes16(srcs, rem, 16u);
        v0 = Ops::vxor(v0, v2);
        auto s2 = Ops::split(v2);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[3];
        V m = Ops::mul_split(s2, lut_lanes_of<Ops>(cs));
        nibble_vec_fence2(m, v0);
        const V v3 = Ops::load_pkt_lanes16(srcs, rem, 48u);
        v1 = Ops::vxor(v1, v3);
        const auto s3 = Ops::split(v3);
        s2 = Ops::split_xor(s2, s3);
        nibble_vec_fence2(s2.lo, s2.hi);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[4];
        y0 = Ops::madd_split(Ops::vxor(y0, m), s3, lut_lanes_of<Ops>(cs));
        nibble_vec_fence2(y0, v1);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[5];
        y1 = Ops::madd_split(Ops::vxor(y1, m), s2, lut_lanes_of<Ops>(cs));
    }
    nibble_vec_fence(y1);
    nibble_vec_fence2(v0, v1);
    {
        auto su0 = Ops::split(v0);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[6];
        V m = Ops::mul_split(su0, lut_lanes_of<Ops>(cs));
        nibble_vec_fence(m);
        const auto su1 = Ops::split(v1);
        su0 = Ops::split_xor(su0, su1);
        nibble_vec_fence2(su0.lo, su0.hi);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[7];
        y2 = Ops::madd_split(Ops::vxor(y2, m), su1, lut_lanes_of<Ops>(cs));
        nibble_vec_fence2(y2, m);
        for (uint32_t l = 0u; l < Ops::kLanes16; ++l) cs[l] = tws[l].k[8];
        y3 = Ops::madd_split(Ops::vxor(y3, m), su0, lut_lanes_of<Ops>(cs));
    }
    nibble_vec_fence2(y2, y3);
}

template <typename Ops>
static inline void impl_tiny_dot_gf32_64b(uint8_t* dst, const uint8_t* const* srcs,
                                          const uint32_t* coeffs, uint32_t cnt,
                                          bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        impl_tiny_scale_gf32_64b<Ops>(dst, srcs[0], coeffs[0], accumulate);
        return;
    }
    using V = typename Ops::Vec;
    V y0 = Ops::zero(), y1 = Ops::zero(), y2 = Ops::zero(), y3 = Ops::zero();
    for (uint32_t i = 0u; i < cnt; i += Ops::kLanes16) {
        const uint32_t rem = (cnt - i < Ops::kLanes16) ? (cnt - i) : Ops::kLanes16;
        Tw32Entry tws[Ops::kLanes16];
        for (uint32_t l = 0u; l < rem; ++l) {
            tws[l] = make_tw32_rt(coeffs[i + l]);
        }
        for (uint32_t l = rem; l < Ops::kLanes16; ++l) {
            tws[l] = tws[0];
        }
        if constexpr (!Ops::kLargeRegFile) {
            gf32_mac_acc4_lanes16_narrow<Ops>(y0, y1, y2, y3, srcs + i, rem, tws);
        } else {
            gf32_mac_acc4_luts<Ops>(y0, y1, y2, y3,
                                    Ops::load_pkt_lanes16(srcs + i, rem, 0u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 32u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 16u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 48u), tws);
        }
    }
    finish_gf32_64b_lanes<Ops>(dst, y0, y1, y2, y3, accumulate);
}

template <typename Ops>
static inline void impl_tiny_dot_gf32_64b_indexed(uint8_t* dst, const uint8_t* const* srcs,
                                                  const uint8_t* z_idx, uint32_t cnt,
                                                  bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    using V = typename Ops::Vec;
    V y0 = Ops::zero(), y1 = Ops::zero(), y2 = Ops::zero(), y3 = Ops::zero();
    for (uint32_t i = 0u; i < cnt; i += Ops::kLanes16) {
        const uint32_t rem = (cnt - i < Ops::kLanes16) ? (cnt - i) : Ops::kLanes16;
        Tw32Entry tws[Ops::kLanes16];
        for (uint32_t l = 0u; l < rem; ++l) {
            tws[l] = kTinyTw.tw32[z_idx[i + l] & 127u];
        }
        for (uint32_t l = rem; l < Ops::kLanes16; ++l) {
            tws[l] = tws[0];
        }
        if constexpr (!Ops::kLargeRegFile) {
            gf32_mac_acc4_lanes16_narrow<Ops>(y0, y1, y2, y3, srcs + i, rem, tws);
        } else {
            gf32_mac_acc4_luts<Ops>(y0, y1, y2, y3,
                                    Ops::load_pkt_lanes16(srcs + i, rem, 0u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 32u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 16u),
                                    Ops::load_pkt_lanes16(srcs + i, rem, 48u), tws);
        }
    }
    finish_gf32_64b_lanes<Ops>(dst, y0, y1, y2, y3, accumulate);
}

// GF(2^64) 64-byte planar: 8 planes of 8 B ([a0, a2, a1, a3 | b0, b2, b1, b3]).
// 4-accumulator GF(2^32) MAC over 8B lanes (packs `Ops::kLanes16` packets in parallel):
// loads each pair of source planes fresh from L1D inside each Karatsuba phase
// so peak live vector regs stays <= 11/16 (0 loop spills!).
template <typename Ops>
static CHEETAH_FORCE_INLINE void gf32_mac_acc4_lanes8_narrow(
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

template <typename Ops, int Phase>
static CHEETAH_NOINLINE void tiny_dot_gf64_pass_coeffs(uint8_t out32[32],
                                                       const uint8_t* const* srcs,
                                                       const uint64_t* coeffs,
                                                       uint32_t cnt) noexcept {
    using V = typename Ops::Vec;
    V y0 = Ops::zero(), y1 = Ops::zero(), y2 = Ops::zero(), y3 = Ops::zero();
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
#endif
    for (uint32_t i = 0u; i < cnt; i += Ops::kLanes16) {
        const uint32_t rem = (cnt - i < Ops::kLanes16) ? (cnt - i) : Ops::kLanes16;
        Tw32Entry tw[Ops::kLanes16];
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
        for (uint32_t l = 0u; l < rem; ++l) {
            const uint64_t c = coeffs[i + l];
            if constexpr (Phase == 0) {
                tw[l] = make_tw32_rt(static_cast<uint32_t>(c));
            } else if constexpr (Phase == 1) {
                tw[l] = make_tw32_rt(gf32_mul_gamma_rt(static_cast<uint32_t>(c >> 32u)));
            } else {
                tw[l] = make_tw32_rt(static_cast<uint32_t>(c) ^ static_cast<uint32_t>(c >> 32u));
            }
        }
        if constexpr (Ops::kLargeRegFile) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
            for (uint32_t l = rem; l < Ops::kLanes16; ++l) tw[l] = tw[0];
            auto ld = [&](size_t rel) noexcept -> V {
                const V v = Ops::load_pkt_lanes8(srcs + i, rem, ((Phase == 1) ? 32u : 0u) + rel);
                return (Phase == 2) ? Ops::vxor(v, Ops::load_pkt_lanes8(srcs + i, rem, 32u + rel)) : v;
            };
            gf32_mac_acc4_luts<Ops>(y0, y1, y2, y3, ld(0u), ld(16u), ld(8u), ld(24u), tw);
        } else {
            const uint8_t* sp_pad[Ops::kLanes16];
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
            for (uint32_t l = 0u; l < Ops::kLanes16; ++l) {
                sp_pad[l] = (l < rem) ? srcs[i + l] : srcs[i];
                if (l >= rem) tw[l] = Tw32Entry{};
            }
            gf32_mac_acc4_lanes8_narrow<Ops>(
                y0, y1, y2, y3, sp_pad, Ops::kLanes16, (Phase == 1) ? 32u : 0u, (Phase == 2), tw);
        }
    }
    Ops::storeu16(out32 + 0u, Ops::pack_lo64(Ops::hsum_lanes16(y0), Ops::hsum_lanes16(y2)));
    Ops::storeu16(out32 + 16u, Ops::pack_lo64(Ops::hsum_lanes16(y1), Ops::hsum_lanes16(y3)));
}

template <typename Ops, int Phase>
static CHEETAH_NOINLINE void tiny_dot_gf64_pass_indexed(uint8_t out32[32],
                                                        const uint8_t* const* srcs,
                                                        const uint8_t* z_idx,
                                                        uint32_t cnt) noexcept {
    using V = typename Ops::Vec;
    V y0 = Ops::zero(), y1 = Ops::zero(), y2 = Ops::zero(), y3 = Ops::zero();
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
#endif
    for (uint32_t i = 0u; i < cnt; i += Ops::kLanes16) {
        const uint32_t rem = (cnt - i < Ops::kLanes16) ? (cnt - i) : Ops::kLanes16;
        Tw32Entry tw[Ops::kLanes16];
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
        for (uint32_t l = 0u; l < rem; ++l) {
            const Tw64Entry& e = kTinyTw.tw64[z_idx[i + l] & 127u];
            if constexpr (Phase == 0) tw[l] = e.a;
            else if constexpr (Phase == 1) tw[l] = e.b;
            else tw[l] = e.s;
        }
        if constexpr (Ops::kLargeRegFile) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
            for (uint32_t l = rem; l < Ops::kLanes16; ++l) tw[l] = tw[0];
            auto ld = [&](size_t rel) noexcept -> V {
                const V v = Ops::load_pkt_lanes8(srcs + i, rem, ((Phase == 1) ? 32u : 0u) + rel);
                return (Phase == 2) ? Ops::vxor(v, Ops::load_pkt_lanes8(srcs + i, rem, 32u + rel)) : v;
            };
            gf32_mac_acc4_luts<Ops>(y0, y1, y2, y3, ld(0u), ld(16u), ld(8u), ld(24u), tw);
        } else {
            const uint8_t* sp_pad[Ops::kLanes16];
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
            for (uint32_t l = 0u; l < Ops::kLanes16; ++l) {
                sp_pad[l] = (l < rem) ? srcs[i + l] : srcs[i];
                if (l >= rem) tw[l] = Tw32Entry{};
            }
            gf32_mac_acc4_lanes8_narrow<Ops>(
                y0, y1, y2, y3, sp_pad, Ops::kLanes16, (Phase == 1) ? 32u : 0u, (Phase == 2), tw);
        }
    }
    Ops::storeu16(out32 + 0u, Ops::pack_lo64(Ops::hsum_lanes16(y0), Ops::hsum_lanes16(y2)));
    Ops::storeu16(out32 + 16u, Ops::pack_lo64(Ops::hsum_lanes16(y1), Ops::hsum_lanes16(y3)));
}

template <typename Ops>
static inline void finish_tiny_gf64_from_passes(uint8_t* dst,
                                                const uint8_t tmpA[32],
                                                const uint8_t tmpB[32],
                                                const uint8_t tmpS[32],
                                                bool accumulate) noexcept {
    using V16 = typename Ops::Vec16;
    V16 lo0 = Ops::vxor16(Ops::loadu16(tmpA + 0u), Ops::loadu16(tmpB + 0u));
    V16 lo1 = Ops::vxor16(Ops::loadu16(tmpA + 16u), Ops::loadu16(tmpB + 16u));
    V16 hi0 = Ops::vxor16(Ops::loadu16(tmpA + 0u), Ops::loadu16(tmpS + 0u));
    V16 hi1 = Ops::vxor16(Ops::loadu16(tmpA + 16u), Ops::loadu16(tmpS + 16u));
    if (accumulate) {
        lo0 = Ops::vxor16(lo0, Ops::loadu16(dst + 0u));
        lo1 = Ops::vxor16(lo1, Ops::loadu16(dst + 16u));
        hi0 = Ops::vxor16(hi0, Ops::loadu16(dst + 32u));
        hi1 = Ops::vxor16(hi1, Ops::loadu16(dst + 48u));
    }
    Ops::storeu16(dst + 0u, lo0);
    Ops::storeu16(dst + 16u, lo1);
    Ops::storeu16(dst + 32u, hi0);
    Ops::storeu16(dst + 48u, hi1);
}

template <typename Ops>
static inline void impl_tiny_scale_gf64_64b(uint8_t* dst, const uint8_t* src,
                                            uint64_t c64, bool accumulate) noexcept {
    if (c64 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c64 == 1u) {
        if (accumulate) {
            vec_xor_range<Ops>(dst, src, 64u);
        } else if (dst != src) {
            std::memcpy(dst, src, 64u);
        }
        return;
    }
    const uint8_t* s_arr[1] = {src};
    alignas(16) uint8_t tmpA[32];
    alignas(16) uint8_t tmpB[32];
    alignas(16) uint8_t tmpS[32];
    tiny_dot_gf64_pass_coeffs<Ops, 0>(tmpA, s_arr, &c64, 1u);
    tiny_dot_gf64_pass_coeffs<Ops, 1>(tmpB, s_arr, &c64, 1u);
    tiny_dot_gf64_pass_coeffs<Ops, 2>(tmpS, s_arr, &c64, 1u);
    finish_tiny_gf64_from_passes<Ops>(dst, tmpA, tmpB, tmpS, accumulate);
}

template <typename Ops>
static inline void impl_tiny_dot_gf64_64b(uint8_t* dst, const uint8_t* const* srcs,
                                          const uint64_t* coeffs, uint32_t cnt,
                                          bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        impl_tiny_scale_gf64_64b<Ops>(dst, srcs[0], coeffs[0], accumulate);
        return;
    }
    alignas(16) uint8_t tmpA[32];
    alignas(16) uint8_t tmpB[32];
    alignas(16) uint8_t tmpS[32];
    tiny_dot_gf64_pass_coeffs<Ops, 0>(tmpA, srcs, coeffs, cnt);
    tiny_dot_gf64_pass_coeffs<Ops, 1>(tmpB, srcs, coeffs, cnt);
    tiny_dot_gf64_pass_coeffs<Ops, 2>(tmpS, srcs, coeffs, cnt);
    finish_tiny_gf64_from_passes<Ops>(dst, tmpA, tmpB, tmpS, accumulate);
}

template <typename Ops>
static inline void impl_tiny_dot_gf64_64b_indexed(uint8_t* dst, const uint8_t* const* srcs,
                                                  const uint8_t* z_idx, uint32_t cnt,
                                                  bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    alignas(16) uint8_t tmpA[32];
    alignas(16) uint8_t tmpB[32];
    alignas(16) uint8_t tmpS[32];
    tiny_dot_gf64_pass_indexed<Ops, 0>(tmpA, srcs, z_idx, cnt);
    tiny_dot_gf64_pass_indexed<Ops, 1>(tmpB, srcs, z_idx, cnt);
    tiny_dot_gf64_pass_indexed<Ops, 2>(tmpS, srcs, z_idx, cnt);
    finish_tiny_gf64_from_passes<Ops>(dst, tmpA, tmpB, tmpS, accumulate);
}

// ============================================================================
// 2. Streaming GF(2^16) 1-Dst Dot-Product
//    32-reg ISAs: 3-src / 2-src fused i-outer hoisted-LUT L1D-slab sweep
//                 (1x LUT load/src, 1x linear src read, 3x less dst R/W, 0 spills!).
//    16-reg ISAs: 2 KiB L1D-slab hoisted-LUT sweep (0 spills, 2 splits/vec).
// ============================================================================

#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
// Apple Silicon M-series (128 KiB 8-way L1d, 16 KiB pages): 12 x 8 KiB = 96 KiB stays L1d-resident.
static constexpr size_t kNibbleEvalSlab = 8192u;
#else
// Neoverse-V2 / Cortex-A / x86-64 (32-64 KiB L1d): 12 x 2 KiB = 24 KiB prevents L1d set thrashing.
static constexpr size_t kNibbleEvalSlab = 2048u;
#endif

template <typename Ops, bool Accumulate>
static CHEETAH_NOINLINE void vec_mul_gf16_2src_range(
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
static CHEETAH_NOINLINE void vec_mul_gf16_3src_range(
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
        if (!accumulate) std::memset(dst, 0, coded_bytes);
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
                        if (d0 != s0) std::memcpy(d0, s0, sl_len);
                        if (d1 != s0 + half) std::memcpy(d1, s0 + half, sl_len);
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
static CHEETAH_NOINLINE void impl_stream_m2_eval_cache_d1(uint8_t* dst, const uint8_t* cache_base,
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
                        std::memcpy(d0, base_a, sl_len);
                        std::memcpy(d1, base_a + half, sl_len);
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
            std::memset(dst + sl, 0, sl_len);
            std::memset(dst_hi + sl, 0, sl_len);
        }
    }
}

template <typename Ops>
static CHEETAH_NOINLINE void impl_stream_m2_eval_cache_d3_large(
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
static CHEETAH_NOINLINE void impl_stream_m2_eval_cache_d5_large_all_one(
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
static CHEETAH_NOINLINE void impl_stream_m2_eval_cache_d5_large_general(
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
static CHEETAH_NOINLINE void m2_eval_cache_strip_fallback(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* cache_base,
    uint32_t A, uint32_t d_lim, const uint8_t* c8_vec, const uint16_t* w16_vec,
    size_t half, size_t cache_stride, size_t stride_A) noexcept {
    static constexpr size_t kStrip = 512u;
    alignas(64) uint8_t fold_lo[kStrip];
    alignas(64) uint8_t fold_hi[kStrip];

    for (size_t sl = 0u; sl < half; sl += kStrip) {
        const size_t sl_len = (half - sl > kStrip) ? kStrip : (half - sl);
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * cache_stride + sl;
            std::memcpy(fold_lo, base_a, sl_len);
            std::memcpy(fold_hi, base_a + half, sl_len);
            for (uint32_t k = 1u; k < d_lim; ++k) {
                const uint8_t ck = c8_vec[k];
                if (ck == 0u) continue;
                const uint8_t* const pk = base_a + static_cast<size_t>(k) * stride_A;
                vec_mul_gf8_range<Ops>(fold_lo, pk, ck, sl_len, true);
                vec_mul_gf8_range<Ops>(fold_hi, pk + half, ck, sl_len, true);
            }
            vec_mul_gf16_c16_range<Ops>(dst + sl, dst_hi + sl, fold_lo, fold_hi, w, sl_len, acc_cur);
            acc_cur = true;
        }
        if (!acc_cur) {
            std::memset(dst + sl, 0, sl_len);
            std::memset(dst_hi + sl, 0, sl_len);
        }
    }
}

template <typename Ops>
static inline void impl_stream_m2_eval_cache(uint8_t* dst, const uint8_t* cache_base,
                                             uint32_t A, uint32_t d,
                                             const uint8_t* c8_vec, const uint16_t* w16_vec,
                                             size_t coded_bytes, size_t cache_stride) noexcept {
    if (coded_bytes == 0u || A == 0u) return;
    if (d == 0u) {
        std::memset(dst, 0, coded_bytes);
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
        std::memset(dst, 0, coded_bytes);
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
static CHEETAH_NOINLINE void m2_fold5_planes_narrow(
    uint8_t* fold_lo, uint8_t* fold_hi,
    const uint8_t* p0, const uint8_t* p0h,
    size_t cache_stride, const uint8_t* c8_vec, size_t sl_len) noexcept {
    using V = typename Ops::Vec;
    const size_t s1 = cache_stride;
    const size_t s2 = cache_stride * 2u;
    const size_t s3 = cache_stride * 3u;
    const size_t s4 = cache_stride * 4u;
    const auto lc1 = lut_of<Ops>(c8_vec[1]);
    const auto lc2 = lut_of<Ops>(c8_vec[2]);
    const auto lc3 = lut_of<Ops>(c8_vec[3]);
    const auto lc4 = lut_of<Ops>(c8_vec[4]);
    size_t off = 0u;
    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
        V f0 = Ops::loadu(p0 + off);
        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s1 + off)), lc1);
        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s2 + off)), lc2);
        nibble_vec_fence(f0);
        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s3 + off)), lc3);
        f0 = Ops::madd_split(f0, Ops::split(Ops::loadu(p0 + s4 + off)), lc4);
        Ops::storeu(fold_lo + off, f0);
    }
    off = 0u;
    for (; off + Ops::kW <= sl_len; off += Ops::kW) {
        V f1 = Ops::loadu(p0h + off);
        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s1 + off)), lc1);
        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s2 + off)), lc2);
        nibble_vec_fence(f1);
        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s3 + off)), lc3);
        f1 = Ops::madd_split(f1, Ops::split(Ops::loadu(p0h + s4 + off)), lc4);
        Ops::storeu(fold_hi + off, f1);
    }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; off < sl_len; ++off) {
#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(off));
#endif
        uint8_t f0 = p0[off], f1 = p0h[off];
        for (uint32_t k = 1u; k < 5u; ++k) {
            f0 = static_cast<uint8_t>(f0 ^ gf8_mul_rt(p0[k * cache_stride + off], c8_vec[k]));
            f1 = static_cast<uint8_t>(f1 ^ gf8_mul_rt(p0h[k * cache_stride + off], c8_vec[k]));
        }
        fold_lo[off] = f0;
        fold_hi[off] = f1;
    }
}

template <typename Ops>
static CHEETAH_NOINLINE void impl_stream_m2_eval_cache_cm_d5_narrow_general(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* cache_base,
    uint32_t A, const uint8_t* c8_vec, const uint16_t* w16_vec,
    size_t half, size_t cache_stride) noexcept {
    static constexpr size_t kStrip = 512u;
    alignas(64) uint8_t fold_lo[kStrip];
    alignas(64) uint8_t fold_hi[kStrip];
    for (size_t sl = 0u; sl < half; sl += kStrip) {
        const size_t sl_len = (half - sl > kStrip) ? kStrip : (half - sl);
        uint8_t* const d0 = dst + sl;
        uint8_t* const d1 = dst_hi + sl;
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a * 5u) * cache_stride + sl;
            m2_fold5_planes_narrow<Ops>(fold_lo, fold_hi, p0, p0 + half, cache_stride, c8_vec, sl_len);
            vec_mul_gf16_c16_range<Ops>(d0, d1, fold_lo, fold_hi, w, sl_len, acc_cur);
            acc_cur = true;
        }
    }
}

template <typename Ops>
static inline void impl_stream_m2_eval_cache_cm_d5(uint8_t* dst, const uint8_t* cache_base,
                                                   uint32_t A, const uint8_t* c8_vec,
                                                   const uint16_t* w16_vec,
                                                   size_t coded_bytes, size_t cache_stride) noexcept {
    if (coded_bytes == 0u || A == 0u) return;
    bool any_nz = false;
    for (uint32_t a = 0u; a < A; ++a) {
        if (w16_vec[a] != 0u) {
            any_nz = true;
            break;
        }
    }
    if (!any_nz) {
        std::memset(dst, 0, coded_bytes);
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

    impl_stream_m2_eval_cache_cm_d5_narrow_general<Ops>(dst, dst_hi, cache_base, A, c8_vec, w16_vec, half, cache_stride);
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

template <typename Ops>
static CHEETAH_NOINLINE void impl_stream_r4_fold_class_gf8_generic(uint8_t* class_base, uint32_t d_lim,
                                                                   const uint8_t* rho_pows,
                                                                   size_t coded_bytes, size_t cache_stride) noexcept {
    using V = typename Ops::Vec;
    size_t off = 0u;
    if constexpr (!Ops::kLargeRegFile) {
        alignas(32) uint8_t x_buf[8][Ops::kW];
        for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
            for (uint32_t k = 0u; k < d_lim; ++k) {
                Ops::storeu(x_buf[k], Ops::loadu(class_base + static_cast<size_t>(k) * cache_stride + off));
            }
            for (uint32_t h = 0u; h < d_lim; ++h) {
                V fh = Ops::loadu(x_buf[0]);
                uint32_t hk = h;
                for (uint32_t k = 1u; k < d_lim; ++k) {
                    const V xk = Ops::loadu(x_buf[k]);
                    fh = (hk == 0u) ? Ops::vxor(fh, xk)
                                    : Ops::madd_split(fh, Ops::split(xk), lut_streamed_of<Ops>(rho_pows[hk]));
                    hk += h;
                    if (hk >= d_lim) hk -= d_lim;
                }
                Ops::storeu(class_base + static_cast<size_t>(h) * cache_stride + off, fh);
            }
        }
    } else {
        for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
            const V x0 = Ops::loadu(class_base + off);
            const V x1 = (d_lim > 1u) ? Ops::loadu(class_base + 1u * cache_stride + off) : Ops::zero();
            const V x2 = (d_lim > 2u) ? Ops::loadu(class_base + 2u * cache_stride + off) : Ops::zero();
            const V x3 = (d_lim > 3u) ? Ops::loadu(class_base + 3u * cache_stride + off) : Ops::zero();
            const V x4 = (d_lim > 4u) ? Ops::loadu(class_base + 4u * cache_stride + off) : Ops::zero();
            const V x5 = (d_lim > 5u) ? Ops::loadu(class_base + 5u * cache_stride + off) : Ops::zero();
            const V x6 = (d_lim > 6u) ? Ops::loadu(class_base + 6u * cache_stride + off) : Ops::zero();
            const V x7 = (d_lim > 7u) ? Ops::loadu(class_base + 7u * cache_stride + off) : Ops::zero();
            for (uint32_t h = 0u; h < d_lim; ++h) {
                V fh = x0;
                uint32_t hk = h;
                auto step = [&](V xk) noexcept {
                    fh = (hk == 0u) ? Ops::vxor(fh, xk)
                                    : Ops::madd_split(fh, Ops::split(xk), lut_streamed_of<Ops>(rho_pows[hk]));
                    hk += h;
                    if (hk >= d_lim) hk -= d_lim;
                };
                if (d_lim > 1u) step(x1);
                if (d_lim > 2u) step(x2);
                if (d_lim > 3u) step(x3);
                if (d_lim > 4u) step(x4);
                if (d_lim > 5u) step(x5);
                if (d_lim > 6u) step(x6);
                if (d_lim > 7u) step(x7);
                Ops::storeu(class_base + static_cast<size_t>(h) * cache_stride + off, fh);
            }
        }
    }
    for (; off < coded_bytes; ++off) {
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
            // 16-reg ISAs (AVX2, SSSE3): single-pass zero-stack-buffer reduced DFT!
            // Hoists lA and lB (4 regs + m0f = 5 invariant regs), streaming lC/lD via lut_streamed_of (<= 13/16 regs live -> 0 spills, 0B stack!).
            const auto lA = lut_of<Ops>(kA);
            const auto lB = lut_of<Ops>(kB);
            for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
                const V x3 = Ops::loadu(c3 + off);
                const V x4 = Ops::loadu(c4 + off);
                V u1 = Ops::vxor(Ops::loadu(c1 + off), x4);
                V u2 = Ops::vxor(Ops::loadu(c2 + off), x3);
                const V w = Ops::vxor(u1, u2);
                const V x0 = Ops::loadu(c0 + off);
                Ops::storeu(c0 + off, Ops::vxor(x0, w));
                const auto sw = Ops::split(w);
                V p0 = Ops::mul_split(sw, lA);
                V t1 = Ops::madd_split(x0, sw, lB);
                t1 = Ops::madd_split(t1, Ops::split(Ops::vxor(x3, x4)), lA);
                V f1_base = Ops::vxor(t1, x3);
                V f2_base = Ops::vxor(t1, x4);
                nibble_vec_fence2(f1_base, f2_base);
                V f1 = Ops::madd_split(f1_base, Ops::split(u1), lut_streamed_of<Ops>(kC));
                Ops::storeu(c1 + off, f1);
                Ops::storeu(c4 + off, Ops::vxor3(f1, p0, u2));
                nibble_vec_fence(p0);
                V f2 = Ops::madd_split(f2_base, Ops::split(u2), lut_streamed_of<Ops>(kD));
                Ops::storeu(c2 + off, f2);
                Ops::storeu(c3 + off, Ops::vxor3(f2, p0, u1));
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
static CHEETAH_NOINLINE void r4_add_src_step2_large(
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
static CHEETAH_FORCE_INLINE void impl_stream_r4_add_src_fused_core(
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
static CHEETAH_NOINLINE void m2_rebuild_source_fused_m4(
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
static CHEETAH_NOINLINE void m2_update_moments4_pair(uint8_t* mom_base,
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
static CHEETAH_NOINLINE void m2_update_moments4_single(uint8_t* mom_base,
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
static CHEETAH_NOINLINE void vec_mul_gf32_neon_pass1(
    uint8_t* dp, size_t dq, const uint8_t* sp, size_t sq, size_t n, const Tw32Entry& tw) noexcept {
    using V = typename Ops::Vec;
    const size_t dq2 = dq * 2u, dq3 = dq * 3u;
    const size_t sq2 = sq * 2u, sq3 = sq * 3u;
    if constexpr (!Ops::kLargeRegFile) {
        // 16-reg ISAs (AVX2, SSSE3): hoist 2 LUT pairs (4 regs + m0f = 5 invariant regs) and stream
        // the remaining 4 LUT pairs from L1D-hot kNibble with SSA fences on m (<= 14/16 regs -> 0 spills!).
        const auto l0 = lut_of<Ops>(tw.k[0]);
        const auto l1 = lut_of<Ops>(tw.k[1]);
        for (size_t off = 0u; off + Ops::kW <= n; off += Ops::kW) {
            V p0, p1;
            {
                auto s0 = Ops::split(Ops::loadu(sp + off));
                V m = Ops::mul_split(s0, l0);
                nibble_vec_fence(m);
                const auto s1 = Ops::split(Ops::loadu(sp + sq2 + off));
                s0 = Ops::split_xor(s0, s1);
                p0 = Ops::madd_split(m, s1, l1);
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
    // ARM64 NEON Pass 1 (6 LUT pairs = 12 Q regs, <= 21 live Q regs -> 0 Q-register spills on Clang & GCC).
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
static CHEETAH_NOINLINE void vec_mul_gf32_neon_pass2(
    uint8_t* dp, size_t dq, const uint8_t* sp, size_t sq, size_t n, const Tw32Entry& tw) noexcept {
    // ARM64 NEON Pass 2 (3 LUT pairs = 6 Q regs, <= 15 live Q regs -> 0 Q-register spills on Clang & GCC).
    using V = typename Ops::Vec;
    const size_t dq3 = dq * 3u;
    const size_t sq2 = sq * 2u, sq3 = sq * 3u;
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
static CHEETAH_NOINLINE void vec_mul_gf32_hoisted_range(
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
                for (size_t off = 0u; off < vec_n; off += kTile) {
                    const size_t chunk = (vec_n - off > kTile) ? kTile : (vec_n - off);
                    vec_mul_gf32_neon_pass1<Ops, false>(tmp, kTile, sp + off, q, chunk, tw);
                    vec_mul_gf32_neon_pass2<Ops>(tmp, kTile, sp + off, q, chunk, tw);
                    if constexpr (Accumulate) {
                        vec_xor_range<Ops>(dp + off, tmp, chunk);
                        vec_xor_range<Ops>(dp + q + off, tmp + kTile, chunk);
                        vec_xor_range<Ops>(dp + q2 + off, tmp + 2u * kTile, chunk);
                        vec_xor_range<Ops>(dp + q3 + off, tmp + 3u * kTile, chunk);
                    } else {
                        std::memcpy(dp + off, tmp, chunk);
                        std::memcpy(dp + q + off, tmp + kTile, chunk);
                        std::memcpy(dp + q2 + off, tmp + 2u * kTile, chunk);
                        std::memcpy(dp + q3 + off, tmp + 3u * kTile, chunk);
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
static inline void vec_mul_gf32_c32_slab(uint8_t* dp, const uint8_t* sp,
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
            std::memcpy(dp, sp, n);
            std::memcpy(dp + q, sp + q, n);
            std::memcpy(dp + q * 2u, sp + q * 2u, n);
            std::memcpy(dp + q * 3u, sp + q * 3u, n);
        }
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        vec_mul_gf8_range<Ops>(dp, sp, c8, n, accumulate);
        vec_mul_gf8_range<Ops>(dp + q, sp + q, c8, n, accumulate);
        vec_mul_gf8_range<Ops>(dp + q * 2u, sp + q * 2u, c8, n, accumulate);
        vec_mul_gf8_range<Ops>(dp + q * 3u, sp + q * 3u, c8, n, accumulate);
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
static CHEETAH_FORCE_INLINE void gf32_mac_acc4_narrow_streamed(
    typename Ops::Vec& y0, typename Ops::Vec& y1,
    typename Ops::Vec& y2, typename Ops::Vec& y3,
    const uint8_t* sp, size_t q, size_t q2, size_t q3,
    const Tw32Entry& tw) noexcept {
    using V = typename Ops::Vec;
    {
#if defined(__GNUC__) || defined(__clang__)
        asm("" : "+r"(sp));
#endif
        auto s0 = Ops::split(Ops::loadu(sp));
        V m = Ops::mul_split(s0, lut_streamed_of<Ops>(tw.k[0]));
        nibble_vec_fence(m);
        const auto s1 = Ops::split(Ops::loadu(sp + q2));
        s0 = Ops::split_xor(s0, s1);
        V p0 = Ops::madd_split(m, s1, lut_streamed_of<Ops>(tw.k[1]));
        y0 = Ops::vxor(y0, p0);
        y2 = Ops::vxor(y2, p0);
        nibble_vec_fence(m);
        const V p1 = Ops::madd_split(m, s0, lut_streamed_of<Ops>(tw.k[2]));
        y1 = Ops::vxor(y1, p1);
        y3 = Ops::vxor(y3, p1);
    }
    nibble_vec_fence2(y0, y1);
    nibble_vec_fence2(y2, y3);
    {
#if defined(__GNUC__) || defined(__clang__)
        asm("" : "+r"(sp));
#endif
        auto s2 = Ops::split(Ops::loadu(sp + q));
        V m = Ops::mul_split(s2, lut_streamed_of<Ops>(tw.k[3]));
        nibble_vec_fence(m);
        const auto s3 = Ops::split(Ops::loadu(sp + q3));
        s2 = Ops::split_xor(s2, s3);
        y0 = Ops::madd_split(Ops::vxor(y0, m), s3, lut_streamed_of<Ops>(tw.k[4]));
        nibble_vec_fence2(y0, m);
        y1 = Ops::madd_split(Ops::vxor(y1, m), s2, lut_streamed_of<Ops>(tw.k[5]));
    }
    nibble_vec_fence2(y0, y1);
    {
#if defined(__GNUC__) || defined(__clang__)
        asm("" : "+r"(sp));
#endif
        auto u0 = Ops::split(Ops::vxor(Ops::loadu(sp), Ops::loadu(sp + q)));
        V m = Ops::mul_split(u0, lut_streamed_of<Ops>(tw.k[6]));
        nibble_vec_fence(m);
        const uint8_t* sp2 = sp + q2;
        const uint8_t* sp3 = sp + q3;
#if defined(__GNUC__) || defined(__clang__)
        asm("" : "+r"(sp2), "+r"(sp3));
#endif
        const auto u1 = Ops::split(Ops::vxor(Ops::loadu(sp2), Ops::loadu(sp3)));
        u0 = Ops::split_xor(u0, u1);
        y2 = Ops::madd_split(Ops::vxor(y2, m), u1, lut_streamed_of<Ops>(tw.k[7]));
        nibble_vec_fence2(y2, m);
        y3 = Ops::madd_split(Ops::vxor(y3, m), u0, lut_streamed_of<Ops>(tw.k[8]));
    }
    nibble_vec_fence2(y2, y3);
}

template <typename Ops>
static inline void impl_stream_dot_gf32_1dst(uint8_t* dst, const uint8_t* const* srcs,
                                             const uint32_t* coeffs, uint32_t cnt,
                                             size_t coded_bytes, bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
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
                gf32_mac_acc4_narrow_streamed<Ops>(y0, y1, y2, y3, sp, q, q2, q3, tw);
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
                vec_mul_gf32_c32_slab<Ops>(dsts[k] + sl, sp, q, sl_len, coeffs[k], accumulate);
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
                gf32_mac_acc4_narrow_streamed<Ops>(y0, y1, y2, y3, sp, q, q2, q3, tw);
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

// Self-reciprocal polynomial constant-sharing & loop-inverted register-resident parity leaves:
// Correspondence with Jeff Reid <jeffareid@jeffareid.net>
template <typename Ops>
static inline void impl_stream_uep_sr4_gf8(uint8_t* sr_cache, size_t slot_stride,
                                           const uint8_t* const* srcs, uint32_t cnt,
                                           size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    uint8_t* const p0 = sr_cache + 0u * slot_stride;
    uint8_t* const p1 = sr_cache + 1u * slot_stride;
    uint8_t* const p2 = sr_cache + 2u * slot_stride;
    uint8_t* const p3 = sr_cache + 3u * slot_stride;
    if (cnt == 0u) {
        vec_zero_range<Ops>(p0, coded_bytes);
        vec_zero_range<Ops>(p1, coded_bytes);
        vec_zero_range<Ops>(p2, coded_bytes);
        vec_zero_range<Ops>(p3, coded_bytes);
        return;
    }

    using V = typename Ops::Vec;
    const auto l38 = lut_of<Ops>(0x38u);
    const auto lCF = lut_of<Ops>(0xCFu);
    size_t off = 0u;

    if constexpr (Ops::kLargeRegFile) {
        // 32-reg ISAs (AVX-512 128 B paired-ZMM, ARM64 NEON 32 B paired-Q): <= 18/32 regs -> 0 spills!
        for (; off + 2u * Ops::kW <= coded_bytes; off += 2u * Ops::kW) {
            V r0a = Ops::zero(), r1a = Ops::zero(), r2a = Ops::zero(), r3a = Ops::zero();
            V r0b = Ops::zero(), r1b = Ops::zero(), r2b = Ops::zero(), r3b = Ops::zero();
            for (uint32_t t = 0u; t < cnt; ++t) {
                const uint8_t* const sp = srcs[t] + off;
                {
                    const V fa = Ops::vxor(r3a, Ops::loadu(sp));
                    const auto sfa = Ops::split(fa);
                    const V aa = Ops::mul_split(sfa, l38);
                    const V ba = Ops::mul_split(sfa, lCF);
                    r3a = Ops::vxor(r2a, aa);
                    r2a = Ops::vxor(r1a, ba);
                    r1a = Ops::vxor(r0a, aa);
                    r0a = fa;
                }
                {
                    const V fb = Ops::vxor(r3b, Ops::loadu(sp + Ops::kW));
                    const auto sfb = Ops::split(fb);
                    const V ab = Ops::mul_split(sfb, l38);
                    const V bb = Ops::mul_split(sfb, lCF);
                    r3b = Ops::vxor(r2b, ab);
                    r2b = Ops::vxor(r1b, bb);
                    r1b = Ops::vxor(r0b, ab);
                    r0b = fb;
                }
            }
            Ops::storeu(p0 + off, r0a); Ops::storeu(p0 + off + Ops::kW, r0b);
            Ops::storeu(p1 + off, r1a); Ops::storeu(p1 + off + Ops::kW, r1b);
            Ops::storeu(p2 + off, r2a); Ops::storeu(p2 + off + Ops::kW, r2b);
            Ops::storeu(p3 + off, r3a); Ops::storeu(p3 + off + Ops::kW, r3b);
        }
    }

    for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
        V r0 = Ops::zero(), r1 = Ops::zero(), r2 = Ops::zero(), r3 = Ops::zero();
        for (uint32_t t = 0u; t < cnt; ++t) {
            const V f = Ops::vxor(r3, Ops::loadu(srcs[t] + off));
            const auto sf = Ops::split(f);
            const V a = Ops::mul_split(sf, l38);
            const V b = Ops::mul_split(sf, lCF);
            r3 = Ops::vxor(r2, a);
            r2 = Ops::vxor(r1, b);
            r1 = Ops::vxor(r0, a);
            r0 = f;
        }
        Ops::storeu(p0 + off, r0);
        Ops::storeu(p1 + off, r1);
        Ops::storeu(p2 + off, r2);
        Ops::storeu(p3 + off, r3);
    }

    if constexpr (Ops::kHasMaskedTail) {
        if (off < coded_bytes) {
            const auto mk = Ops::tail_mask(coded_bytes - off);
            V r0 = Ops::zero(), r1 = Ops::zero(), r2 = Ops::zero(), r3 = Ops::zero();
            for (uint32_t t = 0u; t < cnt; ++t) {
                const V f = Ops::vxor(r3, Ops::maskz_loadu(mk, srcs[t] + off));
                const auto sf = Ops::split(f);
                const V a = Ops::mul_split(sf, l38);
                const V b = Ops::mul_split(sf, lCF);
                r3 = Ops::vxor(r2, a);
                r2 = Ops::vxor(r1, b);
                r1 = Ops::vxor(r0, a);
                r0 = f;
            }
            Ops::mask_storeu(p0 + off, mk, r0);
            Ops::mask_storeu(p1 + off, mk, r1);
            Ops::mask_storeu(p2 + off, mk, r2);
            Ops::mask_storeu(p3 + off, mk, r3);
        }
        return;
    }

    for (; off < coded_bytes; ++off) {
        uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t f = static_cast<uint8_t>(r3 ^ srcs[t][off]);
            const uint8_t a = gf8_mul_rt(f, 0x38u);
            const uint8_t b = gf8_mul_rt(f, 0xCFu);
            r3 = static_cast<uint8_t>(r2 ^ a);
            r2 = static_cast<uint8_t>(r1 ^ b);
            r1 = static_cast<uint8_t>(r0 ^ a);
            r0 = f;
        }
        p0[off] = r0;
        p1[off] = r1;
        p2[off] = r2;
        p3[off] = r3;
    }
}

template <typename Ops>
static inline void impl_stream_uep_sr6_gf8(uint8_t* sr_cache, size_t slot_stride,
                                           const uint8_t* const* srcs, uint32_t cnt,
                                           size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    uint8_t* const p0 = sr_cache + 0u * slot_stride;
    uint8_t* const p1 = sr_cache + 1u * slot_stride;
    uint8_t* const p2 = sr_cache + 2u * slot_stride;
    uint8_t* const p3 = sr_cache + 3u * slot_stride;
    uint8_t* const p4 = sr_cache + 4u * slot_stride;
    uint8_t* const p5 = sr_cache + 5u * slot_stride;
    if (cnt == 0u) {
        vec_zero_range<Ops>(p0, coded_bytes);
        vec_zero_range<Ops>(p1, coded_bytes);
        vec_zero_range<Ops>(p2, coded_bytes);
        vec_zero_range<Ops>(p3, coded_bytes);
        vec_zero_range<Ops>(p4, coded_bytes);
        vec_zero_range<Ops>(p5, coded_bytes);
        return;
    }

    using V = typename Ops::Vec;
    const auto l25 = lut_of<Ops>(0x25u);
    size_t off = 0u;

    if constexpr (Ops::kLargeRegFile) {
        const auto l6C = lut_of<Ops>(0x6Cu);
        const auto l8E = lut_of<Ops>(0x8Eu);
        for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
            V r0 = Ops::zero(), r1 = Ops::zero(), r2 = Ops::zero();
            V r3 = Ops::zero(), r4 = Ops::zero(), r5 = Ops::zero();
            for (uint32_t t = 0u; t < cnt; ++t) {
                const V f = Ops::vxor(r5, Ops::loadu(srcs[t] + off));
                const auto sf = Ops::split(f);
                const V a = Ops::mul_split(sf, l25);
                const V b = Ops::mul_split(sf, l6C);
                const V c = Ops::mul_split(sf, l8E);
                r5 = Ops::vxor(r4, a);
                r4 = Ops::vxor(r3, b);
                r3 = Ops::vxor(r2, c);
                r2 = Ops::vxor(r1, b);
                r1 = Ops::vxor(r0, a);
                r0 = f;
            }
            Ops::storeu(p0 + off, r0);
            Ops::storeu(p1 + off, r1);
            Ops::storeu(p2 + off, r2);
            Ops::storeu(p3 + off, r3);
            Ops::storeu(p4 + off, r4);
            Ops::storeu(p5 + off, r5);
        }
        if constexpr (Ops::kHasMaskedTail) {
            if (off < coded_bytes) {
                const auto mk = Ops::tail_mask(coded_bytes - off);
                V r0 = Ops::zero(), r1 = Ops::zero(), r2 = Ops::zero();
                V r3 = Ops::zero(), r4 = Ops::zero(), r5 = Ops::zero();
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const V f = Ops::vxor(r5, Ops::maskz_loadu(mk, srcs[t] + off));
                    const auto sf = Ops::split(f);
                    const V a = Ops::mul_split(sf, l25);
                    const V b = Ops::mul_split(sf, l6C);
                    const V c = Ops::mul_split(sf, l8E);
                    r5 = Ops::vxor(r4, a);
                    r4 = Ops::vxor(r3, b);
                    r3 = Ops::vxor(r2, c);
                    r2 = Ops::vxor(r1, b);
                    r1 = Ops::vxor(r0, a);
                    r0 = f;
                }
                Ops::mask_storeu(p0 + off, mk, r0);
                Ops::mask_storeu(p1 + off, mk, r1);
                Ops::mask_storeu(p2 + off, mk, r2);
                Ops::mask_storeu(p3 + off, mk, r3);
                Ops::mask_storeu(p4 + off, mk, r4);
                Ops::mask_storeu(p5 + off, mk, r5);
            }
            return;
        }
    } else {
        // 16-reg ISAs (AVX2, SSSE3): hoist l25 (2 regs + m0f = 3 invariant regs), stream l6C & l8E
        // from L1D-hot kNibble with unroll disabled on t (<= 13/16 regs live -> 0 spills on GCC & Clang-18/20!).
        for (; off + Ops::kW <= coded_bytes; off += Ops::kW) {
            V r0 = Ops::zero(), r1 = Ops::zero(), r2 = Ops::zero();
            V r3 = Ops::zero(), r4 = Ops::zero(), r5 = Ops::zero();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t t = 0u; t < cnt; ++t) {
                const V f = Ops::vxor(r5, Ops::loadu(srcs[t] + off));
                const auto sf = Ops::split(f);
                {
                    const V a = Ops::mul_split(sf, l25);
                    r5 = Ops::vxor(r4, a);
                    r4 = r3;
                    r3 = r2;
                    r2 = r1;
                    r1 = Ops::vxor(r0, a);
                    r0 = f;
                }
                nibble_vec_fence2(r5, r1);
                {
                    const V b = Ops::mul_split(sf, lut_streamed_of<Ops>(0x6Cu));
                    r4 = Ops::vxor(r4, b);
                    r2 = Ops::vxor(r2, b);
                }
                nibble_vec_fence2(r4, r2);
                r3 = Ops::madd_split(r3, sf, lut_streamed_of<Ops>(0x8Eu));
                nibble_vec_fence(r3);
            }
            Ops::storeu(p0 + off, r0);
            Ops::storeu(p1 + off, r1);
            Ops::storeu(p2 + off, r2);
            Ops::storeu(p3 + off, r3);
            Ops::storeu(p4 + off, r4);
            Ops::storeu(p5 + off, r5);
        }
    }

    for (; off < coded_bytes; ++off) {
        uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, r4 = 0u, r5 = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t f = static_cast<uint8_t>(r5 ^ srcs[t][off]);
            const uint8_t a = gf8_mul_rt(f, 0x25u);
            const uint8_t b = gf8_mul_rt(f, 0x6Cu);
            const uint8_t c = gf8_mul_rt(f, 0x8Eu);
            r5 = static_cast<uint8_t>(r4 ^ a);
            r4 = static_cast<uint8_t>(r3 ^ b);
            r3 = static_cast<uint8_t>(r2 ^ c);
            r2 = static_cast<uint8_t>(r1 ^ b);
            r1 = static_cast<uint8_t>(r0 ^ a);
            r0 = f;
        }
        p0[off] = r0;
        p1[off] = r1;
        p2[off] = r2;
        p3[off] = r3;
        p4[off] = r4;
        p5[off] = r5;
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
            std::memset(dst, 0, q_simd);
            std::memset(dst + ps, 0, q_simd);
            std::memset(dst + ps2, 0, q_simd);
            std::memset(dst + ps3, 0, q_simd);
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
                    gf32_mac_acc4_narrow_streamed<Ops>(y0, y1, y2, y3, sp, ps, ps2, ps3, tw);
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
