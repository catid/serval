// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA novel-basis polynomial arithmetic, binary subproduct
// trees, O(k log^2 k) multipoint evaluation & derivative, and Regime C
// frequency-cached payload subproduct merge over GF(2^8), GF(2^16), GF(2^32).

// Strict baseline-ISA guard (x86-scoped, excluding ARM64EC which defines _M_X64; the ARM64
// baseline is enforced via -march=armv8-a / /arch:armv8.0). Kept in sync with the codec TUs.
#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__SSE4A__) || defined(__3dNOW__) || defined(__3dNOW_A__) || defined(__POPCNT__) || \
    defined(__ABM__) || defined(__CRC32__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || \
    defined(__AES__) || defined(__VAES__) || defined(__SHA__) || defined(__SHA512__) || \
    defined(__SM3__) || defined(__SM4__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__) || defined(__TBM__) || defined(__LWP__) || defined(__MOVBE__) || \
    defined(__ADX__) || defined(__RDRND__) || defined(__RDSEED__) || defined(__RDPRU__) || \
    defined(__INVPCID__) || defined(__RTM__) || defined(__HLE__) || defined(__CLFLUSHOPT__) || \
    defined(__CLWB__) || defined(__CLZERO__) || defined(__CLDEMOTE__) || defined(__FSGSBASE__) || \
    defined(__XSAVE__) || defined(__XSAVEOPT__) || defined(__XSAVEC__) || defined(__XSAVES__) || \
    defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || \
    defined(__PRFCHW__) || defined(__PREFETCHWT1__) || defined(__PCONFIG__) || defined(__SGX__) || \
    defined(__RDPID__) || defined(__WBNOINVD__) || defined(__WAITPKG__) || \
    defined(__SERIALIZE__) || defined(__TSXLDTRK__) || defined(__UINTR__) || \
    defined(__HRESET__) || defined(__CMPCCXADD__) || defined(__PREFETCHI__) || \
    defined(__PTWRITE__) || defined(__ENQCMD__) || defined(__USERMSR__) || defined(__MOVRS__) || \
    defined(__KL__) || defined(__WIDEKL__) || defined(__AMX_TILE__) || defined(__AMX_AVX512__) || \
    defined(__AMX_FP8__) || defined(__AMX_MOVRS__) || defined(__AMX_TF32__) || \
    defined(__AMX_TRANSPOSE__) || defined(__EGPR__) || defined(__PUSH2POP2__) || \
    defined(__PPX__) || defined(__NDD__) || defined(__CCMP__) || defined(__NF__) || \
    defined(__ZU__) || defined(__CF__) || defined(__APX_F__) || defined(__FMA__) || defined(__FMA4__) || defined(__XOP__) || \
    defined(__F16C__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVXVNNI__) || \
    defined(__AVXIFMA__) || defined(__AVXVNNIINT8__) || defined(__AVXVNNIINT16__) || \
    defined(__AVXNECONVERT__) || defined(__RAOINT__) || defined(__GFNI__) || \
    defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX512BW__) || \
    defined(__AVX512DQ__) || defined(__AVX512CD__) || defined(__AVX512ER__) || \
    defined(__AVX512PF__) || defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || \
    defined(__AVX512IFMA__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || \
    defined(__AVX512VNNI__) || defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || \
    defined(__AVX512BF16__) || defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) || \
    defined(__AVX10_1__) || defined(__AVX10_1_512__) || defined(__AVX10_2__) || \
    defined(__AVX10_2_512__) || (defined(__AVX10_VER__) && __AVX10_VER__ > 0) || \
    defined(__SHSTK__) || defined(__EVEX256__) || defined(__EVEX512__) || \
    (!defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) && \
     defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16))
# error "src/internal/poly/poly_trees.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/internal/poly/poly_trees.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
#endif

#include "poly/poly_trees.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>

namespace cheetah::poly {

namespace {

constexpr size_t kSatMaxWsBytes =
    std::numeric_limits<size_t>::max() & ~(kWorkspaceAlignment - 1u);

[[nodiscard]] constexpr size_t next_pow2_size(size_t v) noexcept {
    if (v <= 1u) {
        return 1u;
    }
    constexpr size_t kMaxPow2 = size_t{1u} << (sizeof(size_t) * 8u - 1u);
    if (v > kMaxPow2) {
        return 0u;
    }
    return std::bit_ceil(v);
}

[[nodiscard]] constexpr size_t sat_add(size_t a, size_t b) noexcept {
    return (a > kSatMaxWsBytes - b) ? kSatMaxWsBytes : (a + b);
}

[[nodiscard]] constexpr size_t sat_mul(size_t a, size_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return (a > kSatMaxWsBytes / b) ? kSatMaxWsBytes : (a * b);
}

[[nodiscard]] constexpr size_t sat_align_up_ws(size_t v) noexcept {
    if (v >= kSatMaxWsBytes) {
        return kSatMaxWsBytes;
    }
    const size_t r = align_up(v, kWorkspaceAlignment);
    return (r == 0u) ? kSatMaxWsBytes : r;
}

// ============================================================================
// Unified Field Traits across GF(2^8), GF(2^16), GF(2^32)
// ============================================================================

template <typename T>
struct FieldTraits;

template <>
struct FieldTraits<uint8_t> {
    static constexpr uint32_t kMaxDim = 8u;
    static constexpr uint32_t kMaxFftSize = 256u;
    static constexpr uint64_t kMaxCoord = 256u;

    static inline uint8_t mul(uint8_t a, uint8_t b) noexcept { return gf8_mul(a, b); }
    static inline uint8_t sqr(uint8_t a) noexcept { return gf8_square(a); }
    static inline uint8_t inv(uint8_t a) noexcept { return gf8_inv(a); }
    static inline uint8_t eval_s(uint32_t j, uint8_t x) noexcept { return eval_s_gf8(j, x); }
    static inline uint8_t omega(uint32_t idx) noexcept { return omega8(static_cast<uint8_t>(idx)); }
};

template <>
struct FieldTraits<uint16_t> {
    static constexpr uint32_t kMaxDim = 16u;
    static constexpr uint32_t kMaxFftSize = 65536u;
    static constexpr uint64_t kMaxCoord = 65536u;

    static inline uint16_t mul(uint16_t a, uint16_t b) noexcept { return gf16_mul_log(a, b); }
    static inline uint16_t sqr(uint16_t a) noexcept { return gf16_square(a); }
    static inline uint16_t inv(uint16_t a) noexcept { return gf16_inv_log(a); }
    static inline uint16_t eval_s(uint32_t j, uint16_t x) noexcept { return eval_s_gf16(j, x); }
    static inline uint16_t omega(uint32_t idx) noexcept { return omega16(static_cast<uint16_t>(idx)); }
};

template <>
struct FieldTraits<uint32_t> {
    static constexpr uint32_t kMaxDim = 24u;
    static constexpr uint32_t kMaxFftSize = uint32_t{1u} << 24u;
    static constexpr uint64_t kMaxCoord = kMaxCoordCount;  // Full 2^32 GF(2^32) horizon!

    static inline uint32_t mul(uint32_t a, uint32_t b) noexcept { return gf32_mul_log(a, b); }
    static inline uint32_t sqr(uint32_t a) noexcept { return gf32_square(a); }
    static inline uint32_t inv(uint32_t a) noexcept { return gf32_inv_log(a); }
    static inline uint32_t eval_s(uint32_t j, uint32_t x) noexcept { return eval_s_gf32(j, x); }
    static inline uint32_t omega(uint32_t idx) noexcept { return omega32(idx); }
};

template <typename T>
inline T field_mul_with_tbl(T a, T b, const Gf16LogExpTables& tbl) noexcept {
    if constexpr (std::is_same_v<T, uint8_t>) {
        (void)tbl;
        return gf8_mul(a, b);
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        if (a == 0u || b == 0u) {
            return 0u;
        }
        return tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a]) +
                             static_cast<uint32_t>(tbl.log_table[b])];
    } else {
        return gf32_mul_log_with_tables(a, b, tbl);
    }
}

// ============================================================================
// 1. Scalar LCH-FFT / IFFT (Subfield-Collapsed & Hoisted-Twiddle),
//    Formal Derivative, Single-Point Eval & Basis Switch
// ============================================================================

inline uint32_t scale_gf32_by_gf8_log(uint32_t v, uint32_t l8) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(v & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>(v >> 24u);
    const uint8_t r0 = (b0 == 0u) ? uint8_t{0u} : kGf8Tables.exp_table[l8 + kGf8Tables.log_table[b0]];
    const uint8_t r1 = (b1 == 0u) ? uint8_t{0u} : kGf8Tables.exp_table[l8 + kGf8Tables.log_table[b1]];
    const uint8_t r2 = (b2 == 0u) ? uint8_t{0u} : kGf8Tables.exp_table[l8 + kGf8Tables.log_table[b2]];
    const uint8_t r3 = (b3 == 0u) ? uint8_t{0u} : kGf8Tables.exp_table[l8 + kGf8Tables.log_table[b3]];
    return gf32_pack4(r0, r1, r2, r3);
}

inline uint16_t scale_gf16_by_gf8_log(uint16_t v, uint32_t l8) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(v & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(v >> 8u);
    const uint8_t r0 = (b0 == 0u) ? uint8_t{0u} : kGf8Tables.exp_table[l8 + kGf8Tables.log_table[b0]];
    const uint8_t r1 = (b1 == 0u) ? uint8_t{0u} : kGf8Tables.exp_table[l8 + kGf8Tables.log_table[b1]];
    return gf16_pack(r0, r1);
}

void lch_fft_scalar_gf8_impl(uint8_t* buf, uint32_t size, uint8_t shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > 256u) {
        return;
    }
    const uint32_t q = floor_log2(size);
    for (uint32_t rem = q; rem > 0u; --rem) {
        const uint32_t st = rem - 1u;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint8_t tw = eval_s_gf8(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint8_t>(tw ^ static_cast<uint8_t>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            uint8_t* px = buf + static_cast<size_t>(g) * step;
            uint8_t* py = px + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    py[i] = static_cast<uint8_t>(py[i] ^ px[i]);
                }
            } else if (tw == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint8_t ox = px[i];
                    px[i] = static_cast<uint8_t>(ox ^ py[i]);
                    py[i] = ox;
                }
            } else {
                const uint32_t l8 = kGf8Tables.log_table[tw];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint8_t yv = py[i];
                    const uint8_t prod = (yv == 0u) ? uint8_t{0u} : kGf8Tables.exp_table[l8 + kGf8Tables.log_table[yv]];
                    const uint8_t nx = static_cast<uint8_t>(px[i] ^ prod);
                    px[i] = nx;
                    py[i] = static_cast<uint8_t>(nx ^ yv);
                }
            }
        }
    }
}

void lch_ifft_scalar_gf8_impl(uint8_t* buf, uint32_t size, uint8_t shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > 256u) {
        return;
    }
    const uint32_t q = floor_log2(size);
    for (uint32_t st = 0u; st < q; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint8_t tw = eval_s_gf8(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint8_t>(tw ^ static_cast<uint8_t>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            uint8_t* px = buf + static_cast<size_t>(g) * step;
            uint8_t* py = px + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    py[i] = static_cast<uint8_t>(py[i] ^ px[i]);
                }
            } else if (tw == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint8_t ox = px[i];
                    const uint8_t oy = py[i];
                    px[i] = oy;
                    py[i] = static_cast<uint8_t>(ox ^ oy);
                }
            } else {
                const uint32_t l8 = kGf8Tables.log_table[tw];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint8_t ny = static_cast<uint8_t>(px[i] ^ py[i]);
                    py[i] = ny;
                    const uint8_t prod = (ny == 0u) ? uint8_t{0u} : kGf8Tables.exp_table[l8 + kGf8Tables.log_table[ny]];
                    px[i] = static_cast<uint8_t>(px[i] ^ prod);
                }
            }
        }
    }
}

void lch_fft_scalar_gf16_impl(uint16_t* buf, uint32_t size, uint16_t shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > 65536u) {
        return;
    }
    const uint32_t q = floor_log2(size);
    const auto& tbl = gf16_log_exp_tables();
    for (uint32_t rem = q; rem > 0u; --rem) {
        const uint32_t st = rem - 1u;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint16_t tw = eval_s_gf16(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(tw ^ static_cast<uint16_t>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            uint16_t* px = buf + static_cast<size_t>(g) * step;
            uint16_t* py = px + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    py[i] = static_cast<uint16_t>(py[i] ^ px[i]);
                }
            } else if (tw == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint16_t ox = px[i];
                    px[i] = static_cast<uint16_t>(ox ^ py[i]);
                    py[i] = ox;
                }
            } else if ((tw >> 8u) == 0u) {
                const uint32_t l8 = kGf8Tables.log_table[static_cast<uint8_t>(tw)];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint16_t yv = py[i];
                    const uint16_t nx = static_cast<uint16_t>(px[i] ^ scale_gf16_by_gf8_log(yv, l8));
                    px[i] = nx;
                    py[i] = static_cast<uint16_t>(nx ^ yv);
                }
            } else {
                const uint32_t l16 = tbl.log_table[tw];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint16_t yv = py[i];
                    const uint16_t prod = (yv == 0u) ? uint16_t{0u} : tbl.exp_table[l16 + tbl.log_table[yv]];
                    const uint16_t nx = static_cast<uint16_t>(px[i] ^ prod);
                    px[i] = nx;
                    py[i] = static_cast<uint16_t>(nx ^ yv);
                }
            }
        }
    }
}

void lch_ifft_scalar_gf16_impl(uint16_t* buf, uint32_t size, uint16_t shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > 65536u) {
        return;
    }
    const uint32_t q = floor_log2(size);
    const auto& tbl = gf16_log_exp_tables();
    for (uint32_t st = 0u; st < q; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint16_t tw = eval_s_gf16(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(tw ^ static_cast<uint16_t>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            uint16_t* px = buf + static_cast<size_t>(g) * step;
            uint16_t* py = px + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    py[i] = static_cast<uint16_t>(py[i] ^ px[i]);
                }
            } else if (tw == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint16_t ox = px[i];
                    const uint16_t oy = py[i];
                    px[i] = oy;
                    py[i] = static_cast<uint16_t>(ox ^ oy);
                }
            } else if ((tw >> 8u) == 0u) {
                const uint32_t l8 = kGf8Tables.log_table[static_cast<uint8_t>(tw)];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint16_t ny = static_cast<uint16_t>(px[i] ^ py[i]);
                    py[i] = ny;
                    px[i] = static_cast<uint16_t>(px[i] ^ scale_gf16_by_gf8_log(ny, l8));
                }
            } else {
                const uint32_t l16 = tbl.log_table[tw];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint16_t ny = static_cast<uint16_t>(px[i] ^ py[i]);
                    py[i] = ny;
                    const uint16_t prod = (ny == 0u) ? uint16_t{0u} : tbl.exp_table[l16 + tbl.log_table[ny]];
                    px[i] = static_cast<uint16_t>(px[i] ^ prod);
                }
            }
        }
    }
}

void lch_fft_scalar_gf32_impl(uint32_t* buf, uint32_t size, uint32_t shift, bool in_gf16) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > FieldTraits<uint32_t>::kMaxFftSize) {
        return;
    }
    const uint32_t q = floor_log2(size);
    if (q == 0u || q > FieldTraits<uint32_t>::kMaxDim) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint32_t log_beta = tbl.log_table[kTower32Beta];

    for (uint32_t rem = q; rem > 0u; --rem) {
        const uint32_t st = rem - 1u;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint32_t tw = eval_s_gf32(st, shift);

        if (in_gf16) {
            const Tier st_tier = stage_tier_for_shift(st, shift, q);
            if (st_tier != Tier::Tier32) {
                // Every element in `buf` has hi16 == 0 and every twiddle fits in GF(2^16)!
                for (uint32_t g = 0u; g < num_g; ++g) {
                    if (g > 0u) {
                        tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
                    }
                    uint32_t* px = buf + static_cast<size_t>(g) * step;
                    uint32_t* py = px + half;
                    if (tw == 0u) {
                        for (uint32_t i = 0u; i < half; ++i) {
                            py[i] ^= px[i];
                        }
                    } else if (tw == 1u) {
                        for (uint32_t i = 0u; i < half; ++i) {
                            const uint32_t ox = px[i];
                            px[i] = ox ^ py[i];
                            py[i] = ox;
                        }
                    } else if ((tw >> 8u) == 0u) {
                        const uint32_t l8 = kGf8Tables.log_table[static_cast<uint8_t>(tw)];
                        for (uint32_t i = 0u; i < half; ++i) {
                            const uint32_t yv = py[i];
                            const uint32_t nx = px[i] ^ static_cast<uint32_t>(
                                scale_gf16_by_gf8_log(static_cast<uint16_t>(yv), l8));
                            px[i] = nx;
                            py[i] = nx ^ yv;
                        }
                    } else {
                        const uint32_t l16 = tbl.log_table[static_cast<uint16_t>(tw)];
                        for (uint32_t i = 0u; i < half; ++i) {
                            const uint32_t yv = py[i];
                            const uint32_t prod = (yv == 0u)
                                ? 0u
                                : static_cast<uint32_t>(tbl.exp_table[l16 + tbl.log_table[yv]]);
                            const uint32_t nx = px[i] ^ prod;
                            px[i] = nx;
                            py[i] = nx ^ yv;
                        }
                    }
                }
                continue;
            }

            // Widening transition stage: inputs still have hi16 == 0, twiddles are GF(2^32).
            // y0 * (tw0 + tw1*v) = (y0*tw0) + (y0*tw1)*v (at most 1 log + 2 exp lookups!).
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) {
                    tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
                }
                uint32_t* px = buf + static_cast<size_t>(g) * step;
                uint32_t* py = px + half;
                if (tw == 0u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        py[i] ^= px[i];
                    }
                } else if (tw == 1u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ox = px[i];
                        px[i] = ox ^ py[i];
                        py[i] = ox;
                    }
                } else if ((tw >> 8u) == 0u) {
                    const uint32_t l8 = kGf8Tables.log_table[static_cast<uint8_t>(tw)];
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t yv = py[i];
                        const uint32_t nx = px[i] ^ static_cast<uint32_t>(
                            scale_gf16_by_gf8_log(static_cast<uint16_t>(yv), l8));
                        px[i] = nx;
                        py[i] = nx ^ yv;
                    }
                } else if ((tw >> 16u) == 0u) {
                    const uint32_t l16 = tbl.log_table[static_cast<uint16_t>(tw)];
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t yv = py[i];
                        const uint32_t prod = (yv == 0u)
                            ? 0u
                            : static_cast<uint32_t>(tbl.exp_table[l16 + tbl.log_table[yv]]);
                        const uint32_t nx = px[i] ^ prod;
                        px[i] = nx;
                        py[i] = nx ^ yv;
                    }
                } else {
                    const uint16_t tw0 = gf32_lo16(tw);
                    const uint16_t tw1 = gf32_hi16(tw);
                    const uint32_t l_tw1 = tbl.log_table[tw1];
                    if (tw0 == 0u) {
                        for (uint32_t i = 0u; i < half; ++i) {
                            const uint32_t yv = py[i];
                            const uint32_t prod = (yv == 0u)
                                ? 0u
                                : (static_cast<uint32_t>(tbl.exp_table[l_tw1 + tbl.log_table[yv]]) << 16u);
                            const uint32_t nx = px[i] ^ prod;
                            px[i] = nx;
                            py[i] = nx ^ yv;
                        }
                    } else {
                        const uint32_t l_tw0 = tbl.log_table[tw0];
                        for (uint32_t i = 0u; i < half; ++i) {
                            const uint32_t yv = py[i];
                            uint32_t prod = 0u;
                            if (yv != 0u) {
                                const uint32_t ly = tbl.log_table[yv];
                                prod = gf32_pack(tbl.exp_table[l_tw0 + ly], tbl.exp_table[l_tw1 + ly]);
                            }
                            const uint32_t nx = px[i] ^ prod;
                            px[i] = nx;
                            py[i] = nx ^ yv;
                        }
                    }
                }
            }
            in_gf16 = false;
            continue;
        }

        // Full GF(2^32) data with per-group hoisted subfield/Karatsuba specialization.
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
            }
            uint32_t* px = buf + static_cast<size_t>(g) * step;
            uint32_t* py = px + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    py[i] ^= px[i];
                }
            } else if (tw == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint32_t ox = px[i];
                    px[i] = ox ^ py[i];
                    py[i] = ox;
                }
            } else if ((tw >> 8u) == 0u) {
                const uint32_t l8 = kGf8Tables.log_table[static_cast<uint8_t>(tw)];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint32_t yv = py[i];
                    const uint32_t nx = px[i] ^ scale_gf32_by_gf8_log(yv, l8);
                    px[i] = nx;
                    py[i] = nx ^ yv;
                }
            } else if ((tw >> 16u) == 0u) {
                const uint32_t l16 = tbl.log_table[static_cast<uint16_t>(tw)];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint32_t yv = py[i];
                    const uint16_t y0 = gf32_lo16(yv);
                    const uint16_t y1 = gf32_hi16(yv);
                    const uint16_t r0 = (y0 == 0u) ? uint16_t{0u} : tbl.exp_table[l16 + tbl.log_table[y0]];
                    const uint16_t r1 = (y1 == 0u) ? uint16_t{0u} : tbl.exp_table[l16 + tbl.log_table[y1]];
                    const uint32_t nx = px[i] ^ gf32_pack(r0, r1);
                    px[i] = nx;
                    py[i] = nx ^ yv;
                }
            } else {
                const uint16_t tw0 = gf32_lo16(tw);
                const uint16_t tw1 = gf32_hi16(tw);
                const uint16_t tws = static_cast<uint16_t>(tw0 ^ tw1);
                uint32_t l_tw1_beta = static_cast<uint32_t>(tbl.log_table[tw1]) + log_beta;
                if (l_tw1_beta >= kMod65535) {
                    l_tw1_beta -= kMod65535;
                }
                if (tw0 == 0u) {
                    const uint32_t l_tws = tbl.log_table[tw1];
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t yv = py[i];
                        const uint16_t y0 = gf32_lo16(yv);
                        const uint16_t y1 = gf32_hi16(yv);
                        const uint16_t ys = static_cast<uint16_t>(y0 ^ y1);
                        const uint16_t q_val = (y1 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw1_beta + tbl.log_table[y1]];
                        const uint16_t r_val = (ys == 0u) ? uint16_t{0u} : tbl.exp_table[l_tws + tbl.log_table[ys]];
                        const uint32_t nx = px[i] ^ gf32_pack(q_val, r_val);
                        px[i] = nx;
                        py[i] = nx ^ yv;
                    }
                } else if (tws == 0u) {
                    const uint32_t l_tw0 = tbl.log_table[tw0];
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t yv = py[i];
                        const uint16_t y0 = gf32_lo16(yv);
                        const uint16_t y1 = gf32_hi16(yv);
                        const uint16_t p_val = (y0 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw0 + tbl.log_table[y0]];
                        const uint16_t q_val = (y1 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw1_beta + tbl.log_table[y1]];
                        const uint32_t nx = px[i] ^ gf32_pack(static_cast<uint16_t>(p_val ^ q_val), p_val);
                        px[i] = nx;
                        py[i] = nx ^ yv;
                    }
                } else {
                    const uint32_t l_tw0 = tbl.log_table[tw0];
                    const uint32_t l_tws = tbl.log_table[tws];
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t yv = py[i];
                        const uint16_t y0 = gf32_lo16(yv);
                        const uint16_t y1 = gf32_hi16(yv);
                        const uint16_t ys = static_cast<uint16_t>(y0 ^ y1);
                        const uint16_t p_val = (y0 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw0 + tbl.log_table[y0]];
                        const uint16_t q_val = (y1 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw1_beta + tbl.log_table[y1]];
                        const uint16_t r_val = (ys == 0u) ? uint16_t{0u} : tbl.exp_table[l_tws + tbl.log_table[ys]];
                        const uint32_t nx = px[i] ^ gf32_pack(static_cast<uint16_t>(p_val ^ q_val),
                                                              static_cast<uint16_t>(p_val ^ r_val));
                        px[i] = nx;
                        py[i] = nx ^ yv;
                    }
                }
            }
        }
    }
}

void lch_ifft_scalar_gf32_impl(uint32_t* buf, uint32_t size, uint32_t shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > FieldTraits<uint32_t>::kMaxFftSize) {
        return;
    }
    const uint32_t q = floor_log2(size);
    if (q == 0u || q > FieldTraits<uint32_t>::kMaxDim) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint32_t log_beta = tbl.log_table[kTower32Beta];

    for (uint32_t st = 0u; st < q; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint32_t tw = eval_s_gf32(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
            }
            uint32_t* px = buf + static_cast<size_t>(g) * step;
            uint32_t* py = px + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    py[i] ^= px[i];
                }
            } else if (tw == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint32_t ox = px[i];
                    const uint32_t oy = py[i];
                    px[i] = oy;
                    py[i] = ox ^ oy;
                }
            } else if ((tw >> 8u) == 0u) {
                const uint32_t l8 = kGf8Tables.log_table[static_cast<uint8_t>(tw)];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint32_t ny = px[i] ^ py[i];
                    py[i] = ny;
                    px[i] ^= scale_gf32_by_gf8_log(ny, l8);
                }
            } else if ((tw >> 16u) == 0u) {
                const uint32_t l16 = tbl.log_table[static_cast<uint16_t>(tw)];
                for (uint32_t i = 0u; i < half; ++i) {
                    const uint32_t ny = px[i] ^ py[i];
                    py[i] = ny;
                    const uint16_t y0 = gf32_lo16(ny);
                    const uint16_t y1 = gf32_hi16(ny);
                    const uint16_t r0 = (y0 == 0u) ? uint16_t{0u} : tbl.exp_table[l16 + tbl.log_table[y0]];
                    const uint16_t r1 = (y1 == 0u) ? uint16_t{0u} : tbl.exp_table[l16 + tbl.log_table[y1]];
                    px[i] ^= gf32_pack(r0, r1);
                }
            } else {
                const uint16_t tw0 = gf32_lo16(tw);
                const uint16_t tw1 = gf32_hi16(tw);
                const uint16_t tws = static_cast<uint16_t>(tw0 ^ tw1);
                uint32_t l_tw1_beta = static_cast<uint32_t>(tbl.log_table[tw1]) + log_beta;
                if (l_tw1_beta >= kMod65535) {
                    l_tw1_beta -= kMod65535;
                }
                if (tw0 == 0u) {
                    const uint32_t l_tws = tbl.log_table[tw1];
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ny = px[i] ^ py[i];
                        py[i] = ny;
                        const uint16_t y0 = gf32_lo16(ny);
                        const uint16_t y1 = gf32_hi16(ny);
                        const uint16_t ys = static_cast<uint16_t>(y0 ^ y1);
                        const uint16_t q_val = (y1 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw1_beta + tbl.log_table[y1]];
                        const uint16_t r_val = (ys == 0u) ? uint16_t{0u} : tbl.exp_table[l_tws + tbl.log_table[ys]];
                        px[i] ^= gf32_pack(q_val, r_val);
                    }
                } else if (tws == 0u) {
                    const uint32_t l_tw0 = tbl.log_table[tw0];
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ny = px[i] ^ py[i];
                        py[i] = ny;
                        const uint16_t y0 = gf32_lo16(ny);
                        const uint16_t y1 = gf32_hi16(ny);
                        const uint16_t p_val = (y0 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw0 + tbl.log_table[y0]];
                        const uint16_t q_val = (y1 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw1_beta + tbl.log_table[y1]];
                        px[i] ^= gf32_pack(static_cast<uint16_t>(p_val ^ q_val), p_val);
                    }
                } else {
                    const uint32_t l_tw0 = tbl.log_table[tw0];
                    const uint32_t l_tws = tbl.log_table[tws];
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ny = px[i] ^ py[i];
                        py[i] = ny;
                        const uint16_t y0 = gf32_lo16(ny);
                        const uint16_t y1 = gf32_hi16(ny);
                        const uint16_t ys = static_cast<uint16_t>(y0 ^ y1);
                        const uint16_t p_val = (y0 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw0 + tbl.log_table[y0]];
                        const uint16_t q_val = (y1 == 0u) ? uint16_t{0u} : tbl.exp_table[l_tw1_beta + tbl.log_table[y1]];
                        const uint16_t r_val = (ys == 0u) ? uint16_t{0u} : tbl.exp_table[l_tws + tbl.log_table[ys]];
                        px[i] ^= gf32_pack(static_cast<uint16_t>(p_val ^ q_val),
                                           static_cast<uint16_t>(p_val ^ r_val));
                    }
                }
            }
        }
    }
}

template <typename T>
void lch_fft_scalar_t(T* buf, uint32_t size, T shift) noexcept {
    if constexpr (std::is_same_v<T, uint8_t>) {
        lch_fft_scalar_gf8_impl(buf, size, shift);
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        lch_fft_scalar_gf16_impl(buf, size, shift);
    } else {
        lch_fft_scalar_gf32_impl(buf, size, shift, false);
    }
}

template <typename T>
void lch_ifft_scalar_t(T* buf, uint32_t size, T shift) noexcept {
    if constexpr (std::is_same_v<T, uint8_t>) {
        lch_ifft_scalar_gf8_impl(buf, size, shift);
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        lch_ifft_scalar_gf16_impl(buf, size, shift);
    } else {
        lch_ifft_scalar_gf32_impl(buf, size, shift);
    }
}

template <typename T>
void deriv_novel_scalar_t(T* poly, size_t len) noexcept {
    if (!poly || len == 0u) {
        return;
    }
    if (len == 1u) {
        poly[0] = 0u;
        return;
    }
    const size_t max_bit = std::bit_floor(len - 1u);
    for (size_t h = 0u; h < len; ++h) {
        T acc = 0u;
        for (size_t bit = 1u; bit != 0u && bit <= max_bit; bit <<= 1u) {
            if ((h & bit) == 0u) {
                const size_t idx = h | bit;
                if (idx < len) {
                    acc = static_cast<T>(acc ^ poly[idx]);
                }
            }
        }
        poly[h] = acc;
    }
}

template <typename T>
T eval_novel_single_t(const T* poly, size_t len, T x) noexcept {
    if (!poly || len == 0u) {
        return 0u;
    }
    if (len == 1u) {
        return poly[0];
    }
    constexpr uint32_t kSizeBits = static_cast<uint32_t>(sizeof(size_t) * 8u);
    T sx[kSizeBits]{};
    T cur = x;
    uint32_t max_bits = 0u;
    for (size_t tmp = len; tmp > 0u; tmp >>= 1u) {
        ++max_bits;
    }
    for (uint32_t j = 0u; j < max_bits && j < kSizeBits; ++j) {
        sx[j] = cur;
        cur = static_cast<T>(FieldTraits<T>::sqr(cur) ^ cur);
    }

    T stack[kSizeBits]{};
    for (size_t k = 0u; k < len; ++k) {
        T v = poly[k];
        uint32_t b = 0u;
        size_t m = k;
        while ((m & 1u) != 0u) {
            v = static_cast<T>(stack[b] ^ FieldTraits<T>::mul(sx[b], v));
            m >>= 1u;
            ++b;
        }
        stack[b] = v;
    }

    // Fold remaining active dyadic chunks corresponding to the set bits of `len`,
    // from lowest set bit to highest set bit.
    size_t rem = len;
    uint32_t first_b = static_cast<uint32_t>(std::countr_zero(rem));
    T acc = stack[first_b];
    rem &= (rem - 1u);
    while (rem != 0u) {
        const uint32_t b = static_cast<uint32_t>(std::countr_zero(rem));
        acc = static_cast<T>(stack[b] ^ FieldTraits<T>::mul(sx[b], acc));
        rem &= (rem - 1u);
    }
    return acc;
}

// Pure-XOR in-place novel <-> monomial conversion via Lucas's theorem:
//   s_j(x) = x^{2^j} ^ XOR_{r < j : (r & j) == r} x^{2^r}.
template <typename T>
void novel_to_monomial_t(T* c, size_t n) noexcept {
    if (!c || n <= 2u || !is_pow2_size(n)) {
        return;
    }
    const uint32_t q = static_cast<uint32_t>(std::countr_zero(n));
    if (q > 32u) {
        return;
    }
    for (uint32_t j = 1u; j < q; ++j) {
        const size_t H = size_t{1u} << j;
        const size_t step = H << 1u;
        size_t shifts[32];
        uint32_t cnt = 0u;
        for (uint32_t r = 0u; r < j; ++r) {
            if ((r & j) == r) {
                shifts[cnt++] = size_t{1u} << r;
            }
        }
        if (cnt == 1u) {
            // j is a power of 2 -> shifts[0] == 1; branchless and vectorizable on [0, H-1).
            for (size_t base = 0u; base < n; base += step) {
                T* blk = c + base;
                for (size_t i = 0u; i + 1u < H; ++i) {
                    blk[i + 1u] = static_cast<T>(blk[i + 1u] ^ blk[H + i]);
                }
                blk[H] = static_cast<T>(blk[H] ^ blk[H + H - 1u]);
            }
        } else if (cnt == 3u) {
            const size_t s1 = shifts[1];
            const size_t s2 = shifts[2];
            for (size_t base = 0u; base < n; base += step) {
                T* blk = c + base;
                for (size_t i = 0u; i < H; ++i) {
                    const T val = blk[H + i];
                    if (val == 0u) {
                        continue;
                    }
                    blk[i + 1u] = static_cast<T>(blk[i + 1u] ^ val);
                    blk[i + s1] = static_cast<T>(blk[i + s1] ^ val);
                    blk[i + s2] = static_cast<T>(blk[i + s2] ^ val);
                }
            }
        } else if (cnt == 7u) {
            const size_t s1 = shifts[1];
            const size_t s2 = shifts[2];
            const size_t s3 = shifts[3];
            const size_t s4 = shifts[4];
            const size_t s5 = shifts[5];
            const size_t s6 = shifts[6];
            for (size_t base = 0u; base < n; base += step) {
                T* blk = c + base;
                for (size_t i = 0u; i < H; ++i) {
                    const T val = blk[H + i];
                    if (val == 0u) {
                        continue;
                    }
                    blk[i + 1u] = static_cast<T>(blk[i + 1u] ^ val);
                    blk[i + s1] = static_cast<T>(blk[i + s1] ^ val);
                    blk[i + s2] = static_cast<T>(blk[i + s2] ^ val);
                    blk[i + s3] = static_cast<T>(blk[i + s3] ^ val);
                    blk[i + s4] = static_cast<T>(blk[i + s4] ^ val);
                    blk[i + s5] = static_cast<T>(blk[i + s5] ^ val);
                    blk[i + s6] = static_cast<T>(blk[i + s6] ^ val);
                }
            }
        } else {
            for (size_t base = 0u; base < n; base += step) {
                T* blk = c + base;
                for (size_t i = 0u; i < H; ++i) {
                    const T val = blk[H + i];
                    if (val == 0u) {
                        continue;
                    }
                    for (uint32_t m = 0u; m < cnt; ++m) {
                        blk[i + shifts[m]] = static_cast<T>(blk[i + shifts[m]] ^ val);
                    }
                }
            }
        }
    }
}

template <typename T>
void monomial_to_novel_t(T* c, size_t n) noexcept {
    if (!c || n <= 2u || !is_pow2_size(n)) {
        return;
    }
    const uint32_t q = static_cast<uint32_t>(std::countr_zero(n));
    if (q > 32u) {
        return;
    }
    for (uint32_t j = q; j-- > 1u;) {
        const size_t H = size_t{1u} << j;
        const size_t step = H << 1u;
        size_t shifts[32];
        uint32_t cnt = 0u;
        for (uint32_t r = 0u; r < j; ++r) {
            if ((r & j) == r) {
                shifts[cnt++] = size_t{1u} << r;
            }
        }
        if (cnt == 1u) {
            // Exact reverse of forward pass: update blk[H] first, then [1, H-1] -> [2, H].
            for (size_t base = 0u; base < n; base += step) {
                T* blk = c + base;
                blk[H] = static_cast<T>(blk[H] ^ blk[H + H - 1u]);
                for (size_t i = H - 1u; i-- > 0u;) {
                    blk[i + 1u] = static_cast<T>(blk[i + 1u] ^ blk[H + i]);
                }
            }
        } else if (cnt == 3u) {
            const size_t s1 = shifts[1];
            const size_t s2 = shifts[2];
            for (size_t base = 0u; base < n; base += step) {
                T* blk = c + base;
                for (size_t i = H; i-- > 0u;) {
                    const T coeff = blk[H + i];
                    if (coeff == 0u) {
                        continue;
                    }
                    blk[i + 1u] = static_cast<T>(blk[i + 1u] ^ coeff);
                    blk[i + s1] = static_cast<T>(blk[i + s1] ^ coeff);
                    blk[i + s2] = static_cast<T>(blk[i + s2] ^ coeff);
                }
            }
        } else if (cnt == 7u) {
            const size_t s1 = shifts[1];
            const size_t s2 = shifts[2];
            const size_t s3 = shifts[3];
            const size_t s4 = shifts[4];
            const size_t s5 = shifts[5];
            const size_t s6 = shifts[6];
            for (size_t base = 0u; base < n; base += step) {
                T* blk = c + base;
                for (size_t i = H; i-- > 0u;) {
                    const T coeff = blk[H + i];
                    if (coeff == 0u) {
                        continue;
                    }
                    blk[i + 1u] = static_cast<T>(blk[i + 1u] ^ coeff);
                    blk[i + s1] = static_cast<T>(blk[i + s1] ^ coeff);
                    blk[i + s2] = static_cast<T>(blk[i + s2] ^ coeff);
                    blk[i + s3] = static_cast<T>(blk[i + s3] ^ coeff);
                    blk[i + s4] = static_cast<T>(blk[i + s4] ^ coeff);
                    blk[i + s5] = static_cast<T>(blk[i + s5] ^ coeff);
                    blk[i + s6] = static_cast<T>(blk[i + s6] ^ coeff);
                }
            }
        } else {
            for (size_t base = 0u; base < n; base += step) {
                T* blk = c + base;
                for (size_t i = H; i-- > 0u;) {
                    const T coeff = blk[H + i];
                    if (coeff == 0u) {
                        continue;
                    }
                    for (uint32_t m = 0u; m < cnt; ++m) {
                        blk[i + shifts[m]] = static_cast<T>(blk[i + shifts[m]] ^ coeff);
                    }
                }
            }
        }
    }
}

template <typename T>
void fold_poly_to_coset_t(const T* poly,
                          size_t len,
                          uint32_t coset_log_n,
                          T shift,
                          T* out_coset) noexcept {
    if (!out_coset || coset_log_n > FieldTraits<T>::kMaxDim || (len > 0u && !poly)) {
        return;
    }
    const size_t N = size_t{1u} << coset_log_n;
    const size_t copy0 = (len < N) ? len : N;
    if (copy0 > 0u) {
        if (out_coset != poly) {
            std::memmove(out_coset, poly, copy0 * sizeof(T));
        }
    }
    if (copy0 < N) {
        std::memset(out_coset + copy0, 0, (N - copy0) * sizeof(T));
    }
    if (len <= N) {
        return;
    }

    // Fast common case: len == N + 1 (monic degree-N polynomial).
    if (len == N + 1u) {
        const T c_top = poly[N];
        if (c_top != 0u) {
            const T s_val = FieldTraits<T>::eval_s(coset_log_n, shift);
            out_coset[0] = static_cast<T>(out_coset[0] ^ FieldTraits<T>::mul(c_top, s_val));
        }
        return;
    }

    // General case: fold every chunk m >= 1 scaled by X_bar_{m * N}(shift)
    // = prod_{j : (m >> j) & 1} s_{coset_log_n + j}(shift).
    constexpr uint32_t kSizeBits = static_cast<uint32_t>(sizeof(size_t) * 8u);
    const size_t num_chunks = ((len - 1u) / N) + 1u;
    T s_hi[kSizeBits]{};
    uint32_t hi_bits = 0u;
    for (size_t tmp = num_chunks; tmp > 0u; tmp >>= 1u) {
        ++hi_bits;
    }
    for (uint32_t j = 0u; j < hi_bits && j < kSizeBits && (coset_log_n + j) < 32u; ++j) {
        s_hi[j] = FieldTraits<T>::eval_s(coset_log_n + j, shift);
    }

    for (size_t m = 1u; m < num_chunks; ++m) {
        T scale = 1u;
        size_t bits = m;
        while (bits != 0u) {
            const uint32_t j = static_cast<uint32_t>(std::countr_zero(bits));
            scale = FieldTraits<T>::mul(scale, s_hi[j]);
            bits &= (bits - 1u);
        }
        if (scale == 0u) {
            continue;
        }
        const size_t base = m * N;
        const size_t rem = len - base;
        const size_t chunk_len = (rem < N) ? rem : N;
        for (size_t r = 0u; r < chunk_len; ++r) {
            const T v = poly[base + r];
            if (v != 0u) {
                out_coset[r] = static_cast<T>(out_coset[r] ^ FieldTraits<T>::mul(v, scale));
            }
        }
    }
}

// ============================================================================
// 2. Monomial & Novel-Basis Multiplication + Exact O(n log n) Remainder
// ============================================================================

template <typename T>
bool poly_mul_monomial_t(const T* a,
                         size_t len_a,
                         const T* b,
                         size_t len_b,
                         T* out,
                         size_t out_len,
                         Workspace& ws,
                         size_t fft_limit = FieldTraits<T>::kMaxFftSize) noexcept {
    if (out_len == 0u) {
        return true;
    }
    if (!out || (len_a > 0u && !a) || (len_b > 0u && !b)) {
        return false;
    }
    if (len_a == 0u || len_b == 0u) {
        std::memset(out, 0, out_len * sizeof(T));
        return true;
    }

    const size_t eff_a = (len_a < out_len) ? len_a : out_len;
    const size_t eff_b = (len_b < out_len) ? len_b : out_len;
    if (eff_a > std::numeric_limits<size_t>::max() - (eff_b - 1u)) {
        return false;
    }
    const size_t full_len = eff_a + eff_b - 1u;
    const size_t fft_size = next_pow2_size(full_len);
    const bool valid_limit = (fft_limit >= 64u && is_pow2_size(fft_limit) &&
                              fft_limit <= FieldTraits<T>::kMaxFftSize);

    if (eff_a <= 32u || eff_b <= 32u || !valid_limit) {
        std::memset(out, 0, out_len * sizeof(T));
        for (size_t i = 0u; i < eff_a; ++i) {
            const T ai = a[i];
            if (ai == 0u) {
                continue;
            }
            const size_t j_max = (eff_b < out_len - i) ? eff_b : (out_len - i);
            for (size_t j = 0u; j < j_max; ++j) {
                if (b[j] != 0u) {
                    out[i + j] = static_cast<T>(out[i + j] ^ FieldTraits<T>::mul(ai, b[j]));
                }
            }
        }
        return true;
    }

    // Block-split convolution whenever the full transform exceeds `fft_limit` (F): with block
    // size B = F/2, visits P <= ceil(eff_a/B) * ceil(eff_b/B) contributing block pairs (pairs whose
    // output starts at or beyond out_len are skipped). Each left block's forward transform is
    // computed once and amortized across its row of pairs; each pair then costs one size-F
    // forward + one inverse LCH-FFT plus O(F log F) basis conversions -> O(P * F log F) total
    // (O(n log n) only when P = O(n / F)).
    // (e.g., valid GF32 n = 2^24 products needing size 2^25, or GF8 deg >= 256).
    if (fft_size == 0u || fft_size > fft_limit) {
        std::memset(out, 0, out_len * sizeof(T));
        const size_t B = fft_limit >> 1u;
        const size_t num_a = (eff_a - 1u) / B + 1u;
        const size_t num_b = (eff_b - 1u) / B + 1u;

        Workspace::Scope scope(ws);
        T* buf_a = ws.alloc<T>(fft_limit);
        T* buf_b = ws.alloc<T>(fft_limit);
        if (!buf_a || !buf_b) {
            return false;
        }
        const auto& tbl = gf16_log_exp_tables();
        for (size_t p = 0u; p < num_a; ++p) {
            const size_t a_off = p * B;
            if (a_off >= out_len) {
                break;
            }
            const size_t a_len = (eff_a - a_off < B) ? (eff_a - a_off) : B;
            bool a_transformed = false;

            for (size_t q = 0u; q < num_b; ++q) {
                const size_t b_off = q * B;
                if (b_off >= out_len - a_off) {
                    break;
                }
                const size_t dst_off = a_off + b_off;
                const size_t b_len = (eff_b - b_off < B) ? (eff_b - b_off) : B;
                const size_t prod_len = a_len + b_len - 1u;
                const size_t add_len = (out_len - dst_off < prod_len) ? (out_len - dst_off) : prod_len;

                if (a_len <= 32u || b_len <= 32u) {
                    for (size_t i = 0u; i < a_len && i < add_len; ++i) {
                        const T ai = a[a_off + i];
                        if (ai == 0u) {
                            continue;
                        }
                        const size_t j_max = (b_len < add_len - i) ? b_len : (add_len - i);
                        for (size_t j = 0u; j < j_max; ++j) {
                            const T bj = b[b_off + j];
                            if (bj != 0u) {
                                out[dst_off + i + j] = static_cast<T>(
                                    out[dst_off + i + j] ^ field_mul_with_tbl<T>(ai, bj, tbl));
                            }
                        }
                    }
                    continue;
                }

                if (!a_transformed) {
                    std::memcpy(buf_a, a + a_off, a_len * sizeof(T));
                    if (a_len < fft_limit) {
                        std::memset(buf_a + a_len, 0, (fft_limit - a_len) * sizeof(T));
                    }
                    monomial_to_novel_t(buf_a, next_pow2_size(a_len));
                    lch_fft_scalar_t(buf_a, static_cast<uint32_t>(fft_limit), T{0});
                    a_transformed = true;
                }

                std::memcpy(buf_b, b + b_off, b_len * sizeof(T));
                if (b_len < fft_limit) {
                    std::memset(buf_b + b_len, 0, (fft_limit - b_len) * sizeof(T));
                }
                monomial_to_novel_t(buf_b, next_pow2_size(b_len));
                lch_fft_scalar_t(buf_b, static_cast<uint32_t>(fft_limit), T{0});
                for (size_t i = 0u; i < fft_limit; ++i) {
                    buf_b[i] = field_mul_with_tbl<T>(buf_a[i], buf_b[i], tbl);
                }
                lch_ifft_scalar_t(buf_b, static_cast<uint32_t>(fft_limit), T{0});
                novel_to_monomial_t(buf_b, fft_limit);
                for (size_t i = 0u; i < add_len; ++i) {
                    out[dst_off + i] = static_cast<T>(out[dst_off + i] ^ buf_b[i]);
                }
            }
        }
        return true;
    }

    Workspace::Scope scope(ws);
    T* buf_a = ws.alloc<T>(fft_size);
    T* buf_b = ws.alloc<T>(fft_size);
    if (!buf_a || !buf_b) {
        return false;
    }
    std::memcpy(buf_a, a, eff_a * sizeof(T));
    if (eff_a < fft_size) {
        std::memset(buf_a + eff_a, 0, (fft_size - eff_a) * sizeof(T));
    }
    std::memcpy(buf_b, b, eff_b * sizeof(T));
    if (eff_b < fft_size) {
        std::memset(buf_b + eff_b, 0, (fft_size - eff_b) * sizeof(T));
    }

    monomial_to_novel_t(buf_a, next_pow2_size(eff_a));
    monomial_to_novel_t(buf_b, next_pow2_size(eff_b));
    lch_fft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
    lch_fft_scalar_t(buf_b, static_cast<uint32_t>(fft_size), T{0});
    const auto& tbl = gf16_log_exp_tables();
    for (size_t i = 0u; i < fft_size; ++i) {
        buf_a[i] = field_mul_with_tbl<T>(buf_a[i], buf_b[i], tbl);
    }
    lch_ifft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
    novel_to_monomial_t(buf_a, fft_size);

    const size_t copy_n = (out_len < fft_size) ? out_len : fft_size;
    std::memcpy(out, buf_a, copy_n * sizeof(T));
    if (copy_n < out_len) {
        std::memset(out + copy_n, 0, (out_len - copy_n) * sizeof(T));
    }
    return true;
}

// Block-split middle product in monomial basis (cost O(P * F log F) for the P block pairs whose
// product range overlaps the requested window, F = fft_limit):
//   out[k] = (h * b)[win_lo + k]  for k in [0, out_len)
// using size-`fft_limit` LCH-FFT convolutions (`B = fft_limit / 2`) whenever the full
// convolution size exceeds `fft_limit`.
template <typename T>
bool poly_middle_product_block_split_t(const T* h,
                                       size_t len_h,
                                       const T* b,
                                       size_t len_b,
                                       size_t win_lo,
                                       T* out,
                                       size_t out_len,
                                       Workspace& ws,
                                       size_t fft_limit,
                                       const Gf16LogExpTables& tbl) noexcept {
    if (out_len == 0u) {
        return true;
    }
    if (!h || !b || !out || len_h == 0u || len_b == 0u ||
        fft_limit < 64u || !is_pow2_size(fft_limit) || fft_limit > FieldTraits<T>::kMaxFftSize) {
        return false;
    }
    std::memset(out, 0, out_len * sizeof(T));
    const size_t win_hi = win_lo + out_len;
    const size_t B = fft_limit >> 1u;
    const size_t num_h = (len_h - 1u) / B + 1u;
    const size_t num_b = (len_b - 1u) / B + 1u;

    Workspace::Scope scope(ws);
    T* buf_h = ws.alloc<T>(fft_limit);
    T* buf_b = ws.alloc<T>(fft_limit);
    if (!buf_h || !buf_b) {
        return false;
    }

    for (size_t p = 0u; p < num_h; ++p) {
        const size_t h_off = p * B;
        if (h_off >= win_hi) {
            break;
        }
        const size_t h_len = (len_h - h_off < B) ? (len_h - h_off) : B;
        bool h_transformed = false;

        for (size_t q = 0u; q < num_b; ++q) {
            const size_t b_off = q * B;
            if (b_off >= win_hi - h_off) {
                break;
            }
            const size_t b_len = (len_b - b_off < B) ? (len_b - b_off) : B;
            const size_t prod_lo = h_off + b_off;
            const size_t prod_len = h_len + b_len - 1u;
            const size_t prod_hi = prod_lo + prod_len;
            const size_t ov_lo = (prod_lo > win_lo) ? prod_lo : win_lo;
            const size_t ov_hi = (prod_hi < win_hi) ? prod_hi : win_hi;
            if (ov_lo >= ov_hi) {
                continue;
            }

            if (h_len <= 32u || b_len <= 32u) {
                for (size_t j = 0u; j < b_len; ++j) {
                    const T bj = b[b_off + j];
                    if (bj == 0u) {
                        continue;
                    }
                    const size_t base = prod_lo + j;
                    if (base >= ov_hi) {
                        break;
                    }
                    const size_t i_lo = (ov_lo > base) ? (ov_lo - base) : 0u;
                    const size_t i_lim = ov_hi - base;
                    const size_t i_hi = (i_lim < h_len) ? i_lim : h_len;
                    for (size_t i = i_lo; i < i_hi; ++i) {
                        const T hi_val = h[h_off + i];
                        if (hi_val != 0u) {
                            out[(base + i) - win_lo] = static_cast<T>(
                                out[(base + i) - win_lo] ^ field_mul_with_tbl<T>(hi_val, bj, tbl));
                        }
                    }
                }
                continue;
            }

            if (!h_transformed) {
                std::memcpy(buf_h, h + h_off, h_len * sizeof(T));
                if (h_len < fft_limit) {
                    std::memset(buf_h + h_len, 0, (fft_limit - h_len) * sizeof(T));
                }
                monomial_to_novel_t(buf_h, next_pow2_size(h_len));
                lch_fft_scalar_t(buf_h, static_cast<uint32_t>(fft_limit), T{0});
                h_transformed = true;
            }

            std::memcpy(buf_b, b + b_off, b_len * sizeof(T));
            if (b_len < fft_limit) {
                std::memset(buf_b + b_len, 0, (fft_limit - b_len) * sizeof(T));
            }
            monomial_to_novel_t(buf_b, next_pow2_size(b_len));
            lch_fft_scalar_t(buf_b, static_cast<uint32_t>(fft_limit), T{0});
            for (size_t i = 0u; i < fft_limit; ++i) {
                buf_b[i] = field_mul_with_tbl<T>(buf_h[i], buf_b[i], tbl);
            }
            lch_ifft_scalar_t(buf_b, static_cast<uint32_t>(fft_limit), T{0});
            novel_to_monomial_t(buf_b, fft_limit);
            const size_t dst_start = ov_lo - win_lo;
            const size_t src_start = ov_lo - prod_lo;
            const size_t count = ov_hi - ov_lo;
            for (size_t i = 0u; i < count; ++i) {
                out[dst_start + i] = static_cast<T>(out[dst_start + i] ^ buf_b[src_start + i]);
            }
        }
    }
    return true;
}

template <typename T>
bool poly_mul_novel_t(const T* a,
                      size_t len_a,
                      const T* b,
                      size_t len_b,
                      T* out,
                      Workspace& ws) noexcept {
    if (len_a == 0u || len_b == 0u || !a || !b || !out) {
        return false;
    }
    if (len_a > std::numeric_limits<size_t>::max() - (len_b - 1u)) {
        return false;
    }
    const size_t out_len = len_a + len_b - 1u;
    const size_t fft_size = next_pow2_size(out_len);

    if (fft_size != 0u && fft_size <= FieldTraits<T>::kMaxFftSize) {
        Workspace::Scope scope(ws);
        T* buf_a = ws.alloc<T>(fft_size);
        T* buf_b = ws.alloc<T>(fft_size);
        if (!buf_a || !buf_b) {
            return false;
        }
        std::memcpy(buf_a, a, len_a * sizeof(T));
        if (len_a < fft_size) {
            std::memset(buf_a + len_a, 0, (fft_size - len_a) * sizeof(T));
        }
        std::memcpy(buf_b, b, len_b * sizeof(T));
        if (len_b < fft_size) {
            std::memset(buf_b + len_b, 0, (fft_size - len_b) * sizeof(T));
        }
        lch_fft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
        lch_fft_scalar_t(buf_b, static_cast<uint32_t>(fft_size), T{0});
        for (size_t i = 0u; i < fft_size; ++i) {
            buf_a[i] = FieldTraits<T>::mul(buf_a[i], buf_b[i]);
        }
        lch_ifft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
        std::memcpy(out, buf_a, out_len * sizeof(T));
        return true;
    }

    // Fallback when out_len > FieldTraits<T>::kMaxFftSize (e.g. deg > 255 in GF(2^8)):
    // convert to monomial, schoolbook multiply, convert back.
    const size_t pa = next_pow2_size(len_a);
    const size_t pb = next_pow2_size(len_b);
    const size_t pc = fft_size;
    if (pa == 0u || pb == 0u || pc == 0u ||
        std::countr_zero(pa) > 32 || std::countr_zero(pb) > 32 || std::countr_zero(pc) > 32) {
        return false;
    }
    Workspace::Scope scope(ws);
    T* ma = ws.alloc<T>(pa);
    T* mb = ws.alloc<T>(pb);
    T* mc = ws.alloc<T>(pc);
    if (!ma || !mb || !mc) {
        return false;
    }
    std::memcpy(ma, a, len_a * sizeof(T));
    if (len_a < pa) std::memset(ma + len_a, 0, (pa - len_a) * sizeof(T));
    std::memcpy(mb, b, len_b * sizeof(T));
    if (len_b < pb) std::memset(mb + len_b, 0, (pb - len_b) * sizeof(T));
    novel_to_monomial_t(ma, pa);
    novel_to_monomial_t(mb, pb);
    if (!poly_mul_monomial_t(ma, len_a, mb, len_b, mc, out_len, ws)) {
        return false;
    }
    if (out_len < pc) std::memset(mc + out_len, 0, (pc - out_len) * sizeof(T));
    monomial_to_novel_t(mc, pc);
    std::memcpy(out, mc, out_len * sizeof(T));
    return true;
}

template <typename T>
bool poly_mul_monic_novel_t(const T* a,
                            size_t deg_a,
                            const T* b,
                            size_t deg_b,
                            T* out,
                            Workspace& ws) noexcept {
    if (!a || !b || !out) {
        return false;
    }
    if (deg_a == std::numeric_limits<size_t>::max() ||
        deg_b == std::numeric_limits<size_t>::max() ||
        deg_a > std::numeric_limits<size_t>::max() - deg_b) {
        return false;
    }
    if (deg_a == 0u) {
        if (out != b) {
            std::memmove(out, b, (deg_b + 1u) * sizeof(T));
        }
        return true;
    }
    if (deg_b == 0u) {
        if (out != a) {
            std::memmove(out, a, (deg_a + 1u) * sizeof(T));
        }
        return true;
    }
    const size_t deg_c = deg_a + deg_b;
    const size_t fft_size = next_pow2_size(deg_c);

    // Both deg_a < fft_size and deg_b < fft_size strictly (since deg_a, deg_b >= 1).
    // If deg_c == fft_size, X_bar_{fft_size} = s_q(x) vanishes on V_q, so size-fft_size
    // FFT recovers C[0..fft_size-1] exactly and C[fft_size] = 1!
    if (fft_size != 0u && fft_size <= FieldTraits<T>::kMaxFftSize) {
        Workspace::Scope scope(ws);
        T* buf_a = ws.alloc<T>(fft_size);
        T* buf_b = ws.alloc<T>(fft_size);
        if (!buf_a || !buf_b) {
            return false;
        }
        std::memcpy(buf_a, a, (deg_a + 1u) * sizeof(T));
        if (deg_a + 1u < fft_size) {
            std::memset(buf_a + deg_a + 1u, 0, (fft_size - (deg_a + 1u)) * sizeof(T));
        }
        std::memcpy(buf_b, b, (deg_b + 1u) * sizeof(T));
        if (deg_b + 1u < fft_size) {
            std::memset(buf_b + deg_b + 1u, 0, (fft_size - (deg_b + 1u)) * sizeof(T));
        }
        lch_fft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
        lch_fft_scalar_t(buf_b, static_cast<uint32_t>(fft_size), T{0});
        for (size_t i = 0u; i < fft_size; ++i) {
            buf_a[i] = FieldTraits<T>::mul(buf_a[i], buf_b[i]);
        }
        lch_ifft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
        if (deg_c < fft_size) {
            std::memcpy(out, buf_a, (deg_c + 1u) * sizeof(T));
        } else {
            std::memcpy(out, buf_a, fft_size * sizeof(T));
            out[fft_size] = T{1};
        }
        return true;
    }

    return poly_mul_novel_t(a, deg_a + 1u, b, deg_b + 1u, out, ws);
}

// Characteristic-2 Newton reciprocal: computes G = M_rev^{-1} mod x^k where M_rev[0] == 1.
// Uses G_{2r} = G_r^2 * M_rev mod x^{2r} (1 polynomial multiply per doubling!).
template <typename T>
bool poly_inv_series_char2_t(const T* m_rev,
                             size_t m_rev_len,
                             size_t k,
                             T* g_out,
                             Workspace& ws,
                             size_t fft_limit = FieldTraits<T>::kMaxFftSize) noexcept {
    if (k == 0u) {
        return true;
    }
    g_out[0] = T{1};
    if (k == 1u) {
        return true;
    }
    Workspace::Scope scope(ws);
    T* g_sq = ws.alloc<T>(k);
    if (!g_sq) {
        return false;
    }

    size_t cur = 1u;
    while (cur < k) {
        const size_t nxt = (cur * 2u < k) ? (cur * 2u) : k;
        // Over GF(2^b), G(x)^2 = sum_i g_i^2 * x^{2i} (zero cross terms).
        std::memset(g_sq, 0, nxt * sizeof(T));
        for (size_t i = 0u; i < cur && (2u * i) < nxt; ++i) {
            g_sq[2u * i] = FieldTraits<T>::sqr(g_out[i]);
        }
        const size_t m_use = (m_rev_len < nxt) ? m_rev_len : nxt;
        if (!poly_mul_monomial_t(g_sq, nxt, m_rev, m_use, g_out, nxt, ws, fft_limit)) {
            return false;
        }
        cur = nxt;
    }
    return true;
}

template <typename T>
bool poly_rem_novel_t(const T* a,
                      size_t len_a,
                      const T* m,
                      size_t deg_m,
                      T* rem_out,
                      Workspace& ws) noexcept {
    if (!m || deg_m == std::numeric_limits<size_t>::max() || m[deg_m] != T{1}) {
        return false;
    }
    if (deg_m == 0u) {
        return true;
    }
    if (!rem_out || (len_a > 0u && !a)) {
        return false;
    }
    while (len_a > 0u && a[len_a - 1u] == 0u) {
        --len_a;
    }
    if (len_a == 0u) {
        std::memset(rem_out, 0, deg_m * sizeof(T));
        return true;
    }
    if (len_a <= deg_m) {
        if (rem_out != a) {
            std::memmove(rem_out, a, len_a * sizeof(T));
        }
        if (len_a < deg_m) {
            std::memset(rem_out + len_a, 0, (deg_m - len_a) * sizeof(T));
        }
        return true;
    }
    if (deg_m == 1u) {
        rem_out[0] = eval_novel_single_t(a, len_a, m[0]);
        return true;
    }

    const size_t pa = next_pow2_size(len_a);
    const size_t pm = next_pow2_size(deg_m + 1u);
    const size_t pr = next_pow2_size(deg_m);
    if (pa == 0u || pm == 0u || pr == 0u ||
        std::countr_zero(pa) > 32 || std::countr_zero(pm) > 32 || std::countr_zero(pr) > 32) {
        return false;
    }

    Workspace::Scope scope(ws);

    T* a_mon = ws.alloc<T>(pa);
    T* m_mon = ws.alloc<T>(pm);
    if (!a_mon || !m_mon) {
        return false;
    }
    std::memcpy(a_mon, a, len_a * sizeof(T));
    if (len_a < pa) std::memset(a_mon + len_a, 0, (pa - len_a) * sizeof(T));
    std::memcpy(m_mon, m, (deg_m + 1u) * sizeof(T));
    if (deg_m + 1u < pm) std::memset(m_mon + deg_m + 1u, 0, (pm - (deg_m + 1u)) * sizeof(T));

    novel_to_monomial_t(a_mon, pa);
    novel_to_monomial_t(m_mon, pm);

    const size_t q_len = len_a - deg_m;
    if (deg_m <= 32u || q_len <= 32u) {
        // Exact schoolbook synthetic division in monomial basis (m_mon[deg_m] == 1).
        for (size_t i = len_a; i-- > deg_m;) {
            const T coeff = a_mon[i];
            if (coeff == 0u) {
                continue;
            }
            const size_t shift = i - deg_m;
            for (size_t j = 0u; j < deg_m; ++j) {
                if (m_mon[j] != 0u) {
                    a_mon[shift + j] = static_cast<T>(
                        a_mon[shift + j] ^ FieldTraits<T>::mul(coeff, m_mon[j]));
                }
            }
            a_mon[i] = 0u;
        }
        if (deg_m < pr) {
            std::memset(a_mon + deg_m, 0, (pr - deg_m) * sizeof(T));
        }
        monomial_to_novel_t(a_mon, pr);
        std::memcpy(rem_out, a_mon, deg_m * sizeof(T));
        return true;
    }

    // O(n log n) Newton division in monomial basis.
    T* m_rev = ws.alloc<T>(q_len);
    T* inv_m = ws.alloc<T>(q_len);
    T* a_rev = ws.alloc<T>(q_len);
    T* q_rev = ws.alloc<T>(q_len);
    T* q_mon = ws.alloc<T>(q_len);
    T* qm_lo = ws.alloc<T>(pr);
    if (!m_rev || !inv_m || !a_rev || !q_rev || !q_mon || !qm_lo) {
        return false;
    }

    const size_t m_rev_copy = (q_len < deg_m + 1u) ? q_len : (deg_m + 1u);
    for (size_t i = 0u; i < m_rev_copy; ++i) {
        m_rev[i] = m_mon[deg_m - i];
    }
    if (m_rev_copy < q_len) {
        std::memset(m_rev + m_rev_copy, 0, (q_len - m_rev_copy) * sizeof(T));
    }
    for (size_t i = 0u; i < q_len; ++i) {
        a_rev[i] = a_mon[len_a - 1u - i];
    }

    if (!poly_inv_series_char2_t(m_rev, m_rev_copy, q_len, inv_m, ws)) {
        return false;
    }
    if (!poly_mul_monomial_t(a_rev, q_len, inv_m, q_len, q_rev, q_len, ws)) {
        return false;
    }
    for (size_t i = 0u; i < q_len; ++i) {
        q_mon[i] = q_rev[q_len - 1u - i];
    }

    // Remainder depends only on low `deg_m` terms of Q(x) * M(x).
    const size_t q_use = (q_len < deg_m) ? q_len : deg_m;
    if (!poly_mul_monomial_t(q_mon, q_use, m_mon, deg_m, qm_lo, deg_m, ws)) {
        return false;
    }
    for (size_t i = 0u; i < deg_m; ++i) {
        qm_lo[i] = static_cast<T>(a_mon[i] ^ qm_lo[i]);
    }
    if (deg_m < pr) {
        std::memset(qm_lo + deg_m, 0, (pr - deg_m) * sizeof(T));
    }
    monomial_to_novel_t(qm_lo, pr);
    std::memcpy(rem_out, qm_lo, deg_m * sizeof(T));
    return true;
}

// ============================================================================
// 3. Binary Subproduct Tree Construction & Multipoint / Derivative Evaluation
// ============================================================================

constexpr uint32_t kDefaultTreeLeafMax = 8u;

// Build monic novel-basis poly for small leaf [lo, hi) (count <= 16) in O(count^2)
// via monomial accumulation + pure-XOR monomial_to_novel (zero heap/FFT overhead).
template <typename T>
void build_small_monic_novel_t(const T* roots, uint32_t count, T* out) noexcept {
    if (count == 0u) {
        out[0] = T{1};
        return;
    }
    if (count == 1u) {
        out[0] = roots[0];
        out[1] = T{1};
        return;
    }
    if (count == 2u) {
        const T r0 = roots[0];
        const T r1 = roots[1];
        out[0] = FieldTraits<T>::mul(r0, r1);
        out[1] = static_cast<T>(r0 ^ r1 ^ T{1});
        out[2] = T{1};
        return;
    }
    T mon[32]{};
    mon[0] = T{1};
    for (uint32_t i = 0u; i < count; ++i) {
        const T r = roots[i];
        mon[i + 1u] = T{1};
        for (uint32_t j = i; j > 0u; --j) {
            mon[j] = static_cast<T>(mon[j - 1u] ^ FieldTraits<T>::mul(mon[j], r));
        }
        mon[0] = FieldTraits<T>::mul(mon[0], r);
    }
    const size_t p2 = static_cast<size_t>(next_pow2(count + 1u));
    monomial_to_novel_t(mon, p2);
    std::memcpy(out, mon, static_cast<size_t>(count + 1u) * sizeof(T));
}

void plan_tree_layout_rec(uint32_t lo,
                          uint32_t hi,
                          uint32_t max_leaf,
                          uint32_t& next_node,
                          size_t& next_poly_off,
                          uint32_t* node_begin,
                          uint32_t* node_end,
                          uint32_t* left_child,
                          uint32_t* right_child,
                          size_t* poly_offset) noexcept {
    const uint32_t u = next_node++;
    const uint32_t count = hi - lo;
    node_begin[u] = lo;
    node_end[u] = hi;
    poly_offset[u] = next_poly_off;
    next_poly_off += static_cast<size_t>(count) + 1u;

    if (count <= max_leaf) {
        left_child[u] = SubproductTree<uint32_t>::kNoChild;
        right_child[u] = SubproductTree<uint32_t>::kNoChild;
        return;
    }
    const uint32_t mid = lo + (count >> 1u);
    left_child[u] = next_node;
    plan_tree_layout_rec(lo, mid, max_leaf, next_node, next_poly_off,
                         node_begin, node_end, left_child, right_child, poly_offset);
    right_child[u] = next_node;
    plan_tree_layout_rec(mid, hi, max_leaf, next_node, next_poly_off,
                         node_begin, node_end, left_child, right_child, poly_offset);
}

void count_tree_layout_rec(uint32_t lo,
                           uint32_t hi,
                           uint32_t max_leaf,
                           uint32_t& num_nodes,
                           size_t& total_poly_elems) noexcept {
    const uint32_t count = hi - lo;
    ++num_nodes;
    total_poly_elems += static_cast<size_t>(count) + 1u;
    if (count <= max_leaf) {
        return;
    }
    const uint32_t mid = lo + (count >> 1u);
    count_tree_layout_rec(lo, mid, max_leaf, num_nodes, total_poly_elems);
    count_tree_layout_rec(mid, hi, max_leaf, num_nodes, total_poly_elems);
}

template <typename T>
bool fill_tree_polys_rec(uint32_t u, SubproductTree<T>& tree, Workspace& ws) noexcept {
    const uint32_t lo = tree.node_begin[u];
    const uint32_t hi = tree.node_end[u];
    const uint32_t count = hi - lo;
    T* dst = tree.poly_pool + tree.poly_offset[u];

    if (tree.left_child[u] == SubproductTree<T>::kNoChild) {
        build_small_monic_novel_t(tree.roots + lo, count, dst);
        return true;
    }

    const uint32_t lc = tree.left_child[u];
    const uint32_t rc = tree.right_child[u];
    if (!fill_tree_polys_rec(lc, tree, ws) || !fill_tree_polys_rec(rc, tree, ws)) {
        return false;
    }
    return poly_mul_monic_novel_t(
        tree.node_poly(lc), tree.node_deg(lc),
        tree.node_poly(rc), tree.node_deg(rc),
        dst, ws);
}

template <typename T>
bool build_subproduct_tree_impl(const T* root_elems,
                                uint32_t num_roots,
                                uint32_t max_leaf,
                                SubproductTree<T>& out_tree,
                                Workspace& ws) noexcept {
    out_tree = SubproductTree<T>{};
    if (num_roots > kMaxDomainSize || (num_roots > 0u && !root_elems)) {
        return false;
    }
    const Workspace::Mark start_mark = ws.mark();
    out_tree.num_roots = num_roots;

    uint32_t num_nodes = 0u;
    size_t total_poly_elems = 0u;
    if (num_roots == 0u) {
        num_nodes = 1u;
        total_poly_elems = 1u;
    } else {
        count_tree_layout_rec(0u, num_roots, max_leaf, num_nodes, total_poly_elems);
    }

    T* roots_copy = (num_roots > 0u) ? ws.alloc<T>(num_roots) : nullptr;
    if (num_roots > 0u && !roots_copy) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }
    if (num_roots > 0u) {
        std::memcpy(roots_copy, root_elems, static_cast<size_t>(num_roots) * sizeof(T));
    }

    out_tree.num_nodes = num_nodes;
    out_tree.roots = roots_copy;
    out_tree.node_begin = ws.alloc<uint32_t>(num_nodes);
    out_tree.node_end = ws.alloc<uint32_t>(num_nodes);
    out_tree.left_child = ws.alloc<uint32_t>(num_nodes);
    out_tree.right_child = ws.alloc<uint32_t>(num_nodes);
    out_tree.poly_offset = ws.alloc<size_t>(num_nodes);
    out_tree.poly_pool = ws.alloc<T>(total_poly_elems);
    if (!out_tree.node_begin || !out_tree.node_end || !out_tree.left_child ||
        !out_tree.right_child || !out_tree.poly_offset || !out_tree.poly_pool) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }

    if (num_roots == 0u) {
        out_tree.node_begin[0] = 0u;
        out_tree.node_end[0] = 0u;
        out_tree.left_child[0] = SubproductTree<T>::kNoChild;
        out_tree.right_child[0] = SubproductTree<T>::kNoChild;
        out_tree.poly_offset[0] = 0u;
        out_tree.poly_pool[0] = T{1};
        return true;
    }

    uint32_t next_node = 0u;
    size_t next_poly_off = 0u;
    plan_tree_layout_rec(0u, num_roots, max_leaf, next_node, next_poly_off,
                         out_tree.node_begin, out_tree.node_end,
                         out_tree.left_child, out_tree.right_child,
                         out_tree.poly_offset);

    if (!fill_tree_polys_rec(0u, out_tree, ws)) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }
    return true;
}

template <typename T>
bool build_subproduct_tree_coords_impl(const uint32_t* coords,
                                       uint32_t num_roots,
                                       uint32_t max_leaf,
                                       SubproductTree<T>& out_tree,
                                       Workspace& ws) noexcept {
    if (num_roots == 0u) {
        return build_subproduct_tree_impl<T>(nullptr, 0u, max_leaf, out_tree, ws);
    }
    out_tree = SubproductTree<T>{};
    if (!coords || num_roots > FieldTraits<T>::kMaxFftSize) {
        return false;
    }
    for (uint32_t i = 0u; i < num_roots; ++i) {
        if (static_cast<uint64_t>(coords[i]) >= FieldTraits<T>::kMaxCoord) {
            return false;
        }
    }
    const Workspace::Mark start_mark = ws.mark();
    out_tree.num_roots = num_roots;

    uint32_t num_nodes = 0u;
    size_t total_poly_elems = 0u;
    count_tree_layout_rec(0u, num_roots, max_leaf, num_nodes, total_poly_elems);

    T* roots_buf = ws.alloc<T>(num_roots);
    out_tree.node_begin = ws.alloc<uint32_t>(num_nodes);
    out_tree.node_end = ws.alloc<uint32_t>(num_nodes);
    out_tree.left_child = ws.alloc<uint32_t>(num_nodes);
    out_tree.right_child = ws.alloc<uint32_t>(num_nodes);
    out_tree.poly_offset = ws.alloc<size_t>(num_nodes);
    out_tree.poly_pool = ws.alloc<T>(total_poly_elems);
    if (!roots_buf || !out_tree.node_begin || !out_tree.node_end || !out_tree.left_child ||
        !out_tree.right_child || !out_tree.poly_offset || !out_tree.poly_pool) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }
    for (uint32_t i = 0u; i < num_roots; ++i) {
        roots_buf[i] = FieldTraits<T>::omega(coords[i]);
    }
    out_tree.num_nodes = num_nodes;
    out_tree.roots = roots_buf;

    uint32_t next_node = 0u;
    size_t next_poly_off = 0u;
    plan_tree_layout_rec(0u, num_roots, max_leaf, next_node, next_poly_off,
                         out_tree.node_begin, out_tree.node_end,
                         out_tree.left_child, out_tree.right_child,
                         out_tree.poly_offset);

    if (!fill_tree_polys_rec(0u, out_tree, ws)) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }
    return true;
}

// Scalar SOS subset-XOR Z_S and reversal J_S helpers for pure novel-basis adjoint evaluation.
template <typename T>
void scalar_sos_xor_t(T* buf, uint32_t log_s) noexcept {
    const uint32_t S = uint32_t{1u} << log_s;
    // L1-tiled bottom stages (<= 2048 elements = 8 KiB) before outer stages.
    const uint32_t l1_bits = (log_s < 11u) ? log_s : 11u;
    const uint32_t tile = uint32_t{1u} << l1_bits;
    for (uint32_t base = 0u; base < S; base += tile) {
        T* p = buf + base;
        for (uint32_t b = 0u; b < l1_bits; ++b) {
            const uint32_t h = uint32_t{1u} << b;
            const uint32_t step = h << 1u;
            for (uint32_t i = 0u; i < tile; i += step) {
                for (uint32_t j = 0u; j < h; ++j) {
                    p[i + h + j] = static_cast<T>(p[i + h + j] ^ p[i + j]);
                }
            }
        }
    }
    for (uint32_t b = l1_bits; b < log_s; ++b) {
        const uint32_t h = uint32_t{1u} << b;
        const uint32_t step = h << 1u;
        for (uint32_t i = 0u; i < S; i += step) {
            T* lo = buf + i;
            T* hi = lo + h;
            for (uint32_t j = 0u; j < h; ++j) {
                hi[j] = static_cast<T>(hi[j] ^ lo[j]);
            }
        }
    }
}

template <typename T>
void scalar_reverse_t(T* buf, uint32_t S) noexcept {
    const uint32_t half = S >> 1u;
    for (uint32_t i = 0u; i < half; ++i) {
        const T tmp = buf[i];
        buf[i] = buf[S - 1u - i];
        buf[S - 1u - i] = tmp;
    }
}

// Compute first `keep` elements of (Z_S * J_S * buf) into buf[0..keep-1] in-place,
// where `keep = 2^log_keep <= S`. When `keep <= S/2`, avoids swapping and runs Z_{keep} only.
template <typename T>
void scalar_reverse_and_sos_keep_t(T* buf, uint32_t S, uint32_t keep) noexcept {
    if (keep <= (S >> 1u)) {
        for (uint32_t m = 0u; m < keep; ++m) {
            buf[m] = buf[S - 1u - m];
        }
        if (keep > 1u) {
            scalar_sos_xor_t(buf, floor_log2(keep));
        }
    } else {
        scalar_reverse_t(buf, S);
        if (S > 1u) {
            scalar_sos_xor_t(buf, floor_log2(S));
        }
    }
}

// Pure Novel-Basis Shifted-Coset Adjoint Multipoint Evaluation:
// Zero monomial conversions at internal nodes, zero Newton reciprocals, half-size FFTs S = next_pow2(d)!
// Uses F_{S,sigma}^T = Z_S J_S F_{S,sigma}^{-1} (exact for all shifts sigma in GF(2^b)).
template <typename T>
bool scalar_adjoint_eval_rec(uint32_t u,
                             T* work,
                             uint32_t work_cap,
                             bool from_freq,
                             uint32_t root_q,
                             T sq_sigma,
                             const SubproductTree<T>& tree,
                             T* out_vals,
                             Workspace& ws,
                             const Gf16LogExpTables& tbl) noexcept {
    if (u >= tree.num_nodes) {
        return false;
    }
    const uint32_t lo = tree.node_begin[u];
    const uint32_t hi = tree.node_end[u];
    if (hi < lo || hi > tree.num_roots) {
        return false;
    }
    const uint32_t d = hi - lo;
    if (d == 0u) {
        return true;
    }
    const T* a_u_nov = tree.node_poly(u);
    if (a_u_nov[d] != T{1}) {
        return false;
    }
    if (d == 1u) {
        const T s_scale = static_cast<T>(FieldTraits<T>::eval_s(root_q, tree.roots[lo]) ^ sq_sigma);
        out_vals[lo] = field_mul_with_tbl<T>(work[0], s_scale, tbl);
        return true;
    }

    const uint32_t lc = tree.left_child[u];
    const uint32_t rc = tree.right_child[u];
    if (lc == SubproductTree<T>::kNoChild) {
        // Leaf: compute q_k(x) = A_u(x) / (x ^ r_k) via O(d) monomial synthetic division + tiny m2n,
        // then dot product <q_k_nov, work[0..d-1]> * (s_q(r_k) ^ s_q(sigma)).
        const size_t p_a = next_pow2_size(static_cast<size_t>(d) + 1u);
        const size_t p_d = next_pow2_size(static_cast<size_t>(d));
        if (d <= 16u) {
            T a_mon[32]{};
            T q_mon[16]{};
            std::memcpy(a_mon, a_u_nov, (static_cast<size_t>(d) + 1u) * sizeof(T));
            novel_to_monomial_t(a_mon, p_a);
            for (uint32_t k = 0u; k < d; ++k) {
                const T r = tree.roots[lo + k];
                q_mon[d - 1u] = T{1};
                for (uint32_t j = d - 1u; j > 0u; --j) {
                    q_mon[j - 1u] = static_cast<T>(a_mon[j] ^ field_mul_with_tbl<T>(r, q_mon[j], tbl));
                }
                for (size_t j = d; j < p_d; ++j) {
                    q_mon[j] = T{0};
                }
                monomial_to_novel_t(q_mon, p_d);
                T acc = work[d - 1u];
                for (uint32_t j = 0u; j + 1u < d; ++j) {
                    if (q_mon[j] != T{0} && work[j] != T{0}) {
                        acc = static_cast<T>(acc ^ field_mul_with_tbl<T>(q_mon[j], work[j], tbl));
                    }
                }
                const T s_scale = static_cast<T>(FieldTraits<T>::eval_s(root_q, r) ^ sq_sigma);
                out_vals[lo + k] = field_mul_with_tbl<T>(acc, s_scale, tbl);
            }
            return true;
        }
        if (p_a == 0u || p_d == 0u || std::countr_zero(p_a) > 32 || std::countr_zero(p_d) > 32) {
            return false;
        }
        Workspace::Scope leaf_scope(ws);
        T* a_mon = ws.alloc<T>(p_a);
        T* q_mon = ws.alloc<T>(p_d);
        if (!a_mon || !q_mon) {
            return false;
        }
        std::memcpy(a_mon, a_u_nov, (static_cast<size_t>(d) + 1u) * sizeof(T));
        if (static_cast<size_t>(d) + 1u < p_a) {
            std::memset(a_mon + d + 1u, 0, (p_a - (static_cast<size_t>(d) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(a_mon, p_a);
        for (uint32_t k = 0u; k < d; ++k) {
            const T r = tree.roots[lo + k];
            q_mon[d - 1u] = T{1};
            for (uint32_t j = d - 1u; j > 0u; --j) {
                q_mon[j - 1u] = static_cast<T>(a_mon[j] ^ field_mul_with_tbl<T>(r, q_mon[j], tbl));
            }
            if (static_cast<size_t>(d) < p_d) {
                std::memset(q_mon + d, 0, (p_d - static_cast<size_t>(d)) * sizeof(T));
            }
            monomial_to_novel_t(q_mon, p_d);
            T acc = work[d - 1u];
            for (uint32_t j = 0u; j + 1u < d; ++j) {
                if (q_mon[j] != T{0} && work[j] != T{0}) {
                    acc = static_cast<T>(acc ^ field_mul_with_tbl<T>(q_mon[j], work[j], tbl));
                }
            }
            const T s_scale = static_cast<T>(FieldTraits<T>::eval_s(root_q, r) ^ sq_sigma);
            out_vals[lo + k] = field_mul_with_tbl<T>(acc, s_scale, tbl);
        }
        return true;
    }

    if (lc >= tree.num_nodes || rc >= tree.num_nodes || rc == SubproductTree<T>::kNoChild || lc == rc) {
        return false;
    }
    const uint32_t mid = tree.node_end[lc];
    if (tree.node_begin[lc] != lo || tree.node_begin[rc] != mid || tree.node_end[rc] != hi ||
        !(lo < mid && mid < hi)) {
        return false;
    }
    const uint32_t d_l = mid - lo;
    const uint32_t d_r = hi - mid;
    const uint32_t S = next_pow2(d);
    if (S < 2u || S > FieldTraits<T>::kMaxFftSize || work_cap < S) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);

    if (!from_freq) {
        if (d < S) {
            std::memset(work + d, 0, static_cast<size_t>(S - d) * sizeof(T));
        }
        scalar_sos_xor_t(work, log_s);
        scalar_reverse_t(work, S);
        lch_fft_scalar_t(work, S, T{0});
    }

    Workspace::Scope node_scope(ws);
    T* buf_r = ws.alloc<T>(S);
    if (!buf_r) {
        return false;
    }

    {
        Workspace::Scope freq_scope(ws);
        T* freq_tmp = ws.alloc<T>(S);
        if (!freq_tmp) {
            return false;
        }
        // buf_r = FFT(A_L) * work  (reads work before overwriting work in-place!)
        std::memcpy(freq_tmp, tree.node_poly(lc), (static_cast<size_t>(d_l) + 1u) * sizeof(T));
        if (d_l + 1u < S) {
            std::memset(freq_tmp + d_l + 1u, 0, static_cast<size_t>(S - (d_l + 1u)) * sizeof(T));
        }
        lch_fft_scalar_t(freq_tmp, S, T{0});
        for (uint32_t f = 0u; f < S; ++f) {
            buf_r[f] = field_mul_with_tbl<T>(freq_tmp[f], work[f], tbl);
        }

        // work = FFT(A_R) * work
        std::memcpy(freq_tmp, tree.node_poly(rc), (static_cast<size_t>(d_r) + 1u) * sizeof(T));
        if (d_r + 1u < S) {
            std::memset(freq_tmp + d_r + 1u, 0, static_cast<size_t>(S - (d_r + 1u)) * sizeof(T));
        }
        lch_fft_scalar_t(freq_tmp, S, T{0});
        for (uint32_t f = 0u; f < S; ++f) {
            work[f] = field_mul_with_tbl<T>(freq_tmp[f], work[f], tbl);
        }
    }

    lch_ifft_scalar_t(work, S, T{0});
    lch_ifft_scalar_t(buf_r, S, T{0});
    const uint32_t keep_l = next_pow2(d_l);
    const uint32_t keep_r = next_pow2(d_r);
    scalar_reverse_and_sos_keep_t(work, S, keep_l);
    scalar_reverse_and_sos_keep_t(buf_r, S, keep_r);

    return scalar_adjoint_eval_rec(lc, work, S, false, root_q, sq_sigma, tree, out_vals, ws, tbl) &&
           scalar_adjoint_eval_rec(rc, buf_r, S, false, root_q, sq_sigma, tree, out_vals, ws, tbl);
}

// Monomial Bostan-Lecerf-Schost top-down multipoint evaluation on a binary subproduct tree.
// Invariant at node `u` of degree `d = hi - lo`:
//   `h_u[0..d-1]` holds `[t^0..t^{d-1}] (rev_{d-1}(R_u)(t) / rev_d(A_u)(t))` in monomial basis,
//   where `R_u(x) = P(x) mod A_u(x)` (`deg(R_u) < d`).
// Eliminates all per-edge polynomial divisions and Newton reciprocals (1 root reciprocal total),
// sharing a single forward LCH-FFT of `h_u` across both child middle products.
template <typename T>
bool bostan_ls_eval_rec(uint32_t u,
                        const T* h_u,
                        const SubproductTree<T>& tree,
                        T* out_vals,
                        Workspace& ws,
                        const Gf16LogExpTables& tbl,
                        size_t fft_limit = FieldTraits<T>::kMaxFftSize) noexcept {
    if (u >= tree.num_nodes) {
        return false;
    }
    const uint32_t lo = tree.node_begin[u];
    const uint32_t hi = tree.node_end[u];
    if (hi < lo || hi > tree.num_roots) {
        return false;
    }
    const uint32_t d = hi - lo;
    if (d == 0u) {
        return true;
    }
    const T* a_u_nov = tree.node_poly(u);
    if (a_u_nov[d] != T{1}) {
        return false;
    }
    if (d == 1u) {
        out_vals[lo] = h_u[0];
        return true;
    }

    const uint32_t lc = tree.left_child[u];
    const uint32_t rc = tree.right_child[u];
    if (lc == SubproductTree<T>::kNoChild || d <= 24u) {
        // Recover R_u(x) via R_{u,rev}(t) = H_u(t) * A_{u,rev}(t) mod t^d, reverse, then Horner.
        if (d <= 24u) {
            constexpr size_t kMaxSmallPow2 = 32u;
            T a_mon[kMaxSmallPow2]{};
            T r_mon[24]{};
            const size_t p_a = next_pow2_size(static_cast<size_t>(d) + 1u);
            std::memcpy(a_mon, a_u_nov, (static_cast<size_t>(d) + 1u) * sizeof(T));
            novel_to_monomial_t(a_mon, p_a);
            for (uint32_t k = 0u; k < d; ++k) {
                T acc = h_u[k];  // a_rev[0] == a_mon[d] == 1
                for (uint32_t i = 0u; i < k; ++i) {
                    const T hi_val = h_u[i];
                    const T ar_val = a_mon[d - (k - i)];
                    if (hi_val != 0u && ar_val != 0u) {
                        acc = static_cast<T>(acc ^ field_mul_with_tbl<T>(hi_val, ar_val, tbl));
                    }
                }
                r_mon[d - 1u - k] = acc;
            }
            for (uint32_t m = lo; m < hi; ++m) {
                const T x = tree.roots[m];
                T acc = r_mon[d - 1u];
                for (uint32_t j = d - 1u; j-- > 0u;) {
                    acc = static_cast<T>(field_mul_with_tbl<T>(acc, x, tbl) ^ r_mon[j]);
                }
                out_vals[m] = acc;
            }
            return true;
        }
        // Large custom leaf (d > 24 with no children): workspace-backed multiply + Horner.
        const size_t p_a = next_pow2_size(static_cast<size_t>(d) + 1u);
        if (p_a == 0u || std::countr_zero(p_a) > 32) {
            return false;
        }
        Workspace::Scope leaf_scope(ws);
        T* a_mon = ws.alloc<T>(p_a);
        T* a_rev = ws.alloc<T>(d);
        T* r_rev = ws.alloc<T>(d);
        if (!a_mon || !a_rev || !r_rev) {
            return false;
        }
        std::memcpy(a_mon, a_u_nov, (static_cast<size_t>(d) + 1u) * sizeof(T));
        if (static_cast<size_t>(d) + 1u < p_a) {
            std::memset(a_mon + d + 1u, 0, (p_a - (static_cast<size_t>(d) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(a_mon, p_a);
        for (uint32_t i = 0u; i < d; ++i) {
            a_rev[i] = a_mon[d - i];
        }
        if (!poly_mul_monomial_t(h_u, d, a_rev, d, r_rev, d, ws, fft_limit)) {
            return false;
        }
        for (uint32_t m = lo; m < hi; ++m) {
            const T x = tree.roots[m];
            T acc = r_rev[0];  // r_mon[d - 1]
            for (uint32_t k = 1u; k < d; ++k) {
                acc = static_cast<T>(field_mul_with_tbl<T>(acc, x, tbl) ^ r_rev[k]);
            }
            out_vals[m] = acc;
        }
        return true;
    }

    if (lc >= tree.num_nodes || rc >= tree.num_nodes || rc == SubproductTree<T>::kNoChild || lc == rc) {
        return false;
    }
    const uint32_t mid = tree.node_end[lc];
    if (tree.node_begin[lc] != lo || tree.node_begin[rc] != mid || tree.node_end[rc] != hi ||
        !(lo < mid && mid < hi)) {
        return false;
    }
    const uint32_t d_l = mid - lo;
    const uint32_t d_r = hi - mid;
    const T* a_l_nov = tree.node_poly(lc);
    const T* a_r_nov = tree.node_poly(rc);
    if (a_l_nov[d_l] != T{1} || a_r_nov[d_r] != T{1}) {
        return false;
    }

    Workspace::Scope node_scope(ws);
    T* h_l = ws.alloc<T>(d_l);
    T* h_r = ws.alloc<T>(d_r);
    if (!h_l || !h_r) {
        return false;
    }

    const size_t max_child = static_cast<size_t>((d_l > d_r) ? d_l : d_r);
    const size_t s_mul = next_pow2_size(static_cast<size_t>(d) + max_child);
    const size_t p_l = next_pow2_size(static_cast<size_t>(d_l) + 1u);
    const size_t p_r = next_pow2_size(static_cast<size_t>(d_r) + 1u);
    if (p_l == 0u || p_r == 0u || std::countr_zero(p_l) > 32 || std::countr_zero(p_r) > 32) {
        return false;
    }
    const bool valid_limit = (fft_limit >= 64u && is_pow2_size(fft_limit) &&
                              fft_limit <= FieldTraits<T>::kMaxFftSize);

    if (d <= 48u || !valid_limit) {
        // Direct middle product in monomial basis (0 FFT overhead for small nodes).
        Workspace::Scope sb_scope(ws);
        const size_t p_max = (p_l > p_r) ? p_l : p_r;
        T* a_mon = ws.alloc<T>(p_max);
        if (!a_mon) {
            return false;
        }
        // H_l[i] = sum_{j=0}^{d_r} H_u[d_r + i - j] * A_{R,rev}[j], A_{R,rev}[j] = a_mon[d_r - j].
        std::memcpy(a_mon, a_r_nov, (static_cast<size_t>(d_r) + 1u) * sizeof(T));
        if (static_cast<size_t>(d_r) + 1u < p_r) {
            std::memset(a_mon + d_r + 1u, 0, (p_r - (static_cast<size_t>(d_r) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(a_mon, p_r);
        for (uint32_t i = 0u; i < d_l; ++i) {
            T acc = h_u[d_r + i];  // j == 0: A_{R,rev}[0] == 1
            for (uint32_t j = 1u; j <= d_r; ++j) {
                const T hv = h_u[d_r + i - j];
                const T av = a_mon[d_r - j];
                if (hv != 0u && av != 0u) {
                    acc = static_cast<T>(acc ^ field_mul_with_tbl<T>(hv, av, tbl));
                }
            }
            h_l[i] = acc;
        }
        // H_r[i] = sum_{j=0}^{d_l} H_u[d_l + i - j] * A_{L,rev}[j], A_{L,rev}[j] = a_mon[d_l - j].
        std::memcpy(a_mon, a_l_nov, (static_cast<size_t>(d_l) + 1u) * sizeof(T));
        if (static_cast<size_t>(d_l) + 1u < p_l) {
            std::memset(a_mon + d_l + 1u, 0, (p_l - (static_cast<size_t>(d_l) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(a_mon, p_l);
        for (uint32_t i = 0u; i < d_r; ++i) {
            T acc = h_u[d_l + i];  // j == 0: A_{L,rev}[0] == 1
            for (uint32_t j = 1u; j <= d_l; ++j) {
                const T hv = h_u[d_l + i - j];
                const T av = a_mon[d_l - j];
                if (hv != 0u && av != 0u) {
                    acc = static_cast<T>(acc ^ field_mul_with_tbl<T>(hv, av, tbl));
                }
            }
            h_r[i] = acc;
        }
    } else if (s_mul == 0u || s_mul > fft_limit) {
        // Block-split middle products when s_mul > fft_limit (e.g., GF32 n = 2^24): with B = F/2,
        // visits at most ceil(d/B) * ceil((d_child+1)/B) size-F block pairs overlapping the window.
        Workspace::Scope blk_scope(ws);
        const size_t p_max = (p_l > p_r) ? p_l : p_r;
        T* a_mon = ws.alloc<T>(p_max);
        if (!a_mon) {
            return false;
        }
        // Child L: H_l = (H_u * rev(A_R))[d_r .. d - 1]
        std::memcpy(a_mon, a_r_nov, (static_cast<size_t>(d_r) + 1u) * sizeof(T));
        if (static_cast<size_t>(d_r) + 1u < p_r) {
            std::memset(a_mon + d_r + 1u, 0, (p_r - (static_cast<size_t>(d_r) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(a_mon, p_r);
        for (uint32_t i = 0u, j = d_r; i < j; ++i, --j) {
            const T tmp = a_mon[i];
            a_mon[i] = a_mon[j];
            a_mon[j] = tmp;
        }
        if (!poly_middle_product_block_split_t(
                h_u, static_cast<size_t>(d), a_mon, static_cast<size_t>(d_r) + 1u,
                static_cast<size_t>(d_r), h_l, static_cast<size_t>(d_l), ws, fft_limit, tbl)) {
            return false;
        }

        // Child R: H_r = (H_u * rev(A_L))[d_l .. d - 1]
        std::memcpy(a_mon, a_l_nov, (static_cast<size_t>(d_l) + 1u) * sizeof(T));
        if (static_cast<size_t>(d_l) + 1u < p_l) {
            std::memset(a_mon + d_l + 1u, 0, (p_l - (static_cast<size_t>(d_l) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(a_mon, p_l);
        for (uint32_t i = 0u, j = d_l; i < j; ++i, --j) {
            const T tmp = a_mon[i];
            a_mon[i] = a_mon[j];
            a_mon[j] = tmp;
        }
        if (!poly_middle_product_block_split_t(
                h_u, static_cast<size_t>(d), a_mon, static_cast<size_t>(d_l) + 1u,
                static_cast<size_t>(d_l), h_r, static_cast<size_t>(d_r), ws, fft_limit, tbl)) {
            return false;
        }
    } else {
        // Shared-FFT middle products: 1 FFT(H_u) reused across both children!
        Workspace::Scope fft_scope(ws);
        T* buf_h = ws.alloc<T>(s_mul);
        T* buf_a = ws.alloc<T>(s_mul);
        if (!buf_h || !buf_a) {
            return false;
        }
        const size_t p_d = next_pow2_size(static_cast<size_t>(d));
        std::memcpy(buf_h, h_u, static_cast<size_t>(d) * sizeof(T));
        if (static_cast<size_t>(d) < s_mul) {
            std::memset(buf_h + d, 0, (s_mul - static_cast<size_t>(d)) * sizeof(T));
        }
        monomial_to_novel_t(buf_h, p_d);
        lch_fft_scalar_t(buf_h, static_cast<uint32_t>(s_mul), T{0});

        // Child L: H_l = (H_u * rev(A_R))[d_r .. d - 1]
        std::memcpy(buf_a, a_r_nov, (static_cast<size_t>(d_r) + 1u) * sizeof(T));
        if (static_cast<size_t>(d_r) + 1u < s_mul) {
            std::memset(buf_a + d_r + 1u, 0, (s_mul - (static_cast<size_t>(d_r) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(buf_a, p_r);
        for (uint32_t i = 0u, j = d_r; i < j; ++i, --j) {
            const T tmp = buf_a[i];
            buf_a[i] = buf_a[j];
            buf_a[j] = tmp;
        }
        monomial_to_novel_t(buf_a, p_r);
        lch_fft_scalar_t(buf_a, static_cast<uint32_t>(s_mul), T{0});
        for (size_t i = 0u; i < s_mul; ++i) {
            buf_a[i] = field_mul_with_tbl<T>(buf_a[i], buf_h[i], tbl);
        }
        lch_ifft_scalar_t(buf_a, static_cast<uint32_t>(s_mul), T{0});
        novel_to_monomial_t(buf_a, s_mul);
        std::memcpy(h_l, buf_a + d_r, static_cast<size_t>(d_l) * sizeof(T));

        // Child R: H_r = (H_u * rev(A_L))[d_l .. d - 1]
        std::memcpy(buf_a, a_l_nov, (static_cast<size_t>(d_l) + 1u) * sizeof(T));
        if (static_cast<size_t>(d_l) + 1u < s_mul) {
            std::memset(buf_a + d_l + 1u, 0, (s_mul - (static_cast<size_t>(d_l) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(buf_a, p_l);
        for (uint32_t i = 0u, j = d_l; i < j; ++i, --j) {
            const T tmp = buf_a[i];
            buf_a[i] = buf_a[j];
            buf_a[j] = tmp;
        }
        monomial_to_novel_t(buf_a, p_l);
        lch_fft_scalar_t(buf_a, static_cast<uint32_t>(s_mul), T{0});
        for (size_t i = 0u; i < s_mul; ++i) {
            buf_a[i] = field_mul_with_tbl<T>(buf_a[i], buf_h[i], tbl);
        }
        lch_ifft_scalar_t(buf_a, static_cast<uint32_t>(s_mul), T{0});
        novel_to_monomial_t(buf_a, s_mul);
        std::memcpy(h_r, buf_a + d_l, static_cast<size_t>(d_r) * sizeof(T));
    }

    return bostan_ls_eval_rec(lc, h_l, tree, out_vals, ws, tbl, fft_limit) &&
           bostan_ls_eval_rec(rc, h_r, tree, out_vals, ws, tbl, fft_limit);
}

template <typename T>
[[nodiscard]] constexpr uint64_t field_cardinality() noexcept {
    if constexpr (std::is_same_v<T, uint8_t>) {
        return uint64_t{256u};
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        return uint64_t{65536u};
    } else {
        return uint64_t{1u} << 32u;
    }
}

template <typename T>
bool eval_multipoint_with_tree_bostan_t(const T* poly,
                                        size_t poly_len,
                                        const SubproductTree<T>& tree,
                                        T* out_vals,
                                        Workspace& ws,
                                        size_t fft_limit) noexcept {
    const uint32_t n = tree.num_roots;
    const T* root_p = tree.root_poly();
    if (root_p[n] != T{1}) {
        return false;
    }
    const size_t pn = next_pow2_size(static_cast<size_t>(n));
    const size_t p_root = next_pow2_size(static_cast<size_t>(n) + 1u);
    if (pn == 0u || p_root == 0u || std::countr_zero(pn) > 32 || std::countr_zero(p_root) > 32) {
        return false;
    }
    const auto& tbl = gf16_log_exp_tables();

    Workspace::Scope root_scope(ws);
    T* h_0 = ws.alloc<T>(n);
    if (!h_0) {
        return false;
    }

    {
        Workspace::Scope setup_scope(ws);
        T* r_mon = ws.alloc<T>(pn);
        T* a_mon = ws.alloc<T>(p_root);
        T* a_rev = ws.alloc<T>(n);
        T* inv_a = ws.alloc<T>(n);
        T* r_rev = ws.alloc<T>(n);
        if (!r_mon || !a_mon || !a_rev || !inv_a || !r_rev) {
            return false;
        }

        // Reduce `poly` mod `A_0(x)` into `r_mon[0..n-1]` (novel basis).
        if (poly_len <= n) {
            std::memcpy(r_mon, poly, poly_len * sizeof(T));
            if (poly_len < pn) {
                std::memset(r_mon + poly_len, 0, (pn - poly_len) * sizeof(T));
            }
        } else if (poly_len == static_cast<size_t>(n) + 1u) {
            // Exact zero-division top-term fold (hot path for L_rep in Mode 1 locators!).
            const T c_top = poly[n];
            if (c_top == T{1}) {
                for (uint32_t i = 0u; i < n; ++i) {
                    r_mon[i] = static_cast<T>(poly[i] ^ root_p[i]);
                }
            } else {
                for (uint32_t i = 0u; i < n; ++i) {
                    r_mon[i] = static_cast<T>(poly[i] ^ field_mul_with_tbl<T>(c_top, root_p[i], tbl));
                }
            }
            if (static_cast<size_t>(n) < pn) {
                std::memset(r_mon + n, 0, (pn - static_cast<size_t>(n)) * sizeof(T));
            }
        } else {
            if (!poly_rem_novel_t(poly, poly_len, root_p, n, r_mon, ws)) {
                return false;
            }
            if (static_cast<size_t>(n) < pn) {
                std::memset(r_mon + n, 0, (pn - static_cast<size_t>(n)) * sizeof(T));
            }
        }

        bool all_zero = true;
        for (uint32_t i = 0u; i < n; ++i) {
            if (r_mon[i] != T{0}) {
                all_zero = false;
                break;
            }
        }
        if (all_zero) {
            std::memset(out_vals, 0, static_cast<size_t>(n) * sizeof(T));
            return true;
        }

        novel_to_monomial_t(r_mon, pn);
        std::memcpy(a_mon, root_p, (static_cast<size_t>(n) + 1u) * sizeof(T));
        if (static_cast<size_t>(n) + 1u < p_root) {
            std::memset(a_mon + n + 1u, 0, (p_root - (static_cast<size_t>(n) + 1u)) * sizeof(T));
        }
        novel_to_monomial_t(a_mon, p_root);

        for (uint32_t i = 0u; i < n; ++i) {
            a_rev[i] = a_mon[n - i];
            r_rev[i] = r_mon[n - 1u - i];
        }
        if (!poly_inv_series_char2_t(a_rev, n, n, inv_a, ws, fft_limit)) {
            return false;
        }
        if (!poly_mul_monomial_t(r_rev, n, inv_a, n, h_0, n, ws, fft_limit)) {
            return false;
        }
    }

    return bostan_ls_eval_rec(0u, h_0, tree, out_vals, ws, tbl, fft_limit);
}

template <typename T>
bool eval_multipoint_with_tree_general_t(const T* poly,
                                         size_t poly_len,
                                         const SubproductTree<T>& tree,
                                         T* out_vals,
                                         Workspace& ws) noexcept {
    // Preconditions (checked by eval_multipoint_with_tree_t): valid tree, n > 16,
    // capped/trimmed 16 < poly_len, out_vals does not shift-overlap tree.roots.
    const uint32_t n = tree.num_roots;
    const T* root_p = tree.root_poly();
    if (root_p[n] != T{1}) {
        return false;
    }
    const size_t pn = next_pow2_size(static_cast<size_t>(n));
    const size_t p_root = next_pow2_size(static_cast<size_t>(n) + 1u);
    if (pn == 0u || p_root == 0u || std::countr_zero(pn) > 32 || std::countr_zero(p_root) > 32) {
        return false;
    }

    const auto& tbl = gf16_log_exp_tables();

    // Fastpath: Pure Novel-Basis Shifted-Coset Adjoint Evaluator (GF16/GF32).
    // Finds any V_q-coset `sigma ^ V_q` disjoint from all `n` roots:
    //   - Initial remainder setup: direct copy/top-term fold for poly_len <= n + 1,
    //     or general `poly_rem_novel_t` for longer inputs.
    //   - Internal-node descent: 0 monomial conversions, 0 Newton reciprocals, half-size
    //     FFTs S_u = next_pow2(d_u), and root transform elision when sigma == 0.
    //   - Leaves (d <= 16): tiny local synthetic division + monomial_to_novel dot product.
    // Falls back seamlessly to Monomial Bostan-LS if all probed cosets are occupied or S_0 > kMaxFftSize.
    if constexpr (!std::is_same_v<T, uint8_t>) {
        if (pn <= FieldTraits<T>::kMaxFftSize && pn >= 2u) {
            const uint32_t S0 = static_cast<uint32_t>(pn);
            const uint32_t root_q = floor_log2(S0);
            constexpr uint32_t kFieldBits = std::is_same_v<T, uint16_t> ? 16u : 32u;
            const uint32_t shift_bits = kFieldBits - root_q;
            const uint32_t num_cosets = (shift_bits >= 10u) ? 1024u : (uint32_t{1u} << shift_bits);
            uint32_t empty_c = 0xFFFFFFFFu;
            if (num_cosets > 1u) {
                uint64_t used_bits[16]{};
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint32_t idx = std::is_same_v<T, uint16_t>
                        ? static_cast<uint32_t>(omega16_index(static_cast<uint16_t>(tree.roots[i])))
                        : omega32_index(static_cast<uint32_t>(tree.roots[i]));
                    const uint32_t c = idx >> root_q;
                    if (c < num_cosets) {
                        used_bits[c >> 6u] |= (uint64_t{1u} << (c & 63u));
                    }
                }
                for (uint32_t w = 0u; w < ((num_cosets + 63u) >> 6u); ++w) {
                    const uint64_t free_mask = ~used_bits[w];
                    if (free_mask != 0u) {
                        const uint32_t cand = (w << 6u) + static_cast<uint32_t>(std::countr_zero(free_mask));
                        if (cand < num_cosets) {
                            empty_c = cand;
                            break;
                        }
                    }
                }
            }
            if (empty_c != 0xFFFFFFFFu) {
                const T sigma = FieldTraits<T>::omega(empty_c << root_q);
                const T sq_sigma = FieldTraits<T>::eval_s(root_q, sigma);

                Workspace::Scope adj_scope(ws);
                T* work = ws.alloc<T>(S0);
                if (!work) {
                    return false;
                }
                // Step 1: Reduce poly mod A_0(x) into `work[0..n-1]` (novel basis), zero-pad to S0.
                if (poly_len <= n) {
                    std::memcpy(work, poly, poly_len * sizeof(T));
                    if (poly_len < S0) {
                        std::memset(work + poly_len, 0, (static_cast<size_t>(S0) - poly_len) * sizeof(T));
                    }
                } else if (poly_len == static_cast<size_t>(n) + 1u) {
                    const T c_top = poly[n];
                    if (c_top == T{1}) {
                        for (uint32_t i = 0u; i < n; ++i) {
                            work[i] = static_cast<T>(poly[i] ^ root_p[i]);
                        }
                    } else {
                        for (uint32_t i = 0u; i < n; ++i) {
                            work[i] = static_cast<T>(poly[i] ^ field_mul_with_tbl<T>(c_top, root_p[i], tbl));
                        }
                    }
                    if (n < S0) {
                        std::memset(work + n, 0, static_cast<size_t>(S0 - n) * sizeof(T));
                    }
                } else {
                    if (!poly_rem_novel_t(poly, poly_len, root_p, n, work, ws)) {
                        return false;
                    }
                    if (n < S0) {
                        std::memset(work + n, 0, static_cast<size_t>(S0 - n) * sizeof(T));
                    }
                }

                bool all_zero = true;
                for (uint32_t i = 0u; i < n; ++i) {
                    if (work[i] != T{0}) {
                        all_zero = false;
                        break;
                    }
                }
                if (all_zero) {
                    std::memset(out_vals, 0, static_cast<size_t>(n) * sizeof(T));
                    return true;
                }

                // Step 2: Compute work[z] = R(sigma ^ omega_z) / A_0(sigma ^ omega_z).
                {
                    Workspace::Scope inv_scope(ws);
                    T* a_eval = ws.alloc<T>(S0);
                    T* inv_a = ws.alloc<T>(S0);
                    if (!a_eval || !inv_a) {
                        return false;
                    }
                    fold_poly_to_coset_t(root_p, static_cast<size_t>(n) + 1u, root_q, sigma, a_eval);
                    lch_fft_scalar_t(a_eval, S0, sigma);
                    for (uint32_t z = 0u; z < S0; ++z) {
                        if (a_eval[z] == T{0}) {
                            return false;
                        }
                    }
                    if constexpr (std::is_same_v<T, uint16_t>) {
                        batch_inv_gf16(a_eval, inv_a, S0);
                    } else {
                        batch_inv_gf32(a_eval, inv_a, S0);
                    }
                    lch_fft_scalar_t(work, S0, sigma);
                    for (uint32_t z = 0u; z < S0; ++z) {
                        work[z] = field_mul_with_tbl<T>(work[z], inv_a[z], tbl);
                    }
                }

                // Step 3: Elide root F_{S0,0}^T * F_{S0,0}^{-T} when sigma == 0 & root is internal!
                const bool root_internal = (tree.left_child[0] != SubproductTree<T>::kNoChild);
                const bool elide_root = (sigma == T{0}) && root_internal;
                if (!elide_root) {
                    lch_ifft_scalar_t(work, S0, sigma);
                    scalar_reverse_t(work, S0);
                    scalar_sos_xor_t(work, root_q);
                }
                return scalar_adjoint_eval_rec(0u, work, S0, elide_root, root_q, sq_sigma,
                                               tree, out_vals, ws, tbl);
            }
        }
    }

    return eval_multipoint_with_tree_bostan_t(
        poly, poly_len, tree, out_vals, ws, FieldTraits<T>::kMaxFftSize);
}


template <typename T>
bool eval_multipoint_with_tree_t(const T* poly,
                                 size_t poly_len,
                                 const SubproductTree<T>& tree,
                                 T* out_vals,
                                 Workspace& ws) noexcept {
    if (tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !out_vals || (poly_len > 0u && !poly)) {
        return false;
    }
    if (tree.node_begin[0] != 0u || tree.node_end[0] != tree.num_roots) {
        return false;
    }
    // Every novel-basis term X_bar_i with i >= |GF(2^b)| contains a vanishing factor
    // s_b(x) == 0 everywhere on GF(2^b), so capping at field cardinality is exact for evaluation.
    constexpr uint64_t kFieldCard = field_cardinality<T>();
    if (static_cast<uint64_t>(poly_len) > kFieldCard) {
        poly_len = static_cast<size_t>(kFieldCard);
    }
    // O(min(poly_len, |GF(2^b)|)) trailing-zero trimming scan (paid even for an L == 1 result).
    while (poly_len > 0u && poly[poly_len - 1u] == 0u) {
        --poly_len;
    }
    if (poly_len == 0u) {
        std::memset(out_vals, 0, static_cast<size_t>(tree.num_roots) * sizeof(T));
        return true;
    }

    const uint32_t n = tree.num_roots;

    // Direct fastpath for small point counts or tiny polynomials (overlap-safe for out_vals
    // aliasing or overlapping poly and/or tree.roots).
    if (n <= 16u || poly_len <= 16u) {
        if (poly_len <= 16u) {
            T poly_buf[16]{};
            std::memcpy(poly_buf, poly, poly_len * sizeof(T));
            const bool backward = std::less<const T*>{}(tree.roots, out_vals) &&
                                  std::less<const T*>{}(out_vals, tree.roots + n);
            if (backward) {
                for (uint32_t i = n; i-- > 0u;) {
                    out_vals[i] = eval_novel_single_t(poly_buf, poly_len, tree.roots[i]);
                }
            } else {
                for (uint32_t i = 0u; i < n; ++i) {
                    out_vals[i] = eval_novel_single_t(poly_buf, poly_len, tree.roots[i]);
                }
            }
        } else {
            T tmp_vals[16]{};
            for (uint32_t i = 0u; i < n; ++i) {
                tmp_vals[i] = eval_novel_single_t(poly, poly_len, tree.roots[i]);
            }
            std::memcpy(out_vals, tmp_vals, static_cast<size_t>(n) * sizeof(T));
        }
        return true;
    }

    // For GF(2^8) with large evaluation counts: one 256-pt LCH-FFT evaluates ALL of GF(2^8)!
    if constexpr (std::is_same_v<T, uint8_t>) {
        if (n >= 32u) {
            uint8_t evals[256];
            fold_poly_to_coset_t(poly, poly_len, 8u, uint8_t{0u}, evals);
            lch_fft_scalar_t(evals, 256u, uint8_t{0u});
            const bool backward = std::less<const uint8_t*>{}(tree.roots, out_vals) &&
                                  std::less<const uint8_t*>{}(out_vals, tree.roots + n);
            if (backward) {
                for (uint32_t i = n; i-- > 0u;) {
                    out_vals[i] = evals[omega8_index(tree.roots[i])];
                }
            } else {
                for (uint32_t i = 0u; i < n; ++i) {
                    out_vals[i] = evals[omega8_index(tree.roots[i])];
                }
            }
            return true;
        }
    }

    // For GF(2^16) with >= 4096 roots: one 65536-pt LCH-FFT evaluates ALL of GF(2^16)!
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (n >= 4096u) {
            Workspace::Scope fft16_scope(ws);
            uint16_t* evals = ws.alloc<uint16_t>(65536u);
            if (evals != nullptr) {
                fold_poly_to_coset_t(poly, poly_len, 16u, uint16_t{0u}, evals);
                lch_fft_scalar_t(evals, 65536u, uint16_t{0u});
                const bool backward = std::less<const uint16_t*>{}(tree.roots, out_vals) &&
                                      std::less<const uint16_t*>{}(out_vals, tree.roots + n);
                if (backward) {
                    for (uint32_t i = n; i-- > 0u;) {
                        out_vals[i] = evals[omega16_index(tree.roots[i])];
                    }
                } else {
                    for (uint32_t i = 0u; i < n; ++i) {
                        out_vals[i] = evals[omega16_index(tree.roots[i])];
                    }
                }
                return true;
            }
        }
    }

    // General path: every input (poly, roots) is fully consumed before outputs at other
    // indices are written, except tree.roots, which leaves read per-index during recursion.
    // Exact aliasing (out == roots) is safe; shifted overlap is staged through `ws`.
    const bool roots_overlap = std::less<const T*>{}(out_vals, tree.roots + n) &&
                               std::less<const T*>{}(tree.roots, out_vals + n);
    if (roots_overlap && out_vals != tree.roots) {
        Workspace::Scope stage_scope(ws);
        T* staged = ws.alloc<T>(n);
        if (!staged) {
            return false;
        }
        if (!eval_multipoint_with_tree_general_t(poly, poly_len, tree, staged, ws)) {
            return false;
        }
        std::memmove(out_vals, staged, static_cast<size_t>(n) * sizeof(T));
        return true;
    }
    return eval_multipoint_with_tree_general_t(poly, poly_len, tree, out_vals, ws);
}

template <typename T>
bool eval_multipoint_t(const T* poly,
                       size_t poly_len,
                       const T* eval_elems,
                       uint32_t num_evals,
                       T* out_vals,
                       Workspace& ws) noexcept {
    if (num_evals == 0u) {
        return true;
    }
    if (!eval_elems || !out_vals || (poly_len > 0u && !poly)) {
        return false;
    }
    constexpr uint64_t kFieldCard = field_cardinality<T>();
    if (static_cast<uint64_t>(poly_len) > kFieldCard) {
        poly_len = static_cast<size_t>(kFieldCard);
    }
    while (poly_len > 0u && poly[poly_len - 1u] == 0u) {
        --poly_len;
    }
    if (poly_len == 0u) {
        std::memset(out_vals, 0, static_cast<size_t>(num_evals) * sizeof(T));
        return true;
    }
    if (num_evals <= 24u || poly_len <= 24u) {
        if (poly_len <= 24u) {
            T poly_buf[24]{};
            std::memcpy(poly_buf, poly, poly_len * sizeof(T));
            const bool backward = std::less<const T*>{}(eval_elems, out_vals) &&
                                  std::less<const T*>{}(out_vals, eval_elems + num_evals);
            if (backward) {
                for (uint32_t i = num_evals; i-- > 0u;) {
                    out_vals[i] = eval_novel_single_t(poly_buf, poly_len, eval_elems[i]);
                }
            } else {
                for (uint32_t i = 0u; i < num_evals; ++i) {
                    out_vals[i] = eval_novel_single_t(poly_buf, poly_len, eval_elems[i]);
                }
            }
        } else {
            T tmp_vals[24]{};
            for (uint32_t i = 0u; i < num_evals; ++i) {
                tmp_vals[i] = eval_novel_single_t(poly, poly_len, eval_elems[i]);
            }
            std::memcpy(out_vals, tmp_vals, static_cast<size_t>(num_evals) * sizeof(T));
        }
        return true;
    }
    if constexpr (std::is_same_v<T, uint8_t>) {
        uint8_t evals[256];
        fold_poly_to_coset_t(poly, poly_len, 8u, uint8_t{0u}, evals);
        lch_fft_scalar_t(evals, 256u, uint8_t{0u});
        const bool backward = std::less<const uint8_t*>{}(eval_elems, out_vals) &&
                              std::less<const uint8_t*>{}(out_vals, eval_elems + num_evals);
        if (backward) {
            for (uint32_t i = num_evals; i-- > 0u;) {
                out_vals[i] = evals[omega8_index(eval_elems[i])];
            }
        } else {
            for (uint32_t i = 0u; i < num_evals; ++i) {
                out_vals[i] = evals[omega8_index(eval_elems[i])];
            }
        }
        return true;
    }
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (num_evals >= 4096u) {
            Workspace::Scope fft16_scope(ws);
            uint16_t* evals = ws.alloc<uint16_t>(65536u);
            if (evals != nullptr) {
                fold_poly_to_coset_t(poly, poly_len, 16u, uint16_t{0u}, evals);
                lch_fft_scalar_t(evals, 65536u, uint16_t{0u});
                const bool backward = std::less<const uint16_t*>{}(eval_elems, out_vals) &&
                                      std::less<const uint16_t*>{}(out_vals, eval_elems + num_evals);
                if (backward) {
                    for (uint32_t i = num_evals; i-- > 0u;) {
                        out_vals[i] = evals[omega16_index(eval_elems[i])];
                    }
                } else {
                    for (uint32_t i = 0u; i < num_evals; ++i) {
                        out_vals[i] = evals[omega16_index(eval_elems[i])];
                    }
                }
                return true;
            }
        }
    }
    Workspace::Scope scope(ws);
    SubproductTree<T> tree{};
    if (!build_subproduct_tree_impl(eval_elems, num_evals, kDefaultTreeLeafMax, tree, ws)) {
        return false;
    }
    return eval_multipoint_with_tree_t(poly, poly_len, tree, out_vals, ws);
}

template <typename T>
bool eval_derivative_at_roots_t(const SubproductTree<T>& tree,
                                T* out_deriv_vals,
                                Workspace& ws) noexcept {
    if (tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !out_deriv_vals) {
        return false;
    }
    if (tree.num_roots == 1u) {
        out_deriv_vals[0] = T{1};
        return true;
    }
    Workspace::Scope scope(ws);
    const size_t len = tree.root_poly_len();
    T* dpoly = ws.alloc<T>(len);
    if (!dpoly) {
        return false;
    }
    std::memcpy(dpoly, tree.root_poly(), len * sizeof(T));
    deriv_novel_scalar_t(dpoly, len);
    // Formal derivative of degree-k poly has degree <= k - 1 (dpoly[k] == 0).
    return eval_multipoint_with_tree_t(dpoly, static_cast<size_t>(tree.num_roots), tree, out_deriv_vals, ws);
}

// ============================================================================
// 4. Regime C: Frequency-Cached Payload Subproduct Tree & Slab Merge
// ============================================================================

template <typename T>
bool validate_balanced_subproduct_tree_rec(const SubproductTree<T>& tree,
                                           uint32_t u,
                                           uint32_t expected_lo,
                                           uint32_t expected_hi,
                                           uint32_t& visited_nodes,
                                           size_t& total_freq_elems,
                                           size_t& total_leaf_mat_elems,
                                           bool& has_multi_leaf) noexcept {
    if (u >= tree.num_nodes || visited_nodes >= tree.num_nodes) {
        return false;
    }
    ++visited_nodes;
    if (tree.node_begin[u] != expected_lo || tree.node_end[u] != expected_hi) {
        return false;
    }
    const uint32_t deg = expected_hi - expected_lo;
    const uint32_t lc = tree.left_child[u];
    const uint32_t rc = tree.right_child[u];
    if (lc == SubproductTree<T>::kNoChild || rc == SubproductTree<T>::kNoChild) {
        if (lc != SubproductTree<T>::kNoChild || rc != SubproductTree<T>::kNoChild) {
            return false;
        }
        if (deg > SparsePayloadTree<T>::kMaxLeaf) {
            return false;
        }
        if (tree.num_roots > 0u && deg == 0u) {
            return false;
        }
        if (deg >= 2u) {
            has_multi_leaf = true;
            const size_t mat_elems = static_cast<size_t>(deg - 1u) * static_cast<size_t>(deg);
            if (mat_elems > std::numeric_limits<size_t>::max() - total_leaf_mat_elems) {
                return false;
            }
            total_leaf_mat_elems += mat_elems;
        }
        return true;
    }
    if (deg <= 1u || lc == rc) {
        return false;
    }
    const uint32_t S = next_pow2(deg);
    if (S == 0u || S > FieldTraits<T>::kMaxFftSize ||
        static_cast<size_t>(S) > (std::numeric_limits<size_t>::max() - total_freq_elems) / 2u) {
        return false;
    }
    total_freq_elems += static_cast<size_t>(S) * 2u;

    const uint32_t mid = expected_lo + (deg >> 1u);
    return validate_balanced_subproduct_tree_rec(
               tree, lc, expected_lo, mid, visited_nodes,
               total_freq_elems, total_leaf_mat_elems, has_multi_leaf) &&
           validate_balanced_subproduct_tree_rec(
               tree, rc, mid, expected_hi, visited_nodes,
               total_freq_elems, total_leaf_mat_elems, has_multi_leaf);
}

template <typename T>
bool build_sparse_payload_tree_from_tree_t(const SubproductTree<T>& src_tree_in,
                                           SparsePayloadTree<T>& out_tree,
                                           Workspace& ws) noexcept {
    // Copy descriptor by value BEFORE clearing `out_tree` (safe if `&src_tree_in == &out_tree.scalar_tree`).
    const SubproductTree<T> src_tree = src_tree_in;
    out_tree = SparsePayloadTree<T>{};
    if (!src_tree.valid()) {
        return false;
    }
    const uint32_t num_nodes = src_tree.num_nodes;
    uint32_t visited_nodes = 0u;
    size_t total_freq_elems = 0u;
    size_t total_leaf_mat_elems = 0u;
    bool has_multi_leaf = false;
    if (!validate_balanced_subproduct_tree_rec(
            src_tree, 0u, 0u, src_tree.num_roots, visited_nodes,
            total_freq_elems, total_leaf_mat_elems, has_multi_leaf) ||
        visited_nodes != num_nodes) {
        return false;
    }

    if (src_tree.num_roots <= 1u) {
        out_tree.scalar_tree = src_tree;
        return true;
    }

    const Workspace::Mark start_mark = ws.mark();
    out_tree.scalar_tree = src_tree;
    out_tree.has_multi_leaf = has_multi_leaf;
    out_tree.freq_pool_elems = total_freq_elems;
    out_tree.leaf_mat_pool_elems = total_leaf_mat_elems;
    out_tree.leaf_mat_offset = ws.alloc<size_t>(num_nodes);
    if (!out_tree.leaf_mat_offset) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<T>{};
        return false;
    }

    if (total_freq_elems > 0u) {
        out_tree.freq_left_offset = ws.alloc<size_t>(num_nodes);
        out_tree.freq_right_offset = ws.alloc<size_t>(num_nodes);
        out_tree.node_fft_size = ws.alloc<uint32_t>(num_nodes);
        out_tree.freq_pool = ws.alloc<T>(total_freq_elems);
        if (!out_tree.freq_left_offset || !out_tree.freq_right_offset ||
            !out_tree.node_fft_size || !out_tree.freq_pool) {
            ws.rewind(start_mark);
            out_tree = SparsePayloadTree<T>{};
            return false;
        }
    }

    if (total_leaf_mat_elems > 0u) {
        out_tree.leaf_mat_pool = ws.alloc<T>(total_leaf_mat_elems);
        if (!out_tree.leaf_mat_pool) {
            ws.rewind(start_mark);
            out_tree = SparsePayloadTree<T>{};
            return false;
        }
    }

    size_t next_freq_off = 0u;
    size_t next_leaf_off = 0u;
    T other[SparsePayloadTree<T>::kMaxLeaf]{};
    T poly_k[SparsePayloadTree<T>::kMaxLeaf]{};

    for (uint32_t u = 0u; u < num_nodes; ++u) {
        out_tree.leaf_mat_offset[u] = 0u;
        if (src_tree.left_child[u] == SubproductTree<T>::kNoChild) {
            if (total_freq_elems > 0u) {
                out_tree.node_fft_size[u] = 0u;
                out_tree.freq_left_offset[u] = 0u;
                out_tree.freq_right_offset[u] = 0u;
            }
            const uint32_t lo = src_tree.node_begin[u];
            const uint32_t d = src_tree.node_deg(u);
            if (d >= 2u) {
                out_tree.leaf_mat_offset[u] = next_leaf_off;
                T* mat = out_tree.leaf_mat_pool + next_leaf_off;
                next_leaf_off += static_cast<size_t>(d - 1u) * static_cast<size_t>(d);
                for (uint32_t k = 0u; k < d; ++k) {
                    uint32_t p = 0u;
                    for (uint32_t i = 0u; i < d; ++i) {
                        if (i != k) {
                            other[p++] = src_tree.roots[lo + i];
                        }
                    }
                    build_small_monic_novel_t(other, d - 1u, poly_k);
                    // poly_k[d - 1] == 1 (monic); store rows j = 0 .. d - 2 row-major.
                    for (uint32_t j = 0u; j + 1u < d; ++j) {
                        mat[static_cast<size_t>(j) * d + k] = poly_k[j];
                    }
                }
            }
            continue;
        }

        const uint32_t S = next_pow2(src_tree.node_deg(u));
        out_tree.node_fft_size[u] = S;
        out_tree.freq_left_offset[u] = next_freq_off;
        T* fl = out_tree.freq_pool + next_freq_off;
        next_freq_off += S;
        out_tree.freq_right_offset[u] = next_freq_off;
        T* fr = out_tree.freq_pool + next_freq_off;
        next_freq_off += S;

        const uint32_t lc = src_tree.left_child[u];
        const uint32_t rc = src_tree.right_child[u];
        const uint32_t deg_l = src_tree.node_deg(lc);
        const uint32_t deg_r = src_tree.node_deg(rc);

        std::memcpy(fl, src_tree.node_poly(lc), static_cast<size_t>(deg_l + 1u) * sizeof(T));
        if (deg_l + 1u < S) {
            std::memset(fl + deg_l + 1u, 0, static_cast<size_t>(S - (deg_l + 1u)) * sizeof(T));
        }
        std::memcpy(fr, src_tree.node_poly(rc), static_cast<size_t>(deg_r + 1u) * sizeof(T));
        if (deg_r + 1u < S) {
            std::memset(fr + deg_r + 1u, 0, static_cast<size_t>(S - (deg_r + 1u)) * sizeof(T));
        }
        lch_fft_scalar_t(fl, S, T{0});
        lch_fft_scalar_t(fr, S, T{0});
    }
    return true;
}

template <typename T>
bool build_sparse_payload_tree_t(const uint32_t* repair_coords,
                                 uint32_t k_s,
                                 SparsePayloadTree<T>& out_tree,
                                 Workspace& ws) noexcept {
    out_tree = SparsePayloadTree<T>{};
    if (k_s == 0u) {
        return build_subproduct_tree_coords_impl<T>(nullptr, 0u, SparsePayloadTree<T>::kMaxLeaf,
                                                    out_tree.scalar_tree, ws);
    }

    const Workspace::Mark start_mark = ws.mark();
    SubproductTree<T> sub_tree{};
    if (!build_subproduct_tree_coords_impl<T>(repair_coords, k_s, SparsePayloadTree<T>::kMaxLeaf,
                                              sub_tree, ws) ||
        !build_sparse_payload_tree_from_tree_t(sub_tree, out_tree, ws)) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<T>{};
        return false;
    }
    return true;
}

// Scalar fallback payload ops (used only when caller passes kt == nullptr).
void fallback_scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        if (dst != src) std::memcpy(dst, src, nbytes);
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        dst[i] = gf8_mul(src[i], c);
    }
}

void fallback_mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (c == 0u) return;
    if (c == 1u) {
        for (size_t i = 0u; i < nbytes; ++i) dst[i] ^= src[i];
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        dst[i] ^= gf8_mul(src[i], c);
    }
}

void fallback_scale_gf16(uint8_t* d0, uint8_t* d1,
                         const uint8_t* s0, const uint8_t* s1,
                         uint16_t c, size_t nbytes) noexcept {
    if (c == 0u) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        return;
    }
    if (c == 1u) {
        if (d0 != s0) std::memcpy(d0, s0, nbytes);
        if (d1 != s1) std::memcpy(d1, s1, nbytes);
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint16_t v = gf16_mul_log(gf16_pack(s0[i], s1[i]), c);
        d0[i] = gf16_lo(v);
        d1[i] = gf16_hi(v);
    }
}

void fallback_mul_add_gf16(uint8_t* d0, uint8_t* d1,
                           const uint8_t* s0, const uint8_t* s1,
                           uint16_t c, size_t nbytes) noexcept {
    if (c == 0u) return;
    if (c == 1u) {
        for (size_t i = 0u; i < nbytes; ++i) {
            d0[i] ^= s0[i];
            d1[i] ^= s1[i];
        }
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint16_t v = gf16_mul_log(gf16_pack(s0[i], s1[i]), c);
        d0[i] ^= gf16_lo(v);
        d1[i] ^= gf16_hi(v);
    }
}

void fallback_scale_gf32(uint8_t* const d[4], const uint8_t* const s[4],
                         uint32_t c, size_t nbytes) noexcept {
    if (c == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (d[q] != s[q]) std::memcpy(d[q], s[q], nbytes);
        }
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t v = gf32_mul(gf32_pack4(s[0][i], s[1][i], s[2][i], s[3][i]), c);
        d[0][i] = gf32_byte(v, 0u);
        d[1][i] = gf32_byte(v, 1u);
        d[2][i] = gf32_byte(v, 2u);
        d[3][i] = gf32_byte(v, 3u);
    }
}

void fallback_mul_add_gf32(uint8_t* const d[4], const uint8_t* const s[4],
                           uint32_t c, size_t nbytes) noexcept {
    if (c == 0u) return;
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (size_t i = 0u; i < nbytes; ++i) d[q][i] ^= s[q][i];
        }
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t v = gf32_mul(gf32_pack4(s[0][i], s[1][i], s[2][i], s[3][i]), c);
        d[0][i] ^= gf32_byte(v, 0u);
        d[1][i] ^= gf32_byte(v, 1u);
        d[2][i] ^= gf32_byte(v, 2u);
        d[3][i] ^= gf32_byte(v, 3u);
    }
}

void fallback_fft_slab_gf8(uint8_t* p0, size_t row_stride, uint32_t log_n, size_t nbytes, bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint8_t tw = 0u;
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint8_t>(tw ^ static_cast<uint8_t>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                uint8_t* rx = p0 + static_cast<size_t>(g * step + i) * row_stride;
                uint8_t* ry = rx + static_cast<size_t>(half) * row_stride;
                if (!inverse) {
                    fallback_mul_add_gf8(rx, ry, tw, nbytes);
                    for (size_t b = 0u; b < nbytes; ++b) ry[b] ^= rx[b];
                } else {
                    for (size_t b = 0u; b < nbytes; ++b) ry[b] ^= rx[b];
                    fallback_mul_add_gf8(rx, ry, tw, nbytes);
                }
            }
        }
    };
    if (!inverse) {
        for (uint32_t r = log_n; r > 0u; --r) run_stage(r - 1u);
    } else {
        for (uint32_t st = 0u; st < log_n; ++st) run_stage(st);
    }
}

void fallback_fft_slab_gf16(kernels::PlaneSlab slab, uint32_t log_n, size_t nbytes, bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint16_t tw = 0u;
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(tw ^ static_cast<uint16_t>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t off_x = static_cast<size_t>(g * step + i) * slab.row_stride;
                const size_t off_y = off_x + static_cast<size_t>(half) * slab.row_stride;
                uint8_t* x0 = slab.p[0] + off_x;
                uint8_t* x1 = slab.p[1] + off_x;
                uint8_t* y0 = slab.p[0] + off_y;
                uint8_t* y1 = slab.p[1] + off_y;
                if (!inverse) {
                    fallback_mul_add_gf16(x0, x1, y0, y1, tw, nbytes);
                    for (size_t b = 0u; b < nbytes; ++b) { y0[b] ^= x0[b]; y1[b] ^= x1[b]; }
                } else {
                    for (size_t b = 0u; b < nbytes; ++b) { y0[b] ^= x0[b]; y1[b] ^= x1[b]; }
                    fallback_mul_add_gf16(x0, x1, y0, y1, tw, nbytes);
                }
            }
        }
    };
    if (!inverse) {
        for (uint32_t r = log_n; r > 0u; --r) run_stage(r - 1u);
    } else {
        for (uint32_t st = 0u; st < log_n; ++st) run_stage(st);
    }
}

void fallback_fft_slab_gf32(kernels::PlaneSlab slab, uint32_t log_n, size_t nbytes, bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint32_t tw = 0u;
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t off_x = static_cast<size_t>(g * step + i) * slab.row_stride;
                const size_t off_y = off_x + static_cast<size_t>(half) * slab.row_stride;
                uint8_t* x[4] = {slab.p[0] + off_x, slab.p[1] + off_x, slab.p[2] + off_x, slab.p[3] + off_x};
                uint8_t* y[4] = {slab.p[0] + off_y, slab.p[1] + off_y, slab.p[2] + off_y, slab.p[3] + off_y};
                if (!inverse) {
                    fallback_mul_add_gf32(x, y, tw, nbytes);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        for (size_t b = 0u; b < nbytes; ++b) y[q][b] ^= x[q][b];
                    }
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        for (size_t b = 0u; b < nbytes; ++b) y[q][b] ^= x[q][b];
                    }
                    fallback_mul_add_gf32(x, y, tw, nbytes);
                }
            }
        }
    };
    if (!inverse) {
        for (uint32_t r = log_n; r > 0u; --r) run_stage(r - 1u);
    } else {
        for (uint32_t st = 0u; st < log_n; ++st) run_stage(st);
    }
}

bool merge_sparse_rec_gf8(uint32_t u,
                          const SparsePayloadTree<uint8_t>& tree,
                          const uint8_t* const* weighted_rows,
                          uint8_t* dst_p0,
                          size_t dst_stride,
                          uint32_t dst_row_cap,
                          size_t src_byte_begin,
                          size_t nbytes,
                          Workspace& scratch_ws,
                          const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    if (u >= st.num_nodes) {
        return false;
    }
    const uint32_t lo = st.node_begin[u];
    const uint32_t hi = st.node_end[u];
    if (hi <= lo || hi > st.num_roots) {
        return false;
    }
    const uint32_t count = hi - lo;
    if (dst_row_cap != 0u && dst_row_cap < count) {
        return false;
    }
    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    if (lc == SubproductTree<uint8_t>::kNoChild) {
        if (rc != SubproductTree<uint8_t>::kNoChild || count > SparsePayloadTree<uint8_t>::kMaxLeaf) {
            return false;
        }
        if (count == 1u) {
            std::memcpy(dst_p0, weighted_rows[lo] + src_byte_begin, nbytes);
            return true;
        }
        if (!tree.leaf_mat_offset || !tree.leaf_mat_pool) {
            return false;
        }
        const uint8_t* mat = tree.checked_leaf_mat(u, count);
        if (mat == nullptr) {
            return false;
        }
        const uint8_t* src_ptrs[SparsePayloadTree<uint8_t>::kMaxLeaf]{};
        for (uint32_t k = 0u; k < count; ++k) {
            src_ptrs[k] = weighted_rows[lo + k] + src_byte_begin;
        }
        if (kt != nullptr) {
            uint8_t* dst_ptrs[SparsePayloadTree<uint8_t>::kMaxLeaf]{};
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                dst_ptrs[j] = dst_p0 + static_cast<size_t>(j) * dst_stride;
            }
            kt->matmul_gf8(dst_ptrs, count - 1u, src_ptrs, count, mat, 0u, nbytes, false);
            uint8_t* top_dst = dst_p0 + static_cast<size_t>(count - 1u) * dst_stride;
            std::memcpy(top_dst, src_ptrs[0], nbytes);
            for (uint32_t k = 1u; k < count; ++k) {
                kt->xor_buf(top_dst, src_ptrs[k], nbytes);
            }
        } else {
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                uint8_t* dj = dst_p0 + static_cast<size_t>(j) * dst_stride;
                fallback_scale_gf8(dj, src_ptrs[0], mat[static_cast<size_t>(j) * count], nbytes);
                for (uint32_t k = 1u; k < count; ++k) {
                    fallback_mul_add_gf8(dj, src_ptrs[k], mat[static_cast<size_t>(j) * count + k], nbytes);
                }
            }
            uint8_t* top_dst = dst_p0 + static_cast<size_t>(count - 1u) * dst_stride;
            std::memcpy(top_dst, src_ptrs[0], nbytes);
            for (uint32_t k = 1u; k < count; ++k) {
                for (size_t b = 0u; b < nbytes; ++b) {
                    top_dst[b] ^= src_ptrs[k][b];
                }
            }
        }
        return true;
    }

    if (rc == SubproductTree<uint8_t>::kNoChild || lc >= st.num_nodes || rc >= st.num_nodes || lc == rc) {
        return false;
    }
    const uint32_t mid = st.node_end[lc];
    // Exact builder midpoint (lo + floor(count / 2)) keeps cached leaf matrices / FFT sizes consistent.
    if (st.node_begin[lc] != lo || st.node_begin[rc] != mid || st.node_end[rc] != hi ||
        !(lo < mid && mid < hi) || mid != lo + (count >> 1u)) {
        return false;
    }
    if (!tree.node_fft_size || !tree.freq_left_offset || !tree.freq_right_offset || !tree.freq_pool) {
        return false;
    }
    const uint32_t deg_l = mid - lo;
    const uint32_t deg_r = hi - mid;
    const uint32_t S = tree.node_fft_size[u];
    if (S < 2u || S > FieldTraits<uint8_t>::kMaxFftSize || S != next_pow2(count)) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);
    const size_t local_stride = align_up(nbytes, kWorkspaceAlignment);
    if (local_stride == 0u || static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;
    const bool reuse_dst = (dst_row_cap >= S && dst_stride == local_stride);

    Workspace::Scope scope(scratch_ws);
    uint8_t* buf_l = reuse_dst ? dst_p0 : scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* buf_r = scratch_ws.alloc<uint8_t>(plane_bytes);
    if (!buf_l || !buf_r) {
        return false;
    }

    if (!merge_sparse_rec_gf8(lc, tree, weighted_rows, buf_l, local_stride, S,
                              src_byte_begin, nbytes, scratch_ws, kt) ||
        !merge_sparse_rec_gf8(rc, tree, weighted_rows, buf_r, local_stride, S,
                              src_byte_begin, nbytes, scratch_ws, kt)) {
        return false;
    }

    for (uint32_t r = deg_l; r < S; ++r) {
        std::memset(buf_l + static_cast<size_t>(r) * local_stride, 0, nbytes);
    }
    for (uint32_t r = deg_r; r < S; ++r) {
        std::memset(buf_r + static_cast<size_t>(r) * local_stride, 0, nbytes);
    }

    if (kt != nullptr) {
        kt->fft_gf8(buf_l, local_stride, log_s, uint8_t{0u}, 0u, nbytes);
        kt->fft_gf8(buf_r, local_stride, log_s, uint8_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf8(buf_l, local_stride, log_s, nbytes, false);
        fallback_fft_slab_gf8(buf_r, local_stride, log_s, nbytes, false);
    }

    const uint8_t* fl = tree.checked_freq(tree.freq_left_offset[u], S);
    const uint8_t* fr = tree.checked_freq(tree.freq_right_offset[u], S);
    if (fl == nullptr || fr == nullptr) {
        return false;
    }
    for (uint32_t f = 0u; f < S; ++f) {
        uint8_t* rl = buf_l + static_cast<size_t>(f) * local_stride;
        const uint8_t* rr = buf_r + static_cast<size_t>(f) * local_stride;
        if (kt != nullptr) {
            kt->scale_gf8(rl, rl, fr[f], nbytes);
            kt->mul_add_gf8(rl, rr, fl[f], nbytes);
        } else {
            fallback_scale_gf8(rl, rl, fr[f], nbytes);
            fallback_mul_add_gf8(rl, rr, fl[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf8(buf_l, local_stride, log_s, uint8_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf8(buf_l, local_stride, log_s, nbytes, true);
    }

    if (!reuse_dst) {
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst_p0 + static_cast<size_t>(r) * dst_stride,
                        buf_l + static_cast<size_t>(r) * local_stride, nbytes);
        }
    }
    return true;
}

bool merge_sparse_rec_gf16(uint32_t u,
                           const SparsePayloadTree<uint16_t>& tree,
                           kernels::ConstPlaneRows weighted_rows,
                           kernels::PlaneSlab dst_slab,
                           uint32_t dst_row_cap,
                           size_t src_byte_begin,
                           size_t nbytes,
                           Workspace& scratch_ws,
                           const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    if (u >= st.num_nodes) {
        return false;
    }
    const uint32_t lo = st.node_begin[u];
    const uint32_t hi = st.node_end[u];
    if (hi <= lo || hi > st.num_roots) {
        return false;
    }
    const uint32_t count = hi - lo;
    if (dst_row_cap != 0u && dst_row_cap < count) {
        return false;
    }
    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    if (lc == SubproductTree<uint16_t>::kNoChild) {
        if (rc != SubproductTree<uint16_t>::kNoChild || count > SparsePayloadTree<uint16_t>::kMaxLeaf) {
            return false;
        }
        if (count == 1u) {
            std::memcpy(dst_slab.p[0], kernels::plane_row_ptr(weighted_rows, 0u, lo) + src_byte_begin, nbytes);
            std::memcpy(dst_slab.p[1], kernels::plane_row_ptr(weighted_rows, 1u, lo) + src_byte_begin, nbytes);
            return true;
        }
        if (!tree.leaf_mat_offset || !tree.leaf_mat_pool) {
            return false;
        }
        const uint16_t* mat = tree.checked_leaf_mat(u, count);
        if (mat == nullptr) {
            return false;
        }
        const uint8_t* src0[SparsePayloadTree<uint16_t>::kMaxLeaf]{};
        const uint8_t* src1[SparsePayloadTree<uint16_t>::kMaxLeaf]{};
        for (uint32_t k = 0u; k < count; ++k) {
            src0[k] = kernels::plane_row_ptr(weighted_rows, 0u, lo + k) + src_byte_begin;
            src1[k] = kernels::plane_row_ptr(weighted_rows, 1u, lo + k) + src_byte_begin;
        }
        if (kt != nullptr) {
            uint8_t* dst0[SparsePayloadTree<uint16_t>::kMaxLeaf]{};
            uint8_t* dst1[SparsePayloadTree<uint16_t>::kMaxLeaf]{};
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                dst0[j] = dst_slab.p[0] + static_cast<size_t>(j) * dst_slab.row_stride;
                dst1[j] = dst_slab.p[1] + static_cast<size_t>(j) * dst_slab.row_stride;
            }
            kt->matmul_gf16(kernels::make_plane_rows2(dst0, dst1), count - 1u,
                            kernels::make_const_plane_rows2(src0, src1), count,
                            mat, 0u, nbytes, false);
            uint8_t* top0 = dst_slab.p[0] + static_cast<size_t>(count - 1u) * dst_slab.row_stride;
            uint8_t* top1 = dst_slab.p[1] + static_cast<size_t>(count - 1u) * dst_slab.row_stride;
            std::memcpy(top0, src0[0], nbytes);
            std::memcpy(top1, src1[0], nbytes);
            for (uint32_t k = 1u; k < count; ++k) {
                kt->xor_buf(top0, src0[k], nbytes);
                kt->xor_buf(top1, src1[k], nbytes);
            }
        } else {
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                uint8_t* d0 = dst_slab.p[0] + static_cast<size_t>(j) * dst_slab.row_stride;
                uint8_t* d1 = dst_slab.p[1] + static_cast<size_t>(j) * dst_slab.row_stride;
                fallback_scale_gf16(d0, d1, src0[0], src1[0], mat[static_cast<size_t>(j) * count], nbytes);
                for (uint32_t k = 1u; k < count; ++k) {
                    fallback_mul_add_gf16(d0, d1, src0[k], src1[k],
                                          mat[static_cast<size_t>(j) * count + k], nbytes);
                }
            }
            uint8_t* top0 = dst_slab.p[0] + static_cast<size_t>(count - 1u) * dst_slab.row_stride;
            uint8_t* top1 = dst_slab.p[1] + static_cast<size_t>(count - 1u) * dst_slab.row_stride;
            std::memcpy(top0, src0[0], nbytes);
            std::memcpy(top1, src1[0], nbytes);
            for (uint32_t k = 1u; k < count; ++k) {
                for (size_t b = 0u; b < nbytes; ++b) {
                    top0[b] ^= src0[k][b];
                    top1[b] ^= src1[k][b];
                }
            }
        }
        return true;
    }

    if (rc == SubproductTree<uint16_t>::kNoChild || lc >= st.num_nodes || rc >= st.num_nodes || lc == rc) {
        return false;
    }
    const uint32_t mid = st.node_end[lc];
    // Exact builder midpoint (lo + floor(count / 2)) keeps cached leaf matrices / FFT sizes consistent.
    if (st.node_begin[lc] != lo || st.node_begin[rc] != mid || st.node_end[rc] != hi ||
        !(lo < mid && mid < hi) || mid != lo + (count >> 1u)) {
        return false;
    }
    if (!tree.node_fft_size || !tree.freq_left_offset || !tree.freq_right_offset || !tree.freq_pool) {
        return false;
    }
    const uint32_t deg_l = mid - lo;
    const uint32_t deg_r = hi - mid;
    const uint32_t S = tree.node_fft_size[u];
    if (S < 2u || S > FieldTraits<uint16_t>::kMaxFftSize || S != next_pow2(count)) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);
    const size_t local_stride = align_up(nbytes, kWorkspaceAlignment);
    if (local_stride == 0u || static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;
    const bool reuse_dst = (dst_row_cap >= S && dst_slab.row_stride == local_stride);

    Workspace::Scope scope(scratch_ws);
    uint8_t* l0 = reuse_dst ? dst_slab.p[0] : scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* l1 = reuse_dst ? dst_slab.p[1] : scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* r0 = scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* r1 = scratch_ws.alloc<uint8_t>(plane_bytes);
    if (!l0 || !l1 || !r0 || !r1) {
        return false;
    }
    const kernels::PlaneSlab slab_l = kernels::make_slab2(l0, l1, local_stride);
    const kernels::PlaneSlab slab_r = kernels::make_slab2(r0, r1, local_stride);

    if (!merge_sparse_rec_gf16(lc, tree, weighted_rows, slab_l, S, src_byte_begin, nbytes, scratch_ws, kt) ||
        !merge_sparse_rec_gf16(rc, tree, weighted_rows, slab_r, S, src_byte_begin, nbytes, scratch_ws, kt)) {
        return false;
    }

    for (uint32_t r = deg_l; r < S; ++r) {
        std::memset(l0 + static_cast<size_t>(r) * local_stride, 0, nbytes);
        std::memset(l1 + static_cast<size_t>(r) * local_stride, 0, nbytes);
    }
    for (uint32_t r = deg_r; r < S; ++r) {
        std::memset(r0 + static_cast<size_t>(r) * local_stride, 0, nbytes);
        std::memset(r1 + static_cast<size_t>(r) * local_stride, 0, nbytes);
    }

    if (kt != nullptr) {
        kt->fft_gf16(slab_l, log_s, uint16_t{0u}, 0u, nbytes);
        kt->fft_gf16(slab_r, log_s, uint16_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf16(slab_l, log_s, nbytes, false);
        fallback_fft_slab_gf16(slab_r, log_s, nbytes, false);
    }

    const uint16_t* fl = tree.checked_freq(tree.freq_left_offset[u], S);
    const uint16_t* fr = tree.checked_freq(tree.freq_right_offset[u], S);
    if (fl == nullptr || fr == nullptr) {
        return false;
    }
    for (uint32_t f = 0u; f < S; ++f) {
        const size_t off = static_cast<size_t>(f) * local_stride;
        if (kt != nullptr) {
            kt->scale_gf16(l0 + off, l1 + off, l0 + off, l1 + off, fr[f], nbytes);
            kt->mul_add_gf16(l0 + off, l1 + off, r0 + off, r1 + off, fl[f], nbytes);
        } else {
            fallback_scale_gf16(l0 + off, l1 + off, l0 + off, l1 + off, fr[f], nbytes);
            fallback_mul_add_gf16(l0 + off, l1 + off, r0 + off, r1 + off, fl[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf16(slab_l, log_s, uint16_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf16(slab_l, log_s, nbytes, true);
    }

    if (!reuse_dst) {
        for (uint32_t r = 0u; r < count; ++r) {
            const size_t doff = static_cast<size_t>(r) * dst_slab.row_stride;
            const size_t soff = static_cast<size_t>(r) * local_stride;
            std::memcpy(dst_slab.p[0] + doff, l0 + soff, nbytes);
            std::memcpy(dst_slab.p[1] + doff, l1 + soff, nbytes);
        }
    }
    return true;
}

bool merge_sparse_rec_gf32(uint32_t u,
                           const SparsePayloadTree<uint32_t>& tree,
                           kernels::ConstPlaneRows weighted_rows,
                           kernels::PlaneSlab dst_slab,
                           uint32_t dst_row_cap,
                           size_t src_byte_begin,
                           size_t nbytes,
                           Workspace& scratch_ws,
                           const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    if (u >= st.num_nodes) {
        return false;
    }
    const uint32_t lo = st.node_begin[u];
    const uint32_t hi = st.node_end[u];
    if (hi <= lo || hi > st.num_roots) {
        return false;
    }
    const uint32_t count = hi - lo;
    if (dst_row_cap != 0u && dst_row_cap < count) {
        return false;
    }
    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    if (lc == SubproductTree<uint32_t>::kNoChild) {
        if (rc != SubproductTree<uint32_t>::kNoChild || count > SparsePayloadTree<uint32_t>::kMaxLeaf) {
            return false;
        }
        if (count == 1u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memcpy(dst_slab.p[q],
                            kernels::plane_row_ptr(weighted_rows, q, lo) + src_byte_begin, nbytes);
            }
            return true;
        }
        if (!tree.leaf_mat_offset || !tree.leaf_mat_pool) {
            return false;
        }
        const uint32_t* mat = tree.checked_leaf_mat(u, count);
        if (mat == nullptr) {
            return false;
        }
        const uint8_t* srcp[4][SparsePayloadTree<uint32_t>::kMaxLeaf]{};
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t k = 0u; k < count; ++k) {
                srcp[q][k] = kernels::plane_row_ptr(weighted_rows, q, lo + k) + src_byte_begin;
            }
        }
        if (kt != nullptr) {
            uint8_t* dstp[4][SparsePayloadTree<uint32_t>::kMaxLeaf]{};
            for (uint32_t q = 0u; q < 4u; ++q) {
                for (uint32_t j = 0u; j + 1u < count; ++j) {
                    dstp[q][j] = dst_slab.p[q] + static_cast<size_t>(j) * dst_slab.row_stride;
                }
            }
            kt->matmul_gf32(kernels::make_plane_rows4(dstp[0], dstp[1], dstp[2], dstp[3]), count - 1u,
                            kernels::make_const_plane_rows4(srcp[0], srcp[1], srcp[2], srcp[3]), count,
                            mat, 0u, nbytes, false);
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint8_t* topq = dst_slab.p[q] + static_cast<size_t>(count - 1u) * dst_slab.row_stride;
                std::memcpy(topq, srcp[q][0], nbytes);
                for (uint32_t k = 1u; k < count; ++k) {
                    kt->xor_buf(topq, srcp[q][k], nbytes);
                }
            }
        } else {
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                const size_t doff = static_cast<size_t>(j) * dst_slab.row_stride;
                uint8_t* dj[4] = {dst_slab.p[0] + doff, dst_slab.p[1] + doff,
                                  dst_slab.p[2] + doff, dst_slab.p[3] + doff};
                const uint8_t* s0[4] = {srcp[0][0], srcp[1][0], srcp[2][0], srcp[3][0]};
                fallback_scale_gf32(dj, s0, mat[static_cast<size_t>(j) * count], nbytes);
                for (uint32_t k = 1u; k < count; ++k) {
                    const uint8_t* sk[4] = {srcp[0][k], srcp[1][k], srcp[2][k], srcp[3][k]};
                    fallback_mul_add_gf32(dj, sk, mat[static_cast<size_t>(j) * count + k], nbytes);
                }
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint8_t* topq = dst_slab.p[q] + static_cast<size_t>(count - 1u) * dst_slab.row_stride;
                std::memcpy(topq, srcp[q][0], nbytes);
                for (uint32_t k = 1u; k < count; ++k) {
                    for (size_t b = 0u; b < nbytes; ++b) {
                        topq[b] ^= srcp[q][k][b];
                    }
                }
            }
        }
        return true;
    }

    if (rc == SubproductTree<uint32_t>::kNoChild || lc >= st.num_nodes || rc >= st.num_nodes || lc == rc) {
        return false;
    }
    const uint32_t mid = st.node_end[lc];
    // Exact builder midpoint (lo + floor(count / 2)) keeps cached leaf matrices / FFT sizes consistent.
    if (st.node_begin[lc] != lo || st.node_begin[rc] != mid || st.node_end[rc] != hi ||
        !(lo < mid && mid < hi) || mid != lo + (count >> 1u)) {
        return false;
    }
    if (!tree.node_fft_size || !tree.freq_left_offset || !tree.freq_right_offset || !tree.freq_pool) {
        return false;
    }
    const uint32_t deg_l = mid - lo;
    const uint32_t deg_r = hi - mid;
    const uint32_t S = tree.node_fft_size[u];
    if (S < 2u || S > FieldTraits<uint32_t>::kMaxFftSize || S != next_pow2(count)) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);
    const size_t local_stride = align_up(nbytes, kWorkspaceAlignment);
    if (local_stride == 0u || static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;
    const bool reuse_dst = (dst_row_cap >= S && dst_slab.row_stride == local_stride);

    Workspace::Scope scope(scratch_ws);
    uint8_t* lp[4]{};
    uint8_t* rp[4]{};
    for (uint32_t q = 0u; q < 4u; ++q) {
        lp[q] = reuse_dst ? dst_slab.p[q] : scratch_ws.alloc<uint8_t>(plane_bytes);
        rp[q] = scratch_ws.alloc<uint8_t>(plane_bytes);
        if (!lp[q] || !rp[q]) {
            return false;
        }
    }
    const kernels::PlaneSlab slab_l = kernels::make_slab4(lp[0], lp[1], lp[2], lp[3], local_stride);
    const kernels::PlaneSlab slab_r = kernels::make_slab4(rp[0], rp[1], rp[2], rp[3], local_stride);

    if (!merge_sparse_rec_gf32(lc, tree, weighted_rows, slab_l, S, src_byte_begin, nbytes, scratch_ws, kt) ||
        !merge_sparse_rec_gf32(rc, tree, weighted_rows, slab_r, S, src_byte_begin, nbytes, scratch_ws, kt)) {
        return false;
    }

    for (uint32_t q = 0u; q < 4u; ++q) {
        for (uint32_t r = deg_l; r < S; ++r) {
            std::memset(lp[q] + static_cast<size_t>(r) * local_stride, 0, nbytes);
        }
        for (uint32_t r = deg_r; r < S; ++r) {
            std::memset(rp[q] + static_cast<size_t>(r) * local_stride, 0, nbytes);
        }
    }

    if (kt != nullptr) {
        kt->fft_gf32(slab_l, log_s, uint32_t{0u}, 0u, nbytes);
        kt->fft_gf32(slab_r, log_s, uint32_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf32(slab_l, log_s, nbytes, false);
        fallback_fft_slab_gf32(slab_r, log_s, nbytes, false);
    }

    const uint32_t* fl = tree.checked_freq(tree.freq_left_offset[u], S);
    const uint32_t* fr = tree.checked_freq(tree.freq_right_offset[u], S);
    if (fl == nullptr || fr == nullptr) {
        return false;
    }
    for (uint32_t f = 0u; f < S; ++f) {
        const size_t off = static_cast<size_t>(f) * local_stride;
        uint8_t* dl[4] = {lp[0] + off, lp[1] + off, lp[2] + off, lp[3] + off};
        const uint8_t* sl[4] = {lp[0] + off, lp[1] + off, lp[2] + off, lp[3] + off};
        const uint8_t* sr[4] = {rp[0] + off, rp[1] + off, rp[2] + off, rp[3] + off};
        if (kt != nullptr) {
            kt->scale_gf32(dl, sl, fr[f], nbytes);
            kt->mul_add_gf32(dl, sr, fl[f], nbytes);
        } else {
            fallback_scale_gf32(dl, sl, fr[f], nbytes);
            fallback_mul_add_gf32(dl, sr, fl[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf32(slab_l, log_s, uint32_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf32(slab_l, log_s, nbytes, true);
    }

    if (!reuse_dst) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t r = 0u; r < count; ++r) {
                std::memcpy(dst_slab.p[q] + static_cast<size_t>(r) * dst_slab.row_stride,
                            lp[q] + static_cast<size_t>(r) * local_stride, nbytes);
            }
        }
    }
    return true;
}

// ============================================================================
// 4b. Transposed Sparse Payload Evaluation (Adjoint LCH-FFT: F^T = Z J F^{-1})
// ============================================================================

// In-place row reversal J_S: swaps rows i <-> S - 1 - i on [0, nbytes).
void apply_reverse_plane(uint8_t* plane, uint32_t S, size_t row_stride, size_t nbytes) noexcept {
    alignas(64) uint8_t tmp[256];
    const uint32_t half = S >> 1u;
    for (uint32_t i = 0u; i < half; ++i) {
        uint8_t* a = plane + static_cast<size_t>(i) * row_stride;
        uint8_t* b = plane + static_cast<size_t>(S - 1u - i) * row_stride;
        size_t off = 0u;
        while (off < nbytes) {
            const size_t chunk = (nbytes - off < sizeof(tmp)) ? (nbytes - off) : sizeof(tmp);
            std::memcpy(tmp, a + off, chunk);
            std::memcpy(a + off, b + off, chunk);
            std::memcpy(b + off, tmp, chunk);
            off += chunk;
        }
    }
}

// In-place copy-reverse of top `keep` rows `[S - keep .. S - 1]` into `[0 .. keep - 1]`
// when `keep <= S / 2` (strictly disjoint ranges, zero temp swaps!).
// Falls back to full in-place reversal `J_S` when `keep > S / 2`.
void apply_reverse_keep_plane(uint8_t* plane,
                              uint32_t S,
                              uint32_t keep,
                              size_t row_stride,
                              size_t nbytes) noexcept {
    if (keep <= (S >> 1u)) {
        for (uint32_t m = 0u; m < keep; ++m) {
            std::memcpy(plane + static_cast<size_t>(m) * row_stride,
                        plane + static_cast<size_t>(S - 1u - m) * row_stride,
                        nbytes);
        }
    } else {
        apply_reverse_plane(plane, S, row_stride, nbytes);
    }
}

// Strict-aliasing-safe inline byte XOR for small contiguous blocks (< 512 B) to avoid
// hundreds of thousands of indirect `kt->xor_buf` calls during bottom stages of Z_S.
inline void xor_bytes_inline(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t a = 0u;
        uint64_t b = 0u;
        std::memcpy(&a, dst + i, 8u);
        std::memcpy(&b, src + i, 8u);
        a ^= b;
        std::memcpy(dst + i, &a, 8u);
    }
    for (; i < len; ++i) {
        dst[i] ^= src[i];
    }
}

// Cache-tiled in-place SOS subset-XOR transform Z_S:
//   (Z_S v)_k = XOR_{m subseteq k} v_m on [0, nbytes).
// Tiles bottom stages inside L1 (~32 KiB) and L2 (~512 KiB) to avoid DRAM streaming per stage!
void apply_subset_xor_plane(uint8_t* plane,
                            uint32_t log_s,
                            size_t row_stride,
                            size_t nbytes,
                            const kernels::KernelTable* kt) noexcept {
    if (log_s == 0u) {
        return;
    }
    const uint32_t S = uint32_t{1u} << log_s;
    const bool contiguous = (row_stride == nbytes);
    constexpr size_t kInlineXorCutoff = 128u;

    auto run_range = [&](uint8_t* base_ptr, uint32_t block_rows, uint32_t b_lo, uint32_t b_hi) noexcept {
        for (uint32_t bit = b_lo; bit < b_hi; ++bit) {
            const uint32_t h = uint32_t{1u} << bit;
            const uint32_t step = h << 1u;
            if (contiguous) {
                const size_t blk_bytes = static_cast<size_t>(h) * row_stride;
                if (kt != nullptr && blk_bytes >= kInlineXorCutoff) {
                    for (uint32_t i = 0u; i < block_rows; i += step) {
                        uint8_t* lo = base_ptr + static_cast<size_t>(i) * row_stride;
                        kt->xor_buf(lo + blk_bytes, lo, blk_bytes);
                    }
                } else {
                    for (uint32_t i = 0u; i < block_rows; i += step) {
                        uint8_t* lo = base_ptr + static_cast<size_t>(i) * row_stride;
                        xor_bytes_inline(lo + blk_bytes, lo, blk_bytes);
                    }
                }
            } else if (kt != nullptr && nbytes >= kInlineXorCutoff) {
                for (uint32_t i = 0u; i < block_rows; i += step) {
                    for (uint32_t j = 0u; j < h; ++j) {
                        uint8_t* lo = base_ptr + static_cast<size_t>(i + j) * row_stride;
                        uint8_t* hi = base_ptr + static_cast<size_t>(i + h + j) * row_stride;
                        kt->xor_buf(hi, lo, nbytes);
                    }
                }
            } else {
                for (uint32_t i = 0u; i < block_rows; i += step) {
                    for (uint32_t j = 0u; j < h; ++j) {
                        uint8_t* lo = base_ptr + static_cast<size_t>(i + j) * row_stride;
                        uint8_t* hi = base_ptr + static_cast<size_t>(i + h + j) * row_stride;
                        xor_bytes_inline(hi, lo, nbytes);
                    }
                }
            }
        }
    };

    // Choose L1 tile (<= 32 KiB) and L2 tile (<= 512 KiB) without shift/mul overflow.
    uint32_t l1_bits = 0u;
    while (l1_bits < log_s && l1_bits < 15u &&
           row_stride <= (size_t{32768u} >> (l1_bits + 1u))) {
        ++l1_bits;
    }
    uint32_t l2_bits = l1_bits;
    while (l2_bits < log_s && l2_bits < 19u &&
           row_stride <= (size_t{524288u} >> (l2_bits + 1u))) {
        ++l2_bits;
    }

    if (l1_bits > 0u) {
        const uint32_t l1_rows = uint32_t{1u} << l1_bits;
        for (uint32_t base = 0u; base < S; base += l1_rows) {
            run_range(plane + static_cast<size_t>(base) * row_stride, l1_rows, 0u, l1_bits);
        }
    }
    if (l2_bits > l1_bits) {
        const uint32_t l2_rows = uint32_t{1u} << l2_bits;
        for (uint32_t base = 0u; base < S; base += l2_rows) {
            run_range(plane + static_cast<size_t>(base) * row_stride, l2_rows, l1_bits, l2_bits);
        }
    }
    if (log_s > l2_bits) {
        run_range(plane, S, l2_bits, log_s);
    }
}

void apply_reverse_and_sos_keep_plane(uint8_t* plane,
                                      uint32_t S,
                                      uint32_t keep,
                                      size_t row_stride,
                                      size_t nbytes,
                                      const kernels::KernelTable* kt) noexcept {
    apply_reverse_keep_plane(plane, S, keep, row_stride, nbytes);
    const uint32_t z_rows = (keep <= (S >> 1u)) ? keep : S;
    if (z_rows > 1u) {
        apply_subset_xor_plane(plane, floor_log2(z_rows), row_stride, nbytes, kt);
    }
}

template <typename T>
bool build_sparse_eval_scales_t(const SparsePayloadTree<T>& tree,
                                uint32_t T_domain,
                                SparseEvalScales<T>& out_scales,
                                Workspace& ws) noexcept {
    out_scales = SparseEvalScales<T>{};
    if (!tree.valid() || !is_pow2(T_domain) || T_domain > FieldTraits<T>::kMaxFftSize) {
        return false;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (k_s > T_domain) {
        return false;
    }
    if (k_s == 0u) {
        out_scales.T_domain = T_domain;
        out_scales.k_s = 0u;
        out_scales.bound_roots = tree.scalar_tree.roots;
        out_scales.bound_poly_pool = tree.scalar_tree.poly_pool;
        return true;
    }

    const uint32_t t = floor_log2(T_domain);
    const Workspace::Mark start_mark = ws.mark();
    T* inv_A = ws.alloc<T>(T_domain);
    T* s_at_x = ws.alloc<T>(k_s);
    if (!inv_A || !s_at_x) {
        ws.rewind(start_mark);
        out_scales = SparseEvalScales<T>{};
        return false;
    }

    for (uint32_t i = 0u; i < k_s; ++i) {
        const T sx = FieldTraits<T>::eval_s(t, tree.scalar_tree.roots[i]);
        if (sx == T{0}) {
            ws.rewind(start_mark);
            out_scales = SparseEvalScales<T>{};
            return false;
        }
        s_at_x[i] = sx;
    }

    {
        Workspace::Scope tmp_scope(ws);
        T* a_eval = ws.alloc<T>(T_domain);
        if (!a_eval) {
            ws.rewind(start_mark);
            out_scales = SparseEvalScales<T>{};
            return false;
        }
        fold_poly_to_coset_t(tree.A_sp_poly(), tree.A_sp_len(), t, T{0}, a_eval);
        if (T_domain > 1u) {
            lch_fft_scalar_t(a_eval, T_domain, T{0});
        }
        for (uint32_t z = 0u; z < T_domain; ++z) {
            if (a_eval[z] == T{0}) {
                ws.rewind(start_mark);
                out_scales = SparseEvalScales<T>{};
                return false;
            }
        }
        if constexpr (std::is_same_v<T, uint8_t>) {
            batch_inv_gf8(a_eval, inv_A, T_domain);
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            batch_inv_gf16(a_eval, inv_A, T_domain);
        } else {
            batch_inv_gf32(a_eval, inv_A, T_domain);
        }
    }

    out_scales.T_domain = T_domain;
    out_scales.k_s = k_s;
    out_scales.inv_A_eval = inv_A;
    out_scales.s_at_x = s_at_x;
    out_scales.bound_roots = tree.scalar_tree.roots;
    out_scales.bound_poly_pool = tree.scalar_tree.poly_pool;
    return true;
}

bool eval_sparse_rec_gf8(uint32_t u,
                         const SparsePayloadTree<uint8_t>& tree,
                         const SparseEvalScales<uint8_t>& scales,
                         uint8_t* work_p0,
                         size_t work_stride,
                         uint32_t work_row_cap,
                         bool from_freq,
                         uint8_t* const* out_rows,
                         size_t dst_byte_begin,
                         size_t nbytes,
                         Workspace& scratch_ws,
                         const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    if (u >= st.num_nodes) {
        return false;
    }
    const uint32_t lo = st.node_begin[u];
    const uint32_t hi = st.node_end[u];
    if (hi <= lo || hi > st.num_roots) {
        return false;
    }
    const uint32_t count = hi - lo;
    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    if (lc == SubproductTree<uint8_t>::kNoChild) {
        if (rc != SubproductTree<uint8_t>::kNoChild || count > SparsePayloadTree<uint8_t>::kMaxLeaf ||
            work_row_cap < count) {
            return false;
        }
        if (count == 1u) {
            uint8_t* dst = out_rows[lo] + dst_byte_begin;
            const uint8_t s0 = scales.s_at_x[lo];
            if (kt != nullptr) {
                kt->scale_gf8(dst, work_p0, s0, nbytes);
            } else {
                fallback_scale_gf8(dst, work_p0, s0, nbytes);
            }
            return true;
        }
        if (!tree.leaf_mat_offset || !tree.leaf_mat_pool) {
            return false;
        }
        const uint8_t* mat = tree.checked_leaf_mat(u, count);
        if (mat == nullptr) {
            return false;
        }
        uint8_t mat_scaled[SparsePayloadTree<uint8_t>::kMaxLeaf * SparsePayloadTree<uint8_t>::kMaxLeaf]{};
        const uint8_t* src_ptrs[SparsePayloadTree<uint8_t>::kMaxLeaf]{};
        uint8_t* dst_ptrs[SparsePayloadTree<uint8_t>::kMaxLeaf]{};
        for (uint32_t j = 0u; j < count; ++j) {
            src_ptrs[j] = work_p0 + static_cast<size_t>(j) * work_stride;
            dst_ptrs[j] = out_rows[lo + j] + dst_byte_begin;
        }
        for (uint32_t k = 0u; k < count; ++k) {
            const uint8_t sk = scales.s_at_x[lo + k];
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                mat_scaled[static_cast<size_t>(k) * count + j] =
                    gf8_mul(sk, mat[static_cast<size_t>(j) * count + k]);
            }
            mat_scaled[static_cast<size_t>(k) * count + (count - 1u)] = sk;
        }
        if (kt != nullptr) {
            kt->matmul_gf8(dst_ptrs, count, src_ptrs, count, mat_scaled, 0u, nbytes, false);
        } else {
            for (uint32_t k = 0u; k < count; ++k) {
                fallback_scale_gf8(dst_ptrs[k], src_ptrs[0],
                                   mat_scaled[static_cast<size_t>(k) * count], nbytes);
                for (uint32_t j = 1u; j < count; ++j) {
                    fallback_mul_add_gf8(dst_ptrs[k], src_ptrs[j],
                                         mat_scaled[static_cast<size_t>(k) * count + j], nbytes);
                }
            }
        }
        return true;
    }

    if (rc == SubproductTree<uint8_t>::kNoChild || lc >= st.num_nodes || rc >= st.num_nodes || lc == rc) {
        return false;
    }
    const uint32_t mid = st.node_end[lc];
    // Exact builder midpoint (lo + floor(count / 2)) keeps cached leaf matrices / FFT sizes consistent.
    if (st.node_begin[lc] != lo || st.node_begin[rc] != mid || st.node_end[rc] != hi ||
        !(lo < mid && mid < hi) || mid != lo + (count >> 1u)) {
        return false;
    }
    if (!tree.node_fft_size || !tree.freq_left_offset || !tree.freq_right_offset || !tree.freq_pool) {
        return false;
    }
    const uint32_t deg_l = mid - lo;
    const uint32_t deg_r = hi - mid;
    const uint32_t S = tree.node_fft_size[u];
    if (S < 2u || S > FieldTraits<uint8_t>::kMaxFftSize || S != next_pow2(count) || work_row_cap < S) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);
    if (static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / work_stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * work_stride;

    if (!from_freq) {
        for (uint32_t r = count; r < S; ++r) {
            std::memset(work_p0 + static_cast<size_t>(r) * work_stride, 0, nbytes);
        }
        apply_subset_xor_plane(work_p0, log_s, work_stride, nbytes, kt);
        apply_reverse_plane(work_p0, S, work_stride, nbytes);
        if (kt != nullptr) {
            kt->fft_gf8(work_p0, work_stride, log_s, uint8_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf8(work_p0, work_stride, log_s, nbytes, false);
        }
    }

    Workspace::Scope scope(scratch_ws);
    uint8_t* buf_r = scratch_ws.alloc<uint8_t>(plane_bytes);
    if (!buf_r) {
        return false;
    }

    const uint8_t* fl = tree.checked_freq(tree.freq_left_offset[u], S);
    const uint8_t* fr = tree.checked_freq(tree.freq_right_offset[u], S);
    if (fl == nullptr || fr == nullptr) {
        return false;
    }
    for (uint32_t f = 0u; f < S; ++f) {
        uint8_t* rl = work_p0 + static_cast<size_t>(f) * work_stride;
        uint8_t* rr = buf_r + static_cast<size_t>(f) * work_stride;
        if (kt != nullptr) {
            kt->scale_gf8(rr, rl, fl[f], nbytes);
            kt->scale_gf8(rl, rl, fr[f], nbytes);
        } else {
            fallback_scale_gf8(rr, rl, fl[f], nbytes);
            fallback_scale_gf8(rl, rl, fr[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf8(work_p0, work_stride, log_s, uint8_t{0u}, 0u, nbytes);
        kt->ifft_gf8(buf_r, work_stride, log_s, uint8_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf8(work_p0, work_stride, log_s, nbytes, true);
        fallback_fft_slab_gf8(buf_r, work_stride, log_s, nbytes, true);
    }
    const uint32_t keep_l = next_pow2(deg_l);
    const uint32_t keep_r = next_pow2(deg_r);
    apply_reverse_and_sos_keep_plane(work_p0, S, keep_l, work_stride, nbytes, kt);
    apply_reverse_and_sos_keep_plane(buf_r, S, keep_r, work_stride, nbytes, kt);

    return eval_sparse_rec_gf8(lc, tree, scales, work_p0, work_stride, S, false,
                               out_rows, dst_byte_begin, nbytes, scratch_ws, kt) &&
           eval_sparse_rec_gf8(rc, tree, scales, buf_r, work_stride, S, false,
                               out_rows, dst_byte_begin, nbytes, scratch_ws, kt);
}

bool eval_sparse_rec_gf16(uint32_t u,
                          const SparsePayloadTree<uint16_t>& tree,
                          const SparseEvalScales<uint16_t>& scales,
                          kernels::PlaneSlab work_slab,
                          uint32_t work_row_cap,
                          bool from_freq,
                          kernels::PlaneRows out_rows,
                          size_t dst_byte_begin,
                          size_t nbytes,
                          Workspace& scratch_ws,
                          const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    if (u >= st.num_nodes) {
        return false;
    }
    const uint32_t lo = st.node_begin[u];
    const uint32_t hi = st.node_end[u];
    if (hi <= lo || hi > st.num_roots) {
        return false;
    }
    const uint32_t count = hi - lo;
    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    if (lc == SubproductTree<uint16_t>::kNoChild) {
        if (rc != SubproductTree<uint16_t>::kNoChild || count > SparsePayloadTree<uint16_t>::kMaxLeaf ||
            work_row_cap < count) {
            return false;
        }
        if (count == 1u) {
            uint8_t* d0 = kernels::plane_row_ptr(out_rows, 0u, lo) + dst_byte_begin;
            uint8_t* d1 = kernels::plane_row_ptr(out_rows, 1u, lo) + dst_byte_begin;
            const uint16_t s0 = scales.s_at_x[lo];
            if (kt != nullptr) {
                kt->scale_gf16(d0, d1, work_slab.p[0], work_slab.p[1], s0, nbytes);
            } else {
                fallback_scale_gf16(d0, d1, work_slab.p[0], work_slab.p[1], s0, nbytes);
            }
            return true;
        }
        if (!tree.leaf_mat_offset || !tree.leaf_mat_pool) {
            return false;
        }
        const uint16_t* mat = tree.checked_leaf_mat(u, count);
        if (mat == nullptr) {
            return false;
        }
        const auto& tbl = gf16_log_exp_tables();
        uint16_t mat_scaled[SparsePayloadTree<uint16_t>::kMaxLeaf * SparsePayloadTree<uint16_t>::kMaxLeaf]{};
        const uint8_t* src0[SparsePayloadTree<uint16_t>::kMaxLeaf]{};
        const uint8_t* src1[SparsePayloadTree<uint16_t>::kMaxLeaf]{};
        uint8_t* dst0[SparsePayloadTree<uint16_t>::kMaxLeaf]{};
        uint8_t* dst1[SparsePayloadTree<uint16_t>::kMaxLeaf]{};
        for (uint32_t j = 0u; j < count; ++j) {
            src0[j] = work_slab.p[0] + static_cast<size_t>(j) * work_slab.row_stride;
            src1[j] = work_slab.p[1] + static_cast<size_t>(j) * work_slab.row_stride;
            dst0[j] = kernels::plane_row_ptr(out_rows, 0u, lo + j) + dst_byte_begin;
            dst1[j] = kernels::plane_row_ptr(out_rows, 1u, lo + j) + dst_byte_begin;
        }
        for (uint32_t k = 0u; k < count; ++k) {
            const uint16_t sk = scales.s_at_x[lo + k];
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                mat_scaled[static_cast<size_t>(k) * count + j] =
                    field_mul_with_tbl<uint16_t>(sk, mat[static_cast<size_t>(j) * count + k], tbl);
            }
            mat_scaled[static_cast<size_t>(k) * count + (count - 1u)] = sk;
        }
        if (kt != nullptr) {
            kt->matmul_gf16(kernels::make_plane_rows2(dst0, dst1), count,
                            kernels::make_const_plane_rows2(src0, src1), count,
                            mat_scaled, 0u, nbytes, false);
        } else {
            for (uint32_t k = 0u; k < count; ++k) {
                fallback_scale_gf16(dst0[k], dst1[k], src0[0], src1[0],
                                    mat_scaled[static_cast<size_t>(k) * count], nbytes);
                for (uint32_t j = 1u; j < count; ++j) {
                    fallback_mul_add_gf16(dst0[k], dst1[k], src0[j], src1[j],
                                          mat_scaled[static_cast<size_t>(k) * count + j], nbytes);
                }
            }
        }
        return true;
    }

    if (rc == SubproductTree<uint16_t>::kNoChild || lc >= st.num_nodes || rc >= st.num_nodes || lc == rc) {
        return false;
    }
    const uint32_t mid = st.node_end[lc];
    // Exact builder midpoint (lo + floor(count / 2)) keeps cached leaf matrices / FFT sizes consistent.
    if (st.node_begin[lc] != lo || st.node_begin[rc] != mid || st.node_end[rc] != hi ||
        !(lo < mid && mid < hi) || mid != lo + (count >> 1u)) {
        return false;
    }
    if (!tree.node_fft_size || !tree.freq_left_offset || !tree.freq_right_offset || !tree.freq_pool) {
        return false;
    }
    const uint32_t deg_l = mid - lo;
    const uint32_t deg_r = hi - mid;
    const uint32_t S = tree.node_fft_size[u];
    if (S < 2u || S > FieldTraits<uint16_t>::kMaxFftSize || S != next_pow2(count) || work_row_cap < S) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);
    const size_t stride = work_slab.row_stride;
    if (static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * stride;

    if (!from_freq) {
        for (uint32_t r = count; r < S; ++r) {
            std::memset(work_slab.p[0] + static_cast<size_t>(r) * stride, 0, nbytes);
            std::memset(work_slab.p[1] + static_cast<size_t>(r) * stride, 0, nbytes);
        }
        apply_subset_xor_plane(work_slab.p[0], log_s, stride, nbytes, kt);
        apply_subset_xor_plane(work_slab.p[1], log_s, stride, nbytes, kt);
        apply_reverse_plane(work_slab.p[0], S, stride, nbytes);
        apply_reverse_plane(work_slab.p[1], S, stride, nbytes);
        if (kt != nullptr) {
            kt->fft_gf16(work_slab, log_s, uint16_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf16(work_slab, log_s, nbytes, false);
        }
    }

    Workspace::Scope scope(scratch_ws);
    uint8_t* r0 = scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* r1 = scratch_ws.alloc<uint8_t>(plane_bytes);
    if (!r0 || !r1) {
        return false;
    }
    const kernels::PlaneSlab slab_r = kernels::make_slab2(r0, r1, stride);

    const uint16_t* fl = tree.checked_freq(tree.freq_left_offset[u], S);
    const uint16_t* fr = tree.checked_freq(tree.freq_right_offset[u], S);
    if (fl == nullptr || fr == nullptr) {
        return false;
    }
    for (uint32_t f = 0u; f < S; ++f) {
        const size_t off = static_cast<size_t>(f) * stride;
        if (kt != nullptr) {
            kt->scale_gf16(r0 + off, r1 + off, work_slab.p[0] + off, work_slab.p[1] + off, fl[f], nbytes);
            kt->scale_gf16(work_slab.p[0] + off, work_slab.p[1] + off,
                           work_slab.p[0] + off, work_slab.p[1] + off, fr[f], nbytes);
        } else {
            fallback_scale_gf16(r0 + off, r1 + off, work_slab.p[0] + off, work_slab.p[1] + off, fl[f], nbytes);
            fallback_scale_gf16(work_slab.p[0] + off, work_slab.p[1] + off,
                                work_slab.p[0] + off, work_slab.p[1] + off, fr[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf16(work_slab, log_s, uint16_t{0u}, 0u, nbytes);
        kt->ifft_gf16(slab_r, log_s, uint16_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf16(work_slab, log_s, nbytes, true);
        fallback_fft_slab_gf16(slab_r, log_s, nbytes, true);
    }
    const uint32_t keep_l = next_pow2(deg_l);
    const uint32_t keep_r = next_pow2(deg_r);
    apply_reverse_and_sos_keep_plane(work_slab.p[0], S, keep_l, stride, nbytes, kt);
    apply_reverse_and_sos_keep_plane(work_slab.p[1], S, keep_l, stride, nbytes, kt);
    apply_reverse_and_sos_keep_plane(r0, S, keep_r, stride, nbytes, kt);
    apply_reverse_and_sos_keep_plane(r1, S, keep_r, stride, nbytes, kt);

    return eval_sparse_rec_gf16(lc, tree, scales, work_slab, S, false,
                                out_rows, dst_byte_begin, nbytes, scratch_ws, kt) &&
           eval_sparse_rec_gf16(rc, tree, scales, slab_r, S, false,
                                out_rows, dst_byte_begin, nbytes, scratch_ws, kt);
}

bool eval_sparse_rec_gf32(uint32_t u,
                          const SparsePayloadTree<uint32_t>& tree,
                          const SparseEvalScales<uint32_t>& scales,
                          kernels::PlaneSlab work_slab,
                          uint32_t work_row_cap,
                          bool from_freq,
                          kernels::PlaneRows out_rows,
                          size_t dst_byte_begin,
                          size_t nbytes,
                          Workspace& scratch_ws,
                          const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    if (u >= st.num_nodes) {
        return false;
    }
    const uint32_t lo = st.node_begin[u];
    const uint32_t hi = st.node_end[u];
    if (hi <= lo || hi > st.num_roots) {
        return false;
    }
    const uint32_t count = hi - lo;
    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    if (lc == SubproductTree<uint32_t>::kNoChild) {
        if (rc != SubproductTree<uint32_t>::kNoChild || count > SparsePayloadTree<uint32_t>::kMaxLeaf ||
            work_row_cap < count) {
            return false;
        }
        if (count == 1u) {
            uint8_t* dst[4] = {
                kernels::plane_row_ptr(out_rows, 0u, lo) + dst_byte_begin,
                kernels::plane_row_ptr(out_rows, 1u, lo) + dst_byte_begin,
                kernels::plane_row_ptr(out_rows, 2u, lo) + dst_byte_begin,
                kernels::plane_row_ptr(out_rows, 3u, lo) + dst_byte_begin,
            };
            const uint8_t* src[4] = {work_slab.p[0], work_slab.p[1], work_slab.p[2], work_slab.p[3]};
            const uint32_t s0 = scales.s_at_x[lo];
            if (kt != nullptr) {
                kt->scale_gf32(dst, src, s0, nbytes);
            } else {
                fallback_scale_gf32(dst, src, s0, nbytes);
            }
            return true;
        }
        if (!tree.leaf_mat_offset || !tree.leaf_mat_pool) {
            return false;
        }
        const uint32_t* mat = tree.checked_leaf_mat(u, count);
        if (mat == nullptr) {
            return false;
        }
        const auto& tbl = gf16_log_exp_tables();
        uint32_t mat_scaled[SparsePayloadTree<uint32_t>::kMaxLeaf * SparsePayloadTree<uint32_t>::kMaxLeaf]{};
        const uint8_t* srcp[4][SparsePayloadTree<uint32_t>::kMaxLeaf]{};
        uint8_t* dstp[4][SparsePayloadTree<uint32_t>::kMaxLeaf]{};
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t j = 0u; j < count; ++j) {
                srcp[q][j] = work_slab.p[q] + static_cast<size_t>(j) * work_slab.row_stride;
                dstp[q][j] = kernels::plane_row_ptr(out_rows, q, lo + j) + dst_byte_begin;
            }
        }
        for (uint32_t k = 0u; k < count; ++k) {
            const uint32_t sk = scales.s_at_x[lo + k];
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                mat_scaled[static_cast<size_t>(k) * count + j] =
                    gf32_mul_log_with_tables(sk, mat[static_cast<size_t>(j) * count + k], tbl);
            }
            mat_scaled[static_cast<size_t>(k) * count + (count - 1u)] = sk;
        }
        if (kt != nullptr) {
            kt->matmul_gf32(kernels::make_plane_rows4(dstp[0], dstp[1], dstp[2], dstp[3]), count,
                            kernels::make_const_plane_rows4(srcp[0], srcp[1], srcp[2], srcp[3]), count,
                            mat_scaled, 0u, nbytes, false);
        } else {
            for (uint32_t k = 0u; k < count; ++k) {
                uint8_t* dk[4] = {dstp[0][k], dstp[1][k], dstp[2][k], dstp[3][k]};
                const uint8_t* s0[4] = {srcp[0][0], srcp[1][0], srcp[2][0], srcp[3][0]};
                fallback_scale_gf32(dk, s0, mat_scaled[static_cast<size_t>(k) * count], nbytes);
                for (uint32_t j = 1u; j < count; ++j) {
                    const uint8_t* sj[4] = {srcp[0][j], srcp[1][j], srcp[2][j], srcp[3][j]};
                    fallback_mul_add_gf32(dk, sj, mat_scaled[static_cast<size_t>(k) * count + j], nbytes);
                }
            }
        }
        return true;
    }

    if (rc == SubproductTree<uint32_t>::kNoChild || lc >= st.num_nodes || rc >= st.num_nodes || lc == rc) {
        return false;
    }
    const uint32_t mid = st.node_end[lc];
    // Exact builder midpoint (lo + floor(count / 2)) keeps cached leaf matrices / FFT sizes consistent.
    if (st.node_begin[lc] != lo || st.node_begin[rc] != mid || st.node_end[rc] != hi ||
        !(lo < mid && mid < hi) || mid != lo + (count >> 1u)) {
        return false;
    }
    if (!tree.node_fft_size || !tree.freq_left_offset || !tree.freq_right_offset || !tree.freq_pool) {
        return false;
    }
    const uint32_t deg_l = mid - lo;
    const uint32_t deg_r = hi - mid;
    const uint32_t S = tree.node_fft_size[u];
    if (S < 2u || S > FieldTraits<uint32_t>::kMaxFftSize || S != next_pow2(count) || work_row_cap < S) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);
    const size_t stride = work_slab.row_stride;
    if (static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * stride;

    if (!from_freq) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t r = count; r < S; ++r) {
                std::memset(work_slab.p[q] + static_cast<size_t>(r) * stride, 0, nbytes);
            }
            apply_subset_xor_plane(work_slab.p[q], log_s, stride, nbytes, kt);
            apply_reverse_plane(work_slab.p[q], S, stride, nbytes);
        }
        if (kt != nullptr) {
            kt->fft_gf32(work_slab, log_s, uint32_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf32(work_slab, log_s, nbytes, false);
        }
    }

    Workspace::Scope scope(scratch_ws);
    uint8_t* rp[4]{};
    for (uint32_t q = 0u; q < 4u; ++q) {
        rp[q] = scratch_ws.alloc<uint8_t>(plane_bytes);
        if (!rp[q]) {
            return false;
        }
    }
    const kernels::PlaneSlab slab_r = kernels::make_slab4(rp[0], rp[1], rp[2], rp[3], stride);

    const uint32_t* fl = tree.checked_freq(tree.freq_left_offset[u], S);
    const uint32_t* fr = tree.checked_freq(tree.freq_right_offset[u], S);
    if (fl == nullptr || fr == nullptr) {
        return false;
    }
    for (uint32_t f = 0u; f < S; ++f) {
        const size_t off = static_cast<size_t>(f) * stride;
        uint8_t* wl[4] = {work_slab.p[0] + off, work_slab.p[1] + off,
                          work_slab.p[2] + off, work_slab.p[3] + off};
        const uint8_t* sl[4] = {wl[0], wl[1], wl[2], wl[3]};
        uint8_t* wr[4] = {rp[0] + off, rp[1] + off, rp[2] + off, rp[3] + off};
        if (kt != nullptr) {
            kt->scale_gf32(wr, sl, fl[f], nbytes);
            kt->scale_gf32(wl, sl, fr[f], nbytes);
        } else {
            fallback_scale_gf32(wr, sl, fl[f], nbytes);
            fallback_scale_gf32(wl, sl, fr[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf32(work_slab, log_s, uint32_t{0u}, 0u, nbytes);
        kt->ifft_gf32(slab_r, log_s, uint32_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf32(work_slab, log_s, nbytes, true);
        fallback_fft_slab_gf32(slab_r, log_s, nbytes, true);
    }
    const uint32_t keep_l = next_pow2(deg_l);
    const uint32_t keep_r = next_pow2(deg_r);
    for (uint32_t q = 0u; q < 4u; ++q) {
        apply_reverse_and_sos_keep_plane(work_slab.p[q], S, keep_l, stride, nbytes, kt);
        apply_reverse_and_sos_keep_plane(rp[q], S, keep_r, stride, nbytes, kt);
    }

    return eval_sparse_rec_gf32(lc, tree, scales, work_slab, S, false,
                                out_rows, dst_byte_begin, nbytes, scratch_ws, kt) &&
           eval_sparse_rec_gf32(rc, tree, scales, slab_r, S, false,
                                out_rows, dst_byte_begin, nbytes, scratch_ws, kt);
}

}  // namespace

// ============================================================================
// Public Function Definitions (namespace cheetah::poly)
// ============================================================================

void lch_fft_scalar_gf8(uint8_t* buf, uint32_t size, uint8_t shift) noexcept {
    lch_fft_scalar_t(buf, size, shift);
}
void lch_ifft_scalar_gf8(uint8_t* buf, uint32_t size, uint8_t shift) noexcept {
    lch_ifft_scalar_t(buf, size, shift);
}
void lch_fft_scalar_gf16(uint16_t* buf, uint32_t size, uint16_t shift) noexcept {
    lch_fft_scalar_t(buf, size, shift);
}
void lch_ifft_scalar_gf16(uint16_t* buf, uint32_t size, uint16_t shift) noexcept {
    lch_ifft_scalar_t(buf, size, shift);
}
void lch_fft_scalar_gf32(uint32_t* buf, uint32_t size, uint32_t shift) noexcept {
    lch_fft_scalar_gf32_impl(buf, size, shift, false);
}
void lch_ifft_scalar_gf32(uint32_t* buf, uint32_t size, uint32_t shift) noexcept {
    lch_ifft_scalar_gf32_impl(buf, size, shift);
}
void lch_fft_scalar_gf32_from_gf16(const uint16_t* in_poly16,
                                   uint32_t* out32,
                                   uint32_t size,
                                   uint32_t shift) noexcept {
    if (!in_poly16 || !out32 || size == 0u || !is_pow2(size) ||
        size > FieldTraits<uint32_t>::kMaxFftSize) {
        return;
    }
    for (uint32_t i = 0u; i < size; ++i) {
        out32[i] = static_cast<uint32_t>(in_poly16[i]);
    }
    if (size > 1u) {
        lch_fft_scalar_gf32_impl(out32, size, shift, true);
    }
}

void deriv_novel_scalar_gf8(uint8_t* poly, size_t len) noexcept { deriv_novel_scalar_t(poly, len); }
void deriv_novel_scalar_gf16(uint16_t* poly, size_t len) noexcept { deriv_novel_scalar_t(poly, len); }
void deriv_novel_scalar_gf32(uint32_t* poly, size_t len) noexcept { deriv_novel_scalar_t(poly, len); }

uint8_t eval_novel_single_gf8(const uint8_t* poly, size_t len, uint8_t x) noexcept {
    return eval_novel_single_t(poly, len, x);
}
uint16_t eval_novel_single_gf16(const uint16_t* poly, size_t len, uint16_t x) noexcept {
    return eval_novel_single_t(poly, len, x);
}
uint32_t eval_novel_single_gf32(const uint32_t* poly, size_t len, uint32_t x) noexcept {
    return eval_novel_single_t(poly, len, x);
}

void novel_to_monomial_gf8(uint8_t* coeffs, size_t pow2_n) noexcept { novel_to_monomial_t(coeffs, pow2_n); }
void monomial_to_novel_gf8(uint8_t* coeffs, size_t pow2_n) noexcept { monomial_to_novel_t(coeffs, pow2_n); }
void novel_to_monomial_gf16(uint16_t* coeffs, size_t pow2_n) noexcept { novel_to_monomial_t(coeffs, pow2_n); }
void monomial_to_novel_gf16(uint16_t* coeffs, size_t pow2_n) noexcept { monomial_to_novel_t(coeffs, pow2_n); }
void novel_to_monomial_gf32(uint32_t* coeffs, size_t pow2_n) noexcept { novel_to_monomial_t(coeffs, pow2_n); }
void monomial_to_novel_gf32(uint32_t* coeffs, size_t pow2_n) noexcept { monomial_to_novel_t(coeffs, pow2_n); }

void fold_poly_to_coset_gf8(const uint8_t* poly, size_t len, uint32_t coset_log_n,
                            uint8_t shift, uint8_t* out_coset) noexcept {
    fold_poly_to_coset_t(poly, len, coset_log_n, shift, out_coset);
}
void fold_poly_to_coset_gf16(const uint16_t* poly, size_t len, uint32_t coset_log_n,
                             uint16_t shift, uint16_t* out_coset) noexcept {
    fold_poly_to_coset_t(poly, len, coset_log_n, shift, out_coset);
}
void fold_poly_to_coset_gf32(const uint32_t* poly, size_t len, uint32_t coset_log_n,
                             uint32_t shift, uint32_t* out_coset) noexcept {
    fold_poly_to_coset_t(poly, len, coset_log_n, shift, out_coset);
}

bool poly_mul_novel_gf8(const uint8_t* a, size_t len_a, const uint8_t* b, size_t len_b,
                        uint8_t* out, Workspace& ws) noexcept {
    return poly_mul_novel_t(a, len_a, b, len_b, out, ws);
}
bool poly_mul_novel_gf16(const uint16_t* a, size_t len_a, const uint16_t* b, size_t len_b,
                         uint16_t* out, Workspace& ws) noexcept {
    return poly_mul_novel_t(a, len_a, b, len_b, out, ws);
}
bool poly_mul_novel_gf32(const uint32_t* a, size_t len_a, const uint32_t* b, size_t len_b,
                         uint32_t* out, Workspace& ws) noexcept {
    return poly_mul_novel_t(a, len_a, b, len_b, out, ws);
}

bool poly_mul_monic_novel_gf8(const uint8_t* a, size_t deg_a, const uint8_t* b, size_t deg_b,
                              uint8_t* out, Workspace& ws) noexcept {
    return poly_mul_monic_novel_t(a, deg_a, b, deg_b, out, ws);
}
bool poly_mul_monic_novel_gf16(const uint16_t* a, size_t deg_a, const uint16_t* b, size_t deg_b,
                               uint16_t* out, Workspace& ws) noexcept {
    return poly_mul_monic_novel_t(a, deg_a, b, deg_b, out, ws);
}
bool poly_mul_monic_novel_gf32(const uint32_t* a, size_t deg_a, const uint32_t* b, size_t deg_b,
                               uint32_t* out, Workspace& ws) noexcept {
    return poly_mul_monic_novel_t(a, deg_a, b, deg_b, out, ws);
}

bool poly_rem_novel_gf8(const uint8_t* a, size_t len_a, const uint8_t* m, size_t deg_m,
                        uint8_t* rem_out, Workspace& ws) noexcept {
    return poly_rem_novel_t(a, len_a, m, deg_m, rem_out, ws);
}
bool poly_rem_novel_gf16(const uint16_t* a, size_t len_a, const uint16_t* m, size_t deg_m,
                         uint16_t* rem_out, Workspace& ws) noexcept {
    return poly_rem_novel_t(a, len_a, m, deg_m, rem_out, ws);
}
bool poly_rem_novel_gf32(const uint32_t* a, size_t len_a, const uint32_t* m, size_t deg_m,
                         uint32_t* rem_out, Workspace& ws) noexcept {
    return poly_rem_novel_t(a, len_a, m, deg_m, rem_out, ws);
}

size_t subproduct_tree_workspace_bytes(Tier tier, uint32_t num_roots) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u) {
        return 0u;
    }
    const size_t n = (num_roots < 1u) ? 1u : static_cast<size_t>(num_roots);
    const size_t p2 = next_pow2_size(n);
    if (p2 == 0u) {
        return kSatMaxWsBytes;
    }
    const size_t depth = static_cast<size_t>(std::countr_zero(p2)) + 2u;
    const size_t nodes = sat_add(sat_mul(2u, n), 1u);
    const size_t meta_bytes = sat_mul(nodes, 4u * sizeof(uint32_t) + sizeof(size_t));
    const size_t pool_elems = sat_add(sat_mul(n, depth), nodes);
    const size_t pool_bytes = sat_mul(pool_elems, elem_bytes);
    // Scratch for tree build & multipoint eval recursion (~24 * p2 * elem_bytes)
    // for polynomials of effective length <= num_roots + 1.
    const size_t scratch_bytes = sat_add(sat_mul(sat_mul(24u, p2), elem_bytes), 16384u);
    return sat_align_up_ws(sat_add(sat_add(meta_bytes, pool_bytes), scratch_bytes));
}

size_t multipoint_eval_workspace_bytes(Tier tier, uint32_t num_roots, size_t poly_len) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u || num_roots == 0u || poly_len == 0u) {
        return 0u;
    }
    const uint64_t field_card = (tier == Tier::Tier8)
                                    ? uint64_t{256u}
                                    : ((tier == Tier::Tier16) ? uint64_t{65536u}
                                                              : (uint64_t{1u} << 32u));
    const size_t eff_len = (static_cast<uint64_t>(poly_len) > field_card)
                               ? static_cast<size_t>(field_card)
                               : poly_len;
    // Both entry points evaluate directly with zero workspace when n <= 16 or poly_len <= 16
    // (callers that build a tree explicitly size it with subproduct_tree_workspace_bytes()).
    if (num_roots <= 16u || eff_len <= 16u) {
        return 0u;
    }
    size_t need = subproduct_tree_workspace_bytes(tier, num_roots);
    // Optional output staging buffer (shifted overlap of out_vals with tree.roots).
    need = sat_add(need, sat_add(sat_mul(static_cast<size_t>(num_roots), elem_bytes), kWorkspaceAlignment));
    if (tier == Tier::Tier16 && num_roots >= 4096u) {
        constexpr size_t kFullFft16Bytes = size_t{65536u} * sizeof(uint16_t) + 4096u;
        if (need < kFullFft16Bytes) {
            need = kFullFft16Bytes;
        }
    }
    if (eff_len > static_cast<size_t>(num_roots) + 1u) {
        const size_t pa = next_pow2_size(eff_len);
        if (pa == 0u) {
            return kSatMaxWsBytes;
        }
        // poly_rem_novel_t peak: a_mon(pa) + 5*q_len + g_sq + 2*fft_size <= 11*pa (+ alignment).
        const size_t rem_bytes = sat_add(sat_mul(sat_mul(12u, pa), elem_bytes), 4096u);
        need = sat_add(need, rem_bytes);
    }
    return sat_align_up_ws(need);
}

size_t multipoint_eval_one_shot_workspace_bytes(Tier tier, uint32_t num_evals, size_t poly_len) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u || num_evals == 0u || poly_len == 0u) {
        return 0u;
    }
    const uint64_t field_card = (tier == Tier::Tier8)
                                    ? uint64_t{256u}
                                    : ((tier == Tier::Tier16) ? uint64_t{65536u}
                                                              : (uint64_t{1u} << 32u));
    const size_t eff_len = (static_cast<uint64_t>(poly_len) > field_card)
                               ? static_cast<size_t>(field_card)
                               : poly_len;
    // Stack-only one-shot paths: direct evaluation (n <= 24 or L <= 24) and the GF(2^8)
    // 256-point stack FFT (every GF8 call with n > 24 and L > 24).
    if (num_evals <= 24u || eff_len <= 24u || tier == Tier::Tier8) {
        return 0u;
    }
    return multipoint_eval_workspace_bytes(tier, num_evals, poly_len);
}

bool build_subproduct_tree_gf8(const uint8_t* root_elems, uint32_t num_roots,
                               SubproductTree<uint8_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_impl(root_elems, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}
bool build_subproduct_tree_gf16(const uint16_t* root_elems, uint32_t num_roots,
                                SubproductTree<uint16_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_impl(root_elems, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}
bool build_subproduct_tree_gf32(const uint32_t* root_elems, uint32_t num_roots,
                                SubproductTree<uint32_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_impl(root_elems, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}

bool build_subproduct_tree_coords_gf8(const uint32_t* coords, uint32_t num_roots,
                                      SubproductTree<uint8_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_coords_impl(coords, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}
bool build_subproduct_tree_coords_gf16(const uint32_t* coords, uint32_t num_roots,
                                       SubproductTree<uint16_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_coords_impl(coords, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}
bool build_subproduct_tree_coords_gf32(const uint32_t* coords, uint32_t num_roots,
                                       SubproductTree<uint32_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_coords_impl(coords, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}

bool eval_multipoint_with_tree_gf8(const uint8_t* poly, size_t poly_len,
                                   const SubproductTree<uint8_t>& tree,
                                   uint8_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_with_tree_t(poly, poly_len, tree, out_vals, ws);
}
bool eval_multipoint_with_tree_gf16(const uint16_t* poly, size_t poly_len,
                                    const SubproductTree<uint16_t>& tree,
                                    uint16_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_with_tree_t(poly, poly_len, tree, out_vals, ws);
}
bool eval_multipoint_with_tree_gf32(const uint32_t* poly, size_t poly_len,
                                    const SubproductTree<uint32_t>& tree,
                                    uint32_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_with_tree_t(poly, poly_len, tree, out_vals, ws);
}

bool eval_multipoint_gf8(const uint8_t* poly, size_t poly_len,
                         const uint8_t* eval_elems, uint32_t num_evals,
                         uint8_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_t(poly, poly_len, eval_elems, num_evals, out_vals, ws);
}
bool eval_multipoint_gf16(const uint16_t* poly, size_t poly_len,
                          const uint16_t* eval_elems, uint32_t num_evals,
                          uint16_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_t(poly, poly_len, eval_elems, num_evals, out_vals, ws);
}
bool eval_multipoint_gf32(const uint32_t* poly, size_t poly_len,
                          const uint32_t* eval_elems, uint32_t num_evals,
                          uint32_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_t(poly, poly_len, eval_elems, num_evals, out_vals, ws);
}

bool eval_derivative_at_roots_gf8(const SubproductTree<uint8_t>& tree,
                                  uint8_t* out_deriv_vals, Workspace& ws) noexcept {
    return eval_derivative_at_roots_t(tree, out_deriv_vals, ws);
}
bool eval_derivative_at_roots_gf16(const SubproductTree<uint16_t>& tree,
                                   uint16_t* out_deriv_vals, Workspace& ws) noexcept {
    return eval_derivative_at_roots_t(tree, out_deriv_vals, ws);
}
bool eval_derivative_at_roots_gf32(const SubproductTree<uint32_t>& tree,
                                   uint32_t* out_deriv_vals, Workspace& ws) noexcept {
    return eval_derivative_at_roots_t(tree, out_deriv_vals, ws);
}

size_t sparse_payload_tree_workspace_bytes(Tier tier, uint32_t k_s) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u) {
        return 0u;
    }
    const size_t base = subproduct_tree_workspace_bytes(tier, k_s);
    const size_t n = (k_s < 1u) ? 1u : static_cast<size_t>(k_s);
    const size_t p2 = next_pow2_size(n);
    if (p2 == 0u) {
        return kSatMaxWsBytes;
    }
    const size_t depth = static_cast<size_t>(std::countr_zero(p2)) + 2u;
    const size_t freq_pool = sat_mul(sat_mul(sat_mul(4u, p2), depth), elem_bytes);
    const size_t leaf_mat_pool = sat_mul(sat_mul(SparsePayloadTree<uint32_t>::kMaxLeaf, n), elem_bytes);
    const size_t freq_meta = sat_mul(sat_mul(5u, n), sizeof(size_t));
    const size_t freq_bytes = sat_add(sat_add(sat_add(freq_pool, leaf_mat_pool), freq_meta), 8192u);
    return sat_align_up_ws(sat_add(base, freq_bytes));
}

size_t sparse_payload_merge_scratch_bytes(Tier tier, uint32_t k_s, size_t slab_bytes) noexcept {
    if (k_s <= 1u || slab_bytes == 0u) {
        return 0u;
    }
    const size_t planes = tier_planes(tier);
    if (planes == 0u) {
        return 0u;
    }
    const size_t S = next_pow2_size(static_cast<size_t>(k_s));
    const size_t row_stride = align_up(slab_bytes, kWorkspaceAlignment);
    if (S == 0u || row_stride == 0u) {
        return kSatMaxWsBytes;
    }
    // Root allocates 2*S rows; every non-root internal node reuses dst_slab in-place
    // and allocates only S_d <= S/2^d rows -> peak < 3*S rows per plane.
    const size_t total = sat_mul(sat_mul(sat_mul(3u, S), planes), row_stride);
    return sat_align_up_ws(sat_add(total, 16384u));
}

bool build_sparse_payload_tree_gf8(const uint32_t* repair_coords, uint32_t k_s,
                                   SparsePayloadTree<uint8_t>& out_tree, Workspace& ws) noexcept {
    return build_sparse_payload_tree_t(repair_coords, k_s, out_tree, ws);
}
bool build_sparse_payload_tree_gf16(const uint32_t* repair_coords, uint32_t k_s,
                                    SparsePayloadTree<uint16_t>& out_tree, Workspace& ws) noexcept {
    return build_sparse_payload_tree_t(repair_coords, k_s, out_tree, ws);
}
bool build_sparse_payload_tree_gf32(const uint32_t* repair_coords, uint32_t k_s,
                                    SparsePayloadTree<uint32_t>& out_tree, Workspace& ws) noexcept {
    return build_sparse_payload_tree_t(repair_coords, k_s, out_tree, ws);
}
bool build_sparse_payload_tree_from_tree_gf8(const SubproductTree<uint8_t>& scalar_tree,
                                             SparsePayloadTree<uint8_t>& out_tree,
                                             Workspace& ws) noexcept {
    return build_sparse_payload_tree_from_tree_t(scalar_tree, out_tree, ws);
}
bool build_sparse_payload_tree_from_tree_gf16(const SubproductTree<uint16_t>& scalar_tree,
                                              SparsePayloadTree<uint16_t>& out_tree,
                                              Workspace& ws) noexcept {
    return build_sparse_payload_tree_from_tree_t(scalar_tree, out_tree, ws);
}
bool build_sparse_payload_tree_from_tree_gf32(const SubproductTree<uint32_t>& scalar_tree,
                                              SparsePayloadTree<uint32_t>& out_tree,
                                              Workspace& ws) noexcept {
    return build_sparse_payload_tree_from_tree_t(scalar_tree, out_tree, ws);
}

static bool validate_const_plane_rows(kernels::ConstPlaneRows rows,
                                      uint32_t num_planes,
                                      uint32_t num_rows,
                                      size_t byte_end) noexcept {
    if (rows.rows[0] == nullptr) {
        return false;
    }
    const bool strided = (num_planes > 1u && rows.rows[1] == nullptr);
    if (strided) {
        if (rows.plane_stride < byte_end) {
            return false;
        }
        for (uint32_t r = 0u; r < num_rows; ++r) {
            if (rows.rows[0][r] == nullptr) {
                return false;
            }
        }
        return true;
    }
    for (uint32_t q = 0u; q < num_planes; ++q) {
        if (rows.rows[q] == nullptr) {
            return false;
        }
        for (uint32_t r = 0u; r < num_rows; ++r) {
            if (rows.rows[q][r] == nullptr) {
                return false;
            }
        }
    }
    return true;
}

static bool validate_plane_rows(kernels::PlaneRows rows,
                                uint32_t num_planes,
                                uint32_t num_rows,
                                size_t byte_end) noexcept {
    if (rows.rows[0] == nullptr) {
        return false;
    }
    const bool strided = (num_planes > 1u && rows.rows[1] == nullptr);
    if (strided) {
        if (rows.plane_stride < byte_end) {
            return false;
        }
        for (uint32_t r = 0u; r < num_rows; ++r) {
            if (rows.rows[0][r] == nullptr) {
                return false;
            }
        }
        return true;
    }
    for (uint32_t q = 0u; q < num_planes; ++q) {
        if (rows.rows[q] == nullptr) {
            return false;
        }
        for (uint32_t r = 0u; r < num_rows; ++r) {
            if (rows.rows[q][r] == nullptr) {
                return false;
            }
        }
    }
    return true;
}

bool merge_sparse_payload_slab_gf8(const SparsePayloadTree<uint8_t>& tree,
                                   const uint8_t* const* weighted_rows,
                                   uint8_t* out_N_p0,
                                   size_t out_row_stride,
                                   size_t byte_begin,
                                   size_t byte_end,
                                   Workspace& scratch_ws,
                                   const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !weighted_rows || !out_N_p0) {
        return false;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (k_s > 1u && out_row_stride < byte_end) {
        return false;
    }
    for (uint32_t r = 0u; r < k_s; ++r) {
        if (weighted_rows[r] == nullptr) {
            return false;
        }
    }
    return merge_sparse_rec_gf8(0u, tree, weighted_rows, out_N_p0 + byte_begin,
                                out_row_stride, 0u, byte_begin, byte_end - byte_begin,
                                scratch_ws, kt);
}

bool merge_sparse_payload_slab_gf16(const SparsePayloadTree<uint16_t>& tree,
                                    kernels::ConstPlaneRows weighted_rows,
                                    kernels::PlaneSlab out_N_slab,
                                    size_t byte_begin,
                                    size_t byte_end,
                                    Workspace& scratch_ws,
                                    const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (!tree.valid() || !out_N_slab.p[0] || !out_N_slab.p[1] ||
        (k_s > 1u && out_N_slab.row_stride < byte_end) ||
        !validate_const_plane_rows(weighted_rows, 2u, k_s, byte_end)) {
        return false;
    }
    const kernels::PlaneSlab dst = kernels::make_slab2(
        out_N_slab.p[0] + byte_begin, out_N_slab.p[1] + byte_begin, out_N_slab.row_stride);
    return merge_sparse_rec_gf16(0u, tree, weighted_rows, dst, 0u,
                                 byte_begin, byte_end - byte_begin, scratch_ws, kt);
}

bool merge_sparse_payload_slab_gf32(const SparsePayloadTree<uint32_t>& tree,
                                    kernels::ConstPlaneRows weighted_rows,
                                    kernels::PlaneSlab out_N_slab,
                                    size_t byte_begin,
                                    size_t byte_end,
                                    Workspace& scratch_ws,
                                    const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (!tree.valid() || !out_N_slab.p[0] || !out_N_slab.p[1] ||
        !out_N_slab.p[2] || !out_N_slab.p[3] ||
        (k_s > 1u && out_N_slab.row_stride < byte_end) ||
        !validate_const_plane_rows(weighted_rows, 4u, k_s, byte_end)) {
        return false;
    }
    const kernels::PlaneSlab dst = kernels::make_slab4(
        out_N_slab.p[0] + byte_begin, out_N_slab.p[1] + byte_begin,
        out_N_slab.p[2] + byte_begin, out_N_slab.p[3] + byte_begin,
        out_N_slab.row_stride);
    return merge_sparse_rec_gf32(0u, tree, weighted_rows, dst, 0u,
                                 byte_begin, byte_end - byte_begin, scratch_ws, kt);
}

size_t sparse_eval_scales_workspace_bytes(Tier tier, uint32_t T_domain, uint32_t k_s) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u || k_s == 0u) {
        return 0u;
    }
    const uint32_t max_dom = (tier == Tier::Tier8)
                                 ? 256u
                                 : ((tier == Tier::Tier16) ? 65536u : kMaxDomainSize);
    if (!is_pow2(T_domain) || T_domain > max_dom || k_s > T_domain) {
        return 0u;
    }
    // Resident: inv_A_eval[T_domain] + s_at_x[k_s]; temporary build scratch: a_eval[T_domain].
    const size_t total_elems = sat_add(sat_mul(2u, static_cast<size_t>(T_domain)),
                                       static_cast<size_t>(k_s));
    return sat_align_up_ws(sat_add(sat_mul(total_elems, elem_bytes), 4096u));
}

bool build_sparse_eval_scales_gf8(const SparsePayloadTree<uint8_t>& tree,
                                  uint32_t T_domain,
                                  SparseEvalScales<uint8_t>& out_scales,
                                  Workspace& ws) noexcept {
    return build_sparse_eval_scales_t(tree, T_domain, out_scales, ws);
}
bool build_sparse_eval_scales_gf16(const SparsePayloadTree<uint16_t>& tree,
                                   uint32_t T_domain,
                                   SparseEvalScales<uint16_t>& out_scales,
                                   Workspace& ws) noexcept {
    return build_sparse_eval_scales_t(tree, T_domain, out_scales, ws);
}
bool build_sparse_eval_scales_gf32(const SparsePayloadTree<uint32_t>& tree,
                                   uint32_t T_domain,
                                   SparseEvalScales<uint32_t>& out_scales,
                                   Workspace& ws) noexcept {
    return build_sparse_eval_scales_t(tree, T_domain, out_scales, ws);
}

size_t sparse_payload_eval_scratch_bytes(Tier tier,
                                         uint32_t T_domain,
                                         uint32_t k_s,
                                         size_t slab_bytes) noexcept {
    if (k_s == 0u || slab_bytes == 0u) {
        return 0u;
    }
    const size_t planes = tier_planes(tier);
    if (planes == 0u) {
        return 0u;
    }
    const uint32_t max_dom = (tier == Tier::Tier8)
                                 ? 256u
                                 : ((tier == Tier::Tier16) ? 65536u : kMaxDomainSize);
    if (!is_pow2(T_domain) || T_domain > max_dom || k_s > T_domain) {
        return 0u;
    }
    const size_t row_stride = align_up(slab_bytes, kWorkspaceAlignment);
    if (row_stride == 0u) {
        return kSatMaxWsBytes;
    }
    // w_buf (T_domain rows) + single buf_r per recursion depth (< 2 * next_pow2(k_s) rows).
    const size_t s0 = (k_s <= 1u) ? 0u : next_pow2_size(static_cast<size_t>(k_s));
    if (k_s > 1u && s0 == 0u) {
        return kSatMaxWsBytes;
    }
    const size_t total_rows = sat_add(static_cast<size_t>(T_domain), sat_mul(2u, s0));
    const size_t total = sat_mul(sat_mul(total_rows, planes), row_stride);
    return sat_align_up_ws(sat_add(total, 16384u));
}

bool eval_sparse_payload_slab_gf8(const SparsePayloadTree<uint8_t>& tree,
                                  const SparseEvalScales<uint8_t>& scales,
                                  const uint8_t* in_poly_p0,
                                  size_t in_row_stride,
                                  bool input_is_evals,
                                  uint8_t* const* out_rows,
                                  size_t byte_begin,
                                  size_t byte_end,
                                  Workspace& scratch_ws,
                                  const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end) {
        return true;
    }
    if (!tree.valid() || !scales.valid() || scales.k_s != tree.scalar_tree.num_roots ||
        scales.bound_roots != tree.scalar_tree.roots ||
        scales.bound_poly_pool != tree.scalar_tree.poly_pool ||
        scales.T_domain > FieldTraits<uint8_t>::kMaxFftSize) {
        return false;
    }
    const uint32_t k_s = scales.k_s;
    if (k_s == 0u) {
        return true;
    }
    const bool root_internal = (tree.scalar_tree.left_child[0] != SubproductTree<uint8_t>::kNoChild);
    if (root_internal && tree.node_fft_size[0] != next_pow2(k_s)) {
        return false;
    }
    const uint32_t T_domain = scales.T_domain;
    if (!in_poly_p0 || !out_rows || (T_domain > 1u && in_row_stride < byte_end)) {
        return false;
    }
    for (uint32_t r = 0u; r < k_s; ++r) {
        if (out_rows[r] == nullptr) {
            return false;
        }
    }

    const size_t nbytes = byte_end - byte_begin;
    const size_t local_stride = align_up(nbytes, kWorkspaceAlignment);
    if (local_stride == 0u ||
        static_cast<size_t>(T_domain) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }

    Workspace::Scope scope(scratch_ws);
    uint8_t* w_buf = scratch_ws.alloc<uint8_t>(static_cast<size_t>(T_domain) * local_stride);
    if (!w_buf) {
        return false;
    }
    for (uint32_t z = 0u; z < T_domain; ++z) {
        std::memcpy(w_buf + static_cast<size_t>(z) * local_stride,
                    in_poly_p0 + static_cast<size_t>(z) * in_row_stride + byte_begin,
                    nbytes);
    }

    const uint32_t log_t = floor_log2(T_domain);
    if (!input_is_evals && T_domain > 1u) {
        if (kt != nullptr) {
            kt->fft_gf8(w_buf, local_stride, log_t, uint8_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf8(w_buf, local_stride, log_t, nbytes, false);
        }
    }
    for (uint32_t z = 0u; z < T_domain; ++z) {
        uint8_t* rz = w_buf + static_cast<size_t>(z) * local_stride;
        if (kt != nullptr) {
            kt->scale_gf8(rz, rz, scales.inv_A_eval[z], nbytes);
        } else {
            fallback_scale_gf8(rz, rz, scales.inv_A_eval[z], nbytes);
        }
    }

    const bool elide_root = root_internal && (tree.node_fft_size[0] == T_domain);
    if (!elide_root && T_domain > 1u) {
        if (kt != nullptr) {
            kt->ifft_gf8(w_buf, local_stride, log_t, uint8_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf8(w_buf, local_stride, log_t, nbytes, true);
        }
        apply_reverse_and_sos_keep_plane(w_buf, T_domain, next_pow2(k_s), local_stride, nbytes, kt);
    }

    return eval_sparse_rec_gf8(0u, tree, scales, w_buf, local_stride, T_domain, elide_root,
                               out_rows, byte_begin, nbytes, scratch_ws, kt);
}

bool eval_sparse_payload_slab_gf16(const SparsePayloadTree<uint16_t>& tree,
                                   const SparseEvalScales<uint16_t>& scales,
                                   kernels::ConstPlaneSlab in_poly_slab,
                                   bool input_is_evals,
                                   kernels::PlaneRows out_rows,
                                   size_t byte_begin,
                                   size_t byte_end,
                                   Workspace& scratch_ws,
                                   const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end) {
        return true;
    }
    if (!tree.valid() || !scales.valid() || scales.k_s != tree.scalar_tree.num_roots ||
        scales.bound_roots != tree.scalar_tree.roots ||
        scales.bound_poly_pool != tree.scalar_tree.poly_pool ||
        scales.T_domain > FieldTraits<uint16_t>::kMaxFftSize) {
        return false;
    }
    const uint32_t k_s = scales.k_s;
    if (k_s == 0u) {
        return true;
    }
    const bool root_internal = (tree.scalar_tree.left_child[0] != SubproductTree<uint16_t>::kNoChild);
    if (root_internal && tree.node_fft_size[0] != next_pow2(k_s)) {
        return false;
    }
    const uint32_t T_domain = scales.T_domain;
    if (!in_poly_slab.p[0] || !in_poly_slab.p[1] ||
        (T_domain > 1u && in_poly_slab.row_stride < byte_end) ||
        !validate_plane_rows(out_rows, 2u, k_s, byte_end)) {
        return false;
    }

    const size_t nbytes = byte_end - byte_begin;
    const size_t local_stride = align_up(nbytes, kWorkspaceAlignment);
    if (local_stride == 0u ||
        static_cast<size_t>(T_domain) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(T_domain) * local_stride;

    Workspace::Scope scope(scratch_ws);
    uint8_t* w0 = scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* w1 = scratch_ws.alloc<uint8_t>(plane_bytes);
    if (!w0 || !w1) {
        return false;
    }
    const kernels::PlaneSlab w_slab = kernels::make_slab2(w0, w1, local_stride);

    for (uint32_t z = 0u; z < T_domain; ++z) {
        const size_t doff = static_cast<size_t>(z) * local_stride;
        const size_t soff = static_cast<size_t>(z) * in_poly_slab.row_stride + byte_begin;
        std::memcpy(w0 + doff, in_poly_slab.p[0] + soff, nbytes);
        std::memcpy(w1 + doff, in_poly_slab.p[1] + soff, nbytes);
    }

    const uint32_t log_t = floor_log2(T_domain);
    if (!input_is_evals && T_domain > 1u) {
        if (kt != nullptr) {
            kt->fft_gf16(w_slab, log_t, uint16_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf16(w_slab, log_t, nbytes, false);
        }
    }
    for (uint32_t z = 0u; z < T_domain; ++z) {
        const size_t off = static_cast<size_t>(z) * local_stride;
        if (kt != nullptr) {
            kt->scale_gf16(w0 + off, w1 + off, w0 + off, w1 + off, scales.inv_A_eval[z], nbytes);
        } else {
            fallback_scale_gf16(w0 + off, w1 + off, w0 + off, w1 + off, scales.inv_A_eval[z], nbytes);
        }
    }

    const bool elide_root = root_internal && (tree.node_fft_size[0] == T_domain);
    if (!elide_root && T_domain > 1u) {
        if (kt != nullptr) {
            kt->ifft_gf16(w_slab, log_t, uint16_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf16(w_slab, log_t, nbytes, true);
        }
        const uint32_t keep_root = next_pow2(k_s);
        apply_reverse_and_sos_keep_plane(w0, T_domain, keep_root, local_stride, nbytes, kt);
        apply_reverse_and_sos_keep_plane(w1, T_domain, keep_root, local_stride, nbytes, kt);
    }

    return eval_sparse_rec_gf16(0u, tree, scales, w_slab, T_domain, elide_root,
                                out_rows, byte_begin, nbytes, scratch_ws, kt);
}

bool eval_sparse_payload_slab_gf32(const SparsePayloadTree<uint32_t>& tree,
                                   const SparseEvalScales<uint32_t>& scales,
                                   kernels::ConstPlaneSlab in_poly_slab,
                                   bool input_is_evals,
                                   kernels::PlaneRows out_rows,
                                   size_t byte_begin,
                                   size_t byte_end,
                                   Workspace& scratch_ws,
                                   const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end) {
        return true;
    }
    if (!tree.valid() || !scales.valid() || scales.k_s != tree.scalar_tree.num_roots ||
        scales.bound_roots != tree.scalar_tree.roots ||
        scales.bound_poly_pool != tree.scalar_tree.poly_pool ||
        scales.T_domain > FieldTraits<uint32_t>::kMaxFftSize) {
        return false;
    }
    const uint32_t k_s = scales.k_s;
    if (k_s == 0u) {
        return true;
    }
    const bool root_internal = (tree.scalar_tree.left_child[0] != SubproductTree<uint32_t>::kNoChild);
    if (root_internal && tree.node_fft_size[0] != next_pow2(k_s)) {
        return false;
    }
    const uint32_t T_domain = scales.T_domain;
    if (!in_poly_slab.p[0] || !in_poly_slab.p[1] ||
        !in_poly_slab.p[2] || !in_poly_slab.p[3] ||
        (T_domain > 1u && in_poly_slab.row_stride < byte_end) ||
        !validate_plane_rows(out_rows, 4u, k_s, byte_end)) {
        return false;
    }

    const size_t nbytes = byte_end - byte_begin;
    const size_t local_stride = align_up(nbytes, kWorkspaceAlignment);
    if (local_stride == 0u ||
        static_cast<size_t>(T_domain) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(T_domain) * local_stride;

    Workspace::Scope scope(scratch_ws);
    uint8_t* wp[4]{};
    for (uint32_t q = 0u; q < 4u; ++q) {
        wp[q] = scratch_ws.alloc<uint8_t>(plane_bytes);
        if (!wp[q]) {
            return false;
        }
    }
    const kernels::PlaneSlab w_slab = kernels::make_slab4(wp[0], wp[1], wp[2], wp[3], local_stride);

    for (uint32_t q = 0u; q < 4u; ++q) {
        for (uint32_t z = 0u; z < T_domain; ++z) {
            std::memcpy(wp[q] + static_cast<size_t>(z) * local_stride,
                        in_poly_slab.p[q] + static_cast<size_t>(z) * in_poly_slab.row_stride + byte_begin,
                        nbytes);
        }
    }

    const uint32_t log_t = floor_log2(T_domain);
    if (!input_is_evals && T_domain > 1u) {
        if (kt != nullptr) {
            kt->fft_gf32(w_slab, log_t, uint32_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf32(w_slab, log_t, nbytes, false);
        }
    }
    for (uint32_t z = 0u; z < T_domain; ++z) {
        const size_t off = static_cast<size_t>(z) * local_stride;
        uint8_t* wz[4] = {wp[0] + off, wp[1] + off, wp[2] + off, wp[3] + off};
        const uint8_t* sz[4] = {wz[0], wz[1], wz[2], wz[3]};
        if (kt != nullptr) {
            kt->scale_gf32(wz, sz, scales.inv_A_eval[z], nbytes);
        } else {
            fallback_scale_gf32(wz, sz, scales.inv_A_eval[z], nbytes);
        }
    }

    const bool elide_root = root_internal && (tree.node_fft_size[0] == T_domain);
    if (!elide_root && T_domain > 1u) {
        if (kt != nullptr) {
            kt->ifft_gf32(w_slab, log_t, uint32_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf32(w_slab, log_t, nbytes, true);
        }
        const uint32_t keep_root = next_pow2(k_s);
        for (uint32_t q = 0u; q < 4u; ++q) {
            apply_reverse_and_sos_keep_plane(wp[q], T_domain, keep_root, local_stride, nbytes, kt);
        }
    }

    return eval_sparse_rec_gf32(0u, tree, scales, w_slab, T_domain, elide_root,
                                out_rows, byte_begin, nbytes, scratch_ws, kt);
}

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
namespace detail {

bool test_eval_multipoint_bostan_limit_gf32(const uint32_t* poly,
                                            size_t poly_len,
                                            const SubproductTree<uint32_t>& tree,
                                            uint32_t* out_vals,
                                            Workspace& ws,
                                            size_t fft_limit) noexcept {
    if (tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !out_vals || (poly_len > 0u && !poly)) {
        return false;
    }
    if (tree.node_begin[0] != 0u || tree.node_end[0] != tree.num_roots) {
        return false;
    }
    constexpr uint64_t kFieldCard = field_cardinality<uint32_t>();
    if (static_cast<uint64_t>(poly_len) > kFieldCard) {
        poly_len = static_cast<size_t>(kFieldCard);
    }
    while (poly_len > 0u && poly[poly_len - 1u] == 0u) {
        --poly_len;
    }
    if (poly_len == 0u) {
        std::memset(out_vals, 0, static_cast<size_t>(tree.num_roots) * sizeof(uint32_t));
        return true;
    }
    return eval_multipoint_with_tree_bostan_t(poly, poly_len, tree, out_vals, ws, fft_limit);
}

}  // namespace detail
#endif

}  // namespace cheetah::poly
