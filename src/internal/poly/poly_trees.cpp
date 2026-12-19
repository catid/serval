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
#include "cheetah_compiler.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>

namespace serval::poly {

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
    size_t x = v - 1u;
    for (size_t shift = 1u; shift < sizeof(size_t) * 8u; shift <<= 1u) {
        x |= (x >> shift);
    }
    return x + 1u;
}

// Strict baseline-ISA trailing-zero helpers: emit plain `bsf` (0 `tzcnt` / `rep bsf`
// mnemonics) on GCC and Clang x86-64/x86 at every optimization level, with a portable
// loop fallback on non-x86 or non-GNU/Clang toolchains.
[[nodiscard]] inline uint32_t plain_ctz32(uint32_t x) noexcept {
    if (x == 0u) {
        return 32u;
    }
#if !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
    uint32_t r = 0u;
    __asm__("{bsfl %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x) : "cc");
    return r;
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__))
    return static_cast<uint32_t>(__builtin_ctz(x));
#else
    uint32_t r = 0u;
    while ((x & 1u) == 0u) {
        x >>= 1u;
        ++r;
    }
    return r;
#endif
}

[[nodiscard]] inline uint32_t plain_ctz64(uint64_t x) noexcept {
    if (x == 0u) {
        return 64u;
    }
#if !defined(_M_ARM64EC) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    uint64_t r = 0u;
    __asm__("{bsfq %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x) : "cc");
    return static_cast<uint32_t>(r);
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__))
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t r = 0u;
    while ((x & uint64_t{1u}) == 0u) {
        x >>= 1u;
        ++r;
    }
    return r;
#endif
}

[[nodiscard]] inline uint32_t plain_ctz_size(size_t x) noexcept {
    if constexpr (sizeof(size_t) <= sizeof(uint32_t)) {
        return plain_ctz32(static_cast<uint32_t>(x));
    } else {
        return plain_ctz64(static_cast<uint64_t>(x));
    }
}

[[nodiscard]] constexpr size_t sat_add(size_t a, size_t b) noexcept {
    return (a > kSatMaxWsBytes - b) ? kSatMaxWsBytes : (a + b);
}

[[nodiscard]] inline size_t sat_mul(size_t a, size_t b) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    size_t prod = 0u;
    if (__builtin_mul_overflow(a, b, &prod) || prod > kSatMaxWsBytes) {
        return kSatMaxWsBytes;
    }
    return prod;
#else
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return (a > kSatMaxWsBytes / b) ? kSatMaxWsBytes : (a * b);
#endif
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
                    lch_twiddle_diff(st, plain_ctz32(g))));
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
                    lch_twiddle_diff(st, plain_ctz32(g))));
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

// Verify at compile time that 2D Cantor planar splits log_c in {4, 8, 12, 16} satisfy
// s_c(v_{c+j}) == v_j over GF(2^32) (0x11D / 0x20 / 0x2000), enabling exact row/column
// 2D decomposition for mixed high + low shifts:
//   - log_c = 4:  j = 0..3  (log_m <= 4,  size <= 256)
//   - log_c = 8:  j = 0..7  (log_m <= 8,  size <= 65536; note s_8(v) = u + 1 under 0x11D/0x20)
//   - log_c = 12: j = 0..3  (log_m <= 4,  size <= 65536)
//   - log_c = 16: j = 0..15 (log_m <= 16, size <= 2^32)
constexpr bool verify_2d_cantor_splits_constexpr() noexcept {
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (eval_s_gf32(4u, kTowerBasis[4u + j]) != kTowerBasis[j]) {
            return false;
        }
    }
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (eval_s_gf32(8u, kTowerBasis[8u + j]) != kTowerBasis[j]) {
            return false;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (eval_s_gf32(12u, kTowerBasis[12u + j]) != kTowerBasis[j]) {
            return false;
        }
    }
    for (uint32_t j = 0u; j < 16u; ++j) {
        if (eval_s_gf32(16u, kTowerBasis[16u + j]) != kTowerBasis[j]) {
            return false;
        }
    }
    return true;
}
static_assert(verify_2d_cantor_splits_constexpr(),
              "2D Cantor planar splits log_c in {4, 8, 12, 16} must satisfy s_c(v_{c+j}) == v_j");

void lch_fft_scalar_gf16_loop(uint16_t* buf, uint32_t size, uint32_t q, uint16_t shift) noexcept {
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
                    lch_twiddle_diff(st, plain_ctz32(g))));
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

void lch_ifft_scalar_gf16_loop(uint16_t* buf, uint32_t size, uint32_t q, uint16_t shift) noexcept {
    const auto& tbl = gf16_log_exp_tables();
    for (uint32_t st = 0u; st < q; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint16_t tw = eval_s_gf16(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(tw ^ static_cast<uint16_t>(
                    lch_twiddle_diff(st, plain_ctz32(g))));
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

// Track W-2 [W2-S2]: 2D Cantor planar GF(2^16) scalar FFT/IFFT for non-GFNI SIMD hosts
// (q in [11..16]). Takes caller-owned 2-plane scratch `p0, p1` (4096 B/plane = 8 KiB total)
// so q in [15..16] (log_c = 12 -> M rows of q = 12) reuses the exact same stack memory (P1-3).
// Every planar SIMD call is guaranteed tile_cols >= 64 B (full ZMM / >=2 YMMs).
void lch_gf16_planar_2d_with_scratch(uint16_t* buf,
                                     uint32_t q,
                                     uint16_t shift,
                                     bool inverse,
                                     const KernelTable& kt,
                                     uint8_t* p0,
                                     uint8_t* p1) noexcept {
    const uint32_t log_c = (q >= 15u) ? 12u : 8u;
    const uint32_t C = uint32_t{1u} << log_c;
    const uint32_t log_m = q - log_c;
    const uint32_t M = uint32_t{1u} << log_m;
    const uint32_t max_cols = 4096u / M;
    const uint32_t tile_cols = (max_cols < C) ? max_cols : C;
    const uint16_t top_shift = eval_s_gf16(log_c, shift);
    const kernels::PlaneSlab slab = kernels::make_slab2(p0, p1, tile_cols);
    auto run_top = [&]() noexcept {
        for (uint32_t c0 = 0u; c0 < C; c0 += tile_cols) {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint16_t* src = buf + static_cast<size_t>(r) * C + c0;
                uint8_t* d0 = p0 + static_cast<size_t>(r) * tile_cols;
                uint8_t* d1 = p1 + static_cast<size_t>(r) * tile_cols;
                for (uint32_t c = 0u; c < tile_cols; ++c) {
                    const uint16_t v = src[c];
                    d0[c] = static_cast<uint8_t>(v);
                    d1[c] = static_cast<uint8_t>(v >> 8u);
                }
            }
            if (!inverse) {
                kt.fft_gf16(slab, log_m, top_shift, 0u, tile_cols);
            } else {
                kt.ifft_gf16(slab, log_m, top_shift, 0u, tile_cols);
            }
            for (uint32_t r = 0u; r < M; ++r) {
                uint16_t* dst = buf + static_cast<size_t>(r) * C + c0;
                const uint8_t* s0 = p0 + static_cast<size_t>(r) * tile_cols;
                const uint8_t* s1 = p1 + static_cast<size_t>(r) * tile_cols;
                for (uint32_t c = 0u; c < tile_cols; ++c) {
                    dst[c] = gf16_pack(s0[c], s1[c]);
                }
            }
        }
    };
    auto run_bot = [&]() noexcept {
        if (log_c == 12u) {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint16_t shift_r =
                    static_cast<uint16_t>(shift ^ omega16(static_cast<uint16_t>(r << 12u)));
                lch_gf16_planar_2d_with_scratch(buf + static_cast<size_t>(r) * 4096u, 12u, shift_r,
                                                inverse, kt, p0, p1);
            }
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint16_t shift_r =
                    static_cast<uint16_t>(shift ^ omega16(static_cast<uint16_t>(r << 8u)));
                if (!inverse) {
                    lch_fft_scalar_gf16_loop(buf + static_cast<size_t>(r) * 256u, 256u, 8u,
                                             shift_r);
                } else {
                    lch_ifft_scalar_gf16_loop(buf + static_cast<size_t>(r) * 256u, 256u, 8u,
                                              shift_r);
                }
            }
        }
    };
    if (!inverse) {
        run_top();
        run_bot();
    } else {
        run_bot();
        run_top();
    }
}

CHEETAH_NOINLINE void lch_gf16_planar_2d_dispatch(uint16_t* buf,
                                                  uint32_t q,
                                                  uint16_t shift,
                                                  bool inverse,
                                                  const KernelTable& kt) noexcept {
    alignas(64) uint8_t scratch[8192];
    lch_gf16_planar_2d_with_scratch(buf, q, shift, inverse, kt, scratch, scratch + 4096u);
}

void lch_fft_scalar_gf16_impl(uint16_t* buf, uint32_t size, uint16_t shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > 65536u) {
        return;
    }
    const uint32_t q = floor_log2(size);
    if (q >= 4u) {
        const KernelTable& kt = get_kernels();
        if (kt.lch_fft_1d_gf16 != &::serval::detail::scalar_lch_fft_1d_gf16) {
            if (q >= 5u || kt.isa == IsaLevel::Avx2Gfni || kt.isa == IsaLevel::Neon) {
                kt.lch_fft_1d_gf16(buf, q, shift);
                return;
            }
            if (kt.isa == IsaLevel::Avx512Gfni) {
                const KernelTable& kt2 = get_kernels_for_isa(IsaLevel::Avx2Gfni);
                if (kt2.isa == IsaLevel::Avx2Gfni &&
                    kt2.lch_fft_1d_gf16 != &::serval::detail::scalar_lch_fft_1d_gf16) {
                    kt2.lch_fft_1d_gf16(buf, q, shift);
                    return;
                }
            }
        } else if (q >= 11u && kt.isa != IsaLevel::Scalar) {
            lch_gf16_planar_2d_dispatch(buf, q, shift, false, kt);
            return;
        }
    }
    lch_fft_scalar_gf16_loop(buf, size, q, shift);
}

void lch_ifft_scalar_gf16_impl(uint16_t* buf, uint32_t size, uint16_t shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > 65536u) {
        return;
    }
    const uint32_t q = floor_log2(size);
    if (q >= 4u) {
        const KernelTable& kt = get_kernels();
        if (kt.lch_ifft_1d_gf16 != &::serval::detail::scalar_lch_ifft_1d_gf16) {
            if (q >= 5u || kt.isa == IsaLevel::Avx2Gfni || kt.isa == IsaLevel::Neon) {
                kt.lch_ifft_1d_gf16(buf, q, shift);
                return;
            }
            if (kt.isa == IsaLevel::Avx512Gfni) {
                const KernelTable& kt2 = get_kernels_for_isa(IsaLevel::Avx2Gfni);
                if (kt2.isa == IsaLevel::Avx2Gfni &&
                    kt2.lch_ifft_1d_gf16 != &::serval::detail::scalar_lch_ifft_1d_gf16) {
                    kt2.lch_ifft_1d_gf16(buf, q, shift);
                    return;
                }
            }
        } else if (q >= 11u && kt.isa != IsaLevel::Scalar) {
            lch_gf16_planar_2d_dispatch(buf, q, shift, true, kt);
            return;
        }
    }
    lch_ifft_scalar_gf16_loop(buf, size, q, shift);
}

// Wave B-3A W1: GF(2^32) -> GF(2^16) decoupled 1D SIMD FFT/IFFT whenever
// 16 <= size <= 65536 and (shift >> 16) == 0.
// Every twiddle lies strictly in GF(2^16), so (lo16, hi16) decouple identically.
// Non-nested CHEETAH_NOINLINE helpers cap the explicit stack scratch-array budget at <= 16 KiB
// (1 KiB for size <= 256; 16 KiB for size <= 4096; 2D Cantor decomposition using 16 KiB planar
// top stages + 16 KiB 4096-pt bottom chunks for size in {8192, 16384, 32768, 65536}).
constexpr uint32_t kGf32DecoupleSmallCap = 256u;
constexpr uint32_t kGf32DecoupleChunkLog = 12u;
constexpr uint32_t kGf32DecoupleChunkSize = uint32_t{1u} << kGf32DecoupleChunkLog;  // 4096
constexpr uint32_t kGf32TopTileCols = 256u;

template <uint32_t kCap>
CHEETAH_NOINLINE void lch_gf32_decoupled_chunk_t(uint32_t* buf,
                                                 uint32_t size,
                                                 uint16_t shift16,
                                                 bool in_gf16,
                                                 bool inverse) noexcept {
    alignas(64) uint16_t lo[kCap];
    alignas(64) uint16_t hi[kCap];
    uint16_t hi_or = 0u;
    if (in_gf16) {
        for (uint32_t i = 0u; i < size; ++i) {
            lo[i] = gf32_lo16(buf[i]);
        }
    } else {
        for (uint32_t i = 0u; i < size; ++i) {
            const uint32_t v = buf[i];
            lo[i] = gf32_lo16(v);
            const uint16_t h = gf32_hi16(v);
            hi[i] = h;
            hi_or = static_cast<uint16_t>(hi_or | h);
        }
    }
    if (!inverse) {
        lch_fft_scalar_gf16_impl(lo, size, shift16);
    } else {
        lch_ifft_scalar_gf16_impl(lo, size, shift16);
    }
    if (in_gf16 || hi_or == 0u) {
        for (uint32_t i = 0u; i < size; ++i) {
            buf[i] = static_cast<uint32_t>(lo[i]);
        }
        return;
    }
    if (!inverse) {
        lch_fft_scalar_gf16_impl(hi, size, shift16);
    } else {
        lch_ifft_scalar_gf16_impl(hi, size, shift16);
    }
    for (uint32_t i = 0u; i < size; ++i) {
        buf[i] = gf32_pack(lo[i], hi[i]);
    }
}

template <uint32_t kCap>
CHEETAH_NOINLINE void lch_gf32_from_gf16_chunk_t(const uint16_t* in_poly16,
                                                 uint32_t* out32,
                                                 uint32_t size,
                                                 uint16_t shift16) noexcept {
    alignas(64) uint16_t lo[kCap];
    std::memcpy(lo, in_poly16, static_cast<size_t>(size) * sizeof(uint16_t));
    lch_fft_scalar_gf16_impl(lo, size, shift16);
    for (uint32_t i = 0u; i < size; ++i) {
        out32[i] = static_cast<uint32_t>(lo[i]);
    }
}

// Top log_m = q - 12 stages (M <= 16 rows x 4096 cols) via 16 column tiles of 256 bytes,
// using planar kt.{fft,ifft}_gf16 with shift = eval_s_gf16(12, shift16).
// Returns true iff every element across all 16 tiles had hi16 == 0 (safe to skip hi16 in bottom chunks).
CHEETAH_NOINLINE bool lch_gf32_top_stages_planar_gf16(uint32_t* buf,
                                                      uint32_t log_m,
                                                      uint16_t shift16,
                                                      bool in_gf16,
                                                      bool inverse,
                                                      const KernelTable& kt) noexcept {
    const uint32_t M = uint32_t{1u} << log_m;  // 2, 4, 8, or 16
    const uint16_t top_shift = eval_s_gf16(kGf32DecoupleChunkLog, shift16);
    alignas(64) uint8_t p0[16u * kGf32TopTileCols];
    alignas(64) uint8_t p1[16u * kGf32TopTileCols];
    alignas(64) uint8_t p2[16u * kGf32TopTileCols];
    alignas(64) uint8_t p3[16u * kGf32TopTileCols];
    const kernels::PlaneSlab s_lo = kernels::make_slab2(p0, p1, kGf32TopTileCols);
    const kernels::PlaneSlab s_hi = kernels::make_slab2(p2, p3, kGf32TopTileCols);
    uint16_t all_hi_or = 0u;

    for (uint32_t c0 = 0u; c0 < kGf32DecoupleChunkSize; c0 += kGf32TopTileCols) {
        uint16_t tile_hi_or = 0u;
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t* src = buf + static_cast<size_t>(r) * kGf32DecoupleChunkSize + c0;
            const size_t roff = static_cast<size_t>(r) * kGf32TopTileCols;
            uint8_t* d0 = p0 + roff;
            uint8_t* d1 = p1 + roff;
            if (in_gf16) {
                for (uint32_t c = 0u; c < kGf32TopTileCols; ++c) {
                    const uint32_t v = src[c];
                    d0[c] = static_cast<uint8_t>(v);
                    d1[c] = static_cast<uint8_t>(v >> 8u);
                }
            } else {
                uint8_t* d2 = p2 + roff;
                uint8_t* d3 = p3 + roff;
                for (uint32_t c = 0u; c < kGf32TopTileCols; ++c) {
                    const uint32_t v = src[c];
                    d0[c] = static_cast<uint8_t>(v);
                    d1[c] = static_cast<uint8_t>(v >> 8u);
                    const uint16_t h = gf32_hi16(v);
                    tile_hi_or = static_cast<uint16_t>(tile_hi_or | h);
                    d2[c] = static_cast<uint8_t>(h);
                    d3[c] = static_cast<uint8_t>(h >> 8u);
                }
            }
        }
        all_hi_or = static_cast<uint16_t>(all_hi_or | tile_hi_or);

        if (!inverse) {
            kt.fft_gf16(s_lo, log_m, top_shift, 0u, kGf32TopTileCols);
        } else {
            kt.ifft_gf16(s_lo, log_m, top_shift, 0u, kGf32TopTileCols);
        }

        const bool skip_hi = in_gf16 || (tile_hi_or == 0u);
        if (!skip_hi) {
            if (!inverse) {
                kt.fft_gf16(s_hi, log_m, top_shift, 0u, kGf32TopTileCols);
            } else {
                kt.ifft_gf16(s_hi, log_m, top_shift, 0u, kGf32TopTileCols);
            }
        }

        for (uint32_t r = 0u; r < M; ++r) {
            uint32_t* dst = buf + static_cast<size_t>(r) * kGf32DecoupleChunkSize + c0;
            const size_t roff = static_cast<size_t>(r) * kGf32TopTileCols;
            const uint8_t* s0 = p0 + roff;
            const uint8_t* s1 = p1 + roff;
            if (skip_hi) {
                for (uint32_t c = 0u; c < kGf32TopTileCols; ++c) {
                    dst[c] = static_cast<uint32_t>(s0[c]) | (static_cast<uint32_t>(s1[c]) << 8u);
                }
            } else {
                const uint8_t* s2 = p2 + roff;
                const uint8_t* s3 = p3 + roff;
                for (uint32_t c = 0u; c < kGf32TopTileCols; ++c) {
                    dst[c] = gf32_pack4(s0[c], s1[c], s2[c], s3[c]);
                }
            }
        }
    }
    return in_gf16 || (all_hi_or == 0u);
}

void lch_gf32_decoupled_dispatch(uint32_t* buf,
                                 uint32_t size,
                                 uint32_t q,
                                 uint16_t shift16,
                                 bool in_gf16,
                                 bool inverse,
                                 const KernelTable& kt) noexcept {
    if (size <= kGf32DecoupleSmallCap) {
        lch_gf32_decoupled_chunk_t<kGf32DecoupleSmallCap>(buf, size, shift16, in_gf16, inverse);
        return;
    }
    if (size <= kGf32DecoupleChunkSize) {
        lch_gf32_decoupled_chunk_t<kGf32DecoupleChunkSize>(buf, size, shift16, in_gf16, inverse);
        return;
    }
    const uint32_t log_m = q - kGf32DecoupleChunkLog;
    const uint32_t M = uint32_t{1u} << log_m;
    if (!inverse) {
        const bool all_hi_zero =
            lch_gf32_top_stages_planar_gf16(buf, log_m, shift16, in_gf16, false, kt);
        for (uint32_t b = 0u; b < M; ++b) {
            const uint16_t shift_b = static_cast<uint16_t>(
                shift16 ^ omega16(static_cast<uint16_t>(b << kGf32DecoupleChunkLog)));
            lch_gf32_decoupled_chunk_t<kGf32DecoupleChunkSize>(
                buf + static_cast<size_t>(b) * kGf32DecoupleChunkSize,
                kGf32DecoupleChunkSize, shift_b, all_hi_zero, false);
        }
    } else {
        for (uint32_t b = 0u; b < M; ++b) {
            const uint16_t shift_b = static_cast<uint16_t>(
                shift16 ^ omega16(static_cast<uint16_t>(b << kGf32DecoupleChunkLog)));
            lch_gf32_decoupled_chunk_t<kGf32DecoupleChunkSize>(
                buf + static_cast<size_t>(b) * kGf32DecoupleChunkSize,
                kGf32DecoupleChunkSize, shift_b, in_gf16, true);
        }
        (void)lch_gf32_top_stages_planar_gf16(buf, log_m, shift16, in_gf16, true, kt);
    }
}

void lch_fft_scalar_gf32_loop(uint32_t* buf, uint32_t size, uint32_t q, uint32_t shift, bool in_gf16) noexcept;
void lch_ifft_scalar_gf32_loop(uint32_t* buf, uint32_t size, uint32_t q, uint32_t shift) noexcept;

// Track W-2 [W2-S2]: 2D Cantor planar GF(2^32) scalar FFT/IFFT for q in [11..16]:
//   - High-shift ((shift >> 16) != 0) on ALL SIMD ISAs.
//   - Low-shift  ((shift >> 16) == 0) on non-GFNI SIMD ISAs (decouples (p0,p1) & (p2,p3)
//     via kt.{fft,ifft}_gf16 directly without nested stack buffers!).
// Takes caller-owned 4-plane scratch `p0..p3` (4096 B/plane = 16 KiB total) so q in [15..16]
// (log_c = 12 -> M rows of q = 12) reuses the exact same <= 16 KiB stack buffer with zero
// nesting (P1-3). Every planar SIMD call is guaranteed tile_cols >= 64 B (full ZMM / >=2 YMMs).
void lch_gf32_planar_2d_with_scratch(uint32_t* buf,
                                     uint32_t q,
                                     uint32_t shift,
                                     bool in_gf16,
                                     bool inverse,
                                     const KernelTable& kt,
                                     uint8_t* p0,
                                     uint8_t* p1,
                                     uint8_t* p2,
                                     uint8_t* p3) noexcept {
    const bool low_shift = ((shift >> 16u) == 0u);
    const uint32_t log_c = (q >= 15u) ? 12u : 8u;
    const uint32_t C = uint32_t{1u} << log_c;
    const uint32_t log_m = q - log_c;
    const uint32_t M = uint32_t{1u} << log_m;
    const uint32_t max_cols = 4096u / M;
    const uint32_t tile_cols = (max_cols < C) ? max_cols : C;
    const uint32_t top_shift = eval_s_gf32(log_c, shift);
    const bool top_low = ((top_shift >> 16u) == 0u);
    const kernels::PlaneSlab s_lo = kernels::make_slab2(p0, p1, tile_cols);
    const kernels::PlaneSlab s_hi = kernels::make_slab2(p2, p3, tile_cols);
    const kernels::PlaneSlab s_all = kernels::make_slab4(p0, p1, p2, p3, tile_cols);

    auto run_top = [&](bool cur_in_gf16) noexcept -> bool {
        uint16_t all_hi_or = 0u;
        for (uint32_t c0 = 0u; c0 < C; c0 += tile_cols) {
            uint16_t tile_hi_or = 0u;
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t* src = buf + static_cast<size_t>(r) * C + c0;
                const size_t roff = static_cast<size_t>(r) * tile_cols;
                uint8_t* d0 = p0 + roff;
                uint8_t* d1 = p1 + roff;
                uint8_t* d2 = p2 + roff;
                uint8_t* d3 = p3 + roff;
                if (cur_in_gf16) {
                    for (uint32_t c = 0u; c < tile_cols; ++c) {
                        const uint32_t v = src[c];
                        d0[c] = static_cast<uint8_t>(v);
                        d1[c] = static_cast<uint8_t>(v >> 8u);
                    }
                    if (!top_low) {
                        std::memset(d2, 0, tile_cols);
                        std::memset(d3, 0, tile_cols);
                    }
                } else {
                    for (uint32_t c = 0u; c < tile_cols; ++c) {
                        const uint32_t v = src[c];
                        d0[c] = static_cast<uint8_t>(v);
                        d1[c] = static_cast<uint8_t>(v >> 8u);
                        const uint16_t h = gf32_hi16(v);
                        tile_hi_or = static_cast<uint16_t>(tile_hi_or | h);
                        d2[c] = static_cast<uint8_t>(h);
                        d3[c] = static_cast<uint8_t>(h >> 8u);
                    }
                }
            }
            all_hi_or = static_cast<uint16_t>(all_hi_or | tile_hi_or);
            const bool tile_out_gf16 = top_low && (cur_in_gf16 || tile_hi_or == 0u);
            if (top_low) {
                const uint16_t ts16 = static_cast<uint16_t>(top_shift);
                if (!inverse) {
                    kt.fft_gf16(s_lo, log_m, ts16, 0u, tile_cols);
                    if (!tile_out_gf16) {
                        kt.fft_gf16(s_hi, log_m, ts16, 0u, tile_cols);
                    }
                } else {
                    kt.ifft_gf16(s_lo, log_m, ts16, 0u, tile_cols);
                    if (!tile_out_gf16) {
                        kt.ifft_gf16(s_hi, log_m, ts16, 0u, tile_cols);
                    }
                }
            } else {
                if (!inverse) {
                    kt.fft_gf32(s_all, log_m, top_shift, 0u, tile_cols);
                } else {
                    kt.ifft_gf32(s_all, log_m, top_shift, 0u, tile_cols);
                }
            }
            for (uint32_t r = 0u; r < M; ++r) {
                uint32_t* dst = buf + static_cast<size_t>(r) * C + c0;
                const size_t roff = static_cast<size_t>(r) * tile_cols;
                const uint8_t* sp0 = p0 + roff;
                const uint8_t* sp1 = p1 + roff;
                if (tile_out_gf16) {
                    for (uint32_t c = 0u; c < tile_cols; ++c) {
                        dst[c] = static_cast<uint32_t>(sp0[c]) |
                                 (static_cast<uint32_t>(sp1[c]) << 8u);
                    }
                } else {
                    const uint8_t* sp2 = p2 + roff;
                    const uint8_t* sp3 = p3 + roff;
                    for (uint32_t c = 0u; c < tile_cols; ++c) {
                        dst[c] = gf32_pack4(sp0[c], sp1[c], sp2[c], sp3[c]);
                    }
                }
            }
        }
        return top_low && (cur_in_gf16 || all_hi_or == 0u);
    };
    auto run_bot = [&](bool bot_in_gf16) noexcept {
        if (log_c == 12u) {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t shift_r = shift ^ omega32(r << 12u);
                lch_gf32_planar_2d_with_scratch(buf + static_cast<size_t>(r) * 4096u, 12u, shift_r,
                                                bot_in_gf16, inverse, kt, p0, p1, p2, p3);
            }
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t shift_r = shift ^ omega32(r << 8u);
                if (!inverse) {
                    lch_fft_scalar_gf32_loop(buf + static_cast<size_t>(r) * 256u, 256u, 8u, shift_r,
                                             bot_in_gf16);
                } else {
                    lch_ifft_scalar_gf32_loop(buf + static_cast<size_t>(r) * 256u, 256u, 8u,
                                              shift_r);
                }
            }
        }
    };
    if (!inverse) {
        const bool bot_in_gf16 = run_top(in_gf16);
        run_bot(bot_in_gf16 && low_shift);
    } else {
        run_bot(false);
        (void)run_top(in_gf16 && low_shift);
    }
}

CHEETAH_NOINLINE void lch_gf32_planar_2d_dispatch(uint32_t* buf,
                                                  uint32_t q,
                                                  uint32_t shift,
                                                  bool in_gf16,
                                                  bool inverse,
                                                  const KernelTable& kt) noexcept {
    alignas(64) uint8_t scratch[16384];
    lch_gf32_planar_2d_with_scratch(buf, q, shift, in_gf16, inverse, kt,
                                    scratch, scratch + 4096u, scratch + 8192u, scratch + 12288u);
}

void lch_fft_scalar_gf32_impl(uint32_t* buf, uint32_t size, uint32_t shift, bool in_gf16) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > FieldTraits<uint32_t>::kMaxFftSize) {
        return;
    }
    const uint32_t q = floor_log2(size);
    if (q == 0u || q > FieldTraits<uint32_t>::kMaxDim) {
        return;
    }
    if (q >= 4u && size <= 65536u) {
        const KernelTable& kt = get_kernels();
        if ((shift >> 16u) == 0u) {
            if (kt.lch_fft_1d_gf16 != &::serval::detail::scalar_lch_fft_1d_gf16) {
                lch_gf32_decoupled_dispatch(
                    buf, size, q, static_cast<uint16_t>(shift), in_gf16, false, kt);
                return;
            }
            if (q >= 11u && kt.isa != IsaLevel::Scalar) {
                lch_gf32_planar_2d_dispatch(buf, q, shift, in_gf16, false, kt);
                return;
            }
        } else if (q >= 11u && kt.isa != IsaLevel::Scalar) {
            lch_gf32_planar_2d_dispatch(buf, q, shift, in_gf16, false, kt);
            return;
        }
    }
    lch_fft_scalar_gf32_loop(buf, size, q, shift, in_gf16);
}

void lch_fft_scalar_gf32_loop(uint32_t* buf, uint32_t size, uint32_t q, uint32_t shift, bool in_gf16) noexcept {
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
                        tw ^= lch_twiddle_diff(st, plain_ctz32(g));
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
                    tw ^= lch_twiddle_diff(st, plain_ctz32(g));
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
                tw ^= lch_twiddle_diff(st, plain_ctz32(g));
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
    if (q >= 4u && size <= 65536u) {
        const KernelTable& kt = get_kernels();
        if ((shift >> 16u) == 0u) {
            if (kt.lch_ifft_1d_gf16 != &::serval::detail::scalar_lch_ifft_1d_gf16) {
                lch_gf32_decoupled_dispatch(
                    buf, size, q, static_cast<uint16_t>(shift), false, true, kt);
                return;
            }
            if (q >= 11u && kt.isa != IsaLevel::Scalar) {
                lch_gf32_planar_2d_dispatch(buf, q, shift, false, true, kt);
                return;
            }
        } else if (q >= 11u && kt.isa != IsaLevel::Scalar) {
            lch_gf32_planar_2d_dispatch(buf, q, shift, false, true, kt);
            return;
        }
    }
    lch_ifft_scalar_gf32_loop(buf, size, q, shift);
}

void lch_ifft_scalar_gf32_loop(uint32_t* buf, uint32_t size, uint32_t q, uint32_t shift) noexcept {
    const auto& tbl = gf16_log_exp_tables();
    const uint32_t log_beta = tbl.log_table[kTower32Beta];

    for (uint32_t st = 0u; st < q; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint32_t tw = eval_s_gf32(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, plain_ctz32(g));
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

// Contiguous recursive zero-scratch in-place novel-basis formal derivative:
// For H = floor_pow2(len - 1) < len <= 2*H, write P(X) = P_0(X) + s_k(X) P_1(X).
// Since s_k'(X) == 1, P'(X) = (P_0'(X) ^ P_1(X)) + s_k(X) P_1'(X).
// Every XOR span [0, tail) vs [H, H + tail) is strictly disjoint -> SIMD `kt.xor_buf`!
template <typename T>
inline void deriv_xor_elems_t(T* dst,
                              const T* src,
                              size_t count,
                              const KernelTable& kt) noexcept {
    static_assert(std::is_same_v<uint8_t, unsigned char>,
                  "uint8_t must be unsigned char for byte-aliasing kt.xor_buf");
    const size_t nbytes = count * sizeof(T);
    if (nbytes >= 64u) {
        kt.xor_buf(reinterpret_cast<uint8_t*>(dst),
                   reinterpret_cast<const uint8_t*>(src), nbytes);
        return;
    }
    for (size_t i = 0u; i < count; ++i) {
        dst[i] = static_cast<T>(dst[i] ^ src[i]);
    }
}

template <typename T>
void deriv_novel_rec_t(T* poly, size_t len, const KernelTable& kt) noexcept {
    if (len <= 1u) {
        if (len == 1u) {
            poly[0] = 0u;
        }
        return;
    }
    if (len == 2u) {
        poly[0] = poly[1];
        poly[1] = 0u;
        return;
    }
    if (len == 4u) {
        const T p1 = poly[1];
        const T p2 = poly[2];
        const T p3 = poly[3];
        poly[0] = static_cast<T>(p1 ^ p2);
        poly[1] = p3;
        poly[2] = p3;
        poly[3] = 0u;
        return;
    }
    size_t H = size_t{1u};
    while ((H << 1u) != 0u && (H << 1u) < len) {
        H <<= 1u;
    }
    const size_t tail = len - H;
    deriv_novel_rec_t(poly, H, kt);
    deriv_xor_elems_t(poly, poly + H, tail, kt);
    deriv_novel_rec_t(poly + H, tail, kt);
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
    if (len == 2u) {
        poly[0] = poly[1];
        poly[1] = 0u;
        return;
    }
    if (len == 4u) {
        const T p1 = poly[1];
        const T p2 = poly[2];
        const T p3 = poly[3];
        poly[0] = static_cast<T>(p1 ^ p2);
        poly[1] = p3;
        poly[2] = p3;
        poly[3] = 0u;
        return;
    }
    if (len > std::numeric_limits<size_t>::max() / sizeof(T)) {
        return;
    }
    const KernelTable& kt = get_kernels();
    deriv_novel_rec_t(poly, len, kt);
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
    uint32_t first_b = plain_ctz_size(rem);
    T acc = stack[first_b];
    rem &= (rem - 1u);
    while (rem != 0u) {
        const uint32_t b = plain_ctz_size(rem);
        acc = static_cast<T>(stack[b] ^ FieldTraits<T>::mul(sx[b], acc));
        rem &= (rem - 1u);
    }
    return acc;
}

// Pure-XOR in-place novel <-> monomial conversion via blocked Taylor / Lucas-Zeta
// divide-and-conquer (EXP-7 / S6, +0 B scratch, -50.77% XOR count at N = 65,536):
//   s_j(x) = x^{2^j} ^ XOR_{r < j : (r & j) == r} x^{2^r}.
// Every span passed to `basis_xor_elems_t` is strictly disjoint (`L >= 1 => D >= 2 =>
// q = half / D <= half / 2 <= shift = half - q`), so SIMD `KernelTable::xor_buf` is
// 100% alias-free for contiguous spans >= 64 bytes while tiny leaf blocks (n <= 16)
// run branchless register XORs with zero call overhead.
template <typename T>
inline void basis_xor_elems_t(T* dst,
                              const T* src,
                              size_t count,
                              const KernelTable& kt) noexcept {
    static_assert(std::is_same_v<uint8_t, unsigned char>,
                  "uint8_t must be unsigned char for byte-aliasing kt.xor_buf");
    const size_t nbytes = count * sizeof(T);
    if (nbytes >= 64u) {
        kt.xor_buf(reinterpret_cast<uint8_t*>(dst),
                   reinterpret_cast<const uint8_t*>(src), nbytes);
        return;
    }
    for (size_t i = 0u; i < count; ++i) {
        dst[i] = static_cast<T>(dst[i] ^ src[i]);
    }
}

template <typename T>
inline void c2m_leaf4_t(T* c) noexcept {
    const T v2 = c[2];
    const T v3 = c[3];
    c[1] = static_cast<T>(c[1] ^ v2);
    c[2] = static_cast<T>(v2 ^ v3);
}

template <typename T>
inline void m2c_leaf4_t(T* c) noexcept {
    const T v2 = static_cast<T>(c[2] ^ c[3]);
    c[2] = v2;
    c[1] = static_cast<T>(c[1] ^ v2);
}

template <typename T>
inline void c2m_leaf8_t(T* c) noexcept {
    c[1] = static_cast<T>(c[1] ^ c[2]);
    c[2] = static_cast<T>(c[2] ^ c[3]);
    c[5] = static_cast<T>(c[5] ^ c[6]);
    c[6] = static_cast<T>(c[6] ^ c[7]);
    c[1] = static_cast<T>(c[1] ^ c[4]);
    c[2] = static_cast<T>(c[2] ^ c[5]);
    c[3] = static_cast<T>(c[3] ^ c[6]);
    c[4] = static_cast<T>(c[4] ^ c[7]);
}

template <typename T>
inline void m2c_leaf8_t(T* c) noexcept {
    c[4] = static_cast<T>(c[4] ^ c[7]);
    c[1] = static_cast<T>(c[1] ^ c[4]);
    c[2] = static_cast<T>(c[2] ^ c[5]);
    c[3] = static_cast<T>(c[3] ^ c[6]);
    c[2] = static_cast<T>(c[2] ^ c[3]);
    c[1] = static_cast<T>(c[1] ^ c[2]);
    c[6] = static_cast<T>(c[6] ^ c[7]);
    c[5] = static_cast<T>(c[5] ^ c[6]);
}

template <typename T>
inline void c2m_leaf16_t(T* c) noexcept {
    if constexpr (std::endian::native == std::endian::little && sizeof(T) == 1u) {
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        std::memcpy(&lo, c, 8u);
        std::memcpy(&hi, c + 8u, 8u);
        lo ^= (lo >> 8u) & 0x0000FF000000FF00ull;
        lo ^= (lo >> 8u) & 0x00FF000000FF0000ull;
        hi ^= (hi >> 8u) & 0x0000FF000000FF00ull;
        hi ^= (hi >> 8u) & 0x00FF000000FF0000ull;
        lo ^= (hi << 32u);
        hi ^= (hi >> 32u);
        lo ^= ((lo >> 32u) << 8u);
        hi ^= ((hi >> 32u) << 8u);
        lo ^= (hi << 16u);
        hi ^= (hi >> 48u);
        std::memcpy(c, &lo, 8u);
        std::memcpy(c + 8u, &hi, 8u);
        return;
    } else if constexpr (std::endian::native == std::endian::little && sizeof(T) == 2u) {
        uint64_t w0 = 0u;
        uint64_t w1 = 0u;
        uint64_t w2 = 0u;
        uint64_t w3 = 0u;
        std::memcpy(&w0, c, 8u);
        std::memcpy(&w1, c + 4u, 8u);
        std::memcpy(&w2, c + 8u, 8u);
        std::memcpy(&w3, c + 12u, 8u);
        w0 ^= (w0 >> 16u) & 0x00000000FFFF0000ull;
        w0 ^= (w0 >> 16u) & 0x0000FFFF00000000ull;
        w1 ^= (w1 >> 16u) & 0x00000000FFFF0000ull;
        w1 ^= (w1 >> 16u) & 0x0000FFFF00000000ull;
        w2 ^= (w2 >> 16u) & 0x00000000FFFF0000ull;
        w2 ^= (w2 >> 16u) & 0x0000FFFF00000000ull;
        w3 ^= (w3 >> 16u) & 0x00000000FFFF0000ull;
        w3 ^= (w3 >> 16u) & 0x0000FFFF00000000ull;
        w1 ^= w2;
        w2 ^= w3;
        w0 ^= (w1 << 16u);
        w1 ^= (w1 >> 48u);
        w2 ^= (w3 << 16u);
        w3 ^= (w3 >> 48u);
        w0 ^= (w2 << 32u);
        w1 ^= (w2 >> 32u) | (w3 << 32u);
        w2 ^= (w3 >> 32u);
        std::memcpy(c, &w0, 8u);
        std::memcpy(c + 4u, &w1, 8u);
        std::memcpy(c + 8u, &w2, 8u);
        std::memcpy(c + 12u, &w3, 8u);
        return;
    } else if constexpr (std::endian::native == std::endian::little && sizeof(T) == 4u) {
        uint64_t w0 = 0u;
        uint64_t w1 = 0u;
        uint64_t w2 = 0u;
        uint64_t w3 = 0u;
        uint64_t w4 = 0u;
        uint64_t w5 = 0u;
        uint64_t w6 = 0u;
        uint64_t w7 = 0u;
        std::memcpy(&w0, c, 8u);
        std::memcpy(&w1, c + 2u, 8u);
        std::memcpy(&w2, c + 4u, 8u);
        std::memcpy(&w3, c + 6u, 8u);
        std::memcpy(&w4, c + 8u, 8u);
        std::memcpy(&w5, c + 10u, 8u);
        std::memcpy(&w6, c + 12u, 8u);
        std::memcpy(&w7, c + 14u, 8u);
        w0 ^= (w1 << 32u);
        w1 ^= (w1 >> 32u);
        w2 ^= (w3 << 32u);
        w3 ^= (w3 >> 32u);
        w4 ^= (w5 << 32u);
        w5 ^= (w5 >> 32u);
        w6 ^= (w7 << 32u);
        w7 ^= (w7 >> 32u);
        w2 ^= w4;
        w3 ^= w5;
        w4 ^= w6;
        w5 ^= w7;
        w0 ^= (w2 << 32u);
        w1 ^= (w2 >> 32u) | (w3 << 32u);
        w2 ^= (w3 >> 32u);
        w4 ^= (w6 << 32u);
        w5 ^= (w6 >> 32u) | (w7 << 32u);
        w6 ^= (w7 >> 32u);
        w1 ^= w4;
        w2 ^= w5;
        w3 ^= w6;
        w4 ^= w7;
        std::memcpy(c, &w0, 8u);
        std::memcpy(c + 2u, &w1, 8u);
        std::memcpy(c + 4u, &w2, 8u);
        std::memcpy(c + 6u, &w3, 8u);
        std::memcpy(c + 8u, &w4, 8u);
        std::memcpy(c + 10u, &w5, 8u);
        std::memcpy(c + 12u, &w6, 8u);
        std::memcpy(c + 14u, &w7, 8u);
        return;
    } else {
        c2m_leaf4_t(c);
        c2m_leaf4_t(c + 4u);
        c2m_leaf4_t(c + 8u);
        c2m_leaf4_t(c + 12u);
        for (size_t i = 0u; i < 4u; ++i) {
            c[4u + i] = static_cast<T>(c[4u + i] ^ c[8u + i]);
        }
        for (size_t i = 0u; i < 4u; ++i) {
            c[8u + i] = static_cast<T>(c[8u + i] ^ c[12u + i]);
        }
        for (size_t i = 0u; i < 3u; ++i) {
            c[1u + i] = static_cast<T>(c[1u + i] ^ c[4u + i]);
        }
        c[4] = static_cast<T>(c[4] ^ c[7]);
        for (size_t i = 0u; i < 3u; ++i) {
            c[9u + i] = static_cast<T>(c[9u + i] ^ c[12u + i]);
        }
        c[12] = static_cast<T>(c[12] ^ c[15]);
        for (size_t i = 0u; i < 6u; ++i) {
            c[2u + i] = static_cast<T>(c[2u + i] ^ c[8u + i]);
        }
        c[8] = static_cast<T>(c[8] ^ c[14]);
        c[9] = static_cast<T>(c[9] ^ c[15]);
    }
}

template <typename T>
inline void m2c_leaf16_t(T* c) noexcept {
    if constexpr (std::endian::native == std::endian::little && sizeof(T) == 1u) {
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        std::memcpy(&lo, c, 8u);
        std::memcpy(&hi, c + 8u, 8u);
        hi ^= (hi >> 48u);
        lo ^= (hi << 16u);
        lo ^= (lo >> 24u) & 0x000000FF00000000ull;
        lo ^= (lo >> 24u) & 0x00000000FFFFFF00ull;
        hi ^= (hi >> 24u) & 0x000000FF00000000ull;
        hi ^= (hi >> 24u) & 0x00000000FFFFFF00ull;
        hi ^= (hi >> 32u);
        lo ^= (hi << 32u);
        lo ^= (lo >> 8u) & 0x00FF000000FF0000ull;
        lo ^= (lo >> 8u) & 0x0000FF000000FF00ull;
        hi ^= (hi >> 8u) & 0x00FF000000FF0000ull;
        hi ^= (hi >> 8u) & 0x0000FF000000FF00ull;
        std::memcpy(c, &lo, 8u);
        std::memcpy(c + 8u, &hi, 8u);
        return;
    } else if constexpr (std::endian::native == std::endian::little && sizeof(T) == 2u) {
        uint64_t w0 = 0u;
        uint64_t w1 = 0u;
        uint64_t w2 = 0u;
        uint64_t w3 = 0u;
        std::memcpy(&w0, c, 8u);
        std::memcpy(&w1, c + 4u, 8u);
        std::memcpy(&w2, c + 8u, 8u);
        std::memcpy(&w3, c + 12u, 8u);
        w2 ^= (w3 >> 32u);
        w1 ^= (w2 >> 32u) | (w3 << 32u);
        w0 ^= (w2 << 32u);
        w1 ^= (w1 >> 48u);
        w0 ^= (w1 << 16u);
        w3 ^= (w3 >> 48u);
        w2 ^= (w3 << 16u);
        w2 ^= w3;
        w1 ^= w2;
        w0 ^= (w0 >> 16u) & 0x0000FFFF00000000ull;
        w0 ^= (w0 >> 16u) & 0x00000000FFFF0000ull;
        w1 ^= (w1 >> 16u) & 0x0000FFFF00000000ull;
        w1 ^= (w1 >> 16u) & 0x00000000FFFF0000ull;
        w2 ^= (w2 >> 16u) & 0x0000FFFF00000000ull;
        w2 ^= (w2 >> 16u) & 0x00000000FFFF0000ull;
        w3 ^= (w3 >> 16u) & 0x0000FFFF00000000ull;
        w3 ^= (w3 >> 16u) & 0x00000000FFFF0000ull;
        std::memcpy(c, &w0, 8u);
        std::memcpy(c + 4u, &w1, 8u);
        std::memcpy(c + 8u, &w2, 8u);
        std::memcpy(c + 12u, &w3, 8u);
        return;
    } else if constexpr (std::endian::native == std::endian::little && sizeof(T) == 4u) {
        uint64_t w0 = 0u;
        uint64_t w1 = 0u;
        uint64_t w2 = 0u;
        uint64_t w3 = 0u;
        uint64_t w4 = 0u;
        uint64_t w5 = 0u;
        uint64_t w6 = 0u;
        uint64_t w7 = 0u;
        std::memcpy(&w0, c, 8u);
        std::memcpy(&w1, c + 2u, 8u);
        std::memcpy(&w2, c + 4u, 8u);
        std::memcpy(&w3, c + 6u, 8u);
        std::memcpy(&w4, c + 8u, 8u);
        std::memcpy(&w5, c + 10u, 8u);
        std::memcpy(&w6, c + 12u, 8u);
        std::memcpy(&w7, c + 14u, 8u);
        w4 ^= w7;
        w3 ^= w6;
        w2 ^= w5;
        w1 ^= w4;
        w2 ^= (w3 >> 32u);
        w1 ^= (w2 >> 32u) | (w3 << 32u);
        w0 ^= (w2 << 32u);
        w6 ^= (w7 >> 32u);
        w5 ^= (w6 >> 32u) | (w7 << 32u);
        w4 ^= (w6 << 32u);
        w4 ^= w6;
        w5 ^= w7;
        w2 ^= w4;
        w3 ^= w5;
        w1 ^= (w1 >> 32u);
        w0 ^= (w1 << 32u);
        w3 ^= (w3 >> 32u);
        w2 ^= (w3 << 32u);
        w5 ^= (w5 >> 32u);
        w4 ^= (w5 << 32u);
        w7 ^= (w7 >> 32u);
        w6 ^= (w7 << 32u);
        std::memcpy(c, &w0, 8u);
        std::memcpy(c + 2u, &w1, 8u);
        std::memcpy(c + 4u, &w2, 8u);
        std::memcpy(c + 6u, &w3, 8u);
        std::memcpy(c + 8u, &w4, 8u);
        std::memcpy(c + 10u, &w5, 8u);
        std::memcpy(c + 12u, &w6, 8u);
        std::memcpy(c + 14u, &w7, 8u);
        return;
    } else {
        c[8] = static_cast<T>(c[8] ^ c[14]);
        c[9] = static_cast<T>(c[9] ^ c[15]);
        for (size_t i = 0u; i < 6u; ++i) {
            c[2u + i] = static_cast<T>(c[2u + i] ^ c[8u + i]);
        }
        c[4] = static_cast<T>(c[4] ^ c[7]);
        for (size_t i = 0u; i < 3u; ++i) {
            c[1u + i] = static_cast<T>(c[1u + i] ^ c[4u + i]);
        }
        c[12] = static_cast<T>(c[12] ^ c[15]);
        for (size_t i = 0u; i < 3u; ++i) {
            c[9u + i] = static_cast<T>(c[9u + i] ^ c[12u + i]);
        }
        for (size_t i = 0u; i < 4u; ++i) {
            c[8u + i] = static_cast<T>(c[8u + i] ^ c[12u + i]);
        }
        for (size_t i = 0u; i < 4u; ++i) {
            c[4u + i] = static_cast<T>(c[4u + i] ^ c[8u + i]);
        }
        m2c_leaf4_t(c);
        m2c_leaf4_t(c + 4u);
        m2c_leaf4_t(c + 8u);
        m2c_leaf4_t(c + 12u);
    }
}

template <typename T>
void taylor_expand_blocked_t(T* base,
                             size_t blk_elems,
                             size_t n,
                             size_t D,
                             const KernelTable& kt) noexcept {
    if (n <= D) {
        return;
    }
    const size_t half = n >> 1u;
    const size_t q = half / D;
    const size_t shift = half - q;
    basis_xor_elems_t(base + half * blk_elems, base + (half + shift) * blk_elems,
                      q * blk_elems, kt);
    basis_xor_elems_t(base + q * blk_elems, base + half * blk_elems,
                      shift * blk_elems, kt);
    if (half > D) {
        taylor_expand_blocked_t(base, blk_elems, half, D, kt);
        taylor_expand_blocked_t(base + half * blk_elems, blk_elems, half, D, kt);
    }
}

template <typename T>
void taylor_unexpand_blocked_t(T* base,
                               size_t blk_elems,
                               size_t n,
                               size_t D,
                               const KernelTable& kt) noexcept {
    if (n <= D) {
        return;
    }
    const size_t half = n >> 1u;
    if (half > D) {
        taylor_unexpand_blocked_t(base, blk_elems, half, D, kt);
        taylor_unexpand_blocked_t(base + half * blk_elems, blk_elems, half, D, kt);
    }
    const size_t q = half / D;
    const size_t shift = half - q;
    basis_xor_elems_t(base + q * blk_elems, base + half * blk_elems,
                      shift * blk_elems, kt);
    basis_xor_elems_t(base + half * blk_elems, base + (half + shift) * blk_elems,
                      q * blk_elems, kt);
}

template <typename T>
void c2m_blocked_inplace_t(T* base,
                           size_t blk_elems,
                           size_t n,
                           const KernelTable& kt) noexcept {
    if (n <= 2u) {
        return;
    }
    if (blk_elems == 1u) {
        if (n == 4u) {
            c2m_leaf4_t(base);
            return;
        }
        if (n == 8u) {
            c2m_leaf8_t(base);
            return;
        }
        if (n == 16u) {
            c2m_leaf16_t(base);
            return;
        }
    } else if (n == 4u) {
        basis_xor_elems_t(base + blk_elems, base + size_t{2u} * blk_elems, blk_elems, kt);
        basis_xor_elems_t(base + size_t{2u} * blk_elems, base + size_t{3u} * blk_elems,
                          blk_elems, kt);
        return;
    }
    const uint32_t m = plain_ctz_size(n);
    uint32_t L = 1u;
    while ((L << 1u) < m) {
        L <<= 1u;
    }
    const size_t D = size_t{1u} << L;
    const size_t M_out = n >> L;
    const size_t sub_elems = D * blk_elems;

    if (blk_elems == 1u && D == 16u) {
        for (size_t q = 0u; q < M_out; ++q) {
            c2m_leaf16_t(base + q * sub_elems);
        }
    } else if (blk_elems == 1u && D == 4u) {
        for (size_t q = 0u; q < M_out; ++q) {
            c2m_leaf4_t(base + q * sub_elems);
        }
    } else {
        for (size_t q = 0u; q < M_out; ++q) {
            c2m_blocked_inplace_t(base + q * sub_elems, blk_elems, D, kt);
        }
    }
    c2m_blocked_inplace_t(base, sub_elems, M_out, kt);
    taylor_unexpand_blocked_t(base, blk_elems, n, D, kt);
}

template <typename T>
void m2c_blocked_inplace_t(T* base,
                           size_t blk_elems,
                           size_t n,
                           const KernelTable& kt) noexcept {
    if (n <= 2u) {
        return;
    }
    if (blk_elems == 1u) {
        if (n == 4u) {
            m2c_leaf4_t(base);
            return;
        }
        if (n == 8u) {
            m2c_leaf8_t(base);
            return;
        }
        if (n == 16u) {
            m2c_leaf16_t(base);
            return;
        }
    } else if (n == 4u) {
        basis_xor_elems_t(base + size_t{2u} * blk_elems, base + size_t{3u} * blk_elems,
                          blk_elems, kt);
        basis_xor_elems_t(base + blk_elems, base + size_t{2u} * blk_elems, blk_elems, kt);
        return;
    }
    const uint32_t m = plain_ctz_size(n);
    uint32_t L = 1u;
    while ((L << 1u) < m) {
        L <<= 1u;
    }
    const size_t D = size_t{1u} << L;
    const size_t M_out = n >> L;
    const size_t sub_elems = D * blk_elems;

    taylor_expand_blocked_t(base, blk_elems, n, D, kt);
    m2c_blocked_inplace_t(base, sub_elems, M_out, kt);
    if (blk_elems == 1u && D == 16u) {
        for (size_t q = 0u; q < M_out; ++q) {
            m2c_leaf16_t(base + q * sub_elems);
        }
    } else if (blk_elems == 1u && D == 4u) {
        for (size_t q = 0u; q < M_out; ++q) {
            m2c_leaf4_t(base + q * sub_elems);
        }
    } else {
        for (size_t q = 0u; q < M_out; ++q) {
            m2c_blocked_inplace_t(base + q * sub_elems, blk_elems, D, kt);
        }
    }
}

template <typename T>
void novel_to_monomial_t(T* c, size_t n) noexcept {
    if (!c || n <= 2u || !is_pow2_size(n) ||
        n > std::numeric_limits<size_t>::max() / sizeof(T)) {
        return;
    }
    if (n == 4u) {
        c2m_leaf4_t(c);
        return;
    }
    if (n == 8u) {
        c2m_leaf8_t(c);
        return;
    }
    if (n == 16u) {
        c2m_leaf16_t(c);
        return;
    }
    if (plain_ctz_size(n) > 32u) {
        return;
    }
    const KernelTable& kt = get_kernels();
    c2m_blocked_inplace_t(c, size_t{1u}, n, kt);
}

template <typename T>
void monomial_to_novel_t(T* c, size_t n) noexcept {
    if (!c || n <= 2u || !is_pow2_size(n) ||
        n > std::numeric_limits<size_t>::max() / sizeof(T)) {
        return;
    }
    if (n == 4u) {
        m2c_leaf4_t(c);
        return;
    }
    if (n == 8u) {
        m2c_leaf8_t(c);
        return;
    }
    if (n == 16u) {
        m2c_leaf16_t(c);
        return;
    }
    if (plain_ctz_size(n) > 32u) {
        return;
    }
    const KernelTable& kt = get_kernels();
    m2c_blocked_inplace_t(c, size_t{1u}, n, kt);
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
            const uint32_t j = plain_ctz_size(bits);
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
        plain_ctz_size(pa) > 32u || plain_ctz_size(pb) > 32u || plain_ctz_size(pc) > 32u) {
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
        plain_ctz_size(pa) > 32u || plain_ctz_size(pm) > 32u || plain_ctz_size(pr) > 32u) {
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

// Build monic novel-basis poly for small leaf [lo, hi) (count < 64) in O(count^2)
// via monomial accumulation + pure-XOR monomial_to_novel (zero heap/FFT overhead).
template <typename T>
[[nodiscard]] bool build_small_monic_novel_t(const T* roots, uint32_t count, T* out) noexcept {
    if (count >= 64u) {
        return false;
    }
    if (count == 0u) {
        out[0] = T{1};
        return true;
    }
    if (count == 1u) {
        out[0] = roots[0];
        out[1] = T{1};
        return true;
    }
    if (count == 2u) {
        const T r0 = roots[0];
        const T r1 = roots[1];
        out[0] = FieldTraits<T>::mul(r0, r1);
        out[1] = static_cast<T>(r0 ^ r1 ^ T{1});
        out[2] = T{1};
        return true;
    }
    T mon[64]{};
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
    return true;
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
        return build_small_monic_novel_t(tree.roots + lo, count, dst);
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
// Wave B-3A W5+: Unconditional Z_K J_K cancellation across internal-to-internal edges.
// For any valid internal node c of degree d_c and K = next_pow2(d_c), forward merge M_c
// outputs zero in rows [d_c, K), so P_{d_c} M_c = M_c => M_c^T = M_c^T P_{d_c}.
// Hence J_K Z_K P_{d_c} Z_K J_K raw[P-K..P-1] == raw[P-K..P-1] identically under M_c^T.
enum class EvalWorkMode : uint8_t {
    ReversedSos = 0u,       // work[0..d-1] holds Z_K J_K raw (required by leaves)
    UnreversedDomain = 1u,  // work[0..S-1] holds raw IFFT suffix (internal nodes: run FFT only)
    Freq = 2u,              // work[0..S-1] already in frequency domain (elided root)
};

inline bool ranges_overlap(const void* a,
                           size_t a_bytes,
                           const void* b,
                           size_t b_bytes) noexcept {
    if (!a || !b || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t max_u = std::numeric_limits<uintptr_t>::max();
    const uintptr_t a1 = (a_bytes > max_u - a0) ? max_u : (a0 + a_bytes);
    const uintptr_t b1 = (b_bytes > max_u - b0) ? max_u : (b0 + b_bytes);
    return a0 < b1 && b0 < a1;
}

inline bool workspaces_overlap(const Workspace& a, const Workspace& b) noexcept {
    if (&a == &b) {
        return true;
    }
    return ranges_overlap(a.data(), a.capacity(), b.data(), b.capacity());
}

// Track W-2 P0-1 universal sentinel check: fused GF(2^32) sparse payload trees omit
// absorbed Radix-4 child polynomials, stamping an unambiguous 64-bit tag pair at
// (poly[0], poly[deg]) (never 0u or 1u, so zeroed/tampered non-monic nodes stay rejected)
// while always materializing children c0, c1 with monic leading 1u.
constexpr uint32_t kOmittedR4Magic0 = 0x4F4D4954u;     // "OMIT"
constexpr uint32_t kOmittedR4MagicLead = 0x52344F4Du;  // "R4OM"

template <typename T>
bool is_omitted_absorbed_r4_child(const SubproductTree<T>& tree, uint32_t v) noexcept {
    if constexpr (!std::is_same_v<T, uint32_t>) {
        (void)tree;
        (void)v;
        return false;
    } else {
        if (v >= tree.num_nodes) {
            return false;
        }
        const uint32_t lo = tree.node_begin[v];
        const uint32_t hi = tree.node_end[v];
        if (hi < lo || hi > tree.num_roots) {
            return false;
        }
        const uint32_t d = hi - lo;
        const uint32_t* pv = tree.node_poly(v);
        if (d < 2u || pv[d] != kOmittedR4MagicLead || pv[0] != kOmittedR4Magic0) {
            return false;
        }
        const uint32_t c0 = tree.left_child[v];
        const uint32_t c1 = tree.right_child[v];
        if (c0 == SubproductTree<uint32_t>::kNoChild || c1 == SubproductTree<uint32_t>::kNoChild ||
            c0 >= tree.num_nodes || c1 >= tree.num_nodes ||
            c0 == c1 || c0 == v || c1 == v) {
            return false;
        }
        const uint32_t mid = lo + (d >> 1u);
        if (!(lo < mid && mid < hi) ||
            tree.node_begin[c0] != lo || tree.node_end[c0] != mid ||
            tree.node_begin[c1] != mid || tree.node_end[c1] != hi) {
            return false;
        }
        return tree.node_poly(c0)[mid - lo] == 1u &&
               tree.node_poly(c1)[hi - mid] == 1u;
    }
}

template <typename T>
bool scalar_adjoint_eval_rec(uint32_t u,
                             T* work,
                             uint32_t work_cap,
                             EvalWorkMode work_mode,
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
        if (d <= 1u || tree.left_child[u] == SubproductTree<T>::kNoChild ||
            !is_omitted_absorbed_r4_child(tree, u)) {
            return false;
        }
    }
    if (d == 1u) {
        if (work_mode != EvalWorkMode::ReversedSos) {
            return false;
        }
        const T s_scale = static_cast<T>(FieldTraits<T>::eval_s(root_q, tree.roots[lo]) ^ sq_sigma);
        out_vals[lo] = field_mul_with_tbl<T>(work[0], s_scale, tbl);
        return true;
    }

    const uint32_t lc = tree.left_child[u];
    const uint32_t rc = tree.right_child[u];
    if (lc == SubproductTree<T>::kNoChild) {
        if (work_mode != EvalWorkMode::ReversedSos) {
            return false;
        }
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
        if (p_a == 0u || p_d == 0u || plain_ctz_size(p_a) > 32u || plain_ctz_size(p_d) > 32u) {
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

    if (work_mode == EvalWorkMode::ReversedSos) {
        if (d < S) {
            std::memset(work + d, 0, static_cast<size_t>(S - d) * sizeof(T));
        }
        scalar_sos_xor_t(work, log_s);
        scalar_reverse_t(work, S);
        lch_fft_scalar_t(work, S, T{0});
    } else if (work_mode == EvalWorkMode::UnreversedDomain) {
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
        auto eval_child_fft_into = [&](uint32_t child, uint32_t d_c, T* dst) noexcept -> bool {
            const T* poly_c = tree.node_poly(child);
            if (poly_c[d_c] == T{1}) {
                std::memcpy(dst, poly_c, (static_cast<size_t>(d_c) + 1u) * sizeof(T));
                if (d_c + 1u < S) {
                    std::memset(dst + d_c + 1u, 0, static_cast<size_t>(S - (d_c + 1u)) * sizeof(T));
                }
                lch_fft_scalar_t(dst, S, T{0});
                return true;
            }
            if (!is_omitted_absorbed_r4_child(tree, child)) {
                return false;
            }
            const uint32_t c0 = tree.left_child[child];
            const uint32_t c1 = tree.right_child[child];
            const uint32_t d0 = tree.node_deg(c0);
            const uint32_t d1 = tree.node_deg(c1);
            if (d0 >= S || d1 >= S) {
                return false;
            }
            Workspace::Scope recon_scope(ws);
            T* tmp2 = ws.alloc<T>(S);
            if (!tmp2) {
                return false;
            }
            std::memcpy(dst, tree.node_poly(c0), (static_cast<size_t>(d0) + 1u) * sizeof(T));
            if (d0 + 1u < S) {
                std::memset(dst + d0 + 1u, 0, static_cast<size_t>(S - (d0 + 1u)) * sizeof(T));
            }
            lch_fft_scalar_t(dst, S, T{0});
            std::memcpy(tmp2, tree.node_poly(c1), (static_cast<size_t>(d1) + 1u) * sizeof(T));
            if (d1 + 1u < S) {
                std::memset(tmp2 + d1 + 1u, 0, static_cast<size_t>(S - (d1 + 1u)) * sizeof(T));
            }
            lch_fft_scalar_t(tmp2, S, T{0});
            for (uint32_t f = 0u; f < S; ++f) {
                dst[f] = field_mul_with_tbl<T>(dst[f], tmp2[f], tbl);
            }
            return true;
        };

        // buf_r = FFT(A_L) * work  (reads work before overwriting work in-place!)
        if (!eval_child_fft_into(lc, d_l, freq_tmp)) {
            return false;
        }
        for (uint32_t f = 0u; f < S; ++f) {
            buf_r[f] = field_mul_with_tbl<T>(freq_tmp[f], work[f], tbl);
        }

        // work = FFT(A_R) * work
        if (!eval_child_fft_into(rc, d_r, freq_tmp)) {
            return false;
        }
        for (uint32_t f = 0u; f < S; ++f) {
            work[f] = field_mul_with_tbl<T>(freq_tmp[f], work[f], tbl);
        }
    }

    lch_ifft_scalar_t(work, S, T{0});
    lch_ifft_scalar_t(buf_r, S, T{0});
    const uint32_t keep_l = next_pow2(d_l);
    const uint32_t keep_r = next_pow2(d_r);
    const bool lc_internal = (d_l > 1u) && (tree.left_child[lc] != SubproductTree<T>::kNoChild) &&
                             (keep_l > 0u) && (keep_l <= S);
    const bool rc_internal = (d_r > 1u) && (tree.left_child[rc] != SubproductTree<T>::kNoChild) &&
                             (keep_r > 0u) && (keep_r <= S);
    T* work_l = work;
    uint32_t cap_l = S;
    EvalWorkMode mode_l = EvalWorkMode::ReversedSos;
    if (lc_internal) {
        work_l = work + (S - keep_l);
        cap_l = keep_l;
        mode_l = EvalWorkMode::UnreversedDomain;
    } else {
        scalar_reverse_and_sos_keep_t(work, S, keep_l);
    }
    T* work_r = buf_r;
    uint32_t cap_r = S;
    EvalWorkMode mode_r = EvalWorkMode::ReversedSos;
    if (rc_internal) {
        work_r = buf_r + (S - keep_r);
        cap_r = keep_r;
        mode_r = EvalWorkMode::UnreversedDomain;
    } else {
        scalar_reverse_and_sos_keep_t(buf_r, S, keep_r);
    }

    return scalar_adjoint_eval_rec(lc, work_l, cap_l, mode_l, root_q, sq_sigma, tree, out_vals, ws, tbl) &&
           scalar_adjoint_eval_rec(rc, work_r, cap_r, mode_r, root_q, sq_sigma, tree, out_vals, ws, tbl);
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
                        size_t fft_limit = FieldTraits<T>::kMaxFftSize,
                        const SparsePayloadTree<T>* sp_tree = nullptr,
                        const T* a_u_override = nullptr) noexcept {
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
    const T* a_u_nov = (a_u_override != nullptr) ? a_u_override : tree.node_poly(u);
    if (a_u_nov[d] != T{1}) {
        if (a_u_override != nullptr || d <= 24u ||
            tree.left_child[u] == SubproductTree<T>::kNoChild ||
            !is_omitted_absorbed_r4_child(tree, u)) {
            return false;
        }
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
        if (p_a == 0u || plain_ctz_size(p_a) > 32u) {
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

    Workspace::Scope node_scope(ws);
    T* h_l = ws.alloc<T>(d_l);
    T* h_r = ws.alloc<T>(d_r);
    if (!h_l || !h_r) {
        return false;
    }

    // Track W-2 P0-1 guardrail: if `sp_tree` omitted absorbed R4 child polynomials,
    // lazily reconstruct A_lc and A_rc from cached `fl` / `fr` without mutating `sp_tree`.
    // Stack buffers cover any child with d_child <= 24 (where recursion hits the small leaf
    // branch reading `a_u_override`); larger children immediately descend to materialized
    // grandchildren c0..c3 so transient workspace buffers release BEFORE recursing.
    T a_l_small[64]{};
    T a_r_small[64]{};
    const T* lc_override = nullptr;
    const T* rc_override = nullptr;

    {
        Workspace::Scope child_poly_scope(ws);
        const T* a_l_nov = tree.node_poly(lc);
        const T* a_r_nov = tree.node_poly(rc);

        if (sp_tree != nullptr && sp_tree->absorbed_r4_polys_omitted &&
            sp_tree->node_fft_size != nullptr && sp_tree->freq_left_offset != nullptr &&
            sp_tree->freq_right_offset != nullptr && sp_tree->freq_pool != nullptr &&
            sp_tree->node_fft_size[u] >= 32u &&
            sp_tree->node_fft_size[lc] == sp_tree->node_fft_size[u] &&
            sp_tree->node_fft_size[rc] == sp_tree->node_fft_size[u]) {
            const uint32_t S_r4 = sp_tree->node_fft_size[u];
            if (!is_pow2(S_r4) || S_r4 > FieldTraits<T>::kMaxFftSize ||
                d_l >= S_r4 || d_r >= S_r4) {
                return false;
            }
            const T* fl = sp_tree->checked_freq(sp_tree->freq_left_offset[u], S_r4);
            const T* fr = sp_tree->checked_freq(sp_tree->freq_right_offset[u], S_r4);
            if (!fl || !fr) {
                return false;
            }
            if (S_r4 <= 64u) {
                std::memcpy(a_l_small, fl, static_cast<size_t>(S_r4) * sizeof(T));
                lch_ifft_scalar_t(a_l_small, S_r4, T{0});
                std::memcpy(a_r_small, fr, static_cast<size_t>(S_r4) * sizeof(T));
                lch_ifft_scalar_t(a_r_small, S_r4, T{0});
                a_l_nov = a_l_small;
                a_r_nov = a_r_small;
                if (d_l <= 24u) {
                    lc_override = a_l_small;
                }
                if (d_r <= 24u) {
                    rc_override = a_r_small;
                }
            } else {
                T* a_l_buf = ws.alloc<T>(S_r4);
                T* a_r_buf = ws.alloc<T>(S_r4);
                if (!a_l_buf || !a_r_buf) {
                    return false;
                }
                std::memcpy(a_l_buf, fl, static_cast<size_t>(S_r4) * sizeof(T));
                lch_ifft_scalar_t(a_l_buf, S_r4, T{0});
                std::memcpy(a_r_buf, fr, static_cast<size_t>(S_r4) * sizeof(T));
                lch_ifft_scalar_t(a_r_buf, S_r4, T{0});
                a_l_nov = a_l_buf;
                a_r_nov = a_r_buf;
                if (d_l <= 24u) {
                    std::memcpy(a_l_small, a_l_buf, (static_cast<size_t>(d_l) + 1u) * sizeof(T));
                    lc_override = a_l_small;
                }
                if (d_r <= 24u) {
                    std::memcpy(a_r_small, a_r_buf, (static_cast<size_t>(d_r) + 1u) * sizeof(T));
                    rc_override = a_r_small;
                }
            }
        }
        auto reconstruct_omitted_child_if_needed =
            [&](uint32_t child, uint32_t d_c, const T*& a_c_nov,
                T (&small_buf)[64], const T*& child_override) noexcept -> bool {
            if (a_c_nov[d_c] == T{1}) {
                return true;
            }
            if (!is_omitted_absorbed_r4_child(tree, child)) {
                return false;
            }
            const uint32_t c0 = tree.left_child[child];
            const uint32_t c1 = tree.right_child[child];
            const uint32_t d0 = tree.node_deg(c0);
            const uint32_t d1 = tree.node_deg(c1);
            T* dst_poly = nullptr;
            if (d_c <= 24u) {
                dst_poly = small_buf;
                child_override = small_buf;
            } else {
                dst_poly = ws.alloc<T>(static_cast<size_t>(d_c) + 1u);
                if (!dst_poly) {
                    return false;
                }
            }
            if (!poly_mul_monic_novel_t(tree.node_poly(c0), d0,
                                        tree.node_poly(c1), d1, dst_poly, ws)) {
                return false;
            }
            a_c_nov = dst_poly;
            return true;
        };
        if (!reconstruct_omitted_child_if_needed(lc, d_l, a_l_nov, a_l_small, lc_override) ||
            !reconstruct_omitted_child_if_needed(rc, d_r, a_r_nov, a_r_small, rc_override)) {
            return false;
        }
        if (a_l_nov[d_l] != T{1} || a_r_nov[d_r] != T{1}) {
            return false;
        }

        const size_t max_child = static_cast<size_t>((d_l > d_r) ? d_l : d_r);
        const size_t s_mul = next_pow2_size(static_cast<size_t>(d) + max_child);
        const size_t p_l = next_pow2_size(static_cast<size_t>(d_l) + 1u);
        const size_t p_r = next_pow2_size(static_cast<size_t>(d_r) + 1u);
        if (p_l == 0u || p_r == 0u || plain_ctz_size(p_l) > 32u || plain_ctz_size(p_r) > 32u) {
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
    }

    return bostan_ls_eval_rec(lc, h_l, tree, out_vals, ws, tbl, fft_limit, sp_tree, lc_override) &&
           bostan_ls_eval_rec(rc, h_r, tree, out_vals, ws, tbl, fft_limit, sp_tree, rc_override);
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
                                        size_t fft_limit,
                                        const SparsePayloadTree<T>* sp_tree = nullptr) noexcept {
    const uint32_t n = tree.num_roots;
    const T* root_p = tree.root_poly();
    if (root_p[n] != T{1}) {
        return false;
    }
    const size_t pn = next_pow2_size(static_cast<size_t>(n));
    const size_t p_root = next_pow2_size(static_cast<size_t>(n) + 1u);
    if (pn == 0u || p_root == 0u || plain_ctz_size(pn) > 32u || plain_ctz_size(p_root) > 32u) {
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

    return bostan_ls_eval_rec<T>(0u, h_0, tree, out_vals, ws, tbl, fft_limit, sp_tree, nullptr);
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
    if (pn == 0u || p_root == 0u || plain_ctz_size(pn) > 32u || plain_ctz_size(p_root) > 32u) {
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
                        const uint32_t cand = (w << 6u) + plain_ctz64(free_mask);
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
                        get_kernels().batch_inv_gf16(a_eval, inv_a, S0);
                    } else {
                        get_kernels().batch_inv_gf32(a_eval, inv_a, S0);
                    }
                    lch_fft_scalar_t(work, S0, sigma);
                    for (uint32_t z = 0u; z < S0; ++z) {
                        work[z] = field_mul_with_tbl<T>(work[z], inv_a[z], tbl);
                    }
                }

                // Step 3: Elide root F_{S0,0}^T * F_{S0,0}^{-T} when sigma == 0 & root is internal;
                // when sigma != 0 & root is internal, Z_{S0} J_{S0} still cancels identically!
                const bool root_internal = (n > 1u) && (tree.left_child[0] != SubproductTree<T>::kNoChild);
                const bool elide_root = (sigma == T{0}) && root_internal;
                EvalWorkMode root_mode = EvalWorkMode::Freq;
                if (!elide_root) {
                    lch_ifft_scalar_t(work, S0, sigma);
                    if (root_internal) {
                        root_mode = EvalWorkMode::UnreversedDomain;
                    } else {
                        scalar_reverse_t(work, S0);
                        scalar_sos_xor_t(work, root_q);
                        root_mode = EvalWorkMode::ReversedSos;
                    }
                }
                return scalar_adjoint_eval_rec(0u, work, S0, root_mode, root_q, sq_sigma,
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
    const uint32_t lc0 = tree.left_child[0];
    const uint32_t rc0 = tree.right_child[0];
    if (lc0 != SubproductTree<T>::kNoChild || rc0 != SubproductTree<T>::kNoChild) {
        if (lc0 == SubproductTree<T>::kNoChild || rc0 == SubproductTree<T>::kNoChild ||
            lc0 >= tree.num_nodes || rc0 >= tree.num_nodes ||
            tree.node_begin[lc0] != 0u || tree.node_end[lc0] != tree.node_begin[rc0] ||
            tree.node_end[lc0] == 0u || tree.node_end[lc0] >= tree.num_roots ||
            tree.node_end[rc0] != tree.num_roots) {
            return false;
        }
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

    // For GF(2^16) with >= full_fft_min_n roots: one 65536-pt LCH-FFT evaluates ALL of GF(2^16)!
    // On GFNI ISAs (1D GF16 FFT ~23-35 us), crossover drops from 4096 to 512 while retaining
    // the tight-workspace fallback to the tree path whenever 128 KiB does not fit.
    if constexpr (std::is_same_v<T, uint16_t>) {
        const uint32_t full_fft_min_n =
            (get_kernels().lch_fft_1d_gf16 != &::serval::detail::scalar_lch_fft_1d_gf16) ? 512u : 4096u;
        if (n >= full_fft_min_n) {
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
        const uint32_t full_fft_min_n =
            (get_kernels().lch_fft_1d_gf16 != &::serval::detail::scalar_lch_fft_1d_gf16) ? 512u : 4096u;
        if (num_evals >= full_fft_min_n) {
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

// Minimum FFT size S = next_pow2(deg) for pairing an internal node with both internal
// children into a degree-skipped Radix-4 supernode (Q = S / 4 >= 8).
constexpr uint32_t kSparseMinR4Size = 32u;

// O(d^2) novel-basis synthetic division: computes Q(x) = A(x) / (x ^ r)
// for monic A(x) of degree d (poly[d] == 1, 2 <= d <= 63) directly in the
// Artin-Schreier novel basis using d - 2 field muls and zero basis switches:
//   x * X_bar_j(x) = X_bar_{j+1}(x) ^ XOR_{t=0..ctz(j+1)-1} X_bar_{j+1-2^t}(x).
// Writes Q[0 .. d - 2] into column `col` of row-major (d - 1) x d matrix `mat`
// (top row Q[d - 1] == 1 is implicit).
template <typename T>
inline void synth_div_novel_col_t(const T* poly,
                                  uint32_t d,
                                  T r,
                                  T* mat,
                                  uint32_t col,
                                  const Gf16LogExpTables& tbl) noexcept {
    T rem[64];
    std::memcpy(rem, poly, static_cast<size_t>(d + 1u) * sizeof(T));
    for (uint32_t j = d; j-- > 0u;) {
        const T qj = rem[j + 1u];
        if (j + 1u < d) {
            mat[static_cast<size_t>(j) * d + col] = qj;
        }
        if (j > 0u && qj != T{0}) {
            const T qr = (qj == T{1}) ? r : field_mul_with_tbl<T>(qj, r, tbl);
            rem[j] = static_cast<T>(rem[j] ^ qr);
            const uint32_t tz = plain_ctz32(j + 1u);
            for (uint32_t t = 0u; t < tz; ++t) {
                const uint32_t idx = (j + 1u) - (uint32_t{1u} << t);
                rem[idx] = static_cast<T>(rem[idx] ^ qj);
            }
        }
    }
}

// Unified top-down Radix-4 supernode pairing predicate shared identically by
// validator/sizer and builder: an internal node u with S = next_pow2(deg) >= kSparseMinR4Size
// pairs with both internal children (lc, rc) into a 4-grandchild supernode.
template <typename T>
inline bool is_r4_supernode_shape(const SubproductTree<T>& tree, uint32_t u, uint32_t S) noexcept {
    if (S < kSparseMinR4Size) {
        return false;
    }
    const uint32_t lc = tree.left_child[u];
    const uint32_t rc = tree.right_child[u];
    if (lc == SubproductTree<T>::kNoChild || rc == SubproductTree<T>::kNoChild ||
        lc >= tree.num_nodes || rc >= tree.num_nodes || lc == rc) {
        return false;
    }
    return tree.left_child[lc] != SubproductTree<T>::kNoChild &&
           tree.right_child[lc] != SubproductTree<T>::kNoChild &&
           tree.left_child[rc] != SubproductTree<T>::kNoChild &&
           tree.right_child[rc] != SubproductTree<T>::kNoChild;
}

template <typename T>
bool validate_balanced_subproduct_tree_rec(const SubproductTree<T>& tree,
                                           uint32_t u,
                                           uint32_t expected_lo,
                                           uint32_t expected_hi,
                                           uint32_t& visited_nodes,
                                           size_t& total_freq_elems,
                                           size_t& total_leaf_mat_elems,
                                           bool& has_multi_leaf,
                                           bool& has_omitted_r4) noexcept {
    if (u >= tree.num_nodes || visited_nodes >= tree.num_nodes) {
        return false;
    }
    ++visited_nodes;
    if (tree.node_begin[u] != expected_lo || tree.node_end[u] != expected_hi) {
        return false;
    }
    const uint32_t deg = expected_hi - expected_lo;
    if (tree.node_poly(u)[deg] != T{1}) {
        return false;
    }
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
    if (S == 0u || S > FieldTraits<T>::kMaxFftSize) {
        return false;
    }
    const uint32_t mid = expected_lo + (deg >> 1u);

    if (is_r4_supernode_shape(tree, u, S)) {
        if (lc == u || rc == u || visited_nodes > tree.num_nodes - 2u) {
            return false;
        }
        visited_nodes += 2u;
        if (tree.node_begin[lc] != expected_lo || tree.node_end[lc] != mid ||
            tree.node_begin[rc] != mid || tree.node_end[rc] != expected_hi) {
            return false;
        }
        const uint32_t deg_l = mid - expected_lo;
        const uint32_t deg_r = expected_hi - mid;
        if (deg_l <= 1u || deg_r <= 1u) {
            return false;
        }
        const bool lc_monic = (tree.node_poly(lc)[deg_l] == T{1});
        const bool rc_monic = (tree.node_poly(rc)[deg_r] == T{1});
        const bool lc_omit = !lc_monic && is_omitted_absorbed_r4_child(tree, lc);
        const bool rc_omit = !rc_monic && is_omitted_absorbed_r4_child(tree, rc);
        if ((!lc_monic && !lc_omit) || (!rc_monic && !rc_omit)) {
            return false;
        }
        if (lc_omit || rc_omit) {
            has_omitted_r4 = true;
        }
        const uint32_t c0 = tree.left_child[lc];
        const uint32_t c1 = tree.right_child[lc];
        const uint32_t c2 = tree.left_child[rc];
        const uint32_t c3 = tree.right_child[rc];
        if (c0 == c1 || c2 == c3) {
            return false;
        }
        if (static_cast<size_t>(S) > (std::numeric_limits<size_t>::max() - total_freq_elems) / 6u) {
            return false;
        }
        total_freq_elems += static_cast<size_t>(S) * 6u;

        const uint32_t mid_l = expected_lo + (deg_l >> 1u);
        const uint32_t mid_r = mid + (deg_r >> 1u);
        return validate_balanced_subproduct_tree_rec(
                   tree, c0, expected_lo, mid_l, visited_nodes,
                   total_freq_elems, total_leaf_mat_elems, has_multi_leaf, has_omitted_r4) &&
               validate_balanced_subproduct_tree_rec(
                   tree, c1, mid_l, mid, visited_nodes,
                   total_freq_elems, total_leaf_mat_elems, has_multi_leaf, has_omitted_r4) &&
               validate_balanced_subproduct_tree_rec(
                   tree, c2, mid, mid_r, visited_nodes,
                   total_freq_elems, total_leaf_mat_elems, has_multi_leaf, has_omitted_r4) &&
               validate_balanced_subproduct_tree_rec(
                   tree, c3, mid_r, expected_hi, visited_nodes,
                   total_freq_elems, total_leaf_mat_elems, has_multi_leaf, has_omitted_r4);
    }

    if (static_cast<size_t>(S) > (std::numeric_limits<size_t>::max() - total_freq_elems) / 2u) {
        return false;
    }
    total_freq_elems += static_cast<size_t>(S) * 2u;

    return validate_balanced_subproduct_tree_rec(
               tree, lc, expected_lo, mid, visited_nodes,
               total_freq_elems, total_leaf_mat_elems, has_multi_leaf, has_omitted_r4) &&
           validate_balanced_subproduct_tree_rec(
               tree, rc, mid, expected_hi, visited_nodes,
               total_freq_elems, total_leaf_mat_elems, has_multi_leaf, has_omitted_r4);
}

struct Gf32LogElem {
    uint16_t lo;
    uint16_t hi;
    uint16_t sum;
    uint32_t l_lo;
    uint32_t l_hi;
    uint32_t l_sum;
};

inline Gf32LogElem make_gf32_log(uint32_t a, const Gf16LogExpTables& tbl) noexcept {
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    const uint16_t sa = static_cast<uint16_t>(a0 ^ a1);
    return Gf32LogElem{a0, a1, sa, tbl.log_table[a0], tbl.log_table[a1], tbl.log_table[sa]};
}

inline uint32_t mul_gf32_log_pair(const Gf32LogElem& a,
                                  const Gf32LogElem& b,
                                  uint32_t log_beta,
                                  const Gf16LogExpTables& tbl) noexcept {
    const uint16_t p = (a.lo == 0u || b.lo == 0u) ? uint16_t{0u} : tbl.exp_table[a.l_lo + b.l_lo];
    uint16_t q = 0u;
    if (a.hi != 0u && b.hi != 0u) {
        uint32_t s = a.l_hi + b.l_hi + log_beta;
        if (s >= 2u * kMod65535) {
            s -= kMod65535;
        }
        q = tbl.exp_table[s];
    }
    const uint16_t r = (a.sum == 0u || b.sum == 0u) ? uint16_t{0u} : tbl.exp_table[a.l_sum + b.l_sum];
    return gf32_pack(static_cast<uint16_t>(p ^ q), static_cast<uint16_t>(p ^ r));
}

template <typename T>
void fill_sparse_payload_tree_rec(const SubproductTree<T>& src_tree,
                                  uint32_t u,
                                  SparsePayloadTree<T>& out_tree,
                                  size_t total_freq_elems,
                                  size_t& next_freq_off,
                                  size_t& next_leaf_off,
                                  const Gf16LogExpTables& tbl) noexcept {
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
            const T* leaf_poly = src_tree.node_poly(u);
            for (uint32_t k = 0u; k < d; ++k) {
                synth_div_novel_col_t(leaf_poly, d, src_tree.roots[lo + k], mat, k, tbl);
            }
        }
        return;
    }

    const uint32_t S = next_pow2(src_tree.node_deg(u));
    const uint32_t lc = src_tree.left_child[u];
    const uint32_t rc = src_tree.right_child[u];

    if (is_r4_supernode_shape(src_tree, u, S)) {
        out_tree.leaf_mat_offset[lc] = 0u;
        out_tree.leaf_mat_offset[rc] = 0u;

        // Tag absorbed children with parent's S (> next_pow2(deg_child) <= S/2).
        out_tree.node_fft_size[u] = S;
        out_tree.node_fft_size[lc] = S;
        out_tree.node_fft_size[rc] = S;

        out_tree.freq_left_offset[u] = next_freq_off;
        T* fl = out_tree.freq_pool + next_freq_off;
        next_freq_off += S;
        out_tree.freq_right_offset[u] = next_freq_off;
        T* fr = out_tree.freq_pool + next_freq_off;
        next_freq_off += S;

        out_tree.freq_left_offset[lc] = next_freq_off;
        T* b0 = out_tree.freq_pool + next_freq_off;
        next_freq_off += S;
        out_tree.freq_right_offset[lc] = next_freq_off;
        T* b1 = out_tree.freq_pool + next_freq_off;
        next_freq_off += S;

        out_tree.freq_left_offset[rc] = next_freq_off;
        T* b2 = out_tree.freq_pool + next_freq_off;
        next_freq_off += S;
        out_tree.freq_right_offset[rc] = next_freq_off;
        T* b3 = out_tree.freq_pool + next_freq_off;
        next_freq_off += S;

        const uint32_t c0 = src_tree.left_child[lc];
        const uint32_t c1 = src_tree.right_child[lc];
        const uint32_t c2 = src_tree.left_child[rc];
        const uint32_t c3 = src_tree.right_child[rc];

        const uint32_t Q = S >> 2u;
        const uint32_t log_q = floor_log2(Q);
        auto fft_grandchild_into = [&](uint32_t gc, T* dst) noexcept {
            const uint32_t deg = src_tree.node_deg(gc);
            const T* poly = src_tree.node_poly(gc);
            if constexpr (std::is_same_v<T, uint32_t>) {
                // Degree-skipped top-2-stage scalar GF32 FFT (deg <= Q = S / 4, poly[deg] == 1).
                const uint32_t copy_n = (deg < Q) ? (deg + 1u) : Q;
                std::memcpy(dst, poly, static_cast<size_t>(copy_n) * sizeof(T));
                if (copy_n < Q) {
                    std::memset(dst + copy_n, 0, static_cast<size_t>(Q - copy_n) * sizeof(T));
                }
                T* q1 = dst + Q;
                T* q2 = dst + size_t{2u} * Q;
                T* q3 = dst + size_t{3u} * Q;
                std::memcpy(q1, dst, static_cast<size_t>(Q) * sizeof(T));
                std::memcpy(q2, dst, static_cast<size_t>(Q) * sizeof(T));
                std::memcpy(q3, dst, static_cast<size_t>(Q) * sizeof(T));
                if (deg == Q) {
                    const uint32_t tw1 = eval_s_gf32(log_q, omega32(2u * Q));
                    q1[0] ^= 1u;
                    q2[0] ^= tw1;
                    q3[0] ^= (tw1 ^ 1u);
                }
                lch_fft_scalar_t(dst, Q, uint32_t{0u});
                lch_fft_scalar_t(q1, Q, omega32(Q));
                lch_fft_scalar_t(q2, Q, omega32(2u * Q));
                lch_fft_scalar_t(q3, Q, omega32(3u * Q));
            } else {
                (void)log_q;
                const uint32_t len = deg + 1u;
                std::memcpy(dst, poly, static_cast<size_t>(len) * sizeof(T));
                if (len < S) {
                    std::memset(dst + len, 0, static_cast<size_t>(S - len) * sizeof(T));
                }
                lch_fft_scalar_t(dst, S, T{0});
            }
        };

        // Zero temp scratch: evaluate A_0..A_3 directly into b1, b0, b3, b2, then combine in-place.
        fft_grandchild_into(c0, b1);
        fft_grandchild_into(c1, b0);
        fft_grandchild_into(c2, b3);
        fft_grandchild_into(c3, b2);

        if constexpr (std::is_same_v<T, uint32_t>) {
            const uint32_t log_beta = tbl.log_table[kTower32Beta];
            for (uint32_t f = 0u; f < S; ++f) {
                const Gf32LogElem l0 = make_gf32_log(b1[f], tbl);
                const Gf32LogElem l1 = make_gf32_log(b0[f], tbl);
                const Gf32LogElem l2 = make_gf32_log(b3[f], tbl);
                const Gf32LogElem l3 = make_gf32_log(b2[f], tbl);
                const uint32_t al = mul_gf32_log_pair(l0, l1, log_beta, tbl);
                const uint32_t ar = mul_gf32_log_pair(l2, l3, log_beta, tbl);
                fl[f] = al;
                fr[f] = ar;
                const Gf32LogElem lal = make_gf32_log(al, tbl);
                const Gf32LogElem lar = make_gf32_log(ar, tbl);
                b0[f] = mul_gf32_log_pair(l1, lar, log_beta, tbl);
                b1[f] = mul_gf32_log_pair(l0, lar, log_beta, tbl);
                b2[f] = mul_gf32_log_pair(l3, lal, log_beta, tbl);
                b3[f] = mul_gf32_log_pair(l2, lal, log_beta, tbl);
            }
        } else {
            for (uint32_t f = 0u; f < S; ++f) {
                const T a0 = b1[f];
                const T a1 = b0[f];
                const T a2 = b3[f];
                const T a3 = b2[f];
                const T al = field_mul_with_tbl<T>(a0, a1, tbl);
                const T ar = field_mul_with_tbl<T>(a2, a3, tbl);
                fl[f] = al;
                fr[f] = ar;
                b0[f] = field_mul_with_tbl<T>(a1, ar, tbl);
                b1[f] = field_mul_with_tbl<T>(a0, ar, tbl);
                b2[f] = field_mul_with_tbl<T>(a3, al, tbl);
                b3[f] = field_mul_with_tbl<T>(a2, al, tbl);
            }
        }

        fill_sparse_payload_tree_rec(src_tree, c0, out_tree, total_freq_elems, next_freq_off, next_leaf_off, tbl);
        fill_sparse_payload_tree_rec(src_tree, c1, out_tree, total_freq_elems, next_freq_off, next_leaf_off, tbl);
        fill_sparse_payload_tree_rec(src_tree, c2, out_tree, total_freq_elems, next_freq_off, next_leaf_off, tbl);
        fill_sparse_payload_tree_rec(src_tree, c3, out_tree, total_freq_elems, next_freq_off, next_leaf_off, tbl);
        return;
    }

    out_tree.node_fft_size[u] = S;
    out_tree.freq_left_offset[u] = next_freq_off;
    T* fl = out_tree.freq_pool + next_freq_off;
    next_freq_off += S;
    out_tree.freq_right_offset[u] = next_freq_off;
    T* fr = out_tree.freq_pool + next_freq_off;
    next_freq_off += S;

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

    fill_sparse_payload_tree_rec(src_tree, lc, out_tree, total_freq_elems, next_freq_off, next_leaf_off, tbl);
    fill_sparse_payload_tree_rec(src_tree, rc, out_tree, total_freq_elems, next_freq_off, next_leaf_off, tbl);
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
    bool has_omitted_r4 = false;
    if (!validate_balanced_subproduct_tree_rec(
            src_tree, 0u, 0u, src_tree.num_roots, visited_nodes,
            total_freq_elems, total_leaf_mat_elems, has_multi_leaf, has_omitted_r4) ||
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
    out_tree.absorbed_r4_polys_omitted = has_omitted_r4;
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
    const auto& tbl = gf16_log_exp_tables();
    fill_sparse_payload_tree_rec(src_tree, 0u, out_tree, total_freq_elems, next_freq_off, next_leaf_off, tbl);
    if (next_freq_off != total_freq_elems || next_leaf_off != total_leaf_mat_elems) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<T>{};
        return false;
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

// ============================================================================
// Track W-2 [W2-S1a] + [W2-MT]: Fused Single-Pass Bottom-Up GF(2^32)
// SparsePayloadTree Builder & 8-Way Parallel Two-Tree Builder
// ============================================================================

void count_sparse_tree_layout_gf32_rec(const SubproductTree<uint32_t>& st,
                                       uint32_t u,
                                       size_t& total_freq_elems,
                                       size_t& total_leaf_mat_elems,
                                       bool& has_multi_leaf,
                                       bool& has_r4) noexcept {
    const uint32_t lc = st.left_child[u];
    if (lc == SubproductTree<uint32_t>::kNoChild) {
        const uint32_t d = st.node_deg(u);
        if (d >= 2u) {
            has_multi_leaf = true;
            total_leaf_mat_elems += static_cast<size_t>(d - 1u) * static_cast<size_t>(d);
        }
        return;
    }
    const uint32_t rc = st.right_child[u];
    const uint32_t S = next_pow2(st.node_deg(u));
    if (is_r4_supernode_shape(st, u, S)) {
        has_r4 = true;
        total_freq_elems += static_cast<size_t>(S) * 6u;
        count_sparse_tree_layout_gf32_rec(st, st.left_child[lc], total_freq_elems,
                                          total_leaf_mat_elems, has_multi_leaf, has_r4);
        count_sparse_tree_layout_gf32_rec(st, st.right_child[lc], total_freq_elems,
                                          total_leaf_mat_elems, has_multi_leaf, has_r4);
        count_sparse_tree_layout_gf32_rec(st, st.left_child[rc], total_freq_elems,
                                          total_leaf_mat_elems, has_multi_leaf, has_r4);
        count_sparse_tree_layout_gf32_rec(st, st.right_child[rc], total_freq_elems,
                                          total_leaf_mat_elems, has_multi_leaf, has_r4);
        return;
    }
    total_freq_elems += static_cast<size_t>(S) * 2u;
    count_sparse_tree_layout_gf32_rec(st, lc, total_freq_elems,
                                      total_leaf_mat_elems, has_multi_leaf, has_r4);
    count_sparse_tree_layout_gf32_rec(st, rc, total_freq_elems,
                                      total_leaf_mat_elems, has_multi_leaf, has_r4);
}

// Precompute deterministic freq_pool & leaf_mat_pool offsets for every node so
// parallel subtree workers write strictly disjoint slices with zero synchronization.
void plan_sparse_tree_layout_gf32_rec(SparsePayloadTree<uint32_t>& tree,
                                      uint32_t u,
                                      size_t total_freq_elems,
                                      size_t& next_freq_off,
                                      size_t& next_leaf_off) noexcept {
    const auto& st = tree.scalar_tree;
    tree.leaf_mat_offset[u] = 0u;
    const uint32_t lc = st.left_child[u];
    if (lc == SubproductTree<uint32_t>::kNoChild) {
        if (total_freq_elems > 0u) {
            tree.node_fft_size[u] = 0u;
            tree.freq_left_offset[u] = 0u;
            tree.freq_right_offset[u] = 0u;
        }
        const uint32_t d = st.node_deg(u);
        if (d >= 2u) {
            tree.leaf_mat_offset[u] = next_leaf_off;
            next_leaf_off += static_cast<size_t>(d - 1u) * static_cast<size_t>(d);
        }
        return;
    }
    const uint32_t rc = st.right_child[u];
    const uint32_t S = next_pow2(st.node_deg(u));
    if (is_r4_supernode_shape(st, u, S)) {
        tree.leaf_mat_offset[lc] = 0u;
        tree.leaf_mat_offset[rc] = 0u;
        tree.node_fft_size[u] = S;
        tree.node_fft_size[lc] = S;
        tree.node_fft_size[rc] = S;

        tree.freq_left_offset[u] = next_freq_off;
        next_freq_off += S;
        tree.freq_right_offset[u] = next_freq_off;
        next_freq_off += S;

        tree.freq_left_offset[lc] = next_freq_off;
        next_freq_off += S;
        tree.freq_right_offset[lc] = next_freq_off;
        next_freq_off += S;

        tree.freq_left_offset[rc] = next_freq_off;
        next_freq_off += S;
        tree.freq_right_offset[rc] = next_freq_off;
        next_freq_off += S;

        plan_sparse_tree_layout_gf32_rec(tree, st.left_child[lc], total_freq_elems,
                                         next_freq_off, next_leaf_off);
        plan_sparse_tree_layout_gf32_rec(tree, st.right_child[lc], total_freq_elems,
                                         next_freq_off, next_leaf_off);
        plan_sparse_tree_layout_gf32_rec(tree, st.left_child[rc], total_freq_elems,
                                         next_freq_off, next_leaf_off);
        plan_sparse_tree_layout_gf32_rec(tree, st.right_child[rc], total_freq_elems,
                                         next_freq_off, next_leaf_off);
        return;
    }

    tree.node_fft_size[u] = S;
    tree.freq_left_offset[u] = next_freq_off;
    next_freq_off += S;
    tree.freq_right_offset[u] = next_freq_off;
    next_freq_off += S;

    plan_sparse_tree_layout_gf32_rec(tree, lc, total_freq_elems, next_freq_off, next_leaf_off);
    plan_sparse_tree_layout_gf32_rec(tree, rc, total_freq_elems, next_freq_off, next_leaf_off);
}

// Degree-skipped top-2-stage scalar GF(2^32) FFT of monic grandchild `gc` (deg <= Q = S / 4)
// into `dst[0..S-1]`.
inline void fft_grandchild_gf32_into(const SubproductTree<uint32_t>& st,
                                     uint32_t gc,
                                     uint32_t Q,
                                     uint32_t log_q,
                                     uint32_t* dst) noexcept {
    const uint32_t deg = st.node_deg(gc);
    const uint32_t* poly = st.node_poly(gc);
    const uint32_t copy_n = (deg < Q) ? (deg + 1u) : Q;
    std::memcpy(dst, poly, static_cast<size_t>(copy_n) * sizeof(uint32_t));
    if (copy_n < Q) {
        std::memset(dst + copy_n, 0, static_cast<size_t>(Q - copy_n) * sizeof(uint32_t));
    }
    uint32_t* q1 = dst + Q;
    uint32_t* q2 = dst + size_t{2u} * Q;
    uint32_t* q3 = dst + size_t{3u} * Q;
    std::memcpy(q1, dst, static_cast<size_t>(Q) * sizeof(uint32_t));
    std::memcpy(q2, dst, static_cast<size_t>(Q) * sizeof(uint32_t));
    std::memcpy(q3, dst, static_cast<size_t>(Q) * sizeof(uint32_t));
    if (deg == Q) {
        const uint32_t tw1 = eval_s_gf32(log_q, omega32(2u * Q));
        q1[0] ^= 1u;
        q2[0] ^= tw1;
        q3[0] ^= (tw1 ^ 1u);
    }
    lch_fft_scalar_gf32_impl(dst, Q, 0u, false);
    lch_fft_scalar_gf32_impl(q1, Q, omega32(Q), false);
    lch_fft_scalar_gf32_impl(q2, Q, omega32(2u * Q), false);
    lch_fft_scalar_gf32_impl(q3, Q, omega32(3u * Q), false);
}

inline void combine_r4_supernode_gf32(SparsePayloadTree<uint32_t>& tree,
                                      uint32_t u,
                                      uint32_t* tmp_prod,
                                      const KernelTable& kt) noexcept {
    auto& st = tree.scalar_tree;
    const uint32_t deg = st.node_deg(u);
    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    const uint32_t S = tree.node_fft_size[u];

    // P0-1 sentinel: stamp unambiguous (OMIT, R4OM) tag pair (never 0u or 1u!) on omitted
    // absorbed R4 children so every generic SubproductTree consumer detects omission and
    // lazily reconstructs from c0..c3 while zeroed/tampered non-monic nodes stay rejected.
    uint32_t* plc = st.poly_pool + st.poly_offset[lc];
    uint32_t* prc = st.poly_pool + st.poly_offset[rc];
    plc[0] = kOmittedR4Magic0;
    plc[st.node_deg(lc)] = kOmittedR4MagicLead;
    prc[0] = kOmittedR4Magic0;
    prc[st.node_deg(rc)] = kOmittedR4MagicLead;

    uint32_t* fl = tree.freq_pool + tree.freq_left_offset[u];
    uint32_t* fr = tree.freq_pool + tree.freq_right_offset[u];
    uint32_t* b0 = tree.freq_pool + tree.freq_left_offset[lc];
    uint32_t* b1 = tree.freq_pool + tree.freq_right_offset[lc];
    uint32_t* b2 = tree.freq_pool + tree.freq_left_offset[rc];
    uint32_t* b3 = tree.freq_pool + tree.freq_right_offset[rc];

    // Input layout: b1 = A0, b0 = A1, b3 = A2, b2 = A3 on V_S.
    kt.mul_vec_gf32(fl, b1, b0, S);       // fl = A0 * A1
    kt.mul_vec_gf32(fr, b3, b2, S);       // fr = A2 * A3
    kt.mul_vec_gf32(b0, b0, fr, S);       // b0 = A1 * A2 * A3
    kt.mul_vec_gf32(b1, b1, fr, S);       // b1 = A0 * A2 * A3
    kt.mul_vec_gf32(b2, b2, fl, S);       // b2 = A3 * A0 * A1
    kt.mul_vec_gf32(b3, b3, fl, S);       // b3 = A2 * A0 * A1
    kt.mul_vec_gf32(tmp_prod, fl, fr, S); // tmp_prod = A_u on V_S

    lch_ifft_scalar_gf32_impl(tmp_prod, S, 0u);
    uint32_t* poly_u = st.poly_pool + st.poly_offset[u];
    const uint32_t copy_n = (deg < S) ? (deg + 1u) : S;
    std::memcpy(poly_u, tmp_prod, static_cast<size_t>(copy_n) * sizeof(uint32_t));
    poly_u[deg] = 1u;
}

// Single-pass bottom-up fused builder over pre-laid-out `tree` using caller-owned
// `tmp_prod[0..next_pow2(deg(u))-1]`.
bool fill_fused_sparse_tree_gf32_rec(uint32_t u,
                                     SparsePayloadTree<uint32_t>& tree,
                                     uint32_t* tmp_prod,
                                     const KernelTable& kt,
                                     const Gf16LogExpTables& tbl) noexcept {
    auto& st = tree.scalar_tree;
    const uint32_t lo = st.node_begin[u];
    const uint32_t deg = st.node_deg(u);
    const uint32_t lc = st.left_child[u];

    if (lc == SubproductTree<uint32_t>::kNoChild) {
        uint32_t* poly_u = st.poly_pool + st.poly_offset[u];
        if (!build_small_monic_novel_t(st.roots + lo, deg, poly_u)) {
            return false;
        }
        if (deg >= 2u) {
            uint32_t* mat = tree.leaf_mat_pool + tree.leaf_mat_offset[u];
            for (uint32_t k = 0u; k < deg; ++k) {
                synth_div_novel_col_t(poly_u, deg, st.roots[lo + k], mat, k, tbl);
            }
        }
        return true;
    }

    const uint32_t rc = st.right_child[u];
    const uint32_t S = tree.node_fft_size[u];
    if (tree.node_fft_size[lc] == S) {
        // Radix-4 supernode: recursively fill all 4 grandchildren, then fuse FFT + mul + IFFT.
        const uint32_t c0 = st.left_child[lc];
        const uint32_t c1 = st.right_child[lc];
        const uint32_t c2 = st.left_child[rc];
        const uint32_t c3 = st.right_child[rc];
        if (!fill_fused_sparse_tree_gf32_rec(c0, tree, tmp_prod, kt, tbl) ||
            !fill_fused_sparse_tree_gf32_rec(c1, tree, tmp_prod, kt, tbl) ||
            !fill_fused_sparse_tree_gf32_rec(c2, tree, tmp_prod, kt, tbl) ||
            !fill_fused_sparse_tree_gf32_rec(c3, tree, tmp_prod, kt, tbl)) {
            return false;
        }
        const uint32_t Q = S >> 2u;
        const uint32_t log_q = floor_log2(Q);
        uint32_t* b0 = tree.freq_pool + tree.freq_left_offset[lc];
        uint32_t* b1 = tree.freq_pool + tree.freq_right_offset[lc];
        uint32_t* b2 = tree.freq_pool + tree.freq_left_offset[rc];
        uint32_t* b3 = tree.freq_pool + tree.freq_right_offset[rc];
        fft_grandchild_gf32_into(st, c0, Q, log_q, b1);
        fft_grandchild_gf32_into(st, c1, Q, log_q, b0);
        fft_grandchild_gf32_into(st, c2, Q, log_q, b3);
        fft_grandchild_gf32_into(st, c3, Q, log_q, b2);
        combine_r4_supernode_gf32(tree, u, tmp_prod, kt);
        return true;
    }

    // Binary internal node: fill both children, FFT into fl/fr, multiply via SIMD, IFFT parent.
    if (!fill_fused_sparse_tree_gf32_rec(lc, tree, tmp_prod, kt, tbl) ||
        !fill_fused_sparse_tree_gf32_rec(rc, tree, tmp_prod, kt, tbl)) {
        return false;
    }
    uint32_t* fl = tree.freq_pool + tree.freq_left_offset[u];
    uint32_t* fr = tree.freq_pool + tree.freq_right_offset[u];
    const uint32_t deg_l = st.node_deg(lc);
    const uint32_t deg_r = st.node_deg(rc);
    std::memcpy(fl, st.node_poly(lc), static_cast<size_t>(deg_l + 1u) * sizeof(uint32_t));
    if (deg_l + 1u < S) {
        std::memset(fl + deg_l + 1u, 0, static_cast<size_t>(S - (deg_l + 1u)) * sizeof(uint32_t));
    }
    std::memcpy(fr, st.node_poly(rc), static_cast<size_t>(deg_r + 1u) * sizeof(uint32_t));
    if (deg_r + 1u < S) {
        std::memset(fr + deg_r + 1u, 0, static_cast<size_t>(S - (deg_r + 1u)) * sizeof(uint32_t));
    }
    lch_fft_scalar_gf32_impl(fl, S, 0u, false);
    lch_fft_scalar_gf32_impl(fr, S, 0u, false);
    kt.mul_vec_gf32(tmp_prod, fl, fr, S);
    lch_ifft_scalar_gf32_impl(tmp_prod, S, 0u);
    uint32_t* poly_u = st.poly_pool + st.poly_offset[u];
    const uint32_t copy_n = (deg < S) ? (deg + 1u) : S;
    std::memcpy(poly_u, tmp_prod, static_cast<size_t>(copy_n) * sizeof(uint32_t));
    poly_u[deg] = 1u;
    return true;
}

// Allocate and plan the entire SparsePayloadTree<uint32_t> layout (metadata, roots, pools,
// and deterministic freq/leaf offsets) without filling polynomials or frequencies yet.
bool allocate_and_plan_fused_sparse_tree_gf32(const uint32_t* repair_coords,
                                              uint32_t k_s,
                                              SparsePayloadTree<uint32_t>& out_tree,
                                              Workspace& ws) noexcept {
    out_tree = SparsePayloadTree<uint32_t>{};
    if (k_s > FieldTraits<uint32_t>::kMaxFftSize || (k_s > 0u && !repair_coords)) {
        return false;
    }
    if (k_s == 0u) {
        return build_subproduct_tree_coords_impl<uint32_t>(
            nullptr, 0u, SparsePayloadTree<uint32_t>::kMaxLeaf, out_tree.scalar_tree, ws);
    }

    const Workspace::Mark start_mark = ws.mark();
    auto& st = out_tree.scalar_tree;
    st.num_roots = k_s;

    uint32_t num_nodes = 0u;
    size_t total_poly_elems = 0u;
    count_tree_layout_rec(0u, k_s, SparsePayloadTree<uint32_t>::kMaxLeaf,
                          num_nodes, total_poly_elems);

    uint32_t* roots_buf = ws.alloc<uint32_t>(k_s);
    st.node_begin = ws.alloc<uint32_t>(num_nodes);
    st.node_end = ws.alloc<uint32_t>(num_nodes);
    st.left_child = ws.alloc<uint32_t>(num_nodes);
    st.right_child = ws.alloc<uint32_t>(num_nodes);
    st.poly_offset = ws.alloc<size_t>(num_nodes);
    st.poly_pool = ws.alloc<uint32_t>(total_poly_elems);
    if (!roots_buf || !st.node_begin || !st.node_end || !st.left_child ||
        !st.right_child || !st.poly_offset || !st.poly_pool) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<uint32_t>{};
        return false;
    }
    for (uint32_t i = 0u; i < k_s; ++i) {
        roots_buf[i] = omega32(repair_coords[i]);
    }
    st.num_nodes = num_nodes;
    st.roots = roots_buf;

    uint32_t next_node = 0u;
    size_t next_poly_off = 0u;
    plan_tree_layout_rec(0u, k_s, SparsePayloadTree<uint32_t>::kMaxLeaf, next_node, next_poly_off,
                         st.node_begin, st.node_end, st.left_child, st.right_child, st.poly_offset);

    if (k_s == 1u) {
        st.poly_pool[0] = roots_buf[0];
        st.poly_pool[1] = 1u;
        return true;
    }

    size_t total_freq_elems = 0u;
    size_t total_leaf_mat_elems = 0u;
    bool has_multi_leaf = false;
    bool has_r4 = false;
    count_sparse_tree_layout_gf32_rec(st, 0u, total_freq_elems, total_leaf_mat_elems,
                                      has_multi_leaf, has_r4);

    out_tree.has_multi_leaf = has_multi_leaf;
    out_tree.absorbed_r4_polys_omitted = has_r4;
    out_tree.freq_pool_elems = total_freq_elems;
    out_tree.leaf_mat_pool_elems = total_leaf_mat_elems;
    out_tree.leaf_mat_offset = ws.alloc<size_t>(num_nodes);
    if (!out_tree.leaf_mat_offset) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<uint32_t>{};
        return false;
    }
    if (total_freq_elems > 0u) {
        out_tree.freq_left_offset = ws.alloc<size_t>(num_nodes);
        out_tree.freq_right_offset = ws.alloc<size_t>(num_nodes);
        out_tree.node_fft_size = ws.alloc<uint32_t>(num_nodes);
        out_tree.freq_pool = ws.alloc<uint32_t>(total_freq_elems);
        if (!out_tree.freq_left_offset || !out_tree.freq_right_offset ||
            !out_tree.node_fft_size || !out_tree.freq_pool) {
            ws.rewind(start_mark);
            out_tree = SparsePayloadTree<uint32_t>{};
            return false;
        }
    }
    if (total_leaf_mat_elems > 0u) {
        out_tree.leaf_mat_pool = ws.alloc<uint32_t>(total_leaf_mat_elems);
        if (!out_tree.leaf_mat_pool) {
            ws.rewind(start_mark);
            out_tree = SparsePayloadTree<uint32_t>{};
            return false;
        }
    }

    size_t next_freq_off = 0u;
    size_t next_leaf_off = 0u;
    plan_sparse_tree_layout_gf32_rec(out_tree, 0u, total_freq_elems, next_freq_off, next_leaf_off);
    if (next_freq_off != total_freq_elems || next_leaf_off != total_leaf_mat_elems) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<uint32_t>{};
        return false;
    }
    return true;
}

bool build_sparse_payload_tree_gf32_fused_impl(const uint32_t* repair_coords,
                                               uint32_t k_s,
                                               SparsePayloadTree<uint32_t>& out_tree,
                                               Workspace& ws) noexcept {
    const Workspace::Mark start_mark = ws.mark();
    if (!allocate_and_plan_fused_sparse_tree_gf32(repair_coords, k_s, out_tree, ws)) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<uint32_t>{};
        return false;
    }
    if (k_s <= 1u) {
        return true;
    }
    const KernelTable& kt = get_kernels();
    const auto& tbl = gf16_log_exp_tables();
    const uint32_t S_root = next_pow2(k_s);
    Workspace::Scope tmp_scope(ws);
    uint32_t* tmp_prod = (out_tree.freq_pool_elems > 0u) ? ws.alloc<uint32_t>(S_root) : nullptr;
    if (out_tree.freq_pool_elems > 0u && !tmp_prod) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<uint32_t>{};
        return false;
    }
    if (!fill_fused_sparse_tree_gf32_rec(0u, out_tree, tmp_prod, kt, tbl)) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<uint32_t>{};
        return false;
    }
    return true;
}

bool build_two_sparse_payload_trees_gf32_par_impl(const uint32_t* left_coords,
                                                  uint32_t deg_l,
                                                  const uint32_t* right_coords,
                                                  uint32_t deg_r,
                                                  SparsePayloadTree<uint32_t>& left_tree,
                                                  Workspace& ws_left,
                                                  SparsePayloadTree<uint32_t>& right_tree,
                                                  Workspace& ws_right,
                                                  ParallelForFn parallel_for,
                                                  uint32_t eff_threads) noexcept {
    // Clear both output trees BEFORE early return on alias/overlap rejection so callers never
    // retain stale valid trees after a failed build, while leaving workspace marks untouched.
    left_tree = SparsePayloadTree<uint32_t>{};
    right_tree = SparsePayloadTree<uint32_t>{};
    if (&left_tree == &right_tree || workspaces_overlap(ws_left, ws_right)) {
        return false;
    }
    const Workspace::Mark mark_l = ws_left.mark();
    const Workspace::Mark mark_r = ws_right.mark();

    auto fail_rollback = [&]() noexcept -> bool {
        ws_left.rewind(mark_l);
        ws_right.rewind(mark_r);
        left_tree = SparsePayloadTree<uint32_t>{};
        right_tree = SparsePayloadTree<uint32_t>{};
        return false;
    };

    const uint32_t eff = (eff_threads <= 1u || !parallel_for.enabled())
                             ? 1u
                             : std::min<uint32_t>(eff_threads, parallel_for.num_threads);

    // P1-4: Strictly inline when eff_threads <= 1 or parallel_for disabled.
    if (eff <= 1u) {
        if (!build_sparse_payload_tree_gf32_fused_impl(left_coords, deg_l, left_tree, ws_left) ||
            !build_sparse_payload_tree_gf32_fused_impl(right_coords, deg_r, right_tree, ws_right)) {
            return fail_rollback();
        }
        return true;
    }

    // Warm singletons once before spawning parallel tasks.
    const KernelTable& kt = get_kernels();
    const auto& tbl = gf16_log_exp_tables();

    // Parallel 2-way layout & allocation on disjoint ws_left / ws_right.
    uint8_t plan_ok[2] = {0u, 0u};
    parallel_for.run(size_t{2u}, [&](size_t b, size_t e) noexcept {
        for (size_t h = b; h < e; ++h) {
            if (h == 0u) {
                plan_ok[0] = allocate_and_plan_fused_sparse_tree_gf32(
                                 left_coords, deg_l, left_tree, ws_left)
                                 ? uint8_t{1u}
                                 : uint8_t{0u};
            } else {
                plan_ok[1] = allocate_and_plan_fused_sparse_tree_gf32(
                                 right_coords, deg_r, right_tree, ws_right)
                                 ? uint8_t{1u}
                                 : uint8_t{0u};
            }
        }
    });
    if (plan_ok[0] == 0u || plan_ok[1] == 0u) {
        return fail_rollback();
    }

    auto root_is_r4 = [](const SparsePayloadTree<uint32_t>& t) noexcept -> bool {
        if (t.scalar_tree.num_roots <= SparsePayloadTree<uint32_t>::kMaxLeaf ||
            t.freq_pool_elems == 0u || !t.node_fft_size) {
            return false;
        }
        const uint32_t lc = t.scalar_tree.left_child[0];
        const uint32_t rc = t.scalar_tree.right_child[0];
        const uint32_t S = t.node_fft_size[0];
        return lc != SubproductTree<uint32_t>::kNoChild &&
               rc != SubproductTree<uint32_t>::kNoChild &&
               S >= kSparseMinR4Size &&
               t.node_fft_size[lc] == S && t.node_fft_size[rc] == S;
    };

    if (eff >= 4u && root_is_r4(left_tree) && root_is_r4(right_tree)) {
        // 8-way parallel build across all 8 root grandchildren (4 left + 4 right)!
        SparsePayloadTree<uint32_t>* trees[2] = {&left_tree, &right_tree};
        const uint32_t S[2] = {left_tree.node_fft_size[0], right_tree.node_fft_size[0]};
        const uint32_t Q[2] = {S[0] >> 2u, S[1] >> 2u};
        const uint32_t log_q[2] = {floor_log2(Q[0]), floor_log2(Q[1])};

        Workspace::Scope tmp_scope_l(ws_left);
        Workspace::Scope tmp_scope_r(ws_right);
        uint32_t* tmp[2] = {ws_left.alloc<uint32_t>(S[0]), ws_right.alloc<uint32_t>(S[1])};
        if (!tmp[0] || !tmp[1]) {
            return fail_rollback();
        }

        uint32_t gc_node[8]{};
        uint32_t* gc_fft_dst[8]{};
        for (uint32_t h = 0u; h < 2u; ++h) {
            const auto& st = trees[h]->scalar_tree;
            const uint32_t lc = st.left_child[0];
            const uint32_t rc = st.right_child[0];
            gc_node[h * 4u + 0u] = st.left_child[lc];
            gc_node[h * 4u + 1u] = st.right_child[lc];
            gc_node[h * 4u + 2u] = st.left_child[rc];
            gc_node[h * 4u + 3u] = st.right_child[rc];
            // Matches combine_r4_supernode_gf32: A0->b1, A1->b0, A2->b3, A3->b2.
            gc_fft_dst[h * 4u + 0u] = trees[h]->freq_pool + trees[h]->freq_right_offset[lc];
            gc_fft_dst[h * 4u + 1u] = trees[h]->freq_pool + trees[h]->freq_left_offset[lc];
            gc_fft_dst[h * 4u + 2u] = trees[h]->freq_pool + trees[h]->freq_right_offset[rc];
            gc_fft_dst[h * 4u + 3u] = trees[h]->freq_pool + trees[h]->freq_left_offset[rc];
        }

        // Phase 1 + 2 fused per grandchild (8 completely disjoint tasks!):
        // fill grandchild subtree using quarter `tmp[h] + i * Q[h]`, then run its root 4-quarter FFT.
        uint8_t task_ok[8]{};
        parallel_for.run(size_t{8u}, [&](size_t b, size_t e) noexcept {
            for (size_t t = b; t < e; ++t) {
                const uint32_t h = static_cast<uint32_t>(t >> 2u);
                const uint32_t i = static_cast<uint32_t>(t & 3u);
                uint32_t* q_tmp = tmp[h] + static_cast<size_t>(i) * Q[h];
                if (!fill_fused_sparse_tree_gf32_rec(gc_node[t], *trees[h], q_tmp, kt, tbl)) {
                    task_ok[t] = 0u;
                    continue;
                }
                fft_grandchild_gf32_into(trees[h]->scalar_tree, gc_node[t], Q[h], log_q[h],
                                         gc_fft_dst[t]);
                task_ok[t] = 1u;
            }
        });
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (task_ok[t] == 0u) {
                return fail_rollback();
            }
        }

        // Phase 3: combine both roots in parallel (2 tasks).
        parallel_for.run(size_t{2u}, [&](size_t b, size_t e) noexcept {
            for (size_t h = b; h < e; ++h) {
                combine_r4_supernode_gf32(*trees[h], 0u, tmp[h], kt);
            }
        });
        return true;
    }

    // 2-way parallel fill (one thread per tree).
    Workspace::Scope tmp_scope_l(ws_left);
    Workspace::Scope tmp_scope_r(ws_right);
    uint32_t* tmp_l = (left_tree.freq_pool_elems > 0u)
                          ? ws_left.alloc<uint32_t>(next_pow2(deg_l))
                          : nullptr;
    uint32_t* tmp_r = (right_tree.freq_pool_elems > 0u)
                          ? ws_right.alloc<uint32_t>(next_pow2(deg_r))
                          : nullptr;
    if ((left_tree.freq_pool_elems > 0u && !tmp_l) ||
        (right_tree.freq_pool_elems > 0u && !tmp_r)) {
        return fail_rollback();
    }
    uint8_t fill_ok[2] = {0u, 0u};
    parallel_for.run(size_t{2u}, [&](size_t b, size_t e) noexcept {
        for (size_t h = b; h < e; ++h) {
            if (h == 0u) {
                fill_ok[0] = (deg_l <= 1u ||
                              fill_fused_sparse_tree_gf32_rec(0u, left_tree, tmp_l, kt, tbl))
                                 ? uint8_t{1u}
                                 : uint8_t{0u};
            } else {
                fill_ok[1] = (deg_r <= 1u ||
                              fill_fused_sparse_tree_gf32_rec(0u, right_tree, tmp_r, kt, tbl))
                                 ? uint8_t{1u}
                                 : uint8_t{0u};
            }
        }
    });
    if (fill_ok[0] == 0u || fill_ok[1] == 0u) {
        return fail_rollback();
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

void fallback_fft_slab_gf8(uint8_t* p0,
                           size_t row_stride,
                           uint32_t log_n,
                           uint8_t shift,
                           size_t nbytes,
                           bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint8_t tw = eval_s_gf8(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint8_t>(tw ^ static_cast<uint8_t>(
                    lch_twiddle_diff(st, plain_ctz32(g))));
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

void fallback_fft_slab_gf16(kernels::PlaneSlab slab,
                            uint32_t log_n,
                            uint16_t shift,
                            size_t nbytes,
                            bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint16_t tw = eval_s_gf16(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(tw ^ static_cast<uint16_t>(
                    lch_twiddle_diff(st, plain_ctz32(g))));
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

void fallback_fft_slab_gf32(kernels::PlaneSlab slab,
                            uint32_t log_n,
                            uint32_t shift,
                            size_t nbytes,
                            bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint32_t tw = eval_s_gf32(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, plain_ctz32(g));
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

// Strict-aliasing-safe inline byte XOR for small contiguous blocks (< 128 B) or scalar fallback.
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

inline void zero_pad_plane(uint8_t* plane,
                           uint32_t from_row,
                           uint32_t total_rows,
                           size_t row_stride,
                           size_t nbytes) noexcept {
    if (from_row >= total_rows || nbytes == 0u) {
        return;
    }
    if (row_stride == nbytes) {
        std::memset(plane + static_cast<size_t>(from_row) * row_stride, 0,
                    static_cast<size_t>(total_rows - from_row) * row_stride);
        return;
    }
    for (uint32_t r = from_row; r < total_rows; ++r) {
        std::memset(plane + static_cast<size_t>(r) * row_stride, 0, nbytes);
    }
}

inline void copy_and_zero_pad_plane(uint8_t* dst,
                                    const uint8_t* src,
                                    uint32_t copy_rows,
                                    uint32_t total_rows,
                                    size_t row_stride,
                                    size_t nbytes) noexcept {
    if (row_stride == nbytes) {
        if (copy_rows > 0u) {
            std::memcpy(dst, src, static_cast<size_t>(copy_rows) * row_stride);
        }
        if (copy_rows < total_rows) {
            std::memset(dst + static_cast<size_t>(copy_rows) * row_stride, 0,
                        static_cast<size_t>(total_rows - copy_rows) * row_stride);
        }
        return;
    }
    for (uint32_t r = 0u; r < copy_rows; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * row_stride,
                    src + static_cast<size_t>(r) * row_stride, nbytes);
    }
    for (uint32_t r = copy_rows; r < total_rows; ++r) {
        std::memset(dst + static_cast<size_t>(r) * row_stride, 0, nbytes);
    }
}

inline void xor_slab_plane(uint8_t* dst,
                           const uint8_t* src,
                           uint32_t rows,
                           size_t row_stride,
                           size_t nbytes,
                           const kernels::KernelTable* kt) noexcept {
    if (rows == 0u || nbytes == 0u) {
        return;
    }
    if (row_stride == nbytes) {
        const size_t total = static_cast<size_t>(rows) * row_stride;
        if (kt != nullptr) {
            kt->xor_buf(dst, src, total);
        } else {
            xor_bytes_inline(dst, src, total);
        }
        return;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t* dr = dst + static_cast<size_t>(r) * row_stride;
        const uint8_t* sr = src + static_cast<size_t>(r) * row_stride;
        if (kt != nullptr) {
            kt->xor_buf(dr, sr, nbytes);
        } else {
            xor_bytes_inline(dr, sr, nbytes);
        }
    }
}

inline kernels::PlaneSlab slice_slab2(kernels::PlaneSlab s, uint32_t row_off) noexcept {
    const size_t off = static_cast<size_t>(row_off) * s.row_stride;
    return kernels::make_slab2(s.p[0] + off, s.p[1] + off, s.row_stride);
}

inline kernels::PlaneSlab slice_slab4(kernels::PlaneSlab s, uint32_t row_off) noexcept {
    const size_t off = static_cast<size_t>(row_off) * s.row_stride;
    return kernels::make_slab4(s.p[0] + off, s.p[1] + off,
                               s.p[2] + off, s.p[3] + off, s.row_stride);
}

enum class SparseNodeMode : uint8_t {
    Binary = 0u,
    Radix4 = 1u,
    Invalid = 2u,
};

template <typename T>
struct R4SupernodeInfo {
    uint32_t c[4]{};
    uint32_t deg[4]{};
    const T* b_freq[4]{};
};

// Strictly validates whether internal node `u` is Binary, a valid Radix-4 supernode,
// or tampered/Invalid (rejecting partial supernode tags, S < kSparseMinR4Size, leaf/OOB
// absorbed children, grandchild midpoint mismatches, or any out-of-bounds frequency slot).
template <typename T>
SparseNodeMode inspect_sparse_internal_node(const SparsePayloadTree<T>& tree,
                                            uint32_t u,
                                            uint32_t lo,
                                            uint32_t mid,
                                            uint32_t hi,
                                            uint32_t lc,
                                            uint32_t rc,
                                            uint32_t S,
                                            R4SupernodeInfo<T>& out_r4) noexcept {
    const auto& st = tree.scalar_tree;
    const bool lc_tagged = (tree.node_fft_size[lc] == S);
    const bool rc_tagged = (tree.node_fft_size[rc] == S);
    if (!lc_tagged && !rc_tagged) {
        return SparseNodeMode::Binary;
    }
    if (lc_tagged != rc_tagged || S < kSparseMinR4Size) {
        return SparseNodeMode::Invalid;
    }
    const uint32_t c0 = st.left_child[lc];
    const uint32_t c1 = st.right_child[lc];
    const uint32_t c2 = st.left_child[rc];
    const uint32_t c3 = st.right_child[rc];
    if (c0 == SubproductTree<T>::kNoChild || c1 == SubproductTree<T>::kNoChild ||
        c2 == SubproductTree<T>::kNoChild || c3 == SubproductTree<T>::kNoChild ||
        c0 >= st.num_nodes || c1 >= st.num_nodes || c2 >= st.num_nodes || c3 >= st.num_nodes ||
        c0 == c1 || c2 == c3) {
        return SparseNodeMode::Invalid;
    }
    const uint32_t deg_l = mid - lo;
    const uint32_t deg_r = hi - mid;
    const uint32_t mid_l = lo + (deg_l >> 1u);
    const uint32_t mid_r = mid + (deg_r >> 1u);
    if (st.node_begin[c0] != lo || st.node_end[c0] != mid_l ||
        st.node_begin[c1] != mid_l || st.node_end[c1] != mid ||
        st.node_begin[c2] != mid || st.node_end[c2] != mid_r ||
        st.node_begin[c3] != mid_r || st.node_end[c3] != hi ||
        !(lo < mid_l && mid_l < mid && mid < mid_r && mid_r < hi)) {
        return SparseNodeMode::Invalid;
    }
    const uint32_t Q = S >> 2u;
    const uint32_t d0 = mid_l - lo;
    const uint32_t d1 = mid - mid_l;
    const uint32_t d2 = mid_r - mid;
    const uint32_t d3 = hi - mid_r;
    if (d0 > Q || d1 > Q || d2 > Q || d3 > Q) {
        return SparseNodeMode::Invalid;
    }
    // Verify all 6 cached frequency slots (u, lc, rc) at size S.
    if (tree.checked_freq(tree.freq_left_offset[u], S) == nullptr ||
        tree.checked_freq(tree.freq_right_offset[u], S) == nullptr) {
        return SparseNodeMode::Invalid;
    }
    const T* b0 = tree.checked_freq(tree.freq_left_offset[lc], S);
    const T* b1 = tree.checked_freq(tree.freq_right_offset[lc], S);
    const T* b2 = tree.checked_freq(tree.freq_left_offset[rc], S);
    const T* b3 = tree.checked_freq(tree.freq_right_offset[rc], S);
    if (b0 == nullptr || b1 == nullptr || b2 == nullptr || b3 == nullptr) {
        return SparseNodeMode::Invalid;
    }
    out_r4.c[0] = c0;
    out_r4.c[1] = c1;
    out_r4.c[2] = c2;
    out_r4.c[3] = c3;
    out_r4.deg[0] = d0;
    out_r4.deg[1] = d1;
    out_r4.deg[2] = d2;
    out_r4.deg[3] = d3;
    out_r4.b_freq[0] = b0;
    out_r4.b_freq[1] = b1;
    out_r4.b_freq[2] = b2;
    out_r4.b_freq[3] = b3;
    return SparseNodeMode::Radix4;
}

inline kernels::ConstPlaneSlab as_const_slab2(kernels::PlaneSlab s) noexcept {
    return kernels::make_const_slab2(s.p[0], s.p[1], s.row_stride);
}

inline kernels::ConstPlaneSlab as_const_slab4(kernels::PlaneSlab s) noexcept {
    return kernels::make_const_slab4(s.p[0], s.p[1], s.p[2], s.p[3], s.row_stride);
}

// True when `kt->fft_subcoset_gf*` with `sub_log_n == log_n` executes a fused out-of-place
// top Radix-8/4/2 FFT pass (`fft_gf*_oop_slab`). Other backends either copy row-by-row or
// split the top stage via unfused R2 loops, where 1 contiguous copy + `kt->fft_gf*` is faster.
inline bool kernel_has_fused_oop_fft(const kernels::KernelTable* kt) noexcept {
    if (kt == nullptr) {
        return false;
    }
    return kt->isa == IsaLevel::Avx512Gfni ||
           kt->isa == IsaLevel::Avx512 ||
           kt->isa == IsaLevel::Neon ||
           kt->isa == IsaLevel::Avx128 ||
           kt->isa == IsaLevel::Ssse3;
}

// ============================================================================
// Track W-2 [W2-S1b] + [W2-MT]: Simultaneous Derivative + Cross Evaluation
// Reusing Cached SparsePayloadTree<uint32_t> (+ P0-1 Const-Safe Bostan Fallback)
// ============================================================================

inline uint32_t find_empty_coset_gf32(const uint32_t* roots,
                                      uint32_t n,
                                      uint32_t root_q) noexcept {
    const uint32_t shift_bits = 32u - root_q;
    const uint32_t num_cosets = (shift_bits >= 10u) ? 1024u : (uint32_t{1u} << shift_bits);
    if (num_cosets <= 1u) {
        return 0xFFFFFFFFu;
    }
    uint64_t used_bits[16]{};
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t idx = omega32_index(roots[i]);
        const uint32_t c = idx >> root_q;
        if (c < num_cosets) {
            used_bits[c >> 6u] |= (uint64_t{1u} << (c & 63u));
        }
    }
    const uint32_t words = (num_cosets + 63u) >> 6u;
    for (uint32_t w = 0u; w < words; ++w) {
        const uint64_t free_mask = ~used_bits[w];
        if (free_mask != 0u) {
            const uint32_t cand = (w << 6u) + plain_ctz64(free_mask);
            if (cand < num_cosets) {
                return cand;
            }
        }
    }
    return 0xFFFFFFFFu;
}

// Compute formal novel-basis derivative of monic length-(n+1) `root_p` into `dst[0..S0-1]`
// (where S0 = next_pow2(n), zero-padded to S0). Exact for both n < S0 and n == S0!
inline void prepare_root_deriv_gf32(const uint32_t* root_p,
                                    uint32_t n,
                                    uint32_t S0,
                                    uint32_t* dst) noexcept {
    if (n < S0) {
        std::memcpy(dst, root_p, (static_cast<size_t>(n) + 1u) * sizeof(uint32_t));
        deriv_novel_scalar_gf32(dst, static_cast<size_t>(n) + 1u);
        if (static_cast<size_t>(n) + 1u < S0) {
            std::memset(dst + n + 1u, 0, (static_cast<size_t>(S0) - (static_cast<size_t>(n) + 1u)) * sizeof(uint32_t));
        }
    } else {
        // n == S0 (power of two): X_bar_{S0}(x) = s_{root_q}(x) has formal derivative 1 = X_bar_0(x).
        std::memcpy(dst, root_p, static_cast<size_t>(S0) * sizeof(uint32_t));
        deriv_novel_scalar_gf32(dst, static_cast<size_t>(S0));
        dst[0] ^= root_p[S0];
    }
}

// Reduce `other_poly[0..other_len-1]` modulo monic `root_p[0..n]` into `dst[0..S0-1]`
// (zero-padded to S0). Sets `out_all_zero = true` iff remainder is identically 0.
bool prepare_root_cross_rem_gf32(const uint32_t* other_poly,
                                 size_t other_len,
                                 const uint32_t* root_p,
                                 uint32_t n,
                                 uint32_t S0,
                                 uint32_t* dst,
                                 bool& out_all_zero,
                                 Workspace& ws,
                                 const Gf16LogExpTables& tbl) noexcept {
    size_t eff_len = other_len;
    while (eff_len > 0u && other_poly[eff_len - 1u] == 0u) {
        --eff_len;
    }
    if (eff_len == 0u) {
        out_all_zero = true;
        return true;
    }
    if (eff_len <= n) {
        std::memcpy(dst, other_poly, eff_len * sizeof(uint32_t));
        if (eff_len < S0) {
            std::memset(dst + eff_len, 0, (static_cast<size_t>(S0) - eff_len) * sizeof(uint32_t));
        }
    } else if (eff_len == static_cast<size_t>(n) + 1u) {
        const uint32_t c_top = other_poly[n];
        if (c_top == 1u) {
            for (uint32_t i = 0u; i < n; ++i) {
                dst[i] = other_poly[i] ^ root_p[i];
            }
        } else {
            for (uint32_t i = 0u; i < n; ++i) {
                dst[i] = other_poly[i] ^ gf32_mul_log_with_tables(c_top, root_p[i], tbl);
            }
        }
        if (n < S0) {
            std::memset(dst + n, 0, static_cast<size_t>(S0 - n) * sizeof(uint32_t));
        }
    } else {
        if (!poly_rem_novel_t(other_poly, eff_len, root_p, n, dst, ws)) {
            return false;
        }
        if (n < S0) {
            std::memset(dst + n, 0, static_cast<size_t>(S0 - n) * sizeof(uint32_t));
        }
    }
    bool all_zero = true;
    for (uint32_t i = 0u; i < n; ++i) {
        if (dst[i] != 0u) {
            all_zero = false;
            break;
        }
    }
    out_all_zero = all_zero;
    return true;
}

// Compute R4 adjoint child input `child_out[0..Q-1] = XOR_{q=0..3} IFFT(b_i[q] * work[q], Q, omega(q*Q))`
// using caller-owned scratch `tmp_q[0..Q-1]`. For small Q <= 32, batch all 4 contiguous quarters
// into a single 4*Q-element SIMD `mul_vec_gf32` call (512 B L1 buffer) so AVX2/AVX-512 fill full
// vectors and cut indirect dispatch overhead (-3.7%..-6.8% Avx512Gfni, -18.6%..-21.8% Avx2Gfni).
inline void r4_adjoint_quarter_fold_gf32(const uint32_t* work_freq,
                                         const uint32_t* bi_freq,
                                         uint32_t Q,
                                         uint32_t* child_out,
                                         uint32_t* tmp_q,
                                         const KernelTable& kt) noexcept {
    if (Q <= 32u) {
        alignas(64) uint32_t prod[128];
        kt.mul_vec_gf32(prod, bi_freq, work_freq, 4u * Q);
        lch_ifft_scalar_gf32_impl(prod, Q, 0u);
        for (uint32_t q = 1u; q < 4u; ++q) {
            lch_ifft_scalar_gf32_impl(prod + static_cast<size_t>(q) * Q, Q, omega32(q * Q));
        }
        const uint32_t* p0 = prod;
        const uint32_t* p1 = prod + Q;
        const uint32_t* p2 = prod + static_cast<size_t>(2u) * Q;
        const uint32_t* p3 = prod + static_cast<size_t>(3u) * Q;
        for (uint32_t f = 0u; f < Q; ++f) {
            child_out[f] = p0[f] ^ p1[f] ^ p2[f] ^ p3[f];
        }
        return;
    }
    kt.mul_vec_gf32(child_out, bi_freq, work_freq, Q);
    lch_ifft_scalar_gf32_impl(child_out, Q, 0u);
    for (uint32_t q = 1u; q < 4u; ++q) {
        const size_t q_off = static_cast<size_t>(q) * Q;
        kt.mul_vec_gf32(tmp_q, bi_freq + q_off, work_freq + q_off, Q);
        lch_ifft_scalar_gf32_impl(tmp_q, Q, omega32(q * Q));
        for (uint32_t f = 0u; f < Q; ++f) {
            child_out[f] ^= tmp_q[f];
        }
    }
}

// Fast 4x256-entry stack LUT for F_2-linear `eval_s_gf32(root_q, x) ^ sq_sigma`.
// Built once in <1 us per adjoint call; replaces up to 15 GF(2^32) squarings per root
// (~560 cycles) with 4 L1 table loads + 4 XORs (~3 cycles).
struct Gf32SValLut {
    uint32_t t[4][256]{};
    uint32_t sq_sigma = 0u;

    void init(uint32_t root_q, uint32_t sigma_s) noexcept {
        sq_sigma = sigma_s;
        uint32_t basis[32]{};
        for (uint32_t bit = 0u; bit < 32u; ++bit) {
            basis[bit] = eval_s_gf32(root_q, uint32_t{1u} << bit);
        }
        for (uint32_t byte_idx = 0u; byte_idx < 4u; ++byte_idx) {
            t[byte_idx][0] = 0u;
            for (uint32_t v = 1u; v < 256u; ++v) {
                const uint32_t lsb = v & (~v + 1u);
                const uint32_t b = plain_ctz32(lsb);
                t[byte_idx][v] = t[byte_idx][v ^ lsb] ^ basis[byte_idx * 8u + b];
            }
        }
    }

    [[nodiscard]] inline uint32_t eval(uint32_t x) const noexcept {
        return t[0][x & 0xFFu] ^
               t[1][(x >> 8u) & 0xFFu] ^
               t[2][(x >> 16u) & 0xFFu] ^
               t[3][x >> 24u] ^ sq_sigma;
    }
};

// Simultaneous top-down adjoint descent on `SparsePayloadTree<uint32_t>` reusing cached
// `b0..b3`, `fl, fr`, and `leaf_mat_pool` for BOTH `work_d -> out_deriv` and optional
// `work_c -> out_cross` (when `work_c != nullptr`).
bool sparse_adjoint_dual_eval_rec_gf32(uint32_t u,
                                       uint32_t* work_d,
                                       uint32_t* work_c,
                                       uint32_t work_cap,
                                       EvalWorkMode work_mode,
                                       uint32_t root_q,
                                       uint32_t sq_sigma,
                                       const SparsePayloadTree<uint32_t>& tree,
                                       uint32_t* out_deriv,
                                       uint32_t* out_cross,
                                       Workspace& ws,
                                       const KernelTable& kt,
                                       const Gf16LogExpTables& tbl,
                                       bool square_leaf = false,
                                       const Gf32SValLut* s_lut = nullptr) noexcept {
    const auto& st = tree.scalar_tree;
    if (u >= st.num_nodes) {
        return false;
    }
    const uint32_t lo = st.node_begin[u];
    const uint32_t hi = st.node_end[u];
    if (hi < lo || hi > st.num_roots) {
        return false;
    }
    const uint32_t d = hi - lo;
    if (d == 0u) {
        return true;
    }
    if (d == 1u) {
        if (work_mode != EvalWorkMode::ReversedSos) {
            return false;
        }
        const uint32_t s_scale = s_lut ? s_lut->eval(st.roots[lo])
                                       : (eval_s_gf32(root_q, st.roots[lo]) ^ sq_sigma);
        if (square_leaf && s_scale == 0u) {
            out_deriv[lo] = 0u;
            if (work_c != nullptr) {
                out_cross[lo] = 0u;
            }
            return true;
        }
        const uint32_t wd0 = square_leaf ? gf32_square(work_d[0]) : work_d[0];
        out_deriv[lo] = gf32_mul_log_with_tables(wd0, s_scale, tbl);
        if (work_c != nullptr) {
            out_cross[lo] = gf32_mul_log_with_tables(work_c[0], s_scale, tbl);
        }
        return true;
    }

    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    if (lc == SubproductTree<uint32_t>::kNoChild) {
        if (work_mode != EvalWorkMode::ReversedSos || rc != SubproductTree<uint32_t>::kNoChild) {
            return false;
        }
        const uint32_t* mat = tree.checked_leaf_mat(u, d);
        if (mat == nullptr) {
            return false;
        }
        for (uint32_t k = 0u; k < d; ++k) {
            const uint32_t s_scale = s_lut ? s_lut->eval(st.roots[lo + k])
                                           : (eval_s_gf32(root_q, st.roots[lo + k]) ^ sq_sigma);
            if (square_leaf && s_scale == 0u) {
                out_deriv[lo + k] = 0u;
                if (work_c != nullptr) {
                    out_cross[lo + k] = 0u;
                }
                continue;
            }
            uint32_t acc_d = work_d[d - 1u];
            if (work_c != nullptr) {
                uint32_t acc_c = work_c[d - 1u];
                for (uint32_t j = 0u; j + 1u < d; ++j) {
                    const uint32_t mjk = mat[static_cast<size_t>(j) * d + k];
                    if (mjk != 0u) {
                        const uint32_t wd = work_d[j];
                        const uint32_t wc = work_c[j];
                        if (wd != 0u) {
                            acc_d ^= gf32_mul_log_with_tables(mjk, wd, tbl);
                        }
                        if (wc != 0u) {
                            acc_c ^= gf32_mul_log_with_tables(mjk, wc, tbl);
                        }
                    }
                }
                const uint32_t val_d = square_leaf ? gf32_square(acc_d) : acc_d;
                out_deriv[lo + k] = gf32_mul_log_with_tables(val_d, s_scale, tbl);
                out_cross[lo + k] = gf32_mul_log_with_tables(acc_c, s_scale, tbl);
            } else {
                for (uint32_t j = 0u; j + 1u < d; ++j) {
                    const uint32_t mjk = mat[static_cast<size_t>(j) * d + k];
                    const uint32_t wd = work_d[j];
                    if (mjk != 0u && wd != 0u) {
                        acc_d ^= gf32_mul_log_with_tables(mjk, wd, tbl);
                    }
                }
                const uint32_t val_d = square_leaf ? gf32_square(acc_d) : acc_d;
                out_deriv[lo + k] = gf32_mul_log_with_tables(val_d, s_scale, tbl);
            }
        }
        return true;
    }

    if (lc >= st.num_nodes || rc >= st.num_nodes || rc == SubproductTree<uint32_t>::kNoChild ||
        lc == rc || !tree.node_fft_size || !tree.freq_left_offset || !tree.freq_right_offset ||
        !tree.freq_pool) {
        return false;
    }
    const uint32_t mid = st.node_end[lc];
    if (st.node_begin[lc] != lo || st.node_begin[rc] != mid || st.node_end[rc] != hi ||
        !(lo < mid && mid < hi) || mid != lo + (d >> 1u)) {
        return false;
    }
    const uint32_t S = tree.node_fft_size[u];
    if (S < 2u || S > FieldTraits<uint32_t>::kMaxFftSize || S != next_pow2(d) || work_cap < S) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);

    if (work_mode == EvalWorkMode::ReversedSos) {
        if (d < S) {
            std::memset(work_d + d, 0, static_cast<size_t>(S - d) * sizeof(uint32_t));
            if (work_c != nullptr) {
                std::memset(work_c + d, 0, static_cast<size_t>(S - d) * sizeof(uint32_t));
            }
        }
        scalar_sos_xor_t(work_d, log_s);
        scalar_reverse_t(work_d, S);
        lch_fft_scalar_gf32_impl(work_d, S, 0u, false);
        if (work_c != nullptr) {
            scalar_sos_xor_t(work_c, log_s);
            scalar_reverse_t(work_c, S);
            lch_fft_scalar_gf32_impl(work_c, S, 0u, false);
        }
    } else if (work_mode == EvalWorkMode::UnreversedDomain) {
        lch_fft_scalar_gf32_impl(work_d, S, 0u, false);
        if (work_c != nullptr) {
            lch_fft_scalar_gf32_impl(work_c, S, 0u, false);
        }
    }

    R4SupernodeInfo<uint32_t> r4{};
    const SparseNodeMode mode = inspect_sparse_internal_node(tree, u, lo, mid, hi, lc, rc, S, r4);
    if (mode == SparseNodeMode::Invalid) {
        return false;
    }

    if (mode == SparseNodeMode::Radix4) {
        const uint32_t Q = S >> 2u;
        Workspace::Scope r4_scope(ws);
        uint32_t* child_d = ws.alloc<uint32_t>(Q);
        uint32_t* child_c = (work_c != nullptr) ? ws.alloc<uint32_t>(Q) : nullptr;
        if (!child_d || (work_c != nullptr && !child_c)) {
            return false;
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            {
                Workspace::Scope q_scope(ws);
                uint32_t* tmp_q = ws.alloc<uint32_t>(Q);
                if (!tmp_q) {
                    return false;
                }
                r4_adjoint_quarter_fold_gf32(work_d, r4.b_freq[i], Q, child_d, tmp_q, kt);
                if (work_c != nullptr) {
                    r4_adjoint_quarter_fold_gf32(work_c, r4.b_freq[i], Q, child_c, tmp_q, kt);
                }
            }
            const uint32_t gc = r4.c[i];
            const uint32_t d_i = r4.deg[i];
            const uint32_t keep_i = next_pow2(d_i);
            const bool gc_internal =
                (d_i > 1u) && (st.left_child[gc] != SubproductTree<uint32_t>::kNoChild) &&
                (keep_i > 0u) && (keep_i <= Q);
            uint32_t* sub_d = child_d;
            uint32_t* sub_c = child_c;
            uint32_t sub_cap = Q;
            EvalWorkMode sub_mode = EvalWorkMode::ReversedSos;
            if (gc_internal) {
                sub_d = child_d + (Q - keep_i);
                if (sub_c != nullptr) {
                    sub_c = child_c + (Q - keep_i);
                }
                sub_cap = keep_i;
                sub_mode = EvalWorkMode::UnreversedDomain;
            } else {
                scalar_reverse_and_sos_keep_t(child_d, Q, keep_i);
                if (sub_c != nullptr) {
                    scalar_reverse_and_sos_keep_t(child_c, Q, keep_i);
                }
            }
            if (!sparse_adjoint_dual_eval_rec_gf32(gc, sub_d, sub_c, sub_cap, sub_mode, root_q,
                                                   sq_sigma, tree, out_deriv, out_cross, ws, kt,
                                                   tbl, square_leaf, s_lut)) {
                return false;
            }
        }
        return true;
    }

    // Binary internal node reusing cached fl / fr (zero child FFT recomputation!).
    const uint32_t* fl = tree.checked_freq(tree.freq_left_offset[u], S);
    const uint32_t* fr = tree.checked_freq(tree.freq_right_offset[u], S);
    if (!fl || !fr) {
        return false;
    }
    Workspace::Scope bin_scope(ws);
    uint32_t* buf_r_d = ws.alloc<uint32_t>(S);
    uint32_t* buf_r_c = (work_c != nullptr) ? ws.alloc<uint32_t>(S) : nullptr;
    if (!buf_r_d || (work_c != nullptr && !buf_r_c)) {
        return false;
    }

    kt.mul_vec_gf32(buf_r_d, fl, work_d, S);
    kt.mul_vec_gf32(work_d, fr, work_d, S);
    lch_ifft_scalar_gf32_impl(work_d, S, 0u);
    lch_ifft_scalar_gf32_impl(buf_r_d, S, 0u);
    if (work_c != nullptr) {
        kt.mul_vec_gf32(buf_r_c, fl, work_c, S);
        kt.mul_vec_gf32(work_c, fr, work_c, S);
        lch_ifft_scalar_gf32_impl(work_c, S, 0u);
        lch_ifft_scalar_gf32_impl(buf_r_c, S, 0u);
    }

    const uint32_t d_l = mid - lo;
    const uint32_t d_r = hi - mid;
    const uint32_t keep_l = next_pow2(d_l);
    const uint32_t keep_r = next_pow2(d_r);
    const bool lc_internal = (d_l > 1u) && (st.left_child[lc] != SubproductTree<uint32_t>::kNoChild) &&
                             (keep_l > 0u) && (keep_l <= S);
    const bool rc_internal = (d_r > 1u) && (st.left_child[rc] != SubproductTree<uint32_t>::kNoChild) &&
                             (keep_r > 0u) && (keep_r <= S);

    uint32_t* work_l_d = work_d;
    uint32_t* work_l_c = work_c;
    uint32_t cap_l = S;
    EvalWorkMode mode_l = EvalWorkMode::ReversedSos;
    if (lc_internal) {
        work_l_d = work_d + (S - keep_l);
        if (work_l_c != nullptr) {
            work_l_c = work_c + (S - keep_l);
        }
        cap_l = keep_l;
        mode_l = EvalWorkMode::UnreversedDomain;
    } else {
        scalar_reverse_and_sos_keep_t(work_d, S, keep_l);
        if (work_l_c != nullptr) {
            scalar_reverse_and_sos_keep_t(work_c, S, keep_l);
        }
    }

    uint32_t* work_r_d = buf_r_d;
    uint32_t* work_r_c = buf_r_c;
    uint32_t cap_r = S;
    EvalWorkMode mode_r = EvalWorkMode::ReversedSos;
    if (rc_internal) {
        work_r_d = buf_r_d + (S - keep_r);
        if (work_r_c != nullptr) {
            work_r_c = buf_r_c + (S - keep_r);
        }
        cap_r = keep_r;
        mode_r = EvalWorkMode::UnreversedDomain;
    } else {
        scalar_reverse_and_sos_keep_t(buf_r_d, S, keep_r);
        if (work_r_c != nullptr) {
            scalar_reverse_and_sos_keep_t(buf_r_c, S, keep_r);
        }
    }

    return sparse_adjoint_dual_eval_rec_gf32(lc, work_l_d, work_l_c, cap_l, mode_l, root_q,
                                             sq_sigma, tree, out_deriv, out_cross, ws, kt, tbl,
                                             square_leaf, s_lut) &&
           sparse_adjoint_dual_eval_rec_gf32(rc, work_r_d, work_r_c, cap_r, mode_r, root_q,
                                             sq_sigma, tree, out_deriv, out_cross, ws, kt, tbl,
                                             square_leaf, s_lut);
}

// Const-safe P0-1 Bostan-LS fallback for `eval_deriv_and_cross_with_sparse_tree_gf32`:
// handles both coset-exhaustion (e.g. K=2048 1024-coset witness) and tight-scratch retry,
// lazily reconstructing absorbed R4 child polynomials without mutating `tree`.
bool eval_deriv_and_cross_bostan_fallback_gf32(const SparsePayloadTree<uint32_t>& tree,
                                               const uint32_t* other_poly,
                                               size_t other_len,
                                               uint32_t* out_deriv,
                                               uint32_t* out_cross,
                                               Workspace& ws) noexcept {
    const auto& st = tree.scalar_tree;
    const uint32_t n = st.num_roots;
    const uint32_t* root_p = st.root_poly();
    if (root_p[n] != 1u) {
        return false;
    }
    // 1. Evaluate A'(r_i)
    {
        Workspace::Scope d_scope(ws);
        uint32_t* dpoly = ws.alloc<uint32_t>(static_cast<size_t>(n) + 1u);
        if (!dpoly) {
            return false;
        }
        std::memcpy(dpoly, root_p, (static_cast<size_t>(n) + 1u) * sizeof(uint32_t));
        deriv_novel_scalar_gf32(dpoly, static_cast<size_t>(n) + 1u);
        size_t dlen = n;
        while (dlen > 0u && dpoly[dlen - 1u] == 0u) {
            --dlen;
        }
        if (dlen == 0u) {
            std::memset(out_deriv, 0, static_cast<size_t>(n) * sizeof(uint32_t));
        } else if (dlen <= 16u) {
            for (uint32_t i = 0u; i < n; ++i) {
                out_deriv[i] = eval_novel_single_t(dpoly, dlen, st.roots[i]);
            }
        } else {
            if (!eval_multipoint_with_tree_bostan_t(
                    dpoly, dlen, st, out_deriv, ws, FieldTraits<uint32_t>::kMaxFftSize, &tree)) {
                return false;
            }
        }
    }
    // 2. Evaluate other_poly(r_i)
    {
        Workspace::Scope c_scope(ws);
        size_t eff_len = other_len;
        while (eff_len > 0u && other_poly[eff_len - 1u] == 0u) {
            --eff_len;
        }
        if (eff_len == 0u) {
            std::memset(out_cross, 0, static_cast<size_t>(n) * sizeof(uint32_t));
        } else if (eff_len <= 16u) {
            for (uint32_t i = 0u; i < n; ++i) {
                out_cross[i] = eval_novel_single_t(other_poly, eff_len, st.roots[i]);
            }
        } else {
            if (!eval_multipoint_with_tree_bostan_t(
                    other_poly, eff_len, st, out_cross, ws, FieldTraits<uint32_t>::kMaxFftSize,
                    &tree)) {
                return false;
            }
        }
    }
    return true;
}

bool eval_deriv_and_cross_with_sparse_tree_gf32_impl(const SparsePayloadTree<uint32_t>& tree,
                                                     const uint32_t* other_poly,
                                                     size_t other_len,
                                                     uint32_t* out_deriv,
                                                     uint32_t* out_cross,
                                                     Workspace& ws) noexcept {
    if (!tree.valid()) {
        return false;
    }
    const auto& st = tree.scalar_tree;
    const uint32_t n = st.num_roots;
    if (n == 0u) {
        return true;
    }
    if (!out_deriv || !out_cross || (other_len > 0u && !other_poly)) {
        return false;
    }
    constexpr uint64_t kFieldCard32 = uint64_t{1u} << 32u;
    const size_t eff_other_len = (static_cast<uint64_t>(other_len) > kFieldCard32)
                                     ? static_cast<size_t>(kFieldCard32)
                                     : other_len;
    const size_t out_bytes = static_cast<size_t>(n) * sizeof(uint32_t);
    const size_t root_poly_bytes = (static_cast<size_t>(n) + 1u) * sizeof(uint32_t);
    if (ranges_overlap(out_deriv, out_bytes, out_cross, out_bytes) ||
        ranges_overlap(out_deriv, out_bytes, st.roots, out_bytes) ||
        ranges_overlap(out_cross, out_bytes, st.roots, out_bytes) ||
        ranges_overlap(out_deriv, out_bytes, st.root_poly(), root_poly_bytes) ||
        ranges_overlap(out_cross, out_bytes, st.root_poly(), root_poly_bytes)) {
        return false;
    }
    if (eff_other_len > 0u) {
        const size_t other_bytes =
            (eff_other_len > std::numeric_limits<size_t>::max() / sizeof(uint32_t))
                ? std::numeric_limits<size_t>::max()
                : (eff_other_len * sizeof(uint32_t));
        if (ranges_overlap(other_poly, other_bytes, out_deriv, out_bytes) ||
            ranges_overlap(other_poly, other_bytes, out_cross, out_bytes)) {
            return false;
        }
    }
    other_len = eff_other_len;
    const uint32_t* root_p = st.root_poly();
    if (root_p[n] != 1u) {
        return false;
    }
    if (n <= 16u) {
        uint32_t dpoly[17]{};
        std::memcpy(dpoly, root_p, (static_cast<size_t>(n) + 1u) * sizeof(uint32_t));
        deriv_novel_scalar_gf32(dpoly, static_cast<size_t>(n) + 1u);
        uint32_t d_tmp[16]{};
        uint32_t c_tmp[16]{};
        for (uint32_t i = 0u; i < n; ++i) {
            d_tmp[i] = eval_novel_single_t(dpoly, static_cast<size_t>(n), st.roots[i]);
            c_tmp[i] = (other_len > 0u)
                           ? eval_novel_single_t(other_poly, other_len, st.roots[i])
                           : 0u;
        }
        std::memcpy(out_deriv, d_tmp, static_cast<size_t>(n) * sizeof(uint32_t));
        std::memcpy(out_cross, c_tmp, static_cast<size_t>(n) * sizeof(uint32_t));
        return true;
    }

    const size_t pn = next_pow2_size(static_cast<size_t>(n));
    if (pn < 2u || pn > FieldTraits<uint32_t>::kMaxFftSize) {
        return eval_deriv_and_cross_bostan_fallback_gf32(
            tree, other_poly, other_len, out_deriv, out_cross, ws);
    }
    const uint32_t S0 = static_cast<uint32_t>(pn);
    const uint32_t root_q = floor_log2(S0);
    const uint32_t empty_c = find_empty_coset_gf32(st.roots, n, root_q);
    if (empty_c == 0xFFFFFFFFu) {
        return eval_deriv_and_cross_bostan_fallback_gf32(
            tree, other_poly, other_len, out_deriv, out_cross, ws);
    }

    const KernelTable& kt = get_kernels();
    const auto& tbl = gf16_log_exp_tables();
    const uint32_t sigma = omega32(empty_c << root_q);
    const uint32_t sq_sigma = eval_s_gf32(root_q, sigma);

    bool fast_ok = false;
    {
        Workspace::Scope fast_scope(ws);
        uint32_t* work_d = ws.alloc<uint32_t>(S0);
        uint32_t* work_c = ws.alloc<uint32_t>(S0);
        if (work_d && work_c) {
            prepare_root_deriv_gf32(root_p, n, S0, work_d);
            bool cross_zero = false;
            bool prep_ok = prepare_root_cross_rem_gf32(
                other_poly, other_len, root_p, n, S0, work_c, cross_zero, ws, tbl);
            if (prep_ok && cross_zero) {
                std::memset(out_cross, 0, static_cast<size_t>(n) * sizeof(uint32_t));
            }
            if (prep_ok) {
                bool inv_ok = false;
                {
                    Workspace::Scope inv_scope(ws);
                    uint32_t* a_eval = ws.alloc<uint32_t>(S0);
                    uint32_t* inv_a = ws.alloc<uint32_t>(S0);
                    if (a_eval && inv_a) {
                        fold_poly_to_coset_t(root_p, static_cast<size_t>(n) + 1u, root_q, sigma,
                                             a_eval);
                        lch_fft_scalar_gf32_impl(a_eval, S0, sigma, false);
                        inv_ok = true;
                        for (uint32_t z = 0u; z < S0; ++z) {
                            if (a_eval[z] == 0u) {
                                inv_ok = false;
                                break;
                            }
                        }
                        if (inv_ok) {
                            kt.batch_inv_gf32(a_eval, inv_a, S0);
                            lch_fft_scalar_gf32_impl(work_d, S0, sigma, false);
                            kt.mul_vec_gf32(work_d, work_d, inv_a, S0);
                            if (!cross_zero) {
                                lch_fft_scalar_gf32_impl(work_c, S0, sigma, false);
                                kt.mul_vec_gf32(work_c, work_c, inv_a, S0);
                            }
                        }
                    }
                }
                if (inv_ok) {
                    const bool root_internal = (st.left_child[0] != SubproductTree<uint32_t>::kNoChild);
                    const bool elide_root = (sigma == 0u) && root_internal;
                    EvalWorkMode root_mode = EvalWorkMode::Freq;
                    if (!elide_root) {
                        lch_ifft_scalar_gf32_impl(work_d, S0, sigma);
                        if (!cross_zero) {
                            lch_ifft_scalar_gf32_impl(work_c, S0, sigma);
                        }
                        if (root_internal) {
                            root_mode = EvalWorkMode::UnreversedDomain;
                        } else {
                            scalar_reverse_t(work_d, S0);
                            scalar_sos_xor_t(work_d, root_q);
                            if (!cross_zero) {
                                scalar_reverse_t(work_c, S0);
                                scalar_sos_xor_t(work_c, root_q);
                            }
                            root_mode = EvalWorkMode::ReversedSos;
                        }
                    }
                    Gf32SValLut s_lut{};
                    const Gf32SValLut* s_lut_ptr = nullptr;
                    if (root_q >= 4u) {
                        s_lut.init(root_q, sq_sigma);
                        s_lut_ptr = &s_lut;
                    }
                    fast_ok = sparse_adjoint_dual_eval_rec_gf32(
                        0u, work_d, cross_zero ? nullptr : work_c, S0, root_mode, root_q, sq_sigma,
                        tree, out_deriv, out_cross, ws, kt, tbl, false, s_lut_ptr);
                }
            }
        }
    }
    if (fast_ok) {
        return true;
    }
    // Tight-scratch retry: rewind fast_scope and execute const-safe P0-1 Bostan fallback.
    return eval_deriv_and_cross_bostan_fallback_gf32(
        tree, other_poly, other_len, out_deriv, out_cross, ws);
}

bool eval_deriv_and_cross_two_trees_gf32_par_impl(const SparsePayloadTree<uint32_t>& left_tree,
                                                  const SparsePayloadTree<uint32_t>& right_tree,
                                                  uint32_t* out_deriv_l,
                                                  uint32_t* out_cross_l,
                                                  uint32_t* out_deriv_r,
                                                  uint32_t* out_cross_r,
                                                  uint32_t T_domain,
                                                  uint32_t* out_fft_l,
                                                  uint32_t* out_fft_r,
                                                  Workspace& ws_left,
                                                  Workspace& ws_right,
                                                  ParallelForFn parallel_for,
                                                  uint32_t eff_threads) noexcept {
    if (workspaces_overlap(ws_left, ws_right)) {
        return false;
    }
    Workspace::Scope scope_l(ws_left);
    Workspace::Scope scope_r(ws_right);

    if (!left_tree.valid() || !right_tree.valid()) {
        return false;
    }
    const uint32_t deg_l = left_tree.scalar_tree.num_roots;
    const uint32_t deg_r = right_tree.scalar_tree.num_roots;
    if ((deg_l > 0u && (!out_deriv_l || !out_cross_l)) ||
        (deg_r > 0u && (!out_deriv_r || !out_cross_r))) {
        return false;
    }
    // P1-4: Validate T_domain fits both root polynomials BEFORE any memcpy!
    const bool want_fft = (T_domain != 0u);
    if (want_fft) {
        if (!out_fft_l || !out_fft_r ||
            !is_pow2(T_domain) || T_domain > FieldTraits<uint32_t>::kMaxFftSize ||
            left_tree.A_sp_len() > static_cast<size_t>(T_domain) ||
            right_tree.A_sp_len() > static_cast<size_t>(T_domain)) {
            return false;
        }
    }
    // P1-5: Pairwise byte-range overlap check across all active output buffers & input tree buffers.
    {
        struct ByteRange {
            const void* ptr = nullptr;
            size_t bytes = 0u;
        };
        ByteRange outs[6]{};
        uint32_t num_outs = 0u;
        if (deg_l > 0u) {
            outs[num_outs++] = {out_deriv_l, static_cast<size_t>(deg_l) * sizeof(uint32_t)};
            outs[num_outs++] = {out_cross_l, static_cast<size_t>(deg_l) * sizeof(uint32_t)};
        }
        if (deg_r > 0u) {
            outs[num_outs++] = {out_deriv_r, static_cast<size_t>(deg_r) * sizeof(uint32_t)};
            outs[num_outs++] = {out_cross_r, static_cast<size_t>(deg_r) * sizeof(uint32_t)};
        }
        if (want_fft) {
            outs[num_outs++] = {out_fft_l, static_cast<size_t>(T_domain) * sizeof(uint32_t)};
            outs[num_outs++] = {out_fft_r, static_cast<size_t>(T_domain) * sizeof(uint32_t)};
        }
        for (uint32_t i = 0u; i < num_outs; ++i) {
            for (uint32_t j = i + 1u; j < num_outs; ++j) {
                if (ranges_overlap(outs[i].ptr, outs[i].bytes, outs[j].ptr, outs[j].bytes)) {
                    return false;
                }
            }
            if (ranges_overlap(outs[i].ptr, outs[i].bytes,
                               left_tree.A_sp_poly(), left_tree.A_sp_len() * sizeof(uint32_t)) ||
                ranges_overlap(outs[i].ptr, outs[i].bytes,
                               right_tree.A_sp_poly(), right_tree.A_sp_len() * sizeof(uint32_t)) ||
                (deg_l > 0u && ranges_overlap(outs[i].ptr, outs[i].bytes,
                                              left_tree.scalar_tree.roots,
                                              static_cast<size_t>(deg_l) * sizeof(uint32_t))) ||
                (deg_r > 0u && ranges_overlap(outs[i].ptr, outs[i].bytes,
                                              right_tree.scalar_tree.roots,
                                              static_cast<size_t>(deg_r) * sizeof(uint32_t)))) {
                return false;
            }
        }
    }

    auto compute_root_fft_into = [&](const SparsePayloadTree<uint32_t>& t, uint32_t* dst) noexcept {
        const size_t len = t.A_sp_len();
        std::memcpy(dst, t.A_sp_poly(), len * sizeof(uint32_t));
        if (len < static_cast<size_t>(T_domain)) {
            std::memset(dst + len, 0, (static_cast<size_t>(T_domain) - len) * sizeof(uint32_t));
        }
        lch_fft_scalar_gf32_impl(dst, T_domain, 0u, false);
    };

    const uint32_t eff = (eff_threads <= 1u || !parallel_for.enabled())
                             ? 1u
                             : std::min<uint32_t>(eff_threads, parallel_for.num_threads);

    // P1-4: Strictly inline when eff_threads <= 1 or parallel_for disabled.
    if (eff <= 1u) {
        if (!eval_deriv_and_cross_with_sparse_tree_gf32_impl(
                left_tree, right_tree.A_sp_poly(), right_tree.A_sp_len(),
                out_deriv_l, out_cross_l, ws_left) ||
            !eval_deriv_and_cross_with_sparse_tree_gf32_impl(
                right_tree, left_tree.A_sp_poly(), left_tree.A_sp_len(),
                out_deriv_r, out_cross_r, ws_right)) {
            return false;
        }
        if (want_fft) {
            compute_root_fft_into(left_tree, out_fft_l);
            compute_root_fft_into(right_tree, out_fft_r);
        }
        return true;
    }

    // Warm singletons once before spawning parallel tasks.
    const KernelTable& kt = get_kernels();
    const auto& tbl = gf16_log_exp_tables();

    // 8-way parallel fastpath when eff >= 4 and both roots are valid R4 supernodes
    // with free shifted cosets and sufficient per-grandchild scratch.
    if (eff >= 4u && deg_l > 16u && deg_r > 16u) {
        const SparsePayloadTree<uint32_t>* trees[2] = {&left_tree, &right_tree};
        const SparsePayloadTree<uint32_t>* others[2] = {&right_tree, &left_tree};
        uint32_t* out_d[2] = {out_deriv_l, out_deriv_r};
        uint32_t* out_c[2] = {out_cross_l, out_cross_r};
        uint32_t* out_f[2] = {out_fft_l, out_fft_r};
        Workspace* wss[2] = {&ws_left, &ws_right};
        const uint32_t degs[2] = {deg_l, deg_r};

        bool can_8way = true;
        uint32_t S0[2]{};
        uint32_t root_q[2]{};
        uint32_t empty_c[2]{};
        R4SupernodeInfo<uint32_t> r4[2]{};
        for (uint32_t h = 0u; h < 2u; ++h) {
            const auto& st = trees[h]->scalar_tree;
            const size_t pn = next_pow2_size(static_cast<size_t>(degs[h]));
            if (pn < kSparseMinR4Size || pn > FieldTraits<uint32_t>::kMaxFftSize ||
                st.root_poly()[degs[h]] != 1u ||
                !trees[h]->node_fft_size || !trees[h]->freq_left_offset ||
                !trees[h]->freq_right_offset || !trees[h]->freq_pool) {
                can_8way = false;
                break;
            }
            S0[h] = static_cast<uint32_t>(pn);
            root_q[h] = floor_log2(S0[h]);
            const uint32_t lc = st.left_child[0];
            const uint32_t rc = st.right_child[0];
            if (lc == SubproductTree<uint32_t>::kNoChild ||
                rc == SubproductTree<uint32_t>::kNoChild ||
                lc >= st.num_nodes || rc >= st.num_nodes || lc == rc) {
                can_8way = false;
                break;
            }
            const uint32_t mid = st.node_end[lc];
            if (st.node_begin[lc] != 0u || st.node_begin[rc] != mid ||
                st.node_end[rc] != degs[h] || mid != (degs[h] >> 1u) ||
                trees[h]->node_fft_size[0] != S0[h] ||
                inspect_sparse_internal_node(*trees[h], 0u, 0u, mid, degs[h], lc, rc, S0[h],
                                             r4[h]) != SparseNodeMode::Radix4) {
                can_8way = false;
                break;
            }
            empty_c[h] = find_empty_coset_gf32(st.roots, degs[h], root_q[h]);
            if (empty_c[h] == 0xFFFFFFFFu) {
                can_8way = false;
                break;
            }
        }

        if (can_8way) {
            bool ok_8way = false;
            {
                Workspace::Scope s8_l(ws_left);
                Workspace::Scope s8_r(ws_right);
                uint32_t* work_d[2]{};
                uint32_t* work_c[2]{};
                uint32_t* a_eval[2]{};
                uint32_t* inv_a[2]{};
                uint32_t sigma[2]{};
                uint32_t sq_sigma[2]{};
                for (uint32_t h = 0u; h < 2u; ++h) {
                    sigma[h] = omega32(empty_c[h] << root_q[h]);
                    sq_sigma[h] = eval_s_gf32(root_q[h], sigma[h]);
                    work_d[h] = wss[h]->alloc<uint32_t>(S0[h]);
                    work_c[h] = wss[h]->alloc<uint32_t>(S0[h]);
                }
                const Workspace::Mark after_work_mark[2] = {ws_left.mark(), ws_right.mark()};
                for (uint32_t h = 0u; h < 2u; ++h) {
                    a_eval[h] = wss[h]->alloc<uint32_t>(S0[h]);
                    inv_a[h] = wss[h]->alloc<uint32_t>(S0[h]);
                }
                if (work_d[0] && work_c[0] && a_eval[0] && inv_a[0] &&
                    work_d[1] && work_c[1] && a_eval[1] && inv_a[1]) {
                    // Step 1 (2-way): prep work_d, work_c, a_eval, and copy root poly for out_fft.
                    uint8_t prep_ok[2] = {0u, 0u};
                    uint8_t cross_zero[2] = {0u, 0u};
                    parallel_for.run(size_t{2u}, [&](size_t b, size_t e) noexcept {
                        for (size_t h = b; h < e; ++h) {
                            const uint32_t* rp = trees[h]->A_sp_poly();
                            prepare_root_deriv_gf32(rp, degs[h], S0[h], work_d[h]);
                            bool cz = false;
                            if (!prepare_root_cross_rem_gf32(
                                    others[h]->A_sp_poly(), others[h]->A_sp_len(),
                                    rp, degs[h], S0[h], work_c[h], cz, *wss[h], tbl)) {
                                prep_ok[h] = 0u;
                                continue;
                            }
                            cross_zero[h] = cz ? uint8_t{1u} : uint8_t{0u};
                            if (cz) {
                                std::memset(out_c[h], 0,
                                            static_cast<size_t>(degs[h]) * sizeof(uint32_t));
                            }
                            fold_poly_to_coset_t(rp, static_cast<size_t>(degs[h]) + 1u,
                                                 root_q[h], sigma[h], a_eval[h]);
                            if (want_fft) {
                                const size_t len = trees[h]->A_sp_len();
                                std::memcpy(out_f[h], rp, len * sizeof(uint32_t));
                                if (len < static_cast<size_t>(T_domain)) {
                                    std::memset(out_f[h] + len, 0,
                                                (static_cast<size_t>(T_domain) - len) * sizeof(uint32_t));
                                }
                            }
                            prep_ok[h] = 1u;
                        }
                    });

                    if (prep_ok[0] != 0u && prep_ok[1] != 0u) {
                        // Step 2 (up to 8 parallel FFT tasks): a_eval, work_d, work_c, out_fft!
                        struct FftJob {
                            uint32_t* buf;
                            uint32_t sz;
                            uint32_t sh;
                        };
                        FftJob fft_jobs[8]{};
                        size_t num_ffts = 0u;
                        for (uint32_t h = 0u; h < 2u; ++h) {
                            fft_jobs[num_ffts++] = {a_eval[h], S0[h], sigma[h]};
                            fft_jobs[num_ffts++] = {work_d[h], S0[h], sigma[h]};
                            if (cross_zero[h] == 0u) {
                                fft_jobs[num_ffts++] = {work_c[h], S0[h], sigma[h]};
                            }
                            if (want_fft) {
                                fft_jobs[num_ffts++] = {out_f[h], T_domain, 0u};
                            }
                        }
                        parallel_for.run(num_ffts, [&](size_t b, size_t e) noexcept {
                            for (size_t j = b; j < e; ++j) {
                                lch_fft_scalar_gf32_impl(fft_jobs[j].buf, fft_jobs[j].sz,
                                                         fft_jobs[j].sh, false);
                            }
                        });

                        // Step 3 (2-way): verify nonzero a_eval, batch_inv, and multiply.
                        uint8_t inv_ok[2] = {1u, 1u};
                        parallel_for.run(size_t{2u}, [&](size_t b, size_t e) noexcept {
                            for (size_t h = b; h < e; ++h) {
                                for (uint32_t z = 0u; z < S0[h]; ++z) {
                                    if (a_eval[h][z] == 0u) {
                                        inv_ok[h] = 0u;
                                        return;
                                    }
                                }
                                kt.batch_inv_gf32(a_eval[h], inv_a[h], S0[h]);
                                kt.mul_vec_gf32(work_d[h], work_d[h], inv_a[h], S0[h]);
                                if (cross_zero[h] == 0u) {
                                    kt.mul_vec_gf32(work_c[h], work_c[h], inv_a[h], S0[h]);
                                }
                            }
                        });

                        // Reclaim a_eval & inv_a before partitioning per-grandchild sub-workspaces.
                        ws_left.rewind(after_work_mark[0]);
                        ws_right.rewind(after_work_mark[1]);

                        if (inv_ok[0] != 0u && inv_ok[1] != 0u) {
                            // Step 3b (up to 4 parallel tasks): re-basis sigma != 0 to shift-0 Freq.
                            FftJob rebasis_jobs[4]{};
                            size_t num_rebasis = 0u;
                            for (uint32_t h = 0u; h < 2u; ++h) {
                                if (sigma[h] != 0u) {
                                    rebasis_jobs[num_rebasis++] = {work_d[h], S0[h], sigma[h]};
                                    if (cross_zero[h] == 0u) {
                                        rebasis_jobs[num_rebasis++] = {work_c[h], S0[h], sigma[h]};
                                    }
                                }
                            }
                            if (num_rebasis > 0u) {
                                parallel_for.run(num_rebasis, [&](size_t b, size_t e) noexcept {
                                    for (size_t j = b; j < e; ++j) {
                                        lch_ifft_scalar_gf32_impl(rebasis_jobs[j].buf,
                                                                  rebasis_jobs[j].sz,
                                                                  rebasis_jobs[j].sh);
                                        lch_fft_scalar_gf32_impl(rebasis_jobs[j].buf,
                                                                 rebasis_jobs[j].sz, 0u, false);
                                    }
                                });
                            }

                            // Step 4 (8 parallel grandchild subtrees): carve 4 equal aligned
                            // sub-workspaces from each of ws_left and ws_right.
                            uint8_t* sub_buf[8]{};
                            size_t sub_cap_bytes[8]{};
                            bool sub_ws_ok = true;
                            for (uint32_t h = 0u; h < 2u; ++h) {
                                const uint32_t Q = S0[h] >> 2u;
                                const size_t min_per_gc =
                                    align_up(static_cast<size_t>(Q) * 5u * sizeof(uint32_t) + 1024u,
                                             kWorkspaceAlignment);
                                const size_t avail = wss[h]->remaining();
                                const size_t per_gc = (avail / 4u) & ~(kWorkspaceAlignment - 1u);
                                if (per_gc < min_per_gc) {
                                    sub_ws_ok = false;
                                    break;
                                }
                                for (uint32_t i = 0u; i < 4u; ++i) {
                                    sub_buf[h * 4u + i] = static_cast<uint8_t*>(
                                        wss[h]->alloc_bytes(per_gc, kWorkspaceAlignment));
                                    sub_cap_bytes[h * 4u + i] = per_gc;
                                    if (!sub_buf[h * 4u + i]) {
                                        sub_ws_ok = false;
                                        break;
                                    }
                                }
                                if (!sub_ws_ok) {
                                    break;
                                }
                            }

                            if (sub_ws_ok) {
                                Gf32SValLut s_lut_h[2]{};
                                const Gf32SValLut* s_lut_ptr[2]{};
                                for (uint32_t h = 0u; h < 2u; ++h) {
                                    if (root_q[h] >= 4u) {
                                        s_lut_h[h].init(root_q[h], sq_sigma[h]);
                                        s_lut_ptr[h] = &s_lut_h[h];
                                    }
                                }
                                uint8_t gc_ok[8]{};
                                parallel_for.run(size_t{8u}, [&](size_t b, size_t e) noexcept {
                                    for (size_t t = b; t < e; ++t) {
                                        const uint32_t h = static_cast<uint32_t>(t >> 2u);
                                        const uint32_t i = static_cast<uint32_t>(t & 3u);
                                        const uint32_t Q = S0[h] >> 2u;
                                        const bool do_c = (cross_zero[h] == 0u);
                                        Workspace sub_ws = Workspace::from_external(
                                            sub_buf[t], sub_cap_bytes[t]);
                                        uint32_t* child_d = sub_ws.alloc<uint32_t>(Q);
                                        uint32_t* child_c = do_c ? sub_ws.alloc<uint32_t>(Q) : nullptr;
                                        if (!child_d || (do_c && !child_c)) {
                                            gc_ok[t] = 0u;
                                            continue;
                                        }
                                        {
                                            Workspace::Scope q_sc(sub_ws);
                                            uint32_t* tmp_q = sub_ws.alloc<uint32_t>(Q);
                                            if (!tmp_q) {
                                                gc_ok[t] = 0u;
                                                continue;
                                            }
                                            r4_adjoint_quarter_fold_gf32(
                                                work_d[h], r4[h].b_freq[i], Q, child_d, tmp_q, kt);
                                            if (do_c) {
                                                r4_adjoint_quarter_fold_gf32(
                                                    work_c[h], r4[h].b_freq[i], Q, child_c, tmp_q,
                                                    kt);
                                            }
                                        }
                                        const uint32_t gc = r4[h].c[i];
                                        const uint32_t d_i = r4[h].deg[i];
                                        const uint32_t keep_i = next_pow2(d_i);
                                        const bool gc_internal =
                                            (d_i > 1u) &&
                                            (trees[h]->scalar_tree.left_child[gc] !=
                                             SubproductTree<uint32_t>::kNoChild) &&
                                            (keep_i > 0u) && (keep_i <= Q);
                                        uint32_t* sub_d = child_d;
                                        uint32_t* sub_c = child_c;
                                        uint32_t sub_cap = Q;
                                        EvalWorkMode sub_mode = EvalWorkMode::ReversedSos;
                                        if (gc_internal) {
                                            sub_d = child_d + (Q - keep_i);
                                            if (sub_c != nullptr) {
                                                sub_c = child_c + (Q - keep_i);
                                            }
                                            sub_cap = keep_i;
                                            sub_mode = EvalWorkMode::UnreversedDomain;
                                        } else {
                                            scalar_reverse_and_sos_keep_t(child_d, Q, keep_i);
                                            if (sub_c != nullptr) {
                                                scalar_reverse_and_sos_keep_t(child_c, Q, keep_i);
                                            }
                                        }
                                        gc_ok[t] = sparse_adjoint_dual_eval_rec_gf32(
                                                       gc, sub_d, sub_c, sub_cap, sub_mode,
                                                       root_q[h], sq_sigma[h], *trees[h], out_d[h],
                                                       out_c[h], sub_ws, kt, tbl, false,
                                                       s_lut_ptr[h])
                                                       ? uint8_t{1u}
                                                       : uint8_t{0u};
                                    }
                                });
                                ok_8way = true;
                                for (uint32_t t = 0u; t < 8u; ++t) {
                                    if (gc_ok[t] == 0u) {
                                        ok_8way = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (ok_8way) {
                return true;
            }
        }
    }

    // 2-way parallel fallback (Left || Right; handles small deg, coset-exhaustion Bostan, or tight scratch).
    uint8_t half_ok[2] = {0u, 0u};
    parallel_for.run(size_t{2u}, [&](size_t b, size_t e) noexcept {
        for (size_t h = b; h < e; ++h) {
            if (h == 0u) {
                if (!eval_deriv_and_cross_with_sparse_tree_gf32_impl(
                        left_tree, right_tree.A_sp_poly(), right_tree.A_sp_len(),
                        out_deriv_l, out_cross_l, ws_left)) {
                    half_ok[0] = 0u;
                    continue;
                }
                if (want_fft) {
                    compute_root_fft_into(left_tree, out_fft_l);
                }
                half_ok[0] = 1u;
            } else {
                if (!eval_deriv_and_cross_with_sparse_tree_gf32_impl(
                        right_tree, left_tree.A_sp_poly(), left_tree.A_sp_len(),
                        out_deriv_r, out_cross_r, ws_right)) {
                    half_ok[1] = 0u;
                    continue;
                }
                if (want_fft) {
                    compute_root_fft_into(right_tree, out_fft_r);
                }
                half_ok[1] = 1u;
            }
        }
    });
    return (half_ok[0] != 0u && half_ok[1] != 0u);
}

bool eval_full_product_deriv_multi_tree_gf32_par_impl(
    const SparsePayloadTree<uint32_t>* const* trees,
    uint32_t m,
    uint32_t T_domain,
    const uint32_t* const* fft_A,
    uint32_t* const* out_full_deriv,
    Workspace& ws,
    ParallelForFn parallel_for,
    uint32_t eff_threads) noexcept {
    if (!trees || !fft_A || !out_full_deriv || m < 2u || m > 4u ||
        T_domain < 16u || !is_pow2(T_domain) || T_domain > FieldTraits<uint32_t>::kMaxFftSize) {
        return false;
    }
    const uint32_t log_t = floor_log2(T_domain);
    const uint32_t Q = T_domain >> 2u;
    uint32_t d[4]{};
    uint32_t total_k = 0u;
    for (uint32_t i = 0u; i < m; ++i) {
        if (!trees[i] || !trees[i]->valid() || !fft_A[i] || !out_full_deriv[i]) {
            return false;
        }
        const uint32_t di = trees[i]->scalar_tree.num_roots;
        if (di == 0u || di > Q || total_k > T_domain - 1u - di) {
            return false;
        }
        d[i] = di;
        total_k += di;
    }
    if (total_k == 0u || total_k >= T_domain) {
        return false;
    }

    // P1-1: Pairwise output/input/pointer-table/scratch disjointness check before parallel dispatch.
    {
        const uint8_t* const ws_free = (ws.data() != nullptr) ? (ws.data() + ws.used()) : nullptr;
        const size_t ws_rem = ws.remaining();
        const size_t ptr_tbl_bytes = static_cast<size_t>(m) * sizeof(const void*);
        const size_t fft_bytes = static_cast<size_t>(T_domain) * sizeof(uint32_t);
        if (ranges_overlap(ws_free, ws_rem, &ws, sizeof(Workspace)) ||
            ranges_overlap(ws_free, ws_rem, trees, ptr_tbl_bytes) ||
            ranges_overlap(ws_free, ws_rem, fft_A, ptr_tbl_bytes) ||
            ranges_overlap(ws_free, ws_rem, out_full_deriv, ptr_tbl_bytes)) {
            return false;
        }
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t* const out_i = out_full_deriv[i];
            const size_t out_i_bytes = static_cast<size_t>(d[i]) * sizeof(uint32_t);
            if (ranges_overlap(out_i, out_i_bytes, ws_free, ws_rem) ||
                ranges_overlap(out_i, out_i_bytes, &ws, sizeof(Workspace)) ||
                ranges_overlap(out_i, out_i_bytes, trees, ptr_tbl_bytes) ||
                ranges_overlap(out_i, out_i_bytes, fft_A, ptr_tbl_bytes) ||
                ranges_overlap(out_i, out_i_bytes, out_full_deriv, ptr_tbl_bytes)) {
                return false;
            }
            for (uint32_t j = i + 1u; j < m; ++j) {
                if (ranges_overlap(out_i, out_i_bytes, out_full_deriv[j],
                                   static_cast<size_t>(d[j]) * sizeof(uint32_t))) {
                    return false;
                }
            }
            const size_t a_bytes = trees[i]->A_sp_len() * sizeof(uint32_t);
            const size_t r_bytes = static_cast<size_t>(d[i]) * sizeof(uint32_t);
            if (ranges_overlap(ws_free, ws_rem, trees[i], sizeof(SparsePayloadTree<uint32_t>)) ||
                ranges_overlap(ws_free, ws_rem, trees[i]->A_sp_poly(), a_bytes) ||
                ranges_overlap(ws_free, ws_rem, trees[i]->scalar_tree.roots, r_bytes) ||
                ranges_overlap(ws_free, ws_rem, fft_A[i], fft_bytes)) {
                return false;
            }
            for (uint32_t j = 0u; j < m; ++j) {
                if (ranges_overlap(out_i, out_i_bytes, trees[j],
                                   sizeof(SparsePayloadTree<uint32_t>)) ||
                    ranges_overlap(out_i, out_i_bytes, trees[j]->A_sp_poly(),
                                   trees[j]->A_sp_len() * sizeof(uint32_t)) ||
                    ranges_overlap(out_i, out_i_bytes, trees[j]->scalar_tree.roots,
                                   static_cast<size_t>(d[j]) * sizeof(uint32_t)) ||
                    ranges_overlap(out_i, out_i_bytes, fft_A[j], fft_bytes)) {
                    return false;
                }
            }
        }
    }

    Workspace::Scope scope(ws);
    const KernelTable& kt = get_kernels();
    const auto& tbl = gf16_log_exp_tables();
    const bool want_par = (eff_threads > 1u && parallel_for.enabled());

    // Step 1: Find an empty coset sigma of size T_domain disjoint from all total_k roots.
    // Probe up to min(2^(32 - log_t), max(1024, total_k + 64)) cosets (Pigeonhole-guaranteed
    // whenever total_k < 2^(32 - log_t), e.g. all T_domain <= 65,536 where 2^(32-16) = 65,536;
    // at T_domain = 131,072 up to 32,768 cosets are probed with clean `false` fallback on exhaustion).
    uint32_t empty_c = 0xFFFFFFFFu;
    {
        Workspace::Scope probe_sc(ws);
        const uint32_t shift_bits = 32u - log_t;
        const uint64_t max_cosets64 = uint64_t{1u} << shift_bits;
        const uint64_t want_cosets =
            std::max<uint64_t>(uint64_t{1024u}, static_cast<uint64_t>(total_k) + 64ull);
        const uint32_t num_cosets =
            static_cast<uint32_t>(std::min<uint64_t>(max_cosets64, want_cosets));
        const uint32_t words = (num_cosets + 63u) >> 6u;
        uint64_t* used_bits = ws.alloc<uint64_t>(words);
        if (!used_bits) {
            return false;
        }
        std::memset(used_bits, 0, static_cast<size_t>(words) * sizeof(uint64_t));
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t* rts = trees[i]->scalar_tree.roots;
            const uint32_t di = d[i];
            for (uint32_t j = 0u; j < di; ++j) {
                const uint32_t c = omega32_index(rts[j]) >> log_t;
                if (c < num_cosets) {
                    used_bits[c >> 6u] |= (uint64_t{1u} << (c & 63u));
                }
            }
        }
        for (uint32_t w = 0u; w < words; ++w) {
            const uint64_t free_mask = ~used_bits[w];
            if (free_mask != 0u) {
                const uint32_t cand = (w << 6u) + plain_ctz64(free_mask);
                if (cand < num_cosets) {
                    empty_c = cand;
                    break;
                }
            }
        }
    }
    if (empty_c == 0xFFFFFFFFu) {
        return false;
    }
    const uint32_t sigma = omega32(empty_c << log_t);
    const uint32_t sq_sigma = eval_s_gf32(log_t, sigma);

    // Step 2: Allocate child_d[0..m-1] (kept alive through Step 4), then compute
    //         work_d = (A_full' / A_full) in Freq mode on V_{log_t} and fold into child_d[0..m-1].
    uint32_t* child_d[4]{};
    for (uint32_t i = 0u; i < m; ++i) {
        child_d[i] = ws.alloc<uint32_t>(Q);
        if (!child_d[i]) {
            return false;
        }
    }

    {
        Workspace::Scope root_sc(ws);
        uint32_t* work_d = ws.alloc<uint32_t>(T_domain);
        if (!work_d) {
            return false;
        }
        {
            Workspace::Scope inv_sc(ws);
            uint32_t* a_full = ws.alloc<uint32_t>(T_domain);
            uint32_t* a_eval = ws.alloc<uint32_t>(T_domain);
            uint32_t* inv_a = ws.alloc<uint32_t>(T_domain);
            if (!a_full || !a_eval || !inv_a) {
                return false;
            }
            std::memcpy(a_full, fft_A[0], static_cast<size_t>(T_domain) * sizeof(uint32_t));
            for (uint32_t j = 1u; j < m; ++j) {
                kt.mul_vec_gf32(a_full, a_full, fft_A[j], T_domain);
            }
            lch_ifft_scalar_gf32_impl(a_full, T_domain, 0u);
            if (a_full[total_k] != 1u) {
                return false;
            }
            prepare_root_deriv_gf32(a_full, total_k, T_domain, work_d);
            fold_poly_to_coset_t(a_full, static_cast<size_t>(total_k) + 1u, log_t, sigma, a_eval);
            if (want_par && T_domain >= 1024u) {
                parallel_for.run(size_t{2u}, [&](size_t b, size_t e) noexcept {
                    for (size_t j = b; j < e; ++j) {
                        lch_fft_scalar_gf32_impl((j == 0u) ? a_eval : work_d, T_domain, sigma,
                                                 false);
                    }
                });
            } else {
                lch_fft_scalar_gf32_impl(a_eval, T_domain, sigma, false);
                lch_fft_scalar_gf32_impl(work_d, T_domain, sigma, false);
            }
            for (uint32_t z = 0u; z < T_domain; ++z) {
                if (a_eval[z] == 0u) {
                    return false;
                }
            }
            kt.batch_inv_gf32(a_eval, inv_a, T_domain);
            kt.mul_vec_gf32(work_d, work_d, inv_a, T_domain);
        }
        if (sigma != 0u) {
            lch_ifft_scalar_gf32_impl(work_d, T_domain, sigma);
            lch_fft_scalar_gf32_impl(work_d, T_domain, 0u, false);
        }

        // Top-level Radix-4 adjoint quarter-fold from T_domain into child_d[0..m-1] (size Q).
        auto fold_one_child = [&](uint32_t i, uint32_t* b_buf, uint32_t* tmp_q) noexcept {
            bool init = false;
            for (uint32_t j = 0u; j < m; ++j) {
                if (j == i) continue;
                if (!init) {
                    std::memcpy(b_buf, fft_A[j], static_cast<size_t>(T_domain) * sizeof(uint32_t));
                    init = true;
                } else {
                    kt.mul_vec_gf32(b_buf, b_buf, fft_A[j], T_domain);
                }
            }
            r4_adjoint_quarter_fold_gf32(work_d, b_buf, Q, child_d[i], tmp_q, kt);
        };

        bool folded_par = false;
        if (want_par && T_domain >= 1024u) {
            const size_t per_fold =
                align_up(static_cast<size_t>(T_domain) * sizeof(uint32_t), kWorkspaceAlignment) +
                align_up(static_cast<size_t>(Q) * sizeof(uint32_t), kWorkspaceAlignment);
            if (static_cast<size_t>(m) * per_fold + 512u <= ws.remaining()) {
                Workspace::Scope fold_sc(ws);
                uint32_t* b_slot[4]{};
                uint32_t* tq_slot[4]{};
                bool ok = true;
                for (uint32_t i = 0u; i < m; ++i) {
                    b_slot[i] = ws.alloc<uint32_t>(T_domain);
                    tq_slot[i] = ws.alloc<uint32_t>(Q);
                    if (!b_slot[i] || !tq_slot[i]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    parallel_for.run(static_cast<size_t>(m), [&](size_t b, size_t e) noexcept {
                        for (size_t i = b; i < e; ++i) {
                            fold_one_child(static_cast<uint32_t>(i), b_slot[i], tq_slot[i]);
                        }
                    });
                    folded_par = true;
                }
            }
        }
        if (!folded_par) {
            uint32_t* b_buf = ws.alloc<uint32_t>(T_domain);
            uint32_t* tmp_q = ws.alloc<uint32_t>(Q);
            if (!b_buf || !tmp_q) {
                return false;
            }
            for (uint32_t i = 0u; i < m; ++i) {
                fold_one_child(i, b_buf, tmp_q);
            }
        }
    }

    // Step 3: Descend single-channel adjoint evaluation into all m subtrees.
    // When want_par && eff_threads > m, split Radix-4 Q-sized subtrees 1 level further
    // (up to 16 parallel grandchild jobs) so all 8 cores stay balanced!
    if (want_par && T_domain >= 1024u) {
        struct DescendJob {
            uint32_t tree_idx = 0u;
            uint32_t node = 0u;
            uint32_t parent_q = 0u;
            uint32_t gc_idx = 0u;
            bool split_gc = false;
        };
        R4SupernodeInfo<uint32_t> child_r4[4]{};
        bool child_is_r4[4]{};
        DescendJob jobs[16]{};
        uint32_t num_jobs = 0u;
        const bool try_split_r4 = (eff_threads > m && Q >= kSparseMinR4Size);
        for (uint32_t i = 0u; i < m; ++i) {
            const auto& st = trees[i]->scalar_tree;
            const uint32_t di = d[i];
            if (try_split_r4 && di > 1u &&
                st.left_child[0] != SubproductTree<uint32_t>::kNoChild &&
                trees[i]->node_fft_size != nullptr && trees[i]->node_fft_size[0] == Q) {
                const uint32_t lc = st.left_child[0];
                const uint32_t rc = st.right_child[0];
                if (rc != SubproductTree<uint32_t>::kNoChild && lc < st.num_nodes &&
                    rc < st.num_nodes && lc != rc) {
                    const uint32_t mid = st.node_end[lc];
                    if (st.node_begin[lc] == 0u && st.node_begin[rc] == mid &&
                        st.node_end[rc] == di && 0u < mid && mid < di && mid == (di >> 1u) &&
                        inspect_sparse_internal_node(*trees[i], 0u, 0u, mid, di, lc, rc, Q,
                                                     child_r4[i]) == SparseNodeMode::Radix4) {
                        child_is_r4[i] = true;
                        for (uint32_t g = 0u; g < 4u; ++g) {
                            jobs[num_jobs++] = {i, child_r4[i].c[g], Q >> 2u, g, true};
                        }
                        continue;
                    }
                }
            }
            jobs[num_jobs++] = {i, 0u, Q, 0u, false};
        }

        // Transform split R4 child_d[i] from UnreversedDomain -> Freq (parallel!).
        uint32_t r4_idxs[4]{};
        uint32_t num_r4 = 0u;
        for (uint32_t i = 0u; i < m; ++i) {
            if (child_is_r4[i]) {
                r4_idxs[num_r4++] = i;
            }
        }
        if (num_r4 > 0u) {
            parallel_for.run(static_cast<size_t>(num_r4), [&](size_t b, size_t e) noexcept {
                for (size_t k = b; k < e; ++k) {
                    lch_fft_scalar_gf32_impl(child_d[r4_idxs[k]], Q, 0u, false);
                }
            });
        }

        const size_t min_per_job = align_up(
            static_cast<size_t>(Q) * size_t{4u} * sizeof(uint32_t) + size_t{2048u},
            kWorkspaceAlignment);
        const size_t avail = ws.remaining();
        const size_t per_job = (avail / static_cast<size_t>(num_jobs)) & ~(kWorkspaceAlignment - 1u);
        if (per_job >= min_per_job) {
            Workspace::Scope job_sc(ws);
            uint8_t* job_buf[16]{};
            bool alloc_ok = true;
            for (uint32_t j = 0u; j < num_jobs; ++j) {
                job_buf[j] = static_cast<uint8_t*>(ws.alloc_bytes(per_job, kWorkspaceAlignment));
                if (!job_buf[j]) {
                    alloc_ok = false;
                    break;
                }
            }
            if (alloc_ok) {
                Gf32SValLut s_lut{};
                const Gf32SValLut* s_lut_ptr = nullptr;
                if (log_t >= 4u) {
                    s_lut.init(log_t, sq_sigma);
                    s_lut_ptr = &s_lut;
                }
                uint8_t jok[16]{};
                parallel_for.run(static_cast<size_t>(num_jobs), [&](size_t b, size_t e) noexcept {
                    for (size_t j = b; j < e; ++j) {
                        const DescendJob& jb = jobs[j];
                        const uint32_t ti = jb.tree_idx;
                        const auto& tr = *trees[ti];
                        const auto& st = tr.scalar_tree;
                        Workspace sub_ws = Workspace::from_external(job_buf[j], per_job);
                        if (jb.split_gc) {
                            const uint32_t Q2 = jb.parent_q;
                            uint32_t* gc_d = sub_ws.alloc<uint32_t>(Q2);
                            if (!gc_d) {
                                jok[j] = 0u;
                                continue;
                            }
                            {
                                Workspace::Scope q2_sc(sub_ws);
                                uint32_t* tmp_q2 = sub_ws.alloc<uint32_t>(Q2);
                                if (!tmp_q2) {
                                    jok[j] = 0u;
                                    continue;
                                }
                                r4_adjoint_quarter_fold_gf32(
                                    child_d[ti], child_r4[ti].b_freq[jb.gc_idx], Q2, gc_d, tmp_q2,
                                    kt);
                            }
                            const uint32_t gc = jb.node;
                            const uint32_t d_gc = child_r4[ti].deg[jb.gc_idx];
                            const uint32_t keep_gc = next_pow2(d_gc);
                            const bool gc_internal =
                                (d_gc > 1u) &&
                                (st.left_child[gc] != SubproductTree<uint32_t>::kNoChild) &&
                                (keep_gc > 0u) && (keep_gc <= Q2);
                            uint32_t* sub_d = gc_d;
                            uint32_t sub_cap = Q2;
                            EvalWorkMode sub_mode = EvalWorkMode::ReversedSos;
                            if (gc_internal) {
                                sub_d = gc_d + (Q2 - keep_gc);
                                sub_cap = keep_gc;
                                sub_mode = EvalWorkMode::UnreversedDomain;
                            } else {
                                scalar_reverse_and_sos_keep_t(gc_d, Q2, keep_gc);
                            }
                            jok[j] = sparse_adjoint_dual_eval_rec_gf32(
                                         gc, sub_d, nullptr, sub_cap, sub_mode, log_t, sq_sigma,
                                         tr, out_full_deriv[ti], nullptr, sub_ws, kt, tbl, false,
                                         s_lut_ptr)
                                         ? uint8_t{1u}
                                         : uint8_t{0u};
                        } else {
                            const uint32_t di = d[ti];
                            const uint32_t keep_i = next_pow2(di);
                            const bool tr_internal =
                                (di > 1u) &&
                                (st.left_child[0] != SubproductTree<uint32_t>::kNoChild) &&
                                (keep_i > 0u) && (keep_i <= Q);
                            uint32_t* sub_d = child_d[ti];
                            uint32_t sub_cap = Q;
                            EvalWorkMode sub_mode = EvalWorkMode::ReversedSos;
                            if (tr_internal) {
                                sub_d = child_d[ti] + (Q - keep_i);
                                sub_cap = keep_i;
                                sub_mode = EvalWorkMode::UnreversedDomain;
                            } else {
                                scalar_reverse_and_sos_keep_t(child_d[ti], Q, keep_i);
                            }
                            jok[j] = sparse_adjoint_dual_eval_rec_gf32(
                                         0u, sub_d, nullptr, sub_cap, sub_mode, log_t, sq_sigma,
                                         tr, out_full_deriv[ti], nullptr, sub_ws, kt, tbl, false,
                                         s_lut_ptr)
                                         ? uint8_t{1u}
                                         : uint8_t{0u};
                        }
                    }
                });
                for (uint32_t j = 0u; j < num_jobs; ++j) {
                    if (jok[j] == 0u) {
                        return false;
                    }
                }
                return true;
            }
        }
        // If parallel sub-workspace carving was too tight, invert any pre-FFT'd R4 child_d back
        // before running the serial loop below.
        for (uint32_t k = 0u; k < num_r4; ++k) {
            lch_ifft_scalar_gf32_impl(child_d[r4_idxs[k]], Q, 0u);
        }
    }

    // Serial descent across all m subtrees.
    Gf32SValLut s_lut_ser{};
    const Gf32SValLut* s_lut_ser_ptr = nullptr;
    if (log_t >= 4u) {
        s_lut_ser.init(log_t, sq_sigma);
        s_lut_ser_ptr = &s_lut_ser;
    }
    for (uint32_t i = 0u; i < m; ++i) {
        const auto& tr = *trees[i];
        const auto& st = tr.scalar_tree;
        const uint32_t di = d[i];
        const uint32_t keep_i = next_pow2(di);
        const bool tr_internal =
            (di > 1u) && (st.left_child[0] != SubproductTree<uint32_t>::kNoChild) &&
            (keep_i > 0u) && (keep_i <= Q);
        uint32_t* sub_d = child_d[i];
        uint32_t sub_cap = Q;
        EvalWorkMode sub_mode = EvalWorkMode::ReversedSos;
        if (tr_internal) {
            sub_d = child_d[i] + (Q - keep_i);
            sub_cap = keep_i;
            sub_mode = EvalWorkMode::UnreversedDomain;
        } else {
            scalar_reverse_and_sos_keep_t(child_d[i], Q, keep_i);
        }
        if (!sparse_adjoint_dual_eval_rec_gf32(0u, sub_d, nullptr, sub_cap, sub_mode, log_t,
                                               sq_sigma, tr, out_full_deriv[i], nullptr, ws, kt,
                                               tbl, false, s_lut_ser_ptr)) {
            return false;
        }
    }
    return true;
}

// Compile-time 4x256-entry GF(2^32) square-root lookup table (x -> x^{2^31}; pure .rodata,
// zero runtime initialization, zero .init_array). Exploits F_2-linearity of Frobenius^{-1}.
struct Gf32SqrtLut {
    uint32_t t[4][256]{};
};

constexpr Gf32SqrtLut make_gf32_sqrt_lut() noexcept {
    Gf32SqrtLut lut{};
    uint32_t basis[32]{};
    for (uint32_t bit = 0u; bit < 32u; ++bit) {
        basis[bit] = gf32_pow(uint32_t{1u} << bit, uint64_t{1u} << 31u);
    }
    for (uint32_t byte_idx = 0u; byte_idx < 4u; ++byte_idx) {
        for (uint32_t v = 1u; v < 256u; ++v) {
            const uint32_t lsb = v & (~v + 1u);
            uint32_t b = 0u;
            while (((lsb >> b) & 1u) == 0u) {
                ++b;
            }
            lut.t[byte_idx][v] = lut.t[byte_idx][v ^ lsb] ^ basis[byte_idx * 8u + b];
        }
    }
    return lut;
}

inline constexpr Gf32SqrtLut kGf32SqrtLut = make_gf32_sqrt_lut();
static_assert(gf32_square(kGf32SqrtLut.t[0][0x5Au] ^ kGf32SqrtLut.t[1][0xA5u] ^
                          kGf32SqrtLut.t[2][0xC3u] ^ kGf32SqrtLut.t[3][0x3Cu]) == 0x3CC3A55Au,
              "GF(2^32) sqrt LUT compile-time invariant failed");

[[nodiscard]] inline uint32_t gf32_sqrt_fast(uint32_t x) noexcept {
    return kGf32SqrtLut.t[0][x & 0xFFu] ^
           kGf32SqrtLut.t[1][(x >> 8u) & 0xFFu] ^
           kGf32SqrtLut.t[2][(x >> 16u) & 0xFFu] ^
           kGf32SqrtLut.t[3][x >> 24u];
}

// Full backing-storage overlap guard for SparsePayloadTree<uint32_t> (covers descriptor,
// scalar_tree metadata + poly_pool, frequency offset/size/pool arrays, and leaf matrix pool).
[[nodiscard]] bool sparse_tree_overlaps_range_gf32(const SparsePayloadTree<uint32_t>& t,
                                                   const void* p,
                                                   size_t bytes) noexcept {
    if (bytes == 0u || p == nullptr) {
        return false;
    }
    const auto& st = t.scalar_tree;
    const size_t n_nodes = static_cast<size_t>(st.num_nodes);
    const size_t n_roots = static_cast<size_t>(st.num_roots);
    constexpr size_t kMaxU32Elems = std::numeric_limits<size_t>::max() / sizeof(uint32_t);
    constexpr size_t kMaxSzElems = std::numeric_limits<size_t>::max() / sizeof(size_t);
    if (n_nodes > kMaxSzElems || n_roots > kMaxU32Elems ||
        t.freq_pool_elems > kMaxU32Elems || t.leaf_mat_pool_elems > kMaxU32Elems) {
        return true;
    }
    if (ranges_overlap(p, bytes, &t, sizeof(SparsePayloadTree<uint32_t>)) ||
        ranges_overlap(p, bytes, st.roots, n_roots * sizeof(uint32_t)) ||
        ranges_overlap(p, bytes, st.node_begin, n_nodes * sizeof(uint32_t)) ||
        ranges_overlap(p, bytes, st.node_end, n_nodes * sizeof(uint32_t)) ||
        ranges_overlap(p, bytes, st.left_child, n_nodes * sizeof(uint32_t)) ||
        ranges_overlap(p, bytes, st.right_child, n_nodes * sizeof(uint32_t)) ||
        ranges_overlap(p, bytes, st.poly_offset, n_nodes * sizeof(size_t))) {
        return true;
    }
    if (st.poly_pool != nullptr) {
        size_t max_poly_end = 0u;
        for (uint32_t u = 0u; u < st.num_nodes; ++u) {
            const uint32_t nb = st.node_begin[u];
            const uint32_t ne = st.node_end[u];
            if (ne < nb || ne > st.num_roots) {
                return true;
            }
            const size_t deg_u = static_cast<size_t>(ne - nb);
            if (st.poly_offset[u] > kMaxU32Elems - deg_u - 1u) {
                return true;
            }
            const size_t end_u = st.poly_offset[u] + deg_u + 1u;
            if (end_u > max_poly_end) {
                max_poly_end = end_u;
            }
        }
        if (max_poly_end > 0u &&
            ranges_overlap(p, bytes, st.poly_pool, max_poly_end * sizeof(uint32_t))) {
            return true;
        }
    }
    if ((t.freq_left_offset != nullptr &&
         ranges_overlap(p, bytes, t.freq_left_offset, n_nodes * sizeof(size_t))) ||
        (t.freq_right_offset != nullptr &&
         ranges_overlap(p, bytes, t.freq_right_offset, n_nodes * sizeof(size_t))) ||
        (t.node_fft_size != nullptr &&
         ranges_overlap(p, bytes, t.node_fft_size, n_nodes * sizeof(uint32_t))) ||
        (t.freq_pool != nullptr && t.freq_pool_elems > 0u &&
         ranges_overlap(p, bytes, t.freq_pool, t.freq_pool_elems * sizeof(uint32_t))) ||
        (t.leaf_mat_offset != nullptr &&
         ranges_overlap(p, bytes, t.leaf_mat_offset, n_nodes * sizeof(size_t))) ||
        (t.leaf_mat_pool != nullptr && t.leaf_mat_pool_elems > 0u &&
         ranges_overlap(p, bytes, t.leaf_mat_pool, t.leaf_mat_pool_elems * sizeof(uint32_t)))) {
        return true;
    }
    return false;
}

// On-Grid Adjoint Interpolation Weights (R2-1A §4) for m in [2, 4] disjoint GF(2^32)
// SparsePayloadTrees on Block 0's natural grid V_t (sigma == 0 always).
bool eval_ongrid_adjoint_weights_gf32_par_impl(
    const SparsePayloadTree<uint32_t>* const* trees,
    const uint32_t* const* u_coords,
    uint32_t m,
    uint32_t T_domain,
    const uint32_t* const* fft_A,
    const uint32_t* L0,
    uint32_t e0,
    const uint32_t* dg_at_L0,
    uint32_t* const* out_H_deriv,
    Workspace& ws,
    ParallelForFn parallel_for,
    uint32_t eff_threads) noexcept {
    const uint32_t min_t = (m == 2u) ? 4u : 16u;
    if (!trees || !u_coords || !fft_A || !out_H_deriv ||
        (e0 > 0u && !L0) ||
        m < 2u || m > 4u ||
        T_domain < min_t || !is_pow2(T_domain) || T_domain > FieldTraits<uint32_t>::kMaxFftSize) {
        return false;
    }
    const uint32_t log_t = floor_log2(T_domain);
    const uint32_t child_cap = (m == 2u) ? (T_domain >> 1u) : (T_domain >> 2u);

    uint32_t d[4]{};
    uint32_t total_k = 0u;
    for (uint32_t i = 0u; i < m; ++i) {
        if (!trees[i] || !trees[i]->valid() || !u_coords[i] || !fft_A[i] || !out_H_deriv[i]) {
            return false;
        }
        const uint32_t di = trees[i]->scalar_tree.num_roots;
        if (di == 0u || di > child_cap || total_k > T_domain - di) {
            return false;
        }
        d[i] = di;
        total_k += di;
    }
    if (total_k == 0u || total_k > T_domain || e0 > total_k) {
        return false;
    }
    if (e0 > 0u && total_k < T_domain && dg_at_L0 == nullptr) {
        return false;
    }
    const uint32_t* const active_dg = (e0 > 0u && total_k < T_domain) ? dg_at_L0 : nullptr;

    // Full pairwise output/input/pointer-table/tree-backing/scratch disjointness validation.
    {
        const uint8_t* const ws_free = (ws.data() != nullptr) ? (ws.data() + ws.used()) : nullptr;
        const size_t ws_rem = ws.remaining();
        const size_t ptr_tbl_bytes = static_cast<size_t>(m) * sizeof(const void*);
        const size_t fft_bytes = static_cast<size_t>(T_domain) * sizeof(uint32_t);
        const size_t l0_bytes = static_cast<size_t>(e0) * sizeof(uint32_t);
        if (ranges_overlap(ws_free, ws_rem, &ws, sizeof(Workspace)) ||
            ranges_overlap(ws_free, ws_rem, trees, ptr_tbl_bytes) ||
            ranges_overlap(ws_free, ws_rem, u_coords, ptr_tbl_bytes) ||
            ranges_overlap(ws_free, ws_rem, fft_A, ptr_tbl_bytes) ||
            ranges_overlap(ws_free, ws_rem, out_H_deriv, ptr_tbl_bytes) ||
            (l0_bytes > 0u && L0 != nullptr && ranges_overlap(ws_free, ws_rem, L0, l0_bytes)) ||
            (l0_bytes > 0u && active_dg != nullptr &&
             ranges_overlap(ws_free, ws_rem, active_dg, l0_bytes))) {
            return false;
        }
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t* const out_i = out_H_deriv[i];
            const size_t out_i_bytes = static_cast<size_t>(d[i]) * sizeof(uint32_t);
            if (ranges_overlap(out_i, out_i_bytes, ws_free, ws_rem) ||
                ranges_overlap(out_i, out_i_bytes, &ws, sizeof(Workspace)) ||
                ranges_overlap(out_i, out_i_bytes, trees, ptr_tbl_bytes) ||
                ranges_overlap(out_i, out_i_bytes, u_coords, ptr_tbl_bytes) ||
                ranges_overlap(out_i, out_i_bytes, fft_A, ptr_tbl_bytes) ||
                ranges_overlap(out_i, out_i_bytes, out_H_deriv, ptr_tbl_bytes) ||
                (l0_bytes > 0u && L0 != nullptr &&
                 ranges_overlap(out_i, out_i_bytes, L0, l0_bytes)) ||
                (l0_bytes > 0u && active_dg != nullptr &&
                 ranges_overlap(out_i, out_i_bytes, active_dg, l0_bytes))) {
                return false;
            }
            for (uint32_t j = i + 1u; j < m; ++j) {
                if (ranges_overlap(out_i, out_i_bytes, out_H_deriv[j],
                                   static_cast<size_t>(d[j]) * sizeof(uint32_t))) {
                    return false;
                }
            }
            const size_t r_bytes = static_cast<size_t>(d[i]) * sizeof(uint32_t);
            if (sparse_tree_overlaps_range_gf32(*trees[i], ws_free, ws_rem) ||
                ranges_overlap(ws_free, ws_rem, u_coords[i], r_bytes) ||
                ranges_overlap(ws_free, ws_rem, fft_A[i], fft_bytes)) {
                return false;
            }
            for (uint32_t j = 0u; j < m; ++j) {
                const size_t rj_bytes = static_cast<size_t>(d[j]) * sizeof(uint32_t);
                if (sparse_tree_overlaps_range_gf32(*trees[j], out_i, out_i_bytes) ||
                    ranges_overlap(out_i, out_i_bytes, u_coords[j], rj_bytes) ||
                    ranges_overlap(out_i, out_i_bytes, fft_A[j], fft_bytes)) {
                    return false;
                }
            }
        }
    }

    // Scan u_coords: verify exact omega32(u_coords[i][r]) == trees[i]->scalar_tree.roots[r],
    // classify trees with repair roots (>= T_domain), and verify |R| == e0.
    bool need_tree[4]{};
    bool has_any_sys = false;
    bool has_any_rep = false;
    uint32_t num_rep_roots = 0u;
    for (uint32_t i = 0u; i < m; ++i) {
        const uint32_t* const uc = u_coords[i];
        const uint32_t* const tr_roots = trees[i]->scalar_tree.roots;
        const uint32_t di = d[i];
        for (uint32_t r = 0u; r < di; ++r) {
            const uint32_t coord = uc[r];
            if (omega32(coord) != tr_roots[r]) {
                return false;
            }
            if (coord < T_domain) {
                has_any_sys = true;
            } else {
                need_tree[i] = true;
                has_any_rep = true;
                ++num_rep_roots;
            }
        }
    }
    if (num_rep_roots != e0) {
        return false;
    }

    // All-systematic case (e0 == 0, R = empty): V_t = S_0 U G => H(X) = D_G(X) A(X) = s_t(X)
    // has constant formal derivative H'(X) == 1 everywhere (including shortened K < T_domain).
    if (e0 == 0u) {
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t di = d[i];
            uint32_t* const dst = out_H_deriv[i];
            for (uint32_t r = 0u; r < di; ++r) {
                dst[r] = 1u;
            }
        }
        return true;
    }

    Workspace::Scope scope(ws);
    const KernelTable& kt = get_kernels();
    const auto& tbl = gf16_log_exp_tables();
    const bool want_par = (eff_threads > 1u && parallel_for.enabled());

    uint32_t* child_d[4]{};
    for (uint32_t i = 0u; i < m; ++i) {
        if (need_tree[i]) {
            child_d[i] = ws.alloc<uint32_t>(child_cap);
            if (!child_d[i]) {
                return false;
            }
        }
    }
    uint32_t* Hp_on_Vt = has_any_sys ? ws.alloc<uint32_t>(T_domain) : nullptr;
    if (has_any_sys && !Hp_on_Vt) {
        return false;
    }

    // Pre-detect which active trees have an R4 supernode root matching `child_cap` so Step 2
    // can fold directly into Freq mode via quarter-0 / half-0 IFFT elision:
    //   FFT_N(IFFT_N(P_0, 0) ^ XOR_{q>=1} IFFT_N(P_q, w_q), 0)
    //     == P_0 ^ FFT_N(XOR_{q>=1} IFFT_N(P_q, w_q), 0).
    R4SupernodeInfo<uint32_t> child_r4[4]{};
    bool child_is_r4[4]{};
    if (has_any_rep && child_cap >= kSparseMinR4Size) {
        for (uint32_t i = 0u; i < m; ++i) {
            if (!need_tree[i]) {
                continue;
            }
            const auto& st = trees[i]->scalar_tree;
            const uint32_t di = d[i];
            if (di > 1u &&
                st.left_child[0] != SubproductTree<uint32_t>::kNoChild &&
                trees[i]->node_fft_size != nullptr && trees[i]->node_fft_size[0] == child_cap) {
                const uint32_t lc = st.left_child[0];
                const uint32_t rc = st.right_child[0];
                if (rc != SubproductTree<uint32_t>::kNoChild && lc < st.num_nodes &&
                    rc < st.num_nodes && lc != rc) {
                    const uint32_t mid = st.node_end[lc];
                    if (st.node_begin[lc] == 0u && st.node_begin[rc] == mid &&
                        st.node_end[rc] == di && 0u < mid && mid < di && mid == (di >> 1u) &&
                        inspect_sparse_internal_node(*trees[i], 0u, 0u, mid, di, lc, rc,
                                                     child_cap, child_r4[i]) ==
                            SparseNodeMode::Radix4) {
                        child_is_r4[i] = true;
                    }
                }
            }
        }
    }

    // Step 1 & 2: Compute eta[z] = sqrt(D_G(z) / A(z)) on z in L0 (0 elsewhere), fold eta * B_i
    // into child_d[0..m-1] (Freq mode when child_is_r4[i], else UnreversedDomain), and
    // (if has_any_sys) compute H'(V_t) in Hp_on_Vt.
    {
        Workspace::Scope root_sc(ws);
        uint32_t* eta = ws.alloc<uint32_t>(T_domain);
        uint32_t* a_at_l0 = ws.alloc<uint32_t>(e0);
        uint32_t* tmp_l0 = ws.alloc<uint32_t>(e0);
        if (!eta || !a_at_l0 || !tmp_l0) {
            return false;
        }
        std::memset(eta, 0, static_cast<size_t>(T_domain) * sizeof(uint32_t));
        if (has_any_sys) {
            std::memset(Hp_on_Vt, 0, static_cast<size_t>(T_domain) * sizeof(uint32_t));
        }

        // Gather A(omega_{L0[a]}) = prod_{j=0}^{m-1} fft_A[j][L0[a]] using SIMD mul_vec_gf32,
        // rejecting OOB, duplicate L0[a] (via zero-cost seen-marker in `eta`), singular A(L0[a]),
        // or zero D_G(L0[a]).
        const uint32_t* const f0 = fft_A[0];
        for (uint32_t a = 0u; a < e0; ++a) {
            const uint32_t l = L0[a];
            if (l >= T_domain || eta[l] != 0u) {
                return false;
            }
            eta[l] = 1u;
            a_at_l0[a] = f0[l];
        }
        for (uint32_t j = 1u; j < m; ++j) {
            const uint32_t* const fj = fft_A[j];
            for (uint32_t a = 0u; a < e0; ++a) {
                tmp_l0[a] = fj[L0[a]];
            }
            kt.mul_vec_gf32(a_at_l0, a_at_l0, tmp_l0, e0);
        }
        for (uint32_t a = 0u; a < e0; ++a) {
            if (a_at_l0[a] == 0u || (active_dg != nullptr && active_dg[a] == 0u)) {
                return false;
            }
        }
        if (has_any_sys) {
            if (active_dg != nullptr) {
                kt.mul_vec_gf32(tmp_l0, a_at_l0, active_dg, e0);
                for (uint32_t a = 0u; a < e0; ++a) {
                    Hp_on_Vt[L0[a]] = tmp_l0[a];
                }
            } else {
                for (uint32_t a = 0u; a < e0; ++a) {
                    Hp_on_Vt[L0[a]] = a_at_l0[a];
                }
            }
        }
        kt.batch_inv_gf32(a_at_l0, tmp_l0, e0);
        if (active_dg != nullptr) {
            kt.mul_vec_gf32(tmp_l0, tmp_l0, active_dg, e0);
        }
        for (uint32_t a = 0u; a < e0; ++a) {
            eta[L0[a]] = gf32_sqrt_fast(tmp_l0[a]);
        }

        auto finish_sys_hp = [&]() noexcept {
            lch_ifft_scalar_gf32_impl(Hp_on_Vt, T_domain, 0u);
            deriv_novel_scalar_gf32(Hp_on_Vt, static_cast<size_t>(T_domain));
            Hp_on_Vt[0] ^= 1u;
            lch_fft_scalar_gf32_impl(Hp_on_Vt, T_domain, 0u, false);
        };

        if (!has_any_rep) {
            if (has_any_sys) {
                finish_sys_hp();
            }
        } else if (m == 2u) {
            const uint32_t H = child_cap;
            const uint32_t shift_h = omega32(H);
            auto fold_m2_one = [&](uint32_t i, uint32_t* tmp_h) noexcept {
                const uint32_t other = 1u - i;
                if (child_is_r4[i]) {
                    // Half-0 IFFT elision: child_d[i] = P_lo ^ FFT_H(IFFT_H(P_hi, shift_h), 0)
                    kt.mul_vec_gf32(child_d[i], eta + H, fft_A[other] + H, H);
                    lch_ifft_scalar_gf32_impl(child_d[i], H, shift_h);
                    lch_fft_scalar_gf32_impl(child_d[i], H, 0u, false);
                    kt.mul_vec_gf32(tmp_h, eta, fft_A[other], H);
                    kt.xor_buf(reinterpret_cast<uint8_t*>(child_d[i]),
                               reinterpret_cast<const uint8_t*>(tmp_h),
                               static_cast<size_t>(H) * sizeof(uint32_t));
                } else {
                    kt.mul_vec_gf32(child_d[i], eta, fft_A[other], H);
                    lch_ifft_scalar_gf32_impl(child_d[i], H, 0u);
                    kt.mul_vec_gf32(tmp_h, eta + H, fft_A[other] + H, H);
                    lch_ifft_scalar_gf32_impl(tmp_h, H, shift_h);
                    kt.xor_buf(reinterpret_cast<uint8_t*>(child_d[i]),
                               reinterpret_cast<const uint8_t*>(tmp_h),
                               static_cast<size_t>(H) * sizeof(uint32_t));
                }
            };

            bool folded_par = false;
            if (want_par && T_domain >= 1024u) {
                const size_t need_b =
                    size_t{2u} * align_up(static_cast<size_t>(H) * sizeof(uint32_t),
                                          kWorkspaceAlignment) +
                    size_t{256u};
                if (need_b <= ws.remaining()) {
                    Workspace::Scope f2_sc(ws);
                    uint32_t* tmp_h[2]{};
                    tmp_h[0] = need_tree[0] ? ws.alloc<uint32_t>(H) : nullptr;
                    tmp_h[1] = need_tree[1] ? ws.alloc<uint32_t>(H) : nullptr;
                    if ((!need_tree[0] || tmp_h[0] != nullptr) &&
                        (!need_tree[1] || tmp_h[1] != nullptr)) {
                        uint8_t tasks[3]{};  // 0=tree0, 1=tree1, 2=Hp_on_Vt
                        uint32_t ntasks = 0u;
                        if (need_tree[0]) tasks[ntasks++] = 0u;
                        if (need_tree[1]) tasks[ntasks++] = 1u;
                        if (has_any_sys) tasks[ntasks++] = 2u;
                        parallel_for.run(static_cast<size_t>(ntasks),
                                         [&](size_t b, size_t e) noexcept {
                                             for (size_t t = b; t < e; ++t) {
                                                 const uint8_t tk = tasks[t];
                                                 if (tk == 2u) {
                                                     finish_sys_hp();
                                                 } else {
                                                     fold_m2_one(tk, tmp_h[tk]);
                                                 }
                                             }
                                         });
                        folded_par = true;
                    }
                }
            }
            if (!folded_par) {
                uint32_t* tmp_ser = ws.alloc<uint32_t>(H);
                if (!tmp_ser) {
                    return false;
                }
                for (uint32_t i = 0u; i < 2u; ++i) {
                    if (need_tree[i]) {
                        fold_m2_one(i, tmp_ser);
                    }
                }
                if (has_any_sys) {
                    finish_sys_hp();
                }
            }
        } else {
            // m in {3, 4}: R4 adjoint quarter-fold from T_domain into child_d[i] (size Q).
            // When child_is_r4[i], elide quarter-0 IFFT and land directly in Freq mode!
            const uint32_t Q = child_cap;
            auto fold_one_child = [&](uint32_t i, uint32_t* b_buf, uint32_t* tmp_q) noexcept {
                bool init = false;
                for (uint32_t j = 0u; j < m; ++j) {
                    if (j == i) continue;
                    if (!init) {
                        std::memcpy(b_buf, fft_A[j], static_cast<size_t>(T_domain) * sizeof(uint32_t));
                        init = true;
                    } else {
                        kt.mul_vec_gf32(b_buf, b_buf, fft_A[j], T_domain);
                    }
                }
                if (child_is_r4[i]) {
                    kt.mul_vec_gf32(child_d[i], b_buf + Q, eta + Q, Q);
                    lch_ifft_scalar_gf32_impl(child_d[i], Q, omega32(Q));
                    for (uint32_t q = 2u; q < 4u; ++q) {
                        const size_t q_off = static_cast<size_t>(q) * Q;
                        kt.mul_vec_gf32(tmp_q, b_buf + q_off, eta + q_off, Q);
                        lch_ifft_scalar_gf32_impl(tmp_q, Q, omega32(q * Q));
                        kt.xor_buf(reinterpret_cast<uint8_t*>(child_d[i]),
                                   reinterpret_cast<const uint8_t*>(tmp_q),
                                   static_cast<size_t>(Q) * sizeof(uint32_t));
                    }
                    lch_fft_scalar_gf32_impl(child_d[i], Q, 0u, false);
                    kt.mul_vec_gf32(tmp_q, b_buf, eta, Q);
                    kt.xor_buf(reinterpret_cast<uint8_t*>(child_d[i]),
                               reinterpret_cast<const uint8_t*>(tmp_q),
                               static_cast<size_t>(Q) * sizeof(uint32_t));
                } else {
                    r4_adjoint_quarter_fold_gf32(eta, b_buf, Q, child_d[i], tmp_q, kt);
                }
            };

            bool folded_par = false;
            if (want_par && T_domain >= 1024u) {
                uint32_t active_trees[4]{};
                uint32_t n_act = 0u;
                for (uint32_t i = 0u; i < m; ++i) {
                    if (need_tree[i]) {
                        active_trees[n_act++] = i;
                    }
                }
                const size_t per_fold =
                    align_up(static_cast<size_t>(T_domain) * sizeof(uint32_t), kWorkspaceAlignment) +
                    align_up(static_cast<size_t>(Q) * sizeof(uint32_t), kWorkspaceAlignment);
                if (static_cast<size_t>(n_act) * per_fold + 512u <= ws.remaining()) {
                    Workspace::Scope fold_sc(ws);
                    uint32_t* b_slot[4]{};
                    uint32_t* tq_slot[4]{};
                    bool ok = true;
                    for (uint32_t k = 0u; k < n_act; ++k) {
                        b_slot[k] = ws.alloc<uint32_t>(T_domain);
                        tq_slot[k] = ws.alloc<uint32_t>(Q);
                        if (!b_slot[k] || !tq_slot[k]) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        const size_t ntasks = static_cast<size_t>(n_act) + (has_any_sys ? 1u : 0u);
                        parallel_for.run(ntasks, [&](size_t b, size_t e) noexcept {
                            for (size_t t = b; t < e; ++t) {
                                if (t < static_cast<size_t>(n_act)) {
                                    fold_one_child(active_trees[t], b_slot[t], tq_slot[t]);
                                } else {
                                    finish_sys_hp();
                                }
                            }
                        });
                        folded_par = true;
                    }
                }
            }
            if (!folded_par) {
                uint32_t* b_buf = ws.alloc<uint32_t>(T_domain);
                uint32_t* tmp_q = ws.alloc<uint32_t>(Q);
                if (!b_buf || !tmp_q) {
                    return false;
                }
                for (uint32_t i = 0u; i < m; ++i) {
                    if (need_tree[i]) {
                        fold_one_child(i, b_buf, tmp_q);
                    }
                }
                if (has_any_sys) {
                    finish_sys_hp();
                }
            }
        }
    }

    // Step 3: Descend single-channel adjoint evaluation with square_leaf = true (sq_sigma = 0).
    // Note: when child_is_r4[i] is true, child_d[i] is ALREADY in Freq mode from Step 2!
    if (has_any_rep) {
        Gf32SValLut s_lut{};
        const Gf32SValLut* s_lut_ptr = nullptr;
        if (log_t < 16u) {
            s_lut.init(log_t, 0u);
            s_lut_ptr = &s_lut;
        }
        bool descended_par = false;
        if (want_par && T_domain >= 1024u) {
            struct DescendJob {
                uint32_t tree_idx = 0u;
                uint32_t node = 0u;
                uint32_t parent_q = 0u;
                uint32_t gc_idx = 0u;
                bool split_gc = false;
            };
            DescendJob jobs[16]{};
            uint32_t num_jobs = 0u;
            uint32_t active_cnt = 0u;
            for (uint32_t i = 0u; i < m; ++i) {
                if (need_tree[i]) ++active_cnt;
            }
            const bool try_split_r4 = (eff_threads > active_cnt && child_cap >= kSparseMinR4Size);
            uint32_t max_job_q = 0u;
            for (uint32_t i = 0u; i < m; ++i) {
                if (!need_tree[i]) {
                    continue;
                }
                if (try_split_r4 && child_is_r4[i]) {
                    const uint32_t q2 = child_cap >> 2u;
                    max_job_q = std::max(max_job_q, q2);
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        jobs[num_jobs++] = {i, child_r4[i].c[g], q2, g, true};
                    }
                } else {
                    max_job_q = std::max(max_job_q, child_cap);
                    jobs[num_jobs++] = {i, 0u, child_cap, 0u, false};
                }
            }

            const size_t min_per_job = align_up(
                static_cast<size_t>(max_job_q) * size_t{4u} * sizeof(uint32_t) + size_t{2048u},
                kWorkspaceAlignment);
            const size_t avail = ws.remaining();
            const size_t per_job =
                (num_jobs > 0u) ? ((avail / static_cast<size_t>(num_jobs)) & ~(kWorkspaceAlignment - 1u))
                                : size_t{0u};
            if (num_jobs > 0u && per_job >= min_per_job) {
                Workspace::Scope job_sc(ws);
                uint8_t* job_buf[16]{};
                bool alloc_ok = true;
                for (uint32_t j = 0u; j < num_jobs; ++j) {
                    job_buf[j] = static_cast<uint8_t*>(ws.alloc_bytes(per_job, kWorkspaceAlignment));
                    if (!job_buf[j]) {
                        alloc_ok = false;
                        break;
                    }
                }
                if (alloc_ok) {
                    uint8_t jok[16]{};
                    parallel_for.run(static_cast<size_t>(num_jobs), [&](size_t b, size_t e) noexcept {
                        for (size_t j = b; j < e; ++j) {
                            const DescendJob& jb = jobs[j];
                            const uint32_t ti = jb.tree_idx;
                            const auto& tr = *trees[ti];
                            const auto& st = tr.scalar_tree;
                            Workspace sub_ws = Workspace::from_external(job_buf[j], per_job);
                            if (jb.split_gc) {
                                const uint32_t Q2 = jb.parent_q;
                                uint32_t* gc_d = sub_ws.alloc<uint32_t>(Q2);
                                if (!gc_d) {
                                    jok[j] = 0u;
                                    continue;
                                }
                                {
                                    Workspace::Scope q2_sc(sub_ws);
                                    uint32_t* tmp_q2 = sub_ws.alloc<uint32_t>(Q2);
                                    if (!tmp_q2) {
                                        jok[j] = 0u;
                                        continue;
                                    }
                                    r4_adjoint_quarter_fold_gf32(
                                        child_d[ti], child_r4[ti].b_freq[jb.gc_idx], Q2, gc_d,
                                        tmp_q2, kt);
                                }
                                const uint32_t gc = jb.node;
                                const uint32_t d_gc = child_r4[ti].deg[jb.gc_idx];
                                const uint32_t keep_gc = next_pow2(d_gc);
                                const bool gc_internal =
                                    (d_gc > 1u) &&
                                    (st.left_child[gc] != SubproductTree<uint32_t>::kNoChild) &&
                                    (keep_gc > 0u) && (keep_gc <= Q2);
                                uint32_t* sub_d = gc_d;
                                uint32_t sub_cap = Q2;
                                EvalWorkMode sub_mode = EvalWorkMode::ReversedSos;
                                if (gc_internal) {
                                    sub_d = gc_d + (Q2 - keep_gc);
                                    sub_cap = keep_gc;
                                    sub_mode = EvalWorkMode::UnreversedDomain;
                                } else {
                                    scalar_reverse_and_sos_keep_t(gc_d, Q2, keep_gc);
                                }
                                jok[j] = sparse_adjoint_dual_eval_rec_gf32(
                                             gc, sub_d, nullptr, sub_cap, sub_mode, log_t, 0u, tr,
                                             out_H_deriv[ti], nullptr, sub_ws, kt, tbl,
                                             /*square_leaf=*/true, s_lut_ptr)
                                             ? uint8_t{1u}
                                             : uint8_t{0u};
                            } else if (child_is_r4[ti]) {
                                jok[j] = sparse_adjoint_dual_eval_rec_gf32(
                                             0u, child_d[ti], nullptr, child_cap,
                                             EvalWorkMode::Freq, log_t, 0u, tr, out_H_deriv[ti],
                                             nullptr, sub_ws, kt, tbl, /*square_leaf=*/true,
                                             s_lut_ptr)
                                             ? uint8_t{1u}
                                             : uint8_t{0u};
                            } else {
                                const uint32_t di = d[ti];
                                const uint32_t keep_i = next_pow2(di);
                                const bool tr_internal =
                                    (di > 1u) &&
                                    (st.left_child[0] != SubproductTree<uint32_t>::kNoChild) &&
                                    (keep_i > 0u) && (keep_i <= child_cap);
                                uint32_t* sub_d = child_d[ti];
                                uint32_t sub_cap = child_cap;
                                EvalWorkMode sub_mode = EvalWorkMode::ReversedSos;
                                if (tr_internal) {
                                    sub_d = child_d[ti] + (child_cap - keep_i);
                                    sub_cap = keep_i;
                                    sub_mode = EvalWorkMode::UnreversedDomain;
                                } else {
                                    scalar_reverse_and_sos_keep_t(child_d[ti], child_cap, keep_i);
                                }
                                jok[j] = sparse_adjoint_dual_eval_rec_gf32(
                                             0u, sub_d, nullptr, sub_cap, sub_mode, log_t, 0u, tr,
                                             out_H_deriv[ti], nullptr, sub_ws, kt, tbl,
                                             /*square_leaf=*/true, s_lut_ptr)
                                             ? uint8_t{1u}
                                             : uint8_t{0u};
                            }
                        }
                    });
                    for (uint32_t j = 0u; j < num_jobs; ++j) {
                        if (jok[j] == 0u) {
                            return false;
                        }
                    }
                    descended_par = true;
                }
            }
        }

        if (!descended_par) {
            for (uint32_t i = 0u; i < m; ++i) {
                if (!need_tree[i]) {
                    continue;
                }
                const auto& tr = *trees[i];
                if (child_is_r4[i]) {
                    if (!sparse_adjoint_dual_eval_rec_gf32(0u, child_d[i], nullptr, child_cap,
                                                           EvalWorkMode::Freq, log_t, 0u, tr,
                                                           out_H_deriv[i], nullptr, ws, kt, tbl,
                                                           /*square_leaf=*/true, s_lut_ptr)) {
                        return false;
                    }
                    continue;
                }
                const auto& st = tr.scalar_tree;
                const uint32_t di = d[i];
                const uint32_t keep_i = next_pow2(di);
                const bool tr_internal =
                    (di > 1u) && (st.left_child[0] != SubproductTree<uint32_t>::kNoChild) &&
                    (keep_i > 0u) && (keep_i <= child_cap);
                uint32_t* sub_d = child_d[i];
                uint32_t sub_cap = child_cap;
                EvalWorkMode sub_mode = EvalWorkMode::ReversedSos;
                if (tr_internal) {
                    sub_d = child_d[i] + (child_cap - keep_i);
                    sub_cap = keep_i;
                    sub_mode = EvalWorkMode::UnreversedDomain;
                } else {
                    scalar_reverse_and_sos_keep_t(child_d[i], child_cap, keep_i);
                }
                if (!sparse_adjoint_dual_eval_rec_gf32(0u, sub_d, nullptr, sub_cap, sub_mode, log_t,
                                                       0u, tr, out_H_deriv[i], nullptr, ws, kt, tbl,
                                                       /*square_leaf=*/true, s_lut_ptr)) {
                    return false;
                }
            }
        }
    }

    // Step 4: Fill exact H'(omega_s) for all surviving systematic roots s < T_domain from Hp_on_Vt.
    if (has_any_sys) {
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t* const uc = u_coords[i];
            const uint32_t di = d[i];
            uint32_t* const dst = out_H_deriv[i];
            for (uint32_t r = 0u; r < di; ++r) {
                if (uc[r] < T_domain) {
                    dst[r] = Hp_on_Vt[uc[r]];
                }
            }
        }
    }
    return true;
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
                          const kernels::KernelTable* kt,
                          bool root_spectrum = false) noexcept {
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
    const uint32_t req_rows = root_spectrum ? next_pow2(count) : count;
    if (req_rows == 0u || (dst_row_cap != 0u && dst_row_cap < req_rows)) {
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
        if (root_spectrum) {
            const uint32_t M = next_pow2(count);
            const uint32_t log_m = floor_log2(M);
            zero_pad_plane(dst_p0, count, M, dst_stride, nbytes);
            if (kt != nullptr) {
                kt->fft_gf8(dst_p0, dst_stride, log_m, uint8_t{0u}, 0u, nbytes);
            } else {
                fallback_fft_slab_gf8(dst_p0, dst_stride, log_m, uint8_t{0u}, nbytes, false);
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
    R4SupernodeInfo<uint8_t> r4{};
    const SparseNodeMode mode = inspect_sparse_internal_node(tree, u, lo, mid, hi, lc, rc, S, r4);
    if (mode == SparseNodeMode::Invalid) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;
    const bool reuse_dst = (dst_row_cap >= S && dst_stride == local_stride);

    if (mode == SparseNodeMode::Radix4) {
        const uint32_t Q = S >> 2u;
        const uint32_t log_q = log_s - 2u;
        const size_t q_plane_bytes = static_cast<size_t>(Q) * local_stride;
        const bool use_fused_oop = kernel_has_fused_oop_fft(kt);

        // Streaming Radix-4 merge: keeps child_buf (Q rows) L1/L2-hot across all 4 shifted
        // quarter evaluations and uses fused OOP FFT (`fft_subcoset_gf8`) when available.
        // Local frame allocates S + Q rows (Q rows when reusing dst) plus recursive child scratch
        // (<= sparse_payload_merge_scratch_bytes).
        Workspace::Scope scope(scratch_ws);
        uint8_t* acc = reuse_dst ? dst_p0 : scratch_ws.alloc<uint8_t>(plane_bytes);
        uint8_t* child_buf = scratch_ws.alloc<uint8_t>(q_plane_bytes);
        if (!acc || !child_buf) {
            return false;
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            // F1-A2 Spectral Supernode: internal child with next_pow2(deg) == Q returns its
            // V_{log_q} spectrum directly, eliminating the q=0 forward FFT_0(Q) while relocating
            // the single IFFT(Q) into the parent after q=0 before shifted quarters q=1..3.
            const bool child_spec =
                (st.left_child[r4.c[i]] != SubproductTree<uint8_t>::kNoChild &&
                 next_pow2(r4.deg[i]) == Q);
            if (!merge_sparse_rec_gf8(r4.c[i], tree, weighted_rows, child_buf, local_stride, Q,
                                      src_byte_begin, nbytes, scratch_ws, kt, child_spec)) {
                return false;
            }
            if (!child_spec) {
                zero_pad_plane(child_buf, r4.deg[i], Q, local_stride, nbytes);
            }
            const uint8_t* bi = r4.b_freq[i];
            if (i == 0u) {
                if (child_spec) {
                    const uint8_t* b0 = bi;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * local_stride;
                        if (kt != nullptr) {
                            kt->scale_gf8(acc + off, child_buf + off, b0[f], nbytes);
                        } else {
                            fallback_scale_gf8(acc + off, child_buf + off, b0[f], nbytes);
                        }
                    }
                    if (kt != nullptr) {
                        kt->ifft_gf8(child_buf, local_stride, log_q, uint8_t{0u}, 0u, nbytes);
                    } else {
                        fallback_fft_slab_gf8(child_buf, local_stride, log_q, uint8_t{0u}, nbytes, true);
                    }
                }
                for (uint32_t q = child_spec ? 1u : 0u; q < 3u; ++q) {
                    const uint8_t shift_q = FieldTraits<uint8_t>::omega(q * Q);
                    uint8_t* dst_q = acc + static_cast<size_t>(q) * q_plane_bytes;
                    if (use_fused_oop) {
                        kt->fft_subcoset_gf8(dst_q, local_stride, child_buf, local_stride,
                                             log_q, log_q, 0u, shift_q, 0u, nbytes);
                    } else {
                        copy_and_zero_pad_plane(dst_q, child_buf, r4.deg[0], Q, local_stride, nbytes);
                        if (kt != nullptr) {
                            kt->fft_gf8(dst_q, local_stride, log_q, shift_q, 0u, nbytes);
                        } else {
                            fallback_fft_slab_gf8(dst_q, local_stride, log_q, shift_q, nbytes, false);
                        }
                    }
                    const uint8_t* bq = bi + static_cast<size_t>(q) * Q;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        uint8_t* d = dst_q + static_cast<size_t>(f) * local_stride;
                        if (kt != nullptr) {
                            kt->scale_gf8(d, d, bq[f], nbytes);
                        } else {
                            fallback_scale_gf8(d, d, bq[f], nbytes);
                        }
                    }
                }
                const uint8_t shift_3 = FieldTraits<uint8_t>::omega(3u * Q);
                if (kt != nullptr) {
                    kt->fft_gf8(child_buf, local_stride, log_q, shift_3, 0u, nbytes);
                } else {
                    fallback_fft_slab_gf8(child_buf, local_stride, log_q, shift_3, nbytes, false);
                }
                uint8_t* dst_3 = acc + size_t{3u} * q_plane_bytes;
                const uint8_t* b3 = bi + size_t{3u} * Q;
                for (uint32_t f = 0u; f < Q; ++f) {
                    const size_t off = static_cast<size_t>(f) * local_stride;
                    if (kt != nullptr) {
                        kt->scale_gf8(dst_3 + off, child_buf + off, b3[f], nbytes);
                    } else {
                        fallback_scale_gf8(dst_3 + off, child_buf + off, b3[f], nbytes);
                    }
                }
            } else {
                if (child_spec) {
                    const uint8_t* b0 = bi;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * local_stride;
                        if (kt != nullptr) {
                            kt->mul_add_gf8(acc + off, child_buf + off, b0[f], nbytes);
                        } else {
                            fallback_mul_add_gf8(acc + off, child_buf + off, b0[f], nbytes);
                        }
                    }
                    if (kt != nullptr) {
                        kt->ifft_gf8(child_buf, local_stride, log_q, uint8_t{0u}, 0u, nbytes);
                    } else {
                        fallback_fft_slab_gf8(child_buf, local_stride, log_q, uint8_t{0u}, nbytes, true);
                    }
                }
                Workspace::Scope q_scope(scratch_ws);
                uint8_t* tmp_q = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                if (!tmp_q) {
                    return false;
                }
                for (uint32_t q = child_spec ? 1u : 0u; q < 3u; ++q) {
                    const uint8_t shift_q = FieldTraits<uint8_t>::omega(q * Q);
                    if (use_fused_oop) {
                        kt->fft_subcoset_gf8(tmp_q, local_stride, child_buf, local_stride,
                                             log_q, log_q, 0u, shift_q, 0u, nbytes);
                    } else {
                        copy_and_zero_pad_plane(tmp_q, child_buf, r4.deg[i], Q, local_stride, nbytes);
                        if (kt != nullptr) {
                            kt->fft_gf8(tmp_q, local_stride, log_q, shift_q, 0u, nbytes);
                        } else {
                            fallback_fft_slab_gf8(tmp_q, local_stride, log_q, shift_q, nbytes, false);
                        }
                    }
                    uint8_t* dst_q = acc + static_cast<size_t>(q) * q_plane_bytes;
                    const uint8_t* bq = bi + static_cast<size_t>(q) * Q;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * local_stride;
                        if (kt != nullptr) {
                            kt->mul_add_gf8(dst_q + off, tmp_q + off, bq[f], nbytes);
                        } else {
                            fallback_mul_add_gf8(dst_q + off, tmp_q + off, bq[f], nbytes);
                        }
                    }
                }
                const uint8_t shift_3 = FieldTraits<uint8_t>::omega(3u * Q);
                if (kt != nullptr) {
                    kt->fft_gf8(child_buf, local_stride, log_q, shift_3, 0u, nbytes);
                } else {
                    fallback_fft_slab_gf8(child_buf, local_stride, log_q, shift_3, nbytes, false);
                }
                uint8_t* dst_3 = acc + size_t{3u} * q_plane_bytes;
                const uint8_t* b3 = bi + size_t{3u} * Q;
                for (uint32_t f = 0u; f < Q; ++f) {
                    const size_t off = static_cast<size_t>(f) * local_stride;
                    if (kt != nullptr) {
                        kt->mul_add_gf8(dst_3 + off, child_buf + off, b3[f], nbytes);
                    } else {
                        fallback_mul_add_gf8(dst_3 + off, child_buf + off, b3[f], nbytes);
                    }
                }
            }
        }
        if (!root_spectrum) {
            if (kt != nullptr) {
                kt->ifft_gf8(acc, local_stride, log_s, uint8_t{0u}, 0u, nbytes);
            } else {
                fallback_fft_slab_gf8(acc, local_stride, log_s, uint8_t{0u}, nbytes, true);
            }
        }
        if (!reuse_dst) {
            const uint32_t copy_rows = root_spectrum ? S : count;
            for (uint32_t r = 0u; r < copy_rows; ++r) {
                std::memcpy(dst_p0 + static_cast<size_t>(r) * dst_stride,
                            acc + static_cast<size_t>(r) * local_stride, nbytes);
            }
        }
        return true;
    }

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
        fallback_fft_slab_gf8(buf_l, local_stride, log_s, uint8_t{0u}, nbytes, false);
        fallback_fft_slab_gf8(buf_r, local_stride, log_s, uint8_t{0u}, nbytes, false);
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

    if (!root_spectrum) {
        if (kt != nullptr) {
            kt->ifft_gf8(buf_l, local_stride, log_s, uint8_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf8(buf_l, local_stride, log_s, uint8_t{0u}, nbytes, true);
        }
    }

    if (!reuse_dst) {
        const uint32_t copy_rows = root_spectrum ? S : count;
        for (uint32_t r = 0u; r < copy_rows; ++r) {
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
                           const kernels::KernelTable* kt,
                           bool root_spectrum = false) noexcept {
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
    const uint32_t req_rows = root_spectrum ? next_pow2(count) : count;
    if (req_rows == 0u || (dst_row_cap != 0u && dst_row_cap < req_rows)) {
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
        if (root_spectrum) {
            const uint32_t M = next_pow2(count);
            const uint32_t log_m = floor_log2(M);
            zero_pad_plane(dst_slab.p[0], count, M, dst_slab.row_stride, nbytes);
            zero_pad_plane(dst_slab.p[1], count, M, dst_slab.row_stride, nbytes);
            if (kt != nullptr) {
                kt->fft_gf16(dst_slab, log_m, uint16_t{0u}, 0u, nbytes);
            } else {
                fallback_fft_slab_gf16(dst_slab, log_m, uint16_t{0u}, nbytes, false);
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
    R4SupernodeInfo<uint16_t> r4{};
    const SparseNodeMode mode = inspect_sparse_internal_node(tree, u, lo, mid, hi, lc, rc, S, r4);
    if (mode == SparseNodeMode::Invalid) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;
    const bool reuse_dst = (dst_row_cap >= S && dst_slab.row_stride == local_stride);

    if (mode == SparseNodeMode::Radix4) {
        const uint32_t Q = S >> 2u;
        const uint32_t log_q = log_s - 2u;
        const size_t q_plane_bytes = static_cast<size_t>(Q) * local_stride;
        const bool use_fused_oop = kernel_has_fused_oop_fft(kt);

        // Streaming Radix-4 merge: keeps child_buf (Q rows) L1/L2-hot across all 4 shifted
        // quarter evaluations and uses fused OOP FFT (`fft_subcoset_gf16`) when available.
        // Local frame allocates S + Q rows per plane (Q rows when reusing dst) plus recursive
        // child scratch (<= sparse_payload_merge_scratch_bytes).
        Workspace::Scope scope(scratch_ws);
        uint8_t* a0 = reuse_dst ? dst_slab.p[0] : scratch_ws.alloc<uint8_t>(plane_bytes);
        uint8_t* a1 = reuse_dst ? dst_slab.p[1] : scratch_ws.alloc<uint8_t>(plane_bytes);
        uint8_t* cb0 = scratch_ws.alloc<uint8_t>(q_plane_bytes);
        uint8_t* cb1 = scratch_ws.alloc<uint8_t>(q_plane_bytes);
        if (!a0 || !a1 || !cb0 || !cb1) {
            return false;
        }
        const kernels::PlaneSlab acc = kernels::make_slab2(a0, a1, local_stride);
        const kernels::PlaneSlab child_buf = kernels::make_slab2(cb0, cb1, local_stride);
        const kernels::ConstPlaneSlab c_child = as_const_slab2(child_buf);
        for (uint32_t i = 0u; i < 4u; ++i) {
            // F1-A2 Spectral Supernode: internal child with next_pow2(deg) == Q returns its
            // V_{log_q} spectrum directly, eliminating the q=0 forward FFT_0(Q) while relocating
            // the single IFFT(Q) into the parent after q=0 before shifted quarters q=1..3.
            const bool child_spec =
                (st.left_child[r4.c[i]] != SubproductTree<uint16_t>::kNoChild &&
                 next_pow2(r4.deg[i]) == Q);
            if (!merge_sparse_rec_gf16(r4.c[i], tree, weighted_rows, child_buf, Q,
                                       src_byte_begin, nbytes, scratch_ws, kt, child_spec)) {
                return false;
            }
            if (!child_spec) {
                zero_pad_plane(cb0, r4.deg[i], Q, local_stride, nbytes);
                zero_pad_plane(cb1, r4.deg[i], Q, local_stride, nbytes);
            }
            const uint16_t* bi = r4.b_freq[i];
            if (i == 0u) {
                if (child_spec) {
                    const uint16_t* b0 = bi;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * local_stride;
                        if (kt != nullptr) {
                            kt->scale_gf16(a0 + off, a1 + off, cb0 + off, cb1 + off, b0[f], nbytes);
                        } else {
                            fallback_scale_gf16(a0 + off, a1 + off, cb0 + off, cb1 + off, b0[f], nbytes);
                        }
                    }
                    if (kt != nullptr) {
                        kt->ifft_gf16(child_buf, log_q, uint16_t{0u}, 0u, nbytes);
                    } else {
                        fallback_fft_slab_gf16(child_buf, log_q, uint16_t{0u}, nbytes, true);
                    }
                }
                for (uint32_t q = child_spec ? 1u : 0u; q < 3u; ++q) {
                    const uint16_t shift_q = FieldTraits<uint16_t>::omega(q * Q);
                    const kernels::PlaneSlab dst_q = slice_slab2(acc, q * Q);
                    if (use_fused_oop) {
                        kt->fft_subcoset_gf16(dst_q, c_child, log_q, log_q, 0u, shift_q, 0u, nbytes);
                    } else {
                        copy_and_zero_pad_plane(dst_q.p[0], cb0, r4.deg[0], Q, local_stride, nbytes);
                        copy_and_zero_pad_plane(dst_q.p[1], cb1, r4.deg[0], Q, local_stride, nbytes);
                        if (kt != nullptr) {
                            kt->fft_gf16(dst_q, log_q, shift_q, 0u, nbytes);
                        } else {
                            fallback_fft_slab_gf16(dst_q, log_q, shift_q, nbytes, false);
                        }
                    }
                    const uint16_t* bq = bi + static_cast<size_t>(q) * Q;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * local_stride;
                        if (kt != nullptr) {
                            kt->scale_gf16(dst_q.p[0] + off, dst_q.p[1] + off,
                                           dst_q.p[0] + off, dst_q.p[1] + off, bq[f], nbytes);
                        } else {
                            fallback_scale_gf16(dst_q.p[0] + off, dst_q.p[1] + off,
                                                dst_q.p[0] + off, dst_q.p[1] + off, bq[f], nbytes);
                        }
                    }
                }
                const uint16_t shift_3 = FieldTraits<uint16_t>::omega(3u * Q);
                if (kt != nullptr) {
                    kt->fft_gf16(child_buf, log_q, shift_3, 0u, nbytes);
                } else {
                    fallback_fft_slab_gf16(child_buf, log_q, shift_3, nbytes, false);
                }
                const kernels::PlaneSlab dst_3 = slice_slab2(acc, 3u * Q);
                const uint16_t* b3 = bi + size_t{3u} * Q;
                for (uint32_t f = 0u; f < Q; ++f) {
                    const size_t off = static_cast<size_t>(f) * local_stride;
                    if (kt != nullptr) {
                        kt->scale_gf16(dst_3.p[0] + off, dst_3.p[1] + off,
                                       cb0 + off, cb1 + off, b3[f], nbytes);
                    } else {
                        fallback_scale_gf16(dst_3.p[0] + off, dst_3.p[1] + off,
                                            cb0 + off, cb1 + off, b3[f], nbytes);
                    }
                }
            } else {
                if (child_spec) {
                    const uint16_t* b0 = bi;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * local_stride;
                        if (kt != nullptr) {
                            kt->mul_add_gf16(a0 + off, a1 + off, cb0 + off, cb1 + off, b0[f], nbytes);
                        } else {
                            fallback_mul_add_gf16(a0 + off, a1 + off, cb0 + off, cb1 + off, b0[f], nbytes);
                        }
                    }
                    if (kt != nullptr) {
                        kt->ifft_gf16(child_buf, log_q, uint16_t{0u}, 0u, nbytes);
                    } else {
                        fallback_fft_slab_gf16(child_buf, log_q, uint16_t{0u}, nbytes, true);
                    }
                }
                Workspace::Scope q_scope(scratch_ws);
                uint8_t* tq0 = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                uint8_t* tq1 = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                if (!tq0 || !tq1) {
                    return false;
                }
                const kernels::PlaneSlab tmp_q = kernels::make_slab2(tq0, tq1, local_stride);
                for (uint32_t q = child_spec ? 1u : 0u; q < 3u; ++q) {
                    const uint16_t shift_q = FieldTraits<uint16_t>::omega(q * Q);
                    if (use_fused_oop) {
                        kt->fft_subcoset_gf16(tmp_q, c_child, log_q, log_q, 0u, shift_q, 0u, nbytes);
                    } else {
                        copy_and_zero_pad_plane(tq0, cb0, r4.deg[i], Q, local_stride, nbytes);
                        copy_and_zero_pad_plane(tq1, cb1, r4.deg[i], Q, local_stride, nbytes);
                        if (kt != nullptr) {
                            kt->fft_gf16(tmp_q, log_q, shift_q, 0u, nbytes);
                        } else {
                            fallback_fft_slab_gf16(tmp_q, log_q, shift_q, nbytes, false);
                        }
                    }
                    const kernels::PlaneSlab dst_q = slice_slab2(acc, q * Q);
                    const uint16_t* bq = bi + static_cast<size_t>(q) * Q;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * local_stride;
                        if (kt != nullptr) {
                            kt->mul_add_gf16(dst_q.p[0] + off, dst_q.p[1] + off,
                                             tq0 + off, tq1 + off, bq[f], nbytes);
                        } else {
                            fallback_mul_add_gf16(dst_q.p[0] + off, dst_q.p[1] + off,
                                                  tq0 + off, tq1 + off, bq[f], nbytes);
                        }
                    }
                }
                const uint16_t shift_3 = FieldTraits<uint16_t>::omega(3u * Q);
                if (kt != nullptr) {
                    kt->fft_gf16(child_buf, log_q, shift_3, 0u, nbytes);
                } else {
                    fallback_fft_slab_gf16(child_buf, log_q, shift_3, nbytes, false);
                }
                const kernels::PlaneSlab dst_3 = slice_slab2(acc, 3u * Q);
                const uint16_t* b3 = bi + size_t{3u} * Q;
                for (uint32_t f = 0u; f < Q; ++f) {
                    const size_t off = static_cast<size_t>(f) * local_stride;
                    if (kt != nullptr) {
                        kt->mul_add_gf16(dst_3.p[0] + off, dst_3.p[1] + off,
                                         cb0 + off, cb1 + off, b3[f], nbytes);
                    } else {
                        fallback_mul_add_gf16(dst_3.p[0] + off, dst_3.p[1] + off,
                                              cb0 + off, cb1 + off, b3[f], nbytes);
                    }
                }
            }
        }
        if (!root_spectrum) {
            if (kt != nullptr) {
                kt->ifft_gf16(acc, log_s, uint16_t{0u}, 0u, nbytes);
            } else {
                fallback_fft_slab_gf16(acc, log_s, uint16_t{0u}, nbytes, true);
            }
        }
        if (!reuse_dst) {
            const uint32_t copy_rows = root_spectrum ? S : count;
            for (uint32_t r = 0u; r < copy_rows; ++r) {
                const size_t doff = static_cast<size_t>(r) * dst_slab.row_stride;
                const size_t soff = static_cast<size_t>(r) * local_stride;
                std::memcpy(dst_slab.p[0] + doff, a0 + soff, nbytes);
                std::memcpy(dst_slab.p[1] + doff, a1 + soff, nbytes);
            }
        }
        return true;
    }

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
        fallback_fft_slab_gf16(slab_l, log_s, uint16_t{0u}, nbytes, false);
        fallback_fft_slab_gf16(slab_r, log_s, uint16_t{0u}, nbytes, false);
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

    if (!root_spectrum) {
        if (kt != nullptr) {
            kt->ifft_gf16(slab_l, log_s, uint16_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf16(slab_l, log_s, uint16_t{0u}, nbytes, true);
        }
    }

    if (!reuse_dst) {
        const uint32_t copy_rows = root_spectrum ? S : count;
        for (uint32_t r = 0u; r < copy_rows; ++r) {
            const size_t doff = static_cast<size_t>(r) * dst_slab.row_stride;
            const size_t soff = static_cast<size_t>(r) * local_stride;
            std::memcpy(dst_slab.p[0] + doff, l0 + soff, nbytes);
            std::memcpy(dst_slab.p[1] + doff, l1 + soff, nbytes);
        }
    }
    return true;
}

// ============================================================================
// Track W-2 [W2-P1] + [W2-P3]: Guarded GF(2^16)-Decoupled Transforms &
// Scalar Row-Op Fallbacks (used only when caller passes kt == nullptr)
// ============================================================================

inline void fft_gf32_decoupled(const kernels::KernelTable* kt,
                               kernels::PlaneSlab slab,
                               uint32_t log_n,
                               uint32_t shift,
                               size_t nbytes) noexcept {
    if (kt != nullptr) {
        if (log_n >= 1u && log_n <= 16u && (shift >> 16u) == 0u) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            kt->fft_gf16(kernels::make_slab2(slab.p[0], slab.p[1], slab.row_stride),
                         log_n, s16, 0u, nbytes);
            kt->fft_gf16(kernels::make_slab2(slab.p[2], slab.p[3], slab.row_stride),
                         log_n, s16, 0u, nbytes);
        } else {
            kt->fft_gf32(slab, log_n, shift, 0u, nbytes);
        }
    } else {
        fallback_fft_slab_gf32(slab, log_n, shift, nbytes, false);
    }
}

inline void ifft_gf32_decoupled(const kernels::KernelTable* kt,
                                kernels::PlaneSlab slab,
                                uint32_t log_n,
                                uint32_t shift,
                                size_t nbytes) noexcept {
    if (kt != nullptr) {
        if (log_n >= 1u && log_n <= 16u && (shift >> 16u) == 0u) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            kt->ifft_gf16(kernels::make_slab2(slab.p[0], slab.p[1], slab.row_stride),
                          log_n, s16, 0u, nbytes);
            kt->ifft_gf16(kernels::make_slab2(slab.p[2], slab.p[3], slab.row_stride),
                          log_n, s16, 0u, nbytes);
        } else {
            kt->ifft_gf32(slab, log_n, shift, 0u, nbytes);
        }
    } else {
        fallback_fft_slab_gf32(slab, log_n, shift, nbytes, true);
    }
}

inline void fft_oop_gf32_decoupled(const kernels::KernelTable* kt,
                                   kernels::PlaneSlab dst,
                                   kernels::ConstPlaneSlab src,
                                   uint32_t copy_rows,
                                   uint32_t total_rows,
                                   uint32_t log_n,
                                   uint32_t shift,
                                   size_t nbytes,
                                   bool use_fused_oop) noexcept {
    if (use_fused_oop && kt != nullptr) {
        if (log_n >= 1u && log_n <= 16u && (shift >> 16u) == 0u) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            kt->fft_subcoset_gf16(kernels::make_slab2(dst.p[0], dst.p[1], dst.row_stride),
                                  kernels::make_const_slab2(src.p[0], src.p[1], src.row_stride),
                                  log_n, log_n, 0u, s16, 0u, nbytes);
            kt->fft_subcoset_gf16(kernels::make_slab2(dst.p[2], dst.p[3], dst.row_stride),
                                  kernels::make_const_slab2(src.p[2], src.p[3], src.row_stride),
                                  log_n, log_n, 0u, s16, 0u, nbytes);
        } else {
            kt->fft_subcoset_gf32(dst, src, log_n, log_n, 0u, shift, 0u, nbytes);
        }
        return;
    }
    for (uint32_t p = 0u; p < 4u; ++p) {
        copy_and_zero_pad_plane(dst.p[p], src.p[p], copy_rows, total_rows, dst.row_stride, nbytes);
    }
    fft_gf32_decoupled(kt, dst, log_n, shift, nbytes);
}

inline void fallback_scale_rows_gf32(kernels::PlaneSlab dst,
                                     kernels::ConstPlaneSlab src,
                                     uint32_t num_rows,
                                     const uint32_t* coeffs,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        uint8_t* d[4] = {dst.p[0] + doff, dst.p[1] + doff, dst.p[2] + doff, dst.p[3] + doff};
        const uint8_t* s[4] = {src.p[0] + soff, src.p[1] + soff, src.p[2] + soff, src.p[3] + soff};
        fallback_scale_gf32(d, s, coeffs[r], nbytes);
    }
}

inline void fallback_mul_add_rows_gf32(kernels::PlaneSlab dst,
                                       kernels::ConstPlaneSlab src,
                                       uint32_t num_rows,
                                       const uint32_t* coeffs,
                                       size_t byte_begin,
                                       size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        uint8_t* d[4] = {dst.p[0] + doff, dst.p[1] + doff, dst.p[2] + doff, dst.p[3] + doff};
        const uint8_t* s[4] = {src.p[0] + soff, src.p[1] + soff, src.p[2] + soff, src.p[3] + soff};
        fallback_mul_add_gf32(d, s, coeffs[r], nbytes);
    }
}

// Reads all 4 original inputs before storing each byte (safe for s0 == dst or any exact alias).
inline void fallback_mac4_rows_gf32(kernels::PlaneSlab dst,
                                    kernels::ConstPlaneSlab s0,
                                    kernels::ConstPlaneSlab s1,
                                    kernels::ConstPlaneSlab s2,
                                    kernels::ConstPlaneSlab s3,
                                    uint32_t num_rows,
                                    const uint32_t* c0,
                                    const uint32_t* c1,
                                    const uint32_t* c2,
                                    const uint32_t* c3,
                                    size_t byte_begin,
                                    size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint32_t k0 = c0[r];
        const uint32_t k1 = c1[r];
        const uint32_t k2 = c2[r];
        const uint32_t k3 = c3[r];
        const size_t doff = static_cast<size_t>(r) * dst.row_stride;
        const size_t off0 = static_cast<size_t>(r) * s0.row_stride;
        const size_t off1 = static_cast<size_t>(r) * s1.row_stride;
        const size_t off2 = static_cast<size_t>(r) * s2.row_stride;
        const size_t off3 = static_cast<size_t>(r) * s3.row_stride;
        for (size_t b = byte_begin; b < byte_end; ++b) {
            const uint32_t v0 = gf32_pack4(s0.p[0][off0 + b], s0.p[1][off0 + b],
                                           s0.p[2][off0 + b], s0.p[3][off0 + b]);
            const uint32_t v1 = gf32_pack4(s1.p[0][off1 + b], s1.p[1][off1 + b],
                                           s1.p[2][off1 + b], s1.p[3][off1 + b]);
            const uint32_t v2 = gf32_pack4(s2.p[0][off2 + b], s2.p[1][off2 + b],
                                           s2.p[2][off2 + b], s2.p[3][off2 + b]);
            const uint32_t v3 = gf32_pack4(s3.p[0][off3 + b], s3.p[1][off3 + b],
                                           s3.p[2][off3 + b], s3.p[3][off3 + b]);
            const uint32_t acc = gf32_mul_log_with_tables(v0, k0, tbl) ^
                                 gf32_mul_log_with_tables(v1, k1, tbl) ^
                                 gf32_mul_log_with_tables(v2, k2, tbl) ^
                                 gf32_mul_log_with_tables(v3, k3, tbl);
            dst.p[0][doff + b] = static_cast<uint8_t>(acc & 0xFFu);
            dst.p[1][doff + b] = static_cast<uint8_t>((acc >> 8u) & 0xFFu);
            dst.p[2][doff + b] = static_cast<uint8_t>((acc >> 16u) & 0xFFu);
            dst.p[3][doff + b] = static_cast<uint8_t>(acc >> 24u);
        }
    }
}

inline void dispatch_mac4_rows_gf32(const kernels::KernelTable* kt,
                                    kernels::PlaneSlab dst,
                                    kernels::ConstPlaneSlab s0,
                                    kernels::ConstPlaneSlab s1,
                                    kernels::ConstPlaneSlab s2,
                                    kernels::ConstPlaneSlab s3,
                                    uint32_t num_rows,
                                    const uint32_t* c0,
                                    const uint32_t* c1,
                                    const uint32_t* c2,
                                    const uint32_t* c3,
                                    size_t byte_begin,
                                    size_t byte_end) noexcept {
    if (kt != nullptr) {
        kt->mac4_rows_gf32(dst, s0, s1, s2, s3, num_rows, c0, c1, c2, c3, byte_begin, byte_end);
    } else {
        fallback_mac4_rows_gf32(dst, s0, s1, s2, s3, num_rows, c0, c1, c2, c3, byte_begin, byte_end);
    }
}

inline void dispatch_mac4_dual_rows_gf32(const kernels::KernelTable* kt,
                                         kernels::PlaneSlab dst,
                                         kernels::ConstPlaneSlab s0,
                                         kernels::ConstPlaneSlab s1,
                                         kernels::ConstPlaneSlab s2,
                                         kernels::ConstPlaneSlab s3,
                                         uint32_t num_rows,
                                         const uint32_t* cL0,
                                         const uint32_t* cL1,
                                         const uint32_t* cL2,
                                         const uint32_t* cL3,
                                         const uint32_t* cR0,
                                         const uint32_t* cR1,
                                         const uint32_t* cR2,
                                         const uint32_t* cR3,
                                         size_t w,
                                         size_t r_off) noexcept {
    if (kt != nullptr) {
        kt->mac4_dual_rows_gf32(dst, s0, s1, s2, s3, num_rows,
                                cL0, cL1, cL2, cL3, cR0, cR1, cR2, cR3, w, r_off);
    } else {
        fallback_mac4_rows_gf32(dst, s0, s1, s2, s3, num_rows, cL0, cL1, cL2, cL3, 0u, w);
        fallback_mac4_rows_gf32(dst, s0, s1, s2, s3, num_rows, cR0, cR1, cR2, cR3,
                                r_off, r_off + w);
    }
}

// P0-3 guardrail helper: zero interior gap [w, r_off) on every row of `slab` before IFFT.
inline void zero_dual_gap_slab4(kernels::PlaneSlab slab,
                                uint32_t num_rows,
                                size_t w,
                                size_t r_off) noexcept {
    if (w >= r_off || num_rows == 0u) {
        return;
    }
    const size_t gap = r_off - w;
    for (uint32_t p = 0u; p < 4u; ++p) {
        for (uint32_t r = 0u; r < num_rows; ++r) {
            std::memset(slab.p[p] + static_cast<size_t>(r) * slab.row_stride + w, 0, gap);
        }
    }
}

bool merge_sparse_rec_gf32(uint32_t u,
                           const SparsePayloadTree<uint32_t>& tree,
                           kernels::ConstPlaneRows weighted_rows,
                           kernels::PlaneSlab dst_slab,
                           uint32_t dst_row_cap,
                           size_t src_byte_begin,
                           size_t nbytes,
                           Workspace& scratch_ws,
                           const kernels::KernelTable* kt,
                           bool root_spectrum = false) noexcept {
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
    const uint32_t req_rows = root_spectrum ? next_pow2(count) : count;
    if (req_rows == 0u || (dst_row_cap != 0u && dst_row_cap < req_rows)) {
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
        if (root_spectrum) {
            const uint32_t M = next_pow2(count);
            const uint32_t log_m = floor_log2(M);
            for (uint32_t q = 0u; q < 4u; ++q) {
                zero_pad_plane(dst_slab.p[q], count, M, dst_slab.row_stride, nbytes);
            }
            fft_gf32_decoupled(kt, dst_slab, log_m, uint32_t{0u}, nbytes);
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
    R4SupernodeInfo<uint32_t> r4{};
    const SparseNodeMode mode = inspect_sparse_internal_node(tree, u, lo, mid, hi, lc, rc, S, r4);
    if (mode == SparseNodeMode::Invalid) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;
    const bool reuse_dst = (dst_row_cap >= S && dst_slab.row_stride == local_stride);

    if (mode == SparseNodeMode::Radix4) {
        const uint32_t Q = S >> 2u;
        const uint32_t log_q = log_s - 2u;
        const size_t q_plane_bytes = static_cast<size_t>(Q) * local_stride;
        const bool use_fused_oop = kernel_has_fused_oop_fft(kt);

        // Track W-2 [W2-P1]: Quarter-outermost 3,0,1,2 R4 merge using fused mac4_rows_gf32
        // (s0 == dst_q exact alias for q = 0..2) + GF(2^16)-decoupled transforms!
        // Peak scratch: 1.75*S with reuse_dst, 2.75*S (< 3*S) without reuse_dst.
        Workspace::Scope scope(scratch_ws);
        uint8_t* ap[4]{};
        for (uint32_t p = 0u; p < 4u; ++p) {
            ap[p] = reuse_dst ? dst_slab.p[p] : scratch_ws.alloc<uint8_t>(plane_bytes);
            if (!ap[p]) {
                return false;
            }
        }
        const kernels::PlaneSlab acc = kernels::make_slab4(ap[0], ap[1], ap[2], ap[3], local_stride);

        kernels::PlaneSlab cb[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint8_t* cp[4]{};
            for (uint32_t p = 0u; p < 4u; ++p) {
                cp[p] = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                if (!cp[p]) {
                    return false;
                }
            }
            cb[i] = kernels::make_slab4(cp[0], cp[1], cp[2], cp[3], local_stride);
        }

        // F1-A2 Spectral Supernodes: internal children with next_pow2(deg) == Q return their
        // V_{log_q} spectrum directly, eliminating the q=0 forward FFT_0(Q) while relocating
        // the single IFFT(Q) into the parent after q=0 before shifted quarters q=1..3.
        bool child_spec[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            child_spec[i] = (st.left_child[r4.c[i]] != SubproductTree<uint32_t>::kNoChild &&
                             next_pow2(r4.deg[i]) == Q);
            if (!merge_sparse_rec_gf32(r4.c[i], tree, weighted_rows, cb[i], Q,
                                       src_byte_begin, nbytes, scratch_ws, kt, child_spec[i])) {
                return false;
            }
            if (!child_spec[i]) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    zero_pad_plane(cb[i].p[p], r4.deg[i], Q, local_stride, nbytes);
                }
            }
        }

        // Quarters q = 0..2: for q = 0 reuse spectral children directly (0 FFTs when all
        // 4 children are spectral!), then IFFT spectral children back to coeffs for q = 1..3.
        {
            Workspace::Scope q_scope(scratch_ws);
            kernels::PlaneSlab tq[3]{};
            for (uint32_t i = 0u; i < 3u; ++i) {
                uint8_t* tp[4]{};
                for (uint32_t p = 0u; p < 4u; ++p) {
                    tp[p] = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                    if (!tp[p]) {
                        return false;
                    }
                }
                tq[i] = kernels::make_slab4(tp[0], tp[1], tp[2], tp[3], local_stride);
            }
            // Quarter q = 0 (shift = 0):
            {
                const kernels::PlaneSlab dst_0 = slice_slab4(acc, 0u);
                if (!child_spec[3]) {
                    fft_oop_gf32_decoupled(kt, dst_0, as_const_slab4(cb[3]), r4.deg[3], Q, log_q,
                                           uint32_t{0u}, nbytes, use_fused_oop);
                }
                for (uint32_t i = 0u; i < 3u; ++i) {
                    if (!child_spec[i]) {
                        fft_oop_gf32_decoupled(kt, tq[i], as_const_slab4(cb[i]), r4.deg[i], Q,
                                               log_q, uint32_t{0u}, nbytes, use_fused_oop);
                    }
                }
                dispatch_mac4_rows_gf32(
                    kt, dst_0,
                    as_const_slab4(child_spec[3] ? cb[3] : dst_0),
                    as_const_slab4(child_spec[0] ? cb[0] : tq[0]),
                    as_const_slab4(child_spec[1] ? cb[1] : tq[1]),
                    as_const_slab4(child_spec[2] ? cb[2] : tq[2]), Q,
                    r4.b_freq[3], r4.b_freq[0], r4.b_freq[1], r4.b_freq[2], 0u, nbytes);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (child_spec[i]) {
                        ifft_gf32_decoupled(kt, cb[i], log_q, uint32_t{0u}, nbytes);
                    }
                }
            }
            for (uint32_t q = 1u; q < 3u; ++q) {
                const uint32_t shift_q = FieldTraits<uint32_t>::omega(q * Q);
                const kernels::PlaneSlab dst_q = slice_slab4(acc, q * Q);
                fft_oop_gf32_decoupled(kt, dst_q, as_const_slab4(cb[3]), r4.deg[3], Q, log_q,
                                       shift_q, nbytes, use_fused_oop);
                for (uint32_t i = 0u; i < 3u; ++i) {
                    fft_oop_gf32_decoupled(kt, tq[i], as_const_slab4(cb[i]), r4.deg[i], Q, log_q,
                                           shift_q, nbytes, use_fused_oop);
                }
                const size_t q_off = static_cast<size_t>(q) * Q;
                dispatch_mac4_rows_gf32(
                    kt, dst_q,
                    as_const_slab4(dst_q), as_const_slab4(tq[0]), as_const_slab4(tq[1]),
                    as_const_slab4(tq[2]), Q,
                    r4.b_freq[3] + q_off, r4.b_freq[0] + q_off, r4.b_freq[1] + q_off,
                    r4.b_freq[2] + q_off, 0u, nbytes);
            }
        }

        // Quarter q = 3: transform cb[0..3] in-place after last OOP read, then mac4_rows_gf32.
        const uint32_t shift_3 = FieldTraits<uint32_t>::omega(3u * Q);
        for (uint32_t i = 0u; i < 4u; ++i) {
            fft_gf32_decoupled(kt, cb[i], log_q, shift_3, nbytes);
        }
        const kernels::PlaneSlab dst_3 = slice_slab4(acc, 3u * Q);
        const size_t q3_off = size_t{3u} * Q;
        dispatch_mac4_rows_gf32(
            kt, dst_3,
            as_const_slab4(cb[0]), as_const_slab4(cb[1]), as_const_slab4(cb[2]),
            as_const_slab4(cb[3]), Q,
            r4.b_freq[0] + q3_off, r4.b_freq[1] + q3_off, r4.b_freq[2] + q3_off,
            r4.b_freq[3] + q3_off, 0u, nbytes);

        if (!root_spectrum) {
            ifft_gf32_decoupled(kt, acc, log_s, uint32_t{0u}, nbytes);
        }

        if (!reuse_dst) {
            const uint32_t copy_rows = root_spectrum ? S : count;
            for (uint32_t p = 0u; p < 4u; ++p) {
                for (uint32_t r = 0u; r < copy_rows; ++r) {
                    std::memcpy(dst_slab.p[p] + static_cast<size_t>(r) * dst_slab.row_stride,
                                ap[p] + static_cast<size_t>(r) * local_stride, nbytes);
                }
            }
        }
        return true;
    }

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
        zero_pad_plane(lp[q], deg_l, S, local_stride, nbytes);
        zero_pad_plane(rp[q], deg_r, S, local_stride, nbytes);
    }

    fft_gf32_decoupled(kt, slab_l, log_s, uint32_t{0u}, nbytes);
    fft_gf32_decoupled(kt, slab_r, log_s, uint32_t{0u}, nbytes);

    const uint32_t* fl = tree.checked_freq(tree.freq_left_offset[u], S);
    const uint32_t* fr = tree.checked_freq(tree.freq_right_offset[u], S);
    if (fl == nullptr || fr == nullptr) {
        return false;
    }
    if (kt != nullptr) {
        kt->scale_rows_gf32(slab_l, as_const_slab4(slab_l), S, fr, 0u, nbytes);
        kt->mul_add_rows_gf32(slab_l, as_const_slab4(slab_r), S, fl, 0u, nbytes);
    } else {
        fallback_scale_rows_gf32(slab_l, as_const_slab4(slab_l), S, fr, 0u, nbytes);
        fallback_mul_add_rows_gf32(slab_l, as_const_slab4(slab_r), S, fl, 0u, nbytes);
    }

    if (!root_spectrum) {
        ifft_gf32_decoupled(kt, slab_l, log_s, uint32_t{0u}, nbytes);
    }

    if (!reuse_dst) {
        const uint32_t copy_rows = root_spectrum ? S : count;
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t r = 0u; r < copy_rows; ++r) {
                std::memcpy(dst_slab.p[q] + static_cast<size_t>(r) * dst_slab.row_stride,
                            lp[q] + static_cast<size_t>(r) * local_stride, nbytes);
            }
        }
    }
    return true;
}

// ============================================================================
// Track W-2 [W2-P3] + [W2-MT]: Horizontal Joint L+R Packed Dual-Tree GF(2^32)
// Payload Merge (Serial + Intra-Slab Parallel)
// ============================================================================

bool merge_sparse_dual_rec_gf32(uint32_t u,
                                const SparsePayloadTree<uint32_t>& left_tree,
                                const SparsePayloadTree<uint32_t>& right_tree,
                                kernels::ConstPlaneRows weighted_rows,
                                kernels::PlaneSlab dst_slab,
                                uint32_t dst_row_cap,
                                size_t w,
                                size_t r_off,
                                Workspace& scratch_ws,
                                const kernels::KernelTable* kt,
                                bool root_spectrum = false) noexcept {
    const auto& stl = left_tree.scalar_tree;
    const auto& str = right_tree.scalar_tree;
    if (u >= stl.num_nodes || u >= str.num_nodes) {
        return false;
    }
    const uint32_t lo = stl.node_begin[u];
    const uint32_t hi = stl.node_end[u];
    if (str.node_begin[u] != lo || str.node_end[u] != hi || hi <= lo || hi > stl.num_roots) {
        return false;
    }
    const uint32_t count = hi - lo;
    const uint32_t req_rows = root_spectrum ? next_pow2(count) : count;
    if (req_rows == 0u || (dst_row_cap != 0u && dst_row_cap < req_rows)) {
        return false;
    }
    const uint32_t lc = stl.left_child[u];
    const uint32_t rc = stl.right_child[u];
    if (str.left_child[u] != lc || str.right_child[u] != rc) {
        return false;
    }
    const size_t span = r_off + w;

    if (lc == SubproductTree<uint32_t>::kNoChild) {
        if (rc != SubproductTree<uint32_t>::kNoChild || count > SparsePayloadTree<uint32_t>::kMaxLeaf) {
            return false;
        }
        if (count == 1u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint8_t* sp = kernels::plane_row_ptr(weighted_rows, q, lo);
                std::memcpy(dst_slab.p[q], sp, w);
                if (w < r_off) {
                    std::memset(dst_slab.p[q] + w, 0, r_off - w);
                }
                std::memcpy(dst_slab.p[q] + r_off, sp + r_off, w);
            }
            return true;
        }
        const uint32_t* mat_l = left_tree.checked_leaf_mat(u, count);
        const uint32_t* mat_r = right_tree.checked_leaf_mat(u, count);
        if (mat_l == nullptr || mat_r == nullptr) {
            return false;
        }
        const uint8_t* src_l[4][SparsePayloadTree<uint32_t>::kMaxLeaf]{};
        const uint8_t* src_r[4][SparsePayloadTree<uint32_t>::kMaxLeaf]{};
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t k = 0u; k < count; ++k) {
                const uint8_t* rowp = kernels::plane_row_ptr(weighted_rows, q, lo + k);
                src_l[q][k] = rowp;
                src_r[q][k] = rowp + r_off;
            }
        }
        if (kt != nullptr) {
            uint8_t* dst_l[4][SparsePayloadTree<uint32_t>::kMaxLeaf]{};
            uint8_t* dst_r[4][SparsePayloadTree<uint32_t>::kMaxLeaf]{};
            for (uint32_t q = 0u; q < 4u; ++q) {
                for (uint32_t j = 0u; j + 1u < count; ++j) {
                    uint8_t* dp = dst_slab.p[q] + static_cast<size_t>(j) * dst_slab.row_stride;
                    dst_l[q][j] = dp;
                    dst_r[q][j] = dp + r_off;
                }
            }
            kt->matmul_gf32(kernels::make_plane_rows4(dst_l[0], dst_l[1], dst_l[2], dst_l[3]),
                            count - 1u,
                            kernels::make_const_plane_rows4(src_l[0], src_l[1], src_l[2], src_l[3]),
                            count, mat_l, 0u, w, false);
            kt->matmul_gf32(kernels::make_plane_rows4(dst_r[0], dst_r[1], dst_r[2], dst_r[3]),
                            count - 1u,
                            kernels::make_const_plane_rows4(src_r[0], src_r[1], src_r[2], src_r[3]),
                            count, mat_r, 0u, w, false);
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint8_t* topq = dst_slab.p[q] + static_cast<size_t>(count - 1u) * dst_slab.row_stride;
                std::memcpy(topq, src_l[q][0], w);
                std::memcpy(topq + r_off, src_r[q][0], w);
                for (uint32_t k = 1u; k < count; ++k) {
                    kt->xor_buf(topq, src_l[q][k], w);
                    kt->xor_buf(topq + r_off, src_r[q][k], w);
                }
            }
        } else {
            for (uint32_t j = 0u; j + 1u < count; ++j) {
                const size_t doff = static_cast<size_t>(j) * dst_slab.row_stride;
                uint8_t* dl[4] = {dst_slab.p[0] + doff, dst_slab.p[1] + doff,
                                  dst_slab.p[2] + doff, dst_slab.p[3] + doff};
                uint8_t* dr[4] = {dl[0] + r_off, dl[1] + r_off, dl[2] + r_off, dl[3] + r_off};
                const uint8_t* sl0[4] = {src_l[0][0], src_l[1][0], src_l[2][0], src_l[3][0]};
                const uint8_t* sr0[4] = {src_r[0][0], src_r[1][0], src_r[2][0], src_r[3][0]};
                fallback_scale_gf32(dl, sl0, mat_l[static_cast<size_t>(j) * count], w);
                fallback_scale_gf32(dr, sr0, mat_r[static_cast<size_t>(j) * count], w);
                for (uint32_t k = 1u; k < count; ++k) {
                    const uint8_t* slk[4] = {src_l[0][k], src_l[1][k], src_l[2][k], src_l[3][k]};
                    const uint8_t* srk[4] = {src_r[0][k], src_r[1][k], src_r[2][k], src_r[3][k]};
                    fallback_mul_add_gf32(dl, slk, mat_l[static_cast<size_t>(j) * count + k], w);
                    fallback_mul_add_gf32(dr, srk, mat_r[static_cast<size_t>(j) * count + k], w);
                }
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint8_t* topq = dst_slab.p[q] + static_cast<size_t>(count - 1u) * dst_slab.row_stride;
                std::memcpy(topq, src_l[q][0], w);
                std::memcpy(topq + r_off, src_r[q][0], w);
                for (uint32_t k = 1u; k < count; ++k) {
                    for (size_t b = 0u; b < w; ++b) {
                        topq[b] ^= src_l[q][k][b];
                        topq[r_off + b] ^= src_r[q][k][b];
                    }
                }
            }
        }
        zero_dual_gap_slab4(dst_slab, count, w, r_off);
        if (root_spectrum) {
            const uint32_t M = next_pow2(count);
            const uint32_t log_m = floor_log2(M);
            for (uint32_t q = 0u; q < 4u; ++q) {
                zero_pad_plane(dst_slab.p[q], count, M, dst_slab.row_stride, span);
            }
            fft_gf32_decoupled(kt, dst_slab, log_m, uint32_t{0u}, span);
        }
        return true;
    }

    if (rc == SubproductTree<uint32_t>::kNoChild || lc >= stl.num_nodes || rc >= stl.num_nodes ||
        lc == rc) {
        return false;
    }
    const uint32_t mid = stl.node_end[lc];
    if (stl.node_begin[lc] != lo || stl.node_begin[rc] != mid || stl.node_end[rc] != hi ||
        str.node_begin[lc] != lo || str.node_end[lc] != mid ||
        str.node_begin[rc] != mid || str.node_end[rc] != hi ||
        !(lo < mid && mid < hi) || mid != lo + (count >> 1u)) {
        return false;
    }
    if (!left_tree.node_fft_size || !left_tree.freq_left_offset || !left_tree.freq_right_offset ||
        !left_tree.freq_pool || !right_tree.node_fft_size || !right_tree.freq_left_offset ||
        !right_tree.freq_right_offset || !right_tree.freq_pool) {
        return false;
    }
    const uint32_t S = left_tree.node_fft_size[u];
    if (S != right_tree.node_fft_size[u] || S < 2u || S > FieldTraits<uint32_t>::kMaxFftSize ||
        S != next_pow2(count)) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);
    const size_t local_stride = align_up(span, kWorkspaceAlignment);
    if (local_stride == 0u || static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    R4SupernodeInfo<uint32_t> r4_l{};
    R4SupernodeInfo<uint32_t> r4_r{};
    const SparseNodeMode mode_l = inspect_sparse_internal_node(left_tree, u, lo, mid, hi, lc, rc, S, r4_l);
    const SparseNodeMode mode_r = inspect_sparse_internal_node(right_tree, u, lo, mid, hi, lc, rc, S, r4_r);
    if (mode_l == SparseNodeMode::Invalid || mode_l != mode_r) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;
    const bool reuse_dst = (dst_row_cap >= S && dst_slab.row_stride == local_stride);

    if (mode_l == SparseNodeMode::Radix4) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (r4_l.c[i] != r4_r.c[i] || r4_l.deg[i] != r4_r.deg[i]) {
                return false;
            }
        }
        const uint32_t Q = S >> 2u;
        const uint32_t log_q = log_s - 2u;
        const size_t q_plane_bytes = static_cast<size_t>(Q) * local_stride;
        const bool use_fused_oop = kernel_has_fused_oop_fft(kt);

        Workspace::Scope scope(scratch_ws);
        uint8_t* ap[4]{};
        for (uint32_t p = 0u; p < 4u; ++p) {
            ap[p] = reuse_dst ? dst_slab.p[p] : scratch_ws.alloc<uint8_t>(plane_bytes);
            if (!ap[p]) {
                return false;
            }
        }
        const kernels::PlaneSlab acc = kernels::make_slab4(ap[0], ap[1], ap[2], ap[3], local_stride);

        kernels::PlaneSlab cb[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint8_t* cp[4]{};
            for (uint32_t p = 0u; p < 4u; ++p) {
                cp[p] = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                if (!cp[p]) {
                    return false;
                }
            }
            cb[i] = kernels::make_slab4(cp[0], cp[1], cp[2], cp[3], local_stride);
        }

        bool child_spec[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            child_spec[i] = (stl.left_child[r4_l.c[i]] != SubproductTree<uint32_t>::kNoChild &&
                             next_pow2(r4_l.deg[i]) == Q);
            if (!merge_sparse_dual_rec_gf32(r4_l.c[i], left_tree, right_tree, weighted_rows,
                                            cb[i], Q, w, r_off, scratch_ws, kt, child_spec[i])) {
                return false;
            }
            if (!child_spec[i]) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    zero_pad_plane(cb[i].p[p], r4_l.deg[i], Q, local_stride, span);
                }
            }
        }

        {
            Workspace::Scope q_scope(scratch_ws);
            kernels::PlaneSlab tq[3]{};
            for (uint32_t i = 0u; i < 3u; ++i) {
                uint8_t* tp[4]{};
                for (uint32_t p = 0u; p < 4u; ++p) {
                    tp[p] = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                    if (!tp[p]) {
                        return false;
                    }
                }
                tq[i] = kernels::make_slab4(tp[0], tp[1], tp[2], tp[3], local_stride);
            }
            // Quarter q = 0 (shift = 0): reuse spectral children directly.
            {
                const kernels::PlaneSlab dst_0 = slice_slab4(acc, 0u);
                if (!child_spec[3]) {
                    fft_oop_gf32_decoupled(kt, dst_0, as_const_slab4(cb[3]), r4_l.deg[3], Q, log_q,
                                           uint32_t{0u}, span, use_fused_oop);
                } else {
                    // P0-3 MANDATORY GUARDRAIL: dst_0 was not initialized by an OOP FFT;
                    // explicitly zero interior gap [w, r_off) before mac4_dual!
                    zero_dual_gap_slab4(dst_0, Q, w, r_off);
                }
                for (uint32_t i = 0u; i < 3u; ++i) {
                    if (!child_spec[i]) {
                        fft_oop_gf32_decoupled(kt, tq[i], as_const_slab4(cb[i]), r4_l.deg[i], Q,
                                               log_q, uint32_t{0u}, span, use_fused_oop);
                    }
                }
                dispatch_mac4_dual_rows_gf32(
                    kt, dst_0,
                    as_const_slab4(child_spec[3] ? cb[3] : dst_0),
                    as_const_slab4(child_spec[0] ? cb[0] : tq[0]),
                    as_const_slab4(child_spec[1] ? cb[1] : tq[1]),
                    as_const_slab4(child_spec[2] ? cb[2] : tq[2]), Q,
                    r4_l.b_freq[3], r4_l.b_freq[0], r4_l.b_freq[1], r4_l.b_freq[2],
                    r4_r.b_freq[3], r4_r.b_freq[0], r4_r.b_freq[1], r4_r.b_freq[2],
                    w, r_off);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (child_spec[i]) {
                        ifft_gf32_decoupled(kt, cb[i], log_q, uint32_t{0u}, span);
                    }
                }
            }
            for (uint32_t q = 1u; q < 3u; ++q) {
                const uint32_t shift_q = FieldTraits<uint32_t>::omega(q * Q);
                const kernels::PlaneSlab dst_q = slice_slab4(acc, q * Q);
                fft_oop_gf32_decoupled(kt, dst_q, as_const_slab4(cb[3]), r4_l.deg[3], Q, log_q,
                                       shift_q, span, use_fused_oop);
                for (uint32_t i = 0u; i < 3u; ++i) {
                    fft_oop_gf32_decoupled(kt, tq[i], as_const_slab4(cb[i]), r4_l.deg[i], Q, log_q,
                                           shift_q, span, use_fused_oop);
                }
                const size_t q_off = static_cast<size_t>(q) * Q;
                dispatch_mac4_dual_rows_gf32(
                    kt, dst_q,
                    as_const_slab4(dst_q), as_const_slab4(tq[0]), as_const_slab4(tq[1]),
                    as_const_slab4(tq[2]), Q,
                    r4_l.b_freq[3] + q_off, r4_l.b_freq[0] + q_off, r4_l.b_freq[1] + q_off,
                    r4_l.b_freq[2] + q_off,
                    r4_r.b_freq[3] + q_off, r4_r.b_freq[0] + q_off, r4_r.b_freq[1] + q_off,
                    r4_r.b_freq[2] + q_off,
                    w, r_off);
            }
        }

        const uint32_t shift_3 = FieldTraits<uint32_t>::omega(3u * Q);
        for (uint32_t i = 0u; i < 4u; ++i) {
            fft_gf32_decoupled(kt, cb[i], log_q, shift_3, span);
        }
        const kernels::PlaneSlab dst_3 = slice_slab4(acc, 3u * Q);
        // P0-3 MANDATORY GUARDRAIL: dst_3 was never initialized by an OOP FFT; explicitly zero
        // interior gap [w, r_off) on every row before IFFT(acc, span)!
        zero_dual_gap_slab4(dst_3, Q, w, r_off);
        const size_t q3_off = size_t{3u} * Q;
        dispatch_mac4_dual_rows_gf32(
            kt, dst_3,
            as_const_slab4(cb[0]), as_const_slab4(cb[1]), as_const_slab4(cb[2]),
            as_const_slab4(cb[3]), Q,
            r4_l.b_freq[0] + q3_off, r4_l.b_freq[1] + q3_off, r4_l.b_freq[2] + q3_off,
            r4_l.b_freq[3] + q3_off,
            r4_r.b_freq[0] + q3_off, r4_r.b_freq[1] + q3_off, r4_r.b_freq[2] + q3_off,
            r4_r.b_freq[3] + q3_off,
            w, r_off);

        if (!root_spectrum) {
            ifft_gf32_decoupled(kt, acc, log_s, uint32_t{0u}, span);
        }

        if (!reuse_dst) {
            const uint32_t copy_rows = root_spectrum ? S : count;
            for (uint32_t p = 0u; p < 4u; ++p) {
                for (uint32_t r = 0u; r < copy_rows; ++r) {
                    std::memcpy(dst_slab.p[p] + static_cast<size_t>(r) * dst_slab.row_stride,
                                ap[p] + static_cast<size_t>(r) * local_stride, span);
                }
            }
        }
        return true;
    }

    // Binary dual node.
    const uint32_t deg_l = mid - lo;
    const uint32_t deg_r = hi - mid;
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

    if (!merge_sparse_dual_rec_gf32(lc, left_tree, right_tree, weighted_rows, slab_l, S, w, r_off,
                                    scratch_ws, kt) ||
        !merge_sparse_dual_rec_gf32(rc, left_tree, right_tree, weighted_rows, slab_r, S, w, r_off,
                                    scratch_ws, kt)) {
        return false;
    }

    for (uint32_t q = 0u; q < 4u; ++q) {
        zero_pad_plane(lp[q], deg_l, S, local_stride, span);
        zero_pad_plane(rp[q], deg_r, S, local_stride, span);
    }

    fft_gf32_decoupled(kt, slab_l, log_s, uint32_t{0u}, span);
    fft_gf32_decoupled(kt, slab_r, log_s, uint32_t{0u}, span);

    const uint32_t* fl_l = left_tree.checked_freq(left_tree.freq_left_offset[u], S);
    const uint32_t* fr_l = left_tree.checked_freq(left_tree.freq_right_offset[u], S);
    const uint32_t* fl_r = right_tree.checked_freq(right_tree.freq_left_offset[u], S);
    const uint32_t* fr_r = right_tree.checked_freq(right_tree.freq_right_offset[u], S);
    if (!fl_l || !fr_l || !fl_r || !fr_r) {
        return false;
    }
    if (kt != nullptr) {
        kt->scale_rows_gf32(slab_l, as_const_slab4(slab_l), S, fr_l, 0u, w);
        kt->mul_add_rows_gf32(slab_l, as_const_slab4(slab_r), S, fl_l, 0u, w);
        kt->scale_rows_gf32(slab_l, as_const_slab4(slab_l), S, fr_r, r_off, span);
        kt->mul_add_rows_gf32(slab_l, as_const_slab4(slab_r), S, fl_r, r_off, span);
    } else {
        fallback_scale_rows_gf32(slab_l, as_const_slab4(slab_l), S, fr_l, 0u, w);
        fallback_mul_add_rows_gf32(slab_l, as_const_slab4(slab_r), S, fl_l, 0u, w);
        fallback_scale_rows_gf32(slab_l, as_const_slab4(slab_l), S, fr_r, r_off, span);
        fallback_mul_add_rows_gf32(slab_l, as_const_slab4(slab_r), S, fl_r, r_off, span);
    }

    if (!root_spectrum) {
        ifft_gf32_decoupled(kt, slab_l, log_s, uint32_t{0u}, span);
    }

    if (!reuse_dst) {
        const uint32_t copy_rows = root_spectrum ? S : count;
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t r = 0u; r < copy_rows; ++r) {
                std::memcpy(dst_slab.p[q] + static_cast<size_t>(r) * dst_slab.row_stride,
                            lp[q] + static_cast<size_t>(r) * local_stride, span);
            }
        }
    }
    return true;
}

bool validate_const_plane_rows_impl(kernels::ConstPlaneRows rows,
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

bool validate_dual_merge_args(const SparsePayloadTree<uint32_t>& left_tree,
                              const SparsePayloadTree<uint32_t>& right_tree,
                              kernels::ConstPlaneRows weighted_rows,
                              kernels::PlaneSlab out_N_slab,
                              size_t w,
                              size_t r_off,
                              uint32_t dst_row_cap,
                              bool& out_empty,
                              bool root_spectrum = false) noexcept {
    out_empty = false;
    if (w == 0u) {
        out_empty = true;
        return true;
    }
    // P1-2: Guard w <= r_off and r_off + w overflow BEFORE computing span!
    if (w > r_off || r_off > std::numeric_limits<size_t>::max() - w) {
        return false;
    }
    const size_t span = r_off + w;
    if (!left_tree.valid() || !right_tree.valid() ||
        left_tree.scalar_tree.num_roots != right_tree.scalar_tree.num_roots ||
        left_tree.scalar_tree.num_nodes != right_tree.scalar_tree.num_nodes) {
        return false;
    }
    const uint32_t k_s = left_tree.scalar_tree.num_roots;
    if (k_s == 0u) {
        out_empty = true;
        return true;
    }
    const uint32_t req_rows = root_spectrum ? next_pow2(k_s) : k_s;
    if (req_rows == 0u || (dst_row_cap != 0u && dst_row_cap < req_rows)) {
        return false;
    }
    if (!out_N_slab.p[0] || !out_N_slab.p[1] || !out_N_slab.p[2] || !out_N_slab.p[3] ||
        out_N_slab.row_stride < span ||
        !validate_const_plane_rows_impl(weighted_rows, 4u, k_s, span)) {
        return false;
    }
    return true;
}

// Intra-slab parallel Dual L+R GF(2^32) payload merge (Track W-2 [W2-MT]):
//   - P0-3: Explicitly zeroes interior gap [w, r_off) on every dst_3 row (Phase A2 & B2).
//   - P0-4: Explicitly guards `log_q <= 16u` in Phase A2 and `log_s <= 16u` in Phase C
//           before dispatching kt->ifft_gf16 (falling back to 4-plane kt->ifft_gf32 when > 16).
//   - P1-2: Validates w <= r_off and overflow-checked r_off + w <= stride.
//   - P1-4: Runs strictly inline when eff_threads <= 1 or !parallel_for.enabled(); uses
//           task-indexed sub-workspaces (immune to worker_id >= eff_threads).
bool merge_sparse_dual_payload_slab_par_gf32_impl(const SparsePayloadTree<uint32_t>& left_tree,
                                                  const SparsePayloadTree<uint32_t>& right_tree,
                                                  kernels::ConstPlaneRows weighted_rows,
                                                  kernels::PlaneSlab out_N_slab,
                                                  size_t w,
                                                  size_t r_off,
                                                  Workspace& scratch_ws,
                                                  const kernels::KernelTable* kt,
                                                  uint32_t dst_row_cap,
                                                  ParallelForFn parallel_for,
                                                  uint32_t eff_threads,
                                                  bool root_spectrum = false) noexcept {
    bool is_empty = false;
    if (!validate_dual_merge_args(left_tree, right_tree, weighted_rows, out_N_slab,
                                  w, r_off, dst_row_cap, is_empty, root_spectrum)) {
        return false;
    }
    if (is_empty) {
        return true;
    }

    const uint32_t eff = (eff_threads <= 1u || !parallel_for.enabled())
                             ? 1u
                             : std::min<uint32_t>(eff_threads, parallel_for.num_threads);
    const uint32_t k_s = left_tree.scalar_tree.num_roots;

    // P1-4: Strictly inline when eff <= 1 or small tree without R4 root.
    if (eff <= 1u || k_s < kSparseMinR4Size) {
        return merge_sparse_dual_rec_gf32(0u, left_tree, right_tree, weighted_rows, out_N_slab,
                                          dst_row_cap, w, r_off, scratch_ws, kt, root_spectrum);
    }

    const auto& stl = left_tree.scalar_tree;
    const auto& str = right_tree.scalar_tree;
    const uint32_t lc = stl.left_child[0];
    const uint32_t rc = stl.right_child[0];
    if ((lc == SubproductTree<uint32_t>::kNoChild) != (rc == SubproductTree<uint32_t>::kNoChild)) {
        return false;
    }
    if (lc == SubproductTree<uint32_t>::kNoChild ||
        !left_tree.node_fft_size || !right_tree.node_fft_size) {
        return merge_sparse_dual_rec_gf32(0u, left_tree, right_tree, weighted_rows, out_N_slab,
                                          dst_row_cap, w, r_off, scratch_ws, kt, root_spectrum);
    }
    if (lc >= stl.num_nodes || rc >= stl.num_nodes || lc == rc || lc == 0u || rc == 0u ||
        str.left_child[0] != lc || str.right_child[0] != rc) {
        return false;
    }
    const uint32_t mid = stl.node_end[lc];
    if (stl.node_begin[lc] != 0u || stl.node_begin[rc] != mid || stl.node_end[rc] != k_s ||
        str.node_begin[lc] != 0u || str.node_end[lc] != mid ||
        str.node_begin[rc] != mid || str.node_end[rc] != k_s ||
        !(0u < mid && mid < k_s)) {
        return false;
    }
    const uint32_t S = left_tree.node_fft_size[0];
    if (S != right_tree.node_fft_size[0] || S < kSparseMinR4Size || S != next_pow2(k_s) ||
        mid != (k_s >> 1u)) {
        return merge_sparse_dual_rec_gf32(0u, left_tree, right_tree, weighted_rows, out_N_slab,
                                          dst_row_cap, w, r_off, scratch_ws, kt, root_spectrum);
    }

    R4SupernodeInfo<uint32_t> r4_l{};
    R4SupernodeInfo<uint32_t> r4_r{};
    const SparseNodeMode mode_l = inspect_sparse_internal_node(left_tree, 0u, 0u, mid, k_s, lc, rc, S, r4_l);
    const SparseNodeMode mode_r = inspect_sparse_internal_node(right_tree, 0u, 0u, mid, k_s, lc, rc, S, r4_r);
    if (mode_l == SparseNodeMode::Invalid || mode_l != mode_r) {
        return false;
    }
    if (mode_l != SparseNodeMode::Radix4) {
        return merge_sparse_dual_rec_gf32(0u, left_tree, right_tree, weighted_rows, out_N_slab,
                                          dst_row_cap, w, r_off, scratch_ws, kt, root_spectrum);
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (r4_l.c[i] != r4_r.c[i] || r4_l.deg[i] != r4_r.deg[i]) {
            return false;
        }
    }

    const size_t span = r_off + w;
    const size_t local_stride = align_up(span, kWorkspaceAlignment);
    if (local_stride == 0u || static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    const uint32_t log_s = floor_log2(S);
    const uint32_t Q = S >> 2u;
    const uint32_t log_q = log_s - 2u;
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;
    const size_t q_plane_bytes = static_cast<size_t>(Q) * local_stride;
    const bool reuse_dst = (dst_row_cap >= S && out_N_slab.row_stride == local_stride);
    const bool use_fused_oop = kernel_has_fused_oop_fft(kt);

    // Ensure scalar/table singletons are initialized before worker dispatch.
    if (kt == nullptr) {
        (void)gf16_log_exp_tables();
    }

    Workspace::Scope root_scope(scratch_ws);
    uint8_t* ap[4]{};
    for (uint32_t p = 0u; p < 4u; ++p) {
        ap[p] = reuse_dst ? out_N_slab.p[p] : scratch_ws.alloc<uint8_t>(plane_bytes);
        if (!ap[p]) {
            return false;
        }
    }
    const kernels::PlaneSlab acc = kernels::make_slab4(ap[0], ap[1], ap[2], ap[3], local_stride);

    kernels::PlaneSlab cb[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint8_t* cp[4]{};
        for (uint32_t p = 0u; p < 4u; ++p) {
            cp[p] = scratch_ws.alloc<uint8_t>(q_plane_bytes);
            if (!cp[p]) {
                return false;
            }
        }
        cb[i] = kernels::make_slab4(cp[0], cp[1], cp[2], cp[3], local_stride);
    }

    // Check if all 4 grandchildren are ALSO nested R4 supernodes (16 great-grandchildren).
    bool nested_r4 = (eff >= 4u && Q >= kSparseMinR4Size);
    R4SupernodeInfo<uint32_t> gc_r4_l[4]{};
    R4SupernodeInfo<uint32_t> gc_r4_r[4]{};
    if (nested_r4) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t gc = r4_l.c[i];
            const uint32_t g_lo = stl.node_begin[gc];
            const uint32_t g_hi = stl.node_end[gc];
            const uint32_t g_lc = stl.left_child[gc];
            const uint32_t g_rc = stl.right_child[gc];
            if ((g_lc == SubproductTree<uint32_t>::kNoChild) !=
                (g_rc == SubproductTree<uint32_t>::kNoChild)) {
                return false;
            }
            if (g_lc == SubproductTree<uint32_t>::kNoChild) {
                if (str.left_child[gc] != SubproductTree<uint32_t>::kNoChild ||
                    str.right_child[gc] != SubproductTree<uint32_t>::kNoChild) {
                    return false;
                }
                nested_r4 = false;
                break;
            }
            if (g_lc >= stl.num_nodes || g_rc >= stl.num_nodes || g_lc == g_rc ||
                g_lc == gc || g_rc == gc ||
                str.left_child[gc] != g_lc || str.right_child[gc] != g_rc) {
                return false;
            }
            const uint32_t g_mid = stl.node_end[g_lc];
            if (stl.node_begin[g_lc] != g_lo || stl.node_begin[g_rc] != g_mid ||
                stl.node_end[g_rc] != g_hi ||
                str.node_begin[g_lc] != g_lo || str.node_end[g_lc] != g_mid ||
                str.node_begin[g_rc] != g_mid || str.node_end[g_rc] != g_hi ||
                !(g_lo < g_mid && g_mid < g_hi) ||
                g_mid != g_lo + ((g_hi - g_lo) >> 1u)) {
                return false;
            }
            if (left_tree.node_fft_size[gc] != Q || right_tree.node_fft_size[gc] != Q) {
                nested_r4 = false;
                break;
            }
            const SparseNodeMode ml = inspect_sparse_internal_node(
                left_tree, gc, g_lo, g_mid, g_hi, g_lc, g_rc, Q, gc_r4_l[i]);
            const SparseNodeMode mr = inspect_sparse_internal_node(
                right_tree, gc, g_lo, g_mid, g_hi, g_lc, g_rc, Q, gc_r4_r[i]);
            if (ml == SparseNodeMode::Invalid || mr == SparseNodeMode::Invalid || ml != mr) {
                return false;
            }
            if (ml != SparseNodeMode::Radix4) {
                nested_r4 = false;
                break;
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (gc_r4_l[i].c[j] != gc_r4_r[i].c[j] || gc_r4_l[i].deg[j] != gc_r4_r[i].deg[j]) {
                    return false;
                }
            }
        }
    }

    // ---- Phase A: Compute cb[0..3] (16-way nested R4 -> 4-way -> 2-way -> serial) ----
    // F1-A2 Spectral Supernodes: cb_spec[i] == true means cb[i] holds V_{log_q} spectrum directly
    // (eliminating Phase B1 q=0 forward FFT_0(Q) while running IFFT(Q) in Phase B1 before q=1..2).
    bool cb_spec[4]{};
    bool phase_a_done = false;
    if (nested_r4) {
        const uint32_t Q2 = Q >> 2u;
        const uint32_t log_q2 = log_q - 2u;
        const size_t q2_plane_bytes = static_cast<size_t>(Q2) * local_stride;
        // Reuse-dst dual merge inside Q2-row great-grandchild needs <= 2*Q2*4*local_stride + 1024 B.
        const size_t per_gg_ws =
            align_up(static_cast<size_t>(2u) * 4u * q2_plane_bytes + 1024u, kWorkspaceAlignment);
        const size_t gg_bufs_bytes = size_t{16u} * 4u * align_up(q2_plane_bytes, kWorkspaceAlignment);
        const size_t a2_tq_bytes = size_t{12u} * 4u * align_up(q2_plane_bytes, kWorkspaceAlignment);
        const size_t rem_now = scratch_ws.remaining();

        // Pick largest wave size (16, 8, or 4) that fits in remaining scratch alongside gg_bufs
        // (overflow-safe subtraction/division on ILP32 and LP64).
        uint32_t gg_wave = 0u;
        const size_t min_base = sat_add(gg_bufs_bytes, 2048u);
        if (rem_now >= min_base && per_gg_ws > 0u) {
            const size_t avail = rem_now - min_base;
            if (avail >= a2_tq_bytes) {
                const size_t max_tasks = avail / per_gg_ws;
                if (max_tasks >= 16u) {
                    gg_wave = 16u;
                } else if (max_tasks >= 8u) {
                    gg_wave = 8u;
                } else if (max_tasks >= 4u) {
                    gg_wave = 4u;
                }
            }
        }

        if (gg_wave > 0u) {
            Workspace::Scope phase_a_scope(scratch_ws);
            kernels::PlaneSlab gg_buf[16]{};
            bool alloc_ok = true;
            for (uint32_t t = 0u; t < 16u; ++t) {
                uint8_t* gp[4]{};
                for (uint32_t p = 0u; p < 4u; ++p) {
                    gp[p] = scratch_ws.alloc<uint8_t>(q2_plane_bytes);
                    if (!gp[p]) {
                        alloc_ok = false;
                        break;
                    }
                }
                if (!alloc_ok) {
                    break;
                }
                gg_buf[t] = kernels::make_slab4(gp[0], gp[1], gp[2], gp[3], local_stride);
            }

            if (alloc_ok) {
                bool gg_spec[16]{};
                bool any_gg_spec = false;
                bool any_gg_non_spec = false;
                for (uint32_t t = 0u; t < 16u; ++t) {
                    const uint32_t i = t >> 2u;
                    const uint32_t j = t & 3u;
                    gg_spec[t] = (stl.left_child[gc_r4_l[i].c[j]] != SubproductTree<uint32_t>::kNoChild &&
                                  next_pow2(gc_r4_l[i].deg[j]) == Q2);
                    any_gg_spec |= gg_spec[t];
                    any_gg_non_spec |= !gg_spec[t];
                }

                // Phase A1: Build 16 great-grandchild slabs in waves of `gg_wave` (task-indexed WS!).
                bool a1_ok = true;
                {
                    Workspace::Scope a1_ws_scope(scratch_ws);
                    uint8_t* task_ws_buf[16]{};
                    for (uint32_t s = 0u; s < gg_wave; ++s) {
                        task_ws_buf[s] = static_cast<uint8_t*>(
                            scratch_ws.alloc_bytes(per_gg_ws, kWorkspaceAlignment));
                        if (!task_ws_buf[s]) {
                            a1_ok = false;
                            break;
                        }
                    }
                    if (a1_ok) {
                        for (uint32_t base = 0u; base < 16u; base += gg_wave) {
                            uint8_t wave_ok[16]{};
                            parallel_for.run(static_cast<size_t>(gg_wave), [&](size_t b, size_t e) noexcept {
                                for (size_t s = b; s < e; ++s) {
                                    const uint32_t t = base + static_cast<uint32_t>(s);
                                    const uint32_t i = t >> 2u;
                                    const uint32_t j = t & 3u;
                                    Workspace sub_ws = Workspace::from_external(
                                        task_ws_buf[s], per_gg_ws);
                                    if (!merge_sparse_dual_rec_gf32(
                                            gc_r4_l[i].c[j], left_tree, right_tree, weighted_rows,
                                            gg_buf[t], Q2, w, r_off, sub_ws, kt, gg_spec[t])) {
                                        wave_ok[s] = 0u;
                                        continue;
                                    }
                                    if (!gg_spec[t]) {
                                        for (uint32_t p = 0u; p < 4u; ++p) {
                                            zero_pad_plane(gg_buf[t].p[p], gc_r4_l[i].deg[j], Q2,
                                                           local_stride, span);
                                        }
                                    }
                                    wave_ok[s] = 1u;
                                }
                            });
                            for (uint32_t s = 0u; s < gg_wave; ++s) {
                                if (wave_ok[s] == 0u) {
                                    a1_ok = false;
                                    break;
                                }
                            }
                            if (!a1_ok) {
                                break;
                            }
                        }
                    }
                }

                if (a1_ok) {
                    // Phase A2a: Quarters q = 0..2 across all 4 grandchildren (F1-A2 skips q=0 FFTs
                    // on spectral great-grandchildren!).
                    bool a2_alloc_ok = true;
                    {
                        Workspace::Scope a2_tq_scope(scratch_ws);
                        kernels::PlaneSlab tq[4][3]{};
                        for (uint32_t i = 0u; i < 4u && a2_alloc_ok; ++i) {
                            for (uint32_t c = 0u; c < 3u && a2_alloc_ok; ++c) {
                                uint8_t* tp[4]{};
                                for (uint32_t p = 0u; p < 4u; ++p) {
                                    tp[p] = scratch_ws.alloc<uint8_t>(q2_plane_bytes);
                                    if (!tp[p]) {
                                        a2_alloc_ok = false;
                                        break;
                                    }
                                }
                                if (a2_alloc_ok) {
                                    tq[i][c] = kernels::make_slab4(tp[0], tp[1], tp[2], tp[3],
                                                                   local_stride);
                                }
                            }
                        }
                        if (a2_alloc_ok) {
                            // Quarter q = 0: OOP FFT only on non-spectral gg_buf[t].
                            if (any_gg_non_spec) {
                                parallel_for.run(size_t{16u}, [&](size_t b, size_t e) noexcept {
                                    for (size_t t = b; t < e; ++t) {
                                        if (gg_spec[t]) {
                                            continue;
                                        }
                                        const uint32_t i = static_cast<uint32_t>(t >> 2u);
                                        const uint32_t c = static_cast<uint32_t>(t & 3u);
                                        const kernels::PlaneSlab dst =
                                            (c == 3u) ? slice_slab4(cb[i], 0u) : tq[i][c];
                                        fft_oop_gf32_decoupled(
                                            kt, dst, as_const_slab4(gg_buf[t]),
                                            gc_r4_l[i].deg[c], Q2, log_q2, uint32_t{0u}, span,
                                            use_fused_oop);
                                    }
                                });
                            }
                            parallel_for.run(size_t{4u}, [&](size_t b, size_t e) noexcept {
                                for (size_t i = b; i < e; ++i) {
                                    const kernels::PlaneSlab dst_0 = slice_slab4(cb[i], 0u);
                                    const uint32_t base_t = static_cast<uint32_t>(i * 4u);
                                    if (gg_spec[base_t + 3u]) {
                                        // P0-3 MANDATORY GUARDRAIL: dst_0 not OOP-written; zero gap!
                                        zero_dual_gap_slab4(dst_0, Q2, w, r_off);
                                    }
                                    dispatch_mac4_dual_rows_gf32(
                                        kt, dst_0,
                                        as_const_slab4(gg_spec[base_t + 3u] ? gg_buf[base_t + 3u] : dst_0),
                                        as_const_slab4(gg_spec[base_t + 0u] ? gg_buf[base_t + 0u] : tq[i][0]),
                                        as_const_slab4(gg_spec[base_t + 1u] ? gg_buf[base_t + 1u] : tq[i][1]),
                                        as_const_slab4(gg_spec[base_t + 2u] ? gg_buf[base_t + 2u] : tq[i][2]),
                                        Q2,
                                        gc_r4_l[i].b_freq[3], gc_r4_l[i].b_freq[0],
                                        gc_r4_l[i].b_freq[1], gc_r4_l[i].b_freq[2],
                                        gc_r4_r[i].b_freq[3], gc_r4_r[i].b_freq[0],
                                        gc_r4_r[i].b_freq[1], gc_r4_r[i].b_freq[2],
                                        w, r_off);
                                }
                            });
                            if (any_gg_spec) {
                                parallel_for.run(size_t{16u}, [&](size_t b, size_t e) noexcept {
                                    for (size_t t = b; t < e; ++t) {
                                        if (gg_spec[t]) {
                                            ifft_gf32_decoupled(kt, gg_buf[t], log_q2, uint32_t{0u},
                                                                span);
                                        }
                                    }
                                });
                            }
                            for (uint32_t q = 1u; q < 3u; ++q) {
                                const uint32_t shift_q = FieldTraits<uint32_t>::omega(q * Q2);
                                parallel_for.run(size_t{16u}, [&](size_t b, size_t e) noexcept {
                                    for (size_t t = b; t < e; ++t) {
                                        const uint32_t i = static_cast<uint32_t>(t >> 2u);
                                        const uint32_t c = static_cast<uint32_t>(t & 3u);
                                        const kernels::PlaneSlab dst =
                                            (c == 3u) ? slice_slab4(cb[i], q * Q2) : tq[i][c];
                                        fft_oop_gf32_decoupled(
                                            kt, dst, as_const_slab4(gg_buf[i * 4u + c]),
                                            gc_r4_l[i].deg[c], Q2, log_q2, shift_q, span,
                                            use_fused_oop);
                                    }
                                });
                                const size_t q_off = static_cast<size_t>(q) * Q2;
                                parallel_for.run(size_t{4u}, [&](size_t b, size_t e) noexcept {
                                    for (size_t i = b; i < e; ++i) {
                                        const kernels::PlaneSlab dst_q = slice_slab4(cb[i], q * Q2);
                                        dispatch_mac4_dual_rows_gf32(
                                            kt, dst_q,
                                            as_const_slab4(dst_q), as_const_slab4(tq[i][0]),
                                            as_const_slab4(tq[i][1]), as_const_slab4(tq[i][2]), Q2,
                                            gc_r4_l[i].b_freq[3] + q_off,
                                            gc_r4_l[i].b_freq[0] + q_off,
                                            gc_r4_l[i].b_freq[1] + q_off,
                                            gc_r4_l[i].b_freq[2] + q_off,
                                            gc_r4_r[i].b_freq[3] + q_off,
                                            gc_r4_r[i].b_freq[0] + q_off,
                                            gc_r4_r[i].b_freq[1] + q_off,
                                            gc_r4_r[i].b_freq[2] + q_off,
                                            w, r_off);
                                    }
                                });
                            }
                        }
                    }

                    if (a2_alloc_ok) {
                        // Phase A2b: Quarter q = 3 (16 parallel in-place FFTs, then 4 P0-3 + MACs).
                        const uint32_t shift_3 = FieldTraits<uint32_t>::omega(3u * Q2);
                        parallel_for.run(size_t{16u}, [&](size_t b, size_t e) noexcept {
                            for (size_t t = b; t < e; ++t) {
                                fft_gf32_decoupled(kt, gg_buf[t], log_q2, shift_3, span);
                            }
                        });
                        const size_t q3_off = size_t{3u} * Q2;
                        parallel_for.run(size_t{4u}, [&](size_t b, size_t e) noexcept {
                            for (size_t i = b; i < e; ++i) {
                                const kernels::PlaneSlab dst_3 = slice_slab4(cb[i], 3u * Q2);
                                // P0-3 MANDATORY GUARDRAIL: zero interior gap [w, r_off) before IFFT!
                                zero_dual_gap_slab4(dst_3, Q2, w, r_off);
                                dispatch_mac4_dual_rows_gf32(
                                    kt, dst_3,
                                    as_const_slab4(gg_buf[i * 4u + 0u]),
                                    as_const_slab4(gg_buf[i * 4u + 1u]),
                                    as_const_slab4(gg_buf[i * 4u + 2u]),
                                    as_const_slab4(gg_buf[i * 4u + 3u]), Q2,
                                    gc_r4_l[i].b_freq[0] + q3_off, gc_r4_l[i].b_freq[1] + q3_off,
                                    gc_r4_l[i].b_freq[2] + q3_off, gc_r4_l[i].b_freq[3] + q3_off,
                                    gc_r4_r[i].b_freq[0] + q3_off, gc_r4_r[i].b_freq[1] + q3_off,
                                    gc_r4_r[i].b_freq[2] + q3_off, gc_r4_r[i].b_freq[3] + q3_off,
                                    w, r_off);
                            }
                        });

                        // F1-A2: Phase A2c IFFT(Q) + zero-pad SKIPPED! cb[0..3] already hold exact
                        // V_{log_q} spectra and feed directly into Phase B1 q=0 mac4!
                        cb_spec[0] = cb_spec[1] = cb_spec[2] = cb_spec[3] = true;
                        phase_a_done = true;
                    }
                }
            }
        }
    }

    if (!phase_a_done) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            cb_spec[i] = (stl.left_child[r4_l.c[i]] != SubproductTree<uint32_t>::kNoChild &&
                          next_pow2(r4_l.deg[i]) == Q);
        }
        // Fallback Phase A: 4-way -> 2-way -> serial grandchild merges (task-indexed WS!).
        const size_t per_gc_ws =
            align_up(static_cast<size_t>(2u) * 4u * q_plane_bytes + 2048u, kWorkspaceAlignment);
        const size_t rem_now = scratch_ws.remaining();
        uint32_t gc_wave = 0u;
        if (rem_now >= 1024u && per_gc_ws > 0u) {
            const size_t max_gc = (rem_now - 1024u) / per_gc_ws;
            if (eff >= 4u && max_gc >= 4u) {
                gc_wave = 4u;
            } else if (eff >= 2u && max_gc >= 2u) {
                gc_wave = 2u;
            }
        }

        if (gc_wave > 0u) {
            Workspace::Scope gc_ws_scope(scratch_ws);
            uint8_t* task_ws_buf[4]{};
            bool alloc_ok = true;
            for (uint32_t s = 0u; s < gc_wave; ++s) {
                task_ws_buf[s] = static_cast<uint8_t*>(
                    scratch_ws.alloc_bytes(per_gc_ws, kWorkspaceAlignment));
                if (!task_ws_buf[s]) {
                    alloc_ok = false;
                    break;
                }
            }
            if (alloc_ok) {
                bool ok = true;
                for (uint32_t base = 0u; base < 4u; base += gc_wave) {
                    uint8_t wave_ok[4]{};
                    parallel_for.run(static_cast<size_t>(gc_wave), [&](size_t b, size_t e) noexcept {
                        for (size_t s = b; s < e; ++s) {
                            const uint32_t i = base + static_cast<uint32_t>(s);
                            Workspace sub_ws = Workspace::from_external(task_ws_buf[s], per_gc_ws);
                            if (!merge_sparse_dual_rec_gf32(r4_l.c[i], left_tree, right_tree,
                                                            weighted_rows, cb[i], Q, w, r_off,
                                                            sub_ws, kt, cb_spec[i])) {
                                wave_ok[s] = 0u;
                                continue;
                            }
                            if (!cb_spec[i]) {
                                for (uint32_t p = 0u; p < 4u; ++p) {
                                    zero_pad_plane(cb[i].p[p], r4_l.deg[i], Q, local_stride, span);
                                }
                            }
                            wave_ok[s] = 1u;
                        }
                    });
                    for (uint32_t s = 0u; s < gc_wave; ++s) {
                        if (wave_ok[s] == 0u) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        break;
                    }
                }
                if (ok) {
                    phase_a_done = true;
                }
            }
        }
        if (!phase_a_done) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (!merge_sparse_dual_rec_gf32(r4_l.c[i], left_tree, right_tree, weighted_rows,
                                                cb[i], Q, w, r_off, scratch_ws, kt, cb_spec[i])) {
                    return false;
                }
                if (!cb_spec[i]) {
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        zero_pad_plane(cb[i].p[p], r4_l.deg[i], Q, local_stride, span);
                    }
                }
            }
        }
    }

    // ---- Phase B1: Root Quarters q = 0..2 (F1-A2 skips q=0 FFTs on spectral cb[c]!) ----
    {
        Workspace::Scope b1_scope(scratch_ws);
        kernels::PlaneSlab tq[3]{};
        for (uint32_t i = 0u; i < 3u; ++i) {
            uint8_t* tp[4]{};
            for (uint32_t p = 0u; p < 4u; ++p) {
                tp[p] = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                if (!tp[p]) {
                    return false;
                }
            }
            tq[i] = kernels::make_slab4(tp[0], tp[1], tp[2], tp[3], local_stride);
        }
        // Root Quarter q = 0 (shift = 0):
        {
            const kernels::PlaneSlab dst_0 = slice_slab4(acc, 0u);
            const bool any_cb_non_spec = (!cb_spec[0] || !cb_spec[1] || !cb_spec[2] || !cb_spec[3]);
            const bool any_cb_spec = (cb_spec[0] || cb_spec[1] || cb_spec[2] || cb_spec[3]);
            if (any_cb_non_spec) {
                const bool can_decouple_8 = (kt != nullptr && log_q >= 1u && log_q <= 16u);
                if (can_decouple_8) {
                    parallel_for.run(size_t{8u}, [&](size_t b, size_t e) noexcept {
                        for (size_t t = b; t < e; ++t) {
                            const uint32_t c = static_cast<uint32_t>(t >> 1u);
                            if (cb_spec[c]) {
                                continue;
                            }
                            const uint32_t pair = static_cast<uint32_t>(t & 1u);
                            const uint32_t p_lo = pair * 2u;
                            const kernels::PlaneSlab dst_c = (c == 3u) ? dst_0 : tq[c];
                            const kernels::PlaneSlab d2 =
                                kernels::make_slab2(dst_c.p[p_lo], dst_c.p[p_lo + 1u], local_stride);
                            const kernels::ConstPlaneSlab s2 =
                                kernels::make_const_slab2(cb[c].p[p_lo], cb[c].p[p_lo + 1u],
                                                          local_stride);
                            if (use_fused_oop) {
                                kt->fft_subcoset_gf16(d2, s2, log_q, log_q, 0u, uint16_t{0u},
                                                      0u, span);
                            } else {
                                copy_and_zero_pad_plane(d2.p[0], s2.p[0], r4_l.deg[c], Q,
                                                        local_stride, span);
                                copy_and_zero_pad_plane(d2.p[1], s2.p[1], r4_l.deg[c], Q,
                                                        local_stride, span);
                                kt->fft_gf16(d2, log_q, uint16_t{0u}, 0u, span);
                            }
                        }
                    });
                } else {
                    parallel_for.run(size_t{4u}, [&](size_t b, size_t e) noexcept {
                        for (size_t c = b; c < e; ++c) {
                            if (cb_spec[c]) {
                                continue;
                            }
                            const kernels::PlaneSlab dst_c = (c == 3u) ? dst_0 : tq[c];
                            fft_oop_gf32_decoupled(kt, dst_c, as_const_slab4(cb[c]), r4_l.deg[c], Q,
                                                   log_q, uint32_t{0u}, span, use_fused_oop);
                        }
                    });
                }
            }
            const kernels::PlaneSlab s0_q0 = cb_spec[3] ? cb[3] : dst_0;
            const kernels::PlaneSlab s1_q0 = cb_spec[0] ? cb[0] : tq[0];
            const kernels::PlaneSlab s2_q0 = cb_spec[1] ? cb[1] : tq[1];
            const kernels::PlaneSlab s3_q0 = cb_spec[2] ? cb[2] : tq[2];
            const uint32_t mac0_chunks = (Q >= 64u) ? std::min<uint32_t>(eff, 8u) : 1u;
            if (mac0_chunks > 1u) {
                parallel_for.run(static_cast<size_t>(mac0_chunks), [&](size_t b, size_t e) noexcept {
                    for (size_t ch = b; ch < e; ++ch) {
                        const uint32_t r0 = static_cast<uint32_t>((ch * Q) / mac0_chunks);
                        const uint32_t r1 = static_cast<uint32_t>(((ch + 1u) * Q) / mac0_chunks);
                        if (r0 >= r1) {
                            continue;
                        }
                        const uint32_t nr = r1 - r0;
                        const kernels::PlaneSlab d_sl = slice_slab4(dst_0, r0);
                        if (cb_spec[3]) {
                            // P0-3 MANDATORY GUARDRAIL: dst_0 not OOP-written; zero gap!
                            zero_dual_gap_slab4(d_sl, nr, w, r_off);
                        }
                        dispatch_mac4_dual_rows_gf32(
                            kt, d_sl,
                            as_const_slab4(slice_slab4(s0_q0, r0)),
                            as_const_slab4(slice_slab4(s1_q0, r0)),
                            as_const_slab4(slice_slab4(s2_q0, r0)),
                            as_const_slab4(slice_slab4(s3_q0, r0)), nr,
                            r4_l.b_freq[3] + r0, r4_l.b_freq[0] + r0, r4_l.b_freq[1] + r0,
                            r4_l.b_freq[2] + r0,
                            r4_r.b_freq[3] + r0, r4_r.b_freq[0] + r0, r4_r.b_freq[1] + r0,
                            r4_r.b_freq[2] + r0, w, r_off);
                    }
                });
            } else {
                if (cb_spec[3]) {
                    zero_dual_gap_slab4(dst_0, Q, w, r_off);
                }
                dispatch_mac4_dual_rows_gf32(
                    kt, dst_0,
                    as_const_slab4(s0_q0), as_const_slab4(s1_q0), as_const_slab4(s2_q0),
                    as_const_slab4(s3_q0), Q,
                    r4_l.b_freq[3], r4_l.b_freq[0], r4_l.b_freq[1], r4_l.b_freq[2],
                    r4_r.b_freq[3], r4_r.b_freq[0], r4_r.b_freq[1], r4_r.b_freq[2], w, r_off);
            }
            if (any_cb_spec) {
                // Convert spectral cb[c] back to coefficients for quarters q = 1..3
                // (P0-4 MANDATORY GUARDRAIL: guard log_q <= 16u!).
                if (kt != nullptr && log_q <= 16u) {
                    parallel_for.run(size_t{8u}, [&](size_t b, size_t e) noexcept {
                        for (size_t t = b; t < e; ++t) {
                            const uint32_t c = static_cast<uint32_t>(t >> 1u);
                            if (!cb_spec[c]) {
                                continue;
                            }
                            const uint32_t pair = static_cast<uint32_t>(t & 1u);
                            const uint32_t p_lo = pair * 2u;
                            kt->ifft_gf16(kernels::make_slab2(cb[c].p[p_lo],
                                                              cb[c].p[p_lo + 1u], local_stride),
                                          log_q, uint16_t{0u}, 0u, span);
                        }
                    });
                } else {
                    parallel_for.run(size_t{4u}, [&](size_t b, size_t e) noexcept {
                        for (size_t c = b; c < e; ++c) {
                            if (cb_spec[c]) {
                                ifft_gf32_decoupled(kt, cb[c], log_q, uint32_t{0u}, span);
                            }
                        }
                    });
                }
            }
        }
        for (uint32_t q = 1u; q < 3u; ++q) {
            const uint32_t shift_q = FieldTraits<uint32_t>::omega(q * Q);
            const kernels::PlaneSlab dst_q = slice_slab4(acc, q * Q);
            const bool can_decouple_8 = (kt != nullptr && log_q >= 1u && log_q <= 16u &&
                                         (shift_q >> 16u) == 0u);
            if (can_decouple_8) {
                const uint16_t s16 = static_cast<uint16_t>(shift_q);
                parallel_for.run(size_t{8u}, [&](size_t b, size_t e) noexcept {
                    for (size_t t = b; t < e; ++t) {
                        const uint32_t c = static_cast<uint32_t>(t >> 1u);
                        const uint32_t pair = static_cast<uint32_t>(t & 1u);
                        const uint32_t p_lo = pair * 2u;
                        const kernels::PlaneSlab dst_c = (c == 3u) ? dst_q : tq[c];
                        const kernels::PlaneSlab d2 =
                            kernels::make_slab2(dst_c.p[p_lo], dst_c.p[p_lo + 1u], local_stride);
                        const kernels::ConstPlaneSlab s2 =
                            kernels::make_const_slab2(cb[c].p[p_lo], cb[c].p[p_lo + 1u],
                                                      local_stride);
                        if (use_fused_oop) {
                            kt->fft_subcoset_gf16(d2, s2, log_q, log_q, 0u, s16, 0u, span);
                        } else {
                            copy_and_zero_pad_plane(d2.p[0], s2.p[0], r4_l.deg[c], Q,
                                                    local_stride, span);
                            copy_and_zero_pad_plane(d2.p[1], s2.p[1], r4_l.deg[c], Q,
                                                    local_stride, span);
                            kt->fft_gf16(d2, log_q, s16, 0u, span);
                        }
                    }
                });
            } else {
                parallel_for.run(size_t{4u}, [&](size_t b, size_t e) noexcept {
                    for (size_t c = b; c < e; ++c) {
                        const kernels::PlaneSlab dst_c = (c == 3u) ? dst_q : tq[c];
                        fft_oop_gf32_decoupled(kt, dst_c, as_const_slab4(cb[c]), r4_l.deg[c], Q,
                                               log_q, shift_q, span, use_fused_oop);
                    }
                });
            }
            const size_t q_off = static_cast<size_t>(q) * Q;
            // Split Q rows across eff workers for mac4_dual_rows_gf32 when Q >= 64.
            const uint32_t mac_chunks = (Q >= 64u) ? std::min<uint32_t>(eff, 8u) : 1u;
            if (mac_chunks > 1u) {
                parallel_for.run(static_cast<size_t>(mac_chunks), [&](size_t b, size_t e) noexcept {
                    for (size_t ch = b; ch < e; ++ch) {
                        const uint32_t r0 = static_cast<uint32_t>((ch * Q) / mac_chunks);
                        const uint32_t r1 = static_cast<uint32_t>(((ch + 1u) * Q) / mac_chunks);
                        if (r0 >= r1) {
                            continue;
                        }
                        const uint32_t nr = r1 - r0;
                        const size_t ro = q_off + r0;
                        const kernels::PlaneSlab d_sl = slice_slab4(dst_q, r0);
                        dispatch_mac4_dual_rows_gf32(
                            kt, d_sl,
                            as_const_slab4(d_sl), as_const_slab4(slice_slab4(tq[0], r0)),
                            as_const_slab4(slice_slab4(tq[1], r0)),
                            as_const_slab4(slice_slab4(tq[2], r0)), nr,
                            r4_l.b_freq[3] + ro, r4_l.b_freq[0] + ro, r4_l.b_freq[1] + ro,
                            r4_l.b_freq[2] + ro,
                            r4_r.b_freq[3] + ro, r4_r.b_freq[0] + ro, r4_r.b_freq[1] + ro,
                            r4_r.b_freq[2] + ro, w, r_off);
                    }
                });
            } else {
                dispatch_mac4_dual_rows_gf32(
                    kt, dst_q,
                    as_const_slab4(dst_q), as_const_slab4(tq[0]), as_const_slab4(tq[1]),
                    as_const_slab4(tq[2]), Q,
                    r4_l.b_freq[3] + q_off, r4_l.b_freq[0] + q_off, r4_l.b_freq[1] + q_off,
                    r4_l.b_freq[2] + q_off,
                    r4_r.b_freq[3] + q_off, r4_r.b_freq[0] + q_off, r4_r.b_freq[1] + q_off,
                    r4_r.b_freq[2] + q_off, w, r_off);
            }
        }
    }

    // ---- Phase B2: Root Quarter q = 3 (8-way decoupled in-place FFTs + P0-3 + MAC) ----
    const uint32_t shift_3 = FieldTraits<uint32_t>::omega(3u * Q);
    if (kt != nullptr && log_q >= 1u && log_q <= 16u && (shift_3 >> 16u) == 0u) {
        const uint16_t s16 = static_cast<uint16_t>(shift_3);
        parallel_for.run(size_t{8u}, [&](size_t b, size_t e) noexcept {
            for (size_t t = b; t < e; ++t) {
                const uint32_t c = static_cast<uint32_t>(t >> 1u);
                const uint32_t pair = static_cast<uint32_t>(t & 1u);
                const uint32_t p_lo = pair * 2u;
                kt->fft_gf16(kernels::make_slab2(cb[c].p[p_lo], cb[c].p[p_lo + 1u], local_stride),
                             log_q, s16, 0u, span);
            }
        });
    } else {
        parallel_for.run(size_t{4u}, [&](size_t b, size_t e) noexcept {
            for (size_t c = b; c < e; ++c) {
                fft_gf32_decoupled(kt, cb[c], log_q, shift_3, span);
            }
        });
    }

    const kernels::PlaneSlab dst_3 = slice_slab4(acc, 3u * Q);
    const size_t q3_off = size_t{3u} * Q;
    const uint32_t mac3_chunks = (Q >= 64u) ? std::min<uint32_t>(eff, 8u) : 1u;
    if (mac3_chunks > 1u) {
        parallel_for.run(static_cast<size_t>(mac3_chunks), [&](size_t b, size_t e) noexcept {
            for (size_t ch = b; ch < e; ++ch) {
                const uint32_t r0 = static_cast<uint32_t>((ch * Q) / mac3_chunks);
                const uint32_t r1 = static_cast<uint32_t>(((ch + 1u) * Q) / mac3_chunks);
                if (r0 >= r1) {
                    continue;
                }
                const uint32_t nr = r1 - r0;
                const size_t ro = q3_off + r0;
                const kernels::PlaneSlab d_sl = slice_slab4(dst_3, r0);
                // P0-3 MANDATORY GUARDRAIL: zero interior gap [w, r_off) before IFFT!
                zero_dual_gap_slab4(d_sl, nr, w, r_off);
                dispatch_mac4_dual_rows_gf32(
                    kt, d_sl,
                    as_const_slab4(slice_slab4(cb[0], r0)), as_const_slab4(slice_slab4(cb[1], r0)),
                    as_const_slab4(slice_slab4(cb[2], r0)), as_const_slab4(slice_slab4(cb[3], r0)),
                    nr,
                    r4_l.b_freq[0] + ro, r4_l.b_freq[1] + ro, r4_l.b_freq[2] + ro,
                    r4_l.b_freq[3] + ro,
                    r4_r.b_freq[0] + ro, r4_r.b_freq[1] + ro, r4_r.b_freq[2] + ro,
                    r4_r.b_freq[3] + ro, w, r_off);
            }
        });
    } else {
        zero_dual_gap_slab4(dst_3, Q, w, r_off);
        dispatch_mac4_dual_rows_gf32(
            kt, dst_3,
            as_const_slab4(cb[0]), as_const_slab4(cb[1]), as_const_slab4(cb[2]),
            as_const_slab4(cb[3]), Q,
            r4_l.b_freq[0] + q3_off, r4_l.b_freq[1] + q3_off, r4_l.b_freq[2] + q3_off,
            r4_l.b_freq[3] + q3_off,
            r4_r.b_freq[0] + q3_off, r4_r.b_freq[1] + q3_off, r4_r.b_freq[2] + q3_off,
            r4_r.b_freq[3] + q3_off, w, r_off);
    }

    // ---- Phase C: Root Inverse FFT of acc (skipped in root_spectrum mode; P0-4 guarded log_s <= 16u!) ----
    if (!root_spectrum) {
        if (kt != nullptr && log_s <= 16u) {
            parallel_for.run(size_t{2u}, [&](size_t b, size_t e) noexcept {
                for (size_t pair = b; pair < e; ++pair) {
                    const uint32_t p_lo = static_cast<uint32_t>(pair * 2u);
                    kt->ifft_gf16(kernels::make_slab2(acc.p[p_lo], acc.p[p_lo + 1u], local_stride),
                                  log_s, uint16_t{0u}, 0u, span);
                }
            });
        } else {
            ifft_gf32_decoupled(kt, acc, log_s, uint32_t{0u}, span);
        }
    }

    if (!reuse_dst) {
        const uint32_t copy_rows = root_spectrum ? S : k_s;
        for (uint32_t p = 0u; p < 4u; ++p) {
            for (uint32_t r = 0u; r < copy_rows; ++r) {
                std::memcpy(out_N_slab.p[p] + static_cast<size_t>(r) * out_N_slab.row_stride,
                            ap[p] + static_cast<size_t>(r) * local_stride, span);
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
            get_kernels().batch_inv_gf16(a_eval, inv_A, T_domain);
        } else {
            get_kernels().batch_inv_gf32(a_eval, inv_A, T_domain);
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
                         EvalWorkMode work_mode,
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
        if (work_mode != EvalWorkMode::ReversedSos ||
            rc != SubproductTree<uint8_t>::kNoChild || count > SparsePayloadTree<uint8_t>::kMaxLeaf ||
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
    R4SupernodeInfo<uint8_t> r4{};
    const SparseNodeMode mode = inspect_sparse_internal_node(tree, u, lo, mid, hi, lc, rc, S, r4);
    if (mode == SparseNodeMode::Invalid) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * work_stride;

    if (work_mode == EvalWorkMode::ReversedSos) {
        for (uint32_t r = count; r < S; ++r) {
            std::memset(work_p0 + static_cast<size_t>(r) * work_stride, 0, nbytes);
        }
        apply_subset_xor_plane(work_p0, log_s, work_stride, nbytes, kt);
        apply_reverse_plane(work_p0, S, work_stride, nbytes);
        if (kt != nullptr) {
            kt->fft_gf8(work_p0, work_stride, log_s, uint8_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf8(work_p0, work_stride, log_s, uint8_t{0u}, nbytes, false);
        }
    } else if (work_mode == EvalWorkMode::UnreversedDomain) {
        if (kt != nullptr) {
            kt->fft_gf8(work_p0, work_stride, log_s, uint8_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf8(work_p0, work_stride, log_s, uint8_t{0u}, nbytes, false);
        }
    }

    if (mode == SparseNodeMode::Radix4) {
        const uint32_t Q = S >> 2u;
        const uint32_t log_q = log_s - 2u;
        const size_t q_plane_bytes = static_cast<size_t>(Q) * work_stride;

        Workspace::Scope scope(scratch_ws);
        uint8_t* child_work = scratch_ws.alloc<uint8_t>(q_plane_bytes);
        if (!child_work) {
            return false;
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint8_t* bi = r4.b_freq[i];
            {
                Workspace::Scope q_scope(scratch_ws);
                uint8_t* tmp_q = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                if (!tmp_q) {
                    return false;
                }
                for (uint32_t f = 0u; f < Q; ++f) {
                    const size_t off = static_cast<size_t>(f) * work_stride;
                    if (kt != nullptr) {
                        kt->scale_gf8(child_work + off, work_p0 + off, bi[f], nbytes);
                    } else {
                        fallback_scale_gf8(child_work + off, work_p0 + off, bi[f], nbytes);
                    }
                }
                if (kt != nullptr) {
                    kt->ifft_gf8(child_work, work_stride, log_q, uint8_t{0u}, 0u, nbytes);
                } else {
                    fallback_fft_slab_gf8(child_work, work_stride, log_q, uint8_t{0u}, nbytes, true);
                }
                for (uint32_t q = 1u; q < 4u; ++q) {
                    const uint8_t shift_q = FieldTraits<uint8_t>::omega(q * Q);
                    const uint8_t* vq = work_p0 + static_cast<size_t>(q) * q_plane_bytes;
                    const uint8_t* bq = bi + static_cast<size_t>(q) * Q;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * work_stride;
                        if (kt != nullptr) {
                            kt->scale_gf8(tmp_q + off, vq + off, bq[f], nbytes);
                        } else {
                            fallback_scale_gf8(tmp_q + off, vq + off, bq[f], nbytes);
                        }
                    }
                    if (kt != nullptr) {
                        kt->ifft_gf8(tmp_q, work_stride, log_q, shift_q, 0u, nbytes);
                    } else {
                        fallback_fft_slab_gf8(tmp_q, work_stride, log_q, shift_q, nbytes, true);
                    }
                    xor_slab_plane(child_work, tmp_q, Q, work_stride, nbytes, kt);
                }
            }
            const uint32_t ci = r4.c[i];
            const uint32_t keep_i = next_pow2(r4.deg[i]);
            const bool ci_internal = (ci < st.num_nodes) &&
                                     (st.left_child[ci] != SubproductTree<uint8_t>::kNoChild) &&
                                     (keep_i > 0u) && (keep_i <= Q);
            uint8_t* child_in = child_work;
            uint32_t child_cap = Q;
            EvalWorkMode child_mode = EvalWorkMode::ReversedSos;
            if (ci_internal) {
                child_in = child_work + static_cast<size_t>(Q - keep_i) * work_stride;
                child_cap = keep_i;
                child_mode = EvalWorkMode::UnreversedDomain;
            } else {
                apply_reverse_and_sos_keep_plane(child_work, Q, keep_i, work_stride, nbytes, kt);
            }
            if (!eval_sparse_rec_gf8(ci, tree, scales, child_in, work_stride, child_cap, child_mode,
                                     out_rows, dst_byte_begin, nbytes, scratch_ws, kt)) {
                return false;
            }
        }
        return true;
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
        fallback_fft_slab_gf8(work_p0, work_stride, log_s, uint8_t{0u}, nbytes, true);
        fallback_fft_slab_gf8(buf_r, work_stride, log_s, uint8_t{0u}, nbytes, true);
    }
    const uint32_t keep_l = next_pow2(deg_l);
    const uint32_t keep_r = next_pow2(deg_r);
    const bool lc_internal = (st.left_child[lc] != SubproductTree<uint8_t>::kNoChild) &&
                             (keep_l > 0u) && (keep_l <= S);
    const bool rc_internal = (st.left_child[rc] != SubproductTree<uint8_t>::kNoChild) &&
                             (keep_r > 0u) && (keep_r <= S);
    uint8_t* in_l = work_p0;
    uint32_t cap_l = S;
    EvalWorkMode mode_l = EvalWorkMode::ReversedSos;
    if (lc_internal) {
        in_l = work_p0 + static_cast<size_t>(S - keep_l) * work_stride;
        cap_l = keep_l;
        mode_l = EvalWorkMode::UnreversedDomain;
    } else {
        apply_reverse_and_sos_keep_plane(work_p0, S, keep_l, work_stride, nbytes, kt);
    }
    uint8_t* in_r = buf_r;
    uint32_t cap_r = S;
    EvalWorkMode mode_r = EvalWorkMode::ReversedSos;
    if (rc_internal) {
        in_r = buf_r + static_cast<size_t>(S - keep_r) * work_stride;
        cap_r = keep_r;
        mode_r = EvalWorkMode::UnreversedDomain;
    } else {
        apply_reverse_and_sos_keep_plane(buf_r, S, keep_r, work_stride, nbytes, kt);
    }

    return eval_sparse_rec_gf8(lc, tree, scales, in_l, work_stride, cap_l, mode_l,
                               out_rows, dst_byte_begin, nbytes, scratch_ws, kt) &&
           eval_sparse_rec_gf8(rc, tree, scales, in_r, work_stride, cap_r, mode_r,
                               out_rows, dst_byte_begin, nbytes, scratch_ws, kt);
}

bool eval_sparse_rec_gf16(uint32_t u,
                          const SparsePayloadTree<uint16_t>& tree,
                          const SparseEvalScales<uint16_t>& scales,
                          kernels::PlaneSlab work_slab,
                          uint32_t work_row_cap,
                          EvalWorkMode work_mode,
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
        if (work_mode != EvalWorkMode::ReversedSos ||
            rc != SubproductTree<uint16_t>::kNoChild || count > SparsePayloadTree<uint16_t>::kMaxLeaf ||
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
    R4SupernodeInfo<uint16_t> r4{};
    const SparseNodeMode mode = inspect_sparse_internal_node(tree, u, lo, mid, hi, lc, rc, S, r4);
    if (mode == SparseNodeMode::Invalid) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * stride;

    if (work_mode == EvalWorkMode::ReversedSos) {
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
            fallback_fft_slab_gf16(work_slab, log_s, uint16_t{0u}, nbytes, false);
        }
    } else if (work_mode == EvalWorkMode::UnreversedDomain) {
        if (kt != nullptr) {
            kt->fft_gf16(work_slab, log_s, uint16_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf16(work_slab, log_s, uint16_t{0u}, nbytes, false);
        }
    }

    if (mode == SparseNodeMode::Radix4) {
        const uint32_t Q = S >> 2u;
        const uint32_t log_q = log_s - 2u;
        const size_t q_plane_bytes = static_cast<size_t>(Q) * stride;

        Workspace::Scope scope(scratch_ws);
        uint8_t* cw0 = scratch_ws.alloc<uint8_t>(q_plane_bytes);
        uint8_t* cw1 = scratch_ws.alloc<uint8_t>(q_plane_bytes);
        if (!cw0 || !cw1) {
            return false;
        }
        const kernels::PlaneSlab child_work = kernels::make_slab2(cw0, cw1, stride);
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint16_t* bi = r4.b_freq[i];
            {
                Workspace::Scope q_scope(scratch_ws);
                uint8_t* tq0 = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                uint8_t* tq1 = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                if (!tq0 || !tq1) {
                    return false;
                }
                const kernels::PlaneSlab tmp_q = kernels::make_slab2(tq0, tq1, stride);
                for (uint32_t f = 0u; f < Q; ++f) {
                    const size_t off = static_cast<size_t>(f) * stride;
                    if (kt != nullptr) {
                        kt->scale_gf16(cw0 + off, cw1 + off,
                                       work_slab.p[0] + off, work_slab.p[1] + off, bi[f], nbytes);
                    } else {
                        fallback_scale_gf16(cw0 + off, cw1 + off,
                                            work_slab.p[0] + off, work_slab.p[1] + off, bi[f], nbytes);
                    }
                }
                if (kt != nullptr) {
                    kt->ifft_gf16(child_work, log_q, uint16_t{0u}, 0u, nbytes);
                } else {
                    fallback_fft_slab_gf16(child_work, log_q, uint16_t{0u}, nbytes, true);
                }
                for (uint32_t q = 1u; q < 4u; ++q) {
                    const uint16_t shift_q = FieldTraits<uint16_t>::omega(q * Q);
                    const kernels::PlaneSlab vq = slice_slab2(work_slab, q * Q);
                    const uint16_t* bq = bi + static_cast<size_t>(q) * Q;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * stride;
                        if (kt != nullptr) {
                            kt->scale_gf16(tq0 + off, tq1 + off,
                                           vq.p[0] + off, vq.p[1] + off, bq[f], nbytes);
                        } else {
                            fallback_scale_gf16(tq0 + off, tq1 + off,
                                                vq.p[0] + off, vq.p[1] + off, bq[f], nbytes);
                        }
                    }
                    if (kt != nullptr) {
                        kt->ifft_gf16(tmp_q, log_q, shift_q, 0u, nbytes);
                    } else {
                        fallback_fft_slab_gf16(tmp_q, log_q, shift_q, nbytes, true);
                    }
                    xor_slab_plane(cw0, tq0, Q, stride, nbytes, kt);
                    xor_slab_plane(cw1, tq1, Q, stride, nbytes, kt);
                }
            }
            const uint32_t ci = r4.c[i];
            const uint32_t keep_i = next_pow2(r4.deg[i]);
            const bool ci_internal = (ci < st.num_nodes) &&
                                     (st.left_child[ci] != SubproductTree<uint16_t>::kNoChild) &&
                                     (keep_i > 0u) && (keep_i <= Q);
            kernels::PlaneSlab child_in = child_work;
            uint32_t child_cap = Q;
            EvalWorkMode child_mode = EvalWorkMode::ReversedSos;
            if (ci_internal) {
                child_in = slice_slab2(child_work, Q - keep_i);
                child_cap = keep_i;
                child_mode = EvalWorkMode::UnreversedDomain;
            } else {
                apply_reverse_and_sos_keep_plane(cw0, Q, keep_i, stride, nbytes, kt);
                apply_reverse_and_sos_keep_plane(cw1, Q, keep_i, stride, nbytes, kt);
            }
            if (!eval_sparse_rec_gf16(ci, tree, scales, child_in, child_cap, child_mode,
                                      out_rows, dst_byte_begin, nbytes, scratch_ws, kt)) {
                return false;
            }
        }
        return true;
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
        fallback_fft_slab_gf16(work_slab, log_s, uint16_t{0u}, nbytes, true);
        fallback_fft_slab_gf16(slab_r, log_s, uint16_t{0u}, nbytes, true);
    }
    const uint32_t keep_l = next_pow2(deg_l);
    const uint32_t keep_r = next_pow2(deg_r);
    const bool lc_internal = (st.left_child[lc] != SubproductTree<uint16_t>::kNoChild) &&
                             (keep_l > 0u) && (keep_l <= S);
    const bool rc_internal = (st.left_child[rc] != SubproductTree<uint16_t>::kNoChild) &&
                             (keep_r > 0u) && (keep_r <= S);
    kernels::PlaneSlab in_l = work_slab;
    uint32_t cap_l = S;
    EvalWorkMode mode_l = EvalWorkMode::ReversedSos;
    if (lc_internal) {
        in_l = slice_slab2(work_slab, S - keep_l);
        cap_l = keep_l;
        mode_l = EvalWorkMode::UnreversedDomain;
    } else {
        apply_reverse_and_sos_keep_plane(work_slab.p[0], S, keep_l, stride, nbytes, kt);
        apply_reverse_and_sos_keep_plane(work_slab.p[1], S, keep_l, stride, nbytes, kt);
    }
    kernels::PlaneSlab in_r = slab_r;
    uint32_t cap_r = S;
    EvalWorkMode mode_r = EvalWorkMode::ReversedSos;
    if (rc_internal) {
        in_r = slice_slab2(slab_r, S - keep_r);
        cap_r = keep_r;
        mode_r = EvalWorkMode::UnreversedDomain;
    } else {
        apply_reverse_and_sos_keep_plane(r0, S, keep_r, stride, nbytes, kt);
        apply_reverse_and_sos_keep_plane(r1, S, keep_r, stride, nbytes, kt);
    }

    return eval_sparse_rec_gf16(lc, tree, scales, in_l, cap_l, mode_l,
                                out_rows, dst_byte_begin, nbytes, scratch_ws, kt) &&
           eval_sparse_rec_gf16(rc, tree, scales, in_r, cap_r, mode_r,
                                out_rows, dst_byte_begin, nbytes, scratch_ws, kt);
}

bool eval_sparse_rec_gf32(uint32_t u,
                          const SparsePayloadTree<uint32_t>& tree,
                          const SparseEvalScales<uint32_t>& scales,
                          kernels::PlaneSlab work_slab,
                          uint32_t work_row_cap,
                          EvalWorkMode work_mode,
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
        if (work_mode != EvalWorkMode::ReversedSos ||
            rc != SubproductTree<uint32_t>::kNoChild || count > SparsePayloadTree<uint32_t>::kMaxLeaf ||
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
    R4SupernodeInfo<uint32_t> r4{};
    const SparseNodeMode mode = inspect_sparse_internal_node(tree, u, lo, mid, hi, lc, rc, S, r4);
    if (mode == SparseNodeMode::Invalid) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * stride;

    if (work_mode == EvalWorkMode::ReversedSos) {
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
            fallback_fft_slab_gf32(work_slab, log_s, uint32_t{0u}, nbytes, false);
        }
    } else if (work_mode == EvalWorkMode::UnreversedDomain) {
        if (kt != nullptr) {
            kt->fft_gf32(work_slab, log_s, uint32_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf32(work_slab, log_s, uint32_t{0u}, nbytes, false);
        }
    }

    if (mode == SparseNodeMode::Radix4) {
        const uint32_t Q = S >> 2u;
        const uint32_t log_q = log_s - 2u;
        const size_t q_plane_bytes = static_cast<size_t>(Q) * stride;

        Workspace::Scope scope(scratch_ws);
        uint8_t* cwp[4]{};
        for (uint32_t p = 0u; p < 4u; ++p) {
            cwp[p] = scratch_ws.alloc<uint8_t>(q_plane_bytes);
            if (!cwp[p]) {
                return false;
            }
        }
        const kernels::PlaneSlab child_work = kernels::make_slab4(cwp[0], cwp[1], cwp[2], cwp[3], stride);
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t* bi = r4.b_freq[i];
            {
                Workspace::Scope q_scope(scratch_ws);
                uint8_t* tqp[4]{};
                for (uint32_t p = 0u; p < 4u; ++p) {
                    tqp[p] = scratch_ws.alloc<uint8_t>(q_plane_bytes);
                    if (!tqp[p]) {
                        return false;
                    }
                }
                const kernels::PlaneSlab tmp_q = kernels::make_slab4(tqp[0], tqp[1], tqp[2], tqp[3], stride);
                for (uint32_t f = 0u; f < Q; ++f) {
                    const size_t off = static_cast<size_t>(f) * stride;
                    uint8_t* d[4] = {cwp[0] + off, cwp[1] + off, cwp[2] + off, cwp[3] + off};
                    const uint8_t* s[4] = {work_slab.p[0] + off, work_slab.p[1] + off,
                                           work_slab.p[2] + off, work_slab.p[3] + off};
                    if (kt != nullptr) {
                        kt->scale_gf32(d, s, bi[f], nbytes);
                    } else {
                        fallback_scale_gf32(d, s, bi[f], nbytes);
                    }
                }
                if (kt != nullptr) {
                    kt->ifft_gf32(child_work, log_q, uint32_t{0u}, 0u, nbytes);
                } else {
                    fallback_fft_slab_gf32(child_work, log_q, uint32_t{0u}, nbytes, true);
                }
                for (uint32_t q = 1u; q < 4u; ++q) {
                    const uint32_t shift_q = FieldTraits<uint32_t>::omega(q * Q);
                    const kernels::PlaneSlab vq = slice_slab4(work_slab, q * Q);
                    const uint32_t* bq = bi + static_cast<size_t>(q) * Q;
                    for (uint32_t f = 0u; f < Q; ++f) {
                        const size_t off = static_cast<size_t>(f) * stride;
                        uint8_t* d[4] = {tqp[0] + off, tqp[1] + off, tqp[2] + off, tqp[3] + off};
                        const uint8_t* s[4] = {vq.p[0] + off, vq.p[1] + off,
                                               vq.p[2] + off, vq.p[3] + off};
                        if (kt != nullptr) {
                            kt->scale_gf32(d, s, bq[f], nbytes);
                        } else {
                            fallback_scale_gf32(d, s, bq[f], nbytes);
                        }
                    }
                    if (kt != nullptr) {
                        kt->ifft_gf32(tmp_q, log_q, shift_q, 0u, nbytes);
                    } else {
                        fallback_fft_slab_gf32(tmp_q, log_q, shift_q, nbytes, true);
                    }
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        xor_slab_plane(cwp[p], tqp[p], Q, stride, nbytes, kt);
                    }
                }
            }
            const uint32_t ci = r4.c[i];
            const uint32_t keep_i = next_pow2(r4.deg[i]);
            const bool ci_internal = (ci < st.num_nodes) &&
                                     (st.left_child[ci] != SubproductTree<uint32_t>::kNoChild) &&
                                     (keep_i > 0u) && (keep_i <= Q);
            kernels::PlaneSlab child_in = child_work;
            uint32_t child_cap = Q;
            EvalWorkMode child_mode = EvalWorkMode::ReversedSos;
            if (ci_internal) {
                child_in = slice_slab4(child_work, Q - keep_i);
                child_cap = keep_i;
                child_mode = EvalWorkMode::UnreversedDomain;
            } else {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    apply_reverse_and_sos_keep_plane(cwp[p], Q, keep_i, stride, nbytes, kt);
                }
            }
            if (!eval_sparse_rec_gf32(ci, tree, scales, child_in, child_cap, child_mode,
                                      out_rows, dst_byte_begin, nbytes, scratch_ws, kt)) {
                return false;
            }
        }
        return true;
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
        fallback_fft_slab_gf32(work_slab, log_s, uint32_t{0u}, nbytes, true);
        fallback_fft_slab_gf32(slab_r, log_s, uint32_t{0u}, nbytes, true);
    }
    const uint32_t keep_l = next_pow2(deg_l);
    const uint32_t keep_r = next_pow2(deg_r);
    const bool lc_internal = (st.left_child[lc] != SubproductTree<uint32_t>::kNoChild) &&
                             (keep_l > 0u) && (keep_l <= S);
    const bool rc_internal = (st.left_child[rc] != SubproductTree<uint32_t>::kNoChild) &&
                             (keep_r > 0u) && (keep_r <= S);
    kernels::PlaneSlab in_l = work_slab;
    uint32_t cap_l = S;
    EvalWorkMode mode_l = EvalWorkMode::ReversedSos;
    if (lc_internal) {
        in_l = slice_slab4(work_slab, S - keep_l);
        cap_l = keep_l;
        mode_l = EvalWorkMode::UnreversedDomain;
    } else {
        for (uint32_t q = 0u; q < 4u; ++q) {
            apply_reverse_and_sos_keep_plane(work_slab.p[q], S, keep_l, stride, nbytes, kt);
        }
    }
    kernels::PlaneSlab in_r = slab_r;
    uint32_t cap_r = S;
    EvalWorkMode mode_r = EvalWorkMode::ReversedSos;
    if (rc_internal) {
        in_r = slice_slab4(slab_r, S - keep_r);
        cap_r = keep_r;
        mode_r = EvalWorkMode::UnreversedDomain;
    } else {
        for (uint32_t q = 0u; q < 4u; ++q) {
            apply_reverse_and_sos_keep_plane(rp[q], S, keep_r, stride, nbytes, kt);
        }
    }

    return eval_sparse_rec_gf32(lc, tree, scales, in_l, cap_l, mode_l,
                                out_rows, dst_byte_begin, nbytes, scratch_ws, kt) &&
           eval_sparse_rec_gf32(rc, tree, scales, in_r, cap_r, mode_r,
                                out_rows, dst_byte_begin, nbytes, scratch_ws, kt);
}

}  // namespace

// ============================================================================
// Public Function Definitions (namespace serval::poly)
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
    if (size >= 16u && size <= kGf32DecoupleChunkSize && (shift >> 16u) == 0u) {
        const KernelTable& kt = get_kernels();
        if (kt.lch_fft_1d_gf16 != &::serval::detail::scalar_lch_fft_1d_gf16) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            if (size <= kGf32DecoupleSmallCap) {
                lch_gf32_from_gf16_chunk_t<kGf32DecoupleSmallCap>(in_poly16, out32, size, s16);
            } else {
                lch_gf32_from_gf16_chunk_t<kGf32DecoupleChunkSize>(in_poly16, out32, size, s16);
            }
            return;
        }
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
    const size_t depth = static_cast<size_t>(plain_ctz_size(p2)) + 2u;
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
    if (tier == Tier::Tier16 && num_roots >= 512u) {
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
    const size_t depth = static_cast<size_t>(plain_ctz_size(p2)) + 2u;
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

size_t sparse_payload_merge_inplace_scratch_bytes(Tier tier,
                                                  uint32_t k_s,
                                                  size_t slab_bytes) noexcept {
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
    // Exact universal in-place root-reuse bound across ALL valid balanced midpoint trees
    // (including caller-supplied singleton-leaf trees via `build_sparse_payload_tree_from_tree_gf*`):
    //   - 2 <= k_s <= 17 (S <= 32): Binary descent down to singleton leaves peaks at
    //     S + S/2 + ... + 2 = 2*S - 2 rows per plane.
    //   - k_s >= 18 (S >= 32): deg_L, deg_R >= 9 > kMaxLeaf guarantees R4 root pairing;
    //     each grandchild has deg_i <= Q = S/4 so C(deg_i) <= max(2*Q - 2, 1.75*Q) < 3*Q,
    //     yielding exact peak 4*Q (cb[0..3]) + 3*Q (tq[0..2]) = 7*Q = 1.75*S rows (-41.7% vs 3*S).
    const size_t rows = (k_s < 18u) ? (sat_mul(2u, S) - 2u) : sat_mul(S >> 2u, 7u);
    const size_t total = sat_mul(sat_mul(rows, planes), row_stride);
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
bool build_sparse_payload_tree_gf32_fused(const uint32_t* repair_coords, uint32_t k_s,
                                          SparsePayloadTree<uint32_t>& out_tree,
                                          Workspace& ws) noexcept {
    return build_sparse_payload_tree_gf32_fused_impl(repair_coords, k_s, out_tree, ws);
}
bool build_two_sparse_payload_trees_gf32_par(const uint32_t* left_coords,
                                             uint32_t deg_l,
                                             const uint32_t* right_coords,
                                             uint32_t deg_r,
                                             SparsePayloadTree<uint32_t>& left_tree,
                                             Workspace& ws_left,
                                             SparsePayloadTree<uint32_t>& right_tree,
                                             Workspace& ws_right,
                                             ParallelForFn parallel_for,
                                             uint32_t eff_threads) noexcept {
    return build_two_sparse_payload_trees_gf32_par_impl(
        left_coords, deg_l, right_coords, deg_r, left_tree, ws_left, right_tree, ws_right,
        parallel_for, eff_threads);
}
bool eval_deriv_and_cross_with_sparse_tree_gf32(const SparsePayloadTree<uint32_t>& tree,
                                                const uint32_t* other_poly,
                                                size_t other_len,
                                                uint32_t* out_deriv,
                                                uint32_t* out_cross,
                                                Workspace& ws) noexcept {
    return eval_deriv_and_cross_with_sparse_tree_gf32_impl(
        tree, other_poly, other_len, out_deriv, out_cross, ws);
}
bool eval_deriv_and_cross_two_trees_gf32_par(const SparsePayloadTree<uint32_t>& left_tree,
                                             const SparsePayloadTree<uint32_t>& right_tree,
                                             uint32_t* out_deriv_l,
                                             uint32_t* out_cross_l,
                                             uint32_t* out_deriv_r,
                                             uint32_t* out_cross_r,
                                             uint32_t T_domain,
                                             uint32_t* out_fft_l,
                                             uint32_t* out_fft_r,
                                             Workspace& ws_left,
                                             Workspace& ws_right,
                                             ParallelForFn parallel_for,
                                             uint32_t eff_threads) noexcept {
    return eval_deriv_and_cross_two_trees_gf32_par_impl(
        left_tree, right_tree, out_deriv_l, out_cross_l, out_deriv_r, out_cross_r,
        T_domain, out_fft_l, out_fft_r, ws_left, ws_right, parallel_for, eff_threads);
}
bool eval_full_product_deriv_multi_tree_gf32_par(
    const SparsePayloadTree<uint32_t>* const* trees,
    uint32_t m,
    uint32_t T_domain,
    const uint32_t* const* fft_A,
    uint32_t* const* out_full_deriv,
    Workspace& ws,
    ParallelForFn parallel_for,
    uint32_t eff_threads) noexcept {
    return eval_full_product_deriv_multi_tree_gf32_par_impl(
        trees, m, T_domain, fft_A, out_full_deriv, ws, parallel_for, eff_threads);
}
bool eval_ongrid_adjoint_weights_gf32_par(
    const SparsePayloadTree<uint32_t>* const* trees,
    const uint32_t* const* u_coords,
    uint32_t m,
    uint32_t T_domain,
    const uint32_t* const* fft_A,
    const uint32_t* L0,
    uint32_t e0,
    const uint32_t* dg_at_L0,
    uint32_t* const* out_H_deriv,
    Workspace& ws,
    ParallelForFn parallel_for,
    uint32_t eff_threads) noexcept {
    return eval_ongrid_adjoint_weights_gf32_par_impl(
        trees, u_coords, m, T_domain, fft_A, L0, e0, dg_at_L0, out_H_deriv, ws, parallel_for,
        eff_threads);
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
                                   const kernels::KernelTable* kt,
                                   uint32_t dst_row_cap) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !weighted_rows || !out_N_p0) {
        return false;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if ((k_s > 1u && out_row_stride < byte_end) || (dst_row_cap != 0u && dst_row_cap < k_s)) {
        return false;
    }
    for (uint32_t r = 0u; r < k_s; ++r) {
        if (weighted_rows[r] == nullptr) {
            return false;
        }
    }
    const uint32_t eff_cap = (byte_begin == 0u) ? dst_row_cap : 0u;
    return merge_sparse_rec_gf8(0u, tree, weighted_rows, out_N_p0 + byte_begin,
                                out_row_stride, eff_cap, byte_begin, byte_end - byte_begin,
                                scratch_ws, kt);
}

bool merge_sparse_payload_slab_gf16(const SparsePayloadTree<uint16_t>& tree,
                                    kernels::ConstPlaneRows weighted_rows,
                                    kernels::PlaneSlab out_N_slab,
                                    size_t byte_begin,
                                    size_t byte_end,
                                    Workspace& scratch_ws,
                                    const kernels::KernelTable* kt,
                                    uint32_t dst_row_cap) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (!tree.valid() || !out_N_slab.p[0] || !out_N_slab.p[1] ||
        (k_s > 1u && out_N_slab.row_stride < byte_end) ||
        (dst_row_cap != 0u && dst_row_cap < k_s) ||
        !validate_const_plane_rows(weighted_rows, 2u, k_s, byte_end)) {
        return false;
    }
    const kernels::PlaneSlab dst = kernels::make_slab2(
        out_N_slab.p[0] + byte_begin, out_N_slab.p[1] + byte_begin, out_N_slab.row_stride);
    const uint32_t eff_cap = (byte_begin == 0u) ? dst_row_cap : 0u;
    return merge_sparse_rec_gf16(0u, tree, weighted_rows, dst, eff_cap,
                                 byte_begin, byte_end - byte_begin, scratch_ws, kt);
}

bool merge_sparse_payload_slab_gf32(const SparsePayloadTree<uint32_t>& tree,
                                    kernels::ConstPlaneRows weighted_rows,
                                    kernels::PlaneSlab out_N_slab,
                                    size_t byte_begin,
                                    size_t byte_end,
                                    Workspace& scratch_ws,
                                    const kernels::KernelTable* kt,
                                    uint32_t dst_row_cap) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (!tree.valid() || !out_N_slab.p[0] || !out_N_slab.p[1] ||
        !out_N_slab.p[2] || !out_N_slab.p[3] ||
        (k_s > 1u && out_N_slab.row_stride < byte_end) ||
        (dst_row_cap != 0u && dst_row_cap < k_s) ||
        !validate_const_plane_rows(weighted_rows, 4u, k_s, byte_end)) {
        return false;
    }
    const kernels::PlaneSlab dst = kernels::make_slab4(
        out_N_slab.p[0] + byte_begin, out_N_slab.p[1] + byte_begin,
        out_N_slab.p[2] + byte_begin, out_N_slab.p[3] + byte_begin,
        out_N_slab.row_stride);
    const uint32_t eff_cap = (byte_begin == 0u) ? dst_row_cap : 0u;
    return merge_sparse_rec_gf32(0u, tree, weighted_rows, dst, eff_cap,
                                 byte_begin, byte_end - byte_begin, scratch_ws, kt);
}

bool merge_sparse_dual_payload_slab_gf32(const SparsePayloadTree<uint32_t>& left_tree,
                                         const SparsePayloadTree<uint32_t>& right_tree,
                                         kernels::ConstPlaneRows weighted_rows,
                                         kernels::PlaneSlab out_N_slab,
                                         size_t w,
                                         size_t r_off,
                                         Workspace& scratch_ws,
                                         const kernels::KernelTable* kt,
                                         uint32_t dst_row_cap) noexcept {
    bool is_empty = false;
    if (!validate_dual_merge_args(left_tree, right_tree, weighted_rows, out_N_slab,
                                  w, r_off, dst_row_cap, is_empty)) {
        return false;
    }
    if (is_empty) {
        return true;
    }
    return merge_sparse_dual_rec_gf32(0u, left_tree, right_tree, weighted_rows, out_N_slab,
                                      dst_row_cap, w, r_off, scratch_ws, kt);
}

bool merge_sparse_dual_payload_slab_par_gf32(const SparsePayloadTree<uint32_t>& left_tree,
                                             const SparsePayloadTree<uint32_t>& right_tree,
                                             kernels::ConstPlaneRows weighted_rows,
                                             kernels::PlaneSlab out_N_slab,
                                             size_t w,
                                             size_t r_off,
                                             Workspace& scratch_ws,
                                             const kernels::KernelTable* kt,
                                             uint32_t dst_row_cap,
                                             ParallelForFn parallel_for,
                                             uint32_t eff_threads) noexcept {
    return merge_sparse_dual_payload_slab_par_gf32_impl(
        left_tree, right_tree, weighted_rows, out_N_slab, w, r_off, scratch_ws, kt,
        dst_row_cap, parallel_for, eff_threads, false);
}

bool merge_sparse_payload_slab_root_spectrum_gf8(const SparsePayloadTree<uint8_t>& tree,
                                                 const uint8_t* const* weighted_rows,
                                                 uint8_t* out_N_p0,
                                                 size_t out_row_stride,
                                                 size_t byte_begin,
                                                 size_t byte_end,
                                                 Workspace& scratch_ws,
                                                 const kernels::KernelTable* kt,
                                                 uint32_t dst_row_cap) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !weighted_rows || !out_N_p0) {
        return false;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    const uint32_t M = next_pow2(k_s);
    if (M == 0u || (M > 1u && out_row_stride < byte_end) ||
        (dst_row_cap != 0u && dst_row_cap < M)) {
        return false;
    }
    for (uint32_t r = 0u; r < k_s; ++r) {
        if (weighted_rows[r] == nullptr) {
            return false;
        }
    }
    const uint32_t eff_cap = (byte_begin == 0u) ? dst_row_cap : 0u;
    return merge_sparse_rec_gf8(0u, tree, weighted_rows, out_N_p0 + byte_begin,
                                out_row_stride, eff_cap, byte_begin, byte_end - byte_begin,
                                scratch_ws, kt, true);
}

bool merge_sparse_payload_slab_root_spectrum_gf16(const SparsePayloadTree<uint16_t>& tree,
                                                  kernels::ConstPlaneRows weighted_rows,
                                                  kernels::PlaneSlab out_N_slab,
                                                  size_t byte_begin,
                                                  size_t byte_end,
                                                  Workspace& scratch_ws,
                                                  const kernels::KernelTable* kt,
                                                  uint32_t dst_row_cap) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    const uint32_t M = next_pow2(k_s);
    if (!tree.valid() || !out_N_slab.p[0] || !out_N_slab.p[1] || M == 0u ||
        (M > 1u && out_N_slab.row_stride < byte_end) ||
        (dst_row_cap != 0u && dst_row_cap < M) ||
        !validate_const_plane_rows(weighted_rows, 2u, k_s, byte_end)) {
        return false;
    }
    const kernels::PlaneSlab dst = kernels::make_slab2(
        out_N_slab.p[0] + byte_begin, out_N_slab.p[1] + byte_begin, out_N_slab.row_stride);
    const uint32_t eff_cap = (byte_begin == 0u) ? dst_row_cap : 0u;
    return merge_sparse_rec_gf16(0u, tree, weighted_rows, dst, eff_cap,
                                 byte_begin, byte_end - byte_begin, scratch_ws, kt, true);
}

bool merge_sparse_payload_slab_root_spectrum_gf32(const SparsePayloadTree<uint32_t>& tree,
                                                  kernels::ConstPlaneRows weighted_rows,
                                                  kernels::PlaneSlab out_N_slab,
                                                  size_t byte_begin,
                                                  size_t byte_end,
                                                  Workspace& scratch_ws,
                                                  const kernels::KernelTable* kt,
                                                  uint32_t dst_row_cap) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    const uint32_t M = next_pow2(k_s);
    if (!tree.valid() || !out_N_slab.p[0] || !out_N_slab.p[1] ||
        !out_N_slab.p[2] || !out_N_slab.p[3] || M == 0u ||
        (M > 1u && out_N_slab.row_stride < byte_end) ||
        (dst_row_cap != 0u && dst_row_cap < M) ||
        !validate_const_plane_rows(weighted_rows, 4u, k_s, byte_end)) {
        return false;
    }
    const kernels::PlaneSlab dst = kernels::make_slab4(
        out_N_slab.p[0] + byte_begin, out_N_slab.p[1] + byte_begin,
        out_N_slab.p[2] + byte_begin, out_N_slab.p[3] + byte_begin,
        out_N_slab.row_stride);
    const uint32_t eff_cap = (byte_begin == 0u) ? dst_row_cap : 0u;
    return merge_sparse_rec_gf32(0u, tree, weighted_rows, dst, eff_cap,
                                 byte_begin, byte_end - byte_begin, scratch_ws, kt, true);
}

bool merge_sparse_dual_payload_slab_root_spectrum_gf32(
    const SparsePayloadTree<uint32_t>& left_tree,
    const SparsePayloadTree<uint32_t>& right_tree,
    kernels::ConstPlaneRows weighted_rows,
    kernels::PlaneSlab out_N_slab,
    size_t w,
    size_t r_off,
    Workspace& scratch_ws,
    const kernels::KernelTable* kt,
    uint32_t dst_row_cap) noexcept {
    bool is_empty = false;
    if (!validate_dual_merge_args(left_tree, right_tree, weighted_rows, out_N_slab,
                                  w, r_off, dst_row_cap, is_empty, true)) {
        return false;
    }
    if (is_empty) {
        return true;
    }
    return merge_sparse_dual_rec_gf32(0u, left_tree, right_tree, weighted_rows, out_N_slab,
                                      dst_row_cap, w, r_off, scratch_ws, kt, true);
}

bool merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
    const SparsePayloadTree<uint32_t>& left_tree,
    const SparsePayloadTree<uint32_t>& right_tree,
    kernels::ConstPlaneRows weighted_rows,
    kernels::PlaneSlab out_N_slab,
    size_t w,
    size_t r_off,
    Workspace& scratch_ws,
    const kernels::KernelTable* kt,
    uint32_t dst_row_cap,
    ParallelForFn parallel_for,
    uint32_t eff_threads) noexcept {
    return merge_sparse_dual_payload_slab_par_gf32_impl(
        left_tree, right_tree, weighted_rows, out_N_slab, w, r_off, scratch_ws, kt,
        dst_row_cap, parallel_for, eff_threads, true);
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
            fallback_fft_slab_gf8(w_buf, local_stride, log_t, uint8_t{0u}, nbytes, false);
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

    const uint32_t keep_root = next_pow2(k_s);
    if (keep_root == 0u || keep_root > T_domain) {
        return false;
    }
    const bool elide_root = root_internal && (tree.node_fft_size[0] == T_domain);
    uint8_t* root_buf = w_buf;
    uint32_t root_cap = T_domain;
    EvalWorkMode root_mode = elide_root ? EvalWorkMode::Freq : EvalWorkMode::ReversedSos;
    if (!elide_root && T_domain > 1u) {
        if (kt != nullptr) {
            kt->ifft_gf8(w_buf, local_stride, log_t, uint8_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf8(w_buf, local_stride, log_t, uint8_t{0u}, nbytes, true);
        }
        if (root_internal) {
            root_buf = w_buf + static_cast<size_t>(T_domain - keep_root) * local_stride;
            root_cap = keep_root;
            root_mode = EvalWorkMode::UnreversedDomain;
        } else {
            apply_reverse_and_sos_keep_plane(w_buf, T_domain, keep_root, local_stride, nbytes, kt);
        }
    }

    return eval_sparse_rec_gf8(0u, tree, scales, root_buf, local_stride, root_cap, root_mode,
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
            fallback_fft_slab_gf16(w_slab, log_t, uint16_t{0u}, nbytes, false);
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

    const uint32_t keep_root = next_pow2(k_s);
    if (keep_root == 0u || keep_root > T_domain) {
        return false;
    }
    const bool elide_root = root_internal && (tree.node_fft_size[0] == T_domain);
    kernels::PlaneSlab root_slab = w_slab;
    uint32_t root_cap = T_domain;
    EvalWorkMode root_mode = elide_root ? EvalWorkMode::Freq : EvalWorkMode::ReversedSos;
    if (!elide_root && T_domain > 1u) {
        if (kt != nullptr) {
            kt->ifft_gf16(w_slab, log_t, uint16_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf16(w_slab, log_t, uint16_t{0u}, nbytes, true);
        }
        if (root_internal) {
            root_slab = slice_slab2(w_slab, T_domain - keep_root);
            root_cap = keep_root;
            root_mode = EvalWorkMode::UnreversedDomain;
        } else {
            apply_reverse_and_sos_keep_plane(w0, T_domain, keep_root, local_stride, nbytes, kt);
            apply_reverse_and_sos_keep_plane(w1, T_domain, keep_root, local_stride, nbytes, kt);
        }
    }

    return eval_sparse_rec_gf16(0u, tree, scales, root_slab, root_cap, root_mode,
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
            fallback_fft_slab_gf32(w_slab, log_t, uint32_t{0u}, nbytes, false);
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

    const uint32_t keep_root = next_pow2(k_s);
    if (keep_root == 0u || keep_root > T_domain) {
        return false;
    }
    const bool elide_root = root_internal && (tree.node_fft_size[0] == T_domain);
    kernels::PlaneSlab root_slab = w_slab;
    uint32_t root_cap = T_domain;
    EvalWorkMode root_mode = elide_root ? EvalWorkMode::Freq : EvalWorkMode::ReversedSos;
    if (!elide_root && T_domain > 1u) {
        if (kt != nullptr) {
            kt->ifft_gf32(w_slab, log_t, uint32_t{0u}, 0u, nbytes);
        } else {
            fallback_fft_slab_gf32(w_slab, log_t, uint32_t{0u}, nbytes, true);
        }
        if (root_internal) {
            root_slab = slice_slab4(w_slab, T_domain - keep_root);
            root_cap = keep_root;
            root_mode = EvalWorkMode::UnreversedDomain;
        } else {
            for (uint32_t q = 0u; q < 4u; ++q) {
                apply_reverse_and_sos_keep_plane(wp[q], T_domain, keep_root, local_stride, nbytes, kt);
            }
        }
    }

    return eval_sparse_rec_gf32(0u, tree, scales, root_slab, root_cap, root_mode,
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

}  // namespace serval::poly
