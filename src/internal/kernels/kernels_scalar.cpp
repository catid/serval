// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA Scalar compute kernels (reference & fallback).
// Compiled WITHOUT -mavx2 or -mgfni. Zero heap allocations, zero exceptions, zero RTTI.

// Strict baseline-ISA guard (x86-scoped, excluding ARM64EC which defines _M_X64; the ARM64
// baseline is enforced via -march=armv8-a / /arch:armv8.0). Kept in sync with the codec TUs.
#if !defined(SERVAL_SWIFTPM_BUILD) && !defined(_M_ARM64EC) && \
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
# error "src/internal/kernels/kernels_scalar.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/internal/kernels/kernels_scalar.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
#endif

#include "internal/kernels/kernels.hpp"
#include <cstring>
#include "serval_compiler.hpp"
#include "internal/core/tower.hpp"

#include <cstddef>
#include <cstdint>

namespace serval {

namespace {


inline size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

}  // namespace

namespace detail {

}  // namespace
namespace detail {
void scalar_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 8u; i += 8u) {
        uint64_t a = 0u;
        uint64_t b = 0u;
        std::memcpy(&a, dst + i, 8u);
        std::memcpy(&b, src + i, 8u);
        a ^= b;
        std::memcpy(dst + i, &a, 8u);
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}
}  // namespace detail
namespace {

}  // namespace

namespace {

struct ScalarGf8RowBlock16 {
    uint8_t row[16][256]{};
};

template <uint32_t BaseRow>
consteval ScalarGf8RowBlock16 make_scalar_gf8_block16_ce() noexcept {
    ScalarGf8RowBlock16 blk{};
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint8_t b0 = static_cast<uint8_t>(BaseRow + r);
        const uint8_t b1 = static_cast<uint8_t>((b0 << 1u) ^ ((b0 & 0x80u) ? 0x1Du : 0x00u));
        const uint8_t b2 = static_cast<uint8_t>((b1 << 1u) ^ ((b1 & 0x80u) ? 0x1Du : 0x00u));
        const uint8_t b3 = static_cast<uint8_t>((b2 << 1u) ^ ((b2 & 0x80u) ? 0x1Du : 0x00u));
        const uint8_t b4 = static_cast<uint8_t>((b3 << 1u) ^ ((b3 & 0x80u) ? 0x1Du : 0x00u));
        const uint8_t b5 = static_cast<uint8_t>((b4 << 1u) ^ ((b4 & 0x80u) ? 0x1Du : 0x00u));
        const uint8_t b6 = static_cast<uint8_t>((b5 << 1u) ^ ((b5 & 0x80u) ? 0x1Du : 0x00u));
        const uint8_t b7 = static_cast<uint8_t>((b6 << 1u) ^ ((b6 & 0x80u) ? 0x1Du : 0x00u));

        const uint8_t lo0  = 0u;
        const uint8_t lo1  = b0;
        const uint8_t lo2  = b1;
        const uint8_t lo3  = static_cast<uint8_t>(b0 ^ b1);
        const uint8_t lo4  = b2;
        const uint8_t lo5  = static_cast<uint8_t>(b2 ^ b0);
        const uint8_t lo6  = static_cast<uint8_t>(b2 ^ b1);
        const uint8_t lo7  = static_cast<uint8_t>(lo6 ^ b0);
        const uint8_t lo8  = b3;
        const uint8_t lo9  = static_cast<uint8_t>(b3 ^ b0);
        const uint8_t lo10 = static_cast<uint8_t>(b3 ^ b1);
        const uint8_t lo11 = static_cast<uint8_t>(lo10 ^ b0);
        const uint8_t lo12 = static_cast<uint8_t>(b3 ^ b2);
        const uint8_t lo13 = static_cast<uint8_t>(lo12 ^ b0);
        const uint8_t lo14 = static_cast<uint8_t>(lo12 ^ b1);
        const uint8_t lo15 = static_cast<uint8_t>(lo14 ^ b0);

        const uint8_t hi[16] = {
            0u,
            b4,
            b5,
            static_cast<uint8_t>(b4 ^ b5),
            b6,
            static_cast<uint8_t>(b6 ^ b4),
            static_cast<uint8_t>(b6 ^ b5),
            static_cast<uint8_t>(b6 ^ b5 ^ b4),
            b7,
            static_cast<uint8_t>(b7 ^ b4),
            static_cast<uint8_t>(b7 ^ b5),
            static_cast<uint8_t>(b7 ^ b5 ^ b4),
            static_cast<uint8_t>(b7 ^ b6),
            static_cast<uint8_t>(b7 ^ b6 ^ b4),
            static_cast<uint8_t>(b7 ^ b6 ^ b5),
            static_cast<uint8_t>(b7 ^ b6 ^ b5 ^ b4),
        };

        for (uint32_t h = 0u; h < 16u; ++h) {
            const uint8_t hv = hi[h];
            uint8_t* dst = blk.row[r] + (h << 4u);
            dst[0]  = static_cast<uint8_t>(hv ^ lo0);
            dst[1]  = static_cast<uint8_t>(hv ^ lo1);
            dst[2]  = static_cast<uint8_t>(hv ^ lo2);
            dst[3]  = static_cast<uint8_t>(hv ^ lo3);
            dst[4]  = static_cast<uint8_t>(hv ^ lo4);
            dst[5]  = static_cast<uint8_t>(hv ^ lo5);
            dst[6]  = static_cast<uint8_t>(hv ^ lo6);
            dst[7]  = static_cast<uint8_t>(hv ^ lo7);
            dst[8]  = static_cast<uint8_t>(hv ^ lo8);
            dst[9]  = static_cast<uint8_t>(hv ^ lo9);
            dst[10] = static_cast<uint8_t>(hv ^ lo10);
            dst[11] = static_cast<uint8_t>(hv ^ lo11);
            dst[12] = static_cast<uint8_t>(hv ^ lo12);
            dst[13] = static_cast<uint8_t>(hv ^ lo13);
            dst[14] = static_cast<uint8_t>(hv ^ lo14);
            dst[15] = static_cast<uint8_t>(hv ^ lo15);
        }
    }
    return blk;
}

static constexpr ScalarGf8RowBlock16 kScalarGf8Blk00 = make_scalar_gf8_block16_ce<0x00u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk01 = make_scalar_gf8_block16_ce<0x10u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk02 = make_scalar_gf8_block16_ce<0x20u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk03 = make_scalar_gf8_block16_ce<0x30u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk04 = make_scalar_gf8_block16_ce<0x40u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk05 = make_scalar_gf8_block16_ce<0x50u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk06 = make_scalar_gf8_block16_ce<0x60u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk07 = make_scalar_gf8_block16_ce<0x70u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk08 = make_scalar_gf8_block16_ce<0x80u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk09 = make_scalar_gf8_block16_ce<0x90u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk10 = make_scalar_gf8_block16_ce<0xA0u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk11 = make_scalar_gf8_block16_ce<0xB0u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk12 = make_scalar_gf8_block16_ce<0xC0u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk13 = make_scalar_gf8_block16_ce<0xD0u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk14 = make_scalar_gf8_block16_ce<0xE0u>();
static constexpr ScalarGf8RowBlock16 kScalarGf8Blk15 = make_scalar_gf8_block16_ce<0xF0u>();

struct alignas(64) ScalarGf8Mul256Table {
    ScalarGf8RowBlock16 blk[16];
};
static_assert(sizeof(ScalarGf8Mul256Table) == 65536u);

static constexpr ScalarGf8Mul256Table kScalarGf8Mul256 = {{
    kScalarGf8Blk00, kScalarGf8Blk01, kScalarGf8Blk02, kScalarGf8Blk03,
    kScalarGf8Blk04, kScalarGf8Blk05, kScalarGf8Blk06, kScalarGf8Blk07,
    kScalarGf8Blk08, kScalarGf8Blk09, kScalarGf8Blk10, kScalarGf8Blk11,
    kScalarGf8Blk12, kScalarGf8Blk13, kScalarGf8Blk14, kScalarGf8Blk15,
}};

[[nodiscard]] SERVAL_FORCE_INLINE constexpr const uint8_t* scalar_gf8_mul_row(uint8_t c) noexcept {
    return kScalarGf8Mul256.blk[c >> 4u].row[c & 15u];
}
static_assert(scalar_gf8_mul_row(0x53u)[0xCAu] == gf8_mul(0x53u, 0xCAu));
static_assert(scalar_gf8_mul_row(0xF7u)[0xEEu] == gf8_mul(0xF7u, 0xEEu));

SERVAL_FORCE_INLINE void scalar_xor_8b_inline(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    size_t i = 0u;
    for (; i + 8u <= nbytes; i += 8u) {
        uint64_t a = 0u, b = 0u;
        std::memcpy(&a, dst + i, 8u);
        std::memcpy(&b, src + i, 8u);
        a ^= b;
        std::memcpy(dst + i, &a, 8u);
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

SERVAL_FORCE_INLINE void scalar_scale_gf8_inline(
    uint8_t* dst,
    const uint8_t* src,
    uint8_t c,
    size_t nbytes) noexcept {
    if (nbytes == 0u) {
        return;
    }
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        if (dst != src) {
            std::memcpy(dst, src, nbytes);
        }
        return;
    }
    const uint8_t* const SERVAL_RESTRICT r0 = scalar_gf8_mul_row(c);
    size_t i = 0u;
    for (; i + 8u <= nbytes; i += 8u) {
        alignas(8) uint8_t out8[8];
        out8[0] = r0[src[i + 0u]];
        out8[1] = r0[src[i + 1u]];
        out8[2] = r0[src[i + 2u]];
        out8[3] = r0[src[i + 3u]];
        out8[4] = r0[src[i + 4u]];
        out8[5] = r0[src[i + 5u]];
        out8[6] = r0[src[i + 6u]];
        out8[7] = r0[src[i + 7u]];
        std::memcpy(dst + i, out8, 8u);
    }
    for (; i < nbytes; ++i) {
        dst[i] = r0[src[i]];
    }
}

SERVAL_FORCE_INLINE void scalar_mul_add_gf8_inline(
    uint8_t* dst,
    const uint8_t* src,
    uint8_t c,
    size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) {
        return;
    }
    if (c == 1u) {
        scalar_xor_8b_inline(dst, src, nbytes);
        return;
    }
    const uint8_t* const SERVAL_RESTRICT r0 = scalar_gf8_mul_row(c);
    size_t i = 0u;
    for (; i + 8u <= nbytes; i += 8u) {
        alignas(8) uint8_t prod8[8];
        prod8[0] = r0[src[i + 0u]];
        prod8[1] = r0[src[i + 1u]];
        prod8[2] = r0[src[i + 2u]];
        prod8[3] = r0[src[i + 3u]];
        prod8[4] = r0[src[i + 4u]];
        prod8[5] = r0[src[i + 5u]];
        prod8[6] = r0[src[i + 6u]];
        prod8[7] = r0[src[i + 7u]];
        uint64_t p = 0u, d = 0u;
        std::memcpy(&p, prod8, 8u);
        std::memcpy(&d, dst + i, 8u);
        d ^= p;
        std::memcpy(dst + i, &d, 8u);
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ r0[src[i]]);
    }
}

}  // namespace

namespace detail {
void scalar_scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    scalar_scale_gf8_inline(dst, src, c, nbytes);
}

void scalar_mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    scalar_mul_add_gf8_inline(dst, src, c, nbytes);
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_scale_gf16(uint8_t* d0,
                       uint8_t* d1,
                       const uint8_t* s0,
                       const uint8_t* s1,
                       uint16_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u) {
        return;
    }
    const Tower16Twiddle tw = make_gf16_twiddle(c);
    if (tw.kind == Twiddle16Kind::Zero) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::One) {
        if (d0 != s0) std::memcpy(d0, s0, nbytes);
        if (d1 != s1) std::memcpy(d1, s1, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::Subfield) {
        scalar_scale_gf8(d0, s0, tw.k0, nbytes);
        scalar_scale_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo0 = tbl.lo[tw.k0];
    const uint8_t* hi0 = tbl.hi[tw.k0];
    const uint8_t* lo1 = tbl.lo[tw.k1];
    const uint8_t* hi1 = tbl.hi[tw.k1];
    const uint8_t* lo2 = tbl.lo[tw.k2];
    const uint8_t* hi2 = tbl.hi[tw.k2];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t a0 = s0[i];
        const uint8_t a1 = s1[i];
        const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
        const uint8_t p0 = static_cast<uint8_t>(lo0[a0 & 0x0Fu] ^ hi0[a0 >> 4u]);
        const uint8_t p1 = static_cast<uint8_t>(lo1[a1 & 0x0Fu] ^ hi1[a1 >> 4u]);
        const uint8_t p2 = static_cast<uint8_t>(lo2[s & 0x0Fu] ^ hi2[s >> 4u]);
        d0[i] = static_cast<uint8_t>(p0 ^ p1);
        d1[i] = static_cast<uint8_t>(p0 ^ p2);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_mul_add_gf16(uint8_t* d0,
                         uint8_t* d1,
                         const uint8_t* s0,
                         const uint8_t* s1,
                         uint16_t c,
                         size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) {
        return;
    }
    const Tower16Twiddle tw = make_gf16_twiddle(c);
    if (tw.kind == Twiddle16Kind::One) {
        scalar_xor_buf(d0, s0, nbytes);
        scalar_xor_buf(d1, s1, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::Subfield) {
        scalar_mul_add_gf8(d0, s0, tw.k0, nbytes);
        scalar_mul_add_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo0 = tbl.lo[tw.k0];
    const uint8_t* hi0 = tbl.hi[tw.k0];
    const uint8_t* lo1 = tbl.lo[tw.k1];
    const uint8_t* hi1 = tbl.hi[tw.k1];
    const uint8_t* lo2 = tbl.lo[tw.k2];
    const uint8_t* hi2 = tbl.hi[tw.k2];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t a0 = s0[i];
        const uint8_t a1 = s1[i];
        const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
        const uint8_t p0 = static_cast<uint8_t>(lo0[a0 & 0x0Fu] ^ hi0[a0 >> 4u]);
        const uint8_t p1 = static_cast<uint8_t>(lo1[a1 & 0x0Fu] ^ hi1[a1 >> 4u]);
        const uint8_t p2 = static_cast<uint8_t>(lo2[s & 0x0Fu] ^ hi2[s >> 4u]);
        d0[i] = static_cast<uint8_t>(d0[i] ^ p0 ^ p1);
        d1[i] = static_cast<uint8_t>(d1[i] ^ p0 ^ p2);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_scale_gf32(uint8_t* const d[4],
                       const uint8_t* const s[4],
                       uint32_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u) {
        return;
    }
    const Tower32Twiddle tw = make_gf32_twiddle(c);
    if (tw.kind == Twiddle32Kind::Zero) {
        for (int q = 0; q < 4; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    if (tw.kind == Twiddle32Kind::One) {
        for (int q = 0; q < 4; ++q) {
            if (d[q] != s[q]) std::memcpy(d[q], s[q], nbytes);
        }
        return;
    }
    if (tw.kind == Twiddle32Kind::GF256) {
        for (int q = 0; q < 4; ++q) {
            scalar_scale_gf8(d[q], s[q], tw.m0.k0, nbytes);
        }
        return;
    }
    if (tw.kind == Twiddle32Kind::GF65536) {
        const uint16_t c16 = gf32_lo16(c);
        scalar_scale_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        scalar_scale_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t a = gf32_pack4(s[0][i], s[1][i], s[2][i], s[3][i]);
        const uint32_t r = gf32_mul_twiddle(a, tw);
        d[0][i] = gf32_byte(r, 0u);
        d[1][i] = gf32_byte(r, 1u);
        d[2][i] = gf32_byte(r, 2u);
        d[3][i] = gf32_byte(r, 3u);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_mul_add_gf32(uint8_t* const d[4],
                         const uint8_t* const s[4],
                         uint32_t c,
                         size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) {
        return;
    }
    const Tower32Twiddle tw = make_gf32_twiddle(c);
    if (tw.kind == Twiddle32Kind::One) {
        for (int q = 0; q < 4; ++q) scalar_xor_buf(d[q], s[q], nbytes);
        return;
    }
    if (tw.kind == Twiddle32Kind::GF256) {
        for (int q = 0; q < 4; ++q) scalar_mul_add_gf8(d[q], s[q], tw.m0.k0, nbytes);
        return;
    }
    if (tw.kind == Twiddle32Kind::GF65536) {
        const uint16_t c16 = gf32_lo16(c);
        scalar_mul_add_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        scalar_mul_add_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t a = gf32_pack4(s[0][i], s[1][i], s[2][i], s[3][i]);
        const uint32_t r = gf32_mul_twiddle(a, tw);
        d[0][i] = static_cast<uint8_t>(d[0][i] ^ gf32_byte(r, 0u));
        d[1][i] = static_cast<uint8_t>(d[1][i] ^ gf32_byte(r, 1u));
        d[2][i] = static_cast<uint8_t>(d[2][i] ^ gf32_byte(r, 2u));
        d[3][i] = static_cast<uint8_t>(d[3][i] ^ gf32_byte(r, 3u));
    }
}
}  // namespace detail
namespace {


// 3. L2-Tiled Dense / Cauchy Matrix-Matrix Multiply
// ============================================================================

}  // namespace
namespace detail {
void scalar_matmul_gf8(uint8_t* const* dsts,
                       uint32_t num_dst,
                       const uint8_t* const* srcs,
                       uint32_t num_src,
                       const uint8_t* mat_rm,
                       size_t byte_begin,
                       size_t byte_end,
                       bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) {
        return;
    }
    const size_t total = byte_end - byte_begin;
    if (num_src == 0u) {
        if (!accumulate) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                std::memset(dsts[r] + byte_begin, 0, total);
            }
        }
        return;
    }
    constexpr size_t kSlab = 512u;
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(kSlab, byte_end - sb)) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t r = 0u; r < num_dst; ++r) {
            uint8_t* const SERVAL_RESTRICT dp = dsts[r] + sb;
            const uint8_t* const mrow = mat_rm + static_cast<size_t>(r) * num_src;
            bool acc_cur = accumulate;
            uint32_t idx = 0u;
            while (idx < num_src) {
                const uint8_t* s_nz[32];
                uint8_t c_nz[32];
                uint32_t n_nz = 0u;
                for (; idx < num_src && n_nz < 32u; ++idx) {
                    const uint8_t mc = mrow[idx];
                    if (mc != 0u) {
                        s_nz[n_nz] = srcs[idx] + sb;
                        c_nz[n_nz] = mc;
                        ++n_nz;
                    }
                }
                if (n_nz == 0u) {
                    break;
                }
                uint32_t k = 0u;
                for (; k + 4u <= n_nz; k += 4u) {
                    const uint8_t* const SERVAL_RESTRICT s0 = s_nz[k + 0u];
                    const uint8_t* const SERVAL_RESTRICT s1 = s_nz[k + 1u];
                    const uint8_t* const SERVAL_RESTRICT s2 = s_nz[k + 2u];
                    const uint8_t* const SERVAL_RESTRICT s3 = s_nz[k + 3u];
                    const uint8_t* const SERVAL_RESTRICT r0 = scalar_gf8_mul_row(c_nz[k + 0u]);
                    const uint8_t* const SERVAL_RESTRICT r1 = scalar_gf8_mul_row(c_nz[k + 1u]);
                    const uint8_t* const SERVAL_RESTRICT r2 = scalar_gf8_mul_row(c_nz[k + 2u]);
                    const uint8_t* const SERVAL_RESTRICT r3 = scalar_gf8_mul_row(c_nz[k + 3u]);
                    size_t i = 0u;
                    if (acc_cur) {
                        for (; i + 8u <= len; i += 8u) {
                            alignas(8) uint8_t acc8[8];
                            for (size_t b = 0u; b < 8u; ++b) {
                                acc8[b] = static_cast<uint8_t>(
                                    r0[s0[i + b]] ^ r1[s1[i + b]] ^ r2[s2[i + b]] ^ r3[s3[i + b]]);
                            }
                            uint64_t p = 0u, d = 0u;
                            std::memcpy(&p, acc8, 8u);
                            std::memcpy(&d, dp + i, 8u);
                            d ^= p;
                            std::memcpy(dp + i, &d, 8u);
                        }
                        for (; i < len; ++i) {
                            dp[i] = static_cast<uint8_t>(
                                dp[i] ^ r0[s0[i]] ^ r1[s1[i]] ^ r2[s2[i]] ^ r3[s3[i]]);
                        }
                    } else {
                        for (; i + 8u <= len; i += 8u) {
                            alignas(8) uint8_t acc8[8];
                            for (size_t b = 0u; b < 8u; ++b) {
                                acc8[b] = static_cast<uint8_t>(
                                    r0[s0[i + b]] ^ r1[s1[i + b]] ^ r2[s2[i + b]] ^ r3[s3[i + b]]);
                            }
                            std::memcpy(dp + i, acc8, 8u);
                        }
                        for (; i < len; ++i) {
                            dp[i] = static_cast<uint8_t>(
                                r0[s0[i]] ^ r1[s1[i]] ^ r2[s2[i]] ^ r3[s3[i]]);
                        }
                        acc_cur = true;
                    }
                }
                for (; k + 2u <= n_nz; k += 2u) {
                    const uint8_t* const SERVAL_RESTRICT s0 = s_nz[k + 0u];
                    const uint8_t* const SERVAL_RESTRICT s1 = s_nz[k + 1u];
                    const uint8_t* const SERVAL_RESTRICT r0 = scalar_gf8_mul_row(c_nz[k + 0u]);
                    const uint8_t* const SERVAL_RESTRICT r1 = scalar_gf8_mul_row(c_nz[k + 1u]);
                    size_t i = 0u;
                    if (acc_cur) {
                        for (; i + 8u <= len; i += 8u) {
                            alignas(8) uint8_t acc8[8];
                            for (size_t b = 0u; b < 8u; ++b) {
                                acc8[b] = static_cast<uint8_t>(r0[s0[i + b]] ^ r1[s1[i + b]]);
                            }
                            uint64_t p = 0u, d = 0u;
                            std::memcpy(&p, acc8, 8u);
                            std::memcpy(&d, dp + i, 8u);
                            d ^= p;
                            std::memcpy(dp + i, &d, 8u);
                        }
                        for (; i < len; ++i) {
                            dp[i] = static_cast<uint8_t>(dp[i] ^ r0[s0[i]] ^ r1[s1[i]]);
                        }
                    } else {
                        for (; i + 8u <= len; i += 8u) {
                            alignas(8) uint8_t acc8[8];
                            for (size_t b = 0u; b < 8u; ++b) {
                                acc8[b] = static_cast<uint8_t>(r0[s0[i + b]] ^ r1[s1[i + b]]);
                            }
                            std::memcpy(dp + i, acc8, 8u);
                        }
                        for (; i < len; ++i) {
                            dp[i] = static_cast<uint8_t>(r0[s0[i]] ^ r1[s1[i]]);
                        }
                        acc_cur = true;
                    }
                }
                for (; k < n_nz; ++k) {
                    if (acc_cur) {
                        scalar_mul_add_gf8_inline(dp, s_nz[k], c_nz[k], len);
                    } else {
                        scalar_scale_gf8_inline(dp, s_nz[k], c_nz[k], len);
                        acc_cur = true;
                    }
                }
            }
            if (!acc_cur) {
                std::memset(dp, 0, len);
            }
        }
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_matmul_gf16(PlaneRows dsts,
                        uint32_t num_dst,
                        ConstPlaneRows srcs,
                        uint32_t num_src,
                        const uint16_t* mat_rm,
                        size_t byte_begin,
                        size_t byte_end,
                        bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) {
        return;
    }
    const size_t total = byte_end - byte_begin;
    if (num_src == 0u) {
        if (!accumulate) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                std::memset(plane_row_ptr(dsts, 0u, r) + byte_begin, 0, total);
                std::memset(plane_row_ptr(dsts, 1u, r) + byte_begin, 0, total);
            }
        }
        return;
    }
    constexpr size_t kSlab = 512u;
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(kSlab, byte_end - sb)) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t r = 0u; r < num_dst; ++r) {
            uint8_t* d0 = plane_row_ptr(dsts, 0u, r) + sb;
            uint8_t* d1 = plane_row_ptr(dsts, 1u, r) + sb;
            const uint16_t* mrow = mat_rm + static_cast<size_t>(r) * num_src;
            uint32_t c_start = 0u;
            if (!accumulate) {
                scalar_scale_gf16(d0, d1, plane_row_ptr(srcs, 0u, 0u) + sb,
                                  plane_row_ptr(srcs, 1u, 0u) + sb, mrow[0], len);
                c_start = 1u;
            }
            for (uint32_t c = c_start; c < num_src; ++c) {
                scalar_mul_add_gf16(d0, d1, plane_row_ptr(srcs, 0u, c) + sb,
                                    plane_row_ptr(srcs, 1u, c) + sb, mrow[c], len);
            }
        }
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {

constexpr KernelTable kScalarKernelTable{
    IsaLevel::Scalar,
    "Scalar",
    &scalar_xor_buf,
    &scalar_scale_gf8,
    &scalar_mul_add_gf8,
    &scalar_scale_gf16,
    &scalar_mul_add_gf16,
    &scalar_scale_gf32,
    &scalar_mul_add_gf32,
    &scalar_matmul_gf8,
    &scalar_matmul_gf16,
};

static_assert(kernel_table_slots_complete(kScalarKernelTable),
              "kScalarKernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(kernel_table_any_scalar_slot_count(kScalarKernelTable) == kKernelTableSlotCount,
              "kScalarKernelTable must classify all 9 slots as scalar");

const KernelTable& get_kernels_scalar() noexcept {
    return kScalarKernelTable;
}

}  // namespace detail
}  // namespace serval
