// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA Scalar compute kernels (reference & fallback).
// Compiled WITHOUT -mavx2 or -mgfni. Zero heap allocations, zero exceptions, zero RTTI.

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
# error "src/internal/kernels/kernels_scalar.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/internal/kernels/kernels_scalar.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
#endif

#include "kernels/kernels.hpp"
#include "cheetah_compiler.hpp"
#include "cheetah_rateless/tower.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace serval {

namespace {
using namespace detail;

constexpr uint32_t kMaxFftDim = 24u;

inline size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

inline uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

inline size_t choose_slab_bytes(uint32_t num_rows, uint32_t num_planes) noexcept {
    constexpr size_t kL2Target = size_t{256u} * 1024u;
    const size_t denom = static_cast<size_t>(num_rows) * static_cast<size_t>(num_planes);
    if (denom == 0u) {
        return 512u;
    }
    size_t slab = (kL2Target / denom) & ~size_t{31u};
    if (slab < 256u) {
        slab = 256u;
    } else if (slab > 4096u) {
        slab = 4096u;
    }
    return slab;
}

// ============================================================================
// 1. Contiguous Vector Primitives
// ============================================================================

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
namespace detail {
void scalar_apply_affine_gf8(uint8_t* dst,
                             const uint8_t* src,
                             uint64_t mat,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) {
        return;
    }
    if (mat == kGf8AffineIdentity) {
        if (dst != src) {
            std::memcpy(dst, src, nbytes);
        }
        return;
    }
    if (mat == 0ull) {
        std::memset(dst, 0, nbytes);
        return;
    }
    uint8_t lo[16];
    uint8_t hi[16];
    for (uint32_t n = 0u; n < 16u; ++n) {
        lo[n] = gf8_affine_eval_scalar(static_cast<uint8_t>(n), mat, 0u);
        hi[n] = gf8_affine_eval_scalar(static_cast<uint8_t>(n << 4u), mat, 0u);
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(lo[x & 0x0Fu] ^ hi[x >> 4u]);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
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
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo = tbl.lo[c];
    const uint8_t* hi = tbl.hi[c];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(lo[x & 0x0Fu] ^ hi[x >> 4u]);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) {
        return;
    }
    if (c == 1u) {
        scalar_xor_buf(dst, src, nbytes);
        return;
    }
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo = tbl.lo[c];
    const uint8_t* hi = tbl.hi[c];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(dst[i] ^ lo[x & 0x0Fu] ^ hi[x >> 4u]);
    }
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

// ============================================================================
// 2. Standalone Radix-2 LCH Butterflies
// ============================================================================

}  // namespace
namespace detail {
void scalar_bfly_r2_fwd_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        scalar_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        for (size_t i = 0u; i < nbytes; ++i) {
            const uint8_t ox = x[i];
            x[i] = static_cast<uint8_t>(ox ^ y[i]);
            y[i] = ox;
        }
        return;
    }
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo = tbl.lo[w];
    const uint8_t* hi = tbl.hi[w];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t yv = y[i];
        const uint8_t nx = static_cast<uint8_t>(x[i] ^ lo[yv & 0x0Fu] ^ hi[yv >> 4u]);
        x[i] = nx;
        y[i] = static_cast<uint8_t>(nx ^ yv);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_bfly_r2_inv_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        scalar_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        for (size_t i = 0u; i < nbytes; ++i) {
            const uint8_t ox = x[i];
            const uint8_t oy = y[i];
            x[i] = oy;
            y[i] = static_cast<uint8_t>(ox ^ oy);
        }
        return;
    }
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo = tbl.lo[w];
    const uint8_t* hi = tbl.hi[w];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t ox = x[i];
        const uint8_t ny = static_cast<uint8_t>(ox ^ y[i]);
        y[i] = ny;
        x[i] = static_cast<uint8_t>(ox ^ lo[ny & 0x0Fu] ^ hi[ny >> 4u]);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_bfly_r2_fwd_gf16(uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* y0,
                             uint8_t* y1,
                             uint16_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        scalar_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        scalar_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        return;
    }
    const Tower16Twiddle tw = make_gf16_twiddle(w);
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo0 = tbl.lo[tw.k0];
    const uint8_t* hi0 = tbl.hi[tw.k0];
    const uint8_t* lo1 = tbl.lo[tw.k1];
    const uint8_t* hi1 = tbl.hi[tw.k1];
    const uint8_t* lo2 = tbl.lo[tw.k2];
    const uint8_t* hi2 = tbl.hi[tw.k2];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t b0 = y0[i];
        const uint8_t b1 = y1[i];
        const uint8_t s = static_cast<uint8_t>(b0 ^ b1);
        const uint8_t p0 = static_cast<uint8_t>(lo0[b0 & 0x0Fu] ^ hi0[b0 >> 4u]);
        const uint8_t p1 = static_cast<uint8_t>(lo1[b1 & 0x0Fu] ^ hi1[b1 >> 4u]);
        const uint8_t p2 = static_cast<uint8_t>(lo2[s & 0x0Fu] ^ hi2[s >> 4u]);
        const uint8_t nx0 = static_cast<uint8_t>(x0[i] ^ p0 ^ p1);
        const uint8_t nx1 = static_cast<uint8_t>(x1[i] ^ p0 ^ p2);
        x0[i] = nx0;
        x1[i] = nx1;
        y0[i] = static_cast<uint8_t>(nx0 ^ b0);
        y1[i] = static_cast<uint8_t>(nx1 ^ b1);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_bfly_r2_inv_gf16(uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* y0,
                             uint8_t* y1,
                             uint16_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        scalar_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        scalar_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        return;
    }
    const Tower16Twiddle tw = make_gf16_twiddle(w);
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo0 = tbl.lo[tw.k0];
    const uint8_t* hi0 = tbl.hi[tw.k0];
    const uint8_t* lo1 = tbl.lo[tw.k1];
    const uint8_t* hi1 = tbl.hi[tw.k1];
    const uint8_t* lo2 = tbl.lo[tw.k2];
    const uint8_t* hi2 = tbl.hi[tw.k2];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t ox0 = x0[i];
        const uint8_t ox1 = x1[i];
        const uint8_t ny0 = static_cast<uint8_t>(ox0 ^ y0[i]);
        const uint8_t ny1 = static_cast<uint8_t>(ox1 ^ y1[i]);
        y0[i] = ny0;
        y1[i] = ny1;
        const uint8_t s = static_cast<uint8_t>(ny0 ^ ny1);
        const uint8_t p0 = static_cast<uint8_t>(lo0[ny0 & 0x0Fu] ^ hi0[ny0 >> 4u]);
        const uint8_t p1 = static_cast<uint8_t>(lo1[ny1 & 0x0Fu] ^ hi1[ny1 >> 4u]);
        const uint8_t p2 = static_cast<uint8_t>(lo2[s & 0x0Fu] ^ hi2[s >> 4u]);
        x0[i] = static_cast<uint8_t>(ox0 ^ p0 ^ p1);
        x1[i] = static_cast<uint8_t>(ox1 ^ p0 ^ p2);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_bfly_r2_fwd_gf32(uint8_t* const x[4],
                             uint8_t* const y[4],
                             uint32_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (int q = 0; q < 4; ++q) scalar_bfly_r2_fwd_gf8(x[q], y[q], w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        scalar_bfly_r2_fwd_gf16(x[0], x[1], y[0], y[1], w16, nbytes);
        scalar_bfly_r2_fwd_gf16(x[2], x[3], y[2], y[3], w16, nbytes);
        return;
    }
    const Tower32Twiddle tw = make_gf32_twiddle(w);
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t xv = gf32_pack4(x[0][i], x[1][i], x[2][i], x[3][i]);
        const uint32_t yv = gf32_pack4(y[0][i], y[1][i], y[2][i], y[3][i]);
        const uint32_t nx = xv ^ gf32_mul_twiddle(yv, tw);
        const uint32_t ny = nx ^ yv;
        for (int q = 0; q < 4; ++q) {
            x[q][i] = gf32_byte(nx, static_cast<uint32_t>(q));
            y[q][i] = gf32_byte(ny, static_cast<uint32_t>(q));
        }
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_bfly_r2_inv_gf32(uint8_t* const x[4],
                             uint8_t* const y[4],
                             uint32_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (int q = 0; q < 4; ++q) scalar_bfly_r2_inv_gf8(x[q], y[q], w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        scalar_bfly_r2_inv_gf16(x[0], x[1], y[0], y[1], w16, nbytes);
        scalar_bfly_r2_inv_gf16(x[2], x[3], y[2], y[3], w16, nbytes);
        return;
    }
    const Tower32Twiddle tw = make_gf32_twiddle(w);
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t xv = gf32_pack4(x[0][i], x[1][i], x[2][i], x[3][i]);
        const uint32_t ny = xv ^ gf32_pack4(y[0][i], y[1][i], y[2][i], y[3][i]);
        const uint32_t nx = xv ^ gf32_mul_twiddle(ny, tw);
        for (int q = 0; q < 4; ++q) {
            x[q][i] = gf32_byte(nx, static_cast<uint32_t>(q));
            y[q][i] = gf32_byte(ny, static_cast<uint32_t>(q));
        }
    }
}
}  // namespace detail
namespace {

inline void safe_copy(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    if (dst != src && len > 0u) {
        std::memcpy(dst, src, len);
    }
}

// Out-of-place R2 half-butterfly: d = sx ^ w * sy (safe for d == sx).
void scalar_lo_only_oop_gf8(uint8_t* d,
                            const uint8_t* sx,
                            const uint8_t* sy,
                            uint8_t w,
                            size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    safe_copy(d, sx, nbytes);
    scalar_mul_add_gf8(d, sy, w, nbytes);
}

void scalar_lo_only_oop_gf16(uint8_t* d0,
                             uint8_t* d1,
                             const uint8_t* sx0,
                             const uint8_t* sx1,
                             const uint8_t* sy0,
                             const uint8_t* sy1,
                             uint16_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    safe_copy(d0, sx0, nbytes);
    safe_copy(d1, sx1, nbytes);
    scalar_mul_add_gf16(d0, d1, sy0, sy1, w, nbytes);
}

void scalar_lo_only_oop_gf32(uint8_t* const d[4],
                             const uint8_t* const sx[4],
                             const uint8_t* const sy[4],
                             uint32_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    for (int q = 0; q < 4; ++q) {
        safe_copy(d[q], sx[q], nbytes);
    }
    scalar_mul_add_gf32(d, sy, w, nbytes);
}

void scalar_bfly_r2_fwd_oop_gf8(uint8_t* dx,
                                uint8_t* dy,
                                const uint8_t* sx,
                                const uint8_t* sy,
                                uint8_t w,
                                size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (dx == sx && dy == sy) {
        scalar_bfly_r2_fwd_gf8(dx, dy, w, nbytes);
        return;
    }
    if (w == 0u) {
        if (dx != sx) std::memcpy(dx, sx, nbytes);
        for (size_t i = 0u; i < nbytes; ++i) dy[i] = static_cast<uint8_t>(sx[i] ^ sy[i]);
        return;
    }
    if (w == 1u) {
        for (size_t i = 0u; i < nbytes; ++i) {
            const uint8_t ox = sx[i];
            const uint8_t oy = sy[i];
            dx[i] = static_cast<uint8_t>(ox ^ oy);
            dy[i] = ox;
        }
        return;
    }
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo = tbl.lo[w];
    const uint8_t* hi = tbl.hi[w];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t ox = sx[i];
        const uint8_t oy = sy[i];
        const uint8_t nx = static_cast<uint8_t>(ox ^ lo[oy & 0x0Fu] ^ hi[oy >> 4u]);
        dx[i] = nx;
        dy[i] = static_cast<uint8_t>(nx ^ oy);
    }
}

void scalar_bfly_r2_fwd_oop_gf16(uint8_t* dx0,
                                 uint8_t* dx1,
                                 uint8_t* dy0,
                                 uint8_t* dy1,
                                 const uint8_t* sx0,
                                 const uint8_t* sx1,
                                 const uint8_t* sy0,
                                 const uint8_t* sy1,
                                 uint16_t w,
                                 size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        scalar_bfly_r2_fwd_oop_gf8(dx0, dy0, sx0, sy0, w8, nbytes);
        scalar_bfly_r2_fwd_oop_gf8(dx1, dy1, sx1, sy1, w8, nbytes);
        return;
    }
    const Tower16Twiddle tw = make_gf16_twiddle(w);
    const auto& tbl = gf8_nibble_tables();
    const uint8_t* lo0 = tbl.lo[tw.k0];
    const uint8_t* hi0 = tbl.hi[tw.k0];
    const uint8_t* lo1 = tbl.lo[tw.k1];
    const uint8_t* hi1 = tbl.hi[tw.k1];
    const uint8_t* lo2 = tbl.lo[tw.k2];
    const uint8_t* hi2 = tbl.hi[tw.k2];
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint8_t ox0 = sx0[i];
        const uint8_t ox1 = sx1[i];
        const uint8_t oy0 = sy0[i];
        const uint8_t oy1 = sy1[i];
        const uint8_t s = static_cast<uint8_t>(oy0 ^ oy1);
        const uint8_t p0 = static_cast<uint8_t>(lo0[oy0 & 0x0Fu] ^ hi0[oy0 >> 4u]);
        const uint8_t p1 = static_cast<uint8_t>(lo1[oy1 & 0x0Fu] ^ hi1[oy1 >> 4u]);
        const uint8_t p2 = static_cast<uint8_t>(lo2[s & 0x0Fu] ^ hi2[s >> 4u]);
        const uint8_t nx0 = static_cast<uint8_t>(ox0 ^ p0 ^ p1);
        const uint8_t nx1 = static_cast<uint8_t>(ox1 ^ p0 ^ p2);
        dx0[i] = nx0;
        dx1[i] = nx1;
        dy0[i] = static_cast<uint8_t>(nx0 ^ oy0);
        dy1[i] = static_cast<uint8_t>(nx1 ^ oy1);
    }
}

void scalar_bfly_r2_fwd_oop_gf32(uint8_t* const dx[4],
                                 uint8_t* const dy[4],
                                 const uint8_t* const sx[4],
                                 const uint8_t* const sy[4],
                                 uint32_t w,
                                 size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (int q = 0; q < 4; ++q) {
            scalar_bfly_r2_fwd_oop_gf8(dx[q], dy[q], sx[q], sy[q], w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        scalar_bfly_r2_fwd_oop_gf16(dx[0], dx[1], dy[0], dy[1], sx[0], sx[1], sy[0], sy[1], w16,
                                    nbytes);
        scalar_bfly_r2_fwd_oop_gf16(dx[2], dx[3], dy[2], dy[3], sx[2], sx[3], sy[2], sy[3], w16,
                                    nbytes);
        return;
    }
    const Tower32Twiddle tw = make_gf32_twiddle(w);
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t ox = gf32_pack4(sx[0][i], sx[1][i], sx[2][i], sx[3][i]);
        const uint32_t oy = gf32_pack4(sy[0][i], sy[1][i], sy[2][i], sy[3][i]);
        const uint32_t nx = ox ^ gf32_mul_twiddle(oy, tw);
        const uint32_t ny = nx ^ oy;
        for (int q = 0; q < 4; ++q) {
            dx[q][i] = gf32_byte(nx, static_cast<uint32_t>(q));
            dy[q][i] = gf32_byte(ny, static_cast<uint32_t>(q));
        }
    }
}

// ============================================================================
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
            uint8_t* dp = dsts[r] + sb;
            const uint8_t* mrow = mat_rm + static_cast<size_t>(r) * num_src;
            if (!accumulate) {
                scalar_scale_gf8(dp, srcs[0] + sb, mrow[0], len);
                for (uint32_t c = 1u; c < num_src; ++c) {
                    scalar_mul_add_gf8(dp, srcs[c] + sb, mrow[c], len);
                }
            } else {
                for (uint32_t c = 0u; c < num_src; ++c) {
                    scalar_mul_add_gf8(dp, srcs[c] + sb, mrow[c], len);
                }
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
void scalar_matmul_gf32(PlaneRows dsts,
                        uint32_t num_dst,
                        ConstPlaneRows srcs,
                        uint32_t num_src,
                        const uint32_t* mat_rm,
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
                for (uint32_t q = 0u; q < 4u; ++q) {
                    std::memset(plane_row_ptr(dsts, q, r) + byte_begin, 0, total);
                }
            }
        }
        return;
    }
    constexpr size_t kSlab = 512u;
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(kSlab, byte_end - sb)) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t r = 0u; r < num_dst; ++r) {
            uint8_t* dp[4] = {
                plane_row_ptr(dsts, 0u, r) + sb,
                plane_row_ptr(dsts, 1u, r) + sb,
                plane_row_ptr(dsts, 2u, r) + sb,
                plane_row_ptr(dsts, 3u, r) + sb,
            };
            const uint32_t* mrow = mat_rm + static_cast<size_t>(r) * num_src;
            uint32_t c_start = 0u;
            if (!accumulate) {
                const uint8_t* sp0[4] = {
                    plane_row_ptr(srcs, 0u, 0u) + sb,
                    plane_row_ptr(srcs, 1u, 0u) + sb,
                    plane_row_ptr(srcs, 2u, 0u) + sb,
                    plane_row_ptr(srcs, 3u, 0u) + sb,
                };
                scalar_scale_gf32(dp, sp0, mrow[0], len);
                c_start = 1u;
            }
            for (uint32_t c = c_start; c < num_src; ++c) {
                const uint8_t* sp[4] = {
                    plane_row_ptr(srcs, 0u, c) + sb,
                    plane_row_ptr(srcs, 1u, c) + sb,
                    plane_row_ptr(srcs, 2u, c) + sb,
                    plane_row_ptr(srcs, 3u, c) + sb,
                };
                scalar_mul_add_gf32(dp, sp, mrow[c], len);
            }
        }
    }
}
}  // namespace detail
namespace {

// ============================================================================
// 4. Full LCH / PhiLCH Forward & Inverse Transforms (Slab-Tiled)
// ============================================================================

void scalar_fft_gf8_slab(uint8_t* p0,
                         size_t row_stride,
                         uint32_t log_n,
                         uint8_t shift,
                         size_t sb,
                         size_t len) noexcept {
    if (log_n == 0u || log_n > 8u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    for (int s = static_cast<int>(log_n) - 1; s >= 0; --s) {
        const uint32_t st = static_cast<uint32_t>(s);
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = n >> (st + 1u);
        uint8_t tw = eval_s_gf8(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint8_t>(
                    tw ^ static_cast<uint8_t>(lch_twiddle_diff(st, baseline_ctz32(g))));
            }
            const size_t base = static_cast<size_t>(g) * step;
            for (uint32_t i = 0u; i < half; ++i) {
                uint8_t* px = p0 + (base + i) * row_stride + sb;
                uint8_t* py = p0 + (base + i + half) * row_stride + sb;
                scalar_bfly_r2_fwd_gf8(px, py, tw, len);
            }
        }
    }
}

void scalar_ifft_gf8_slab(uint8_t* p0,
                          size_t row_stride,
                          uint32_t log_n,
                          uint8_t shift,
                          size_t sb,
                          size_t len) noexcept {
    if (log_n == 0u || log_n > 8u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    for (uint32_t st = 0u; st < log_n; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = n >> (st + 1u);
        uint8_t tw = eval_s_gf8(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint8_t>(
                    tw ^ static_cast<uint8_t>(lch_twiddle_diff(st, baseline_ctz32(g))));
            }
            const size_t base = static_cast<size_t>(g) * step;
            for (uint32_t i = 0u; i < half; ++i) {
                uint8_t* px = p0 + (base + i) * row_stride + sb;
                uint8_t* py = p0 + (base + i + half) * row_stride + sb;
                scalar_bfly_r2_inv_gf8(px, py, tw, len);
            }
        }
    }
}

}  // namespace
namespace detail {
void scalar_fft_gf8(uint8_t* p0,
                    size_t row_stride,
                    uint32_t log_n,
                    uint8_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 8u || byte_begin >= byte_end) return;
    const size_t slab = choose_slab_bytes(uint32_t{1u} << log_n, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(slab, byte_end - sb)) {
        scalar_fft_gf8_slab(p0, row_stride, log_n, shift, sb, min_sz(slab, byte_end - sb));
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_ifft_gf8(uint8_t* p0,
                     size_t row_stride,
                     uint32_t log_n,
                     uint8_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 8u || byte_begin >= byte_end) return;
    const size_t slab = choose_slab_bytes(uint32_t{1u} << log_n, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(slab, byte_end - sb)) {
        scalar_ifft_gf8_slab(p0, row_stride, log_n, shift, sb, min_sz(slab, byte_end - sb));
    }
}
}  // namespace detail
namespace {

void scalar_fft_gf16_slab(PlaneSlab slab,
                          uint32_t log_n,
                          uint16_t shift,
                          size_t sb,
                          size_t len) noexcept {
    if (log_n == 0u || log_n > 16u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    for (int s = static_cast<int>(log_n) - 1; s >= 0; --s) {
        const uint32_t st = static_cast<uint32_t>(s);
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = n >> (st + 1u);
        uint16_t tw = eval_s_gf16(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(
                    tw ^ static_cast<uint16_t>(lch_twiddle_diff(st, baseline_ctz32(g))));
            }
            const size_t base = static_cast<size_t>(g) * step;
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = (base + i) * slab.row_stride + sb;
                const size_t oy = (base + i + half) * slab.row_stride + sb;
                scalar_bfly_r2_fwd_gf16(slab.p[0] + ox, slab.p[1] + ox,
                                        slab.p[0] + oy, slab.p[1] + oy, tw, len);
            }
        }
    }
}

void scalar_ifft_gf16_slab(PlaneSlab slab,
                           uint32_t log_n,
                           uint16_t shift,
                           size_t sb,
                           size_t len) noexcept {
    if (log_n == 0u || log_n > 16u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    for (uint32_t st = 0u; st < log_n; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = n >> (st + 1u);
        uint16_t tw = eval_s_gf16(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(
                    tw ^ static_cast<uint16_t>(lch_twiddle_diff(st, baseline_ctz32(g))));
            }
            const size_t base = static_cast<size_t>(g) * step;
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = (base + i) * slab.row_stride + sb;
                const size_t oy = (base + i + half) * slab.row_stride + sb;
                scalar_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox,
                                        slab.p[0] + oy, slab.p[1] + oy, tw, len);
            }
        }
    }
}

}  // namespace
namespace detail {
void scalar_fft_gf16(PlaneSlab slab,
                     uint32_t log_n,
                     uint16_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        scalar_fft_gf16_slab(slab, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_ifft_gf16(PlaneSlab slab,
                      uint32_t log_n,
                      uint16_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        scalar_ifft_gf16_slab(slab, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}
}  // namespace detail
namespace {

void scalar_fft_gf32_slab(PlaneSlab slab,
                          uint32_t log_n,
                          uint32_t shift,
                          size_t sb,
                          size_t len) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim) return;
    const uint32_t n = uint32_t{1u} << log_n;
    for (int s = static_cast<int>(log_n) - 1; s >= 0; --s) {
        const uint32_t st = static_cast<uint32_t>(s);
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = n >> (st + 1u);
        uint32_t tw = eval_s_gf32(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, baseline_ctz32(g));
            }
            const size_t base = static_cast<size_t>(g) * step;
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = (base + i) * slab.row_stride + sb;
                const size_t oy = (base + i + half) * slab.row_stride + sb;
                uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                scalar_bfly_r2_fwd_gf32(px, py, tw, len);
            }
        }
    }
}

void scalar_ifft_gf32_slab(PlaneSlab slab,
                           uint32_t log_n,
                           uint32_t shift,
                           size_t sb,
                           size_t len) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim) return;
    const uint32_t n = uint32_t{1u} << log_n;
    for (uint32_t st = 0u; st < log_n; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = n >> (st + 1u);
        uint32_t tw = eval_s_gf32(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, baseline_ctz32(g));
            }
            const size_t base = static_cast<size_t>(g) * step;
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = (base + i) * slab.row_stride + sb;
                const size_t oy = (base + i + half) * slab.row_stride + sb;
                uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                scalar_bfly_r2_inv_gf32(px, py, tw, len);
            }
        }
    }
}

}  // namespace
namespace detail {
void scalar_fft_gf32(PlaneSlab slab,
                     uint32_t log_n,
                     uint32_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        scalar_fft_gf32_slab(slab, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_ifft_gf32(PlaneSlab slab,
                      uint32_t log_n,
                      uint32_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        scalar_ifft_gf32_slab(slab, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}
}  // namespace detail
namespace {

// ============================================================================
// 5. Input-Pruned Inverse LCH / PhiLCH Transforms
// ============================================================================

bool scalar_ifft_pruned_gf8_rec(uint8_t* p0,
                                size_t row_stride,
                                uint32_t cq,
                                uint8_t shift,
                                uint32_t local_base,
                                uint32_t valid_count,
                                const uint8_t* active_mask,
                                size_t sb,
                                size_t len) noexcept {
    const uint32_t size = uint32_t{1u} << cq;
    if (local_base >= valid_count) {
        return false;
    }
    if (active_mask == nullptr && local_base + size <= valid_count) {
        scalar_ifft_gf8_slab(p0, row_stride, cq, shift, sb, len);
        return true;
    }
    if (cq == 0u) {
        return (active_mask == nullptr) || (active_mask[local_base] != 0u);
    }
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint8_t hi_shift = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kTowerBasis[st]));
    const bool nz_lo = scalar_ifft_pruned_gf8_rec(
        p0, row_stride, st, shift, local_base, valid_count, active_mask, sb, len);
    const bool nz_hi = scalar_ifft_pruned_gf8_rec(
        p0 + static_cast<size_t>(half) * row_stride, row_stride, st, hi_shift,
        local_base + half, valid_count, active_mask, sb, len);
    if (!nz_lo && !nz_hi) {
        return false;
    }
    const uint8_t w = eval_s_gf8(st, shift);
    if (nz_lo && !nz_hi) {
        const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
        for (uint32_t i = 0u; i < half; ++i) {
            uint8_t* px = p0 + static_cast<size_t>(i) * row_stride + sb;
            uint8_t* py = p0 + static_cast<size_t>(i + half) * row_stride + sb;
            std::memcpy(py, px, len);
            scalar_scale_gf8(px, px, w1, len);
        }
    } else if (!nz_lo && nz_hi) {
        for (uint32_t i = 0u; i < half; ++i) {
            uint8_t* px = p0 + static_cast<size_t>(i) * row_stride + sb;
            const uint8_t* py = p0 + static_cast<size_t>(i + half) * row_stride + sb;
            scalar_scale_gf8(px, py, w, len);
        }
    } else {
        for (uint32_t i = 0u; i < half; ++i) {
            uint8_t* px = p0 + static_cast<size_t>(i) * row_stride + sb;
            uint8_t* py = p0 + static_cast<size_t>(i + half) * row_stride + sb;
            scalar_bfly_r2_inv_gf8(px, py, w, len);
        }
    }
    return true;
}

}  // namespace
namespace detail {
void scalar_ifft_pruned_gf8(uint8_t* p0,
                            size_t row_stride,
                            uint32_t log_n,
                            uint8_t shift,
                            uint32_t valid_count,
                            const uint8_t* active_mask,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (log_n > 8u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    if (active_mask == nullptr && vc == n) {
        scalar_ifft_gf8(p0, row_stride, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (!scalar_ifft_pruned_gf8_rec(p0, row_stride, log_n, shift, 0u, vc, active_mask, sb,
                                        len)) {
            for (uint32_t r = 0u; r < n; ++r) {
                std::memset(p0 + static_cast<size_t>(r) * row_stride + sb, 0, len);
            }
        }
    }
}
}  // namespace detail
namespace {

bool scalar_ifft_pruned_gf16_rec(PlaneSlab slab,
                                 uint32_t cq,
                                 uint16_t shift,
                                 uint32_t local_base,
                                 uint32_t valid_count,
                                 const uint8_t* active_mask,
                                 size_t sb,
                                 size_t len) noexcept {
    const uint32_t size = uint32_t{1u} << cq;
    if (local_base >= valid_count) {
        return false;
    }
    if (active_mask == nullptr && local_base + size <= valid_count) {
        scalar_ifft_gf16_slab(slab, cq, shift, sb, len);
        return true;
    }
    if (cq == 0u) {
        return (active_mask == nullptr) || (active_mask[local_base] != 0u);
    }
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint16_t hi_shift = static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kTowerBasis[st]));
    const bool nz_lo = scalar_ifft_pruned_gf16_rec(
        slab, st, shift, local_base, valid_count, active_mask, sb, len);
    const bool nz_hi = scalar_ifft_pruned_gf16_rec(
        slab_row_offset(slab, half), st, hi_shift, local_base + half, valid_count, active_mask, sb,
        len);
    if (!nz_lo && !nz_hi) {
        return false;
    }
    const uint16_t w = eval_s_gf16(st, shift);
    if (nz_lo && !nz_hi) {
        const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            std::memcpy(slab.p[0] + oy, slab.p[0] + ox, len);
            std::memcpy(slab.p[1] + oy, slab.p[1] + ox, len);
            scalar_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + ox, slab.p[1] + ox, w1,
                              len);
        }
    } else if (!nz_lo && nz_hi) {
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            scalar_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                              len);
        }
    } else {
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            scalar_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                    w, len);
        }
    }
    return true;
}

}  // namespace
namespace detail {
void scalar_ifft_pruned_gf16(PlaneSlab slab,
                             uint32_t log_n,
                             uint16_t shift,
                             uint32_t valid_count,
                             const uint8_t* active_mask,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    if (log_n > 16u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    if (active_mask == nullptr && vc == n) {
        scalar_ifft_gf16(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (!scalar_ifft_pruned_gf16_rec(slab, log_n, shift, 0u, vc, active_mask, sb, len)) {
            for (uint32_t r = 0u; r < n; ++r) {
                const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                std::memset(slab.p[0] + off, 0, len);
                std::memset(slab.p[1] + off, 0, len);
            }
        }
    }
}
}  // namespace detail
namespace {

bool scalar_ifft_pruned_gf32_rec(PlaneSlab slab,
                                 uint32_t cq,
                                 uint32_t shift,
                                 uint32_t local_base,
                                 uint32_t valid_count,
                                 const uint8_t* active_mask,
                                 size_t sb,
                                 size_t len) noexcept {
    const uint32_t size = uint32_t{1u} << cq;
    if (local_base >= valid_count) {
        return false;
    }
    if (active_mask == nullptr && local_base + size <= valid_count) {
        scalar_ifft_gf32_slab(slab, cq, shift, sb, len);
        return true;
    }
    if (cq == 0u) {
        return (active_mask == nullptr) || (active_mask[local_base] != 0u);
    }
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t hi_shift = shift ^ kTowerBasis[st];
    const bool nz_lo = scalar_ifft_pruned_gf32_rec(
        slab, st, shift, local_base, valid_count, active_mask, sb, len);
    const bool nz_hi = scalar_ifft_pruned_gf32_rec(
        slab_row_offset(slab, half), st, hi_shift, local_base + half, valid_count, active_mask, sb,
        len);
    if (!nz_lo && !nz_hi) {
        return false;
    }
    const uint32_t w = eval_s_gf32(st, shift);
    if (nz_lo && !nz_hi) {
        const uint32_t w1 = w ^ 1u;
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
            const uint8_t* cpx[4] = {px[0], px[1], px[2], px[3]};
            for (int q = 0; q < 4; ++q) {
                std::memcpy(slab.p[q] + oy, px[q], len);
            }
            scalar_scale_gf32(px, cpx, w1, len);
        }
    } else if (!nz_lo && nz_hi) {
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
            const uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
            scalar_scale_gf32(px, py, w, len);
        }
    } else {
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
            uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
            scalar_bfly_r2_inv_gf32(px, py, w, len);
        }
    }
    return true;
}

}  // namespace
namespace detail {
void scalar_ifft_pruned_gf32(PlaneSlab slab,
                             uint32_t log_n,
                             uint32_t shift,
                             uint32_t valid_count,
                             const uint8_t* active_mask,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    if (log_n > kMaxFftDim || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    if (active_mask == nullptr && vc == n) {
        scalar_ifft_gf32(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (!scalar_ifft_pruned_gf32_rec(slab, log_n, shift, 0u, vc, active_mask, sb, len)) {
            for (uint32_t r = 0u; r < n; ++r) {
                const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                for (int q = 0; q < 4; ++q) {
                    std::memset(slab.p[q] + off, 0, len);
                }
            }
        }
    }
}
}  // namespace detail
namespace {

// ============================================================================
// 6a. w^1 Subtree-Skipping Aligned Sub-Coset Output-Pruned FFT
// ============================================================================

}  // namespace
namespace detail {
void scalar_fft_subcoset_gf8(uint8_t* dst,
                             size_t dst_stride,
                             const uint8_t* src,
                             size_t src_stride,
                             uint32_t log_n,
                             uint32_t sub_log_n,
                             uint32_t sub_offset,
                             uint8_t shift,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    if (log_n > 8u || sub_log_n > log_n || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (sub_offset >= n || (sub_offset & ((uint32_t{1u} << sub_log_n) - 1u)) != 0u) return;
    const size_t sb_step = choose_slab_bytes(n, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            if (dst != src || dst_stride != src_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    safe_copy(dst + static_cast<size_t>(r) * dst_stride + sb,
                              src + static_cast<size_t>(r) * src_stride + sb, len);
                }
            }
            scalar_fft_gf8_slab(dst, dst_stride, log_n, shift, sb, len);
            continue;
        }
        uint8_t cur_shift = shift;
        uint32_t cur_q = log_n;
        // First compaction step: read from src, write to dst[0..half-1]
        {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint8_t w = eval_s_gf8(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w = static_cast<uint8_t>(w ^ 1u);
                cur_shift = static_cast<uint8_t>(cur_shift ^ static_cast<uint8_t>(kTowerBasis[st]));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                scalar_lo_only_oop_gf8(dst + static_cast<size_t>(i) * dst_stride + sb,
                                       src + static_cast<size_t>(i) * src_stride + sb,
                                       src + static_cast<size_t>(i + half) * src_stride + sb, w,
                                       len);
            }
            --cur_q;
        }
        while (cur_q > sub_log_n) {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint8_t w = eval_s_gf8(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w = static_cast<uint8_t>(w ^ 1u);
                cur_shift = static_cast<uint8_t>(cur_shift ^ static_cast<uint8_t>(kTowerBasis[st]));
            }
            if (w != 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    scalar_mul_add_gf8(dst + static_cast<size_t>(i) * dst_stride + sb,
                                       dst + static_cast<size_t>(i + half) * dst_stride + sb, w,
                                       len);
                }
            }
            --cur_q;
        }
        scalar_fft_gf8_slab(dst, dst_stride, sub_log_n, cur_shift, sb, len);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_fft_subcoset_gf16(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t log_n,
                              uint32_t sub_log_n,
                              uint32_t sub_offset,
                              uint16_t shift,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (log_n > 16u || sub_log_n > log_n || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (sub_offset >= n || (sub_offset & ((uint32_t{1u} << sub_log_n) - 1u)) != 0u) return;
    const size_t sb_step = choose_slab_bytes(n, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            if (dst.p[0] != src.p[0] || dst.p[1] != src.p[1] || dst.row_stride != src.row_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    safe_copy(dst.p[0] + static_cast<size_t>(r) * dst.row_stride + sb,
                              src.p[0] + static_cast<size_t>(r) * src.row_stride + sb, len);
                    safe_copy(dst.p[1] + static_cast<size_t>(r) * dst.row_stride + sb,
                              src.p[1] + static_cast<size_t>(r) * src.row_stride + sb, len);
                }
            }
            scalar_fft_gf16_slab(dst, log_n, shift, sb, len);
            continue;
        }
        uint16_t cur_shift = shift;
        uint32_t cur_q = log_n;
        {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint16_t w = eval_s_gf16(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w = static_cast<uint16_t>(w ^ 1u);
                cur_shift = static_cast<uint16_t>(cur_shift ^ static_cast<uint16_t>(kTowerBasis[st]));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * dst.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                scalar_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + ox, src.p[1] + ox,
                                        src.p[0] + oy, src.p[1] + oy, w, len);
            }
            --cur_q;
        }
        while (cur_q > sub_log_n) {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint16_t w = eval_s_gf16(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w = static_cast<uint16_t>(w ^ 1u);
                cur_shift = static_cast<uint16_t>(cur_shift ^ static_cast<uint16_t>(kTowerBasis[st]));
            }
            if (w != 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const size_t ox = static_cast<size_t>(i) * dst.row_stride + sb;
                    const size_t oy = static_cast<size_t>(i + half) * dst.row_stride + sb;
                    scalar_mul_add_gf16(dst.p[0] + ox, dst.p[1] + ox, dst.p[0] + oy, dst.p[1] + oy,
                                        w, len);
                }
            }
            --cur_q;
        }
        scalar_fft_gf16_slab(dst, sub_log_n, cur_shift, sb, len);
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_fft_subcoset_gf32(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t log_n,
                              uint32_t sub_log_n,
                              uint32_t sub_offset,
                              uint32_t shift,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (log_n > kMaxFftDim || sub_log_n > log_n || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (sub_offset >= n || (sub_offset & ((uint32_t{1u} << sub_log_n) - 1u)) != 0u) return;
    const size_t sb_step = choose_slab_bytes(n, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            if (dst.p[0] != src.p[0] || dst.p[1] != src.p[1] || dst.p[2] != src.p[2] ||
                dst.p[3] != src.p[3] || dst.row_stride != src.row_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    for (int q = 0; q < 4; ++q) {
                        safe_copy(dst.p[q] + static_cast<size_t>(r) * dst.row_stride + sb,
                                  src.p[q] + static_cast<size_t>(r) * src.row_stride + sb, len);
                    }
                }
            }
            scalar_fft_gf32_slab(dst, log_n, shift, sb, len);
            continue;
        }
        uint32_t cur_shift = shift;
        uint32_t cur_q = log_n;
        {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint32_t w = eval_s_gf32(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w ^= 1u;
                cur_shift ^= kTowerBasis[st];
            }
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * dst.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                uint8_t* dp[4] = {dst.p[0] + od, dst.p[1] + od, dst.p[2] + od, dst.p[3] + od};
                const uint8_t* spx[4] = {src.p[0] + ox, src.p[1] + ox, src.p[2] + ox, src.p[3] + ox};
                const uint8_t* spy[4] = {src.p[0] + oy, src.p[1] + oy, src.p[2] + oy, src.p[3] + oy};
                scalar_lo_only_oop_gf32(dp, spx, spy, w, len);
            }
            --cur_q;
        }
        while (cur_q > sub_log_n) {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint32_t w = eval_s_gf32(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w ^= 1u;
                cur_shift ^= kTowerBasis[st];
            }
            if (w != 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const size_t ox = static_cast<size_t>(i) * dst.row_stride + sb;
                    const size_t oy = static_cast<size_t>(i + half) * dst.row_stride + sb;
                    uint8_t* px[4] = {dst.p[0] + ox, dst.p[1] + ox, dst.p[2] + ox, dst.p[3] + ox};
                    const uint8_t* py[4] = {dst.p[0] + oy, dst.p[1] + oy, dst.p[2] + oy, dst.p[3] + oy};
                    scalar_mul_add_gf32(px, py, w, len);
                }
            }
            --cur_q;
        }
        scalar_fft_gf32_slab(dst, sub_log_n, cur_shift, sb, len);
    }
}
}  // namespace detail
namespace {

// ============================================================================
// 6b. w^1 Subtree-Skipping Arbitrary-Target Output-Pruned FFT
// ============================================================================

inline uint32_t lower_bound_u32(const uint32_t* arr, uint32_t lo, uint32_t hi, uint32_t val) noexcept {
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (arr[mid] < val) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

inline bool valid_sorted_targets(const uint32_t* targets, uint32_t num_targets, uint32_t n) noexcept {
    if (!targets || num_targets == 0u || num_targets > n) return false;
    if (targets[0] >= n) return false;
    for (uint32_t i = 1u; i < num_targets; ++i) {
        if (targets[i] <= targets[i - 1u] || targets[i] >= n) return false;
    }
    return true;
}

void scalar_fft_targets_gf8_rec(uint8_t* work,
                                size_t work_stride,
                                uint32_t cq,
                                uint8_t shift,
                                uint32_t local_base,
                                const uint32_t* targets,
                                uint32_t tb,
                                uint32_t te,
                                uint8_t* const* out_targets,
                                size_t sb,
                                size_t len) noexcept {
    if (tb >= te) return;
    if (cq == 0u) {
        safe_copy(out_targets[tb] + sb, work + sb, len);
        return;
    }
    const uint32_t size = uint32_t{1u} << cq;
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t mid = local_base + half;
    const uint32_t tm = lower_bound_u32(targets, tb, te, mid);
    const bool has_lo = (tm > tb);
    const bool has_hi = (tm < te);
    const uint8_t w = eval_s_gf8(st, shift);

    if (has_lo && !has_hi) {
        if (w != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                scalar_mul_add_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                   work + static_cast<size_t>(i + half) * work_stride + sb, w, len);
            }
        }
        scalar_fft_targets_gf8_rec(work, work_stride, st, shift, local_base, targets, tb, tm,
                                   out_targets, sb, len);
        return;
    }
    if (!has_lo && has_hi) {
        const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
        if (w1 != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                scalar_mul_add_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                   work + static_cast<size_t>(i + half) * work_stride + sb, w1,
                                   len);
            }
        }
        const uint8_t hi_shift = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kTowerBasis[st]));
        scalar_fft_targets_gf8_rec(work, work_stride, st, hi_shift, mid, targets, tm, te,
                                   out_targets, sb, len);
        return;
    }
    if ((te - tb) * 4u >= size) {
        scalar_fft_gf8_slab(work, work_stride, cq, shift, sb, len);
        for (uint32_t k = tb; k < te; ++k) {
            const uint32_t phys = targets[k] - local_base;
            safe_copy(out_targets[k] + sb, work + static_cast<size_t>(phys) * work_stride + sb, len);
        }
        return;
    }
    for (uint32_t i = 0u; i < half; ++i) {
        scalar_bfly_r2_fwd_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                               work + static_cast<size_t>(i + half) * work_stride + sb, w, len);
    }
    scalar_fft_targets_gf8_rec(work, work_stride, st, shift, local_base, targets, tb, tm,
                               out_targets, sb, len);
    const uint8_t hi_shift = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kTowerBasis[st]));
    scalar_fft_targets_gf8_rec(work + static_cast<size_t>(half) * work_stride, work_stride, st,
                               hi_shift, mid, targets, tm, te, out_targets, sb, len);
}

}  // namespace
namespace detail {
void scalar_fft_targets_gf8(uint8_t* work,
                            size_t work_stride,
                            const uint8_t* src,
                            size_t src_stride,
                            uint32_t log_n,
                            uint8_t shift,
                            const uint32_t* sorted_targets,
                            uint32_t num_targets,
                            uint8_t* const* out_targets,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (num_targets == 0u || log_n > 8u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!valid_sorted_targets(sorted_targets, num_targets, n)) return;
    const size_t sb_step = choose_slab_bytes(n, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (log_n == 0u) {
            safe_copy(out_targets[0] + sb, src + sb, len);
            continue;
        }
        const uint32_t st = log_n - 1u;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t tm = lower_bound_u32(sorted_targets, 0u, num_targets, half);
        const bool has_lo = (tm > 0u);
        const bool has_hi = (tm < num_targets);
        const uint8_t w = eval_s_gf8(st, shift);

        if (has_lo && !has_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                scalar_lo_only_oop_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                       src + static_cast<size_t>(i) * src_stride + sb,
                                       src + static_cast<size_t>(i + half) * src_stride + sb, w,
                                       len);
            }
            scalar_fft_targets_gf8_rec(work, work_stride, st, shift, 0u, sorted_targets, 0u, tm,
                                       out_targets, sb, len);
        } else if (!has_lo && has_hi) {
            const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
            for (uint32_t i = 0u; i < half; ++i) {
                scalar_lo_only_oop_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                       src + static_cast<size_t>(i) * src_stride + sb,
                                       src + static_cast<size_t>(i + half) * src_stride + sb, w1,
                                       len);
            }
            const uint8_t hi_shift = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kTowerBasis[st]));
            scalar_fft_targets_gf8_rec(work, work_stride, st, hi_shift, half, sorted_targets, tm,
                                       num_targets, out_targets, sb, len);
        } else if (num_targets * 4u >= n) {
            if (work != src || work_stride != src_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    safe_copy(work + static_cast<size_t>(r) * work_stride + sb,
                              src + static_cast<size_t>(r) * src_stride + sb, len);
                }
            }
            scalar_fft_gf8_slab(work, work_stride, log_n, shift, sb, len);
            for (uint32_t k = 0u; k < num_targets; ++k) {
                safe_copy(out_targets[k] + sb,
                          work + static_cast<size_t>(sorted_targets[k]) * work_stride + sb, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                scalar_bfly_r2_fwd_oop_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                           work + static_cast<size_t>(i + half) * work_stride + sb,
                                           src + static_cast<size_t>(i) * src_stride + sb,
                                           src + static_cast<size_t>(i + half) * src_stride + sb, w,
                                           len);
            }
            scalar_fft_targets_gf8_rec(work, work_stride, st, shift, 0u, sorted_targets, 0u, tm,
                                       out_targets, sb, len);
            const uint8_t hi_shift = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kTowerBasis[st]));
            scalar_fft_targets_gf8_rec(work + static_cast<size_t>(half) * work_stride, work_stride,
                                       st, hi_shift, half, sorted_targets, tm, num_targets,
                                       out_targets, sb, len);
        }
    }
}
}  // namespace detail
namespace {

void scalar_fft_targets_gf16_rec(PlaneSlab work,
                                 uint32_t cq,
                                 uint16_t shift,
                                 uint32_t local_base,
                                 const uint32_t* targets,
                                 uint32_t tb,
                                 uint32_t te,
                                 PlaneRows out_targets,
                                 size_t sb,
                                 size_t len) noexcept {
    if (tb >= te) return;
    if (cq == 0u) {
        safe_copy(plane_row_ptr(out_targets, 0u, tb) + sb, work.p[0] + sb, len);
        safe_copy(plane_row_ptr(out_targets, 1u, tb) + sb, work.p[1] + sb, len);
        return;
    }
    const uint32_t size = uint32_t{1u} << cq;
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t mid = local_base + half;
    const uint32_t tm = lower_bound_u32(targets, tb, te, mid);
    const bool has_lo = (tm > tb);
    const bool has_hi = (tm < te);
    const uint16_t w = eval_s_gf16(st, shift);

    if (has_lo && !has_hi) {
        if (w != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
                scalar_mul_add_gf16(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy,
                                    w, len);
            }
        }
        scalar_fft_targets_gf16_rec(work, st, shift, local_base, targets, tb, tm, out_targets, sb,
                                    len);
        return;
    }
    if (!has_lo && has_hi) {
        const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
        if (w1 != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
                scalar_mul_add_gf16(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy,
                                    w1, len);
            }
        }
        const uint16_t hi_shift = static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kTowerBasis[st]));
        scalar_fft_targets_gf16_rec(work, st, hi_shift, mid, targets, tm, te, out_targets, sb, len);
        return;
    }
    if ((te - tb) * 4u >= size) {
        scalar_fft_gf16_slab(work, cq, shift, sb, len);
        for (uint32_t k = tb; k < te; ++k) {
            const size_t off = static_cast<size_t>(targets[k] - local_base) * work.row_stride + sb;
            safe_copy(plane_row_ptr(out_targets, 0u, k) + sb, work.p[0] + off, len);
            safe_copy(plane_row_ptr(out_targets, 1u, k) + sb, work.p[1] + off, len);
        }
        return;
    }
    for (uint32_t i = 0u; i < half; ++i) {
        const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
        const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
        scalar_bfly_r2_fwd_gf16(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy, w,
                                len);
    }
    scalar_fft_targets_gf16_rec(work, st, shift, local_base, targets, tb, tm, out_targets, sb, len);
    const uint16_t hi_shift = static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kTowerBasis[st]));
    scalar_fft_targets_gf16_rec(slab_row_offset(work, half), st, hi_shift, mid, targets, tm, te,
                                out_targets, sb, len);
}

}  // namespace
namespace detail {
void scalar_fft_targets_gf16(PlaneSlab work,
                             ConstPlaneSlab src,
                             uint32_t log_n,
                             uint16_t shift,
                             const uint32_t* sorted_targets,
                             uint32_t num_targets,
                             PlaneRows out_targets,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    if (num_targets == 0u || log_n > 16u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!valid_sorted_targets(sorted_targets, num_targets, n)) return;
    const size_t sb_step = choose_slab_bytes(n, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (log_n == 0u) {
            safe_copy(plane_row_ptr(out_targets, 0u, 0u) + sb, src.p[0] + sb, len);
            safe_copy(plane_row_ptr(out_targets, 1u, 0u) + sb, src.p[1] + sb, len);
            continue;
        }
        const uint32_t st = log_n - 1u;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t tm = lower_bound_u32(sorted_targets, 0u, num_targets, half);
        const bool has_lo = (tm > 0u);
        const bool has_hi = (tm < num_targets);
        const uint16_t w = eval_s_gf16(st, shift);

        if (has_lo && !has_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                scalar_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + ox,
                                        src.p[1] + ox, src.p[0] + oy, src.p[1] + oy, w, len);
            }
            scalar_fft_targets_gf16_rec(work, st, shift, 0u, sorted_targets, 0u, tm, out_targets,
                                        sb, len);
        } else if (!has_lo && has_hi) {
            const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                scalar_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + ox,
                                        src.p[1] + ox, src.p[0] + oy, src.p[1] + oy, w1, len);
            }
            const uint16_t hi_shift = static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kTowerBasis[st]));
            scalar_fft_targets_gf16_rec(work, st, hi_shift, half, sorted_targets, tm, num_targets,
                                        out_targets, sb, len);
        } else if (num_targets * 4u >= n) {
            if (work.p[0] != src.p[0] || work.p[1] != src.p[1] ||
                work.row_stride != src.row_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    safe_copy(work.p[0] + static_cast<size_t>(r) * work.row_stride + sb,
                              src.p[0] + static_cast<size_t>(r) * src.row_stride + sb, len);
                    safe_copy(work.p[1] + static_cast<size_t>(r) * work.row_stride + sb,
                              src.p[1] + static_cast<size_t>(r) * src.row_stride + sb, len);
                }
            }
            scalar_fft_gf16_slab(work, log_n, shift, sb, len);
            for (uint32_t k = 0u; k < num_targets; ++k) {
                const size_t off = static_cast<size_t>(sorted_targets[k]) * work.row_stride + sb;
                safe_copy(plane_row_ptr(out_targets, 0u, k) + sb, work.p[0] + off, len);
                safe_copy(plane_row_ptr(out_targets, 1u, k) + sb, work.p[1] + off, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t odx = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ody = static_cast<size_t>(i + half) * work.row_stride + sb;
                const size_t osx = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t osy = static_cast<size_t>(i + half) * src.row_stride + sb;
                scalar_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
                                            work.p[1] + ody, src.p[0] + osx, src.p[1] + osx,
                                            src.p[0] + osy, src.p[1] + osy, w, len);
            }
            scalar_fft_targets_gf16_rec(work, st, shift, 0u, sorted_targets, 0u, tm, out_targets,
                                        sb, len);
            const uint16_t hi_shift = static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kTowerBasis[st]));
            scalar_fft_targets_gf16_rec(slab_row_offset(work, half), st, hi_shift, half,
                                        sorted_targets, tm, num_targets, out_targets, sb, len);
        }
    }
}
}  // namespace detail
namespace {

void scalar_fft_targets_gf32_rec(PlaneSlab work,
                                 uint32_t cq,
                                 uint32_t shift,
                                 uint32_t local_base,
                                 const uint32_t* targets,
                                 uint32_t tb,
                                 uint32_t te,
                                 PlaneRows out_targets,
                                 size_t sb,
                                 size_t len) noexcept {
    if (tb >= te) return;
    if (cq == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            safe_copy(plane_row_ptr(out_targets, q, tb) + sb, work.p[q] + sb, len);
        }
        return;
    }
    const uint32_t size = uint32_t{1u} << cq;
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t mid = local_base + half;
    const uint32_t tm = lower_bound_u32(targets, tb, te, mid);
    const bool has_lo = (tm > tb);
    const bool has_hi = (tm < te);
    const uint32_t w = eval_s_gf32(st, shift);

    if (has_lo && !has_hi) {
        if (w != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
                uint8_t* px[4] = {work.p[0] + ox, work.p[1] + ox, work.p[2] + ox, work.p[3] + ox};
                const uint8_t* py[4] = {work.p[0] + oy, work.p[1] + oy, work.p[2] + oy, work.p[3] + oy};
                scalar_mul_add_gf32(px, py, w, len);
            }
        }
        scalar_fft_targets_gf32_rec(work, st, shift, local_base, targets, tb, tm, out_targets, sb,
                                    len);
        return;
    }
    if (!has_lo && has_hi) {
        const uint32_t w1 = w ^ 1u;
        if (w1 != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
                uint8_t* px[4] = {work.p[0] + ox, work.p[1] + ox, work.p[2] + ox, work.p[3] + ox};
                const uint8_t* py[4] = {work.p[0] + oy, work.p[1] + oy, work.p[2] + oy, work.p[3] + oy};
                scalar_mul_add_gf32(px, py, w1, len);
            }
        }
        scalar_fft_targets_gf32_rec(work, st, shift ^ kTowerBasis[st], mid, targets, tm, te,
                                    out_targets, sb, len);
        return;
    }
    if ((te - tb) * 4u >= size) {
        scalar_fft_gf32_slab(work, cq, shift, sb, len);
        for (uint32_t k = tb; k < te; ++k) {
            const size_t off = static_cast<size_t>(targets[k] - local_base) * work.row_stride + sb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                safe_copy(plane_row_ptr(out_targets, q, k) + sb, work.p[q] + off, len);
            }
        }
        return;
    }
    for (uint32_t i = 0u; i < half; ++i) {
        const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
        const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
        uint8_t* px[4] = {work.p[0] + ox, work.p[1] + ox, work.p[2] + ox, work.p[3] + ox};
        uint8_t* py[4] = {work.p[0] + oy, work.p[1] + oy, work.p[2] + oy, work.p[3] + oy};
        scalar_bfly_r2_fwd_gf32(px, py, w, len);
    }
    scalar_fft_targets_gf32_rec(work, st, shift, local_base, targets, tb, tm, out_targets, sb, len);
    scalar_fft_targets_gf32_rec(slab_row_offset(work, half), st, shift ^ kTowerBasis[st], mid,
                                targets, tm, te, out_targets, sb, len);
}

}  // namespace
namespace detail {
void scalar_fft_targets_gf32(PlaneSlab work,
                             ConstPlaneSlab src,
                             uint32_t log_n,
                             uint32_t shift,
                             const uint32_t* sorted_targets,
                             uint32_t num_targets,
                             PlaneRows out_targets,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    if (num_targets == 0u || log_n > kMaxFftDim || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!valid_sorted_targets(sorted_targets, num_targets, n)) return;
    const size_t sb_step = choose_slab_bytes(n, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (log_n == 0u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                safe_copy(plane_row_ptr(out_targets, q, 0u) + sb, src.p[q] + sb, len);
            }
            continue;
        }
        const uint32_t st = log_n - 1u;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t tm = lower_bound_u32(sorted_targets, 0u, num_targets, half);
        const bool has_lo = (tm > 0u);
        const bool has_hi = (tm < num_targets);
        const uint32_t w = eval_s_gf32(st, shift);

        if (has_lo && !has_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                uint8_t* dp[4] = {work.p[0] + od, work.p[1] + od, work.p[2] + od, work.p[3] + od};
                const uint8_t* spx[4] = {src.p[0] + ox, src.p[1] + ox, src.p[2] + ox, src.p[3] + ox};
                const uint8_t* spy[4] = {src.p[0] + oy, src.p[1] + oy, src.p[2] + oy, src.p[3] + oy};
                scalar_lo_only_oop_gf32(dp, spx, spy, w, len);
            }
            scalar_fft_targets_gf32_rec(work, st, shift, 0u, sorted_targets, 0u, tm, out_targets,
                                        sb, len);
        } else if (!has_lo && has_hi) {
            const uint32_t w1 = w ^ 1u;
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                uint8_t* dp[4] = {work.p[0] + od, work.p[1] + od, work.p[2] + od, work.p[3] + od};
                const uint8_t* spx[4] = {src.p[0] + ox, src.p[1] + ox, src.p[2] + ox, src.p[3] + ox};
                const uint8_t* spy[4] = {src.p[0] + oy, src.p[1] + oy, src.p[2] + oy, src.p[3] + oy};
                scalar_lo_only_oop_gf32(dp, spx, spy, w1, len);
            }
            scalar_fft_targets_gf32_rec(work, st, shift ^ kTowerBasis[st], half, sorted_targets, tm,
                                        num_targets, out_targets, sb, len);
        } else if (num_targets * 4u >= n) {
            if (work.p[0] != src.p[0] || work.p[1] != src.p[1] || work.p[2] != src.p[2] ||
                work.p[3] != src.p[3] || work.row_stride != src.row_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    for (int q = 0; q < 4; ++q) {
                        safe_copy(work.p[q] + static_cast<size_t>(r) * work.row_stride + sb,
                                  src.p[q] + static_cast<size_t>(r) * src.row_stride + sb, len);
                    }
                }
            }
            scalar_fft_gf32_slab(work, log_n, shift, sb, len);
            for (uint32_t k = 0u; k < num_targets; ++k) {
                const size_t off = static_cast<size_t>(sorted_targets[k]) * work.row_stride + sb;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    safe_copy(plane_row_ptr(out_targets, q, k) + sb, work.p[q] + off, len);
                }
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t odx = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ody = static_cast<size_t>(i + half) * work.row_stride + sb;
                const size_t osx = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t osy = static_cast<size_t>(i + half) * src.row_stride + sb;
                uint8_t* dx[4] = {work.p[0] + odx, work.p[1] + odx, work.p[2] + odx, work.p[3] + odx};
                uint8_t* dy[4] = {work.p[0] + ody, work.p[1] + ody, work.p[2] + ody, work.p[3] + ody};
                const uint8_t* sx[4] = {src.p[0] + osx, src.p[1] + osx, src.p[2] + osx, src.p[3] + osx};
                const uint8_t* sy[4] = {src.p[0] + osy, src.p[1] + osy, src.p[2] + osy, src.p[3] + osy};
                scalar_bfly_r2_fwd_oop_gf32(dx, dy, sx, sy, w, len);
            }
            scalar_fft_targets_gf32_rec(work, st, shift, 0u, sorted_targets, 0u, tm, out_targets,
                                        sb, len);
            scalar_fft_targets_gf32_rec(slab_row_offset(work, half), st, shift ^ kTowerBasis[st],
                                        half, sorted_targets, tm, num_targets, out_targets, sb,
                                        len);
        }
    }
}
}  // namespace detail
namespace {

// ============================================================================
// 7. Online Incremental IFFT Step (ctz(idx + 1) Tournament Tree)
// ============================================================================

}  // namespace
namespace detail {
void scalar_ifft_online_step_gf8(uint8_t* p0,
                                 size_t row_stride,
                                 uint32_t idx,
                                 uint32_t max_levels,
                                 uint8_t shift,
                                 size_t byte_begin,
                                 size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= 256u) return;
    uint32_t levels = baseline_ctz32(idx + 1u);
    if (levels > max_levels) levels = max_levels;
    if (levels > 8u) levels = 8u;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint8_t w = lch_twiddle_gf8(st, shift, base);
            for (uint32_t i = 0u; i < half; ++i) {
                scalar_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + i) * row_stride + sb,
                                       p0 + static_cast<size_t>(base + i + half) * row_stride + sb,
                                       w, len);
            }
        }
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_ifft_online_step_gf16(PlaneSlab slab,
                                  uint32_t idx,
                                  uint32_t max_levels,
                                  uint16_t shift,
                                  size_t byte_begin,
                                  size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= 65536u) return;
    uint32_t levels = baseline_ctz32(idx + 1u);
    if (levels > max_levels) levels = max_levels;
    if (levels > 16u) levels = 16u;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint16_t w = lch_twiddle_gf16(st, shift, base);
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + i + half) * slab.row_stride + sb;
                scalar_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                        slab.p[1] + oy, w, len);
            }
        }
    }
}
}  // namespace detail
namespace {

}  // namespace
namespace detail {
void scalar_ifft_online_step_gf32(PlaneSlab slab,
                                  uint32_t idx,
                                  uint32_t max_levels,
                                  uint32_t shift,
                                  size_t byte_begin,
                                  size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= kMaxDomainSize) return;
    uint32_t levels = baseline_ctz32(idx + 1u);
    if (levels > max_levels) levels = max_levels;
    if (levels > kMaxFftDim) levels = kMaxFftDim;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint32_t w = lch_twiddle_gf32(st, shift, base);
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + i + half) * slab.row_stride + sb;
                uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                scalar_bfly_r2_inv_gf32(px, py, w, len);
            }
        }
    }
}
}  // namespace detail
namespace {

// ============================================================================
// 8. Zero-Multiply Cache-Oblivious Novel-Basis Formal Derivative (Any `len`)
// ============================================================================

void scalar_deriv_plane_rec(uint8_t* p0,
                            size_t row_stride,
                            uint32_t len,
                            size_t sb,
                            size_t bytes) noexcept {
    if (len == 0u) return;
    if (len == 1u) {
        std::memset(p0 + sb, 0, bytes);
        return;
    }
    const uint32_t half = uint32_t{1u} << floor_log2(len - 1u);
    const uint32_t rem = len - half;
    scalar_deriv_plane_rec(p0, row_stride, half, sb, bytes);
    for (uint32_t i = 0u; i < rem; ++i) {
        scalar_xor_buf(p0 + static_cast<size_t>(i) * row_stride + sb,
                       p0 + static_cast<size_t>(half + i) * row_stride + sb, bytes);
    }
    scalar_deriv_plane_rec(p0 + static_cast<size_t>(half) * row_stride, row_stride, rem, sb, bytes);
}

}  // namespace
namespace detail {
void scalar_deriv_novel_plane(uint8_t* p0,
                              size_t row_stride,
                              uint32_t len,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (!p0 || len == 0u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(len, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        scalar_deriv_plane_rec(p0, row_stride, len, sb, min_sz(sb_step, byte_end - sb));
    }
}
}  // namespace detail
namespace {

// ============================================================================
// 9. Element-wise 1D Field Kernels (exact log/exp-table reference)
// ============================================================================

}  // namespace

namespace detail {

void scalar_batch_inv_gf16(const uint16_t* in, uint16_t* out, size_t n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint16_t* const log_tbl = tbl.log_table;
    const uint16_t* const exp_tbl = tbl.exp_table;
    for (size_t i = 0u; i < n; ++i) {
        const uint16_t v = in[i];
        const uint16_t inv_v = exp_tbl[kMod65535 - static_cast<uint32_t>(log_tbl[v])];
        out[i] = (v == 0u) ? uint16_t{0u} : inv_v;
    }
}

// a^{-1} = conj(a) / N(a), conj(a0 + a1 v) = (a0 ^ a1) + a1 v, N = a0 (a0 ^ a1) ^ beta a1^2.
// Per element (no prefix buffer), so `out == in` is safe.
void scalar_batch_inv_gf32(const uint32_t* in, uint32_t* out, size_t n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint16_t* const log_tbl = tbl.log_table;
    const uint16_t* const exp_tbl = tbl.exp_table;
    const uint32_t log_beta = log_tbl[kTower32Beta];
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t a = in[i];
        if (a == 0u) {
            out[i] = 0u;
            continue;
        }
        const uint16_t a0 = gf32_lo16(a);
        const uint16_t a1 = gf32_hi16(a);
        const uint16_t d = static_cast<uint16_t>(a0 ^ a1);
        const uint32_t la1 = log_tbl[a1];
        const uint32_t ld = log_tbl[d];
        const uint16_t t0 = (a0 != 0u && d != 0u)
                                ? exp_tbl[static_cast<uint32_t>(log_tbl[a0]) + ld]
                                : uint16_t{0u};
        const uint16_t t1 =
            (a1 != 0u) ? exp_tbl[log_beta + ((2u * la1) % kMod65535)] : uint16_t{0u};
        const uint16_t norm = static_cast<uint16_t>(t0 ^ t1);  // != 0 for a != 0
        const uint32_t linv = kMod65535 - static_cast<uint32_t>(log_tbl[norm]);
        const uint16_t r0 = (d != 0u) ? exp_tbl[ld + linv] : uint16_t{0u};
        const uint16_t r1 = (a1 != 0u) ? exp_tbl[la1 + linv] : uint16_t{0u};
        out[i] = gf32_pack(r0, r1);
    }
}

namespace {

// y * w via log/exp with precomputed log(w) (w != 0).
inline uint16_t gf16_mul_logw(const uint16_t* log_tbl,
                              const uint16_t* exp_tbl,
                              uint16_t y,
                              uint32_t log_w) noexcept {
    return (y == 0u) ? uint16_t{0u}
                     : exp_tbl[static_cast<uint32_t>(log_tbl[y]) + log_w];
}

}  // namespace

void scalar_lch_fft_1d_gf16(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept {
    if (data == nullptr || log_n == 0u || log_n > 16u) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint16_t* const log_tbl = tbl.log_table;
    const uint16_t* const exp_tbl = tbl.exp_table;
    const uint32_t n = uint32_t{1u} << log_n;
    for (int s = static_cast<int>(log_n) - 1; s >= 0; --s) {
        const uint32_t st = static_cast<uint32_t>(s);
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        uint16_t tw = eval_s_gf16(st, shift);
        for (uint32_t g = 0u, base = 0u; base < n; ++g, base += step) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(
                    tw ^ static_cast<uint16_t>(lch_twiddle_diff(st, baseline_ctz32(g))));
            }
            uint16_t* x = data + base;
            uint16_t* y = x + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) y[i] = static_cast<uint16_t>(y[i] ^ x[i]);
                continue;
            }
            const uint32_t log_w = log_tbl[tw];
            for (uint32_t i = 0u; i < half; ++i) {
                const uint16_t yv = y[i];
                const uint16_t nx =
                    static_cast<uint16_t>(x[i] ^ gf16_mul_logw(log_tbl, exp_tbl, yv, log_w));
                x[i] = nx;
                y[i] = static_cast<uint16_t>(nx ^ yv);
            }
        }
    }
}

void scalar_lch_ifft_1d_gf16(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept {
    if (data == nullptr || log_n == 0u || log_n > 16u) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint16_t* const log_tbl = tbl.log_table;
    const uint16_t* const exp_tbl = tbl.exp_table;
    const uint32_t n = uint32_t{1u} << log_n;
    for (uint32_t st = 0u; st < log_n; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        uint16_t tw = eval_s_gf16(st, shift);
        for (uint32_t g = 0u, base = 0u; base < n; ++g, base += step) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(
                    tw ^ static_cast<uint16_t>(lch_twiddle_diff(st, baseline_ctz32(g))));
            }
            uint16_t* x = data + base;
            uint16_t* y = x + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) y[i] = static_cast<uint16_t>(y[i] ^ x[i]);
                continue;
            }
            const uint32_t log_w = log_tbl[tw];
            for (uint32_t i = 0u; i < half; ++i) {
                const uint16_t xv = x[i];
                const uint16_t ny = static_cast<uint16_t>(xv ^ y[i]);
                y[i] = ny;
                x[i] = static_cast<uint16_t>(xv ^ gf16_mul_logw(log_tbl, exp_tbl, ny, log_w));
            }
        }
    }
}

// ============================================================================
// 10. Zero-Scratch Strided Single-Point & <= 16-Row Subcoset Evaluators
// ============================================================================

namespace {

constexpr size_t kEvalStripBytes = 64u;

inline bool slab2_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}

inline bool slab2_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}

inline bool slab4_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

inline bool slab4_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

inline void combine_left_right_gf8(uint8_t* out,
                                   const uint8_t* left,
                                   const uint8_t* right,
                                   uint8_t w,
                                   size_t len) noexcept {
    if (out != left) {
        std::memcpy(out, left, len);
    }
    scalar_mul_add_gf8(out, right, w, len);
}

inline void combine_left_right_gf16(uint8_t* out0,
                                    uint8_t* out1,
                                    const uint8_t* l0,
                                    const uint8_t* l1,
                                    const uint8_t* r0,
                                    const uint8_t* r1,
                                    uint16_t w,
                                    size_t len) noexcept {
    if (out0 != l0) std::memcpy(out0, l0, len);
    if (out1 != l1) std::memcpy(out1, l1, len);
    scalar_mul_add_gf16(out0, out1, r0, r1, w, len);
}

inline void combine_left_right_gf32(uint8_t* const out[4],
                                    const uint8_t* const left[4],
                                    const uint8_t* const right[4],
                                    uint32_t w,
                                    size_t len) noexcept {
    for (uint32_t q = 0u; q < 4u; ++q) {
        if (out[q] != left[q]) std::memcpy(out[q], left[q], len);
    }
    scalar_mul_add_gf32(out, right, w, len);
}

// Radix-4 prefix fold into carry stack `stk[0..21]` (levels 2..23).
// When `is_complete_pow2`, writes final combined strip to `out` on the last group.
void fold_r4_groups_gf8(uint8_t stk[22][kEvalStripBytes],
                        uint8_t* out,
                        const uint8_t* src,
                        size_t src_stride,
                        uint32_t row_start,
                        uint32_t num_groups,
                        uint32_t complete_dim,
                        bool is_complete_pow2,
                        const uint8_t* tw,
                        size_t sb,
                        size_t len) noexcept {
    uint8_t t0[kEvalStripBytes];
    uint8_t t1[kEvalStripBytes];
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t r = row_start + (g << 2u);
        const uint8_t* r0 = src + static_cast<size_t>(r) * src_stride + sb;
        const uint8_t* r1 = src + static_cast<size_t>(r + 1u) * src_stride + sb;
        const uint8_t* r2 = src + static_cast<size_t>(r + 2u) * src_stride + sb;
        const uint8_t* r3 = src + static_cast<size_t>(r + 3u) * src_stride + sb;
        combine_left_right_gf8(t0, r0, r1, tw[0], len);
        combine_left_right_gf8(t1, r2, r3, tw[0], len);
        combine_left_right_gf8(t0, t0, t1, tw[1], len);
        const uint32_t tz = baseline_ctz32(g + 1u);
        for (uint32_t lv = 0u; lv < tz; ++lv) {
            combine_left_right_gf8(t1, stk[lv], t0, tw[2u + lv], len);
            std::memcpy(t0, t1, len);
        }
        if (is_complete_pow2 && (2u + tz == complete_dim)) {
            std::memcpy(out, t0, len);
        } else {
            std::memcpy(stk[tz], t0, len);
        }
    }
}

void fold_pow2_strip_gf8(uint8_t stk[22][kEvalStripBytes],
                         uint8_t* out,
                         const uint8_t* src,
                         size_t src_stride,
                         uint32_t row_start,
                         uint32_t dim,
                         const uint8_t* tw,
                         size_t sb,
                         size_t len) noexcept {
    if (dim == 0u) {
        std::memcpy(out, src + static_cast<size_t>(row_start) * src_stride + sb, len);
        return;
    }
    if (dim == 1u) {
        combine_left_right_gf8(out,
                               src + static_cast<size_t>(row_start) * src_stride + sb,
                               src + static_cast<size_t>(row_start + 1u) * src_stride + sb,
                               tw[0], len);
        return;
    }
    fold_r4_groups_gf8(stk, out, src, src_stride, row_start,
                       uint32_t{1u} << (dim - 2u), dim, true, tw, sb, len);
}

void fold_r4_groups_gf16(uint8_t stk[22][2][kEvalStripBytes],
                         uint8_t* out0,
                         uint8_t* out1,
                         ConstPlaneSlab src,
                         uint32_t row_start,
                         uint32_t num_groups,
                         uint32_t complete_dim,
                         bool is_complete_pow2,
                         const uint16_t* tw,
                         size_t sb,
                         size_t len) noexcept {
    uint8_t t0[2][kEvalStripBytes];
    uint8_t t1[2][kEvalStripBytes];
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t r = row_start + (g << 2u);
        const size_t o0 = static_cast<size_t>(r) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(r + 1u) * src.row_stride + sb;
        const size_t o2 = static_cast<size_t>(r + 2u) * src.row_stride + sb;
        const size_t o3 = static_cast<size_t>(r + 3u) * src.row_stride + sb;
        combine_left_right_gf16(t0[0], t0[1], src.p[0] + o0, src.p[1] + o0,
                                src.p[0] + o1, src.p[1] + o1, tw[0], len);
        combine_left_right_gf16(t1[0], t1[1], src.p[0] + o2, src.p[1] + o2,
                                src.p[0] + o3, src.p[1] + o3, tw[0], len);
        combine_left_right_gf16(t0[0], t0[1], t0[0], t0[1], t1[0], t1[1], tw[1], len);
        const uint32_t tz = baseline_ctz32(g + 1u);
        for (uint32_t lv = 0u; lv < tz; ++lv) {
            combine_left_right_gf16(t1[0], t1[1], stk[lv][0], stk[lv][1],
                                    t0[0], t0[1], tw[2u + lv], len);
            std::memcpy(t0[0], t1[0], len);
            std::memcpy(t0[1], t1[1], len);
        }
        if (is_complete_pow2 && (2u + tz == complete_dim)) {
            std::memcpy(out0, t0[0], len);
            std::memcpy(out1, t0[1], len);
        } else {
            std::memcpy(stk[tz][0], t0[0], len);
            std::memcpy(stk[tz][1], t0[1], len);
        }
    }
}

void fold_pow2_strip_gf16(uint8_t stk[22][2][kEvalStripBytes],
                          uint8_t* out0,
                          uint8_t* out1,
                          ConstPlaneSlab src,
                          uint32_t row_start,
                          uint32_t dim,
                          const uint16_t* tw,
                          size_t sb,
                          size_t len) noexcept {
    if (dim == 0u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        std::memcpy(out0, src.p[0] + o0, len);
        std::memcpy(out1, src.p[1] + o0, len);
        return;
    }
    if (dim == 1u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(row_start + 1u) * src.row_stride + sb;
        combine_left_right_gf16(out0, out1, src.p[0] + o0, src.p[1] + o0,
                                src.p[0] + o1, src.p[1] + o1, tw[0], len);
        return;
    }
    fold_r4_groups_gf16(stk, out0, out1, src, row_start,
                        uint32_t{1u} << (dim - 2u), dim, true, tw, sb, len);
}

void fold_r4_groups_gf32(uint8_t stk[22][4][kEvalStripBytes],
                         uint8_t* const out[4],
                         ConstPlaneSlab src,
                         uint32_t row_start,
                         uint32_t num_groups,
                         uint32_t complete_dim,
                         bool is_complete_pow2,
                         const uint32_t* tw,
                         size_t sb,
                         size_t len) noexcept {
    uint8_t t0[4][kEvalStripBytes];
    uint8_t t1[4][kEvalStripBytes];
    uint8_t* const pt0[4] = {t0[0], t0[1], t0[2], t0[3]};
    uint8_t* const pt1[4] = {t1[0], t1[1], t1[2], t1[3]};
    const uint8_t* const ct0[4] = {t0[0], t0[1], t0[2], t0[3]};
    const uint8_t* const ct1[4] = {t1[0], t1[1], t1[2], t1[3]};
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t r = row_start + (g << 2u);
        const size_t o0 = static_cast<size_t>(r) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(r + 1u) * src.row_stride + sb;
        const size_t o2 = static_cast<size_t>(r + 2u) * src.row_stride + sb;
        const size_t o3 = static_cast<size_t>(r + 3u) * src.row_stride + sb;
        const uint8_t* const pr0[4] = {src.p[0] + o0, src.p[1] + o0, src.p[2] + o0, src.p[3] + o0};
        const uint8_t* const pr1[4] = {src.p[0] + o1, src.p[1] + o1, src.p[2] + o1, src.p[3] + o1};
        const uint8_t* const pr2[4] = {src.p[0] + o2, src.p[1] + o2, src.p[2] + o2, src.p[3] + o2};
        const uint8_t* const pr3[4] = {src.p[0] + o3, src.p[1] + o3, src.p[2] + o3, src.p[3] + o3};
        combine_left_right_gf32(pt0, pr0, pr1, tw[0], len);
        combine_left_right_gf32(pt1, pr2, pr3, tw[0], len);
        combine_left_right_gf32(pt0, ct0, ct1, tw[1], len);
        const uint32_t tz = baseline_ctz32(g + 1u);
        for (uint32_t lv = 0u; lv < tz; ++lv) {
            const uint8_t* const pstk[4] = {stk[lv][0], stk[lv][1], stk[lv][2], stk[lv][3]};
            combine_left_right_gf32(pt1, pstk, ct0, tw[2u + lv], len);
            for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(t0[q], t1[q], len);
        }
        if (is_complete_pow2 && (2u + tz == complete_dim)) {
            for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(out[q], t0[q], len);
        } else {
            for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(stk[tz][q], t0[q], len);
        }
    }
}

void fold_pow2_strip_gf32(uint8_t stk[22][4][kEvalStripBytes],
                          uint8_t* const out[4],
                          ConstPlaneSlab src,
                          uint32_t row_start,
                          uint32_t dim,
                          const uint32_t* tw,
                          size_t sb,
                          size_t len) noexcept {
    if (dim == 0u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(out[q], src.p[q] + o0, len);
        return;
    }
    if (dim == 1u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(row_start + 1u) * src.row_stride + sb;
        const uint8_t* const pr0[4] = {src.p[0] + o0, src.p[1] + o0, src.p[2] + o0, src.p[3] + o0};
        const uint8_t* const pr1[4] = {src.p[0] + o1, src.p[1] + o1, src.p[2] + o1, src.p[3] + o1};
        combine_left_right_gf32(out, pr0, pr1, tw[0], len);
        return;
    }
    fold_r4_groups_gf32(stk, out, src, row_start,
                        uint32_t{1u} << (dim - 2u), dim, true, tw, sb, len);
}

CHEETAH_NOINLINE void scalar_eval_subcoset_small_gf8_impl(uint8_t* dst,
                                                          size_t dst_stride,
                                                          const uint8_t* src,
                                                          size_t src_stride,
                                                          uint32_t log_n,
                                                          uint32_t sub_log_n,
                                                          uint8_t z,
                                                          uint32_t shortened_log_q,
                                                          size_t byte_begin,
                                                          size_t byte_end) noexcept {
    if (log_n > 8u || sub_log_n > log_n) {
        return;
    }
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            std::memcpy(dst + static_cast<size_t>(l) * dst_stride + byte_begin,
                        src + static_cast<size_t>(l) * src_stride + byte_begin, nbytes);
        }
        scalar_fft_gf8(dst, dst_stride, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    if (log_n == 0u || log_n > 8u || sub_log_n > log_n) {
        return;
    }
    uint8_t w_all[8]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 8u; ++s) {
        w_all[s + 1u] = static_cast<uint8_t>(gf8_square(w_all[s]) ^ w_all[s]);
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    uint8_t acc[16u * kEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memset(acc + static_cast<size_t>(l) * kEvalStripBytes, 0, len);
        }
        if (!use_shortened) {
            const uint32_t d_hi = log_n - sub_log_n;
            const uint32_t num_grp = uint32_t{1u} << d_hi;
            uint8_t prod[9]{};
            for (uint32_t k = 0u; k <= d_hi; ++k) prod[k] = 1u;
            for (uint32_t a = 0u; a < num_grp; ++a) {
                const uint8_t wa = prod[0];
                if (wa != 0u) {
                    const uint32_t base = a << sub_log_n;
                    for (uint32_t l = 0u; l < m; ++l) {
                        scalar_mul_add_gf8(acc + static_cast<size_t>(l) * kEvalStripBytes,
                                           src + static_cast<size_t>(base + l) * src_stride + sb,
                                           wa, len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = baseline_ctz32(a + 1u);
                    const uint8_t nv = gf8_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
                    for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                }
            }
        } else {
            const uint32_t p = log_n - 1u;
            const uint32_t q = shortened_log_q;
            const uint32_t d_hi_p = p - sub_log_n;
            const uint32_t q_hi = q - sub_log_n;
            const uint32_t h_grp = uint32_t{1u} << d_hi_p;
            const uint32_t q_grp = uint32_t{1u} << q_hi;
            const uint8_t alpha = static_cast<uint8_t>(1u ^ w_all[p]);
            uint8_t gamma = w_all[p];
            uint8_t w_hi_tail = 1u;
            for (uint32_t s = q; s < p; ++s) {
                const uint8_t sb_sp = static_cast<uint8_t>(kTowerLchTables.s_basis[s][p]);
                gamma = gf8_mul(gamma, static_cast<uint8_t>(1u ^ sb_sp ^ w_all[s]));
                w_hi_tail = gf8_mul(w_hi_tail, w_all[s]);
            }
            const uint8_t beta_a = static_cast<uint8_t>(gf8_mul(alpha, w_hi_tail) ^ gamma);
            auto accum_band = [&](uint32_t grp_base, uint32_t cnt, uint32_t dim_w,
                                  uint8_t scale) noexcept {
                if (scale == 0u) return;
                uint8_t prod[9]{};
                for (uint32_t k = 0u; k <= dim_w; ++k) prod[k] = scale;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint8_t wj = prod[0];
                    if (wj != 0u) {
                        const uint32_t base = (grp_base + j) << sub_log_n;
                        for (uint32_t l = 0u; l < m; ++l) {
                            scalar_mul_add_gf8(acc + static_cast<size_t>(l) * kEvalStripBytes,
                                               src + static_cast<size_t>(base + l) * src_stride + sb,
                                               wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = baseline_ctz32(j + 1u);
                        const uint8_t nv = gf8_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        scalar_fft_gf8_slab(acc, kEvalStripBytes, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memcpy(dst + static_cast<size_t>(l) * dst_stride + sb,
                        acc + static_cast<size_t>(l) * kEvalStripBytes, len);
        }
        sb += len;
    }
}

CHEETAH_NOINLINE void scalar_eval_subcoset_small_gf16_impl(PlaneSlab dst,
                                                           ConstPlaneSlab src,
                                                           uint32_t log_n,
                                                           uint32_t sub_log_n,
                                                           uint16_t z,
                                                           uint32_t shortened_log_q,
                                                           size_t byte_begin,
                                                           size_t byte_end) noexcept {
    if (log_n > 16u || sub_log_n > log_n) {
        return;
    }
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + byte_begin;
            const size_t soff = static_cast<size_t>(l) * src.row_stride + byte_begin;
            std::memcpy(dst.p[0] + doff, src.p[0] + soff, nbytes);
            std::memcpy(dst.p[1] + doff, src.p[1] + soff, nbytes);
        }
        scalar_fft_gf16(dst, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint16_t w_all[16]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 16u; ++s) {
        w_all[s + 1u] = static_cast<uint16_t>(gf16_square(w_all[s]) ^ w_all[s]);
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    uint8_t acc0[16u * kEvalStripBytes];
    uint8_t acc1[16u * kEvalStripBytes];
    const PlaneSlab acc_slab = make_slab2(acc0, acc1, kEvalStripBytes);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memset(acc0 + static_cast<size_t>(l) * kEvalStripBytes, 0, len);
            std::memset(acc1 + static_cast<size_t>(l) * kEvalStripBytes, 0, len);
        }
        if (!use_shortened) {
            const uint32_t d_hi = log_n - sub_log_n;
            const uint32_t num_grp = uint32_t{1u} << d_hi;
            uint16_t prod[17]{};
            for (uint32_t k = 0u; k <= d_hi; ++k) prod[k] = 1u;
            for (uint32_t a = 0u; a < num_grp; ++a) {
                const uint16_t wa = prod[0];
                if (wa != 0u) {
                    const uint32_t base = a << sub_log_n;
                    for (uint32_t l = 0u; l < m; ++l) {
                        const size_t aoff = static_cast<size_t>(l) * kEvalStripBytes;
                        const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                        scalar_mul_add_gf16(acc0 + aoff, acc1 + aoff,
                                            src.p[0] + soff, src.p[1] + soff, wa, len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = baseline_ctz32(a + 1u);
                    const uint16_t nv = gf16_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
                    for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                }
            }
        } else {
            const uint32_t p = log_n - 1u;
            const uint32_t q = shortened_log_q;
            const uint32_t d_hi_p = p - sub_log_n;
            const uint32_t q_hi = q - sub_log_n;
            const uint32_t h_grp = uint32_t{1u} << d_hi_p;
            const uint32_t q_grp = uint32_t{1u} << q_hi;
            const uint16_t alpha = static_cast<uint16_t>(1u ^ w_all[p]);
            uint16_t gamma = w_all[p];
            uint16_t w_hi_tail = 1u;
            for (uint32_t s = q; s < p; ++s) {
                const uint16_t sb_sp = static_cast<uint16_t>(kTowerLchTables.s_basis[s][p]);
                gamma = gf16_mul(gamma, static_cast<uint16_t>(1u ^ sb_sp ^ w_all[s]));
                w_hi_tail = gf16_mul(w_hi_tail, w_all[s]);
            }
            const uint16_t beta_a = static_cast<uint16_t>(gf16_mul(alpha, w_hi_tail) ^ gamma);
            auto accum_band = [&](uint32_t grp_base, uint32_t cnt, uint32_t dim_w,
                                  uint16_t scale) noexcept {
                if (scale == 0u) return;
                uint16_t prod[17]{};
                for (uint32_t k = 0u; k <= dim_w; ++k) prod[k] = scale;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint16_t wj = prod[0];
                    if (wj != 0u) {
                        const uint32_t base = (grp_base + j) << sub_log_n;
                        for (uint32_t l = 0u; l < m; ++l) {
                            const size_t aoff = static_cast<size_t>(l) * kEvalStripBytes;
                            const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                            scalar_mul_add_gf16(acc0 + aoff, acc1 + aoff,
                                                src.p[0] + soff, src.p[1] + soff, wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = baseline_ctz32(j + 1u);
                        const uint16_t nv = gf16_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        scalar_fft_gf16_slab(acc_slab, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t aoff = static_cast<size_t>(l) * kEvalStripBytes;
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + sb;
            std::memcpy(dst.p[0] + doff, acc0 + aoff, len);
            std::memcpy(dst.p[1] + doff, acc1 + aoff, len);
        }
        sb += len;
    }
}

CHEETAH_NOINLINE void scalar_eval_subcoset_small_gf32_impl(PlaneSlab dst,
                                                           ConstPlaneSlab src,
                                                           uint32_t log_n,
                                                           uint32_t sub_log_n,
                                                           uint32_t z,
                                                           uint32_t shortened_log_q,
                                                           size_t byte_begin,
                                                           size_t byte_end) noexcept {
    if (log_n > 24u || sub_log_n > log_n) {
        return;
    }
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + byte_begin;
            const size_t soff = static_cast<size_t>(l) * src.row_stride + byte_begin;
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memcpy(dst.p[q] + doff, src.p[q] + soff, nbytes);
            }
        }
        scalar_fft_gf32(dst, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    auto mul32 = [&](uint32_t x, uint32_t y) noexcept -> uint32_t {
        return (x == 0u || y == 0u) ? 0u : gf32_mul_log_with_tables(x, y, tbl);
    };
    uint32_t w_all[24]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 24u; ++s) {
        w_all[s + 1u] = gf32_square(w_all[s]) ^ w_all[s];
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    uint8_t acc[4][16u * kEvalStripBytes];
    const PlaneSlab acc_slab = make_slab4(acc[0], acc[1], acc[2], acc[3], kEvalStripBytes);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t l = 0u; l < m; ++l) {
                std::memset(acc[q] + static_cast<size_t>(l) * kEvalStripBytes, 0, len);
            }
        }
        if (!use_shortened) {
            const uint32_t d_hi = log_n - sub_log_n;
            const uint32_t num_grp = uint32_t{1u} << d_hi;
            uint32_t prod[25]{};
            for (uint32_t k = 0u; k <= d_hi; ++k) prod[k] = 1u;
            for (uint32_t a = 0u; a < num_grp; ++a) {
                const uint32_t wa = prod[0];
                if (wa != 0u) {
                    const uint32_t base = a << sub_log_n;
                    for (uint32_t l = 0u; l < m; ++l) {
                        const size_t aoff = static_cast<size_t>(l) * kEvalStripBytes;
                        const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                        uint8_t* const dp[4] = {acc[0] + aoff, acc[1] + aoff,
                                                acc[2] + aoff, acc[3] + aoff};
                        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff,
                                                      src.p[2] + soff, src.p[3] + soff};
                        scalar_mul_add_gf32(dp, sp, wa, len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = baseline_ctz32(a + 1u);
                    const uint32_t nv = mul32(prod[tz + 1u], w_all[sub_log_n + tz]);
                    for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                }
            }
        } else {
            const uint32_t p = log_n - 1u;
            const uint32_t q_dim = shortened_log_q;
            const uint32_t d_hi_p = p - sub_log_n;
            const uint32_t q_hi = q_dim - sub_log_n;
            const uint32_t h_grp = uint32_t{1u} << d_hi_p;
            const uint32_t q_grp = uint32_t{1u} << q_hi;
            const uint32_t alpha = 1u ^ w_all[p];
            uint32_t gamma = w_all[p];
            uint32_t w_hi_tail = 1u;
            for (uint32_t s = q_dim; s < p; ++s) {
                gamma = mul32(gamma, 1u ^ kTowerLchTables.s_basis[s][p] ^ w_all[s]);
                w_hi_tail = mul32(w_hi_tail, w_all[s]);
            }
            const uint32_t beta_a = mul32(alpha, w_hi_tail) ^ gamma;
            auto accum_band = [&](uint32_t grp_base, uint32_t cnt, uint32_t dim_w,
                                  uint32_t scale) noexcept {
                if (scale == 0u) return;
                uint32_t prod[25]{};
                for (uint32_t k = 0u; k <= dim_w; ++k) prod[k] = scale;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint32_t wj = prod[0];
                    if (wj != 0u) {
                        const uint32_t base = (grp_base + j) << sub_log_n;
                        for (uint32_t l = 0u; l < m; ++l) {
                            const size_t aoff = static_cast<size_t>(l) * kEvalStripBytes;
                            const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                            uint8_t* const dp[4] = {acc[0] + aoff, acc[1] + aoff,
                                                    acc[2] + aoff, acc[3] + aoff};
                            const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff,
                                                          src.p[2] + soff, src.p[3] + soff};
                            scalar_mul_add_gf32(dp, sp, wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = baseline_ctz32(j + 1u);
                        const uint32_t nv = mul32(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        scalar_fft_gf32_slab(acc_slab, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t aoff = static_cast<size_t>(l) * kEvalStripBytes;
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + sb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memcpy(dst.p[q] + doff, acc[q] + aoff, len);
            }
        }
        sb += len;
    }
}

// Single-row fused 4-way GF(2^32) MAC: reads all 4 original inputs before storing each lane,
// guaranteeing exact parity with fused SIMD on s0 == dst (and any exact alias).
void scalar_mac4_row_slice_gf32(uint8_t* const d[4],
                                const uint8_t* const in0[4],
                                const uint8_t* const in1[4],
                                const uint8_t* const in2[4],
                                const uint8_t* const in3[4],
                                uint32_t k0,
                                uint32_t k1,
                                uint32_t k2,
                                uint32_t k3,
                                size_t nbytes) noexcept {
    if (k0 == 0u && k1 == 0u && k2 == 0u && k3 == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    const Tower32Twiddle tw0 = make_gf32_twiddle(k0);
    const Tower32Twiddle tw1 = make_gf32_twiddle(k1);
    const Tower32Twiddle tw2 = make_gf32_twiddle(k2);
    const Tower32Twiddle tw3 = make_gf32_twiddle(k3);
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t v0 =
            (k0 != 0u) ? gf32_pack4(in0[0][i], in0[1][i], in0[2][i], in0[3][i]) : 0u;
        const uint32_t v1 =
            (k1 != 0u) ? gf32_pack4(in1[0][i], in1[1][i], in1[2][i], in1[3][i]) : 0u;
        const uint32_t v2 =
            (k2 != 0u) ? gf32_pack4(in2[0][i], in2[1][i], in2[2][i], in2[3][i]) : 0u;
        const uint32_t v3 =
            (k3 != 0u) ? gf32_pack4(in3[0][i], in3[1][i], in3[2][i], in3[3][i]) : 0u;
        uint32_t acc = 0u;
        if (k0 != 0u) acc ^= (k0 == 1u) ? v0 : gf32_mul_twiddle(v0, tw0);
        if (k1 != 0u) acc ^= (k1 == 1u) ? v1 : gf32_mul_twiddle(v1, tw1);
        if (k2 != 0u) acc ^= (k2 == 1u) ? v2 : gf32_mul_twiddle(v2, tw2);
        if (k3 != 0u) acc ^= (k3 == 1u) ? v3 : gf32_mul_twiddle(v3, tw3);
        d[0][i] = gf32_byte(acc, 0u);
        d[1][i] = gf32_byte(acc, 1u);
        d[2][i] = gf32_byte(acc, 2u);
        d[3][i] = gf32_byte(acc, 3u);
    }
}

}  // namespace

CHEETAH_NOINLINE void scalar_eval_point_gf8(uint8_t* dst,
                                            const uint8_t* src,
                                            size_t src_stride,
                                            uint32_t log_n,
                                            uint8_t eval_point,
                                            uint32_t shortened_log_q,
                                            size_t byte_begin,
                                            size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 8u || dst == nullptr || src == nullptr) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        std::memcpy(dst + byte_begin, src + byte_begin, nbytes);
        return;
    }
    if (log_n == 1u) {
        combine_left_right_gf8(dst + byte_begin, src + byte_begin,
                               src + src_stride + byte_begin, eval_point, nbytes);
        return;
    }
    uint8_t tw[8]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = static_cast<uint8_t>(gf8_square(tw[s]) ^ tw[s]);
    }
    uint8_t stk[22][kEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
            fold_pow2_strip_gf8(stk, dst + sb, src, src_stride, 0u, log_n, tw, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t p = log_n - 1u;
    const uint32_t q = shortened_log_q;
    const uint32_t h = uint32_t{1u} << p;
    const uint32_t q_rows = uint32_t{1u} << q;
    const uint8_t alpha = static_cast<uint8_t>(1u ^ tw[p]);
    uint8_t gamma = tw[p];
    for (uint32_t s = q; s < p; ++s) {
        const uint8_t sb_sp = static_cast<uint8_t>(kTowerLchTables.s_basis[s][p]);
        gamma = gf8_mul(gamma, static_cast<uint8_t>(1u ^ sb_sp ^ tw[s]));
    }
    uint8_t a_total[kEvalStripBytes];
    uint8_t a_tail[kEvalStripBytes];
    uint8_t b_tail[kEvalStripBytes];
    uint8_t left1[kEvalStripBytes];
    uint8_t right1[kEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
        if (q >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw, sb, len);
            fold_pow2_strip_gf8(stk, a_tail, src, src_stride, h - q_rows, q, tw, sb, len);
            std::memcpy(a_total, a_tail, len);
            for (uint32_t lv = q; lv < p; ++lv) {
                combine_left_right_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                std::memcpy(a_total, right1, len);
            }
        } else if (q == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw, sb, len);
            }
            combine_left_right_gf8(left1,
                                   src + static_cast<size_t>(h - 4u) * src_stride + sb,
                                   src + static_cast<size_t>(h - 3u) * src_stride + sb,
                                   tw[0], len);
            combine_left_right_gf8(a_tail,
                                   src + static_cast<size_t>(h - 2u) * src_stride + sb,
                                   src + static_cast<size_t>(h - 1u) * src_stride + sb,
                                   tw[0], len);
            combine_left_right_gf8(a_total, left1, a_tail, tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                combine_left_right_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                std::memcpy(a_total, right1, len);
            }
        } else {
            if (p == 1u) {
                std::memcpy(a_tail, src + src_stride + sb, len);
                combine_left_right_gf8(a_total, src + sb, a_tail, tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false,
                                       tw, sb, len);
                }
                combine_left_right_gf8(left1,
                                       src + static_cast<size_t>(h - 4u) * src_stride + sb,
                                       src + static_cast<size_t>(h - 3u) * src_stride + sb,
                                       tw[0], len);
                std::memcpy(a_tail, src + static_cast<size_t>(h - 1u) * src_stride + sb, len);
                combine_left_right_gf8(right1,
                                       src + static_cast<size_t>(h - 2u) * src_stride + sb,
                                       a_tail, tw[0], len);
                combine_left_right_gf8(a_total, left1, right1, tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    combine_left_right_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                    std::memcpy(a_total, right1, len);
                }
            }
        }
        fold_pow2_strip_gf8(stk, b_tail, src, src_stride, 2u * h - q_rows, q, tw, sb, len);
        scalar_xor_buf(b_tail, a_tail, len);
        scalar_scale_gf8(dst + sb, a_total, alpha, len);
        scalar_mul_add_gf8(dst + sb, b_tail, gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void scalar_eval_point_gf16(uint8_t* d0,
                                             uint8_t* d1,
                                             ConstPlaneSlab src,
                                             uint32_t log_n,
                                             uint16_t eval_point,
                                             uint32_t shortened_log_q,
                                             size_t byte_begin,
                                             size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || d0 == nullptr || d1 == nullptr ||
        !slab2_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        std::memcpy(d0 + byte_begin, src.p[0] + byte_begin, nbytes);
        std::memcpy(d1 + byte_begin, src.p[1] + byte_begin, nbytes);
        return;
    }
    if (log_n == 1u) {
        combine_left_right_gf16(d0 + byte_begin, d1 + byte_begin,
                                src.p[0] + byte_begin, src.p[1] + byte_begin,
                                src.p[0] + src.row_stride + byte_begin,
                                src.p[1] + src.row_stride + byte_begin,
                                eval_point, nbytes);
        return;
    }
    uint16_t tw[16]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = static_cast<uint16_t>(gf16_square(tw[s]) ^ tw[s]);
    }
    uint8_t stk[22][2][kEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
            fold_pow2_strip_gf16(stk, d0 + sb, d1 + sb, src, 0u, log_n, tw, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t p = log_n - 1u;
    const uint32_t q = shortened_log_q;
    const uint32_t h = uint32_t{1u} << p;
    const uint32_t q_rows = uint32_t{1u} << q;
    const uint16_t alpha = static_cast<uint16_t>(1u ^ tw[p]);
    uint16_t gamma = tw[p];
    for (uint32_t s = q; s < p; ++s) {
        const uint16_t sb_sp = static_cast<uint16_t>(kTowerLchTables.s_basis[s][p]);
        gamma = gf16_mul(gamma, static_cast<uint16_t>(1u ^ sb_sp ^ tw[s]));
    }
    uint8_t a_total[2][kEvalStripBytes];
    uint8_t a_tail[2][kEvalStripBytes];
    uint8_t b_tail[2][kEvalStripBytes];
    uint8_t left1[2][kEvalStripBytes];
    uint8_t right1[2][kEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
        if (q >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            fold_pow2_strip_gf16(stk, a_tail[0], a_tail[1], src, h - q_rows, q, tw, sb, len);
            std::memcpy(a_total[0], a_tail[0], len);
            std::memcpy(a_total[1], a_tail[1], len);
            for (uint32_t lv = q; lv < p; ++lv) {
                combine_left_right_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                        a_total[0], a_total[1], tw[lv], len);
                std::memcpy(a_total[0], right1[0], len);
                std::memcpy(a_total[1], right1[1], len);
            }
        } else if (q == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            }
            const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
            const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
            const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
            const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
            combine_left_right_gf16(left1[0], left1[1], src.p[0] + om4, src.p[1] + om4,
                                    src.p[0] + om3, src.p[1] + om3, tw[0], len);
            combine_left_right_gf16(a_tail[0], a_tail[1], src.p[0] + om2, src.p[1] + om2,
                                    src.p[0] + om1, src.p[1] + om1, tw[0], len);
            combine_left_right_gf16(a_total[0], a_total[1], left1[0], left1[1],
                                    a_tail[0], a_tail[1], tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                combine_left_right_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                        a_total[0], a_total[1], tw[lv], len);
                std::memcpy(a_total[0], right1[0], len);
                std::memcpy(a_total[1], right1[1], len);
            }
        } else {
            if (p == 1u) {
                const size_t o1 = src.row_stride + sb;
                std::memcpy(a_tail[0], src.p[0] + o1, len);
                std::memcpy(a_tail[1], src.p[1] + o1, len);
                combine_left_right_gf16(a_total[0], a_total[1], src.p[0] + sb, src.p[1] + sb,
                                        a_tail[0], a_tail[1], tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false,
                                        tw, sb, len);
                }
                const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
                const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
                const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
                const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
                combine_left_right_gf16(left1[0], left1[1], src.p[0] + om4, src.p[1] + om4,
                                        src.p[0] + om3, src.p[1] + om3, tw[0], len);
                std::memcpy(a_tail[0], src.p[0] + om1, len);
                std::memcpy(a_tail[1], src.p[1] + om1, len);
                combine_left_right_gf16(right1[0], right1[1], src.p[0] + om2, src.p[1] + om2,
                                        a_tail[0], a_tail[1], tw[0], len);
                combine_left_right_gf16(a_total[0], a_total[1], left1[0], left1[1],
                                        right1[0], right1[1], tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    combine_left_right_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                            a_total[0], a_total[1], tw[lv], len);
                    std::memcpy(a_total[0], right1[0], len);
                    std::memcpy(a_total[1], right1[1], len);
                }
            }
        }
        fold_pow2_strip_gf16(stk, b_tail[0], b_tail[1], src, 2u * h - q_rows, q, tw, sb, len);
        scalar_xor_buf(b_tail[0], a_tail[0], len);
        scalar_xor_buf(b_tail[1], a_tail[1], len);
        scalar_scale_gf16(d0 + sb, d1 + sb, a_total[0], a_total[1], alpha, len);
        scalar_mul_add_gf16(d0 + sb, d1 + sb, b_tail[0], b_tail[1], gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void scalar_eval_point_gf32(uint8_t* const dst[4],
                                             ConstPlaneSlab src,
                                             uint32_t log_n,
                                             uint32_t eval_point,
                                             uint32_t shortened_log_q,
                                             size_t byte_begin,
                                             size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kMaxFftDim || dst == nullptr ||
        !slab4_valid(src)) {
        return;
    }
    uint8_t* const d[4] = {dst[0], dst[1], dst[2], dst[3]};
    if (d[0] == nullptr || d[1] == nullptr || d[2] == nullptr || d[3] == nullptr) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(d[q] + byte_begin, src.p[q] + byte_begin, nbytes);
        }
        return;
    }
    if (log_n == 1u) {
        uint8_t* const dp[4] = {d[0] + byte_begin, d[1] + byte_begin,
                                d[2] + byte_begin, d[3] + byte_begin};
        const uint8_t* const pr0[4] = {src.p[0] + byte_begin, src.p[1] + byte_begin,
                                       src.p[2] + byte_begin, src.p[3] + byte_begin};
        const size_t o1 = src.row_stride + byte_begin;
        const uint8_t* const pr1[4] = {src.p[0] + o1, src.p[1] + o1,
                                       src.p[2] + o1, src.p[3] + o1};
        combine_left_right_gf32(dp, pr0, pr1, eval_point, nbytes);
        return;
    }
    uint32_t tw[24]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = gf32_square(tw[s]) ^ tw[s];
    }
    uint8_t stk[22][4][kEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
            uint8_t* const dp[4] = {d[0] + sb, d[1] + sb, d[2] + sb, d[3] + sb};
            fold_pow2_strip_gf32(stk, dp, src, 0u, log_n, tw, sb, len);
            sb += len;
        }
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint32_t p = log_n - 1u;
    const uint32_t q_dim = shortened_log_q;
    const uint32_t h = uint32_t{1u} << p;
    const uint32_t q_rows = uint32_t{1u} << q_dim;
    const uint32_t alpha = 1u ^ tw[p];
    uint32_t gamma = tw[p];
    for (uint32_t s = q_dim; s < p; ++s) {
        const uint32_t fac = 1u ^ kTowerLchTables.s_basis[s][p] ^ tw[s];
        gamma = (gamma == 0u || fac == 0u) ? 0u : gf32_mul_log_with_tables(gamma, fac, tbl);
    }
    uint8_t a_total[4][kEvalStripBytes];
    uint8_t a_tail[4][kEvalStripBytes];
    uint8_t b_tail[4][kEvalStripBytes];
    uint8_t left1[4][kEvalStripBytes];
    uint8_t right1[4][kEvalStripBytes];
    uint8_t* const pa_tot[4] = {a_total[0], a_total[1], a_total[2], a_total[3]};
    uint8_t* const pa_tail[4] = {a_tail[0], a_tail[1], a_tail[2], a_tail[3]};
    uint8_t* const pb_tail[4] = {b_tail[0], b_tail[1], b_tail[2], b_tail[3]};
    uint8_t* const pleft1[4] = {left1[0], left1[1], left1[2], left1[3]};
    uint8_t* const pright1[4] = {right1[0], right1[1], right1[2], right1[3]};
    const uint8_t* const ca_tot[4] = {a_total[0], a_total[1], a_total[2], a_total[3]};
    const uint8_t* const ca_tail[4] = {a_tail[0], a_tail[1], a_tail[2], a_tail[3]};
    const uint8_t* const cb_tail[4] = {b_tail[0], b_tail[1], b_tail[2], b_tail[3]};
    const uint8_t* const cleft1[4] = {left1[0], left1[1], left1[2], left1[3]};
    const uint8_t* const cright1[4] = {right1[0], right1[1], right1[2], right1[3]};
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kEvalStripBytes, byte_end - sb);
        if (q_dim >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            fold_pow2_strip_gf32(stk, pa_tail, src, h - q_rows, q_dim, tw, sb, len);
            for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], a_tail[q], len);
            for (uint32_t lv = q_dim; lv < p; ++lv) {
                const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1],
                                                stk[lv - 2u][2], stk[lv - 2u][3]};
                combine_left_right_gf32(pright1, pstk, ca_tot, tw[lv], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
            }
        } else if (q_dim == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            }
            const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
            const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
            const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
            const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
            const uint8_t* const pm4[4] = {src.p[0] + om4, src.p[1] + om4, src.p[2] + om4, src.p[3] + om4};
            const uint8_t* const pm3[4] = {src.p[0] + om3, src.p[1] + om3, src.p[2] + om3, src.p[3] + om3};
            const uint8_t* const pm2[4] = {src.p[0] + om2, src.p[1] + om2, src.p[2] + om2, src.p[3] + om2};
            const uint8_t* const pm1[4] = {src.p[0] + om1, src.p[1] + om1, src.p[2] + om1, src.p[3] + om1};
            combine_left_right_gf32(pleft1, pm4, pm3, tw[0], len);
            combine_left_right_gf32(pa_tail, pm2, pm1, tw[0], len);
            combine_left_right_gf32(pa_tot, cleft1, ca_tail, tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1],
                                                stk[lv - 2u][2], stk[lv - 2u][3]};
                combine_left_right_gf32(pright1, pstk, ca_tot, tw[lv], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
            }
        } else {
            if (p == 1u) {
                const size_t o1 = src.row_stride + sb;
                const uint8_t* const pr0[4] = {src.p[0] + sb, src.p[1] + sb,
                                               src.p[2] + sb, src.p[3] + sb};
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_tail[q], src.p[q] + o1, len);
                combine_left_right_gf32(pa_tot, pr0, ca_tail, tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
                }
                const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
                const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
                const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
                const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
                const uint8_t* const pm4[4] = {src.p[0] + om4, src.p[1] + om4, src.p[2] + om4, src.p[3] + om4};
                const uint8_t* const pm3[4] = {src.p[0] + om3, src.p[1] + om3, src.p[2] + om3, src.p[3] + om3};
                const uint8_t* const pm2[4] = {src.p[0] + om2, src.p[1] + om2, src.p[2] + om2, src.p[3] + om2};
                combine_left_right_gf32(pleft1, pm4, pm3, tw[0], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_tail[q], src.p[q] + om1, len);
                combine_left_right_gf32(pright1, pm2, ca_tail, tw[0], len);
                combine_left_right_gf32(pa_tot, cleft1, cright1, tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1],
                                                    stk[lv - 2u][2], stk[lv - 2u][3]};
                    combine_left_right_gf32(pright1, pstk, ca_tot, tw[lv], len);
                    for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
                }
            }
        }
        fold_pow2_strip_gf32(stk, pb_tail, src, 2u * h - q_rows, q_dim, tw, sb, len);
        for (uint32_t q = 0u; q < 4u; ++q) scalar_xor_buf(b_tail[q], a_tail[q], len);
        uint8_t* const dp[4] = {d[0] + sb, d[1] + sb, d[2] + sb, d[3] + sb};
        scalar_scale_gf32(dp, ca_tot, alpha, len);
        scalar_mul_add_gf32(dp, cb_tail, gamma, len);
        sb += len;
    }
}

void scalar_eval_subcoset_small_gf8(uint8_t* dst,
                                    size_t dst_stride,
                                    const uint8_t* src,
                                    size_t src_stride,
                                    uint32_t log_n,
                                    uint32_t sub_log_n,
                                    uint32_t sub_offset,
                                    uint8_t shift,
                                    uint32_t shortened_log_q,
                                    size_t byte_begin,
                                    size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 8u || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || dst == nullptr || src == nullptr) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) {
        return;
    }
    const uint8_t z = static_cast<uint8_t>(shift ^ omega8(static_cast<uint8_t>(sub_offset)));
    if (sub_log_n == 0u) {
        scalar_eval_point_gf8(dst, src, src_stride, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    scalar_eval_subcoset_small_gf8_impl(dst, dst_stride, src, src_stride, log_n, sub_log_n, z,
                                        shortened_log_q, byte_begin, byte_end);
}

void scalar_eval_subcoset_small_gf16(PlaneSlab dst,
                                     ConstPlaneSlab src,
                                     uint32_t log_n,
                                     uint32_t sub_log_n,
                                     uint32_t sub_offset,
                                     uint16_t shift,
                                     uint32_t shortened_log_q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !slab2_valid(dst) || !slab2_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) {
        return;
    }
    const uint16_t z = static_cast<uint16_t>(shift ^ omega16(static_cast<uint16_t>(sub_offset)));
    if (sub_log_n == 0u) {
        scalar_eval_point_gf16(dst.p[0], dst.p[1], src, log_n, z, shortened_log_q,
                               byte_begin, byte_end);
        return;
    }
    scalar_eval_subcoset_small_gf16_impl(dst, src, log_n, sub_log_n, z, shortened_log_q,
                                         byte_begin, byte_end);
}

void scalar_eval_subcoset_small_gf32(PlaneSlab dst,
                                     ConstPlaneSlab src,
                                     uint32_t log_n,
                                     uint32_t sub_log_n,
                                     uint32_t sub_offset,
                                     uint32_t shift,
                                     uint32_t shortened_log_q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kMaxFftDim || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !slab4_valid(dst) || !slab4_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) {
        return;
    }
    const uint32_t z = shift ^ omega32(sub_offset);
    if (sub_log_n == 0u) {
        uint8_t* const drow[4] = {dst.p[0], dst.p[1], dst.p[2], dst.p[3]};
        scalar_eval_point_gf32(drow, src, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    scalar_eval_subcoset_small_gf32_impl(dst, src, log_n, sub_log_n, z, shortened_log_q,
                                         byte_begin, byte_end);
}

// ============================================================================
// 11. Sparse-Regime 1D & Row-Wise GF(2^32) Primitives (Track W-2)
// ============================================================================

void scalar_mul_vec_gf32(uint32_t* dst,
                         const uint32_t* a,
                         const uint32_t* b,
                         size_t n) noexcept {
    if (n == 0u || dst == nullptr || a == nullptr || b == nullptr) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t av = a[i];
        const uint32_t bv = b[i];
        dst[i] = (av == 0u || bv == 0u) ? 0u : gf32_mul_log_with_tables(av, bv, tbl);
    }
}

void scalar_scale_rows_gf32(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t num_rows,
                            const uint32_t* coeffs,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr ||
        !slab4_valid(dst) || !slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        uint8_t* const dp[4] = {dst.p[0] + doff, dst.p[1] + doff,
                                dst.p[2] + doff, dst.p[3] + doff};
        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff,
                                      src.p[2] + soff, src.p[3] + soff};
        scalar_scale_gf32(dp, sp, coeffs[r], nbytes);
    }
}

void scalar_mul_add_rows_gf32(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t num_rows,
                              const uint32_t* coeffs,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr ||
        !slab4_valid(dst) || !slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        uint8_t* const dp[4] = {dst.p[0] + doff, dst.p[1] + doff,
                                dst.p[2] + doff, dst.p[3] + doff};
        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff,
                                      src.p[2] + soff, src.p[3] + soff};
        scalar_mul_add_gf32(dp, sp, coeffs[r], nbytes);
    }
}

void scalar_mac4_rows_gf32(PlaneSlab dst,
                           ConstPlaneSlab s0,
                           ConstPlaneSlab s1,
                           ConstPlaneSlab s2,
                           ConstPlaneSlab s3,
                           uint32_t num_rows,
                           const uint32_t* c0,
                           const uint32_t* c1,
                           const uint32_t* c2,
                           const uint32_t* c3,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end ||
        !slab4_valid(dst) || !slab4_valid(s0) || !slab4_valid(s1) ||
        !slab4_valid(s2) || !slab4_valid(s3) ||
        c0 == nullptr || c1 == nullptr || c2 == nullptr || c3 == nullptr) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t od = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t o0 = static_cast<size_t>(r) * s0.row_stride + byte_begin;
        const size_t o1 = static_cast<size_t>(r) * s1.row_stride + byte_begin;
        const size_t o2 = static_cast<size_t>(r) * s2.row_stride + byte_begin;
        const size_t o3 = static_cast<size_t>(r) * s3.row_stride + byte_begin;
        uint8_t* const dp[4] = {dst.p[0] + od, dst.p[1] + od, dst.p[2] + od, dst.p[3] + od};
        const uint8_t* const p0[4] = {s0.p[0] + o0, s0.p[1] + o0, s0.p[2] + o0, s0.p[3] + o0};
        const uint8_t* const p1[4] = {s1.p[0] + o1, s1.p[1] + o1, s1.p[2] + o1, s1.p[3] + o1};
        const uint8_t* const p2[4] = {s2.p[0] + o2, s2.p[1] + o2, s2.p[2] + o2, s2.p[3] + o2};
        const uint8_t* const p3[4] = {s3.p[0] + o3, s3.p[1] + o3, s3.p[2] + o3, s3.p[3] + o3};
        scalar_mac4_row_slice_gf32(dp, p0, p1, p2, p3, c0[r], c1[r], c2[r], c3[r], nbytes);
    }
}

void scalar_mac4_dual_rows_gf32(PlaneSlab dst,
                                ConstPlaneSlab s0,
                                ConstPlaneSlab s1,
                                ConstPlaneSlab s2,
                                ConstPlaneSlab s3,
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
    if (num_rows == 0u || w == 0u || w > r_off ||
        r_off > (std::numeric_limits<size_t>::max() - w) ||
        !slab4_valid(dst) || !slab4_valid(s0) || !slab4_valid(s1) ||
        !slab4_valid(s2) || !slab4_valid(s3) ||
        cL0 == nullptr || cL1 == nullptr || cL2 == nullptr || cL3 == nullptr ||
        cR0 == nullptr || cR1 == nullptr || cR2 == nullptr || cR3 == nullptr) {
        return;
    }
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t od = static_cast<size_t>(r) * dst.row_stride;
        const size_t o0 = static_cast<size_t>(r) * s0.row_stride;
        const size_t o1 = static_cast<size_t>(r) * s1.row_stride;
        const size_t o2 = static_cast<size_t>(r) * s2.row_stride;
        const size_t o3 = static_cast<size_t>(r) * s3.row_stride;
        // Left slice [0, w)
        {
            uint8_t* const dp[4] = {dst.p[0] + od, dst.p[1] + od, dst.p[2] + od, dst.p[3] + od};
            const uint8_t* const p0[4] = {s0.p[0] + o0, s0.p[1] + o0, s0.p[2] + o0, s0.p[3] + o0};
            const uint8_t* const p1[4] = {s1.p[0] + o1, s1.p[1] + o1, s1.p[2] + o1, s1.p[3] + o1};
            const uint8_t* const p2[4] = {s2.p[0] + o2, s2.p[1] + o2, s2.p[2] + o2, s2.p[3] + o2};
            const uint8_t* const p3[4] = {s3.p[0] + o3, s3.p[1] + o3, s3.p[2] + o3, s3.p[3] + o3};
            scalar_mac4_row_slice_gf32(dp, p0, p1, p2, p3,
                                       cL0[r], cL1[r], cL2[r], cL3[r], w);
        }
        // Right slice [r_off, r_off + w)
        {
            uint8_t* const dp[4] = {dst.p[0] + od + r_off, dst.p[1] + od + r_off,
                                    dst.p[2] + od + r_off, dst.p[3] + od + r_off};
            const uint8_t* const p0[4] = {s0.p[0] + o0 + r_off, s0.p[1] + o0 + r_off,
                                          s0.p[2] + o0 + r_off, s0.p[3] + o0 + r_off};
            const uint8_t* const p1[4] = {s1.p[0] + o1 + r_off, s1.p[1] + o1 + r_off,
                                          s1.p[2] + o1 + r_off, s1.p[3] + o1 + r_off};
            const uint8_t* const p2[4] = {s2.p[0] + o2 + r_off, s2.p[1] + o2 + r_off,
                                          s2.p[2] + o2 + r_off, s2.p[3] + o2 + r_off};
            const uint8_t* const p3[4] = {s3.p[0] + o3 + r_off, s3.p[1] + o3 + r_off,
                                          s3.p[2] + o3 + r_off, s3.p[3] + o3 + r_off};
            scalar_mac4_row_slice_gf32(dp, p0, p1, p2, p3,
                                       cR0[r], cR1[r], cR2[r], cR3[r], w);
        }
    }
}

}  // namespace detail

namespace {

constexpr KernelTable kScalarKernelTable{
    IsaLevel::Scalar,
    "Scalar",
    &scalar_xor_buf,
    &scalar_apply_affine_gf8,
    &scalar_scale_gf8,
    &scalar_mul_add_gf8,
    &scalar_scale_gf16,
    &scalar_mul_add_gf16,
    &scalar_scale_gf32,
    &scalar_mul_add_gf32,
    &scalar_bfly_r2_fwd_gf8,
    &scalar_bfly_r2_inv_gf8,
    &scalar_bfly_r2_fwd_gf16,
    &scalar_bfly_r2_inv_gf16,
    &scalar_bfly_r2_fwd_gf32,
    &scalar_bfly_r2_inv_gf32,
    &scalar_matmul_gf8,
    &scalar_matmul_gf16,
    &scalar_matmul_gf32,
    &scalar_fft_gf8,
    &scalar_ifft_gf8,
    &scalar_fft_gf16,
    &scalar_ifft_gf16,
    &scalar_fft_gf32,
    &scalar_ifft_gf32,
    &scalar_ifft_pruned_gf8,
    &scalar_ifft_pruned_gf16,
    &scalar_ifft_pruned_gf32,
    &scalar_fft_subcoset_gf8,
    &scalar_fft_subcoset_gf16,
    &scalar_fft_subcoset_gf32,
    &scalar_fft_targets_gf8,
    &scalar_fft_targets_gf16,
    &scalar_fft_targets_gf32,
    &scalar_ifft_online_step_gf8,
    &scalar_ifft_online_step_gf16,
    &scalar_ifft_online_step_gf32,
    &scalar_deriv_novel_plane,
    &detail::scalar_batch_inv_gf16,
    &detail::scalar_batch_inv_gf32,
    &detail::scalar_lch_fft_1d_gf16,
    &detail::scalar_lch_ifft_1d_gf16,
    &detail::scalar_eval_point_gf8,
    &detail::scalar_eval_point_gf16,
    &detail::scalar_eval_point_gf32,
    &detail::scalar_eval_subcoset_small_gf8,
    &detail::scalar_eval_subcoset_small_gf16,
    &detail::scalar_eval_subcoset_small_gf32,
    &detail::scalar_mul_vec_gf32,
    &detail::scalar_scale_rows_gf32,
    &detail::scalar_mul_add_rows_gf32,
    &detail::scalar_mac4_rows_gf32,
    &detail::scalar_mac4_dual_rows_gf32,
};

static_assert(detail::kernel_table_slots_complete(kScalarKernelTable),
              "kScalarKernelTable must explicitly initialize all KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kScalarKernelTable) == kKernelTableSlotCount,
              "kScalarKernelTable must classify all 51 slots as scalar");

consteval KernelTable make_bad_core_bfly_scalar_table_ce() noexcept {
    KernelTable bad = kScalarKernelTable;
    bad.bfly_r2_fwd_gf8 = bad.bfly_r2_inv_gf8;
    return bad;
}
static_assert(!detail::kernel_table_no_cross_slot_scalar(make_bad_core_bfly_scalar_table_ce()),
              "Core-slot cross-slot scalar substitution must fail kernel_table_no_cross_slot_scalar");
static_assert(!detail::kernel_table_slots_complete(make_bad_core_bfly_scalar_table_ce()),
              "Core-slot cross-slot scalar substitution must fail kernel_table_slots_complete");

consteval KernelTable make_bad_ext_lch_scalar_table_ce() noexcept {
    KernelTable bad = kScalarKernelTable;
    bad.lch_fft_1d_gf16 = bad.lch_ifft_1d_gf16;
    return bad;
}
static_assert(!detail::kernel_table_no_cross_slot_scalar(make_bad_ext_lch_scalar_table_ce()),
              "Ext-slot cross-slot scalar substitution must fail kernel_table_no_cross_slot_scalar");
static_assert(!detail::kernel_table_slots_complete(make_bad_ext_lch_scalar_table_ce()),
              "Ext-slot cross-slot scalar substitution must fail kernel_table_slots_complete");

}  // namespace

namespace detail {

const KernelTable& get_kernels_scalar() noexcept {
    return kScalarKernelTable;
}

}  // namespace detail

}  // namespace serval
