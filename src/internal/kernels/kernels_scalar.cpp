// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA Scalar compute kernels (reference & fallback).
// Compiled WITHOUT -mavx2 or -mgfni. Zero heap allocations, zero exceptions, zero RTTI.

#if defined(__SSSE3__) || defined(__PCLMUL__) || defined(__AVX__) || defined(__AVX2__) || \
    defined(__GFNI__) || defined(__AVX512F__)
# error "src/internal/kernels/kernels_scalar.cpp must be compiled at strict baseline ISA"
#endif

#include "kernels/kernels.hpp"
#include "cheetah_compiler.hpp"
#include "cheetah_rateless/tower.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace serval {

namespace {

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

// ============================================================================
// 2. Standalone Radix-2 LCH Butterflies
// ============================================================================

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
                    tw ^ static_cast<uint8_t>(lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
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
                    tw ^ static_cast<uint8_t>(lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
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
                    tw ^ static_cast<uint16_t>(lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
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
                    tw ^ static_cast<uint16_t>(lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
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
                tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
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
                tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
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

// ============================================================================
// 6a. w^1 Subtree-Skipping Aligned Sub-Coset Output-Pruned FFT
// ============================================================================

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

// ============================================================================
// 7. Online Incremental IFFT Step (ctz(idx + 1) Tournament Tree)
// ============================================================================

void scalar_ifft_online_step_gf8(uint8_t* p0,
                                 size_t row_stride,
                                 uint32_t idx,
                                 uint32_t max_levels,
                                 uint8_t shift,
                                 size_t byte_begin,
                                 size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= 256u) return;
    uint32_t levels = static_cast<uint32_t>(std::countr_zero(idx + 1u));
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

void scalar_ifft_online_step_gf16(PlaneSlab slab,
                                  uint32_t idx,
                                  uint32_t max_levels,
                                  uint16_t shift,
                                  size_t byte_begin,
                                  size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= 65536u) return;
    uint32_t levels = static_cast<uint32_t>(std::countr_zero(idx + 1u));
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

void scalar_ifft_online_step_gf32(PlaneSlab slab,
                                  uint32_t idx,
                                  uint32_t max_levels,
                                  uint32_t shift,
                                  size_t byte_begin,
                                  size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= kMaxDomainSize) return;
    uint32_t levels = static_cast<uint32_t>(std::countr_zero(idx + 1u));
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

const KernelTable kScalarKernelTable{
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
};

}  // namespace

namespace detail {

const KernelTable& get_kernels_scalar() noexcept {
    return kScalarKernelTable;
}

}  // namespace detail

}  // namespace serval
