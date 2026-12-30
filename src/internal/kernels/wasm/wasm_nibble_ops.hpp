#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#if !defined(__wasm_simd128__)
# error "The WebAssembly SIMD128 kernel TUs require -msimd128"
#endif

#include "internal/serval_compiler.hpp"

#include <cstddef>
#include <cstdint>
#include <wasm_simd128.h>

namespace {

struct WasmNibbleOps {
    using Vec = v128_t;
    static constexpr size_t kW = sizeof(Vec);

    struct Lut { Vec lo, hi; };
    struct Split { Vec lo, hi; };

    static SERVAL_FORCE_INLINE Vec loadu(const uint8_t* p) noexcept { return wasm_v128_load(p); }
    static SERVAL_FORCE_INLINE void storeu(uint8_t* p, Vec v) noexcept { wasm_v128_store(p, v); }
    static SERVAL_FORCE_INLINE Vec zero() noexcept { return wasm_i8x16_splat(0); }
    static SERVAL_FORCE_INLINE Vec vxor(Vec a, Vec b) noexcept { return wasm_v128_xor(a, b); }
    static SERVAL_FORCE_INLINE Vec vxor3(Vec a, Vec b, Vec c) noexcept { return vxor(vxor(a, b), c); }

    static SERVAL_FORCE_INLINE Vec swizzle(Vec tbl, Vec idx) noexcept {
#if defined(__wasm_relaxed_simd__)
        return wasm_i8x16_relaxed_swizzle(tbl, idx);
#else
        return wasm_i8x16_swizzle(tbl, idx);
#endif
    }

    static SERVAL_FORCE_INLINE Lut load_lut(const uint8_t* lo, const uint8_t* hi) noexcept {
        return {loadu(lo), loadu(hi)};
    }
    static SERVAL_FORCE_INLINE Split split(Vec x) noexcept {
        const Vec mask = wasm_i8x16_splat(15);
        return {wasm_v128_and(x, mask), wasm_u8x16_shr(x, 4)};
    }
    static SERVAL_FORCE_INLINE Split split_xor(Split a, Split b) noexcept {
        return {vxor(a.lo, b.lo), vxor(a.hi, b.hi)};
    }
    static SERVAL_FORCE_INLINE Vec mul_split(Split s, Lut l) noexcept {
        return vxor(swizzle(l.lo, s.lo), swizzle(l.hi, s.hi));
    }
    static SERVAL_FORCE_INLINE Vec madd_split(Vec acc, Split s, Lut l) noexcept {
        return vxor(acc, mul_split(s, l));
    }
    static SERVAL_FORCE_INLINE void madd_split_both(Vec& acc0, Vec& acc1, Split s, Lut l) noexcept {
        const Vec product = mul_split(s, l);
        acc0 = vxor(acc0, product);
        acc1 = vxor(acc1, product);
    }
};

}  // namespace
