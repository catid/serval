// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/kernels/wasm/wasm_nibble_ops.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>

namespace {

// One 16-byte plane per vector. Use the narrow schedules for V8 on x86-64.
struct WasmStreamOps : WasmNibbleOps {
    using Vec16 = Vec;
    static constexpr uint32_t kLanes16 = 1u;
    static constexpr bool kLargeRegFile = false;
    static constexpr bool kHasMaskedTail = false;
    static SERVAL_FORCE_INLINE void deinterleave4_store(uint8_t* dst4, const uint8_t* s) noexcept {
        const v128_t a = wasm_v128_load(s + 0u);
        const v128_t b = wasm_v128_load(s + 16u);
        const v128_t c = wasm_v128_load(s + 32u);
        const v128_t d = wasm_v128_load(s + 48u);
        const v128_t ev01 = wasm_i8x16_shuffle(a, b, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const v128_t od01 = wasm_i8x16_shuffle(a, b, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        const v128_t ev23 = wasm_i8x16_shuffle(c, d, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const v128_t od23 = wasm_i8x16_shuffle(c, d, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        wasm_v128_store(dst4 + 0u, wasm_i8x16_shuffle(ev01, ev23, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
        wasm_v128_store(dst4 + 16u, wasm_i8x16_shuffle(od01, od23, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
        wasm_v128_store(dst4 + 32u, wasm_i8x16_shuffle(ev01, ev23, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
        wasm_v128_store(dst4 + 48u, wasm_i8x16_shuffle(od01, od23, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
    }

    static SERVAL_FORCE_INLINE void deinterleave_u02_w13_pair(const uint8_t* s32, Vec& u02, Vec& w13) noexcept {
        const v128_t a = wasm_v128_load(s32 + 0u);
        const v128_t b = wasm_v128_load(s32 + 16u);
        u02 = wasm_i8x16_shuffle(a, b, 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
        w13 = wasm_i8x16_shuffle(a, b, 2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
    }
    static SERVAL_FORCE_INLINE void unscramble_02(Vec acc_a, Vec acc_b, Vec& y0, Vec& y2) noexcept {
        y0 = wasm_i8x16_shuffle(acc_a, acc_b, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        y2 = wasm_i8x16_shuffle(acc_a, acc_b, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    }

    static SERVAL_FORCE_INLINE Lut load_lut_streamed(const uint8_t* lo, const uint8_t* hi) noexcept {
        return load_lut(lo, hi);
    }

    static SERVAL_FORCE_INLINE Lut load_lut_lanes(const uint8_t* const* lo,
                                                  const uint8_t* const* hi) noexcept {
        return load_lut(lo[0], hi[0]);
    }

    static SERVAL_FORCE_INLINE void prefetch_r(const uint8_t*) noexcept {}

    static SERVAL_FORCE_INLINE Vec load_pkt_lanes16(const uint8_t* const* srcs, uint32_t,
                                                    size_t off) noexcept {
        return loadu(srcs[0] + off);
    }

    static SERVAL_FORCE_INLINE Vec hsum_lanes16(Vec v) noexcept { return v; }
    static SERVAL_FORCE_INLINE Vec loadu16(const uint8_t* p) noexcept { return loadu(p); }
    static SERVAL_FORCE_INLINE void storeu16(uint8_t* p, Vec v) noexcept { storeu(p, v); }
    static SERVAL_FORCE_INLINE Vec vxor16(Vec a, Vec b) noexcept { return vxor(a, b); }
};

// For GF(2^32), hoisting tables and combining the planes in pairs
// reduces repeated swizzle setup in the tiny and Cauchy loops.
struct WasmGf32Ops : WasmStreamOps {
    static constexpr bool kLargeRegFile = true;
};

#include "internal/v2_stream/v2_stream_nibble_impl.hpp"

}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs,
                                    uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf32_64b<WasmGf32Ops>(dst, srcs, coeffs, cnt, accumulate);
}

void tiny_dot_gf32_64b_indexed_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx,
                                            uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf32_64b_indexed<WasmGf32Ops>(dst, srcs, z_idx, cnt, accumulate);
}

void tiny_scale_gf32_64b_wasm_simd128(uint8_t* dst, const uint8_t* src, uint32_t c32,
                                      bool accumulate) noexcept {
    impl_tiny_scale_gf32_64b<WasmGf32Ops>(dst, src, c32, accumulate);
}

void stream_dot_gf16_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs,
                                       uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf16_1dst<WasmStreamOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

void stream_v3_eval_cache_wasm_simd128(uint8_t* dst, const uint8_t* wire_or_null, uint8_t* crt_base, const uint8_t* const* crt_ptrs_or_null, const uint8_t* crt_coeffs, uint32_t crt_cnt, uint8_t* mom_base, const uint16_t* wm16, const uint8_t* const* patch_srcs, const uint16_t* patch_s0, const uint16_t* patch_s1, const uint16_t* patch_s2, const uint16_t* patch_yp4, uint32_t patch_cnt, size_t coded_bytes, bool reverse_strips) noexcept {
    impl_stream_v3_eval_cache<WasmStreamOps>(dst, wire_or_null, crt_base, crt_ptrs_or_null, crt_coeffs, crt_cnt, mom_base, wm16, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes, reverse_strips);
}
void stream_v3_add_src_slide_wasm_simd128(uint8_t* raw_p, uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2, uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2, uint8_t* mom_base, const uint8_t* data, const uint16_t* ev_ypows4, const uint16_t* in_ypows4, size_t coded_bytes) noexcept {
    impl_stream_v3_add_src_slide<WasmStreamOps>(raw_p, ev_b0, ev_b1, ev_b2, in_b0, in_b1, in_b2, mom_base, data, ev_ypows4, in_ypows4, coded_bytes);
}
void stream_v3_patch_cache_batch_wasm_simd128(uint8_t* crt_base, uint8_t* mom_base, const uint8_t* const* srcs, const uint16_t* slot0s, const uint16_t* slot1s, const uint16_t* slot2s, const uint16_t* ypows4_flat, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_v3_patch_cache_batch<WasmStreamOps>(crt_base, mom_base, srcs, slot0s, slot1s, slot2s, ypows4_flat, cnt, coded_bytes);
}
void stream_dot_gf8_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf8_1dst<WasmStreamOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_xor_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_xor_1dst<WasmStreamOps>(dst, srcs, cnt, coded_bytes, accumulate);
}
void stream_xor3_buf_wasm_simd128(uint8_t* dst, const uint8_t* src_a, const uint8_t* src_b, size_t coded_bytes) noexcept {
    impl_stream_xor3_buf<WasmStreamOps>(dst, src_a, src_b, coded_bytes);
}
void stream_scale_gf8_1src_wasm_simd128(uint8_t* dst, const uint8_t* src, uint8_t c8, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_scale_gf8_1src<WasmStreamOps>(dst, src, c8, coded_bytes, accumulate);
}
void stream_mul_add_gf8_1src_wasm_simd128(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint8_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf8_1src<WasmStreamOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_scale_gf16_1src_wasm_simd128(uint8_t* dst, const uint8_t* src, uint16_t c16, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_scale_gf16_1src<WasmStreamOps>(dst, src, c16, coded_bytes, accumulate);
}
void stream_mul_add_gf16_1src_wasm_simd128(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint16_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf16_1src<WasmStreamOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

void stream_dot_gf32_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs,
                                       uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf32_1dst<WasmGf32Ops>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

void stream_mul_add_gf32_1src_wasm_simd128(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src,
                                           const uint32_t* coeffs, size_t coded_bytes,
                                           bool accumulate) noexcept {
    impl_stream_mul_add_gf32_1src<WasmGf32Ops>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

void stream_uep_dot_gf32_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs,
                                           uint32_t cnt, size_t plane_stride, size_t q_simd,
                                           bool accumulate) noexcept {
    impl_stream_uep_dot_gf32_1dst<WasmGf32Ops>(dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}

void stream_uep_gf8_to_gf32_dot_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs,
                                                  const uint16_t* src_qsimd8, const uint32_t* coeffs,
                                                  uint32_t cnt, size_t dst_plane_stride, size_t dst_qwire,
                                                  bool accumulate) noexcept {
    impl_stream_uep_gf8_to_gf32_dot_1dst<WasmStreamOps>(
        dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
}

void stream_deinterleave2_wasm_simd128(uint8_t* p0, uint8_t* p1, const uint8_t* src,
                                       size_t n_pairs) noexcept {
    size_t k = 0u;
    for (; n_pairs - k >= 16u; k += 16u) {
        const v128_t a = wasm_v128_load(src + 2u * k);
        const v128_t b = wasm_v128_load(src + 2u * k + 16u);
        wasm_v128_store(p0 + k,
                        wasm_i8x16_shuffle(a, b, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
        wasm_v128_store(p1 + k,
                        wasm_i8x16_shuffle(a, b, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
    }
    for (; k < n_pairs; ++k) {
        p0[k] = src[2u * k];
        p1[k] = src[2u * k + 1u];
    }
}

void stream_deinterleave4_wasm_simd128(uint8_t* d0, uint8_t* d1, uint8_t* d2, uint8_t* d3,
                                       const uint8_t* src, size_t n_quads) noexcept {
    size_t k = 0u;
    for (; k + 16u <= n_quads; k += 16u) {
        const uint8_t* const s = src + (k << 2u);
        const v128_t a = wasm_v128_load(s + 0u);
        const v128_t b = wasm_v128_load(s + 16u);
        const v128_t c = wasm_v128_load(s + 32u);
        const v128_t d = wasm_v128_load(s + 48u);
        const v128_t ev01 = wasm_i8x16_shuffle(a, b, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const v128_t od01 = wasm_i8x16_shuffle(a, b, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        const v128_t ev23 = wasm_i8x16_shuffle(c, d, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const v128_t od23 = wasm_i8x16_shuffle(c, d, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        wasm_v128_store(d0 + k, wasm_i8x16_shuffle(ev01, ev23, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
        wasm_v128_store(d1 + k, wasm_i8x16_shuffle(od01, od23, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
        wasm_v128_store(d2 + k, wasm_i8x16_shuffle(ev01, ev23, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
        wasm_v128_store(d3 + k, wasm_i8x16_shuffle(od01, od23, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
    }
    for (; k < n_quads; ++k) {
        const size_t b = k << 2u;
        d0[k] = src[b + 0u];
        d1[k] = src[b + 1u];
        d2[k] = src[b + 2u];
        d3[k] = src[b + 3u];
    }
}

void stream_interleave2_wasm_simd128(uint8_t* dst, const uint8_t* p0,
                                     const uint8_t* p1, size_t n_blocks16) noexcept {
    for (size_t b = 0u; b < n_blocks16; ++b) {
        const v128_t a = wasm_v128_load(p0 + (b << 4u));
        const v128_t c = wasm_v128_load(p1 + (b << 4u));
        const v128_t lo = wasm_i8x16_shuffle(a, c, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const v128_t hi = wasm_i8x16_shuffle(a, c, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        wasm_v128_store(dst + (b << 5u), lo);
        wasm_v128_store(dst + (b << 5u) + 16u, hi);
    }
}

void stream_interleave4_wasm_simd128(uint8_t* dst, const uint8_t* d0, const uint8_t* d1,
                                     const uint8_t* d2, const uint8_t* d3, size_t n_blocks16) noexcept {
    for (size_t b = 0u; b < n_blocks16; ++b) {
        const v128_t v0 = wasm_v128_load(d0 + (b << 4u));
        const v128_t v1 = wasm_v128_load(d1 + (b << 4u));
        const v128_t v2 = wasm_v128_load(d2 + (b << 4u));
        const v128_t v3 = wasm_v128_load(d3 + (b << 4u));
        const v128_t a_lo = wasm_i8x16_shuffle(v0, v1, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const v128_t a_hi = wasm_i8x16_shuffle(v0, v1, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        const v128_t b_lo = wasm_i8x16_shuffle(v2, v3, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const v128_t b_hi = wasm_i8x16_shuffle(v2, v3, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        wasm_v128_store(dst + (b << 6u) +  0u, wasm_i8x16_shuffle(a_lo, b_lo, 0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23));
        wasm_v128_store(dst + (b << 6u) + 16u, wasm_i8x16_shuffle(a_lo, b_lo, 8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31));
        wasm_v128_store(dst + (b << 6u) + 32u, wasm_i8x16_shuffle(a_hi, b_hi, 0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23));
        wasm_v128_store(dst + (b << 6u) + 48u, wasm_i8x16_shuffle(a_hi, b_hi, 8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31));
    }
}


void stream_uep_xor_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs,
                               uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    nibble_stream_uep_xor_1dst<WasmStreamOps>(dst, srcs, cnt, nbytes, accumulate);
}


void stream_uep_gf8_varlen_dot_1dst_wasm_simd128(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, const uint8_t* coeffs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    nibble_stream_uep_gf8_varlen_dot_1dst<WasmStreamOps>(
        dst, srcs, src_qsimd8, coeffs, cnt, nbytes, accumulate);
}


bool stream_is_zero_buf_wasm_simd128(const uint8_t* p, size_t n) noexcept {
    v128_t a0 = wasm_i8x16_splat(0), a1 = wasm_i8x16_splat(0);
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        a0 = wasm_v128_or(a0, wasm_v128_or(wasm_v128_load(p + i), wasm_v128_load(p + i + 16u)));
        a1 = wasm_v128_or(a1, wasm_v128_or(wasm_v128_load(p + i + 32u), wasm_v128_load(p + i + 48u)));
    }
    v128_t acc = wasm_v128_or(a0, a1);
    for (; i + 16u <= n; i += 16u) acc = wasm_v128_or(acc, wasm_v128_load(p + i));
    if (wasm_v128_any_true(acc)) return false;
    uint8_t tail = 0u;
    for (; i < n; ++i) tail = static_cast<uint8_t>(tail | p[i]);
    return tail == 0u;
}

}  // namespace serval::v2::stream
