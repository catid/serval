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

void stream_m2_eval_cache_wasm_simd128(uint8_t* dst, const uint8_t* cache_base, uint32_t A, uint32_t d,
                                       const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes,
                                       size_t cache_stride) noexcept {
    impl_stream_m2_eval_cache<WasmStreamOps>(dst, cache_base, A, d, c8_vec, w16_vec, coded_bytes,
                                             cache_stride);
}

void stream_m2_eval_cache_cm_d5_wasm_simd128(uint8_t* dst, const uint8_t* cache_base, uint32_t A,
                                             const uint8_t* c8_vec, const uint16_t* w16_vec,
                                             size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_eval_cache_cm_d5<WasmStreamOps>(dst, cache_base, A, c8_vec, w16_vec, coded_bytes,
                                                   cache_stride);
}

void stream_batch_mul_add_gf16_wasm_simd128(uint8_t* const* dsts, const uint8_t* const* srcs,
                                            const uint16_t* c16s, uint64_t init_mask, uint32_t cnt,
                                            size_t coded_bytes) noexcept {
    impl_stream_batch_mul_add_gf16<WasmStreamOps>(dsts, srcs, c16s, init_mask, cnt, coded_bytes);
}

void stream_r4_add_d_gf8_wasm_simd128(uint8_t* bank_base, const uint8_t* src, const uint8_t* c8s,
                                      uint32_t init_mask, uint32_t d, size_t coded_bytes) noexcept {
    impl_stream_r4_add_d_gf8<WasmStreamOps>(bank_base, src, c8s, init_mask, d, coded_bytes);
}

void stream_r4_fold_class_gf8_wasm_simd128(uint8_t* class_base, uint32_t d, const uint8_t* rho_pows,
                                           size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_r4_fold_class_gf8<WasmStreamOps>(class_base, d, rho_pows, coded_bytes, cache_stride);
}

void stream_r4_add_src_fused_wasm_simd128(uint8_t* raw_p, uint8_t* mom_base, uint8_t* old_delay,
                                          uint8_t* new_delay, const uint8_t* data, uint8_t z_s,
                                          uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_fused<WasmStreamOps>(raw_p, mom_base, old_delay, new_delay, data, z_s, ev_c16,
                                                in_c16, coded_bytes);
}

void stream_r4_add_src_r0_fused_wasm_simd128(uint8_t* raw_p, uint8_t* mom_base, uint8_t* ev_dst,
                                             uint8_t* in_dst, const uint8_t* data, uint8_t z_s,
                                             uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_r0_fused<WasmStreamOps>(raw_p, mom_base, ev_dst, in_dst, data, z_s, ev_c16, in_c16,
                                                   coded_bytes);
}

void stream_m2_rebuild_chunk_wasm_simd128(uint8_t* cache_base, uint8_t* mom_base, uint32_t m_mom,
                                          const uint8_t* const* srcs, const uint8_t* dst_bins,
                                          const uint16_t* c16s, const uint8_t* z8s, uint32_t cnt,
                                          size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_rebuild_chunk<WasmStreamOps>(cache_base, mom_base, m_mom, srcs, dst_bins, c16s, z8s, cnt,
                                                coded_bytes, cache_stride);
}

void stream_m2_patch_pair_unfolded_wasm_simd128(uint8_t* cache_base, uint8_t* mom_base,
                                                const uint8_t* const* srcs_a, const uint8_t* const* srcs_b,
                                                const uint8_t* dst_bins_a, const uint8_t* dst_bins_b,
                                                const uint16_t* c16s_a, const uint16_t* c16s_b,
                                                const uint8_t* z8s, uint32_t pair_cnt, size_t coded_bytes,
                                                size_t cache_stride) noexcept {
    impl_stream_m2_patch_pair_unfolded<WasmStreamOps>(cache_base, mom_base, srcs_a, srcs_b, dst_bins_a,
                                                      dst_bins_b, c16s_a, c16s_b, z8s, pair_cnt, coded_bytes,
                                                      cache_stride);
}

void stream_m2_patch_folded_d5_wasm_simd128(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* rho_pows,
                                            const uint8_t* const* srcs, const uint8_t* dst_as,
                                            const uint8_t* dst_ks, const uint16_t* c16s, const uint8_t* z8s,
                                            uint32_t pair_cnt, uint32_t total_cnt, size_t coded_bytes,
                                            size_t cache_stride) noexcept {
    impl_stream_m2_patch_folded_d5<WasmStreamOps>(cache_base, mom_base, rho_pows, srcs, dst_as, dst_ks, c16s,
                                                  z8s, pair_cnt, total_cnt, coded_bytes, cache_stride);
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

}  // namespace serval::v2::stream
