// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Baseline ARMv8.0-A ASIMD NEON (`vqtbl1q_u8` + `veorq_u8`) v2_stream compute leaves
// covering M2-DEC, R4, T32, and T64.
// Strictly portable ARMv8.0-A: ZERO EOR3/SHA3, ZERO CRYPTO/AES/PMULL64, ZERO SVE/SME,
// ZERO COMDAT, ZERO weak FUNC, ZERO .init_array.

#include "internal/cheetah_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#if (defined(__aarch64__) || defined(_M_ARM64))

#if (!defined(CHEETAH_RATELESS_NEON_TARGET_SPECIFIC) || (CHEETAH_RATELESS_NEON_TARGET_SPECIFIC != 1)) && \
    ((!defined(__APPLE__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) || \
                              defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_ATOMICS))) || \
     (!(defined(__APPLE__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)) && \
      (defined(__ARM_FEATURE_SHA3) || defined(__ARM_FEATURE_SHA512) || defined(__ARM_FEATURE_DOTPROD) || \
       defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_FML))) || \
     defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) || defined(__ARM_FEATURE_MATMUL_INT8) || \
     defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_SVE) || \
     defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME))
# error "v2_stream_neon.cpp: portable ARM64 builds must target baseline ARMv8.0-A ASIMD (no +sha3/+crypto/+lse/SVE/SME)"
#endif

#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

namespace {

struct NeonNibbleOps {
    using Vec = uint8x16_t;
    using Vec16 = uint8x16_t;
    static constexpr size_t kW = 16u;
    static constexpr uint32_t kLanes16 = 1u;
    static constexpr bool kLargeRegFile = true;  // AArch64 has 32 architectural v0..v31 registers!
    static constexpr bool kHasMaskedTail = false;

    struct Lut {
        uint8x16_t lo;
        uint8x16_t hi;
    };
    struct Split {
        uint8x16_t lo;
        uint8x16_t hi;
    };

    static CHEETAH_FORCE_INLINE Lut load_lut(const uint8_t* lo, const uint8_t* hi) noexcept {
        return Lut{vld1q_u8(lo), vld1q_u8(hi)};
    }
    static CHEETAH_FORCE_INLINE Lut load_lut_streamed(const uint8_t* lo, const uint8_t* hi) noexcept {
        return load_lut(lo, hi);
    }
    static CHEETAH_FORCE_INLINE Lut load_lut_lanes(const uint8_t* const lo_p[1],
                                                   const uint8_t* const hi_p[1]) noexcept {
        return load_lut(lo_p[0], hi_p[0]);
    }
    static CHEETAH_FORCE_INLINE Vec loadu(const uint8_t* p) noexcept { return vld1q_u8(p); }
    static CHEETAH_FORCE_INLINE void storeu(uint8_t* p, Vec v) noexcept { vst1q_u8(p, v); }
    static CHEETAH_FORCE_INLINE Vec zero() noexcept { return vdupq_n_u8(0u); }
    static CHEETAH_FORCE_INLINE Vec vxor(Vec a, Vec b) noexcept { return veorq_u8(a, b); }
    // Strictly baseline ARMv8.0-A 2-instruction EOR (NO SHA3 EOR3!).
    static CHEETAH_FORCE_INLINE Vec vxor3(Vec a, Vec b, Vec c) noexcept {
        return veorq_u8(veorq_u8(a, b), c);
    }
    static CHEETAH_FORCE_INLINE Split split(Vec x) noexcept {
        const Vec m0f = vdupq_n_u8(0x0Fu);
        return Split{vandq_u8(x, m0f), vshrq_n_u8(x, 4)};
    }
    static CHEETAH_FORCE_INLINE Split split_xor(const Split& a, const Split& b) noexcept {
        return Split{veorq_u8(a.lo, b.lo), veorq_u8(a.hi, b.hi)};
    }
    static CHEETAH_FORCE_INLINE Vec mul_split(const Split& s, const Lut& l) noexcept {
        return veorq_u8(vqtbl1q_u8(l.lo, s.lo), vqtbl1q_u8(l.hi, s.hi));
    }
    static CHEETAH_FORCE_INLINE Vec madd_split(Vec acc, const Split& s, const Lut& l) noexcept {
        return veorq_u8(acc, mul_split(s, l));
    }
    static CHEETAH_FORCE_INLINE void madd_split_both(Vec& a0, Vec& a1, const Split& s, const Lut& l) noexcept {
        const Vec m = mul_split(s, l);
        a0 = veorq_u8(a0, m);
        a1 = veorq_u8(a1, m);
    }
    static CHEETAH_FORCE_INLINE void prefetch_r(const uint8_t* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(p, 0, 3);
#else
        (void)p;
#endif
    }

    static CHEETAH_FORCE_INLINE Vec load_pkt_lanes16(const uint8_t* const* srcs, uint32_t, size_t off) noexcept {
        return vld1q_u8(srcs[0] + off);
    }
    static CHEETAH_FORCE_INLINE Vec load_pkt_lanes8(const uint8_t* const* srcs, uint32_t, size_t off) noexcept {
        return vcombine_u8(vld1_u8(srcs[0] + off), vdup_n_u8(0u));
    }
    static CHEETAH_FORCE_INLINE Vec16 hsum_lanes16(Vec v) noexcept { return v; }
    static CHEETAH_FORCE_INLINE Vec16 loadu16(const uint8_t* p) noexcept { return vld1q_u8(p); }
    static CHEETAH_FORCE_INLINE void storeu16(uint8_t* p, Vec16 v) noexcept { vst1q_u8(p, v); }
    static CHEETAH_FORCE_INLINE Vec16 pack_lo64(Vec16 a, Vec16 b) noexcept {
        return vcombine_u8(vget_low_u8(a), vget_low_u8(b));
    }
    static CHEETAH_FORCE_INLINE Vec16 vxor16(Vec16 a, Vec16 b) noexcept { return veorq_u8(a, b); }
};

#include "internal/v2_stream/v2_stream_nibble_impl.hpp"

}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_neon(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf32_64b<NeonNibbleOps>(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf32_64b_indexed_neon(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf32_64b_indexed<NeonNibbleOps>(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf32_64b_neon(uint8_t* dst, const uint8_t* src, uint32_t c32, bool accumulate) noexcept {
    impl_tiny_scale_gf32_64b<NeonNibbleOps>(dst, src, c32, accumulate);
}
void tiny_dot_gf64_64b_neon(uint8_t* dst, const uint8_t* const* srcs, const uint64_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf64_64b<NeonNibbleOps>(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf64_64b_indexed_neon(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf64_64b_indexed<NeonNibbleOps>(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf64_64b_neon(uint8_t* dst, const uint8_t* src, uint64_t c64, bool accumulate) noexcept {
    impl_tiny_scale_gf64_64b<NeonNibbleOps>(dst, src, c64, accumulate);
}
void stream_dot_gf16_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf16_1dst<NeonNibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_m2_eval_cache_neon(uint8_t* dst, const uint8_t* cache_base, uint32_t A, uint32_t d, const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes) noexcept {
    impl_stream_m2_eval_cache<NeonNibbleOps>(dst, cache_base, A, d, c8_vec, w16_vec, coded_bytes);
}
void stream_m2_eval_cache_cm_d5_neon(uint8_t* dst, const uint8_t* cache_base, uint32_t A, const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes) noexcept {
    impl_stream_m2_eval_cache_cm_d5<NeonNibbleOps>(dst, cache_base, A, c8_vec, w16_vec, coded_bytes);
}
void stream_batch_mul_add_gf16_neon(uint8_t* const* dsts, const uint8_t* const* srcs, const uint16_t* c16s, uint64_t init_mask, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_batch_mul_add_gf16<NeonNibbleOps>(dsts, srcs, c16s, init_mask, cnt, coded_bytes);
}
void stream_r4_add_d_gf8_neon(uint8_t* bank_base, const uint8_t* src, const uint8_t* c8s, uint32_t init_mask, uint32_t d, size_t coded_bytes) noexcept {
    impl_stream_r4_add_d_gf8<NeonNibbleOps>(bank_base, src, c8s, init_mask, d, coded_bytes);
}
void stream_r4_fold_class_gf8_neon(uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    impl_stream_r4_fold_class_gf8<NeonNibbleOps>(class_base, d, rho_pows, coded_bytes);
}
void stream_r4_add_src_fused_neon(uint8_t* raw_p, uint8_t* mom_base, uint8_t* old_delay, uint8_t* new_delay, const uint8_t* data, uint8_t z_s, uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_fused<NeonNibbleOps>(raw_p, mom_base, old_delay, new_delay, data, z_s, ev_c16, in_c16, coded_bytes);
}
void stream_r4_add_src_r0_fused_neon(uint8_t* raw_p, uint8_t* mom_base, uint8_t* ev_dst, uint8_t* in_dst, const uint8_t* data, uint8_t z_s, uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_r0_fused<NeonNibbleOps>(raw_p, mom_base, ev_dst, in_dst, data, z_s, ev_c16, in_c16, coded_bytes);
}
void stream_m2_rebuild_chunk_neon(uint8_t* cache_base, uint8_t* mom_base, uint32_t m_mom, const uint8_t* const* srcs, const uint8_t* dst_bins, const uint16_t* c16s, const uint8_t* z8s, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_m2_rebuild_chunk<NeonNibbleOps>(cache_base, mom_base, m_mom, srcs, dst_bins, c16s, z8s, cnt, coded_bytes);
}
void stream_m2_patch_pair_unfolded_neon(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* const* srcs_a, const uint8_t* const* srcs_b, const uint8_t* dst_bins_a, const uint8_t* dst_bins_b, const uint16_t* c16s_a, const uint16_t* c16s_b, const uint8_t* z8s, uint32_t pair_cnt, size_t coded_bytes) noexcept {
    impl_stream_m2_patch_pair_unfolded<NeonNibbleOps>(cache_base, mom_base, srcs_a, srcs_b, dst_bins_a, dst_bins_b, c16s_a, c16s_b, z8s, pair_cnt, coded_bytes);
}
void stream_m2_patch_folded_d5_neon(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* rho_pows, const uint8_t* const* srcs, const uint8_t* dst_as, const uint8_t* dst_ks, const uint16_t* c16s, const uint8_t* z8s, uint32_t pair_cnt, uint32_t total_cnt, size_t coded_bytes) noexcept {
    impl_stream_m2_patch_folded_d5<NeonNibbleOps>(cache_base, mom_base, rho_pows, srcs, dst_as, dst_ks, c16s, z8s, pair_cnt, total_cnt, coded_bytes);
}
void stream_dot_gf32_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf32_1dst<NeonNibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_mul_add_gf32_1src_neon(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint32_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf32_1src<NeonNibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
void stream_uep_sr4_gf8_neon(uint8_t* sr_cache, size_t slot_stride, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_uep_sr4_gf8<NeonNibbleOps>(sr_cache, slot_stride, srcs, cnt, coded_bytes);
}
void stream_uep_sr6_gf8_neon(uint8_t* sr_cache, size_t slot_stride, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_uep_sr6_gf8<NeonNibbleOps>(sr_cache, slot_stride, srcs, cnt, coded_bytes);
}
void stream_uep_dot_gf32_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t plane_stride, size_t q_simd, bool accumulate) noexcept {
    impl_stream_uep_dot_gf32_1dst<NeonNibbleOps>(dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}
#endif

}  // namespace serval::v2::stream

#endif
