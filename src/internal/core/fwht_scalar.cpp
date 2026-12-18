// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA scalar end-around-carry FWHT mod 255 & mod 65535,
// runtime dispatchers, XOR-convolution, and locator evaluation helpers.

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
# error "src/internal/core/fwht_scalar.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/internal/core/fwht_scalar.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
#endif

#ifndef CHEETAH_RATELESS_HAS_FWHT_AVX512
# define CHEETAH_RATELESS_HAS_FWHT_AVX512 0
#endif
#ifndef CHEETAH_RATELESS_HAS_FWHT_NEON
# define CHEETAH_RATELESS_HAS_FWHT_NEON 0
#endif

#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/tower.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace serval {

void fwht_mod255_scalar(uint32_t* data, size_t n) noexcept {
    if (!data || n == 0u || !is_pow2_size(n)) {
        return;
    }
    for (size_t i = 0u; i < n; ++i) {
        data[i] = canon_mod255(data[i]);
    }
    if (n == 1u) {
        return;
    }
    for (size_t dist = 1u; dist < n; dist <<= 1u) {
        const size_t step = dist << 1u;
        for (size_t base = 0u; base < n; base += step) {
            uint32_t* pa = data + base;
            uint32_t* pb = pa + dist;
            for (size_t j = 0u; j < dist; ++j) {
                const uint32_t a = pa[j];
                const uint32_t b = pb[j];
                pa[j] = add_mod255(a, b);
                pb[j] = sub_mod255(a, b);
            }
        }
    }
}

void fwht_mod65535_scalar(uint32_t* data, size_t n) noexcept {
    if (!data || n == 0u || !is_pow2_size(n)) {
        return;
    }
    for (size_t i = 0u; i < n; ++i) {
        data[i] = canon_mod65535(data[i]);
    }
    if (n == 1u) {
        return;
    }
    for (size_t dist = 1u; dist < n; dist <<= 1u) {
        const size_t step = dist << 1u;
        for (size_t base = 0u; base < n; base += step) {
            uint32_t* pa = data + base;
            uint32_t* pb = pa + dist;
            for (size_t j = 0u; j < dist; ++j) {
                const uint32_t a = pa[j];
                const uint32_t b = pb[j];
                pa[j] = add_mod65535(a, b);
                pb[j] = sub_mod65535(a, b);
            }
        }
    }
}

namespace {

inline bool is_right_shifted_overlap_u32(const uint32_t* dst,
                                         const uint32_t* rhs,
                                         size_t n) noexcept {
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t r_addr = reinterpret_cast<uintptr_t>(rhs);
    return (r_addr < d_addr) && (((d_addr - r_addr) >> 2u) < n);
}

}  // namespace

void mul_mod255_array_scalar(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    if (!dst || !rhs || n == 0u) {
        return;
    }
    if (is_right_shifted_overlap_u32(dst, rhs, n)) {
        for (size_t i = n; i-- > 0u;) {
            dst[i] = mul_mod255(canon_mod255(dst[i]), canon_mod255(rhs[i]));
        }
        return;
    }
    for (size_t i = 0u; i < n; ++i) {
        dst[i] = mul_mod255(canon_mod255(dst[i]), canon_mod255(rhs[i]));
    }
}

void mul_mod65535_array_scalar(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    if (!dst || !rhs || n == 0u) {
        return;
    }
    if (is_right_shifted_overlap_u32(dst, rhs, n)) {
        for (size_t i = n; i-- > 0u;) {
            dst[i] = mul_mod65535(canon_mod65535(dst[i]), canon_mod65535(rhs[i]));
        }
        return;
    }
    for (size_t i = 0u; i < n; ++i) {
        dst[i] = mul_mod65535(canon_mod65535(dst[i]), canon_mod65535(rhs[i]));
    }
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if !defined(CHEETAH_RATELESS_HAS_X86_SIMD)
void fwht_mod255_avx2(uint32_t* data, size_t n) noexcept {
    fwht_mod255_scalar(data, n);
}

void fwht_mod65535_avx2(uint32_t* data, size_t n) noexcept {
    fwht_mod65535_scalar(data, n);
}

void mul_mod255_array_avx2(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    mul_mod255_array_scalar(dst, rhs, n);
}

void mul_mod65535_array_avx2(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    mul_mod65535_array_scalar(dst, rhs, n);
}
#endif

#if !CHEETAH_RATELESS_HAS_FWHT_AVX512
void fwht_mod255_avx512(uint32_t* data, size_t n) noexcept {
# if defined(CHEETAH_RATELESS_HAS_X86_SIMD)
    if (isa_supported(IsaLevel::Avx2)) {
        fwht_mod255_avx2(data, n);
        return;
    }
# endif
    fwht_mod255_scalar(data, n);
}

void fwht_mod65535_avx512(uint32_t* data, size_t n) noexcept {
# if defined(CHEETAH_RATELESS_HAS_X86_SIMD)
    if (isa_supported(IsaLevel::Avx2)) {
        fwht_mod65535_avx2(data, n);
        return;
    }
# endif
    fwht_mod65535_scalar(data, n);
}

void mul_mod255_array_avx512(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
# if defined(CHEETAH_RATELESS_HAS_X86_SIMD)
    if (isa_supported(IsaLevel::Avx2)) {
        mul_mod255_array_avx2(dst, rhs, n);
        return;
    }
# endif
    mul_mod255_array_scalar(dst, rhs, n);
}

void mul_mod65535_array_avx512(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
# if defined(CHEETAH_RATELESS_HAS_X86_SIMD)
    if (isa_supported(IsaLevel::Avx2)) {
        mul_mod65535_array_avx2(dst, rhs, n);
        return;
    }
# endif
    mul_mod65535_array_scalar(dst, rhs, n);
}
#endif
#endif  // x86_64 / x86

#if defined(__aarch64__) || defined(_M_ARM64)
#if !CHEETAH_RATELESS_HAS_FWHT_NEON
void fwht_mod255_neon(uint32_t* data, size_t n) noexcept {
    fwht_mod255_scalar(data, n);
}

void fwht_mod65535_neon(uint32_t* data, size_t n) noexcept {
    fwht_mod65535_scalar(data, n);
}

void mul_mod255_array_neon(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    mul_mod255_array_scalar(dst, rhs, n);
}

void mul_mod65535_array_neon(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    mul_mod65535_array_scalar(dst, rhs, n);
}
#endif
#endif  // aarch64

void fwht_mod255(uint32_t* data, size_t n) noexcept {
    if (!data || n == 0u || !is_pow2_size(n)) {
        return;
    }
#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
    const IsaLevel isa = active_isa();
# if CHEETAH_RATELESS_HAS_FWHT_AVX512
    if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx512) {
        fwht_mod255_avx512(data, n);
        return;
    }
# endif
    if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx512 ||
        isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx2) {
        fwht_mod255_avx2(data, n);
        return;
    }
#elif CHEETAH_RATELESS_HAS_FWHT_NEON && (defined(__aarch64__) || defined(_M_ARM64))
    if (active_isa() == IsaLevel::Neon) {
        fwht_mod255_neon(data, n);
        return;
    }
#endif
    fwht_mod255_scalar(data, n);
}

void fwht_mod65535(uint32_t* data, size_t n) noexcept {
    if (!data || n == 0u || !is_pow2_size(n)) {
        return;
    }
#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
    const IsaLevel isa = active_isa();
# if CHEETAH_RATELESS_HAS_FWHT_AVX512
    if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx512) {
        fwht_mod65535_avx512(data, n);
        return;
    }
# endif
    if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx512 ||
        isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx2) {
        fwht_mod65535_avx2(data, n);
        return;
    }
#elif CHEETAH_RATELESS_HAS_FWHT_NEON && (defined(__aarch64__) || defined(_M_ARM64))
    if (active_isa() == IsaLevel::Neon) {
        fwht_mod65535_neon(data, n);
        return;
    }
#endif
    fwht_mod65535_scalar(data, n);
}

void mul_mod255_array(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    if (!dst || !rhs || n == 0u) {
        return;
    }
#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
    const IsaLevel isa = active_isa();
# if CHEETAH_RATELESS_HAS_FWHT_AVX512
    if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx512) {
        mul_mod255_array_avx512(dst, rhs, n);
        return;
    }
# endif
    if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx512 ||
        isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx2) {
        mul_mod255_array_avx2(dst, rhs, n);
        return;
    }
#elif CHEETAH_RATELESS_HAS_FWHT_NEON && (defined(__aarch64__) || defined(_M_ARM64))
    if (active_isa() == IsaLevel::Neon) {
        mul_mod255_array_neon(dst, rhs, n);
        return;
    }
#endif
    mul_mod255_array_scalar(dst, rhs, n);
}

void mul_mod65535_array(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    if (!dst || !rhs || n == 0u) {
        return;
    }
#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
    const IsaLevel isa = active_isa();
# if CHEETAH_RATELESS_HAS_FWHT_AVX512
    if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx512) {
        mul_mod65535_array_avx512(dst, rhs, n);
        return;
    }
# endif
    if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx512 ||
        isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx2) {
        mul_mod65535_array_avx2(dst, rhs, n);
        return;
    }
#elif CHEETAH_RATELESS_HAS_FWHT_NEON && (defined(__aarch64__) || defined(_M_ARM64))
    if (active_isa() == IsaLevel::Neon) {
        mul_mod65535_array_neon(dst, rhs, n);
        return;
    }
#endif
    mul_mod65535_array_scalar(dst, rhs, n);
}

void fwht_convolve_mod255(uint32_t* f_inout,
                          const uint32_t* g_in,
                          uint32_t* scratch,
                          size_t n) noexcept {
    if (n == 0u || !is_pow2_size(n)) {
        return;
    }
    if (n == 1u) {
        f_inout[0] = mul_mod255(canon_mod255(f_inout[0]), canon_mod255(g_in[0]));
        return;
    }
    std::memcpy(scratch, g_in, n * sizeof(uint32_t));
    fwht_mod255(f_inout, n);
    fwht_mod255(scratch, n);
    mul_mod255_array(f_inout, scratch, n);
    fwht_mod255(f_inout, n);
    const uint32_t inv_n = inv_pow2_mod255(n);
    if (inv_n != 1u) {
        for (size_t i = 0u; i < n; ++i) {
            f_inout[i] = mul_mod255(f_inout[i], inv_n);
        }
    }
}

void fwht_convolve_mod65535(uint32_t* f_inout,
                            const uint32_t* g_in,
                            uint32_t* scratch,
                            size_t n) noexcept {
    if (n == 0u || !is_pow2_size(n)) {
        return;
    }
    if (n == 1u) {
        f_inout[0] = mul_mod65535(canon_mod65535(f_inout[0]), canon_mod65535(g_in[0]));
        return;
    }
    std::memcpy(scratch, g_in, n * sizeof(uint32_t));
    fwht_mod65535(f_inout, n);
    fwht_mod65535(scratch, n);
    mul_mod65535_array(f_inout, scratch, n);
    fwht_mod65535(f_inout, n);
    const uint32_t inv_n = inv_pow2_mod65535(n);
    if (inv_n != 1u) {
        for (size_t i = 0u; i < n; ++i) {
            f_inout[i] = mul_mod65535(f_inout[i], inv_n);
        }
    }
}

void build_locator_fwht_kernel_gf8(size_t domain_n,
                                   uint8_t eval_shift,
                                   uint32_t* out_kernel_hat) noexcept {
    if (domain_n == 0u || domain_n > 256u || !is_pow2_size(domain_n)) {
        return;
    }
    for (size_t d = 0u; d < domain_n; ++d) {
        const uint8_t diff = static_cast<uint8_t>(eval_shift ^ omega8(static_cast<uint8_t>(d)));
        out_kernel_hat[d] = (diff == 0u) ? 0u : static_cast<uint32_t>(kGf8Tables.log_table[diff]);
    }
    fwht_mod255(out_kernel_hat, domain_n);
    const uint32_t inv_n = inv_pow2_mod255(domain_n);
    if (inv_n != 1u) {
        for (size_t i = 0u; i < domain_n; ++i) {
            out_kernel_hat[i] = mul_mod255(out_kernel_hat[i], inv_n);
        }
    }
}

void build_locator_fwht_kernel_gf16(size_t domain_n,
                                    uint16_t eval_shift,
                                    uint32_t* out_kernel_hat) noexcept {
    if (domain_n == 0u || domain_n > 65536u || !is_pow2_size(domain_n)) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    for (size_t d = 0u; d < domain_n; ++d) {
        const uint16_t diff = static_cast<uint16_t>(eval_shift ^ omega16(static_cast<uint16_t>(d)));
        out_kernel_hat[d] = (diff == 0u) ? 0u : static_cast<uint32_t>(tbl.log_table[diff]);
    }
    fwht_mod65535(out_kernel_hat, domain_n);
    const uint32_t inv_n = inv_pow2_mod65535(domain_n);
    if (inv_n != 1u) {
        for (size_t i = 0u; i < domain_n; ++i) {
            out_kernel_hat[i] = mul_mod65535(out_kernel_hat[i], inv_n);
        }
    }
}

void eval_locator_gf8_fwht_precomputed(const uint8_t* root_mask,
                                       size_t domain_n,
                                       const uint32_t* kernel_hat,
                                       uint8_t* out_vals,
                                       uint32_t* scratch_n) noexcept {
    if (domain_n == 0u || domain_n > 256u || !is_pow2_size(domain_n)) {
        return;
    }
    for (size_t i = 0u; i < domain_n; ++i) {
        scratch_n[i] = (root_mask[i] != 0u) ? 1u : 0u;
    }
    fwht_mod255(scratch_n, domain_n);
    mul_mod255_array(scratch_n, kernel_hat, domain_n);
    fwht_mod255(scratch_n, domain_n);
    for (size_t i = 0u; i < domain_n; ++i) {
        out_vals[i] = kGf8Tables.exp_table[scratch_n[i]];
    }
}

void eval_locator_gf16_fwht_precomputed(const uint8_t* root_mask,
                                        size_t domain_n,
                                        const uint32_t* kernel_hat,
                                        uint16_t* out_vals,
                                        uint32_t* scratch_n) noexcept {
    if (domain_n == 0u || domain_n > 65536u || !is_pow2_size(domain_n)) {
        return;
    }
    for (size_t i = 0u; i < domain_n; ++i) {
        scratch_n[i] = (root_mask[i] != 0u) ? 1u : 0u;
    }
    fwht_mod65535(scratch_n, domain_n);
    mul_mod65535_array(scratch_n, kernel_hat, domain_n);
    fwht_mod65535(scratch_n, domain_n);
    const auto& tbl = gf16_log_exp_tables();
    for (size_t i = 0u; i < domain_n; ++i) {
        out_vals[i] = tbl.exp_table[scratch_n[i]];
    }
}

void eval_locator_gf8_fwht(const uint8_t* root_mask,
                           size_t domain_n,
                           uint8_t eval_shift,
                           uint8_t* out_vals,
                           uint32_t* scratch_2n) noexcept {
    if (domain_n == 0u || domain_n > 256u || !is_pow2_size(domain_n)) {
        return;
    }
    uint32_t* f_buf = scratch_2n;
    uint32_t* ker_hat = scratch_2n + domain_n;
    build_locator_fwht_kernel_gf8(domain_n, eval_shift, ker_hat);
    eval_locator_gf8_fwht_precomputed(root_mask, domain_n, ker_hat, out_vals, f_buf);
}

void eval_locator_gf16_fwht(const uint8_t* root_mask,
                            size_t domain_n,
                            uint16_t eval_shift,
                            uint16_t* out_vals,
                            uint32_t* scratch_2n) noexcept {
    if (domain_n == 0u || domain_n > 65536u || !is_pow2_size(domain_n)) {
        return;
    }
    uint32_t* f_buf = scratch_2n;
    uint32_t* ker_hat = scratch_2n + domain_n;
    build_locator_fwht_kernel_gf16(domain_n, eval_shift, ker_hat);
    eval_locator_gf16_fwht_precomputed(root_mask, domain_n, ker_hat, out_vals, f_buf);
}

}  // namespace serval
