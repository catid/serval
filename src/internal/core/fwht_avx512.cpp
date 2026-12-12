// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// 512-bit AVX-512F+BW+VL+DQ End-Around-Carry FWHT mod 255 & mod 65535
// and alias-safe pointwise modular multiplication.
//
// Strict ISA Isolation:
//   - Compiled per-TU with -mavx512f -mavx512bw -mavx512vl -mavx512dq -mno-gfni -mno-vpclmulqdq.
//   - ZERO GFNI / VPCLMULQDQ instructions.
//   - ZERO weak COMDAT symbols (all helpers strictly inside anonymous namespace,
//     never calling inline/constexpr functions from tower.hpp or types.hpp).
//   - Exports strictly 4 global symbols matching tower.hpp:
//       serval::fwht_mod255_avx512
//       serval::fwht_mod65535_avx512
//       serval::mul_mod255_array_avx512
//       serval::mul_mod65535_array_avx512

// MSVC ARM64EC defines _M_X64 too, but has no AVX-512: exclude it explicitly.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__)
# error "src/internal/core/fwht_avx512.cpp must be compiled with AVX-512F+BW+VL+DQ enabled"
#endif

// Reject every x86 extension that probe_host_caps() never checks for the Avx512 tier (it requires
// only SSE..SSE4.2/POPCNT/PCLMUL/AVX/AVX2/FMA/BMI1/BMI2/F16C/AVX-512F+CD+BW+VL+DQ), so the
// compiler can never auto-emit an instruction that a dispatched-to host might lack. Applies to
// native MSVC too (/arch:AVX10.x defines __AVX10_VER__, /feature:APX defines __APX_F__).
#if defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || defined(__AVX512VNNI__) || \
    defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || defined(__AVX512IFMA__) || \
    defined(__AVX512FP16__) || defined(__AVX512BF16__) || defined(__AVX512ER__) || \
    defined(__AVX512PF__) || defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || \
    defined(__AVX512VP2INTERSECT__) || defined(__AVX10_1__) || defined(__AVX10_1_512__) || \
    defined(__AVX10_2__) || defined(__AVXVNNI__) || defined(__AVXIFMA__) || \
    defined(__AVXVNNIINT8__) || defined(__AVXVNNIINT16__) || defined(__AVXNECONVERT__) || \
    defined(__AMX_TILE__) || defined(__AMX_INT8__) || defined(__AMX_BF16__) || \
    defined(__AMX_FP16__) || defined(__AMX_COMPLEX__) || defined(__AES__) || defined(__VAES__) || \
    defined(__SHA__) || defined(__SHA512__) || defined(__SM3__) || defined(__SM4__) || \
    defined(__LZCNT__) || defined(__TBM__) || defined(__MOVBE__) || defined(__ADX__) || \
    defined(__RDRND__) || defined(__RDSEED__) || defined(__CLFLUSHOPT__) || defined(__CLWB__) || \
    defined(__CLZERO__) || defined(__SSE4A__) || defined(__FMA4__) || defined(__XOP__) || \
    defined(__PREFETCHWT1__) || defined(__PREFETCHI__) || defined(__WAITPKG__) || \
    defined(__SERIALIZE__) || defined(__TSXLDTRK__) || defined(__UINTR__) || defined(__HRESET__) || \
    defined(__PTWRITE__) || defined(__RDPID__) || defined(__FSGSBASE__) || defined(__PKU__) || \
    defined(__SHSTK__) || defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__ENQCMD__) || \
    defined(__CLDEMOTE__) || defined(__KL__) || defined(__WIDEKL__) || defined(__CMPCCXADD__) || \
    defined(__RAOINT__) || defined(__USERMSR__) || defined(__APX_F__) || defined(__ABM__) || \
    defined(__AMX_AVX512__) || defined(__AMX_FP8__) || defined(__AMX_MOVRS__) || \
    defined(__AMX_TF32__) || defined(__AMX_TRANSPOSE__) || defined(__AVX10_2_512__) || \
    defined(__INVPCID__) || defined(__LAHF_SAHF__) || defined(__LWP__) || defined(__MOVRS__) || \
    defined(__MWAITX__) || defined(__PCONFIG__) || defined(__PRFCHW__) || defined(__RDPRU__) || \
    defined(__RTM__) || defined(__SGX__) || defined(__WBNOINVD__) || defined(__XSAVEC__) || \
    defined(__XSAVEOPT__) || defined(__XSAVES__) || defined(__AVX10_VER__) || defined(__EGPR__) || \
    defined(__PUSH2POP2__) || defined(__PPX__) || defined(__NDD__) || defined(__CCMP__) || \
    defined(__NF__) || defined(__ZU__) || defined(__CF__) || defined(__3dNOW__) || \
    defined(__3dNOW_A__)
# error "src/internal/core/fwht_avx512.cpp: unprobed ISA extension enabled (only the Avx512 tier set is allowed)"
#endif

#if defined(__GFNI__) || defined(__VPCLMULQDQ__) || defined(CHEETAH_RATELESS_TU_AVX512_GFNI)
# error "src/internal/core/fwht_avx512.cpp must NOT be compiled with -mgfni or -mvpclmulqdq"
#endif

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "cheetah_compiler.hpp"
#include "cheetah_rateless/tower.hpp"

namespace serval {

namespace {

CHEETAH_FORCE_INLINE bool is_pow2_local(size_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

CHEETAH_FORCE_INLINE bool is_right_shifted_overlap_u32(const uint32_t* dst,
                                                       const uint32_t* rhs,
                                                       size_t n) noexcept {
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t r_addr = reinterpret_cast<uintptr_t>(rhs);
    return (r_addr < d_addr) && (((d_addr - r_addr) >> 2u) < n);
}

// ============================================================================
// Exact Canonical Reductions (16 x uint32_t ZMM and 8 x uint32_t EVEX YMM)
// ============================================================================

// Canonicalize arbitrary uint32_t -> [0, 254] mod 255 (16 lanes).
// Proof of exactness for all v in [0, 0xFFFFFFFF]:
//   t0 = (v & 0xFFFF) + (v >> 16)       in [0, 0x1FFFE] (131070)
//   t1 = (t0 & 0xFF)  + (t0 >> 8)       in [0, 765]     (0x2FD)
//   t2 = (t1 & 0xFF)  + (t1 >> 8)       in [0, 256]
//   out = (t2 + ((t2 + 1) >> 8)) & 0xFF in [0, 254]
//     t2 in [0..254] -> (t2 + 0) & 0xFF = t2
//     t2 == 255      -> (255 + 1) & 0xFF = 0
//     t2 == 256      -> (256 + 1) & 0xFF = 1
CHEETAH_FORCE_INLINE __m512i canon_mod255_zmm(__m512i v,
                                              __m512i v_ffff,
                                              __m512i v_ff,
                                              __m512i v_one) noexcept {
    const __m512i t0 = _mm512_add_epi32(_mm512_and_si512(v, v_ffff), _mm512_srli_epi32(v, 16));
    const __m512i t1 = _mm512_add_epi32(_mm512_and_si512(t0, v_ff), _mm512_srli_epi32(t0, 8));
    const __m512i t2 = _mm512_add_epi32(_mm512_and_si512(t1, v_ff), _mm512_srli_epi32(t1, 8));
    const __m512i carry = _mm512_srli_epi32(_mm512_add_epi32(t2, v_one), 8);
    return _mm512_and_si512(_mm512_add_epi32(t2, carry), v_ff);
}

CHEETAH_FORCE_INLINE __m256i canon_mod255_ymm(__m256i v,
                                              __m256i v_ffff,
                                              __m256i v_ff,
                                              __m256i v_one) noexcept {
    const __m256i t0 = _mm256_add_epi32(_mm256_and_si256(v, v_ffff), _mm256_srli_epi32(v, 16));
    const __m256i t1 = _mm256_add_epi32(_mm256_and_si256(t0, v_ff), _mm256_srli_epi32(t0, 8));
    const __m256i t2 = _mm256_add_epi32(_mm256_and_si256(t1, v_ff), _mm256_srli_epi32(t1, 8));
    const __m256i carry = _mm256_srli_epi32(_mm256_add_epi32(t2, v_one), 8);
    return _mm256_and_si256(_mm256_add_epi32(t2, carry), v_ff);
}

// Canonicalize arbitrary uint32_t -> [0, 65534] mod 65535 (16 lanes).
// Proof of exactness for all v in [0, 0xFFFFFFFF]:
//   t0 = (v & 0xFFFF)  + (v >> 16)  in [0, 0x1FFFE]
//   t1 = (t0 & 0xFFFF) + (t0 >> 16) in [0, 0xFFFF]
//   if (t1 == 65535) t1 -= 65535 -> in [0, 65534].
CHEETAH_FORCE_INLINE __m512i canon_mod65535_zmm(__m512i v, __m512i v_ffff) noexcept {
    const __m512i t0 = _mm512_add_epi32(_mm512_and_si512(v, v_ffff), _mm512_srli_epi32(v, 16));
    const __m512i t1 = _mm512_add_epi32(_mm512_and_si512(t0, v_ffff), _mm512_srli_epi32(t0, 16));
    return _mm512_min_epu32(t1, _mm512_sub_epi32(t1, v_ffff));
}

CHEETAH_FORCE_INLINE __m256i canon_mod65535_ymm(__m256i v, __m256i v_ffff) noexcept {
    const __m256i t0 = _mm256_add_epi32(_mm256_and_si256(v, v_ffff), _mm256_srli_epi32(v, 16));
    const __m256i t1 = _mm256_add_epi32(_mm256_and_si256(t0, v_ffff), _mm256_srli_epi32(t0, 16));
    return _mm256_min_epu32(t1, _mm256_sub_epi32(t1, v_ffff));
}

// ============================================================================
// Exact Maskless Unsigned-Min Modular Butterfly (Works for Both M=255 & M=65535)
//   Precondition: a, b strictly canonical in [0, M - 1].
//   Postcondition:
//     a' = min_u32(a + b, a + b - M)  == (a + b) mod M in [0, M - 1]
//     b' = min_u32(a - b, a - b + M)  == (a - b) mod M in [0, M - 1]
//   Only 6 pure vector ALU ops (0 mask-register ops, 1 constant ZMM `mod_v`).
// ============================================================================

CHEETAH_FORCE_INLINE void bfly_mod_zmm(__m512i& a, __m512i& b, __m512i mod_v) noexcept {
    const __m512i sum = _mm512_add_epi32(a, b);
    const __m512i diff = _mm512_sub_epi32(a, b);
    a = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, mod_v));
    b = _mm512_min_epu32(diff, _mm512_add_epi32(diff, mod_v));
}

CHEETAH_FORCE_INLINE void bfly_mod_ymm(__m256i& a, __m256i& b, __m256i mod_v) noexcept {
    const __m256i sum = _mm256_add_epi32(a, b);
    const __m256i diff = _mm256_sub_epi32(a, b);
    a = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, mod_v));
    b = _mm256_min_epu32(diff, _mm256_add_epi32(diff, mod_v));
}

// ============================================================================
// Fused 5-Stage Radix-32 In-Register FWHT (32 x uint32_t in 2 ZMMs)
//   Executes dist = 1, 2, 4, 8, 16 completely in registers:
//     - dist = 1, 2: 3 identical in-lane (vpshufd 0xD8 + vpunpcklqdq/hqdq)
//                    rounds (round 3 automatically restores natural order!).
//     - dist = 4, 8, 16: 3 identical cross-lane (vshufi32x4 0x88 / 0xDD)
//                        rounds (round 3 aligns L0..L3 vs L4..L7 directly
//                        for dist = 16 with ZERO final restore!).
// ============================================================================

CHEETAH_FORCE_INLINE void fwht_r32_inreg_zmm(__m512i& v0, __m512i& v1, __m512i mod_v) noexcept {
    // Stage 0 (dist = 1) within each 128-bit lane
    {
        const __m512i s0 = _mm512_shuffle_epi32(v0, static_cast<_MM_PERM_ENUM>(0xD8));
        const __m512i s1 = _mm512_shuffle_epi32(v1, static_cast<_MM_PERM_ENUM>(0xD8));
        v0 = _mm512_unpacklo_epi64(s0, s1);
        v1 = _mm512_unpackhi_epi64(s0, s1);
        bfly_mod_zmm(v0, v1, mod_v);
    }
    // Stage 1 (dist = 2) within each 128-bit lane
    {
        const __m512i s0 = _mm512_shuffle_epi32(v0, static_cast<_MM_PERM_ENUM>(0xD8));
        const __m512i s1 = _mm512_shuffle_epi32(v1, static_cast<_MM_PERM_ENUM>(0xD8));
        v0 = _mm512_unpacklo_epi64(s0, s1);
        v1 = _mm512_unpackhi_epi64(s0, s1);
        bfly_mod_zmm(v0, v1, mod_v);
    }
    // Restore natural order within each 128-bit lane
    {
        const __m512i s0 = _mm512_shuffle_epi32(v0, static_cast<_MM_PERM_ENUM>(0xD8));
        const __m512i s1 = _mm512_shuffle_epi32(v1, static_cast<_MM_PERM_ENUM>(0xD8));
        v0 = _mm512_unpacklo_epi64(s0, s1);
        v1 = _mm512_unpackhi_epi64(s0, s1);
    }
    // Stage 2 (dist = 4): [L0,L2,L4,L6] vs [L1,L3,L5,L7]
    {
        const __m512i a = _mm512_shuffle_i32x4(v0, v1, 0x88);
        const __m512i b = _mm512_shuffle_i32x4(v0, v1, 0xDD);
        v0 = a;
        v1 = b;
        bfly_mod_zmm(v0, v1, mod_v);
    }
    // Stage 3 (dist = 8): [L0',L4',L1',L5'] vs [L2',L6',L3',L7']
    {
        const __m512i a = _mm512_shuffle_i32x4(v0, v1, 0x88);
        const __m512i b = _mm512_shuffle_i32x4(v0, v1, 0xDD);
        v0 = a;
        v1 = b;
        bfly_mod_zmm(v0, v1, mod_v);
    }
    // Stage 4 (dist = 16): [L0'',L1'',L2'',L3''] vs [L4'',L5'',L6'',L7''] -> natural order!
    {
        const __m512i a = _mm512_shuffle_i32x4(v0, v1, 0x88);
        const __m512i b = _mm512_shuffle_i32x4(v0, v1, 0xDD);
        v0 = a;
        v1 = b;
        bfly_mod_zmm(v0, v1, mod_v);
    }
}

// Fused 4-stage Radix-16 In-Register FWHT (16 x uint32_t in 2 EVEX YMMs) for n == 16.
CHEETAH_FORCE_INLINE void fwht_r16_inreg_ymm(__m256i& v0, __m256i& v1, __m256i mod_v) noexcept {
    // Stage 0 (dist = 1)
    {
        const __m256i s0 = _mm256_shuffle_epi32(v0, 0xD8);
        const __m256i s1 = _mm256_shuffle_epi32(v1, 0xD8);
        v0 = _mm256_unpacklo_epi64(s0, s1);
        v1 = _mm256_unpackhi_epi64(s0, s1);
        bfly_mod_ymm(v0, v1, mod_v);
    }
    // Stage 1 (dist = 2)
    {
        const __m256i s0 = _mm256_shuffle_epi32(v0, 0xD8);
        const __m256i s1 = _mm256_shuffle_epi32(v1, 0xD8);
        v0 = _mm256_unpacklo_epi64(s0, s1);
        v1 = _mm256_unpackhi_epi64(s0, s1);
        bfly_mod_ymm(v0, v1, mod_v);
    }
    // Restore natural in-lane order
    {
        const __m256i s0 = _mm256_shuffle_epi32(v0, 0xD8);
        const __m256i s1 = _mm256_shuffle_epi32(v1, 0xD8);
        v0 = _mm256_unpacklo_epi64(s0, s1);
        v1 = _mm256_unpackhi_epi64(s0, s1);
    }
    // Stage 2 (dist = 4): [L0, L2] vs [L1, L3]
    {
        const __m256i a = _mm256_permute2x128_si256(v0, v1, 0x20);
        const __m256i b = _mm256_permute2x128_si256(v0, v1, 0x31);
        v0 = a;
        v1 = b;
        bfly_mod_ymm(v0, v1, mod_v);
    }
    // Stage 3 (dist = 8): restore [L0', L1'] vs [L2', L3'] -> natural order!
    {
        const __m256i a = _mm256_permute2x128_si256(v0, v1, 0x20);
        const __m256i b = _mm256_permute2x128_si256(v0, v1, 0x31);
        v0 = a;
        v1 = b;
        bfly_mod_ymm(v0, v1, mod_v);
    }
}

// Execute single FWHT stage with `dist >= 64` (multiple of 64) on `count` elements (4x unrolled).
CHEETAH_NOINLINE void fwht_stage_r2_zmm(uint32_t* data,
                                        size_t count,
                                        size_t dist,
                                        uint32_t mod_scalar) noexcept {
    const __m512i mod_v = _mm512_set1_epi32(static_cast<int>(mod_scalar));
    const size_t step = dist << 1u;
    for (size_t base = 0u; base < count; base += step) {
        uint32_t* pa = data + base;
        uint32_t* pb = pa + dist;
        for (size_t j = 0u; j < dist; j += 64u) {
            __m512i a0 = _mm512_loadu_si512(pa + j);
            __m512i b0 = _mm512_loadu_si512(pb + j);
            __m512i a1 = _mm512_loadu_si512(pa + j + 16u);
            __m512i b1 = _mm512_loadu_si512(pb + j + 16u);
            __m512i a2 = _mm512_loadu_si512(pa + j + 32u);
            __m512i b2 = _mm512_loadu_si512(pb + j + 32u);
            __m512i a3 = _mm512_loadu_si512(pa + j + 48u);
            __m512i b3 = _mm512_loadu_si512(pb + j + 48u);
            bfly_mod_zmm(a0, b0, mod_v);
            bfly_mod_zmm(a1, b1, mod_v);
            bfly_mod_zmm(a2, b2, mod_v);
            bfly_mod_zmm(a3, b3, mod_v);
            _mm512_storeu_si512(pa + j, a0);
            _mm512_storeu_si512(pb + j, b0);
            _mm512_storeu_si512(pa + j + 16u, a1);
            _mm512_storeu_si512(pb + j + 16u, b1);
            _mm512_storeu_si512(pa + j + 32u, a2);
            _mm512_storeu_si512(pb + j + 32u, b2);
            _mm512_storeu_si512(pa + j + 48u, a3);
            _mm512_storeu_si512(pb + j + 48u, b3);
        }
    }
}

// Fused Radix-4 FWHT pass executing stages `dist` and `2*dist` in one memory pass (`dist >= 64`).
// 2x unrolled (32 elements/iter, 2 ZMMs per row x 4 rows): 8 data ZMMs + 1 mod_v + temps, 0 spills.
CHEETAH_NOINLINE void fwht_stage_r4_zmm(uint32_t* data,
                                        size_t count,
                                        size_t dist,
                                        uint32_t mod_scalar) noexcept {
    const __m512i mod_v = _mm512_set1_epi32(static_cast<int>(mod_scalar));
    const size_t step = dist << 2u;
    const size_t d2 = dist << 1u;
    const size_t d3 = dist + d2;
    for (size_t base = 0u; base < count; base += step) {
        uint32_t* p0 = data + base;
        uint32_t* p1 = p0 + dist;
        uint32_t* p2 = p0 + d2;
        uint32_t* p3 = p0 + d3;
        for (size_t j = 0u; j < dist; j += 32u) {
            __m512i a0 = _mm512_loadu_si512(p0 + j);
            __m512i a1 = _mm512_loadu_si512(p1 + j);
            __m512i a2 = _mm512_loadu_si512(p2 + j);
            __m512i a3 = _mm512_loadu_si512(p3 + j);
            __m512i b0 = _mm512_loadu_si512(p0 + j + 16u);
            __m512i b1 = _mm512_loadu_si512(p1 + j + 16u);
            __m512i b2 = _mm512_loadu_si512(p2 + j + 16u);
            __m512i b3 = _mm512_loadu_si512(p3 + j + 16u);
            bfly_mod_zmm(a0, a1, mod_v);
            bfly_mod_zmm(a2, a3, mod_v);
            bfly_mod_zmm(b0, b1, mod_v);
            bfly_mod_zmm(b2, b3, mod_v);
            bfly_mod_zmm(a0, a2, mod_v);
            bfly_mod_zmm(a1, a3, mod_v);
            bfly_mod_zmm(b0, b2, mod_v);
            bfly_mod_zmm(b1, b3, mod_v);
            _mm512_storeu_si512(p0 + j, a0);
            _mm512_storeu_si512(p1 + j, a1);
            _mm512_storeu_si512(p2 + j, a2);
            _mm512_storeu_si512(p3 + j, a3);
            _mm512_storeu_si512(p0 + j + 16u, b0);
            _mm512_storeu_si512(p1 + j + 16u, b1);
            _mm512_storeu_si512(p2 + j + 16u, b2);
            _mm512_storeu_si512(p3 + j + 16u, b3);
        }
    }
}

// Fused Radix-8 FWHT pass executing stages `dist`, `2*dist`, `4*dist` in one pass (`dist >= 64`).
// 16 elements/iter (1 ZMM per row x 8 rows): 8 data ZMMs + 1 mod_v + temps, 0 spills (GCC 13 & Clang 20).
CHEETAH_NOINLINE void fwht_stage_r8_zmm(uint32_t* data,
                                        size_t count,
                                        size_t dist,
                                        uint32_t mod_scalar) noexcept {
    const __m512i mod_v = _mm512_set1_epi32(static_cast<int>(mod_scalar));
    const size_t step = dist << 3u;
    const size_t d1 = dist;
    const size_t d2 = dist << 1u;
    const size_t d3 = d1 + d2;
    const size_t d4 = dist << 2u;
    for (size_t base = 0u; base < count; base += step) {
        uint32_t* p0 = data + base;
        uint32_t* p4 = p0 + d4;
        for (size_t j = 0u; j < dist; j += 16u) {
            __m512i a0 = _mm512_loadu_si512(p0 + j);
            __m512i a1 = _mm512_loadu_si512(p0 + d1 + j);
            __m512i a2 = _mm512_loadu_si512(p0 + d2 + j);
            __m512i a3 = _mm512_loadu_si512(p0 + d3 + j);
            __m512i a4 = _mm512_loadu_si512(p4 + j);
            __m512i a5 = _mm512_loadu_si512(p4 + d1 + j);
            __m512i a6 = _mm512_loadu_si512(p4 + d2 + j);
            __m512i a7 = _mm512_loadu_si512(p4 + d3 + j);
            bfly_mod_zmm(a0, a1, mod_v);
            bfly_mod_zmm(a2, a3, mod_v);
            bfly_mod_zmm(a4, a5, mod_v);
            bfly_mod_zmm(a6, a7, mod_v);
            bfly_mod_zmm(a0, a2, mod_v);
            bfly_mod_zmm(a1, a3, mod_v);
            bfly_mod_zmm(a4, a6, mod_v);
            bfly_mod_zmm(a5, a7, mod_v);
            bfly_mod_zmm(a0, a4, mod_v);
            bfly_mod_zmm(a1, a5, mod_v);
            bfly_mod_zmm(a2, a6, mod_v);
            bfly_mod_zmm(a3, a7, mod_v);
            _mm512_storeu_si512(p0 + j, a0);
            _mm512_storeu_si512(p0 + d1 + j, a1);
            _mm512_storeu_si512(p0 + d2 + j, a2);
            _mm512_storeu_si512(p0 + d3 + j, a3);
            _mm512_storeu_si512(p4 + j, a4);
            _mm512_storeu_si512(p4 + d1 + j, a5);
            _mm512_storeu_si512(p4 + d2 + j, a6);
            _mm512_storeu_si512(p4 + d3 + j, a7);
        }
    }
}

void fwht_stages_range_zmm(uint32_t* data,
                           size_t count,
                           size_t dist_start,
                           size_t dist_end,
                           uint32_t mod_scalar) noexcept {
    size_t dist = dist_start;
    while (dist < dist_end) {
        if ((dist_end >> 2u) > dist && (dist_end >> 4u) != dist) {
            fwht_stage_r8_zmm(data, count, dist, mod_scalar);
            dist <<= 3u;
        } else if ((dist_end >> 1u) > dist) {
            fwht_stage_r4_zmm(data, count, dist, mod_scalar);
            dist <<= 2u;
        } else {
            fwht_stage_r2_zmm(data, count, dist, mod_scalar);
            dist <<= 1u;
        }
    }
}

// Fused 6-stage Radix-64 (dist = 1, 2, 4, 8, 16, AND 32!) when tile_n >= 64,
// or 5-stage Radix-32 (dist = 1..16) when tile_n == 32. Zero ZMM spills.
CHEETAH_NOINLINE void fwht_tile_r64_mod255_zmm(uint32_t* tile, size_t tile_n) noexcept {
    const __m512i v_ffff = _mm512_set1_epi32(0xFFFF);
    const __m512i v_ff = _mm512_set1_epi32(0xFF);
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i mod_v = v_ff;
    if (tile_n >= 64u) {
        for (size_t base = 0u; base < tile_n; base += 64u) {
            __m512i v0 = canon_mod255_zmm(_mm512_loadu_si512(tile + base), v_ffff, v_ff, v_one);
            __m512i v1 = canon_mod255_zmm(_mm512_loadu_si512(tile + base + 16u), v_ffff, v_ff, v_one);
            __m512i v2 = canon_mod255_zmm(_mm512_loadu_si512(tile + base + 32u), v_ffff, v_ff, v_one);
            __m512i v3 = canon_mod255_zmm(_mm512_loadu_si512(tile + base + 48u), v_ffff, v_ff, v_one);
            fwht_r32_inreg_zmm(v0, v1, mod_v);
            fwht_r32_inreg_zmm(v2, v3, mod_v);
            // Fused dist = 32 butterfly across the two adjacent 32-element blocks
            bfly_mod_zmm(v0, v2, mod_v);
            bfly_mod_zmm(v1, v3, mod_v);
            _mm512_storeu_si512(tile + base, v0);
            _mm512_storeu_si512(tile + base + 16u, v1);
            _mm512_storeu_si512(tile + base + 32u, v2);
            _mm512_storeu_si512(tile + base + 48u, v3);
        }
    } else {
        // tile_n == 32
        __m512i v0 = canon_mod255_zmm(_mm512_loadu_si512(tile), v_ffff, v_ff, v_one);
        __m512i v1 = canon_mod255_zmm(_mm512_loadu_si512(tile + 16u), v_ffff, v_ff, v_one);
        fwht_r32_inreg_zmm(v0, v1, mod_v);
        _mm512_storeu_si512(tile, v0);
        _mm512_storeu_si512(tile + 16u, v1);
    }
}

CHEETAH_NOINLINE void fwht_tile_r64_mod65535_zmm(uint32_t* tile, size_t tile_n) noexcept {
    const __m512i v_ffff = _mm512_set1_epi32(0xFFFF);
    const __m512i mod_v = v_ffff;
    if (tile_n >= 64u) {
        for (size_t base = 0u; base < tile_n; base += 64u) {
            __m512i v0 = canon_mod65535_zmm(_mm512_loadu_si512(tile + base), v_ffff);
            __m512i v1 = canon_mod65535_zmm(_mm512_loadu_si512(tile + base + 16u), v_ffff);
            __m512i v2 = canon_mod65535_zmm(_mm512_loadu_si512(tile + base + 32u), v_ffff);
            __m512i v3 = canon_mod65535_zmm(_mm512_loadu_si512(tile + base + 48u), v_ffff);
            fwht_r32_inreg_zmm(v0, v1, mod_v);
            fwht_r32_inreg_zmm(v2, v3, mod_v);
            // Fused dist = 32 butterfly across the two adjacent 32-element blocks
            bfly_mod_zmm(v0, v2, mod_v);
            bfly_mod_zmm(v1, v3, mod_v);
            _mm512_storeu_si512(tile + base, v0);
            _mm512_storeu_si512(tile + base + 16u, v1);
            _mm512_storeu_si512(tile + base + 32u, v2);
            _mm512_storeu_si512(tile + base + 48u, v3);
        }
    } else {
        // tile_n == 32
        __m512i v0 = canon_mod65535_zmm(_mm512_loadu_si512(tile), v_ffff);
        __m512i v1 = canon_mod65535_zmm(_mm512_loadu_si512(tile + 16u), v_ffff);
        fwht_r32_inreg_zmm(v0, v1, mod_v);
        _mm512_storeu_si512(tile, v0);
        _mm512_storeu_si512(tile + 16u, v1);
    }
}

CHEETAH_FORCE_INLINE __m512i mul_canon_mod255_zmm(__m512i a,
                                                  __m512i b,
                                                  __m512i v_ff,
                                                  __m512i v_one) noexcept {
    // a, b in [0, 254] => p = a*b <= 64516 => t = (p & 0xFF) + (p >> 8) <= 506 < 510
    const __m512i p = _mm512_mullo_epi32(a, b);
    const __m512i t = _mm512_add_epi32(_mm512_and_si512(p, v_ff), _mm512_srli_epi32(p, 8));
    const __m512i carry = _mm512_srli_epi32(_mm512_add_epi32(t, v_one), 8);
    return _mm512_and_si512(_mm512_add_epi32(t, carry), v_ff);
}

CHEETAH_FORCE_INLINE __m512i mul_canon_mod65535_zmm(__m512i a,
                                                    __m512i b,
                                                    __m512i v_ffff,
                                                    __m512i v_one) noexcept {
    // a, b in [0, 65534] => p = a*b <= 4294705156 < 2^32 => t <= 131066 < 131070
    const __m512i p = _mm512_mullo_epi32(a, b);
    const __m512i t = _mm512_add_epi32(_mm512_and_si512(p, v_ffff), _mm512_srli_epi32(p, 16));
    const __m512i carry = _mm512_srli_epi32(_mm512_add_epi32(t, v_one), 16);
    return _mm512_and_si512(_mm512_add_epi32(t, carry), v_ffff);
}

// Separate noinline n==16 handlers so main ZMM paths stay 0-spill.
CHEETAH_NOINLINE void fwht_n16_mod255_ymm(uint32_t* data) noexcept {
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
    const __m256i v_ff = _mm256_set1_epi32(0xFF);
    const __m256i v_one = _mm256_set1_epi32(1);
    __m256i v0 = canon_mod255_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data)),
                                  v_ffff, v_ff, v_one);
    __m256i v1 = canon_mod255_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + 8u)),
                                  v_ffff, v_ff, v_one);
    fwht_r16_inreg_ymm(v0, v1, v_ff);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data), v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + 8u), v1);
}

CHEETAH_NOINLINE void fwht_n16_mod65535_ymm(uint32_t* data) noexcept {
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
    __m256i v0 =
        canon_mod65535_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data)), v_ffff);
    __m256i v1 = canon_mod65535_ymm(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + 8u)), v_ffff);
    fwht_r16_inreg_ymm(v0, v1, v_ffff);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data), v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + 8u), v1);
}

}  // namespace

void fwht_mod255_avx512(uint32_t* data, size_t n) noexcept {
    if (data == nullptr || n == 0u || !is_pow2_local(n)) {
        return;
    }
    if (n < 16u) {
        fwht_mod255_scalar(data, n);
        return;
    }
    if (n == 16u) {
        fwht_n16_mod255_ymm(data);
        return;
    }

    // L1-tiled pass: tile_n = min(n, 4096) (16 KiB per tile inside Zen 5 48 KiB L1d).
    constexpr size_t kTileElems = 4096u;
    const size_t tile_n = (n < kTileElems) ? n : kTileElems;

    for (size_t tbase = 0u; tbase < n; tbase += tile_n) {
        uint32_t* tile = data + tbase;
        fwht_tile_r64_mod255_zmm(tile, tile_n);
        fwht_stages_range_zmm(tile, tile_n, 64u, tile_n, 255u);
    }
    fwht_stages_range_zmm(data, n, tile_n, n, 255u);
}

void fwht_mod65535_avx512(uint32_t* data, size_t n) noexcept {
    if (data == nullptr || n == 0u || !is_pow2_local(n)) {
        return;
    }
    if (n < 16u) {
        fwht_mod65535_scalar(data, n);
        return;
    }
    if (n == 16u) {
        fwht_n16_mod65535_ymm(data);
        return;
    }

    constexpr size_t kTileElems = 4096u;
    const size_t tile_n = (n < kTileElems) ? n : kTileElems;

    for (size_t tbase = 0u; tbase < n; tbase += tile_n) {
        uint32_t* tile = data + tbase;
        fwht_tile_r64_mod65535_zmm(tile, tile_n);
        fwht_stages_range_zmm(tile, tile_n, 64u, tile_n, 65535u);
    }
    fwht_stages_range_zmm(data, n, tile_n, n, 65535u);
}

// Alias-safe pointwise modular multiplication (dst == rhs and arbitrary left/right overlap supported).
void mul_mod255_array_avx512(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    if (n == 0u || dst == nullptr || rhs == nullptr) {
        return;
    }
    const __m512i v_ffff = _mm512_set1_epi32(0xFFFF);
    const __m512i v_ff = _mm512_set1_epi32(0xFF);
    const __m512i v_one = _mm512_set1_epi32(1);

    if (is_right_shifted_overlap_u32(dst, rhs, n)) {
        size_t rem = n;
        while (rem >= 32u) {
            rem -= 32u;
            const __m512i a0 = canon_mod255_zmm(_mm512_loadu_si512(dst + rem), v_ffff, v_ff, v_one);
            const __m512i b0 = canon_mod255_zmm(_mm512_loadu_si512(rhs + rem), v_ffff, v_ff, v_one);
            const __m512i a1 =
                canon_mod255_zmm(_mm512_loadu_si512(dst + rem + 16u), v_ffff, v_ff, v_one);
            const __m512i b1 =
                canon_mod255_zmm(_mm512_loadu_si512(rhs + rem + 16u), v_ffff, v_ff, v_one);
            const __m512i r1 = mul_canon_mod255_zmm(a1, b1, v_ff, v_one);
            const __m512i r0 = mul_canon_mod255_zmm(a0, b0, v_ff, v_one);
            _mm512_storeu_si512(dst + rem + 16u, r1);
            _mm512_storeu_si512(dst + rem, r0);
        }
        if (rem >= 16u) {
            rem -= 16u;
            const __m512i a = canon_mod255_zmm(_mm512_loadu_si512(dst + rem), v_ffff, v_ff, v_one);
            const __m512i b = canon_mod255_zmm(_mm512_loadu_si512(rhs + rem), v_ffff, v_ff, v_one);
            _mm512_storeu_si512(dst + rem, mul_canon_mod255_zmm(a, b, v_ff, v_one));
        }
        if (rem > 0u) {
            const __mmask16 k = static_cast<__mmask16>((uint32_t{1u} << rem) - 1u);
            const __m512i a = canon_mod255_zmm(_mm512_maskz_loadu_epi32(k, dst), v_ffff, v_ff, v_one);
            const __m512i b = canon_mod255_zmm(_mm512_maskz_loadu_epi32(k, rhs), v_ffff, v_ff, v_one);
            _mm512_mask_storeu_epi32(dst, k, mul_canon_mod255_zmm(a, b, v_ff, v_one));
        }
        return;
    }

    size_t i = 0u;
    for (; n - i >= 32u; i += 32u) {
        const __m512i a0 = canon_mod255_zmm(_mm512_loadu_si512(dst + i), v_ffff, v_ff, v_one);
        const __m512i b0 = canon_mod255_zmm(_mm512_loadu_si512(rhs + i), v_ffff, v_ff, v_one);
        const __m512i a1 = canon_mod255_zmm(_mm512_loadu_si512(dst + i + 16u), v_ffff, v_ff, v_one);
        const __m512i b1 = canon_mod255_zmm(_mm512_loadu_si512(rhs + i + 16u), v_ffff, v_ff, v_one);
        _mm512_storeu_si512(dst + i, mul_canon_mod255_zmm(a0, b0, v_ff, v_one));
        _mm512_storeu_si512(dst + i + 16u, mul_canon_mod255_zmm(a1, b1, v_ff, v_one));
    }
    if (n - i >= 16u) {
        const __m512i a = canon_mod255_zmm(_mm512_loadu_si512(dst + i), v_ffff, v_ff, v_one);
        const __m512i b = canon_mod255_zmm(_mm512_loadu_si512(rhs + i), v_ffff, v_ff, v_one);
        _mm512_storeu_si512(dst + i, mul_canon_mod255_zmm(a, b, v_ff, v_one));
        i += 16u;
    }
    const size_t rem = n - i;
    if (rem > 0u) {
        const __mmask16 k = static_cast<__mmask16>((uint32_t{1u} << rem) - 1u);
        const __m512i a = canon_mod255_zmm(_mm512_maskz_loadu_epi32(k, dst + i), v_ffff, v_ff, v_one);
        const __m512i b = canon_mod255_zmm(_mm512_maskz_loadu_epi32(k, rhs + i), v_ffff, v_ff, v_one);
        _mm512_mask_storeu_epi32(dst + i, k, mul_canon_mod255_zmm(a, b, v_ff, v_one));
    }
}

void mul_mod65535_array_avx512(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
    if (n == 0u || dst == nullptr || rhs == nullptr) {
        return;
    }
    const __m512i v_ffff = _mm512_set1_epi32(0xFFFF);
    const __m512i v_one = _mm512_set1_epi32(1);

    if (is_right_shifted_overlap_u32(dst, rhs, n)) {
        size_t rem = n;
        while (rem >= 32u) {
            rem -= 32u;
            const __m512i a0 = canon_mod65535_zmm(_mm512_loadu_si512(dst + rem), v_ffff);
            const __m512i b0 = canon_mod65535_zmm(_mm512_loadu_si512(rhs + rem), v_ffff);
            const __m512i a1 = canon_mod65535_zmm(_mm512_loadu_si512(dst + rem + 16u), v_ffff);
            const __m512i b1 = canon_mod65535_zmm(_mm512_loadu_si512(rhs + rem + 16u), v_ffff);
            const __m512i r1 = mul_canon_mod65535_zmm(a1, b1, v_ffff, v_one);
            const __m512i r0 = mul_canon_mod65535_zmm(a0, b0, v_ffff, v_one);
            _mm512_storeu_si512(dst + rem + 16u, r1);
            _mm512_storeu_si512(dst + rem, r0);
        }
        if (rem >= 16u) {
            rem -= 16u;
            const __m512i a = canon_mod65535_zmm(_mm512_loadu_si512(dst + rem), v_ffff);
            const __m512i b = canon_mod65535_zmm(_mm512_loadu_si512(rhs + rem), v_ffff);
            _mm512_storeu_si512(dst + rem, mul_canon_mod65535_zmm(a, b, v_ffff, v_one));
        }
        if (rem > 0u) {
            const __mmask16 k = static_cast<__mmask16>((uint32_t{1u} << rem) - 1u);
            const __m512i a = canon_mod65535_zmm(_mm512_maskz_loadu_epi32(k, dst), v_ffff);
            const __m512i b = canon_mod65535_zmm(_mm512_maskz_loadu_epi32(k, rhs), v_ffff);
            _mm512_mask_storeu_epi32(dst, k, mul_canon_mod65535_zmm(a, b, v_ffff, v_one));
        }
        return;
    }

    size_t i = 0u;
    for (; n - i >= 32u; i += 32u) {
        const __m512i a0 = canon_mod65535_zmm(_mm512_loadu_si512(dst + i), v_ffff);
        const __m512i b0 = canon_mod65535_zmm(_mm512_loadu_si512(rhs + i), v_ffff);
        const __m512i a1 = canon_mod65535_zmm(_mm512_loadu_si512(dst + i + 16u), v_ffff);
        const __m512i b1 = canon_mod65535_zmm(_mm512_loadu_si512(rhs + i + 16u), v_ffff);
        _mm512_storeu_si512(dst + i, mul_canon_mod65535_zmm(a0, b0, v_ffff, v_one));
        _mm512_storeu_si512(dst + i + 16u, mul_canon_mod65535_zmm(a1, b1, v_ffff, v_one));
    }
    if (n - i >= 16u) {
        const __m512i a = canon_mod65535_zmm(_mm512_loadu_si512(dst + i), v_ffff);
        const __m512i b = canon_mod65535_zmm(_mm512_loadu_si512(rhs + i), v_ffff);
        _mm512_storeu_si512(dst + i, mul_canon_mod65535_zmm(a, b, v_ffff, v_one));
        i += 16u;
    }
    const size_t rem = n - i;
    if (rem > 0u) {
        const __mmask16 k = static_cast<__mmask16>((uint32_t{1u} << rem) - 1u);
        const __m512i a = canon_mod65535_zmm(_mm512_maskz_loadu_epi32(k, dst + i), v_ffff);
        const __m512i b = canon_mod65535_zmm(_mm512_maskz_loadu_epi32(k, rhs + i), v_ffff);
        _mm512_mask_storeu_epi32(dst + i, k, mul_canon_mod65535_zmm(a, b, v_ffff, v_one));
    }
}

}  // namespace serval

#endif  // (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
