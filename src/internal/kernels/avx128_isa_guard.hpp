// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#pragma once

#if !defined(_M_ARM64EC) &&                                                    \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if !defined(_MSC_VER) || defined(__clang__)
#if !defined(__AVX__) || !defined(__SSSE3__)
# error "AVX-128 TUs require 128-bit AVX + SSSE3 enabled"
#endif
#elif !defined(__AVX__)
# error "AVX-128 TUs require /arch:AVX enabled"
#endif
// IsaLevel::Avx128 targets pre-AVX2 parts (Sandy/Ivy Bridge, Jaguar) dispatched without
// FMA/F16C/BMI1/BMI2/LZCNT/AES, so AVX-128 TUs must not assume them either.
#if defined(__SSE4A__) || defined(__3dNOW__) || defined(__3dNOW_A__) || defined(__ABM__) ||      \
    ((defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)) ||                      \
    defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__AES__) || defined(__VAES__) || defined(__KL__) || \
    defined(__WIDEKL__) || defined(__SHA__) || defined(__SHA512__) || defined(__SM3__) ||        \
    defined(__SM4__) || defined(__BMI__) || defined(__BMI2__) || defined(__LZCNT__) ||           \
    defined(__TBM__) || defined(__MOVBE__) || defined(__ADX__) || defined(__RDRND__) ||          \
    defined(__RDSEED__) || defined(__RTM__) || defined(__HLE__) || defined(__CLFLUSHOPT__) ||    \
    defined(__CLWB__) || defined(__CLZERO__) || defined(__CLDEMOTE__) ||                         \
    defined(__WBNOINVD__) || defined(__WAITPKG__) || defined(__SERIALIZE__) ||                   \
    defined(__TSXLDTRK__) || defined(__UINTR__) || defined(__HRESET__) ||                        \
    defined(__PTWRITE__) || defined(__RDPID__) || defined(__RDPRU__) || defined(__INVPCID__) ||  \
    defined(__USERMSR__) || defined(__MOVRS__) || defined(__FSGSBASE__) ||                       \
    defined(__XSAVEOPT__) || defined(__XSAVEC__) || defined(__XSAVES__) ||                       \
    defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || \
    defined(__PRFCHW__) || defined(__PREFETCHWT1__) || defined(__PREFETCHI__) ||                 \
    defined(__SHSTK__) || defined(__ENQCMD__) || defined(__LWP__) || defined(__SGX__) ||         \
    defined(__PCONFIG__) || defined(__CMPCCXADD__) || defined(__RAOINT__) || defined(__FMA__) || \
    defined(__FMA4__) || defined(__XOP__) || defined(__F16C__) || defined(__AVX2__) ||           \
    defined(__AVXVNNI__) || defined(__AVXIFMA__) || defined(__AVXVNNIINT8__) ||                  \
    defined(__AVXVNNIINT16__) || defined(__AVXNECONVERT__) || defined(__GFNI__) ||               \
    defined(__EVEX256__) || defined(__EVEX512__) || defined(__AVX512F__) ||                      \
    defined(__AVX512VL__) || defined(__AVX512BW__) || defined(__AVX512DQ__) ||                   \
    defined(__AVX512CD__) || defined(__AVX512ER__) || defined(__AVX512PF__) ||                   \
    defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || defined(__AVX512IFMA__) ||         \
    defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || defined(__AVX512VNNI__) ||            \
    defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || defined(__AVX512BF16__) ||      \
    defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) || defined(__AVX10_1__) ||        \
    defined(__AVX10_1_512__) || defined(__AVX10_2__) || defined(__AVX10_2_512__) ||              \
    defined(__AMX_TILE__) || defined(__AMX_INT8__) || defined(__AMX_BF16__) ||                   \
    defined(__AMX_FP16__) || defined(__AMX_FP8__) || defined(__AMX_COMPLEX__) ||                 \
    defined(__AMX_AVX512__) || defined(__AMX_MOVRS__) || defined(__AMX_TF32__) ||                \
    defined(__AMX_TRANSPOSE__) || defined(__APX_F__) || defined(__EGPR__) ||                     \
    defined(__PUSH2POP2__) || defined(__PPX__) || defined(__NDD__) || defined(__CCMP__) ||       \
    defined(__NF__) || defined(__ZU__) ||                                                        \
    defined(__CF__) || (defined(__AVX10_VER__) && __AVX10_VER__ > 0)
# error "AVX-128 TUs forbid every ISA extension beyond 128-bit AVX + SSE4.2/POPCNT/XSAVE (no PCLMUL, AVX2, FMA, F16C, BMI, LZCNT, AES, SHA, GFNI, AVX-512, ...)"
#endif
#endif
