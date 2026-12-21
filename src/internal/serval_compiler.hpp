#pragma once

// Zero-dependency, zero-STL, zero-symbol compiler portability macros shared
// across baseline orchestration TUs and per-file SIMD leaf kernels.

#if !defined(SERVAL_NOINLINE)
# if defined(_MSC_VER)
#  define SERVAL_NOINLINE __declspec(noinline)
# elif defined(__GNUC__) || defined(__clang__)
#  define SERVAL_NOINLINE __attribute__((noinline))
# else
#  define SERVAL_NOINLINE
# endif
#endif

#if !defined(SERVAL_FORCE_INLINE)
# if defined(_MSC_VER)
#  define SERVAL_FORCE_INLINE __forceinline
# elif defined(__GNUC__) || defined(__clang__)
#  define SERVAL_FORCE_INLINE __attribute__((always_inline)) inline
# else
#  define SERVAL_FORCE_INLINE inline
# endif
#endif

#if !defined(SERVAL_NOINLINE_NOVEC)
# if defined(__GNUC__) && !defined(__clang__)
#  define SERVAL_NOINLINE_NOVEC __attribute__((noinline, optimize("no-tree-vectorize")))
# elif defined(__clang__)
#  define SERVAL_NOINLINE_NOVEC __attribute__((noinline))
# elif defined(_MSC_VER)
#  define SERVAL_NOINLINE_NOVEC __declspec(noinline)
# else
#  define SERVAL_NOINLINE_NOVEC
# endif
#endif

#if !defined(SERVAL_PURE_CONST)
# if defined(__GNUC__) || defined(__clang__)
#  define SERVAL_PURE_CONST __attribute__((const))
# else
#  define SERVAL_PURE_CONST
# endif
#endif

#if !defined(SERVAL_RESTRICT)
# if defined(_MSC_VER)
#  define SERVAL_RESTRICT __restrict
# elif defined(__GNUC__) || defined(__clang__)
#  define SERVAL_RESTRICT __restrict__
# else
#  define SERVAL_RESTRICT
# endif
#endif

// Register-pressure / LICM scheduling barrier for GCC/Clang AVX2(+GFNI) inner loops.
#if !defined(SERVAL_ASM_KEEP)
# if defined(_MSC_VER)
#  define SERVAL_ASM_KEEP(...) ((void)0)
# else
#  define SERVAL_ASM_KEEP(...) asm("" : __VA_ARGS__)
# endif
#endif

#if !defined(SERVAL_LIKELY)
# if defined(__GNUC__) || defined(__clang__)
#  define SERVAL_LIKELY(x) __builtin_expect(!!(x), 1)
#  define SERVAL_UNLIKELY(x) __builtin_expect(!!(x), 0)
# else
#  define SERVAL_LIKELY(x) (x)
#  define SERVAL_UNLIKELY(x) (x)
# endif
#endif

// Per-TU ISA detection guards (never set globally!)
#if defined(__AVX2__)
# define SERVAL_HAS_AVX2_INTRINSICS 1
#endif

#if defined(__AVX2__) && (defined(__GFNI__) || defined(SERVAL_ENABLE_GFNI))
# define SERVAL_HAS_AVX2_GFNI_INTRINSICS 1
#endif
