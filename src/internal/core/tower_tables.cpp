// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA precomputed tower tables:
//   - GF(2^8) split-nibble LUTs (lo/hi 16B tables for AVX2 vpshufb)
//   - GF(2^8) 64-bit GFNI affine multiplication matrices (vgf2p8affineqb)
//   - GF(2^16) cached multiplicative log/exp tables (size 65536 / 131072)

// Strict baseline-ISA guard (x86-scoped, excluding ARM64EC which defines _M_X64; the ARM64
// baseline is enforced via -march=armv8-a / /arch:armv8.0). Kept in sync with the codec TUs.
#if !defined(SERVAL_SWIFTPM_BUILD) && !defined(_M_ARM64EC) && \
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
# error "src/internal/core/tower_tables.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/internal/core/tower_tables.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
#endif

#include "internal/core/tower.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>

// Optional kernels module guard (CMakeLists.txt includes cmake/kernels.cmake OPTIONAL):
// Only link get_kernels() when at least one SIMD kernel TU is registered by cmake/kernels.cmake
// and kernels/kernels.hpp is present. Partial tower-only builds and scalar-only architectures
// link cleanly with zero kernel dependencies using the local non-log nibble fallback.
#if (defined(SERVAL_HAS_SSSE3_KERNELS) || defined(SERVAL_HAS_AVX128_KERNELS) || \
     defined(SERVAL_HAS_AVX2_KERNELS) || defined(SERVAL_HAS_AVX2_GFNI_KERNELS) || \
     defined(SERVAL_HAS_AVX512_KERNELS) || defined(SERVAL_HAS_AVX512_GFNI_KERNELS) || \
     defined(SERVAL_HAS_NEON_KERNELS) || defined(SERVAL_HAS_WASM_SIMD128_KERNELS)) && \
    defined(__has_include)
# if __has_include("kernels/kernels.hpp")
#  include "kernels/kernels.hpp"
#  define SERVAL_TOWER_TABLES_HAS_KERNELS 1
# else
#  define SERVAL_TOWER_TABLES_HAS_KERNELS 0
# endif
#else
# define SERVAL_TOWER_TABLES_HAS_KERNELS 0
#endif

#if defined(__wasm__)
// Single-threaded freestanding WASM reactor: no POSIX sleep/yield imports.
#elif defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#else
// POSIX primitives probed independently by availability (covers Fuchsia and other non-__unix__
// POSIX-like targets): nanosleep() is base POSIX.1-2001; sched_yield() is base POSIX.1-2008 or
// the Process Scheduling option. The final tier blocks whenever nanosleep() exists.
# if defined(__has_include)
#  if __has_include(<unistd.h>)
#   include <unistd.h>
#  endif
# elif defined(__unix__) || defined(__APPLE__)
#  include <unistd.h>
# endif
# if defined(_POSIX_VERSION)
#  include <time.h>
#  define SERVAL_CACHE_WAIT_HAS_NANOSLEEP 1
#  if (_POSIX_VERSION >= 200809L) || (defined(_POSIX_PRIORITY_SCHEDULING) && (_POSIX_PRIORITY_SCHEDULING > 0))
#   include <sched.h>
#   define SERVAL_CACHE_WAIT_HAS_SCHED_YIELD 1
#  endif
# endif
#endif

namespace serval {

namespace {

// Nonthrowing wait primitives for single-writer lazy cache publication.
inline void cache_wait_cpu_relax() noexcept {
#if defined(__wasm__)
// Single-threaded freestanding WASM reactor: no POSIX sleep/yield imports.
#elif defined(_WIN32)
    YieldProcessor();
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

inline void cache_wait_os_yield() noexcept {
#if defined(__wasm__)
// Single-threaded freestanding WASM reactor: no POSIX sleep/yield imports.
#elif defined(_WIN32)
    (void)SwitchToThread();
#elif defined(SERVAL_CACHE_WAIT_HAS_SCHED_YIELD)
    (void)sched_yield();
#elif defined(SERVAL_CACHE_WAIT_HAS_NANOSLEEP)
    const struct timespec ts{0, 1000L};  // 1 us: surrender the CPU without sched_yield()
    (void)nanosleep(&ts, nullptr);
#else
    cache_wait_cpu_relax();
#endif
}

inline void cache_wait_os_sleep() noexcept {
#if defined(__wasm__)
// Single-threaded freestanding WASM reactor: no POSIX sleep/yield imports.
#elif defined(_WIN32)
    Sleep(1u);
#elif defined(SERVAL_CACHE_WAIT_HAS_NANOSLEEP)
    const struct timespec ts{0, 100000L};  // 100 us; EINTR simply re-checks the state
    (void)nanosleep(&ts, nullptr);
#else
    cache_wait_cpu_relax();  // no blocking primitive detected on this target
#endif
}

constexpr Gf8NibbleTableSet build_all_nibble_tables() noexcept {
    Gf8NibbleTableSet t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        for (uint32_t n = 0u; n < 16u; ++n) {
            t.lo[c][n] = gf8_mul(static_cast<uint8_t>(c), static_cast<uint8_t>(n));
            t.hi[c][n] = gf8_mul(static_cast<uint8_t>(c), static_cast<uint8_t>(n << 4u));
        }
    }
    return t;
}

constexpr std::array<uint64_t, 256> build_all_affine_mul_tables() noexcept {
    std::array<uint64_t, 256> t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        t[c] = gf8_affine_matrix(static_cast<uint8_t>(c));
    }
    return t;
}

constexpr Gf8NibbleTableSet kAllGf8NibbleTables = build_all_nibble_tables();
constexpr std::array<uint64_t, 256> kAllGf8AffineMulTables = build_all_affine_mul_tables();

// Find the smallest primitive element >= 256 in GF(2^16) = GF(2^8)[u]/(u^2 + u + 0x20),
// matching catid/cheetah's canonical generator selection.
constexpr uint16_t find_primitive_gf16() noexcept {
    constexpr uint32_t kPrimeFactors[4] = {3u, 5u, 17u, 257u};
    for (uint32_t cand = 256u; cand < 65536u; ++cand) {
        bool ok = true;
        for (uint32_t p : kPrimeFactors) {
            if (gf16_pow(static_cast<uint16_t>(cand), kMod65535 / p) == 1u) {
                ok = false;
                break;
            }
        }
        if (ok) {
            return static_cast<uint16_t>(cand);
        }
    }
    return 0u;
}

constexpr uint16_t kGf16Generator = find_primitive_gf16();
constexpr uint16_t kGf16GenPow8 = gf16_pow(kGf16Generator, 8u);
constexpr uint16_t kGf16GenPow256 = gf16_pow(kGf16Generator, 256u);
constexpr Tower16Twiddle kTwGenPow8 = make_gf16_twiddle(kGf16GenPow8);
static_assert(kGf16Generator == 0x0104u);
static_assert(kGf16GenPow8 == 0x01ACu);
static_assert(kGf16GenPow256 == 0x0105u);

using ScaleGf16Fn = void (*)(uint8_t*, uint8_t*, const uint8_t*, const uint8_t*, uint16_t, size_t) noexcept;

// Local non-log split-nibble GF(2^16) vector scaler (zero dependency on kernels module or log tables).
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
void scale_gf16_nibble_256(uint8_t* lo, uint8_t* hi, uint16_t c) noexcept {
    const Tower16Twiddle tw = make_gf16_twiddle(c);
    if (tw.kind == Twiddle16Kind::Zero) {
        std::memset(lo, 0, 256u);
        std::memset(hi, 0, 256u);
        return;
    }
    if (tw.kind == Twiddle16Kind::One) {
        return;
    }
    if (tw.kind == Twiddle16Kind::Subfield) {
        const uint8_t* l0 = kAllGf8NibbleTables.lo[tw.k0];
        const uint8_t* h0 = kAllGf8NibbleTables.hi[tw.k0];
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint8_t a0 = lo[i];
            const uint8_t a1 = hi[i];
            lo[i] = static_cast<uint8_t>(l0[a0 & 0x0Fu] ^ h0[a0 >> 4u]);
            hi[i] = static_cast<uint8_t>(l0[a1 & 0x0Fu] ^ h0[a1 >> 4u]);
        }
        return;
    }
    const uint8_t* lo0 = kAllGf8NibbleTables.lo[tw.k0];
    const uint8_t* hi0 = kAllGf8NibbleTables.hi[tw.k0];
    const uint8_t* lo1 = kAllGf8NibbleTables.lo[tw.k1];
    const uint8_t* hi1 = kAllGf8NibbleTables.hi[tw.k1];
    const uint8_t* lo2 = kAllGf8NibbleTables.lo[tw.k2];
    const uint8_t* hi2 = kAllGf8NibbleTables.hi[tw.k2];
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint8_t a0 = lo[i];
        const uint8_t a1 = hi[i];
        const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
        const uint8_t p0 = static_cast<uint8_t>(lo0[a0 & 0x0Fu] ^ hi0[a0 >> 4u]);
        const uint8_t p1 = static_cast<uint8_t>(lo1[a1 & 0x0Fu] ^ hi1[a1 >> 4u]);
        const uint8_t p2 = static_cast<uint8_t>(lo2[s & 0x0Fu] ^ hi2[s >> 4u]);
        lo[i] = static_cast<uint8_t>(p0 ^ p1);
        hi[i] = static_cast<uint8_t>(p0 ^ p2);
    }
}

// 256-lane SIMD/scalar GF(2^16) log/exp table builder (0 B .rodata bloat, ~39 us on SIMD).
// Strictly acyclic: calls only a pinned scale_gf16 pointer (or local nibble fallback) and
// non-log constexpr tower helpers (never touches gf16_log_exp_tables() or batch_inv_gf16).
void fill_gf16_log_exp_tables(Gf16LogExpTables& out, ScaleGf16Fn scale_fn) noexcept {
    // Step 1: Seed lo[0..255], hi[0..255] with g^0 .. g^255 via 8-way unrolled Tower16Twiddle(g^8).
    uint16_t lane[8];
    uint16_t cur = 1u;
    for (uint32_t j = 0u; j < 8u; ++j) {
        lane[j] = cur;
        cur = gf16_mul(cur, kGf16Generator);
    }
    alignas(64) uint8_t lo[256];
    alignas(64) uint8_t hi[256];
    for (uint32_t row = 0u; row < 32u; ++row) {
        const uint32_t base = row << 3u;
        for (uint32_t m = 0u; m < 8u; ++m) {
            const uint16_t v = lane[m];
            lo[base + m] = gf16_lo(v);
            hi[base + m] = gf16_hi(v);
            lane[m] = gf16_mul_twiddle(v, kTwGenPow8);
        }
    }

    // Step 2: Advance 256 powers per step via scale_gf16(g^256) and scatter exp_table + log_table.
    // Final chunk k == 255 scatters ONLY j = 0..254 (idx 65280..65534) so lane 255 (g^65535 == 1)
    // never overwrites log_table[1] = 0!
    out.generator = kGf16Generator;
    out.log_table[0] = 0u;
    for (uint32_t k = 0u; k < 256u; ++k) {
        const uint32_t base = k << 8u;
        const uint32_t count = (k < 255u) ? 256u : 255u;
        for (uint32_t j = 0u; j < count; ++j) {
            const uint32_t idx = base + j;
            const uint16_t v = gf16_pack(lo[j], hi[j]);
            out.exp_table[idx] = v;
            out.log_table[v] = static_cast<uint16_t>(idx);
        }
        if (k < 255u) {
            if (scale_fn != nullptr) {
                scale_fn(lo, hi, lo, hi, kGf16GenPow256, 256u);
            } else {
                scale_gf16_nibble_256(lo, hi, kGf16GenPow256);
            }
        }
    }
    // Duplicate [0..65534] into [65535..131069] and pad final two tail slots [131070..131071].
    std::memcpy(out.exp_table + kMod65535, out.exp_table, static_cast<size_t>(kMod65535) * sizeof(uint16_t));
    out.exp_table[131070] = out.exp_table[0];
    out.exp_table[131071] = out.exp_table[1];
}

Gf16LogExpTables g_gf16_tables{};
// 0 = uninitialized, 1 = initializing, 2 = published.
std::atomic<uint32_t> g_gf16_tables_state{0u};

}  // namespace

const Gf8NibbleTableSet& gf8_nibble_tables() noexcept {
    return kAllGf8NibbleTables;
}

const std::array<uint64_t, 256>& gf8_affine_mul_table() noexcept {
    return kAllGf8AffineMulTables;
}

const Gf16LogExpTables& gf16_log_exp_tables() noexcept {
    if (g_gf16_tables_state.load(std::memory_order_acquire) == 2u) {
        return g_gf16_tables;
    }

    uint32_t expected = 0u;
    if (g_gf16_tables_state.compare_exchange_strong(
            expected, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
        ScaleGf16Fn scale_fn = nullptr;
#if SERVAL_TOWER_TABLES_HAS_KERNELS
        scale_fn = get_kernels().scale_gf16;
#endif
        fill_gf16_log_exp_tables(g_gf16_tables, scale_fn);
        g_gf16_tables_state.store(2u, std::memory_order_release);
    } else {
        // Nonthrowing 3-tier wait with acquire recheck: 64 CPU relax hints -> 16 OS yields ->
        // repeated short OS sleeps (prevents starvation of a lower-priority initializer under
        // RT/SCHED_FIFO pinning; avoids libstdc++ std::atomic::wait -> __throw_system_error).
        uint32_t spins = 0u;
        while (g_gf16_tables_state.load(std::memory_order_acquire) != 2u) {
            if (spins < 64u) {
                cache_wait_cpu_relax();
            } else if (spins < 80u) {
                cache_wait_os_yield();
            } else {
                cache_wait_os_sleep();
                continue;  // remain in the sleep tier
            }
            ++spins;
        }
    }

    return g_gf16_tables;
}

#if defined(SERVAL_ENABLE_TEST_HOOKS) && SERVAL_ENABLE_TEST_HOOKS
namespace detail {

void test_build_gf16_log_exp_tables(Gf16LogExpTables& out, bool force_fallback) noexcept {
    ScaleGf16Fn scale_fn = nullptr;
#if SERVAL_TOWER_TABLES_HAS_KERNELS
    if (!force_fallback) {
        scale_fn = get_kernels().scale_gf16;
    }
#else
    (void)force_fallback;
#endif
    fill_gf16_log_exp_tables(out, scale_fn);
}

}  // namespace detail
#endif

}  // namespace serval
