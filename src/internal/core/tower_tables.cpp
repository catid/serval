// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA precomputed tower tables:
//   - GF(2^8) split-nibble LUTs (lo/hi 16B tables for AVX2 vpshufb)
//   - GF(2^8) 64-bit GFNI affine multiplication matrices (vgf2p8affineqb)
//   - GF(2^16) cached multiplicative log/exp tables (size 65536 / 131072)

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
# error "src/internal/core/tower_tables.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/internal/core/tower_tables.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
#endif

#include "cheetah_rateless/tower.hpp"

#include <array>
#include <atomic>
#include <cstdint>

#if defined(_WIN32)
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
#  define CHEETAH_CACHE_WAIT_HAS_NANOSLEEP 1
#  if (_POSIX_VERSION >= 200809L) || (defined(_POSIX_PRIORITY_SCHEDULING) && (_POSIX_PRIORITY_SCHEDULING > 0))
#   include <sched.h>
#   define CHEETAH_CACHE_WAIT_HAS_SCHED_YIELD 1
#  endif
# endif
#endif

namespace cheetah {

namespace {

// Nonthrowing wait primitives for single-writer lazy cache publication.
inline void cache_wait_cpu_relax() noexcept {
#if defined(_WIN32)
    YieldProcessor();
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

inline void cache_wait_os_yield() noexcept {
#if defined(_WIN32)
    (void)SwitchToThread();
#elif defined(CHEETAH_CACHE_WAIT_HAS_SCHED_YIELD)
    (void)sched_yield();
#elif defined(CHEETAH_CACHE_WAIT_HAS_NANOSLEEP)
    const struct timespec ts{0, 1000L};  // 1 us: surrender the CPU without sched_yield()
    (void)nanosleep(&ts, nullptr);
#else
    cache_wait_cpu_relax();
#endif
}

inline void cache_wait_os_sleep() noexcept {
#if defined(_WIN32)
    Sleep(1u);
#elif defined(CHEETAH_CACHE_WAIT_HAS_NANOSLEEP)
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
uint16_t find_primitive_gf16() noexcept {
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
        const uint16_t gen = find_primitive_gf16();
        g_gf16_tables.generator = gen;
        g_gf16_tables.log_table[0] = 0u;
        uint16_t cur = 1u;
        for (uint32_t i = 0u; i < kMod65535; ++i) {
            g_gf16_tables.exp_table[i] = cur;
            g_gf16_tables.exp_table[i + kMod65535] = cur;
            g_gf16_tables.log_table[cur] = static_cast<uint16_t>(i);
            cur = gf16_mul(cur, gen);
        }
        // Pad final two tail slots cleanly (exp_table[131070..131071]).
        g_gf16_tables.exp_table[131070] = g_gf16_tables.exp_table[0];
        g_gf16_tables.exp_table[131071] = g_gf16_tables.exp_table[1];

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

}  // namespace cheetah
