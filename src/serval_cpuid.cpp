// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA runtime CPU feature detection and test override hooks.
// Compiled WITHOUT -mavx2 / -mgfni / -mssse3 / -mpclmul so calling these
// functions can never execute an unsupported instruction on any host.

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
# error "src/serval_cpuid.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/serval_cpuid.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
#endif

#include "internal/serval_cpuid.hpp"

#include <atomic>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
# if defined(_MSC_VER)
#  include <intrin.h>
# else
#  include <cpuid.h>
# endif
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__linux__)
# include <sys/auxv.h>
# if __has_include(<asm/hwcap.h>)
#  include <asm/hwcap.h>
# endif
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__APPLE__)
# include <sys/sysctl.h>
#endif

namespace serval {

namespace {

constexpr uint32_t kCapScalar     = 1u << 0u;
constexpr uint32_t kCapNeon       = 1u << 1u;
constexpr uint32_t kCapSsse3      = 1u << 2u;
constexpr uint32_t kCapAvx128     = 1u << 3u;
constexpr uint32_t kCapAvx2       = 1u << 4u;
constexpr uint32_t kCapAvx2Gfni   = 1u << 5u;
constexpr uint32_t kCapAvx512     = 1u << 6u;
constexpr uint32_t kCapAvx512Gfni = 1u << 7u;
constexpr uint32_t kCapNeonSha3   = 1u << 8u;

uint32_t probe_host_caps() noexcept {
    uint32_t caps = kCapScalar;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(SERVAL_HAS_X86_SIMD)
    uint32_t eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    auto do_cpuid = [&](uint32_t leaf, uint32_t subleaf) noexcept -> bool {
# if defined(_MSC_VER)
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
        eax = static_cast<uint32_t>(regs[0]);
        ebx = static_cast<uint32_t>(regs[1]);
        ecx = static_cast<uint32_t>(regs[2]);
        edx = static_cast<uint32_t>(regs[3]);
        return true;
# else
        unsigned int a = 0u, b = 0u, c = 0u, d = 0u;
        if (!__get_cpuid_count(leaf, subleaf, &a, &b, &c, &d)) {
            return false;
        }
        eax = a;
        ebx = b;
        ecx = c;
        edx = d;
        return true;
# endif
    };

    if (!do_cpuid(0u, 0u)) {
        return caps;
    }
    const uint32_t max_leaf = eax;
    if (max_leaf < 1u) {
        return caps;
    }

    if (!do_cpuid(1u, 0u)) {
        return caps;
    }
    const bool has_pclmul  = ((ecx >> 1u)  & 1u) != 0u;
    const bool has_ssse3   = ((ecx >> 9u)  & 1u) != 0u;
    const bool has_fma     = ((ecx >> 12u) & 1u) != 0u;
    const bool has_sse41   = ((ecx >> 19u) & 1u) != 0u;
    const bool has_sse42   = ((ecx >> 20u) & 1u) != 0u;
    const bool has_popcnt  = ((ecx >> 23u) & 1u) != 0u;
    const bool has_osxsave = ((ecx >> 27u) & 1u) != 0u;
    const bool has_avx     = ((ecx >> 28u) & 1u) != 0u;
    const bool has_f16c    = ((ecx >> 29u) & 1u) != 0u;

    if (has_ssse3 && has_pclmul) {
        caps |= kCapSsse3;
    }

    if (!has_ssse3 || !has_pclmul || !has_sse41 || !has_sse42 || !has_popcnt ||
        !has_osxsave || !has_avx) {
        return caps;
    }

    uint64_t xcr0 = 0u;
# if defined(_MSC_VER)
    xcr0 = _xgetbv(0u);
# else
    uint32_t xcr0_lo = 0u;
    uint32_t xcr0_hi = 0u;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    xcr0 = (static_cast<uint64_t>(xcr0_hi) << 32u) | static_cast<uint64_t>(xcr0_lo);
# endif
    // Confirm OS preserves both XMM (bit 1) and YMM (bit 2) register state.
    if ((xcr0 & 0x6u) != 0x6u) {
        return caps;
    }
    caps |= kCapAvx128;

    if (max_leaf < 7u) {
        return caps;
    }
    if (!do_cpuid(7u, 0u)) {
        return caps;
    }
    const bool has_bmi1       = ((ebx >> 3u)  & 1u) != 0u;
    const bool has_avx2       = ((ebx >> 5u)  & 1u) != 0u;
    const bool has_bmi2       = ((ebx >> 8u)  & 1u) != 0u;
    const bool has_avx512f    = ((ebx >> 16u) & 1u) != 0u;
    const bool has_avx512dq   = ((ebx >> 17u) & 1u) != 0u;
    const bool has_avx512cd   = ((ebx >> 28u) & 1u) != 0u;
    const bool has_avx512bw   = ((ebx >> 30u) & 1u) != 0u;
    const bool has_avx512vl   = ((ebx >> 31u) & 1u) != 0u;
    const bool has_gfni       = ((ecx >> 8u)  & 1u) != 0u;
    const bool has_vpclmulqdq = ((ecx >> 10u) & 1u) != 0u;

    // Require FMA + BMI1 + BMI2 alongside AVX2 (matches MSVC /arch:AVX2 & all real AVX2 CPUs).
    if (has_avx2 && has_fma && has_bmi1 && has_bmi2) {
        caps |= kCapAvx2;
        if (has_gfni && has_vpclmulqdq) {
            caps |= kCapAvx2Gfni;
        }
        // Confirm OS saves XMM (1), YMM (2), opmask k0-k7 (5), ZMM_Hi256 (6), and Hi16_ZMM (7).
        const bool os_avx512 = (xcr0 & 0xE6u) == 0xE6u;
        if (os_avx512 && has_f16c &&
            has_avx512f && has_avx512cd && has_avx512bw && has_avx512vl && has_avx512dq) {
            caps |= kCapAvx512;
            if (has_gfni && has_vpclmulqdq) {
                caps |= kCapAvx512Gfni;
            }
        }
    }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(SERVAL_HAS_NEON)
# if defined(__linux__)
    constexpr unsigned long kAsimdBit =
#  ifdef HWCAP_ASIMD
        static_cast<unsigned long>(HWCAP_ASIMD);
#  else
        (1UL << 1u);
#  endif
    constexpr unsigned long kSha3Bit =
#  ifdef HWCAP_SHA3
        static_cast<unsigned long>(HWCAP_SHA3);
#  else
        (1UL << 17u);
#  endif
    const unsigned long hwcap = getauxval(AT_HWCAP);
    if ((hwcap & kAsimdBit) != 0UL) {
        caps |= kCapNeon;
        if ((hwcap & kSha3Bit) != 0UL) {
            caps |= kCapNeonSha3;
        }
    }
# elif defined(__APPLE__)
    caps |= kCapNeon;
    int has_sha3 = 0;
    size_t sz = sizeof(has_sha3);
    int rc = sysctlbyname("hw.optional.arm.FEAT_SHA3", &has_sha3, &sz, nullptr, 0);
    if (rc != 0) {
        has_sha3 = 0;
        sz = sizeof(has_sha3);
        rc = sysctlbyname("hw.optional.armv8_2_sha3", &has_sha3, &sz, nullptr, 0);
    }
    if (rc == 0 && sz == sizeof(has_sha3) && has_sha3 == 1) {
        caps |= kCapNeonSha3;
    }
# else
    caps |= kCapNeon;
# endif
#endif

    return caps;
}

}  // namespace

namespace detail {

static_assert(std::atomic<uintptr_t>::is_always_lock_free,
              "KernelTable pointer cache requires lock-free std::atomic<uintptr_t>");

// Low bit == 1 encodes an invalidated empty cache sentinel `(epoch << 1) | 1`.
// Low bit == 0 encodes a valid `const KernelTable*` pointer (alignof >= 2).
// Defined here so dependency remains strictly one-way (kernels_dispatch -> serval_cpuid).
constinit std::atomic<uintptr_t> g_active_kernel_table{uintptr_t{1u}};

}  // namespace detail

namespace {

constinit std::atomic<uint32_t> g_host_caps{0u};

// -1 = unresolved; 0..7 = highest supported IsaLevel enum value.
constinit std::atomic<int> g_host_max_isa{-1};

#if defined(SERVAL_ENABLE_TEST_HOOKS)
constinit std::atomic<int> g_forced_isa{-1};
constinit std::atomic<uintptr_t> g_isa_epoch{0u};
#endif

uint32_t cached_host_caps() noexcept {
    uint32_t c = g_host_caps.load(std::memory_order_acquire);
    if (c != 0u) [[likely]] {
        return c;
    }
    c = probe_host_caps();
    g_host_caps.store(c, std::memory_order_release);
    return c;
}

#if defined(SERVAL_ENABLE_TEST_HOOKS)
void invalidate_kernel_table_cache() noexcept {
    const uintptr_t next_ep = g_isa_epoch.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    const uintptr_t sentinel = (next_ep << 1u) | uintptr_t{1u};
    detail::g_active_kernel_table.store(sentinel, std::memory_order_release);
}
#endif

}  // namespace

IsaLevel supported_isa() noexcept {
    const int cached = g_host_max_isa.load(std::memory_order_acquire);
    if (cached >= 0) [[likely]] {
        return static_cast<IsaLevel>(cached);
    }
    const uint32_t caps = cached_host_caps();
    IsaLevel max_isa = IsaLevel::Scalar;
    if ((caps & kCapAvx512Gfni) != 0u) {
        max_isa = IsaLevel::Avx512Gfni;
    } else if ((caps & kCapAvx512) != 0u) {
        max_isa = IsaLevel::Avx512;
    } else if ((caps & kCapAvx2Gfni) != 0u) {
        max_isa = IsaLevel::Avx2Gfni;
    } else if ((caps & kCapAvx2) != 0u) {
        max_isa = IsaLevel::Avx2;
    } else if ((caps & kCapAvx128) != 0u) {
        max_isa = IsaLevel::Avx128;
    } else if ((caps & kCapSsse3) != 0u) {
        max_isa = IsaLevel::Ssse3;
    } else if ((caps & kCapNeon) != 0u) {
        max_isa = IsaLevel::Neon;
    }
    g_host_max_isa.store(static_cast<int>(max_isa), std::memory_order_release);
    return max_isa;
}

bool isa_supported(IsaLevel level) noexcept {
    const uint32_t caps = cached_host_caps();
    switch (level) {
        case IsaLevel::Scalar:     return true;
        case IsaLevel::Neon:       return (caps & kCapNeon) != 0u;
        case IsaLevel::Ssse3:      return (caps & kCapSsse3) != 0u;
        case IsaLevel::Avx128:     return (caps & kCapAvx128) != 0u;
        case IsaLevel::Avx2:       return (caps & kCapAvx2) != 0u;
        case IsaLevel::Avx2Gfni:   return (caps & kCapAvx2Gfni) != 0u;
        case IsaLevel::Avx512:     return (caps & kCapAvx512) != 0u;
        case IsaLevel::Avx512Gfni: return (caps & kCapAvx512Gfni) != 0u;
    }
    return false;
}

namespace detail {
IsaLevel active_isa_level() noexcept {
#if defined(SERVAL_ENABLE_TEST_HOOKS)
    const int forced = g_forced_isa.load(std::memory_order_acquire);
    if (forced >= 0) {
        return static_cast<IsaLevel>(forced);
    }
#endif
    return supported_isa();
}
}  // namespace detail

#if defined(SERVAL_ENABLE_TEST_HOOKS)
bool set_forced_isa(IsaLevel level) noexcept {
    if (!isa_supported(level)) {
        return false;
    }
    g_forced_isa.store(static_cast<int>(level), std::memory_order_release);
    invalidate_kernel_table_cache();
    return true;
}

void clear_forced_isa() noexcept {
    g_forced_isa.store(-1, std::memory_order_release);
    invalidate_kernel_table_cache();
}

bool has_forced_isa() noexcept {
    return g_forced_isa.load(std::memory_order_acquire) >= 0;
}
#endif

namespace detail {

bool arm64_has_sha3() noexcept {
    return (cached_host_caps() & kCapNeonSha3) != 0u;
}

}  // namespace detail

}  // namespace serval
