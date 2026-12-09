// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA runtime CPU feature detection and test override hooks.
// Compiled WITHOUT -mavx2 / -mgfni / -mssse3 / -mpclmul so calling these
// functions can never execute an unsupported instruction on any host.

#if defined(__AVX__) || defined(__AVX2__) || defined(__GFNI__) || defined(__AVX512F__)
# error "src/cheetah_rateless_cpu.cpp must be compiled at strict baseline ISA"
#endif

#include "cheetah_rateless/dispatch.hpp"

#include <atomic>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
# if defined(_MSC_VER)
#  include <intrin.h>
# else
#  include <cpuid.h>
# endif
#endif

namespace cheetah {

namespace {

constexpr uint32_t kCapScalar   = 1u << 0u;
constexpr uint32_t kCapAvx2     = 1u << 1u;
constexpr uint32_t kCapAvx2Gfni = 1u << 2u;

uint32_t probe_host_caps() noexcept {
    uint32_t caps = kCapScalar;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(CHEETAH_RATELESS_HAS_X86_SIMD)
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
    if (max_leaf < 7u) {
        return caps;
    }

    if (!do_cpuid(1u, 0u)) {
        return caps;
    }
    const bool has_pclmul  = ((ecx >> 1u)  & 1u) != 0u;
    const bool has_ssse3   = ((ecx >> 9u)  & 1u) != 0u;
    const bool has_sse41   = ((ecx >> 19u) & 1u) != 0u;
    const bool has_sse42   = ((ecx >> 20u) & 1u) != 0u;
    const bool has_popcnt  = ((ecx >> 23u) & 1u) != 0u;
    const bool has_osxsave = ((ecx >> 27u) & 1u) != 0u;
    const bool has_avx     = ((ecx >> 28u) & 1u) != 0u;

    if (!has_osxsave || !has_avx || !has_ssse3 || !has_sse41 || !has_sse42 || !has_popcnt || !has_pclmul) {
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
    // Confirm OS preserves both XMM (bit 1) and YMM (bit 2) state.
    if ((xcr0 & 0x6u) != 0x6u) {
        return caps;
    }

    if (!do_cpuid(7u, 0u)) {
        return caps;
    }
    const bool has_avx2       = ((ebx >> 5u)  & 1u) != 0u;
    const bool has_gfni       = ((ecx >> 8u)  & 1u) != 0u;
    const bool has_vpclmulqdq = ((ecx >> 10u) & 1u) != 0u;

    if (has_avx2) {
        caps |= kCapAvx2;
        if (has_gfni && has_vpclmulqdq) {
            caps |= kCapAvx2Gfni;
        }
    }
#endif

    return caps;
}

std::atomic<uint32_t> g_host_caps{0u};

// -1 = no forced override; 0/1/2 = IsaLevel enum value.
std::atomic<int> g_forced_isa{-1};

uint32_t cached_host_caps() noexcept {
    uint32_t c = g_host_caps.load(std::memory_order_acquire);
    if (c != 0u) {
        return c;
    }
    c = probe_host_caps();
    g_host_caps.store(c, std::memory_order_release);
    return c;
}

}  // namespace

IsaLevel supported_isa() noexcept {
    const uint32_t caps = cached_host_caps();
    if ((caps & kCapAvx2Gfni) != 0u) {
        return IsaLevel::Avx2Gfni;
    }
    if ((caps & kCapAvx2) != 0u) {
        return IsaLevel::Avx2;
    }
    return IsaLevel::Scalar;
}

bool isa_supported(IsaLevel level) noexcept {
    const uint32_t caps = cached_host_caps();
    switch (level) {
        case IsaLevel::Scalar:   return true;
        case IsaLevel::Avx2:     return (caps & kCapAvx2) != 0u;
        case IsaLevel::Avx2Gfni: return (caps & kCapAvx2Gfni) != 0u;
    }
    return false;
}

IsaLevel active_isa() noexcept {
    const int forced = g_forced_isa.load(std::memory_order_acquire);
    if (forced >= 0) {
        return static_cast<IsaLevel>(forced);
    }
    return supported_isa();
}

bool set_forced_isa(IsaLevel level) noexcept {
    if (!isa_supported(level)) {
        return false;
    }
    g_forced_isa.store(static_cast<int>(level), std::memory_order_release);
    return true;
}

void clear_forced_isa() noexcept {
    g_forced_isa.store(-1, std::memory_order_release);
}

bool has_forced_isa() noexcept {
    return g_forced_isa.load(std::memory_order_acquire) >= 0;
}

}  // namespace cheetah
