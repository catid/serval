// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <sys/auxv.h>
#include <asm/hwcap.h>

namespace serval_sve2 {
static inline bool available() noexcept {
    constexpr unsigned long base = HWCAP_ASIMD | HWCAP_SHA3 | HWCAP_SVE | HWCAP_AES | HWCAP_PMULL;
    constexpr unsigned long ext = HWCAP2_SVE2 | HWCAP2_SVEAES | HWCAP2_SVEPMULL | HWCAP2_SVEBITPERM;
    return (getauxval(AT_HWCAP) & base) == base && (getauxval(AT_HWCAP2) & ext) == ext;
}
size_t vl_bytes() noexcept;
static inline bool available_wide() noexcept {
    return available() && vl_bytes() >= 32u;
}
void multiply(uint8_t*, const uint8_t*, size_t, const uint8_t*, const uint8_t*, bool) noexcept;
void r4(uint8_t*, const uint8_t*, size_t, const uint8_t* const*) noexcept;
}
