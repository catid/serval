#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "cheetah_rateless/types.hpp"

namespace cheetah {

// ============================================================================
// Runtime CPUID ISA Detection & Test Override Hooks
//   Compiled strictly at baseline ISA in src/cheetah_rateless_cpu.cpp so
//   calling these helpers can never SIGILL on any x86-64 or non-x86 host.
// ============================================================================

// Highest ISA level supported by the current host CPU & OS (cached atomically).
[[nodiscard]] IsaLevel supported_isa() noexcept;

// True iff the host CPU & OS safely support executing `level`.
//   - Scalar     : always true
//   - Neon       : ARM64 ASIMD / NEON
//   - Ssse3      : x86-64 SSSE3 + PCLMULQDQ
//   - Avx128     : Ssse3 + SSE4.1 + SSE4.2 + POPCNT + OSXSAVE + XCR0[YMM] + AVX
//   - Avx2       : Avx128 + AVX2 + FMA + BMI1 + BMI2
//   - Avx2Gfni   : Avx2 + GFNI + VPCLMULQDQ
//   - Avx512     : Avx2 + F16C + XCR0[ZMM/opmask] + AVX512{F,CD,BW,VL,DQ}
//   - Avx512Gfni : Avx512 + GFNI + VPCLMULQDQ
[[nodiscard]] bool isa_supported(IsaLevel level) noexcept;

// Currently active ISA level (returns the forced override if set, else supported_isa()).
[[nodiscard]] IsaLevel active_isa() noexcept;

// Override the active ISA level (single-threaded test/benchmark hook for
// differential parity testing across Scalar/AVX2/GFNI; do not race concurrently
// across threads with active codec calls).
// Returns false and leaves state unchanged if the host does not support `level`.
bool set_forced_isa(IsaLevel level) noexcept;

// Clear any forced ISA override so active_isa() reverts to supported_isa().
void clear_forced_isa() noexcept;

// Returns true iff a forced ISA override is currently active.
[[nodiscard]] bool has_forced_isa() noexcept;

// RAII guard for temporarily forcing an ISA level in single-threaded tests/benchmarks.
// Nested guards on the same thread restore cleanly in LIFO order.
class ScopedIsaOverride {
public:
    explicit ScopedIsaOverride(IsaLevel level) noexcept
        : had_prev_(has_forced_isa()), prev_(active_isa()), applied_(set_forced_isa(level)) {}

    ~ScopedIsaOverride() noexcept {
        if (!applied_) {
            return;
        }
        if (had_prev_) {
            (void)set_forced_isa(prev_);
        } else {
            clear_forced_isa();
        }
    }

    ScopedIsaOverride(const ScopedIsaOverride&) = delete;
    ScopedIsaOverride& operator=(const ScopedIsaOverride&) = delete;

    [[nodiscard]] bool applied() const noexcept { return applied_; }

private:
    bool had_prev_ = false;
    IsaLevel prev_ = IsaLevel::Scalar;
    bool applied_ = false;
};

}  // namespace cheetah
