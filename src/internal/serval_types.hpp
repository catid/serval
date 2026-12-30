#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include <cstddef>
#include <cstdint>

namespace serval {

inline constexpr uint32_t kVersionMajor = 3u;
inline constexpr uint32_t kVersionMinor = 0u;
inline constexpr uint32_t kVersionPatch = 0u;

[[nodiscard]] constexpr const char* version_string() noexcept {
    return "3.0.0";
}

inline constexpr size_t kCacheLineBytes = 64u;
inline constexpr size_t kSimdAlignment = 32u;
inline constexpr size_t kWorkspaceAlignment = 64u;

enum class IsaLevel : uint8_t {
    Scalar = 0,
    Neon = 1,
    Ssse3 = 2,
    Avx128 = 3,
    Avx2 = 4,
    Avx2Gfni = 5,
    Avx512 = 6,
    Avx512Gfni = 7,
#if defined(__wasm__)
    WasmSimd128 = 8,
#endif
};

[[nodiscard]] constexpr const char* isa_level_name(IsaLevel isa) noexcept {
    switch (isa) {
        case IsaLevel::Scalar:     return "Scalar";
        case IsaLevel::Neon:       return "Neon";
        case IsaLevel::Ssse3:      return "Ssse3";
        case IsaLevel::Avx128:     return "Avx128";
        case IsaLevel::Avx2:       return "Avx2";
        case IsaLevel::Avx2Gfni:   return "Avx2Gfni";
        case IsaLevel::Avx512:     return "Avx512";
        case IsaLevel::Avx512Gfni: return "Avx512Gfni";
#if defined(__wasm__)
        case IsaLevel::WasmSimd128: return "WasmSimd128";
#endif
    }
    return "Unknown";
}

[[nodiscard]] constexpr const char* isa_name(IsaLevel isa) noexcept {
    return isa_level_name(isa);
}

}  // namespace serval
