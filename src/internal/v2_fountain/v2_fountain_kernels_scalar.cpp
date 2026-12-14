// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure-baseline scalar compute kernels & cross-ISA dispatcher for Serval v2
// Mode-1 Fountain (PC6/PC5, P32). ZERO SIMD, ZERO tzcnt/lzcnt/popcnt, ZERO .init_array.

#include "internal/v2_fountain/v2_fountain_kernels.hpp"

#include <cstring>

#include "cheetah_rateless/dispatch.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define V2_FOUNTAIN_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define V2_FOUNTAIN_NOINLINE __declspec(noinline)
#else
#define V2_FOUNTAIN_NOINLINE
#endif

namespace serval {
namespace v2 {
namespace fountain {

namespace {

inline constexpr uint64_t kMask55 = 0x5555555555555555ULL;
inline constexpr uint64_t kMask33 = 0x3333333333333333ULL;
inline constexpr uint64_t kMask0F = 0x0F0F0F0F0F0F0F0FULL;
inline constexpr uint64_t kGf64PolyLocal = 0x1Bu;

// Explicit little-endian 64-bit load/store (host-endian independent, compiles to 1 mov on LE).
inline uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8u) |
           (static_cast<uint64_t>(p[2]) << 16u) |
           (static_cast<uint64_t>(p[3]) << 24u) |
           (static_cast<uint64_t>(p[4]) << 32u) |
           (static_cast<uint64_t>(p[5]) << 40u) |
           (static_cast<uint64_t>(p[6]) << 48u) |
           (static_cast<uint64_t>(p[7]) << 56u);
}

inline void store_le64(uint8_t* p, uint64_t v) noexcept {
    for (uint32_t i = 0u; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    }
}

void scalar_xor_row(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0u;
    for (; i + 8u <= bytes; i += 8u) {
        store_le64(dst + i, load_le64(dst + i) ^ load_le64(src + i));
    }
    for (; i < bytes; ++i) {
        dst[i] ^= src[i];
    }
}

void scalar_xor_row_copy(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t bytes) noexcept {
    size_t i = 0u;
    for (; i + 8u <= bytes; i += 8u) {
        store_le64(dst + i, load_le64(a + i) ^ load_le64(b + i));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

void scalar_xor_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        store_le64(dst64 + i, load_le64(dst64 + i) ^ load_le64(src64 + i));
    }
}

uint64_t scalar_or_reduce_64(const uint8_t* src64) noexcept {
    uint64_t acc = 0u;
    for (size_t i = 0u; i < 64u; i += 8u) {
        acc |= load_le64(src64 + i);
    }
    return (acc != 0u) ? 1u : 0u;
}

void scalar_transpose_8x64(uint8_t* rows_8x64) noexcept {
    for (size_t w = 0u; w < 8u; ++w) {
        uint64_t r[8];
        for (size_t j = 0u; j < 8u; ++j) {
            r[j] = load_le64(rows_8x64 + j * 64u + w * 8u);
        }
        // Stage 1: stride 1
        for (size_t p = 0u; p < 8u; p += 2u) {
            const uint64_t t = ((r[p] >> 1u) ^ r[p + 1u]) & kMask55;
            r[p + 1u] ^= t;
            r[p] ^= (t << 1u);
        }
        // Stage 2: stride 2
        for (size_t base = 0u; base < 8u; base += 4u) {
            for (size_t k = 0u; k < 2u; ++k) {
                const uint64_t t = ((r[base + k] >> 2u) ^ r[base + k + 2u]) & kMask33;
                r[base + k + 2u] ^= t;
                r[base + k] ^= (t << 2u);
            }
        }
        // Stage 3: stride 4
        for (size_t k = 0u; k < 4u; ++k) {
            const uint64_t t = ((r[k] >> 4u) ^ r[k + 4u]) & kMask0F;
            r[k + 4u] ^= t;
            r[k] ^= (t << 4u);
        }
        for (size_t j = 0u; j < 8u; ++j) {
            store_le64(rows_8x64 + j * 64u + w * 8u, r[j]);
        }
    }
}

inline uint8_t scalar_gf2p8_affine_byte(uint8_t b, uint64_t gfni_mat) noexcept {
    uint8_t out = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint8_t row_mask = static_cast<uint8_t>((gfni_mat >> ((7u - i) * 8u)) & 0xFFu);
        uint8_t p = static_cast<uint8_t>(b & row_mask);
        p ^= static_cast<uint8_t>(p >> 4u);
        p ^= static_cast<uint8_t>(p >> 2u);
        p ^= static_cast<uint8_t>(p >> 1u);
        out |= static_cast<uint8_t>((p & 1u) << i);
    }
    return out;
}

void scalar_panel_matvec_impl(uint8_t* dst_transposed,
                              const uint8_t* src_transposed,
                              const uint64_t* gfni_blocks,
                              uint32_t out_blocks,
                              uint32_t in_blocks,
                              bool accumulate_dst) noexcept {
    for (uint32_t bi = 0u; bi < out_blocks; ++bi) {
        uint8_t* dst_blk = dst_transposed + static_cast<size_t>(bi) * 512u;
        if (!accumulate_dst) {
            std::memset(dst_blk, 0, 512u);
        }
        const uint64_t* row_mats = gfni_blocks + static_cast<size_t>(bi) * in_blocks;
        for (uint32_t bj = 0u; bj < in_blocks; ++bj) {
            const uint64_t mat = row_mats[bj];
            if (mat == 0u) continue;
            const uint8_t* src_blk = src_transposed + static_cast<size_t>(bj) * 512u;
            // Fast 2x4-bit LUT per 8x8 block avoids 8 inner parity loops per byte.
            uint8_t lo_lut[16];
            uint8_t hi_lut[16];
            for (uint32_t v = 0u; v < 16u; ++v) {
                lo_lut[v] = scalar_gf2p8_affine_byte(static_cast<uint8_t>(v), mat);
                hi_lut[v] = scalar_gf2p8_affine_byte(static_cast<uint8_t>(v << 4u), mat);
            }
            for (size_t i = 0u; i < 512u; ++i) {
                const uint8_t b = src_blk[i];
                dst_blk[i] ^= static_cast<uint8_t>(lo_lut[b & 0x0Fu] ^ hi_lut[b >> 4u]);
            }
        }
    }
}

void scalar_panel_matvec_64(uint8_t* dst_transposed,
                            const uint8_t* src_transposed,
                            const uint64_t* gfni_blocks,
                            uint32_t out_blocks,
                            uint32_t in_blocks) noexcept {
    scalar_panel_matvec_impl(dst_transposed, src_transposed, gfni_blocks, out_blocks, in_blocks, false);
}

void scalar_panel_matvec_xor_64(uint8_t* dst_transposed,
                                const uint8_t* src_transposed,
                                const uint64_t* gfni_blocks,
                                uint32_t out_blocks,
                                uint32_t in_blocks) noexcept {
    scalar_panel_matvec_impl(dst_transposed, src_transposed, gfni_blocks, out_blocks, in_blocks, true);
}

inline uint64_t gf64_xt_u64(uint64_t a) noexcept {
    const uint64_t hi_mask = 0u - (a >> 63u);
    return (a << 1u) ^ (hi_mask & kGf64PolyLocal);
}

inline uint64_t gf64_mul_u64(uint64_t a, uint64_t b) noexcept {
    uint64_t acc = 0u;
    for (uint32_t bit = 0u; bit < 64u; ++bit) {
        const uint64_t m = 0u - (b & 1u);
        acc ^= (a & m);
        a = gf64_xt_u64(a);
        b >>= 1u;
    }
    return acc;
}

void scalar_gf64_mul_64(uint8_t* dst64, const uint8_t* src64, uint64_t scalar) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        store_le64(dst64 + i, gf64_mul_u64(load_le64(src64 + i), scalar));
    }
}

void scalar_gf64_xt_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        store_le64(dst64 + i, gf64_xt_u64(load_le64(src64 + i)));
    }
}

void scalar_gf64_xt_xor_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        const uint64_t d = load_le64(dst64 + i);
        const uint64_t s = load_le64(src64 + i);
        store_le64(dst64 + i, gf64_xt_u64(d) ^ s);
    }
}

void scalar_gf64_xor_xt_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        const uint64_t d = load_le64(dst64 + i);
        const uint64_t s = load_le64(src64 + i);
        store_le64(dst64 + i, d ^ gf64_xt_u64(s));
    }
}

constexpr V2FountainKernelTable kScalarTable = {
    "Scalar",
    &scalar_xor_row,
    &scalar_xor_row_copy,
    &scalar_xor_64,
    &scalar_or_reduce_64,
    &scalar_transpose_8x64,
    &scalar_panel_matvec_64,
    &scalar_panel_matvec_xor_64,
    &scalar_gf64_mul_64,
    &scalar_gf64_xt_64,
    &scalar_gf64_xt_xor_64,
    &scalar_gf64_xor_xt_64,
};

}  // namespace

const V2FountainKernelTable& get_v2_fountain_kernels_scalar() noexcept {
    return kScalarTable;
}

V2_FOUNTAIN_NOINLINE const V2FountainKernelTable* select_v2_fountain_kernels(uint32_t isa_id) noexcept {
    IsaLevel level = IsaLevel::Scalar;
    if (isa_id == 0xFFFFFFFFu) {
        level = active_isa();
    } else if (isa_id <= 7u) {
        level = static_cast<IsaLevel>(isa_id);
        if (!isa_supported(level)) {
            return nullptr;
        }
    } else {
        return nullptr;
    }

#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && CHEETAH_RATELESS_HAS_X86_SIMD
    if (level == IsaLevel::Avx512Gfni) {
        return &get_v2_fountain_kernels_avx512_gfni();
    }
    if (level == IsaLevel::Avx2Gfni) {
        return &get_v2_fountain_kernels_avx2_gfni();
    }
#endif
    // Scalar, Neon, Ssse3, Avx128, Avx2, Avx512 fall back to exact Scalar kernels
    // (Cycle-1 will add non-GFNI AVX2/AVX512/NEON panel leaves).
    return &kScalarTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
