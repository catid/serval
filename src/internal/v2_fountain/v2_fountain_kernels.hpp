#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure-POD SIMD kernel ABI for Serval v2 Mode-1 Fountain (PC6/PC5, P32).
// ZERO inline functions or templates here so SIMD leaf TUs emit zero
// executable .text COMDAT groups and zero weak FUNC symbols even at -O0.

#include <cstddef>
#include <cstdint>

namespace serval {
namespace v2 {
namespace fountain {

struct V2FountainKernelTable {
    const char* isa_name;

    // Arbitrary-length byte XORs (for tail/copy helpers).
    void (*xor_row)(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept;
    void (*xor_row_copy)(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t bytes) noexcept;

    // 64-byte aligned fixed-strip primitives (8 x GF(2^64) little-endian words per strip).
    void (*xor_64)(uint8_t* dst64, const uint8_t* src64) noexcept;
    // Returns 0u iff all 64 bytes are zero, and 1u iff any byte is nonzero (exact across all ISAs).
    uint64_t (*or_reduce_64)(const uint8_t* src64) noexcept;

    // In-place 8x8 bit-transpose involution over 8 contiguous 64-byte strips (512 B, 64 B-aligned).
    // Bit j of byte c in output plane s equals bit s of byte c in input row j.
    void (*transpose_8x64)(uint8_t* rows_8x64) noexcept;

    // Fused register-pinned 8x8 binary block-matrix multiply over bit-transposed 64-byte strips.
    // dst_transposed and src_transposed MUST be non-overlapping.
    // gfni_blocks has layout [bi * in_blocks + bj] where byte (7 - r) of gfni_blocks[...] holds
    // the 8-bit mask of input rows contributing to output row r (r in 0..7) within the 8x8 block.
    void (*panel_matvec_64)(uint8_t* dst_transposed,
                            const uint8_t* src_transposed,
                            const uint64_t* gfni_blocks,
                            uint32_t out_blocks,
                            uint32_t in_blocks) noexcept;

    void (*panel_matvec_xor_64)(uint8_t* dst_transposed,
                                const uint8_t* src_transposed,
                                const uint64_t* gfni_blocks,
                                uint32_t out_blocks,
                                uint32_t in_blocks) noexcept;

    // GF(2^64) mod (theta^64 + theta^4 + theta^3 + theta + 1, 0x1B) strip primitives (8 lanes / 64 B).
    void (*gf64_mul_64)(uint8_t* dst64, const uint8_t* src64, uint64_t scalar) noexcept;
    void (*gf64_xt_64)(uint8_t* dst64, const uint8_t* src64) noexcept;
    // dst64 = theta * dst64 ^ src64  (Horner accumulation step)
    void (*gf64_xt_xor_64)(uint8_t* dst64, const uint8_t* src64) noexcept;
    // dst64 ^= theta * src64
    void (*gf64_xor_xt_64)(uint8_t* dst64, const uint8_t* src64) noexcept;
};

// Leaf getters (defined in separate ISA-isolated TUs).
const V2FountainKernelTable& get_v2_fountain_kernels_scalar() noexcept;

#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && CHEETAH_RATELESS_HAS_X86_SIMD
const V2FountainKernelTable& get_v2_fountain_kernels_avx2_gfni() noexcept;
const V2FountainKernelTable& get_v2_fountain_kernels_avx512_gfni() noexcept;
#endif

// Non-inline dispatcher (defined in v2_fountain_kernels_scalar.cpp).
// isa_id uses SERVAL_ISA_* (0..7) or UINT32_MAX (SERVAL_V2_ISA_AUTO).
// Returns nullptr if requested ISA is invalid or unsupported on this host.
const V2FountainKernelTable* select_v2_fountain_kernels(uint32_t isa_id) noexcept;

}  // namespace fountain
}  // namespace v2
}  // namespace serval
