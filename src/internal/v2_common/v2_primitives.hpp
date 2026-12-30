#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Shared zero-heap, baseline-ISA-pure primitives for Serval v2:
//   - Overflow-checked arithmetic & non-wrapping address-span overlap checks
//   - SipHash-2-4 (RFC/Aumasson-Bernstein, zero AES/VAES)
//   - SHAKE128 (FIPS 202 reference PRF)
//   - SHA-256 & RFC 5869 HKDF-SHA256
//   - Artin-Schreier tower GF(2^8) -> GF(2^16) -> GF(2^32) -> GF(2^64)
//   - Exact R4/R6 frequency & coefficient evaluators
//   - Exact T32/T64 shifted-Cauchy & 1-byte marker tables (constexpr, 0 .init_array)
//   - Planar SIMD-dispatched packet arithmetic (KernelTable across all 7 ISA tiers)
//   - Unified 160-byte InternalStreamOptions validation & defaults

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "internal/serval_cpuid.hpp"
#include "internal/core/tower.hpp"
#include "internal/serval_compiler.hpp"
#include "internal/kernels/kernels.hpp"
#include "serval/serval.h"


// Internal compatibility constants & types mapping cleanly to public serval/serval.h.
using serval_uep_tier_t = serval_priority_t;
inline constexpr serval_uep_tier_t SERVAL_UEP_TIER_HIGH = SERVAL_HIGH;
inline constexpr serval_uep_tier_t SERVAL_UEP_TIER_MID  = SERVAL_MED;
inline constexpr serval_uep_tier_t SERVAL_UEP_TIER_LOW  = SERVAL_LOW;

inline constexpr serval_status_t SERVAL_STATUS_OK                    = SERVAL_OK;
inline constexpr serval_status_t SERVAL_STATUS_NEED_MORE_PACKETS     = SERVAL_EMPTY;
inline constexpr serval_status_t SERVAL_STATUS_NEED_DRAIN            = SERVAL_DRAIN;
inline constexpr serval_status_t SERVAL_STATUS_DEFERRED              = SERVAL_DEFERRED;
inline constexpr serval_status_t SERVAL_STATUS_DUPLICATE_PACKET      = SERVAL_DUPLICATE;
inline constexpr serval_status_t SERVAL_STATUS_DEPENDENT_REPAIR      = SERVAL_DEPENDENT;
inline constexpr serval_status_t SERVAL_STATUS_EXPIRED_UNRECOVERABLE = SERVAL_EXPIRED;
inline constexpr serval_status_t SERVAL_STATUS_INVALID_ARGUMENT      = SERVAL_INVALID;
inline constexpr serval_status_t SERVAL_STATUS_INVALID_SIZE          = SERVAL_SIZE;
inline constexpr serval_status_t SERVAL_STATUS_BAD_ALIGNMENT         = SERVAL_ALIGNMENT;
inline constexpr serval_status_t SERVAL_STATUS_WORKSPACE_TOO_SMALL   = SERVAL_SIZE;
inline constexpr serval_status_t SERVAL_STATUS_CAPACITY_EXCEEDED     = SERVAL_CAPACITY;
inline constexpr serval_status_t SERVAL_STATUS_INCONSISTENT_EQUATION = SERVAL_INCONSISTENT;
inline constexpr serval_status_t SERVAL_STATUS_UNSUPPORTED           = SERVAL_UNSUPPORTED;
inline constexpr serval_status_t SERVAL_STATUS_EXHAUSTED             = SERVAL_EXHAUSTED;

inline constexpr uint32_t SERVAL_V2_ISA_AUTO      = UINT32_MAX;
#if defined(__wasm__)
inline constexpr uint32_t SERVAL_V2_ISA_MAX = SERVAL_WASM_SIMD128 - 1u;
static_assert(SERVAL_V2_ISA_MAX == static_cast<uint32_t>(serval::IsaLevel::WasmSimd128));
#else
inline constexpr uint32_t SERVAL_V2_ISA_MAX = SERVAL_AVX512_GFNI - 1u;
#endif

using serval_wire_profile_t = uint32_t;
inline constexpr serval_wire_profile_t SERVAL_WIRE_V2_STREAM_R4  = 2u;
inline constexpr serval_wire_profile_t SERVAL_WIRE_V2_STREAM_T32 = 3u;
inline constexpr serval_wire_profile_t SERVAL_WIRE_V2_STREAM_UEP = 101u;

inline constexpr uint32_t SERVAL_V2_ROLE_UNSPECIFIED = 0u;
inline constexpr uint32_t SERVAL_V2_ROLE_ENCODER     = 1u;
inline constexpr uint32_t SERVAL_V2_ROLE_DECODER     = 2u;

inline constexpr uint32_t SERVAL_V2_LAW_DEFAULT             = 0u;
inline constexpr uint32_t SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY = 12u;
inline constexpr uint32_t SERVAL_V2_LAW_UEP_GF16_CAUCHY     = 13u;
inline constexpr uint32_t SERVAL_V2_LAW_UEP_GF32_CAUCHY     = 15u;

inline constexpr uint32_t SERVAL_V2_FLAG_FRAMED_VARLEN          = 1u << 4u;
inline constexpr uint32_t SERVAL_V2_FLAG_FIXED_PADDED           = 1u << 5u;

struct InternalStreamOptions {
    serval_wire_profile_t profile = SERVAL_WIRE_V2_STREAM_R4;
    uint32_t role = SERVAL_V2_ROLE_UNSPECIFIED;
    uint32_t flags = 0u;
    uint32_t isa = SERVAL_V2_ISA_AUTO;
    uint32_t w = 128u;
    uint32_t packet_bytes = 1408u;       // coded bytes (or max_packet_bytes on T32/UEP)
    uint32_t max_source_bytes = 1408u;   // user max_packet_bytes
    uint32_t fixed_size = 0u;
    uint32_t coding_law = SERVAL_V2_LAW_DEFAULT;
    uint32_t attempt = 0u;
    uint32_t u_cap = 256u;
    uint32_t v_max = 512u;
    uint32_t reorder_capacity = 64u;
    uint32_t pending_capacity = 64u;
    uint64_t session_epoch = 0u;
    uint64_t source_id = 0u;
    uint64_t block_id = 0u;
    uint8_t  code_seed[32]{};
};

namespace serval::v2 {

// ============================================================================
// 1. Checked Arithmetic, Alignment & Non-Wrapping Address-Span Helpers
// ============================================================================

[[nodiscard]] constexpr bool checked_add_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] constexpr bool checked_mul_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] constexpr bool align_up_64(size_t n, size_t& out) noexcept {
    constexpr size_t kMask = 63u;
    if (n > std::numeric_limits<size_t>::max() - kMask) {
        return false;
    }
    out = (n + kMask) & ~kMask;
    return true;
}

[[nodiscard]] inline bool is_aligned_64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

struct ByteSpan {
    uintptr_t lo = 0u;
    uintptr_t hi = 0u;
};

[[nodiscard]] inline bool make_span(const void* ptr, size_t len, ByteSpan& out) noexcept {
    if (len == 0u) {
        out = ByteSpan{0u, 0u};
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    if (len > static_cast<size_t>(std::numeric_limits<uintptr_t>::max() - base)) {
        return false;
    }
    out = ByteSpan{base, base + static_cast<uintptr_t>(len)};
    return true;
}

[[nodiscard]] constexpr bool spans_overlap(ByteSpan a, ByteSpan b) noexcept {
    if (a.lo == a.hi || b.lo == b.hi) {
        return false;
    }
    return (a.lo < b.hi) && (b.lo < a.hi);
}

[[nodiscard]] inline uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8u) |
           (static_cast<uint64_t>(p[2]) << 16u) |
           (static_cast<uint64_t>(p[3]) << 24u) |
           (static_cast<uint64_t>(p[4]) << 32u) |
           (static_cast<uint64_t>(p[5]) << 40u) |
           (static_cast<uint64_t>(p[6]) << 48u) |
           (static_cast<uint64_t>(p[7]) << 56u);
}

[[nodiscard]] inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void store_le64(uint8_t* p, uint64_t v) noexcept {
    for (uint32_t i = 0u; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    }
}

[[nodiscard]] inline uint16_t load_be16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8u) |
                                 static_cast<uint16_t>(p[1]));
}

inline void store_be16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[1] = static_cast<uint8_t>(v & 0xFFu);
}

[[nodiscard]] inline uint64_t load_be64(const uint8_t* p) noexcept {
    return (static_cast<uint64_t>(p[0]) << 56u) |
           (static_cast<uint64_t>(p[1]) << 48u) |
           (static_cast<uint64_t>(p[2]) << 40u) |
           (static_cast<uint64_t>(p[3]) << 32u) |
           (static_cast<uint64_t>(p[4]) << 24u) |
           (static_cast<uint64_t>(p[5]) << 16u) |
           (static_cast<uint64_t>(p[6]) << 8u) |
           static_cast<uint64_t>(p[7]);
}

inline void store_be64(uint8_t* p, uint64_t v) noexcept {
    for (uint32_t i = 0u; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (56u - 8u * i)) & 0xFFu);
    }
}

[[nodiscard]] inline uint32_t cauchy_coeff_gf32(const serval::Gf16LogExpTables& tbl,
                                                uint32_t k,
                                                uint64_t source_seq) noexcept {
    const uint32_t x_k = 0x80000000u | (k & 0x7FFFFFFFu);
    const uint32_t y_s = static_cast<uint32_t>(source_seq) & 0x7FFFFFFFu;
    return serval::gf32_inv_log_with_tables(x_k ^ y_s, tbl);
}

[[nodiscard]] constexpr uint32_t cauchy_coeff_gf32(uint32_t k, uint64_t source_seq) noexcept {
    const uint32_t x_k = 0x80000000u | (k & 0x7FFFFFFFu);
    const uint32_t y_s = static_cast<uint32_t>(source_seq) & 0x7FFFFFFFu;
    if (std::is_constant_evaluated()) {
        return serval::gf32_inv(x_k ^ y_s);
    }
    return serval::gf32_inv_log(x_k ^ y_s);
}

// ============================================================================
// 2. Non-AES Cryptographic PRFs: SipHash-2-4, SHAKE128, SHA-256 & HKDF-SHA256
// ============================================================================

[[nodiscard]] uint64_t siphash24(uint64_t k0, uint64_t k1, const uint8_t* msg, size_t len) noexcept;
[[nodiscard]] uint64_t siphash24_key16(const uint8_t key[16], const uint8_t* msg, size_t len) noexcept;


// ============================================================================
// 3. Artin-Schreier Tower GF(2^8) -> GF(2^16) -> GF(2^32)
//    Base GF(2^8) = 0x11D, GF(2^16) = u^2+u+0x20, GF(2^32) = v^2+v+0x2000.
// ============================================================================

inline constexpr uint32_t kT32ShiftT = 0x80000000u;

// Fast runtime GF(2^16) & GF(2^32) helpers using canonical g = 0x0104 exp/log table.
[[nodiscard]] inline uint16_t gf16_pow_fast(uint16_t base, uint32_t exp) noexcept {
    if (exp == 0u) {
        return 1u;
    }
    if (base == 0u) {
        return 0u;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    const uint32_t lg = tbl.log_table[base];
    const uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(lg) * exp) % 65535u);
    return tbl.exp_table[idx];
}

// Multiply GF(2^32) scalar by GF(2^16) scalar (subfield action on lo16 & hi16).
[[nodiscard]] inline uint32_t gf32_mul_gf16(const serval::Gf16LogExpTables& tbl,
                                            uint32_t a32,
                                            uint16_t b16) noexcept {
    const uint16_t lo = serval::gf16_mul_log(tbl, static_cast<uint16_t>(a32), b16);
    const uint16_t hi = serval::gf16_mul_log(tbl, static_cast<uint16_t>(a32 >> 16u), b16);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

[[nodiscard]] inline uint32_t gf32_mul_gf16(uint32_t a32, uint16_t b16) noexcept {
    return gf32_mul_gf16(serval::gf16_log_exp_tables(), a32, b16);
}

// Exact constexpr lookup tables for T32 and 1-byte variable-length marker (0 .init_array).
struct TinyTables {
    uint32_t c32[128]{};
    uint8_t marker_inv_gf8[128]{};
};

constexpr TinyTables make_tiny_tables() noexcept {
    TinyTables t{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        t.c32[z] = serval::gf32_inv(kT32ShiftT ^ z);
        t.marker_inv_gf8[z] = serval::gf8_inv(static_cast<uint8_t>(0x80u ^ z));
    }
    return t;
}

inline constexpr TinyTables kTinyTables = make_tiny_tables();
static_assert(serval::gf32_mul(kT32ShiftT ^ 0u, kTinyTables.c32[0]) == 1u);
static_assert(serval::gf8_mul(0x80u ^ 42u, kTinyTables.marker_inv_gf8[42]) == 1u);

static_assert(cauchy_coeff_gf32(60u, 4121u) == 0xc398e5b6u);
static_assert(cauchy_coeff_gf32(60u, 12791u) == 0x9af17028u);
static_assert(cauchy_coeff_gf32(61u, 4121u) == 0x97354cc2u);
static_assert(cauchy_coeff_gf32(61u, 12791u) == 0x8c06fa19u);

// ============================================================================
// 4. Serval v3 Tiered Coprime Pure-XOR CRT + Odd GF(2^16) Moments Evaluators
// ============================================================================

inline constexpr uint16_t kV3SkipSlot = 0xFFFFu;

// Division-free exact reduction of any uint64_t modulo 65535 = 2^16 - 1.
[[nodiscard]] constexpr uint32_t mod65535_u64(uint64_t s) noexcept {
    uint32_t f = static_cast<uint32_t>(s & 0xFFFFULL) +
                 static_cast<uint32_t>((s >> 16u) & 0xFFFFULL) +
                 static_cast<uint32_t>((s >> 32u) & 0xFFFFULL) +
                 static_cast<uint32_t>(s >> 48u);
    f = (f & 0xFFFFu) + (f >> 16u);
    f = (f & 0xFFFFu) + (f >> 16u);
    return (f >= 65535u) ? (f - 65535u) : f;
}

static_assert(mod65535_u64(0ULL) == 0u);
static_assert(mod65535_u64(65535ULL) == 0u);
static_assert(mod65535_u64(65536ULL) == 1u);
static_assert(mod65535_u64(0xFFFFFFFFFFFFFFFFULL) == 0u);
static_assert(mod65535_u64(0x123456789ABCDEF0ULL) == static_cast<uint32_t>(0x123456789ABCDEF0ULL % 65535ULL));

struct V3CrtTier {
    uint8_t  tier = 0u;          // 0: (15,16,17), 1: (63,64,65), 2: (127,128,129)
    uint8_t  taps = 2u;          // active strided taps per bank (5 -> 15 CRT reads on tier 0; 16 -> 48 on tiers 1/2)
    uint8_t  s0 = 2u;            // coprime stride bank 0 (2, 11, 11)
    uint8_t  s1 = 3u;            // coprime stride bank 1 (3, 13, 13)
    uint8_t  s2 = 5u;            // coprime stride bank 2 (5, 17, 17)
    uint8_t  inv_s0 = 8u;        // modular inverse of s0 mod m0 (8, 23, 104)
    uint8_t  inv_s1 = 11u;       // modular inverse of s1 mod m1 (11, 5, 69)
    uint8_t  inv_s2 = 7u;        // modular inverse of s2 mod m2 (7, 23, 38)
    uint16_t m0 = 15u;
    uint16_t m1 = 16u;
    uint16_t m2 = 17u;
    uint16_t off1 = 15u;         // stored slot base of bank 1 (15, 63, 127)
    uint16_t off2 = 31u;         // stored slot base of bank 2 (31, 127, 255)
    uint16_t crt_slots = 48u;    // stored CRT slots (48, 192, 384)
};
static_assert(sizeof(V3CrtTier) == 20u);

[[nodiscard]] constexpr V3CrtTier v3_crt_tier_for_w(uint32_t w) noexcept {
    V3CrtTier t{};
    if (w <= 128u) {
        t.tier = 0u; t.taps = 2u;
        t.s0 = 2u; t.s1 = 3u; t.s2 = 5u;
        t.inv_s0 = 4u; t.inv_s1 = 3u; t.inv_s2 = 2u;
        t.m0 = 7u; t.m1 = 8u; t.m2 = 9u;
        t.off1 = 7u; t.off2 = 15u; t.crt_slots = 24u;
    } else if (w <= 255u) {
        t.tier = 0u; t.taps = 2u;
        t.s0 = 2u; t.s1 = 3u; t.s2 = 5u;
        t.inv_s0 = 8u; t.inv_s1 = 11u; t.inv_s2 = 7u;
        t.m0 = 15u; t.m1 = 16u; t.m2 = 17u;
        t.off1 = 15u; t.off2 = 31u; t.crt_slots = 48u;
    } else if (w <= 2048u) {
        t.tier = 1u; t.taps = 6u;
        t.s0 = 11u; t.s1 = 13u; t.s2 = 17u;
        t.inv_s0 = 23u; t.inv_s1 = 5u; t.inv_s2 = 23u;
        t.m0 = 63u; t.m1 = 64u; t.m2 = 65u;
        t.off1 = 63u; t.off2 = 127u; t.crt_slots = 192u;
    } else {
        t.tier = 2u; t.taps = 8u;
        t.s0 = 11u; t.s1 = 13u; t.s2 = 17u;
        t.inv_s0 = 104u; t.inv_s1 = 69u; t.inv_s2 = 38u;
        t.m0 = 127u; t.m1 = 128u; t.m2 = 129u;
        t.off1 = 127u; t.off2 = 255u; t.crt_slots = 384u;
    }
    return t;
}

static_assert(((2u * 8u) % 15u) == 1u);
static_assert(((3u * 11u) % 16u) == 1u);
static_assert(((5u * 7u) % 17u) == 1u);
static_assert(((11u * 23u) % 63u) == 1u);
static_assert(((13u * 5u) % 64u) == 1u);
static_assert(((17u * 23u) % 65u) == 1u);
static_assert(((11u * 104u) % 127u) == 1u);
static_assert(((13u * 69u) % 128u) == 1u);
static_assert(((17u * 38u) % 129u) == 1u);

// Division-free 64->32 CRT residue reduction (0 64-bit divq / __umoddi3 on x86, ARM64, wasm32).
// Exact 32-bit Barrett division-free remainders for x < 33,000 (verified 0..32,999).
[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t v3_barrett_mod7(uint32_t x) noexcept {
    return x - (((x * 0x12493u) >> 19u) * 7u);
}
[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t v3_barrett_mod9(uint32_t x) noexcept {
    return x - (((x * 0x0E38Fu) >> 19u) * 9u);
}
static_assert(v3_barrett_mod7(32999u) == 32999u % 7u);
static_assert(v3_barrett_mod9(32999u) == 32999u % 9u);
[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t v3_barrett_mod15(uint32_t x) noexcept {
    return x - (((x * 0x8889u) >> 19u) * 15u);
}
[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t v3_barrett_mod17(uint32_t x) noexcept {
    return x - (((x * 0x7879u) >> 19u) * 17u);
}
[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t v3_barrett_mod63(uint32_t x) noexcept {
    return x - (((x * 0x8209u) >> 21u) * 63u);
}
[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t v3_barrett_mod65(uint32_t x) noexcept {
    return x - (((x * 0x0FC1u) >> 18u) * 65u);
}
[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t v3_barrett_mod127(uint32_t x) noexcept {
    return x - (((x * 0x8103u) >> 22u) * 127u);
}
[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t v3_barrett_mod129(uint32_t x) noexcept {
    return x - (((x * 0x3F81u) >> 21u) * 129u);
}

static_assert(v3_barrett_mod15(32999u) == 32999u % 15u);
static_assert(v3_barrett_mod17(32999u) == 32999u % 17u);
static_assert(v3_barrett_mod63(32999u) == 32999u % 63u);
static_assert(v3_barrett_mod65(32999u) == 32999u % 65u);
static_assert(v3_barrett_mod127(32999u) == 32999u % 127u);
static_assert(v3_barrett_mod129(32999u) == 32999u % 129u);

inline constexpr void v3_crt_residues(const V3CrtTier& ct,
                                      uint64_t s,
                                      uint32_t& r0,
                                      uint32_t& r1,
                                      uint32_t& r2) noexcept {
    r1 = static_cast<uint32_t>(s) & (static_cast<uint32_t>(ct.m1) - 1u);
    if (ct.tier == 0u) {
        if (ct.m0 == 7u) {
            uint32_t f12;
            if ((s >> 32u) == 0u) {
                const uint32_t u = static_cast<uint32_t>(s);
                f12 = (u & 0xFFFu) + ((u >> 12u) & 0xFFFu) + (u >> 24u);
            } else {
                const uint32_t f24 = static_cast<uint32_t>(s & 0xFFFFFFULL) +
                                     static_cast<uint32_t>((s >> 24u) & 0xFFFFFFULL) +
                                     static_cast<uint32_t>(s >> 48u);
                f12 = (f24 & 0xFFFu) + ((f24 >> 12u) & 0xFFFu) + (f24 >> 24u);
            }
            r0 = v3_barrett_mod7(f12);
            r2 = v3_barrett_mod9(f12);
        } else {
            const uint32_t m16 = mod65535_u64(s);
            const uint32_t m8 = (m16 & 0xFFu) + (m16 >> 8u);
            r0 = v3_barrett_mod15(m8);
            r2 = v3_barrett_mod17(m8);
        }
    } else if (ct.tier == 1u) {
        const uint32_t f24 = static_cast<uint32_t>(s & 0xFFFFFFULL) +
                             static_cast<uint32_t>((s >> 24u) & 0xFFFFFFULL) +
                             static_cast<uint32_t>(s >> 48u);
        const uint32_t f12 = (f24 & 0xFFFu) + ((f24 >> 12u) & 0xFFFu) + (f24 >> 24u);
        r0 = v3_barrett_mod63(f12);
        r2 = v3_barrett_mod65(f12);
    } else {
        const uint32_t f28 = static_cast<uint32_t>(s & 0x0FFFFFFFULL) +
                             static_cast<uint32_t>((s >> 28u) & 0x0FFFFFFFULL) +
                             static_cast<uint32_t>(s >> 56u);
        const uint32_t f14 = (f28 & 0x3FFFu) + ((f28 >> 14u) & 0x3FFFu) + (f28 >> 28u);
        r0 = v3_barrett_mod127(f14);
        r2 = v3_barrett_mod129(f14);
    }
}

inline constexpr void v3_crt_stored_slots(const V3CrtTier& ct,
                                          uint64_t s,
                                          uint16_t& slot0,
                                          uint16_t& slot1,
                                          uint16_t& slot2) noexcept {
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
    v3_crt_residues(ct, s, r0, r1, r2);
    slot0 = static_cast<uint16_t>(r0);
    slot1 = static_cast<uint16_t>(ct.off1 + r1);
    slot2 = static_cast<uint16_t>(ct.off2 + r2);
}

// Global unshifted odd-power GF(2^16) moment monomials {y_s^1, y_s^3, y_s^5, y_s^7}
// with y_s = (s mod 65535) + 1 in GF(2^16)^* (never zero, zero origin-shift on slide).
struct V3Gf8OddPowsTable {
    uint32_t p[256]{};
};

consteval V3Gf8OddPowsTable make_v3_gf8_odd_pows() noexcept {
    V3Gf8OddPowsTable t{};
    for (uint32_t y = 1u; y < 256u; ++y) {
        const uint8_t y1 = static_cast<uint8_t>(y);
        const uint8_t y2 = serval::gf8_mul_slow(y1, y1);
        const uint8_t y3 = serval::gf8_mul_slow(y2, y1);
        const uint8_t y5 = serval::gf8_mul_slow(y3, y2);
        const uint8_t y7 = serval::gf8_mul_slow(y5, y2);
        t.p[y] = static_cast<uint32_t>(y1) |
                 (static_cast<uint32_t>(y3) << 8u) |
                 (static_cast<uint32_t>(y5) << 16u) |
                 (static_cast<uint32_t>(y7) << 24u);
    }
    return t;
}

inline constexpr V3Gf8OddPowsTable kV3Gf8OddPows = make_v3_gf8_odd_pows();

// 2 KiB L1d-resident branchless GF(2^16) = GF(2^8)[beta]/(beta^2 + beta + 0x20) odd-power helper
// avoiding 384 KiB Gf16LogExpTables random gather misses & L1d pollution on Tier 1/2 window slides.
struct V3Gf16FastPowTable {
    uint8_t  sq[256]{};
    uint8_t  a20_sq[256]{};
    uint16_t log_z[256]{};
    uint8_t  exp_z[1024]{};
};

consteval V3Gf16FastPowTable make_v3_gf16_fast_pow_table() noexcept {
    V3Gf16FastPowTable t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        const uint8_t x8 = static_cast<uint8_t>(x);
        const uint8_t s2 = serval::gf8_mul_slow(x8, x8);
        t.sq[x] = s2;
        t.a20_sq[x] = serval::gf8_mul_slow(0x20u, s2);
    }
    t.log_z[0] = 510u;
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp_z[i] = cur;
        t.exp_z[i + 255u] = cur;
        t.log_z[cur] = static_cast<uint16_t>(i);
        cur = serval::gf8_mul_slow(cur, 0x02u);
    }
    return t;
}

inline constexpr V3Gf16FastPowTable kV3Gf16FastPow = make_v3_gf16_fast_pow_table();

constexpr SERVAL_FORCE_INLINE void v3_gf16_odd_pows_fast(uint16_t y, uint16_t out[4]) noexcept {
    if ((y >> 8u) == 0u) {
        const uint32_t pk = kV3Gf8OddPows.p[y];
        out[0] = static_cast<uint16_t>(pk & 0xFFu);
        out[1] = static_cast<uint16_t>((pk >> 8u) & 0xFFu);
        out[2] = static_cast<uint16_t>((pk >> 16u) & 0xFFu);
        out[3] = static_cast<uint16_t>(pk >> 24u);
        return;
    }
    const uint8_t y0 = static_cast<uint8_t>(y & 0xFFu);
    const uint8_t y1 = static_cast<uint8_t>(y >> 8u);
    const uint8_t z1 = kV3Gf16FastPow.sq[y1];
    const uint8_t a20_z1 = kV3Gf16FastPow.a20_sq[y1];
    const uint8_t z0 = static_cast<uint8_t>(kV3Gf16FastPow.sq[y0] ^ a20_z1);
    const uint32_t lz0 = kV3Gf16FastPow.log_z[z0];
    const uint32_t lz1a = kV3Gf16FastPow.log_z[a20_z1];
    const uint32_t lzs = kV3Gf16FastPow.log_z[static_cast<uint8_t>(z0 ^ z1)];
    auto step_z = [&](uint8_t& a0, uint8_t& a1) noexcept -> uint16_t {
        const uint8_t p0 = kV3Gf16FastPow.exp_z[kV3Gf16FastPow.log_z[a0] + lz0];
        const uint8_t p1 = kV3Gf16FastPow.exp_z[kV3Gf16FastPow.log_z[a1] + lz1a];
        const uint8_t p2 = kV3Gf16FastPow.exp_z[kV3Gf16FastPow.log_z[static_cast<uint8_t>(a0 ^ a1)] + lzs];
        a0 = static_cast<uint8_t>(p0 ^ p1);
        a1 = static_cast<uint8_t>(p0 ^ p2);
        return static_cast<uint16_t>(a0) | static_cast<uint16_t>(static_cast<uint16_t>(a1) << 8u);
    };
    uint8_t c0 = y0, c1 = y1;
    out[0] = y;
    out[1] = step_z(c0, c1);
    out[2] = step_z(c0, c1);
    out[3] = step_z(c0, c1);
}

consteval bool verify_v3_gf16_odd_pows_ce() noexcept {
    const uint16_t samples[] = {1u, 2u, 255u, 256u, 257u, 0x1234u, 0x8000u, 0xBEEFu, 0xFFFFu};
    for (uint16_t y : samples) {
        uint16_t out[4]{};
        v3_gf16_odd_pows_fast(y, out);
        auto mul16_ref = [](uint16_t a, uint16_t b) constexpr noexcept -> uint16_t {
            const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu), a1 = static_cast<uint8_t>(a >> 8u);
            const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu), b1 = static_cast<uint8_t>(b >> 8u);
            const uint8_t p0 = serval::gf8_mul_slow(a0, b0);
            const uint8_t p1 = serval::gf8_mul_slow(0x20u, serval::gf8_mul_slow(a1, b1));
            const uint8_t p2 = serval::gf8_mul_slow(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
            return static_cast<uint16_t>(p0 ^ p1) | static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p2) << 8u);
        };
        const uint16_t y2 = mul16_ref(y, y);
        const uint16_t y3 = mul16_ref(y2, y);
        const uint16_t y5 = mul16_ref(y3, y2);
        const uint16_t y7 = mul16_ref(y5, y2);
        if (out[0] != y || out[1] != y3 || out[2] != y5 || out[3] != y7) return false;
    }
    return true;
}
static_assert(verify_v3_gf16_odd_pows_ce());

[[nodiscard]] constexpr SERVAL_FORCE_INLINE uint32_t mod255_from_m16(uint32_t m16) noexcept {
    uint32_t x = (m16 & 0xFFu) + (m16 >> 8u);
    x = (x & 0xFFu) + (x >> 8u);
    return (x >= 255u) ? (x - 255u) : x;
}
static_assert(mod255_from_m16(0u) == 0u);
static_assert(mod255_from_m16(254u) == 254u);
static_assert(mod255_from_m16(255u) == 0u);
static_assert(mod255_from_m16(256u) == 1u);
static_assert(mod255_from_m16(65534u) == 65534u % 255u);

[[nodiscard]] SERVAL_FORCE_INLINE uint16_t v3_gf16_mul_gf8_fast(uint16_t wm, uint8_t yp) noexcept {
    if (yp == 0u) return 0u;
    const uint32_t lyp = serval::kGf8Tables.log_table[yp];
    const uint8_t lo = static_cast<uint8_t>(wm & 0xFFu);
    const uint8_t hi = static_cast<uint8_t>(wm >> 8u);
    const uint8_t r_lo = (lo != 0u)
        ? serval::kGf8Tables.exp_table[static_cast<uint32_t>(serval::kGf8Tables.log_table[lo]) + lyp]
        : 0u;
    const uint8_t r_hi = (hi != 0u)
        ? serval::kGf8Tables.exp_table[static_cast<uint32_t>(serval::kGf8Tables.log_table[hi]) + lyp]
        : 0u;
    return static_cast<uint16_t>(r_lo) | static_cast<uint16_t>(static_cast<uint16_t>(r_hi) << 8u);
}

inline void v3_prep_patch_pkt(const V3CrtTier& ct,
                              const serval::Gf16LogExpTables& tbl,
                              uint64_t s,
                              uint16_t& slot0,
                              uint16_t& slot1,
                              uint16_t& slot2,
                              uint16_t out_yp[4]) noexcept {
    const uint32_t r1 = static_cast<uint32_t>(s) & (static_cast<uint32_t>(ct.m1) - 1u);
    if (ct.tier == 0u) {
        uint32_t m8;
        if (SERVAL_LIKELY((s >> 32u) == 0u)) {
            const uint32_t u = static_cast<uint32_t>(s);
            const uint32_t m16 = (u & 0xFFFFu) + (u >> 16u);
            m8 = (m16 & 0xFFu) + (m16 >> 8u);
            if (ct.m0 == 7u) {
                const uint32_t f12 = (u & 0xFFFu) + ((u >> 12u) & 0xFFFu) + (u >> 24u);
                slot0 = static_cast<uint16_t>(v3_barrett_mod7(f12));
                slot1 = static_cast<uint16_t>(ct.off1 + r1);
                slot2 = static_cast<uint16_t>(ct.off2 + v3_barrett_mod9(f12));
            } else {
                slot0 = static_cast<uint16_t>(v3_barrett_mod15(m8));
                slot1 = static_cast<uint16_t>(ct.off1 + r1);
                slot2 = static_cast<uint16_t>(ct.off2 + v3_barrett_mod17(m8));
            }
        } else {
            const uint32_t m16 = mod65535_u64(s);
            m8 = (m16 & 0xFFu) + (m16 >> 8u);
            if (ct.m0 == 7u) {
                const uint32_t f24 = static_cast<uint32_t>(s & 0xFFFFFFULL) +
                                     static_cast<uint32_t>((s >> 24u) & 0xFFFFFFULL) +
                                     static_cast<uint32_t>(s >> 48u);
                const uint32_t f12 = (f24 & 0xFFFu) + ((f24 >> 12u) & 0xFFFu) + (f24 >> 24u);
                slot0 = static_cast<uint16_t>(v3_barrett_mod7(f12));
                slot1 = static_cast<uint16_t>(ct.off1 + r1);
                slot2 = static_cast<uint16_t>(ct.off2 + v3_barrett_mod9(f12));
            } else {
                slot0 = static_cast<uint16_t>(v3_barrett_mod15(m8));
                slot1 = static_cast<uint16_t>(ct.off1 + r1);
                slot2 = static_cast<uint16_t>(ct.off2 + v3_barrett_mod17(m8));
            }
        }
        uint32_t m255 = (m8 & 0xFFu) + (m8 >> 8u);
        m255 = (m255 & 0xFFu) + (m255 >> 8u);
        const uint32_t y8 = ((m255 >= 255u) ? (m255 - 255u) : m255) + 1u;
        const uint32_t pk = kV3Gf8OddPows.p[y8];
        out_yp[0] = static_cast<uint16_t>(pk & 0xFFu);
        out_yp[1] = static_cast<uint16_t>((pk >> 8u) & 0xFFu);
        out_yp[2] = static_cast<uint16_t>((pk >> 16u) & 0xFFu);
        out_yp[3] = static_cast<uint16_t>(pk >> 24u);
        return;
    }
    uint32_t r0 = 0u, r2 = 0u;
    if (ct.tier == 1u) {
        const uint32_t f24 = static_cast<uint32_t>(s & 0xFFFFFFULL) +
                             static_cast<uint32_t>((s >> 24u) & 0xFFFFFFULL) +
                             static_cast<uint32_t>(s >> 48u);
        const uint32_t f12 = (f24 & 0xFFFu) + ((f24 >> 12u) & 0xFFFu) + (f24 >> 24u);
        r0 = v3_barrett_mod63(f12);
        r2 = v3_barrett_mod65(f12);
    } else {
        const uint32_t f28 = static_cast<uint32_t>(s & 0x0FFFFFFFULL) +
                             static_cast<uint32_t>((s >> 28u) & 0x0FFFFFFFULL) +
                             static_cast<uint32_t>(s >> 56u);
        const uint32_t f14 = (f28 & 0x3FFFu) + ((f28 >> 14u) & 0x3FFFu) + (f28 >> 28u);
        r0 = v3_barrett_mod127(f14);
        r2 = v3_barrett_mod129(f14);
    }
    slot0 = static_cast<uint16_t>(r0);
    slot1 = static_cast<uint16_t>(ct.off1 + r1);
    slot2 = static_cast<uint16_t>(ct.off2 + r2);

    (void)tbl;
    v3_gf16_odd_pows_fast(static_cast<uint16_t>(mod65535_u64(s) + 1u), out_yp);
}

inline void v3_ypows4(const V3CrtTier& ct,
                      const serval::Gf16LogExpTables& tbl,
                      uint64_t s,
                      uint16_t out[4]) noexcept {
    if (ct.tier == 0u) {
        uint32_t m8;
        if (SERVAL_LIKELY((s >> 32u) == 0u)) {
            const uint32_t u = static_cast<uint32_t>(s);
            const uint32_t m16 = (u & 0xFFFFu) + (u >> 16u);
            m8 = (m16 & 0xFFu) + (m16 >> 8u);
        } else {
            const uint32_t m16 = mod65535_u64(s);
            m8 = (m16 & 0xFFu) + (m16 >> 8u);
        }
        uint32_t m255 = (m8 & 0xFFu) + (m8 >> 8u);
        m255 = (m255 & 0xFFu) + (m255 >> 8u);
        const uint32_t y8 = ((m255 >= 255u) ? (m255 - 255u) : m255) + 1u;
        const uint32_t pk = kV3Gf8OddPows.p[y8];
        out[0] = static_cast<uint16_t>(pk & 0xFFu);
        out[1] = static_cast<uint16_t>((pk >> 8u) & 0xFFu);
        out[2] = static_cast<uint16_t>((pk >> 16u) & 0xFFu);
        out[3] = static_cast<uint16_t>(pk >> 24u);
        return;
    }
    (void)tbl;
    v3_gf16_odd_pows_fast(static_cast<uint16_t>(mod65535_u64(s) + 1u), out);
}

struct V3DiffBatch {
    static constexpr uint32_t kCap = 64u;
    const uint8_t* p_ptrs[kCap]{};
    uint16_t s0[kCap]{};
    uint16_t s1[kCap]{};
    uint16_t s2[kCap]{};
    uint16_t yp[4u * kCap]{};
    uint16_t rem_small[kCap]{};
    uint16_t add_small[kCap]{};
    uint32_t p_cnt = 0u;
};

struct V3LazyDirtyOp1 {
    uint8_t*       dst_slot;
    const uint8_t* xor_ptr;
    uint8_t        cf;
};
struct V3LazyDirtyOp2 {
    uint8_t*       dst_slot;
    const uint8_t* xp0;
    const uint8_t* xp1;
    uint8_t        cf;
};
struct V3LazyDirtyOpVar {
    uint8_t* dst_slot;
    uint16_t xor_off;
    uint8_t  xor_cnt;
    uint8_t  cf;
    bool     ovw;
};

struct V3RowPlan {
    uint16_t eval_slots[48]{};
    uint8_t  eval_coeffs[48]{};
    uint16_t base0 = 0u;
    uint16_t base1 = 0u;
    uint16_t base2 = 0u;
    uint16_t pre_add_off[64]{};
    uint16_t wm16[4]{};
    uint16_t log_wm16[4]{};
    uint8_t  slot_w0[128]{};
    uint8_t  slot_w1[128]{};
    uint8_t  slot_w2[130]{};
    uint64_t crt_pop_bits[6]{};
    uint64_t crt_q_lo[192]{};
    uint64_t crt_q_mask[192]{};
    static constexpr uint32_t kMaxLazyXorPtrs = 432u;
    static constexpr uint32_t kMaxLazyRhs = 5u;
    static constexpr uint32_t kMaxLazyOps = 56u;
    struct LazyRhsOp {
        uint32_t coeff32;
        uint16_t piv_slot;
        uint16_t pad;
    };
    struct LazyRhsItem {
        uint64_t repair_ord;
        uint64_t win_start;
        uint64_t win_end;
        uint32_t inv_piv;
        uint16_t p_slot;
        uint8_t  down_off;
        uint8_t  down_cnt;
        uint8_t  up_off;
        uint8_t  up_cnt;
        uint16_t pad;
    };
    const uint8_t* lazy_xor_ptrs[kMaxLazyXorPtrs]{};
    const uint8_t* lazy_unch_ptrs[96]{};
    uint8_t lazy_unch_cf[96]{};
    V3LazyDirtyOp1 lazy_ops1[24]{};
    V3LazyDirtyOp2 lazy_ops2[24]{};
    V3LazyDirtyOpVar lazy_ops_var[24]{};
    bool lazy_all3_crt = false;
    uint16_t n_lazy_ops = 0u;
    uint64_t lazy_min_win_start = ~uint64_t{0u};
    uint64_t lazy_max_win_end = 0u;
    LazyRhsItem lazy_rhs_items[kMaxLazyRhs]{};
    LazyRhsOp   lazy_rhs_ops[kMaxLazyOps]{};
    V3DiffBatch diff_batch{};
};

void v3_make_emit_coeffs(const V3CrtTier& ct,
                         const uint8_t code_seed[32],
                         uint64_t session_epoch,
                         uint64_t repair_ord,
                         uint16_t out_slots[48],
                         uint8_t out_coeffs[48],
                         uint16_t out_wm16[4]) noexcept;

inline void r4_row_moments(const V3CrtTier& ct,
                           const uint8_t code_seed[32],
                           uint64_t session_epoch,
                           uint64_t repair_ord,
                           uint16_t out_slots[48],
                           uint8_t out_coeffs[48],
                           uint16_t out_wm16[4]) noexcept {
    v3_make_emit_coeffs(ct, code_seed, session_epoch, repair_ord, out_slots, out_coeffs, out_wm16);
}

[[nodiscard]] uint16_t v3_make_emit_and_1coeff(const V3CrtTier& ct,
                                               const uint8_t code_seed[32],
                                               uint64_t session_epoch,
                                               uint64_t repair_ord,
                                               uint64_t target_seq,
                                               const serval::Gf16LogExpTables& tbl,
                                               uint16_t out_slots[48],
                                               uint8_t out_coeffs[48],
                                               uint16_t out_wm16[4]) noexcept;

void v3_make_row_coeffs(const V3CrtTier& ct,
                        const uint8_t code_seed[32],
                        uint64_t session_epoch,
                        uint64_t repair_ord,
                        const serval::Gf16LogExpTables& tbl,
                        V3RowPlan& plan) noexcept;

[[nodiscard]] SERVAL_FORCE_INLINE uint16_t v3_eval_moments_gf8_y(
    const V3RowPlan& plan,
    uint32_t y8) noexcept {
    const uint32_t pk = kV3Gf8OddPows.p[y8];
    const auto& mul = serval::detail::kSharedGf8Mul.row;
    if (SERVAL_LIKELY(((plan.wm16[0] | plan.wm16[1] | plan.wm16[2] | plan.wm16[3]) >> 8u) == 0u)) {
        return static_cast<uint16_t>(
            mul[plan.wm16[0]][pk & 0xFFu] ^
            mul[plan.wm16[1]][(pk >> 8u) & 0xFFu] ^
            mul[plan.wm16[2]][(pk >> 16u) & 0xFFu] ^
            mul[plan.wm16[3]][pk >> 24u]);
    }
    return static_cast<uint16_t>(
        v3_gf16_mul_gf8_fast(plan.wm16[0], static_cast<uint8_t>(pk & 0xFFu)) ^
        v3_gf16_mul_gf8_fast(plan.wm16[1], static_cast<uint8_t>((pk >> 8u) & 0xFFu)) ^
        v3_gf16_mul_gf8_fast(plan.wm16[2], static_cast<uint8_t>((pk >> 16u) & 0xFFu)) ^
        v3_gf16_mul_gf8_fast(plan.wm16[3], static_cast<uint8_t>(pk >> 24u)));
}

[[nodiscard]] SERVAL_FORCE_INLINE uint16_t v3_eval_moments_from_y(
    const V3RowPlan& plan,
    const serval::Gf16LogExpTables& tbl,
    uint32_t y) noexcept {
    const uint32_t ly = tbl.log_table[y];
    uint32_t l2 = ly + ly;
    l2 -= (l2 >= 65535u) ? 65535u : 0u;
    uint32_t l3 = l2 + ly;
    l3 -= (l3 >= 65535u) ? 65535u : 0u;
    uint32_t l5 = l3 + l2;
    l5 -= (l5 >= 65535u) ? 65535u : 0u;
    uint32_t l7 = l5 + l2;
    l7 -= (l7 >= 65535u) ? 65535u : 0u;
    return static_cast<uint16_t>(
        tbl.exp_table[static_cast<uint32_t>(plan.log_wm16[0]) + ly] ^
        tbl.exp_table[static_cast<uint32_t>(plan.log_wm16[1]) + l3] ^
        tbl.exp_table[static_cast<uint32_t>(plan.log_wm16[2]) + l5] ^
        tbl.exp_table[static_cast<uint32_t>(plan.log_wm16[3]) + l7]);
}

[[nodiscard]] inline uint16_t v3_eval_coeff16(const V3CrtTier& ct,
                                              const V3RowPlan& plan,
                                              const serval::Gf16LogExpTables& tbl,
                                              uint64_t s) noexcept {
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
    v3_crt_residues(ct, s, r0, r1, r2);
    const uint16_t c_crt = static_cast<uint16_t>(
        plan.slot_w0[r0] ^ plan.slot_w1[r1] ^ plan.slot_w2[r2]);
    const uint32_t m16 = mod65535_u64(s);
    if (ct.tier == 0u) {
        return static_cast<uint16_t>(c_crt ^ v3_eval_moments_gf8_y(plan, mod255_from_m16(m16) + 1u));
    }
    return static_cast<uint16_t>(c_crt ^ v3_eval_moments_from_y(plan, tbl, m16 + 1u));
}

struct V3WindowCoeffCursor {
    const V3RowPlan* plan = nullptr;
    const serval::Gf16LogExpTables* tbl = nullptr;
    const uint8_t* rl0 = nullptr;
    const uint8_t* rl1 = nullptr;
    const uint8_t* rl2 = nullptr;
    const uint8_t* rl3 = nullptr;
    const uint8_t* rh0 = nullptr;
    const uint8_t* rh1 = nullptr;
    const uint8_t* rh2 = nullptr;
    const uint8_t* rh3 = nullptr;
    uint32_t r0_base = 0u;
    uint32_t r1_base = 0u;
    uint32_t r2_base = 0u;
    uint32_t y_base = 1u;
    uint32_t m1_mask = 15u;
    uint8_t  tier = 0u;
    uint8_t  is_789 = 0u;

    inline void init(const V3CrtTier& ct,
                     const V3RowPlan& p,
                     const serval::Gf16LogExpTables& t,
                     uint64_t win_start) noexcept {
        plan = &p;
        tbl = &t;
        v3_crt_residues(ct, win_start, r0_base, r1_base, r2_base);
        const uint32_t m16 = mod65535_u64(win_start);
        y_base = (ct.tier == 0u) ? (mod255_from_m16(m16) + 1u) : (m16 + 1u);
        m1_mask = static_cast<uint32_t>(ct.m1) - 1u;
        tier = ct.tier;
        is_789 = (ct.m0 == 7u) ? 1u : 0u;
        if (ct.tier == 0u) {
            const auto& mul = serval::detail::kSharedGf8Mul.row;
            rl0 = mul[p.wm16[0] & 0xFFu]; rh0 = mul[p.wm16[0] >> 8u];
            rl1 = mul[p.wm16[1] & 0xFFu]; rh1 = mul[p.wm16[1] >> 8u];
            rl2 = mul[p.wm16[2] & 0xFFu]; rh2 = mul[p.wm16[2] >> 8u];
            rl3 = mul[p.wm16[3] & 0xFFu]; rh3 = mul[p.wm16[3] >> 8u];
        }
    }

    [[nodiscard]] SERVAL_FORCE_INLINE uint16_t eval_offset(uint32_t off) const noexcept {
        const uint32_t r1 = (r1_base + off) & m1_mask;
        if (tier == 0u) {
            const uint32_t r0 = is_789 ? v3_barrett_mod7(r0_base + off) : v3_barrett_mod15(r0_base + off);
            const uint32_t r2 = is_789 ? v3_barrett_mod9(r2_base + off) : v3_barrett_mod17(r2_base + off);
            uint32_t y8 = y_base + off;
            if (y8 > 255u) { y8 -= 255u; if (SERVAL_UNLIKELY(y8 > 255u)) y8 -= 255u; }
            const uint32_t pk = kV3Gf8OddPows.p[y8];
            const uint8_t p0 = static_cast<uint8_t>(pk & 0xFFu);
            const uint8_t p1 = static_cast<uint8_t>((pk >> 8u) & 0xFFu);
            const uint8_t p2 = static_cast<uint8_t>((pk >> 16u) & 0xFFu);
            const uint8_t p3 = static_cast<uint8_t>(pk >> 24u);
            const uint32_t lo = static_cast<uint32_t>(
                plan->slot_w0[r0] ^ plan->slot_w1[r1] ^ plan->slot_w2[r2] ^
                rl0[p0] ^ rl1[p1] ^ rl2[p2] ^ rl3[p3]);
            const uint32_t hi = static_cast<uint32_t>(
                rh0[p0] ^ rh1[p1] ^ rh2[p2] ^ rh3[p3]);
            return static_cast<uint16_t>(lo | (hi << 8u));
        }
        uint32_t r0, r2;
        if (tier == 1u) {
            r0 = v3_barrett_mod63(r0_base + off);
            r2 = v3_barrett_mod65(r2_base + off);
        } else {
            r0 = v3_barrett_mod127(r0_base + off);
            r2 = v3_barrett_mod129(r2_base + off);
        }
        uint32_t y = y_base + off;
        y -= (y > 65535u) ? 65535u : 0u;
        const uint16_t c_crt = static_cast<uint16_t>(
            plan->slot_w0[r0] ^ plan->slot_w1[r1] ^ plan->slot_w2[r2]);
        return static_cast<uint16_t>(c_crt ^ v3_eval_moments_from_y(*plan, *tbl, y));
    }
};

struct R4ProfileParams {
    uint32_t w = 0u;
    uint32_t L = 0u;
    uint32_t A = 0u;
    uint32_t d = 0u;
    uint32_t B_period = 0u;
    uint32_t base_scale = 0u;
    uint32_t scan_steps = 0u;
    uint16_t omega = 0u;
    uint8_t  rho = 0u;
};

[[nodiscard]] bool r4_get_profile_params(uint32_t w, R4ProfileParams& out) noexcept;
[[nodiscard]] uint32_t r4_bank_base_freq(const R4ProfileParams& p, uint64_t q_bank) noexcept;
[[nodiscard]] uint32_t r4_freq(const R4ProfileParams& p, uint64_t repair_ord) noexcept;


[[nodiscard]] uint32_t r4_coeff(uint32_t m_mom,
                                const R4ProfileParams& p,
                                const uint8_t code_seed[32],
                                uint64_t session_epoch,
                                uint64_t repair_ord,
                                uint64_t source_seq) noexcept;

// ============================================================================
// 5. Planar SIMD-Dispatched Packet Arithmetic
//    Slot layout for coded_bytes = 4 * plane_bytes (exact for S = 1408, S = 64):
//      [p0 (P), p2 (P), p1 (P), p3 (P)]
//    so GF(2^8) = 1 call(4P), GF(2^16) = 1 call(2P), GF(2^32) = 1 call(P).
// ============================================================================

[[nodiscard]] serval_status_t resolve_v2_kernels(uint32_t isa,
                                                 const serval::KernelTable*& out_kt) noexcept;

SERVAL_NOINLINE void packet_xor(const serval::KernelTable& kt,
                                uint8_t* dst,
                                const uint8_t* src,
                                size_t coded_bytes) noexcept;

// ============================================================================
// 6. Internal Stream Options Validation
// ============================================================================

[[nodiscard]] inline constexpr uint32_t effective_uep_law(uint32_t coding_law) noexcept {
    return (coding_law == SERVAL_V2_LAW_DEFAULT)
               ? static_cast<uint32_t>(SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY)
               : coding_law;
}

[[nodiscard]] serval_status_t validate_stream_options(const InternalStreamOptions* opts,
                                                      uint32_t expected_role = SERVAL_V2_ROLE_UNSPECIFIED) noexcept;

}  // namespace serval::v2
