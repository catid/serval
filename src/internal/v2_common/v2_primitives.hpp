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
//   - Unified 160-byte serval_v2_options_t validation & defaults

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/tower.hpp"
#include "internal/cheetah_compiler.hpp"
#include "internal/kernels/kernels.hpp"
#include "serval/serval_c.h"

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

// ============================================================================
// 2. Non-AES Cryptographic PRFs: SipHash-2-4, SHAKE128, SHA-256 & HKDF-SHA256
// ============================================================================

[[nodiscard]] uint64_t siphash24(uint64_t k0, uint64_t k1, const uint8_t* msg, size_t len) noexcept;
[[nodiscard]] uint64_t siphash24_key16(const uint8_t key[16], const uint8_t* msg, size_t len) noexcept;

void shake128(const uint8_t* in, size_t in_len, uint8_t* out, size_t out_len) noexcept;
void sha256(const uint8_t* in, size_t in_len, uint8_t out[32]) noexcept;
void hkdf_sha256(const uint8_t* salt,
                 size_t salt_len,
                 const uint8_t* ikm,
                 size_t ikm_len,
                 const uint8_t* info,
                 size_t info_len,
                 uint8_t* okm,
                 size_t okm_len) noexcept;

// ============================================================================
// 3. Artin-Schreier Tower GF(2^8) -> GF(2^16) -> GF(2^32) -> GF(2^64)
//    Base GF(2^8) = 0x11D, GF(2^16) = u^2+u+0x20, GF(2^32) = v^2+v+0x2000,
//    GF(2^64) = w^2 + w + 0x20000000 (gamma = 0x20000000).
// ============================================================================

inline constexpr uint32_t kTower64Gamma = 0x20000000u;
inline constexpr uint32_t kT32ShiftT = 0x80000000u;
inline constexpr uint64_t kT64ShiftT = uint64_t{1u} << 63u;

[[nodiscard]] constexpr uint64_t gf64_mul(uint64_t a, uint64_t b) noexcept {
    const uint32_t a0 = static_cast<uint32_t>(a);
    const uint32_t a1 = static_cast<uint32_t>(a >> 32u);
    const uint32_t b0 = static_cast<uint32_t>(b);
    const uint32_t b1 = static_cast<uint32_t>(b >> 32u);
    const uint32_t p0 = serval::gf32_mul(a0, b0);
    const uint32_t p1 = serval::gf32_mul(kTower64Gamma, serval::gf32_mul(a1, b1));
    const uint32_t p2 = serval::gf32_mul(a0 ^ a1, b0 ^ b1);
    const uint32_t lo = p0 ^ p1;
    const uint32_t hi = p0 ^ p2;
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
}

[[nodiscard]] constexpr uint64_t gf64_inv(uint64_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint32_t a0 = static_cast<uint32_t>(a);
    const uint32_t a1 = static_cast<uint32_t>(a >> 32u);
    // Artin-Schreier norm N(a0 + w*a1) = a0*(a0^a1) ^ gamma * a1^2 in GF(2^32).
    const uint32_t norm = serval::gf32_mul(a0, a0 ^ a1) ^
                          serval::gf32_mul(kTower64Gamma, serval::gf32_square(a1));
    const uint32_t inv_norm = serval::gf32_inv(norm);
    const uint32_t lo = serval::gf32_mul(a0 ^ a1, inv_norm);
    const uint32_t hi = serval::gf32_mul(a1, inv_norm);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
}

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
[[nodiscard]] inline uint32_t gf32_mul_gf16(uint32_t a32, uint16_t b16) noexcept {
    const uint16_t lo = serval::gf16_mul_log(static_cast<uint16_t>(a32), b16);
    const uint16_t hi = serval::gf16_mul_log(static_cast<uint16_t>(a32 >> 16u), b16);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

// Exact constexpr lookup tables for T32, T64, and 1-byte variable-length marker (0 .init_array).
struct TinyTables {
    uint32_t c32[128]{};
    uint64_t c64[128]{};
    uint8_t marker_inv_aes[128]{};
};

constexpr TinyTables make_tiny_tables() noexcept {
    TinyTables t{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        t.c32[z] = serval::gf32_inv(kT32ShiftT ^ z);
        t.c64[z] = gf64_inv(kT64ShiftT ^ static_cast<uint64_t>(z));
        t.marker_inv_aes[z] = serval::gf8_inv(static_cast<uint8_t>(0x80u ^ z));
    }
    return t;
}

inline constexpr TinyTables kTinyTables = make_tiny_tables();
static_assert(serval::gf32_mul(kT32ShiftT ^ 0u, kTinyTables.c32[0]) == 1u);
static_assert(gf64_mul(kT64ShiftT ^ 127u, kTinyTables.c64[127]) == 1u);
static_assert(serval::gf8_mul(0x80u ^ 42u, kTinyTables.marker_inv_aes[42]) == 1u);

// ============================================================================
// 4. R4 / R6 Profile Parameters & Exact Coefficient Evaluators
// ============================================================================

struct R4ProfileParams {
    uint32_t w = 0u;
    uint32_t L = 0u;
    uint32_t A = 0u;
    uint32_t d = 0u;
    uint32_t B_period = 0u;
    uint32_t base_scale = 0u;
    uint32_t scan_steps = 0u;   // n = 76 for W=1024 (last 9 steps fold 2/emit)
    uint16_t omega = 0u;        // g^(65535 / L)
    uint8_t  rho = 0u;          // omega^A in GF(2^8), order d
};

[[nodiscard]] bool r4_get_profile_params(uint32_t w, R4ProfileParams& out) noexcept;
[[nodiscard]] uint32_t r4_bank_base_freq(const R4ProfileParams& p, uint64_t q_bank) noexcept;
[[nodiscard]] uint32_t r4_freq(const R4ProfileParams& p, uint64_t repair_ord) noexcept;

void r4_row_moments(bool ref_shake128,
                    uint32_t m_mom,
                    const uint8_t code_seed[32],
                    uint64_t session_epoch,
                    uint64_t repair_ord,
                    uint32_t out_a[6]) noexcept;

[[nodiscard]] uint32_t r4_coeff(bool ref_shake128,
                                uint32_t m_mom,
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

SERVAL_NOINLINE void packet_scale_gf8(const serval::KernelTable& kt,
                                      uint8_t* dst,
                                      const uint8_t* src,
                                      uint8_t c,
                                      size_t coded_bytes) noexcept;

SERVAL_NOINLINE void packet_mul_add_gf8(const serval::KernelTable& kt,
                                        uint8_t* dst,
                                        const uint8_t* src,
                                        uint8_t c,
                                        size_t coded_bytes) noexcept;

SERVAL_NOINLINE void packet_scale_gf16(const serval::KernelTable& kt,
                                       uint8_t* dst,
                                       const uint8_t* src,
                                       uint16_t c,
                                       size_t coded_bytes) noexcept;

SERVAL_NOINLINE void packet_mul_add_gf16(const serval::KernelTable& kt,
                                         uint8_t* dst,
                                         const uint8_t* src,
                                         uint16_t c,
                                         size_t coded_bytes) noexcept;

SERVAL_NOINLINE void packet_scale_gf32(const serval::KernelTable& kt,
                                       uint8_t* dst,
                                       const uint8_t* src,
                                       uint32_t c,
                                       size_t coded_bytes) noexcept;

SERVAL_NOINLINE void packet_mul_add_gf32(const serval::KernelTable& kt,
                                         uint8_t* dst,
                                         const uint8_t* src,
                                         uint32_t c,
                                         size_t coded_bytes) noexcept;

// ============================================================================
// 6. Unified Options Defaults & Stream Validation
// ============================================================================

inline constexpr serval_wire_profile_t kWireV2StreamUep = SERVAL_WIRE_V2_STREAM_UEP;
static_assert(kWireV2StreamUep == 101u, "UEP profile ID mismatch");

namespace detail {
[[nodiscard]] const char* wire_profile_name_impl(serval_wire_profile_t profile) noexcept;
}  // namespace detail
[[nodiscard]] inline constexpr uint32_t effective_uep_law(uint32_t coding_law) noexcept {
    return (coding_law == SERVAL_V2_LAW_DEFAULT)
               ? static_cast<uint32_t>(SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY)
               : coding_law;
}

[[nodiscard]] serval_status_t stream_config_default(serval_v2_options_t* out_opts,
                                                    serval_wire_profile_t profile,
                                                    bool experimental_enabled) noexcept;
[[nodiscard]] serval_status_t validate_stream_options(const serval_v2_options_t* opts,
                                                      uint32_t expected_role,
                                                      bool experimental_enabled) noexcept;

}  // namespace serval::v2
