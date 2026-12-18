// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Serval v2 Variable-Length & Causal Multi-Tier UEP Streaming Profile
// (SERVAL_WIRE_V2_STREAM_UEP = 101u, default-ON first-class profile).
// Strictly baseline-ISA pure, zero hot-path heap allocations, < 2 KiB stack frames.
//
// Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule
// (`SERVAL_V2_LAW_UEP_GF8_SR_COHORT`):
// Correspondence with Jeff Reid <jeffareid@jeffareid.net>

#include "internal/v2_stream/uep_stream.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

#include "internal/kernels/kernels.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"
#include "serval/tower.hpp"

namespace serval::v2::stream {


namespace {

template <typename T>
[[nodiscard]] inline T* start_trivial_array(uint8_t* ptr, size_t count) noexcept {
    static_assert(std::is_trivial_v<T>);
    if (count == 0u) return nullptr;
    return ::new (static_cast<void*>(ptr)) T[count];
}

// Header mode nibbles:
//   hi-nibble = field/law family (`0xA0`=GF32, `0xB0`=GF8 NormCauchy, `0xC0`=GF16, `0xD0`=GF8 SR)
//   lo-nibble:
//     bits 1..0 = canonical active-support descriptor (`0`=All, `1`=Mask64, `2`=Runs4, `3`=AnchorMask48)
//     bit  2    = `kUepHdrExplicitHOnly` (`0x04`: CRC-16-authenticated explicit all-H support under PREFIX_TIER)
//     bit  3    = `kUepHdrFallbackNonH`  (`0x08`: CRC-16-authenticated non-H / fallback support under PREFIX_TIER)
inline constexpr uint8_t kUepFamilyGf32 = 0xA0u;
inline constexpr uint8_t kUepFamilyGf8Cauchy = 0xB0u;
inline constexpr uint8_t kUepFamilyGf16 = 0xC0u;
inline constexpr uint8_t kUepFamilyGf8Sr = 0xD0u;

inline constexpr uint8_t kUepSubAll = 0x00u;
inline constexpr uint8_t kUepSubMask64 = 0x01u;
inline constexpr uint8_t kUepSubRuns4 = 0x02u;
inline constexpr uint8_t kUepSubAnchor48 = 0x03u;
inline constexpr uint8_t kUepHdrExplicitHOnly = 0x04u;
inline constexpr uint8_t kUepHdrFallbackNonH = 0x08u;

inline constexpr uint32_t kMaxVWords = 8u;  // v_max <= 512

enum class UepFieldKind : uint8_t {
    Gf32 = 0u,
    Gf16 = 1u,
    Gf8Cauchy = 2u,
    Gf8Sr = 3u,
};

[[nodiscard]] inline UepFieldKind law_to_field_kind(uint32_t coding_law) noexcept {
    if (coding_law == SERVAL_V2_LAW_UEP_GF16_CAUCHY) return UepFieldKind::Gf16;
    if (coding_law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) return UepFieldKind::Gf8Cauchy;
    if (coding_law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT) return UepFieldKind::Gf8Sr;
    return UepFieldKind::Gf32;
}

[[nodiscard]] inline uint8_t field_kind_to_family(UepFieldKind fk) noexcept {
    switch (fk) {
        case UepFieldKind::Gf16: return kUepFamilyGf16;
        case UepFieldKind::Gf8Cauchy: return kUepFamilyGf8Cauchy;
        case UepFieldKind::Gf8Sr: return kUepFamilyGf8Sr;
        default: return kUepFamilyGf32;
    }
}

[[nodiscard]] inline size_t field_kind_unit_bytes(UepFieldKind fk) noexcept {
    if (fk == UepFieldKind::Gf32) return 4u;
    if (fk == UepFieldKind::Gf16) return 2u;
    return 1u;
}

[[nodiscard]] inline uint32_t round_up_pow2_u32(uint32_t v) noexcept {
    uint32_t p = 16u;
    while (p < v) p <<= 1u;
    return p;
}

[[nodiscard]] inline uint16_t load_le16_u(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline void store_le16_u(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

[[nodiscard]] inline uint64_t load_le64_u(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8u * i);
    }
    return v;
}

[[nodiscard]] inline bool is_all_zero_bytes(const uint8_t* p, size_t n) noexcept {
    size_t i = 0u;
    uint64_t acc64 = 0u;
    for (; i + 8u <= n; i += 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p + i, 8u);
        acc64 |= w;
    }
    uint8_t acc8 = 0u;
    for (; i < n; ++i) acc8 |= p[i];
    return (acc64 == 0u) && (acc8 == 0u);
}

inline void bit_set(uint64_t* mask, uint32_t idx) noexcept {
    mask[idx >> 6u] |= (uint64_t{1u} << (idx & 63u));
}

inline void bit_clear(uint64_t* mask, uint32_t idx) noexcept {
    mask[idx >> 6u] &= ~(uint64_t{1u} << (idx & 63u));
}

// ============================================================================
// 1. Compile-Time GF(2^8) (0x11D) Tables for M1 NormCauchy & Jeff Reid SR-RS
// ============================================================================

[[nodiscard]] constexpr uint8_t gf8_mul_const(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((b & 1u) != 0u) p ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Du;
        b >>= 1u;
    }
    return p;
}


struct Gf8InvTable {
    std::array<uint8_t, 256> inv{};
    std::array<uint8_t, 512> exp{};
    std::array<uint8_t, 256> log{};
};

[[nodiscard]] constexpr Gf8InvTable make_gf8_inv_table() noexcept {
    Gf8InvTable t{};
    uint32_t x = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp[i] = static_cast<uint8_t>(x);
        t.exp[i + 255u] = static_cast<uint8_t>(x);
        t.log[x] = static_cast<uint8_t>(i);
        x <<= 1u;
        if ((x & 0x100u) != 0u) x ^= 0x11Du;
    }
    t.inv[0] = 0u;
    for (uint32_t a = 1u; a < 256u; ++a) {
        t.inv[a] = t.exp[255u - t.log[a]];
    }
    return t;
}

alignas(64) inline constexpr Gf8InvTable kGf8Inv = make_gf8_inv_table();

[[nodiscard]] constexpr uint8_t gf8_mul_fast_const(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kGf8Inv.exp[static_cast<uint32_t>(kGf8Inv.log[a]) + static_cast<uint32_t>(kGf8Inv.log[b])];
}

// M1 Normalized Cauchy 4x24 canonical 96-byte .rodata block (Row 0 = all-1s XOR!)
// and full 15x240 table over GF(2^8) (0x11D): C_{i,j} = (0xF0 ^ j) / ((0xF0 + i) ^ j).
struct NormCauchy24x4Table {
    std::array<std::array<uint8_t, 24>, 4> c{};
};

[[nodiscard]] constexpr NormCauchy24x4Table make_norm_cauchy_24x4() noexcept {
    NormCauchy24x4Table t{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint8_t xi = static_cast<uint8_t>(240u + i);
        for (uint32_t j = 0u; j < 24u; ++j) {
            const uint8_t yj = static_cast<uint8_t>(j);
            t.c[i][j] = (i == 0u) ? 1u : gf8_mul_fast_const(static_cast<uint8_t>(240u ^ yj),
                                                            kGf8Inv.inv[static_cast<uint8_t>(xi ^ yj)]);
        }
    }
    return t;
}

struct NormCauchy15x240Table {
    std::array<std::array<uint8_t, 240>, 15> c{};
};

[[nodiscard]] constexpr NormCauchy15x240Table make_norm_cauchy_15x240() noexcept {
    NormCauchy15x240Table t{};
    for (uint32_t i = 0u; i < 15u; ++i) {
        const uint8_t xi = static_cast<uint8_t>(240u + i);
        for (uint32_t j = 0u; j < 240u; ++j) {
            const uint8_t yj = static_cast<uint8_t>(j);
            t.c[i][j] = (i == 0u) ? 1u : gf8_mul_fast_const(static_cast<uint8_t>(240u ^ yj),
                                                            kGf8Inv.inv[static_cast<uint8_t>(xi ^ yj)]);
        }
    }
    return t;
}

alignas(64) inline constexpr NormCauchy24x4Table kNormCauchy24x4 = make_norm_cauchy_24x4();
alignas(64) inline constexpr NormCauchy15x240Table kNormCauchy15x240 = make_norm_cauchy_15x240();

// Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
// Correspondence with Jeff Reid <jeffareid@jeffareid.net>
//   r = 4: g_4(x) = x^4 + 0x38*x^3 + 0xCF*x^2 + 0x38*x + 1 (roots alpha^{126..129})
//   r = 6: g_6(x) = x^6 + 0x25*x^5 + 0x6C*x^4 + 0x8E*x^3 + 0x6C*x^2 + 0x25*x + 1 (roots alpha^{125..130})
struct SrRemainderTables {
    std::array<std::array<uint8_t, 240>, 4> g4{};
    std::array<std::array<uint8_t, 240>, 6> g6{};
};

[[nodiscard]] constexpr SrRemainderTables make_sr_remainder_tables() noexcept {
    SrRemainderTables t{};
    uint8_t rem4[4] = {1u, 0x38u, 0xCFu, 0x38u};
    for (uint32_t d = 0u; d < 240u; ++d) {
        for (uint32_t j = 0u; j < 4u; ++j) t.g4[j][d] = rem4[j];
        const uint8_t f = rem4[3];
        const uint8_t a = gf8_mul_const(f, 0x38u);
        const uint8_t b = gf8_mul_const(f, 0xCFu);
        rem4[3] = static_cast<uint8_t>(rem4[2] ^ a);
        rem4[2] = static_cast<uint8_t>(rem4[1] ^ b);
        rem4[1] = static_cast<uint8_t>(rem4[0] ^ a);
        rem4[0] = f;
    }
    uint8_t rem6[6] = {1u, 0x25u, 0x6Cu, 0x8Eu, 0x6Cu, 0x25u};
    for (uint32_t d = 0u; d < 240u; ++d) {
        for (uint32_t j = 0u; j < 6u; ++j) t.g6[j][d] = rem6[j];
        const uint8_t f = rem6[5];
        const uint8_t a = gf8_mul_const(f, 0x25u);
        const uint8_t b = gf8_mul_const(f, 0x6Cu);
        const uint8_t c = gf8_mul_const(f, 0x8Eu);
        rem6[5] = static_cast<uint8_t>(rem6[4] ^ a);
        rem6[4] = static_cast<uint8_t>(rem6[3] ^ b);
        rem6[3] = static_cast<uint8_t>(rem6[2] ^ c);
        rem6[2] = static_cast<uint8_t>(rem6[1] ^ b);
        rem6[1] = static_cast<uint8_t>(rem6[0] ^ a);
        rem6[0] = f;
    }
    return t;
}

alignas(64) inline constexpr SrRemainderTables kSrRem = make_sr_remainder_tables();

// ============================================================================
// 2. CRC-16/CCITT & Bijective + Dyadic-Paired Coordinate Maps (P0-1, B7, S8)
// ============================================================================

[[nodiscard]] uint16_t uep_crc16_step(uint16_t crc, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0u; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1u);
        }
    }
    return crc;
}

[[nodiscard]] uint16_t compute_uep_hdr_crc16(const uint8_t hdr14[14],
                                             uint32_t coding_law,
                                             uint64_t session_epoch,
                                             uint64_t repair_ord,
                                             uint64_t newest_seq) noexcept {
    uint16_t crc = uep_crc16_step(0xFFFFu, hdr14, 14u);
    uint8_t aux[28]{};
    store_le32(aux + 0u, coding_law);
    store_le64(aux + 4u, session_epoch);
    store_le64(aux + 12u, repair_ord & 0x7FFFFFFFULL);
    store_le64(aux + 20u, newest_seq);
    return uep_crc16_step(crc, aux, sizeof(aux));
}

[[nodiscard]] inline bool validate_and_split_repair_ord(uint64_t repair_ord,
                                                        uint32_t& out_ord31,
                                                        uint32_t& out_directive,
                                                        uint8_t& out_custom_span,
                                                        uint16_t& out_qwire_cap) noexcept {
    // Bit 31 (counter overflow >= 2^31) and bits 59..63 MUST be 0 (also rejects UINT64_MAX!).
    if ((repair_ord & 0xF800000080000000ULL) != 0ULL) {
        return false;
    }
    const uint32_t dir = static_cast<uint32_t>((repair_ord >> 56u) & 0x7u);
    if (dir <= 4u && (repair_ord & 0x00FFFFFF00000000ULL) != 0ULL) {
        return false;
    }
    out_ord31 = static_cast<uint32_t>(repair_ord & 0x7FFFFFFFu);
    out_directive = dir;
    out_custom_span = (dir >= 5u) ? static_cast<uint8_t>((repair_ord >> 48u) & 0xFFu) : 0u;
    out_qwire_cap = (dir >= 5u) ? static_cast<uint16_t>((repair_ord >> 32u) & 0xFFFFu) : 0u;
    return true;
}

// True bijection on [0 .. 2^31 - 1] with bit 31 == 1 AND dyadic pairing x(2k ^ 1) == x(2k) ^ 1:
//   ord30 = (ord31 >> 1) in [0 .. 2^30 - 1]
//   perm30 = (0x2C957F2Du * ord30 + b30) mod 2^30  (odd multiplier -> exact bijection!)
//   x_r = 0x80000000u | (perm30 << 1) | (ord31 & 1)
[[nodiscard]] inline uint32_t uep_cauchy_x_r_impl(uint64_t session_epoch, uint32_t ord31) noexcept {
    const uint64_t emix = (session_epoch * 0x9E3779B97F4A7C15ULL) ^ 0x14057B7EF767814FULL;
    const uint32_t b30 = static_cast<uint32_t>((emix ^ (emix >> 32u)) & 0x3FFFFFFFu);
    const uint32_t ord30 = (ord31 & 0x7FFFFFFFu) >> 1u;
    const uint32_t perm30 = (0x2C957F2Du * ord30 + b30) & 0x3FFFFFFFu;
    return 0x80000000u | (perm30 << 1u) | (ord31 & 1u);
}

[[nodiscard]] inline uint32_t uep_cauchy_coeff_gf32(uint64_t session_epoch,
                                                    uint32_t ord31,
                                                    uint64_t source_seq) noexcept {
    const uint32_t x_r = uep_cauchy_x_r_impl(session_epoch, ord31);
    const uint32_t y_s = static_cast<uint32_t>(source_seq & 0x7FFFFFFFu);
    return serval::gf32_inv_log(x_r ^ y_s);
}

[[nodiscard]] inline uint16_t uep_cauchy_coeff_gf16(uint64_t session_epoch,
                                                    uint32_t ord31,
                                                    uint64_t source_seq) noexcept {
    const uint64_t emix = (session_epoch * 0x9E3779B97F4A7C15ULL) ^ 0x2545F4914F6CDD1DULL;
    const uint16_t b14 = static_cast<uint16_t>((emix ^ (emix >> 16u)) & 0x3FFFu);
    const uint16_t ord14 = static_cast<uint16_t>((ord31 & 0x7FFFu) >> 1u);
    const uint16_t perm14 = static_cast<uint16_t>((0x2F2Du * ord14 + b14) & 0x3FFFu);
    const uint16_t x_r = static_cast<uint16_t>(0x8000u | (perm14 << 1u) | (ord31 & 1u));
    const uint16_t y_s = static_cast<uint16_t>(source_seq & 0x7FFFu);
    return serval::gf16_inv_log(static_cast<uint16_t>(x_r ^ y_s));
}

[[nodiscard]] inline uint8_t uep_norm_cauchy_coeff_gf8(uint32_t row_label, uint64_t source_seq) noexcept {
    const uint32_t col = static_cast<uint32_t>(source_seq % 240ULL);
    if (row_label < 4u && col < 24u) {
        return kNormCauchy24x4.c[row_label][col];
    }
    return kNormCauchy15x240.c[row_label % 15u][col];
}

// ============================================================================
// 3. Multi-Field Logical <-> Slot Packing, Validation & SIMD Primitives
// ============================================================================

[[nodiscard]] inline constexpr bool uep_has_tier_byte(const serval_v2_options_t& opts) noexcept {
    return (opts.flags & (SERVAL_V2_FLAG_UEP_PREFIX_TIER | SERVAL_V2_FLAG_UEP_SEPARATE_TIER)) != 0u;
}

[[nodiscard]] inline constexpr bool uep_is_separate_tier(const serval_v2_options_t& opts) noexcept {
    return (opts.flags & SERVAL_V2_FLAG_UEP_SEPARATE_TIER) != 0u;
}

[[nodiscard]] inline constexpr uint32_t uep_max_slot_bytes(const serval_v2_options_t& opts) noexcept {
    return uep_is_separate_tier(opts) ? (opts.packet_bytes + 1u) : opts.packet_bytes;
}

[[nodiscard]] inline uint16_t max_legal_qwire(UepFieldKind fk, uint32_t max_packet_bytes) noexcept {
    const size_t tot = 2u + static_cast<size_t>(max_packet_bytes);
    const size_t ub = field_kind_unit_bytes(fk);
    return static_cast<uint16_t>((tot + ub - 1u) / ub);
}

[[nodiscard]] inline uint16_t min_legal_qwire(UepFieldKind fk) noexcept {
    if (fk == UepFieldKind::Gf32) return 1u;
    if (fk == UepFieldKind::Gf16) return 2u;
    return 3u;
}

[[nodiscard]] inline size_t round_qwire_to_qsimd(uint16_t q_wire, size_t plane_stride) noexcept {
    const size_t q = ((static_cast<size_t>(q_wire) + 63u) / 64u) * 64u;
    return (q == 0u) ? 64u : std::min(q, plane_stride);
}

void pack_logical_to_slot(UepFieldKind fk,
                          uint8_t* slot_base,
                          size_t plane_stride,
                          uint16_t& prev_qsimd,
                          const uint8_t* data,
                          uint16_t actual_len,
                          uint16_t& out_qwire) noexcept {
    const size_t total_logical = 2u + static_cast<size_t>(actual_len);
    if (fk == UepFieldKind::Gf32) {
        const uint16_t qw = static_cast<uint16_t>((total_logical + 3u) >> 2u);
        const uint16_t qs = static_cast<uint16_t>(round_qwire_to_qsimd(qw, plane_stride));
        const uint16_t clr_q = std::max(qs, prev_qsimd);
        uint8_t* p0 = slot_base;
        uint8_t* p2 = slot_base + plane_stride;
        uint8_t* p1 = slot_base + 2u * plane_stride;
        uint8_t* p3 = slot_base + 3u * plane_stride;
        prev_qsimd = qs;
        out_qwire = qw;

        p0[0] = static_cast<uint8_t>(actual_len & 0xFFu);
        p2[0] = static_cast<uint8_t>((actual_len >> 8u) & 0xFFu);
        p1[0] = (actual_len >= 1u) ? data[0] : 0u;
        p3[0] = (actual_len >= 2u) ? data[1] : 0u;
        if (qw > 1u) {
            const size_t last_k = static_cast<size_t>(qw - 1u);
            p0[last_k] = 0u;
            p2[last_k] = 0u;
            p1[last_k] = 0u;
            p3[last_k] = 0u;
        }
        size_t i = 2u;
        size_t k = 1u;
        for (; i + 4u <= actual_len; i += 4u, ++k) {
            p0[k] = data[i + 0u];
            p2[k] = data[i + 1u];
            p1[k] = data[i + 2u];
            p3[k] = data[i + 3u];
        }
        if (i < actual_len) {
            p0[k] = data[i];
            if (i + 1u < actual_len) p2[k] = data[i + 1u];
            if (i + 2u < actual_len) p1[k] = data[i + 2u];
        }
        if (clr_q > qw) {
            const size_t tail_z = static_cast<size_t>(clr_q - qw);
            std::memset(p0 + qw, 0, tail_z);
            std::memset(p2 + qw, 0, tail_z);
            std::memset(p1 + qw, 0, tail_z);
            std::memset(p3 + qw, 0, tail_z);
        }
    } else if (fk == UepFieldKind::Gf16) {
        const uint16_t qw = static_cast<uint16_t>((total_logical + 1u) >> 1u);
        const uint16_t qs = static_cast<uint16_t>(round_qwire_to_qsimd(qw, plane_stride));
        const uint16_t clr_q = std::max(qs, prev_qsimd);
        uint8_t* p0 = slot_base;
        uint8_t* p1 = slot_base + plane_stride;
        prev_qsimd = qs;
        out_qwire = qw;

        p0[0] = static_cast<uint8_t>(actual_len & 0xFFu);
        p1[0] = static_cast<uint8_t>((actual_len >> 8u) & 0xFFu);
        if (qw > 1u) {
            p1[qw - 1u] = 0u;
        }
        size_t i = 0u;
        size_t k = 1u;
        for (; i + 2u <= actual_len; i += 2u, ++k) {
            p0[k] = data[i];
            p1[k] = data[i + 1u];
        }
        if (i < actual_len) {
            p0[k] = data[i];
        }
        if (clr_q > qw) {
            const size_t tail_z = static_cast<size_t>(clr_q - qw);
            std::memset(p0 + qw, 0, tail_z);
            std::memset(p1 + qw, 0, tail_z);
        }
    } else {
        const uint16_t qw = static_cast<uint16_t>(total_logical);
        const uint16_t qs = static_cast<uint16_t>(round_qwire_to_qsimd(qw, plane_stride));
        const uint16_t clr_q = std::max(qs, prev_qsimd);
        store_le16_u(slot_base, actual_len);
        std::memcpy(slot_base + 2u, data, actual_len);
        if (clr_q > qw) {
            std::memset(slot_base + qw, 0, static_cast<size_t>(clr_q) - qw);
        }
        prev_qsimd = qs;
        out_qwire = qw;
    }
}

[[nodiscard]] bool validate_and_unpack_slot(UepFieldKind fk,
                                            const uint8_t* slot_base,
                                            size_t plane_stride,
                                            uint16_t active_qsimd,
                                            uint32_t max_packet_bytes,
                                            bool check_prefix_tier,
                                            uint8_t* out_data,
                                            size_t out_cap,
                                            size_t& out_actual_len) noexcept {
    if (fk == UepFieldKind::Gf32) {
        const uint8_t* p0 = slot_base;
        const uint8_t* p2 = slot_base + plane_stride;
        const uint8_t* p1 = slot_base + 2u * plane_stride;
        const uint8_t* p3 = slot_base + 3u * plane_stride;
        const uint16_t actual_len = static_cast<uint16_t>(p0[0]) | (static_cast<uint16_t>(p2[0]) << 8u);
        if (actual_len == 0u || actual_len > max_packet_bytes) return false;
        const size_t total_logical = 2u + static_cast<size_t>(actual_len);
        if (total_logical > 4u * static_cast<size_t>(active_qsimd)) return false;
        if (check_prefix_tier && p1[0] > 2u) return false;

        for (size_t b = total_logical; (b & 3u) != 0u; ++b) {
            const size_t k = b >> 2u;
            const uint8_t v = ((b & 3u) == 1u) ? p2[k] : (((b & 3u) == 2u) ? p1[k] : p3[k]);
            if (v != 0u) return false;
        }
        const size_t k_full = (total_logical + 3u) >> 2u;
        if (k_full < active_qsimd) {
            const size_t rem = static_cast<size_t>(active_qsimd) - k_full;
            if (!is_all_zero_bytes(p0 + k_full, rem) ||
                !is_all_zero_bytes(p2 + k_full, rem) ||
                !is_all_zero_bytes(p1 + k_full, rem) ||
                !is_all_zero_bytes(p3 + k_full, rem)) {
                return false;
            }
        }
        out_actual_len = actual_len;
        if (out_data == nullptr) return true;
        if (out_cap < actual_len) return false;
        out_data[0] = p1[0];
        if (actual_len >= 2u) out_data[1] = p3[0];
        size_t i = 2u;
        size_t k = 1u;
        for (; i + 4u <= actual_len; i += 4u, ++k) {
            out_data[i + 0u] = p0[k];
            out_data[i + 1u] = p2[k];
            out_data[i + 2u] = p1[k];
            out_data[i + 3u] = p3[k];
        }
        if (i < actual_len) {
            out_data[i] = p0[k];
            if (i + 1u < actual_len) out_data[i + 1u] = p2[k];
            if (i + 2u < actual_len) out_data[i + 2u] = p1[k];
        }
        return true;
    }
    if (fk == UepFieldKind::Gf16) {
        const uint8_t* p0 = slot_base;
        const uint8_t* p1 = slot_base + plane_stride;
        const uint16_t actual_len = static_cast<uint16_t>(p0[0]) | (static_cast<uint16_t>(p1[0]) << 8u);
        if (actual_len == 0u || actual_len > max_packet_bytes) return false;
        const size_t total_logical = 2u + static_cast<size_t>(actual_len);
        if (total_logical > 2u * static_cast<size_t>(active_qsimd)) return false;
        if (check_prefix_tier && p0[1] > 2u) return false;

        if ((total_logical & 1u) != 0u) {
            if (p1[total_logical >> 1u] != 0u) return false;
        }
        const size_t k_full = (total_logical + 1u) >> 1u;
        if (k_full < active_qsimd) {
            const size_t rem = static_cast<size_t>(active_qsimd) - k_full;
            if (!is_all_zero_bytes(p0 + k_full, rem) || !is_all_zero_bytes(p1 + k_full, rem)) {
                return false;
            }
        }
        out_actual_len = actual_len;
        if (out_data == nullptr) return true;
        if (out_cap < actual_len) return false;
        size_t i = 0u;
        size_t k = 1u;
        for (; i + 2u <= actual_len; i += 2u, ++k) {
            out_data[i] = p0[k];
            out_data[i + 1u] = p1[k];
        }
        if (i < actual_len) {
            out_data[i] = p0[k];
        }
        return true;
    }

    const uint16_t actual_len = load_le16_u(slot_base);
    if (actual_len == 0u || actual_len > max_packet_bytes) return false;
    const size_t total_logical = 2u + static_cast<size_t>(actual_len);
    if (total_logical > active_qsimd) return false;
    if (check_prefix_tier && slot_base[2] > 2u) return false;
    if (total_logical < active_qsimd &&
        !is_all_zero_bytes(slot_base + total_logical, static_cast<size_t>(active_qsimd) - total_logical)) {
        return false;
    }
    out_actual_len = actual_len;
    if (out_data == nullptr) return true;
    if (out_cap < actual_len) return false;
    std::memcpy(out_data, slot_base + 2u, actual_len);
    return true;
}

void pack_tiered_logical_to_slot(UepFieldKind fk,
                                 uint8_t* slot_base,
                                 size_t plane_stride,
                                 uint16_t& prev_qsimd,
                                 uint8_t tier,
                                 const uint8_t* payload,
                                 uint16_t payload_len,
                                 uint16_t& out_qwire) noexcept {
    const uint16_t actual_len = static_cast<uint16_t>(1u + payload_len);
    const size_t total_logical = 2u + static_cast<size_t>(actual_len);
    if (fk == UepFieldKind::Gf32) {
        const uint16_t qw = static_cast<uint16_t>((total_logical + 3u) >> 2u);
        const uint16_t qs = static_cast<uint16_t>(round_qwire_to_qsimd(qw, plane_stride));
        const uint16_t clr_q = std::max(qs, prev_qsimd);
        uint8_t* p0 = slot_base;
        uint8_t* p2 = slot_base + plane_stride;
        uint8_t* p1 = slot_base + 2u * plane_stride;
        uint8_t* p3 = slot_base + 3u * plane_stride;
        prev_qsimd = qs;
        out_qwire = qw;

        p0[0] = static_cast<uint8_t>(actual_len & 0xFFu);
        p2[0] = static_cast<uint8_t>((actual_len >> 8u) & 0xFFu);
        p1[0] = tier;
        p3[0] = (payload_len >= 1u) ? payload[0] : 0u;
        if (qw > 1u) {
            const size_t last_k = static_cast<size_t>(qw - 1u);
            p0[last_k] = 0u;
            p2[last_k] = 0u;
            p1[last_k] = 0u;
            p3[last_k] = 0u;
        }
        size_t i = 1u;
        size_t k = 1u;
        for (; i + 4u <= payload_len; i += 4u, ++k) {
            p0[k] = payload[i + 0u];
            p2[k] = payload[i + 1u];
            p1[k] = payload[i + 2u];
            p3[k] = payload[i + 3u];
        }
        if (i < payload_len) {
            p0[k] = payload[i];
            if (i + 1u < payload_len) p2[k] = payload[i + 1u];
            if (i + 2u < payload_len) p1[k] = payload[i + 2u];
        }
        if (clr_q > qw) {
            const size_t tail_z = static_cast<size_t>(clr_q - qw);
            std::memset(p0 + qw, 0, tail_z);
            std::memset(p2 + qw, 0, tail_z);
            std::memset(p1 + qw, 0, tail_z);
            std::memset(p3 + qw, 0, tail_z);
        }
    } else if (fk == UepFieldKind::Gf16) {
        const uint16_t qw = static_cast<uint16_t>((total_logical + 1u) >> 1u);
        const uint16_t qs = static_cast<uint16_t>(round_qwire_to_qsimd(qw, plane_stride));
        const uint16_t clr_q = std::max(qs, prev_qsimd);
        uint8_t* p0 = slot_base;
        uint8_t* p1 = slot_base + plane_stride;
        prev_qsimd = qs;
        out_qwire = qw;

        p0[0] = static_cast<uint8_t>(actual_len & 0xFFu);
        p1[0] = static_cast<uint8_t>((actual_len >> 8u) & 0xFFu);
        if (qw > 1u) {
            p1[qw - 1u] = 0u;
        }
        p0[1] = tier;
        if (payload_len >= 1u) {
            p1[1] = payload[0];
        }
        size_t i = 1u;
        size_t k = 2u;
        for (; i + 2u <= payload_len; i += 2u, ++k) {
            p0[k] = payload[i];
            p1[k] = payload[i + 1u];
        }
        if (i < payload_len) {
            p0[k] = payload[i];
        }
        if (clr_q > qw) {
            const size_t tail_z = static_cast<size_t>(clr_q - qw);
            std::memset(p0 + qw, 0, tail_z);
            std::memset(p1 + qw, 0, tail_z);
        }
    } else {
        const uint16_t qw = static_cast<uint16_t>(total_logical);
        const uint16_t qs = static_cast<uint16_t>(round_qwire_to_qsimd(qw, plane_stride));
        const uint16_t clr_q = std::max(qs, prev_qsimd);
        store_le16_u(slot_base, actual_len);
        slot_base[2] = tier;
        if (payload_len > 0u) {
            std::memcpy(slot_base + 3u, payload, payload_len);
        }
        if (clr_q > qw) {
            std::memset(slot_base + qw, 0, static_cast<size_t>(clr_q) - qw);
        }
        prev_qsimd = qs;
        out_qwire = qw;
    }
}

[[nodiscard]] bool validate_and_unpack_tiered_slot(UepFieldKind fk,
                                                   const uint8_t* slot_base,
                                                   size_t plane_stride,
                                                   uint16_t active_qsimd,
                                                   uint32_t max_slot_bytes,
                                                   uint8_t* out_tier,
                                                   uint8_t* out_payload,
                                                   size_t out_cap,
                                                   bool copy_payload,
                                                   size_t& out_payload_len) noexcept {
    size_t actual_len = 0u;
    if (!validate_and_unpack_slot(fk, slot_base, plane_stride, active_qsimd, max_slot_bytes,
                                  true, nullptr, 0u, actual_len)) {
        return false;
    }
    if (actual_len < 1u) return false;
    const size_t payload_len = actual_len - 1u;
    out_payload_len = payload_len;
    if (!copy_payload) return true;
    if (payload_len > 0u && (out_payload == nullptr || out_cap < payload_len)) return false;

    if (fk == UepFieldKind::Gf32) {
        const uint8_t* p0 = slot_base;
        const uint8_t* p2 = slot_base + plane_stride;
        const uint8_t* p1 = slot_base + 2u * plane_stride;
        const uint8_t* p3 = slot_base + 3u * plane_stride;
        if (out_tier != nullptr) *out_tier = p1[0];
        if (payload_len >= 1u) out_payload[0] = p3[0];
        size_t i = 1u;
        size_t k = 1u;
        for (; i + 4u <= payload_len; i += 4u, ++k) {
            out_payload[i + 0u] = p0[k];
            out_payload[i + 1u] = p2[k];
            out_payload[i + 2u] = p1[k];
            out_payload[i + 3u] = p3[k];
        }
        if (i < payload_len) {
            out_payload[i] = p0[k];
            if (i + 1u < payload_len) out_payload[i + 1u] = p2[k];
            if (i + 2u < payload_len) out_payload[i + 2u] = p1[k];
        }
        return true;
    }
    if (fk == UepFieldKind::Gf16) {
        const uint8_t* p0 = slot_base;
        const uint8_t* p1 = slot_base + plane_stride;
        if (out_tier != nullptr) *out_tier = p0[1];
        if (payload_len >= 1u) out_payload[0] = p1[1];
        size_t i = 1u;
        size_t k = 2u;
        for (; i + 2u <= payload_len; i += 2u, ++k) {
            out_payload[i] = p0[k];
            out_payload[i + 1u] = p1[k];
        }
        if (i < payload_len) {
            out_payload[i] = p0[k];
        }
        return true;
    }
    if (out_tier != nullptr) *out_tier = slot_base[2];
    if (payload_len > 0u) {
        std::memcpy(out_payload, slot_base + 3u, payload_len);
    }
    return true;
}

[[nodiscard]] bool is_slot_all_zero(UepFieldKind fk,
                                    const uint8_t* slot_base,
                                    size_t plane_stride,
                                    uint16_t active_qsimd) noexcept {
    if (fk == UepFieldKind::Gf32) {
        return is_all_zero_bytes(slot_base + 0u * plane_stride, active_qsimd) &&
               is_all_zero_bytes(slot_base + 1u * plane_stride, active_qsimd) &&
               is_all_zero_bytes(slot_base + 2u * plane_stride, active_qsimd) &&
               is_all_zero_bytes(slot_base + 3u * plane_stride, active_qsimd);
    }
    if (fk == UepFieldKind::Gf16) {
        return is_all_zero_bytes(slot_base + 0u * plane_stride, active_qsimd) &&
               is_all_zero_bytes(slot_base + 1u * plane_stride, active_qsimd);
    }
    return is_all_zero_bytes(slot_base, active_qsimd);
}

inline void ensure_slot_watermark(UepFieldKind fk,
                                  uint8_t* dst_base,
                                  size_t plane_stride,
                                  uint16_t& dst_qsimd,
                                  uint16_t need_qsimd) noexcept {
    if (dst_qsimd >= need_qsimd) return;
    const size_t delta = static_cast<size_t>(need_qsimd - dst_qsimd);
    if (fk == UepFieldKind::Gf32) {
        for (uint32_t p = 0u; p < 4u; ++p) {
            std::memset(dst_base + p * plane_stride + dst_qsimd, 0, delta);
        }
    } else if (fk == UepFieldKind::Gf16) {
        std::memset(dst_base + 0u * plane_stride + dst_qsimd, 0, delta);
        std::memset(dst_base + 1u * plane_stride + dst_qsimd, 0, delta);
    } else {
        std::memset(dst_base + dst_qsimd, 0, delta);
    }
    dst_qsimd = need_qsimd;
}

inline void copy_slot_active(UepFieldKind fk,
                             uint8_t* dst_base,
                             const uint8_t* src_base,
                             size_t plane_stride,
                             uint16_t active_qsimd) noexcept {
    if (fk == UepFieldKind::Gf32) {
        for (uint32_t p = 0u; p < 4u; ++p) {
            std::memcpy(dst_base + p * plane_stride, src_base + p * plane_stride, active_qsimd);
        }
    } else if (fk == UepFieldKind::Gf16) {
        std::memcpy(dst_base + 0u * plane_stride, src_base + 0u * plane_stride, active_qsimd);
        std::memcpy(dst_base + 1u * plane_stride, src_base + 1u * plane_stride, active_qsimd);
    } else {
        std::memcpy(dst_base, src_base, active_qsimd);
    }
}

void fused_dot_1dst_gf32(const serval::KernelTable& kt,
                         uint8_t* dst_base,
                         const uint8_t* const* srcs,
                         const uint32_t* coeffs,
                         uint32_t cnt,
                         size_t plane_stride,
                         size_t q_simd,
                         bool accumulate) noexcept {
    if (q_simd == 0u) return;
    dispatch_stream_uep_dot_gf32_1dst(
        kt.isa, dst_base, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}

void fused_dot_1dst_gf16(const serval::KernelTable& kt,
                         uint8_t* dst_base,
                         const uint8_t* const* srcs,
                         const uint16_t* coeffs,
                         uint32_t cnt,
                         size_t plane_stride,
                         size_t q_simd,
                         bool accumulate) noexcept {
    if (q_simd == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst_base, 0, q_simd);
            std::memset(dst_base + plane_stride, 0, q_simd);
        }
        return;
    }
    if (q_simd == plane_stride) {
        dispatch_stream_dot_gf16_1dst(kt.isa, dst_base, srcs, coeffs, cnt, 2u * plane_stride, accumulate);
        return;
    }
    uint8_t* d0 = dst_base;
    uint8_t* d1 = dst_base + plane_stride;
    serval::PlaneRows drows{};
    drows.rows[0] = &d0;
    drows.rows[1] = &d1;
    const uint8_t* s0[16];
    const uint8_t* s1[16];
    for (uint32_t i0 = 0u; i0 < cnt; i0 += 16u) {
        const uint32_t n = (cnt - i0 > 16u) ? 16u : (cnt - i0);
        for (uint32_t k = 0u; k < n; ++k) {
            s0[k] = srcs[i0 + k];
            s1[k] = srcs[i0 + k] + plane_stride;
        }
        serval::ConstPlaneRows srows{};
        srows.rows[0] = s0;
        srows.rows[1] = s1;
        kt.matmul_gf16(drows, 1u, srows, n, coeffs + i0, 0u, q_simd, accumulate || (i0 > 0u));
    }
}

void fused_dot_1dst_gf8(const serval::KernelTable& kt,
                        uint8_t* dst_base,
                        const uint8_t* const* srcs,
                        const uint8_t* coeffs,
                        uint32_t cnt,
                        size_t q_simd,
                        bool accumulate,
                        bool all_ones_xor = false) noexcept {
    if (q_simd == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst_base, 0, q_simd);
        return;
    }
    if (all_ones_xor) {
        uint32_t start = 0u;
        if (!accumulate) {
            std::memcpy(dst_base, srcs[0], q_simd);
            start = 1u;
        }
        for (uint32_t i = start; i < cnt; ++i) {
            kt.xor_buf(dst_base, srcs[i], q_simd);
        }
        return;
    }
    uint8_t* d0 = dst_base;
    kt.matmul_gf8(&d0, 1u, srcs, cnt, coeffs, 0u, q_simd, accumulate);
}

inline void slot_mul_add_1(UepFieldKind fk,
                           const serval::KernelTable& kt,
                           uint8_t* dst_base,
                           const uint8_t* src_base,
                           size_t plane_stride,
                           uint32_t c,
                           size_t q_simd) noexcept {
    if (c == 0u || q_simd == 0u) return;
    if (fk == UepFieldKind::Gf32) {
        uint8_t* const d[4] = {
            dst_base,
            dst_base + 2u * plane_stride,
            dst_base + plane_stride,
            dst_base + 3u * plane_stride,
        };
        const uint8_t* const s[4] = {
            src_base,
            src_base + 2u * plane_stride,
            src_base + plane_stride,
            src_base + 3u * plane_stride,
        };
        if (c == 1u) {
            for (uint32_t p = 0u; p < 4u; ++p) kt.xor_buf(d[p], s[p], q_simd);
        } else if (c < 256u) {
            const uint8_t c8 = static_cast<uint8_t>(c);
            for (uint32_t p = 0u; p < 4u; ++p) kt.mul_add_gf8(d[p], s[p], c8, q_simd);
        } else if (c < 65536u) {
            const uint16_t c16 = static_cast<uint16_t>(c);
            kt.mul_add_gf16(d[0], d[1], s[0], s[1], c16, q_simd);
            kt.mul_add_gf16(d[2], d[3], s[2], s[3], c16, q_simd);
        } else {
            kt.mul_add_gf32(d, s, c, q_simd);
        }
    } else if (fk == UepFieldKind::Gf16) {
        if (c == 1u) {
            kt.xor_buf(dst_base, src_base, q_simd);
            kt.xor_buf(dst_base + plane_stride, src_base + plane_stride, q_simd);
        } else {
            kt.mul_add_gf16(dst_base, dst_base + plane_stride,
                            src_base, src_base + plane_stride,
                            static_cast<uint16_t>(c), q_simd);
        }
    } else {
        if (c == 1u) kt.xor_buf(dst_base, src_base, q_simd);
        else kt.mul_add_gf8(dst_base, src_base, static_cast<uint8_t>(c), q_simd);
    }
}

inline void slot_scale_inplace(UepFieldKind fk,
                               const serval::KernelTable& kt,
                               uint8_t* dst_base,
                               size_t plane_stride,
                               uint32_t c,
                               size_t q_simd) noexcept {
    if (c == 1u || q_simd == 0u) return;
    if (fk == UepFieldKind::Gf32) {
        uint8_t* const d[4] = {
            dst_base,
            dst_base + 2u * plane_stride,
            dst_base + plane_stride,
            dst_base + 3u * plane_stride,
        };
        const uint8_t* const s[4] = {d[0], d[1], d[2], d[3]};
        if (c < 256u) {
            const uint8_t c8 = static_cast<uint8_t>(c);
            for (uint32_t p = 0u; p < 4u; ++p) kt.scale_gf8(d[p], s[p], c8, q_simd);
        } else if (c < 65536u) {
            const uint16_t c16 = static_cast<uint16_t>(c);
            kt.scale_gf16(d[0], d[1], s[0], s[1], c16, q_simd);
            kt.scale_gf16(d[2], d[3], s[2], s[3], c16, q_simd);
        } else {
            kt.scale_gf32(d, s, c, q_simd);
        }
    } else if (fk == UepFieldKind::Gf16) {
        kt.scale_gf16(dst_base, dst_base + plane_stride,
                      dst_base, dst_base + plane_stride,
                      static_cast<uint16_t>(c), q_simd);
    } else {
        kt.scale_gf8(dst_base, dst_base, static_cast<uint8_t>(c), q_simd);
    }
}

[[nodiscard]] inline uint32_t field_mul(UepFieldKind fk, uint32_t a, uint32_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    if (a == 1u) return b;
    if (b == 1u) return a;
    if (fk == UepFieldKind::Gf32) return serval::gf32_mul_log(a, b);
    if (fk == UepFieldKind::Gf16) return serval::gf16_mul_log(static_cast<uint16_t>(a), static_cast<uint16_t>(b));
    return serval::gf8_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
}

[[nodiscard]] inline uint32_t field_inv(UepFieldKind fk, uint32_t a) noexcept {
    if (a <= 1u) return a;
    if (fk == UepFieldKind::Gf32) return serval::gf32_inv_log(a);
    if (fk == UepFieldKind::Gf16) return serval::gf16_inv_log(static_cast<uint16_t>(a));
    return kGf8Inv.inv[a & 0xFFu];
}

// ============================================================================
// 4. Workspace Layouts (`UepEncoder` & `UepDecoder`)
// ============================================================================

struct EncLayout {
    UepFieldKind fk = UepFieldKind::Gf32;
    size_t plane_stride = 0u;
    size_t slot_bytes = 0u;
    uint32_t ring_cap = 0u;
    uint32_t ring_mask = 0u;
    uint32_t sr_r = 0u;
    size_t off_planar = 0u;
    size_t off_work = 0u;
    size_t off_sr_cache = 0u;
    size_t off_qwire = 0u;
    size_t off_qsimd = 0u;
    size_t off_tier = 0u;
    size_t off_src_ptrs = 0u;
    size_t off_coeffs32 = 0u;
    size_t off_coeffs16 = 0u;
    size_t off_coeffs8 = 0u;
    size_t total_bytes = 0u;
};

struct DecLayout {
    UepFieldKind fk = UepFieldKind::Gf32;
    size_t plane_stride = 0u;
    size_t slot_bytes = 0u;
    uint32_t ring_cap = 0u;
    uint32_t ring_mask = 0u;
    uint32_t u_cap = 0u;
    uint32_t v_max = 0u;
    uint32_t v_words = 0u;
    uint32_t deliv_cap = 0u;
    size_t off_ring_planar = 0u;
    size_t off_piv_planar = 0u;
    size_t off_work_planar = 0u;
    size_t off_scratch_planar = 0u;
    size_t off_ring_seq = 0u;
    size_t off_ring_qwire = 0u;
    size_t off_ring_qsimd = 0u;
    size_t off_ring_actual_len = 0u;
    size_t off_ring_var_slot = 0u;
    size_t off_ring_state = 0u;
    size_t off_ring_pinned = 0u;
    size_t off_ring_tier = 0u;
    size_t off_var_seq = 0u;
    size_t off_var_piv = 0u;
    size_t off_var_used = 0u;
    size_t off_var_is_h = 0u;
    size_t off_piv_coeffs = 0u;
    size_t off_piv_row_mask = 0u;
    size_t off_piv_lead = 0u;
    size_t off_piv_nnz = 0u;
    size_t off_piv_qsimd = 0u;
    size_t off_piv_used = 0u;
    size_t off_piv_stage = 0u;
    size_t off_piv_is_xor = 0u;
    size_t off_work_coeffs = 0u;
    size_t off_active_seqs = 0u;
    size_t off_known_slots = 0u;
    size_t off_known_coeffs = 0u;
    size_t off_known_coeffs16 = 0u;
    size_t off_known_coeffs8 = 0u;
    size_t off_known_ptrs = 0u;
    size_t off_unk_seqs = 0u;
    size_t off_unk_coeffs = 0u;
    size_t off_newly_bound = 0u;
    size_t off_promoted_h = 0u;
    size_t off_deliv_seq = 0u;
    size_t total_bytes = 0u;
};

}  // namespace

struct UepEncoder {
    uint64_t magic = kUepEncMagicTag;
    void* workspace_base = nullptr;
    size_t workspace_bytes = 0u;
    serval_v2_options_t opts{};
    const serval::KernelTable* kt = nullptr;
    EncLayout layout{};
    uint64_t session_epoch = 0u;
    uint64_t next_seq = 0u;

    bool gf8_ctx_valid = false;
    uint64_t gf8_ctx_newest = 0u;
    uint8_t gf8_ctx_mode = 0u;
    uint16_t gf8_ctx_span = 0u;
    uint64_t gf8_ctx_mask = 0u;
    uint32_t gf8_used_rows_mask = 0u;
    uint16_t sr_cached_qwire = 0u;
    bool sr_cache_ready = false;
    uint8_t sr_slot_map[6] = {0u, 1u, 2u, 3u, 4u, 5u};

    uint8_t* ring_planar = nullptr;
    uint8_t* work_planar = nullptr;
    uint8_t* sr_cache = nullptr;
    uint16_t* ring_qwire = nullptr;
    uint16_t* ring_qsimd = nullptr;
    uint8_t* ring_tier = nullptr;
    const uint8_t** src_ptrs = nullptr;
    uint32_t* coeffs32 = nullptr;
    uint16_t* coeffs16 = nullptr;
    uint8_t* coeffs8 = nullptr;
};

struct UepDecoder {
    uint64_t magic = kUepDecMagicTag;
    void* workspace_base = nullptr;
    size_t workspace_bytes = 0u;
    serval_v2_options_t opts{};
    const serval::KernelTable* kt = nullptr;
    DecLayout layout{};
    uint64_t session_epoch = 0u;
    uint64_t highest_seq_seen = 0u;
    bool has_seen_any = false;
    bool pending_harvest = false;
    uint32_t active_vars_cnt = 0u;
    uint32_t active_pivots_cnt = 0u;
    uint32_t deliv_head = 0u;
    uint32_t deliv_count = 0u;
    uint16_t work_prev_qsimd = 0u;
    UepDecoderStats stats{};

    uint8_t* ring_planar = nullptr;
    uint8_t* piv_planar = nullptr;
    uint8_t* work_planar = nullptr;
    uint8_t* scratch_planar = nullptr;
    uint64_t* ring_seq = nullptr;
    uint16_t* ring_qwire = nullptr;
    uint16_t* ring_qsimd = nullptr;
    uint16_t* ring_actual_len = nullptr;
    int16_t* ring_var_slot = nullptr;
    uint8_t* ring_state = nullptr;
    uint8_t* ring_pinned = nullptr;
    uint8_t* ring_tier = nullptr;

    uint64_t* var_seq = nullptr;
    int32_t* var_piv = nullptr;
    uint8_t* var_used = nullptr;
    uint8_t* var_is_h = nullptr;

    uint32_t* piv_coeffs = nullptr;
    uint64_t* piv_row_mask = nullptr;
    int32_t* piv_lead = nullptr;
    uint16_t* piv_nnz = nullptr;
    uint16_t* piv_qsimd = nullptr;
    uint8_t* piv_used = nullptr;
    uint8_t* piv_stage = nullptr;
    uint8_t* piv_is_xor = nullptr;

    uint32_t* work_coeffs = nullptr;
    uint64_t* active_seqs = nullptr;
    uint32_t* known_slots = nullptr;
    uint32_t* known_coeffs = nullptr;
    uint16_t* known_coeffs16 = nullptr;
    uint8_t* known_coeffs8 = nullptr;
    const uint8_t** known_ptrs = nullptr;
    uint64_t* unk_seqs = nullptr;
    uint32_t* unk_coeffs = nullptr;
    uint16_t* newly_bound = nullptr;
    uint16_t* promoted_h = nullptr;
    uint64_t* deliv_seq = nullptr;
};

namespace {

[[nodiscard]] bool compute_slot_geometry(const serval_v2_options_t& opts,
                                         UepFieldKind& out_fk,
                                         size_t& out_plane_stride,
                                         size_t& out_slot_bytes) noexcept {
    out_fk = law_to_field_kind(opts.coding_law);
    const uint32_t max_w = (out_fk == UepFieldKind::Gf8Cauchy || out_fk == UepFieldKind::Gf8Sr) ? 240u : 256u;
    if ((opts.flags & SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0u &&
        (opts.flags & SERVAL_V2_FLAG_UEP_SEPARATE_TIER) != 0u) {
        return false;
    }
    const uint32_t max_slot = uep_max_slot_bytes(opts);
    if (opts.w < 16u || opts.w > max_w || opts.packet_bytes == 0u || max_slot > 16384u) {
        return false;
    }
    const size_t tot = static_cast<size_t>(max_slot) + 2u;
    if (out_fk == UepFieldKind::Gf32) {
        out_plane_stride = ((tot + 255u) / 256u) * 64u;
        out_slot_bytes = 4u * out_plane_stride;
    } else if (out_fk == UepFieldKind::Gf16) {
        out_plane_stride = ((tot + 127u) / 128u) * 64u;
        out_slot_bytes = 2u * out_plane_stride;
    } else {
        out_plane_stride = ((tot + 63u) / 64u) * 64u;
        out_slot_bytes = out_plane_stride;
    }
    return true;
}

[[nodiscard]] bool compute_enc_layout(const serval_v2_options_t& opts, EncLayout& out) noexcept {
    if (!compute_slot_geometry(opts, out.fk, out.plane_stride, out.slot_bytes)) return false;
    out.ring_cap = round_up_pow2_u32(opts.w);
    out.ring_mask = out.ring_cap - 1u;
    out.sr_r = (out.fk == UepFieldKind::Gf8Sr) ? ((opts.attempt == 6u) ? 6u : 4u) : 0u;

    size_t cur = sizeof(UepEncoder);
    auto bump = [&](size_t bytes, size_t& off_out) noexcept -> bool {
        if (!align_up_64(cur, cur)) return false;
        off_out = cur;
        return checked_add_sz(cur, bytes, cur);
    };

    size_t sz = 0u;
    if (!checked_mul_sz(out.ring_cap, out.slot_bytes, sz) || !bump(sz, out.off_planar)) return false;
    if (!bump(out.slot_bytes, out.off_work)) return false;
    if (out.sr_r > 0u) {
        if (!checked_mul_sz(out.sr_r, out.slot_bytes, sz) || !bump(sz, out.off_sr_cache)) return false;
    }
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_qwire)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_qsimd)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap), out.off_tier)) return false;
    if (!bump(256u * sizeof(const uint8_t*), out.off_src_ptrs)) return false;
    if (!bump(256u * sizeof(uint32_t), out.off_coeffs32)) return false;
    if (!bump(256u * sizeof(uint16_t), out.off_coeffs16)) return false;
    if (!bump(256u * sizeof(uint8_t), out.off_coeffs8)) return false;
    return align_up_64(cur, out.total_bytes);
}

[[nodiscard]] bool compute_dec_layout(const serval_v2_options_t& opts, DecLayout& out) noexcept {
    if (!compute_slot_geometry(opts, out.fk, out.plane_stride, out.slot_bytes)) return false;
    if (opts.u_cap == 0u || opts.u_cap > 256u || opts.v_max < opts.u_cap || opts.v_max > 512u ||
        opts.reorder_capacity > 64u) {
        return false;
    }
    out.ring_cap = round_up_pow2_u32(opts.w + opts.reorder_capacity + 64u);
    out.ring_mask = out.ring_cap - 1u;
    out.u_cap = opts.u_cap;
    out.v_max = opts.v_max;
    out.v_words = (opts.v_max + 63u) >> 6u;
    out.deliv_cap = opts.v_max + opts.u_cap + 16u;

    size_t cur = sizeof(UepDecoder);
    auto bump = [&](size_t bytes, size_t& off_out) noexcept -> bool {
        if (!align_up_64(cur, cur)) return false;
        off_out = cur;
        return checked_add_sz(cur, bytes, cur);
    };

    size_t sz = 0u;
    if (!checked_mul_sz(out.ring_cap, out.slot_bytes, sz) || !bump(sz, out.off_ring_planar)) return false;
    if (!checked_mul_sz(out.u_cap, out.slot_bytes, sz) || !bump(sz, out.off_piv_planar)) return false;
    if (!bump(out.slot_bytes, out.off_work_planar)) return false;
    if (!bump(out.slot_bytes, out.off_scratch_planar)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(uint64_t), out.off_ring_seq)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_ring_qwire)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_ring_qsimd)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_ring_actual_len)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap) * sizeof(int16_t), out.off_ring_var_slot)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap), out.off_ring_state)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap), out.off_ring_pinned)) return false;
    if (!bump(static_cast<size_t>(out.ring_cap), out.off_ring_tier)) return false;
    if (!bump(static_cast<size_t>(out.v_max) * sizeof(uint64_t), out.off_var_seq)) return false;
    if (!bump(static_cast<size_t>(out.v_max) * sizeof(int32_t), out.off_var_piv)) return false;
    if (!bump(static_cast<size_t>(out.v_max), out.off_var_used)) return false;
    if (!bump(static_cast<size_t>(out.v_max), out.off_var_is_h)) return false;
    if (!checked_mul_sz(static_cast<size_t>(out.u_cap) * out.v_max, sizeof(uint32_t), sz) ||
        !bump(sz, out.off_piv_coeffs)) {
        return false;
    }
    if (!bump(static_cast<size_t>(out.u_cap) * kMaxVWords * sizeof(uint64_t), out.off_piv_row_mask)) return false;
    if (!bump(static_cast<size_t>(out.u_cap) * sizeof(int32_t), out.off_piv_lead)) return false;
    if (!bump(static_cast<size_t>(out.u_cap) * sizeof(uint16_t), out.off_piv_nnz)) return false;
    if (!bump(static_cast<size_t>(out.u_cap) * sizeof(uint16_t), out.off_piv_qsimd)) return false;
    if (!bump(static_cast<size_t>(out.u_cap), out.off_piv_used)) return false;
    if (!bump(static_cast<size_t>(out.u_cap), out.off_piv_stage)) return false;
    if (!bump(static_cast<size_t>(out.u_cap), out.off_piv_is_xor)) return false;
    if (!bump(static_cast<size_t>(out.v_max) * sizeof(uint32_t), out.off_work_coeffs)) return false;
    if (!bump(256u * sizeof(uint64_t), out.off_active_seqs)) return false;
    if (!bump(256u * sizeof(uint32_t), out.off_known_slots)) return false;
    if (!bump(256u * sizeof(uint32_t), out.off_known_coeffs)) return false;
    if (!bump(256u * sizeof(uint16_t), out.off_known_coeffs16)) return false;
    if (!bump(256u * sizeof(uint8_t), out.off_known_coeffs8)) return false;
    if (!bump(256u * sizeof(const uint8_t*), out.off_known_ptrs)) return false;
    if (!bump(256u * sizeof(uint64_t), out.off_unk_seqs)) return false;
    if (!bump(256u * sizeof(uint32_t), out.off_unk_coeffs)) return false;
    if (!bump(256u * sizeof(uint16_t), out.off_newly_bound)) return false;
    if (!bump(256u * sizeof(uint16_t), out.off_promoted_h)) return false;
    if (!bump(static_cast<size_t>(out.deliv_cap) * sizeof(uint64_t), out.off_deliv_seq)) return false;
    return align_up_64(cur, out.total_bytes);
}

}  // namespace

uint32_t uep_test_cauchy_x_r(uint64_t session_epoch, uint32_t ord31) noexcept {
    return uep_cauchy_x_r_impl(session_epoch, ord31);
}

uint32_t uep_test_cauchy_coeff_gf32(uint64_t session_epoch, uint32_t ord31, uint64_t source_seq) noexcept {
    return uep_cauchy_coeff_gf32(session_epoch, ord31, source_seq);
}

uint16_t uep_test_cauchy_coeff_gf16(uint64_t session_epoch, uint32_t ord31, uint64_t source_seq) noexcept {
    return uep_cauchy_coeff_gf16(session_epoch, ord31, source_seq);
}

uint8_t uep_test_norm_cauchy_coeff_gf8(uint32_t row_label, uint64_t source_seq) noexcept {
    return uep_norm_cauchy_coeff_gf8(row_label, source_seq);
}

uint8_t uep_test_sr_coeff_gf8(uint32_t sr_r, uint32_t row_label, uint32_t dist_from_newest) noexcept {
    if (dist_from_newest >= 240u) return 0u;
    if (sr_r == 4u) return kSrRem.g4[row_label % 4u][dist_from_newest];
    if (sr_r == 6u) return kSrRem.g6[row_label % 6u][dist_from_newest];
    return 0u;
}

UepDecoderStats uep_decoder_get_stats(const UepDecoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag) return {};
    UepDecoderStats s = dec->stats;
    s.active_vars = dec->active_vars_cnt;
    s.active_pivots = dec->active_pivots_cnt;
    s.pending_deliveries = dec->deliv_count;
    return s;
}

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS)
void uep_test_get_pivot_meta(const UepDecoder* dec,
                             uint32_t row_r,
                             uint8_t& out_is_xor,
                             uint16_t& out_qsimd) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || row_r >= dec->layout.u_cap) {
        out_is_xor = 0u;
        out_qsimd = 0u;
        return;
    }
    out_is_xor = dec->piv_is_xor[row_r];
    out_qsimd = dec->piv_qsimd[row_r];
}
#endif

// ============================================================================
// 5. Encoder Implementation
// ============================================================================

serval_status_t uep_encoder_workspace_bytes(const serval_v2_options_t* opts,
                                            size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    EncLayout lay{};
    if (!compute_enc_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    *out_bytes = lay.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_create(const serval_v2_options_t* opts,
                                   void* workspace,
                                   size_t workspace_bytes,
                                   UepEncoder** out_enc) noexcept {
    if (opts == nullptr || workspace == nullptr || out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_enc = nullptr;
    if (!is_aligned_64(workspace)) return SERVAL_STATUS_BAD_ALIGNMENT;
    EncLayout lay{};
    if (!compute_enc_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    if (workspace_bytes < lay.total_bytes) return SERVAL_STATUS_WORKSPACE_TOO_SMALL;

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) return kst;

    auto* base = static_cast<uint8_t*>(workspace);
    std::memset(base, 0, lay.total_bytes);
    auto* enc = ::new (static_cast<void*>(base)) UepEncoder{};
    enc->magic = kUepEncMagicTag;
    enc->workspace_base = workspace;
    enc->workspace_bytes = workspace_bytes;
    enc->opts = *opts;
    enc->kt = kt;
    enc->layout = lay;
    enc->session_epoch = opts->session_epoch;
    enc->next_seq = 0u;
    enc->ring_planar = start_trivial_array<uint8_t>(base + lay.off_planar,
                                                    static_cast<size_t>(lay.ring_cap) * lay.slot_bytes);
    enc->work_planar = start_trivial_array<uint8_t>(base + lay.off_work, lay.slot_bytes);
    enc->sr_cache = (lay.sr_r > 0u)
                        ? start_trivial_array<uint8_t>(base + lay.off_sr_cache,
                                                       static_cast<size_t>(lay.sr_r) * lay.slot_bytes)
                        : nullptr;
    enc->ring_qwire = start_trivial_array<uint16_t>(base + lay.off_qwire, lay.ring_cap);
    enc->ring_qsimd = start_trivial_array<uint16_t>(base + lay.off_qsimd, lay.ring_cap);
    enc->ring_tier = start_trivial_array<uint8_t>(base + lay.off_tier, lay.ring_cap);
    enc->src_ptrs = start_trivial_array<const uint8_t*>(base + lay.off_src_ptrs, 256u);
    enc->coeffs32 = start_trivial_array<uint32_t>(base + lay.off_coeffs32, 256u);
    enc->coeffs16 = start_trivial_array<uint16_t>(base + lay.off_coeffs16, 256u);
    enc->coeffs8 = start_trivial_array<uint8_t>(base + lay.off_coeffs8, 256u);

    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_reset(UepEncoder* enc, uint64_t session_epoch) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag) return SERVAL_STATUS_INVALID_ARGUMENT;
    enc->session_epoch = session_epoch;
    enc->next_seq = 0u;
    enc->gf8_ctx_valid = false;
    enc->gf8_used_rows_mask = 0u;
    enc->sr_cached_qwire = 0u;
    enc->sr_cache_ready = false;
    for (uint8_t i = 0u; i < 6u; ++i) enc->sr_slot_map[i] = i;
    // Preserve enc->ring_qsimd[] across reset(): ring_planar[] is not bulk-zeroed on reset,
    // so ring_qsimd[slot] tracks the dirty physical byte watermark cleared on the next pack_logical_to_slot().
    std::memset(enc->ring_qwire, 0, static_cast<size_t>(enc->layout.ring_cap) * sizeof(uint16_t));
    std::memset(enc->ring_tier, 0, enc->layout.ring_cap);
    return SERVAL_STATUS_OK;
}

void uep_encoder_destroy(UepEncoder* enc) noexcept {
    if (enc != nullptr && enc->magic == kUepEncMagicTag) {
        enc->magic = 0u;
    }
}

serval_status_t uep_encoder_add_source(UepEncoder* enc,
                                       uint64_t seq,
                                       const uint8_t* data,
                                       size_t data_bytes) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag || data == nullptr ||
        uep_is_separate_tier(enc->opts)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (seq == std::numeric_limits<uint64_t>::max() || seq != enc->next_seq) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes == 0u || data_bytes > enc->opts.packet_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteSpan sp_ws{}, sp_in{};
    if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
        !make_span(data, data_bytes, sp_in) ||
        spans_overlap(sp_ws, sp_in)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    uint8_t tier = 0u;
    if (uep_has_tier_byte(enc->opts)) {
        if (data[0] > 2u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        tier = data[0];
    }

    const uint32_t slot = static_cast<uint32_t>(seq) & enc->layout.ring_mask;
    uint16_t qw = 0u;
    pack_logical_to_slot(
        enc->layout.fk,
        enc->ring_planar + static_cast<size_t>(slot) * enc->layout.slot_bytes,
        enc->layout.plane_stride,
        enc->ring_qsimd[slot],
        data,
        static_cast<uint16_t>(data_bytes),
        qw);
    enc->ring_qwire[slot] = qw;
    enc->ring_tier[slot] = tier;
    enc->next_seq = seq + 1u;
    enc->gf8_ctx_valid = false;
    enc->sr_cache_ready = false;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_emit_repair(UepEncoder* enc,
                                        uint64_t repair_ord,
                                        uint8_t* out_wire,
                                        size_t out_cap,
                                        size_t* out_written) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag || out_written == nullptr ||
        (out_cap > 0u && out_wire == nullptr)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_out{}, sp_wr{};
    if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
        !make_span(out_written, sizeof(*out_written), sp_wr) ||
        spans_overlap(sp_ws, sp_wr)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap > 0u) {
        if (!make_span(out_wire, out_cap, sp_out) ||
            spans_overlap(sp_ws, sp_out) ||
            spans_overlap(sp_out, sp_wr)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    uint32_t ord31 = 0u;
    uint32_t directive = 0u;
    uint8_t custom_span = 0u;
    uint16_t qwire_cap = 0u;
    if (!validate_and_split_repair_ord(repair_ord, ord31, directive, custom_span, qwire_cap)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_written = 0u;
    if (enc->next_seq == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    const uint64_t newest_seq = enc->next_seq - 1u;
    uint32_t avail = static_cast<uint32_t>(std::min<uint64_t>(enc->next_seq, enc->opts.w));
    if (custom_span > 0u && custom_span < avail) {
        avail = custom_span;
    }
    const uint64_t win_start = newest_seq + 1u - avail;

    const bool scoped_single_h_run = (directive == 4u);
    uint8_t max_tier = 2u;
    if (directive == 1u || directive == 4u || directive == 5u) {
        max_tier = 0u;
    } else if (directive == 2u || directive == 6u) {
        max_tier = 1u;
    } else if (directive == 3u || directive == 7u) {
        max_tier = 2u;
    } else if (enc->opts.coding_law == SERVAL_V2_LAW_UEP_3TIER_EGS) {
        const uint32_t m3 = ord31 % 3u;
        max_tier = (m3 == 0u) ? 0u : ((m3 == 1u) ? 1u : 2u);
    } else if (enc->opts.coding_law != SERVAL_V2_LAW_DEFAULT) {
        max_tier = ((ord31 & 1u) == 0u) ? 0u : 2u;
    }

    const bool has_tier_filter =
        (uep_has_tier_byte(enc->opts)) && (max_tier < 2u);
    const bool has_len_filter = (qwire_cap > 0u);

    auto pos_eligible = [&](uint32_t rel_i) noexcept -> bool {
        const uint32_t sl = static_cast<uint32_t>(win_start + rel_i) & enc->layout.ring_mask;
        if (has_tier_filter && enc->ring_tier[sl] > max_tier) return false;
        if (has_len_filter && enc->ring_qwire[sl] > qwire_cap) return false;
        return true;
    };

    uint8_t elig[256]{};
    uint32_t n_elig = 0u;
    if (!has_tier_filter && !has_len_filter && !scoped_single_h_run) {
        for (uint32_t i = 0u; i < avail; ++i) elig[i] = 1u;
        n_elig = avail;
    } else if (scoped_single_h_run) {
        int32_t i = static_cast<int32_t>(avail) - 1;
        while (i >= 0 && !pos_eligible(static_cast<uint32_t>(i))) --i;
        if (i >= 0) {
            const int32_t end_i = i;
            while (i >= 0 && pos_eligible(static_cast<uint32_t>(i))) --i;
            const uint32_t start_i = static_cast<uint32_t>(i + 1);
            for (uint32_t k = start_i; k <= static_cast<uint32_t>(end_i); ++k) {
                elig[k] = 1u;
                ++n_elig;
            }
        }
    } else {
        for (uint32_t i = 0u; i < avail; ++i) {
            if (pos_eligible(i)) {
                elig[i] = 1u;
                ++n_elig;
            }
        }
    }

    bool fell_back_any = false;
    if (n_elig == 0u) {
        fell_back_any = (has_tier_filter || has_len_filter || scoped_single_h_run);
        for (uint32_t i = 0u; i < avail; ++i) elig[i] = 1u;
        n_elig = avail;
    }

    uint8_t sub_mode = kUepSubAll;
    uint64_t mask_or_runs = 0u;
    uint32_t active_rel[256];
    uint32_t active_cnt = 0u;

    if (n_elig == avail) {
        sub_mode = kUepSubAll;
        for (uint32_t i = 0u; i < avail; ++i) active_rel[active_cnt++] = i;
    } else if (avail <= 64u) {
        sub_mode = kUepSubMask64;
        uint64_t m64 = 0u;
        for (uint32_t i = 0u; i < avail; ++i) {
            if (elig[i] != 0u) {
                m64 |= (uint64_t{1u} << i);
                active_rel[active_cnt++] = i;
            }
        }
        mask_or_runs = m64;
    } else {
        struct RunDesc { uint8_t off; uint8_t len; };
        RunDesc all_runs[128]{};
        uint32_t total_runs = 0u;
        uint32_t first_act = 256u, last_act = 0u;
        uint32_t idx = 0u;
        while (idx < avail) {
            if (elig[idx] != 0u) {
                const uint32_t st = idx;
                while (idx < avail && elig[idx] != 0u) ++idx;
                const uint32_t ln = idx - st;
                all_runs[total_runs++] = {static_cast<uint8_t>(st), static_cast<uint8_t>(ln)};
                if (st < first_act) first_act = st;
                last_act = idx - 1u;
            } else {
                ++idx;
            }
        }
        if (total_runs <= 4u) {
            sub_mode = kUepSubRuns4;
            uint8_t rbytes[8]{};
            for (uint32_t r = 0u; r < total_runs; ++r) {
                rbytes[2u * r + 0u] = all_runs[r].off;
                rbytes[2u * r + 1u] = all_runs[r].len;
                for (uint32_t k = 0u; k < all_runs[r].len; ++k) {
                    active_rel[active_cnt++] = static_cast<uint32_t>(all_runs[r].off) + k;
                }
            }
            mask_or_runs = load_le64_u(rbytes);
        } else if (last_act - first_act + 1u <= 48u) {
            sub_mode = kUepSubAnchor48;
            const uint8_t span48 = static_cast<uint8_t>(last_act - first_act + 1u);
            uint64_t m48 = 0u;
            for (uint32_t k = 0u; k < span48; ++k) {
                if (elig[first_act + k] != 0u) {
                    m48 |= (uint64_t{1u} << k);
                    active_rel[active_cnt++] = first_act + k;
                }
            }
            mask_or_runs = static_cast<uint64_t>(first_act) |
                           (static_cast<uint64_t>(span48) << 8u) |
                           (m48 << 16u);
        } else {
            const uint32_t anch = (last_act >= 47u) ? (last_act - 47u) : 0u;
            uint32_t eff_first = last_act;
            uint32_t cnt_m48 = 0u;
            for (uint32_t p = anch; p <= last_act; ++p) {
                if (elig[p] != 0u) {
                    if (p < eff_first) eff_first = p;
                    ++cnt_m48;
                }
            }
            uint32_t cnt_r4 = 0u;
            const uint32_t r0 = total_runs - 4u;
            for (uint32_t r = r0; r < total_runs; ++r) cnt_r4 += all_runs[r].len;

            if (cnt_m48 >= cnt_r4) {
                sub_mode = kUepSubAnchor48;
                const uint8_t span48 = static_cast<uint8_t>(last_act - eff_first + 1u);
                uint64_t m48 = 0u;
                for (uint32_t k = 0u; k < span48; ++k) {
                    if (elig[eff_first + k] != 0u) {
                        m48 |= (uint64_t{1u} << k);
                        active_rel[active_cnt++] = eff_first + k;
                    }
                }
                mask_or_runs = static_cast<uint64_t>(eff_first) |
                               (static_cast<uint64_t>(span48) << 8u) |
                               (m48 << 16u);
            } else {
                sub_mode = kUepSubRuns4;
                uint8_t rbytes[8]{};
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const auto& rd = all_runs[r0 + r];
                    rbytes[2u * r + 0u] = rd.off;
                    rbytes[2u * r + 1u] = rd.len;
                    for (uint32_t k = 0u; k < rd.len; ++k) {
                        active_rel[active_cnt++] = static_cast<uint32_t>(rd.off) + k;
                    }
                }
                mask_or_runs = load_le64_u(rbytes);
            }
        }
    }

    const UepFieldKind fk = enc->layout.fk;
    const bool has_prefix_tier_enc = (uep_has_tier_byte(enc->opts));
    const bool non_h_scope_enc = has_prefix_tier_enc && (max_tier > 0u || fell_back_any);
    const bool explicit_h_only_enc = has_prefix_tier_enc && !non_h_scope_enc;
    const uint8_t hdr_mode = static_cast<uint8_t>(
        field_kind_to_family(fk) |
        (non_h_scope_enc ? kUepHdrFallbackNonH : 0u) |
        (explicit_h_only_enc ? kUepHdrExplicitHOnly : 0u) |
        sub_mode);

    uint16_t max_qwire = 0u;
    for (uint32_t i = 0u; i < active_cnt; ++i) {
        const uint32_t sl = static_cast<uint32_t>(win_start + active_rel[i]) & enc->layout.ring_mask;
        if (enc->ring_qwire[sl] > max_qwire) max_qwire = enc->ring_qwire[sl];
        enc->src_ptrs[i] = enc->ring_planar + static_cast<size_t>(sl) * enc->layout.slot_bytes;
    }

    const size_t unit_b = field_kind_unit_bytes(fk);
    const size_t total_wire = kUepWireHeaderBytes + unit_b * static_cast<size_t>(max_qwire);

    const uint32_t max_gf8_rows =
        (fk == UepFieldKind::Gf8Cauchy) ? 15u : ((fk == UepFieldKind::Gf8Sr) ? enc->layout.sr_r : 0u);
    uint32_t gf8_row_label = 0u;
    bool same_gf8_ctx = false;
    if (max_gf8_rows > 0u) {
        gf8_row_label = ord31 % max_gf8_rows;
        same_gf8_ctx = enc->gf8_ctx_valid &&
                       enc->gf8_ctx_newest == newest_seq &&
                       ((enc->gf8_ctx_mode & 0xF3u) == (hdr_mode & 0xF3u)) &&
                       enc->gf8_ctx_span == static_cast<uint16_t>(avail) &&
                       enc->gf8_ctx_mask == mask_or_runs;
        if (same_gf8_ctx && ((enc->gf8_used_rows_mask >> gf8_row_label) & 1u) != 0u) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
    }
    if (out_wire == nullptr || out_cap < total_wire) {
        *out_written = total_wire;
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t P = enc->layout.plane_stride;
    const size_t q_simd = round_qwire_to_qsimd(max_qwire, P);
    uint8_t* const body = out_wire + kUepWireHeaderBytes;

    if (fk == UepFieldKind::Gf32) {
        for (uint32_t i = 0u; i < active_cnt; ++i) {
            enc->coeffs32[i] = uep_cauchy_coeff_gf32(enc->session_epoch, ord31, win_start + active_rel[i]);
        }
        fused_dot_1dst_gf32(*enc->kt, enc->work_planar, enc->src_ptrs, enc->coeffs32,
                            active_cnt, P, q_simd, /*accumulate=*/false);
    } else if (fk == UepFieldKind::Gf16) {
        uint16_t* c16 = enc->coeffs16;
        for (uint32_t i = 0u; i < active_cnt; ++i) {
            c16[i] = uep_cauchy_coeff_gf16(enc->session_epoch, ord31, win_start + active_rel[i]);
        }
        fused_dot_1dst_gf16(*enc->kt, enc->work_planar, enc->src_ptrs, c16,
                            active_cnt, P, q_simd, /*accumulate=*/false);
    } else if (fk == UepFieldKind::Gf8Cauchy) {
        uint8_t* c8 = enc->coeffs8;
        if (gf8_row_label > 0u) {
            for (uint32_t i = 0u; i < active_cnt; ++i) {
                c8[i] = uep_norm_cauchy_coeff_gf8(gf8_row_label, win_start + active_rel[i]);
            }
        }
        fused_dot_1dst_gf8(*enc->kt, body, enc->src_ptrs, c8,
                           active_cnt, max_qwire, /*accumulate=*/false,
                           /*all_ones_xor=*/(gf8_row_label == 0u));
    } else {
        // Self-reciprocal polynomial constant-sharing & loop-inverted register-resident LFSR schedule:
        // Correspondence with Jeff Reid <jeffareid@jeffareid.net>
        const uint32_t r_sr = enc->layout.sr_r;
        const size_t sb = enc->layout.slot_bytes;
        if (!same_gf8_ctx || !enc->sr_cache_ready) {
            if (r_sr == 4u) {
                dispatch_stream_uep_sr4_gf8(enc->kt->isa, enc->sr_cache, sb,
                                            enc->src_ptrs, active_cnt, q_simd);
            } else {
                dispatch_stream_uep_sr6_gf8(enc->kt->isa, enc->sr_cache, sb,
                                            enc->src_ptrs, active_cnt, q_simd);
            }
            for (uint32_t j = 0u; j < r_sr; ++j) enc->sr_slot_map[j] = static_cast<uint8_t>(j);
            enc->sr_cached_qwire = max_qwire;
            enc->sr_cache_ready = true;
        }
        std::memcpy(body,
                    enc->sr_cache + static_cast<size_t>(enc->sr_slot_map[gf8_row_label]) * sb,
                    max_qwire);
    }

    if (max_gf8_rows > 0u) {
        if (!same_gf8_ctx) {
            enc->gf8_ctx_valid = true;
            enc->gf8_ctx_newest = newest_seq;
            enc->gf8_ctx_mode = hdr_mode;
            enc->gf8_ctx_span = static_cast<uint16_t>(avail);
            enc->gf8_ctx_mask = mask_or_runs;
            enc->gf8_used_rows_mask = (1u << gf8_row_label);
        } else {
            enc->gf8_used_rows_mask |= (1u << gf8_row_label);
        }
    }

    out_wire[0] = hdr_mode;
    out_wire[1] = static_cast<uint8_t>(enc->session_epoch & 0xFFu);
    store_le16_u(out_wire + 2u, max_qwire);
    store_le16_u(out_wire + 4u, static_cast<uint16_t>(avail));
    store_le64(out_wire + 6u, mask_or_runs);
    const uint16_t crc = compute_uep_hdr_crc16(
        out_wire, enc->opts.coding_law, enc->session_epoch, repair_ord, newest_seq);
    store_le16_u(out_wire + 14u, crc);

    if (fk == UepFieldKind::Gf32) {
        std::memcpy(body + 0u * max_qwire, enc->work_planar + 0u * P, max_qwire);
        std::memcpy(body + 1u * max_qwire, enc->work_planar + 1u * P, max_qwire);
        std::memcpy(body + 2u * max_qwire, enc->work_planar + 2u * P, max_qwire);
        std::memcpy(body + 3u * max_qwire, enc->work_planar + 3u * P, max_qwire);
    } else if (fk == UepFieldKind::Gf16) {
        std::memcpy(body + 0u * max_qwire, enc->work_planar + 0u * P, max_qwire);
        std::memcpy(body + 1u * max_qwire, enc->work_planar + 1u * P, max_qwire);
    }

    *out_written = total_wire;
    return SERVAL_STATUS_OK;
}

// ============================================================================
// 6. Transactional RREF & 2-Stage Incremental H-First Schur Decoder
// ============================================================================

namespace {

[[nodiscard]] inline uint64_t* piv_mask_row(UepDecoder* dec, uint32_t r) noexcept {
    return dec->piv_row_mask + static_cast<size_t>(r) * kMaxVWords;
}

[[nodiscard]] inline bool ring_has_seq(const UepDecoder* dec, uint64_t seq, uint32_t& out_slot) noexcept {
    const uint32_t sl = static_cast<uint32_t>(seq) & dec->layout.ring_mask;
    if (dec->ring_state[sl] != 0u && dec->ring_seq[sl] == seq) {
        out_slot = sl;
        return true;
    }
    return false;
}

[[nodiscard]] inline int32_t find_var_slot(const UepDecoder* dec, uint64_t seq) noexcept {
    const int16_t v = dec->ring_var_slot[static_cast<uint32_t>(seq) & dec->layout.ring_mask];
    if (v >= 0 && static_cast<uint32_t>(v) < dec->layout.v_max &&
        dec->var_used[v] != 0u && dec->var_seq[v] == seq) {
        return static_cast<int32_t>(v);
    }
    for (uint32_t u = 0u; u < dec->layout.v_max; ++u) {
        if (dec->var_used[u] != 0u && dec->var_seq[u] == seq) {
            return static_cast<int32_t>(u);
        }
    }
    return -1;
}

[[nodiscard]] inline bool ring_slot_blocked_by_pin(const UepDecoder* dec, uint64_t seq) noexcept {
    const uint32_t sl = static_cast<uint32_t>(seq) & dec->layout.ring_mask;
    return (dec->ring_state[sl] != 0u && dec->ring_pinned[sl] != 0u && dec->ring_seq[sl] != seq);
}

[[nodiscard]] inline uint64_t decoder_max_forward_jump(const UepDecoder* dec, uint64_t keep_span) noexcept {
    if (dec->opts.block_id > 0ULL) {
        return dec->opts.block_id;
    }
    return keep_span + static_cast<uint64_t>(dec->opts.reorder_capacity);
}

[[nodiscard]] inline uint8_t extract_packed_slot_tier(UepFieldKind fk,
                                                      const uint8_t* slot_base,
                                                      size_t plane_stride) noexcept {
    if (fk == UepFieldKind::Gf32) return slot_base[2u * plane_stride];
    if (fk == UepFieldKind::Gf16) return slot_base[1u];
    return slot_base[2u];
}

void enqueue_delivery(UepDecoder* dec, uint64_t seq, uint32_t rslot) noexcept {
    const uint32_t cap = dec->layout.deliv_cap;
    if (dec->deliv_count >= cap) {
        dec->stats.delivery_overflows += 1u;
        dec->pending_harvest = true;
        return;
    }
    dec->ring_pinned[rslot] = 1u;
    const uint32_t tail = (dec->deliv_head + dec->deliv_count) % cap;
    dec->deliv_seq[tail] = seq;
    dec->deliv_count += 1u;
}

inline void piv_set_coeff(UepDecoder* dec, uint32_t r, uint32_t v, uint32_t val) noexcept {
    uint32_t& slot = dec->piv_coeffs[r * dec->layout.v_max + v];
    uint64_t* rm = piv_mask_row(dec, r);
    const bool had = (slot != 0u);
    const bool has = (val != 0u);
    slot = val;
    if (!had && has) {
        bit_set(rm, v);
        dec->piv_nnz[r] += 1u;
    } else if (had && !has) {
        bit_clear(rm, v);
        if (dec->piv_nnz[r] > 0u) dec->piv_nnz[r] -= 1u;
    }
}

inline void piv_clear_row(UepDecoder* dec, uint32_t r) noexcept {
    const uint32_t V = dec->layout.v_max;
    uint64_t* rm = piv_mask_row(dec, r);
    for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
        uint64_t w = rm[wi];
        rm[wi] = 0u;
        const uint32_t base = wi << 6u;
        while (w != 0u) {
            const uint32_t v = base + serval::baseline_ctz64(w);
            w &= (w - 1ULL);
            dec->piv_coeffs[r * V + v] = 0u;
        }
    }
    const int32_t ld = dec->piv_lead[r];
    if (ld >= 0 && static_cast<uint32_t>(ld) < V && dec->var_piv[ld] == static_cast<int32_t>(r)) {
        dec->var_piv[ld] = -1;
    }
    if (dec->piv_used[r] != 0u && dec->active_pivots_cnt > 0u) {
        dec->active_pivots_cnt -= 1u;
    }
    dec->piv_used[r] = 0u;
    dec->piv_lead[r] = -1;
    dec->piv_nnz[r] = 0u;
    dec->piv_stage[r] = 0u;
    dec->piv_is_xor[r] = 0u;
}

inline void free_var_entry(UepDecoder* dec, uint32_t v) noexcept {
    if (dec->var_used[v] != 0u) {
        const uint32_t rsl = static_cast<uint32_t>(dec->var_seq[v]) & dec->layout.ring_mask;
        if (dec->ring_var_slot[rsl] == static_cast<int16_t>(v)) {
            dec->ring_var_slot[rsl] = -1;
        }
        dec->var_used[v] = 0u;
        dec->var_piv[v] = -1;
        dec->var_is_h[v] = 0u;
        if (dec->active_vars_cnt > 0u) dec->active_vars_cnt -= 1u;
    }
}

[[nodiscard]] inline bool var_referenced_by_any_pivot(const UepDecoder* dec, uint32_t v) noexcept {
    const uint32_t U = dec->layout.u_cap;
    const uint32_t V = dec->layout.v_max;
    for (uint32_t r = 0u; r < U; ++r) {
        if (dec->piv_used[r] != 0u && dec->piv_coeffs[r * V + v] != 0u) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] int32_t select_pivot_col_schur(const UepDecoder* dec,
                                             const uint32_t* coeffs,
                                             bool is_h_scoped) noexcept {
    const uint32_t V = dec->layout.v_max;
    const uint8_t pref_h = is_h_scoped ? 1u : 0u;
    int32_t fallback = -1;
    for (uint32_t v = 0u; v < V; ++v) {
        if (coeffs[v] != 0u) {
            if (dec->var_is_h[v] == pref_h) return static_cast<int32_t>(v);
            if (fallback < 0) fallback = static_cast<int32_t>(v);
        }
    }
    return fallback;
}

// Invertible RREF change-of-lead on existing pivot row `pr` from its current lead to `nl`
// (piv_coeffs[pr, nl] != 0, var_piv[nl] < 0). Exact inverse in GF(2^k) is repivot_row_to_col(dec, pr, old_ld).
void repivot_row_to_col(UepDecoder* dec, uint32_t pr, uint32_t nl) noexcept {
    const int32_t old_ld = dec->piv_lead[pr];
    if (old_ld == static_cast<int32_t>(nl)) return;
    const uint32_t V = dec->layout.v_max;
    const uint32_t U = dec->layout.u_cap;
    const size_t P = dec->layout.plane_stride;
    const UepFieldKind fk = dec->layout.fk;

    if (old_ld >= 0 && static_cast<uint32_t>(old_ld) < V &&
        dec->var_piv[old_ld] == static_cast<int32_t>(pr)) {
        dec->var_piv[old_ld] = -1;
    }

    uint64_t* prm = piv_mask_row(dec, pr);
    const uint32_t cf = dec->piv_coeffs[pr * V + nl];
    if (cf != 1u) {
        const uint32_t inv = field_inv(fk, cf);
        for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
            uint64_t w = prm[wi];
            const uint32_t base = wi << 6u;
            while (w != 0u) {
                const uint32_t u = base + serval::baseline_ctz64(w);
                w &= (w - 1ULL);
                dec->piv_coeffs[pr * V + u] = field_mul(fk, dec->piv_coeffs[pr * V + u], inv);
            }
        }
        dec->piv_is_xor[pr] = 0u;
        slot_scale_inplace(fk, *dec->kt,
                           dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                           P, inv, dec->piv_qsimd[pr]);
    }
    for (uint32_t r2 = 0u; r2 < U; ++r2) {
        if (r2 == pr || dec->piv_used[r2] == 0u) continue;
        const uint32_t f = dec->piv_coeffs[r2 * V + nl];
        if (f != 0u) {
            for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                uint64_t w = prm[wi];
                const uint32_t base = wi << 6u;
                while (w != 0u) {
                    const uint32_t u = base + serval::baseline_ctz64(w);
                    w &= (w - 1ULL);
                    const uint32_t prod = (dec->piv_is_xor[pr] != 0u)
                                              ? f
                                              : field_mul(fk, f, dec->piv_coeffs[pr * V + u]);
                    piv_set_coeff(dec, r2, u, dec->piv_coeffs[r2 * V + u] ^ prod);
                }
            }
            dec->piv_is_xor[r2] = 0u;
            uint8_t* p2 = dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes;
            ensure_slot_watermark(fk, p2, P, dec->piv_qsimd[r2], dec->piv_qsimd[pr]);
            slot_mul_add_1(fk, *dec->kt, p2,
                           dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                           P, f, dec->piv_qsimd[pr]);
        }
    }
    dec->piv_lead[pr] = static_cast<int32_t>(nl);
    dec->var_piv[nl] = static_cast<int32_t>(pr);
}

void project_expired_vars(UepDecoder* dec,
                          uint64_t min_keep_seq,
                          const uint32_t* preserve_coeffs = nullptr) noexcept {
    const uint32_t U = dec->layout.u_cap;
    const uint32_t V = dec->layout.v_max;
    const size_t P = dec->layout.plane_stride;
    const UepFieldKind fk = dec->layout.fk;

    for (uint32_t v = 0u; v < V; ++v) {
        if (dec->var_used[v] == 0u || dec->var_seq[v] >= min_keep_seq) continue;

        int32_t elim_r = dec->var_piv[v];
        if (elim_r < 0) {
            for (uint32_t r = 0u; r < U; ++r) {
                if (dec->piv_used[r] != 0u && dec->piv_coeffs[r * V + v] != 0u) {
                    elim_r = static_cast<int32_t>(r);
                    break;
                }
            }
        }
        if (elim_r >= 0) {
            const uint32_t er = static_cast<uint32_t>(elim_r);
            const uint32_t inv = field_inv(fk, dec->piv_coeffs[er * V + v]);
            uint64_t* erm = piv_mask_row(dec, er);
            for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                uint64_t w = erm[wi];
                const uint32_t base = wi << 6u;
                while (w != 0u) {
                    const uint32_t j = base + serval::baseline_ctz64(w);
                    w &= (w - 1ULL);
                    dec->piv_coeffs[er * V + j] = field_mul(fk, dec->piv_coeffs[er * V + j], inv);
                }
            }

            for (uint32_t r2 = 0u; r2 < U; ++r2) {
                if (r2 == er || dec->piv_used[r2] == 0u) continue;
                const uint32_t f = dec->piv_coeffs[r2 * V + v];
                if (f != 0u) {
                    for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                        uint64_t w = erm[wi];
                        const uint32_t base = wi << 6u;
                        while (w != 0u) {
                            const uint32_t j = base + serval::baseline_ctz64(w);
                            w &= (w - 1ULL);
                            const uint32_t nv =
                                dec->piv_coeffs[r2 * V + j] ^ field_mul(fk, f, dec->piv_coeffs[er * V + j]);
                            piv_set_coeff(dec, r2, j, nv);
                        }
                    }
                    dec->piv_is_xor[r2] = 0u;
                    uint8_t* dst2 = dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes;
                    ensure_slot_watermark(fk, dst2, P, dec->piv_qsimd[r2], dec->piv_qsimd[er]);
                    const uint32_t f_scaled = field_mul(fk, f, inv);
                    slot_mul_add_1(fk, *dec->kt, dst2,
                                   dec->piv_planar + static_cast<size_t>(er) * dec->layout.slot_bytes,
                                   P, f_scaled, dec->piv_qsimd[er]);
                }
            }
            piv_clear_row(dec, er);
        }
        free_var_entry(dec, v);
        dec->stats.projected_vars += 1u;
    }

    // R43-P1-2: Reclaim surviving live variables whose sole pivot reference disappeared with a cleared pivot!
    for (uint32_t u = 0u; u < V; ++u) {
        if (dec->var_used[u] != 0u && dec->var_piv[u] < 0 &&
            (preserve_coeffs == nullptr || preserve_coeffs[u] == 0u) &&
            !var_referenced_by_any_pivot(dec, u)) {
            free_var_entry(dec, u);
        }
    }
}

[[nodiscard]] serval_status_t harvest_determined_variables(UepDecoder* dec) noexcept {
    const uint32_t U = dec->layout.u_cap;
    const uint32_t V = dec->layout.v_max;
    const size_t P = dec->layout.plane_stride;
    const UepFieldKind fk = dec->layout.fk;
    const bool chk_tier = (uep_has_tier_byte(dec->opts));

    bool saw_inconsistent = false;
    bool saw_need_drain = false;
    bool progress = true;
    while (progress) {
        progress = false;
        for (uint32_t stage_pass = 0u; stage_pass < 2u; ++stage_pass) {
            for (uint32_t r = 0u; r < U; ++r) {
                if (dec->piv_used[r] == 0u) continue;
                if (stage_pass == 0u && dec->piv_stage[r] != 1u) continue;

                if (dec->piv_nnz[r] == 0u) {
                    const uint8_t* row_pl = dec->piv_planar + static_cast<size_t>(r) * dec->layout.slot_bytes;
                    const bool all_z = is_slot_all_zero(fk, row_pl, P, dec->piv_qsimd[r]);
                    piv_clear_row(dec, r);
                    if (!all_z) {
                        dec->stats.poisoned_pivots_evicted += 1u;
                        dec->stats.inconsistent_rejected += 1u;
                        saw_inconsistent = true;
                    }
                    continue;
                }

                if (dec->piv_nnz[r] != 1u) continue;

                int32_t sole_v = -1;
                const uint64_t* rm = piv_mask_row(dec, r);
                for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                    if (rm[wi] != 0u) {
                        sole_v = static_cast<int32_t>((wi << 6u) + serval::baseline_ctz64(rm[wi]));
                        break;
                    }
                }
                if (sole_v < 0 || static_cast<uint32_t>(sole_v) >= V) continue;

                const uint32_t sv = static_cast<uint32_t>(sole_v);
                const uint64_t gseq = dec->var_seq[sv];

                const uint32_t cf = dec->piv_coeffs[r * V + sv];
                uint8_t* row_pl = dec->piv_planar + static_cast<size_t>(r) * dec->layout.slot_bytes;
                if (cf != 1u) {
                    slot_scale_inplace(fk, *dec->kt, row_pl, P, field_inv(fk, cf), dec->piv_qsimd[r]);
                    dec->piv_coeffs[r * V + sv] = 1u;
                }

                size_t actual_b = 0u;
                if (!validate_and_unpack_slot(fk, row_pl, P, dec->piv_qsimd[r],
                                              uep_max_slot_bytes(dec->opts), chk_tier,
                                              nullptr, 0u, actual_b)) {
                    piv_clear_row(dec, r);
                    if (dec->var_piv[sv] == static_cast<int32_t>(r)) {
                        dec->var_piv[sv] = -1;
                    }
                    if (!var_referenced_by_any_pivot(dec, sv)) {
                        free_var_entry(dec, sv);
                    }
                    dec->stats.poisoned_pivots_evicted += 1u;
                    dec->stats.inconsistent_rejected += 1u;
                    saw_inconsistent = true;
                    progress = true;
                    continue;
                }

                if (dec->deliv_count >= dec->layout.deliv_cap) {
                    dec->stats.delivery_overflows += 1u;
                    dec->pending_harvest = true;
                    saw_need_drain = true;
                    continue;
                }
                if (ring_slot_blocked_by_pin(dec, gseq)) {
                    dec->pending_harvest = true;
                    saw_need_drain = true;
                    continue;
                }

                const uint8_t was_h = dec->var_is_h[sv];
                const uint8_t was_stage1 = dec->piv_stage[r];
                const size_t ub = field_kind_unit_bytes(fk);
                const uint16_t rec_qw = static_cast<uint16_t>((2u + actual_b + ub - 1u) / ub);
                const uint16_t rec_qs = static_cast<uint16_t>(round_qwire_to_qsimd(rec_qw, P));

                const uint32_t rslot = static_cast<uint32_t>(gseq) & dec->layout.ring_mask;
                uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(rslot) * dec->layout.slot_bytes;
                const uint16_t clr_qs = std::max(rec_qs, dec->ring_qsimd[rslot]);
                copy_slot_active(fk, dst_pl, row_pl, P, rec_qs);
                if (clr_qs > rec_qs) {
                    uint16_t tmp_q = rec_qs;
                    ensure_slot_watermark(fk, dst_pl, P, tmp_q, clr_qs);
                }
                const uint8_t rec_tier = chk_tier ? extract_packed_slot_tier(fk, dst_pl, P) : 0u;
                dec->ring_seq[rslot] = gseq;
                dec->ring_qwire[rslot] = rec_qw;
                dec->ring_qsimd[rslot] = rec_qs;
                dec->ring_actual_len[rslot] = static_cast<uint16_t>(actual_b);
                dec->ring_tier[rslot] = rec_tier;
                dec->ring_state[rslot] = 1u;
                enqueue_delivery(dec, gseq, rslot);
                dec->stats.total_recoveries += 1u;
                if ((!chk_tier || rec_tier == 0u) && (was_h != 0u || was_stage1 == 1u)) {
                    dec->stats.schur_h_early_recoveries += 1u;
                }

                for (uint32_t r2 = 0u; r2 < U; ++r2) {
                    if (r2 == r || dec->piv_used[r2] == 0u) continue;
                    const uint32_t f = dec->piv_coeffs[r2 * V + sv];
                    if (f != 0u) {
                        uint8_t* p2 = dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes;
                        ensure_slot_watermark(fk, p2, P, dec->piv_qsimd[r2], rec_qs);
                        slot_mul_add_1(fk, *dec->kt, p2, dst_pl, P, f, rec_qs);
                        piv_set_coeff(dec, r2, sv, 0u);
                    }
                }

                piv_clear_row(dec, r);
                free_var_entry(dec, sv);
                progress = true;
            }
        }
    }
    if (saw_inconsistent) return SERVAL_STATUS_INCONSISTENT_EQUATION;
    if (saw_need_drain) return SERVAL_STATUS_NEED_DRAIN;
    return SERVAL_STATUS_OK;
}

[[nodiscard]] serval_status_t substitute_known_source_into_pivots(UepDecoder* dec,
                                                                  uint32_t var_idx,
                                                                  const uint8_t* src_planar,
                                                                  uint16_t src_qsimd,
                                                                  uint8_t src_tier = 0u) noexcept {
    const uint32_t U = dec->layout.u_cap;
    const uint32_t V = dec->layout.v_max;
    const size_t P = dec->layout.plane_stride;
    const UepFieldKind fk = dec->layout.fk;

    bool demoted_stage1 = false;
    for (uint32_t r = 0u; r < U; ++r) {
        if (dec->piv_used[r] == 0u) continue;
        const uint32_t f = dec->piv_coeffs[r * V + var_idx];
        if (f != 0u) {
            if (src_tier > 0u && dec->piv_stage[r] == 1u) {
                dec->piv_stage[r] = 2u;
                demoted_stage1 = true;
            }
            uint8_t* pr_pl = dec->piv_planar + static_cast<size_t>(r) * dec->layout.slot_bytes;
            ensure_slot_watermark(fk, pr_pl, P, dec->piv_qsimd[r], src_qsimd);
            slot_mul_add_1(fk, *dec->kt, pr_pl, src_planar, P, f, src_qsimd);
            piv_set_coeff(dec, r, var_idx, 0u);
        }
    }
    if (demoted_stage1) {
        for (uint32_t u = 0u; u < V; ++u) {
            if (u == var_idx || dec->var_used[u] == 0u || dec->var_is_h[u] == 0u) continue;
            bool any_st1 = false;
            for (uint32_t r = 0u; r < U; ++r) {
                if (dec->piv_used[r] != 0u && dec->piv_stage[r] == 1u && dec->piv_coeffs[r * V + u] != 0u) {
                    any_st1 = true;
                    break;
                }
            }
            if (!any_st1) dec->var_is_h[u] = 0u;
        }
    }

    const int32_t old_piv = dec->var_piv[var_idx];
    free_var_entry(dec, var_idx);

    if (old_piv >= 0) {
        const uint32_t pr = static_cast<uint32_t>(old_piv);
        dec->piv_lead[pr] = -1;

        for (uint32_t j = 0u; j < V; ++j) {
            const uint32_t f = dec->piv_coeffs[pr * V + j];
            if (f != 0u && dec->var_piv[j] >= 0 && static_cast<uint32_t>(dec->var_piv[j]) != pr) {
                const uint32_t er = static_cast<uint32_t>(dec->var_piv[j]);
                uint64_t* erm = piv_mask_row(dec, er);
                for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                    uint64_t w = erm[wi];
                    const uint32_t base = wi << 6u;
                    while (w != 0u) {
                        const uint32_t u = base + serval::baseline_ctz64(w);
                        w &= (w - 1ULL);
                        const uint32_t nv =
                            dec->piv_coeffs[pr * V + u] ^ field_mul(fk, f, dec->piv_coeffs[er * V + u]);
                        piv_set_coeff(dec, pr, u, nv);
                    }
                }
                dec->piv_is_xor[pr] = 0u;
                uint8_t* pr_pl = dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes;
                ensure_slot_watermark(fk, pr_pl, P, dec->piv_qsimd[pr], dec->piv_qsimd[er]);
                slot_mul_add_1(fk, *dec->kt, pr_pl,
                               dec->piv_planar + static_cast<size_t>(er) * dec->layout.slot_bytes,
                               P, f, dec->piv_qsimd[er]);
            }
        }

        const int32_t new_lead = select_pivot_col_schur(
            dec, dec->piv_coeffs + static_cast<size_t>(pr) * V, dec->piv_stage[pr] == 1u);
        if (new_lead < 0) {
            const uint8_t* pr_pl = dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes;
            const bool zero_rhs = is_slot_all_zero(fk, pr_pl, P, dec->piv_qsimd[pr]);
            piv_clear_row(dec, pr);
            if (!zero_rhs) {
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        } else {
            const uint32_t nl = static_cast<uint32_t>(new_lead);
            const uint32_t lead_cf = dec->piv_coeffs[pr * V + nl];
            if (lead_cf != 1u) {
                const uint32_t inv = field_inv(fk, lead_cf);
                uint64_t* prm = piv_mask_row(dec, pr);
                for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                    uint64_t w = prm[wi];
                    const uint32_t base = wi << 6u;
                    while (w != 0u) {
                        const uint32_t u = base + serval::baseline_ctz64(w);
                        w &= (w - 1ULL);
                        dec->piv_coeffs[pr * V + u] = field_mul(fk, dec->piv_coeffs[pr * V + u], inv);
                    }
                }
                dec->piv_is_xor[pr] = 0u;
                slot_scale_inplace(fk, *dec->kt,
                                   dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                                   P, inv, dec->piv_qsimd[pr]);
            }
            uint64_t* prm = piv_mask_row(dec, pr);
            for (uint32_t r2 = 0u; r2 < U; ++r2) {
                if (r2 == pr || dec->piv_used[r2] == 0u) continue;
                const uint32_t f = dec->piv_coeffs[r2 * V + nl];
                if (f != 0u) {
                    for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                        uint64_t w = prm[wi];
                        const uint32_t base = wi << 6u;
                        while (w != 0u) {
                            const uint32_t u = base + serval::baseline_ctz64(w);
                            w &= (w - 1ULL);
                            const uint32_t prod = (dec->piv_is_xor[pr] != 0u)
                                                      ? f
                                                      : field_mul(fk, f, dec->piv_coeffs[pr * V + u]);
                            piv_set_coeff(dec, r2, u, dec->piv_coeffs[r2 * V + u] ^ prod);
                        }
                    }
                    dec->piv_is_xor[r2] = 0u;
                    uint8_t* p2 = dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes;
                    ensure_slot_watermark(fk, p2, P, dec->piv_qsimd[r2], dec->piv_qsimd[pr]);
                    slot_mul_add_1(fk, *dec->kt, p2,
                                   dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                                   P, f, dec->piv_qsimd[pr]);
                }
            }
            dec->piv_lead[pr] = new_lead;
            dec->var_piv[nl] = static_cast<int32_t>(pr);
        }
    }
    return harvest_determined_variables(dec);
}

}  // namespace

serval_status_t uep_decoder_workspace_bytes(const serval_v2_options_t* opts,
                                            size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    DecLayout lay{};
    if (!compute_dec_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    *out_bytes = lay.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_create(const serval_v2_options_t* opts,
                                   void* workspace,
                                   size_t workspace_bytes,
                                   UepDecoder** out_dec) noexcept {
    if (opts == nullptr || workspace == nullptr || out_dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_dec = nullptr;
    if (!is_aligned_64(workspace)) return SERVAL_STATUS_BAD_ALIGNMENT;
    DecLayout lay{};
    if (!compute_dec_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    if (workspace_bytes < lay.total_bytes) return SERVAL_STATUS_WORKSPACE_TOO_SMALL;

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) return kst;

    auto* base = static_cast<uint8_t*>(workspace);
    std::memset(base, 0, lay.total_bytes);
    auto* dec = ::new (static_cast<void*>(base)) UepDecoder{};
    dec->magic = kUepDecMagicTag;
    dec->workspace_base = workspace;
    dec->workspace_bytes = workspace_bytes;
    dec->opts = *opts;
    dec->kt = kt;
    dec->layout = lay;
    dec->session_epoch = opts->session_epoch;

    dec->ring_planar = start_trivial_array<uint8_t>(base + lay.off_ring_planar,
                                                    static_cast<size_t>(lay.ring_cap) * lay.slot_bytes);
    dec->piv_planar = start_trivial_array<uint8_t>(base + lay.off_piv_planar,
                                                   static_cast<size_t>(lay.u_cap) * lay.slot_bytes);
    dec->work_planar = start_trivial_array<uint8_t>(base + lay.off_work_planar, lay.slot_bytes);
    dec->scratch_planar = start_trivial_array<uint8_t>(base + lay.off_scratch_planar, lay.slot_bytes);
    dec->ring_seq = start_trivial_array<uint64_t>(base + lay.off_ring_seq, lay.ring_cap);
    dec->ring_qwire = start_trivial_array<uint16_t>(base + lay.off_ring_qwire, lay.ring_cap);
    dec->ring_qsimd = start_trivial_array<uint16_t>(base + lay.off_ring_qsimd, lay.ring_cap);
    dec->ring_actual_len = start_trivial_array<uint16_t>(base + lay.off_ring_actual_len, lay.ring_cap);
    dec->ring_var_slot = start_trivial_array<int16_t>(base + lay.off_ring_var_slot, lay.ring_cap);
    dec->ring_state = start_trivial_array<uint8_t>(base + lay.off_ring_state, lay.ring_cap);
    dec->ring_pinned = start_trivial_array<uint8_t>(base + lay.off_ring_pinned, lay.ring_cap);
    dec->ring_tier = start_trivial_array<uint8_t>(base + lay.off_ring_tier, lay.ring_cap);

    dec->var_seq = start_trivial_array<uint64_t>(base + lay.off_var_seq, lay.v_max);
    dec->var_piv = start_trivial_array<int32_t>(base + lay.off_var_piv, lay.v_max);
    dec->var_used = start_trivial_array<uint8_t>(base + lay.off_var_used, lay.v_max);
    dec->var_is_h = start_trivial_array<uint8_t>(base + lay.off_var_is_h, lay.v_max);

    dec->piv_coeffs = start_trivial_array<uint32_t>(base + lay.off_piv_coeffs,
                                                    static_cast<size_t>(lay.u_cap) * lay.v_max);
    dec->piv_row_mask = start_trivial_array<uint64_t>(base + lay.off_piv_row_mask,
                                                      static_cast<size_t>(lay.u_cap) * kMaxVWords);
    dec->piv_lead = start_trivial_array<int32_t>(base + lay.off_piv_lead, lay.u_cap);
    dec->piv_nnz = start_trivial_array<uint16_t>(base + lay.off_piv_nnz, lay.u_cap);
    dec->piv_qsimd = start_trivial_array<uint16_t>(base + lay.off_piv_qsimd, lay.u_cap);
    dec->piv_used = start_trivial_array<uint8_t>(base + lay.off_piv_used, lay.u_cap);
    dec->piv_stage = start_trivial_array<uint8_t>(base + lay.off_piv_stage, lay.u_cap);
    dec->piv_is_xor = start_trivial_array<uint8_t>(base + lay.off_piv_is_xor, lay.u_cap);

    dec->work_coeffs = start_trivial_array<uint32_t>(base + lay.off_work_coeffs, lay.v_max);
    dec->active_seqs = start_trivial_array<uint64_t>(base + lay.off_active_seqs, 256u);
    dec->known_slots = start_trivial_array<uint32_t>(base + lay.off_known_slots, 256u);
    dec->known_coeffs = start_trivial_array<uint32_t>(base + lay.off_known_coeffs, 256u);
    dec->known_coeffs16 = start_trivial_array<uint16_t>(base + lay.off_known_coeffs16, 256u);
    dec->known_coeffs8 = start_trivial_array<uint8_t>(base + lay.off_known_coeffs8, 256u);
    dec->known_ptrs = start_trivial_array<const uint8_t*>(base + lay.off_known_ptrs, 256u);
    dec->unk_seqs = start_trivial_array<uint64_t>(base + lay.off_unk_seqs, 256u);
    dec->unk_coeffs = start_trivial_array<uint32_t>(base + lay.off_unk_coeffs, 256u);
    dec->newly_bound = start_trivial_array<uint16_t>(base + lay.off_newly_bound, 256u);
    dec->promoted_h = start_trivial_array<uint16_t>(base + lay.off_promoted_h, 256u);
    dec->deliv_seq = start_trivial_array<uint64_t>(base + lay.off_deliv_seq, lay.deliv_cap);

    for (uint32_t s = 0u; s < lay.ring_cap; ++s) dec->ring_var_slot[s] = -1;
    for (uint32_t v = 0u; v < lay.v_max; ++v) dec->var_piv[v] = -1;
    for (uint32_t r = 0u; r < lay.u_cap; ++r) dec->piv_lead[r] = -1;

    *out_dec = dec;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_reset(UepDecoder* dec, uint64_t session_epoch) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag) return SERVAL_STATUS_INVALID_ARGUMENT;
    dec->session_epoch = session_epoch;
    dec->highest_seq_seen = 0u;
    dec->has_seen_any = false;
    dec->pending_harvest = false;
    dec->active_vars_cnt = 0u;
    dec->active_pivots_cnt = 0u;
    dec->deliv_head = 0u;
    dec->deliv_count = 0u;
    // Preserve dec->ring_qsimd[] and dec->work_prev_qsimd across reset(): ring_planar[] and work_planar[]
    // are not bulk-zeroed on reset, so their watermarks ensure shorter post-reset packets zero stale tail bytes.
    dec->stats = {};
    std::memset(dec->ring_qwire, 0, static_cast<size_t>(dec->layout.ring_cap) * sizeof(uint16_t));
    std::memset(dec->ring_actual_len, 0, static_cast<size_t>(dec->layout.ring_cap) * sizeof(uint16_t));
    std::memset(dec->ring_state, 0, dec->layout.ring_cap);
    std::memset(dec->ring_pinned, 0, dec->layout.ring_cap);
    std::memset(dec->ring_tier, 0, dec->layout.ring_cap);
    std::memset(dec->var_used, 0, dec->layout.v_max);
    std::memset(dec->var_is_h, 0, dec->layout.v_max);
    std::memset(
        dec->piv_coeffs,
        0,
        static_cast<size_t>(dec->layout.u_cap) * dec->layout.v_max * sizeof(uint32_t));
    std::memset(dec->piv_row_mask, 0, static_cast<size_t>(dec->layout.u_cap) * kMaxVWords * sizeof(uint64_t));
    std::memset(dec->piv_nnz, 0, static_cast<size_t>(dec->layout.u_cap) * sizeof(uint16_t));
    std::memset(dec->piv_qsimd, 0, static_cast<size_t>(dec->layout.u_cap) * sizeof(uint16_t));
    std::memset(dec->piv_used, 0, dec->layout.u_cap);
    std::memset(dec->piv_stage, 0, dec->layout.u_cap);
    std::memset(dec->piv_is_xor, 0, dec->layout.u_cap);
    for (uint32_t s = 0u; s < dec->layout.ring_cap; ++s) dec->ring_var_slot[s] = -1;
    for (uint32_t v = 0u; v < dec->layout.v_max; ++v) dec->var_piv[v] = -1;
    for (uint32_t r = 0u; r < dec->layout.u_cap; ++r) dec->piv_lead[r] = -1;
    return SERVAL_STATUS_OK;
}

void uep_decoder_destroy(UepDecoder* dec) noexcept {
    if (dec != nullptr && dec->magic == kUepDecMagicTag) {
        dec->magic = 0u;
    }
}

serval_status_t uep_decoder_add_source(UepDecoder* dec,
                                       uint64_t seq,
                                       const uint8_t* data,
                                       size_t data_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag ||
        data == nullptr || seq == std::numeric_limits<uint64_t>::max() ||
        uep_is_separate_tier(dec->opts)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes == 0u || data_bytes > dec->opts.packet_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteSpan sp_ws{}, sp_in{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(data, data_bytes, sp_in) ||
        spans_overlap(sp_ws, sp_in)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (uep_has_tier_byte(dec->opts) && data[0] > 2u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint64_t keep_span = static_cast<uint64_t>(dec->opts.w) + dec->opts.reorder_capacity;
    const uint64_t max_jump = decoder_max_forward_jump(dec, keep_span);
    if (!dec->has_seen_any) {
        if (seq < dec->opts.source_id) {
            dec->stats.late_packets_dropped += 1u;
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
        if ((seq - dec->opts.source_id) > max_jump) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    } else if (seq > dec->highest_seq_seen && (seq - dec->highest_seq_seen) > max_jump) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    uint32_t existing_slot = 0u;
    if (ring_has_seq(dec, seq, existing_slot)) {
        uint16_t tmp_qw = 0u;
        pack_logical_to_slot(dec->layout.fk, dec->work_planar, dec->layout.plane_stride,
                             dec->work_prev_qsimd, data, static_cast<uint16_t>(data_bytes), tmp_qw);
        const uint16_t eqs = dec->ring_qsimd[existing_slot];
        const uint8_t* eslot =
            dec->ring_planar + static_cast<size_t>(existing_slot) * dec->layout.slot_bytes;
        bool same = (dec->ring_qwire[existing_slot] == tmp_qw);
        if (same) {
            if (dec->layout.fk == UepFieldKind::Gf32) {
                const size_t P = dec->layout.plane_stride;
                for (uint32_t p = 0u; p < 4u; ++p) {
                    if (std::memcmp(eslot + p * P, dec->work_planar + p * P, eqs) != 0) same = false;
                }
            } else if (dec->layout.fk == UepFieldKind::Gf16) {
                const size_t P = dec->layout.plane_stride;
                same = (std::memcmp(eslot, dec->work_planar, eqs) == 0) &&
                       (std::memcmp(eslot + P, dec->work_planar + P, eqs) == 0);
            } else {
                same = (std::memcmp(eslot, dec->work_planar, eqs) == 0);
            }
        }
        if (!same) {
            dec->stats.inconsistent_rejected += 1u;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        return SERVAL_STATUS_DUPLICATE_PACKET;
    }

    if (dec->has_seen_any && seq <= dec->highest_seq_seen) {
        if (dec->highest_seq_seen > keep_span && seq < dec->highest_seq_seen - keep_span) {
            dec->stats.late_packets_dropped += 1u;
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
    }

    if (ring_slot_blocked_by_pin(dec, seq) ||
        (dec->deliv_count > 0u && dec->deliv_count + dec->layout.u_cap >= dec->layout.deliv_cap)) {
        return SERVAL_STATUS_NEED_DRAIN;
    }

    if (!dec->has_seen_any || seq > dec->highest_seq_seen) {
        dec->highest_seq_seen = seq;
        dec->has_seen_any = true;
        if (seq > keep_span) {
            project_expired_vars(dec, seq - keep_span);
        }
    }

    const uint32_t sl = static_cast<uint32_t>(seq) & dec->layout.ring_mask;
    uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(sl) * dec->layout.slot_bytes;
    uint16_t qw = 0u;
    pack_logical_to_slot(
        dec->layout.fk, dst_pl, dec->layout.plane_stride, dec->ring_qsimd[sl],
        data, static_cast<uint16_t>(data_bytes), qw);
    dec->ring_seq[sl] = seq;
    dec->ring_qwire[sl] = qw;
    dec->ring_actual_len[sl] = static_cast<uint16_t>(data_bytes);
    dec->ring_tier[sl] = (uep_has_tier_byte(dec->opts)) ? data[0] : 0u;
    dec->ring_state[sl] = 1u;

    const int32_t v_idx = find_var_slot(dec, seq);
    if (v_idx >= 0) {
        return substitute_known_source_into_pivots(
            dec, static_cast<uint32_t>(v_idx), dst_pl, dec->ring_qsimd[sl], dec->ring_tier[sl]);
    }
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_add_repair(UepDecoder* dec,
                                       uint64_t repair_ord,
                                       uint64_t newest_seq,
                                       const uint8_t* wire_data,
                                       size_t wire_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || wire_data == nullptr ||
        newest_seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_in{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(wire_data, wire_bytes, sp_in) ||
        spans_overlap(sp_ws, sp_in)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    uint32_t ord31 = 0u;
    uint32_t directive = 0u;
    uint8_t custom_span = 0u;
    uint16_t qwire_cap = 0u;
    if (!validate_and_split_repair_ord(repair_ord, ord31, directive, custom_span, qwire_cap)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    (void)directive;
    (void)custom_span;
    (void)qwire_cap;

    if (wire_bytes < kUepWireHeaderBytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const UepFieldKind fk = dec->layout.fk;
    const uint8_t expected_family = field_kind_to_family(fk);
    const bool has_prefix_tier = (uep_has_tier_byte(dec->opts));
    const uint8_t hdr_mode = wire_data[0];
    const bool non_h_scope = ((hdr_mode & kUepHdrFallbackNonH) != 0u);
    const bool explicit_h_only = ((hdr_mode & kUepHdrExplicitHOnly) != 0u);
    const uint8_t sub_mode = static_cast<uint8_t>(hdr_mode & 0x03u);
    if ((hdr_mode & 0xF0u) != expected_family ||
        sub_mode > kUepSubAnchor48 ||
        (explicit_h_only && non_h_scope) ||
        ((explicit_h_only || non_h_scope) && !has_prefix_tier)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint8_t epoch8 = wire_data[1];
    if (epoch8 != static_cast<uint8_t>(dec->session_epoch & 0xFFu)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint16_t q_wire = load_le16_u(wire_data + 2u);
    const uint16_t win_span = load_le16_u(wire_data + 4u);
    const uint64_t mask_or_runs = load_le64_u(wire_data + 6u);
    const uint16_t got_crc = load_le16_u(wire_data + 14u);
    const uint16_t exp_crc = compute_uep_hdr_crc16(
        wire_data, dec->opts.coding_law, dec->session_epoch, repair_ord, newest_seq);
    if (got_crc != exp_crc) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    if (win_span == 0u || win_span > dec->opts.w || static_cast<uint64_t>(win_span - 1u) > newest_seq) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint16_t q_min = min_legal_qwire(fk);
    const uint16_t q_max = max_legal_qwire(fk, uep_max_slot_bytes(dec->opts));
    const size_t unit_b = field_kind_unit_bytes(fk);
    if (q_wire < q_min || q_wire > q_max ||
        wire_bytes != kUepWireHeaderBytes + unit_b * static_cast<size_t>(q_wire)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint64_t keep_span = static_cast<uint64_t>(dec->opts.w) + dec->opts.reorder_capacity;
    const uint64_t max_jump = decoder_max_forward_jump(dec, keep_span);
    if (!dec->has_seen_any) {
        if (newest_seq < dec->opts.source_id) {
            dec->stats.late_packets_dropped += 1u;
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
        if ((newest_seq - dec->opts.source_id) > max_jump) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    } else {
        if (newest_seq > dec->highest_seq_seen &&
            (newest_seq - dec->highest_seq_seen) > max_jump) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (dec->highest_seq_seen > keep_span && newest_seq < dec->highest_seq_seen - keep_span) {
            dec->stats.late_packets_dropped += 1u;
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
    }

    const uint64_t win_start = newest_seq - static_cast<uint64_t>(win_span - 1u);
    uint32_t n_active = 0u;
    if (sub_mode == kUepSubAll) {
        if (mask_or_runs != 0ULL) return SERVAL_STATUS_INVALID_ARGUMENT;
        for (uint32_t i = 0u; i < win_span; ++i) dec->active_seqs[n_active++] = win_start + i;
    } else if (sub_mode == kUepSubMask64) {
        if (win_span > 64u || mask_or_runs == 0ULL) return SERVAL_STATUS_INVALID_ARGUMENT;
        if (win_span < 64u && (mask_or_runs >> win_span) != 0ULL) return SERVAL_STATUS_INVALID_ARGUMENT;
        for (uint32_t i = 0u; i < win_span; ++i) {
            if (((mask_or_runs >> i) & 1ULL) != 0ULL) {
                dec->active_seqs[n_active++] = win_start + i;
            }
        }
    } else if (sub_mode == kUepSubRuns4) {
        uint8_t rbytes[8]{};
        store_le64(rbytes, mask_or_runs);
        bool saw_empty = false;
        uint32_t prev_end = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t roff = rbytes[2u * r + 0u];
            const uint32_t rlen = rbytes[2u * r + 1u];
            if (rlen == 0u) {
                if (roff != 0u) return SERVAL_STATUS_INVALID_ARGUMENT;
                saw_empty = true;
                continue;
            }
            if (saw_empty) return SERVAL_STATUS_INVALID_ARGUMENT;
            if (r > 0u && roff <= prev_end) return SERVAL_STATUS_INVALID_ARGUMENT;
            if (roff + rlen > win_span || n_active + rlen > 256u) return SERVAL_STATUS_INVALID_ARGUMENT;
            for (uint32_t k = 0u; k < rlen; ++k) {
                dec->active_seqs[n_active++] = win_start + roff + k;
            }
            prev_end = roff + rlen;
        }
        if (n_active == 0u) return SERVAL_STATUS_INVALID_ARGUMENT;
    } else {
        const uint32_t anchor_off = static_cast<uint32_t>(mask_or_runs & 0xFFu);
        const uint32_t span48 = static_cast<uint32_t>((mask_or_runs >> 8u) & 0xFFu);
        const uint64_t mask48 = mask_or_runs >> 16u;
        if (span48 == 0u || span48 > 48u || anchor_off + span48 > win_span) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (mask48 == 0ULL || (span48 < 48u && (mask48 >> span48) != 0ULL)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if ((mask48 & 1ULL) == 0ULL || ((mask48 >> (span48 - 1u)) & 1ULL) == 0ULL) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        for (uint32_t k = 0u; k < span48; ++k) {
            if (((mask48 >> k) & 1ULL) != 0ULL) {
                dec->active_seqs[n_active++] = win_start + anchor_off + k;
            }
        }
    }

    if (dec->deliv_count > 0u && dec->deliv_count + dec->layout.u_cap >= dec->layout.deliv_cap) {
        return SERVAL_STATUS_NEED_DRAIN;
    }

    const uint64_t cand_highest =
        (!dec->has_seen_any || newest_seq > dec->highest_seq_seen) ? newest_seq : dec->highest_seq_seen;
    const uint64_t cand_min_keep = (cand_highest > keep_span) ? (cand_highest - keep_span) : 0u;

    uint32_t n_known = 0u;
    uint32_t n_unk = 0u;
    uint32_t new_vars_needed = 0u;
    bool any_known_non_h = false;
    uint8_t known_pos[256];
    uint8_t unk_pos[256];
    const uint32_t r_sr = (fk == UepFieldKind::Gf8Sr) ? ((dec->opts.attempt == 6u) ? 6u : 4u) : 0u;
    const uint32_t gf8_row_label =
        (fk == UepFieldKind::Gf8Cauchy) ? (ord31 % 15u) : ((fk == UepFieldKind::Gf8Sr) ? (ord31 % r_sr) : 0u);

    // O6/O7: Classify known vs unknown in O(n_active) O(1) direct-mapped lookups BEFORE evaluating
    // any GF(2^32)/GF(2^16) field inversions, so n_unk == 0 early-out executes 0 inversions!
    for (uint32_t i = 0u; i < n_active; ++i) {
        const uint64_t s_seq = dec->active_seqs[i];
        uint32_t rsl = 0u;
        if (ring_has_seq(dec, s_seq, rsl)) {
            if (dec->ring_qwire[rsl] > q_wire) {
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            if (dec->ring_tier[rsl] > 0u) any_known_non_h = true;
            dec->known_slots[n_known] = rsl;
            dec->known_ptrs[n_known] =
                dec->ring_planar + static_cast<size_t>(rsl) * dec->layout.slot_bytes;
            known_pos[n_known] = static_cast<uint8_t>(i);
            ++n_known;
        } else {
            if (s_seq < cand_min_keep) {
                dec->stats.late_packets_dropped += 1u;
                return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
            }
            if (ring_slot_blocked_by_pin(dec, s_seq)) {
                return SERVAL_STATUS_NEED_DRAIN;
            }
            if (find_var_slot(dec, s_seq) < 0) {
                ++new_vars_needed;
            }
            dec->unk_seqs[n_unk] = s_seq;
            unk_pos[n_unk] = static_cast<uint8_t>(i);
            ++n_unk;
        }
    }

    (void)new_vars_needed;
    if (explicit_h_only && any_known_non_h) {
        dec->stats.inconsistent_rejected += 1u;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }
    auto commit_frontier = [&](const uint32_t* preserve_coeffs = nullptr) noexcept {
        if (!dec->has_seen_any || newest_seq > dec->highest_seq_seen) {
            dec->highest_seq_seen = newest_seq;
            dec->has_seen_any = true;
        }
        if (cand_min_keep > 0u) {
            project_expired_vars(dec, cand_min_keep, preserve_coeffs);
        }
    };

    const bool strict_known = ((dec->opts.flags & SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK) != 0u);
    if (n_unk == 0u && !strict_known) {
        commit_frontier();
        dec->stats.early_out_zero_unknown += 1u;
        dec->stats.dependent_repairs += 1u;
        return SERVAL_STATUS_DEPENDENT_REPAIR;
    }

    auto eval_active_coeff = [&](uint32_t pos_i, uint64_t s_seq) noexcept -> uint32_t {
        if (fk == UepFieldKind::Gf32) {
            return uep_cauchy_coeff_gf32(dec->session_epoch, ord31, s_seq);
        }
        if (fk == UepFieldKind::Gf16) {
            return uep_cauchy_coeff_gf16(dec->session_epoch, ord31, s_seq);
        }
        if (fk == UepFieldKind::Gf8Cauchy) {
            return uep_norm_cauchy_coeff_gf8(gf8_row_label, s_seq);
        }
        const uint32_t deg_d = (n_active - 1u) - pos_i;
        return (r_sr == 4u) ? kSrRem.g4[gf8_row_label][deg_d] : kSrRem.g6[gf8_row_label][deg_d];
    };

    const bool is_xor_row_gf8 = (fk == UepFieldKind::Gf8Cauchy && gf8_row_label == 0u);
    if (!is_xor_row_gf8) {
        for (uint32_t k = 0u; k < n_known; ++k) {
            const uint32_t pos_i = known_pos[k];
            dec->known_coeffs[k] = eval_active_coeff(pos_i, dec->active_seqs[pos_i]);
        }
    }
    for (uint32_t u = 0u; u < n_unk; ++u) {
        dec->unk_coeffs[u] = is_xor_row_gf8 ? 1u : eval_active_coeff(unk_pos[u], dec->unk_seqs[u]);
    }

    const size_t P = dec->layout.plane_stride;
    const uint16_t base_qsimd = [&]() noexcept -> uint16_t {
        uint16_t q = static_cast<uint16_t>(round_qwire_to_qsimd(q_wire, P));
        for (uint32_t i = 0u; i < n_known; ++i) {
            const uint16_t sqs = dec->ring_qsimd[dec->known_slots[i]];
            if (sqs > q) q = sqs;
        }
        return q;
    }();
    const uint8_t* body = wire_data + kUepWireHeaderBytes;

    // R43-P2-4 & R44-P1-3: Derive H-only scope strictly from CRC-16-authenticated wire hdr_mode
    // (`kUepHdrExplicitHOnly = 0x04u`), while keeping conservative Full classification for legacy unmarked
    // multi-variable `kUepSubAll && n_known == 0` descriptors (and resolving unmarked `n_unk == 1` singletons
    // from their validated raw singleton tier in the precheck below BEFORE Stage-2 repivoting!).
    bool is_h_scoped =
        has_prefix_tier &&
        (explicit_h_only || (!non_h_scope && !any_known_non_h && !(sub_mode == kUepSubAll && n_known == 0u)));

    const uint32_t U_all = dec->layout.u_cap;
    const uint32_t V_all = dec->layout.v_max;
    // Reuse dead workspace scratch (dec->newly_bound [512 B] & dec->active_seqs [2048 B], unused after coeff eval)
    // so transactional snapshot adds +0 B workspace and +0 B stack frame (< 3 KiB .su)!
    uint16_t* const orig_piv_qsimd = dec->newly_bound;
    uint8_t* const snap_bytes = reinterpret_cast<uint8_t*>(dec->active_seqs);
    uint8_t* const orig_piv_used = snap_bytes;
    uint8_t* const strike_piv_used = snap_bytes + 256u;
    uint8_t* const orig_piv_is_xor = snap_bytes + 512u;
    for (uint32_t r = 0u; r < U_all; ++r) {
        orig_piv_used[r] = dec->piv_used[r];
        strike_piv_used[r] = dec->piv_used[r];
        orig_piv_is_xor[r] = dec->piv_is_xor[r];
        orig_piv_qsimd[r] = dec->piv_qsimd[r];
    }
    uint64_t evict_hide_mask[4]{};
    bool has_hidden_evictions = false;

    for (uint32_t evict_attempt = 0u; evict_attempt < 2u; ++evict_attempt) {
        uint16_t cur_qsimd = base_qsimd;
        if (fk == UepFieldKind::Gf32) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                std::memcpy(dec->work_planar + p * P, body + p * q_wire, q_wire);
                if (cur_qsimd > q_wire) {
                    std::memset(dec->work_planar + p * P + q_wire, 0, static_cast<size_t>(cur_qsimd - q_wire));
                }
            }
            if (n_known > 0u) {
                fused_dot_1dst_gf32(*dec->kt, dec->work_planar, dec->known_ptrs, dec->known_coeffs,
                                    n_known, P, cur_qsimd, /*accumulate=*/true);
            }
        } else if (fk == UepFieldKind::Gf16) {
            for (uint32_t p = 0u; p < 2u; ++p) {
                std::memcpy(dec->work_planar + p * P, body + p * q_wire, q_wire);
                if (cur_qsimd > q_wire) {
                    std::memset(dec->work_planar + p * P + q_wire, 0, static_cast<size_t>(cur_qsimd - q_wire));
                }
            }
            if (n_known > 0u) {
                uint16_t* c16 = dec->known_coeffs16;
                for (uint32_t i = 0u; i < n_known; ++i) c16[i] = static_cast<uint16_t>(dec->known_coeffs[i]);
                fused_dot_1dst_gf16(*dec->kt, dec->work_planar, dec->known_ptrs, c16,
                                    n_known, P, cur_qsimd, /*accumulate=*/true);
            }
        } else {
            std::memcpy(dec->work_planar, body, q_wire);
            if (cur_qsimd > q_wire) {
                std::memset(dec->work_planar + q_wire, 0, static_cast<size_t>(cur_qsimd - q_wire));
            }
            if (n_known > 0u) {
                const bool is_xor_row = is_xor_row_gf8;
                uint8_t* c8 = dec->known_coeffs8;
                if (!is_xor_row) {
                    for (uint32_t i = 0u; i < n_known; ++i) c8[i] = static_cast<uint8_t>(dec->known_coeffs[i]);
                }
                fused_dot_1dst_gf8(*dec->kt, dec->work_planar, dec->known_ptrs, c8,
                                   n_known, cur_qsimd, /*accumulate=*/true, is_xor_row);
            }
        }
        dec->work_prev_qsimd = cur_qsimd;

        if (n_unk == 0u) {
            if (!is_slot_all_zero(fk, dec->work_planar, P, cur_qsimd)) {
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            commit_frontier();
            dec->stats.dependent_repairs += 1u;
            return SERVAL_STATUS_DEPENDENT_REPAIR;
        }

        // R43-P1-1, R43-P2-4 & R44-P1-3: Raw n_unk == 1 self-consistency precheck BEFORE touching any pivot!
        // A malformed raw singleton fails on its own (never attributing strikes or evicting valid pivots), and
        // for legacy unmarked singletons (`!non_h_scope && !explicit_h_only`) its validated raw tier resolves
        // ambiguous all-window `n_known == 0` H-only scope BEFORE Stage-2 repivoting!
        if (evict_attempt == 0u && n_unk == 1u) {
            copy_slot_active(fk, dec->scratch_planar, dec->work_planar, P, cur_qsimd);
            if (dec->unk_coeffs[0] != 1u) {
                slot_scale_inplace(fk, *dec->kt, dec->scratch_planar, P, field_inv(fk, dec->unk_coeffs[0]), cur_qsimd);
            }
            size_t raw_actual_b = 0u;
            if (!validate_and_unpack_slot(fk, dec->scratch_planar, P, cur_qsimd,
                                          uep_max_slot_bytes(dec->opts), has_prefix_tier,
                                          nullptr, 0u, raw_actual_b)) {
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            if (has_prefix_tier) {
                const uint8_t raw_tier = extract_packed_slot_tier(fk, dec->scratch_planar, P);
                if (is_h_scoped && raw_tier != 0u) {
                    dec->stats.inconsistent_rejected += 1u;
                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                }
                if (!non_h_scope && !any_known_non_h && raw_tier == 0u) {
                    is_h_scoped = true;
                }
            }
        }

        const uint32_t V = V_all;
        const uint32_t U = U_all;
        std::memset(dec->work_coeffs, 0, static_cast<size_t>(V) * sizeof(uint32_t));

        uint32_t repiv_log[256];
        uint32_t n_repiv = 0u;
        uint32_t n_promoted_h = 0u;
        uint8_t new_unk_idx[256];
        uint32_t n_new_unk = 0u;

        auto record_and_repivot = [&](uint32_t pr, uint32_t new_lead, uint8_t new_stage) noexcept {
            const uint32_t old_ld = static_cast<uint32_t>(dec->piv_lead[pr]);
            const uint8_t old_st = dec->piv_stage[pr];
            repiv_log[n_repiv++] =
                (pr & 0xFFu) | ((old_ld & 0xFFFFu) << 8u) | (static_cast<uint32_t>(old_st) << 24u);
            if (new_lead != old_ld) {
                repivot_row_to_col(dec, pr, new_lead);
            }
            dec->piv_stage[pr] = new_stage;
        };

        auto rollback_tentative = [&]() noexcept {
            while (n_repiv > 0u) {
                const uint32_t rec = repiv_log[--n_repiv];
                const uint32_t pr = rec & 0xFFu;
                const uint32_t old_ld = (rec >> 8u) & 0xFFFFu;
                const uint8_t old_st = static_cast<uint8_t>(rec >> 24u);
                if (dec->piv_used[pr] != 0u) {
                    if (dec->piv_lead[pr] != static_cast<int32_t>(old_ld)) {
                        repivot_row_to_col(dec, pr, old_ld);
                    }
                    dec->piv_stage[pr] = old_st;
                }
            }
            // R43-P2-1: Restore pre-repivot piv_is_xor flags and piv_qsimd watermarks on all non-hidden rows!
            for (uint32_t r = 0u; r < U; ++r) {
                if (((evict_hide_mask[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) {
                    dec->piv_is_xor[r] = orig_piv_is_xor[r];
                    dec->piv_qsimd[r] = orig_piv_qsimd[r];
                }
            }
            for (uint32_t k = 0u; k < n_promoted_h; ++k) {
                const uint32_t pv = dec->promoted_h[k];
                if (dec->var_used[pv] != 0u) dec->var_is_h[pv] = 0u;
            }
            n_promoted_h = 0u;
        };

        auto abort_all_tentative = [&](bool commit_first_strikes) noexcept {
            rollback_tentative();
            for (uint32_t r = 0u; r < U; ++r) {
                const bool was_hidden = (((evict_hide_mask[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
                dec->piv_used[r] = (commit_first_strikes && !has_hidden_evictions) ? strike_piv_used[r] : orig_piv_used[r];
                dec->piv_is_xor[r] = orig_piv_is_xor[r];
                dec->piv_qsimd[r] = orig_piv_qsimd[r];
                if (was_hidden) {
                    const int32_t ld = dec->piv_lead[r];
                    if (ld >= 0 && static_cast<uint32_t>(ld) < V) {
                        dec->var_piv[ld] = static_cast<int32_t>(r);
                    }
                }
            }
        };

        auto commit_pending_evictions = [&](const uint32_t* preserve_coeffs) noexcept {
            for (uint32_t r = 0u; r < U; ++r) {
                if (((evict_hide_mask[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL) {
                    dec->piv_used[r] = orig_piv_used[r];
                    piv_clear_row(dec, r);
                    dec->stats.poisoned_pivots_evicted += 1u;
                } else if (dec->piv_used[r] != 0u) {
                    dec->piv_used[r] = strike_piv_used[r];
                }
            }
            if (has_hidden_evictions) {
                for (uint32_t v = 0u; v < V; ++v) {
                    if (dec->var_used[v] != 0u && dec->var_piv[v] < 0 &&
                        (preserve_coeffs == nullptr || preserve_coeffs[v] == 0u) &&
                        !var_referenced_by_any_pivot(dec, v)) {
                        free_var_entry(dec, v);
                    }
                }
            }
        };

        // R42-P1-2: Reversible pre-projection basis isolation — repivot any live-leading pivot row
        // containing an expiring variable (< cand_min_keep) onto that expiring variable WITHOUT
        // dropping equations or advancing highest_seq_seen until admission succeeds!
        if (cand_min_keep > 0u) {
            for (uint32_t v = 0u; v < V; ++v) {
                if (dec->var_used[v] == 0u || dec->var_seq[v] >= cand_min_keep || dec->var_piv[v] >= 0) {
                    continue;
                }
                for (uint32_t r = 0u; r < U; ++r) {
                    if (dec->piv_used[r] == 0u || dec->piv_coeffs[r * V + v] == 0u) continue;
                    const int32_t r_ld = dec->piv_lead[r];
                    if (r_ld >= 0 && dec->var_seq[r_ld] < cand_min_keep) continue;
                    record_and_repivot(r, v, dec->piv_stage[r]);
                    break;
                }
            }
        }

        // Map existing unknowns into work_coeffs[0..V-1] while keeping brand-new unknowns in new_unk_idx[]
        // so zero var_* slots are mutated prior to admission (even under active_vars_cnt == V).
        for (uint32_t i = 0u; i < n_unk; ++i) {
            const uint64_t s_seq = dec->unk_seqs[i];
            const int32_t vi = find_var_slot(dec, s_seq);
            if (vi < 0) {
                new_unk_idx[n_new_unk++] = static_cast<uint8_t>(i);
            } else {
                if (is_h_scoped && dec->var_is_h[vi] == 0u) {
                    dec->var_is_h[vi] = 1u;
                    dec->promoted_h[n_promoted_h++] = static_cast<uint16_t>(vi);
                }
                dec->work_coeffs[vi] ^= dec->unk_coeffs[i];
            }
        }

        // R42-P1-1: Transactionally repivot any Stage-2 (`Full`) pivot leading on a referenced H variable
        // onto an available L free variable BEFORE forward elimination so saturated H singletons recover
        // directly instead of eliminating into L+L and failing with CAPACITY_EXCEEDED!
        if (is_h_scoped) {
            for (uint32_t v = 0u; v < V; ++v) {
                if (dec->work_coeffs[v] == 0u || dec->var_piv[v] < 0) continue;
                const uint32_t pr = static_cast<uint32_t>(dec->var_piv[v]);
                if (dec->piv_used[pr] == 0u || dec->piv_stage[pr] != 2u) continue;
                int32_t alt_l = -1;
                uint64_t* prm = piv_mask_row(dec, pr);
                for (uint32_t wi = 0u; wi < dec->layout.v_words && alt_l < 0; ++wi) {
                    uint64_t w = prm[wi];
                    const uint32_t base = wi << 6u;
                    while (w != 0u) {
                        const uint32_t u = base + serval::baseline_ctz64(w);
                        w &= (w - 1ULL);
                        if (u != v && dec->var_is_h[u] == 0u && dec->var_piv[u] < 0) {
                            alt_l = static_cast<int32_t>(u);
                            break;
                        }
                    }
                }
                if (alt_l >= 0) {
                    record_and_repivot(pr, static_cast<uint32_t>(alt_l), 2u);
                } else {
                    record_and_repivot(pr, v, 1u);
                }
            }
        }

        uint64_t elim_piv_mask[4]{};
        auto handle_indep_clash = [&](uint32_t extra_r, bool is_dep_clash = false) noexcept -> bool {
            rollback_tentative();
            if (evict_attempt > 0u) {
                return false;
            }
            if (extra_r < U) {
                elim_piv_mask[extra_r >> 6u] |= (uint64_t{1u} << (extra_r & 63u));
            }
            bool evicted_any = false;
            for (uint32_t r = 0u; r < U; ++r) {
                if (dec->piv_used[r] == 0u) continue;
                if (((elim_piv_mask[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) continue;
                const uint8_t indep_state = static_cast<uint8_t>(orig_piv_used[r] & 0x0Fu);
                const uint8_t dep_strikes = static_cast<uint8_t>(orig_piv_used[r] >> 4u);
                const bool should_evict = is_dep_clash ? (dep_strikes >= 1u) : (indep_state >= 2u);
                if (should_evict) {
                    evict_hide_mask[r >> 6u] |= (uint64_t{1u} << (r & 63u));
                    dec->piv_used[r] = 0u;
                    const int32_t ld = dec->piv_lead[r];
                    if (ld >= 0 && static_cast<uint32_t>(ld) < V && dec->var_piv[ld] == static_cast<int32_t>(r)) {
                        dec->var_piv[ld] = -1;
                    }
                    has_hidden_evictions = true;
                    evicted_any = true;
                } else if (is_dep_clash) {
                    strike_piv_used[r] = static_cast<uint8_t>(indep_state | 0x10u);
                } else {
                    strike_piv_used[r] = static_cast<uint8_t>((dep_strikes << 4u) | 0x02u);
                }
            }
            return evicted_any;
        };

        bool row_still_xor = (fk == UepFieldKind::Gf8Cauchy && gf8_row_label == 0u);
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            for (uint32_t v = 0u; v < V; ++v) {
                const uint32_t f = dec->work_coeffs[v];
                if (f == 0u || dec->var_piv[v] < 0) continue;
                const uint32_t pr = static_cast<uint32_t>(dec->var_piv[v]);
                if (pass == 0u && dec->piv_stage[pr] != 1u) continue;
                if (pass == 1u && dec->piv_stage[pr] == 1u) continue;

                elim_piv_mask[pr >> 6u] |= (uint64_t{1u} << (pr & 63u));
                uint64_t* prm = piv_mask_row(dec, pr);
                for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                    uint64_t w = prm[wi];
                    const uint32_t base = wi << 6u;
                    while (w != 0u) {
                        const uint32_t u = base + serval::baseline_ctz64(w);
                        w &= (w - 1ULL);
                        const uint32_t prod = (dec->piv_is_xor[pr] != 0u)
                                                  ? f
                                                  : field_mul(fk, f, dec->piv_coeffs[pr * V + u]);
                        dec->work_coeffs[u] ^= prod;
                    }
                }
                row_still_xor = false;
                ensure_slot_watermark(fk, dec->work_planar, P, cur_qsimd, dec->piv_qsimd[pr]);
                slot_mul_add_1(fk, *dec->kt, dec->work_planar,
                               dec->piv_planar + static_cast<size_t>(pr) * dec->layout.slot_bytes,
                               P, f, dec->piv_qsimd[pr]);
            }
        }

        uint32_t existing_nnz = 0u;
        bool existing_has_l = false;
        for (uint32_t v = 0u; v < V; ++v) {
            if (dec->work_coeffs[v] != 0u) {
                ++existing_nnz;
                if (dec->var_is_h[v] == 0u) existing_has_l = true;
            }
        }
        const uint32_t work_nnz = existing_nnz + n_new_unk;
        const bool work_has_l = existing_has_l || (n_new_unk > 0u && !is_h_scoped);

        if (work_nnz == 0u) {
            if (!is_slot_all_zero(fk, dec->work_planar, P, cur_qsimd)) {
                if (handle_indep_clash(UINT32_MAX, /*is_dep_clash=*/true) && evict_attempt == 0u) {
                    continue;
                }
                abort_all_tentative(/*commit_first_strikes=*/true);
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            commit_pending_evictions(nullptr);
            commit_frontier(nullptr);
            dec->stats.dependent_repairs += 1u;
            return SERVAL_STATUS_DEPENDENT_REPAIR;
        }

        if (work_nnz == 1u) {
            int32_t lv_existing = -1;
            uint64_t gseq = 0u;
            uint32_t cf = 1u;
            uint8_t was_h = is_h_scoped ? 1u : 0u;
            if (existing_nnz == 1u) {
                lv_existing = select_pivot_col_schur(dec, dec->work_coeffs, is_h_scoped);
                const uint32_t lv = static_cast<uint32_t>(lv_existing);
                gseq = dec->var_seq[lv];
                cf = dec->work_coeffs[lv];
                was_h = dec->var_is_h[lv];
            } else {
                const uint32_t idx0 = new_unk_idx[0];
                gseq = dec->unk_seqs[idx0];
                cf = dec->unk_coeffs[idx0];
            }
            if (cf != 1u) {
                slot_scale_inplace(fk, *dec->kt, dec->work_planar, P, field_inv(fk, cf), cur_qsimd);
            }
            size_t actual_b = 0u;
            const bool chk_tier = has_prefix_tier;
            if (!validate_and_unpack_slot(fk, dec->work_planar, P, cur_qsimd,
                                          uep_max_slot_bytes(dec->opts), chk_tier,
                                          nullptr, 0u, actual_b) ||
                (is_h_scoped && chk_tier && was_h != 0u &&
                 extract_packed_slot_tier(fk, dec->work_planar, P) != 0u)) {
                if (handle_indep_clash(UINT32_MAX) && evict_attempt == 0u) {
                    continue;
                }
                abort_all_tentative(/*commit_first_strikes=*/true);
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            const uint16_t rec_qw = static_cast<uint16_t>((2u + actual_b + unit_b - 1u) / unit_b);
            const uint16_t rec_qs = static_cast<uint16_t>(round_qwire_to_qsimd(rec_qw, P));

            // C1 preflight: validate downstream non-expiring pivots reduced to nnz <= 1 by substituting `lv`
            // BEFORE advancing frontier, writing `gseq` to ring_*, or enqueuing delivery!
            bool singleton_clash = false;
            bool singleton_retry = false;
            if (lv_existing >= 0) {
                const uint32_t lv = static_cast<uint32_t>(lv_existing);
                for (uint32_t r2 = 0u; r2 < U; ++r2) {
                    if (dec->piv_used[r2] == 0u) continue;
                    if (cand_min_keep > 0u && dec->piv_lead[r2] >= 0 &&
                        dec->var_seq[dec->piv_lead[r2]] < cand_min_keep) {
                        continue;
                    }
                    const uint32_t f2 = dec->piv_coeffs[r2 * V + lv];
                    if (f2 == 0u || dec->piv_nnz[r2] > 2u) continue;

                    uint16_t cand_qs = dec->piv_qsimd[r2];
                    copy_slot_active(fk, dec->scratch_planar,
                                     dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes,
                                     P, cand_qs);
                    ensure_slot_watermark(fk, dec->scratch_planar, P, cand_qs, rec_qs);
                    slot_mul_add_1(fk, *dec->kt, dec->scratch_planar, dec->work_planar, P, f2, rec_qs);

                    if (dec->piv_nnz[r2] == 1u) {
                        if (!is_slot_all_zero(fk, dec->scratch_planar, P, cand_qs)) {
                            singleton_clash = true;
                            if (handle_indep_clash(r2) && evict_attempt == 0u) singleton_retry = true;
                            break;
                        }
                    } else {
                        uint32_t sole_cf = 0u;
                        for (uint32_t u = 0u; u < V; ++u) {
                            if (u != lv && dec->piv_coeffs[r2 * V + u] != 0u) {
                                sole_cf = dec->piv_coeffs[r2 * V + u];
                                break;
                            }
                        }
                        if (sole_cf != 0u) {
                            if (sole_cf != 1u) {
                                slot_scale_inplace(
                                    fk, *dec->kt, dec->scratch_planar, P, field_inv(fk, sole_cf), cand_qs);
                            }
                            size_t tmp_actual = 0u;
                            if (!validate_and_unpack_slot(fk, dec->scratch_planar, P, cand_qs,
                                                          uep_max_slot_bytes(dec->opts), chk_tier,
                                                          nullptr, 0u, tmp_actual)) {
                                singleton_clash = true;
                                if (handle_indep_clash(r2) && evict_attempt == 0u) singleton_retry = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (singleton_retry) {
                continue;
            }
            if (singleton_clash) {
                abort_all_tentative(/*commit_first_strikes=*/true);
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }

            if (dec->deliv_count >= dec->layout.deliv_cap) {
                dec->stats.delivery_overflows += 1u;
                abort_all_tentative(/*commit_first_strikes=*/false);
                return SERVAL_STATUS_NEED_DRAIN;
            }
            if (ring_slot_blocked_by_pin(dec, gseq)) {
                abort_all_tentative(/*commit_first_strikes=*/false);
                return SERVAL_STATUS_NEED_DRAIN;
            }

            commit_pending_evictions((lv_existing >= 0) ? dec->work_coeffs : nullptr);
            commit_frontier((lv_existing >= 0) ? dec->work_coeffs : nullptr);
            const uint32_t rslot = static_cast<uint32_t>(gseq) & dec->layout.ring_mask;
            uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(rslot) * dec->layout.slot_bytes;
            const uint16_t clr_qs = std::max(rec_qs, dec->ring_qsimd[rslot]);
            copy_slot_active(fk, dst_pl, dec->work_planar, P, rec_qs);
            if (clr_qs > rec_qs) {
                uint16_t tmp_q = rec_qs;
                ensure_slot_watermark(fk, dst_pl, P, tmp_q, clr_qs);
            }
            const uint8_t rec_tier = chk_tier ? extract_packed_slot_tier(fk, dst_pl, P) : 0u;
            dec->ring_seq[rslot] = gseq;
            dec->ring_qwire[rslot] = rec_qw;
            dec->ring_qsimd[rslot] = rec_qs;
            dec->ring_actual_len[rslot] = static_cast<uint16_t>(actual_b);
            dec->ring_tier[rslot] = rec_tier;
            dec->ring_state[rslot] = 1u;
            enqueue_delivery(dec, gseq, rslot);
            dec->stats.total_recoveries += 1u;
            if ((!chk_tier || rec_tier == 0u) && (was_h != 0u || is_h_scoped)) {
                dec->stats.schur_h_early_recoveries += 1u;
            }
            if (lv_existing >= 0 && dec->var_used[lv_existing] != 0u) {
                const serval_status_t sub_st = substitute_known_source_into_pivots(
                    dec, static_cast<uint32_t>(lv_existing), dst_pl, rec_qs, rec_tier);
                if (sub_st != SERVAL_STATUS_OK) return sub_st;
            }
            return harvest_determined_variables(dec);
        }

        // work_nnz >= 2: Verify exact post-expiration/post-GC variable & pivot capacity BEFORE mutating state!
        // R43-P1-2: Count only non-expiring variables referenced by dec->work_coeffs or by a surviving non-expiring pivot!
        uint32_t cur_surv_vars = 0u;
        for (uint32_t v = 0u; v < V; ++v) {
            if (dec->var_used[v] == 0u) continue;
            if (cand_min_keep > 0u && dec->var_seq[v] < cand_min_keep) continue;
            bool referenced = (dec->work_coeffs[v] != 0u);
            if (!referenced) {
                for (uint32_t r = 0u; r < U; ++r) {
                    if (dec->piv_used[r] == 0u) continue;
                    if (cand_min_keep > 0u && dec->piv_lead[r] >= 0 &&
                        dec->var_seq[dec->piv_lead[r]] < cand_min_keep) {
                        continue;
                    }
                    if (dec->piv_coeffs[r * V + v] != 0u) {
                        referenced = true;
                        break;
                    }
                }
            }
            if (referenced) ++cur_surv_vars;
        }
        if (cur_surv_vars + n_new_unk > V) {
            abort_all_tentative(/*commit_first_strikes=*/false);
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }

        uint32_t free_pivs_after_exp = 0u;
        for (uint32_t r = 0u; r < U; ++r) {
            if (dec->piv_used[r] == 0u ||
                (cand_min_keep > 0u && dec->piv_lead[r] >= 0 &&
                 dec->var_seq[dec->piv_lead[r]] < cand_min_keep)) {
                ++free_pivs_after_exp;
            }
        }
        if (free_pivs_after_exp == 0u) {
            abort_all_tentative(/*commit_first_strikes=*/false);
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }

        // Select Schur pivot lead across existing + brand-new unknowns (new unknowns always have tier == pref_h)
        const uint8_t pref_h = is_h_scoped ? 1u : 0u;
        int32_t lead_existing = -1;
        int32_t fallback_existing = -1;
        for (uint32_t v = 0u; v < V; ++v) {
            if (dec->work_coeffs[v] != 0u) {
                if (dec->var_is_h[v] == pref_h) {
                    lead_existing = static_cast<int32_t>(v);
                    break;
                }
                if (fallback_existing < 0) fallback_existing = static_cast<int32_t>(v);
            }
        }
        const bool lead_is_new = (lead_existing < 0 && n_new_unk > 0u);
        if (!lead_is_new && lead_existing < 0) {
            lead_existing = fallback_existing;
        }
        const uint32_t lead_cf = lead_is_new
                                     ? dec->unk_coeffs[new_unk_idx[0]]
                                     : dec->work_coeffs[static_cast<uint32_t>(lead_existing)];
        const uint32_t inv = (lead_cf == 1u) ? 1u : field_inv(fk, lead_cf);
        const bool nr_is_xor = (row_still_xor && lead_cf == 1u);

        if (inv != 1u) {
            slot_scale_inplace(fk, *dec->kt, dec->work_planar, P, inv, cur_qsimd);
        }

        // C1: Transactional back-reduction pre-check using scratch_planar (0 writes to piv_planar before commit!)
        bool retry_evict = false;
        if (!lead_is_new) {
            const uint32_t lv = static_cast<uint32_t>(lead_existing);
            for (uint32_t r2 = 0u; r2 < U; ++r2) {
                if (dec->piv_used[r2] == 0u) continue;
                if (cand_min_keep > 0u && dec->piv_lead[r2] >= 0 &&
                    dec->var_seq[dec->piv_lead[r2]] < cand_min_keep) {
                    continue;
                }
                const uint32_t f = dec->piv_coeffs[r2 * V + lv];
                if (f == 0u) continue;
                uint32_t cand_nnz = n_new_unk;
                uint32_t sole_cf = 0u;
                if (n_new_unk == 1u) {
                    const uint32_t ncf0 = dec->unk_coeffs[new_unk_idx[0]];
                    sole_cf = nr_is_xor ? f
                                        : field_mul(fk, f, (inv == 1u) ? ncf0 : field_mul(fk, ncf0, inv));
                }
                if (cand_nnz <= 1u) {
                    for (uint32_t u = 0u; u < V; ++u) {
                        const uint32_t w_sc =
                            (dec->work_coeffs[u] == 0u)
                                ? 0u
                                : (nr_is_xor ? f
                                             : field_mul(fk, f, (inv == 1u)
                                                                    ? dec->work_coeffs[u]
                                                                    : field_mul(fk, dec->work_coeffs[u], inv)));
                        const uint32_t nv = dec->piv_coeffs[r2 * V + u] ^ w_sc;
                        if (nv != 0u) {
                            ++cand_nnz;
                            sole_cf = nv;
                            if (cand_nnz > 1u) break;
                        }
                    }
                }
                if (cand_nnz <= 1u) {
                    uint16_t cand_qs = dec->piv_qsimd[r2];
                    copy_slot_active(fk, dec->scratch_planar,
                                     dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes,
                                     P, cand_qs);
                    ensure_slot_watermark(fk, dec->scratch_planar, P, cand_qs, cur_qsimd);
                    slot_mul_add_1(fk, *dec->kt, dec->scratch_planar, dec->work_planar, P, f, cur_qsimd);
                    if (cand_nnz == 0u) {
                        if (!is_slot_all_zero(fk, dec->scratch_planar, P, cand_qs)) {
                            if (handle_indep_clash(r2) && evict_attempt == 0u) {
                                retry_evict = true;
                                break;
                            }
                            abort_all_tentative(/*commit_first_strikes=*/true);
                            dec->stats.inconsistent_rejected += 1u;
                            return SERVAL_STATUS_INCONSISTENT_EQUATION;
                        }
                    } else {
                        if (sole_cf != 1u) {
                            slot_scale_inplace(
                                fk, *dec->kt, dec->scratch_planar, P, field_inv(fk, sole_cf), cand_qs);
                        }
                        size_t tmp_actual = 0u;
                        if (!validate_and_unpack_slot(fk, dec->scratch_planar, P, cand_qs,
                                                      uep_max_slot_bytes(dec->opts), has_prefix_tier,
                                                      nullptr, 0u, tmp_actual)) {
                            if (handle_indep_clash(r2) && evict_attempt == 0u) {
                                retry_evict = true;
                                break;
                            }
                            abort_all_tentative(/*commit_first_strikes=*/true);
                            dec->stats.inconsistent_rejected += 1u;
                            return SERVAL_STATUS_INCONSISTENT_EQUATION;
                        }
                    }
                }
            }
        }
        if (retry_evict) {
            continue;
        }

        // All validation & capacity checks passed — commit evictions, frontier & expired-variable projection now!
        commit_pending_evictions(dec->work_coeffs);
        commit_frontier(dec->work_coeffs);

        uint32_t lv = lead_is_new ? 0u : static_cast<uint32_t>(lead_existing);
        for (uint32_t j = 0u; j < n_new_unk; ++j) {
            const uint32_t idx = new_unk_idx[j];
            const uint64_t s_seq = dec->unk_seqs[idx];
            int32_t bound_v = -1;
            for (uint32_t v = 0u; v < V; ++v) {
                if (dec->var_used[v] == 0u) {
                    dec->var_used[v] = 1u;
                    dec->var_seq[v] = s_seq;
                    dec->var_piv[v] = -1;
                    dec->var_is_h[v] = is_h_scoped ? 1u : 0u;
                    dec->ring_var_slot[static_cast<uint32_t>(s_seq) & dec->layout.ring_mask] =
                        static_cast<int16_t>(v);
                    dec->active_vars_cnt += 1u;
                    dec->work_coeffs[v] = dec->unk_coeffs[idx];
                    bound_v = static_cast<int32_t>(v);
                    break;
                }
            }
            if (bound_v < 0) {
                return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            if (lead_is_new && j == 0u) {
                lv = static_cast<uint32_t>(bound_v);
            }
        }

        int32_t free_r = -1;
        for (uint32_t r = 0u; r < U; ++r) {
            if (dec->piv_used[r] == 0u) {
                free_r = static_cast<int32_t>(r);
                break;
            }
        }
        if (free_r < 0) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }

        const uint32_t nr = static_cast<uint32_t>(free_r);
        uint8_t* nr_pl = dec->piv_planar + static_cast<size_t>(nr) * dec->layout.slot_bytes;
        copy_slot_active(fk, nr_pl, dec->work_planar, P, cur_qsimd);

        dec->piv_used[nr] = 1u;
        dec->active_pivots_cnt += 1u;
        dec->piv_lead[nr] = static_cast<int32_t>(lv);
        dec->piv_qsimd[nr] = cur_qsimd;
        dec->piv_stage[nr] = (is_h_scoped || !work_has_l) ? 1u : 2u;
        dec->piv_is_xor[nr] = nr_is_xor ? 1u : 0u;
        dec->var_piv[lv] = free_r;

        for (uint32_t u = 0u; u < V; ++u) {
            if (dec->work_coeffs[u] != 0u) {
                const uint32_t sc = (inv == 1u) ? dec->work_coeffs[u] : field_mul(fk, dec->work_coeffs[u], inv);
                piv_set_coeff(dec, nr, u, sc);
            }
        }

        // Back-reduce all existing pivot rows on column `lv` (maintaining 100% unconditional RREF!)
        uint64_t* nrm = piv_mask_row(dec, nr);
        for (uint32_t r2 = 0u; r2 < U; ++r2) {
            if (r2 == nr || dec->piv_used[r2] == 0u) continue;
            const uint32_t f = dec->piv_coeffs[r2 * V + lv];
            if (f != 0u) {
                for (uint32_t wi = 0u; wi < dec->layout.v_words; ++wi) {
                    uint64_t w = nrm[wi];
                    const uint32_t base = wi << 6u;
                    while (w != 0u) {
                        const uint32_t u = base + serval::baseline_ctz64(w);
                        w &= (w - 1ULL);
                        const uint32_t prod = (dec->piv_is_xor[nr] != 0u)
                                                  ? f
                                                  : field_mul(fk, f, dec->piv_coeffs[nr * V + u]);
                        piv_set_coeff(dec, r2, u, dec->piv_coeffs[r2 * V + u] ^ prod);
                    }
                }
                dec->piv_is_xor[r2] = 0u;
                uint8_t* p2 = dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes;
                ensure_slot_watermark(fk, p2, P, dec->piv_qsimd[r2], cur_qsimd);
                slot_mul_add_1(fk, *dec->kt, p2, nr_pl, P, f, cur_qsimd);
            }
        }
        break;
    }

    return harvest_determined_variables(dec);
}

serval_status_t uep_decoder_pop_recovered(UepDecoder* dec,
                                          uint64_t* out_seq,
                                          uint8_t* out_data,
                                          size_t out_cap,
                                          size_t* out_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag ||
        out_seq == nullptr || out_bytes == nullptr ||
        (out_cap > 0u && out_data == nullptr) ||
        uep_is_separate_tier(dec->opts)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_seq{}, sp_len{}, sp_out{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(out_seq, sizeof(*out_seq), sp_seq) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_len) ||
        spans_overlap(sp_ws, sp_seq) ||
        spans_overlap(sp_ws, sp_len) ||
        spans_overlap(sp_seq, sp_len)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap > 0u) {
        if (!make_span(out_data, out_cap, sp_out) ||
            spans_overlap(sp_ws, sp_out) ||
            spans_overlap(sp_seq, sp_out) ||
            spans_overlap(sp_len, sp_out)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t cap = dec->layout.deliv_cap;
    const bool chk_tier = (uep_has_tier_byte(dec->opts));
    if (dec->deliv_count == 0u && dec->pending_harvest) {
        dec->pending_harvest = false;
        (void)harvest_determined_variables(dec);
    }
    while (dec->deliv_count > 0u) {
        const uint64_t seq = dec->deliv_seq[dec->deliv_head];
        uint32_t rsl = 0u;
        if (!ring_has_seq(dec, seq, rsl)) {
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        const uint8_t* slot_pl = dec->ring_planar + static_cast<size_t>(rsl) * dec->layout.slot_bytes;
        size_t actual_len = dec->ring_actual_len[rsl];
        if (actual_len == 0u || actual_len > dec->opts.packet_bytes) {
            if (!validate_and_unpack_slot(dec->layout.fk, slot_pl, dec->layout.plane_stride,
                                          dec->ring_qsimd[rsl], uep_max_slot_bytes(dec->opts), chk_tier,
                                          nullptr, 0u, actual_len)) {
                dec->ring_pinned[rsl] = 0u;
                dec->deliv_head = (dec->deliv_head + 1u) % cap;
                dec->deliv_count -= 1u;
                continue;
            }
            dec->ring_actual_len[rsl] = static_cast<uint16_t>(actual_len);
        }
        if (out_data == nullptr || out_cap < actual_len) {
            *out_seq = seq;
            *out_bytes = actual_len;
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (!validate_and_unpack_slot(dec->layout.fk, slot_pl, dec->layout.plane_stride,
                                      dec->ring_qsimd[rsl], uep_max_slot_bytes(dec->opts), chk_tier,
                                      out_data, out_cap, actual_len)) {
            dec->ring_pinned[rsl] = 0u;
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        *out_seq = seq;
        *out_bytes = actual_len;
        dec->ring_pinned[rsl] = 0u;
        dec->deliv_head = (dec->deliv_head + 1u) % cap;
        dec->deliv_count -= 1u;
        if (dec->pending_harvest) {
            dec->pending_harvest = false;
            (void)harvest_determined_variables(dec);
        }
        return SERVAL_STATUS_OK;
    }
    *out_bytes = 0u;
    return SERVAL_STATUS_NEED_MORE_PACKETS;
}



serval_status_t uep_pack_repair_ord_checked(uint32_t ord31,
                                            serval_uep_directive_t directive,
                                            uint8_t custom_span,
                                            uint16_t qwire_cap,
                                            uint64_t* out_repair_ord) noexcept {
    if (out_repair_ord == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if ((ord31 & 0x80000000u) != 0u ||
        directive > SERVAL_UEP_DIRECTIVE_SCOPED_FULL ||
        (directive <= SERVAL_UEP_DIRECTIVE_LATEST_HIGH_RUN &&
         (custom_span != 0u || qwire_cap != 0u))) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_repair_ord = uep_make_repair_ord(ord31, directive, custom_span, qwire_cap);
    return SERVAL_STATUS_OK;
}

serval_status_t uep_repair_max_wire_bytes(const serval_v2_options_t* opts,
                                          size_t* out_wire_bytes) noexcept {
    if (opts == nullptr || out_wire_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_wire_bytes, sizeof(*out_wire_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (opts->profile != SERVAL_WIRE_V2_STREAM_UEP) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t st = validate_stream_options(opts, SERVAL_V2_ROLE_UNSPECIFIED, true);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    const UepFieldKind fk = law_to_field_kind(opts->coding_law);
    const uint16_t q_max = max_legal_qwire(fk, uep_max_slot_bytes(*opts));
    const size_t elem_b = (fk == UepFieldKind::Gf32) ? 4u : ((fk == UepFieldKind::Gf16) ? 2u : 1u);
    *out_wire_bytes = kUepWireHeaderBytes + elem_b * static_cast<size_t>(q_max);
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_add_source_tiered(UepEncoder* enc,
                                              uint64_t seq,
                                              serval_uep_tier_t tier,
                                              const uint8_t* data,
                                              size_t data_bytes) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag ||
        !uep_has_tier_byte(enc->opts) || tier > SERVAL_UEP_TIER_LOW ||
        (data_bytes > 0u && data == nullptr)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (seq == std::numeric_limits<uint64_t>::max() || seq != enc->next_seq) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t max_slot = uep_max_slot_bytes(enc->opts);
    if (data_bytes >= max_slot) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (data_bytes > 0u) {
        ByteSpan sp_ws{}, sp_in{};
        if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
            !make_span(data, data_bytes, sp_in) ||
            spans_overlap(sp_ws, sp_in)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t slot = static_cast<uint32_t>(seq) & enc->layout.ring_mask;
    uint16_t qw = 0u;
    pack_tiered_logical_to_slot(
        enc->layout.fk,
        enc->ring_planar + static_cast<size_t>(slot) * enc->layout.slot_bytes,
        enc->layout.plane_stride,
        enc->ring_qsimd[slot],
        tier,
        data,
        static_cast<uint16_t>(data_bytes),
        qw);
    enc->ring_qwire[slot] = qw;
    enc->ring_tier[slot] = tier;
    enc->next_seq = seq + 1u;
    enc->gf8_ctx_valid = false;
    enc->sr_cache_ready = false;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_emit_repair_typed(UepEncoder* enc,
                                              uint32_t ord31,
                                              serval_uep_directive_t directive,
                                              uint8_t custom_span,
                                              uint16_t qwire_cap,
                                              uint8_t* out_wire,
                                              size_t out_cap,
                                              size_t* out_written) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    uint64_t packed_ord = 0u;
    const serval_status_t pst =
        uep_pack_repair_ord_checked(ord31, directive, custom_span, qwire_cap, &packed_ord);
    if (pst != SERVAL_STATUS_OK) {
        return pst;
    }
    return uep_encoder_emit_repair(enc, packed_ord, out_wire, out_cap, out_written);
}

serval_status_t uep_decoder_add_source_tiered(UepDecoder* dec,
                                              uint64_t seq,
                                              serval_uep_tier_t tier,
                                              const uint8_t* data,
                                              size_t data_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag ||
        !uep_has_tier_byte(dec->opts) || tier > SERVAL_UEP_TIER_LOW ||
        (data_bytes > 0u && data == nullptr) ||
        seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t max_slot = uep_max_slot_bytes(dec->opts);
    if (data_bytes >= max_slot) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (data_bytes > 0u) {
        ByteSpan sp_ws{}, sp_in{};
        if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
            !make_span(data, data_bytes, sp_in) ||
            spans_overlap(sp_ws, sp_in)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint64_t keep_span = static_cast<uint64_t>(dec->opts.w) + dec->opts.reorder_capacity;
    const uint64_t max_jump = decoder_max_forward_jump(dec, keep_span);
    if (!dec->has_seen_any) {
        if (seq < dec->opts.source_id) {
            dec->stats.late_packets_dropped += 1u;
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
        if ((seq - dec->opts.source_id) > max_jump) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    } else if (seq > dec->highest_seq_seen && (seq - dec->highest_seq_seen) > max_jump) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    uint32_t existing_slot = 0u;
    if (ring_has_seq(dec, seq, existing_slot)) {
        uint16_t tmp_qw = 0u;
        pack_tiered_logical_to_slot(
            dec->layout.fk, dec->work_planar, dec->layout.plane_stride,
            dec->work_prev_qsimd, tier, data, static_cast<uint16_t>(data_bytes), tmp_qw);
        const uint16_t eqs = dec->ring_qsimd[existing_slot];
        const uint8_t* eslot =
            dec->ring_planar + static_cast<size_t>(existing_slot) * dec->layout.slot_bytes;
        bool same = (dec->ring_qwire[existing_slot] == tmp_qw);
        if (same) {
            if (dec->layout.fk == UepFieldKind::Gf32) {
                const size_t P = dec->layout.plane_stride;
                for (uint32_t p = 0u; p < 4u; ++p) {
                    if (std::memcmp(eslot + p * P, dec->work_planar + p * P, eqs) != 0) same = false;
                }
            } else if (dec->layout.fk == UepFieldKind::Gf16) {
                const size_t P = dec->layout.plane_stride;
                same = (std::memcmp(eslot, dec->work_planar, eqs) == 0) &&
                       (std::memcmp(eslot + P, dec->work_planar + P, eqs) == 0);
            } else {
                same = (std::memcmp(eslot, dec->work_planar, eqs) == 0);
            }
        }
        if (!same) {
            dec->stats.inconsistent_rejected += 1u;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        return SERVAL_STATUS_DUPLICATE_PACKET;
    }

    if (dec->has_seen_any && seq <= dec->highest_seq_seen) {
        if (dec->highest_seq_seen > keep_span && seq < dec->highest_seq_seen - keep_span) {
            dec->stats.late_packets_dropped += 1u;
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
    }

    if (ring_slot_blocked_by_pin(dec, seq) ||
        (dec->deliv_count > 0u && dec->deliv_count + dec->layout.u_cap >= dec->layout.deliv_cap)) {
        return SERVAL_STATUS_NEED_DRAIN;
    }

    if (!dec->has_seen_any || seq > dec->highest_seq_seen) {
        dec->highest_seq_seen = seq;
        dec->has_seen_any = true;
        if (seq > keep_span) {
            project_expired_vars(dec, seq - keep_span);
        }
    }

    const uint32_t sl = static_cast<uint32_t>(seq) & dec->layout.ring_mask;
    uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(sl) * dec->layout.slot_bytes;
    uint16_t qw = 0u;
    pack_tiered_logical_to_slot(
        dec->layout.fk, dst_pl, dec->layout.plane_stride, dec->ring_qsimd[sl],
        tier, data, static_cast<uint16_t>(data_bytes), qw);
    dec->ring_seq[sl] = seq;
    dec->ring_qwire[sl] = qw;
    dec->ring_actual_len[sl] = static_cast<uint16_t>(1u + data_bytes);
    dec->ring_tier[sl] = tier;
    dec->ring_state[sl] = 1u;

    const int32_t v_idx = find_var_slot(dec, seq);
    if (v_idx >= 0) {
        return substitute_known_source_into_pivots(
            dec, static_cast<uint32_t>(v_idx), dst_pl, dec->ring_qsimd[sl], dec->ring_tier[sl]);
    }
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_add_repair_typed(UepDecoder* dec,
                                             uint32_t ord31,
                                             uint64_t newest_seq,
                                             const uint8_t* wire_data,
                                             size_t wire_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || (ord31 & 0x80000000u) != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return uep_decoder_add_repair(dec, static_cast<uint64_t>(ord31), newest_seq, wire_data, wire_bytes);
}

serval_status_t uep_decoder_pop_recovered_tiered(UepDecoder* dec,
                                                 uint64_t* out_seq,
                                                 serval_uep_tier_t* out_tier,
                                                 uint8_t* out_data,
                                                 size_t out_cap,
                                                 size_t* out_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag ||
        !uep_has_tier_byte(dec->opts) ||
        out_seq == nullptr || out_tier == nullptr || out_bytes == nullptr ||
        (out_cap > 0u && out_data == nullptr)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_seq{}, sp_tier{}, sp_len{}, sp_out{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(out_seq, sizeof(*out_seq), sp_seq) ||
        !make_span(out_tier, sizeof(*out_tier), sp_tier) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_len) ||
        spans_overlap(sp_ws, sp_seq) ||
        spans_overlap(sp_ws, sp_tier) ||
        spans_overlap(sp_ws, sp_len) ||
        spans_overlap(sp_seq, sp_tier) ||
        spans_overlap(sp_seq, sp_len) ||
        spans_overlap(sp_tier, sp_len)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap > 0u) {
        if (!make_span(out_data, out_cap, sp_out) ||
            spans_overlap(sp_ws, sp_out) ||
            spans_overlap(sp_seq, sp_out) ||
            spans_overlap(sp_tier, sp_out) ||
            spans_overlap(sp_len, sp_out)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t cap = dec->layout.deliv_cap;
    const uint32_t max_slot = uep_max_slot_bytes(dec->opts);
    if (dec->deliv_count == 0u && dec->pending_harvest) {
        dec->pending_harvest = false;
        (void)harvest_determined_variables(dec);
    }
    while (dec->deliv_count > 0u) {
        const uint64_t seq = dec->deliv_seq[dec->deliv_head];
        uint32_t rsl = 0u;
        if (!ring_has_seq(dec, seq, rsl)) {
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        const uint8_t* slot_pl = dec->ring_planar + static_cast<size_t>(rsl) * dec->layout.slot_bytes;
        size_t payload_len = 0u;
        if (!validate_and_unpack_tiered_slot(
                dec->layout.fk, slot_pl, dec->layout.plane_stride, dec->ring_qsimd[rsl],
                max_slot, nullptr, nullptr, 0u, false, payload_len)) {
            dec->ring_pinned[rsl] = 0u;
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        dec->ring_actual_len[rsl] = static_cast<uint16_t>(1u + payload_len);
        if (payload_len > 0u && (out_data == nullptr || out_cap < payload_len)) {
            *out_seq = seq;
            *out_bytes = payload_len;
            return SERVAL_STATUS_INVALID_SIZE;
        }
        uint8_t tier_val = 0u;
        if (!validate_and_unpack_tiered_slot(
                dec->layout.fk, slot_pl, dec->layout.plane_stride, dec->ring_qsimd[rsl],
                max_slot, &tier_val, out_data, out_cap, true, payload_len)) {
            dec->ring_pinned[rsl] = 0u;
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        *out_seq = seq;
        *out_tier = tier_val;
        *out_bytes = payload_len;
        dec->ring_pinned[rsl] = 0u;
        dec->deliv_head = (dec->deliv_head + 1u) % cap;
        dec->deliv_count -= 1u;
        if (dec->pending_harvest) {
            dec->pending_harvest = false;
            (void)harvest_determined_variables(dec);
        }
        return SERVAL_STATUS_OK;
    }
    *out_bytes = 0u;
    return SERVAL_STATUS_NEED_MORE_PACKETS;
}

serval_status_t uep_decoder_copy_stats(const UepDecoder* dec,
                                       serval_uep_decoder_stats_t* out_stats) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || out_stats == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_out{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(out_stats, sizeof(*out_stats), sp_out) ||
        spans_overlap(sp_ws, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const UepDecoderStats s = uep_decoder_get_stats(dec);
    out_stats->early_out_zero_unknown = s.early_out_zero_unknown;
    out_stats->dependent_repairs = s.dependent_repairs;
    out_stats->inconsistent_rejected = s.inconsistent_rejected;
    out_stats->poisoned_pivots_evicted = s.poisoned_pivots_evicted;
    out_stats->late_packets_dropped = s.late_packets_dropped;
    out_stats->delivery_overflows = s.delivery_overflows;
    out_stats->projected_vars = s.projected_vars;
    out_stats->schur_h_early_recoveries = s.schur_h_early_recoveries;
    out_stats->total_recoveries = s.total_recoveries;
    out_stats->active_vars = s.active_vars;
    out_stats->active_pivots = s.active_pivots;
    out_stats->pending_deliveries = s.pending_deliveries;
    out_stats->reserved = 0u;
    return SERVAL_STATUS_OK;
}

}  // namespace serval::v2::stream
