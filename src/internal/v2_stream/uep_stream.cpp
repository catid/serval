// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Serval v2 Variable-Length & Causal Multi-Tier UEP Streaming Profile
// (SERVAL_WIRE_V2_STREAM_UEP = 101u, default-ON first-class profile).
// Strictly baseline-ISA pure, zero hot-path heap allocations, < 4 KiB stack frames.
//
// Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule
// (`SERVAL_V2_LAW_UEP_GF8_SR_COHORT`):
// Correspondence with Jeff Reid

#include "internal/v2_stream/uep_stream.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
# include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
# include <arm_neon.h>
#endif
#include <limits>
#include <new>
#include <type_traits>

#include "internal/kernels/kernels.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"
#include "internal/core/tower.hpp"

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
//     bit  2    = `kUepHdrExplicitHOnly` (`0x04`: CRC-16-authenticated explicit all-H support)
//     bit  3    = `kUepHdrFallbackNonH`  (`0x08`: CRC-16-authenticated non-H / fallback support)
inline constexpr uint8_t kUepFamilyGf32 = 0xA0u;
inline constexpr uint8_t kUepFamilyGf8Cauchy = 0xB0u;
inline constexpr uint8_t kUepFamilyGf16 = 0xC0u;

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
};

[[nodiscard]] inline UepFieldKind law_to_field_kind(uint32_t coding_law) noexcept {
    const uint32_t eff = effective_uep_law(coding_law);
    if (eff == SERVAL_V2_LAW_UEP_GF16_CAUCHY) return UepFieldKind::Gf16;
    if (eff == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) return UepFieldKind::Gf8Cauchy;
    return UepFieldKind::Gf32;
}

[[nodiscard]] inline uint8_t field_kind_to_family(UepFieldKind fk) noexcept {
    switch (fk) {
        case UepFieldKind::Gf16: return kUepFamilyGf16;
        case UepFieldKind::Gf8Cauchy: return kUepFamilyGf8Cauchy;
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
// 1. Compile-Time GF(2^8) (0x11D) Tables for Normalized Cauchy Priority UEP
// ============================================================================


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

// Lean-4-proven PriorityWidth128 + 64-row Projective Cauchy table over GF(2^8) (0x11D) for W <= 128:
//   Columns y in H = {0..127} (7-dimensional additive subgroup of GF(2^8), |H| = 128):
//   - Labels 0..63 (64-row Projective Cauchy MDS basis over H):
//       Label 0:      c_0(y) = 1                 (pure all-1s XOR fastpath!)
//       Labels 1..63: c_r(y) = ((191 + r) ^ y)^-1 (poles 192..254 outside H; Label 1 = z_{0,y} at tau_0 = 192)
//   - Label 64 (Primary PriorityWidth128 Bank B0 = {0: 1, 1: z_{0,y}, 64: z_{0,y}^2}):
//       Label 64:     c_64(y) = z_{0,y}^2 = (192 ^ y)^-2  (0 / 2,471,552 singular 3x3 minors across all 2^128 masks!)
//   - Labels 65..73 (3 Shifted PriorityWidth128 Banks B1..B3 = {z_b, z_b^2, z_b^3} at poles {255, 128, 129} outside H
//       for overlapping causal sub-windows when Bank B0 overlaps an earlier window).
inline constexpr uint32_t kPw128CauchyRows = 64u;
inline constexpr uint32_t kPw128ExtRows = 10u;
inline constexpr uint32_t kPw128TotalRows = kPw128CauchyRows + kPw128ExtRows;  // 74

struct PriorityWidth128Table {
    std::array<std::array<uint8_t, 128>, kPw128TotalRows> c{};
    std::array<std::array<uint16_t, 128>, 4> sub16{};
};

[[nodiscard]] constexpr PriorityWidth128Table make_priority_width128_table() noexcept {
    PriorityWidth128Table t{};
    for (uint32_t y = 0u; y < 128u; ++y) {
        const uint8_t y8 = static_cast<uint8_t>(y);
        t.c[0][y] = 1u;
        for (uint32_t r = 1u; r < kPw128CauchyRows; ++r) {
            const uint8_t tau_r = static_cast<uint8_t>(191u + r);  // 192..254 (all outside H)
            t.c[r][y] = kGf8Inv.inv[static_cast<uint8_t>(tau_r ^ y8)];
        }
        const uint8_t z0 = t.c[1][y];  // (192 ^ y)^-1
        const uint8_t z0_2 = gf8_mul_fast_const(z0, z0);
        const uint8_t z0_3 = gf8_mul_fast_const(z0, z0_2);
        t.c[64][y] = z0_2;
        t.sub16[0][y] = static_cast<uint16_t>(z0_2) | static_cast<uint16_t>(static_cast<uint16_t>(z0_3) << 8u);

        constexpr uint8_t kShiftedTaus[3] = {255u, 128u, 129u};
        for (uint32_t b = 0u; b < 3u; ++b) {
            const uint8_t zb = kGf8Inv.inv[static_cast<uint8_t>(kShiftedTaus[b] ^ y8)];
            const uint8_t zb2 = gf8_mul_fast_const(zb, zb);
            const uint8_t zb3 = gf8_mul_fast_const(zb, zb2);
            const uint8_t zb4 = gf8_mul_fast_const(zb, zb3);
            t.c[65u + 3u * b + 0u][y] = zb;
            t.c[65u + 3u * b + 1u][y] = zb2;
            t.c[65u + 3u * b + 2u][y] = zb3;
            t.sub16[1u + b][y] = static_cast<uint16_t>(zb3) | static_cast<uint16_t>(static_cast<uint16_t>(zb4) << 8u);
        }
    }
    return t;
}

alignas(64) inline constexpr NormCauchy15x240Table kNormCauchy15x240 = make_norm_cauchy_15x240();
alignas(64) inline constexpr PriorityWidth128Table kPriorityWidth128 = make_priority_width128_table();

[[nodiscard]] inline constexpr uint32_t uep_gf8_row_limit(uint32_t w) noexcept {
    return (w <= 128u) ? kPw128TotalRows : 15u;
}

[[nodiscard]] inline constexpr uint32_t uep_gf8_cauchy_limit(uint32_t w) noexcept {
    return (w <= 128u) ? kPw128CauchyRows : 15u;
}

// ============================================================================
// 2. CRC-16/CCITT & Bijective + Dyadic-Paired Coordinate Maps (P0-1, B7, S8)
// ============================================================================

struct UepCrc16Table {
    uint16_t entry[4][256];
};

consteval UepCrc16Table make_uep_crc16_table() noexcept {
    UepCrc16Table t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        uint16_t crc = static_cast<uint16_t>(c << 8u);
        for (uint32_t b = 0u; b < 8u; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1u);
        }
        t.entry[0][c] = crc;
    }
    for (uint32_t s = 1u; s < 4u; ++s) {
        for (uint32_t c = 0u; c < 256u; ++c) {
            const uint16_t prev = t.entry[s - 1u][c];
            t.entry[s][c] = static_cast<uint16_t>((prev << 8u) ^ t.entry[0][(prev >> 8u) & 0xFFu]);
        }
    }
    return t;
}

alignas(64) inline constexpr UepCrc16Table kUepCrc16Tbl = make_uep_crc16_table();

[[nodiscard]] inline uint16_t uep_crc16_step(uint16_t crc, const uint8_t* data, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 4u <= len; i += 4u) {
        const uint8_t b0 = static_cast<uint8_t>(((crc >> 8u) ^ data[i + 0u]) & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>((crc ^ data[i + 1u]) & 0xFFu);
        const uint8_t b2 = data[i + 2u];
        const uint8_t b3 = data[i + 3u];
        crc = static_cast<uint16_t>(kUepCrc16Tbl.entry[3][b0] ^
                                    kUepCrc16Tbl.entry[2][b1] ^
                                    kUepCrc16Tbl.entry[1][b2] ^
                                    kUepCrc16Tbl.entry[0][b3]);
    }
    for (; i < len; ++i) {
        crc = static_cast<uint16_t>((crc << 8u) ^ kUepCrc16Tbl.entry[0][((crc >> 8u) ^ data[i]) & 0xFFu]);
    }
    return crc;
}

[[nodiscard]] SERVAL_FORCE_INLINE uint16_t compute_uep_hdr_crc16(const uint8_t desc14[14],
                                             uint32_t repair_id,
                                             uint64_t session_epoch,
                                             uint64_t newest_seq) noexcept {
    uint8_t buf[34];
    std::memcpy(buf, desc14, 14u);
    store_le32(buf + 14u, repair_id);
    store_le64(buf + 18u, session_epoch);
    store_le64(buf + 26u, newest_seq);
    return uep_crc16_step(0xFFFFu, buf, sizeof(buf));
}

[[nodiscard]] inline bool validate_and_split_repair_ord(uint64_t repair_ord,
                                                        uint32_t& out_ord31,
                                                        uint32_t& out_directive,
                                                        uint8_t& out_custom_span,
                                                        uint16_t& out_qwire_cap,
                                                        bool& out_force_gf32_tail) noexcept {
    // Bit 31 (counter overflow >= 2^31) and bits 60..63 MUST be 0 (bit 59 = kUepOrdForceGf32Tail).
    if ((repair_ord & 0xF000000080000000ULL) != 0ULL) {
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
    out_force_gf32_tail = ((repair_ord & kUepOrdForceGf32Tail) != 0ULL);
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

// Constant-high-16-bit hoisted GF(2^32) Cauchy row evaluator:
// x_r has bit 31 == 1 while y_s = (s_seq & 0x7FFFFFFF) has bit 31 == 0, so
// a1 = (x_r ^ y_s) >> 16 always has bit 15 == 1 (nonzero) and stays constant
// across consecutive packet sequences that share (s_seq >> 16).
struct UepGf32CauchyInvHoist {
    const serval::Gf16LogExpTables& tbl;
    uint32_t x_r;
    uint16_t log_beta;
    uint16_t prev_a1;
    uint16_t prev_log_a1;
    uint16_t prev_t1;

    explicit UepGf32CauchyInvHoist(uint32_t xr) noexcept
        : tbl(serval::gf16_log_exp_tables()),
          x_r(xr),
          log_beta(tbl.log_table[serval::kTower32Beta]),
          prev_a1(0u),
          prev_log_a1(0u),
          prev_t1(0u) {}

    [[nodiscard]] SERVAL_FORCE_INLINE uint32_t eval_seq(uint64_t s_seq) noexcept {
        const uint32_t z = x_r ^ static_cast<uint32_t>(s_seq & 0x7FFFFFFFu);
        const uint16_t a0 = serval::gf32_lo16(z);
        const uint16_t a1 = serval::gf32_hi16(z);
        if (SERVAL_UNLIKELY(a1 != prev_a1)) {
            prev_a1 = a1;
            prev_log_a1 = tbl.log_table[a1];
            const uint16_t a1_sq = serval::gf16_square(a1);
            prev_t1 = tbl.exp_table[static_cast<uint32_t>(log_beta) +
                                    static_cast<uint32_t>(tbl.log_table[a1_sq])];
        }
        const uint16_t s = static_cast<uint16_t>(a0 ^ a1);
        const uint16_t t0 = (a0 == 0u || s == 0u)
            ? uint16_t{0u}
            : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a0]) +
                            static_cast<uint32_t>(tbl.log_table[s])];
        const uint16_t norm = static_cast<uint16_t>(t0 ^ prev_t1);
        const uint32_t log_inv_n =
            serval::kMod65535 - static_cast<uint32_t>(tbl.log_table[norm]);
        const uint16_t r0 = (s == 0u)
            ? uint16_t{0u}
            : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[s]) + log_inv_n];
        const uint16_t r1 =
            tbl.exp_table[static_cast<uint32_t>(prev_log_a1) + log_inv_n];
        return serval::gf32_pack(r0, r1);
    }
};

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

[[nodiscard]] inline uint8_t uep_norm_cauchy_coeff_gf8(uint32_t row_label,
                                                       uint64_t source_seq,
                                                       uint32_t w) noexcept {
    if (w <= 128u) {
        const uint32_t r = (row_label < kPw128TotalRows) ? row_label : 0u;
        return kPriorityWidth128.c[r][static_cast<uint32_t>(source_seq) & 127u];
    }
    const uint32_t col = static_cast<uint32_t>(source_seq % 240ULL);
    return kNormCauchy15x240.c[row_label % 15u][col];
}

// ============================================================================
// 3. Multi-Field Logical <-> Slot Packing, Validation & SIMD Primitives
// ============================================================================

[[nodiscard]] inline constexpr uint32_t uep_max_slot_bytes(const InternalStreamOptions& opts) noexcept {
    return opts.packet_bytes + 1u;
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

inline void uep_deinterleave4_planes(serval::IsaLevel isa,
                                     uint8_t* SERVAL_RESTRICT d0,
                                     uint8_t* SERVAL_RESTRICT d1,
                                     uint8_t* SERVAL_RESTRICT d2,
                                     uint8_t* SERVAL_RESTRICT d3,
                                     const uint8_t* SERVAL_RESTRICT src,
                                     size_t n_quads) noexcept {
    if (n_quads == 0u) return;
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
    if (isa == serval::IsaLevel::WasmSimd128) {
        stream_deinterleave4_wasm_simd128(d0, d1, d2, d3, src, n_quads);
        return;
    }
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
    if (isa == serval::IsaLevel::Avx512Gfni || isa == serval::IsaLevel::Avx512) {
        stream_deinterleave4_avx512(d0, d1, d2, d3, src, n_quads);
        return;
    }
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
    if (isa == serval::IsaLevel::Avx2Gfni || isa == serval::IsaLevel::Avx2) {
        stream_deinterleave4_avx2(d0, d1, d2, d3, src, n_quads);
        return;
    }
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
    if (isa == serval::IsaLevel::Avx128) {
        stream_deinterleave4_avx128(d0, d1, d2, d3, src, n_quads);
        return;
    }
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
    if (isa == serval::IsaLevel::Ssse3 || isa == serval::IsaLevel::Avx128) {
        stream_deinterleave4_ssse3(d0, d1, d2, d3, src, n_quads);
        return;
    }
#endif
#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
    if (isa != serval::IsaLevel::Scalar) {
        stream_deinterleave4_neon(d0, d1, d2, d3, src, n_quads);
        return;
    }
#endif
    (void)isa;
    stream_deinterleave4_scalar(d0, d1, d2, d3, src, n_quads);
}

inline void convert_gf8_bytes_to_gf32_planes(const uint8_t* gf8_src,
                                             size_t gf8_len,
                                             uint8_t* dst_slot,
                                             size_t gf32_plane_stride,
                                             uint16_t& out_qw32,
                                             uint16_t& out_qs32,
                                             serval::IsaLevel isa,
                                             size_t clear_limit = 0u) noexcept {
    const uint16_t qw32 = static_cast<uint16_t>((gf8_len + 3u) >> 2u);
    const uint16_t qs32 = static_cast<uint16_t>(round_qwire_to_qsimd(qw32, gf32_plane_stride));
    const size_t eff_clear = (clear_limit == 0u) ? gf32_plane_stride : std::max<size_t>(clear_limit, qs32);
    uint8_t* SERVAL_RESTRICT p0 = dst_slot;
    uint8_t* SERVAL_RESTRICT p2 = dst_slot + gf32_plane_stride;
    uint8_t* SERVAL_RESTRICT p1 = dst_slot + 2u * gf32_plane_stride;
    uint8_t* SERVAL_RESTRICT p3 = dst_slot + 3u * gf32_plane_stride;
    const size_t n_quads = gf8_len >> 2u;
    if (n_quads > 0u) {
        uep_deinterleave4_planes(isa, p0, p2, p1, p3, gf8_src, n_quads);
    }
    size_t k = n_quads;
    const size_t b = n_quads << 2u;
    if (b < gf8_len) {
        p0[k] = gf8_src[b + 0u];
        p2[k] = (b + 1u < gf8_len) ? gf8_src[b + 1u] : 0u;
        p1[k] = (b + 2u < gf8_len) ? gf8_src[b + 2u] : 0u;
        p3[k] = 0u;
        ++k;
    }
    if (eff_clear > k) {
        const size_t zlen = eff_clear - k;
        std::memset(p0 + k, 0, zlen);
        std::memset(p2 + k, 0, zlen);
        std::memset(p1 + k, 0, zlen);
        std::memset(p3 + k, 0, zlen);
    }
    out_qw32 = qw32;
    out_qs32 = qs32;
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

SERVAL_NOINLINE void pack_tiered_logical_to_slot(UepFieldKind fk,
                                 uint8_t* slot_base,
                                 size_t plane_stride,
                                 uint16_t& prev_qsimd,
                                 uint8_t tier,
                                 const uint8_t* payload,
                                 uint16_t payload_len,
                                 uint16_t& out_qwire,
                                 serval::IsaLevel isa) noexcept {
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
        if (payload_len > 1u) {
            const size_t rem_b = static_cast<size_t>(payload_len - 1u);
            const size_t n_quads = rem_b >> 2u;
            if (n_quads > 0u) {
                uep_deinterleave4_planes(isa, p0 + 1u, p2 + 1u, p1 + 1u, p3 + 1u, payload + 1u, n_quads);
            }
            const size_t i = 1u + (n_quads << 2u);
            const size_t k = 1u + n_quads;
            if (i < payload_len) {
                p0[k] = payload[i];
                if (i + 1u < payload_len) p2[k] = payload[i + 1u];
                if (i + 2u < payload_len) p1[k] = payload[i + 2u];
            }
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
        if (payload_len > 1u) {
            const size_t rem_b = static_cast<size_t>(payload_len - 1u);
            const size_t n_pairs = rem_b >> 1u;
            const uint8_t* const src = payload + 1u;
            uint8_t* const dp0 = p0 + 2u;
            uint8_t* const dp1 = p1 + 2u;
            if (n_pairs > 0u) {
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
                if (isa == serval::IsaLevel::WasmSimd128) {
                    stream_deinterleave2_wasm_simd128(dp0, dp1, src, n_pairs);
                } else
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
                if (isa == serval::IsaLevel::Avx512Gfni || isa == serval::IsaLevel::Avx512) {
                    stream_deinterleave2_avx512(dp0, dp1, src, n_pairs);
                } else
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
                if (isa == serval::IsaLevel::Avx2Gfni || isa == serval::IsaLevel::Avx2) {
                    stream_deinterleave2_avx2(dp0, dp1, src, n_pairs);
                } else
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
                if (isa == serval::IsaLevel::Ssse3 || isa == serval::IsaLevel::Avx128) {
                    stream_deinterleave2_ssse3(dp0, dp1, src, n_pairs);
                } else
#endif
                {
                    size_t k = 0u;
#if defined(__aarch64__) || defined(_M_ARM64)
                    if (isa != serval::IsaLevel::Scalar) {
                        for (; k + 16u <= n_pairs; k += 16u) {
                            const uint8x16x2_t pair = vld2q_u8(src + 2u * k);
                            vst1q_u8(dp0 + k, pair.val[0]);
                            vst1q_u8(dp1 + k, pair.val[1]);
                        }
                    }
#else
                    (void)isa;
#endif
                    for (; k < n_pairs; ++k) {
                        dp0[k] = src[2u * k];
                        dp1[k] = src[2u * k + 1u];
                    }
                }
            }
            if ((rem_b & 1u) != 0u) {
                dp0[n_pairs] = src[2u * n_pairs];
            }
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
                                                   size_t& out_payload_len,
                                                   [[maybe_unused]] serval::IsaLevel isa,
                                                   bool skip_validate = false) noexcept {
    size_t payload_len = out_payload_len;
    if (!skip_validate) {
        size_t actual_len = 0u;
        if (!validate_and_unpack_slot(fk, slot_base, plane_stride, active_qsimd, max_slot_bytes,
                                      true, nullptr, 0u, actual_len)) {
            return false;
        }
        if (actual_len < 1u) return false;
        payload_len = actual_len - 1u;
        out_payload_len = payload_len;
    }
    if (out_tier != nullptr) {
        *out_tier = (fk == UepFieldKind::Gf32)
                        ? slot_base[2u * plane_stride]
                        : ((fk == UepFieldKind::Gf16) ? slot_base[1u] : slot_base[2u]);
    }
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
#if defined(__x86_64__) || defined(_M_X64)
        if (isa != serval::IsaLevel::Scalar) {
            for (; i + 64u <= payload_len; i += 64u, k += 16u) {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + k));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + k));
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + k));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + k));
                const __m128i a_lo = _mm_unpacklo_epi8(v0, v1);
                const __m128i a_hi = _mm_unpackhi_epi8(v0, v1);
                const __m128i b_lo = _mm_unpacklo_epi8(v2, v3);
                const __m128i b_hi = _mm_unpackhi_epi8(v2, v3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out_payload + i +  0u), _mm_unpacklo_epi16(a_lo, b_lo));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out_payload + i + 16u), _mm_unpackhi_epi16(a_lo, b_lo));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out_payload + i + 32u), _mm_unpacklo_epi16(a_hi, b_hi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out_payload + i + 48u), _mm_unpackhi_epi16(a_hi, b_hi));
            }
        }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON) || defined(SERVAL_SWIFTPM_BUILD))
        if (isa != serval::IsaLevel::Scalar) {
            for (; i + 64u <= payload_len; i += 64u, k += 16u) {
                const uint8x16_t v0 = vld1q_u8(p0 + k);
                const uint8x16_t v1 = vld1q_u8(p2 + k);
                const uint8x16_t v2 = vld1q_u8(p1 + k);
                const uint8x16_t v3 = vld1q_u8(p3 + k);
                const uint16x8_t a_lo = vreinterpretq_u16_u8(vzip1q_u8(v0, v1));
                const uint16x8_t a_hi = vreinterpretq_u16_u8(vzip2q_u8(v0, v1));
                const uint16x8_t b_lo = vreinterpretq_u16_u8(vzip1q_u8(v2, v3));
                const uint16x8_t b_hi = vreinterpretq_u16_u8(vzip2q_u8(v2, v3));
                vst1q_u8(out_payload + i +  0u, vreinterpretq_u8_u16(vzip1q_u16(a_lo, b_lo)));
                vst1q_u8(out_payload + i + 16u, vreinterpretq_u8_u16(vzip2q_u16(a_lo, b_lo)));
                vst1q_u8(out_payload + i + 32u, vreinterpretq_u8_u16(vzip1q_u16(a_hi, b_hi)));
                vst1q_u8(out_payload + i + 48u, vreinterpretq_u8_u16(vzip2q_u16(a_hi, b_hi)));
            }
        }
#elif defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
        if (isa == serval::IsaLevel::WasmSimd128 && payload_len >= 65u) {
            const size_t blocks = (payload_len - 1u) >> 6u;
            stream_interleave4_wasm_simd128(out_payload + i, p0 + k, p2 + k, p1 + k, p3 + k, blocks);
            i += blocks << 6u;
            k += blocks << 4u;
        }
#endif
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
#if defined(__x86_64__) || defined(_M_X64)
        if (isa != serval::IsaLevel::Scalar) {
            for (; i + 32u <= payload_len; i += 32u, k += 16u) {
                const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + k));
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + k));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out_payload + i), _mm_unpacklo_epi8(a, b));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out_payload + i + 16u), _mm_unpackhi_epi8(a, b));
            }
        }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON) || defined(SERVAL_SWIFTPM_BUILD))
        if (isa != serval::IsaLevel::Scalar) {
            for (; i + 32u <= payload_len; i += 32u, k += 16u) {
                const uint8x16_t a = vld1q_u8(p0 + k);
                const uint8x16_t b = vld1q_u8(p1 + k);
                vst1q_u8(out_payload + i, vzip1q_u8(a, b));
                vst1q_u8(out_payload + i + 16u, vzip2q_u8(a, b));
            }
        }
#elif defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
        if (isa == serval::IsaLevel::WasmSimd128 && payload_len >= 33u) {
            const size_t blocks = (payload_len - 1u) >> 5u;
            stream_interleave2_wasm_simd128(out_payload + i, p0 + k, p1 + k, blocks);
            i += blocks << 5u;
            k += blocks << 4u;
        }
#endif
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
    assert(dst_qsimd <= plane_stride && need_qsimd <= plane_stride);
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

void fused_dot_1dst_gf32(StreamIsa s_isa,
                         uint8_t* dst_base,
                         const uint8_t* const* srcs,
                         const uint32_t* coeffs,
                         uint32_t cnt,
                         size_t plane_stride,
                         size_t q_simd,
                         bool accumulate) noexcept {
    if (q_simd == 0u) return;
    dispatch_stream_uep_dot_gf32_1dst(
        s_isa, dst_base, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}

void fused_dot_1dst_gf16(const serval::KernelTable& kt,
                         StreamIsa s_isa,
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
    bool has_dst_alias = false;
    uint16_t dst_c16 = accumulate ? 1u : 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst_base) {
            has_dst_alias = true;
            dst_c16 ^= coeffs[i];
        }
    }
    if (!has_dst_alias && q_simd == plane_stride) {
        dispatch_stream_dot_gf16_1dst(s_isa, dst_base, srcs, coeffs, cnt, 2u * plane_stride, accumulate);
        return;
    }
    uint8_t* d0 = dst_base;
    uint8_t* d1 = dst_base + plane_stride;
    serval::PlaneRows drows{};
    drows.rows[0] = &d0;
    drows.rows[1] = &d1;
    bool acc_cur = accumulate;
    if (has_dst_alias) {
        if (dst_c16 == 0u) {
            acc_cur = false;
        } else {
            if (dst_c16 != 1u) {
                // Use in-place-safe scale_gf16 (kernels.hpp:332); matmul_gf16 requires disjoint src/dst.
                kt.scale_gf16(d0, d1, d0, d1, dst_c16, q_simd);
            }
            acc_cur = true;
        }
    }
    const uint8_t* s0[16];
    const uint8_t* s1[16];
    uint16_t c_batch[16];
    uint32_t idx = 0u;
    while (idx < cnt) {
        uint32_t n = 0u;
        for (; idx < cnt && n < 16u; ++idx) {
            if (has_dst_alias && srcs[idx] == dst_base) continue;
            s0[n] = srcs[idx];
            s1[n] = srcs[idx] + plane_stride;
            c_batch[n] = coeffs[idx];
            ++n;
        }
        if (n == 0u) break;
        serval::ConstPlaneRows srows{};
        srows.rows[0] = s0;
        srows.rows[1] = s1;
        kt.matmul_gf16(drows, 1u, srows, n, c_batch, 0u, q_simd, acc_cur);
        acc_cur = true;
    }
    if (!acc_cur) {
        std::memset(d0, 0, q_simd);
        std::memset(d1, 0, q_simd);
    }
}

void fused_dot_1dst_gf8(const serval::KernelTable& kt,
                        StreamIsa s_isa,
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
        bool has_dst_alias = false;
        uint32_t dst_one = accumulate ? 1u : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (srcs[i] == dst_base) {
                has_dst_alias = true;
                dst_one ^= 1u;
            }
        }
        if (!has_dst_alias) {
#if defined(__wasm_simd128__) && defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
            if (s_isa == StreamIsa::WasmSimd128) {
                stream_uep_xor_1dst_wasm_simd128(dst_base, srcs, cnt, q_simd, accumulate);
                return;
            }
            stream_uep_xor_1dst_scalar(dst_base, srcs, cnt, q_simd, accumulate);
            return;
#else
            switch (s_isa) {
#if defined(SERVAL_HAS_AVX512_KERNELS)
                case StreamIsa::Avx512Gfni:
                case StreamIsa::Avx512:
                    stream_uep_xor_1dst_avx512(dst_base, srcs, cnt, q_simd, accumulate);
                    return;
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
                case StreamIsa::Avx2Gfni:
                case StreamIsa::Avx2:
                    stream_uep_xor_1dst_avx2(dst_base, srcs, cnt, q_simd, accumulate);
                    return;
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
                case StreamIsa::Avx128:
                    stream_uep_xor_1dst_avx128(dst_base, srcs, cnt, q_simd, accumulate);
                    return;
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
                case StreamIsa::Ssse3:
                    stream_uep_xor_1dst_ssse3(dst_base, srcs, cnt, q_simd, accumulate);
                    return;
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
                case StreamIsa::NeonSha3:
                    stream_uep_xor_1dst_neon_sha3(dst_base, srcs, cnt, q_simd, accumulate);
                    return;
#endif
#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
                case StreamIsa::Neon:
                    stream_uep_xor_1dst_neon(dst_base, srcs, cnt, q_simd, accumulate);
                    return;
#endif
                default:
                    stream_uep_xor_1dst_scalar(dst_base, srcs, cnt, q_simd, accumulate);
                    return;
            }
#endif
        }
        bool acc_cur = (dst_one != 0u);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (srcs[i] == dst_base) continue;
            if (!acc_cur) {
                std::memcpy(dst_base, srcs[i], q_simd);
                acc_cur = true;
            } else {
                kt.xor_buf(dst_base, srcs[i], q_simd);
            }
        }
        if (!acc_cur) std::memset(dst_base, 0, q_simd);
        return;
    }
    uint8_t* d0 = dst_base;
    bool has_dst_alias = false;
    uint8_t dst_c8 = accumulate ? 1u : 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst_base) {
            has_dst_alias = true;
            dst_c8 ^= coeffs[i];
        }
    }
    if (!has_dst_alias) {
        kt.matmul_gf8(&d0, 1u, srcs, cnt, coeffs, 0u, q_simd, accumulate);
        return;
    }
    bool acc_cur = false;
    if (dst_c8 != 0u) {
        if (dst_c8 != 1u) {
            // Use in-place-safe scale_gf8 (kernels.hpp:332); matmul_gf8 requires disjoint src/dst.
            kt.scale_gf8(d0, d0, dst_c8, q_simd);
        }
        acc_cur = true;
    }
    const uint8_t* s_batch[16];
    uint8_t c_batch[16];
    uint32_t idx = 0u;
    while (idx < cnt) {
        uint32_t n = 0u;
        for (; idx < cnt && n < 16u; ++idx) {
            if (srcs[idx] == dst_base) continue;
            s_batch[n] = srcs[idx];
            c_batch[n] = coeffs[idx];
            ++n;
        }
        if (n == 0u) break;
        kt.matmul_gf8(&d0, 1u, s_batch, n, c_batch, 0u, q_simd, acc_cur);
        acc_cur = true;
    }
    if (!acc_cur) std::memset(d0, 0, q_simd);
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
    size_t gf32_plane_stride = 0u;
    size_t slot_bytes = 0u;
    size_t work_bytes = 0u;
    uint32_t ring_cap = 0u;
    uint32_t ring_mask = 0u;
    size_t off_planar = 0u;
    size_t off_work = 0u;
    size_t off_qwire = 0u;
    size_t off_qsimd = 0u;
    size_t off_raw_len = 0u;
    size_t off_tier = 0u;
    size_t off_src_ptrs = 0u;
    size_t off_coeffs32 = 0u;
    size_t off_coeffs16 = 0u;
    size_t off_coeffs8 = 0u;
    size_t off_ord_used = 0u;
    uint32_t ord_used_words = 0u;
    size_t total_bytes = 0u;
};

struct DecLayout {
    UepFieldKind fk = UepFieldKind::Gf32;
    UepFieldKind base_fk = UepFieldKind::Gf32;
    size_t plane_stride = 0u;
    size_t base_plane_stride = 0u;
    size_t gf32_plane_stride = 0u;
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
    InternalStreamOptions opts{};
    const serval::KernelTable* kt = nullptr;
    EncLayout layout{};
    uint64_t session_epoch = 0u;
    uint64_t next_seq = 0u;
    uint32_t next_ord31 = 0u;
    uint32_t next_gf32_ord31 = 0u;
    uint32_t gf16_cursor = 0u;
    uint32_t endpoint_gf16_emits = 0u;
    uint32_t endpoint_gf32_emits = 0u;
    uint32_t endpoint_auto_start = 0u;
    uint32_t sched_turn = 0u;
    uint64_t endpoint_gf8_used = 0ULL;
    uint64_t gf8_label_base = 0u;
    uint16_t ord_dirty_l1 = 0u;
    bool tail_mode = false;
    bool endpoint_has_explicit_ord = false;
    bool endpoint_dirty = false;
    StreamIsa dispatch_isa = StreamIsa::Scalar;

    bool gf8_ctx_valid = false;
    uint64_t gf8_ctx_newest = 0u;
    uint8_t gf8_ctx_mode = 0u;
    uint16_t gf8_ctx_span = 0u;
    uint16_t gf8_used_ext_mask = 0u;
    uint16_t endpoint_pw128_ext_used = 0u;
    uint64_t gf8_ctx_mask = 0u;
    uint64_t gf8_used_rows_mask = 0ULL;
    uint64_t cauchy_2_63_max_excl = 0u;
    uint16_t gf8_ctx_max_qwire = 0u;
    uint16_t gf8_ctx_min_qsimd = 0u;
    uint16_t gf8_ctx_qsimd[256]{};

    uint8_t* ring_planar = nullptr;
    uint8_t* work_planar = nullptr;
    uint16_t* ring_qwire = nullptr;
    uint16_t* ring_qsimd = nullptr;
    uint16_t* ring_raw_len = nullptr;
    uint8_t* ring_tier = nullptr;
    const uint8_t** src_ptrs = nullptr;
    uint32_t* coeffs32 = nullptr;
    uint16_t* coeffs16 = nullptr;
    uint8_t* coeffs8 = nullptr;
    uint64_t* ord_used = nullptr;
    uint64_t ord_dirty_l2[16]{};
    uint16_t gf8_label_rel[64]{};
    uint16_t pw128_ext_rel[kPw128ExtRows]{};
    uint8_t gf8_lru[64]{};
    uint8_t endpoint_gf8_tier_cnt[3]{};
    uint8_t endpoint_gf8_subspan = 0u;
    uint8_t pw128_narrow_tier[4]{2u, 2u, 2u, 2u};
    uint8_t pw128_wide_tier[4]{3u, 3u, 3u, 3u};
    uint8_t pw128_bank_span[4]{};
    uint8_t endpoint_pw128_sub16_mask = 0u;
    uint64_t pw128_bank_start_seq[4]{};
};

struct UepDecoder {
    uint64_t magic = kUepDecMagicTag;
    void* workspace_base = nullptr;
    size_t workspace_bytes = 0u;
    InternalStreamOptions opts{};
    const serval::KernelTable* kt = nullptr;
    DecLayout layout{};
    uint64_t session_epoch = 0u;
    uint64_t highest_seq_seen = 0u;
    uint64_t purged_floor = 0u;
    bool has_seen_any = false;
    bool pending_harvest = false;
    bool promoted_to_gf32 = false;
    StreamIsa dispatch_isa = StreamIsa::Scalar;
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
    uint64_t scratch_v_mask[kMaxVWords]{};
};

namespace {

[[nodiscard]] bool compute_slot_geometry(const InternalStreamOptions& opts,
                                         UepFieldKind& out_fk,
                                         size_t& out_plane_stride,
                                         size_t& out_gf32_plane_stride,
                                         size_t& out_slot_bytes) noexcept {
    out_fk = law_to_field_kind(opts.coding_law);
    const uint32_t max_w = (out_fk == UepFieldKind::Gf8Cauchy) ? 224u : 256u;
    if (opts.flags != 0u) {
        return false;
    }
    const uint32_t max_slot = uep_max_slot_bytes(opts);
    if (opts.w < 16u || opts.w > max_w || opts.packet_bytes == 0u || max_slot > 16384u ||
        opts.pending_capacity > 64u) {
        return false;
    }
    const size_t tot = static_cast<size_t>(max_slot) + 2u;
    out_gf32_plane_stride = ((tot + 255u) / 256u) * 64u;
    if (out_fk == UepFieldKind::Gf32) {
        out_plane_stride = out_gf32_plane_stride;
        out_slot_bytes = 4u * out_gf32_plane_stride;
    } else if (out_fk == UepFieldKind::Gf16) {
        out_plane_stride = ((tot + 127u) / 128u) * 64u;
        out_slot_bytes = 2u * out_plane_stride;
    } else {
        out_plane_stride = 4u * out_gf32_plane_stride;
        out_slot_bytes = 4u * out_gf32_plane_stride;
    }
    return true;
}

[[nodiscard]] bool compute_enc_layout(const InternalStreamOptions& opts, EncLayout& out) noexcept {
    if (!compute_slot_geometry(opts, out.fk, out.plane_stride, out.gf32_plane_stride, out.work_bytes)) return false;
    if (out.fk == UepFieldKind::Gf8Cauchy) {
        const size_t tot = static_cast<size_t>(uep_max_slot_bytes(opts)) + 2u;
        const size_t gf8_stride = ((tot + 63u) / 64u) * 64u;
        out.plane_stride = gf8_stride;
        out.slot_bytes = gf8_stride;
    } else {
        out.slot_bytes = out.work_bytes;
    }

    out.ring_cap = round_up_pow2_u32(opts.w);
    out.ring_mask = out.ring_cap - 1u;

    size_t cur = sizeof(UepEncoder);
    auto bump = [&](size_t bytes, size_t& off_out) noexcept -> bool {
        if (!align_up_64(cur, cur)) return false;
        off_out = cur;
        return checked_add_sz(cur, bytes, cur);
    };

    size_t sz = 0u;
    if (!checked_mul_sz(out.ring_cap, out.slot_bytes, sz) || !bump(sz, out.off_planar)) return false;
    if (!bump(out.work_bytes, out.off_work)) return false;
    auto bump8 = [&](size_t bytes, size_t& off_out) noexcept -> bool {
        size_t rem = cur & 7u;
        if (rem != 0u && !checked_add_sz(cur, 8u - rem, cur)) return false;
        off_out = cur;
        return checked_add_sz(cur, bytes, cur);
    };
    if (!bump8(static_cast<size_t>(out.ring_cap) * sizeof(const uint8_t*), out.off_src_ptrs)) return false;
    const size_t coeff_elem_b =
        (out.fk == UepFieldKind::Gf32) ? sizeof(uint32_t)
        : ((out.fk == UepFieldKind::Gf16) ? sizeof(uint16_t) : sizeof(uint8_t));
    if (!bump8(static_cast<size_t>(out.ring_cap) * coeff_elem_b, out.off_coeffs32)) return false;
    out.off_coeffs16 = out.off_coeffs32;
    out.off_coeffs8 = out.off_coeffs32;
    if (!bump8(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_qwire)) return false;
    if (!bump8(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_qsimd)) return false;
    if (!bump8(static_cast<size_t>(out.ring_cap) * sizeof(uint16_t), out.off_raw_len)) return false;
    if (!bump8(static_cast<size_t>(out.ring_cap), out.off_tier)) return false;
    out.ord_used_words = (out.fk == UepFieldKind::Gf16) ? 512u : 1024u;
    if (!bump8(static_cast<size_t>(out.ord_used_words) * sizeof(uint64_t), out.off_ord_used)) return false;
    return align_up_64(cur, out.total_bytes);
}

[[nodiscard]] bool compute_dec_layout(const InternalStreamOptions& opts, DecLayout& out) noexcept {
    if (!compute_slot_geometry(opts, out.fk, out.plane_stride, out.gf32_plane_stride, out.slot_bytes)) return false;
    out.base_fk = out.fk;
    out.base_plane_stride = out.plane_stride;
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
    if (!bump(static_cast<size_t>(std::max<uint32_t>(256u, out.ring_cap)) * sizeof(uint16_t), out.off_known_coeffs16)) return false;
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

uint8_t uep_test_norm_cauchy_coeff_gf8(uint32_t row_label, uint64_t source_seq, uint32_t w) noexcept {
    return uep_norm_cauchy_coeff_gf8(row_label, source_seq, w);
}

UepDecoderStats uep_decoder_get_stats(const UepDecoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag) return {};
    UepDecoderStats s = dec->stats;
    s.active_vars = dec->active_vars_cnt;
    s.active_pivots = dec->active_pivots_cnt;
    s.pending_deliveries = dec->deliv_count;
    return s;
}

#if defined(SERVAL_ENABLE_TEST_HOOKS)
void uep_test_fused_dot_1dst_gf16(const serval::KernelTable& kt,
                                  uint8_t* dst_base,
                                  const uint8_t* const* srcs,
                                  const uint16_t* coeffs,
                                  uint32_t cnt,
                                  size_t plane_stride,
                                  size_t q_simd,
                                  bool accumulate) noexcept {
    fused_dot_1dst_gf16(kt, resolve_stream_isa(kt.isa), dst_base, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}

void uep_test_fused_dot_1dst_gf8(const serval::KernelTable& kt,
                                 uint8_t* dst_base,
                                 const uint8_t* const* srcs,
                                 const uint8_t* coeffs,
                                 uint32_t cnt,
                                 size_t q_simd,
                                 bool accumulate,
                                 bool all_ones_xor) noexcept {
    fused_dot_1dst_gf8(kt, resolve_stream_isa(kt.isa), dst_base, srcs, coeffs, cnt, q_simd, accumulate, all_ones_xor);
}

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

void uep_test_get_promo_state(const UepDecoder* dec,
                              bool& out_promoted,
                              uint32_t& out_fk,
                              size_t& out_plane_stride,
                              uint16_t& out_work_prev_qsimd,
                              uint32_t& out_ring_cap) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag) {
        out_promoted = false;
        out_fk = 0u;
        out_plane_stride = 0u;
        out_work_prev_qsimd = 0u;
        out_ring_cap = 0u;
        return;
    }
    out_promoted = dec->promoted_to_gf32;
    out_fk = static_cast<uint32_t>(dec->layout.fk);
    out_plane_stride = dec->layout.plane_stride;
    out_work_prev_qsimd = dec->work_prev_qsimd;
    out_ring_cap = dec->layout.ring_cap;
}

uint16_t uep_test_get_ring_qsimd(const UepDecoder* dec, uint32_t rsl) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || rsl >= dec->layout.ring_cap) {
        return 0u;
    }
    return dec->ring_qsimd[rsl];
}
#endif

// ============================================================================
// 5. Encoder Implementation
// ============================================================================

serval_status_t uep_encoder_workspace_bytes(const InternalStreamOptions* opts,
                                            size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    EncLayout lay{};
    if (!compute_enc_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    *out_bytes = lay.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_encoder_create(const InternalStreamOptions* opts,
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
    enc->dispatch_isa = resolve_stream_isa(kt->isa);
    enc->layout = lay;
    enc->session_epoch = opts->session_epoch;
    enc->next_seq = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) enc->gf8_lru[i] = static_cast<uint8_t>(i);
    enc->ring_planar = start_trivial_array<uint8_t>(base + lay.off_planar,
                                                    static_cast<size_t>(lay.ring_cap) * lay.slot_bytes);
    enc->work_planar = start_trivial_array<uint8_t>(base + lay.off_work, lay.work_bytes);
    enc->ring_qwire = start_trivial_array<uint16_t>(base + lay.off_qwire, lay.ring_cap);
    enc->ring_qsimd = start_trivial_array<uint16_t>(base + lay.off_qsimd, lay.ring_cap);
    enc->ring_raw_len = start_trivial_array<uint16_t>(base + lay.off_raw_len, lay.ring_cap);
    enc->ring_tier = start_trivial_array<uint8_t>(base + lay.off_tier, lay.ring_cap);
    enc->src_ptrs = start_trivial_array<const uint8_t*>(base + lay.off_src_ptrs, lay.ring_cap);
    uint8_t* coeff_mem = base + lay.off_coeffs32;
    enc->coeffs32 = (lay.fk == UepFieldKind::Gf32)
                        ? start_trivial_array<uint32_t>(coeff_mem, lay.ring_cap)
                        : nullptr;
    enc->coeffs16 = (lay.fk == UepFieldKind::Gf16)
                        ? start_trivial_array<uint16_t>(coeff_mem, lay.ring_cap)
                        : nullptr;
    enc->coeffs8 = (lay.fk == UepFieldKind::Gf8Cauchy)
                       ? start_trivial_array<uint8_t>(coeff_mem, lay.ring_cap)
                       : nullptr;
    enc->ord_used = start_trivial_array<uint64_t>(base + lay.off_ord_used, lay.ord_used_words);

    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

namespace {

inline void clear_uep_ord_used(UepEncoder* enc) noexcept {
    uint32_t l1 = enc->ord_dirty_l1;
    if (SERVAL_LIKELY(l1 == 0u)) {
        return;
    }
    while (l1 != 0u) {
        const uint32_t blk = serval::baseline_ctz32(l1);
        l1 &= (l1 - 1u);
        uint64_t l2 = enc->ord_dirty_l2[blk];
        enc->ord_dirty_l2[blk] = 0ULL;
        const uint32_t base_w = blk << 6u;
        while (l2 != 0ULL) {
            const uint32_t b = serval::baseline_ctz64(l2);
            l2 &= (l2 - 1ULL);
            enc->ord_used[base_w + b] = 0ULL;
        }
    }
    enc->ord_dirty_l1 = 0u;
}

[[nodiscard]] inline bool mark_uep_ord_used(UepEncoder* enc, uint32_t ord16) noexcept {
    const uint32_t w = ord16 >> 6u;
    const uint64_t bit = uint64_t{1u} << (ord16 & 63u);
    if ((enc->ord_used[w] & bit) != 0ULL) {
        return false;
    }
    enc->ord_used[w] |= bit;
    const uint32_t blk = w >> 6u;
    enc->ord_dirty_l2[blk] |= (uint64_t{1u} << (w & 63u));
    enc->ord_dirty_l1 = static_cast<uint16_t>(enc->ord_dirty_l1 | (1u << blk));
    return true;
}

[[nodiscard]] inline bool pick_next_uep_ord(const UepEncoder* enc,
                                            uint32_t start_cur,
                                            uint32_t limit,
                                            uint32_t& out_ord) noexcept {
    const uint32_t total_w = limit >> 6u;
    const uint32_t cur = start_cur & (limit - 1u);
    const uint32_t w0 = cur >> 6u;
    const uint32_t b0 = cur & 63u;
    const uint64_t first_avail = (~enc->ord_used[w0]) & (~uint64_t{0u} << b0);
    if (SERVAL_LIKELY(first_avail != 0ULL)) {
        out_ord = (w0 << 6u) + serval::baseline_ctz64(first_avail);
        return true;
    }
    for (uint32_t step = 1u; step <= total_w; ++step) {
        uint32_t w = w0 + step;
        if (w >= total_w) w -= total_w;
        const uint64_t avail = ~enc->ord_used[w];
        if (avail != 0ULL) {
            out_ord = (w << 6u) + serval::baseline_ctz64(avail);
            return true;
        }
    }
    return false;
}

}  // namespace

serval_status_t uep_encoder_reset(UepEncoder* enc, uint64_t session_epoch) noexcept {
    if (enc == nullptr || enc->magic != kUepEncMagicTag) return SERVAL_STATUS_INVALID_ARGUMENT;
    clear_uep_ord_used(enc);
    enc->session_epoch = session_epoch;
    enc->next_seq = 0u;
    enc->next_ord31 = 0u;
    enc->next_gf32_ord31 = 0u;
    enc->gf16_cursor = 0u;
    enc->endpoint_gf32_emits = 0u;
    enc->endpoint_gf16_emits = 0u;
    enc->endpoint_auto_start = 0u;
    enc->sched_turn = 0u;
    enc->endpoint_gf8_used = 0u;
    enc->endpoint_pw128_ext_used = 0u;
    std::memset(enc->endpoint_gf8_tier_cnt, 0, sizeof(enc->endpoint_gf8_tier_cnt));
    enc->endpoint_gf8_subspan = 0u;
    std::memset(enc->pw128_narrow_tier, 2, sizeof(enc->pw128_narrow_tier));
    std::memset(enc->pw128_wide_tier, 3, sizeof(enc->pw128_wide_tier));
    std::memset(enc->pw128_bank_span, 0, sizeof(enc->pw128_bank_span));
    enc->endpoint_pw128_sub16_mask = 0u;
    std::memset(enc->pw128_bank_start_seq, 0, sizeof(enc->pw128_bank_start_seq));
    enc->gf8_label_base = 0u;
    enc->cauchy_2_63_max_excl = 0u;
    std::memset(enc->gf8_label_rel, 0, sizeof(enc->gf8_label_rel));
    std::memset(enc->pw128_ext_rel, 0, sizeof(enc->pw128_ext_rel));
    for (uint32_t i = 0u; i < 64u; ++i) enc->gf8_lru[i] = static_cast<uint8_t>(i);
    enc->endpoint_has_explicit_ord = false;
    enc->endpoint_dirty = false;
    enc->tail_mode = false;
    enc->gf8_ctx_valid = false;
    enc->gf8_used_rows_mask = 0u;
    enc->gf8_used_ext_mask = 0u;
    // Preserve enc->ring_qsimd[] across reset(): ring_planar[] is not bulk-zeroed on reset,
    // so ring_qsimd[slot] tracks the dirty physical byte watermark cleared on the next pack_tiered_logical_to_slot().
    std::memset(enc->ring_qwire, 0, static_cast<size_t>(enc->layout.ring_cap) * sizeof(uint16_t));
    std::memset(enc->ring_raw_len, 0, static_cast<size_t>(enc->layout.ring_cap) * sizeof(uint16_t));
    std::memset(enc->ring_tier, 0, enc->layout.ring_cap);
    return SERVAL_STATUS_OK;
}

void uep_encoder_destroy(UepEncoder* enc) noexcept {
    if (enc != nullptr && enc->magic == kUepEncMagicTag) {
        enc->magic = 0u;
    }
}

namespace {

// -----------------------------------------------------------------------------
// Vectorized 4-Plane `GF(2^8) -> GF(2^32)` Tower Promotion & Striped Dot Kernel
//
//  Interleaved GF(2^8) ring slot `src_ptrs[i]` (zero-padded out to `ring_qsimd`):
//    [ b_0, b_1, b_2, b_3 | b_4, b_5, b_6, b_7 | ... ]   (256 B strip = 64 quads)
//       |    |    |    |
//       v    v    v    v   `uep_deinterleave4_planes` (vpshufb / vuzp / shuffle)
//    +----+----+----+----+
//    | p0 | p2 | p1 | p3 | -> 4 x 64 B stage planes (basis {1, v, u, u*v} in GF(2^32))
//    +----+----+----+----+
//              |           batched B=6..8 sources -> `fused_dot_1dst_gf32`
//              v           (register-pinned 4-plane Karatsuba + GFNI / split-nibble MAC)
//    `body + {0,1,2,3} * wire_qwire + p_off`
//
//  Algebraic Rank Guarantee:
//    Each promoted repair row evaluates c_j = 1 / (X_r (+) y_j) at X_r in GF(2^32) \ GF(2^16).
//    Clearing denominators across any mixed-scope byte-Cauchy rows plus this GF(2^32) row
//    yields a determinant numerator N(X_r) in GF(2^8)[X_r] of degree <= 3 < 4 = [GF(2^32):GF(2^8)],
//    so det != 0 holds across 100% of admissible erasure triples (including all 4,029 mixed-scope
//    byte-Cauchy singularities).
// -----------------------------------------------------------------------------
SERVAL_NOINLINE void fused_dot_1dst_gf8_slots_to_gf32(StreamIsa s_isa,
                                                      uint8_t* dst,
                                                      const uint8_t* const* srcs,
                                                      const uint16_t* src_qsimd8,
                                                      const uint32_t* coeffs,
                                                      uint32_t cnt,
                                                      size_t dst_plane_stride,
                                                      size_t dst_qwire,
                                                      bool accumulate) noexcept {
    if (dst_qwire == 0u) return;
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
    if (s_isa == StreamIsa::WasmSimd128) {
        stream_uep_gf8_to_gf32_dot_1dst_wasm_simd128(
            dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
        return;
    }
    stream_uep_gf8_to_gf32_dot_1dst_scalar(
        dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
#else
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
    if (s_isa == StreamIsa::NeonSha3) {
        stream_uep_gf8_to_gf32_dot_1dst_neon_sha3(
            dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
        return;
    }
#endif
    const serval::IsaLevel isa = (static_cast<uint8_t>(s_isa) < 8u)
                                     ? static_cast<serval::IsaLevel>(s_isa)
                                     : serval::IsaLevel::Scalar;
    switch (isa) {
        case serval::IsaLevel::Avx512Gfni:
#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
            stream_uep_gf8_to_gf32_dot_1dst_avx512_gfni(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
#else
            [[fallthrough]];
#endif
        case serval::IsaLevel::Avx512:
#if defined(SERVAL_HAS_AVX512_KERNELS)
            stream_uep_gf8_to_gf32_dot_1dst_avx512(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
#else
            [[fallthrough]];
#endif
        case serval::IsaLevel::Avx2Gfni:
#if defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
            stream_uep_gf8_to_gf32_dot_1dst_avx2_gfni(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
#else
            [[fallthrough]];
#endif
        case serval::IsaLevel::Avx2:
#if defined(SERVAL_HAS_AVX2_KERNELS)
            stream_uep_gf8_to_gf32_dot_1dst_avx2(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
#else
            [[fallthrough]];
#endif
        case serval::IsaLevel::Avx128:
#if defined(SERVAL_HAS_AVX128_KERNELS)
            stream_uep_gf8_to_gf32_dot_1dst_avx128(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
#else
            [[fallthrough]];
#endif
        case serval::IsaLevel::Ssse3:
#if defined(SERVAL_HAS_SSSE3_KERNELS)
            stream_uep_gf8_to_gf32_dot_1dst_ssse3(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
#else
            [[fallthrough]];
#endif
        case serval::IsaLevel::Neon:
#if defined(SERVAL_HAS_NEON_KERNELS) || (defined(SERVAL_SWIFTPM_BUILD) && (defined(__aarch64__) || defined(_M_ARM64)))
            stream_uep_gf8_to_gf32_dot_1dst_neon(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
#else
            [[fallthrough]];
#endif
        case serval::IsaLevel::Scalar:
        default:
            stream_uep_gf8_to_gf32_dot_1dst_scalar(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
    }
#endif
}

SERVAL_NOINLINE void emit_direct_gf32_planar(UepEncoder* enc,
                                               uint64_t win_start,
                                               const uint8_t* active_rel,
                                               uint32_t active_cnt,
                                               uint32_t wire_ord16,
                                               size_t P,
                                               size_t q_simd) noexcept {
    UepGf32CauchyInvHoist inv_h(uep_cauchy_x_r_impl(enc->session_epoch, wire_ord16));
    for (uint32_t i = 0u; i < active_cnt; ++i) {
        const uint64_t s_seq = win_start + active_rel[i];
        enc->coeffs32[i] = inv_h.eval_seq(s_seq);
    }
    fused_dot_1dst_gf32(enc->dispatch_isa, enc->work_planar, enc->src_ptrs, enc->coeffs32,
                        active_cnt, P, q_simd, /*accumulate=*/false);
}

SERVAL_NOINLINE void emit_promoted_gf32_striped(UepEncoder* enc,
                                                uint64_t win_start,
                                                const uint8_t* active_rel,
                                                uint32_t active_cnt,
                                                uint32_t wire_ord16,
                                                uint16_t wire_qwire,
                                                uint8_t* body) noexcept {
    if (wire_qwire == 0u) return;
    uint32_t c32_all[256];
    uint16_t qs_all[256];
    const uint32_t rmask = enc->layout.ring_mask;
    UepGf32CauchyInvHoist inv_h(uep_cauchy_x_r_impl(enc->session_epoch, wire_ord16));
    for (uint32_t i = 0u; i < active_cnt; ++i) {
        const uint64_t s_seq = win_start + active_rel[i];
        const uint32_t sl = static_cast<uint32_t>(s_seq) & rmask;
        c32_all[i] = inv_h.eval_seq(s_seq);
        qs_all[i] = enc->ring_qsimd[sl];
    }
    fused_dot_1dst_gf8_slots_to_gf32(enc->dispatch_isa, body, enc->src_ptrs, qs_all, c32_all,
                                     active_cnt, wire_qwire, wire_qwire, /*accumulate=*/false);
}

SERVAL_NOINLINE void emit_promoted_pw128_sub16_striped(UepEncoder* enc,
                                                       uint64_t win_start,
                                                       const uint8_t* active_rel,
                                                       uint32_t active_cnt,
                                                       uint32_t bank_idx,
                                                       uint16_t wire_qwire,
                                                       const uint16_t* cached_qs,
                                                       uint8_t* body) noexcept {
    if (wire_qwire == 0u) return;
    uint32_t c32_all[256];
    const uint16_t* const srow = kPriorityWidth128.sub16[bank_idx & 3u].data();
    const uint32_t base_col = static_cast<uint32_t>(win_start) & 127u;
    if (SERVAL_LIKELY(cached_qs != nullptr)) {
        if (SERVAL_LIKELY(active_rel == nullptr)) {
            for (uint32_t i = 0u; i < active_cnt; ++i) {
                c32_all[i] = srow[(base_col + i) & 127u];
            }
        } else {
            for (uint32_t i = 0u; i < active_cnt; ++i) {
                c32_all[i] = srow[(base_col + active_rel[i]) & 127u];
            }
        }
        fused_dot_1dst_gf8_slots_to_gf32(enc->dispatch_isa, body, enc->src_ptrs, cached_qs, c32_all,
                                         active_cnt, wire_qwire, wire_qwire, /*accumulate=*/false);
        return;
    }
    uint16_t qs_all[256];
    const uint32_t rmask = enc->layout.ring_mask;
    for (uint32_t i = 0u; i < active_cnt; ++i) {
        const uint32_t rel_i = active_rel[i];
        const uint32_t sl = static_cast<uint32_t>(win_start + rel_i) & rmask;
        c32_all[i] = srow[(base_col + rel_i) & 127u];
        qs_all[i] = enc->ring_qsimd[sl];
    }
    fused_dot_1dst_gf8_slots_to_gf32(enc->dispatch_isa, body, enc->src_ptrs, qs_all, c32_all,
                                     active_cnt, wire_qwire, wire_qwire, /*accumulate=*/false);
}

[[nodiscard]] SERVAL_NOINLINE bool uep_encoder_emit_spans_ok(const UepEncoder* enc,
                                                             const uint8_t* out_wire,
                                                             size_t out_cap,
                                                             const size_t* out_written) noexcept {
    ByteSpan sp_ws{}, sp_out{}, sp_wr{};
    if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
        !make_span(out_written, sizeof(*out_written), sp_wr) ||
        spans_overlap(sp_ws, sp_wr)) {
        return false;
    }
    if (out_cap > 0u) {
        if (!make_span(out_wire, out_cap, sp_out) ||
            spans_overlap(sp_ws, sp_out) ||
            spans_overlap(sp_out, sp_wr)) {
            return false;
        }
    }
    return true;
}

serval_status_t uep_encoder_emit_core(UepEncoder* enc,
                                      uint64_t repair_ord,
                                      bool use_exact_raw_cap,
                                      uint32_t exact_max_raw_bytes,
                                      bool allow_tier_fallback,
                                      uint8_t* out_wire,
                                      size_t out_cap,
                                      size_t* out_written,
                                      bool from_auto_request = false,
                                      int pw128_sub16_bank = -1) noexcept {
    if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kUepEncMagicTag || out_written == nullptr ||
                        (out_cap > 0u && out_wire == nullptr))) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    uint32_t ord31 = 0u;
    uint32_t directive = 0u;
    uint8_t custom_span = 0u;
    uint16_t qwire_cap = 0u;
    bool force_gf32_tail = false;
    if (!validate_and_split_repair_ord(repair_ord, ord31, directive, custom_span, qwire_cap, force_gf32_tail)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_written = 0u;
    if (enc->next_seq == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    const UepFieldKind fk = enc->layout.fk;
    if (force_gf32_tail) {
        if (fk == UepFieldKind::Gf16) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (ord31 >= 65536u) {
            return SERVAL_STATUS_EXHAUSTED;
        }
    } else {
        if (fk == UepFieldKind::Gf8Cauchy && ord31 >= uep_gf8_row_limit(enc->opts.w)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (fk == UepFieldKind::Gf16 && ord31 >= 32768u) {
            return SERVAL_STATUS_EXHAUSTED;
        }
        if (fk == UepFieldKind::Gf32 && ord31 >= 65536u) {
            return SERVAL_STATUS_EXHAUSTED;
        }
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

    } else {
        max_tier = ((ord31 & 1u) == 0u) ? 0u : 2u;
    }

    const bool has_len_filter = use_exact_raw_cap || (qwire_cap > 0u);
    bool fell_back_tier = false;
    uint8_t sub_mode = kUepSubAll;
    uint64_t mask_or_runs = 0u;
    uint8_t active_rel[256];
    uint32_t active_cnt = 0u;
    bool subset_ready = false;

    // Hot fastpaths: skip elig[256] stack zeroing & collect_for_tier on unfiltered ALL / <=64 tier scopes!
    if (SERVAL_LIKELY(!has_len_filter && !scoped_single_h_run)) {
        if (max_tier >= 2u) {
            sub_mode = kUepSubAll;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (uint32_t i = 0u; i < avail; ++i) active_rel[i] = static_cast<uint8_t>(i);
            active_cnt = avail;
            subset_ready = true;
        } else if (avail <= 64u) {
            const uint32_t rmask = enc->layout.ring_mask;
            const uint8_t* const rtier = enc->ring_tier;
            uint64_t m64 = 0u;
            for (uint32_t i = 0u; i < avail; ++i) {
                const uint32_t sl = static_cast<uint32_t>(win_start + i) & rmask;
                if (rtier[sl] <= max_tier) {
                    m64 |= (uint64_t{1u} << i);
                    active_rel[active_cnt++] = static_cast<uint8_t>(i);
                }
            }
            if (SERVAL_LIKELY(active_cnt > 0u)) {
                if (active_cnt == avail) {
                    sub_mode = kUepSubAll;
                } else {
                    sub_mode = kUepSubMask64;
                    mask_or_runs = m64;
                }
                subset_ready = true;
            } else if (!allow_tier_fallback) {
                return SERVAL_STATUS_NEED_MORE_PACKETS;
            }
        }
    }

    uint8_t elig[256];
    uint32_t n_elig = active_cnt;
    auto len_eligible = [&](uint32_t sl) noexcept -> bool {
        if (use_exact_raw_cap) return enc->ring_raw_len[sl] <= exact_max_raw_bytes;
        if (qwire_cap > 0u) return enc->ring_qwire[sl] <= qwire_cap;
        return true;
    };
    if (SERVAL_UNLIKELY(!subset_ready)) {
        auto collect_for_tier = [&](uint8_t tier_cap) noexcept {
            std::memset(elig, 0, avail);
            n_elig = 0u;
            const bool tier_filt = (tier_cap < 2u);
            auto pos_ok = [&](uint32_t rel_i) noexcept -> bool {
                const uint32_t sl = static_cast<uint32_t>(win_start + rel_i) & enc->layout.ring_mask;
                if (tier_filt && enc->ring_tier[sl] > tier_cap) return false;
                if (has_len_filter && !len_eligible(sl)) return false;
                return true;
            };
            if (!tier_filt && !has_len_filter && !scoped_single_h_run) {
                for (uint32_t i = 0u; i < avail; ++i) elig[i] = 1u;
                n_elig = avail;
            } else if (scoped_single_h_run && tier_cap == 0u) {
                int32_t i = static_cast<int32_t>(avail) - 1;
                while (i >= 0 && !pos_ok(static_cast<uint32_t>(i))) --i;
                if (i >= 0) {
                    const int32_t end_i = i;
                    while (i >= 0 && pos_ok(static_cast<uint32_t>(i))) --i;
                    const uint32_t start_i = static_cast<uint32_t>(i + 1);
                    for (uint32_t k = start_i; k <= static_cast<uint32_t>(end_i); ++k) {
                        elig[k] = 1u;
                        ++n_elig;
                    }
                }
            } else {
                for (uint32_t i = 0u; i < avail; ++i) {
                    if (pos_ok(i)) {
                        elig[i] = 1u;
                        ++n_elig;
                    }
                }
            }
        };

        collect_for_tier(max_tier);
        if (n_elig == 0u && allow_tier_fallback && max_tier < 2u) {
            if (max_tier == 0u) {
                collect_for_tier(1u);
                if (n_elig > 0u) {
                    max_tier = 1u;
                    fell_back_tier = true;
                }
            }
            if (n_elig == 0u) {
                collect_for_tier(2u);
                if (n_elig > 0u) {
                    max_tier = 2u;
                    fell_back_tier = true;
                }
            }
        }
        if (n_elig == 0u) {
            return SERVAL_STATUS_NEED_MORE_PACKETS;
        }
    }

    // -------------------------------------------------------------------------
    // Self-Describing 20-Byte UEP Wire Header (14B Authenticated Descriptor):
    //
    //  Byte:   0         1         2..3         4..5              6..13
    //       +------+----------+------------+------------+----------------------+
    //       | mode | epoch_8  | wire_qwire | avail_span |     mask_or_runs     |
    //       +------+----------+------------+------------+----------------------+
    //       |<------------- 14B CRC-16/CCITT Scope Descriptor ---------------->|
    //  Byte:    14..15        16..17       18..19
    //       +------------+------------+------------+
    //       |  crc16_le  |   ord16    |  end_lo16  |
    //       +------------+------------+------------+
    //
    //  `mode` (Byte 0) orthogonally encodes field family & active support format:
    //    - Bits [7:4] `wire_family`: 0xA0 = GF(2^32), 0xB0 = GF(2^8), 0xC0 = GF(2^16)
    //    - Bits [3:2] tier contract: 0x04 = ExplicitHOnly, 0x08 = FallbackNonH (MED/ALL)
    //    - Bits [1:0] `sub_mode`:    0 = All (full window), 1 = Mask64 (64b bitmap),
    //                                2 = Runs4 (<=4 [off8,len8]), 3 = Anchor48 (off8+span8+48b)
    //
    //  Exact-Coverage Escalation Invariant:
    //    When `avail > 64`, `total_runs > 4`, and `last_act - first_act + 1 > 48`
    //    (e.g., 64 alternating HIGH slots across W=128), neither `Runs4` nor `Anchor48`
    //    can encode 100% of target-tier slots. Rather than silently truncating older
    //    HIGH/MED slots, we escalate cleanly to `kUepSubAll` (`FallbackNonH = 0x08`,
    //    `mask_or_runs = 0`) whenever all window slots satisfy `len_eligible`.
    // -------------------------------------------------------------------------
    if (subset_ready) {
        // Already populated sub_mode, mask_or_runs, active_rel, active_cnt.
    } else if (n_elig == avail) {
        sub_mode = kUepSubAll;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t i = 0u; i < avail; ++i) active_rel[active_cnt++] = static_cast<uint8_t>(i);
    } else if (avail <= 64u) {
        sub_mode = kUepSubMask64;
        uint64_t m64 = 0u;
        for (uint32_t i = 0u; i < avail; ++i) {
            if (elig[i] != 0u) {
                m64 |= (uint64_t{1u} << i);
                active_rel[active_cnt++] = static_cast<uint8_t>(i);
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
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t k = 0u; k < all_runs[r].len; ++k) {
                    active_rel[active_cnt++] = static_cast<uint8_t>(static_cast<uint32_t>(all_runs[r].off) + k);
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
                    active_rel[active_cnt++] = static_cast<uint8_t>(first_act + k);
                }
            }
            mask_or_runs = static_cast<uint64_t>(first_act) |
                           (static_cast<uint64_t>(span48) << 8u) |
                           (m48 << 16u);
        } else {
            bool all_len_ok = true;
            if (has_len_filter) {
                for (uint32_t i = 0u; i < avail; ++i) {
                    const uint32_t sl = static_cast<uint32_t>(win_start + i) & enc->layout.ring_mask;
                    if (!len_eligible(sl)) {
                        all_len_ok = false;
                        break;
                    }
                }
            }
            if (allow_tier_fallback && SERVAL_LIKELY(all_len_ok)) {
                sub_mode = kUepSubAll;
                mask_or_runs = 0u;
                fell_back_tier = true;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t i = 0u; i < avail; ++i) {
                    active_rel[active_cnt++] = static_cast<uint8_t>(i);
                }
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
                            active_rel[active_cnt++] = static_cast<uint8_t>(eff_first + k);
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
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                        for (uint32_t k = 0u; k < rd.len; ++k) {
                            active_rel[active_cnt++] = static_cast<uint8_t>(static_cast<uint32_t>(rd.off) + k);
                        }
                    }
                    mask_or_runs = load_le64_u(rbytes);
                }
            }
        }
    }

    const bool non_h_scope_enc = (max_tier > 0u || fell_back_tier);
    const bool explicit_h_only_enc = !non_h_scope_enc;
    const uint8_t base_hdr_mode = static_cast<uint8_t>(
        field_kind_to_family(fk) |
        (non_h_scope_enc ? kUepHdrFallbackNonH : 0u) |
        (explicit_h_only_enc ? kUepHdrExplicitHOnly : 0u) |
        sub_mode);

    uint16_t max_qwire = 0u;
    const uint32_t max_gf8_rows = (fk == UepFieldKind::Gf8Cauchy) ? uep_gf8_row_limit(enc->opts.w) : 0u;
    const bool emit_pw128_sub16 = (pw128_sub16_bank >= 0 && pw128_sub16_bank < 4 && !explicit_h_only_enc && max_gf8_rows > 0u);
    uint32_t gf8_row_label = 0u;
    bool same_gf8_ctx = false;
    bool promote_emit_gf32 = (force_gf32_tail || emit_pw128_sub16) && (max_gf8_rows > 0u);
    if (max_gf8_rows > 0u) {
        same_gf8_ctx = enc->gf8_ctx_valid &&
                       enc->gf8_ctx_newest == newest_seq &&
                       ((enc->gf8_ctx_mode & 0xF3u) == (base_hdr_mode & 0xF3u)) &&
                       enc->gf8_ctx_span == static_cast<uint16_t>(avail) &&
                       enc->gf8_ctx_mask == mask_or_runs;
        if (!promote_emit_gf32) {
            gf8_row_label = ord31;
            const bool row_already_used_in_ctx =
                (gf8_row_label < 64u)
                    ? (((enc->gf8_used_rows_mask >> gf8_row_label) & 1ULL) != 0ULL)
                    : (((enc->gf8_used_ext_mask >> (gf8_row_label - 64u)) & 1u) != 0u);
            if (same_gf8_ctx && row_already_used_in_ctx) {
                promote_emit_gf32 = true;
            }
        }
    }

    uint16_t* const src_qs8 = enc->gf8_ctx_qsimd;
    uint16_t min_qsimd = 0xFFFFu;
    if (same_gf8_ctx) {
        max_qwire = enc->gf8_ctx_max_qwire;
        min_qsimd = enc->gf8_ctx_min_qsimd;
    } else {
        enc->gf8_ctx_valid = false;
        size_t sum_qsimd = 0u;
        for (uint32_t i = 0u; i < active_cnt; ++i) {
            const uint32_t sl = static_cast<uint32_t>(win_start + active_rel[i]) & enc->layout.ring_mask;
            const uint16_t qw_i = enc->ring_qwire[sl];
            const uint16_t qs_i = enc->ring_qsimd[sl];
            if (qw_i > max_qwire) max_qwire = qw_i;
            if (qs_i < min_qsimd) min_qsimd = qs_i;
            sum_qsimd += qs_i;
            src_qs8[i] = qs_i;
            enc->src_ptrs[i] = enc->ring_planar + static_cast<size_t>(sl) * enc->layout.slot_bytes;
        }
        if (static_cast<size_t>(active_cnt) * static_cast<size_t>(max_qwire) <= sum_qsimd + 1024u) {
            min_qsimd = max_qwire;
        }
    }

    if (promote_emit_gf32 && !emit_pw128_sub16 && ord31 >= 65536u) {
        return SERVAL_STATUS_EXHAUSTED;
    }
    const uint32_t wire_ord16 = emit_pw128_sub16 ? static_cast<uint32_t>(pw128_sub16_bank) : (ord31 & 0xFFFFu);
    const UepFieldKind wire_fk = promote_emit_gf32 ? UepFieldKind::Gf32 : fk;
    const uint16_t wire_qwire =
        promote_emit_gf32 ? static_cast<uint16_t>((max_qwire + 3u) >> 2u) : max_qwire;
    const uint8_t hdr_mode = static_cast<uint8_t>(
        field_kind_to_family(wire_fk) |
        (emit_pw128_sub16 ? (kUepHdrFallbackNonH | kUepHdrExplicitHOnly)
                          : ((non_h_scope_enc ? kUepHdrFallbackNonH : 0u) |
                             (explicit_h_only_enc ? kUepHdrExplicitHOnly : 0u))) |
        sub_mode);

    const size_t unit_b = field_kind_unit_bytes(wire_fk);
    const size_t total_wire = kUepWireHeaderBytes + unit_b * static_cast<size_t>(wire_qwire);
    if (out_wire == nullptr || out_cap < total_wire) {
        *out_written = total_wire;
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t P = enc->layout.plane_stride;
    const size_t q_simd = round_qwire_to_qsimd(max_qwire, P);
    uint8_t* const body = out_wire + kUepWireHeaderBytes;

    if (emit_pw128_sub16) {
        emit_promoted_pw128_sub16_striped(enc, win_start, (sub_mode == kUepSubAll) ? nullptr : active_rel, active_cnt, wire_ord16, wire_qwire, src_qs8, body);
    } else if (promote_emit_gf32) {
        emit_promoted_gf32_striped(enc, win_start, active_rel, active_cnt, wire_ord16, wire_qwire, body);
    } else if (fk == UepFieldKind::Gf32) {
        emit_direct_gf32_planar(enc, win_start, active_rel, active_cnt, wire_ord16, P, q_simd);
    } else if (fk == UepFieldKind::Gf16) {
        uint16_t* c16 = enc->coeffs16;
        const uint64_t emix = (enc->session_epoch * 0x9E3779B97F4A7C15ULL) ^ 0x2545F4914F6CDD1DULL;
        const uint16_t b14 = static_cast<uint16_t>((emix ^ (emix >> 16u)) & 0x3FFFu);
        const uint16_t ord14 = static_cast<uint16_t>((ord31 & 0x7FFFu) >> 1u);
        const uint16_t perm14 = static_cast<uint16_t>((0x2F2Du * ord14 + b14) & 0x3FFFu);
        const uint16_t x_r = static_cast<uint16_t>(0x8000u | (perm14 << 1u) | (ord31 & 1u));
        const auto& g16 = serval::gf16_log_exp_tables();
        for (uint32_t i = 0u; i < active_cnt; ++i) {
            const uint16_t y_s = static_cast<uint16_t>((win_start + active_rel[i]) & 0x7FFFu);
            const uint16_t diff = static_cast<uint16_t>(x_r ^ y_s);
            c16[i] = g16.exp_table[65535u - g16.log_table[diff]];
        }
        if (out_cap >= kUepWireHeaderBytes + 2u * P) {
            fused_dot_1dst_gf16(*enc->kt, enc->dispatch_isa, body, enc->src_ptrs, c16,
                                active_cnt, P, q_simd, /*accumulate=*/false);
            if (wire_qwire < P) {
                std::memmove(body + wire_qwire, body + P, wire_qwire);
            }
        } else {
            fused_dot_1dst_gf16(*enc->kt, enc->dispatch_isa, enc->work_planar, enc->src_ptrs, c16,
                                active_cnt, P, q_simd, /*accumulate=*/false);
            std::memcpy(body + 0u * wire_qwire, enc->work_planar + 0u * P, wire_qwire);
            std::memcpy(body + 1u * wire_qwire, enc->work_planar + 1u * P, wire_qwire);
        }
    } else {
        uint8_t* c8_buf = enc->coeffs8;
        const uint8_t* c8 = c8_buf;
        if (gf8_row_label > 0u) {
            if (SERVAL_LIKELY(enc->opts.w <= 128u)) {
                const uint8_t* const crow = kPriorityWidth128.c[gf8_row_label].data();
                const uint32_t base_col = static_cast<uint32_t>(win_start) & 127u;
                if (sub_mode == kUepSubAll && base_col + active_cnt <= 128u) {
                    c8 = crow + base_col;
                } else {
                    for (uint32_t i = 0u; i < active_cnt; ++i) {
                        c8_buf[i] = crow[(base_col + active_rel[i]) & 127u];
                    }
                }
            } else {
                for (uint32_t i = 0u; i < active_cnt; ++i) {
                    c8_buf[i] = uep_norm_cauchy_coeff_gf8(gf8_row_label, win_start + active_rel[i], enc->opts.w);
                }
            }
        }
        const bool is_xor_r0 = (gf8_row_label == 0u);
        const uint8_t* const c8_varlen = is_xor_r0 ? nullptr : c8;
        const StreamIsa cur_s_isa = enc->dispatch_isa;
        if (min_qsimd >= max_qwire || max_qwire <= 256u) {
            fused_dot_1dst_gf8(*enc->kt, cur_s_isa, body, enc->src_ptrs, c8,
                               active_cnt, max_qwire, /*accumulate=*/false, is_xor_r0);
        } else if (is_xor_r0 || cur_s_isa != StreamIsa::Scalar) {
#if defined(__wasm_simd128__) && defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
            if (cur_s_isa == StreamIsa::WasmSimd128) {
                stream_uep_gf8_varlen_dot_1dst_wasm_simd128(
                    body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
            } else {
                stream_uep_gf8_varlen_dot_1dst_scalar(
                    body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
            }
#else
            switch (cur_s_isa) {
#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
                case StreamIsa::Avx512Gfni:
                    stream_uep_gf8_varlen_dot_1dst_avx512_gfni(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
                case StreamIsa::Avx512:
                    stream_uep_gf8_varlen_dot_1dst_avx512(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
#endif
#if defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
                case StreamIsa::Avx2Gfni:
                    stream_uep_gf8_varlen_dot_1dst_avx2_gfni(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
                case StreamIsa::Avx2:
                    stream_uep_gf8_varlen_dot_1dst_avx2(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
                case StreamIsa::Avx128:
                    stream_uep_gf8_varlen_dot_1dst_avx128(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
                case StreamIsa::Ssse3:
                    stream_uep_gf8_varlen_dot_1dst_ssse3(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
                case StreamIsa::NeonSha3:
                    stream_uep_gf8_varlen_dot_1dst_neon_sha3(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
#endif
#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
                case StreamIsa::Neon:
                    stream_uep_gf8_varlen_dot_1dst_neon(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
#endif
                default:
                    stream_uep_gf8_varlen_dot_1dst_scalar(
                        body, enc->src_ptrs, src_qs8, c8_varlen, active_cnt, max_qwire, false);
                    break;
            }
#endif
        } else {
            // 128 B watermark strip-skipping: skips trailing zero padding on shorter variable-length packets!
            const uint8_t* tile_srcs[256];
            uint8_t tile_c8[256];
            constexpr size_t kStrip = 128u;
            for (size_t off = 0u; off < max_qwire; off += kStrip) {
                const size_t tile = std::min<size_t>(kStrip, static_cast<size_t>(max_qwire) - off);
                uint32_t n_act = 0u;
                if (is_xor_r0) {
                    for (uint32_t i = 0u; i < active_cnt; ++i) {
                        if (src_qs8[i] > off) {
                            tile_srcs[n_act++] = enc->src_ptrs[i] + off;
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < active_cnt; ++i) {
                        if (src_qs8[i] > off) {
                            tile_srcs[n_act] = enc->src_ptrs[i] + off;
                            tile_c8[n_act] = c8[i];
                            ++n_act;
                        }
                    }
                }
                fused_dot_1dst_gf8(*enc->kt, enc->dispatch_isa, body + off, tile_srcs, tile_c8,
                                   n_act, tile, /*accumulate=*/false, is_xor_r0);
            }
        }
    }

    if (max_gf8_rows > 0u && !promote_emit_gf32) {
        if (!same_gf8_ctx) {
            enc->gf8_ctx_valid = true;
            enc->gf8_ctx_newest = newest_seq;
            enc->gf8_ctx_mode = base_hdr_mode;
            enc->gf8_ctx_span = static_cast<uint16_t>(avail);
            enc->gf8_ctx_mask = mask_or_runs;
            enc->gf8_ctx_max_qwire = max_qwire;
            enc->gf8_ctx_min_qsimd = min_qsimd;
            enc->gf8_used_rows_mask = (gf8_row_label < 64u) ? (uint64_t{1u} << gf8_row_label) : 0ULL;
            enc->gf8_used_ext_mask = (gf8_row_label >= 64u)
                ? static_cast<uint16_t>(uint16_t{1u} << (gf8_row_label - 64u)) : uint16_t{0u};
        } else if (gf8_row_label < 64u) {
            enc->gf8_used_rows_mask |= (uint64_t{1u} << gf8_row_label);
        } else {
            enc->gf8_used_ext_mask = static_cast<uint16_t>(
                enc->gf8_used_ext_mask | static_cast<uint16_t>(uint16_t{1u} << (gf8_row_label - 64u)));
        }
    }

    out_wire[0] = hdr_mode;
    out_wire[1] = static_cast<uint8_t>(enc->session_epoch & 0xFFu);
    store_le16_u(out_wire + 2u, wire_qwire);
    store_le16_u(out_wire + 4u, static_cast<uint16_t>(avail));
    store_le64(out_wire + 6u, mask_or_runs);
    const uint16_t end_lo16 = static_cast<uint16_t>((newest_seq + 1u) & 0xFFFFu);
    const uint16_t crc = compute_uep_hdr_crc16(out_wire, wire_ord16, enc->session_epoch, newest_seq);
    store_le16_u(out_wire + 14u, crc);
    store_le16_u(out_wire + 16u, static_cast<uint16_t>(wire_ord16));
    store_le16_u(out_wire + 18u, end_lo16);

    if (!promote_emit_gf32) {
        if (fk == UepFieldKind::Gf32) {
            std::memcpy(body + 0u * wire_qwire, enc->work_planar + 0u * P, wire_qwire);
            std::memcpy(body + 1u * wire_qwire, enc->work_planar + 1u * P, wire_qwire);
            std::memcpy(body + 2u * wire_qwire, enc->work_planar + 2u * P, wire_qwire);
            std::memcpy(body + 3u * wire_qwire, enc->work_planar + 3u * P, wire_qwire);
        }
    }

    // E-13: Centralize successful row accounting across explicit & automatic emissions!
    // Auto-only endpoints stay 100% O(1) without touching the 4-8 KiB ord_used bitmap;
    // explicit uep_encoder_emit_repair lazily materializes prior auto emits into ord_used.
    if (wire_fk == UepFieldKind::Gf8Cauchy) {
        const uint64_t prev_ep_gf8 = enc->endpoint_gf8_used;
        const uint16_t prev_ep_ext = enc->endpoint_pw128_ext_used;
        const uint32_t cauchy_lim = uep_gf8_cauchy_limit(enc->opts.w);
        if (gf8_row_label < 64u) {
            enc->endpoint_gf8_used |= (uint64_t{1u} << gf8_row_label);
        } else {
            enc->endpoint_pw128_ext_used = static_cast<uint16_t>(
                enc->endpoint_pw128_ext_used | static_cast<uint16_t>(uint16_t{1u} << (gf8_row_label - 64u)));
        }
        const uint8_t actual_wire_tier =
            explicit_h_only_enc ? 0u : ((sub_mode == kUepSubAll) ? 2u : 1u);
        if (enc->endpoint_gf8_tier_cnt[actual_wire_tier] < 255u) {
            ++enc->endpoint_gf8_tier_cnt[actual_wire_tier];
        }
        const uint64_t full_avail_emit = std::min<uint64_t>(enc->opts.w, enc->next_seq);
        if (sub_mode != kUepSubAll || static_cast<uint64_t>(avail) < full_avail_emit) {
            enc->endpoint_gf8_subspan |= 1u;
        }
        if (use_exact_raw_cap) {
            enc->endpoint_gf8_subspan |= 2u;
        }
        if (enc->opts.w <= 128u) {
            int bank_idx = -1;
            bool is_scoped_top = false;
            if (gf8_row_label == 64u) {
                bank_idx = 0;
                is_scoped_top = true;
            } else if (gf8_row_label <= 1u) {
                bank_idx = 0;
            } else if (gf8_row_label >= 65u && gf8_row_label < kPw128TotalRows) {
                bank_idx = 1 + static_cast<int>((gf8_row_label - 65u) / 3u);
                is_scoped_top = (((gf8_row_label - 65u) % 3u) == 2u);
            }
            if (bank_idx >= 0) {
                uint32_t bl0 = 0u, bl1 = 1u, bl2 = 64u;
                if (bank_idx > 0) {
                    const uint32_t bbase = 65u + 3u * static_cast<uint32_t>(bank_idx - 1);
                    bl0 = bbase;
                    bl1 = bbase + 1u;
                    bl2 = bbase + 2u;
                }
                auto was_lbl_busy = [&](uint32_t m) noexcept -> bool {
                    const uint16_t r = (m < 64u) ? enc->gf8_label_rel[m] : enc->pw128_ext_rel[m - 64u];
                    if (r != 0u && win_start < enc->gf8_label_base + static_cast<uint64_t>(r)) {
                        return true;
                    }
                    return (m < 64u)
                               ? (((prev_ep_gf8 >> m) & 1ULL) != 0ULL)
                               : (((prev_ep_ext >> (m - 64u)) & 1u) != 0u);
                };
                const bool bank_was_fresh = !was_lbl_busy(bl0) && !was_lbl_busy(bl1) && !was_lbl_busy(bl2);
                const uint8_t sp_tag = (!use_exact_raw_cap && avail <= 254u)
                    ? static_cast<uint8_t>(avail) : uint8_t{255u};
                if (bank_was_fresh) {
                    enc->pw128_bank_span[bank_idx] = sp_tag;
                    enc->pw128_bank_start_seq[bank_idx] = win_start;
                    enc->pw128_narrow_tier[bank_idx] = is_scoped_top ? actual_wire_tier : 2u;
                    enc->pw128_wide_tier[bank_idx] = 3u;
                } else if (is_scoped_top) {
                    enc->pw128_narrow_tier[bank_idx] = actual_wire_tier;
                    enc->pw128_bank_span[bank_idx] = sp_tag;
                    if (win_start < enc->pw128_bank_start_seq[bank_idx]) {
                        enc->pw128_bank_start_seq[bank_idx] = win_start;
                    }
                } else {
                    if (enc->pw128_bank_span[bank_idx] == 0u) {
                        enc->pw128_bank_span[bank_idx] = sp_tag;
                    }
                    if (win_start < enc->pw128_bank_start_seq[bank_idx]) {
                        enc->pw128_bank_start_seq[bank_idx] = win_start;
                    }
                    if (actual_wire_tier > enc->pw128_narrow_tier[bank_idx]) {
                        enc->pw128_wide_tier[bank_idx] = actual_wire_tier;
                    }
                }
            }
        }
        const uint64_t excl_end = newest_seq + 1u;
        if (gf8_row_label >= 2u && gf8_row_label < 64u && excl_end > enc->cauchy_2_63_max_excl) {
            enc->cauchy_2_63_max_excl = excl_end;
        }
        if (SERVAL_LIKELY(excl_end > enc->gf8_label_base)) {
            if (SERVAL_UNLIKELY(excl_end - enc->gf8_label_base > 65535u)) {
                const uint64_t new_base = (excl_end > 256u) ? (excl_end - 256u) : 0u;
                const uint64_t shift = new_base - enc->gf8_label_base;
                for (uint32_t m = 0u; m < 64u; ++m) {
                    const uint64_t r = enc->gf8_label_rel[m];
                    enc->gf8_label_rel[m] = (r > shift) ? static_cast<uint16_t>(r - shift) : 0u;
                }
                for (uint32_t m = 0u; m < kPw128ExtRows; ++m) {
                    const uint64_t r = enc->pw128_ext_rel[m];
                    enc->pw128_ext_rel[m] = (r > shift) ? static_cast<uint16_t>(r - shift) : 0u;
                }
                enc->gf8_label_base = new_base;
            }
            const uint16_t rel = static_cast<uint16_t>(excl_end - enc->gf8_label_base);
            if (gf8_row_label < 64u) {
                if (rel > enc->gf8_label_rel[gf8_row_label]) {
                    enc->gf8_label_rel[gf8_row_label] = rel;
                }
            } else {
                const uint32_t ei = gf8_row_label - 64u;
                if (rel > enc->pw128_ext_rel[ei]) {
                    enc->pw128_ext_rel[ei] = rel;
                }
            }
        }
        if (gf8_row_label < cauchy_lim) {
            const uint8_t lbl8 = static_cast<uint8_t>(gf8_row_label);
            if (enc->gf8_lru[cauchy_lim - 1u] == lbl8) {
                // Already MRU.
            } else if (cauchy_lim >= 2u && enc->gf8_lru[cauchy_lim - 2u] == lbl8) {
                enc->gf8_lru[cauchy_lim - 2u] = enc->gf8_lru[cauchy_lim - 1u];
                enc->gf8_lru[cauchy_lim - 1u] = lbl8;
            } else if (cauchy_lim >= 3u && enc->gf8_lru[cauchy_lim - 3u] == lbl8) {
                enc->gf8_lru[cauchy_lim - 3u] = enc->gf8_lru[cauchy_lim - 2u];
                enc->gf8_lru[cauchy_lim - 2u] = enc->gf8_lru[cauchy_lim - 1u];
                enc->gf8_lru[cauchy_lim - 1u] = lbl8;
            } else {
                uint32_t lru_pos = 0u;
                while (lru_pos < cauchy_lim && enc->gf8_lru[lru_pos] != lbl8) {
                    ++lru_pos;
                }
                if (lru_pos + 1u < cauchy_lim) {
                    std::memmove(enc->gf8_lru + lru_pos,
                                 enc->gf8_lru + lru_pos + 1u,
                                 static_cast<size_t>(cauchy_lim - 1u - lru_pos));
                    enc->gf8_lru[cauchy_lim - 1u] = lbl8;
                }
            }
        }
    } else if (wire_fk == UepFieldKind::Gf16) {
        const uint32_t ord15 = wire_ord16 & 0x7FFFu;
        if (SERVAL_LIKELY(from_auto_request && !enc->endpoint_has_explicit_ord)) {
            if (enc->endpoint_gf16_emits == 0u) {
                enc->endpoint_auto_start = ord15;
            }
            ++enc->endpoint_gf16_emits;
            enc->gf16_cursor = (ord15 + 1u) & 0x7FFFu;
        } else {
            if (!enc->endpoint_has_explicit_ord) {
                for (uint32_t k = 0u; k < enc->endpoint_gf16_emits; ++k) {
                    (void)mark_uep_ord_used(enc, (enc->endpoint_auto_start + k) & 0x7FFFu);
                }
                enc->endpoint_has_explicit_ord = true;
            }
            if (mark_uep_ord_used(enc, ord15)) {
                ++enc->endpoint_gf16_emits;
            }
            if (ord15 == (enc->gf16_cursor & 0x7FFFu)) {
                enc->gf16_cursor = (ord15 + 1u) & 0x7FFFu;
            }
        }
    } else if (emit_pw128_sub16) {
        enc->endpoint_pw128_sub16_mask = static_cast<uint8_t>(
            enc->endpoint_pw128_sub16_mask | static_cast<uint8_t>(1u << (pw128_sub16_bank & 3)));
    } else {
        uint32_t& cur_ref = (fk == UepFieldKind::Gf8Cauchy) ? enc->next_gf32_ord31 : enc->next_ord31;
        if (SERVAL_LIKELY(from_auto_request && !enc->endpoint_has_explicit_ord)) {
            if (enc->endpoint_gf32_emits == 0u) {
                enc->endpoint_auto_start = wire_ord16;
            }
            ++enc->endpoint_gf32_emits;
            cur_ref = (wire_ord16 + 1u) & 0xFFFFu;
        } else {
            if (!enc->endpoint_has_explicit_ord) {
                for (uint32_t k = 0u; k < enc->endpoint_gf32_emits; ++k) {
                    (void)mark_uep_ord_used(enc, (enc->endpoint_auto_start + k) & 0xFFFFu);
                }
                enc->endpoint_has_explicit_ord = true;
            }
            if (mark_uep_ord_used(enc, wire_ord16)) {
                ++enc->endpoint_gf32_emits;
            }
            if (wire_ord16 == (cur_ref & 0xFFFFu)) {
                cur_ref = (wire_ord16 + 1u) & 0xFFFFu;
            }
        }
    }

    enc->endpoint_dirty = true;
    *out_written = total_wire;
    return SERVAL_STATUS_OK;
}

}  // namespace

serval_status_t uep_encoder_emit_repair(UepEncoder* enc,
                                        uint64_t repair_ord,
                                        uint8_t* out_wire,
                                        size_t out_cap,
                                        size_t* out_written) noexcept {
    if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kUepEncMagicTag || out_written == nullptr ||
                        (out_cap > 0u && out_wire == nullptr) ||
                        !uep_encoder_emit_spans_ok(enc, out_wire, out_cap, out_written))) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t dir = static_cast<uint32_t>((repair_ord >> 56u) & 0x7u);
    return uep_encoder_emit_core(
        enc, repair_ord, false, 0u, (dir == 0u), out_wire, out_cap, out_written);
}

namespace {

serval_status_t uep_encoder_emit_request_impl(UepEncoder* enc,
                                              const serval_request_t* req,
                                              uint8_t* out_wire,
                                              size_t out_cap,
                                              size_t* out_written,
                                              bool prevalidated) noexcept {
    if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kUepEncMagicTag || out_written == nullptr ||
                        (out_cap > 0u && out_wire == nullptr))) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!prevalidated && SERVAL_UNLIKELY(!uep_encoder_emit_spans_ok(enc, out_wire, out_cap, out_written))) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t scope = (req != nullptr) ? req->scope : static_cast<uint32_t>(SERVAL_NORMAL);
    const uint32_t req_span = (req != nullptr) ? req->span : 0u;
    const uint32_t req_max_b = (req != nullptr) ? req->max_source_bytes : 0u;
    if (scope > SERVAL_TAIL) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (enc->next_seq == 0u) {
        *out_written = 0u;
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    const uint8_t custom_span =
        (req_span > 0u && req_span < enc->opts.w) ? static_cast<uint8_t>(req_span) : 0u;
    const bool use_exact_raw_cap = (req_max_b > 0u);
    const uint32_t exact_max_raw_bytes =
        use_exact_raw_cap ? std::min(req_max_b, enc->opts.packet_bytes) : 0u;

    const UepFieldKind fk = enc->layout.fk;
    const bool is_gf8_cauchy = (fk == UepFieldKind::Gf8Cauchy);
    const bool is_gf16 = (fk == UepFieldKind::Gf16);

    const uint32_t turn3 = enc->sched_turn % 3u;
    uint8_t req_tier = 2u;
    if (scope == SERVAL_HIGH_ONLY) {
        req_tier = 0u;
    } else if (scope == SERVAL_HIGH_MED) {
        req_tier = 1u;
    } else if (scope == SERVAL_ALL || scope == SERVAL_TAIL) {
        req_tier = 2u;
    } else if (enc->tail_mode) {
        req_tier = 2u;
    } else {
        req_tier = static_cast<uint8_t>(turn3);
    }

    bool force_gf32_tail = is_gf8_cauchy && (enc->tail_mode || scope == SERVAL_TAIL || enc->endpoint_gf32_emits > 0u);
    uint32_t ord31 = 0u;
    int pw128_sub16_bank = -1;
    const uint32_t cauchy_lim = uep_gf8_cauchy_limit(enc->opts.w);

    if (is_gf8_cauchy) {
        const uint64_t newest_seq = enc->next_seq - 1u;
        uint32_t avail = static_cast<uint32_t>(std::min<uint64_t>(enc->next_seq, enc->opts.w));
        if (custom_span > 0u && custom_span < avail) avail = custom_span;
        const uint64_t win_start = newest_seq + 1u - avail;
        const uint32_t full_avail =
            static_cast<uint32_t>(std::min<uint64_t>(enc->opts.w, enc->next_seq));

        auto is_label_disjoint = [&](uint32_t m) noexcept -> bool {
            const uint16_t r = (m < 64u) ? enc->gf8_label_rel[m] : enc->pw128_ext_rel[m - 64u];
            return (r == 0u) || (win_start >= enc->gf8_label_base + static_cast<uint64_t>(r));
        };
        auto is_label_ep_used = [&](uint32_t m) noexcept -> bool {
            return (m < 64u)
                ? (((enc->endpoint_gf8_used >> m) & 1ULL) != 0ULL)
                : (((enc->endpoint_pw128_ext_used >> (m - 64u)) & 1u) != 0u);
        };

        const uint64_t gf8_full_mask =
            (cauchy_lim >= 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << cauchy_lim) - 1ULL);
        const uint64_t gf8_nz_mask = gf8_full_mask & ~uint64_t{1u};

        if (!force_gf32_tail &&
            ((enc->endpoint_gf8_used & gf8_full_mask) == gf8_full_mask ||
             ((enc->endpoint_gf8_used & gf8_nz_mask) == gf8_nz_mask && !is_label_disjoint(0u)))) {
            force_gf32_tail = true;
            req_tier = (scope == SERVAL_NORMAL) ? 2u : req_tier;
        }

        if (!force_gf32_tail && enc->opts.w <= 128u && !enc->endpoint_has_explicit_ord) {
            // Compute exact effective wire tier (0 = ExplicitHOnly, 1 = HIGH_MED sub-mask, 2 = SubAll)
            // in O(avail) from ring_tier[] so PriorityWidth128 row assignment is 100% O(1) deterministic!
            uint8_t eff_wire_tier = 2u;
            bool empty_non_fallback = false;
            if (req_tier < 2u || use_exact_raw_cap) {
                uint32_t n_in = 0u;
                for (uint32_t i = 0u; i < avail; ++i) {
                    const uint32_t sl = static_cast<uint32_t>(win_start + i) & enc->layout.ring_mask;
                    if (enc->ring_tier[sl] <= req_tier &&
                        (!use_exact_raw_cap || enc->ring_raw_len[sl] <= exact_max_raw_bytes)) {
                        ++n_in;
                    }
                }
                if (n_in == 0u) {
                    if (scope != SERVAL_NORMAL) {
                        empty_non_fallback = true;
                    } else if (req_tier == 0u && !use_exact_raw_cap) {
                        uint32_t n_hm = 0u;
                        for (uint32_t i = 0u; i < avail; ++i) {
                            const uint32_t sl = static_cast<uint32_t>(win_start + i) & enc->layout.ring_mask;
                            if (enc->ring_tier[sl] <= 1u) ++n_hm;
                        }
                        eff_wire_tier = (n_hm > 0u && n_hm < avail) ? 1u : 2u;
                    } else {
                        eff_wire_tier = 2u;
                    }
                } else if (req_tier == 0u && !use_exact_raw_cap && n_in < avail) {
                    eff_wire_tier = 0u;
                } else if (n_in < avail) {
                    eff_wire_tier = 1u;
                } else {
                    eff_wire_tier = 2u;
                }
            }

            if (empty_non_fallback) {
                ord31 = 0u;
            } else {
                const uint8_t cur_sp_tag =
                    (!use_exact_raw_cap && avail <= 254u) ? static_cast<uint8_t>(avail) : uint8_t{255u};

                auto bank_labels = [](int b, uint32_t& l_all0, uint32_t& l_mid, uint32_t& l_top) noexcept {
                    if (b == 0) {
                        l_all0 = 0u;
                        l_mid = 1u;
                        l_top = 64u;
                    } else {
                        const uint32_t base = 65u + 3u * static_cast<uint32_t>(b - 1);
                        l_all0 = base + 0u;
                        l_mid = base + 1u;
                        l_top = base + 2u;
                    }
                };

                // Detect if any PriorityWidth128 squared/cubed bank is already active on [win_start .. newest_seq].
                int active_pw_bank = -1;
                bool multi_pw_overlap = false;
                if (!is_label_disjoint(64u)) {
                    active_pw_bank = 0;
                }
                for (int b = 1; b <= 3; ++b) {
                    const uint32_t base = 65u + 3u * static_cast<uint32_t>(b - 1);
                    if (!is_label_disjoint(base) || !is_label_disjoint(base + 1u) || !is_label_disjoint(base + 2u)) {
                        if (active_pw_bank >= 0) multi_pw_overlap = true;
                        else active_pw_bank = b;
                    }
                }
                // Also if Bank 0 overlaps any Cauchy label 2..63 across windows, only Cauchy (no Label 64) is allowed.
                const bool any_cauchy_2_63_overlap = (win_start < enc->cauchy_2_63_max_excl);
                if (active_pw_bank == 0 && any_cauchy_2_63_overlap) {
                    multi_pw_overlap = true;
                }

                auto try_emit_in_bank = [&](int b, uint32_t& out_lbl) noexcept -> bool {
                    if (use_exact_raw_cap || (enc->endpoint_gf8_subspan & 2u) != 0u) return false;
                    uint32_t l_all0 = 0u, l_mid = 0u, l_top = 0u;
                    bank_labels(b, l_all0, l_mid, l_top);
                    const bool top_busy = !is_label_disjoint(l_top) || is_label_ep_used(l_top);
                    const bool mid_busy = !is_label_disjoint(l_mid) || is_label_ep_used(l_mid);
                    const bool all0_busy = !is_label_disjoint(l_all0) || is_label_ep_used(l_all0);

                    const uint64_t full_win_start = newest_seq + 1u - full_avail;
                    const bool same_ep_has_emits =
                        (enc->endpoint_gf8_used != 0ULL) || (enc->endpoint_pw128_ext_used != 0u);
                    if (top_busy || mid_busy || all0_busy) {
                        const bool span_ok = same_ep_has_emits
                            ? (enc->pw128_bank_span[b] == cur_sp_tag)
                            : (!use_exact_raw_cap &&
                               win_start <= std::max(full_win_start, enc->pw128_bank_start_seq[b]));
                        if (!span_ok) {
                            return false;
                        }
                    }

                    if (top_busy) {
                        const uint8_t t_nar = enc->pw128_narrow_tier[b];
                        const uint8_t t_wid = enc->pw128_wide_tier[b];
                        if (eff_wire_tier < t_nar) {
                            return false;  // Strictly narrower than row that took z^2 -> promote to GF(2^32)!
                        }
                        if (eff_wire_tier == t_nar) {
                            if (!mid_busy) { out_lbl = l_mid; return true; }
                            if (t_wid >= 3u && !all0_busy) { out_lbl = l_all0; return true; }
                            return false;
                        }
                        // eff_wire_tier > t_nar (wider tier): must match t_wid if a wider tier was already used!
                        if (t_wid < 3u && eff_wire_tier != t_wid) {
                            return false;  // 3-tier (HO + HM + ALL) -> promote to GF(2^32)!
                        }
                        if (!all0_busy) { out_lbl = l_all0; return true; }
                        if (!mid_busy) { out_lbl = l_mid; return true; }
                        return false;
                    }

                    // l_top is FREE! We are entering or upgrading into Bank b with a narrower request (eff_wire_tier < 2).
                    if (b == 0) {
                        if (any_cauchy_2_63_overlap || (enc->endpoint_gf8_used & ~uint64_t{3u}) != 0ULL) {
                            return false;
                        }
                        // Any prior emits in Bank 0 {0, 1} at this endpoint must share cur_sp_tag and be wider than eff_wire_tier.
                        if (enc->endpoint_gf8_used != 0ULL) {
                            if (enc->pw128_bank_span[0] != cur_sp_tag) return false;
                            if (enc->endpoint_gf8_tier_cnt[0] != 0u ||
                                (eff_wire_tier == 1u && enc->endpoint_gf8_tier_cnt[1] != 0u)) {
                                return false;
                            }
                            enc->pw128_wide_tier[0] = (enc->endpoint_gf8_tier_cnt[2] != 0u) ? 2u : 1u;
                        } else {
                            enc->pw128_wide_tier[0] = 3u;
                        }
                        out_lbl = 64u;
                        return true;
                    }
                    if (!all0_busy && !mid_busy) {
                        enc->pw128_wide_tier[b] = 3u;
                        out_lbl = l_top;
                        return true;
                    }
                    return false;
                };

                if (multi_pw_overlap) {
                    force_gf32_tail = true;
                } else if (active_pw_bank >= 0) {
                    uint32_t chosen = kPw128TotalRows;
                    if (try_emit_in_bank(active_pw_bank, chosen)) {
                        ord31 = chosen;
                    } else {
                        const int b = active_pw_bank;
                        uint32_t l_all0 = 0u, l_mid = 0u, l_top = 0u;
                        bank_labels(b, l_all0, l_mid, l_top);
                        const uint8_t t_nar = enc->pw128_narrow_tier[b];
                        const uint8_t t_wid = enc->pw128_wide_tier[b];
                        if (!use_exact_raw_cap && (enc->endpoint_gf8_subspan & 2u) == 0u &&
                            enc->endpoint_gf32_emits == 0u &&
                            ((enc->endpoint_pw128_sub16_mask >> b) & 1u) == 0u &&
                            t_nar < 2u && t_wid < 3u && t_nar < t_wid &&
                            eff_wire_tier == t_wid && eff_wire_tier > 0u &&
                            enc->pw128_bank_span[b] == cur_sp_tag &&
                            is_label_ep_used(l_all0) && is_label_ep_used(l_mid) && is_label_ep_used(l_top) &&
                            enc->endpoint_gf8_tier_cnt[t_nar] == 1u &&
                            enc->endpoint_gf8_tier_cnt[t_wid] == 2u) {
                            pw128_sub16_bank = b;
                            ord31 = static_cast<uint32_t>(b);
                        } else {
                            force_gf32_tail = true;
                        }
                    }
                } else if (eff_wire_tier < 2u) {
                    // Narrower-scope request with no active PW128 bank yet:
                    //   1. Prefer Bank B0 {0: 1 (PURE XOR), 1: z_0, 64: z_0^2} whenever {0, 1, 64} fits!
                    //   2. If Bank B0 overlaps an earlier Cauchy row (e.g. Row 0 busy on [0,16) in TA-S03 pass 1),
                    //      pick the first completely disjoint Shifted Bank B1..B3!
                    //   3. Otherwise (e.g. >= 2 wider Cauchy rows outside {0,1} or raw-byte cap filter), promote to GF(2^32)!
                    uint32_t chosen = kPw128TotalRows;
                    const bool b0_ok_for_new =
                        (enc->endpoint_gf8_used != 0ULL) ||
                        (is_label_disjoint(0u) && is_label_disjoint(1u));
                    if (b0_ok_for_new && try_emit_in_bank(0, chosen)) {
                        ord31 = chosen;
                    } else if (enc->endpoint_gf8_used == 0ULL) {
                        for (int b = 1; b <= 3; ++b) {
                            if (try_emit_in_bank(b, chosen)) {
                                break;
                            }
                        }
                        if (chosen < kPw128TotalRows) {
                            ord31 = chosen;
                        } else {
                            force_gf32_tail = true;
                        }
                    } else {
                        force_gf32_tail = true;
                    }
                } else {
                    // Pure SubAll (eff_wire_tier == 2) with no active PW128 bank:
                    // Wait: if an earlier repair at this same endpoint had sub-span mismatch (avail != prev_span
                    // or use_exact_raw_cap), check mixed sub-span!
                    const bool subspan_conflict =
                        (enc->endpoint_gf8_used != 0ULL) &&
                        (use_exact_raw_cap || (enc->endpoint_gf8_subspan != 0u) || (avail < full_avail)) &&
                        (enc->pw128_bank_span[0] != cur_sp_tag);
                    if (subspan_conflict && (enc->endpoint_gf8_tier_cnt[2] >= 2u)) {
                        // Note: R9-P0-2 emits 1x (ALL, span=1) then 1x (ALL, full-window) at burst_ep (tier_cnt[2]==1 -> stays GF8!).
                        force_gf32_tail = true;
                    } else if ((enc->endpoint_gf8_used & 1ULL) == 0ULL && is_label_disjoint(0u)) {
                        ord31 = 0u;  // Row 0 pure-XOR fastpath!
                    } else if (enc->endpoint_gf8_used == 1ULL && is_label_disjoint(1u) && !any_cauchy_2_63_overlap) {
                        ord31 = 1u;  // Row 1 z_0 keeps {0, 1} ready for seamless Bank B0 (ALL, ALL, HO) upgrade!
                    } else {
                        uint32_t chosen = cauchy_lim;
                        for (uint32_t idx = 0u; idx < cauchy_lim; ++idx) {
                            const uint32_t cand = enc->gf8_lru[idx];
                            const uint64_t cbit = (uint64_t{1u} << cand);
                            if ((enc->endpoint_gf8_used & cbit) == 0ULL && is_label_disjoint(cand)) {
                                chosen = cand;
                                break;
                            }
                        }
                        if (chosen == cauchy_lim) {
                            for (uint32_t idx = 0u; idx < cauchy_lim; ++idx) {
                                const uint32_t cand = enc->gf8_lru[idx];
                                const uint64_t cbit = (uint64_t{1u} << cand);
                                if ((enc->endpoint_gf8_used & cbit) == 0ULL) {
                                    chosen = cand;
                                    break;
                                }
                            }
                        }
                        ord31 = chosen;
                    }
                }
            }
        } else if (!force_gf32_tail) {
            // W > 128 (NormCauchy15x240) or explicit-ord mixed endpoint:
            const uint32_t c_ho = enc->endpoint_gf8_tier_cnt[0];
            const uint32_t c_hm = enc->endpoint_gf8_tier_cnt[1];
            const uint32_t c_all = enc->endpoint_gf8_tier_cnt[2];
            bool mixed_scope_tail = false;
            if (req_tier == 0u) {
                mixed_scope_tail = ((c_hm + c_all) >= 2u);
            } else if (req_tier == 1u) {
                mixed_scope_tail = (c_all >= 2u) || (c_ho >= 1u && (c_hm + c_all) >= 1u);
            } else {
                mixed_scope_tail =
                    (c_ho >= 1u && (c_hm + c_all) >= 1u) || (c_hm >= 1u && (c_ho + c_all) >= 1u);
            }
            if (mixed_scope_tail) {
                bool window_has_tier_split =
                    (enc->endpoint_gf8_subspan != 0u) || (avail < full_avail);
                if (!window_has_tier_split) {
                    const uint8_t narrow_tier = (req_tier == 0u || c_ho > 0u) ? 0u : 1u;
                    for (uint32_t i = 0u; i < avail; ++i) {
                        const uint32_t sl = static_cast<uint32_t>(win_start + i) & enc->layout.ring_mask;
                        if (enc->ring_tier[sl] > narrow_tier ||
                            (use_exact_raw_cap && enc->ring_raw_len[sl] > exact_max_raw_bytes)) {
                            window_has_tier_split = true;
                            break;
                        }
                    }
                }
                if (window_has_tier_split) {
                    force_gf32_tail = true;
                }
            }
            if (!force_gf32_tail) {
                bool eff_multi_tier = (req_tier > 0u);
                if (!eff_multi_tier && scope == SERVAL_NORMAL) {
                    bool any_h = false;
                    for (uint32_t i = 0u; i < avail; ++i) {
                        const uint32_t sl = static_cast<uint32_t>(win_start + i) & enc->layout.ring_mask;
                        if (enc->ring_tier[sl] == 0u &&
                            (!use_exact_raw_cap || enc->ring_raw_len[sl] <= exact_max_raw_bytes)) {
                            any_h = true;
                            break;
                        }
                    }
                    if (!any_h) eff_multi_tier = true;
                }
                if (eff_multi_tier && (enc->endpoint_gf8_used & 1ULL) == 0ULL && is_label_disjoint(0u)) {
                    ord31 = 0u;
                } else {
                    uint32_t chosen = cauchy_lim;
                    for (uint32_t idx = 0u; idx < cauchy_lim; ++idx) {
                        const uint32_t cand = enc->gf8_lru[idx];
                        if (!eff_multi_tier && cand == 0u) continue;
                        const uint64_t cbit = (uint64_t{1u} << cand);
                        if ((enc->endpoint_gf8_used & cbit) == 0ULL && is_label_disjoint(cand)) {
                            chosen = cand;
                            break;
                        }
                    }
                    if (chosen == cauchy_lim && !eff_multi_tier &&
                        (enc->endpoint_gf8_used & 1ULL) == 0ULL && is_label_disjoint(0u)) {
                        chosen = 0u;
                    }
                    if (chosen == cauchy_lim) {
                        for (uint32_t idx = 0u; idx < cauchy_lim; ++idx) {
                            const uint32_t cand = enc->gf8_lru[idx];
                            const uint64_t cbit = (uint64_t{1u} << cand);
                            if ((enc->endpoint_gf8_used & cbit) == 0ULL) {
                                chosen = cand;
                                break;
                            }
                        }
                    }
                    ord31 = chosen;
                }
            }
        }

        if (force_gf32_tail) {
            if (enc->endpoint_gf32_emits >= 65536u) {
                *out_written = 0u;
                return SERVAL_STATUS_EXHAUSTED;
            }
            if (SERVAL_LIKELY(!enc->endpoint_has_explicit_ord)) {
                ord31 = enc->next_gf32_ord31 & 0xFFFFu;
            } else if (!pick_next_uep_ord(enc, enc->next_gf32_ord31 & 0xFFFFu, 65536u, ord31)) {
                *out_written = 0u;
                return SERVAL_STATUS_EXHAUSTED;
            }
        }
    } else if (is_gf16) {
        if (enc->endpoint_gf16_emits >= 32768u) {
            *out_written = 0u;
            return SERVAL_STATUS_EXHAUSTED;
        }
        if (SERVAL_LIKELY(!enc->endpoint_has_explicit_ord)) {
            ord31 = enc->gf16_cursor & 0x7FFFu;
        } else if (!pick_next_uep_ord(enc, enc->gf16_cursor & 0x7FFFu, 32768u, ord31)) {
            *out_written = 0u;
            return SERVAL_STATUS_EXHAUSTED;
        }
    } else {
        if (enc->endpoint_gf32_emits >= 65536u) {
            *out_written = 0u;
            return SERVAL_STATUS_EXHAUSTED;
        }
        if (SERVAL_LIKELY(!enc->endpoint_has_explicit_ord)) {
            ord31 = enc->next_ord31 & 0xFFFFu;
        } else if (!pick_next_uep_ord(enc, enc->next_ord31 & 0xFFFFu, 65536u, ord31)) {
            *out_written = 0u;
            return SERVAL_STATUS_EXHAUSTED;
        }
    }

    const bool has_custom = (custom_span > 0u);
    uint32_t directive = 0u;
    if (req_tier == 0u) {
        directive = has_custom ? 5u : 1u;
    } else if (req_tier == 1u) {
        directive = has_custom ? 6u : 2u;
    } else {
        directive = has_custom ? 7u : 3u;
    }

    uint64_t r_ord = uep_make_repair_ord(ord31, directive, custom_span, 0u);
    if (force_gf32_tail) {
        r_ord |= kUepOrdForceGf32Tail;
    }
    const bool allow_fallback = (scope == SERVAL_NORMAL);
    const serval_status_t st = uep_encoder_emit_core(
        enc, r_ord, use_exact_raw_cap, exact_max_raw_bytes, allow_fallback,
        out_wire, out_cap, out_written, /*from_auto_request=*/true, pw128_sub16_bank);

    if (st == SERVAL_STATUS_OK) {
        if (scope == SERVAL_TAIL) {
            enc->tail_mode = true;
        }
        if (scope == SERVAL_NORMAL) {
            ++enc->sched_turn;
        }
        if (is_gf8_cauchy && pw128_sub16_bank >= 0) {
            // Subfield-GF(2^16) 4th row uses 0xAC family flag + bank_idx, leaving next_gf32_ord31 untouched!
        } else if (is_gf8_cauchy && force_gf32_tail) {
            enc->next_gf32_ord31 = (ord31 + 1u) & 0xFFFFu;
        } else if (is_gf16) {
            enc->gf16_cursor = (ord31 + 1u) & 0x7FFFu;
        } else {
            enc->next_ord31 = (ord31 + 1u) & 0xFFFFu;
        }
    }
    return st;
}

}  // namespace

serval_status_t uep_encoder_emit_request(UepEncoder* enc,
                                         const serval_request_t* req,
                                         uint8_t* out_wire,
                                         size_t out_cap,
                                         size_t* out_written,
                                         bool prevalidated) noexcept {
    return uep_encoder_emit_request_impl(enc, req, out_wire, out_cap, out_written, prevalidated);
}

// ============================================================================
// 6. Transactional RREF & 2-Stage Incremental H-First Schur Decoder
// ============================================================================

namespace {

void promote_uep_decoder_gf8_to_gf32(UepDecoder* dec) noexcept {
    if (dec->promoted_to_gf32 || dec->layout.fk == UepFieldKind::Gf32) {
        return;
    }
    const size_t P32 = dec->layout.gf32_plane_stride;
    const size_t sb = dec->layout.slot_bytes;
    // ring_planar[] remains in base_fk (Gf8Cauchy) at all times; only active pivots convert to GF(2^32).
    for (uint32_t r = 0u; r < dec->layout.u_cap; ++r) {
        uint8_t* piv_pl = dec->piv_planar + static_cast<size_t>(r) * sb;
        if (dec->piv_used[r] == 0u) {
            if (dec->piv_qsimd[r] > 0u) {
                std::memset(piv_pl, 0, dec->piv_qsimd[r]);
                dec->piv_qsimd[r] = 0u;
            }
            dec->piv_is_xor[r] = 0u;
            continue;
        }
        const size_t old_qs = dec->piv_qsimd[r];
        std::memcpy(dec->scratch_planar, piv_pl, old_qs);
        uint16_t dummy_qw = 0u;
        convert_gf8_bytes_to_gf32_planes(dec->scratch_planar, old_qs, piv_pl, P32,
                                         dummy_qw, dec->piv_qsimd[r], dec->kt->isa);
        dec->piv_is_xor[r] = 0u;
    }
    if (dec->work_prev_qsimd > 0u) {
        std::memset(dec->work_planar, 0, dec->work_prev_qsimd);
    }
    dec->layout.fk = UepFieldKind::Gf32;
    dec->layout.plane_stride = P32;
    dec->promoted_to_gf32 = true;
    dec->work_prev_qsimd = 0u;
}

inline void convert_gf32_planes_to_gf8_bytes(const uint8_t* src_slot,
                                             size_t gf32_plane_stride,
                                             uint8_t* gf8_dst,
                                             size_t gf8_len,
                                             serval::IsaLevel isa = serval::IsaLevel::Scalar) noexcept {
    const uint8_t* p0 = src_slot;
    const uint8_t* p2 = src_slot + gf32_plane_stride;
    const uint8_t* p1 = src_slot + 2u * gf32_plane_stride;
    const uint8_t* p3 = src_slot + 3u * gf32_plane_stride;
    size_t k = 0u;
    size_t b = 0u;
#if defined(__x86_64__) || defined(_M_X64)
    if (isa != serval::IsaLevel::Scalar) {
        for (; b + 64u <= gf8_len; b += 64u, k += 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + k));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + k));
            const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + k));
            const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + k));
            const __m128i w01_lo = _mm_unpacklo_epi8(a0, a1);
            const __m128i w01_hi = _mm_unpackhi_epi8(a0, a1);
            const __m128i w23_lo = _mm_unpacklo_epi8(a2, a3);
            const __m128i w23_hi = _mm_unpackhi_epi8(a2, a3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(gf8_dst + b + 0u), _mm_unpacklo_epi16(w01_lo, w23_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(gf8_dst + b + 16u), _mm_unpackhi_epi16(w01_lo, w23_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(gf8_dst + b + 32u), _mm_unpacklo_epi16(w01_hi, w23_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(gf8_dst + b + 48u), _mm_unpackhi_epi16(w01_hi, w23_hi));
        }
    }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON) || defined(SERVAL_SWIFTPM_BUILD))
    if (isa != serval::IsaLevel::Scalar) {
        for (; b + 64u <= gf8_len; b += 64u, k += 16u) {
            const uint8x16_t a0 = vld1q_u8(p0 + k);
            const uint8x16_t a1 = vld1q_u8(p2 + k);
            const uint8x16_t a2 = vld1q_u8(p1 + k);
            const uint8x16_t a3 = vld1q_u8(p3 + k);
            const uint16x8_t w01_lo = vreinterpretq_u16_u8(vzip1q_u8(a0, a1));
            const uint16x8_t w01_hi = vreinterpretq_u16_u8(vzip2q_u8(a0, a1));
            const uint16x8_t w23_lo = vreinterpretq_u16_u8(vzip1q_u8(a2, a3));
            const uint16x8_t w23_hi = vreinterpretq_u16_u8(vzip2q_u8(a2, a3));
            vst1q_u8(gf8_dst + b + 0u, vreinterpretq_u8_u16(vzip1q_u16(w01_lo, w23_lo)));
            vst1q_u8(gf8_dst + b + 16u, vreinterpretq_u8_u16(vzip2q_u16(w01_lo, w23_lo)));
            vst1q_u8(gf8_dst + b + 32u, vreinterpretq_u8_u16(vzip1q_u16(w01_hi, w23_hi)));
            vst1q_u8(gf8_dst + b + 48u, vreinterpretq_u8_u16(vzip2q_u16(w01_hi, w23_hi)));
        }
    }
#else
    (void)isa;
#endif
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (; b + 4u <= gf8_len; b += 4u, ++k) {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(b));
#endif
        gf8_dst[b + 0u] = p0[k];
        gf8_dst[b + 1u] = p2[k];
        gf8_dst[b + 2u] = p1[k];
        gf8_dst[b + 3u] = p3[k];
    }
    if (b < gf8_len) {
        gf8_dst[b] = p0[k];
        if (b + 1u < gf8_len) gf8_dst[b + 1u] = p2[k];
        if (b + 2u < gf8_len) gf8_dst[b + 2u] = p1[k];
    }
}

inline void maybe_demote_idle_uep_decoder_to_gf8(UepDecoder* dec) noexcept {
    if (!dec->promoted_to_gf32 ||
        dec->layout.base_fk != UepFieldKind::Gf8Cauchy ||
        dec->active_pivots_cnt != 0u ||
        dec->active_vars_cnt != 0u ||
        dec->pending_harvest) {
        return;
    }
    const size_t P32 = dec->layout.gf32_plane_stride;
    const size_t sb = dec->layout.slot_bytes;
    for (uint32_t r = 0u; r < dec->layout.u_cap; ++r) {
        const uint16_t qs = dec->piv_qsimd[r];
        if (qs > 0u) {
            uint8_t* piv_pl = dec->piv_planar + static_cast<size_t>(r) * sb;
            for (uint32_t p = 0u; p < 4u; ++p) {
                std::memset(piv_pl + p * P32, 0, qs);
            }
            dec->piv_qsimd[r] = 0u;
        }
        dec->piv_is_xor[r] = 0u;
    }
    if (dec->work_prev_qsimd > 0u) {
        for (uint32_t p = 0u; p < 4u; ++p) {
            std::memset(dec->work_planar + p * P32, 0, dec->work_prev_qsimd);
        }
        dec->work_prev_qsimd = 0u;
    }
    dec->layout.fk = UepFieldKind::Gf8Cauchy;
    dec->layout.plane_stride = dec->layout.base_plane_stride;
    dec->promoted_to_gf32 = false;
}

void revert_uep_decoder_gf32_to_gf8(UepDecoder* dec,
                                    const uint8_t* pre_piv_used,
                                    const uint8_t* pre_piv_is_xor,
                                    const uint16_t* pre_piv_qsimd,
                                    uint16_t pre_work_prev_qsimd) noexcept {
    const size_t P32 = dec->layout.gf32_plane_stride;
    const size_t P8 = dec->layout.base_plane_stride;
    const size_t sb = dec->layout.slot_bytes;
    for (uint32_t r = 0u; r < dec->layout.u_cap; ++r) {
        uint8_t* piv_pl = dec->piv_planar + static_cast<size_t>(r) * sb;
        if (pre_piv_used[r] == 0u) {
            if (dec->piv_qsimd[r] > 0u) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    std::memset(piv_pl + p * P32, 0, dec->piv_qsimd[r]);
                }
            }
            dec->piv_used[r] = 0u;
            dec->piv_qsimd[r] = pre_piv_qsimd[r];
            dec->piv_is_xor[r] = 0u;
            continue;
        }
        const uint16_t old_qs = pre_piv_qsimd[r];
        convert_gf32_planes_to_gf8_bytes(piv_pl, P32, dec->scratch_planar, old_qs, dec->kt->isa);
        std::memcpy(piv_pl, dec->scratch_planar, old_qs);
        if (sb > old_qs) {
            std::memset(piv_pl + old_qs, 0, sb - old_qs);
        }
        dec->piv_used[r] = pre_piv_used[r];
        dec->piv_is_xor[r] = pre_piv_is_xor[r];
        dec->piv_qsimd[r] = old_qs;
    }
    if (dec->work_prev_qsimd > 0u) {
        for (uint32_t p = 0u; p < 4u; ++p) {
            std::memset(dec->work_planar + p * P32, 0, dec->work_prev_qsimd);
        }
    }
    std::memset(dec->scratch_planar, 0, sb);
    dec->layout.fk = dec->layout.base_fk;
    dec->layout.plane_stride = P8;
    dec->promoted_to_gf32 = false;
    dec->work_prev_qsimd = pre_work_prev_qsimd;
}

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
    if (SERVAL_LIKELY(dec->active_vars_cnt == 0u)) {
        return -1;
    }
    const int16_t v = dec->ring_var_slot[static_cast<uint32_t>(seq) & dec->layout.ring_mask];
    if (v >= 0 && static_cast<uint32_t>(v) < dec->layout.v_max &&
        dec->var_used[v] != 0u && dec->var_seq[v] == seq) {
        return static_cast<int32_t>(v);
    }
#ifndef NDEBUG
    for (uint32_t u = 0u; u < dec->layout.v_max; ++u) {
        assert(!(dec->var_used[u] != 0u && dec->var_seq[u] == seq));
    }
#endif
    return -1;
}

[[nodiscard]] inline bool ring_slot_blocked_by_pin(const UepDecoder* dec, uint64_t seq) noexcept {
    const uint32_t sl = static_cast<uint32_t>(seq) & dec->layout.ring_mask;
    return (dec->ring_state[sl] != 0u && dec->ring_pinned[sl] != 0u && dec->ring_seq[sl] != seq);
}

[[nodiscard]] inline uint64_t decoder_max_source_jump(const UepDecoder* dec) noexcept {
    if (dec->opts.block_id > 0ULL) {
        return dec->opts.block_id;
    }
    return std::numeric_limits<uint64_t>::max();
}

[[nodiscard]] inline uint64_t decoder_max_repair_jump(const UepDecoder* dec) noexcept {
    if (dec->opts.block_id > 0ULL) {
        return dec->opts.block_id;
    }
    return std::numeric_limits<uint64_t>::max();
}

inline void purge_unpinned_stale_ring_below(UepDecoder* dec, uint64_t floor_seq) noexcept {
    if (floor_seq <= dec->purged_floor) {
        return;
    }
    const uint64_t span = floor_seq - dec->purged_floor;
    if (SERVAL_UNLIKELY(span >= static_cast<uint64_t>(dec->layout.ring_cap))) {
        for (uint32_t s = 0u; s < dec->layout.ring_cap; ++s) {
            if (dec->ring_state[s] != 0u && dec->ring_pinned[s] == 0u && dec->ring_seq[s] < floor_seq) {
                dec->ring_state[s] = 0u;
                dec->ring_qwire[s] = 0u;
                dec->ring_actual_len[s] = 0u;
            }
        }
    } else {
        const uint32_t mask = dec->layout.ring_mask;
        for (uint64_t q = dec->purged_floor; q < floor_seq; ++q) {
            const uint32_t s = static_cast<uint32_t>(q) & mask;
            if (dec->ring_state[s] != 0u && dec->ring_pinned[s] == 0u && dec->ring_seq[s] < floor_seq) {
                dec->ring_state[s] = 0u;
                dec->ring_qwire[s] = 0u;
                dec->ring_actual_len[s] = 0u;
            }
        }
    }
    dec->purged_floor = floor_seq;
}

inline void unpin_ring_slot(UepDecoder* dec, uint32_t rsl) noexcept {
    dec->ring_pinned[rsl] = 0u;
    if (SERVAL_UNLIKELY(dec->ring_state[rsl] != 0u && dec->ring_seq[rsl] < dec->purged_floor)) {
        dec->purged_floor = dec->ring_seq[rsl];
    }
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
    const uint32_t wi = v >> 6u;
    const uint64_t bit = uint64_t{1u} << (v & 63u);
    for (uint32_t r = 0u; r < U; ++r) {
        if (dec->piv_used[r] != 0u &&
            (dec->piv_row_mask[static_cast<size_t>(r) * kMaxVWords + wi] & bit) != 0ULL) {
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

#if defined(__clang__)
#define SERVAL_UEP_NOVEC __attribute__((noinline))
#define SERVAL_UEP_HOT_ALIGN64 __attribute__((aligned(64)))
#elif defined(__GNUC__)
#define SERVAL_UEP_NOVEC __attribute__((noinline, optimize("no-tree-vectorize")))
#define SERVAL_UEP_HOT_ALIGN64 __attribute__((aligned(64)))
#else
#define SERVAL_UEP_NOVEC
#define SERVAL_UEP_HOT_ALIGN64
#endif

SERVAL_UEP_NOVEC void project_expired_vars(UepDecoder* dec,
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

    // R43-P1-2 + SV-ALG-03: Reclaim unreferenced free variables in O(U * v_words) bitmask ORs!
    uint64_t* const live_ref_mask = dec->scratch_v_mask;
    const uint32_t vw = dec->layout.v_words;
    for (uint32_t wi = 0u; wi < vw; ++wi) live_ref_mask[wi] = 0ULL;
    for (uint32_t r = 0u; r < U; ++r) {
        if (dec->piv_used[r] == 0u) continue;
        const uint64_t* rm = piv_mask_row(dec, r);
        for (uint32_t wi = 0u; wi < vw; ++wi) live_ref_mask[wi] |= rm[wi];
    }
    for (uint32_t u = 0u; u < V; ++u) {
        if (dec->var_used[u] != 0u && dec->var_piv[u] < 0 &&
            (preserve_coeffs == nullptr || preserve_coeffs[u] == 0u) &&
            ((live_ref_mask[u >> 6u] >> (u & 63u)) & 1ULL) == 0ULL) {
            free_var_entry(dec, u);
        }
    }
}

[[nodiscard]] serval_status_t harvest_determined_variables(UepDecoder* dec) noexcept {
    const uint32_t U = dec->layout.u_cap;
    const uint32_t V = dec->layout.v_max;
    const size_t P = dec->layout.plane_stride;
    const UepFieldKind fk = dec->layout.fk;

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
                                              uep_max_slot_bytes(dec->opts), /*check_tier=*/true,
                                              nullptr, 0u, actual_b) ||
                    (dec->opts.fixed_size != 0u && actual_b != uep_max_slot_bytes(dec->opts))) {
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

                for (uint32_t r2 = 0u; r2 < U; ++r2) {
                    if (r2 == r || dec->piv_used[r2] == 0u) continue;
                    const uint32_t f = dec->piv_coeffs[r2 * V + sv];
                    if (f != 0u) {
                        uint8_t* p2 = dec->piv_planar + static_cast<size_t>(r2) * dec->layout.slot_bytes;
                        ensure_slot_watermark(fk, p2, P, dec->piv_qsimd[r2], rec_qs);
                        slot_mul_add_1(fk, *dec->kt, p2, row_pl, P, f, rec_qs);
                        piv_set_coeff(dec, r2, sv, 0u);
                    }
                }

                const UepFieldKind ring_fk = dec->layout.base_fk;
                const size_t P_ring = dec->layout.base_plane_stride;
                const uint32_t rslot = static_cast<uint32_t>(gseq) & dec->layout.ring_mask;
                uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(rslot) * dec->layout.slot_bytes;
                uint16_t ring_qw = rec_qw;
                uint16_t ring_qs = rec_qs;
                if (fk == UepFieldKind::Gf32 && ring_fk == UepFieldKind::Gf8Cauchy) {
                    ring_qw = static_cast<uint16_t>(2u + actual_b);
                    ring_qs = static_cast<uint16_t>(round_qwire_to_qsimd(ring_qw, P_ring));
                    const uint16_t clr_qs = std::max(ring_qs, dec->ring_qsimd[rslot]);
                    convert_gf32_planes_to_gf8_bytes(row_pl, P, dst_pl, ring_qw, dec->kt->isa);
                    if (clr_qs > ring_qw) {
                        std::memset(dst_pl + ring_qw, 0, static_cast<size_t>(clr_qs - ring_qw));
                    }
                } else {
                    const uint16_t clr_qs = std::max(rec_qs, dec->ring_qsimd[rslot]);
                    copy_slot_active(fk, dst_pl, row_pl, P, rec_qs);
                    if (clr_qs > rec_qs) {
                        uint16_t tmp_q = rec_qs;
                        ensure_slot_watermark(fk, dst_pl, P, tmp_q, clr_qs);
                    }
                }
                const uint8_t rec_tier = extract_packed_slot_tier(ring_fk, dst_pl, P_ring);
                dec->ring_seq[rslot] = gseq;
                dec->ring_qwire[rslot] = ring_qw;
                dec->ring_qsimd[rslot] = ring_qs;
                dec->ring_actual_len[rslot] = static_cast<uint16_t>(actual_b);
                dec->ring_tier[rslot] = rec_tier;
                dec->ring_state[rslot] = 1u;
                enqueue_delivery(dec, gseq, rslot);
                dec->stats.total_recoveries += 1u;
                if (rec_tier == 0u && (was_h != 0u || was_stage1 == 1u)) {
                    dec->stats.schur_h_early_recoveries += 1u;
                }

                piv_clear_row(dec, r);
                free_var_entry(dec, sv);
                progress = true;
            }
        }
    }
    maybe_demote_idle_uep_decoder_to_gf8(dec);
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

serval_status_t uep_decoder_workspace_bytes(const InternalStreamOptions* opts,
                                            size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    DecLayout lay{};
    if (!compute_dec_layout(*opts, lay)) return SERVAL_STATUS_INVALID_ARGUMENT;
    *out_bytes = lay.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t uep_decoder_create(const InternalStreamOptions* opts,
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
    dec->dispatch_isa = resolve_stream_isa(kt->isa);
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
    dec->known_coeffs16 = start_trivial_array<uint16_t>(base + lay.off_known_coeffs16, std::max<uint32_t>(256u, lay.ring_cap));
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
    dec->purged_floor = 0u;
    dec->has_seen_any = false;
    dec->pending_harvest = false;
    if (dec->promoted_to_gf32) {
        const size_t P32 = dec->layout.gf32_plane_stride;
        for (uint32_t r = 0u; r < dec->layout.u_cap; ++r) {
            const uint16_t pqs = dec->piv_qsimd[r];
            if (pqs > 0u) {
                uint8_t* piv_pl = dec->piv_planar + static_cast<size_t>(r) * dec->layout.slot_bytes;
                for (uint32_t pl = 0u; pl < 4u; ++pl) {
                    std::memset(piv_pl + pl * P32, 0, pqs);
                }
            }
        }
        if (dec->work_prev_qsimd > 0u) {
            for (uint32_t pl = 0u; pl < 4u; ++pl) {
                std::memset(dec->work_planar + pl * P32, 0, dec->work_prev_qsimd);
            }
        }
        dec->layout.fk = dec->layout.base_fk;
        dec->layout.plane_stride = dec->layout.base_plane_stride;
        dec->promoted_to_gf32 = false;
    } else if (dec->work_prev_qsimd > 0u) {
        uint16_t zero_wm = 0u;
        ensure_slot_watermark(dec->layout.fk, dec->work_planar, dec->layout.plane_stride, zero_wm, dec->work_prev_qsimd);
    }
    for (uint32_t s = 0u; s < dec->layout.ring_cap; ++s) {
        const uint16_t qs = dec->ring_qsimd[s];
        if (qs > 0u) {
            uint8_t* slot_pl = dec->ring_planar + static_cast<size_t>(s) * dec->layout.slot_bytes;
            uint16_t zero_wm = 0u;
            ensure_slot_watermark(dec->layout.base_fk, slot_pl, dec->layout.base_plane_stride, zero_wm, qs);
        }
    }
    std::memset(dec->ring_qsimd, 0, static_cast<size_t>(dec->layout.ring_cap) * sizeof(uint16_t));
    dec->work_prev_qsimd = 0u;
    dec->active_vars_cnt = 0u;
    dec->active_pivots_cnt = 0u;
    dec->deliv_head = 0u;
    dec->deliv_count = 0u;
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

SERVAL_UEP_NOVEC SERVAL_UEP_HOT_ALIGN64 serval_status_t uep_decoder_add_repair(UepDecoder* dec,
                                       uint64_t repair_ord,
                                       uint64_t newest_seq,
                                       const uint8_t* wire_data,
                                       size_t wire_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || wire_data == nullptr ||
        newest_seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    uint32_t ord31 = 0u;
    uint32_t directive = 0u;
    uint8_t custom_span = 0u;
    uint16_t qwire_cap = 0u;
    bool force_gf32_tail_unused = false;
    if (!validate_and_split_repair_ord(repair_ord, ord31, directive, custom_span, qwire_cap, force_gf32_tail_unused)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    (void)directive;
    (void)custom_span;
    (void)qwire_cap;

    if (wire_bytes < kUepWireHeaderBytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint16_t got_crc = load_le16_u(wire_data + 14u);
    const uint32_t hdr_ord31 = static_cast<uint32_t>(load_le16_u(wire_data + 16u));
    const uint16_t got_end16 = load_le16_u(wire_data + 18u);
    const uint16_t exp_crc = compute_uep_hdr_crc16(wire_data, hdr_ord31, dec->session_epoch, newest_seq);
    if (got_crc != exp_crc || got_end16 != static_cast<uint16_t>((newest_seq + 1u) & 0xFFFFu) ||
        hdr_ord31 != (ord31 & 0xFFFFu)) {
        dec->stats.inconsistent_rejected += 1u;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    const UepFieldKind base_fk = dec->layout.base_fk;
    const uint8_t base_family = field_kind_to_family(base_fk);
    const bool can_promote_gf32 = (base_fk == UepFieldKind::Gf8Cauchy);
    const bool has_prefix_tier = true;
    const uint8_t hdr_mode = wire_data[0];
    const uint8_t wire_family = static_cast<uint8_t>(hdr_mode & 0xF0u);
    const bool is_pw128_sub16 =
        (can_promote_gf32 && dec->opts.w <= 128u && wire_family == kUepFamilyGf32 &&
         (hdr_mode & (kUepHdrFallbackNonH | kUepHdrExplicitHOnly)) ==
             (kUepHdrFallbackNonH | kUepHdrExplicitHOnly));
    const bool non_h_scope = is_pw128_sub16 ? true : ((hdr_mode & kUepHdrFallbackNonH) != 0u);
    const bool explicit_h_only = is_pw128_sub16 ? false : ((hdr_mode & kUepHdrExplicitHOnly) != 0u);
    const uint8_t sub_mode = static_cast<uint8_t>(hdr_mode & 0x03u);
    if ((wire_family != base_family && !(can_promote_gf32 && wire_family == kUepFamilyGf32)) ||
        sub_mode > kUepSubAnchor48 ||
        (!is_pw128_sub16 && (explicit_h_only == non_h_scope))) {
        dec->stats.inconsistent_rejected += 1u;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }
    const UepFieldKind wire_fk = (wire_family == kUepFamilyGf32) ? UepFieldKind::Gf32 : base_fk;
    if ((is_pw128_sub16 && ord31 >= 4u) ||
        (wire_fk == UepFieldKind::Gf8Cauchy && ord31 >= uep_gf8_row_limit(dec->opts.w)) ||
        (wire_fk == UepFieldKind::Gf16 && ord31 >= 32768u) ||
        (wire_fk == UepFieldKind::Gf32 && ord31 >= 65536u)) {
        dec->stats.inconsistent_rejected += 1u;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }
    const uint8_t epoch8 = wire_data[1];
    if (epoch8 != static_cast<uint8_t>(dec->session_epoch & 0xFFu)) {
        dec->stats.inconsistent_rejected += 1u;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    const uint16_t q_wire = load_le16_u(wire_data + 2u);
    const uint16_t win_span = load_le16_u(wire_data + 4u);
    const uint64_t mask_or_runs = load_le64_u(wire_data + 6u);

    auto reject_inconsistent = [&]() noexcept -> serval_status_t {
        dec->stats.inconsistent_rejected += 1u;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    };

    if (win_span == 0u || win_span > dec->opts.w || static_cast<uint64_t>(win_span - 1u) > newest_seq) {
        return reject_inconsistent();
    }
    const uint16_t q_min = min_legal_qwire(wire_fk);
    const uint16_t q_max = max_legal_qwire(wire_fk, uep_max_slot_bytes(dec->opts));
    const size_t unit_b = field_kind_unit_bytes(wire_fk);
    if (q_wire < q_min || q_wire > q_max) {
        return reject_inconsistent();
    }
    if (wire_bytes != kUepWireHeaderBytes + unit_b * static_cast<size_t>(q_wire)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const UepFieldKind target_fk =
        (wire_fk == UepFieldKind::Gf32) ? UepFieldKind::Gf32 : dec->layout.fk;
    const uint16_t eff_qwire =
        (target_fk == UepFieldKind::Gf32 && wire_fk != UepFieldKind::Gf32)
            ? static_cast<uint16_t>((q_wire + 3u) >> 2u)
            : q_wire;

    const uint64_t keep_span = static_cast<uint64_t>(dec->opts.w) + dec->opts.reorder_capacity;
    const uint64_t max_jump = decoder_max_repair_jump(dec);
    if (!dec->has_seen_any) {
        if (newest_seq < dec->opts.source_id) {
            dec->stats.late_packets_dropped += 1u;
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
        if ((newest_seq - dec->opts.source_id) > max_jump) {
            return reject_inconsistent();
        }
    } else {
        if (newest_seq > dec->highest_seq_seen &&
            (newest_seq - dec->highest_seq_seen) > max_jump) {
            return reject_inconsistent();
        }
        if (dec->highest_seq_seen > keep_span && newest_seq < dec->highest_seq_seen - keep_span) {
            dec->stats.late_packets_dropped += 1u;
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
    }

    const uint64_t win_start = newest_seq - static_cast<uint64_t>(win_span - 1u);
    uint32_t n_active = 0u;
    if (sub_mode == kUepSubAll) {
        if (mask_or_runs != 0ULL) return reject_inconsistent();
        for (uint32_t i = 0u; i < win_span; ++i) dec->active_seqs[n_active++] = win_start + i;
    } else if (sub_mode == kUepSubMask64) {
        if (win_span > 64u || mask_or_runs == 0ULL) return reject_inconsistent();
        if (win_span < 64u && (mask_or_runs >> win_span) != 0ULL) return reject_inconsistent();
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
                if (roff != 0u) return reject_inconsistent();
                saw_empty = true;
                continue;
            }
            if (saw_empty) return reject_inconsistent();
            if (r > 0u && roff <= prev_end) return reject_inconsistent();
            if (roff + rlen > win_span || n_active + rlen > 256u) return reject_inconsistent();
            for (uint32_t k = 0u; k < rlen; ++k) {
                dec->active_seqs[n_active++] = win_start + roff + k;
            }
            prev_end = roff + rlen;
        }
        if (n_active == 0u) return reject_inconsistent();
    } else {
        const uint32_t anchor_off = static_cast<uint32_t>(mask_or_runs & 0xFFu);
        const uint32_t span48 = static_cast<uint32_t>((mask_or_runs >> 8u) & 0xFFu);
        const uint64_t mask48 = mask_or_runs >> 16u;
        if (span48 == 0u || span48 > 48u || anchor_off + span48 > win_span) {
            return reject_inconsistent();
        }
        if (mask48 == 0ULL || (span48 < 48u && (mask48 >> span48) != 0ULL)) {
            return reject_inconsistent();
        }
        if ((mask48 & 1ULL) == 0ULL || ((mask48 >> (span48 - 1u)) & 1ULL) == 0ULL) {
            return reject_inconsistent();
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
    bool any_known_non_h = false;
    uint8_t known_pos[256];
    const uint32_t gf8_row_label = (wire_fk == UepFieldKind::Gf8Cauchy) ? ord31 : 0u;

    // O6/O7: Classify known vs unknown in O(n_active) O(1) direct-mapped lookups BEFORE evaluating
    // any GF(2^32)/GF(2^16) field inversions, so n_unk == 0 early-out executes 0 inversions!
    for (uint32_t i = 0u; i < n_active; ++i) {
        const uint64_t s_seq = dec->active_seqs[i];
        uint32_t rsl = 0u;
        if (ring_has_seq(dec, s_seq, rsl)) {
            const uint16_t ring_wire_qw =
                (wire_fk == UepFieldKind::Gf32 && dec->layout.base_fk == UepFieldKind::Gf8Cauchy)
                    ? static_cast<uint16_t>((dec->ring_qwire[rsl] + 3u) >> 2u)
                    : dec->ring_qwire[rsl];
            if (ring_wire_qw > q_wire) {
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
            dec->unk_seqs[n_unk] = s_seq;
            ++n_unk;
        }
    }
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

    if (n_unk == 0u) {
        commit_frontier();
        maybe_demote_idle_uep_decoder_to_gf8(dec);
        dec->stats.early_out_zero_unknown += 1u;
        dec->stats.dependent_repairs += 1u;
        return SERVAL_STATUS_DEPENDENT_REPAIR;
    }

    const uint32_t U_pre = dec->layout.u_cap;
    const bool did_promote_here =
        (wire_fk == UepFieldKind::Gf32 && dec->layout.fk != UepFieldKind::Gf32);
    uint8_t pre_promo_piv_used[256]{};
    uint8_t pre_promo_piv_is_xor[256]{};
    uint16_t pre_promo_piv_qsimd[256]{};
    const uint16_t pre_promo_work_prev_qsimd = dec->work_prev_qsimd;
    if (did_promote_here) {
        for (uint32_t r = 0u; r < U_pre; ++r) {
            pre_promo_piv_used[r] = dec->piv_used[r];
            pre_promo_piv_is_xor[r] = dec->piv_is_xor[r];
            pre_promo_piv_qsimd[r] = dec->piv_qsimd[r];
        }
        promote_uep_decoder_gf8_to_gf32(dec);
    }
    auto revert_promo_if_needed = [&]() noexcept {
        if (did_promote_here) {
            revert_uep_decoder_gf32_to_gf8(dec, pre_promo_piv_used, pre_promo_piv_is_xor,
                                           pre_promo_piv_qsimd, pre_promo_work_prev_qsimd);
        }
    };
    const UepFieldKind fk = dec->layout.fk;

    auto eval_active_coeff = [&](uint64_t s_seq) noexcept -> uint32_t {
        if (is_pw128_sub16) {
            return kPriorityWidth128.sub16[ord31 & 3u][static_cast<uint32_t>(s_seq) & 127u];
        }
        if (wire_fk == UepFieldKind::Gf32) {
            return uep_cauchy_coeff_gf32(dec->session_epoch, ord31 & 0xFFFFu, s_seq);
        }
        if (wire_fk == UepFieldKind::Gf16) {
            return uep_cauchy_coeff_gf16(dec->session_epoch, ord31, s_seq);
        }
        return uep_norm_cauchy_coeff_gf8(gf8_row_label, s_seq, dec->opts.w);
    };

    const bool is_xor_row_gf8 = (fk == UepFieldKind::Gf8Cauchy && gf8_row_label == 0u);
    if (is_pw128_sub16) {
        const uint16_t* const srow = kPriorityWidth128.sub16[ord31 & 3u].data();
        for (uint32_t k = 0u; k < n_known; ++k) {
            dec->known_coeffs[k] = srow[static_cast<uint32_t>(dec->active_seqs[known_pos[k]]) & 127u];
        }
        for (uint32_t u = 0u; u < n_unk; ++u) {
            dec->unk_coeffs[u] = srow[static_cast<uint32_t>(dec->unk_seqs[u]) & 127u];
        }
    } else if (wire_fk == UepFieldKind::Gf32) {
        const uint32_t tot_eval = n_known + n_unk;
        if (tot_eval > 0u) {
            UepGf32CauchyInvHoist inv_h(uep_cauchy_x_r_impl(dec->session_epoch, ord31 & 0xFFFFu));
            for (uint32_t k = 0u; k < n_known; ++k) {
                dec->known_coeffs[k] = inv_h.eval_seq(dec->active_seqs[known_pos[k]]);
            }
            for (uint32_t u = 0u; u < n_unk; ++u) {
                dec->unk_coeffs[u] = inv_h.eval_seq(dec->unk_seqs[u]);
            }
        }
    } else {
        if (!is_xor_row_gf8) {
            for (uint32_t k = 0u; k < n_known; ++k) {
                const uint32_t pos_i = known_pos[k];
                dec->known_coeffs[k] = eval_active_coeff(dec->active_seqs[pos_i]);
            }
        }
        for (uint32_t u = 0u; u < n_unk; ++u) {
            dec->unk_coeffs[u] = is_xor_row_gf8 ? 1u : eval_active_coeff(dec->unk_seqs[u]);
        }
    }

    const size_t P = dec->layout.plane_stride;
    const uint16_t base_qsimd = [&]() noexcept -> uint16_t {
        uint16_t q = static_cast<uint16_t>(round_qwire_to_qsimd(eff_qwire, P));
        for (uint32_t i = 0u; i < n_known; ++i) {
            const uint32_t ks = dec->known_slots[i];
            const uint16_t sqs =
                (fk == UepFieldKind::Gf32 && dec->layout.base_fk == UepFieldKind::Gf8Cauchy)
                    ? static_cast<uint16_t>(round_qwire_to_qsimd((dec->ring_qwire[ks] + 3u) >> 2u, P))
                    : dec->ring_qsimd[ks];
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
            if (wire_fk == UepFieldKind::Gf32) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    std::memcpy(dec->work_planar + p * P, body + p * q_wire, q_wire);
                    if (cur_qsimd > q_wire) {
                        std::memset(dec->work_planar + p * P + q_wire, 0, static_cast<size_t>(cur_qsimd - q_wire));
                    }
                }
            } else {
                uint16_t d_qw = 0u;
                uint16_t d_qs = 0u;
                convert_gf8_bytes_to_gf32_planes(body, q_wire, dec->work_planar, P, d_qw, d_qs, dec->kt->isa, cur_qsimd);
            }
            if (n_known > 0u) {
                if (dec->layout.base_fk == UepFieldKind::Gf8Cauchy) {
                    uint16_t* const kqs8 = dec->known_coeffs16;
                    for (uint32_t i = 0u; i < n_known; ++i) {
                        kqs8[i] = dec->ring_qsimd[dec->known_slots[i]];
                    }
                    fused_dot_1dst_gf8_slots_to_gf32(
                        dec->dispatch_isa, dec->work_planar, dec->known_ptrs, kqs8, dec->known_coeffs,
                        n_known, P, cur_qsimd, /*accumulate=*/true);
                } else {
                    fused_dot_1dst_gf32(dec->dispatch_isa, dec->work_planar, dec->known_ptrs, dec->known_coeffs,
                                        n_known, P, cur_qsimd, /*accumulate=*/true);
                }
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
                fused_dot_1dst_gf16(*dec->kt, dec->dispatch_isa, dec->work_planar, dec->known_ptrs, c16,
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
                fused_dot_1dst_gf8(*dec->kt, dec->dispatch_isa, dec->work_planar, dec->known_ptrs, c8,
                                   n_known, cur_qsimd, /*accumulate=*/true, is_xor_row);
            }
        }
        if (cur_qsimd > dec->work_prev_qsimd || fk != UepFieldKind::Gf32) {
            dec->work_prev_qsimd = cur_qsimd;
        }

        if (n_unk == 0u) {
            if (!is_slot_all_zero(fk, dec->work_planar, P, cur_qsimd)) {
                revert_promo_if_needed();
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            commit_frontier();
            maybe_demote_idle_uep_decoder_to_gf8(dec);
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
                                          nullptr, 0u, raw_actual_b) ||
                (dec->opts.fixed_size != 0u && raw_actual_b != uep_max_slot_bytes(dec->opts))) {
                revert_promo_if_needed();
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            if (has_prefix_tier) {
                const uint8_t raw_tier = extract_packed_slot_tier(fk, dec->scratch_planar, P);
                if (is_h_scoped && raw_tier != 0u) {
                    revert_promo_if_needed();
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
            const bool keep_strikes = commit_first_strikes && !has_hidden_evictions && !did_promote_here;
            for (uint32_t r = 0u; r < U; ++r) {
                const bool was_hidden = (((evict_hide_mask[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
                dec->piv_used[r] = keep_strikes ? strike_piv_used[r] : orig_piv_used[r];
                dec->piv_is_xor[r] = orig_piv_is_xor[r];
                dec->piv_qsimd[r] = orig_piv_qsimd[r];
                if (was_hidden) {
                    const int32_t ld = dec->piv_lead[r];
                    if (ld >= 0 && static_cast<uint32_t>(ld) < V) {
                        dec->var_piv[ld] = static_cast<int32_t>(r);
                    }
                }
            }
            revert_promo_if_needed();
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
                uint64_t* const live_ref_mask = dec->scratch_v_mask;
                const uint32_t vw = dec->layout.v_words;
                for (uint32_t wi = 0u; wi < vw; ++wi) live_ref_mask[wi] = 0ULL;
                for (uint32_t r = 0u; r < U; ++r) {
                    if (dec->piv_used[r] == 0u) continue;
                    const uint64_t* rm = piv_mask_row(dec, r);
                    for (uint32_t wi = 0u; wi < vw; ++wi) live_ref_mask[wi] |= rm[wi];
                }
                for (uint32_t v = 0u; v < V; ++v) {
                    if (dec->var_used[v] != 0u && dec->var_piv[v] < 0 &&
                        (preserve_coeffs == nullptr || preserve_coeffs[v] == 0u) &&
                        ((live_ref_mask[v >> 6u] >> (v & 63u)) & 1ULL) == 0ULL) {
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
            maybe_demote_idle_uep_decoder_to_gf8(dec);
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
                (dec->opts.fixed_size != 0u && actual_b != uep_max_slot_bytes(dec->opts)) ||
                (is_h_scoped && chk_tier && was_h != 0u &&
                 extract_packed_slot_tier(fk, dec->work_planar, P) != 0u)) {
                if (handle_indep_clash(UINT32_MAX) && evict_attempt == 0u) {
                    continue;
                }
                abort_all_tentative(/*commit_first_strikes=*/true);
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            const size_t active_unit_b = field_kind_unit_bytes(fk);
            const uint16_t rec_qw = static_cast<uint16_t>((2u + actual_b + active_unit_b - 1u) / active_unit_b);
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
                                                          nullptr, 0u, tmp_actual) ||
                                (dec->opts.fixed_size != 0u && tmp_actual != uep_max_slot_bytes(dec->opts))) {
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
            const UepFieldKind ring_fk = dec->layout.base_fk;
            const size_t P_ring = dec->layout.base_plane_stride;
            const uint32_t rslot = static_cast<uint32_t>(gseq) & dec->layout.ring_mask;
            uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(rslot) * dec->layout.slot_bytes;
            uint16_t ring_qw = rec_qw;
            uint16_t ring_qs = rec_qs;
            if (fk == UepFieldKind::Gf32 && ring_fk == UepFieldKind::Gf8Cauchy) {
                ring_qw = static_cast<uint16_t>(2u + actual_b);
                ring_qs = static_cast<uint16_t>(round_qwire_to_qsimd(ring_qw, P_ring));
                const uint16_t clr_qs = std::max(ring_qs, dec->ring_qsimd[rslot]);
                convert_gf32_planes_to_gf8_bytes(dec->work_planar, P, dst_pl, ring_qw, dec->kt->isa);
                if (clr_qs > ring_qw) {
                    std::memset(dst_pl + ring_qw, 0, static_cast<size_t>(clr_qs - ring_qw));
                }
            } else {
                const uint16_t clr_qs = std::max(rec_qs, dec->ring_qsimd[rslot]);
                copy_slot_active(fk, dst_pl, dec->work_planar, P, rec_qs);
                if (clr_qs > rec_qs) {
                    uint16_t tmp_q = rec_qs;
                    ensure_slot_watermark(fk, dst_pl, P, tmp_q, clr_qs);
                }
            }
            const uint8_t rec_tier = chk_tier ? extract_packed_slot_tier(ring_fk, dst_pl, P_ring) : 0u;
            dec->ring_seq[rslot] = gseq;
            dec->ring_qwire[rslot] = ring_qw;
            dec->ring_qsimd[rslot] = ring_qs;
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
                    dec, static_cast<uint32_t>(lv_existing), dec->work_planar, rec_qs, rec_tier);
                if (sub_st != SERVAL_STATUS_OK) return sub_st;
            }
            return harvest_determined_variables(dec);
        }

        // work_nnz >= 2: Verify exact post-expiration/post-GC variable & pivot capacity BEFORE mutating state!
        // R43-P1-2: Count only non-expiring variables referenced by dec->work_coeffs or by a surviving non-expiring pivot!
        uint64_t* const surv_ref_mask = dec->scratch_v_mask;
        const uint32_t vw_surv = dec->layout.v_words;
        for (uint32_t wi = 0u; wi < vw_surv; ++wi) surv_ref_mask[wi] = 0ULL;
        for (uint32_t r = 0u; r < U; ++r) {
            if (dec->piv_used[r] == 0u) continue;
            if (cand_min_keep > 0u && dec->piv_lead[r] >= 0 &&
                dec->var_seq[dec->piv_lead[r]] < cand_min_keep) {
                continue;
            }
            const uint64_t* rm = piv_mask_row(dec, r);
            for (uint32_t wi = 0u; wi < vw_surv; ++wi) surv_ref_mask[wi] |= rm[wi];
        }
        uint32_t cur_surv_vars = 0u;
        for (uint32_t v = 0u; v < V; ++v) {
            if (dec->var_used[v] == 0u) continue;
            if (cand_min_keep > 0u && dec->var_seq[v] < cand_min_keep) continue;
            if (dec->work_coeffs[v] != 0u ||
                ((surv_ref_mask[v >> 6u] >> (v & 63u)) & 1ULL) != 0ULL) {
                ++cur_surv_vars;
            }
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
                                                      nullptr, 0u, tmp_actual) ||
                            (dec->opts.fixed_size != 0u && tmp_actual != uep_max_slot_bytes(dec->opts))) {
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



serval_status_t uep_repair_max_wire_bytes(const InternalStreamOptions* opts,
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
    const serval_status_t st = validate_stream_options(opts, SERVAL_V2_ROLE_UNSPECIFIED);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    const UepFieldKind fk = law_to_field_kind(opts->coding_law);
    const UepFieldKind max_fk = (fk == UepFieldKind::Gf8Cauchy) ? UepFieldKind::Gf32 : fk;
    const uint16_t q_max = max_legal_qwire(max_fk, uep_max_slot_bytes(*opts));
    const size_t elem_b = field_kind_unit_bytes(max_fk);
    *out_wire_bytes = kUepWireHeaderBytes + elem_b * static_cast<size_t>(q_max);
    return SERVAL_STATUS_OK;
}

namespace {

SERVAL_FORCE_INLINE serval_status_t uep_encoder_add_source_impl(UepEncoder* enc,
                                                                uint64_t seq,
                                                                serval_uep_tier_t tier,
                                                                const uint8_t* data,
                                                                size_t data_bytes,
                                                                bool prevalidated) noexcept {
    if (!prevalidated) {
        if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kUepEncMagicTag ||
                            tier > SERVAL_UEP_TIER_LOW ||
                            (data_bytes > 0u && data == nullptr))) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (SERVAL_UNLIKELY(seq == std::numeric_limits<uint64_t>::max() || seq != enc->next_seq)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t max_slot = uep_max_slot_bytes(enc->opts);
        if (enc->opts.fixed_size != 0u) {
            if (SERVAL_UNLIKELY(data_bytes != static_cast<size_t>(enc->opts.packet_bytes))) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
        } else if (SERVAL_UNLIKELY(data_bytes >= max_slot)) {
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
    } else if (SERVAL_UNLIKELY(seq == std::numeric_limits<uint64_t>::max() || seq != enc->next_seq)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t slot = static_cast<uint32_t>(seq) & enc->layout.ring_mask;
    uint8_t* const slot_base = enc->ring_planar + static_cast<size_t>(slot) * enc->layout.slot_bytes;
    uint16_t qw = 0u;
    if (SERVAL_LIKELY(enc->layout.fk == UepFieldKind::Gf8Cauchy)) {
        const uint16_t payload_len = static_cast<uint16_t>(data_bytes);
        const uint16_t actual_len = static_cast<uint16_t>(1u + payload_len);
        qw = static_cast<uint16_t>(3u + payload_len);
        const uint16_t qs = static_cast<uint16_t>(round_qwire_to_qsimd(qw, enc->layout.plane_stride));
        const uint16_t prev_q = enc->ring_qsimd[slot];
        const uint16_t clr_q = (qs > prev_q) ? qs : prev_q;
        store_le16_u(slot_base, actual_len);
        slot_base[2] = static_cast<uint8_t>(tier);
        if (SERVAL_LIKELY(payload_len > 0u)) {
            std::memcpy(slot_base + 3u, data, payload_len);
        }
        if (clr_q > qw) {
            std::memset(slot_base + qw, 0, static_cast<size_t>(clr_q) - qw);
        }
        enc->ring_qsimd[slot] = qs;
    } else {
        pack_tiered_logical_to_slot(
            enc->layout.fk,
            slot_base,
            enc->layout.plane_stride,
            enc->ring_qsimd[slot],
            tier,
            data,
            static_cast<uint16_t>(data_bytes),
            qw,
            enc->kt->isa);
    }
    enc->ring_qwire[slot] = qw;
    enc->ring_raw_len[slot] = static_cast<uint16_t>(data_bytes);
    enc->ring_tier[slot] = tier;
    enc->next_seq = seq + 1u;
    if (SERVAL_UNLIKELY(enc->endpoint_dirty)) {
        enc->tail_mode = false;
        if (SERVAL_UNLIKELY(enc->ord_dirty_l1 != 0u)) {
            clear_uep_ord_used(enc);
        }
        enc->endpoint_gf8_used = 0u;
        enc->endpoint_pw128_ext_used = 0u;
        std::memset(enc->endpoint_gf8_tier_cnt, 0, sizeof(enc->endpoint_gf8_tier_cnt));
        enc->endpoint_gf8_subspan = 0u;
        enc->endpoint_gf16_emits = 0u;
        enc->endpoint_gf32_emits = 0u;
        enc->endpoint_pw128_sub16_mask = 0u;
        enc->endpoint_auto_start = 0u;
        enc->endpoint_has_explicit_ord = false;
        enc->gf8_ctx_valid = false;
        enc->endpoint_dirty = false;
    }
    return SERVAL_STATUS_OK;
}

}  // namespace

SERVAL_UEP_HOT_ALIGN64 serval_status_t uep_encoder_add_source(UepEncoder* enc,
                                       uint64_t seq,
                                       serval_uep_tier_t tier,
                                       const uint8_t* data,
                                       size_t data_bytes,
                                       bool prevalidated) noexcept {
    return uep_encoder_add_source_impl(enc, seq, tier, data, data_bytes, prevalidated);
}

SERVAL_UEP_HOT_ALIGN64 serval_status_t uep_decoder_add_source(UepDecoder* dec,
                                       uint64_t seq,
                                       serval_uep_tier_t tier,
                                       const uint8_t* data,
                                       size_t data_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag ||
        tier > SERVAL_UEP_TIER_LOW ||
        (data_bytes > 0u && data == nullptr) ||
        seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t max_slot = uep_max_slot_bytes(dec->opts);
    if (dec->opts.fixed_size != 0u) {
        if (data_bytes != static_cast<size_t>(dec->opts.packet_bytes)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    } else if (data_bytes >= max_slot) {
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

    const uint64_t max_jump = decoder_max_source_jump(dec);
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

    const UepFieldKind ring_fk = dec->layout.base_fk;
    const size_t P_ring = dec->layout.base_plane_stride;
    uint32_t existing_slot = 0u;
    if (ring_has_seq(dec, seq, existing_slot)) {
        uint16_t tmp_qw = 0u;
        const uint16_t eqs = dec->ring_qsimd[existing_slot];
        uint16_t scratch_prev = eqs;
        pack_tiered_logical_to_slot(
            ring_fk, dec->scratch_planar, P_ring,
            scratch_prev, tier, data, static_cast<uint16_t>(data_bytes), tmp_qw, dec->kt->isa);
        const uint8_t* eslot =
            dec->ring_planar + static_cast<size_t>(existing_slot) * dec->layout.slot_bytes;
        bool same = (dec->ring_qwire[existing_slot] == tmp_qw);
        if (same) {
            if (ring_fk == UepFieldKind::Gf32) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    if (std::memcmp(eslot + p * P_ring, dec->scratch_planar + p * P_ring, eqs) != 0) same = false;
                }
            } else if (ring_fk == UepFieldKind::Gf16) {
                same = (std::memcmp(eslot, dec->scratch_planar, eqs) == 0) &&
                       (std::memcmp(eslot + P_ring, dec->scratch_planar + P_ring, eqs) == 0);
            } else {
                same = (std::memcmp(eslot, dec->scratch_planar, eqs) == 0);
            }
        }
        if (!same) {
            dec->stats.inconsistent_rejected += 1u;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        return SERVAL_STATUS_DUPLICATE_PACKET;
    }

    const uint64_t keep_span = static_cast<uint64_t>(dec->opts.w) + dec->opts.reorder_capacity;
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
            purge_unpinned_stale_ring_below(dec, seq - keep_span);
        }
    }

    const uint32_t sl = static_cast<uint32_t>(seq) & dec->layout.ring_mask;
    uint8_t* dst_pl = dec->ring_planar + static_cast<size_t>(sl) * dec->layout.slot_bytes;
    uint16_t qw = 0u;
    pack_tiered_logical_to_slot(
        ring_fk, dst_pl, P_ring, dec->ring_qsimd[sl],
        tier, data, static_cast<uint16_t>(data_bytes), qw, dec->kt->isa);
    dec->ring_seq[sl] = seq;
    dec->ring_qwire[sl] = qw;
    dec->ring_actual_len[sl] = static_cast<uint16_t>(1u + data_bytes);
    dec->ring_tier[sl] = tier;
    dec->ring_state[sl] = 1u;

    const int32_t v_idx = find_var_slot(dec, seq);
    if (v_idx >= 0) {
        serval_status_t sub_st = SERVAL_STATUS_OK;
        if (dec->layout.fk == UepFieldKind::Gf32 && ring_fk == UepFieldKind::Gf8Cauchy) {
            uint16_t qw32 = 0u;
            uint16_t qs32 = 0u;
            convert_gf8_bytes_to_gf32_planes(
                dst_pl, qw, dec->scratch_planar, dec->layout.plane_stride, qw32, qs32, dec->kt->isa, 1u);
            sub_st = substitute_known_source_into_pivots(
                dec, static_cast<uint32_t>(v_idx), dec->scratch_planar, qs32, dec->ring_tier[sl]);
        } else {
            sub_st = substitute_known_source_into_pivots(
                dec, static_cast<uint32_t>(v_idx), dst_pl, dec->ring_qsimd[sl], dec->ring_tier[sl]);
        }
        // Source is already validated and committed; poisoned pivots discovered during harvest
        // are already evicted and counted in stats.poisoned_pivots_evicted / inconsistent_rejected.
        return (sub_st == SERVAL_STATUS_INCONSISTENT_EQUATION) ? SERVAL_STATUS_OK : sub_st;
    }
    maybe_demote_idle_uep_decoder_to_gf8(dec);
    return SERVAL_STATUS_OK;
}

SERVAL_UEP_HOT_ALIGN64 serval_status_t uep_decoder_pop_recovered(UepDecoder* dec,
                                          uint64_t* out_seq,
                                          serval_uep_tier_t* out_tier,
                                          uint8_t* out_data,
                                          size_t out_cap,
                                          size_t* out_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag ||
        out_seq == nullptr || out_bytes == nullptr ||
        (out_cap > 0u && out_data == nullptr)) {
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
    if (out_tier != nullptr) {
        ByteSpan sp_tier{};
        if (!make_span(out_tier, sizeof(*out_tier), sp_tier) ||
            spans_overlap(sp_ws, sp_tier) ||
            spans_overlap(sp_seq, sp_tier) ||
            spans_overlap(sp_len, sp_tier) ||
            (out_cap > 0u && spans_overlap(sp_tier, sp_out))) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t cap = dec->layout.deliv_cap;
    const uint32_t max_slot = uep_max_slot_bytes(dec->opts);
    for (;;) {
        if (dec->deliv_count == 0u && dec->pending_harvest) {
            dec->pending_harvest = false;
            (void)harvest_determined_variables(dec);
        }
        if (dec->deliv_count == 0u) {
            break;
        }
        const uint64_t seq = dec->deliv_seq[dec->deliv_head];
        uint32_t rsl = 0u;
        if (!ring_has_seq(dec, seq, rsl)) {
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        const uint8_t* slot_pl = dec->ring_planar + static_cast<size_t>(rsl) * dec->layout.slot_bytes;
        uint8_t peek_tier = 0u;
        size_t payload_len = 0u;
        if (!validate_and_unpack_tiered_slot(
                dec->layout.base_fk, slot_pl, dec->layout.base_plane_stride, dec->ring_qsimd[rsl],
                max_slot, &peek_tier, nullptr, 0u, false, payload_len, dec->kt->isa)) {
            unpin_ring_slot(dec, rsl);
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            continue;
        }
        if (dec->opts.fixed_size != 0u && payload_len != static_cast<size_t>(dec->opts.packet_bytes)) {
            dec->ring_pinned[rsl] = 0u;
            dec->ring_state[rsl] = 0u;
            dec->ring_qwire[rsl] = 0u;
            dec->ring_actual_len[rsl] = 0u;
            dec->deliv_head = (dec->deliv_head + 1u) % cap;
            dec->deliv_count -= 1u;
            dec->stats.inconsistent_rejected += 1u;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        dec->ring_actual_len[rsl] = static_cast<uint16_t>(1u + payload_len);
        if ((payload_len > 0u && out_data == nullptr) || out_cap < payload_len) {
            *out_seq = seq;
            if (out_tier != nullptr) {
                *out_tier = peek_tier;
            }
            *out_bytes = payload_len;
            return SERVAL_STATUS_INVALID_SIZE;
        }
        uint8_t tier_val = peek_tier;
        if (payload_len > 0u) {
            if (!validate_and_unpack_tiered_slot(
                    dec->layout.base_fk, slot_pl, dec->layout.base_plane_stride, dec->ring_qsimd[rsl],
                    max_slot, &tier_val, out_data, out_cap, true, payload_len, dec->kt->isa, /*skip_validate=*/true)) {
                unpin_ring_slot(dec, rsl);
                dec->deliv_head = (dec->deliv_head + 1u) % cap;
                dec->deliv_count -= 1u;
                continue;
            }
        }
        *out_seq = seq;
        if (out_tier != nullptr) {
            *out_tier = tier_val;
        }
        *out_bytes = payload_len;
        unpin_ring_slot(dec, rsl);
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

serval_status_t uep_decoder_peek_recovered(const UepDecoder* dec,
                                           serval_packet_t* out_pkt) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || out_pkt == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_pkt{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(out_pkt, sizeof(*out_pkt), sp_pkt) ||
        spans_overlap(sp_ws, sp_pkt)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t cap = dec->layout.deliv_cap;
    const uint32_t max_slot = uep_max_slot_bytes(dec->opts);
    for (uint32_t i = 0u; i < dec->deliv_count; ++i) {
        const uint32_t idx = (dec->deliv_head + i) % cap;
        const uint64_t seq = dec->deliv_seq[idx];
        uint32_t rsl = 0u;
        if (!ring_has_seq(dec, seq, rsl)) continue;
        const uint8_t* slot_pl = dec->ring_planar + static_cast<size_t>(rsl) * dec->layout.slot_bytes;
        uint8_t peek_tier = 0u;
        size_t payload_len = 0u;
        if (!validate_and_unpack_tiered_slot(
                dec->layout.base_fk, slot_pl, dec->layout.base_plane_stride, dec->ring_qsimd[rsl],
                max_slot, &peek_tier, nullptr, 0u, false, payload_len, dec->kt->isa) ||
            (dec->opts.fixed_size != 0u && payload_len != static_cast<size_t>(dec->opts.packet_bytes))) {
            continue;
        }
        out_pkt->seq = seq;
        out_pkt->bytes = static_cast<uint32_t>(payload_len);
        out_pkt->priority = peek_tier;
        return SERVAL_STATUS_OK;
    }
    out_pkt->seq = 0u;
    out_pkt->bytes = 0u;
    out_pkt->priority = SERVAL_HIGH;
    return SERVAL_STATUS_NEED_MORE_PACKETS;
}

SERVAL_UEP_HOT_ALIGN64 serval_status_t uep_decoder_add_repair_wire(UepDecoder* dec,
                                            const uint8_t* wire_data,
                                            size_t wire_bytes) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag || wire_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (wire_bytes < kUepWireHeaderBytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uint32_t hdr_ord16 = static_cast<uint32_t>(load_le16_u(wire_data + 16u));
    const uint16_t end_lo16 = load_le16_u(wire_data + 18u);
    uint64_t win_end = 0u;
    if (!dec->has_seen_any) {
        const uint64_t base_end = dec->opts.source_id;
        const uint16_t udelta = static_cast<uint16_t>(end_lo16 - static_cast<uint16_t>(base_end & 0xFFFFu));
        const uint64_t fwd = (udelta == 0u) ? 65536ULL : static_cast<uint64_t>(udelta);
        if (fwd > 32768ULL || std::numeric_limits<uint64_t>::max() - base_end < fwd) {
            dec->stats.inconsistent_rejected += 1u;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        win_end = base_end + fwd;
    } else {
        const uint64_t ref_end = dec->highest_seq_seen + 1u;
        const int64_t sdelta = static_cast<int64_t>(static_cast<int16_t>(
            static_cast<uint16_t>(end_lo16 - static_cast<uint16_t>(ref_end & 0xFFFFu))));
        if (sdelta < 0) {
            const uint64_t back = static_cast<uint64_t>(-sdelta);
            if (ref_end <= back) {
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            win_end = ref_end - back;
        } else {
            const uint64_t fwd = static_cast<uint64_t>(sdelta);
            if (std::numeric_limits<uint64_t>::max() - ref_end < fwd) {
                dec->stats.inconsistent_rejected += 1u;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            win_end = ref_end + fwd;
        }
    }
    return uep_decoder_add_repair(dec, static_cast<uint64_t>(hdr_ord16), win_end - 1u, wire_data, wire_bytes);
}

serval_status_t uep_decoder_flush(UepDecoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kUepDecMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->deliv_count > 0u) {
        return SERVAL_STATUS_NEED_DRAIN;
    }
    if (dec->pending_harvest) {
        dec->pending_harvest = false;
        (void)harvest_determined_variables(dec);
    }
    return SERVAL_STATUS_OK;
}

}  // namespace serval::v2::stream
