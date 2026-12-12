#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Empirically calibrated architecture & microarchitecture dispatch thresholds
// for cheetah-rateless / serval, derived from bench/experiments/exp{1..6}_*.cpp
// on AMD Ryzen Threadripper 9980X (64 physical cores, 8 CCDs x 8 cores,
// 32 MiB L3/CCD, Zen 5, AVX2+GFNI & pure-AVX2).
//
// See bench/experiments/RESULTS.md and math.md for full measurement tables.
// Zero external dependencies beyond types.hpp, C++20 constexpr, safe for
// -Wall -Wextra -Werror -fno-exceptions -fno-rtti and strict baseline ISA.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "cheetah_rateless/types.hpp"

namespace serval::thresholds {

// ============================================================================
// 0. Cache-Conflict-Free Row Stride Rule (Discovered in Exp 2 & Exp 3)
// ============================================================================
// On Zen 5 (48 KiB 12-way L1d, 1 MiB 16-way L2), power-of-two row strides that
// are multiples of 1024 B (1 KB, 2 KB, 4 KB, 16 KB, 32 KB) suffer severe set-
// associativity thrashing across large N (up to 12x slowdown at N=65536, S=64KB).
// Padding by +64 B (1 cache line) whenever (stride & 1023) == 0 eliminates it.

using ::serval::kAliasConflictModulus;
using ::serval::alias_free_row_stride;

// ============================================================================
// 1. Mode 2 Parity Anchor Field & Chunk Ring Architecture (Exp 1 & Exp 5)
// ============================================================================

enum class Mode2AnchorField : uint8_t {
    GF16_KeyedBijection = 1,      // 2 half-planes, v_15 ^ V_15, 2048 V_4-cosets (DEFAULT)
    GF32_W24_KeyedBijection = 2,  // 4 quarter-planes, v_23 ^ V_23 (opt-in <1e-6 +0 mode)
};

enum class Mode2ChunkPolicy : uint8_t {
    Flat256Ring = 0,      // 100% pure-GF(2^8) origin-translated IFFT_{V_8} (DEFAULT for W >= 512)
    SmallFlat64Ring = 1,  // Narrow windows W < 512
    BentleySaxeRamp = 2,  // Opt-in only (slower throughput & worse p99/p99.9 jitter)
};

struct Mode2Thresholds {
    // Exp 1 (13.8M trials): GF(2^16) keyed bijection at B_p=16 stalls 2.11e-5 (+0),
    // 0/2.7M (+1cov) — 11x-47x below 0.1% gate. Mandatory keyed bijection avoids
    // 0.39% birthday-collision cliff of naive random hashing.
    Mode2AnchorField default_anchor_field = Mode2AnchorField::GF16_KeyedBijection;
    bool require_keyed_bijection = true;
    uint32_t parity_micro_coset_size = 16u;  // B_p = 16 (p = 4)
    uint32_t parity_micro_coset_log = 4u;

    // Exp 5: Flat G=256 beats Bentley-Saxe by +24%..+76% throughput and 1.7x..58x jitter.
    uint32_t flat256_min_window = 512u;
    uint32_t default_chunk_size = 256u;  // 100% pure-GF(2^8) IFFT_{V_8}
};

inline constexpr Mode2Thresholds kMode2Thresholds{};

[[nodiscard]] constexpr Mode2ChunkPolicy choose_mode2_chunk_policy(uint32_t window_w) noexcept {
    return (window_w >= kMode2Thresholds.flat256_min_window)
               ? Mode2ChunkPolicy::Flat256Ring
               : Mode2ChunkPolicy::SmallFlat64Ring;
}

// ============================================================================
// 2. Transform Family Selection: PhiLCH16/32 vs Conjugate-Orbit FAFFT (Exp 3)
// ============================================================================

struct TransformThresholds {
    // Exp 3: PhiLCH16/32 beats FAFFT by 1.54x-2.57x (Tier 2) and 3.4x-4.7x (Tier 3)
    // across BOTH AVX2+GFNI and pure-AVX2 due to 45%-80% orbit-folding overhead.
    bool enable_fafft_tier2_gfni = false;
    bool enable_fafft_tier2_avx2 = false;
    bool enable_fafft_tier3_gfni = false;
    bool enable_fafft_tier3_avx2 = false;
};

inline constexpr TransformThresholds kTransformThresholds{};

// ============================================================================
// 3. Mode 1 Non-Power-of-Two K: Dyadic Newton vs Input-Pruned T (Exp 2)
// ============================================================================

struct Mode1NonPow2Thresholds {
    // Exp 2 (T = 8192, S = 1408 B & 64 KB, AVX2+GFNI & pure-AVX2):
    //   - popcount(K) <= 2 (all K/T <= 0.75): Dyadic wins by 1.05x-1.56x (+2x-2.5x Emit256)
    //   - popcount(K) == 3: crossover at K/T ~ 0.62 (64 KB) / 0.68 (1408 B)
    //   - popcount(K) >= 4: Pruned-T wins unconditionally (1.22x-5.76x faster)
    uint32_t dyadic_max_popcount_always = 2u;
    uint32_t dyadic_max_popcount_large_s = 3u;
    uint32_t dyadic_pop3_max_fill_pct = 62u;  // K * 100 <= 62 * T
    size_t dyadic_pop3_min_packet_bytes = 16384u;
};

inline constexpr Mode1NonPow2Thresholds kMode1NonPow2Thresholds{};

[[nodiscard]] constexpr bool use_dyadic_newton_block0(
    uint32_t K,
    uint32_t T,
    size_t packet_bytes) noexcept {
    if (K == 0u || K >= T || (K & (K - 1u)) == 0u) {
        return false;
    }
    const uint32_t pop = static_cast<uint32_t>(std::popcount(K));
    if (pop <= kMode1NonPow2Thresholds.dyadic_max_popcount_always) {
        return true;
    }
    if (pop == kMode1NonPow2Thresholds.dyadic_max_popcount_large_s &&
        packet_bytes >= kMode1NonPow2Thresholds.dyadic_pop3_min_packet_bytes &&
        static_cast<uint64_t>(K) * 100u <=
            static_cast<uint64_t>(kMode1NonPow2Thresholds.dyadic_pop3_max_fill_pct) * T) {
        return true;
    }
    return false;
}

// ============================================================================
// 4. Mode 1 Decode Regime Crossovers: Regime A / FwdResid / Regime B (Exp 4)
// ============================================================================

enum class Mode1DecodeChoice : uint8_t {
    RegimeA_DirectCauchy = 0,     // e_0 <= tau_direct: tiled e_0 x K Cauchy matmul
    RegimeA_ForwardResidual = 1,  // tau_direct < e_0 <= tau_residual: IFFT_0 + pruned FFT + e_0^2 Cauchy
    RegimeB_SwapRatioFFT = 2,     // e_0 > tau_residual: Swap-Ratio Coset-FFT (C_blk^{-2})
};

[[nodiscard]] constexpr uint32_t isqrt_u32(uint32_t x) noexcept {
    uint32_t lo = 0u;
    uint32_t hi = (x < 65535u) ? x : 65535u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo + 1u) >> 1u);
        if (mid * mid <= x) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return lo;
}

// Exp 4 / Wave C-4 measured crossover curve (using floor(log2(K)) buckets: <=10 -> K<2048, <=12 -> K<8192):
//   GFNI (AVX2+GFNI, AVX-512+GFNI):
//     floor(log2(K)) <= 10 -> tau_direct = 8,                         tau_residual = 4*sqrt(K) (128 @ 1024)
//     floor(log2(K)) <= 12 -> tau_direct = 16 (all S; no >=16KB raise), tau_residual = 4*sqrt(K) (256 @ 4096)
//     floor(log2(K)) >  12 -> tau_direct = 32 (<16KB) / 16 (>=16KB),  tau_residual = min(1024, 4*sqrt(K))
//   Non-GFNI SIMD (AVX-512, AVX2, AVX128, SSSE3, NEON):
//     floor(log2(K)) <= 10 -> tau_direct = 8,                         tau_residual = 3*sqrt(K) (96 @ 1024) for K<=1024
//     floor(log2(K)) <= 12 -> tau_direct = 8  (all S),                tau_residual = 4*sqrt(K) (256 @ 4096)
//     floor(log2(K)) >  12 -> tau_direct = 16 (all S),                tau_residual = min(1024, 4*sqrt(K))
//   Scalar:
//     same tau_direct as non-GFNI SIMD (8 / 8 / 16); tau_residual = min(1024, 4*sqrt(K)) (128 @ 1024).
[[nodiscard]] constexpr uint32_t mode1_tau_direct(
    uint32_t K,
    size_t packet_bytes,
    IsaLevel isa) noexcept {
    const uint32_t log_k = (K <= 1u) ? 0u : static_cast<uint32_t>(31u - std::countl_zero(K));
    const bool large_s = (packet_bytes >= 16384u);
    if (isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx512Gfni) {
        if (log_k <= 10u) return 8u;
        if (log_k <= 12u) return 16u;
        return large_s ? 16u : 32u;
    }
    if (log_k <= 10u) return 8u;
    if (log_k <= 12u) return 8u;
    return 16u;
}

[[nodiscard]] constexpr uint32_t mode1_tau_residual(uint32_t K, IsaLevel isa) noexcept {
    const uint32_t sq = isqrt_u32(K);
    const bool is_non_gfni_simd =
        (isa == IsaLevel::Avx512 || isa == IsaLevel::Avx2 ||
         isa == IsaLevel::Avx128 || isa == IsaLevel::Ssse3 || isa == IsaLevel::Neon);
    uint32_t tau = (is_non_gfni_simd && K <= 1024u) ? (3u * sq) : (4u * sq);
    if (tau < 32u) tau = 32u;
    if (tau > 1024u) tau = 1024u;
    return (tau < K) ? tau : K;
}

[[nodiscard]] constexpr Mode1DecodeChoice choose_mode1_decode_regime(
    uint32_t K,
    uint32_t e0,
    size_t packet_bytes,
    IsaLevel isa) noexcept {
    if (e0 <= mode1_tau_direct(K, packet_bytes, isa)) {
        return Mode1DecodeChoice::RegimeA_DirectCauchy;
    }
    if (e0 <= mode1_tau_residual(K, isa)) {
        return Mode1DecodeChoice::RegimeA_ForwardResidual;
    }
    return Mode1DecodeChoice::RegimeB_SwapRatioFFT;
}

// ============================================================================
// 5. Threadripper 9980X (8-CCD / 64-Core) Parallel Partitioning Cliff (Exp 6)
// ============================================================================

enum class ParallelPartitionMode : uint8_t {
    Serial = 0,                  // 1 core
    QuarterPlaneCosetBlock = 1,  // 2 half-planes x B_cosets (wins 2.3x-6.6x for MTU S <= 4 KB)
    ColumnSlab256 = 2,           // Zero-barrier 256B column slabs (wins 3.3x at S = 64 KB, 26.1 GB/s)
    ColumnSlab512 = 3,           // Zero-barrier 512B column slabs (best at 64T on huge S >= 64 KB)
};

struct ParallelPlan {
    ParallelPartitionMode mode = ParallelPartitionMode::Serial;
    uint32_t max_threads = 1u;
    uint32_t max_ccds = 1u;
    size_t slab_bytes = 256u;
};

struct CcdScalingThresholds {
    uint32_t cores_per_ccd = 8u;
    size_t l3_bytes_per_ccd = 32u * 1024u * 1024u;  // 32 MiB/CCD on Zen 5 Threadripper 9980X

    // Exp 6 empirically measured byte footprint cliffs (total payload = K * S):
    size_t min_bytes_for_parallel = 256u * 1024u;           // < 256 KiB -> stay 1T
    size_t min_bytes_to_span_2_ccds = 16u * 1024u * 1024u;  // 5.77 MB peaks at 1 CCD (8T=26 GB/s) and regresses at 2+ CCDs
    size_t min_bytes_to_span_4_ccds = 20u * 1024u * 1024u;  // 23 MB & 33.6 MB scale cleanly to 2-4 CCDs (16-32T)
    size_t min_bytes_to_span_8_ccds = 48u * 1024u * 1024u;  // >= 48 MB + zero-barrier Column-Slab -> 4-8 CCDs (32-64T)

    uint32_t coset_block_max_threads = 32u;  // Cap Coset-Block at 4 CCDs (32T) to avoid 8-CCD barrier convoying
    size_t preferred_slab_bytes = 256u;
};

inline constexpr CcdScalingThresholds kCcdThresholds{};

// Compute footprint-aware CCD thread cap for any parallel work footprint.
// When `zero_barrier_slabs == false` (barrier-synchronized coset/stage work), caps at <= 32T (4 CCDs).
[[nodiscard]] constexpr uint32_t ccd_thread_cap(
    uint64_t footprint_bytes,
    uint32_t available_threads,
    bool zero_barrier_slabs = true) noexcept {
    if (available_threads <= 1u || footprint_bytes < kCcdThresholds.min_bytes_for_parallel) {
        return 1u;
    }
    uint32_t max_ccds = 1u;
    if (footprint_bytes >= kCcdThresholds.min_bytes_to_span_8_ccds) {
        max_ccds = 8u;
    } else if (footprint_bytes >= kCcdThresholds.min_bytes_to_span_4_ccds) {
        max_ccds = 4u;
    } else if (footprint_bytes >= kCcdThresholds.min_bytes_to_span_2_ccds) {
        max_ccds = 2u;
    }
    uint32_t cap = max_ccds * kCcdThresholds.cores_per_ccd;
    if (!zero_barrier_slabs && cap > kCcdThresholds.coset_block_max_threads) {
        cap = kCcdThresholds.coset_block_max_threads;
    }
    return (cap < available_threads) ? cap : available_threads;
}

[[nodiscard]] constexpr ParallelPlan choose_parallel_plan(
    uint32_t K,
    size_t packet_bytes,
    uint32_t available_phys_cores) noexcept {
    if (K == 0u || packet_bytes == 0u || available_phys_cores <= 1u) {
        return ParallelPlan{ParallelPartitionMode::Serial, 1u, 1u, 256u};
    }
    const uint64_t k64 = static_cast<uint64_t>(K);
    const uint64_t s64 = static_cast<uint64_t>(packet_bytes);
    const uint64_t footprint = (s64 > std::numeric_limits<uint64_t>::max() / k64)
                                   ? std::numeric_limits<uint64_t>::max()
                                   : (k64 * s64);
    if (footprint < kCcdThresholds.min_bytes_for_parallel) {
        return ParallelPlan{ParallelPartitionMode::Serial, 1u, 1u, 256u};
    }

    uint32_t max_ccds = 1u;
    if (footprint >= kCcdThresholds.min_bytes_to_span_8_ccds) {
        max_ccds = 8u;
    } else if (footprint >= kCcdThresholds.min_bytes_to_span_4_ccds) {
        max_ccds = 4u;
    } else if (footprint >= kCcdThresholds.min_bytes_to_span_2_ccds) {
        max_ccds = 2u;
    }
    uint32_t target_threads = max_ccds * kCcdThresholds.cores_per_ccd;
    if (target_threads > available_phys_cores) {
        target_threads = available_phys_cores;
    }

    // Count independent 256B/512B column slabs across 2 Tier-2 half-planes (L_q = ceil(S/4)).
    const size_t l_q = quarter_plane_bytes(packet_bytes);
    const size_t slabs_256 = (l_q == 0u) ? 0u : (size_t{2u} * (((l_q - 1u) / 256u) + 1u));
    const size_t slabs_512 = (l_q == 0u) ? 0u : (size_t{2u} * (((l_q - 1u) / 512u) + 1u));

    const uint32_t slab_threads =
        (slabs_256 < static_cast<size_t>(target_threads))
            ? static_cast<uint32_t>(slabs_256)
            : target_threads;
    const uint32_t coset_threads =
        (target_threads > kCcdThresholds.coset_block_max_threads)
            ? kCcdThresholds.coset_block_max_threads
            : target_threads;

    // Prefer zero-barrier ColumnSlab whenever it reaches at least as many threads as the
    // 4-CCD-capped QuarterPlaneCosetBlock plan, guaranteeing monotonic max_threads =
    // min(target_threads, max(slabs_256, 32)) and monotonic max_ccds = ceil(max_threads / 8).
    if (slab_threads >= coset_threads) {
        uint32_t slab_ccds =
            (slab_threads + kCcdThresholds.cores_per_ccd - 1u) / kCcdThresholds.cores_per_ccd;
        if (slab_ccds < 1u) {
            slab_ccds = 1u;
        }
        if (slab_threads >= 64u && slabs_512 >= static_cast<size_t>(slab_threads)) {
            return ParallelPlan{ParallelPartitionMode::ColumnSlab512, slab_threads, slab_ccds, 512u};
        }
        return ParallelPlan{ParallelPartitionMode::ColumnSlab256, slab_threads, slab_ccds, 256u};
    }

    uint32_t coset_ccds =
        (coset_threads + kCcdThresholds.cores_per_ccd - 1u) / kCcdThresholds.cores_per_ccd;
    if (coset_ccds > 4u) {
        coset_ccds = 4u;
    }
    if (coset_ccds < 1u) {
        coset_ccds = 1u;
    }
    return ParallelPlan{ParallelPartitionMode::QuarterPlaneCosetBlock, coset_threads, coset_ccds, 256u};
}

// ============================================================================
// Compile-Time Invariant Verification (Zero Runtime Overhead)
// ============================================================================

static_assert(alias_free_row_stride(0u) == 0u);
static_assert(alias_free_row_stride(1u) == 64u);
static_assert(alias_free_row_stride(352u) == 384u);
static_assert(alias_free_row_stride(1024u) == 1088u);
static_assert(alias_free_row_stride(4096u) == 4160u);
static_assert(alias_free_row_stride(16384u) == 16448u);
static_assert(alias_free_row_stride(32768u) == 32832u);
static_assert(alias_free_row_stride(std::numeric_limits<size_t>::max()) == 0u);
static_assert(alias_free_row_stride(std::numeric_limits<size_t>::max() - 62u) == 0u);
static_assert(alias_free_row_stride(std::numeric_limits<size_t>::max() - 63u) ==
              (std::numeric_limits<size_t>::max() - 63u));

static_assert(choose_mode2_chunk_policy(256u) == Mode2ChunkPolicy::SmallFlat64Ring);
static_assert(choose_mode2_chunk_policy(512u) == Mode2ChunkPolicy::Flat256Ring);
static_assert(choose_mode2_chunk_policy(4096u) == Mode2ChunkPolicy::Flat256Ring);
static_assert(!kTransformThresholds.enable_fafft_tier2_gfni);
static_assert(!kTransformThresholds.enable_fafft_tier3_gfni);

static_assert(use_dyadic_newton_block0(4097u, 8192u, 1408u));
static_assert(use_dyadic_newton_block0(6144u, 8192u, 1408u));
static_assert(!use_dyadic_newton_block0(4111u, 8192u, 1408u));
static_assert(!use_dyadic_newton_block0(7168u, 8192u, 65536u));
static_assert(!use_dyadic_newton_block0(8191u, 8192u, 65536u));

static_assert(mode1_tau_direct(1024u, 1408u, IsaLevel::Avx2Gfni) == 8u);
static_assert(mode1_tau_direct(4096u, 1408u, IsaLevel::Avx2Gfni) == 16u);
static_assert(mode1_tau_direct(4096u, 65536u, IsaLevel::Avx2Gfni) == 16u);
static_assert(mode1_tau_direct(4096u, 1408u, IsaLevel::Avx512Gfni) == 16u);
static_assert(mode1_tau_direct(4096u, 65536u, IsaLevel::Avx512Gfni) == 16u);
static_assert(mode1_tau_direct(4096u, 1408u, IsaLevel::Avx512) == 8u);
static_assert(mode1_tau_direct(4096u, 65536u, IsaLevel::Avx2) == 8u);
static_assert(mode1_tau_direct(4096u, 1408u, IsaLevel::Ssse3) == 8u);
static_assert(mode1_tau_direct(4096u, 1408u, IsaLevel::Neon) == 8u);
static_assert(mode1_tau_direct(16384u, 1408u, IsaLevel::Avx2Gfni) == 32u);
static_assert(mode1_tau_direct(16384u, 65536u, IsaLevel::Avx512Gfni) == 16u);
static_assert(mode1_tau_residual(1024u, IsaLevel::Avx2Gfni) == 128u);
static_assert(mode1_tau_residual(1024u, IsaLevel::Avx512Gfni) == 128u);
static_assert(mode1_tau_residual(1024u, IsaLevel::Avx2) == 96u);
static_assert(mode1_tau_residual(1024u, IsaLevel::Avx512) == 96u);
static_assert(mode1_tau_residual(1024u, IsaLevel::Avx128) == 96u);
static_assert(mode1_tau_residual(1024u, IsaLevel::Ssse3) == 96u);
static_assert(mode1_tau_residual(1024u, IsaLevel::Neon) == 96u);
static_assert(mode1_tau_residual(4096u, IsaLevel::Avx2Gfni) == 256u);
static_assert(mode1_tau_residual(16384u, IsaLevel::Avx2Gfni) == 512u);

static_assert(choose_parallel_plan(64u, 1408u, 64u).mode == ParallelPartitionMode::Serial);
static_assert(choose_parallel_plan(4096u, 1408u, 64u).max_threads == 8u);
static_assert(choose_parallel_plan(4096u, 1408u, 64u).mode == ParallelPartitionMode::QuarterPlaneCosetBlock);
static_assert(choose_parallel_plan(16384u, 1408u, 64u).max_threads == 32u);
static_assert(choose_parallel_plan(65536u, 1408u, 32u).mode == ParallelPartitionMode::QuarterPlaneCosetBlock);
static_assert(choose_parallel_plan(65536u, 1408u, 32u).max_threads == 32u);
static_assert(choose_parallel_plan(65536u, 1408u, 32u).max_ccds == 4u);
static_assert(choose_parallel_plan(65536u, 1408u, 33u).max_ccds == 4u);
static_assert(choose_parallel_plan(65536u, 1408u, 16u).max_ccds == 2u);
static_assert(choose_parallel_plan(65536u, 1408u, 8u).max_ccds == 1u);
static_assert(choose_parallel_plan(4096u, 20480u, 40u).mode == ParallelPartitionMode::ColumnSlab256);
static_assert(choose_parallel_plan(4096u, 20480u, 40u).max_threads == 40u);
static_assert(choose_parallel_plan(4096u, 20480u, 40u).max_ccds == 5u);
static_assert(choose_parallel_plan(4096u, 20480u, 41u).mode == ParallelPartitionMode::ColumnSlab256);
static_assert(choose_parallel_plan(4096u, 20480u, 41u).max_threads == 40u);
static_assert(choose_parallel_plan(4096u, 20480u, 41u).max_ccds == 5u);
static_assert(choose_parallel_plan(4096u, 20480u, 64u).mode == ParallelPartitionMode::ColumnSlab256);
static_assert(choose_parallel_plan(4096u, 20480u, 64u).max_threads == 40u);
static_assert(choose_parallel_plan(4096u, 20480u, 64u).max_ccds == 5u);
static_assert(choose_parallel_plan(4096u, 65536u, 16u).max_ccds == 2u);
static_assert(choose_parallel_plan(4096u, 65536u, 64u).max_threads == 64u);
static_assert(choose_parallel_plan(4096u, 65536u, 64u).max_ccds == 8u);
static_assert(choose_parallel_plan(4096u, 65536u, 64u).mode == ParallelPartitionMode::ColumnSlab512);
static_assert(ccd_thread_cap(128u * 1024u, 64u, true) == 1u);
static_assert(ccd_thread_cap(6u * 1024u * 1024u, 64u, true) == 8u);
static_assert(ccd_thread_cap(64u * 1024u * 1024u, 64u, false) == 32u);
static_assert(ccd_thread_cap(64u * 1024u * 1024u, 64u, true) == 64u);

}  // namespace serval::thresholds
