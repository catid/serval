#pragma once

// Empirically calibrated dispatch thresholds for cheetah-rateless / serval,
// derived from bench/experiments/exp{1..6}_*.cpp on AMD Ryzen Threadripper 9980X
// (64 physical cores, 8 CCDs x 8 cores, 32 MiB L3/CCD, Zen 5, AVX2+GFNI & pure-AVX2).
//
// Zero external dependencies, C++20 constexpr, safe for -fno-exceptions -fno-rtti.

#include <bit>
#include <cstddef>
#include <cstdint>

namespace cheetah_thresholds {

enum class IsaKind : uint8_t {
    Scalar = 0,
    Avx2 = 1,
    Avx2Gfni = 2,
};

// ============================================================================
// 0. Cache-Conflict-Free Row Stride Rule (Discovered in Exp 2 & Exp 3)
// ============================================================================
// On Zen 5 (48 KiB 12-way L1d, 1 MiB 16-way L2), power-of-two row strides that
// are multiples of 1024 B (1 KB, 2 KB, 4 KB, 16 KB, 32 KB) suffer severe set-
// associativity thrashing across large N (up to 12x slowdown at N=65536, S=64KB).
// Padding by +64 B (1 cache line) whenever (stride & 1023) == 0 eliminates it.

inline constexpr size_t kCacheLineBytes = 64u;
inline constexpr size_t kAliasConflictModulus = 1024u;

constexpr size_t alias_free_row_stride(size_t plane_bytes, size_t min_align = 64u) noexcept {
    const size_t align = (min_align < kCacheLineBytes) ? kCacheLineBytes : min_align;
    size_t s = (plane_bytes == 0u) ? align : ((plane_bytes + align - 1u) & ~(align - 1u));
    if ((s & (kAliasConflictModulus - 1u)) == 0u) {
        s += kCacheLineBytes;
    }
    return s;
}

// ============================================================================
// 1. Mode 2 Parity Anchor Field & Chunk Ring Architecture (Exp 1 & Exp 5)
// ============================================================================

enum class Mode2AnchorField : uint8_t {
    GF16_KeyedBijection = 1,  // 2 quarter-planes, v_15 ^ V_15, 2048 V_4-cosets (DEFAULT)
    GF32_W24_KeyedBijection = 2,  // 4 quarter-planes, W_24 \ V_16 (optional <1e-6 +0 mode)
};

enum class Mode2ChunkPolicy : uint8_t {
    Flat256Ring = 0,       // 100% pure-GF(2^8) origin-translated IFFT_{V_8} (DEFAULT for W >= 512)
    SmallFlat64Ring = 1,   // For narrow windows W < 512
    BentleySaxeRamp = 2,   // Not recommended as default (slower throughput & worse p99/p99.9 jitter)
};

struct Mode2Thresholds {
    // Exp 1 verdict: GF(2^16) keyed bijection at B_p=16 stalls 2.11e-5 (+0), 0/2.7M (+1cov)
    // -> well below 0.1% gate. Mandatory keyed bijection avoids 0.39% random-hash cliff!
    Mode2AnchorField default_anchor_field = Mode2AnchorField::GF16_KeyedBijection;
    bool require_keyed_bijection = true;
    uint32_t parity_micro_coset_size = 16u;  // B_p = 16 (p = 4)
    uint32_t parity_micro_coset_log = 4u;

    // Exp 5 verdict: Flat G=256 beats Bentley-Saxe by +24%..+76% throughput and 1.5x..58x jitter
    uint32_t flat256_min_window = 512u;
    uint32_t default_chunk_size = 256u;  // 100% pure-GF(2^8) IFFT_{V_8}
};

inline constexpr Mode2Thresholds kMode2Thresholds{};

constexpr Mode2ChunkPolicy choose_mode2_chunk_policy(uint32_t window_w) noexcept {
    return (window_w >= kMode2Thresholds.flat256_min_window)
               ? Mode2ChunkPolicy::Flat256Ring
               : Mode2ChunkPolicy::SmallFlat64Ring;
}

// ============================================================================
// 2. Transform Family Selection: PhiLCH16/32 vs Conjugate-Orbit FAFFT (Exp 3)
// ============================================================================

struct TransformThresholds {
    // Exp 3 verdict: PhiLCH16/32 beats FAFFT by 1.54x-2.57x (Tier 2) and 3.4x-4.7x (Tier 3)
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
    // Exp 2 verdict (T = 8192, S = 1408 B & 64 KB, AVX2+GFNI & pure-AVX2):
    //   - popcount(K) == 2 (all K/T <= 0.75): Dyadic wins by 1.05x-1.56x (+2x-3x faster Emit256)
    //   - popcount(K) == 3: crossover at K/T ~ 0.62 (64 KB) / 0.68 (1408 B)
    //   - popcount(K) >= 4: Pruned-T wins unconditionally (1.22x-5.76x faster)
    uint32_t dyadic_max_popcount_always = 2u;
    uint32_t dyadic_max_popcount_large_s = 3u;
    uint32_t dyadic_pop3_max_fill_pct = 62u;   // K * 100 <= 62 * T
    size_t dyadic_pop3_min_packet_bytes = 16384u;
};

inline constexpr Mode1NonPow2Thresholds kMode1NonPow2Thresholds{};

constexpr bool use_dyadic_newton_block0(uint32_t K, uint32_t T, size_t packet_bytes) noexcept {
    if (K == 0u || K >= T || (K & (K - 1u)) == 0u) return false;
    const uint32_t pop = static_cast<uint32_t>(std::popcount(K));
    if (pop <= kMode1NonPow2Thresholds.dyadic_max_popcount_always) {
        return true;  // Strictly K/T <= 0.75 and popcount == 2 -> Dyadic wins across all (S, ISA)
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

enum class Mode1DecodeRegime : uint8_t {
    RegimeA_DirectCauchy = 0,       // e_0 <= tau_direct: 4-row tiled e_0 x K Cauchy matmul
    RegimeA_ForwardResidual = 1,    // tau_direct < e_0 <= tau_residual: IFFT_0 + pruned FFT + e_0^2 Cauchy
    RegimeB_SwapRatioFFT = 2,       // e_0 > tau_residual: full Swap-Ratio Coset-FFT (C_blk^{-2})
};

// Integer floor(sqrt(x)) constexpr helper for tau_residual ~ 4 * sqrt(K)
constexpr uint32_t isqrt_u32(uint32_t x) noexcept {
    uint32_t lo = 0u, hi = (x < 65535u) ? x : 65535u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
        if (mid * mid <= x) lo = mid;
        else hi = mid - 1u;
    }
    return lo;
}

// Exp 4 measured curve:
//   AVX2+GFNI:
//     K=1024  -> tau_direct=8,  tau_residual=128 (4*sqrt(1024)=128)
//     K=4096  -> tau_direct=16 (1408B) / 32 (64KB), tau_residual=256 (4*sqrt(4096)=256)
//     K=16384 -> tau_direct=32, tau_residual=512 (4*sqrt(16384)=512)
//   AVX2 (vpshufb):
//     K=1024  -> tau_direct=8,  tau_residual=96  (3*sqrt(1024)=96)
//     K=4096  -> tau_direct=8  (1408B) / 16 (64KB), tau_residual=256
//     K=16384 -> tau_direct=16 (1408B) / 32 (64KB), tau_residual=512
constexpr uint32_t mode1_tau_direct(uint32_t K, size_t packet_bytes, IsaKind isa) noexcept {
    const uint32_t log_k = (K <= 1u) ? 0u : static_cast<uint32_t>(31u - std::countl_zero(K));
    const bool large_s = (packet_bytes >= 16384u);
    if (isa == IsaKind::Avx2Gfni) {
        if (log_k <= 10u) return 8u;
        if (log_k <= 12u) return large_s ? 32u : 16u;
        return 32u;
    }
    // Pure AVX2 (vpshufb) & Scalar: matmul is slightly pricier per mul than FFT Fused R8/R4
    if (log_k <= 10u) return 8u;
    if (log_k <= 12u) return large_s ? 16u : 8u;
    return large_s ? 32u : 16u;
}

constexpr uint32_t mode1_tau_residual(uint32_t K, IsaKind isa) noexcept {
    // Exact empirical scaling law: tau_residual = 4 * sqrt(K) (3 * sqrt(K) for small K on AVX2),
    // clamped to [32, 1024] so e_0 x e_0 Cauchy matrix stays L2-friendly.
    const uint32_t sq = isqrt_u32(K);
    uint32_t tau = (isa == IsaKind::Avx2 && K <= 1024u) ? (3u * sq) : (4u * sq);
    if (tau < 32u) tau = 32u;
    if (tau > 1024u) tau = 1024u;
    return (tau < K) ? tau : K;
}

constexpr Mode1DecodeRegime choose_mode1_decode_regime(uint32_t K, uint32_t e0,
                                                       size_t packet_bytes, IsaKind isa) noexcept {
    if (e0 <= mode1_tau_direct(K, packet_bytes, isa)) {
        return Mode1DecodeRegime::RegimeA_DirectCauchy;
    }
    if (e0 <= mode1_tau_residual(K, isa)) {
        return Mode1DecodeRegime::RegimeA_ForwardResidual;
    }
    return Mode1DecodeRegime::RegimeB_SwapRatioFFT;
}

// ============================================================================
// 5. Threadripper 9980X (8-CCD / 64-Core) Parallel Partitioning Cliff (Exp 6)
// ============================================================================

enum class ParallelPartitionMode : uint8_t {
    Serial = 0,               // 1 core
    QuarterPlaneCosetBlock = 1,  // 2 half-planes x B_cosets (wins 2.3x-6.6x for MTU S <= 4 KB)
    ColumnSlab256 = 2,        // Zero-barrier 256B column slabs (wins 3.3x at S = 64 KB, 26.1 GB/s)
    ColumnSlab512 = 3,        // Zero-barrier 512B column slabs (best at 64T on huge S >= 64 KB)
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
    size_t min_bytes_for_parallel = 256u * 1024u;          // < 256 KiB -> stay 1T
    size_t min_bytes_to_span_2_ccds = 16u * 1024u * 1024u; // 5.77 MB peaks at 1 CCD (8T=26 GB/s) and regresses at 2+ CCDs!
    size_t min_bytes_to_span_4_ccds = 20u * 1024u * 1024u; // 23 MB & 33.6 MB scale cleanly to 2-4 CCDs (16-32T)
    size_t min_bytes_to_span_8_ccds = 48u * 1024u * 1024u; // >= 48 MB + zero-barrier Column-Slab -> 4-8 CCDs (32-64T)

    uint32_t coset_block_max_threads = 32u;  // Cap Coset-Block at 4 CCDs (32T) to prevent 8-CCD barrier convoying
    size_t preferred_slab_bytes = 256u;
};

inline constexpr CcdScalingThresholds kCcdThresholds{};

constexpr ParallelPlan choose_parallel_plan(uint32_t K, size_t packet_bytes,
                                            uint32_t available_phys_cores) noexcept {
    const uint64_t footprint = static_cast<uint64_t>(K) * static_cast<uint64_t>(packet_bytes);
    if (available_phys_cores <= 1u || footprint < kCcdThresholds.min_bytes_for_parallel) {
        return ParallelPlan{ParallelPartitionMode::Serial, 1u, 1u, 256u};
    }

    // Determine max CCDs & cores warranted by total byte footprint
    uint32_t max_ccds = 1u;
    if (footprint >= kCcdThresholds.min_bytes_to_span_8_ccds) {
        max_ccds = 8u;
    } else if (footprint >= kCcdThresholds.min_bytes_to_span_4_ccds) {
        max_ccds = 4u;
    } else if (footprint >= kCcdThresholds.min_bytes_to_span_2_ccds) {
        max_ccds = 2u;
    }
    uint32_t target_threads = max_ccds * kCcdThresholds.cores_per_ccd;
    if (target_threads > available_phys_cores) target_threads = available_phys_cores;

    // Count independent 256B column slabs across 2 Tier-2 half-planes (L_q = ceil(S/4))
    const size_t l_q = (packet_bytes + 3u) / 4u;
    const size_t slabs_256 = 2u * ((l_q + 255u) / 256u);
    const size_t slabs_512 = 2u * ((l_q + 511u) / 512u);

    // Prefer zero-barrier Column-Slab whenever it saturates target_threads!
    if (slabs_256 >= target_threads) {
        if (target_threads >= 64u && slabs_512 >= target_threads) {
            return ParallelPlan{ParallelPartitionMode::ColumnSlab512, target_threads, max_ccds, 512u};
        }
        return ParallelPlan{ParallelPartitionMode::ColumnSlab256, target_threads, max_ccds, 256u};
    }

    // Otherwise (MTU / small-S packets like S=1408B, 4096B): use Quarter-Plane x Coset-Block,
    // capped at <= 32T (4 CCDs) so multi-barrier sync never triggers 8-CCD convoying!
    if (target_threads > kCcdThresholds.coset_block_max_threads) {
        target_threads = kCcdThresholds.coset_block_max_threads;
        max_ccds = 4u;
    }
    return ParallelPlan{ParallelPartitionMode::QuarterPlaneCosetBlock, target_threads, max_ccds, 256u};
}

}  // namespace cheetah_thresholds
