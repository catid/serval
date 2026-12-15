// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Standalone Regression Suite for Mode 1 FountainDecoder Track T5 (Upgrades 1-4):
//   1. Exact FountainDecoder::required_workspace_bytes reductions (~1.11 GiB 1T / ~1.20 GiB 8T
//      at K=16384, S=65536 — down from 4.11/4.55 GiB in 625a433 and 8.05 GiB untiled),
//      monotonicity across max_threads, vertical Residual tiling (no delta_slab blowup),
//      SIZE_MAX - 63 strip-config overflow safety, and K=9, S=2^58 size_t-overflow guard.
//   2. Step 3 (C2) multi-tile bit-exactness across all 3 tiers (GF8/GF16/GF32), pure C2
//      and Hybrid B+C2 (verifying zero-local_G arena overlay), tile-boundary packet sizes,
//      exact 1T and multi-T workspaces, staged add_packet()+decode() and borrowed decode_block().
//   3. Differential ISA parity for multi-tile C2 across every host-supported ISA.
//   4. Explicit 2-block RegimeA_Residual peak-workspace verification under exact 0-slack
//      required_workspace_bytes across all 3 tiers, Path 3a & Path 3b, 1T & 4T.
//   5. All-regime exact-workspace sweep across K = 1..65537 and S = 1..65536.
//   6. Upgrade 4 (P0-1): K-slot physical payload pool vs separated logical repair retention,
//      dedup/counter/tier parity, late-source displacement, and repeated decode() stability.
//   7. Upgrade 3 (P0-2): Pre-mutation borrowed survivor-overlap preflight — arbitrary shifted
//      cross-row cycles ({A,B}->{B+1,A+1}), transactional rollback with untouched output canaries
//      on undersized custom workspace, monotonic directional memmove, exact permutation stripe
//      staging, and self-overlap memmove under 1T & 4T pools.
//   8. Upgrades 1 & 2 (P1-1, P1-2): Packet-Midpoint Shortened-Lagrange + Astra Root-Spectrum-
//      Bypass across pow2/odd/shortened K, GF8/GF16/GF32 up to coord 0xFFFFFFFF, 64 B ceiling-
//      strip 8T dispatch at S=1408/1409, 7-ISA parity, and tight-workspace Swap-Ratio fallback.
//   9. Upgrade 3 sublinear RAM proof: zero-copy disjoint decode_block() at K=4096, S=65536
//      (256 MiB block) succeeding inside 8-16 MiB (0.03x-0.06x block size) across B/Residual/C!
//  10. Wave B-2E (`R2-U4`): kDualGf16 L3 tile widening (w_slab=256 at K=16384 1T & K=4096 1T/8T,
//      w_slab=128 at K=16384 8T, unfused w_slab=64 at S=64B), 4-Boundary Fusion structural edge
//      cases (sub-64B & odd-S tail pad, shortened K base>=K, sparse <64-row pruned subblocks,
//      empty L_0 subblock B4 skip, num_sys==0 D=1..3, borrowed+staged, tight-WS fallback, 7-ISA
//      & 1T..8T ThreadPool parity).
//  11. Wave B-2E (`R2-U8`): choose_regime unary/binary pruned-node & Wave B-2C Midpoint cost
//      model sync across 50%/95%/99% scattered loss, 95% contiguous 1-block loss, non-pow2
//      num_sys==0 (100% loss), and explicit dense_block_min_packets overrides.
//  12. Wave B-3D: `FountainDecoder::decode_block_stateless` bit-exact & full-stats parity vs
//      member `decode_block()`, exact entry-mark `Workspace` rewind (non-64B prefix preservation,
//      zero bump leak across repeated loop reuse), error-path `*out_stats`/output atomicity across
//      all 6 error statuses, and 8-thread Clang TSan concurrent stress (1T & shared 4T ThreadPool).
//  13. Wave C-2 Phase 3A (`[M1-PGO-2]` & `[M1-PGO-3]`): R2-U4 B2/B3 mask-aware pruned upper
//      GF(2^8) IFFT (single-last-subblock `valid_count = last_live + 1`, `num_sys==0 && D==1`
//      `yp==nullptr`, Heavy 4K 30% trailing `192 B` slab & odd-S, 8-contig vs 8-alt structural
//      occupancy, multi-block `D >= 2`, and `M_top = 256` kernel boundary) + Tier-32 dual compact
//      subtree-occupancy input IFFT promotion (`1M`/`4B` diode `425/599` & `262/762`, `SCAT 128`,
//      `count == T`, `T == 1`) on `0xCC`-poisoned external arenas across all 7 host ISAs & MT.
//  14. Wave C-2.5 Phase 4C Track W-2 (`[W2-S0/S1/S2/S3/P1/P2/P3/MT]` + `P0-1/P0-3/P1-4`):
//      `K = 2048` 1,024-coset-exhaustion Bostan-LS fallback (`P0-1`), `S in {1,2,3,5,65}` `0xA5`-
//      poisoned Horizontal Joint L+R dual merge (`P0-3`), `U32` `[T, 2^32)` `S0_prep` + shortened
//      `eval_ghost`, `384/192/128/64` L3 tile-cap & tight-WS step-down, AUTO sparse thread policy
//      (`K=1024, S=64` 8T preserving `slabs==1, tasks==1`), and `0xA5` 7-ISA 1T / key-ISA 8T parity.
//  15. Wave C-4 Track C4-3A (`BUG-01`, `a63-2 P1-2`, `P1-3`, `§3.5`, `inv_L_deriv` & `estimate_midpoint_cost`):
//      (1) `BUG-01` P0 UAF & cross-decoder corruption witnesses (ASan+UBSan-verified: destroy `ws`
//          after `decode_block()` + `ws.reset()` + `b.reset()` reuse + move-semantics).
//      (2) `a63-2 P1-2` `mode1_tau_direct` large-`S` cap (`K=4096, S=65536, E=31` -> Residual) and
//          low-`NR` (`E=1`) + conflict-free L2 micro-panel (`E in {2,4,8,16}`) `RegimeA_Direct`
//          across all 3 tiers, `S in {16384,16385,65536,65537}`, borrowed/staged, 1T/4T, tight-WS,
//          and 7-ISA parity.
//      (3) `estimate_midpoint_cost` & `c2_direct_inv_l_deriv` shortcut (`num_dense==0` with Block-0
//          survivors `HorizonSparse`) + hybrid `num_dense>=1 + C2` across all 3 tiers & 7 ISAs.
//      (4) Tier-32 CCD-local collaborative 2D-blocked dense path (`try_tier32_collab_2d_dense`) across
//          `K in {32768, 50000, 65536, 131072}`, `D=1/D=2/num_sys==0`, odd/tail `S in {129,256,1408,1409}`,
//          borrowed+staged, tight-WS fallback, 1T/4T, and key-ISA parity.
//      (5) Midpoint Root-Spectrum Preservation (`K in {32, 1023, 1024, 1025, 2400, 4096}` covering
//          asymmetric `K=1025`, `need_upper_half==false` `K=2400`, dual-packed & single-tree,
//          1T/4T, and 7-ISA parity).
//  16. Wave C-4.5 Item #3.1 (`FountainDecoder::required_disjoint_decode_block_workspace_bytes`):
//      (1) Concrete RAM savings (`~109 MiB` vs `~1.11 GiB` at `K=16384, S=65536` — >1.00 GiB / >90%
//          saved; `K=4096, S=65536`; `K=1024, S=1408`), `max_threads=0`->`1` normalization,
//          monotonicity (`disjoint <= full`, `t1 <= t2`), and invalid/`size_t`-overflow guards.
//      (2) Exact-fit (`req`) across all 3 tiers (`Tier8`, `Tier16`, `Tier32`), all 6 regimes
//          (`ZeroLoss`, `RegimeA_Direct`, `RegimeA_Residual`, `RegimeB_Dense`, `RegimeBC_Hybrid`,
//          `RegimeC_Sparse` Swap-Ratio C2 & Midpoint), odd & 4B-aligned `S`, 1T & 4T, both
//          `decode_block_stateless()` and member `decode_block()`, plus real 256 MiB (`K=4096,
//          S=65536`) disjoint decode inside `disjoint_req`.
//      (3) All 64 entry alignment offsets (`ws.used() % 64 in [0..63]`) + all 64 misaligned
//          external base pointers (`raw + [0..63]`, exact `req` bytes) across all 3 tiers.
//      (4) Interleaved-bounding-box disjoint buffers (`[in_0, out_0, in_1, out_1, ...]`, forcing
//          `preflight_borrowed_survivors` `DstInterval[K] + uint32_t[K]` allocation inside
//          `disjoint_req`), nullable/in-place survivor outputs, and exact preflight-short boundary.
//      (5) `req - 1` & genuinely undersized tight boundaries across all 3 tiers, all regimes,
//          all 64 offsets, and interleaved bounding boxes (atomic rollback / zero corruption).
//  17. Pass-2 Surgical Closure (`#1783`: `a63-1 P1-1`, `a63-2 P1-02`, `a63-2 P2-01`):
//      (1) `a63-1 P1-1`: `thresholds::choose_parallel_plan` unconditional `max_ccds <= 4` on
//          `QuarterPlaneCosetBlock` + monotonic `max_ccds == ceil(max_threads / 8)` across
//          `available_phys_cores in [0..128]` and 6 representative `(K, S)` footprints.
//      (2) `a63-2 P1-02`: exact `(K=131072, S=384, e0=65536, D=1, 64T)` witness verifying
//          `try_tier32_collab_2d_dense` caps auto dispatch at `<= 32` workers (`zero_barrier_slabs=false`),
//          while explicit `cfg.max_parallel_threads = 64` still dispatches 64 cleanly.
//      (3) `a63-2 P2-01`: exact `(K=128, S=253, sparse_direct_max_count=94, e0=128, k_s=94)` Hybrid
//          B+C1 decode (1T & 4T, Tier16 & Tier32) + `sparse_direct_max_count = UINT32_MAX` no-overflow.
//  18. Wave D Track D-2 (`F1-A2` Radix-4 Spectral Supernodes, `F1-A1` Ragged Dyadic Top Partition,
//      `7.4a` `FountainDecoder::verify_extra_packet`, `7.5a` `FountainDecodePlan`):
//      (1) `F1-A2` + `F1-A1`: pow2 & non-pow2 `K` sweep (`17..60000`), `K` partition boundaries
//          (`T/2`, `T/2+1`, `7T/8`, `7T/8+1`), odd & 4B-aligned `S`, `0xA5`-poisoned exact disjoint
//          WS, tight custom WS fallback (`acc_out` & 2-way/C2 fallback), and 7-ISA + MT parity.
//      (2) `7.4a` (`verify_extra_packet`): 100% deterministic single-bit flip rejection across every
//          bit of every retained & extra packet, scale/tier/loss matrix (`K=1..16384`, `e0=0`, 50%,
//          `e0==K`, `e0==K==T`, Tier1->2/3 escalation, odd-`S` slack-byte ignore, `ConstByteSpan`),
//          arrival-order invariance (`#1901` P1-3 displaced surplus repair accepted vs resident
//          `DuplicatePacket`), full preflight precedence & aliasing matrix leaving `*out_consistent`
//          untouched, 7-ISA parity, and 8-thread concurrent `const` TSan stress.
//      (3) `7.5a` (`FountainDecodePlan`): all 8 `PlanScalarKind` paths (`ZeroLoss`, `DirectE1`,
//          `DirectGeneral`, `Residual`, `CompleteBlock`, `RaggedDyadic`, `Midpoint2Way`,
//          `SwapRatioBC` dense/C1/C2/multi-epoch) across Tiers 1-3, `stripe_scratch_bytes <=
//          required_stripe_scratch_bytes`, odd-`S` slack ignore, nullable/overlapping/cyclic
//          surviving outputs, move semantics, exact `#1901` R2 zero-heap scan precedence across
//          Path 0/1/2 (eviction, surplus ignore, late-source tier drop, `0`-byte WS precedence),
//          transactional `init()` rollback, full `decode_stripe()` error/aliasing atomicity,
//          cross-ISA `init()`/`decode_stripe()` 7-ISA parity, and 8-thread concurrent TSan stress.

#include "cheetah_rateless.hpp"
#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/fountain.hpp"
#include "cheetah_rateless/thread_pool.hpp"
#include "core/thresholds.hpp"
#include "kernels/kernels.hpp"
#include "poly/poly_trees.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace serval::detail {
void fountain_diag_set_enabled(bool enabled) noexcept;
void fountain_diag_reset() noexcept;
uint64_t fountain_diag_get(uint32_t id) noexcept;
void fountain_set_test_residual_step3_cap(size_t max_bytes) noexcept;
void fountain_set_test_cauchy_matmul_cap(size_t max_bytes) noexcept;
}  // namespace serval::detail

namespace {

constexpr uint32_t kDiagRegbFullFft = 1u;
constexpr uint32_t kDiagRegbCompact = 2u;
constexpr uint32_t kDiagRegbFullStride = 3u;
constexpr uint32_t kDiagRegbBlockWave = 6u;
constexpr uint32_t kDiagMidpointBypass = 7u;
constexpr uint32_t kDiagMidpointFallback = 8u;
constexpr uint32_t kDiagSwapRatioC2 = 9u;
constexpr uint32_t kDiagFusePureC2 = 10u;
constexpr uint32_t kDiagLastSparseSlabs = 11u;
constexpr uint32_t kDiagLastSparseFirstW = 12u;
constexpr uint32_t kDiagLastSparseLastW = 13u;
constexpr uint32_t kDiagPhysHeapBuild = 14u;
constexpr uint32_t kDiagMidpointParScalar = 15u;
constexpr uint32_t kDiagLastSparseTasks = 16u;
constexpr uint32_t kDiagRegbFused4B = 17u;
constexpr uint32_t kDiagLastCompactWSlab = 18u;
constexpr uint32_t kDiagLastCompactPlaneStagger = 19u;
constexpr uint32_t kDiagLastCompactChunks = 20u;
constexpr uint32_t kDiagFused4BUpperPruned = 21u;
constexpr uint32_t kDiagT32DualOccPruned = 22u;
constexpr uint32_t kDiagT32DualOccFull = 23u;
constexpr uint32_t kDiagLastBypassTileCap = 24u;
constexpr uint32_t kDiagLastBypassEffThreads = 25u;
constexpr uint32_t kDiagLastBypassDualPacked = 26u;
constexpr uint32_t kDiagDirectPacked = 27u;
constexpr uint32_t kDiagDirectPackedFallback = 28u;

struct ScopedFountainDiag {
    ScopedFountainDiag() noexcept {
        serval::detail::fountain_diag_reset();
        serval::detail::fountain_diag_set_enabled(true);
    }
    ~ScopedFountainDiag() noexcept {
        serval::detail::fountain_diag_set_enabled(false);
    }
    void reset() noexcept { serval::detail::fountain_diag_reset(); }
    [[nodiscard]] uint64_t get(uint32_t id) const noexcept {
        return serval::detail::fountain_diag_get(id);
    }
    ScopedFountainDiag(const ScopedFountainDiag&) = delete;
    ScopedFountainDiag& operator=(const ScopedFountainDiag&) = delete;
};

std::atomic<uint64_t> g_checks{0u};

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                 \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    uint8_t next_u8() noexcept { return static_cast<uint8_t>(next()); }
};

void fill_random_bytes(std::vector<uint8_t>& buf, SplitMix64& rng) {
    size_t i = 0u;
    while (i + 8u <= buf.size()) {
        const uint64_t v = rng.next();
        std::memcpy(buf.data() + i, &v, 8u);
        i += 8u;
    }
    while (i < buf.size()) {
        buf[i++] = rng.next_u8();
    }
}

struct ExactAlignedBuffer {
    void* ptr = nullptr;
    size_t bytes = 0u;

    explicit ExactAlignedBuffer(size_t n) noexcept : bytes(n) {
        if (n > 0u) {
            ptr = serval::aligned_alloc_bytes(n, serval::kWorkspaceAlignment);
        }
    }
    ~ExactAlignedBuffer() noexcept {
        if (ptr != nullptr) {
            serval::aligned_free_bytes(ptr);
        }
    }
    ExactAlignedBuffer(const ExactAlignedBuffer&) = delete;
    ExactAlignedBuffer& operator=(const ExactAlignedBuffer&) = delete;

    serval::Workspace workspace() noexcept {
        return serval::Workspace::from_external(ptr, bytes);
    }
};

struct BlockData {
    uint32_t K = 0u;
    size_t S = 0u;
    std::vector<uint8_t> storage;
    std::vector<const uint8_t*> ptrs;

    void init(uint32_t k, size_t s, uint64_t seed) {
        K = k;
        S = s;
        storage.resize(static_cast<size_t>(K) * S);
        SplitMix64 rng(seed);
        fill_random_bytes(storage, rng);
        ptrs.resize(K);
        for (uint32_t i = 0u; i < K; ++i) {
            ptrs[i] = storage.data() + static_cast<size_t>(i) * S;
        }
    }
};

struct EncodedPackets {
    std::vector<uint32_t> ids;
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<const uint8_t*> ptrs;
    std::vector<size_t> lens;
};

void encode_selected_packets(const BlockData& blk,
                             const std::vector<uint32_t>& surviving_sys,
                             const std::vector<uint32_t>& repair_indices,
                             EncodedPackets& out,
                             serval::ParallelForFn pfor = {}) {
    using serval::FountainConfig;
    using serval::FountainEncoder;
    using serval::Status;
    using serval::Workspace;

    const size_t enc_ws_bytes =
        FountainEncoder::required_workspace_bytes(blk.K, blk.S, FountainConfig{});
    REQUIRE(enc_ws_bytes > 0u);
    Workspace enc_ws(enc_ws_bytes);
    REQUIRE(enc_ws.capacity() >= enc_ws_bytes);

    FountainEncoder enc;
    REQUIRE(enc.reset(blk.K, blk.S, enc_ws) == Status::Ok);
    REQUIRE(enc.encode_block(blk.ptrs.data(), pfor) == Status::Ok);

    const size_t n_total = surviving_sys.size() + repair_indices.size();
    out.ids.clear();
    out.bufs.clear();
    out.ptrs.clear();
    out.lens.clear();
    out.ids.reserve(n_total);
    out.bufs.reserve(n_total);
    out.ptrs.reserve(n_total);
    out.lens.reserve(n_total);

    for (uint32_t sid : surviving_sys) {
        out.ids.push_back(sid);
        std::vector<uint8_t> pkt(blk.S);
        std::memcpy(pkt.data(), blk.ptrs[sid], blk.S);
        out.bufs.push_back(std::move(pkt));
        out.lens.push_back(blk.S);
    }

    if (!repair_indices.empty()) {
        const size_t emit_scr_bytes = FountainEncoder::required_emit_set_scratch_bytes(
            blk.K, blk.S, static_cast<uint32_t>(repair_indices.size()));
        Workspace emit_scr(std::max<size_t>(emit_scr_bytes,
                                            FountainEncoder::required_emit_scratch_bytes(blk.K, blk.S)));

        std::vector<uint8_t*> rep_dst(repair_indices.size());
        const size_t base_idx = out.bufs.size();
        for (size_t i = 0u; i < repair_indices.size(); ++i) {
            const uint32_t pid = blk.K + repair_indices[i];
            const size_t wlen = FountainEncoder::packet_wire_bytes(blk.S, blk.K, pid);
            REQUIRE(wlen > 0u);
            out.ids.push_back(pid);
            out.bufs.emplace_back(wlen, uint8_t{0u});
            out.lens.push_back(wlen);
        }
        for (size_t i = 0u; i < repair_indices.size(); ++i) {
            rep_dst[i] = out.bufs[base_idx + i].data();
        }
        REQUIRE(enc.emit_repair_set(repair_indices.data(),
                                    static_cast<uint32_t>(repair_indices.size()),
                                    rep_dst.data(), emit_scr, pfor) == Status::Ok);
    }

    for (const auto& b : out.bufs) {
        out.ptrs.push_back(b.data());
    }
}

void verify_decode_exact_ws(const BlockData& blk,
                            const EncodedPackets& pkts,
                            const serval::FountainConfig& cfg,
                            uint32_t ws_threads,
                            bool use_borrowed,
                            serval::ParallelForFn pfor,
                            serval::FountainDecodeRegime expected_regime,
                            bool check_regime,
                            uint32_t min_sparse_count = 0u) {
    using serval::FountainDecoder;
    using serval::Status;
    using serval::Workspace;

    const size_t req = FountainDecoder::required_workspace_bytes(blk.K, blk.S, cfg, ws_threads);
    REQUIRE(req > 0u);
    ExactAlignedBuffer exact_mem(req);
    REQUIRE(exact_mem.ptr != nullptr);
    Workspace dec_ws = exact_mem.workspace();
    REQUIRE(dec_ws.capacity() == req);

    // Canary-guarded output buffer (exact S bytes per packet + 16 B trailing canary).
    constexpr size_t kCanary = 16u;
    const size_t out_stride = blk.S + kCanary;
    std::vector<uint8_t> out_storage(static_cast<size_t>(blk.K) * out_stride, uint8_t{0xA5u});
    std::vector<uint8_t*> out_ptrs(blk.K);
    for (uint32_t i = 0u; i < blk.K; ++i) {
        out_ptrs[i] = out_storage.data() + static_cast<size_t>(i) * out_stride;
    }

    FountainDecoder dec;
    if (use_borrowed) {
        const Status st = dec.decode_block(blk.K, blk.S,
                                           pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                           static_cast<uint32_t>(pkts.ids.size()),
                                           out_ptrs.data(), dec_ws, pfor, cfg);
        REQUIRE(st == Status::Ok);
    } else {
        REQUIRE(dec.reset(blk.K, blk.S, dec_ws, cfg) == Status::Ok);
        for (size_t i = 0u; i < pkts.ids.size(); ++i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
        }
        REQUIRE(dec.can_decode());
        REQUIRE(dec.decode(out_ptrs.data(), pfor) == Status::Ok);
    }

    if (check_regime) {
        REQUIRE(dec.last_regime_used() == expected_regime);
    }
    if (min_sparse_count > 0u) {
        REQUIRE(dec.last_stats().sparse_repair_count >= min_sparse_count);
    }

    for (uint32_t i = 0u; i < blk.K; ++i) {
        REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], blk.S) == 0);
        for (size_t c = 0u; c < kCanary; ++c) {
            REQUIRE(out_ptrs[i][blk.S + c] == uint8_t{0xA5u});
        }
    }
}

void test_workspace_ram_reduction() {
    using serval::FountainConfig;
    using serval::FountainDecoder;
    using serval::Status;
    using serval::Workspace;

    std::printf("[1/14] Workspace RAM reduction, monotonicity & overflow guards...\n");

    const FountainConfig def_cfg{};

    // K=16384, S=65536 (1.000 GiB block):
    //   untiled = 8.045 GiB -> 625a433 = 4.108 GiB (1T) / 4.545 GiB (8T)
    //   -> Track T5 = ~1.110 GiB (1T) / ~1.199 GiB (8T) (-73% vs 625a433, -86% vs untiled!).
    // Guard >4 GiB assertions behind SIZE_MAX > UINT32_MAX so 32-bit targets compile cleanly with -Werror!
#if SIZE_MAX > UINT32_MAX
    {
        const uint64_t w_16k_64k_1t =
            static_cast<uint64_t>(FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 1u));
        const uint64_t w_16k_64k_4t =
            static_cast<uint64_t>(FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 4u));
        const uint64_t w_16k_64k_8t =
            static_cast<uint64_t>(FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 8u));
        const uint64_t w_16k_64k_16t =
            static_cast<uint64_t>(FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 16u));
        const uint64_t w_16k_64k_64t =
            static_cast<uint64_t>(FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 64u));
        const uint64_t w_16k_64k_128t =
            static_cast<uint64_t>(FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 128u));

        constexpr uint64_t kOldUntiled16k64k = 8638556864ull;
        constexpr uint64_t kOld625a433_1t = 4410695744ull;
        REQUIRE(w_16k_64k_1t > 1100000000ull);
        REQUIRE(w_16k_64k_1t < 1300000000ull);
        REQUIRE(kOldUntiled16k64k - w_16k_64k_1t >= 7300000000ull);  // >= 6.80 GiB vs untiled!
        REQUIRE(kOld625a433_1t - w_16k_64k_1t >= 3000000000ull);     // >= 2.79 GiB vs 625a433!
        REQUIRE(w_16k_64k_4t >= w_16k_64k_1t);
        REQUIRE(w_16k_64k_4t < 1300000000ull);
        REQUIRE(w_16k_64k_8t > w_16k_64k_4t);
        REQUIRE(w_16k_64k_8t < 1380000000ull);
        REQUIRE(w_16k_64k_8t < w_16k_64k_16t);
        REQUIRE(w_16k_64k_16t < w_16k_64k_64t);
        REQUIRE(w_16k_64k_64t <= w_16k_64k_128t);
    }
#else
    // On 32-bit targets, K=16384, S=65536 hits the 4 * T * 4 * simd_bytes == 2^32 untiled guard,
    // so required_workspace_bytes must reject it cleanly with 0u (while K=8193, S=65024 fits).
    {
        REQUIRE(FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 1u) == 0u);
    }
#endif

    // Regression T5-P1-3: nonzero cfg.max_parallel_threads caps planner thread sizing.
    {
        FountainConfig cfg_cap1{};
        cfg_cap1.max_parallel_threads = 1u;
        FountainConfig cfg_cap4{};
        cfg_cap4.max_parallel_threads = 4u;

        REQUIRE(FountainDecoder::required_workspace_bytes(8193u, 65024u, cfg_cap1, 128u) ==
                FountainDecoder::required_workspace_bytes(8193u, 65024u, def_cfg, 1u));
        REQUIRE(FountainDecoder::required_workspace_bytes(1024u, 1408u, cfg_cap1, 128u) ==
                FountainDecoder::required_workspace_bytes(1024u, 1408u, def_cfg, 1u));
        REQUIRE(FountainDecoder::required_workspace_bytes(1024u, 1408u, cfg_cap4, 128u) ==
                FountainDecoder::required_workspace_bytes(1024u, 1408u, def_cfg, 4u));
        REQUIRE(FountainDecoder::required_workspace_bytes(1024u, 1408u, cfg_cap4, 2u) ==
                FountainDecoder::required_workspace_bytes(1024u, 1408u, def_cfg, 2u));
#if SIZE_MAX > UINT32_MAX
        REQUIRE(FountainDecoder::required_workspace_bytes(16384u, 65536u, cfg_cap1, 128u) ==
                FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 1u));
#endif
    }

    // Regression W1-M1D-P1-1: K=8193, S=65024 fits cleanly in ~0.64 GiB 1T / ~0.72 GiB 8T!
    {
        const size_t w_8193_1t = FountainDecoder::required_workspace_bytes(8193u, 65024u, def_cfg, 1u);
        const size_t w_8193_4t = FountainDecoder::required_workspace_bytes(8193u, 65024u, def_cfg, 4u);
        const size_t w_8193_8t = FountainDecoder::required_workspace_bytes(8193u, 65024u, def_cfg, 8u);
        REQUIRE(w_8193_1t > 550000000u);
        REQUIRE(w_8193_1t < 750000000u);
        REQUIRE(w_8193_4t >= w_8193_1t);
        REQUIRE(w_8193_4t < 800000000u);
        REQUIRE(w_8193_8t > w_8193_4t);
        REQUIRE(w_8193_8t < 950000000u);
    }

    // Regression W1-M1D-P1-2 + Upgrade 3: vertically tiled Residual never allocates a full-width
    // delta_slab, so K=2, S=500,000,000 succeeds cleanly and residual_fastpath_max_erasures=0
    // matches def_cfg without inflating workspace.
    {
        FountainConfig cfg_res_zero{};
        cfg_res_zero.residual_fastpath_max_erasures = 0u;
        const size_t w_k2_big_def =
            FountainDecoder::required_workspace_bytes(2u, 500000000u, def_cfg, 1u);
        const size_t w_k2_big_off =
            FountainDecoder::required_workspace_bytes(2u, 500000000u, cfg_res_zero, 1u);
        REQUIRE(w_k2_big_def > 0u);
        REQUIRE(w_k2_big_def == w_k2_big_off);

        for (uint32_t k_chk : {1u, 2u, 3u, 7u, 8u, 9u, 10u}) {
            const size_t wd = FountainDecoder::required_workspace_bytes(k_chk, 65536u, def_cfg, 1u);
            const size_t wz = FountainDecoder::required_workspace_bytes(k_chk, 65536u, cfg_res_zero, 1u);
            REQUIRE(wd > 0u);
            REQUIRE(wd == wz);
        }
    }

    // Regression W1-M1D-P1-3: required_workspace_bytes must be monotonically non-decreasing in
    // max_threads even when cache-line slab division changes max_slab_width (including 64 B
    // Regime C ceiling strips at S=1408!).
    {
        FountainConfig cfg_m128{};
        cfg_m128.parallel_min_slab_bytes = 128u;
        size_t prev = 0u;
        for (uint32_t t = 1u; t <= 16u; ++t) {
            const size_t cur = FountainDecoder::required_workspace_bytes(128u, 3840u, cfg_m128, t);
            REQUIRE(cur > 0u);
            REQUIRE(cur >= prev);
            prev = cur;
        }
        REQUIRE(FountainDecoder::required_workspace_bytes(128u, 3840u, cfg_m128, 128u) >= prev);

        FountainConfig cfg_m64{};
        cfg_m64.parallel_min_slab_bytes = 64u;
        prev = 0u;
        for (uint32_t t = 1u; t <= 16u; ++t) {
            const size_t cur = FountainDecoder::required_workspace_bytes(16u, 1280u, cfg_m64, t);
            REQUIRE(cur > 0u);
            REQUIRE(cur >= prev);
            prev = cur;
        }
        REQUIRE(FountainDecoder::required_workspace_bytes(16u, 1280u, cfg_m64, 128u) >= prev);

        prev = 0u;
        for (uint32_t t = 1u; t <= 16u; ++t) {
            const size_t cur = FountainDecoder::required_workspace_bytes(16384u, 1408u, def_cfg, t);
            REQUIRE(cur > 0u);
            REQUIRE(cur >= prev);
            prev = cur;
        }
        REQUIRE(FountainDecoder::required_workspace_bytes(16384u, 1408u, def_cfg, 128u) >= prev);
    }

    // K=16384, S=1408: 625a433 was 199.6 MB (190.4 MiB) -> Track T5 is ~139.4 MB 1T / ~189.4 MB 8T!
    const size_t w_16k_1408_1t = FountainDecoder::required_workspace_bytes(16384u, 1408u, def_cfg, 1u);
    const size_t w_16k_1408_8t = FountainDecoder::required_workspace_bytes(16384u, 1408u, def_cfg, 8u);
    REQUIRE(w_16k_1408_1t > 100000000u);
    REQUIRE(w_16k_1408_1t < 155000000u);
    REQUIRE(w_16k_1408_8t > w_16k_1408_1t);
    REQUIRE(w_16k_1408_8t < 198000000u);

    // K=4096, S=65536: 625a433 was 1.103 GB -> Track T5 is ~298 MB (-73%)!
    const size_t w_4k_64k = FountainDecoder::required_workspace_bytes(4096u, 65536u, def_cfg, 1u);
    REQUIRE(w_4k_64k > 270000000u);
    REQUIRE(w_4k_64k < 320000000u);

    // K=1024, S=65536: 625a433 was 278.8 MB -> Track T5 is ~75.0 MB (-73%)!
    const size_t w_1k_64k = FountainDecoder::required_workspace_bytes(1024u, 65536u, def_cfg, 1u);
    REQUIRE(w_1k_64k > 68000000u);
    REQUIRE(w_1k_64k < 85000000u);

    // K=1024, S=1408: 625a433 was 12.97 MB -> Track T5 is ~9.22 MB (-29%)!
    const size_t w_1k_1408 = FountainDecoder::required_workspace_bytes(1024u, 1408u, def_cfg, 1u);
    REQUIRE(w_1k_1408 > 6000000u);
    REQUIRE(w_1k_1408 < 11000000u);

    // K=256, S=65536 and K=64, S=65536: ~1.15x block size!
    const size_t w_256_64k = FountainDecoder::required_workspace_bytes(256u, 65536u, def_cfg, 1u);
    const size_t w_64_64k = FountainDecoder::required_workspace_bytes(64u, 65536u, def_cfg, 1u);
    REQUIRE(w_256_64k < 25000000u);
    REQUIRE(w_64_64k < 8000000u);

    // Upgrade 3 vertical Residual tiling: explicit large residual_fastpath_max_erasures=512 at
    // K=1024, S=65536 stays bounded (< 85 MB, zero full-width delta_slab blowup!).
    FountainConfig cfg_res_off{};
    cfg_res_off.residual_fastpath_max_erasures = 0u;
    FountainConfig cfg_res_big{};
    cfg_res_big.direct_cauchy_max_erasures = 0u;
    cfg_res_big.residual_fastpath_max_erasures = 512u;
    const size_t w_1k_off = FountainDecoder::required_workspace_bytes(1024u, 65536u, cfg_res_off, 1u);
    const size_t w_1k_big = FountainDecoder::required_workspace_bytes(1024u, 65536u, cfg_res_big, 1u);
    REQUIRE(w_1k_off == w_1k_64k);
    REQUIRE(w_1k_big == w_1k_64k);
    REQUIRE(w_1k_big < 85000000u);

    // Upgrade 1 (P1-2): explicit parallel_min_slab_bytes = SIZE_MAX - 63 is valid & overflow-safe,
    // collapsing strip count cleanly to 1 (no wraparound in ceil_div_size!).
    {
        FountainConfig cfg_huge_slab{};
        cfg_huge_slab.parallel_min_slab_bytes = std::numeric_limits<size_t>::max() - size_t{63u};
        const size_t w_huge_1t =
            FountainDecoder::required_workspace_bytes(1024u, 1408u, cfg_huge_slab, 1u);
        const size_t w_huge_8t =
            FountainDecoder::required_workspace_bytes(1024u, 1408u, cfg_huge_slab, 8u);
        REQUIRE(w_huge_1t > 0u);
        REQUIRE(w_huge_8t == w_huge_1t);

        FountainConfig cfg_ovf_slab{};
        cfg_ovf_slab.parallel_min_slab_bytes = std::numeric_limits<size_t>::max();
        REQUIRE(FountainDecoder::required_workspace_bytes(1024u, 1408u, cfg_ovf_slab, 1u) == 0u);
    }

    // Preserve #74 1T vs 4T separation and braced-init overload resolution at K=256, S=4096.
    const size_t req_1t = FountainDecoder::required_workspace_bytes(256u, 4096u, 1u);
    const size_t req_4t = FountainDecoder::required_workspace_bytes(256u, 4096u, 4u);
    REQUIRE(req_4t > req_1t);
    REQUIRE(FountainDecoder::required_workspace_bytes(256u, 4096u, {4u}) == req_1t);
    REQUIRE(FountainDecoder::required_workspace_bytes(256u, 4096u, {4u}) != req_4t);

    // Preserve K=9 untiled size_t overflow guard across ALL thread counts (1T..128T & UINT32_MAX):
    // S = 2^58 on 64-bit (4 * 16 * 4 * 2^56 == 2^64) and S = 2^26 on 32-bit (== 2^32).
    {
#if SIZE_MAX > UINT32_MAX
        const size_t huge_s = size_t{1u} << 58u;
#else
        const size_t huge_s = size_t{1u} << 26u;
#endif
        const uint32_t thread_counts[] = {
            0u, 1u, 2u, 3u, 4u, 8u, 16u, 32u, 64u, 128u, std::numeric_limits<uint32_t>::max(),
        };
        for (uint32_t tc : thread_counts) {
            REQUIRE(FountainDecoder::required_workspace_bytes(9u, huge_s, def_cfg, tc) == 0u);
            REQUIRE(FountainDecoder::required_workspace_bytes(9u, huge_s, tc) == 0u);
        }
        Workspace small_ws(4096u);
        FountainDecoder dec;
        REQUIRE(dec.reset(9u, huge_s, small_ws, def_cfg) == Status::InvalidSize);
    }

    // Small K=1, K=2 with S=65536 reset cleanly at exact required_workspace_bytes.
    for (uint32_t k_small : {1u, 2u, 3u}) {
        const size_t req = FountainDecoder::required_workspace_bytes(k_small, 65536u, def_cfg, 1u);
        REQUIRE(req > 0u);
        ExactAlignedBuffer mem(req);
        REQUIRE(mem.ptr != nullptr);
        Workspace ws = mem.workspace();
        FountainDecoder dec;
        REQUIRE(dec.reset(k_small, 65536u, ws, def_cfg) == Status::Ok);
    }

    // Misaligned external workspace sweep (offsets 0..63 on req + 63 backing) for both
    // stateful reset()+add_packet()+decode() and borrowed decode_block()!
    {
        const uint32_t K = 64u;
        const size_t S = 1409u;
        BlockData blk;
        blk.init(K, S, 0xA1160064ull);
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = 20u; i < K; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 20u; ++j) reps.push_back(j * 3u);
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts);

        const size_t req = FountainDecoder::required_workspace_bytes(K, S, def_cfg, 1u);
        REQUIRE(req > 0u);
        ExactAlignedBuffer backing(req + size_t{63u});
        REQUIRE(backing.ptr != nullptr);
        auto* const base = static_cast<uint8_t*>(backing.ptr);
        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0u);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;

        for (size_t off = 0u; off < 64u; ++off) {
            // Stateful at exact misaligned external slice [base + off, base + off + req).
            {
                std::memset(out_buf.data(), 0x5Au, out_buf.size());
                Workspace ws = Workspace::from_external(base + off, req);
                FountainDecoder dec;
                REQUIRE(dec.reset(K, S, ws, def_cfg) == Status::Ok);
                for (size_t i = 0u; i < pkts.ids.size(); ++i) {
                    REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
                }
                REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
                REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
            }
            // Borrowed decode_block() at exact misaligned external slice.
            {
                std::memset(out_buf.data(), 0xA5u, out_buf.size());
                Workspace ws = Workspace::from_external(base + off, req);
                FountainDecoder dec;
                REQUIRE(dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                         static_cast<uint32_t>(pkts.ids.size()), out_ptrs.data(),
                                         ws, {}, def_cfg) == Status::Ok);
                REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
            }
        }
    }
}

void test_c2_tiled_exactness() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::ThreadPool;

    std::printf("[2/14] Step 3 (C2) multi-tile bit-exactness across tiers, S boundaries & threads...\n");

    ThreadPool pool4(4u);
    ThreadPool pool8(8u);

    // Force C2 subproduct-tree payload merge even at moderate e0.
    FountainConfig cfg_pure_c2{};
    cfg_pure_c2.direct_cauchy_max_erasures = 0u;
    cfg_pure_c2.residual_fastpath_max_erasures = 0u;
    cfg_pure_c2.dense_block_min_packets = 100000u;  // force all repairs into sparse C2
    cfg_pure_c2.sparse_direct_max_count = 4u;

    FountainConfig cfg_hybrid_c2{};
    cfg_hybrid_c2.direct_cauchy_max_erasures = 0u;
    cfg_hybrid_c2.residual_fastpath_max_erasures = 0u;
    cfg_hybrid_c2.dense_block_min_packets = 12u;
    cfg_hybrid_c2.sparse_direct_max_count = 4u;

    // Every tile boundary around 256 B quarter-plane (S = 1024 B = 1 tile, S = 1025 B = 2 tiles!).
    const size_t tile_sizes[] = {
        1u, 3u, 13u, 255u, 256u, 257u, 513u, 1024u, 1025u, 1408u, 2048u, 2049u, 4097u, 8192u, 65536u,
    };

    // (a) Tier 1 (GF8): K=64, T=64, e0=40 repairs in [64..255], pure C2 (num_sys=24 > 0).
    for (size_t s : {1u, 13u, 257u, 1024u, 1025u, 1408u, 4097u, 65536u}) {
        BlockData blk;
        blk.init(64u, s, 0x1100ull ^ s);
        std::vector<uint32_t> sys;
        for (uint32_t i = 0u; i < 24u; ++i) {
            sys.push_back(i * 2u);
        }
        std::vector<uint32_t> reps;
        for (uint32_t i = 0u; i < 40u; ++i) {
            reps.push_back(i * 4u + (i % 3u));  // coord = 64 + rep <= 223 < 256 (Tier 1!)
        }
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts);
        verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 1u, false, {},
                               FountainDecodeRegime::RegimeC_Sparse, true, 40u);
        verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 1u, true, pool4.parallel_for_fn(),
                               FountainDecodeRegime::RegimeC_Sparse, true, 40u);
        if (s >= 1408u) {
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 4u, false, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 40u);
        }
    }

    // (b) Tier 2 (GF16): K=128, T=128 — BOTH partial loss (num_sys=68, !fuse_pure_c2)
    //     AND 100% systematic loss (num_sys=0, fuse_pure_c2=true) across ALL tile_sizes!
    for (size_t s : tile_sizes) {
        BlockData blk;
        blk.init(128u, s, 0x2200ull ^ s);

        // Partial loss: 60 scattered 1-per-block repairs in GF16 range [256..65535].
        {
            std::vector<uint32_t> sys;
            for (uint32_t i = 0u; i < 68u; ++i) {
                sys.push_back(i);
            }
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < 60u; ++j) {
                reps.push_back(128u + j * 257u);  // distinct blocks, max coord < 20000 (Tier 2!)
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 1u, false, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 60u);
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 1u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 60u);
            if (s == 65536u) {
                verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 4u, false, pool8.parallel_for_fn(),
                                       FountainDecodeRegime::RegimeC_Sparse, true, 60u);
            }
        }

        // 100% loss at K=128 (enters Midpoint Root-Spectrum-Bypass) on key boundary sizes.
        if (s == 1u || s == 1025u || s == 1408u || s == 4097u || s == 65536u) {
            std::vector<uint32_t> sys;
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < 128u; ++j) {
                reps.push_back(128u + j * 131u);  // 1-per-block in GF16
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            ScopedFountainDiag diag;
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 1u, false, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 128u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            diag.reset();
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 4u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 128u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
        }
    }

    // (b2) Regression T5-P1-8: Genuine Swap-Ratio fuse_pure_c2 == true (num_sys == 0, K=16 < 32 so
    //      Midpoint gate does not intercept) across ALL 3 tiers (GF8, GF16, GF32) & tile boundaries!
    for (size_t s : {size_t{1u}, size_t{1025u}, size_t{1408u}, size_t{4097u}}) {
        BlockData blk16;
        blk16.init(16u, s, 0x22F0ull ^ s);
        struct TierRepSpec {
            uint32_t start;
            uint32_t step;
        };
        const TierRepSpec tier_specs[] = {
            {0u, 15u},      // Tier 1 (GF8):  max coord = 16 + 15*15 = 241 < 256
            {100u, 257u},   // Tier 2 (GF16): max coord = 16 + 100 + 15*257 = 3,971 < 65,536
            {70000u, 257u}, // Tier 3 (GF32): min coord = 70,016 >= 65,536
        };
        for (const TierRepSpec& spec : tier_specs) {
            std::vector<uint32_t> reps16;
            for (uint32_t j = 0u; j < 16u; ++j) {
                reps16.push_back(spec.start + j * spec.step);
            }
            EncodedPackets pkts16;
            encode_selected_packets(blk16, {}, reps16, pkts16);
            ScopedFountainDiag diag;
            verify_decode_exact_ws(blk16, pkts16, cfg_pure_c2, 1u, false, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 16u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 0u);
            REQUIRE(diag.get(kDiagSwapRatioC2) == 1u);
            REQUIRE(diag.get(kDiagFusePureC2) == 1u);
            diag.reset();
            verify_decode_exact_ws(blk16, pkts16, cfg_pure_c2, 4u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 16u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 0u);
            REQUIRE(diag.get(kDiagSwapRatioC2) == 1u);
            REQUIRE(diag.get(kDiagFusePureC2) == 1u);
        }
    }

    // (c) Tier 3 (GF32): K=128, high coords >= 65536 up to packet_id > 5,000,000!
    //     Tests BOTH Pure C2 AND Hybrid B+C2 (1 dense block + 40 sparse repairs -> has_poly_term=true).
    for (size_t s : {1u, 13u, 257u, 1024u, 1025u, 1408u, 2049u, 4097u, 65536u}) {
        BlockData blk;
        blk.init(128u, s, 0x3300ull ^ s);

        // Pure C2 in Tier 3 (horizon > 5,000,000).
        {
            std::vector<uint32_t> sys;
            for (uint32_t i = 0u; i < 80u; ++i) {
                sys.push_back(i);
            }
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < 48u; ++j) {
                reps.push_back(70000u + j * 105003u);  // up to ~5,005,000!
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 1u, false, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 48u);
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 1u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 48u);
            if (s == 65536u) {
                verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 8u, false, pool8.parallel_for_fn(),
                                       FountainDecodeRegime::RegimeC_Sparse, true, 48u);
            }
        }

        // Hybrid B+C2 in Tier 3 (24 dense repairs in block 513 + 36 sparse scattered repairs).
        {
            std::vector<uint32_t> sys;
            for (uint32_t i = 0u; i < 68u; ++i) {
                sys.push_back(i);
            }
            std::vector<uint32_t> reps;
            // Dense block: blk = 513 -> coord in [65664..65791] -> repair_idx = coord - 128.
            for (uint32_t j = 0u; j < 24u; ++j) {
                reps.push_back(513u * 128u - 128u + j * 3u);
            }
            // 36 sparse repairs, 1 per distant block -> C2 with has_poly_term = true!
            for (uint32_t j = 0u; j < 36u; ++j) {
                reps.push_back(80000u + j * 1511u);
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            verify_decode_exact_ws(blk, pkts, cfg_hybrid_c2, 1u, false, {},
                                   FountainDecodeRegime::RegimeBC_Hybrid, true, 36u);
            verify_decode_exact_ws(blk, pkts, cfg_hybrid_c2, 4u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeBC_Hybrid, true, 36u);
        }
    }
}

void test_c2_isa_parity() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::IsaLevel;
    using serval::ScopedIsaOverride;

    std::printf("[3/14] Differential ISA parity for multi-tile C2 (S > 1024)...\n");

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };

    FountainConfig cfg_c2{};
    cfg_c2.direct_cauchy_max_erasures = 0u;
    cfg_c2.residual_fastpath_max_erasures = 0u;
    cfg_c2.dense_block_min_packets = 100000u;
    cfg_c2.sparse_direct_max_count = 4u;

    FountainConfig cfg_hyb{};
    cfg_hyb.direct_cauchy_max_erasures = 0u;
    cfg_hyb.residual_fastpath_max_erasures = 0u;
    cfg_hyb.dense_block_min_packets = 10u;
    cfg_hyb.sparse_direct_max_count = 4u;

    // Pre-encode one Tier 1, one Tier 2, and one Tier 3 Hybrid fixture per S.
    for (size_t s : {1025u, 1408u, 4097u, 65536u}) {
        // Tier 1 (GF8)
        BlockData b8;
        b8.init(64u, s, 0x4100ull ^ s);
        std::vector<uint32_t> sys8, rep8;
        for (uint32_t i = 0u; i < 24u; ++i) sys8.push_back(i);
        for (uint32_t i = 0u; i < 40u; ++i) rep8.push_back(i * 4u);
        EncodedPackets p8;
        encode_selected_packets(b8, sys8, rep8, p8);

        // Tier 2 (GF16)
        BlockData b16;
        b16.init(128u, s, 0x4200ull ^ s);
        std::vector<uint32_t> sys16, rep16;
        for (uint32_t i = 0u; i < 80u; ++i) sys16.push_back(i);
        for (uint32_t i = 0u; i < 48u; ++i) rep16.push_back(200u + i * 259u);
        EncodedPackets p16;
        encode_selected_packets(b16, sys16, rep16, p16);

        // Tier 3 (GF32) Hybrid B+C2
        BlockData b32;
        b32.init(128u, s, 0x4300ull ^ s);
        std::vector<uint32_t> sys32, rep32;
        for (uint32_t i = 0u; i < 72u; ++i) sys32.push_back(i);
        for (uint32_t i = 0u; i < 20u; ++i) rep32.push_back(512u * 128u + i * 2u);
        for (uint32_t i = 0u; i < 36u; ++i) rep32.push_back(90000u + i * 1027u);
        EncodedPackets p32;
        encode_selected_packets(b32, sys32, rep32, p32);

        uint32_t expected_supported = 0u;
        for (IsaLevel isa : all_isas) {
            if (serval::isa_supported(isa)) {
                ++expected_supported;
            }
        }
        REQUIRE(expected_supported >= 1u);

        uint32_t tested_isas = 0u;
        for (IsaLevel isa : all_isas) {
            if (!serval::isa_supported(isa)) {
                continue;
            }
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            REQUIRE(serval::active_isa() == isa);
            REQUIRE(serval::get_kernels().isa == isa);
            ++tested_isas;

            verify_decode_exact_ws(b8, p8, cfg_c2, 1u, false, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 40u);
            verify_decode_exact_ws(b16, p16, cfg_c2, 1u, true, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 48u);
            verify_decode_exact_ws(b32, p32, cfg_hyb, 1u, false, {},
                                   FountainDecodeRegime::RegimeBC_Hybrid, true, 36u);
        }
        REQUIRE(tested_isas == expected_supported);
        REQUIRE(!serval::has_forced_isa());
        REQUIRE(serval::get_kernels().isa == serval::active_isa());
    }
}

void test_2block_residual_tight_workspace() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::ThreadPool;

    std::printf("[4/14] Explicit 2-block RegimeA_Residual tight-workspace stress...\n");

    ThreadPool pool4(4u);

    auto run_2block_res = [&](uint32_t K, uint32_t e0, size_t S,
                              uint32_t blk1_off, uint32_t blk2_off,
                              const FountainConfig& cfg,
                              uint64_t seed) {
        REQUIRE(e0 >= 2u && e0 <= K);
        const uint32_t T = serval::next_pow2(K);
        BlockData blk;
        blk.init(K, S, seed);

        std::vector<uint32_t> sys;
        for (uint32_t i = e0; i < K; ++i) {
            sys.push_back(i);
        }
        const uint32_t c1 = e0 / 2u;
        const uint32_t c2 = e0 - c1;
        std::vector<uint32_t> reps;
        reps.reserve(e0);
        // blk1_off >= 1, blk2_off > blk1_off: repair_idx = blk * T - T + local_idx.
        for (uint32_t j = 0u; j < c1; ++j) {
            reps.push_back((blk1_off - 1u) * T + j);
        }
        for (uint32_t j = 0u; j < c2; ++j) {
            reps.push_back((blk2_off - 1u) * T + j);
        }

        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts);

        // Staged 1T exact workspace + Borrowed 4T-pool on 1T exact workspace + Staged 4T exact ws!
        verify_decode_exact_ws(blk, pkts, cfg, 1u, false, {},
                               FountainDecodeRegime::RegimeA_Residual, true);
        verify_decode_exact_ws(blk, pkts, cfg, 1u, true, pool4.parallel_for_fn(),
                               FountainDecodeRegime::RegimeA_Residual, true);
        verify_decode_exact_ws(blk, pkts, cfg, 4u, false, pool4.parallel_for_fn(),
                               FountainDecodeRegime::RegimeA_Residual, true);
    };

    // (a) Small K=3, e0=2, S=65536 (explicit residual=2 -> delta_slab > tiled sp_merge!)
    {
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 2u;
        run_2block_res(3u, 2u, 65536u, 1u, 2u, cfg, 0x5001ull);
        run_2block_res(3u, 2u, 65537u, 1u, 100u, cfg, 0x5002ull);  // odd S + Tier 2
    }

    // (b) K=40, e0=40 (num_sys==0, 2-block) AND K=40, e0=39 (num_sys==1, 2-block) at S=1409 & 65536.
    {
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 64u;
        run_2block_res(40u, 40u, 1409u, 1u, 2u, cfg, 0x5010ull);
        run_2block_res(40u, 40u, 65536u, 1u, 2u, cfg, 0x5011ull);
        run_2block_res(40u, 39u, 1409u, 1u, 2u, cfg, 0x5012ull);
        run_2block_res(40u, 39u, 65536u, 1u, 2u, cfg, 0x5013ull);
        run_2block_res(40u, 39u, 65536u, 1025u, 1026u, cfg, 0x5014ull);  // Tier 3!
    }

    // (c) K=64, e0=32, S=65536 with DEFAULT kAutoThreshold (delta_slab=2.01 MiB >> sp_merge=278 KiB!).
    {
        FountainConfig cfg{};  // kAutoThreshold!
        run_2block_res(64u, 24u, 65536u, 1u, 2u, cfg, 0x5020ull);     // Tier 1 (GF8)
        run_2block_res(64u, 24u, 65536u, 10u, 11u, cfg, 0x5021ull);   // Tier 2 (GF16)
        run_2block_res(64u, 24u, 65536u, 1030u, 1031u, cfg, 0x5022ull);  // Tier 3 (GF32)
    }

    // (d) K=256, S=65536: auto (e0=48) AND large explicit residual_fastpath_max_erasures=256 (e0=200)!
    {
        FountainConfig cfg_auto{};
        run_2block_res(256u, 48u, 65536u, 1u, 2u, cfg_auto, 0x5030ull);
        run_2block_res(256u, 48u, 65536u, 300u, 301u, cfg_auto, 0x5031ull);

        FountainConfig cfg_big{};
        cfg_big.direct_cauchy_max_erasures = 0u;
        cfg_big.residual_fastpath_max_erasures = 500u;  // > K, must clamp to K - 1!
        run_2block_res(256u, 200u, 65536u, 1u, 2u, cfg_big, 0x5032ull);
        run_2block_res(256u, 200u, 65536u, 300u, 301u, cfg_big, 0x5033ull);  // Tier 3
    }

    // (e) K=1024, S=65536 & odd S=4097:
    //     - auto kAutoThreshold (e0=96 works on ALL ISAs including non-GFNI SIMD where tau=3*32=96!)
    //     - explicit residual=300 (e0=280 > 256 -> forces Path 3b CauchyBurstWeights + delta_slab!)
    {
        FountainConfig cfg_auto{};
        run_2block_res(1024u, 96u, 4097u, 1u, 2u, cfg_auto, 0x5040ull);
        run_2block_res(1024u, 96u, 65536u, 1u, 2u, cfg_auto, 0x5041ull);
        run_2block_res(1024u, 96u, 65536u, 70u, 71u, cfg_auto, 0x5042ull);  // Tier 3!

        FountainConfig cfg_300{};
        cfg_300.direct_cauchy_max_erasures = 0u;
        cfg_300.residual_fastpath_max_erasures = 300u;
        run_2block_res(1024u, 280u, 65536u, 1u, 2u, cfg_300, 0x5043ull);      // Tier 2, Path 3b
        run_2block_res(1024u, 280u, 65536u, 70u, 71u, cfg_300, 0x5044ull);    // Tier 3, Path 3b
    }

    // (f) Regression T5-P1-6: Tight custom workspace fallback starvation checks in Odd Direct
    //     and Residual Path B (verifying Scope rewind of mat_rm + aligned ptr-table accounting
    //     + strict capacity monotonicity with zero starvation holes!).
    {
        using serval::FountainDecoder;
        using serval::Status;
        using serval::Workspace;

        struct ScopedTestCaps {
            ScopedTestCaps(size_t res_cap, size_t cauchy_cap) noexcept {
                serval::detail::fountain_set_test_residual_step3_cap(res_cap);
                serval::detail::fountain_set_test_cauchy_matmul_cap(cauchy_cap);
            }
            ~ScopedTestCaps() noexcept {
                serval::detail::fountain_set_test_residual_step3_cap(0u);
                serval::detail::fountain_set_test_cauchy_matmul_cap(0u);
            }
            ScopedTestCaps(const ScopedTestCaps&) = delete;
            ScopedTestCaps& operator=(const ScopedTestCaps&) = delete;
        };

        // (f1) Odd Direct Tier32, K=32, e0=8, S=5: sweep [8 KiB, 24 KiB] in 256 B steps
        //      covering Astra's exact 12,288 B post-metadata witness; once fallback succeeds,
        //      every larger workspace MUST stay Status::Ok (zero mat_rm leak hole!).
        {
            const uint32_t K = 32u;
            const uint32_t e0 = 8u;
            const size_t S = 5u;
            BlockData blk;
            blk.init(K, S, 0x51600001ull);
            std::vector<uint32_t> sys, reps;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 3u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0xA5u);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;

            bool first_ok_seen = false;
            size_t first_ok_cap = 0u;
            for (size_t cap = 8192u; cap <= 24576u; cap += 256u) {
                std::memset(out_buf.data(), 0xA5u, out_buf.size());
                ExactAlignedBuffer mem(cap);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                const Status st = dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(),
                                                   pkts.lens.data(),
                                                   static_cast<uint32_t>(pkts.ids.size()),
                                                   out_ptrs.data(), ws, {}, FountainConfig{});
                if (first_ok_seen) {
                    REQUIRE(st == Status::Ok);
                    REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Direct);
                    REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
                } else if (st == Status::Ok) {
                    first_ok_seen = true;
                    first_ok_cap = cap;
                    REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Direct);
                    REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
                } else {
                    REQUIRE(st == Status::WorkspaceTooSmall);
                }
            }
            REQUIRE(first_ok_seen);
            // Regression T5R2-P1-5: strict ceiling where ONLY rewound fallback fits (16,128 B
            // is full-matrix on LP64, so <= 15,360 B LP64 / <= 14,336 B ILP32 proves mat_rm rewound!).
#if SIZE_MAX > UINT32_MAX
            REQUIRE(first_ok_cap <= 15360u);
#else
            REQUIRE(first_ok_cap <= 14336u);
#endif
        }

        // (f2) Odd Direct Tier16, K=256, e0=8, S=1409 with Cauchy cap=128: forces Odd Direct
        //      fallback and verifies 8 aligned ptr tables (8,448 B) shrink strip 256 B -> 128 B
        //      with zero non-monotonic starvation hole around 274,432 B post-metadata!
        {
            const uint32_t K = 256u;
            const uint32_t e0 = 8u;
            const size_t S = 1409u;
            BlockData blk;
            blk.init(K, S, 0x51600002ull);
            std::vector<uint32_t> sys, reps;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(512u + j * 5u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0xA5u);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;

            ScopedTestCaps caps(0u, 128u);
            bool first_ok_seen = false;
            size_t first_ok_cap = 0u;
            for (size_t cap = 65536u; cap <= 360448u; cap += 4096u) {
                std::memset(out_buf.data(), 0xA5u, out_buf.size());
                ExactAlignedBuffer mem(cap);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                const Status st = dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(),
                                                   pkts.lens.data(),
                                                   static_cast<uint32_t>(pkts.ids.size()),
                                                   out_ptrs.data(), ws, {}, FountainConfig{});
                if (first_ok_seen) {
                    REQUIRE(st == Status::Ok);
                    REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Direct);
                    REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
                } else if (st == Status::Ok) {
                    first_ok_seen = true;
                    first_ok_cap = cap;
                    REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Direct);
                    REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
                } else {
                    REQUIRE(st == Status::WorkspaceTooSmall);
                }
            }
            REQUIRE(first_ok_seen);
            REQUIRE(first_ok_cap <= 196608u);
        }

        // (f3) Residual Path B Tier8, K=128, e0=128, S=1409 with Step 3 cap=35,840 & Cauchy cap=1:
        //      forces Residual Path B fallback and verifies 12 aligned ptr tables (12,288 B) shrink
        //      stride 384 -> 256 so Step 3 receives its full 35,840 B with zero starvation hole!
        {
            const uint32_t K = 128u;
            const uint32_t e0 = 128u;
            const size_t S = 1409u;
            BlockData blk;
            blk.init(K, S, 0x51600003ull);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts);

            FountainConfig cfg_res{};
            cfg_res.direct_cauchy_max_erasures = 0u;
            cfg_res.residual_fastpath_max_erasures = 128u;

            std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0xA5u);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;

            ScopedTestCaps caps(35840u, 1u);
            bool first_ok_seen = false;
            for (size_t cap = 262144u; cap <= 524288u; cap += 4096u) {
                std::memset(out_buf.data(), 0xA5u, out_buf.size());
                ExactAlignedBuffer mem(cap);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                const Status st = dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(),
                                                   pkts.lens.data(),
                                                   static_cast<uint32_t>(pkts.ids.size()),
                                                   out_ptrs.data(), ws, {}, cfg_res);
                if (first_ok_seen) {
                    REQUIRE(st == Status::Ok);
                    REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Residual);
                    REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
                } else if (st == Status::Ok) {
                    first_ok_seen = true;
                    REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Residual);
                    REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
                } else {
                    REQUIRE(st == Status::WorkspaceTooSmall);
                }
            }
            REQUIRE(first_ok_seen);
        }

        // (f4) Regression T5R2-P1-2: Residual Path A must rewind full_mat and fall through to
        //      Path B instead of stranding scratch! Exact Astra witness: Tier32, K=e0=32, S=5,
        //      repair PIDs 70016..70047, 1T, direct=0, res=32 (succeeds at 25,664 B on LP64!).
        {
            const uint32_t K = 32u;
            const uint32_t e0 = 32u;
            const size_t S = 5u;
            BlockData blk;
            blk.init(K, S, 0x51600004ull);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(69984u + j);  // PIDs 70016..70047
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts);

            FountainConfig cfg_res{};
            cfg_res.direct_cauchy_max_erasures = 0u;
            cfg_res.residual_fastpath_max_erasures = 32u;

            std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0xA5u);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;

            bool first_ok_seen = false;
            size_t first_ok_cap = 0u;
            for (size_t cap = 16384u; cap <= 32768u; cap += 256u) {
                std::memset(out_buf.data(), 0xA5u, out_buf.size());
                ExactAlignedBuffer mem(cap);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                const Status st = dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(),
                                                   pkts.lens.data(),
                                                   static_cast<uint32_t>(pkts.ids.size()),
                                                   out_ptrs.data(), ws, {}, cfg_res);
                if (first_ok_seen) {
                    REQUIRE(st == Status::Ok);
                    REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Residual);
                    REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
                } else if (st == Status::Ok) {
                    first_ok_seen = true;
                    first_ok_cap = cap;
                    REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Residual);
                    REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
                } else {
                    REQUIRE(st == Status::WorkspaceTooSmall);
                }
            }
            REQUIRE(first_ok_seen);
            REQUIRE(first_ok_cap <= 25600u);
#if SIZE_MAX > UINT32_MAX
            // Exact LP64 25,664 B witness from Astra #1108 / Carbon #1120!
            {
                std::memset(out_buf.data(), 0xA5u, out_buf.size());
                ExactAlignedBuffer mem(25664u);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                REQUIRE(dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                         static_cast<uint32_t>(pkts.ids.size()), out_ptrs.data(),
                                         ws, {}, cfg_res) == Status::Ok);
                REQUIRE(dec.last_regime_used() == FountainDecodeRegime::RegimeA_Residual);
                REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
            }
#endif
        }
    }

    // (g) Regression T5-P1-7: Verify Regime B block-wave vs compact diagnostics only fire on
    //     their actual success exits!
    {
        // Narrow-row 2-dense-block wave in Tier 2 (K=256, kEffGroups=1 < 4T -> prefer_block_wave=true!):
        BlockData blk_nw;
        blk_nw.init(256u, 64u, 0x51700001ull);
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = 128u; i < 256u; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 64u; ++j) reps.push_back(j);
        for (uint32_t j = 0u; j < 64u; ++j) reps.push_back(256u + j);
        EncodedPackets pkts_nw;
        encode_selected_packets(blk_nw, sys, reps, pkts_nw);

        FountainConfig cfg_nw{};
        cfg_nw.direct_cauchy_max_erasures = 0u;
        cfg_nw.residual_fastpath_max_erasures = 0u;
        cfg_nw.dense_block_min_packets = 4u;
        cfg_nw.parallel_min_work_bytes = 0u;

        ScopedFountainDiag diag;
        verify_decode_exact_ws(blk_nw, pkts_nw, cfg_nw, 4u, true, pool4.parallel_for_fn(),
                               FountainDecodeRegime::RegimeB_Dense, true);
        REQUIRE(diag.get(kDiagRegbBlockWave) == 1u);
        REQUIRE(diag.get(kDiagRegbFullStride) == 1u);
        REQUIRE(diag.get(kDiagRegbCompact) == 0u);

        // Compact Regime B: S=1408, K=256, e0=128, 1T -> compact fires, block-wave & full-stride stay 0!
        BlockData blk_cp;
        blk_cp.init(256u, 1408u, 0x51700002ull);
        EncodedPackets pkts_cp;
        encode_selected_packets(blk_cp, sys, reps, pkts_cp);
        diag.reset();
        verify_decode_exact_ws(blk_cp, pkts_cp, cfg_nw, 1u, true, {},
                               FountainDecodeRegime::RegimeB_Dense, true);
        REQUIRE(diag.get(kDiagRegbCompact) == 1u);
        REQUIRE(diag.get(kDiagRegbBlockWave) == 0u);
        REQUIRE(diag.get(kDiagRegbFullStride) == 0u);

        // Nontrivial complete-block Regime B (K=256, e0=256, S=1408) records kDiagRegbFullFft!
        {
            BlockData blk_cb;
            blk_cb.init(256u, 1408u, 0x51700003ull);
            std::vector<uint32_t> all_reps(256u);
            for (uint32_t j = 0u; j < 256u; ++j) all_reps[j] = j;
            EncodedPackets pkts_cb;
            encode_selected_packets(blk_cb, {}, all_reps, pkts_cb);
            FountainConfig cfg_cb{};
            cfg_cb.direct_cauchy_max_erasures = 0u;
            diag.reset();
            verify_decode_exact_ws(blk_cb, pkts_cb, cfg_cb, 1u, true, {},
                                   FountainDecodeRegime::RegimeB_Dense, true);
            REQUIRE(diag.get(kDiagRegbFullFft) == 1u);
        }
    }
}

void test_all_regimes_exact_workspace() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::ThreadPool;

    std::printf("[5/14] All-regime exact-workspace sweep (K=1..65537, S=1..65536)...\n");

    ThreadPool pool4(4u);

    // Sweep edge K in {1, 2, 3, 7, 16, 64, 127, 256, 300} across S in {1, 3, 13, 255, 256, 257, 513, 1408}.
    const uint32_t edge_ks[] = {1u, 2u, 3u, 7u, 16u, 64u, 127u, 256u, 300u};
    const size_t edge_ss[] = {1u, 3u, 13u, 255u, 256u, 257u, 513u, 1408u};

    for (uint32_t K : edge_ks) {
        const uint32_t T = serval::next_pow2(K);
        for (size_t S : edge_ss) {
            BlockData blk;
            blk.init(K, S, (static_cast<uint64_t>(K) << 32u) ^ S);

            // 1. ZeroLoss
            {
                std::vector<uint32_t> sys(K);
                for (uint32_t i = 0u; i < K; ++i) sys[i] = i;
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, {}, pkts);
                verify_decode_exact_ws(blk, pkts, FountainConfig{}, 1u, true, {},
                                       FountainDecodeRegime::ZeroLoss, true);
            }

            // 2. RegimeA_Direct (e0 = 1)
            {
                std::vector<uint32_t> sys;
                for (uint32_t i = 1u; i < K; ++i) sys.push_back(i);
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, {0u}, pkts);
                verify_decode_exact_ws(blk, pkts, FountainConfig{}, 1u, false, {},
                                       FountainDecodeRegime::RegimeA_Direct, true);
            }

            // 3. RegimeB_Dense (e0 = K, 1 complete/dense block)
            if (K >= 16u) {
                FountainConfig cfg_b{};
                cfg_b.direct_cauchy_max_erasures = 0u;
                cfg_b.residual_fastpath_max_erasures = 0u;
                std::vector<uint32_t> reps(K);
                for (uint32_t i = 0u; i < K; ++i) reps[i] = i;
                EncodedPackets pkts;
                encode_selected_packets(blk, {}, reps, pkts);
                verify_decode_exact_ws(blk, pkts, cfg_b, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense, true);
            }

            // 4. RegimeC_Sparse (50% scattered loss across distinct blocks)
            if (K >= 64u && (S == 1u || S == 257u || S == 1408u)) {
                FountainConfig cfg_c{};
                cfg_c.direct_cauchy_max_erasures = 0u;
                cfg_c.residual_fastpath_max_erasures = 0u;
                cfg_c.dense_block_min_packets = 100000u;
                cfg_c.sparse_direct_max_count = 4u;
                const uint32_t e0 = K / 2u;
                std::vector<uint32_t> sys, reps;
                for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
                for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j * T + (j % T));
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts);
                verify_decode_exact_ws(blk, pkts, cfg_c, 1u, false, {},
                                       FountainDecodeRegime::RegimeC_Sparse, true, e0);
            }
        }
    }

    // Large-K exact-workspace test at K=16384, S=1408 (~190.4 MiB, down from 214.4 MiB):
    // exercises Direct, 2-block Residual, Dense B, and Sparse C2 under exact 1T workspace!
    {
        const uint32_t K = 16384u;
        const uint32_t T = 16384u;
        const size_t S = 1408u;
        BlockData blk;
        blk.init(K, S, 0x9999ull);

        // (i) RegimeA_Direct (e0 = 8)
        {
            std::vector<uint32_t> sys;
            for (uint32_t i = 8u; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps{0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            verify_decode_exact_ws(blk, pkts, FountainConfig{}, 1u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeA_Direct, true);
        }

        // (ii) 2-block RegimeA_Residual (e0 = 64, 32 in blk 1 + 32 in blk 2)
        {
            std::vector<uint32_t> sys;
            for (uint32_t i = 64u; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < 32u; ++j) reps.push_back(j);
            for (uint32_t j = 0u; j < 32u; ++j) reps.push_back(T + j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            verify_decode_exact_ws(blk, pkts, FountainConfig{}, 1u, false, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeA_Residual, true);
        }

        // (iii) RegimeB_Dense (e0 = 600 in 1 dense block)
        {
            std::vector<uint32_t> sys;
            for (uint32_t i = 600u; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps(600u);
            for (uint32_t j = 0u; j < 600u; ++j) reps[j] = j;
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            verify_decode_exact_ws(blk, pkts, FountainConfig{}, 1u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeB_Dense, true);
        }

        // (iv) RegimeC_Sparse C2 (e0 = 64, 1 per block across 64 blocks -> Tier 3!)
        {
            FountainConfig cfg_c2{};
            cfg_c2.direct_cauchy_max_erasures = 0u;
            cfg_c2.residual_fastpath_max_erasures = 0u;
            cfg_c2.dense_block_min_packets = 100000u;
            cfg_c2.sparse_direct_max_count = 4u;
            std::vector<uint32_t> sys;
            for (uint32_t i = 64u; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < 64u; ++j) reps.push_back(j * T + (j * 7u));
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            verify_decode_exact_ws(blk, pkts, cfg_c2, 1u, false, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 64u);
        }
    }

#if SIZE_MAX > UINT32_MAX
    // Native GF32 fft_targets (log_t = 17 > 16) + 256 B + 32 B partial final tile (S = 1025,
    // simd_bytes = 288): exercises native 4-plane GF32 Step-4 fft_targets inside the C2 tile loop!
    {
        const uint32_t K = 65537u;
        const uint32_t T = 131072u;
        const size_t S = 1025u;
        BlockData blk;
        blk.init(K, S, 0xA55A131072ull);

        FountainConfig cfg_c2{};
        cfg_c2.direct_cauchy_max_erasures = 0u;
        cfg_c2.residual_fastpath_max_erasures = 0u;
        cfg_c2.dense_block_min_packets = 100000u;
        cfg_c2.sparse_direct_max_count = 4u;

        const uint32_t e0 = 40u;
        std::vector<uint32_t> sys;
        sys.reserve(K - e0);
        for (uint32_t i = e0; i < K; ++i) {
            sys.push_back(i);
        }
        std::vector<uint32_t> reps;
        reps.reserve(e0);
        for (uint32_t j = 0u; j < e0; ++j) {
            reps.push_back(j * T + (j * 13u));
        }
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
        verify_decode_exact_ws(blk, pkts, cfg_c2, 1u, false, pool4.parallel_for_fn(),
                               FountainDecodeRegime::RegimeC_Sparse, true, e0);
    }
#endif
}

void test_stateful_k_slot_pool_and_logical_retention() {
    using serval::FountainConfig;
    using serval::FountainDecoder;
    using serval::FountainEncoder;
    using serval::Status;
    using serval::Tier;
    using serval::Workspace;

    std::printf("[6/14] Upgrade 4 (P0-1): K-slot physical pool vs separated logical repair retention...\n");

    // (a) Exact Astra #1012 P0-1 witness: K=2, S=4
    //     Ingest repair 2 (coord=2), repair 65536 (coord=65536), then source 0 (displaces
    //     repair 65536's physical slot while keeping logical repair hash/counter/tier intact!).
    {
        const uint32_t K = 2u;
        const size_t S = 4u;
        BlockData blk;
        blk.init(K, S, 0xA5740001ull);

        const uint32_t r0_idx = 0u;      // packet_id = 2,     coord = 2     (Tier 1)
        const uint32_t r1_idx = 65534u;  // packet_id = 65536, coord = 65536 (Tier 3)
        EncodedPackets pkts;
        encode_selected_packets(blk, {0u}, {r0_idx, r1_idx}, pkts);
        // pkts[0] = src 0, pkts[1] = rep id 2, pkts[2] = rep id 65536
        REQUIRE(pkts.ids[0] == 0u);
        REQUIRE(pkts.ids[1] == 2u);
        REQUIRE(pkts.ids[2] == 65536u);

        const size_t req = FountainDecoder::required_workspace_bytes(K, S, FountainConfig{}, 1u);
        ExactAlignedBuffer mem(req);
        Workspace ws = mem.workspace();
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, ws) == Status::Ok);

        REQUIRE(dec.add_packet(pkts.ids[1], pkts.ptrs[1], pkts.lens[1]) == Status::Ok);
        REQUIRE(dec.add_packet(pkts.ids[2], pkts.ptrs[2], pkts.lens[2]) == Status::Ok);
        REQUIRE(dec.received_source_count() == 0u);
        REQUIRE(dec.received_repair_count() == 2u);
        REQUIRE(dec.active_tier() == Tier::Tier32);

        // Source 0 arrives -> physical pool is full (2/2), so repair 65536's physical slot is
        // reclaimed for source 0, while logical repair 65536 MUST stay retained!
        REQUIRE(dec.add_packet(pkts.ids[0], pkts.ptrs[0], pkts.lens[0]) == Status::Ok);
        REQUIRE(dec.received_source_count() == 1u);
        REQUIRE(dec.received_repair_count() == 2u);
        REQUIRE(dec.received_count() == 3u);
        REQUIRE(dec.active_tier() == Tier::Tier32);
        REQUIRE(dec.can_decode());

        // Replaying displaced repair 65536, resident repair 2, or source 0 MUST return DuplicatePacket!
        REQUIRE(dec.add_packet(pkts.ids[2], pkts.ptrs[2], pkts.lens[2]) == Status::DuplicatePacket);
        REQUIRE(dec.add_packet(pkts.ids[1], pkts.ptrs[1], pkts.lens[1]) == Status::DuplicatePacket);
        REQUIRE(dec.add_packet(pkts.ids[0], pkts.ptrs[0], pkts.lens[0]) == Status::DuplicatePacket);

        // Repeated decode() calls MUST both succeed bit-exactly and select lowest repair (Tier8)!
        std::vector<uint8_t> out0(S, 0u), out1(S, 0u);
        uint8_t* outs[2] = {out0.data(), out1.data()};
        for (int pass = 0; pass < 2; ++pass) {
            std::memset(out0.data(), 0x5Au, S);
            std::memset(out1.data(), 0x5Au, S);
            REQUIRE(dec.decode(outs) == Status::Ok);
            REQUIRE(dec.active_tier() == Tier::Tier8);
            REQUIRE(std::memcmp(out0.data(), blk.ptrs[0], S) == 0);
            REQUIRE(std::memcmp(out1.data(), blk.ptrs[1], S) == 0);
        }
        // Even after repeated decode(), displaced repair 65536 is still logically retained!
        REQUIRE(dec.add_packet(pkts.ids[2], pkts.ptrs[2], pkts.lens[2]) == Status::DuplicatePacket);
    }

    // (b) K=64, S=1409 (odd S) multi-tier stress:
    //     1. Fill K logical & physical repairs in descending tier order (GF32 -> GF16).
    //     2. Feed 16 lower-coord GF8 repairs -> evicts top 16 logical & physical repairs!
    //        Verify evicted logical IDs replay as Ok (or ignored when >= max), retained IDs as Duplicate.
    //     3. Feed 32 source packets -> physically displaces top 32 remaining repairs without
    //        changing logical repair count or dedup set!
    //     4. Repeat decode() 3 times (including nullptr survivor output + parallel pool) -> bit-exact!
    {
        const uint32_t K = 64u;
        const size_t S = 1409u;
        BlockData blk;
        blk.init(K, S, 0xA5740064ull);

        std::vector<uint32_t> sys_all;
        for (uint32_t i = 0u; i < 32u; ++i) sys_all.push_back(i * 2u);

        // 80 repairs total: 16 GF8 [0..60], 32 GF16 [300..9000], 32 GF32 [70000..150000].
        std::vector<uint32_t> rep_idx;
        for (uint32_t i = 0u; i < 16u; ++i) rep_idx.push_back(i * 4u);
        for (uint32_t i = 0u; i < 32u; ++i) rep_idx.push_back(300u + i * 257u);
        for (uint32_t i = 0u; i < 32u; ++i) rep_idx.push_back(70000u + i * 2003u);

        EncodedPackets pkts;
        encode_selected_packets(blk, sys_all, rep_idx, pkts);
        // Indices: [0..31] sources, [32..47] GF8 reps, [48..79] GF16 reps, [80..111] GF32 reps.

        const size_t req = FountainDecoder::required_workspace_bytes(K, S, FountainConfig{}, 4u);
        ExactAlignedBuffer mem(req);
        Workspace ws = mem.workspace();
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, ws) == Status::Ok);

        // Step 1: Ingest 32 GF32 + 32 GF16 = 64 repairs in reverse order.
        for (size_t i = 111u; i >= 48u; --i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
        }
        REQUIRE(dec.received_repair_count() == K);
        REQUIRE(dec.active_tier() == Tier::Tier32);

        // Step 2: Ingest 16 lower-coord GF8 repairs -> evicts top 16 GF32 logical repairs [96..111].
        for (size_t i = 32u; i < 48u; ++i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
        }
        REQUIRE(dec.received_repair_count() == K);
        REQUIRE(dec.active_tier() == Tier::Tier32);
        // Top evicted repair [111] is no longer in logical table -> >= max_rep_coord -> returns Ok (ignored).
        REQUIRE(dec.add_packet(pkts.ids[111], pkts.ptrs[111], pkts.lens[111]) == Status::Ok);
        // Still-retained GF32 repair [80] MUST return DuplicatePacket.
        REQUIRE(dec.add_packet(pkts.ids[80], pkts.ptrs[80], pkts.lens[80]) == Status::DuplicatePacket);

        // Step 3: Ingest 32 source packets -> physically displaces all 16 remaining GF32 + 16 GF16!
        for (size_t i = 0u; i < 32u; ++i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
        }
        REQUIRE(dec.received_source_count() == 32u);
        REQUIRE(dec.received_repair_count() == K);
        REQUIRE(dec.received_count() == K + 32u);
        // Displaced repairs [80..95] MUST STILL return DuplicatePacket!
        for (size_t i = 80u; i < 96u; ++i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::DuplicatePacket);
        }

        // Step 4: Decode 3 times (serial, 4T, and with nullptr survivors) -> all bit-exact & Tier16!
        serval::ThreadPool pool4(4u);
        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0u);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;

        for (int pass = 0; pass < 3; ++pass) {
            std::memset(out_buf.data(), 0xCCu, out_buf.size());
            std::vector<uint8_t*> call_ptrs = out_ptrs;
            if (pass == 2) {
                for (uint32_t i = 0u; i < 32u; ++i) call_ptrs[i * 2u] = nullptr;
            }
            const auto pfor = (pass == 1) ? pool4.parallel_for_fn() : serval::ParallelForFn{};
            REQUIRE(dec.decode(call_ptrs.data(), pfor) == Status::Ok);
            REQUIRE(dec.active_tier() == Tier::Tier16);  // lowest 32 repairs = 16 GF8 + 16 GF16!
            for (uint32_t i = 0u; i < K; ++i) {
                if (call_ptrs[i] != nullptr) {
                    REQUIRE(std::memcmp(call_ptrs[i], blk.ptrs[i], S) == 0);
                }
            }
        }
    }

    // (c) Regression T5-P1-5: Lazy O(1)-append phys_heap during strictly ascending K=1024 repair
    //     ingestion (zero evictions, phys_heap_built == false), verified via decode() BEFORE
    //     eviction, then late source arrivals + lower-coord repair triggering lazy ensure_phys_heap!
    {
        const uint32_t K = 1024u;
        const size_t S = 64u;
        BlockData blk;
        blk.init(K, S, 0xA5741024ull);

        std::vector<uint32_t> late_sys;
        for (uint32_t i = 0u; i < 128u; ++i) late_sys.push_back(i * 7u);
        // 16 low repairs [0..15] + 1024 ascending repairs [200..1223]
        std::vector<uint32_t> reps;
        for (uint32_t i = 0u; i < 16u; ++i) reps.push_back(i);
        for (uint32_t i = 0u; i < K; ++i) reps.push_back(200u + i);

        EncodedPackets pkts;
        encode_selected_packets(blk, late_sys, reps, pkts);
        // [0..127] = late sources, [128..143] = 16 low repairs, [144..1167] = 1024 ascending repairs.

        const size_t req = FountainDecoder::required_workspace_bytes(K, S, FountainConfig{}, 1u);
        ExactAlignedBuffer mem(req);
        Workspace ws = mem.workspace();
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, ws) == Status::Ok);

        ScopedFountainDiag diag;
        // Step 1: Ingest K repairs in strictly ascending order -> O(1) append, zero heap builds!
        for (size_t i = 144u; i < 144u + K; ++i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
        }
        REQUIRE(diag.get(kDiagPhysHeapBuild) == 0u);
        REQUIRE(dec.received_source_count() == 0u);
        REQUIRE(dec.received_repair_count() == K);
        REQUIRE(dec.can_decode());

        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0u);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;

        REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
        REQUIRE(diag.get(kDiagPhysHeapBuild) == 0u);
        REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);

        // Step 2: Late source arrivals trigger lazy phys_heap_build ONCE on first eviction!
        for (size_t i = 0u; i < 128u; ++i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
            if (i == 0u) {
                REQUIRE(diag.get(kDiagPhysHeapBuild) == 1u);
            }
        }
        REQUIRE(diag.get(kDiagPhysHeapBuild) == 1u);
        REQUIRE(dec.received_source_count() == 128u);
        REQUIRE(dec.received_repair_count() == K);
        // Evicted highest repair [144 + K - 1] MUST still be logically retained (DuplicatePacket)!
        REQUIRE(dec.add_packet(pkts.ids[144u + K - 1u], pkts.ptrs[144u + K - 1u],
                               pkts.lens[144u + K - 1u]) == Status::DuplicatePacket);

        // Step 3: 16 even-lower-coord repairs replace top 16 logical repairs + enter physical pool!
        // Regression T5R2-P1-6: replay all 16 admitted IDs asserting DuplicatePacket!
        for (size_t i = 128u; i < 144u; ++i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
        }
        for (size_t i = 128u; i < 144u; ++i) {
            REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) ==
                    Status::DuplicatePacket);
        }
        REQUIRE(diag.get(kDiagPhysHeapBuild) == 1u);
        std::memset(out_buf.data(), 0x5Au, out_buf.size());
        REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
        REQUIRE(std::memcmp(out_buf.data(), blk.storage.data(), blk.storage.size()) == 0);
    }
}

void test_borrowed_survivor_overlap_preflight() {
    using serval::FountainConfig;
    using serval::FountainDecoder;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Workspace;

    std::printf("[7/14] Upgrade 3 (P0-2): Pre-mutation survivor-overlap preflight & transactional safety...\n");

    ThreadPool pool4(4u);

    // (a) Exact Astra #1012 P0-2 shifted cross-row cycle: {A, B} -> {B+1, A+1}!
    //     Two separate (S+1)-byte buffers: in[0]=A, in[1]=B, out[0]=B+1, out[1]=A+1.
    //     Test BOTH ZeroLoss (K=2, e0=0) AND MixedLoss (K=3, e0=1) at exact required_workspace_bytes
    //     under 1T and 4T!
    for (size_t S : {size_t{17u}, size_t{1408u}, size_t{65536u}}) {
        // Zero-loss (K=2, e0=0)
        {
            BlockData blk;
            blk.init(2u, S, 0xC001ull ^ S);
            for (uint32_t tc : {1u, 4u}) {
                std::vector<uint8_t> bufA(S + 1u, 0xEEu), bufB(S + 1u, 0xEEu);
                std::memcpy(bufA.data(), blk.ptrs[0], S);
                std::memcpy(bufB.data(), blk.ptrs[1], S);
                const uint32_t ids[2] = {0u, 1u};
                const uint8_t* in_ptrs[2] = {bufA.data(), bufB.data()};
                const size_t lens[2] = {S, S};
                uint8_t* out_ptrs[2] = {bufB.data() + 1u, bufA.data() + 1u};

                const size_t req = FountainDecoder::required_workspace_bytes(2u, S, FountainConfig{}, tc);
                ExactAlignedBuffer mem(req);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                const auto pfor = (tc > 1u) ? pool4.parallel_for_fn() : serval::ParallelForFn{};
                REQUIRE(dec.decode_block(2u, S, ids, in_ptrs, lens, 2u, out_ptrs, ws, pfor) == Status::Ok);
                REQUIRE(std::memcmp(out_ptrs[0], blk.ptrs[0], S) == 0);
                REQUIRE(std::memcmp(out_ptrs[1], blk.ptrs[1], S) == 0);
            }
        }

        // Mixed-loss (K=3, e0=1: survivors {0,1} in {A,B}->{B+1,A+1}, lost {2} in separate buffer!)
        // Regression T5-P1-11: verify BOTH 1T and 4T exact workspaces!
        {
            BlockData blk;
            blk.init(3u, S, 0xC002ull ^ S);
            EncodedPackets pkts;
            encode_selected_packets(blk, {0u, 1u}, {0u}, pkts);

            for (uint32_t tc : {1u, 4u}) {
                std::vector<uint8_t> bufA(S + 1u, 0xDDu), bufB(S + 1u, 0xDDu), lostOut(S + 16u, 0xA5u);
                std::memcpy(bufA.data(), blk.ptrs[0], S);
                std::memcpy(bufB.data(), blk.ptrs[1], S);
                const uint32_t ids[3] = {0u, 1u, pkts.ids[2]};
                const uint8_t* in_ptrs[3] = {bufA.data(), bufB.data(), pkts.ptrs[2]};
                const size_t lens[3] = {S, S, pkts.lens[2]};
                uint8_t* out_ptrs[3] = {bufB.data() + 1u, bufA.data() + 1u, lostOut.data()};

                const size_t req = FountainDecoder::required_workspace_bytes(3u, S, FountainConfig{}, tc);
                ExactAlignedBuffer mem(req);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                const auto pfor = (tc > 1u) ? pool4.parallel_for_fn() : serval::ParallelForFn{};
                REQUIRE(dec.decode_block(3u, S, ids, in_ptrs, lens, 3u, out_ptrs, ws, pfor) == Status::Ok);
                REQUIRE(std::memcmp(out_ptrs[0], blk.ptrs[0], S) == 0);
                REQUIRE(std::memcmp(out_ptrs[1], blk.ptrs[1], S) == 0);
                REQUIRE(std::memcmp(out_ptrs[2], blk.ptrs[2], S) == 0);
                for (size_t c = 0u; c < 16u; ++c) REQUIRE(lostOut[S + c] == uint8_t{0xA5u});
            }
        }
    }

    // (b) Transactional pre-mutation rollback proof:
    //     On {A, B} -> {B+1, A+1} with K=3, S=65536, e0=1, a genuinely undersized custom workspace
    //     (32 KiB < 2 * 64 KiB) MUST return WorkspaceTooSmall BEFORE mutating a single byte of
    //     lostOut OR bufA OR bufB!
    {
        const size_t S = 65536u;
        BlockData blk;
        blk.init(3u, S, 0xC003ull);
        EncodedPackets pkts;
        encode_selected_packets(blk, {0u, 1u}, {0u}, pkts);

        std::vector<uint8_t> bufA(S + 1u, 0x77u), bufB(S + 1u, 0x88u);
        std::memcpy(bufA.data(), blk.ptrs[0], S);
        std::memcpy(bufB.data(), blk.ptrs[1], S);
        const std::vector<uint8_t> snapA = bufA;
        const std::vector<uint8_t> snapB = bufB;
        std::vector<uint8_t> lostOut(S, uint8_t{0xA5u});
        const std::vector<uint8_t> snapLost = lostOut;

        const uint32_t ids[3] = {0u, 1u, pkts.ids[2]};
        const uint8_t* in_ptrs[3] = {bufA.data(), bufB.data(), pkts.ptrs[2]};
        const size_t lens[3] = {S, S, pkts.lens[2]};
        uint8_t* out_ptrs[3] = {bufB.data() + 1u, bufA.data() + 1u, lostOut.data()};

        Workspace tiny_ws(32u * 1024u);
        FountainDecoder dec;
        const Status st = dec.decode_block(3u, S, ids, in_ptrs, lens, 3u, out_ptrs, tiny_ws);
        REQUIRE(st == Status::WorkspaceTooSmall);
        REQUIRE(bufA == snapA);
        REQUIRE(bufB == snapB);
        REQUIRE(lostOut == snapLost);
    }

    // (c) Tight sub-1x custom workspaces succeeding via SerialDescMemmove (+1 shift),
    //     SerialAscMemmove (-1 shift), StripeStage (exact permutation), and SelfMemmove!
    {
        // Monotonic +1 (SerialDescMemmove) and -1 (SerialAscMemmove) under 4T pool in 64 KiB ws!
        const uint32_t K = 64u;
        const size_t S = 4096u;  // 256 KiB total >> 64 KiB workspace!
        BlockData blk;
        blk.init(K, S, 0xC004ull);
        std::vector<uint32_t> ids(K);
        std::vector<size_t> lens(K, S);
        for (uint32_t i = 0u; i < K; ++i) ids[i] = i;

        for (int dir : {+1, -1}) {
            std::vector<uint8_t> arena(static_cast<size_t>(K) * S + 16u, 0x55u);
            const size_t in_off = (dir > 0) ? 0u : 1u;
            const size_t out_off = (dir > 0) ? 1u : 0u;
            std::memcpy(arena.data() + in_off, blk.storage.data(), blk.storage.size());
            std::vector<const uint8_t*> in_p(K);
            std::vector<uint8_t*> out_p(K);
            for (uint32_t i = 0u; i < K; ++i) {
                in_p[i] = arena.data() + in_off + static_cast<size_t>(i) * S;
                out_p[i] = arena.data() + out_off + static_cast<size_t>(i) * S;
            }
            Workspace tight_ws(64u * 1024u);
            FountainDecoder dec;
            REQUIRE(dec.decode_block(K, S, ids.data(), in_p.data(), lens.data(), K,
                                     out_p.data(), tight_ws, pool4.parallel_for_fn()) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_p[i], blk.ptrs[i], S) == 0);
            }
        }

        // Exact cyclic permutation out[i] = in[(i + 7) % K] (StripeStage) on K=128, S=16384 (2 MiB)
        // inside a 128 KiB (0.0625x!) workspace!
        {
            const uint32_t KP = 128u;
            const size_t SP = 16384u;
            BlockData bperm;
            bperm.init(KP, SP, 0xC005ull);
            std::vector<uint8_t> arena = bperm.storage;
            std::vector<uint32_t> pids(KP);
            std::vector<const uint8_t*> pin(KP);
            std::vector<uint8_t*> pout(KP);
            std::vector<size_t> plens(KP, SP);
            for (uint32_t i = 0u; i < KP; ++i) {
                pids[i] = i;
                pin[i] = arena.data() + static_cast<size_t>(i) * SP;
                pout[i] = arena.data() + static_cast<size_t>((i + 7u) % KP) * SP;
            }
            Workspace tight_ws(128u * 1024u);
            FountainDecoder dec;
            REQUIRE(dec.decode_block(KP, SP, pids.data(), pin.data(), plens.data(), KP,
                                     pout.data(), tight_ws, pool4.parallel_for_fn()) == Status::Ok);
            for (uint32_t i = 0u; i < KP; ++i) {
                REQUIRE(std::memcmp(pout[i], bperm.ptrs[i], SP) == 0);
            }
        }

        // Self-overlap only: each packet in its own (S+8)-byte slot, out[i] = in[i] + 3 (SelfMemmove)!
        {
            std::vector<std::vector<uint8_t>> slots(K, std::vector<uint8_t>(S + 8u, 0x33u));
            std::vector<const uint8_t*> in_p(K);
            std::vector<uint8_t*> out_p(K);
            for (uint32_t i = 0u; i < K; ++i) {
                std::memcpy(slots[i].data(), blk.ptrs[i], S);
                in_p[i] = slots[i].data();
                out_p[i] = slots[i].data() + 3u;
            }
            Workspace tight_ws(64u * 1024u);
            FountainDecoder dec;
            REQUIRE(dec.decode_block(K, S, ids.data(), in_p.data(), lens.data(), K,
                                     out_p.data(), tight_ws, pool4.parallel_for_fn()) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_p[i], blk.ptrs[i], S) == 0);
            }
        }
    }

    // (d) Regression T5-P0-1 (Carbon #1078 + Astra #1084): Mixed exact cross-overlap + partial
    //     self-overlap MUST NEVER select StripeStage!
    {
        // (d1) Astra's exact minimal witness: K=3, S=65, {A, B, C} -> {B, A, C+1}.
        //      When post-metadata scratch < 195 B (FullStage), MUST return WorkspaceTooSmall with
        //      A, B, C 100% untouched (never corrupt C[65] via StripeStage!); when FullStage fits,
        //      MUST succeed bit-exactly!
        {
            const uint32_t KP = 3u;
            const size_t SP = 65u;
            BlockData blk;
            blk.init(KP, SP, 0xC0D10001ull);
            std::vector<uint8_t> origC(SP);
            for (size_t i = 0u; i < SP; ++i) origC[i] = static_cast<uint8_t>(i);
            const uint32_t pids[3] = {0u, 1u, 2u};
            const size_t plens[3] = {SP, SP, SP};

            bool saw_small = false;
            bool saw_ok = false;
            for (size_t cap = 512u; cap <= 2048u; cap += 64u) {
                std::vector<uint8_t> bufA(blk.ptrs[0], blk.ptrs[0] + SP);
                std::vector<uint8_t> bufB(blk.ptrs[1], blk.ptrs[1] + SP);
                std::vector<uint8_t> bufC(SP + 1u, uint8_t{0xEEu});
                std::memcpy(bufC.data(), origC.data(), SP);
                const std::vector<uint8_t> snapA = bufA;
                const std::vector<uint8_t> snapB = bufB;
                const std::vector<uint8_t> snapC = bufC;

                const uint8_t* in_p[3] = {bufA.data(), bufB.data(), bufC.data()};
                uint8_t* out_p[3] = {bufB.data(), bufA.data(), bufC.data() + 1u};
                ExactAlignedBuffer mem(cap);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                const Status st = dec.decode_block(KP, SP, pids, in_p, plens, KP, out_p, ws);
                if (st == Status::Ok) {
                    saw_ok = true;
                    REQUIRE(std::memcmp(out_p[0], snapA.data(), SP) == 0);
                    REQUIRE(std::memcmp(out_p[1], snapB.data(), SP) == 0);
                    REQUIRE(std::memcmp(out_p[2], origC.data(), SP) == 0);
                } else {
                    REQUIRE(st == Status::WorkspaceTooSmall);
                    saw_small = true;
                    REQUIRE(bufA == snapA);
                    REQUIRE(bufB == snapB);
                    REQUIRE(bufC == snapC);
                }
            }
            REQUIRE(saw_small);
            REQUIRE(saw_ok);

#if SIZE_MAX > UINT32_MAX
            // Regression T5R2-P1-1: exact unrounded FullStage boundary on LP64!
            // Metadata = 832 B, FullStage = 3 * 65 = 195 B -> 1,027 B succeeds, 1,026 B rejects untouched!
            for (size_t exact_cap : {size_t{1026u}, size_t{1027u}}) {
                std::vector<uint8_t> bufA(blk.ptrs[0], blk.ptrs[0] + SP);
                std::vector<uint8_t> bufB(blk.ptrs[1], blk.ptrs[1] + SP);
                std::vector<uint8_t> bufC(SP + 1u, uint8_t{0xEEu});
                std::memcpy(bufC.data(), origC.data(), SP);
                const std::vector<uint8_t> snapA = bufA;
                const std::vector<uint8_t> snapB = bufB;
                const std::vector<uint8_t> snapC = bufC;

                const uint8_t* in_p[3] = {bufA.data(), bufB.data(), bufC.data()};
                uint8_t* out_p[3] = {bufB.data(), bufA.data(), bufC.data() + 1u};
                ExactAlignedBuffer mem(exact_cap);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                const Status st = dec.decode_block(KP, SP, pids, in_p, plens, KP, out_p, ws);
                if (exact_cap == 1027u) {
                    REQUIRE(st == Status::Ok);
                    REQUIRE(std::memcmp(out_p[0], snapA.data(), SP) == 0);
                    REQUIRE(std::memcmp(out_p[1], snapB.data(), SP) == 0);
                    REQUIRE(std::memcmp(out_p[2], origC.data(), SP) == 0);
                } else {
                    REQUIRE(st == Status::WorkspaceTooSmall);
                    REQUIRE(bufA == snapA);
                    REQUIRE(bufB == snapB);
                    REQUIRE(bufC == snapC);
                }
            }
#endif
        }

        // (d2) Carbon's exact #1078 witnesses: K=2, S=4096, tight 4096 B workspace (< 2*S FullStage)
        //      with 4*S PRNG arena and pairwise-disjoint outputs:
        //        - Descending (+S/2): {0 -> S/2, S/2 -> 2S} -> SerialDescMemmove -> Status::Ok!
        //        - Ascending (-S/2):  {2S -> 3S/2, 3S/2 -> 0} -> SerialAscMemmove -> Status::Ok!
        //        - Non-monotonic (+3S/2, -S): {0 -> 3S/2, 3S/2 -> S/2} -> WorkspaceTooSmall + untouched!
        {
            const uint32_t KP = 2u;
            const size_t SP = 4096u;
            const size_t half = SP / 2u;
            BlockData blk;
            blk.init(KP, SP, 0xC0D20002ull);
            const uint32_t pids[2] = {0u, 1u};
            const size_t plens[2] = {SP, SP};

            // Descending (+S/2) -> SerialDescMemmove -> Status::Ok + bit-exact!
            {
                std::vector<uint8_t> arena(4u * SP, 0u);
                SplitMix64 rng(0xC0D20010ull);
                fill_random_bytes(arena, rng);
                const std::vector<uint8_t> exp0(arena.begin(), arena.begin() + SP);
                const std::vector<uint8_t> exp1(arena.begin() + half, arena.begin() + half + SP);

                const uint8_t* in_p[2] = {arena.data(), arena.data() + half};
                uint8_t* out_p[2] = {arena.data() + half, arena.data() + 2u * SP};
                Workspace tight_ws(4096u);
                FountainDecoder dec;
                REQUIRE(dec.decode_block(KP, SP, pids, in_p, plens, KP, out_p, tight_ws) ==
                        Status::Ok);
                REQUIRE(std::memcmp(out_p[0], exp0.data(), SP) == 0);
                REQUIRE(std::memcmp(out_p[1], exp1.data(), SP) == 0);
            }

            // Ascending (-S/2) mirror -> SerialAscMemmove -> Status::Ok + bit-exact!
            {
                std::vector<uint8_t> arena(4u * SP, 0u);
                SplitMix64 rng(0xC0D20011ull);
                fill_random_bytes(arena, rng);
                const std::vector<uint8_t> exp0(arena.begin() + 2u * SP, arena.begin() + 3u * SP);
                const std::vector<uint8_t> exp1(arena.begin() + 3u * half,
                                                arena.begin() + 3u * half + SP);

                const uint8_t* in_p[2] = {arena.data() + 2u * SP, arena.data() + 3u * half};
                uint8_t* out_p[2] = {arena.data() + 3u * half, arena.data()};
                Workspace tight_ws(4096u);
                FountainDecoder dec;
                REQUIRE(dec.decode_block(KP, SP, pids, in_p, plens, KP, out_p, tight_ws) ==
                        Status::Ok);
                REQUIRE(std::memcmp(out_p[0], exp0.data(), SP) == 0);
                REQUIRE(std::memcmp(out_p[1], exp1.data(), SP) == 0);
            }

            // Non-monotonic partial cross-overlap: {0 -> 3S/2, 3S/2 -> S/2}:
            // tight 4096 B ws -> WorkspaceTooSmall with arena 100% untouched; 16 KiB ws -> Ok!
            {
                std::vector<uint8_t> arena(4u * SP, 0u);
                SplitMix64 rng(0xC0D20012ull);
                fill_random_bytes(arena, rng);
                const std::vector<uint8_t> snap = arena;
                const std::vector<uint8_t> exp0(arena.begin(), arena.begin() + SP);
                const std::vector<uint8_t> exp1(arena.begin() + 3u * half,
                                                arena.begin() + 3u * half + SP);

                const uint8_t* in_p[2] = {arena.data(), arena.data() + 3u * half};
                uint8_t* out_p[2] = {arena.data() + 3u * half, arena.data() + half};
                Workspace tight_ws(4096u);
                FountainDecoder dec;
                REQUIRE(dec.decode_block(KP, SP, pids, in_p, plens, KP, out_p, tight_ws) ==
                        Status::WorkspaceTooSmall);
                REQUIRE(arena == snap);

                Workspace full_ws(16384u);
                REQUIRE(dec.decode_block(KP, SP, pids, in_p, plens, KP, out_p, full_ws) ==
                        Status::Ok);
                REQUIRE(std::memcmp(out_p[0], exp0.data(), SP) == 0);
                REQUIRE(std::memcmp(out_p[1], exp1.data(), SP) == 0);
            }
        }
    }
}

void test_midpoint_root_bypass_and_64b_strips() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecoder;
    using serval::IsaLevel;
    using serval::ScopedIsaOverride;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Workspace;

    std::printf("[8/14] Upgrades 1 & 2 (P1-1, P1-2): Midpoint Root-Spectrum-Bypass, 64 B strips & 7-ISA parity...\n");

    ThreadPool pool8(8u);

    // (a) Pow2, odd, and multi-ghost shortened K across GF8 / GF16 / GF32 (including coord 0xFFFFFFFF!),
    //     high loss (75%, 95%, 100%) triggering decode_regime_c_root_bypass across S boundaries!
    struct BypassCase {
        uint32_t K;
        uint32_t e0;
        size_t S;
        uint32_t rep_start;
        uint32_t rep_stride;
        bool include_max_coord;
    };
    const BypassCase cases[] = {
        {32u,   32u,  1u,     0u,      3u,      false},  // GF8 pow2 100% loss, S=1
        {33u,   28u,  13u,    100u,    17u,     false},  // GF16 odd shortened K (popcount(31)=5), S=13
        {63u,   55u,  255u,   200u,    131u,    false},  // GF16 odd K=63 (1 ghost), S=255
        {64u,   58u,  257u,   64u,     259u,    false},  // GF16 pow2, S=257
        {127u,  115u, 1408u,  80000u,  1031u,   true},   // GF32 odd K=127 + coord 0xFFFFFFFF!
        {128u,  127u, 1409u,  90000u,  1511u,   false},  // GF32 pow2 99% loss, odd S=1409!
        {257u,  220u, 1025u,  100000u, 2053u,   true},   // GF32 shortened K=257 (popcount(255)=8 ghosts) + 0xFFFFFFFF!
        {401u,  350u, 1408u,  70000u,  1009u,   false},  // T5-P1-1: GF32 odd K=401 parallel midpoint (deg_l=200, deg_r=201)!
        {513u,  460u, 1408u,  120000u, 4099u,   false},  // GF32 shortened K=513 (popcount(511)=9 ghosts)
        {1000u, 900u, 1408u,  150000u, 8191u,   false},  // GF32 non-pow2 K=1000 (24 ghosts), 8T 64B strips!
        {1023u, 900u, 1408u,  1024u,   53u,     false},  // T5-P1-1: GF16 odd K=1023 (deg_r=512 1-FFT multipoint path)!
        {1024u, 1014u, 1408u, 100000u, 101u,    false},  // GF32 pow2 K=1024 99% loss, 8T 64B strips!
    };

    FountainConfig cfg_sp{};
    cfg_sp.direct_cauchy_max_erasures = 0u;
    cfg_sp.residual_fastpath_max_erasures = 0u;
    cfg_sp.dense_block_min_packets = 100000u;
    cfg_sp.sparse_direct_max_count = 4u;

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const BypassCase& c = cases[ci];
        const uint32_t T = serval::next_pow2(c.K);
        BlockData blk;
        blk.init(c.K, c.S, 0xB10000ull ^ (static_cast<uint64_t>(c.K) << 16u) ^ c.S);

        std::vector<uint32_t> sys;
        for (uint32_t i = c.e0; i < c.K; ++i) sys.push_back(i);
        std::vector<uint32_t> reps;
        reps.reserve(c.e0);
        for (uint32_t j = 0u; j < c.e0; ++j) {
            if (c.include_max_coord && j + 1u == c.e0) {
                // Exact maximum 32-bit coordinate: coord = T + rep_idx = 0xFFFFFFFF!
                reps.push_back(0xFFFFFFFFu - T);
            } else {
                reps.push_back(c.rep_start + j * c.rep_stride);
            }
        }
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

        // Stateful 1T + Borrowed 8T on exact workspace — asserting Midpoint Bypass ACTUALLY ran
        // AND (T5R2-P1-7) asserting 2-way parallel scalar setup ran on pooled K >= 400 cases!
        ScopedFountainDiag diag;
        verify_decode_exact_ws(blk, pkts, cfg_sp, 1u, false, {},
                               FountainDecodeRegime::RegimeC_Sparse, true, c.e0);
        REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
        REQUIRE(diag.get(kDiagMidpointParScalar) == 0u);
        REQUIRE(diag.get(kDiagSwapRatioC2) == 0u);
        diag.reset();
        verify_decode_exact_ws(blk, pkts, cfg_sp, 8u, true, pool8.parallel_for_fn(),
                               FountainDecodeRegime::RegimeC_Sparse, true, c.e0);
        REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
        if (c.K >= 400u) {
            REQUIRE(diag.get(kDiagMidpointParScalar) == 1u);
        }
        REQUIRE(diag.get(kDiagSwapRatioC2) == 0u);
    }

    // (b) Regression T5-P1-9 + T5-P1-2 + T5-P1-8 + T5R2-P1-8: Dedicated 8T parallel strip dispatch
    //     telemetry! Force parallel_min_work_bytes=0 so 8T actually dispatches, verifying:
    //       - Tier32 S=1408 (6 strips, 6 tasks: 5x64+32) & S=1409 (6 strips, 6 tasks: 5x64+33);
    //       - Tier16 (2 plane groups x 1 strip = 2 parallel tasks!) AND Tier32 controls for
    //         SIZE_MAX-63 (1 strip) and explicit 128 B floor semantics on S=516 (L=129 -> 1 strip)!
    {
        FountainConfig cfg_par = cfg_sp;
        cfg_par.parallel_min_work_bytes = 0u;

        // (b1) S=1408 (L=352): Tier32 6 strips (6 tasks: 5x64+32), Tier32 SIZE_MAX-63 (1 strip),
        //      and Tier16 SIZE_MAX-63 (2 parallel plane-group tasks x 1 strip of 352 B)!
        {
            BlockData blk;
            blk.init(128u, 1408u, 0xB200ull);
            std::vector<uint32_t> sys{120u, 121u, 122u, 123u, 124u, 125u, 126u, 127u};
            std::vector<uint32_t> reps32, reps16;
            for (uint32_t j = 0u; j < 120u; ++j) {
                reps32.push_back(70000u + j * 1033u);  // Tier 3 (1 group)
                reps16.push_back(256u + j * 257u);     // Tier 2 (2 plane groups!)
            }
            EncodedPackets pkts32, pkts16;
            encode_selected_packets(blk, sys, reps32, pkts32);
            encode_selected_packets(blk, sys, reps16, pkts16);

            ScopedFountainDiag diag;
            verify_decode_exact_ws(blk, pkts32, cfg_par, 8u, true, pool8.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 120u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag.get(kDiagLastSparseSlabs) == 6u);
            REQUIRE(diag.get(kDiagLastSparseTasks) == 6u);
            REQUIRE(diag.get(kDiagLastSparseFirstW) == 64u);
            REQUIRE(diag.get(kDiagLastSparseLastW) == 32u);

            FountainConfig cfg_huge = cfg_par;
            cfg_huge.parallel_min_slab_bytes = std::numeric_limits<size_t>::max() - size_t{63u};
            diag.reset();
            verify_decode_exact_ws(blk, pkts32, cfg_huge, 8u, true, pool8.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 120u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag.get(kDiagLastSparseSlabs) == 1u);
            REQUIRE(diag.get(kDiagLastSparseTasks) == 1u);
            REQUIRE(diag.get(kDiagLastSparseFirstW) == 352u);
            REQUIRE(diag.get(kDiagLastSparseLastW) == 352u);

            // Tier16 SIZE_MAX-63: 2 plane groups x 1 strip = 2 genuinely parallel tasks!
            diag.reset();
            verify_decode_exact_ws(blk, pkts16, cfg_huge, 8u, true, pool8.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 120u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag.get(kDiagLastSparseSlabs) == 1u);
            REQUIRE(diag.get(kDiagLastSparseTasks) == 2u);
            REQUIRE(diag.get(kDiagLastSparseFirstW) == 352u);
            REQUIRE(diag.get(kDiagLastSparseLastW) == 352u);
        }

        // (b2) S=1409 (L=353) -> 6 strips (6 tasks): 5 x 64 B + 1 x 33 B!
        {
            BlockData blk;
            blk.init(128u, 1409u, 0xB201ull);
            std::vector<uint32_t> sys{120u, 121u, 122u, 123u, 124u, 125u, 126u, 127u};
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < 120u; ++j) reps.push_back(70000u + j * 1039u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            ScopedFountainDiag diag;
            verify_decode_exact_ws(blk, pkts, cfg_par, 8u, true, pool8.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 120u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag.get(kDiagLastSparseSlabs) == 6u);
            REQUIRE(diag.get(kDiagLastSparseTasks) == 6u);
            REQUIRE(diag.get(kDiagLastSparseFirstW) == 64u);
            REQUIRE(diag.get(kDiagLastSparseLastW) == 33u);
        }

        // (b3) Regression T5-P1-2 + T5R2-P1-8: Explicit parallel_min_slab_bytes=128 on S=516
        //      (L=129 B) MUST preserve floor semantics (1 slab of 129 B, NOT 128 B + 1 B!),
        //      verified on BOTH Tier16 (2 parallel plane-group tasks!) AND Tier32 across BOTH
        //      Midpoint (>= 65% loss) AND Swap-Ratio C2 (50% loss)!
        {
            BlockData blk;
            blk.init(128u, 516u, 0xB202ull);
            FountainConfig cfg_128 = cfg_par;
            cfg_128.parallel_min_slab_bytes = 128u;

            for (bool tier16 : {true, false}) {
                const uint32_t rep_base = tier16 ? 256u : 70000u;
                const uint32_t rep_step = tier16 ? 257u : 1049u;
                const uint64_t exp_tasks = tier16 ? 2u : 1u;

                // High loss (Midpoint)
                {
                    std::vector<uint32_t> sys{120u, 121u, 122u, 123u, 124u, 125u, 126u, 127u};
                    std::vector<uint32_t> reps;
                    for (uint32_t j = 0u; j < 120u; ++j) reps.push_back(rep_base + j * rep_step);
                    EncodedPackets pkts;
                    encode_selected_packets(blk, sys, reps, pkts);
                    ScopedFountainDiag diag;
                    verify_decode_exact_ws(blk, pkts, cfg_128, 8u, true, pool8.parallel_for_fn(),
                                           FountainDecodeRegime::RegimeC_Sparse, true, 120u);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                    REQUIRE(diag.get(kDiagLastSparseSlabs) == 1u);
                    REQUIRE(diag.get(kDiagLastSparseTasks) == exp_tasks);
                    REQUIRE(diag.get(kDiagLastSparseFirstW) == 129u);
                    REQUIRE(diag.get(kDiagLastSparseLastW) == 129u);
                }

                // 50% loss (Swap-Ratio C2 — also verifies < 65% stays on Swap-Ratio C2!)
                {
                    std::vector<uint32_t> sys, reps;
                    for (uint32_t i = 64u; i < 128u; ++i) sys.push_back(i);
                    for (uint32_t j = 0u; j < 64u; ++j) reps.push_back(rep_base + j * (rep_step + 2u));
                    EncodedPackets pkts;
                    encode_selected_packets(blk, sys, reps, pkts);
                    ScopedFountainDiag diag;
                    verify_decode_exact_ws(blk, pkts, cfg_128, 8u, true, pool8.parallel_for_fn(),
                                           FountainDecodeRegime::RegimeC_Sparse, true, 64u);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 0u);
                    REQUIRE(diag.get(kDiagMidpointFallback) == 0u);
                    REQUIRE(diag.get(kDiagSwapRatioC2) == 1u);
                    REQUIRE(diag.get(kDiagLastSparseSlabs) == 1u);
                    REQUIRE(diag.get(kDiagLastSparseTasks) == exp_tasks);
                    REQUIRE(diag.get(kDiagLastSparseFirstW) == 129u);
                    REQUIRE(diag.get(kDiagLastSparseLastW) == 129u);
                }
            }
        }
    }

    // (c) Differential 7-ISA parity (T5-P1-10 + T5-P1-9): assert get_kernels().isa == isa,
    //     all compiled host ISAs ran, AND genuine 8T 64 B ceiling strips (slabs == 6) on S=1408/1409!
    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };
    uint32_t expected_host_isas = 0u;
    for (IsaLevel isa : all_isas) {
        if (serval::isa_supported(isa)) ++expected_host_isas;
    }
    REQUIRE(expected_host_isas >= 1u);

    FountainConfig cfg_sp_par = cfg_sp;
    cfg_sp_par.parallel_min_work_bytes = 0u;

    for (size_t s : {size_t{1408u}, size_t{1409u}}) {
        BlockData b_odd;
        b_odd.init(127u, s, 0xB300ull ^ s);
        std::vector<uint32_t> sys_o, rep_o;
        for (uint32_t i = 115u; i < 127u; ++i) sys_o.push_back(i);
        for (uint32_t j = 0u; j < 115u; ++j) rep_o.push_back(70000u + j * 1301u);
        EncodedPackets p_o;
        encode_selected_packets(b_odd, sys_o, rep_o, p_o);

        uint32_t tested = 0u;
        for (IsaLevel isa : all_isas) {
            if (!serval::isa_supported(isa)) continue;
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            REQUIRE(serval::active_isa() == isa);
            REQUIRE(serval::get_kernels().isa == isa);
            ++tested;
            ScopedFountainDiag diag;
            verify_decode_exact_ws(b_odd, p_o, cfg_sp_par, 8u, true, pool8.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 115u);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag.get(kDiagLastSparseSlabs) == 6u);
            REQUIRE(diag.get(kDiagLastSparseFirstW) == 64u);
            REQUIRE(diag.get(kDiagLastSparseLastW) == (s == 1408u ? 32u : 33u));
        }
        REQUIRE(tested == expected_host_isas);
        REQUIRE(!serval::has_forced_isa());
        REQUIRE(serval::get_kernels().isa == serval::active_isa());
    }

    // (d) Large-S multi-tile Midpoint Root-Spectrum-Bypass (S=65536, 1T & 8T) + tight custom
    //     workspace sweep verifying Midpoint-decline -> Swap-Ratio-C2 success (T5-P1-8, T5R2-P0-1)
    //     across 625a433, Wave B-1/B-2C, LP64, and ILP32, AND failed-decode zero-fallback diag
    //     (T5R2-P1-3) + untouched output on WorkspaceTooSmall!
    {
        BlockData blk64;
        blk64.init(128u, 65536u, 0xB400ull);
        std::vector<uint32_t> sys64, rep64;
        for (uint32_t i = 115u; i < 128u; ++i) sys64.push_back(i);
        for (uint32_t j = 0u; j < 115u; ++j) rep64.push_back(70000u + j * 1301u);
        EncodedPackets p64;
        encode_selected_packets(blk64, sys64, rep64, p64, pool8.parallel_for_fn());
        // Regression T5R2-P1-9: verify BOTH S=65536 (1T and 8T) calls genuinely execute Midpoint!
        {
            ScopedFountainDiag diag64;
            verify_decode_exact_ws(blk64, p64, cfg_sp, 1u, false, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 115u);
            REQUIRE(diag64.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag64.get(kDiagSwapRatioC2) == 0u);
            diag64.reset();
            verify_decode_exact_ws(blk64, p64, cfg_sp, 8u, true, pool8.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 115u);
            REQUIRE(diag64.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag64.get(kDiagSwapRatioC2) == 0u);
        }

        // Regression T5R2-P1-3: failed decode when BOTH Midpoint and Swap-Ratio fail MUST NOT
        // increment kDiagMidpointFallback! Exact Astra witness: K=e0=32, S=5, 3,648 B ws.
        {
            const uint32_t KF = 32u;
            const size_t SF = 5u;
            BlockData blk_fail;
            blk_fail.init(KF, SF, 0xB402ull);
            std::vector<uint32_t> rep_f;
            for (uint32_t j = 0u; j < KF; ++j) rep_f.push_back(69984u + j * 32u);
            EncodedPackets pf;
            encode_selected_packets(blk_fail, {}, rep_f, pf);
            std::vector<uint8_t> out_f(static_cast<size_t>(KF) * SF, 0xA5u);
            std::vector<uint8_t*> out_pf(KF);
            for (uint32_t i = 0u; i < KF; ++i) out_pf[i] = out_f.data() + static_cast<size_t>(i) * SF;

            FountainConfig cfg_fail{};
            cfg_fail.direct_cauchy_max_erasures = 0u;
            cfg_fail.residual_fastpath_max_erasures = 0u;
            cfg_fail.dense_block_min_packets = 33u;
            cfg_fail.sparse_direct_max_count = 0u;

            ScopedFountainDiag diag_f;
            ExactAlignedBuffer mem(3648u);
            Workspace ws = mem.workspace();
            FountainDecoder dec;
            REQUIRE(dec.decode_block(KF, SF, pf.ids.data(), pf.ptrs.data(), pf.lens.data(),
                                     static_cast<uint32_t>(pf.ids.size()), out_pf.data(), ws, {},
                                     cfg_fail) == Status::WorkspaceTooSmall);
            REQUIRE(diag_f.get(kDiagMidpointFallback) == 0u);
            REQUIRE(diag_f.get(kDiagMidpointBypass) == 0u);
            REQUIRE(diag_f.get(kDiagSwapRatioC2) == 0u);
            for (uint8_t byte : out_f) REQUIRE(byte == uint8_t{0xA5u});
        }

        // Regression T5R2-P0-1 (Carbon #1120 + Astra #1108):
        // Tier16 K=257, e0=168 (65.4% loss, T=512, S=1408, ET < 512 so Wave B-1's 1-FFT never
        // inflates Swap-Ratio C2!). Provides a > 100 KiB deterministic fallback window across
        // 625a433, Wave B-1/B-2C, LP64, AND ILP32!
        const uint32_t KT = 257u;
        const uint32_t ET = 168u;
        const size_t ST = 1408u;
        BlockData blk_tight;
        blk_tight.init(KT, ST, 0xB401ull);
        std::vector<uint32_t> sys_t, rep_t;
        for (uint32_t i = ET; i < KT; ++i) sys_t.push_back(i);
        for (uint32_t j = 0u; j < ET; ++j) rep_t.push_back(512u + j * 131u);  // Tier 2 (GF16)
        EncodedPackets pt;
        encode_selected_packets(blk_tight, sys_t, rep_t, pt, pool8.parallel_for_fn());
        std::vector<uint8_t> out_t(static_cast<size_t>(KT) * ST, 0u);
        std::vector<uint8_t*> out_pt(KT);
        for (uint32_t i = 0u; i < KT; ++i) out_pt[i] = out_t.data() + static_cast<size_t>(i) * ST;

        ThreadPool pool2(2u);
        FountainConfig cfg_tight = cfg_sp;
        cfg_tight.parallel_min_work_bytes = 0u;

        bool saw_small = false;
        bool saw_midpoint_fallback_ok = false;
        bool saw_midpoint_ok = false;
        ScopedFountainDiag diag;

        // Sweep from 64 KiB to 512 KiB in 4 KiB steps -> hits WorkspaceTooSmall (untouched,
        // fallback diag == 0), Midpoint decline -> Swap-Ratio C2 Ok, AND Midpoint Ok on LP64 & ILP32!
        for (size_t cap = 65536u; cap <= 524288u; cap += 4096u) {
            std::memset(out_t.data(), 0xA5u, out_t.size());
            ExactAlignedBuffer mem(cap);
            Workspace ws = mem.workspace();
            FountainDecoder dec;
            diag.reset();
            const Status st = dec.decode_block(KT, ST, pt.ids.data(), pt.ptrs.data(),
                                               pt.lens.data(), static_cast<uint32_t>(pt.ids.size()),
                                               out_pt.data(), ws, pool2.parallel_for_fn(),
                                               cfg_tight);
            if (st == Status::Ok) {
                REQUIRE(std::memcmp(out_t.data(), blk_tight.storage.data(),
                                    blk_tight.storage.size()) == 0);
                if (diag.get(kDiagMidpointFallback) == 1u && diag.get(kDiagSwapRatioC2) == 1u) {
                    REQUIRE(diag.get(kDiagMidpointBypass) == 0u);
                    saw_midpoint_fallback_ok = true;
                }
                if (diag.get(kDiagMidpointBypass) == 1u) {
                    REQUIRE(diag.get(kDiagMidpointFallback) == 0u);
                    saw_midpoint_ok = true;
                    if (saw_small && saw_midpoint_fallback_ok) {
                        break;
                    }
                }
            } else {
                REQUIRE(st == Status::WorkspaceTooSmall);
                REQUIRE(diag.get(kDiagMidpointFallback) == 0u);
                saw_small = true;
                for (uint8_t byte : out_t) REQUIRE(byte == uint8_t{0xA5u});
            }
        }
        REQUIRE(saw_small);
        REQUIRE(saw_midpoint_fallback_ok);
        REQUIRE(saw_midpoint_ok);
    }
}

void test_decode_block_sublinear_ram_proof() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecoder;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Workspace;

    std::printf("[9/14] Upgrade 3 sublinear RAM proof: 256 MiB decode_block() inside 8-16 MiB (0.03x-0.06x)...\n");

    ThreadPool pool8(8u);
    const uint32_t K = 4096u;
    const uint32_t T = 4096u;
    const size_t S = 65536u;  // 256 MiB source block!
    BlockData blk;
    blk.init(K, S, 0xD00D4096ull);

    std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0u);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

    auto verify_sublinear = [&](const EncodedPackets& pkts, size_t tight_bytes,
                                FountainDecodeRegime expected_reg) {
        for (uint32_t tc : {1u, 8u}) {
            std::memset(out.data(), 0x5Au, out.size());
            ExactAlignedBuffer mem(tight_bytes);
            Workspace ws = mem.workspace();
            FountainDecoder dec;
            const auto pfor = (tc > 1u) ? pool8.parallel_for_fn() : serval::ParallelForFn{};
            REQUIRE(dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                     static_cast<uint32_t>(pkts.ids.size()), out_ptrs.data(), ws,
                                     pfor) == Status::Ok);
            REQUIRE(dec.last_regime_used() == expected_reg);
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
        }
    };

    // (a) RegimeB_Dense (50% loss): succeeds inside 8 MiB (0.031x of 256 MiB block)!
    {
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = 2048u; i < K; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 2048u; ++j) reps.push_back(j);
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
        verify_sublinear(pkts, size_t{8u} * 1024u * 1024u, FountainDecodeRegime::RegimeB_Dense);
    }

    // (b) 2-block RegimeA_Residual (e0=128): succeeds inside 12 MiB (0.047x of 256 MiB block)!
    {
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = 128u; i < K; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 64u; ++j) reps.push_back(j);
        for (uint32_t j = 0u; j < 64u; ++j) reps.push_back(T + j);
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
        verify_sublinear(pkts, size_t{12u} * 1024u * 1024u, FountainDecodeRegime::RegimeA_Residual);
    }

    // (c) RegimeC_Sparse (99% scattered loss): succeeds inside 16 MiB (0.0625x of 256 MiB block)!
    {
        const uint32_t e0 = 4055u;
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
        SplitMix64 rng(0xD00DC0DEull);
        uint32_t cur = 0u;
        for (uint32_t j = 0u; j < e0; ++j) {
            cur += 97u + static_cast<uint32_t>(rng.next() & 7u);
            reps.push_back(cur);
        }
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
        verify_sublinear(pkts, size_t{16u} * 1024u * 1024u, FountainDecodeRegime::RegimeC_Sparse);
    }
}

void test_r2u4_l3_tile_and_4b_fusion_parity() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecoder;
    using serval::IsaLevel;
    using serval::ScopedIsaOverride;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Workspace;

    std::printf("[10/14] Wave B-2E (R2-U4): kDualGf16 L3 tile fix, 4-Boundary Fusion edges, tight-WS & 7-ISA/MT parity...\n");

    ThreadPool pool8(8u);
    ThreadPool pool4(4u);
    ThreadPool pool2(2u);

    // (a) Whitebox L3 tile width & 4-Boundary Fusion checks under exact published workspaces:
    //     - K=16384 S=1408 1T -> w_slab=256, F=1 (proves 0 silent halving on published WS!)
    //     - K=16384 S=1408 8T -> w_slab=128, F=1 (L3-safe MT budget: 8 MiB / 2 chunks = 4 MiB)
    //     - K=4096  S=1408 1T & 8T -> w_slab=256, F=1 (4 MiB / 2 chunks = 2 MiB on 8T)
    //     - K=1024/4096/16384 S=64 1T -> w_slab=64, F=0 (strictly unfused for S=64 B!)
    {
        for (uint32_t K : {1024u, 4096u, 16384u}) {
            const uint32_t e0 = K / 2u;
            std::vector<uint32_t> sys, reps;
            sys.reserve(K - e0);
            reps.reserve(e0);
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);

            // S = 64 B -> unfused w_slab == 64
            {
                BlockData blk;
                blk.init(K, 64u, 0xE100ull ^ K);
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
                FountainConfig cfg{};
                cfg.max_parallel_threads = 1u;
                ScopedFountainDiag diag;
                verify_decode_exact_ws(blk, pkts, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense, true);
                REQUIRE(diag.get(kDiagRegbCompact) == 1u);
                REQUIRE(diag.get(kDiagRegbFused4B) == 0u);
                REQUIRE(diag.get(kDiagLastCompactWSlab) == 64u);
            }

            // S = 1408 B -> 1T & 8T fused with expected L3-safe w_slab
            if (K >= 4096u) {
                BlockData blk;
                blk.init(K, 1408u, 0xE200ull ^ K);
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

                FountainConfig cfg1{};
                cfg1.max_parallel_threads = 1u;
                {
                    ScopedFountainDiag diag;
                    verify_decode_exact_ws(blk, pkts, cfg1, 1u, true, {},
                                           FountainDecodeRegime::RegimeB_Dense, true);
                    REQUIRE(diag.get(kDiagRegbCompact) == 1u);
                    REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                    REQUIRE(diag.get(kDiagLastCompactWSlab) == 256u);
                }

                FountainConfig cfg8{};
                cfg8.max_parallel_threads = 8u;
                cfg8.parallel_min_work_bytes = 0u;
                {
                    ScopedFountainDiag diag;
                    verify_decode_exact_ws(blk, pkts, cfg8, 8u, true, pool8.parallel_for_fn(),
                                           FountainDecodeRegime::RegimeB_Dense, true);
                    REQUIRE(diag.get(kDiagRegbCompact) == 1u);
                    REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                    REQUIRE(diag.get(kDiagLastCompactWSlab) == (K == 16384u ? 128u : 256u));
                }
            }
        }
    }

    // (b) Sub-64B tail-only slabs (S in {1, 7, 17, 31}) and odd-S dual-plane straddle +
    //     [w, cur_stride) tail-pad zeroing (S in {1409, 2049, 4097}) across borrowed & staged!
    {
        const uint32_t K = 1024u;
        const uint32_t e0 = 512u;
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);
        FountainConfig cfg1{};
        cfg1.max_parallel_threads = 1u;

        for (size_t s : {size_t{1u}, size_t{7u}, size_t{17u}, size_t{31u}}) {
            BlockData blk;
            blk.init(K, s, 0xE300ull ^ s);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            for (bool borrowed : {true, false}) {
                ScopedFountainDiag diag;
                verify_decode_exact_ws(blk, pkts, cfg1, 1u, borrowed, {},
                                       FountainDecodeRegime::RegimeB_Dense, true);
                REQUIRE(diag.get(kDiagRegbFused4B) == 0u);
            }
        }

        FountainConfig cfg4{};
        cfg4.max_parallel_threads = 4u;
        cfg4.parallel_min_work_bytes = 0u;
        for (size_t s : {size_t{1409u}, size_t{2049u}, size_t{4097u}}) {
            BlockData blk;
            blk.init(K, s, 0xE400ull ^ s);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            for (bool borrowed : {true, false}) {
                ScopedFountainDiag diag;
                verify_decode_exact_ws(blk, pkts, cfg1, 1u, borrowed, {},
                                       FountainDecodeRegime::RegimeB_Dense, true);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                diag.reset();
                verify_decode_exact_ws(blk, pkts, cfg4, 4u, borrowed, pool4.parallel_for_fn(),
                                       FountainDecodeRegime::RegimeB_Dense, true);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            }
        }
    }

    // (c) Structural fusion edge cases:
    //     1. Shortened K=600 (T=1024, subblock b=3 has base=768 >= K!) & K=3000 (T=4096)
    //     2. Sparse <64-row subblocks in B1 & B2 (exercising ifft_pruned_gf16(8u)) + dense + empty
    //     3. Empty L_0 subblocks (all losses in b=2 -> B4 skips b=0,1,3, uses omega16(512))
    //     4. num_sys == 0 (100% loss) across D=1, D=2, D=3 (pow2 K=1024 & non-pow2 K=1000)
    //     5. Multi-dense-block D=2 & D=3 with num_sys > 0 (borrowed & staged)
    {
        FountainConfig cfg1{};
        cfg1.max_parallel_threads = 1u;
        cfg1.residual_fastpath_max_erasures = 0u;

        // c.1: Shortened K = 600 (base=768 >= K empty subblock) & K = 3000, odd S = 1409
        for (uint32_t K : {600u, 3000u}) {
            const uint32_t e0 = K / 2u;
            std::vector<uint32_t> sys, reps;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);
            BlockData blk;
            blk.init(K, 1409u, 0xE500ull ^ K);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
            for (bool borrowed : {true, false}) {
                ScopedFountainDiag diag;
                verify_decode_exact_ws(blk, pkts, cfg1, 1u, borrowed, {},
                                       FountainDecodeRegime::RegimeB_Dense, true);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            }
        }

        // c.2: Mixed empty / <64-row pruned / partial-dense / full-256 subblocks across D=2 blocks
        {
            const uint32_t K = 1024u;
            const uint32_t T = 1024u;
            std::vector<uint32_t> sys, reps;
            // b=0: 15 survivors (<64 -> pruned), b=1: 0 survivors (empty),
            // b=2: 256 survivors (full), b=3: 100 survivors (64<=cnt<256 dense zero-fill)
            for (uint32_t i = 0u; i < 15u; ++i) sys.push_back(i * 11u);
            for (uint32_t i = 512u; i < 768u; ++i) sys.push_back(i);
            for (uint32_t i = 768u; i < 868u; ++i) sys.push_back(i);
            const uint32_t e0 = K - static_cast<uint32_t>(sys.size());  // 653
            // Block 1 (rep 0..T-1): b=0 has 20 (<64 pruned), b=1 has 0 (empty), b=2 has 256 (full),
            // b=3 has 120 (dense) -> 396 repairs.
            for (uint32_t i = 0u; i < 20u; ++i) reps.push_back(i * 9u + 3u);
            for (uint32_t i = 512u; i < 768u; ++i) reps.push_back(i);
            for (uint32_t i = 768u; i < 888u; ++i) reps.push_back(i);
            // Block 2 (rep T..2T-1): remaining 257 repairs spread across b=0 (10 pruned),
            // b=1 (247 dense), b=2/3 (empty).
            for (uint32_t i = 0u; i < 10u; ++i) reps.push_back(T + i * 17u + 5u);
            for (uint32_t i = 0u; i < e0 - 396u - 10u; ++i) reps.push_back(T + 256u + i);
            REQUIRE(sys.size() + reps.size() == K);

            BlockData blk;
            blk.init(K, 1409u, 0xE601ull);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            FountainConfig cfg_b = cfg1;
            cfg_b.dense_block_min_packets = 1u;
            for (bool borrowed : {true, false}) {
                ScopedFountainDiag diag;
                verify_decode_exact_ws(blk, pkts, cfg_b, 1u, borrowed, {},
                                       FountainDecodeRegime::RegimeB_Dense, true);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            }
        }

        // c.3: Empty L_0 subblocks — lose ONLY b=2 (512..767, e0=256), b=0,1,3 intact -> B4 skips
        //      3 of 4 subblocks and runs fft_gf16(8) on b=2 with explicit omega16(512)!
        {
            const uint32_t K = 1024u;
            std::vector<uint32_t> sys, reps;
            for (uint32_t i = 0u; i < 512u; ++i) sys.push_back(i);
            for (uint32_t i = 768u; i < 1024u; ++i) sys.push_back(i);
            for (uint32_t j = 0u; j < 256u; ++j) reps.push_back(j * 3u + 1u);
            BlockData blk;
            blk.init(K, 1408u, 0xE602ull);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            ScopedFountainDiag diag;
            verify_decode_exact_ws(blk, pkts, cfg1, 1u, true, {},
                                   FountainDecodeRegime::RegimeB_Dense, true);
            REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
        }

        // c.4: num_sys == 0 (100% systematic loss) across D=1, D=2, D=3 (pow2 K=1024 & non-pow2 K=1000)
        for (uint32_t K : {1000u, 1024u}) {
            const uint32_t T = 1024u;
            BlockData blk;
            blk.init(K, 1409u, 0xE700ull ^ K);
            for (uint32_t D : {1u, 2u, 3u}) {
                std::vector<uint32_t> reps;
                reps.reserve(K);
                for (uint32_t d = 0u; d < D; ++d) {
                    const uint32_t share = (K / D) + ((d < (K % D)) ? 1u : 0u);
                    for (uint32_t j = 0u; j < share; ++j) {
                        reps.push_back(d * T + j);
                    }
                }
                EncodedPackets pkts;
                encode_selected_packets(blk, {}, reps, pkts);
                FountainConfig cfg_b = cfg1;
                cfg_b.dense_block_min_packets = 1u;
                for (bool borrowed : {true, false}) {
                    ScopedFountainDiag diag;
                    verify_decode_exact_ws(blk, pkts, cfg_b, 1u, borrowed, {},
                                           FountainDecodeRegime::RegimeB_Dense, true);
                    // K == T && D == 1 uses the O(T log T) direct single-block fastpath (0 locators);
                    // shortened K=1000 (D=1..3) and multi-block K=1024 (D=2..3) execute 4B Fusion!
                    const bool expect_fused = !(K == T && D == 1u);
                    REQUIRE(diag.get(kDiagRegbFused4B) == (expect_fused ? 1u : 0u));
                }
            }
        }

        // c.5: Multi-dense-block D=3 with num_sys > 0
        {
            const uint32_t K = 1024u;
            const uint32_t T = 1024u;
            std::vector<uint32_t> sys, reps;
            for (uint32_t i = 0u; i < 400u; ++i) sys.push_back(i * 2u);
            for (uint32_t d = 0u; d < 3u; ++d) {
                const uint32_t share = (d < 2u) ? 208u : 208u;
                for (uint32_t j = 0u; j < share; ++j) reps.push_back(d * T + j * 4u + 1u);
            }
            BlockData blk;
            blk.init(K, 1408u, 0xE800ull);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            FountainConfig cfg_b = cfg1;
            cfg_b.dense_block_min_packets = 1u;
            for (bool borrowed : {true, false}) {
                ScopedFountainDiag diag;
                verify_decode_exact_ws(blk, pkts, cfg_b, 1u, borrowed, {},
                                       FountainDecodeRegime::RegimeB_Dense, true);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            }
        }
    }

    // (d) Tight custom workspace fallback: +192B stagger -> 0B stagger -> halved w_slab -> unfused
    //     + both metadata-level (64 KiB) and layout-level (< 1 MiB compact threshold)
    //     WorkspaceTooSmall untouched 0xA5 canaries, with bitwise-complement poisoning before
    //     every decode_block call (B2E-P1-2, B2E-P1-3, B2E-P1-4)!
    {
        const uint32_t K = 4096u;
        const size_t S = 1408u;
        BlockData blk;
        blk.init(K, S, 0xE900ull);
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = 2048u; i < K; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 2048u; ++j) reps.push_back(j);
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0u);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

        auto poison_complement = [](std::vector<uint8_t>& dst, const std::vector<uint8_t>& ref) {
            REQUIRE(dst.size() == ref.size());
            for (size_t i = 0u; i < dst.size(); ++i) {
                dst[i] = static_cast<uint8_t>(~ref[i]);
            }
        };

        FountainConfig cfg{};
        cfg.max_parallel_threads = 1u;

        // Published WS -> w_slab=256, F=1, stagger=192
        {
            poison_complement(out, blk.storage);
            const size_t pub_ws = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            ExactAlignedBuffer mem(pub_ws);
            Workspace ws = mem.workspace();
            FountainDecoder dec;
            ScopedFountainDiag diag;
            REQUIRE(dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                     K, out_ptrs.data(), ws, {}, cfg) == Status::Ok);
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            REQUIRE(diag.get(kDiagLastCompactWSlab) == 256u);
            REQUIRE(diag.get(kDiagLastCompactPlaneStagger) == 192u);
            REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
        }
        // Tight 3.0 MiB WS -> drops w_slab=256 (needs 4 MiB) to w_slab=128 (needs 2 MiB), STILL fused!
        {
            poison_complement(out, blk.storage);
            ExactAlignedBuffer mem(size_t{3u} * 1024u * 1024u);
            Workspace ws = mem.workspace();
            FountainDecoder dec;
            ScopedFountainDiag diag;
            REQUIRE(dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                     K, out_ptrs.data(), ws, {}, cfg) == Status::Ok);
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            REQUIRE(diag.get(kDiagLastCompactWSlab) == 128u);
            REQUIRE(diag.get(kDiagLastCompactPlaneStagger) == 192u);
            REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
        }
        // Tight 1.5 MiB WS -> drops to w_slab=64 (needs 1 MiB), unfused (F=0, stagger=0)!
        {
            poison_complement(out, blk.storage);
            ExactAlignedBuffer mem(size_t{1536u} * 1024u);
            Workspace ws = mem.workspace();
            FountainDecoder dec;
            ScopedFountainDiag diag;
            REQUIRE(dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                     K, out_ptrs.data(), ws, {}, cfg) == Status::Ok);
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            REQUIRE(diag.get(kDiagLastCompactWSlab) == 64u);
            REQUIRE(diag.get(kDiagLastCompactPlaneStagger) == 0u);
            REQUIRE(diag.get(kDiagRegbFused4B) == 0u);
        }
        // Metadata-level undersized (64 KiB) AND layout-level undersized (960 KiB: well past
        // hash-table/locator metadata ~250 KiB, strictly below w_slab=64 compact threshold ~1.0 MiB
        // + metadata) -> BOTH return WorkspaceTooSmall with 0xA5 output canary untouched!
        for (size_t undersized : {size_t{64u} * 1024u, size_t{960u} * 1024u}) {
            std::memset(out.data(), 0xA5u, out.size());
            ExactAlignedBuffer mem(undersized);
            Workspace ws = mem.workspace();
            FountainDecoder dec;
            ScopedFountainDiag diag;
            REQUIRE(dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                     K, out_ptrs.data(), ws, {}, cfg) == Status::WorkspaceTooSmall);
            REQUIRE(diag.get(kDiagRegbCompact) == 0u);
            for (uint8_t b : out) REQUIRE(b == uint8_t{0xA5u});
        }

        // Fine 256-byte sweep across +192B stagger -> 0B stagger -> w_slab=128 boundary on
        // K=1024 S=1408 1T, proving ALL THREE fallback states are distinctly exercised (B2E-P1-4)!
        {
            const uint32_t Ks = 1024u;
            BlockData bs;
            bs.init(Ks, 1408u, 0xE911ull);
            std::vector<uint32_t> ss, rs;
            for (uint32_t i = 512u; i < Ks; ++i) ss.push_back(i);
            for (uint32_t j = 0u; j < 512u; ++j) rs.push_back(j);
            EncodedPackets ps;
            encode_selected_packets(bs, ss, rs, ps);
            std::vector<uint8_t> os(static_cast<size_t>(Ks) * 1408u, 0u);
            std::vector<uint8_t*> ops(Ks);
            for (uint32_t i = 0u; i < Ks; ++i) ops[i] = os.data() + static_cast<size_t>(i) * 1408u;
            bool saw_256_stag192 = false;
            bool saw_256_stag0 = false;
            bool saw_128 = false;
            for (size_t cap = size_t{1040u} * 1024u; cap <= size_t{1160u} * 1024u; cap += 256u) {
                poison_complement(os, bs.storage);
                ExactAlignedBuffer mem(cap);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                ScopedFountainDiag diag;
                const Status st = dec.decode_block(Ks, 1408u, ps.ids.data(), ps.ptrs.data(),
                                                   ps.lens.data(), Ks, ops.data(), ws, {}, cfg);
                REQUIRE(st == Status::Ok);
                REQUIRE(std::memcmp(os.data(), bs.storage.data(), bs.storage.size()) == 0);
                const uint64_t w_got = diag.get(kDiagLastCompactWSlab);
                const uint64_t stag_got = diag.get(kDiagLastCompactPlaneStagger);
                const uint64_t f_got = diag.get(kDiagRegbFused4B);
                if (w_got == 256u && f_got == 1u && stag_got == 192u) {
                    saw_256_stag192 = true;
                } else if (w_got == 256u && f_got == 1u && stag_got == 0u) {
                    saw_256_stag0 = true;
                } else if (w_got == 128u && f_got == 0u && stag_got == 0u) {
                    saw_128 = true;
                }
            }
            REQUIRE(saw_256_stag192);
            REQUIRE(saw_256_stag0);
            REQUIRE(saw_128);
        }
    }

    // (e) 7-host-ISA differential parity + true 1T/2T/4T/8T (1/2/4/8-chunk!) ThreadPool parity
    //     on fused 4-Boundary path (shortened K=1000, odd S, D=2 dense blocks, sparse <64-row
    //     subblock; S=4097 dispatches 1, 2, 4, and 8 distinct fused workers per B2E-P1-5!)
    {
        const uint32_t K = 1000u;
        const uint32_t T = 1024u;
        std::vector<uint32_t> sys, reps;
        // b=0: 25 survivors (<64 pruned), b=1: 200, b=2: 180, b=3: 0 (shortened + empty)
        for (uint32_t i = 0u; i < 25u; ++i) sys.push_back(i * 10u);
        for (uint32_t i = 256u; i < 456u; ++i) sys.push_back(i);
        for (uint32_t i = 512u; i < 692u; ++i) sys.push_back(i);
        const uint32_t e0 = K - static_cast<uint32_t>(sys.size());  // 595
        for (uint32_t j = 0u; j < 300u; ++j) reps.push_back(j * 3u);
        for (uint32_t j = 0u; j < e0 - 300u; ++j) reps.push_back(T + j * 3u + 1u);

        const IsaLevel all_isas[] = {
            IsaLevel::Scalar,
            IsaLevel::Neon,
            IsaLevel::Ssse3,
            IsaLevel::Avx128,
            IsaLevel::Avx2,
            IsaLevel::Avx2Gfni,
            IsaLevel::Avx512,
            IsaLevel::Avx512Gfni,
        };
        uint32_t expected_host_isas = 0u;
        for (IsaLevel isa : all_isas) {
            if (serval::isa_supported(isa)) ++expected_host_isas;
        }
        REQUIRE(expected_host_isas >= 1u);

        FountainConfig cfg_b{};
        cfg_b.dense_block_min_packets = 1u;
        cfg_b.parallel_min_work_bytes = 0u;

        // 7-ISA differential parity at odd S = 1409 (4T)
        {
            BlockData blk;
            blk.init(K, 1409u, 0xEA00ull);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

            uint32_t tested = 0u;
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                REQUIRE(serval::get_kernels().isa == isa);
                ++tested;
                ScopedFountainDiag diag;
                verify_decode_exact_ws(blk, pkts, cfg_b, 4u, true, pool4.parallel_for_fn(),
                                       FountainDecodeRegime::RegimeB_Dense, true);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            }
            REQUIRE(tested == expected_host_isas);
            REQUIRE(!serval::has_forced_isa());
        }

        // True 1/2/4/8-worker fused ThreadPool parity at odd S = 4097 (total_width = 2050 B ->
        // compute_slab_count(2050, 256, tc) == tc for tc in {1, 2, 4, 8}, both borrowed & staged!)
        {
            BlockData blk_mt;
            blk_mt.init(K, 4097u, 0xEA41ull);
            EncodedPackets pkts_mt;
            encode_selected_packets(blk_mt, sys, reps, pkts_mt, pool8.parallel_for_fn());

            for (uint32_t tc : {1u, 2u, 4u, 8u}) {
                serval::ParallelForFn pfor =
                    (tc == 1u) ? serval::ParallelForFn{}
                               : ((tc == 2u) ? pool2.parallel_for_fn()
                                             : ((tc == 4u) ? pool4.parallel_for_fn()
                                                           : pool8.parallel_for_fn()));
                FountainConfig cfg_t = cfg_b;
                cfg_t.max_parallel_threads = tc;
                for (bool borrowed : {true, false}) {
                    ScopedFountainDiag diag;
                    verify_decode_exact_ws(blk_mt, pkts_mt, cfg_t, tc, borrowed, pfor,
                                           FountainDecodeRegime::RegimeB_Dense, true);
                    REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                    REQUIRE(diag.get(kDiagLastCompactChunks) == tc);
                }
            }
        }
    }
}

void test_r2u8_choose_regime_cost_model_sync() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecoder;
    using serval::ThreadPool;

    std::printf("[11/14] Wave B-2E (R2-U8): choose_regime unary/binary & Midpoint crossover verification...\n");

    ThreadPool pool8(8u);

    // Independent deterministic Bernoulli fixture to build realistic scattered repair ID streams
    // at 50%, 95%, and 99% loss.
    auto make_scattered_loss = [&](uint32_t K, uint32_t loss_pct,
                                   std::vector<uint32_t>& sys,
                                   std::vector<uint32_t>& reps) {
        sys.clear();
        reps.clear();
        SplitMix64 rng(0x52325538ull ^ (uint64_t(K) << 16u) ^ loss_pct);
        const uint64_t drop_thresh = (loss_pct * (uint64_t{1u} << 32u)) / 100ull;
        uint32_t pid = 0u;
        while (sys.size() + reps.size() < K) {
            const bool dropped = ((rng.next() & 0xFFFFFFFFull) < drop_thresh);
            if (!dropped) {
                if (pid < K) {
                    sys.push_back(pid);
                } else {
                    reps.push_back(pid - K);
                }
            }
            ++pid;
        }
    };

    // (a) Auto routing across K in {1024, 4096, 16384}:
    //     - 50% loss -> RegimeB_Dense
    //     - 95% & 99% scattered loss -> RegimeC_Sparse via Midpoint (kDiagMidpointBypass == 1)
    for (uint32_t K : {1024u, 4096u, 16384u}) {
        BlockData blk;
        blk.init(K, 64u, 0xF100ull ^ K);
        FountainConfig cfg_auto{};
        cfg_auto.max_parallel_threads = 8u;

        // 50% scattered -> RegB
        {
            std::vector<uint32_t> sys, reps;
            make_scattered_loss(K, 50u, sys, reps);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
            verify_decode_exact_ws(blk, pkts, cfg_auto, 8u, true, pool8.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeB_Dense, true);
        }

        // 95% & 99% scattered -> RegC (Midpoint!)
        for (uint32_t loss_pct : {95u, 99u}) {
            std::vector<uint32_t> sys, reps;
            make_scattered_loss(K, loss_pct, sys, reps);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
            ScopedFountainDiag diag;
            verify_decode_exact_ws(blk, pkts, cfg_auto, 8u, true, pool8.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true,
                                   static_cast<uint32_t>(reps.size()));
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag.get(kDiagSwapRatioC2) == 0u);
        }
    }

    // (b) Contiguous 1-block 95% loss MUST remain RegimeB_Dense (no blind high-loss override!).
    for (uint32_t K : {1024u, 4096u}) {
        BlockData blk;
        blk.init(K, 64u, 0xF200ull ^ K);
        const uint32_t e0 = (K * 95u) / 100u;
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
        FountainConfig cfg_auto{};
        verify_decode_exact_ws(blk, pkts, cfg_auto, 1u, true, {},
                               FountainDecodeRegime::RegimeB_Dense, true);
    }

    // (c) Exact boundary witnesses (B2E-P1-1, B2E-P1-6, B2E-P1-7, Wave C-4 a63-2 §A + §3.5):
    //     1. Exact root-spectrum Midpoint cost model (`estimate_midpoint_cost` with `(K + 2*e0)`
    //        scaling + per-half root-spectrum eligibility & upper-half FFT pricing):
    //        - K=512, Tier16, e0=369: `nb=14` (14 blocks) has root-spectrum Midpoint = 68,390 <
    //          72,490 (selecting RegimeC_Sparse Midpoint); `nb=10` (11 actual blocks via stride-19
    //          wrap) -> RegimeB_Dense vs `nb=11` (12 actual blocks) -> RegimeC_Sparse crossover!
    //     2. B2E-P1-7 (num_sys == 0 zero Block-0 charge): non-pow2 K=1000, `nb=11` with stride 22
    //        stays RegimeB_Dense (156,266 < 159,928 Midpoint iff block0_cost == 0; any phantom
    //        empty Block-0 charge raises cost to 160,362 > 159,928 and flips to Midpoint!), while
    //        `nb=12` crosses cleanly to RegimeC_Sparse (Midpoint)!
    //     3. B2E-P1-6 (dense_block_min_packets overrides on identical packet sets):
    //        - 1-block 100% loss: Auto -> RegB, dense_block_min_packets=1000000 -> RegC.
    //        - 14-block 100% loss: Auto -> RegC (Midpoint), dense_block_min_packets=1 -> RegB.
    {
        FountainConfig cfg_auto{};

        // c.1a: K=512, Tier16, e0=369 exact nb=10 (11 actual blocks, RegB) vs nb=11 (12 actual) & nb=14 (Midpoint 68,390 < 72,490)
        {
            const uint32_t K = 512u;
            const uint32_t e0 = 369u;
            BlockData blk;
            blk.init(K, 64u, 0xF310ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            for (uint32_t nb : {10u, 11u, 14u}) {
                std::vector<uint32_t> reps;
                reps.reserve(e0);
                for (uint32_t i = 0u; i < e0; ++i) {
                    reps.push_back(512u * (i % nb) + 19u * (i / nb));
                }
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts);
                ScopedFountainDiag diag;
                if (nb == 10u) {
                    verify_decode_exact_ws(blk, pkts, cfg_auto, 1u, true, {},
                                           FountainDecodeRegime::RegimeB_Dense, true);
                } else {
                    verify_decode_exact_ws(blk, pkts, cfg_auto, 1u, true, {},
                                           FountainDecodeRegime::RegimeC_Sparse, true, e0);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                }
            }
        }

        // c.2 & c.3: Non-pow2 K=1000 num_sys == 0 (bypasses e0==K==T shortcut)
        const uint32_t K = 1000u;
        const uint32_t T = 1024u;
        BlockData blk;
        blk.init(K, 64u, 0xF300ull);

        // Contiguous 1-block 100% loss: Auto -> RegB, explicit override -> RegC
        {
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < K; ++j) reps.push_back(j);
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts);
            verify_decode_exact_ws(blk, pkts, cfg_auto, 1u, true, {},
                                   FountainDecodeRegime::RegimeB_Dense, true);
            FountainConfig cfg_force_c{};
            cfg_force_c.dense_block_min_packets = 1000000u;
            verify_decode_exact_ws(blk, pkts, cfg_force_c, 1u, true, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, K);
        }

        // B2E-P1-7: nb=11 stride-22 boundary num_sys == 0 (156,266 < 159,928 Midpoint iff
        //           block0_cost == 0; phantom Block-0 charge => 160,362 > 159,928 flips it!)
        //           vs nb=12 crossing cleanly to RegimeC_Sparse (Midpoint).
        {
            std::vector<uint32_t> reps11;
            reps11.reserve(K);
            for (uint32_t i = 0u; i < K; ++i) {
                reps11.push_back(T * (i % 11u) + 22u * (i / 11u));
            }
            EncodedPackets pkts11;
            encode_selected_packets(blk, {}, reps11, pkts11, pool8.parallel_for_fn());
            verify_decode_exact_ws(blk, pkts11, cfg_auto, 1u, true, {},
                                   FountainDecodeRegime::RegimeB_Dense, true);

            std::vector<uint32_t> reps12;
            reps12.reserve(K);
            for (uint32_t i = 0u; i < K; ++i) {
                reps12.push_back(T * (i % 12u) + 22u * (i / 12u));
            }
            EncodedPackets pkts12;
            encode_selected_packets(blk, {}, reps12, pkts12, pool8.parallel_for_fn());
            ScopedFountainDiag diag;
            verify_decode_exact_ws(blk, pkts12, cfg_auto, 1u, true, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, K);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
        }

        // B2E-P1-6: 14-block num_sys == 0 on IDENTICAL packet set:
        //   Auto -> RegC (Midpoint), dense_block_min_packets=1 -> RegB!
        {
            std::vector<uint32_t> reps14;
            reps14.reserve(K);
            for (uint32_t i = 0u; i < K; ++i) {
                reps14.push_back(T * (i % 14u) + 13u * (i / 14u));
            }
            EncodedPackets pkts14;
            encode_selected_packets(blk, {}, reps14, pkts14, pool8.parallel_for_fn());
            {
                ScopedFountainDiag diag;
                verify_decode_exact_ws(blk, pkts14, cfg_auto, 1u, true, {},
                                       FountainDecodeRegime::RegimeC_Sparse, true, K);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            }
            FountainConfig cfg_force_b{};
            cfg_force_b.dense_block_min_packets = 1u;
            verify_decode_exact_ws(blk, pkts14, cfg_force_b, 1u, true, {},
                                   FountainDecodeRegime::RegimeB_Dense, true);
        }

        // Scattered 1-per-block 100% loss (1000 distinct blocks) -> Auto RegC (Midpoint)
        {
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < K; ++j) reps.push_back(j * T);
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts, pool8.parallel_for_fn());
            ScopedFountainDiag diag;
            verify_decode_exact_ws(blk, pkts, cfg_auto, 1u, true, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, K);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
        }
    }
}

void test_wave_b3d_decode_block_stateless() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecoder;
    using serval::FountainDecodeStats;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Tier;
    using serval::Workspace;

    std::printf("[12/14] Wave B-3D: decode_block_stateless parity, exact rewind, error atomicity & 8T TSan stress...\n");

    auto stats_equal = [](const FountainDecodeStats& a, const FountainDecodeStats& b) noexcept -> bool {
        return a.regime == b.regime && a.active_tier == b.active_tier && a.k == b.k &&
               a.domain_t == b.domain_t && a.lost_source_count == b.lost_source_count &&
               a.repair_used_count == b.repair_used_count &&
               a.dense_block_count == b.dense_block_count &&
               a.sparse_repair_count == b.sparse_repair_count && a.max_coord == b.max_coord;
    };

    auto poison_complement = [](std::vector<uint8_t>& dst, const std::vector<uint8_t>& ref) {
        REQUIRE(dst.size() == ref.size());
        for (size_t i = 0u; i < dst.size(); ++i) {
            dst[i] = static_cast<uint8_t>(~ref[i]);
        }
    };

    struct StatelessCase {
        BlockData blk;
        EncodedPackets pkts;
        FountainConfig cfg{};
        FountainDecodeStats ref_stats{};
        FountainDecodeRegime expected_regime = FountainDecodeRegime::None;
    };

    ThreadPool pool4(4u);

    // Prepare 6 fixtures spanning all 6 regimes & all 3 tiers (including odd-S fused 4B & Tier32 Midpoint)
    std::vector<StatelessCase> cases(6u);
    {
        // Case 0: ZeroLoss (K=64, S=1408, Tier 8)
        cases[0].blk.init(64u, 1408u, 0x3D00ull);
        std::vector<uint32_t> sys;
        for (uint32_t i = 0u; i < 64u; ++i) sys.push_back(i);
        encode_selected_packets(cases[0].blk, sys, {}, cases[0].pkts);
        cases[0].expected_regime = FountainDecodeRegime::ZeroLoss;

        // Case 1: RegimeA_Direct (K=64, S=1409, e0=6 <= tau_direct=8 across all ISAs, Tier 8)
        cases[1].blk.init(64u, 1409u, 0x3D01ull);
        sys.clear();
        std::vector<uint32_t> reps;
        for (uint32_t i = 6u; i < 64u; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 6u; ++j) reps.push_back(j * 3u);
        encode_selected_packets(cases[1].blk, sys, reps, cases[1].pkts);
        cases[1].expected_regime = FountainDecodeRegime::RegimeA_Direct;

        // Case 2: RegimeA_Residual (K=1024, S=1408, e0=64, Tier 16)
        cases[2].blk.init(1024u, 1408u, 0x3D02ull);
        sys.clear();
        reps.clear();
        for (uint32_t i = 64u; i < 1024u; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 64u; ++j) reps.push_back(j);
        encode_selected_packets(cases[2].blk, sys, reps, cases[2].pkts, pool4.parallel_for_fn());
        cases[2].expected_regime = FountainDecodeRegime::RegimeA_Residual;

        // Case 3: RegimeB_Dense (K=1024, S=1409 odd-S, 50% loss -> Tier 16 fused 4-Boundary!)
        cases[3].blk.init(1024u, 1409u, 0x3D03ull);
        sys.clear();
        reps.clear();
        for (uint32_t i = 512u; i < 1024u; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 512u; ++j) reps.push_back(j);
        encode_selected_packets(cases[3].blk, sys, reps, cases[3].pkts, pool4.parallel_for_fn());
        cases[3].expected_regime = FountainDecodeRegime::RegimeB_Dense;

        // Case 4: RegimeBC_Hybrid (K=256, S=1409, 1 dense block + 6 scattered sparse repairs)
        cases[4].blk.init(256u, 1409u, 0x3D04ull);
        sys.clear();
        reps.clear();
        for (uint32_t i = 100u; i < 256u; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 94u; ++j) reps.push_back(j);
        for (uint32_t j = 0u; j < 6u; ++j) reps.push_back(256u * (3u + j * 5u) + j);
        encode_selected_packets(cases[4].blk, sys, reps, cases[4].pkts);
        cases[4].cfg.residual_fastpath_max_erasures = 0u;
        cases[4].cfg.dense_block_min_packets = 8u;
        cases[4].expected_regime = FountainDecodeRegime::RegimeBC_Hybrid;

        // Case 5: RegimeC_Sparse (K=128, S=1409, 90% loss Tier 32 coord >= 70000 -> Midpoint!)
        cases[5].blk.init(128u, 1409u, 0x3D05ull);
        sys.clear();
        reps.clear();
        for (uint32_t i = 115u; i < 128u; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < 115u; ++j) reps.push_back(70000u + j * 1301u);
        encode_selected_packets(cases[5].blk, sys, reps, cases[5].pkts);
        cases[5].cfg.direct_cauchy_max_erasures = 0u;
        cases[5].cfg.residual_fastpath_max_erasures = 0u;
        cases[5].cfg.dense_block_min_packets = 256u;
        cases[5].cfg.sparse_direct_max_count = 0u;
        cases[5].expected_regime = FountainDecodeRegime::RegimeC_Sparse;
    }

    // (a) Bit-exact & full-stats parity vs member decode_block() across all 6 regimes +
    //     nullable out_stats, nullable packet_lens, nullable surviving out_src_ptrs, exact-0-slack WS,
    //     in-place survivor aliasing, and shifted cross-row survivor overlap cycle!
    for (auto& c : cases) {
        const uint32_t K = c.blk.K;
        const size_t S = c.blk.S;
        const size_t req = FountainDecoder::required_workspace_bytes(K, S, c.cfg, 1u);
        REQUIRE(req > 0u);

        // Reference via member decode_block()
        std::vector<uint8_t> out_mem(static_cast<size_t>(K) * S, 0u);
        poison_complement(out_mem, c.blk.storage);
        std::vector<uint8_t*> out_mem_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_mem_ptrs[i] = out_mem.data() + static_cast<size_t>(i) * S;
        {
            ExactAlignedBuffer mem(req);
            Workspace ws = mem.workspace();
            FountainDecoder dec;
            REQUIRE(dec.decode_block(K, S, c.pkts.ids.data(), c.pkts.ptrs.data(),
                                     c.pkts.lens.data(), static_cast<uint32_t>(c.pkts.ids.size()),
                                     out_mem_ptrs.data(), ws, {}, c.cfg) == Status::Ok);
            REQUIRE(dec.initialized());
            REQUIRE(!dec.can_decode());
            REQUIRE(ws.used() > 0u);  // Member decode_block retains inspectable state_
            c.ref_stats = dec.last_stats();
            REQUIRE(c.ref_stats.regime == c.expected_regime);
            REQUIRE(std::memcmp(out_mem.data(), c.blk.storage.data(), c.blk.storage.size()) == 0);
        }

        // Exact-0-slack decode_block_stateless with out_stats != nullptr & out_stats == nullptr
        std::vector<uint8_t> out_st(static_cast<size_t>(K) * S, 0u);
        std::vector<uint8_t*> out_st_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_st_ptrs[i] = out_st.data() + static_cast<size_t>(i) * S;
        {
            ExactAlignedBuffer mem(req);
            Workspace ws = mem.workspace();
            const uint64_t gen0 = ws.mark().generation;
            poison_complement(out_st, c.blk.storage);
            FountainDecodeStats got_stats{};
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                        static_cast<uint32_t>(c.pkts.ids.size()), out_st_ptrs.data(), ws, {},
                        c.cfg, &got_stats) == Status::Ok);
            REQUIRE(ws.used() == 0u);
            REQUIRE(ws.mark().generation == gen0);
            REQUIRE(stats_equal(got_stats, c.ref_stats));
            REQUIRE(std::memcmp(out_st.data(), c.blk.storage.data(), c.blk.storage.size()) == 0);

            // Second call on SAME exact ws with out_stats == nullptr and packet_lens == nullptr
            poison_complement(out_st, c.blk.storage);
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), nullptr,
                        static_cast<uint32_t>(c.pkts.ids.size()), out_st_ptrs.data(), ws, {},
                        c.cfg, nullptr) == Status::Ok);
            REQUIRE(ws.used() == 0u);
            REQUIRE(ws.mark().generation == gen0);
            REQUIRE(std::memcmp(out_st.data(), c.blk.storage.data(), c.blk.storage.size()) == 0);
        }
    }

    // Nullable surviving-source out_src_ptrs[s], in-place aliasing & shifted overlap cycle
    {
        const auto& c = cases[1];  // K=64, S=1409, surviving 6..63, lost 0..5
        const uint32_t K = c.blk.K;
        const size_t S = c.blk.S;
        const size_t req = FountainDecoder::required_workspace_bytes(K, S, c.cfg, 1u);
        ExactAlignedBuffer mem(req);
        Workspace ws = mem.workspace();

        // Null surviving output pointers -> only lost 0..5 written, surviving 6..63 untouched
        std::vector<uint8_t> out_lost(static_cast<size_t>(K) * S, uint8_t{0x77u});
        std::vector<uint8_t*> ptrs_null_surv(K, nullptr);
        for (uint32_t l = 0u; l < 6u; ++l) {
            ptrs_null_surv[l] = out_lost.data() + static_cast<size_t>(l) * S;
        }
        FountainDecodeStats st{};
        REQUIRE(FountainDecoder::decode_block_stateless(
                    K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                    static_cast<uint32_t>(c.pkts.ids.size()), ptrs_null_surv.data(), ws, {},
                    c.cfg, &st) == Status::Ok);
        REQUIRE(ws.used() == 0u);
        REQUIRE(stats_equal(st, c.ref_stats));
        REQUIRE(std::memcmp(out_lost.data(), c.blk.storage.data(), size_t{6u} * S) == 0);
        for (size_t i = size_t{6u} * S; i < out_lost.size(); ++i) {
            REQUIRE(out_lost[i] == uint8_t{0x77u});
        }

        // Shifted cross-row survivor overlap cycle ({6, 7} -> {7, 6}) + in-place alias (8..63)
        std::vector<uint8_t> shared_buf(c.blk.storage);
        std::memset(shared_buf.data(), 0xEEu, size_t{6u} * S);  // erase 0..5
        std::vector<const uint8_t*> in_ptrs = c.pkts.ptrs;
        // pkts.ids[0..57] are surviving sources 6..63
        for (uint32_t idx = 0u; idx < 58u; ++idx) {
            const uint32_t sid = c.pkts.ids[idx];
            REQUIRE(sid == 6u + idx);
            in_ptrs[idx] = shared_buf.data() + static_cast<size_t>(sid) * S;
        }
        // Swap rows 6 and 7 in input -> cross-row swap cycle when writing back to canonical slots!
        std::vector<uint8_t> tmp6(S);
        std::memcpy(tmp6.data(), shared_buf.data() + size_t{6u} * S, S);
        std::memcpy(shared_buf.data() + size_t{6u} * S, shared_buf.data() + size_t{7u} * S, S);
        std::memcpy(shared_buf.data() + size_t{7u} * S, tmp6.data(), S);
        in_ptrs[0] = shared_buf.data() + size_t{7u} * S;  // sid=6 currently lives at slot 7
        in_ptrs[1] = shared_buf.data() + size_t{6u} * S;  // sid=7 currently lives at slot 6

        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = shared_buf.data() + static_cast<size_t>(i) * S;
        REQUIRE(FountainDecoder::decode_block_stateless(
                    K, S, c.pkts.ids.data(), in_ptrs.data(), c.pkts.lens.data(),
                    static_cast<uint32_t>(c.pkts.ids.size()), out_ptrs.data(), ws, {},
                    c.cfg, &st) == Status::Ok);
        REQUIRE(ws.used() == 0u);
        REQUIRE(std::memcmp(shared_buf.data(), c.blk.storage.data(), c.blk.storage.size()) == 0);
    }

    // (b) Non-64B-aligned prefix preservation + 20-iteration loop reuse WITHOUT ws.reset()
    //     + (c) All 6 error statuses leaving *out_stats, outputs, and prefix 100% untouched!
    {
        size_t max_req = 0u;
        for (const auto& c : cases) {
            max_req = std::max(max_req,
                               FountainDecoder::required_workspace_bytes(c.blk.K, c.blk.S, c.cfg, 1u));
        }
        constexpr size_t kPrefixLen = 193u;  // Deliberately non-64B-aligned!
        ExactAlignedBuffer mem(max_req + size_t{4096u});
        Workspace ws = mem.workspace();
        uint8_t* const prefix = ws.alloc<uint8_t>(kPrefixLen);
        REQUIRE(prefix != nullptr);
        std::memset(prefix, 0xC3u, kPrefixLen);
        const size_t entry_used = ws.used();
        const uint64_t entry_gen = ws.mark().generation;
        REQUIRE(entry_used == kPrefixLen);

        auto check_prefix_and_rewind = [&]() {
            REQUIRE(ws.used() == entry_used);
            REQUIRE(ws.mark().generation == entry_gen);
            for (size_t i = 0u; i < kPrefixLen; ++i) {
                REQUIRE(prefix[i] == uint8_t{0xC3u});
            }
        };

        // 20 consecutive calls reusing ONE ws with non-zero prefix
        for (uint32_t iter = 0u; iter < 20u; ++iter) {
            const auto& c = cases[iter % cases.size()];
            const uint32_t K = c.blk.K;
            const size_t S = c.blk.S;
            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0u);
            poison_complement(out, c.blk.storage);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
            FountainDecodeStats st{};
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                        static_cast<uint32_t>(c.pkts.ids.size()), out_ptrs.data(), ws, {},
                        c.cfg, &st) == Status::Ok);
            check_prefix_and_rewind();
            REQUIRE(stats_equal(st, c.ref_stats));
            REQUIRE(std::memcmp(out.data(), c.blk.storage.data(), c.blk.storage.size()) == 0);
        }

        // Error-path atomicity across all 6 error statuses
        const auto& c = cases[1];  // K=64, S=1409
        const uint32_t K = c.blk.K;
        const size_t S = c.blk.S;
        std::vector<uint8_t> out(static_cast<size_t>(K) * S, uint8_t{0xA5u});
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

        FountainDecodeStats sentinel{};
        sentinel.regime = FountainDecodeRegime::RegimeBC_Hybrid;
        sentinel.active_tier = Tier::Tier32;
        sentinel.k = 0xDEADBEEFu;
        sentinel.domain_t = 0xCAFEBABEu;
        sentinel.lost_source_count = 111u;
        sentinel.repair_used_count = 222u;
        sentinel.dense_block_count = 333u;
        sentinel.sparse_repair_count = 444u;
        sentinel.max_coord = 0x12345678u;

        auto verify_error = [&](Status got, Status expected, const FountainDecodeStats& st_after) {
            REQUIRE(got == expected);
            REQUIRE(stats_equal(st_after, sentinel));
            check_prefix_and_rewind();
            for (uint8_t b : out) REQUIRE(b == uint8_t{0xA5u});
        };

        // 1. InvalidArgument (K==0, out_src_ptrs==nullptr, packet_ptrs[0]==nullptr)
        {
            FountainDecodeStats st = sentinel;
            verify_error(FountainDecoder::decode_block_stateless(
                             0u, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                             K, out_ptrs.data(), ws, {}, c.cfg, &st),
                         Status::InvalidArgument, st);
            verify_error(FountainDecoder::decode_block_stateless(
                             K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                             K, nullptr, ws, {}, c.cfg, &st),
                         Status::InvalidArgument, st);
            std::vector<const uint8_t*> bad_ptrs = c.pkts.ptrs;
            bad_ptrs[0] = nullptr;
            verify_error(FountainDecoder::decode_block_stateless(
                             K, S, c.pkts.ids.data(), bad_ptrs.data(), c.pkts.lens.data(),
                             K, out_ptrs.data(), ws, {}, c.cfg, &st),
                         Status::InvalidArgument, st);
        }
        // 2. InvalidSize (S==0, wrong packet_lens[0])
        {
            FountainDecodeStats st = sentinel;
            verify_error(FountainDecoder::decode_block_stateless(
                             K, 0u, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                             K, out_ptrs.data(), ws, {}, c.cfg, &st),
                         Status::InvalidArgument, st);
            std::vector<size_t> bad_lens = c.pkts.lens;
            bad_lens[0] = S - 1u;
            verify_error(FountainDecoder::decode_block_stateless(
                             K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), bad_lens.data(),
                             K, out_ptrs.data(), ws, {}, c.cfg, &st),
                         Status::InvalidSize, st);
        }
        // 3. DuplicatePacket (duplicate source & duplicate repair)
        {
            FountainDecodeStats st = sentinel;
            std::vector<uint32_t> dup_src = c.pkts.ids;
            dup_src[1] = dup_src[0];
            verify_error(FountainDecoder::decode_block_stateless(
                             K, S, dup_src.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                             K, out_ptrs.data(), ws, {}, c.cfg, &st),
                         Status::DuplicatePacket, st);
            std::vector<uint32_t> dup_rep = c.pkts.ids;
            dup_rep[K - 1u] = dup_rep[K - 2u];
            verify_error(FountainDecoder::decode_block_stateless(
                             K, S, dup_rep.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                             K, out_ptrs.data(), ws, {}, c.cfg, &st),
                         Status::DuplicatePacket, st);
        }
        // 4. CapacityExceeded (coord >= 2^32)
        {
            FountainDecodeStats st = sentinel;
            // Shortened K=65 (T=128): pid = 0xFFFFFFFF -> coord64 = 128 + (0xFFFFFFFF - 65) >= 2^32!
            BlockData blk65;
            blk65.init(65u, 64u, 0x3D65ull);
            std::vector<uint32_t> ids65(65u);
            std::vector<const uint8_t*> ptrs65(65u);
            std::vector<size_t> lens65(65u, 64u);
            for (uint32_t i = 0u; i < 64u; ++i) {
                ids65[i] = i;
                ptrs65[i] = blk65.ptrs[i];
            }
            ids65[64] = 0xFFFFFFFFu;
            ptrs65[64] = blk65.ptrs[0];
            std::vector<uint8_t> out65(size_t{65u} * 64u, uint8_t{0xA5u});
            std::vector<uint8_t*> out_p65(65u);
            for (uint32_t i = 0u; i < 65u; ++i) {
                out_p65[i] = out65.data() + static_cast<size_t>(i) * 64u;
            }
            REQUIRE(FountainDecoder::decode_block_stateless(
                        65u, 64u, ids65.data(), ptrs65.data(), lens65.data(),
                        65u, out_p65.data(), ws, {}, FountainConfig{}, &st) ==
                    Status::CapacityExceeded);
            REQUIRE(stats_equal(st, sentinel));
            check_prefix_and_rewind();
            for (uint8_t b : out65) REQUIRE(b == uint8_t{0xA5u});
        }
        // 5. NeedMorePackets (packet_count == K - 1 and packet_count == 0)
        {
            FountainDecodeStats st = sentinel;
            verify_error(FountainDecoder::decode_block_stateless(
                             K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                             K - 1u, out_ptrs.data(), ws, {}, c.cfg, &st),
                         Status::NeedMorePackets, st);
            verify_error(FountainDecoder::decode_block_stateless(
                             K, S, nullptr, nullptr, nullptr, 0u, out_ptrs.data(), ws, {},
                             c.cfg, &st),
                         Status::NeedMorePackets, st);
        }
        // 6. WorkspaceTooSmall (empty Workspace{}, init-stage tiny WS, AND mid-solve undersized WS)
        {
            FountainDecodeStats st = sentinel;
            Workspace empty_ws{};
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                        K, out_ptrs.data(), empty_ws, {}, c.cfg, &st) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(empty_ws.used() == 0u);
            REQUIRE(stats_equal(st, sentinel));
            for (uint8_t b : out) REQUIRE(b == uint8_t{0xA5u});

            // Also confirm out_stats == nullptr on error paths never dereferences
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                        K, out_ptrs.data(), empty_ws, {}, c.cfg, nullptr) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(FountainDecoder::decode_block_stateless(
                        0u, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                        K, out_ptrs.data(), ws, {}, c.cfg, nullptr) ==
                    Status::InvalidArgument);
            check_prefix_and_rewind();

            // Init-stage WorkspaceTooSmall with 77 B non-aligned prefix
            ExactAlignedBuffer tiny_mem(size_t{1024u});
            Workspace tiny_ws = tiny_mem.workspace();
            uint8_t* const tprefix = tiny_ws.alloc<uint8_t>(77u);
            REQUIRE(tprefix != nullptr);
            std::memset(tprefix, 0x5Cu, 77u);
            const uint64_t tgen = tiny_ws.mark().generation;
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                        K, out_ptrs.data(), tiny_ws, {}, c.cfg, &st) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(tiny_ws.used() == 77u);
            REQUIRE(tiny_ws.mark().generation == tgen);
            for (size_t i = 0u; i < 77u; ++i) REQUIRE(tprefix[i] == uint8_t{0x5Cu});
            REQUIRE(stats_equal(st, sentinel));
            for (uint8_t b : out) REQUIRE(b == uint8_t{0xA5u});

            // Mid-solve WorkspaceTooSmall on K=1024, S=1409 RegimeB_Dense (passes init, fails in solve!)
            const auto& c3 = cases[3];
            std::vector<uint8_t> out3(static_cast<size_t>(c3.blk.K) * c3.blk.S, uint8_t{0xA5u});
            std::vector<uint8_t*> out3_ptrs(c3.blk.K);
            for (uint32_t i = 0u; i < c3.blk.K; ++i) {
                out3_ptrs[i] = out3.data() + static_cast<size_t>(i) * c3.blk.S;
            }
            ExactAlignedBuffer small_mem(size_t{64u} * 1024u);
            Workspace small_ws = small_mem.workspace();
            uint8_t* const sprefix = small_ws.alloc<uint8_t>(77u);
            REQUIRE(sprefix != nullptr);
            std::memset(sprefix, 0x5Cu, 77u);
            const uint64_t sgen = small_ws.mark().generation;
            REQUIRE(FountainDecoder::decode_block_stateless(
                        c3.blk.K, c3.blk.S, c3.pkts.ids.data(), c3.pkts.ptrs.data(),
                        c3.pkts.lens.data(), c3.blk.K, out3_ptrs.data(), small_ws, {}, c3.cfg,
                        &st) == Status::WorkspaceTooSmall);
            REQUIRE(small_ws.used() == 77u);
            REQUIRE(small_ws.mark().generation == sgen);
            for (size_t i = 0u; i < 77u; ++i) REQUIRE(sprefix[i] == uint8_t{0x5Cu});
            REQUIRE(stats_equal(st, sentinel));
            for (uint8_t b : out3) REQUIRE(b == uint8_t{0xA5u});
        }
    }

    // (d) 8-thread concurrent Clang TSan stress:
    //     1) 8 threads with independent per-thread Workspaces (1T per thread, 12 rounds each)
    //     2) 8 threads sharing ONE 4-thread ThreadPool::parallel_for_fn() (8 rounds each)
    {
        const uint32_t stress_indices[4] = {0u, 1u, 3u, 5u};  // ZeroLoss, RegA, RegB(4B), RegC(Midpoint)
        auto run_concurrent_stress = [&](bool share_pool, uint32_t rounds_per_thread) {
            constexpr uint32_t kThreads = 8u;
            std::vector<std::thread> threads;
            threads.reserve(kThreads);
            for (uint32_t tid = 0u; tid < kThreads; ++tid) {
                threads.emplace_back([&, tid]() {
                    const uint32_t ws_t = share_pool ? 4u : 1u;
                    size_t req_max = 0u;
                    for (uint32_t ci : stress_indices) {
                        const auto& c = cases[ci];
                        req_max = std::max(
                            req_max,
                            FountainDecoder::required_workspace_bytes(c.blk.K, c.blk.S, c.cfg, ws_t));
                    }
                    constexpr size_t kPfx = 193u;
                    ExactAlignedBuffer mem(req_max + size_t{4096u});
                    Workspace ws = mem.workspace();
                    uint8_t* const pfx = ws.alloc<uint8_t>(kPfx);
                    REQUIRE(pfx != nullptr);
                    const uint8_t tag = static_cast<uint8_t>(0xB0u + tid);
                    std::memset(pfx, tag, kPfx);
                    const size_t entry_used = ws.used();
                    const uint64_t entry_gen = ws.mark().generation;
                    const serval::ParallelForFn pfor =
                        share_pool ? pool4.parallel_for_fn() : serval::ParallelForFn{};

                    for (uint32_t r = 0u; r < rounds_per_thread; ++r) {
                        const auto& c = cases[stress_indices[(tid + r) & 3u]];
                        const uint32_t K = c.blk.K;
                        const size_t S = c.blk.S;
                        FountainConfig rcfg = c.cfg;
                        rcfg.max_parallel_threads = ws_t;
                        if (share_pool) {
                            rcfg.parallel_min_work_bytes = 0u;
                        }
                        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0u);
                        poison_complement(out, c.blk.storage);
                        std::vector<uint8_t*> out_ptrs(K);
                        for (uint32_t i = 0u; i < K; ++i) {
                            out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                        }
                        FountainDecodeStats st{};
                        const Status rc = FountainDecoder::decode_block_stateless(
                            K, S, c.pkts.ids.data(), c.pkts.ptrs.data(), c.pkts.lens.data(),
                            static_cast<uint32_t>(c.pkts.ids.size()), out_ptrs.data(), ws, pfor,
                            rcfg, &st);
                        REQUIRE(rc == Status::Ok);
                        REQUIRE(ws.used() == entry_used);
                        REQUIRE(ws.mark().generation == entry_gen);
                        REQUIRE(stats_equal(st, c.ref_stats));
                        REQUIRE(std::memcmp(out.data(), c.blk.storage.data(), c.blk.storage.size()) ==
                                0);
                        for (size_t i = 0u; i < kPfx; ++i) {
                            REQUIRE(pfx[i] == tag);
                        }
                    }
                });
            }
            for (auto& th : threads) {
                th.join();
            }
        };

        run_concurrent_stress(/*share_pool=*/false, /*rounds_per_thread=*/12u);
        run_concurrent_stress(/*share_pool=*/true, /*rounds_per_thread=*/8u);
    }
}

void test_wave_c2_m1_pgo2_pgo3() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecoder;
    using serval::FountainDecodeStats;
    using serval::IsaLevel;
    using serval::ScopedIsaOverride;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Workspace;

    std::printf("[13/14] Wave C-2 Phase 3A ([M1-PGO-2] & [M1-PGO-3]): 0xCC-poisoned 7-ISA & MT verification...\n");

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };
    uint32_t expected_host_isas = 0u;
    for (IsaLevel isa : all_isas) {
        if (serval::isa_supported(isa)) ++expected_host_isas;
    }
    REQUIRE(expected_host_isas >= 1u);

    ThreadPool pool4(4u);

    auto is_gfni_isa = [](IsaLevel isa) noexcept -> bool {
        return isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx512Gfni;
    };

    auto verify_poisoned_decode = [&](const BlockData& blk,
                                      const EncodedPackets& pkts,
                                      const FountainConfig& cfg,
                                      uint32_t ws_threads,
                                      bool borrowed,
                                      serval::ParallelForFn pfor,
                                      FountainDecodeRegime expected_regime) {
        const size_t req = FountainDecoder::required_workspace_bytes(blk.K, blk.S, cfg, ws_threads);
        REQUIRE(req > 0u);
        ExactAlignedBuffer mem(req);
        REQUIRE(mem.ptr != nullptr);
        // Poison EVERY byte of the external arena with 0xCC before decode!
        std::memset(mem.ptr, 0xCC, mem.bytes);
        Workspace ws = mem.workspace();

        std::vector<uint8_t> out(blk.storage.size());
        for (size_t i = 0u; i < out.size(); ++i) {
            out[i] = static_cast<uint8_t>(~blk.storage[i]);
        }
        std::vector<uint8_t*> out_ptrs(blk.K);
        for (uint32_t i = 0u; i < blk.K; ++i) {
            out_ptrs[i] = out.data() + static_cast<size_t>(i) * blk.S;
        }

        FountainDecodeStats stats{};
        if (borrowed) {
            REQUIRE(FountainDecoder::decode_block_stateless(
                        blk.K, blk.S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                        static_cast<uint32_t>(pkts.ids.size()), out_ptrs.data(), ws, pfor, cfg,
                        &stats) == Status::Ok);
            REQUIRE(ws.used() == 0u);
        } else {
            FountainDecoder dec;
            REQUIRE(dec.reset(blk.K, blk.S, ws, cfg) == Status::Ok);
            for (size_t i = 0u; i < pkts.ids.size(); ++i) {
                REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
            }
            REQUIRE(dec.decode(out_ptrs.data(), pfor) == Status::Ok);
            stats = dec.last_stats();
        }
        REQUIRE(stats.regime == expected_regime);
        REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
    };

    // Helper: build surviving_sys complementary to a sorted list of lost indices
    auto complement_sys = [](uint32_t K, const std::vector<uint32_t>& lost) {
        std::vector<uint8_t> is_lost(K, 0u);
        for (uint32_t l : lost) is_lost[l] = 1u;
        std::vector<uint32_t> sys;
        sys.reserve(K - lost.size());
        for (uint32_t i = 0u; i < K; ++i) {
            if (!is_lost[i]) sys.push_back(i);
        }
        return sys;
    };

    // ------------------------------------------------------------------------
    // Part 1: [M1-PGO-2] R2-U4 B2/B3 Mask-Aware Pruned Upper GF(2^8) IFFT
    // ------------------------------------------------------------------------

    // 1a. Sparse single-last-subblock ONLY (subblock M_top-1 = 15 live at K=4096)
    //     Guards Astra #1300 Safeguard 1 (valid_count = last_live + 1, NEVER popcount!).
    //     Tests trailing 192 B slab (S=1408) AND odd-S tail pad (S=1409) on 0xCC-poisoned arenas
    //     across ALL 7 host ISAs!
    for (size_t S : {size_t{1408u}, size_t{1409u}}) {
        const uint32_t K = 4096u;
        BlockData blk;
        blk.init(K, S, 0xC210ull ^ S);
        // Scatter 200 lost indices across 200 distinct 16-row groups so !use_fft_targets -> fused_4b!
        std::vector<uint32_t> lost;
        lost.reserve(200u);
        for (uint32_t i = 0u; i < 200u; ++i) lost.push_back(i * 20u);
        const std::vector<uint32_t> sys = complement_sys(K, lost);

        // Case i: ONLY subblock 15 (rows 3840..4039) live
        // Case ii: ONLY subblock 0 (rows 0..199) live
        // Case iii: Disjoint subblocks {3, 15} live (rows 768..867 and 3840..3939)
        std::vector<std::vector<uint32_t>> rep_patterns(3u);
        for (uint32_t j = 0u; j < 200u; ++j) rep_patterns[0].push_back(15u * 256u + j);
        for (uint32_t j = 0u; j < 200u; ++j) rep_patterns[1].push_back(j);
        for (uint32_t j = 0u; j < 100u; ++j) rep_patterns[2].push_back(3u * 256u + j);
        for (uint32_t j = 0u; j < 100u; ++j) rep_patterns[2].push_back(15u * 256u + j);

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;

        for (size_t pi = 0u; pi < rep_patterns.size(); ++pi) {
            // Run all 3 patterns at S=1408, and the critical last-subblock-only pattern at S=1409
            if (S == 1409u && pi != 0u) continue;
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, rep_patterns[pi], pkts, pool4.parallel_for_fn());
            uint32_t tested = 0u;
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ++tested;
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                REQUIRE(diag.get(kDiagFused4BUpperPruned) == 1u);
            }
            REQUIRE(tested == expected_host_isas);
        }
    }

    // 1a-ii. M_top = 8 (K=2048, S=4096) single-last-subblock ONLY (subblock 7 live) across 7 ISAs
    {
        const uint32_t K = 2048u;
        const size_t S = 4096u;
        BlockData blk;
        blk.init(K, S, 0xC218ull);
        std::vector<uint32_t> lost;
        lost.reserve(128u);
        for (uint32_t i = 0u; i < 128u; ++i) lost.push_back(i * 16u);
        const std::vector<uint32_t> sys = complement_sys(K, lost);
        std::vector<uint32_t> reps;
        reps.reserve(128u);
        for (uint32_t j = 0u; j < 128u; ++j) reps.push_back(7u * 256u + j);
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;
        for (IsaLevel isa : all_isas) {
            if (!serval::isa_supported(isa)) continue;
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            ScopedFountainDiag diag;
            verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                   FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            REQUIRE(diag.get(kDiagFused4BUpperPruned) == 1u);
        }
    }

    // 1b. num_sys == 0 && D == 1 (first_dir == true, yp == nullptr!) on 0xCC-poisoned arena:
    //     K = 8193, T = 16384 (M_top = 64): 33/64 contiguous subblocks live ->
    //     top_bfly = 143/192 = 74.48% < 75% -> pruned upper GF8 IFFT on ALL 7 host ISAs!
    //     Tests both leading subblocks [0..32] AND trailing subblocks [31..63] (valid_count=64)!
    {
        const uint32_t K = 8193u;
        const size_t S = 1408u;  // L=352, total_width=704 -> slabs 256+256+192 (trailing 192 B!)
        BlockData blk;
        blk.init(K, S, 0xC220ull);
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;

        for (bool trailing : {false, true}) {
            std::vector<uint32_t> reps;
            reps.reserve(K);
            const uint32_t base = trailing ? (16384u - K) : 0u;  // 8191..16383 vs 0..8192
            for (uint32_t j = 0u; j < K; ++j) reps.push_back(base + j);
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts, pool4.parallel_for_fn());
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                REQUIRE(diag.get(kDiagFused4BUpperPruned) == 1u);
            }
        }
    }

    // 1c. Heavy 4K 30% loss (K=4096, S=1408 trailing 192 B slab & S=1409 odd-S, e0=1236,
    //     5 live subblocks / 11 empty): borrowed + staged + 7-ISA + 4T ThreadPool parity!
    for (size_t S : {size_t{1408u}, size_t{1409u}}) {
        const uint32_t K = 4096u;
        const uint32_t e0 = 1236u;
        BlockData blk;
        blk.init(K, S, 0xC230ull ^ S);
        std::vector<uint32_t> sys, reps;
        for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
        for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());

        FountainConfig cfg{};
        for (IsaLevel isa : all_isas) {
            if (!serval::isa_supported(isa)) continue;
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            ScopedFountainDiag diag;
            verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                   FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            REQUIRE(diag.get(kDiagFused4BUpperPruned) == 1u);
        }
        // Staged add_packet()+decode() + 4T ThreadPool parity on 0xCC-poisoned arena
        FountainConfig cfg4 = cfg;
        cfg4.max_parallel_threads = 4u;
        cfg4.parallel_min_work_bytes = 0u;
        for (bool borrowed : {true, false}) {
            ScopedFountainDiag diag;
            verify_poisoned_decode(blk, pkts, cfg4, 4u, borrowed, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            REQUIRE(diag.get(kDiagFused4BUpperPruned) == 1u);
        }
    }

    // 1d. Structural upper-tree occupancy distinction at M_top = 16 (Astra #1300 Safeguard 4):
    //     8 contiguous live subblocks (20/32 = 62.5% -> pruned on ALL 7 ISAs) vs
    //     8 alternating live subblocks (32/32 = 100% -> full on ALL 7 ISAs)!
    {
        const uint32_t K = 4096u;
        const size_t S = 1408u;
        BlockData blk;
        blk.init(K, S, 0xC240ull);
        std::vector<uint32_t> lost;
        lost.reserve(512u);
        for (uint32_t i = 0u; i < 512u; ++i) lost.push_back(i * 8u);
        const std::vector<uint32_t> sys = complement_sys(K, lost);

        std::vector<uint32_t> reps_contig, reps_alt;
        reps_contig.reserve(512u);
        reps_alt.reserve(512u);
        for (uint32_t b = 0u; b < 8u; ++b) {
            for (uint32_t j = 0u; j < 64u; ++j) {
                reps_contig.push_back(b * 256u + j);
                reps_alt.push_back((b * 2u) * 256u + j);
            }
        }
        EncodedPackets pkts_contig, pkts_alt;
        encode_selected_packets(blk, sys, reps_contig, pkts_contig, pool4.parallel_for_fn());
        encode_selected_packets(blk, sys, reps_alt, pkts_alt, pool4.parallel_for_fn());

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;

        for (IsaLevel isa : all_isas) {
            if (!serval::isa_supported(isa)) continue;
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            {
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts_contig, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                REQUIRE(diag.get(kDiagFused4BUpperPruned) == 1u);
            }
            {
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts_alt, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                REQUIRE(diag.get(kDiagFused4BUpperPruned) == 0u);
            }
        }
    }

    // 1e. Multi-block D >= 2 on 0xCC-poisoned arena across ALL 7 host ISAs & 4T pool:
    //     (i)  D = 2, num_sys == 0 (first_dir on d=0 pruned into gp, d=1 pruned into yp + XOR)
    //     (ii) D = 3, num_sys > 0 mixing pruned (only b=15), full (all 16), and pruned (b=0..2)!
    {
        const uint32_t K = 4096u;
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;

        // (i) D = 2, num_sys == 0, S = 1408
        {
            BlockData blk;
            blk.init(K, 1408u, 0xC250ull);
            std::vector<uint32_t> reps;
            reps.reserve(K);
            for (uint32_t j = 0u; j < 2048u; ++j) reps.push_back(j);                   // blk 1: b=0..7
            for (uint32_t j = 0u; j < 2048u; ++j) reps.push_back(4096u + 2048u + j);   // blk 2: b=8..15
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts, pool4.parallel_for_fn());
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                REQUIRE(diag.get(kDiagFused4BUpperPruned) == 2u);
            }
        }

        // (ii) D = 3, num_sys > 0, S = 1409 (odd-S tail pad!), mixed pruned + full + pruned
        {
            BlockData blk;
            blk.init(K, 1409u, 0xC251ull);
            const uint32_t e0 = 1200u;
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            // blk 1: 200 repairs ONLY in subblock 15 -> pruned!
            for (uint32_t j = 0u; j < 200u; ++j) reps.push_back(15u * 256u + j);
            // blk 2: 512 repairs (32 in EVERY one of 16 subblocks -> all 16 live -> full!)
            for (uint32_t b = 0u; b < 16u; ++b) {
                for (uint32_t j = 0u; j < 32u; ++j) reps.push_back(4096u + b * 256u + j);
            }
            // blk 3: 488 repairs in subblocks 0..1 -> pruned!
            for (uint32_t j = 0u; j < 488u; ++j) reps.push_back(8192u + j);
            REQUIRE(reps.size() == e0);

            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
                REQUIRE(diag.get(kDiagFused4BUpperPruned) == 2u);
            }
            FountainConfig cfg4 = cfg;
            cfg4.max_parallel_threads = 4u;
            cfg4.parallel_min_work_bytes = 0u;
            ScopedFountainDiag diag;
            verify_poisoned_decode(blk, pkts, cfg4, 4u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(diag.get(kDiagRegbFused4B) == 1u);
            REQUIRE(diag.get(kDiagFused4BUpperPruned) == 2u);
        }
    }

    // 1f. Kernel boundary M_top = 256 (log_n = 8) ifft_pruned_gf8 poisoned-input check across
    //     ALL 7 host ISAs with non-zero byte_begin = 64, byte_end = 192 & non-zero shift = 0x5A!
    {
        constexpr uint32_t kN = 256u;
        constexpr size_t kStride = 192u;
        constexpr size_t kBeg = 64u;
        constexpr size_t kEnd = 192u;
        constexpr uint8_t kShift = 0x5Au;

        for (uint32_t pat = 0u; pat < 2u; ++pat) {
            uint8_t mask[kN]{};
            if (pat == 0u) {
                mask[255] = 1u;  // ONLY last row 255 live -> valid_count = 256
            } else {
                mask[0] = 1u;
                mask[127] = 1u;
                mask[255] = 1u;
            }
            SplitMix64 rng(0xC260ull + pat);
            std::vector<uint8_t> ref_buf(size_t{kN} * kStride, uint8_t{0u});
            std::vector<uint8_t> live_src(size_t{kN} * kStride, uint8_t{0xCCu});
            // Fill prefix [0, 64) with 0xA5 canary on BOTH ref and live_src
            for (uint32_t r = 0u; r < kN; ++r) {
                std::memset(ref_buf.data() + size_t{r} * kStride, 0xA5, kBeg);
                std::memset(live_src.data() + size_t{r} * kStride, 0xA5, kBeg);
                if (mask[r] != 0u) {
                    for (size_t c = kBeg; c < kEnd; ++c) {
                        const uint8_t v = rng.next_u8();
                        ref_buf[size_t{r} * kStride + c] = v;
                        live_src[size_t{r} * kStride + c] = v;
                    }
                }
            }
            // Ground truth via Scalar full ifft_gf8 on zero-filled inactive rows
            {
                ScopedIsaOverride scalar_guard(IsaLevel::Scalar);
                REQUIRE(scalar_guard.applied());
                serval::get_kernels().ifft_gf8(ref_buf.data(), kStride, 8u, kShift, kBeg, kEnd);
            }
            // Verify every host ISA's ifft_pruned_gf8 over 0xCC-poisoned inactive rows!
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                std::vector<uint8_t> got(live_src);
                serval::get_kernels().ifft_pruned_gf8(got.data(), kStride, 8u, kShift, kN, mask,
                                                      kBeg, kEnd);
                REQUIRE(std::memcmp(got.data(), ref_buf.data(), got.size()) == 0);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part 2: [M1-PGO-3] Tier-32 Dual Compact Subtree-Occupancy Promotion +
    //         Matching Tier-32 Pricing on 0xCC-poisoned arenas across 7 ISAs
    // ------------------------------------------------------------------------

    // 2a. Deep-horizon Diode 1M (ep 15) & 4B (ep 61,035) contiguous intervals (K=1024, S=1408,
    //     num_sys == 0, Auto config!):
    //     - 425/599 (1M & 4B): bfly = 56.6% & 69.5% -> BOTH stay PRUNED on ALL 7 host ISAs!
    //     - 262/762 (4B):      bfly = 40.1% & 79.98% -> GFNI (1 pruned + 1 full),
    //                          non-GFNI SIMD & Scalar (2 pruned + 0 full)!
    {
        const uint32_t K = 1024u;
        const uint32_t T = 1024u;
        const size_t S = 1408u;
        BlockData blk;
        blk.init(K, S, 0xC270ull);
        FountainConfig cfg_auto{};

        struct DiodeCase {
            uint32_t epoch;
            uint32_t c0;
            uint32_t c1;
            uint64_t gfni_pruned;
            uint64_t gfni_full;
            uint64_t simd_pruned;
            uint64_t simd_full;
        };
        const DiodeCase dcases[] = {
            {15u,    425u, 599u, 2u, 0u, 2u, 0u},  // diode_horizon_1m RX0
            {61035u, 425u, 599u, 2u, 0u, 2u, 0u},  // diode_horizon_4b 425/599
            {61035u, 262u, 762u, 1u, 1u, 2u, 0u},  // diode_horizon_4b RX1 (75%/85% split!)
        };

        for (const auto& dc : dcases) {
            const uint32_t blk0 = dc.epoch * 64u;
            const uint32_t blk1 = blk0 + 1u;
            std::vector<uint32_t> reps;
            reps.reserve(K);
            for (uint32_t j = 0u; j < dc.c0; ++j) reps.push_back((blk0 - 1u) * T + j);
            for (uint32_t j = 0u; j < dc.c1; ++j) reps.push_back((blk1 - 1u) * T + j);
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts, pool4.parallel_for_fn());

            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts, cfg_auto, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                if (is_gfni_isa(isa)) {
                    REQUIRE(diag.get(kDiagT32DualOccPruned) == dc.gfni_pruned);
                    REQUIRE(diag.get(kDiagT32DualOccFull) == dc.gfni_full);
                } else {
                    REQUIRE(diag.get(kDiagT32DualOccPruned) == dc.simd_pruned);
                    REQUIRE(diag.get(kDiagT32DualOccFull) == dc.simd_full);
                }
            }

            // 4T ThreadPool parity on 0xCC-poisoned arena (block-level diag counts stay exact!)
            FountainConfig cfg4 = cfg_auto;
            cfg4.max_parallel_threads = 4u;
            cfg4.parallel_min_work_bytes = 0u;
            verify_poisoned_decode(blk, pkts, cfg4, 4u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeB_Dense);
        }
    }

    // 2b. Scattered Tier-32 promotion (SCAT cnt = 128 at K=1024, S=1409, bfly = 4480/5120 = 87.5%):
    //     Promotes BOTH Block 0 (896 rows, 91.25%) AND dense block (128 scattered rows, 87.5%)
    //     to FULL on ALL SIMD ISAs, while Scalar keeps BOTH PRUNED!
    //     Also verifies count == T (1024/1024) promotes to FULL even on Scalar!
    {
        const uint32_t K = 1024u;
        const uint32_t T = 1024u;
        const size_t S = 1409u;
        BlockData blk;
        blk.init(K, S, 0xC280ull);
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;

        // SCAT cnt = 128 in Tier-32 block blk = 100 (coord = 102,400 + off)
        {
            std::vector<uint32_t> sys, reps;
            for (uint32_t i = 128u; i < K; ++i) sys.push_back(i);
            for (uint32_t j = 0u; j < 128u; ++j) {
                const uint32_t off = j * 8u + (j & 7u);
                reps.push_back((100u - 1u) * T + off);
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                if (isa == IsaLevel::Scalar) {
                    REQUIRE(diag.get(kDiagT32DualOccPruned) == 2u);
                    REQUIRE(diag.get(kDiagT32DualOccFull) == 0u);
                } else {
                    REQUIRE(diag.get(kDiagT32DualOccPruned) == 0u);
                    REQUIRE(diag.get(kDiagT32DualOccFull) == 2u);
                }
            }
        }

        // count == T - 1 (1023/1024 in blk = 1000, num_sys = 1):
        //   - Block 0 (1/1024) stays PRUNED on ALL 7 ISAs
        //   - Dense block (1023/1024) promotes to FULL on ALL SIMD ISAs, stays PRUNED on Scalar
        //     (proving Scalar pruned IFFT poisoned-input safety at count == T - 1!)
        {
            std::vector<uint32_t> sys = {0u};
            std::vector<uint32_t> reps;
            reps.reserve(K - 1u);
            for (uint32_t j = 1u; j < K; ++j) reps.push_back((1000u - 1u) * T + j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
                if (isa == IsaLevel::Scalar) {
                    REQUIRE(diag.get(kDiagT32DualOccPruned) == 2u);
                    REQUIRE(diag.get(kDiagT32DualOccFull) == 0u);
                } else {
                    REQUIRE(diag.get(kDiagT32DualOccPruned) == 1u);
                    REQUIRE(diag.get(kDiagT32DualOccFull) == 1u);
                }
            }
        }

        // count == T (100% full single Tier-32 block, complete_block_fastpath on 0xCC poison)
        {
            std::vector<uint32_t> reps;
            reps.reserve(K);
            for (uint32_t j = 0u; j < K; ++j) reps.push_back((1000u - 1u) * T + j);
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts, pool4.parallel_for_fn());
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                verify_poisoned_decode(blk, pkts, cfg, 1u, true, {},
                                       FountainDecodeRegime::RegimeB_Dense);
            }
        }
    }

    // 2c. Tier-32 T == 1 (K=1, log_t=0) edge guard across ALL 7 host ISAs on 0xCC-poisoned arena
    {
        BlockData blk1;
        blk1.init(1u, 1409u, 0xC290ull);
        EncodedPackets pkts1;
        encode_selected_packets(blk1, {}, {100000u}, pkts1);
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;
        for (IsaLevel isa : all_isas) {
            if (!serval::isa_supported(isa)) continue;
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            verify_poisoned_decode(blk1, pkts1, cfg, 1u, true, {},
                                   FountainDecodeRegime::RegimeB_Dense);
        }
    }
}

void test_wave_c25_track_w2() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecoder;
    using serval::FountainDecodeStats;
    using serval::IsaLevel;
    using serval::ScopedIsaOverride;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Workspace;

    std::printf("[14/14] Wave C-2.5 Phase 4C Track W-2 (P0-1, P0-3, U32 S0, 384/192/128/64, AUTO 8T, 0xA5 7-ISA)...\n");

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };
    const IsaLevel key_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Avx2,
        IsaLevel::Avx512Gfni,
    };

    struct CountingParallelFor {
        serval::ParallelForFn inner{};
        std::atomic<uint64_t> dispatch_calls{0u};
        std::atomic<size_t> max_range_width{0u};

        static void dispatch_fn(void* user_ctx,
                                size_t begin,
                                size_t end,
                                serval::ParallelRangeFn task,
                                void* task_ctx) noexcept {
            auto* self = static_cast<CountingParallelFor*>(user_ctx);
            self->dispatch_calls.fetch_add(1u, std::memory_order_relaxed);
            const size_t width = (end > begin) ? (end - begin) : size_t{0u};
            size_t cur = self->max_range_width.load(std::memory_order_relaxed);
            while (width > cur &&
                   !self->max_range_width.compare_exchange_weak(
                       cur, width, std::memory_order_relaxed, std::memory_order_relaxed)) {
            }
            self->inner.dispatch(self->inner.user_ctx, begin, end, task, task_ctx);
        }

        void reset() noexcept {
            dispatch_calls.store(0u, std::memory_order_relaxed);
            max_range_width.store(0u, std::memory_order_relaxed);
        }

        [[nodiscard]] serval::ParallelForFn fn() noexcept {
            return serval::ParallelForFn(&CountingParallelFor::dispatch_fn, this,
                                         inner.num_threads);
        }
    };

    ThreadPool pool8(8u);
    ThreadPool pool16(16u);

    auto run_a5_decode = [&](const BlockData& blk,
                             const EncodedPackets& pkts,
                             const FountainConfig& cfg,
                             size_t ws_bytes,
                             serval::ParallelForFn pfor,
                             FountainDecodeRegime expected_regime,
                             FountainDecodeStats* out_stats = nullptr) -> Status {
        ExactAlignedBuffer mem(ws_bytes);
        REQUIRE(mem.ptr != nullptr);
        std::memset(mem.ptr, 0xA5, mem.bytes);
        Workspace ws = mem.workspace();

        std::vector<uint8_t> out(blk.storage.size());
        for (size_t i = 0u; i < out.size(); ++i) {
            out[i] = static_cast<uint8_t>(~blk.storage[i]);
        }
        std::vector<uint8_t*> out_ptrs(blk.K);
        for (uint32_t i = 0u; i < blk.K; ++i) {
            out_ptrs[i] = out.data() + static_cast<size_t>(i) * blk.S;
        }
        FountainDecodeStats st{};
        const Status rc = FountainDecoder::decode_block_stateless(
            blk.K, blk.S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
            static_cast<uint32_t>(pkts.ids.size()), out_ptrs.data(), ws, pfor, cfg, &st);
        // P1-5: Unconditionally verify zero workspace leak on both Ok and error returns.
        REQUIRE(ws.used() == 0u);
        if (rc == Status::Ok) {
            REQUIRE(st.regime == expected_regime);
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            if (out_stats != nullptr) *out_stats = st;
        }
        return rc;
    };

    // 1. P0-1 Regression (P1-3): K=T=2048 1,024-coset-exhaustion witnesses forcing Bostan-LS fallback:
    //    - Variant 0 (linear subspace): Left = {1024*j | j=0..1023}, Right = {2^20+j}.
    //    - Variant 1 (non-subspace): shift j=2 from 2048 -> 2049 (still 2049 >> 10 == 2 so ALL 1,024
    //      cosets remain occupied, while A_L' is non-constant -> forces general Bostan derivative!).
    for (uint32_t p01_variant = 0u; p01_variant < 2u; ++p01_variant) {
        const uint32_t K = 2048u;
        const uint32_t T = 2048u;
        const size_t S = 64u;
        BlockData blk;
        blk.init(K, S, 0x4C01ull ^ p01_variant);
        std::vector<uint32_t> sys = {0u, 1024u};
        std::vector<uint32_t> reps;
        reps.reserve(K - 2u);
        for (uint32_t j = 2u; j < 1024u; ++j) {
            uint32_t coord = j * 1024u;
            if (p01_variant == 1u && j == 2u) {
                coord += 1u;  // 2049: coset 2 still occupied, A_L' non-constant!
            }
            reps.push_back(coord - T);
        }
        for (uint32_t j = 0u; j < 1024u; ++j) {
            reps.push_back((uint32_t{1u} << 20u) - T + j);
        }
        REQUIRE(reps.size() == K - 2u);
        EncodedPackets pkts;
        encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = K + 1u;  // Force pure-sparse RegimeC_Sparse -> Midpoint

        for (IsaLevel isa : key_isas) {
            if (!serval::isa_supported(isa)) continue;
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            REQUIRE(serval::get_kernels().isa == isa);
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            {
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg, req1, {},
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            }
            const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg, 8u);
            {
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg, req8, pool8.parallel_for_fn(),
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagMidpointParScalar) == 1u);
            }
        }
    }

    // 2. P0-3 Regression (P1-4): S in {1, 2, 3, 5, 17, 63, 64, 65, 123, 127, 128} on 0xA5-poisoned arenas
    //    across even K in {64, 128, 256} (deg_l == deg_r -> Horizontal Joint L+R dual merge when L <= 32,
    //    specifically testing w < r_off interior-gap [w, r_off) zeroing incl. S=123 L=31 1B gap & S=127 L=32)
    //    plus odd K = 65 (deg_l != deg_r -> non-dual path), across ALL 7 host ISAs (1T) & key ISAs (8T)!
    {
        const size_t p03_sizes[] = {1u, 2u, 3u, 5u, 17u, 63u, 64u, 65u, 123u, 127u, 128u};
        for (uint32_t K : {64u, 65u, 128u, 256u}) {
            const uint32_t T = serval::next_pow2(K);
            std::vector<uint32_t> sys = {0u};
            std::vector<uint32_t> reps;
            reps.reserve(K - 1u);
            for (uint32_t j = 0u; j < K - 1u; ++j) {
                reps.push_back(70000u + j * (T + 17u));
            }
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = K + 1u;

            for (size_t S : p03_sizes) {
                // Full 11-size matrix at K=64 & K=128; core + upper ragged {1,5,64,65,123,127,128} on K=65/256
                if ((K == 65u || K == 256u) &&
                    !(S == 1u || S == 5u || S == 64u || S == 65u || S == 123u || S == 127u ||
                      S == 128u)) {
                    continue;
                }
                BlockData blk;
                blk.init(K, S, 0x4C03ull ^ (static_cast<uint64_t>(K) << 16u) ^ S);
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

                const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
                const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg, 8u);
                for (IsaLevel isa : all_isas) {
                    if (!serval::isa_supported(isa)) continue;
                    // Run ALL 7 host ISAs at K=64 (exact P0-3 witness); key ISAs on larger K
                    if (K > 64u && isa != IsaLevel::Scalar && isa != IsaLevel::Avx2 &&
                        isa != IsaLevel::Avx512Gfni) {
                        continue;
                    }
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ScopedFountainDiag diag;
                    REQUIRE(run_a5_decode(blk, pkts, cfg, req1, {},
                                          FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                    REQUIRE(diag.get(kDiagLastBypassDualPacked) == ((K % 2u == 0u) ? 1u : 0u));
                }
                // 8T concurrent dual-packed & non-dual stress across key ISAs on 0xA5-poisoned arena
                FountainConfig cfg8 = cfg;
                cfg8.parallel_min_work_bytes = 0u;
                for (IsaLevel isa : key_isas) {
                    if (!serval::isa_supported(isa)) continue;
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ScopedFountainDiag diag;
                    REQUIRE(run_a5_decode(blk, pkts, cfg8, req8, pool8.parallel_for_fn(),
                                          FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                    REQUIRE(diag.get(kDiagLastBypassDualPacked) == ((K % 2u == 0u) ? 1u : 0u));
                }
            }
        }
    }

    // 3. [W2-S0] & [W2-S3] U32 [T, 2^32) S0_prep 32-band memo + branch-and-bound + shortened eval_ghost:
    //    (a) K = 4096, S = 64, 99% U32 uniform scattered across all 20 upper bands (incl. 0xFFFFFFFF)
    //    (b) Non-pow2 shortened K = 1025, S = 64 & 1409 + K = 32769 (T = 65536 inclusive 15-factor
    //        eval_ghost boundary) with U32 coords
    //    (c) Mixed 1 dense block + 48 single-packet U32 blocks -> Auto selects RegimeBC_Hybrid!
    //    (d) sort_repair_pairs 32/33-repair final-pair inversion check (early-exit vs insertion/heapsort)
    {
        // (3a) K = 4096, S = 64, 99% U32 uniform across [T, 2^32 - 1]
        {
            const uint32_t K = 4096u;
            const uint32_t T = 4096u;
            const size_t S = 64u;
            const uint32_t e0 = 4055u;
            BlockData blk;
            blk.init(K, S, 0x4C30ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            SplitMix64 rng(0x32C25001ull);
            // Spread repairs across all upper bands 12..31 plus exact 0xFFFFFFFF - T max repair_idx!
            std::vector<uint32_t> used_coords;
            used_coords.reserve(e0);
            used_coords.push_back(0xFFFFFFFFu);
            for (uint32_t b = 12u; b < 32u; ++b) {
                const uint32_t c = (uint32_t{1u} << b) + (b * 13u);
                if (c >= T) used_coords.push_back(c);
            }
            while (used_coords.size() < e0) {
                uint32_t c = static_cast<uint32_t>(rng.next());
                if (c < T) c += T;
                used_coords.push_back(c);
            }
            std::sort(used_coords.begin(), used_coords.end());
            used_coords.erase(std::unique(used_coords.begin(), used_coords.end()),
                              used_coords.end());
            while (used_coords.size() < e0) {
                uint32_t c = static_cast<uint32_t>(rng.next()) | T;
                if (c >= T && !std::binary_search(used_coords.begin(), used_coords.end(), c)) {
                    used_coords.insert(std::lower_bound(used_coords.begin(), used_coords.end(), c),
                                       c);
                }
            }
            for (uint32_t c : used_coords) reps.push_back(c - T);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

            FountainConfig cfg_auto{};
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 8u);
            for (IsaLevel isa : key_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                FountainDecodeStats st1{};
                REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req1, {},
                                      FountainDecodeRegime::RegimeC_Sparse, &st1) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(st1.max_coord == 0xFFFFFFFFu);
            }
            {
                ScopedFountainDiag diag;
                FountainDecodeStats st8{};
                REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req8, pool8.parallel_for_fn(),
                                      FountainDecodeRegime::RegimeC_Sparse, &st8) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(st8.max_coord == 0xFFFFFFFFu);
                REQUIRE(diag.get(kDiagLastBypassEffThreads) == 8u);
                REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
                REQUIRE(diag.get(kDiagLastSparseSlabs) == 1u);
                REQUIRE(diag.get(kDiagLastSparseTasks) == 1u);
            }
        }

        // (3b) Non-pow2 shortened K = 1025, S in {64, 1409}, 99% U32 coords
        for (size_t S : {size_t{64u}, size_t{1409u}}) {
            const uint32_t K = 1025u;
            const uint32_t T = 2048u;
            const uint32_t e0 = 1015u;
            BlockData blk;
            blk.init(K, S, 0x4C31ull ^ S);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < e0; ++j) {
                reps.push_back(4000000000u - T - j * 31337u);
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

            FountainConfig cfg_auto{};
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 8u);
            for (IsaLevel isa : key_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req1, {},
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            }
            REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req8, pool8.parallel_for_fn(),
                                  FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
        }

        // (3b-ii) P1-6: Inclusive T == 65536 15-factor eval_ghost boundary (K = 32769, T = 65536, S = 64)
        //         with low source erasures (exercising 15-term 1-exp GF16 log-sum on L0 < 65536) + U32 repairs!
        {
            const uint32_t K = 32769u;
            const uint32_t T = 65536u;
            const size_t S = 64u;
            const uint32_t e0 = 32500u;
            BlockData blk;
            blk.init(K, S, 0x4C39ull);
            std::vector<uint32_t> sys;
            sys.reserve(K - e0);
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            // Put repairs in block 1 (coord = 65536 + j >= 65536 -> Tier32) for fast O(T log T) encode,
            // plus one high U32 repair, and force RegimeC_Sparse -> Midpoint!
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j + 1u < e0; ++j) reps.push_back(j);
            reps.push_back(0xFFFFFFFFu - T);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = K + 1u;
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg, 8u);
            {
                ScopedFountainDiag diag;
                FountainDecodeStats st1{};
                REQUIRE(run_a5_decode(blk, pkts, cfg, req1, {},
                                      FountainDecodeRegime::RegimeC_Sparse, &st1) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(st1.max_coord == 0xFFFFFFFFu);
            }
            {
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg, req8, pool8.parallel_for_fn(),
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagMidpointParScalar) == 1u);
            }
        }

        // (3c) Mixed 1 dense block (400 repairs) + 48 single-packet U32 blocks -> Auto Hybrid!
        {
            const uint32_t K = 1024u;
            const uint32_t T = 1024u;
            const size_t S = 64u;
            const uint32_t e0 = 448u;
            BlockData blk;
            blk.init(K, S, 0x4C32ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < 400u; ++j) reps.push_back(j);  // Dense blk 1
            for (uint32_t j = 0u; j < 48u; ++j) {
                reps.push_back((100000u + j * 97u) * T + (j * 13u & 1023u));  // 48 single-pkt U32 blks
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
            FountainConfig cfg_auto{};
            const size_t req = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            FountainDecodeStats st_hyb{};
            REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req, {},
                                  FountainDecodeRegime::RegimeBC_Hybrid, &st_hyb) == Status::Ok);
            REQUIRE(st_hyb.dense_block_count == 1u);
            REQUIRE(st_hyb.sparse_repair_count == 48u);
        }

        // (3d) P2-3 + P2-R2-1: sort_repair_pairs 32-repair (insertion sort) & 33-repair (heapsort)
        //      final-pair inversion check with 1 surplus repair: a skipped final comparison would
        //      select the larger surplus repair and fail the exact st.max_coord assertion!
        for (uint32_t n_reps : {32u, 33u}) {
            const uint32_t K = 64u;
            const uint32_t T = 64u;
            const size_t S = 64u;
            const uint32_t e0 = n_reps - 1u;
            BlockData blk;
            blk.init(K, S, 0x4C3Dull ^ n_reps);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < n_reps; ++j) reps.push_back(70000u + j * 97u);
            const uint32_t expected_max_rep = reps[e0 - 1u];
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            // Invert strictly the final two repair packets so the surplus (largest) repair sits
            // at [n_pkts - 2] and the e0-th repair sits last at [n_pkts - 1].
            const size_t n_pkts = pkts.ids.size();
            std::swap(pkts.ids[n_pkts - 2u], pkts.ids[n_pkts - 1u]);
            std::swap(pkts.ptrs[n_pkts - 2u], pkts.ptrs[n_pkts - 1u]);
            std::swap(pkts.lens[n_pkts - 2u], pkts.lens[n_pkts - 1u]);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.sparse_direct_max_count = 0u;
            cfg.dense_block_min_packets = K + 1u;
            const size_t req = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            FountainDecodeStats st_inv{};
            REQUIRE(run_a5_decode(blk, pkts, cfg, req, {},
                                  FountainDecodeRegime::RegimeC_Sparse, &st_inv) == Status::Ok);
            REQUIRE(st_inv.max_coord == T + expected_max_rep);
        }
    }

    // 4. [W2-P2] 384 / 192 / 128 / 64 tile-cap selection AND tight-WS step-down (+0 B req_ws):
    //    (a) K = 1024, S = 1408 (T*4 = 4096 <= 16384, L = 352 <= 384): starts at 384 B single-walk,
    //        and steps cleanly down 384 -> 256 -> 128 -> 64 on tight custom workspaces!
    //    (b) K = 16384, S = 1408 (T*4 = 65536 > 16384, L = 352): starts at balanced 192 B (192+160)!
    {
        // (4a) K = 1024, S = 1408, 1T step-down 384 -> 256 -> 128 -> 64
        {
            const uint32_t K = 1024u;
            const size_t S = 1408u;
            const uint32_t e0 = 1014u;
            BlockData blk;
            blk.init(K, S, 0x4C40ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 1031u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

            FountainConfig cfg_auto{};
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            // Verify 384 B fits inside existing required_workspace_bytes (+0 B change)!
            {
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req1, {},
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagLastBypassTileCap) == 384u);
                REQUIRE(diag.get(kDiagLastBypassDualPacked) == 0u);
            }
            // Sweep custom workspace capacities downward to verify exact 384 -> 256 -> 128 -> 64 step-down!
            bool saw_384 = false, saw_256 = false, saw_128 = false, saw_64 = false;
            const size_t step = size_t{256u} * 1024u;
            for (size_t cap = req1 + size_t{1024u} * 1024u; cap >= size_t{512u} * 1024u; ) {
                ScopedFountainDiag diag;
                const Status rc = run_a5_decode(blk, pkts, cfg_auto, cap, {},
                                                FountainDecodeRegime::RegimeC_Sparse);
                REQUIRE(rc == Status::Ok || rc == Status::WorkspaceTooSmall);
                if (rc == Status::Ok && diag.get(kDiagMidpointBypass) == 1u) {
                    const uint64_t tc = diag.get(kDiagLastBypassTileCap);
                    if (tc == 384u) saw_384 = true;
                    if (tc == 256u) saw_256 = true;
                    if (tc == 128u) saw_128 = true;
                    if (tc == 64u) saw_64 = true;
                }
                if (cap <= step + size_t{512u} * 1024u) break;
                cap -= step;
            }
            REQUIRE(saw_384);
            REQUIRE(saw_256);
            REQUIRE(saw_128);
            REQUIRE(saw_64);
        }

        // (4b) K = 16384, S = 1408, 1T -> balanced 192 B tile cap AND tight-WS 192 -> 128 -> 64 step-down!
        {
            const uint32_t K = 16384u;
            const size_t S = 1408u;
            const uint32_t e0 = 16220u;
            BlockData blk;
            blk.init(K, S, 0x4C41ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 16393u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

            FountainConfig cfg_auto{};
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            {
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req1, {},
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagLastBypassTileCap) == 192u);
            }
            // P1-5: Sweep custom tight workspaces downward to hit 192 -> 128 -> 64 cleanly!
            // At K=16384: 192B needs ~39 MiB, 128B ~28 MiB, 64B ~17 MiB -> probe exact bands.
            bool saw_192 = false, saw_128 = false, saw_64 = false;
            const size_t probe_caps[] = {
                req1,
                size_t{36u} * 1024u * 1024u,
                size_t{32u} * 1024u * 1024u,
                size_t{28u} * 1024u * 1024u,
                size_t{24u} * 1024u * 1024u,
                size_t{20u} * 1024u * 1024u,
                size_t{16u} * 1024u * 1024u,
            };
            for (size_t cap : probe_caps) {
                ScopedFountainDiag diag;
                const Status rc = run_a5_decode(blk, pkts, cfg_auto, cap, {},
                                                FountainDecodeRegime::RegimeC_Sparse);
                REQUIRE(rc == Status::Ok || rc == Status::WorkspaceTooSmall);
                if (rc == Status::Ok && diag.get(kDiagMidpointBypass) == 1u) {
                    const uint64_t tc = diag.get(kDiagLastBypassTileCap);
                    if (tc == 192u) saw_192 = true;
                    if (tc == 128u) saw_128 = true;
                    if (tc == 64u) saw_64 = true;
                }
            }
            REQUIRE(saw_192);
            REQUIRE(saw_128);
            REQUIRE(saw_64);
        }

        // (4c) P1-5: 8T GF32 pooled tight-WS rollback + serial-scalar Midpoint execution:
        //      (i) K = 254, S = 64 on pool8 (parallel_min_work_bytes = 0): exercises 8T dual-packed
        //          payload with sequential scalar eval (MidpointBypass==1, MidpointParScalar==0, Ok);
        //      (ii) K = 1024, S = 64 on pool8 tight-WS downward sweep: verifies clean bypass rollback,
        //           Status::Ok || Status::WorkspaceTooSmall, and unconditional ws.used() == 0!
        {
            // (i) Pooled 8T GF32 sequential-scalar + 8T dual-packed payload
            {
                const uint32_t K = 254u;
                const size_t S = 64u;
                const uint32_t e0 = 250u;
                BlockData blk;
                blk.init(K, S, 0x4C4Cull);
                std::vector<uint32_t> sys;
                for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
                std::vector<uint32_t> reps;
                for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 263u);
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
                FountainConfig cfg_par{};
                cfg_par.direct_cauchy_max_erasures = 0u;
                cfg_par.residual_fastpath_max_erasures = 0u;
                cfg_par.dense_block_min_packets = K + 1u;
                cfg_par.parallel_min_work_bytes = 0u;
                const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg_par, 8u);
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg_par, req8, pool8.parallel_for_fn(),
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagMidpointParScalar) == 0u);
                REQUIRE(diag.get(kDiagLastBypassEffThreads) == 8u);
                REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
            }
            // (ii) P1-R2-2: K = 258, e0 = 170, S = 64 pooled 8T tight-WS sweep (384..768 KiB, 16 KiB steps):
            //      proves all three distinct outcomes on 0xA5 arenas with unconditional ws.used() == 0:
            //        - Status::WorkspaceTooSmall (< ~460 KiB)
            //        - Status::Ok via Midpoint bypass rollback -> SwapRatioC2 fallback (~467..631 KiB)
            //        - Status::Ok via full 8T Midpoint + MidpointParScalar + DualPacked (>= ~640 KiB)
            {
                const uint32_t K = 258u;
                const size_t S = 64u;
                const uint32_t e0 = 170u;
                BlockData blk;
                blk.init(K, S, 0x4C4Dull);
                std::vector<uint32_t> sys;
                for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
                std::vector<uint32_t> reps;
                for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 131u);
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
                FountainConfig cfg_fb{};
                cfg_fb.direct_cauchy_max_erasures = 0u;
                cfg_fb.residual_fastpath_max_erasures = 0u;
                cfg_fb.dense_block_min_packets = K + 1u;
                cfg_fb.parallel_min_work_bytes = 0u;
                bool saw_oom = false;
                bool saw_fb_ok = false;
                bool saw_par_ok = false;
                for (size_t cap = size_t{384u} * 1024u; cap <= size_t{768u} * 1024u;
                     cap += size_t{16u} * 1024u) {
                    ScopedFountainDiag diag;
                    const Status rc = run_a5_decode(blk, pkts, cfg_fb, cap,
                                                    pool8.parallel_for_fn(),
                                                    FountainDecodeRegime::RegimeC_Sparse);
                    REQUIRE(rc == Status::Ok || rc == Status::WorkspaceTooSmall);
                    if (rc == Status::WorkspaceTooSmall) {
                        saw_oom = true;
                    } else if (diag.get(kDiagMidpointFallback) == 1u &&
                               diag.get(kDiagSwapRatioC2) == 1u &&
                               diag.get(kDiagMidpointBypass) == 0u) {
                        saw_fb_ok = true;
                    } else if (diag.get(kDiagMidpointBypass) == 1u &&
                               diag.get(kDiagMidpointParScalar) == 1u &&
                               diag.get(kDiagLastBypassDualPacked) == 1u) {
                        saw_par_ok = true;
                    }
                }
                REQUIRE(saw_oom);
                REQUIRE(saw_fb_ok);
                REQUIRE(saw_par_ok);
            }
        }
    }

    // 5. [W2-MT] AUTO sparse thread policy (P1-4) & S = 64 B 1T/8T 0xA5 across Scalar/Avx2/Avx512Gfni:
    //    - K=1024, S=64 (default FountainConfig{}, payload 64 KiB < 256 KiB, sparse work ~6.25 MiB):
    //      unlocks 1-CCD 8T (eff_threads == 8, MidpointParScalar == 1) while preserving slabs==1, tasks==1!
    //    - K=64, S=64 (default FountainConfig{}, sparse work ~147 KiB < 256 KiB): stays 1T!
    //    - K=1024, S=64 with explicit max_parallel_threads = 1: stays 1T!
    {
        // K=1024, S=64 AUTO 8T + 1T across Scalar/Avx2/Avx512Gfni
        {
            const uint32_t K = 1024u;
            const size_t S = 64u;
            const uint32_t e0 = 1014u;
            BlockData blk;
            blk.init(K, S, 0x4C50ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 1033u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

            FountainConfig cfg_auto{};  // Default: max_parallel_threads=0, parallel_min_work_bytes=256 KiB
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 8u);

            for (IsaLevel isa : key_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                {
                    ScopedFountainDiag diag;
                    REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req1, {},
                                          FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                    REQUIRE(diag.get(kDiagLastBypassEffThreads) == 1u);
                }
                {
                    ScopedFountainDiag diag;
                    REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req8, pool8.parallel_for_fn(),
                                          FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                    REQUIRE(diag.get(kDiagMidpointParScalar) == 1u);
                    REQUIRE(diag.get(kDiagLastBypassEffThreads) == 8u);
                    REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
                    REQUIRE(diag.get(kDiagLastSparseSlabs) == 1u);
                    REQUIRE(diag.get(kDiagLastSparseTasks) == 1u);
                }
            }

            // Explicit max_parallel_threads = 1 cap must keep 1T with 0 pool dispatches even with pool8
            FountainConfig cfg_1t = cfg_auto;
            cfg_1t.max_parallel_threads = 1u;
            {
                CountingParallelFor obs8{pool8.parallel_for_fn()};
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg_1t, req1, obs8.fn(),
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagLastBypassEffThreads) == 1u);
                REQUIRE(diag.get(kDiagMidpointParScalar) == 0u);
                REQUIRE(obs8.dispatch_calls.load() == 0u);
            }

            // P1-1 + P1-6: Counting ParallelForFn proofs:
            //   (a) max_parallel_threads = 4 on 8T pool NEVER dispatches end - begin > 4!
            //   (b) AUTO 1-CCD 8T on 16T pool NEVER dispatches end - begin > 8!
            {
                FountainConfig cfg_4t = cfg_auto;
                cfg_4t.max_parallel_threads = 4u;
                CountingParallelFor obs8{pool8.parallel_for_fn()};
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg_4t, req8, obs8.fn(),
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagMidpointParScalar) == 1u);
                REQUIRE(diag.get(kDiagLastBypassEffThreads) == 4u);
                REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
                REQUIRE(obs8.dispatch_calls.load() > 0u);
                REQUIRE(obs8.max_range_width.load() <= 4u);
            }
            {
                const size_t req16 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 16u);
                CountingParallelFor obs16{pool16.parallel_for_fn()};
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req16, obs16.fn(),
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagMidpointParScalar) == 1u);
                REQUIRE(diag.get(kDiagLastBypassEffThreads) == 8u);
                REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
                REQUIRE(obs16.dispatch_calls.load() > 0u);
                REQUIRE(obs16.max_range_width.load() <= 8u);
            }
        }

        // K=64, S=64 (est_work = 147 KiB < 256 KiB default parallel_min_work_bytes): stays 1T, 0 dispatches!
        {
            const uint32_t K = 64u;
            const size_t S = 64u;
            const uint32_t e0 = 63u;
            BlockData blk;
            blk.init(K, S, 0x4C51ull);
            std::vector<uint32_t> sys = {63u};
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 131u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            FountainConfig cfg_auto{};
            cfg_auto.direct_cauchy_max_erasures = 0u;
            cfg_auto.residual_fastpath_max_erasures = 0u;
            cfg_auto.dense_block_min_packets = K + 1u;
            const size_t req = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 8u);
            CountingParallelFor obs8{pool8.parallel_for_fn()};
            ScopedFountainDiag diag;
            REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req, obs8.fn(),
                                  FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag.get(kDiagLastBypassEffThreads) == 1u);
            REQUIRE(obs8.dispatch_calls.load() == 0u);
        }
    }

    // 6. Dual-packed edge coverage:
    //    (a) K = 32 (minimum Midpoint Bypass K: deg_l == deg_r == 16, Binary dual root) across S in {1, 5, 64, 128}
    //    (b) K = 1024, S = 128 (L = 32, span = 64 -> 4-way parallel fft_gf16) 1T & 8T across key ISAs
    //    (c) P0-4: K = 65538, T = 131072 (log_t = 17 > 16 -> non-decoupled fft_gf32!) 1T & 8T 0xA5
    //        with indices >= 65536 (65536, 65537) explicitly in erased L0!
    //    (d) Staged stateful FountainDecoder::decode() (!direct_wire) with use_dual_packed == 1
    {
        // (6a) K = 32 (minimum Midpoint Bypass K: deg_l == deg_r == 16, Binary dual root!)
        for (size_t S : {size_t{1u}, size_t{5u}, size_t{64u}, size_t{128u}}) {
            const uint32_t K = 32u;
            const uint32_t e0 = 31u;
            BlockData blk;
            blk.init(K, S, 0x4C60ull ^ S);
            std::vector<uint32_t> sys = {0u};
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 37u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.sparse_direct_max_count = 0u;
            cfg.dense_block_min_packets = K + 1u;
            const size_t req = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            ScopedFountainDiag diag;
            REQUIRE(run_a5_decode(blk, pkts, cfg, req, {},
                                  FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
            REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
        }

        // (6b) K = 1024, S = 128 (L = 32, span = 64, 4-way parallel fft_gf16)
        {
            const uint32_t K = 1024u;
            const size_t S = 128u;
            const uint32_t e0 = 1014u;
            BlockData blk;
            blk.init(K, S, 0x4C61ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 1039u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
            FountainConfig cfg_auto{};
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 8u);
            for (IsaLevel isa : key_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                {
                    ScopedFountainDiag diag;
                    REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req1, {},
                                          FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                    REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
                }
                {
                    ScopedFountainDiag diag;
                    REQUIRE(run_a5_decode(blk, pkts, cfg_auto, req8, pool8.parallel_for_fn(),
                                          FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                    REQUIRE(diag.get(kDiagMidpointParScalar) == 1u);
                    REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
                    REQUIRE(diag.get(kDiagLastBypassEffThreads) == 8u);
                    REQUIRE(diag.get(kDiagLastSparseSlabs) == 1u);
                    REQUIRE(diag.get(kDiagLastSparseTasks) == 1u);
                }
            }
        }

        // (6c) P0-4 + P1-2: K = 65538, T = 131072 (log_t = 17 > 16), S = 64 -> non-decoupled fft_gf32
        //      with source rows 65536 & 65537 explicitly in the ERASED set L0 (verifying upper-half FFT!).
        {
            const uint32_t K = 65538u;
            const size_t S = 64u;
            const uint32_t e0 = 65000u;
            BlockData blk;
            blk.init(K, S, 0x4C62ull);
            std::vector<uint32_t> sys;
            sys.reserve(K - e0);
            sys.push_back(0u);
            sys.push_back(1u);
            for (uint32_t i = 65000u; i < 65536u; ++i) sys.push_back(i);
            REQUIRE(sys.size() == K - e0);  // L0 = {2..64999} U {65536, 65537} (upper half erased!)
            // Place repairs in block 1 (coord = 131072 + j >= 65536 -> Tier32) for fast O(T log T)
            // encode, and force RegimeC_Sparse via dense_block_min_packets = K + 1!
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = K + 1u;
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            const size_t req8 = FountainDecoder::required_workspace_bytes(K, S, cfg, 8u);
            {
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg, req1, {},
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
            }
            {
                ScopedFountainDiag diag;
                REQUIRE(run_a5_decode(blk, pkts, cfg, req8, pool8.parallel_for_fn(),
                                      FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
                REQUIRE(diag.get(kDiagLastBypassEffThreads) == 8u);
            }
        }

        // (6d) Staged stateful FountainDecoder::decode() (!direct_wire) with use_dual_packed == 1
        for (size_t S : {size_t{5u}, size_t{64u}, size_t{65u}, size_t{128u}}) {
            const uint32_t K = 256u;
            const uint32_t e0 = 250u;
            BlockData blk;
            blk.init(K, S, 0x4C63ull ^ S);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(70000u + j * 271u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = K + 1u;
            cfg.parallel_min_work_bytes = 0u;
            const size_t req = FountainDecoder::required_workspace_bytes(K, S, cfg, 8u);
            for (uint32_t mode = 0u; mode < 2u; ++mode) {
                ExactAlignedBuffer mem(req);
                REQUIRE(mem.ptr != nullptr);
                std::memset(mem.ptr, 0xA5, mem.bytes);
                Workspace ws = mem.workspace();
                FountainDecoder dec;
                REQUIRE(dec.reset(K, S, ws, cfg) == Status::Ok);
                for (size_t i = 0u; i < pkts.ids.size(); ++i) {
                    REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
                }
                std::vector<uint8_t> out(blk.storage.size(), 0x5A);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                }
                ScopedFountainDiag diag;
                const serval::ParallelForFn pfor = (mode == 1u) ? pool8.parallel_for_fn()
                                                                : serval::ParallelForFn{};
                REQUIRE(dec.decode(out_ptrs.data(), pfor) == Status::Ok);
                REQUIRE(dec.last_stats().regime == FountainDecodeRegime::RegimeC_Sparse);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                REQUIRE(diag.get(kDiagLastBypassDualPacked) == 1u);
                REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            }
        }
    }
}

// ============================================================================
// 15. Wave C-4 Track C4-3A:
//     (1) BUG-01 P0 UAF & cross-decoder corruption witnesses (ASan+UBSan!)
//     (2) a63-2 P1-2 mode1_tau_direct & conflict-free large-S RegimeA_Direct
//     (3) estimate_midpoint_cost & c2_direct_inv_l_deriv (HorizonSparse + Hybrid)
//     (4) Tier-32 CCD-local collaborative 2D-blocked dense MT path
//     (5) Midpoint Root-Spectrum Preservation (incl. K=1025 & need_upper_half==false)
// ============================================================================
void test_wave_c4_track_3a() {
    using namespace serval;
    std::printf("[15/15] Wave C-4 Track C4-3A (BUG-01, P1-2, C2 inv_L_deriv, T32 2D MT, Root-Spec)...\n");

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,   IsaLevel::Ssse3,  IsaLevel::Avx128,     IsaLevel::Avx2,
        IsaLevel::Avx2Gfni, IsaLevel::Avx512, IsaLevel::Avx512Gfni,
    };
    const IsaLevel key_isas[] = {
        IsaLevel::Scalar, IsaLevel::Avx2, IsaLevel::Avx512Gfni,
    };

    ThreadPool pool4(4u);
    ThreadPool pool8(8u);

    auto run_stateless_a5 = [&](const BlockData& blk,
                                const EncodedPackets& pkts,
                                const FountainConfig& cfg,
                                size_t ws_bytes,
                                ParallelForFn pfor,
                                FountainDecodeRegime expected_regime,
                                bool check_regime = true,
                                FountainDecodeStats* out_stats = nullptr) -> Status {
        ExactAlignedBuffer mem(ws_bytes);
        REQUIRE(mem.ptr != nullptr);
        std::memset(mem.ptr, 0xA5, mem.bytes);
        Workspace ws = mem.workspace();
        std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
        std::vector<uint8_t*> out_ptrs(blk.K);
        for (uint32_t i = 0u; i < blk.K; ++i) {
            out_ptrs[i] = out.data() + static_cast<size_t>(i) * blk.S;
        }
        FountainDecodeStats st{};
        const Status rc = FountainDecoder::decode_block_stateless(
            blk.K, blk.S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
            static_cast<uint32_t>(pkts.ids.size()), out_ptrs.data(), ws, pfor, cfg, &st);
        REQUIRE(ws.used() == 0u);
        if (rc == Status::Ok) {
            if (check_regime && st.regime != expected_regime) {
                std::fprintf(stderr, "REGIME MISMATCH K=%u S=%zu got=%d exp=%d dense=%u sp=%u\n",
                             blk.K, blk.S, static_cast<int>(st.regime),
                             static_cast<int>(expected_regime), st.dense_block_count,
                             st.sparse_repair_count);
            }
            if (check_regime) {
                REQUIRE(st.regime == expected_regime);
            }
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            if (out_stats != nullptr) {
                *out_stats = st;
            }
        }
        return rc;
    };

    // ------------------------------------------------------------------------
    // (1) BUG-01 P0 Witness Tests: post-decode_block() workspace destruction,
    //     cross-decoder workspace reuse, and move semantics (ASan+UBSan-verified!)
    // ------------------------------------------------------------------------
    {
        // (1a) Destroy Workspace immediately after decode_block() -> zero heap-UAF!
        {
            const uint32_t K = 8u;
            const size_t S = 64u;
            BlockData blk;
            blk.init(K, S, 0xC4010001ull);
            std::vector<uint32_t> sys = {1u, 2u, 3u, 4u, 5u, 6u, 7u};
            std::vector<uint32_t> reps = {0u};
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

            FountainDecoder dec;
            {
                const size_t req = FountainDecoder::required_workspace_bytes(K, S);
                ExactAlignedBuffer mem(req);
                REQUIRE(mem.ptr != nullptr);
                Workspace ws = mem.workspace();
                REQUIRE(dec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(),
                                         pkts.lens.data(), K, out_ptrs.data(), ws) == Status::Ok);
                REQUIRE(ws.used() > 0u);
                REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
                // `mem` and `ws` are freed right here!
            }

            // Inspectable diagnostics survive workspace destruction; mutating calls fail closed.
            REQUIRE(dec.initialized());
            REQUIRE(!dec.can_decode());
            REQUIRE(dec.source_count() == K);
            REQUIRE(dec.packet_bytes() == S);
            REQUIRE(dec.active_tier() == Tier::Tier8);
            REQUIRE(dec.last_stats().k == K);
            REQUIRE(dec.add_packet(0u, blk.ptrs[0], S) == Status::InvalidArgument);
            REQUIRE(dec.decode(out_ptrs.data()) == Status::InvalidArgument);

            // Move-construct & move-assign preserve detached sentinel safety.
            FountainDecoder moved_dec(std::move(dec));
            REQUIRE(!dec.initialized());
            REQUIRE(!dec.can_decode());
            REQUIRE(dec.add_packet(0u, blk.ptrs[0], S) == Status::InvalidArgument);
            REQUIRE(dec.decode(out_ptrs.data()) == Status::InvalidArgument);

            REQUIRE(moved_dec.initialized());
            REQUIRE(!moved_dec.can_decode());
            REQUIRE(moved_dec.add_packet(0u, blk.ptrs[0], S) == Status::InvalidArgument);
            REQUIRE(moved_dec.decode(out_ptrs.data()) == Status::InvalidArgument);

            FountainDecoder assigned_dec;
            assigned_dec = std::move(moved_dec);
            REQUIRE(!moved_dec.initialized());
            REQUIRE(assigned_dec.initialized());
            REQUIRE(!assigned_dec.can_decode());
            REQUIRE(assigned_dec.add_packet(0u, blk.ptrs[0], S) == Status::InvalidArgument);
            REQUIRE(assigned_dec.decode(out_ptrs.data()) == Status::InvalidArgument);
        }

        // (1b) Cross-decoder workspace reuse witness (a.decode_block -> ws.reset -> b.reset):
        //      stale `a.add_packet` / `a.decode` MUST return InvalidArgument and MUST NOT corrupt `b`!
        for (uint32_t tc = 0u; tc < 2u; ++tc) {
            const uint32_t K = (tc == 0u) ? 1u : 4u;
            const size_t S = (tc == 0u) ? 4u : 17u;
            BlockData blk;
            blk.init(K, S, 0xC4010010ull + tc);
            std::vector<uint32_t> sys;
            std::vector<uint32_t> reps;
            if (tc == 0u) {
                sys = {0u};
            } else {
                sys = {1u, 2u, 3u};
                reps = {0u};
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            const size_t req = FountainDecoder::required_workspace_bytes(K, S);
            ExactAlignedBuffer mem(req);
            REQUIRE(mem.ptr != nullptr);
            Workspace ws = mem.workspace();

            std::vector<uint8_t> out_a(blk.storage.size(), 0x5Au);
            std::vector<uint8_t*> out_a_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_a_ptrs[i] = out_a.data() + static_cast<size_t>(i) * S;

            FountainDecoder a;
            REQUIRE(a.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(),
                                   pkts.lens.data(), K, out_a_ptrs.data(), ws) == Status::Ok);
            REQUIRE(a.initialized());
            REQUIRE(!a.can_decode());
            REQUIRE(std::memcmp(out_a.data(), blk.storage.data(), blk.storage.size()) == 0);

            ws.reset();
            FountainDecoder b;
            REQUIRE(b.reset(K, S, ws) == Status::Ok);
            REQUIRE(b.initialized());
            REQUIRE(!b.can_decode());
            REQUIRE(b.received_count() == 0u);

            // Stale calls on `a` fail closed without touching `b`'s state at the recycled address!
            REQUIRE(a.add_packet(pkts.ids[0], pkts.ptrs[0], pkts.lens[0]) == Status::InvalidArgument);
            REQUIRE(a.decode(out_a_ptrs.data()) == Status::InvalidArgument);
            REQUIRE(b.received_count() == 0u);
            REQUIRE(!b.can_decode());

            // `b` accepts all packets cleanly (never DuplicatePacket!) and decodes bit-exactly.
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(b.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
            }
            REQUIRE(b.can_decode());
            std::vector<uint8_t> out_b(blk.storage.size(), 0x33u);
            std::vector<uint8_t*> out_b_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_b_ptrs[i] = out_b.data() + static_cast<size_t>(i) * S;
            REQUIRE(b.decode(out_b_ptrs.data()) == Status::Ok);
            REQUIRE(std::memcmp(out_b.data(), blk.storage.data(), blk.storage.size()) == 0);

            // Re-initializing `a` via reset() on a fresh workspace works normally.
            ExactAlignedBuffer mem2(req);
            Workspace ws2 = mem2.workspace();
            REQUIRE(a.reset(K, S, ws2) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(a.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
            }
            REQUIRE(a.can_decode());
            std::memset(out_a.data(), 0x77, out_a.size());
            REQUIRE(a.decode(out_a_ptrs.data()) == Status::Ok);
            REQUIRE(std::memcmp(out_a.data(), blk.storage.data(), blk.storage.size()) == 0);
        }
    }

    // ------------------------------------------------------------------------
    // (2) a63-2 P1-2: mode1_tau_direct large-S cap + low-NR (E=1) & conflict-free
    //     L2 micro-panel packing (E in {2, 4, 8, 16}) across all 3 tiers & 7 ISAs
    // ------------------------------------------------------------------------
    {
        // (2a) Verify default auto regime selection under updated mode1_tau_direct:
        //      K=4096, S=65536, E=31 -> MUST select RegimeA_Residual (NOT RegimeA_Direct!).
        {
            const uint32_t K = 4096u;
            const size_t S = 65536u;
            const uint32_t E = 31u;
            BlockData blk;
            blk.init(K, S, 0xC4020001ull);
            std::vector<uint32_t> sys;
            sys.reserve(K - E);
            for (uint32_t i = E; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < E; ++j) reps.push_back(j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            FountainConfig cfg_auto{};
            const size_t req = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            REQUIRE(run_stateless_a5(blk, pkts, cfg_auto, req, {},
                                     FountainDecodeRegime::RegimeA_Residual) == Status::Ok);
        }
        // K=64, S=65536: E=1 & E=8 -> RegimeA_Direct; E=16 -> RegimeA_Residual (tau_direct == 8!).
        for (uint32_t E : {1u, 8u, 16u}) {
            const uint32_t K = 64u;
            const size_t S = 65536u;
            BlockData blk;
            blk.init(K, S, 0xC4020010ull + E);
            std::vector<uint32_t> sys;
            for (uint32_t i = E; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < E; ++j) reps.push_back(j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            FountainConfig cfg_auto{};
            const size_t req = FountainDecoder::required_workspace_bytes(K, S, cfg_auto, 1u);
            const FountainDecodeRegime exp = (E <= 8u) ? FountainDecodeRegime::RegimeA_Direct
                                                       : FountainDecodeRegime::RegimeA_Residual;
            REQUIRE(run_stateless_a5(blk, pkts, cfg_auto, req, {}, exp) == Status::Ok);
        }

        // (2b) Forced RegimeA_Direct across all 3 tiers (GF8, GF16, GF32), E in {1, 2, 4, 8, 16},
        //      S in {16384, 16385, 65536, 65537}, borrowed+staged, 1T+4T, and tight-WS fallback!
        struct DirectCase {
            uint32_t K;
            size_t S;
            uint32_t E;
            uint32_t rep_base;
            Tier expected_tier;
        };
        const DirectCase dcases[] = {
            {64u,  16384u,  1u,     0u, Tier::Tier8},
            {64u,  16385u,  2u,     0u, Tier::Tier8},
            {64u,  65536u,  4u,     0u, Tier::Tier8},
            {64u,  65537u,  8u,     0u, Tier::Tier8},
            {64u,  65536u, 16u,     0u, Tier::Tier8},
            {300u, 16384u,  1u,     0u, Tier::Tier16},
            {300u, 16385u,  8u,     0u, Tier::Tier16},
            {64u,  65536u,  1u, 70000u, Tier::Tier32},
            {64u,  65537u,  4u, 70000u, Tier::Tier32},
            {64u,  16384u, 16u, 70000u, Tier::Tier32},
        };
        for (size_t idx = 0u; idx < sizeof(dcases) / sizeof(dcases[0]); ++idx) {
            const DirectCase& dc = dcases[idx];
            BlockData blk;
            blk.init(dc.K, dc.S, 0xC4020100ull + idx);
            std::vector<uint32_t> sys;
            for (uint32_t i = dc.E; i < dc.K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < dc.E; ++j) reps.push_back(dc.rep_base + j * 3u);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 32u;
            cfg.residual_fastpath_max_erasures = 0u;
            const size_t req1 = FountainDecoder::required_workspace_bytes(dc.K, dc.S, cfg, 1u);
            const size_t req4 = FountainDecoder::required_workspace_bytes(dc.K, dc.S, cfg, 4u);

            // Stateless 1T & 4T (0xA5 arena)
            FountainDecodeStats st{};
            REQUIRE(run_stateless_a5(blk, pkts, cfg, req1, {},
                                     FountainDecodeRegime::RegimeA_Direct, true, &st) == Status::Ok);
            REQUIRE(st.active_tier == dc.expected_tier);
            REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                     FountainDecodeRegime::RegimeA_Direct) == Status::Ok);

            // Stateful staged decode (!direct_wire) on representative cases
            if (idx % 3u == 0u) {
                verify_decode_exact_ws(blk, pkts, cfg, 1u, /*use_borrowed=*/false, {},
                                       FountainDecodeRegime::RegimeA_Direct, true);
            }
        }

        // (2c) P1-2: Uncapped (test_cap == 0) conflict-free packed micro-panel execution AND
        //      genuine tight-workspace fallback (`fit_ok == false`) across ALL 3 tiers (Tier8,
        //      Tier16, Tier32), with non-divisible column counts, E = 32, and outer-tile
        //      accumulation (`c0 > 0`) verified directly via diag counters!
        struct Packed3TierCase {
            uint32_t K;
            size_t S;
            uint32_t E;
            uint32_t rep_base;
            Tier expected_tier;
        };
        const Packed3TierCase p3_cases[] = {
            {67u, 65548u, 16u,     0u, Tier::Tier8},   // Tier8: cur_c=67 (2*32+3), coord < 256
            {65u, 65548u, 32u,   128u, Tier::Tier16},  // Tier16: cur_c=65 (2*32+1), cur_r=32, coord>=256
            {65u, 65548u, 32u, 70000u, Tier::Tier32},  // Tier32: cur_c=65 (2*32+1), cur_r=32, coord>=65536
        };
        for (size_t idx = 0u; idx < sizeof(p3_cases) / sizeof(p3_cases[0]); ++idx) {
            const Packed3TierCase& pc = p3_cases[idx];
            BlockData blk;
            blk.init(pc.K, pc.S, 0xC4020180ull + idx);
            std::vector<uint32_t> sys;
            for (uint32_t i = pc.E; i < pc.K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < pc.E; ++j) reps.push_back(pc.rep_base + j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool8.parallel_for_fn());

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 32u;
            cfg.residual_fastpath_max_erasures = 0u;
            const size_t req1 = FountainDecoder::required_workspace_bytes(pc.K, pc.S, cfg, 1u);
            const size_t req8 = FountainDecoder::required_workspace_bytes(pc.K, pc.S, cfg, 8u);

            // 1T exact workspace -> packed panels execute (test_cap == 0)!
            {
                ScopedFountainDiag diag;
                FountainDecodeStats st{};
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req1, {},
                                         FountainDecodeRegime::RegimeA_Direct, true, &st) == Status::Ok);
                REQUIRE(st.active_tier == pc.expected_tier);
                REQUIRE(diag.get(kDiagDirectPacked) >= 1u);
                REQUIRE(diag.get(kDiagDirectPackedFallback) == 0u);
            }
            // 8T exact workspace -> packed panels execute across 8 workers!
            {
                ScopedFountainDiag diag;
                FountainDecodeStats st{};
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req8, pool8.parallel_for_fn(),
                                         FountainDecodeRegime::RegimeA_Direct, true, &st) == Status::Ok);
                REQUIRE(st.active_tier == pc.expected_tier);
                REQUIRE(diag.get(kDiagDirectPacked) >= 1u);
                REQUIRE(diag.get(kDiagDirectPackedFallback) == 0u);
            }
            // 8T 128 KiB borrowed workspace (test_cap == 0!) -> triggers genuine fit_ok==false fallback!
            {
                ScopedFountainDiag diag;
                FountainDecodeStats st{};
                REQUIRE(run_stateless_a5(blk, pkts, cfg, size_t{128u} * 1024u,
                                         pool8.parallel_for_fn(),
                                         FountainDecodeRegime::RegimeA_Direct, true, &st) == Status::Ok);
                REQUIRE(st.active_tier == pc.expected_tier);
                REQUIRE(diag.get(kDiagDirectPackedFallback) >= 1u);
                REQUIRE(diag.get(kDiagDirectPacked) == 0u);
            }
        }

        // Uncapped outer-tile accumulation (`c0 > 0`, full_elems = 32*2100 = 67,200 > 65,536) on Tier16!
        {
            const uint32_t K = 2100u;
            const size_t S = 16384u;
            const uint32_t E = 32u;
            BlockData blk;
            blk.init(K, S, 0xC40201F0ull);
            std::vector<uint32_t> sys;
            sys.reserve(K - E);
            for (uint32_t i = E; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < E; ++j) reps.push_back(j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 32u;
            cfg.residual_fastpath_max_erasures = 0u;
            const size_t req4 = FountainDecoder::required_workspace_bytes(K, S, cfg, 4u);
            ScopedFountainDiag diag;
            FountainDecodeStats st{};
            REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                     FountainDecodeRegime::RegimeA_Direct, true, &st) == Status::Ok);
            REQUIRE(st.active_tier == Tier::Tier16);
            REQUIRE(diag.get(kDiagDirectPacked) >= 2u);
            REQUIRE(diag.get(kDiagDirectPackedFallback) == 0u);
        }

        // Separate outer Cauchy matrix-tiling cap fallback test (E=8, S=65536)
        {
            const uint32_t K = 64u;
            const size_t S = 65536u;
            const uint32_t E = 8u;
            BlockData blk;
            blk.init(K, S, 0xC4020200ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = E; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < E; ++j) reps.push_back(j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 32u;
            cfg.residual_fastpath_max_erasures = 0u;
            const size_t req = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            serval::detail::fountain_set_test_cauchy_matmul_cap(4096u);
            const Status rc = run_stateless_a5(blk, pkts, cfg, req, {},
                                               FountainDecodeRegime::RegimeA_Direct);
            serval::detail::fountain_set_test_cauchy_matmul_cap(0u);
            REQUIRE(rc == Status::Ok);
        }

        // 7-ISA differential parity on low-NR (E=1) & packed micro-panel (E=2, E=4, E=8)
        for (uint32_t E : {1u, 2u, 4u, 8u}) {
            const uint32_t K = 64u;
            const size_t S = (E == 4u) ? 16385u : 16384u;
            BlockData blk;
            blk.init(K, S, 0xC4020300ull + E);
            std::vector<uint32_t> sys;
            for (uint32_t i = E; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < E; ++j) reps.push_back((E == 8u) ? (70000u + j) : j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 32u;
            cfg.residual_fastpath_max_erasures = 0u;
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            const size_t req4 = FountainDecoder::required_workspace_bytes(K, S, cfg, 4u);
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req1, {},
                                         FountainDecodeRegime::RegimeA_Direct) == Status::Ok);
                if (E == 1u || E == 8u) {
                    REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                             FountainDecodeRegime::RegimeA_Direct) == Status::Ok);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // (3) estimate_midpoint_cost & c2_direct_inv_l_deriv shortcut (HorizonSparse
    //     num_dense == 0 with Block-0 survivors) + Hybrid (num_dense >= 1 + C2)
    // ------------------------------------------------------------------------
    {
        // (3a) HorizonSparse (50% survivors + 50% 1-per-block scattered repairs -> Swap-Ratio C2
        //      with num_dense == 0 && num_sys > 0: exercises c2_direct_inv_l_deriv == true!)
        struct SparseC2Case {
            uint32_t K;
            size_t S;
            uint32_t e0;
            uint32_t rep_start;
            uint32_t rep_stride;
            Tier expected_tier;
        };
        const SparseC2Case hs_cases[] = {
            {64u,    65u,  32u,     0u,    1u, Tier::Tier8},   // forced pure C2 GF8 (coord < 256)
            {256u,  129u, 128u,   256u,  257u, Tier::Tier16},  // 1-per-block GF16
            {256u, 1409u, 128u, 70000u,  509u, Tier::Tier32},  // 1-per-block GF32 odd-S
            {1024u, 1408u, 512u, 3000u, 3000u, Tier::Tier32},  // canonical HorizonSparse!
        };
        for (size_t idx = 0u; idx < sizeof(hs_cases) / sizeof(hs_cases[0]); ++idx) {
            const SparseC2Case& hc = hs_cases[idx];
            BlockData blk;
            blk.init(hc.K, hc.S, 0xC4030000ull + idx);
            std::vector<uint32_t> sys;
            for (uint32_t i = hc.e0; i < hc.K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < hc.e0; ++j) reps.push_back(hc.rep_start + j * hc.rep_stride);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());

            FountainConfig cfg{};
            if (idx == 0u) {
                cfg.direct_cauchy_max_erasures = 0u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = hc.K + 1u;
                cfg.sparse_direct_max_count = 0u;
            }
            const size_t req1 = FountainDecoder::required_workspace_bytes(hc.K, hc.S, cfg, 1u);
            const size_t req4 = FountainDecoder::required_workspace_bytes(hc.K, hc.S, cfg, 4u);

            {
                ScopedFountainDiag diag;
                FountainDecodeStats st{};
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req1, {},
                                         FountainDecodeRegime::RegimeC_Sparse, true, &st) == Status::Ok);
                REQUIRE(st.active_tier == hc.expected_tier);
                REQUIRE(st.dense_block_count == 0u);
                REQUIRE(diag.get(kDiagSwapRatioC2) == 1u);
                REQUIRE(diag.get(kDiagMidpointBypass) == 0u);
            }
            REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                     FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
            if (idx < 3u) {
                verify_decode_exact_ws(blk, pkts, cfg, 1u, /*use_borrowed=*/false, {},
                                       FountainDecodeRegime::RegimeC_Sparse, true);
            }
            if (idx == 2u) {
                for (IsaLevel isa : all_isas) {
                    if (!serval::isa_supported(isa)) continue;
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ScopedFountainDiag diag;
                    REQUIRE(run_stateless_a5(blk, pkts, cfg, req1, {},
                                             FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                    REQUIRE(diag.get(kDiagSwapRatioC2) == 1u);
                }
            }
        }

        // (3b) Hybrid num_dense >= 1 + C2 (c2_direct_inv_l_deriv == false -> Asp_at_L0 / inv_Asp_at_L0)
        for (uint32_t tier_idx = 0u; tier_idx < 3u; ++tier_idx) {
            const uint32_t K = (tier_idx == 0u) ? 64u : 256u;
            const size_t S = 129u;
            const uint32_t n_dense = (tier_idx == 0u) ? 16u : 64u;
            const uint32_t n_sparse = (tier_idx == 0u) ? 16u : 64u;
            const uint32_t e0 = n_dense + n_sparse;
            BlockData blk;
            blk.init(K, S, 0xC4030100ull + tier_idx);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            // Dense block 1 (contiguous)
            for (uint32_t j = 0u; j < n_dense; ++j) reps.push_back(j);
            // Sparse scattered repairs (> tau_c1); for K=64 Tier8, split 8+8 across blocks 2 & 3
            // so each sparse block has count=8 < n_dense=16 while staying strictly < 256 (Tier8)!
            if (tier_idx == 0u) {
                for (uint32_t j = 0u; j < 8u; ++j) reps.push_back(64u + j * 4u);
                for (uint32_t j = 0u; j < 8u; ++j) reps.push_back(128u + j * 4u);
            } else {
                const uint32_t sp_base = (tier_idx == 1u) ? 512u : 70000u;
                for (uint32_t j = 0u; j < n_sparse; ++j) reps.push_back(sp_base + j * 257u);
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = n_dense;
            cfg.sparse_direct_max_count = 0u;
            const size_t req4 = FountainDecoder::required_workspace_bytes(K, S, cfg, 4u);
            ScopedFountainDiag diag;
            FountainDecodeStats st{};
            REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                     FountainDecodeRegime::RegimeBC_Hybrid, true, &st) == Status::Ok);
            REQUIRE(st.dense_block_count >= 1u);
            REQUIRE(st.sparse_repair_count == n_sparse);
            REQUIRE(diag.get(kDiagSwapRatioC2) == 1u);
        }
    }

    // ------------------------------------------------------------------------
    // (4) Tier-32 CCD-Local Collaborative 2D-Blocked Dense Path
    //     (K in {32768, 50000, 65536, 131072}, D=1/D=2/num_sys==0, odd/tail S,
    //      borrowed+staged, tight-WS fallback, 1T/4T, key-ISA parity)
    // ------------------------------------------------------------------------
    {
        struct T32CollabCase {
            uint32_t K;
            size_t S;
            uint32_t loss_pct;   // 5, 50, 70 (D=2), or 100 (num_sys==0)
            bool check_1t_and_staged;
        };
        const T32CollabCase t32_cases[] = {
            {32768u,  1408u,  50u, true},   // log_t=15, tail w=32, 1T+4T+staged
            {32768u,  1409u,   5u, false},  // log_t=15, odd-S, 5% sparse subblocks
            {50000u,  1408u,  50u, false},  // log_t=16, shortened (empty base>=K subblocks)
            {65536u,  1408u,  50u, false},  // log_t=16, D=1 50%
            {65536u,  1408u,  70u, false},  // log_t=16, D=2 70% (2 dense blocks!)
            {65535u,   256u, 100u, false},  // log_t=16, shortened num_sys==0 (100% loss, bypasses complete-block!)
            {131072u,  256u,  50u, false},  // log_t=17, m_top=9 (fft_gf16 top + sub_sh>=65536 fft_gf32!)
        };
        for (size_t idx = 0u; idx < sizeof(t32_cases) / sizeof(t32_cases[0]); ++idx) {
            const T32CollabCase& tc = t32_cases[idx];
            const uint32_t e0 = (tc.loss_pct == 100u)
                                    ? tc.K
                                    : std::max<uint32_t>(1u, (tc.K * tc.loss_pct) / 100u);
            BlockData blk;
            blk.init(tc.K, tc.S, 0xC4040000ull + idx);
            std::vector<uint32_t> sys;
            sys.reserve(tc.K - e0);
            std::vector<uint8_t> erased(tc.K, 0u);
            for (uint32_t i = 0u; i < e0; ++i) {
                uint32_t p = static_cast<uint32_t>((static_cast<uint64_t>(i) * tc.K) / e0);
                while (erased[p]) p = (p + 1u) % tc.K;
                erased[p] = 1u;
            }
            for (uint32_t i = 0u; i < tc.K; ++i) {
                if (!erased[i]) sys.push_back(i);
            }
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            if (tc.loss_pct == 70u) {
                // Spread across 2 dense blocks (block 1 & block 2)
                const uint32_t T = next_pow2(tc.K);
                const uint32_t half = e0 / 2u;
                for (uint32_t j = 0u; j < half; ++j) reps.push_back(j * 2u);
                for (uint32_t j = 0u; j < e0 - half; ++j) reps.push_back(T + j * 2u);
            } else {
                // Ensure Tier32 even for K=32768 (T=32768 -> repair block 2 starts at coord 65536!)
                const uint32_t T = next_pow2(tc.K);
                const uint32_t base_rep = (T < 65536u) ? T : 0u;
                for (uint32_t j = 0u; j < e0; ++j) reps.push_back(base_rep + j);
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());

            FountainConfig cfg{};
            const size_t req4 = FountainDecoder::required_workspace_bytes(tc.K, tc.S, cfg, 4u);
            {
                ScopedFountainDiag diag;
                FountainDecodeStats st{};
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                         FountainDecodeRegime::RegimeB_Dense, true, &st) == Status::Ok);
                REQUIRE(st.active_tier == Tier::Tier32);
                REQUIRE(diag.get(kDiagRegbCompact) == 1u);
                REQUIRE(diag.get(kDiagLastCompactWSlab) == 64u);
                REQUIRE(diag.get(kDiagLastCompactPlaneStagger) == 64u);
                if (tc.loss_pct == 70u) {
                    REQUIRE(st.dense_block_count == 2u);
                }
            }

            if (tc.check_1t_and_staged) {
                const size_t req1 = FountainDecoder::required_workspace_bytes(tc.K, tc.S, cfg, 1u);
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req1, {},
                                         FountainDecodeRegime::RegimeB_Dense) == Status::Ok);
                // Stateful staged decode (!direct_wire) on 4T collab path
                verify_decode_exact_ws(blk, pkts, cfg, 4u, /*use_borrowed=*/false,
                                       pool4.parallel_for_fn(),
                                       FountainDecodeRegime::RegimeB_Dense, true);
                // Tight-WS fallback/step-down (borrowed-only 20 MiB workspace < 32 MiB full slab
                // -> cleanly falls back to tiled compact path and stays bit-exact!)
                REQUIRE(run_stateless_a5(blk, pkts, cfg, size_t{20u} * 1024u * 1024u,
                                         pool4.parallel_for_fn(),
                                         FountainDecodeRegime::RegimeB_Dense) == Status::Ok);
            }
        }

        // Targeted log_t=18 (K=262144, m_top=10 outer 2-stage LCH split under 0x11D):
        // dense-only (k_s==0), nonzero dense shift (coord 262144..393215), partial-width S=140 (L=35 < 64),
        // verified with collab path diagnostics + 1T reference bit-exact comparison (B-P2-03).
        {
            const uint32_t K = 262144u;
            const size_t S = 140u;  // L = 35 < 64 partial-width tail slice
            const uint32_t e0 = 131072u;
            BlockData blk;
            blk.init(K, S, 0xC4041800ull);
            std::vector<uint32_t> sys;
            sys.reserve(K - e0);
            for (uint32_t i = 0u; i < K; i += 2u) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j * 2u);  // block 1 -> coord 262144 + 2j (nonzero shift)
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());

            FountainConfig cfg{};
            const size_t req4 = std::max<size_t>(
                FountainDecoder::required_workspace_bytes(K, S, cfg, 4u),
                size_t{160u} * 1024u * 1024u);
            {
                ScopedFountainDiag diag;
                FountainDecodeStats st4{};
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                         FountainDecodeRegime::RegimeB_Dense, true, &st4) == Status::Ok);
                REQUIRE(st4.active_tier == Tier::Tier32);
                REQUIRE(st4.dense_block_count == 1u);
                REQUIRE(st4.sparse_repair_count == 0u);
                REQUIRE(diag.get(kDiagRegbCompact) == 1u);
                REQUIRE(diag.get(kDiagLastCompactWSlab) == 64u);
                REQUIRE(diag.get(kDiagLastCompactPlaneStagger) == 64u);
            }
            // Bit-exact comparison against 1T reference decode
            const size_t req1 = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
            REQUIRE(run_stateless_a5(blk, pkts, cfg, req1, {},
                                     FountainDecodeRegime::RegimeB_Dense) == Status::Ok);
        }

        // Key-ISA parity on Tier-32 collab 2D-blocked dense path (K=32768, S=129 odd-S, 4T)
        {
            const uint32_t K = 32768u;
            const size_t S = 129u;
            const uint32_t e0 = 16384u;
            BlockData blk;
            blk.init(K, S, 0xC4040100ull);
            std::vector<uint32_t> sys;
            sys.reserve(K - e0);
            for (uint32_t i = 0u; i < K; i += 2u) sys.push_back(i);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(32768u + j * 2u);  // coord >= 65536
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
            FountainConfig cfg{};
            const size_t req4 = FountainDecoder::required_workspace_bytes(K, S, cfg, 4u);
            for (IsaLevel isa : key_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ScopedFountainDiag diag;
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                         FountainDecodeRegime::RegimeB_Dense) == Status::Ok);
                REQUIRE(diag.get(kDiagRegbCompact) == 1u);
                REQUIRE(diag.get(kDiagLastCompactWSlab) == 64u);
            }
        }
    }

    // ------------------------------------------------------------------------
    // (5) Midpoint Root-Spectrum Preservation:
    //     K in {32 (GF8), 1023 (GF16), 1024 (GF16/GF32), 1025 (asymmetric!),
    //     2400 (need_upper_half == false!), 4096}, dual-packed & single-tree,
    //     1T & 4T, 0xA5 arena, and 7-ISA parity!
    // ------------------------------------------------------------------------
    {
        struct RootSpecCase {
            uint32_t K;
            size_t S;
            uint32_t e0;
            uint32_t rep_base;
            uint32_t rep_stride;
            bool lower_only;  // erase [0, e0) to test need_upper_half == false!
            Tier expected_tier;
        };
        const RootSpecCase rs_cases[] = {
            {32u,     64u,   31u,     0u,    1u, false, Tier::Tier8},   // GF8 root-spec
            {32u,     64u,   24u,     0u,    1u, false, Tier::Tier8},   // GF8 75%
            {1023u,   64u, 1013u,    60u,   60u, false, Tier::Tier16},  // GF16 shortened
            {1023u, 1408u, 1013u,    60u,   60u, false, Tier::Tier16},  // GF16 single-tree
            {1024u,    1u, 1014u, 70000u,  500u, false, Tier::Tier32},  // GF32 dual S=1
            {1024u,    5u, 1014u, 70000u,  500u, false, Tier::Tier32},  // GF32 dual S=5
            {1024u,  128u, 1014u, 70000u,  500u, false, Tier::Tier32},  // GF32 dual 4-way par
            {1024u, 1409u, 1014u, 70000u,  500u, false, Tier::Tier32},  // GF32 single-tree odd-S
            {1025u,   65u, 1015u, 70000u,  500u, false, Tier::Tier32},  // asymmetric use_root_spec_l=0, r=1!
            {1025u, 1408u, 1015u, 70000u,  500u, false, Tier::Tier32},  // asymmetric single-tree!
            {2400u,   64u, 1800u, 70000u, 1000u, true,  Tier::Tier32},  // need_upper_half == false (dual)!
            {2400u, 1408u, 1800u, 70000u, 1000u, true,  Tier::Tier32},  // need_upper_half == false (single)!
            {4096u,   64u, 4055u, 70000u, 1000u, false, Tier::Tier32},  // 4K dual 1T+4T
            {4096u, 1408u, 4055u, 70000u, 1000u, false, Tier::Tier32},  // 4K single-tree 1T+4T
        };
        for (size_t idx = 0u; idx < sizeof(rs_cases) / sizeof(rs_cases[0]); ++idx) {
            const RootSpecCase& rc = rs_cases[idx];
            BlockData blk;
            blk.init(rc.K, rc.S, 0xC4050000ull + idx);
            std::vector<uint32_t> sys;
            if (rc.lower_only) {
                for (uint32_t i = rc.e0; i < rc.K; ++i) sys.push_back(i);
            } else {
                std::vector<uint8_t> erased(rc.K, 0u);
                for (uint32_t i = 0u; i < rc.e0; ++i) {
                    uint32_t p = static_cast<uint32_t>((static_cast<uint64_t>(i) * rc.K) / rc.e0);
                    while (erased[p]) p = (p + 1u) % rc.K;
                    erased[p] = 1u;
                }
                for (uint32_t i = 0u; i < rc.K; ++i) {
                    if (!erased[i]) sys.push_back(i);
                }
            }
            std::vector<uint32_t> reps;
            reps.reserve(rc.e0);
            for (uint32_t j = 0u; j < rc.e0; ++j) reps.push_back(rc.rep_base + j * rc.rep_stride);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = rc.K + 1u;
            cfg.sparse_direct_max_count = 0u;
            const size_t req1 = FountainDecoder::required_workspace_bytes(rc.K, rc.S, cfg, 1u);
            const size_t req4 = FountainDecoder::required_workspace_bytes(rc.K, rc.S, cfg, 4u);

            {
                ScopedFountainDiag diag;
                FountainDecodeStats st{};
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req1, {},
                                         FountainDecodeRegime::RegimeC_Sparse, true, &st) == Status::Ok);
                REQUIRE(st.active_tier == rc.expected_tier);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            }
            {
                ScopedFountainDiag diag;
                REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                         FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
            }
            // 7-ISA parity on asymmetric K=1025, dual K=1024 S=128, and need_upper_half==false K=2400
            if (idx == 6u || idx == 8u || idx == 10u) {
                for (IsaLevel isa : all_isas) {
                    if (!serval::isa_supported(isa)) continue;
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ScopedFountainDiag diag;
                    REQUIRE(run_stateless_a5(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                             FountainDecodeRegime::RegimeC_Sparse) == Status::Ok);
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                }
            }
        }
    }
}

// ============================================================================
// [16/16] Wave C-4.5 Item #3.1:
//   FountainDecoder::required_disjoint_decode_block_workspace_bytes
// ============================================================================

void test_wave_c45_disjoint_decode_block_workspace() {
    std::printf("[16/16] Wave C-4.5 #3.1: required_disjoint_decode_block_workspace_bytes...\n");

    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecodeStats;
    using serval::FountainDecoder;
    using serval::ParallelForFn;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Tier;
    using serval::Workspace;

    constexpr size_t kMiB = size_t{1024u} * 1024u;
    constexpr size_t kKiB = size_t{1024u};

    // ------------------------------------------------------------------------
    // (1) Concrete RAM savings, max_threads=0->1 normalization, monotonicity,
    //     and invalid / size_t-overflow guards
    // ------------------------------------------------------------------------
    {
        const size_t full_16k_1t = FountainDecoder::required_workspace_bytes(16384u, 65536u, {}, 1u);
        const size_t disj_16k_0t =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(16384u, 65536u);
        const size_t disj_16k_1t =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(16384u, 65536u, {}, 1u);
        const size_t full_16k_8t = FountainDecoder::required_workspace_bytes(16384u, 65536u, {}, 8u);
        const size_t disj_16k_8t =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(16384u, 65536u, {}, 8u);
        REQUIRE(disj_16k_0t > 0u);
        REQUIRE(disj_16k_0t == disj_16k_1t);
        REQUIRE(disj_16k_1t < 120u * kMiB);
        REQUIRE(full_16k_1t > disj_16k_1t + 1024u * kMiB);
        REQUIRE(disj_16k_1t * 10u <= full_16k_1t);
        REQUIRE(disj_16k_8t >= disj_16k_1t);
        REQUIRE(disj_16k_8t < 210u * kMiB);
        REQUIRE(full_16k_8t > disj_16k_8t + 1024u * kMiB);

        const size_t full_4k_1t = FountainDecoder::required_workspace_bytes(4096u, 65536u, {}, 1u);
        const size_t disj_4k_1t =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(4096u, 65536u, {}, 1u);
        REQUIRE(disj_4k_1t > 0u && disj_4k_1t < 32u * kMiB);
        REQUIRE(full_4k_1t > disj_4k_1t + 256u * kMiB);

        const size_t full_1k_1408 = FountainDecoder::required_workspace_bytes(1024u, 1408u, {}, 1u);
        const size_t disj_1k_1408 =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(1024u, 1408u, {}, 1u);
        REQUIRE(disj_1k_1408 > 0u && disj_1k_1408 < 8u * kMiB);
        REQUIRE(full_1k_1408 > disj_1k_1408 + 1500u * kKiB);

        // Broad monotonicity & disjoint <= full sweep across K, S, threads, and custom configs.
        const uint32_t k_grid[] = {
            1u, 2u, 3u, 7u, 16u, 64u, 255u, 256u, 257u, 1023u, 1024u, 4096u, 16384u, 65536u,
            FountainDecoder::kMaxK
        };
        const size_t s_grid[] = {1u, 2u, 3u, 4u, 5u, 63u, 64u, 65u, 1408u, 1409u, 65536u};
        const uint32_t t_grid[] = {0u, 1u, 2u, 4u, 8u, 16u, 64u, 128u, 0xFFFFFFFFu};

        FountainConfig cfg_cap2{};
        cfg_cap2.max_parallel_threads = 2u;
        FountainConfig cfg_huge_slab{};
        cfg_huge_slab.parallel_min_slab_bytes =
            std::numeric_limits<size_t>::max() - (serval::kCacheLineBytes - 1u);
        const FountainConfig cfgs[] = {FountainConfig{}, cfg_cap2, cfg_huge_slab};

        for (const FountainConfig& cfg : cfgs) {
            for (uint32_t K : k_grid) {
                for (size_t S : s_grid) {
                    if (K == FountainDecoder::kMaxK && S > 64u) {
                        continue;
                    }
                    const size_t d0 =
                        FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 0u);
                    const size_t d1 =
                        FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 1u);
                    REQUIRE(d0 == d1);
                    size_t prev_d = 0u;
                    for (uint32_t nt : t_grid) {
                        const size_t d =
                            FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, nt);
                        const size_t f =
                            FountainDecoder::required_workspace_bytes(K, S, cfg, nt);
                        if (f > 0u) {
                            REQUIRE(d > 0u);
                            REQUIRE(d <= f);
                            REQUIRE(d >= prev_d);
                            prev_d = d;
                        }
                    }
                    // Clamping above kMaxThreadsBudget (128) is idempotent.
                    REQUIRE(
                        FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                            K, S, cfg, 128u) ==
                        FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                            K, S, cfg, 0xFFFFFFFFu));
                }
            }
        }
        // max_parallel_threads == 2 caps threads at 2.
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    4096u, 1408u, cfg_cap2, 2u) ==
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    4096u, 1408u, cfg_cap2, 64u));

        // Invalid argument & size_t overflow guards MUST return 0.
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(0u, 64u) == 0u);
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    FountainDecoder::kMaxK + 1u, 64u) == 0u);
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    0xFFFFFFFFu, 64u) == 0u);
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(64u, 0u) == 0u);
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    64u, std::numeric_limits<size_t>::max()) == 0u);
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    64u, std::numeric_limits<size_t>::max() - 2u) == 0u);
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    64u, std::numeric_limits<size_t>::max() - 3u) == 0u);

        FountainConfig bad_cfg{};
        bad_cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max();
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    64u, 64u, bad_cfg, 1u) == 0u);
        bad_cfg.parallel_min_slab_bytes =
            std::numeric_limits<size_t>::max() - (serval::kCacheLineBytes - 2u);
        REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    64u, 64u, bad_cfg, 1u) == 0u);

        const size_t huge_s = (sizeof(size_t) >= 8u)
                                  ? (size_t{1u} << 58u)
                                  : (size_t{1u} << 26u);
        for (uint32_t nt : {0u, 1u, 8u}) {
            REQUIRE(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                        9u, huge_s, FountainConfig{}, nt) == 0u);
        }
    }

    ThreadPool pool4(4u);

    // Helper: run decode_block_stateless (and optionally member decode_block) on an exact-size
    // 0xA5-poisoned workspace with optional 0..63-byte entry alignment prefix.
    auto run_disjoint_exact = [](const BlockData& blk,
                                 const EncodedPackets& pkts,
                                 const FountainConfig& cfg,
                                 size_t ws_bytes,
                                 ParallelForFn pfor,
                                 FountainDecodeRegime exp_regime,
                                 Tier exp_tier,
                                 bool check_member,
                                 size_t prefix_bytes = 0u,
                                 FountainDecodeStats* out_st = nullptr) -> Status {
        ExactAlignedBuffer arena(prefix_bytes + ws_bytes);
        REQUIRE(arena.ptr != nullptr);
        std::memset(arena.ptr, 0xA5, prefix_bytes + ws_bytes);
        Workspace ws = arena.workspace();
        uint8_t* prefix_ptr = nullptr;
        const uint8_t prefix_fill = static_cast<uint8_t>(0x30u ^ (prefix_bytes & 0x3Fu));
        if (prefix_bytes > 0u) {
            prefix_ptr = static_cast<uint8_t*>(ws.alloc_bytes(prefix_bytes, 1u));
            REQUIRE(prefix_ptr != nullptr);
            std::memset(prefix_ptr, prefix_fill, prefix_bytes);
        }
        REQUIRE(ws.used() == prefix_bytes);
        REQUIRE(ws.remaining() == ws_bytes);

        std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
        std::vector<uint8_t*> out_ptrs(blk.K);
        for (uint32_t i = 0u; i < blk.K; ++i) {
            out_ptrs[i] = out.data() + static_cast<size_t>(i) * blk.S;
        }
        FountainDecodeStats st{};
        st.k = 0xDEAD0001u;
        st.active_tier = Tier::Tier32;
        st.regime = FountainDecodeRegime::None;
        const Status rc = FountainDecoder::decode_block_stateless(
            blk.K, blk.S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
            static_cast<uint32_t>(pkts.ids.size()), out_ptrs.data(), ws, pfor, cfg, &st);
        REQUIRE(ws.used() == prefix_bytes);
        for (size_t b = 0u; b < prefix_bytes; ++b) {
            REQUIRE(prefix_ptr[b] == prefix_fill);
        }
        if (rc == Status::Ok) {
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            REQUIRE(st.regime == exp_regime);
            REQUIRE(st.active_tier == exp_tier);
            if (out_st != nullptr) {
                *out_st = st;
            }
        } else {
            // Atomic failure: outputs and out_stats remain untouched.
            for (size_t b = 0u; b < out.size(); ++b) {
                REQUIRE(out[b] == 0x5Au);
            }
            REQUIRE(st.k == 0xDEAD0001u);
            REQUIRE(st.regime == FountainDecodeRegime::None);
        }

        if (check_member && prefix_bytes == 0u) {
            ExactAlignedBuffer arena_m(ws_bytes);
            REQUIRE(arena_m.ptr != nullptr);
            std::memset(arena_m.ptr, 0xA5, ws_bytes);
            Workspace ws_m = arena_m.workspace();
            std::vector<uint8_t> out_m(blk.storage.size(), 0x5Au);
            std::vector<uint8_t*> out_m_ptrs(blk.K);
            for (uint32_t i = 0u; i < blk.K; ++i) {
                out_m_ptrs[i] = out_m.data() + static_cast<size_t>(i) * blk.S;
            }
            FountainDecoder dec;
            const Status rc_m = dec.decode_block(
                blk.K, blk.S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                static_cast<uint32_t>(pkts.ids.size()), out_m_ptrs.data(), ws_m, pfor, cfg);
            REQUIRE(rc_m == rc);
            if (rc_m == Status::Ok) {
                REQUIRE(std::memcmp(out_m.data(), blk.storage.data(), blk.storage.size()) == 0);
                REQUIRE(dec.last_stats().regime == exp_regime);
                REQUIRE(dec.active_tier() == exp_tier);
            } else {
                REQUIRE(ws_m.used() == 0u);
                REQUIRE(!dec.initialized());
                for (size_t b = 0u; b < out_m.size(); ++b) {
                    REQUIRE(out_m[b] == 0x5Au);
                }
            }
        }
        return rc;
    };

    // ------------------------------------------------------------------------
    // (2) Exact-fit (`disjoint_req`) + `disjoint_req - 1` & tight undersized
    //     across ALL 3 tiers, ALL 6 regimes (+ C2 vs Midpoint), odd & aligned S,
    //     1T & 4T, stateless + member decode_block
    // ------------------------------------------------------------------------
    {
        struct DisjointCase {
            uint32_t K;
            size_t S;
            uint32_t e0;
            uint32_t rep_mode;  // 0=ZeroLoss, 1=Contig, 2=Hybrid(dense+sparse), 3=ScatteredC2, 4=ScatteredMidpoint
            uint32_t rep_base;
            FountainDecodeRegime exp_regime;
            Tier exp_tier;
        };
        const DisjointCase cases[] = {
            // ZeroLoss (all 3 tiers via K=64/300; Tier32 base via K=65536 skipped here -> Tier8/16 + Tier32 repair below)
            {64u,   65u,    0u, 0u,     0u, FountainDecodeRegime::ZeroLoss,        Tier::Tier8},
            {300u, 1409u,   0u, 0u,     0u, FountainDecodeRegime::ZeroLoss,        Tier::Tier16},
            // RegimeA_Direct across all 3 tiers (odd & 4B-aligned S)
            {64u,   65u,    4u, 1u,     0u, FountainDecodeRegime::RegimeA_Direct,  Tier::Tier8},
            {300u, 1408u,   6u, 1u,     0u, FountainDecodeRegime::RegimeA_Direct,  Tier::Tier16},
            {64u,  1409u,   4u, 1u, 70000u, FountainDecodeRegime::RegimeA_Direct,  Tier::Tier32},
            // RegimeA_Residual across all 3 tiers
            {64u,  1408u,  20u, 1u,     0u, FountainDecodeRegime::RegimeA_Residual, Tier::Tier8},
            {300u, 1409u,  36u, 1u,     0u, FountainDecodeRegime::RegimeA_Residual, Tier::Tier16},
            {128u, 1408u,  24u, 1u, 70000u, FountainDecodeRegime::RegimeA_Residual, Tier::Tier32},
            // RegimeB_Dense across all 3 tiers
            {64u,    5u,   32u, 1u,     0u, FountainDecodeRegime::RegimeB_Dense,   Tier::Tier8},
            {300u, 1409u, 150u, 1u,     0u, FountainDecodeRegime::RegimeB_Dense,   Tier::Tier16},
            {256u, 1408u, 128u, 1u, 70000u, FountainDecodeRegime::RegimeB_Dense,   Tier::Tier32},
            // RegimeBC_Hybrid across all 3 tiers (dense block + scattered sparse points)
            {64u,   65u,   36u, 2u,     0u, FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier8},
            {300u, 1409u, 140u, 2u,     0u, FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier16},
            {256u, 1408u, 120u, 2u, 70000u, FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32},
            // RegimeC_Sparse Swap-Ratio C2 (40% loss -> below midpoint 65% threshold) across all 3 tiers
            {64u,   65u,   26u, 3u,     0u, FountainDecodeRegime::RegimeC_Sparse,  Tier::Tier8},
            {256u, 1409u, 100u, 3u,     0u, FountainDecodeRegime::RegimeC_Sparse,  Tier::Tier16},
            {256u, 1408u, 100u, 3u, 70000u, FountainDecodeRegime::RegimeC_Sparse,  Tier::Tier32},
            // RegimeC_Sparse Midpoint Root-Spectrum-Bypass (>90% loss) across all 3 tiers
            {64u,   65u,   60u, 4u,     0u, FountainDecodeRegime::RegimeC_Sparse,  Tier::Tier8},
            {256u, 1409u, 240u, 4u,     0u, FountainDecodeRegime::RegimeC_Sparse,  Tier::Tier16},
            {256u, 1408u, 240u, 4u, 70000u, FountainDecodeRegime::RegimeC_Sparse,  Tier::Tier32},
        };

        for (size_t idx = 0u; idx < sizeof(cases) / sizeof(cases[0]); ++idx) {
            const DisjointCase& tc = cases[idx];
            BlockData blk;
            blk.init(tc.K, tc.S, 0xC4500100ull + idx);

            std::vector<uint32_t> sys;
            sys.reserve(tc.K - tc.e0);
            for (uint32_t i = tc.e0; i < tc.K; ++i) {
                sys.push_back(i);
            }
            std::vector<uint32_t> reps;
            reps.reserve(tc.e0);
            if (tc.rep_mode == 1u) {
                for (uint32_t j = 0u; j < tc.e0; ++j) {
                    reps.push_back(tc.rep_base + j);
                }
            } else if (tc.rep_mode == 2u) {
                // First half dense in one block, remainder scattered 1 per block.
                const uint32_t n_dense = (tc.e0 * 2u) / 3u;
                const uint32_t T = serval::next_pow2(tc.K);
                for (uint32_t j = 0u; j < n_dense; ++j) {
                    reps.push_back(tc.rep_base + j);
                }
                const uint32_t sp_stride = (tc.exp_tier == Tier::Tier8) ? 1u : (T + 1u);
                for (uint32_t j = n_dense; j < tc.e0; ++j) {
                    if (tc.exp_tier == Tier::Tier8) {
                        // Tier8 K=64 (T=64): blocks 1, 2, 3 hold coords [64..255].
                        // Dense sits in block 1 ([64..127]); put sparse in blocks 2 & 3!
                        const uint32_t sp_i = j - n_dense;
                        const uint32_t blk_off = (sp_i < (tc.e0 - n_dense) / 2u) ? T : (2u * T);
                        reps.push_back(blk_off + (sp_i % T));
                    } else {
                        reps.push_back(tc.rep_base + T * 2u + (j - n_dense) * sp_stride);
                    }
                }
            } else if (tc.rep_mode == 3u || tc.rep_mode == 4u) {
                const uint32_t T = serval::next_pow2(tc.K);
                if (tc.exp_tier == Tier::Tier8) {
                    // Stay strictly in Tier8 (coord < 256 -> repair_idx < 256 - T).
                    for (uint32_t j = 0u; j < tc.e0; ++j) {
                        reps.push_back(j * 3u);
                    }
                } else {
                    const uint32_t stride = (tc.exp_tier == Tier::Tier16) ? 120u : (T + 7u);
                    for (uint32_t j = 0u; j < tc.e0; ++j) {
                        reps.push_back(tc.rep_base + j * stride);
                    }
                }
            }

            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());

            FountainConfig cfg{};
            if (tc.exp_regime == FountainDecodeRegime::RegimeA_Direct) {
                cfg.direct_cauchy_max_erasures = tc.e0;
                cfg.residual_fastpath_max_erasures = 0u;
            } else if (tc.exp_regime == FountainDecodeRegime::RegimeA_Residual) {
                cfg.direct_cauchy_max_erasures = 0u;
                cfg.residual_fastpath_max_erasures = tc.e0;
            } else if (tc.exp_regime == FountainDecodeRegime::RegimeB_Dense) {
                cfg.direct_cauchy_max_erasures = 0u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = 4u;
            } else if (tc.exp_regime == FountainDecodeRegime::RegimeBC_Hybrid) {
                cfg.direct_cauchy_max_erasures = 0u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = (tc.e0 / 2u);
                cfg.sparse_direct_max_count = 0u;
            } else if (tc.exp_regime == FountainDecodeRegime::RegimeC_Sparse) {
                cfg.direct_cauchy_max_erasures = 0u;
                cfg.residual_fastpath_max_erasures = 0u;
                cfg.dense_block_min_packets = tc.K + 1u;
                cfg.sparse_direct_max_count = 0u;
            }

            const size_t req1 =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(tc.K, tc.S, cfg, 1u);
            const size_t req4 =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(tc.K, tc.S, cfg, 4u);
            REQUIRE(req1 > 0u && req4 >= req1);

            // Exact-fit 1T (stateless + member) and 4T (stateless + member).
            {
                ScopedFountainDiag diag;
                REQUIRE(run_disjoint_exact(blk, pkts, cfg, req1, {}, tc.exp_regime, tc.exp_tier,
                                           /*check_member=*/true) == Status::Ok);
                if (tc.rep_mode == 3u) {
                    REQUIRE(diag.get(kDiagSwapRatioC2) == 2u);
                } else if (tc.rep_mode == 4u) {
                    REQUIRE(diag.get(kDiagMidpointBypass) == 2u);
                }
            }
            {
                ScopedFountainDiag diag;
                REQUIRE(run_disjoint_exact(blk, pkts, cfg, req4, pool4.parallel_for_fn(),
                                           tc.exp_regime, tc.exp_tier,
                                           /*check_member=*/true) == Status::Ok);
                if (tc.rep_mode == 3u) {
                    REQUIRE(diag.get(kDiagSwapRatioC2) == 2u);
                } else if (tc.rep_mode == 4u) {
                    REQUIRE(diag.get(kDiagMidpointBypass) == 2u);
                }
            }

            // `req - 1` boundary: MUST never UB/corrupt (either Ok with bit-exact outputs or
            // atomic WorkspaceTooSmall with untouched 0x5A outputs & sentinel stats).
            const Status rc_m1 = run_disjoint_exact(
                blk, pkts, cfg, req1 - 1u, {}, tc.exp_regime, tc.exp_tier, /*check_member=*/true);
            REQUIRE(rc_m1 == Status::Ok || rc_m1 == Status::WorkspaceTooSmall);

            // Genuinely undersized workspace (0 B and 128 B): MUST fail cleanly with
            // Status::WorkspaceTooSmall and 100% atomic preservation of outputs & stats.
            REQUIRE(run_disjoint_exact(blk, pkts, cfg, 128u, {}, tc.exp_regime, tc.exp_tier,
                                       /*check_member=*/true) == Status::WorkspaceTooSmall);
            {
                Workspace ws_zero;
                std::vector<uint8_t> out_z(blk.storage.size(), 0x5Au);
                std::vector<uint8_t*> out_z_ptrs(tc.K);
                for (uint32_t i = 0u; i < tc.K; ++i) {
                    out_z_ptrs[i] = out_z.data() + static_cast<size_t>(i) * tc.S;
                }
                FountainDecodeStats st_z{};
                st_z.k = 0xBAD00001u;
                REQUIRE(FountainDecoder::decode_block_stateless(
                            tc.K, tc.S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(), tc.K,
                            out_z_ptrs.data(), ws_zero, {}, cfg, &st_z) ==
                        Status::WorkspaceTooSmall);
                REQUIRE(ws_zero.used() == 0u);
                REQUIRE(st_z.k == 0xBAD00001u);
                for (uint8_t b : out_z) {
                    REQUIRE(b == 0x5Au);
                }
            }
        }

        // Real 256 MiB large-block disjoint proof: K=4096, S=65536 inside ~19-30 MiB disjoint_req
        // (vs ~276+ MiB required_workspace_bytes), verifying both RegimeB_Dense & RegimeA_Residual!
        {
            const uint32_t K = 4096u;
            const size_t S = 65536u;
            BlockData blk;
            blk.init(K, S, 0xC4504096ull);

            // (a) RegimeA_Residual (E=31, 4T)
            {
                const uint32_t E = 31u;
                std::vector<uint32_t> sys;
                sys.reserve(K - E);
                for (uint32_t i = E; i < K; ++i) sys.push_back(i);
                std::vector<uint32_t> reps;
                for (uint32_t j = 0u; j < E; ++j) reps.push_back(j);
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
                FountainConfig cfg{};
                const size_t full4 = FountainDecoder::required_workspace_bytes(K, S, cfg, 4u);
                const size_t disj4 =
                    FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 4u);
                REQUIRE(full4 > disj4 + 250u * kMiB);
                REQUIRE(run_disjoint_exact(blk, pkts, cfg, disj4, pool4.parallel_for_fn(),
                                           FountainDecodeRegime::RegimeA_Residual, Tier::Tier16,
                                           /*check_member=*/false) == Status::Ok);
            }
            // (b) RegimeB_Dense (E=1024, 4T)
            {
                const uint32_t E = 1024u;
                std::vector<uint32_t> sys;
                sys.reserve(K - E);
                for (uint32_t i = E; i < K; ++i) sys.push_back(i);
                std::vector<uint32_t> reps;
                reps.reserve(E);
                for (uint32_t j = 0u; j < E; ++j) reps.push_back(j);
                EncodedPackets pkts;
                encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());
                FountainConfig cfg{};
                const size_t disj4 =
                    FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 4u);
                REQUIRE(run_disjoint_exact(blk, pkts, cfg, disj4, pool4.parallel_for_fn(),
                                           FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                           /*check_member=*/false) == Status::Ok);
            }
        }
    }

    // ------------------------------------------------------------------------
    // (3) ALL 64 entry alignment offsets (`ws.used() % 64 in [0..63]`) AND
    //     ALL 64 misaligned external base pointers (`raw + [0..63]`) across
    //     all 3 tiers (Tier8, Tier16, Tier32) + `req - 1` boundary sweep
    // ------------------------------------------------------------------------
    {
        struct AlignCase {
            uint32_t K;
            size_t S;
            uint32_t e0;
            uint32_t rep_base;
            Tier exp_tier;
            FountainDecodeRegime exp_regime;
            bool sparse;
        };
        const AlignCase acases[] = {
            {64u,   65u,  20u,     0u, Tier::Tier8,  FountainDecodeRegime::RegimeB_Dense,  false},
            {300u, 1409u, 80u,     0u, Tier::Tier16, FountainDecodeRegime::RegimeB_Dense,  false},
            {128u, 1408u, 96u, 70000u, Tier::Tier32, FountainDecodeRegime::RegimeC_Sparse, true},
        };

        for (size_t idx = 0u; idx < sizeof(acases) / sizeof(acases[0]); ++idx) {
            const AlignCase& ac = acases[idx];
            BlockData blk;
            blk.init(ac.K, ac.S, 0xC450A000ull + idx);
            std::vector<uint32_t> sys;
            for (uint32_t i = ac.e0; i < ac.K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            const uint32_t stride = ac.sparse ? (serval::next_pow2(ac.K) + 5u) : 1u;
            for (uint32_t j = 0u; j < ac.e0; ++j) reps.push_back(ac.rep_base + j * stride);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            if (ac.sparse) {
                cfg.dense_block_min_packets = ac.K + 1u;
                cfg.sparse_direct_max_count = 0u;
            }
            const size_t req =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(ac.K, ac.S, cfg, 1u);
            REQUIRE(req > 0u);

            // (3a) All 64 ws.used() prefix offsets [0..63] with exact ws.remaining() == req
            for (size_t off = 0u; off < 64u; ++off) {
                REQUIRE(run_disjoint_exact(blk, pkts, cfg, req, {}, ac.exp_regime, ac.exp_tier,
                                           /*check_member=*/false, off) == Status::Ok);
                if ((off & 15u) == 15u) {
                    const Status rc_m1 = run_disjoint_exact(
                        blk, pkts, cfg, req - 1u, {}, ac.exp_regime, ac.exp_tier,
                        /*check_member=*/false, off);
                    REQUIRE(rc_m1 == Status::Ok || rc_m1 == Status::WorkspaceTooSmall);
                }
            }

            // (3b) All 64 misaligned external base pointers (raw + misalign, exact `req` bytes)
            //      with pre/post 0xCC guard bytes verifying zero OOB writes!
            constexpr size_t kGuard = 64u;
            std::vector<uint8_t> raw(kGuard + 64u + req + kGuard, 0xCCu);
            std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
            std::vector<uint8_t*> out_ptrs(ac.K);
            for (uint32_t i = 0u; i < ac.K; ++i) {
                out_ptrs[i] = out.data() + static_cast<size_t>(i) * ac.S;
            }
            for (size_t misalign = 0u; misalign < 64u; ++misalign) {
                std::memset(raw.data(), 0xCC, raw.size());
                uint8_t* const ext_base = raw.data() + kGuard + misalign;
                std::memset(ext_base, 0xA5, req);
                std::memset(out.data(), 0x5A, out.size());
                Workspace ws = Workspace::from_external(ext_base, req);
                FountainDecodeStats st{};
                REQUIRE(FountainDecoder::decode_block_stateless(
                            ac.K, ac.S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(), ac.K,
                            out_ptrs.data(), ws, {}, cfg, &st) == Status::Ok);
                REQUIRE(ws.used() == 0u);
                REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
                REQUIRE(st.active_tier == ac.exp_tier);
                REQUIRE(st.regime == ac.exp_regime);
                for (size_t b = 0u; b < kGuard + misalign; ++b) {
                    REQUIRE(raw[b] == 0xCCu);
                }
                for (size_t b = kGuard + misalign + req; b < raw.size(); ++b) {
                    REQUIRE(raw[b] == 0xCCu);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // (4) Interleaved-bounding-box disjoint buffers (Catch #3!):
    //     Forces `preflight_borrowed_survivors` to allocate DstInterval[K] +
    //     uint32_t[K] inside `disjoint_req`, plus exact preflight-short boundary,
    //     plus nullable & exact in-place surviving source outputs.
    // ------------------------------------------------------------------------
    {
        struct InterleavedCase {
            uint32_t K;
            size_t S;
            uint32_t e0;
            uint32_t rep_base;
            Tier exp_tier;
            FountainDecodeRegime exp_regime;
        };
        const InterleavedCase icases[] = {
            {64u,     1u,   0u,     0u, Tier::Tier8,  FountainDecodeRegime::ZeroLoss},
            {64u,     1u,  20u,     0u, Tier::Tier8,  FountainDecodeRegime::RegimeB_Dense},
            {1024u,   1u,   0u,     0u, Tier::Tier16, FountainDecodeRegime::ZeroLoss},
            {1024u,   1u, 300u,     0u, Tier::Tier16, FountainDecodeRegime::RegimeB_Dense},
            {1024u, 1409u, 300u,    0u, Tier::Tier16, FountainDecodeRegime::RegimeB_Dense},
            {256u,   65u, 100u, 70000u, Tier::Tier32, FountainDecodeRegime::RegimeB_Dense},
        };

        for (size_t idx = 0u; idx < sizeof(icases) / sizeof(icases[0]); ++idx) {
            const InterleavedCase& ic = icases[idx];
            BlockData blk;
            blk.init(ic.K, ic.S, 0xC450B000ull + idx);
            std::vector<uint32_t> sys;
            for (uint32_t i = ic.e0; i < ic.K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < ic.e0; ++j) reps.push_back(ic.rep_base + j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts, pool4.parallel_for_fn());

            // Lay out ONE contiguous arena with strictly interleaved disjoint pairs:
            //   [in_0, out_0, in_1, out_1, ..., in_{K-1}, out_{K-1}]
            // so `in_lo < out_hi && out_lo < in_hi` AND `any_in_hits_out_bbox &&
            // any_out_hits_in_bbox` are ALL true (triggering O(K log K) preflight!).
            const size_t slot_bytes = std::max<size_t>(ic.S, serval::align_up(ic.S, 4u));
            std::vector<uint8_t> interleaved(static_cast<size_t>(ic.K) * 2u * slot_bytes, 0x5Au);
            std::vector<const uint8_t*> in_ptrs(ic.K, nullptr);
            std::vector<uint8_t*> out_ptrs(ic.K, nullptr);
            for (uint32_t i = 0u; i < ic.K; ++i) {
                uint8_t* const in_slot =
                    interleaved.data() + static_cast<size_t>(2u * i) * slot_bytes;
                uint8_t* const out_slot =
                    interleaved.data() + static_cast<size_t>(2u * i + 1u) * slot_bytes;
                std::memcpy(in_slot, pkts.ptrs[i], pkts.lens[i]);
                in_ptrs[i] = in_slot;
                out_ptrs[i] = out_slot;
            }

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            const size_t req1 =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(ic.K, ic.S, cfg, 1u);
            const size_t req4 =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(ic.K, ic.S, cfg, 4u);

            // Exact-fit 1T and 4T with interleaved bounding boxes!
            for (int mode = 0; mode < 2; ++mode) {
                const size_t cap = (mode == 0) ? req1 : req4;
                const ParallelForFn pfor = (mode == 0) ? ParallelForFn{} : pool4.parallel_for_fn();
                for (uint32_t i = 0u; i < ic.K; ++i) {
                    std::memset(out_ptrs[i], 0x5A, ic.S);
                }
                ExactAlignedBuffer arena(cap);
                REQUIRE(arena.ptr != nullptr);
                std::memset(arena.ptr, 0xA5, cap);
                Workspace ws = arena.workspace();
                FountainDecodeStats st{};
                REQUIRE(FountainDecoder::decode_block_stateless(
                            ic.K, ic.S, pkts.ids.data(), in_ptrs.data(), pkts.lens.data(), ic.K,
                            out_ptrs.data(), ws, pfor, cfg, &st) == Status::Ok);
                REQUIRE(ws.used() == 0u);
                REQUIRE(st.active_tier == ic.exp_tier);
                REQUIRE(st.regime == ic.exp_regime);
                for (uint32_t i = 0u; i < ic.K; ++i) {
                    REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], ic.S) == 0);
                }
            }

            // On K=256, S=65 interleaved bbox, sweep ALL 64 alignment offsets [0..63]!
            if (ic.K == 256u && ic.S == 65u) {
                for (size_t off = 0u; off < 64u; ++off) {
                    for (uint32_t i = 0u; i < ic.K; ++i) {
                        std::memset(out_ptrs[i], 0x5A, ic.S);
                    }
                    ExactAlignedBuffer arena(off + req1);
                    REQUIRE(arena.ptr != nullptr);
                    std::memset(arena.ptr, 0xA5, off + req1);
                    Workspace ws = arena.workspace();
                    if (off > 0u) {
                        REQUIRE(ws.alloc_bytes(off, 1u) != nullptr);
                    }
                    REQUIRE(FountainDecoder::decode_block_stateless(
                                ic.K, ic.S, pkts.ids.data(), in_ptrs.data(), pkts.lens.data(),
                                ic.K, out_ptrs.data(), ws, {}, cfg) == Status::Ok);
                    REQUIRE(ws.used() == off);
                    for (uint32_t i = 0u; i < ic.K; ++i) {
                        REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], ic.S) == 0);
                    }
                }
            }

            // Prove preflight_borrowed_survivors REALLY allocates DstInterval[K]+uint32_t[K]
            // on interleaved ZeroLoss with S=1409 (K*S = 1.44 MiB >> avail_scratch):
            // compute exact borrowed metadata size + half of DstInterval[K] -> MUST fail
            // with Status::WorkspaceTooSmall and zero output mutation!
            if (ic.K == 1024u && ic.S == 1409u) {
                std::vector<uint32_t> all_sys(ic.K);
                for (uint32_t i = 0u; i < ic.K; ++i) all_sys[i] = i;
                EncodedPackets pkts_zl;
                encode_selected_packets(blk, all_sys, {}, pkts_zl);
                std::vector<uint8_t> il_zl(static_cast<size_t>(ic.K) * 2u * slot_bytes, 0x5Au);
                std::vector<const uint8_t*> in_zl(ic.K, nullptr);
                std::vector<uint8_t*> out_zl(ic.K, nullptr);
                for (uint32_t i = 0u; i < ic.K; ++i) {
                    uint8_t* const in_s = il_zl.data() + static_cast<size_t>(2u * i) * slot_bytes;
                    uint8_t* const out_s =
                        il_zl.data() + static_cast<size_t>(2u * i + 1u) * slot_bytes;
                    std::memcpy(in_s, pkts_zl.ptrs[i], ic.S);
                    in_zl[i] = in_s;
                    out_zl[i] = out_s;
                }
                // Metadata for K=1024 is ~55 KiB; DstInterval[1024] + uint32_t[1024] is ~28 KiB.
                // Give 64 KiB total: metadata fits, but preflight DstInterval[K] cannot fit
                // AND FullStage (1.44 MiB) cannot fit -> MUST atomically fail WorkspaceTooSmall!
                const size_t preflight_short = 64u * kKiB;
                REQUIRE(preflight_short < req1);
                ExactAlignedBuffer short_arena(preflight_short);
                REQUIRE(short_arena.ptr != nullptr);
                std::memset(short_arena.ptr, 0xA5, preflight_short);
                Workspace short_ws = short_arena.workspace();
                FountainDecodeStats st_fail{};
                st_fail.k = 0xCAFE1234u;
                REQUIRE(FountainDecoder::decode_block_stateless(
                            ic.K, ic.S, pkts_zl.ids.data(), in_zl.data(), pkts_zl.lens.data(),
                            ic.K, out_zl.data(), short_ws, {}, cfg, &st_fail) ==
                        Status::WorkspaceTooSmall);
                REQUIRE(short_ws.used() == 0u);
                REQUIRE(st_fail.k == 0xCAFE1234u);
                for (uint32_t i = 0u; i < ic.K; ++i) {
                    for (size_t b = 0u; b < ic.S; ++b) {
                        REQUIRE(out_zl[i][b] == 0x5Au);
                    }
                }
                // Whereas exact `req1` succeeds with 0xA5 arena!
                ExactAlignedBuffer ok_arena(req1);
                REQUIRE(ok_arena.ptr != nullptr);
                std::memset(ok_arena.ptr, 0xA5, req1);
                Workspace ok_ws = ok_arena.workspace();
                REQUIRE(FountainDecoder::decode_block_stateless(
                            ic.K, ic.S, pkts_zl.ids.data(), in_zl.data(), pkts_zl.lens.data(),
                            ic.K, out_zl.data(), ok_ws, {}, cfg) == Status::Ok);
                REQUIRE(ok_ws.used() == 0u);
                for (uint32_t i = 0u; i < ic.K; ++i) {
                    REQUIRE(std::memcmp(out_zl[i], blk.ptrs[i], ic.S) == 0);
                }
            }
        }

        // Nullable surviving outputs (`out_src_ptrs[s] == nullptr`) + exact in-place surviving
        // outputs (`out_src_ptrs[s] == src_ptrs[s]`) inside exact `disjoint_req`.
        {
            const uint32_t K = 256u;
            const size_t S = 1409u;
            const uint32_t e0 = 80u;
            BlockData blk;
            blk.init(K, S, 0xC450C001ull);
            std::vector<uint32_t> sys;
            for (uint32_t i = e0; i < K; ++i) sys.push_back(i);
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);

            std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
            std::vector<uint8_t*> out_ptrs(K, nullptr);
            for (uint32_t i = 0u; i < e0; ++i) {
                out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
            }
            for (uint32_t i = e0; i < K; ++i) {
                if ((i % 3u) == 0u) {
                    out_ptrs[i] = nullptr;  // skipped survivor
                } else if ((i % 3u) == 1u) {
                    // exact in-place survivor (no-op copy)
                    out_ptrs[i] = pkts.bufs[i - e0].data();
                } else {
                    out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                }
            }
            const size_t req = FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                K, S, FountainConfig{}, 1u);
            ExactAlignedBuffer arena(req);
            REQUIRE(arena.ptr != nullptr);
            std::memset(arena.ptr, 0xA5, req);
            Workspace ws = arena.workspace();
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(), K,
                        out_ptrs.data(), ws) == Status::Ok);
            REQUIRE(ws.used() == 0u);
            for (uint32_t i = 0u; i < K; ++i) {
                if (out_ptrs[i] != nullptr) {
                    REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], S) == 0);
                }
            }
        }
    }
}

// ============================================================================
// [17/17] Pass-2 Surgical Closure (#1783):
//   a63-1 P1-1 (thresholds::choose_parallel_plan),
//   a63-2 P1-02 (try_tier32_collab_2d_dense zero_barrier_slabs=false),
//   a63-2 P2-01 (Hybrid B+C1 min(K, sparse_direct_max_count) row bound)
// ============================================================================

void test_wave_c45_pass2_closure() {
    std::printf("[17/17] Pass-2 Closure (#1783): P1-1 max_ccds, P1-02 collab 32T cap, P2-01 C1 rows...\n");

    using serval::FountainCachePolicy;
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::FountainDecodeStats;
    using serval::FountainDecoder;
    using serval::FountainEncoder;
    using serval::ParallelForFn;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Tier;
    using serval::Workspace;
    using serval::thresholds::ParallelPartitionMode;
    using serval::thresholds::ParallelPlan;
    using serval::thresholds::choose_parallel_plan;

    // ------------------------------------------------------------------------
    // (1) a63-1 P1-1: Unconditional 4-CCD cap on QuarterPlaneCosetBlock and
    //     strict monotonicity of max_threads & max_ccds across cores = 0..128
    // ------------------------------------------------------------------------
    {
        const ParallelPlan p32 = choose_parallel_plan(65536u, 1408u, 32u);
        const ParallelPlan p33 = choose_parallel_plan(65536u, 1408u, 33u);
        const ParallelPlan p64 = choose_parallel_plan(65536u, 1408u, 64u);
        const ParallelPlan p16 = choose_parallel_plan(65536u, 1408u, 16u);
        const ParallelPlan p9  = choose_parallel_plan(65536u, 1408u, 9u);
        const ParallelPlan p8  = choose_parallel_plan(65536u, 1408u, 8u);
        REQUIRE(p32.mode == ParallelPartitionMode::QuarterPlaneCosetBlock);
        REQUIRE(p32.max_threads == 32u && p32.max_ccds == 4u);
        REQUIRE(p33.mode == ParallelPartitionMode::QuarterPlaneCosetBlock);
        REQUIRE(p33.max_threads == 32u && p33.max_ccds == 4u);
        REQUIRE(p64.mode == ParallelPartitionMode::QuarterPlaneCosetBlock);
        REQUIRE(p64.max_threads == 32u && p64.max_ccds == 4u);
        REQUIRE(p16.mode == ParallelPartitionMode::QuarterPlaneCosetBlock);
        REQUIRE(p16.max_threads == 16u && p16.max_ccds == 2u);
        REQUIRE(p9.mode == ParallelPartitionMode::QuarterPlaneCosetBlock);
        REQUIRE(p9.max_threads == 9u && p9.max_ccds == 2u);
        REQUIRE(p8.mode == ParallelPartitionMode::QuarterPlaneCosetBlock);
        REQUIRE(p8.max_threads == 8u && p8.max_ccds == 1u);

        const ParallelPlan cs16 = choose_parallel_plan(4096u, 65536u, 16u);
        const ParallelPlan cs64 = choose_parallel_plan(4096u, 65536u, 64u);
        REQUIRE(cs16.mode == ParallelPartitionMode::ColumnSlab256);
        REQUIRE(cs16.max_threads == 16u && cs16.max_ccds == 2u);
        REQUIRE(cs64.mode == ParallelPartitionMode::ColumnSlab512);
        REQUIRE(cs64.max_threads == 64u && cs64.max_ccds == 8u);

        // Intermediate S in (16 KiB, 32 KiB) where 32 < slabs_256 < 64 (e.g. S=20480 -> 40 slabs):
        // MUST stay on zero-barrier ColumnSlab256 with monotonic max_threads=40, max_ccds=5 for 40..64 cores!
        const ParallelPlan mid40 = choose_parallel_plan(4096u, 20480u, 40u);
        const ParallelPlan mid41 = choose_parallel_plan(4096u, 20480u, 41u);
        const ParallelPlan mid64 = choose_parallel_plan(4096u, 20480u, 64u);
        REQUIRE(mid40.mode == ParallelPartitionMode::ColumnSlab256);
        REQUIRE(mid40.max_threads == 40u && mid40.max_ccds == 5u);
        REQUIRE(mid41.mode == ParallelPartitionMode::ColumnSlab256);
        REQUIRE(mid41.max_threads == 40u && mid41.max_ccds == 5u);
        REQUIRE(mid64.mode == ParallelPartitionMode::ColumnSlab256);
        REQUIRE(mid64.max_threads == 40u && mid64.max_ccds == 5u);

        struct Shape {
            uint32_t K;
            size_t S;
        };
        const Shape shapes[] = {
            {64u,    1408u},
            {4096u,  1408u},
            {16384u, 1408u},
            {65536u, 1408u},
            {8192u,  8192u},
            {4096u,  16384u},
            {4096u,  20480u},
            {4096u,  24576u},
            {4096u,  32768u},
            {4096u,  65536u},
            {65536u, 65536u},
        };
        for (const Shape& sh : shapes) {
            uint32_t prev_t = 0u;
            uint32_t prev_c = 0u;
            for (uint32_t cores = 0u; cores <= 128u; ++cores) {
                const ParallelPlan pl = choose_parallel_plan(sh.K, sh.S, cores);
                REQUIRE(pl.max_threads >= 1u);
                REQUIRE(pl.max_ccds >= 1u);
                REQUIRE(pl.max_threads >= prev_t);
                REQUIRE(pl.max_ccds >= prev_c);
                if (pl.mode == ParallelPartitionMode::QuarterPlaneCosetBlock) {
                    REQUIRE(pl.max_threads <= 32u);
                    REQUIRE(pl.max_ccds <= 4u);
                }
                if (pl.mode != ParallelPartitionMode::Serial) {
                    const uint32_t exp_ccds = (pl.max_threads + 7u) / 8u;
                    REQUIRE(pl.max_ccds == exp_ccds);
                }
                prev_t = pl.max_threads;
                prev_c = pl.max_ccds;
            }
        }
    }

    ThreadPool pool4(4u);

    // ------------------------------------------------------------------------
    // (2) a63-2 P1-02: Exact witness (K=131072, S=384, e0=65536, D=1, 64T)
    //     verifies try_tier32_collab_2d_dense passes zero_barrier_slabs=false
    //     (caps auto dispatch at <= 32T across 4 CCDs instead of 64T / 8 CCDs),
    //     while explicit cfg.max_parallel_threads = 64 still dispatches 64 cleanly.
    // ------------------------------------------------------------------------
    {
        const uint32_t K = 131072u;
        const size_t S = 384u;
        const uint32_t e0 = 65536u;
        BlockData blk;
        blk.init(K, S, 0xC4520102ull);

        FountainEncoder enc;
        const size_t enc_ws_bytes =
            FountainEncoder::required_workspace_bytes(K, S, FountainConfig{}, FountainCachePolicy::Minimal);
        Workspace enc_ws(enc_ws_bytes);
        REQUIRE(enc_ws.capacity() >= enc_ws_bytes);
        REQUIRE(enc.reset(K, S, enc_ws, FountainConfig{}, FountainCachePolicy::Minimal) == Status::Ok);
        REQUIRE(enc.encode_block(blk.ptrs.data(), pool4.parallel_for_fn()) == Status::Ok);

        const size_t wire_s = FountainEncoder::max_repair_wire_bytes(S);
        REQUIRE(wire_s == S);
        std::vector<uint8_t> rep_storage(static_cast<size_t>(e0) * wire_s);
        std::vector<uint8_t*> rep_out_ptrs(e0);
        for (uint32_t j = 0u; j < e0; ++j) {
            rep_out_ptrs[j] = rep_storage.data() + static_cast<size_t>(j) * wire_s;
        }
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(
            K, S, 4u, FountainCachePolicy::Minimal));
        REQUIRE(enc.emit_repair_batch(0u, e0, rep_out_ptrs.data(), emit_ws,
                                      pool4.parallel_for_fn()) == Status::Ok);
        enc_ws.release();
        emit_ws.release();

        std::vector<uint32_t> ids;
        std::vector<const uint8_t*> ptrs;
        std::vector<size_t> lens;
        ids.reserve(K);
        ptrs.reserve(K);
        lens.reserve(K);
        for (uint32_t i = e0; i < K; ++i) {
            ids.push_back(i);
            ptrs.push_back(blk.ptrs[i]);
            lens.push_back(S);
        }
        for (uint32_t j = 0u; j < e0; ++j) {
            ids.push_back(K + j);
            ptrs.push_back(rep_out_ptrs[j]);
            lens.push_back(wire_s);
        }

        struct ObservingParallel64 {
            ThreadPool* pool = nullptr;
            std::atomic<uint64_t> calls{0u};
            std::atomic<size_t> max_chunks{0u};
            std::atomic<uint64_t> waves_eq_32{0u};
            std::atomic<uint64_t> waves_gt_32{0u};
            std::atomic<uint64_t> waves_eq_64{0u};

            static void invoke(void* user_ctx,
                               size_t begin,
                               size_t end,
                               serval::ParallelRangeFn task,
                               void* task_ctx) noexcept {
                auto* self = static_cast<ObservingParallel64*>(user_ctx);
                const size_t count = (end > begin) ? (end - begin) : size_t{0u};
                self->calls.fetch_add(1u, std::memory_order_relaxed);
                if (count == 32u) {
                    self->waves_eq_32.fetch_add(1u, std::memory_order_relaxed);
                } else if (count > 32u) {
                    self->waves_gt_32.fetch_add(1u, std::memory_order_relaxed);
                }
                if (count == 64u) {
                    self->waves_eq_64.fetch_add(1u, std::memory_order_relaxed);
                }
                size_t cur = self->max_chunks.load(std::memory_order_relaxed);
                while (count > cur &&
                       !self->max_chunks.compare_exchange_weak(
                           cur, count, std::memory_order_relaxed)) {
                }
                const ParallelForFn inner = self->pool->parallel_for_fn();
                inner.dispatch(inner.user_ctx, begin, end, task, task_ctx);
            }

            ParallelForFn make_fn() noexcept {
                return ParallelForFn{&ObservingParallel64::invoke, this, 64u};
            }
        };

        std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
        }

        // (2a) Default FountainConfig{}: auto CCD cap MUST bound collab dispatch to <= 32 workers
        //      across all >= 5 barrier-synchronized collaborative waves (0 waves > 32!).
        {
            FountainConfig cfg{};
            const size_t req =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 64u);
            ExactAlignedBuffer arena(req);
            REQUIRE(arena.ptr != nullptr);
            std::memset(arena.ptr, 0xA5, req);
            Workspace ws = arena.workspace();

            ObservingParallel64 obs{&pool4};
            FountainDecodeStats st{};
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, ids.data(), ptrs.data(), lens.data(), K, out_ptrs.data(),
                        ws, obs.make_fn(), cfg, &st) == Status::Ok);
            REQUIRE(ws.used() == 0u);
            REQUIRE(st.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(st.active_tier == Tier::Tier32);
            REQUIRE(obs.calls.load() >= 5u);
            REQUIRE(obs.max_chunks.load() == 32u);
            REQUIRE(obs.waves_eq_32.load() >= 5u);
            REQUIRE(obs.waves_gt_32.load() == 0u);
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
        }

        // (2b) Explicit caller override cfg.max_parallel_threads = 64u still honors 64 workers
        //      across all >= 5 collaborative waves.
        {
            FountainConfig cfg64{};
            cfg64.max_parallel_threads = 64u;
            const size_t req =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg64, 64u);
            ExactAlignedBuffer arena(req);
            REQUIRE(arena.ptr != nullptr);
            std::memset(arena.ptr, 0xA5, req);
            Workspace ws = arena.workspace();
            std::memset(out.data(), 0x5A, out.size());

            ObservingParallel64 obs{&pool4};
            FountainDecodeStats st{};
            REQUIRE(FountainDecoder::decode_block_stateless(
                        K, S, ids.data(), ptrs.data(), lens.data(), K, out_ptrs.data(),
                        ws, obs.make_fn(), cfg64, &st) == Status::Ok);
            REQUIRE(ws.used() == 0u);
            REQUIRE(st.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(st.active_tier == Tier::Tier32);
            REQUIRE(obs.calls.load() >= 5u);
            REQUIRE(obs.max_chunks.load() == 64u);
            REQUIRE(obs.waves_eq_64.load() >= 5u);
            REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
        }
    }

    // ------------------------------------------------------------------------
    // (3) a63-2 P2-01: Exact witness K=128, S=253, sparse_direct_max_count=94,
    //     e0=128, k_s=94 (Hybrid B+C1) across Tier16 & Tier32, 1T & 4T, plus
    //     UINT32_MAX sparse_direct_max_count exact clamping equality vs K.
    // ------------------------------------------------------------------------
    {
        const uint32_t K = 128u;
        const size_t S = 253u;
        const uint32_t k_dense = 34u;
        const uint32_t k_sparse = 94u;
        REQUIRE(k_dense + k_sparse == K);

        FountainConfig cfg_k{};
        cfg_k.sparse_direct_max_count = K;
        FountainConfig cfg_u32max{};
        cfg_u32max.sparse_direct_max_count = 0xFFFFFFFFu;
        for (uint32_t nt : {1u, 4u}) {
            const size_t full_k = FountainDecoder::required_workspace_bytes(K, S, cfg_k, nt);
            const size_t full_max = FountainDecoder::required_workspace_bytes(K, S, cfg_u32max, nt);
            const size_t disj_k =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg_k, nt);
            const size_t disj_max =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg_u32max, nt);
            REQUIRE(full_k > 0u && full_max == full_k);
            REQUIRE(disj_k > 0u && disj_max == disj_k);
            REQUIRE(disj_max <= full_max);
        }

        const uint32_t rep_bases[2] = {128u, 70016u};  // exact multiples of T=128 -> single dense block!
        const Tier exp_tiers[2] = {Tier::Tier16, Tier::Tier32};
        for (int ti = 0; ti < 2; ++ti) {
            BlockData blk;
            blk.init(K, S, 0xC4520200ull + static_cast<uint64_t>(ti));
            std::vector<uint32_t> reps;
            reps.reserve(K);
            // 34 dense repairs in one block (rep_base .. rep_base + 33)
            for (uint32_t j = 0u; j < k_dense; ++j) {
                reps.push_back(rep_bases[ti] + j);
            }
            // 94 sparse repairs scattered 1 per subsequent block
            for (uint32_t j = 0u; j < k_sparse; ++j) {
                reps.push_back(rep_bases[ti] + 256u + j * 128u + (j & 127u));
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, {}, reps, pkts, pool4.parallel_for_fn());

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 16u;
            cfg.sparse_direct_max_count = k_sparse;

            for (int mt = 0; mt < 2; ++mt) {
                const uint32_t nt = (mt == 0) ? 1u : 4u;
                const ParallelForFn pfor = (mt == 0) ? ParallelForFn{} : pool4.parallel_for_fn();
                const size_t req =
                    FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, nt);
                REQUIRE(req > 0u);
                ExactAlignedBuffer arena(req);
                REQUIRE(arena.ptr != nullptr);
                std::memset(arena.ptr, 0xA5, req);
                Workspace ws = arena.workspace();

                std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                }
                FountainDecodeStats st{};
                REQUIRE(FountainDecoder::decode_block_stateless(
                            K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(), K,
                            out_ptrs.data(), ws, pfor, cfg, &st) == Status::Ok);
                REQUIRE(ws.used() == 0u);
                REQUIRE(st.regime == FountainDecodeRegime::RegimeBC_Hybrid);
                REQUIRE(st.active_tier == exp_tiers[ti]);
                REQUIRE(st.dense_block_count == 1u);
                REQUIRE(st.sparse_repair_count == k_sparse);
                REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            }
        }
    }
}

// ============================================================================
// [18/18] Wave D Track D-2: F1-A2 + F1-A1 + 7.4a (verify_extra_packet) +
//         7.5a (FountainDecodePlan)
// ============================================================================

void test_wave_d_track_d2() {
    std::printf("[18/18] Wave D Track D-2: F1-A2 + F1-A1 + 7.4a verify_extra_packet + 7.5a FountainDecodePlan...\n");

    using serval::ConstByteSpan;
    using serval::FountainCachePolicy;
    using serval::FountainConfig;
    using serval::FountainDecodePlan;
    using serval::FountainDecodeRegime;
    using serval::FountainDecodeStats;
    using serval::FountainDecoder;
    using serval::FountainEncoder;
    using serval::IsaLevel;
    using serval::ParallelForFn;
    using serval::ScopedIsaOverride;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Tier;
    using serval::Workspace;

    ThreadPool pool4(4u);
    ThreadPool pool8(8u);

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };
    uint32_t expected_host_isas = 0u;
    for (IsaLevel isa : all_isas) {
        if (serval::isa_supported(isa)) ++expected_host_isas;
    }
    REQUIRE(expected_host_isas >= 1u);

    // Helper: encode using Minimal cache policy for fast large-K setup.
    auto encode_fast = [&](const BlockData& blk,
                           const std::vector<uint32_t>& surviving_sys,
                           const std::vector<uint32_t>& repair_indices,
                           EncodedPackets& out) {
        const size_t enc_ws_bytes = FountainEncoder::required_workspace_bytes(
            blk.K, blk.S, FountainConfig{}, FountainCachePolicy::Minimal);
        REQUIRE(enc_ws_bytes > 0u);
        Workspace enc_ws(enc_ws_bytes);
        FountainEncoder enc;
        REQUIRE(enc.reset(blk.K, blk.S, enc_ws, FountainConfig{}, FountainCachePolicy::Minimal) ==
                Status::Ok);
        REQUIRE(enc.encode_block(blk.ptrs.data(), pool4.parallel_for_fn()) == Status::Ok);

        out.ids.clear();
        out.bufs.clear();
        out.ptrs.clear();
        out.lens.clear();
        const size_t n_total = surviving_sys.size() + repair_indices.size();
        out.ids.reserve(n_total);
        out.bufs.reserve(n_total);
        out.ptrs.reserve(n_total);
        out.lens.reserve(n_total);
        for (uint32_t sid : surviving_sys) {
            out.ids.push_back(sid);
            std::vector<uint8_t> pkt(blk.S);
            std::memcpy(pkt.data(), blk.ptrs[sid], blk.S);
            out.bufs.push_back(std::move(pkt));
            out.lens.push_back(blk.S);
        }
        if (!repair_indices.empty()) {
            const size_t emit_ws_bytes = FountainEncoder::required_emit_scratch_bytes(
                blk.K, blk.S, 4u, FountainCachePolicy::Minimal);
            Workspace emit_ws(emit_ws_bytes);
            const size_t base_idx = out.bufs.size();
            std::vector<uint8_t*> dsts(repair_indices.size());
            for (size_t i = 0u; i < repair_indices.size(); ++i) {
                const uint32_t pid = blk.K + repair_indices[i];
                const size_t wlen = FountainEncoder::packet_wire_bytes(blk.S, blk.K, pid);
                REQUIRE(wlen > 0u);
                out.ids.push_back(pid);
                out.bufs.emplace_back(wlen, uint8_t{0u});
                out.lens.push_back(wlen);
            }
            for (size_t i = 0u; i < repair_indices.size(); ++i) {
                dsts[i] = out.bufs[base_idx + i].data();
            }
            REQUIRE(enc.emit_repair_set(repair_indices.data(),
                                        static_cast<uint32_t>(repair_indices.size()),
                                        dsts.data(), emit_ws, pool4.parallel_for_fn()) == Status::Ok);
        }
        for (const auto& b : out.bufs) {
            out.ptrs.push_back(b.data());
        }
    };

    auto make_scattered_pattern = [](uint32_t K, uint32_t loss_pct, bool force_tier32,
                                     std::vector<uint32_t>& sys, std::vector<uint32_t>& reps) {
        const uint32_t e0 = std::max<uint32_t>(
            1u, static_cast<uint32_t>((static_cast<uint64_t>(K) * loss_pct) / 100u));
        const uint32_t T = FountainEncoder::domain_size(K);
        sys.clear();
        reps.clear();
        for (uint32_t m = e0; m < K; ++m) sys.push_back(m);
        const uint32_t base_r = (force_tier32 && T < 65536u) ? (65536u - T) : 0u;
        const uint32_t stride = T + 13u;
        for (uint32_t j = 0u; j < e0; ++j) reps.push_back(base_r + j * stride);
    };

    // ========================================================================
    // (1) F1-A2 (Radix-4 Spectral Supernodes) + F1-A1 (Ragged Dyadic Partition)
    // ========================================================================
    {
        struct ShapeD2 {
            uint32_t K;
            size_t S;
        };
        const ShapeD2 shapes[] = {
            {17u, 5u},
            {33u, 65u},
            {65u, 1409u},
            {257u, 1408u},
            {512u, 1409u},   // exact T/2 boundary (pow2 -> 2-way)
            {513u, 1409u},   // exact T/2 + 1 boundary (Ragged m=3 d={256,256,1})
            {700u, 1409u},   // interior Ragged m=3 d={256,256,188}
            {769u, 1409u},   // odd-S Ragged m=4 d={256,256,256,1}
            {896u, 1409u},   // exact 7/8 * T boundary (odd-S Ragged m=4 d={256,256,256,128})
            {897u, 1408u},   // exact 7/8 * T + 1 boundary (-> 2-way)
            {1000u, 1408u},
            {1024u, 1408u},
            {4096u, 256u},
            {16384u, 64u},
            {32769u, 64u},   // large non-pow2 Tier32 Ragged Dyadic
            {49152u, 64u},   // large 3/4*T Ragged Dyadic
            {49153u, 64u},   // large (3/4*T + 1) Ragged Dyadic
            {50000u, 64u},
            {60000u, 64u},   // > 7/8*T -> 2-way + F1-A2 supernodes
        };

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.sparse_direct_max_count = 0u;
        cfg.parallel_min_work_bytes = 0u;
        for (const ShapeD2& sh : shapes) {
            BlockData blk;
            blk.init(sh.K, sh.S, 0xD2A10000ull ^ (uint64_t(sh.K) * 31u + sh.S));
            std::vector<uint32_t> sys, reps;
            make_scattered_pattern(sh.K, 99u, /*force_tier32=*/true, sys, reps);
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);

            std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
            std::vector<uint8_t*> out_ptrs(sh.K);
            for (uint32_t i = 0u; i < sh.K; ++i) {
                out_ptrs[i] = out.data() + static_cast<size_t>(i) * sh.S;
            }
            for (uint32_t nt : {1u, 4u}) {
                const size_t req = FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    sh.K, sh.S, cfg, nt);
                REQUIRE(req > 0u);
                ExactAlignedBuffer mem(req);
                std::memset(mem.ptr, 0xA5, req);
                Workspace ws = mem.workspace();
                std::memset(out.data(), 0x5A, out.size());
                const ParallelForFn pf = (nt > 1u) ? pool4.parallel_for_fn() : ParallelForFn{};
                FountainDecodeStats st{};
                ScopedFountainDiag diag;
                REQUIRE(FountainDecoder::decode_block_stateless(
                            sh.K, sh.S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                            static_cast<uint32_t>(pkts.ids.size()), out_ptrs.data(), ws, pf, cfg,
                            &st) == Status::Ok);
                REQUIRE(ws.used() == 0u);
                REQUIRE(st.regime == FountainDecodeRegime::RegimeC_Sparse);
                if (sh.K >= 33u) {
                    REQUIRE(diag.get(kDiagMidpointBypass) == 1u);
                }
                REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            }
        }

        // P1-1 regression: eval_full_product_deriv_multi_tree_gf32_par rejects all output/input/
        // pointer-table/scratch overlaps cleanly before parallel dispatch, while accepting disjoint!
        {
            using serval::poly::SparsePayloadTree;
            const uint32_t T_dom = 16u;
            const uint32_t r0[4] = {1u, 2u, 3u, 4u};
            const uint32_t r1[4] = {5u, 6u, 7u, 8u};
            const uint32_t r2[3] = {9u, 10u, 11u};
            ExactAlignedBuffer tmem(65536u);
            Workspace tws = tmem.workspace();
            SparsePayloadTree<uint32_t> tr0{}, tr1{}, tr2{};
            REQUIRE(serval::poly::build_sparse_payload_tree_gf32(r0, 4u, tr0, tws));
            REQUIRE(serval::poly::build_sparse_payload_tree_gf32(r1, 4u, tr1, tws));
            REQUIRE(serval::poly::build_sparse_payload_tree_gf32(r2, 3u, tr2, tws));
            std::vector<uint32_t> dom_pts(T_dom);
            for (uint32_t k = 0u; k < T_dom; ++k) dom_pts[k] = serval::omega32(k);
            std::vector<uint32_t> fft0(T_dom, 0u), fft1(T_dom, 0u), fft2(T_dom, 0u);
            ExactAlignedBuffer emem(131072u);
            Workspace ews = emem.workspace();
            REQUIRE(serval::poly::eval_multipoint_gf32(
                tr0.A_sp_poly(), tr0.A_sp_len(), dom_pts.data(), T_dom, fft0.data(), ews));
            REQUIRE(serval::poly::eval_multipoint_gf32(
                tr1.A_sp_poly(), tr1.A_sp_len(), dom_pts.data(), T_dom, fft1.data(), ews));
            REQUIRE(serval::poly::eval_multipoint_gf32(
                tr2.A_sp_poly(), tr2.A_sp_len(), dom_pts.data(), T_dom, fft2.data(), ews));
            ews.reset();
            std::vector<uint32_t> o0(4u, 0u), o1(4u, 0u), o2(3u, 0u);
            const SparsePayloadTree<uint32_t>* tr_arr[3] = {&tr0, &tr1, &tr2};
            const uint32_t* fft_arr[3] = {fft0.data(), fft1.data(), fft2.data()};
            uint32_t* out_arr[3] = {o0.data(), o1.data(), o2.data()};

            // Disjoint call succeeds cleanly!
            REQUIRE(serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                tr_arr, 3u, T_dom, fft_arr, out_arr, ews, pool4.parallel_for_fn(), 4u));
            REQUIRE(ews.used() == 0u);
            for (uint32_t v : o0) REQUIRE(v != 0u);
            for (uint32_t v : o1) REQUIRE(v != 0u);
            for (uint32_t v : o2) REQUIRE(v != 0u);
            // (a) Pairwise output overlap (out[0] == out[1])
            {
                uint32_t* bad_o[3] = {o0.data(), o0.data(), o2.data()};
                REQUIRE(!serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                    tr_arr, 3u, T_dom, fft_arr, bad_o, ews, pool4.parallel_for_fn(), 4u));
                REQUIRE(ews.used() == 0u);
            }
            // (b) Output overlaps input A_sp_poly / roots / fft_A / trees pointer table / ws tail / &ws
            {
                uint32_t* bad_o[3] = {const_cast<uint32_t*>(tr1.A_sp_poly()), o1.data(), o2.data()};
                REQUIRE(!serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                    tr_arr, 3u, T_dom, fft_arr, bad_o, ews, pool4.parallel_for_fn(), 4u));
                bad_o[0] = const_cast<uint32_t*>(tr1.scalar_tree.roots);
                REQUIRE(!serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                    tr_arr, 3u, T_dom, fft_arr, bad_o, ews, pool4.parallel_for_fn(), 4u));
                bad_o[0] = fft1.data();
                REQUIRE(!serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                    tr_arr, 3u, T_dom, fft_arr, bad_o, ews, pool4.parallel_for_fn(), 4u));
                bad_o[0] = static_cast<uint32_t*>(emem.ptr);
                REQUIRE(!serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                    tr_arr, 3u, T_dom, fft_arr, bad_o, ews, pool4.parallel_for_fn(), 4u));
                bad_o[0] = reinterpret_cast<uint32_t*>(&ews);
                REQUIRE(!serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                    tr_arr, 3u, T_dom, fft_arr, bad_o, ews, pool4.parallel_for_fn(), 4u));
                bad_o[0] = reinterpret_cast<uint32_t*>(const_cast<SparsePayloadTree<uint32_t>**>(tr_arr));
                REQUIRE(!serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                    tr_arr, 3u, T_dom, fft_arr, bad_o, ews, pool4.parallel_for_fn(), 4u));
                // ws free tail overlapping input fft_A[0]
                Workspace alias_ws = Workspace::from_external(fft0.data(), T_dom * sizeof(uint32_t));
                REQUIRE(!serval::poly::eval_full_product_deriv_multi_tree_gf32_par(
                    tr_arr, 3u, T_dom, fft_arr, out_arr, alias_ws, pool4.parallel_for_fn(), 4u));
            }
        }

        // 7-ISA differential parity on pow2 (F1-A2) & non-pow2 Ragged Dyadic (F1-A1, odd S=1409)
        for (uint32_t K : {513u, 700u, 1024u}) {
            const size_t S = 1409u;
            BlockData blk;
            blk.init(K, S, 0xD2A20000ull ^ K);
            std::vector<uint32_t> sys, reps;
            make_scattered_pattern(K, 99u, /*force_tier32=*/true, sys, reps);
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);

            std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
            }
            const size_t req4 =
                FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 4u);
            ExactAlignedBuffer mem(req4);
            uint32_t tested = 0u;
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ++tested;
                for (uint32_t nt : {1u, 4u}) {
                    std::memset(mem.ptr, 0xA5, req4);
                    std::memset(out.data(), 0x5A, out.size());
                    Workspace ws = mem.workspace();
                    const ParallelForFn pf = (nt > 1u) ? pool4.parallel_for_fn() : ParallelForFn{};
                    REQUIRE(FountainDecoder::decode_block_stateless(
                                K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(), K,
                                out_ptrs.data(), ws, pf, cfg) == Status::Ok);
                    REQUIRE(ws.used() == 0u);
                    REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
                }
            }
            REQUIRE(tested == expected_host_isas);
        }

        // Tight custom workspace fallback sweep on Ragged Dyadic (K=700, S=1408, 1T & 4T)
        {
            const uint32_t K = 700u;
            const size_t S = 1408u;
            BlockData blk;
            blk.init(K, S, 0xD2A30700ull);
            std::vector<uint32_t> sys, reps;
            make_scattered_pattern(K, 99u, /*force_tier32=*/true, sys, reps);
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);
            std::vector<uint8_t> out(blk.storage.size(), 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
            }
            for (uint32_t nt : {1u, 4u}) {
                const size_t full_req =
                    FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, nt);
                const ParallelForFn pf = (nt > 1u) ? pool4.parallel_for_fn() : ParallelForFn{};
                bool saw_too_small = false;
                bool saw_ok_below_full = false;
                for (size_t cap = 64u * 1024u; cap <= full_req; cap += 256u * 1024u) {
                    ExactAlignedBuffer mem(cap);
                    std::memset(mem.ptr, 0xA5, cap);
                    std::memset(out.data(), 0x5A, out.size());
                    Workspace ws = mem.workspace();
                    const Status st = FountainDecoder::decode_block_stateless(
                        K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(), K,
                        out_ptrs.data(), ws, pf, cfg);
                    REQUIRE(ws.used() == 0u);
                    if (st == Status::Ok) {
                        REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) ==
                                0);
                        if (cap < full_req) saw_ok_below_full = true;
                    } else {
                        REQUIRE(st == Status::WorkspaceTooSmall);
                        saw_too_small = true;
                        for (uint8_t b : out) REQUIRE(b == uint8_t{0x5Au});
                    }
                }
                REQUIRE(saw_too_small);
                REQUIRE(saw_ok_below_full);
            }
        }
    }

    // ========================================================================
    // (2) Wave D 7.4a: FountainDecoder::verify_extra_packet
    // ========================================================================
    {
        // (2a) Sizing invalid-arg & overflow checks
        REQUIRE(FountainDecoder::required_verify_extra_scratch_bytes(0u, 64u) == 0u);
        REQUIRE(FountainDecoder::required_verify_extra_scratch_bytes(
                    FountainDecoder::kMaxK + 1u, 64u) == 0u);
        REQUIRE(FountainDecoder::required_verify_extra_scratch_bytes(16u, 0u) == 0u);
        REQUIRE(FountainDecoder::required_verify_extra_scratch_bytes(
                    16u, std::numeric_limits<size_t>::max() - 8u) == 0u);
        FountainConfig bad_cfg{};
        bad_cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max();
        REQUIRE(FountainDecoder::required_verify_extra_scratch_bytes(16u, 64u, bad_cfg) == 0u);

        // (2b) 100% deterministic rejection of EVERY SINGLE BIT FLIP across every retained
        //      packet AND every bit of the extra packet (both missing-source & extra-repair,
        //      odd S=13, including Tier1 -> Tier1/Tier2/Tier3 escalation!).
        {
            const uint32_t K = 8u;
            const size_t S = 13u;
            BlockData blk;
            blk.init(K, S, 0xD2740001ull);
            // Keep 4 sources {0,2,4,6}, 4 repairs {0,1,2,3}, verify against:
            //   - missing source 1 (Tier1)
            //   - Tier1 repair idx 5 (coord 13)
            //   - Tier2 repair idx 300 (coord 308 -> escalates decoder from Tier8 to Tier16!)
            //   - Tier3 repair idx 70000 (coord 70008 -> escalates decoder from Tier8 to Tier32!)
            const std::vector<uint32_t> sys = {0u, 2u, 4u, 6u};
            const std::vector<uint32_t> reps = {0u, 1u, 2u, 3u, 5u, 300u, 70000u};
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);

            const size_t dec_ws_sz = FountainDecoder::required_workspace_bytes(K, S);
            const size_t ver_ws_sz = FountainDecoder::required_verify_extra_scratch_bytes(K, S);
            REQUIRE(ver_ws_sz > 0u);
            ExactAlignedBuffer dec_mem(dec_ws_sz);
            ExactAlignedBuffer ver_mem(ver_ws_sz + 37u);  // non-64B entry prefix test!

            auto setup_decoder = [&](FountainDecoder& dec, Workspace& dws,
                                     int corrupt_idx, size_t corrupt_byte, uint8_t corrupt_mask) {
                dws.reset();
                REQUIRE(dec.reset(K, S, dws) == Status::Ok);
                for (int idx = 0; idx < 8; ++idx) {
                    std::vector<uint8_t> tmp = pkts.bufs[static_cast<size_t>(idx)];
                    if (idx == corrupt_idx) {
                        tmp[corrupt_byte] ^= corrupt_mask;
                    }
                    REQUIRE(dec.add_packet(pkts.ids[static_cast<size_t>(idx)], tmp.data(),
                                           tmp.size()) == Status::Ok);
                }
                REQUIRE(dec.can_decode());
                REQUIRE(dec.active_tier() == Tier::Tier8);
            };

            struct ExtraTarget {
                uint32_t pid;
                std::vector<uint8_t> data;
            };
            std::vector<ExtraTarget> targets;
            targets.push_back(ExtraTarget{
                1u, std::vector<uint8_t>(blk.ptrs[1], blk.ptrs[1] + S)});
            targets.push_back(ExtraTarget{pkts.ids[8], pkts.bufs[8]});   // Tier1 repair
            targets.push_back(ExtraTarget{pkts.ids[9], pkts.bufs[9]});   // Tier2 repair
            targets.push_back(ExtraTarget{pkts.ids[10], pkts.bufs[10]}); // Tier3 repair

            // Clean verification & every-single-bit flip on extra packet
            {
                Workspace dws = dec_mem.workspace();
                FountainDecoder dec;
                setup_decoder(dec, dws, -1, 0u, 0u);
                for (const ExtraTarget& tgt : targets) {
                    std::memset(ver_mem.ptr, 0xA5, ver_ws_sz + 37u);
                    Workspace vws = ver_mem.workspace();
                    uint8_t* prefix = static_cast<uint8_t*>(vws.alloc_bytes(37u, 1u));
                    REQUIRE(prefix != nullptr);
                    std::memset(prefix, 0x3C, 37u);
                    const size_t entry_used = vws.used();

                    bool consistent = false;
                    REQUIRE(dec.verify_extra_packet(
                                tgt.pid, ConstByteSpan{tgt.data.data(), tgt.data.size()}, vws,
                                &consistent) == Status::Ok);
                    REQUIRE(consistent == true);
                    REQUIRE(vws.used() == entry_used);
                    for (size_t k = 0u; k < 37u; ++k) REQUIRE(prefix[k] == 0x3Cu);

                    // Flip EVERY bit of tgt.data[0..data.size()-1]:
                    for (size_t bi = 0u; bi < tgt.data.size(); ++bi) {
                        for (uint32_t bit = 0u; bit < 8u; ++bit) {
                            std::vector<uint8_t> bad = tgt.data;
                            bad[bi] ^= static_cast<uint8_t>(1u << bit);
                            bool c_bad = true;
                            REQUIRE(dec.verify_extra_packet(tgt.pid, bad.data(), bad.size(), vws,
                                                            &c_bad) == Status::InvalidArgument);
                            REQUIRE(c_bad == false);
                            REQUIRE(vws.used() == entry_used);
                        }
                    }

                    // Odd-S slack-byte safety on source & Tier-1 repair: pad to align_up(S,4)
                    // with 0xFF garbage in [S, align_up(S,4)) -> MUST still return Ok/true!
                    if (tgt.pid < K || FountainEncoder::packet_tier(K, tgt.pid) == Tier::Tier8) {
                        const size_t padded = (S + 3u) & ~size_t{3u};
                        std::vector<uint8_t> slack_pkt(padded, 0xFFu);
                        std::memcpy(slack_pkt.data(), tgt.data.data(), S);
                        bool c_slack = false;
                        REQUIRE(dec.verify_extra_packet(tgt.pid, slack_pkt.data(), slack_pkt.size(),
                                                        vws, &c_slack) == Status::Ok);
                        REQUIRE(c_slack == true);
                        REQUIRE(vws.used() == entry_used);
                    }
                }
            }

            // Flip EVERY SINGLE BIT of EVERY SINGLE retained packet (all 8 packets x 13 B x 8 bits = 832 flips!)
            {
                Workspace vws = ver_mem.workspace();
                for (int ridx = 0; ridx < 8; ++ridx) {
                    for (size_t bi = 0u; bi < S; ++bi) {
                        for (uint32_t bit = 0u; bit < 8u; ++bit) {
                            Workspace dws = dec_mem.workspace();
                            FountainDecoder dec;
                            setup_decoder(dec, dws, ridx, bi, static_cast<uint8_t>(1u << bit));
                            bool c_bad = true;
                            REQUIRE(dec.verify_extra_packet(targets[1].pid, targets[1].data.data(),
                                                            targets[1].data.size(), vws,
                                                            &c_bad) == Status::InvalidArgument);
                            REQUIRE(c_bad == false);
                            REQUIRE(vws.used() == 0u);
                        }
                    }
                }
            }
        }

        // (2c) Scale / Tier / Loss Matrix (K in {1, 2, 16, 256, 300, 1024, 16384}; e0=0, 50%,
        //      e0==K non-pow2 & e0==K==T pow2; exact 0xA5 scratch; before & after decode())
        {
            struct VCase {
                uint32_t K;
                size_t S;
                uint32_t e0;
                uint32_t rep_base;
            };
            const VCase vcases[] = {
                {1u, 17u, 0u, 0u},
                {1u, 17u, 1u, 0u},
                {2u, 19u, 2u, 500u},
                {16u, 65u, 0u, 70000u},
                {256u, 1409u, 256u, 0u},      // e0 == K == T!
                {300u, 1409u, 300u, 70000u},  // e0 == K non-pow2 Tier32!
                {1024u, 1408u, 512u, 0u},
                {16384u, 256u, 8192u, 0u},
            };
            for (const VCase& vc : vcases) {
                BlockData blk;
                blk.init(vc.K, vc.S, 0xD2741000ull ^ (uint64_t(vc.K) * 17u + vc.e0));
                std::vector<uint32_t> sys, reps;
                for (uint32_t m = vc.e0; m < vc.K; ++m) sys.push_back(m);
                for (uint32_t j = 0u; j <= vc.e0; ++j) reps.push_back(vc.rep_base + j);
                EncodedPackets pkts;
                encode_fast(blk, sys, reps, pkts);

                const size_t dws_sz = FountainDecoder::required_workspace_bytes(vc.K, vc.S);
                const size_t vws_sz =
                    FountainDecoder::required_verify_extra_scratch_bytes(vc.K, vc.S);
                ExactAlignedBuffer dmem(dws_sz);
                ExactAlignedBuffer vmem(vws_sz);
                Workspace dws = dmem.workspace();
                FountainDecoder dec;
                REQUIRE(dec.reset(vc.K, vc.S, dws) == Status::Ok);
                for (uint32_t i = 0u; i < vc.K; ++i) {
                    REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
                }

                // Verify extra repair (pkts[K]) BEFORE decode() AND AFTER decode(), 1T & 4T
                for (int phase = 0; phase < 2; ++phase) {
                    if (phase == 1) {
                        std::vector<uint8_t> out(blk.storage.size(), 0u);
                        std::vector<uint8_t*> out_ptrs(vc.K);
                        for (uint32_t i = 0u; i < vc.K; ++i) {
                            out_ptrs[i] = out.data() + static_cast<size_t>(i) * vc.S;
                        }
                        REQUIRE(dec.decode(out_ptrs.data(), pool4.parallel_for_fn()) == Status::Ok);
                        REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) ==
                                0);
                    }
                    for (uint32_t nt : {1u, 4u}) {
                        std::memset(vmem.ptr, 0xA5, vws_sz);
                        Workspace vws = vmem.workspace();
                        bool ok = false;
                        const ParallelForFn pf =
                            (nt > 1u) ? pool4.parallel_for_fn() : ParallelForFn{};
                        REQUIRE(dec.verify_extra_packet(pkts.ids[vc.K], pkts.ptrs[vc.K],
                                                        pkts.lens[vc.K], vws, &ok, pf) ==
                                Status::Ok);
                        REQUIRE(ok == true);
                        REQUIRE(vws.used() == 0u);

                        // Flip 1 byte in extra repair -> InvalidArgument + consistent=false
                        std::vector<uint8_t> bad = pkts.bufs[vc.K];
                        bad[bad.size() / 2u] ^= 0x80u;
                        bool ok2 = true;
                        REQUIRE(dec.verify_extra_packet(pkts.ids[vc.K], bad.data(), bad.size(),
                                                        vws, &ok2, pf) == Status::InvalidArgument);
                        REQUIRE(ok2 == false);
                        REQUIRE(vws.used() == 0u);
                    }
                }
            }
        }

        // (2d) Arrival-order invariance (#1901 P1-3): displaced surplus repair (rep_phys_slot ==
        //      kNoPhysSlot while still in logical hash table) MUST be accepted as a valid (K+1)-th
        //      verification point (NOT DuplicatePacket!), whereas all canonical K physical packets
        //      return DuplicatePacket (leaving *out_consistent untouched!).
        {
            const uint32_t K = 16u;
            const size_t S = 65u;
            BlockData blk;
            blk.init(K, S, 0xD2742001ull);
            std::vector<uint32_t> sys;
            for (uint32_t m = 0u; m < K; ++m) sys.push_back(m);
            std::vector<uint32_t> reps = {5u, 10u, 200u, 500u};
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);

            const size_t dws_sz = FountainDecoder::required_workspace_bytes(K, S);
            const size_t vws_sz = FountainDecoder::required_verify_extra_scratch_bytes(K, S);
            ExactAlignedBuffer dmem(dws_sz);
            ExactAlignedBuffer vmem(vws_sz);
            Workspace dws = dmem.workspace();
            Workspace vws = vmem.workspace();
            FountainDecoder dec;
            REQUIRE(dec.reset(K, S, dws) == Status::Ok);

            // Feed 14 sources {0..13} + 2 repairs {200, 500} -> reaches K=16!
            for (uint32_t i = 0u; i < 14u; ++i) {
                REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
            }
            const size_t r5 = K + 0u;
            const size_t r10 = K + 1u;
            const size_t r200 = K + 2u;
            const size_t r500 = K + 3u;
            REQUIRE(dec.add_packet(pkts.ids[r200], pkts.ptrs[r200], pkts.lens[r200]) == Status::Ok);
            REQUIRE(dec.add_packet(pkts.ids[r500], pkts.ptrs[r500], pkts.lens[r500]) == Status::Ok);
            REQUIRE(dec.can_decode());

            // Now feed late source 14 (displaces r500's physical slot!) and lower repair r5
            // (displaces r200's physical slot!). Both r500 and r200 remain in logical hash table
            // (so add_packet would reject them as DuplicatePacket), yet NEITHER is in canonical K!
            REQUIRE(dec.add_packet(pkts.ids[14], pkts.ptrs[14], pkts.lens[14]) == Status::Ok);
            REQUIRE(dec.add_packet(pkts.ids[r5], pkts.ptrs[r5], pkts.lens[r5]) == Status::Ok);
            REQUIRE(dec.add_packet(pkts.ids[r500], pkts.ptrs[r500], pkts.lens[r500]) ==
                    Status::DuplicatePacket);
            REQUIRE(dec.add_packet(pkts.ids[r200], pkts.ptrs[r200], pkts.lens[r200]) ==
                    Status::DuplicatePacket);

            // verify_extra_packet MUST ACCEPT both displaced r500 and r200 as valid (K+1)-th points!
            for (size_t disp : {r200, r500, r10, size_t{15u}}) {
                bool ok = false;
                REQUIRE(dec.verify_extra_packet(pkts.ids[disp], pkts.ptrs[disp], pkts.lens[disp],
                                                vws, &ok) == Status::Ok);
                REQUIRE(ok == true);
                REQUIRE(vws.used() == 0u);
                std::vector<uint8_t> bad = pkts.bufs[disp];
                bad[0] ^= 0x01u;
                bool ok_bad = true;
                REQUIRE(dec.verify_extra_packet(pkts.ids[disp], bad.data(), bad.size(), vws,
                                                &ok_bad) == Status::InvalidArgument);
                REQUIRE(ok_bad == false);
            }

            // Every canonical physically resident packet (sources 0..14 and physical repair r5)
            // MUST return DuplicatePacket and leave *out_consistent UNTOUCHED!
            for (size_t res : {size_t{0u}, size_t{7u}, size_t{14u}, r5}) {
                bool sentinel = true;
                REQUIRE(dec.verify_extra_packet(pkts.ids[res], pkts.ptrs[res], pkts.lens[res], vws,
                                                &sentinel) == Status::DuplicatePacket);
                REQUIRE(sentinel == true);
                sentinel = false;
                REQUIRE(dec.verify_extra_packet(pkts.ids[res], pkts.ptrs[res], pkts.lens[res], vws,
                                                &sentinel) == Status::DuplicatePacket);
                REQUIRE(sentinel == false);
            }
        }

        // (2e) Complete Preflight Error Precedence & Aliasing Matrix (*out_consistent untouched!)
        {
            const uint32_t K = 15u;  // non-pow2 (T=16) so pid=0xFFFFFFFF has coord=2^32 (OOB!)
            const size_t S = 65u;
            BlockData blk;
            blk.init(K, S, 0xD2743001ull);
            std::vector<uint32_t> sys;
            for (uint32_t m = 0u; m < 14u; ++m) sys.push_back(m);
            std::vector<uint32_t> reps = {0u, 1u, 300u};
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);

            const size_t dws_sz = FountainDecoder::required_workspace_bytes(K, S);
            const size_t vws_sz = FountainDecoder::required_verify_extra_scratch_bytes(K, S);
            ExactAlignedBuffer dmem(dws_sz);
            ExactAlignedBuffer vmem(vws_sz);
            Workspace vws = vmem.workspace();
            const size_t ex_t1 = K;       // idx 15 = repair 1 (Tier1)
            const size_t ex_t2 = K + 1u;  // idx 16 = repair 300 (Tier2)

            // 1. Uninitialized decoder -> InvalidArgument, sentinel untouched
            {
                FountainDecoder uninit;
                bool sentinel = true;
                REQUIRE(uninit.verify_extra_packet(pkts.ids[ex_t1], pkts.ptrs[ex_t1],
                                                   pkts.lens[ex_t1], vws,
                                                   &sentinel) == Status::InvalidArgument);
                REQUIRE(sentinel == true);
                REQUIRE(vws.used() == 0u);
            }
            // 2. Post-borrowed decode_block() -> InvalidArgument
            {
                Workspace dws = dmem.workspace();
                FountainDecoder bdec;
                std::vector<uint8_t> out(blk.storage.size(), 0u);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + i * S;
                REQUIRE(bdec.decode_block(K, S, pkts.ids.data(), pkts.ptrs.data(), pkts.lens.data(),
                                          K, out_ptrs.data(), dws) == Status::Ok);
                bool sentinel = false;
                REQUIRE(bdec.verify_extra_packet(pkts.ids[ex_t1], pkts.ptrs[ex_t1],
                                                 pkts.lens[ex_t1], vws,
                                                 &sentinel) == Status::InvalidArgument);
                REQUIRE(sentinel == false);
            }
            // 3. NeedMorePackets + InvalidArgument aliasing precedence BEFORE NeedMorePackets
            {
                Workspace dws = dmem.workspace();
                FountainDecoder dec;
                REQUIRE(dec.reset(K, S, dws) == Status::Ok);
                for (uint32_t i = 0u; i < 10u; ++i) {
                    REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
                }
                // Helper checking BOTH `true` and `false` initial *out_consistent sentinels stay
                // untouched on every preflight error (P2-5 / Carbon P2-3).
                auto check_ver_err = [&](Status exp, uint32_t pid, const uint8_t* ptr, size_t len,
                                         Workspace& w) {
                    for (bool init_val : {false, true}) {
                        bool sentinel = init_val;
                        const size_t m0 = w.used();
                        REQUIRE(dec.verify_extra_packet(pid, ptr, len, w, &sentinel) == exp);
                        REQUIRE(sentinel == init_val);
                        REQUIRE(w.used() == m0);
                    }
                };
                // Aliasing data with scratch beats NeedMorePackets!
                check_ver_err(Status::InvalidArgument, pkts.ids[ex_t1],
                              static_cast<const uint8_t*>(vmem.ptr), pkts.lens[ex_t1], vws);
                // Normal call returns NeedMorePackets
                check_ver_err(Status::NeedMorePackets, pkts.ids[ex_t1], pkts.ptrs[ex_t1],
                              pkts.lens[ex_t1], vws);

                // Finish feeding to K=15
                for (uint32_t i = 10u; i < K; ++i) {
                    REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
                }
                // data == nullptr -> InvalidArgument
                check_ver_err(Status::InvalidArgument, pkts.ids[ex_t1], nullptr, pkts.lens[ex_t1],
                              vws);
                // scratch overlapping live decoder workspace / &dec / &scratch -> InvalidArgument (P1-4!)
                {
                    Workspace alias_dws = Workspace::from_external(dmem.ptr, dws_sz);
                    check_ver_err(Status::InvalidArgument, pkts.ids[ex_t1], pkts.ptrs[ex_t1],
                                  pkts.lens[ex_t1], alias_dws);
                    Workspace alias_this = Workspace::from_external(&dec, sizeof(FountainDecoder));
                    REQUIRE(alias_this.remaining() > 0u);
                    check_ver_err(Status::InvalidArgument, pkts.ids[ex_t1], pkts.ptrs[ex_t1],
                                  pkts.lens[ex_t1], alias_this);
                    struct alignas(64) SelfWsHolder {
                        Workspace w;
                        uint8_t pad[64]{};
                    } self_holder{};
                    self_holder.w = Workspace::from_external(&self_holder, sizeof(self_holder));
                    REQUIRE(self_holder.w.remaining() >= 64u);
                    check_ver_err(Status::InvalidArgument, pkts.ids[ex_t1], pkts.ptrs[ex_t1],
                                  pkts.lens[ex_t1], self_holder.w);
                }
                // out_consistent overlapping live decoder workspace / &dec / &vws / scratch / data
                bool* const bad_out_dws = reinterpret_cast<bool*>(dmem.ptr);
                bool* const bad_out_dec = reinterpret_cast<bool*>(&dec);
                bool* const bad_out_vws_desc = reinterpret_cast<bool*>(&vws);
                bool* const bad_out_vws = reinterpret_cast<bool*>(vmem.ptr);
                std::vector<uint8_t> mutable_pkt = pkts.bufs[ex_t1];
                bool* const bad_out_data = reinterpret_cast<bool*>(mutable_pkt.data());
                REQUIRE(dec.verify_extra_packet(pkts.ids[ex_t1], pkts.ptrs[ex_t1], pkts.lens[ex_t1],
                                                vws, bad_out_dws) == Status::InvalidArgument);
                REQUIRE(dec.verify_extra_packet(pkts.ids[ex_t1], pkts.ptrs[ex_t1], pkts.lens[ex_t1],
                                                vws, bad_out_dec) == Status::InvalidArgument);
                REQUIRE(dec.verify_extra_packet(pkts.ids[ex_t1], pkts.ptrs[ex_t1], pkts.lens[ex_t1],
                                                vws, bad_out_vws_desc) == Status::InvalidArgument);
                REQUIRE(dec.verify_extra_packet(pkts.ids[ex_t1], pkts.ptrs[ex_t1], pkts.lens[ex_t1],
                                                vws, bad_out_vws) == Status::InvalidArgument);
                REQUIRE(dec.verify_extra_packet(pkts.ids[ex_t1], mutable_pkt.data(),
                                                mutable_pkt.size(), vws, bad_out_data) ==
                        Status::InvalidArgument);
                // CapacityExceeded (out-of-horizon packet_id) -> CapacityExceeded
                const uint32_t oob_pid = 0xFFFFFFFFu;
                REQUIRE(!FountainEncoder::is_valid_packet_id(K, oob_pid));
                check_ver_err(Status::CapacityExceeded, oob_pid, pkts.ptrs[ex_t1], pkts.lens[ex_t1],
                              vws);
                // InvalidSize: 0, S-1, and unaligned S on Tier2 repair (ex_t2, odd S=65)
                check_ver_err(Status::InvalidSize, pkts.ids[ex_t1], pkts.ptrs[ex_t1], 0u, vws);
                check_ver_err(Status::InvalidSize, pkts.ids[ex_t1], pkts.ptrs[ex_t1], S - 1u, vws);
                check_ver_err(Status::InvalidSize, pkts.ids[ex_t2], pkts.ptrs[ex_t2], S, vws);
                // WorkspaceTooSmall -> WorkspaceTooSmall, sentinel untouched, scratch rewound
                ExactAlignedBuffer tiny(64u);
                Workspace tiny_ws = tiny.workspace();
                check_ver_err(Status::WorkspaceTooSmall, pkts.ids[ex_t1], pkts.ptrs[ex_t1],
                              pkts.lens[ex_t1], tiny_ws);
            }
        }

        // (2f) 7-ISA parity & 8-thread concurrent `verify_extra_packet(...) const` TSan stress
        {
            const uint32_t K = 256u;
            const size_t S = 1409u;
            BlockData blk;
            blk.init(K, S, 0xD2744001ull);
            std::vector<uint32_t> sys, reps;
            for (uint32_t m = 128u; m < K; ++m) sys.push_back(m);
            for (uint32_t j = 0u; j < 136u; ++j) reps.push_back(j * 3u + 70000u);
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);

            const size_t dws_sz = FountainDecoder::required_workspace_bytes(K, S);
            const size_t vws_sz = FountainDecoder::required_verify_extra_scratch_bytes(K, S);
            ExactAlignedBuffer dmem(dws_sz);
            Workspace dws = dmem.workspace();
            FountainDecoder dec;
            REQUIRE(dec.reset(K, S, dws) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(dec.add_packet(pkts.ids[i], pkts.ptrs[i], pkts.lens[i]) == Status::Ok);
            }

            // 7-ISA parity
            ExactAlignedBuffer vmem(vws_sz);
            uint32_t tested = 0u;
            for (IsaLevel isa : all_isas) {
                if (!serval::isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ++tested;
                Workspace vws = vmem.workspace();
                bool ok = false;
                REQUIRE(dec.verify_extra_packet(pkts.ids[K], pkts.ptrs[K], pkts.lens[K], vws, &ok,
                                                pool4.parallel_for_fn()) == Status::Ok);
                REQUIRE(ok == true);
                std::vector<uint8_t> bad = pkts.bufs[K];
                bad[13u] ^= 0x40u;
                bool ok2 = true;
                REQUIRE(dec.verify_extra_packet(pkts.ids[K], bad.data(), bad.size(), vws, &ok2,
                                                pool4.parallel_for_fn()) ==
                        Status::InvalidArgument);
                REQUIRE(ok2 == false);
            }
            REQUIRE(tested == expected_host_isas);

            // 8-thread concurrent read-only verify_extra_packet on ONE quiescent const decoder
            const FountainDecoder& cdec = dec;
            std::vector<std::thread> threads;
            threads.reserve(8u);
            for (uint32_t t = 0u; t < 8u; ++t) {
                threads.emplace_back([&, t]() {
                    ExactAlignedBuffer tmem(vws_sz);
                    Workspace tws = tmem.workspace();
                    const size_t extra_idx = static_cast<size_t>(K) + t;
                    const bool corrupt = ((t & 1u) != 0u);
                    std::vector<uint8_t> payload = pkts.bufs[extra_idx];
                    if (corrupt) payload[t * 7u] ^= 0x20u;
                    for (int rep = 0; rep < 4; ++rep) {
                        bool ok = corrupt;
                        const Status st = cdec.verify_extra_packet(
                            pkts.ids[extra_idx], payload.data(), payload.size(), tws, &ok);
                        REQUIRE(tws.used() == 0u);
                        if (corrupt) {
                            REQUIRE(st == Status::InvalidArgument);
                            REQUIRE(ok == false);
                        } else {
                            REQUIRE(st == Status::Ok);
                            REQUIRE(ok == true);
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
        }
    }

    // ========================================================================
    // (3) Wave D 7.5a: FountainDecodePlan
    // ========================================================================
    {
        // (3a) Default/uninitialized accessors, both decode_stripe overloads, move semantics,
        //      and zero-returning sizing guards.
        {
            FountainDecodePlan empty;
            REQUIRE(!empty.initialized());
            REQUIRE(empty.source_count() == 0u);
            REQUIRE(empty.domain_size() == 0u);
            REQUIRE(empty.input_packet_count() == 0u);
            REQUIRE(empty.lost_source_count() == 0u);
            REQUIRE(empty.dense_block_count() == 0u);
            REQUIRE(empty.sparse_repair_count() == 0u);
            REQUIRE(empty.active_tier() == Tier::Tier8);
            REQUIRE(empty.stripe_scratch_bytes(64u) == 0u);

            uint8_t dummy = 0u;
            const uint8_t* p_in[1] = {&dummy};
            uint8_t* p_out[1] = {&dummy};
            ExactAlignedBuffer smem(4096u);
            Workspace sws = smem.workspace();
            REQUIRE(empty.decode_stripe(1u, 1u, p_in, p_out, sws) == Status::InvalidArgument);
            REQUIRE(empty.decode_stripe(1u, p_in, p_out, sws) == Status::InvalidArgument);

            uint32_t id0[1] = {0u};
            REQUIRE(FountainDecodePlan::required_workspace_bytes(0u, id0, 1u) == 0u);
            REQUIRE(FountainDecodePlan::required_workspace_bytes(
                        FountainDecodePlan::kMaxK + 1u, id0, 1u) == 0u);
            REQUIRE(FountainDecodePlan::required_workspace_bytes(1u, nullptr, 1u) == 0u);
            REQUIRE(FountainDecodePlan::required_workspace_bytes(2u, id0, 1u) == 0u);
            REQUIRE(FountainDecodePlan::required_init_scratch_bytes(0u, id0, 1u) == 0u);
            REQUIRE(FountainDecodePlan::required_init_scratch_bytes(1u, nullptr, 1u) == 0u);
            REQUIRE(FountainDecodePlan::required_stripe_scratch_bytes(0u, 64u) == 0u);
            REQUIRE(FountainDecodePlan::required_stripe_scratch_bytes(16u, 0u) == 0u);
            REQUIRE(FountainDecodePlan::required_stripe_scratch_bytes(
                        16u, std::numeric_limits<size_t>::max() - 16u) == 0u);
            FountainConfig bad_cfg{};
            bad_cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max();
            REQUIRE(FountainDecodePlan::required_workspace_bytes(1u, id0, 1u, bad_cfg) == 0u);
            REQUIRE(FountainDecodePlan::required_init_scratch_bytes(1u, id0, 1u, bad_cfg) == 0u);
            REQUIRE(FountainDecodePlan::required_stripe_scratch_bytes(1u, 64u, bad_cfg) == 0u);
        }

        // (3b) All 8 PlanScalarKind paths across Tiers 1-3, exact 0xA5-poisoned workspaces,
        //      stripe_scratch_bytes <= required_stripe_scratch_bytes, non-zero entry mark,
        //      odd S + 0xFF slack bytes, packet_lens == nullptr, both overloads, move semantics!
        auto verify_plan_case = [&](uint32_t K, size_t S, const std::vector<uint32_t>& sys,
                                    const std::vector<uint32_t>& reps, const FountainConfig& cfg,
                                    FountainDecodeRegime exp_reg, Tier exp_tier, uint64_t seed) {
            BlockData blk1, blk2;
            blk1.init(K, S, seed);
            blk2.init(K, S, seed ^ 0x55AA55AA55AA55AAull);
            EncodedPackets pkts1, pkts2;
            encode_fast(blk1, sys, reps, pkts1);
            encode_fast(blk2, sys, reps, pkts2);
            const uint32_t N = static_cast<uint32_t>(pkts1.ids.size());

            const size_t pws_sz =
                FountainDecodePlan::required_workspace_bytes(K, pkts1.ids.data(), N, cfg);
            const size_t isc_sz =
                FountainDecodePlan::required_init_scratch_bytes(K, pkts1.ids.data(), N, cfg, 4u);
            REQUIRE(pws_sz > 0u);
            REQUIRE(isc_sz > 0u);

            ExactAlignedBuffer pmem(pws_sz + 19u);
            ExactAlignedBuffer imem(isc_sz + 29u);
            std::memset(pmem.ptr, 0xA5, pws_sz + 19u);
            std::memset(imem.ptr, 0xA5, isc_sz + 29u);
            Workspace pws = pmem.workspace();
            Workspace isc = imem.workspace();
            uint8_t* p_pre = static_cast<uint8_t*>(pws.alloc_bytes(19u, 1u));
            uint8_t* i_pre = static_cast<uint8_t*>(isc.alloc_bytes(29u, 1u));
            std::memset(p_pre, 0x7E, 19u);
            std::memset(i_pre, 0x6D, 29u);
            const size_t i_mark = isc.used();

            FountainDecodePlan plan;
            REQUIRE(plan.init(K, pkts1.ids.data(), N, cfg, pws, isc, pool4.parallel_for_fn()) ==
                    Status::Ok);
            REQUIRE(isc.used() == i_mark);
            for (size_t k = 0u; k < 19u; ++k) REQUIRE(p_pre[k] == 0x7Eu);
            for (size_t k = 0u; k < 29u; ++k) REQUIRE(i_pre[k] == 0x6Du);

            REQUIRE(plan.initialized());
            REQUIRE(plan.source_count() == K);
            REQUIRE(plan.domain_size() == FountainEncoder::domain_size(K));
            REQUIRE(plan.input_packet_count() == N);
            REQUIRE(plan.lost_source_count() == K - static_cast<uint32_t>(sys.size()));
            REQUIRE(plan.active_tier() == exp_tier);

            // Move ctor + move assign + self-move check
            FountainDecodePlan moved(std::move(plan));
            REQUIRE(!plan.initialized());
            REQUIRE(moved.initialized());
            plan = std::move(moved);
            REQUIRE(!moved.initialized());
            REQUIRE(plan.initialized());
            FountainDecodePlan* self_ptr = &plan;
            plan = std::move(*self_ptr);
            REQUIRE(plan.initialized());

            for (uint32_t nt : {1u, 4u}) {
                const size_t tight_scr = plan.stripe_scratch_bytes(S, nt);
                const size_t cons_scr =
                    FountainDecodePlan::required_stripe_scratch_bytes(K, S, cfg, nt);
                REQUIRE(tight_scr > 0u);
                REQUIRE(cons_scr >= tight_scr);
                REQUIRE(plan.stripe_scratch_bytes(S, 0u) == plan.stripe_scratch_bytes(S, 1u));

                ExactAlignedBuffer smem(tight_scr + 13u);
                std::memset(smem.ptr, 0xA5, tight_scr + 13u);
                Workspace sws = smem.workspace();
                uint8_t* s_pre = static_cast<uint8_t*>(sws.alloc_bytes(13u, 1u));
                std::memset(s_pre, 0x4B, 13u);
                const size_t s_mark = sws.used();

                const ParallelForFn pf = (nt > 1u) ? pool4.parallel_for_fn() : ParallelForFn{};

                // Stripe 1: explicit K overload + explicit packet_lens + out_stats
                std::vector<uint8_t> out1(blk1.storage.size(), 0x5Au);
                std::vector<uint8_t*> out1_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) out1_ptrs[i] = out1.data() + i * S;
                FountainDecodeStats st1{};
                REQUIRE(plan.decode_stripe(K, S, pkts1.ptrs.data(), out1_ptrs.data(), sws, pf,
                                           pkts1.lens.data(), &st1) == Status::Ok);
                REQUIRE(sws.used() == s_mark);
                for (size_t k = 0u; k < 13u; ++k) REQUIRE(s_pre[k] == 0x4Bu);
                REQUIRE(st1.k == K);
                REQUIRE(st1.domain_t == plan.domain_size());
                REQUIRE(st1.lost_source_count == plan.lost_source_count());
                REQUIRE(st1.dense_block_count == plan.dense_block_count());
                REQUIRE(st1.sparse_repair_count == plan.sparse_repair_count());
                REQUIRE(st1.active_tier == exp_tier);
                REQUIRE(st1.regime == exp_reg);
                REQUIRE(std::memcmp(out1.data(), blk1.storage.data(), blk1.storage.size()) == 0);

                // Stripe 2: convenience overload (no K) + packet_lens == nullptr
                std::vector<uint8_t> out2(blk2.storage.size(), 0x5Au);
                std::vector<uint8_t*> out2_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) out2_ptrs[i] = out2.data() + i * S;
                REQUIRE(plan.decode_stripe(S, pkts2.ptrs.data(), out2_ptrs.data(), sws, pf) ==
                        Status::Ok);
                REQUIRE(sws.used() == s_mark);
                REQUIRE(std::memcmp(out2.data(), blk2.storage.data(), blk2.storage.size()) == 0);
            }
        };

        FountainConfig cfg_def{};
        cfg_def.parallel_min_work_bytes = 0u;

        // 1. ZeroLoss (with surplus ignored repairs!)
        {
            std::vector<uint32_t> sys, reps = {0u, 100u};
            for (uint32_t m = 0u; m < 64u; ++m) sys.push_back(m);
            verify_plan_case(64u, 1409u, sys, reps, cfg_def, FountainDecodeRegime::ZeroLoss,
                             Tier::Tier8, 0xD2750101ull);
        }
        // 2. DirectE1 (aligned S=64 & odd S=65)
        {
            std::vector<uint32_t> sys, reps = {0u};
            for (uint32_t m = 1u; m < 64u; ++m) sys.push_back(m);
            verify_plan_case(64u, 64u, sys, reps, cfg_def, FountainDecodeRegime::RegimeA_Direct,
                             Tier::Tier8, 0xD2750201ull);
            verify_plan_case(64u, 65u, sys, reps, cfg_def, FountainDecodeRegime::RegimeA_Direct,
                             Tier::Tier8, 0xD2750202ull);
        }
        // 3. DirectGeneral (e0=8 across Tier8, Tier16, Tier32)
        {
            std::vector<uint32_t> sys, r8, r16, r32;
            for (uint32_t m = 8u; m < 64u; ++m) sys.push_back(m);
            for (uint32_t j = 0u; j < 8u; ++j) {
                r8.push_back(j);
                r16.push_back(512u + j);
                r32.push_back(70000u + j);
            }
            verify_plan_case(64u, 1409u, sys, r8, cfg_def, FountainDecodeRegime::RegimeA_Direct,
                             Tier::Tier8, 0xD2750301ull);
            verify_plan_case(64u, 1409u, sys, r16, cfg_def, FountainDecodeRegime::RegimeA_Direct,
                             Tier::Tier16, 0xD2750302ull);
            verify_plan_case(64u, 1409u, sys, r32, cfg_def, FountainDecodeRegime::RegimeA_Direct,
                             Tier::Tier32, 0xD2750303ull);
        }
        // 4. Residual (e0=64, 1-block Tier16 & 2-block Tier32)
        {
            std::vector<uint32_t> sys, r1, r2;
            for (uint32_t m = 64u; m < 512u; ++m) sys.push_back(m);
            for (uint32_t j = 0u; j < 64u; ++j) r1.push_back(j);
            for (uint32_t j = 0u; j < 32u; ++j) r2.push_back(70000u + j);
            for (uint32_t j = 0u; j < 32u; ++j) r2.push_back(70512u + j);
            FountainConfig cfg_res = cfg_def;
            cfg_res.direct_cauchy_max_erasures = 16u;
            cfg_res.residual_fastpath_max_erasures = 96u;
            verify_plan_case(512u, 1409u, sys, r1, cfg_res, FountainDecodeRegime::RegimeA_Residual,
                             Tier::Tier16, 0xD2750401ull);
            verify_plan_case(512u, 1409u, sys, r2, cfg_res, FountainDecodeRegime::RegimeA_Residual,
                             Tier::Tier32, 0xD2750402ull);
        }
        // 5. CompleteBlock (e0 == K == T single complete block: Tier8, Tier16, Tier32)
        {
            std::vector<uint32_t> r16, r256_16, r256_32;
            for (uint32_t j = 0u; j < 16u; ++j) r16.push_back(j);
            for (uint32_t j = 0u; j < 256u; ++j) r256_16.push_back(j);
            for (uint32_t j = 0u; j < 256u; ++j) r256_32.push_back(65536u + j);
            FountainConfig cfg_cb = cfg_def;
            cfg_cb.direct_cauchy_max_erasures = 0u;
            verify_plan_case(16u, 1409u, {}, r16, cfg_cb, FountainDecodeRegime::RegimeB_Dense,
                             Tier::Tier8, 0xD2750501ull);
            verify_plan_case(256u, 1409u, {}, r256_16, cfg_cb, FountainDecodeRegime::RegimeB_Dense,
                             Tier::Tier16, 0xD2750502ull);
            verify_plan_case(256u, 1409u, {}, r256_32, cfg_cb, FountainDecodeRegime::RegimeB_Dense,
                             Tier::Tier32, 0xD2750503ull);
        }
        // 6. RaggedDyadic (non-pow2 K=700, 99% scattered Tier32) & Midpoint2Way (pow2 K=1024)
        {
            std::vector<uint32_t> sys, reps;
            make_scattered_pattern(700u, 99u, true, sys, reps);
            verify_plan_case(700u, 1409u, sys, reps, cfg_def, FountainDecodeRegime::RegimeC_Sparse,
                             Tier::Tier32, 0xD2750601ull);
            make_scattered_pattern(1024u, 99u, true, sys, reps);
            verify_plan_case(1024u, 1409u, sys, reps, cfg_def, FountainDecodeRegime::RegimeC_Sparse,
                             Tier::Tier32, 0xD2750602ull);
        }
        // 7. SwapRatioBC: RegimeB_Dense (K=1024 Tier16 & K=256 Tier32 multi-epoch),
        //    Hybrid B+C1 (k_s=8), Hybrid B+C2 (k_s=80), and pure SwapRatioBC C2 (50% scattered)
        {
            // Dense K=1024 Tier16
            std::vector<uint32_t> sys, reps;
            for (uint32_t m = 512u; m < 1024u; ++m) sys.push_back(m);
            for (uint32_t j = 0u; j < 512u; ++j) reps.push_back(j);
            verify_plan_case(1024u, 1408u, sys, reps, cfg_def, FountainDecodeRegime::RegimeB_Dense,
                             Tier::Tier16, 0xD2750701ull);

            // Multi-epoch Tier32 Dense K=256 (blocks in epoch 1 AND epoch 2 -> exercises chain_plans!)
            sys.clear();
            reps.clear();
            for (uint32_t m = 180u; m < 256u; ++m) sys.push_back(m);
            for (uint32_t j = 0u; j < 90u; ++j) reps.push_back(65536u + j);
            for (uint32_t j = 0u; j < 90u; ++j) reps.push_back(131072u + j);
            FountainConfig cfg_me = cfg_def;
            cfg_me.direct_cauchy_max_erasures = 0u;
            cfg_me.residual_fastpath_max_erasures = 0u;
            verify_plan_case(256u, 1409u, sys, reps, cfg_me, FountainDecodeRegime::RegimeB_Dense,
                             Tier::Tier32, 0xD2750702ull);

            // Hybrid B+C1 (k_s = 8)
            sys.clear();
            reps.clear();
            for (uint32_t m = 128u; m < 256u; ++m) sys.push_back(m);
            for (uint32_t j = 0u; j < 120u; ++j) reps.push_back(j);
            for (uint32_t j = 0u; j < 8u; ++j) reps.push_back(70000u + j * 257u);
            verify_plan_case(256u, 1409u, sys, reps, cfg_me, FountainDecodeRegime::RegimeBC_Hybrid,
                             Tier::Tier32, 0xD2750703ull);

            // Hybrid B+C2 (k_s = 80 > sparse_direct_max_count)
            sys.clear();
            reps.clear();
            for (uint32_t m = 160u; m < 256u; ++m) sys.push_back(m);
            for (uint32_t j = 0u; j < 80u; ++j) reps.push_back(j);
            for (uint32_t j = 0u; j < 80u; ++j) reps.push_back(70000u + j * 257u);
            FountainConfig cfg_c2 = cfg_me;
            cfg_c2.dense_block_min_packets = 16u;
            cfg_c2.sparse_direct_max_count = 16u;
            verify_plan_case(256u, 1409u, sys, reps, cfg_c2, FountainDecodeRegime::RegimeBC_Hybrid,
                             Tier::Tier32, 0xD2750704ull);

            // Pure SwapRatioBC C2 (50% < 75% Midpoint gate -> forces SwapRatioBC C2!)
            sys.clear();
            reps.clear();
            for (uint32_t m = 128u; m < 256u; ++m) sys.push_back(m);
            for (uint32_t j = 0u; j < 128u; ++j) reps.push_back(70000u + j * 257u);
            verify_plan_case(256u, 1409u, sys, reps, cfg_c2, FountainDecodeRegime::RegimeC_Sparse,
                             Tier::Tier32, 0xD2750705ull);
        }

        // (3c) Odd-S slack-byte safety + nullable survivors + overlapping/cyclic survivors
        {
            const uint32_t K = 16u;
            const size_t S = 65u;
            const size_t aligned_s = 68u;
            BlockData blk;
            blk.init(K, S, 0xD2750801ull);
            std::vector<uint32_t> sys = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
            std::vector<uint32_t> reps = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);

            const size_t pws_sz =
                FountainDecodePlan::required_workspace_bytes(K, pkts.ids.data(), K);
            const size_t isc_sz =
                FountainDecodePlan::required_init_scratch_bytes(K, pkts.ids.data(), K);
            ExactAlignedBuffer pmem(pws_sz);
            ExactAlignedBuffer imem(isc_sz);
            Workspace pws = pmem.workspace();
            Workspace isc = imem.workspace();
            FountainDecodePlan plan;
            REQUIRE(plan.init(K, pkts.ids.data(), K, pws, isc) == Status::Ok);
            const size_t s_sz = plan.stripe_scratch_bytes(S, 1u);
            ExactAlignedBuffer smem(s_sz);
            Workspace sws = smem.workspace();

            // Pad source & Tier-1 repair buffers to aligned_s with 0xFF slack bytes!
            std::vector<std::vector<uint8_t>> padded(K, std::vector<uint8_t>(aligned_s, 0xFFu));
            std::vector<const uint8_t*> pptrs(K);
            std::vector<size_t> plens(K, aligned_s);
            for (uint32_t i = 0u; i < K; ++i) {
                std::memcpy(padded[i].data(), pkts.ptrs[i], S);
                pptrs[i] = padded[i].data();
            }

            // Build shifted cross-row overlapping surviving buffer layout:
            //   - src 0 -> nullptr (skipped!)
            //   - src 1 -> exact in-place no-op (padded[1])
            //   - src 2 & src 3 in one contiguous region `cyc` with cycle {A, B} -> {B+1, A+1}!
            std::vector<uint8_t> cyc(S * 4u, 0u);
            std::memcpy(cyc.data() + 0u, blk.ptrs[2], S);
            std::memcpy(cyc.data() + S + 8u, blk.ptrs[3], S);
            pptrs[2] = cyc.data() + 0u;
            plens[2] = S;
            pptrs[3] = cyc.data() + S + 8u;
            plens[3] = S;

            std::vector<uint8_t> out(K * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + i * S;
            out_ptrs[0] = nullptr;
            out_ptrs[1] = padded[1].data();
            out_ptrs[2] = cyc.data() + S + 9u;  // shifted overlap with src 3!
            out_ptrs[3] = cyc.data() + 1u;      // shifted overlap with src 2!

            REQUIRE(plan.decode_stripe(K, S, pptrs.data(), out_ptrs.data(), sws, ParallelForFn{},
                                       plens.data()) == Status::Ok);
            REQUIRE(sws.used() == 0u);
            for (uint32_t i = 1u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], blk.ptrs[i], S) == 0);
            }
        }

        // (3d) Exact #1901 R2 init() Scan Precedence across Path 0 (monotonic), Path 1 (K<=1024),
        //      AND Path 2 (K>1024, unsorted, eviction, surplus ignore, late-source tier drop, and
        //      0-byte workspaces proving CapacityExceeded/DuplicatePacket/NeedMorePackets beat
        //      WorkspaceTooSmall!) + Transactional Rollback!
        {
            Workspace zero_ws;
            Workspace zero_isc;
            uint8_t tiny_buf1[16]{};
            uint8_t tiny_buf2[16]{};
            Workspace small_ws = Workspace::from_external(tiny_buf1, sizeof(tiny_buf1));
            Workspace small_isc = Workspace::from_external(tiny_buf2, sizeof(tiny_buf2));

            // Test BOTH K=31 (Path 1, non-pow2 so 0xFFFFFFFF is OOB!) AND K=1100 (Path 2)
            for (uint32_t K : {31u, 1100u}) {
                // 1. Out-of-horizon beats WorkspaceTooSmall (on 0-byte WS!)
                {
                    std::vector<uint32_t> ids(K);
                    for (uint32_t i = 0u; i < K; ++i) ids[i] = i;
                    ids[K / 2u] = 0xFFFFFFFFu;
                    REQUIRE(FountainDecodePlan::required_workspace_bytes(K, ids.data(), K) == 0u);
                    FountainDecodePlan p;
                    REQUIRE(p.init(K, ids.data(), K, zero_ws, zero_isc) == Status::CapacityExceeded);
                    REQUIRE(!p.initialized());
                }
                // 2. Duplicate source beats WorkspaceTooSmall & beats later OOB
                {
                    std::vector<uint32_t> ids(K + 1u);
                    for (uint32_t i = 0u; i < K; ++i) ids[i] = K - 1u - i;  // unsorted!
                    ids[K / 2u] = ids[0];                                    // dup source
                    ids[K] = 0xFFFFFFFFu;                                    // later OOB
                    REQUIRE(FountainDecodePlan::required_workspace_bytes(K, ids.data(), K + 1u) ==
                            0u);
                    FountainDecodePlan p;
                    REQUIRE(p.init(K, ids.data(), K + 1u, zero_ws, zero_isc) ==
                            Status::DuplicatePacket);
                }
                // 3. Duplicate retained repair (both coord == cur_M AND coord < cur_M) beats
                //    WorkspaceTooSmall on Path 1 & Path 2 (P2-6)
                {
                    std::vector<uint32_t> ids;
                    // Reverse-ordered repairs so Path 0 is skipped (hits Path 1 / Path 2!)
                    for (uint32_t j = 0u; j < K; ++j) ids.push_back(K + (K - 1u - j));
                    ids.push_back(K + (K - 1u));  // exact cur_M duplicate!
                    REQUIRE(FountainDecodePlan::required_workspace_bytes(
                                K, ids.data(), static_cast<uint32_t>(ids.size())) == 0u);
                    FountainDecodePlan p;
                    REQUIRE(p.init(K, ids.data(), static_cast<uint32_t>(ids.size()), zero_ws,
                                   zero_isc) == Status::DuplicatePacket);
                    // Strictly below cur_M retained-repair duplicate!
                    ids.back() = K + (K / 2u);
                    REQUIRE(FountainDecodePlan::required_workspace_bytes(
                                K, ids.data(), static_cast<uint32_t>(ids.size())) == 0u);
                    REQUIRE(p.init(K, ids.data(), static_cast<uint32_t>(ids.size()), zero_ws,
                                   zero_isc) == Status::DuplicatePacket);
                }
                // 4. NeedMorePackets beats WorkspaceTooSmall (unsorted K-1 packets)
                {
                    std::vector<uint32_t> ids;
                    for (uint32_t i = 0u; i < K - 1u; ++i) ids.push_back(K - 1u - i);
                    REQUIRE(FountainDecodePlan::required_workspace_bytes(
                                K, ids.data(), static_cast<uint32_t>(ids.size())) == 0u);
                    FountainDecodePlan p;
                    REQUIRE(p.init(K, ids.data(), static_cast<uint32_t>(ids.size()), zero_ws,
                                   zero_isc) == Status::NeedMorePackets);
                }
                // 5. Eviction & surplus re-arrival: K repairs [10000..10000+K-1] (reverse), then
                //    lower repair K+50 (evicts max = K+10000+K-1!), then re-arrive the evicted
                //    repair -> MUST SUCCEED (ignored, NOT DuplicatePacket!) & beat WorkspaceTooSmall
                //    only after valid scan returns WorkspaceTooSmall on small_ws!
                {
                    std::vector<uint32_t> ids;
                    for (uint32_t j = 0u; j < K; ++j) ids.push_back(K + 10000u + (K - 1u - j));
                    ids.push_back(K + 50u);                    // evicts K + 10000 + K - 1
                    ids.push_back(K + 10000u + (K - 1u));      // re-arrival of evicted -> IGNORED!
                    ids.push_back(K + 99999u);                 // surplus > cur_M -> IGNORED!
                    ids.push_back(K + 99999u);                 // dup of ignored -> IGNORED!
                    const uint32_t N = static_cast<uint32_t>(ids.size());
                    const size_t req_ws = FountainDecodePlan::required_workspace_bytes(K, ids.data(), N);
                    const size_t req_is =
                        FountainDecodePlan::required_init_scratch_bytes(K, ids.data(), N);
                    REQUIRE(req_ws > 0u && req_is > 0u);
                    FountainDecodePlan p;
                    REQUIRE(p.init(K, ids.data(), N, small_ws, small_isc) ==
                            Status::WorkspaceTooSmall);
                    REQUIRE(small_ws.used() == 0u && small_isc.used() == 0u);
                    ExactAlignedBuffer pm(req_ws);
                    ExactAlignedBuffer im(req_is);
                    Workspace pw = pm.workspace();
                    Workspace iw = im.workspace();
                    REQUIRE(p.init(K, ids.data(), N, pw, iw) == Status::Ok);
                    REQUIRE(iw.used() == 0u);
                    REQUIRE(p.initialized() && p.lost_source_count() == K);

                    // P1-5(a)/P1-6(a): End-to-end bit-exact decode_stripe() on real encoded packets
                    // through Path-2 eviction + surplus re-arrival index mapping!
                    if (K > 1024u) {
                        const size_t S_p2 = 65u;
                        BlockData blk_p2;
                        blk_p2.init(K, S_p2, 0xD2750B01ull);
                        std::vector<uint32_t> r_idx;
                        r_idx.reserve(N);
                        for (uint32_t pid : ids) r_idx.push_back(pid - K);
                        EncodedPackets ep;
                        encode_fast(blk_p2, {}, r_idx, ep);
                        ExactAlignedBuffer sm(p.stripe_scratch_bytes(S_p2, 4u));
                        Workspace sw = sm.workspace();
                        std::vector<uint8_t> out_p2(static_cast<size_t>(K) * S_p2, 0x5Au);
                        std::vector<uint8_t*> op_p2(K);
                        for (uint32_t i = 0u; i < K; ++i) op_p2[i] = out_p2.data() + i * S_p2;
                        REQUIRE(p.decode_stripe(K, S_p2, ep.ptrs.data(), op_p2.data(), sw,
                                                pool4.parallel_for_fn(), ep.lens.data()) ==
                                Status::Ok);
                        REQUIRE(sw.used() == 0u);
                        REQUIRE(std::memcmp(out_p2.data(), blk_p2.storage.data(),
                                            blk_p2.storage.size()) == 0);
                    }
                }
                // 6. Late sources dropping active_tier from Tier32 -> Tier16 (exact Path 2 binary
                //    search + end-to-end bit-exact decode_stripe() per P1-5(a)/P1-6(a)!)
                if (K > 1024u) {
                    const size_t S_p2 = 65u;
                    BlockData blk_p2;
                    blk_p2.init(K, S_p2, 0xD2750B02ull);
                    std::vector<uint32_t> sys_all, rep_all;
                    for (uint32_t m = 0u; m < K - 90u; ++m) sys_all.push_back(m);
                    for (uint32_t j = 0u; j < 10u; ++j) rep_all.push_back(80000u + (9u - j));
                    for (uint32_t j = 0u; j < 90u; ++j) rep_all.push_back(89u - j);
                    EncodedPackets ep_src, ep_rep;
                    encode_fast(blk_p2, sys_all, {}, ep_src);
                    encode_fast(blk_p2, {}, rep_all, ep_rep);

                    // Assemble exact unsorted arrival order: 10 Tier32 reps, 90 Tier16 reps,
                    // K-100 sources, then 10 late sources dropping e0 from 100 -> 90 (Tier16)!
                    std::vector<uint32_t> ids;
                    std::vector<const uint8_t*> ptrs;
                    std::vector<size_t> lens;
                    for (size_t j = 0u; j < ep_rep.ids.size(); ++j) {
                        ids.push_back(ep_rep.ids[j]);
                        ptrs.push_back(ep_rep.ptrs[j]);
                        lens.push_back(ep_rep.lens[j]);
                    }
                    for (size_t m = 0u; m < ep_src.ids.size(); ++m) {
                        ids.push_back(ep_src.ids[m]);
                        ptrs.push_back(ep_src.ptrs[m]);
                        lens.push_back(ep_src.lens[m]);
                    }
                    const uint32_t N = static_cast<uint32_t>(ids.size());
                    const size_t req_ws = FountainDecodePlan::required_workspace_bytes(K, ids.data(), N);
                    const size_t req_is =
                        FountainDecodePlan::required_init_scratch_bytes(K, ids.data(), N);
                    REQUIRE(req_ws > 0u && req_is > 0u);
                    ExactAlignedBuffer pm(req_ws);
                    ExactAlignedBuffer im(req_is);
                    Workspace pw = pm.workspace();
                    Workspace iw = im.workspace();
                    FountainDecodePlan p;
                    REQUIRE(p.init(K, ids.data(), N, pw, iw) == Status::Ok);
                    REQUIRE(p.active_tier() == Tier::Tier16);
                    REQUIRE(p.lost_source_count() == 90u);

                    ExactAlignedBuffer sm(p.stripe_scratch_bytes(S_p2, 4u));
                    Workspace sw = sm.workspace();
                    std::vector<uint8_t> out_p2(static_cast<size_t>(K) * S_p2, 0x5Au);
                    std::vector<uint8_t*> op_p2(K);
                    for (uint32_t i = 0u; i < K; ++i) op_p2[i] = out_p2.data() + i * S_p2;
                    REQUIRE(p.decode_stripe(K, S_p2, ptrs.data(), op_p2.data(), sw,
                                            pool4.parallel_for_fn(), lens.data()) == Status::Ok);
                    REQUIRE(sw.used() == 0u);
                    REQUIRE(std::memcmp(out_p2.data(), blk_p2.storage.data(),
                                        blk_p2.storage.size()) == 0);
                }
            }

            // Transactional rollback + P1-2 regression: failed re-init (including ws / init_scratch
            // aliasing live plan_ws, &plan, &ws, &init_scratch, duplicate, OOB, short ws) leaves
            // prior initialized plan & new ws untouched, while sub-allocating past live plan succeeds!
            {
                const uint32_t K = 16u;
                const size_t S = 64u;
                BlockData blk;
                blk.init(K, S, 0xD2750901ull);
                std::vector<uint32_t> sys = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
                std::vector<uint32_t> reps = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
                EncodedPackets pkts;
                encode_fast(blk, sys, reps, pkts);

                const size_t pws_sz =
                    FountainDecodePlan::required_workspace_bytes(K, pkts.ids.data(), K);
                const size_t isc_sz =
                    FountainDecodePlan::required_init_scratch_bytes(K, pkts.ids.data(), K);
                ExactAlignedBuffer pmem_a(pws_sz * 2u + 4096u);
                ExactAlignedBuffer imem(isc_sz);
                Workspace pws_a = pmem_a.workspace();
                Workspace isc = imem.workspace();
                struct alignas(64) PlanHolder {
                    FountainDecodePlan p;
                    uint8_t pad[64]{};
                } ph{};
                FountainDecodePlan& plan = ph.p;
                REQUIRE(plan.init(K, pkts.ids.data(), K, pws_a, isc) == Status::Ok);
                const size_t live_used = pws_a.used();
                REQUIRE(live_used > 0u);

                // Attempt failing re-inits:
                ExactAlignedBuffer pmem_b(64u);
                Workspace pws_b = pmem_b.workspace();
                REQUIRE(plan.init(K, pkts.ids.data(), K, pws_b, pws_b) == Status::InvalidArgument);
                // P1-2: fresh Workspace wrapper overlapping live plan's ws (either as ws or init_scratch)
                Workspace alias_live_ws = Workspace::from_external(pmem_a.ptr, live_used);
                REQUIRE(alias_live_ws.remaining() > 0u);
                REQUIRE(plan.init(K, pkts.ids.data(), K, alias_live_ws, isc) ==
                        Status::InvalidArgument);
                REQUIRE(alias_live_ws.used() == 0u && isc.used() == 0u);
                REQUIRE(plan.init(K, pkts.ids.data(), K, pws_b, alias_live_ws) ==
                        Status::InvalidArgument);
                REQUIRE(pws_b.used() == 0u && alias_live_ws.used() == 0u);
                // P1-2: ws / init_scratch overlapping &plan or Workspace descriptor itself
                Workspace alias_plan_obj = Workspace::from_external(&ph, sizeof(ph));
                REQUIRE(alias_plan_obj.remaining() >= 64u);
                REQUIRE(plan.init(K, pkts.ids.data(), K, alias_plan_obj, isc) ==
                        Status::InvalidArgument);
                REQUIRE(plan.init(K, pkts.ids.data(), K, pws_b, alias_plan_obj) ==
                        Status::InvalidArgument);
                struct alignas(64) SelfWsHolder {
                    Workspace w;
                    uint8_t pad[64]{};
                } self_holder{};
                self_holder.w = Workspace::from_external(&self_holder, sizeof(self_holder));
                REQUIRE(self_holder.w.remaining() >= 64u);
                REQUIRE(plan.init(K, pkts.ids.data(), K, self_holder.w, isc) ==
                        Status::InvalidArgument);
                REQUIRE(plan.init(K, pkts.ids.data(), K, pws_b, self_holder.w) ==
                        Status::InvalidArgument);
                // Duplicate, OOB (P2-6), and short ws
                uint32_t dup_ids[4] = {0u, 0u, 1u, 2u};
                REQUIRE(plan.init(4u, dup_ids, 4u, pws_b, isc) == Status::DuplicatePacket);
                REQUIRE(pws_b.used() == 0u && isc.used() == 0u);
                uint32_t oob_ids[3] = {0u, 1u, 0xFFFFFFFFu};
                REQUIRE(plan.init(3u, oob_ids, 3u, pws_b, isc) == Status::CapacityExceeded);
                REQUIRE(pws_b.used() == 0u && isc.used() == 0u);
                REQUIRE(plan.init(K, pkts.ids.data(), K, pws_b, isc) == Status::WorkspaceTooSmall);
                REQUIRE(pws_b.used() == 0u && isc.used() == 0u);

                // Plan MUST still hold original K=16 state and decode cleanly!
                REQUIRE(plan.initialized() && plan.source_count() == K);
                ExactAlignedBuffer smem(plan.stripe_scratch_bytes(S, 1u));
                Workspace sws = smem.workspace();
                std::vector<uint8_t> out(K * S, 0x5Au);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + i * S;
                REQUIRE(plan.decode_stripe(S, pkts.ptrs.data(), out_ptrs.data(), sws) == Status::Ok);
                REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);

                // Valid sub-allocation from un-rewound parent workspace `pws_a` strictly past
                // live plan MUST still succeed cleanly!
                REQUIRE(plan.init(K, pkts.ids.data(), K, pws_a, isc) == Status::Ok);
                REQUIRE(pws_a.used() > live_used);
                std::memset(out.data(), 0x5A, out.size());
                REQUIRE(plan.decode_stripe(S, pkts.ptrs.data(), out_ptrs.data(), sws) == Status::Ok);
                REQUIRE(std::memcmp(out.data(), blk.storage.data(), blk.storage.size()) == 0);
            }
        }

        // (3e) Error atomicity & complete aliasing matrix on decode_stripe()
        {
            const uint32_t K = 16u;
            const size_t S = 65u;
            BlockData blk;
            blk.init(K, S, 0xD2750A01ull);
            std::vector<uint32_t> sys = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
            // Include 1 ignored surplus repair (idx 500, Tier2) to verify ALL N slots are checked!
            std::vector<uint32_t> reps = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 500u};
            EncodedPackets pkts;
            encode_fast(blk, sys, reps, pkts);
            const uint32_t N = static_cast<uint32_t>(pkts.ids.size());

            const size_t pws_sz =
                FountainDecodePlan::required_workspace_bytes(K, pkts.ids.data(), N);
            const size_t isc_sz =
                FountainDecodePlan::required_init_scratch_bytes(K, pkts.ids.data(), N);
            ExactAlignedBuffer pmem(pws_sz);
            ExactAlignedBuffer imem(isc_sz);
            Workspace pws = pmem.workspace();
            Workspace isc = imem.workspace();
            struct alignas(64) PlanHolder3e {
                FountainDecodePlan p;
                uint8_t pad[64]{};
            } ph3e{};
            FountainDecodePlan& plan = ph3e.p;
            REQUIRE(plan.init(K, pkts.ids.data(), N, pws, isc) == Status::Ok);

            const size_t s_sz = plan.stripe_scratch_bytes(S, 1u);
            ExactAlignedBuffer smem(s_sz);
            Workspace sws = smem.workspace();

            std::vector<uint8_t> out(K * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + i * S;

            auto check_fail = [&](Status expected, uint32_t call_k, size_t call_s,
                                  const uint8_t* const* pptrs, uint8_t* const* optrs,
                                  Workspace& w, const size_t* plens, FountainDecodeStats* pst) {
                std::memset(out.data(), 0x5A, out.size());
                FountainDecodeStats local_st{};
                local_st.k = 0xCAFE1234u;
                FountainDecodeStats* const use_st = (pst != nullptr) ? pst : &local_st;
                const size_t mark_before = w.used();
                REQUIRE(plan.decode_stripe(call_k, call_s, pptrs, optrs, w, ParallelForFn{},
                                           plens, use_st) == expected);
                REQUIRE(w.used() == mark_before);
                if (pst == nullptr) {
                    REQUIRE(local_st.k == 0xCAFE1234u);
                }
                for (uint8_t b : out) REQUIRE(b == uint8_t{0x5Au});
            };

            // Mismatched K, null arrays, bad packet_bytes, null surplus packet_ptrs[N-1],
            // null lost out_src_ptrs[8], bad surplus packet_lens[N-1], short stripe_scratch
            check_fail(Status::InvalidArgument, K + 1u, S, pkts.ptrs.data(), out_ptrs.data(), sws,
                       pkts.lens.data(), nullptr);
            check_fail(Status::InvalidArgument, K, S, nullptr, out_ptrs.data(), sws,
                       pkts.lens.data(), nullptr);
            check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), nullptr, sws,
                       pkts.lens.data(), nullptr);
            check_fail(Status::InvalidSize, K, 0u, pkts.ptrs.data(), out_ptrs.data(), sws,
                       pkts.lens.data(), nullptr);
            {
                auto bad_p = pkts.ptrs;
                bad_p[N - 1u] = nullptr;  // surplus slot MUST be checked!
                check_fail(Status::InvalidArgument, K, S, bad_p.data(), out_ptrs.data(), sws,
                           pkts.lens.data(), nullptr);
            }
            {
                auto bad_l = pkts.lens;
                bad_l[N - 1u] = S;  // Tier2 surplus repair requires align_up(S,4) = 68!
                check_fail(Status::InvalidSize, K, S, pkts.ptrs.data(), out_ptrs.data(), sws,
                           bad_l.data(), nullptr);
            }
            {
                auto bad_o = out_ptrs;
                bad_o[8u] = nullptr;  // lost source MUST be non-null!
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), bad_o.data(), sws,
                           pkts.lens.data(), nullptr);
            }
            {
                ExactAlignedBuffer tiny(64u);
                Workspace tws = tiny.workspace();
                check_fail(Status::WorkspaceTooSmall, K, S, pkts.ptrs.data(), out_ptrs.data(), tws,
                           pkts.lens.data(), nullptr);
            }
            // Aliasing violations:
            //   - stripe_scratch aliases plan_ws / &plan / &stripe_scratch (P1-3!)
            {
                Workspace alias_p = Workspace::from_external(pmem.ptr, pws_sz);
                REQUIRE(alias_p.remaining() > 0u);
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(),
                           alias_p, pkts.lens.data(), nullptr);
                Workspace alias_obj = Workspace::from_external(&ph3e, sizeof(ph3e));
                REQUIRE(alias_obj.remaining() >= 64u);
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(),
                           alias_obj, pkts.lens.data(), nullptr);
                struct alignas(64) SelfWsHolder3e {
                    Workspace w;
                    uint8_t pad[64]{};
                } self3e{};
                self3e.w = Workspace::from_external(&self3e, sizeof(self3e));
                REQUIRE(self3e.w.remaining() >= 64u);
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(),
                           self3e.w, pkts.lens.data(), nullptr);
            }
            //   - out_stats aliases plan_ws / &plan / &sws / stripe_scratch / out_src_ptrs[0] / packet_ptrs[0]
            check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(), sws,
                       pkts.lens.data(), reinterpret_cast<FountainDecodeStats*>(pmem.ptr));
            check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(), sws,
                       pkts.lens.data(), reinterpret_cast<FountainDecodeStats*>(&plan));
            check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(), sws,
                       pkts.lens.data(), reinterpret_cast<FountainDecodeStats*>(&sws));
            check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(), sws,
                       pkts.lens.data(), reinterpret_cast<FountainDecodeStats*>(smem.ptr));
            check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(), sws,
                       pkts.lens.data(), reinterpret_cast<FountainDecodeStats*>(out_ptrs[0]));
            {
                const std::vector<uint8_t> snap0 = pkts.bufs[0u];
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), out_ptrs.data(), sws,
                           pkts.lens.data(),
                           reinterpret_cast<FountainDecodeStats*>(pkts.bufs[0u].data()));
                REQUIRE(pkts.bufs[0u] == snap0);
            }
            //   - out_src_ptrs[m] aliases &plan or &sws (P1-3!)
            {
                auto bad_o = out_ptrs;
                bad_o[0u] = reinterpret_cast<uint8_t*>(&plan);
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), bad_o.data(), sws,
                           pkts.lens.data(), nullptr);
                bad_o[0u] = reinterpret_cast<uint8_t*>(&sws);
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), bad_o.data(), sws,
                           pkts.lens.data(), nullptr);
            }
            //   - stripe_scratch aliases input payload packet_ptrs[0] (#1905 P2!)
            {
                auto bad_p = pkts.ptrs;
                bad_p[0] = static_cast<const uint8_t*>(smem.ptr);
                check_fail(Status::InvalidArgument, K, S, bad_p.data(), out_ptrs.data(), sws,
                           pkts.lens.data(), nullptr);
            }
            //   - pairwise overlapping out_src_ptrs
            {
                auto bad_o = out_ptrs;
                bad_o[9u] = out_ptrs[8u] + 1u;
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), bad_o.data(), sws,
                           pkts.lens.data(), nullptr);
            }
            //   - repair overlapping out_src_ptrs[0] (snapshot redirected target pkts.bufs[8]!)
            {
                const std::vector<uint8_t> snap8 = pkts.bufs[8u];
                auto bad_o = out_ptrs;
                bad_o[0u] = pkts.bufs[8u].data();
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), bad_o.data(), sws,
                           pkts.lens.data(), nullptr);
                REQUIRE(pkts.bufs[8u] == snap8);
            }
            //   - surviving input overlapping lost out_src_ptrs[8] (snapshot redirected pkts.bufs[0]!)
            {
                const std::vector<uint8_t> snap0 = pkts.bufs[0u];
                auto bad_o = out_ptrs;
                bad_o[8u] = pkts.bufs[0u].data();
                check_fail(Status::InvalidArgument, K, S, pkts.ptrs.data(), bad_o.data(), sws,
                           pkts.lens.data(), nullptr);
                REQUIRE(pkts.bufs[0u] == snap0);
            }
        }

        // (3f) Cross-ISA 7-ISA Parity (init once -> decode_stripe under EVERY host ISA!) AND
        //      8-Thread Concurrent `decode_stripe() const` TSan Stress on ONE shared immutable plan!
        {
            struct ParPlanCase {
                uint32_t K;
                size_t S;
                bool scattered;
                uint32_t loss_pct;
            };
            const ParPlanCase pcases[] = {
                {256u, 1409u, false, 3u},   // RegimeA_Direct (e0=7)
                {1024u, 1408u, false, 50u}, // RegimeB_Dense
                {700u, 1409u, true, 99u},   // RaggedDyadic (F1-A1)
                {1024u, 1409u, true, 99u},  // Midpoint2Way (F1-A2)
            };
            for (const ParPlanCase& pc : pcases) {
                std::vector<uint32_t> sys, reps;
                if (pc.scattered) {
                    make_scattered_pattern(pc.K, pc.loss_pct, true, sys, reps);
                } else {
                    const uint32_t e0 = std::max<uint32_t>(
                        1u, static_cast<uint32_t>((static_cast<uint64_t>(pc.K) * pc.loss_pct) /
                                                  100u));
                    for (uint32_t m = e0; m < pc.K; ++m) sys.push_back(m);
                    for (uint32_t j = 0u; j < e0; ++j) reps.push_back(j);
                }

                // Pre-generate 8 independent stripes sharing the exact same packet_ids loss mask!
                constexpr uint32_t kNumStripes = 8u;
                std::vector<BlockData> blks(kNumStripes);
                std::vector<EncodedPackets> spkts(kNumStripes);
                for (uint32_t st = 0u; st < kNumStripes; ++st) {
                    blks[st].init(pc.K, pc.S,
                                  0xD275C000ull ^ (uint64_t(pc.K) * 97u + st * 9973u));
                    encode_fast(blks[st], sys, reps, spkts[st]);
                }

                const uint32_t N = static_cast<uint32_t>(spkts[0].ids.size());
                const size_t pws_sz =
                    FountainDecodePlan::required_workspace_bytes(pc.K, spkts[0].ids.data(), N);
                const size_t isc_sz = FountainDecodePlan::required_init_scratch_bytes(
                    pc.K, spkts[0].ids.data(), N, FountainConfig{}, 4u);
                ExactAlignedBuffer pmem(pws_sz);
                ExactAlignedBuffer imem(isc_sz);
                Workspace pws = pmem.workspace();
                Workspace isc = imem.workspace();
                FountainDecodePlan plan;
                REQUIRE(plan.init(pc.K, spkts[0].ids.data(), N, pws, isc,
                                  pool4.parallel_for_fn()) == Status::Ok);
                REQUIRE(isc.used() == 0u);

                // Cross-ISA check: decode stripe 0 with this SAME plan under EVERY host ISA!
                const size_t scr1 = plan.stripe_scratch_bytes(pc.S, 1u);
                ExactAlignedBuffer isamem(scr1);
                std::vector<uint8_t> out0(blks[0].storage.size(), 0x5Au);
                std::vector<uint8_t*> out0_ptrs(pc.K);
                for (uint32_t i = 0u; i < pc.K; ++i) out0_ptrs[i] = out0.data() + i * pc.S;
                uint32_t tested = 0u;
                for (IsaLevel isa : all_isas) {
                    if (!serval::isa_supported(isa)) continue;
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ++tested;
                    Workspace ws0 = isamem.workspace();
                    std::memset(out0.data(), 0x5A, out0.size());
                    REQUIRE(plan.decode_stripe(pc.S, spkts[0].ptrs.data(), out0_ptrs.data(), ws0,
                                               ParallelForFn{}, spkts[0].lens.data()) ==
                            Status::Ok);
                    REQUIRE(ws0.used() == 0u);
                    REQUIRE(std::memcmp(out0.data(), blks[0].storage.data(),
                                        blks[0].storage.size()) == 0);
                }
                REQUIRE(tested == expected_host_isas);

                // 8-thread lock-free concurrent decode_stripe() on ONE shared `const` plan!
                const FountainDecodePlan& cplan = plan;
                std::vector<std::thread> threads;
                threads.reserve(kNumStripes);
                for (uint32_t t = 0u; t < kNumStripes; ++t) {
                    threads.emplace_back([&, t]() {
                        ExactAlignedBuffer tmem(scr1);
                        Workspace tws = tmem.workspace();
                        std::vector<uint8_t> tout(blks[t].storage.size(), 0x5Au);
                        std::vector<uint8_t*> tptrs(pc.K);
                        for (uint32_t i = 0u; i < pc.K; ++i) tptrs[i] = tout.data() + i * pc.S;
                        for (int iter = 0; iter < 2; ++iter) {
                            std::memset(tout.data(), static_cast<int>(0x5Au ^ iter), tout.size());
                            FountainDecodeStats tst{};
                            REQUIRE(cplan.decode_stripe(pc.K, pc.S, spkts[t].ptrs.data(),
                                                        tptrs.data(), tws, ParallelForFn{},
                                                        spkts[t].lens.data(), &tst) == Status::Ok);
                            REQUIRE(tws.used() == 0u);
                            REQUIRE(tst.k == pc.K);
                            REQUIRE(std::memcmp(tout.data(), blks[t].storage.data(),
                                                blks[t].storage.size()) == 0);
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
        }
    }
}

}  // namespace

int main() {
    test_workspace_ram_reduction();
    test_c2_tiled_exactness();
    test_c2_isa_parity();
    test_2block_residual_tight_workspace();
    test_all_regimes_exact_workspace();
    test_stateful_k_slot_pool_and_logical_retention();
    test_borrowed_survivor_overlap_preflight();
    test_midpoint_root_bypass_and_64b_strips();
    test_decode_block_sublinear_ram_proof();
    test_r2u4_l3_tile_and_4b_fusion_parity();
    test_r2u8_choose_regime_cost_model_sync();
    test_wave_b3d_decode_block_stateless();
    test_wave_c2_m1_pgo2_pgo3();
    test_wave_c25_track_w2();
    test_wave_c4_track_3a();
    test_wave_c45_disjoint_decode_block_workspace();
    test_wave_c45_pass2_closure();
    test_wave_d_track_d2();

    std::printf("ALL PASSED: test_fountain_decoder_ram (%llu checks)\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
