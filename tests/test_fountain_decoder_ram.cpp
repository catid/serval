// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Standalone Regression Suite for Mode 1 FountainDecoder 256 B Column-Tiled C2 RAM Reduction:
//   1. Exact FountainDecoder::required_workspace_bytes reductions (-49% at K=16384, S=65536;
//      -24 MiB at K=16384, S=1408), monotonicity across max_threads, explicit residual peak
//      accounting, and K=9, S=2^58 size_t-overflow guard preservation across all max_threads.
//   2. Step 3 (C2) multi-tile bit-exactness across all 3 tiers (GF8/GF16/GF32), pure C2
//      (num_sys > 0 and 100%-loss fuse_pure_c2) and Hybrid B+C2, tile-boundary packet sizes
//      S in {1, 3, 13, 255, 256, 257, 513, 1024, 1025, 1408, 2048, 2049, 4097, 8192, 65536},
//      exact 1T and multi-T workspaces, staged add_packet()+decode() and borrowed decode_block(),
//      and serial + multi-threaded ThreadPool execution (including 1T-sized ws + 4T/8T pool).
//   3. Differential ISA parity for multi-tile C2 (S > 1024) across every host-supported ISA.
//   4. Explicit 2-block RegimeA_Residual peak-workspace verification under exact 0-slack
//      required_workspace_bytes (both kAutoThreshold and large explicit cutoffs up to K-1,
//      num_sys > 0 and num_sys == 0, odd and aligned S, 1T and 4T, all 3 tiers).
//   5. All-regime exact-workspace sweep across K = 1..16384 and S = 1..65536 (zero WorkspaceTooSmall).

#include "cheetah_rateless.hpp"
#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/fountain.hpp"
#include "cheetah_rateless/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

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

    std::printf("[1/5] Workspace RAM reduction, monotonicity & overflow guards...\n");

    const FountainConfig def_cfg{};

    // K=16384, S=65536: untiled baseline was 8,638,556,864 B (8.045 GiB) -> tiled 1T is ~4.108 GiB (-49%).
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
        REQUIRE(w_16k_64k_1t > 4000000000ull);
        REQUIRE(w_16k_64k_1t < 4450000000ull);
        REQUIRE(kOldUntiled16k64k - w_16k_64k_1t >= 4200000000ull);  // >= 3.91 GiB saved!
        REQUIRE(w_16k_64k_4t < 4650000000ull);
        REQUIRE(w_16k_64k_1t < w_16k_64k_4t);
        REQUIRE(w_16k_64k_4t < w_16k_64k_8t);
        REQUIRE(w_16k_64k_8t < w_16k_64k_16t);
        REQUIRE(w_16k_64k_16t < w_16k_64k_64t);
        REQUIRE(w_16k_64k_64t <= w_16k_64k_128t);
    }
#else
    REQUIRE(FountainDecoder::required_workspace_bytes(16384u, 65536u, def_cfg, 1u) == 0u);
#endif

    // Regression W1-M1D-P1-1: K=8193, S=65024, 4T fits cleanly in < 3.6 GiB (representable on 32-bit too!).
    {
        const size_t w_8193_1t = FountainDecoder::required_workspace_bytes(8193u, 65024u, def_cfg, 1u);
        const size_t w_8193_4t = FountainDecoder::required_workspace_bytes(8193u, 65024u, def_cfg, 4u);
        REQUIRE(w_8193_1t > 3200000000u);
        REQUIRE(w_8193_1t < 3350000000u);
        REQUIRE(w_8193_4t > w_8193_1t);
        REQUIRE(w_8193_4t < 3550000000u);
    }

    // Regression W1-M1D-P1-2: unreachable 2-block RegimeA_Residual (K=2 or K<=8 under default config)
    // must charge 0 delta-slab bytes (matching residual_fastpath_max_erasures=0 identically, and
    // succeeding on 32-bit for K=2, S=500,000,000!).
    {
        FountainConfig cfg_res_zero{};
        cfg_res_zero.residual_fastpath_max_erasures = 0u;
        const size_t w_k2_big_def =
            FountainDecoder::required_workspace_bytes(2u, 500000000u, def_cfg, 1u);
        const size_t w_k2_big_off =
            FountainDecoder::required_workspace_bytes(2u, 500000000u, cfg_res_zero, 1u);
        REQUIRE(w_k2_big_def > 0u);
        REQUIRE(w_k2_big_def == w_k2_big_off);

        for (uint32_t k_unreach : {1u, 2u, 3u, 7u, 8u, 9u}) {
            REQUIRE(FountainDecoder::required_workspace_bytes(k_unreach, 65536u, def_cfg, 1u) ==
                    FountainDecoder::required_workspace_bytes(k_unreach, 65536u, cfg_res_zero, 1u));
        }
        // Once K=10 (e0=9 > tau_direct=8, num_sys=1, 2 blocks reachable), delta_slab IS charged!
        REQUIRE(FountainDecoder::required_workspace_bytes(10u, 65536u, def_cfg, 1u) >
                FountainDecoder::required_workspace_bytes(10u, 65536u, cfg_res_zero, 1u));
    }

    // Regression W1-M1D-P1-3: required_workspace_bytes must be monotonically non-decreasing in
    // max_threads even when cache-line slab division changes max_slab_width (e.g. K=128, S=3840,
    // min_slab=128: 4T vs 5T; and K=16, S=1280, min_slab=64: 4T vs 5T).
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
    }

    // K=16384, S=1408: untiled was 224,783,040 B -> tiled is ~199.6 MB (-24 MiB).
    const size_t w_16k_1408 = FountainDecoder::required_workspace_bytes(16384u, 1408u, def_cfg, 1u);
    REQUIRE(w_16k_1408 > 190000000u);
    REQUIRE(w_16k_1408 < 205000000u);

    // K=4096, S=65536: untiled was 2,159,835,840 B -> tiled is ~1.103 GB (-49%).
    const size_t w_4k_64k = FountainDecoder::required_workspace_bytes(4096u, 65536u, def_cfg, 1u);
    REQUIRE(w_4k_64k > 1000000000u);
    REQUIRE(w_4k_64k < 1150000000u);

    // K=1024, S=65536: untiled was 540,401,344 B -> tiled is ~278.8 MB (-48.4%).
    const size_t w_1k_64k = FountainDecoder::required_workspace_bytes(1024u, 65536u, def_cfg, 1u);
    REQUIRE(w_1k_64k > 250000000u);
    REQUIRE(w_1k_64k < 290000000u);

    // K=1024, S=1408: untiled was 14,540,480 B -> tiled is ~12.97 MB (-1.5 MiB).
    const size_t w_1k_1408 = FountainDecoder::required_workspace_bytes(1024u, 1408u, def_cfg, 1u);
    REQUIRE(w_1k_1408 > 12000000u);
    REQUIRE(w_1k_1408 < 13500000u);

    // K=256, S=65536 and K=64, S=65536: both save > 43% while preserving explicit 2-block residual peak!
    const size_t w_256_64k = FountainDecoder::required_workspace_bytes(256u, 65536u, def_cfg, 1u);
    const size_t w_64_64k = FountainDecoder::required_workspace_bytes(64u, 65536u, def_cfg, 1u);
    REQUIRE(w_256_64k < 75000000u);
    REQUIRE(w_64_64k < 20000000u);

    // Explicit 2-block RegimeA_Residual peak budget scales with explicit residual_fastpath_max_erasures.
    FountainConfig cfg_res_off{};
    cfg_res_off.residual_fastpath_max_erasures = 0u;
    FountainConfig cfg_res_big{};
    cfg_res_big.direct_cauchy_max_erasures = 0u;
    cfg_res_big.residual_fastpath_max_erasures = 512u;
    const size_t w_1k_off = FountainDecoder::required_workspace_bytes(1024u, 65536u, cfg_res_off, 1u);
    const size_t w_1k_big = FountainDecoder::required_workspace_bytes(1024u, 65536u, cfg_res_big, 1u);
    REQUIRE(w_1k_off < w_1k_64k);
    REQUIRE(w_1k_big > w_1k_64k + 20u * 1024u * 1024u);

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
}

void test_c2_tiled_exactness() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::ThreadPool;

    std::printf("[2/5] Step 3 (C2) multi-tile bit-exactness across tiers, S boundaries & threads...\n");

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

        // 100% loss (num_sys == 0 -> fuse_pure_c2 == true) on key boundary sizes.
        if (s == 1u || s == 1025u || s == 1408u || s == 4097u || s == 65536u) {
            std::vector<uint32_t> sys;
            std::vector<uint32_t> reps;
            for (uint32_t j = 0u; j < 128u; ++j) {
                reps.push_back(128u + j * 131u);  // 1-per-block in GF16
            }
            EncodedPackets pkts;
            encode_selected_packets(blk, sys, reps, pkts);
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 1u, false, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 128u);
            verify_decode_exact_ws(blk, pkts, cfg_pure_c2, 4u, true, pool4.parallel_for_fn(),
                                   FountainDecodeRegime::RegimeC_Sparse, true, 128u);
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

    std::printf("[3/5] Differential ISA parity for multi-tile C2 (S > 1024)...\n");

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

        uint32_t tested_isas = 0u;
        for (IsaLevel isa : all_isas) {
            if (!serval::isa_supported(isa)) {
                continue;
            }
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            ++tested_isas;

            verify_decode_exact_ws(b8, p8, cfg_c2, 1u, false, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 40u);
            verify_decode_exact_ws(b16, p16, cfg_c2, 1u, true, {},
                                   FountainDecodeRegime::RegimeC_Sparse, true, 48u);
            verify_decode_exact_ws(b32, p32, cfg_hyb, 1u, false, {},
                                   FountainDecodeRegime::RegimeBC_Hybrid, true, 36u);
        }
        REQUIRE(tested_isas >= 1u);
    }
}

void test_2block_residual_tight_workspace() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::ThreadPool;

    std::printf("[4/5] Explicit 2-block RegimeA_Residual tight-workspace stress...\n");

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
}

void test_all_regimes_exact_workspace() {
    using serval::FountainConfig;
    using serval::FountainDecodeRegime;
    using serval::ThreadPool;

    std::printf("[5/5] All-regime exact-workspace sweep (K=1..16384, S=1..65536)...\n");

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

}  // namespace

int main() {
    test_workspace_ram_reduction();
    test_c2_tiled_exactness();
    test_c2_isa_parity();
    test_2block_residual_tight_workspace();
    test_all_regimes_exact_workspace();

    std::printf("ALL PASSED: test_fountain_decoder_ram (%llu checks)\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
