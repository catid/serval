// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive verification suite for Mode 2 Causal Sliding-Window Streaming:
//   1. Theorem 2.1 Bit-Exact Oracle Test (StreamEncoder vs brute-force Cauchy
//      XOR_{j=win_start}^{win_end-1} D[j] / (x_r ^ y(j)) across W in
//      {16, 64, 256, 1024, 4096}, odd S in {1, 3, 17, 1408}, GF16 & GF32,
//      Flat256 & DyadicRamp, and seq = 32768 rollover).
//   2. Astra-6.2 Exact Rank-2 Singular Staircase Counterexample (#16):
//      sources (0,1,2), repairs (128, 132, 160) on {0,1}, {0,1,2}, {1,2} ->
//      graceful singular hold without crash/corruption -> repair 185 on {1,2}
//      -> exact causal recovery of (0,1,2) in BOTH GF16 and GF32.
//   3. Adversarial Loss Patterns:
//      - Contiguous bursts E in {1, 8, 32, 64, 128, 256, 512, 1024}
//        (exercising both E <= 64 and E > 64 poly_trees Cauchy inverse!)
//      - Periodic drops (single & pair drops across Stage 1/2/3a/3b)
//      - Random staggered multi-burst staircases explicitly asserting
//        mid-burst early causal emission + Stage 1 & Stage 2 chunk hits
//      - Long stream seq = 0..70,000 crossing 32,768 rollover TWICE with
//        strictly bounded O(W * S) memory and zero hot-path heap allocations
//      - Differential ISA parity (Scalar == AVX2 == AVX2+GFNI) + ThreadPool
//      - Error handling, duplicates, stale repairs, external Workspace, FIFO.

#include "cheetah_rateless.hpp"
#include "poly/poly_trees.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
# include <sys/mman.h>
# include <unistd.h>
#endif

#ifndef CHEETAH_STREAM_DECODER_TEST_DIAG
# error "test_stream.cpp must be compiled with CHEETAH_STREAM_DECODER_TEST_DIAG=1"
#endif

namespace serval::detail {
void stream_decoder_diag_set_enabled(bool enabled) noexcept;
void stream_decoder_diag_reset() noexcept;
uint64_t stream_decoder_diag_get(uint32_t id) noexcept;
}  // namespace serval::detail

namespace {

using namespace serval;

constexpr uint32_t kDiagLeafIfftHits = 0u;
constexpr uint32_t kDiagLeafIfftTransforms = 1u;
constexpr uint32_t kDiagChunkCacheRefreshes = 2u;
constexpr uint32_t kDiagPureMdsBypasses = 3u;
constexpr uint32_t kDiagFastASolves = 4u;
constexpr uint32_t kDiagDirectDenseSolves = 5u;
constexpr uint32_t kDiagFastASingleXTile = 6u;
constexpr uint32_t kDiagFastAMultiXTile = 7u;
constexpr uint32_t kDiagFastACachedTiles = 8u;
constexpr uint32_t kDiagFastAUncachedTiles = 9u;
constexpr uint32_t kDiagFastAPartialBigWeights = 10u;
constexpr uint32_t kDiagLazyEvTxAlloc = 11u;
constexpr uint32_t kDiagRrefMultiTileRhs = 12u;
constexpr uint32_t kDiagRrefClampedLo = 13u;
constexpr uint32_t kDiagMultiBatchCancelFull = 14u;
constexpr uint32_t kDiagSuperRowFold = 15u;
constexpr uint32_t kDiagPerRowFold = 16u;
constexpr uint32_t kDiagChunkFoldParallel = 17u;
constexpr uint32_t kDiagTwoWindowHankelSolves = 18u;
constexpr uint32_t kDiagTwoWindowHankelSingular = 19u;
constexpr uint32_t kDiagTwoWindowHankelVerifyFail = 20u;
constexpr uint32_t kDiagPrrefHits = 21u;
constexpr uint32_t kDiagPrrefRebuilds = 22u;
constexpr uint32_t kDiagS1CacheHits = 23u;
constexpr uint32_t kDiagMultiAnchorFolds = 24u;
constexpr uint32_t kDiagS1ExpiredCacheHits = 25u;
constexpr uint32_t kDiagPrrefPostPreflightReject = 26u;
constexpr uint32_t kDiagVerifyOuterEqChecked = 27u;
constexpr uint32_t kDiagVerifyOuterEqReject = 28u;
constexpr uint32_t kDiagSuperRowTailChecked = 29u;
constexpr uint32_t kDiagSuperRowTailNonZero = 30u;
constexpr uint32_t kDiagCorePeels = 31u;
constexpr uint32_t kDiagCertifiedRetireSkip = 32u;
constexpr uint32_t kDiagDirectLeafProjections = 33u;
constexpr uint32_t kDiagNextS1Promoted = 34u;
constexpr uint32_t kDiagLeftComplementFold = 35u;
constexpr uint32_t kDiagLeafRawReversions = 36u;
constexpr uint32_t kDiagTinyDirectCauchy = 37u;
constexpr uint32_t kDiagColdSingletonDirect = 38u;
constexpr uint32_t kDiagGlobalQFoldEvals = 39u;
constexpr uint32_t kDiagAdaptiveVbSolves = 40u;
constexpr uint32_t kDiagSharedCosetDeriv = 41u;
constexpr uint32_t kDiagS4TreeSolves = 42u;
constexpr uint32_t kDiagV8V7FactoredSolves = 43u;

struct CountingDispatch {
    ParallelForFn inner{};
    std::atomic<uint64_t> multi_part_calls{0u};

    static void dispatch(void* ctx,
                         size_t begin,
                         size_t end,
                         ParallelRangeFn task,
                         void* task_ctx) noexcept {
        auto* self = static_cast<CountingDispatch*>(ctx);
        if (end > begin && (end - begin) >= 2u) {
            self->multi_part_calls.fetch_add(1u, std::memory_order_relaxed);
        }
        self->inner.dispatch(self->inner.user_ctx, begin, end, task, task_ctx);
    }

    ParallelForFn fn(uint32_t num_threads) noexcept {
        return ParallelForFn{&CountingDispatch::dispatch, this, num_threads};
    }

    void reset() noexcept {
        multi_part_calls.store(0u, std::memory_order_relaxed);
    }

    uint64_t count() const noexcept {
        return multi_part_calls.load(std::memory_order_relaxed);
    }
};

struct ScopedDecoderDiag {
    ScopedDecoderDiag() noexcept {
        detail::stream_decoder_diag_reset();
        detail::stream_decoder_diag_set_enabled(true);
    }
    ~ScopedDecoderDiag() noexcept {
        detail::stream_decoder_diag_set_enabled(false);
        detail::stream_decoder_diag_reset();
    }
    ScopedDecoderDiag(const ScopedDecoderDiag&) = delete;
    ScopedDecoderDiag& operator=(const ScopedDecoderDiag&) = delete;
};

#if defined(__unix__) || defined(__APPLE__)
struct GuardedPageRegion {
    uint8_t* raw = nullptr;
    size_t map_len = 0u;
    size_t page_sz = 0u;
    uint8_t* rw_lo = nullptr;
    uint8_t* rw_hi = nullptr;

    explicit GuardedPageRegion(size_t min_rw_bytes) noexcept {
        page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t rw_pages = (min_rw_bytes + page_sz - 1u) / page_sz;
        const size_t total_pages = (rw_pages == 0u ? 1u : rw_pages) + 2u;
        map_len = total_pages * page_sz;
        void* p = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::fprintf(stderr, "FAIL: mmap(%zu) failed\n", map_len);
            std::abort();
        }
        raw = static_cast<uint8_t*>(p);
        if (mprotect(raw, page_sz, PROT_NONE) != 0 ||
            mprotect(raw + (total_pages - 1u) * page_sz, page_sz, PROT_NONE) != 0) {
            std::fprintf(stderr, "FAIL: mprotect(PROT_NONE) failed\n");
            std::abort();
        }
        rw_lo = raw + page_sz;
        rw_hi = raw + (total_pages - 1u) * page_sz;
    }
    ~GuardedPageRegion() noexcept {
        if (raw != nullptr) {
            (void)munmap(raw, map_len);
        }
    }
    GuardedPageRegion(const GuardedPageRegion&) = delete;
    GuardedPageRegion& operator=(const GuardedPageRegion&) = delete;

    uint8_t* right_aligned(size_t nbytes) const noexcept { return rw_hi - nbytes; }
};
#endif

std::atomic<uint64_t> g_checks{0u};

#define REQUIRE(cond)                                                                       \
    do {                                                                                    \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                  \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);          \
            std::abort();                                                                   \
        }                                                                                   \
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
    uint32_t next_u32() noexcept { return static_cast<uint32_t>(next()); }
};

void fill_packet(uint64_t seq, uint64_t stream_salt, uint8_t* out, size_t S) {
    SplitMix64 rng(stream_salt ^ (seq * 0xD6E8FEB86659FD93ull + 0xA5A5A5A5A5A5A5A5ull));
    size_t i = 0u;
    while (i + 8u <= S) {
        const uint64_t v = rng.next();
        std::memcpy(out + i, &v, 8u);
        i += 8u;
    }
    if (i < S) {
        const uint64_t v = rng.next();
        std::memcpy(out + i, &v, S - i);
    }
}

// Brute-force exact Cauchy oracle:
//   R(x_r) = XOR_{seq = win_start}^{win_end - 1} D[seq] / (x_r ^ y(seq))
void compute_oracle_repair(const RepairHeader& hdr,
                           size_t S,
                           StreamParityField field,
                           uint64_t stream_salt,
                           std::vector<uint8_t>& out_wire) {
    const size_t l_bytes = stream_plane_bytes(S, field);
    const size_t wire_bytes = stream_repair_wire_bytes(S, field);
    out_wire.assign(wire_bytes, 0u);

    std::vector<uint8_t> pkt(S);
    if (field == StreamParityField::GF16) {
        const uint16_t x_r = omega16(static_cast<uint16_t>(hdr.repair_coord));
        for (uint64_t seq = hdr.win_start; seq < hdr.win_end_exclusive; ++seq) {
            fill_packet(seq, stream_salt, pkt.data(), S);
            const uint16_t y_j = stream_source_elem_gf16(seq);
            const uint16_t inv_d = gf16_inv(static_cast<uint16_t>(x_r ^ y_j));
            for (size_t k = 0u; k < l_bytes; ++k) {
                const uint8_t b0 = (k < S) ? pkt[k] : uint8_t{0u};
                const uint8_t b1 = (l_bytes + k < S) ? pkt[l_bytes + k] : uint8_t{0u};
                const uint16_t val = gf16_pack(b0, b1);
                const uint16_t prod = gf16_mul(val, inv_d);
                out_wire[k] ^= gf16_lo(prod);
                out_wire[l_bytes + k] ^= gf16_hi(prod);
            }
        }
    } else {
        const uint32_t x_r = omega32(hdr.repair_coord);
        for (uint64_t seq = hdr.win_start; seq < hdr.win_end_exclusive; ++seq) {
            fill_packet(seq, stream_salt, pkt.data(), S);
            const uint32_t y_j = stream_source_elem_gf32(seq);
            const uint32_t inv_d = gf32_inv(x_r ^ y_j);
            for (size_t k = 0u; k < l_bytes; ++k) {
                const uint8_t b0 = (k < S) ? pkt[k] : uint8_t{0u};
                const uint8_t b1 = (l_bytes + k < S) ? pkt[l_bytes + k] : uint8_t{0u};
                const uint8_t b2 = (2u * l_bytes + k < S) ? pkt[2u * l_bytes + k] : uint8_t{0u};
                const uint8_t b3 = (3u * l_bytes + k < S) ? pkt[3u * l_bytes + k] : uint8_t{0u};
                const uint32_t val = gf32_pack4(b0, b1, b2, b3);
                const uint32_t prod = gf32_mul(val, inv_d);
                out_wire[k] ^= gf32_byte(prod, 0u);
                out_wire[l_bytes + k] ^= gf32_byte(prod, 1u);
                out_wire[2u * l_bytes + k] ^= gf32_byte(prod, 2u);
                out_wire[3u * l_bytes + k] ^= gf32_byte(prod, 3u);
            }
        }
    }
}

struct RecoveryRecorder {
    uint64_t salt = 0u;
    size_t S = 0u;
    std::vector<uint64_t> seqs;
    std::vector<uint8_t> tmp;

    static void callback(void* ctx, uint64_t seq, const uint8_t* data, size_t nbytes) noexcept {
        auto* self = static_cast<RecoveryRecorder*>(ctx);
        REQUIRE(nbytes == self->S);
        self->tmp.resize(nbytes);
        fill_packet(seq, self->salt, self->tmp.data(), nbytes);
        REQUIRE(std::memcmp(data, self->tmp.data(), nbytes) == 0);
        self->seqs.push_back(seq);
    }
};

// ============================================================================
// Test 1: Theorem 2.1 Bit-Exact Oracle Test (Encoder vs Brute-Force Cauchy)
//   Covers W in {16, 64, 256, 1024, 4096}, odd S in {1, 3, 17, 1408},
//   both GF16 and GF32, both Flat256 and DyadicRamp, and seq=32768 rollover!
// ============================================================================
void test_theorem21_oracle() {
    std::printf("[Test 1] Theorem 2.1 Bit-Exact Oracle (W=16..4096, odd S, GF16/GF32, Flat/Dyadic, 32768 rollover)...\n");

    const uint32_t windows[] = {16u, 64u, 256u, 1024u, 4096u};
    const size_t sizes[] = {1u, 3u, 17u, 1408u};
    const StreamParityField fields[] = {StreamParityField::GF16, StreamParityField::GF32};
    const StreamChunkSchedule scheds[] = {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp};

    for (StreamParityField field : fields) {
        for (StreamChunkSchedule sched : scheds) {
            for (uint32_t W : windows) {
                for (size_t S : sizes) {
                    // For W=4096 & S=1408, keep total oracle check count crisp while still
                    // hitting partial window, full sliding window, and 32768 rollover!
                    StreamConfig cfg{};
                    cfg.window_size = W;
                    cfg.packet_bytes = S;
                    cfg.parity_field = field;
                    cfg.chunk_schedule = sched;
                    cfg.key_seed = static_cast<uint32_t>(W * 131u + S * 17u + static_cast<uint32_t>(field));

                    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace scratch(StreamEncoder::required_scratch_bytes(cfg));
                    StreamEncoder enc;
                    REQUIRE(is_ok(enc.reset(cfg, enc_ws)));

                    const uint64_t salt = 0x1111222233334444ull ^ (W * 97ull) ^ (S * 31ull);
                    // Start near seq = 32768 rollover so every single config tests rollover!
                    const uint64_t start_seq =
                        (W >= 1024u) ? (32768u - W - 37u) : (32768u - W - 19u);
                    const uint64_t total_pkts =
                        (W == 4096u) ? (W + 300u) : (W + 300u);

                    std::vector<uint8_t> pkt(S);
                    std::vector<uint8_t> rep_wire(enc.repair_wire_bytes());
                    std::vector<uint8_t> oracle_wire;

                    // Pick strategic emission checkpoints: early (<16), mid-chunk, aligned chunk,
                    // straddling 32768 rollover, and post-rollover sliding window!
                    const uint64_t check_offsets[] = {
                        0u, 1u, 14u, 15u, 16u, 31u, 63u,
                        W / 2u, W - 1u, W, W + 15u,
                        (32768u - start_seq) - 1u,
                        (32768u - start_seq),
                        (32768u - start_seq) + 17u,
                        total_pkts - 1u
                    };

                    const uint64_t enc_allocs_before = enc_ws.heap_allocations();
                    const uint64_t scr_allocs_before = scratch.heap_allocations();

                    for (uint64_t idx = 0u; idx < total_pkts; ++idx) {
                        const uint64_t seq = start_seq + idx;
                        fill_packet(seq, salt, pkt.data(), S);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));

                        bool do_check = false;
                        for (uint64_t off : check_offsets) {
                            if (idx == off) {
                                do_check = true;
                                break;
                            }
                        }
                        if (do_check) {
                            // Emit 2 repairs at each checkpoint (and 3 across coset boundary when idx == total_pkts - 1)
                            const uint32_t n_emit = (idx == total_pkts - 1u) ? 3u : 1u;
                            for (uint32_t e = 0u; e < n_emit; ++e) {
                                RepairHeader hdr{};
                                REQUIRE(is_ok(enc.emit_repair(rep_wire.data(), &hdr, scratch)));
                                REQUIRE(hdr.win_start == enc.window_start());
                                REQUIRE(hdr.win_end_exclusive == enc.window_end_exclusive());
                                REQUIRE(repair_header_parity_field(hdr) == field);
                                compute_oracle_repair(hdr, S, field, salt, oracle_wire);
                                REQUIRE(oracle_wire.size() == rep_wire.size());
                                REQUIRE(std::memcmp(rep_wire.data(), oracle_wire.data(), rep_wire.size()) == 0);
                            }
                        }
                    }

                    REQUIRE(enc_ws.heap_allocations() == enc_allocs_before);
                    REQUIRE(scratch.heap_allocations() == scr_allocs_before);
                }
            }
        }
    }
    std::printf("  -> PASS (all W, odd S, GF16/GF32, Flat256/DyadicRamp, 32768 rollover match oracle bit-for-bit)\n");
}

// ============================================================================
// Test 2: Astra-6.2 Exact Rank-2 Singular Staircase Counterexample (#16)
//   Sources (0, 1, 2) -> coords (0x00, 0x01, 0xBC)
//   Repairs:
//     r0 = 128 (0x84) on {0, 1}    -> [0, 2)
//     r1 = 132 (0xD8) on {0, 1, 2} -> [0, 3)
//     r2 = 160 (0xDE) on {1, 2}    -> [1, 3)  --> EXACT RANK 2! MUST HOLD GRACEFULLY!
//     r3 = 185        on {1, 2}    -> [1, 3)  --> RESTORES RANK 3! EXACT RECOVERY OF (0,1,2)!
// ============================================================================
void test_astra62_singular_staircase() {
    std::printf("[Test 2] Astra-6.2 Exact Rank-2 Singular Staircase Counterexample (GF16 & GF32, odd S)...\n");

    // Verify Astra-6.2's exact field element values first.
    REQUIRE(omega8(0u) == 0x00u);
    REQUIRE(omega8(1u) == 0x01u);
    REQUIRE(omega8(2u) == 0xBCu);
    REQUIRE(omega8(128u) == 0x84u);
    REQUIRE(omega8(132u) == 0xD8u);
    REQUIRE(omega8(160u) == 0xDEu);

    const StreamParityField fields[] = {StreamParityField::GF16, StreamParityField::GF32};
    const size_t sizes[] = {1u, 3u, 17u, 1408u};

    for (StreamParityField field : fields) {
        for (size_t S : sizes) {
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = S;
            cfg.parity_field = field;

            Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scratch(StreamDecoder::required_scratch_bytes(cfg));
            REQUIRE(dec_ws.capacity() > 0u);
            REQUIRE(scratch.capacity() > 0u);

            const uint64_t salt = 0xA57A620000000000ull ^ S ^ (static_cast<uint64_t>(field) << 8u);
            RecoveryRecorder rec{salt, S, {}, {}};

            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            const uint16_t flags = stream_parity_field_flags(field);
            RepairHeader h0{0u, 2u, 0u, 128u, flags, 0u};
            RepairHeader h1{0u, 3u, 1u, 132u, flags, 0u};
            RepairHeader h2{1u, 3u, 2u, 160u, flags, 0u};
            RepairHeader h3{1u, 3u, 3u, 185u, flags, 0u};

            std::vector<uint8_t> r0, r1, r2, r3;
            compute_oracle_repair(h0, S, field, salt, r0);
            compute_oracle_repair(h1, S, field, salt, r1);
            compute_oracle_repair(h2, S, field, salt, r2);
            compute_oracle_repair(h3, S, field, salt, r3);

            // Feed r0 on {0,1} -> underdetermined (rank 1, 2 unknowns).
            REQUIRE(is_ok(dec.add_repair_packet(h0, r0.data(), r0.size(), scratch)));
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 1u);
            REQUIRE(dec.unresolved_erasure_count() == 2u);

            // Feed r1 on {0,1,2} -> underdetermined (rank 2, 3 unknowns).
            REQUIRE(is_ok(dec.add_repair_packet(h1, r1.data(), r1.size(), scratch)));
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 2u);
            REQUIRE(dec.unresolved_erasure_count() == 3u);

            // Feed r2 (160) on {1,2} -> EXACT RANK-2 SINGULARITY! Must hold cleanly!
            REQUIRE(is_ok(dec.add_repair_packet(h2, r2.data(), r2.size(), scratch)));
            REQUIRE(rec.seqs.empty());
            REQUIRE(!dec.has_source_packet(0u));
            REQUIRE(!dec.has_source_packet(1u));
            REQUIRE(!dec.has_source_packet(2u));
            REQUIRE(dec.stats().singular_holds >= 1u);
            REQUIRE(dec.stats().stage3_staircase_pivots >= 2u);
            REQUIRE(dec.unresolved_erasure_count() == 3u);

            // Feed r3 (185) on {1,2} -> restores rank 3 -> exact recovery of (0,1,2)!
            REQUIRE(is_ok(dec.add_repair_packet(h3, r3.data(), r3.size(), scratch)));
            REQUIRE(rec.seqs.size() == 3u);
            REQUIRE(rec.seqs[0] == 0u && rec.seqs[1] == 1u && rec.seqs[2] == 2u);
            REQUIRE(dec.has_source_packet(0u));
            REQUIRE(dec.has_source_packet(1u));
            REQUIRE(dec.has_source_packet(2u));
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.unresolved_erasure_count() == 0u);
            REQUIRE(dec.pending_recovered_count() == 3u);

            // Verify pull-based pop_recovered() FIFO matches bit-for-bit too!
            std::vector<uint8_t> out_pkt(S);
            std::vector<uint8_t> ref_pkt(S);
            for (uint64_t seq = 0u; seq < 3u; ++seq) {
                uint64_t popped_seq = 999u;
                REQUIRE(dec.pop_recovered(&popped_seq, out_pkt.data()));
                REQUIRE(popped_seq == seq);
                fill_packet(seq, salt, ref_pkt.data(), S);
                REQUIRE(std::memcmp(out_pkt.data(), ref_pkt.data(), S) == 0);
            }
            REQUIRE(!dec.pop_recovered(nullptr, nullptr));
        }
    }
    std::printf("  -> PASS (Astra-6.2 rank-2 hold detected & exact recovery on repair 185 in GF16 & GF32)\n");
}

// ============================================================================
// Test 3: Contiguous Burst Losses E in {1, 8, 32, 64, 128, 256, 512, 1024}
//   Exercises Stage 1 intact chunk cancellation, Stage 2 damaged chunk survivor
//   cancellation, Fastpath 3a (E=1), Fastpath 3b small Cauchy (E <= 64), and
//   Fastpath 3b poly_trees Cauchy (E > 64) in BOTH GF16 and GF32!
// ============================================================================
void test_contiguous_bursts() {
    std::printf("[Test 3] Contiguous Bursts E in {1, 8, 32, 64, 128, 256, 512, 1024} (GF16 & GF32)...\n");

    struct BurstCase {
        uint32_t W;
        uint32_t E;
        size_t S;
        bool use_batch;
    };
    const BurstCase cases[] = {
        {256u,   1u,    17u,   false},
        {256u,   8u,    3u,    false},
        {256u,   32u,   1408u, false},
        {512u,   64u,   1408u, true},   // E == 64 (small closed-form Cauchy boundary)
        {512u,   128u,  37u,   true},   // E > 64 (poly_trees Cauchy weights!)
        {1024u,  256u,  1408u, false},  // E == 256 (one-by-one + Stage 1/2 cache!)
        {2048u,  512u,  1001u, true},   // E == 512 (odd S + poly_trees Cauchy!)
        {2048u,  1024u, 257u,  true},   // E == 1024 (massive burst, poly_trees + 64x64 tiled matmul!)
    };

    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (const BurstCase& tc : cases) {
            StreamConfig cfg{};
            cfg.window_size = tc.W;
            cfg.packet_bytes = tc.S;
            cfg.parity_field = field;
            cfg.chunk_schedule = (tc.E == 64u || tc.E == 512u)
                                     ? StreamChunkSchedule::DyadicRamp
                                     : StreamChunkSchedule::Flat256;
            cfg.key_seed = tc.E * 37u + static_cast<uint32_t>(field);

            Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

            StreamEncoder enc;
            StreamDecoder dec;
            const uint64_t salt = 0xBEEF000000000000ull ^ (tc.E * 997ull) ^ tc.S;
            RecoveryRecorder rec{salt, tc.S, {}, {}};

            REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
            REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            const uint64_t enc_alloc0 = enc_ws.heap_allocations();
            const uint64_t dec_alloc0 = dec_ws.heap_allocations();
            const uint64_t scr_alloc0 = dec_scr.heap_allocations();

            // Send intact prefix (so Stage 1 intact chunks are populated), then drop [burst_start, burst_start + E),
            // then send surviving suffix inside the same window (so Stage 2 damaged chunks are exercised too!).
            const uint64_t prefix_len = tc.W / 2u + 37u;
            const uint64_t burst_start = prefix_len;
            const uint64_t burst_end = burst_start + tc.E;
            const uint64_t suffix_len = (tc.W - tc.E) / 2u;
            const uint64_t total_src = burst_end + suffix_len;

            std::vector<uint8_t> pkt(tc.S);
            for (uint64_t seq = 0u; seq < total_src; ++seq) {
                fill_packet(seq, salt, pkt.data(), tc.S);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if (seq < burst_start || seq >= burst_end) {
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
                }
            }

            // Emit exact E repairs (0% overhead!) covering the entire burst.
            const size_t rbytes = enc.repair_wire_bytes();
            std::vector<RepairHeader> hdrs(tc.E);
            std::vector<std::vector<uint8_t>> rbufs(tc.E, std::vector<uint8_t>(rbytes));
            std::vector<uint8_t*> rptrs_mut(tc.E);
            std::vector<const uint8_t*> rptrs(tc.E);
            std::vector<size_t> rsizes(tc.E, rbytes);
            for (uint32_t i = 0u; i < tc.E; ++i) {
                rptrs_mut[i] = rbufs[i].data();
                rptrs[i] = rbufs[i].data();
            }
            REQUIRE(is_ok(enc.emit_repair_batch(tc.E, rptrs_mut.data(), hdrs.data(), enc_scr)));
            REQUIRE(hdrs[0].win_start <= burst_start);
            REQUIRE(hdrs[0].win_end_exclusive >= burst_end);

            if (tc.use_batch) {
                REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), rptrs.data(), rsizes.data(), tc.E, dec_scr)));
            } else {
                for (uint32_t i = 0u; i < tc.E; ++i) {
                    REQUIRE(is_ok(dec.add_repair_packet(hdrs[i], rptrs[i], rbytes, dec_scr)));
                }
            }

            // Verify EXACT recovery of all E erased packets in strict causal order!
            REQUIRE(rec.seqs.size() == tc.E);
            for (uint32_t i = 0u; i < tc.E; ++i) {
                REQUIRE(rec.seqs[i] == burst_start + i);
                REQUIRE(dec.has_source_packet(burst_start + i));
            }
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.unresolved_erasure_count() == 0u);

            const StreamDecoderStats st = dec.stats();
            REQUIRE(st.packets_recovered == tc.E);
            if (tc.E == 1u) {
                REQUIRE(st.stage3_deg1_peels == 1u);
            } else {
                REQUIRE(st.stage3_dense_cauchy_solves >= 1u);
            }
            if (tc.W >= 512u && tc.E == 64u) {
                REQUIRE(st.stage1_chunk_cancellations > 0u);
                REQUIRE(st.stage2_chunk_cancellations > 0u);
            }

            // Zero hot-path heap allocations!
            REQUIRE(enc_ws.heap_allocations() == enc_alloc0);
            REQUIRE(dec_ws.heap_allocations() == dec_alloc0);
            REQUIRE(dec_scr.heap_allocations() == scr_alloc0);
        }
    }
    std::printf("  -> PASS (all bursts E=1..1024 recovered bit-exact with 0 overhead & 0 hot-path allocs)\n");
}

// ============================================================================
// Test 4: Periodic Drops & Staggered Multi-Burst Staircases
//   Explicitly asserts MID-BURST EARLY CAUSAL EMISSION (first sub-burst
//   packets emit BEFORE the second burst even finishes or receives repairs!)
// ============================================================================
void test_periodic_and_staggered_early_emission() {
    std::printf("[Test 4] Periodic Drops & Staggered Multi-Burst Mid-Burst Early Causal Emission...\n");

    // 4a. Explicit Deterministic Mid-Burst Early Causal Emission Test:
    //     Burst A: drop [100, 106) (6 packets), emit 4 mid-burst repairs at seq=105 (covering [0, 106))
    //     Continue sending [106, 120), then Burst B: drop [120, 130) (10 packets).
    //     At seq=110 (while Burst B hasn't even started or during staggered overlap), feed 2 more
    //     repairs covering [0, 111) -> Burst A MUST emit ALL 6 packets [100..105] IMMEDIATELY
    //     while Burst B [120..129] is STILL UNRESOLVED!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 256u;
        cfg.packet_bytes = 513u;  // odd size
        cfg.parity_field = field;
        cfg.key_seed = 777u;

        Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
        Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        StreamDecoder dec;

        const uint64_t salt = 0xCAFEBABE12345678ull ^ static_cast<uint64_t>(field);
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        std::vector<uint8_t> pkt(cfg.packet_bytes);
        std::vector<uint8_t> rwire(enc.repair_wire_bytes());

        // Store mid-burst repairs emitted at seq=105 (covering [0, 106)) and at seq=125 (covering [0, 126)).
        std::vector<RepairHeader> hdrs_a;
        std::vector<std::vector<uint8_t>> reps_a;
        std::vector<RepairHeader> hdrs_b;
        std::vector<std::vector<uint8_t>> reps_b;

        // Drop [100, 106) and [120, 130).
        for (uint64_t seq = 0u; seq < 140u; ++seq) {
            fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));

            const bool dropped = (seq >= 100u && seq < 106u) || (seq >= 120u && seq < 130u);
            if (!dropped) {
                REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
            }

            if (seq == 103u) {
                // Mid-burst-A: 3 repairs covering ONLY [0, 104) (4 unknowns: 100, 101, 102, 103)
                for (int r = 0; r < 3; ++r) {
                    RepairHeader h{};
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, enc_scr)));
                    hdrs_a.push_back(h);
                    reps_a.push_back(rwire);
                }
            } else if (seq == 105u) {
                // End of Burst A: 3 more repairs covering [0, 106) (6 unknowns: 100..105)
                for (int r = 0; r < 3; ++r) {
                    RepairHeader h{};
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, enc_scr)));
                    hdrs_a.push_back(h);
                    reps_a.push_back(rwire);
                }
            } else if (seq == 124u) {
                // Mid-burst-B: 2 repairs covering [0, 125) (spans Burst A + first 5 of Burst B!)
                for (int r = 0; r < 2; ++r) {
                    RepairHeader h{};
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, enc_scr)));
                    hdrs_b.push_back(h);
                    reps_b.push_back(rwire);
                }
            } else if (seq == 135u) {
                // End of Burst B: 8 more repairs covering [0, 136)
                for (int r = 0; r < 8; ++r) {
                    RepairHeader h{};
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, enc_scr)));
                    hdrs_b.push_back(h);
                    reps_b.push_back(rwire);
                }
            }
        }

        // First feed the 2 bridging repairs from seq=124 (creating a single staggered component spanning
        // BOTH Burst A and Burst B: 11 unknowns, 2 equations -> unresolved!).
        for (size_t i = 0u; i < 2u; ++i) {
            REQUIRE(is_ok(dec.add_repair_packet(hdrs_b[i], reps_b[i].data(), reps_b[i].size(), dec_scr)));
        }
        REQUIRE(rec.seqs.empty());

        // Now feed the 6 staggered repairs from Burst A (3 on [0,104), 3 on [0,106)):
        // Even though Burst B [120..129] is STILL UNRESOLVED in the same connected component,
        // RREF MUST emit ALL 6 packets of Burst A [100..105] IMMEDIATELY MID-BURST!
        for (size_t i = 0u; i < hdrs_a.size(); ++i) {
            REQUIRE(is_ok(dec.add_repair_packet(hdrs_a[i], reps_a[i].data(), reps_a[i].size(), dec_scr)));
        }
        REQUIRE(rec.seqs.size() == 6u);
        for (uint32_t k = 0u; k < 6u; ++k) {
            REQUIRE(rec.seqs[k] == 100u + k);
        }
        // Burst B is still unresolved!
        REQUIRE(!dec.has_source_packet(120u));
        REQUIRE(dec.unresolved_erasure_count() > 0u);
        REQUIRE(dec.stats().stage3_staircase_pivots > 0u);

        // Now feed the remaining 8 repairs for Burst B -> Burst B resolves cleanly!
        for (size_t i = 2u; i < hdrs_b.size(); ++i) {
            REQUIRE(is_ok(dec.add_repair_packet(hdrs_b[i], reps_b[i].data(), reps_b[i].size(), dec_scr)));
        }
        REQUIRE(rec.seqs.size() == 16u);
        for (uint32_t k = 0u; k < 10u; ++k) {
            REQUIRE(dec.has_source_packet(120u + k));
        }
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(dec.unresolved_erasure_count() == 0u);
    }

    // 4b. Periodic Drops & Random Staggered Multi-Burst Streaming (continuous 4,000 packets!)
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 512u;
        cfg.packet_bytes = 259u;  // odd size
        cfg.parity_field = field;
        cfg.chunk_schedule = StreamChunkSchedule::DyadicRamp;
        cfg.key_seed = 4242u;

        Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
        Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        StreamDecoder dec;

        const uint64_t salt = 0x5555AAAA11112222ull ^ static_cast<uint64_t>(field);
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        constexpr uint64_t kTotalPkts = 4000u;
        std::vector<uint8_t> dropped(kTotalPkts, 0u);

        // Mix periodic single drops + periodic 3-packet mini-bursts + random staggered bursts!
        SplitMix64 rng(0x9876543210ABCDEFull);
        for (uint64_t seq = 10u; seq < kTotalPkts - 60u; ++seq) {
            if ((seq % 73u) == 0u) {
                dropped[seq] = 1u;
            }
        }
        // Inject 12 random staggered bursts of length 4..18 spaced safely inside W=512.
        for (uint64_t b = 0u; b < 12u; ++b) {
            const uint64_t base = 200u + b * 300u + (rng.next_u32() % 40u);
            const uint32_t blen = 4u + (rng.next_u32() % 15u);
            for (uint32_t j = 0u; j < blen && (base + j) < kTotalPkts - 60u; ++j) {
                dropped[base + j] = 1u;
            }
        }

        uint64_t total_dropped = 0u;
        for (uint8_t d : dropped) {
            total_dropped += d;
        }

        std::vector<uint8_t> pkt(cfg.packet_bytes);
        std::vector<uint8_t> rwire(enc.repair_wire_bytes());
        uint64_t early_emissions = 0u;

        // Simulate realistic causal streaming with mild UDP jitter on every 7th repair
        // (delayed by 20 packets so later bridging repairs arrive first, creating true
        // overlapping multi-burst staircases that trigger mid-burst early causal emission!).
        struct DelayedRepair {
            uint64_t deliver_at;
            RepairHeader hdr;
            std::vector<uint8_t> data;
        };
        std::vector<DelayedRepair> jitter_queue;

        // Emit causal repairs continuously at ~20% overhead (1 repair every 5 source packets).
        for (uint64_t seq = 0u; seq < kTotalPkts; ++seq) {
            fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));

            if (!dropped[seq]) {
                REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
            }

            // Deliver any jitter-delayed repairs scheduled for this sequence number.
            for (size_t j = 0u; j < jitter_queue.size();) {
                if (jitter_queue[j].deliver_at <= seq) {
                    const size_t before_rec = rec.seqs.size();
                    REQUIRE(is_ok(dec.add_repair_packet(jitter_queue[j].hdr,
                                                        jitter_queue[j].data.data(),
                                                        jitter_queue[j].data.size(),
                                                        dec_scr)));
                    if (rec.seqs.size() > before_rec && dec.unresolved_erasure_count() > 0u) {
                        ++early_emissions;
                    }
                    jitter_queue.erase(jitter_queue.begin() + static_cast<ptrdiff_t>(j));
                } else {
                    ++j;
                }
            }

            if ((seq % 5u) == 4u) {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &hdr, enc_scr)));
                if (((seq / 5u) % 7u) == 3u && seq + 25u < kTotalPkts) {
                    jitter_queue.push_back(DelayedRepair{seq + 20u, hdr, rwire});
                } else {
                    const size_t before_rec = rec.seqs.size();
                    REQUIRE(is_ok(dec.add_repair_packet(hdr, rwire.data(), rwire.size(), dec_scr)));
                    if (rec.seqs.size() > before_rec && dec.unresolved_erasure_count() > 0u) {
                        ++early_emissions;
                    }
                }
            }
        }
        for (const auto& dr : jitter_queue) {
            REQUIRE(is_ok(dec.add_repair_packet(dr.hdr, dr.data.data(), dr.data.size(), dec_scr)));
        }

        // Verify 100% of dropped packets were recovered bit-exact!
        REQUIRE(rec.seqs.size() == total_dropped);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(dec.unresolved_erasure_count() == 0u);
        REQUIRE(dec.stats().stage1_chunk_cancellations > 0u);
        REQUIRE(dec.stats().stage3_deg1_peels > 0u);
        REQUIRE(early_emissions > 0u);
    }
    std::printf("  -> PASS (mid-burst early causal emission & 100%% recovery across staggered bursts verified)\n");
}

// ============================================================================
// Test 5: Long Stream seq = 0..70,000 Crossing 32,768 Rollover TWICE!
//   Verifies strictly bounded O(W * S) memory, zero hot-path heap allocations,
//   clean rollover across 32,768 and 65,536, and 100% bit-exact recovery!
// ============================================================================
void test_long_stream_dual_rollover() {
    std::printf("[Test 5] Long Stream seq = 0..70,000 Crossing 32,768 Rollover Twice...\n");

    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 256u;
        cfg.packet_bytes = 67u;  // odd size for speed + tail-byte coverage across 70,000 pkts
        cfg.parity_field = field;
        cfg.chunk_schedule = StreamChunkSchedule::Flat256;
        cfg.key_seed = 0x13579BDFu;

        // Allocate via caller-owned external buffers to PROVE zero heap allocations!
        const size_t enc_ws_sz = StreamEncoder::required_workspace_bytes(cfg);
        const size_t enc_scr_sz = StreamEncoder::required_scratch_bytes(cfg);
        const size_t dec_ws_sz = StreamDecoder::required_workspace_bytes(cfg);
        const size_t dec_scr_sz = StreamDecoder::required_scratch_bytes(cfg);
        std::vector<uint8_t> enc_buf(enc_ws_sz + 128u);
        std::vector<uint8_t> enc_scr_buf(enc_scr_sz + 128u);
        std::vector<uint8_t> dec_buf(dec_ws_sz + 128u);
        std::vector<uint8_t> dec_scr_buf(dec_scr_sz + 128u);

        Workspace enc_ws = Workspace::from_external(enc_buf.data(), enc_buf.size());
        Workspace enc_scr = Workspace::from_external(enc_scr_buf.data(), enc_scr_buf.size());
        Workspace dec_ws = Workspace::from_external(dec_buf.data(), dec_buf.size());
        Workspace dec_scr = Workspace::from_external(dec_scr_buf.data(), dec_scr_buf.size());

        StreamEncoder enc;
        StreamDecoder dec;
        const uint64_t salt = 0x70000A5A5A5A5A5Aull ^ static_cast<uint64_t>(field);
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};

        REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        constexpr uint64_t kStreamLen = 70000u;
        std::vector<uint8_t> pkt(cfg.packet_bytes);
        std::vector<uint8_t> rwire(enc.repair_wire_bytes());

        uint64_t expected_losses = 0u;
        for (uint64_t seq = 0u; seq < kStreamLen; ++seq) {
            fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));

            // Drop bursts right across BOTH 32768 and 65536 rollover boundaries, plus periodic drops!
            const bool rollover1_burst = (seq >= 32760u && seq < 32784u);  // 24 pkts straddling 32768!
            const bool rollover2_burst = (seq >= 65528u && seq < 65552u);  // 24 pkts straddling 65536!
            const bool periodic_burst =
                (seq >= 500u && seq < kStreamLen - 100u && (seq % 1000u) >= 100u && (seq % 1000u) < 110u);
            const bool periodic_single = (seq >= 50u && seq < kStreamLen - 50u && (seq % 251u) == 0u);
            const bool drop = rollover1_burst || rollover2_burst || periodic_burst || periodic_single;

            if (!drop) {
                REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
            } else {
                ++expected_losses;
            }

            // Emit causal repairs every 8 packets (plus extra burst repairs right after rollovers).
            uint32_t emit_n = ((seq & 7u) == 7u) ? 1u : 0u;
            if (seq == 32790u || seq == 65560u) {
                emit_n = 28u;
            }
            for (uint32_t r = 0u; r < emit_n; ++r) {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &hdr, enc_scr)));
                REQUIRE(is_ok(dec.add_repair_packet(hdr, rwire.data(), rwire.size(), dec_scr)));
            }
        }

        // Verify ALL lost packets (including both rollover-straddling bursts!) recovered 100%!
        REQUIRE(rec.seqs.size() == expected_losses);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(dec.unresolved_erasure_count() == 0u);
        REQUIRE(enc_ws.heap_allocations() == 0u);
        REQUIRE(enc_scr.heap_allocations() == 0u);
        REQUIRE(dec_ws.heap_allocations() == 0u);
        REQUIRE(dec_scr.heap_allocations() == 0u);
    }
    std::printf("  -> PASS (70,000-packet dual-rollover stream: 100%% recovery, 0 heap allocs)\n");
}

// ============================================================================
// Test 6: Differential ISA Parity (All Host-Supported ISAs) + ThreadPool
// ============================================================================
void test_differential_isa_and_mt_parity() {
    std::printf("[Test 6] Differential ISA Parity (All Supported ISAs) & ThreadPool Parity...\n");

    const IsaLevel levels[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };
    ThreadPool pool(4u);

    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 512u;
        cfg.packet_bytes = 1409u;  // odd large packet exercising SIMD + scalar tails
        cfg.parity_field = field;
        cfg.chunk_schedule = StreamChunkSchedule::DyadicRamp;
        cfg.key_seed = 0x2468ACE0u;

        const uint64_t salt = 0xD1FF15A000000000ull ^ static_cast<uint64_t>(field);
        std::vector<uint8_t> ref_repairs;
        std::vector<uint8_t> ref_decoded;

        for (int mt = 0; mt < 2; ++mt) {
            ParallelForFn pfn = (mt == 1) ? pool.parallel_for_fn() : ParallelForFn{};
            for (IsaLevel isa : levels) {
                if (!isa_supported(isa)) {
                    continue;
                }
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                REQUIRE(active_isa() == isa);

                Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

                StreamEncoder enc;
                StreamDecoder dec;
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
                REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                // Drop a 72-packet burst (exercising poly_trees E > 64) + 12-packet staggered burst!
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> rwire(enc.repair_wire_bytes());
                std::vector<uint8_t> cur_repairs;

                constexpr uint64_t kN = 700u;
                for (uint64_t seq = 0u; seq < kN; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));

                    const bool drop1 = (seq >= 300u && seq < 372u);  // 72-pkt burst
                    const bool drop2 = (seq >= 450u && seq < 462u);  // 12-pkt burst
                    if (!drop1 && !drop2) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr, pfn)));
                    }

                    uint32_t n_rep = 0u;
                    if (seq == 375u) n_rep = 72u;
                    if (seq == 455u) n_rep = 4u;
                    if (seq == 465u) n_rep = 8u;
                    for (uint32_t r = 0u; r < n_rep; ++r) {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(rwire.data(), &hdr, enc_scr, pfn)));
                        cur_repairs.insert(cur_repairs.end(), rwire.begin(), rwire.end());
                        REQUIRE(is_ok(dec.add_repair_packet(hdr, rwire.data(), rwire.size(), dec_scr, pfn)));
                    }
                }

                REQUIRE(rec.seqs.size() == 84u);
                std::vector<uint8_t> cur_decoded;
                cur_decoded.reserve(84u * cfg.packet_bytes);
                std::vector<uint8_t> out_pkt(cfg.packet_bytes);
                for (uint64_t seq : rec.seqs) {
                    REQUIRE(is_ok(dec.copy_source_packet(seq, out_pkt.data())));
                    cur_decoded.insert(cur_decoded.end(), out_pkt.begin(), out_pkt.end());
                }

                if (ref_repairs.empty()) {
                    ref_repairs = cur_repairs;
                    ref_decoded = cur_decoded;
                } else {
                    REQUIRE(cur_repairs == ref_repairs);
                    REQUIRE(cur_decoded == ref_decoded);
                }
            }
        }
    }
    std::printf("  -> PASS (All supported ISAs [Scalar..Avx512Gfni] & 4-thread ThreadPool 100%% bit-identical)\n");
}

// ============================================================================
// Test 7: Edge Cases, Error Handling, Duplicates, Stale Repairs & ACK Shrink
// ============================================================================
void test_edge_cases_and_error_handling() {
    std::printf("[Test 7] Edge Cases, Duplicates, Stale Repairs, Error Codes & ACK Window Shrink...\n");

    StreamConfig bad_cfg{};
    bad_cfg.window_size = 8u;  // < kStreamMinWindow
    REQUIRE(StreamDecoder::required_workspace_bytes(bad_cfg) == 0u);
    REQUIRE(StreamDecoder::required_scratch_bytes(bad_cfg) == 0u);

    StreamConfig cfg{};
    cfg.window_size = 64u;
    cfg.packet_bytes = 33u;
    cfg.parity_field = StreamParityField::GF16;

    Workspace tiny_ws(64u);
    StreamDecoder dec;
    REQUIRE(dec.reset(cfg, tiny_ws) == Status::WorkspaceTooSmall);
    REQUIRE(!dec.initialized());

    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
    StreamEncoder enc;
    REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
    REQUIRE(is_ok(dec.reset(cfg, dec_ws)));

    const uint64_t salt = 0xE0E0E0E0E0E0E0E0ull;
    std::vector<uint8_t> pkt(cfg.packet_bytes);
    std::vector<uint8_t> rwire(enc.repair_wire_bytes());

    // Push packets 0..40, dropping 10 and 25, plus duplicate arrivals and ACK advance_window!
    for (uint64_t seq = 0u; seq < 40u; ++seq) {
        fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
        if (seq == 20u) {
            // Early ACK shrink past recovered/known prefix [0, 10)
            REQUIRE(is_ok(enc.advance_window(10u)));
        }
        if (seq != 10u && seq != 25u) {
            REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
            // Exact duplicate arrival must be a clean no-op!
            REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
            // Wave C-4.5 `1A`: under default `verify_wire_consistency == false`, duplicate retained
            // source drops in O(1) (`Status::Ok`) without modifying the retained payload or bumping
            // `source_received`; under opt-in `true`, conflicting duplicates reject with
            // `InvalidArgument` (testing both first & last odd byte)!
            if (seq == 12u) {
                std::vector<uint8_t> forged = pkt;
                forged[0] ^= 0xFFu;
                const uint64_t sr_before = dec.stats().source_received;
                REQUIRE(is_ok(dec.add_source_packet(seq, forged.data(), dec_scr)));
                REQUIRE(dec.stats().source_received == sr_before);
                std::vector<uint8_t> check(cfg.packet_bytes);
                REQUIRE(is_ok(dec.copy_source_packet(seq, check.data())));
                REQUIRE(check == pkt);

                REQUIRE(is_ok(dec.set_verify_wire_consistency(true)));
                REQUIRE(dec.add_source_packet(seq, forged.data(), dec_scr) == Status::InvalidArgument);
                forged = pkt;
                forged.back() ^= 0x55u;
                REQUIRE(dec.add_source_packet(seq, forged.data(), dec_scr) == Status::InvalidArgument);
                REQUIRE(is_ok(dec.copy_source_packet(seq, check.data())));
                REQUIRE(check == pkt);
                REQUIRE(is_ok(dec.set_verify_wire_consistency(false)));
            }
        }
    }

    RepairHeader h1{}, h2{};
    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h1, enc_scr)));
    REQUIRE(h1.win_start == 10u);
    // Reject wrong wire size, wrong parity flag, colliding repair coord, and empty null ptr.
    REQUIRE(dec.add_repair_packet(h1, rwire.data(), rwire.size() - 1u, dec_scr) == Status::InvalidSize);
    RepairHeader bad_hdr = h1;
    bad_hdr.flags |= kRepairFlagParityGf32;
    REQUIRE(dec.add_repair_packet(bad_hdr, rwire.data(), rwire.size(), dec_scr) == Status::InvalidArgument);
    bad_hdr = h1;
    bad_hdr.repair_coord = 15u;  // collides with seq 15 inside [10, 40)!
    REQUIRE(dec.add_repair_packet(bad_hdr, rwire.data(), rwire.size(), dec_scr) == Status::InvalidArgument);

    // Feed valid h1 + duplicate h1 (must hold cleanly and not crash), then h2 -> recovers 10 & 25!
    REQUIRE(is_ok(dec.add_repair_packet(h1, rwire.data(), rwire.size(), dec_scr)));
    REQUIRE(is_ok(dec.add_repair_packet(h1, rwire.data(), rwire.size(), dec_scr)));  // exact duplicate!
    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h2, enc_scr)));
    REQUIRE(is_ok(dec.add_repair_packet(h2, rwire.data(), rwire.size(), dec_scr)));
    REQUIRE(dec.has_source_packet(10u));
    REQUIRE(dec.has_source_packet(25u));
    REQUIRE(dec.active_equation_count() == 0u);

    // Verify stale repair after advancing past ring_cap is cleanly ignored without corruption!
    for (uint64_t seq = 40u; seq < 400u; ++seq) {
        fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
    }
    REQUIRE(is_ok(dec.add_repair_packet(h1, rwire.data(), rwire.size(), dec_scr)));
    REQUIRE(dec.active_equation_count() == 0u);

    // Verify overflow-safe rejection on huge packet_bytes!
    {
        StreamConfig huge_cfg = cfg;
        huge_cfg.packet_bytes = std::numeric_limits<size_t>::max() - 1u;
        REQUIRE(StreamDecoder::required_workspace_bytes(huge_cfg) == 0u);
        REQUIRE(StreamDecoder::required_scratch_bytes(huge_cfg) == 0u);
        StreamDecoder huge_dec;
        REQUIRE(huge_dec.reset(huge_cfg, dec_ws) == Status::InvalidArgument);

        huge_cfg.packet_bytes = std::numeric_limits<size_t>::max() / 8u;
        REQUIRE(StreamDecoder::required_workspace_bytes(huge_cfg) == 0u);
        REQUIRE(StreamDecoder::required_scratch_bytes(huge_cfg) == 0u);
        REQUIRE(huge_dec.reset(huge_cfg, dec_ws) == Status::InvalidSize);
    }

    // Verify move construction & high 64-bit sequence numbers near UINT64_MAX!
    {
        Workspace hi_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace hi_scr(StreamDecoder::required_scratch_bytes(cfg));
        StreamDecoder d_orig;
        REQUIRE(is_ok(d_orig.reset(cfg, hi_ws)));
        StreamDecoder d_moved(std::move(d_orig));
        REQUIRE(!d_orig.initialized());
        REQUIRE(d_moved.initialized());

        const uint64_t hi_end = kStreamMaxSequence + 1u;
        const uint64_t hi_base = hi_end - 40u;
        const uint64_t hi_drop = hi_base + 17u;
        for (uint64_t s = hi_base; s < hi_end; ++s) {
            if (s != hi_drop) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(d_moved.add_source_packet(s, pkt.data(), hi_scr)));
            }
        }
        // BUG-17 / 7B1-P2-02: Reject seq > kStreamMaxSequence & win_end_exclusive > kStreamMaxSequence + 1!
        REQUIRE(d_moved.add_source_packet(kStreamMaxSequence + 1u, pkt.data(), hi_scr) ==
                Status::InvalidArgument);
        REQUIRE(d_moved.add_source_packet(std::numeric_limits<uint64_t>::max(), pkt.data(), hi_scr) ==
                Status::InvalidArgument);
        REQUIRE(!d_moved.has_source_packet(kStreamMaxSequence + 1u));
        RepairHeader hi_hdr{hi_base, hi_end, 0u, stream_repair_coord(0u, cfg.parity_field, 1u),
                            stream_parity_field_flags(cfg.parity_field), 0u};
        std::vector<uint8_t> hi_rep;
        compute_oracle_repair(hi_hdr, cfg.packet_bytes, cfg.parity_field, salt, hi_rep);
        RepairHeader oob_hdr{kStreamMaxSequence + 1u, kStreamMaxSequence + 2u, 0u,
                             stream_repair_coord(0u, cfg.parity_field, 1u),
                             stream_parity_field_flags(cfg.parity_field), 0u};
        REQUIRE(d_moved.add_repair_packet(oob_hdr, hi_rep.data(), hi_rep.size(), hi_scr) ==
                Status::InvalidArgument);
        REQUIRE(is_ok(d_moved.add_repair_packet(hi_hdr, hi_rep.data(), hi_rep.size(), hi_scr)));
        REQUIRE(d_moved.has_source_packet(hi_drop));
        std::vector<uint8_t> rec_pkt(cfg.packet_bytes), ref_pkt(cfg.packet_bytes);
        REQUIRE(is_ok(d_moved.copy_source_packet(hi_drop, rec_pkt.data())));
        fill_packet(hi_drop, salt, ref_pkt.data(), cfg.packet_bytes);
        REQUIRE(std::memcmp(rec_pkt.data(), ref_pkt.data(), cfg.packet_bytes) == 0);
    }

    std::printf("  -> PASS (error handling, duplicates, stale repairs, ACK shrink, SIZE_MAX & UINT64_MAX verified)\n");
}

// ============================================================================
// Test 8: Comprehensive Regressions for Carbon #2 (#78) & Astra-6.2 #2 (#80)
// ============================================================================
void test_reviewer_regressions() {
    std::printf("[Test 8] Reviewer Regressions (Wide E>1024 Schur, Interior Hall, Same-Coord Peel, Batch Horizon, FIFO Expiry, Reentrancy, Consistency, 64-Offset External WS)...\n");

    // 8a. Carbon #2 P0 #1: Wide staggered staircase E = 1040 > 1024 (W = 2048)
    //     Drop [0, 520) + 500 repairs on [0, 520), deliver 520, drop [521, 1041) +
    //     540 repairs (0% overhead) OR 1039 repairs (+48% overhead) on [0, 1041)!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (uint32_t second_repairs : {540u, 1039u}) {
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = 35u;
            cfg.parity_field = field;
            cfg.key_seed = 0x520520u ^ second_repairs;

            Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamDecoder dec;

            const uint64_t salt = 0x5C40000000000000ull ^ second_repairs ^ static_cast<uint64_t>(field);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
            REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            const size_t rbytes = enc.repair_wire_bytes();
            std::vector<RepairHeader> hdrs1(500u);
            std::vector<std::vector<uint8_t>> reps1(500u, std::vector<uint8_t>(rbytes));
            std::vector<uint8_t*> ptrs1_mut(500u);
            std::vector<const uint8_t*> ptrs1(500u);
            std::vector<size_t> sz1(500u, rbytes);
            for (uint32_t i = 0u; i < 500u; ++i) {
                ptrs1_mut[i] = reps1[i].data();
                ptrs1[i] = reps1[i].data();
            }

            for (uint64_t seq = 0u; seq < 520u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            REQUIRE(is_ok(enc.emit_repair_batch(500u, ptrs1_mut.data(), hdrs1.data(), enc_scr)));
            REQUIRE(is_ok(dec.add_repair_batch(hdrs1.data(), ptrs1.data(), sz1.data(), 500u, dec_scr)));
            REQUIRE(rec.seqs.empty());

            // Deliver survivor seq = 520, then drop [521, 1041).
            fill_packet(520u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(520u, pkt.data())));
            REQUIRE(is_ok(dec.add_source_packet(520u, pkt.data(), dec_scr)));
            for (uint64_t seq = 521u; seq < 1041u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }

            std::vector<RepairHeader> hdrs2(second_repairs);
            std::vector<std::vector<uint8_t>> reps2(second_repairs, std::vector<uint8_t>(rbytes));
            std::vector<uint8_t*> ptrs2_mut(second_repairs);
            std::vector<const uint8_t*> ptrs2(second_repairs);
            std::vector<size_t> sz2(second_repairs, rbytes);
            for (uint32_t i = 0u; i < second_repairs; ++i) {
                ptrs2_mut[i] = reps2[i].data();
                ptrs2[i] = reps2[i].data();
            }
            REQUIRE(is_ok(enc.emit_repair_batch(second_repairs, ptrs2_mut.data(), hdrs2.data(), enc_scr)));
            REQUIRE(is_ok(dec.add_repair_batch(hdrs2.data(), ptrs2.data(), sz2.data(), second_repairs, dec_scr)));

            REQUIRE(rec.seqs.size() == 1040u);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.unresolved_erasure_count() == 0u);
            for (uint64_t seq = 0u; seq < 1041u; ++seq) {
                REQUIRE(dec.has_source_packet(seq));
            }
        }
    }

    // 8b. Carbon #2 P0 #1a: Interior Hall-closed sub-block [100, 106) inside E = 1040 > 1024!
    {
        StreamConfig cfg{};
        cfg.window_size = 2048u;
        cfg.packet_bytes = 29u;
        cfg.parity_field = StreamParityField::GF16;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0x1A1100001A110000ull;
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        // Bridging repair over [0, 1040) (1040 unknowns > 1024), plus 6 staggered repairs inside [100, 106)!
        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        std::vector<uint8_t> rbuf;
        RepairHeader bridge{0u, 1040u, 0u, stream_repair_coord(0u, cfg.parity_field, 1u), fl, 0u};
        compute_oracle_repair(bridge, cfg.packet_bytes, cfg.parity_field, salt, rbuf);
        REQUIRE(is_ok(dec.add_repair_packet(bridge, rbuf.data(), rbuf.size(), dec_scr)));
        REQUIRE(rec.seqs.empty());

        // 3 staggered repairs on [100, 104) + 3 repairs on [100, 106) -> interior Hall block [100, 106)!
        for (uint32_t k = 0u; k < 6u; ++k) {
            const uint64_t hi = (k < 3u) ? 104u : 106u;
            RepairHeader h{100u, hi, k + 1u, stream_repair_coord(k + 1u, cfg.parity_field, 1u), fl, 0u};
            compute_oracle_repair(h, cfg.packet_bytes, cfg.parity_field, salt, rbuf);
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), rbuf.size(), dec_scr)));
        }
        REQUIRE(rec.seqs.size() == 6u);
        for (uint32_t k = 0u; k < 6u; ++k) {
            REQUIRE(rec.seqs[k] == 100u + k);
        }
    }

    // 8c. Astra-6.2 #2 P1 #1: W = 1025 same-coord repairs on [0, 1025) and [1, 1025) -> isolates 0!
    {
        StreamConfig cfg{};
        cfg.window_size = 1025u;
        cfg.packet_bytes = 37u;
        cfg.parity_field = StreamParityField::GF16;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0x1025102510251025ull;
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        const uint32_t same_coord = stream_repair_coord(0u, cfg.parity_field, 9u);
        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        RepairHeader ha{0u, 1025u, 0u, same_coord, fl, 0u};
        RepairHeader hb{1u, 1025u, 1u, same_coord, fl, 0u};
        std::vector<uint8_t> ra, rb;
        compute_oracle_repair(ha, cfg.packet_bytes, cfg.parity_field, salt, ra);
        compute_oracle_repair(hb, cfg.packet_bytes, cfg.parity_field, salt, rb);
        REQUIRE(is_ok(dec.add_repair_packet(ha, ra.data(), ra.size(), dec_scr)));
        REQUIRE(is_ok(dec.add_repair_packet(hb, rb.data(), rb.size(), dec_scr)));
        REQUIRE(rec.seqs.size() == 1u);
        REQUIRE(rec.seqs[0] == 0u);
        REQUIRE(dec.has_source_packet(0u));
    }

    // 8d. Astra-6.2 #2 P0 #1: Batch horizon jump with deg-1 singletons ([0, 1) and [256, 257)
    //     on a 256-slot ring, plus > max_eqs singletons in ONE batch)!
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 19u;
        cfg.parity_field = StreamParityField::GF16;
        cfg.decoder_history_windows = 1u;  // ring_cap = 256
        cfg.decoder_max_active_repairs = 16u;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0xD361D361D361D361ull;
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        const uint32_t n_sing = 40u;  // > max_eqs = 16 AND jumps horizon past 256!
        std::vector<RepairHeader> hdrs(n_sing);
        std::vector<std::vector<uint8_t>> rbufs(n_sing);
        std::vector<const uint8_t*> rptrs(n_sing);
        std::vector<size_t> rsizes(n_sing);
        for (uint32_t k = 0u; k < n_sing; ++k) {
            const uint64_t s = (k == 0u) ? 0u : ((k == 1u) ? 256u : (256u + static_cast<uint64_t>(k) * 16u));
            hdrs[k] = RepairHeader{s, s + 1u, k, stream_repair_coord(k, cfg.parity_field, 2u), fl, 0u};
            compute_oracle_repair(hdrs[k], cfg.packet_bytes, cfg.parity_field, salt, rbufs[k]);
            rptrs[k] = rbufs[k].data();
            rsizes[k] = rbufs[k].size();
        }
        REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), rptrs.data(), rsizes.data(), n_sing, dec_scr)));
        REQUIRE(rec.seqs.size() == n_sing);
        REQUIRE(rec.seqs[0] == 0u);
        REQUIRE(rec.seqs[1] == 256u);
    }

    // 8e. Carbon #2 P0 #2 & Astra-6.2 #2 P0 #2: Undersized scratch on add_source_packet
    //     MUST NOT corrupt state on retry!
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 25u;
        cfg.parity_field = StreamParityField::GF16;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        Workspace tiny_scr(64u);
        const uint64_t salt = 0x5C4A7C45C4A7C400ull;
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        std::vector<uint8_t> r0, r1;
        RepairHeader h0{0u, 3u, 0u, stream_repair_coord(0u, cfg.parity_field, 3u), fl, 0u};
        RepairHeader h1{0u, 3u, 1u, stream_repair_coord(1u, cfg.parity_field, 3u), fl, 0u};
        compute_oracle_repair(h0, cfg.packet_bytes, cfg.parity_field, salt, r0);
        compute_oracle_repair(h1, cfg.packet_bytes, cfg.parity_field, salt, r1);
        REQUIRE(is_ok(dec.add_repair_packet(h0, r0.data(), r0.size(), dec_scr)));
        REQUIRE(is_ok(dec.add_repair_packet(h1, r1.data(), r1.size(), dec_scr)));

        std::vector<uint8_t> pkt2(cfg.packet_bytes);
        fill_packet(2u, salt, pkt2.data(), cfg.packet_bytes);
        // Fail with tiny (64B) AND partial (3,072B: fits outer arrays, too small for Stage 3!)
        // scratch -> MUST leave seq=2 NOT marked known and equations uncorrupted!
        REQUIRE(dec.add_source_packet(2u, pkt2.data(), tiny_scr) == Status::WorkspaceTooSmall);
        REQUIRE(!dec.has_source_packet(2u));
        Workspace partial_scr(3072u);
        REQUIRE(dec.add_source_packet(2u, pkt2.data(), partial_scr) == Status::WorkspaceTooSmall);
        REQUIRE(!dec.has_source_packet(2u));
        // Retry with full scratch -> MUST cancel seq=2 cleanly and recover exact (0, 1)!
        REQUIRE(is_ok(dec.add_source_packet(2u, pkt2.data(), dec_scr)));
        REQUIRE(rec.seqs.size() == 2u);
        REQUIRE(rec.seqs[0] == 0u && rec.seqs[1] == 1u);
    }

    // 8f. Astra-6.2 #2 P0 #3: Non-monotonic recovery FIFO expiry compaction!
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 23u;
        cfg.parity_field = StreamParityField::GF16;
        cfg.decoder_history_windows = 1u;  // ring_cap = 256
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0xF1F0F1F0F1F0F1F0ull;
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws)));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        std::vector<uint8_t> r;
        // Recover 100 first, then recover 0 (non-monotonic FIFO: [100, 0]).
        RepairHeader h100{100u, 101u, 0u, stream_repair_coord(0u, cfg.parity_field, 4u), fl, 0u};
        compute_oracle_repair(h100, cfg.packet_bytes, cfg.parity_field, salt, r);
        REQUIRE(is_ok(dec.add_repair_packet(h100, r.data(), r.size(), dec_scr)));

        RepairHeader h0{0u, 1u, 1u, stream_repair_coord(1u, cfg.parity_field, 4u), fl, 0u};
        compute_oracle_repair(h0, cfg.packet_bytes, cfg.parity_field, salt, r);
        REQUIRE(is_ok(dec.add_repair_packet(h0, r.data(), r.size(), dec_scr)));
        REQUIRE(dec.pending_recovered_count() == 2u);

        // Advance horizon to seq = 256 -> min_retained_seq = 1 -> evicts 0 while 100 stays live!
        std::vector<uint8_t> pkt(cfg.packet_bytes);
        fill_packet(256u, salt, pkt.data(), cfg.packet_bytes);
        REQUIRE(is_ok(dec.add_source_packet(256u, pkt.data(), dec_scr)));
        REQUIRE(dec.pending_recovered_count() == 1u);

        uint64_t out_seq = 999u;
        std::vector<uint8_t> out_data(cfg.packet_bytes, 0xCCu);
        std::vector<uint8_t> ref100(cfg.packet_bytes);
        fill_packet(100u, salt, ref100.data(), cfg.packet_bytes);
        REQUIRE(dec.pop_recovered(&out_seq, out_data.data()));
        REQUIRE(out_seq == 100u);
        REQUIRE(std::memcmp(out_data.data(), ref100.data(), cfg.packet_bytes) == 0);
        // Second pop MUST return false (expired 0 was purged)!
        REQUIRE(!dec.pop_recovered(&out_seq, out_data.data()));
    }

    // 8g. Astra-6.2 #2 P0 #4: Reentrant mutating callback rejected cleanly; read-only allowed!
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 31u;
        cfg.parity_field = StreamParityField::GF16;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0x5EE475EE47000000ull;

        struct ReentrantCtx {
            StreamDecoder* dec;
            Workspace* scr;
            Workspace* ws;
            StreamConfig cfg;
            uint64_t salt;
            uint32_t calls;
        };
        StreamDecoder dec;
        ReentrantCtx rctx{&dec, &dec_scr, &dec_ws, cfg, salt, 0u};
        auto reentrant_cb = [](void* raw, uint64_t seq, const uint8_t* data, size_t S) noexcept {
            auto* c = static_cast<ReentrantCtx*>(raw);
            ++c->calls;
            // Read-only queries must succeed!
            REQUIRE(c->dec->has_source_packet(seq));
            std::vector<uint8_t> copy_buf(S);
            REQUIRE(is_ok(c->dec->copy_source_packet(seq, copy_buf.data())));
            REQUIRE(std::memcmp(copy_buf.data(), data, S) == 0);
            // Mutating reentrant calls must be rejected cleanly with InvalidArgument!
            REQUIRE(c->dec->add_source_packet(seq + 100u, data, *c->scr) == Status::InvalidArgument);
            REQUIRE(c->dec->reset(c->cfg, *c->ws) == Status::InvalidArgument);
        };
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(reentrant_cb, &rctx))));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        std::vector<uint8_t> r;
        RepairHeader h{5u, 6u, 0u, stream_repair_coord(0u, cfg.parity_field, 5u), fl, 0u};
        compute_oracle_repair(h, cfg.packet_bytes, cfg.parity_field, salt, r);
        REQUIRE(is_ok(dec.add_repair_packet(h, r.data(), r.size(), dec_scr)));
        REQUIRE(rctx.calls == 1u);
        REQUIRE(!dec.has_source_packet(105u));
    }

    // 8h. Carbon #2 P1 #3 & Astra-6.2 #2 P1 #5/#6:
    //     Exact-capacity Workspace::from_external across ALL 64 alignment offsets [0..63]
    //     WITHOUT +128 slack (default S = 1408 AND Astra's S=64, W=65, max_rep=73),
    //     plus transactional reset() preserving live decoder on failure!
    {
        StreamConfig configs[2]{};
        configs[0].window_size = 64u;
        configs[0].packet_bytes = 1408u;  // exact multiple of 64!
        configs[1].window_size = 65u;
        configs[1].packet_bytes = 64u;
        configs[1].decoder_max_active_repairs = 73u;

        for (const StreamConfig& c : configs) {
            const size_t req_ws = StreamDecoder::required_workspace_bytes(c);
            const size_t req_scr = StreamDecoder::required_scratch_bytes(c);
            std::vector<uint8_t> backing(req_ws + 128u);
            std::vector<uint8_t> scr_backing(req_scr + 128u);
            auto align64_ptr = [](uint8_t* p) noexcept -> uint8_t* {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
                return reinterpret_cast<uint8_t*>(align_up(addr, kWorkspaceAlignment));
            };
            uint8_t* ws_aligned = align64_ptr(backing.data());
            uint8_t* scr_aligned = align64_ptr(scr_backing.data());
            const uint64_t salt = 0x640FF5E700000000ull ^ c.window_size;
            const uint16_t fl = stream_parity_field_flags(c.parity_field);
            RepairHeader h0{0u, 3u, 0u, stream_repair_coord(0u, c.parity_field, 11u), fl, 0u};
            RepairHeader h1{0u, 3u, 1u, stream_repair_coord(1u, c.parity_field, 11u), fl, 0u};
            std::vector<uint8_t> r0, r1, p2(c.packet_bytes);
            compute_oracle_repair(h0, c.packet_bytes, c.parity_field, salt, r0);
            compute_oracle_repair(h1, c.packet_bytes, c.parity_field, salt, r1);
            fill_packet(2u, salt, p2.data(), c.packet_bytes);

            for (size_t off = 0u; off < 64u; ++off) {
                // (1) Unaligned external buffers at pointer offset `off` with exact size `req_ws`/`req_scr`:
                Workspace ptr_ws = Workspace::from_external(ws_aligned + off, req_ws);
                Workspace ptr_scr = Workspace::from_external(scr_aligned + off, req_scr);
                StreamDecoder d_ptr;
                REQUIRE(is_ok(d_ptr.reset(c, ptr_ws)));
                REQUIRE(is_ok(d_ptr.add_repair_packet(h0, r0.data(), r0.size(), ptr_scr)));
                REQUIRE(is_ok(d_ptr.add_repair_packet(h1, r1.data(), r1.size(), ptr_scr)));
                REQUIRE(is_ok(d_ptr.add_source_packet(2u, p2.data(), ptr_scr)));
                REQUIRE(d_ptr.has_source_packet(0u) && d_ptr.has_source_packet(1u));
                REQUIRE(ptr_ws.heap_allocations() == 0u);
                REQUIRE(ptr_scr.heap_allocations() == 0u);

                // (2) Exact remaining capacity (`remaining() == req_ws` and `req_scr`) after
                //     every `used() % 64` prefix 0..63 on BOTH persistent ws and scratch ws!
                Workspace ext_ws = Workspace::from_external(ws_aligned, req_ws + off);
                if (off > 0u) {
                    REQUIRE(ext_ws.alloc_bytes(off, 1u) != nullptr);
                }
                REQUIRE(ext_ws.used() == off);
                REQUIRE(ext_ws.remaining() == req_ws);

                Workspace ext_scr = Workspace::from_external(scr_aligned, req_scr + off);
                if (off > 0u) {
                    REQUIRE(ext_scr.alloc_bytes(off, 1u) != nullptr);
                }
                REQUIRE(ext_scr.used() == off);
                REQUIRE(ext_scr.remaining() == req_scr);

                StreamDecoder d;
                REQUIRE(is_ok(d.reset(c, ext_ws)));
                REQUIRE(d.initialized());
                REQUIRE(is_ok(d.add_repair_packet(h0, r0.data(), r0.size(), ext_scr)));
                REQUIRE(is_ok(d.add_repair_packet(h1, r1.data(), r1.size(), ext_scr)));
                REQUIRE(is_ok(d.add_source_packet(2u, p2.data(), ext_scr)));
                REQUIRE(d.has_source_packet(0u) && d.has_source_packet(1u));
                REQUIRE(ext_ws.heap_allocations() == 0u);
                REQUIRE(ext_scr.heap_allocations() == 0u);
            }
            // Verify failed reset() preserves live decoder state!
            Workspace live_ws(req_ws);
            Workspace live_scr(req_scr);
            StreamDecoder live_dec;
            REQUIRE(is_ok(live_dec.reset(c, live_ws)));
            std::vector<uint8_t> p0(c.packet_bytes, 0x42u);
            REQUIRE(is_ok(live_dec.add_source_packet(7u, p0.data(), live_scr)));
            REQUIRE(live_dec.has_source_packet(7u));

            Workspace tiny(32u);
            REQUIRE(live_dec.reset(c, tiny) == Status::WorkspaceTooSmall);
            REQUIRE(live_dec.initialized());
            REQUIRE(live_dec.has_source_packet(7u));

            StreamConfig bad = c;
            bad.window_size = 4u;
            REQUIRE(live_dec.reset(bad, live_ws) == Status::InvalidArgument);
            REQUIRE(live_dec.initialized());
            REQUIRE(live_dec.has_source_packet(7u));
        }
    }

    // 8i. Astra-6.2 #2 P1 #2 & Carbon #2 P1 #4: Duplicate flood into small max_eqs = 16
    //     over 1025 unknowns must NOT fill pool or falsely bump singular_holds!
    {
        StreamConfig cfg{};
        cfg.window_size = 1025u;
        cfg.packet_bytes = 17u;
        cfg.parity_field = StreamParityField::GF16;
        cfg.decoder_max_active_repairs = 16u;
        cfg.verify_wire_consistency = true;  // Opt-in strict all-known window verification!
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0xD00FD00FD00FD00Full;
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws)));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        RepairHeader dup_h{0u, 1025u, 0u, stream_repair_coord(0u, cfg.parity_field, 6u), fl, 0u};
        std::vector<uint8_t> dup_r;
        compute_oracle_repair(dup_h, cfg.packet_bytes, cfg.parity_field, salt, dup_r);
        for (uint32_t k = 0u; k < 32u; ++k) {
            REQUIRE(is_ok(dec.add_repair_packet(dup_h, dup_r.data(), dup_r.size(), dec_scr)));
        }
        REQUIRE(dec.active_equation_count() == 1u);
        REQUIRE(dec.stats().singular_holds == 0u);

        // Subsequent singleton MUST still succeed cleanly!
        RepairHeader sing_h{42u, 43u, 1u, stream_repair_coord(1u, cfg.parity_field, 6u), fl, 0u};
        std::vector<uint8_t> sing_r;
        compute_oracle_repair(sing_h, cfg.packet_bytes, cfg.parity_field, salt, sing_r);
        REQUIRE(is_ok(dec.add_repair_packet(sing_h, sing_r.data(), sing_r.size(), dec_scr)));
        REQUIRE(dec.has_source_packet(42u));
    }

    // 8j. Astra-6.2 #2 P1 #3 & P2 #1: Overdetermined inconsistency detection (0 = nonzero)
    //     + unknown RepairHeader flags & nonzero reserved rejection!
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 19u;
        cfg.parity_field = StreamParityField::GF16;
        cfg.verify_wire_consistency = true;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0xBAD0BAD0BAD0BAD0ull;
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws)));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        RepairHeader h0{0u, 2u, 0u, 128u, fl, 0u};
        RepairHeader h1{0u, 3u, 1u, 132u, fl, 0u};
        RepairHeader h2{1u, 3u, 2u, 160u, fl, 0u};  // linearly dependent on h0, h1!
        std::vector<uint8_t> r0, r1, r2;
        compute_oracle_repair(h0, cfg.packet_bytes, cfg.parity_field, salt, r0);
        compute_oracle_repair(h1, cfg.packet_bytes, cfg.parity_field, salt, r1);
        compute_oracle_repair(h2, cfg.packet_bytes, cfg.parity_field, salt, r2);

        // Reject unknown flags bit & nonzero reserved.
        RepairHeader bad_fl = h0;
        bad_fl.flags = 0x0002u;
        REQUIRE(dec.add_repair_packet(bad_fl, r0.data(), r0.size(), dec_scr) == Status::InvalidArgument);
        RepairHeader bad_res = h0;
        bad_res.reserved = 1u;
        REQUIRE(dec.add_repair_packet(bad_res, r0.data(), r0.size(), dec_scr) == Status::InvalidArgument);

        // Feed h0, h1, then a CORRUPTED dependent h2 (flip 1 byte!) -> MUST return InvalidArgument
        // AND roll back the bad h2 so retransmitting valid h2 succeeds (Astra P1 #4)!
        REQUIRE(is_ok(dec.add_repair_packet(h0, r0.data(), r0.size(), dec_scr)));
        REQUIRE(is_ok(dec.add_repair_packet(h1, r1.data(), r1.size(), dec_scr)));
        std::vector<uint8_t> r2_bad = r2;
        r2_bad[0] ^= 0xFFu;
        REQUIRE(dec.add_repair_packet(h2, r2_bad.data(), r2_bad.size(), dec_scr) ==
                Status::InvalidArgument);
        REQUIRE(dec.active_equation_count() == 2u);

        // Retransmitting the valid dependent h2 (`[1, 3)`) MUST succeed cleanly AND be retained
        // (`active_equation_count() == 3u`, BUG-06: h2 has later first unknown than h0/h1 so it
        // survives eviction of seq 0!), and repair 185 solves (0,1,2)!
        REQUIRE(is_ok(dec.add_repair_packet(h2, r2.data(), r2.size(), dec_scr)));
        REQUIRE(dec.active_equation_count() == 3u);

        // Also test corrupted duplicate rejection!
        std::vector<uint8_t> r0_bad = r0;
        r0_bad[0] ^= 0x01u;
        REQUIRE(dec.add_repair_packet(h0, r0_bad.data(), r0_bad.size(), dec_scr) ==
                Status::InvalidArgument);

        RepairHeader h3{1u, 3u, 3u, 185u, fl, 0u};
        std::vector<uint8_t> r3;
        compute_oracle_repair(h3, cfg.packet_bytes, cfg.parity_field, salt, r3);
        REQUIRE(is_ok(dec.add_repair_packet(h3, r3.data(), r3.size(), dec_scr)));
        REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1u) && dec.has_source_packet(2u));
        REQUIRE(dec.active_equation_count() == 0u);

        // Also verify Schur dependent-row inconsistency rejection & corrected retransmission
        // in BOTH GF16 and GF32 (Astra P1 #4)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig sc{};
            sc.window_size = 1025u;
            sc.packet_bytes = 24u;
            sc.parity_field = field;
            sc.verify_wire_consistency = true;
            Workspace sws(StreamDecoder::required_workspace_bytes(sc));
            Workspace sscr(StreamDecoder::required_scratch_bytes(sc));
            StreamDecoder sdec;
            const uint64_t ssalt = 0x5C48BAD000000000ull ^ static_cast<uint64_t>(field);
            RecoveryRecorder srec{ssalt, sc.packet_bytes, {}, {}};
            REQUIRE(is_ok(sdec.reset(sc, sws, StreamRecoverCallback(&RecoveryRecorder::callback, &srec))));

            const uint16_t sfl = stream_parity_field_flags(field);
            // 1023 repairs on [0, 1025) + 2 repairs on [1, 1026) -> 1025 eqs on 1026 unknowns.
            // Adding a 3rd repair on [1, 1026) at coord 160? Use Astra's dependent structure:
            // 1024 repairs on [0, 1025) + 1 repair on [0, 1026) -> 1025 eqs on 1026 unknowns (rank 1025).
            // Wait: 1023 repairs on [0, 1025) + 3 repairs on [0, 1026) = 1026 eqs on 1026 -> full rank!
            // To make a guaranteed dependent Schur row: 1024 repairs on [0, 1025) + 2 repairs on [1024, 1026)
            // -> 1026 eqs on 1026 unknowns; instead send 1024 on [0, 1025) + 2 on [1024, 1026) + 1 bad 3rd
            // on [1024, 1026) in ONE batch? Even cleaner: 1024 on [0, 1025) + Astra's rank-2 triple
            // {h0:[1024,1026)@128, h1:[1024,1027)@132, h2:[1025,1027)@160} -> exact rank-2 on {1024,1025,1026}!
            //Wait: check GF16/GF32! Even simpler: 1024 rows on [0, 1025) + 1 row on [0, 1025)? No, that's dense 1025!
            // Use 1024 rows on [0, 1025) + 1 row on [1, 1026) at x_a + 1 row on [1, 1026) at x_b (full rank 1026),
            // OR 1023 rows on [0, 1025) + 2 rows on [0, 1025) at x_1023, x_1024? No, use 1024 rows on [0, 1025),
            // 1 row on [1024, 1026) at x_1, 1 row on [1024, 1026) at x_2 -> solves 1026; to create a dependent row
            // BEFORE solving, feed 1024 rows on [0, 1025) + 2 rows on [0, 1026) -> rank 1026, AND a 3rd row on
            // [0, 1026) with corrupted payload in the SAME call (so 1024 R1 + 3 R2 on k2=2 -> rank=2 < m2=3)!
            const uint32_t d_r1 = 1024u;
            std::vector<RepairHeader> bhdrs(d_r1);
            std::vector<std::vector<uint8_t>> breps(d_r1);
            std::vector<const uint8_t*> bptrs(d_r1);
            std::vector<size_t> bsz(d_r1);
            for (uint32_t k = 0u; k < d_r1; ++k) {
                bhdrs[k] = RepairHeader{0u, 1025u, k, stream_repair_coord(k, field, 33u), sfl, 0u};
                compute_oracle_repair(bhdrs[k], sc.packet_bytes, field, ssalt, breps[k]);
                bptrs[k] = breps[k].data();
                bsz[k] = breps[k].size();
            }
            REQUIRE(is_ok(sdec.add_repair_batch(bhdrs.data(), bptrs.data(), bsz.data(), d_r1, sscr)));
            REQUIRE(srec.seqs.empty());
            REQUIRE(sdec.active_equation_count() == d_r1);

            // Feed 3 repairs on [1, 1026) in ONE batch (k2 = 2, m2 = 3 -> 1 dependent Schur row!)
            // with the 3rd corrupted -> MUST return InvalidArgument, publish 0 packets, and roll back all 3!
            RepairHeader sh[3]{};
            std::vector<uint8_t> sr[3];
            for (uint32_t k = 0u; k < 3u; ++k) {
                sh[k] = RepairHeader{1u, 1026u, d_r1 + k, stream_repair_coord(d_r1 + k, field, 33u), sfl, 0u};
                compute_oracle_repair(sh[k], sc.packet_bytes, field, ssalt, sr[k]);
            }
            std::vector<uint8_t> sr2_bad = sr[2];
            sr2_bad[0] ^= 0xAAu;
            const uint8_t* bad_ptrs[3] = {sr[0].data(), sr[1].data(), sr2_bad.data()};
            const size_t bad_sz[3] = {sr[0].size(), sr[1].size(), sr2_bad.size()};
            REQUIRE(sdec.add_repair_batch(sh, bad_ptrs, bad_sz, 3u, sscr) == Status::InvalidArgument);
            REQUIRE(srec.seqs.empty());
            REQUIRE(sdec.active_equation_count() == d_r1);

            // Retransmitting the valid 3 repairs MUST succeed and recover all 1,026 packets!
            const uint8_t* ok_ptrs[3] = {sr[0].data(), sr[1].data(), sr[2].data()};
            const size_t ok_sz[3] = {sr[0].size(), sr[1].size(), sr[2].size()};
            REQUIRE(is_ok(sdec.add_repair_batch(sh, ok_ptrs, ok_sz, 3u, sscr)));
            REQUIRE(srec.seqs.size() == 1026u);
            REQUIRE(sdec.active_equation_count() == 0u);
        }
    }

    // 8k. Astra-6.2 #2 P2 #3: Parallel chunk transforms with L >= 4096 (odd S = 16385)!
    {
        ThreadPool pool(4u);
        ParallelForFn pfn = pool.parallel_for_fn();
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 512u;
            cfg.packet_bytes = 16385u;  // L = 8193 (GF16) or 4097 (GF32) >= 4096!
            cfg.parity_field = field;
            cfg.key_seed = 16385u;

            Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamDecoder dec;
            const uint64_t salt = 0x1638500000000000ull ^ static_cast<uint64_t>(field);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
            REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t seq = 0u; seq < 512u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if (seq < 300u || seq >= 320u) {
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr, pfn)));
                }
            }
            const size_t rbytes = enc.repair_wire_bytes();
            std::vector<RepairHeader> hdrs(20u);
            std::vector<std::vector<uint8_t>> reps(20u, std::vector<uint8_t>(rbytes));
            std::vector<uint8_t*> p_mut(20u);
            std::vector<const uint8_t*> p_ro(20u);
            std::vector<size_t> sz(20u, rbytes);
            for (uint32_t k = 0u; k < 20u; ++k) {
                p_mut[k] = reps[k].data();
                p_ro[k] = reps[k].data();
            }
            REQUIRE(is_ok(enc.emit_repair_batch(20u, p_mut.data(), hdrs.data(), enc_scr, pfn)));
            REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), p_ro.data(), sz.data(), 20u, dec_scr, pfn)));
            REQUIRE(rec.seqs.size() == 20u);
            REQUIRE(dec.stats().stage1_chunk_cancellations > 0u);
            REQUIRE(dec.stats().stage2_chunk_cancellations > 0u);
        }
    }

    // 8l. Astra-6.2 Sign-off P0 #1: Full-rank 2,050-packet wide multi-block staircase
    //     (1024 on [0,1025) + 1024 on [1025,2050) + 2 bridges [1023,1026)@40000 & [1024,1027)@40001)
    //     in BOTH GF16 and GF32, plus 2 lightly overlapping large blocks [0,1025) & [1024,2049)!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 1025u;
        cfg.packet_bytes = 27u;
        cfg.parity_field = field;
        cfg.decoder_history_windows = 2u;  // ring_cap = 4096 >= 2050
        cfg.decoder_max_active_repairs = 2100u;

        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t ws_allocs0 = dec_ws.heap_allocations();
        const uint64_t scr_allocs0 = dec_scr.heap_allocations();
        const uint64_t salt = 0x2050205000000000ull ^ static_cast<uint64_t>(field);
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        const uint16_t fl = stream_parity_field_flags(field);
        const uint32_t base_c = (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : 32768u;
        const uint32_t bridge0_c = (field == StreamParityField::GF32) ? (kStreamGf32AnchorBit + 7232u) : 40000u;
        const uint32_t bridge1_c = (field == StreamParityField::GF32) ? (kStreamGf32AnchorBit + 7233u) : 40001u;

        std::vector<RepairHeader> hdrs(2048u);
        std::vector<std::vector<uint8_t>> reps(2048u);
        std::vector<const uint8_t*> ptrs(2048u);
        std::vector<size_t> sizes(2048u);
        for (uint32_t k = 0u; k < 1024u; ++k) {
            hdrs[k] = RepairHeader{0u, 1025u, k, base_c + k, fl, 0u};
            compute_oracle_repair(hdrs[k], cfg.packet_bytes, field, salt, reps[k]);
            ptrs[k] = reps[k].data();
            sizes[k] = reps[k].size();

            hdrs[1024u + k] = RepairHeader{1025u, 2050u, 1024u + k, base_c + k, fl, 0u};
            compute_oracle_repair(hdrs[1024u + k], cfg.packet_bytes, field, salt, reps[1024u + k]);
            ptrs[1024u + k] = reps[1024u + k].data();
            sizes[1024u + k] = reps[1024u + k].size();
        }
        REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), ptrs.data(), sizes.data(), 2048u, dec_scr)));
        REQUIRE(rec.seqs.empty());
        REQUIRE(dec.active_equation_count() == 2048u);

        RepairHeader b0{1023u, 1026u, 2048u, bridge0_c, fl, 0u};
        RepairHeader b1{1024u, 1027u, 2049u, bridge1_c, fl, 0u};
        std::vector<uint8_t> rb0, rb1;
        compute_oracle_repair(b0, cfg.packet_bytes, field, salt, rb0);
        compute_oracle_repair(b1, cfg.packet_bytes, field, salt, rb1);

        REQUIRE(is_ok(dec.add_repair_packet(b0, rb0.data(), rb0.size(), dec_scr)));
        REQUIRE(rec.seqs.empty());
        REQUIRE(is_ok(dec.add_repair_packet(b1, rb1.data(), rb1.size(), dec_scr)));
        REQUIRE(rec.seqs.size() == 2050u);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(dec.unresolved_erasure_count() == 0u);
        REQUIRE(dec_ws.heap_allocations() == ws_allocs0);
        REQUIRE(dec_scr.heap_allocations() == scr_allocs0);

        // Also test 2 lightly overlapping large blocks ([0,1025) & [1024,2049), sharing col 1024) + 1 bridge!
        dec_ws.reset();
        dec_scr.reset();
        RecoveryRecorder rec2{salt ^ 1u, cfg.packet_bytes, {}, {}};
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec2))));
        for (uint32_t k = 0u; k < 1024u; ++k) {
            hdrs[k] = RepairHeader{0u, 1025u, k, base_c + k, fl, 0u};
            compute_oracle_repair(hdrs[k], cfg.packet_bytes, field, salt ^ 1u, reps[k]);
            ptrs[k] = reps[k].data();
            sizes[k] = reps[k].size();

            hdrs[1024u + k] = RepairHeader{1024u, 2049u, 1024u + k, base_c + k, fl, 0u};
            compute_oracle_repair(hdrs[1024u + k], cfg.packet_bytes, field, salt ^ 1u, reps[1024u + k]);
            ptrs[1024u + k] = reps[1024u + k].data();
            sizes[1024u + k] = reps[1024u + k].size();
        }
        REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), ptrs.data(), sizes.data(), 2048u, dec_scr)));
        REQUIRE(rec2.seqs.empty());
        RepairHeader ov_b{1023u, 1026u, 2048u, bridge0_c, fl, 0u};
        std::vector<uint8_t> rov;
        compute_oracle_repair(ov_b, cfg.packet_bytes, field, salt ^ 1u, rov);
        REQUIRE(is_ok(dec.add_repair_packet(ov_b, rov.data(), rov.size(), dec_scr)));
        REQUIRE(rec2.seqs.size() == 2049u);
        REQUIRE(dec.active_equation_count() == 0u);

        // Astra-6.2 Final P0 #2: Enclosing 1,025-row group on [0, 2050) MUST NOT block
        // multi-block Schur from selecting the two 1,024-row blocks ([0,1025) & [1025,2050))!
        // Use sparse non-zero source packets (6 non-zero payloads across both blocks) so
        // oracle generation is < 1 ms while exercising exact non-trivial payload recovery!
        StreamConfig enc_cfg{};
        enc_cfg.window_size = 2050u;
        enc_cfg.packet_bytes = 27u;
        enc_cfg.parity_field = field;
        enc_cfg.decoder_history_windows = 2u;  // ring_cap = 8192
        enc_cfg.decoder_max_active_repairs = 4096u;
        Workspace ews(StreamDecoder::required_workspace_bytes(enc_cfg));
        Workspace escr(StreamDecoder::required_scratch_bytes(enc_cfg));

        const uint64_t nz_seqs[6] = {0u, 512u, 1024u, 1025u, 1536u, 2049u};
        const uint64_t esalt = salt ^ 0xE0C105E0ull;
        std::vector<uint8_t> nz_pkts[6];
        for (int k = 0; k < 6; ++k) {
            nz_pkts[k].resize(enc_cfg.packet_bytes);
            fill_packet(nz_seqs[k], esalt, nz_pkts[k].data(), enc_cfg.packet_bytes);
        }
        auto compute_sparse_repair = [&](const RepairHeader& h,
                                         std::vector<uint8_t>& out_wire) {
            const uint32_t q_cnt = stream_plane_count(field);
            const size_t l_b = stream_plane_bytes(enc_cfg.packet_bytes, field);
            out_wire.assign(static_cast<size_t>(q_cnt) * l_b, 0u);
            for (int k = 0; k < 6; ++k) {
                const uint64_t s = nz_seqs[k];
                if (s < h.win_start || s >= h.win_end_exclusive) {
                    continue;
                }
                if (field == StreamParityField::GF16) {
                    const uint16_t coeff = gf16_inv_log(
                        gf16_add(omega16(static_cast<uint16_t>(h.repair_coord)),
                                 stream_source_elem_gf16(s)));
                    for (size_t b = 0u; b < l_b; ++b) {
                        const uint8_t d0 = (b < enc_cfg.packet_bytes) ? nz_pkts[k][b] : 0u;
                        const uint8_t d1 =
                            (l_b + b < enc_cfg.packet_bytes) ? nz_pkts[k][l_b + b] : 0u;
                        const uint16_t prod = gf16_mul_log(gf16_pack(d0, d1), coeff);
                        out_wire[b] ^= gf16_lo(prod);
                        out_wire[l_b + b] ^= gf16_hi(prod);
                    }
                } else {
                    const uint32_t coeff = gf32_inv(
                        gf32_add(omega32(h.repair_coord), stream_source_elem_gf32(s)));
                    for (size_t b = 0u; b < l_b; ++b) {
                        uint32_t sym = 0u;
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            const size_t idx = static_cast<size_t>(q) * l_b + b;
                            if (idx < enc_cfg.packet_bytes) {
                                sym |= static_cast<uint32_t>(nz_pkts[k][idx]) << (q * 8u);
                            }
                        }
                        const uint32_t prod = gf32_mul(sym, coeff);
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            out_wire[static_cast<size_t>(q) * l_b + b] ^=
                                static_cast<uint8_t>((prod >> (q * 8u)) & 0xFFu);
                        }
                    }
                }
            }
        };

        struct SparseRec {
            size_t S;
            const uint64_t* nz_s;
            const std::vector<uint8_t>* nz_p;
            uint32_t count;
            static void cb(void* ctx, uint64_t seq, const uint8_t* data, size_t n) noexcept {
                auto* sr = static_cast<SparseRec*>(ctx);
                REQUIRE(n == sr->S);
                int match = -1;
                for (int k = 0; k < 6; ++k) {
                    if (sr->nz_s[k] == seq) {
                        match = k;
                        break;
                    }
                }
                if (match >= 0) {
                    REQUIRE(std::memcmp(data, sr->nz_p[match].data(), n) == 0);
                } else {
                    for (size_t i = 0u; i < n; ++i) {
                        REQUIRE(data[i] == 0u);
                    }
                }
                ++sr->count;
            }
        } srec{enc_cfg.packet_bytes, nz_seqs, nz_pkts, 0u};

        StreamDecoder edec;
        REQUIRE(is_ok(edec.reset(enc_cfg, ews, StreamRecoverCallback(&SparseRec::cb, &srec))));

        // Admit 1,025 distinct repairs on [0, 2050) first!
        const uint32_t enc_c0 = (field == StreamParityField::GF32) ? (kStreamGf32AnchorBit + 12232u) : 45000u;
        std::vector<RepairHeader> ehdrs(1025u);
        std::vector<std::vector<uint8_t>> ereps(1025u);
        std::vector<const uint8_t*> eptrs(1025u);
        std::vector<size_t> esz(1025u);
        for (uint32_t k = 0u; k < 1025u; ++k) {
            ehdrs[k] = RepairHeader{0u, 2050u, k, enc_c0 + k, fl, 0u};
            compute_sparse_repair(ehdrs[k], ereps[k]);
            eptrs[k] = ereps[k].data();
            esz[k] = ereps[k].size();
        }
        REQUIRE(is_ok(edec.add_repair_batch(ehdrs.data(), eptrs.data(), esz.data(), 1025u, escr)));
        REQUIRE(srec.count == 0u);
        REQUIRE(edec.active_equation_count() == 1025u);

        // Now submit the exact 2,048 private rows + 2 bridges -> MUST recover all 2,050 packets bit-exact!
        std::vector<RepairHeader> phdrs(2050u);
        std::vector<std::vector<uint8_t>> preps(2050u);
        std::vector<const uint8_t*> pptrs(2050u);
        std::vector<size_t> psz(2050u);
        for (uint32_t k = 0u; k < 1024u; ++k) {
            phdrs[k] = RepairHeader{0u, 1025u, 1025u + k, base_c + k, fl, 0u};
            compute_sparse_repair(phdrs[k], preps[k]);
            pptrs[k] = preps[k].data();
            psz[k] = preps[k].size();

            phdrs[1024u + k] = RepairHeader{1025u, 2050u, 2049u + k, base_c + k, fl, 0u};
            compute_sparse_repair(phdrs[1024u + k], preps[1024u + k]);
            pptrs[1024u + k] = preps[1024u + k].data();
            psz[1024u + k] = preps[1024u + k].size();
        }
        phdrs[2048u] = RepairHeader{1023u, 1026u, 3073u, bridge0_c, fl, 0u};
        compute_sparse_repair(phdrs[2048u], preps[2048u]);
        pptrs[2048u] = preps[2048u].data();
        psz[2048u] = preps[2048u].size();

        phdrs[2049u] = RepairHeader{1024u, 1027u, 3074u, bridge1_c, fl, 0u};
        compute_sparse_repair(phdrs[2049u], preps[2049u]);
        pptrs[2049u] = preps[2049u].data();
        psz[2049u] = preps[2049u].size();

        REQUIRE(is_ok(edec.add_repair_batch(phdrs.data(), pptrs.data(), psz.data(), 2050u, escr)));
        REQUIRE(srec.count == 2050u);
        REQUIRE(edec.active_equation_count() == 0u);
    }

    // 8m. Astra-6.2 Sign-off P0 #1/#2, P1 #3, P2 #1/#3: Contradiction MUST NOT publish disputed
    //     packet (peel, connected cascade, dense Cauchy), dense counter unchanged on reject,
    //     future bad-padding repair MUST NOT evict committed state, and source-driven pre-eviction
    //     Stage 3 drain verified via RREF pivot count!
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 2u;
        cfg.parity_field = StreamParityField::GF16;
        cfg.decoder_history_windows = 1u;  // ring_cap = 256
        cfg.verify_wire_consistency = true;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

        struct LogRec {
            std::vector<uint64_t> seqs;
            static void cb(void* ctx, uint64_t seq, const uint8_t*, size_t) noexcept {
                static_cast<LogRec*>(ctx)->seqs.push_back(seq);
            }
        } log_rec{};

        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&LogRec::cb, &log_rec))));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        // Exact P0 #2 repro: two conflicting singletons for seq=10 (coords 128, 132), wire {1,0} & {0,0}.
        RepairHeader ch[2] = {
            RepairHeader{10u, 11u, 0u, 128u, fl, 0u},
            RepairHeader{10u, 11u, 1u, 132u, fl, 0u},
        };
        const uint8_t w_bad[2] = {1u, 0u};
        const uint8_t w_zero[2] = {0u, 0u};
        const uint8_t* cptrs[2] = {w_bad, w_zero};
        const size_t csz[2] = {2u, 2u};
        REQUIRE(dec.add_repair_batch(ch, cptrs, csz, 2u, dec_scr) == Status::InvalidArgument);
        REQUIRE(log_rec.seqs.empty());
        REQUIRE(!dec.has_source_packet(10u));
        REQUIRE(dec.pending_recovered_count() == 0u);
        uint64_t pop_s = 999u;
        uint8_t pop_d[2] = {0xAAu, 0xAAu};
        REQUIRE(!dec.pop_recovered(&pop_s, pop_d));
        REQUIRE(dec.active_equation_count() == 0u);

        // Verified prior recovery in SAME batch (seq=0 before conflicting seq=10 pair) IS preserved!
        RepairHeader ch3[3] = {
            RepairHeader{0u, 1u, 0u, 144u, fl, 0u},
            RepairHeader{10u, 11u, 1u, 128u, fl, 0u},
            RepairHeader{10u, 11u, 2u, 132u, fl, 0u},
        };
        const uint8_t* cptrs3[3] = {w_zero, w_bad, w_zero};
        const size_t csz3[3] = {2u, 2u, 2u};
        REQUIRE(dec.add_repair_batch(ch3, cptrs3, csz3, 3u, dec_scr) == Status::InvalidArgument);
        REQUIRE(log_rec.seqs.size() == 1u && log_rec.seqs[0] == 0u);
        REQUIRE(dec.has_source_packet(0u));
        REQUIRE(!dec.has_source_packet(10u));
        REQUIRE(dec.pending_recovered_count() == 1u);
        REQUIRE(dec.pop_recovered(&pop_s, pop_d));
        REQUIRE(pop_s == 0u && pop_d[0] == 0u && pop_d[1] == 0u);
        REQUIRE(!dec.pop_recovered(&pop_s, pop_d));
        REQUIRE(dec.active_equation_count() == 0u);

        // Dense Cauchy contradiction: 3 repairs on [20, 22) where 3rd contradicts -> 0 packets published
        // AND stage3_dense_cauchy_solves MUST NOT increment (P2 #1)!
        const uint64_t dense_before = dec.stats().stage3_dense_cauchy_solves;
        RepairHeader dh[3] = {
            RepairHeader{20u, 22u, 10u, 128u, fl, 0u},
            RepairHeader{20u, 22u, 11u, 129u, fl, 0u},
            RepairHeader{20u, 22u, 12u, 130u, fl, 0u},
        };
        const uint8_t* dptrs[3] = {w_zero, w_zero, w_bad};
        const size_t dsz[3] = {2u, 2u, 2u};
        REQUIRE(dec.add_repair_batch(dh, dptrs, dsz, 3u, dec_scr) == Status::InvalidArgument);
        REQUIRE(log_rec.seqs.size() == 1u);
        REQUIRE(dec.stats().stage3_dense_cauchy_solves == dense_before);
        REQUIRE(!dec.has_source_packet(20u));
        REQUIRE(!dec.has_source_packet(21u));
        REQUIRE(dec.pending_recovered_count() == 0u);
        REQUIRE(dec.active_equation_count() == 0u);

        // Astra-6.2 Final P0 #1: Connected peeling cascade MUST NOT publish bad singleton OR block
        // corrected retry! (2 committed zero rows on [30, 33)@128,129; batch [zero seq=32, bad seq=31])
        RepairHeader c0{30u, 33u, 30u, 128u, fl, 0u};
        RepairHeader c1{30u, 33u, 31u, 129u, fl, 0u};
        REQUIRE(is_ok(dec.add_repair_packet(c0, w_zero, 2u, dec_scr)));
        REQUIRE(is_ok(dec.add_repair_packet(c1, w_zero, 2u, dec_scr)));
        REQUIRE(dec.active_equation_count() == 2u);

        RepairHeader mix_h[2] = {
            RepairHeader{32u, 33u, 32u, 140u, fl, 0u},
            RepairHeader{31u, 32u, 33u, 141u, fl, 0u},
        };
        const uint8_t* mix_bad_p[2] = {w_zero, w_bad};
        const size_t mix_sz[2] = {2u, 2u};
        const uint64_t rec_cnt_before = dec.stats().packets_recovered;
        REQUIRE(dec.add_repair_batch(mix_h, mix_bad_p, mix_sz, 2u, dec_scr) ==
                Status::InvalidArgument);
        REQUIRE(log_rec.seqs.size() == 1u);  // Neither seq=31 nor seq=32 published!
        REQUIRE(dec.pending_recovered_count() == 0u);
        REQUIRE(dec.stats().packets_recovered == rec_cnt_before);
        REQUIRE(!dec.has_source_packet(30u) && !dec.has_source_packet(31u) &&
                !dec.has_source_packet(32u));
        REQUIRE(dec.active_equation_count() == 2u);  // Committed [30, 33) rows intact!

        // Retrying with corrected zero singletons MUST succeed and recover exact (30, 31, 32)!
        const uint8_t* mix_ok_p[2] = {w_zero, w_zero};
        REQUIRE(is_ok(dec.add_repair_batch(mix_h, mix_ok_p, mix_sz, 2u, dec_scr)));
        REQUIRE(log_rec.seqs.size() == 4u);
        REQUIRE(dec.has_source_packet(30u) && dec.has_source_packet(31u) &&
                dec.has_source_packet(32u));
        REQUIRE(dec.active_equation_count() == 0u);

        // Source-driven pre-eviction Stage 3 drain (P1 #3 & P2 #3): 2 overlapping underdetermined
        // RREF rows on [1, 3) & [1, 4) -> add_source_packet(260) runs pre-eviction Stage 3 drain
        // (verified via stage3_staircase_pivots increment) before retiring both!
        RepairHeader hold_h0{1u, 3u, 40u, 140u, fl, 0u};
        RepairHeader hold_h1{1u, 4u, 41u, 141u, fl, 0u};
        REQUIRE(is_ok(dec.add_repair_packet(hold_h0, w_zero, 2u, dec_scr)));
        REQUIRE(is_ok(dec.add_repair_packet(hold_h1, w_zero, 2u, dec_scr)));
        REQUIRE(dec.active_equation_count() == 2u);
        const uint64_t pivots_before = dec.stats().stage3_staircase_pivots;
        const uint8_t s260[2] = {0x11u, 0x22u};
        REQUIRE(is_ok(dec.add_source_packet(260u, s260, dec_scr)));
        REQUIRE(dec.stats().stage3_staircase_pivots > pivots_before);
        REQUIRE(dec.has_source_packet(260u));
        REQUIRE(dec.active_equation_count() == 0u);

        // Astra-6.2 Final P1 #3: Rejected future repair with invalid padding MUST NOT advance
        // horizon or evict committed [0, 2)!
        StreamConfig hcfg{};
        hcfg.window_size = 64u;
        hcfg.packet_bytes = 1u;
        hcfg.parity_field = StreamParityField::GF16;
        hcfg.decoder_history_windows = 1u;  // ring_cap = 256
        Workspace hws(StreamDecoder::required_workspace_bytes(hcfg));
        Workspace hscr(StreamDecoder::required_scratch_bytes(hcfg));
        StreamDecoder hdec;
        REQUIRE(is_ok(hdec.reset(hcfg, hws)));

        RepairHeader h_keep{0u, 2u, 0u, 128u, fl, 0u};
        REQUIRE(is_ok(hdec.add_repair_packet(h_keep, w_zero, 2u, hscr)));
        REQUIRE(hdec.active_equation_count() == 1u);

        // Submit future bad-padding singleton [260, 261) at coord 388, wire {0, 150} -> 0x0100!
        RepairHeader h_future_bad{260u, 261u, 1u, 388u, fl, 0u};
        const uint8_t bad_pad_f[2] = {0u, 150u};
        REQUIRE(hdec.add_repair_packet(h_future_bad, bad_pad_f, 2u, hscr) ==
                Status::InvalidArgument);
        REQUIRE(hdec.active_equation_count() == 1u);

        // Undersized scratch on future evicting repair MUST also return WorkspaceTooSmall BEFORE
        // advancing horizon or evicting [0, 2)!
        Workspace tiny_scr(4096u);
        REQUIRE(hdec.add_repair_packet(h_future_bad, w_zero, 2u, tiny_scr) ==
                Status::WorkspaceTooSmall);
        REQUIRE(hdec.active_equation_count() == 1u);

        // Prove [0, 2) was NOT evicted and horizon stayed at <= 1: second repair on [0, 2) solves (0, 1)!
        RepairHeader h_keep2{0u, 2u, 2u, 129u, fl, 0u};
        REQUIRE(is_ok(hdec.add_repair_packet(h_keep2, w_zero, 2u, hscr)));
        REQUIRE(hdec.has_source_packet(0u) && hdec.has_source_packet(1u));
        REQUIRE(hdec.active_equation_count() == 0u);

        // Wide connected peeling cascade contradiction (E = 1025 > rref_limit):
        // 1,024 committed zero rows on [0, 1025) + tentative [1023, 1024) zero & [1024, 1025) bad
        // MUST run atomic whole-component Schur BEFORE interior Hall scan, publishing 0 packets
        // and keeping all 1,024 committed rows intact!
        StreamConfig wcfg{};
        wcfg.window_size = 1025u;
        wcfg.packet_bytes = 2u;
        wcfg.parity_field = StreamParityField::GF16;
        wcfg.verify_wire_consistency = true;
        Workspace wws(StreamDecoder::required_workspace_bytes(wcfg));
        Workspace wscr(StreamDecoder::required_scratch_bytes(wcfg));
        LogRec wlog{};
        StreamDecoder wdec;
        REQUIRE(is_ok(wdec.reset(wcfg, wws, StreamRecoverCallback(&LogRec::cb, &wlog))));
        std::vector<RepairHeader> wh(1024u);
        std::vector<const uint8_t*> wp(1024u, w_zero);
        std::vector<size_t> ws_arr(1024u, 2u);
        for (uint32_t k = 0u; k < 1024u; ++k) {
            wh[k] = RepairHeader{0u, 1025u, k, 32768u + k, fl, 0u};
        }
        REQUIRE(is_ok(wdec.add_repair_batch(wh.data(), wp.data(), ws_arr.data(), 1024u, wscr)));
        REQUIRE(wdec.active_equation_count() == 1024u);
        RepairHeader wmix_h[2] = {
            RepairHeader{1023u, 1024u, 1024u, 40000u, fl, 0u},
            RepairHeader{1024u, 1025u, 1025u, 40001u, fl, 0u},
        };
        const uint8_t* wmix_bad[2] = {w_zero, w_bad};
        const size_t wmix_sz[2] = {2u, 2u};
        REQUIRE(wdec.add_repair_batch(wmix_h, wmix_bad, wmix_sz, 2u, wscr) ==
                Status::InvalidArgument);
        REQUIRE(wlog.seqs.empty());
        REQUIRE(!wdec.has_source_packet(1023u) && !wdec.has_source_packet(1024u));
        REQUIRE(wdec.active_equation_count() == 1024u);
        const uint8_t* wmix_ok[2] = {w_zero, w_zero};
        REQUIRE(is_ok(wdec.add_repair_batch(wmix_h, wmix_ok, wmix_sz, 2u, wscr)));
        REQUIRE(wlog.seqs.size() == 1025u);
        REQUIRE(wdec.active_equation_count() == 0u);
    }

    // 8n. Astra-6.2 Sign-off P1 #1 & P2 #3: True duplicate-error multi-block Schur cleanup within
    //     EXACT advertised `required_scratch_bytes` (GF32, W=1025, S=256, hist=2, used()%64 == 37)!
    //     Submit both 8l bridges + a conflicting duplicate of bridge 0 in the SAME final chunk
    //     while BOTH 1,024-row blocks are still unresolved -> dup_scope unwinds BEFORE Schur!
    {
        StreamConfig cfg{};
        cfg.window_size = 1025u;
        cfg.packet_bytes = 256u;
        cfg.parity_field = StreamParityField::GF32;
        cfg.max_chunk_size = 16u;
        cfg.decoder_history_windows = 2u;
        cfg.decoder_max_active_repairs = 2100u;
        cfg.verify_wire_consistency = true;

        const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
        const size_t req_scr = StreamDecoder::required_scratch_bytes(cfg);
        std::vector<uint8_t> ws_buf(req_ws + 128u);
        std::vector<uint8_t> scr_buf(req_scr + 128u);
        uint8_t* ws_p = reinterpret_cast<uint8_t*>(
            align_up(reinterpret_cast<uintptr_t>(ws_buf.data()), kWorkspaceAlignment));
        uint8_t* scr_p = reinterpret_cast<uint8_t*>(
            align_up(reinterpret_cast<uintptr_t>(scr_buf.data()), kWorkspaceAlignment));
        Workspace dec_ws = Workspace::from_external(ws_p, req_ws + 37u);
        REQUIRE(dec_ws.alloc_bytes(37u, 1u) != nullptr);
        REQUIRE(dec_ws.remaining() == req_ws);
        Workspace dec_scr = Workspace::from_external(scr_p, req_scr + 37u);
        REQUIRE(dec_scr.alloc_bytes(37u, 1u) != nullptr);
        REQUIRE(dec_scr.remaining() == req_scr);

        struct ZeroRec2 {
            uint32_t count;
            static void cb(void* ctx, uint64_t, const uint8_t* data, size_t n) noexcept {
                for (size_t i = 0u; i < n; ++i) {
                    REQUIRE(data[i] == 0u);
                }
                ++static_cast<ZeroRec2*>(ctx)->count;
            }
        } zrec{0u};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&ZeroRec2::cb, &zrec))));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        const size_t rbytes = dec.repair_wire_bytes();
        std::vector<uint8_t> zwire(rbytes, 0u);
        std::vector<uint8_t> bwire(rbytes, 0u);
        bwire[0] = 0xFFu;

        // First admit the 2,048 unresolved private rows (1,024 on [0,1025) + 1,024 on [1025,2050)).
        std::vector<RepairHeader> hdrs(2048u);
        std::vector<const uint8_t*> ptrs(2048u, zwire.data());
        std::vector<size_t> rsz(2048u, rbytes);
        for (uint32_t k = 0u; k < 1024u; ++k) {
            hdrs[k] = RepairHeader{0u, 1025u, k, kStreamGf32AnchorBit + k, fl, 0u};
            hdrs[1024u + k] = RepairHeader{1025u, 2050u, 1024u + k, kStreamGf32AnchorBit + k, fl, 0u};
        }
        REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), ptrs.data(), rsz.data(), 2048u, dec_scr)));
        REQUIRE(zrec.count == 0u);
        REQUIRE(dec.active_equation_count() == 2048u);

        // Final chunk: [bridge 0, bridge 1, conflicting duplicate of bridge 0] -> hits active-dup
        // branch while both large blocks are unresolved, exits dup_scope, runs multi-block Schur
        // within EXACT req_scr at used()%64 == 37, recovers all 2,050 pkts, returns InvalidArgument!
        RepairHeader fin_h[3] = {
            RepairHeader{1023u, 1026u, 2048u, kStreamGf32AnchorBit + 7232u, fl, 0u},
            RepairHeader{1024u, 1027u, 2049u, kStreamGf32AnchorBit + 7233u, fl, 0u},
            RepairHeader{1023u, 1026u, 2050u, kStreamGf32AnchorBit + 7232u, fl, 0u},
        };
        const uint8_t* fin_p[3] = {zwire.data(), zwire.data(), bwire.data()};
        const size_t fin_s[3] = {rbytes, rbytes, rbytes};
        REQUIRE(dec.add_repair_batch(fin_h, fin_p, fin_s, 3u, dec_scr) == Status::InvalidArgument);
        REQUIRE(zrec.count == 2050u);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(dec_scr.heap_allocations() == 0u);
    }

    // 8o. Astra-6.2 Sign-off P1 #5: Empty-window, fully-known window, and post-drain deg-0
    //     consistency checks!
    {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 17u;
        cfg.parity_field = StreamParityField::GF16;
        cfg.decoder_max_active_repairs = 16u;
        cfg.verify_wire_consistency = true;  // Opt-in strict all-known window verification!
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0xDE60DE60DE600000ull;
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws)));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        const size_t rwire = dec.repair_wire_bytes();
        std::vector<uint8_t> z_wire(rwire, 0u);
        std::vector<uint8_t> nz_wire(rwire, 0u);
        nz_wire[0] = 0x55u;

        // Empty window: zero wire Ok, nonzero wire InvalidArgument!
        RepairHeader eh{5u, 5u, 0u, stream_repair_coord(0u, cfg.parity_field, 1u), fl, 0u};
        REQUIRE(is_ok(dec.add_repair_packet(eh, z_wire.data(), z_wire.size(), dec_scr)));
        REQUIRE(dec.add_repair_packet(eh, nz_wire.data(), nz_wire.size(), dec_scr) ==
                Status::InvalidArgument);

        // Known window [0, 1): valid repair Ok, corrupted repair InvalidArgument!
        std::vector<uint8_t> s0(cfg.packet_bytes, 0u);
        REQUIRE(is_ok(dec.add_source_packet(0u, s0.data(), dec_scr)));
        RepairHeader kh{0u, 1u, 1u, stream_repair_coord(1u, cfg.parity_field, 1u), fl, 0u};
        REQUIRE(is_ok(dec.add_repair_packet(kh, z_wire.data(), z_wire.size(), dec_scr)));
        REQUIRE(dec.add_repair_packet(kh, nz_wire.data(), nz_wire.size(), dec_scr) ==
                Status::InvalidArgument);

        // Post-capacity-drain known window: 16 valid repairs fill max_eqs=16 and solve [10, 26);
        // 17th repair in SAME batch covers [10, 26) with corrupted payload -> InvalidArgument
        // while preserving all 16 valid recoveries!
        std::vector<RepairHeader> bh(17u);
        std::vector<std::vector<uint8_t>> br(17u);
        std::vector<const uint8_t*> bp(17u);
        std::vector<size_t> bs(17u);
        for (uint32_t k = 0u; k < 17u; ++k) {
            bh[k] = RepairHeader{10u, 26u, 10u + k, stream_repair_coord(10u + k, cfg.parity_field, 2u), fl, 0u};
            compute_oracle_repair(bh[k], cfg.packet_bytes, cfg.parity_field, salt, br[k]);
            if (k == 16u) {
                br[k][0] ^= 0x77u;
            }
            bp[k] = br[k].data();
            bs[k] = br[k].size();
        }
        REQUIRE(dec.add_repair_batch(bh.data(), bp.data(), bs.data(), 17u, dec_scr) ==
                Status::InvalidArgument);
        for (uint64_t s = 10u; s < 26u; ++s) {
            REQUIRE(dec.has_source_packet(s));
        }
        REQUIRE(dec.active_equation_count() == 0u);
    }

    // 8p. Astra-6.2 Sign-off P1 #6: Uniquely determined partial recovery via rectangular Schur
    //     ([0, 1025) & [1, 1026) at coords 32768, 32769 -> immediately recovers 0 AND 1025)!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 1025u;
        cfg.packet_bytes = 29u;
        cfg.parity_field = field;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0x5C48EA7000000000ull ^ static_cast<uint64_t>(field);
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        const uint16_t fl = stream_parity_field_flags(field);
        const uint32_t c0 = (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : 32768u;
        const uint32_t c1 = c0 + 1u;
        RepairHeader hs[4] = {
            RepairHeader{0u, 1025u, 0u, c0, fl, 0u},
            RepairHeader{1u, 1026u, 1u, c0, fl, 0u},
            RepairHeader{0u, 1025u, 2u, c1, fl, 0u},
            RepairHeader{1u, 1026u, 3u, c1, fl, 0u},
        };
        std::vector<uint8_t> rs[4];
        const uint8_t* ptrs[4]{};
        size_t szs[4]{};
        for (int k = 0; k < 4; ++k) {
            compute_oracle_repair(hs[k], cfg.packet_bytes, field, salt, rs[k]);
            ptrs[k] = rs[k].data();
            szs[k] = rs[k].size();
        }
        REQUIRE(is_ok(dec.add_repair_batch(hs, ptrs, szs, 4u, dec_scr)));
        REQUIRE(rec.seqs.size() == 2u);
        REQUIRE(dec.has_source_packet(0u));
        REQUIRE(dec.has_source_packet(1025u));

        // Astra-6.2 Final P1 #1: Uniquely determined C_1 private packet (seq=512):
        //   (a) Exact Astra repro: committed [0, 1025)@c0 + batch [0, 512)@c0 & [513, 1025)@c0
        //   (b) Forced C_1 branch: 2 committed rows on [0, 1025)@(c0, c1) (D=2 guarantees R_1 = [0,1025)
        //       and puts col 512 in C_1!) + batch [0, 512)@c0 & [513, 1025)@c0 -> recovers seq=512!
        for (int variant = 0; variant < 2; ++variant) {
            dec_ws.reset();
            dec_scr.reset();
            RecoveryRecorder rec_c1{salt ^ static_cast<uint64_t>(variant + 7), cfg.packet_bytes, {}, {}};
            REQUIRE(is_ok(
                dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_c1))));

            RepairHeader h_full0{0u, 1025u, 0u, c0, fl, 0u};
            std::vector<uint8_t> r_full0;
            compute_oracle_repair(h_full0, cfg.packet_bytes, field, salt ^ static_cast<uint64_t>(variant + 7), r_full0);
            REQUIRE(is_ok(dec.add_repair_packet(h_full0, r_full0.data(), r_full0.size(), dec_scr)));
            if (variant == 1) {
                RepairHeader h_full1{0u, 1025u, 1u, c1, fl, 0u};
                std::vector<uint8_t> r_full1;
                compute_oracle_repair(h_full1, cfg.packet_bytes, field, salt ^ static_cast<uint64_t>(variant + 7), r_full1);
                REQUIRE(is_ok(dec.add_repair_packet(h_full1, r_full1.data(), r_full1.size(), dec_scr)));
            }
            RepairHeader sp[2] = {
                RepairHeader{0u, 512u, 2u, c0, fl, 0u},
                RepairHeader{513u, 1025u, 3u, c0, fl, 0u},
            };
            std::vector<uint8_t> rsp[2];
            compute_oracle_repair(sp[0], cfg.packet_bytes, field, salt ^ static_cast<uint64_t>(variant + 7), rsp[0]);
            compute_oracle_repair(sp[1], cfg.packet_bytes, field, salt ^ static_cast<uint64_t>(variant + 7), rsp[1]);
            const uint8_t* sp_p[2] = {rsp[0].data(), rsp[1].data()};
            const size_t sp_s[2] = {rsp[0].size(), rsp[1].size()};
            REQUIRE(is_ok(dec.add_repair_batch(sp, sp_p, sp_s, 2u, dec_scr)));
            REQUIRE(rec_c1.seqs.size() == 1u);
            REQUIRE(rec_c1.seqs[0] == 512u);
            REQUIRE(dec.has_source_packet(512u));
        }
        // Astra-6.2 #191 P2 #1: Multi-block (B = 2) private-C_1 recovery exercising per-block
        // `v_scale` recomputation (Block 0 = [0, 515), Block 1 = [515, 1030), E = 1030 > 1024):
        //   (a) Same-coord midpoint splits now peel directly in O(S) via Step 1b (`a63-3 P1-1`)!
        //   (b) 500 rows/block (`[0, 515)` & `[515, 1030)`) + 1 bridge `[10, 1020)@c0+600` +
        //       4 interior splits `[1, 514)@{c0, c0+1}` & `[516, 1029)@{c0, c0+1}` (`rank = 5 < k_2 = 30`,
        //       `num_solved(C_2) == 0`) genuinely exercises `B = 2` Multi-Block Schur per-block
        //       `v_scale` recomputation (`stage3_deg1_peels == 0u`, `stage3_dense_cauchy_solves == 0u`,
        //       `stage3_staircase_pivots` increases across the 4 interior splits!) and recovers
        //       nonzero private-C_1 payloads `{0, 514, 515, 1029}` bit-exact!
        {
            StreamConfig mb_cfg{};
            mb_cfg.window_size = 1025u;
            mb_cfg.packet_bytes = 29u;
            mb_cfg.parity_field = field;
            mb_cfg.decoder_history_windows = 2u;
            mb_cfg.decoder_max_active_repairs = 1200u;
            Workspace mb_ws(StreamDecoder::required_workspace_bytes(mb_cfg));
            Workspace mb_scr(StreamDecoder::required_scratch_bytes(mb_cfg));
            const uint64_t mb_salt = salt ^ 0xB2C1B2C1ull;

            // Use exact sparse payloads (only seqs 257 and 772 nonzero, rest zero) so computing
            // ~1,030 oracle repairs is O(1030) instant!
            std::vector<uint8_t> p257(mb_cfg.packet_bytes), p772(mb_cfg.packet_bytes);
            fill_packet(257u, mb_salt, p257.data(), mb_cfg.packet_bytes);
            fill_packet(772u, mb_salt, p772.data(), mb_cfg.packet_bytes);
            auto emit_sparse_2 = [&](const RepairHeader& h, std::vector<uint8_t>& out_w) {
                const size_t q_cnt = stream_plane_count(field);
                const size_t l_b = stream_plane_bytes(mb_cfg.packet_bytes, field);
                const size_t stride = stream_plane_stride(mb_cfg.packet_bytes, field);
                std::vector<uint8_t> pl(q_cnt * stride, 0u);
                uint8_t* pp[4]{};
                for (size_t q = 0u; q < q_cnt; ++q) {
                    pp[q] = pl.data() + q * stride;
                }
                auto add_one = [&](uint64_t s, const uint8_t* src_b) {
                    if (s < h.win_start || s >= h.win_end_exclusive) return;
                    std::vector<uint8_t> sp(q_cnt * stride, 0u);
                    uint8_t* s_ptrs[4]{};
                    for (size_t q = 0u; q < q_cnt; ++q) {
                        s_ptrs[q] = sp.data() + q * stride;
                    }
                    stream_pack_source_to_planes(src_b, mb_cfg.packet_bytes, field, s_ptrs, stride);
                    if (field == StreamParityField::GF16) {
                        const uint16_t coeff = gf16_inv_log(
                            gf16_add(omega16(static_cast<uint16_t>(h.repair_coord)),
                                     stream_source_elem_gf16(s)));
                        for (size_t b = 0u; b < l_b; ++b) {
                            const uint16_t sv = static_cast<uint16_t>(
                                static_cast<uint16_t>(s_ptrs[0][b]) |
                                (static_cast<uint16_t>(s_ptrs[1][b]) << 8u));
                            const uint16_t p = gf16_mul_log(sv, coeff);
                            pp[0][b] ^= static_cast<uint8_t>(p & 0xFFu);
                            pp[1][b] ^= static_cast<uint8_t>(p >> 8u);
                        }
                    } else {
                        const uint32_t coeff = gf32_inv(
                            gf32_add(omega32(h.repair_coord), stream_source_elem_gf32(s)));
                        for (size_t b = 0u; b < l_b; ++b) {
                            const uint32_t sv = static_cast<uint32_t>(s_ptrs[0][b]) |
                                                (static_cast<uint32_t>(s_ptrs[1][b]) << 8u) |
                                                (static_cast<uint32_t>(s_ptrs[2][b]) << 16u) |
                                                (static_cast<uint32_t>(s_ptrs[3][b]) << 24u);
                            const uint32_t p = gf32_mul(sv, coeff);
                            pp[0][b] ^= static_cast<uint8_t>(p & 0xFFu);
                            pp[1][b] ^= static_cast<uint8_t>((p >> 8u) & 0xFFu);
                            pp[2][b] ^= static_cast<uint8_t>((p >> 16u) & 0xFFu);
                            pp[3][b] ^= static_cast<uint8_t>((p >> 24u) & 0xFFu);
                        }
                    }
                };
                add_one(257u, p257.data());
                add_one(772u, p772.data());
                out_w.assign(stream_repair_wire_bytes(mb_cfg.packet_bytes, field), 0u);
                const uint8_t* cp[4] = {pp[0], pp[1], pp[2], pp[3]};
                stream_pack_planes_to_repair_wire(cp, mb_cfg.packet_bytes, field, out_w.data());
            };

            // (a) Same-coord midpoint splits recover {257, 772} directly via Step 1b + deg-1 peel:
            {
                RecoveryRecorder mb_rec{mb_salt, mb_cfg.packet_bytes, {}, {}};
                StreamDecoder mb_dec;
                REQUIRE(is_ok(mb_dec.reset(
                    mb_cfg, mb_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &mb_rec))));
                std::vector<RepairHeader> bh(1001u);
                std::vector<std::vector<uint8_t>> bw(1001u);
                std::vector<const uint8_t*> bp(1001u);
                std::vector<size_t> bs(1001u);
                for (uint32_t k = 0u; k < 500u; ++k) {
                    bh[k] = RepairHeader{0u, 515u, k, c0 + k, fl, 0u};
                    emit_sparse_2(bh[k], bw[k]);
                    bp[k] = bw[k].data();
                    bs[k] = bw[k].size();

                    bh[500u + k] = RepairHeader{515u, 1030u, 500u + k, c0 + k, fl, 0u};
                    emit_sparse_2(bh[500u + k], bw[500u + k]);
                    bp[500u + k] = bw[500u + k].data();
                    bs[500u + k] = bw[500u + k].size();
                }
                bh[1000u] = RepairHeader{10u, 1030u, 1000u, c0 + 600u, fl, 0u};
                emit_sparse_2(bh[1000u], bw[1000u]);
                bp[1000u] = bw[1000u].data();
                bs[1000u] = bw[1000u].size();
                REQUIRE(is_ok(mb_dec.add_repair_batch(bh.data(), bp.data(), bs.data(), 1001u, mb_scr)));
                REQUIRE(mb_rec.seqs.empty());

                RepairHeader mb_sp[4] = {
                    RepairHeader{0u, 257u, 1001u, c0, fl, 0u},
                    RepairHeader{258u, 515u, 1002u, c0, fl, 0u},
                    RepairHeader{515u, 772u, 1003u, c0, fl, 0u},
                    RepairHeader{773u, 1030u, 1004u, c0, fl, 0u},
                };
                std::vector<uint8_t> mb_sw[4];
                const uint8_t* mb_sp_p[4]{};
                size_t mb_sp_s[4]{};
                for (int k = 0; k < 4; ++k) {
                    emit_sparse_2(mb_sp[k], mb_sw[k]);
                    mb_sp_p[k] = mb_sw[k].data();
                    mb_sp_s[k] = mb_sw[k].size();
                }
                REQUIRE(is_ok(mb_dec.add_repair_batch(mb_sp, mb_sp_p, mb_sp_s, 4u, mb_scr)));
                std::sort(mb_rec.seqs.begin(), mb_rec.seqs.end());
                REQUIRE(mb_rec.seqs == (std::vector<uint64_t>{257u, 772u}));
                REQUIRE(mb_dec.stats().stage3_deg1_peels == 2u);
            }

            // (b) Genuine B = 2 Multi-Block Schur PRIVATE-C_1 partial recovery (`rank = 5 < k_2 = 30`,
            //     `num_solved(C_2) == 0`, exercising `else if (rank > 0u && rank < k2)` + per-block
            //     `if (num_blocks > 1u)` `v_scale` recomputation!):
            //     Block 0 = [0, 515) (500 rows), Block 1 = [515, 1030) (500 rows), bridge [10, 1020)@c0+600;
            //     interior splits [1, 514)@{c0, c0+1} & [516, 1029)@{c0, c0+1} share NEITHER `col_lo`
            //     NOR `col_hi` with [0, 515) / [515, 1030) (0 Step 1b matches, 0 deg-1 peels, 0 dense!),
            //     putting {0, 514, 515, 1029} (`col_hits == 0`) strictly inside private C_1 of BOTH
            //     blocks and recovering ALL 4 bit-exact while the remaining 1,026 cols stay underdetermined!
            {
                mb_ws.reset();
                mb_scr.reset();
                RecoveryRecorder p2_rec{mb_salt, mb_cfg.packet_bytes, {}, {}};
                StreamDecoder mb_dec;
                REQUIRE(is_ok(mb_dec.reset(
                    mb_cfg, mb_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &p2_rec))));

                const uint64_t nz4[4] = {0u, 514u, 515u, 1029u};
                std::vector<std::vector<uint8_t>> p4(4u, std::vector<uint8_t>(mb_cfg.packet_bytes));
                for (int t = 0; t < 4; ++t) {
                    fill_packet(nz4[t], mb_salt, p4[static_cast<size_t>(t)].data(),
                                mb_cfg.packet_bytes);
                }
                auto emit_sparse_4 = [&](const RepairHeader& h, std::vector<uint8_t>& out_w) {
                    const size_t q_cnt = stream_plane_count(field);
                    const size_t l_b = stream_plane_bytes(mb_cfg.packet_bytes, field);
                    const size_t stride = stream_plane_stride(mb_cfg.packet_bytes, field);
                    std::vector<uint8_t> pl(q_cnt * stride, 0u);
                    uint8_t* pp[4]{};
                    for (size_t q = 0u; q < q_cnt; ++q) {
                        pp[q] = pl.data() + q * stride;
                    }
                    for (int t = 0; t < 4; ++t) {
                        const uint64_t s = nz4[t];
                        if (s < h.win_start || s >= h.win_end_exclusive) continue;
                        std::vector<uint8_t> sp(q_cnt * stride, 0u);
                        uint8_t* s_ptrs[4]{};
                        for (size_t q = 0u; q < q_cnt; ++q) {
                            s_ptrs[q] = sp.data() + q * stride;
                        }
                        stream_pack_source_to_planes(
                            p4[static_cast<size_t>(t)].data(), mb_cfg.packet_bytes, field, s_ptrs,
                            stride);
                        if (field == StreamParityField::GF16) {
                            const uint16_t coeff = gf16_inv_log(
                                gf16_add(omega16(static_cast<uint16_t>(h.repair_coord)),
                                         stream_source_elem_gf16(s)));
                            for (size_t b = 0u; b < l_b; ++b) {
                                const uint16_t sv = static_cast<uint16_t>(
                                    static_cast<uint16_t>(s_ptrs[0][b]) |
                                    (static_cast<uint16_t>(s_ptrs[1][b]) << 8u));
                                const uint16_t p = gf16_mul_log(sv, coeff);
                                pp[0][b] ^= static_cast<uint8_t>(p & 0xFFu);
                                pp[1][b] ^= static_cast<uint8_t>(p >> 8u);
                            }
                        } else {
                            const uint32_t coeff = gf32_inv(
                                gf32_add(omega32(h.repair_coord), stream_source_elem_gf32(s)));
                            for (size_t b = 0u; b < l_b; ++b) {
                                const uint32_t sv = static_cast<uint32_t>(s_ptrs[0][b]) |
                                                    (static_cast<uint32_t>(s_ptrs[1][b]) << 8u) |
                                                    (static_cast<uint32_t>(s_ptrs[2][b]) << 16u) |
                                                    (static_cast<uint32_t>(s_ptrs[3][b]) << 24u);
                                const uint32_t p = gf32_mul(sv, coeff);
                                pp[0][b] ^= static_cast<uint8_t>(p & 0xFFu);
                                pp[1][b] ^= static_cast<uint8_t>((p >> 8u) & 0xFFu);
                                pp[2][b] ^= static_cast<uint8_t>((p >> 16u) & 0xFFu);
                                pp[3][b] ^= static_cast<uint8_t>((p >> 24u) & 0xFFu);
                            }
                        }
                    }
                    out_w.assign(stream_repair_wire_bytes(mb_cfg.packet_bytes, field), 0u);
                    const uint8_t* cp[4] = {pp[0], pp[1], pp[2], pp[3]};
                    stream_pack_planes_to_repair_wire(cp, mb_cfg.packet_bytes, field, out_w.data());
                };

                std::vector<RepairHeader> bh(1001u);
                std::vector<std::vector<uint8_t>> bw(1001u);
                std::vector<const uint8_t*> bp(1001u);
                std::vector<size_t> bs(1001u);
                for (uint32_t k = 0u; k < 500u; ++k) {
                    bh[k] = RepairHeader{0u, 515u, k, c0 + k, fl, 0u};
                    emit_sparse_4(bh[k], bw[k]);
                    bp[k] = bw[k].data();
                    bs[k] = bw[k].size();

                    bh[500u + k] = RepairHeader{515u, 1030u, 500u + k, c0 + k, fl, 0u};
                    emit_sparse_4(bh[500u + k], bw[500u + k]);
                    bp[500u + k] = bw[500u + k].data();
                    bs[500u + k] = bw[500u + k].size();
                }
                bh[1000u] = RepairHeader{10u, 1020u, 1000u, c0 + 600u, fl, 0u};
                emit_sparse_4(bh[1000u], bw[1000u]);
                bp[1000u] = bw[1000u].data();
                bs[1000u] = bw[1000u].size();
                REQUIRE(is_ok(mb_dec.add_repair_batch(bh.data(), bp.data(), bs.data(), 1001u, mb_scr)));
                REQUIRE(p2_rec.seqs.empty());

                RepairHeader mb_in[4] = {
                    RepairHeader{1u, 514u, 1001u, c0, fl, 0u},
                    RepairHeader{1u, 514u, 1002u, c0 + 1u, fl, 0u},
                    RepairHeader{516u, 1029u, 1003u, c0, fl, 0u},
                    RepairHeader{516u, 1029u, 1004u, c0 + 1u, fl, 0u},
                };
                std::vector<uint8_t> mb_iw[4];
                const uint8_t* mb_in_p[4]{};
                size_t mb_in_s[4]{};
                for (int k = 0; k < 4; ++k) {
                    emit_sparse_4(mb_in[k], mb_iw[k]);
                    mb_in_p[k] = mb_iw[k].data();
                    mb_in_s[k] = mb_iw[k].size();
                }
                const uint64_t piv_before = mb_dec.stats().stage3_staircase_pivots;
                REQUIRE(is_ok(mb_dec.add_repair_batch(mb_in, mb_in_p, mb_in_s, 4u, mb_scr)));
                std::sort(p2_rec.seqs.begin(), p2_rec.seqs.end());
                REQUIRE(p2_rec.seqs == (std::vector<uint64_t>{0u, 514u, 515u, 1029u}));
                REQUIRE(mb_dec.stats().stage3_staircase_pivots > piv_before);
                REQUIRE(mb_dec.stats().stage3_deg1_peels == 0u);
                REQUIRE(mb_dec.stats().stage3_dense_cauchy_solves == 0u);
            }
        }
    }

    // Astra-6.2 Final P1 #2 & #191 P2 #1: Committed R_2 rows MUST NOT be retired via tentative R_1
    // before a disjoint error in the same batch triggers rollback!
    //   Part A (Zero-recovery singular R_2 strictly exercising `r1_has_tentative`):
    //     Commit 3 full-rank rows C0=[0,1028)@c0, C1=[0,1028)@c1, C2=[1,1028)@c2 where c2 makes
    //     the 3x3 Schur complement on {0, 1, 1027} rank-2 (zero singletons!). Batch 4 distinct
    //     tentative rows on [2,1027)@{c0,c1,c2,c3} (D=4 -> wins R_1, zero step-1b endpoint match!)
    //     + disjoint contradictory [2000, 2002)! Only `r1_has_tentative` protects all 3 committed
    //     rows; after rollback, prove full retained rank 3 by solving {2, 3, 4}!
    //   Part B (Independently validated Component 0 with 4 tentative rows on [0,1025) + 3 committed
    //     rows on [1,1026) + disjoint bad [2000,2002)): Component 0 validly recovers {0, 1025} and
    //     commits all 4 equations on [1, 1025), solving {1, 2, 3, 4} afterward!
    {
        StreamConfig cfg{};
        cfg.window_size = 1028u;
        cfg.packet_bytes = 2u;
        cfg.parity_field = StreamParityField::GF16;
        cfg.decoder_history_windows = 2u;
        cfg.verify_wire_consistency = true;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws)));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        const uint8_t w_zero[2] = {0u, 0u};
        const uint8_t w_bad[2] = {1u, 0u};

        // Find (c0, c1, c2) >= 32768 making S on {0, 1, 1027} singular (rank 2, zero singletons!).
        const uint16_t y0 = stream_source_elem_gf16(0u);
        const uint16_t y1 = stream_source_elem_gf16(1u);
        const uint16_t y2 = stream_source_elem_gf16(1027u);
        const uint32_t c0 = 32768u;
        uint32_t c1 = 32769u;
        uint32_t c2 = 0u;
        const uint16_t x0 = omega16(static_cast<uint16_t>(c0));
        const uint16_t a00 = gf16_inv_log(gf16_add(x0, y0));
        const uint16_t a01 = gf16_inv_log(gf16_add(x0, y1));
        const uint16_t a02 = gf16_inv_log(gf16_add(x0, y2));
        for (uint32_t cand1 = 32769u; cand1 < 33000u && c2 == 0u; ++cand1) {
            const uint16_t x1 = omega16(static_cast<uint16_t>(cand1));
            const uint16_t a10 = gf16_inv_log(gf16_add(x1, y0));
            const uint16_t a11 = gf16_inv_log(gf16_add(x1, y1));
            const uint16_t a12 = gf16_inv_log(gf16_add(x1, y2));
            const uint16_t v1 = gf16_add(gf16_mul_log(a00, a11), gf16_mul_log(a10, a01));
            const uint16_t v2 = gf16_add(gf16_mul_log(a00, a12), gf16_mul_log(a10, a02));
            if (v1 == 0u || v2 == 0u || v1 == v2) continue;
            const uint16_t ratio = gf16_mul_log(v1, gf16_inv_log(v2));
            const uint16_t target_x2 =
                gf16_mul_log(gf16_add(y2, gf16_mul_log(ratio, y1)), gf16_inv_log(gf16_add(1u, ratio)));
            for (uint32_t cand2 = 32768u; cand2 < 65536u; ++cand2) {
                if (cand2 != c0 && cand2 != cand1 &&
                    omega16(static_cast<uint16_t>(cand2)) == target_x2) {
                    c1 = cand1;
                    c2 = cand2;
                    break;
                }
            }
        }
        REQUIRE(c2 >= 32768u);
        uint32_t c3 = 32770u;
        while (c3 == c0 || c3 == c1 || c3 == c2) {
            ++c3;
        }

        // Part A: Commit C0=[0,1028)@c0, C1=[0,1028)@c1, C2=[1,1028)@c2.
        RepairHeader comm_a[3] = {
            RepairHeader{0u, 1028u, 0u, c0, fl, 0u},
            RepairHeader{0u, 1028u, 1u, c1, fl, 0u},
            RepairHeader{1u, 1028u, 2u, c2, fl, 0u},
        };
        const uint8_t* comm_pa[3] = {w_zero, w_zero, w_zero};
        const size_t comm_sa[3] = {2u, 2u, 2u};
        REQUIRE(is_ok(dec.add_repair_batch(comm_a, comm_pa, comm_sa, 3u, dec_scr)));
        REQUIRE(dec.active_equation_count() == 3u);

        // Batch 4 tentative rows on [2,1027)@{c0,c1,c2,c3} (D=4 wins R_1, rank=2 < m2=3, 0 solved!)
        // + 3 contradictory rows on [2000, 2002)!
        RepairHeader mix_a[7] = {
            RepairHeader{2u, 1027u, 3u, c0, fl, 0u},
            RepairHeader{2u, 1027u, 4u, c1, fl, 0u},
            RepairHeader{2u, 1027u, 5u, c2, fl, 0u},
            RepairHeader{2u, 1027u, 6u, c3, fl, 0u},
            RepairHeader{2000u, 2002u, 7u, 40000u, fl, 0u},
            RepairHeader{2000u, 2002u, 8u, 40001u, fl, 0u},
            RepairHeader{2000u, 2002u, 9u, 40002u, fl, 0u},
        };
        const uint8_t* mix_pa[7] = {w_zero, w_zero, w_zero, w_zero, w_zero, w_zero, w_bad};
        const size_t mix_sa[7] = {2u, 2u, 2u, 2u, 2u, 2u, 2u};
        REQUIRE(dec.add_repair_batch(mix_a, mix_pa, mix_sa, 7u, dec_scr) == Status::InvalidArgument);
        REQUIRE(dec.stats().singular_holds > 0u);  // Proves rank-2 singular Schur ran!
        REQUIRE(dec.active_equation_count() == 3u);

        // Deliver all packets of [0, 1028) EXCEPT {2, 3, 4} -> 3 surviving committed equations
        // must uniquely solve {2, 3, 4}, proving exact retained rank 3!
        for (uint64_t s = 0u; s < 1028u; ++s) {
            if (s == 2u || s == 3u || s == 4u) continue;
            REQUIRE(is_ok(dec.add_source_packet(s, w_zero, dec_scr)));
        }
        REQUIRE(dec.has_source_packet(2u) && dec.has_source_packet(3u) && dec.has_source_packet(4u));
        REQUIRE(dec.active_equation_count() == 0u);

        // Part B: 3 committed rows [1, 1026)@32768..32770 + 4 tentative [0, 1025)@32768..32771 +
        // disjoint bad [2000, 2002) -> independent Component 0 validly recovers {0, 1025} and
        // commits all 4 equations on [1, 1025), solving {1, 2, 3, 4} cleanly!
        dec_ws.reset();
        dec_scr.reset();
        REQUIRE(is_ok(dec.reset(cfg, dec_ws)));
        RepairHeader comm_h[3] = {
            RepairHeader{1u, 1026u, 0u, 32768u, fl, 0u},
            RepairHeader{1u, 1026u, 1u, 32769u, fl, 0u},
            RepairHeader{1u, 1026u, 2u, 32770u, fl, 0u},
        };
        REQUIRE(is_ok(dec.add_repair_batch(comm_h, comm_pa, comm_sa, 3u, dec_scr)));
        RepairHeader mix_h[7] = {
            RepairHeader{0u, 1025u, 3u, 32768u, fl, 0u},
            RepairHeader{0u, 1025u, 4u, 32769u, fl, 0u},
            RepairHeader{0u, 1025u, 5u, 32770u, fl, 0u},
            RepairHeader{0u, 1025u, 6u, 32771u, fl, 0u},
            RepairHeader{2000u, 2002u, 7u, 40000u, fl, 0u},
            RepairHeader{2000u, 2002u, 8u, 40001u, fl, 0u},
            RepairHeader{2000u, 2002u, 9u, 40002u, fl, 0u},
        };
        REQUIRE(dec.add_repair_batch(mix_h, mix_pa, mix_sa, 7u, dec_scr) == Status::InvalidArgument);
        REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1025u));
        REQUIRE(dec.active_equation_count() == 4u);
        for (uint64_t s = 5u; s < 1025u; ++s) {
            REQUIRE(is_ok(dec.add_source_packet(s, w_zero, dec_scr)));
        }
        REQUIRE(dec.has_source_packet(1u) && dec.has_source_packet(2u) &&
                dec.has_source_packet(3u) && dec.has_source_packet(4u));
        REQUIRE(dec.active_equation_count() == 0u);
    }

    // 8q. Astra-6.2 Sign-off P1 #7: Recovered source padding bytes [S, Q*L) MUST be zero
    //     (peel, dense Cauchy, RREF, and Schur in GF16 & GF32)!
    {
        // Exact Astra repro: GF16, S=1, seq=0, coord=128, wire={0, 150} -> field symbol 0x0100!
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 1u;
        cfg.parity_field = StreamParityField::GF16;
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dec_ws)));

        const uint16_t fl = stream_parity_field_flags(cfg.parity_field);
        RepairHeader ph{0u, 1u, 0u, 128u, fl, 0u};
        const uint8_t bad_pad[2] = {0u, 150u};
        REQUIRE(dec.add_repair_packet(ph, bad_pad, 2u, dec_scr) == Status::InvalidArgument);
        REQUIRE(!dec.has_source_packet(0u));
        REQUIRE(dec.pending_recovered_count() == 0u);
        REQUIRE(dec.active_equation_count() == 0u);

        // Dense Cauchy padding violation (GF32, S=5 -> Q=4, L=2, wire=8, bytes [5,8) must be 0!):
        StreamConfig cfg32{};
        cfg32.window_size = 64u;
        cfg32.packet_bytes = 5u;
        cfg32.parity_field = StreamParityField::GF32;
        Workspace ws32(StreamDecoder::required_workspace_bytes(cfg32));
        Workspace scr32(StreamDecoder::required_scratch_bytes(cfg32));
        StreamDecoder dec32;
        REQUIRE(is_ok(dec32.reset(cfg32, ws32)));

        const uint16_t fl32 = stream_parity_field_flags(cfg32.parity_field);
        // Synthesize 2 repairs on [0, 2) where D[0] has impossible nonzero byte in plane 3!
        const uint32_t x0 = omega32(kStreamGf32AnchorBit);
        const uint32_t x1 = omega32(kStreamGf32AnchorBit + 1u);
        const uint32_t y0 = stream_source_elem_gf32(0u);
        const uint32_t inv0 = gf32_inv(gf32_add(x0, y0));
        const uint32_t inv1 = gf32_inv(gf32_add(x1, y0));
        const uint32_t bogus_sym = 0x01000000u;  // Nonzero plane 3 at byte 0 (padding for S=5!)
        const uint32_t w0_val = gf32_mul(bogus_sym, inv0);
        const uint32_t w1_val = gf32_mul(bogus_sym, inv1);
        uint8_t rw0[8]{};
        uint8_t rw1[8]{};
        for (int q = 0; q < 4; ++q) {
            rw0[q * 2] = static_cast<uint8_t>((w0_val >> (q * 8)) & 0xFFu);
            rw1[q * 2] = static_cast<uint8_t>((w1_val >> (q * 8)) & 0xFFu);
        }
        RepairHeader dh32[2] = {
            RepairHeader{0u, 2u, 0u, kStreamGf32AnchorBit, fl32, 0u},
            RepairHeader{0u, 2u, 1u, kStreamGf32AnchorBit + 1u, fl32, 0u},
        };
        const uint8_t* dp32[2] = {rw0, rw1};
        const size_t ds32[2] = {8u, 8u};
        REQUIRE(dec32.add_repair_batch(dh32, dp32, ds32, 2u, scr32) == Status::InvalidArgument);
        REQUIRE(!dec32.has_source_packet(0u));
        REQUIRE(!dec32.has_source_packet(1u));
        REQUIRE(dec32.pending_recovered_count() == 0u);
        REQUIRE(dec32.active_equation_count() == 0u);

        // RREF padding violation (staggered [0, 2), [0, 3), [1, 3) with bogus plane-3 byte on D[0]):
        const uint32_t x2 = omega32(kStreamGf32AnchorBit + 2u);
        const uint32_t inv2 = gf32_inv(gf32_add(x2, y0));
        const uint32_t w2_val = gf32_mul(bogus_sym, inv2);
        uint8_t rw2[8]{};
        uint8_t rw_z[8]{};
        for (int q = 0; q < 4; ++q) {
            rw2[q * 2] = static_cast<uint8_t>((w2_val >> (q * 8)) & 0xFFu);
        }
        RepairHeader rh32[3] = {
            RepairHeader{0u, 2u, 0u, kStreamGf32AnchorBit, fl32, 0u},
            RepairHeader{0u, 3u, 1u, kStreamGf32AnchorBit + 2u, fl32, 0u},
            RepairHeader{1u, 3u, 2u, kStreamGf32AnchorBit + 3u, fl32, 0u},
        };
        const uint8_t* rp32[3] = {rw0, rw2, rw_z};
        const size_t rs32[3] = {8u, 8u, 8u};
        REQUIRE(dec32.add_repair_batch(rh32, rp32, rs32, 3u, scr32) == Status::InvalidArgument);
        REQUIRE(!dec32.has_source_packet(0u));
        REQUIRE(dec32.pending_recovered_count() == 0u);
        REQUIRE(dec32.active_equation_count() == 0u);

        // Schur padding violation (Astra P2 #3: shifted [1, 1026) rows in BOTH GF16 S=1 and
        // GF32 S=5 so Dense Cauchy CANNOT intercept before Schur runs!)
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig sc_pad{};
            sc_pad.window_size = 1025u;
            sc_pad.packet_bytes = (field == StreamParityField::GF32) ? 5u : 1u;
            sc_pad.parity_field = field;
            Workspace sws_pad(StreamDecoder::required_workspace_bytes(sc_pad));
            Workspace sscr_pad(StreamDecoder::required_scratch_bytes(sc_pad));
            StreamDecoder sdec_pad;
            REQUIRE(is_ok(sdec_pad.reset(sc_pad, sws_pad)));

            const uint16_t sfl = stream_parity_field_flags(field);
            const size_t srwire = sdec_pad.repair_wire_bytes();
            const uint32_t sbase = (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : 32768u;
            const uint32_t sc0 = sbase + 7232u;
            const uint32_t sc1 = sbase + 7233u;

            std::vector<uint8_t> zs_wire(srwire, 0u);
            std::vector<RepairHeader> zh(1024u);
            std::vector<const uint8_t*> zp(1024u, zs_wire.data());
            std::vector<size_t> zs(1024u, srwire);
            for (uint32_t k = 0u; k < 1024u; ++k) {
                zh[k] = RepairHeader{0u, 1025u, k, sbase + k, sfl, 0u};
            }
            REQUIRE(is_ok(sdec_pad.add_repair_batch(zh.data(), zp.data(), zs.data(), 1024u, sscr_pad)));
            REQUIRE(sdec_pad.active_equation_count() == 1024u);

            // Two shifted rows on [1, 1026) encoding D[0..1024]=0 and D[1025]=bad padding symbol!
            std::vector<uint8_t> bw0(srwire, 0u);
            std::vector<uint8_t> bw1(srwire, 0u);
            if (field == StreamParityField::GF16) {
                const uint16_t y1025 = stream_source_elem_gf16(1025u);
                const uint16_t v0 = gf16_mul_log(0x0100u, gf16_inv_log(gf16_add(omega16(sc0), y1025)));
                const uint16_t v1 = gf16_mul_log(0x0100u, gf16_inv_log(gf16_add(omega16(sc1), y1025)));
                bw0[0] = static_cast<uint8_t>(v0 & 0xFFu);
                bw0[1] = static_cast<uint8_t>(v0 >> 8u);
                bw1[0] = static_cast<uint8_t>(v1 & 0xFFu);
                bw1[1] = static_cast<uint8_t>(v1 >> 8u);
            } else {
                const uint32_t y1025 = stream_source_elem_gf32(1025u);
                const uint32_t v0 = gf32_mul(0x01000000u, gf32_inv(gf32_add(omega32(sc0), y1025)));
                const uint32_t v1 = gf32_mul(0x01000000u, gf32_inv(gf32_add(omega32(sc1), y1025)));
                for (int q = 0; q < 4; ++q) {
                    bw0[static_cast<size_t>(q) * 2u] = static_cast<uint8_t>((v0 >> (q * 8)) & 0xFFu);
                    bw1[static_cast<size_t>(q) * 2u] = static_cast<uint8_t>((v1 >> (q * 8)) & 0xFFu);
                }
            }
            RepairHeader bh_pad[2] = {
                RepairHeader{1u, 1026u, 1024u, sc0, sfl, 0u},
                RepairHeader{1u, 1026u, 1025u, sc1, sfl, 0u},
            };
            const uint8_t* bp_pad[2] = {bw0.data(), bw1.data()};
            const size_t bs_pad[2] = {srwire, srwire};
            REQUIRE(sdec_pad.add_repair_batch(bh_pad, bp_pad, bs_pad, 2u, sscr_pad) ==
                    Status::InvalidArgument);
            // ComponentTx rolls back stats cleanly on rejection (0 dense, 0 staircase pivots)!
            REQUIRE(sdec_pad.stats().stage3_dense_cauchy_solves == 0u);
            REQUIRE(sdec_pad.stats().stage3_staircase_pivots == 0u);
            REQUIRE(!sdec_pad.has_source_packet(0u));
            REQUIRE(!sdec_pad.has_source_packet(1025u));
            REQUIRE(sdec_pad.pending_recovered_count() == 0u);
            REQUIRE(sdec_pad.active_equation_count() == 1024u);

            // Corrected valid zero shifted rows [1, 1026) prove Schur ran and committed state is intact!
            const uint8_t* bp_ok[2] = {zs_wire.data(), zs_wire.data()};
            REQUIRE(is_ok(sdec_pad.add_repair_batch(bh_pad, bp_ok, bs_pad, 2u, sscr_pad)));
            REQUIRE(sdec_pad.stats().stage3_staircase_pivots > 0u);
            REQUIRE(sdec_pad.has_source_packet(0u));
            REQUIRE(sdec_pad.has_source_packet(1025u));
            REQUIRE(sdec_pad.active_equation_count() == 0u);
        }
    }

    // 8r. Rank #3 (Stage 3b Two-Sided V_4-Coset Compressed Cauchy Apply + Full-Coset s_4
    //     Weights + Astra #165 Shared-Coset Fallback Guard) & Rank #4b (Single-Read Weighted
    //     Flat256 Fold across G in {16, 32, 64, 128, 256}) in GF16 & GF32!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint16_t fl = stream_parity_field_flags(field);
        const uint32_t base_c = (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : 32768u;
        const uint64_t salt = 0xFA57A00400000000ull ^ static_cast<uint64_t>(field);

        // (a) Full-coset Fast-A (E = 48, 256, 1088 [K=68 > 64 multi-tile + SubproductTree!])
        //     with exact required_scratch_bytes at used() % 64 == 37 & odd S!
        for (uint32_t E : {48u, 256u, 1088u}) {
            StreamConfig cfg{};
            cfg.window_size = (E < 64u) ? 64u : E;
            cfg.packet_bytes = (E == 1088u) ? 1409u : ((E == 256u) ? 17u : 1u);
            cfg.parity_field = field;
            cfg.decoder_history_windows = 2u;

            const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
            const size_t req_scr = StreamDecoder::required_scratch_bytes(cfg);
            std::vector<uint8_t> ws_buf(req_ws + 128u);
            std::vector<uint8_t> scr_buf(req_scr + 128u);
            uint8_t* ws_p = reinterpret_cast<uint8_t*>(
                align_up(reinterpret_cast<uintptr_t>(ws_buf.data()), kWorkspaceAlignment));
            uint8_t* scr_p = reinterpret_cast<uint8_t*>(
                align_up(reinterpret_cast<uintptr_t>(scr_buf.data()), kWorkspaceAlignment));
            Workspace dec_ws = Workspace::from_external(ws_p, req_ws + 37u);
            REQUIRE(dec_ws.alloc_bytes(37u, 1u) != nullptr);
            Workspace dec_scr = Workspace::from_external(scr_p, req_scr + 37u);
            REQUIRE(dec_scr.alloc_bytes(37u, 1u) != nullptr);

            const uint64_t s_cur = salt ^ (uint64_t{E} << 8u);
            RecoveryRecorder rec{s_cur, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Use StreamEncoder to generate E exact full-coset repairs fast!
            Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t seq = 0u; seq < E; ++seq) {
                fill_packet(seq, s_cur, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            std::vector<RepairHeader> hdrs(E);
            std::vector<std::vector<uint8_t>> reps(E, std::vector<uint8_t>(enc.repair_wire_bytes()));
            std::vector<const uint8_t*> ptrs(E);
            std::vector<size_t> szs(E);
            for (uint32_t k = 0u; k < E; ++k) {
                REQUIRE(is_ok(enc.emit_repair(reps[k].data(), &hdrs[k], enc_scr)));
                ptrs[k] = reps[k].data();
                szs[k] = reps[k].size();
            }
            // For E == 1088, also exercise an instrumented synchronous parallel dispatcher
            // (`#191` P2 #1) proving parallel multi-tile Fast-A executes and stays bit-exact!
            if (E == 1088u) {
                struct SyncDisp {
                    uint32_t calls = 0u;
                    static void run(void* ctx,
                                    size_t begin,
                                    size_t end,
                                    void (*task)(void*, uint32_t, size_t, size_t) noexcept,
                                    void* task_ctx) noexcept {
                        auto* self = static_cast<SyncDisp*>(ctx);
                        ++self->calls;
                        const size_t n = (end > begin) ? (end - begin) : 0u;
                        if (n <= 1u) {
                            task(task_ctx, 0u, begin, end);
                            return;
                        }
                        const size_t mid = begin + (n / 2u);
                        task(task_ctx, 0u, begin, mid);
                        task(task_ctx, 1u, mid, end);
                    }
                } disp{};
                ParallelForFn pfn{&SyncDisp::run, &disp, 4u};
                REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), ptrs.data(), szs.data(), E, dec_scr, pfn)));
                REQUIRE(disp.calls > 0u);
            } else {
                REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), ptrs.data(), szs.data(), E, dec_scr)));
            }
            REQUIRE(rec.seqs.size() == E);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 1u);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec_scr.heap_allocations() == 0u);
        }

        // (b) Partial-coset Fast-A: unaligned rollover-straddling burst [32755, 32835) (E = 80)
        //     with partial repair coset endpoints!
        {
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 291u;
            cfg.parity_field = field;
            Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
            const uint64_t s_cur = salt ^ 0x32755ull;
            RecoveryRecorder rec{s_cur, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
            REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> rwire(enc.repair_wire_bytes());
            for (uint64_t seq = 32640u; seq < 32860u; ++seq) {
                fill_packet(seq, s_cur, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                const bool lost = (seq >= 32755u && seq < 32835u);  // E = 80 across 32768 rollover!
                if (!lost) {
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
                }
            }
            // Drop first 3 repairs of first coset so repair cosets are also partial!
            for (uint32_t skip = 0u; skip < 3u; ++skip) {
                RepairHeader drop_h{};
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &drop_h, enc_scr)));
            }
            for (uint32_t k = 0u; k < 80u; ++k) {
                RepairHeader h{};
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, enc_scr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), rwire.size(), dec_scr)));
            }
            REQUIRE(rec.seqs.size() == 80u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 1u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // (c) Astra #165 Mandatory Shared-V_4-Coset Guard (a_m == b_c -> fallback to direct!):
        //     Window [8, 56) (E = 48 unknowns; seq 8..15 live in V_4-coset 0) + legal repairs at
        //     coord 0..7 (ALSO in V_4-coset 0, outside [8, 56) -> valid non-colliding Cauchy!)
        //     plus 40 standard repairs at base_c..base_c+39 -> MUST NOT hit 0/0, recovers all 48!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 37u;
            cfg.parity_field = field;
            Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
            const uint64_t s_cur = salt ^ 0x54A4ED00ull;
            RecoveryRecorder rec{s_cur, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<RepairHeader> hdrs(48u);
            std::vector<std::vector<uint8_t>> reps(48u);
            std::vector<const uint8_t*> ptrs(48u);
            std::vector<size_t> szs(48u);
            for (uint32_t k = 0u; k < 48u; ++k) {
                const uint32_t coord = (k < 8u) ? k : (base_c + (k - 8u));
                hdrs[k] = RepairHeader{8u, 56u, k, coord, fl, 0u};
                compute_oracle_repair(hdrs[k], cfg.packet_bytes, field, s_cur, reps[k]);
                ptrs[k] = reps[k].data();
                szs[k] = reps[k].size();
            }
            REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), ptrs.data(), szs.data(), 48u, dec_scr)));
            REQUIRE(rec.seqs.size() == 48u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 1u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // (d) Rank #4b Single-Read Weighted Fold across ALL chunk sizes G in {16, 32, 64, 128, 256}
        //     (both Stage 1 intact chunks & Stage 2 damaged survivor chunks, odd S = 1409)!
        //     Track T3 (`#1020` P1-4): use W = 1024 when testing g_max = 256 so the decoder's
        //     default auto chunk cap (floor_pow2(W/4)) does not silently cap 256 -> 128!
        for (uint32_t g_max : {16u, 32u, 64u, 128u, 256u}) {
            StreamConfig cfg{};
            cfg.window_size = (g_max == 256u) ? 1024u : 512u;
            cfg.packet_bytes = 1409u;
            cfg.parity_field = field;
            cfg.max_chunk_size = g_max;
            cfg.chunk_schedule = StreamChunkSchedule::DyadicRamp;
            Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
            const uint64_t s_cur = salt ^ (uint64_t{g_max} << 20u);
            RecoveryRecorder rec{s_cur, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
            REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> rwire(enc.repair_wire_bytes());
            uint32_t expected_lost = 0u;
            for (uint64_t seq = 0u; seq < 512u; ++seq) {
                fill_packet(seq, s_cur, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                // Keep [0, 256) intact (triggers Stage 1) and drop 4 pkts in [256, 512) (triggers Stage 2)!
                const bool lost = (seq == 260u || seq == 261u || seq == 300u || seq == 400u);
                if (lost) {
                    ++expected_lost;
                } else {
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
                }
            }
            for (uint32_t k = 0u; k < expected_lost; ++k) {
                RepairHeader h{};
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, enc_scr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), rwire.size(), dec_scr)));
            }
            const uint32_t eff_g = (cfg.window_size >= 1024u) ? kStreamCosetSize : g_max;
            uint32_t expected_intact_chunks = 0u;
            for (uint32_t b = 0u; b < 512u; b += eff_g) {
                const bool has_drop =
                    (260u >= b && 260u < b + eff_g) || (261u >= b && 261u < b + eff_g) ||
                    (300u >= b && 300u < b + eff_g) || (400u >= b && 400u < b + eff_g);
                if (!has_drop) {
                    ++expected_intact_chunks;
                }
            }
            REQUIRE(rec.seqs.size() == expected_lost);
            REQUIRE(dec.stats().stage1_chunk_cancellations ==
                    static_cast<uint64_t>(expected_lost) * expected_intact_chunks);
            REQUIRE(dec.stats().stage2_chunk_cancellations > 0u);
            REQUIRE(dec.active_equation_count() == 0u);
        }
    }

    // 8s. Astra-6.2 #191 Complete Closure Suite:
    //     - P0 #1 (a) Interior Hall / Peeling wide-component contradiction rollback
    //     - P0 #1 (b) Fallback 4c / same-coord endpoint-diff wide-component rollback
    //     - P0 #1 (c) Schur C_2 -> Dense C_1 split padding rollback (singleton & deg-2)
    //     - P0 #2 Overlapping 2,050-column dynamic-D Schur solve (GF16 & GF32, zero & nonzero!)
    //     - P1 #1 (a) Multi-unknown future bad-padding eviction rollback
    //     - P1 #1 (b) Contradictory future batch + evicted slot payload + mixed component + pool-full
    //     - P1 #1 (c) Fresh-decoder undersized scratch (4,096 B & mid-sized) horizon rollback!
    {
        struct Log191 {
            std::vector<uint64_t> seqs;
            static void cb(void* ctx, uint64_t seq, const uint8_t*, size_t) noexcept {
                static_cast<Log191*>(ctx)->seqs.push_back(seq);
            }
        };
        const uint16_t fl16 = stream_parity_field_flags(StreamParityField::GF16);
        const uint8_t z2[2] = {0u, 0u};
        const uint8_t nz2[2] = {1u, 0u};

        // 8s-1. P0 #1(a): Interior Hall / Peeling wide-component contradiction (GF16, S=2, W=2050).
        for (int mode = 0; mode < 2; ++mode) {
            StreamConfig cfg{};
            cfg.window_size = 2050u;
            cfg.packet_bytes = 2u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.verify_wire_consistency = true;
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            Log191 log{};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&Log191::cb, &log))));

            RepairHeader ch[3] = {
                RepairHeader{0u, 3u, 0u, 128u, fl16, 0u},
                RepairHeader{0u, 3u, 1u, 129u, fl16, 0u},
                RepairHeader{0u, 2050u, 2u, 45000u, fl16, 0u},
            };
            const uint8_t* cp[3] = {z2, z2, z2};
            const size_t cs[3] = {2u, 2u, 2u};
            REQUIRE(is_ok(dec.add_repair_batch(ch, cp, cs, 3u, scr)));
            REQUIRE(dec.active_equation_count() == 3u);

            const StreamDecoderStats st_before = dec.stats();
            if (mode == 0) {
                // Exact Astra repro: nonzero singleton 0 + zero singleton 1!
                RepairHeader th[2] = {
                    RepairHeader{0u, 1u, 3u, 40000u, fl16, 0u},
                    RepairHeader{1u, 2u, 4u, 40001u, fl16, 0u},
                };
                const uint8_t* tbad[2] = {nz2, z2};
                const size_t ts[2] = {2u, 2u};
                REQUIRE(dec.add_repair_batch(th, tbad, ts, 2u, scr) == Status::InvalidArgument);
                REQUIRE(log.seqs.empty());
                REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1u) &&
                        !dec.has_source_packet(2u));
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 3u);
                REQUIRE(dec.stats().packets_recovered == st_before.packets_recovered);

                const uint8_t* tok[2] = {z2, z2};
                REQUIRE(is_ok(dec.add_repair_batch(th, tok, ts, 2u, scr)));
                REQUIRE(log.seqs.size() == 3u);
                REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1u) &&
                        dec.has_source_packet(2u));
            } else {
                // Degree-2 variant (zero singletons -> forces dense/Hall sub-block before contradiction!):
                RepairHeader th[2] = {
                    RepairHeader{0u, 2u, 3u, 130u, fl16, 0u},
                    RepairHeader{0u, 2u, 4u, 131u, fl16, 0u},
                };
                const uint8_t* tbad[2] = {nz2, z2};
                const size_t ts[2] = {2u, 2u};
                REQUIRE(dec.add_repair_batch(th, tbad, ts, 2u, scr) == Status::InvalidArgument);
                REQUIRE(log.seqs.empty());
                REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1u));
                REQUIRE(dec.active_equation_count() == 3u);

                const uint8_t* tok[2] = {z2, z2};
                REQUIRE(is_ok(dec.add_repair_batch(th, tok, ts, 2u, scr)));
                REQUIRE(log.seqs.size() == 3u);
                REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1u) &&
                        dec.has_source_packet(2u));
            }
        }

        // 8s-2. P0 #1(b): Fallback 4c / same-coord endpoint-diff wide contradiction (GF16, S=2, W=2050).
        {
            StreamConfig cfg{};
            cfg.window_size = 2050u;
            cfg.packet_bytes = 2u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.verify_wire_consistency = true;
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            Log191 log{};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&Log191::cb, &log))));

            RepairHeader ch[3] = {
                RepairHeader{0u, 1026u, 0u, 40000u, fl16, 0u},
                RepairHeader{1u, 1025u, 1u, 40000u, fl16, 0u},
                RepairHeader{0u, 2050u, 2u, 45000u, fl16, 0u},
            };
            const uint8_t* cp[3] = {z2, z2, z2};
            const size_t cs[3] = {2u, 2u, 2u};
            REQUIRE(is_ok(dec.add_repair_batch(ch, cp, cs, 3u, scr)));
            REQUIRE(dec.active_equation_count() == 3u);

            RepairHeader th[2] = {
                RepairHeader{0u, 1u, 3u, 40001u, fl16, 0u},
                RepairHeader{1025u, 1026u, 4u, 40002u, fl16, 0u},
            };
            const uint8_t* tbad[2] = {nz2, z2};
            const size_t ts[2] = {2u, 2u};
            REQUIRE(dec.add_repair_batch(th, tbad, ts, 2u, scr) == Status::InvalidArgument);
            REQUIRE(log.seqs.empty());
            REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1025u));
            REQUIRE(dec.pending_recovered_count() == 0u);
            REQUIRE(dec.active_equation_count() == 3u);

            const uint8_t* tok[2] = {z2, z2};
            REQUIRE(is_ok(dec.add_repair_batch(th, tok, ts, 2u, scr)));
            REQUIRE(log.seqs.size() == 2u);
            REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1025u));
        }

        // 8s-3. P0 #1(c): Split C_2 -> C_1 padding violation (GF16, S=1, W=1025, 1024 committed rows).
        for (int variant = 0; variant < 2; ++variant) {
            StreamConfig cfg{};
            cfg.window_size = 1025u;
            cfg.packet_bytes = 1u;
            cfg.parity_field = StreamParityField::GF16;
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            Log191 log{};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&Log191::cb, &log))));

            std::vector<RepairHeader> zh(1024u);
            std::vector<const uint8_t*> zp(1024u, z2);
            std::vector<size_t> zs(1024u, 2u);
            for (uint32_t k = 0u; k < 1024u; ++k) {
                zh[k] = RepairHeader{0u, 1025u, k, 32768u + k, fl16, 0u};
            }
            REQUIRE(is_ok(dec.add_repair_batch(zh.data(), zp.data(), zs.data(), 1024u, scr)));
            REQUIRE(dec.active_equation_count() == 1024u);

            const uint16_t y1024 = stream_source_elem_gf16(1024u);
            const uint16_t v40k = gf16_inv_log(gf16_add(omega16(40000u), y1024));
            const uint8_t w_d1[2] = {static_cast<uint8_t>(v40k & 0xFFu),
                                     static_cast<uint8_t>(v40k >> 8u)};
            if (variant == 0) {
                // Exact Astra repro: singleton encoding D[1024]=1 (valid S=1!) -> D[0]=0xBCBC fails!
                RepairHeader sh{1024u, 1025u, 1024u, 40000u, fl16, 0u};
                REQUIRE(dec.add_repair_packet(sh, w_d1, 2u, scr) == Status::InvalidArgument);
                REQUIRE(log.seqs.empty());
                REQUIRE(!dec.has_source_packet(1024u) && !dec.has_source_packet(0u));
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 1024u);

                // Retry with zero D[1024]=0 succeeds and recovers all 1,025!
                REQUIRE(is_ok(dec.add_repair_packet(sh, z2, 2u, scr)));
                REQUIRE(log.seqs.size() == 1025u);
                REQUIRE(dec.active_equation_count() == 0u);
            } else {
                // Deg-2 C_2={1024, 1025} -> Dense C_1=[0, 1024) padding split (ZERO singletons!):
                const uint16_t v40k1 = gf16_inv_log(gf16_add(omega16(40001u), y1024));
                const uint8_t w_d1_b[2] = {static_cast<uint8_t>(v40k1 & 0xFFu),
                                           static_cast<uint8_t>(v40k1 >> 8u)};
                RepairHeader bh2[2] = {
                    RepairHeader{1024u, 1026u, 1024u, 40000u, fl16, 0u},
                    RepairHeader{1024u, 1026u, 1025u, 40001u, fl16, 0u},
                };
                const uint8_t* bp_bad[2] = {w_d1, w_d1_b};
                const size_t bs2[2] = {2u, 2u};
                REQUIRE(dec.add_repair_batch(bh2, bp_bad, bs2, 2u, scr) == Status::InvalidArgument);
                REQUIRE(log.seqs.empty());
                REQUIRE(!dec.has_source_packet(1024u) && !dec.has_source_packet(1025u) &&
                        !dec.has_source_packet(0u));
                REQUIRE(dec.active_equation_count() == 1024u);

                const uint8_t* bp_ok[2] = {z2, z2};
                REQUIRE(is_ok(dec.add_repair_batch(bh2, bp_ok, bs2, 2u, scr)));
                REQUIRE(log.seqs.size() == 1026u);
                REQUIRE(dec.active_equation_count() == 0u);
            }
        }

        // 8s-4. P0 #2: Overlapping 2,050-col dynamic-D Schur solve ([0, 1026) & [1024, 2050))
        //       in BOTH GF16 and GF32, with BOTH all-zero wires (exact Astra `#191` input) AND
        //       sparse non-zero payloads (`#232` P2 #3)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 1026u;
            cfg.packet_bytes = (field == StreamParityField::GF32) ? 17u : 5u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 2u;  // ring_cap = 4096
            cfg.decoder_max_active_repairs = 4096u;
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            const uint64_t salt = 0x2050D00000000000ull ^ static_cast<uint64_t>(field);

            const uint16_t fl = stream_parity_field_flags(field);
            const uint32_t cbase = (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : 32768u;
            const size_t rwire = stream_repair_wire_bytes(cfg.packet_bytes, field);

            // Pass 0: Exact all-zero wires (zero-payload solve across all 2,050 unique columns).
            {
                struct AllZeroRec {
                    size_t pkt_bytes;
                    uint32_t count = 0u;
                    bool seen[2050]{};
                    static void cb(void* ctx, uint64_t seq, const uint8_t* data, size_t n) noexcept {
                        auto* self = static_cast<AllZeroRec*>(ctx);
                        REQUIRE(n == self->pkt_bytes);
                        REQUIRE(seq < 2050u && !self->seen[seq]);
                        self->seen[seq] = true;
                        for (size_t b = 0u; b < n; ++b) {
                            REQUIRE(data[b] == 0u);
                        }
                        ++self->count;
                    }
                } zrec{cfg.packet_bytes, 0u, {}};
                StreamDecoder zdec;
                REQUIRE(is_ok(zdec.reset(cfg, ws, StreamRecoverCallback(&AllZeroRec::cb, &zrec))));
                std::vector<uint8_t> zw(rwire, 0u);
                std::vector<RepairHeader> zhdrs(2050u);
                std::vector<const uint8_t*> zptrs(2050u, zw.data());
                std::vector<size_t> zszs(2050u, rwire);
                for (uint32_t k = 0u; k < 2050u; ++k) {
                    const bool left = (k < 1025u);
                    const uint32_t lk = left ? k : (k - 1025u);
                    const uint32_t coord =
                        (lk < 1024u) ? (cbase + lk) : (cbase + (left ? 1024u : 1025u));
                    zhdrs[k] = RepairHeader{left ? 0u : 1024u, left ? 1026u : 2050u, k, coord, fl, 0u};
                }
                REQUIRE(is_ok(zdec.add_repair_batch(zhdrs.data(), zptrs.data(), zszs.data(), 2050u, scr)));
                REQUIRE(zrec.count == 2050u);
                REQUIRE(zdec.active_equation_count() == 0u);
                REQUIRE(zdec.stats().stage3_staircase_pivots > 0u);
                ws.reset();
                scr.reset();
            }

            // Pass 1: Sparse non-zero ground truth on {0, 1024, 1025, 2049} (and zero elsewhere)
            // so we verify exact non-zero payload recovery across BOTH shared & private columns!
            const uint64_t nz_seqs[4] = {0u, 1024u, 1025u, 2049u};
            std::vector<std::vector<uint8_t>> nz_pkts(4u, std::vector<uint8_t>(cfg.packet_bytes));
            for (int t = 0; t < 4; ++t) {
                fill_packet(nz_seqs[t], salt, nz_pkts[t].data(), cfg.packet_bytes);
            }
            struct SparseRec {
                size_t pkt_bytes;
                const uint64_t* nz_seqs;
                const std::vector<std::vector<uint8_t>>* nz_pkts;
                uint32_t count = 0u;
                bool seen[2050]{};
                static void cb(void* ctx, uint64_t seq, const uint8_t* data, size_t n) noexcept {
                    auto* self = static_cast<SparseRec*>(ctx);
                    REQUIRE(n == self->pkt_bytes);
                    REQUIRE(seq < 2050u && !self->seen[seq]);
                    self->seen[seq] = true;
                    const uint8_t* exp = nullptr;
                    for (int t = 0; t < 4; ++t) {
                        if (seq == self->nz_seqs[t]) {
                            exp = (*self->nz_pkts)[static_cast<size_t>(t)].data();
                            break;
                        }
                    }
                    if (exp != nullptr) {
                        REQUIRE(std::memcmp(data, exp, n) == 0);
                    } else {
                        for (size_t b = 0u; b < n; ++b) {
                            REQUIRE(data[b] == 0u);
                        }
                    }
                    ++self->count;
                }
            } srec{cfg.packet_bytes, nz_seqs, &nz_pkts, 0u, {}};

            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&SparseRec::cb, &srec))));

            const size_t q_cnt = stream_plane_count(field);
            const size_t l_b = stream_plane_bytes(cfg.packet_bytes, field);
            const size_t stride = stream_plane_stride(cfg.packet_bytes, field);
            std::vector<std::vector<uint8_t>> nz_pl(4u, std::vector<uint8_t>(q_cnt * stride, 0u));
            for (int t = 0; t < 4; ++t) {
                uint8_t* sp[4]{};
                for (size_t q = 0u; q < q_cnt; ++q) {
                    sp[q] = nz_pl[static_cast<size_t>(t)].data() + q * stride;
                }
                stream_pack_source_to_planes(
                    nz_pkts[static_cast<size_t>(t)].data(), cfg.packet_bytes, field, sp, stride);
            }

            std::vector<RepairHeader> hdrs(2050u);
            std::vector<std::vector<uint8_t>> wires(2050u, std::vector<uint8_t>(rwire, 0u));
            std::vector<const uint8_t*> ptrs(2050u);
            std::vector<size_t> szs(2050u, rwire);
            std::vector<uint8_t> acc_pl(q_cnt * stride);

            for (uint32_t k = 0u; k < 2050u; ++k) {
                const bool left = (k < 1025u);
                const uint32_t lk = left ? k : (k - 1025u);
                const uint32_t coord = (lk < 1024u) ? (cbase + lk) : (cbase + (left ? 1024u : 1025u));
                hdrs[k] = RepairHeader{left ? 0u : 1024u, left ? 1026u : 2050u, k, coord, fl, 0u};

                std::memset(acc_pl.data(), 0, acc_pl.size());
                uint8_t* ap[4]{};
                for (size_t q = 0u; q < q_cnt; ++q) {
                    ap[q] = acc_pl.data() + q * stride;
                }
                for (int t = 0; t < 4; ++t) {
                    const uint64_t s = nz_seqs[t];
                    if (s < hdrs[k].win_start || s >= hdrs[k].win_end_exclusive) continue;
                    const uint8_t* sc[4]{};
                    for (size_t q = 0u; q < q_cnt; ++q) {
                        sc[q] = nz_pl[static_cast<size_t>(t)].data() + q * stride;
                    }
                    if (field == StreamParityField::GF16) {
                        const uint16_t coeff = gf16_inv_log(
                            gf16_add(omega16(static_cast<uint16_t>(coord)), stream_source_elem_gf16(s)));
                        for (size_t b = 0u; b < l_b; ++b) {
                            const uint16_t sv = static_cast<uint16_t>(
                                static_cast<uint16_t>(sc[0][b]) |
                                (static_cast<uint16_t>(sc[1][b]) << 8u));
                            const uint16_t p = gf16_mul_log(sv, coeff);
                            ap[0][b] ^= static_cast<uint8_t>(p & 0xFFu);
                            ap[1][b] ^= static_cast<uint8_t>(p >> 8u);
                        }
                    } else {
                        const uint32_t coeff = gf32_inv(
                            gf32_add(omega32(coord), stream_source_elem_gf32(s)));
                        for (size_t b = 0u; b < l_b; ++b) {
                            const uint32_t sv = static_cast<uint32_t>(sc[0][b]) |
                                                (static_cast<uint32_t>(sc[1][b]) << 8u) |
                                                (static_cast<uint32_t>(sc[2][b]) << 16u) |
                                                (static_cast<uint32_t>(sc[3][b]) << 24u);
                            const uint32_t p = gf32_mul(sv, coeff);
                            ap[0][b] ^= static_cast<uint8_t>(p & 0xFFu);
                            ap[1][b] ^= static_cast<uint8_t>((p >> 8u) & 0xFFu);
                            ap[2][b] ^= static_cast<uint8_t>((p >> 16u) & 0xFFu);
                            ap[3][b] ^= static_cast<uint8_t>((p >> 24u) & 0xFFu);
                        }
                    }
                }
                const uint8_t* cap[4] = {ap[0], ap[1], ap[2], ap[3]};
                stream_pack_planes_to_repair_wire(cap, cfg.packet_bytes, field, wires[k].data());
                ptrs[k] = wires[k].data();
            }
            REQUIRE(is_ok(dec.add_repair_batch(hdrs.data(), ptrs.data(), szs.data(), 2050u, scr)));
            REQUIRE(srec.count == 2050u);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.stats().stage3_staircase_pivots > 0u);
        }

        // 8s-5. P1 #1(a): Multi-unknown future repair with bad padding MUST NOT evict [0, 2)!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 1u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws)));

            RepairHeader h0{0u, 2u, 0u, 128u, fl16, 0u};
            RepairHeader h1{254u, 256u, 1u, 384u, fl16, 0u};
            REQUIRE(is_ok(dec.add_repair_packet(h0, z2, 2u, scr)));
            REQUIRE(is_ok(dec.add_repair_packet(h1, z2, 2u, scr)));
            REQUIRE(dec.active_equation_count() == 2u);

            // Multi-unknown future [254, 257)@384 with wire {0, 150} -> isolates seq 256 as 0x0100!
            RepairHeader h_bad{254u, 257u, 2u, 384u, fl16, 0u};
            const uint8_t bad_pad[2] = {0u, 150u};
            REQUIRE(dec.add_repair_packet(h_bad, bad_pad, 2u, scr) == Status::InvalidArgument);
            REQUIRE(dec.active_equation_count() == 2u);
            REQUIRE(!dec.has_source_packet(256u));

            // Prove [0, 2) survived completely intact by solving (0, 1) with one more repair!
            RepairHeader h_fin{0u, 2u, 3u, 129u, fl16, 0u};
            REQUIRE(is_ok(dec.add_repair_packet(h_fin, z2, 2u, scr)));
            REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1u));
        }

        // 8s-6. P1 #1(b): Contradictory future batch + evicted known slot payload + mixed old
        //       component + pool-full CapacityExceeded MUST ALL preserve retained history!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 1u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            cfg.decoder_max_active_repairs = 16u;
            cfg.verify_wire_consistency = true;
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            Log191 log{};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&Log191::cb, &log))));

            // Store known source packet seq=4 (payload 0xA5, ring slot 4 == 260 & 255!) + [0, 2) eq!
            const uint8_t p4_byte = 0xA5u;
            REQUIRE(is_ok(dec.add_source_packet(4u, &p4_byte, scr)));
            RepairHeader h0{0u, 2u, 0u, 128u, fl16, 0u};
            REQUIRE(is_ok(dec.add_repair_packet(h0, z2, 2u, scr)));
            REQUIRE(dec.active_equation_count() == 1u);

            // (i) 3 conflicting future rows on [260, 262) in one batch -> rolls back eviction & slot 4!
            RepairHeader bh[3] = {
                RepairHeader{260u, 262u, 1u, 384u, fl16, 0u},
                RepairHeader{260u, 262u, 2u, 385u, fl16, 0u},
                RepairHeader{260u, 262u, 3u, 386u, fl16, 0u},
            };
            const uint8_t* bp[3] = {z2, z2, nz2};
            const size_t bs[3] = {2u, 2u, 2u};
            REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, scr) == Status::InvalidArgument);
            REQUIRE(log.seqs.empty());
            REQUIRE(dec.active_equation_count() == 1u);
            REQUIRE(dec.has_source_packet(4u));
            uint8_t got4 = 0u;
            REQUIRE(is_ok(dec.copy_source_packet(4u, &got4)));
            REQUIRE(got4 == p4_byte);

            // (ii) Mixed batch: conflicting future [260, 262) x 3 + valid non-evicting [10, 11) ->
            //      atomic ev_tx rolls back BOTH [10, 11) and eviction so [0, 2) & slot 4 survive!
            RepairHeader mh[4] = {
                bh[0], bh[1], bh[2], RepairHeader{10u, 11u, 4u, 387u, fl16, 0u},
            };
            const uint8_t* mp[4] = {z2, z2, nz2, z2};
            const size_t ms[4] = {2u, 2u, 2u, 2u};
            REQUIRE(dec.add_repair_batch(mh, mp, ms, 4u, scr) == Status::InvalidArgument);
            REQUIRE(log.seqs.empty());
            REQUIRE(!dec.has_source_packet(10u));
            REQUIRE(dec.active_equation_count() == 1u);
            REQUIRE(dec.has_source_packet(4u));

            // Prove [0, 2) still solves (0, 1)!
            RepairHeader h_fin{0u, 2u, 5u, 129u, fl16, 0u};
            REQUIRE(is_ok(dec.add_repair_packet(h_fin, z2, 2u, scr)));
            REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1u));
            REQUIRE(dec.has_source_packet(4u));
            got4 = 0u;
            REQUIRE(is_ok(dec.copy_source_packet(4u, &got4)));
            REQUIRE(got4 == p4_byte);

            // (iii) Pool-full CapacityExceeded on future evicting repair MUST NOT evict known seq=4!
            for (uint32_t k = 0u; k < 16u; ++k) {
                RepairHeader fh{10u, 40u, 10u + k, 400u + k, fl16, 0u};
                REQUIRE(is_ok(dec.add_repair_packet(fh, z2, 2u, scr)));
            }
            REQUIRE(dec.active_equation_count() == 16u);
            RepairHeader ev_full{260u, 262u, 30u, 500u, fl16, 0u};
            REQUIRE(dec.add_repair_packet(ev_full, z2, 2u, scr) == Status::CapacityExceeded);
            REQUIRE(dec.active_equation_count() == 16u);
            REQUIRE(dec.has_source_packet(4u));
            got4 = 0u;
            REQUIRE(is_ok(dec.copy_source_packet(4u, &got4)));
            REQUIRE(got4 == p4_byte);
        }

        // 8s-7. P1 #1(c) & #232 P2 #3: Fresh decoder + undersized scratch (4,096 B AND exact
        //       portable `outer_hwm` hitting inner `direct_list` failure!) MUST leave horizon
        //       unset so subsequent add_source_packet(0) stores and copies cleanly!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 1u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            const size_t full_scr = StreamDecoder::required_scratch_bytes(cfg);

            // Portably measure exact outer allocation high-water mark via a zero-length repair!
            size_t outer_hwm = 0u;
            {
                Workspace ws_m(StreamDecoder::required_workspace_bytes(cfg));
                Workspace scr_m(full_scr);
                StreamDecoder dec_m;
                REQUIRE(is_ok(dec_m.reset(cfg, ws_m)));
                RepairHeader zero_win{0u, 0u, 0u, 384u, fl16, 0u};
                REQUIRE(is_ok(dec_m.add_repair_packet(zero_win, z2, 2u, scr_m)));
                outer_hwm = scr_m.high_water_mark();
                REQUIRE(outer_hwm > 4096u && outer_hwm < full_scr);
            }

            // (a) 4,096 B (fails in outer call_scope) + (b) exact `outer_hwm` (passes outer
            //     allocations and deterministically fails inner preflight / `direct_list`!).
            const size_t exact_fail_sizes[2] = {4096u, outer_hwm};
            const uint64_t probe_seqs[2] = {260u, 10u};
            for (size_t s_cap : exact_fail_sizes) {
                for (uint64_t pseq : probe_seqs) {
                    std::vector<uint8_t> scr_buf(s_cap + kWorkspaceAlignment);
                    uint8_t* scr_p = reinterpret_cast<uint8_t*>(
                        align_up(reinterpret_cast<uintptr_t>(scr_buf.data()), kWorkspaceAlignment));
                    Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
                    Workspace tiny_scr = Workspace::from_external(scr_p, s_cap);
                    StreamDecoder dec;
                    REQUIRE(is_ok(dec.reset(cfg, ws)));

                    RepairHeader fh{pseq, pseq + 1u, 0u, 384u, fl16, 0u};
                    REQUIRE(dec.add_repair_packet(fh, z2, 2u, tiny_scr) == Status::WorkspaceTooSmall);

                    const uint8_t s0 = 0x5Au;
                    Workspace ok_scr(full_scr);
                    REQUIRE(is_ok(dec.add_source_packet(0u, &s0, ok_scr)));
                    REQUIRE(dec.has_source_packet(0u));
                    uint8_t got0 = 0u;
                    REQUIRE(is_ok(dec.copy_source_packet(0u, &got0)));
                    REQUIRE(got0 == s0);
                }
            }
        }

        // 8s-8. Astra-6.2 #232 P0 #1: Wide same-coordinate interval cycle contradiction
        //       (equal-length halves skipped by `<` endpoint reduction!) + 4-cycle + valid
        //       zero-singleton triangle extraction!
        {
            // (a) Exact Astra repro: GF16, S=2, W=2049, committed zero [0, 2049)@40000;
            //     batch zero [0, 1024)@40000, zero [1025, 2049)@40000, nonzero [1024, 1025)@40001!
            StreamConfig cfg{};
            cfg.window_size = 2049u;
            cfg.packet_bytes = 2u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.verify_wire_consistency = true;
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            Log191 log{};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&Log191::cb, &log))));

            RepairHeader c_wide{0u, 2049u, 0u, 40000u, fl16, 0u};
            REQUIRE(is_ok(dec.add_repair_packet(c_wide, z2, 2u, scr)));
            REQUIRE(dec.active_equation_count() == 1u);

            RepairHeader tri_h[3] = {
                RepairHeader{0u, 1024u, 1u, 40000u, fl16, 0u},
                RepairHeader{1025u, 2049u, 2u, 40000u, fl16, 0u},
                RepairHeader{1024u, 1025u, 3u, 40001u, fl16, 0u},
            };
            const uint8_t* tri_bad[3] = {z2, z2, nz2};
            const size_t tri_s[3] = {2u, 2u, 2u};
            REQUIRE(dec.add_repair_batch(tri_h, tri_bad, tri_s, 3u, scr) == Status::InvalidArgument);
            REQUIRE(log.seqs.empty());
            REQUIRE(dec.pending_recovered_count() == 0u);
            REQUIRE(!dec.has_source_packet(1024u));
            REQUIRE(dec.active_equation_count() == 1u);

            // (b) 4-cycle variant: [0, 700), [700, 1400), [1401, 2049)@40000 + nonzero 1400@40001!
            RepairHeader quad_h[4] = {
                RepairHeader{0u, 700u, 4u, 40000u, fl16, 0u},
                RepairHeader{700u, 1400u, 5u, 40000u, fl16, 0u},
                RepairHeader{1401u, 2049u, 6u, 40000u, fl16, 0u},
                RepairHeader{1400u, 1401u, 7u, 40001u, fl16, 0u},
            };
            const uint8_t* quad_bad[4] = {z2, z2, z2, nz2};
            const size_t quad_s[4] = {2u, 2u, 2u, 2u};
            REQUIRE(dec.add_repair_batch(quad_h, quad_bad, quad_s, 4u, scr) == Status::InvalidArgument);
            REQUIRE(log.seqs.empty());
            REQUIRE(dec.pending_recovered_count() == 0u);
            REQUIRE(!dec.has_source_packet(1400u));
            REQUIRE(dec.active_equation_count() == 1u);

            // (c) Corrected retry on the triangle succeeds and recovers packet 1024 as zero!
            const uint8_t* tri_ok[3] = {z2, z2, z2};
            REQUIRE(is_ok(dec.add_repair_batch(tri_h, tri_ok, tri_s, 3u, scr)));
            REQUIRE(log.seqs.size() == 1u && log.seqs[0] == 1024u);
            REQUIRE(dec.has_source_packet(1024u));
            uint8_t got1024[2]{0xFFu, 0xFFu};
            REQUIRE(is_ok(dec.copy_source_packet(1024u, got1024)));
            REQUIRE(got1024[0] == 0u && got1024[1] == 0u);

            // (d) Bonus zero-singleton valid triangle isolation: committed [0, 2049)@40000 encoding
            //     D[1024]=0x1234 + zero [0, 1024)@40000 & [1025, 2049)@40000 -> extracts D[1024]!
            ws.reset();
            scr.reset();
            log.seqs.clear();
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&Log191::cb, &log))));
            const uint16_t d1024 = 0x1234u;
            const uint16_t w1024 = gf16_mul_log(
                d1024, gf16_inv_log(gf16_add(omega16(40000u), stream_source_elem_gf16(1024u))));
            const uint8_t w1024_b[2] = {static_cast<uint8_t>(w1024 & 0xFFu),
                                        static_cast<uint8_t>(w1024 >> 8u)};
            REQUIRE(is_ok(dec.add_repair_packet(c_wide, w1024_b, 2u, scr)));
            REQUIRE(is_ok(dec.add_repair_batch(tri_h, tri_ok, tri_s, 2u, scr)));
            REQUIRE(log.seqs.size() == 1u && log.seqs[0] == 1024u);
            REQUIRE(is_ok(dec.copy_source_packet(1024u, got1024)));
            REQUIRE(got1024[0] == 0x34u && got1024[1] == 0x12u);
        }

        // 8s-9. Astra-6.2 #232 P1 #1: Pool-pressure drain MUST NOT commit horizon movement of
        //       a subsequently CapacityExceeded repair (15+2 case retaining source 6)!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 1u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            cfg.decoder_max_active_repairs = 16u;
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws)));

            const uint8_t s6_byte = 0x6Bu;
            REQUIRE(is_ok(dec.add_source_packet(6u, &s6_byte, scr)));
            for (uint32_t k = 0u; k < 15u; ++k) {
                RepairHeader h{10u, 40u, k, 400u + k, fl16, 0u};
                REQUIRE(is_ok(dec.add_repair_packet(h, z2, 2u, scr)));
            }
            REQUIRE(dec.active_equation_count() == 15u);

            // Row 0 fills slot 16 (min=6, keeps source 6); Row 1 wants min=7 (would evict 6)
            // and hits CapacityExceeded -> source 6 MUST remain retained and readable!
            RepairHeader two_h[2] = {
                RepairHeader{260u, 262u, 15u, 500u, fl16, 0u},
                RepairHeader{261u, 263u, 16u, 501u, fl16, 0u},
            };
            const uint8_t* two_p[2] = {z2, z2};
            const size_t two_s[2] = {2u, 2u};
            REQUIRE(dec.add_repair_batch(two_h, two_p, two_s, 2u, scr) == Status::CapacityExceeded);
            REQUIRE(dec.active_equation_count() == 16u);
            REQUIRE(dec.has_source_packet(6u));
            uint8_t got6 = 0u;
            REQUIRE(is_ok(dec.copy_source_packet(6u, &got6)));
            REQUIRE(got6 == s6_byte);

            // (b) Astra-6.2 #236 P1: Full pool MUST check same-horizon duplicate under live EvictionTx
            //     BEFORE draining on pool pressure (retain source 4 = 0xA5 + 15 rows [10,40), batch
            //     two conflicting [260,261)@388 rows {0,0} and {150,0} -> InvalidArgument, 0 callbacks,
            //     empty FIFO, 15 active eqs, and source 4 intact with 0xA5)!
            cfg.verify_wire_consistency = true;
            ws.reset();
            scr.reset();
            Log191 dup_log{};
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&Log191::cb, &dup_log))));
            const uint8_t s4_byte = 0xA5u;
            REQUIRE(is_ok(dec.add_source_packet(4u, &s4_byte, scr)));
            for (uint32_t k = 0u; k < 15u; ++k) {
                RepairHeader h{10u, 40u, k, 400u + k, fl16, 0u};
                REQUIRE(is_ok(dec.add_repair_packet(h, z2, 2u, scr)));
            }
            REQUIRE(dec.active_equation_count() == 15u);
            const uint8_t valid_d1[2] = {150u, 0u};  // Decodes to valid 1-byte source 0x0001!
            RepairHeader dup_h[2] = {
                RepairHeader{260u, 261u, 15u, 388u, fl16, 0u},
                RepairHeader{260u, 261u, 16u, 388u, fl16, 0u},
            };
            const uint8_t* dup_p[2] = {z2, valid_d1};
            const size_t dup_s[2] = {2u, 2u};
            REQUIRE(dec.add_repair_batch(dup_h, dup_p, dup_s, 2u, scr) == Status::InvalidArgument);
            REQUIRE(dup_log.seqs.empty());
            REQUIRE(dec.pending_recovered_count() == 0u);
            REQUIRE(!dec.has_source_packet(260u));
            REQUIRE(dec.active_equation_count() == 15u);
            REQUIRE(dec.has_source_packet(4u));
            uint8_t got4 = 0u;
            REQUIRE(is_ok(dec.copy_source_packet(4u, &got4)));
            REQUIRE(got4 == s4_byte);
        }

        // 8s-10. Astra-6.2 #232 P1 #2: Fresh mixed batch ([260, 261)@388 bad padding + valid
        //        zero [10, 11)) MUST roll back the positive retention minimum so source 0 stores!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 1u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            Workspace ws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr(StreamDecoder::required_scratch_bytes(cfg));
            Log191 log{};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, ws, StreamRecoverCallback(&Log191::cb, &log))));

            const uint8_t bad_pad[2] = {0u, 150u};
            RepairHeader fm_h[2] = {
                RepairHeader{260u, 261u, 0u, 388u, fl16, 0u},
                RepairHeader{10u, 11u, 1u, 389u, fl16, 0u},
            };
            const uint8_t* fm_p[2] = {bad_pad, z2};
            const size_t fm_s[2] = {2u, 2u};
            REQUIRE(dec.add_repair_batch(fm_h, fm_p, fm_s, 2u, scr) == Status::InvalidArgument);
            REQUIRE(log.seqs.empty());
            REQUIRE(dec.pending_recovered_count() == 0u);
            REQUIRE(!dec.has_source_packet(10u) && !dec.has_source_packet(260u));
            REQUIRE(dec.active_equation_count() == 0u);

            const uint8_t s0_byte = 0x3Cu;
            REQUIRE(is_ok(dec.add_source_packet(0u, &s0_byte, scr)));
            REQUIRE(dec.has_source_packet(0u));
            uint8_t got0 = 0u;
            REQUIRE(is_ok(dec.copy_source_packet(0u, &got0)));
            REQUIRE(got0 == s0_byte);
        }
    }

    // 8t. Wave 2 Speedup (D1-D5), `#282`, Carbon `#378`, & Astra-6.2 `#398` (P0/P1/P2) Suite!
    {
        auto stats_equal = [](const StreamDecoderStats& a, const StreamDecoderStats& b) noexcept {
            return a.source_received == b.source_received &&
                   a.repairs_received == b.repairs_received &&
                   a.packets_recovered == b.packets_recovered &&
                   a.stage1_chunk_cancellations == b.stage1_chunk_cancellations &&
                   a.stage2_chunk_cancellations == b.stage2_chunk_cancellations &&
                   a.stage3_deg1_peels == b.stage3_deg1_peels &&
                   a.stage3_dense_cauchy_solves == b.stage3_dense_cauchy_solves &&
                   a.stage3_staircase_pivots == b.stage3_staircase_pivots &&
                   a.singular_holds == b.singular_holds;
        };

        // 8t-1. `#282` + `#398` P2-7: Conflicting duplicate source packets across BOTH GF16 & GF32,
        //       ALL 6 odd sizes {1, 3, 5, 17, 33, 1409}, right-aligned against a `PROT_NONE` guard
        //       page, flipping a byte in EVERY populated plane, verifying unchanged stats/FIFO/
        //       membership, AND testing an evicted sequence whose ring slot has been reused!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            const uint32_t q_count = stream_plane_count(field);
            for (size_t pkt_sz :
                 {size_t{1u}, size_t{3u}, size_t{5u}, size_t{17u}, size_t{33u}, size_t{1409u}}) {
                const size_t l_bytes = stream_plane_bytes(pkt_sz, field);
                StreamConfig cfg{};
                cfg.window_size = 64u;
                cfg.packet_bytes = pkt_sz;
                cfg.parity_field = field;
                cfg.decoder_history_windows = 4u;  // ring_cap = 256
                cfg.verify_wire_consistency = true;
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(cfg, dws)));

                const uint64_t salt = 0x2820000000000000ull ^
                                      (static_cast<uint64_t>(field) << 16u) ^ pkt_sz;
                std::vector<uint8_t> pkt(pkt_sz);
                std::vector<uint8_t> rwire(enc.repair_wire_bytes());
#if defined(__unix__) || defined(__APPLE__)
                GuardedPageRegion guard_reg(pkt_sz + 64u);
                auto guarded_copy = [&](const std::vector<uint8_t>& src) noexcept -> const uint8_t* {
                    uint8_t* dst = guard_reg.right_aligned(pkt_sz);
                    std::memcpy(dst, src.data(), pkt_sz);
                    return dst;
                };
#else
                auto guarded_copy = [&](const std::vector<uint8_t>& src) noexcept -> const uint8_t* {
                    return src.data();
                };
#endif

                auto verify_retained_dup_and_every_plane = [&](uint64_t target_seq) {
                    fill_packet(target_seq, salt, pkt.data(), pkt_sz);
                    const StreamDecoderStats st_before = dec.stats();
                    const size_t fifo_before = dec.pending_recovered_count();
                    const uint32_t eq_before = dec.active_equation_count();
                    REQUIRE(dec.has_source_packet(target_seq));

                    // Exact duplicate right-aligned against PROT_NONE guard page -> Ok, unchanged!
                    REQUIRE(is_ok(dec.add_source_packet(target_seq, guarded_copy(pkt), dscr)));
                    REQUIRE(stats_equal(dec.stats(), st_before));
                    REQUIRE(dec.pending_recovered_count() == fifo_before);
                    REQUIRE(dec.active_equation_count() == eq_before);
                    REQUIRE(dec.has_source_packet(target_seq));

                    // Flip first & last byte inside EVERY populated plane q (q * l_bytes < pkt_sz)!
                    for (uint32_t q = 0u; q < q_count; ++q) {
                        const size_t lo = static_cast<size_t>(q) * l_bytes;
                        if (lo >= pkt_sz) {
                            break;
                        }
                        const size_t hi = (lo + l_bytes < pkt_sz) ? (lo + l_bytes - 1u) : (pkt_sz - 1u);
                        for (size_t pos : {lo, hi}) {
                            std::vector<uint8_t> forged = pkt;
                            forged[pos] ^= static_cast<uint8_t>(0x5Au ^ q);
                            REQUIRE(dec.add_source_packet(target_seq, guarded_copy(forged), dscr) ==
                                    Status::InvalidArgument);
                            REQUIRE(stats_equal(dec.stats(), st_before));
                            REQUIRE(dec.pending_recovered_count() == fifo_before);
                            REQUIRE(dec.active_equation_count() == eq_before);
                            REQUIRE(dec.has_source_packet(target_seq));
                        }
                    }
                    std::vector<uint8_t> got(pkt_sz, 0u);
                    REQUIRE(is_ok(dec.copy_source_packet(target_seq, got.data())));
                    REQUIRE(got == pkt);
                };

                for (uint64_t seq = 0u; seq < 20u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), pkt_sz);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq != 7u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, guarded_copy(pkt), dscr)));
                    }
                }
                // (a) Directly received packet 3
                verify_retained_dup_and_every_plane(3u);

                // (b) Repair-recovered packet 7 (leaves 1 packet in FIFO to verify FIFO stability!)
                RepairHeader h{};
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), rwire.size(), dscr)));
                REQUIRE(dec.has_source_packet(7u));
                REQUIRE(dec.pending_recovered_count() == 1u);
                verify_retained_dup_and_every_plane(7u);

                // (c) Retained packet 22 while active equations exist
                for (uint64_t seq = 20u; seq < 24u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), pkt_sz);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq >= 22u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, guarded_copy(pkt), dscr)));
                    }
                }
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), rwire.size(), dscr)));
                REQUIRE(dec.active_equation_count() == 1u);
                verify_retained_dup_and_every_plane(22u);

                // (d) Evicted sequence `3` whose ring slot `(3 & 255)` has been reused by `259`!
                for (uint64_t seq = 24u; seq < 270u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), pkt_sz);
                    REQUIRE(is_ok(dec.add_source_packet(seq, guarded_copy(pkt), dscr)));
                }
                REQUIRE(!dec.has_source_packet(3u));
                REQUIRE(dec.has_source_packet(259u));
                const StreamDecoderStats st_ev = dec.stats();
                const size_t fifo_ev = dec.pending_recovered_count();
                std::vector<uint8_t> bogus(pkt_sz, 0xC3u);
                REQUIRE(is_ok(dec.add_source_packet(3u, guarded_copy(bogus), dscr)));
                REQUIRE(stats_equal(dec.stats(), st_ev));
                REQUIRE(dec.pending_recovered_count() == fifo_ev);
                REQUIRE(!dec.has_source_packet(3u));
                REQUIRE(dec.has_source_packet(259u));
                std::vector<uint8_t> got259(pkt_sz, 0u), exp259(pkt_sz, 0u);
                fill_packet(259u, salt, exp259.data(), pkt_sz);
                REQUIRE(is_ok(dec.copy_source_packet(259u, got259.data())));
                REQUIRE(got259 == exp259);
            }
        }

        // 8t-2. D2a/D2b + `#398` P1-3, P2-1, P2-2, P2-8 (updated for Item 3 in-place IFFT4 leaves):
        //       - Cross-gamma persistent in-place IFFT4 leaf reuse across deltas 0 / 15 / 16
        //       - Same-gamma Stage 2 coset-cache large-delta refresh (`P2-2`)
        //       - Full absolute base reused one ring later (`base = 0` vs `base = ring_cap`)
        //       - BOTH `ComponentTx` AND `EvictionTx` rollbacks after in-place IFFT4 leaf use
        //       - `S = 1` super-row padding-ratio gate (`P2-1`)
        //       - Bulk `S = 65536` across BOTH GF16 (`4 KiB`) & GF32 (`2 KiB`) slabs AND BOTH MT
        //         directions (`T_enc=1 -> T_dec=4` AND `T_enc=4 -> T_dec=1`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;

            // (a) Cross-gamma `d_tilde` deltas 0 / 15 / 16 + same-gamma Stage 2 delta refresh (`P2-2`)
            //     Keep `W = 512` (`< 1024`, legacy `chunk_cache` path with `g_max = 128`, 8 leaves/chunk)
            //     so Stage 2 `chunk_cache` refresh & leaf IFFT4 reuse remain directly tested alongside
            //     Wave D `4B.4` (`W >= 1024`, tested in Test 16).
            {
                StreamConfig cfg{};
                cfg.window_size = 512u;
                cfg.packet_bytes = 1409u;
                cfg.parity_field = field;
                cfg.decoder_history_windows = 2u;
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                const uint64_t salt = 0xD2A0151600000000ull ^ static_cast<uint64_t>(field);
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                std::vector<uint8_t> pkt(cfg.packet_bytes);
                const size_t wire = enc.repair_wire_bytes();
                std::vector<uint8_t> rwire(wire);
                RepairHeader h{};
                // In [0, 256) (two g_max=128 chunks): drop [0, 30) so [0,128) is Stage 2 (s=98 > 42,
                // 6 intact leaves [32..128) + 2 damaged [0..32)) and [128,256) is intact Stage 1 (8 leaves).
                for (uint64_t seq = 0u; seq < 256u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq >= 30u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                // Repair 0 (gamma_0): 14 intact leaves [32..256) lazily transform in-place to IFFT4
                // while 2 damaged leaves [0..32) fold via L1d-hot 16-row leaf_tmp!
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 14u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 0u);

                // Advance encoder to DISTINCT gamma_1 (rseq = 16): damaged chunk [0,128)'s 6 intact
                // leaves hit IFFT4 (and intact [128,256) promotes via multi-anchor `s1_banks`!).
                for (uint32_t k = 1u; k < 16u; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 6u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);

                // Add 15 more sources [15, 30) -> leaf 1 [16..32) becomes 100% intact (transforms ONCE!),
                // while prior intact leaves in [32..128) STILL hit IFFT4!
                for (uint64_t seq = 15u; seq < 30u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
                for (uint32_t k = 17u; k < 32u; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 6u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 1u);

                // Add 1 more source (seq = 14) -> leaf 0 still damaged (14 missing), 7 intact leaves hit!
                fill_packet(14u, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(14u, pkt.data(), dscr)));
                for (uint32_t k = 33u; k < 48u; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 7u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);

                // Now add [256, 512) with 150 drops [256..405] (so [384,512) has 106 known > 128/3!)
                // to test P2-2 same-gamma Stage 2 coset-cache refresh when delta grows by >= 16!
                for (uint64_t seq = 256u; seq < 512u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq >= 406u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                // Cache damaged chunk [384, 512) in gamma_3 (rseq = 49) at 106 known rows:
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));  // rseq 49 (gamma_3)
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                // Add 130 known packets [256..385] + 20 more in [386..406) -> delta >= 16 on [384,512)!
                for (uint64_t seq = 256u; seq < 402u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
                // Next repair in SAME gamma_3 (rseq = 50): MUST refresh chunk_cache slot (`P2-2`)!
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));  // rseq 50 (same gamma_3!)
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagChunkCacheRefreshes) >= 1u);

                // Recover all remaining 14 + 4 = 18 unknowns under a finite repair budget (`#457` P2-8)
                // and verify every recovered sequence & byte!
                constexpr uint32_t kRepairBudget = 64u;
                for (uint32_t step = 0u;
                     step < kRepairBudget &&
                     (dec.active_equation_count() > 0u || rec.seqs.size() < 18u);
                     ++step) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                    REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                }
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == 18u);
                std::vector<uint64_t> expected_seqs;
                for (uint64_t s = 0u; s < 14u; ++s) expected_seqs.push_back(s);
                for (uint64_t s = 402u; s < 406u; ++s) expected_seqs.push_back(s);
                std::vector<uint64_t> got_seqs = rec.seqs;
                std::sort(got_seqs.begin(), got_seqs.end());
                REQUIRE(got_seqs == expected_seqs);
            }

            // (b) Same `d_tilde` direct-map slot one ring later across `seq = 32,768` rollover
            //     (`base0 = 31744` -> `base1 = 32768 = base0 + ring_cap`), distinct-gamma `d_tilde`
            //     hits INSIDE both failing `ComponentTx` and `EvictionTx` batches, and exact recovered
            //     sequence set (`#457` P2-6)! Uses `W = 512, hist = 2` (`ring_cap = 1024`) to isolate
            //     legacy chunk-cache + in-place IFFT4 rollback; `4B.4` (`W >= 1024`) rollback is
            //     separately verified in Test 16!
            {
                StreamConfig cfg{};
                cfg.window_size = 512u;
                cfg.packet_bytes = 1409u;
                cfg.parity_field = field;
                cfg.decoder_history_windows = 2u;  // ring_cap = 1024, g_max = 128
                StreamConfig dec_cfg = cfg;
                dec_cfg.verify_wire_consistency = true;
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(dec_cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(dec_cfg));
                const uint64_t salt = 0xD2A05B0000000000ull ^ static_cast<uint64_t>(field);
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(dec_cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                constexpr uint64_t kBase0 = 31744u;  // 31 * 1024: aligned to ring_cap = 1024 & g_max = 256
                constexpr uint64_t kBase1 = 32768u;  // kBase0 + ring_cap: crosses 32,768 rollover & same slot 0!
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                const size_t wire = enc.repair_wire_bytes();
                std::vector<uint8_t> w0(wire), w1(wire), w2(wire), skip_w(wire);
                RepairHeader h0{}, h1{}, h2{}, skip_h{};

                // Fill [31744, 32004) dropping {32000, 32001} so [31744, 32000) is intact (warms `d_tilde[0]`).
                for (uint64_t seq = kBase0; seq < kBase0 + 260u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq != kBase0 + 256u && seq != kBase0 + 257u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                // Emit `h0` in gamma_0 (rseq 0), advance past rest of gamma_0 (rseq 1..15), then emit
                // `h1, h2` in a DISTINCT gamma_1 (rseq 16, 17)!
                REQUIRE(is_ok(enc.emit_repair(w0.data(), &h0, escr)));
                for (uint32_t k = 1u; k < 16u; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(skip_w.data(), &skip_h, escr)));
                }
                REQUIRE(is_ok(enc.emit_repair(w1.data(), &h1, escr)));
                REQUIRE(is_ok(enc.emit_repair(w2.data(), &h2, escr)));
                REQUIRE((h1.repair_coord & ~15u) != (h0.repair_coord & ~15u));

                // Warm in-place IFFT4 leaves of `[31744, 32000)` via valid `h0` (gamma_0):
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(h0, w0.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 16u);
                REQUIRE(dec.active_equation_count() == 1u);

                // Force a TRUE `ComponentTx` rollback via batch `{h1, corrupted h2}` in DISTINCT gamma_1:
                // All committed leaves stay validly in-place IFFT4 across rollback!
                std::vector<uint8_t> w2_bad = w2;
                w2_bad[0] ^= 0xA5u;
                const RepairHeader bad_hs[2] = {h1, h2};
                const uint8_t* bad_ps[2] = {w1.data(), w2_bad.data()};
                const size_t bad_ss[2] = {wire, wire};
                detail::stream_decoder_diag_reset();
                REQUIRE(dec.add_repair_batch(bad_hs, bad_ps, bad_ss, 2u, dscr) ==
                        Status::InvalidArgument);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 8u);
                REQUIRE(rec.seqs.empty());
                REQUIRE(dec.active_equation_count() == 1u);

                // Immediately feed valid `h1`: committed in-place IFFT4 leaves remain exact (zero
                // re-IFFT!) after `ComponentTx` rollback AND recover {32000, 32001} bit-exact!
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 16u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);
                REQUIRE(rec.seqs.size() == 2u);
                REQUIRE(dec.active_equation_count() == 0u);

                // Advance across `seq = 32,768` AND `ring_cap = 1024` so `[32768, 33024)` wraps onto
                // the EXACT SAME ring slots `[0, 256)` as `[31744, 32000)` did one ring earlier!
                for (uint64_t seq = kBase0 + 260u; seq < kBase1 + 260u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq != kBase1 + 256u && seq != kBase1 + 257u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                // Warm in-place IFFT4 leaves of `[32768, 33024)` (freshly wrapped -> 16 transforms!):
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(w0.data(), &h0, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h0, w0.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) >= 16u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 0u);

                // Advance encoder by 16 sources `[33028, 33044)` and step into a DISTINCT gamma from `h0`
                // so the evicting batch (`win_end = 33044 > highest_seq 33027`) MUST open `EvictionTx`
                // AND hit all 16 IFFT4 leaves on `[32768, 33024)` before failing into `rollback_ev_tx`!
                for (uint64_t seq = kBase1 + 260u; seq < kBase1 + 276u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                }
                std::vector<uint8_t> ev0(wire), ev1(wire), ev2(wire);
                RepairHeader eh0{}, eh2{};
                const uint32_t warm_gamma = h0.repair_coord & ~15u;
                for (uint32_t step = 0u; step < 32u; ++step) {
                    REQUIRE(is_ok(enc.emit_repair(ev0.data(), &eh0, escr)));
                    if ((eh0.repair_coord & ~15u) != warm_gamma) {
                        break;
                    }
                }
                REQUIRE((eh0.repair_coord & ~15u) != warm_gamma);
                ev1 = ev0;
                ev1[0] ^= 0xFFu;
                const RepairHeader ev_hs[2] = {eh0, eh0};
                const uint8_t* ev_ps[2] = {ev0.data(), ev1.data()};
                const size_t ev_ss[2] = {wire, wire};
                detail::stream_decoder_diag_reset();
                REQUIRE(dec.add_repair_batch(ev_hs, ev_ps, ev_ss, 2u, dscr) ==
                        Status::InvalidArgument);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 8u);
                // `rollback_ev_tx` restored pre-eviction state & invalidated coset caches!
                REQUIRE(dec.active_equation_count() == 1u);
                REQUIRE(!dec.has_source_packet(kBase1 + 256u));

                // Deliver sources `[33028..33044)` and a fresh repair to recover `{33024, 33025}`:
                // Retained committed leaves `[32768, 33024)` stay exact IFFT4 across rollback!
                for (uint64_t seq = kBase1 + 260u; seq < kBase1 + 276u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(ev2.data(), &eh2, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(eh2, ev2.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 16u);
                REQUIRE(dec.has_source_packet(kBase1 + 256u) && dec.has_source_packet(kBase1 + 257u));
                REQUIRE(dec.active_equation_count() == 0u);

                std::vector<uint64_t> got_seqs = rec.seqs;
                std::sort(got_seqs.begin(), got_seqs.end());
                const std::vector<uint64_t> expected_seqs = {
                    kBase0 + 256u, kBase0 + 257u, kBase1 + 256u, kBase1 + 257u};
                REQUIRE(got_seqs == expected_seqs);
            }

            // (c) `S = 1` super-row padding-ratio gate (`#457` P2-5, `#531` P2-3): assert per-row
            //     fold at `S = 1` (`plane_stride = 64 > 2 * l_bytes`) AND super-row fold on a genuinely
            //     lightly padded positive control (`S = 126` GF16 / `S = 252` GF32 -> `l_bytes = 63`,
            //     `plane_stride = 64`, 1-byte non-zero padding <= `l_bytes`)!
            {
                const size_t pos_bytes = (field == StreamParityField::GF16) ? 126u : 252u;
                for (int mode = 0; mode < 2; ++mode) {
                    const size_t pkt_bytes = (mode == 0) ? 1u : pos_bytes;
                    StreamConfig cfg{};
                    cfg.window_size = 256u;
                    cfg.packet_bytes = pkt_bytes;
                    cfg.parity_field = field;
                    Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                    Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                    Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                    const uint64_t salt =
                        0x5100000000000001ull ^ (static_cast<uint64_t>(field) << 8u) ^
                        static_cast<uint64_t>(mode);
                    RecoveryRecorder rec{salt, pkt_bytes, {}, {}};
                    StreamEncoder enc;
                    StreamDecoder dec;
                    REQUIRE(is_ok(enc.reset(cfg, ews)));
                    REQUIRE(is_ok(dec.reset(
                        cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                    std::vector<uint8_t> pkt(pkt_bytes);
                    for (uint64_t seq = 0u; seq < 256u; ++seq) {
                        fill_packet(seq, salt, pkt.data(), pkt_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                        if (seq != 100u && seq != 101u) {
                            REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                        }
                    }
                    std::vector<uint8_t> rw(enc.repair_wire_bytes());
                    RepairHeader h{};
                    detail::stream_decoder_diag_reset();
                    for (int k = 0; k < 2; ++k) {
                        REQUIRE(is_ok(enc.emit_repair(rw.data(), &h, escr)));
                        REQUIRE(is_ok(dec.add_repair_packet(h, rw.data(), rw.size(), dscr)));
                    }
                    if (mode == 0) {
                        REQUIRE(detail::stream_decoder_diag_get(kDiagSuperRowFold) == 0u);
                        REQUIRE(detail::stream_decoder_diag_get(kDiagPerRowFold) >= 1u);
                    } else {
                        REQUIRE(detail::stream_decoder_diag_get(kDiagSuperRowFold) >= 1u);
                        REQUIRE(detail::stream_decoder_diag_get(kDiagPerRowFold) == 0u);
                    }
                    REQUIRE(rec.seqs.size() == 2u);
                    REQUIRE(dec.active_equation_count() == 0u);
                }
            }

            // (d) Bulk `S = 65536` exercising BOTH GF16 (`4 KiB`) & GF32 (`2 KiB`) fold slabs AND
            //     BOTH asymmetric MT directions (`T_enc=1 -> T_dec=4` AND `T_enc=4 -> T_dec=1`),
            //     asserting multi-partition dispatch on EACH intended parallel side (`#457` P2-7)!
            {
                ThreadPool pool(4u);
                CountingDispatch enc_disp{pool.parallel_for_fn(), {0u}};
                CountingDispatch dec_disp{pool.parallel_for_fn(), {0u}};
                for (int dir = 0; dir < 2; ++dir) {
                    ParallelForFn enc_pfn = (dir == 0) ? ParallelForFn{} : enc_disp.fn(4u);
                    ParallelForFn dec_pfn = (dir == 0) ? dec_disp.fn(4u) : ParallelForFn{};
                    StreamConfig cfg{};
                    cfg.window_size = 512u;
                    cfg.packet_bytes = 65536u;
                    cfg.parity_field = field;
                    cfg.decoder_history_windows = 2u;
                    Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                    Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                    Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                    const uint64_t salt =
                        0x65536D2A00000001ull ^ (static_cast<uint64_t>(field) << 8u) ^
                        static_cast<uint64_t>(dir);
                    RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                    StreamEncoder enc;
                    StreamDecoder dec;
                    REQUIRE(is_ok(enc.reset(cfg, ews)));
                    REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                    std::vector<uint8_t> pkt(cfg.packet_bytes);
                    for (uint64_t seq = 0u; seq < 512u; ++seq) {
                        fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                        if (seq < 400u || seq >= 404u) {
                            REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr, dec_pfn)));
                        }
                    }
                    std::vector<RepairHeader> hs(4u);
                    std::vector<std::vector<uint8_t>> ws(4u, std::vector<uint8_t>(enc.repair_wire_bytes()));
                    enc_disp.reset();
                    dec_disp.reset();
                    detail::stream_decoder_diag_reset();
                    // Repair 0 is cold & underdetermined (1 eq on 4 erasures -> zero Stage 3 solve!),
                    // isolating Stage 1/2 chunk-fold multipart dispatch (`#531` P2-4, `#599` P2-1)!
                    REQUIRE(is_ok(enc.emit_repair(ws[0].data(), &hs[0], escr, enc_pfn)));
                    REQUIRE(is_ok(dec.add_repair_packet(hs[0], ws[0].data(), ws[0].size(), dscr, dec_pfn)));
                    REQUIRE(dec.active_equation_count() == 1u && rec.seqs.empty());
                    if (dir == 0) {
                        REQUIRE(enc_disp.count() == 0u);
                        REQUIRE(dec_disp.count() >= 1u);
                        REQUIRE(detail::stream_decoder_diag_get(kDiagChunkFoldParallel) >= 1u);
                    } else {
                        REQUIRE(enc_disp.count() >= 1u);
                        REQUIRE(dec_disp.count() == 0u);
                        REQUIRE(detail::stream_decoder_diag_get(kDiagChunkFoldParallel) == 0u);
                    }
                    for (uint32_t k = 1u; k < 4u; ++k) {
                        REQUIRE(is_ok(enc.emit_repair(ws[k].data(), &hs[k], escr, enc_pfn)));
                        REQUIRE(is_ok(dec.add_repair_packet(hs[k], ws[k].data(), ws[k].size(), dscr, dec_pfn)));
                    }
                    if (dir == 0) {
                        REQUIRE(enc_disp.count() == 0u);
                    } else {
                        REQUIRE(dec_disp.count() == 0u);
                    }
                    REQUIRE(dec.stats().stage1_chunk_cancellations > 0u);
                    REQUIRE(rec.seqs.size() == 4u);
                    REQUIRE(dec.active_equation_count() == 0u);
                }
            }
        }

        // 8t-3. `#398` P2-9 + Wave B-2B `R2-U6(d)`: Stage 2 `worth_populate` fixtures:
        //       - `W=256, deg_hint == 2` AND `W=1025, deg_hint == 1` (`win_len = 1025 > 1024`
        //         bypasses Item 1 cold-singleton direct Cauchy -> exercises damaged-singleton Stage 2!):
        //       (a) `slot_q in {0, 14}` -> MUST populate (`stage2 += 1`),
        //       (b) dead final lane `slot_q == 15` (both cold AND warm `gamma_0`) -> MUST skip (`stage2 += 0`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            // (i) W=256, 2-erasure (`deg_hint == 2`) Stage 2 `worth_populate` (4 modes):
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;  // Mode 3 warms `gamma_0` via all-known `[0, 64)`!
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xD2C1000000000000ull ^ static_cast<uint64_t>(field);

            for (int mode = 0; mode < 4; ++mode) {
                ScopedDecoderDiag diag_guard;
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> rwire(wire);
                RepairHeader h{};

                for (uint64_t seq = 0u; seq < 64u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
                if (mode == 3) {
                    detail::stream_decoder_diag_reset();
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                    REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                    // Verify `gamma_0` is genuinely warm (`s1_banks[0]` + 4 IFFT4 leaves)!
                    REQUIRE(dec.stats().stage1_chunk_cancellations == 1u);
                    REQUIRE(dec.stats().stage2_chunk_cancellations == 0u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 4u);
                }
                for (uint64_t seq = 64u; seq < 256u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq != 65u && seq != 66u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                const uint32_t target_rseq =
                    (mode == 0) ? 0u : ((mode == 1) ? 14u : 15u);
                while (enc.next_repair_seq() < target_rseq) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                }
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE((h.repair_coord & (kStreamCosetSize - 1u)) == target_rseq);

                const uint64_t s2_before = dec.stats().stage2_chunk_cancellations;
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                const uint64_t s2_delta = dec.stats().stage2_chunk_cancellations - s2_before;
                if (mode <= 1) {
                    REQUIRE(s2_delta == 1u);
                } else {
                    REQUIRE(s2_delta == 0u);
                }
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(rec.seqs.size() == 2u && dec.has_source_packet(65u) &&
                        dec.has_source_packet(66u));
                REQUIRE(dec.active_equation_count() == 0u);
            }

            // (ii) Genuine single-erasure (`deg_hint == 1`) Stage 2 `worth_populate` witness at
            //      `W = 1025` (`win_len = 1025 > 1024` -> bypasses Item 1 cold-singleton gate!):
            //      `slot_q in {0, 14}` populate (`stage2 += 1`), while dead lane `slot_q == 15`
            //      skips speculative population (`stage2 += 0`) with bit-exact 1-erasure recovery!
            StreamConfig cfg_s1{};
            cfg_s1.window_size = 1025u;
            cfg_s1.packet_bytes = 256u;
            cfg_s1.parity_field = field;
            const size_t wire_s1 = stream_repair_wire_bytes(cfg_s1.packet_bytes, field);
            const uint64_t salt_s1 = 0xD2C2000000000000ull ^ static_cast<uint64_t>(field);
            for (uint32_t lane : {0u, 14u, 15u}) {
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg_s1));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg_s1));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg_s1));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg_s1));
                RecoveryRecorder rec{salt_s1, cfg_s1.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg_s1, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg_s1, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                std::vector<uint8_t> pkt(cfg_s1.packet_bytes), rwire(wire_s1);
                RepairHeader h{};
                for (uint64_t seq = 0u; seq < 1025u; ++seq) {
                    fill_packet(seq, salt_s1, pkt.data(), cfg_s1.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq != 17u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                while (enc.next_repair_seq() < lane) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                }
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE((h.repair_coord & (kStreamCosetSize - 1u)) == lane);
                const uint64_t s2_before = dec.stats().stage2_chunk_cancellations;
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire_s1, dscr)));
                const uint64_t s2_delta = dec.stats().stage2_chunk_cancellations - s2_before;
                if (lane < 15u) {
                    REQUIRE(s2_delta == 1u);
                } else {
                    REQUIRE(s2_delta == 0u);
                }
                REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 17u);
                REQUIRE(dec.active_equation_count() == 0u);
            }
        }

        // 8t-4. D3 + `#398` P1-1 & P1-2:
        //       - Pure-MDS O(1) wait bypass + zero-scratch post-window source BEFORE & IMMEDIATELY
        //         AFTER rejecting a conflicting duplicate + bypass staying live afterwards
        //       - Whole-active-set re-establishment of `pure_mds_valid` after source-driven Stage 3
        //       - `#398` P1-1: Source retiring rightmost `[100, 102)` while `[0, 2)` survives ->
        //         source `50` succeeds on 0-byte empty scratch!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            const uint64_t salt = 0xD3B0000000000000ull ^ static_cast<uint64_t>(field);
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t seq = 0u; seq < 300u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if (seq < 200u || seq >= 264u) {
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
            }
            std::vector<RepairHeader> hs(64u);
            std::vector<std::vector<uint8_t>> ws(64u, std::vector<uint8_t>(enc.repair_wire_bytes()));
            for (uint32_t k = 0u; k < 64u; ++k) {
                REQUIRE(is_ok(enc.emit_repair(ws[k].data(), &hs[k], escr)));
            }
            Workspace empty_scr = Workspace::from_external(nullptr, 0u);
            for (uint32_t k = 0u; k < 63u; ++k) {
                const uint64_t mds_before = detail::stream_decoder_diag_get(kDiagPureMdsBypasses);
                REQUIRE(is_ok(dec.add_repair_packet(hs[k], ws[k].data(), ws[k].size(), dscr)));
                REQUIRE(dec.active_equation_count() == k + 1u);
                // Every underdetermined homogeneous repair MUST take the O(1) pure-MDS bypass!
                REQUIRE(detail::stream_decoder_diag_get(kDiagPureMdsBypasses) == mds_before + 1u);
                if (k == 29u) {
                    // Before duplicate rejection: zero-scratch post-window sources succeed!
                    for (uint64_t seq = 300u; seq < 306u; ++seq) {
                        fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), empty_scr)));
                        REQUIRE(dec.has_source_packet(seq));
                    }
                    // Mid-burst exact duplicate (Ok) & corrupted duplicate (InvalidArgument)!
                    REQUIRE(is_ok(dec.add_repair_packet(hs[5], ws[5].data(), ws[5].size(), dscr)));
                    std::vector<uint8_t> bad_rep = ws[5];
                    bad_rep[0] ^= 0x3Cu;
                    REQUIRE(dec.add_repair_packet(hs[5], bad_rep.data(), bad_rep.size(), dscr) ==
                            Status::InvalidArgument);
                    REQUIRE(dec.active_equation_count() == 30u);

                    // `#398` P1-2: IMMEDIATELY after rejecting the conflicting duplicate, zero-scratch
                    // post-window sources MUST STILL SUCCEED and next repair `k = 30` MUST STILL hit
                    // the pure-MDS O(1) bypass!
                    for (uint64_t seq = 306u; seq < 312u; ++seq) {
                        fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), empty_scr)));
                        REQUIRE(dec.has_source_packet(seq));
                    }
                }
            }
            // Repair 63 completes the 64x64 dense block!
            REQUIRE(is_ok(dec.add_repair_packet(hs[63], ws[63].data(), ws[63].size(), dscr)));
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 1u);
            REQUIRE(dec.pending_recovered_count() == 64u);
            std::vector<uint8_t> got(cfg.packet_bytes);
            for (uint64_t seq = 200u; seq < 264u; ++seq) {
                uint64_t out_seq = 0u;
                REQUIRE(dec.pop_recovered(&out_seq, got.data()));
                REQUIRE(out_seq == seq);
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(got == pkt);
            }
            REQUIRE(!dec.pop_recovered(nullptr, nullptr));
            REQUIRE(dec.pending_recovered_count() == 0u);

            // `#398` P1-2b: Whole-active-set re-establishment of `pure_mds_valid` after a source
            // shrinks a homogeneous underdetermined block (deg 64 -> 63 with 10 rows pending)!
            dws.reset();
            ews.reset();
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws)));
            for (uint64_t seq = 0u; seq < 100u; ++seq) {
                fill_packet(seq, salt ^ 1u, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if (seq < 10u || seq >= 74u) {
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
            }
            for (uint32_t k = 0u; k < 10u; ++k) {
                REQUIRE(is_ok(enc.emit_repair(ws[k].data(), &hs[k], escr)));
                REQUIRE(is_ok(dec.add_repair_packet(hs[k], ws[k].data(), ws[k].size(), dscr)));
            }
            // Feed source 10 (inside unknown block -> triggers full Stage 3 on 10 rows, deg 64->63):
            fill_packet(10u, salt ^ 1u, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(10u, pkt.data(), dscr)));
            // Next repair MUST immediately take the re-established O(1) pure-MDS bypass!
            const uint64_t mds_pre_re = detail::stream_decoder_diag_get(kDiagPureMdsBypasses);
            REQUIRE(is_ok(enc.emit_repair(ws[10].data(), &hs[10], escr)));
            REQUIRE(is_ok(dec.add_repair_packet(hs[10], ws[10].data(), ws[10].size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPureMdsBypasses) == mds_pre_re + 1u);

            // `#398` P1-1: Source retiring rightmost `[100, 102)` while `[0, 2)` survives ->
            // `max_active_win_end` drops `102 -> 2`, so source `50` succeeds on 0-byte empty scratch!
            dws.reset();
            ews.reset();
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws)));
            for (uint64_t seq = 0u; seq < 2u; ++seq) {
                fill_packet(seq, salt ^ 2u, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            RepairHeader h_left{}, h_right{};
            std::vector<uint8_t> w_left(enc.repair_wire_bytes()), w_right(enc.repair_wire_bytes());
            REQUIRE(is_ok(enc.emit_repair(w_left.data(), &h_left, escr)));  // [0, 2)
            for (uint64_t seq = 2u; seq < 100u; ++seq) {
                fill_packet(seq, salt ^ 2u, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            REQUIRE(is_ok(enc.advance_window(100u)));
            for (uint64_t seq = 100u; seq < 102u; ++seq) {
                fill_packet(seq, salt ^ 2u, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            REQUIRE(is_ok(enc.emit_repair(w_right.data(), &h_right, escr)));  // [100, 102)
            REQUIRE(is_ok(dec.add_repair_packet(h_left, w_left.data(), w_left.size(), dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h_right, w_right.data(), w_right.size(), dscr)));
            REQUIRE(dec.active_equation_count() == 2u);
            // Source 100 peels `[100, 102)` -> recovers `101` and retires `[100, 102)`!
            fill_packet(100u, salt ^ 2u, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(100u, pkt.data(), dscr)));
            REQUIRE(dec.has_source_packet(101u));
            REQUIRE(dec.active_equation_count() == 1u);
            // Source 50 now sits strictly beyond remaining `[0, 2)` -> MUST succeed on 0-byte scratch!
            fill_packet(50u, salt ^ 2u, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(50u, pkt.data(), empty_scr)));
            REQUIRE(dec.has_source_packet(50u));
        }

        // 8t-5. D5 + Carbon `#378` P2-3 + Astra `#398` P2-10:
        //       - White-box Fast-A vs Direct instrumentation (`E = 24` Direct, `E = 32, 33, 47` Fast-A,
        //         single vs multi x-tile, `cached_tiles` cutoff `16,384` [128x128] vs `16,641` [129x129],
        //         and partial-coset weight set `> 1024` [`E = 1040` unaligned])
        //       - Full 64-offset (`off = 0..63`) exact-capacity `Workspace` & `Scratch` sweep covering
        //         BOTH Fast-A solve AND late lazy-eviction (`ensure_ev_tx_buffers()`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            const uint64_t salt = 0xD5FA570000000000ull ^ static_cast<uint64_t>(field);
            struct FastACase {
                uint32_t W;
                uint32_t E;
                uint64_t drop_begin;
                uint32_t skip_repairs;
                size_t pkt_bytes;
                bool expect_fast_a;
                bool expect_single_x;
                bool expect_cached_tiles;
                bool expect_uncached_tiles;
                bool expect_partial_big_w;
            };
            const FastACase cases[9] = {
                // Direct solver (E < 32):
                {64u, 24u, 0u, 0u, 1409u, false, false, false, false, false},
                // Fast-A lowered threshold boundary & interior (E = 32, 33, 47):
                {32u, 32u, 0u, 0u, 1409u, true, true, false, false, false},
                {64u, 33u, 5u, 0u, 1409u, true, true, false, false, false},
                {64u, 47u, 3u, 2u, 1409u, true, true, false, false, false},
                // Multi-tile Fast-A with single_x_tile vs multi_x_tile + cached_tiles (<= 16,384):
                {1024u, 1024u, 3u, 0u, 1408u, true, true, true, false, false},
                {1024u, 1024u, 0u, 3u, 1409u, true, false, true, false, false},
                // Partial-coset weight set > 1024 (E = 1040 unaligned -> !full_both && E > 1024):
                {2048u, 1040u, 3u, 1u, 64u, true, false, true, false, true},
                // Exact `cached_tiles` cutoff: K_y = K_x = 128 (16,384 <= 16,384 -> cached):
                {2048u, 2048u, 0u, 0u, 16u, true, false, true, false, false},
                // Just above `cached_tiles` cutoff: K_y = K_x = 129 (16,641 > 16,384 -> uncached):
                {4096u, 2064u, 0u, 0u, 16u, true, false, false, true, false},
            };
            for (const FastACase& c : cases) {
                StreamConfig cfg{};
                cfg.window_size = (c.drop_begin + c.E > c.W) ? (c.W * 2u) : c.W;
                cfg.packet_bytes = c.pkt_bytes;
                cfg.parity_field = field;
                cfg.decoder_history_windows = 2u;

                const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
                const size_t req_scr = StreamDecoder::required_scratch_bytes(cfg);
                std::vector<uint8_t> ws_buf(req_ws + 128u);
                std::vector<uint8_t> scr_buf(req_scr + 128u);
                uint8_t* ws_p = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(ws_buf.data()), kWorkspaceAlignment));
                uint8_t* scr_p = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(scr_buf.data()), kWorkspaceAlignment));
                Workspace dws = Workspace::from_external(ws_p, req_ws + 37u);
                REQUIRE(dws.alloc_bytes(37u, 1u) != nullptr);
                Workspace dscr = Workspace::from_external(scr_p, req_scr + 37u);
                REQUIRE(dscr.alloc_bytes(37u, 1u) != nullptr);

                const uint64_t sc = salt ^ (uint64_t{c.E} << 12u) ^ (c.drop_begin << 4u) ^ c.skip_repairs;
                RecoveryRecorder rec{sc, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                const uint64_t total_src = c.drop_begin + c.E;
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                for (uint64_t seq = 0u; seq < total_src; ++seq) {
                    fill_packet(seq, sc, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq < c.drop_begin) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                std::vector<uint8_t> dummy_r(enc.repair_wire_bytes());
                RepairHeader dummy_h{};
                for (uint32_t s = 0u; s < c.skip_repairs; ++s) {
                    REQUIRE(is_ok(enc.emit_repair(dummy_r.data(), &dummy_h, escr)));
                }
                std::vector<RepairHeader> hs(c.E);
                std::vector<std::vector<uint8_t>> ws(c.E, std::vector<uint8_t>(enc.repair_wire_bytes()));
                std::vector<const uint8_t*> ptrs(c.E);
                std::vector<size_t> szs(c.E);
                for (uint32_t k = 0u; k < c.E; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(ws[k].data(), &hs[k], escr)));
                    ptrs[k] = ws[k].data();
                    szs[k] = ws[k].size();
                }

                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), c.E, dscr)));
                REQUIRE(rec.seqs.size() == c.E);
                REQUIRE(dec.stats().stage3_dense_cauchy_solves == 1u);
                REQUIRE(dec.active_equation_count() == 0u);

                if (c.expect_fast_a) {
                    REQUIRE(detail::stream_decoder_diag_get(kDiagFastASolves) == 1u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagDirectDenseSolves) == 0u);
                    const bool used_4b1_fast =
                        (detail::stream_decoder_diag_get(kDiagS4TreeSolves) == 1u) ||
                        (detail::stream_decoder_diag_get(kDiagV8V7FactoredSolves) == 1u) ||
                        (detail::stream_decoder_diag_get(kDiagAdaptiveVbSolves) == 1u);
                    if (!used_4b1_fast) {
                        REQUIRE(detail::stream_decoder_diag_get(kDiagFastASingleXTile) ==
                                (c.expect_single_x ? 1u : 0u));
                        REQUIRE(detail::stream_decoder_diag_get(kDiagFastAMultiXTile) ==
                                (c.expect_single_x ? 0u : 1u));
                        REQUIRE(detail::stream_decoder_diag_get(kDiagFastACachedTiles) ==
                                (c.expect_cached_tiles ? 1u : 0u));
                        REQUIRE(detail::stream_decoder_diag_get(kDiagFastAUncachedTiles) ==
                                (c.expect_uncached_tiles ? 1u : 0u));
                        REQUIRE(detail::stream_decoder_diag_get(kDiagFastAPartialBigWeights) ==
                                (c.expect_partial_big_w ? 1u : 0u));
                    }
                } else {
                    REQUIRE(detail::stream_decoder_diag_get(kDiagFastASolves) == 0u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagDirectDenseSolves) == 1u);
                }
            }

            // Full 64-offset (`off = 0..63`) EXACT-CAPACITY `Workspace` & `Scratch` sweep covering
            // BOTH unaligned Fast-A (`E = 32`) AND late lazy-eviction (`ensure_ev_tx_buffers()`)!
            {
                StreamConfig cfg{};
                cfg.window_size = 64u;
                cfg.packet_bytes = 1409u;
                cfg.parity_field = field;
                cfg.decoder_history_windows = 4u;  // ring_cap = 256
                const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
                const size_t req_scr = StreamDecoder::required_scratch_bytes(cfg);
                const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                const uint64_t sc64 = salt ^ 0x640FF5E700000000ull;

                // Pre-generate source packets [0..264) + 32 Fast-A repairs for [5..37) + 2 late evicting repairs!
                std::vector<std::vector<uint8_t>> pkts(264u, std::vector<uint8_t>(cfg.packet_bytes));
                for (uint64_t s = 0u; s < 37u; ++s) {
                    fill_packet(s, sc64, pkts[s].data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkts[s].data())));
                }
                std::vector<RepairHeader> fast_hs(32u);
                std::vector<std::vector<uint8_t>> fast_ws(32u, std::vector<uint8_t>(wire));
                std::vector<const uint8_t*> fast_ps(32u);
                std::vector<size_t> fast_ss(32u, wire);
                for (uint32_t k = 0u; k < 32u; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(fast_ws[k].data(), &fast_hs[k], escr)));
                    fast_ps[k] = fast_ws[k].data();
                }
                for (uint64_t s = 37u; s < 264u; ++s) {
                    fill_packet(s, sc64, pkts[s].data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkts[s].data())));
                }
                RepairHeader ev_hs[2]{};
                std::vector<uint8_t> ev_w0(wire), ev_w1(wire);
                REQUIRE(is_ok(enc.emit_repair(ev_w0.data(), &ev_hs[0], escr)));
                REQUIRE(is_ok(enc.emit_repair(ev_w1.data(), &ev_hs[1], escr)));
                const uint8_t* ev_ps[2] = {ev_w0.data(), ev_w1.data()};
                const size_t ev_ss[2] = {wire, wire};

                std::vector<uint8_t> ws_raw(req_ws + 128u);
                std::vector<uint8_t> scr_raw(req_scr + 128u);
                uint8_t* ws_aligned = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(ws_raw.data()), kWorkspaceAlignment));
                uint8_t* scr_aligned = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(scr_raw.data()), kWorkspaceAlignment));

                for (size_t off = 0u; off < 64u; ++off) {
                    Workspace dws = Workspace::from_external(ws_aligned, off + req_ws);
                    Workspace dscr = Workspace::from_external(scr_aligned, off + req_scr);
                    if (off > 0u) {
                        REQUIRE(dws.alloc_bytes(off, 1u) != nullptr);
                        REQUIRE(dscr.alloc_bytes(off, 1u) != nullptr);
                    }
                    REQUIRE((dws.used() & 63u) == off && dws.remaining() == req_ws);
                    REQUIRE((dscr.used() & 63u) == off && dscr.remaining() == req_scr);

                    StreamDecoder dec;
                    REQUIRE(is_ok(dec.reset(cfg, dws)));
                    for (uint64_t s = 0u; s < 5u; ++s) {
                        REQUIRE(is_ok(dec.add_source_packet(s, pkts[s].data(), dscr)));
                    }
                    detail::stream_decoder_diag_reset();
                    REQUIRE(is_ok(dec.add_repair_batch(fast_hs.data(), fast_ps.data(), fast_ss.data(), 32u, dscr)));
                    REQUIRE(dscr.used() == off);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagFastASolves) == 1u);
                    REQUIRE(dec.has_source_packet(5u) && dec.has_source_packet(36u));

                    // Feed [37, 262) so highest_seq = 261 with {262, 263} dropped; `ev_hs`
                    // (win_end = 264) gives cand_new_min = 8 > min_retained_seq = 6, opening
                    // `EvictionTx` and lazily allocating its buffers at exact capacity.
                    for (uint64_t s = 37u; s < 262u; ++s) {
                        REQUIRE(is_ok(dec.add_source_packet(s, pkts[s].data(), dscr)));
                    }
                    detail::stream_decoder_diag_reset();
                    REQUIRE(is_ok(dec.add_repair_batch(ev_hs, ev_ps, ev_ss, 2u, dscr)));
                    REQUIRE(dscr.used() == off);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagLazyEvTxAlloc) == 1u);
                    REQUIRE(dec.has_source_packet(262u) && dec.has_source_packet(263u));
                    if (off == 0u || off == 63u) {
                        std::vector<uint8_t> g262(cfg.packet_bytes), g263(cfg.packet_bytes);
                        REQUIRE(is_ok(dec.copy_source_packet(262u, g262.data())));
                        REQUIRE(is_ok(dec.copy_source_packet(263u, g263.data())));
                        REQUIRE(g262 == pkts[262] && g263 == pkts[263]);
                    }
                }
            }
        }

        // 8t-6. D4 + `#398` P2-11: Multi-batch `cancel_batch_known_from_equations` (`>= 17` committed
        //       equations -> 16-eq batch + remainder) MUTATED BEFORE a downstream contradiction
        //       triggers `ComponentTx` rollback -> verify exact residual/FIFO restoration & valid retry!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 1409u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            const uint64_t salt = 0xD400000000000000ull ^ static_cast<uint64_t>(field);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<RepairHeader> hs;
            std::vector<std::vector<uint8_t>> ws;
            auto emit_n = [&](uint32_t n) {
                for (uint32_t k = 0u; k < n; ++k) {
                    RepairHeader h{};
                    std::vector<uint8_t> buf(enc.repair_wire_bytes());
                    REQUIRE(is_ok(enc.emit_repair(buf.data(), &h, escr)));
                    hs.push_back(h);
                    ws.push_back(std::move(buf));
                }
            };
            // Drop [0..40): emit 24 repairs on [0, 20) (`0..23`), then 22 repairs on [0, 40) (`24..45`).
            for (uint64_t seq = 0u; seq < 20u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            emit_n(24u);  // [0, 20)
            for (uint64_t seq = 20u; seq < 40u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            emit_n(22u);  // [0, 40)

            // Admit 18 committed [0, 40) equations (`24..41`, > 16-eq batch cap!).
            std::vector<const uint8_t*> ptrs;
            std::vector<size_t> szs;
            for (size_t k = 24u; k < 42u; ++k) {
                ptrs.push_back(ws[k].data());
                szs.push_back(ws[k].size());
            }
            REQUIRE(is_ok(dec.add_repair_batch(&hs[24], ptrs.data(), szs.data(), 18u, dscr)));
            REQUIRE(dec.active_equation_count() == 18u);

            // Force `ComponentTx` rollback AFTER Wave 1 recovers [0, 20) and runs batched
            // `cancel_batch_known_from_equations` across ALL 18 committed [0, 40) equations
            // (16-eq full batch + remainder), then Wave 2 hits a corrupted surplus [0, 40) row!
            std::vector<RepairHeader> mix_hs;
            std::vector<std::vector<uint8_t>> mix_ws;
            for (size_t k = 0u; k < 20u; ++k) {  // 20 valid [0, 20) rows -> solves Wave 1 cleanly!
                mix_hs.push_back(hs[k]);
                mix_ws.push_back(ws[k]);
            }
            for (size_t k = 42u; k < 45u; ++k) {  // 3 more [0, 40) rows -> 18+3=21 on 20 unknowns!
                mix_hs.push_back(hs[k]);
                mix_ws.push_back(ws[k]);
            }
            mix_ws.back()[0] ^= 0x7Fu;  // Corrupt the 21st [0, 40) row -> fails Wave 2 surplus verify!
            ptrs.clear();
            szs.clear();
            for (size_t k = 0u; k < mix_ws.size(); ++k) {
                ptrs.push_back(mix_ws[k].data());
                szs.push_back(mix_ws[k].size());
            }
            detail::stream_decoder_diag_reset();
            REQUIRE(dec.add_repair_batch(mix_hs.data(), ptrs.data(), szs.data(),
                                         static_cast<uint32_t>(mix_hs.size()), dscr) ==
                    Status::InvalidArgument);
            // Prove multi-batch cancellation (>= 16-eq batch) ACTUALLY ran before rollback!
            REQUIRE(detail::stream_decoder_diag_get(kDiagMultiBatchCancelFull) >= 1u);
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.pending_recovered_count() == 0u);
            REQUIRE(dec.active_equation_count() == 18u);
            REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(20u));

            // Retry validly: 24 valid [0, 20) rows -> cancels all 18 committed [0, 40) eqs in
            // 16-eq + 2-eq batches, then remaining 4 valid [0, 40) rows recover [20, 40)!
            ptrs.clear();
            szs.clear();
            for (size_t k = 0u; k < 24u; ++k) {
                ptrs.push_back(ws[k].data());
                szs.push_back(ws[k].size());
            }
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 24u, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagMultiBatchCancelFull) >= 1u);
            REQUIRE(rec.seqs.size() == 20u);
            REQUIRE(dec.active_equation_count() == 18u);

            ptrs.clear();
            szs.clear();
            for (size_t k = 42u; k < 46u; ++k) {
                ptrs.push_back(ws[k].data());
                szs.push_back(ws[k].size());
            }
            REQUIRE(is_ok(dec.add_repair_batch(&hs[42], ptrs.data(), szs.data(), 4u, dscr)));
            REQUIRE(rec.seqs.size() == 40u);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.pending_recovered_count() == 40u);
            std::vector<uint8_t> got(cfg.packet_bytes);
            for (uint64_t seq = 0u; seq < 40u; ++seq) {
                uint64_t out_seq = 0u;
                REQUIRE(dec.pop_recovered(&out_seq, got.data()));
                REQUIRE(out_seq == seq);
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(got == pkt);
            }
            REQUIRE(!dec.pop_recovered(nullptr, nullptr));
        }

        // 8t-7. D4 + `#398` P2-11: True Staggered Staircase RREF with `m = 74 > 64` RHS inputs
        //       (NO dense sub-block!), explicitly proving BOTH multi-tile RHS accumulation
        //       (`j_hi - j_lo > 64`) AND nonzero clamped lower bound (`j_lo >= 36 > 0`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 128u;
            cfg.packet_bytes = 1409u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            const uint64_t salt = 0xD477000000000000ull ^ static_cast<uint64_t>(field);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<RepairHeader> hs;
            std::vector<std::vector<uint8_t>> ws;
            auto emit_n = [&](uint32_t n) {
                for (uint32_t k = 0u; k < n; ++k) {
                    RepairHeader h{};
                    std::vector<uint8_t> buf(enc.repair_wire_bytes());
                    REQUIRE(is_ok(enc.emit_repair(buf.data(), &h, escr)));
                    hs.push_back(h);
                    ws.push_back(std::move(buf));
                }
            };
            // 3-step staggered staircase on 72 unknowns [0, 72), 74 total rows (2 dependent):
            //   - Group A: 36 rows on [0, 40)  (36 < 40 -> NOT dense)
            //   - Group B: 20 rows on [36, 58) (20 < 22 -> NOT dense)
            //   - Group C: 18 rows on [52, 72) (18 < 20 -> NOT dense)
            //   Singleton batch 0 (0..63) spans j_lo=0..j_hi=74 -> multi-tile RHS (> 64)!
            //   Singleton batch 1 (64..71) depends ONLY on Group B+C (rows 36..73) -> j_lo >= 36 > 0!
            for (uint64_t seq = 0u; seq < 40u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            emit_n(36u);  // [0, 40)
            REQUIRE(is_ok(enc.advance_window(36u)));
            for (uint64_t seq = 40u; seq < 58u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            emit_n(20u);  // [36, 58)
            REQUIRE(is_ok(enc.advance_window(52u)));
            for (uint64_t seq = 58u; seq < 72u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            emit_n(18u);  // [52, 72)
            REQUIRE(hs.size() == 74u);

            // First admit 64 valid rows (`0..63`, 1 full `kBatchChunkSize` chunk -> underdetermined on 72).
            std::vector<const uint8_t*> ptrs(74u);
            std::vector<size_t> szs(74u);
            for (size_t k = 0u; k < 74u; ++k) {
                ptrs[k] = ws[k].data();
                szs[k] = ws[k].size();
            }
            REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 64u, dscr)));
            REQUIRE(dec.active_equation_count() == 64u);
            REQUIRE(rec.seqs.empty());

            // Corrupt dependent row 73 in the remaining 10-row batch -> MUST fail clamped
            // `verify_dependent_rows_zero` and roll back cleanly to the 64 committed rows!
            std::vector<std::vector<uint8_t>> bad_tail(ws.begin() + 64u, ws.end());
            bad_tail.back()[bad_tail.back().size() - 1u] ^= 0x3Au;
            std::vector<const uint8_t*> tail_ptrs(10u);
            std::vector<size_t> tail_szs(10u);
            for (size_t k = 0u; k < 10u; ++k) {
                tail_ptrs[k] = bad_tail[k].data();
                tail_szs[k] = bad_tail[k].size();
            }
            REQUIRE(dec.add_repair_batch(&hs[64], tail_ptrs.data(), tail_szs.data(), 10u, dscr) ==
                    Status::InvalidArgument);
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 64u);

            // Valid final 10 rows complete the 74-row system: MUST trigger BOTH multi-tile RHS
            // (`> 64`) AND nonzero clamped lower bound (`j_lo >= 36 > 0`)!
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(&hs[64], &ptrs[64], &szs[64], 10u, dscr)));
            REQUIRE(dec.stats().stage3_staircase_pivots > 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagRrefMultiTileRhs) >= 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagRrefClampedLo) >= 1u);
            REQUIRE(rec.seqs.size() == 72u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 8t-8. `#398` P0-1: Component-local drain MUST NOT mark global `stage3_quiescent = true`
        //       and strand a valid committed singleton!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 3u;  // Odd S=3 -> 1 logical zero-padding byte in wire[3]!
            cfg.parity_field = field;
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            const uint64_t salt = 0x9001000000000000ull ^ static_cast<uint64_t>(field);
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            const size_t wire = enc.repair_wire_bytes();
            REQUIRE(wire == 4u);
            std::vector<uint8_t> pkt(3u);

            // Emit `eq_bad` on [0, 2) and corrupt so scaled `D[0]` has nonzero padding byte!
            for (uint64_t seq = 0u; seq < 2u; ++seq) {
                fill_packet(seq, salt, pkt.data(), 3u);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            RepairHeader h_bad{}, h_good{}, h_disj{};
            std::vector<uint8_t> w_bad(wire), w_good(wire), w_disj(wire);
            REQUIRE(is_ok(enc.emit_repair(w_bad.data(), &h_bad, escr)));
            if (field == StreamParityField::GF16) {
                const uint16_t scale =
                    static_cast<uint16_t>(omega16(static_cast<uint16_t>(h_bad.repair_coord)) ^ omega16(0u));
                const uint16_t delta = gf16_div(uint16_t{0x0100u}, scale);
                w_bad[1] ^= static_cast<uint8_t>(delta & 0xFFu);
                w_bad[3] ^= static_cast<uint8_t>(delta >> 8u);
            } else {
                const uint32_t scale = omega32(h_bad.repair_coord) ^ omega32(0u);
                const uint32_t delta = gf32_div(uint32_t{0x01000000u}, scale);
                w_bad[0] ^= static_cast<uint8_t>(delta & 0xFFu);
                w_bad[1] ^= static_cast<uint8_t>((delta >> 8u) & 0xFFu);
                w_bad[2] ^= static_cast<uint8_t>((delta >> 16u) & 0xFFu);
                w_bad[3] ^= static_cast<uint8_t>((delta >> 24u) & 0xFFu);
            }

            // Emit valid `eq_good` on [1, 3) and valid disjoint `eq_disj` on [20, 22).
            REQUIRE(is_ok(enc.advance_window(1u)));
            fill_packet(2u, salt, pkt.data(), 3u);
            REQUIRE(is_ok(enc.add_source_packet(2u, pkt.data())));
            REQUIRE(is_ok(enc.emit_repair(w_good.data(), &h_good, escr)));
            for (uint64_t seq = 3u; seq < 20u; ++seq) {
                fill_packet(seq, salt, pkt.data(), 3u);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            REQUIRE(is_ok(enc.advance_window(20u)));
            for (uint64_t seq = 20u; seq < 22u; ++seq) {
                fill_packet(seq, salt, pkt.data(), 3u);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            REQUIRE(is_ok(enc.emit_repair(w_disj.data(), &h_disj, escr)));

            // 1. Commit both deg-2 rows `eq_bad` ([0,2)) and `eq_good` ([1,3)).
            REQUIRE(is_ok(dec.add_repair_packet(h_bad, w_bad.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h_good, w_good.data(), wire, dscr)));
            REQUIRE(dec.active_equation_count() == 2u);

            // 2. Source 1 turns BOTH into deg-1; `eq_bad` fails padding verify first and is
            //    immediately retired (`BUG-04` fix!), returning `InvalidArgument` while leaving
            //    ONLY valid singleton `eq_good` live on `{2}` with `stage3_quiescent = false`!
            fill_packet(1u, salt, pkt.data(), 3u);
            REQUIRE(dec.add_source_packet(1u, pkt.data(), dscr) == Status::InvalidArgument);
            REQUIRE(dec.has_source_packet(1u) && !dec.has_source_packet(2u));
            REQUIRE(dec.active_equation_count() == 1u);

            // 3. Disjoint repair on [20, 22) skips committed `{eq_good}` and returns Ok:
            //    MUST preserve dirty `stage3_quiescent == false`!
            REQUIRE(is_ok(dec.add_repair_packet(h_disj, w_disj.data(), wire, dscr)));
            REQUIRE(dec.active_equation_count() == 2u);
            REQUIRE(!dec.has_source_packet(2u));

            // 5. Post-window source 40 (40 >= max_active_win_end 22) with full scratch MUST NOT
            //    take `fast_no_touch` — MUST peel `eq_good` and recover packet 2 bit-exact!
            fill_packet(40u, salt, pkt.data(), 3u);
            REQUIRE(is_ok(dec.add_source_packet(40u, pkt.data(), dscr)));
            REQUIRE(dec.has_source_packet(2u));
            REQUIRE(dec.active_equation_count() == 1u);
            std::vector<uint8_t> got2(3u, 0u), exp2(3u, 0u);
            fill_packet(2u, salt, exp2.data(), 3u);
            REQUIRE(is_ok(dec.copy_source_packet(2u, got2.data())));
            REQUIRE(got2 == exp2);

            // 8t-8(b). `#457` P0-1 + `#531` P2-2: Test BOTH retirement arms on pre-eviction drain
            //          when a single `add_repair_batch` carries `{disjoint [20, 22), evicting [257, 259)}`
            //          (`cand_new_min = 3`, `ring_cap = 256`):
            //          - Variant 0 (`[1, 3)`): fully expired (`ce.win_end <= retiring_min_seq`),
            //          - Variant 1 (`[1, 5)` with packets 3 & 4 known, packet 2 unknown): partially
            //            expired (`ce.win_end > retiring_min_seq && count_unknown_in_range(1, 3) > 0`).
            for (int variant = 0; variant < 2; ++variant) {
                Workspace ews2(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr2(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws2(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr2(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, 3u, {}, {}};
                StreamEncoder enc2;
                StreamDecoder dec2;
                REQUIRE(is_ok(enc2.reset(cfg, ews2)));
                REQUIRE(is_ok(dec2.reset(
                    cfg, dws2, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                RepairHeader h_good_v = h_good;
                std::vector<uint8_t> w_good_v = w_good;
                RepairHeader h_ev{};
                std::vector<uint8_t> w_ev(wire);
                for (uint64_t s = 0u; s < 259u; ++s) {
                    fill_packet(s, salt, pkt.data(), 3u);
                    REQUIRE(is_ok(enc2.add_source_packet(s, pkt.data())));
                    if (variant == 1 && s == 4u) {
                        REQUIRE(is_ok(enc2.advance_window(1u)));
                        REQUIRE(is_ok(enc2.emit_repair(w_good_v.data(), &h_good_v, escr2)));
                        REQUIRE(h_good_v.win_start == 1u && h_good_v.win_end_exclusive == 5u);
                    }
                }
                REQUIRE(is_ok(enc2.advance_window(257u)));
                REQUIRE(is_ok(enc2.emit_repair(w_ev.data(), &h_ev, escr2)));
                REQUIRE(h_ev.win_start == 257u && h_ev.win_end_exclusive == 259u);

                // Reproduce exact step-2 state: `eq_bad` retired on padding error (`BUG-04`),
                // leaving only valid singleton `eq_good_v` (`[1, 3)` or `[1, 5)`) active with
                // `stage3_quiescent == false` and 0 callbacks emitted so far.
                REQUIRE(is_ok(dec2.add_repair_packet(h_bad, w_bad.data(), wire, dscr2)));
                REQUIRE(is_ok(dec2.add_repair_packet(h_good_v, w_good_v.data(), wire, dscr2)));
                if (variant == 1) {
                    fill_packet(3u, salt, pkt.data(), 3u);
                    REQUIRE(is_ok(dec2.add_source_packet(3u, pkt.data(), dscr2)));
                    fill_packet(4u, salt, pkt.data(), 3u);
                    REQUIRE(is_ok(dec2.add_source_packet(4u, pkt.data(), dscr2)));
                }
                fill_packet(1u, salt, pkt.data(), 3u);
                REQUIRE(dec2.add_source_packet(1u, pkt.data(), dscr2) == Status::InvalidArgument);
                REQUIRE(dec2.active_equation_count() == 1u);
                REQUIRE(rec.seqs.empty());

                // Single batch with disjoint [20, 22) + evicting [257, 259) (advances min_retained -> 3):
                const RepairHeader ev_hs[2] = {h_disj, h_ev};
                const uint8_t* ev_ps[2] = {w_disj.data(), w_ev.data()};
                const size_t ev_ss[2] = {wire, wire};
                REQUIRE(is_ok(dec2.add_repair_batch(ev_hs, ev_ps, ev_ss, 2u, dscr2)));
                // Packet 2 MUST have been emitted bit-exact BEFORE eviction retired the row!
                REQUIRE(rec.seqs.size() == 1u);
                REQUIRE(rec.seqs[0] == 2u);
                // Horizon genuinely advanced to min_retained = 3 (packet 2 evicted AFTER callback)
                // and both [20, 22) and [257, 259) remain active (`eq_good_v` peeled cleanly)!
                REQUIRE(!dec2.has_source_packet(2u));
                if (variant == 1) {
                    REQUIRE(dec2.has_source_packet(3u) && dec2.has_source_packet(4u));
                }
                REQUIRE(dec2.active_equation_count() == 2u);
            }
        }

        // 8t-9. `#398` P0-2 & P0-3:
        //       (a) Same-arena self-config `dec.reset(dec.config(), dws)` with non-default config
        //       (b) Relocated/freed prior arena rebind (`dws.reset(); dws.reserve(larger);`)
        //       (c) `0xAA`-poisoned same-address external arena rebind (zero invalid-bool UB!)
        //       (d) Mid-callback reentrancy rejection + `std::move(dec)` during `on_recover`!
        {
            StreamConfig cfg{};
            cfg.window_size = 512u;
            cfg.packet_bytes = 73u;
            cfg.parity_field = StreamParityField::GF32;
            cfg.chunk_schedule = StreamChunkSchedule::DyadicRamp;
            cfg.max_chunk_size = 64u;
            cfg.key_seed = 0x13579BDFu;
            cfg.decoder_history_windows = 2u;
            cfg.decoder_max_active_repairs = 128u;

            // (a) P0-2: Same-arena self-config reset!
            {
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(cfg, dws)));
                std::vector<uint8_t> pkt(cfg.packet_bytes, 0x42u);
                REQUIRE(is_ok(dec.add_source_packet(0u, pkt.data(), dscr)));

                dws.reset();
                REQUIRE(is_ok(dec.reset(dec.config(), dws)));
                REQUIRE(dec.config().window_size == 512u);
                REQUIRE(dec.config().packet_bytes == 73u);
                REQUIRE(dec.config().parity_field == StreamParityField::GF32);
                REQUIRE(dec.config().chunk_schedule == StreamChunkSchedule::DyadicRamp);
                REQUIRE(dec.config().max_chunk_size == 64u);
                REQUIRE(dec.config().key_seed == 0x13579BDFu);
                REQUIRE(dec.config().decoder_history_windows == 2u);
                REQUIRE(dec.config().decoder_max_active_repairs == 128u);
                REQUIRE(!dec.has_source_packet(0u));
                // Verify decoder works with exact recovered payload under preserved config!
                fill_packet(0u, 0x9002u, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(0u, pkt.data())));
                std::vector<uint8_t> rw(enc.repair_wire_bytes());
                RepairHeader h{};
                REQUIRE(is_ok(enc.emit_repair(rw.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rw.data(), rw.size(), dscr)));
                std::vector<uint8_t> got(cfg.packet_bytes, 0u);
                REQUIRE(is_ok(dec.copy_source_packet(0u, got.data())));
                REQUIRE(got == pkt);
            }

            // (b) P0-3: Relocated/freed arena rebind (`dws.reset(); dws.reserve(larger);` -> ASan UAF test!)
            {
                StreamConfig small_cfg = cfg;
                small_cfg.window_size = 64u;
                small_cfg.packet_bytes = 32u;
                small_cfg.parity_field = StreamParityField::GF16;
                const size_t small_ws = StreamDecoder::required_workspace_bytes(small_cfg);
                const size_t big_ws = StreamDecoder::required_workspace_bytes(cfg);
                Workspace dws(small_ws);
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(small_cfg, dws)));
                dws.reset();
                REQUIRE(dws.reserve(big_ws + 65536u));  // Frees old backing!
                REQUIRE(is_ok(dec.reset(cfg, dws)));    // MUST NOT read freed prior `impl_`!
                REQUIRE(dec.config().window_size == cfg.window_size);
                REQUIRE(dec.config().packet_bytes == cfg.packet_bytes);
            }

            // (c) P0-3: `0xAA`-poisoned same-address external arena rebind (UBSan invalid-bool test!)
            {
                const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
                std::vector<uint8_t> raw(req_ws + 128u, 0xAAu);
                uint8_t* aligned = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(raw.data()), kWorkspaceAlignment));
                Workspace dws = Workspace::from_external(aligned, req_ws);
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(cfg, dws)));
                dws.reset();
                std::memset(aligned, 0xAA, req_ws);  // Poison old `Impl` bytes with invalid bool 0xAA!
                REQUIRE(is_ok(dec.reset(cfg, dws)));
                REQUIRE(dec.config().packet_bytes == cfg.packet_bytes);
            }

            // (d) P0-3 + `#457` P1-1: Mid-callback reentrancy (including `pop_recovered()`!) +
            //     move-ASSIGNMENT (`c->moved = std::move(*c->orig)`) during multi-packet `on_recover`!
            {
                StreamConfig cb_cfg{};
                cb_cfg.window_size = 64u;
                cb_cfg.packet_bytes = 32u;
                cb_cfg.parity_field = StreamParityField::GF16;
                Workspace ews(StreamEncoder::required_workspace_bytes(cb_cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cb_cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cb_cfg));
                Workspace dws_other(StreamDecoder::required_workspace_bytes(cb_cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cb_cfg));

                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cb_cfg, ews)));
                const uint64_t salt = 0x9003CB0000000000ull;
                std::vector<uint8_t> pkt(cb_cfg.packet_bytes);
                for (uint64_t s = 0u; s < 3u; ++s) {
                    fill_packet(s, salt, pkt.data(), cb_cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                const size_t wire = enc.repair_wire_bytes();
                RepairHeader h0{}, h1{};
                std::vector<uint8_t> w0(wire), w1(wire);
                REQUIRE(is_ok(enc.emit_repair(w0.data(), &h0, escr)));
                REQUIRE(is_ok(enc.emit_repair(w1.data(), &h1, escr)));

                auto assert_pop_blocked = [](StreamDecoder& d) noexcept {
                    constexpr uint64_t kSentinelSeq = 0xDEADBEEFCAFEBABEull;
                    uint64_t out_seq = kSentinelSeq;
                    uint8_t out_buf[32]{};
                    std::memset(out_buf, 0xA5, sizeof(out_buf));
                    const size_t pending_before = d.pending_recovered_count();
                    REQUIRE(pending_before >= 1u);
                    REQUIRE(!d.pop_recovered(&out_seq, out_buf));
                    REQUIRE(out_seq == kSentinelSeq);
                    for (uint8_t b : out_buf) {
                        REQUIRE(b == 0xA5u);
                    }
                    REQUIRE(d.pending_recovered_count() == pending_before);
                };

                struct MoveCbCtx {
                    StreamDecoder* orig = nullptr;
                    StreamDecoder moved;
                    StreamConfig cfg{};
                    Workspace* other_ws = nullptr;
                    Workspace* scr = nullptr;
                    RepairHeader dummy_h{};
                    const uint8_t* dummy_p = nullptr;
                    size_t dummy_sz = 0u;
                    uint32_t calls = 0u;
                    void (*check_pop)(StreamDecoder&) noexcept = nullptr;
                } ctx{};
                ctx.cfg = cb_cfg;
                ctx.other_ws = &dws_other;
                ctx.scr = &dscr;
                ctx.dummy_h = h0;
                ctx.dummy_p = w0.data();
                ctx.dummy_sz = wire;
                ctx.check_pop = assert_pop_blocked;

                auto cb = [](void* u, uint64_t seq, const uint8_t* /*data*/, size_t /*bytes*/) noexcept {
                    auto* c = static_cast<MoveCbCtx*>(u);
                    ++c->calls;
                    uint8_t dummy_src[32]{};
                    if (c->calls == 1u) {
                        REQUIRE(seq == 0u);
                        // Re-entrancy blocked on original decoder before move (including `pop_recovered`):
                        REQUIRE(c->orig->reset(c->cfg, *c->other_ws) == Status::InvalidArgument);
                        REQUIRE(c->orig->add_source_packet(10u, dummy_src, *c->scr) ==
                                Status::InvalidArgument);
                        REQUIRE(c->orig->add_repair_packet(c->dummy_h, c->dummy_p, c->dummy_sz, *c->scr) ==
                                Status::InvalidArgument);
                        REQUIRE(c->orig->add_repair_batch(nullptr, nullptr, nullptr, 0u, *c->scr) ==
                                Status::InvalidArgument);
                        c->check_pop(*c->orig);
                        // Move-assign decoder mid-callback -> guard transfers to `moved`!
                        c->moved = std::move(*c->orig);
                        REQUIRE(!c->orig->initialized());
                        REQUIRE(c->moved.initialized());
                        REQUIRE(c->moved.reset(c->cfg, *c->other_ws) == Status::InvalidArgument);
                        REQUIRE(c->moved.add_source_packet(10u, dummy_src, *c->scr) ==
                                Status::InvalidArgument);
                        c->check_pop(c->moved);
                    } else if (c->calls == 2u) {
                        REQUIRE(seq == 1u);
                        // Second packet in same flush wave STILL guards `moved`!
                        REQUIRE(c->moved.reset(c->cfg, *c->other_ws) == Status::InvalidArgument);
                        REQUIRE(c->moved.add_source_packet(10u, dummy_src, *c->scr) ==
                                Status::InvalidArgument);
                        c->check_pop(c->moved);
                    }
                };

                StreamDecoder dec;
                ctx.orig = &dec;
                REQUIRE(is_ok(dec.reset(cb_cfg, dws, StreamRecoverCallback(cb, &ctx))));
                fill_packet(2u, salt, pkt.data(), cb_cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(2u, pkt.data(), dscr)));
                const RepairHeader hs2[2] = {h0, h1};
                const uint8_t* ps2[2] = {w0.data(), w1.data()};
                const size_t ss2[2] = {wire, wire};
                REQUIRE(is_ok(dec.add_repair_batch(hs2, ps2, ss2, 2u, dscr)));
                REQUIRE(ctx.calls == 2u);
                // After callback finishes, `pop_recovered()` drains exact {0, 1} and `moved` works!
                uint64_t pop_seq = 99u;
                std::vector<uint8_t> pop_buf(cb_cfg.packet_bytes, 0u), exp_buf(cb_cfg.packet_bytes, 0u);
                REQUIRE(ctx.moved.pop_recovered(&pop_seq, pop_buf.data()));
                fill_packet(0u, salt, exp_buf.data(), cb_cfg.packet_bytes);
                REQUIRE(pop_seq == 0u && pop_buf == exp_buf);
                REQUIRE(ctx.moved.pop_recovered(&pop_seq, pop_buf.data()));
                fill_packet(1u, salt, exp_buf.data(), cb_cfg.packet_bytes);
                REQUIRE(pop_seq == 1u && pop_buf == exp_buf);
                REQUIRE(!ctx.moved.pop_recovered(&pop_seq, pop_buf.data()));
                fill_packet(3u, salt, pkt.data(), cb_cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(3u, pkt.data())));
                RepairHeader h2{};
                std::vector<uint8_t> w2(wire);
                REQUIRE(is_ok(enc.emit_repair(w2.data(), &h2, escr)));
                REQUIRE(is_ok(ctx.moved.add_repair_packet(h2, w2.data(), wire, dscr)));
                REQUIRE(ctx.moved.has_source_packet(3u));
                std::vector<uint8_t> got3(cb_cfg.packet_bytes, 0u);
                REQUIRE(is_ok(ctx.moved.copy_source_packet(3u, got3.data())));
                REQUIRE(got3 == pkt);

                // (d2) `#457` P2-3 + P1-1: Separate live-callback MOVE-CONSTRUCTOR case!
                {
                    Workspace dws_mc(StreamDecoder::required_workspace_bytes(cb_cfg));
                    struct MoveCtorCtx {
                        StreamDecoder* orig = nullptr;
                        std::optional<StreamDecoder> moved_opt;
                        StreamConfig cfg{};
                        Workspace* other_ws = nullptr;
                        Workspace* scr = nullptr;
                        uint32_t calls = 0u;
                        void (*check_pop)(StreamDecoder&) noexcept = nullptr;
                    } mc{};
                    mc.cfg = cb_cfg;
                    mc.other_ws = &dws_other;
                    mc.scr = &dscr;
                    mc.check_pop = assert_pop_blocked;
                    auto mc_cb = [](void* u, uint64_t seq, const uint8_t* /*data*/, size_t /*bytes*/) noexcept {
                        auto* c = static_cast<MoveCtorCtx*>(u);
                        ++c->calls;
                        uint8_t dummy_src[32]{};
                        if (c->calls == 1u) {
                            REQUIRE(seq == 0u);
                            c->check_pop(*c->orig);
                            // Invoke StreamDecoder(StreamDecoder&&) move constructor mid-callback!
                            c->moved_opt.emplace(std::move(*c->orig));
                            REQUIRE(!c->orig->initialized());
                            REQUIRE(c->moved_opt->initialized());
                            REQUIRE(c->moved_opt->reset(c->cfg, *c->other_ws) == Status::InvalidArgument);
                            REQUIRE(c->moved_opt->add_source_packet(10u, dummy_src, *c->scr) ==
                                    Status::InvalidArgument);
                            c->check_pop(*c->moved_opt);
                        } else if (c->calls == 2u) {
                            REQUIRE(seq == 1u);
                            REQUIRE(c->moved_opt->reset(c->cfg, *c->other_ws) == Status::InvalidArgument);
                            REQUIRE(c->moved_opt->add_source_packet(10u, dummy_src, *c->scr) ==
                                    Status::InvalidArgument);
                            c->check_pop(*c->moved_opt);
                        }
                    };
                    StreamDecoder dec_mc;
                    mc.orig = &dec_mc;
                    REQUIRE(is_ok(dec_mc.reset(cb_cfg, dws_mc, StreamRecoverCallback(mc_cb, &mc))));
                    fill_packet(2u, salt, pkt.data(), cb_cfg.packet_bytes);
                    REQUIRE(is_ok(dec_mc.add_source_packet(2u, pkt.data(), dscr)));
                    REQUIRE(is_ok(dec_mc.add_repair_batch(hs2, ps2, ss2, 2u, dscr)));
                    REQUIRE(mc.calls == 2u);
                    REQUIRE(mc.moved_opt.has_value() && mc.moved_opt->initialized());
                    REQUIRE(mc.moved_opt->pop_recovered(&pop_seq, pop_buf.data()) && pop_seq == 0u);
                    REQUIRE(mc.moved_opt->pop_recovered(&pop_seq, pop_buf.data()) && pop_seq == 1u);
                    REQUIRE(is_ok(mc.moved_opt->add_repair_packet(h2, w2.data(), wire, dscr)));
                    REQUIRE(mc.moved_opt->has_source_packet(3u));
                }
            }

            // (e) `#428` P1-2 + `#457` P2-3: BOTH move-assignment overwrite AND actual `~StreamDecoder()`
            //     destruction in callback 1 MUST suppress callback 2 (never invokes detached `user_ctx`!).
            {
                StreamConfig cb_cfg{};
                cb_cfg.window_size = 64u;
                cb_cfg.packet_bytes = 32u;
                cb_cfg.parity_field = StreamParityField::GF16;
                Workspace ews(StreamEncoder::required_workspace_bytes(cb_cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cb_cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cb_cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cb_cfg));
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cb_cfg, ews)));
                const uint64_t salt = 0x4281020000000000ull;
                std::vector<uint8_t> pkt(cb_cfg.packet_bytes);
                for (uint64_t s = 0u; s < 3u; ++s) {
                    fill_packet(s, salt, pkt.data(), cb_cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                const size_t wire = enc.repair_wire_bytes();
                RepairHeader h0{}, h1{};
                std::vector<uint8_t> w0(wire), w1(wire);
                REQUIRE(is_ok(enc.emit_repair(w0.data(), &h0, escr)));
                REQUIRE(is_ok(enc.emit_repair(w1.data(), &h1, escr)));
                const RepairHeader hs2[2] = {h0, h1};
                const uint8_t* ps2[2] = {w0.data(), w1.data()};
                const size_t ss2[2] = {wire, wire};

                // (e1) Move-assignment overwrite inside callback 1:
                {
                    struct DetachCbCtx {
                        StreamDecoder* dec = nullptr;
                        uint32_t calls = 0u;
                        bool destroyed_ctx = false;
                    } ctx{};
                    auto cb = [](void* u, uint64_t seq, const uint8_t* /*data*/, size_t /*bytes*/) noexcept {
                        auto* c = static_cast<DetachCbCtx*>(u);
                        REQUIRE(!c->destroyed_ctx);
                        ++c->calls;
                        REQUIRE(seq == 0u);
                        *c->dec = StreamDecoder{};
                        c->destroyed_ctx = true;
                    };
                    StreamDecoder dec;
                    ctx.dec = &dec;
                    REQUIRE(is_ok(dec.reset(cb_cfg, dws, StreamRecoverCallback(cb, &ctx))));
                    fill_packet(2u, salt, pkt.data(), cb_cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(2u, pkt.data(), dscr)));
                    REQUIRE(is_ok(dec.add_repair_batch(hs2, ps2, ss2, 2u, dscr)));
                    REQUIRE(ctx.calls == 1u);
                    REQUIRE(!dec.initialized());
                }

                // (e2) Real `~StreamDecoder()` destructor invoked inside callback 1 (`#457` P2-3)!
                {
                    dws.reset();
                    struct DtorCbCtx {
                        std::optional<StreamDecoder>* opt_dec = nullptr;
                        uint32_t calls = 0u;
                        bool destroyed_ctx = false;
                    } ctx{};
                    auto cb = [](void* u, uint64_t seq, const uint8_t* /*data*/, size_t /*bytes*/) noexcept {
                        auto* c = static_cast<DtorCbCtx*>(u);
                        REQUIRE(!c->destroyed_ctx);
                        ++c->calls;
                        REQUIRE(seq == 0u);
                        // Directly invoke ~StreamDecoder() while outer `dws` & `dscr` stay alive!
                        c->opt_dec->reset();
                        c->destroyed_ctx = true;
                    };
                    std::optional<StreamDecoder> opt_dec;
                    opt_dec.emplace();
                    ctx.opt_dec = &opt_dec;
                    REQUIRE(is_ok(opt_dec->reset(cb_cfg, dws, StreamRecoverCallback(cb, &ctx))));
                    fill_packet(2u, salt, pkt.data(), cb_cfg.packet_bytes);
                    REQUIRE(is_ok(opt_dec->add_source_packet(2u, pkt.data(), dscr)));
                    REQUIRE(is_ok(opt_dec->add_repair_batch(hs2, ps2, ss2, 2u, dscr)));
                    REQUIRE(ctx.calls == 1u);  // Callback 2 suppressed cleanly by ~StreamDecoder()!
                    REQUIRE(!opt_dec.has_value());
                }
            }

            // (f) `#428` P1-1 + `#457` P2-4: Exact-byte reset acceptance boundary (`exact_end` accepts,
            //     `exact_end - 1` rejects without touching live `Impl` or workspace mark!) across ALL
            //     64 starting offsets & BOTH parity fields, plus same-arena big-config rejection!
            {
                StreamConfig small_cfg{};
                small_cfg.window_size = 16u;
                small_cfg.packet_bytes = 64u;
                small_cfg.parity_field = StreamParityField::GF16;
                StreamConfig big_cfg{};
                big_cfg.window_size = 1024u;
                big_cfg.packet_bytes = 65536u;
                big_cfg.parity_field = StreamParityField::GF32;

                Workspace ews(StreamEncoder::required_workspace_bytes(small_cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(small_cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(small_cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(small_cfg));
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(small_cfg, ews)));
                REQUIRE(is_ok(dec.reset(small_cfg, dws)));

                const uint64_t salt = 0x4281010000000000ull;
                std::vector<uint8_t> pkt(small_cfg.packet_bytes);
                for (uint64_t s = 0u; s < 4u; ++s) {
                    fill_packet(s, salt, pkt.data(), small_cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    if (s != 2u) {
                        REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                    }
                }
                dws.reset();
                REQUIRE(dec.reset(big_cfg, dws) == Status::WorkspaceTooSmall);
                REQUIRE(dws.used() == 0u);
                REQUIRE(dec.config().window_size == 16u);
                REQUIRE(dec.config().packet_bytes == 64u);
                REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(3u));
                std::vector<uint8_t> got(small_cfg.packet_bytes, 0u), exp(small_cfg.packet_bytes, 0u);
                fill_packet(0u, salt, exp.data(), small_cfg.packet_bytes);
                REQUIRE(is_ok(dec.copy_source_packet(0u, got.data())));
                REQUIRE(got == exp);
                RepairHeader h{};
                std::vector<uint8_t> rw(enc.repair_wire_bytes());
                REQUIRE(is_ok(enc.emit_repair(rw.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rw.data(), rw.size(), dscr)));
                fill_packet(2u, salt, exp.data(), small_cfg.packet_bytes);
                REQUIRE(is_ok(dec.copy_source_packet(2u, got.data())));
                REQUIRE(got == exp);

                // Exact-byte acceptance boundary sweep across ALL 64 starting offsets & BOTH fields:
                for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
                    StreamConfig target_cfg{};
                    target_cfg.window_size = 128u;
                    target_cfg.packet_bytes = 73u;
                    target_cfg.parity_field = field;
                    target_cfg.decoder_history_windows = 2u;
                    target_cfg.decoder_max_active_repairs = 64u;

                    StreamConfig live_cfg{};
                    live_cfg.window_size = 16u;
                    live_cfg.packet_bytes = 32u;
                    live_cfg.parity_field = field;
                    live_cfg.decoder_history_windows = 1u;
                    live_cfg.decoder_max_active_repairs = 16u;

                    const size_t req_ws = StreamDecoder::required_workspace_bytes(target_cfg);
                    std::vector<uint8_t> raw(req_ws + 256u, 0u);
                    uint8_t* aligned = reinterpret_cast<uint8_t*>(
                        align_up(reinterpret_cast<uintptr_t>(raw.data()), kWorkspaceAlignment));

                    Workspace live_ews(StreamEncoder::required_workspace_bytes(live_cfg));
                    Workspace live_escr(StreamEncoder::required_scratch_bytes(live_cfg));
                    Workspace live_dscr(StreamDecoder::required_scratch_bytes(live_cfg));
                    StreamEncoder live_enc;
                    REQUIRE(is_ok(live_enc.reset(live_cfg, live_ews)));
                    std::vector<std::vector<uint8_t>> lpkts(4u, std::vector<uint8_t>(live_cfg.packet_bytes));
                    for (uint64_t s = 0u; s < 4u; ++s) {
                        fill_packet(s, salt ^ static_cast<uint64_t>(field), lpkts[s].data(),
                                    live_cfg.packet_bytes);
                        REQUIRE(is_ok(live_enc.add_source_packet(s, lpkts[s].data())));
                    }
                    RepairHeader lh{};
                    std::vector<uint8_t> lrw(live_enc.repair_wire_bytes());
                    REQUIRE(is_ok(live_enc.emit_repair(lrw.data(), &lh, live_escr)));

                    for (size_t off = 0u; off < 64u; ++off) {
                        // 1. Measure exact end mark of a successful reset at starting offset `off`.
                        Workspace probe_ws = Workspace::from_external(aligned, off + req_ws);
                        if (off > 0u) {
                            REQUIRE(probe_ws.alloc_bytes(off, 1u) != nullptr);
                        }
                        StreamDecoder probe_dec;
                        REQUIRE(is_ok(probe_dec.reset(target_cfg, probe_ws)));
                        const size_t exact_end = probe_ws.used();
                        REQUIRE(exact_end > off && exact_end <= off + req_ws);

                        // 2. Repeat with EXACT capacity `exact_end` -> MUST succeed at `exact_end`!
                        Workspace exact_ws = Workspace::from_external(aligned, exact_end);
                        if (off > 0u) {
                            REQUIRE(exact_ws.alloc_bytes(off, 1u) != nullptr);
                        }
                        StreamDecoder ok_dec;
                        REQUIRE(is_ok(ok_dec.reset(target_cfg, exact_ws)));
                        REQUIRE(exact_ws.used() == exact_end);

                        // 3. Seed a live `live_cfg` decoder inside the SAME overlapping arena sized
                        //    to `exact_end - 1` (1 byte short of `target_cfg`), rewind to `off`,
                        //    and assert `WorkspaceTooSmall` leaves BOTH `used() == off` AND live
                        //    decoder state/payloads 100% intact!
                        Workspace short_ws = Workspace::from_external(aligned, exact_end - 1u);
                        if (off > 0u) {
                            REQUIRE(short_ws.alloc_bytes(off, 1u) != nullptr);
                        }
                        const Workspace::Mark off_mark = short_ws.mark();
                        StreamDecoder live_dec;
                        REQUIRE(is_ok(live_dec.reset(live_cfg, short_ws)));
                        for (uint64_t s : {uint64_t{0u}, uint64_t{1u}, uint64_t{3u}}) {
                            REQUIRE(is_ok(live_dec.add_source_packet(s, lpkts[s].data(), live_dscr)));
                        }
                        short_ws.rewind(off_mark);
                        REQUIRE(live_dec.reset(target_cfg, short_ws) == Status::WorkspaceTooSmall);
                        REQUIRE(short_ws.used() == off);
                        REQUIRE(live_dec.config().window_size == 16u);
                        REQUIRE(live_dec.config().packet_bytes == 32u);
                        REQUIRE(live_dec.has_source_packet(0u) && !live_dec.has_source_packet(2u));
                        std::vector<uint8_t> lgot(live_cfg.packet_bytes, 0u);
                        REQUIRE(is_ok(live_dec.copy_source_packet(0u, lgot.data())));
                        REQUIRE(lgot == lpkts[0]);
                        if (off == 0u || off == 63u) {
                            REQUIRE(is_ok(live_dec.add_repair_packet(lh, lrw.data(), lrw.size(), live_dscr)));
                            REQUIRE(is_ok(live_dec.copy_source_packet(2u, lgot.data())));
                            REQUIRE(lgot == lpkts[2]);
                        }
                    }
                }
            }
        }
    }

    // 8u. Mode 2 Encoder Wave 2 Review Regressions (`#363` P2 #5, #6, #7 — folded per `#413`)!
    {
        // 8u-1. `#363` P2 #5: 64-offset EXACT-CAPACITY (0 slack) StreamEncoder workspace & scratch
        //       sizing + exact scratch rewind on success AND WorkspaceTooSmall failure!
        struct EncCapCase {
            uint32_t W;
            size_t S;
            StreamParityField field;
        };
        const EncCapCase enc_cases[7] = {
            {16u, 64u, StreamParityField::GF16},
            {16u, 2048u, StreamParityField::GF16},
            {64u, 73u, StreamParityField::GF16},
            {64u, 2049u, StreamParityField::GF32},
            {512u, 1408u, StreamParityField::GF16},
            {2048u, 1408u, StreamParityField::GF16},
            {2048u, 2048u, StreamParityField::GF32},
        };
        for (const EncCapCase& c : enc_cases) {
            StreamConfig cfg{};
            cfg.window_size = c.W;
            cfg.packet_bytes = c.S;
            cfg.parity_field = c.field;
            const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
            const size_t req_sc = StreamEncoder::required_scratch_bytes(cfg);
            REQUIRE(req_ws > 0u && req_sc > 0u);

            const uint64_t salt = 0x3635000000000000ull ^ (uint64_t{c.W} << 16u) ^ c.S ^
                                  static_cast<uint64_t>(c.field);
            const size_t wire = stream_repair_wire_bytes(c.S, c.field);
            std::vector<uint8_t> pkt(c.S);
            std::vector<uint8_t> rep_buf(16u * wire);
            uint8_t* ptrs[16]{};
            RepairHeader hdrs[16]{};
            for (uint32_t k = 0u; k < 16u; ++k) {
                ptrs[k] = rep_buf.data() + static_cast<size_t>(k) * wire;
            }
            std::vector<uint8_t> ws_raw(req_ws + 128u);
            std::vector<uint8_t> sc_raw(req_sc + 128u);
            std::vector<uint8_t> tiny_raw(256u);
            uint8_t* ws_p = reinterpret_cast<uint8_t*>(
                align_up(reinterpret_cast<uintptr_t>(ws_raw.data()), kWorkspaceAlignment));
            uint8_t* sc_p = reinterpret_cast<uint8_t*>(
                align_up(reinterpret_cast<uintptr_t>(sc_raw.data()), kWorkspaceAlignment));
            uint8_t* tiny_p = reinterpret_cast<uint8_t*>(
                align_up(reinterpret_cast<uintptr_t>(tiny_raw.data()), kWorkspaceAlignment));

            for (size_t off = 0u; off < 64u; ++off) {
                Workspace ews = Workspace::from_external(ws_p, off + req_ws);
                Workspace esc = Workspace::from_external(sc_p, off + req_sc);
                if (off > 0u) {
                    REQUIRE(ews.alloc_bytes(off, 1u) != nullptr);
                    REQUIRE(esc.alloc_bytes(off, 1u) != nullptr);
                }
                REQUIRE((ews.used() & 63u) == off && ews.remaining() == req_ws);
                REQUIRE((esc.used() & 63u) == off && esc.remaining() == req_sc);

                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                const uint32_t n_src = (c.W >= 36u) ? 36u : c.W;
                for (uint64_t s = 0u; s < n_src; ++s) {
                    fill_packet(s, salt, pkt.data(), c.S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                const size_t sc_before = esc.used();
                REQUIRE(is_ok(enc.emit_repair_batch(16u, ptrs, hdrs, esc)));
                REQUIRE(esc.used() == sc_before);
                if (off == 0u || off == 63u) {
                    std::vector<uint8_t> oracle;
                    compute_oracle_repair(hdrs[0], c.S, c.field, salt, oracle);
                    REQUIRE(std::memcmp(ptrs[0], oracle.data(), wire) == 0);
                }
                Workspace tiny_sc = Workspace::from_external(tiny_p, off + 64u);
                if (off > 0u) {
                    REQUIRE(tiny_sc.alloc_bytes(off, 1u) != nullptr);
                }
                const size_t tiny_before = tiny_sc.used();
                REQUIRE(enc.emit_repair_batch(16u, ptrs, hdrs, tiny_sc) == Status::WorkspaceTooSmall);
                REQUIRE(tiny_sc.used() == tiny_before);
            }
        }

        // 8u-2. `#363` P2 #6: Direct-wire misaligned offsets 0..63 with 0xEE canaries + OS
        //       `mprotect(PROT_NONE)` head & tail guard pages across ALL host ISAs!
        {
            struct DirectWireCase {
                size_t S;
                StreamParityField field;
            };
            const DirectWireCase dw_cases[7] = {
                {127u, StreamParityField::GF16},
                {128u, StreamParityField::GF16},
                {253u, StreamParityField::GF32},
                {256u, StreamParityField::GF32},
                {1408u, StreamParityField::GF16},
                {65536u, StreamParityField::GF16},
                {65536u, StreamParityField::GF32},
            };
            const IsaLevel isas[] = {
                IsaLevel::Scalar, IsaLevel::Neon, IsaLevel::Ssse3, IsaLevel::Avx128,
                IsaLevel::Avx2, IsaLevel::Avx2Gfni, IsaLevel::Avx512, IsaLevel::Avx512Gfni,
            };
            for (IsaLevel isa : isas) {
                if (!isa_supported(isa)) {
                    continue;
                }
                ScopedIsaOverride guard(isa);
                for (const DirectWireCase& c : dw_cases) {
                    StreamConfig cfg{};
                    cfg.window_size = 64u;
                    cfg.packet_bytes = c.S;
                    cfg.parity_field = c.field;
                    Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
                    StreamEncoder enc, enc_ref;
                    Workspace ews_ref(StreamEncoder::required_workspace_bytes(cfg));
                    REQUIRE(is_ok(enc.reset(cfg, ews)));
                    REQUIRE(is_ok(enc_ref.reset(cfg, ews_ref)));
                    const uint64_t salt = 0x3636000000000000ull ^ c.S ^
                                          (static_cast<uint64_t>(c.field) << 24u);
                    std::vector<uint8_t> pkt(c.S);
                    for (uint64_t s = 0u; s < 20u; ++s) {
                        fill_packet(s, salt, pkt.data(), c.S);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                        REQUIRE(is_ok(enc_ref.add_source_packet(s, pkt.data())));
                    }
                    const size_t wire = enc.repair_wire_bytes();
                    // Sweep ALL 64 alignment residues `0..63` against a 64B-aligned base and verify
                    // 100% of wire bytes (`#428` P2-9)!
                    std::vector<uint8_t> buf_raw(192u + wire + 128u);
                    uint8_t* base64 = reinterpret_cast<uint8_t*>(
                        align_up(reinterpret_cast<uintptr_t>(buf_raw.data()), kWorkspaceAlignment));
                    std::vector<uint8_t> ref_wire(wire);
                    for (size_t mis_off = 0u; mis_off < 64u; ++mis_off) {
                        const size_t pre = 64u + mis_off;
                        const size_t post = 64u;
                        std::memset(base64, 0xEE, pre + wire + post);
                        uint8_t* dst = base64 + pre;
                        REQUIRE((reinterpret_cast<uintptr_t>(dst) & 63u) == mis_off);
                        RepairHeader hdr{}, hdr_ref{};
                        REQUIRE(is_ok(enc.emit_repair(dst, &hdr, esc)));
                        REQUIRE(is_ok(enc_ref.emit_repair(ref_wire.data(), &hdr_ref, esc)));
                        REQUIRE(hdr.repair_coord == hdr_ref.repair_coord);
                        for (size_t j = 0u; j < pre; ++j) {
                            REQUIRE(base64[j] == 0xEEu);
                        }
                        for (size_t j = 0u; j < post; ++j) {
                            REQUIRE(base64[pre + wire + j] == 0xEEu);
                        }
                        REQUIRE(std::memcmp(dst, ref_wire.data(), wire) == 0);
                        if (mis_off <= 1u || mis_off == 63u) {
                            std::vector<uint8_t> oracle;
                            compute_oracle_repair(hdr, c.S, c.field, salt, oracle);
                            REQUIRE(std::memcmp(dst, oracle.data(), wire) == 0);
                        }
                    }
#if defined(__unix__) || defined(__APPLE__)
                    GuardedPageRegion greg(wire + 64u);
                    uint8_t* targets[4] = {
                        greg.rw_lo,
                        greg.rw_hi - wire,
                        greg.rw_lo + 1u,
                        greg.rw_hi - wire - 7u,
                    };
                    for (uint8_t* dst : targets) {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(dst, &hdr, esc)));
                        std::vector<uint8_t> oracle;
                        compute_oracle_repair(hdr, c.S, c.field, salt, oracle);
                        REQUIRE(std::memcmp(dst, oracle.data(), wire) == 0);
                    }
#endif
                }
            }
        }

        // 8u-3. `#363` P2 #7 + `#457` P2-7: Combined 4-coset `W = 2048` trace (both schedules, both
        //       fields, stash overflow > 64, partial `advance_window`, 130-repair dual rollover,
        //       `T_enc=4 -> T_dec=3` exact decode with independently reset multipart dispatch checks
        //       on BOTH encoder & decoder!) + `W = 1040, max_chunk_size = 16` 65-leaf!
        {
            ThreadPool pool_enc(4u);
            ThreadPool pool_dec(3u);
            CountingDispatch enc_disp{pool_enc.parallel_for_fn(), {0u}};
            CountingDispatch dec_disp{pool_dec.parallel_for_fn(), {0u}};
            const ParallelForFn enc_pfn = enc_disp.fn(4u);
            const ParallelForFn dec_pfn = dec_disp.fn(3u);

            for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
                for (StreamChunkSchedule sched :
                     {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
                    StreamConfig cfg{};
                    cfg.window_size = 2048u;
                    // `S = 16384` -> l_bytes = 8192 (GF16) / 4096 (GF32) >= kChunkParallelMinPlaneBytes
                    // so BOTH encoder bank folds AND decoder Stage-1/2 slabs dispatch multipart (`#457` P2-7)!
                    cfg.packet_bytes = 16384u;
                    cfg.parity_field = field;
                    cfg.chunk_schedule = sched;
                    cfg.key_seed = 0xCAFEu;

                    Workspace ws_b(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace sc_b(StreamEncoder::required_scratch_bytes(cfg));
                    Workspace ws_s(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace sc_s(StreamEncoder::required_scratch_bytes(cfg));
                    Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                    Workspace dsc(StreamDecoder::required_scratch_bytes(cfg));
                    StreamEncoder enc_batch, enc_single;
                    StreamDecoder dec;
                    REQUIRE(is_ok(enc_batch.reset(cfg, ws_b)));
                    REQUIRE(is_ok(enc_single.reset(cfg, ws_s)));
                    REQUIRE(is_ok(dec.reset(cfg, dws)));

                    const uint64_t salt = 0x3637000000000000ull ^
                                          (static_cast<uint64_t>(field) << 8u) ^
                                          static_cast<uint64_t>(sched);
                    const size_t wire = enc_batch.repair_wire_bytes();
                    std::vector<uint8_t> pkt(cfg.packet_bytes), rb(wire), rs(wire);
                    RepairHeader hb{}, hs{};

                    auto feed_all = [&](uint64_t seq, bool drop_at_dec) {
                        fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc_batch.add_source_packet(seq, pkt.data())));
                        REQUIRE(is_ok(enc_single.add_source_packet(seq, pkt.data())));
                        if (!drop_at_dec) {
                            REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dsc, dec_pfn)));
                        }
                    };

                    for (uint64_t s = 0u; s < 1600u; ++s) {
                        feed_all(s, false);
                    }
                    enc_disp.reset();
                    for (int r = 0; r < 55; ++r) {
                        REQUIRE(is_ok(enc_batch.emit_repair(rb.data(), &hb, sc_b, enc_pfn)));
                        REQUIRE(is_ok(enc_single.emit_repair(rs.data(), &hs, sc_s)));
                        REQUIRE(std::memcmp(rb.data(), rs.data(), wire) == 0);
                    }
                    REQUIRE(enc_disp.count() >= 1u);
                    for (uint64_t s = 1600u; s < 2300u; ++s) {
                        feed_all(s, false);
                    }
                    const uint64_t adv = enc_batch.window_start() + 93u;
                    REQUIRE(is_ok(enc_batch.advance_window(adv)));
                    REQUIRE(is_ok(enc_single.advance_window(adv)));

                    std::vector<uint64_t> dropped;
                    for (uint64_t s = 2300u; s < 2500u; ++s) {
                        const bool drop = (s >= 2350u && s < 2450u);
                        if (drop) {
                            dropped.push_back(s);
                        }
                        feed_all(s, drop);
                    }
                    constexpr uint32_t kBigBatch = 130u;
                    std::vector<uint8_t> big_buf(static_cast<size_t>(kBigBatch) * wire);
                    std::vector<uint8_t*> ptrs(kBigBatch);
                    std::vector<RepairHeader> hdrs(kBigBatch);
                    for (uint32_t k = 0u; k < kBigBatch; ++k) {
                        ptrs[k] = big_buf.data() + static_cast<size_t>(k) * wire;
                    }
                    // Reset encoder counter IMMEDIATELY before 130-repair batch (`#457` P2-7)!
                    enc_disp.reset();
                    REQUIRE(is_ok(enc_batch.emit_repair_batch(
                        kBigBatch, ptrs.data(), hdrs.data(), sc_b, enc_pfn)));
                    REQUIRE(enc_disp.count() >= 1u);
                    // Reset decoder & chunk-fold diag counters IMMEDIATELY before 130-repair ingestion
                    // (`#457` P2-7, `#531` P2-4, `#599` P2-1): assert BOTH direct chunk-fold multipart
                    // dispatches (`kDiagChunkFoldParallel >= 2`) AND total pool dispatches (`>= 2`)
                    // immediately after repair 0 alone (1 eq on 100 erasures -> zero Stage 3 solve,
                    // immune to the 1 direct-matmul tail dispatch!).
                    ScopedDecoderDiag fold_diag_guard;
                    dec_disp.reset();
                    detail::stream_decoder_diag_reset();
                    for (uint32_t k = 0u; k < kBigBatch; ++k) {
                        REQUIRE(is_ok(enc_single.emit_repair(rs.data(), &hs, sc_s)));
                        REQUIRE(hdrs[k].repair_seq == hs.repair_seq &&
                                hdrs[k].repair_coord == hs.repair_coord);
                        REQUIRE(std::memcmp(ptrs[k], rs.data(), wire) == 0);
                        if (k == 0u || k == 64u || k == 129u) {
                            std::vector<uint8_t> oracle;
                            compute_oracle_repair(hdrs[k], cfg.packet_bytes, field, salt, oracle);
                            REQUIRE(std::memcmp(ptrs[k], oracle.data(), wire) == 0);
                        }
                        REQUIRE(is_ok(dec.add_repair_packet(hdrs[k], ptrs[k], wire, dsc, dec_pfn)));
                        if (k == 0u) {
                            REQUIRE(dec.active_equation_count() == 1u);
                            REQUIRE(detail::stream_decoder_diag_get(kDiagChunkFoldParallel) >= 2u);
                            REQUIRE(dec_disp.count() >= 2u);
                        }
                    }
                    std::vector<uint8_t> got(cfg.packet_bytes), exp(cfg.packet_bytes);
                    for (uint64_t seq : dropped) {
                        REQUIRE(dec.has_source_packet(seq));
                        REQUIRE(is_ok(dec.copy_source_packet(seq, got.data())));
                        fill_packet(seq, salt, exp.data(), cfg.packet_bytes);
                        REQUIRE(got == exp);
                    }
                }

                // W = 1040, max_chunk_size = 16 -> 65 aligned leaves crossing kFoldDescBatch = 64!
                {
                    StreamConfig cfg{};
                    cfg.window_size = 1040u;
                    cfg.max_chunk_size = 16u;
                    cfg.packet_bytes = 2048u;
                    cfg.parity_field = field;
                    Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
                    StreamEncoder enc;
                    REQUIRE(is_ok(enc.reset(cfg, ews)));
                    const uint64_t salt = 0x3637650000000000ull ^ static_cast<uint64_t>(field);
                    std::vector<uint8_t> pkt(cfg.packet_bytes);
                    for (uint64_t s = 0u; s < 1040u; ++s) {
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    }
                    REQUIRE(enc.committed_chunk_count() == 65u);
                    std::vector<uint8_t> rep(enc.repair_wire_bytes());
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(rep.data(), &hdr, esc, pool_enc.parallel_for_fn())));
                    std::vector<uint8_t> oracle;
                    compute_oracle_repair(hdr, cfg.packet_bytes, field, salt, oracle);
                    REQUIRE(std::memcmp(rep.data(), oracle.data(), rep.size()) == 0);
                }
            }
        }
    }

    std::printf("  -> PASS (all Carbon #2/#378, Astra-6.2 #2/#191/#232/#363/#398 P0/P1/P2 & Wave 2 D1-D5/#282 regressions verified!)\n");
}

// ============================================================================
// Test 9: C++20 API Pass 2B — RepairHeader Wire Serdes & ByteSpan Overloads
// ============================================================================

void test_pass2b_repair_header_and_span_overloads() {
    std::printf("[Test 9] Pass 2B RepairHeader Wire Serdes (32B LE) & ByteSpan/ConstByteSpan Overloads...\n");

    auto header_eq = [](const RepairHeader& a, const RepairHeader& b) noexcept -> bool {
        return a.win_start == b.win_start &&
               a.win_end_exclusive == b.win_end_exclusive &&
               a.repair_seq == b.repair_seq &&
               a.repair_coord == b.repair_coord &&
               a.flags == b.flags &&
               a.reserved == b.reserved;
    };

    // (a) Compile-time constexpr verification of RepairHeader::kEncodedBytes, validate,
    //     bare C-array routing to checked ByteSpan/ConstByteSpan (P0), serialize, deserialize
    constexpr auto kConstexprRoundtrip = []() constexpr -> bool {
        RepairHeader h{};
        h.win_start = 0x0102030405060708ull;
        h.win_end_exclusive = 0x0102030405060728ull;
        h.repair_seq = 0x1112131415161718ull;
        h.repair_coord = 0x00812345u;
        h.flags = kRepairFlagParityGf32;
        h.reserved = 0u;
        if (!h.validate()) {
            return false;
        }
        // Bare short C array MUST route to checked span and return InvalidSize (zero OOB access!)
        uint8_t short16[16u]{};
        if (h.serialize(short16) != Status::InvalidSize) {
            return false;
        }
        RepairHeader out{};
        if (RepairHeader::deserialize(short16, out) != Status::InvalidSize) {
            return false;
        }
        // Bare 32-byte C array routes to checked span overload (returns Status, validates fields!)
        uint8_t wire[RepairHeader::kEncodedBytes]{};
        if (h.serialize(wire) != Status::Ok) {
            return false;
        }
        if (RepairHeader::deserialize(wire, out) != Status::Ok) {
            return false;
        }
        return out.win_start == h.win_start &&
               out.win_end_exclusive == h.win_end_exclusive &&
               out.repair_seq == h.repair_seq &&
               out.repair_coord == h.repair_coord &&
               out.flags == h.flags &&
               out.reserved == h.reserved;
    }();
    static_assert(RepairHeader::kEncodedBytes == 32u);
    static_assert(kConstexprRoundtrip);
    REQUIRE(kConstexprRoundtrip);

    // (b) Exact 32-byte little-endian golden vector matching serval_stream_repair_header_serialize byte-for-byte
    {
        RepairHeader h{};
        h.win_start = 0x0807060504030201ull;
        h.win_end_exclusive = 0x0807060504030255ull;  // win_len = 0x54 = 84 < 32768
        h.repair_seq = 0x1817161514131211ull;
        h.repair_coord = 0x009A8B7Cu;                 // GF32 (< 2^24, bit 23 = 1 -> disjoint from V_15)
        h.flags = kRepairFlagParityGf32;              // 0x0001
        h.reserved = 0x0000u;

        const std::array<uint8_t, 32u> expected_le = {
            // [0..7] win_start LE
            0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u, 0x08u,
            // [8..15] win_end_exclusive LE
            0x55u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u, 0x08u,
            // [16..23] repair_seq LE
            0x11u, 0x12u, 0x13u, 0x14u, 0x15u, 0x16u, 0x17u, 0x18u,
            // [24..27] repair_coord LE
            0x7Cu, 0x8Bu, 0x9Au, 0x00u,
            // [28..29] flags LE
            0x01u, 0x00u,
            // [30..31] reserved LE
            0x00u, 0x00u,
        };

        // Bare C arrays (unwrapped!) route to checked span overloads: 16B rejected, 32B checked!
        const RepairHeader sentinel{99u, 100u, 777u, 0x8000u, 0u, 0u};
        {
            uint8_t arr16[16u]{};
            std::memset(arr16, 0xB7u, sizeof(arr16));
            REQUIRE(h.serialize(arr16) == Status::InvalidSize);
            for (uint8_t b : arr16) {
                REQUIRE(b == 0xB7u);
            }
            RepairHeader dst16 = sentinel;
            REQUIRE(RepairHeader::deserialize(arr16, dst16) == Status::InvalidSize);
            REQUIRE(header_eq(dst16, sentinel));
            const uint8_t carr16[16u]{};
            REQUIRE(RepairHeader::deserialize(carr16, dst16) == Status::InvalidSize);
            REQUIRE(header_eq(dst16, sentinel));

            uint8_t arr32[RepairHeader::kEncodedBytes]{};
            REQUIRE(h.serialize(arr32) == Status::Ok);
            REQUIRE(std::memcmp(arr32, expected_le.data(), RepairHeader::kEncodedBytes) == 0);
            RepairHeader dst32{};
            REQUIRE(RepairHeader::deserialize(arr32, dst32) == Status::Ok);
            REQUIRE(header_eq(dst32, h));

            // Invalid header with bare uint8_t[32] selects checked Status serialize(ByteSpan)!
            const RepairHeader bad_h{0u, 16u, 0u, 0x8000u, 0u, 7u};
            std::memset(arr32, 0x6Du, sizeof(arr32));
            REQUIRE(bad_h.serialize(arr32) == Status::InvalidArgument);
            for (uint8_t b : arr32) {
                REQUIRE(b == 0x6Du);
            }
        }

        // Explicit byte pointer overloads (uint8_t* / const uint8_t*) + nullptr + literal 0
        uint8_t raw_buf[RepairHeader::kEncodedBytes]{};
        uint8_t* raw_ptr = raw_buf;
        h.serialize(raw_ptr);
        REQUIRE(std::memcmp(raw_buf, expected_le.data(), RepairHeader::kEncodedBytes) == 0);

        // Checked ByteSpan overload (exact + oversized verifying trailing guard bytes untouched)
        std::array<uint8_t, 48u> big_buf{};
        big_buf.fill(0xCCu);
        REQUIRE(h.serialize(ByteSpan{big_buf.data(), big_buf.size()}) == Status::Ok);
        REQUIRE(std::memcmp(big_buf.data(), expected_le.data(), RepairHeader::kEncodedBytes) == 0);
        for (size_t i = RepairHeader::kEncodedBytes; i < big_buf.size(); ++i) {
            REQUIRE(big_buf[i] == 0xCCu);
        }

        // Roundtrip deserialize (both explicit byte pointer and ConstByteSpan, exact + oversized)
        RepairHeader d1{};
        const uint8_t* raw_cptr = raw_buf;
        REQUIRE(RepairHeader::deserialize(raw_cptr, d1) == Status::Ok);
        REQUIRE(header_eq(d1, h));

        RepairHeader d2{};
        REQUIRE(RepairHeader::deserialize(ConstByteSpan{big_buf.data(), big_buf.size()}, d2) == Status::Ok);
        REQUIRE(header_eq(d2, h));

        // Null pointer, literal 0, & short span handling (output buffer / ALL 6 header fields untouched!)
        h.serialize(static_cast<uint8_t*>(nullptr));  // safe no-op
        h.serialize(nullptr);                         // safe no-op
        h.serialize(0);                               // safe no-op (literal 0 -> nullptr_t)
        REQUIRE(h.serialize(ByteSpan{}) == Status::InvalidArgument);

        std::array<uint8_t, 31u> short_buf{};
        short_buf.fill(0xA5u);
        REQUIRE(h.serialize(ByteSpan{short_buf.data(), 0u}) == Status::InvalidSize);
        REQUIRE(h.serialize(ByteSpan{short_buf.data(), short_buf.size()}) == Status::InvalidSize);
        for (uint8_t b : short_buf) {
            REQUIRE(b == 0xA5u);
        }

        RepairHeader dst = sentinel;
        REQUIRE(RepairHeader::deserialize(static_cast<const uint8_t*>(nullptr), dst) == Status::InvalidArgument);
        REQUIRE(header_eq(dst, sentinel));
        REQUIRE(RepairHeader::deserialize(nullptr, dst) == Status::InvalidArgument);
        REQUIRE(header_eq(dst, sentinel));
        REQUIRE(RepairHeader::deserialize(0, dst) == Status::InvalidArgument);
        REQUIRE(header_eq(dst, sentinel));
        REQUIRE(RepairHeader::deserialize(ConstByteSpan{}, dst) == Status::InvalidArgument);
        REQUIRE(header_eq(dst, sentinel));
        REQUIRE(RepairHeader::deserialize(ConstByteSpan{raw_buf, 0u}, dst) == Status::InvalidSize);
        REQUIRE(header_eq(dst, sentinel));
        REQUIRE(RepairHeader::deserialize(ConstByteSpan{raw_buf, 31u}, dst) == Status::InvalidSize);
        REQUIRE(header_eq(dst, sentinel));

        // Overlap rejection parity with serval_stream_repair_header_{serialize,deserialize} (exact & partial, both dirs!)
        {
            struct HeaderOverlapBox {
                alignas(RepairHeader) uint8_t storage[96u];
            } box{};

            // (1) Exact overlap (hdr at +0, wire [0..32))
            std::memset(box.storage, 0x44u, sizeof(box.storage));
            RepairHeader* h0 = ::new (box.storage + 0u) RepairHeader(h);
            uint8_t snap[96u]{};
            std::memcpy(snap, box.storage, sizeof(snap));
            REQUIRE(h0->serialize(ByteSpan{box.storage, RepairHeader::kEncodedBytes}) == Status::InvalidArgument);
            REQUIRE(std::memcmp(box.storage, snap, sizeof(snap)) == 0);
            REQUIRE(header_eq(*h0, h));

            // (2) Partial overlap dir A: hdr at +8, wire [0..32)
            std::memset(box.storage, 0x44u, sizeof(box.storage));
            RepairHeader* h8 = ::new (box.storage + 8u) RepairHeader(h);
            std::memcpy(snap, box.storage, sizeof(snap));
            REQUIRE(h8->serialize(ByteSpan{box.storage, RepairHeader::kEncodedBytes}) == Status::InvalidArgument);
            REQUIRE(std::memcmp(box.storage, snap, sizeof(snap)) == 0);
            REQUIRE(header_eq(*h8, h));

            // (3) Partial overlap dir B: hdr at +0, wire [8..40)
            std::memset(box.storage, 0x44u, sizeof(box.storage));
            h0 = ::new (box.storage + 0u) RepairHeader(h);
            std::memcpy(snap, box.storage, sizeof(snap));
            REQUIRE(h0->serialize(ByteSpan{box.storage + 8u, RepairHeader::kEncodedBytes}) == Status::InvalidArgument);
            REQUIRE(std::memcmp(box.storage, snap, sizeof(snap)) == 0);
            REQUIRE(header_eq(*h0, h));

            // (4) Deserialize overlap: exact (+0/+0), partial A (wire [0..32), hdr +8), partial B (wire [8..40), hdr +0)
            std::memset(box.storage, 0x00u, sizeof(box.storage));
            h0 = ::new (box.storage + 0u) RepairHeader(sentinel);
            std::memcpy(snap, box.storage, sizeof(snap));
            const uint8_t* p0 = box.storage;
            REQUIRE(RepairHeader::deserialize(p0, *h0) == Status::InvalidArgument);
            REQUIRE(RepairHeader::deserialize(ConstByteSpan{box.storage, RepairHeader::kEncodedBytes}, *h0) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq(*h0, sentinel));

            std::memset(box.storage, 0x00u, sizeof(box.storage));
            h8 = ::new (box.storage + 8u) RepairHeader(sentinel);
            REQUIRE(RepairHeader::deserialize(p0, *h8) == Status::InvalidArgument);
            REQUIRE(RepairHeader::deserialize(ConstByteSpan{box.storage, RepairHeader::kEncodedBytes}, *h8) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq(*h8, sentinel));

            std::memset(box.storage, 0x00u, sizeof(box.storage));
            h0 = ::new (box.storage + 0u) RepairHeader(sentinel);
            const uint8_t* p8 = box.storage + 8u;
            REQUIRE(RepairHeader::deserialize(p8, *h0) == Status::InvalidArgument);
            REQUIRE(RepairHeader::deserialize(ConstByteSpan{box.storage + 8u, RepairHeader::kEncodedBytes}, *h0) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq(*h0, sentinel));

            // (5) Adjacent non-overlapping boundary (wire [0..32), hdr at +32) & oversized tail [0..64) succeed!
            std::memset(box.storage, 0x22u, sizeof(box.storage));
            RepairHeader* h32 = ::new (box.storage + 32u) RepairHeader(h);
            REQUIRE(h32->serialize(ByteSpan{box.storage, 64u}) == Status::Ok);
            REQUIRE(std::memcmp(box.storage, expected_le.data(), RepairHeader::kEncodedBytes) == 0);
            REQUIRE(header_eq(*h32, h));
            *h32 = sentinel;
            REQUIRE(RepairHeader::deserialize(ConstByteSpan{box.storage, 64u}, *h32) == Status::Ok);
            REQUIRE(header_eq(*h32, h));
        }

        // Structural validation parity with serval_c.cpp::is_valid_stream_repair_header_fields
        const RepairHeader valid_cases[] = {
            {0u, 0u, 0u, 0u, 0u, 0u},                                   // empty window, GF16 coord 0 valid
            {100u, 100u + 32767u, 1u, 65535u, 0u, 0u},                  // max win_len=32767, max GF16 coord
            {100u, 100u + 32767u, 2u, kMaxDomainSize - 1u, 1u, 0u},     // max GF32 coord
            {10u, 20u, 3u, 9u, 0u, 0u},                                 // non-wrapping coord just below start
            {10u, 20u, 4u, 20u, 0u, 0u},                                // non-wrapping coord at exclusive end
            {32760u, 32776u, 5u, 8u, 0u, 0u},                           // wrapping window: 8 is outside [32760..32767]U[0..7]
            {32760u, 32776u, 6u, 32759u, 0u, 0u},                       // wrapping window: 32759 outside
            {32760u, 32776u, 7u, 0x8000u, 0u, 0u},                      // wrapping window: parity anchor bit 15
        };
        for (const RepairHeader& vc : valid_cases) {
            REQUIRE(vc.validate());
            uint8_t wb[RepairHeader::kEncodedBytes]{};
            REQUIRE(vc.serialize(wb) == Status::Ok);
            RepairHeader dec_h{};
            REQUIRE(RepairHeader::deserialize(wb, dec_h) == Status::Ok);
            REQUIRE(header_eq(dec_h, vc));
        }

        const RepairHeader invalid_cases[] = {
            {0u, 16u, 0u, 0x8000u, 0x0002u, 0u},                        // unknown flag bit
            {0u, 16u, 0u, 0x8000u, 0u, 1u},                             // nonzero reserved
            {20u, 19u, 0u, 0x8000u, 0u, 0u},                            // win_end < win_start
            {0u, 32768u, 0u, 0x8000u, 0u, 0u},                          // win_len == kStreamSourceDomainSize
            {0u, 16u, 0u, 65536u, 0u, 0u},                              // GF16 coord out of range
            {0u, 16u, 0u, kMaxDomainSize, kRepairFlagParityGf32, 0u},   // GF32 coord out of range
            {10u, 20u, 0u, 10u, 0u, 0u},                                // non-wrapping collision at start
            {10u, 20u, 0u, 19u, 0u, 0u},                                // non-wrapping collision at end-1
            {32760u, 32776u, 0u, 32760u, 0u, 0u},                       // wrapping collision at start
            {32760u, 32776u, 0u, 32767u, 0u, 0u},                       // wrapping collision at 32767
            {32760u, 32776u, 0u, 0u, 0u, 0u},                           // wrapping collision at 0
            {32760u, 32776u, 0u, 7u, 0u, 0u},                           // wrapping collision at end_mod
        };
        for (const RepairHeader& ic : invalid_cases) {
            REQUIRE(!ic.validate());
            std::array<uint8_t, RepairHeader::kEncodedBytes> wb{};
            wb.fill(0x5Au);
            REQUIRE(ic.serialize(ByteSpan{wb.data(), wb.size()}) == Status::InvalidArgument);
            for (uint8_t b : wb) {
                REQUIRE(b == 0x5Au);  // untouched on error
            }
            // Explicit pointer raw serialize emits raw bytes; checked deserialize must reject & leave ALL 6 fields untouched
            uint8_t* wp = wb.data();
            ic.serialize(wp);
            dst = sentinel;
            const uint8_t* wcp = wb.data();
            REQUIRE(RepairHeader::deserialize(wcp, dst) == Status::InvalidArgument);
            REQUIRE(header_eq(dst, sentinel));
            REQUIRE(RepairHeader::deserialize(ConstByteSpan{wb.data(), wb.size()}, dst) == Status::InvalidArgument);
            REQUIRE(header_eq(dst, sentinel));
        }
    }

    // (c) ByteSpan / ConstByteSpan end-to-end happy paths (GF16 & GF32, odd S=73) + error precedence
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 73u;  // odd S
        cfg.parity_field = field;
        cfg.key_seed = 0x2B2B0001u ^ static_cast<uint32_t>(field);

        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dsc(StreamDecoder::required_scratch_bytes(cfg));

        // Uninitialized encoder & decoder MUST return InvalidArgument even on wrong-size spans!
        {
            StreamEncoder uninit_enc;
            StreamDecoder uninit_dec;
            std::vector<uint8_t> small_buf(11u, 0x42u);
            RepairHeader dummy_hdr{};
            REQUIRE(uninit_enc.add_source_packet(0u, ConstByteSpan{small_buf}) == Status::InvalidArgument);
            REQUIRE(uninit_enc.add_source_packet(ConstByteSpan{small_buf}) == Status::InvalidArgument);
            REQUIRE(uninit_enc.emit_repair(ByteSpan{small_buf}, dummy_hdr, esc) == Status::InvalidArgument);
            REQUIRE(uninit_dec.add_source_packet(0u, ConstByteSpan{small_buf}, dsc) == Status::InvalidArgument);
            REQUIRE(uninit_dec.add_repair_packet(dummy_hdr, ConstByteSpan{small_buf}, dsc) == Status::InvalidArgument);
            REQUIRE(uninit_dec.copy_source_packet(0u, ByteSpan{small_buf}) == Status::InvalidArgument);
        }

        StreamEncoder enc;
        StreamDecoder dec;
        REQUIRE(is_ok(enc.reset(cfg, ews)));
        REQUIRE(is_ok(dec.reset(cfg, dws)));

        const size_t S = cfg.packet_bytes;
        const size_t wire = enc.repair_wire_bytes();
        const uint64_t salt = 0x2B0055AA00000000ull ^ static_cast<uint64_t>(field);

        // Initialized error precedence checks before ingesting any packets
        {
            std::vector<uint8_t> short_src(S - 1u, 0x11u);
            std::vector<uint8_t> long_src(S + 1u, 0x22u);
            std::vector<uint8_t> short_rep(wire - 1u, 0x33u);
            std::vector<uint8_t> exact_rep(wire, 0x44u);
            RepairHeader hdr{};

            // Encoder add_source_packet: null -> InvalidArgument, wrong size -> InvalidSize
            REQUIRE(enc.add_source_packet(0u, ConstByteSpan{}) == Status::InvalidArgument);
            REQUIRE(enc.add_source_packet(ConstByteSpan{}) == Status::InvalidArgument);
            REQUIRE(enc.add_source_packet(0u, ConstByteSpan{short_src}) == Status::InvalidSize);
            REQUIRE(enc.add_source_packet(0u, ConstByteSpan{long_src}) == Status::InvalidSize);
            REQUIRE(enc.add_source_packet(ConstByteSpan{short_src}) == Status::InvalidSize);
            REQUIRE(enc.add_source_packet(ConstByteSpan{long_src}) == Status::InvalidSize);
            REQUIRE(enc.active_window_count() == 0u);

            // Encoder emit_repair: null -> InvalidArgument, short -> InvalidSize (even on empty window!),
            // overlap -> InvalidArgument BEFORE NeedMorePackets (even on empty window!),
            // valid disjoint span on empty window -> NeedMorePackets
            REQUIRE(enc.emit_repair(ByteSpan{}, hdr, esc) == Status::InvalidArgument);
            REQUIRE(enc.emit_repair(ByteSpan{short_rep}, hdr, esc) == Status::InvalidSize);
            {
                struct EmptyOverlapBox {
                    alignas(RepairHeader) uint8_t storage[256u];
                } ebox{};
                std::memset(ebox.storage, 0xCCu, sizeof(ebox.storage));
                RepairHeader* ehdr = ::new (ebox.storage + 8u) RepairHeader{};
                REQUIRE(enc.emit_repair(ByteSpan{ebox.storage, wire}, *ehdr, esc) == Status::InvalidArgument);
            }
            REQUIRE(enc.emit_repair(ByteSpan{exact_rep}, hdr, esc) == Status::NeedMorePackets);

            // Decoder add_source_packet / add_repair_packet / copy_source_packet error precedence
            REQUIRE(dec.add_source_packet(0u, ConstByteSpan{}, dsc) == Status::InvalidArgument);
            REQUIRE(dec.add_source_packet(0u, ConstByteSpan{short_src}, dsc) == Status::InvalidSize);
            REQUIRE(dec.add_source_packet(0u, ConstByteSpan{long_src}, dsc) == Status::InvalidSize);
            REQUIRE(dec.add_repair_packet(hdr, ConstByteSpan{}, dsc) == Status::InvalidArgument);
            REQUIRE(dec.add_repair_packet(hdr, ConstByteSpan{short_rep}, dsc) == Status::InvalidSize);
            REQUIRE(dec.copy_source_packet(0u, ByteSpan{}) == Status::InvalidArgument);
            REQUIRE(dec.copy_source_packet(0u, ByteSpan{short_src}) == Status::InvalidSize);
            std::vector<uint8_t> ok_out(S, 0x77u);
            REQUIRE(dec.copy_source_packet(0u, ByteSpan{ok_out}) == Status::NeedMorePackets);
        }

        // Happy path: mix auto-sequenced (0..31) and explicit-seq (32..47) span ingestion; drop 6 packets
        std::vector<uint8_t> pkt(S);
        const std::array<uint64_t, 6u> drops = {3u, 11u, 16u, 17u, 33u, 45u};
        auto is_dropped = [&](uint64_t seq) {
            return std::find(drops.begin(), drops.end(), seq) != drops.end();
        };
        for (uint64_t seq = 0u; seq < 48u; ++seq) {
            fill_packet(seq, salt, pkt.data(), S);
            if (seq < 32u) {
                REQUIRE(enc.add_source_packet(ConstByteSpan{pkt}) == Status::Ok);
            } else {
                REQUIRE(enc.add_source_packet(seq, ConstByteSpan{pkt}) == Status::Ok);
            }
            REQUIRE(enc.window_end_exclusive() == seq + 1u);
            if (!is_dropped(seq)) {
                REQUIRE(dec.add_source_packet(seq, ConstByteSpan{pkt}, dsc) == Status::Ok);
            }
        }

        // Overlapping out_repair & out_header rejected cleanly via span overload; header in unused
        // tail past repair_wire_bytes() is disjoint and succeeds!
        {
            struct OverlapBox {
                alignas(RepairHeader) uint8_t storage[256u];
            } box{};
            std::memset(box.storage, 0xEEu, sizeof(box.storage));
            RepairHeader* aliased_hdr = ::new (box.storage + 8u) RepairHeader{};
            const uint64_t prev_rseq = enc.next_repair_seq();
            REQUIRE(enc.emit_repair(ByteSpan{box.storage, wire}, *aliased_hdr, esc) ==
                    Status::InvalidArgument);
            REQUIRE(enc.next_repair_seq() == prev_rseq);

            // Header placed at first aligned offset >= wire inside oversized ByteSpan -> Ok!
            const size_t tail_off = align_up(wire, alignof(RepairHeader));
            REQUIRE(tail_off + sizeof(RepairHeader) <= sizeof(box.storage));
            std::memset(box.storage, 0xEEu, sizeof(box.storage));
            RepairHeader* tail_hdr = ::new (box.storage + tail_off) RepairHeader{};
            REQUIRE(enc.emit_repair(ByteSpan{box.storage, sizeof(box.storage)}, *tail_hdr, esc) ==
                    Status::Ok);
            REQUIRE(tail_hdr->repair_seq == prev_rseq);
            std::vector<uint8_t> oracle;
            compute_oracle_repair(*tail_hdr, S, field, salt, oracle);
            REQUIRE(std::memcmp(box.storage, oracle.data(), wire) == 0);
        }

        // Emit 6 repairs using oversized ByteSpan (verifying trailing sentinel bytes stay intact),
        // serialize/deserialize each RepairHeader, and decode via ConstByteSpan!
        for (size_t r = 0u; r < drops.size(); ++r) {
            std::vector<uint8_t> rep_padded(wire + 16u, 0xD3u);
            RepairHeader emitted_hdr{};
            REQUIRE(enc.emit_repair(ByteSpan{rep_padded}, emitted_hdr, esc) == Status::Ok);
            for (size_t i = wire; i < rep_padded.size(); ++i) {
                REQUIRE(rep_padded[i] == 0xD3u);
            }

            // Roundtrip emitted RepairHeader through wire serialization
            std::array<uint8_t, RepairHeader::kEncodedBytes> hdr_wire{};
            REQUIRE(emitted_hdr.serialize(ByteSpan{hdr_wire}) == Status::Ok);
            RepairHeader parsed_hdr{};
            REQUIRE(RepairHeader::deserialize(ConstByteSpan{hdr_wire}, parsed_hdr) == Status::Ok);
            REQUIRE(parsed_hdr.win_start == emitted_hdr.win_start &&
                    parsed_hdr.win_end_exclusive == emitted_hdr.win_end_exclusive &&
                    parsed_hdr.repair_seq == emitted_hdr.repair_seq &&
                    parsed_hdr.repair_coord == emitted_hdr.repair_coord &&
                    parsed_hdr.flags == emitted_hdr.flags &&
                    parsed_hdr.reserved == emitted_hdr.reserved);

            // Wrong repair span length (+1) rejected before accepting exact wire slice
            REQUIRE(dec.add_repair_packet(parsed_hdr, ConstByteSpan{rep_padded.data(), wire + 1u}, dsc) ==
                    Status::InvalidSize);
            REQUIRE(dec.add_repair_packet(parsed_hdr, ConstByteSpan{rep_padded.data(), wire}, dsc) ==
                    Status::Ok);
        }

        // Verify bit-exact recovery of every dropped packet via ByteSpan copy_source_packet (exact & oversized)
        std::vector<uint8_t> exp(S);
        for (uint64_t seq : drops) {
            REQUIRE(dec.has_source_packet(seq));
            fill_packet(seq, salt, exp.data(), S);

            std::vector<uint8_t> got_exact(S, 0u);
            REQUIRE(dec.copy_source_packet(seq, ByteSpan{got_exact}) == Status::Ok);
            REQUIRE(got_exact == exp);

            std::vector<uint8_t> got_padded(S + 12u, 0x9Bu);
            REQUIRE(dec.copy_source_packet(seq, ByteSpan{got_padded}) == Status::Ok);
            REQUIRE(std::memcmp(got_padded.data(), exp.data(), S) == 0);
            for (size_t i = S; i < got_padded.size(); ++i) {
                REQUIRE(got_padded[i] == 0x9Bu);
            }
        }

        // Auto-sequenced span overload past kStreamMaxSequence returns InvalidArgument,
        // AND exhausted encoder returns InvalidArgument (NOT CapacityExceeded) on overlapping outputs!
        {
            ews.reset();
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            fill_packet(kStreamMaxSequence, salt, pkt.data(), S);
            REQUIRE(enc.add_source_packet(kStreamMaxSequence, ConstByteSpan{pkt}) == Status::Ok);
            REQUIRE(enc.add_source_packet(ConstByteSpan{pkt}) == Status::InvalidArgument);

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            // Exhaust repair_seq at UINT64_MAX and verify overlap beats CapacityExceeded!
            REQUIRE(detail::stream_encoder_test_set_repair_seq(
                        enc, std::numeric_limits<uint64_t>::max()) == Status::Ok);
            std::vector<uint8_t> last_rep(wire);
            RepairHeader last_hdr{};
            REQUIRE(enc.emit_repair(ByteSpan{last_rep}, last_hdr, esc) == Status::Ok);
            REQUIRE(enc.emit_repair(ByteSpan{last_rep}, last_hdr, esc) == Status::CapacityExceeded);
            struct ExhaustedOverlapBox {
                alignas(RepairHeader) uint8_t storage[256u];
            } xbox{};
            std::memset(xbox.storage, 0xAAu, sizeof(xbox.storage));
            RepairHeader* xhdr = ::new (xbox.storage + 8u) RepairHeader{};
            REQUIRE(enc.emit_repair(ByteSpan{xbox.storage, wire}, *xhdr, esc) ==
                    Status::InvalidArgument);
#endif
        }

        // Re-entrancy precedence: inside on_recover, wrong-size span calls MUST return
        // InvalidArgument (active_cb_slot_ != nullptr), NOT InvalidSize!
        {
            struct ReentCtx {
                StreamDecoder* dec = nullptr;
                Workspace* sc = nullptr;
                const RepairHeader* hdr = nullptr;
                size_t wrong_src_len = 0u;
                size_t wrong_rep_len = 0u;
                Status src_status = Status::Ok;
                Status rep_status = Status::Ok;
                uint32_t fired = 0u;
            } rctx{};

            auto cb = [](void* ctx_ptr, uint64_t, const uint8_t*, size_t) noexcept {
                auto* c = static_cast<ReentCtx*>(ctx_ptr);
                ++c->fired;
                uint8_t tiny[4]{};
                c->src_status = c->dec->add_source_packet(
                    0u, ConstByteSpan{tiny, c->wrong_src_len}, *c->sc);
                c->rep_status = c->dec->add_repair_packet(
                    *c->hdr, ConstByteSpan{tiny, c->wrong_rep_len}, *c->sc);
            };

            ews.reset();
            dws.reset();
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback{cb, &rctx})));

            std::vector<uint8_t> p0(S), p1(S);
            fill_packet(0u, salt, p0.data(), S);
            fill_packet(1u, salt, p1.data(), S);
            REQUIRE(enc.add_source_packet(ConstByteSpan{p0}) == Status::Ok);
            REQUIRE(enc.add_source_packet(ConstByteSpan{p1}) == Status::Ok);
            std::vector<uint8_t> rbuf(wire);
            RepairHeader rhdr{};
            REQUIRE(enc.emit_repair(ByteSpan{rbuf}, rhdr, esc) == Status::Ok);

            rctx.dec = &dec;
            rctx.sc = &dsc;
            rctx.hdr = &rhdr;
            rctx.wrong_src_len = 3u;
            rctx.wrong_rep_len = 3u;

            REQUIRE(dec.add_source_packet(0u, ConstByteSpan{p0}, dsc) == Status::Ok);
            REQUIRE(dec.add_repair_packet(rhdr, ConstByteSpan{rbuf}, dsc) == Status::Ok);
            REQUIRE(rctx.fired == 1u);
            REQUIRE(rctx.src_status == Status::InvalidArgument);
            REQUIRE(rctx.rep_status == Status::InvalidArgument);
        }
    }

    std::printf("  -> PASS (RepairHeader 32B LE serdes/validation & StreamEncoder/StreamDecoder ByteSpan overloads verified!)\n");
}

// ============================================================================
// Test 10: Wave-1 Mode 2 Compact Wire Framing (M2-Var 8..14 B + Multiplexed
//          Source 5/7/9 B + Opt-In Interval-Bounded M2-R 6/7 B)
// ============================================================================

void test_wave1_compact_framing() {
    std::printf("[Test 10] Wave-1 Mode 2 Compact Wire Framing (M2-Var 8..14 B, Source 5/7/9 B, M2-R 6/7 B)...\n");

    auto header_eq_no_rseq = [](const RepairHeader& a, const RepairHeader& b) noexcept -> bool {
        return a.win_start == b.win_start &&
               a.win_end_exclusive == b.win_end_exclusive &&
               a.repair_coord == b.repair_coord &&
               a.flags == b.flags &&
               a.reserved == b.reserved;
    };
    auto header_eq_full = [](const RepairHeader& a, const RepairHeader& b) noexcept -> bool {
        return a.win_start == b.win_start &&
               a.win_end_exclusive == b.win_end_exclusive &&
               a.repair_seq == b.repair_seq &&
               a.repair_coord == b.repair_coord &&
               a.flags == b.flags &&
               a.reserved == b.reserved;
    };

    // (a) Compile-time constexpr proofs covering M2-Var (normal + 0xC0 escape),
    //     StreamCompactFrame source/repair multiplexing, 0xC4..0xFF rejection, and M2-R!
    static_assert(RepairHeader::kMinCompactBytes == 8u);
    static_assert(RepairHeader::kMaxCompactBytes == 14u);
    static_assert(RepairHeader::kRelativeGf16Bytes == 6u);
    static_assert(RepairHeader::kRelativeGf32Bytes == 7u);
    static_assert(RepairHeader::kRelativeMaxSpan == (uint64_t{1u} << 18u));
    static_assert(StreamCompactFrame::kMinBytes == 5u);
    static_assert(StreamCompactFrame::kMaxBytes == 14u);

    constexpr auto kConstexprCompactSuite = []() constexpr -> bool {
        // 1. Anchored GF16 (<2^32 -> 8B) and GF32 (>=2^48 -> 13B)
        const RepairHeader h16{12345u, 12345u + 16384u, 999u, 0xABCDu, 0u, 0u};
        const RepairHeader h32{(uint64_t{1u} << 48u) + 7u, (uint64_t{1u} << 48u) + 100u,
                               42u, 0x00D5AA55u, kRepairFlagParityGf32, 0u};
        if (!h16.is_canonical_anchored_repair() || h16.compact_serialized_size() != 8u) {
            return false;
        }
        if (!h32.is_canonical_anchored_repair() || h32.compact_serialized_size() != 13u) {
            return false;
        }
        uint8_t b16[16u]{}, b32[16u]{};
        size_t w16 = 0u, w32 = 0u, c16 = 0u, c32 = 0u;
        if (h16.serialize_compact(ByteSpan{b16}, w16) != Status::Ok || w16 != 8u) {
            return false;
        }
        if (h32.serialize_compact(ByteSpan{b32}, w32) != Status::Ok || w32 != 13u) {
            return false;
        }
        RepairHeader d16{}, d32{};
        if (RepairHeader::deserialize_compact(ConstByteSpan{b16}, d16, c16) != Status::Ok || c16 != 8u) {
            return false;
        }
        if (RepairHeader::deserialize_compact(ConstByteSpan{b32}, d32, c32) != Status::Ok || c32 != 13u) {
            return false;
        }
        if (d16.win_start != h16.win_start || d16.win_end_exclusive != h16.win_end_exclusive ||
            d16.repair_coord != h16.repair_coord || d16.flags != 0u || d16.repair_seq != 0u) {
            return false;
        }
        if (d32.win_start != h32.win_start || d32.win_end_exclusive != h32.win_end_exclusive ||
            d32.repair_coord != h32.repair_coord || d32.flags != kRepairFlagParityGf32 || d32.repair_seq != 0u) {
            return false;
        }
        // 2. General 0xC0 escape (win_len == 0 -> 13B GF16, 14B GF32)
        const RepairHeader esc16{500u, 500u, 0u, 0x8000u, 0u, 0u};
        if (esc16.is_canonical_anchored_repair() || esc16.compact_serialized_size() != 13u) {
            return false;
        }
        uint8_t besc[16u]{};
        size_t wesc = 0u, cesc = 0u;
        if (esc16.serialize_compact(ByteSpan{besc}, wesc) != Status::Ok || wesc != 13u || besc[0] != 0xC0u) {
            return false;
        }
        if (StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{besc, 10u}) != 0u ||
            StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{besc, 11u}) != 13u) {
            return false;
        }
        RepairHeader desc{};
        if (RepairHeader::deserialize_compact(ConstByteSpan{besc}, desc, cesc) != Status::Ok || cesc != 13u ||
            desc.win_start != 500u || desc.win_end_exclusive != 500u || desc.repair_coord != 0x8000u) {
            return false;
        }
        // 3. Multiplexed source 0xC1/0xC2/0xC3 + reserved 0xC4 rejection
        uint8_t bsrc[16u]{};
        size_t wsrc = 0u, csrc = 0u;
        if (StreamCompactFrame::serialize_source(0x100000000ull, ByteSpan{bsrc}, wsrc) != Status::Ok ||
            wsrc != 7u || bsrc[0] != 0xC2u) {
            return false;
        }
        StreamCompactFrame f{};
        if (StreamCompactFrame::deserialize(ConstByteSpan{bsrc}, f, csrc) != Status::Ok || csrc != 7u ||
            f.kind != StreamCompactFrame::Kind::Source || f.source_seq != 0x100000000ull) {
            return false;
        }
        const uint8_t bad_tag[16u]{0xC4u};
        if (StreamCompactFrame::deserialize(ConstByteSpan{bad_tag}, f, csrc) != Status::InvalidArgument) {
            return false;
        }
        // 4. M2-R relative 6B GF16 & 7B GF32 + interval check
        uint8_t r16[8u]{}, r32[8u]{};
        size_t rw16 = 0u, rw32 = 0u, rc16 = 0u, rc32 = 0u;
        if (h16.serialize_relative(ByteSpan{r16}, rw16) != Status::Ok || rw16 != 6u) {
            return false;
        }
        if (h32.serialize_relative(ByteSpan{r32}, rw32) != Status::Ok || rw32 != 7u) {
            return false;
        }
        RepairHeader dr16{}, dr32{};
        if (RepairHeader::deserialize_relative(ConstByteSpan{r16}, 12000u, 13000u, dr16, rc16) != Status::Ok ||
            rc16 != 6u || dr16.win_start != h16.win_start || dr16.win_end_exclusive != h16.win_end_exclusive ||
            dr16.repair_coord != h16.repair_coord) {
            return false;
        }
        if (RepairHeader::deserialize_relative(ConstByteSpan{r32},
                                               (uint64_t{1u} << 48u),
                                               (uint64_t{1u} << 48u) + 262143u,
                                               dr32, rc32) != Status::Ok ||
            rc32 != 7u || dr32.win_start != h32.win_start || dr32.win_end_exclusive != h32.win_end_exclusive ||
            dr32.repair_coord != h32.repair_coord) {
            return false;
        }
        // Span == 2^18 MUST fail!
        if (RepairHeader::deserialize_relative(ConstByteSpan{r16}, 0u, 262144u, dr16, rc16) !=
            Status::InvalidArgument) {
            return false;
        }
        // 5. constexpr count/member aliasing MUST return InvalidArgument & preserve outputs (`A3-P1-1`)!
        auto check_constexpr_alias = [&](auto& sf_alias, auto& rh_alias) constexpr -> bool {
            if constexpr (std::is_same_v<size_t, uint64_t>) {
                if (StreamCompactFrame::deserialize(ConstByteSpan{bsrc}, sf_alias, sf_alias.source_seq) !=
                        Status::InvalidArgument ||
                    sf_alias.kind != StreamCompactFrame::Kind::Repair ||
                    sf_alias.source_seq != 0xCAFEBABEull ||
                    sf_alias.repair.win_start != h16.win_start) {
                    return false;
                }
                if (StreamCompactFrame::deserialize(ConstByteSpan{b16}, sf_alias, sf_alias.repair.win_start) !=
                        Status::InvalidArgument ||
                    sf_alias.repair.win_start != h16.win_start ||
                    sf_alias.source_seq != 0xCAFEBABEull) {
                    return false;
                }
                if (RepairHeader::deserialize_compact(ConstByteSpan{b32}, rh_alias, rh_alias.win_start) !=
                        Status::InvalidArgument ||
                    rh_alias.win_start != h16.win_start || rh_alias.repair_coord != h16.repair_coord) {
                    return false;
                }
                if (RepairHeader::deserialize_relative(ConstByteSpan{r32},
                                                       (uint64_t{1u} << 48u),
                                                       (uint64_t{1u} << 48u) + 1000u,
                                                       rh_alias, rh_alias.repair_seq) !=
                        Status::InvalidArgument ||
                    rh_alias.repair_seq != h16.repair_seq || rh_alias.win_start != h16.win_start) {
                    return false;
                }
                uint8_t out_alias[16u]{0x55u, 0x55u, 0x55u, 0x55u, 0x55u, 0x55u, 0x55u, 0x55u};
                if (rh_alias.serialize_compact(ByteSpan{out_alias}, rh_alias.repair_seq) !=
                        Status::InvalidArgument ||
                    rh_alias.repair_seq != h16.repair_seq || out_alias[0] != 0x55u) {
                    return false;
                }
                if (rh_alias.serialize_relative(ByteSpan{out_alias}, rh_alias.win_start) !=
                        Status::InvalidArgument ||
                    rh_alias.win_start != h16.win_start || out_alias[0] != 0x55u) {
                    return false;
                }
            } else if constexpr (std::is_same_v<size_t, uint32_t>) {
                if (StreamCompactFrame::deserialize(ConstByteSpan{b16}, sf_alias, sf_alias.repair.repair_coord) !=
                        Status::InvalidArgument ||
                    sf_alias.repair.repair_coord != h16.repair_coord ||
                    sf_alias.source_seq != 0xCAFEBABEull) {
                    return false;
                }
                if (RepairHeader::deserialize_compact(ConstByteSpan{b32}, rh_alias, rh_alias.repair_coord) !=
                        Status::InvalidArgument ||
                    rh_alias.repair_coord != h16.repair_coord) {
                    return false;
                }
                if (RepairHeader::deserialize_relative(ConstByteSpan{r32},
                                                       (uint64_t{1u} << 48u),
                                                       (uint64_t{1u} << 48u) + 1000u,
                                                       rh_alias, rh_alias.repair_coord) !=
                        Status::InvalidArgument ||
                    rh_alias.repair_coord != h16.repair_coord) {
                    return false;
                }
                uint8_t out_alias[16u]{0x55u};
                if (rh_alias.serialize_compact(ByteSpan{out_alias}, rh_alias.repair_coord) !=
                        Status::InvalidArgument ||
                    rh_alias.repair_coord != h16.repair_coord || out_alias[0] != 0x55u) {
                    return false;
                }
                if (rh_alias.serialize_relative(ByteSpan{out_alias}, rh_alias.repair_coord) !=
                        Status::InvalidArgument ||
                    rh_alias.repair_coord != h16.repair_coord || out_alias[0] != 0x55u) {
                    return false;
                }
            }
            return true;
        };
        StreamCompactFrame sf_alias{};
        sf_alias.kind = StreamCompactFrame::Kind::Repair;
        sf_alias.source_seq = 0xCAFEBABEull;
        sf_alias.repair = h16;
        RepairHeader rh_alias = h16;
        if (!check_constexpr_alias(sf_alias, rh_alias)) {
            return false;
        }
        return true;
    }();
    static_assert(kConstexprCompactSuite);
    REQUIRE(kConstexprCompactSuite);

    const RepairHeader sentinel{0x1111u, 0x2222u, 0x3333u, 0x8444u, 0u, 0u};
    const size_t sentinel_sz = 0xDEADBEEFu;

    // (a2) Literal hand-derived golden wire-byte vectors (guards against symmetric bit-order bugs!)
    {
        // M2-Var GF16 8B: ws=0x12345678, wlen=0x05A5 (lm1=0x05A4), rc=0xABCD
        const RepairHeader g_m2v16{0x12345678ull, 0x12345678ull + 0x05A5ull, 77u, 0xABCDu, 0u, 0u};
        const std::array<uint8_t, 8u> exp_m2v16 = {
            0x04u, 0x2Du, 0x9Au, 0x57u, 0x78u, 0x56u, 0x34u, 0x12u};
        std::array<uint8_t, 16u> wb{};
        size_t w = 0u, c = 0u;
        REQUIRE(g_m2v16.serialize_compact(ByteSpan{wb}, w) == Status::Ok && w == 8u);
        REQUIRE(std::memcmp(wb.data(), exp_m2v16.data(), 8u) == 0);
        RepairHeader dh{};
        REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{exp_m2v16}, dh, c) == Status::Ok && c == 8u);
        REQUIRE(dh.repair_seq == 0u && header_eq_no_rseq(dh, g_m2v16));

        // M2-Var GF32 11B: ws=0x0000123456789ABC, wlen=0x1235 (lm1=0x1234), rc=0x00D5AA55
        const RepairHeader g_m2v32{0x0000123456789ABCull, 0x0000123456789ABCull + 0x1235ull,
                                   88u, 0x00D5AA55u, kRepairFlagParityGf32, 0u};
        const std::array<uint8_t, 11u> exp_m2v32 = {
            0x74u, 0x91u, 0xAAu, 0x54u, 0xABu, 0xBCu, 0x9Au, 0x78u, 0x56u, 0x34u, 0x12u};
        REQUIRE(g_m2v32.serialize_compact(ByteSpan{wb}, w) == Status::Ok && w == 11u);
        REQUIRE(std::memcmp(wb.data(), exp_m2v32.data(), 11u) == 0);
        REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{exp_m2v32}, dh, c) == Status::Ok && c == 11u);
        REQUIRE(dh.repair_seq == 0u && header_eq_no_rseq(dh, g_m2v32));

        // M2-Var 0xC0 escape GF32 14B: ws=0x0102030405060708, wlen=16385 (0x4001), rc=0x00345678
        const RepairHeader g_esc32{0x0102030405060708ull, 0x0102030405060708ull + 0x4001ull,
                                   0u, 0x00345678u, kRepairFlagParityGf32, 0u};
        const std::array<uint8_t, 14u> exp_esc32 = {
            0xC0u, 0x08u, 0x07u, 0x06u, 0x05u, 0x04u, 0x03u, 0x02u, 0x01u,
            0x01u, 0xC0u, 0x78u, 0x56u, 0x34u};
        REQUIRE(g_esc32.serialize_compact(ByteSpan{wb}, w) == Status::Ok && w == 14u);
        REQUIRE(std::memcmp(wb.data(), exp_esc32.data(), 14u) == 0);
        REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{exp_esc32}, dh, c) == Status::Ok && c == 14u);
        REQUIRE(dh.repair_seq == 0u && header_eq_no_rseq(dh, g_esc32));

        // M2-R GF16 6B (ws18 bit0=0, bit17=0 AND bit0=1, bit17=1) & GF32 7B golden vectors
        const std::array<uint8_t, 6u> exp_m2r16 = {0x24u, 0x0Bu, 0x3Cu, 0x2Bu, 0x9Au, 0x57u};
        REQUIRE(g_m2v16.serialize_relative(ByteSpan{wb}, w) == Status::Ok && w == 6u);
        REQUIRE(std::memcmp(wb.data(), exp_m2r16.data(), 6u) == 0);
        REQUIRE(RepairHeader::deserialize_relative(
                    ConstByteSpan{exp_m2r16}, 0x12345600ull, 0x12345700ull, dh, c) == Status::Ok &&
                c == 6u);
        REQUIRE(dh.repair_seq == 0u && header_eq_no_rseq(dh, g_m2v16));

        // M2-R GF16 6B with ws18=0x25679 (exercises both split bits: bit0=1 in byte1[7] and bit17=1 in byte4[0])
        const RepairHeader g_m2r16_hi{0x12365679ull, 0x12365679ull + 0x05A5ull, 78u, 0xABCDu, 0u, 0u};
        const std::array<uint8_t, 6u> exp_m2r16_hi = {0x24u, 0x8Bu, 0x3Cu, 0x2Bu, 0x9Bu, 0x57u};
        REQUIRE(g_m2r16_hi.serialize_relative(ByteSpan{wb}, w) == Status::Ok && w == 6u);
        REQUIRE(std::memcmp(wb.data(), exp_m2r16_hi.data(), 6u) == 0);
        REQUIRE(RepairHeader::deserialize_relative(
                    ConstByteSpan{exp_m2r16_hi}, 0x12365600ull, 0x12365700ull, dh, c) == Status::Ok &&
                c == 6u);
        REQUIRE(dh.repair_seq == 0u && header_eq_no_rseq(dh, g_m2r16_hi));

        const std::array<uint8_t, 7u> exp_m2r32 = {0xB4u, 0x24u, 0x5Eu, 0x4Du, 0xAAu, 0x54u, 0xABu};
        REQUIRE(g_m2v32.serialize_relative(ByteSpan{wb}, w) == Status::Ok && w == 7u);
        REQUIRE(std::memcmp(wb.data(), exp_m2r32.data(), 7u) == 0);
        REQUIRE(RepairHeader::deserialize_relative(
                    ConstByteSpan{exp_m2r32}, 0x0000123456789A00ull, 0x0000123456789B00ull, dh, c) == Status::Ok &&
                c == 7u);
        REQUIRE(dh.repair_seq == 0u && header_eq_no_rseq(dh, g_m2v32));

        // Multiplexed source 0xC1 (5B) golden vector: seq=0x12345678
        const std::array<uint8_t, 5u> exp_src5 = {0xC1u, 0x78u, 0x56u, 0x34u, 0x12u};
        REQUIRE(StreamCompactFrame::serialize_source(0x12345678ull, ByteSpan{wb}, w) == Status::Ok && w == 5u);
        REQUIRE(std::memcmp(wb.data(), exp_src5.data(), 5u) == 0);
        StreamCompactFrame sf{};
        REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{exp_src5}, sf, c) == Status::Ok &&
                c == 5u && sf.kind == StreamCompactFrame::Kind::Source && sf.source_seq == 0x12345678ull);
    }

    // (b) Exhaustive M2-Var width, bit-boundary, and non-canonical rejection sweep
    {
        const uint64_t win_starts[] = {
            0u,
            1u,
            0xFFFFFFFEull,
            0xFFFFFFFFull,                                      // max w_mode=0 (8/9B)
            0x100000000ull,                                     // min w_mode=1 (10/11B)
            0xFFFFFFFFFFFEull,
            0xFFFFFFFFFFFFull,                                  // max w_mode=1 (10/11B)
            0x1000000000000ull,                                 // min w_mode=2 (12/13B)
            kStreamMaxSequence - 16384u,
            std::numeric_limits<uint64_t>::max() - 16384u,      // exact UINT64_MAX endpoint
        };
        const uint64_t win_lens[] = {1u, 2u, 31u, 32u, 33u, 511u, 512u, 16383u, 16384u};
        const uint32_t gf16_coords[] = {0x8000u, 0x8001u, 0xAAAAu, 0xD555u, 0xFFFFu};
        const uint32_t gf32_coords[] = {0x800000u, 0x800001u, 0xAAAAAAu, 0xD55555u, 0xFFFFFFu};

        for (uint64_t ws : win_starts) {
            const size_t expected_ws_bytes =
                (ws < (uint64_t{1u} << 32u)) ? 4u : ((ws < (uint64_t{1u} << 48u)) ? 6u : 8u);
            for (uint64_t wlen : win_lens) {
                // GF16 anchored
                for (uint32_t rc : gf16_coords) {
                    const RepairHeader h{ws, ws + wlen, 0x777777u, rc, 0u, 0u};
                    const size_t exp_sz = 1u + 3u + expected_ws_bytes;
                    REQUIRE(h.is_canonical_anchored_repair());
                    REQUIRE(h.compact_serialized_size() == exp_sz);

                    std::array<uint8_t, 24u> buf{};
                    buf.fill(0xC3u);
                    size_t written = sentinel_sz;
                    REQUIRE(h.serialize_compact(ByteSpan{buf}, written) == Status::Ok);
                    REQUIRE(written == exp_sz);
                    REQUIRE((buf[0] >> 6u) < 3u);
                    REQUIRE(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{buf.data(), 1u}) == exp_sz);
                    for (size_t i = exp_sz; i < buf.size(); ++i) {
                        REQUIRE(buf[i] == 0xC3u);
                    }

                    // Truncated decode returns InvalidSize & preserves outputs
                    for (size_t trunc = 0u; trunc < exp_sz; ++trunc) {
                        RepairHeader d = sentinel;
                        size_t cons = sentinel_sz;
                        REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{buf.data(), trunc}, d, cons) ==
                                Status::InvalidSize);
                        REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);
                    }

                    // Exact & oversized decode via RepairHeader and StreamCompactFrame
                    RepairHeader d{};
                    size_t cons = sentinel_sz;
                    REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{buf}, d, cons) == Status::Ok);
                    REQUIRE(cons == exp_sz && d.repair_seq == 0u && header_eq_no_rseq(d, h));

                    StreamCompactFrame sf{};
                    sf.kind = StreamCompactFrame::Kind::Source;
                    sf.source_seq = 0x999999u;
                    cons = sentinel_sz;
                    REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{buf}, sf, cons) == Status::Ok);
                    REQUIRE(cons == exp_sz && sf.kind == StreamCompactFrame::Kind::Repair &&
                            sf.source_seq == 0u && sf.repair.repair_seq == 0u &&
                            header_eq_no_rseq(sf.repair, h));
                }

                // GF32 anchored
                for (uint32_t rc : gf32_coords) {
                    const RepairHeader h{ws, ws + wlen, 0x888888u, rc, kRepairFlagParityGf32, 0u};
                    const size_t exp_sz = 1u + 4u + expected_ws_bytes;
                    REQUIRE(h.is_canonical_anchored_repair());
                    REQUIRE(h.compact_serialized_size() == exp_sz);

                    std::array<uint8_t, 24u> buf{};
                    buf.fill(0x5Au);
                    size_t written = sentinel_sz;
                    REQUIRE(StreamCompactFrame::serialize_repair(h, ByteSpan{buf}, written) == Status::Ok);
                    REQUIRE(written == exp_sz);
                    REQUIRE(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{buf.data(), 1u}) == exp_sz);
                    for (size_t i = exp_sz; i < buf.size(); ++i) {
                        REQUIRE(buf[i] == 0x5Au);
                    }

                    RepairHeader d{};
                    size_t cons = sentinel_sz;
                    REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{buf.data(), exp_sz}, d, cons) == Status::Ok);
                    REQUIRE(cons == exp_sz && d.repair_seq == 0u && header_eq_no_rseq(d, h));
                }
            }
        }

        // Non-canonical w_mode rejection (w_mode=1 with ws=0xFFFFFFFF; w_mode=2 with ws=0xFFFFFFFFFFFF)
        {
            std::array<uint8_t, 16u> bad{};
            // GF16 w_mode=1 (0x40), lm1=0, coord_low=0, ws=0xFFFFFFFF (6B LE)
            bad.fill(0u);
            bad[0] = 0x40u;
            bad[4] = 0xFFu; bad[5] = 0xFFu; bad[6] = 0xFFu; bad[7] = 0xFFu;
            RepairHeader d = sentinel;
            size_t cons = sentinel_sz;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{bad.data(), 10u}, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);

            // GF16 w_mode=2 (0x80), ws=0xFFFFFFFFFFFF (8B LE)
            bad.fill(0u);
            bad[0] = 0x80u;
            for (size_t i = 0u; i < 6u; ++i) bad[4u + i] = 0xFFu;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{bad.data(), 12u}, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);

            // GF16 w_mode=2 (0x80), lm1=15 (win_len=16), ws=UINT64_MAX - 10 -> 64-bit overflow!
            bad.fill(0u);
            bad[0] = 0x8Fu;  // w_mode=2, gf16, lm1=15
            const uint64_t ov_ws = std::numeric_limits<uint64_t>::max() - 10u;
            for (size_t i = 0u; i < 8u; ++i) bad[4u + i] = static_cast<uint8_t>((ov_ws >> (i * 8u)) & 0xFFu);
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{bad.data(), 12u}, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);
        }
    }

    // (c) General 0xC0 escape (valid non-canonical roundtrip + canonical-via-0xC0 rejection)
    {
        const RepairHeader escape_valid[] = {
            {0u, 0u, 5u, 0x8000u, 0u, 0u},                                  // empty GF16
            {123u, 123u, 6u, 0x800000u, kRepairFlagParityGf32, 0u},         // empty GF32
            {100u, 100u + 16385u, 7u, 0x8000u, 0u, 0u},                     // win_len > 16384 GF16
            {100u, 100u + 32767u, 8u, 0xFFFFFFu, kRepairFlagParityGf32, 0u},// max win_len=32767 GF32
            {0u, 16u, 9u, 0x0020u, 0u, 0u},                                 // non-anchored low GF16 coord
            {0u, 16u, 10u, 0x010000u, kRepairFlagParityGf32, 0u},           // non-anchored GF32 coord (bit23=0)
            {0u, 16u, 11u, 0x7FFFFFu, kRepairFlagParityGf32, 0u},           // max non-anchored GF32 coord
            {std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(), 0u, 0u, 0u, 0u},
        };
        for (const RepairHeader& eh : escape_valid) {
            const bool is_gf32 = ((eh.flags & kRepairFlagParityGf32) != 0u);
            const size_t exp_sz = is_gf32 ? 14u : 13u;
            REQUIRE(eh.validate());
            REQUIRE(!eh.is_canonical_anchored_repair());
            REQUIRE(eh.compact_serialized_size() == exp_sz);
            REQUIRE(eh.relative_serialized_size() == 0u);

            std::array<uint8_t, 20u> buf{};
            buf.fill(0x7Eu);
            size_t written = sentinel_sz;
            REQUIRE(eh.serialize_compact(ByteSpan{buf}, written) == Status::Ok);
            REQUIRE(written == exp_sz && buf[0] == 0xC0u);
            REQUIRE(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{buf.data(), 10u}) == 0u);
            REQUIRE(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{buf.data(), 11u}) == exp_sz);

            for (size_t trunc = 0u; trunc < exp_sz; ++trunc) {
                RepairHeader d = sentinel;
                size_t cons = sentinel_sz;
                REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{buf.data(), trunc}, d, cons) ==
                        Status::InvalidSize);
                REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);
                StreamCompactFrame sf{};
                sf.source_seq = 55u;
                REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{buf.data(), trunc}, sf, cons) ==
                        Status::InvalidSize);
                REQUIRE(sf.source_seq == 55u && cons == sentinel_sz);
            }

            RepairHeader d{};
            size_t cons = sentinel_sz;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{buf}, d, cons) == Status::Ok);
            REQUIRE(cons == exp_sz && d.repair_seq == 0u && header_eq_no_rseq(d, eh));

            StreamCompactFrame sf{};
            REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{buf}, sf, cons) == Status::Ok);
            REQUIRE(cons == exp_sz && sf.kind == StreamCompactFrame::Kind::Repair &&
                    header_eq_no_rseq(sf.repair, eh));
        }

        // Canonical anchored headers forged inside 0xC0 escape MUST be rejected!
        for (bool is_gf32 : {false, true}) {
            std::array<uint8_t, 16u> forged{};
            forged[0] = 0xC0u;
            // ws = 100, win_len = 16, anchored coord (0x8000 / 0x800000)
            forged[1] = 100u;
            forged[9] = 16u;
            forged[10] = is_gf32 ? 0x80u : 0x00u;
            if (is_gf32) {
                forged[13] = 0x80u;  // 0x800000 LE
            } else {
                forged[12] = 0x80u;  // 0x8000 LE
            }
            RepairHeader d = sentinel;
            size_t cons = sentinel_sz;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{forged.data(), is_gf32 ? 14u : 13u}, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);
        }

        // 0xC0 with ws + win_len overflow or colliding low coord -> InvalidArgument
        {
            std::array<uint8_t, 14u> bad{};
            bad[0] = 0xC0u;
            const uint64_t ov = std::numeric_limits<uint64_t>::max() - 3u;
            for (size_t i = 0u; i < 8u; ++i) bad[1u + i] = static_cast<uint8_t>((ov >> (i * 8u)) & 0xFFu);
            bad[9] = 10u;  // win_len = 10 -> wraps 64-bit
            bad[12] = 0x00u;
            RepairHeader d = sentinel;
            size_t cons = sentinel_sz;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{bad.data(), 13u}, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);

            // Colliding low coord (ws=10, win_len=10 -> [10,20), coord=15)
            bad.fill(0u);
            bad[0] = 0xC0u;
            bad[1] = 10u;
            bad[9] = 10u;
            bad[11] = 15u;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{bad.data(), 13u}, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);
        }
    }

    // (d) Multiplexed source frames (0xC1..0xC3) + 0xC4..0xFF rejection + RepairHeader source-tag rejection
    {
        const struct {
            uint64_t seq;
            size_t exp_bytes;
            uint8_t exp_tag;
        } src_cases[] = {
            {0u, 5u, 0xC1u},
            {1u, 5u, 0xC1u},
            {0xFFFFFFFFull, 5u, 0xC1u},
            {0x100000000ull, 7u, 0xC2u},
            {0xFFFFFFFFFFFFull, 7u, 0xC2u},
            {0x1000000000000ull, 9u, 0xC3u},
            {kStreamMaxSequence, 9u, 0xC3u},
        };
        for (const auto& sc : src_cases) {
            REQUIRE(StreamCompactFrame::source_serialized_size(sc.seq) == sc.exp_bytes);
            std::array<uint8_t, 16u> buf{};
            buf.fill(0xE1u);
            size_t w = sentinel_sz;
            REQUIRE(StreamCompactFrame::serialize_source(sc.seq, ByteSpan{buf}, w) == Status::Ok);
            REQUIRE(w == sc.exp_bytes && buf[0] == sc.exp_tag);
            REQUIRE(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{buf.data(), 1u}) == sc.exp_bytes);
            for (size_t i = sc.exp_bytes; i < buf.size(); ++i) {
                REQUIRE(buf[i] == 0xE1u);
            }

            // RepairHeader::deserialize_compact MUST reject source tags 0xC1..0xC3 as InvalidArgument!
            RepairHeader rd = sentinel;
            size_t cons = sentinel_sz;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{buf.data(), sc.exp_bytes}, rd, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(rd, sentinel) && cons == sentinel_sz);

            // Truncated StreamCompactFrame::deserialize -> InvalidSize
            for (size_t trunc = 0u; trunc < sc.exp_bytes; ++trunc) {
                StreamCompactFrame sf{};
                sf.kind = StreamCompactFrame::Kind::Repair;
                sf.repair = sentinel;
                REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{buf.data(), trunc}, sf, cons) ==
                        Status::InvalidSize);
                REQUIRE(sf.kind == StreamCompactFrame::Kind::Repair && header_eq_full(sf.repair, sentinel) &&
                        cons == sentinel_sz);
            }

            // Valid deserialize clears stale repair fields!
            StreamCompactFrame sf{};
            sf.kind = StreamCompactFrame::Kind::Repair;
            sf.repair = sentinel;
            REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{buf}, sf, cons) == Status::Ok);
            REQUIRE(cons == sc.exp_bytes && sf.kind == StreamCompactFrame::Kind::Source &&
                    sf.source_seq == sc.seq && header_eq_full(sf.repair, RepairHeader{}));
        }

        // seq > kStreamMaxSequence rejected on serialize & deserialize
        REQUIRE(StreamCompactFrame::source_serialized_size(kStreamMaxSequence + 1u) == 0u);
        REQUIRE(StreamCompactFrame::source_serialized_size(std::numeric_limits<uint64_t>::max()) == 0u);
        {
            std::array<uint8_t, 16u> buf{};
            buf.fill(0x3Du);
            size_t w = sentinel_sz;
            REQUIRE(StreamCompactFrame::serialize_source(kStreamMaxSequence + 1u, ByteSpan{buf}, w) ==
                    Status::InvalidArgument);
            REQUIRE(w == sentinel_sz && buf[0] == 0x3Du);
            REQUIRE(StreamCompactFrame::serialize_source(0u, ByteSpan{}, w) == Status::InvalidArgument);
            REQUIRE(StreamCompactFrame::serialize_source(0u, ByteSpan{buf.data(), 4u}, w) == Status::InvalidSize);
            REQUIRE(StreamCompactFrame::serialize_source(0x100000000ull, ByteSpan{buf.data(), 6u}, w) ==
                    Status::InvalidSize);

            // Non-canonical 0xC2 (seq < 2^32), non-canonical 0xC3 (seq < 2^48), and 0xC3 > kStreamMaxSequence
            StreamCompactFrame sf{};
            size_t cons = sentinel_sz;
            std::array<uint8_t, 16u> bad{};
            bad[0] = 0xC2u;
            bad[1] = 0xFFu; bad[2] = 0xFFu; bad[3] = 0xFFu; bad[4] = 0xFFu;
            REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{bad.data(), 7u}, sf, cons) ==
                    Status::InvalidArgument);
            bad.fill(0u);
            bad[0] = 0xC3u;
            for (size_t i = 0u; i < 6u; ++i) bad[1u + i] = 0xFFu;
            REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{bad.data(), 9u}, sf, cons) ==
                    Status::InvalidArgument);
            const uint64_t too_big = kStreamMaxSequence + 1u;
            bad[0] = 0xC3u;
            for (size_t i = 0u; i < 8u; ++i) bad[1u + i] = static_cast<uint8_t>((too_big >> (i * 8u)) & 0xFFu);
            REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{bad.data(), 9u}, sf, cons) ==
                    Status::InvalidArgument);
        }

        // EVERY reserved tag 0xC4..0xFF rejected immediately by prefix helper, RepairHeader, and StreamCompactFrame!
        for (uint32_t tag = 0xC4u; tag <= 0xFFu; ++tag) {
            std::array<uint8_t, 16u> buf{};
            buf[0] = static_cast<uint8_t>(tag);
            REQUIRE(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{buf}) == 0u);
            RepairHeader rd = sentinel;
            StreamCompactFrame sf{};
            sf.repair = sentinel;
            size_t cons = sentinel_sz;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{buf}, rd, cons) == Status::InvalidArgument);
            REQUIRE(header_eq_full(rd, sentinel) && cons == sentinel_sz);
            REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{buf}, sf, cons) == Status::InvalidArgument);
            REQUIRE(header_eq_full(sf.repair, sentinel) && cons == sentinel_sz);
        }
    }

    // (e) M2-R (6 B GF16 / 7 B GF32) wrap reconstruction, bit coverage, & anti-aliasing enforcement
    {
        const struct {
            uint64_t min_ws;
            uint64_t max_ws;
            uint64_t ws;
            uint64_t wlen;
            uint32_t coord;
            uint16_t flags;
        } rel_cases[] = {
            {0u, 0u, 0u, 1u, 0x8000u, 0u},                                          // pinned span=0
            {0u, 262143u, 0u, 16384u, 0xFFFFu, 0u},                                 // max valid span=2^18-1, min ws
            {0u, 262143u, 262143u, 129u, 0xAAAAu, 0u},                              // max valid span=2^18-1, max ws
            {262140u, 262150u, 262140u, 128u, 0x8001u, 0u},                         // across 2^18 wrap (low end)
            {262140u, 262150u, 262143u, 127u, 0xD555u, 0u},                         // ws18 = 0x3FFFF
            {262140u, 262150u, 262144u, 128u, 0x800001u, kRepairFlagParityGf32},    // ws18 = 0
            {262140u, 262150u, 262150u, 16384u, 0xFFFFFFu, kRepairFlagParityGf32},  // across 2^18 wrap (high end)
            {(uint64_t{1u} << 48u) + 262100u, (uint64_t{1u} << 48u) + 262200u,
             (uint64_t{1u} << 48u) + 262145u, 256u, 0xAAAAAAu, kRepairFlagParityGf32},
            {std::numeric_limits<uint64_t>::max() - 100u, std::numeric_limits<uint64_t>::max() - 16u,
             std::numeric_limits<uint64_t>::max() - 16u, 16u, 0x9999u, 0u},         // exact UINT64_MAX endpoint
        };
        for (const auto& rc : rel_cases) {
            const RepairHeader h{rc.ws, rc.ws + rc.wlen, 1234u, rc.coord, rc.flags, 0u};
            const size_t exp_sz = ((rc.flags & kRepairFlagParityGf32) != 0u) ? 7u : 6u;
            REQUIRE(h.relative_serialized_size() == exp_sz);

            std::array<uint8_t, 16u> buf{};
            buf.fill(0x8Cu);
            size_t w = sentinel_sz;
            REQUIRE(h.serialize_relative(ByteSpan{buf}, w) == Status::Ok);
            REQUIRE(w == exp_sz);
            for (size_t i = exp_sz; i < buf.size(); ++i) {
                REQUIRE(buf[i] == 0x8Cu);
            }

            // Truncated M2-R -> InvalidSize
            for (size_t trunc = 0u; trunc < exp_sz; ++trunc) {
                RepairHeader d = sentinel;
                size_t cons = sentinel_sz;
                REQUIRE(RepairHeader::deserialize_relative(
                            ConstByteSpan{buf.data(), trunc}, rc.min_ws, rc.max_ws, d, cons) ==
                        Status::InvalidSize);
                REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);
            }

            RepairHeader d{};
            size_t cons = sentinel_sz;
            REQUIRE(RepairHeader::deserialize_relative(
                        ConstByteSpan{buf}, rc.min_ws, rc.max_ws, d, cons) == Status::Ok);
            REQUIRE(cons == exp_sz && d.repair_seq == 0u && header_eq_no_rseq(d, h));
        }

        // Mandatory anti-aliasing rejections (Astra Condition #1!)
        {
            const RepairHeader h{1000u, 1002u, 0u, 0x8000u, 0u, 0u};
            std::array<uint8_t, 8u> buf{};
            size_t w = 0u;
            REQUIRE(h.serialize_relative(ByteSpan{buf}, w) == Status::Ok);
            REQUIRE(w == 6u);

            RepairHeader d = sentinel;
            size_t cons = sentinel_sz;
            // (1) Interval width == 2^18 (ambiguous alias: 1000 and 1000 + 262144 share ws18!)
            REQUIRE(RepairHeader::deserialize_relative(
                        ConstByteSpan{buf.data(), 6u}, 1000u, 1000u + 262144u, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);

            // (2) Inverted interval max < min
            REQUIRE(RepairHeader::deserialize_relative(
                        ConstByteSpan{buf.data(), 6u}, 1001u, 1000u, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);

            // (3) Out-of-interval ws18 (ws=1000 vs verified interval [1001, 1500] or [500, 999])
            REQUIRE(RepairHeader::deserialize_relative(
                        ConstByteSpan{buf.data(), 6u}, 1001u, 1500u, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(RepairHeader::deserialize_relative(
                        ConstByteSpan{buf.data(), 6u}, 500u, 999u, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);

            // (4) 64-bit win_end_exclusive overflow on decode (ws = UINT64_MAX - 2, win_len = 2 -> OK;
            //     ws = UINT64_MAX, win_len = 2 -> overflow!)
            const RepairHeader h_ov{262143u, 262145u, 0u, 0x8000u, 0u, 0u};  // ws18 == UINT64_MAX & 0x3FFFF!
            REQUIRE(h_ov.serialize_relative(ByteSpan{buf}, w) == Status::Ok);
            const uint64_t umax = std::numeric_limits<uint64_t>::max();
            REQUIRE(RepairHeader::deserialize_relative(
                        ConstByteSpan{buf.data(), 6u}, umax - 5u, umax, d, cons) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(d, sentinel) && cons == sentinel_sz);

            // (5) Non-canonical headers rejected by serialize_relative
            const RepairHeader non_canon[] = {
                {0u, 0u, 0u, 0x8000u, 0u, 0u},
                {0u, 16385u, 0u, 0x8000u, 0u, 0u},
                {0u, 16u, 0u, 0x0020u, 0u, 0u},
                {0u, 16u, 0u, 0x010000u, kRepairFlagParityGf32, 0u},
                {0u, 16u, 0u, 0x8000u, 0u, 1u},
            };
            for (const RepairHeader& nc : non_canon) {
                REQUIRE(nc.relative_serialized_size() == 0u);
                std::array<uint8_t, 8u> rb{};
                rb.fill(0x22u);
                size_t rw = sentinel_sz;
                REQUIRE(nc.serialize_relative(ByteSpan{rb}, rw) == Status::InvalidArgument);
                REQUIRE(rw == sentinel_sz && rb[0] == 0x22u);
            }
        }
    }

    // (f) Overlap & null/short precedence across serialize_compact, deserialize_compact,
    //     serialize_relative, deserialize_relative, serialize_source, and StreamCompactFrame::deserialize
    {
        struct OverlapArena {
            alignas(StreamCompactFrame) uint8_t storage[128u];
        } arena{};
        const RepairHeader h{100u, 116u, 7u, 0x8123u, 0u, 0u};

        // Null spans
        size_t w = sentinel_sz;
        RepairHeader dh = sentinel;
        StreamCompactFrame df{};
        df.repair = sentinel;
        REQUIRE(h.serialize_compact(ByteSpan{}, w) == Status::InvalidArgument);
        REQUIRE(h.serialize_relative(ByteSpan{}, w) == Status::InvalidArgument);
        REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{}, dh, w) == Status::InvalidArgument);
        REQUIRE(RepairHeader::deserialize_relative(ConstByteSpan{}, 0u, 1000u, dh, w) == Status::InvalidArgument);
        REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{}, df, w) == Status::InvalidArgument);
        REQUIRE(w == sentinel_sz && header_eq_full(dh, sentinel) && header_eq_full(df.repair, sentinel));

        // Short output buffers for serialize_compact / serialize_relative
        std::array<uint8_t, 16u> sb{};
        sb.fill(0x99u);
        REQUIRE(h.serialize_compact(ByteSpan{sb.data(), 7u}, w) == Status::InvalidSize);
        REQUIRE(h.serialize_relative(ByteSpan{sb.data(), 5u}, w) == Status::InvalidSize);
        const RepairHeader h32{100u, 116u, 7u, 0x800123u, kRepairFlagParityGf32, 0u};
        REQUIRE(h32.serialize_compact(ByteSpan{sb.data(), 8u}, w) == Status::InvalidSize);
        REQUIRE(h32.serialize_relative(ByteSpan{sb.data(), 6u}, w) == Status::InvalidSize);
        for (uint8_t b : sb) REQUIRE(b == 0x99u);
        REQUIRE(w == sentinel_sz);

        // Clean, zero-UB serializer overlaps (each fixture uses an intact valid RepairHeader
        // and verifies positive control so rejection can ONLY come from overlap checks — `A3-P1-2`!)
        {
            // (1) this vs out overlap (both directions)
            std::memset(arena.storage, 0x66u, sizeof(arena.storage));
            RepairHeader* hp0 = ::new (arena.storage + 0u) RepairHeader(h);
            REQUIRE(hp0->is_canonical_anchored_repair());
            uint8_t snap[128u]{};
            std::memcpy(snap, arena.storage, sizeof(snap));
            REQUIRE(hp0->serialize_compact(ByteSpan{arena.storage + 16u, 16u}, w) == Status::InvalidArgument);
            REQUIRE(hp0->serialize_relative(ByteSpan{arena.storage + 16u, 16u}, w) == Status::InvalidArgument);
            REQUIRE(std::memcmp(arena.storage, snap, sizeof(snap)) == 0 && w == sentinel_sz);

            std::memset(arena.storage, 0x66u, sizeof(arena.storage));
            RepairHeader* hp8 = ::new (arena.storage + 8u) RepairHeader(h);
            REQUIRE(hp8->is_canonical_anchored_repair());
            std::memcpy(snap, arena.storage, sizeof(snap));
            // Writes [4..12) (compact 8B) and [4..10) (relative 6B): genuinely overlaps [8..40)!
            REQUIRE(hp8->serialize_compact(ByteSpan{arena.storage + 4u, 16u}, w) == Status::InvalidArgument);
            REQUIRE(hp8->serialize_relative(ByteSpan{arena.storage + 4u, 16u}, w) == Status::InvalidArgument);
            REQUIRE(std::memcmp(arena.storage, snap, sizeof(snap)) == 0 && w == sentinel_sz);
            // Positive control: adjacent [0..8) / [0..6) inside a 16B span is disjoint from [8..40) -> Ok!
            size_t adj_w = 0u;
            REQUIRE(hp8->serialize_compact(ByteSpan{arena.storage + 0u, 16u}, adj_w) == Status::Ok && adj_w == 8u);
            REQUIRE(hp8->serialize_relative(ByteSpan{arena.storage + 0u, 16u}, adj_w) == Status::Ok && adj_w == 6u);
            REQUIRE(header_eq_full(*hp8, h));

            // (2) this vs out_written overlap: bind directly to a live matching-type member!
            RepairHeader h_live = h;
            std::array<uint8_t, 16u> out_ok{};
            out_ok.fill(0x7Au);
            [&](auto& hdr_obj) {
                if constexpr (std::is_same_v<size_t, uint64_t>) {
                    hdr_obj.repair_seq = sentinel_sz;
                    REQUIRE(hdr_obj.is_canonical_anchored_repair());
                    REQUIRE(hdr_obj.serialize_compact(ByteSpan{out_ok}, hdr_obj.repair_seq) ==
                            Status::InvalidArgument);
                    REQUIRE(hdr_obj.serialize_relative(ByteSpan{out_ok}, hdr_obj.repair_seq) ==
                            Status::InvalidArgument);
                    REQUIRE(hdr_obj.repair_seq == sentinel_sz);
                } else if constexpr (std::is_same_v<size_t, uint32_t>) {
                    REQUIRE(hdr_obj.is_canonical_anchored_repair());
                    REQUIRE(hdr_obj.serialize_compact(ByteSpan{out_ok}, hdr_obj.repair_coord) ==
                            Status::InvalidArgument);
                    REQUIRE(hdr_obj.serialize_relative(ByteSpan{out_ok}, hdr_obj.repair_coord) ==
                            Status::InvalidArgument);
                    REQUIRE(hdr_obj.repair_coord == h.repair_coord);
                }
            }(h_live);
            for (uint8_t b : out_ok) REQUIRE(b == 0x7Au);

            // (3) out vs out_written overlap (completely disjoint from stack header `h`!)
            std::memset(arena.storage, 0x66u, sizeof(arena.storage));
            size_t* wp_in_out = ::new (arena.storage + 64u) size_t(sentinel_sz);
            uint8_t snap_out[16u]{};
            std::memcpy(snap_out, arena.storage + 64u, sizeof(snap_out));
            REQUIRE(h.serialize_compact(ByteSpan{arena.storage + 64u, 16u}, *wp_in_out) == Status::InvalidArgument);
            REQUIRE(h.serialize_relative(ByteSpan{arena.storage + 64u, 16u}, *wp_in_out) == Status::InvalidArgument);
            REQUIRE(StreamCompactFrame::serialize_source(42u, ByteSpan{arena.storage + 64u, 16u}, *wp_in_out) ==
                    Status::InvalidArgument);
            REQUIRE(*wp_in_out == sentinel_sz);
            REQUIRE(std::memcmp(arena.storage + 64u, snap_out, sizeof(snap_out)) == 0);
        }

        // Clean, zero-UB deserializer overlaps with positive-control proof that the identical bytes
        // decode to Status::Ok when passed a disjoint output!
        {
            std::array<uint8_t, 16u> wire_c{}, wire_r{}, wire_s{};
            size_t wc = 0u, wr = 0u, ws_len = 0u;
            REQUIRE(h.serialize_compact(ByteSpan{wire_c}, wc) == Status::Ok && wc == 8u);
            REQUIRE(h.serialize_relative(ByteSpan{wire_r}, wr) == Status::Ok && wr == 6u);
            REQUIRE(StreamCompactFrame::serialize_source(42u, ByteSpan{wire_s}, ws_len) == Status::Ok && ws_len == 5u);

            // Store valid 8B wire_c bytes as the object representation of live `dh_c.win_start`!
            uint64_t wire_c_u64 = 0u;
            std::memcpy(&wire_c_u64, wire_c.data(), 8u);
            RepairHeader dh_c{wire_c_u64, wire_c_u64, 0x3333u, 0x8444u, 0u, 0u};
            const RepairHeader dh_c_snap = dh_c;
            const auto* dh_c_bytes = reinterpret_cast<const uint8_t*>(&dh_c);
            RepairHeader disjoint_out{};
            size_t ok_c = 0u;
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{dh_c_bytes, wc}, disjoint_out, ok_c) == Status::Ok);
            REQUIRE(ok_c == wc && header_eq_no_rseq(disjoint_out, h));
            REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{dh_c_bytes, wc}, dh_c, w) ==
                    Status::InvalidArgument);
            REQUIRE(header_eq_full(dh_c, dh_c_snap) && w == sentinel_sz);

            // Store valid 6B wire_r bytes in live `dh_r.win_start`!
            uint64_t wire_r_u64 = 0u;
            std::memcpy(&wire_r_u64, wire_r.data(), 6u);
            RepairHeader dh_r{wire_r_u64, wire_r_u64, 0x3333u, 0x8444u, 0u, 0u};
            const RepairHeader dh_r_snap = dh_r;
            const auto* dh_r_bytes = reinterpret_cast<const uint8_t*>(&dh_r);
            REQUIRE(RepairHeader::deserialize_relative(
                        ConstByteSpan{dh_r_bytes, wr}, 0u, 1000u, disjoint_out, ok_c) == Status::Ok);
            REQUIRE(ok_c == wr && header_eq_no_rseq(disjoint_out, h));
            REQUIRE(RepairHeader::deserialize_relative(
                        ConstByteSpan{dh_r_bytes, wr}, 0u, 1000u, dh_r, w) == Status::InvalidArgument);
            REQUIRE(header_eq_full(dh_r, dh_r_snap) && w == sentinel_sz);

            // StreamCompactFrame overlap strictly inside leading `sf_ov.source_seq` (disjoint from `sf_ov.repair`!)
            StreamCompactFrame sf_ov{};
            sf_ov.kind = StreamCompactFrame::Kind::Source;
            sf_ov.source_seq = wire_c_u64;
            sf_ov.repair = sentinel;
            const auto* sf_seq_bytes = reinterpret_cast<const uint8_t*>(&sf_ov.source_seq);
            StreamCompactFrame disjoint_sf{};
            REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{sf_seq_bytes, wc}, disjoint_sf, ok_c) == Status::Ok);
            REQUIRE(ok_c == wc && disjoint_sf.kind == StreamCompactFrame::Kind::Repair &&
                    header_eq_no_rseq(disjoint_sf.repair, h));
            REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{sf_seq_bytes, wc}, sf_ov, w) ==
                    Status::InvalidArgument);
            REQUIRE(sf_ov.kind == StreamCompactFrame::Kind::Source && sf_ov.source_seq == wire_c_u64 &&
                    header_eq_full(sf_ov.repair, sentinel) && w == sentinel_sz);

            // out vs out_consumed overlap via live matching-type member (zero storage reuse!)
            RepairHeader dh_alias = sentinel;
            StreamCompactFrame sf_alias_obj{};
            [&](auto& hdr_obj, auto& sf_alias) {
                if constexpr (std::is_same_v<size_t, uint64_t>) {
                    hdr_obj.repair_seq = sentinel_sz;
                    const RepairHeader dh_alias_snap = hdr_obj;
                    REQUIRE(RepairHeader::deserialize_compact(
                                ConstByteSpan{wire_c.data(), wc}, hdr_obj, hdr_obj.repair_seq) ==
                            Status::InvalidArgument);
                    REQUIRE(header_eq_full(hdr_obj, dh_alias_snap));
                    REQUIRE(RepairHeader::deserialize_relative(
                                ConstByteSpan{wire_r.data(), wr}, 0u, 1000u, hdr_obj, hdr_obj.repair_seq) ==
                            Status::InvalidArgument);
                    REQUIRE(header_eq_full(hdr_obj, dh_alias_snap));
                    sf_alias.kind = StreamCompactFrame::Kind::Repair;
                    sf_alias.source_seq = sentinel_sz;
                    sf_alias.repair = sentinel;
                    REQUIRE(StreamCompactFrame::deserialize(
                                ConstByteSpan{wire_s.data(), ws_len}, sf_alias, sf_alias.source_seq) ==
                            Status::InvalidArgument);
                    REQUIRE(sf_alias.kind == StreamCompactFrame::Kind::Repair && sf_alias.source_seq == sentinel_sz &&
                            header_eq_full(sf_alias.repair, sentinel));
                } else if constexpr (std::is_same_v<size_t, uint32_t>) {
                    const RepairHeader dh_alias_snap = hdr_obj;
                    REQUIRE(RepairHeader::deserialize_compact(
                                ConstByteSpan{wire_c.data(), wc}, hdr_obj, hdr_obj.repair_coord) ==
                            Status::InvalidArgument);
                    REQUIRE(header_eq_full(hdr_obj, dh_alias_snap));
                    REQUIRE(RepairHeader::deserialize_relative(
                                ConstByteSpan{wire_r.data(), wr}, 0u, 1000u, hdr_obj, hdr_obj.repair_coord) ==
                            Status::InvalidArgument);
                    REQUIRE(header_eq_full(hdr_obj, dh_alias_snap));
                    sf_alias.kind = StreamCompactFrame::Kind::Source;
                    sf_alias.source_seq = 0x1234u;
                    sf_alias.repair = sentinel;
                    REQUIRE(StreamCompactFrame::deserialize(
                                ConstByteSpan{wire_c.data(), wc}, sf_alias, sf_alias.repair.repair_coord) ==
                            Status::InvalidArgument);
                    REQUIRE(sf_alias.kind == StreamCompactFrame::Kind::Source && sf_alias.source_seq == 0x1234u &&
                            header_eq_full(sf_alias.repair, sentinel));
                }
            }(dh_alias, sf_alias_obj);

            // in vs out_consumed overlap (valid wire bytes stored inside live `size_t`)
            if constexpr (sizeof(size_t) == 8u) {
                size_t wire_as_sz = static_cast<size_t>(wire_c_u64);
                const auto* sz_bytes = reinterpret_cast<const uint8_t*>(&wire_as_sz);
                RepairHeader tmp_dh = sentinel;
                REQUIRE(RepairHeader::deserialize_compact(ConstByteSpan{sz_bytes, wc}, tmp_dh, wire_as_sz) ==
                        Status::InvalidArgument);
                REQUIRE(header_eq_full(tmp_dh, sentinel) && wire_as_sz == static_cast<size_t>(wire_c_u64));
            }
        }

        // Wrapped-pointer & 3-way wrap>overlap precedence regressions (`M2W1-R2-P1-1/2` & Astra #919)
        // Tested WITHOUT constructing invalid std::span ranges so `-D_GLIBCXX_DEBUG` + UBSan stay 100% clean!
        {
            const uintptr_t uptr_max = std::numeric_limits<uintptr_t>::max();
            const auto* const max_ptr = reinterpret_cast<const uint8_t*>(uptr_max);
            const auto* const wrap2_ptr = reinterpret_cast<const uint8_t*>(uptr_max - 2u);
            const auto* const wrap10_ptr = reinterpret_cast<const uint8_t*>(uptr_max - 10u);
            const auto* const wrap_sz_ptr = reinterpret_cast<const uint8_t*>(uptr_max - sizeof(size_t) + 1u);
            const auto* const nonwrap_ptr = reinterpret_cast<const uint8_t*>(uptr_max - 16u);

            // Single-range wrap boundaries (`detail::stream_range_wraps`)
            REQUIRE(!detail::stream_range_wraps(nullptr, 16u));
            REQUIRE(!detail::stream_range_wraps(max_ptr, 0u));
            REQUIRE(detail::stream_range_wraps(max_ptr, 1u));
            REQUIRE(!detail::stream_range_wraps(wrap2_ptr, 1u));
            REQUIRE(!detail::stream_range_wraps(wrap2_ptr, 2u));
            REQUIRE(detail::stream_range_wraps(wrap2_ptr, 3u));
            REQUIRE(detail::stream_range_wraps(wrap2_ptr, 16u));
            REQUIRE(!detail::stream_range_wraps(wrap10_ptr, 8u));
            REQUIRE(detail::stream_range_wraps(wrap10_ptr, 16u));
            REQUIRE(detail::stream_range_wraps(wrap_sz_ptr, sizeof(size_t)));
            REQUIRE(!detail::stream_range_wraps(nonwrap_ptr, 16u));
            REQUIRE(detail::stream_range_wraps(nonwrap_ptr, 17u));

            // 2-way and 3-way wrap > overlap precedence (`detail::stream_check_disjoint_ranges{,3}`):
            // Even when range A overlaps range B, a wrapping range C MUST return Status::InvalidSize!
            uint8_t local_buf[32u]{};
            REQUIRE(detail::stream_check_disjoint_ranges(local_buf, 16u, local_buf + 8u, 16u) ==
                    Status::InvalidArgument);
            REQUIRE(detail::stream_check_disjoint_ranges(wrap2_ptr, 16u, local_buf, 16u) ==
                    Status::InvalidSize);
            REQUIRE(detail::stream_check_disjoint_ranges(local_buf, 16u, wrap_sz_ptr, sizeof(size_t)) ==
                    Status::InvalidSize);
            REQUIRE(detail::stream_check_disjoint_ranges3(
                        local_buf, 16u, local_buf + 4u, 16u, wrap_sz_ptr, sizeof(size_t)) ==
                    Status::InvalidSize);
            REQUIRE(detail::stream_check_disjoint_ranges3(
                        wrap_sz_ptr, sizeof(size_t), local_buf, 16u, local_buf + 4u, 16u) ==
                    Status::InvalidSize);
            REQUIRE(detail::stream_check_disjoint_ranges3(
                        local_buf, 16u, wrap10_ptr, 16u, local_buf + 4u, 16u) ==
                    Status::InvalidSize);
            REQUIRE(detail::stream_check_disjoint_ranges3(
                        local_buf, 8u, local_buf + 8u, 8u, local_buf + 16u, 8u) ==
                    Status::Ok);
            REQUIRE(detail::stream_check_disjoint_ranges3(
                        local_buf, 8u, local_buf + 8u, 8u, local_buf + 12u, 8u) ==
                    Status::InvalidArgument);

            // Raw-pointer `RepairHeader::deserialize(const uint8_t*, RepairHeader&)` (no std::span!):
            // wrapping pointer returns Status::InvalidSize without dereferencing and leaves `wd` untouched.
            RepairHeader wd = sentinel;
            REQUIRE(RepairHeader::deserialize(wrap2_ptr, wd) == Status::InvalidSize);
            REQUIRE(RepairHeader::deserialize(max_ptr, wd) == Status::InvalidSize);
            REQUIRE(header_eq_full(wd, sentinel));
        }
    }

    // (g) Live end-to-end StreamEncoder -> M2-Var / StreamCompactFrame & M2-R -> StreamDecoder roundtrips!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (uint64_t seq_base : {uint64_t{0u}, (uint64_t{1u} << 48u) + 1000u}) {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = (seq_base == 0u) ? 73u : 1408u;
            cfg.parity_field = field;
            cfg.key_seed = 0x84300001u ^ static_cast<uint32_t>(field);

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dsc(StreamDecoder::required_scratch_bytes(cfg));

            StreamEncoder enc;
            StreamDecoder dec_var, dec_rel;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec_var.reset(cfg, dws)));

            Workspace dws_rel(StreamDecoder::required_workspace_bytes(cfg));
            REQUIRE(is_ok(dec_rel.reset(cfg, dws_rel)));

            const size_t S = cfg.packet_bytes;
            const size_t wire = enc.repair_wire_bytes();
            const uint64_t salt = 0x8430112200000000ull ^ static_cast<uint64_t>(field) ^ (seq_base & 0xFFFFu);
            const size_t exp_src_hdr = (seq_base == 0u) ? 5u : 9u;
            const size_t exp_var_rep_hdr =
                (seq_base == 0u) ? ((field == StreamParityField::GF16) ? 8u : 9u)
                                 : ((field == StreamParityField::GF16) ? 12u : 13u);
            const size_t exp_rel_rep_hdr = (field == StreamParityField::GF16) ? 6u : 7u;

            // Multiplexed wire stream: source packets framed with 0xC1/0xC3 + S bytes;
            // repair packets framed with M2-Var (8/9/12/13 B) or M2-R (6/7 B) + wire bytes!
            std::vector<uint8_t> pkt(S);
            std::vector<uint64_t> dropped;
            for (uint64_t i = 0u; i < 64u; ++i) {
                const uint64_t seq = seq_base + i;
                fill_packet(seq, salt, pkt.data(), S);
                REQUIRE(enc.add_source_packet(seq, ConstByteSpan{pkt}) == Status::Ok);

                const bool drop = (i >= 12u && i < 20u) || (i == 41u) || (i == 57u);
                if (drop) {
                    dropped.push_back(seq);
                    continue;
                }
                // Pack multiplexed source datagram [compact_hdr || payload]
                std::vector<uint8_t> dgram(StreamCompactFrame::kMaxBytes + S);
                size_t hw = 0u;
                REQUIRE(StreamCompactFrame::serialize_source(seq, ByteSpan{dgram}, hw) == Status::Ok);
                REQUIRE(hw == exp_src_hdr);
                std::memcpy(dgram.data() + hw, pkt.data(), S);
                dgram.resize(hw + S);

                // Receiver demuxes single datagram stream!
                StreamCompactFrame rx{};
                size_t hc = 0u;
                REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{dgram}, rx, hc) == Status::Ok);
                REQUIRE(hc == exp_src_hdr && rx.kind == StreamCompactFrame::Kind::Source &&
                        rx.source_seq == seq);
                REQUIRE(dec_var.add_source_packet(
                            rx.source_seq, ConstByteSpan{dgram.data() + hc, dgram.size() - hc}, dsc) ==
                        Status::Ok);
                REQUIRE(dec_rel.add_source_packet(
                            seq, ConstByteSpan{dgram.data() + hc, dgram.size() - hc}, dsc) ==
                        Status::Ok);
            }

            // Emit 10 repairs, transmit over both M2-Var multiplexed stream and M2-R transport-anchored channel
            for (size_t r = 0u; r < dropped.size(); ++r) {
                std::vector<uint8_t> rep_payload(wire);
                RepairHeader hdr{};
                REQUIRE(enc.emit_repair(ByteSpan{rep_payload}, hdr, esc) == Status::Ok);

                // (1) M2-Var multiplexed datagram
                std::vector<uint8_t> var_dgram(StreamCompactFrame::kMaxBytes + wire);
                size_t hw = 0u;
                REQUIRE(StreamCompactFrame::serialize_repair(hdr, ByteSpan{var_dgram}, hw) == Status::Ok);
                REQUIRE(hw == exp_var_rep_hdr);
                std::memcpy(var_dgram.data() + hw, rep_payload.data(), wire);
                var_dgram.resize(hw + wire);

                StreamCompactFrame rx{};
                size_t hc = 0u;
                REQUIRE(StreamCompactFrame::deserialize(ConstByteSpan{var_dgram}, rx, hc) == Status::Ok);
                REQUIRE(hc == exp_var_rep_hdr && rx.kind == StreamCompactFrame::Kind::Repair &&
                        rx.repair.repair_seq == 0u && header_eq_no_rseq(rx.repair, hdr));
                REQUIRE(dec_var.add_repair_packet(
                            rx.repair, ConstByteSpan{var_dgram.data() + hc, var_dgram.size() - hc}, dsc) ==
                        Status::Ok);

                // (2) M2-R relative datagram (transport-verified interval [seq_base, seq_base + 128])
                std::vector<uint8_t> rel_dgram(RepairHeader::kRelativeGf32Bytes + wire);
                size_t rw = 0u;
                REQUIRE(hdr.serialize_relative(ByteSpan{rel_dgram}, rw) == Status::Ok);
                REQUIRE(rw == exp_rel_rep_hdr);
                std::memcpy(rel_dgram.data() + rw, rep_payload.data(), wire);
                rel_dgram.resize(rw + wire);

                RepairHeader rel_hdr{};
                size_t rc = 0u;
                REQUIRE(RepairHeader::deserialize_relative(
                            ConstByteSpan{rel_dgram}, seq_base, seq_base + 128u, rel_hdr, rc) == Status::Ok);
                REQUIRE(rc == exp_rel_rep_hdr && rel_hdr.repair_seq == 0u && header_eq_no_rseq(rel_hdr, hdr));
                REQUIRE(dec_rel.add_repair_packet(
                            rel_hdr, ConstByteSpan{rel_dgram.data() + rc, rel_dgram.size() - rc}, dsc) ==
                        Status::Ok);
            }

            // Verify 100% bit-exact recovery on BOTH M2-Var and M2-R decoders!
            std::vector<uint8_t> exp(S), got_v(S), got_r(S);
            for (uint64_t seq : dropped) {
                fill_packet(seq, salt, exp.data(), S);
                REQUIRE(dec_var.has_source_packet(seq));
                REQUIRE(dec_rel.has_source_packet(seq));
                REQUIRE(dec_var.copy_source_packet(seq, ByteSpan{got_v}) == Status::Ok);
                REQUIRE(dec_rel.copy_source_packet(seq, ByteSpan{got_r}) == Status::Ok);
                REQUIRE(got_v == exp);
                REQUIRE(got_r == exp);
            }
        }
    }

    std::printf("  -> PASS (M2-Var 8..14 B, 0xC0 escape, 0xC1..0xC3 source 5/7/9 B, 0xC4..0xFF reject, M2-R 6/7 B anti-aliasing & live roundtrips verified!)\n");
}

// ============================================================================
// Test 11: Track T3 — Two-Window Staggered Staircase Hankel Reduction (Thm 4.3)
//          + Auto Stage 1/2 Decoder Chunk Cap (`#952`, `#979`, `#1004`, `#1020`)
// ============================================================================

void test_track_t3_hankel_and_chunk_cap() {
    std::printf("[Test 11] Track T3 Two-Window Hankel Reduction (Thm 4.3) & Auto Chunk Cap...\n");

    // 11a. Exhaustive bit-exact two-window Hankel verification across GF16 & GF32:
    //      E in {16, 32, 64, 128, 256, 512}, symmetric & asymmetric (both h1 >= h2 and h1 < h2
    //      swap orientation, plus h == 1 boundary!), odd S in {1, 3, 17, 1408}, and S = 65536
    //      (multi-slab + 4-thread ThreadPool parity)!
    {
        struct CaseSpec {
            uint32_t l, c, r, m1, m2;
            size_t S;
            uint64_t base_seq;
            bool use_mt;
        };
        const CaseSpec cases[] = {
            // h1 == h2 == 4, odd S = 1, 3, 17, 1408, seq=0 (y=0 in L!)
            {4u, 8u, 4u, 8u, 8u, 1u, 0u, false},
            {4u, 8u, 4u, 8u, 8u, 3u, 0u, false},
            {4u, 8u, 4u, 8u, 8u, 17u, 0u, false},
            {4u, 8u, 4u, 8u, 8u, 1408u, 0u, false},
            // h == 1 boundary & swap orientation (h1 = 1 < h2 = 3 -> swapped!)
            {6u, 4u, 6u, 9u, 7u, 17u, 0u, false},
            // Asymmetric non-swapped (h1 = 6 > h2 = 2) and swapped (h1 = 2 < h2 = 6)
            {4u, 8u, 4u, 6u, 10u, 1408u, 100u, false},
            {4u, 8u, 4u, 10u, 6u, 1408u, 100u, false},
            // y == 0 (seq = 32768) inside C and inside R!
            {4u, 8u, 4u, 8u, 8u, 65u, 32760u, false},  // 32768 in C (offset 8)
            {4u, 8u, 4u, 8u, 8u, 65u, 32755u, false},  // 32768 in R (offset 13)
            // E = 32, 64 (direct path), E = 65 (first GF32 SubproductTree size!), 128, 256, 512!
            {8u, 16u, 8u, 16u, 16u, 1409u, 0u, false},
            {16u, 32u, 16u, 32u, 32u, 1408u, 32740u, false},
            {16u, 33u, 16u, 32u, 33u, 1408u, 0u, false},
            {32u, 64u, 32u, 64u, 64u, 1408u, 0u, false},
            {32u, 192u, 32u, 64u, 192u, 1408u, 0u, false},   // asymmetric swap (h1=160, h2=32)
            {32u, 192u, 32u, 192u, 64u, 1408u, 0u, false},   // asymmetric swap (h1=32 < h2=160)
            {64u, 128u, 64u, 128u, 128u, 1408u, 0u, false},
            {128u, 256u, 128u, 256u, 256u, 1408u, 0u, false},
            // Large multi-slab S = 65536 (1T & 4T ThreadPool!)
            {16u, 32u, 16u, 32u, 32u, 65536u, 0u, false},
            {16u, 32u, 16u, 32u, 32u, 65536u, 0u, true},
        };
        ThreadPool pool(4u);

        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
                const CaseSpec& cs = cases[ci];
                const uint32_t E = cs.l + cs.c + cs.r;
                REQUIRE(cs.m1 + cs.m2 == E);
                const uint32_t h1 = (cs.l + cs.c) - cs.m1;
                const uint32_t h2 = (cs.c + cs.r) - cs.m2;
                const uint32_t exp_h = (h1 < h2) ? h1 : h2;

                StreamConfig cfg{};
                cfg.window_size = std::max(64u, next_pow2(E * 2u));
                cfg.packet_bytes = cs.S;
                cfg.parity_field = field;
                cfg.decoder_history_windows = 2u;
                cfg.decoder_max_active_repairs = std::max(256u, E * 2u);
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));

                const uint64_t salt =
                    0x7300A10000000000ull ^ (uint64_t{ci} << 8u) ^ static_cast<uint64_t>(field);
                RecoveryRecorder rec{salt, cs.S, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t wire = enc.repair_wire_bytes();

                std::vector<uint8_t> pkt(cs.S);
                for (uint32_t i = 0u; i < cs.l + cs.c; ++i) {
                    fill_packet(cs.base_seq + i, salt, pkt.data(), cs.S);
                    REQUIRE(is_ok(enc.add_source_packet(cs.base_seq + i, pkt.data())));
                }
                std::vector<RepairHeader> hs(E);
                std::vector<std::vector<uint8_t>> rbufs(E, std::vector<uint8_t>(wire));
                for (uint32_t i = 0u; i < cs.m1; ++i) {
                    REQUIRE(is_ok(enc.emit_repair(rbufs[i].data(), &hs[i], escr)));
                }
                REQUIRE(is_ok(enc.advance_window(cs.base_seq + cs.l)));
                for (uint32_t i = cs.l + cs.c; i < E; ++i) {
                    fill_packet(cs.base_seq + i, salt, pkt.data(), cs.S);
                    REQUIRE(is_ok(enc.add_source_packet(cs.base_seq + i, pkt.data())));
                }
                for (uint32_t i = 0u; i < cs.m2; ++i) {
                    REQUIRE(is_ok(enc.emit_repair(rbufs[cs.m1 + i].data(), &hs[cs.m1 + i], escr)));
                }

                std::vector<const uint8_t*> ptrs(E);
                std::vector<size_t> szs(E, wire);
                for (uint32_t i = 0u; i < E; ++i) {
                    ptrs[i] = rbufs[i].data();
                }

                CountingDispatch cd{pool.parallel_for_fn()};
                ParallelForFn pfn = cs.use_mt ? cd.fn(4u) : ParallelForFn{};
                if (E > 64u) {
                    // Pre-feed E - 1 rows so the closing repair measures the exact Hankel pivot delta
                    // independently of intermediate kBatchChunkSize=64 underdetermined RREF checks.
                    REQUIRE(is_ok(dec.add_repair_batch(
                        hs.data(), ptrs.data(), szs.data(), E - 1u, dscr, pfn)));
                    REQUIRE(rec.seqs.empty());
                    const uint64_t piv_before = dec.stats().stage3_staircase_pivots;
                    cd.reset();
                    detail::stream_decoder_diag_reset();
                    REQUIRE(is_ok(dec.add_repair_packet(hs[E - 1u], ptrs[E - 1u], wire, dscr, pfn)));
                    REQUIRE(dec.stats().stage3_staircase_pivots - piv_before == exp_h);
                } else {
                    cd.reset();
                    detail::stream_decoder_diag_reset();
                    REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), E, dscr, pfn)));
                    REQUIRE(dec.stats().stage3_staircase_pivots == exp_h);
                }
                if (cs.use_mt) {
                    REQUIRE(cd.count() >= 1u);
                }
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSingular) == 0u);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == E);
                for (uint32_t i = 0u; i < E; ++i) {
                    REQUIRE(dec.has_source_packet(cs.base_seq + i));
                }
            }
        }
    }

    // 11b. Shared cross-group repair coords (X1 ∩ X2 != ∅) + legal source-domain repair_coord < 32768
    //      (a ∈ R, b ∈ L!) + y == 0 in GF16 & GF32 (`#1004` #2, `#1020` P1-2)!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        ScopedDecoderDiag diag_guard;
        const uint16_t fl = stream_parity_field_flags(field);
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 35u;
        cfg.parity_field = field;
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0x7300B20000000000ull ^ static_cast<uint64_t>(field);
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        // E = 16, (l=4, c=8, r=4), L=[0..3] (y=0!), C=[4..11], R=[12..15].
        // Group 1 on [0, 12): coords {12, 13, 14, 15 (all in R!), 100, 101, 102, 103} (8 rows)
        // Group 2 on [4, 16): coords {0, 1, 2, 3 (all in L!), 100, 101 (shared with X1!), 200, 201} (8 rows)
        const uint32_t x1_coords[8] = {12u, 13u, 14u, 15u, 100u, 101u, 102u, 103u};
        const uint32_t x2_coords[8] = {0u, 1u, 2u, 3u, 100u, 101u, 200u, 201u};
        std::vector<RepairHeader> hs(16u);
        std::vector<std::vector<uint8_t>> reps(16u);
        std::vector<const uint8_t*> ptrs(16u);
        std::vector<size_t> szs(16u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            hs[i] = RepairHeader{0u, 12u, i, x1_coords[i], fl, 0u};
            compute_oracle_repair(hs[i], cfg.packet_bytes, field, salt, reps[i]);
            ptrs[i] = reps[i].data();
            szs[i] = reps[i].size();
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            hs[8u + i] = RepairHeader{4u, 16u, 8u + i, x2_coords[i], fl, 0u};
            compute_oracle_repair(hs[8u + i], cfg.packet_bytes, field, salt, reps[8u + i]);
            ptrs[8u + i] = reps[8u + i].data();
            szs[8u + i] = reps[8u + i].size();
        }
        detail::stream_decoder_diag_reset();
        REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 16u, dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(rec.seqs.size() == 16u);
    }

    // 11c. Overdetermined 2-window staircases (`m1 + m2 > E`):
    //      valid surplus retirement, corrupted surplus `ComponentTx` rollback, and odd-`S` bad padding!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        ScopedDecoderDiag diag_guard;
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 3u;  // Odd S = 3 -> 1 logical zero-padding byte!
        cfg.parity_field = field;
        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0x7300C30000000000ull ^ static_cast<uint64_t>(field);
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamEncoder enc;
        StreamDecoder dec;
        REQUIRE(is_ok(enc.reset(cfg, ews)));
        REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
        const size_t wire = enc.repair_wire_bytes();

        // E = 16, (l=4, c=8, r=4), emit 10 Group-1 rows + 9 Group-2 rows = 19 rows (3 surplus!)
        std::vector<uint8_t> pkt(cfg.packet_bytes);
        for (uint64_t s = 0u; s < 12u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        std::vector<RepairHeader> hs(19u);
        std::vector<std::vector<uint8_t>> rbufs(19u, std::vector<uint8_t>(wire));
        for (uint32_t i = 0u; i < 10u; ++i) {
            REQUIRE(is_ok(enc.emit_repair(rbufs[i].data(), &hs[i], escr)));
        }
        REQUIRE(is_ok(enc.advance_window(4u)));
        for (uint64_t s = 12u; s < 16u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        for (uint32_t i = 0u; i < 9u; ++i) {
            REQUIRE(is_ok(enc.emit_repair(rbufs[10u + i].data(), &hs[10u + i], escr)));
        }

        // Pre-commit 14 rows (underdetermined: 10 from G1, 4 from G2)
        std::vector<const uint8_t*> ptrs(19u);
        std::vector<size_t> szs(19u, wire);
        for (uint32_t i = 0u; i < 19u; ++i) {
            ptrs[i] = rbufs[i].data();
        }
        REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 14u, dscr)));
        REQUIRE(dec.active_equation_count() == 14u);
        REQUIRE(rec.seqs.empty());

        // (1) Corrupt a deterministically UNSELECTED surplus row among tentative Group-2 rows
        //     `hs[14..18]` (largest `x_elem` -> left out by `pick_group_eqs` since m1_sq=10, m2_sq=6
        //     selects all 4 committed + 2 smallest-`x_elem` tentative Group-2 rows in BOTH GF16 & GF32!).
        //     MUST reconstruct via Hankel, reject via `verify_candidates_before_commit`
        //     (`kDiagTwoWindowHankelVerifyFail == 1`), and roll back cleanly to 14 committed equations!
        {
            auto coord_x = [&](uint32_t coord) noexcept -> uint32_t {
                return (field == StreamParityField::GF16)
                           ? static_cast<uint32_t>(omega16(static_cast<uint16_t>(coord)))
                           : omega32(coord);
            };
            size_t bad_idx = 0u;
            uint32_t max_x = coord_x(hs[14u].repair_coord);
            for (size_t k = 1u; k < 5u; ++k) {
                const uint32_t xk = coord_x(hs[14u + k].repair_coord);
                if (xk > max_x) {
                    max_x = xk;
                    bad_idx = k;
                }
            }
            std::vector<std::vector<uint8_t>> bad(rbufs.begin() + 14, rbufs.end());
            bad[bad_idx][0] ^= 0x5Au;
            const uint8_t* bps[5] = {bad[0].data(), bad[1].data(), bad[2].data(), bad[3].data(), bad[4].data()};
            REQUIRE(is_ok(dec.set_verify_wire_consistency(true)));
            detail::stream_decoder_diag_reset();
            REQUIRE(dec.add_repair_batch(&hs[14], bps, &szs[14], 5u, dscr) == Status::InvalidArgument);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelVerifyFail) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
            REQUIRE(dec.active_equation_count() == 14u);
            REQUIRE(rec.seqs.empty());
            REQUIRE(is_ok(dec.set_verify_wire_consistency(false)));
        }

        // (2) Corrupt a selected closing row (2 rows to reach 16, odd S=3 padding violated!) ->
        //     MUST reconstruct via Hankel, fail odd-S padding verification (`kDiagTwoWindowHankelVerifyFail == 1`),
        //     and roll back cleanly!
        {
            std::vector<uint8_t> b0 = rbufs[14];
            std::vector<uint8_t> b1 = rbufs[15];
            b1[wire - 1u] ^= 0x01u;  // Corrupts high plane -> breaks odd S=3 zero padding!
            const uint8_t* bps[2] = {b0.data(), b1.data()};
            detail::stream_decoder_diag_reset();
            REQUIRE(dec.add_repair_batch(&hs[14], bps, &szs[14], 2u, dscr) == Status::InvalidArgument);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelVerifyFail) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
            REQUIRE(dec.active_equation_count() == 14u);
            REQUIRE(rec.seqs.empty());
        }

        // (3) Valid 5-row closing batch -> Hankel solves all 16, verifies & retires all 3 surplus rows!
        detail::stream_decoder_diag_reset();
        REQUIRE(is_ok(dec.add_repair_batch(&hs[14], &ptrs[14], &szs[14], 5u, dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(rec.seqs.size() == 16u);
    }

    // 11d. Astra `#1020` P1-1 Exact Singular-Minor Fallback (both square-hold + delayed recovery AND
    //      single-batch overdetermined singular-minor -> clean RREF fallback!) in GF16 & GF32!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        ScopedDecoderDiag diag_guard;
        const uint16_t fl = stream_parity_field_flags(field);
        const uint64_t salt = 0x7300D40000000000ull ^ static_cast<uint64_t>(field);

        // Sources 0..15, (l=1, c=14, r=1):
        //   Group 1 [0, 15): X1 = {16..23} (8 rows)
        //   Group 2 [1, 16): X2 = {16..23} (8 rows -> rank(A)=10, rank(M)=1!) + surplus {24..29} (6 rows -> full rank 16!)
        std::vector<RepairHeader> hs(22u);
        std::vector<std::vector<uint8_t>> reps(22u);
        std::vector<const uint8_t*> ptrs(22u);
        std::vector<size_t> szs(22u);
        constexpr size_t kS = 41u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            hs[i] = RepairHeader{0u, 15u, i, 16u + i, fl, 0u};
            compute_oracle_repair(hs[i], kS, field, salt, reps[i]);
            ptrs[i] = reps[i].data();
            szs[i] = reps[i].size();
        }
        for (uint32_t i = 0u; i < 14u; ++i) {
            hs[8u + i] = RepairHeader{1u, 16u, 8u + i, 16u + i, fl, 0u};
            compute_oracle_repair(hs[8u + i], kS, field, salt, reps[8u + i]);
            ptrs[8u + i] = reps[8u + i].data();
            szs[8u + i] = reps[8u + i].size();
        }

        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = kS;
        cfg.parity_field = field;
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));

        // (1) Square singular hold (first 16 rows) -> graceful hold without corruption, then +6 surplus recovers all 16!
        {
            dws.reset();
            RecoveryRecorder rec{salt, kS, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 16u, dscr)));
            // Hankel detects rank(M) = 1 < 7 -> falls through to RREF, which immediately emits the
            // 2 uniquely determined outer singletons {0, 15} while holding [1..14] (`singular_holds >= 1`)!
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSingular) >= 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
            REQUIRE(dec.stats().singular_holds >= 1u);
            REQUIRE(rec.seqs.size() == 2u);
            REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(15u));
            REQUIRE(!dec.has_source_packet(1u) && !dec.has_source_packet(14u));
            // Now feed the 6 innovative Group-2 surplus repairs {24..29} -> exact recovery of [1..14]!
            REQUIRE(is_ok(dec.add_repair_batch(&hs[16], &ptrs[16], &szs[16], 6u, dscr)));
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(rec.seqs.size() == 16u);
        }

        // (2) Overdetermined singular-minor fallback (`#1020` P1-1): pre-commit Group 1 {16..23}
        //     (8 committed rows) so maximizing committed rows forces m1_sq = 8, m2_sq = 8,
        //     selecting an `x_elem`-sorted singular minor (rank 14 / Hankel rank 5 < 7; the rank-1
        //     minor is exercised in 11d(1) above) when all 14 Group-2 rows arrive in one batch ->
        //     Hankel MUST increment kDiagTwoWindowHankelSingular == 1, leave state intact, and fall
        //     through cleanly to RREF which recovers all 16 using surplus {24..29}!
        {
            dws.reset();
            RecoveryRecorder rec{salt, kS, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 8u, dscr)));
            REQUIRE(dec.active_equation_count() == 8u);
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(&hs[8], &ptrs[8], &szs[8], 14u, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSingular) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(rec.seqs.size() == 16u);
        }

        // (3) All 22 tentative rows in one batch: minimum-h subset selection chooses nonsingular
        //     (m1_sq = 2, m2_sq = 14, h = 1) minor -> Hankel solves directly in 1 pivot & retires all 6 surplus!
        {
            dws.reset();
            RecoveryRecorder rec{salt, kS, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 22u, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSingular) == 0u);
            REQUIRE(dec.stats().stage3_staircase_pivots == 1u);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(rec.seqs.size() == 16u);
        }
    }

    // 11e. 3-window staggered staircase: MUST bypass Hankel cleanly (0 Hankel attempts) -> RREF recovers!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        ScopedDecoderDiag diag_guard;
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 64u;
        cfg.parity_field = field;
        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        const uint64_t salt = 0x7300E50000000000ull ^ static_cast<uint64_t>(field);
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamEncoder enc;
        StreamDecoder dec;
        REQUIRE(is_ok(enc.reset(cfg, ews)));
        REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
        const size_t wire = enc.repair_wire_bytes();
        std::vector<uint8_t> pkt(cfg.packet_bytes);
        std::vector<RepairHeader> hs;
        std::vector<std::vector<uint8_t>> rbufs;
        auto emit_k = [&](uint32_t k) {
            for (uint32_t i = 0u; i < k; ++i) {
                RepairHeader h{};
                std::vector<uint8_t> b(wire);
                REQUIRE(is_ok(enc.emit_repair(b.data(), &h, escr)));
                hs.push_back(h);
                rbufs.push_back(std::move(b));
            }
        };
        for (uint64_t s = 0u; s < 14u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        emit_k(8u);  // [0, 14)
        REQUIRE(is_ok(enc.advance_window(6u)));
        for (uint64_t s = 14u; s < 19u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        emit_k(8u);  // [6, 19)
        REQUIRE(is_ok(enc.advance_window(12u)));
        for (uint64_t s = 19u; s < 24u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        emit_k(8u);  // [12, 24)
        std::vector<const uint8_t*> ptrs(hs.size());
        std::vector<size_t> szs(hs.size(), wire);
        for (size_t i = 0u; i < hs.size(); ++i) {
            ptrs[i] = rbufs[i].data();
        }
        detail::stream_decoder_diag_reset();
        REQUIRE(is_ok(dec.add_repair_batch(
            hs.data(), ptrs.data(), szs.data(), static_cast<uint32_t>(hs.size()), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSingular) == 0u);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(rec.seqs.size() == 24u);
    }

    // 11f. Astra `#1020` P0 Extreme Counterexample (`GF32, W = E = 1024, hist = 1, ma = 1024,
    //      S = 2048, (l,c,r) = (1, 1022, 1), h = 511`) at EXACT capacity & non-zero offsets,
    //      plus full 64-offset (`0..63`) exact-capacity Hankel sweep + evicting Hankel rollback!
    {
        ScopedDecoderDiag diag_guard;
        // (1) Extreme counterexample: GF32, E=1024, (1, 1022, 1), h=511, S=2048 at EXACT workspace & scratch!
        {
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 2048u;
            cfg.parity_field = StreamParityField::GF32;
            cfg.decoder_history_windows = 1u;
            cfg.decoder_max_active_repairs = 1024u;
            const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            const uint64_t salt = 0x7300F10240000000ull;
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t wire = enc.repair_wire_bytes();

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 1023u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            std::vector<RepairHeader> hs(1024u);
            std::vector<std::vector<uint8_t>> rbufs(1024u, std::vector<uint8_t>(wire));
            for (uint32_t i = 0u; i < 512u; ++i) {
                REQUIRE(is_ok(enc.emit_repair(rbufs[i].data(), &hs[i], escr)));
            }
            REQUIRE(is_ok(enc.advance_window(1u)));
            fill_packet(1023u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(1023u, pkt.data())));
            for (uint32_t i = 0u; i < 512u; ++i) {
                REQUIRE(is_ok(enc.emit_repair(rbufs[512u + i].data(), &hs[512u + i], escr)));
            }
            std::vector<const uint8_t*> ptrs(1024u);
            std::vector<size_t> szs(1024u, wire);
            for (uint32_t i = 0u; i < 1024u; ++i) {
                ptrs[i] = rbufs[i].data();
            }

            // Test exact capacity at guaranteed worst-case unaligned address (`addr % 64 == 1`, exact
            // 63 B alignment pad) AND with nonzero starting `dscr.used() == 1` (`#1067` P2-2)!
            std::vector<uint8_t> ws_mem(dws_need + 128u);
            std::vector<uint8_t> scr_mem(dscr_need + 128u);
            auto align64_ptr = [](uint8_t* p) noexcept -> uint8_t* {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
                const uintptr_t rem = addr & 63u;
                return p + ((rem == 0u) ? 0u : (64u - rem));
            };
            uint8_t* const ws_base = align64_ptr(ws_mem.data());
            uint8_t* const scr_base = align64_ptr(scr_mem.data());
            for (int mode = 0; mode < 2; ++mode) {
                Workspace dws = Workspace::from_external(ws_base + 1u, dws_need);
                Workspace dscr = (mode == 0)
                                     ? Workspace::from_external(scr_base + 1u, dscr_need)
                                     : Workspace::from_external(scr_base, dscr_need + 1u);
                if (mode == 1) {
                    REQUIRE(dscr.alloc<uint8_t>(1u, 1u) != nullptr);
                    REQUIRE(dscr.used() == 1u);
                }
                const size_t expected_used = (mode == 0) ? 0u : 1u;
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                // Pre-feed 1023 rows, then solve on exact 1024th row!
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 512u, dscr)));
                REQUIRE(is_ok(dec.add_repair_batch(&hs[512], &ptrs[512], &szs[512], 511u, dscr)));
                const uint64_t piv_before = dec.stats().stage3_staircase_pivots;
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(hs[1023], ptrs[1023], wire, dscr)));
                REQUIRE(dscr.used() == expected_used);
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
                REQUIRE(dec.stats().stage3_staircase_pivots - piv_before == 511u);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == 1024u);
            }
        }

        // (1b) GF32 SubproductTree Hankel (`E = 128`, `(1, 126, 1)`, `h = 63`) at exact capacity
        //      across offsets `{0, 1, 31, 63}`!
        {
            StreamConfig cfg{};
            cfg.window_size = 128u;
            cfg.packet_bytes = 2048u;
            cfg.parity_field = StreamParityField::GF32;
            cfg.decoder_history_windows = 1u;
            cfg.decoder_max_active_repairs = 128u;
            const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            const uint64_t salt = 0x7300F12800000000ull;
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t wire = enc.repair_wire_bytes();
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 127u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            std::vector<RepairHeader> hs(128u);
            std::vector<std::vector<uint8_t>> rbufs(128u, std::vector<uint8_t>(wire));
            for (uint32_t i = 0u; i < 64u; ++i) {
                REQUIRE(is_ok(enc.emit_repair(rbufs[i].data(), &hs[i], escr)));
            }
            REQUIRE(is_ok(enc.advance_window(1u)));
            fill_packet(127u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(127u, pkt.data())));
            for (uint32_t i = 0u; i < 64u; ++i) {
                REQUIRE(is_ok(enc.emit_repair(rbufs[64u + i].data(), &hs[64u + i], escr)));
            }
            std::vector<const uint8_t*> ptrs(128u);
            std::vector<size_t> szs(128u, wire);
            for (uint32_t i = 0u; i < 128u; ++i) {
                ptrs[i] = rbufs[i].data();
            }
            std::vector<uint8_t> ws_mem(dws_need + 64u);
            std::vector<uint8_t> scr_mem(dscr_need + 64u);
            for (size_t off : {size_t{0u}, size_t{1u}, size_t{31u}, size_t{63u}}) {
                Workspace dws = Workspace::from_external(ws_mem.data() + off, dws_need);
                Workspace dscr = Workspace::from_external(scr_mem.data() + off, dscr_need);
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 128u, dscr)));
                REQUIRE(dscr.used() == 0u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
                REQUIRE(dec.stats().stage3_staircase_pivots == 63u);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == 128u);
            }
        }

        // (2) Full 64-offset (`0..63`) exact-capacity Hankel sweep + Evicting Hankel rollback (`active_ev_tx`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 65u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256 (min)
            const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            const uint64_t salt = 0x7300F64000000000ull ^ static_cast<uint64_t>(field);
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t wire = enc.repair_wire_bytes();

            // Build E = 16 staggered burst [256..272) after populating [0..256) so opening a
            // repair on [256..272) evicts [0..16) and triggers `active_ev_tx` slot backup!
            std::vector<std::vector<uint8_t>> pkts(272u, std::vector<uint8_t>(cfg.packet_bytes));
            for (uint64_t s = 0u; s < 272u; ++s) {
                fill_packet(s, salt, pkts[s].data(), cfg.packet_bytes);
            }
            for (uint64_t s = 0u; s < 268u; ++s) {
                REQUIRE(is_ok(enc.add_source_packet(s, pkts[s].data())));
            }
            REQUIRE(is_ok(enc.advance_window(256u)));
            std::vector<RepairHeader> hs(17u);
            std::vector<std::vector<uint8_t>> rbufs(17u, std::vector<uint8_t>(wire));
            for (uint32_t i = 0u; i < 8u; ++i) {
                REQUIRE(is_ok(enc.emit_repair(rbufs[i].data(), &hs[i], escr)));
            }
            REQUIRE(is_ok(enc.advance_window(260u)));
            for (uint64_t s = 268u; s < 272u; ++s) {
                REQUIRE(is_ok(enc.add_source_packet(s, pkts[s].data())));
            }
            for (uint32_t i = 0u; i < 9u; ++i) {
                REQUIRE(is_ok(enc.emit_repair(rbufs[8u + i].data(), &hs[8u + i], escr)));
            }
            std::vector<const uint8_t*> ptrs(17u);
            std::vector<size_t> szs(17u, wire);
            for (uint32_t i = 0u; i < 17u; ++i) {
                ptrs[i] = rbufs[i].data();
            }

            std::vector<uint8_t> ws_mem(dws_need + 64u);
            std::vector<uint8_t> scr_mem(dscr_need + 64u);
            for (size_t off = 0u; off < 64u; ++off) {
                Workspace dws = Workspace::from_external(ws_mem.data() + off, dws_need);
                Workspace dscr = Workspace::from_external(scr_mem.data() + off, dscr_need);
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                // Populate [0..256) so ring slots 0..15 hold known packets [0..15]!
                for (uint64_t s = 0u; s < 256u; ++s) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkts[s].data(), dscr)));
                }
                // On off in {0, 63}, first test evicting Hankel rollback on the deterministically
                // UNSELECTED surplus row (`#1067` / `#1073` T3-P1-3): all 17 rows are tentative and
                // minimum-defect selects `m1_sq = 7, m2_sq = 9` (h = 3 < 4), leaving the Group-1 row
                // in `hs[0..7]` with maximum `x_elem` unselected in BOTH GF16 and GF32!
                if (off == 0u || off == 63u) {
                    auto coord_x = [&](uint32_t coord) noexcept -> uint32_t {
                        return (field == StreamParityField::GF16)
                                   ? static_cast<uint32_t>(omega16(static_cast<uint16_t>(coord)))
                                   : omega32(coord);
                    };
                    size_t bad_g1 = 0u;
                    uint32_t max_x = coord_x(hs[0u].repair_coord);
                    for (size_t k = 1u; k < 8u; ++k) {
                        const uint32_t xk = coord_x(hs[k].repair_coord);
                        if (xk > max_x) {
                            max_x = xk;
                            bad_g1 = k;
                        }
                    }
                    std::vector<uint8_t> bad_surplus = rbufs[bad_g1];
                    bad_surplus[0] ^= 0xFFu;
                    std::vector<const uint8_t*> bptrs = ptrs;
                    bptrs[bad_g1] = bad_surplus.data();
                    REQUIRE(is_ok(dec.set_verify_wire_consistency(true)));
                    detail::stream_decoder_diag_reset();
                    REQUIRE(dec.add_repair_batch(hs.data(), bptrs.data(), szs.data(), 17u, dscr) ==
                            Status::InvalidArgument);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelVerifyFail) == 1u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
                    REQUIRE(rec.seqs.empty());
                    REQUIRE(is_ok(dec.set_verify_wire_consistency(false)));
                    // Evicted slots [0..15] MUST be restored bit-exact after rollback!
                    std::vector<uint8_t> got(cfg.packet_bytes);
                    for (uint64_t s = 0u; s < 16u; ++s) {
                        REQUIRE(dec.has_source_packet(s));
                        REQUIRE(is_ok(dec.copy_source_packet(s, got.data())));
                        REQUIRE(got == pkts[s]);
                    }
                }
                // Now ingest valid 17-row evicting Hankel batch at exact capacity!
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 17u, dscr)));
                REQUIRE(dscr.used() == 0u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == 16u);
            }
        }

        // (3) `#1067` / `#1073` T3-P1-1 Regression: Oversized caller scratch arena MUST NOT let
        //     Hankel's opportunistic slab exceed its `s3_hankel` budget or `required_scratch_bytes(cfg)`!
        //     Verify byte-for-byte with 0xA5 guard sentinels above `required_scratch_bytes(cfg)` on
        //     Astra's exact witnesses (GF16 W=256 ma=256 cap=16 S=8192 [1T & 4T] and GF32 W=1024
        //     ma=1024 hist=1 S=2048 [4T])!
        {
            ThreadPool pool(4u);
            struct BudgetCase {
                StreamParityField field;
                uint32_t W;
                uint32_t ma;
                uint32_t hist;
                uint32_t max_chunk;
                size_t S;
                bool use_mt;
            };
            const BudgetCase bcases[] = {
                {StreamParityField::GF16, 256u, 256u, 2u, 16u, 8192u, false},
                {StreamParityField::GF16, 256u, 256u, 2u, 16u, 8192u, true},
                {StreamParityField::GF32, 1024u, 1024u, 1u, 256u, 2048u, true},
            };
            for (size_t bi = 0u; bi < sizeof(bcases) / sizeof(bcases[0]); ++bi) {
                const BudgetCase& bc = bcases[bi];
                StreamConfig cfg{};
                cfg.window_size = bc.W;
                cfg.packet_bytes = bc.S;
                cfg.parity_field = bc.field;
                cfg.decoder_history_windows = bc.hist;
                cfg.decoder_max_active_repairs = bc.ma;
                cfg.max_chunk_size = bc.max_chunk;

                const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
                const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
                const size_t huge_cap = dscr_need + (size_t{4u} * 1024u * 1024u);
                std::vector<uint8_t> scr_mem(huge_cap, uint8_t{0xA5u});
                std::memset(scr_mem.data(), 0, dscr_need);
                Workspace dws(dws_need);
                Workspace dscr = Workspace::from_external(scr_mem.data(), huge_cap);

                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                const uint64_t salt = 0x7300B0D600000000ull ^ static_cast<uint64_t>(bi);
                StreamEncoder enc;
                RecoveryRecorder rec{salt, bc.S, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t wire = enc.repair_wire_bytes();
                const uint32_t E = bc.W;
                const uint32_t half = E / 2u;

                std::vector<uint8_t> pkt(bc.S);
                for (uint64_t s = 0u; s < E - 1u; ++s) {
                    fill_packet(s, salt, pkt.data(), bc.S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                std::vector<RepairHeader> hs(E);
                std::vector<std::vector<uint8_t>> rbufs(E, std::vector<uint8_t>(wire));
                for (uint32_t i = 0u; i < half; ++i) {
                    REQUIRE(is_ok(enc.emit_repair(rbufs[i].data(), &hs[i], escr)));
                }
                REQUIRE(is_ok(enc.advance_window(1u)));
                fill_packet(E - 1u, salt, pkt.data(), bc.S);
                REQUIRE(is_ok(enc.add_source_packet(E - 1u, pkt.data())));
                for (uint32_t i = 0u; i < half; ++i) {
                    REQUIRE(is_ok(enc.emit_repair(rbufs[half + i].data(), &hs[half + i], escr)));
                }
                std::vector<const uint8_t*> ptrs(E);
                std::vector<size_t> szs(E, wire);
                for (uint32_t i = 0u; i < E; ++i) {
                    ptrs[i] = rbufs[i].data();
                }

                ParallelForFn pfn = bc.use_mt ? pool.parallel_for_fn() : ParallelForFn{};
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), half, dscr, pfn)));
                REQUIRE(is_ok(dec.add_repair_batch(
                    &hs[half], &ptrs[half], &szs[half], half - 1u, dscr, pfn)));
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(hs[E - 1u], ptrs[E - 1u], wire, dscr, pfn)));
                REQUIRE(dscr.used() == 0u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == E);
                // Every byte at or beyond `required_scratch_bytes(cfg)` MUST remain untouched 0xA5!
                for (size_t off = dscr_need; off < huge_cap; ++off) {
                    if (scr_mem[off] != uint8_t{0xA5u}) {
                        REQUIRE(scr_mem[off] == uint8_t{0xA5u});
                        break;
                    }
                }
            }
        }

        // (4) `#1067` / `#1073` T3-P1-2 Regression: Astra's exact under-sized caller scratch witness
        //     (`GF16, W=4096, hist=4, ma=22, S=2048`, 22-row batch from 11d(3) with aligned `856,128 B`
        //     arena): Hankel MUST decline pre-write (BEFORE writing candidate bytes) so `verify_candidates`
        //     NEVER fails post-write (`kDiagTwoWindowHankelVerifyFail == 0`), state stays 100% clean,
        //     and a follow-up call with `required_scratch_bytes` recovers all 16 packets bit-exact!
        {
            StreamConfig cfg{};
            cfg.window_size = 4096u;
            cfg.packet_bytes = 2048u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.decoder_history_windows = 4u;
            cfg.decoder_max_active_repairs = 22u;
            const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            REQUIRE(dscr_need > size_t{856128u});

            const uint16_t fl = stream_parity_field_flags(StreamParityField::GF16);
            const uint64_t salt = 0x7300F12000000000ull;
            std::vector<RepairHeader> hs(22u);
            std::vector<std::vector<uint8_t>> reps(22u);
            std::vector<const uint8_t*> ptrs(22u);
            std::vector<size_t> szs(22u);
            for (uint32_t i = 0u; i < 8u; ++i) {
                hs[i] = RepairHeader{0u, 15u, i, 16u + i, fl, 0u};
                compute_oracle_repair(hs[i], cfg.packet_bytes, StreamParityField::GF16, salt, reps[i]);
                ptrs[i] = reps[i].data();
                szs[i] = reps[i].size();
            }
            for (uint32_t i = 0u; i < 14u; ++i) {
                hs[8u + i] = RepairHeader{1u, 16u, 8u + i, 16u + i, fl, 0u};
                compute_oracle_repair(
                    hs[8u + i], cfg.packet_bytes, StreamParityField::GF16, salt, reps[8u + i]);
                ptrs[8u + i] = reps[8u + i].data();
                szs[8u + i] = reps[8u + i].size();
            }

            Workspace dws(dws_need);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Probe Astra's exact aligned 856,128 B witness + neighboring tight capacities below
            // `verify_need` (`856,384` and `856,512`): MUST decline pre-write with `WorkspaceTooSmall`!
            std::vector<uint8_t> tight_mem(size_t{857088u} + 128u);
            const uintptr_t addr = reinterpret_cast<uintptr_t>(tight_mem.data());
            uint8_t* const tight_base = tight_mem.data() + ((addr & 63u) ? (64u - (addr & 63u)) : 0u);
            for (size_t cap : {size_t{856128u}, size_t{856384u}, size_t{856512u}}) {
                Workspace tight_scr = Workspace::from_external(tight_base, cap);
                detail::stream_decoder_diag_reset();
                const Status st = dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 22u, tight_scr);
                REQUIRE(st == Status::WorkspaceTooSmall);
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelVerifyFail) == 0u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.empty());
                for (uint64_t s = 0u; s < 16u; ++s) {
                    REQUIRE(!dec.has_source_packet(s));
                }
            }

            // Follow-up with advertised `required_scratch_bytes` MUST succeed via Hankel (h = 1)!
            Workspace full_scr(dscr_need);
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 22u, full_scr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelVerifyFail) == 0u);
            REQUIRE(dec.stats().stage3_staircase_pivots == 1u);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(rec.seqs.size() == 16u);

            // Just above `verify_need` (`856,640 B`) on a fresh decoder MUST solve cleanly via Hankel
            // with 0 post-write verify failures!
            {
                dws.reset();
                RecoveryRecorder rec2{salt, cfg.packet_bytes, {}, {}};
                StreamDecoder dec2;
                REQUIRE(is_ok(dec2.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec2))));
                Workspace edge_scr = Workspace::from_external(tight_base, size_t{856640u});
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec2.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 22u, edge_scr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 1u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelVerifyFail) == 0u);
                REQUIRE(dec2.active_equation_count() == 0u);
                REQUIRE(rec2.seqs.size() == 16u);
            }
        }
    }

    // 11g. Auto Stage 1/2 Decoder Chunk Cap (Wave B-2B `R2-U6(a)`: `W=64 -> 64`, and for
    //      `W >= 128` with `max_chunk_size == 256`, `max(32, floor_pow2(W/4))`): exact Stage 1/2
    //      chunk counts across W in {64,128,256,384,512,768,1024}, explicit override preservation
    //      (`16, 32, 64, 128`), and unaligned-offset (`0, 1, 31, 63`) exact-capacity preflight!
    {
        struct CapExpect {
            uint32_t W;
            uint32_t cfg_g;
            uint32_t exp_dec_g;
            uint32_t total_pkts;
            uint32_t exp_intact_chunks;
            uint32_t exp_stage2_chunks;
        };
        const CapExpect caps[] = {
            // Auto cap: W=64 -> 64 (preserves single 64-pkt intact chunk!),
            // W=128 -> 32 (full 128-pkt window with drops {126,127}: [0,32), [32,64), [64,96) intact
            // Stage 1 + [96,128) damaged Stage 2 — strictly distinguishes g_max=32 from g_max=64!),
            // W=256 -> 64 (3 intact in [0..194)), W=384 -> 64 (4 in [0..258)),
            // W=512 -> 128 (2), W=768 -> 128 (2), W=1024 -> 256 (1)!
            {64u, 256u, 64u, 64u, 0u, 1u},
            {128u, 256u, 32u, 128u, 3u, 1u},
            {256u, 256u, 64u, 194u, 3u, 0u},
            {384u, 256u, 64u, 258u, 4u, 0u},
            {512u, 256u, 128u, 258u, 2u, 0u},
            {768u, 256u, 128u, 258u, 2u, 0u},
            // Wave D `4B.4`: W >= 1024 (plane_stride <= 8192) uses global 16-row Q-fold (16 intact G=16 leaves in [0..256))!
            {1024u, 256u, 16u, 258u, 16u, 0u},
            // Explicit caller overrides MUST be preserved verbatim (NOT auto-capped!)
            {128u, 64u, 64u, 128u, 1u, 1u},
            {256u, 128u, 128u, 130u, 1u, 0u},
            {512u, 64u, 64u, 258u, 4u, 0u},
            {768u, 32u, 32u, 258u, 8u, 0u},
            {1024u, 32u, 16u, 258u, 16u, 0u},
            {1024u, 16u, 16u, 258u, 16u, 0u},
        };
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            for (const CapExpect& ce : caps) {
                StreamConfig cfg{};
                cfg.window_size = ce.W;
                cfg.packet_bytes = 1408u;
                cfg.parity_field = field;
                cfg.max_chunk_size = ce.cfg_g;
                const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
                const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
                REQUIRE(dws_need > 0u && dscr_need > 0u);

                // Verify exact-capacity reset() at offsets 0, 1, 31, 63!
                std::vector<uint8_t> ws_mem(dws_need + 64u);
                std::vector<uint8_t> scr_mem(dscr_need + 64u);
                for (size_t off : {size_t{0u}, size_t{1u}, size_t{31u}, size_t{63u}}) {
                    Workspace dws = Workspace::from_external(ws_mem.data() + off, dws_need);
                    StreamDecoder dec_chk;
                    REQUIRE(is_ok(dec_chk.reset(cfg, dws)));
                    // Public config() MUST preserve caller's unmodified max_chunk_size!
                    REQUIRE(dec_chk.config().max_chunk_size == ce.cfg_g);
                }

                // Feed `total_pkts` packets with last 2 dropped, emit 2 repairs from encoder (note
                // encoder & decoder share auto caps at W=256..768 while wire remains invariant to
                // chunk size!), verify exact Stage 1 & Stage 2 counts and bit-exact recovery!
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws = Workspace::from_external(ws_mem.data() + 63u, dws_need);
                Workspace dscr = Workspace::from_external(scr_mem.data() + 63u, dscr_need);
                const uint64_t salt =
                    0x7300CA9000000000ull ^ (uint64_t{ce.W} << 16u) ^ (uint64_t{ce.cfg_g} << 4u) ^
                    static_cast<uint64_t>(field);
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t wire = enc.repair_wire_bytes();
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> rbuf(wire);

                const uint64_t drop0 = static_cast<uint64_t>(ce.total_pkts - 2u);
                const uint64_t drop1 = static_cast<uint64_t>(ce.total_pkts - 1u);

                for (uint64_t s = 0u; s < ce.total_pkts; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    if (s != drop0 && s != drop1) {
                        REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                    }
                }
                for (int k = 0; k < 2; ++k) {
                    RepairHeader h{};
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                    REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
                }
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == 2u);
                REQUIRE(ce.exp_dec_g >= kStreamMinChunkSize &&
                        (ce.total_pkts / ce.exp_dec_g) >=
                            (ce.exp_intact_chunks + ce.exp_stage2_chunks));
                REQUIRE(dec.stats().stage1_chunk_cancellations ==
                        static_cast<uint64_t>(2u) * ce.exp_intact_chunks);
                REQUIRE(dec.stats().stage2_chunk_cancellations ==
                        static_cast<uint64_t>(2u) * ce.exp_stage2_chunks);
            }
        }
    }

    std::printf("  -> PASS (Two-Window Hankel E=16..1024 GF16/GF32 + swap + y=0 + X1∩X2 + surplus rollback + singular-minor fallback + 64-offset + auto chunk cap verified!)\n");
}

// ----------------------------------------------------------------------------
// Test 12: Wave B-2B — Persistent Incremental Byte-Planar SIMD `[A | T]` RREF
//          (`R2-U1`) & Surgical Uniform-Loss Decoder Fixes (`R2-U6(a,b,c,d)`)
// ----------------------------------------------------------------------------
void test_wave_b2b_persistent_rref_and_u6() {
    std::printf("[Test 12] Wave B-2B Persistent Incremental SIMD RREF (R2-U1) & Uniform-Loss Fixes (R2-U6)...\n");

    // 12a. 1-by-1 Incremental 3-Window & 32-Window Staggered Staircases (GF16 & GF32):
    //      Verify persistent RREF stays hot (`kDiagPrrefRebuilds == 1`, high `kDiagPrrefHits`),
    //      survives interleaved future `add_source_packet` calls outside `[prref_min, prref_max]`,
    //      allocates 0 heap bytes, and recovers 100% bit-exact!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint16_t flags =
            (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : uint16_t{0u};
        for (uint32_t E : {16u, 64u, 128u, 256u, 512u}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = (E < 64u) ? 64u : E;
            cfg.packet_bytes = (E <= 128u) ? 1408u : 32u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt =
                0xB2B12A0000000000ull ^ (uint64_t{E} << 16u) ^ static_cast<uint64_t>(field);

            const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            std::vector<uint8_t> ws_mem(dws_need + 64u);
            std::vector<uint8_t> scr_mem(dscr_need + 64u);
            Workspace dws = Workspace::from_external(ws_mem.data() + 17u, dws_need);
            Workspace dscr = Workspace::from_external(scr_mem.data() + 29u, dscr_need);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // 3 distinct overlapping windows: W0=[0, E/2), W1=[E/4, 3E/4), W2=[E/2, E).
            // With m0=E/4+1, m1=E/2-2, m2=E/4+1 (total E): W0 alone is underdetermined,
            // W0+W1+W2 has 3 distinct windows (bypasses 2-window Hankel!) and solves only
            // on the final E-th repair!
            const uint32_t q4 = E / 4u;
            const uint32_t m0 = q4 + 1u;
            const uint32_t m1 = (2u * q4) - 2u;
            const uint32_t m2 = q4 + 1u;
            REQUIRE(m0 + m1 + m2 == E);

            std::vector<RepairHeader> hdrs;
            hdrs.reserve(E);
            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize;
            for (uint32_t k = 0u; k < m0 - 1u; ++k) {
                hdrs.push_back(RepairHeader{0u, 2u * q4, rseq++, coord++, flags, 0u});
            }
            for (uint32_t k = 0u; k < m1; ++k) {
                hdrs.push_back(RepairHeader{q4, 3u * q4, rseq++, coord++, flags, 0u});
            }
            for (uint32_t k = 0u; k < m2; ++k) {
                hdrs.push_back(RepairHeader{2u * q4, E, rseq++, coord++, flags, 0u});
            }
            // Final completing repair on W0 unlocks the entire 3-window staircase!
            hdrs.push_back(RepairHeader{0u, 2u * q4, rseq++, coord++, flags, 0u});

            std::vector<std::vector<uint8_t>> reps(E);
            for (uint32_t k = 0u; k < E; ++k) {
                compute_oracle_repair(hdrs[k], cfg.packet_bytes, field, salt, reps[k]);
            }

            std::vector<uint8_t> future_pkt(cfg.packet_bytes);
            uint64_t next_future_seq = static_cast<uint64_t>(E) + 2u;
            for (uint32_t k = 0u; k < E; ++k) {
                // Interleave future intact source packets strictly beyond `prref_max_col_seq`!
                if (k == m0 + 1u || k == E / 2u) {
                    fill_packet(next_future_seq, salt, future_pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(next_future_seq, future_pkt.data(), dscr)));
                    ++next_future_seq;
                }
                const uint64_t piv_before = dec.stats().stage3_staircase_pivots;
                REQUIRE(is_ok(dec.add_repair_packet(hdrs[k], reps[k].data(), wire, dscr)));
                // `#1185` P1-1: Verify exact `stage3_staircase_pivots` parity on rebuild (`k = m0 - 1`,
                // rank = m0) AND persistent hit (`k = m0`, rank extends m0 -> m0 + 1)!
                if (E == 16u) {
                    const uint64_t piv_delta = dec.stats().stage3_staircase_pivots - piv_before;
                    if (k + 1u < m0) {
                        REQUIRE(piv_delta == 0u);  // Pure-MDS bypass
                    } else if (k == m0 - 1u) {
                        REQUIRE(piv_delta == m0);  // Rebuild rank = 5
                    } else if (k == m0) {
                        REQUIRE(piv_delta == m0 + 1u);  // Persistent hit extends rank 5 -> 6!
                    }
                }
                if (k + 1u < E) {
                    REQUIRE(rec.seqs.empty());
                }
            }
            REQUIRE(rec.seqs.size() == E);
            for (uint32_t b = 0u; b < E; ++b) {
                REQUIRE(rec.seqs[b] == b);
                REQUIRE(dec.has_source_packet(b));
            }
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
            REQUIRE(dws.heap_allocations() == 0u);
            REQUIRE(dscr.heap_allocations() == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) >= (m1 + m2));
        }

        // 32-window sliding staggered staircase (`E = 256`, odd `S = 17`, 1-by-1 arrivals).
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 17u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12A3200000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // 32 distinct overlapping windows spanning [0, 256), 8 repairs each = 256 total!
            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 100u;
            std::vector<uint8_t> rep;
            for (uint32_t w = 0u; w < 32u; ++w) {
                const uint64_t ws = static_cast<uint64_t>(w) * 4u;
                const uint64_t we = ws + 132u;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    RepairHeader h{ws, we, rseq++, coord++, flags, 0u};
                    compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                    REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
                }
            }
            REQUIRE(rec.seqs.size() == 256u);
            for (uint32_t b = 0u; b < 256u; ++b) {
                REQUIRE(dec.has_source_packet(b));
            }
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) >= 128u);
        }
    }

    // 12b. Backward Column Expansion + Legal Cross-Window X∩Y Collisions + Rank-Bounded
    //      Admission (`P1-1`: E=300, m=100, ma=128) + Astra `m < E` Partial Singleton!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint16_t flags =
            (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : uint16_t{0u};

        // 12b-1: Backward column expansion `[16, 32)` FIRST, then `[8, 24)` then `[0, 16)` —
        //        columns append out-of-order in `prref_col_seq`, yet `on_recover` MUST emit
        //        strictly ascending `0..31`! Also uses legal cross-window X∩Y coords (coord in
        //        `[0..7]` on window `[16, 32)` and coord in `[24..31]` on window `[0, 16)`!).
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 33u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12B0100000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<RepairHeader> hdrs;
            uint32_t rseq = 0u;
            // 9 repairs on [16, 32) using coords 0..7 + 32768 (legally colliding with [0, 8)!)
            for (uint32_t k = 0u; k < 8u; ++k) {
                hdrs.push_back(RepairHeader{16u, 32u, rseq++, k, flags, 0u});
            }
            hdrs.push_back(RepairHeader{16u, 32u, rseq++, kStreamSourceDomainSize, flags, 0u});
            // 14 repairs on [8, 24) using coords 32769..32782
            for (uint32_t k = 0u; k < 14u; ++k) {
                hdrs.push_back(
                    RepairHeader{8u, 24u, rseq++, kStreamSourceDomainSize + 1u + k, flags, 0u});
            }
            // 9 repairs on [0, 16) using coords 24..31 (legally colliding with [24, 32)!) + 32790
            for (uint32_t k = 0u; k < 8u; ++k) {
                hdrs.push_back(RepairHeader{0u, 16u, rseq++, 24u + k, flags, 0u});
            }
            hdrs.push_back(RepairHeader{0u, 16u, rseq++, kStreamSourceDomainSize + 20u, flags, 0u});

            std::vector<uint8_t> rep;
            for (size_t k = 0u; k < hdrs.size(); ++k) {
                compute_oracle_repair(hdrs[k], cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(hdrs[k], rep.data(), wire, dscr)));
            }
            REQUIRE(rec.seqs.size() == 32u);
            for (uint32_t b = 0u; b < 32u; ++b) {
                REQUIRE(rec.seqs[b] == b);  // Strictly ascending causal emission despite backward cols!
            }
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) >= 16u);
        }

        // 12b-2: Rank-bounded admission (`#1134` P1-1): `W=512`, `decoder_max_active_repairs=128`
        //        -> `prref_col_cap = 512`, `prref_row_cap = 128`. Feed `m = 100` staggered repairs
        //        covering `E = 300 > 128` unknowns -> MUST stay in persistent RREF (`hits >= 50`),
        //        then deliver 200 sources so the remaining 100 unknowns solve bit-exact!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 512u;
            cfg.packet_bytes = 19u;
            cfg.parity_field = field;
            cfg.decoder_max_active_repairs = 128u;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12B0200000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 500u;
            std::vector<uint8_t> rep;
            // 34 on [0, 150), 33 on [75, 225), 33 on [150, 300) -> E = 300, m = 100 <= 128!
            for (uint32_t k = 0u; k < 34u; ++k) {
                RepairHeader h{0u, 150u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            for (uint32_t k = 0u; k < 33u; ++k) {
                RepairHeader h{75u, 225u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            for (uint32_t k = 0u; k < 33u; ++k) {
                RepairHeader h{150u, 300u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            REQUIRE(dec.active_equation_count() == 100u);
            REQUIRE(rec.seqs.empty());
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) >= 60u);

            // Supply 200 sources [100..299] -> remaining 100 unknowns [0..99] resolve cleanly!
            // First deliver sources [0..24] and [225..299] (100), plus [100..199] (100) so the
            // remaining 100 unknowns are evenly covered across all 3 windows (34+33+33 = 100).
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            auto is_kept_missing = [](uint64_t s) noexcept {
                return (s >= 25u && s < 59u) || (s >= 100u && s < 133u) || (s >= 190u && s < 223u);
            };
            for (uint64_t s = 0u; s < 300u; ++s) {
                if (!is_kept_missing(s)) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            REQUIRE(rec.seqs.size() == 100u);
            for (uint64_t s = 0u; s < 300u; ++s) {
                REQUIRE(dec.has_source_packet(s));
            }
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 12b-3: Astra `m < E` partial singleton inside persistent RREF (`#1185` P1-4: every
        //        identical-support group has size 1 < width so Stage 3b dense NEVER intercepts!):
        //        E = 5 (`{0,1,2,3,4}`), 4 distinct windows `[2,5)`, `[0,3)`, `[0,2)`, `[1,3)`
        //        (`m = 4 < E = 5`): the 3 staggered rows on `[0,3)` resolve `{0, 1, 2}` immediately
        //        via persistent RREF singletons, leaving `[3, 5)` active, then 1 final repair on
        //        `[3, 5)` recovers `{3, 4}`!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 23u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12B0300000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            RepairHeader h0{2u, 5u, 0u, kStreamSourceDomainSize + 10u, flags, 0u};
            RepairHeader h1{0u, 3u, 1u, kStreamSourceDomainSize + 11u, flags, 0u};
            RepairHeader h2{0u, 2u, 2u, kStreamSourceDomainSize + 12u, flags, 0u};
            RepairHeader h3{1u, 3u, 3u, kStreamSourceDomainSize + 13u, flags, 0u};
            RepairHeader h4{3u, 5u, 4u, kStreamSourceDomainSize + 14u, flags, 0u};
            std::vector<uint8_t> r0, r1, r2, r3, r4;
            compute_oracle_repair(h0, cfg.packet_bytes, field, salt, r0);
            compute_oracle_repair(h1, cfg.packet_bytes, field, salt, r1);
            compute_oracle_repair(h2, cfg.packet_bytes, field, salt, r2);
            compute_oracle_repair(h3, cfg.packet_bytes, field, salt, r3);
            compute_oracle_repair(h4, cfg.packet_bytes, field, salt, r4);

            REQUIRE(is_ok(dec.add_repair_packet(h0, r0.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h1, r1.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h2, r2.data(), wire, dscr)));
            REQUIRE(rec.seqs.empty());
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 1u);
            REQUIRE(is_ok(dec.add_repair_packet(h3, r3.data(), wire, dscr)));
            // {0, 1, 2} MUST emit mid-burst via persistent RREF even though m = 4 < E = 5!
            REQUIRE(rec.seqs.size() == 3u);
            REQUIRE(rec.seqs[0] == 0u && rec.seqs[1] == 1u && rec.seqs[2] == 2u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 2u);
            REQUIRE(dec.active_equation_count() == 1u);
            REQUIRE(is_ok(dec.add_repair_packet(h4, r4.data(), wire, dscr)));
            REQUIRE(rec.seqs.size() == 5u);
            REQUIRE(rec.seqs[3] == 3u && rec.seqs[4] == 4u);
            REQUIRE(dec.active_equation_count() == 0u);
        }
    }

    // 12c. Transactional Rollbacks, Corrupted Dependent Row Mid-Batch, Odd-S Bad Padding,
    //      Step `1b` Same-Coord XOR Invalidation, and Pre-Write Tight-Scratch Preflight (`P1-1`)!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint16_t flags =
            (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : uint16_t{0u};

        // 12c-1: Corrupted dependent row mid-batch after committed persistent RREF basis:
        //        MUST reject with InvalidArgument, preserve committed rows untouched, and
        //        recover 100% bit-exact when valid completion repairs arrive!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 41u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12C0100000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Commit 5 independent rows across 3 windows on [0, 12):
            // 2 on [0, 6), 2 on [3, 9), 1 on [6, 12) -> builds persistent RREF basis!
            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 200u;
            std::vector<uint8_t> rep;
            for (uint32_t k = 0u; k < 2u; ++k) {
                RepairHeader h{0u, 6u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            for (uint32_t k = 0u; k < 2u; ++k) {
                RepairHeader h{3u, 9u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            {
                RepairHeader h{6u, 12u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            REQUIRE(dec.active_equation_count() == 5u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);

            // Craft a batch with 8 staggered rows (total 5 + 8 = 13 > E = 12, max 5 rows on any
            // 6-col support so Stage 3b dense NEVER intercepts, `#1185` P1-4!):
            //   3 more on [0, 6) (total 5 < 6), 2 more on [3, 9) (total 4 < 6),
            //   3 more on [6, 12) (total 4 < 6) with the 13th row CORRUPTED!
            std::vector<RepairHeader> bh;
            std::vector<std::vector<uint8_t>> br;
            for (uint32_t k = 0u; k < 3u; ++k) {
                bh.push_back(RepairHeader{0u, 6u, rseq++, coord++, flags, 0u});
            }
            for (uint32_t k = 0u; k < 2u; ++k) {
                bh.push_back(RepairHeader{3u, 9u, rseq++, coord++, flags, 0u});
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                bh.push_back(RepairHeader{6u, 12u, rseq++, coord++, flags, 0u});
            }
            br.resize(bh.size());
            for (size_t k = 0u; k < bh.size(); ++k) {
                compute_oracle_repair(bh[k], cfg.packet_bytes, field, salt, br[k]);
            }
            br.back()[0] ^= 0x5Au;  // Corrupt the linearly dependent 13th staircase row!
            std::vector<const uint8_t*> ptrs(bh.size());
            std::vector<size_t> szs(bh.size(), wire);
            for (size_t k = 0u; k < bh.size(); ++k) {
                ptrs[k] = br[k].data();
            }
            const uint64_t hits_before_bad = detail::stream_decoder_diag_get(kDiagPrrefHits);
            const uint64_t piv_before_bad = dec.stats().stage3_staircase_pivots;
            const uint64_t hold_before_bad = dec.stats().singular_holds;
            REQUIRE(dec.add_repair_batch(bh.data(), ptrs.data(), szs.data(), bh.size(), dscr) ==
                    Status::InvalidArgument);
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 5u);  // Committed basis 100% intact!
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
            REQUIRE(dec.stats().stage3_staircase_pivots == piv_before_bad);  // Side-effect-free!
            REQUIRE(dec.stats().singular_holds == hold_before_bad);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) > hits_before_bad);

            // Now complete cleanly with 7 valid rows: 2 on [0, 6), 2 on [3, 9), 3 on [6, 12)
            // (total 4 on [0,6), 4 on [3,9), 4 on [6,12) = 12 independent rows!).
            for (uint32_t k = 0u; k < 2u; ++k) {
                RepairHeader h{0u, 6u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            for (uint32_t k = 0u; k < 2u; ++k) {
                RepairHeader h{3u, 9u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                RepairHeader h{6u, 12u, rseq++, coord++, flags, 0u};
                compute_oracle_repair(h, cfg.packet_bytes, field, salt, rep);
                REQUIRE(is_ok(dec.add_repair_packet(h, rep.data(), wire, dscr)));
            }
            REQUIRE(rec.seqs.size() == 12u);
            for (uint32_t b = 0u; b < 12u; ++b) {
                REQUIRE(dec.has_source_packet(b));
            }
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
        }

        // 12c-2: Odd-`S` (`S = 1`) bad-padding candidate rejection inside persistent RREF
        //        (`P0-3`: verify_candidates_before_commit rejects before commit or retirement!).
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 1u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12C0200000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // 3-window staircase on [0, 6): 2 on [0, 3), 2 on [2, 5), 2 on [3, 6).
            RepairHeader hs[6] = {
                {0u, 3u, 0u, kStreamSourceDomainSize + 300u, flags, 0u},
                {2u, 5u, 1u, kStreamSourceDomainSize + 301u, flags, 0u},
                {3u, 6u, 2u, kStreamSourceDomainSize + 302u, flags, 0u},
                {0u, 3u, 3u, kStreamSourceDomainSize + 303u, flags, 0u},
                {2u, 5u, 4u, kStreamSourceDomainSize + 304u, flags, 0u},
                {3u, 6u, 5u, kStreamSourceDomainSize + 305u, flags, 0u},
            };
            std::vector<std::vector<uint8_t>> rs(6);
            for (int k = 0; k < 6; ++k) {
                compute_oracle_repair(hs[k], cfg.packet_bytes, field, salt, rs[k]);
            }
            for (int k = 0; k < 5; ++k) {
                REQUIRE(is_ok(dec.add_repair_packet(hs[k], rs[k].data(), wire, dscr)));
            }
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 5u);

            // Corrupt the top plane byte of the completing repair -> non-zero source padding byte!
            std::vector<uint8_t> bad_r5 = rs[5];
            bad_r5[wire - 1u] ^= 0xFFu;
            REQUIRE(dec.add_repair_packet(hs[5], bad_r5.data(), wire, dscr) ==
                    Status::InvalidArgument);
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 5u);

            // Valid retry MUST succeed bit-exact!
            REQUIRE(is_ok(dec.add_repair_packet(hs[5], rs[5].data(), wire, dscr)));
            REQUIRE(rec.seqs.size() == 6u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 12c-3: Step `1b` same-coord XOR invalidation (`#1134` P0-2, `#1185` P1-3):
        //        Keep a bridging committed row `h_bridge` spanning `[0, 6)` alongside `(C, [0, 6))`
        //        and `(C, [0, 2))` so that when Step `1b` rewrites committed `h0` (`in_prref == 1`)
        //        in-place to `(C, [2, 6))`, ALL 6 columns and ALL 3 basis UIDs stay in the SAME
        //        connected component -> ONLY Step `1b`'s `invalidate_prref()` prevents a stale hit!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 29u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12C0300000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            const uint32_t shared_c = kStreamSourceDomainSize + 400u;
            RepairHeader h0{0u, 6u, 0u, shared_c, flags, 0u};
            RepairHeader h_bridge{0u, 6u, 1u, shared_c + 10u, flags, 0u};  // Bridges [0,2) & [2,6)!
            RepairHeader h3{3u, 6u, 2u, shared_c + 2u, flags, 0u};  // Staggered row building live `prref`!
            RepairHeader h2{0u, 2u, 3u, shared_c, flags, 0u};  // Rewrites committed `h0` (`in_prref == 1`) via Step 1b!
            RepairHeader h4{0u, 3u, 4u, shared_c + 3u, flags, 0u};
            RepairHeader h5{2u, 6u, 5u, shared_c + 4u, flags, 0u};
            std::vector<uint8_t> r0, r_bridge, r2, r3, r4, r5;
            compute_oracle_repair(h0, cfg.packet_bytes, field, salt, r0);
            compute_oracle_repair(h_bridge, cfg.packet_bytes, field, salt, r_bridge);
            compute_oracle_repair(h2, cfg.packet_bytes, field, salt, r2);
            compute_oracle_repair(h3, cfg.packet_bytes, field, salt, r3);
            compute_oracle_repair(h4, cfg.packet_bytes, field, salt, r4);
            compute_oracle_repair(h5, cfg.packet_bytes, field, salt, r5);

            REQUIRE(is_ok(dec.add_repair_packet(h0, r0.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h_bridge, r_bridge.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h3, r3.data(), wire, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 0u);
            // Now {h0, h_bridge, h3} are ALL committed in live `prref` across 6 cols (`h0.in_prref == 1`)!
            // Adding `h2 = [0, 2)@shared_c` triggers Step `1b` in-place rewrite of `h0` (`[0,6) -> [2,6)`),
            // while `h_bridge` keeps all 6 cols + all 3 basis UIDs connected -> ONLY Step 1b's
            // `invalidate_prref()` forces rebuild #2 with 0 stale hits!
            REQUIRE(is_ok(dec.add_repair_packet(h2, r2.data(), wire, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 2u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 0u);
            REQUIRE(is_ok(dec.add_repair_packet(h4, r4.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h5, r5.data(), wire, dscr)));
            REQUIRE(rec.seqs.size() == 6u);
            for (uint32_t b = 0u; b < 6u; ++b) {
                REQUIRE(dec.has_source_packet(b));
            }
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 12c-4: Pre-write tight-scratch preflight (`#1134` P1-1, `#1185` P1-2):
        //        (i) `tile_need`-dominated (`W = 64, S = 1408`): sweep ascending scratch sizes so
        //            the completing repair directly hits `post_need` preflight
        //            (`kDiagPrrefPostPreflightReject > 0`) without mutating candidate slots,
        //            stats, or committed rows, then succeeds!
        //        (ii) `verify_need`-dominated (`W = 64, S = 20000`, `0` dependent rows so
        //            `verify_dep_working_row` is not invoked): `verify_need > tile_need` strictly
        //            dominates `post_need` (`max_reject_sz > pass_sz_tile`), hits
        //            `kDiagPrrefPostPreflightReject > 0` with zero stats/state mutation, then succeeds!
        //        (iii) Unmarked outer equations (`W = 16, S = 20000`, `max_m_rref = 80 < m = 85`):
        //            commits 37 rows on `E = 32` (`L=[0,16)` 15 staggered rows + 22 straddling
        //            `L-C` bridges -> `0` Hall, `k2 >= 23 > 16`, all 37 stay committed), then
        //            feeds ONE 64-row batch (`1` completing `L`, `63` staggered on `C=[16,32)`
        //            with row 63 on `[30,32)`). `L` solves first via staggered RREF (`c_lo = 0`),
        //            shrinking all 22 bridges into `C` so `C` enters `run_staircase_rref_persistent`
        //            directly (`E = 16 <= 16`, `m = 22 + 63 = 85 > 80`, `deg1 == 0`, `dense == 0`)
        //            with `[30,32)` guaranteed at `eq_descs[84]` (UNMARKED outside `comp_eqs[0..79]`):
        //            proves `verify_candidates_before_commit` rejects corrupted row 63
        //            (`kDiagVerifyOuterEqReject == 1`, atomic rollback + zero stats mutation) and
        //            verifies all 5 excluded outer rows on valid pass (`Checked == 5`, `deg1 == 0`)!
        size_t pass_sz_tile = 0u;
        {
            // (i) tile_need-dominated direct hit on persistent RREF post_need preflight
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12C0400000000ull ^ static_cast<uint64_t>(field);

            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(dscr_need);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // 3-window staircase on [0, 12): 4 on [0, 6), 4 on [3, 9), 4 on [6, 12).
            std::vector<RepairHeader> hs;
            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 600u;
            for (uint32_t k = 0u; k < 3u; ++k) hs.push_back({0u, 6u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 4u; ++k) hs.push_back({3u, 9u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 4u; ++k) hs.push_back({6u, 12u, rseq++, coord++, flags, 0u});
            hs.push_back({0u, 6u, rseq++, coord++, flags, 0u});

            std::vector<std::vector<uint8_t>> rs(hs.size());
            for (size_t k = 0u; k < hs.size(); ++k) {
                compute_oracle_repair(hs[k], cfg.packet_bytes, field, salt, rs[k]);
            }
            for (size_t k = 0u; k + 1u < hs.size(); ++k) {
                REQUIRE(is_ok(dec.add_repair_packet(hs[k], rs[k].data(), wire, dscr)));
            }
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 11u);

            const uint64_t piv_before = dec.stats().stage3_staircase_pivots;
            const uint64_t holds_before = dec.stats().singular_holds;
            bool solved = false;
            for (size_t sz = 4096u; sz <= dscr_need; sz += 1024u) {
                Workspace tight(sz);
                const Status st =
                    dec.add_repair_packet(hs.back(), rs.back().data(), wire, tight);
                if (st == Status::WorkspaceTooSmall) {
                    REQUIRE(rec.seqs.empty());
                    REQUIRE(dec.active_equation_count() == 11u);
                    REQUIRE(dec.stats().stage3_staircase_pivots == piv_before);
                    REQUIRE(dec.stats().singular_holds == holds_before);
                } else {
                    REQUIRE(is_ok(st));
                    pass_sz_tile = sz;
                    solved = true;
                    break;
                }
            }
            REQUIRE(solved);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefPostPreflightReject) >= 1u);
            REQUIRE(rec.seqs.size() == 12u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        {
            // (ii) verify_need-dominated (`W=64, S=20000`, `verify_need > tile_need`, `0` dep rows)
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 20000u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12C0500000000ull ^ static_cast<uint64_t>(field);

            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(dscr_need);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<RepairHeader> hs;
            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 650u;
            for (uint32_t k = 0u; k < 3u; ++k) hs.push_back({0u, 6u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 4u; ++k) hs.push_back({3u, 9u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 4u; ++k) hs.push_back({6u, 12u, rseq++, coord++, flags, 0u});
            hs.push_back({0u, 6u, rseq++, coord++, flags, 0u});

            std::vector<std::vector<uint8_t>> rs(hs.size());
            for (size_t k = 0u; k < hs.size(); ++k) {
                compute_oracle_repair(hs[k], cfg.packet_bytes, field, salt, rs[k]);
            }
            for (size_t k = 0u; k + 1u < hs.size(); ++k) {
                REQUIRE(is_ok(dec.add_repair_packet(hs[k], rs[k].data(), wire, dscr)));
            }
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 11u);

            const uint64_t piv_before = dec.stats().stage3_staircase_pivots;
            const uint64_t holds_before = dec.stats().singular_holds;
            size_t max_reject_sz = 0u;
            bool solved = false;
            for (size_t sz = 4096u; sz <= dscr_need; sz += 1024u) {
                const uint64_t rej_before =
                    detail::stream_decoder_diag_get(kDiagPrrefPostPreflightReject);
                Workspace tight(sz);
                const Status st =
                    dec.add_repair_packet(hs.back(), rs.back().data(), wire, tight);
                if (st == Status::WorkspaceTooSmall) {
                    REQUIRE(rec.seqs.empty());
                    REQUIRE(dec.active_equation_count() == 11u);
                    REQUIRE(dec.stats().stage3_staircase_pivots == piv_before);
                    REQUIRE(dec.stats().singular_holds == holds_before);
                    if (detail::stream_decoder_diag_get(kDiagPrrefPostPreflightReject) > rej_before) {
                        max_reject_sz = sz;
                    }
                } else {
                    REQUIRE(is_ok(st));
                    solved = true;
                    break;
                }
            }
            REQUIRE(solved);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefPostPreflightReject) >= 1u);
            REQUIRE(max_reject_sz > pass_sz_tile);
            REQUIRE(rec.seqs.size() == 12u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        {
            // (iii) Unmarked outer equations (`W=2048, S=256`, `max_m_rref = 1024 + 64 = 1088 < m = 1093`)
            //       becoming deg-0 inside `verify_candidates_before_commit` strictly from
            //       `run_staircase_rref_persistent` (`deg1 == 0`, `dense == 0`, `#1220` P1-2),
            //       updated for `BUG-05` (`rref_limit = min(ring_cap, 1024) = 1024`)!
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1222u;
            cfg.packet_bytes = 256u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 2u;
            cfg.decoder_max_active_repairs = 2200u;
            cfg.verify_wire_consistency = true;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);

            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(dscr_need);
            struct ZeroRec {
                size_t S = 0u;
                std::vector<uint64_t> seqs;
                static void cb(void* ctx, uint64_t seq, const uint8_t* data, size_t n) noexcept {
                    auto* r = static_cast<ZeroRec*>(ctx);
                    REQUIRE(n == r->S);
                    for (size_t i = 0u; i < n; ++i) {
                        REQUIRE(data[i] == 0u);
                    }
                    r->seqs.push_back(seq);
                }
            } zrec{cfg.packet_bytes, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&ZeroRec::cb, &zrec))));

            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 700u;
            std::vector<uint8_t> zero_rep(wire, 0u);
            // Step 1: Commit 2,051 rows over `E = 1222 > 1024` (`L = [0, 1022)`, `C = [1022, 1222)`):
            //   - `L`: 2 rows each on `[b, b + 512)` for `b = 0..509` + 1 row on `[510, 1022)` =
            //     1,021 rows (width 512 -> at most 2 non-overlapping blocks -> Schur `D_L <= 4`,
            //     rank 1,021 on 1,022 unknowns -> 0 Hall!).
            //   - 1,030 `L-C` bridges `[b, 1200 + b)` for `b = 0..22` (`44..45` rows per support, all
            //     width `1200 > 1024`, max `D_total <= 49` so `E - D_total >= 1173 > 1024` -> 0 Hall,
            //     0 core-peel, 0 Schur; and after `L` solves, every shrunk bridge has width >= 178 > 45
            //     -> 0 Dense Cauchy!).
            std::vector<RepairHeader> pre_h;
            pre_h.reserve(2051u);
            for (uint32_t b = 0u; b < 510u; ++b) {
                pre_h.push_back({b, b + 512u, rseq++, coord++, flags, 0u});
                pre_h.push_back({b, b + 512u, rseq++, coord++, flags, 0u});
            }
            pre_h.push_back({510u, 1022u, rseq++, coord++, flags, 0u});
            for (uint32_t j = 0u; j < 1030u; ++j) {
                const uint32_t b = j % 23u;
                pre_h.push_back({b, 1200u + b, rseq++, coord++, flags, 0u});
            }
            REQUIRE(pre_h.size() == 2051u);
            std::vector<const uint8_t*> pre_p(pre_h.size(), zero_rep.data());
            std::vector<size_t> pre_z(pre_h.size(), wire);
            REQUIRE(is_ok(dec.add_repair_batch(
                pre_h.data(), pre_p.data(), pre_z.data(), static_cast<uint32_t>(pre_h.size()), dscr)));
            REQUIRE(zrec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 2051u);

            // Step 2: ONE 64-row batch: 1 row `[510, 1022)` completes `L = [0, 1022)`
            // (solved via Hall-closed `[0, 1022)` RREF, shrinking all 1,030 bridges into
            // `C = [1022, 1222)`), plus 63 staggered rows on `C` (`E = 200 <= prref_col_cap = 512`,
            // `m = 1030 + 63 = 1093 > max_m_rref = 1088`) with row 63 on `[1220, 1222)` at
            // `eq_descs[1092]` (guaranteed UNMARKED outside `comp_eqs[0..1087]`)!
            std::vector<RepairHeader> bh;
            bh.reserve(64u);
            bh.push_back({510u, 1022u, rseq++, coord++, flags, 0u});  // completes L=[0,1022)
            for (uint32_t k = 0u; k < 20u; ++k) bh.push_back({1022u, 1180u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 20u; ++k) bh.push_back({1060u, 1222u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 22u; ++k) bh.push_back({1100u, 1222u, rseq++, coord++, flags, 0u});
            bh.push_back({1220u, 1222u, rseq++, coord++, flags, 0u});  // eq_descs[1092] (unmarked!)
            REQUIRE(bh.size() == 64u);

            std::vector<const uint8_t*> ptrs(64u, zero_rep.data());
            std::vector<size_t> szs(64u, wire);

            const uint64_t piv_before = dec.stats().stage3_staircase_pivots;
            const uint64_t holds_before = dec.stats().singular_holds;
            detail::stream_decoder_diag_reset();
            std::vector<uint8_t> bad_row63(wire, 0u);
            bad_row63[0] = 0x3Cu;
            ptrs[63] = bad_row63.data();
            REQUIRE(dec.add_repair_batch(bh.data(), ptrs.data(), szs.data(), 64u, dscr) ==
                    Status::InvalidArgument);
            REQUIRE(detail::stream_decoder_diag_get(kDiagVerifyOuterEqChecked) >= 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagVerifyOuterEqReject) == 1u);
            REQUIRE(zrec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 2051u);
            REQUIRE(dec.stats().stage3_deg1_peels == 0u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
            REQUIRE(dec.stats().stage3_staircase_pivots == piv_before);
            REQUIRE(dec.stats().singular_holds == holds_before);

            // Restore valid `eq_descs[1092]` and prove all 5 excluded outer rows (`1088..1092`) pass!
            detail::stream_decoder_diag_reset();
            ptrs[63] = zero_rep.data();
            REQUIRE(is_ok(dec.add_repair_batch(bh.data(), ptrs.data(), szs.data(), 64u, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagVerifyOuterEqChecked) == 5u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagVerifyOuterEqReject) == 0u);
            REQUIRE(zrec.seqs.size() == 1222u);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.stats().stage3_deg1_peels == 0u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
        }
    }

    // 12d. Ephemeral Byte-Planar SIMD RREF (`E = 600 > prref_col_cap`), Wide Multi-Block Schur
    //      SIMD RREF (`E = 1100 > 1024`), 64-Offset External Exact WS/Scratch Sweep, and
    //      7-ISA Differential Parity (`Scalar..Avx512Gfni`)!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint16_t flags =
            (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : uint16_t{0u};

        // 12d-1: Ephemeral Byte-Planar SIMD RREF (`E = 600 > 512`, `m = 602` incl. 2 dependent rows).
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 17u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12D0100000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // 3 windows on [0, 600): W0=[0,300) x 151, W1=[150,450) x 299 (< 300!),
            // W2=[300,600) x 152 (total 602 = 600 + 2 dependent rows, EVERY identical-support
            // group strictly < 300 so Stage 3b dense NEVER intercepts, `#1185` P1-4!).
            // Interleave round-robin so chunk 0 spans all E = 600 > 512 immediately (`0` prref!).
            std::vector<RepairHeader> hs;
            hs.reserve(602u);
            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 1000u;
            uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
            while (c0 < 151u || c1 < 299u || c2 < 152u) {
                if (c0 < 151u) {
                    hs.push_back({0u, 300u, rseq++, coord++, flags, 0u});
                    ++c0;
                }
                if (c1 < 299u) {
                    hs.push_back({150u, 450u, rseq++, coord++, flags, 0u});
                    ++c1;
                }
                if (c2 < 152u) {
                    hs.push_back({300u, 600u, rseq++, coord++, flags, 0u});
                    ++c2;
                }
            }

            std::vector<std::vector<uint8_t>> rs(hs.size());
            std::vector<const uint8_t*> ptrs(hs.size());
            std::vector<size_t> szs(hs.size(), wire);
            for (size_t k = 0u; k < hs.size(); ++k) {
                compute_oracle_repair(hs[k], cfg.packet_bytes, field, salt, rs[k]);
                ptrs[k] = rs[k].data();
            }
            REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), hs.size(), dscr)));
            REQUIRE(rec.seqs.size() == 600u);
            for (uint32_t b = 0u; b < 600u; ++b) {
                REQUIRE(dec.has_source_packet(b));
            }
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
            REQUIRE(dec.stats().stage3_staircase_pivots >= 600u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 0u);
        }

        // 12d-2: Wide Multi-Block Schur SIMD RREF (`E = 1100 > 1024`, byte-planar `S_p`/`T2_p`).
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = 17u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12D0200000000ull ^ static_cast<uint64_t>(field);

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // 3 blocks covering [0, 1100):
            //   W0 = [0, 600)   (500 rows < 600, Private(0) = [0, 500) = 500 cols)
            //   W2 = [500, 1100)(500 rows < 600, Private(1) = [600, 1100) = 500 cols)
            //   W1 = [450, 650) (102 rows < 200, R_2 bridge over k2 = 100 shared cols [500, 600))
            // Every identical-support group is strictly underdetermined until multi-block Schur
            // SIMD RREF solves the k2 = 100 shared bridge [500, 600), after which Stage 3b closes
            // the 3 decoupled blocks [0, 500), [600, 650), and [650, 1100) (`dense_solves == 3`)!
            std::vector<RepairHeader> hs;
            hs.reserve(1102u);
            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 2000u;
            for (uint32_t k = 0u; k < 500u; ++k) hs.push_back({0u, 600u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 500u; ++k) hs.push_back({500u, 1100u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 102u; ++k) hs.push_back({450u, 650u, rseq++, coord++, flags, 0u});

            std::vector<std::vector<uint8_t>> rs(hs.size());
            std::vector<const uint8_t*> ptrs(hs.size());
            std::vector<size_t> szs(hs.size(), wire);
            for (size_t k = 0u; k < hs.size(); ++k) {
                compute_oracle_repair(hs[k], cfg.packet_bytes, field, salt, rs[k]);
                ptrs[k] = rs[k].data();
            }
            // First 1064 rows (500 W0 + 500 W2 + 64 W1): underdetermined wide Schur (k2=100, m2=64),
            // strictly 0 recoveries and 0 dense Cauchy solves!
            REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), 1064u, dscr)));
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
            const uint64_t schur_piv_mid = dec.stats().stage3_staircase_pivots;
            REQUIRE(schur_piv_mid >= 64u);

            // Final 38 rows of W1 complete k2 = 100 Schur RREF (+100 pivots) -> unlocks 3 decoupled
            // dense blocks [0, 500), [600, 650), [650, 1100)!
            REQUIRE(is_ok(dec.add_repair_batch(
                hs.data() + 1064u, ptrs.data() + 1064u, szs.data() + 1064u, 38u, dscr)));
            REQUIRE(rec.seqs.size() == 1100u);
            for (uint32_t b = 0u; b < 1100u; ++b) {
                REQUIRE(dec.has_source_packet(b));
            }
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.stats().stage3_staircase_pivots == schur_piv_mid + 100u);
            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 3u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTwoWindowHankelSolves) == 0u);
        }
    }

    // 12d-3: 64-offset external exact workspace AND scratch sweep (offsets 0..63) across
    //        W in {64, 128, 256, 512, 1024} x S in {1, 17, 64, 1408} x {GF16, GF32}.
    {
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            const uint16_t flags =
                (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : uint16_t{0u};
            for (uint32_t W : {64u, 128u, 256u, 512u, 1024u}) {
                for (size_t S : {size_t{1u}, size_t{17u}, size_t{64u}, size_t{1408u}}) {
                    StreamConfig cfg{};
                    cfg.window_size = W;
                    cfg.packet_bytes = S;
                    cfg.parity_field = field;
                    const size_t ws_need = StreamDecoder::required_workspace_bytes(cfg);
                    const size_t scr_need = StreamDecoder::required_scratch_bytes(cfg);
                    REQUIRE(ws_need > 0u && scr_need > 0u);
                    std::vector<uint8_t> ws_buf(ws_need + 64u);
                    std::vector<uint8_t> scr_buf(scr_need + 64u);
                    // 3-window staggered persistent-RREF system on [0, 6) (`dense_solves == 0`,
                    // `pivots > 0`) to exercise unaligned workspace AND scratch across RREF!
                    const RepairHeader rh[6] = {
                        {0u, 4u, 0u, kStreamSourceDomainSize + 10u, flags, 0u},
                        {0u, 4u, 1u, kStreamSourceDomainSize + 11u, flags, 0u},
                        {2u, 6u, 2u, kStreamSourceDomainSize + 12u, flags, 0u},
                        {2u, 6u, 3u, kStreamSourceDomainSize + 13u, flags, 0u},
                        {1u, 5u, 4u, kStreamSourceDomainSize + 14u, flags, 0u},
                        {1u, 5u, 5u, kStreamSourceDomainSize + 15u, flags, 0u},
                    };
                    std::vector<uint8_t> rr[6];
                    if (W == 64u || W == 256u) {
                        for (uint32_t k = 0u; k < 6u; ++k) {
                            compute_oracle_repair(rh[k], S, field, 0x12D300ull, rr[k]);
                        }
                    }
                    for (size_t off = 0u; off < 64u; ++off) {
                        Workspace ws = Workspace::from_external(ws_buf.data() + off, ws_need);
                        StreamDecoder dec;
                        REQUIRE(is_ok(dec.reset(cfg, ws)));
                        if (W == 64u || W == 256u) {
                            Workspace scr =
                                Workspace::from_external(scr_buf.data() + off, scr_need);
                            for (uint32_t k = 0u; k < 6u; ++k) {
                                REQUIRE(is_ok(dec.add_repair_packet(
                                    rh[k], rr[k].data(), rr[k].size(), scr)));
                            }
                            for (uint64_t b = 0u; b < 6u; ++b) {
                                REQUIRE(dec.has_source_packet(b));
                            }
                            REQUIRE(dec.stats().stage3_dense_cauchy_solves == 0u);
                            REQUIRE(dec.stats().stage3_staircase_pivots > 0u);
                            REQUIRE(ws.heap_allocations() == 0u && scr.heap_allocations() == 0u);
                        }
                    }
                    // Verify undersized workspace by 128 B fails preflight cleanly!
                    if (ws_need > 128u) {
                        Workspace ws_small = Workspace::from_external(ws_buf.data(), ws_need - 128u);
                        StreamDecoder dec;
                        REQUIRE(dec.reset(cfg, ws_small) == Status::WorkspaceTooSmall);
                    }
                }
            }
        }
    }

    // 12d-4: 7-ISA Differential Parity (`Scalar`, `Ssse3`, `Avx128`, `Avx2`, `Avx2Gfni`,
    //        `Avx512`, `Avx512Gfni`) across non-64-aligned persistent RREF (`E = 77`, testing
    //        `align_w in {1, 16, 32, 64}` + SWAR tail) AND ephemeral SIMD RREF (`E = 530`)!
    {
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
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            const uint16_t flags =
                (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : uint16_t{0u};
            const uint64_t salt = 0xB2B12D0400000000ull ^ static_cast<uint64_t>(field);

            // Persistent RREF `E = 77` (odd non-64-multiple!), `S = 19`.
            StreamConfig cfg{};
            cfg.window_size = 128u;
            cfg.packet_bytes = 19u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            std::vector<RepairHeader> hs;
            uint32_t rseq = 0u;
            uint32_t coord = kStreamSourceDomainSize + 3000u;
            for (uint32_t k = 0u; k < 20u; ++k) hs.push_back({0u, 38u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 37u; ++k) hs.push_back({19u, 58u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 20u; ++k) hs.push_back({38u, 77u, rseq++, coord++, flags, 0u});
            std::vector<std::vector<uint8_t>> rs(hs.size());
            for (size_t k = 0u; k < hs.size(); ++k) {
                compute_oracle_repair(hs[k], cfg.packet_bytes, field, salt, rs[k]);
            }

            // Ephemeral RREF `E = 530` (> 512, non-64-multiple!), `S = 17`.
            StreamConfig ecfg{};
            ecfg.window_size = 1024u;
            ecfg.packet_bytes = 17u;
            ecfg.parity_field = field;
            const size_t ewire = stream_repair_wire_bytes(ecfg.packet_bytes, field);
            std::vector<RepairHeader> ehs;
            rseq = 0u;
            coord = kStreamSourceDomainSize + 4000u;
            for (uint32_t k = 0u; k < 133u; ++k) ehs.push_back({0u, 265u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 264u; ++k) ehs.push_back({132u, 398u, rseq++, coord++, flags, 0u});
            for (uint32_t k = 0u; k < 133u; ++k) ehs.push_back({265u, 530u, rseq++, coord++, flags, 0u});
            std::vector<std::vector<uint8_t>> ers(ehs.size());
            std::vector<const uint8_t*> eptrs(ehs.size());
            std::vector<size_t> eszs(ehs.size(), ewire);
            for (size_t k = 0u; k < ehs.size(); ++k) {
                compute_oracle_repair(ehs[k], ecfg.packet_bytes, field, salt, ers[k]);
                eptrs[k] = ers[k].data();
            }

            for (IsaLevel isa : all_isas) {
                if (!isa_supported(isa)) {
                    continue;
                }
                ScopedIsaOverride isa_guard(isa);
                REQUIRE(isa_guard.applied());
                REQUIRE(active_isa() == isa);
                {
                    Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                    Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                    RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                    StreamDecoder dec;
                    REQUIRE(is_ok(dec.reset(
                        cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                    for (size_t k = 0u; k < hs.size(); ++k) {
                        REQUIRE(is_ok(dec.add_repair_packet(hs[k], rs[k].data(), wire, dscr)));
                    }
                    REQUIRE(rec.seqs.size() == 77u);
                    REQUIRE(dec.active_equation_count() == 0u);
                }
                {
                    Workspace dws(StreamDecoder::required_workspace_bytes(ecfg));
                    Workspace dscr(StreamDecoder::required_scratch_bytes(ecfg));
                    RecoveryRecorder rec{salt, ecfg.packet_bytes, {}, {}};
                    StreamDecoder dec;
                    REQUIRE(is_ok(dec.reset(
                        ecfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                    REQUIRE(is_ok(dec.add_repair_batch(
                        ehs.data(), eptrs.data(), eszs.data(), ehs.size(), dscr)));
                    REQUIRE(rec.seqs.size() == 530u);
                    REQUIRE(dec.active_equation_count() == 0u);
                }
            }
        }
    }

    // 12e. Whitebox Verification of `R2-U6(b)`, `R2-U6(c)`, and `R2-U6(d)`!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        // 12e-1 (`R2-U6(b)`): `s1_planes` chunk exit hits `chunk_cache` (`kDiagS1CacheHits >= 1`)
        //        on BOTH live chunks AND expired chunks (`base < min_retained_seq`, `#1134` P1-4),
        //        PLUS reverse-order rebuild when `new_s1_count > chunk_cache_slots`!
        {
            // (i) Expired `s1_planes` chunk exit: `W=256`, `decoder_history_windows=1` (`ring_cap=256`,
            //     `g_max=64`). Feed `[0..255]` intact + repair 0 (`gamma_0`, populates `s1_planes` &
            //     `chunk_cache` for `[0,64), [64,128), [128,192), [192,256)`). Now advance horizon
            //     by 64 packets to `seq = 319` (`min_retained_seq = 64` -> chunk `[0, 64)` is EXPIRED
            //     in ring buffer, retained in exact full-mask `chunk_cache`!) dropping `seq = 318`,
            //     and ingest repair 1 in SAME `gamma_0` over `[64, 320)` (`rem=1, add=0 < new=3` ->
            //     incremental diff!) -> MUST cancel expired `[0,64)` out of `s1_planes` via
            //     read-only `chunk_cache` hit (`kDiagS1CacheHits >= 1`) and recover `seq = 318`!
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 256u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            cfg.verify_wire_consistency = true;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12E0100000000ull ^ static_cast<uint64_t>(field);

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> rbuf(wire);
            RepairHeader h{};
            for (uint64_t s = 0u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));  // rseq 0 (gamma_0, slot_q 0)
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));

            for (uint64_t s = 256u; s < 320u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s != 318u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            REQUIRE(!dec.has_source_packet(0u));  // Chunk [0, 64) is expired from ring!
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));  // rseq 1 (same gamma_0!)
            const uint64_t exp_hits_before =
                detail::stream_decoder_diag_get(kDiagS1ExpiredCacheHits);
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            // Strictly distinguishes Pass 1 expired-chunk cache removal from rebuild hits (`#1185` P1-6)!
            REQUIRE(detail::stream_decoder_diag_get(kDiagS1ExpiredCacheHits) ==
                    exp_hits_before + 1u);
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 318u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        {
            // (ii) Reverse-order `s1_planes` rebuild under real LRU eviction pressure (`#1185` P1-6):
            //      `W=384, max_chunk_size=32, packet_bytes=20000` -> `chunk_cache_slots = 8`,
            //      `half_cache = 4`.
            //      1. Repair 0 over `[0, 128)` populates all 4 intact chunks (`96, 64, 32, 0`) in
            //         reverse order -> `[96, 128)` oldest (tick 1), `[0, 32)` MRU (tick 4)!
            //      2. Repair 1 over `[0, 352)` adds 7 damaged 32-pkt chunks `[128..352)` into the
            //         8-slot cache -> evicts the 3 oldest `s1` chunks (`96, 64, 32`), keeping ONLY
            //         `[0, 32)` alive (under forward order `[0, 32)` would be tick 1 and evicted first!).
            //      3. Repair 2 slides window to `[32, 416)` with intact `[352, 416)` (`rem=1, add=2 < new=5`
            //         incremental diff, 0 damaged evictions) -> exiting `[0, 32)` hits `chunk_cache`
            //         (`kDiagS1CacheHits` delta == 1)!
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 384u;
            cfg.max_chunk_size = 32u;
            cfg.packet_bytes = 20000u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12E0200000000ull ^ static_cast<uint64_t>(field);

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> rbuf(wire);
            RepairHeader h{};
            for (uint64_t s = 0u; s < 128u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));  // rseq 0 -> reverse rebuild 4 chunks
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));

            for (uint64_t s = 128u; s < 352u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                // Drop 1 packet in each of the 7 chunks [128..352) -> forces 3 LRU evictions!
                if ((s & 31u) != 1u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));  // rseq 1 -> 7 damaged chunks evict 96,64,32
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));

            for (uint64_t s = 352u; s < 416u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            const uint64_t s1_hits_before = detail::stream_decoder_diag_get(kDiagS1CacheHits);
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));  // rseq 2 -> [0,32) exits s1_planes!
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagS1CacheHits) == s1_hits_before + 1u);
        }

        // 12e-2 (`R2-U6(c)`): In-place IFFT4 leaf promotion on damaged -> intact transition
        //        promotion across BOTH `g_max = 64` (`W=256`, `delta=2`) AND `g_max = 32` (`W=128`,
        //        `delta=2`), verifying MULTIPLE sibling lanes in `gamma_1` (`rseq = 16, 17, 18`)!
        for (uint32_t W_u6c : {256u, 128u}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = W_u6c;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;  // Lane 2 is all-known post-recovery & tests Stage 1 leaf promotion!
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt =
                0xB2B12E0300000000ull ^ (uint64_t{W_u6c} << 8u) ^ static_cast<uint64_t>(field);

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> rbuf(wire);
            RepairHeader h{};
            const uint64_t d0 = W_u6c - 6u;
            const uint64_t d1 = W_u6c - 5u;
            const uint64_t d2 = W_u6c - 4u;
            for (uint64_t s = 0u; s < W_u6c; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s != 10u && s != 11u && s != d0 && s != d1 && s != d2) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            // Repair 0 (gamma_0, slot_q 0): warms intact leaves in damaged [0, g_max) (delta = 2).
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            // Deliver {10, 11} -> promotes [0, g_max) to 100% intact (leaves {d0, d1, d2} dropped)!
            for (uint64_t s : {uint64_t{10u}, uint64_t{11u}}) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            // Advance encoder to rseq = 16 (new coset gamma_1) and ingest 3 sibling lanes (16, 17, 18)!
            while (enc.next_repair_seq() < 16u) {
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
            }
            detail::stream_decoder_diag_reset();
            for (int lane = 0; lane < 3; ++lane) {
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            }
            if (W_u6c >= 256u) {
                // Lane 0 transforms healed leaf 0 (`[0..16)`); lane 1 recovers {d0, d1, d2} healing
                // leaf 15 (`[240..256)`), which lane 2 transforms into Stage 1 (`trans == 2`) while
                // all previously intact leaves hit in-place IFFT4 (`hits >= 13`)!
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 13u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 2u);
            }
            REQUIRE(rec.seqs.size() == 3u);
            REQUIRE(dec.has_source_packet(d0) && dec.has_source_packet(d1) &&
                    dec.has_source_packet(d2));
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 12e-3 (`R2-U6(d)`): Pre-populated `chunk_cache` STILL hits at `slot_q == 15`, AND a
        //        2-repair batch (`same_coset_hint == 2`) at `slot_q in {14, 15}` DOES populate!
        {
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xB2B12E0400000000ull ^ static_cast<uint64_t>(field);

            // (i) Pre-populate at slot_q=0 -> hit at slot_q=15!
            {
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> rbuf(wire);
                RepairHeader h{};
                for (uint64_t s = 0u; s < 256u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    if (s != 17u && s != 18u) {
                        REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                    }
                }
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));  // slot_q 0 -> populates!
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
                REQUIRE(dec.stats().stage2_chunk_cancellations == 1u);
                while (enc.next_repair_seq() < 15u) {
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                }
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));  // slot_q 15 -> cache hit!
                const uint64_t s2_before = dec.stats().stage2_chunk_cancellations;
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
                REQUIRE(dec.stats().stage2_chunk_cancellations == s2_before + 1u);
                REQUIRE(rec.seqs.size() == 2u);
            }

            // (ii) Cold chunk + 2-repair batch at slot_q={14, 15} (`same_coset_hint == 2`) populates!
            {
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> rbuf(wire);
                RepairHeader h{};
                for (uint64_t s = 0u; s < 256u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    if (s != 17u && s != 18u) {
                        REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                    }
                }
                while (enc.next_repair_seq() < 14u) {
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                }
                // Submit `slot_q == 15` FIRST and `slot_q == 14` SECOND to isolate `same_coset_hint >= 2`!
                RepairHeader h14{}, h15{};
                std::vector<uint8_t> br14(wire), br15(wire);
                REQUIRE(is_ok(enc.emit_repair(br14.data(), &h14, escr)));  // slot_q 14
                REQUIRE(is_ok(enc.emit_repair(br15.data(), &h15, escr)));  // slot_q 15
                RepairHeader bh[2] = {h15, h14};
                const uint8_t* ptrs[2] = {br15.data(), br14.data()};
                const size_t szs[2] = {wire, wire};
                REQUIRE(is_ok(dec.add_repair_batch(bh, ptrs, szs, 2u, dscr)));
                REQUIRE(dec.stats().stage2_chunk_cancellations == 2u);
                REQUIRE(rec.seqs.size() == 2u);
            }
        }

        // 12e-4 (`W2` `#1164`, `#1185` P1-5): Dirty `0xCC`-poisoned external workspace `reset()` purity!
        //        Drops 5 packets `{5,6,7,8,9}` (`delta = 5 > max_exact_patch = 4`!) inside `[0, 64)`
        //        so Stage 1 CANNOT bypass via the `16 x delta` patch (`kDiagDtildeIntactSubsetHits == 0`)
        //        and MUST execute full-stride `memcpy` + `can_super_row` across all 5 Stage-3-recovered
        //        slots on `l_bytes < plane_stride` (e.g. odd S=17 and GF32 S=1408)!
        for (size_t S : {size_t{1u}, size_t{17u}, size_t{1408u}}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = S;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(S, field);
            const uint64_t salt =
                0xB2B12E0500000000ull ^ (uint64_t{S} << 8u) ^ static_cast<uint64_t>(field);
            const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            std::vector<uint8_t> poison_ws(dws_need + 64u, 0xCCu);
            std::vector<uint8_t> poison_scr(dscr_need + 64u, 0xA5u);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws = Workspace::from_external(poison_ws.data() + 19u, dws_need);
            Workspace dscr = Workspace::from_external(poison_scr.data() + 37u, dscr_need);
            RecoveryRecorder rec{salt, S, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(S);
            std::vector<uint8_t> rbuf(wire);
            RepairHeader h{};
            // Drop {5, 6, 7, 8, 9} (delta = 5 > 4) inside [0, 64) -> Stage 3 recovers all 5!
            for (uint64_t s = 0u; s < 128u; ++s) {
                fill_packet(s, salt, pkt.data(), S);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s < 5u || s > 9u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            for (int k = 0; k < 5; ++k) {
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            }
            REQUIRE(rec.seqs.size() == 5u);
            // Now advance to [0, 256) with drop {250}, forcing Stage 1 `s1_planes` + `can_super_row`
            // full-stride reads of Stage-3-recovered slots {5..9} on the `0xCC`-poisoned arena!
            for (uint64_t s = 128u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), S);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s != 250u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            const uint64_t s1_before = dec.stats().stage1_chunk_cancellations;
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            REQUIRE(dec.stats().stage1_chunk_cancellations > s1_before);
            // `#1220` P1-5: Directly verify `[l_bytes, plane_stride)` stride tails of ALL promoted
            // slots (incl. Stage-3-recovered `{5..9}`) were zeroed by `mark_slot_known()` on the
            // `0xCC`-poisoned arena (deleting `mark_slot_known`'s tail memset immediately fails!).
            REQUIRE(detail::stream_decoder_diag_get(kDiagSuperRowTailNonZero) == 0u);
            if (S == 1u || S == 17u || (field == StreamParityField::GF32 && S == 1408u)) {
                REQUIRE(detail::stream_decoder_diag_get(kDiagSuperRowTailChecked) >= 16u);
            }
            REQUIRE(rec.seqs.size() == 6u && rec.seqs[5] == 250u);
            REQUIRE(dec.active_equation_count() == 0u);
            // Re-poison & re-reset on same external buffer to verify repeated reset cleanliness!
            std::fill(poison_ws.begin(), poison_ws.end(), uint8_t{0xDDu});
            dws = Workspace::from_external(poison_ws.data() + 19u, dws_need);
            REQUIRE(is_ok(dec.reset(cfg, dws)));
            REQUIRE(dec.pending_recovered_count() == 0u);
            REQUIRE(!dec.has_source_packet(0u));
        }
    }

    std::printf("  -> PASS (Wave B-2B Persistent SIMD RREF E=16..512 + backward/rank-bounded/partial + rollbacks + E=600/1100 + 64-offset + 7-ISA + R2-U6(b,c,d) + W2 poison-reset verified!)\n");
}

// ----------------------------------------------------------------------------
// Test 13: Wave C-2 Phase 3B — Mode 2 Real-App PGO (`[M2-PGO-1]`, `[M2-PGO-2]`,
//          `3A` Reset Warmup, `[M2-PGO-4]`, & All 12 Mandatory `#1315` Safeguards)
// ----------------------------------------------------------------------------
void test_wave_c2_m2_pgo_1_2_4() {
    std::printf("[Test 13] Wave C-2 Phase 3B [M2-PGO-1/2/4] & All 12 #1315 Safeguards...\n");

    auto synth_repair = [](uint64_t ws,
                           uint64_t we,
                           uint32_t coord,
                           StreamParityField field,
                           size_t S,
                           uint64_t salt,
                           std::vector<uint8_t>& out_wire,
                           RepairHeader& out_hdr) {
        out_hdr = RepairHeader{
            ws, we, 0u, coord, stream_parity_field_flags(field), 0u};
        compute_oracle_repair(out_hdr, S, field, salt, out_wire);
    };

    // ------------------------------------------------------------------------
    // 13a. [M2-PGO-1] Safeguard 1.1: Batched-vs-Split Pre-Eviction Retirement
    //      Equivalence (Astra-6.2 `#1315` exact witness: `[0,16)@32768` +
    //      batch `([0,8)@32768, [256,257))` MUST retain rewritten `[8,16)` and
    //      recover `pkt 15` identically to split `add_repair_packet` calls!).
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 17u;
        cfg.parity_field = field;
        cfg.decoder_history_windows = 1u;  // ring_cap = 256
        const uint64_t salt = 0xC213A00100000000ull ^ static_cast<uint64_t>(field);
        const uint32_t c_same =
            (field == StreamParityField::GF32) ? (kStreamGf32AnchorBit | 0u) : 32768u;
        const uint32_t c_ev =
            (field == StreamParityField::GF32) ? (kStreamGf32AnchorBit | 16u) : 32784u;

        std::vector<uint8_t> w_e0, w_r1, w_r2;
        RepairHeader h_e0{}, h_r1{}, h_r2{};
        synth_repair(0u, 16u, c_same, field, cfg.packet_bytes, salt, w_e0, h_e0);
        synth_repair(0u, 8u, c_same, field, cfg.packet_bytes, salt, w_r1, h_r1);
        synth_repair(256u, 257u, c_ev, field, cfg.packet_bytes, salt, w_r2, h_r2);

        for (int mode = 0; mode < 2; ++mode) {
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Commit E0 = [0, 16) @ c_same.
            REQUIRE(is_ok(dec.add_repair_packet(h_e0, w_e0.data(), w_e0.size(), dscr)));
            REQUIRE(dec.active_equation_count() == 1u);

            if (mode == 0) {
                // Split calls: R1 then R2.
                REQUIRE(is_ok(dec.add_repair_packet(h_r1, w_r1.data(), w_r1.size(), dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h_r2, w_r2.data(), w_r2.size(), dscr)));
            } else {
                // Single batch: {R1, R2} MUST produce identical post-eviction surviving [8, 16)!
                RepairHeader bh[2] = {h_r1, h_r2};
                const uint8_t* bp[2] = {w_r1.data(), w_r2.data()};
                const size_t bs[2] = {w_r1.size(), w_r2.size()};
                REQUIRE(is_ok(dec.add_repair_batch(bh, bp, bs, 2u, dscr)));
            }
            REQUIRE(dec.has_source_packet(256u));
            REQUIRE(dec.active_equation_count() == 1u);  // Rewritten [8, 16) survived eviction!

            // Feed sources 8..14 -> MUST immediately recover pkt 15 bit-exact!
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 8u; s < 15u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(dec.has_source_packet(15u));
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(rec.seqs.size() == 2u);
            REQUIRE(rec.seqs[0] == 256u && rec.seqs[1] == 15u);
        }

        // 13a-2 (`P0-1` regression): Safeguard 1.1 unrestricted committed recheck recovers
        //        1,025 packets `[1025..2049]` (setting `chunk_had_committed_recovery = true`),
        //        then `snapshot_chunk_horizon()` MUST reset it before `begin_ev_tx(ev_tx)` so a
        //        subsequent failed evicting repair rolls back `ev_tx` instead of committing it!
        {
            StreamConfig p0_cfg{};
            p0_cfg.window_size = 4096u;
            p0_cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;  // 1 field element!
            p0_cfg.parity_field = field;
            p0_cfg.decoder_history_windows = 1u;     // ring_cap = 4096
            p0_cfg.decoder_max_active_repairs = 1040u;
            p0_cfg.verify_wire_consistency = true;
            const uint64_t p0_salt = 0xC213A00200000000ull ^ static_cast<uint64_t>(field);
            const uint32_t c_anchor =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

            // Precompute the 2050 1-element packet values & source coords + fast Montgomery-batch
            // repair synthesizer so GF16 & GF32 run in < 2 ms even under TSan/ASan!
            std::vector<uint32_t> vals(2050u, 0u);
            std::vector<uint32_t> y_src(2050u, 0u);
            std::vector<uint8_t> pbuf(p0_cfg.packet_bytes);
            for (uint64_t s = 0u; s < 2050u; ++s) {
                fill_packet(s, p0_salt, pbuf.data(), p0_cfg.packet_bytes);
                if (field == StreamParityField::GF16) {
                    vals[s] = gf16_pack(pbuf[0], pbuf[1]);
                    y_src[s] = stream_source_elem_gf16(s);
                } else {
                    vals[s] = gf32_pack4(pbuf[0], pbuf[1], pbuf[2], pbuf[3]);
                    y_src[s] = stream_source_elem_gf32(s);
                }
            }
            std::vector<uint32_t> diffs(2050u), pref(2050u);
            auto synth_1elem = [&](uint64_t ws,
                                   uint64_t we,
                                   uint32_t coord,
                                   std::vector<uint8_t>& out_w,
                                   RepairHeader& out_h) {
                out_h = RepairHeader{
                    ws, we, 0u, coord, stream_parity_field_flags(field), 0u};
                const size_t n = static_cast<size_t>(we - ws);
                out_w.assign(stream_repair_wire_bytes(p0_cfg.packet_bytes, field), 0u);
                if (field == StreamParityField::GF16) {
                    const uint16_t x_r = omega16(static_cast<uint16_t>(coord));
                    uint16_t acc = 0u;
                    for (size_t idx = 0u; idx < n; ++idx) {
                        const uint16_t d =
                            static_cast<uint16_t>(x_r ^ static_cast<uint16_t>(y_src[ws + idx]));
                        acc ^= gf16_mul(static_cast<uint16_t>(vals[ws + idx]), gf16_inv(d));
                    }
                    out_w[0] = gf16_lo(acc);
                    out_w[1] = gf16_hi(acc);
                } else {
                    const uint32_t x_r = omega32(coord);
                    uint32_t prod = 1u;
                    for (size_t idx = 0u; idx < n; ++idx) {
                        diffs[idx] = x_r ^ y_src[ws + idx];
                        prod = gf32_mul(prod, diffs[idx]);
                        pref[idx] = prod;
                    }
                    uint32_t inv_prod = gf32_inv(prod);
                    uint32_t acc = 0u;
                    for (size_t idx = n; idx-- > 0u;) {
                        const uint32_t prev_p = (idx > 0u) ? pref[idx - 1u] : 1u;
                        const uint32_t inv_d = gf32_mul(inv_prod, prev_p);
                        inv_prod = gf32_mul(inv_prod, diffs[idx]);
                        acc ^= gf32_mul(vals[ws + idx], inv_d);
                    }
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        out_w[b] = gf32_byte(acc, b);
                    }
                }
            };

            Workspace dws(StreamDecoder::required_workspace_bytes(p0_cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(p0_cfg));
            RecoveryRecorder rec{p0_salt, p0_cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                p0_cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Commit E0 = [0, 2050) @ c_anchor + 1024 committed rows on [1025, 2050):
            //   - E = 2050 > rref_limit (1024), D_total = 1025 -> E - D = 1025 > 1024 (Schur blocked!).
            //   - Tentative R1 = [0, 1025) @ c_anchor has diff_len == 1025 == prev_len -> Step 1b skips!
            //   - Committed Safeguard 1.1 recheck rewrites E0 -> [1025, 2050) @ c_anchor -> 1025x1025
            //     Dense Cauchy solves ALL [1025..2049], setting `chunk_had_committed_recovery = true`!
            std::vector<uint8_t> rw;
            RepairHeader rh{};
            synth_1elem(0u, 2050u, c_anchor, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            for (uint32_t k = 1u; k <= 1024u; ++k) {
                synth_1elem(1025u, 2050u, c_anchor + k, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            }
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 1025u);

            std::vector<uint8_t> w_p0_r1, w_p0_ev;
            RepairHeader h_p0_r1{}, h_p0_ev{};
            synth_1elem(0u, 1025u, c_anchor, w_p0_r1, h_p0_r1);
            synth_repair(4096u, 4098u, c_anchor + 2048u, field, p0_cfg.packet_bytes, p0_salt,
                         w_p0_ev, h_p0_ev);
            std::vector<uint8_t> w_p0_ev_bad = w_p0_ev;
            w_p0_ev_bad[0] ^= 0xFFu;

            RepairHeader bh[3] = {h_p0_r1, h_p0_ev, h_p0_ev};
            const uint8_t* bp[3] = {w_p0_r1.data(), w_p0_ev.data(), w_p0_ev_bad.data()};
            const size_t bs[3] = {w_p0_r1.size(), w_p0_ev.size(), w_p0_ev_bad.size()};
            REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
            // Non-vacuity: Safeguard 1.1 committed recheck GENUINELY recovered all 1,025 packets!
            REQUIRE(rec.seqs.size() == 1025u);
            // `P0-1`: `snapshot_chunk_horizon()` cleared `chunk_had_committed_recovery`, so the
            // failed evicting pair ROLLED BACK `ev_tx` and preserved committed `R1 = [0, 1025)`!
            REQUIRE(dec.active_equation_count() == 1u);

            for (uint64_t s = 0u; s < 1024u; ++s) {
                fill_packet(s, p0_salt, pbuf.data(), p0_cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pbuf.data(), dscr)));
            }
            REQUIRE(dec.has_source_packet(1024u));
            REQUIRE(rec.seqs.size() == 1026u);
            REQUIRE(dec.active_equation_count() == 0u);
        }
    }

    // ------------------------------------------------------------------------
    // 13b. [M2-PGO-1B] Safeguards 1.2 & 1.3: Certified Retirement Skip
    //      (positive late-join skip, negative wide E>1024, negative Pure-MDS,
    //      and `prref` preservation on non-invalidating retirement).
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        // 13b-1. Positive: Late-join sliding staircase peeled by 1A -> certified skip > 0!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 256u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 2u;  // ring_cap = 512 (default: keeps late-join sliding staircase live!)
            const uint64_t salt = 0xC213B00100000000ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            const size_t wire = enc.repair_wire_bytes();
            std::vector<uint8_t> pkt(cfg.packet_bytes), rbuf(wire);
            RepairHeader h{};

            // True sliding-window late join at seq = 256 (missing [0..255]):
            // encoder window slides [8..264), [16..272), ..., [128..384) while ring_cap=512
            // retains them all -> K = 16 >= 7 staggered unknown prefixes -> 1A peels EVERY row!
            for (uint64_t s = 0u; s < 384u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s >= 256u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                    if ((s & 7u) == 7u) {
                        REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                        REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
                    }
                }
            }
            REQUIRE(detail::stream_decoder_diag_get(kDiagCorePeels) > 0u);
            REQUIRE(dec.active_equation_count() >= 10u);

            // Stream past ring_cap + W (s = 384..780 -> min_retained = 268 > 255), retiring
            // every late-join equation via certified retirement skip (`kDiagCertifiedRetireSkip > 0`)!
            const uint64_t skip_before =
                detail::stream_decoder_diag_get(kDiagCertifiedRetireSkip);
            for (uint64_t s = 384u; s < 780u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                if ((s & 15u) == 15u) {
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                    REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
                }
            }
            REQUIRE(detail::stream_decoder_diag_get(kDiagCertifiedRetireSkip) > skip_before);
            REQUIRE(dec.active_equation_count() == 0u);

            // Verify decoder still recovers a subsequent 8-packet burst cleanly!
            for (uint64_t s = 780u; s < 800u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s < 790u || s >= 798u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            for (int k = 0; k < 8; ++k) {
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            }
            REQUIRE(rec.seqs.size() == 8u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 13b-2. Negative Control: Wide unresolved E = 1026 (> rref_limit) MUST NOT certify skip!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = 8u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 2048
            const uint64_t salt = 0xC213B00200000000ull ^ static_cast<uint64_t>(field);
            const uint32_t c_base =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            // 2 rows on [0, 1025) + 2 rows on [1, 1026): cut = 1 < b = 2 on both ends -> 0 peels,
            // unresolved wide E = 1026 > 1024 -> stage3_retire_cert MUST stay false!
            std::vector<uint8_t> rw;
            RepairHeader rh{};
            for (uint32_t k = 0u; k < 2u; ++k) {
                synth_repair(0u, 1025u, c_base + k, field, cfg.packet_bytes, salt, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
                synth_repair(1u, 1026u, c_base + 16u + k, field, cfg.packet_bytes, salt, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            }
            detail::stream_decoder_diag_reset();
            std::vector<uint8_t> p2048(cfg.packet_bytes, 0x55u);
            REQUIRE(is_ok(dec.add_source_packet(2048u, p2048.data(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCertifiedRetireSkip) == 0u);
        }

        // 13b-3. Negative Control: Pure-MDS bypass MUST keep stage3_retire_cert == false!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 32u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            const uint64_t salt = 0xC213B00300000000ull ^ static_cast<uint64_t>(field);
            const uint32_t c_base =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            std::vector<uint8_t> rw;
            RepairHeader rh{};
            for (uint32_t k = 0u; k < 2u; ++k) {
                synth_repair(0u, 16u, c_base + k, field, cfg.packet_bytes, salt, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            }
            REQUIRE(detail::stream_decoder_diag_get(kDiagPureMdsBypasses) >= 2u);
            detail::stream_decoder_diag_reset();
            std::vector<uint8_t> p256(cfg.packet_bytes, 0x33u);
            REQUIRE(is_ok(dec.add_source_packet(256u, p256.data(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCertifiedRetireSkip) == 0u);
        }

        // 13b-4. Safeguard 1.3: `prref` preserved across pre-eviction drain (hits `prref` in O(1),
        //        0 rebuilds!) on `[1, 3) + [1, 4)` when `add_source_packet(260)` arrives!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 16u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            const uint64_t salt = 0xC213B00400000000ull ^ static_cast<uint64_t>(field);
            const uint32_t c_base =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            std::vector<uint8_t> rw0, rw1;
            RepairHeader rh0{}, rh1{};
            synth_repair(1u, 3u, c_base + 0u, field, cfg.packet_bytes, salt, rw0, rh0);
            synth_repair(1u, 4u, c_base + 1u, field, cfg.packet_bytes, salt, rw1, rh1);
            REQUIRE(is_ok(dec.add_repair_packet(rh0, rw0.data(), rw0.size(), dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(rh1, rw1.data(), rw1.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);

            detail::stream_decoder_diag_reset();
            std::vector<uint8_t> p260(cfg.packet_bytes, 0x77u);
            const uint64_t piv_before = dec.stats().stage3_staircase_pivots;
            REQUIRE(is_ok(dec.add_source_packet(260u, p260.data(), dscr)));
            REQUIRE(dec.stats().stage3_staircase_pivots > piv_before);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 0u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 13b-5 (`P1-2` regression): Batched pre-drain when `stage3_quiescent && stage3_retire_cert &&
        //        prref_valid` MUST pass `retiring_min > 0` so the retiring `prref` component is
        //        visited (hitting `prref` in O(1), 0 rebuilds) instead of skipped!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 16u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            const uint64_t salt = 0xC213B00500000000ull ^ static_cast<uint64_t>(field);
            const uint32_t c_base =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Build live `prref` on committed component `[1, 3) + [1, 4)` (`stage3_quiescent == true`,
            // `stage3_retire_cert == true`, `prref_valid == true`).
            std::vector<uint8_t> rw0, rw1, rw_disj, rw_ev;
            RepairHeader rh0{}, rh1{}, rh_disj{}, rh_ev{};
            synth_repair(1u, 3u, c_base + 0u, field, cfg.packet_bytes, salt, rw0, rh0);
            synth_repair(1u, 4u, c_base + 1u, field, cfg.packet_bytes, salt, rw1, rh1);
            REQUIRE(is_ok(dec.add_repair_packet(rh0, rw0.data(), rw0.size(), dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(rh1, rw1.data(), rw1.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);

            // Batch `{R_disj = [100, 104), R_ev = [260, 261)}`: `R_disj` is tentative in a disjoint
            // component; `R_ev` retires `[1, 4)` -> pre-drain MUST visit `[1, 4)` (`kDiagPrrefHits == 1`)!
            synth_repair(100u, 104u, c_base + 2u, field, cfg.packet_bytes, salt, rw_disj, rh_disj);
            synth_repair(260u, 261u, c_base + 3u, field, cfg.packet_bytes, salt, rw_ev, rh_ev);
            RepairHeader bh[2] = {rh_disj, rh_ev};
            const uint8_t* bp[2] = {rw_disj.data(), rw_ev.data()};
            const size_t bs[2] = {rw_disj.size(), rw_ev.size()};
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(bh, bp, bs, 2u, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 0u);
            REQUIRE(dec.has_source_packet(260u));
            REQUIRE(dec.active_equation_count() == 1u);
        }
    }

    // ------------------------------------------------------------------------
    // 13c. [M2-PGO-1A] Exact Cauchy Core Peeling: Rule 1 + Bridge Split,
    //      Rule 2 strict `cut == b` fallthrough vs `cut == b + 1` peel,
    //      duplicate `x_elem` rejection in `B`, and `in_prref` invalidation!
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint32_t c_base =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        // 13c-1. Rule 1 interior >= 2 private-col peel + bridge peel splitting 2 disjoint cores!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 37u;
            cfg.parity_field = field;
            const uint64_t salt = 0xC213C00100000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Single connected component on [0, 34) with K >= 7 elementary segments:
            //   - Solvable left 2-window core on [0, 6): 3 on [0, 4) + 3 on [2, 6)
            //   - Dead bridge row on [4, 22) (interior private [6, 20) width 14 >= 2!)
            //   - Dead outer rows on [10, 15), [12, 18), [28, 34) (ensuring K >= 7!)
            //   - Solvable right 2-window core on [20, 26): 3 on [20, 24) + 3 on [22, 26)
            std::vector<RepairHeader> hdrs;
            std::vector<std::vector<uint8_t>> wires;
            uint32_t next_c = c_base;
            auto add_eq = [&](uint64_t ws, uint64_t we) {
                std::vector<uint8_t> w;
                RepairHeader h{};
                synth_repair(ws, we, next_c++, field, cfg.packet_bytes, salt, w, h);
                hdrs.push_back(h);
                wires.push_back(std::move(w));
            };
            add_eq(4u, 22u);
            add_eq(10u, 15u);
            add_eq(12u, 18u);
            add_eq(24u, 34u);
            for (int k = 0; k < 3; ++k) add_eq(0u, 4u);
            for (int k = 0; k < 3; ++k) add_eq(2u, 6u);
            for (int k = 0; k < 3; ++k) add_eq(20u, 24u);
            for (int k = 0; k < 3; ++k) add_eq(22u, 26u);

            std::vector<const uint8_t*> ptrs(hdrs.size());
            std::vector<size_t> szs(hdrs.size());
            for (size_t i = 0u; i < hdrs.size(); ++i) {
                ptrs[i] = wires[i].data();
                szs[i] = wires[i].size();
            }
            REQUIRE(is_ok(dec.add_repair_batch(
                hdrs.data(), ptrs.data(), szs.data(), static_cast<uint32_t>(hdrs.size()), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCorePeels) > 0u);
            REQUIRE(rec.seqs.size() == 12u);
            for (uint64_t s = 0u; s < 6u; ++s) {
                REQUIRE(dec.has_source_packet(s));
            }
            for (uint64_t s = 20u; s < 26u; ++s) {
                REQUIRE(dec.has_source_packet(s));
            }
            // Dead bridge & outer rows stay cleanly alive (4 rows)!
            REQUIRE(dec.active_equation_count() == 4u);
        }

        // 13c-2. Rule 2 boundary: STRICT `cut == b` MUST fall through & solve all 12 packets,
        //        while `cut == b + 1` MUST peel the extreme degree-b block!
        {
            // Subcase A: `cut == b = 3`, K = 7 segments, 12x12 full-rank staggered staircase.
            // Every group has `m_g < span_g` so Dense 3b cannot fire -> MUST solve via RREF!
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 19u;
            cfg.parity_field = field;
            const uint64_t salt = 0xC213C00200000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<RepairHeader> hdrs;
            std::vector<std::vector<uint8_t>> wires;
            uint32_t next_c = c_base + 128u;
            auto add_eq = [&](uint64_t ws, uint64_t we) {
                std::vector<uint8_t> w;
                RepairHeader h{};
                synth_repair(ws, we, next_c++, field, cfg.packet_bytes, salt, w, h);
                hdrs.push_back(h);
                wires.push_back(std::move(w));
            };
            // Endpoints {0, 3, 5, 7, 8, 9, 11, 12} -> K = 7 segments!
            // Leftmost [0, 3): b = 3, cut = 3 == b -> MUST NOT PEEL!
            for (int k = 0; k < 3; ++k) add_eq(0u, 5u);
            for (int k = 0; k < 2; ++k) add_eq(3u, 7u);
            for (int k = 0; k < 2; ++k) add_eq(5u, 9u);
            for (int k = 0; k < 2; ++k) add_eq(7u, 11u);
            for (int k = 0; k < 3; ++k) add_eq(8u, 12u);

            std::vector<const uint8_t*> ptrs(hdrs.size());
            std::vector<size_t> szs(hdrs.size());
            for (size_t i = 0u; i < hdrs.size(); ++i) {
                ptrs[i] = wires[i].data();
                szs[i] = wires[i].size();
            }
            REQUIRE(is_ok(dec.add_repair_batch(
                hdrs.data(), ptrs.data(), szs.data(), static_cast<uint32_t>(hdrs.size()), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCorePeels) == 0u);
            REQUIRE(rec.seqs.size() == 12u);
            REQUIRE(dec.active_equation_count() == 0u);
        }
        {
            // Subcase B: `cut == b + 1 = 4` (b = 3 on [0, 4)) -> MUST PEEL all 3 left rows
            // AND still solve the remaining 9x9 solvable core on [4, 13)!
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 19u;
            cfg.parity_field = field;
            const uint64_t salt = 0xC213C00300000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<RepairHeader> hdrs;
            std::vector<std::vector<uint8_t>> wires;
            uint32_t next_c = c_base + 256u;
            auto add_eq = [&](uint64_t ws, uint64_t we) {
                std::vector<uint8_t> w;
                RepairHeader h{};
                synth_repair(ws, we, next_c++, field, cfg.packet_bytes, salt, w, h);
                hdrs.push_back(h);
                wires.push_back(std::move(w));
            };
            // Leftmost [0, 4): b = 3, cut = 4 == b + 1 -> MUST PEEL!
            // Remaining [4, 13): 9 equations on 9 unknowns (K >= 7 total) -> MUST SOLVE!
            for (int k = 0; k < 3; ++k) add_eq(0u, 6u);
            for (int k = 0; k < 2; ++k) add_eq(4u, 8u);
            for (int k = 0; k < 2; ++k) add_eq(6u, 10u);
            for (int k = 0; k < 2; ++k) add_eq(8u, 12u);
            for (int k = 0; k < 3; ++k) add_eq(9u, 13u);

            std::vector<const uint8_t*> ptrs(hdrs.size());
            std::vector<size_t> szs(hdrs.size());
            for (size_t i = 0u; i < hdrs.size(); ++i) {
                ptrs[i] = wires[i].data();
                szs[i] = wires[i].size();
            }
            REQUIRE(is_ok(dec.add_repair_batch(
                hdrs.data(), ptrs.data(), szs.data(), static_cast<uint32_t>(hdrs.size()), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCorePeels) > 0u);
            REQUIRE(rec.seqs.size() == 9u);
            for (uint64_t s = 4u; s < 13u; ++s) {
                REQUIRE(dec.has_source_packet(s));
            }
            REQUIRE(dec.active_equation_count() == 3u);  // Only the 3 peeled [0, 6) rows remain!
        }

        // 13c-3 (`P1-5` + `a63-3 P1-1`): (A) Committed `E0=[0,10)@c0` + tentative `R1=[0,5)@c0`
        //        now reduces immediately via Step 1b (`E0 ^= R1 -> [5,10)@c0`), peeling ONLY `R1`
        //        (`kDiagCorePeels == 1u`) while keeping `E0 = [5,10)@c0` in the core to recover all
        //        9 packets `{3..11}` immediately, AND (B) peeling an `in_prref` row invalidates
        //        `prref` BEFORE any source packets arrive!
        {
            // Part A: Zero degree-1 columns (`K = 7` segments `{0,3,5,6,7,8,10,12}`):
            //   - Step 1b unconditionally shrinks committed `E0=[0,10)@c0` against tentative
            //     `R1=[0,5)@c0` into `[5,10)@c0` (`a63-3 P1-1`), leaving ONLY `R1` on `[0,3)`
            //     (`kDiagCorePeels == 1u`), while `[5,10)` solves `{5..9}` and cascades to `{3..11}`!
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 17u;
            cfg.parity_field = field;
            const uint64_t salt = 0xC213C00400000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> w0;
            RepairHeader h0{};
            synth_repair(0u, 10u, c_base + 10u, field, cfg.packet_bytes, salt, w0, h0);
            REQUIRE(is_ok(dec.add_repair_packet(h0, w0.data(), w0.size(), dscr)));

            std::vector<RepairHeader> bh;
            std::vector<std::vector<uint8_t>> bw;
            auto push_b = [&](uint64_t ws, uint64_t we, uint32_t coord) {
                std::vector<uint8_t> w;
                RepairHeader h{};
                synth_repair(ws, we, coord, field, cfg.packet_bytes, salt, w, h);
                bh.push_back(h);
                bw.push_back(std::move(w));
            };
            push_b(0u, 5u, c_base + 10u);    // Duplicate x_elem with committed `[0, 10)`!
            push_b(3u, 6u, c_base + 11u);
            push_b(3u, 7u, c_base + 12u);
            push_b(5u, 8u, c_base + 13u);
            push_b(6u, 10u, c_base + 14u);
            push_b(7u, 12u, c_base + 15u);
            push_b(8u, 12u, c_base + 16u);
            push_b(10u, 12u, c_base + 17u);
            push_b(5u, 10u, c_base + 18u);
            push_b(5u, 10u, c_base + 19u);

            std::vector<const uint8_t*> ptrs(bh.size());
            std::vector<size_t> szs(bh.size());
            for (size_t i = 0u; i < bh.size(); ++i) {
                ptrs[i] = bw[i].data();
                szs[i] = bw[i].size();
            }
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(
                bh.data(), ptrs.data(), szs.data(), static_cast<uint32_t>(bh.size()), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCorePeels) == 1u);
            // `E0 - R1 = [5, 10)` solves `{5..9}`, which cascades via `R2, R3` to `{3, 4}` and
            // via `R6, R7, R8` to `{10, 11}` (9 total recoveries; `R1=[0,5)` stays active!).
            REQUIRE(rec.seqs.size() == 9u);
            for (uint64_t s = 3u; s < 12u; ++s) {
                REQUIRE(dec.has_source_packet(s));
            }
            REQUIRE(dec.active_equation_count() == 1u);
        }
        {
            // Part B: Peeling an `in_prref` row invalidates `prref` BEFORE any source packets arrive!
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 17u;
            cfg.parity_field = field;
            const uint64_t salt = 0xC213C00500000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Build `prref` on committed P0=[0, 6) @ c0 and P1=[4, 12) @ c1 (`in_prref = 1`).
            std::vector<uint8_t> w0, w1;
            RepairHeader h0{}, h1{};
            synth_repair(0u, 6u, c_base + 20u, field, cfg.packet_bytes, salt, w0, h0);
            synth_repair(4u, 12u, c_base + 21u, field, cfg.packet_bytes, salt, w1, h1);
            REQUIRE(is_ok(dec.add_repair_packet(h0, w0.data(), w0.size(), dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), w1.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);

            // Add 6 rows on [4, 16) (`K = 9 >= 7`, rightmost `[12, 16)` has `b = 4 == cut = 4` so
            // core `[4, 16)` CANNOT peel!): P0 has private [0, 4) (width 4 >= 2) -> 1A peels ONLY
            // P0 (`in_prref == 1`) & invalidates `prref` -> core solver rebuilds `prref` (`0` hits,
            // `1` rebuild) strictly BEFORE any source packets are fed!
            std::vector<RepairHeader> bh;
            std::vector<std::vector<uint8_t>> bw;
            auto push_b = [&](uint64_t ws, uint64_t we, uint32_t coord) {
                std::vector<uint8_t> w;
                RepairHeader h{};
                synth_repair(ws, we, coord, field, cfg.packet_bytes, salt, w, h);
                bh.push_back(h);
                bw.push_back(std::move(w));
            };
            push_b(4u, 8u, c_base + 22u);
            push_b(5u, 10u, c_base + 23u);
            push_b(6u, 16u, c_base + 24u);
            push_b(7u, 16u, c_base + 25u);
            push_b(8u, 16u, c_base + 26u);
            push_b(9u, 16u, c_base + 27u);
            std::vector<const uint8_t*> ptrs(bh.size());
            std::vector<size_t> szs(bh.size());
            for (size_t i = 0u; i < bh.size(); ++i) {
                ptrs[i] = bw[i].data();
                szs[i] = bw[i].size();
            }
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(
                bh.data(), ptrs.data(), szs.data(), static_cast<uint32_t>(bh.size()), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCorePeels) >= 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefHits) == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagPrrefRebuilds) == 1u);
            REQUIRE(rec.seqs.empty());
        }
    }

    // ------------------------------------------------------------------------
    // 13d. [M2-PGO-2A] Safeguard 2.1: Seed-Agnostic `next_s1_planes` Pacing,
    //      Promotion, Horizon Expiry, Rollback Invalidation, & `W2` Poison-Reset!
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        ScopedDecoderDiag diag_guard;
        StreamConfig enc_cfg{};
        enc_cfg.window_size = 1024u;
        enc_cfg.packet_bytes = 256u;
        enc_cfg.parity_field = field;
        enc_cfg.key_seed = 0x12345678u;

        StreamConfig dec_cfg = enc_cfg;
        dec_cfg.key_seed = 0xDEADBEEFu;  // Intentionally mismatched seed!
        dec_cfg.verify_wire_consistency = true;  // All-known warming repairs exercise strict pacing!

        const uint64_t salt = 0xC213D00100000000ull ^ static_cast<uint64_t>(field);
        const size_t dws_need = StreamDecoder::required_workspace_bytes(dec_cfg);
        const size_t dscr_need = StreamDecoder::required_scratch_bytes(dec_cfg);
        std::vector<uint8_t> poison_ws(dws_need + 64u, 0xCCu);
        std::vector<uint8_t> poison_scr(dscr_need + 64u, 0xA5u);

        Workspace ews(StreamEncoder::required_workspace_bytes(enc_cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(enc_cfg));
        Workspace dws = Workspace::from_external(poison_ws.data() + 19u, dws_need);
        Workspace dscr = Workspace::from_external(poison_scr.data() + 37u, dscr_need);
        RecoveryRecorder rec{salt, enc_cfg.packet_bytes, {}, {}};
        StreamEncoder enc;
        StreamDecoder dec;
        REQUIRE(is_ok(enc.reset(enc_cfg, ews)));
        REQUIRE(is_ok(dec.reset(
            dec_cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        const size_t wire = enc.repair_wire_bytes();
        std::vector<uint8_t> pkt(enc_cfg.packet_bytes), rbuf(wire);
        RepairHeader h{};

        // Feed [0..1024) intact, then emit 3 full cosets (48 1-by-1 UDP repairs) while dropping
        // 1 packet every 16 repairs (recovered immediately on the next repair!).
        for (uint64_t s = 0u; s < 1024u; ++s) {
            fill_packet(s, salt, pkt.data(), enc_cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
        }
        uint64_t next_seq = 1024u;
        uint32_t dropped = 0u;
        for (uint32_t r = 0u; r < 48u; ++r) {
            fill_packet(next_seq, salt, pkt.data(), enc_cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(next_seq, pkt.data())));
            if ((r % 16u) == 0u) {
                ++dropped;  // Drop at coset boundary so recovery verifies exact promoted `next_s1`!
            } else {
                REQUIRE(is_ok(dec.add_source_packet(next_seq, pkt.data(), dscr)));
            }
            ++next_seq;
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
        }
        REQUIRE(rec.seqs.size() == dropped);
        REQUIRE(dec.active_equation_count() == 0u);
        // Self-learned mismatched seed MUST fuse future cosets and promote on next coset!
        REQUIRE(detail::stream_decoder_diag_get(kDiagMultiAnchorFolds) > 0u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagNextS1Promoted) > 0u);

        // 13d-1 (`P1-6`): Horizon expiry invalidates paced `next_s1_planes` for the EXACT
        //        predicted coset `c48 = stream_repair_coord(48)` (`kDiagNextS1Promoted == 0u`)!
        const uint64_t jump_base = next_seq + 3000u;
        for (uint64_t s = jump_base; s < jump_base + 1024u; ++s) {
            fill_packet(s, salt, pkt.data(), enc_cfg.packet_bytes);
            if (s != jump_base + 1023u) {
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
        }
        RepairHeader h_c48{};
        std::vector<uint8_t> w_c48;
        const uint32_t c48 = stream_repair_coord(48u, field, enc_cfg.key_seed);
        synth_repair(jump_base, jump_base + 1024u, c48, field, enc_cfg.packet_bytes, salt,
                     w_c48, h_c48);
        detail::stream_decoder_diag_reset();
        REQUIRE(is_ok(dec.add_repair_packet(h_c48, w_c48.data(), wire, dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagNextS1Promoted) == 0u);
        REQUIRE(dec.has_source_packet(jump_base + 1023u));

        // 13d-2 (`P1-6`): Separate `rollback_ev_tx` invalidation test while ALL paced chunks
        //        remain retained (`min_retained == 0`): probing exact predicted coset `c32`
        //        after evicting rollback MUST NOT promote (`kDiagNextS1Promoted == 0u`)!
        {
            Workspace ews2(StreamEncoder::required_workspace_bytes(enc_cfg));
            Workspace escr2(StreamEncoder::required_scratch_bytes(enc_cfg));
            Workspace dws2(dws_need);
            Workspace dscr2(dscr_need);
            RecoveryRecorder rec2{salt, enc_cfg.packet_bytes, {}, {}};
            StreamEncoder enc2;
            StreamDecoder dec2;
            REQUIRE(is_ok(enc2.reset(enc_cfg, ews2)));
            REQUIRE(is_ok(dec2.reset(
                dec_cfg, dws2, StreamRecoverCallback(&RecoveryRecorder::callback, &rec2))));

            // Warm `[256, 1280)` (feed `[0, 1280)` so `enc2`'s W=1024 window is `[256, 1280)` and
            // all 4 paced chunks `{256, 512, 768, 1024}` satisfy `base >= 256 > 4`!).
            for (uint64_t s = 0u; s < 1280u; ++s) {
                fill_packet(s, salt, pkt.data(), enc_cfg.packet_bytes);
                REQUIRE(is_ok(enc2.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(dec2.add_source_packet(s, pkt.data(), dscr2)));
            }
            detail::stream_decoder_diag_reset();
            for (uint32_t r = 0u; r < 32u; ++r) {
                REQUIRE(is_ok(enc2.emit_repair(rbuf.data(), &h, escr2)));
                REQUIRE(is_ok(dec2.add_repair_packet(h, rbuf.data(), wire, dscr2)));
            }
            REQUIRE(detail::stream_decoder_diag_get(kDiagMultiAnchorFolds) > 0u);

            // Corrupt evicting batch at [2048, 2052) (`ring_cap = 2048 -> new_min = 4 < 256`!)
            // keeps ALL paced chunks `{256, 512, 768, 1024}` retained inside `advance_horizon_tx`,
            // so ONLY `rollback_ev_tx -> invalidate_chunk_caches()` clears `next_s1_planes`!
            RepairHeader h_ev{};
            std::vector<uint8_t> w_ev;
            const uint32_t c_other = stream_repair_coord(80u, field, enc_cfg.key_seed);
            synth_repair(2048u, 2052u, c_other, field, enc_cfg.packet_bytes, salt, w_ev, h_ev);
            std::vector<uint8_t> w_ev_bad = w_ev;
            w_ev_bad[0] ^= 0xFFu;
            RepairHeader bh[2] = {h_ev, h_ev};
            const uint8_t* bp[2] = {w_ev.data(), w_ev_bad.data()};
            const size_t bs[2] = {wire, wire};
            REQUIRE(dec2.add_repair_batch(bh, bp, bs, 2u, dscr2) == Status::InvalidArgument);

            // Probe exact predicted coset `c32` on `[257, 1281)` (`win_len == 1024 <= W`, pkt 1280
            // missing, interior chunks `{512, 768, 1024}` match paced chunks!): `rollback_ev_tx`
            // invalidated `next_s1_planes` -> `kDiagNextS1Promoted == 0u`!
            RepairHeader h_c32{};
            std::vector<uint8_t> w_c32;
            const uint32_t c32 = stream_repair_coord(32u, field, enc_cfg.key_seed);
            synth_repair(257u, 1281u, c32, field, enc_cfg.packet_bytes, salt, w_c32, h_c32);
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec2.add_repair_packet(h_c32, w_c32.data(), wire, dscr2)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagNextS1Promoted) == 0u);
            REQUIRE(dec2.has_source_packet(1280u));
            REQUIRE(rec2.seqs.size() == 1u && rec2.seqs[0] == 1280u);
        }

        // 13d-3 (`P1-3` regression): Tight-scratch optional `next_s1_planes` pacing (`pace_scope`)
        //        MUST unwind `pace_tmp` strictly BEFORE mandatory `cancel_direct_cauchy_into`!
        //        `tight_cap` fits `base + pace_tmp` (`kDiagNextS1Paced == 1u`) AND fits
        //        `base + direct_cauchy(150)`, while `base + pace_tmp + direct_cauchy(150) > tight_cap`!
        {
            StreamConfig p3_cfg{};
            p3_cfg.window_size = 1024u;
            p3_cfg.packet_bytes = 1408u;
            p3_cfg.parity_field = field;
            p3_cfg.decoder_history_windows = 1u;     // ring_cap = 1024
            p3_cfg.decoder_max_active_repairs = 16u;
            p3_cfg.verify_wire_consistency = true;
            const size_t p3_wire = stream_repair_wire_bytes(p3_cfg.packet_bytes, field);
            const uint64_t p3_salt = 0xC213D00300000000ull ^ static_cast<uint64_t>(field);
            Workspace ews3(StreamEncoder::required_workspace_bytes(p3_cfg));
            Workspace escr3(StreamEncoder::required_scratch_bytes(p3_cfg));
            Workspace dws3(StreamDecoder::required_workspace_bytes(p3_cfg));
            Workspace full_scr(StreamDecoder::required_scratch_bytes(p3_cfg));
            RecoveryRecorder rec3{p3_salt, p3_cfg.packet_bytes, {}, {}};
            StreamEncoder enc3;
            StreamDecoder dec3;
            REQUIRE(is_ok(enc3.reset(p3_cfg, ews3)));
            REQUIRE(is_ok(dec3.reset(
                p3_cfg, dws3, StreamRecoverCallback(&RecoveryRecorder::callback, &rec3))));
            std::vector<uint8_t> p3(p3_cfg.packet_bytes), r3(p3_wire);
            RepairHeader h3{};
            for (uint64_t s = 0u; s < 1024u; ++s) {
                fill_packet(s, p3_salt, p3.data(), p3_cfg.packet_bytes);
                REQUIRE(is_ok(enc3.add_source_packet(s, p3.data())));
                // 75 survivors in [512, 768) + 75 in [768, 1024) -> both < 256/3 (direct Cauchy),
                // giving direct_count = 150 > 128 (`3,072 B` GF16 / `6,144 B` GF32 scratch)!
                const bool known_s =
                    (s < 512u) || (s >= 512u && s < 587u) || (s >= 768u && s < 843u);
                if (known_s) {
                    REQUIRE(is_ok(dec3.add_source_packet(s, p3.data(), full_scr)));
                }
            }
            // Feed repairs 0..29 on intact `[0, 512)` (learns coset step, warms `[0, 256)` &
            // `[256, 512)` as in-place IFFT4 leaves, and paces 1st chunk `[256, 512)` at `r = 29, slot_q = 13`!).
            for (uint32_t r = 0u; r < 30u; ++r) {
                REQUIRE(is_ok(enc3.emit_repair(r3.data(), &h3, escr3)));
                RepairHeader h_warm{};
                std::vector<uint8_t> w_warm;
                synth_repair(0u, 512u, h3.repair_coord, field, p3_cfg.packet_bytes, p3_salt,
                             w_warm, h_warm);
                REQUIRE(is_ok(dec3.add_repair_packet(h_warm, w_warm.data(), p3_wire, full_scr)));
            }
            // Repair 30 (`slot_q == 14`): `s1_banks[0]` is ALREADY warm for `[0, 512)` (0 `tmp_eval_p`
            // in Stage 1!), and `cancel_direct_cauchy_into(150)` executes cleanly on tight scratch!
            REQUIRE(is_ok(enc3.emit_repair(r3.data(), &h3, escr3)));
            const size_t q_cnt = (field == StreamParityField::GF32) ? 4u : 2u;
            const size_t l_b = stream_plane_bytes(p3_cfg.packet_bytes, field);
            const size_t stride_b = (l_b + 63u) & ~size_t{63u};
            const size_t pace_plane_bytes = q_cnt * 16u * stride_b;
            const size_t tight_cap = 50688u + pace_plane_bytes + 4096u;
            std::vector<uint8_t> tight_mem(tight_cap + 64u, 0xA5u);
            const uintptr_t taddr = reinterpret_cast<uintptr_t>(tight_mem.data());
            uint8_t* const tight_base = tight_mem.data() + ((64u - (taddr & 63u)) & 63u);
            Workspace tight_scr = Workspace::from_external(tight_base, tight_cap);
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec3.add_repair_packet(h3, r3.data(), p3_wire, tight_scr)));
            REQUIRE(dec3.active_equation_count() == 1u);
        }
    }

    // ------------------------------------------------------------------------
    // 13e. [M2-PGO-2B] Safeguard 2.2: Guarded Left-Overhang Complement-Folding
    //      + Pole/Collision Guard + Exact `stage1_chunk_cancellations` Parity!
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        // 13e-1. Positive complement-fold + exact S1 stat parity!
        //        Use `W = 512` (`g_max = 128`, legacy chunk path where `[32, 544)` has
        //        `pad_start = 96 > 64`, complement `[0, 32)` `g_size = 32 >= 32`, and 3 interior
        //        `g_max = 128` chunks `[128,256), [256,384), [384,512)`)!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 512u;
            cfg.packet_bytes = 256u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xC213E00100000000ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            const size_t wire = enc.repair_wire_bytes();
            std::vector<uint8_t> pkt(cfg.packet_bytes), rbuf(wire);
            RepairHeader h{};

            // Feed [0, 512) intact & warm `[0, 128)` via repair 0 (same gamma!).
            for (uint64_t s = 0u; s < 512u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));

            // Slide window to [32, 544) (`P1-7`): pad_start = 96 > 64, prev_gmax = 0 warm in
            // s1_planes, and complement `[0, 32)` has `g_size = 32 >= 32` (`worth_populate == true`)
            // so `process_aligned_chunk(0, 32, credit_s1_stats=false)` GENUINELY populates
            // `chunk_cache` and exercises the guarded `if (credit_s1_stats)` branch!
            for (uint64_t s = 512u; s < 544u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s != 543u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            const uint64_t s1_before = dec.stats().stage1_chunk_cancellations;
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
            REQUIRE(h.win_start == 32u && h.win_end_exclusive == 544u);
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeftComplementFold) == 1u);
            // Exact S1 stat parity: ONLY the 3 real interior g_max chunks [128,256), [256,384),
            // [384,512) are credited (NOT `prev_gmax = 0` and NOT cached complement `[0, 32)`)!
            REQUIRE(dec.stats().stage1_chunk_cancellations - s1_before == 3u);
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 543u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 13e-2. Pole/Collision Guard: `repair_coord = 0` on `[1, 513)` (0 NOT in window,
        //        BUT 0 collides with complement `[0, 1)`!) MUST reject complement-fold cleanly!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 128u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xC213E00200000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 513u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                if (s != 512u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            // Warm in-place IFFT4 leaves for `[0, 256)` via anchored coord first.
            const uint32_t c_warm =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            std::vector<uint8_t> w_warm, w_pole;
            RepairHeader h_warm{}, h_pole{};
            synth_repair(0u, 512u, c_warm, field, cfg.packet_bytes, salt, w_warm, h_warm);
            REQUIRE(is_ok(dec.add_repair_packet(h_warm, w_warm.data(), w_warm.size(), dscr)));

            // Now submit `[1, 513)` with `repair_coord = 0` -> valid window, collides with `[0, 1)`!
            synth_repair(1u, 513u, 0u, field, cfg.packet_bytes, salt, w_pole, h_pole);
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_packet(h_pole, w_pole.data(), w_pole.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeftComplementFold) == 0u);
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 512u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // 13e-3 (`P1-4` regression): Cold `s1_banks[0]` rebuild MUST NOT qualify `warm_prev`!
        //        Use `W = 128, max_chunk_size = 16` (`allow_inplace_leaf == false` -> leaves RAW),
        //        same-coset `[0, 128)` (deg >= 2 -> bypasses Item 1) then `[97, 128)` -> `prev_gmax = 80`
        //        is NOT in `chunk_cache` (cache_cap <= 8 only caches leftmost chunks) and NOT IFFT4,
        //        and reconciliation discards `s1_banks[0]`, so `warm_prev` MUST reject complement-fold!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 128u;
            cfg.packet_bytes = 256u;
            cfg.parity_field = field;
            cfg.max_chunk_size = 16u;
            cfg.verify_wire_consistency = true;  // Repair 1 on [81, 112) is all-known & exercises `warm_prev` guard!
            const uint64_t salt = 0xC213E00300000000ull ^ static_cast<uint64_t>(field);
            const uint32_t c0 =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 128u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                if (s != 126u && s != 127u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            // Repair 0 on [0, 128) fills `s1_banks[0]` with 7 intact 16-chunks (`chunk_cache_slots=20`,
            // `half_cache=10`, so put repair 0 at `slot_q == 15` (`!coset_has_future -> cache_cap=0`)
            // so NONE of the 7 chunks enter `chunk_cache`, then test repair 1 on same coset `[81, 112)`!).
            std::vector<uint8_t> w0, w1;
            RepairHeader h0{}, h1{};
            synth_repair(0u, 128u, c0 + 15u, field, cfg.packet_bytes, salt, w0, h0);
            REQUIRE(is_ok(dec.add_repair_packet(h0, w0.data(), w0.size(), dscr)));
            REQUIRE(dec.active_equation_count() == 1u);

            // Repair 1 on same coset `[81, 112)` (pad_start = 15 > 8, prev_gmax = 80):
            // reconciliation has rem = 5 >= cand_new = 2 -> MUST NOT fold `prev_gmax = 80`!
            synth_repair(81u, 112u, c0 + 1u, field, cfg.packet_bytes, salt, w1, h1);
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), w1.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeftComplementFold) == 0u);
        }
    }

    // ------------------------------------------------------------------------
    // 13f. [a63-4 Item 3] In-Place IFFT4 Subchunk & Sibling Reuse (Zero Aliasing!),
    //      `W2` Poison-Reset, & 64-Offset External Arena Sweep!
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        ScopedDecoderDiag diag_guard;
        StreamConfig cfg{};
        cfg.window_size = 1024u;
        cfg.packet_bytes = 256u;
        cfg.parity_field = field;
        cfg.verify_wire_consistency = true;
        const uint64_t salt = 0xC213F00100000000ull ^ static_cast<uint64_t>(field);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? (kStreamGf32AnchorBit | 0u) : (0x8000u | 0u);
        const uint32_t c1 = c0 + 16u;
        const uint32_t c2 = c0 + 32u;
        const uint32_t c3 = c0 + 48u;
        const uint32_t c4 = c0 + 64u;

        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(
            cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        std::vector<uint8_t> pkt(cfg.packet_bytes);
        for (uint64_t s = 0u; s < 390u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            if (s != 385u) {
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
        }

        // 13f-1. Subchunk `[256, 384)` (8 leaves) + full `[0, 256)` (16 leaves):
        //        Repair 0 (c0) transforms all 24 intact leaves ONCE in-place (`kDiagLeafIfftTransforms == 24`);
        //        Repair 1 (c1) hits ALL 24 leaves with ZERO re-IFFT (`kDiagLeafIfftHits == 24`)!
        std::vector<uint8_t> rw;
        RepairHeader rh{};
        detail::stream_decoder_diag_reset();
        synth_repair(0u, 385u, c0, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 24u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 0u);

        detail::stream_decoder_diag_reset();
        synth_repair(0u, 385u, c1, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 24u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);

        // 13f-2. Arbitrary overlapping subchunks inside `[256, 512)` ALL hit in-place IFFT4 leaves
        //        with ZERO mutual invalidation (`[256, 320)`, `[288, 320)`, `[0, 64)`, siblings)!
        detail::stream_decoder_diag_reset();
        synth_repair(256u, 320u, c2, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 4u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);

        detail::stream_decoder_diag_reset();
        synth_repair(288u, 320u, c3, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 2u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);

        detail::stream_decoder_diag_reset();
        synth_repair(0u, 64u, c4, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 4u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);

        // Recover 385 bit-exact using already-IFFT4 leaves (promoted O(1) from pre-folded `s1_banks`!)
        detail::stream_decoder_diag_reset();
        synth_repair(0u, 386u, c4 + 16u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagNextS1Promoted) == 1u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);
        REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 385u);

        // Fill [390, 512) dropping 416, warm [384, 416) (2 intact leaves), then recover 416,
        // then advance horizon to 2304 (`min_retained = 257`, splitting leaf 16 `[256, 272)`!):
        // split leaf 16 reverts cleanly to RAW (`kDiagLeafRawReversions == 1`) while `[384, 416)` stays IFFT4!
        for (uint64_t s = 390u; s < 512u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            if (s != 416u) {
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
        }
        detail::stream_decoder_diag_reset();
        synth_repair(384u, 416u, c4 + 32u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 2u);

        synth_repair(256u, 512u, c4 + 48u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(dec.has_source_packet(416u));

        // Advance to 2304 (`min_retained = 257`): leaf `[256, 272)` splits -> 1 RAW reversion;
        // verify `[257..271]` still match bit-exact AND `[384, 416)` still hits IFFT4!
        detail::stream_decoder_diag_reset();
        fill_packet(2304u, salt, pkt.data(), cfg.packet_bytes);
        REQUIRE(is_ok(dec.add_source_packet(2304u, pkt.data(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 1u);
        std::vector<uint8_t> got(cfg.packet_bytes), exp_p(cfg.packet_bytes);
        for (uint64_t s = 257u; s < 272u; ++s) {
            fill_packet(s, salt, exp_p.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.copy_source_packet(s, got.data())));
            REQUIRE(got == exp_p);
        }
        detail::stream_decoder_diag_reset();
        synth_repair(384u, 416u, c4 + 64u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 2u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);
    }

    // 13f-4 (`P1-9`): Full 64-Offset External Arena & Poison-Reset Sizing Lockstep Sweep
    //        (`off = 0..63` on 64-byte-aligned bases with exact same-residue `exact_used - 1`!)
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        auto align64_ptr = [](uint8_t* p) noexcept -> uint8_t* {
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            return p + ((64u - (a & 63u)) & 63u);
        };
        for (uint32_t W : {64u, 128u, 256u, 1024u}) {
            for (size_t S : {size_t{1u}, size_t{17u}, size_t{64u}, size_t{1408u}}) {
                StreamConfig cfg{};
                cfg.window_size = W;
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
                const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
                REQUIRE(dws_need > 0u && dscr_need > 0u);
                std::vector<uint8_t> ws_mem(dws_need + 192u, 0xCCu);
                std::vector<uint8_t> scr_mem(dscr_need + 192u, 0xA5u);
                std::vector<uint8_t> short_mem(dws_need + 192u, 0xEEu);
                uint8_t* const ws_base = align64_ptr(ws_mem.data());
                uint8_t* const scr_base = align64_ptr(scr_mem.data());
                uint8_t* const short_base = align64_ptr(short_mem.data());
                std::vector<uint8_t> p(S, 0x42u);
                for (size_t off = 0u; off < 64u; ++off) {
                    const size_t pad = (kWorkspaceAlignment - off) & (kWorkspaceAlignment - 1u);
                    Workspace dws = Workspace::from_external(ws_base + off, dws_need);
                    Workspace dscr = Workspace::from_external(scr_base + off, dscr_need);
                    StreamDecoder dec;
                    REQUIRE(is_ok(dec.reset(cfg, dws)));
                    const size_t exact_used = dws.used();
                    REQUIRE(exact_used > 0u && pad + exact_used <= dws_need);
                    // Exact byte-tight `pad + exact_used` at the SAME `mod 64` residue `off`
                    // MUST succeed (`from_external` deducts `pad` once before resetting `used = 0`),
                    // while genuinely 1-byte-short `pad + exact_used - 1` MUST fail cleanly
                    // without mutating the live decoder!
                    StreamDecoder dec_exact;
                    Workspace exact_ws =
                        Workspace::from_external(short_base + off, pad + exact_used);
                    REQUIRE(is_ok(dec_exact.reset(cfg, exact_ws)));
                    Workspace short_ws =
                        Workspace::from_external(short_base + off, pad + exact_used - 1u);
                    REQUIRE(dec.reset(cfg, short_ws) == Status::WorkspaceTooSmall);
                    REQUIRE(dec.initialized());
                    REQUIRE(is_ok(dec.add_source_packet(0u, p.data(), dscr)));
                    REQUIRE(dec.has_source_packet(0u));
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 13g. [M2-PGO-4A + 4B] + `3A` Warmup (Safeguards 4.1, 4.2, 4.3):
    //      - 4A tiny-packet direct L1d Cauchy fastpath + 7-ISA parity + 0 heap allocs
    //      - 3A concurrent 4-thread `reset()` warmup (TSan-safe) + failure atomicity
    //      - 4B single-row early return `max_active_win_end` refresh
    //      - 4B DECISIVE Safeguard 4.3 test: full eq pool + reused evicted slot +
    //        bad duplicate in same `ev_tx` -> atomic rollback restores evicted eq bit-exact!
    // ------------------------------------------------------------------------
    // 13g-1 (`P1-10`): 4A tiny-packet fastpath across W in {64, 128} x GF16/GF32 x ALL supported
    //        host ISAs (including ARM `Neon`) decoding ONE shared fixed-salt Scalar repair corpus!
    {
        const IsaLevel test_isas[] = {IsaLevel::Scalar,
                                      IsaLevel::Neon,
                                      IsaLevel::Ssse3,
                                      IsaLevel::Avx128,
                                      IsaLevel::Avx2,
                                      IsaLevel::Avx2Gfni,
                                      IsaLevel::Avx512,
                                      IsaLevel::Avx512Gfni};
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            const size_t tiny_s = (field == StreamParityField::GF32) ? 128u : 64u;
            for (uint32_t W : {64u, 128u}) {
                StreamConfig cfg{};
                cfg.window_size = W;
                cfg.packet_bytes = tiny_s;
                cfg.parity_field = field;
                const uint64_t salt =
                    0xC2134A0000000000ull ^ (uint64_t{W} << 16u) ^ static_cast<uint64_t>(field);

                // Generate ONE canonical fixed-salt repair corpus under `IsaLevel::Scalar`.
                std::vector<RepairHeader> corp_hdrs;
                std::vector<std::vector<uint8_t>> corp_wires;
                std::vector<uint64_t> corp_emit_at;
                uint32_t expected_dropped = 0u;
                {
                    ScopedIsaOverride scalar_guard(IsaLevel::Scalar);
                    REQUIRE(scalar_guard.applied());
                    Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                    StreamEncoder enc;
                    REQUIRE(is_ok(enc.reset(cfg, ews)));
                    const size_t wire = enc.repair_wire_bytes();
                    std::vector<uint8_t> pkt(tiny_s);
                    for (uint64_t s = 0u; s < 320u; ++s) {
                        fill_packet(s, salt, pkt.data(), tiny_s);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                        if (((s % 23u) == 5u) || (s >= 180u && s < 184u)) {
                            ++expected_dropped;
                        }
                        if ((s % 4u) == 3u || (s >= 183u && s < 188u)) {
                            std::vector<uint8_t> rbuf(wire);
                            RepairHeader h{};
                            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                            corp_hdrs.push_back(h);
                            corp_wires.push_back(std::move(rbuf));
                            corp_emit_at.push_back(s);
                        }
                    }
                }

                // Decode that EXACT shared Scalar corpus across every supported host ISA!
                for (IsaLevel isa : test_isas) {
                    if (!isa_supported(isa)) {
                        continue;
                    }
                    ScopedIsaOverride isa_guard(isa);
                    REQUIRE(isa_guard.applied());
                    ScopedDecoderDiag diag_guard;
                    Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                    Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                    RecoveryRecorder rec{salt, tiny_s, {}, {}};
                    StreamDecoder dec;
                    REQUIRE(is_ok(dec.reset(
                        cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                    const size_t alloc0 = dscr.heap_allocations();
                    std::vector<uint8_t> pkt(tiny_s);
                    size_t r_idx = 0u;
                    for (uint64_t s = 0u; s < 320u; ++s) {
                        fill_packet(s, salt, pkt.data(), tiny_s);
                        const bool drop = ((s % 23u) == 5u) || (s >= 180u && s < 184u);
                        if (!drop) {
                            REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                        }
                        while (r_idx < corp_emit_at.size() && corp_emit_at[r_idx] == s) {
                            REQUIRE(is_ok(dec.add_repair_packet(corp_hdrs[r_idx],
                                                                corp_wires[r_idx].data(),
                                                                corp_wires[r_idx].size(),
                                                                dscr)));
                            ++r_idx;
                        }
                    }
                    REQUIRE(r_idx == corp_hdrs.size());
                    REQUIRE(detail::stream_decoder_diag_get(kDiagTinyDirectCauchy) > 0u);
                    REQUIRE(rec.seqs.size() == expected_dropped);
                    REQUIRE(dec.active_equation_count() == 0u);
                    REQUIRE(dscr.heap_allocations() == alloc0);
                }
            }
        }
    }

    // 13g-2. 3A concurrent 4-thread `StreamDecoder::reset()` warmup stress (TSan-safe!).
    {
        ThreadPool pool(4u);
        std::atomic<uint32_t> ok_cnt{0u};
        pool.parallel_for(4u, [&](size_t t0, size_t t1) noexcept {
            for (size_t tid = t0; tid < t1; ++tid) {
                StreamConfig cfg{};
                cfg.window_size = 64u;
                cfg.packet_bytes = 64u;
                cfg.parity_field =
                    ((tid & 1u) == 0u) ? StreamParityField::GF16 : StreamParityField::GF32;
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                StreamDecoder dec;
                if (is_ok(dec.reset(cfg, dws)) && dec.initialized()) {
                    ok_cnt.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        });
        REQUIRE(ok_cnt.load(std::memory_order_relaxed) == 4u);
    }

    // 13g-3 (`P1-11`): 4B `run_stage3_transactional` single-row early return (`:9552`)
    //        genuinely executed (NOT Pure-MDS bypass!) with BOTH `ev_blocks_mds` AND
    //        `max_active_win_end_dirty == true` after retiring a higher-`win_end` row!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        // Subcase A: `ev_blocks_mds` single-row transactional drain (evicts `[0, 20)`, admits
        // `[256, 260)` -> `kDiagPureMdsBypasses == 0u`, hits `:9552` setting `stage3_retire_cert=true`!).
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 64u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            const uint64_t salt = 0xC2134B0100000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            std::vector<uint8_t> rw;
            RepairHeader rh{};
            synth_repair(0u, 20u, c0, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));

            detail::stream_decoder_diag_reset();
            synth_repair(256u, 260u, c0 + 1u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPureMdsBypasses) == 0u);
            REQUIRE(dec.active_equation_count() == 1u);

            // Post-window source 270 AND retiring source 513 both succeed on 0-byte empty scratch!
            Workspace empty_scr = Workspace::from_external(nullptr, 0u);
            std::vector<uint8_t> pkt(cfg.packet_bytes, 0x99u);
            REQUIRE(is_ok(dec.add_source_packet(270u, pkt.data(), empty_scr)));
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_source_packet(513u, pkt.data(), empty_scr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCertifiedRetireSkip) == 1u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // Subcase B: Retiring higher-`win_end` wide rows `[0, 1025)` leaves 1 surviving row
        // `E2 = [10, 14)` with `max_active_win_end == 1025, max_active_win_end_dirty == true,
        // stage3_retire_cert == false`! Tight-scratch evicting repair enters `need_pre_drain` ->
        // hits `:9552` (refreshing `max_active_win_end = 14, dirty = false, stage3_retire_cert = true`),
        // then returns `WorkspaceTooSmall` BEFORE `begin_ev_tx`, proving `:9552` refreshed state!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = 64u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;     // ring_cap = 2048
            cfg.decoder_max_active_repairs = 16u;
            const uint64_t salt = 0xC2134B0200000000ull ^ static_cast<uint64_t>(field);
            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(dscr_need);
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            std::vector<uint8_t> rw;
            RepairHeader rh{};
            synth_repair(0u, 1025u, c0 + 0u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(0u, 1025u, c0 + 1u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(10u, 14u, c0 + 2u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(dec.active_equation_count() == 3u);

            // Evict the two wide [0, 1025) rows via source 2048 -> `E2=[10,14)` is sole survivor
            // with `max_active_win_end == 1025, max_active_win_end_dirty == true, retire_cert == false`.
            std::vector<uint8_t> pkt(cfg.packet_bytes, 0x88u);
            REQUIRE(is_ok(dec.add_source_packet(2048u, pkt.data(), dscr)));
            REQUIRE(dec.active_equation_count() == 1u);

            // Tight scratch passes outer allocs + `need_pre_drain` (hitting `:9552` on 0 B!)
            // then fails `post_needs_ev_tx` BEFORE `begin_ev_tx` (so `rollback_ev_tx` never runs!).
            Workspace tight_scr(dscr_need / 2u);
            synth_repair(2058u, 2059u, c0 + 3u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(dec.add_repair_packet(rh, rw.data(), rw.size(), tight_scr) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(dec.active_equation_count() == 1u);

            // Now `max_active_win_end == 14`, `dirty == false`, AND `stage3_retire_cert == true`
            // strictly from `:9552`: both source 50 AND retiring source 2058 succeed on 0 B scratch!
            Workspace empty_scr = Workspace::from_external(nullptr, 0u);
            REQUIRE(is_ok(dec.add_source_packet(50u, pkt.data(), empty_scr)));
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_source_packet(2058u, pkt.data(), empty_scr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagCertifiedRetireSkip) == 1u);
            REQUIRE(dec.active_equation_count() == 0u);
        }
    }

    // 13g-4. DECISIVE SAFEGUARD 4.3 TEST: Full equation pool (`max_eqs = 16`) + reused evicted slot
    //        (`num_evicted_eqs` decremented back to 0!) + bad duplicate in the SAME `ev_tx`!
    //        Tests BOTH Variant 1 (1 evicted + reused -> `num_evicted_eqs == 0`) AND Variant 2
    //        (all 16 evicted + 1 reused -> `num_active == 1 && unk_count >= 2`), PLUS Variant 3
    //        (positive non-mutating `ev_tx` Pure-MDS bypass)!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint32_t c_base =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        // Variant 1: 1 committed eq E0 on [0, 20) + 15 committed eqs E1..E15 on [10, 30) (pool FULL!).
        // Evicting batch `{R_good on [256, 259), R_bad_dup on [256, 259)}` evicts E0 (`num_evicted=1`),
        // reuses E0 (`num_evicted` drops back to `0`!), then hits bad duplicate -> MUST roll back
        // atomically and restore E0 bit-exact (verified by later recovering seq 0)!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 64u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;     // ring_cap = 256
            cfg.decoder_max_active_repairs = 16u;  // exact full-pool cap = 16!
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xC2134B1100000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> rw;
            RepairHeader rh{};
            synth_repair(0u, 20u, c_base + 0u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            for (uint32_t k = 1u; k < 16u; ++k) {
                synth_repair(10u, 30u, c_base + k, field, cfg.packet_bytes, salt, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            }
            REQUIRE(dec.active_equation_count() == 16u);

            std::vector<uint8_t> w_ev;
            RepairHeader h_ev{};
            synth_repair(256u, 259u, c_base + 32u, field, cfg.packet_bytes, salt, w_ev, h_ev);
            std::vector<uint8_t> w_ev_bad = w_ev;
            w_ev_bad[0] ^= 0x5Au;
            RepairHeader bh[2] = {h_ev, h_ev};
            const uint8_t* bp[2] = {w_ev.data(), w_ev_bad.data()};
            const size_t bs[2] = {w_ev.size(), w_ev_bad.size()};
            REQUIRE(dec.add_repair_batch(bh, bp, bs, 2u, dscr) == Status::InvalidArgument);
            REQUIRE(dec.active_equation_count() == 16u);

            // Prove E0 on [0, 20) AND E1..E15 on [10, 30) were restored bit-exact:
            // by s = 14, E1..E15 solve all 15 remaining unknowns [15..29] AND E0 cascades
            // to recover seq = 0 (16 total bit-exact recoveries; s = 15..19 verify bit-exact)!
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 1u; s < 20u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(dec.has_source_packet(0u));
            for (uint64_t s = 15u; s < 30u; ++s) {
                REQUIRE(dec.has_source_packet(s));
            }
            REQUIRE(rec.seqs.size() == 16u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // Variant 2: All 16 committed eqs on [0, 20) (pool FULL!) -> evicting batch evicts ALL 16
        // and reuses 1 slot (`num_active == 1 && unk_count == 3 >= 2`), then bad duplicate fails ->
        // `ev_blocks_mds` MUST block Pure-MDS bypass and restore ALL 16 committed eqs bit-exact!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 64u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;     // ring_cap = 256
            cfg.decoder_max_active_repairs = 16u;
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xC2134B1200000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> rw;
            RepairHeader rh{};
            for (uint32_t k = 0u; k < 16u; ++k) {
                synth_repair(0u, 20u, c_base + k, field, cfg.packet_bytes, salt, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            }
            REQUIRE(dec.active_equation_count() == 16u);

            std::vector<uint8_t> w_ev;
            RepairHeader h_ev{};
            synth_repair(256u, 259u, c_base + 32u, field, cfg.packet_bytes, salt, w_ev, h_ev);
            std::vector<uint8_t> w_ev_bad = w_ev;
            w_ev_bad[0] ^= 0xA5u;
            RepairHeader bh[2] = {h_ev, h_ev};
            const uint8_t* bp[2] = {w_ev.data(), w_ev_bad.data()};
            const size_t bs[2] = {w_ev.size(), w_ev_bad.size()};
            REQUIRE(dec.add_repair_batch(bh, bp, bs, 2u, dscr) == Status::InvalidArgument);
            REQUIRE(dec.active_equation_count() == 16u);

            // Feed sources 16..19 -> the 16 restored committed eqs solve ALL [0..15] bit-exact!
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 16u; s < 20u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(rec.seqs.size() == 16u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // Variant 3: Positive non-mutating `ev_tx` preserves Pure-MDS O(1) bypass!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 64u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            const uint64_t salt = 0xC2134B1300000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Establish horizon at 255 with known source 0..255 (no active eqs to mutate).
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            // Evicting repair on [256, 259) (advances min_retained 0 -> 3, 0 committed eqs mutated):
            // MUST take O(1) Pure-MDS bypass cleanly!
            std::vector<uint8_t> rw;
            RepairHeader rh{};
            detail::stream_decoder_diag_reset();
            synth_repair(256u, 259u, c_base + 0u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagPureMdsBypasses) == 1u);
            REQUIRE(dec.active_equation_count() == 1u);

            // Second & third repairs complete recovery of {256, 257, 258} bit-exact!
            for (uint32_t k = 1u; k < 3u; ++k) {
                synth_repair(256u, 259u, c_base + k, field, cfg.packet_bytes, salt, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            }
            REQUIRE(rec.seqs.size() == 3u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // Variant 4 (`P1-12`): Successful mutating evictions reusing evicted slot(s) MUST block
        // Pure-MDS bypass (`kDiagPureMdsBypasses == 0u`) and still commit & decode cleanly!
        for (int sub = 0; sub < 2; ++sub) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 64u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;     // ring_cap = 256
            cfg.decoder_max_active_repairs = 16u;
            const uint64_t salt =
                (0xC2134B1400000000ull ^ (uint64_t{static_cast<uint32_t>(sub)} << 8u)) ^
                static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> rw;
            RepairHeader rh{};
            if (sub == 0) {
                // 4a: E0 on [0, 20) + E1..E15 on [10, 30) -> evicts E0 & reuses E0 (`num_evicted`
                // drops back to `0` while `mutated_committed_eq == true`!).
                synth_repair(0u, 20u, c_base + 0u, field, cfg.packet_bytes, salt, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
                for (uint32_t k = 1u; k < 16u; ++k) {
                    synth_repair(10u, 30u, c_base + k, field, cfg.packet_bytes, salt, rw, rh);
                    REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
                }
            } else {
                // 4b: All 16 on [0, 20) in a 16-slot pool -> ONE valid 16-repair batch on
                // `[256, 280)` (`deg = 24 > 16`, distinct `x_elem`) evicts all 16 & reuses all 16
                // (`ev_tx.num_evicted_eqs == 0u` AND all 16 surviving rows are Pure-MDS-eligible!).
                // Weakening `ev_blocks_mds_commit` to `num_evicted_eqs != 0` immediately fails!
                for (uint32_t k = 0u; k < 16u; ++k) {
                    synth_repair(0u, 20u, c_base + k, field, cfg.packet_bytes, salt, rw, rh);
                    REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
                }
            }
            REQUIRE(dec.active_equation_count() == 16u);

            detail::stream_decoder_diag_reset();
            if (sub == 0) {
                synth_repair(256u, 259u, c_base + 32u, field, cfg.packet_bytes, salt, rw, rh);
                REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagPureMdsBypasses) == 0u);
                REQUIRE(dec.active_equation_count() == 16u);
            } else {
                std::vector<RepairHeader> bh(16u);
                std::vector<std::vector<uint8_t>> bw(16u);
                const uint8_t* bp[16]{};
                size_t bs[16]{};
                for (uint32_t k = 0u; k < 16u; ++k) {
                    synth_repair(256u, 280u, c_base + 32u + k, field, cfg.packet_bytes, salt,
                                 bw[k], bh[k]);
                    bp[k] = bw[k].data();
                    bs[k] = bw[k].size();
                }
                REQUIRE(is_ok(dec.add_repair_batch(bh.data(), bp, bs, 16u, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagPureMdsBypasses) == 0u);
                REQUIRE(dec.active_equation_count() == 16u);
                // Feed 8 source packets [256..263] -> the 16 committed eqs solve all remaining
                // 16 packets [264..279] bit-exact!
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                for (uint64_t s = 256u; s < 264u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                REQUIRE(rec.seqs.size() == 16u);
                REQUIRE(dec.active_equation_count() == 0u);
            }
        }
    }

    std::printf("  -> PASS (Wave C-2 Phase 3B [M2-PGO-1/2/4] + 3A Warmup + all 12 #1315 safeguards verified!)\n");
}

// ----------------------------------------------------------------------------
// Test 14: Wave C-2.5 Track W-4 + Wave C-4 Item 3 — Zero-dtilde RAM Caps,
//          Large-`S` Guardrail, 64-Offset Arena & 2^40 In-Place IFFT4 Leaves
// ----------------------------------------------------------------------------
void test_wave_c25_w4_a1_fast_go() {
    std::printf("[Test 14] Wave C-2.5 Track W-4 + Item 3 (Zero-dtilde RAM caps, 64-offset, 2^40 IFFT4)...\n");

    auto synth_repair = [](uint64_t ws,
                           uint64_t we,
                           uint32_t coord,
                           StreamParityField field,
                           size_t S,
                           uint64_t salt,
                           std::vector<uint8_t>& out_wire,
                           RepairHeader& out_hdr) {
        out_hdr = RepairHeader{
            ws, we, 0u, coord, stream_parity_field_flags(field), 0u};
        compute_oracle_repair(out_hdr, S, field, salt, out_wire);
    };

    // 14a. Zero-aliasing in-place IFFT4 leaf persistence + workspace RAM savings + 64-offset!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        // (i) W = 1024, S = 1200 -> Item 3 eliminates `dtilde_cache` (~6.56 MiB vs 8.40 MiB!).
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1200u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const size_t ws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t scr_need = StreamDecoder::required_scratch_bytes(cfg);
            if (field == StreamParityField::GF16) {
                REQUIRE(ws_need < 7100000u);  // ~6.56 MiB (down from ~8.40 MiB!)
            } else {
                REQUIRE(ws_need < 8200000u);  // ~7.62 MiB (down from ~9.40 MiB!)
            }

            // Full 64-offset external arena sweep (`off = 0..63`) with exact `pad + exact_used`!
            auto align64_ptr = [](uint8_t* p) noexcept -> uint8_t* {
                const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                return p + ((64u - (a & 63u)) & 63u);
            };
            std::vector<uint8_t> ws_mem(ws_need + 192u, 0xCCu);
            std::vector<uint8_t> short_mem(ws_need + 192u, 0xEEu);
            std::vector<uint8_t> p0(cfg.packet_bytes, 0x42u);
            Workspace dscr_o(scr_need);
            uint8_t* const ws_base = align64_ptr(ws_mem.data());
            uint8_t* const short_base = align64_ptr(short_mem.data());
            for (size_t off = 0u; off < 64u; ++off) {
                const size_t pad = (kWorkspaceAlignment - off) & (kWorkspaceAlignment - 1u);
                Workspace dws_o = Workspace::from_external(ws_base + off, ws_need);
                StreamDecoder dec_o;
                REQUIRE(is_ok(dec_o.reset(cfg, dws_o)));
                const size_t exact_used = dws_o.used();
                REQUIRE(exact_used > 0u && pad + exact_used <= ws_need);
                REQUIRE(is_ok(dec_o.add_source_packet(0u, p0.data(), dscr_o)));
                StreamDecoder dec_exact;
                Workspace exact_ws = Workspace::from_external(short_base + off, pad + exact_used);
                REQUIRE(is_ok(dec_exact.reset(cfg, exact_ws)));
                Workspace short_ws =
                    Workspace::from_external(short_base + off, pad + exact_used - 1u);
                REQUIRE(dec_o.reset(cfg, short_ws) == Status::WorkspaceTooSmall);
                REQUIRE(dec_o.initialized());
                REQUIRE(dec_o.has_source_packet(0u));
            }

            // Live runtime proof of ZERO leaf aliasing: ALL 5 chunks {0, 512, 768, 1280, 1536}
            // coexist simultaneously as in-place IFFT4 leaves in `src_planes` with ZERO evictions!
            const uint64_t salt = 0xC254000100000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(ws_need);
            Workspace dscr(scr_need);
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws)));
            std::vector<uint8_t> pkt(cfg.packet_bytes), rw;
            RepairHeader rh{};
            for (uint64_t s = 0u; s < 1792u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            synth_repair(0u, 256u, c0 + 0u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(512u, 768u, c0 + 16u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(768u, 1024u, c0 + 32u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(1280u, 1536u, c0 + 48u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(1536u, 1792u, c0 + 64u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));

            detail::stream_decoder_diag_reset();
            synth_repair(0u, 256u, c0 + 80u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(512u, 768u, c0 + 96u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(768u, 1024u, c0 + 112u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(1280u, 1536u, c0 + 128u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(1536u, 1792u, c0 + 144u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 80u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);
        }

        // (ii) W = 4096, S = 1200 -> Item 3 eliminates `dtilde_cache` (-5.6 MiB -> ~22.2 MiB!).
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 4096u;
            cfg.packet_bytes = 1200u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const size_t ws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t scr_need = StreamDecoder::required_scratch_bytes(cfg);
            if (field == StreamParityField::GF16) {
                REQUIRE(ws_need < 23600000u);  // ~22.2 MiB (down from ~27.81 MiB!)
            } else {
                REQUIRE(ws_need < 25200000u);  // ~23.7 MiB (down from ~28.81 MiB!)
            }
            StreamConfig cfg1408 = cfg;
            cfg1408.packet_bytes = 1408u;
            if (field == StreamParityField::GF16) {
                const size_t ws1408 = StreamDecoder::required_workspace_bytes(cfg1408);
                REQUIRE(ws1408 > 0u && ws1408 < 26000000u);  // ~24.29 MiB (down from ~30.44 MiB!)
            }

            // Live runtime proof: ALL 5 chunks {0, 1536, 2304, 4352, 4608} coexist with 0 evictions!
            const uint64_t salt = 0xC254000200000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(ws_need);
            Workspace dscr(scr_need);
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws)));
            std::vector<uint8_t> pkt(cfg.packet_bytes), rw;
            RepairHeader rh{};
            for (uint64_t s = 0u; s < 4864u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            synth_repair(0u, 256u, c0 + 0u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(1536u, 1792u, c0 + 16u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(2304u, 2560u, c0 + 32u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(4352u, 4608u, c0 + 48u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(4608u, 4864u, c0 + 64u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 256u, c0 + 80u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 16u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);
        }
    }

    // 14b. Large-`S` RAM Savings Guardrail (Item 3 removes `dtilde_cache` completely -> saves 128+ MiB!):
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        // Witness 1: `W = 4096, S = 65536, history = 1` -> ~280 MiB (down from ~412 MiB!).
        {
            StreamConfig cfg{};
            cfg.window_size = 4096u;
            cfg.packet_bytes = 65536u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;     // ring_cap = 4096
            cfg.decoder_max_active_repairs = 16u;
            const size_t ws_need = StreamDecoder::required_workspace_bytes(cfg);
            REQUIRE(ws_need > 0u && ws_need < size_t{310u} * 1024u * 1024u);
        }
        // Witness 2: `W = 4096, S = 50000, history = 2` -> ~420 MiB (down from ~624 MiB!).
        {
            StreamConfig cfg{};
            cfg.window_size = 4096u;
            cfg.packet_bytes = 50000u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 2u;
            cfg.decoder_max_active_repairs = 16u;
            const size_t ws_need = StreamDecoder::required_workspace_bytes(cfg);
            REQUIRE(ws_need > 0u && ws_need < size_t{450u} * 1024u * 1024u);
        }
        // Witness 3: `W = 16384, S = 16384` -> ~280 MiB (down from ~410 MiB!).
        {
            StreamConfig cfg{};
            cfg.window_size = 16384u;
            cfg.packet_bytes = 16384u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;
            cfg.decoder_max_active_repairs = 16u;
            const size_t ws_need = StreamDecoder::required_workspace_bytes(cfg);
            REQUIRE(ws_need > 0u && ws_need < size_t{310u} * 1024u * 1024u);
        }
        // Witness 4: `W = 16384, max_chunk_size = 64, S = 65536` -> ~1095 MiB (down from ~1220 MiB!).
        {
            StreamConfig cfg{};
            cfg.window_size = 16384u;
            cfg.packet_bytes = 65536u;
            cfg.parity_field = field;
            cfg.max_chunk_size = 64u;
            cfg.decoder_history_windows = 1u;
            cfg.decoder_max_active_repairs = 16u;
            const size_t ws_need = StreamDecoder::required_workspace_bytes(cfg);
            REQUIRE(ws_need > 0u && ws_need < size_t{1130u} * 1024u * 1024u);
        }
        // Live non-power-of-two window `W = 1500, S = 1200` bit-exact decode + IFFT4 leaf reuse!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1500u;
            cfg.packet_bytes = 1200u;
            cfg.parity_field = field;
            const uint64_t salt = 0xC254000300000000ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            const size_t wire = enc.repair_wire_bytes();
            std::vector<uint8_t> pkt(cfg.packet_bytes), rbuf(wire);
            RepairHeader h{};
            for (uint64_t s = 0u; s < 1600u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s < 1550u || s >= 1554u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                if (s >= 1500u && (s % 4u) == 0u) {
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                    REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
                }
            }
            for (int k = 0; k < 4; ++k) {
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
            }
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) > 0u);
            REQUIRE(rec.seqs.size() == 4u);
            std::vector<uint64_t> sorted_seqs = rec.seqs;
            std::sort(sorted_seqs.begin(), sorted_seqs.end());
            REQUIRE(sorted_seqs[0] == 1550u && sorted_seqs[1] == 1551u &&
                    sorted_seqs[2] == 1552u && sorted_seqs[3] == 1553u);
            REQUIRE(dec.active_equation_count() == 0u);
        }
    }

    // 14c. High-Sequence (`seq ~ 2^40`) & Multi-Chunk In-Place IFFT4 Coexistence + Rollback:
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        ScopedDecoderDiag diag_guard;
        StreamConfig cfg{};
        cfg.window_size = 1024u;
        cfg.packet_bytes = 256u;
        cfg.parity_field = field;
        cfg.verify_wire_consistency = true;
        const uint64_t salt = 0xC254000400000000ull ^ static_cast<uint64_t>(field);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(
            cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        std::vector<uint8_t> pkt(cfg.packet_bytes), rw;
        RepairHeader rh{};
        for (uint64_t s = 0u; s < 1792u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            if (s != 1665u && s != 1666u) {
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
        }

        // Warm `[0, 256)` (16 leaves), `[1536, 1664)` (8 leaves), recover `1665` & `1666`,
        // verify ALL leaves stay independently IFFT4 across rollback_ev_tx!
        synth_repair(0u, 256u, c0 + 0u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        detail::stream_decoder_diag_reset();
        synth_repair(0u, 256u, c0 + 16u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 16u);

        synth_repair(1536u, 1666u, c0 + 32u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(dec.has_source_packet(1665u));
        REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 1665u);

        synth_repair(1536u, 1792u, c0 + 48u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(dec.has_source_packet(1666u));
        REQUIRE(rec.seqs.size() == 2u && rec.seqs[1] == 1666u);

        std::vector<uint8_t> w_ev;
        RepairHeader h_ev{};
        synth_repair(2048u, 2052u, c0 + 64u, field, cfg.packet_bytes, salt, w_ev, h_ev);
        std::vector<uint8_t> w_ev_bad = w_ev;
        w_ev_bad[0] ^= 0xFFu;
        RepairHeader bh[2] = {h_ev, h_ev};
        const uint8_t* bp[2] = {w_ev.data(), w_ev_bad.data()};
        const size_t bs[2] = {w_ev.size(), w_ev.size()};
        REQUIRE(dec.add_repair_batch(bh, bp, bs, 2u, dscr) == Status::InvalidArgument);

        // Verify original `dec`'s post-rollback state directly (`#1695` P1-3):
        // `new_min = 4` split leaf 0 (reverted to RAW), while leaves 1..15 stayed `IFFT4`;
        // ALL original packets `[0..256)` and recovered `1665/1666` read back bit-exact!
        REQUIRE(dec.active_equation_count() == 0u);
        std::vector<uint8_t> got_rb(cfg.packet_bytes);
        for (uint64_t s = 0u; s < 256u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(dec.has_source_packet(s));
            REQUIRE(is_ok(dec.copy_source_packet(s, got_rb.data())));
            REQUIRE(got_rb == pkt);
        }
        for (uint64_t s : {uint64_t{1665u}, uint64_t{1666u}}) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(dec.has_source_packet(s));
            REQUIRE(is_ok(dec.copy_source_packet(s, got_rb.data())));
            REQUIRE(got_rb == pkt);
        }
        detail::stream_decoder_diag_reset();
        synth_repair(0u, 256u, c0 + 80u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 15u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 1u);
        // Follow-up recovery on original `dec` succeeds cleanly (drop `1792`, recover via `[1536, 1793)`):
        synth_repair(1536u, 1793u, c0 + 96u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(dec.has_source_packet(1792u));
        REQUIRE(rec.seqs.size() == 3u && rec.seqs[2] == 1792u);

        // High-sequence (`seq ~ 2^40`) & 32-bit-wrap exactness!
        {
            Workspace dws_hi(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr_hi(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec_hi{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec_hi;
            REQUIRE(is_ok(dec_hi.reset(
                cfg, dws_hi, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_hi))));
            const uint64_t wrap_a = ((uint64_t{1u} << 32u) - 3u) * 256u;
            const uint64_t wrap_b = ((uint64_t{1u} << 32u) + 3u) * 256u;
            for (uint64_t s = wrap_a; s < wrap_b + 256u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                if (s != wrap_a + 700u && s != wrap_a + 701u) {
                    REQUIRE(is_ok(dec_hi.add_source_packet(s, pkt.data(), dscr_hi)));
                }
            }
            detail::stream_decoder_diag_reset();
            synth_repair(wrap_a, wrap_a + 768u, c0 + 0u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec_hi.add_repair_packet(rh, rw.data(), rw.size(), dscr_hi)));
            synth_repair(wrap_a, wrap_a + 768u, c0 + 16u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec_hi.add_repair_packet(rh, rw.data(), rw.size(), dscr_hi)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 32u);
            REQUIRE(rec_hi.seqs.size() == 2u);
            REQUIRE(dec_hi.has_source_packet(wrap_a + 700u));
            REQUIRE(dec_hi.has_source_packet(wrap_a + 701u));
            REQUIRE(dec_hi.active_equation_count() == 0u);

            // Both `wrap_a` and `wrap_b` coexist cleanly as in-place IFFT4 leaves!
            synth_repair(wrap_b, wrap_b + 256u, c0 + 32u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec_hi.add_repair_packet(rh, rw.data(), rw.size(), dscr_hi)));
            detail::stream_decoder_diag_reset();
            synth_repair(wrap_a, wrap_a + 256u, c0 + 48u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec_hi.add_repair_packet(rh, rw.data(), rw.size(), dscr_hi)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 16u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);
        }
    }

    std::printf("  -> PASS (Item 3 zero-dtilde RAM caps, 64-offset arena & 2^40 in-place IFFT4 leaves verified!)\n");
}

// ============================================================================
// Test 15: Wave C-4 Track C4-5 (`BUG-04`, `BUG-05`, `BUG-06`, `BUG-17`,
//          `Item 1` Cold-Singleton Direct-Cauchy, `Item 2` Opt-In Skip
//          Verification, `Item 3` Reversible In-Place IFFT4 Leaves &
//          Multi-Anchor Fusion, 7-ISA + 4T Parity)
// ============================================================================
void test_wave_c4_fixes_and_breakthroughs() {
    std::printf("[Test 15] Wave C-4 Track C4-5 (BUG-04/05/06/17 + Items 1/2/3 + 7-ISA/4T)...\n");

    auto synth_repair = [](uint64_t ws,
                           uint64_t we,
                           uint32_t coord,
                           StreamParityField field,
                           size_t pkt_bytes,
                           uint64_t salt,
                           std::vector<uint8_t>& out_wire,
                           RepairHeader& out_hdr) {
        out_hdr = RepairHeader{
            ws, we, 0u, coord, stream_parity_field_flags(field), 0u};
        compute_oracle_repair(out_hdr, pkt_bytes, field, salt, out_wire);
    };

    // ------------------------------------------------------------------------
    // 15a. BUG-04 [P1]: Committed padding-invalid deg-1 equation MUST retire
    //      on InvalidArgument so future source ingestion / horizon advances
    //      are NEVER permanently wedged! (GF16 S=3 + GF32 S=5 + rollback sep)
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const size_t odd_s = (field == StreamParityField::GF32) ? 5u : 3u;
        StreamConfig cfg{};
        cfg.window_size = 16u;
        cfg.packet_bytes = odd_s;
        cfg.parity_field = field;
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dws)));

        const size_t wire = stream_repair_wire_bytes(odd_s, field);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
        // Wire payload whose scaled source recovery on seq=1 has non-zero logical padding byte!
        // `scale = x_0 ^ y(1)`. Pick wire so `plane[Q-1][L-1]` after multiplying by `scale` is non-zero:
        // scale * (1 / scale) in the final byte lane gives 1 != 0 in padding!
        std::vector<uint8_t> bad_wire(wire, 0u);
        const size_t l_b = stream_plane_bytes(odd_s, field);
        if (field == StreamParityField::GF16) {
            // Exact witness from bug_hunt_B2: wire = {0, 1, 0, 0} -> L=2, Q=2, byte[1] in plane 0 ->
            // after scaling by (0x8000 ^ y(1)) produces nonzero padding at plane 1 byte 1!
            bad_wire[1] = 1u;
        } else {
            // GF32 S=5 -> L=2, Q=4, logical bytes [0..4] leave plane 2 byte 1 & plane 3 bytes [0..1]
            // as padding! Setting plane 0 byte 1 = 1 scales into nonzero GF32 planes 2/3 byte 1!
            bad_wire[l_b - 1u] = 1u;
        }
        RepairHeader h{};
        h.win_start = 0u;
        h.win_end_exclusive = 2u;
        h.repair_coord = c0;
        h.flags = (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : 0u;
        REQUIRE(is_ok(dec.add_repair_packet(h, bad_wire.data(), wire, dscr)));
        REQUIRE(dec.active_equation_count() == 1u);

        // Delivering source 0 reduces the committed equation to deg 1 on seq 1 -> nonzero padding ->
        // returns InvalidArgument AND retires the provably invalid equation (active == 0)!
        std::vector<uint8_t> zero_src(odd_s, 0u);
        REQUIRE(dec.add_source_packet(0u, zero_src.data(), dscr) == Status::InvalidArgument);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(!dec.has_source_packet(1u));
        REQUIRE(dec.has_source_packet(0u));

        // Subsequent horizon-advancing sources MUST succeed (never permanently wedged)!
        REQUIRE(is_ok(dec.add_source_packet(256u, zero_src.data(), dscr)));
        REQUIRE(is_ok(dec.add_source_packet(257u, zero_src.data(), dscr)));
        REQUIRE(is_ok(dec.add_source_packet(10000u, zero_src.data(), dscr)));
        REQUIRE(dec.has_source_packet(10000u));

        // Negative control 1 (genuine active_tx != nullptr nonzero-payload CancelWave undo op):
        // Commit ONE valid equation `E_good` on `[0, 2)` for nonzero `seq = 0` & `seq = 1`, then
        // feed a tentative batch `{h_tent0 on [0, 1) -> nonzero corrupted seq 0', h_tent1 on [1, 2)
        // -> honest seq 1}`: `h_tent0` recovers nonzero `0'`, `CancelWave` XORs `coeff * 0'` into
        // committed `E_good` (`deg: 2 -> 1`), then `h_tent1` contradicts `E_good` -> `ComponentTx`
        // MUST un-XOR `coeff * 0'` AND restore `E_good.deg == 2`, leaving `E_good` pristine so
        // delivering honest nonzero `seq = 0` outside tx solves bit-exact `seq = 1` (`#1741` P1-2)!
        {
            const uint64_t salt_cw = 0xB04C000100000000ull ^ static_cast<uint64_t>(field);
            const uint64_t salt_alt = salt_cw ^ 0x5A5A5A5A5A5A5A5Aull;
            std::vector<uint8_t> src0(cfg.packet_bytes), src1(cfg.packet_bytes),
                src0_alt(cfg.packet_bytes), got1(cfg.packet_bytes);
            fill_packet(0u, salt_cw, src0.data(), cfg.packet_bytes);
            fill_packet(1u, salt_cw, src1.data(), cfg.packet_bytes);
            fill_packet(0u, salt_alt, src0_alt.data(), cfg.packet_bytes);
            REQUIRE(src0_alt != src0 && src0_alt != zero_src);

            StreamConfig cfg2 = cfg;
            cfg2.verify_wire_consistency = true;
            StreamDecoder dec2;
            Workspace dws2(StreamDecoder::required_workspace_bytes(cfg2));
            REQUIRE(is_ok(dec2.reset(cfg2, dws2)));
            std::vector<uint8_t> w_good, w_tent0, w_tent1;
            RepairHeader h_good{}, h_tent0{}, h_tent1{};
            synth_repair(0u, 2u, c0, field, cfg.packet_bytes, salt_cw, w_good, h_good);
            REQUIRE(is_ok(dec2.add_repair_packet(h_good, w_good.data(), w_good.size(), dscr)));
            REQUIRE(dec2.active_equation_count() == 1u);

            synth_repair(0u, 1u, c0 + 1u, field, cfg.packet_bytes, salt_alt, w_tent0, h_tent0);
            synth_repair(1u, 2u, c0 + 2u, field, cfg.packet_bytes, salt_cw, w_tent1, h_tent1);
            const RepairHeader bh[2] = {h_tent0, h_tent1};
            const uint8_t* bp[2] = {w_tent0.data(), w_tent1.data()};
            const size_t bs[2] = {w_tent0.size(), w_tent1.size()};
            REQUIRE(dec2.add_repair_batch(bh, bp, bs, 2u, dscr) == Status::InvalidArgument);
            REQUIRE(dec2.active_equation_count() == 1u);
            REQUIRE(!dec2.has_source_packet(0u));
            REQUIRE(!dec2.has_source_packet(1u));

            // Outside tx, delivering honest nonzero `seq = 0` proves BOTH `E_good`'s payload
            // un-XOR AND `E_good.deg == 2` restoration by recovering `seq = 1` bit-exact!
            REQUIRE(is_ok(dec2.add_source_packet(0u, src0.data(), dscr)));
            REQUIRE(dec2.active_equation_count() == 0u);
            REQUIRE(dec2.has_source_packet(1u));
            REQUIRE(is_ok(dec2.copy_source_packet(1u, got1.data())));
            REQUIRE(got1 == src1);
        }

        // Committed nonzero deg-0 retirement (`#1695` P1-4, exercises `D:4001-4006`):
        // Two overlapping padding-invalid equations `R0=[0,2)@c0` & `R1=[1,3)@c0+1`:
        // - `add_source_packet(1)` makes both deg-1 -> `R0` fails padding & retires (`R1` stays deg-1 on 2);
        // - `add_source_packet(2)` cancels `R1` to nonzero deg-0 -> retires `R1` (`active == 0`), unblocked!
        {
            StreamConfig cfg_d0 = cfg;
            cfg_d0.verify_wire_consistency = true;
            StreamDecoder dec_d0;
            Workspace dws_d0(StreamDecoder::required_workspace_bytes(cfg_d0));
            REQUIRE(is_ok(dec_d0.reset(cfg_d0, dws_d0)));
            RepairHeader h0 = h;
            h0.win_start = 0u;
            h0.win_end_exclusive = 2u;
            h0.repair_coord = c0;
            RepairHeader h1 = h;
            h1.win_start = 1u;
            h1.win_end_exclusive = 3u;
            h1.repair_coord = c0 + 1u;
            REQUIRE(is_ok(dec_d0.add_repair_packet(h0, bad_wire.data(), wire, dscr)));
            REQUIRE(is_ok(dec_d0.add_repair_packet(h1, bad_wire.data(), wire, dscr)));
            REQUIRE(dec_d0.active_equation_count() == 2u);
            REQUIRE(dec_d0.add_source_packet(1u, zero_src.data(), dscr) == Status::InvalidArgument);
            REQUIRE(dec_d0.active_equation_count() == 1u);
            REQUIRE(dec_d0.add_source_packet(2u, zero_src.data(), dscr) == Status::InvalidArgument);
            REQUIRE(dec_d0.active_equation_count() == 0u);
            REQUIRE(is_ok(dec_d0.add_source_packet(500u, zero_src.data(), dscr)));
            REQUIRE(dec_d0.has_source_packet(500u));
        }

        // Multi-equation committed component retirement (`#1696` P1-1) across Stage 3b Dense Cauchy,
        // Stage 3c RREF, and Stage 3c-0 Two-Window Hankel, preserving disjoint valid components!
        // (i) Stage 3b Dense Cauchy + disjoint valid component survival + evicting repair unblock:
        {
            const uint64_t salt_d = 0xB04D000100000000ull ^ static_cast<uint64_t>(field);
            RecoveryRecorder rec_d{salt_d, odd_s, {}, {}};
            StreamDecoder dec_3b;
            Workspace dws_3b(StreamDecoder::required_workspace_bytes(cfg));
            REQUIRE(is_ok(dec_3b.reset(
                cfg, dws_3b, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_d))));
            std::vector<uint8_t> z_wire(wire, 0u);
            RepairHeader hb0 = h;
            hb0.win_start = 0u;
            hb0.win_end_exclusive = 3u;
            hb0.repair_coord = c0;
            RepairHeader hb1 = hb0;
            hb1.repair_coord = c0 + 1u;
            std::vector<uint8_t> good_w;
            RepairHeader h_good{};
            synth_repair(10u, 12u, c0 + 2u, field, odd_s, salt_d, good_w, h_good);
            REQUIRE(is_ok(dec_3b.add_repair_packet(hb0, z_wire.data(), wire, dscr)));
            REQUIRE(is_ok(dec_3b.add_repair_packet(hb1, bad_wire.data(), wire, dscr)));
            REQUIRE(is_ok(dec_3b.add_repair_packet(h_good, good_w.data(), wire, dscr)));
            REQUIRE(dec_3b.active_equation_count() == 3u);

            // `add_source_packet(0)` makes `{hb0, hb1}` 2x2 on `{1, 2}` -> Stage 3b fails ->
            // retires ONLY the broken `{hb0, hb1}` component, leaving disjoint `h_good` intact!
            REQUIRE(dec_3b.add_source_packet(0u, zero_src.data(), dscr) == Status::InvalidArgument);
            REQUIRE(dec_3b.active_equation_count() == 1u);
            // Disjoint valid `[10, 12)` survives and solves bit-exact!
            std::vector<uint8_t> p10(odd_s);
            fill_packet(10u, salt_d, p10.data(), odd_s);
            REQUIRE(is_ok(dec_3b.add_source_packet(10u, p10.data(), dscr)));
            REQUIRE(dec_3b.has_source_packet(11u));
            REQUIRE(rec_d.seqs.size() == 1u && rec_d.seqs[0] == 11u);
            REQUIRE(dec_3b.active_equation_count() == 0u);
            // Horizon-advancing sources AND evicting repairs MUST succeed!
            REQUIRE(is_ok(dec_3b.add_source_packet(257u, zero_src.data(), dscr)));
            REQUIRE(is_ok(dec_3b.add_source_packet(10000u, zero_src.data(), dscr)));
            REQUIRE(dec_3b.has_source_packet(10000u));
            std::vector<uint8_t> w_hi;
            RepairHeader h_hi{};
            synth_repair(10500u, 10502u, c0 + 3u, field, odd_s, salt_d, w_hi, h_hi);
            REQUIRE(is_ok(dec_3b.add_repair_packet(h_hi, w_hi.data(), wire, dscr)));
        }

        // (ii) Stage 3c RREF committed component retirement + `#1695` P1-2 ephemeral RREF stats:
        {
            StreamDecoder dec_rref;
            Workspace dws_rref(StreamDecoder::required_workspace_bytes(cfg));
            REQUIRE(is_ok(dec_rref.reset(cfg, dws_rref)));
            std::vector<uint8_t> z_wire(wire, 0u);
            RepairHeader r0 = h, r1 = h, r2 = h;
            r0.win_start = 0u;
            r0.win_end_exclusive = 3u;
            r0.repair_coord = c0;
            r1.win_start = 0u;
            r1.win_end_exclusive = 4u;
            r1.repair_coord = c0 + 1u;
            r2.win_start = 1u;
            r2.win_end_exclusive = 4u;
            r2.repair_coord = c0 + 2u;
            REQUIRE(is_ok(dec_rref.add_repair_packet(r0, z_wire.data(), wire, dscr)));
            REQUIRE(is_ok(dec_rref.add_repair_packet(r1, z_wire.data(), wire, dscr)));
            REQUIRE(is_ok(dec_rref.add_repair_packet(r2, bad_wire.data(), wire, dscr)));
            REQUIRE(dec_rref.active_equation_count() == 3u);
            REQUIRE(dec_rref.add_source_packet(0u, zero_src.data(), dscr) == Status::InvalidArgument);
            REQUIRE(dec_rref.active_equation_count() == 0u);
            REQUIRE(is_ok(dec_rref.add_source_packet(500u, zero_src.data(), dscr)));
            REQUIRE(dec_rref.has_source_packet(500u));

            // `#1695` P1-2: Ephemeral RREF (`E = 18 > prref_col_cap = 16`, W=16, history=4) failing
            // padding verification MUST NOT inflate `stage3_staircase_pivots` or `singular_holds`!
            StreamConfig cfg_ep = cfg;
            cfg_ep.decoder_history_windows = 4u;
            Workspace dws_ep(StreamDecoder::required_workspace_bytes(cfg_ep));
            Workspace dscr_ep(StreamDecoder::required_scratch_bytes(cfg_ep));
            StreamDecoder dec_ep;
            REQUIRE(is_ok(dec_ep.reset(cfg_ep, dws_ep)));
            // 19-unknown staircase `[0..19)` -> `add_source_packet(0)` gives 18-unknown ephemeral RREF
            // (`18 > prref_col_cap = 16`) with 1 padding-invalid equation!
            RepairHeader eh = h;
            eh.win_start = 0u;
            eh.win_end_exclusive = 3u;
            eh.repair_coord = c0 ^ 1u;
            REQUIRE(is_ok(dec_ep.add_repair_packet(eh, bad_wire.data(), wire, dscr_ep)));
            for (uint64_t k = 1u; k < 17u; ++k) {
                eh.win_start = k;
                eh.win_end_exclusive = k + 3u;
                eh.repair_coord = c0;
                REQUIRE(is_ok(dec_ep.add_repair_packet(eh, z_wire.data(), wire, dscr_ep)));
            }
            eh.win_start = 17u;
            eh.win_end_exclusive = 19u;
            eh.repair_coord = c0 ^ 1u;
            REQUIRE(is_ok(dec_ep.add_repair_packet(eh, z_wire.data(), wire, dscr_ep)));
            const uint64_t piv_before = dec_ep.stats().stage3_staircase_pivots;
            const uint64_t holds_before = dec_ep.stats().singular_holds;
            REQUIRE(dec_ep.add_source_packet(0u, zero_src.data(), dscr_ep) == Status::InvalidArgument);
            REQUIRE(dec_ep.stats().stage3_staircase_pivots == piv_before);
            REQUIRE(dec_ep.stats().singular_holds == holds_before);
            REQUIRE(dec_ep.active_equation_count() == 0u);
            REQUIRE(is_ok(dec_ep.add_source_packet(500u, zero_src.data(), dscr_ep)));
        }

        // (iii) Stage 3c-0 Two-Window Hankel committed component retirement (`#1696` P1-1):
        {
            StreamConfig cfg_hk = cfg;
            cfg_hk.window_size = 32u;
            Workspace dws_hk(StreamDecoder::required_workspace_bytes(cfg_hk));
            Workspace dscr_hk(StreamDecoder::required_scratch_bytes(cfg_hk));
            StreamDecoder dec_hk;
            REQUIRE(is_ok(dec_hk.reset(cfg_hk, dws_hk)));
            std::vector<uint8_t> z_wire(wire, 0u);
            for (uint32_t k = 0u; k < 8u; ++k) {
                RepairHeader hr = h;
                hr.win_start = 0u;
                hr.win_end_exclusive = 12u;
                hr.repair_coord = c0 + k;
                const uint8_t* wp = (k == 0u) ? bad_wire.data() : z_wire.data();
                REQUIRE(is_ok(dec_hk.add_repair_packet(hr, wp, wire, dscr_hk)));
            }
            for (uint32_t k = 0u; k < 8u; ++k) {
                RepairHeader hr = h;
                hr.win_start = 5u;
                hr.win_end_exclusive = 17u;
                hr.repair_coord = c0 + 16u + k;
                REQUIRE(is_ok(dec_hk.add_repair_packet(hr, z_wire.data(), wire, dscr_hk)));
            }
            REQUIRE(dec_hk.active_equation_count() == 16u);
            REQUIRE(dec_hk.add_source_packet(6u, zero_src.data(), dscr_hk) == Status::InvalidArgument);
            REQUIRE(dec_hk.active_equation_count() == 0u);
            REQUIRE(is_ok(dec_hk.add_source_packet(500u, zero_src.data(), dscr_hk)));
            REQUIRE(dec_hk.has_source_packet(500u));
        }
    }

    // ------------------------------------------------------------------------
    // 15b. BUG-05 [P1]: Wide multi-window staircase (W=16, history=4 -> 62 pkts
    //      > W=16) MUST solve 62/62 bit-exact via ephemeral RREF up to ring_cap!
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 16u;
        cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;
        cfg.parity_field = field;
        cfg.decoder_history_windows = 4u;
        const uint64_t salt = 0xB050000100000000ull ^ static_cast<uint64_t>(field);
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        // Small-W persistent workspace MUST NOT bloat (`prref_col_cap` stays capped at W=16!).
        REQUIRE(StreamDecoder::required_workspace_bytes(cfg) < size_t{512u} * 1024u);

        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(
            cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        const uint32_t X =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
        std::vector<uint8_t> rw;
        RepairHeader rh{};
        std::vector<RepairHeader> batch_h;
        std::vector<std::vector<uint8_t>> batch_w;
        batch_h.reserve(62u);
        batch_w.reserve(62u);
        // Exact bug_hunt_B2 62-unknown staircase: [0,2)@(X^1), 60 triples [i,i+3)@X, [60,62)@(X^1)
        synth_repair(0u, 2u, X ^ 1u, field, cfg.packet_bytes, salt, rw, rh);
        batch_h.push_back(rh);
        batch_w.push_back(rw);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        for (uint64_t i = 0u; i < 60u; ++i) {
            synth_repair(i, i + 3u, X, field, cfg.packet_bytes, salt, rw, rh);
            batch_h.push_back(rh);
            batch_w.push_back(rw);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        }
        REQUIRE(rec.seqs.empty());  // 61 equations on 62 unknowns -> rank 61, 0 singletons!
        synth_repair(60u, 62u, X ^ 1u, field, cfg.packet_bytes, salt, rw, rh);
        batch_h.push_back(rh);
        batch_w.push_back(rw);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(rec.seqs.size() == 62u);
        REQUIRE(dec.active_equation_count() == 0u);
        for (uint64_t s = 0u; s < 62u; ++s) {
            REQUIRE(dec.has_source_packet(s));
        }

        // Single-call 62-repair `add_repair_batch` witness (`#1696` P2-2):
        rec.seqs.clear();
        dws.reset();
        REQUIRE(is_ok(dec.reset(
            cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
        std::vector<const uint8_t*> bptrs(62u);
        std::vector<size_t> bsizes(62u);
        for (size_t k = 0u; k < 62u; ++k) {
            bptrs[k] = batch_w[k].data();
            bsizes[k] = batch_w[k].size();
        }
        REQUIRE(is_ok(dec.add_repair_batch(
            batch_h.data(), bptrs.data(), bsizes.data(), 62u, dscr)));
        REQUIRE(rec.seqs.size() == 62u);
        REQUIRE(dec.active_equation_count() == 0u);
        for (uint64_t s = 0u; s < 62u; ++s) {
            REQUIRE(dec.has_source_packet(s));
        }
    }

    // ------------------------------------------------------------------------
    // 15c. BUG-06 [P1]: Dependent equation MUST NOT be retired when any
    //      supporting basis row has a strictly earlier `first_unknown`!
    //      (Exact persistent RREF witness + wide ephemeral RREF witness!)
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        // (i) Exact bug_hunt_B2 witness (persistent RREF):
        //     A=[0,3)@c0, B=[0,3)@(c0^3), C=[1,3)@3 -> C is linearly dependent on {A,B}
        //     (since x_A=0x8000, x_B=0x8003, x_C=0x0003? Use exact GF16/GF32 rank-2 triple
        //     on {0,1,2} where A,B cover [0,3) and C covers [1,3) with x_C = x_A ^ x_B ^ y(0)
        //     or simpler: exact bug_hunt_B2 witness for GF16 and general rank-2 witness for GF32!)
        {
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;
            cfg.parity_field = field;
            const uint64_t salt = 0xB060000100000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            // Construct A=[0,3)@xA, B=[0,3)@xB, C=[1,3)@xC linearly dependent!
            // Row A: [1/(xA^y0), 1/(xA^y1), 1/(xA^y2)]
            // Row B: [1/(xB^y0), 1/(xB^y1), 1/(xB^y2)]
            // Eliminate col 0: (xA^y0)*A ^ (xB^y0)*B has entries at j in {1,2}:
            //   (xA^y0)/(xA^yj) ^ (xB^y0)/(xB^yj)
            //   = (xA^xB)*(yj^y0) / ((xA^yj)*(xB^yj))
            // That's proportional to [1/(xC^y1), 1/(xC^y2)] iff
            //   ((y1^y0)/((xA^y1)*(xB^y1))) / ((y2^y0)/((xA^y2)*(xB^y2))) == (xC^y2)/(xC^y1)!
            // For y0=omega(0)=0, y1=omega(1)=1, y2=omega(2)=2:
            //   For GF16: exact bug_hunt_B2 coords xA=0x8000, xB=0x8003, xC=0x0003!
            //   Verify algebraically for both GF16 and GF32 using the exact same omega coords:
            const uint32_t cA = 0x8000u;
            const uint32_t cB = 0x8003u;
            const uint32_t cC = 0x0003u;
            std::vector<uint8_t> wA, wB, wC;
            RepairHeader hA{}, hB{}, hC{};
            synth_repair(0u, 3u, cA, field, cfg.packet_bytes, salt, wA, hA);
            synth_repair(0u, 3u, cB, field, cfg.packet_bytes, salt, wB, hB);
            synth_repair(1u, 3u, cC, field, cfg.packet_bytes, salt, wC, hC);
            REQUIRE(is_ok(dec.add_repair_packet(hA, wA.data(), wA.size(), dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(hB, wB.data(), wB.size(), dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(hC, wC.data(), wC.size(), dscr)));
            // BUG-06: C depends on A,B whose first_unknown=0 < C's first_unknown=1 -> MUST stay!
            REQUIRE(dec.active_equation_count() == 3u);

            // Advance horizon to 256 (`ring_cap=256 -> new_min=1`): evicts A and B (referencing 0),
            // while C ([1,3)) SURVIVES!
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            fill_packet(256u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(256u, pkt.data(), dscr)));
            REQUIRE(dec.active_equation_count() == 1u);

            // Deliver source 1 -> surviving C peels to recover seq 2 bit-exact!
            fill_packet(1u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(1u, pkt.data(), dscr)));
            REQUIRE(dec.has_source_packet(2u));
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 2u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // (ii) Genuine Ephemeral RREF (`E = 19 > prref_col_cap = 16`, ZERO core peeling since
        //      every column in `[0..19)` has degree >= 2!): dependent `C=[1,3)@3` MUST NOT be
        //      retired at `D:6210-6213`, survives eviction of seq 0, and recovers seq 2 bit-exact!
        {
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;
            cfg.parity_field = field;
            const uint64_t salt = 0xB060000200000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            const uint32_t cBase =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            std::vector<uint8_t> rw;
            RepairHeader rh{};
            // Every unknown in `[0..19)` has degree >= 2 -> unpeelable 19-col ephemeral RREF!
            synth_repair(0u, 3u, 0x8000u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(0u, 3u, 0x8003u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(2u, 18u, cBase + 16u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(2u, 18u, cBase + 17u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(3u, 19u, cBase + 32u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            synth_repair(3u, 19u, cBase + 33u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            // Dependent C=[1,3)@3 inside this genuine 19-col ephemeral-RREF component!
            synth_repair(1u, 3u, 0x0003u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(dec.active_equation_count() == 7u);
            // Evict seq 0 -> A & B expire, C survives -> feed seq 1 -> recovers seq 2!
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            fill_packet(256u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(256u, pkt.data(), dscr)));
            fill_packet(1u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(1u, pkt.data(), dscr)));
            REQUIRE(dec.has_source_packet(2u));
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 2u);
        }

        // (iii) Same-coord shared-`col_hi` BUG-06 safeguard (`:8736`) AND `#1695` P0-1 shared-`col_lo`
        //       three-equation rewrite `[0,2), [0,5), [2,4)` regression!
        {
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;
            cfg.parity_field = field;
            const uint64_t salt = 0xB060000300000000ull ^ static_cast<uint64_t>(field);
            const uint32_t cBase =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            std::vector<uint8_t> w0, w1, w2;
            RepairHeader h0{}, h1{}, h2{};
            // `#1695` P0-1: `[0,2)@cBase`, `[0,5)@cBase`, `[2,4)@cBase` -> `B^=A -> [2,5)`, restarts
            // & re-sorts, `B^=C -> [4,5)` deg-1 -> recovers `seq = 4` bit-exact (zero OOB / deg wrap)!
            synth_repair(0u, 2u, cBase, field, cfg.packet_bytes, salt, w0, h0);
            synth_repair(0u, 5u, cBase, field, cfg.packet_bytes, salt, w1, h1);
            synth_repair(2u, 4u, cBase, field, cfg.packet_bytes, salt, w2, h2);
            const RepairHeader bh_p0[3] = {h0, h1, h2};
            const uint8_t* bp_p0[3] = {w0.data(), w1.data(), w2.data()};
            const size_t bs_p0[3] = {w0.size(), w1.size(), w2.size()};
            REQUIRE(is_ok(dec.add_repair_batch(bh_p0, bp_p0, bs_p0, 3u, dscr)));
            REQUIRE(dec.has_source_packet(4u));
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 4u);
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            fill_packet(0u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(0u, pkt.data(), dscr)));
            fill_packet(2u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(2u, pkt.data(), dscr)));
            REQUIRE(dec.has_source_packet(1u) && dec.has_source_packet(3u));
            REQUIRE(dec.active_equation_count() == 0u);

            // `:8736` shared-`col_hi`: committed `A=[0,5)@cBase` + tentative `B=[2,5)@cBase` ->
            // MUST NOT move `B`'s `first_unknown` earlier to 0 -> evict seq 0 -> `B` survives!
            rec.seqs.clear();
            dws.reset();
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            synth_repair(0u, 5u, cBase, field, cfg.packet_bytes, salt, w0, h0);
            synth_repair(2u, 5u, cBase, field, cfg.packet_bytes, salt, w1, h1);
            REQUIRE(is_ok(dec.add_repair_packet(h0, w0.data(), w0.size(), dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), w1.size(), dscr)));
            REQUIRE(dec.active_equation_count() == 2u);
            fill_packet(256u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(256u, pkt.data(), dscr)));
            REQUIRE(dec.active_equation_count() == 1u);  // A expired, B=[2,5) survived!
            fill_packet(2u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(2u, pkt.data(), dscr)));
            fill_packet(3u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(3u, pkt.data(), dscr)));
            REQUIRE(dec.has_source_packet(4u));
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 4u);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // (iv) Wide Multi-Block Schur (`sE = 1026 > rref_limit = 1024`, `:7085-7126` `#1695` P1-5 &
        //      `#1696` P1-2): `R_1` = 1023 rows on `[2, 1026)` (`D = 1023`, `k_2 = 3`) + `R_2` =
        //      rank-2 `{A=[0,3)@0x8000, B=[0,3)@0x8003, C=[1,3)@0x0003}`. `r1_min_first_unk = 2 >= 1`
        //      passes `:7103` directly into the `:7114` `R_2` earlier-basis loop -> `C` is NOT
        //      retired, survives eviction of seq 0 (`add_source_packet(2048)`), and recovers seq 2!
        {
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 2u;  // ring_cap = 2048, rref_limit = 1024!
            cfg.decoder_max_active_repairs = 1100u;
            const uint64_t salt = 0xB060000400000000ull ^ static_cast<uint64_t>(field);
            const uint32_t cBase =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            // Pre-compute fast 2/4-byte repair wires for `R_1` on `[2, 1026)` (`1023` distinct coords)
            // using `StreamEncoder` (100x faster than O(W^2) scalar oracle for 1023 rows!):
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 1026u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            const size_t wire = enc.repair_wire_bytes();
            // Batch-admit 1023 repairs on `[2, 1026)` (pure MDS O(1) wait bypass!):
            std::vector<RepairHeader> r1_h(1023u);
            std::vector<std::vector<uint8_t>> r1_w(1023u, std::vector<uint8_t>(wire));
            std::vector<const uint8_t*> r1_p(1023u);
            std::vector<size_t> r1_s(1023u, wire);
            for (uint32_t k = 0u; k < 1023u; ++k) {
                REQUIRE(is_ok(enc.emit_repair(r1_w[k].data(), &r1_h[k], escr)));
                REQUIRE(r1_h[k].win_start == 2u && r1_h[k].win_end_exclusive == 1026u);
                r1_p[k] = r1_w[k].data();
            }
            REQUIRE(is_ok(dec.add_repair_batch(r1_h.data(), r1_p.data(), r1_s.data(), 1023u, dscr)));
            REQUIRE(dec.active_equation_count() == 1023u);
            // Add `{A, B, C}` linking `[0..3)` into the 1026-unknown Schur component (`cBase` unused):
            (void)cBase;
            std::vector<uint8_t> wA, wB, wC;
            RepairHeader hA{}, hB{}, hC{};
            synth_repair(0u, 3u, 0x8000u, field, cfg.packet_bytes, salt, wA, hA);
            synth_repair(0u, 3u, 0x8003u, field, cfg.packet_bytes, salt, wB, hB);
            synth_repair(1u, 3u, 0x0003u, field, cfg.packet_bytes, salt, wC, hC);
            REQUIRE(is_ok(dec.add_repair_packet(hA, wA.data(), wA.size(), dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(hB, wB.data(), wB.size(), dscr)));
            // Adding `C` runs `run_wide_hall_scan` (holds via RREF BUG-06) -> `run_wide_multi_schur`
            // -> `run_multi_schur_cauchy_rref` (`D=1023, k_2=3`): `C` MUST NOT be retired!
            REQUIRE(is_ok(dec.add_repair_packet(hC, wC.data(), wC.size(), dscr)));
            REQUIRE(dec.active_equation_count() == 1026u);
            // Evict seq 0 (`ring_cap = 2048 -> seq 2048 sets new_min = 1`): A & B expire, C survives!
            fill_packet(2048u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(2048u, pkt.data(), dscr)));
            REQUIRE(dec.active_equation_count() == 1024u);  // 1023 R_1 + surviving C!
            fill_packet(1u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(1u, pkt.data(), dscr)));
            REQUIRE(dec.has_source_packet(2u));
            REQUIRE(rec.seqs.size() >= 1u && rec.seqs[0] == 2u);
        }
    }

    // ------------------------------------------------------------------------
    // 15d. BUG-17 / 7B1-P2-02: Strict `kStreamMaxSequence` enforcement with
    //      zero state/stats/retention/FIFO mutation on OOB rejection (`#1695` P1-6)!
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = 32u;
        cfg.parity_field = field;
        const uint64_t salt = 0xB170000100000000ull ^ static_cast<uint64_t>(field);
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(
            cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

        std::vector<uint8_t> pkt(cfg.packet_bytes);
        const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
        std::vector<uint8_t> rw(wire, 0u);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        // Seed retained source `0`, recovered FIFO entry `1`, AND live active equation `[2, 4)`!
        fill_packet(0u, salt, pkt.data(), cfg.packet_bytes);
        REQUIRE(is_ok(dec.add_source_packet(0u, pkt.data(), dscr)));
        RepairHeader rh{};
        synth_repair(0u, 2u, c0, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), wire, dscr)));
        REQUIRE(dec.has_source_packet(1u) && dec.pending_recovered_count() == 1u);
        synth_repair(2u, 4u, c0 + 1u, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), wire, dscr)));
        REQUIRE(dec.active_equation_count() == 1u);

        const StreamDecoderStats st_before = dec.stats();
        const size_t fifo_before = dec.pending_recovered_count();
        const std::vector<uint64_t> rec_before = rec.seqs;

        REQUIRE(dec.add_source_packet(kStreamMaxSequence + 1u, pkt.data(), dscr) ==
                Status::InvalidArgument);
        REQUIRE(dec.add_source_packet(std::numeric_limits<uint64_t>::max(), pkt.data(), dscr) ==
                Status::InvalidArgument);

        RepairHeader h_oob{};
        h_oob.win_start = kStreamMaxSequence;
        h_oob.win_end_exclusive = kStreamMaxSequence + 2u;
        h_oob.repair_coord = c0;
        h_oob.flags = (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : 0u;
        REQUIRE(dec.add_repair_packet(h_oob, rw.data(), wire, dscr) == Status::InvalidArgument);

        // Verify ZERO state mutation across ALL stats fields, callbacks, retained payloads, FIFO,
        // active eqs, AND follow-up recovery (`#1741` P1-3)!
        const StreamDecoderStats st_after = dec.stats();
        REQUIRE(std::memcmp(&st_after, &st_before, sizeof(StreamDecoderStats)) == 0);
        REQUIRE(rec.seqs == rec_before);
        REQUIRE(dec.pending_recovered_count() == fifo_before);
        REQUIRE(dec.active_equation_count() == 1u);
        std::vector<uint8_t> got(cfg.packet_bytes), exp(cfg.packet_bytes);
        for (uint64_t s : {uint64_t{0u}, uint64_t{1u}}) {
            fill_packet(s, salt, exp.data(), cfg.packet_bytes);
            REQUIRE(dec.has_source_packet(s));
            REQUIRE(is_ok(dec.copy_source_packet(s, got.data())));
            REQUIRE(got == exp);
        }
        uint64_t pop_seq = 0u;
        std::fill(got.begin(), got.end(), uint8_t{0xA5u});
        REQUIRE(dec.pop_recovered(&pop_seq, got.data()));
        fill_packet(1u, salt, exp.data(), cfg.packet_bytes);
        REQUIRE(pop_seq == 1u && got == exp);
        REQUIRE(dec.pending_recovered_count() == 0u);

        fill_packet(2u, salt, pkt.data(), cfg.packet_bytes);
        REQUIRE(is_ok(dec.add_source_packet(2u, pkt.data(), dscr)));
        REQUIRE(dec.has_source_packet(3u));
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(rec.seqs.size() == 2u && rec.seqs[0] == 1u && rec.seqs[1] == 3u);
        fill_packet(3u, salt, exp.data(), cfg.packet_bytes);
        REQUIRE(is_ok(dec.copy_source_packet(3u, got.data())));
        REQUIRE(got == exp);
        std::fill(got.begin(), got.end(), uint8_t{0x5Au});
        REQUIRE(dec.pop_recovered(&pop_seq, got.data()));
        REQUIRE(pop_seq == 3u && got == exp);
        REQUIRE(dec.pending_recovered_count() == 0u);

        // Exact max legal sequence `kStreamMaxSequence` (`win_end == kStreamMaxSequence + 1`) succeeds!
        REQUIRE(is_ok(dec.add_source_packet(kStreamMaxSequence, pkt.data(), dscr)));
        REQUIRE(dec.has_source_packet(kStreamMaxSequence));
    }

    // ------------------------------------------------------------------------
    // 15e. Item 1: Cold-Singleton Direct-Cauchy Positive & Negative Witnesses
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (uint32_t W : {64u, 128u, 256u, 1024u}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = W;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            const uint64_t salt =
                0xC410000100000000ull ^ (uint64_t{W} << 8u) ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            std::vector<uint8_t> pkt(cfg.packet_bytes), rbuf(enc.repair_wire_bytes());
            const uint64_t drop_s = W / 2u;
            for (uint64_t s = 0u; s < W; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s != drop_s) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            RepairHeader h{};
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), rbuf.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);
            REQUIRE(dec.stats().stage1_chunk_cancellations == 0u);
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == drop_s);
            REQUIRE(dec.active_equation_count() == 0u);
        }

        // Negative controls for Item 1: (a) deg_hint == 2, (b) same_coset_hint == 2,
        // (c) second singleton on same coset slot_q < 15 warms Stage 1/2, (d) warm leaf blocks Item 1,
        // and positive dead-lane check: cold slot_q == 15 DOES take Item 1!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 256u;
            cfg.parity_field = field;
            const uint64_t salt = 0xC410000200000000ull ^ static_cast<uint64_t>(field);
            const uint32_t c0 =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            std::vector<uint8_t> pkt(cfg.packet_bytes), rw, rw2;
            RepairHeader rh{}, rh2{};
            for (uint64_t s = 0u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                if (s != 10u && s != 11u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            // (a) deg == 2 -> MUST NOT use Item 1!
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 256u, c0, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 15u);

            // (b) Deliver 10 (recovers 11 via committed c0 eq), then send genuine `deg_hint == 1`
            // probe on `[1, 257)` (256 missing) on fresh coset `c0 + 16u` overlapping warm IFFT4
            // leaves `[16..256)` -> MUST NOT use Item 1 (`#1695` P1-7)!
            fill_packet(10u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(10u, pkt.data(), dscr)));
            REQUIRE(dec.has_source_packet(11u));
            detail::stream_decoder_diag_reset();
            synth_repair(1u, 257u, c0 + 16u, field, cfg.packet_bytes, salt, rw2, rh2);
            REQUIRE(is_ok(dec.add_repair_packet(rh2, rw2.data(), rw2.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 0u);
            REQUIRE(dec.has_source_packet(256u));

            // (b2) Partial-overlap & disjoint-leaf warm-IFFT4 probes (`#1695` P1-1):
            // warm leaves 0 `[0..16)` & 1 `[16..32)` via `[0, 32)` (`g_size == 32 >= 32` ->
            // `kDiagLeafIfftTransforms == 2u`), leave `32` missing, send `[31, 33)` (`deg_hint == 1`,
            // intersects warm leaf 1 ONLY at seq 31) on fresh coset `c0 + 48u` -> MUST NOT use Item 1
            // (projects leaf 1 without reverting, leaving both leaves warm!); then send disjoint
            // `[64, 80)` (missing `79`) on fresh coset `c0 + 64u` while leaf 0 is STILL IFFT4 -> MUST take Item 1!
            StreamConfig cfg_b2 = cfg;
            cfg_b2.verify_wire_consistency = true;
            dws.reset();
            REQUIRE(is_ok(dec.reset(
                cfg_b2, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            rec.seqs.clear();
            for (uint64_t s = 0u; s < 32u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 32u, c0 + 32u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 2u);
            detail::stream_decoder_diag_reset();
            synth_repair(31u, 33u, c0 + 48u, field, cfg.packet_bytes, salt, rw2, rh2);
            REQUIRE(is_ok(dec.add_repair_packet(rh2, rw2.data(), rw2.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 0u);
            REQUIRE(dec.has_source_packet(32u));
            for (uint64_t s = 64u; s < 79u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            detail::stream_decoder_diag_reset();
            synth_repair(64u, 80u, c0 + 64u, field, cfg.packet_bytes, salt, rw2, rh2);
            REQUIRE(is_ok(dec.add_repair_packet(rh2, rw2.data(), rw2.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 0u);
            REQUIRE(dec.has_source_packet(79u));
            // Confirm leaves 0 & 1 genuinely remained in-place `IFFT4` throughout (`#1741` P2-2)!
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 32u, c0 + 80u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) == 2u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 0u);

            // (b3) Cold 2-repair same-coset singleton batch (`same_coset_hint == 2`, `#1695` P1-7):
            // drop `0` and `256` -> `[0,256)@c0` & `[1,257)@c0+1` both `deg == 1` in ONE batch ->
            // `same_coset_hint == 2` suppresses Item 1 (`kDiagColdSingletonDirect == 0u`)!
            dws.reset();
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            rec.seqs.clear();
            for (uint64_t s = 1u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            synth_repair(0u, 256u, c0 + 0u, field, cfg.packet_bytes, salt, rw, rh);
            synth_repair(1u, 257u, c0 + 1u, field, cfg.packet_bytes, salt, rw2, rh2);
            const RepairHeader bh_sc[2] = {rh, rh2};
            const uint8_t* bp_sc[2] = {rw.data(), rw2.data()};
            const size_t bs_sc[2] = {rw.size(), rw2.size()};
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_batch(bh_sc, bp_sc, bs_sc, 2u, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 0u);
            REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(256u));

            // (b4) Odd-`S` (`S=3` GF16 / `S=5` GF32) corrupted-padding rejection on Item 1 (`#1696` P2-2):
            {
                StreamConfig cfg_pad{};
                cfg_pad.window_size = 256u;
                cfg_pad.packet_bytes = (field == StreamParityField::GF32) ? 5u : 3u;
                cfg_pad.parity_field = field;
                Workspace dws_p(StreamDecoder::required_workspace_bytes(cfg_pad));
                Workspace dscr_p(StreamDecoder::required_scratch_bytes(cfg_pad));
                RecoveryRecorder rec_p{salt, cfg_pad.packet_bytes, {}, {}};
                StreamDecoder dec_p;
                REQUIRE(is_ok(dec_p.reset(
                    cfg_pad, dws_p, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_p))));
                std::vector<uint8_t> zp(cfg_pad.packet_bytes, 0u);
                for (uint64_t s = 0u; s < 256u; ++s) {
                    if (s != 1u) {
                        REQUIRE(is_ok(dec_p.add_source_packet(s, zp.data(), dscr_p)));
                    }
                }
                const size_t w_p = stream_repair_wire_bytes(cfg_pad.packet_bytes, field);
                std::vector<uint8_t> bad_p(w_p, 0u);
                bad_p[stream_plane_bytes(cfg_pad.packet_bytes, field) - 1u] = 1u;
                RepairHeader hp{};
                hp.win_start = 0u;
                hp.win_end_exclusive = 256u;
                hp.repair_coord = c0;
                hp.flags = (field == StreamParityField::GF32) ? kRepairFlagParityGf32 : 0u;
                detail::stream_decoder_diag_reset();
                REQUIRE(dec_p.add_repair_packet(hp, bad_p.data(), w_p, dscr_p) ==
                        Status::InvalidArgument);
                REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 1u);
                REQUIRE(rec_p.seqs.empty() && !dec_p.has_source_packet(1u));
            }

            // (c) Fresh cold decoder: 2nd singleton in SAME coset at slot_q=1 MUST NOT use Item 1
            // (warms coset), while cold dead final lane slot_q=15 on a fresh coset DOES!
            dws.reset();
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            rec.seqs.clear();
            for (uint64_t s = 0u; s < 258u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                if (s != 255u && s != 256u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            // 1st cold singleton on c0 (slot_q=0): Item 1 fires!
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 256u, c0 + 0u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 1u);
            REQUIRE(dec.has_source_packet(255u));
            // 2nd singleton on SAME c0 (slot_q=1): cold_direct_gamma == c0 -> warms Stage 1/2!
            detail::stream_decoder_diag_reset();
            synth_repair(1u, 257u, c0 + 1u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 0u);
            REQUIRE(dec.has_source_packet(256u));

            // Fresh cold decoder at dead final lane slot_q == 15: Item 1 fires twice!
            dws.reset();
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            rec.seqs.clear();
            for (uint64_t s = 0u; s < 257u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                if (s != 255u && s != 256u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 256u, c0 + 14u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 1u);
            detail::stream_decoder_diag_reset();
            synth_repair(1u, 257u, c0 + 15u, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 1u);
            REQUIRE(rec.seqs.size() == 2u);
        }
    }

    // ------------------------------------------------------------------------
    // 15f. Item 2 (`#1705`): Trust-Transport Default (`verify_wire_consistency = false`)
    //      & Opt-In Strict Verification (Config, Live Toggle, Persistence Across `reset()`,
    //      Callback Reentrancy, AND Fail-Closed Safety Checks!)
    // ------------------------------------------------------------------------
    {
        // Uninitialized decoder rejects live toggle.
        StreamDecoder uninit_dec;
        REQUIRE(!uninit_dec.verify_wire_consistency());
        REQUIRE(uninit_dec.set_verify_wire_consistency(true) == Status::InvalidArgument);
    }
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        ScopedDecoderDiag diag_guard;
        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = (field == StreamParityField::GF32) ? 5u : 3u;
        cfg.parity_field = field;
        REQUIRE(!cfg.verify_wire_consistency);  // Default MUST be false (trust transport)!
        const uint64_t salt = 0xC420000100000000ull ^ static_cast<uint64_t>(field);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dws)));
        REQUIRE(!dec.verify_wire_consistency());

        std::vector<uint8_t> pkt(cfg.packet_bytes), rw, rw_bad;
        RepairHeader rh{};
        for (uint64_t s = 0u; s < 64u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
        }
        synth_repair(0u, 64u, c0, field, cfg.packet_bytes, salt, rw, rh);
        rw_bad = rw;
        rw_bad[0] ^= 0xFFu;

        // Default `verify_wire_consistency == false`: redundant all-known repair drops in O(1)!
        const uint64_t s1_before = dec.stats().stage1_chunk_cancellations;
        const uint64_t s2_before = dec.stats().stage2_chunk_cancellations;
        detail::stream_decoder_diag_reset();
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw_bad.data(), rw_bad.size(), dscr)));
        REQUIRE(dec.stats().stage1_chunk_cancellations == s1_before);
        REQUIRE(dec.stats().stage2_chunk_cancellations == s2_before);
        REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 0u);
        REQUIRE(detail::stream_decoder_diag_get(kDiagTinyDirectCauchy) == 0u);

        // ALWAYS-ON FAIL-CLOSED SAFETY CHECKS STILL ENFORCED UNDER DEFAULT `false`:
        // 1) Wrong repair wire length -> InvalidSize
        REQUIRE(dec.add_repair_packet(rh, rw_bad.data(), rw_bad.size() - 1u, dscr) ==
                Status::InvalidSize);
        // 2) Non-zero empty-window repair -> InvalidArgument
        RepairHeader h_empty = rh;
        h_empty.win_end_exclusive = h_empty.win_start;
        REQUIRE(dec.add_repair_packet(h_empty, rw_bad.data(), rw_bad.size(), dscr) ==
                Status::InvalidArgument);
        // 3) Invalid header flags -> InvalidArgument
        RepairHeader h_badflag = rh;
        h_badflag.flags = 0x80u;
        REQUIRE(dec.add_repair_packet(h_badflag, rw_bad.data(), rw_bad.size(), dscr) ==
                Status::InvalidArgument);
        // 4) Odd-`S` zero-padding violation on recovered packet -> ALWAYS InvalidArgument!
        {
            const size_t w_sz = stream_repair_wire_bytes(cfg.packet_bytes, field);
            std::vector<uint8_t> bad_pad_w(w_sz, 0u);
            bad_pad_w[stream_plane_bytes(cfg.packet_bytes, field) - 1u] = 1u;
            RepairHeader h_pad{};
            h_pad.win_start = 64u;
            h_pad.win_end_exclusive = 65u;
            h_pad.repair_coord = c0 + 10u;
            h_pad.flags = stream_parity_field_flags(field);
            REQUIRE(dec.add_repair_packet(h_pad, bad_pad_w.data(), w_sz, dscr) ==
                    Status::InvalidArgument);
            REQUIRE(!dec.has_source_packet(64u));
        }

        // WAVE C-4.5 `1A`: Retained duplicate source under default `false` drops in O(1)
        // (`Status::Ok`, 0 `source_received` bump, retained bytes bit-exact) vs `true` rejects!
        {
            std::vector<uint8_t> bad_src = pkt;
            bad_src[0] ^= 0x01u;
            const uint64_t sr_before = dec.stats().source_received;
            REQUIRE(is_ok(dec.add_source_packet(63u, bad_src.data(), dscr)));
            REQUIRE(dec.stats().source_received == sr_before);
            std::vector<uint8_t> got63(cfg.packet_bytes, 0u);
            REQUIRE(is_ok(dec.copy_source_packet(63u, got63.data())));
            REQUIRE(got63 == pkt);

            REQUIRE(is_ok(dec.set_verify_wire_consistency(true)));
            REQUIRE(dec.add_source_packet(63u, bad_src.data(), dscr) == Status::InvalidArgument);
            REQUIRE(is_ok(dec.add_source_packet(63u, pkt.data(), dscr)));
            REQUIRE(is_ok(dec.set_verify_wire_consistency(false)));
        }

        // WAVE C-4.5 `1A` on IN-PLACE `IFFT4` LEAF (`W=256, S=1408`):
        // Default `false` returns `Status::Ok` with 0 leaf reversions & 0 `source_received` bump;
        // Opt-in `true` rejects conflicting duplicate with 0 leaf reversions!
        {
            StreamConfig icfg{};
            icfg.window_size = 256u;
            icfg.packet_bytes = 1408u;
            icfg.parity_field = field;
            Workspace iws(StreamDecoder::required_workspace_bytes(icfg));
            Workspace iscr(StreamDecoder::required_scratch_bytes(icfg));
            StreamDecoder idec;
            REQUIRE(is_ok(idec.reset(icfg, iws)));
            std::vector<uint8_t> ipkt(icfg.packet_bytes), irw;
            RepairHeader irh{};
            for (uint64_t s = 0u; s < 256u; ++s) {
                fill_packet(s, salt, ipkt.data(), icfg.packet_bytes);
                if (s != 255u) {
                    REQUIRE(is_ok(idec.add_source_packet(s, ipkt.data(), iscr)));
                }
            }
            // Warm leaves `[0..14]` to in-place `IFFT4` via deg-2 repair (leave 254..255 missing ->
            // instead warm `[0..256)` via verify=true known repair so ALL 16 leaves are IFFT4!).
            fill_packet(255u, salt, ipkt.data(), icfg.packet_bytes);
            REQUIRE(is_ok(idec.add_source_packet(255u, ipkt.data(), iscr)));
            REQUIRE(is_ok(idec.set_verify_wire_consistency(true)));
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 256u, c0, field, icfg.packet_bytes, salt, irw, irh);
            REQUIRE(is_ok(idec.add_repair_packet(irh, irw.data(), irw.size(), iscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 16u);
            REQUIRE(is_ok(idec.set_verify_wire_consistency(false)));

            fill_packet(17u, salt, ipkt.data(), icfg.packet_bytes);
            std::vector<uint8_t> iforged = ipkt;
            iforged[700] ^= 0xA5u;
            const uint64_t sr_iff = idec.stats().source_received;
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(idec.add_source_packet(17u, iforged.data(), iscr)));
            REQUIRE(idec.stats().source_received == sr_iff);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 0u);
            std::vector<uint8_t> igot(icfg.packet_bytes, 0u);
            REQUIRE(is_ok(idec.copy_source_packet(17u, igot.data())));
            REQUIRE(igot == ipkt);

            REQUIRE(is_ok(idec.set_verify_wire_consistency(true)));
            detail::stream_decoder_diag_reset();
            REQUIRE(idec.add_source_packet(17u, iforged.data(), iscr) == Status::InvalidArgument);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 0u);
        }

        // WAVE C-4.5 `3A` Active duplicate repair + `1B` outer-equation surplus check:
        // (5) Duplicate active equation on `[10, 66)`: under `false` drops in O(1) (`Status::Ok`),
        //     under `true` rejects with `InvalidArgument`!
        std::vector<uint8_t> rw_act, rw_act_bad;
        RepairHeader h_act{};
        synth_repair(10u, 66u, c0 + 1u, field, cfg.packet_bytes, salt, rw_act, h_act);
        rw_act_bad = rw_act;
        rw_act_bad[0] ^= 0x55u;
        REQUIRE(is_ok(dec.add_repair_packet(h_act, rw_act.data(), rw_act.size(), dscr)));
        REQUIRE(dec.active_equation_count() == 1u);
        REQUIRE(is_ok(dec.add_repair_packet(h_act, rw_act_bad.data(), rw_act_bad.size(), dscr)));
        REQUIRE(dec.active_equation_count() == 1u);
        REQUIRE(is_ok(dec.set_verify_wire_consistency(true)));
        REQUIRE(dec.add_repair_packet(h_act, rw_act_bad.data(), rw_act_bad.size(), dscr) ==
                Status::InvalidArgument);
        REQUIRE(is_ok(dec.set_verify_wire_consistency(false)));

        // (6) `1B` Outer deg-0 equation in `verify_candidates_before_commit` (`false` vs `true`):
        //     Pick 3 coords sorted in `x_elem` order `c_lo0 < c_lo1 < c_hi`: Stage 3b selects
        //     `{c_lo0, c_lo1}` to solve `{0, 1}` leaving `c_hi` as an unmarked outer surplus row.
        //     Under `false`: corrupted `c_hi` is NOT checked (`kDiagVerifyOuterEqChecked == 0`),
        //     honest `{0, 1}` recover bit-exact and `c_hi` retires cleanly!
        //     Under `true`: corrupted `c_hi` IS checked (`kDiagVerifyOuterEqChecked == 1`,
        //     `kDiagVerifyOuterEqReject == 1`) and rejects with `InvalidArgument`!
        {
            uint32_t cs[3] = {c0 + 2u, c0 + 3u, c0 + 4u};
            auto xe = [&](uint32_t c) noexcept -> uint32_t {
                return (field == StreamParityField::GF16)
                           ? static_cast<uint32_t>(omega16(static_cast<uint16_t>(c)))
                           : omega32(c);
            };
            std::sort(cs, cs + 3u, [&](uint32_t a, uint32_t b) noexcept { return xe(a) < xe(b); });
            std::vector<uint8_t> w0, w1, w2_bad;
            RepairHeader h0{}, h1{}, h2{};
            synth_repair(0u, 2u, cs[0], field, cfg.packet_bytes, salt, w0, h0);
            synth_repair(0u, 2u, cs[1], field, cfg.packet_bytes, salt, w1, h1);
            synth_repair(0u, 2u, cs[2], field, cfg.packet_bytes, salt, w2_bad, h2);
            w2_bad[0] ^= 0x77u;
            const RepairHeader bh3[3] = {h0, h1, h2};
            const uint8_t* bp3[3] = {w0.data(), w1.data(), w2_bad.data()};
            const size_t bs3[3] = {w0.size(), w1.size(), w2_bad.size()};

            for (bool mode_v : {false, true}) {
                StreamConfig mcfg = cfg;
                mcfg.verify_wire_consistency = mode_v;
                Workspace mws(StreamDecoder::required_workspace_bytes(mcfg));
                RecoveryRecorder mrec{salt, mcfg.packet_bytes, {}, {}};
                StreamDecoder mdec;
                REQUIRE(is_ok(mdec.reset(
                    mcfg, mws, StreamRecoverCallback(&RecoveryRecorder::callback, &mrec))));
                detail::stream_decoder_diag_reset();
                const Status st = mdec.add_repair_batch(bh3, bp3, bs3, 3u, dscr);
                if (!mode_v) {
                    REQUIRE(is_ok(st));
                    REQUIRE(detail::stream_decoder_diag_get(kDiagVerifyOuterEqChecked) == 0u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagVerifyOuterEqReject) == 0u);
                    std::sort(mrec.seqs.begin(), mrec.seqs.end());
                    REQUIRE(mrec.seqs == (std::vector<uint64_t>{0u, 1u}));
                    REQUIRE(mdec.active_equation_count() == 0u);
                } else {
                    REQUIRE(st == Status::InvalidArgument);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagVerifyOuterEqChecked) == 1u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagVerifyOuterEqReject) == 1u);
                    REQUIRE(mrec.seqs.empty());
                    REQUIRE(mdec.active_equation_count() == 0u);
                }
            }
        }

        // (7) `3A` RREF dependent row (`BUG-06` scalar basis-survival preserved under `false`!)
        //     + same-coord exact dup + same-coord 1-gap singleton extraction preserved under `false`!
        if (field == StreamParityField::GF16) {
            // Astra 3-row rank-2 staircase: h0=[0,2)@128, h1=[0,3)@132, h2=[1,3)@160 (later col_lo!).
            StreamConfig acfg{};
            acfg.window_size = 64u;
            acfg.packet_bytes = 19u;
            acfg.parity_field = StreamParityField::GF16;
            const uint16_t afl = stream_parity_field_flags(StreamParityField::GF16);
            RepairHeader ah0{0u, 2u, 0u, 128u, afl, 0u};
            RepairHeader ah1{0u, 3u, 1u, 132u, afl, 0u};
            RepairHeader ah2{1u, 3u, 2u, 160u, afl, 0u};
            std::vector<uint8_t> ar0, ar1, ar2, ar2_bad;
            compute_oracle_repair(ah0, acfg.packet_bytes, StreamParityField::GF16, salt, ar0);
            compute_oracle_repair(ah1, acfg.packet_bytes, StreamParityField::GF16, salt, ar1);
            compute_oracle_repair(ah2, acfg.packet_bytes, StreamParityField::GF16, salt, ar2);
            ar2_bad = ar2;
            ar2_bad[0] ^= 0xFFu;

            // Default `false`: corrupted dependent `ah2` skips payload dep-check AND STILL RETAINS
            // `ah2` (`active_equation_count() == 3u` -> `BUG-06` scalar basis-survival intact!).
            {
                Workspace aws(StreamDecoder::required_workspace_bytes(acfg));
                Workspace ascr(StreamDecoder::required_scratch_bytes(acfg));
                StreamDecoder adec;
                REQUIRE(is_ok(adec.reset(acfg, aws)));
                REQUIRE(is_ok(adec.add_repair_packet(ah0, ar0.data(), ar0.size(), ascr)));
                REQUIRE(is_ok(adec.add_repair_packet(ah1, ar1.data(), ar1.size(), ascr)));
                REQUIRE(is_ok(adec.add_repair_packet(ah2, ar2_bad.data(), ar2_bad.size(), ascr)));
                REQUIRE(adec.active_equation_count() == 3u);
            }
            // Opt-in `true`: rejects corrupted dependent `ah2`, leaving 2 active equations!
            {
                acfg.verify_wire_consistency = true;
                Workspace aws(StreamDecoder::required_workspace_bytes(acfg));
                Workspace ascr(StreamDecoder::required_scratch_bytes(acfg));
                StreamDecoder adec;
                REQUIRE(is_ok(adec.reset(acfg, aws)));
                REQUIRE(is_ok(adec.add_repair_packet(ah0, ar0.data(), ar0.size(), ascr)));
                REQUIRE(is_ok(adec.add_repair_packet(ah1, ar1.data(), ar1.size(), ascr)));
                REQUIRE(adec.add_repair_packet(ah2, ar2_bad.data(), ar2_bad.size(), ascr) ==
                        Status::InvalidArgument);
                REQUIRE(adec.active_equation_count() == 2u);
            }

            // Same-coord 1-gap triangle extraction MUST still fire under default `false`, while
            // same-coord exact-dup corruption is dropped in `false` and rejected in `true`!
            StreamConfig scfg{};
            scfg.window_size = 2049u;
            scfg.packet_bytes = 2u;
            scfg.parity_field = StreamParityField::GF16;
            Workspace sws(StreamDecoder::required_workspace_bytes(scfg));
            Workspace sscr(StreamDecoder::required_scratch_bytes(scfg));
            StreamDecoder sdec;
            REQUIRE(is_ok(sdec.reset(scfg, sws)));
            const uint16_t d1024 = 0x5A3Cu;
            const uint16_t w1024 = gf16_mul_log(
                d1024, gf16_inv_log(gf16_add(omega16(40000u), stream_source_elem_gf16(1024u))));
            const uint8_t w1024_b[2] = {static_cast<uint8_t>(w1024 & 0xFFu),
                                        static_cast<uint8_t>(w1024 >> 8u)};
            const uint8_t z2[2] = {0u, 0u};
            const uint8_t b2[2] = {0xFFu, 0xFFu};
            RepairHeader cw{0u, 2049u, 0u, 40000u, afl, 0u};
            RepairHeader c_l{0u, 1024u, 1u, 40000u, afl, 0u};
            RepairHeader c_r{1025u, 2049u, 2u, 40000u, afl, 0u};
            REQUIRE(is_ok(sdec.add_repair_packet(cw, w1024_b, 2u, sscr)));
            // Same-coord exact dup with corrupted wire: Ok under `false`, InvalidArgument under `true`!
            REQUIRE(is_ok(sdec.add_repair_packet(cw, b2, 2u, sscr)));
            REQUIRE(is_ok(sdec.set_verify_wire_consistency(true)));
            REQUIRE(sdec.add_repair_packet(cw, b2, 2u, sscr) == Status::InvalidArgument);
            REQUIRE(is_ok(sdec.set_verify_wire_consistency(false)));
            // 1-gap singleton extraction under `false` recovers exact `d1024`!
            const RepairHeader th2[2] = {c_l, c_r};
            const uint8_t* tp2[2] = {z2, z2};
            const size_t ts2[2] = {2u, 2u};
            REQUIRE(is_ok(sdec.add_repair_batch(th2, tp2, ts2, 2u, sscr)));
            REQUIRE(sdec.has_source_packet(1024u));
            uint8_t got1024[2] = {0u, 0u};
            REQUIRE(is_ok(sdec.copy_source_packet(1024u, got1024)));
            REQUIRE(got1024[0] == static_cast<uint8_t>(d1024 & 0xFFu) &&
                    got1024[1] == static_cast<uint8_t>(d1024 >> 8u));
        }

        // Live toggle to `verify_wire_consistency == true`: strict O(W) check rejects corruption!
        REQUIRE(is_ok(dec.set_verify_wire_consistency(true)));
        REQUIRE(dec.verify_wire_consistency());
        REQUIRE(dec.add_repair_packet(rh, rw_bad.data(), rw_bad.size(), dscr) ==
                Status::InvalidArgument);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));

        // Verify live-toggled `verify_wire_consistency == true` persists through BOTH a fresh
        // decoder AND same-instance `dec.reset(dec.config(), dws)` (`#1695` P1-7, `#1741` P2-4)!
        {
            const StreamConfig persisted = dec.config();
            REQUIRE(persisted.verify_wire_consistency);
            Workspace dws_pers(StreamDecoder::required_workspace_bytes(persisted));
            StreamDecoder dec_pers;
            REQUIRE(is_ok(dec_pers.reset(persisted, dws_pers)));
            REQUIRE(dec_pers.verify_wire_consistency());
            for (uint64_t s = 0u; s < 64u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec_pers.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(dec_pers.add_repair_packet(rh, rw_bad.data(), rw_bad.size(), dscr) ==
                    Status::InvalidArgument);
            REQUIRE(is_ok(dec_pers.add_repair_packet(rh, rw.data(), rw.size(), dscr)));

            dws.reset();
            REQUIRE(is_ok(dec.reset(dec.config(), dws)));
            REQUIRE(dec.verify_wire_consistency());
            for (uint64_t s = 0u; s < 64u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(dec.add_repair_packet(rh, rw_bad.data(), rw_bad.size(), dscr) ==
                    Status::InvalidArgument);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        }

        // Toggle back to `false` -> redundant all-known repair drops in O(1) again (`#1741` P2-3)!
        REQUIRE(is_ok(dec.set_verify_wire_consistency(false)));
        REQUIRE(!dec.verify_wire_consistency());
        {
            const uint64_t s1_off = dec.stats().stage1_chunk_cancellations;
            const uint64_t s2_off = dec.stats().stage2_chunk_cancellations;
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw_bad.data(), rw_bad.size(), dscr)));
            REQUIRE(dec.stats().stage1_chunk_cancellations == s1_off);
            REQUIRE(dec.stats().stage2_chunk_cancellations == s2_off);
            REQUIRE(detail::stream_decoder_diag_get(kDiagColdSingletonDirect) == 0u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagTinyDirectCauchy) == 0u);
        }

        // Callback reentrancy guard: `set_verify_wire_consistency(!cur)` MUST reject inside
        // `on_recover` AND leave `verify_wire_consistency()` unchanged (`#1741` P2-4)!
        struct ReentCtx {
            StreamDecoder* dec = nullptr;
            Status toggle_st = Status::Ok;
            uint32_t calls = 0u;
        } rctx{&dec, Status::Ok, 0u};
        auto reent_cb = [](void* u, uint64_t, const uint8_t*, size_t) noexcept {
            auto* c = static_cast<ReentCtx*>(u);
            c->toggle_st =
                c->dec->set_verify_wire_consistency(!c->dec->verify_wire_consistency());
            ++c->calls;
        };
        StreamConfig cfg_ver = cfg;
        cfg_ver.verify_wire_consistency = true;
        dws.reset();
        REQUIRE(is_ok(dec.reset(cfg_ver, dws, StreamRecoverCallback(reent_cb, &rctx))));
        REQUIRE(dec.verify_wire_consistency());
        fill_packet(0u, salt, pkt.data(), cfg.packet_bytes);
        REQUIRE(is_ok(dec.add_source_packet(0u, pkt.data(), dscr)));
        synth_repair(0u, 2u, c0, field, cfg.packet_bytes, salt, rw, rh);
        REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
        REQUIRE(rctx.calls == 1u);
        REQUIRE(rctx.toggle_st == Status::InvalidArgument);
        REQUIRE(dec.verify_wire_consistency());
    }

    // ------------------------------------------------------------------------
    // 15g. Item 3: Reversible In-Place 16-Row IFFT4 Leaves (Zero-Mutation
    //      const reads, Direct Cauchy Leaf Projection, Split-Leaf & EvictionTx
    //      Backup/Rollback on Poisoned Arenas, Multi-Anchor Fusion, 7-ISA + 4T!)
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        // (i) Const-safe `copy_source_packet` + `matches_retained_source` on IFFT4 leaves across
        //     odd/even `S = {1, 3, 17, 1200, 1408}` with ZERO leaf raw reversions!
        for (size_t S : {size_t{1u}, size_t{3u}, size_t{17u}, size_t{1200u}, size_t{1408u}}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = S;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const uint64_t salt =
                0xC430000100000000ull ^ (uint64_t{S} << 8u) ^ static_cast<uint64_t>(field);
            const uint32_t c0 =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws)));

            std::vector<uint8_t> pkt(S), got(S), bad(S), rw;
            RepairHeader rh{};
            for (uint64_t s = 0u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), S);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            // Deg-0 repair warms all 16 leaves `[0..256)` to in-place IFFT4!
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 256u, c0, field, S, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 16u);

            // Verify EVERY SINGLE PACKET across all 16 leaf shifts `u = 0..15` via const
            // `copy_source_packet` AND duplicate source match/mismatch (`matches_retained_source`)!
            detail::stream_decoder_diag_reset();
            const StreamDecoder& cdec = dec;
            for (uint64_t s = 0u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), S);
                std::fill(got.begin(), got.end(), uint8_t{0xA5u});
                REQUIRE(is_ok(cdec.copy_source_packet(s, got.data())));
                REQUIRE(got == pkt);
                // Exact duplicate source arrival MUST return Ok; 1-bit flip MUST return InvalidArgument!
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                bad = pkt;
                bad[s % S] ^= 0x80u;
                REQUIRE(dec.add_source_packet(s, bad.data(), dscr) == Status::InvalidArgument);
            }
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 0u);

            // Direct Cauchy projection on partial overhangs `[3, 253)` touching IFFT4 leaves `u=0`
            // and `u=15` (and also `count == 1` on `[7, 8)`) -> ZERO raw reversions!
            detail::stream_decoder_diag_reset();
            synth_repair(3u, 253u, c0 + 16u, field, S, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagDirectLeafProjections) >= 2u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 0u);

            detail::stream_decoder_diag_reset();
            synth_repair(7u, 8u, c0 + 32u, field, S, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagDirectLeafProjections) == 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 0u);
        }

        // (ii) `EvictionTx` speculative overwrite + rollback on an evicted IFFT4 leaf in a
        //      `0xCC`-poisoned external workspace (odd S = 17, `l_bytes < plane_stride`!):
        //      - Leaf 0 `[0..16)` is warmed to IFFT4.
        //      - Evicting repair batch advances `new_min = 256` (evicting leaf 0 cleanly),
        //        Stage 3 speculatively writes a candidate into `slot = 0` (triggering
        //        `backup_evicted_slot_if_needed -> ensure_leaf_raw(0)`!), THEN fails verification
        //        on a second corrupted repair in the same batch -> `rollback_ev_tx`!
        //      - Verify ALL 16 original packets `[0..16)` read back bit-exact after rollback!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 17u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256!
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xC430000200000000ull ^ static_cast<uint64_t>(field);
            const uint32_t c0 =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
            const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
            std::vector<uint8_t> poison_ws(dws_need + 64u, 0xCCu);
            std::vector<uint8_t> poison_scr(dscr_need + 64u, 0xA5u);
            Workspace dws = Workspace::from_external(poison_ws.data() + 13u, dws_need);
            Workspace dscr = Workspace::from_external(poison_scr.data() + 29u, dscr_need);
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes), rw;
            RepairHeader rh{};
            for (uint64_t s = 0u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            // Warm ALL 16 leaves `[0..256)` to in-place IFFT4!
            detail::stream_decoder_diag_reset();
            synth_repair(0u, 256u, c0, field, cfg.packet_bytes, salt, rw, rh);
            REQUIRE(is_ok(dec.add_repair_packet(rh, rw.data(), rw.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) == 16u);

            // Evicting batch advancing horizon to `271` (`new_min = 16`, exact leaf boundary so
            // leaf 0 stays IFFT4 during `advance_horizon_tx`!) with `h_ev0` (`[256, 257)` deg-1 on
            // slot 0) + conflicting `h_ev1`: Stage 3 writes speculative candidate to `slot = 0` ->
            // triggers `backup_evicted_slot_if_needed(0) -> ensure_leaf_raw(0)` -> fails verification
            // on `h_ev1` -> `rollback_ev_tx` restores ALL of `[0..256)` bit-exact!
            std::vector<uint8_t> w_ev0, w_ev1, w_jump;
            RepairHeader h_ev0{}, h_ev1{}, h_jump{};
            synth_repair(256u, 257u, c0 + 16u, field, cfg.packet_bytes, salt, w_ev0, h_ev0);
            synth_repair(256u, 257u, c0 + 17u, field, cfg.packet_bytes, salt, w_ev1, h_ev1);
            w_ev1[0] ^= 0xFFu;  // Corrupt 2nd equation on seq 256 so verify_candidates fails!
            synth_repair(271u, 272u, c0 + 32u, field, cfg.packet_bytes, salt, w_jump, h_jump);
            const RepairHeader bh[3] = {h_jump, h_ev0, h_ev1};
            const uint8_t* bp[3] = {w_jump.data(), w_ev0.data(), w_ev1.data()};
            const size_t bs[3] = {w_jump.size(), w_ev0.size(), w_ev1.size()};
            detail::stream_decoder_diag_reset();
            REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
            // Leaf 0 was reverted to RAW strictly inside `backup_evicted_slot_if_needed(0)`!
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) >= 1u);
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 0u);
            // Verify EVERY SINGLE PACKET `[0..256)` (both reverted leaf 0 AND untouched IFFT4
            // leaves 1..15!) reads back bit-exact after rollback!
            std::vector<uint8_t> got(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(dec.has_source_packet(s));
                REQUIRE(is_ok(dec.copy_source_packet(s, got.data())));
                REQUIRE(got == pkt);
            }
            // Independent `commit_ev_tx` wrapped-eviction witness (`#1695` P1-8, `#1741` P1-4):
            // leaf 1 `[16..32)` is STILL `IFFT4` (untouched by the leaf-0 rollback above!).
            // Commit `[303, 304)` (`303 % 256 == 47` in leaf 2 `[32..47]`, `new_min = 48`):
            // ONLY leaf 2 reverts during tx (`kDiagLeafRawReversions == 1u`), while leaf 1 is
            // NEVER touched before `commit_ev_tx -> clear_leaf_ifft(1)`! Writing fresh source
            // `272` (`slot 16`, leaf 1) then proves `leaf_ifft_bits[1]` was cleared by `commit_ev_tx`!
            std::vector<uint8_t> w_commit;
            RepairHeader h_commit{};
            synth_repair(303u, 304u, c0 + 48u, field, cfg.packet_bytes, salt, w_commit, h_commit);
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_packet(h_commit, w_commit.data(), w_commit.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafRawReversions) == 1u);
            REQUIRE(dec.has_source_packet(303u));
            REQUIRE(!dec.has_source_packet(16u));
            fill_packet(272u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(272u, pkt.data(), dscr)));
            REQUIRE(is_ok(dec.copy_source_packet(272u, got.data())));
            REQUIRE(got == pkt);
        }

        // (iii) Multi-Anchor Fusion Promotion across 4 consecutive cosets (`c0 -> c1 -> c2 -> c3`)
        //       on `W = 1024, S = 1408` + tight RAM checks (`< 7.3 MiB` GF16 / `< 9.0 MiB` GF32)!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const size_t ws_bytes = StreamDecoder::required_workspace_bytes(cfg);
            if (field == StreamParityField::GF16) {
                REQUIRE(ws_bytes < size_t{7500000u});  // ~7.10 MiB (down from 9.12 MiB!)
            } else {
                REQUIRE(ws_bytes < size_t{9200000u});  // ~8.64 MiB (down from 10.84 MiB!)
            }
            const uint64_t salt = 0xC430000300000000ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(ws_bytes);
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            std::vector<uint8_t> pkt(cfg.packet_bytes), rbuf(enc.repair_wire_bytes());
            RepairHeader h{};
            for (uint64_t s = 0u; s < 1024u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            // Emit 64 repairs across 4 consecutive cosets (c0, c1, c2, c3) sliding the window slowly:
            uint64_t next_s = 1024u;
            uint32_t drops = 0u;
            detail::stream_decoder_diag_reset();
            for (uint32_t r = 0u; r < 64u; ++r) {
                for (int k = 0; k < 8; ++k) {
                    fill_packet(next_s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(next_s, pkt.data())));
                    if (k == 0 && (r % 4u) == 0u) {
                        ++drops;
                    } else {
                        REQUIRE(is_ok(dec.add_source_packet(next_s, pkt.data(), dscr)));
                    }
                    ++next_s;
                }
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), rbuf.size(), dscr)));
            }
            REQUIRE(detail::stream_decoder_diag_get(kDiagMultiAnchorFolds) >= 3u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagNextS1Promoted) >= 3u);
            REQUIRE(rec.seqs.size() == drops);
            REQUIRE(dec.active_equation_count() == 0u);

            // Genuine 4-anchor (`m_cnt == 4`) enforcement (`#1695` P1-8):
            // (a) Default matching `key_seed`: `c0` (`r = 0`) fuses `{c0, c1, c2, c3}` into ALL 4
            // `s1_banks[0..3]` in ONE pass -> skipping `c1, c2` and jumping straight to `c3`
            // (`r = 48`, `c0 + 3*step`) MUST promote `s1_banks[3]` (`kDiagNextS1Promoted == 1u`)!
            // (b) Mismatched `key_seed` (seed-agnostic learning): `c0` (`r = 0`) then `c1` (`r = 16`,
            // cold rebuild learning step & fusing `{c1, c2, c3, c4}`) -> skipping `c2, c3` and
            // jumping straight to `c4` (`r = 64`, `c1 + 3*step`) MUST ALSO promote `s1_banks[3]`!
            for (int mode = 0; mode < 2; ++mode) {
                StreamConfig dcfg = cfg;
                if (mode == 1) {
                    dcfg.key_seed = 0x12345678u;
                }
                ews.reset();
                dws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(dcfg, dws)));
                for (uint64_t s = 0u; s < 1024u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                // r = 0 (c0):
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), rbuf.size(), dscr)));
                if (mode == 0) {
                    // Skip c1 (r=16) and c2 (r=32) -> jump straight to c3 (r=48, c0 + 3*step)!
                    for (uint32_t r = 1u; r < 48u; ++r) {
                        REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                    }
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                } else {
                    // Advance to r=16 (c1) -> dynamically learns step & 4-way fuses {c1, c2, c3, c4}!
                    for (uint32_t r = 1u; r < 16u; ++r) {
                        REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                    }
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                    REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), rbuf.size(), dscr)));
                    // Skip c2 (r=32) and c3 (r=48) -> jump straight to c4 (r=64, c1 + 3*step)!
                    for (uint32_t r = 17u; r < 64u; ++r) {
                        REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                    }
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), rbuf.size(), dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagNextS1Promoted) == 1u);
            }
        }

        // (iv) W = 192 (`< 256`, `g_max = 64`, `fuse_step_unit = 128`) mixed `m_cnt = 2` -> `m_cnt = 1`
        //      regression: coset fusion (`m_cnt = 2`) transforms chunk `[128..192)` (4 leaves) to
        //      in-place IFFT4; subsequent single-anchor overhang (`m_cnt = 1`) touching leaves
        //      `[144..192)` MUST hit `intact_ks` (`leaf_is_ifft(lf)`), NEVER double-IFFT!
        {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 192u;
            cfg.packet_bytes = 257u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xC430000400000000ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            std::vector<uint8_t> pkt(cfg.packet_bytes), rbuf(enc.repair_wire_bytes());
            RepairHeader h{};
            for (uint64_t s = 0u; s < 192u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            // Emit 32 repairs across c0 and c1 so c1 learns step and fuses `[128..192)` with m_cnt=2!
            detail::stream_decoder_diag_reset();
            for (uint32_t r = 0u; r < 32u; ++r) {
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), rbuf.size(), dscr)));
            }
            REQUIRE(detail::stream_decoder_diag_get(kDiagMultiAnchorFolds) >= 1u);
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) >= 4u);

            // Now probe a single-anchor (`m_cnt = 1`) overhang `[129, 194)` where `[144..192)` are
            // intact `IFFT4` leaves processed by `process_overhang -> eval_chunk_coset_into(m_cnt=1)`
            // AND packet `192` is missing (deg-1 recovery MUST match oracle bit-exact!).
            fill_packet(193u, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(dec.add_source_packet(193u, pkt.data(), dscr)));
            const uint32_t c_probe =
                ((field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit) +
                80u;
            std::vector<uint8_t> rw_probe;
            RepairHeader h_probe{};
            synth_repair(129u, 194u, c_probe, field, cfg.packet_bytes, salt, rw_probe, h_probe);
            detail::stream_decoder_diag_reset();
            REQUIRE(is_ok(dec.add_repair_packet(h_probe, rw_probe.data(), rw_probe.size(), dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftHits) >= 3u);
            REQUIRE(dec.has_source_packet(192u));
            REQUIRE(rec.seqs.size() == 1u && rec.seqs[0] == 192u);
        }
    }

    // ------------------------------------------------------------------------
    // 15h. 7-ISA Differential Parity & 4-Thread Pool Parity for Item 3
    //      (Exercises IFFT4 leaves, damaged leaf_tmp, DirectLeafProj, const
    //      copy_source_packet, and multi-anchor fusion across every host ISA!)
    // ------------------------------------------------------------------------
    {
        ThreadPool pool(4u);
        const IsaLevel all_isas[] = {IsaLevel::Scalar,
                                     IsaLevel::Neon,
                                     IsaLevel::Ssse3,
                                     IsaLevel::Avx128,
                                     IsaLevel::Avx2,
                                     IsaLevel::Avx2Gfni,
                                     IsaLevel::Avx512,
                                     IsaLevel::Avx512Gfni};

        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            // Test both MTU (`S=1409` odd, super-row) and odd parallel (`S=16417`, `l_bytes%64!=0`,
            // exercises 4T parallel column-slab tail clamping + `kDiagChunkFoldParallel > 0`)!
            for (size_t S : {size_t{1409u}, size_t{16417u}}) {
                StreamConfig cfg{};
                cfg.window_size = 512u;
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                const uint64_t salt =
                    0xC470000100000000ull ^ (uint64_t{S} << 8u) ^ static_cast<uint64_t>(field);
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                const size_t wire = enc.repair_wire_bytes();
                const uint32_t total_src = 768u;
                std::vector<std::vector<uint8_t>> srcs(total_src, std::vector<uint8_t>(S));
                std::vector<bool> dropped(total_src, false);
                std::vector<RepairHeader> rep_h;
                std::vector<std::vector<uint8_t>> rep_w;
                std::vector<uint32_t> rep_after;
                uint64_t rng = 0xC4715A01ull ^ salt;
                auto next_u64 = [&]() noexcept {
                    rng ^= rng << 13u;
                    rng ^= rng >> 7u;
                    rng ^= rng << 17u;
                    return rng;
                };
                for (uint32_t s = 0u; s < total_src; ++s) {
                    fill_packet(s, salt, srcs[s].data(), S);
                    REQUIRE(is_ok(enc.add_source_packet(s, srcs[s].data())));
                    // Mix intact chunks, damaged chunks, and overhangs:
                    if (s >= 260u && s < 720u && (next_u64() % 10u) == 0u) {
                        dropped[s] = true;
                    }
                    if (s >= 256u && (s % 5u) == 0u) {
                        RepairHeader h{};
                        std::vector<uint8_t> rw(wire);
                        REQUIRE(is_ok(enc.emit_repair(rw.data(), &h, escr)));
                        rep_h.push_back(h);
                        rep_w.push_back(std::move(rw));
                        rep_after.push_back(s);
                    }
                }
                for (int tail = 0; tail < 24; ++tail) {
                    RepairHeader h{};
                    std::vector<uint8_t> rw(wire);
                    REQUIRE(is_ok(enc.emit_repair(rw.data(), &h, escr)));
                    rep_h.push_back(h);
                    rep_w.push_back(std::move(rw));
                    rep_after.push_back(total_src - 1u);
                }

                std::vector<uint64_t> expected_dropped;
                for (uint32_t s = 0u; s < total_src; ++s) {
                    if (dropped[s]) {
                        expected_dropped.push_back(s);
                    }
                }
                REQUIRE(expected_dropped.size() >= 20u);

                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                for (IsaLevel isa : all_isas) {
                    if (!isa_supported(isa)) {
                        continue;
                    }
                    // Run 1T on every supported ISA, plus 4T ThreadPool on the host top ISA!
                    const bool run_mt = (S == 16417u && isa == supported_isa());
                    for (int pass = 0; pass < (run_mt ? 2 : 1); ++pass) {
                        ScopedIsaOverride isa_guard(isa);
                        REQUIRE(isa_guard.applied());
                        REQUIRE(active_isa() == isa);
                        ParallelForFn pfn = (pass == 1) ? pool.parallel_for_fn() : ParallelForFn{};
                        ScopedDecoderDiag diag_guard;
                        if (pass == 1) {
                            detail::stream_decoder_diag_reset();
                        }
                        RecoveryRecorder rec{salt, S, {}, {}};
                        StreamDecoder dec;
                        dws.reset();
                        REQUIRE(is_ok(dec.reset(
                            cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                        size_t ri = 0u;
                        for (uint32_t s = 0u; s < total_src; ++s) {
                            if (!dropped[s]) {
                                REQUIRE(is_ok(dec.add_source_packet(s, srcs[s].data(), dscr, pfn)));
                            }
                            while (ri < rep_h.size() && rep_after[ri] == s) {
                                REQUIRE(is_ok(dec.add_repair_packet(
                                    rep_h[ri], rep_w[ri].data(), wire, dscr, pfn)));
                                ++ri;
                            }
                        }
                        if (pass == 1) {
                            REQUIRE(detail::stream_decoder_diag_get(kDiagChunkFoldParallel) > 0u);
                        }
                        // Exact sorted callback vector equality including multiplicity (`#1695` P0-3)!
                        std::sort(rec.seqs.begin(), rec.seqs.end());
                        REQUIRE(rec.seqs == expected_dropped);
                        REQUIRE(dec.active_equation_count() == 0u);
                        // Verify const `copy_source_packet` across EVERY retained packet on every ISA!
                        std::vector<uint8_t> got(S);
                        for (uint32_t s = total_src - 256u; s < total_src; ++s) {
                            REQUIRE(is_ok(dec.copy_source_packet(s, got.data())));
                            REQUIRE(got == srcs[s]);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 15i. Wave C-4.5 Mandatory `#1747` Catch #1 Regression:
    //      Two-Mode `ComponentTx` `CancelWave` Rollback (BOTH `verify_wire_consistency = false`
    //      AND `true`, BOTH `GF16` AND `GF32`, odd `S`), covering:
    //      (a) Single-packet multi-wave (`count == 1`): Wave 1 partially cancels committed E0,
    //          Wave 2 full-hit retires E0 (NO XOR in `false`, WITH XOR in `true`) & partially
    //          cancels committed E1, Wave 3 fails always-on odd-`S` padding -> full rollback ->
    //          honest src0 outside tx cascades E0 & E1 to bit-exact src1 & src2!
    //      (b) Stage 3b batch wave (`count == 2`): `{T0, T1}` solve `{0, 1}`, launching ONE
    //          `count == 2` wave that full-hit retires committed E0 (`hit == 2 == deg`) AND
    //          partially cancels committed E1 (`[1, 4)`) + tentative `T_bad` (`[1, 3)`),
    //          then `T_bad` fails always-on odd-`S` padding -> full rollback -> honest src0 &
    //          src3 outside tx cascade E0 & E1 to bit-exact src1 & src2!
    // ------------------------------------------------------------------------
    for (bool verify_mode : {false, true}) {
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            const size_t odd_s = (field == StreamParityField::GF32) ? 5u : 3u;
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = odd_s;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = verify_mode;
            const size_t wire = stream_repair_wire_bytes(odd_s, field);
            const uint32_t c0 =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            const uint64_t salt = 0xC451000000000000ull ^
                                  (uint64_t{verify_mode ? 1u : 0u} << 16u) ^
                                  static_cast<uint64_t>(field);
            const size_t l_b = stream_plane_bytes(odd_s, field);
            auto make_bad_pad_singleton = [&](uint64_t seq, uint32_t coord,
                                              std::vector<uint8_t>& out_w,
                                              RepairHeader& out_h) {
                out_h = RepairHeader{
                    seq, seq + 1u, 0u, coord, stream_parity_field_flags(field), 0u};
                out_w.assign(wire, 0u);
                // Set plane 0 final byte = 1 -> multiplying by `(x_coord ^ y(seq))` produces
                // guaranteed nonzero padding byte in the high plane(s) for both GF16 S=3 & GF32 S=5!
                out_w[l_b - 1u] = 1u;
            };

            // (a) Single-packet multi-wave (`count == 1`):
            {
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                std::vector<uint8_t> w_e0, w_e1, w_t0, w_t1, w_tbad;
                RepairHeader h_e0{}, h_e1{}, h_t0{}, h_t1{}, h_tbad{};
                synth_repair(0u, 2u, c0 + 0u, field, odd_s, salt, w_e0, h_e0);
                synth_repair(1u, 3u, c0 + 1u, field, odd_s, salt, w_e1, h_e1);
                REQUIRE(is_ok(dec.add_repair_packet(h_e0, w_e0.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h_e1, w_e1.data(), wire, dscr)));
                REQUIRE(dec.active_equation_count() == 2u);

                const StreamDecoderStats st_before = dec.stats();
                synth_repair(0u, 1u, c0 + 2u, field, odd_s, salt, w_t0, h_t0);
                synth_repair(1u, 2u, c0 + 3u, field, odd_s, salt, w_t1, h_t1);
                make_bad_pad_singleton(2u, c0 + 4u, w_tbad, h_tbad);
                const RepairHeader bh[3] = {h_t0, h_t1, h_tbad};
                const uint8_t* bp[3] = {w_t0.data(), w_t1.data(), w_tbad.data()};
                const size_t bs[3] = {wire, wire, wire};
                REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                REQUIRE(rec.seqs.empty());
                REQUIRE(!dec.has_source_packet(20u));
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 2u);
                REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1u) &&
                        !dec.has_source_packet(2u));
                const StreamDecoderStats st_after = dec.stats();
                REQUIRE(st_after.packets_recovered == st_before.packets_recovered);
                REQUIRE(st_after.stage3_deg1_peels == st_before.stage3_deg1_peels);
                REQUIRE(st_after.stage3_dense_cauchy_solves == st_before.stage3_dense_cauchy_solves);
                REQUIRE(st_after.stage3_staircase_pivots == st_before.stage3_staircase_pivots);
                REQUIRE(st_after.singular_holds == st_before.singular_holds);

                // Honest nonzero `src0` outside tx cascades committed `E0` -> `src1` -> `E1` -> `src2`!
                std::vector<uint8_t> src0(odd_s);
                fill_packet(0u, salt, src0.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(0u, src0.data(), dscr)));
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == 2u && rec.seqs[0] == 1u && rec.seqs[1] == 2u);
            }

            // (b) Stage 3b batch wave (`count == 2`):
            {
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                uint32_t cs[3] = {c0 + 10u, c0 + 11u, c0 + 12u};
                auto xe = [&](uint32_t c) noexcept -> uint32_t {
                    return (field == StreamParityField::GF16)
                               ? static_cast<uint32_t>(omega16(static_cast<uint16_t>(c)))
                               : omega32(c);
                };
                std::sort(cs, cs + 3u,
                          [&](uint32_t a, uint32_t b) noexcept { return xe(a) < xe(b); });
                const uint32_t c_lo0 = cs[0];
                const uint32_t c_lo1 = cs[1];
                const uint32_t c_hi = cs[2];

                // Committed: E0 = [0, 2)@c_hi (deg=2, NOT selected by Stage 3b!),
                //            E1 = [1, 4)@c0+13 (deg=3, partial hit by Stage 3b wave!).
                std::vector<uint8_t> w_e0, w_e1, w_t0, w_t1, w_tbad_src1, w_tbad_pad, w_tbad;
                RepairHeader h_e0{}, h_e1{}, h_t0{}, h_t1{}, h_tbad_s1{}, h_tbad_p{}, h_tbad{};
                synth_repair(0u, 2u, c_hi, field, odd_s, salt, w_e0, h_e0);
                synth_repair(1u, 4u, c0 + 13u, field, odd_s, salt, w_e1, h_e1);
                REQUIRE(is_ok(dec.add_repair_packet(h_e0, w_e0.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h_e1, w_e1.data(), wire, dscr)));
                REQUIRE(dec.active_equation_count() == 2u);

                const StreamDecoderStats st_before = dec.stats();
                // Tentative: T0 = [0, 2)@c_lo0, T1 = [0, 2)@c_lo1 (Stage 3b selects these 2 ->
                // solves {0, 1} in ONE count=2 batch wave!), plus T_bad = [1, 3)@c0+14 encoding
                // honest src1 XOR padding-invalid src2' (becomes the ONLY deg-1 row after wave!).
                synth_repair(0u, 2u, c_lo0, field, odd_s, salt, w_t0, h_t0);
                synth_repair(0u, 2u, c_lo1, field, odd_s, salt, w_t1, h_t1);
                synth_repair(1u, 2u, c0 + 14u, field, odd_s, salt, w_tbad_src1, h_tbad_s1);
                make_bad_pad_singleton(2u, c0 + 14u, w_tbad_pad, h_tbad_p);
                w_tbad.resize(wire);
                for (size_t b = 0u; b < wire; ++b) {
                    w_tbad[b] = static_cast<uint8_t>(w_tbad_src1[b] ^ w_tbad_pad[b]);
                }
                h_tbad = RepairHeader{
                    1u, 3u, 0u, c0 + 14u, stream_parity_field_flags(field), 0u};

                const RepairHeader bh[3] = {h_t0, h_t1, h_tbad};
                const uint8_t* bp[3] = {w_t0.data(), w_t1.data(), w_tbad.data()};
                const size_t bs[3] = {wire, wire, wire};
                REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                REQUIRE(rec.seqs.empty());
                REQUIRE(!dec.has_source_packet(20u));
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 2u);
                REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1u) &&
                        !dec.has_source_packet(2u) && !dec.has_source_packet(3u));
                const StreamDecoderStats st_after = dec.stats();
                REQUIRE(st_after.packets_recovered == st_before.packets_recovered);
                REQUIRE(st_after.stage3_deg1_peels == st_before.stage3_deg1_peels);
                REQUIRE(st_after.stage3_dense_cauchy_solves == st_before.stage3_dense_cauchy_solves);
                REQUIRE(st_after.stage3_staircase_pivots == st_before.stage3_staircase_pivots);
                REQUIRE(st_after.singular_holds == st_before.singular_holds);

                // Prove BOTH committed E0 ([0, 2)) and E1 ([1, 4)) survived 100% bit-exact:
                std::vector<uint8_t> src0(odd_s), src3(odd_s);
                fill_packet(0u, salt, src0.data(), odd_s);
                fill_packet(3u, salt, src3.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(0u, src0.data(), dscr)));
                REQUIRE(dec.has_source_packet(1u));
                REQUIRE(dec.active_equation_count() == 1u);
                REQUIRE(is_ok(dec.add_source_packet(3u, src3.data(), dscr)));
                REQUIRE(dec.has_source_packet(2u));
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == 2u && rec.seqs[0] == 1u && rec.seqs[1] == 2u);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 15j. Wave C-4.5 `#3.3`: Tiny-Packet Zero-Cache RAM Cap (`W <= 128 && l_bytes <= 64`)
    //      + Exact 64-Offset External Arena Alignment & `req - 1` `WorkspaceTooSmall`
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const size_t tiny_max_s = (field == StreamParityField::GF32) ? 256u : 128u;
        const size_t above_l64_s = (field == StreamParityField::GF32) ? 260u : 130u;

        StreamConfig tiny_cfg{};
        tiny_cfg.window_size = 128u;
        tiny_cfg.packet_bytes = tiny_max_s;  // l_bytes == 64 (exact boundary!)
        tiny_cfg.parity_field = field;

        StreamConfig nontiny_s{};
        nontiny_s.window_size = 128u;
        nontiny_s.packet_bytes = above_l64_s;  // l_bytes == 65 (> 64 -> caches allocated!)
        nontiny_s.parity_field = field;

        StreamConfig nontiny_w{};
        nontiny_w.window_size = 129u;  // W > 128 -> caches allocated!
        nontiny_w.packet_bytes = tiny_max_s;
        nontiny_w.parity_field = field;

        const size_t ws_tiny = StreamDecoder::required_workspace_bytes(tiny_cfg);
        const size_t ws_l65 = StreamDecoder::required_workspace_bytes(nontiny_s);
        const size_t ws_w129 = StreamDecoder::required_workspace_bytes(nontiny_w);
        const size_t min_expected_saving =
            (field == StreamParityField::GF32) ? size_t{65536u} : size_t{32768u};
        REQUIRE(ws_tiny + min_expected_saving < ws_l65);
        REQUIRE(ws_tiny + min_expected_saving < ws_w129);

        // Sweep ALL 64 alignment offsets `[0..63]` on BOTH exact boundary (`l_bytes == 64`)
        // AND odd tiny (`S = 17`), verifying `req_ws - 1 -> WorkspaceTooSmall` and bit-exact
        // multi-packet recovery via `kDiagTinyDirectCauchy > 0u` with 0 heap allocations!
        for (size_t pkt_s : {size_t{17u}, tiny_max_s}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 128u;
            cfg.packet_bytes = pkt_s;
            cfg.parity_field = field;
            const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
            const size_t req_scr = StreamDecoder::required_scratch_bytes(cfg);
            const uint64_t salt =
                0xC453000000000000ull ^ (uint64_t{pkt_s} << 8u) ^ static_cast<uint64_t>(field);

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t wire = enc.repair_wire_bytes();
            std::vector<std::vector<uint8_t>> pkts(128u, std::vector<uint8_t>(pkt_s));
            for (uint64_t s = 0u; s < 128u; ++s) {
                fill_packet(s, salt, pkts[s].data(), pkt_s);
                REQUIRE(is_ok(enc.add_source_packet(s, pkts[s].data())));
            }
            RepairHeader rh[4]{};
            std::vector<std::vector<uint8_t>> rw(4u, std::vector<uint8_t>(wire));
            const uint8_t* rp[4]{};
            size_t rs[4] = {wire, wire, wire, wire};
            for (uint32_t k = 0u; k < 4u; ++k) {
                REQUIRE(is_ok(enc.emit_repair(rw[k].data(), &rh[k], escr)));
                rp[k] = rw[k].data();
            }

            std::vector<uint8_t> ws_mem(req_ws + 128u, 0xCCu);
            std::vector<uint8_t> scr_mem(req_scr + 128u, 0xA5u);
            for (size_t off = 0u; off < 64u; ++off) {
                Workspace dws = Workspace::from_external(ws_mem.data() + off, req_ws);
                Workspace dscr = Workspace::from_external(scr_mem.data() + off, req_scr);
                RecoveryRecorder rec{salt, pkt_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t exact_used = dws.used();
                REQUIRE(exact_used > 0u && exact_used <= req_ws);
                // Tightness check on boundary offsets: `exact_used - 1` MUST reject with `WorkspaceTooSmall`!
                if (off == 0u || off == 1u || off == 63u) {
                    Workspace small_ws =
                        Workspace::from_external(ws_mem.data() + off, exact_used - 1u);
                    StreamDecoder sdec;
                    REQUIRE(sdec.reset(cfg, small_ws) == Status::WorkspaceTooSmall);
                }
                // Drop 4 packets `{10, 11, 12, 13}` and recover via the 4 repairs!
                for (uint64_t s = 0u; s < 128u; ++s) {
                    if (s >= 10u && s < 14u) {
                        continue;
                    }
                    REQUIRE(is_ok(dec.add_source_packet(s, pkts[s].data(), dscr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_batch(rh, rp, rs, 4u, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagTinyDirectCauchy) >= 4u);
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{10u, 11u, 12u, 13u}));
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(dws.heap_allocations() == 0u);
                REQUIRE(dscr.heap_allocations() == 0u);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 15k. Pass-2 `a63-3 P1-1` Regression: Wide Same-Coord Shared-`col_hi`
    //      Dense-Block Recovery, Strict Contradiction Detection, Interleaved
    //      `XorEq` + `CancelWave` Rollback, AND Disjoint-Component Subcase C2
    //      Protection (BOTH GF16 & GF32, BOTH `verify_wire_consistency` modes)
    // ------------------------------------------------------------------------
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const size_t odd_s = (field == StreamParityField::GF32) ? 5u : 3u;
        const size_t wire = stream_repair_wire_bytes(odd_s, field);
        const size_t l_b = stream_plane_bytes(odd_s, field);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
        constexpr uint64_t kWideE = 1030u;  // > rref_limit (1024) + 4!

        auto make_bad_pad_1 = [&](uint64_t seq, uint32_t coord, std::vector<uint8_t>& out_w,
                                  RepairHeader& out_h) {
            out_h = RepairHeader{
                seq, seq + 1u, 0u, coord, stream_parity_field_flags(field), 0u};
            out_w.assign(wire, 0u);
            out_w[l_b - 1u] = 1u;
        };

        // (a) Exact 3-row valid wide-component witness (`{false, true}`):
        //     Admit separately R1=(a,[0,E)), R2=(b,[0,2)), R3=(a,[2,E)) -> admission 3 MUST
        //     immediately recover `{D_0, D_1}` bit-exact while keeping R3=(a,[2,E)) alive past
        //     eviction of `{0, 1}` (`BUG-06` lifetime preserved)!
        for (bool verify_mode : {false, true}) {
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = odd_s;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 2048
            cfg.verify_wire_consistency = verify_mode;
            const uint64_t salt = 0xA631000100000000ull ^
                                  (uint64_t{verify_mode ? 1u : 0u} << 16u) ^
                                  static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, odd_s, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> w1, w2, w3;
            RepairHeader h1{}, h2{}, h3{};
            synth_repair(0u, kWideE, c0 + 0u, field, odd_s, salt, w1, h1);
            synth_repair(0u, 2u, c0 + 1u, field, odd_s, salt, w2, h2);
            synth_repair(2u, kWideE, c0 + 0u, field, odd_s, salt, w3, h3);

            REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h2, w2.data(), wire, dscr)));
            REQUIRE(rec.seqs.empty());
            REQUIRE(dec.active_equation_count() == 2u);

            REQUIRE(is_ok(dec.add_repair_packet(h3, w3.data(), wire, dscr)));
            std::sort(rec.seqs.begin(), rec.seqs.end());
            REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u}));
            REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1u));
            REQUIRE(dec.active_equation_count() == 1u);

            // Prove `BUG-06` lifetime on surviving `R3 = [2, kWideE)`: advance horizon to `2049`
            // (`ring_cap = 2048 -> new_min = 2`, evicting `{0, 1}`), then feed `[3..kWideE)` ->
            // surviving `R3` peels to recover bit-exact `seq = 2`!
            std::vector<uint8_t> pkt(odd_s);
            fill_packet(2049u, salt, pkt.data(), odd_s);
            REQUIRE(is_ok(dec.add_source_packet(2049u, pkt.data(), dscr)));
            REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1u));
            REQUIRE(dec.active_equation_count() == 1u);
            for (uint64_t s = 3u; s < kWideE; ++s) {
                fill_packet(s, salt, pkt.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(dec.has_source_packet(2u));
            REQUIRE(dec.active_equation_count() == 0u);
            std::sort(rec.seqs.begin(), rec.seqs.end());
            REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u, 2u}));
        }

        // (b) Exact 5-row strict-mode contradiction witness (`verify_wire_consistency == true`):
        //     Commit R1=(a,[0,E)), R2=(c,[0,E)), R3=(b,[0,2)); single batch `{T1=(a,[2,E)),
        //     T2_bad=(c,[2,E))}` MUST immediately reject with `InvalidArgument`, roll back `R1`
        //     and `R2` bit-exact (proven BOTH by valid `{T1, T2}` retransmit AND by an independent
        //     source-driven `{2, 3}` recovery replay WITHOUT retransmitting `{T1, T2}`, `#1862 P1-3`),
        //     and leave ALL Stage 3 rollback-invariant stats unchanged (`#1862 P2-4`)!
        {
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = odd_s;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xA631000200000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));

            std::vector<uint8_t> w1, w2, w3, wt1, wt2, wt2_bad;
            RepairHeader h1{}, h2{}, h3{}, ht1{}, ht2{};
            synth_repair(0u, kWideE, c0 + 0u, field, odd_s, salt, w1, h1);
            synth_repair(0u, kWideE, c0 + 2u, field, odd_s, salt, w2, h2);
            synth_repair(0u, 2u, c0 + 1u, field, odd_s, salt, w3, h3);
            synth_repair(2u, kWideE, c0 + 0u, field, odd_s, salt, wt1, ht1);
            synth_repair(2u, kWideE, c0 + 2u, field, odd_s, salt, wt2, ht2);
            wt2_bad = wt2;
            wt2_bad[0] ^= 0x5Au;

            const RepairHeader bh[2] = {ht1, ht2};
            const uint8_t* bp_bad[2] = {wt1.data(), wt2_bad.data()};
            const size_t bs[2] = {wire, wire};

            // (b1) Retransmit path + full rollback-invariant stats check (`#1862 P2-4`):
            {
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h2, w2.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h3, w3.data(), wire, dscr)));
                REQUIRE(dec.active_equation_count() == 3u);

                const StreamDecoderStats st_before = dec.stats();
                REQUIRE(dec.add_repair_batch(bh, bp_bad, bs, 2u, dscr) == Status::InvalidArgument);
                REQUIRE(rec.seqs.empty());
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1u));
                REQUIRE(dec.active_equation_count() == 3u);
                const StreamDecoderStats st_after = dec.stats();
                REQUIRE(st_after.packets_recovered == st_before.packets_recovered);
                REQUIRE(st_after.stage3_deg1_peels == st_before.stage3_deg1_peels);
                REQUIRE(st_after.stage3_dense_cauchy_solves == st_before.stage3_dense_cauchy_solves);
                REQUIRE(st_after.stage3_staircase_pivots == st_before.stage3_staircase_pivots);
                REQUIRE(st_after.singular_holds == st_before.singular_holds);

                const uint8_t* bp_ok[2] = {wt1.data(), wt2.data()};
                REQUIRE(is_ok(dec.add_repair_batch(bh, bp_ok, bs, 2u, dscr)));
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u}));
                REQUIRE(dec.active_equation_count() == 2u);
            }

            // (b2) Independent post-rejection source-driven replay (`#1862 P1-3`):
            //      WITHOUT retransmitting `{T1, T2}`, feed source `0` (`R3` peels `1`) and
            //      sources `[4..kWideE)` -> ONLY committed `{R1, R2}` restored bit-exact to full
            //      `[0, kWideE)` support can recover BOTH `{2, 3}` bit-exact!
            {
                dws.reset();
                dscr.reset();
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h2, w2.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h3, w3.data(), wire, dscr)));
                const StreamDecoderStats st_before = dec.stats();
                REQUIRE(dec.add_repair_batch(bh, bp_bad, bs, 2u, dscr) == Status::InvalidArgument);
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 3u);
                const StreamDecoderStats st_after = dec.stats();
                REQUIRE(st_after.packets_recovered == st_before.packets_recovered);
                REQUIRE(st_after.stage3_deg1_peels == st_before.stage3_deg1_peels);
                REQUIRE(st_after.stage3_dense_cauchy_solves == st_before.stage3_dense_cauchy_solves);
                REQUIRE(st_after.stage3_staircase_pivots == st_before.stage3_staircase_pivots);
                REQUIRE(st_after.singular_holds == st_before.singular_holds);

                std::vector<uint8_t> pkt(odd_s);
                fill_packet(0u, salt, pkt.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(0u, pkt.data(), dscr)));
                REQUIRE(rec.seqs == (std::vector<uint64_t>{1u}));
                REQUIRE(dec.active_equation_count() == 2u);

                for (uint64_t s = 4u; s < kWideE; ++s) {
                    fill_packet(s, salt, pkt.data(), odd_s);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{1u, 2u, 3u}));
                REQUIRE(dec.has_source_packet(2u) && dec.has_source_packet(3u));
                REQUIRE(dec.active_equation_count() == 0u);
            }
        }

        // (c) Interleaved `XorEq(committed R1, tentative T1)` + Wave 1 `{0, 1}` + Wave 2 `{2}`
        //     (`CancelWave` mutating tentative `T1` in-place!) + Wave 3 always-on odd-`S` padding
        //     rollback across BOTH `verify_wire_consistency = false` AND `true` (plus valid 3-repair
        //     control recovering `{0, 1, 2, 3}`, `#1862 P2-4`):
        for (bool verify_mode : {false, true}) {
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = odd_s;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;
            cfg.verify_wire_consistency = verify_mode;
            const uint64_t salt = 0xA631000300000000ull ^
                                  (uint64_t{verify_mode ? 1u : 0u} << 16u) ^
                                  static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));

            std::vector<uint8_t> w1, w2, wt1, wbr, w_12, w_pad3, w_tbad, w_tok;
            RepairHeader h1{}, h2{}, ht1{}, hbr{}, h_12{}, h_pad3{}, h_tbad{}, h_tok{};
            synth_repair(0u, kWideE, c0 + 0u, field, odd_s, salt, w1, h1);
            synth_repair(0u, 2u, c0 + 1u, field, odd_s, salt, w2, h2);
            synth_repair(2u, kWideE, c0 + 0u, field, odd_s, salt, wt1, ht1);
            synth_repair(1u, 3u, c0 + 4u, field, odd_s, salt, wbr, hbr);
            synth_repair(1u, 3u, c0 + 5u, field, odd_s, salt, w_12, h_12);
            synth_repair(1u, 4u, c0 + 5u, field, odd_s, salt, w_tok, h_tok);
            make_bad_pad_1(3u, c0 + 5u, w_pad3, h_pad3);
            w_tbad.resize(wire);
            for (size_t b = 0u; b < wire; ++b) {
                w_tbad[b] = static_cast<uint8_t>(w_12[b] ^ w_pad3[b]);
            }
            h_tbad = RepairHeader{1u, 4u, 0u, c0 + 5u, stream_parity_field_flags(field), 0u};

            {
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h2, w2.data(), wire, dscr)));
                REQUIRE(dec.active_equation_count() == 2u);

                const StreamDecoderStats st_before = dec.stats();
                const RepairHeader bh[3] = {ht1, hbr, h_tbad};
                const uint8_t* bp[3] = {wt1.data(), wbr.data(), w_tbad.data()};
                const size_t bs[3] = {wire, wire, wire};
                REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                REQUIRE(rec.seqs.empty());
                REQUIRE(!dec.has_source_packet(20u));
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 2u);
                REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1u) &&
                        !dec.has_source_packet(2u) && !dec.has_source_packet(3u));
                const StreamDecoderStats st_after = dec.stats();
                REQUIRE(st_after.packets_recovered == st_before.packets_recovered);
                REQUIRE(st_after.stage3_deg1_peels == st_before.stage3_deg1_peels);
                REQUIRE(st_after.stage3_dense_cauchy_solves == st_before.stage3_dense_cauchy_solves);
                REQUIRE(st_after.stage3_staircase_pivots == st_before.stage3_staircase_pivots);
                REQUIRE(st_after.singular_holds == st_before.singular_holds);

                // Prove committed `R1` & `R2` survived 100% bit-exact despite `T1` being mutated by
                // `CancelWave(D_2)` before rollback!
                REQUIRE(is_ok(dec.add_repair_packet(ht1, wt1.data(), wire, dscr)));
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u}));
                REQUIRE(dec.active_equation_count() == 1u);
            }

            // Independent source-only post-rejection replay (WITHOUT retransmitting `ht1`):
            // feed source `0` (`R2` peels `1`) + sources `[3..kWideE)` -> intact `R1=[0, kWideE)` peels `2`!
            {
                dws.reset();
                dscr.reset();
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h2, w2.data(), wire, dscr)));
                const RepairHeader bh[3] = {ht1, hbr, h_tbad};
                const uint8_t* bp[3] = {wt1.data(), wbr.data(), w_tbad.data()};
                const size_t bs[3] = {wire, wire, wire};
                REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                REQUIRE(dec.active_equation_count() == 2u);

                std::vector<uint8_t> pkt(odd_s);
                fill_packet(0u, salt, pkt.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(0u, pkt.data(), dscr)));
                REQUIRE(rec.seqs == (std::vector<uint64_t>{1u}));
                for (uint64_t s = 3u; s < kWideE; ++s) {
                    fill_packet(s, salt, pkt.data(), odd_s);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{1u, 2u}));
                REQUIRE(dec.has_source_packet(2u));
                REQUIRE(dec.active_equation_count() == 0u);
            }

            // Valid 3-repair control (`h_tok` replacing `h_tbad`): recovers `{0, 1, 2, 3}` bit-exact!
            {
                dws.reset();
                dscr.reset();
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(h2, w2.data(), wire, dscr)));
                const RepairHeader bh_ok[3] = {ht1, hbr, h_tok};
                const uint8_t* bp_ok[3] = {wt1.data(), wbr.data(), w_tok.data()};
                const size_t bs[3] = {wire, wire, wire};
                REQUIRE(is_ok(dec.add_repair_batch(bh_ok, bp_ok, bs, 3u, dscr)));
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u, 2u, 3u}));
                REQUIRE(dec.active_equation_count() == 1u);
            }
        }

        // (d) Subcase C2 Disjoint-Component Rollback Protection & Stats-Invariance Witnesses
        //     (`#1862 P1-4` + `#1865 P1-5`):
        //     (d1) 1 committed row `R1 = [0, 10)@c0` + disjoint failing batch `{T1=[5,10)@c0, T_bad0, T_bad1}`:
        //          withhold BOTH `0` and `7` -> supply `{1..6, 8, 9}` and assert `rec.seqs.empty()`
        //          (proving `T1 = [5, 10)` did NOT survive independently!), then supply `0` -> recovers `7`!
        //     (d2) 2 committed rows `{R1=[0,10)@c0, R2=[0,10)@(c0+3)}` + same failing batch:
        //          RREF runs on Component 0 (`rank = 3 < 10`) before Subcase C2 rolls back -> MUST
        //          keep `stage3_staircase_pivots` & `singular_holds` 100% invariant (`#1865 P1-5`)
        //          and keep both `{R1, R2}` intact on `[0, 10)`!
        {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = odd_s;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xA631000400000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));

            std::vector<uint8_t> wr1, wr2, wt1, wb0, wb1;
            RepairHeader hr1{}, hr2{}, ht1{}, hb0{}, hb1{};
            synth_repair(0u, 10u, c0 + 0u, field, odd_s, salt, wr1, hr1);
            synth_repair(0u, 10u, c0 + 3u, field, odd_s, salt, wr2, hr2);
            synth_repair(5u, 10u, c0 + 0u, field, odd_s, salt, wt1, ht1);
            synth_repair(20u, 21u, c0 + 1u, field, odd_s, salt, wb0, hb0);
            synth_repair(20u, 21u, c0 + 2u, field, odd_s, salt, wb1, hb1);
            wb1[0] ^= 0xFFu;

            const RepairHeader bh[3] = {ht1, hb0, hb1};
            const uint8_t* bp[3] = {wt1.data(), wb0.data(), wb1.data()};
            const size_t bs[3] = {wire, wire, wire};

            // (d1) `#1862 P1-4`: withhold BOTH `0` and `7` to distinguish intact `R1=[0,10)` from `T1=[5,10)`.
            {
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                REQUIRE(is_ok(dec.add_repair_packet(hr1, wr1.data(), wire, dscr)));
                REQUIRE(dec.active_equation_count() == 1u);

                const StreamDecoderStats st_before = dec.stats();
                REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                REQUIRE(rec.seqs.empty());
                REQUIRE(!dec.has_source_packet(20u));
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 1u);
                const StreamDecoderStats st_after = dec.stats();
                REQUIRE(st_after.packets_recovered == st_before.packets_recovered);
                REQUIRE(st_after.stage3_deg1_peels == st_before.stage3_deg1_peels);
                REQUIRE(st_after.stage3_dense_cauchy_solves == st_before.stage3_dense_cauchy_solves);
                REQUIRE(st_after.stage3_staircase_pivots == st_before.stage3_staircase_pivots);
                REQUIRE(st_after.singular_holds == st_before.singular_holds);

                std::vector<uint8_t> pkt(odd_s);
                for (uint64_t s = 0u; s < 10u; ++s) {
                    if (s == 0u || s == 7u) continue;
                    fill_packet(s, salt, pkt.data(), odd_s);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                // If tentative `T1=[5,10)` had leaked, `7` would have recovered already!
                REQUIRE(rec.seqs.empty());
                REQUIRE(!dec.has_source_packet(7u));
                REQUIRE(dec.active_equation_count() == 1u);

                fill_packet(0u, salt, pkt.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(0u, pkt.data(), dscr)));
                REQUIRE(dec.has_source_packet(7u));
                REQUIRE(rec.seqs == (std::vector<uint64_t>{7u}));
                REQUIRE(dec.active_equation_count() == 0u);
            }

            // (d2) `#1865 P1-5`: 2 committed rows `{R1, R2}` -> RREF runs in Component 0 before Subcase C2!
            {
                dws.reset();
                dscr.reset();
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                REQUIRE(is_ok(dec.add_repair_packet(hr1, wr1.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(hr2, wr2.data(), wire, dscr)));
                REQUIRE(dec.active_equation_count() == 2u);

                const StreamDecoderStats st_before = dec.stats();
                REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                REQUIRE(rec.seqs.empty());
                REQUIRE(!dec.has_source_packet(20u));
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 2u);
                const StreamDecoderStats st_after = dec.stats();
                REQUIRE(st_after.packets_recovered == st_before.packets_recovered);
                REQUIRE(st_after.stage3_deg1_peels == st_before.stage3_deg1_peels);
                REQUIRE(st_after.stage3_dense_cauchy_solves == st_before.stage3_dense_cauchy_solves);
                REQUIRE(st_after.stage3_staircase_pivots == st_before.stage3_staircase_pivots);
                REQUIRE(st_after.singular_holds == st_before.singular_holds);

                // Withhold `{0, 6, 7}`: 3 unknowns across `{R1, R2}` -> 0 recoveries until `0` arrives!
                std::vector<uint8_t> pkt(odd_s);
                for (uint64_t s = 0u; s < 10u; ++s) {
                    if (s == 0u || s == 6u || s == 7u) continue;
                    fill_packet(s, salt, pkt.data(), odd_s);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                REQUIRE(rec.seqs.empty());
                REQUIRE(dec.active_equation_count() == 2u);

                fill_packet(0u, salt, pkt.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(0u, pkt.data(), dscr)));
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{6u, 7u}));
                REQUIRE(dec.active_equation_count() == 0u);
            }

            // (d2-alt) Complementary `{0, 1, 7}` withhold replay on 2 committed rows `{R1, R2}`:
            //          proves `R1` was NOT stuck at `[0, 5)` (otherwise `{0, 1}` would solve early!).
            {
                dws.reset();
                dscr.reset();
                RecoveryRecorder rec{salt, odd_s, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                REQUIRE(is_ok(dec.add_repair_packet(hr1, wr1.data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(hr2, wr2.data(), wire, dscr)));
                REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                REQUIRE(!dec.has_source_packet(20u));
                REQUIRE(dec.active_equation_count() == 2u);

                std::vector<uint8_t> pkt(odd_s);
                for (uint64_t s = 0u; s < 10u; ++s) {
                    if (s == 0u || s == 1u || s == 7u) continue;
                    fill_packet(s, salt, pkt.data(), odd_s);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                REQUIRE(rec.seqs.empty());
                REQUIRE(dec.active_equation_count() == 2u);

                fill_packet(7u, salt, pkt.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(7u, pkt.data(), dscr)));
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u}));
                REQUIRE(dec.active_equation_count() == 0u);
            }
        }

        // (e) `#1862 P1-1` & `#1865 P1-1` Capacity-Pressure Compaction Witnesses (`{false, true}`):
        //     (e1) Exact 16-row suffix-first vs blocks-first same-coord `x` sequence at
        //          `W = 16, max_eqs = 16, S = 4`: MUST compact to `active_equation_count() == 6u`
        //          (matching blocks-first!) and recover `{0, 1}` immediately on Call 17!
        //     (e2) Multi-component valid batch triggering Subcase C2 on `ci = 0` + valid `ci = 1`:
        //          post-commit compaction MUST immediately retire duplicates (`active == 3u`, not `4u`)!
        //     (e3) Default-`StreamConfig` `W = 128` (`max_eqs = 256`, `rank = 24`) 260-repair
        //          redundant same-coord stream MUST stay compacted at `active == 24u` (`0` CapacityExceeded)!
        for (bool verify_mode : {false, true}) {
            constexpr size_t kS4 = 4u;
            const size_t wire4 = stream_repair_wire_bytes(kS4, field);
            const uint64_t salt = 0xA631000500000000ull ^
                                  (uint64_t{verify_mode ? 1u : 0u} << 16u) ^
                                  static_cast<uint64_t>(field);

            // (e1) Exact 16-row suffix-first vs blocks-first (`W = 16, max_eqs = 16, S = 4`):
            {
                StreamConfig cfg{};
                cfg.window_size = 16u;
                cfg.packet_bytes = kS4;
                cfg.parity_field = field;
                cfg.decoder_max_active_repairs = 16u;
                cfg.verify_wire_consistency = verify_mode;
                Workspace ws_sf(StreamDecoder::required_workspace_bytes(cfg));
                Workspace scr_sf(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec_sf{salt, kS4, {}, {}};
                StreamDecoder dec_sf;
                REQUIRE(is_ok(dec_sf.reset(
                    cfg, ws_sf, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_sf))));

                Workspace ws_bf(StreamDecoder::required_workspace_bytes(cfg));
                Workspace scr_bf(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec_bf{salt, kS4, {}, {}};
                StreamDecoder dec_bf;
                REQUIRE(is_ok(dec_bf.reset(
                    cfg, ws_bf, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_bf))));

                const std::pair<uint64_t, uint64_t> suffix_first[16] = {
                    {0u, 12u}, {2u, 12u}, {4u, 12u}, {6u, 12u}, {8u, 12u}, {10u, 12u},
                    {0u, 2u},  {0u, 4u},  {0u, 6u},  {0u, 8u},  {0u, 10u},
                    {2u, 4u},  {2u, 6u},  {2u, 8u},  {2u, 10u}, {4u, 6u},
                };
                const std::pair<uint64_t, uint64_t> blocks_first[16] = {
                    {0u, 2u},  {2u, 4u},  {4u, 6u},  {6u, 8u},  {8u, 10u}, {10u, 12u},
                    {0u, 12u}, {2u, 12u}, {4u, 12u}, {6u, 12u}, {8u, 12u},
                    {0u, 4u},  {0u, 6u},  {0u, 8u},  {0u, 10u}, {2u, 6u},
                };
                for (uint32_t k = 0u; k < 16u; ++k) {
                    std::vector<uint8_t> ws_r, wb_r;
                    RepairHeader hs_r{}, hb_r{};
                    synth_repair(suffix_first[k].first, suffix_first[k].second, c0 + 0u,
                                 field, kS4, salt, ws_r, hs_r);
                    synth_repair(blocks_first[k].first, blocks_first[k].second, c0 + 0u,
                                 field, kS4, salt, wb_r, hb_r);
                    REQUIRE(is_ok(dec_sf.add_repair_packet(hs_r, ws_r.data(), wire4, scr_sf)));
                    REQUIRE(is_ok(dec_bf.add_repair_packet(hb_r, wb_r.data(), wire4, scr_bf)));
                }
                REQUIRE(rec_sf.seqs.empty() && rec_bf.seqs.empty());
                REQUIRE(dec_bf.active_equation_count() == 6u);
                REQUIRE(dec_sf.active_equation_count() == 6u);

                std::vector<uint8_t> wd;
                RepairHeader hd{};
                synth_repair(0u, 2u, c0 + 1u, field, kS4, salt, wd, hd);
                REQUIRE(is_ok(dec_sf.add_repair_packet(hd, wd.data(), wire4, scr_sf)));
                REQUIRE(is_ok(dec_bf.add_repair_packet(hd, wd.data(), wire4, scr_bf)));
                std::sort(rec_sf.seqs.begin(), rec_sf.seqs.end());
                std::sort(rec_bf.seqs.begin(), rec_bf.seqs.end());
                REQUIRE(rec_sf.seqs == (std::vector<uint64_t>{0u, 1u}));
                REQUIRE(rec_bf.seqs == (std::vector<uint64_t>{0u, 1u}));
                REQUIRE(dec_sf.active_equation_count() == 5u);
                REQUIRE(dec_bf.active_equation_count() == 5u);
            }

            // (e2) Multi-component valid batch triggering Subcase C2 on `ci = 0` + valid `ci = 1`:
            {
                StreamConfig cfg{};
                cfg.window_size = 16u;
                cfg.packet_bytes = kS4;
                cfg.parity_field = field;
                cfg.decoder_max_active_repairs = 16u;
                cfg.verify_wire_consistency = verify_mode;
                Workspace ws_mc(StreamDecoder::required_workspace_bytes(cfg));
                Workspace scr_mc(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec_mc{salt, kS4, {}, {}};
                StreamDecoder dec_mc;
                REQUIRE(is_ok(dec_mc.reset(
                    cfg, ws_mc, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_mc))));

                std::vector<uint8_t> w0, w1, w2, w3;
                RepairHeader h0{}, h1{}, h2{}, h3{};
                synth_repair(0u, 10u, c0 + 0u, field, kS4, salt, w0, h0);
                synth_repair(5u, 10u, c0 + 0u, field, kS4, salt, w1, h1);
                synth_repair(0u, 5u, c0 + 0u, field, kS4, salt, w2, h2);
                synth_repair(12u, 16u, c0 + 1u, field, kS4, salt, w3, h3);

                REQUIRE(is_ok(dec_mc.add_repair_packet(h0, w0.data(), wire4, scr_mc)));
                const RepairHeader bh[3] = {h1, h2, h3};
                const uint8_t* bp[3] = {w1.data(), w2.data(), w3.data()};
                const size_t bs[3] = {wire4, wire4, wire4};
                REQUIRE(is_ok(dec_mc.add_repair_batch(bh, bp, bs, 3u, scr_mc)));
                REQUIRE(rec_mc.seqs.empty());
                REQUIRE(dec_mc.active_equation_count() == 3u);
            }

            // (e3) Default-`StreamConfig` `W = 128` (`max_eqs = 256`, `rank = 24`) 260-repair stream:
            {
                StreamConfig cfg{};
                cfg.window_size = 128u;
                cfg.packet_bytes = kS4;
                cfg.parity_field = field;
                cfg.verify_wire_consistency = verify_mode;
                Workspace ws_d(StreamDecoder::required_workspace_bytes(cfg));
                Workspace scr_d(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec_d{salt, kS4, {}, {}};
                StreamDecoder dec_d;
                REQUIRE(is_ok(dec_d.reset(
                    cfg, ws_d, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_d))));

                uint32_t sent = 0u;
                for (uint32_t i = 0u; i < 24u; ++i) {
                    std::vector<uint8_t> wr;
                    RepairHeader hr{};
                    synth_repair(uint64_t{i} * 4u, 96u, c0 + 0u, field, kS4, salt, wr, hr);
                    REQUIRE(is_ok(dec_d.add_repair_packet(hr, wr.data(), wire4, scr_d)));
                    ++sent;
                }
                for (uint32_t i = 0u; i < 24u && sent < 260u; ++i) {
                    for (uint32_t j = i + 1u; j < 24u && sent < 260u; ++j) {
                        std::vector<uint8_t> wr;
                        RepairHeader hr{};
                        synth_repair(uint64_t{i} * 4u, uint64_t{j} * 4u, c0 + 0u,
                                     field, kS4, salt, wr, hr);
                        REQUIRE(is_ok(dec_d.add_repair_packet(hr, wr.data(), wire4, scr_d)));
                        ++sent;
                    }
                }
                REQUIRE(sent == 260u);
                REQUIRE(rec_d.seqs.empty());
                REQUIRE(dec_d.active_equation_count() == 24u);
            }
        }

        // (f) `#1862 P1-2` Wide `E = 1044 > 1024`, `max_eqs = 16`, 19-XOR Batch Witnesses (`{false, true}`):
        //     (f1) Single valid 12-row all-tentative batch (10 same-coord `x` prefixes `[0, 1026)..[0, 1044)`
        //          + `[2, 1044)@x` + `[0, 2)@y`): requires 19 Step-1b XORs (> max_eqs = 16!) and MUST
        //          immediately recover `{0, 1}` bit-exact!
        //     (f2) Strict-mode adversarial mixed committed+tentative variant (`C0=[0,1044)@x`,
        //          `C1=[0,2)@y` committed; 9 tentative prefixes + `[2,1044)@x` + corrupted `[0,2)@z`):
        //          MUST reject with `InvalidArgument` BEFORE commit (`tx_locked` prevents `max_xor_ops`
        //          truncation!) and recover `{0, 1}` when honest `[0, 2)@z` is retransmitted!
        for (bool verify_mode : {false, true}) {
            constexpr size_t kS4 = 4u;
            const size_t wire4 = stream_repair_wire_bytes(kS4, field);
            const uint64_t salt = 0xA631000600000000ull ^
                                  (uint64_t{verify_mode ? 1u : 0u} << 16u) ^
                                  static_cast<uint64_t>(field);
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = kS4;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;
            cfg.decoder_max_active_repairs = 16u;
            cfg.verify_wire_consistency = verify_mode;
            Workspace ws_w(StreamDecoder::required_workspace_bytes(cfg));
            Workspace scr_w(StreamDecoder::required_scratch_bytes(cfg));

            // (f1) All-tentative 12-row 19-XOR batch:
            {
                RecoveryRecorder rec{salt, kS4, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, ws_w, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                std::vector<RepairHeader> bh(12u);
                std::vector<std::vector<uint8_t>> bw(12u);
                std::vector<const uint8_t*> bp(12u);
                std::vector<size_t> bs(12u, wire4);
                for (uint32_t k = 0u; k < 10u; ++k) {
                    synth_repair(0u, 1026u + uint64_t{k} * 2u, c0 + 0u,
                                 field, kS4, salt, bw[k], bh[k]);
                    bp[k] = bw[k].data();
                }
                synth_repair(2u, 1044u, c0 + 0u, field, kS4, salt, bw[10], bh[10]);
                bp[10] = bw[10].data();
                synth_repair(0u, 2u, c0 + 1u, field, kS4, salt, bw[11], bh[11]);
                bp[11] = bw[11].data();

                REQUIRE(is_ok(dec.add_repair_batch(bh.data(), bp.data(), bs.data(), 12u, scr_w)));
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u}));
                REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1u));
                REQUIRE(dec.active_equation_count() == 10u);
            }

            // (f2) Strict-mode mixed committed+tentative 19-XOR contradiction witness:
            if (verify_mode) {
                ws_w.reset();
                scr_w.reset();
                RecoveryRecorder rec{salt, kS4, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, ws_w, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

                std::vector<uint8_t> wc0, wc1;
                RepairHeader hc0{}, hc1{};
                synth_repair(0u, 1044u, c0 + 0u, field, kS4, salt, wc0, hc0);
                synth_repair(0u, 2u, c0 + 1u, field, kS4, salt, wc1, hc1);
                REQUIRE(is_ok(dec.add_repair_packet(hc0, wc0.data(), wire4, scr_w)));
                REQUIRE(is_ok(dec.add_repair_packet(hc1, wc1.data(), wire4, scr_w)));
                REQUIRE(dec.active_equation_count() == 2u);

                std::vector<RepairHeader> bh(11u);
                std::vector<std::vector<uint8_t>> bw(11u);
                std::vector<const uint8_t*> bp(11u);
                std::vector<size_t> bs(11u, wire4);
                for (uint32_t k = 0u; k < 9u; ++k) {
                    synth_repair(0u, 1026u + uint64_t{k} * 2u, c0 + 0u,
                                 field, kS4, salt, bw[k], bh[k]);
                    bp[k] = bw[k].data();
                }
                synth_repair(2u, 1044u, c0 + 0u, field, kS4, salt, bw[9], bh[9]);
                bp[9] = bw[9].data();
                std::vector<uint8_t> w_z_ok;
                synth_repair(0u, 2u, c0 + 2u, field, kS4, salt, w_z_ok, bh[10]);
                bw[10] = w_z_ok;
                bw[10][0] ^= 0x5Au;
                bp[10] = bw[10].data();

                const StreamDecoderStats st_before = dec.stats();
                REQUIRE(dec.add_repair_batch(bh.data(), bp.data(), bs.data(), 11u, scr_w) ==
                        Status::InvalidArgument);
                REQUIRE(rec.seqs.empty());
                REQUIRE(dec.pending_recovered_count() == 0u);
                REQUIRE(dec.active_equation_count() == 2u);
                const StreamDecoderStats st_after = dec.stats();
                REQUIRE(st_after.packets_recovered == st_before.packets_recovered);
                REQUIRE(st_after.stage3_deg1_peels == st_before.stage3_deg1_peels);
                REQUIRE(st_after.stage3_dense_cauchy_solves == st_before.stage3_dense_cauchy_solves);
                REQUIRE(st_after.stage3_staircase_pivots == st_before.stage3_staircase_pivots);
                REQUIRE(st_after.singular_holds == st_before.singular_holds);

                // Retransmit with honest `[0, 2)@z`: recovers `{0, 1}` bit-exact!
                bp[10] = w_z_ok.data();
                REQUIRE(is_ok(dec.add_repair_batch(bh.data(), bp.data(), bs.data(), 11u, scr_w)));
                std::sort(rec.seqs.begin(), rec.seqs.end());
                REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u}));
                REQUIRE(dec.has_source_packet(0u) && dec.has_source_packet(1u));
                REQUIRE(dec.active_equation_count() == 10u);

                // Complementary source-only post-rejection replay (WITHOUT retransmitting):
                // feed `0` (`C1=[0,2)@y` peels `1`) + `[3..1044)` -> intact `C0=[0,1044)@x` peels `2`!
                ws_w.reset();
                scr_w.reset();
                RecoveryRecorder rec_s{salt, kS4, {}, {}};
                StreamDecoder dec_s;
                REQUIRE(is_ok(dec_s.reset(
                    cfg, ws_w, StreamRecoverCallback(&RecoveryRecorder::callback, &rec_s))));
                REQUIRE(is_ok(dec_s.add_repair_packet(hc0, wc0.data(), wire4, scr_w)));
                REQUIRE(is_ok(dec_s.add_repair_packet(hc1, wc1.data(), wire4, scr_w)));
                bp[10] = bw[10].data();
                REQUIRE(dec_s.add_repair_batch(bh.data(), bp.data(), bs.data(), 11u, scr_w) ==
                        Status::InvalidArgument);
                REQUIRE(dec_s.active_equation_count() == 2u);
                std::vector<uint8_t> pkt4(kS4);
                fill_packet(0u, salt, pkt4.data(), kS4);
                REQUIRE(is_ok(dec_s.add_source_packet(0u, pkt4.data(), scr_w)));
                REQUIRE(rec_s.seqs == (std::vector<uint64_t>{1u}));
                for (uint64_t s = 3u; s < 1044u; ++s) {
                    fill_packet(s, salt, pkt4.data(), kS4);
                    REQUIRE(is_ok(dec_s.add_source_packet(s, pkt4.data(), scr_w)));
                }
                std::sort(rec_s.seqs.begin(), rec_s.seqs.end());
                REQUIRE(rec_s.seqs == (std::vector<uint64_t>{1u, 2u}));
                REQUIRE(dec_s.has_source_packet(2u));
                REQUIRE(dec_s.active_equation_count() == 0u);
            }
        }

        // (g) `#1871 R2-P1` Committed-Only Pool-Pressure Drain + Rejected Evicting Chunk Witness:
        //     `W = 32, S = odd_s, decoder_history_windows = 1 (ring_cap = 256), max_eqs = 16,
        //     verify_wire_consistency = true`. A committed-only pool-pressure drain (`had_admitted == false`)
        //     during `R0` recovers `{0, 1}` BEFORE `R1` opens `ev_tx` (evicting `{0, 1, 2}`) and `R2`
        //     (corrupted dup of `R1`) rejects the chunk -> MUST NOT leak `chunk_had_committed_recovery`
        //     into `ev_tx`, so `ev_tx` rolls back cleanly and `{0, 1, 2, 3}` stay retained bit-exact!
        {
            StreamConfig cfg{};
            cfg.window_size = 32u;
            cfg.packet_bytes = odd_s;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap = 256
            cfg.decoder_max_active_repairs = 16u;
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0xA631000700000000ull ^ static_cast<uint64_t>(field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, odd_s, {}, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

            std::vector<uint8_t> pkt(odd_s);
            for (uint64_t s : {uint64_t{2u}, uint64_t{3u}, uint64_t{255u}}) {
                fill_packet(s, salt, pkt.data(), odd_s);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }

            // Commit E_bad = [4, 6)@c0 (corrupted odd-S pad on seq 5), E_good1 = [0, 5)@(c0+1),
            // and E_good2 = [0, 5)@(c0+2).
            std::vector<uint8_t> w_45, w_pad5, w_ebad, w_eg1, w_eg2;
            RepairHeader h_ebad{}, h_pad5{}, h_eg1{}, h_eg2{};
            synth_repair(4u, 6u, c0 + 0u, field, odd_s, salt, w_45, h_ebad);
            make_bad_pad_1(5u, c0 + 0u, w_pad5, h_pad5);
            w_ebad.resize(wire);
            for (size_t b = 0u; b < wire; ++b) {
                w_ebad[b] = static_cast<uint8_t>(w_45[b] ^ w_pad5[b]);
            }
            synth_repair(0u, 5u, c0 + 1u, field, odd_s, salt, w_eg1, h_eg1);
            synth_repair(0u, 5u, c0 + 2u, field, odd_s, salt, w_eg2, h_eg2);

            REQUIRE(is_ok(dec.add_repair_packet(h_ebad, w_ebad.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h_eg1, w_eg1.data(), wire, dscr)));
            REQUIRE(is_ok(dec.add_repair_packet(h_eg2, w_eg2.data(), wire, dscr)));
            REQUIRE(dec.active_equation_count() == 3u);

            // Supply seq 4: E_bad drops to deg-1 on seq 5 and fails odd-S pad check (`BUG-04`
            // retires E_bad), leaving {E_good1, E_good2} solvable on {0, 1} with `!stage3_retire_cert`!
            fill_packet(4u, salt, pkt.data(), odd_s);
            REQUIRE(dec.add_source_packet(4u, pkt.data(), dscr) == Status::InvalidArgument);
            REQUIRE(dec.active_equation_count() == 2u);
            REQUIRE(!dec.has_source_packet(0u) && !dec.has_source_packet(1u));
            REQUIRE(dec.has_source_packet(2u) && dec.has_source_packet(3u));

            // Fill remaining 14 pool slots with valid non-solving repairs on [7, 31):
            for (uint32_t k = 0u; k < 14u; ++k) {
                std::vector<uint8_t> wf;
                RepairHeader hf{};
                synth_repair(7u, 31u, c0 + 10u + k, field, odd_s, salt, wf, hf);
                REQUIRE(is_ok(dec.add_repair_packet(hf, wf.data(), wire, dscr)));
            }
            REQUIRE(dec.active_equation_count() == 16u);

            // Single 3-repair batch: R0=[0,1) triggers committed-only pool drain recovering {0,1};
            // R1=[256,259) opens ev_tx (new_min=3, evicting {0,1,2}); R2=corrupted dup of R1 fails!
            std::vector<uint8_t> wr0, wr1, wr2;
            RepairHeader hr0{}, hr1{}, hr2{};
            synth_repair(0u, 1u, c0 + 30u, field, odd_s, salt, wr0, hr0);
            synth_repair(256u, 259u, c0 + 31u, field, odd_s, salt, wr1, hr1);
            hr2 = hr1;
            wr2 = wr1;
            wr2[0] ^= 0x5Au;

            const RepairHeader bh[3] = {hr0, hr1, hr2};
            const uint8_t* bp[3] = {wr0.data(), wr1.data(), wr2.data()};
            const size_t bs[3] = {wire, wire, wire};
            REQUIRE(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
            REQUIRE(dec.active_equation_count() == 14u);
            std::sort(rec.seqs.begin(), rec.seqs.end());
            REQUIRE(rec.seqs == (std::vector<uint64_t>{0u, 1u}));
            // Critical `#1871 R2-P1` check: `ev_tx` rolled back cleanly, retaining `{0, 1, 2, 3}` bit-exact!
            for (uint64_t s : {uint64_t{0u}, uint64_t{1u}, uint64_t{2u}, uint64_t{3u}}) {
                REQUIRE(dec.has_source_packet(s));
                std::vector<uint8_t> got(odd_s, 0xCCu), exp(odd_s);
                fill_packet(s, salt, exp.data(), odd_s);
                REQUIRE(is_ok(dec.copy_source_packet(s, got.data())));
                REQUIRE(got == exp);
            }
        }
    }

    std::printf("  -> PASS (Wave C-4 + C-4.5 + Pass-2 a63-3 P1-1: BUG-04/05/06/17 + Items 1/2/3 + Trust-Transport + #3.3 + 7-ISA/4T verified!)\n");
}

// ============================================================================
// Test 16: Wave D Track D-3 Breakthroughs (`4B.2`, `4B.1`, `4B.4`)
//   - 16a (`4B.2`): 4,096-entry `s_4`-quotient signed log-domain FWHT Cauchy
//     weights (`GF16`, `E > 1,024`) vs brute-force oracle, aligned/+7/scattered
//     (64K fallback), singularity/overlap/tight-WS rejection, and 7-ISA parity.
//   - 16b (`4B.1`): Adaptive `V_b` (`b=5..14`) + pure-XOR shared-coset `F'_u(y)`
//     (`b=4` & `b>=5`) + `s_4`-quotient `SparsePayloadTree<GF>` (`GF16` & `GF32`
//     w/ `s_4`-factored partial-coset `GF32` weights & root-spectrum elision) +
//     `GF16` `V_8 x V_7(GF8)` factored `V_{15}` transform (`E=6144` & scattered
//     `E=2048`), odd `S`, rollover, 4T ThreadPool, 64-offset exact scratch, 7-ISA.
//   - 16c (`4B.4`): Global rolling 16-row survivor polynomial `Q_gamma(X)`
//     (`W >= 1,024`, `plane_stride <= 8192`): `GF16`/`GF32`, `W=1024/4096`,
//     `hist_win=1/2`, live `verify_wire_consistency` toggling, `copy_source_packet`
//     & duplicate corruption on global-coord IFFT4 leaves, `EvictionTx`/`ComponentTx`
//     rollback, `32768` & `2^40` rollovers, jumbo `S=65536` fallback, 64-offset
//     exact workspace/scratch, 7-ISA + 4T `kDiagChunkFoldParallel`.
// ============================================================================
void test_wave_d_track_d3_breakthroughs() {
    std::printf("[Test 16] Wave D Track D-3 Breakthroughs (4B.2 FWHT, 4B.1 V_b/s4-Tree/V8xV7, 4B.4 Global Q-Fold)...\n");

    const IsaLevel all_isas[] = {IsaLevel::Scalar,
                                 IsaLevel::Neon,
                                 IsaLevel::Ssse3,
                                 IsaLevel::Avx128,
                                 IsaLevel::Avx2,
                                 IsaLevel::Avx2Gfni,
                                 IsaLevel::Avx512,
                                 IsaLevel::Avx512Gfni};

    // ------------------------------------------------------------------------
    // 16a. 4B.2: 4,096-entry s_4-quotient signed log-domain FWHT Cauchy weights
    // ------------------------------------------------------------------------
    {
        auto splitmix64_local = [](uint64_t& x) noexcept -> uint64_t {
            uint64_t z = (x += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
            return z ^ (z >> 31u);
        };
        auto build_xy = [&](uint32_t E, int mode, std::vector<uint16_t>& y, std::vector<uint16_t>& x) {
            y.resize(E);
            x.resize(E);
            if (mode == 0) {
                // Full aligned V_4 cosets (rem == 0 -> pure 4,096-entry s_4 FWHT!)
                for (uint32_t i = 0u; i < E; ++i) {
                    y[i] = omega16(static_cast<uint16_t>(i));
                    x[i] = omega16(static_cast<uint16_t>(0x8000u + i));
                }
            } else if (mode == 1) {
                // Unaligned +7 endpoints (mixed full s_4 cosets + direct remainders!)
                for (uint32_t i = 0u; i < E; ++i) {
                    y[i] = omega16(static_cast<uint16_t>(7u + i));
                    x[i] = omega16(static_cast<uint16_t>(0x8007u + i));
                }
            } else {
                // Scattered points (`(rem_x + rem_y) * E > 262144` -> 64K 2-pass FWHT fallback!)
                uint64_t rng = 0x4B200000ull ^ E;
                std::vector<uint8_t> used(65536u, 0u);
                for (uint32_t i = 0u; i < E; ++i) {
                    uint16_t v = 0u;
                    do {
                        v = static_cast<uint16_t>(splitmix64_local(rng) & 0x7FFFu);
                    } while (used[v] != 0u);
                    used[v] = 1u;
                    y[i] = omega16(v);
                }
                for (uint32_t i = 0u; i < E; ++i) {
                    uint16_t v = 0u;
                    do {
                        v = static_cast<uint16_t>(0x8000u | (splitmix64_local(rng) & 0x7FFFu));
                    } while (used[v] != 0u);
                    used[v] = 1u;
                    x[i] = omega16(v);
                }
            }
        };

        const Gf16LogExpTables& tbl = gf16_log_exp_tables();
        auto verify_weights_exact = [&](const std::vector<uint16_t>& y,
                                        const std::vector<uint16_t>& x,
                                        const poly::CauchyBurstWeights<uint16_t>& w,
                                        bool full_oracle) {
            const uint32_t E = static_cast<uint32_t>(y.size());
            if (full_oracle) {
                // Full O(E^2) brute-force log-sum oracle on EVERY element!
                for (uint32_t i = 0u; i < E; ++i) {
                    uint64_t sa = 0u, sbd = 0u, sb = 0u, sad = 0u;
                    const uint16_t yi = y[i];
                    const uint16_t xi = x[i];
                    for (uint32_t j = 0u; j < E; ++j) {
                        sa += tbl.log_table[yi ^ x[j]];
                        sb += tbl.log_table[xi ^ y[j]];
                        if (j != i) {
                            sbd += tbl.log_table[yi ^ y[j]];
                            sad += tbl.log_table[xi ^ x[j]];
                        }
                    }
                    const uint16_t exp_a = tbl.exp_table[sa % 65535u];
                    const uint16_t exp_bd = tbl.exp_table[sbd % 65535u];
                    const uint16_t exp_b = tbl.exp_table[sb % 65535u];
                    const uint16_t exp_ad = tbl.exp_table[sad % 65535u];
                    const uint16_t exp_rs = gf16_mul_log(exp_a, gf16_inv_log(exp_bd));
                    const uint16_t exp_cs = gf16_mul_log(exp_b, gf16_inv_log(exp_ad));
                    REQUIRE(w.A_at_y[i] == exp_a);
                    REQUIRE(w.B_deriv_at_y[i] == exp_bd);
                    REQUIRE(w.B_at_x[i] == exp_b);
                    REQUIRE(w.A_deriv_at_x[i] == exp_ad);
                    REQUIRE(w.row_scale[i] == exp_rs);
                    REQUIRE(w.col_scale[i] == exp_cs);
                }
            } else {
                // Verify ALL `E` entries of `row_scale == A_at_y / B_deriv_at_y` and
                // `col_scale == B_at_x / A_deriv_at_x` (rules out silent per-entry divergence).
                for (uint32_t i = 0u; i < E; ++i) {
                    REQUIRE(w.A_at_y[i] != 0u);
                    REQUIRE(w.B_deriv_at_y[i] != 0u);
                    REQUIRE(w.B_at_x[i] != 0u);
                    REQUIRE(w.A_deriv_at_x[i] != 0u);
                    REQUIRE(w.row_scale[i] == gf16_mul_log(w.A_at_y[i], gf16_inv_log(w.B_deriv_at_y[i])));
                    REQUIRE(w.col_scale[i] == gf16_mul_log(w.B_at_x[i], gf16_inv_log(w.A_deriv_at_x[i])));
                }
                // Exact O(E) brute-force 6-array check at 16 spread reference points (pins all
                // 6 arrays individually and rules out global c / c^-1 scaling cancellation).
                const uint32_t ref_pts[] = {
                    0u, 1u, 7u, 15u, 16u, 31u, 511u, 1023u, 1024u,
                    2047u, 2048u, 3071u, E - 17u, E - 16u, E - 2u, E - 1u};
                for (uint32_t i : ref_pts) {
                    uint64_t sa = 0u, sbd = 0u, sb = 0u, sad = 0u;
                    const uint16_t yi = y[i];
                    const uint16_t xi = x[i];
                    for (uint32_t j = 0u; j < E; ++j) {
                        sa += tbl.log_table[yi ^ x[j]];
                        sb += tbl.log_table[xi ^ y[j]];
                        if (j != i) {
                            sbd += tbl.log_table[yi ^ y[j]];
                            sad += tbl.log_table[xi ^ x[j]];
                        }
                    }
                    REQUIRE(w.A_at_y[i] == tbl.exp_table[sa % 65535u]);
                    REQUIRE(w.B_deriv_at_y[i] == tbl.exp_table[sbd % 65535u]);
                    REQUIRE(w.B_at_x[i] == tbl.exp_table[sb % 65535u]);
                    REQUIRE(w.A_deriv_at_x[i] == tbl.exp_table[sad % 65535u]);
                }
                // Exact O(E) Cauchy inverse-identity probe on 9 spread rows/cols:
                // sum_a (row_scale[b] * col_scale[a] / (x[a] ^ y[b])) * (1 / (x[a] ^ y[b2])) == (b == b2)!
                for (uint32_t b : {0u, 1u, 7u, 15u, 16u, 511u, E / 2u, E - 17u, E - 1u}) {
                    for (uint32_t b2 : {b, (b + 13u) % E}) {
                        uint16_t acc = 0u;
                        for (uint32_t a = 0u; a < E; ++a) {
                            const uint16_t d1 = static_cast<uint16_t>(x[a] ^ y[b]);
                            const uint16_t d2 = static_cast<uint16_t>(x[a] ^ y[b2]);
                            const uint16_t term = gf16_mul_log(
                                w.col_scale[a], gf16_inv_log(gf16_mul_log(d1, d2)));
                            acc ^= term;
                        }
                        acc = gf16_mul_log(acc, w.row_scale[b]);
                        REQUIRE(acc == ((b == b2) ? uint16_t{1u} : uint16_t{0u}));
                    }
                }
            }
        };

        // Exact boundary E=1024 (untouched direct) + E in {1025, 1536, 2048, 4096} across all 3 modes!
        // Full 6-array O(E^2) oracle runs up through E = 2048 (all 3 modes); E = 4096 verifies all E
        // ratio invariants + 16 spread full-6-array reference points + Cauchy inverse identity!
        for (uint32_t E : {1024u, 1025u, 1536u, 2048u, 4096u}) {
            const size_t ws_req = poly::cauchy_burst_weights_workspace_bytes(Tier::Tier16, E);
            REQUIRE(ws_req > 0u);
            const size_t arr_aligned = ((static_cast<size_t>(E) * sizeof(uint16_t)) + 63u) & ~size_t{63u};
            const size_t outputs_bytes = size_t{6u} * arr_aligned;
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<uint16_t> y, x;
                build_xy(E, mode, y, x);
                Workspace ws(ws_req);
                poly::CauchyBurstWeights<uint16_t> w{};
                REQUIRE(poly::compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, w, ws));
                REQUIRE(w.E == E);
                verify_weights_exact(y, x, w, E <= 2048u);

                // Prove exact 4B.2 dispatch route via Workspace high-water mark (zero new symbols!):
                //   - E > 1024, mode 0/1: EXACTLY 48 KiB (`y_mask+x_mask+conv_x+conv_y = 49,152 B`)
                //     `s_4`-quotient FWHT, succeeding even in a tight `outputs + 64 KiB` workspace
                //     (strictly too small for 272 KiB 64K FWHT and distinct from `run_log_direct`!).
                //   - E > 1024, mode 2: EXACTLY 272 KiB (`y_mask+x_mask+buf64k = 278,528 B`) 64K FWHT.
                if (E > 1024u) {
                    if (mode < 2) {
                        REQUIRE(ws.high_water_mark() == outputs_bytes + 49152u);
                        if (E == 1025u || E == 2048u) {
                            Workspace tight_ws(outputs_bytes + 65536u);
                            poly::CauchyBurstWeights<uint16_t> wt{};
                            REQUIRE(poly::compute_cauchy_burst_weights_gf16(
                                y.data(), x.data(), E, wt, tight_ws));
                            REQUIRE(tight_ws.high_water_mark() == outputs_bytes + 49152u);
                            REQUIRE(std::memcmp(wt.A_at_y, w.A_at_y, E * sizeof(uint16_t)) == 0);
                            REQUIRE(std::memcmp(wt.B_deriv_at_y, w.B_deriv_at_y, E * sizeof(uint16_t)) == 0);
                            REQUIRE(std::memcmp(wt.B_at_x, w.B_at_x, E * sizeof(uint16_t)) == 0);
                            REQUIRE(std::memcmp(wt.A_deriv_at_x, w.A_deriv_at_x, E * sizeof(uint16_t)) == 0);
                            REQUIRE(std::memcmp(wt.row_scale, w.row_scale, E * sizeof(uint16_t)) == 0);
                            REQUIRE(std::memcmp(wt.col_scale, w.col_scale, E * sizeof(uint16_t)) == 0);
                        }
                    } else {
                        REQUIRE(ws.high_water_mark() == outputs_bytes + 278528u);
                    }
                }
            }
        }

        // Singularity rejection (duplicate y, duplicate x, x∩y overlap in full coset & partial
        // rem_x/rem_y remainders) + exact capacity at offset 63!
        for (uint32_t E : {1025u, 2048u}) {
            const size_t ws_req = poly::cauchy_burst_weights_workspace_bytes(Tier::Tier16, E);
            std::vector<uint16_t> y, x;
            build_xy(E, 1, y, x);  // +7 unaligned -> has both full cosets & head/tail remainders!
            Workspace ws(ws_req);
            poly::CauchyBurstWeights<uint16_t> w{};

            // (1) Duplicate y: cross-coset (rem vs full) AND within same partial remainder coset
            {
                std::vector<uint16_t> ydup = y;
                ydup[E - 1u] = ydup[32u];
                ws.reset();
                REQUIRE(!poly::compute_cauchy_burst_weights_gf16(ydup.data(), x.data(), E, w, ws));
                ydup = y;
                ydup[1u] = ydup[0u];
                ws.reset();
                REQUIRE(!poly::compute_cauchy_burst_weights_gf16(ydup.data(), x.data(), E, w, ws));
            }
            // (2) Duplicate x: head-to-tail AND within same partial remainder coset
            {
                std::vector<uint16_t> xdup = x;
                xdup[0u] = xdup[E - 1u];
                ws.reset();
                REQUIRE(!poly::compute_cauchy_burst_weights_gf16(y.data(), xdup.data(), E, w, ws));
                xdup = x;
                xdup[1u] = xdup[0u];
                ws.reset();
                REQUIRE(!poly::compute_cauchy_burst_weights_gf16(y.data(), xdup.data(), E, w, ws));
            }
            // (3) x ∩ y overlap: full-coset AND partial remainder rem_x ∩ rem_y (head & tail)
            {
                std::vector<uint16_t> xov = x;
                xov[500u] = y[200u];
                ws.reset();
                REQUIRE(!poly::compute_cauchy_burst_weights_gf16(y.data(), xov.data(), E, w, ws));
                xov = x;
                xov[0u] = y[0u];
                ws.reset();
                REQUIRE(!poly::compute_cauchy_burst_weights_gf16(y.data(), xov.data(), E, w, ws));
                xov = x;
                xov[E - 1u] = y[E - 1u];
                ws.reset();
                REQUIRE(!poly::compute_cauchy_burst_weights_gf16(y.data(), xov.data(), E, w, ws));
            }
            // (4) Exact capacity at offset 63 succeeds
            {
                std::vector<uint8_t> raw(ws_req + 64u);
                Workspace ext = Workspace::from_external(raw.data() + 63u, ws_req);
                REQUIRE(poly::compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, w, ext));
                REQUIRE(ext.heap_allocations() == 0u);
            }
        }

        // 7-ISA bit-exact parity for 4B.2 (`E = 1536` aligned, +7, scattered)!
        {
            const uint32_t E = 1536u;
            const size_t ws_req = poly::cauchy_burst_weights_workspace_bytes(Tier::Tier16, E);
            Workspace ws(ws_req);
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<uint16_t> y, x;
                build_xy(E, mode, y, x);
                std::vector<uint16_t> ref_rs, ref_cs;
                for (IsaLevel isa : all_isas) {
                    if (!isa_supported(isa)) continue;
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ws.reset();
                    poly::CauchyBurstWeights<uint16_t> w{};
                    REQUIRE(poly::compute_cauchy_burst_weights_gf16(y.data(), x.data(), E, w, ws));
                    std::vector<uint16_t> rs(w.row_scale, w.row_scale + E);
                    std::vector<uint16_t> cs(w.col_scale, w.col_scale + E);
                    if (ref_rs.empty()) {
                        ref_rs = rs;
                        ref_cs = cs;
                    } else {
                        REQUIRE(rs == ref_rs);
                        REQUIRE(cs == ref_cs);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 16b. 4B.1: Adaptive V_b + Pure-XOR F'_u(y) + s_4-Tree + GF16 V_8xV_7
    // ------------------------------------------------------------------------
    {
        ThreadPool pool(4u);

        // (i) Shared-coset pure-XOR `F'_u(y)` derivative at BOTH `b = 4` (`E = 40`) AND
        //     `b >= 5` (`E = 512`, `y = [0..511]`, `x = [512..1023]` inside single `V_{10}` coset!),
        //     plus contiguous-`x` Route 1 (`x_start = 0x8000`, `E = 512`) in BOTH GF16 & GF32!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            struct SharedCase {
                uint32_t E;
                uint32_t x_start;
                size_t S;
                bool expect_shared_deriv;
                bool expect_adaptive_vb;
            };
            const SharedCase scases[] = {
                {40u, 40u, 1409u, true, false},         // b=4 shared V_4 coset (y=[0..39], x=[40..79])
                {600u, 600u, 1409u, true, true},        // b>=5 shared V_b coset (y=[0..599], x=[600..1199])
                {512u, (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : 0x8000u,
                 1409u, false, true},                   // contiguous x -> Route 1 Adaptive V_b
            };
            for (const SharedCase& sc : scases) {
                StreamConfig cfg{};
                cfg.window_size = std::max(64u, next_pow2(sc.E));
                cfg.packet_bytes = sc.S;
                cfg.parity_field = field;
                cfg.decoder_max_active_repairs = sc.E * 2u;
                const uint64_t salt = 0x4B150000ull ^ (uint64_t{sc.E} << 8u) ^
                                      (uint64_t{sc.x_start} & 0xFFFFu) ^ static_cast<uint64_t>(field);
                const size_t dws_req = StreamDecoder::required_workspace_bytes(cfg);
                const size_t dsc_req = StreamDecoder::required_scratch_bytes(cfg);
                std::vector<uint8_t> ws_mem(dws_req + 64u);
                std::vector<uint8_t> sc_mem(dsc_req + 64u);
                Workspace dws = Workspace::from_external(ws_mem.data() + 63u, dws_req);
                Workspace dscr = Workspace::from_external(sc_mem.data() + 63u, dsc_req);
                RecoveryRecorder rec{salt, sc.S, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t wire = dec.repair_wire_bytes();
                std::vector<RepairHeader> hs(sc.E);
                std::vector<std::vector<uint8_t>> reps(sc.E);
                std::vector<const uint8_t*> ptrs(sc.E);
                std::vector<size_t> szs(sc.E, wire);
                const uint16_t rflags = stream_parity_field_flags(field);
                for (uint32_t a = 0u; a < sc.E; ++a) {
                    hs[a] = RepairHeader{0u, sc.E, a, sc.x_start + a, rflags, 0u};
                    compute_oracle_repair(hs[a], sc.S, field, salt, reps[a]);
                    ptrs[a] = reps[a].data();
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), sc.E, dscr)));
                REQUIRE(rec.seqs.size() == sc.E);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(dscr.heap_allocations() == 0u);
                if (sc.expect_shared_deriv) {
                    REQUIRE(detail::stream_decoder_diag_get(kDiagSharedCosetDeriv) == 1u);
                }
                if (sc.expect_adaptive_vb) {
                    REQUIRE(detail::stream_decoder_diag_get(kDiagAdaptiveVbSolves) == 1u);
                }
            }
        }

        // (ii) Route 2 (`s_4`-Quotient `SparsePayloadTree<GF>` + `s_4`-factored GF32 weights):
        //      GF16 & GF32 bursts E in {512, 1024, 2048, 4096}, aligned & +7, odd S, 32768 rollover,
        //      exact 64-offset scratch at E=2048, and 4T ThreadPool dispatch!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            struct TreeCase {
                uint32_t E;
                uint64_t base_seq;
                uint32_t skip_rep;
                size_t S;
                bool use_mt;
            };
            const TreeCase tcases[] = {
                {512u, 0u, 0u, 17u, false},
                {1024u, 32700u, 7u, 1409u, false},   // rollover + +7 unaligned + odd S!
                {2048u, 7u, 5u, 1409u, true},        // +7 unaligned + s_4-factored GF32 + 4T MT!
                {4096u, 0u, 0u, 65u, false},         // aligned large burst + root-spectrum elision!
            };
            for (const TreeCase& tc : tcases) {
                StreamConfig cfg{};
                cfg.window_size = std::max(tc.E, 1024u);
                cfg.packet_bytes = tc.S;
                cfg.parity_field = field;
                cfg.decoder_max_active_repairs = tc.E * 2u;
                const uint64_t salt = 0x4B120000ull ^ (uint64_t{tc.E} << 12u) ^
                                      (tc.base_seq & 0xFFFFu) ^ static_cast<uint64_t>(field);
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
                const size_t dws_req = StreamDecoder::required_workspace_bytes(cfg);
                const size_t dsc_req = StreamDecoder::required_scratch_bytes(cfg);
                std::vector<uint8_t> ws_mem(dws_req + 64u);
                std::vector<uint8_t> sc_mem(dsc_req + 64u);
                const size_t off = (tc.E == 2048u) ? 63u : 0u;
                Workspace dws = Workspace::from_external(ws_mem.data() + off, dws_req);
                Workspace dscr = Workspace::from_external(sc_mem.data() + off, dsc_req);

                RecoveryRecorder rec{salt, tc.S, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t wire = enc.repair_wire_bytes();
                std::vector<uint8_t> pkt(tc.S), dummy(wire);
                RepairHeader dh{};
                for (uint32_t i = 0u; i < tc.E; ++i) {
                    fill_packet(tc.base_seq + i, salt, pkt.data(), tc.S);
                    REQUIRE(is_ok(enc.add_source_packet(tc.base_seq + i, pkt.data())));
                }
                for (uint32_t k = 0u; k < tc.skip_rep; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(dummy.data(), &dh, esc)));
                }
                std::vector<RepairHeader> hs(tc.E);
                std::vector<std::vector<uint8_t>> reps(tc.E, std::vector<uint8_t>(wire));
                std::vector<const uint8_t*> ptrs(tc.E);
                std::vector<size_t> szs(tc.E, wire);
                for (uint32_t k = 0u; k < tc.E; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(reps[k].data(), &hs[k], esc)));
                    ptrs[k] = reps[k].data();
                }
                CountingDispatch cd{pool.parallel_for_fn(), {0u}};
                ParallelForFn pfn = tc.use_mt ? cd.fn(4u) : ParallelForFn{};
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), tc.E, dscr, pfn)));
                REQUIRE(rec.seqs.size() == tc.E);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(dscr.heap_allocations() == 0u);
                if (tc.E >= 1024u) {
                    REQUIRE(detail::stream_decoder_diag_get(kDiagS4TreeSolves) == 1u);
                } else {
                    REQUIRE(detail::stream_decoder_diag_get(kDiagFastASolves) == 1u);
                }
                if (tc.use_mt) {
                    REQUIRE(cd.count() >= 1u);
                }
            }
        }

        // (iii) Route 3 (`GF16` `V_8(GF16) x V_7(GF8)` factored `V_{15}` transform):
        //       `E = 6144` aligned burst (`S = 65` odd, 4T MT, exact offset-63 scratch!) AND
        //       `E = 2048` scattered repair cosets (`K_x4 = 2048 > 320`, `S = 17` odd)!
        {
            ScopedDecoderDiag diag_guard;
            // (a) E = 6144 aligned burst (GF16, odd S = 65, 4T MT, offset 63 exact scratch)
            {
                constexpr uint32_t E = 6144u;
                StreamConfig cfg{};
                cfg.window_size = 8192u;
                cfg.packet_bytes = 65u;
                cfg.parity_field = StreamParityField::GF16;
                cfg.decoder_max_active_repairs = E * 2u;
                const uint64_t salt = 0x4B136144ull;
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
                const size_t dws_req = StreamDecoder::required_workspace_bytes(cfg);
                const size_t dsc_req = StreamDecoder::required_scratch_bytes(cfg);
                std::vector<uint8_t> ws_mem(dws_req + 64u);
                std::vector<uint8_t> sc_mem(dsc_req + 64u);
                Workspace dws = Workspace::from_external(ws_mem.data() + 63u, dws_req);
                Workspace dscr = Workspace::from_external(sc_mem.data() + 63u, dsc_req);

                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t wire = enc.repair_wire_bytes();
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                for (uint32_t i = 0u; i < E; ++i) {
                    fill_packet(i, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(i, pkt.data())));
                }
                std::vector<RepairHeader> hs(E);
                std::vector<std::vector<uint8_t>> reps(E, std::vector<uint8_t>(wire));
                std::vector<const uint8_t*> ptrs(E);
                std::vector<size_t> szs(E, wire);
                for (uint32_t k = 0u; k < E; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(reps[k].data(), &hs[k], esc)));
                    ptrs[k] = reps[k].data();
                }
                CountingDispatch cd{pool.parallel_for_fn(), {0u}};
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_batch(
                    hs.data(), ptrs.data(), szs.data(), E, dscr, cd.fn(4u))));
                REQUIRE(rec.seqs.size() == E);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(dscr.heap_allocations() == 0u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagV8V7FactoredSolves) == 1u);
                REQUIRE(cd.count() >= 1u);
            }
            // (b) E = 2048 scattered (`K_x4 = 2048 > 320`: 1 repair per distinct V_4 coset!)
            {
                constexpr uint32_t E = 2048u;
                StreamConfig cfg{};
                cfg.window_size = 2048u;
                cfg.packet_bytes = 17u;
                cfg.parity_field = StreamParityField::GF16;
                cfg.decoder_max_active_repairs = E * 2u;
                const uint64_t salt = 0x4B132048ull;
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t wire = enc.repair_wire_bytes();
                std::vector<uint8_t> pkt(cfg.packet_bytes), skip_buf(wire);
                RepairHeader skip_h{};
                for (uint32_t i = 0u; i < E; ++i) {
                    fill_packet(i, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(i, pkt.data())));
                }
                std::vector<RepairHeader> hs(E);
                std::vector<std::vector<uint8_t>> reps(E, std::vector<uint8_t>(wire));
                std::vector<const uint8_t*> ptrs(E);
                std::vector<size_t> szs(E, wire);
                for (uint32_t k = 0u; k < E; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(reps[k].data(), &hs[k], esc)));
                    ptrs[k] = reps[k].data();
                    // Skip remaining 15 repairs of this coset so next repair is in a fresh coset!
                    for (uint32_t sk = 1u; sk < 16u; ++sk) {
                        REQUIRE(is_ok(enc.emit_repair(skip_buf.data(), &skip_h, esc)));
                    }
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), E, dscr)));
                REQUIRE(rec.seqs.size() == E);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagV8V7FactoredSolves) == 1u);
            }
        }

        // (iv) 7-ISA parity across `4B.1` Route 2 (`E = 1024, W = 2048`, `K_x4 = K_y4 = 65 >= 64`,
        //      `GF16` & `GF32`, +7 unaligned, odd S = 65), asserting `kDiagS4TreeSolves == 1` per ISA!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            constexpr uint32_t E = 1024u;
            StreamConfig cfg{};
            cfg.window_size = 2048u;
            cfg.packet_bytes = 65u;
            cfg.parity_field = field;
            cfg.decoder_max_active_repairs = E * 2u;
            const uint64_t salt = 0x4B1715A0ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t wire = enc.repair_wire_bytes();
            std::vector<uint8_t> pkt(cfg.packet_bytes), dummy(wire);
            RepairHeader dh{};
            for (uint32_t i = 0u; i < E + 7u; ++i) {
                fill_packet(i, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(i, pkt.data())));
            }
            for (uint32_t sk = 0u; sk < 5u; ++sk) {
                REQUIRE(is_ok(enc.emit_repair(dummy.data(), &dh, esc)));
            }
            std::vector<RepairHeader> hs(E);
            std::vector<std::vector<uint8_t>> reps(E, std::vector<uint8_t>(wire));
            std::vector<const uint8_t*> ptrs(E);
            std::vector<size_t> szs(E, wire);
            for (uint32_t k = 0u; k < E; ++k) {
                REQUIRE(is_ok(enc.emit_repair(reps[k].data(), &hs[k], esc)));
                ptrs[k] = reps[k].data();
            }
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            for (IsaLevel isa : all_isas) {
                if (!isa_supported(isa)) continue;
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                dws.reset();
                dscr.reset();
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                for (uint32_t i = 0u; i < 7u; ++i) {
                    fill_packet(i, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(i, pkt.data(), dscr)));
                }
                detail::stream_decoder_diag_reset();
                const uint64_t pre_allocs = dscr.heap_allocations();
                REQUIRE(is_ok(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), E, dscr)));
                REQUIRE(rec.seqs.size() == E);
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(dscr.heap_allocations() == pre_allocs);
                REQUIRE(detail::stream_decoder_diag_get(kDiagS4TreeSolves) == 1u);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 16c. 4B.4: Global Rolling 16-Row Survivor Polynomial Q_gamma(X) (W >= 1024)
    // ------------------------------------------------------------------------
    {
        ThreadPool pool(4u);
        auto splitmix64_local = [](uint64_t& x) noexcept -> uint64_t {
            uint64_t z = (x += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
            return z ^ (z >> 31u);
        };

        // (i) Uniform scattered loss + mid-stream burst + mismatched key_seed + live verify toggle +
        //     copy_source_packet + 1-bit corrupted duplicate rejection on global-coord IFFT4 leaves,
        //     across GF16 & GF32, W in {1024 (hist=1 & hist=2), 4096}, odd S, 32768 & 2^40 rollovers!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            struct QCase {
                uint32_t W;
                size_t S;
                uint32_t hist_win;
                uint64_t base_seq;
                uint32_t num_src;
                bool expect_global_q;
            };
            const QCase qcases[] = {
                {1024u, 1409u, 2u, 0u, 2400u, true},
                {1024u, 65u, 1u, 32000u, 2200u, true},                       // hist=1 + 32768 rollover!
                {1024u, 65u, 2u, (uint64_t{1u} << 40u) + 999u, 1600u, true}, // 2^40 rollover!
                {4096u, 1408u, 2u, 0u, 4600u, true},                         // 16-bank L2-resident W=4096!
                {1024u, 65536u, 2u, 0u, 1100u, false},                       // jumbo >8KiB/plane fallback!
            };
            for (const QCase& qc : qcases) {
                ScopedDecoderDiag diag_guard;
                StreamConfig ecfg{};
                ecfg.window_size = qc.W;
                ecfg.packet_bytes = qc.S;
                ecfg.parity_field = field;
                ecfg.key_seed = 0x4B400001u ^ qc.W;
                StreamConfig dcfg = ecfg;
                dcfg.decoder_history_windows = qc.hist_win;
                dcfg.key_seed = ecfg.key_seed ^ 0x5A5A5A5Au;  // seed mismatch!
                dcfg.verify_wire_consistency = false;

                const uint64_t salt = 0x4B4C0000ull ^ (uint64_t{qc.W} << 12u) ^
                                      (qc.base_seq & 0xFFFFu) ^ static_cast<uint64_t>(field);
                Workspace ews(StreamEncoder::required_workspace_bytes(ecfg));
                Workspace esc(StreamEncoder::required_scratch_bytes(ecfg));
                const size_t dws_req = StreamDecoder::required_workspace_bytes(dcfg);
                const size_t dsc_req = StreamDecoder::required_scratch_bytes(dcfg);
                std::vector<uint8_t> ws_mem(dws_req + 64u);
                std::vector<uint8_t> sc_mem(dsc_req + 64u);
                Workspace dws = Workspace::from_external(ws_mem.data() + 63u, dws_req);
                Workspace dscr = Workspace::from_external(sc_mem.data() + 63u, dsc_req);

                RecoveryRecorder rec{salt, qc.S, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(ecfg, ews)));
                REQUIRE(is_ok(dec.reset(
                    dcfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                const size_t wire = enc.repair_wire_bytes();
                std::vector<uint8_t> pkt(qc.S), rbuf(wire), tmp(qc.S);
                uint64_t rng = salt ^ 0x99887766ull;
                const uint64_t lthr = static_cast<uint64_t>(0.08 * static_cast<double>(UINT64_MAX));
                double racc = 0.0;
                uint32_t verify_true_probes = 0u;
                uint32_t verify_false_probes = 0u;
                detail::stream_decoder_diag_reset();
                for (uint32_t i = 0u; i < qc.num_src; ++i) {
                    const uint64_t seq = qc.base_seq + i;
                    fill_packet(seq, salt, pkt.data(), qc.S);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    const bool in_burst = (i >= qc.W / 2u && i < qc.W / 2u + 14u);
                    const bool drop = in_burst || (splitmix64_local(rng) < lthr);
                    if (!drop) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                    if (qc.expect_global_q && i > 128u && (i % 331u == 0u) &&
                        detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) > 0u) {
                        // Live verify toggle + copy_source_packet + dup consistency check on in-place
                        // global-coord IFFT4 leaf!
                        const bool want_verify = !dec.config().verify_wire_consistency;
                        REQUIRE(is_ok(dec.set_verify_wire_consistency(want_verify)));
                        REQUIRE(dec.config().verify_wire_consistency == want_verify);
                        uint64_t probe = seq - 64u;
                        bool found_probe = false;
                        for (uint32_t off = 0u; off < 32u; ++off) {
                            if (dec.has_source_packet(seq - 64u - off)) {
                                probe = seq - 64u - off;
                                found_probe = true;
                                break;
                            }
                        }
                        REQUIRE(found_probe);
                        std::vector<uint8_t> exp(qc.S);
                        fill_packet(probe, salt, exp.data(), qc.S);
                        REQUIRE(is_ok(dec.copy_source_packet(probe, tmp.data())));
                        REQUIRE(tmp == exp);
                        REQUIRE(is_ok(dec.add_source_packet(probe, exp.data(), dscr)));
                        std::vector<uint8_t> bad = exp;
                        bad[probe % qc.S] ^= 0x01u;
                        if (want_verify) {
                            REQUIRE(dec.add_source_packet(probe, bad.data(), dscr) ==
                                    Status::InvalidArgument);
                            ++verify_true_probes;
                        } else {
                            REQUIRE(is_ok(dec.add_source_packet(probe, bad.data(), dscr)));
                            ++verify_false_probes;
                        }
                        // Stored bytes must remain bit-exact unchanged in BOTH modes!
                        REQUIRE(is_ok(dec.copy_source_packet(probe, tmp.data())));
                        REQUIRE(tmp == exp);
                    }
                    racc += 0.13;
                    while (racc >= 1.0) {
                        racc -= 1.0;
                        RepairHeader h{};
                        REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, esc)));
                        REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
                    }
                }
                const uint64_t check_lo =
                    (qc.num_src > qc.W) ? (qc.base_seq + qc.num_src - qc.W) : qc.base_seq;
                auto tail_complete = [&]() noexcept -> bool {
                    for (uint64_t s = check_lo; s < qc.base_seq + qc.num_src; ++s) {
                        if (!dec.has_source_packet(s)) return false;
                    }
                    return true;
                };
                for (uint32_t t = 0u; t < 160u && !tail_complete(); ++t) {
                    RepairHeader h{};
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h, esc)));
                    REQUIRE(is_ok(dec.add_repair_packet(h, rbuf.data(), wire, dscr)));
                }
                // Assert ALL 14 forced mid-stream burst packets (`[W/2 .. W/2 + 13]`) were
                // recovered bit-exact before eviction!
                {
                    uint32_t burst_recovered = 0u;
                    const uint64_t burst_lo = qc.base_seq + qc.W / 2u;
                    const uint64_t burst_hi = burst_lo + 14u;
                    for (uint64_t rseq : rec.seqs) {
                        if (rseq >= burst_lo && rseq < burst_hi) {
                            ++burst_recovered;
                        }
                    }
                    REQUIRE(burst_recovered == 14u);
                }
                for (uint64_t s = check_lo; s < qc.base_seq + qc.num_src; ++s) {
                    REQUIRE(dec.has_source_packet(s));
                    fill_packet(s, salt, pkt.data(), qc.S);
                    REQUIRE(is_ok(dec.copy_source_packet(s, tmp.data())));
                    REQUIRE(tmp == pkt);
                }
                REQUIRE(dscr.heap_allocations() == 0u);
                if (qc.expect_global_q) {
                    REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) > 0u);
                    REQUIRE(verify_true_probes >= 1u);
                    REQUIRE(verify_false_probes >= 1u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagGlobalQFoldEvals) > 0u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagNextS1Promoted) > 0u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagMultiAnchorFolds) > 0u);
                    REQUIRE(dec.stats().stage1_chunk_cancellations > 0u);
                    REQUIRE(dec.stats().stage2_chunk_cancellations > 0u);
                } else {
                    REQUIRE(detail::stream_decoder_diag_get(kDiagGlobalQFoldEvals) == 0u);
                }
            }
        }

        // (ii) Unconditional post-mutation `EvictionTx` / `ComponentTx` rollback on active
        //      global-coord `IFFT4` leaves (`W = 1024, hist = 1`), verifying EVERY retained packet
        //      bit-exact + active/unresolved counts BEFORE retrying cleanly!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1409u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 1u;  // ring_cap == 1024 -> seq 1024+ evicts leaf 0!
            cfg.verify_wire_consistency = true;
            const uint64_t salt = 0x4B4E0000ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
            StreamEncoder enc;
            StreamDecoder dec;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(
                cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
            const size_t wire = enc.repair_wire_bytes();
            std::vector<uint8_t> pkt(cfg.packet_bytes), rbuf(wire), tmp(cfg.packet_bytes);

            // Feed 0..1023 with 2 erasures `[700, 701]` and emit 1 repair so global-coord IFFT4
            // leaves (including leaf 0 `[0..15]`) are transformed in-place!
            detail::stream_decoder_diag_reset();
            for (uint32_t s = 0u; s < 1024u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s != 700u && s != 701u) {
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
            }
            RepairHeader h_init{};
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &h_init, esc)));
            REQUIRE(is_ok(dec.add_repair_packet(h_init, rbuf.data(), wire, dscr)));
            REQUIRE(detail::stream_decoder_diag_get(kDiagLeafIfftTransforms) > 0u);
            REQUIRE(dec.unresolved_erasure_count() == 2u);
            REQUIRE(dec.active_equation_count() == 1u);

            // Advance encoder to 1039 and emit an evicting repair (`win_end = 1040`, evicting
            // intact global-coord IFFT4 leaf 0 `[0..15]`).
            for (uint32_t s = 1024u; s < 1040u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            RepairHeader h_evict{};
            std::vector<uint8_t> r_evict(wire);
            REQUIRE(is_ok(enc.emit_repair(r_evict.data(), &h_evict, esc)));

            auto verify_pre_eviction_snapshot = [&]() {
                REQUIRE(dec.unresolved_erasure_count() == 2u);
                REQUIRE(dec.active_equation_count() == 1u);
                REQUIRE(!dec.has_source_packet(1024u));
                for (uint32_t s = 0u; s < 1024u; ++s) {
                    if (s == 700u || s == 701u) {
                        REQUIRE(!dec.has_source_packet(s));
                    } else {
                        REQUIRE(dec.has_source_packet(s));
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(dec.copy_source_packet(s, tmp.data())));
                        REQUIRE(tmp == pkt);
                    }
                }
            };

            // (a) Genuine post-`ev_tx` rollback via 2-repair batch `{h_evict, corrupted_dup}`:
            //     repair 0 opens `ev_tx`, evicts active global-coord IFFT4 leaf 0 `[0..15]`, and
            //     admits tentatively; repair 1 fails duplicate verification -> `Status::InvalidArgument`
            //     unconditionally rolls back `ev_tx` & restores leaf 0 bit-exact!
            {
                std::vector<uint8_t> r_bad = r_evict;
                r_bad[0] ^= 0x01u;
                const RepairHeader bh[2] = {h_evict, h_evict};
                const uint8_t* bp[2] = {r_evict.data(), r_bad.data()};
                const size_t bs[2] = {wire, wire};
                REQUIRE(dec.add_repair_batch(bh, bp, bs, 2u, dscr) == Status::InvalidArgument);
                verify_pre_eviction_snapshot();
            }

            // (b) Unconditional tight-scratch `Status::WorkspaceTooSmall` rollback on evicting
            //     repair (NEVER accepts `Status::Ok`!) + full pre-retry snapshot verification!
            {
                Workspace tight_sc(4096u);
                REQUIRE(dec.add_repair_packet(h_evict, r_evict.data(), wire, tight_sc) ==
                        Status::WorkspaceTooSmall);
                verify_pre_eviction_snapshot();
            }

            // Retry cleanly with sources 1024..1039 + `h_evict` + 1 more repair -> recovers [700, 701]!
            for (uint32_t s = 1024u; s < 1040u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
            }
            REQUIRE(is_ok(dec.add_repair_packet(h_evict, r_evict.data(), wire, dscr)));
            REQUIRE(rec.seqs.size() == 2u);
            REQUIRE(dec.unresolved_erasure_count() == 0u);
            REQUIRE(dec.active_equation_count() == 0u);
            for (uint32_t s = 16u; s < 1040u; ++s) {
                REQUIRE(dec.has_source_packet(s));
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.copy_source_packet(s, tmp.data())));
                REQUIRE(tmp == pkt);
            }
        }

        // (iii) 7-ISA differential parity & 4T ThreadPool parallel 16-row fold (`kDiagChunkFoldParallel > 0`)
        //       on `4B.4` (`W = 1024, S = 1409`, `GF16` & `GF32`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1409u;
            cfg.parity_field = field;
            const uint64_t salt = 0x4B4715A0ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t wire = enc.repair_wire_bytes();
            constexpr uint32_t kN = 1400u;
            std::vector<std::vector<uint8_t>> srcs(kN, std::vector<uint8_t>(cfg.packet_bytes));
            std::vector<uint8_t> drop(kN, 0u);
            std::vector<RepairHeader> hs;
            std::vector<std::vector<uint8_t>> rbufs;
            std::vector<uint32_t> after;
            uint64_t rng = salt ^ 0x13579BDFull;
            for (uint32_t s = 0u; s < kN; ++s) {
                fill_packet(s, salt, srcs[s].data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, srcs[s].data())));
                if (s >= 400u && s < 1340u && (splitmix64_local(rng) % 12u) == 0u) {
                    drop[s] = 1u;
                }
                if (s >= 384u && (s % 8u == 0u)) {
                    RepairHeader h{};
                    std::vector<uint8_t> rw(wire);
                    REQUIRE(is_ok(enc.emit_repair(rw.data(), &h, esc)));
                    hs.push_back(h);
                    rbufs.push_back(std::move(rw));
                    after.push_back(s);
                }
            }
            for (int t = 0; t < 24; ++t) {
                RepairHeader h{};
                std::vector<uint8_t> rw(wire);
                REQUIRE(is_ok(enc.emit_repair(rw.data(), &h, esc)));
                hs.push_back(h);
                rbufs.push_back(std::move(rw));
                after.push_back(kN - 1u);
            }
            std::vector<uint64_t> exp_drops;
            for (uint32_t s = 0u; s < kN; ++s) {
                if (drop[s] != 0u) exp_drops.push_back(s);
            }

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            for (IsaLevel isa : all_isas) {
                if (!isa_supported(isa)) continue;
                const bool run_mt = (isa == supported_isa());
                for (int pass = 0; pass < (run_mt ? 2 : 1); ++pass) {
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ScopedDecoderDiag diag_guard;
                    detail::stream_decoder_diag_reset();
                    ParallelForFn pfn = (pass == 1) ? pool.parallel_for_fn() : ParallelForFn{};
                    dws.reset();
                    dscr.reset();
                    RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                    StreamDecoder dec;
                    REQUIRE(is_ok(dec.reset(
                        cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                    size_t ri = 0u;
                    for (uint32_t s = 0u; s < kN; ++s) {
                        if (drop[s] == 0u) {
                            REQUIRE(is_ok(dec.add_source_packet(s, srcs[s].data(), dscr, pfn)));
                        }
                        while (ri < hs.size() && after[ri] == s) {
                            REQUIRE(is_ok(dec.add_repair_packet(
                                hs[ri], rbufs[ri].data(), wire, dscr, pfn)));
                            ++ri;
                        }
                    }
                    std::sort(rec.seqs.begin(), rec.seqs.end());
                    REQUIRE(rec.seqs == exp_drops);
                    REQUIRE(dec.active_equation_count() == 0u);
                    REQUIRE(detail::stream_decoder_diag_get(kDiagGlobalQFoldEvals) > 0u);
                    if (pass == 1) {
                        REQUIRE(detail::stream_decoder_diag_get(kDiagChunkFoldParallel) > 0u);
                    }
                }
            }
        }

        // (iv) Out-of-order `slot_q == 15`-before-`slot_q == 0` damaged-leaf reconciliation +
        //      mid-coset `delta_ops` late source arrival (`W = 1024, S = 1409`, `GF16` & `GF32`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1409u;
            cfg.parity_field = field;
            const uint64_t salt = 0x4B4F1500ull ^ static_cast<uint64_t>(field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t wire = enc.repair_wire_bytes();
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint32_t s = 0u; s < 1024u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            std::vector<RepairHeader> hs(16u);
            std::vector<std::vector<uint8_t>> rbufs(16u, std::vector<uint8_t>(wire));
            for (uint32_t k = 0u; k < 16u; ++k) {
                REQUIRE(is_ok(enc.emit_repair(rbufs[k].data(), &hs[k], esc)));
            }
            const uint32_t base_gamma = hs[0].repair_coord & ~uint32_t{15u};
            REQUIRE((hs[15].repair_coord & ~uint32_t{15u}) == base_gamma);
            REQUIRE((hs[0].repair_coord & 15u) == 0u);
            REQUIRE((hs[15].repair_coord & 15u) == 15u);

            // Case A: `slot_q == 15` arrives FIRST (dead-lane guard -> intact leaves folded,
            // damaged leaves cancelled directly), then `slot_q == 0..3` reconcile damaged leaves!
            {
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                for (uint32_t s = 0u; s < 1024u; ++s) {
                    if (s == 512u || s == 515u || s == 640u || s == 644u || s == 650u) continue;
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(hs[15], rbufs[15].data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagGlobalQFoldEvals) == 1u);
                REQUIRE(dec.stats().stage1_chunk_cancellations > 0u);
                REQUIRE(dec.stats().stage2_chunk_cancellations == 0u);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    REQUIRE(is_ok(dec.add_repair_packet(hs[k], rbufs[k].data(), wire, dscr)));
                }
                REQUIRE(dec.stats().stage2_chunk_cancellations > 0u);
                std::sort(rec.seqs.begin(), rec.seqs.end());
                const std::vector<uint64_t> exp_rec = {512u, 515u, 640u, 644u, 650u};
                REQUIRE(rec.seqs == exp_rec);
                REQUIRE(dec.active_equation_count() == 0u);
            }

            // Case B: `slot_q == 0` folds damaged leaves -> late source 512 arrives mid-coset
            // (exercising `delta_ops`!) -> `slot_q == 15, 1, 2` recover remaining 4 erasures!
            {
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));
                for (uint32_t s = 0u; s < 1024u; ++s) {
                    if (s == 512u || s == 515u || s == 640u || s == 644u || s == 650u) continue;
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(hs[0], rbufs[0].data(), wire, dscr)));
                REQUIRE(dec.stats().stage2_chunk_cancellations == 2u);
                fill_packet(512u, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(512u, pkt.data(), dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(hs[15], rbufs[15].data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(hs[1], rbufs[1].data(), wire, dscr)));
                REQUIRE(is_ok(dec.add_repair_packet(hs[2], rbufs[2].data(), wire, dscr)));
                std::sort(rec.seqs.begin(), rec.seqs.end());
                const std::vector<uint64_t> exp_rec = {515u, 640u, 644u, 650u};
                REQUIRE(rec.seqs == exp_rec);
                REQUIRE(dec.active_equation_count() == 0u);
            }
        }
    }

    std::printf("  -> PASS (Wave D D-3: 4B.2 s4-FWHT + 4B.1 V_b/F'_u/s4-Tree/V8xV7 + 4B.4 Global Q-Fold 7-ISA/4T/64-offset verified!)\n");
}

// Runs strictly FIRST in `main()` BEFORE any `supported_isa()` / `isa_supported()` /
// `StreamDecoder::reset()` / `get_kernels()` / `gf16_log_exp_tables()` call so Clang TSan
// exercises genuine concurrent first-publication inside `[M2-PGO-3A]` `StreamDecoder::reset()`.
void test_cold_concurrent_decoder_reset_warmup() {
    constexpr uint32_t kThreads = 4u;
    std::atomic<uint32_t> ready{0u};
    std::atomic<bool> go{false};
    std::atomic<uint32_t> ok_cnt{0u};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (uint32_t tid = 0u; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 64u;
            cfg.parity_field =
                ((tid & 1u) == 0u) ? StreamParityField::GF16 : StreamParityField::GF32;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            StreamDecoder dec;
            ready.fetch_add(1u, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            if (is_ok(dec.reset(cfg, dws)) && dec.initialized()) {
                ok_cnt.fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (std::thread& t : workers) {
        t.join();
    }
    REQUIRE(ok_cnt.load(std::memory_order_relaxed) == kThreads);
}

}  // namespace

int main() {
    // [M2-PGO-3A] Must execute strictly BEFORE `supported_isa()` / `isa_supported()` so
    // global kernel-table & GF(2^16) LUT first-publication is exercised concurrently!
    test_cold_concurrent_decoder_reset_warmup();

    std::printf("=== cheetah-rateless Mode 2 StreamEncoder + StreamDecoder Test Suite ===\n");
    std::printf("Host ISA: %s (Scalar=%d, Neon=%d, Ssse3=%d, Avx128=%d, Avx2=%d, Avx2Gfni=%d, Avx512=%d, Avx512Gfni=%d)\n",
                isa_level_name(supported_isa()),
                isa_supported(IsaLevel::Scalar) ? 1 : 0,
                isa_supported(IsaLevel::Neon) ? 1 : 0,
                isa_supported(IsaLevel::Ssse3) ? 1 : 0,
                isa_supported(IsaLevel::Avx128) ? 1 : 0,
                isa_supported(IsaLevel::Avx2) ? 1 : 0,
                isa_supported(IsaLevel::Avx2Gfni) ? 1 : 0,
                isa_supported(IsaLevel::Avx512) ? 1 : 0,
                isa_supported(IsaLevel::Avx512Gfni) ? 1 : 0);

    test_theorem21_oracle();
    test_astra62_singular_staircase();
    test_contiguous_bursts();
    test_periodic_and_staggered_early_emission();
    test_long_stream_dual_rollover();
    test_differential_isa_and_mt_parity();
    test_edge_cases_and_error_handling();
    test_reviewer_regressions();
    test_pass2b_repair_header_and_span_overloads();
    test_wave1_compact_framing();
    test_track_t3_hankel_and_chunk_cap();
    test_wave_b2b_persistent_rref_and_u6();
    test_wave_c2_m2_pgo_1_2_4();
    test_wave_c25_w4_a1_fast_go();
    test_wave_c4_fixes_and_breakthroughs();
    test_wave_d_track_d3_breakthroughs();

    std::printf("ALL MODE 2 STREAM TESTS PASSED (%llu assertions)!\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
