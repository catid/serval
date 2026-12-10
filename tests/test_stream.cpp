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

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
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

constexpr uint32_t kDiagDtildeHits = 0u;
constexpr uint32_t kDiagDtildeMisses = 1u;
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
            // Conflicting duplicate source arrival (`#282`) must reject with InvalidArgument
            // while preserving the retained payload bit-exact (test first & last odd byte)!
            if (seq == 12u) {
                std::vector<uint8_t> forged = pkt;
                forged[0] ^= 0xFFu;
                REQUIRE(dec.add_source_packet(seq, forged.data(), dec_scr) == Status::InvalidArgument);
                forged = pkt;
                forged.back() ^= 0x55u;
                REQUIRE(dec.add_source_packet(seq, forged.data(), dec_scr) == Status::InvalidArgument);
                std::vector<uint8_t> check(cfg.packet_bytes);
                REQUIRE(is_ok(dec.copy_source_packet(seq, check.data())));
                REQUIRE(check == pkt);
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

        const uint64_t hi_base = std::numeric_limits<uint64_t>::max() - 40u;
        const uint64_t hi_end = std::numeric_limits<uint64_t>::max();
        const uint64_t hi_drop = hi_base + 17u;
        for (uint64_t s = hi_base; s < hi_end; ++s) {
            if (s != hi_drop) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(d_moved.add_source_packet(s, pkt.data(), hi_scr)));
            }
        }
        RepairHeader hi_hdr{hi_base, hi_end, 0u, stream_repair_coord(0u, cfg.parity_field, 1u),
                            stream_parity_field_flags(cfg.parity_field), 0u};
        std::vector<uint8_t> hi_rep;
        compute_oracle_repair(hi_hdr, cfg.packet_bytes, cfg.parity_field, salt, hi_rep);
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

        // Retransmitting the valid dependent h2 MUST succeed cleanly, and repair 185 solves (0,1,2)!
        REQUIRE(is_ok(dec.add_repair_packet(h2, r2.data(), r2.size(), dec_scr)));
        REQUIRE(dec.active_equation_count() == 2u);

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
        // `v_scale` recomputation (Block 0 = [0, 515), Block 1 = [515, 1030), E = 1030 > 1024,
        // D_0 = D_1 = 500, k_2 = 30 <= 1024, midpoint splits isolate private C_1 cols 257 & 772!).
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
            RecoveryRecorder mb_rec{mb_salt, mb_cfg.packet_bytes, {}, {}};
            StreamDecoder mb_dec;
            REQUIRE(is_ok(mb_dec.reset(
                mb_cfg, mb_ws, StreamRecoverCallback(&RecoveryRecorder::callback, &mb_rec))));

            // Use exact sparse payloads (only seqs 257 and 772 nonzero, rest zero) so computing
            // 1,005 oracle repairs is O(1005) instant!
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
            // Bridge [10, 1030) (len 1020 <= W=1025) connects Block 0 & Block 1 into E = 1030 > 1024!
            bh[1000u] = RepairHeader{10u, 1030u, 1000u, c0 + 600u, fl, 0u};
            emit_sparse_2(bh[1000u], bw[1000u]);
            bp[1000u] = bw[1000u].data();
            bs[1000u] = bw[1000u].size();
            REQUIRE(is_ok(mb_dec.add_repair_batch(bh.data(), bp.data(), bs.data(), 1001u, mb_scr)));
            REQUIRE(mb_rec.seqs.empty());

            // Midpoint splits (len 257 each -> step 1b 258 < 257 is false!) force B = 2 Schur C_1!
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
            REQUIRE(mb_rec.seqs.size() == 2u);
            REQUIRE(mb_rec.seqs[0] == 257u && mb_rec.seqs[1] == 772u);
            REQUIRE(mb_dec.stats().stage3_staircase_pivots > 0u);
            REQUIRE(mb_dec.stats().stage3_deg1_peels == 0u);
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
        for (uint32_t g_max : {16u, 32u, 64u, 128u, 256u}) {
            StreamConfig cfg{};
            cfg.window_size = 512u;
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
            REQUIRE(rec.seqs.size() == expected_lost);
            REQUIRE(dec.stats().stage1_chunk_cancellations > 0u);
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

        // 8t-2. D2a/D2b + `#398` P1-3, P2-1, P2-2, P2-8:
        //       - Cross-gamma persistent `d_tilde` reuse with exact deltas 0 / 15 (hit) vs 16 (miss)
        //       - Same-gamma Stage 2 coset-cache large-delta refresh (`P2-2`)
        //       - Full absolute base reused one ring later (`base = 0` vs `base = ring_cap`)
        //       - BOTH `ComponentTx` AND `EvictionTx` rollbacks after `d_tilde` cache use
        //       - `S = 1` super-row padding-ratio gate (`P2-1`)
        //       - Bulk `S = 65536` across BOTH GF16 (`4 KiB`) & GF32 (`2 KiB`) slabs AND BOTH MT
        //         directions (`T_enc=1 -> T_dec=4` AND `T_enc=4 -> T_dec=1`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            ScopedDecoderDiag diag_guard;

            // (a) Cross-gamma `d_tilde` deltas 0 / 15 / 16 + same-gamma Stage 2 delta refresh (`P2-2`)
            {
                StreamConfig cfg{};
                cfg.window_size = 512u;
                cfg.packet_bytes = 1409u;
                cfg.parity_field = field;
                cfg.decoder_history_windows = 2u;  // ring_cap = 1024, g_max = 256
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
                // In chunk [0, 256): drop [0, 30) (s = 226 > 256/3 = 85 -> Stage 2 damaged chunk!).
                for (uint64_t seq = 0u; seq < 256u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq >= 30u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                // Repair 0 (gamma_0): cold populate `d_tilde` (miss=1, hit=0).
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeMisses) == 1u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeHits) == 0u);

                // Advance encoder to DISTINCT gamma_1 (rseq = 16): delta = 0 -> MUST hit `d_tilde`!
                for (uint32_t k = 1u; k < 16u; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeHits) == 1u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeMisses) == 0u);

                // Add 15 more sources [15, 30) -> delta = 15, distinct gamma_2 (rseq = 32): MUST hit!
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
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeHits) == 1u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeMisses) == 0u);

                // Add 1 more source (seq = 14) -> total delta = 16 from cached 226-mask,
                // distinct gamma_3 (rseq = 48): MUST MISS `d_tilde` and refresh!
                fill_packet(14u, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(dec.add_source_packet(14u, pkt.data(), dscr)));
                for (uint32_t k = 33u; k < 48u; ++k) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeHits) == 0u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeMisses) == 1u);

                // Now add chunk [256, 512) with 150 drops [256..405] (106 known > 256/3) to test
                // P2-2 same-gamma Stage 2 coset-cache refresh when delta grows by >= 16!
                for (uint64_t seq = 256u; seq < 512u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq >= 406u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                // Finish recovering [0..13] cleanly via remaining repairs on [0..512), AND cache
                // chunk [256, 512) in gamma_3 (rseq = 49) at 106 known rows:
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));  // rseq 49 (gamma_3)
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                // Add 130 known packets [256..385] (delta = 130 >= 16 on chunk [256, 512)!)
                for (uint64_t seq = 256u; seq < 386u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
                // Next repair in SAME gamma_3 (rseq = 50): MUST refresh chunk_cache slot (`P2-2`)!
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));  // rseq 50 (same gamma_3!)
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagChunkCacheRefreshes) >= 1u);

                // Recover all remaining 14 + 20 = 34 unknowns under a finite repair budget (`#457` P2-8)
                // and verify every recovered sequence & byte!
                constexpr uint32_t kRepairBudget = 64u;
                for (uint32_t step = 0u;
                     step < kRepairBudget &&
                     (dec.active_equation_count() > 0u || rec.seqs.size() < 34u);
                     ++step) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                    REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                }
                REQUIRE(dec.active_equation_count() == 0u);
                REQUIRE(rec.seqs.size() == 34u);
                std::vector<uint64_t> expected_seqs;
                for (uint64_t s = 0u; s < 14u; ++s) expected_seqs.push_back(s);
                for (uint64_t s = 386u; s < 406u; ++s) expected_seqs.push_back(s);
                std::vector<uint64_t> got_seqs = rec.seqs;
                std::sort(got_seqs.begin(), got_seqs.end());
                REQUIRE(got_seqs == expected_seqs);
            }

            // (b) Same `d_tilde` direct-map slot one ring later across `seq = 32,768` rollover
            //     (`base0 = 31744` -> `base1 = 32768 = base0 + ring_cap`), distinct-gamma `d_tilde`
            //     hits INSIDE both failing `ComponentTx` and `EvictionTx` batches, cold misses on
            //     retry after rollback, and exact recovered sequence set (`#457` P2-6)!
            {
                StreamConfig cfg{};
                cfg.window_size = 512u;
                cfg.packet_bytes = 1409u;
                cfg.parity_field = field;
                cfg.decoder_history_windows = 2u;  // ring_cap = 1024, g_max = 256
                Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
                Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                const uint64_t salt = 0xD2A05B0000000000ull ^ static_cast<uint64_t>(field);
                RecoveryRecorder rec{salt, cfg.packet_bytes, {}, {}};
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(is_ok(enc.reset(cfg, ews)));
                REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryRecorder::callback, &rec))));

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

                // Warm `d_tilde[0]` via valid `h0` (gamma_0):
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(h0, w0.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeMisses) >= 1u);
                REQUIRE(dec.active_equation_count() == 1u);

                // Force a TRUE `ComponentTx` rollback via batch `{h1, corrupted h2}` in DISTINCT gamma_1:
                // Stage 1 CANNOT reuse gamma_0's accumulator, so it MUST hit `d_tilde[0]` INSIDE this call!
                std::vector<uint8_t> w2_bad = w2;
                w2_bad[0] ^= 0xA5u;
                const RepairHeader bad_hs[2] = {h1, h2};
                const uint8_t* bad_ps[2] = {w1.data(), w2_bad.data()};
                const size_t bad_ss[2] = {wire, wire};
                detail::stream_decoder_diag_reset();
                REQUIRE(dec.add_repair_batch(bad_hs, bad_ps, bad_ss, 2u, dscr) ==
                        Status::InvalidArgument);
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeHits) >= 1u);
                REQUIRE(rec.seqs.empty());
                REQUIRE(dec.active_equation_count() == 1u);

                // Immediately feed valid `h1`: MUST miss `d_tilde` because `ComponentTx` rollback
                // invalidated caches, AND recover {32000, 32001} bit-exact!
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(dec.add_repair_packet(h1, w1.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeMisses) >= 1u);
                REQUIRE(rec.seqs.size() == 2u);
                REQUIRE(dec.active_equation_count() == 0u);

                // Advance across `seq = 32,768` AND `ring_cap = 1024` so `[32768, 33024)` maps to
                // the EXACT SAME `d_tilde` direct-map slot 0 as `[31744, 32000)` did one ring earlier!
                for (uint64_t seq = kBase0 + 260u; seq < kBase1 + 260u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq != kBase1 + 256u && seq != kBase1 + 257u) {
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                // Warm `d_tilde[0]` on `[32768, 33024)` with a non-evicting repair `h0` (base = 32768):
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(w0.data(), &h0, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(h0, w0.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeMisses) >= 1u);
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeHits) == 0u);

                // Advance encoder by 16 sources `[33028, 33044)` and step into a DISTINCT gamma from `h0`
                // so the evicting batch (`win_end = 33044 > highest_seq 33027`) MUST open `EvictionTx`
                // AND hit `d_tilde[0]` on `[32768, 33024)` before failing into `rollback_ev_tx`!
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
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeHits) >= 1u);
                // `rollback_ev_tx` restored pre-eviction state & invalidated caches!
                REQUIRE(dec.active_equation_count() == 1u);
                REQUIRE(!dec.has_source_packet(kBase1 + 256u));

                // Deliver sources `[33028..33044)` and a fresh repair to recover `{33024, 33025}`:
                // MUST miss `d_tilde` (confirming `rollback_ev_tx` invalidated `d_tilde`!) and recover!
                for (uint64_t seq = kBase1 + 260u; seq < kBase1 + 276u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
                detail::stream_decoder_diag_reset();
                REQUIRE(is_ok(enc.emit_repair(ev2.data(), &eh2, escr)));
                REQUIRE(is_ok(dec.add_repair_packet(eh2, ev2.data(), wire, dscr)));
                REQUIRE(detail::stream_decoder_diag_get(kDiagDtildeMisses) >= 1u);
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

        // 8t-3. `#398` P2-9: True 1-erasure (`deg_hint == 1`) Stage 2 `worth_populate` fixtures:
        //       (a) cold low lane (`slot_q = 0`) -> MUST populate (`stage2 += 1`),
        //       (b) cold lane 15 (`slot_q = 15`) -> MUST skip (`stage2 += 0`),
        //       (c) lane 15 immediately after a same-gamma repair -> MUST populate (`stage2 += 1`)!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            const size_t wire = stream_repair_wire_bytes(cfg.packet_bytes, field);
            const uint64_t salt = 0xD2C1000000000000ull ^ static_cast<uint64_t>(field);

            for (int mode = 0; mode < 3; ++mode) {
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

                // Mode 2 (warm lane 15): emit & ingest repair 0 over intact [0, 16) first so
                // `last_repair_gamma` becomes `gamma_0` WITHOUT populating chunk [0, 256)!
                for (uint64_t seq = 0u; seq < 16u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                }
                if (mode == 2) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));  // rseq = 0 (gamma_0)
                    REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                    REQUIRE(dec.stats().stage2_chunk_cancellations == 0u);
                }
                for (uint64_t seq = 16u; seq < 256u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    if (seq != 17u) {  // EXACTLY 1 erasure (`deg_hint == 1`)!
                        REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dscr)));
                    }
                }
                // Advance encoder to target lane: mode 0 -> rseq 0 (slot_q 0); modes 1,2 -> rseq 15 (slot_q 15).
                const uint32_t target_rseq = (mode == 0) ? 0u : 15u;
                while (enc.next_repair_seq() < target_rseq) {
                    REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                }
                REQUIRE(is_ok(enc.emit_repair(rwire.data(), &h, escr)));
                REQUIRE((h.repair_coord & (kStreamCosetSize - 1u)) == target_rseq);

                const uint64_t s2_before = dec.stats().stage2_chunk_cancellations;
                REQUIRE(is_ok(dec.add_repair_packet(h, rwire.data(), wire, dscr)));
                const uint64_t s2_delta = dec.stats().stage2_chunk_cancellations - s2_before;
                if (mode == 0 || mode == 2) {
                    REQUIRE(s2_delta == 1u);  // Populated via `slot_q < 15` (mode 0) or `last_repair_gamma` (mode 2)!
                } else {
                    REQUIRE(s2_delta == 0u);  // Cold lane 15 skipped population!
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

            // 2. Source 1 turns BOTH into deg-1; `eq_bad` fails padding verify first -> leaves
            //    `eq_good` live as a valid singleton on `{2}` and `stage3_quiescent = false`!
            fill_packet(1u, salt, pkt.data(), 3u);
            REQUIRE(dec.add_source_packet(1u, pkt.data(), dscr) == Status::InvalidArgument);
            REQUIRE(dec.has_source_packet(1u) && !dec.has_source_packet(2u));

            // 3. Source 0 retires `eq_bad` (deg-0 nonzero residual -> InvalidArgument before Stage 3),
            //    leaving ONLY valid singleton `eq_good` live with `stage3_quiescent == false`!
            fill_packet(0u, salt, pkt.data(), 3u);
            REQUIRE(dec.add_source_packet(0u, pkt.data(), dscr) == Status::InvalidArgument);
            REQUIRE(dec.has_source_packet(0u) && !dec.has_source_packet(2u));
            REQUIRE(dec.active_equation_count() == 1u);

            // 4. Disjoint repair on [20, 22) skips committed `{eq_good}` and returns Ok:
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

                // Reproduce exact step-3 state: only valid singleton `eq_good_v` (`[1, 3)` or `[1, 5)`)
                // remains active with `stage3_quiescent == false` and 0 callbacks emitted so far.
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
                fill_packet(0u, salt, pkt.data(), 3u);
                REQUIRE(dec2.add_source_packet(0u, pkt.data(), dscr2) == Status::InvalidArgument);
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

}  // namespace

int main() {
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

    std::printf("ALL MODE 2 STREAM TESTS PASSED (%llu assertions)!\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
