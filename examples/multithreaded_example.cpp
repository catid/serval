// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Multi-Threaded Example: Scaling Mode 1 Fountain Encode/Emit/Decode across
// 1..64 cores using cheetah::ThreadPool with physical-core CPU affinity pinning.

#include "cheetah_rateless.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

int main() {
    using namespace cheetah;

    const uint32_t K = 4096u;          // Source packets (T = 4096, Tier 2 GF(2^16))
    const uint32_t e0 = 2048u;         // 50% systematic loss recovered from 2048 repairs
    const size_t S = 16384u;           // 16 KiB per packet (64 MiB source block)
    const size_t repair_wire = FountainEncoder::max_repair_wire_bytes(S);

    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    std::vector<uint32_t> thread_counts = {1u};
    for (uint32_t cand : {4u, 16u, 32u, 64u}) {
        if (hw >= cand) {
            thread_counts.push_back(cand);
        }
    }

    // Allocate source, repair, and output storage once.
    std::vector<uint8_t> src_slab(static_cast<size_t>(K) * S);
    std::vector<uint8_t> rep_slab(static_cast<size_t>(e0) * repair_wire);
    std::vector<uint8_t> out_slab(static_cast<size_t>(K) * S);

    std::vector<const uint8_t*> src_ptrs(K);
    std::vector<uint8_t*> rep_ptrs(e0);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* p = src_slab.data() + static_cast<size_t>(i) * S;
        for (size_t b = 0u; b < S; ++b) {
            p[b] = static_cast<uint8_t>(((i * 113u) ^ (b * 29u) ^ 0x3Cu) & 0xFFu);
        }
        src_ptrs[i] = p;
        out_ptrs[i] = out_slab.data() + static_cast<size_t>(i) * S;
    }
    for (uint32_t r = 0u; r < e0; ++r) {
        rep_ptrs[r] = rep_slab.data() + static_cast<size_t>(r) * repair_wire;
    }

    const double src_gb = static_cast<double>(static_cast<size_t>(K) * S) / 1e9;
    const double rep_gb = static_cast<double>(static_cast<size_t>(e0) * S) / 1e9;

    std::printf("multithreaded_example: K=%u x %zu B (%.1f MB block, %u lost = 50%%) via %s\n",
                K, S, src_gb * 1e3, e0, isa_level_name(active_isa()));

    for (uint32_t nt : thread_counts) {
        ThreadPool pool(nt, (nt > 1u) ? AffinityPolicy::PhysicalFirst : AffinityPolicy::None);
        ParallelForFn pfor = (nt > 1u) ? pool.parallel_for_fn() : ParallelForFn{};

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace enc_scratch(FountainEncoder::required_emit_scratch_bytes(K, S, nt));
        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, {}, nt));

        FountainEncoder encoder;
        if (const Status st = encoder.reset(K, S, enc_ws); st != Status::Ok) {
            std::fprintf(stderr, "[%uT] encoder.reset failed: %s\n", nt, status_string(st));
            return 1;
        }

        const auto t0 = std::chrono::steady_clock::now();
        if (const Status st = encoder.encode_block(src_ptrs.data(), pfor); st != Status::Ok) {
            std::fprintf(stderr, "[%uT] encode_block failed: %s\n", nt, status_string(st));
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (const Status st = encoder.emit_repair_batch(0u, e0, rep_ptrs.data(), enc_scratch, pfor);
            st != Status::Ok) {
            std::fprintf(stderr, "[%uT] emit_repair_batch failed: %s\n", nt, status_string(st));
            return 1;
        }
        const auto t2 = std::chrono::steady_clock::now();

        FountainDecoder decoder;
        if (const Status st = decoder.reset(K, S, dec_ws); st != Status::Ok) {
            std::fprintf(stderr, "[%uT] decoder.reset failed: %s\n", nt, status_string(st));
            return 1;
        }
        // Drop every odd source packet (2048 lost) and feed 2048 repairs.
        for (uint32_t i = 0u; i < K; i += 2u) {
            if (const Status st = decoder.add_packet(i, src_ptrs[i], S); st != Status::Ok) {
                std::fprintf(stderr, "[%uT] add_packet(src=%u) failed: %s\n", nt, i, status_string(st));
                return 1;
            }
        }
        for (uint32_t r = 0u; r < e0; ++r) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, r);
            if (const Status st = decoder.add_packet(pid, rep_ptrs[r], repair_wire);
                st != Status::Ok) {
                std::fprintf(stderr, "[%uT] add_packet(rep=%u) failed: %s\n", nt, r, status_string(st));
                return 1;
            }
        }

        std::memset(out_slab.data(), 0, out_slab.size());
        const auto t3 = std::chrono::steady_clock::now();
        if (const Status st = decoder.decode(out_ptrs.data(), pfor); st != Status::Ok) {
            std::fprintf(stderr, "[%uT] decode failed: %s\n", nt, status_string(st));
            return 1;
        }
        const auto t4 = std::chrono::steady_clock::now();

        for (uint32_t i = 0u; i < K; ++i) {
            if (std::memcmp(src_ptrs[i], out_ptrs[i], S) != 0) {
                std::fprintf(stderr, "[%uT] Verification mismatch at source packet %u!\n", nt, i);
                return 1;
            }
        }

        const double enc_s = std::chrono::duration<double>(t1 - t0).count();
        const double emit_s = std::chrono::duration<double>(t2 - t1).count();
        const double dec_s = std::chrono::duration<double>(t4 - t3).count();

        std::printf("  [%2uT] enc_ifft %6.2f GB/s | emit_2048 %6.2f GB/s | decode %6.2f GB/s | "
                    "regime=%s | verified\n",
                    nt,
                    src_gb / enc_s,
                    rep_gb / emit_s,
                    src_gb / dec_s,
                    fountain_regime_name(decoder.last_regime_used()));
    }

    return 0;
}
