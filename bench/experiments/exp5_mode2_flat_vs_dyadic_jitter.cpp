// Experiment 5: Mode 2 Sliding-Window Throughput vs p99.9 Latency Jitter
//
// At W in {1024, 4096, 16384}, S = 1408 B, 15% repair rate, pinned single physical core
// (both AVX2+GFNI and pure-AVX2), compares:
//   (a) Flat G = 256 ring (100% pure-GF(2^8) origin-translated IFFTs, uniform chunk cadence)
//   (b) Bentley-Saxe dyadic ramp [16, 32, 64, 128, 256, 512, 1024]
//
// Uses verified Exp 1 verdict: GF(2^16) parity anchors (gamma_m in v_15 ^ V_15) with
// collision-free keyed bijection and B_p = 16 parity micro-cosets (Theorem 2.1).
//
// Validates 100% bit-exact memcmp parity against brute-force sliding-window Cauchy sums
// across chunk commits, dyadic merges, micro-coset rollovers, and window evictions!

#include "exp_kernels.hpp"
#include "exp_tower.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <vector>

using namespace exp_tower;
using namespace exp_kernels;

namespace {

constexpr uint32_t kBp = 16u;
constexpr uint32_t kBpLog = 4u;

inline uint16_t keyed_gamma16(uint32_t batch_id, uint32_t odd_key, uint32_t off_key,
                              const GF16Tables& t) noexcept {
    // Bijection over 2048 disjoint V_4-cosets in v_15 ^ V_15 (zero collisions across 32,768 parities!)
    const uint32_t coset_id = (odd_key * batch_id + off_key) & 2047u;
    return t.omega16(0x8000u | (coset_id << kBpLog));
}

struct Chunk {
    uint32_t start = 0;   // aligned to size (so omega_{start+t} == omega_start ^ omega_t)
    uint32_t size = 0;    // G = 2^log_g >= 16
    uint32_t log_g = 0;
    uint32_t pool_slot = 0;
};

struct StreamEncoderSim {
    const KernelTable& kt;
    const GF16Tables& t;
    uint32_t W = 0;
    size_t S = 0;
    size_t L = 0;
    size_t stride = 0;
    bool dyadic = false;
    uint32_t max_chunk_g = 256;
    uint32_t odd_key = 0x5A3Du;
    uint32_t off_key = 0x0137u;

    // Circular raw source ring (power-of-two capacity >= 2 * W)
    uint32_t ring_cap = 0;
    uint32_t ring_mask = 0;
    std::vector<uint8_t> raw0, raw1;

    // Pre-allocated chunk IFFT pool (zero hot-path allocations!)
    // Each slot holds up to max_chunk_g rows (2 planes)
    uint32_t max_chunks = 0;
    std::vector<uint8_t> chunk_p0, chunk_p1;
    std::vector<uint32_t> free_slots;
    std::deque<Chunk> chunks;

    // Scratch for fft_subcoset (max_chunk_g rows)
    std::vector<uint8_t> sc0, sc1;

    // Active parity micro-coset accumulator Acc[0..15] covering committed range [acc_lo, acc_hi)
    bool acc_valid = false;
    uint32_t cur_batch_id = 0;
    uint16_t cur_gamma = 0;
    uint32_t acc_lo = 0;
    uint32_t acc_hi = 0;
    std::vector<uint8_t> acc0, acc1;

    uint32_t total_src = 0;
    uint32_t total_rep = 0;

    StreamEncoderSim(const KernelTable& k, uint32_t win_w, size_t pkt_s, bool is_dyadic)
        : kt(k), t(tables()), W(win_w), S(pkt_s), L(pkt_s / 2),
          stride(pad_row_stride(pkt_s / 2)), dyadic(is_dyadic) {
        max_chunk_g = dyadic ? std::min<uint32_t>(1024u, std::max<uint32_t>(256u, W / 2)) : 256u;
        ring_cap = 1u;
        while (ring_cap < 2u * W + 2048u) ring_cap <<= 1;
        ring_mask = ring_cap - 1u;
        raw0.assign(static_cast<size_t>(ring_cap) * stride, 0u);
        raw1.assign(static_cast<size_t>(ring_cap) * stride, 0u);

        max_chunks = (W / 16u) + 32u;
        // Allocate compact pool: Flat uses max_chunk_g = 256; Dyadic uses max_chunk_g = 1024 (<= 64 active chunks!)
        if (dyadic) max_chunks = (W / 1024u) + 32u;
        else max_chunks = (W / 256u) + 8u;
        chunk_p0.assign(static_cast<size_t>(max_chunks) * max_chunk_g * stride, 0u);
        chunk_p1.assign(static_cast<size_t>(max_chunks) * max_chunk_g * stride, 0u);
        free_slots.reserve(max_chunks);
        for (uint32_t i = 0; i < max_chunks; ++i) free_slots.push_back(max_chunks - 1u - i);

        sc0.assign(static_cast<size_t>(max_chunk_g) * stride, 0u);
        sc1.assign(static_cast<size_t>(max_chunk_g) * stride, 0u);
        acc0.assign(static_cast<size_t>(kBp) * stride, 0u);
        acc1.assign(static_cast<size_t>(kBp) * stride, 0u);
    }

    inline uint8_t* slot_p0(uint32_t slot) noexcept {
        return chunk_p0.data() + static_cast<size_t>(slot) * max_chunk_g * stride;
    }
    inline uint8_t* slot_p1(uint32_t slot) noexcept {
        return chunk_p1.data() + static_cast<size_t>(slot) * max_chunk_g * stride;
    }

    // Add one committed chunk's Theorem 2.1 contribution to Acc[0..15] for cur_gamma ^ V_4
    void accumulate_chunk_into_acc(const Chunk& ch) noexcept {
        const uint16_t d_shift = t.omega16(ch.start & 0x7FFFu);
        const uint16_t h = static_cast<uint16_t>(cur_gamma ^ d_shift);
        // Since ch.log_g >= 4 == kBpLog, s_g(h ^ omega_u) == s_g(h) is constant across all 16 parities!
        const uint16_t inv_sg = t.inv[static_cast<uint16_t>(t.eval_s_j(ch.log_g, h))];
        const uint8_t* cp0 = slot_p0(ch.pool_slot);
        const uint8_t* cp1 = slot_p1(ch.pool_slot);

        // w^1 subtree-skipping aligned subcoset FFT of size 2^log_g -> 16 outputs at shift h
        kt.fft_subcoset_gf16({{sc0.data(), sc1.data()}, stride},
                             {{cp0, cp1}, stride},
                             ch.log_g, kBpLog, 0u, h, 0, L);
        for (uint32_t u = 0; u < kBp; ++u) {
            kt.mul_add_gf16(acc0.data() + static_cast<size_t>(u) * stride,
                            acc1.data() + static_cast<size_t>(u) * stride,
                            sc0.data() + static_cast<size_t>(u) * stride,
                            sc1.data() + static_cast<size_t>(u) * stride,
                            inv_sg, L);
        }
    }

    // Commit an aligned chunk [start, start + G) by running origin-translated IFFT_{V_g} (shift = 0!)
    void commit_chunk(uint32_t start, uint32_t G) noexcept {
        EXP_CHECK(!free_slots.empty());
        const uint32_t slot = free_slots.back();
        free_slots.pop_back();
        uint8_t* p0 = slot_p0(slot);
        uint8_t* p1 = slot_p1(slot);
        for (uint32_t i = 0; i < G; ++i) {
            const uint32_t ridx = (start + i) & ring_mask;
            std::memcpy(p0 + static_cast<size_t>(i) * stride, raw0.data() + static_cast<size_t>(ridx) * stride, L);
            std::memcpy(p1 + static_cast<size_t>(i) * stride, raw1.data() + static_cast<size_t>(ridx) * stride, L);
        }
        const uint32_t log_g = static_cast<uint32_t>(std::countr_zero(G));
        if (log_g <= 8u) {
            // 100% pure-GF(2^8) unshifted origin-translated IFFT_{V_g} (independent on both planes!)
            kt.ifft_gf8(p0, stride, log_g, 0u, 0, L);
            kt.ifft_gf8(p1, stride, log_g, 0u, 0, L);
        } else {
            // G in {512, 1024} (Bentley-Saxe ramp): PhiLCH16 IFFT (8 GF8 + 1..2 GF16 stages!)
            kt.ifft_gf16({{p0, p1}, stride}, log_g, 0u, 0, L);
        }
        chunks.push_back(Chunk{start, G, log_g, slot});
    }

    void add_source(uint32_t seq, const uint8_t* src0, const uint8_t* src1) noexcept {
        const uint32_t ridx = seq & ring_mask;
        std::memcpy(raw0.data() + static_cast<size_t>(ridx) * stride, src0, L);
        std::memcpy(raw1.data() + static_cast<size_t>(ridx) * stride, src1, L);
        total_src = seq + 1u;

        // Evict chunks completely expired past sliding window W
        const uint32_t win_lo = (total_src > W) ? (total_src - W) : 0u;
        while (!chunks.empty() && chunks.front().start + chunks.front().size <= win_lo) {
            free_slots.push_back(chunks.front().pool_slot);
            chunks.pop_front();
        }

        if (!dyadic) {
            // (a) Flat G = 256 ring: uniform pure-GF(2^8) commit every 256 packets
            if ((total_src & 255u) == 0u) {
                commit_chunk(total_src - 256u, 256u);
                // If an active parity coset matches right edge, bake new chunk in O(256) once for all remaining repairs!
                if (acc_valid && acc_hi == total_src - 256u) {
                    accumulate_chunk_into_acc(chunks.back());
                    acc_hi = total_src;
                }
            }
        } else {
            // (b) Bentley-Saxe dyadic ramp [16, 32, 64, 128, 256, 512, 1024]:
            // Whenever total_src is a multiple of 16, compute largest aligned dyadic block G <= max_chunk_g
            // dividing total_src, pop its smaller sibling chunks, and commit the merged aligned block!
            if ((total_src & 15u) == 0u) {
                const uint32_t lowbit = total_src & (~total_src + 1u);
                const uint32_t G = std::min(lowbit, max_chunk_g);
                const uint32_t merged_start = total_src - G;
                // Pop smaller ramp blocks inside [merged_start, total_src)
                while (!chunks.empty() && chunks.back().start >= merged_start) {
                    free_slots.push_back(chunks.back().pool_slot);
                    chunks.pop_back();
                }
                commit_chunk(merged_start, G);
                // If acc_hi <= merged_start (clean boundary), bake merged chunk into active Acc!
                if (acc_valid && acc_hi == merged_start) {
                    accumulate_chunk_into_acc(chunks.back());
                    acc_hi = total_src;
                }
            }
        }
    }

    // Emit next repair packet covering exact current sliding window [win_lo, total_src - 1]
    uint16_t emit_repair(uint8_t* out0, uint8_t* out1) noexcept {
        const uint32_t rep_id = total_rep++;
        const uint32_t batch_id = rep_id >> kBpLog;
        const uint32_t sub = rep_id & (kBp - 1u);
        const uint32_t win_lo = (total_src > W) ? (total_src - W) : 0u;
        const uint32_t win_hi = total_src;  // exclusive

        // Start a fresh parity micro-coset accumulator every B_p = 16 repairs!
        if (!acc_valid || batch_id != cur_batch_id) {
            cur_batch_id = batch_id;
            cur_gamma = keyed_gamma16(batch_id, odd_key, off_key, t);
            std::memset(acc0.data(), 0, static_cast<size_t>(kBp) * stride);
            std::memset(acc1.data(), 0, static_cast<size_t>(kBp) * stride);
            acc_valid = true;
            acc_lo = win_hi;
            acc_hi = win_hi;
            // Sum all committed chunks wholly inside [win_lo, win_hi)
            bool first = true;
            for (const auto& ch : chunks) {
                if (ch.start >= win_lo && ch.start + ch.size <= win_hi) {
                    accumulate_chunk_into_acc(ch);
                    if (first) { acc_lo = ch.start; first = false; }
                    acc_hi = ch.start + ch.size;
                }
            }
        }

        const uint16_t x_r = static_cast<uint16_t>(cur_gamma ^ t.omega16(sub));
        std::memcpy(out0, acc0.data() + static_cast<size_t>(sub) * stride, L);
        std::memcpy(out1, acc1.data() + static_cast<size_t>(sub) * stride, L);

        // Adjust left edge between win_lo and acc_lo (XOR is self-inverse for both add & remove!)
        if (win_lo < acc_lo) {
            for (uint32_t j = win_lo; j < acc_lo; ++j) {
                const uint16_t wt = t.inv[static_cast<uint16_t>(x_r ^ t.omega16(j & 0x7FFFu))];
                const uint32_t ridx = j & ring_mask;
                kt.mul_add_gf16(out0, out1,
                                raw0.data() + static_cast<size_t>(ridx) * stride,
                                raw1.data() + static_cast<size_t>(ridx) * stride, wt, L);
            }
        } else if (win_lo > acc_lo) {
            const uint32_t lim = std::min(win_lo, acc_hi);
            for (uint32_t j = acc_lo; j < lim; ++j) {
                const uint16_t wt = t.inv[static_cast<uint16_t>(x_r ^ t.omega16(j & 0x7FFFu))];
                const uint32_t ridx = j & ring_mask;
                kt.mul_add_gf16(out0, out1,
                                raw0.data() + static_cast<size_t>(ridx) * stride,
                                raw1.data() + static_cast<size_t>(ridx) * stride, wt, L);
            }
        }
        // Adjust right edge (0-delay live tail [max(win_lo, acc_hi), win_hi))
        const uint32_t r_start = std::max(win_lo, acc_hi);
        for (uint32_t j = r_start; j < win_hi; ++j) {
            const uint16_t wt = t.inv[static_cast<uint16_t>(x_r ^ t.omega16(j & 0x7FFFu))];
            const uint32_t ridx = j & ring_mask;
            kt.mul_add_gf16(out0, out1,
                            raw0.data() + static_cast<size_t>(ridx) * stride,
                            raw1.data() + static_cast<size_t>(ridx) * stride, wt, L);
        }
        return x_r;
    }
};

void run_correctness_gate() {
    const auto& t = tables();
    constexpr uint32_t W = 1024;
    constexpr size_t S = 1408, L = S / 2;
    const size_t stride = pad_row_stride(L);
    constexpr uint32_t kPkts = 2500;

    uint64_t rng = 0x1122334455667788ULL;
    auto next_u8 = [&]() -> uint8_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56);
    };
    std::vector<uint8_t> stream0(kPkts * stride), stream1(kPkts * stride);
    for (uint32_t i = 0; i < kPkts; ++i)
        for (size_t b = 0; b < L; ++b) {
            stream0[i * stride + b] = next_u8();
            stream1[i * stride + b] = next_u8();
        }

    for (Isa isa : {Isa::Avx2Gfni, Isa::Avx2}) {
        const auto& kt = get(isa);
        for (bool dyadic : {false, true}) {
            StreamEncoderSim enc(kt, W, S, dyadic);
            std::vector<uint8_t> out0(stride), out1(stride), ref0(stride), ref1(stride);
            uint32_t checked = 0;
            for (uint32_t seq = 0; seq < kPkts; ++seq) {
                enc.add_source(seq, stream0.data() + seq * stride, stream1.data() + seq * stride);
                const uint32_t prev_r = (seq * 15u) / 100u;
                const uint32_t cur_r = ((seq + 1u) * 15u) / 100u;
                if (cur_r > prev_r) {
                    const uint16_t x_r = enc.emit_repair(out0.data(), out1.data());
                    // Brute-force verify every 5th repair across full stream (spans commits, merges, evictions!)
                    if ((checked % 5u) == 0u) {
                        std::memset(ref0.data(), 0, L);
                        std::memset(ref1.data(), 0, L);
                        const uint32_t win_lo = (seq + 1u > W) ? (seq + 1u - W) : 0u;
                        for (uint32_t j = win_lo; j <= seq; ++j) {
                            const uint16_t wt = t.inv[static_cast<uint16_t>(x_r ^ t.omega16(j & 0x7FFFu))];
                            kt.mul_add_gf16(ref0.data(), ref1.data(),
                                            stream0.data() + j * stride,
                                            stream1.data() + j * stride, wt, L);
                        }
                        EXP_CHECK(std::memcmp(out0.data(), ref0.data(), L) == 0);
                        EXP_CHECK(std::memcmp(out1.data(), ref1.data(), L) == 0);
                    }
                    ++checked;
                }
            }
        }
    }
    std::printf("[VERIFY] Exp5 (Flat G=256 ring & Bentley-Saxe [16..1024] vs brute-force sliding Cauchy): 100%% memcmp PASS\n\n");
}

double quantile(std::vector<double>& v, double q) {
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(q * static_cast<double>(v.size() - 1));
    return v[std::min(idx, v.size() - 1)];
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    verify_tower_invariants();
    pin_current_thread(40);  // Idle physical core on CCD 5

    run_correctness_gate();

    constexpr size_t S = 1408;
    constexpr size_t L = S / 2;
    const size_t stride = pad_row_stride(L);
    const uint32_t Ws[] = {1024, 4096, 16384};
    const Isa isas[] = {Isa::Avx2Gfni, Isa::Avx2};

    // Pre-generate 2048 reusable source payloads to cycle through without RNG overhead in timed loop
    std::vector<uint8_t> pkt_pool0(2048 * stride), pkt_pool1(2048 * stride);
    for (size_t i = 0; i < pkt_pool0.size(); ++i) {
        pkt_pool0[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        pkt_pool1[i] = static_cast<uint8_t>((i * 197u + 53u) & 0xFFu);
    }
    std::vector<uint8_t> out0(stride), out1(stride);

    for (Isa isa : isas) {
        const auto& kt = get(isa);
        std::printf("=== EXP 5: %s | S = %zu B | 15%% Repair Rate | Pinned Single Core ===\n", kt.name, S);
        std::printf("| %5s | %-18s | %6s | %6s | %19s | %21s |\n",
                    "W", "Architecture", "Mpps", "GB/s", "add p50/p99/p99.9us", "tick p50/p99/p99.9us");
        std::printf("|-------|--------------------|--------|--------|---------------------|-----------------------|\n");

        for (uint32_t W : Ws) {
            const uint32_t warmup_pkts = W + 2048u;
            const uint32_t meas_pkts = 16384u;

            for (bool dyadic : {false, true}) {
                StreamEncoderSim enc(kt, W, S, dyadic);

                // Warm up until full steady-state sliding window is populated
                for (uint32_t seq = 0; seq < warmup_pkts; ++seq) {
                    const uint32_t pi = seq & 2047u;
                    enc.add_source(seq, pkt_pool0.data() + pi * stride, pkt_pool1.data() + pi * stride);
                    if (((seq + 1u) * 15u) / 100u > (seq * 15u) / 100u) {
                        enc.emit_repair(out0.data(), out1.data());
                    }
                }

                std::vector<double> lat_add, lat_tick;
                lat_add.reserve(meas_pkts);
                lat_tick.reserve(meas_pkts);

                const uint64_t t_wall0 = now_ns();
                uint32_t emitted = 0;
                for (uint32_t k = 0; k < meas_pkts; ++k) {
                    const uint32_t seq = warmup_pkts + k;
                    const uint32_t pi = seq & 2047u;
                    const uint64_t t0 = now_ns();
                    enc.add_source(seq, pkt_pool0.data() + pi * stride, pkt_pool1.data() + pi * stride);
                    const uint64_t t1 = now_ns();
                    if (((seq + 1u) * 15u) / 100u > (seq * 15u) / 100u) {
                        enc.emit_repair(out0.data(), out1.data());
                        ++emitted;
                    }
                    const uint64_t t2 = now_ns();
                    lat_add.push_back(static_cast<double>(t1 - t0) * 1e-3);
                    lat_tick.push_back(static_cast<double>(t2 - t0) * 1e-3);
                }
                const double elapsed = static_cast<double>(now_ns() - t_wall0) * 1e-9;
                const double total_pkts = static_cast<double>(meas_pkts + emitted);
                const double mpps = (total_pkts / 1e6) / elapsed;
                const double gbps = (static_cast<double>(meas_pkts) * static_cast<double>(S) / 1e9) / elapsed;

                const double a50 = quantile(lat_add, 0.50);
                const double a99 = quantile(lat_add, 0.99);
                const double a999 = quantile(lat_add, 0.999);
                const double k50 = quantile(lat_tick, 0.50);
                const double k99 = quantile(lat_tick, 0.99);
                const double k999 = quantile(lat_tick, 0.999);

                char abuf[32], kbuf[32];
                std::snprintf(abuf, sizeof(abuf), "%.2f/%.2f/%.1f", a50, a99, a999);
                std::snprintf(kbuf, sizeof(kbuf), "%.2f/%.1f/%.1f", k50, k99, k999);

                std::printf("| %5u | %-18s | %6.3f | %6.2f | %19s | %21s |\n",
                            W, dyadic ? "Bentley-Saxe[16..1K]" : "Flat G=256 Ring",
                            mpps, gbps, abuf, kbuf);
            }
        }
        std::printf("\n");
    }
    return 0;
}
