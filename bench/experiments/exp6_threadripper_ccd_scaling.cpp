// Experiment 6: Threadripper 9980X 8-CCD / 64-Core Parallel Partitioning Cliff
//
// Inspects actual /sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list CCD topology
// (8 physical cores per CCD x 8 CCDs = 64 physical cores) and pins worker threads via
// sched_setaffinity across {1, 4 (1/2 CCD), 8 (1 CCD, 32 MB L3), 16 (2 CCDs),
// 32 (4 CCDs), 64 (8 CCDs)} physical cores for:
//   - (K = 4096,  S = 1408 B)   [  5.77 MB footprint]
//   - (K = 16384, S = 1408 B)   [ 23.07 MB footprint]
//   - (K = 8192,  S = 4096 B)   [ 33.55 MB footprint — exact 1-CCD L3 boundary probe]
//   - (K = 4096,  S = 65536 B)  [268.44 MB footprint — spans 8x32 MB L3]
//
// Compares:
//   (a) Quarter-Plane x Coset-Block Parallelism (2 half-planes x B_cosets row blocks)
//   (b) 256B / 512B Column-Slab Parallelism (zero-barrier slab partitioning across planes)
// on exact Mode 1 Tier-2 PhiLCH16 encode (IFFT_0 + FFT_1, 4 quarter-planes = 2 PhiLCH16 pairs).
// Validates 100% bit-exact memcmp equality against single-threaded reference before timing!

#include "exp_kernels.hpp"
#include "exp_tower.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

using namespace exp_tower;
using namespace exp_kernels;

namespace {

// Zero-overhead spin-barrier persistent thread pool pinned to exact physical CPUs!
class PinnedPool {
public:
    explicit PinnedPool(const std::vector<int>& cpus) : n_(static_cast<int>(cpus.size())) {
        if (n_ <= 1) {
            if (!cpus.empty()) pin_current_thread(cpus[0]);
            return;
        }
        pin_current_thread(cpus[0]);
        workers_.reserve(static_cast<size_t>(n_ - 1));
        for (int t = 1; t < n_; ++t) {
            workers_.emplace_back([this, t, cpu = cpus[static_cast<size_t>(t)]]() {
                pin_current_thread(cpu);
                uint64_t seen = 0;
                while (true) {
                    int spins = 0;
                    while (epoch_.load(std::memory_order_acquire) == seen) {
                        if (++spins < 1024) __builtin_ia32_pause();
                        else std::this_thread::yield();
                    }
                    seen = epoch_.load(std::memory_order_acquire);
                    if (stop_.load(std::memory_order_relaxed)) break;
                    fn_(t, n_);
                    done_.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~PinnedPool() {
        if (n_ > 1) {
            stop_.store(true, std::memory_order_relaxed);
            epoch_.fetch_add(1, std::memory_order_release);
            for (auto& w : workers_) w.join();
        }
    }

    template <typename Fn>
    void run(Fn&& fn) {
        if (n_ <= 1) {
            fn(0, 1);
            return;
        }
        fn_ = fn;
        done_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        fn(0, n_);
        int spins = 0;
        while (done_.load(std::memory_order_acquire) < n_ - 1) {
            if (++spins < 1024) __builtin_ia32_pause();
            else std::this_thread::yield();
        }
    }

    int size() const noexcept { return n_; }

private:
    int n_ = 1;
    std::vector<std::thread> workers_;
    std::function<void(int, int)> fn_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
};

// ============================================================================
// Strategy A: Quarter-Plane x Coset-Block Parallelism
//   Splits 2 independent PhiLCH16 half-planes (P0,P1) and (P2,P3) x B_cosets
//   disjoint row sub-cosets (zero false sharing, works even at small S=1408B!)
// ============================================================================

void run_coset_block_parallel(PinnedPool& pool, const KernelTable& kt,
                              uint8_t* p[4], size_t stride, uint32_t K, uint32_t log_K,
                              size_t L_q, const GF16Tables& tbl) noexcept {
    const int nthreads = pool.size();
    // Pick B_cosets = largest power of 2 such that 2 * B_cosets <= max(2, nthreads)
    // (capped at K/64 so each bottom coset has >= 64 rows for Fused R8/R4!)
    uint32_t log_B = 0;
    while ((2u << (log_B + 1u)) <= static_cast<uint32_t>(nthreads) && (log_B + 1u + 6u) <= log_K) {
        ++log_B;
    }
    const uint32_t B = 1u << log_B;
    const uint32_t sub_log = log_K - log_B;
    const uint32_t sub_N = 1u << sub_log;
    const uint16_t shift1 = tbl.omega16(K);

    // Phase 1 (IFFT_0 bottom sub_log stages): 2 * B independent sub-coset IFFTs!
    pool.run([&](int tid, int nt) {
        const uint32_t total_tasks = 2u * B;
        for (uint32_t task = static_cast<uint32_t>(tid); task < total_tasks; task += static_cast<uint32_t>(nt)) {
            const uint32_t hp = task & 1u;  // half-plane 0 -> (p0,p1), 1 -> (p2,p3)
            const uint32_t b = task >> 1;
            const size_t roff = static_cast<size_t>(b * sub_N) * stride;
            PlaneSlab sub{{p[2 * hp] + roff, p[2 * hp + 1] + roff}, stride};
            kt.ifft_gf16(sub, sub_log, tbl.omega16(b * sub_N), 0, L_q);
        }
    });

    // Phase 2 (IFFT_0 top log_B merge stages): parallelize across 2 half-planes x butterfly indices!
    for (uint32_t st = sub_log; st < log_K; ++st) {
        const uint32_t half = 1u << st;
        const uint32_t num_groups = K >> (st + 1u);
        pool.run([&](int tid, int nt) {
            // Total butterfly units = 2 half-planes * (K / 2) = K units!
            const uint32_t total_bf = K;
            const uint32_t u_beg = (total_bf * static_cast<uint32_t>(tid)) / static_cast<uint32_t>(nt);
            const uint32_t u_end = (total_bf * static_cast<uint32_t>(tid + 1)) / static_cast<uint32_t>(nt);
            for (uint32_t u = u_beg; u < u_end; ++u) {
                const uint32_t hp = (u >= (K >> 1)) ? 1u : 0u;
                const uint32_t local_u = u - hp * (K >> 1);
                const uint32_t grp = local_u >> st;
                const uint32_t idx = local_u & (half - 1u);
                const uint32_t base = grp * (2u * half);
                const uint16_t w = static_cast<uint16_t>(tbl.eval_s_j_omega(st, base));
                const size_t ox = static_cast<size_t>(base + idx) * stride;
                const size_t oy = static_cast<size_t>(base + half + idx) * stride;
                kt.bfly_inv_gf16(p[2 * hp] + ox, p[2 * hp + 1] + ox,
                                 p[2 * hp] + oy, p[2 * hp + 1] + oy, w, L_q);
            }
            (void)num_groups;
        });
    }

    // Phase 3 (FFT_1 top log_B split stages at shift = omega_K)
    for (int st = static_cast<int>(log_K) - 1; st >= static_cast<int>(sub_log); --st) {
        const uint32_t half = 1u << st;
        const uint16_t s_sh = static_cast<uint16_t>(tbl.eval_s_j(static_cast<uint32_t>(st), shift1));
        pool.run([&](int tid, int nt) {
            const uint32_t total_bf = K;
            const uint32_t u_beg = (total_bf * static_cast<uint32_t>(tid)) / static_cast<uint32_t>(nt);
            const uint32_t u_end = (total_bf * static_cast<uint32_t>(tid + 1)) / static_cast<uint32_t>(nt);
            for (uint32_t u = u_beg; u < u_end; ++u) {
                const uint32_t hp = (u >= (K >> 1)) ? 1u : 0u;
                const uint32_t local_u = u - hp * (K >> 1);
                const uint32_t grp = local_u >> st;
                const uint32_t idx = local_u & (half - 1u);
                const uint32_t base = grp * (2u * half);
                const uint16_t w = static_cast<uint16_t>(
                    s_sh ^ tbl.eval_s_j_omega(static_cast<uint32_t>(st), base));
                const size_t ox = static_cast<size_t>(base + idx) * stride;
                const size_t oy = static_cast<size_t>(base + half + idx) * stride;
                kt.bfly_fwd_gf16(p[2 * hp] + ox, p[2 * hp + 1] + ox,
                                 p[2 * hp] + oy, p[2 * hp + 1] + oy, w, L_q);
            }
        });
    }

    // Phase 4 (FFT_1 bottom sub_log stages): 2 * B independent sub-coset FFTs!
    pool.run([&](int tid, int nt) {
        const uint32_t total_tasks = 2u * B;
        for (uint32_t task = static_cast<uint32_t>(tid); task < total_tasks; task += static_cast<uint32_t>(nt)) {
            const uint32_t hp = task & 1u;
            const uint32_t b = task >> 1;
            const size_t roff = static_cast<size_t>(b * sub_N) * stride;
            PlaneSlab sub{{p[2 * hp] + roff, p[2 * hp + 1] + roff}, stride};
            kt.fft_gf16(sub, sub_log, static_cast<uint16_t>(shift1 ^ tbl.omega16(b * sub_N)), 0, L_q);
        }
    });
}

// ============================================================================
// Strategy B: Column-Slab Parallelism (256B / 512B slabs, ZERO internal barriers!)
// ============================================================================

void run_column_slab_parallel(PinnedPool& pool, const KernelTable& kt,
                              uint8_t* p[4], size_t stride, uint32_t K, uint32_t log_K,
                              size_t L_q, size_t slab_bytes, const GF16Tables& tbl) noexcept {
    const uint16_t shift1 = tbl.omega16(K);
    const size_t num_slabs_per_hp = (L_q + slab_bytes - 1u) / slab_bytes;
    const size_t total_slabs = 2u * num_slabs_per_hp;

    pool.run([&](int tid, int nt) {
        for (size_t sidx = static_cast<size_t>(tid); sidx < total_slabs; sidx += static_cast<size_t>(nt)) {
            const size_t hp = sidx / num_slabs_per_hp;
            const size_t local_s = sidx % num_slabs_per_hp;
            const size_t bb = local_s * slab_bytes;
            const size_t be = std::min(bb + slab_bytes, L_q);
            PlaneSlab sl{{p[2 * hp], p[2 * hp + 1]}, stride};
            kt.ifft_gf16(sl, log_K, 0u, bb, be);
            kt.fft_gf16(sl, log_K, shift1, bb, be);
        }
    });
}

double median_vec(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    verify_tower_invariants();

    // 1. Discover physical CCD topology from sysfs!
    auto ccds = discover_physical_ccds();
    std::printf("=== THREADRIPPER CCD TOPOLOGY DISCOVERED (%zu CCDs) ===\n", ccds.size());
    int total_phys = 0;
    for (size_t c = 0; c < ccds.size(); ++c) {
        std::printf("  CCD %zu (%zu phys cores):", c, ccds[c].size());
        for (int cpu : ccds[c]) std::printf(" %d", cpu);
        std::printf("\n");
        total_phys += static_cast<int>(ccds[c].size());
    }
    EXP_CHECK(total_phys >= 64 && ccds.size() == 8);

    // Order CCDs starting from idle interior CCDs (CCD 4, 5, 6, 3, 2, 1, 7, 0) so
    // 1..32T runs sit on 100% idle CCDs away from CPU 0 / background GPU-training host threads!
    const int ccd_order[8] = {4, 5, 6, 3, 2, 1, 7, 0};
    std::vector<int> ordered_phys;
    ordered_phys.reserve(static_cast<size_t>(total_phys));
    for (int idx = 0; idx < 8; ++idx) {
        for (int cpu : ccds[static_cast<size_t>(ccd_order[idx])]) ordered_phys.push_back(cpu);
    }

    const auto& tbl = tables();
    const auto& kt = get(Isa::Avx2Gfni);

    // 2. Correctness gate: prove 100% bit-exact equality between 1T reference,
    //    16T Quarter-Plane x Coset-Block, and 16T 256B Column-Slab!
    {
        constexpr uint32_t K = 4096, log_K = 12;
        constexpr size_t S = 4096, L_q = S / 4;
        const size_t stride = pad_row_stride(L_q);
        std::vector<uint8_t> orig[4];
        for (int q = 0; q < 4; ++q) {
            orig[q].resize(K * stride);
            for (size_t i = 0; i < orig[q].size(); ++i)
                orig[q][i] = static_cast<uint8_t>((i * 73u + q * 41u + 19u) & 0xFFu);
        }
        // 1T Reference
        std::vector<uint8_t> ref[4] = {orig[0], orig[1], orig[2], orig[3]};
        kt.ifft_gf16({{ref[0].data(), ref[1].data()}, stride}, log_K, 0, 0, L_q);
        kt.fft_gf16({{ref[0].data(), ref[1].data()}, stride}, log_K, tbl.omega16(K), 0, L_q);
        kt.ifft_gf16({{ref[2].data(), ref[3].data()}, stride}, log_K, 0, 0, L_q);
        kt.fft_gf16({{ref[2].data(), ref[3].data()}, stride}, log_K, tbl.omega16(K), 0, L_q);

        std::vector<int> cpus16(ordered_phys.begin(), ordered_phys.begin() + 16);
        PinnedPool pool16(cpus16);

        // Verify Strategy A (Coset-Block)
        std::vector<uint8_t> a[4] = {orig[0], orig[1], orig[2], orig[3]};
        uint8_t* ap[4] = {a[0].data(), a[1].data(), a[2].data(), a[3].data()};
        run_coset_block_parallel(pool16, kt, ap, stride, K, log_K, L_q, tbl);
        for (int q = 0; q < 4; ++q) EXP_CHECK(a[q] == ref[q]);

        // Verify Strategy B (256B Column-Slab)
        std::vector<uint8_t> b[4] = {orig[0], orig[1], orig[2], orig[3]};
        uint8_t* bp[4] = {b[0].data(), b[1].data(), b[2].data(), b[3].data()};
        run_column_slab_parallel(pool16, kt, bp, stride, K, log_K, L_q, 256, tbl);
        for (int q = 0; q < 4; ++q) EXP_CHECK(b[q] == ref[q]);
    }
    std::printf("\n[VERIFY] Exp6 (1T ref == 16T Coset-Block == 16T 256B Column-Slab): 100%% memcmp PASS\n\n");

    struct BenchCase {
        uint32_t K;
        size_t S;
        const char* label;
    };
    const BenchCase cases[] = {
        {4096,  1408,  "K=4096,  S=1408B  (  5.77 MB < 1 CCD L3)"},
        {16384, 1408,  "K=16384, S=1408B  ( 23.07 MB < 1 CCD L3)"},
        {8192,  4096,  "K=8192,  S=4096B  ( 33.55 MB ~ 1 CCD L3)"},
        {4096,  65536, "K=4096,  S=65536B (268.44 MB ~ 8 CCD L3)"},
    };
    const int thread_counts[] = {1, 4, 8, 16, 32, 64};

    for (const auto& bc : cases) {
        const uint32_t K = bc.K;
        const uint32_t log_K = static_cast<uint32_t>(std::countr_zero(K));
        const size_t S = bc.S;
        const size_t L_q = (S + 3u) / 4u;  // 4 contiguous quarter-planes
        const size_t stride = pad_row_stride(L_q);
        const double payload_gb = static_cast<double>(K) * static_cast<double>(S) / 1e9;
        const int iters = (K * S <= 35000000u) ? 11 : 5;
        const int warmup = (K * S <= 35000000u) ? 3 : 2;

        std::vector<uint8_t> buf[4];
        const size_t plane_sz = static_cast<size_t>(K) * stride;
        for (int q = 0; q < 4; ++q) {
            buf[q].resize(plane_sz);
            std::memset(buf[q].data(), static_cast<uint8_t>(0x35 + q), plane_sz);
        }
        uint8_t* ptrs[4] = {buf[0].data(), buf[1].data(), buf[2].data(), buf[3].data()};

        std::printf("=== EXP 6 (AVX2+GFNI): %s ===\n", bc.label);
        std::printf("| %7s | %6s | %11s | %10s | %11s | %10s | %11s | %10s |\n",
                    "Threads", "CCDs", "Coset(us)", "Coset GB/s", "Slab256(us)", "S256 GB/s", "Slab512(us)", "S512 GB/s");
        std::printf("|---------|--------|-------------|------------|-------------|------------|-------------|------------|\n");

        double best_1t_gbps = 0.0;
        for (int nt : thread_counts) {
            std::vector<int> cpus(ordered_phys.begin(), ordered_phys.begin() + nt);
            PinnedPool pool(cpus);

            std::vector<double> t_cos, t_s256, t_s512;
            for (int it = -warmup; it < iters; ++it) {
                const double ts = now_sec();
                run_coset_block_parallel(pool, kt, ptrs, stride, K, log_K, L_q, tbl);
                const double dt = (now_sec() - ts) * 1e6;
                if (it >= 0) t_cos.push_back(dt);
            }
            for (int it = -warmup; it < iters; ++it) {
                const double ts = now_sec();
                run_column_slab_parallel(pool, kt, ptrs, stride, K, log_K, L_q, 256, tbl);
                const double dt = (now_sec() - ts) * 1e6;
                if (it >= 0) t_s256.push_back(dt);
            }
            for (int it = -warmup; it < iters; ++it) {
                const double ts = now_sec();
                run_column_slab_parallel(pool, kt, ptrs, stride, K, log_K, L_q, 512, tbl);
                const double dt = (now_sec() - ts) * 1e6;
                if (it >= 0) t_s512.push_back(dt);
            }

            const double mc = median_vec(t_cos);
            const double m256 = median_vec(t_s256);
            const double m512 = median_vec(t_s512);
            const double gc = payload_gb / (mc * 1e-6);
            const double g256 = payload_gb / (m256 * 1e-6);
            const double g512 = payload_gb / (m512 * 1e-6);
            if (nt == 1) best_1t_gbps = std::max({gc, g256, g512});

            const char* ccd_str = (nt == 1) ? "1/8" : (nt == 4) ? "1/2" : (nt == 8) ? "1"
                                : (nt == 16) ? "2" : (nt == 32) ? "4" : "8";
            std::printf("| %7d | %6s | %11.1f | %10.2f | %11.1f | %10.2f | %11.1f | %10.2f |\n",
                        nt, ccd_str, mc, gc, m256, g256, m512, g512);
        }
        std::printf("  (1T baseline peak = %.2f GB/s; note: 256B slabs/hp = %zu -> max %zu slab tasks)\n\n",
                    best_1t_gbps, (L_q + 255u) / 256u, 2u * ((L_q + 255u) / 256u));
    }
    return 0;
}
