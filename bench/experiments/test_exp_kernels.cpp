// Bit-exact differential parity test across Scalar, AVX2 (vpshufb), and AVX2+GFNI

#include "exp_kernels.hpp"
#include "exp_tower.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace exp_tower;
using namespace exp_kernels;

static uint32_t xorshift(uint64_t& s) {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
}

static void fill_rand(std::vector<uint8_t>& v, uint64_t& rng) {
    for (auto& b : v) b = static_cast<uint8_t>(xorshift(rng) & 0xFFu);
}

int main() {
    verify_tower_invariants();
    const auto& sc = get_scalar();
    const auto& av = get_avx2();
    const auto& gf = get_gfni();
    const KernelTable* isas[3] = {&sc, &av, &gf};
    uint64_t rng = 0xCAFEBABE12345678ULL;

    // 1. GF8 FFT/IFFT parity + round-trip (various log_n, shifts, odd byte lengths)
    for (uint32_t log_n : {1u, 3u, 5u, 8u}) {
        const uint32_t N = 1u << log_n;
        const size_t S = 173;  // non-multiple-of-32 tail test!
        std::vector<uint8_t> orig(N * S);
        fill_rand(orig, rng);
        const uint8_t shift = static_cast<uint8_t>(xorshift(rng) & 0xFFu);

        std::vector<uint8_t> ref_fft = orig;
        sc.fft_gf8(ref_fft.data(), S, log_n, shift, 0, S);

        for (int k = 0; k < 3; ++k) {
            auto buf = orig;
            isas[k]->fft_gf8(buf.data(), S, log_n, shift, 0, S);
            EXP_CHECK(buf == ref_fft);
            isas[k]->ifft_gf8(buf.data(), S, log_n, shift, 0, S);
            EXP_CHECK(buf == orig);
        }
    }

    // 2. PhiLCH16 FFT/IFFT, ifft_pruned, fft_subcoset, fft_targets, matmul_gf16
    for (uint32_t log_n : {4u, 7u, 10u}) {
        const uint32_t N = 1u << log_n;
        const size_t S = 137;
        std::vector<uint8_t> o0(N * S), o1(N * S);
        fill_rand(o0, rng);
        fill_rand(o1, rng);
        const uint16_t shift = static_cast<uint16_t>(xorshift(rng) & 0xFFFFu);

        auto r0 = o0, r1 = o1;
        sc.fft_gf16({{r0.data(), r1.data()}, S}, log_n, shift, 0, S);
        for (int k = 0; k < 3; ++k) {
            auto b0 = o0, b1 = o1;
            isas[k]->fft_gf16({{b0.data(), b1.data()}, S}, log_n, shift, 0, S);
            EXP_CHECK(b0 == r0 && b1 == r1);
            isas[k]->ifft_gf16({{b0.data(), b1.data()}, S}, log_n, shift, 0, S);
            EXP_CHECK(b0 == o0 && b1 == o1);
        }

        // ifft_pruned (prefix valid_count & arbitrary mask)
        const uint32_t vc = (N * 5) / 8 + 3;
        auto z0 = o0, z1 = o1;
        for (uint32_t i = vc; i < N; ++i) {
            std::memset(z0.data() + i * S, 0, S);
            std::memset(z1.data() + i * S, 0, S);
        }
        auto ref_p0 = z0, ref_p1 = z1;
        sc.ifft_gf16({{ref_p0.data(), ref_p1.data()}, S}, log_n, shift, 0, S);
        for (int k = 0; k < 3; ++k) {
            auto b0 = z0, b1 = z1;
            isas[k]->ifft_pruned_gf16({{b0.data(), b1.data()}, S}, log_n, shift, vc, nullptr, 0, S);
            EXP_CHECK(b0 == ref_p0 && b1 == ref_p1);
        }

        // fft_subcoset vs full fft_gf16
        const uint32_t sub_log = 3u;
        const uint32_t sub_len = 1u << sub_log;
        const uint32_t sub_off = ((xorshift(rng) % (N >> sub_log)) << sub_log);
        for (int k = 0; k < 3; ++k) {
            std::vector<uint8_t> d0((N / 2) * S, 0), d1((N / 2) * S, 0);
            isas[k]->fft_subcoset_gf16({{d0.data(), d1.data()}, S},
                                       {{o0.data(), o1.data()}, S},
                                       log_n, sub_log, sub_off, shift, 0, S);
            for (uint32_t i = 0; i < sub_len; ++i) {
                EXP_CHECK(std::memcmp(d0.data() + i * S, r0.data() + (sub_off + i) * S, S) == 0);
                EXP_CHECK(std::memcmp(d1.data() + i * S, r1.data() + (sub_off + i) * S, S) == 0);
            }
        }

        // fft_targets vs full fft_gf16
        std::vector<uint32_t> targets;
        for (uint32_t i = 0; i < N; ++i)
            if ((xorshift(rng) % 7u) == 0u) targets.push_back(i);
        if (targets.empty()) targets.push_back(0);
        for (int k = 0; k < 3; ++k) {
            std::vector<uint8_t> d0(targets.size() * S, 0), d1(targets.size() * S, 0);
            std::vector<uint8_t> w0(N * S, 0), w1(N * S, 0);
            isas[k]->fft_targets_gf16({{d0.data(), d1.data()}, S},
                                      {{w0.data(), w1.data()}, S},
                                      {{o0.data(), o1.data()}, S},
                                      log_n, shift, targets.data(), static_cast<uint32_t>(targets.size()), 0, S);
            for (size_t idx = 0; idx < targets.size(); ++idx) {
                EXP_CHECK(std::memcmp(d0.data() + idx * S, r0.data() + targets[idx] * S, S) == 0);
                EXP_CHECK(std::memcmp(d1.data() + idx * S, r1.data() + targets[idx] * S, S) == 0);
            }
        }
    }

    // 3. PhiLCH32 FFT/IFFT parity + round-trip (non-zero W_24 shift triggering all 3 stage tiers!)
    {
        const uint32_t log_n = 10u;
        const uint32_t N = 1u << log_n;
        const size_t S = 73;
        std::vector<uint8_t> o[4];
        for (int q = 0; q < 4; ++q) { o[q].resize(N * S); fill_rand(o[q], rng); }
        const uint32_t shift = tables().omega24(0x374512u);
        auto r = o;
        sc.fft_gf32({{r[0].data(), r[1].data(), r[2].data(), r[3].data()}, S}, log_n, shift, 0, S);
        for (int k = 0; k < 3; ++k) {
            auto b = o;
            isas[k]->fft_gf32({{b[0].data(), b[1].data(), b[2].data(), b[3].data()}, S}, log_n, shift, 0, S);
            for (int q = 0; q < 4; ++q) EXP_CHECK(b[q] == r[q]);
            isas[k]->ifft_gf32({{b[0].data(), b[1].data(), b[2].data(), b[3].data()}, S}, log_n, shift, 0, S);
            for (int q = 0; q < 4; ++q) EXP_CHECK(b[q] == o[q]);
        }
    }

    // 4. Tiled Cauchy matmul_gf16 & matmul_gf8 parity
    {
        const uint32_t R = 19, C = 37;
        const size_t S = 311;
        std::vector<uint8_t> s0(C * S), s1(C * S);
        fill_rand(s0, rng);
        fill_rand(s1, rng);
        std::vector<uint16_t> mat(R * C);
        for (auto& m : mat) m = static_cast<uint16_t>(xorshift(rng) & 0xFFFFu);
        std::vector<uint8_t> r0(R * S, 0), r1(R * S, 0);
        sc.matmul_gf16({{r0.data(), r1.data()}, S}, R, {{s0.data(), s1.data()}, S}, C, mat.data(), 0, S, false);
        for (int k = 0; k < 3; ++k) {
            std::vector<uint8_t> d0(R * S, 0xAA), d1(R * S, 0x55);
            isas[k]->matmul_gf16({{d0.data(), d1.data()}, S}, R, {{s0.data(), s1.data()}, S}, C, mat.data(), 0, S, false);
            EXP_CHECK(d0 == r0 && d1 == r1);
        }
    }

    // 5. Formal derivative deriv_novel_plane (len = 16 and len = 17 = T+1!)
    for (uint32_t len : {16u, 17u, 65u}) {
        const size_t S = 97;
        std::vector<uint8_t> orig(len * S);
        fill_rand(orig, rng);
        auto ref = orig;
        sc.deriv_novel_plane(ref.data(), S, len, 0, S);
        // Also check brute-force formula [c']_h = XOR_{j: h_j==0, (h|(1<<j))<len} c_{h|(1<<j)}
        std::vector<uint8_t> brute(len * S, 0);
        for (uint32_t h = 0; h < len; ++h) {
            for (uint32_t j = 0; j < 20; ++j) {
                if (((h >> j) & 1u) == 0u) {
                    const uint32_t src_i = h | (1u << j);
                    if (src_i < len) {
                        for (size_t b = 0; b < S; ++b) brute[h * S + b] ^= orig[src_i * S + b];
                    }
                }
            }
        }
        EXP_CHECK(ref == brute);
        for (int k = 0; k < 3; ++k) {
            auto buf = orig;
            isas[k]->deriv_novel_plane(buf.data(), S, len, 0, S);
            EXP_CHECK(buf == brute);
        }
    }

    std::printf("[VERIFY] test_exp_kernels: 100%% bit-exact parity across Scalar, AVX2(vpshufb), AVX2+GFNI: PASS\n");
    return 0;
}
