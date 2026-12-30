// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Cross-ISA Differential Verification for Unified Serval Compute Kernels:
//   - All 9 KernelTable slots (xor_buf, scale_gf8, mul_add_gf8, scale_gf16, mul_add_gf16,
//     scale_gf32, mul_add_gf32, matmul_gf8, matmul_gf16) + 65,536-pair 0x11D oracle
//   - All 19 specialized v2_stream dispatch leaves across all supported host ISAs vs Scalar.

#include "internal/core/tower.hpp"
#include "internal/kernels/kernels.hpp"
#include "internal/serval_cpuid.hpp"
#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {

using namespace serval;
using namespace serval::v2::stream;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    uint32_t next32() noexcept { return static_cast<uint32_t>(next()); }
    uint16_t next16() noexcept { return static_cast<uint16_t>(next()); }
    uint8_t next8() noexcept { return static_cast<uint8_t>(next()); }
};

void fill_rand(uint8_t* p, size_t n, SplitMix64& rng) {
    for (size_t i = 0u; i < n; ++i) {
        p[i] = rng.next8();
    }
}

uint8_t ref_mul_0x11d(uint8_t a, uint8_t b) noexcept {
    uint8_t res = 0u;
    for (int i = 0; i < 8; ++i) {
        if ((b & 1u) != 0u) res ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Du;
        b = static_cast<uint8_t>(b >> 1u);
    }
    return res;
}

std::vector<IsaLevel> supported_isas() {
    std::vector<IsaLevel> out;
    const IsaLevel all[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
#if defined(__wasm__)
        IsaLevel::WasmSimd128,
#endif
    };
    for (IsaLevel isa : all) {
        if (isa_supported(isa)) {
            out.push_back(isa);
        }
    }
    return out;
}

[[nodiscard]] inline serval::PlaneRows make_plane_rows2(uint8_t* const* r0,
                                                        uint8_t* const* r1) noexcept {
    return serval::PlaneRows{{r0, r1, nullptr, nullptr}, 0u};
}

[[nodiscard]] inline serval::ConstPlaneRows make_const_plane_rows2(const uint8_t* const* r0,
                                                                   const uint8_t* const* r1) noexcept {
    return serval::ConstPlaneRows{{r0, r1, nullptr, nullptr}, 0u};
}

void test_9_slot_kernel_table(const std::vector<IsaLevel>& isas) {
    const KernelTable& ref_kt = get_kernels_for_isa(IsaLevel::Scalar);

    // 1. Exhaustive 65,536-pair GF(2^8) 0x11D cross-ISA verification
    alignas(64) uint8_t all_bytes[256];
    alignas(64) uint8_t base_acc[256];
    for (uint32_t i = 0u; i < 256u; ++i) {
        all_bytes[i] = static_cast<uint8_t>(i);
        base_acc[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }
    for (uint32_t c = 0u; c < 256u; ++c) {
        alignas(64) uint8_t ref_scale[256];
        alignas(64) uint8_t ref_madd[256];
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint8_t p = ref_mul_0x11d(static_cast<uint8_t>(i), static_cast<uint8_t>(c));
            ref_scale[i] = p;
            ref_madd[i] = static_cast<uint8_t>(base_acc[i] ^ p);
        }
        for (IsaLevel isa : isas) {
            const KernelTable& kt = get_kernels_for_isa(isa);
            alignas(64) uint8_t got_scale[256];
            alignas(64) uint8_t got_madd[256];
            std::memcpy(got_madd, base_acc, 256u);
            kt.scale_gf8(got_scale, all_bytes, static_cast<uint8_t>(c), 256u);
            kt.mul_add_gf8(got_madd, all_bytes, static_cast<uint8_t>(c), 256u);
            CHECK(std::memcmp(got_scale, ref_scale, 256u) == 0);
            CHECK(std::memcmp(got_madd, ref_madd, 256u) == 0);
        }
    }

    // 2. All 9 slots across aligned and tail lengths
    SplitMix64 rng(0x5E27A1009ULL);
    const size_t lens[] = {0u, 1u, 3u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 257u, 1408u};
    for (size_t len : lens) {
        const size_t cap = std::max<size_t>(len, 64u);
        std::vector<uint8_t> s_planes[4], ref_d[4], got_d[4], init_d[4];
        for (int p = 0; p < 4; ++p) {
            s_planes[p].resize(cap);
            ref_d[p].resize(cap);
            got_d[p].resize(cap);
            init_d[p].resize(cap);
            fill_rand(s_planes[p].data(), cap, rng);
            fill_rand(init_d[p].data(), cap, rng);
        }
        const uint8_t c8 = rng.next8();
        const uint16_t c16 = rng.next16();
        const uint32_t c32 = rng.next32();

        for (IsaLevel isa : isas) {
            const KernelTable& kt = get_kernels_for_isa(isa);

            // xor_buf
            ref_d[0] = init_d[0];
            got_d[0] = init_d[0];
            ref_kt.xor_buf(ref_d[0].data(), s_planes[0].data(), len);
            kt.xor_buf(got_d[0].data(), s_planes[0].data(), len);
            CHECK(ref_d[0] == got_d[0]);

            // scale_gf16 & mul_add_gf16
            ref_d[0] = init_d[0]; ref_d[1] = init_d[1];
            got_d[0] = init_d[0]; got_d[1] = init_d[1];
            ref_kt.scale_gf16(ref_d[0].data(), ref_d[1].data(), s_planes[0].data(), s_planes[1].data(), c16, len);
            kt.scale_gf16(got_d[0].data(), got_d[1].data(), s_planes[0].data(), s_planes[1].data(), c16, len);
            CHECK(ref_d[0] == got_d[0] && ref_d[1] == got_d[1]);

            ref_kt.mul_add_gf16(ref_d[0].data(), ref_d[1].data(), s_planes[2].data(), s_planes[3].data(), c16, len);
            kt.mul_add_gf16(got_d[0].data(), got_d[1].data(), s_planes[2].data(), s_planes[3].data(), c16, len);
            CHECK(ref_d[0] == got_d[0] && ref_d[1] == got_d[1]);

            // scale_gf32 & mul_add_gf32
            for (int p = 0; p < 4; ++p) { ref_d[p] = init_d[p]; got_d[p] = init_d[p]; }
            uint8_t* rd4[4] = {ref_d[0].data(), ref_d[1].data(), ref_d[2].data(), ref_d[3].data()};
            uint8_t* gd4[4] = {got_d[0].data(), got_d[1].data(), got_d[2].data(), got_d[3].data()};
            const uint8_t* sp4[4] = {s_planes[0].data(), s_planes[1].data(), s_planes[2].data(), s_planes[3].data()};
            ref_kt.scale_gf32(rd4, sp4, c32, len);
            kt.scale_gf32(gd4, sp4, c32, len);
            for (int p = 0; p < 4; ++p) CHECK(ref_d[p] == got_d[p]);

            ref_kt.mul_add_gf32(rd4, sp4, c32 ^ 0x9E3779B9u, len);
            kt.mul_add_gf32(gd4, sp4, c32 ^ 0x9E3779B9u, len);
            for (int p = 0; p < 4; ++p) CHECK(ref_d[p] == got_d[p]);

            // matmul_gf8 (5x7) & matmul_gf16 (5x6)
            constexpr uint32_t ND = 5u, NS = 7u;
            std::vector<uint8_t> src_storage(NS * cap * 2u), ref_storage(ND * cap * 2u), got_storage(ND * cap * 2u);
            fill_rand(src_storage.data(), src_storage.size(), rng);
            fill_rand(ref_storage.data(), ref_storage.size(), rng);
            got_storage = ref_storage;

            const uint8_t* s8_ptrs[NS];
            const uint8_t* s16_p0[NS], *s16_p1[NS];
            uint8_t* r8_ptrs[ND], *g8_ptrs[ND];
            uint8_t* r16_p0[ND], *r16_p1[ND], *g16_p0[ND], *g16_p1[ND];
            for (uint32_t s = 0u; s < NS; ++s) {
                s8_ptrs[s] = src_storage.data() + s * cap * 2u;
                s16_p0[s] = s8_ptrs[s];
                s16_p1[s] = s8_ptrs[s] + cap;
            }
            for (uint32_t d = 0u; d < ND; ++d) {
                r8_ptrs[d] = ref_storage.data() + d * cap * 2u;
                g8_ptrs[d] = got_storage.data() + d * cap * 2u;
                r16_p0[d] = r8_ptrs[d];
                r16_p1[d] = r8_ptrs[d] + cap;
                g16_p0[d] = g8_ptrs[d];
                g16_p1[d] = g8_ptrs[d] + cap;
            }
            uint8_t mat8[ND * NS];
            uint16_t mat16[ND * NS];
            for (uint32_t k = 0u; k < ND * NS; ++k) {
                mat8[k] = static_cast<uint8_t>(rng.next8() ^ c8);
                mat16[k] = rng.next16();
            }
            for (bool acc : {false, true}) {
                ref_kt.matmul_gf8(r8_ptrs, ND, s8_ptrs, NS, mat8, 0u, len, acc);
                kt.matmul_gf8(g8_ptrs, ND, s8_ptrs, NS, mat8, 0u, len, acc);
                CHECK(ref_storage == got_storage);

                ref_kt.matmul_gf16(make_plane_rows2(r16_p0, r16_p1), ND,
                                   make_const_plane_rows2(s16_p0, s16_p1), NS,
                                   mat16, 0u, len, acc);
                kt.matmul_gf16(make_plane_rows2(g16_p0, g16_p1), ND,
                               make_const_plane_rows2(s16_p0, s16_p1), NS,
                               mat16, 0u, len, acc);
                CHECK(ref_storage == got_storage);
            }
        }
    }
    std::printf("[PASS] All 9 KernelTable slots verified across %zu ISAs\n", isas.size());
}

void test_19_v2_stream_dispatch_leaves(const std::vector<IsaLevel>& isas) {
    SplitMix64 rng(0x19572E44ULL);

    // 1..3: tiny 64B leaves
    alignas(64) uint8_t t_srcs_buf[8][64];
    const uint8_t* t_srcs[8];
    uint32_t t_coeffs[8];
    uint8_t t_zidx[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        fill_rand(t_srcs_buf[i], 64u, rng);
        t_srcs[i] = t_srcs_buf[i];
        t_coeffs[i] = rng.next32() | 1u;
        t_zidx[i] = static_cast<uint8_t>(rng.next8() & 127u);
    }
    for (bool acc : {false, true}) {
        alignas(64) uint8_t ref64[64], got64[64], init64[64];
        fill_rand(init64, 64u, rng);
        for (IsaLevel isa : isas) {
            std::memcpy(ref64, init64, 64u);
            std::memcpy(got64, init64, 64u);
            dispatch_tiny_dot_gf32_64b(IsaLevel::Scalar, ref64, t_srcs, t_coeffs, 8u, acc);
            dispatch_tiny_dot_gf32_64b(isa, got64, t_srcs, t_coeffs, 8u, acc);
            CHECK(std::memcmp(ref64, got64, 64u) == 0);

            std::memcpy(ref64, init64, 64u);
            std::memcpy(got64, init64, 64u);
            dispatch_tiny_dot_gf32_64b_indexed(IsaLevel::Scalar, ref64, t_srcs, t_zidx, 8u, acc);
            dispatch_tiny_dot_gf32_64b_indexed(isa, got64, t_srcs, t_zidx, 8u, acc);
            CHECK(std::memcmp(ref64, got64, 64u) == 0);

            std::memcpy(ref64, init64, 64u);
            std::memcpy(got64, init64, 64u);
            dispatch_tiny_scale_gf32_64b(IsaLevel::Scalar, ref64, t_srcs_buf[0], t_coeffs[0], acc);
            dispatch_tiny_scale_gf32_64b(isa, got64, t_srcs_buf[0], t_coeffs[0], acc);
            CHECK(std::memcmp(ref64, got64, 64u) == 0);
        }
    }

    // 4..19: planar GF16, GF32, M2 cache, R4 rolling, and UEP SR4/SR6/GF32 leaves
    constexpr size_t CB = 256u;  // multiple of 64 and 4
    std::vector<uint8_t> src_slab(12u * CB);
    fill_rand(src_slab.data(), src_slab.size(), rng);
    const uint8_t* srcs[12];
    for (uint32_t i = 0u; i < 12u; ++i) srcs[i] = src_slab.data() + i * CB;

    uint16_t c16[12];
    uint32_t c32[12];
    for (uint32_t i = 0u; i < 12u; ++i) {
        c16[i] = rng.next16() | 1u;
        c32[i] = rng.next32() | 1u;
    }

    for (IsaLevel isa : isas) {
        // stream_dot_gf16_1dst & stream_dot_gf32_1dst
        for (bool acc : {false, true}) {
            std::vector<uint8_t> ref_b(CB, 0x5Au), got_b(CB, 0x5Au);
            dispatch_stream_dot_gf16_1dst(IsaLevel::Scalar, ref_b.data(), srcs, c16, 9u, CB, acc);
            dispatch_stream_dot_gf16_1dst(isa, got_b.data(), srcs, c16, 9u, CB, acc);
            CHECK(ref_b == got_b);

            std::fill(ref_b.begin(), ref_b.end(), 0xA5u);
            std::fill(got_b.begin(), got_b.end(), 0xA5u);
            dispatch_stream_dot_gf32_1dst(IsaLevel::Scalar, ref_b.data(), srcs, c32, 9u, CB, acc);
            dispatch_stream_dot_gf32_1dst(isa, got_b.data(), srcs, c32, 9u, CB, acc);
            CHECK(ref_b == got_b);
        }

        // stream_mul_add_gf32_1src
        for (bool acc : {false, true}) {
            std::vector<uint8_t> ref_m(6u * CB, 0x33u), got_m(6u * CB, 0x33u);
            uint8_t* rdsts[6], *gdsts[6];
            for (int k = 0; k < 6; ++k) {
                rdsts[k] = ref_m.data() + k * CB;
                gdsts[k] = got_m.data() + k * CB;
            }
            dispatch_stream_mul_add_gf32_1src(IsaLevel::Scalar, rdsts, 6u, srcs[0], c32, CB, acc);
            dispatch_stream_mul_add_gf32_1src(isa, gdsts, 6u, srcs[0], c32, CB, acc);
            CHECK(ref_m == got_m);
        }

        // Serval v3 10 compute leaves (ISA vs Scalar across aligned, unaligned, self-alias, nullptr folded CRT!)
        for (size_t test_cb : {CB, size_t{68u}, size_t{132u}}) {
            // 1. stream_xor3_buf & stream_xor_1dst (incl. self-aliasing & cnt=0)
            {
                std::vector<uint8_t> ra(test_cb, 0x11u), ga(test_cb, 0x11u);
                dispatch_stream_xor3_buf(IsaLevel::Scalar, ra.data(), srcs[0], srcs[1], test_cb);
                dispatch_stream_xor3_buf(isa, ga.data(), srcs[0], srcs[1], test_cb);
                CHECK(ra == ga);
                // in-place dst == src_a
                dispatch_stream_xor3_buf(IsaLevel::Scalar, ra.data(), ra.data(), srcs[2], test_cb);
                dispatch_stream_xor3_buf(isa, ga.data(), ga.data(), srcs[2], test_cb);
                CHECK(ra == ga);

                for (bool acc : {false, true}) {
                    for (uint32_t xcnt : {0u, 1u, 2u, 3u, 4u, 7u, 9u}) {
                        std::vector<uint8_t> rx(test_cb, 0x5Cu), gx(test_cb, 0x5Cu);
                        dispatch_stream_xor_1dst(IsaLevel::Scalar, rx.data(), srcs, xcnt, test_cb, acc);
                        dispatch_stream_xor_1dst(isa, gx.data(), srcs, xcnt, test_cb, acc);
                        CHECK(rx == gx);
                    }
                    // Self-aliasing dst in srcs[]
                    std::vector<uint8_t> rxs(test_cb, 0x7Eu), gxs(test_cb, 0x7Eu);
                    const uint8_t* r_asrcs[4] = {srcs[0], rxs.data(), srcs[1], rxs.data()};
                    const uint8_t* g_asrcs[4] = {srcs[0], gxs.data(), srcs[1], gxs.data()};
                    dispatch_stream_xor_1dst(IsaLevel::Scalar, rxs.data(), r_asrcs, 4u, test_cb, acc);
                    dispatch_stream_xor_1dst(isa, gxs.data(), g_asrcs, 4u, test_cb, acc);
                    CHECK(rxs == gxs);
                }
            }

            // 2. stream_scale_gf8_1src & stream_scale_gf16_1src (incl. c=0, c=1, subfield, full, in-place)
            for (bool acc : {false, true}) {
                for (uint8_t sc8 : {uint8_t{0u}, uint8_t{1u}, uint8_t{0x53u}, uint8_t{0xCAu}}) {
                    std::vector<uint8_t> rs(test_cb, 0x29u), gs(test_cb, 0x29u);
                    dispatch_stream_scale_gf8_1src(IsaLevel::Scalar, rs.data(), srcs[1], sc8, test_cb, acc);
                    dispatch_stream_scale_gf8_1src(isa, gs.data(), srcs[1], sc8, test_cb, acc);
                    CHECK(rs == gs);
                }
                for (uint16_t sc16 : {uint16_t{0u}, uint16_t{1u}, uint16_t{0x007Bu}, uint16_t{0x9E37u}}) {
                    std::vector<uint8_t> rs(test_cb, 0x4Du), gs(test_cb, 0x4Du);
                    dispatch_stream_scale_gf16_1src(IsaLevel::Scalar, rs.data(), srcs[2], sc16, test_cb, acc);
                    dispatch_stream_scale_gf16_1src(isa, gs.data(), srcs[2], sc16, test_cb, acc);
                    CHECK(rs == gs);
                }
            }
            {
                std::vector<uint8_t> rip(srcs[3], srcs[3] + test_cb), gip(srcs[3], srcs[3] + test_cb);
                dispatch_stream_scale_gf16_1src(IsaLevel::Scalar, rip.data(), rip.data(), 0xBEEFu, test_cb, false);
                dispatch_stream_scale_gf16_1src(isa, gip.data(), gip.data(), 0xBEEFu, test_cb, false);
                CHECK(rip == gip);
            }

            // 3. stream_dot_gf8_1dst (incl. cnt=0, 1, 8, unit/zero mix, and self-alias)
            for (bool acc : {false, true}) {
                const uint8_t mix_c8[9] = {0u, 1u, 0x13u, 1u, 0x7Fu, 0u, 0xA5u, 0x3Du, 1u};
                for (uint32_t dcnt : {0u, 1u, 2u, 5u, 9u}) {
                    std::vector<uint8_t> rd(test_cb, 0x6Bu), gd(test_cb, 0x6Bu);
                    dispatch_stream_dot_gf8_1dst(IsaLevel::Scalar, rd.data(), srcs, mix_c8, dcnt, test_cb, acc);
                    dispatch_stream_dot_gf8_1dst(isa, gd.data(), srcs, mix_c8, dcnt, test_cb, acc);
                    CHECK(rd == gd);
                }
                std::vector<uint8_t> rda(test_cb, 0x91u), gda(test_cb, 0x91u);
                const uint8_t* r_s[3] = {srcs[0], rda.data(), srcs[2]};
                const uint8_t* g_s[3] = {srcs[0], gda.data(), srcs[2]};
                const uint8_t ac8[3] = {0x2Bu, 0x57u, 1u};
                dispatch_stream_dot_gf8_1dst(IsaLevel::Scalar, rda.data(), r_s, ac8, 3u, test_cb, acc);
                dispatch_stream_dot_gf8_1dst(isa, gda.data(), g_s, ac8, 3u, test_cb, acc);
                CHECK(rda == gda);
            }

            // 4. stream_mul_add_gf8_1src & stream_mul_add_gf16_1src
            for (bool acc : {false, true}) {
                std::vector<uint8_t> rm8(6u * test_cb, 0x33u), gm8(6u * test_cb, 0x33u);
                std::vector<uint8_t> rm16(6u * test_cb, 0x55u), gm16(6u * test_cb, 0x55u);
                uint8_t* rd8[6], *gd8[6], *rd16[6], *gd16[6];
                for (int k = 0; k < 6; ++k) {
                    rd8[k] = rm8.data() + k * test_cb;
                    gd8[k] = gm8.data() + k * test_cb;
                    rd16[k] = rm16.data() + k * test_cb;
                    gd16[k] = gm16.data() + k * test_cb;
                }
                const uint8_t mc8[6] = {0u, 1u, 0x25u, 0x9Bu, 1u, 0xE3u};
                const uint16_t mc16[6] = {0u, 1u, 0x0047u, 0x4321u, 0x8001u, 0xF00Du};
                dispatch_stream_mul_add_gf8_1src(IsaLevel::Scalar, rd8, 6u, srcs[0], mc8, test_cb, acc);
                dispatch_stream_mul_add_gf8_1src(isa, gd8, 6u, srcs[0], mc8, test_cb, acc);
                CHECK(rm8 == gm8);

                dispatch_stream_mul_add_gf16_1src(IsaLevel::Scalar, rd16, 6u, srcs[1], mc16, test_cb, acc);
                dispatch_stream_mul_add_gf16_1src(isa, gd16, 6u, srcs[1], mc16, test_cb, acc);
                CHECK(rm16 == gm16);
            }

            // 5. stream_v3_eval_cache, stream_v3_add_src_slide, stream_v3_patch_cache_batch
            {
                std::vector<uint8_t> r_raw(srcs[0], srcs[0] + test_cb), g_raw(srcs[0], srcs[0] + test_cb);
                std::vector<uint8_t> r_crt(46u * test_cb, 0x18u), g_crt(46u * test_cb, 0x18u);
                std::vector<uint8_t> r_mom(4u * test_cb, 0x44u), g_mom(4u * test_cb, 0x44u);
                const uint16_t yp_in[4] = {0x0003u, 0x001Bu, 0x1234u, 0xABCDu};
                const uint16_t yp_ev[4] = {0x0002u, 0x0008u, 0x2345u, 0x9876u};

                // Single-packet patch (warmup path incl. 0xFFFFu folded bucket)
                const uint16_t w_s0 = 0u, w_s1 = 1u, w_s2 = 0xFFFFu;
                const uint8_t* w_src = srcs[2];
                dispatch_stream_v3_patch_cache_batch(
                    IsaLevel::Scalar, r_crt.data(), r_mom.data(), &w_src, &w_s0, &w_s1, &w_s2, yp_in, 1u, test_cb);
                dispatch_stream_v3_patch_cache_batch(
                    isa, g_crt.data(), g_mom.data(), &w_src, &w_s0, &w_s1, &w_s2, yp_in, 1u, test_cb);
                CHECK(r_crt == g_crt && r_mom == g_mom);

                // Slide with bank-0 same bucket, bank-1 distinct buckets, bank-2 folded->active
                dispatch_stream_v3_add_src_slide(
                    IsaLevel::Scalar, r_raw.data(),
                    r_crt.data(), r_crt.data() + test_cb, nullptr,
                    r_crt.data(), r_crt.data() + 2u * test_cb, g_crt.empty() ? nullptr : (r_crt.data() + 3u * test_cb),
                    r_mom.data(), srcs[3], yp_ev, yp_in, test_cb);
                dispatch_stream_v3_add_src_slide(
                    isa, g_raw.data(),
                    g_crt.data(), g_crt.data() + test_cb, nullptr,
                    g_crt.data(), g_crt.data() + 2u * test_cb, g_crt.data() + 3u * test_cb,
                    g_mom.data(), srcs[3], yp_ev, yp_in, test_cb);
                CHECK(r_raw == g_raw && r_crt == g_crt && r_mom == g_mom);

                // Batch cache patch (5 packets incl. 0xFFFFu skipped folded slots)
                const uint16_t s0s[5] = {0u, 1u, 2u, 0u, 3u};
                const uint16_t s1s[5] = {4u, 0xFFFFu, 5u, 4u, 0xFFFFu};
                const uint16_t s2s[5] = {6u, 7u, 0xFFFFu, 0xFFFFu, 6u};
                uint16_t yp_flat[20];
                for (uint32_t k = 0u; k < 20u; ++k) yp_flat[k] = static_cast<uint16_t>((k * 0x1357u) ^ 1u);
                dispatch_stream_v3_patch_cache_batch(
                    IsaLevel::Scalar, r_crt.data(), r_mom.data(), srcs, s0s, s1s, s2s, yp_flat, 5u, test_cb);
                dispatch_stream_v3_patch_cache_batch(
                    isa, g_crt.data(), g_mom.data(), srcs, s0s, s1s, s2s, yp_flat, 5u, test_cb);
                CHECK(r_crt == g_crt && r_mom == g_mom);

                // Fused cache eval: contiguous & gathered CRT pointers, with/without wire, forward & reverse strips
                uint8_t ec46[46];
                for (uint32_t i = 0u; i < 46u; ++i) ec46[i] = static_cast<uint8_t>((i * 37u + 1u) & ((i == 5u) ? 0u : 0xFFu));
                const uint8_t ec[7] = {0x01u, 0x00u, 0x5Au, 0xA5u, 0xFFu, 0x13u, 0x01u};
                const uint16_t wm[4] = {0x0103u, 0x2468u, 0x9BDFu, 0x0201u};
                const uint8_t* g_ptrs[7] = {
                    g_crt.data() + 7u * test_cb, g_crt.data() + 2u * test_cb,
                    g_crt.data() + 5u * test_cb, g_crt.data() + 0u * test_cb,
                    g_crt.data() + 3u * test_cb, g_crt.data() + 6u * test_cb,
                    g_crt.data() + 1u * test_cb,
                };
                for (bool with_wire : {false, true}) {
                    for (bool rev : {false, true}) {
                        const uint8_t* wptr = with_wire ? srcs[1] : nullptr;
                        std::vector<uint8_t> r_out(test_cb, 0xEEu), g_out(test_cb, 0xEEu);
                        dispatch_stream_v3_eval_cache(
                            IsaLevel::Scalar, r_out.data(), wptr, r_crt.data(), nullptr,
                            ec46, 46u, r_mom.data(), wm,
                            srcs, s0s, s1s, s2s, yp_flat, 5u, test_cb, rev);
                        dispatch_stream_v3_eval_cache(
                            isa, g_out.data(), wptr, g_crt.data(), nullptr,
                            ec46, 46u, g_mom.data(), wm,
                            srcs, s0s, s1s, s2s, yp_flat, 5u, test_cb, rev);
                        CHECK(r_out == g_out && r_crt == g_crt && r_mom == g_mom);

                        dispatch_stream_v3_eval_cache(
                            IsaLevel::Scalar, r_out.data(), wptr, r_crt.data(), g_ptrs,
                            ec, 7u, r_mom.data(), wm,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0u, test_cb, rev);
                        dispatch_stream_v3_eval_cache(
                            isa, g_out.data(), wptr, g_crt.data(), g_ptrs,
                            ec, 7u, g_mom.data(), wm,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0u, test_cb, rev);
                        CHECK(r_out == g_out);
                    }
                }

                // Tier 0 Pure-GF(2^8) moments & weights + pairwise shared CRT banks
                const uint16_t yp8_in[4] = {0x0003u, 0x001Bu, 0x0045u, 0x00CDu};
                const uint16_t yp8_ev[4] = {0x0002u, 0x0008u, 0x0077u, 0x00FEu};
                dispatch_stream_v3_add_src_slide(
                    IsaLevel::Scalar, r_raw.data(),
                    r_crt.data(), r_crt.data() + test_cb, nullptr,
                    r_crt.data(), r_crt.data() + 2u * test_cb, r_crt.data() + 3u * test_cb,
                    r_mom.data(), srcs[4], yp8_ev, yp8_in, test_cb);
                dispatch_stream_v3_add_src_slide(
                    isa, g_raw.data(),
                    g_crt.data(), g_crt.data() + test_cb, nullptr,
                    g_crt.data(), g_crt.data() + 2u * test_cb, g_crt.data() + 3u * test_cb,
                    g_mom.data(), srcs[4], yp8_ev, yp8_in, test_cb);
                CHECK(r_raw == g_raw && r_crt == g_crt && r_mom == g_mom);

                const uint16_t s0s8[5] = {0u, 0u, 2u, 3u, 4u};
                const uint16_t s1s8[5] = {4u, 5u, 6u, 6u, 0xFFFFu};
                const uint16_t s2s8[5] = {7u, 7u, 0xFFFFu, 8u, 9u};
                uint16_t yp8_flat[20];
                for (uint32_t k = 0u; k < 20u; ++k) yp8_flat[k] = static_cast<uint16_t>(((k * 37u + 5u) & 0xFEu) | 1u);
                dispatch_stream_v3_patch_cache_batch(
                    IsaLevel::Scalar, r_crt.data(), r_mom.data(), srcs, s0s8, s1s8, s2s8, yp8_flat, 5u, test_cb);
                dispatch_stream_v3_patch_cache_batch(
                    isa, g_crt.data(), g_mom.data(), srcs, s0s8, s1s8, s2s8, yp8_flat, 5u, test_cb);
                CHECK(r_crt == g_crt && r_mom == g_mom);

                const uint16_t wm8[4] = {0x0003u, 0x0000u, 0x00DFu, 0x0001u};
                const uint8_t* r_ptrs8[6] = {
                    r_crt.data() + 0u * test_cb, r_crt.data() + 2u * test_cb,
                    r_crt.data() + 4u * test_cb, r_crt.data() + 6u * test_cb,
                    r_crt.data() + 7u * test_cb, r_crt.data() + 9u * test_cb,
                };
                const uint8_t* g_ptrs8[6] = {
                    g_crt.data() + 0u * test_cb, g_crt.data() + 2u * test_cb,
                    g_crt.data() + 4u * test_cb, g_crt.data() + 6u * test_cb,
                    g_crt.data() + 7u * test_cb, g_crt.data() + 9u * test_cb,
                };
                for (bool with_wire : {false, true}) {
                    for (bool rev : {false, true}) {
                        const uint8_t* wptr = with_wire ? srcs[0] : nullptr;
                        std::vector<uint8_t> r_out(test_cb, 0xAAu), g_out(test_cb, 0xAAu);
                        dispatch_stream_v3_eval_cache(
                            IsaLevel::Scalar, r_out.data(), wptr, r_crt.data(), r_ptrs8,
                            ec, 6u, r_mom.data(), wm8,
                            srcs, s0s8, s1s8, s2s8, yp8_flat, 5u, test_cb, rev);
                        dispatch_stream_v3_eval_cache(
                            isa, g_out.data(), wptr, g_crt.data(), g_ptrs8,
                            ec, 6u, g_mom.data(), wm8,
                            srcs, s0s8, s1s8, s2s8, yp8_flat, 5u, test_cb, rev);
                        CHECK(r_out == g_out && r_crt == g_crt && r_mom == g_mom);

                        dispatch_stream_v3_eval_cache(
                            IsaLevel::Scalar, r_out.data(), wptr, r_crt.data(), r_ptrs8,
                            ec, 6u, r_mom.data(), wm8,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0u, test_cb, rev);
                        dispatch_stream_v3_eval_cache(
                            isa, g_out.data(), wptr, g_crt.data(), g_ptrs8,
                            ec, 6u, g_mom.data(), wm8,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0u, test_cb, rev);
                        CHECK(r_out == g_out);
                    }
                }
            }
        }

        // stream_uep_dot_gf32_1dst
        {
            constexpr size_t PS = 128u;
            std::vector<uint8_t> r_udst(4u * PS, 0x66u), g_udst(4u * PS, 0x66u);
            std::vector<uint8_t> u_slab(6u * 4u * PS);
            fill_rand(u_slab.data(), u_slab.size(), rng);
            const uint8_t* usrcs[6];
            for (int k = 0; k < 6; ++k) usrcs[k] = u_slab.data() + k * 4u * PS;
            for (bool acc : {false, true}) {
                dispatch_stream_uep_dot_gf32_1dst(IsaLevel::Scalar, r_udst.data(), usrcs, c32, 6u, PS, 96u, acc);
                dispatch_stream_uep_dot_gf32_1dst(isa, g_udst.data(), usrcs, c32, 6u, PS, 96u, acc);
                CHECK(r_udst == g_udst);
            }
        }
    }
    std::printf("[PASS] All 17 v2_stream dispatch leaves verified across %zu ISAs\n", isas.size());
}

}  // namespace


void test_r2_misaligned_tails_nr8_and_zero_cache(const std::vector<IsaLevel>& isas) {
    SplitMix64 rng(0xB105B106ULL);
    const KernelTable& ref_kt = get_kernels_for_isa(IsaLevel::Scalar);

    // 1. Misaligned pointers (+1, +3, +17), non-multiple lengths, zero/unit coeffs, and 8-row matmul_gf8/matmul_gf16
    const size_t lens[] = {1u, 15u, 16u, 17u, 31u, 32u, 33u, 34u, 63u, 64u, 65u, 68u};
    const size_t misaligns[] = {1u, 3u, 17u};
    for (size_t mis : misaligns) {
        for (size_t len : lens) {
            constexpr uint32_t ND = 8u, NS = 9u;
            const size_t stride = 256u;
            std::vector<uint8_t> src_buf(NS * stride * 4u + 64u);
            std::vector<uint8_t> ref_buf(ND * stride * 4u + 64u);
            std::vector<uint8_t> got_buf(ND * stride * 4u + 64u);
            fill_rand(src_buf.data(), src_buf.size(), rng);
            fill_rand(ref_buf.data(), ref_buf.size(), rng);

            const uint8_t* s8[NS];
            const uint8_t* s16_0[NS], *s16_1[NS];
            for (uint32_t s = 0u; s < NS; ++s) {
                s8[s] = src_buf.data() + mis + s * stride * 2u;
                s16_0[s] = s8[s];
                s16_1[s] = s8[s] + stride;
            }

            uint8_t mat8[ND * NS];
            uint16_t mat16[ND * NS];
            for (uint32_t k = 0u; k < ND * NS; ++k) {
                // Deliberately include 0 and 1 coefficients alongside random field elements
                if ((k % 7u) == 0u) {
                    mat8[k] = 0u;
                    mat16[k] = 0u;
                } else if ((k % 7u) == 1u) {
                    mat8[k] = 1u;
                    mat16[k] = 1u;
                } else {
                    mat8[k] = rng.next8();
                    mat16[k] = rng.next16();
                }
            }

            for (IsaLevel isa : isas) {
                const KernelTable& kt = get_kernels_for_isa(isa);
                for (bool acc : {false, true}) {
                    std::vector<uint8_t> r_cur = ref_buf;
                    got_buf = ref_buf;
                    uint8_t* r8[ND], *g8[ND];
                    uint8_t* r16_0[ND], *r16_1[ND], *g16_0[ND], *g16_1[ND];
                    for (uint32_t d = 0u; d < ND; ++d) {
                        r8[d] = r_cur.data() + mis + d * stride * 2u;
                        g8[d] = got_buf.data() + mis + d * stride * 2u;
                        r16_0[d] = r8[d];
                        r16_1[d] = r8[d] + stride;
                        g16_0[d] = g8[d];
                        g16_1[d] = g8[d] + stride;
                    }
                    ref_kt.matmul_gf8(r8, ND, s8, NS, mat8, 0u, len, acc);
                    kt.matmul_gf8(g8, ND, s8, NS, mat8, 0u, len, acc);
                    CHECK(r_cur == got_buf);

                    r_cur = ref_buf;
                    got_buf = ref_buf;
                    ref_kt.matmul_gf16(make_plane_rows2(r16_0, r16_1), ND,
                                       make_const_plane_rows2(s16_0, s16_1), NS,
                                       mat16, 0u, len, acc);
                    kt.matmul_gf16(make_plane_rows2(g16_0, g16_1), ND,
                                   make_const_plane_rows2(s16_0, s16_1), NS,
                                   mat16, 0u, len, acc);
                    CHECK(r_cur == got_buf);
                }

                // Zero and unit coefficients across scale/mul_add GF8, GF16, GF32 on misaligned spans
                for (uint32_t special : {0u, 1u}) {
                    std::vector<uint8_t> r_sp = ref_buf;
                    got_buf = ref_buf;
                    ref_kt.scale_gf8(r_sp.data() + mis, src_buf.data() + mis, static_cast<uint8_t>(special), len);
                    kt.scale_gf8(got_buf.data() + mis, src_buf.data() + mis, static_cast<uint8_t>(special), len);
                    CHECK(r_sp == got_buf);

                    ref_kt.mul_add_gf8(r_sp.data() + mis, src_buf.data() + mis + stride, static_cast<uint8_t>(special), len);
                    kt.mul_add_gf8(got_buf.data() + mis, src_buf.data() + mis + stride, static_cast<uint8_t>(special), len);
                    CHECK(r_sp == got_buf);

                    ref_kt.scale_gf16(r_sp.data() + mis, r_sp.data() + mis + stride,
                                      src_buf.data() + mis, src_buf.data() + mis + stride,
                                      static_cast<uint16_t>(special), len);
                    kt.scale_gf16(got_buf.data() + mis, got_buf.data() + mis + stride,
                                  src_buf.data() + mis, src_buf.data() + mis + stride,
                                  static_cast<uint16_t>(special), len);
                    CHECK(r_sp == got_buf);

                    ref_kt.mul_add_gf16(r_sp.data() + mis, r_sp.data() + mis + stride,
                                        src_buf.data() + mis + 2u * stride, src_buf.data() + mis + 3u * stride,
                                        static_cast<uint16_t>(special), len);
                    kt.mul_add_gf16(got_buf.data() + mis, got_buf.data() + mis + stride,
                                    src_buf.data() + mis + 2u * stride, src_buf.data() + mis + 3u * stride,
                                    static_cast<uint16_t>(special), len);
                    CHECK(r_sp == got_buf);

                    uint8_t* rd4[4], *gd4[4];
                    const uint8_t* sp4[4];
                    for (int p = 0; p < 4; ++p) {
                        rd4[p] = r_sp.data() + mis + p * stride;
                        gd4[p] = got_buf.data() + mis + p * stride;
                        sp4[p] = src_buf.data() + mis + p * stride;
                    }
                    ref_kt.scale_gf32(rd4, sp4, special, len);
                    kt.scale_gf32(gd4, sp4, special, len);
                    CHECK(r_sp == got_buf);
                    ref_kt.mul_add_gf32(rd4, sp4, special, len);
                    kt.mul_add_gf32(gd4, sp4, special, len);
                    CHECK(r_sp == got_buf);
                }
            }
        }
    }

    // 2. stream_dot_gf16_1dst & stream_dot_gf32_1dst across cnt in {0, 1, 2, 31, 32, 33} + B1-06 d==0 / A==0 zero-fill
    constexpr size_t CB = 128u;
    std::vector<uint8_t> slab(36u * CB);
    fill_rand(slab.data(), slab.size(), rng);
    const uint8_t* srcs[36];
    uint16_t c16[36];
    uint32_t c32[36];
    for (uint32_t i = 0u; i < 36u; ++i) {
        srcs[i] = slab.data() + i * CB;
        c16[i] = (i == 1u) ? 0u : ((i == 2u) ? 1u : rng.next16());
        c32[i] = (i == 1u) ? 0u : ((i == 2u) ? 1u : rng.next32());
    }
    const uint32_t cnts[] = {0u, 1u, 2u, 31u, 32u, 33u};
    for (IsaLevel isa : isas) {
        constexpr size_t bytes_tail = 4u * 31u;
        for (uint32_t c = 0u; c <= 256u; ++c) {
            for (bool acc : {false, true}) {
                std::array<uint8_t, CB> ref, got;
                ref.fill(0x33u);
                got.fill(0x33u);
                dispatch_stream_dot_gf32_1dst(IsaLevel::Scalar, ref.data(), srcs, &c, 1u, bytes_tail, acc);
                dispatch_stream_dot_gf32_1dst(isa, got.data(), srcs, &c, 1u, bytes_tail, acc);
                CHECK(ref == got);
            }
        }
        for (uint32_t cnt : cnts) {
            for (bool acc : {false, true}) {
                std::vector<uint8_t> r_dst(CB, 0xCCu), g_dst(CB, 0xCCu);
                dispatch_stream_dot_gf16_1dst(IsaLevel::Scalar, r_dst.data(), srcs, c16, cnt, CB, acc);
                dispatch_stream_dot_gf16_1dst(isa, g_dst.data(), srcs, c16, cnt, CB, acc);
                CHECK(r_dst == g_dst);

                std::fill(r_dst.begin(), r_dst.end(), 0x33u);
                std::fill(g_dst.begin(), g_dst.end(), 0x33u);
                dispatch_stream_dot_gf32_1dst(IsaLevel::Scalar, r_dst.data(), srcs, c32, cnt, CB, acc);
                dispatch_stream_dot_gf32_1dst(isa, g_dst.data(), srcs, c32, cnt, CB, acc);
                CHECK(r_dst == g_dst);
            }
        }

        // B1-06: stream_xor_1dst & stream_dot_gf8_1dst zero-fill dst when cnt == 0 && !accumulate across all ISAs!
        const uint8_t zc8[4] = {1u, 2u, 3u, 4u};
        std::vector<uint8_t> dst_x0(CB, 0xEEu), dst_d0(CB, 0xFFu), zeros(CB, 0u);
        dispatch_stream_xor_1dst(isa, dst_x0.data(), srcs, 0u, CB, false);
        dispatch_stream_dot_gf8_1dst(isa, dst_d0.data(), srcs, zc8, 0u, CB, false);
        CHECK(dst_x0 == zeros);
        CHECK(dst_d0 == zeros);
    }
    std::printf("[PASS] R2 misaligned spans, NR=8 matmul, cnt={0,1,2,31,32,33}, and B1-06 empty-cache zero-fill\n");
}

static void test_stream_deinterleave4_isas(const std::vector<IsaLevel>& isas) {
    static constexpr size_t kQuads[] = {
        0u, 1u, 2u, 3u, 4u, 7u, 15u, 16u, 17u, 31u, 32u, 33u,
        47u, 48u, 49u, 63u, 64u, 65u, 96u, 127u, 128u, 129u, 353u
    };
    std::vector<uint8_t> src_buf(4u * 360u + 16u);
    for (size_t i = 0u; i < src_buf.size(); ++i) {
        src_buf[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 3u));
    }
    for (size_t nq : kQuads) {
        for (size_t mis = 0u; mis < 4u; ++mis) {
            const uint8_t* const src = src_buf.data() + mis;
            std::vector<uint8_t> r0(nq + 8u, 0xA5u), r1(nq + 8u, 0xA5u), r2(nq + 8u, 0xA5u), r3(nq + 8u, 0xA5u);
            stream_deinterleave4_scalar(r0.data() + mis, r1.data() + mis, r2.data() + mis, r3.data() + mis, src, nq);
            for (size_t k = 0u; k < nq; ++k) {
                CHECK(r0[mis + k] == src[4u * k + 0u]);
                CHECK(r1[mis + k] == src[4u * k + 1u]);
                CHECK(r2[mis + k] == src[4u * k + 2u]);
                CHECK(r3[mis + k] == src[4u * k + 3u]);
            }
            for (IsaLevel isa : isas) {
                std::vector<uint8_t> g0(nq + 8u, 0xA5u), g1(nq + 8u, 0xA5u), g2(nq + 8u, 0xA5u), g3(nq + 8u, 0xA5u);
                if (isa == IsaLevel::Scalar) {
                    stream_deinterleave4_scalar(g0.data() + mis, g1.data() + mis, g2.data() + mis, g3.data() + mis, src, nq);
                }
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
                else if (isa == IsaLevel::WasmSimd128) {
                    stream_deinterleave4_wasm_simd128(g0.data() + mis, g1.data() + mis, g2.data() + mis, g3.data() + mis, src, nq);
                }
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
                else if (isa == IsaLevel::Avx512 || isa == IsaLevel::Avx512Gfni) {
                    stream_deinterleave4_avx512(g0.data() + mis, g1.data() + mis, g2.data() + mis, g3.data() + mis, src, nq);
                }
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
                else if (isa == IsaLevel::Avx2 || isa == IsaLevel::Avx2Gfni) {
                    stream_deinterleave4_avx2(g0.data() + mis, g1.data() + mis, g2.data() + mis, g3.data() + mis, src, nq);
                }
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
                else if (isa == IsaLevel::Avx128) {
                    stream_deinterleave4_avx128(g0.data() + mis, g1.data() + mis, g2.data() + mis, g3.data() + mis, src, nq);
                }
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
                else if (isa == IsaLevel::Ssse3) {
                    stream_deinterleave4_ssse3(g0.data() + mis, g1.data() + mis, g2.data() + mis, g3.data() + mis, src, nq);
                }
#endif
#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
                else if (isa == IsaLevel::Neon) {
                    stream_deinterleave4_neon(g0.data() + mis, g1.data() + mis, g2.data() + mis, g3.data() + mis, src, nq);
                }
#endif
                else {
                    stream_deinterleave4_scalar(g0.data() + mis, g1.data() + mis, g2.data() + mis, g3.data() + mis, src, nq);
                }
                CHECK(g0 == r0 && g1 == r1 && g2 == r2 && g3 == r3);
            }
        }
    }
    std::printf("[PASS] stream_deinterleave4 differential parity across all supported ISAs & misaligned tails\n");
}

int main() {
#if defined(SERVAL_HAS_NEON_KERNELS)
    CHECK(isa_supported(IsaLevel::Neon) == serval::detail::arm64_has(serval::detail::NeonV80));
    if (isa_supported(IsaLevel::Neon)) {
        const auto* expected = &serval::detail::get_kernels_neon();
        auto dot = &stream_dot_gf16_1dst_neon;
# if defined(SERVAL_HAS_NEON_PMULL_KERNELS)
        if (serval::detail::arm64_has(serval::detail::NeonPmull)) {
            expected = &serval::detail::get_kernels_neon_pmull();
        }
# endif
# if defined(SERVAL_HAS_NEON_SHA3_KERNELS)
        if (serval::detail::arm64_has(serval::detail::NeonSha3)) {
            expected = &serval::detail::get_kernels_neon_sha3();
            dot = &stream_dot_gf16_1dst_neon_sha3;
        }
# endif
        CHECK(&get_kernels_for_isa(IsaLevel::Neon) == expected);
        CHECK(resolve_stream_dot_gf16_1dst(IsaLevel::Neon) == dot);
    }
#endif
    const auto isas = supported_isas();
    CHECK(!isas.empty());
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
    CHECK(isas.size() == 2u);
    CHECK(get_kernels().isa == IsaLevel::WasmSimd128);
    CHECK(serval_active_isa() == SERVAL_WASM_SIMD128);
#elif defined(__wasm__)
    CHECK(isas.size() == 1u);
    CHECK(get_kernels().isa == IsaLevel::Scalar);
    CHECK(serval_active_isa() == SERVAL_SCALAR);
#endif
    test_9_slot_kernel_table(isas);
    test_19_v2_stream_dispatch_leaves(isas);
    test_r2_misaligned_tails_nr8_and_zero_cache(isas);
    test_stream_deinterleave4_isas(isas);

    // SV-BUG-05 [P2]: Bit-exact parity of stream_uep_gf8_to_gf32_dot_1dst_scalar against all supported SIMD ISAs
    {
        SplitMix64 rng5(0xB06055CA1AULL);
        constexpr size_t P5 = 192u;
        std::vector<uint8_t> src_buf(9u * P5);
        fill_rand(src_buf.data(), src_buf.size(), rng5);
        const uint8_t* s_ptrs[9];
        uint16_t s_q8[9];
        uint32_t s_c32[9];
        for (uint32_t i = 0u; i < 9u; ++i) {
            s_ptrs[i] = src_buf.data() + i * P5;
            s_q8[i] = static_cast<uint16_t>(16u + i * 16u);
            s_c32[i] = rng5.next32() | 1u;
        }
        for (bool acc : {false, true}) {
            std::vector<uint8_t> ref_out(4u * P5, 0xA5u);
            serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_scalar(
                ref_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
            for (IsaLevel isa : isas) {
                std::vector<uint8_t> got_out(4u * P5, 0xA5u);
                switch (isa) {
#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
                    case IsaLevel::Avx512Gfni:
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_avx512_gfni(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
                    case IsaLevel::Avx512:
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_avx512(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
#endif
#if defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
                    case IsaLevel::Avx2Gfni:
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_avx2_gfni(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
                    case IsaLevel::Avx2:
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_avx2(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
                    case IsaLevel::Avx128:
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_avx128(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
                    case IsaLevel::Ssse3:
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_ssse3(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
#endif
#if defined(SERVAL_HAS_NEON_KERNELS)
                    case IsaLevel::Neon:
#if defined(SERVAL_HAS_NEON_SHA3_KERNELS)
                        if (serval::detail::arm64_has(serval::detail::NeonSha3)) {
                            serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_neon_sha3(
                                got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                            break;
                        }
#endif
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_neon(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
#endif
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
                    case IsaLevel::WasmSimd128:
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_wasm_simd128(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
#endif
                    default:
                        serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_scalar(
                            got_out.data(), s_ptrs, s_q8, s_c32, 9u, P5, 48u, acc);
                        break;
                }
                CHECK(ref_out == got_out);
            }
        }
    }

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(SERVAL_ENABLE_TEST_HOOKS)
    if (isa_supported(IsaLevel::Neon)) {
        const std::vector<IsaLevel> neon_only = {IsaLevel::Scalar, IsaLevel::Neon};
        for (int subtier = 0; subtier <= 2; ++subtier) {
            set_forced_arm64_subtier(subtier);
            test_9_slot_kernel_table(neon_only);
            test_19_v2_stream_dispatch_leaves(neon_only);
            test_r2_misaligned_tails_nr8_and_zero_cache(neon_only);
        }
        set_forced_arm64_subtier(-1);
        std::printf("[PASS] ARM64 sub-tiers (0=NEON_V80, 1=NEON_PMULL, 2=NEON_SHA3) differentially verified\n");
    }
#endif
    std::printf("ALL KERNEL TESTS PASSED!\n");
    return 0;
}
