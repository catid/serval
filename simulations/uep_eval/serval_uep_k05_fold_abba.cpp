// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Single-Binary Paired ABBA Benchmark for R4-K05 Reduced Winograd/Rader DFT Fold Kernels (`E4`, `O2..O4`):
//   1. Compiles the exact pre-K05 unreduced DFT fold (`d=3` 4-mul, `d=5` 16-mul) for all 6 x86-64 ISAs
//      in the SAME binary alongside `dispatch_stream_r4_fold_class_gf8` (`d=3` 1-mul, `d=5` 5-mul),
//      eliminating cross-tree code-alignment noise.
//   2. Verifies bit-exactness (`memcmp == 0`) across `1408 B` and odd-tail `1409 B` class buffers.
//   3. Runs 15 paired `B-A-A-B` ABBA blocks pinned to one physical CPU core with Student-t 95% CIs.
//   4. Splits real C99 `SERVAL_WIRE_V2_STREAM_R4` `emit_repair` timings into `fold_only_emit_ns`
//      (`step_j >= scan_steps`) vs `nonfold_emit_ns` (`step_j < scan_steps`), demonstrating why
//      overall `emit_p50_ns` (where folds occur in <= 20% of emits) cannot observe fold changes.

#include "serval/serval_c.h"
#include "internal/v2_common/v2_primitives.hpp"
#include "internal/kernels/kernels.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#ifndef SERVAL_GIT_SHA
#define SERVAL_GIT_SHA "unknown"
#endif

namespace {

void pin_cpu(int cpu_id) noexcept {
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
    (void)cpu_id;
#endif
}

static bool is_valid_git_sha_stamp(const char* s) noexcept {
    if (s == nullptr) return false;
    for (int i = 0; i < 12; ++i) {
        const char c = s[i];
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) return false;
    }
    return s[12] == '\0' || std::strcmp(s + 12, "-dirty") == 0;
}

std::string self_exe_sha256() {
    if (!is_valid_git_sha_stamp(SERVAL_GIT_SHA)) {
        std::fprintf(stderr, "[FATAL] Invalid build-time SERVAL_GIT_SHA='%s' (must build from git checkout)\n",
                     SERVAL_GIT_SHA);
        std::abort();
    }
    std::ifstream f("/proc/self/exe", std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[FATAL] Failed to open /proc/self/exe for provenance hashing\n");
        std::abort();
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.empty()) {
        std::fprintf(stderr, "[FATAL] Empty /proc/self/exe during provenance hashing\n");
        std::abort();
    }
    uint8_t digest[32]{};
    serval::v2::sha256(bytes.data(), bytes.size(), digest);
    char hex[65]{};
    for (int i = 0; i < 32; ++i) std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    return std::string(hex);
}

// ============================================================================
// Pre-K05 GF(2^8) 0x11D Tables (constexpr) for Single-Binary Legacy Fold Reference
// ============================================================================

inline uint8_t gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        if ((b & 1u) != 0u) p ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Du;
        b = static_cast<uint8_t>(b >> 1u);
    }
    return p;
}

inline uint64_t gf8_mul_mat_ce(uint8_t c) noexcept {
    uint8_t cols[8]{};
    for (int k = 0; k < 8; ++k) cols[k] = gf8_mul_ce(c, static_cast<uint8_t>(1u << k));
    uint64_t mat = 0u;
    for (int r = 0; r < 8; ++r) {
        uint8_t row = 0u;
        for (int i = 0; i < 8; ++i) {
            if (((cols[i] >> r) & 1u) != 0u) row = static_cast<uint8_t>(row | (1u << i));
        }
        mat |= static_cast<uint64_t>(row) << (8 * (7 - r));
    }
    return mat;
}

struct LegacyGf8Tables {
    uint8_t mul_row[256][256]{};
    alignas(16) uint8_t nib_lo[256][16]{};
    alignas(16) uint8_t nib_hi[256][16]{};
    uint64_t gfni_mat[256]{};
};

inline LegacyGf8Tables make_legacy_tables() noexcept {
    LegacyGf8Tables t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        t.gfni_mat[c] = gf8_mul_mat_ce(static_cast<uint8_t>(c));
        for (uint32_t x = 0u; x < 256u; ++x) {
            t.mul_row[c][x] = gf8_mul_ce(static_cast<uint8_t>(c), static_cast<uint8_t>(x));
        }
        for (uint32_t n = 0u; n < 16u; ++n) {
            t.nib_lo[c][n] = t.mul_row[c][n];
            t.nib_hi[c][n] = t.mul_row[c][n << 4u];
        }
    }
    return t;
}

alignas(64) static const LegacyGf8Tables kLeg = make_legacy_tables();

// 1. Pre-K05 Scalar (4-lookup d=3, 16-lookup d=5)
#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((noinline, target("no-sse")))
#else
__attribute__((noinline))
#endif
void legacy_fold_scalar(
    uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    uint8_t* const c0 = class_base;
    uint8_t* const c1 = class_base + coded_bytes;
    uint8_t* const c2 = class_base + 2u * coded_bytes;
    if (d == 5u) {
        const uint8_t* const t1 = kLeg.mul_row[rho_pows[1]];
        const uint8_t* const t2 = kLeg.mul_row[rho_pows[2]];
        const uint8_t* const t3 = kLeg.mul_row[rho_pows[3]];
        const uint8_t* const t4 = kLeg.mul_row[rho_pows[4]];
        uint8_t* const c3 = class_base + 3u * coded_bytes;
        uint8_t* const c4 = class_base + 4u * coded_bytes;
        for (size_t off = 0u; off < coded_bytes; ++off) {
            const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off], x3 = c3[off], x4 = c4[off];
            c0[off] = static_cast<uint8_t>(x0 ^ x1 ^ x2 ^ x3 ^ x4);
            c1[off] = static_cast<uint8_t>(x0 ^ t1[x1] ^ t2[x2] ^ t3[x3] ^ t4[x4]);
            c2[off] = static_cast<uint8_t>(x0 ^ t2[x1] ^ t4[x2] ^ t1[x3] ^ t3[x4]);
            c3[off] = static_cast<uint8_t>(x0 ^ t3[x1] ^ t1[x2] ^ t4[x3] ^ t2[x4]);
            c4[off] = static_cast<uint8_t>(x0 ^ t4[x1] ^ t3[x2] ^ t2[x3] ^ t1[x4]);
        }
    } else {
        const uint8_t* const t1 = kLeg.mul_row[rho_pows[1]];
        const uint8_t* const t2 = kLeg.mul_row[rho_pows[2]];
        for (size_t off = 0u; off < coded_bytes; ++off) {
            const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off];
            c0[off] = static_cast<uint8_t>(x0 ^ x1 ^ x2);
            c1[off] = static_cast<uint8_t>(x0 ^ t1[x1] ^ t2[x2]);
            c2[off] = static_cast<uint8_t>(x0 ^ t2[x1] ^ t1[x2]);
        }
    }
}

#if defined(__x86_64__)
// 2. Pre-K05 SSSE3 (4-mul d=3, 16-mul d=5)
__attribute__((always_inline, target("ssse3"))) static inline __m128i leg_ssse3_madd(
    __m128i acc, __m128i lo, __m128i hi, uint8_t c) noexcept {
    const __m128i l_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_lo[c]));
    const __m128i l_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_hi[c]));
    return _mm_xor_si128(acc, _mm_xor_si128(_mm_shuffle_epi8(l_lo, lo), _mm_shuffle_epi8(l_hi, hi)));
}

__attribute__((noinline, target("ssse3"))) void legacy_fold_ssse3(
    uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    uint8_t* const c0 = class_base;
    uint8_t* const c1 = class_base + coded_bytes;
    uint8_t* const c2 = class_base + 2u * coded_bytes;
    size_t off = 0u;
    if (d == 5u) {
        uint8_t* const c3 = class_base + 3u * coded_bytes;
        uint8_t* const c4 = class_base + 4u * coded_bytes;
        const uint8_t r1 = rho_pows[1], r2 = rho_pows[2], r3 = rho_pows[3], r4 = rho_pows[4];
        for (; off + 16u <= coded_bytes; off += 16u) {
            const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0 + off));
            __m128i f0 = x0, f1 = x0, f2 = x0, f3 = x0, f4 = x0;
            const uint8_t* const cps[4] = {c1, c2, c3, c4};
            const uint8_t ks[4][4] = {{r1, r2, r3, r4}, {r2, r4, r1, r3}, {r3, r1, r4, r2}, {r4, r3, r2, r1}};
            for (int j = 0; j < 4; ++j) {
                const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cps[j] + off));
                const __m128i slo = _mm_and_si128(x, m0f);
                const __m128i shi = _mm_and_si128(_mm_srli_epi16(x, 4), m0f);
                f0 = _mm_xor_si128(f0, x);
                f1 = leg_ssse3_madd(f1, slo, shi, ks[j][0]);
                f2 = leg_ssse3_madd(f2, slo, shi, ks[j][1]);
                f3 = leg_ssse3_madd(f3, slo, shi, ks[j][2]);
                f4 = leg_ssse3_madd(f4, slo, shi, ks[j][3]);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c0 + off), f0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c1 + off), f1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c2 + off), f2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c3 + off), f3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c4 + off), f4);
        }
    } else {
        const uint8_t r1 = rho_pows[1], r2 = rho_pows[2];
        for (; off + 16u <= coded_bytes; off += 16u) {
            const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0 + off));
            const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + off));
            const __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + off));
            const __m128i s1_lo = _mm_and_si128(x1, m0f), s1_hi = _mm_and_si128(_mm_srli_epi16(x1, 4), m0f);
            const __m128i s2_lo = _mm_and_si128(x2, m0f), s2_hi = _mm_and_si128(_mm_srli_epi16(x2, 4), m0f);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c0 + off), _mm_xor_si128(x0, _mm_xor_si128(x1, x2)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c1 + off), leg_ssse3_madd(leg_ssse3_madd(x0, s1_lo, s1_hi, r1), s2_lo, s2_hi, r2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c2 + off), leg_ssse3_madd(leg_ssse3_madd(x0, s1_lo, s1_hi, r2), s2_lo, s2_hi, r1));
        }
    }
    if (off < coded_bytes) {
        for (; off < coded_bytes; ++off) {
            if (d == 5u) {
                uint8_t* const c3 = class_base + 3u * coded_bytes;
                uint8_t* const c4 = class_base + 4u * coded_bytes;
                const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off], x3 = c3[off], x4 = c4[off];
                c0[off] = static_cast<uint8_t>(x0 ^ x1 ^ x2 ^ x3 ^ x4);
                c1[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[1]][x1] ^ kLeg.mul_row[rho_pows[2]][x2] ^ kLeg.mul_row[rho_pows[3]][x3] ^ kLeg.mul_row[rho_pows[4]][x4]);
                c2[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[2]][x1] ^ kLeg.mul_row[rho_pows[4]][x2] ^ kLeg.mul_row[rho_pows[1]][x3] ^ kLeg.mul_row[rho_pows[3]][x4]);
                c3[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[3]][x1] ^ kLeg.mul_row[rho_pows[1]][x2] ^ kLeg.mul_row[rho_pows[4]][x3] ^ kLeg.mul_row[rho_pows[2]][x4]);
                c4[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[4]][x1] ^ kLeg.mul_row[rho_pows[3]][x2] ^ kLeg.mul_row[rho_pows[2]][x3] ^ kLeg.mul_row[rho_pows[1]][x4]);
            } else {
                const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off];
                c0[off] = static_cast<uint8_t>(x0 ^ x1 ^ x2);
                c1[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[1]][x1] ^ kLeg.mul_row[rho_pows[2]][x2]);
                c2[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[2]][x1] ^ kLeg.mul_row[rho_pows[1]][x2]);
            }
        }
    }
}

// 3. Pre-K05 AVX2 (4-mul d=3, 16-mul d=5)
__attribute__((always_inline, target("avx2"))) static inline __m256i leg_avx2_bcast128(const uint8_t* p) noexcept {
    const __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(v), v, 1);
}

__attribute__((always_inline, target("avx2"))) static inline __m256i leg_avx2_madd(
    __m256i acc, __m256i lo, __m256i hi, uint8_t c) noexcept {
    const __m256i l_lo = leg_avx2_bcast128(kLeg.nib_lo[c]);
    const __m256i l_hi = leg_avx2_bcast128(kLeg.nib_hi[c]);
    return _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_shuffle_epi8(l_lo, lo), _mm256_shuffle_epi8(l_hi, hi)));
}

__attribute__((noinline, target("avx2"))) void legacy_fold_avx2(
    uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    uint8_t* const c0 = class_base;
    uint8_t* const c1 = class_base + coded_bytes;
    uint8_t* const c2 = class_base + 2u * coded_bytes;
    size_t off = 0u;
    if (d == 5u) {
        uint8_t* const c3 = class_base + 3u * coded_bytes;
        uint8_t* const c4 = class_base + 4u * coded_bytes;
        const uint8_t r1 = rho_pows[1], r2 = rho_pows[2], r3 = rho_pows[3], r4 = rho_pows[4];
        for (; off + 32u <= coded_bytes; off += 32u) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + off));
            __m256i f0 = x0, f1 = x0, f2 = x0, f3 = x0, f4 = x0;
            const uint8_t* const cps[4] = {c1, c2, c3, c4};
            const uint8_t ks[4][4] = {{r1, r2, r3, r4}, {r2, r4, r1, r3}, {r3, r1, r4, r2}, {r4, r3, r2, r1}};
            for (int j = 0; j < 4; ++j) {
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cps[j] + off));
                const __m256i slo = _mm256_and_si256(x, m0f);
                const __m256i shi = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
                f0 = _mm256_xor_si256(f0, x);
                f1 = leg_avx2_madd(f1, slo, shi, ks[j][0]);
                f2 = leg_avx2_madd(f2, slo, shi, ks[j][1]);
                f3 = leg_avx2_madd(f3, slo, shi, ks[j][2]);
                f4 = leg_avx2_madd(f4, slo, shi, ks[j][3]);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c0 + off), f0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off), f1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off), f2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off), f3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off), f4);
        }
    } else {
        const uint8_t r1 = rho_pows[1], r2 = rho_pows[2];
        for (; off + 32u <= coded_bytes; off += 32u) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + off));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off));
            const __m256i s1_lo = _mm256_and_si256(x1, m0f), s1_hi = _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f);
            const __m256i s2_lo = _mm256_and_si256(x2, m0f), s2_hi = _mm256_and_si256(_mm256_srli_epi16(x2, 4), m0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c0 + off), _mm256_xor_si256(x0, _mm256_xor_si256(x1, x2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off), leg_avx2_madd(leg_avx2_madd(x0, s1_lo, s1_hi, r1), s2_lo, s2_hi, r2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off), leg_avx2_madd(leg_avx2_madd(x0, s1_lo, s1_hi, r2), s2_lo, s2_hi, r1));
        }
    }
    for (; off < coded_bytes; ++off) {
        if (d == 5u) {
            uint8_t* const c3 = class_base + 3u * coded_bytes;
            uint8_t* const c4 = class_base + 4u * coded_bytes;
            const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off], x3 = c3[off], x4 = c4[off];
            c0[off] = static_cast<uint8_t>(x0 ^ x1 ^ x2 ^ x3 ^ x4);
            c1[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[1]][x1] ^ kLeg.mul_row[rho_pows[2]][x2] ^ kLeg.mul_row[rho_pows[3]][x3] ^ kLeg.mul_row[rho_pows[4]][x4]);
            c2[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[2]][x1] ^ kLeg.mul_row[rho_pows[4]][x2] ^ kLeg.mul_row[rho_pows[1]][x3] ^ kLeg.mul_row[rho_pows[3]][x4]);
            c3[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[3]][x1] ^ kLeg.mul_row[rho_pows[1]][x2] ^ kLeg.mul_row[rho_pows[4]][x3] ^ kLeg.mul_row[rho_pows[2]][x4]);
            c4[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[4]][x1] ^ kLeg.mul_row[rho_pows[3]][x2] ^ kLeg.mul_row[rho_pows[2]][x3] ^ kLeg.mul_row[rho_pows[1]][x4]);
        } else {
            const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off];
            c0[off] = static_cast<uint8_t>(x0 ^ x1 ^ x2);
            c1[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[1]][x1] ^ kLeg.mul_row[rho_pows[2]][x2]);
            c2[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[2]][x1] ^ kLeg.mul_row[rho_pows[1]][x2]);
        }
    }
}

// 4. Pre-K05 AVX2+GFNI (4-mul d=3, 16-mul d=5)
__attribute__((always_inline, target("avx2,gfni"))) static inline __m256i leg_avx2gfni_bmat(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kLeg.gfni_mat[c]));
}
__attribute__((always_inline, target("avx2,gfni"))) static inline __m256i leg_avx2gfni_gmul(__m256i a, __m256i m) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(a, m, 0);
}

__attribute__((noinline, target("avx2,gfni"))) void legacy_fold_avx2_gfni(
    uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    uint8_t* const b0 = class_base;
    uint8_t* const b1 = class_base + coded_bytes;
    uint8_t* const b2 = class_base + 2u * coded_bytes;
    size_t off = 0u;
    if (d == 5u) {
        uint8_t* const b3 = class_base + 3u * coded_bytes;
        uint8_t* const b4 = class_base + 4u * coded_bytes;
        const __m256i r1 = leg_avx2gfni_bmat(rho_pows[1]), r2 = leg_avx2gfni_bmat(rho_pows[2]);
        const __m256i r3 = leg_avx2gfni_bmat(rho_pows[3]), r4 = leg_avx2gfni_bmat(rho_pows[4]);
        for (; off + 32u <= coded_bytes; off += 32u) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + off));
            const __m256i x4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b4 + off));
            const __m256i f0 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_xor_si256(x1, x2), _mm256_xor_si256(x3, x4)));
            const __m256i f1 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_xor_si256(leg_avx2gfni_gmul(x1, r1), leg_avx2gfni_gmul(x2, r2)), _mm256_xor_si256(leg_avx2gfni_gmul(x3, r3), leg_avx2gfni_gmul(x4, r4))));
            const __m256i f2 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_xor_si256(leg_avx2gfni_gmul(x1, r2), leg_avx2gfni_gmul(x2, r4)), _mm256_xor_si256(leg_avx2gfni_gmul(x3, r1), leg_avx2gfni_gmul(x4, r3))));
            const __m256i f3 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_xor_si256(leg_avx2gfni_gmul(x1, r3), leg_avx2gfni_gmul(x2, r1)), _mm256_xor_si256(leg_avx2gfni_gmul(x3, r4), leg_avx2gfni_gmul(x4, r2))));
            const __m256i f4 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_xor_si256(leg_avx2gfni_gmul(x1, r4), leg_avx2gfni_gmul(x2, r3)), _mm256_xor_si256(leg_avx2gfni_gmul(x3, r2), leg_avx2gfni_gmul(x4, r1))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off), f0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off), f1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off), f2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b3 + off), f3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b4 + off), f4);
        }
    } else {
        const __m256i r1 = leg_avx2gfni_bmat(rho_pows[1]), r2 = leg_avx2gfni_bmat(rho_pows[2]);
        for (; off + 32u <= coded_bytes; off += 32u) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off), _mm256_xor_si256(x0, _mm256_xor_si256(x1, x2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off), _mm256_xor_si256(x0, _mm256_xor_si256(leg_avx2gfni_gmul(x1, r1), leg_avx2gfni_gmul(x2, r2))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off), _mm256_xor_si256(x0, _mm256_xor_si256(leg_avx2gfni_gmul(x1, r2), leg_avx2gfni_gmul(x2, r1))));
        }
    }
    for (; off < coded_bytes; ++off) {
        if (d == 5u) {
            uint8_t* const b3 = class_base + 3u * coded_bytes;
            uint8_t* const b4 = class_base + 4u * coded_bytes;
            const uint8_t x0 = b0[off], x1 = b1[off], x2 = b2[off], x3 = b3[off], x4 = b4[off];
            b0[off] = static_cast<uint8_t>(x0 ^ x1 ^ x2 ^ x3 ^ x4);
            b1[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[1]][x1] ^ kLeg.mul_row[rho_pows[2]][x2] ^ kLeg.mul_row[rho_pows[3]][x3] ^ kLeg.mul_row[rho_pows[4]][x4]);
            b2[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[2]][x1] ^ kLeg.mul_row[rho_pows[4]][x2] ^ kLeg.mul_row[rho_pows[1]][x3] ^ kLeg.mul_row[rho_pows[3]][x4]);
            b3[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[3]][x1] ^ kLeg.mul_row[rho_pows[1]][x2] ^ kLeg.mul_row[rho_pows[4]][x3] ^ kLeg.mul_row[rho_pows[2]][x4]);
            b4[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[4]][x1] ^ kLeg.mul_row[rho_pows[3]][x2] ^ kLeg.mul_row[rho_pows[2]][x3] ^ kLeg.mul_row[rho_pows[1]][x4]);
        } else {
            const uint8_t x0 = b0[off], x1 = b1[off], x2 = b2[off];
            b0[off] = static_cast<uint8_t>(x0 ^ x1 ^ x2);
            b1[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[1]][x1] ^ kLeg.mul_row[rho_pows[2]][x2]);
            b2[off] = static_cast<uint8_t>(x0 ^ kLeg.mul_row[rho_pows[2]][x1] ^ kLeg.mul_row[rho_pows[1]][x2]);
        }
    }
}

// 5. Pre-K05 AVX-512 (hoisted 4 LUT pairs, 4-mul d=3, 16-mul d=5)
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl"))) static inline __m512i leg_avx512_madd(
    __m512i acc, __m512i slo, __m512i shi, __m512i l_lo, __m512i l_hi) noexcept {
    return _mm512_ternarylogic_epi64(acc, _mm512_shuffle_epi8(l_lo, slo), _mm512_shuffle_epi8(l_hi, shi), 0x96);
}

__attribute__((noinline, target("avx512f,avx512bw,avx512vl"))) void legacy_fold_avx512(
    uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    uint8_t* const c0 = class_base;
    uint8_t* const c1 = class_base + coded_bytes;
    uint8_t* const c2 = class_base + 2u * coded_bytes;
    size_t off = 0u;
    if (d == 5u) {
        uint8_t* const c3 = class_base + 3u * coded_bytes;
        uint8_t* const c4 = class_base + 4u * coded_bytes;
        const __m512i llo[4] = {
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_lo[rho_pows[1]]))),
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_lo[rho_pows[2]]))),
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_lo[rho_pows[3]]))),
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_lo[rho_pows[4]]))),
        };
        const __m512i lhi[4] = {
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_hi[rho_pows[1]]))),
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_hi[rho_pows[2]]))),
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_hi[rho_pows[3]]))),
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_hi[rho_pows[4]]))),
        };
        const int idx[4][4] = {{0, 1, 2, 3}, {1, 3, 0, 2}, {2, 0, 3, 1}, {3, 2, 1, 0}};
        const uint8_t* const cps[4] = {c1, c2, c3, c4};
        for (; off + 64u <= coded_bytes; off += 64u) {
            const __m512i x0 = _mm512_loadu_si512(c0 + off);
            __m512i f0 = x0, f1 = x0, f2 = x0, f3 = x0, f4 = x0;
            for (int j = 0; j < 4; ++j) {
                const __m512i x = _mm512_loadu_si512(cps[j] + off);
                const __m512i slo = _mm512_and_si512(x, m0f), shi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f);
                f0 = _mm512_xor_si512(f0, x);
                f1 = leg_avx512_madd(f1, slo, shi, llo[idx[j][0]], lhi[idx[j][0]]);
                f2 = leg_avx512_madd(f2, slo, shi, llo[idx[j][1]], lhi[idx[j][1]]);
                f3 = leg_avx512_madd(f3, slo, shi, llo[idx[j][2]], lhi[idx[j][2]]);
                f4 = leg_avx512_madd(f4, slo, shi, llo[idx[j][3]], lhi[idx[j][3]]);
            }
            _mm512_storeu_si512(c0 + off, f0);
            _mm512_storeu_si512(c1 + off, f1);
            _mm512_storeu_si512(c2 + off, f2);
            _mm512_storeu_si512(c3 + off, f3);
            _mm512_storeu_si512(c4 + off, f4);
        }
        if (off < coded_bytes) {
            const __mmask64 mk = static_cast<__mmask64>((1ULL << (coded_bytes - off)) - 1ULL);
            const __m512i x0 = _mm512_maskz_loadu_epi8(mk, c0 + off);
            __m512i f0 = x0, f1 = x0, f2 = x0, f3 = x0, f4 = x0;
            for (int j = 0; j < 4; ++j) {
                const __m512i x = _mm512_maskz_loadu_epi8(mk, cps[j] + off);
                const __m512i slo = _mm512_and_si512(x, m0f), shi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f);
                f0 = _mm512_xor_si512(f0, x);
                f1 = leg_avx512_madd(f1, slo, shi, llo[idx[j][0]], lhi[idx[j][0]]);
                f2 = leg_avx512_madd(f2, slo, shi, llo[idx[j][1]], lhi[idx[j][1]]);
                f3 = leg_avx512_madd(f3, slo, shi, llo[idx[j][2]], lhi[idx[j][2]]);
                f4 = leg_avx512_madd(f4, slo, shi, llo[idx[j][3]], lhi[idx[j][3]]);
            }
            _mm512_mask_storeu_epi8(c0 + off, mk, f0);
            _mm512_mask_storeu_epi8(c1 + off, mk, f1);
            _mm512_mask_storeu_epi8(c2 + off, mk, f2);
            _mm512_mask_storeu_epi8(c3 + off, mk, f3);
            _mm512_mask_storeu_epi8(c4 + off, mk, f4);
        }
    } else {
        const __m512i lr1_lo = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_lo[rho_pows[1]])));
        const __m512i lr1_hi = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_hi[rho_pows[1]])));
        const __m512i lr2_lo = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_lo[rho_pows[2]])));
        const __m512i lr2_hi = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeg.nib_hi[rho_pows[2]])));
        for (; off + 64u <= coded_bytes; off += 64u) {
            const __m512i x0 = _mm512_loadu_si512(c0 + off);
            const __m512i x1 = _mm512_loadu_si512(c1 + off);
            const __m512i x2 = _mm512_loadu_si512(c2 + off);
            const __m512i s1_lo = _mm512_and_si512(x1, m0f), s1_hi = _mm512_and_si512(_mm512_srli_epi16(x1, 4), m0f);
            const __m512i s2_lo = _mm512_and_si512(x2, m0f), s2_hi = _mm512_and_si512(_mm512_srli_epi16(x2, 4), m0f);
            _mm512_storeu_si512(c0 + off, _mm512_ternarylogic_epi64(x0, x1, x2, 0x96));
            _mm512_storeu_si512(c1 + off, leg_avx512_madd(leg_avx512_madd(x0, s1_lo, s1_hi, lr1_lo, lr1_hi), s2_lo, s2_hi, lr2_lo, lr2_hi));
            _mm512_storeu_si512(c2 + off, leg_avx512_madd(leg_avx512_madd(x0, s1_lo, s1_hi, lr2_lo, lr2_hi), s2_lo, s2_hi, lr1_lo, lr1_hi));
        }
        if (off < coded_bytes) {
            const __mmask64 mk = static_cast<__mmask64>((1ULL << (coded_bytes - off)) - 1ULL);
            const __m512i x0 = _mm512_maskz_loadu_epi8(mk, c0 + off);
            const __m512i x1 = _mm512_maskz_loadu_epi8(mk, c1 + off);
            const __m512i x2 = _mm512_maskz_loadu_epi8(mk, c2 + off);
            const __m512i s1_lo = _mm512_and_si512(x1, m0f), s1_hi = _mm512_and_si512(_mm512_srli_epi16(x1, 4), m0f);
            const __m512i s2_lo = _mm512_and_si512(x2, m0f), s2_hi = _mm512_and_si512(_mm512_srli_epi16(x2, 4), m0f);
            _mm512_mask_storeu_epi8(c0 + off, mk, _mm512_ternarylogic_epi64(x0, x1, x2, 0x96));
            _mm512_mask_storeu_epi8(c1 + off, mk, leg_avx512_madd(leg_avx512_madd(x0, s1_lo, s1_hi, lr1_lo, lr1_hi), s2_lo, s2_hi, lr2_lo, lr2_hi));
            _mm512_mask_storeu_epi8(c2 + off, mk, leg_avx512_madd(leg_avx512_madd(x0, s1_lo, s1_hi, lr2_lo, lr2_hi), s2_lo, s2_hi, lr1_lo, lr1_hi));
        }
    }
}

// 6. Pre-K05 AVX-512+GFNI (exact origin/main 4-mul d=3, 16-mul d=5)
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,gfni"))) static inline __m512i leg_avx512gfni_bmat(uint8_t c) noexcept {
    return _mm512_set1_epi64(static_cast<long long>(kLeg.gfni_mat[c]));
}
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,gfni"))) static inline __m512i leg_avx512gfni_gmul(__m512i a, __m512i m) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(a, m, 0);
}
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,gfni"))) static inline __m512i leg_avx512gfni_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

__attribute__((noinline, target("avx512f,avx512bw,avx512vl,gfni"))) void legacy_fold_avx512_gfni(
    uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    uint8_t* const b0 = class_base;
    uint8_t* const b1 = class_base + coded_bytes;
    uint8_t* const b2 = class_base + 2u * coded_bytes;
    size_t off = 0u;
    if (d == 5u) {
        uint8_t* const b3 = class_base + 3u * coded_bytes;
        uint8_t* const b4 = class_base + 4u * coded_bytes;
        const __m512i r1 = leg_avx512gfni_bmat(rho_pows[1]), r2 = leg_avx512gfni_bmat(rho_pows[2]);
        const __m512i r3 = leg_avx512gfni_bmat(rho_pows[3]), r4 = leg_avx512gfni_bmat(rho_pows[4]);
        for (; off + 64u <= coded_bytes; off += 64u) {
            const __m512i x0 = _mm512_loadu_si512(b0 + off);
            const __m512i x1 = _mm512_loadu_si512(b1 + off);
            const __m512i x2 = _mm512_loadu_si512(b2 + off);
            const __m512i x3 = _mm512_loadu_si512(b3 + off);
            const __m512i x4 = _mm512_loadu_si512(b4 + off);
            const __m512i f0 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, x1, x2), x3, x4);
            const __m512i f1 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r1), leg_avx512gfni_gmul(x2, r2)), leg_avx512gfni_gmul(x3, r3), leg_avx512gfni_gmul(x4, r4));
            const __m512i f2 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r2), leg_avx512gfni_gmul(x2, r4)), leg_avx512gfni_gmul(x3, r1), leg_avx512gfni_gmul(x4, r3));
            const __m512i f3 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r3), leg_avx512gfni_gmul(x2, r1)), leg_avx512gfni_gmul(x3, r4), leg_avx512gfni_gmul(x4, r2));
            const __m512i f4 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r4), leg_avx512gfni_gmul(x2, r3)), leg_avx512gfni_gmul(x3, r2), leg_avx512gfni_gmul(x4, r1));
            _mm512_storeu_si512(b0 + off, f0);
            _mm512_storeu_si512(b1 + off, f1);
            _mm512_storeu_si512(b2 + off, f2);
            _mm512_storeu_si512(b3 + off, f3);
            _mm512_storeu_si512(b4 + off, f4);
        }
        if (off < coded_bytes) {
            const __mmask64 mk = static_cast<__mmask64>((1ULL << (coded_bytes - off)) - 1ULL);
            const __m512i x0 = _mm512_maskz_loadu_epi8(mk, b0 + off);
            const __m512i x1 = _mm512_maskz_loadu_epi8(mk, b1 + off);
            const __m512i x2 = _mm512_maskz_loadu_epi8(mk, b2 + off);
            const __m512i x3 = _mm512_maskz_loadu_epi8(mk, b3 + off);
            const __m512i x4 = _mm512_maskz_loadu_epi8(mk, b4 + off);
            const __m512i f0 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, x1, x2), x3, x4);
            const __m512i f1 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r1), leg_avx512gfni_gmul(x2, r2)), leg_avx512gfni_gmul(x3, r3), leg_avx512gfni_gmul(x4, r4));
            const __m512i f2 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r2), leg_avx512gfni_gmul(x2, r4)), leg_avx512gfni_gmul(x3, r1), leg_avx512gfni_gmul(x4, r3));
            const __m512i f3 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r3), leg_avx512gfni_gmul(x2, r1)), leg_avx512gfni_gmul(x3, r4), leg_avx512gfni_gmul(x4, r2));
            const __m512i f4 = leg_avx512gfni_xor3(leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r4), leg_avx512gfni_gmul(x2, r3)), leg_avx512gfni_gmul(x3, r2), leg_avx512gfni_gmul(x4, r1));
            _mm512_mask_storeu_epi8(b0 + off, mk, f0);
            _mm512_mask_storeu_epi8(b1 + off, mk, f1);
            _mm512_mask_storeu_epi8(b2 + off, mk, f2);
            _mm512_mask_storeu_epi8(b3 + off, mk, f3);
            _mm512_mask_storeu_epi8(b4 + off, mk, f4);
        }
    } else {
        const __m512i r1 = leg_avx512gfni_bmat(rho_pows[1]), r2 = leg_avx512gfni_bmat(rho_pows[2]);
        for (; off + 64u <= coded_bytes; off += 64u) {
            const __m512i x0 = _mm512_loadu_si512(b0 + off);
            const __m512i x1 = _mm512_loadu_si512(b1 + off);
            const __m512i x2 = _mm512_loadu_si512(b2 + off);
            _mm512_storeu_si512(b0 + off, leg_avx512gfni_xor3(x0, x1, x2));
            _mm512_storeu_si512(b1 + off, leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r1), leg_avx512gfni_gmul(x2, r2)));
            _mm512_storeu_si512(b2 + off, leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r2), leg_avx512gfni_gmul(x2, r1)));
        }
        if (off < coded_bytes) {
            const __mmask64 mk = static_cast<__mmask64>((1ULL << (coded_bytes - off)) - 1ULL);
            const __m512i x0 = _mm512_maskz_loadu_epi8(mk, b0 + off);
            const __m512i x1 = _mm512_maskz_loadu_epi8(mk, b1 + off);
            const __m512i x2 = _mm512_maskz_loadu_epi8(mk, b2 + off);
            _mm512_mask_storeu_epi8(b0 + off, mk, leg_avx512gfni_xor3(x0, x1, x2));
            _mm512_mask_storeu_epi8(b1 + off, mk, leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r1), leg_avx512gfni_gmul(x2, r2)));
            _mm512_mask_storeu_epi8(b2 + off, mk, leg_avx512gfni_xor3(x0, leg_avx512gfni_gmul(x1, r2), leg_avx512gfni_gmul(x2, r1)));
        }
    }
}
#endif

void dispatch_legacy_fold(serval::IsaLevel isa, uint8_t* class_base, uint32_t d,
                          const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    (void)isa;
#if defined(__x86_64__)
    switch (isa) {
        case serval::IsaLevel::Avx512Gfni: legacy_fold_avx512_gfni(class_base, d, rho_pows, coded_bytes); return;
        case serval::IsaLevel::Avx512:     legacy_fold_avx512(class_base, d, rho_pows, coded_bytes); return;
        case serval::IsaLevel::Avx2Gfni:   legacy_fold_avx2_gfni(class_base, d, rho_pows, coded_bytes); return;
        case serval::IsaLevel::Avx2:       legacy_fold_avx2(class_base, d, rho_pows, coded_bytes); return;
        case serval::IsaLevel::Ssse3:      legacy_fold_ssse3(class_base, d, rho_pows, coded_bytes); return;
        default: break;
    }
#endif
    legacy_fold_scalar(class_base, d, rho_pows, coded_bytes);
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

// Exact Student-t 97.5% quantile for df = n - 1 (n >= 2)
double student_t_975(size_t n) noexcept {
    if (n <= 1u) return 0.0;
    const size_t df = n - 1u;
    static constexpr double kT[31] = {
        0.0,    12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
        2.2010,  2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
        2.0796,  2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423
    };
    if (df <= 30u) return kT[df];
    return 1.95996 + 2.372 / static_cast<double>(df);
}

struct PairedStats {
    double base_med = 0.0;
    double cand_med = 0.0;
    double speedup_x = 1.0;
    double ci95_lo_x = 1.0;
    double ci95_hi_x = 1.0;
};

PairedStats compute_paired_ns_stats(const std::vector<double>& base_ns, const std::vector<double>& cand_ns) {
    PairedStats s{};
    s.base_med = median_vec(base_ns);
    s.cand_med = median_vec(cand_ns);
    std::vector<double> lr;
    lr.reserve(base_ns.size());
    for (size_t i = 0; i < base_ns.size(); ++i) {
        lr.push_back(std::log(std::max(1e-9, base_ns[i]) / std::max(1e-9, cand_ns[i])));
    }
    const double mean = std::accumulate(lr.begin(), lr.end(), 0.0) / static_cast<double>(lr.size());
    double sq = 0.0;
    for (double x : lr) sq += (x - mean) * (x - mean);
    const double sd = (lr.size() > 1u) ? std::sqrt(sq / static_cast<double>(lr.size() - 1u)) : 0.0;
    const double hw = student_t_975(lr.size()) * sd / std::sqrt(static_cast<double>(lr.size()));
    // P1-3: Pair geometric-mean block ratio point estimate directly with its Student-t 95% CI!
    s.speedup_x = std::exp(mean);
    s.ci95_lo_x = std::exp(mean - hw);
    s.ci95_hi_x = std::exp(mean + hw);
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_csv = "r4_stage3_k05_direct_fold.csv";
    int cpu_id = 48;
    uint32_t blocks = 15u;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out-csv" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--cpu" && i + 1 < argc) cpu_id = std::stoi(argv[++i]);
        else if (a == "--blocks" && i + 1 < argc) blocks = static_cast<uint32_t>(std::stoul(argv[++i]));
    }

    pin_cpu(cpu_id);
    const std::string bin_sha = self_exe_sha256();
    std::printf("[K05 Direct Fold ABBA] Pinned CPU %d, blocks=%u, sha=%s, bin_sha256=%s\n",
                cpu_id, blocks, SERVAL_GIT_SHA, bin_sha.substr(0, 16).c_str());

    struct IsaInfo {
        const char* name;
        serval::IsaLevel level;
        uint32_t c_code;
    };
    const IsaInfo isas[] = {
        {"avx512_gfni", serval::IsaLevel::Avx512Gfni, SERVAL_ISA_AVX512_GFNI},
        {"avx512",      serval::IsaLevel::Avx512,     SERVAL_ISA_AVX512},
        {"avx2_gfni",   serval::IsaLevel::Avx2Gfni,   SERVAL_ISA_AVX2_GFNI},
        {"avx2",        serval::IsaLevel::Avx2,       SERVAL_ISA_AVX2},
        {"ssse3",       serval::IsaLevel::Ssse3,      SERVAL_ISA_SSSE3},
        {"scalar",      serval::IsaLevel::Scalar,     SERVAL_ISA_SCALAR},
    };
    const uint32_t r4_ws[] = {64u, 128u, 1024u, 4096u, 16384u};

    // Exact production 0x11D primitive d-th roots: d=3 -> 0xD6 (0xD6^2 = 0xD7, 0xD6^0xD7 = 0x01);
    // d=5 -> 0x0A (powers: 0x01, 0x0A, 0x44, 0x92, 0xDD; 0x0A^0x44^0x92^0xDD = 0x01).
    const uint8_t rho3[8] = {0x01u, 0xD6u, 0xD7u, 0x01u, 0u, 0u, 0u, 0u};
    const uint8_t rho5[8] = {0x01u, 0x0Au, 0x44u, 0x92u, 0xDDu, 0x01u, 0u, 0u};

    std::ofstream out(out_csv);
    out << "suite,isa,w,d,metric,base_median,cand_k05_median,speedup_x,ci95_lo_x,ci95_hi_x,"
           "fold_emit_ns,nonfold_emit_ns,fold_share_pct,blocks,verified,git_sha,bin_sha256\n";

    alignas(64) uint8_t ref_buf[8 * 1472]{};
    alignas(64) uint8_t cand_buf[8 * 1472]{};
    alignas(64) uint8_t work_buf[8 * 1472]{};

    for (const auto& isa : isas) {
        // 1. Bit-exactness verification across both 1408 B and odd-tail 1409 B for d=3 and d=5!
        for (uint32_t d : {3u, 5u}) {
            const uint8_t* rp = (d == 3u) ? rho3 : rho5;
            for (size_t cb : {size_t{1408u}, size_t{1409u}}) {
                for (size_t i = 0; i < d * cb; ++i) {
                    const uint8_t v = static_cast<uint8_t>((i * 131u + d * 17u + 0x5Au) & 0xFFu);
                    ref_buf[i] = v;
                    cand_buf[i] = v;
                }
                dispatch_legacy_fold(isa.level, ref_buf, d, rp, cb);
                serval::v2::stream::dispatch_stream_r4_fold_class_gf8(isa.level, cand_buf, d, rp, cb);
                if (std::memcmp(ref_buf, cand_buf, d * cb) != 0) {
                    std::fprintf(stderr, "[FATAL] K05 bit-exactness mismatch on isa=%s d=%u cb=%zu!\n",
                                 isa.name, d, cb);
                    return 1;
                }
            }
        }

        // 2. Direct single-binary fold-kernel ABBA (B-A-A-B) + Split Fold-Emit vs Non-Fold-Emit C99 measurement!
        for (uint32_t w : r4_ws) {
            const uint32_t d = (w <= 128u) ? 3u : 5u;
            const uint8_t* rp = (d == 3u) ? rho3 : rho5;
            const size_t cb = 1408u;
            const uint32_t inner_iters = (isa.level == serval::IsaLevel::Scalar) ? 400u : 2500u;

            for (size_t i = 0; i < d * cb; ++i) {
                work_buf[i] = static_cast<uint8_t>((i * 73u + w) & 0xFFu);
            }

            // Warmup
            for (uint32_t k = 0; k < 128u; ++k) {
                dispatch_legacy_fold(isa.level, work_buf, d, rp, cb);
                serval::v2::stream::dispatch_stream_r4_fold_class_gf8(isa.level, work_buf, d, rp, cb);
            }

            std::vector<double> base_ns_blocks, cand_ns_blocks;
            base_ns_blocks.reserve(blocks);
            cand_ns_blocks.reserve(blocks);

            for (uint32_t blk = 0u; blk < blocks; ++blk) {
                auto time_leg = [&]() -> double {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (uint32_t it = 0u; it < inner_iters; ++it) {
                        dispatch_legacy_fold(isa.level, work_buf, d, rp, cb);
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration<double, std::nano>(t1 - t0).count() / inner_iters;
                };
                auto time_k05 = [&]() -> double {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (uint32_t it = 0u; it < inner_iters; ++it) {
                        serval::v2::stream::dispatch_stream_r4_fold_class_gf8(isa.level, work_buf, d, rp, cb);
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration<double, std::nano>(t1 - t0).count() / inner_iters;
                };

                // Balanced B-A-A-B (even block) / A-B-B-A (odd block) to cancel linear drift!
                double b_val = 0.0, c_val = 0.0;
                if ((blk & 1u) == 0u) {
                    const double b1 = time_leg();
                    const double c1 = time_k05();
                    const double c2 = time_k05();
                    const double b2 = time_leg();
                    b_val = 0.5 * (b1 + b2);
                    c_val = 0.5 * (c1 + c2);
                } else {
                    const double c1 = time_k05();
                    const double b1 = time_leg();
                    const double b2 = time_leg();
                    const double c2 = time_k05();
                    b_val = 0.5 * (b1 + b2);
                    c_val = 0.5 * (c1 + c2);
                }
                base_ns_blocks.push_back(b_val);
                cand_ns_blocks.push_back(c_val);
            }

            const PairedStats ps = compute_paired_ns_stats(base_ns_blocks, cand_ns_blocks);

            // Split Fold-Emit vs Non-Fold-Emit timing on live C99 SERVAL_WIRE_V2_STREAM_R4 encoder
            serval_v2_options_t eo{};
            if (serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) != SERVAL_STATUS_OK) return 1;
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = w;
            eo.packet_bytes = 1408u;
            eo.isa = isa.c_code;
            size_t ews = 0u;
            if (serval_stream_v2_encoder_workspace_bytes(&eo, &ews) != SERVAL_STATUS_OK) return 1;
            void* ebuf = std::aligned_alloc(64u, ((ews + 63u) / 64u) * 64u);
            std::memset(ebuf, 0, ews);
            serval_stream_v2_encoder_t* enc = nullptr;
            if (serval_stream_v2_encoder_create(&eo, ebuf, ews, &enc) != SERVAL_STATUS_OK) return 1;

            alignas(64) uint8_t src_pkt[1408]{};
            alignas(64) uint8_t rep_wire[1536]{};
            for (size_t b = 0; b < sizeof(src_pkt); ++b) src_pkt[b] = static_cast<uint8_t>((b * 37u + 11u) & 0xFFu);

            serval::v2::R4ProfileParams pp{};
            if (!serval::v2::r4_get_profile_params(w, pp)) return 1;
            const uint32_t L = pp.L;
            const uint32_t scan_steps = pp.scan_steps;
            uint64_t seq = 0u;
            for (uint32_t s = 0u; s < std::min<uint32_t>(w, 256u); ++s) {
                (void)serval_stream_v2_encoder_add_source(enc, seq++, SERVAL_UEP_TIER_HIGH, src_pkt, sizeof(src_pkt));
            }
            const uint32_t cycles = (isa.level == serval::IsaLevel::Scalar) ? 4u : 20u;
            std::vector<double> fold_emits, nonfold_emits;
            uint32_t ord = 0u;
            // Warmup 1 cycle
            for (uint32_t j = 0u; j < L; ++j) {
                if ((j & 3u) == 0u) (void)serval_stream_v2_encoder_add_source(enc, seq++, SERVAL_UEP_TIER_HIGH, src_pkt, sizeof(src_pkt));
                size_t rw = 0u;
                (void)serval_stream_v2_encoder_emit_repair(enc, ord++, rep_wire, sizeof(rep_wire), &rw);
            }
            for (uint32_t cyc = 0u; cyc < cycles; ++cyc) {
                for (uint32_t j = 0u; j < L; ++j) {
                    if ((j & 3u) == 0u) (void)serval_stream_v2_encoder_add_source(enc, seq++, SERVAL_UEP_TIER_HIGH, src_pkt, sizeof(src_pkt));
                    const uint32_t step_j = ord % L;
                    size_t rw = 0u;
                    const auto t0 = std::chrono::steady_clock::now();
                    const serval_status_t st =
                        serval_stream_v2_encoder_emit_repair(enc, ord++, rep_wire, sizeof(rep_wire), &rw);
                    const auto t1 = std::chrono::steady_clock::now();
                    if (st != SERVAL_STATUS_OK) return 1;
                    const double dt_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
                    if (step_j >= scan_steps) fold_emits.push_back(dt_ns);
                    else nonfold_emits.push_back(dt_ns);
                }
            }
            serval_stream_v2_encoder_destroy(enc);
            std::free(ebuf);

            const double fold_med = median_vec(fold_emits);
            const double nonfold_med = median_vec(nonfold_emits);
            const double fold_share = 100.0 * static_cast<double>(fold_emits.size()) /
                                      static_cast<double>(fold_emits.size() + nonfold_emits.size());

            out << "direct_fold_kernel," << isa.name << "," << w << "," << d << ",fold_class_ns,"
                << ps.base_med << "," << ps.cand_med << "," << ps.speedup_x << ","
                << ps.ci95_lo_x << "," << ps.ci95_hi_x << ","
                << fold_med << "," << nonfold_med << "," << fold_share << ","
                << blocks << ",1," << SERVAL_GIT_SHA << "," << bin_sha << "\n";

            std::printf("  direct_fold | %-11s | W=%5u (d=%u) | fold: %7.1f -> %6.1f ns (%.3fx [%.3f, %.3f]) | fold_emit=%.0f ns vs nonfold=%.0f ns (fold_share=%.1f%%)\n",
                        isa.name, w, d, ps.base_med, ps.cand_med, ps.speedup_x, ps.ci95_lo_x, ps.ci95_hi_x,
                        fold_med, nonfold_med, fold_share);
        }
    }

    // 3. Single-Binary Isolated Legacy-vs-New `O1` `GF(2^32)` Dot Kernel ABBA (`P2-4`):
    //    Tests both `q_simd = 256 < plane_stride = 320` (variable-length cohort, pre-O1 chunked `kt.matmul_gf32`)
    //    and `q_simd = 320 == plane_stride = 320` (full-MTU cohort, pre-O1 1-stripe `dispatch_stream_dot_gf32_1dst`
    //    vs O1 2-stripe 128 B same-source `dispatch_stream_uep_dot_gf32_1dst`) across all 6 x86-64 ISAs (`K = 24`)!
    {
        constexpr uint32_t kCnt = 24u;
        constexpr size_t kPlaneStride = 320u;
        constexpr size_t kSlotBytes = 4u * kPlaneStride;
        std::vector<uint8_t> src_arena(kCnt * kSlotBytes, 0u);
        for (size_t i = 0u; i < src_arena.size(); ++i) {
            src_arena[i] = static_cast<uint8_t>((i * 131u + 0x3Du) & 0xFFu);
        }
        const uint8_t* sptrs[kCnt]{};
        uint32_t coeffs[kCnt]{};
        for (uint32_t c = 0u; c < kCnt; ++c) {
            sptrs[c] = src_arena.data() + static_cast<size_t>(c) * kSlotBytes;
            coeffs[c] = 0x9E3779B9u ^ (c * 0x85EBCA6Bu + 0x10203041u);
        }
        alignas(64) uint8_t dst_leg[kSlotBytes]{};
        alignas(64) uint8_t dst_o1[kSlotBytes]{};

        auto legacy_o1_dot = [&](const serval::KernelTable& kt, serval::IsaLevel lv, uint8_t* dst_base, size_t q_simd) {
            if (q_simd == kPlaneStride) {
                serval::v2::stream::dispatch_stream_dot_gf32_1dst(
                    lv, dst_base, sptrs, coeffs, kCnt, 4u * kPlaneStride, /*accumulate=*/false);
                return;
            }
            uint8_t* d0 = dst_base;
            uint8_t* d1 = dst_base + 2u * kPlaneStride;
            uint8_t* d2 = dst_base + 1u * kPlaneStride;
            uint8_t* d3 = dst_base + 3u * kPlaneStride;
            serval::PlaneRows drows{};
            drows.rows[0] = &d0;
            drows.rows[1] = &d1;
            drows.rows[2] = &d2;
            drows.rows[3] = &d3;
            const uint8_t* s0[16];
            const uint8_t* s1[16];
            const uint8_t* s2[16];
            const uint8_t* s3[16];
            for (uint32_t i0 = 0u; i0 < kCnt; i0 += 16u) {
                const uint32_t n = (kCnt - i0 > 16u) ? 16u : (kCnt - i0);
                for (uint32_t k = 0u; k < n; ++k) {
                    const uint8_t* b = sptrs[i0 + k];
                    s0[k] = b;
                    s1[k] = b + 2u * kPlaneStride;
                    s2[k] = b + 1u * kPlaneStride;
                    s3[k] = b + 3u * kPlaneStride;
                }
                serval::ConstPlaneRows srows{};
                srows.rows[0] = s0;
                srows.rows[1] = s1;
                srows.rows[2] = s2;
                srows.rows[3] = s3;
                kt.matmul_gf32(drows, 1u, srows, n, coeffs + i0, 0u, q_simd, i0 > 0u);
            }
        };

        struct O1Case {
            const char* suite;
            size_t q_simd;
        };
        const O1Case o1_cases[2] = {
            {"o1_gf32_dot_varlen",  256u},
            {"o1_gf32_dot_fullmtu", 320u},
        };

        for (const auto& isa : isas) {
            const serval::KernelTable& kt = serval::get_kernels_for_isa(isa.level);
            for (const auto& oc : o1_cases) {
                std::memset(dst_leg, 0xAA, sizeof(dst_leg));
                std::memset(dst_o1, 0x55, sizeof(dst_o1));
                legacy_o1_dot(kt, isa.level, dst_leg, oc.q_simd);
                serval::v2::stream::dispatch_stream_uep_dot_gf32_1dst(
                    isa.level, dst_o1, sptrs, coeffs, kCnt, kPlaneStride, oc.q_simd, /*accumulate=*/false);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    if (std::memcmp(dst_leg + p * kPlaneStride, dst_o1 + p * kPlaneStride, oc.q_simd) != 0) {
                        std::fprintf(stderr, "[FATAL] O1 GF32 dot mismatch on isa=%s suite=%s plane=%u!\n",
                                     isa.name, oc.suite, p);
                        return 1;
                    }
                }

                const uint32_t iters = (isa.level == serval::IsaLevel::Scalar) ? 200u : 2500u;
                for (uint32_t w_it = 0u; w_it < 64u; ++w_it) {
                    legacy_o1_dot(kt, isa.level, dst_leg, oc.q_simd);
                    serval::v2::stream::dispatch_stream_uep_dot_gf32_1dst(
                        isa.level, dst_o1, sptrs, coeffs, kCnt, kPlaneStride, oc.q_simd, /*accumulate=*/false);
                }

                std::vector<double> b_blocks, c_blocks;
                b_blocks.reserve(blocks);
                c_blocks.reserve(blocks);
                for (uint32_t blk = 0u; blk < blocks; ++blk) {
                    auto t_leg = [&]() -> double {
                        const auto t0 = std::chrono::steady_clock::now();
                        for (uint32_t it = 0u; it < iters; ++it) {
                            legacy_o1_dot(kt, isa.level, dst_leg, oc.q_simd);
                        }
                        const auto t1 = std::chrono::steady_clock::now();
                        return std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
                    };
                    auto t_cand = [&]() -> double {
                        const auto t0 = std::chrono::steady_clock::now();
                        for (uint32_t it = 0u; it < iters; ++it) {
                            serval::v2::stream::dispatch_stream_uep_dot_gf32_1dst(
                                isa.level, dst_o1, sptrs, coeffs, kCnt, kPlaneStride, oc.q_simd, /*accumulate=*/false);
                        }
                        const auto t1 = std::chrono::steady_clock::now();
                        return std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
                    };
                    double bv = 0.0, cv = 0.0;
                    if ((blk & 1u) == 0u) {
                        const double b1 = t_leg(), c1 = t_cand(), c2 = t_cand(), b2 = t_leg();
                        bv = 0.5 * (b1 + b2);
                        cv = 0.5 * (c1 + c2);
                    } else {
                        const double c1 = t_cand(), b1 = t_leg(), b2 = t_leg(), c2 = t_cand();
                        bv = 0.5 * (b1 + b2);
                        cv = 0.5 * (c1 + c2);
                    }
                    b_blocks.push_back(bv);
                    c_blocks.push_back(cv);
                }

                const PairedStats ps = compute_paired_ns_stats(b_blocks, c_blocks);
                out << oc.suite << "," << isa.name << "," << kCnt << "," << oc.q_simd << ",gf32_dot_ns,"
                    << ps.base_med << "," << ps.cand_med << "," << ps.speedup_x << ","
                    << ps.ci95_lo_x << "," << ps.ci95_hi_x << ",0.0,0.0,100.0,"
                    << blocks << ",1," << SERVAL_GIT_SHA << "," << bin_sha << "\n";
                std::printf("  %-19s | %-11s | K=%2u q_simd=%3zu | %7.1f -> %6.1f ns (%.3fx [%.3f, %.3f])\n",
                            oc.suite, isa.name, kCnt, oc.q_simd,
                            ps.base_med, ps.cand_med, ps.speedup_x, ps.ci95_lo_x, ps.ci95_hi_x);
            }
        }
    }

    std::printf("[K05 Direct Fold ABBA] Complete! Wrote %s\n", out_csv.c_str());
    return 0;
}
