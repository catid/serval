#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace exp1_simd {
namespace {

inline __m256i mul_gf8_vec(__m256i a, uint8_t c) noexcept {
    return _mm256_gf2p8mul_epi8(a, _mm256_set1_epi8(static_cast<char>(c)));
}

inline void gf16_mul_add_vec(__m256i& d0, __m256i& d1,
                             __m256i a0, __m256i a1,
                             __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    const __m256i p0 = _mm256_gf2p8mul_epi8(a0, vk0);
    const __m256i p1 = _mm256_gf2p8mul_epi8(a1, vk1);
    const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), vk2);
    d0 = _mm256_xor_si256(d0, _mm256_xor_si256(p0, p1));
    d1 = _mm256_xor_si256(d1, _mm256_xor_si256(p0, p2));
}

}  // namespace

// Planar GF(2^16) row elim: dst[off..len) ^= factor * piv[off..len)
// factor pre-folded: k0 = c0, k1 = alpha*c1, k2 = c0^c1.
// off and len must be multiples of 32 (32B aligned pointers).
void elim_row_gf16_gfni(uint8_t* dst0, uint8_t* dst1,
                        const uint8_t* piv0, const uint8_t* piv1,
                        uint8_t k0, uint8_t k1, uint8_t k2,
                        size_t off, size_t len) noexcept {
    const __m256i vk0 = _mm256_set1_epi8(static_cast<char>(k0));
    const __m256i vk1 = _mm256_set1_epi8(static_cast<char>(k1));
    const __m256i vk2 = _mm256_set1_epi8(static_cast<char>(k2));
    for (size_t i = off; i < len; i += 32) {
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(piv0 + i));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(piv1 + i));
        __m256i d0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst0 + i));
        __m256i d1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst1 + i));
        gf16_mul_add_vec(d0, d1, a0, a1, vk0, vk1, vk2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst0 + i), d0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst1 + i), d1);
    }
}

// Planar GF(2^32) row elim: dst[off..len) ^= factor * piv[off..len)
// factor = C0 + C1*v -> K0 = C0, K1 = beta*C1, K2 = C0^C1
// Each Ki pre-folded into (k0, k1, k2) bytes.
void elim_row_gf32_gfni(uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3,
                        const uint8_t* piv0, const uint8_t* piv1, const uint8_t* piv2, const uint8_t* piv3,
                        const uint8_t k[9],
                        size_t off, size_t len) noexcept {
    const __m256i k00 = _mm256_set1_epi8(static_cast<char>(k[0]));
    const __m256i k01 = _mm256_set1_epi8(static_cast<char>(k[1]));
    const __m256i k02 = _mm256_set1_epi8(static_cast<char>(k[2]));
    const __m256i k10 = _mm256_set1_epi8(static_cast<char>(k[3]));
    const __m256i k11 = _mm256_set1_epi8(static_cast<char>(k[4]));
    const __m256i k12 = _mm256_set1_epi8(static_cast<char>(k[5]));
    const __m256i k20 = _mm256_set1_epi8(static_cast<char>(k[6]));
    const __m256i k21 = _mm256_set1_epi8(static_cast<char>(k[7]));
    const __m256i k22 = _mm256_set1_epi8(static_cast<char>(k[8]));
    for (size_t i = off; i < len; i += 32) {
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(piv0 + i));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(piv1 + i));
        const __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(piv2 + i));
        const __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(piv3 + i));

        // P0 = A0 * K0
        const __m256i p0_0 = _mm256_gf2p8mul_epi8(a0, k00);
        const __m256i p0_1 = _mm256_gf2p8mul_epi8(a1, k01);
        const __m256i p0_2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), k02);
        const __m256i P0_lo = _mm256_xor_si256(p0_0, p0_1);
        const __m256i P0_hi = _mm256_xor_si256(p0_0, p0_2);

        // P1 = A1 * K1
        const __m256i p1_0 = _mm256_gf2p8mul_epi8(a2, k10);
        const __m256i p1_1 = _mm256_gf2p8mul_epi8(a3, k11);
        const __m256i p1_2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a2, a3), k12);
        const __m256i P1_lo = _mm256_xor_si256(p1_0, p1_1);
        const __m256i P1_hi = _mm256_xor_si256(p1_0, p1_2);

        // Store dst0, dst1 early to relieve register pressure
        const __m256i d0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst0 + i));
        const __m256i d1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst0 + i),
                           _mm256_xor_si256(d0, _mm256_xor_si256(P0_lo, P1_lo)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst1 + i),
                           _mm256_xor_si256(d1, _mm256_xor_si256(P0_hi, P1_hi)));

        // P2 = (A0 ^ A1) * K2
        const __m256i s0 = _mm256_xor_si256(a0, a2);
        const __m256i s1 = _mm256_xor_si256(a1, a3);
        const __m256i p2_0 = _mm256_gf2p8mul_epi8(s0, k20);
        const __m256i p2_1 = _mm256_gf2p8mul_epi8(s1, k21);
        const __m256i p2_2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(s0, s1), k22);
        const __m256i P2_lo = _mm256_xor_si256(p2_0, p2_1);
        const __m256i P2_hi = _mm256_xor_si256(p2_0, p2_2);

        const __m256i d2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst2 + i));
        const __m256i d3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst3 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i),
                           _mm256_xor_si256(d2, _mm256_xor_si256(P0_lo, P2_lo)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst3 + i),
                           _mm256_xor_si256(d3, _mm256_xor_si256(P0_hi, P2_hi)));
    }
    (void)mul_gf8_vec;
}

}  // namespace exp1_simd
