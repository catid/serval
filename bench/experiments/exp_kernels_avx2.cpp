// Pure AVX2 (vpshufb) kernel backend: compiled with -mavx2 -mssse3 -mpclmul (NO GFNI, NO AVX-512)

#if defined(__GFNI__) || defined(__AVX512F__)
#error "exp_kernels_avx2.cpp must NOT be compiled with GFNI or AVX-512!"
#endif

#include "exp_kernels_common.hpp"

namespace exp_kernels {
namespace {

struct NibbleTables {
    alignas(32) uint8_t lo[256][16]{};
    alignas(32) uint8_t hi[256][16]{};

    constexpr NibbleTables() noexcept {
        for (int c = 0; c < 256; ++c) {
            for (int x = 0; x < 16; ++x) {
                lo[c][x] = exp_tower::gf8_mul(static_cast<uint8_t>(c), static_cast<uint8_t>(x));
                hi[c][x] = exp_tower::gf8_mul(static_cast<uint8_t>(c), static_cast<uint8_t>(x << 4));
            }
        }
    }
};

constexpr NibbleTables kNibTables{};

struct Avx2Ops {
    struct Prep8 {
        __m256i tlo;
        __m256i thi;
    };

    static inline Prep8 prep8(uint8_t c) noexcept {
        const uint8_t* plo = kNibTables.lo[c];
        const uint8_t* phi = kNibTables.hi[c];
        asm volatile("" : "+r"(plo), "+r"(phi));
        return Prep8{
            _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i*>(plo)),
            _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i*>(phi)),
        };
    }

    static inline __m256i mul8_prep(__m256i v, const Prep8& p) noexcept {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i lo = _mm256_and_si256(v, mask_0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        return _mm256_xor_si256(_mm256_shuffle_epi8(p.tlo, lo),
                                _mm256_shuffle_epi8(p.thi, hi));
    }

    static inline __m256i mul8(__m256i v, uint8_t c) noexcept {
        if (c == 0) return _mm256_setzero_si256();
        if (c == 1) return v;
        return mul8_prep(v, prep8(c));
    }
};

using Impl = exp_kernels_detail::SimdKernels<Avx2Ops>;
const KernelTable kAvx2Table = Impl::make_table(Isa::Avx2, "AVX2(vpshufb)");

}  // namespace

const KernelTable& get_avx2() noexcept { return kAvx2Table; }

}  // namespace exp_kernels
