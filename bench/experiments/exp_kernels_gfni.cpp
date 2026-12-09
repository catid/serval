// AVX2+GFNI (vgf2p8mulb) kernel backend: compiled with -mavx2 -mgfni -mvpclmulqdq (NO AVX-512)

#if defined(__AVX512F__)
#error "exp_kernels_gfni.cpp must NOT be compiled with AVX-512!"
#endif

#include "exp_kernels_common.hpp"

namespace exp_kernels {
namespace {

struct GfniOps {
    struct Prep8 {
        __m256i vc;
    };

    static inline Prep8 prep8(uint8_t c) noexcept {
        return Prep8{_mm256_set1_epi8(static_cast<char>(c))};
    }

    static inline __m256i mul8_prep(__m256i v, const Prep8& p) noexcept {
        return _mm256_gf2p8mul_epi8(v, p.vc);
    }

    static inline __m256i mul8(__m256i v, uint8_t c) noexcept {
        if (c == 0) return _mm256_setzero_si256();
        if (c == 1) return v;
        return _mm256_gf2p8mul_epi8(v, _mm256_set1_epi8(static_cast<char>(c)));
    }
};

using Impl = exp_kernels_detail::SimdKernels<GfniOps>;
const KernelTable kGfniTable = Impl::make_table(Isa::Avx2Gfni, "AVX2+GFNI");

}  // namespace

const KernelTable& get_gfni() noexcept { return kGfniTable; }

}  // namespace exp_kernels
