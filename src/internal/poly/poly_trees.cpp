// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA novel-basis polynomial arithmetic, binary subproduct
// trees, O(k log^2 k) multipoint evaluation & derivative, and Regime C
// frequency-cached payload subproduct merge over GF(2^8), GF(2^16), GF(2^32).

#if defined(__AVX__) || defined(__AVX2__) || defined(__GFNI__) || defined(__AVX512F__)
# error "src/internal/poly/poly_trees.cpp must be compiled at strict baseline ISA"
#endif

#include "poly/poly_trees.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cheetah::poly {

namespace {

constexpr size_t kSatMaxWsBytes =
    std::numeric_limits<size_t>::max() & ~(kWorkspaceAlignment - 1u);

[[nodiscard]] constexpr size_t next_pow2_size(size_t v) noexcept {
    if (v <= 1u) {
        return 1u;
    }
    constexpr size_t kMaxPow2 = size_t{1u} << (sizeof(size_t) * 8u - 1u);
    if (v > kMaxPow2) {
        return 0u;
    }
    return std::bit_ceil(v);
}

[[nodiscard]] constexpr size_t sat_add(size_t a, size_t b) noexcept {
    return (a > kSatMaxWsBytes - b) ? kSatMaxWsBytes : (a + b);
}

[[nodiscard]] constexpr size_t sat_mul(size_t a, size_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return (a > kSatMaxWsBytes / b) ? kSatMaxWsBytes : (a * b);
}

[[nodiscard]] constexpr size_t sat_align_up_ws(size_t v) noexcept {
    if (v >= kSatMaxWsBytes) {
        return kSatMaxWsBytes;
    }
    const size_t r = align_up(v, kWorkspaceAlignment);
    return (r == 0u) ? kSatMaxWsBytes : r;
}

// ============================================================================
// Unified Field Traits across GF(2^8), GF(2^16), GF(2^32)
// ============================================================================

template <typename T>
struct FieldTraits;

template <>
struct FieldTraits<uint8_t> {
    static constexpr Tier kTier = Tier::Tier8;
    static constexpr uint32_t kMaxDim = 8u;
    static constexpr uint32_t kMaxFftSize = 256u;

    static inline uint8_t mul(uint8_t a, uint8_t b) noexcept { return gf8_mul(a, b); }
    static inline uint8_t sqr(uint8_t a) noexcept { return gf8_square(a); }
    static inline uint8_t inv(uint8_t a) noexcept { return gf8_inv(a); }
    static inline uint8_t eval_s(uint32_t j, uint8_t x) noexcept { return eval_s_gf8(j, x); }
    static inline uint8_t omega(uint32_t idx) noexcept { return omega8(static_cast<uint8_t>(idx)); }
};

template <>
struct FieldTraits<uint16_t> {
    static constexpr Tier kTier = Tier::Tier16;
    static constexpr uint32_t kMaxDim = 16u;
    static constexpr uint32_t kMaxFftSize = 65536u;

    static inline uint16_t mul(uint16_t a, uint16_t b) noexcept { return gf16_mul_log(a, b); }
    static inline uint16_t sqr(uint16_t a) noexcept { return gf16_square(a); }
    static inline uint16_t inv(uint16_t a) noexcept { return gf16_inv_log(a); }
    static inline uint16_t eval_s(uint32_t j, uint16_t x) noexcept { return eval_s_gf16(j, x); }
    static inline uint16_t omega(uint32_t idx) noexcept { return omega16(static_cast<uint16_t>(idx)); }
};

template <>
struct FieldTraits<uint32_t> {
    static constexpr Tier kTier = Tier::Tier32;
    static constexpr uint32_t kMaxDim = 24u;
    static constexpr uint32_t kMaxFftSize = uint32_t{1u} << 24u;

    static inline uint32_t mul(uint32_t a, uint32_t b) noexcept { return gf32_mul(a, b); }
    static inline uint32_t sqr(uint32_t a) noexcept { return gf32_square(a); }
    static inline uint32_t inv(uint32_t a) noexcept { return gf32_inv(a); }
    static inline uint32_t eval_s(uint32_t j, uint32_t x) noexcept { return eval_s_gf32(j, x); }
    static inline uint32_t omega(uint32_t idx) noexcept { return omega32(idx); }
};

// ============================================================================
// 1. Scalar LCH-FFT / IFFT, Formal Derivative, Single-Point Eval & Basis Switch
// ============================================================================

template <typename T>
void lch_fft_scalar_t(T* buf, uint32_t size, T shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > FieldTraits<T>::kMaxFftSize) {
        return;
    }
    const uint32_t q = floor_log2(size);
    if (q == 0u || q > FieldTraits<T>::kMaxDim) {
        return;
    }
    for (uint32_t rem = q; rem > 0u; --rem) {
        const uint32_t st = rem - 1u;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        T tw = FieldTraits<T>::eval_s(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<T>(tw ^ static_cast<T>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            T* px = buf + static_cast<size_t>(g) * step;
            T* py = px + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    py[i] = static_cast<T>(py[i] ^ px[i]);
                }
            } else if (tw == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const T ox = px[i];
                    px[i] = static_cast<T>(ox ^ py[i]);
                    py[i] = ox;
                }
            } else {
                for (uint32_t i = 0u; i < half; ++i) {
                    const T yv = py[i];
                    const T nx = static_cast<T>(px[i] ^ FieldTraits<T>::mul(yv, tw));
                    px[i] = nx;
                    py[i] = static_cast<T>(nx ^ yv);
                }
            }
        }
    }
}

template <typename T>
void lch_ifft_scalar_t(T* buf, uint32_t size, T shift) noexcept {
    if (!buf || size <= 1u || !is_pow2(size) || size > FieldTraits<T>::kMaxFftSize) {
        return;
    }
    const uint32_t q = floor_log2(size);
    if (q == 0u || q > FieldTraits<T>::kMaxDim) {
        return;
    }
    for (uint32_t st = 0u; st < q; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        T tw = FieldTraits<T>::eval_s(st, shift);
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<T>(tw ^ static_cast<T>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            T* px = buf + static_cast<size_t>(g) * step;
            T* py = px + half;
            if (tw == 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    py[i] = static_cast<T>(py[i] ^ px[i]);
                }
            } else if (tw == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const T ox = px[i];
                    const T oy = py[i];
                    px[i] = oy;
                    py[i] = static_cast<T>(ox ^ oy);
                }
            } else {
                for (uint32_t i = 0u; i < half; ++i) {
                    const T ny = static_cast<T>(px[i] ^ py[i]);
                    py[i] = ny;
                    px[i] = static_cast<T>(px[i] ^ FieldTraits<T>::mul(ny, tw));
                }
            }
        }
    }
}

template <typename T>
void deriv_novel_scalar_t(T* poly, size_t len) noexcept {
    if (!poly || len == 0u) {
        return;
    }
    if (len == 1u) {
        poly[0] = 0u;
        return;
    }
    const size_t max_bit = std::bit_floor(len - 1u);
    for (size_t h = 0u; h < len; ++h) {
        T acc = 0u;
        for (size_t bit = 1u; bit != 0u && bit <= max_bit; bit <<= 1u) {
            if ((h & bit) == 0u) {
                const size_t idx = h | bit;
                if (idx < len) {
                    acc = static_cast<T>(acc ^ poly[idx]);
                }
            }
        }
        poly[h] = acc;
    }
}

template <typename T>
T eval_novel_single_t(const T* poly, size_t len, T x) noexcept {
    if (!poly || len == 0u) {
        return 0u;
    }
    if (len == 1u) {
        return poly[0];
    }
    constexpr uint32_t kSizeBits = static_cast<uint32_t>(sizeof(size_t) * 8u);
    T sx[kSizeBits]{};
    T cur = x;
    uint32_t max_bits = 0u;
    for (size_t tmp = len; tmp > 0u; tmp >>= 1u) {
        ++max_bits;
    }
    for (uint32_t j = 0u; j < max_bits && j < kSizeBits; ++j) {
        sx[j] = cur;
        cur = static_cast<T>(FieldTraits<T>::sqr(cur) ^ cur);
    }

    T stack[kSizeBits]{};
    for (size_t k = 0u; k < len; ++k) {
        T v = poly[k];
        uint32_t b = 0u;
        size_t m = k;
        while ((m & 1u) != 0u) {
            v = static_cast<T>(stack[b] ^ FieldTraits<T>::mul(sx[b], v));
            m >>= 1u;
            ++b;
        }
        stack[b] = v;
    }

    // Fold remaining active dyadic chunks corresponding to the set bits of `len`,
    // from lowest set bit to highest set bit.
    size_t rem = len;
    uint32_t first_b = static_cast<uint32_t>(std::countr_zero(rem));
    T acc = stack[first_b];
    rem &= (rem - 1u);
    while (rem != 0u) {
        const uint32_t b = static_cast<uint32_t>(std::countr_zero(rem));
        acc = static_cast<T>(stack[b] ^ FieldTraits<T>::mul(sx[b], acc));
        rem &= (rem - 1u);
    }
    return acc;
}

// Pure-XOR in-place novel <-> monomial conversion via Lucas's theorem:
//   s_j(x) = x^{2^j} ^ XOR_{r < j : (r & j) == r} x^{2^r}.
template <typename T>
void novel_to_monomial_t(T* c, size_t n) noexcept {
    if (!c || n <= 2u || !is_pow2_size(n)) {
        return;
    }
    const uint32_t q = static_cast<uint32_t>(std::countr_zero(n));
    if (q > 32u) {
        return;
    }
    for (uint32_t j = 1u; j < q; ++j) {
        const size_t H = size_t{1u} << j;
        const size_t step = H << 1u;
        size_t shifts[32];
        uint32_t cnt = 0u;
        for (uint32_t r = 0u; r < j; ++r) {
            if ((r & j) == r) {
                shifts[cnt++] = size_t{1u} << r;
            }
        }
        for (size_t base = 0u; base < n; base += step) {
            T* blk = c + base;
            for (size_t i = 0u; i < H; ++i) {
                const T val = blk[H + i];
                if (val == 0u) {
                    continue;
                }
                for (uint32_t m = 0u; m < cnt; ++m) {
                    blk[i + shifts[m]] = static_cast<T>(blk[i + shifts[m]] ^ val);
                }
            }
        }
    }
}

template <typename T>
void monomial_to_novel_t(T* c, size_t n) noexcept {
    if (!c || n <= 2u || !is_pow2_size(n)) {
        return;
    }
    const uint32_t q = static_cast<uint32_t>(std::countr_zero(n));
    if (q > 32u) {
        return;
    }
    for (uint32_t j = q; j-- > 1u;) {
        const size_t H = size_t{1u} << j;
        const size_t step = H << 1u;
        size_t shifts[32];
        uint32_t cnt = 0u;
        for (uint32_t r = 0u; r < j; ++r) {
            if ((r & j) == r) {
                shifts[cnt++] = size_t{1u} << r;
            }
        }
        for (size_t base = 0u; base < n; base += step) {
            T* blk = c + base;
            for (size_t i = H; i-- > 0u;) {
                const T coeff = blk[H + i];
                if (coeff == 0u) {
                    continue;
                }
                for (uint32_t m = 0u; m < cnt; ++m) {
                    blk[i + shifts[m]] = static_cast<T>(blk[i + shifts[m]] ^ coeff);
                }
            }
        }
    }
}

template <typename T>
void fold_poly_to_coset_t(const T* poly,
                          size_t len,
                          uint32_t coset_log_n,
                          T shift,
                          T* out_coset) noexcept {
    if (!out_coset || coset_log_n > FieldTraits<T>::kMaxDim || (len > 0u && !poly)) {
        return;
    }
    const size_t N = size_t{1u} << coset_log_n;
    const size_t copy0 = (len < N) ? len : N;
    if (copy0 > 0u) {
        if (out_coset != poly) {
            std::memmove(out_coset, poly, copy0 * sizeof(T));
        }
    }
    if (copy0 < N) {
        std::memset(out_coset + copy0, 0, (N - copy0) * sizeof(T));
    }
    if (len <= N) {
        return;
    }

    // Fast common case: len == N + 1 (monic degree-N polynomial).
    if (len == N + 1u) {
        const T c_top = poly[N];
        if (c_top != 0u) {
            const T s_val = FieldTraits<T>::eval_s(coset_log_n, shift);
            out_coset[0] = static_cast<T>(out_coset[0] ^ FieldTraits<T>::mul(c_top, s_val));
        }
        return;
    }

    // General case: fold every chunk m >= 1 scaled by X_bar_{m * N}(shift)
    // = prod_{j : (m >> j) & 1} s_{coset_log_n + j}(shift).
    constexpr uint32_t kSizeBits = static_cast<uint32_t>(sizeof(size_t) * 8u);
    const size_t num_chunks = ((len - 1u) / N) + 1u;
    T s_hi[kSizeBits]{};
    uint32_t hi_bits = 0u;
    for (size_t tmp = num_chunks; tmp > 0u; tmp >>= 1u) {
        ++hi_bits;
    }
    for (uint32_t j = 0u; j < hi_bits && j < kSizeBits && (coset_log_n + j) < 32u; ++j) {
        s_hi[j] = FieldTraits<T>::eval_s(coset_log_n + j, shift);
    }

    for (size_t m = 1u; m < num_chunks; ++m) {
        T scale = 1u;
        size_t bits = m;
        while (bits != 0u) {
            const uint32_t j = static_cast<uint32_t>(std::countr_zero(bits));
            scale = FieldTraits<T>::mul(scale, s_hi[j]);
            bits &= (bits - 1u);
        }
        if (scale == 0u) {
            continue;
        }
        const size_t base = m * N;
        const size_t rem = len - base;
        const size_t chunk_len = (rem < N) ? rem : N;
        for (size_t r = 0u; r < chunk_len; ++r) {
            const T v = poly[base + r];
            if (v != 0u) {
                out_coset[r] = static_cast<T>(out_coset[r] ^ FieldTraits<T>::mul(v, scale));
            }
        }
    }
}

// ============================================================================
// 2. Monomial & Novel-Basis Multiplication + Exact O(n log n) Remainder
// ============================================================================

template <typename T>
bool poly_mul_monomial_t(const T* a,
                         size_t len_a,
                         const T* b,
                         size_t len_b,
                         T* out,
                         size_t out_len,
                         Workspace& ws) noexcept {
    if (out_len == 0u) {
        return true;
    }
    if (!out || (len_a > 0u && !a) || (len_b > 0u && !b)) {
        return false;
    }
    if (len_a == 0u || len_b == 0u) {
        std::memset(out, 0, out_len * sizeof(T));
        return true;
    }

    const size_t eff_a = (len_a < out_len) ? len_a : out_len;
    const size_t eff_b = (len_b < out_len) ? len_b : out_len;
    if (eff_a > std::numeric_limits<size_t>::max() - (eff_b - 1u)) {
        return false;
    }
    const size_t full_len = eff_a + eff_b - 1u;
    const size_t fft_size = next_pow2_size(full_len);

    if (eff_a <= 32u || eff_b <= 32u || fft_size == 0u || fft_size > FieldTraits<T>::kMaxFftSize) {
        std::memset(out, 0, out_len * sizeof(T));
        for (size_t i = 0u; i < eff_a; ++i) {
            const T ai = a[i];
            if (ai == 0u) {
                continue;
            }
            const size_t j_max = (eff_b < out_len - i) ? eff_b : (out_len - i);
            for (size_t j = 0u; j < j_max; ++j) {
                if (b[j] != 0u) {
                    out[i + j] = static_cast<T>(out[i + j] ^ FieldTraits<T>::mul(ai, b[j]));
                }
            }
        }
        return true;
    }

    Workspace::Scope scope(ws);
    T* buf_a = ws.alloc<T>(fft_size);
    T* buf_b = ws.alloc<T>(fft_size);
    if (!buf_a || !buf_b) {
        return false;
    }
    std::memcpy(buf_a, a, eff_a * sizeof(T));
    if (eff_a < fft_size) {
        std::memset(buf_a + eff_a, 0, (fft_size - eff_a) * sizeof(T));
    }
    std::memcpy(buf_b, b, eff_b * sizeof(T));
    if (eff_b < fft_size) {
        std::memset(buf_b + eff_b, 0, (fft_size - eff_b) * sizeof(T));
    }

    monomial_to_novel_t(buf_a, fft_size);
    monomial_to_novel_t(buf_b, fft_size);
    lch_fft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
    lch_fft_scalar_t(buf_b, static_cast<uint32_t>(fft_size), T{0});
    for (size_t i = 0u; i < fft_size; ++i) {
        buf_a[i] = FieldTraits<T>::mul(buf_a[i], buf_b[i]);
    }
    lch_ifft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
    novel_to_monomial_t(buf_a, fft_size);

    const size_t copy_n = (out_len < fft_size) ? out_len : fft_size;
    std::memcpy(out, buf_a, copy_n * sizeof(T));
    if (copy_n < out_len) {
        std::memset(out + copy_n, 0, (out_len - copy_n) * sizeof(T));
    }
    return true;
}

template <typename T>
bool poly_mul_novel_t(const T* a,
                      size_t len_a,
                      const T* b,
                      size_t len_b,
                      T* out,
                      Workspace& ws) noexcept {
    if (len_a == 0u || len_b == 0u || !a || !b || !out) {
        return false;
    }
    if (len_a > std::numeric_limits<size_t>::max() - (len_b - 1u)) {
        return false;
    }
    const size_t out_len = len_a + len_b - 1u;
    const size_t fft_size = next_pow2_size(out_len);

    if (fft_size != 0u && fft_size <= FieldTraits<T>::kMaxFftSize) {
        Workspace::Scope scope(ws);
        T* buf_a = ws.alloc<T>(fft_size);
        T* buf_b = ws.alloc<T>(fft_size);
        if (!buf_a || !buf_b) {
            return false;
        }
        std::memcpy(buf_a, a, len_a * sizeof(T));
        if (len_a < fft_size) {
            std::memset(buf_a + len_a, 0, (fft_size - len_a) * sizeof(T));
        }
        std::memcpy(buf_b, b, len_b * sizeof(T));
        if (len_b < fft_size) {
            std::memset(buf_b + len_b, 0, (fft_size - len_b) * sizeof(T));
        }
        lch_fft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
        lch_fft_scalar_t(buf_b, static_cast<uint32_t>(fft_size), T{0});
        for (size_t i = 0u; i < fft_size; ++i) {
            buf_a[i] = FieldTraits<T>::mul(buf_a[i], buf_b[i]);
        }
        lch_ifft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
        std::memcpy(out, buf_a, out_len * sizeof(T));
        return true;
    }

    // Fallback when out_len > FieldTraits<T>::kMaxFftSize (e.g. deg > 255 in GF(2^8)):
    // convert to monomial, schoolbook multiply, convert back.
    const size_t pa = next_pow2_size(len_a);
    const size_t pb = next_pow2_size(len_b);
    const size_t pc = fft_size;
    if (pa == 0u || pb == 0u || pc == 0u ||
        std::countr_zero(pa) > 32 || std::countr_zero(pb) > 32 || std::countr_zero(pc) > 32) {
        return false;
    }
    Workspace::Scope scope(ws);
    T* ma = ws.alloc<T>(pa);
    T* mb = ws.alloc<T>(pb);
    T* mc = ws.alloc<T>(pc);
    if (!ma || !mb || !mc) {
        return false;
    }
    std::memcpy(ma, a, len_a * sizeof(T));
    if (len_a < pa) std::memset(ma + len_a, 0, (pa - len_a) * sizeof(T));
    std::memcpy(mb, b, len_b * sizeof(T));
    if (len_b < pb) std::memset(mb + len_b, 0, (pb - len_b) * sizeof(T));
    novel_to_monomial_t(ma, pa);
    novel_to_monomial_t(mb, pb);
    if (!poly_mul_monomial_t(ma, len_a, mb, len_b, mc, out_len, ws)) {
        return false;
    }
    if (out_len < pc) std::memset(mc + out_len, 0, (pc - out_len) * sizeof(T));
    monomial_to_novel_t(mc, pc);
    std::memcpy(out, mc, out_len * sizeof(T));
    return true;
}

template <typename T>
bool poly_mul_monic_novel_t(const T* a,
                            size_t deg_a,
                            const T* b,
                            size_t deg_b,
                            T* out,
                            Workspace& ws) noexcept {
    if (!a || !b || !out) {
        return false;
    }
    if (deg_a == std::numeric_limits<size_t>::max() ||
        deg_b == std::numeric_limits<size_t>::max() ||
        deg_a > std::numeric_limits<size_t>::max() - deg_b) {
        return false;
    }
    if (deg_a == 0u) {
        if (out != b) {
            std::memmove(out, b, (deg_b + 1u) * sizeof(T));
        }
        return true;
    }
    if (deg_b == 0u) {
        if (out != a) {
            std::memmove(out, a, (deg_a + 1u) * sizeof(T));
        }
        return true;
    }
    const size_t deg_c = deg_a + deg_b;
    const size_t fft_size = next_pow2_size(deg_c);

    // Both deg_a < fft_size and deg_b < fft_size strictly (since deg_a, deg_b >= 1).
    // If deg_c == fft_size, X_bar_{fft_size} = s_q(x) vanishes on V_q, so size-fft_size
    // FFT recovers C[0..fft_size-1] exactly and C[fft_size] = 1!
    if (fft_size != 0u && fft_size <= FieldTraits<T>::kMaxFftSize) {
        Workspace::Scope scope(ws);
        T* buf_a = ws.alloc<T>(fft_size);
        T* buf_b = ws.alloc<T>(fft_size);
        if (!buf_a || !buf_b) {
            return false;
        }
        std::memcpy(buf_a, a, (deg_a + 1u) * sizeof(T));
        if (deg_a + 1u < fft_size) {
            std::memset(buf_a + deg_a + 1u, 0, (fft_size - (deg_a + 1u)) * sizeof(T));
        }
        std::memcpy(buf_b, b, (deg_b + 1u) * sizeof(T));
        if (deg_b + 1u < fft_size) {
            std::memset(buf_b + deg_b + 1u, 0, (fft_size - (deg_b + 1u)) * sizeof(T));
        }
        lch_fft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
        lch_fft_scalar_t(buf_b, static_cast<uint32_t>(fft_size), T{0});
        for (size_t i = 0u; i < fft_size; ++i) {
            buf_a[i] = FieldTraits<T>::mul(buf_a[i], buf_b[i]);
        }
        lch_ifft_scalar_t(buf_a, static_cast<uint32_t>(fft_size), T{0});
        if (deg_c < fft_size) {
            std::memcpy(out, buf_a, (deg_c + 1u) * sizeof(T));
        } else {
            std::memcpy(out, buf_a, fft_size * sizeof(T));
            out[fft_size] = T{1};
        }
        return true;
    }

    return poly_mul_novel_t(a, deg_a + 1u, b, deg_b + 1u, out, ws);
}

// Characteristic-2 Newton reciprocal: computes G = M_rev^{-1} mod x^k where M_rev[0] == 1.
// Uses G_{2r} = G_r^2 * M_rev mod x^{2r} (1 polynomial multiply per doubling!).
template <typename T>
bool poly_inv_series_char2_t(const T* m_rev,
                             size_t m_rev_len,
                             size_t k,
                             T* g_out,
                             Workspace& ws) noexcept {
    if (k == 0u) {
        return true;
    }
    g_out[0] = T{1};
    if (k == 1u) {
        return true;
    }
    Workspace::Scope scope(ws);
    T* g_sq = ws.alloc<T>(k);
    if (!g_sq) {
        return false;
    }

    size_t cur = 1u;
    while (cur < k) {
        const size_t nxt = (cur * 2u < k) ? (cur * 2u) : k;
        // Over GF(2^b), G(x)^2 = sum_i g_i^2 * x^{2i} (zero cross terms).
        std::memset(g_sq, 0, nxt * sizeof(T));
        for (size_t i = 0u; i < cur && (2u * i) < nxt; ++i) {
            g_sq[2u * i] = FieldTraits<T>::sqr(g_out[i]);
        }
        const size_t m_use = (m_rev_len < nxt) ? m_rev_len : nxt;
        if (!poly_mul_monomial_t(g_sq, nxt, m_rev, m_use, g_out, nxt, ws)) {
            return false;
        }
        cur = nxt;
    }
    return true;
}

template <typename T>
bool poly_rem_novel_t(const T* a,
                      size_t len_a,
                      const T* m,
                      size_t deg_m,
                      T* rem_out,
                      Workspace& ws) noexcept {
    if (!m || deg_m == std::numeric_limits<size_t>::max() || m[deg_m] != T{1}) {
        return false;
    }
    if (deg_m == 0u) {
        return true;
    }
    if (!rem_out || (len_a > 0u && !a)) {
        return false;
    }
    while (len_a > 0u && a[len_a - 1u] == 0u) {
        --len_a;
    }
    if (len_a == 0u) {
        std::memset(rem_out, 0, deg_m * sizeof(T));
        return true;
    }
    if (len_a <= deg_m) {
        if (rem_out != a) {
            std::memmove(rem_out, a, len_a * sizeof(T));
        }
        if (len_a < deg_m) {
            std::memset(rem_out + len_a, 0, (deg_m - len_a) * sizeof(T));
        }
        return true;
    }
    if (deg_m == 1u) {
        rem_out[0] = eval_novel_single_t(a, len_a, m[0]);
        return true;
    }

    const size_t pa = next_pow2_size(len_a);
    const size_t pm = next_pow2_size(deg_m + 1u);
    const size_t pr = next_pow2_size(deg_m);
    if (pa == 0u || pm == 0u || pr == 0u ||
        std::countr_zero(pa) > 32 || std::countr_zero(pm) > 32 || std::countr_zero(pr) > 32) {
        return false;
    }

    Workspace::Scope scope(ws);

    T* a_mon = ws.alloc<T>(pa);
    T* m_mon = ws.alloc<T>(pm);
    if (!a_mon || !m_mon) {
        return false;
    }
    std::memcpy(a_mon, a, len_a * sizeof(T));
    if (len_a < pa) std::memset(a_mon + len_a, 0, (pa - len_a) * sizeof(T));
    std::memcpy(m_mon, m, (deg_m + 1u) * sizeof(T));
    if (deg_m + 1u < pm) std::memset(m_mon + deg_m + 1u, 0, (pm - (deg_m + 1u)) * sizeof(T));

    novel_to_monomial_t(a_mon, pa);
    novel_to_monomial_t(m_mon, pm);

    const size_t q_len = len_a - deg_m;
    if (deg_m <= 32u || q_len <= 32u) {
        // Exact schoolbook synthetic division in monomial basis (m_mon[deg_m] == 1).
        for (size_t i = len_a; i-- > deg_m;) {
            const T coeff = a_mon[i];
            if (coeff == 0u) {
                continue;
            }
            const size_t shift = i - deg_m;
            for (size_t j = 0u; j < deg_m; ++j) {
                if (m_mon[j] != 0u) {
                    a_mon[shift + j] = static_cast<T>(
                        a_mon[shift + j] ^ FieldTraits<T>::mul(coeff, m_mon[j]));
                }
            }
            a_mon[i] = 0u;
        }
        if (deg_m < pr) {
            std::memset(a_mon + deg_m, 0, (pr - deg_m) * sizeof(T));
        }
        monomial_to_novel_t(a_mon, pr);
        std::memcpy(rem_out, a_mon, deg_m * sizeof(T));
        return true;
    }

    // O(n log n) Newton division in monomial basis.
    T* m_rev = ws.alloc<T>(q_len);
    T* inv_m = ws.alloc<T>(q_len);
    T* a_rev = ws.alloc<T>(q_len);
    T* q_rev = ws.alloc<T>(q_len);
    T* q_mon = ws.alloc<T>(q_len);
    T* qm_lo = ws.alloc<T>(pr);
    if (!m_rev || !inv_m || !a_rev || !q_rev || !q_mon || !qm_lo) {
        return false;
    }

    const size_t m_rev_copy = (q_len < deg_m + 1u) ? q_len : (deg_m + 1u);
    for (size_t i = 0u; i < m_rev_copy; ++i) {
        m_rev[i] = m_mon[deg_m - i];
    }
    if (m_rev_copy < q_len) {
        std::memset(m_rev + m_rev_copy, 0, (q_len - m_rev_copy) * sizeof(T));
    }
    for (size_t i = 0u; i < q_len; ++i) {
        a_rev[i] = a_mon[len_a - 1u - i];
    }

    if (!poly_inv_series_char2_t(m_rev, m_rev_copy, q_len, inv_m, ws)) {
        return false;
    }
    if (!poly_mul_monomial_t(a_rev, q_len, inv_m, q_len, q_rev, q_len, ws)) {
        return false;
    }
    for (size_t i = 0u; i < q_len; ++i) {
        q_mon[i] = q_rev[q_len - 1u - i];
    }

    // Remainder depends only on low `deg_m` terms of Q(x) * M(x).
    const size_t q_use = (q_len < deg_m) ? q_len : deg_m;
    if (!poly_mul_monomial_t(q_mon, q_use, m_mon, deg_m, qm_lo, deg_m, ws)) {
        return false;
    }
    for (size_t i = 0u; i < deg_m; ++i) {
        qm_lo[i] = static_cast<T>(a_mon[i] ^ qm_lo[i]);
    }
    if (deg_m < pr) {
        std::memset(qm_lo + deg_m, 0, (pr - deg_m) * sizeof(T));
    }
    monomial_to_novel_t(qm_lo, pr);
    std::memcpy(rem_out, qm_lo, deg_m * sizeof(T));
    return true;
}

// ============================================================================
// 3. Binary Subproduct Tree Construction & Multipoint / Derivative Evaluation
// ============================================================================

constexpr uint32_t kDefaultTreeLeafMax = 16u;

// Build monic novel-basis poly for small leaf [lo, hi) (count <= 16) in O(count^2)
// via monomial accumulation + pure-XOR monomial_to_novel (zero heap/FFT overhead).
template <typename T>
void build_small_monic_novel_t(const T* roots, uint32_t count, T* out) noexcept {
    if (count == 0u) {
        out[0] = T{1};
        return;
    }
    if (count == 1u) {
        out[0] = roots[0];
        out[1] = T{1};
        return;
    }
    if (count == 2u) {
        const T r0 = roots[0];
        const T r1 = roots[1];
        out[0] = FieldTraits<T>::mul(r0, r1);
        out[1] = static_cast<T>(r0 ^ r1 ^ T{1});
        out[2] = T{1};
        return;
    }
    T mon[32]{};
    mon[0] = T{1};
    for (uint32_t i = 0u; i < count; ++i) {
        const T r = roots[i];
        mon[i + 1u] = T{1};
        for (uint32_t j = i; j > 0u; --j) {
            mon[j] = static_cast<T>(mon[j - 1u] ^ FieldTraits<T>::mul(mon[j], r));
        }
        mon[0] = FieldTraits<T>::mul(mon[0], r);
    }
    const size_t p2 = static_cast<size_t>(next_pow2(count + 1u));
    monomial_to_novel_t(mon, p2);
    std::memcpy(out, mon, static_cast<size_t>(count + 1u) * sizeof(T));
}

void plan_tree_layout_rec(uint32_t lo,
                          uint32_t hi,
                          uint32_t max_leaf,
                          uint32_t& next_node,
                          size_t& next_poly_off,
                          uint32_t* node_begin,
                          uint32_t* node_end,
                          uint32_t* left_child,
                          uint32_t* right_child,
                          size_t* poly_offset) noexcept {
    const uint32_t u = next_node++;
    const uint32_t count = hi - lo;
    node_begin[u] = lo;
    node_end[u] = hi;
    poly_offset[u] = next_poly_off;
    next_poly_off += static_cast<size_t>(count) + 1u;

    if (count <= max_leaf) {
        left_child[u] = SubproductTree<uint32_t>::kNoChild;
        right_child[u] = SubproductTree<uint32_t>::kNoChild;
        return;
    }
    const uint32_t mid = lo + (count >> 1u);
    left_child[u] = next_node;
    plan_tree_layout_rec(lo, mid, max_leaf, next_node, next_poly_off,
                         node_begin, node_end, left_child, right_child, poly_offset);
    right_child[u] = next_node;
    plan_tree_layout_rec(mid, hi, max_leaf, next_node, next_poly_off,
                         node_begin, node_end, left_child, right_child, poly_offset);
}

void count_tree_layout_rec(uint32_t lo,
                           uint32_t hi,
                           uint32_t max_leaf,
                           uint32_t& num_nodes,
                           size_t& total_poly_elems) noexcept {
    const uint32_t count = hi - lo;
    ++num_nodes;
    total_poly_elems += static_cast<size_t>(count) + 1u;
    if (count <= max_leaf) {
        return;
    }
    const uint32_t mid = lo + (count >> 1u);
    count_tree_layout_rec(lo, mid, max_leaf, num_nodes, total_poly_elems);
    count_tree_layout_rec(mid, hi, max_leaf, num_nodes, total_poly_elems);
}

template <typename T>
bool fill_tree_polys_rec(uint32_t u, SubproductTree<T>& tree, Workspace& ws) noexcept {
    const uint32_t lo = tree.node_begin[u];
    const uint32_t hi = tree.node_end[u];
    const uint32_t count = hi - lo;
    T* dst = tree.poly_pool + tree.poly_offset[u];

    if (tree.left_child[u] == SubproductTree<T>::kNoChild) {
        build_small_monic_novel_t(tree.roots + lo, count, dst);
        return true;
    }

    const uint32_t lc = tree.left_child[u];
    const uint32_t rc = tree.right_child[u];
    if (!fill_tree_polys_rec(lc, tree, ws) || !fill_tree_polys_rec(rc, tree, ws)) {
        return false;
    }
    return poly_mul_monic_novel_t(
        tree.node_poly(lc), tree.node_deg(lc),
        tree.node_poly(rc), tree.node_deg(rc),
        dst, ws);
}

template <typename T>
bool build_subproduct_tree_impl(const T* root_elems,
                                uint32_t num_roots,
                                uint32_t max_leaf,
                                SubproductTree<T>& out_tree,
                                Workspace& ws) noexcept {
    out_tree = SubproductTree<T>{};
    if (num_roots > kMaxDomainSize || (num_roots > 0u && !root_elems)) {
        return false;
    }
    const Workspace::Mark start_mark = ws.mark();
    out_tree.num_roots = num_roots;

    uint32_t num_nodes = 0u;
    size_t total_poly_elems = 0u;
    if (num_roots == 0u) {
        num_nodes = 1u;
        total_poly_elems = 1u;
    } else {
        count_tree_layout_rec(0u, num_roots, max_leaf, num_nodes, total_poly_elems);
    }

    T* roots_copy = (num_roots > 0u) ? ws.alloc<T>(num_roots) : nullptr;
    if (num_roots > 0u && !roots_copy) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }
    if (num_roots > 0u) {
        std::memcpy(roots_copy, root_elems, static_cast<size_t>(num_roots) * sizeof(T));
    }

    out_tree.num_nodes = num_nodes;
    out_tree.roots = roots_copy;
    out_tree.node_begin = ws.alloc<uint32_t>(num_nodes);
    out_tree.node_end = ws.alloc<uint32_t>(num_nodes);
    out_tree.left_child = ws.alloc<uint32_t>(num_nodes);
    out_tree.right_child = ws.alloc<uint32_t>(num_nodes);
    out_tree.poly_offset = ws.alloc<size_t>(num_nodes);
    out_tree.poly_pool = ws.alloc<T>(total_poly_elems);
    if (!out_tree.node_begin || !out_tree.node_end || !out_tree.left_child ||
        !out_tree.right_child || !out_tree.poly_offset || !out_tree.poly_pool) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }

    if (num_roots == 0u) {
        out_tree.node_begin[0] = 0u;
        out_tree.node_end[0] = 0u;
        out_tree.left_child[0] = SubproductTree<T>::kNoChild;
        out_tree.right_child[0] = SubproductTree<T>::kNoChild;
        out_tree.poly_offset[0] = 0u;
        out_tree.poly_pool[0] = T{1};
        return true;
    }

    uint32_t next_node = 0u;
    size_t next_poly_off = 0u;
    plan_tree_layout_rec(0u, num_roots, max_leaf, next_node, next_poly_off,
                         out_tree.node_begin, out_tree.node_end,
                         out_tree.left_child, out_tree.right_child,
                         out_tree.poly_offset);

    if (!fill_tree_polys_rec(0u, out_tree, ws)) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }
    return true;
}

template <typename T>
bool build_subproduct_tree_coords_impl(const uint32_t* coords,
                                       uint32_t num_roots,
                                       uint32_t max_leaf,
                                       SubproductTree<T>& out_tree,
                                       Workspace& ws) noexcept {
    if (num_roots == 0u) {
        return build_subproduct_tree_impl<T>(nullptr, 0u, max_leaf, out_tree, ws);
    }
    out_tree = SubproductTree<T>{};
    if (!coords || num_roots > FieldTraits<T>::kMaxFftSize) {
        return false;
    }
    for (uint32_t i = 0u; i < num_roots; ++i) {
        if (coords[i] >= FieldTraits<T>::kMaxFftSize) {
            return false;
        }
    }
    const Workspace::Mark start_mark = ws.mark();
    out_tree.num_roots = num_roots;

    uint32_t num_nodes = 0u;
    size_t total_poly_elems = 0u;
    count_tree_layout_rec(0u, num_roots, max_leaf, num_nodes, total_poly_elems);

    T* roots_buf = ws.alloc<T>(num_roots);
    out_tree.node_begin = ws.alloc<uint32_t>(num_nodes);
    out_tree.node_end = ws.alloc<uint32_t>(num_nodes);
    out_tree.left_child = ws.alloc<uint32_t>(num_nodes);
    out_tree.right_child = ws.alloc<uint32_t>(num_nodes);
    out_tree.poly_offset = ws.alloc<size_t>(num_nodes);
    out_tree.poly_pool = ws.alloc<T>(total_poly_elems);
    if (!roots_buf || !out_tree.node_begin || !out_tree.node_end || !out_tree.left_child ||
        !out_tree.right_child || !out_tree.poly_offset || !out_tree.poly_pool) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }
    for (uint32_t i = 0u; i < num_roots; ++i) {
        roots_buf[i] = FieldTraits<T>::omega(coords[i]);
    }
    out_tree.num_nodes = num_nodes;
    out_tree.roots = roots_buf;

    uint32_t next_node = 0u;
    size_t next_poly_off = 0u;
    plan_tree_layout_rec(0u, num_roots, max_leaf, next_node, next_poly_off,
                         out_tree.node_begin, out_tree.node_end,
                         out_tree.left_child, out_tree.right_child,
                         out_tree.poly_offset);

    if (!fill_tree_polys_rec(0u, out_tree, ws)) {
        ws.rewind(start_mark);
        out_tree = SubproductTree<T>{};
        return false;
    }
    return true;
}

template <typename T>
bool eval_multipoint_rec(uint32_t u,
                         const T* cur_poly,
                         size_t cur_len,
                         const SubproductTree<T>& tree,
                         T* out_vals,
                         Workspace& ws) noexcept {
    const uint32_t lo = tree.node_begin[u];
    const uint32_t hi = tree.node_end[u];
    const uint32_t count = hi - lo;
    if (count == 0u) {
        return true;
    }

    if (tree.left_child[u] == SubproductTree<T>::kNoChild || count <= 16u) {
        for (uint32_t i = lo; i < hi; ++i) {
            out_vals[i] = eval_novel_single_t(cur_poly, cur_len, tree.roots[i]);
        }
        return true;
    }

    const uint32_t lc = tree.left_child[u];
    const uint32_t rc = tree.right_child[u];
    const uint32_t deg_l = tree.node_deg(lc);
    const uint32_t deg_r = tree.node_deg(rc);

    Workspace::Scope scope(ws);
    T* rem = ws.alloc<T>((deg_l > deg_r) ? deg_l : deg_r);
    if (!rem) {
        return false;
    }
    if (!poly_rem_novel_t(cur_poly, cur_len, tree.node_poly(lc), deg_l, rem, ws)) {
        return false;
    }
    if (!eval_multipoint_rec(lc, rem, deg_l, tree, out_vals, ws)) {
        return false;
    }
    if (!poly_rem_novel_t(cur_poly, cur_len, tree.node_poly(rc), deg_r, rem, ws)) {
        return false;
    }
    return eval_multipoint_rec(rc, rem, deg_r, tree, out_vals, ws);
}

template <typename T>
bool eval_multipoint_with_tree_t(const T* poly,
                                 size_t poly_len,
                                 const SubproductTree<T>& tree,
                                 T* out_vals,
                                 Workspace& ws) noexcept {
    if (tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !out_vals || (poly_len > 0u && !poly)) {
        return false;
    }
    while (poly_len > 0u && poly[poly_len - 1u] == 0u) {
        --poly_len;
    }
    if (poly_len == 0u) {
        std::memset(out_vals, 0, static_cast<size_t>(tree.num_roots) * sizeof(T));
        return true;
    }

    // Direct fastpath for small point counts or tiny polynomials.
    if (tree.num_roots <= 16u || poly_len <= 16u) {
        for (uint32_t i = 0u; i < tree.num_roots; ++i) {
            out_vals[i] = eval_novel_single_t(poly, poly_len, tree.roots[i]);
        }
        return true;
    }

    // For GF(2^8) with large evaluation counts: one 256-pt LCH-FFT evaluates ALL of GF(2^8)!
    if constexpr (std::is_same_v<T, uint8_t>) {
        if (tree.num_roots >= 32u) {
            uint8_t evals[256];
            fold_poly_to_coset_t(poly, poly_len, 8u, uint8_t{0u}, evals);
            lch_fft_scalar_t(evals, 256u, uint8_t{0u});
            for (uint32_t i = 0u; i < tree.num_roots; ++i) {
                out_vals[i] = evals[omega8_index(tree.roots[i])];
            }
            return true;
        }
    }

    // Reduce poly modulo tree.root_poly() first if poly_len > tree.num_roots.
    if (poly_len > tree.num_roots) {
        Workspace::Scope scope(ws);
        T* reduced = ws.alloc<T>(tree.num_roots);
        if (!reduced) {
            return false;
        }
        if (!poly_rem_novel_t(poly, poly_len, tree.root_poly(), tree.num_roots, reduced, ws)) {
            return false;
        }
        return eval_multipoint_rec(0u, reduced, tree.num_roots, tree, out_vals, ws);
    }

    return eval_multipoint_rec(0u, poly, poly_len, tree, out_vals, ws);
}

template <typename T>
bool eval_multipoint_t(const T* poly,
                       size_t poly_len,
                       const T* eval_elems,
                       uint32_t num_evals,
                       T* out_vals,
                       Workspace& ws) noexcept {
    if (num_evals == 0u) {
        return true;
    }
    if (!eval_elems || !out_vals || (poly_len > 0u && !poly)) {
        return false;
    }
    while (poly_len > 0u && poly[poly_len - 1u] == 0u) {
        --poly_len;
    }
    if (poly_len == 0u) {
        std::memset(out_vals, 0, static_cast<size_t>(num_evals) * sizeof(T));
        return true;
    }
    if (num_evals <= 24u || poly_len <= 24u) {
        for (uint32_t i = 0u; i < num_evals; ++i) {
            out_vals[i] = eval_novel_single_t(poly, poly_len, eval_elems[i]);
        }
        return true;
    }
    if constexpr (std::is_same_v<T, uint8_t>) {
        uint8_t evals[256];
        fold_poly_to_coset_t(poly, poly_len, 8u, uint8_t{0u}, evals);
        lch_fft_scalar_t(evals, 256u, uint8_t{0u});
        for (uint32_t i = 0u; i < num_evals; ++i) {
            out_vals[i] = evals[omega8_index(eval_elems[i])];
        }
        return true;
    }
    Workspace::Scope scope(ws);
    SubproductTree<T> tree{};
    if (!build_subproduct_tree_impl(eval_elems, num_evals, kDefaultTreeLeafMax, tree, ws)) {
        return false;
    }
    return eval_multipoint_with_tree_t(poly, poly_len, tree, out_vals, ws);
}

template <typename T>
bool eval_derivative_at_roots_t(const SubproductTree<T>& tree,
                                T* out_deriv_vals,
                                Workspace& ws) noexcept {
    if (tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !out_deriv_vals) {
        return false;
    }
    if (tree.num_roots == 1u) {
        out_deriv_vals[0] = T{1};
        return true;
    }
    Workspace::Scope scope(ws);
    const size_t len = tree.root_poly_len();
    T* dpoly = ws.alloc<T>(len);
    if (!dpoly) {
        return false;
    }
    std::memcpy(dpoly, tree.root_poly(), len * sizeof(T));
    deriv_novel_scalar_t(dpoly, len);
    // Formal derivative of degree-k poly has degree <= k - 1 (dpoly[k] == 0).
    return eval_multipoint_with_tree_t(dpoly, static_cast<size_t>(tree.num_roots), tree, out_deriv_vals, ws);
}

// ============================================================================
// 4. Regime C: Frequency-Cached Payload Subproduct Tree & Slab Merge
// ============================================================================

template <typename T>
bool build_sparse_payload_tree_t(const uint32_t* repair_coords,
                                 uint32_t k_s,
                                 SparsePayloadTree<T>& out_tree,
                                 Workspace& ws) noexcept {
    out_tree = SparsePayloadTree<T>{};
    if (k_s == 0u) {
        return build_subproduct_tree_coords_impl<T>(nullptr, 0u, 1u, out_tree.scalar_tree, ws);
    }

    const Workspace::Mark start_mark = ws.mark();
    if (!build_subproduct_tree_coords_impl<T>(repair_coords, k_s, 1u, out_tree.scalar_tree, ws)) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<T>{};
        return false;
    }

    const uint32_t num_nodes = out_tree.scalar_tree.num_nodes;
    out_tree.freq_left_offset = ws.alloc<size_t>(num_nodes);
    out_tree.freq_right_offset = ws.alloc<size_t>(num_nodes);
    out_tree.node_fft_size = ws.alloc<uint32_t>(num_nodes);
    if (!out_tree.freq_left_offset || !out_tree.freq_right_offset || !out_tree.node_fft_size) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<T>{};
        return false;
    }

    size_t total_freq_elems = 0u;
    for (uint32_t u = 0u; u < num_nodes; ++u) {
        if (out_tree.scalar_tree.left_child[u] == SubproductTree<T>::kNoChild) {
            out_tree.node_fft_size[u] = 0u;
            out_tree.freq_left_offset[u] = 0u;
            out_tree.freq_right_offset[u] = 0u;
            continue;
        }
        const uint32_t S = next_pow2(out_tree.scalar_tree.node_deg(u));
        if (S == 0u || S > FieldTraits<T>::kMaxFftSize ||
            static_cast<size_t>(S) > (std::numeric_limits<size_t>::max() - total_freq_elems) / 2u) {
            ws.rewind(start_mark);
            out_tree = SparsePayloadTree<T>{};
            return false;
        }
        out_tree.node_fft_size[u] = S;
        out_tree.freq_left_offset[u] = total_freq_elems;
        total_freq_elems += S;
        out_tree.freq_right_offset[u] = total_freq_elems;
        total_freq_elems += S;
    }

    out_tree.freq_pool = (total_freq_elems > 0u) ? ws.alloc<T>(total_freq_elems) : nullptr;
    if (total_freq_elems > 0u && !out_tree.freq_pool) {
        ws.rewind(start_mark);
        out_tree = SparsePayloadTree<T>{};
        return false;
    }

    for (uint32_t u = 0u; u < num_nodes; ++u) {
        const uint32_t S = out_tree.node_fft_size[u];
        if (S == 0u) {
            continue;
        }
        const uint32_t lc = out_tree.scalar_tree.left_child[u];
        const uint32_t rc = out_tree.scalar_tree.right_child[u];
        const uint32_t deg_l = out_tree.scalar_tree.node_deg(lc);
        const uint32_t deg_r = out_tree.scalar_tree.node_deg(rc);

        T* fl = out_tree.freq_pool + out_tree.freq_left_offset[u];
        T* fr = out_tree.freq_pool + out_tree.freq_right_offset[u];
        std::memcpy(fl, out_tree.scalar_tree.node_poly(lc), static_cast<size_t>(deg_l + 1u) * sizeof(T));
        if (deg_l + 1u < S) {
            std::memset(fl + deg_l + 1u, 0, static_cast<size_t>(S - (deg_l + 1u)) * sizeof(T));
        }
        std::memcpy(fr, out_tree.scalar_tree.node_poly(rc), static_cast<size_t>(deg_r + 1u) * sizeof(T));
        if (deg_r + 1u < S) {
            std::memset(fr + deg_r + 1u, 0, static_cast<size_t>(S - (deg_r + 1u)) * sizeof(T));
        }
        lch_fft_scalar_t(fl, S, T{0});
        lch_fft_scalar_t(fr, S, T{0});
    }
    return true;
}

// Scalar fallback payload ops (used only when caller passes kt == nullptr).
void fallback_scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        if (dst != src) std::memcpy(dst, src, nbytes);
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        dst[i] = gf8_mul(src[i], c);
    }
}

void fallback_mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (c == 0u) return;
    if (c == 1u) {
        for (size_t i = 0u; i < nbytes; ++i) dst[i] ^= src[i];
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        dst[i] ^= gf8_mul(src[i], c);
    }
}

void fallback_scale_gf16(uint8_t* d0, uint8_t* d1,
                         const uint8_t* s0, const uint8_t* s1,
                         uint16_t c, size_t nbytes) noexcept {
    if (c == 0u) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        return;
    }
    if (c == 1u) {
        if (d0 != s0) std::memcpy(d0, s0, nbytes);
        if (d1 != s1) std::memcpy(d1, s1, nbytes);
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint16_t v = gf16_mul_log(gf16_pack(s0[i], s1[i]), c);
        d0[i] = gf16_lo(v);
        d1[i] = gf16_hi(v);
    }
}

void fallback_mul_add_gf16(uint8_t* d0, uint8_t* d1,
                           const uint8_t* s0, const uint8_t* s1,
                           uint16_t c, size_t nbytes) noexcept {
    if (c == 0u) return;
    if (c == 1u) {
        for (size_t i = 0u; i < nbytes; ++i) {
            d0[i] ^= s0[i];
            d1[i] ^= s1[i];
        }
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint16_t v = gf16_mul_log(gf16_pack(s0[i], s1[i]), c);
        d0[i] ^= gf16_lo(v);
        d1[i] ^= gf16_hi(v);
    }
}

void fallback_scale_gf32(uint8_t* const d[4], const uint8_t* const s[4],
                         uint32_t c, size_t nbytes) noexcept {
    if (c == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (d[q] != s[q]) std::memcpy(d[q], s[q], nbytes);
        }
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t v = gf32_mul(gf32_pack4(s[0][i], s[1][i], s[2][i], s[3][i]), c);
        d[0][i] = gf32_byte(v, 0u);
        d[1][i] = gf32_byte(v, 1u);
        d[2][i] = gf32_byte(v, 2u);
        d[3][i] = gf32_byte(v, 3u);
    }
}

void fallback_mul_add_gf32(uint8_t* const d[4], const uint8_t* const s[4],
                           uint32_t c, size_t nbytes) noexcept {
    if (c == 0u) return;
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (size_t i = 0u; i < nbytes; ++i) d[q][i] ^= s[q][i];
        }
        return;
    }
    for (size_t i = 0u; i < nbytes; ++i) {
        const uint32_t v = gf32_mul(gf32_pack4(s[0][i], s[1][i], s[2][i], s[3][i]), c);
        d[0][i] ^= gf32_byte(v, 0u);
        d[1][i] ^= gf32_byte(v, 1u);
        d[2][i] ^= gf32_byte(v, 2u);
        d[3][i] ^= gf32_byte(v, 3u);
    }
}

void fallback_fft_slab_gf8(uint8_t* p0, size_t row_stride, uint32_t log_n, size_t nbytes, bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint8_t tw = 0u;
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint8_t>(tw ^ static_cast<uint8_t>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                uint8_t* rx = p0 + static_cast<size_t>(g * step + i) * row_stride;
                uint8_t* ry = rx + static_cast<size_t>(half) * row_stride;
                if (!inverse) {
                    fallback_mul_add_gf8(rx, ry, tw, nbytes);
                    for (size_t b = 0u; b < nbytes; ++b) ry[b] ^= rx[b];
                } else {
                    for (size_t b = 0u; b < nbytes; ++b) ry[b] ^= rx[b];
                    fallback_mul_add_gf8(rx, ry, tw, nbytes);
                }
            }
        }
    };
    if (!inverse) {
        for (uint32_t r = log_n; r > 0u; --r) run_stage(r - 1u);
    } else {
        for (uint32_t st = 0u; st < log_n; ++st) run_stage(st);
    }
}

void fallback_fft_slab_gf16(kernels::PlaneSlab slab, uint32_t log_n, size_t nbytes, bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint16_t tw = 0u;
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw = static_cast<uint16_t>(tw ^ static_cast<uint16_t>(
                    lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)))));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t off_x = static_cast<size_t>(g * step + i) * slab.row_stride;
                const size_t off_y = off_x + static_cast<size_t>(half) * slab.row_stride;
                uint8_t* x0 = slab.p[0] + off_x;
                uint8_t* x1 = slab.p[1] + off_x;
                uint8_t* y0 = slab.p[0] + off_y;
                uint8_t* y1 = slab.p[1] + off_y;
                if (!inverse) {
                    fallback_mul_add_gf16(x0, x1, y0, y1, tw, nbytes);
                    for (size_t b = 0u; b < nbytes; ++b) { y0[b] ^= x0[b]; y1[b] ^= x1[b]; }
                } else {
                    for (size_t b = 0u; b < nbytes; ++b) { y0[b] ^= x0[b]; y1[b] ^= x1[b]; }
                    fallback_mul_add_gf16(x0, x1, y0, y1, tw, nbytes);
                }
            }
        }
    };
    if (!inverse) {
        for (uint32_t r = log_n; r > 0u; --r) run_stage(r - 1u);
    } else {
        for (uint32_t st = 0u; st < log_n; ++st) run_stage(st);
    }
}

void fallback_fft_slab_gf32(kernels::PlaneSlab slab, uint32_t log_n, size_t nbytes, bool inverse) noexcept {
    const uint32_t size = uint32_t{1u} << log_n;
    auto run_stage = [&](uint32_t st) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_g = size >> (st + 1u);
        uint32_t tw = 0u;
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) {
                tw ^= lch_twiddle_diff(st, static_cast<uint32_t>(std::countr_zero(g)));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t off_x = static_cast<size_t>(g * step + i) * slab.row_stride;
                const size_t off_y = off_x + static_cast<size_t>(half) * slab.row_stride;
                uint8_t* x[4] = {slab.p[0] + off_x, slab.p[1] + off_x, slab.p[2] + off_x, slab.p[3] + off_x};
                uint8_t* y[4] = {slab.p[0] + off_y, slab.p[1] + off_y, slab.p[2] + off_y, slab.p[3] + off_y};
                if (!inverse) {
                    fallback_mul_add_gf32(x, y, tw, nbytes);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        for (size_t b = 0u; b < nbytes; ++b) y[q][b] ^= x[q][b];
                    }
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        for (size_t b = 0u; b < nbytes; ++b) y[q][b] ^= x[q][b];
                    }
                    fallback_mul_add_gf32(x, y, tw, nbytes);
                }
            }
        }
    };
    if (!inverse) {
        for (uint32_t r = log_n; r > 0u; --r) run_stage(r - 1u);
    } else {
        for (uint32_t st = 0u; st < log_n; ++st) run_stage(st);
    }
}

bool merge_sparse_rec_gf8(uint32_t u,
                          const SparsePayloadTree<uint8_t>& tree,
                          const uint8_t* const* weighted_rows,
                          uint8_t* dst_p0,
                          size_t dst_stride,
                          size_t src_byte_begin,
                          size_t nbytes,
                          Workspace& scratch_ws,
                          const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    const uint32_t lo = st.node_begin[u];
    const uint32_t count = st.node_deg(u);
    if (st.left_child[u] == SubproductTree<uint8_t>::kNoChild) {
        std::memcpy(dst_p0, weighted_rows[lo] + src_byte_begin, nbytes);
        return true;
    }

    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    const uint32_t deg_l = st.node_deg(lc);
    const uint32_t deg_r = st.node_deg(rc);
    const uint32_t S = tree.node_fft_size[u];
    const uint32_t log_s = floor_log2(S);
    const size_t local_stride = align_up(nbytes, kSimdAlignment);
    if (local_stride == 0u || static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }

    Workspace::Scope scope(scratch_ws);
    uint8_t* buf_l = scratch_ws.alloc<uint8_t>(static_cast<size_t>(S) * local_stride);
    uint8_t* buf_r = scratch_ws.alloc<uint8_t>(static_cast<size_t>(S) * local_stride);
    if (!buf_l || !buf_r) {
        return false;
    }

    if (!merge_sparse_rec_gf8(lc, tree, weighted_rows, buf_l, local_stride,
                              src_byte_begin, nbytes, scratch_ws, kt) ||
        !merge_sparse_rec_gf8(rc, tree, weighted_rows, buf_r, local_stride,
                              src_byte_begin, nbytes, scratch_ws, kt)) {
        return false;
    }

    for (uint32_t r = deg_l; r < S; ++r) {
        std::memset(buf_l + static_cast<size_t>(r) * local_stride, 0, nbytes);
    }
    for (uint32_t r = deg_r; r < S; ++r) {
        std::memset(buf_r + static_cast<size_t>(r) * local_stride, 0, nbytes);
    }

    if (kt != nullptr) {
        kt->fft_gf8(buf_l, local_stride, log_s, uint8_t{0u}, 0u, nbytes);
        kt->fft_gf8(buf_r, local_stride, log_s, uint8_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf8(buf_l, local_stride, log_s, nbytes, false);
        fallback_fft_slab_gf8(buf_r, local_stride, log_s, nbytes, false);
    }

    const uint8_t* fl = tree.freq_pool + tree.freq_left_offset[u];
    const uint8_t* fr = tree.freq_pool + tree.freq_right_offset[u];
    for (uint32_t f = 0u; f < S; ++f) {
        uint8_t* rl = buf_l + static_cast<size_t>(f) * local_stride;
        const uint8_t* rr = buf_r + static_cast<size_t>(f) * local_stride;
        if (kt != nullptr) {
            kt->scale_gf8(rl, rl, fr[f], nbytes);
            kt->mul_add_gf8(rl, rr, fl[f], nbytes);
        } else {
            fallback_scale_gf8(rl, rl, fr[f], nbytes);
            fallback_mul_add_gf8(rl, rr, fl[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf8(buf_l, local_stride, log_s, uint8_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf8(buf_l, local_stride, log_s, nbytes, true);
    }

    for (uint32_t r = 0u; r < count; ++r) {
        std::memcpy(dst_p0 + static_cast<size_t>(r) * dst_stride,
                    buf_l + static_cast<size_t>(r) * local_stride, nbytes);
    }
    return true;
}

bool merge_sparse_rec_gf16(uint32_t u,
                           const SparsePayloadTree<uint16_t>& tree,
                           kernels::ConstPlaneRows weighted_rows,
                           kernels::PlaneSlab dst_slab,
                           size_t src_byte_begin,
                           size_t nbytes,
                           Workspace& scratch_ws,
                           const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    const uint32_t lo = st.node_begin[u];
    const uint32_t count = st.node_deg(u);
    if (st.left_child[u] == SubproductTree<uint16_t>::kNoChild) {
        std::memcpy(dst_slab.p[0], kernels::plane_row_ptr(weighted_rows, 0u, lo) + src_byte_begin, nbytes);
        std::memcpy(dst_slab.p[1], kernels::plane_row_ptr(weighted_rows, 1u, lo) + src_byte_begin, nbytes);
        return true;
    }

    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    const uint32_t deg_l = st.node_deg(lc);
    const uint32_t deg_r = st.node_deg(rc);
    const uint32_t S = tree.node_fft_size[u];
    const uint32_t log_s = floor_log2(S);
    const size_t local_stride = align_up(nbytes, kSimdAlignment);
    if (local_stride == 0u || static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;

    Workspace::Scope scope(scratch_ws);
    uint8_t* l0 = scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* l1 = scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* r0 = scratch_ws.alloc<uint8_t>(plane_bytes);
    uint8_t* r1 = scratch_ws.alloc<uint8_t>(plane_bytes);
    if (!l0 || !l1 || !r0 || !r1) {
        return false;
    }
    const kernels::PlaneSlab slab_l = kernels::make_slab2(l0, l1, local_stride);
    const kernels::PlaneSlab slab_r = kernels::make_slab2(r0, r1, local_stride);

    if (!merge_sparse_rec_gf16(lc, tree, weighted_rows, slab_l, src_byte_begin, nbytes, scratch_ws, kt) ||
        !merge_sparse_rec_gf16(rc, tree, weighted_rows, slab_r, src_byte_begin, nbytes, scratch_ws, kt)) {
        return false;
    }

    for (uint32_t r = deg_l; r < S; ++r) {
        std::memset(l0 + static_cast<size_t>(r) * local_stride, 0, nbytes);
        std::memset(l1 + static_cast<size_t>(r) * local_stride, 0, nbytes);
    }
    for (uint32_t r = deg_r; r < S; ++r) {
        std::memset(r0 + static_cast<size_t>(r) * local_stride, 0, nbytes);
        std::memset(r1 + static_cast<size_t>(r) * local_stride, 0, nbytes);
    }

    if (kt != nullptr) {
        kt->fft_gf16(slab_l, log_s, uint16_t{0u}, 0u, nbytes);
        kt->fft_gf16(slab_r, log_s, uint16_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf16(slab_l, log_s, nbytes, false);
        fallback_fft_slab_gf16(slab_r, log_s, nbytes, false);
    }

    const uint16_t* fl = tree.freq_pool + tree.freq_left_offset[u];
    const uint16_t* fr = tree.freq_pool + tree.freq_right_offset[u];
    for (uint32_t f = 0u; f < S; ++f) {
        const size_t off = static_cast<size_t>(f) * local_stride;
        if (kt != nullptr) {
            kt->scale_gf16(l0 + off, l1 + off, l0 + off, l1 + off, fr[f], nbytes);
            kt->mul_add_gf16(l0 + off, l1 + off, r0 + off, r1 + off, fl[f], nbytes);
        } else {
            fallback_scale_gf16(l0 + off, l1 + off, l0 + off, l1 + off, fr[f], nbytes);
            fallback_mul_add_gf16(l0 + off, l1 + off, r0 + off, r1 + off, fl[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf16(slab_l, log_s, uint16_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf16(slab_l, log_s, nbytes, true);
    }

    for (uint32_t r = 0u; r < count; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst_slab.row_stride;
        const size_t soff = static_cast<size_t>(r) * local_stride;
        std::memcpy(dst_slab.p[0] + doff, l0 + soff, nbytes);
        std::memcpy(dst_slab.p[1] + doff, l1 + soff, nbytes);
    }
    return true;
}

bool merge_sparse_rec_gf32(uint32_t u,
                           const SparsePayloadTree<uint32_t>& tree,
                           kernels::ConstPlaneRows weighted_rows,
                           kernels::PlaneSlab dst_slab,
                           size_t src_byte_begin,
                           size_t nbytes,
                           Workspace& scratch_ws,
                           const kernels::KernelTable* kt) noexcept {
    const auto& st = tree.scalar_tree;
    const uint32_t lo = st.node_begin[u];
    const uint32_t count = st.node_deg(u);
    if (st.left_child[u] == SubproductTree<uint32_t>::kNoChild) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(dst_slab.p[q],
                        kernels::plane_row_ptr(weighted_rows, q, lo) + src_byte_begin, nbytes);
        }
        return true;
    }

    const uint32_t lc = st.left_child[u];
    const uint32_t rc = st.right_child[u];
    const uint32_t deg_l = st.node_deg(lc);
    const uint32_t deg_r = st.node_deg(rc);
    const uint32_t S = tree.node_fft_size[u];
    const uint32_t log_s = floor_log2(S);
    const size_t local_stride = align_up(nbytes, kSimdAlignment);
    if (local_stride == 0u || static_cast<size_t>(S) > std::numeric_limits<size_t>::max() / local_stride) {
        return false;
    }
    const size_t plane_bytes = static_cast<size_t>(S) * local_stride;

    Workspace::Scope scope(scratch_ws);
    uint8_t* lp[4]{};
    uint8_t* rp[4]{};
    for (uint32_t q = 0u; q < 4u; ++q) {
        lp[q] = scratch_ws.alloc<uint8_t>(plane_bytes);
        rp[q] = scratch_ws.alloc<uint8_t>(plane_bytes);
        if (!lp[q] || !rp[q]) {
            return false;
        }
    }
    const kernels::PlaneSlab slab_l = kernels::make_slab4(lp[0], lp[1], lp[2], lp[3], local_stride);
    const kernels::PlaneSlab slab_r = kernels::make_slab4(rp[0], rp[1], rp[2], rp[3], local_stride);

    if (!merge_sparse_rec_gf32(lc, tree, weighted_rows, slab_l, src_byte_begin, nbytes, scratch_ws, kt) ||
        !merge_sparse_rec_gf32(rc, tree, weighted_rows, slab_r, src_byte_begin, nbytes, scratch_ws, kt)) {
        return false;
    }

    for (uint32_t q = 0u; q < 4u; ++q) {
        for (uint32_t r = deg_l; r < S; ++r) {
            std::memset(lp[q] + static_cast<size_t>(r) * local_stride, 0, nbytes);
        }
        for (uint32_t r = deg_r; r < S; ++r) {
            std::memset(rp[q] + static_cast<size_t>(r) * local_stride, 0, nbytes);
        }
    }

    if (kt != nullptr) {
        kt->fft_gf32(slab_l, log_s, uint32_t{0u}, 0u, nbytes);
        kt->fft_gf32(slab_r, log_s, uint32_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf32(slab_l, log_s, nbytes, false);
        fallback_fft_slab_gf32(slab_r, log_s, nbytes, false);
    }

    const uint32_t* fl = tree.freq_pool + tree.freq_left_offset[u];
    const uint32_t* fr = tree.freq_pool + tree.freq_right_offset[u];
    for (uint32_t f = 0u; f < S; ++f) {
        const size_t off = static_cast<size_t>(f) * local_stride;
        uint8_t* dl[4] = {lp[0] + off, lp[1] + off, lp[2] + off, lp[3] + off};
        const uint8_t* sl[4] = {lp[0] + off, lp[1] + off, lp[2] + off, lp[3] + off};
        const uint8_t* sr[4] = {rp[0] + off, rp[1] + off, rp[2] + off, rp[3] + off};
        if (kt != nullptr) {
            kt->scale_gf32(dl, sl, fr[f], nbytes);
            kt->mul_add_gf32(dl, sr, fl[f], nbytes);
        } else {
            fallback_scale_gf32(dl, sl, fr[f], nbytes);
            fallback_mul_add_gf32(dl, sr, fl[f], nbytes);
        }
    }

    if (kt != nullptr) {
        kt->ifft_gf32(slab_l, log_s, uint32_t{0u}, 0u, nbytes);
    } else {
        fallback_fft_slab_gf32(slab_l, log_s, nbytes, true);
    }

    for (uint32_t q = 0u; q < 4u; ++q) {
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst_slab.p[q] + static_cast<size_t>(r) * dst_slab.row_stride,
                        lp[q] + static_cast<size_t>(r) * local_stride, nbytes);
        }
    }
    return true;
}

}  // namespace

// ============================================================================
// Public Function Definitions (namespace cheetah::poly)
// ============================================================================

void lch_fft_scalar_gf8(uint8_t* buf, uint32_t size, uint8_t shift) noexcept {
    lch_fft_scalar_t(buf, size, shift);
}
void lch_ifft_scalar_gf8(uint8_t* buf, uint32_t size, uint8_t shift) noexcept {
    lch_ifft_scalar_t(buf, size, shift);
}
void lch_fft_scalar_gf16(uint16_t* buf, uint32_t size, uint16_t shift) noexcept {
    lch_fft_scalar_t(buf, size, shift);
}
void lch_ifft_scalar_gf16(uint16_t* buf, uint32_t size, uint16_t shift) noexcept {
    lch_ifft_scalar_t(buf, size, shift);
}
void lch_fft_scalar_gf32(uint32_t* buf, uint32_t size, uint32_t shift) noexcept {
    lch_fft_scalar_t(buf, size, shift);
}
void lch_ifft_scalar_gf32(uint32_t* buf, uint32_t size, uint32_t shift) noexcept {
    lch_ifft_scalar_t(buf, size, shift);
}

void deriv_novel_scalar_gf8(uint8_t* poly, size_t len) noexcept { deriv_novel_scalar_t(poly, len); }
void deriv_novel_scalar_gf16(uint16_t* poly, size_t len) noexcept { deriv_novel_scalar_t(poly, len); }
void deriv_novel_scalar_gf32(uint32_t* poly, size_t len) noexcept { deriv_novel_scalar_t(poly, len); }

uint8_t eval_novel_single_gf8(const uint8_t* poly, size_t len, uint8_t x) noexcept {
    return eval_novel_single_t(poly, len, x);
}
uint16_t eval_novel_single_gf16(const uint16_t* poly, size_t len, uint16_t x) noexcept {
    return eval_novel_single_t(poly, len, x);
}
uint32_t eval_novel_single_gf32(const uint32_t* poly, size_t len, uint32_t x) noexcept {
    return eval_novel_single_t(poly, len, x);
}

void novel_to_monomial_gf8(uint8_t* coeffs, size_t pow2_n) noexcept { novel_to_monomial_t(coeffs, pow2_n); }
void monomial_to_novel_gf8(uint8_t* coeffs, size_t pow2_n) noexcept { monomial_to_novel_t(coeffs, pow2_n); }
void novel_to_monomial_gf16(uint16_t* coeffs, size_t pow2_n) noexcept { novel_to_monomial_t(coeffs, pow2_n); }
void monomial_to_novel_gf16(uint16_t* coeffs, size_t pow2_n) noexcept { monomial_to_novel_t(coeffs, pow2_n); }
void novel_to_monomial_gf32(uint32_t* coeffs, size_t pow2_n) noexcept { novel_to_monomial_t(coeffs, pow2_n); }
void monomial_to_novel_gf32(uint32_t* coeffs, size_t pow2_n) noexcept { monomial_to_novel_t(coeffs, pow2_n); }

void fold_poly_to_coset_gf8(const uint8_t* poly, size_t len, uint32_t coset_log_n,
                            uint8_t shift, uint8_t* out_coset) noexcept {
    fold_poly_to_coset_t(poly, len, coset_log_n, shift, out_coset);
}
void fold_poly_to_coset_gf16(const uint16_t* poly, size_t len, uint32_t coset_log_n,
                             uint16_t shift, uint16_t* out_coset) noexcept {
    fold_poly_to_coset_t(poly, len, coset_log_n, shift, out_coset);
}
void fold_poly_to_coset_gf32(const uint32_t* poly, size_t len, uint32_t coset_log_n,
                             uint32_t shift, uint32_t* out_coset) noexcept {
    fold_poly_to_coset_t(poly, len, coset_log_n, shift, out_coset);
}

bool poly_mul_novel_gf8(const uint8_t* a, size_t len_a, const uint8_t* b, size_t len_b,
                        uint8_t* out, Workspace& ws) noexcept {
    return poly_mul_novel_t(a, len_a, b, len_b, out, ws);
}
bool poly_mul_novel_gf16(const uint16_t* a, size_t len_a, const uint16_t* b, size_t len_b,
                         uint16_t* out, Workspace& ws) noexcept {
    return poly_mul_novel_t(a, len_a, b, len_b, out, ws);
}
bool poly_mul_novel_gf32(const uint32_t* a, size_t len_a, const uint32_t* b, size_t len_b,
                         uint32_t* out, Workspace& ws) noexcept {
    return poly_mul_novel_t(a, len_a, b, len_b, out, ws);
}

bool poly_mul_monic_novel_gf8(const uint8_t* a, size_t deg_a, const uint8_t* b, size_t deg_b,
                              uint8_t* out, Workspace& ws) noexcept {
    return poly_mul_monic_novel_t(a, deg_a, b, deg_b, out, ws);
}
bool poly_mul_monic_novel_gf16(const uint16_t* a, size_t deg_a, const uint16_t* b, size_t deg_b,
                               uint16_t* out, Workspace& ws) noexcept {
    return poly_mul_monic_novel_t(a, deg_a, b, deg_b, out, ws);
}
bool poly_mul_monic_novel_gf32(const uint32_t* a, size_t deg_a, const uint32_t* b, size_t deg_b,
                               uint32_t* out, Workspace& ws) noexcept {
    return poly_mul_monic_novel_t(a, deg_a, b, deg_b, out, ws);
}

bool poly_rem_novel_gf8(const uint8_t* a, size_t len_a, const uint8_t* m, size_t deg_m,
                        uint8_t* rem_out, Workspace& ws) noexcept {
    return poly_rem_novel_t(a, len_a, m, deg_m, rem_out, ws);
}
bool poly_rem_novel_gf16(const uint16_t* a, size_t len_a, const uint16_t* m, size_t deg_m,
                         uint16_t* rem_out, Workspace& ws) noexcept {
    return poly_rem_novel_t(a, len_a, m, deg_m, rem_out, ws);
}
bool poly_rem_novel_gf32(const uint32_t* a, size_t len_a, const uint32_t* m, size_t deg_m,
                         uint32_t* rem_out, Workspace& ws) noexcept {
    return poly_rem_novel_t(a, len_a, m, deg_m, rem_out, ws);
}

size_t subproduct_tree_workspace_bytes(Tier tier, uint32_t num_roots) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u) {
        return 0u;
    }
    const size_t n = (num_roots < 1u) ? 1u : static_cast<size_t>(num_roots);
    const size_t p2 = next_pow2_size(n);
    if (p2 == 0u) {
        return kSatMaxWsBytes;
    }
    const size_t depth = static_cast<size_t>(std::countr_zero(p2)) + 2u;
    const size_t nodes = sat_add(sat_mul(2u, n), 1u);
    const size_t meta_bytes = sat_mul(nodes, 4u * sizeof(uint32_t) + sizeof(size_t));
    const size_t pool_elems = sat_add(sat_mul(n, depth), nodes);
    const size_t pool_bytes = sat_mul(pool_elems, elem_bytes);
    // Scratch for Newton division & multipoint eval recursion (~24 * p2 * elem_bytes).
    const size_t scratch_bytes = sat_add(sat_mul(sat_mul(24u, p2), elem_bytes), 16384u);
    return sat_align_up_ws(sat_add(sat_add(meta_bytes, pool_bytes), scratch_bytes));
}

bool build_subproduct_tree_gf8(const uint8_t* root_elems, uint32_t num_roots,
                               SubproductTree<uint8_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_impl(root_elems, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}
bool build_subproduct_tree_gf16(const uint16_t* root_elems, uint32_t num_roots,
                                SubproductTree<uint16_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_impl(root_elems, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}
bool build_subproduct_tree_gf32(const uint32_t* root_elems, uint32_t num_roots,
                                SubproductTree<uint32_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_impl(root_elems, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}

bool build_subproduct_tree_coords_gf8(const uint32_t* coords, uint32_t num_roots,
                                      SubproductTree<uint8_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_coords_impl(coords, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}
bool build_subproduct_tree_coords_gf16(const uint32_t* coords, uint32_t num_roots,
                                       SubproductTree<uint16_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_coords_impl(coords, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}
bool build_subproduct_tree_coords_gf32(const uint32_t* coords, uint32_t num_roots,
                                       SubproductTree<uint32_t>& out_tree, Workspace& ws) noexcept {
    return build_subproduct_tree_coords_impl(coords, num_roots, kDefaultTreeLeafMax, out_tree, ws);
}

bool eval_multipoint_with_tree_gf8(const uint8_t* poly, size_t poly_len,
                                   const SubproductTree<uint8_t>& tree,
                                   uint8_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_with_tree_t(poly, poly_len, tree, out_vals, ws);
}
bool eval_multipoint_with_tree_gf16(const uint16_t* poly, size_t poly_len,
                                    const SubproductTree<uint16_t>& tree,
                                    uint16_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_with_tree_t(poly, poly_len, tree, out_vals, ws);
}
bool eval_multipoint_with_tree_gf32(const uint32_t* poly, size_t poly_len,
                                    const SubproductTree<uint32_t>& tree,
                                    uint32_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_with_tree_t(poly, poly_len, tree, out_vals, ws);
}

bool eval_multipoint_gf8(const uint8_t* poly, size_t poly_len,
                         const uint8_t* eval_elems, uint32_t num_evals,
                         uint8_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_t(poly, poly_len, eval_elems, num_evals, out_vals, ws);
}
bool eval_multipoint_gf16(const uint16_t* poly, size_t poly_len,
                          const uint16_t* eval_elems, uint32_t num_evals,
                          uint16_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_t(poly, poly_len, eval_elems, num_evals, out_vals, ws);
}
bool eval_multipoint_gf32(const uint32_t* poly, size_t poly_len,
                          const uint32_t* eval_elems, uint32_t num_evals,
                          uint32_t* out_vals, Workspace& ws) noexcept {
    return eval_multipoint_t(poly, poly_len, eval_elems, num_evals, out_vals, ws);
}

bool eval_derivative_at_roots_gf8(const SubproductTree<uint8_t>& tree,
                                  uint8_t* out_deriv_vals, Workspace& ws) noexcept {
    return eval_derivative_at_roots_t(tree, out_deriv_vals, ws);
}
bool eval_derivative_at_roots_gf16(const SubproductTree<uint16_t>& tree,
                                   uint16_t* out_deriv_vals, Workspace& ws) noexcept {
    return eval_derivative_at_roots_t(tree, out_deriv_vals, ws);
}
bool eval_derivative_at_roots_gf32(const SubproductTree<uint32_t>& tree,
                                   uint32_t* out_deriv_vals, Workspace& ws) noexcept {
    return eval_derivative_at_roots_t(tree, out_deriv_vals, ws);
}

size_t sparse_payload_tree_workspace_bytes(Tier tier, uint32_t k_s) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u) {
        return 0u;
    }
    const size_t base = subproduct_tree_workspace_bytes(tier, k_s);
    const size_t n = (k_s < 1u) ? 1u : static_cast<size_t>(k_s);
    const size_t p2 = next_pow2_size(n);
    if (p2 == 0u) {
        return kSatMaxWsBytes;
    }
    const size_t depth = static_cast<size_t>(std::countr_zero(p2)) + 2u;
    const size_t freq_pool = sat_mul(sat_mul(sat_mul(4u, p2), depth), elem_bytes);
    const size_t freq_meta = sat_mul(sat_mul(4u, n), sizeof(size_t));
    const size_t freq_bytes = sat_add(sat_add(freq_pool, freq_meta), 8192u);
    return sat_align_up_ws(sat_add(base, freq_bytes));
}

size_t sparse_payload_merge_scratch_bytes(Tier tier, uint32_t k_s, size_t slab_bytes) noexcept {
    if (k_s <= 1u || slab_bytes == 0u) {
        return 0u;
    }
    const size_t planes = tier_planes(tier);
    if (planes == 0u) {
        return 0u;
    }
    const size_t S = next_pow2_size(static_cast<size_t>(k_s));
    const size_t row_stride = align_up(slab_bytes, kSimdAlignment);
    if (S == 0u || row_stride == 0u) {
        return kSatMaxWsBytes;
    }
    // Geometric series across recursion depths: sum 2*S_d <= 4*S rows per plane.
    const size_t total = sat_mul(sat_mul(sat_mul(4u, S), planes), row_stride);
    return sat_align_up_ws(sat_add(total, 16384u));
}

bool build_sparse_payload_tree_gf8(const uint32_t* repair_coords, uint32_t k_s,
                                   SparsePayloadTree<uint8_t>& out_tree, Workspace& ws) noexcept {
    return build_sparse_payload_tree_t(repair_coords, k_s, out_tree, ws);
}
bool build_sparse_payload_tree_gf16(const uint32_t* repair_coords, uint32_t k_s,
                                    SparsePayloadTree<uint16_t>& out_tree, Workspace& ws) noexcept {
    return build_sparse_payload_tree_t(repair_coords, k_s, out_tree, ws);
}
bool build_sparse_payload_tree_gf32(const uint32_t* repair_coords, uint32_t k_s,
                                    SparsePayloadTree<uint32_t>& out_tree, Workspace& ws) noexcept {
    return build_sparse_payload_tree_t(repair_coords, k_s, out_tree, ws);
}

static bool validate_const_plane_rows(kernels::ConstPlaneRows rows,
                                      uint32_t num_planes,
                                      uint32_t num_rows,
                                      size_t byte_end) noexcept {
    if (rows.rows[0] == nullptr) {
        return false;
    }
    const bool strided = (num_planes > 1u && rows.rows[1] == nullptr);
    if (strided) {
        if (rows.plane_stride < byte_end) {
            return false;
        }
        for (uint32_t r = 0u; r < num_rows; ++r) {
            if (rows.rows[0][r] == nullptr) {
                return false;
            }
        }
        return true;
    }
    for (uint32_t q = 0u; q < num_planes; ++q) {
        if (rows.rows[q] == nullptr) {
            return false;
        }
        for (uint32_t r = 0u; r < num_rows; ++r) {
            if (rows.rows[q][r] == nullptr) {
                return false;
            }
        }
    }
    return true;
}

bool merge_sparse_payload_slab_gf8(const SparsePayloadTree<uint8_t>& tree,
                                   const uint8_t* const* weighted_rows,
                                   uint8_t* out_N_p0,
                                   size_t out_row_stride,
                                   size_t byte_begin,
                                   size_t byte_end,
                                   Workspace& scratch_ws,
                                   const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    if (!tree.valid() || !weighted_rows || !out_N_p0) {
        return false;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (k_s > 1u && out_row_stride < byte_end) {
        return false;
    }
    for (uint32_t r = 0u; r < k_s; ++r) {
        if (weighted_rows[r] == nullptr) {
            return false;
        }
    }
    return merge_sparse_rec_gf8(0u, tree, weighted_rows, out_N_p0 + byte_begin,
                                out_row_stride, byte_begin, byte_end - byte_begin,
                                scratch_ws, kt);
}

bool merge_sparse_payload_slab_gf16(const SparsePayloadTree<uint16_t>& tree,
                                    kernels::ConstPlaneRows weighted_rows,
                                    kernels::PlaneSlab out_N_slab,
                                    size_t byte_begin,
                                    size_t byte_end,
                                    Workspace& scratch_ws,
                                    const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (!tree.valid() || !out_N_slab.p[0] || !out_N_slab.p[1] ||
        (k_s > 1u && out_N_slab.row_stride < byte_end) ||
        !validate_const_plane_rows(weighted_rows, 2u, k_s, byte_end)) {
        return false;
    }
    const kernels::PlaneSlab dst = kernels::make_slab2(
        out_N_slab.p[0] + byte_begin, out_N_slab.p[1] + byte_begin, out_N_slab.row_stride);
    return merge_sparse_rec_gf16(0u, tree, weighted_rows, dst,
                                 byte_begin, byte_end - byte_begin, scratch_ws, kt);
}

bool merge_sparse_payload_slab_gf32(const SparsePayloadTree<uint32_t>& tree,
                                    kernels::ConstPlaneRows weighted_rows,
                                    kernels::PlaneSlab out_N_slab,
                                    size_t byte_begin,
                                    size_t byte_end,
                                    Workspace& scratch_ws,
                                    const kernels::KernelTable* kt) noexcept {
    if (byte_begin >= byte_end || tree.scalar_tree.num_roots == 0u) {
        return true;
    }
    const uint32_t k_s = tree.scalar_tree.num_roots;
    if (!tree.valid() || !out_N_slab.p[0] || !out_N_slab.p[1] ||
        !out_N_slab.p[2] || !out_N_slab.p[3] ||
        (k_s > 1u && out_N_slab.row_stride < byte_end) ||
        !validate_const_plane_rows(weighted_rows, 4u, k_s, byte_end)) {
        return false;
    }
    const kernels::PlaneSlab dst = kernels::make_slab4(
        out_N_slab.p[0] + byte_begin, out_N_slab.p[1] + byte_begin,
        out_N_slab.p[2] + byte_begin, out_N_slab.p[3] + byte_begin,
        out_N_slab.row_stride);
    return merge_sparse_rec_gf32(0u, tree, weighted_rows, dst,
                                 byte_begin, byte_end - byte_begin, scratch_ws, kt);
}

}  // namespace cheetah::poly
