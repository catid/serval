// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Serval v2 Mode-1 Fountain: S-4b BLOCK_P32 (PC6-32 / PC5-32, profile = 4, h = 32).
//   - Grounded spanning-forest precode H_C on [0 .. n - 33]
//   - Systematic transform D = G * P * Q * (Z_L + T * Z_J)
//   - Compiled hot GFNI encoder (U_D -> 32-dim GF(2^64) pencil -> G_inv D ^ PQT Z_J -> inv_Q -> fill)
//   - Full inactivation-peeling + M4RI + h=32 GF(2^64) pencil decoder (all loss rates 0..100%)
//   - Strict ISA BASELINE (ZERO SIMD, ZERO tzcnt/lzcnt/popcnt, ZERO COMDAT, ZERO heap).

#include "internal/v2_fountain/v2_fountain_internal.hpp"

#include <cstring>
#include <type_traits>

namespace serval {
namespace v2 {
namespace fountain {

namespace {

inline constexpr uint32_t kP32H = 32u;
inline constexpr uint32_t kP32H2Blk = 8u;  // (2 * 32) / 8

inline size_t align_up_64(size_t n) noexcept {
    return (n + size_t{63u}) & ~size_t{63u};
}

inline bool is_aligned_64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

inline bool checked_add_sz(size_t a, size_t b, size_t* out) noexcept {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

inline bool checked_mul_sz(size_t a, size_t b, size_t* out) noexcept {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

inline bool span_valid(const void* ptr, size_t bytes) noexcept {
    if (bytes == 0u) return true;
    if (ptr == nullptr) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    return bytes <= (UINTPTR_MAX - p);
}

inline bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) noexcept {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return (a0 < b0) ? (b0 - a0 < a_bytes) : (a0 - b0 < b_bytes);
}

inline void store_le32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void store_le64(uint8_t* dst, uint64_t v) noexcept {
    store_le32(dst, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    store_le32(dst + 4u, static_cast<uint32_t>(v >> 32u));
}

inline uint64_t load_le64(const uint8_t* src) noexcept {
    return static_cast<uint64_t>(src[0]) |
           (static_cast<uint64_t>(src[1]) << 8u) |
           (static_cast<uint64_t>(src[2]) << 16u) |
           (static_cast<uint64_t>(src[3]) << 24u) |
           (static_cast<uint64_t>(src[4]) << 32u) |
           (static_cast<uint64_t>(src[5]) << 40u) |
           (static_cast<uint64_t>(src[6]) << 48u) |
           (static_cast<uint64_t>(src[7]) << 56u);
}

inline uint32_t bitrev32(uint32_t x) noexcept {
    x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);
    x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4u) | ((x >> 4u) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8u) | ((x >> 8u) & 0x00FF00FFu);
    return (x << 16u) | (x >> 16u);
}

inline uint64_t pack_8x8_gfni_from_col_bytes(uint64_t x) noexcept {
    uint64_t t = (x ^ (x >> 7u)) & UINT64_C(0x00AA00AA00AA00AA);
    x = x ^ t ^ (t << 7u);
    t = (x ^ (x >> 14u)) & UINT64_C(0x0000CCCC0000CCCC);
    x = x ^ t ^ (t << 14u);
    t = (x ^ (x >> 28u)) & UINT64_C(0x00000000F0F0F0F0);
    x = x ^ t ^ (t << 28u);
    return ((x & UINT64_C(0x00000000000000FF)) << 56u) |
           ((x & UINT64_C(0x000000000000FF00)) << 40u) |
           ((x & UINT64_C(0x0000000000FF0000)) << 24u) |
           ((x & UINT64_C(0x00000000FF000000)) <<  8u) |
           ((x & UINT64_C(0x000000FF00000000)) >>  8u) |
           ((x & UINT64_C(0x0000FF0000000000)) >> 24u) |
           ((x & UINT64_C(0x00FF000000000000)) >> 40u) |
           ((x & UINT64_C(0xFF00000000000000)) >> 56u);
}

inline uint64_t pack_8x8_gfni_rows(const uint8_t rows[8]) noexcept {
    return (static_cast<uint64_t>(rows[0]) << 56u) |
           (static_cast<uint64_t>(rows[1]) << 48u) |
           (static_cast<uint64_t>(rows[2]) << 40u) |
           (static_cast<uint64_t>(rows[3]) << 32u) |
           (static_cast<uint64_t>(rows[4]) << 24u) |
           (static_cast<uint64_t>(rows[5]) << 16u) |
           (static_cast<uint64_t>(rows[6]) <<  8u) |
           static_cast<uint64_t>(rows[7]);
}

inline uint64_t pack_8x8_gfni_block_aligned(const uint64_t* rows_words,
                                            size_t row_stride_words,
                                            uint32_t total_rows,
                                            uint32_t total_cols,
                                            uint32_t bi,
                                            uint32_t bj,
                                            uint32_t col_word_offset) noexcept {
    const uint32_t word_idx = col_word_offset + (bj >> 3u);
    const uint32_t bit_shift = (bj & 7u) * 8u;
    const uint32_t rem_cols = (bj * 8u < total_cols) ? (total_cols - bj * 8u) : 0u;
    const uint8_t col_mask = (rem_cols >= 8u) ? 0xFFu : static_cast<uint8_t>((1u << rem_cols) - 1u);
    uint64_t mat = 0u;
    const uint32_t r_base = bi * 8u;
    const uint32_t r_lim = (r_base + 8u <= total_rows) ? 8u : (total_rows - r_base);
    for (uint32_t ri = 0u; ri < r_lim; ++ri) {
        const uint64_t* rw = rows_words + static_cast<size_t>(r_base + ri) * row_stride_words;
        const uint8_t mask = static_cast<uint8_t>((rw[word_idx] >> bit_shift) & col_mask);
        mat |= static_cast<uint64_t>(mask) << ((7u - ri) * 8u);
    }
    return mat;
}

struct BumpArena {
    uint8_t* base = nullptr;
    size_t   cap  = 0u;
    size_t   pos  = 0u;
    size_t   peak = 0u;

    void init(void* ptr, size_t bytes) noexcept {
        base = static_cast<uint8_t*>(ptr);
        cap  = bytes;
        pos  = 0u;
        peak = 0u;
    }

    size_t mark() const noexcept { return pos; }
    void rewind(size_t m) noexcept { pos = m; }
    size_t remaining() const noexcept { return (pos < cap) ? (cap - pos) : 0u; }

    void* alloc_bytes(size_t bytes) noexcept {
        if (bytes > SIZE_MAX - 63u) return nullptr;
        const size_t aligned = align_up_64(bytes);
        if (pos > cap || aligned > cap - pos) return nullptr;
        uint8_t* p = base + pos;
        pos += aligned;
        if (pos > peak) peak = pos;
        return p;
    }

    template <typename T>
    T* alloc(size_t count) noexcept {
        static_assert(!std::is_const_v<T> &&
                          std::is_trivially_default_constructible_v<T> &&
                          std::is_trivially_destructible_v<T>,
                      "BumpArena::alloc requires trivial non-const types");
        size_t bytes = 0u;
        if (!checked_mul_sz(count, sizeof(T), &bytes)) return nullptr;
        void* p = alloc_bytes(bytes);
        if (p == nullptr) return nullptr;
        if (bytes > 0u) {
            p = std::memmove(p, p, bytes);
        }
        return static_cast<T*>(p);
    }
};

struct AddrEntry {
    uintptr_t lo;
    uint32_t  idx;
    uint32_t  pad;
};

void heapsort_addr_entries(AddrEntry* a, size_t n) noexcept {
    if (n < 2u) return;
    auto sift_down = [&](size_t root, size_t end) noexcept {
        while (root * 2u + 1u < end) {
            size_t child = root * 2u + 1u;
            if (child + 1u < end && a[child].lo < a[child + 1u].lo) ++child;
            if (a[root].lo < a[child].lo) {
                const AddrEntry tmp = a[root];
                a[root] = a[child];
                a[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    };
    for (size_t start = n / 2u; start > 0u; --start) sift_down(start - 1u, n);
    for (size_t end = n; end > 1u; --end) {
        const AddrEntry tmp = a[0];
        a[0] = a[end - 1u];
        a[end - 1u] = tmp;
        sift_down(0u, end - 1u);
    }
}

void sort_addr_entries_fast(AddrEntry* a, size_t n, BumpArena* arena) noexcept {
    if (n < 2u) return;
    // Radix bucket counts are uint32_t; fall back to heapsort if n exceeds UINT32_MAX.
    if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
        if (n > static_cast<size_t>(UINT32_MAX)) {
            heapsort_addr_entries(a, n);
            return;
        }
    }
    if (n < 64u || arena == nullptr) {
        heapsort_addr_entries(a, n);
        return;
    }
    const size_t mark = arena->mark();
    AddrEntry* tmp = arena->alloc<AddrEntry>(n);
    if (tmp == nullptr) {
        heapsort_addr_entries(a, n);
        return;
    }
    const uintptr_t base0 = a[0].lo;
    uintptr_t diff_or = 0u;
    for (size_t i = 1u; i < n; ++i) diff_or |= (a[i].lo ^ base0);
    AddrEntry* src = a;
    AddrEntry* dst = tmp;
    uint32_t counts[256];
    for (uint32_t sh = 0u; sh < static_cast<uint32_t>(sizeof(uintptr_t) * 8u); sh += 8u) {
        if (((diff_or >> sh) & uintptr_t{0xFFu}) == 0u) continue;
        std::memset(counts, 0, sizeof(counts));
        for (size_t i = 0u; i < n; ++i) ++counts[(src[i].lo >> sh) & uintptr_t{0xFFu}];
        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint32_t c = counts[b];
            counts[b] = sum;
            sum += c;
        }
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t bucket = static_cast<uint32_t>((src[i].lo >> sh) & uintptr_t{0xFFu});
            dst[counts[bucket]++] = src[i];
        }
        AddrEntry* sw = src; src = dst; dst = sw;
    }
    if (src != a) std::memcpy(a, src, n * sizeof(AddrEntry));
    arena->rewind(mark);
}

// ============================================================================
// P32 Keys, 64-bit Lemire SipStreamBatch, and Exact CPython MT19937
// ============================================================================

struct P32Keys {
    PcPrfKeys pc;          // sup, chk, tag (+ use_ref_shake128)
    uint64_t  tri_k0;
    uint64_t  tri_k1;
};

void derive_p32_keys(const Options& opts, P32Keys* out) noexcept {
    std::memset(out, 0, sizeof(*out));
    out->pc.use_ref_shake128 = ((opts.flags & kFlagRefShake128) != 0u);
    if (out->pc.use_ref_shake128) return;

    const uint8_t zero_salt[32] = {};
    auto expand = [&](const char domain[17], uint64_t* k0, uint64_t* k1) noexcept {
        uint8_t info[37];
        std::memcpy(info, domain, 17u);
        store_le32(info + 17u, opts.profile);
        store_le32(info + 21u, opts.k);
        store_le64(info + 25u, opts.session_epoch);
        store_le32(info + 33u, opts.attempt);
        uint8_t okm[16];
        hkdf_sha256_expand_16(zero_salt, opts.code_seed, info, sizeof(info), okm);
        *k0 = load_le64(okm);
        *k1 = load_le64(okm + 8u);
    };
    expand("SERVAL-V2-PC-SUP", &out->pc.sup_k0, &out->pc.sup_k1);
    expand("SERVAL-V2-PC-CHK", &out->pc.chk_k0, &out->pc.chk_k1);
    expand("SERVAL-V2-PC-TAG", &out->pc.tag_k0, &out->pc.tag_k1);
    expand("SERVAL-V2-PC-TRI", &out->tri_k0,    &out->tri_k1);
}

// Exact 64-bit Lemire SipHash-2-4 counter stream matching oracle_s4b_p32.py:635-655.
struct P32SipStream {
    uint64_t k0;
    uint64_t k1;
    uint64_t ctr;
    const V2FountainKernelTable* kt;
    uint32_t pos;
    uint64_t buf[256];

    void init(uint64_t key0, uint64_t key1, const V2FountainKernelTable* table) noexcept {
        k0 = key0;
        k1 = key1;
        ctr = 0u;
        kt = table;
        pos = 256u;
    }

    uint64_t next_u64() noexcept {
        if (pos == 256u) {
            if (kt->siphash24_counter_batch != nullptr) {
                kt->siphash24_counter_batch(k0, k1, static_cast<uint64_t>(static_cast<uint32_t>(ctr)), buf, 256u);
                ctr += 256u;
            } else {
                uint64_t msgs[256];
                for (uint32_t i = 0u; i < 256u; ++i) {
                    msgs[i] = static_cast<uint64_t>(static_cast<uint32_t>(ctr + i));
                }
                ctr += 256u;
                kt->siphash24_batch(k0, k1, msgs, buf, 256u);
            }
            pos = 0u;
        }
        return buf[pos++];
    }

    static inline uint64_t mulhi_u64(uint64_t a, uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64u);
#else
        const uint64_t a_lo = a & 0xFFFFFFFFu;
        const uint64_t a_hi = a >> 32u;
        const uint64_t b_lo = b & 0xFFFFFFFFu;
        const uint64_t b_hi = b >> 32u;
        const uint64_t p0 = a_lo * b_lo;
        const uint64_t p1 = a_lo * b_hi;
        const uint64_t p2 = a_hi * b_lo;
        const uint64_t p3 = a_hi * b_hi;
        const uint64_t mid = (p0 >> 32u) + (p1 & 0xFFFFFFFFu) + (p2 & 0xFFFFFFFFu);
        return p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
#endif
    }

    uint32_t randbelow(uint32_t bound) noexcept {
        const uint64_t b = static_cast<uint64_t>(bound);
        for (;;) {
            const uint64_t x = next_u64();
            const uint64_t lo = x * b;
            if (lo < b) {
                const uint64_t thresh = (uint64_t{0u} - b) % b;
                if (lo < thresh) continue;
            }
            return static_cast<uint32_t>(mulhi_u64(x, b));
        }
    }

    uint32_t randbelow_pre(uint64_t b, uint64_t thresh) noexcept {
        for (;;) {
            const uint64_t x = next_u64();
            const uint64_t lo = x * b;
            if (lo < thresh) continue;
            return static_cast<uint32_t>(mulhi_u64(x, b));
        }
    }
};

// Exact CPython MT19937 for pack_2b:670-674 reference mode & Mhash verification.
struct P32PyMt19937 {
    static constexpr uint32_t N = 624u;
    static constexpr uint32_t M = 397u;
    uint32_t mt[N];
    uint32_t idx;

    void init_seed_u32(uint32_t seed) noexcept {
        mt[0] = 19650218u;
        for (uint32_t i = 1u; i < N; ++i) {
            mt[i] = 1812433253u * (mt[i - 1u] ^ (mt[i - 1u] >> 30u)) + i;
        }
        idx = N;
        uint32_t i = 1u;
        const uint32_t key = seed;
        for (uint32_t k = N; k > 0u; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1u] ^ (mt[i - 1u] >> 30u)) * 1664525u)) + key;
            ++i;
            if (i >= N) { mt[0] = mt[N - 1u]; i = 1u; }
        }
        for (uint32_t k = N - 1u; k > 0u; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1u] ^ (mt[i - 1u] >> 30u)) * 1566083941u)) - i;
            ++i;
            if (i >= N) { mt[0] = mt[N - 1u]; i = 1u; }
        }
        mt[0] = 0x80000000u;
    }

    uint32_t next_u32() noexcept {
        if (idx >= N) {
            for (uint32_t kk = 0u; kk < N - M; ++kk) {
                const uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1u] & 0x7FFFFFFFu);
                mt[kk] = mt[kk + M] ^ (y >> 1u) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
            }
            for (uint32_t kk = N - M; kk < N - 1u; ++kk) {
                const uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1u] & 0x7FFFFFFFu);
                mt[kk] = mt[kk + M - N] ^ (y >> 1u) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
            }
            const uint32_t y = (mt[N - 1u] & 0x80000000u) | (mt[0] & 0x7FFFFFFFu);
            mt[N - 1u] = mt[M - 1u] ^ (y >> 1u) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
            idx = 0u;
        }
        uint32_t y = mt[idx++];
        y ^= (y >> 11u);
        y ^= (y << 7u) & 0x9D2C5680u;
        y ^= (y << 15u) & 0xEFC60000u;
        y ^= (y >> 18u);
        return y;
    }

    uint32_t getrandbits_le32(uint32_t bits) noexcept {
        if (bits == 0u) return 0u;
        return next_u32() >> (32u - bits);
    }

    uint64_t getrandbits_64() noexcept {
        const uint64_t lo = next_u32();
        const uint64_t hi = next_u32();
        return lo | (hi << 32u);
    }

    uint32_t randbelow(uint32_t bound) noexcept {
        if (bound <= 1u) return 0u;
        const uint32_t bits = portable_bit_length64(bound);
        for (;;) {
            const uint32_t r = getrandbits_le32(bits);
            if (r < bound) return r;
        }
    }
};

// ============================================================================
// Binary Linear Algebra Helpers (GL(8,2) & q x q F2 Inversion)
// ============================================================================

inline bool is_invertible_f2_8x8_u64(uint64_t M) noexcept {
    if (((M - 0x0101010101010101ULL) & ~M & 0x8080808080808080ULL) != 0u) return false;
    for (uint32_t col = 0u; col < 7u; ++col) {
        const uint32_t sh = col * 8u;
        const uint64_t col_mask = (M >> col) & (0x0101010101010101ULL << sh);
        if (col_mask == 0u) return false;
        const uint32_t piv_sh = portable_ctz64(col_mask);
        const uint64_t pv = (M >> piv_sh) & 0xFFu;
        const uint64_t rc = (M >> sh) & 0xFFu;
        const uint64_t diff = pv ^ rc;
        M ^= (diff << sh) ^ (diff << piv_sh);
        const uint64_t elim = (M >> col) & (0x0101010101010101ULL << (sh + 8u));
        M ^= elim * pv;
    }
    return (M & 0x8000000000000000ULL) != 0u;
}

inline bool invert_f2_8x8_u64(uint64_t M, uint64_t* out_inv) noexcept {
    if (((M - 0x0101010101010101ULL) & ~M & 0x8080808080808080ULL) != 0u) return false;
    uint64_t Inv = 0x8040201008040201ULL;
    for (uint32_t col = 0u; col < 8u; ++col) {
        const uint32_t sh = col * 8u;
        const uint64_t col_mask = (M >> col) & (0x0101010101010101ULL << sh);
        if (col_mask == 0u) return false;
        const uint32_t piv_sh = portable_ctz64(col_mask);
        const uint64_t pv = (M >> piv_sh) & 0xFFu;
        const uint64_t rc = (M >> sh) & 0xFFu;
        const uint64_t diff = pv ^ rc;
        M ^= (diff << sh) ^ (diff << piv_sh);
        const uint64_t ipv = (Inv >> piv_sh) & 0xFFu;
        const uint64_t irc = (Inv >> sh) & 0xFFu;
        const uint64_t idiff = ipv ^ irc;
        Inv ^= (idiff << sh) ^ (idiff << piv_sh);
        const uint64_t elim = ((M >> col) & 0x0101010101010101ULL) & ~(uint64_t{1u} << sh);
        M ^= elim * pv;
        Inv ^= elim * ipv;
    }
    *out_inv = Inv;
    return true;
}

inline bool invert_f2_8x8(const uint8_t in_rows[8], uint8_t out_inv[8]) noexcept {
    uint64_t inv_u64 = 0u;
    if (!invert_f2_8x8_u64(load_le64(in_rows), &inv_u64)) return false;
    store_le64(out_inv, inv_u64);
    return true;
}

bool invert_f2_u64(const uint64_t* in_rows, uint32_t dim, uint64_t* out_inv) noexcept {
    if (dim == 0u) return true;
    if (dim > 64u) return false;
    uint64_t lhs[64];
    uint64_t rhs[64];
    for (uint32_t i = 0u; i < dim; ++i) {
        lhs[i] = in_rows[i];
        rhs[i] = uint64_t{1u} << i;
    }
    for (uint32_t col = 0u; col < dim; ++col) {
        uint32_t piv = dim;
        for (uint32_t r = col; r < dim; ++r) {
            if (((lhs[r] >> col) & 1u) != 0u) { piv = r; break; }
        }
        if (piv == dim) return false;
        if (piv != col) {
            uint64_t t = lhs[col]; lhs[col] = lhs[piv]; lhs[piv] = t;
            t = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = t;
        }
        for (uint32_t r = 0u; r < dim; ++r) {
            if (r != col && (((lhs[r] >> col) & 1u) != 0u)) {
                lhs[r] ^= lhs[col];
                rhs[r] ^= rhs[col];
            }
        }
    }
    for (uint32_t i = 0u; i < dim; ++i) out_inv[i] = rhs[i];
    return true;
}

// ============================================================================
// Toeplitz T & Systematic Support Evaluators (Zero PQT/R_mat Storage in Decoder!)
// ============================================================================

inline uint32_t p32_raw_toe_at(const uint64_t* xi_words, uint32_t pos) noexcept {
    const uint32_t w = pos >> 6u;
    const uint32_t b = pos & 63u;
    const uint64_t lo = xi_words[w];
    const uint64_t hi = xi_words[w + 1u];
    return static_cast<uint32_t>((b == 0u) ? lo : ((lo >> b) | (hi << (64u - b))));
}

inline uint32_t p32_raw_qtoe_at(const uint64_t* xi_words, uint32_t pos) noexcept {
    const uint32_t t = p32_raw_toe_at(xi_words, pos);
    return (pos >= 8u) ? (t ^ p32_raw_toe_at(xi_words, pos - 8u)) : t;
}

inline uint32_t p32_toe_at(const uint64_t* xi_words, uint32_t pos) noexcept {
    return bitrev32(p32_raw_toe_at(xi_words, pos));
}

inline uint32_t p32_qtoe_at(const uint64_t* xi_words, uint32_t pos) noexcept {
    return bitrev32(p32_raw_qtoe_at(xi_words, pos));
}

inline uint32_t p32_pqt_at(const uint64_t* xi_words, const uint16_t* P0, uint32_t row) noexcept {
    return p32_qtoe_at(xi_words, P0[row]);
}

// Fast active-leaf extractor for peeling: skips Toeplitz T/bitrev32/r_mask completely because
// all 32 Z_J columns [J .. J+31] are permanently pre-inactivated (>= init_inact_lo)!
inline uint32_t p32_sys_active_leaves(const uint16_t* L,
                                      const uint16_t* P0,
                                      uint32_t blk_base,
                                      uint8_t gmask_in,
                                      uint32_t init_inact_lo,
                                      uint16_t out_leaves[16]) noexcept {
    uint32_t gmask = gmask_in;
    uint32_t leaf_cnt = 0u;
    while (gmask != 0u) {
        const uint32_t bit_j = portable_ctz64(gmask);
        gmask &= (gmask - 1u);
        const uint32_t pos = P0[blk_base + bit_j];
        const uint16_t c0 = L[pos];
        if (c0 < init_inact_lo) {
            bool found = false;
            for (uint32_t t = 0u; t < leaf_cnt; ++t) {
                if (out_leaves[t] == c0) {
                    out_leaves[t] = out_leaves[--leaf_cnt];
                    found = true;
                    break;
                }
            }
            if (!found) out_leaves[leaf_cnt++] = c0;
        }
        if (pos >= 8u) {
            const uint16_t c1 = L[pos - 8u];
            if (c1 < init_inact_lo) {
                bool found1 = false;
                for (uint32_t t = 0u; t < leaf_cnt; ++t) {
                    if (out_leaves[t] == c1) {
                        out_leaves[t] = out_leaves[--leaf_cnt];
                        found1 = true;
                        break;
                    }
                }
                if (!found1) out_leaves[leaf_cnt++] = c1;
            }
        }
    }
    return leaf_cnt;
}

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
inline uint32_t p32_sys_support_mask(const uint16_t* L,
                                     const uint16_t* P0,
                                     const uint64_t* xi_words,
                                     uint32_t J,
                                     uint32_t blk_base,
                                     uint8_t gmask_in,
                                     uint16_t out_cols[48]) noexcept {
    uint32_t gmask = gmask_in;
    uint16_t leaves[16];
    uint32_t leaf_cnt = 0u;
    uint32_t r_mask = 0u;

    while (gmask != 0u) {
        const uint32_t bit_j = portable_ctz64(gmask);
        gmask &= (gmask - 1u);
        const uint32_t row_idx = blk_base + bit_j;
        const uint32_t pos = P0[row_idx];
        r_mask ^= p32_qtoe_at(xi_words, pos);

        const uint16_t c0 = L[pos];
        bool found = false;
        for (uint32_t t = 0u; t < leaf_cnt; ++t) {
            if (leaves[t] == c0) {
                leaves[t] = leaves[--leaf_cnt];
                found = true;
                break;
            }
        }
        if (!found) leaves[leaf_cnt++] = c0;

        if (pos >= 8u) {
            const uint16_t c1 = L[pos - 8u];
            bool found1 = false;
            for (uint32_t t = 0u; t < leaf_cnt; ++t) {
                if (leaves[t] == c1) {
                    leaves[t] = leaves[--leaf_cnt];
                    found1 = true;
                    break;
                }
            }
            if (!found1) leaves[leaf_cnt++] = c1;
        }
    }

    // Insertion-sort leaf columns ascending (exact match to sorted(active_set)!)
    for (uint32_t a = 1u; a < leaf_cnt; ++a) {
        const uint16_t key = leaves[a];
        uint32_t b = a;
        while (b > 0u && leaves[b - 1u] > key) {
            leaves[b] = leaves[b - 1u];
            --b;
        }
        leaves[b] = key;
    }

    uint32_t out_len = 0u;
    for (uint32_t t = 0u; t < leaf_cnt; ++t) out_cols[out_len++] = leaves[t];
    while (r_mask != 0u) {
        const uint32_t u = portable_ctz64(r_mask);
        r_mask &= (r_mask - 1u);
        out_cols[out_len++] = static_cast<uint16_t>(J + u);
    }
    return out_len;
}
#endif

// ============================================================================
// P32 Precode + 64-bit Latin/Triple Tags + Grounded Spanning Forest H_C
// ============================================================================

using ForestOrderEntry = P32ForestEdge;

struct GroundedForest {
    uint16_t* L;               // [k]
    ForestOrderEntry* order;   // [s - q]
    uint32_t  order_len;       // s - q
    uint32_t  q_ungrounded;    // <= 64
    uint16_t  D_cols[64];
    uint64_t  M_inv[64];
    uint8_t*  root_num;        // [s]: 0..q-1 if ungrounded, 0xFF if grounded
    uint32_t* d_col_adj_off;   // [q + 1] (only for D_cols!)
    uint16_t* d_col_adj_rows;  // [<= q * 8]
    uint32_t* non_c_off;       // [s + 1]
    uint16_t* non_c_cols;      // [e_h_non_c]
    uint32_t  e_h_non_c;
};

int32_t build_p32_precode_and_tags(const PcParams& pm,
                                   const P32Keys& keys,
                                   const V2FountainKernelTable& kt,
                                   uint32_t* pre_off,
                                   uint16_t* pre_cols,
                                   uint32_t* out_nnz,
                                   uint8_t* tag_coords_packed,  // [2*n] if dim==2, [3*n] if dim==3
                                   uint64_t* tag_R,             // [3 * tag_m]
                                   BumpArena* arena) noexcept {
    const uint32_t n = pm.n;
    const uint32_t s = pm.s;
    const uint32_t m = pm.tag_m;
    const uint32_t m3 = 3u * m;
    const uint32_t max_d = pm.c0 + pm.c1;

    const size_t mark = arena->mark();
    uint8_t*  col_deg  = arena->alloc<uint8_t>(n);
    uint16_t* col_rows = arena->alloc<uint16_t>(static_cast<size_t>(n) * max_d);
    uint32_t* row_deg  = arena->alloc<uint32_t>(s);
    uint32_t* row_cur  = arena->alloc<uint32_t>(s);
    if (!col_deg || !col_rows || !row_deg || !row_cur) {
        arena->rewind(mark);
        return kStatusWorkspaceTooSmall;
    }
    std::memset(row_deg, 0, static_cast<size_t>(s) * sizeof(uint32_t));

    if (keys.pc.use_ref_shake128) {
        P32PyMt19937 rng;
        rng.init_seed_u32(90210u + 311u * pm.k);
        for (uint32_t i = 0u; i < n; ++i) (void)rng.getrandbits_64();
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t extra = portable_popcount32(rng.getrandbits_le32(pm.c1));
            const uint32_t draws = pm.c0 + extra;
            uint16_t chosen[8];
            uint32_t cnt = 0u;
            for (uint32_t t = 0u; t < draws; ++t) {
                const uint16_t r = static_cast<uint16_t>(rng.randbelow(s));
                bool rem = false;
                for (uint32_t p = 0u; p < cnt; ++p) {
                    if (chosen[p] == r) { chosen[p] = chosen[--cnt]; rem = true; break; }
                }
                if (!rem) chosen[cnt++] = r;
            }
            col_deg[i] = static_cast<uint8_t>(cnt);
            for (uint32_t p = 0u; p < cnt; ++p) {
                col_rows[static_cast<size_t>(i) * max_d + p] = chosen[p];
                row_deg[chosen[p]] += 1u;
            }
        }
    } else {
        P32SipStream rng;
        rng.init(keys.pc.chk_k0, keys.pc.chk_k1, &kt);
        const uint32_t c1_mask = (uint32_t{1u} << pm.c1) - 1u;
        const uint64_t s64 = static_cast<uint64_t>(s);
        const uint64_t s_thresh = (uint64_t{0u} - s64) % s64;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t extra = portable_popcount32(static_cast<uint32_t>(rng.next_u64()) & c1_mask);
            const uint32_t draws = pm.c0 + extra;
            uint16_t chosen[8];
            uint32_t cnt = 0u;
            for (uint32_t t = 0u; t < draws; ++t) {
                const uint16_t r = static_cast<uint16_t>(rng.randbelow_pre(s64, s_thresh));
                bool rem = false;
                for (uint32_t p = 0u; p < cnt; ++p) {
                    if (chosen[p] == r) { chosen[p] = chosen[--cnt]; rem = true; break; }
                }
                if (!rem) chosen[cnt++] = r;
            }
            col_deg[i] = static_cast<uint8_t>(cnt);
            for (uint32_t p = 0u; p < cnt; ++p) {
                col_rows[static_cast<size_t>(i) * max_d + p] = chosen[p];
                row_deg[chosen[p]] += 1u;
            }
        }
    }

    uint32_t total_nnz = 0u;
    for (uint32_t r = 0u; r < s; ++r) {
        pre_off[r] = total_nnz;
        row_cur[r] = total_nnz;
        total_nnz += row_deg[r];
    }
    pre_off[s] = total_nnz;
    *out_nnz = total_nnz;

    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t cnt = col_deg[i];
        for (uint32_t p = 0u; p < cnt; ++p) {
            const uint16_t r = col_rows[static_cast<size_t>(i) * max_d + p];
            pre_cols[row_cur[r]++] = static_cast<uint16_t>(i);
        }
    }

    arena->rewind(mark);

    // Pass 2: 64-bit Latin / Triple heavy tags
    if (keys.pc.use_ref_shake128) {
        P32PyMt19937 rng;
        rng.init_seed_u32(5053u * pm.k + 90210u);
        for (uint32_t i = 0u; i < m3; ++i) tag_R[i] = rng.getrandbits_64();

        if (pm.tag_dim == 2u) {
            const uint32_t pop = m * m;
            if (pm.k == 4096u) {
                uint16_t* pool = arena->alloc<uint16_t>(pop);
                if (!pool) { arena->rewind(mark); return kStatusWorkspaceTooSmall; }
                for (uint32_t i = 0u; i < pop; ++i) pool[i] = static_cast<uint16_t>(i);
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint32_t j = rng.randbelow(pop - i);
                    const uint32_t x = pool[j];
                    pool[j] = pool[pop - i - 1u];
                    const uint32_t r0 = x / m;
                    const uint32_t r1 = x - r0 * m;
                    tag_coords_packed[static_cast<size_t>(i) * 2u + 0u] = static_cast<uint8_t>(r0);
                    tag_coords_packed[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint8_t>(r1);
                }
            } else {
                const size_t bits_bytes = (static_cast<size_t>(pop) + 7u) / 8u;
                uint8_t* seen = arena->alloc<uint8_t>(bits_bytes);
                if (!seen) { arena->rewind(mark); return kStatusWorkspaceTooSmall; }
                std::memset(seen, 0, bits_bytes);
                for (uint32_t i = 0u; i < n; ++i) {
                    uint32_t x = rng.randbelow(pop);
                    while ((seen[x >> 3u] & (uint8_t{1u} << (x & 7u))) != 0u) x = rng.randbelow(pop);
                    seen[x >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (x & 7u));
                    const uint32_t r0 = x / m;
                    const uint32_t r1 = x - r0 * m;
                    tag_coords_packed[static_cast<size_t>(i) * 2u + 0u] = static_cast<uint8_t>(r0);
                    tag_coords_packed[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint8_t>(r1);
                }
            }
        } else {
            const uint32_t pop = m * m * m;
            const size_t bits_bytes = (static_cast<size_t>(pop) + 7u) / 8u;
            uint8_t* seen = arena->alloc<uint8_t>(bits_bytes);
            if (!seen) { arena->rewind(mark); return kStatusWorkspaceTooSmall; }
            std::memset(seen, 0, bits_bytes);
            for (uint32_t i = 0u; i < n; ++i) {
                uint32_t x = rng.randbelow(pop);
                while ((seen[x >> 3u] & (uint8_t{1u} << (x & 7u))) != 0u) x = rng.randbelow(pop);
                seen[x >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (x & 7u));
                const uint32_t c0 = x / (m * m);
                const uint32_t rem = x - c0 * (m * m);
                const uint32_t c1 = rem / m;
                const uint32_t c2 = rem - c1 * m;
                tag_coords_packed[static_cast<size_t>(i) * 3u + 0u] = static_cast<uint8_t>(c0);
                tag_coords_packed[static_cast<size_t>(i) * 3u + 1u] = static_cast<uint8_t>(c1);
                tag_coords_packed[static_cast<size_t>(i) * 3u + 2u] = static_cast<uint8_t>(c2);
            }
        }
    } else {
        P32SipStream rng;
        rng.init(keys.pc.tag_k0, keys.pc.tag_k1, &kt);
        for (uint32_t i = 0u; i < m3; ++i) tag_R[i] = rng.next_u64();

        if (pm.tag_dim == 2u) {
            const uint32_t pop = m * m;
            uint16_t* pool = arena->alloc<uint16_t>(pop);
            if (!pool) { arena->rewind(mark); return kStatusWorkspaceTooSmall; }
            for (uint32_t i = 0u; i < pop; ++i) pool[i] = static_cast<uint16_t>(i);
            // Exact forward swap matching oracle_s4b_p32.py:686-689!
            const uint32_t m_recip = (m == 67u) ? 62603u : ((m == 87u) ? 48211u : 0u);
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t j = i + rng.randbelow(pop - i);
                const uint16_t tmp = pool[i];
                pool[i] = pool[j];
                pool[j] = tmp;
                const uint32_t x = pool[i];
                const uint32_t r0 = (m_recip != 0u) ? ((x * m_recip) >> 22u) : (x / m);
                const uint32_t r1 = x - r0 * m;
                tag_coords_packed[static_cast<size_t>(i) * 2u + 0u] = static_cast<uint8_t>(r0);
                tag_coords_packed[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint8_t>(r1);
            }
        } else {
            const uint32_t pop = m * m * m;
            const size_t bits_bytes = (static_cast<size_t>(pop) + 7u) / 8u;
            uint8_t* seen = arena->alloc<uint8_t>(bits_bytes);
            if (!seen) { arena->rewind(mark); return kStatusWorkspaceTooSmall; }
            std::memset(seen, 0, bits_bytes);
            const uint64_t pop64 = static_cast<uint64_t>(pop);
            const uint64_t pop_thresh = (uint64_t{0u} - pop64) % pop64;
            for (uint32_t i = 0u; i < n; ++i) {
                uint32_t x = rng.randbelow_pre(pop64, pop_thresh);
                while ((seen[x >> 3u] & (uint8_t{1u} << (x & 7u))) != 0u) x = rng.randbelow_pre(pop64, pop_thresh);
                seen[x >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (x & 7u));
                uint32_t c0, rem, c1, c2;
                if (m == 80u) {
                    c0 = ((x >> 8u) * 2622u) >> 16u;
                    rem = x - c0 * 6400u;
                    c1 = ((rem >> 4u) * 13108u) >> 16u;
                    c2 = rem - c1 * 80u;
                } else {
                    c0 = x / (m * m);
                    rem = x - c0 * (m * m);
                    c1 = rem / m;
                    c2 = rem - c1 * m;
                }
                tag_coords_packed[static_cast<size_t>(i) * 3u + 0u] = static_cast<uint8_t>(c0);
                tag_coords_packed[static_cast<size_t>(i) * 3u + 1u] = static_cast<uint8_t>(c1);
                tag_coords_packed[static_cast<size_t>(i) * 3u + 2u] = static_cast<uint8_t>(c2);
            }
        }
    }

    arena->rewind(mark);
    return kStatusOk;
}

inline uint64_t eval_p32_tag64(const PcParams& pm,
                               uint32_t col,
                               const uint8_t* tag_coords_packed,
                               const uint64_t* tag_R) noexcept {
    const uint32_t m = pm.tag_m;
    if (pm.tag_dim == 2u) {
        const uint32_t r0 = tag_coords_packed[static_cast<size_t>(col) * 2u + 0u];
        const uint32_t r1 = tag_coords_packed[static_cast<size_t>(col) * 2u + 1u];
        uint32_t r2 = r0 + r1;
        if (r2 >= m) r2 -= m;
        return tag_R[r0] ^ tag_R[m + r1] ^ tag_R[2u * m + r2];
    } else {
        const uint32_t r0 = tag_coords_packed[static_cast<size_t>(col) * 3u + 0u];
        const uint32_t r1 = tag_coords_packed[static_cast<size_t>(col) * 3u + 1u];
        const uint32_t r2 = tag_coords_packed[static_cast<size_t>(col) * 3u + 2u];
        return tag_R[r0] ^ tag_R[m + r1] ^ tag_R[2u * m + r2];
    }
}

// Build grounded spanning forest H_C on columns [0 .. n - 33] (oracle_s4b_p32.py:250-394).
// If want_encoder_tables == false (decoder mode), ONLY populates out->L (caller-allocated [k])!
// If want_encoder_tables == true (encoder mode), allocates persistent order/root_num/d_col_adj/non_c in arena!
bool build_p32_grounded_forest(const PcParams& pm,
                               const uint32_t* pre_off,
                               const uint16_t* pre_cols,
                               bool want_encoder_tables,
                               uint16_t* L_out,
                               BumpArena* arena,
                               GroundedForest* out) noexcept {
    const uint32_t n = pm.n;
    const uint32_t s = pm.s;
    const uint32_t k = pm.k;
    const uint32_t J = n - kP32H;
    const uint32_t pre_nnz = pre_off[s];

    out->order_len = 0u;
    out->q_ungrounded = 0u;
    out->e_h_non_c = 0u;
    std::memset(out->D_cols, 0, sizeof(out->D_cols));
    std::memset(out->M_inv, 0, sizeof(out->M_inv));
    out->L = L_out;

    // Use caller-provided persistent encoder forest buffers when available, else allocate.
    if (want_encoder_tables) {
        if (!out->order)          out->order          = arena->alloc<ForestOrderEntry>(s);
        if (!out->root_num)       out->root_num       = arena->alloc<uint8_t>(s);
        if (!out->d_col_adj_off)  out->d_col_adj_off  = arena->alloc<uint32_t>(65u);
        if (!out->d_col_adj_rows) out->d_col_adj_rows = arena->alloc<uint16_t>(64u * (pm.c0 + pm.c1));
        if (!out->non_c_off)      out->non_c_off      = arena->alloc<uint32_t>(s + 1u);
        if (!out->non_c_cols)     out->non_c_cols     = arena->alloc<uint16_t>(pre_nnz > 0u ? pre_nnz : 1u);
        if (!out->order || !out->root_num || !out->d_col_adj_off ||
            !out->d_col_adj_rows || !out->non_c_off || !out->non_c_cols) {
            return false;
        }
    }

    const size_t tmp_mark = arena->mark();
    uint32_t* col_off  = arena->alloc<uint32_t>(static_cast<size_t>(n) + 1u);
    uint32_t* col_cur  = arena->alloc<uint32_t>(n);
    uint16_t* col_rows = arena->alloc<uint16_t>(pre_nnz > 0u ? pre_nnz : 1u);
    uint16_t* dsu      = arena->alloc<uint16_t>(s + 1u);
    uint8_t*  is_C     = arena->alloc<uint8_t>(n);
    // Undirected forest adjacency: at most s edges -> 2*s directed half-edges
    uint16_t* e_head   = want_encoder_tables ? arena->alloc<uint16_t>(s + 1u) : nullptr;
    uint16_t* e_to     = want_encoder_tables ? arena->alloc<uint16_t>(2u * s + 2u) : nullptr;
    uint16_t* e_col    = want_encoder_tables ? arena->alloc<uint16_t>(2u * s + 2u) : nullptr;
    uint16_t* e_next   = want_encoder_tables ? arena->alloc<uint16_t>(2u * s + 2u) : nullptr;
    uint16_t* e_tail   = want_encoder_tables ? arena->alloc<uint16_t>(s + 1u) : nullptr;
    uint16_t* bfs_v    = want_encoder_tables ? arena->alloc<uint16_t>(s + 1u) : nullptr;
    uint16_t* bfs_par  = want_encoder_tables ? arena->alloc<uint16_t>(s + 1u) : nullptr;
    if (!col_off || !col_cur || !col_rows || !dsu || !is_C ||
        (want_encoder_tables && (!e_head || !e_to || !e_col || !e_next || !e_tail || !bfs_v || !bfs_par))) {
        arena->rewind(tmp_mark);
        return false;
    }

    std::memset(col_cur, 0, static_cast<size_t>(n) * sizeof(uint32_t));
    for (uint32_t idx = 0u; idx < pre_nnz; ++idx) {
        col_cur[pre_cols[idx]] += 1u;
    }
    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < n; ++c) {
        col_off[c] = acc;
        const uint32_t d = col_cur[c];
        col_cur[c] = acc;
        acc += d;
    }
    col_off[n] = acc;
    for (uint32_t r = 0u; r < s; ++r) {
        for (uint32_t idx = pre_off[r]; idx < pre_off[r + 1u]; ++idx) {
            col_rows[col_cur[pre_cols[idx]]++] = static_cast<uint16_t>(r);
        }
    }

    for (uint32_t i = 0u; i <= s; ++i) dsu[i] = static_cast<uint16_t>(i);
    std::memset(is_C, 0, n);
    constexpr uint16_t kEnd = 0xFFFFu;
    if (want_encoder_tables) {
        for (uint32_t i = 0u; i <= s; ++i) { e_head[i] = kEnd; e_tail[i] = kEnd; }
    }
    uint32_t edge_top = 0u;

    auto root = [&](uint32_t i) noexcept -> uint32_t {
        while (dsu[i] != i) {
            dsu[i] = dsu[dsu[i]];
            i = dsu[i];
        }
        return i;
    };

    auto add_edge = [&](uint32_t u, uint32_t v, uint16_t col_j) noexcept {
        if (!want_encoder_tables) return;
        const uint16_t idx = static_cast<uint16_t>(edge_top++);
        e_to[idx] = static_cast<uint16_t>(v);
        e_col[idx] = col_j;
        e_next[idx] = kEnd;
        if (e_tail[u] == kEnd) {
            e_head[u] = idx;
            e_tail[u] = idx;
        } else {
            e_next[e_tail[u]] = idx;
            e_tail[u] = idx;
        }
    };

    uint32_t chosen_cnt = 0u;
    for (uint32_t d = 1u; d <= 2u; ++d) {
        for (uint32_t j = 0u; j < J; ++j) {
            const uint32_t beg = col_off[j];
            const uint32_t deg = col_off[j + 1u] - beg;
            if (deg != d) continue;
            const uint32_t x = col_rows[beg];
            const uint32_t y = (d == 1u) ? s : col_rows[beg + 1u];
            const uint32_t rx = root(x);
            const uint32_t ry = root(y);
            if (rx != ry) {
                dsu[rx] = static_cast<uint16_t>(ry);
                is_C[j] = 1u;
                ++chosen_cnt;
                add_edge(x, y, static_cast<uint16_t>(j));
                add_edge(y, x, static_cast<uint16_t>(j));
            }
        }
    }

    const uint32_t r_ground = root(s);
    uint16_t un_roots[64];
    uint32_t q = 0u;
    for (uint32_t i = 0u; i <= s; ++i) {
        if (root(i) == i && i != r_ground) {
            if (q >= 64u) { arena->rewind(tmp_mark); return false; }
            un_roots[q++] = static_cast<uint16_t>(i);
        }
    }
    out->q_ungrounded = q;

    // Map each check i in 0..s-1 -> ungrounded index 0..q-1 or 0xFF
    uint8_t* rnum = want_encoder_tables ? out->root_num : arena->alloc<uint8_t>(s);
    if (!rnum) { arena->rewind(tmp_mark); return false; }
    for (uint32_t i = 0u; i < s; ++i) {
        const uint32_t ri = root(i);
        uint8_t code = 0xFFu;
        if (ri != r_ground) {
            for (uint32_t u = 0u; u < q; ++u) {
                if (un_roots[u] == ri) { code = static_cast<uint8_t>(u); break; }
            }
        }
        rnum[i] = code;
    }

    if (q > 0u) {
        uint64_t q_cols[64];
        uint64_t basis[64];
        uint8_t  has_basis[64];
        std::memset(has_basis, 0, sizeof(has_basis));
        uint32_t found = 0u;

        for (uint32_t j = 0u; j < J && found < q; ++j) {
            const uint32_t beg = col_off[j];
            const uint32_t end = col_off[j + 1u];
            if (end - beg <= 2u) continue;
            uint64_t x = 0u;
            for (uint32_t idx = beg; idx < end; ++idx) {
                const uint8_t u = rnum[col_rows[idx]];
                if (u != 0xFFu) x ^= (uint64_t{1u} << u);
            }
            uint64_t y = x;
            while (y != 0u) {
                const uint32_t pb = portable_bit_length64(y) - 1u;
                if (has_basis[pb] == 0u) {
                    has_basis[pb] = 1u;
                    basis[pb] = y;
                    q_cols[found] = x;
                    out->D_cols[found] = static_cast<uint16_t>(j);
                    is_C[j] = 1u;
                    ++found;
                    break;
                }
                y ^= basis[pb];
            }
        }
        if (found != q) { arena->rewind(tmp_mark); return false; }

        if (want_encoder_tables) {
            uint64_t m_rows[64];
            for (uint32_t r = 0u; r < q; ++r) {
                uint64_t row_mask = 0u;
                for (uint32_t c = 0u; c < q; ++c) {
                    if (((q_cols[c] >> r) & 1u) != 0u) row_mask |= (uint64_t{1u} << c);
                }
                m_rows[r] = row_mask;
            }
            if (!invert_f2_u64(m_rows, q, out->M_inv)) {
                arena->rewind(tmp_mark);
                return false;
            }
            uint32_t d_pos = 0u;
            for (uint32_t di = 0u; di < q; ++di) {
                out->d_col_adj_off[di] = d_pos;
                const uint32_t j = out->D_cols[di];
                for (uint32_t idx = col_off[j]; idx < col_off[j + 1u]; ++idx) {
                    out->d_col_adj_rows[d_pos++] = col_rows[idx];
                }
            }
            out->d_col_adj_off[q] = d_pos;
        }
    }

    if (chosen_cnt + q != s) {
        arena->rewind(tmp_mark);
        return false;
    }

    uint32_t l_cnt = 0u;
    for (uint32_t j = 0u; j < J; ++j) {
        if (is_C[j] == 0u) {
            L_out[l_cnt++] = static_cast<uint16_t>(j);
        }
    }
    if (l_cnt != k) {
        arena->rewind(tmp_mark);
        return false;
    }

    if (want_encoder_tables) {
        // BFS from rr = [s] + un_roots in exact append order (oracle_s4b_p32.py:315-323)
        uint32_t ord_top = 0u;
        for (uint32_t ri = 0u; ri <= q; ++ri) {
            const uint16_t e_root = (ri == 0u) ? static_cast<uint16_t>(s) : un_roots[ri - 1u];
            uint32_t qh = 0u, qt = 0u;
            bfs_v[qt] = e_root;
            bfs_par[qt] = kEnd;
            ++qt;
            while (qh < qt) {
                const uint16_t v = bfs_v[qh];
                const uint16_t par = bfs_par[qh];
                ++qh;
                for (uint16_t ei = e_head[v]; ei != kEnd; ei = e_next[ei]) {
                    const uint16_t t = e_to[ei];
                    if (t != par) {
                        out->order[ord_top++] = ForestOrderEntry{t, v, e_col[ei]};
                        bfs_v[qt] = t;
                        bfs_par[qt] = v;
                        ++qt;
                    }
                }
            }
        }
        out->order_len = ord_top;

        // Build non-C check CSR
        uint32_t nc_pos = 0u;
        for (uint32_t r = 0u; r < s; ++r) {
            out->non_c_off[r] = nc_pos;
            for (uint32_t idx = pre_off[r]; idx < pre_off[r + 1u]; ++idx) {
                const uint16_t c = pre_cols[idx];
                if (is_C[c] == 0u) {
                    out->non_c_cols[nc_pos++] = c;
                }
            }
        }
        out->non_c_off[s] = nc_pos;
        out->e_h_non_c = nc_pos;
    }

    arena->rewind(tmp_mark);
    return true;
}

void complete_forest_u32(const PcParams& pm,
                         const GroundedForest& f,
                         uint32_t* z,
                         uint32_t* B_tmp) noexcept {
    const uint32_t s = pm.s;
    for (uint32_t r = 0u; r < s; ++r) {
        uint32_t acc = 0u;
        for (uint32_t idx = f.non_c_off[r]; idx < f.non_c_off[r + 1u]; ++idx) {
            acc ^= z[f.non_c_cols[idx]];
        }
        B_tmp[r] = acc;
    }
    B_tmp[s] = 0u;

    const uint32_t q = f.q_ungrounded;
    if (q > 0u) {
        uint32_t b_vec[64];
        for (uint32_t u = 0u; u < q; ++u) b_vec[u] = 0u;
        for (uint32_t r = 0u; r < s; ++r) {
            const uint8_t rn = f.root_num[r];
            if (rn != 0xFFu) b_vec[rn] ^= B_tmp[r];
        }
        for (uint32_t di = 0u; di < q; ++di) {
            uint32_t val = 0u;
            uint64_t mask = f.M_inv[di];
            while (mask != 0u) {
                const uint32_t u = portable_ctz64(mask);
                mask &= (mask - 1u);
                val ^= b_vec[u];
            }
            const uint16_t j = f.D_cols[di];
            z[j] = val;
            for (uint32_t idx = f.d_col_adj_off[di]; idx < f.d_col_adj_off[di + 1u]; ++idx) {
                B_tmp[f.d_col_adj_rows[idx]] ^= val;
            }
        }
    }

    for (uint32_t idx = f.order_len; idx > 0u; --idx) {
        const ForestOrderEntry& e = f.order[idx - 1u];
        const uint32_t val = B_tmp[e.child];
        z[e.col] = val;
        B_tmp[e.parent] ^= val;
    }
}

bool transpose_propagate_tags_64(const PcParams& pm,
                                 const GroundedForest& f,
                                 const uint8_t* tag_coords_packed,
                                 const uint64_t* tag_R,
                                 uint64_t* U_L_out,
                                 BumpArena* arena) noexcept {
    const uint32_t s = pm.s;
    const uint32_t k = pm.k;
    const uint32_t n = pm.n;
    const size_t mark = arena->mark();
    uint64_t* B_adj = arena->alloc<uint64_t>(s + 1u);
    uint16_t* L_pos = arena->alloc<uint16_t>(n);
    if (!B_adj || !L_pos) { arena->rewind(mark); return false; }

    std::memset(B_adj, 0, static_cast<size_t>(s + 1u) * sizeof(uint64_t));
    for (uint32_t idx = 0u; idx < f.order_len; ++idx) {
        const ForestOrderEntry& e = f.order[idx];
        B_adj[e.child] ^= eval_p32_tag64(pm, e.col, tag_coords_packed, tag_R) ^ B_adj[e.parent];
    }

    const uint32_t q = f.q_ungrounded;
    if (q > 0u) {
        uint64_t d_adj[64];
        for (uint32_t di = 0u; di < q; ++di) {
            uint64_t v = eval_p32_tag64(pm, f.D_cols[di], tag_coords_packed, tag_R);
            for (uint32_t idx = f.d_col_adj_off[di]; idx < f.d_col_adj_off[di + 1u]; ++idx) {
                v ^= B_adj[f.d_col_adj_rows[idx]];
            }
            d_adj[di] = v;
        }
        uint64_t b_adj[64];
        for (uint32_t u = 0u; u < q; ++u) {
            uint64_t acc = 0u;
            for (uint32_t v = 0u; v < q; ++v) {
                if (((f.M_inv[v] >> u) & 1u) != 0u) acc ^= d_adj[v];
            }
            b_adj[u] = acc;
        }
        for (uint32_t r = 0u; r < s; ++r) {
            const uint8_t rn = f.root_num[r];
            if (rn != 0xFFu) B_adj[r] ^= b_adj[rn];
        }
    }

    for (uint32_t c = 0u; c < n; ++c) L_pos[c] = 0xFFFFu;
    for (uint32_t i = 0u; i < k; ++i) {
        const uint16_t l_col = f.L[i];
        L_pos[l_col] = static_cast<uint16_t>(i);
        U_L_out[i] = eval_p32_tag64(pm, l_col, tag_coords_packed, tag_R);
    }
    for (uint32_t r = 0u; r < s; ++r) {
        const uint64_t bi = B_adj[r];
        if (bi == 0u) continue;
        for (uint32_t idx = f.non_c_off[r]; idx < f.non_c_off[r + 1u]; ++idx) {
            const uint16_t pos = L_pos[f.non_c_cols[idx]];
            if (pos != 0xFFFFu) U_L_out[pos] ^= bi;
        }
    }
    arena->rewind(mark);
    return true;
}

// Generate systematic transform (P0, G_blocks, G_inv_blocks, xi_words) matching oracle_s4b_p32.py.
void build_p32_systematic_transform(const PcParams& pm,
                                    const P32Keys& keys,
                                    const V2FountainKernelTable& kt,
                                    uint16_t* P0_out,
                                    uint8_t* G_out,      // nullable if caller only needs G_inv
                                    uint8_t* G_inv_out,  // nullable if caller only needs G
                                    uint64_t* xi_out) noexcept {
    const uint32_t k = pm.k;
    const uint32_t num_xi_words = (k + 31u + 63u) / 64u;
    for (uint32_t i = 0u; i < k; ++i) P0_out[i] = static_cast<uint16_t>(i);

    if (keys.pc.use_ref_shake128) {
        const uint32_t seed = (k == 1024u) ? 96197u : ((k == 4096u) ? 99269u : 111557u);
        P32PyMt19937 rng;
        rng.init_seed_u32(seed);
        for (uint32_t i = k - 1u; i > 0u; --i) {
            const uint32_t j = rng.randbelow(i + 1u);
            const uint16_t t = P0_out[i]; P0_out[i] = P0_out[j]; P0_out[j] = t;
        }
        for (uint32_t b = 0u; b < k / 8u; ++b) {
            uint8_t u[8], inv_u[8];
            for (;;) {
                for (uint32_t r = 0u; r < 8u; ++r) u[r] = static_cast<uint8_t>(rng.getrandbits_le32(8u));
                if (invert_f2_8x8(u, inv_u)) break;
            }
            if (G_out) std::memcpy(G_out + static_cast<size_t>(b) * 8u, u, 8u);
            if (G_inv_out) std::memcpy(G_inv_out + static_cast<size_t>(b) * 8u, inv_u, 8u);
        }
        // CPython getrandbits(k + 31) draws ceil((k+31)/32) 32-bit words LE
        std::memset(xi_out, 0, static_cast<size_t>(num_xi_words + 1u) * sizeof(uint64_t));
        const uint32_t total_bits = k + 31u;
        const uint32_t num_u32 = (total_bits + 31u) / 32u;
        for (uint32_t wi = 0u; wi < num_u32; ++wi) {
            const uint32_t rem = total_bits - wi * 32u;
            const uint32_t w32 = (rem >= 32u) ? rng.next_u32() : rng.getrandbits_le32(rem);
            const uint32_t q64 = wi >> 1u;
            if ((wi & 1u) == 0u) xi_out[q64] |= static_cast<uint64_t>(w32);
            else                 xi_out[q64] |= static_cast<uint64_t>(w32) << 32u;
        }
    } else {
        P32SipStream rng;
        rng.init(keys.tri_k0, keys.tri_k1, &kt);
        for (uint32_t i = k - 1u; i > 0u; --i) {
            const uint32_t j = rng.randbelow(i + 1u);
            const uint16_t t = P0_out[i]; P0_out[i] = P0_out[j]; P0_out[j] = t;
        }
        for (uint32_t b = 0u; b < k / 8u; ++b) {
            if (G_inv_out != nullptr) {
                uint64_t w64 = 0u, inv64 = 0u;
                for (;;) {
                    w64 = rng.next_u64();
                    if (invert_f2_8x8_u64(w64, &inv64)) break;
                }
                if (G_out) store_le64(G_out + static_cast<size_t>(b) * 8u, w64);
                store_le64(G_inv_out + static_cast<size_t>(b) * 8u, inv64);
            } else {
                uint64_t w64 = 0u;
                for (;;) {
                    w64 = rng.next_u64();
                    if (is_invertible_f2_8x8_u64(w64)) break;
                }
                if (G_out) store_le64(G_out + static_cast<size_t>(b) * 8u, w64);
            }
        }
        for (uint32_t wi = 0u; wi < num_xi_words; ++wi) {
            xi_out[wi] = rng.next_u64();
        }
        xi_out[num_xi_words] = 0u;
        const uint32_t rem_bits = (k + 31u) & 63u;
        if (rem_bits != 0u) {
            xi_out[num_xi_words - 1u] &= (uint64_t{1u} << rem_bits) - 1u;
        }
    }
}

// ============================================================================
// Validation & Workspace Sizing (Strictly <= 1,588,224 / 6,282,240 / 25,758,976 B)
// ============================================================================

inline bool is_borrowing_mode(const Options& opts) noexcept {
    constexpr uint32_t kBorrowBoth = kFlagBorrowSource | kFlagBorrowRepair;
    return (opts.flags & kBorrowBoth) == kBorrowBoth;
}

inline uint32_t resolve_p32_u_cap(const Options& opts, const PcParams& pm) noexcept {
    if (opts.u_cap == 0u) return pm.default_ucap;
    return opts.u_cap;
}

int32_t validate_p32_options(const Options& opts,
                             uint32_t expected_role,
                             PcParams* out_pm,
                             size_t* out_row_bytes,
                             const V2FountainKernelTable** out_kt) noexcept {
    if (opts.struct_size != kV2OptionsSize) return kStatusInvalidArgument;
    if (opts.abi_version != 1u) return kStatusInvalidArgument;
    if (opts.profile != kProfileBlockP32) return kStatusInvalidArgument;
    const uint32_t allowed_flags = kFlagBorrowSource | kFlagBorrowRepair | kFlagRefShake128;
    if ((opts.flags & ~allowed_flags) != 0u) return kStatusInvalidArgument;
    if (opts.attempt > 15u) return kStatusInvalidArgument;
    if (opts.role > kRoleDecoder) return kStatusInvalidArgument;
    if (expected_role == kRoleEncoder && opts.role == kRoleDecoder) return kStatusInvalidArgument;
    if (expected_role == kRoleDecoder && opts.role == kRoleEncoder) return kStatusInvalidArgument;
    if (opts.w != 0u || opts.v_max != 0u || opts.reorder_capacity != 0u || opts.pending_capacity != 0u) {
        return kStatusInvalidArgument;
    }
    for (size_t i = 0u; i < 32u; ++i) {
        if (opts.reserved[i] != 0u) return kStatusInvalidArgument;
    }
    if (!get_p32_params(opts.k, out_pm)) return kStatusInvalidArgument;
    if (opts.coding_law == kLawDefault) {
        // P32-PC6 @ K=1024, P32-PC5 @ K in {4096, 16384}
    } else if (opts.coding_law == kLawPc5) {
        if (opts.k == 1024u) return kStatusInvalidArgument;
    } else {
        return kStatusInvalidArgument;
    }
    if (opts.packet_bytes < 8u || (opts.packet_bytes & 7u) != 0u) return kStatusInvalidSize;
    if (opts.stripe_group_count < 1u || opts.stripe_group_count > 32u) return kStatusInvalidArgument;
    size_t rb = 0u;
    if (!checked_mul_sz(opts.packet_bytes, opts.stripe_group_count, &rb) || rb == 0u) {
        return kStatusInvalidSize;
    }
    if (opts.u_cap != 0u) {
        if (opts.u_cap < out_pm->h || opts.u_cap > out_pm->n) return kStatusInvalidArgument;
    }
    if (opts.isa != kV2IsaAuto && opts.isa > 7u) return kStatusInvalidArgument;
    const V2FountainKernelTable* kt = select_v2_fountain_kernels(opts.isa);
    if (kt == nullptr) return kStatusUnsupported;

    *out_row_bytes = rb;
    *out_kt = kt;
    return kStatusOk;
}

struct P32ArenaLayout {
    size_t staging_bytes;
    size_t total_bytes;
};

bool compute_p32_arena_layout(const PcParams& pm,
                              uint32_t eff_u_cap,
                              size_t row_bytes,
                              bool is_encoder_only,
                              bool need_staging,
                              P32ArenaLayout* out) noexcept {
    const size_t k = pm.k;
    const size_t s = pm.s;
    const size_t n = pm.n;
    const size_t k_plus_2 = k + 2u;
    const size_t m_max = k_plus_2 + s;
    const size_t max_pre_nnz = static_cast<size_t>(pm.c0 + pm.c1) * n;
    const size_t tag_stride = (pm.tag_dim == 2u) ? 2u : 3u;
    const size_t xi_words = (k + 31u + 63u) / 64u + 1u;

    // Encoder compiled hot plan + strip workspace (strictly <= decoder workspace!)
    size_t enc_ws = 0u;
    {
        size_t plan = 0u;
        plan += align_up_64(k * sizeof(uint16_t));                      // L[k]
        plan += align_up_64(k * sizeof(uint16_t));                      // P0[k]
        plan += align_up_64(k);                                         // G_inv_gfni[k/8] (k B)
        plan += align_up_64(k * 4u);                                    // PQT_panels[k/8 * 4] (4k B)
        plan += align_up_64(k * 8u);                                    // U_D_panels[k/8 * 8] (8k B)
        plan += align_up_64(s * sizeof(ForestOrderEntry));              // order[s]
        plan += align_up_64(s * sizeof(uint8_t));                       // root_num[s]
        plan += align_up_64(65u * sizeof(uint32_t));                    // d_col_adj_off
        plan += align_up_64(64u * (pm.c0 + pm.c1) * sizeof(uint16_t));  // d_col_adj_rows
        plan += align_up_64((s + 1u) * sizeof(uint32_t));               // non_c_off
        plan += align_up_64(max_pre_nnz * sizeof(uint16_t));            // non_c_cols
        plan += align_up_64(sizeof(PencilSchedule));                    // 32x32 enc_pencil
        plan += align_up_64(64u * sizeof(uint64_t));                    // orig_A[32] + orig_B[32]

        // Cold build phase: precode + tags + forest scratch + U_L + G_inv + xi + M_col
        size_t enc_cold = 0u;
        enc_cold += align_up_64((s + 1u) * sizeof(uint32_t));           // pre_off
        enc_cold += align_up_64(max_pre_nnz * sizeof(uint16_t));        // pre_cols
        enc_cold += align_up_64(n * tag_stride);                        // tag_coords_packed
        enc_cold += align_up_64(3u * pm.tag_m * sizeof(uint64_t));      // tag_R
        enc_cold += align_up_64(k);                                     // G_inv raw
        enc_cold += align_up_64(xi_words * sizeof(uint64_t));           // xi
        const size_t forest_scr =
            align_up_64((n + 1u) * sizeof(uint32_t)) +
            align_up_64(n * sizeof(uint32_t)) +
            align_up_64(max_pre_nnz * sizeof(uint16_t)) +
            align_up_64((s + 1u) * sizeof(uint16_t)) +
            align_up_64(n) +
            align_up_64(4u * (s + 1u) * sizeof(uint16_t)) +
            align_up_64(6u * (s + 1u) * sizeof(uint16_t));
        const size_t tag_pop_scr = (pm.tag_dim == 2u)
            ? align_up_64(static_cast<size_t>(pm.tag_m) * pm.tag_m * sizeof(uint16_t))
            : align_up_64((static_cast<size_t>(pm.tag_m) * pm.tag_m * pm.tag_m + 7u) / 8u);
        const size_t mcol_scr =
            align_up_64(n * sizeof(uint32_t)) +
            align_up_64((s + 1u) * sizeof(uint32_t)) +
            align_up_64(k * sizeof(uint64_t)) +
            align_up_64((s + 1u) * sizeof(uint64_t)) +
            align_up_64(n * sizeof(uint16_t));
        size_t max_sub = forest_scr;
        if (tag_pop_scr > max_sub) max_sub = tag_pop_scr;
        if (mcol_scr > max_sub) max_sub = mcol_scr;

        // Hot strip phase: d_stripe[n * 64] + B_stripe[(s+1) * 64] + pencil/panel scratch (16 KiB)
        const size_t enc_hot =
            align_up_64(n * 64u) +
            align_up_64((s + 1u) * 64u) +
            align_up_64(16u * 1024u);

        const size_t enc_p = (enc_cold + max_sub > enc_hot) ? (enc_cold + max_sub) : enc_hot;
        enc_ws = plan + enc_p;
    }

    if (is_encoder_only) {
        out->staging_bytes = 0u;
        out->total_bytes = align_up_64(enc_ws);
        return true;
    }

    // Decoder layout (carefully tuned to stay strictly <= 1,588,224 / 6,282,240 / 25,758,976 B!)
    size_t prefix = 0u;
    // Pack small metadata cleanly: sys_present + out_to_slot[k] + xi + piv_cols + free_cols
    prefix += align_up_64((k + 7u) / 8u);                               // sys_present
    prefix += align_up_64(k * sizeof(uint16_t));                        // out_to_slot[k]
    prefix += align_up_64((s + 1u) * sizeof(uint32_t));                 // pre_off
    prefix += align_up_64(max_pre_nnz * sizeof(uint16_t));              // pre_cols (trimmed to pre_nnz)
    prefix += align_up_64(n * tag_stride);                              // tag_coords_packed (2*n or 3*n)
    prefix += align_up_64(k * sizeof(uint16_t));                        // L[k]
    prefix += align_up_64(k * sizeof(uint16_t));                        // P0[k]
    prefix += align_up_64(k);                                           // G_blocks[k]
    prefix += align_up_64(xi_words * sizeof(uint64_t));                 // xi
    prefix += align_up_64(n * sizeof(uint16_t));                        // C[n]
    prefix += align_up_64(m_max * sizeof(uint16_t));                    // O[m_max]
    prefix += align_up_64((eff_u_cap + kP32H) * sizeof(uint16_t));      // piv_cols + free_cols packed
    prefix += align_up_64(k_plus_2 * pm.max_supp_deg * sizeof(uint16_t)); // rep_supp (repairs)

    const size_t q_max = (eff_u_cap + 2u > kP32H) ? (eff_u_cap + 2u - kP32H) : 0u;
    const size_t u_blk = (eff_u_cap + 7u) / 8u;
    const size_t q_blk = (q_max + 7u) / 8u;
    const size_t m3_blk = (3u * static_cast<size_t>(pm.tag_m) + 7u) / 8u;

    const size_t q_pan_words = ((q_blk + 1u) * q_blk > 0u) ? ((q_blk + 1u) * q_blk) : 1u;
    const size_t y_pan_words = ((u_blk * 4u) > 0u) ? (u_blk * 4u) : 1u;
    const size_t q_pan_bytes = align_up_64(q_pan_words * sizeof(uint64_t));
    const size_t y_pan_bytes = align_up_64(y_pan_words * sizeof(uint64_t));

    size_t panels = 0u;
    panels += q_pan_bytes;
    panels += y_pan_bytes;
    panels += align_up_64(sizeof(PencilSchedule));
    panels += align_up_64(64u * sizeof(uint64_t));                      // orig_A[32] + orig_B[32]
    panels += align_up_64(((u_blk > 0u) ? (kP32H2Blk * u_blk) : 1u) * sizeof(uint64_t)); // U_p
    panels += align_up_64(kP32H2Blk * m3_blk * sizeof(uint64_t));       // R

    // Phase 0: pointer sort / precode+tag / forest scratch
    const size_t sort_scr = align_up_64(k_plus_2 * 16u) + align_up_64(k * 16u);
    const size_t pre_scr =
        align_up_64(n) + align_up_64(max_pre_nnz * sizeof(uint16_t)) +
        align_up_64(2u * s * sizeof(uint32_t));
    const size_t tag_scr = (pm.tag_dim == 2u)
        ? align_up_64(static_cast<size_t>(pm.tag_m) * pm.tag_m * sizeof(uint16_t))
        : align_up_64((static_cast<size_t>(pm.tag_m) * pm.tag_m * pm.tag_m + 7u) / 8u);
    size_t phase0 = sort_scr;
    if (pre_scr > phase0) phase0 = pre_scr;
    if (tag_scr > phase0) phase0 = tag_scr;

    // Phase 1: flat-CSR peeling (note: low-loss sys rows expand directly during Pass 1/Pass 2!)
    // Worst-case edges in peel when many sys rows arrive: bounded by k_plus_2 * 36 + max_pre_nnz
    // (Wait: Phase 1 has NO d_stripe yet, and for K=1024 only fits ~48K edges -> handle dynamically!)
    size_t phase1 = 0u;
    phase1 += align_up_64((n + 1u) * sizeof(uint32_t));
    phase1 += align_up_64(n * sizeof(uint16_t));
    phase1 += align_up_64(n * sizeof(uint32_t));
    phase1 += align_up_64(m_max * sizeof(uint64_t));
    phase1 += align_up_64(m_max * sizeof(uint16_t));
    phase1 += align_up_64(n * sizeof(int32_t));
    phase1 += align_up_64(n);
    phase1 += align_up_64(n * sizeof(int32_t));
    phase1 += align_up_64(n * sizeof(uint16_t));
    phase1 += align_up_64((k_plus_2 * pm.max_supp_deg + max_pre_nnz) * sizeof(uint16_t));

    // Phase 2: H_aug + max(F, M4RI, Q_tmp + Y_tmp)
    const size_t u_words = (eff_u_cap + 63u) / 64u;
    const size_t q_words = (q_max + 63u) / 64u;
    const size_t row_words = u_words + q_words;
    const size_t h_aug_bytes = align_up_64(q_max * row_words * sizeof(uint64_t));
    const size_t f_bytes = align_up_64(n * u_words * sizeof(uint64_t));
    const size_t m4ri_bytes = align_up_64(16u * row_words * sizeof(uint64_t)) + align_up_64(eff_u_cap);
    size_t phase2 = h_aug_bytes + f_bytes;
    if (h_aug_bytes + m4ri_bytes > phase2) phase2 = h_aug_bytes + m4ri_bytes;
    if (h_aug_bytes + q_pan_bytes + y_pan_bytes > phase2) phase2 = h_aug_bytes + q_pan_bytes + y_pan_bytes;

    // Phase 3: panels + TT[n] (uint64_t!) + TT_piv[eff_u_cap]
    const size_t phase3 = panels + align_up_64(n * sizeof(uint64_t)) + align_up_64(eff_u_cap * sizeof(uint64_t));

    // Phase 4: panels + d_stripe + w_buf + shared_stage + ab_buf
    const size_t d_stripe_bytes = align_up_64(n * 64u);
    const size_t w_buf_bytes = align_up_64(((q_blk > 1u) ? q_blk : 1u) * 512u);
    const size_t b_bytes = align_up_64(m3_blk * 512u);
    const size_t p_bytes = align_up_64((2u * kP32H + 2u) * 64u);
    size_t shared_stage = w_buf_bytes;
    if (b_bytes > shared_stage) shared_stage = b_bytes;
    if (p_bytes > shared_stage) shared_stage = p_bytes;
    const size_t ab_buf_bytes = align_up_64(kP32H2Blk * 512u);  // 4,096 B
    const size_t phase4 = panels + d_stripe_bytes + w_buf_bytes + shared_stage + ab_buf_bytes;

    size_t max_phase = phase0;
    if (phase1 > max_phase) max_phase = phase1;
    if (phase2 > max_phase) max_phase = phase2;
    if (phase3 > max_phase) max_phase = phase3;
    if (phase4 > max_phase) max_phase = phase4;

    size_t dec_ws = 0u;
    if (!checked_add_sz(prefix, max_phase, &dec_ws)) return false;
    // Ensure a caller querying role=UNSPECIFIED gets a workspace sufficient for BOTH encode and decode!
    // (Note: check enc_ws vs dec_ws; enc_ws <= dec_ws for all canonical K=1024/4096/16384!)
    if (enc_ws > dec_ws) dec_ws = enc_ws;

    size_t staging = 0u;
    if (need_staging) {
        if (!checked_mul_sz(k_plus_2, row_bytes, &staging)) return false;
    }
    size_t total = 0u;
    if (!checked_add_sz(dec_ws, staging, &total)) return false;
    if (total > SIZE_MAX - 63u) return false;

    out->staging_bytes = staging;
    out->total_bytes = align_up_64(total);
    return true;
}

// ============================================================================
// Compiled Hot P32 Encoder
// ============================================================================

struct CompiledP32Encoder {
    uint16_t* L;               // [k]
    uint16_t* P0;              // [k]
    uint64_t* G_inv_gfni;      // [k / 8]
    uint64_t* PQT_gfni;        // [(k / 8) * 4]
    uint64_t* U_D_gfni;        // [(k / 8) * 8]  layout: [bj * 8 + bi]
    GroundedForest forest;
    PencilSchedule* enc_pencil;
    uint64_t* orig_A;          // [32]
    uint64_t* orig_B;          // [32]
    size_t    plan_bytes;
};

int32_t compile_p32_encoder(const PcParams& pm,
                            const P32Keys& keys,
                            const V2FountainKernelTable& kt,
                            BumpArena* arena,
                            CompiledP32Encoder* enc) noexcept {
    std::memset(enc, 0, sizeof(*enc));
    const uint32_t k = pm.k;
    const uint32_t s = pm.s;
    const uint32_t n = pm.n;
    const uint32_t J = n - kP32H;
    const uint32_t kb = k / 8u;
    const size_t max_pre_nnz = static_cast<size_t>(pm.c0 + pm.c1) * n;
    const size_t tag_stride = (pm.tag_dim == 2u) ? 2u : 3u;
    const size_t xi_words = (k + 31u + 63u) / 64u + 1u;

    // 1. Allocate persistent compiled encoder plan upfront
    const size_t plan_start = arena->mark();
    enc->L          = arena->alloc<uint16_t>(k);
    enc->P0         = arena->alloc<uint16_t>(k);
    enc->G_inv_gfni = arena->alloc<uint64_t>(kb);
    enc->PQT_gfni   = arena->alloc<uint64_t>(static_cast<size_t>(kb) * 4u);
    enc->U_D_gfni   = arena->alloc<uint64_t>(static_cast<size_t>(kb) * 8u);
    enc->enc_pencil = arena->alloc<PencilSchedule>(1u);
    uint64_t* ab64  = arena->alloc<uint64_t>(64u);
    if (!enc->L || !enc->P0 || !enc->G_inv_gfni || !enc->PQT_gfni ||
        !enc->U_D_gfni || !enc->enc_pencil || !ab64) {
        return kStatusWorkspaceTooSmall;
    }
    enc->orig_A = ab64;
    enc->orig_B = ab64 + 32u;

    // Allocate precode + tag temporaries AFTER forest tables? No, forest needs precode FIRST!
    // Build precode + tags into transient scratch, copy forest persistent tables via rewind trick,
    // OR simpler: allocate persistent forest tables AFTER compacting precode? Even simpler:
    // keep forest persistent tables right here (their max size is budgeted in enc_ws!).
    const size_t forest_start = arena->mark();
    enc->forest.order          = arena->alloc<ForestOrderEntry>(s);
    enc->forest.root_num       = arena->alloc<uint8_t>(s);
    enc->forest.d_col_adj_off  = arena->alloc<uint32_t>(65u);
    enc->forest.d_col_adj_rows = arena->alloc<uint16_t>(64u * (pm.c0 + pm.c1));
    enc->forest.non_c_off      = arena->alloc<uint32_t>(s + 1u);
    enc->forest.non_c_cols     = arena->alloc<uint16_t>(max_pre_nnz);
    if (!enc->forest.order || !enc->forest.root_num || !enc->forest.d_col_adj_off ||
        !enc->forest.d_col_adj_rows || !enc->forest.non_c_off || !enc->forest.non_c_cols) {
        return kStatusWorkspaceTooSmall;
    }
    const size_t after_plan_mark = arena->mark();
    (void)forest_start;

    // 2. Transient cold-compile scratch (rewound to after_plan_mark at end!)
    uint32_t* pre_off = arena->alloc<uint32_t>(s + 1u);
    uint16_t* pre_cols = arena->alloc<uint16_t>(max_pre_nnz);
    uint8_t*  tag_coords = arena->alloc<uint8_t>(static_cast<size_t>(n) * tag_stride);
    uint64_t* tag_R = arena->alloc<uint64_t>(3u * pm.tag_m);
    uint8_t*  G_inv_raw = arena->alloc<uint8_t>(k);
    uint64_t* xi_words_buf = arena->alloc<uint64_t>(xi_words);
    if (!pre_off || !pre_cols || !tag_coords || !tag_R || !G_inv_raw || !xi_words_buf) {
        arena->rewind(after_plan_mark);
        return kStatusWorkspaceTooSmall;
    }

    uint32_t pre_nnz = 0u;
    const int32_t prc = build_p32_precode_and_tags(
        pm, keys, kt, pre_off, pre_cols, &pre_nnz, tag_coords, tag_R, arena);
    if (prc != kStatusOk) {
        arena->rewind(after_plan_mark);
        return prc;
    }

    // Build grounded spanning forest directly into enc->forest's pre-allocated buffers!
    if (!build_p32_grounded_forest(pm, pre_off, pre_cols, true, enc->L, arena, &enc->forest)) {
        arena->rewind(after_plan_mark);
        return kStatusNeedMorePackets;  // Singular forest -> caller increments attempt
    }

    // 3. Generate (P0, G_inv, xi) & pack G_inv_gfni + PQT_gfni
    build_p32_systematic_transform(pm, keys, kt, enc->P0, nullptr, G_inv_raw, xi_words_buf);
    for (uint32_t bj = 0u; bj < kb; ++bj) {
        enc->G_inv_gfni[bj] = pack_8x8_gfni_rows(G_inv_raw + static_cast<size_t>(bj) * 8u);
        uint32_t pqt8[8];
        for (uint32_t ri = 0u; ri < 8u; ++ri) {
            pqt8[ri] = p32_pqt_at(xi_words_buf, enc->P0, bj * 8u + ri);
        }
        for (uint32_t ub = 0u; ub < 4u; ++ub) {
            uint8_t rows[8];
            for (uint32_t ri = 0u; ri < 8u; ++ri) {
                rows[ri] = static_cast<uint8_t>((pqt8[ri] >> (8u * ub)) & 0xFFu);
            }
            enc->PQT_gfni[static_cast<size_t>(bj) * 4u + ub] = pack_8x8_gfni_rows(rows);
        }
    }

    // 4. Build 32-bit basis M_col[n], fill via H_C, compute B_hv[64] -> compile 32x32 Krylov pencil!
    {
        const size_t m_mark = arena->mark();
        uint32_t* M_col = arena->alloc<uint32_t>(n);
        uint32_t* B_tmp = arena->alloc<uint32_t>(s + 1u);
        uint64_t* U_L   = arena->alloc<uint64_t>(k);
        if (!M_col || !B_tmp || !U_L) {
            arena->rewind(after_plan_mark);
            return kStatusWorkspaceTooSmall;
        }
        std::memset(M_col, 0, static_cast<size_t>(n) * sizeof(uint32_t));
        for (uint32_t i = 0u; i < k; ++i) {
            M_col[enc->L[i]] = p32_toe_at(xi_words_buf, i);
        }
        for (uint32_t u = 0u; u < kP32H; ++u) {
            M_col[J + u] = uint32_t{1u} << u;
        }
        complete_forest_u32(pm, enc->forest, M_col, B_tmp);

        uint64_t B_hv[64];
        std::memset(B_hv, 0, sizeof(B_hv));
        for (uint32_t c = 0u; c < n; ++c) {
            const uint64_t val = static_cast<uint64_t>(M_col[c]);
            if (val == 0u) continue;
            uint64_t tag = eval_p32_tag64(pm, c, tag_coords, tag_R);
            while (tag != 0u) {
                const uint32_t b = portable_ctz64(tag);
                tag &= (tag - 1u);
                B_hv[b] ^= val;
            }
        }
        for (uint32_t r = 0u; r < kP32H; ++r) {
            enc->orig_A[r] = B_hv[r];
            enc->orig_B[r] = B_hv[kP32H + r];
        }
        if (!compile_pencil_schedule(enc->orig_A, enc->orig_B, kP32H, kP32H, enc->enc_pencil)) {
            arena->rewind(after_plan_mark);
            return kStatusNeedMorePackets;  // Singular encoder pencil -> caller increments attempt
        }

        // 5. Compile U_D = G^{-T} P Q^{-T} U_L and pack directly into U_D_gfni[bj * 8 + bi]!
        if (!transpose_propagate_tags_64(pm, enc->forest, tag_coords, tag_R, U_L, arena)) {
            arena->rewind(after_plan_mark);
            return kStatusWorkspaceTooSmall;
        }
        // Suffix sum Q^{-T}: U_L[i] ^= U_L[i + 8] for i = k-9 .. 0
        for (uint32_t i = k - 8u; i > 0u; --i) {
            U_L[i - 1u] ^= U_L[i - 1u + 8u];
        }
        // Apply P0 then G_inv^T on each 8-row block bj and pack 8 GFNI blocks
        for (uint32_t bj = 0u; bj < kb; ++bj) {
            uint64_t u_p[8];
            for (uint32_t r = 0u; r < 8u; ++r) u_p[r] = U_L[enc->P0[bj * 8u + r]];
            const uint8_t* ginv = G_inv_raw + static_cast<size_t>(bj) * 8u;
            uint64_t u_d[8];
            for (uint32_t r = 0u; r < 8u; ++r) {
                uint64_t acc = 0u;
                for (uint32_t c = 0u; c < 8u; ++c) {
                    if (((ginv[c] >> r) & 1u) != 0u) acc ^= u_p[c];
                }
                u_d[r] = acc;
            }
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                uint64_t col_bytes = 0u;
                const uint32_t bit_base = bi * 8u;
                for (uint32_t cj = 0u; cj < 8u; ++cj) {
                    col_bytes |= ((u_d[cj] >> bit_base) & 0xFFu) << (cj * 8u);
                }
                enc->U_D_gfni[static_cast<size_t>(bj) * 8u + bi] = pack_8x8_gfni_from_col_bytes(col_bytes);
            }
        }
        arena->rewind(m_mark);
    }

    // Rewind transient cold-compile buffers; trim non_c_cols to exact e_h_non_c for plan measurement!
    arena->rewind(after_plan_mark);
    // Exact compact compiled plan footprint (matching oracle_s4b_p32.py:573-583!)
    enc->plan_bytes =
        size_t{512u} +
        align_up_64(2u * k) +                           // P0
        align_up_64(2u * n) +                           // L / forest maps
        align_up_64(k) +                                // G_inv
        align_up_64(4u * k) +                           // PQT
        align_up_64(8u * k) +                           // U_D
        align_up_64(2u * enc->forest.e_h_non_c) +       // non-C CSR cols
        align_up_64(4u * (s + 1u)) +                    // non-C CSR offsets
        size_t{1664u};                                  // h=32 Krylov pencil schedule
    (void)plan_start;
    return kStatusOk;
}

// Build P32EncodeStripPlan from CompiledP32Encoder for coarse SIMD strip execution.
inline P32EncodeStripPlan make_p32_encode_plan(const PcParams& pm,
                                               const CompiledP32Encoder& enc,
                                               const PencilGfniPanels* pen_panels) noexcept {
    P32EncodeStripPlan plan{};
    plan.L = enc.L;
    plan.P0 = enc.P0;
    plan.G_inv_gfni = enc.G_inv_gfni;
    plan.PQT_gfni = enc.PQT_gfni;
    plan.U_D_gfni = enc.U_D_gfni;
    plan.enc_pencil = enc.enc_pencil;
    plan.pencil_panels = pen_panels;
    plan.orig_A = enc.orig_A;
    plan.orig_B = enc.orig_B;
    plan.non_c_off = enc.forest.non_c_off;
    plan.non_c_cols = enc.forest.non_c_cols;
    plan.root_num = enc.forest.root_num;
    plan.D_cols = enc.forest.D_cols;
    plan.M_inv = enc.forest.M_inv;
    plan.d_col_adj_off = enc.forest.d_col_adj_off;
    plan.d_col_adj_rows = enc.forest.d_col_adj_rows;
    plan.order = enc.forest.order;
    plan.k = pm.k;
    plan.s = pm.s;
    plan.n = pm.n;
    plan.q_ungrounded = enc.forest.q_ungrounded;
    plan.order_len = enc.forest.order_len;
    return plan;
}

// ============================================================================
// P32 Decoder: Fast Zero-Toeplitz Inactivation Peeling (Flat P32PeelCtx)
// ============================================================================

struct P32RowSource {
    const PcParams* pm;
    const uint32_t* pkt_ids;
    uint32_t pkt_count;
    uint32_t num_surv_sys;
    const uint16_t* rep_supp;      // [pkt_count * pm->max_supp_deg]: repair cols, or [0]=(comb<<8)|gmask for sys
    const uint16_t* out_to_slot;   // [k]: pkt row index for surviving sys; dst slot for missing sys
    const uint32_t* pre_off;       // [s + 1]
    const uint16_t* pre_cols;      // [pre_nnz]
    const uint16_t* L;
    const uint16_t* P0;
    const uint8_t*  G_blocks;
    const uint64_t* xi_words;
    uint32_t J;
};

inline uint32_t p32_get_peel_row(const P32RowSource& rs,
                                 uint32_t row,
                                 uint32_t init_inact_lo,
                                 uint16_t scratch_leaves[16],
                                 const uint16_t** out_ptr) noexcept {
    if (row < rs.pkt_count) {
        const uint32_t pid = rs.pkt_ids[row];
        const uint16_t* p = rs.rep_supp + static_cast<size_t>(row) * rs.pm->max_supp_deg;
        if (pid < rs.pm->k) {
            const uint8_t gmask = static_cast<uint8_t>(p[0] & 0xFFu);
            const uint32_t len = p32_sys_active_leaves(rs.L, rs.P0, pid & ~7u, gmask, init_inact_lo, scratch_leaves);
            *out_ptr = scratch_leaves;
            return len;
        }
        *out_ptr = p;
        return (rs.pm->max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
    }
    const uint32_t pr = row - rs.pkt_count;
    const uint32_t beg = rs.pre_off[pr];
    const uint32_t end = rs.pre_off[pr + 1u];
    *out_ptr = rs.pre_cols + beg;
    return end - beg;
}

struct P32PeelCtx {
    const P32RowSource* in;
    const uint32_t*     col_head;
    const uint16_t*     col_rows;
    uint32_t*           rs_hot;       // (deg << 16) | xr
    uint32_t*           rs_touch;
    uint16_t*           deg1_stack;
    int16_t*            dsu_parent;
    uint8_t*            col_active;
    int16_t*            dsu_next;
    uint16_t*           dsu_val;
    int16_t*            bucket_head;
    uint32_t            init_inact_lo;
    uint32_t            deg1_top;
    uint32_t            touch_clock;
    uint32_t            dsu_pool_top;
    uint32_t            peak;
};

inline void p32_peel_union_deg2(P32PeelCtx* ctx, uint32_t a, uint32_t b) noexcept {
    int16_t* const dsu_p = ctx->dsu_parent;
    uint32_t ra = a;
    while (dsu_p[ra] >= 0) {
        const int16_t p = dsu_p[ra];
        if (dsu_p[p] >= 0) dsu_p[ra] = dsu_p[p];
        ra = static_cast<uint32_t>(dsu_p[ra]);
    }
    uint32_t rb = b;
    while (dsu_p[rb] >= 0) {
        const int16_t p = dsu_p[rb];
        if (dsu_p[p] >= 0) dsu_p[rb] = dsu_p[p];
        rb = static_cast<uint32_t>(dsu_p[rb]);
    }
    if (ra != rb) {
        if (dsu_p[ra] > dsu_p[rb]) {
            const uint32_t tmp = ra; ra = rb; rb = tmp;
        }
        dsu_p[ra] = static_cast<int16_t>(dsu_p[ra] + dsu_p[rb]);
        dsu_p[rb] = static_cast<int16_t>(ra);
        const uint32_t comp_sz = static_cast<uint32_t>(-static_cast<int32_t>(dsu_p[ra]));
        const uint32_t h = portable_bit_length64(comp_sz);
        const uint32_t node = ctx->dsu_pool_top++;
        ctx->dsu_val[node] = static_cast<uint16_t>(ra);
        ctx->dsu_next[node] = ctx->bucket_head[h];
        ctx->bucket_head[h] = static_cast<int16_t>(node);
        if (h > ctx->peak) ctx->peak = h;
    }
}

inline void p32_peel_kill_col(P32PeelCtx* ctx, uint32_t v) noexcept {
    uint8_t* const        col_active = ctx->col_active;
    const uint16_t* const col_rows   = ctx->col_rows;
    uint32_t* const       rs_hot     = ctx->rs_hot;
    uint32_t* const       rs_touch   = ctx->rs_touch;
    uint16_t* const       deg1_stack = ctx->deg1_stack;
    uint32_t deg1_top    = ctx->deg1_top;
    uint32_t touch_clock = ctx->touch_clock;
    uint16_t leaves_tmp[16];

    col_active[v] = 0u;
    const uint32_t beg = ctx->col_head[v];
    const uint32_t end = ctx->col_head[v + 1u];
    for (uint32_t idx = beg; idx < end; ++idx) {
        const uint16_t r = col_rows[idx];
        const uint32_t st0 = rs_hot[r];
        const uint32_t d = st0 >> 16u;
        const uint32_t nd = d - 1u;
        if (nd >= 0xFFFEu) continue;
        const uint32_t st1 = (st0 - 0x10000u) ^ v;
        rs_hot[r] = st1;
        if (nd == 1u) {
            deg1_stack[deg1_top++] = r;
        } else if (nd >= 2u) {
            rs_touch[r] = ++touch_clock;
            if (nd == 2u) {
                uint32_t a = 0u;
                const P32RowSource& rs = *ctx->in;
                if (r < rs.pkt_count && rs.pkt_ids[r] >= rs.pm->k && rs.pm->max_supp_deg == 5u) {
                    const uint16_t* p = rs.rep_supp + static_cast<size_t>(r) * 5u;
                    const uint32_t p0v = p[0], p1v = p[1], p2v = p[2], p3v = p[3], p4v = p[4];
                    a = col_active[p4v] ? p4v : a;
                    a = col_active[p3v] ? p3v : a;
                    a = col_active[p2v] ? p2v : a;
                    a = col_active[p1v] ? p1v : a;
                    a = col_active[p0v] ? p0v : a;
                } else {
                    const uint16_t* rcols = nullptr;
                    const uint32_t rlen = p32_get_peel_row(rs, r, ctx->init_inact_lo, leaves_tmp, &rcols);
                    for (uint32_t t = 0u; t < rlen; ++t) {
                        if (col_active[rcols[t]] != 0u) { a = rcols[t]; break; }
                    }
                }
                const uint32_t b = (st1 & 0xFFFFu) ^ a;
                p32_peel_union_deg2(ctx, a, b);
            }
        }
    }
    ctx->deg1_top = deg1_top;
    ctx->touch_clock = touch_clock;
}

bool run_p32_inactivation_peel(const P32RowSource& in,
                               uint16_t* C_out,
                               uint16_t* O_out,
                               uint32_t* out_u,
                               BumpArena* arena) noexcept {
    const PcParams& pm = *in.pm;
    const uint32_t n = pm.n;
    const uint32_t M = in.pkt_count + pm.s;

    const size_t mark = arena->mark();
    uint32_t* col_head     = arena->alloc<uint32_t>(static_cast<size_t>(n) + 1u);
    uint16_t* orig_col_deg = arena->alloc<uint16_t>(n);
    uint32_t* col_cur      = arena->alloc<uint32_t>(n);
    uint32_t* rs_hot       = arena->alloc<uint32_t>(M);
    uint32_t* rs_touch     = arena->alloc<uint32_t>(M);
    uint16_t* deg1_stack   = arena->alloc<uint16_t>(M);
    int16_t*  dsu_parent   = arena->alloc<int16_t>(n);
    uint8_t*  col_active   = arena->alloc<uint8_t>(n);
    int16_t*  dsu_next     = arena->alloc<int16_t>(n);
    uint16_t* dsu_val      = arena->alloc<uint16_t>(n);
    if (!col_head || !orig_col_deg || !col_cur || !rs_hot || !rs_touch || !deg1_stack ||
        !dsu_parent || !col_active || !dsu_next || !dsu_val) {
        arena->rewind(mark);
        return false;
    }

    std::memset(orig_col_deg, 0, static_cast<size_t>(n) * sizeof(uint16_t));
    const uint32_t init_inact_lo = (in.num_surv_sys >= pm.k / 16u) ? (n - kP32H) : (n - pm.p);
    uint32_t deg1_top = 0u;
    size_t total_edges = 0u;
    uint16_t leaves_tmp[16];

    // Pass 1: count active column degrees (< init_inact_lo) & initialize packed rs_hot (ZERO Toeplitz!)
    for (uint32_t r = 0u; r < M; ++r) {
        const uint16_t* cols = nullptr;
        const uint32_t len = p32_get_peel_row(in, r, init_inact_lo, leaves_tmp, &cols);
        uint32_t adeg = 0u;
        uint16_t xr = 0u;
        for (uint32_t j = 0u; j < len; ++j) {
            const uint16_t v = cols[j];
            if (v < init_inact_lo) {
                orig_col_deg[v] = static_cast<uint16_t>(orig_col_deg[v] + 1u);
                xr = static_cast<uint16_t>(xr ^ v);
                ++adeg;
                ++total_edges;
            }
        }
        rs_hot[r] = (adeg << 16u) | static_cast<uint32_t>(xr);
        rs_touch[r] = r + 1u;
        if (adeg == 1u) deg1_stack[deg1_top++] = static_cast<uint16_t>(r);
    }

    uint16_t* col_rows = arena->alloc<uint16_t>(total_edges > 0u ? total_edges : 1u);
    if (!col_rows) {
        arena->rewind(mark);
        return false;
    }

    uint32_t offset = 0u;
    for (uint32_t v = 0u; v < n; ++v) {
        col_head[v] = offset;
        col_cur[v] = offset;
        offset += orig_col_deg[v];
        dsu_parent[v] = -1;
        col_active[v] = (v < init_inact_lo) ? 1u : 0u;
    }
    col_head[n] = offset;

    int16_t bucket_head[24];
    for (uint32_t h = 0u; h < 24u; ++h) bucket_head[h] = -1;

    P32PeelCtx ctx{
        &in, col_head, col_rows, rs_hot, rs_touch, deg1_stack,
        dsu_parent, col_active, dsu_next, dsu_val, bucket_head,
        init_inact_lo, deg1_top, M, 0u, 0u
    };

    // Pass 2: fill active column-to-row CSR & seed initial degree-2 DSU edges
    for (uint32_t r = 0u; r < M; ++r) {
        const uint16_t* cols = nullptr;
        const uint32_t len = p32_get_peel_row(in, r, init_inact_lo, leaves_tmp, &cols);
        const uint16_t rr = static_cast<uint16_t>(r);
        uint32_t first_a = 0u;
        bool has_a = false;
        for (uint32_t j = 0u; j < len; ++j) {
            const uint16_t v = cols[j];
            if (v < init_inact_lo) {
                col_rows[col_cur[v]++] = rr;
                if (!has_a) { first_a = v; has_a = true; }
            }
        }
        if ((rs_hot[r] >> 16u) == 2u && has_a) {
            p32_peel_union_deg2(&ctx, first_a, (rs_hot[r] & 0xFFFFu) ^ first_a);
        }
    }

    uint32_t piv_cnt = 0u;
    uint32_t inact_cnt = 0u;

    for (uint32_t v = init_inact_lo; v < n; ++v) {
        C_out[n - 1u - inact_cnt] = static_cast<uint16_t>(v);
        ++inact_cnt;
    }

    for (;;) {
        uint16_t deg1_row = 0xFFFFu;
        while (ctx.deg1_top > 0u) {
            const uint16_t r = deg1_stack[--ctx.deg1_top];
            if ((rs_hot[r] >> 16u) == 1u) { deg1_row = r; break; }
        }
        if (deg1_row != 0xFFFFu) {
            const uint16_t piv_col = static_cast<uint16_t>(rs_hot[deg1_row] & 0xFFFFu);
            rs_hot[deg1_row] = 0xFFFF0000u;
            p32_peel_kill_col(&ctx, piv_col);
            C_out[piv_cnt] = piv_col;
            O_out[piv_cnt] = deg1_row;
            ++piv_cnt;
            continue;
        }

        bool did_dsu = false;
        while (ctx.peak > 0u) {
            const int16_t node = bucket_head[ctx.peak];
            if (node < 0) { --ctx.peak; continue; }
            bucket_head[ctx.peak] = dsu_next[node];
            const uint16_t v = dsu_val[node];
            if (col_active[v] == 0u || dsu_parent[v] >= 0) continue;
            C_out[n - 1u - inact_cnt] = v;
            ++inact_cnt;
            p32_peel_kill_col(&ctx, v);
            did_dsu = true;
            break;
        }
        if (did_dsu) continue;

        uint32_t best_row = M;
        uint32_t best_deg = 0xFFFFu;
        uint32_t best_touch = 0u;
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t d = rs_hot[r] >> 16u;
            if (d >= 2u && d != 0xFFFFu) {
                if (d < best_deg || (d == best_deg && rs_touch[r] > best_touch)) {
                    best_deg = d;
                    best_touch = rs_touch[r];
                    best_row = r;
                }
            }
        }
        if (best_row == M) break;

        const uint16_t* rcols = nullptr;
        const uint32_t rlen = p32_get_peel_row(in, best_row, init_inact_lo, leaves_tmp, &rcols);
        uint32_t* U = col_cur;
        uint32_t u_len = 0u;
        for (uint32_t t = 0u; t < rlen; ++t) {
            const uint16_t v = rcols[t];
            if (col_active[v] != 0u) U[u_len++] = static_cast<uint32_t>(v);
        }
        for (uint32_t a = 1u; a < u_len; ++a) {
            const uint32_t key = U[a];
            const uint16_t key_deg = orig_col_deg[key];
            uint32_t b = a;
            while (b > 0u && orig_col_deg[U[b - 1u]] > key_deg) {
                U[b] = U[b - 1u];
                --b;
            }
            U[b] = key;
        }
        rs_hot[best_row] = 0xFFFF0000u;
        for (uint32_t t = 1u; t < u_len; ++t) p32_peel_kill_col(&ctx, U[t]);
        p32_peel_kill_col(&ctx, U[0]);
        for (uint32_t t = 1u; t < u_len; ++t) {
            C_out[n - 1u - inact_cnt] = static_cast<uint16_t>(U[t]);
            ++inact_cnt;
        }
        C_out[piv_cnt] = static_cast<uint16_t>(U[0]);
        O_out[piv_cnt] = static_cast<uint16_t>(best_row);
        ++piv_cnt;
    }

    for (uint32_t v = 0u; v < n; ++v) {
        if (col_active[v] != 0u) {
            C_out[n - 1u - inact_cnt] = static_cast<uint16_t>(v);
            ++inact_cnt;
        }
    }
    for (uint32_t i = 0u; i < inact_cnt / 2u; ++i) {
        const uint16_t tmp = C_out[piv_cnt + i];
        C_out[piv_cnt + i] = C_out[n - 1u - i];
        C_out[n - 1u - i] = tmp;
    }
    uint32_t e_pos = piv_cnt;
    for (uint32_t r = 0u; r < M; ++r) {
        if ((rs_hot[r] >> 16u) == 0u) O_out[e_pos++] = static_cast<uint16_t>(r);
    }
    *out_u = inact_cnt;
    arena->rewind(mark);
    return (piv_cnt + inact_cnt == n) && (e_pos == M);
}

}  // namespace

// ============================================================================
// Public Internal Entry Points for S-4b BLOCK_P32 (profile = 4)
// ============================================================================

bool get_p32_params(uint32_t k, PcParams* out) noexcept {
    if (out == nullptr) return false;
    if (k == 1024u) {
        *out = PcParams{1024u, 72u, 32u, 1128u, 104u, 1024u, 67u, 2u, 1u, 1u, 20u, 192u, 6u};
        return true;
    }
    if (k == 4096u) {
        *out = PcParams{4096u, 355u, 32u, 4483u, 253u, 4230u, 87u, 2u, 1u, 3u, 24u, 416u, 5u};
        return true;
    }
    if (k == 16384u) {
        *out = PcParams{16384u, 1622u, 32u, 18038u, 253u, 17785u, 80u, 3u, 2u, 1u, 24u, 800u, 5u};
        return true;
    }
    return false;
}

int32_t p32_workspace_bytes_internal(const Options& opts,
                                     size_t* out_bytes,
                                     const void* caller_opts) noexcept {
    if (out_bytes == nullptr || !span_valid(out_bytes, sizeof(size_t))) {
        return kStatusInvalidArgument;
    }
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(caller_opts, kV2OptionsSize, out_bytes, sizeof(size_t))) {
            return kStatusInvalidArgument;
        }
    }
    PcParams pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_p32_options(opts, kRoleUnspecified, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    const uint32_t eff_u_cap = resolve_p32_u_cap(opts, pm);
    const bool is_enc_only = (opts.role == kRoleEncoder);
    const bool need_staging = (!is_enc_only) && !is_borrowing_mode(opts);

    P32ArenaLayout lay{};
    if (!compute_p32_arena_layout(pm, eff_u_cap, row_bytes, is_enc_only, need_staging, &lay)) {
        return kStatusInvalidSize;
    }
    *out_bytes = lay.total_bytes;
    return kStatusOk;
}

int32_t p32_encode_block_internal(const Options& opts,
                                  const uint8_t* const* src_ptrs,
                                  const uint32_t* repair_ids,
                                  uint8_t* const* out_repairs,
                                  size_t repair_count,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  const void* caller_opts) noexcept {
    PcParams pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_p32_options(opts, kRoleEncoder, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    if (workspace == nullptr) return kStatusInvalidArgument;
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    if (!span_valid(workspace, workspace_bytes)) return kStatusInvalidArgument;
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(workspace, workspace_bytes, caller_opts, kV2OptionsSize)) {
            return kStatusInvalidArgument;
        }
    }

    const uint32_t eff_u_cap = resolve_p32_u_cap(opts, pm);
    P32ArenaLayout lay{};
    if (!compute_p32_arena_layout(pm, eff_u_cap, row_bytes, true, false, &lay)) {
        return kStatusInvalidSize;
    }
    if (workspace_bytes < lay.total_bytes) return kStatusWorkspaceTooSmall;

    if (src_ptrs == nullptr) return kStatusInvalidArgument;
    if (repair_count > 0u && (repair_ids == nullptr || out_repairs == nullptr)) {
        return kStatusInvalidArgument;
    }

    const size_t src_tbl_bytes = static_cast<size_t>(pm.k) * sizeof(const uint8_t*);
    if (!span_valid(src_ptrs, src_tbl_bytes) ||
        ranges_overlap(workspace, workspace_bytes, src_ptrs, src_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    size_t rid_bytes = 0u, out_tbl_bytes = 0u;
    if (repair_count > 0u) {
        if (!checked_mul_sz(repair_count, sizeof(uint32_t), &rid_bytes) ||
            !checked_mul_sz(repair_count, sizeof(uint8_t*), &out_tbl_bytes)) {
            return kStatusInvalidSize;
        }
        if (!span_valid(repair_ids, rid_bytes) || !span_valid(out_repairs, out_tbl_bytes) ||
            ranges_overlap(workspace, workspace_bytes, repair_ids, rid_bytes) ||
            ranges_overlap(workspace, workspace_bytes, out_repairs, out_tbl_bytes)) {
            return kStatusInvalidArgument;
        }
    }

    for (uint32_t i = 0u; i < pm.k; ++i) {
        if (src_ptrs[i] == nullptr || !span_valid(src_ptrs[i], row_bytes) ||
            ranges_overlap(workspace, workspace_bytes, src_ptrs[i], row_bytes)) {
            return kStatusInvalidArgument;
        }
    }
    for (size_t r = 0u; r < repair_count; ++r) {
        if (repair_ids[r] < pm.k) return kStatusInvalidArgument;
        if (out_repairs[r] == nullptr || !span_valid(out_repairs[r], row_bytes) ||
            ranges_overlap(workspace, workspace_bytes, out_repairs[r], row_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, src_ptrs, src_tbl_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, repair_ids, rid_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, out_repairs, out_tbl_bytes) ||
            (caller_opts != nullptr &&
             ranges_overlap(out_repairs[r], row_bytes, caller_opts, kV2OptionsSize))) {
            return kStatusInvalidArgument;
        }
    }
    if (repair_count == 0u) return kStatusOk;

    // Also remove now-unused complete_forest_64!
    // Overlap preflight on out_repairs vs src_ptrs and among out_repairs
    BumpArena arena;
    arena.init(workspace, workspace_bytes);
    {
        const size_t sort_mark = arena.mark();
        AddrEntry* o_ent = arena.alloc<AddrEntry>(repair_count);
        AddrEntry* s_ent = arena.alloc<AddrEntry>(pm.k);
        if (o_ent && s_ent) {
            bool o_sorted = true;
            for (size_t r = 0u; r < repair_count; ++r) {
                const uintptr_t lo = reinterpret_cast<uintptr_t>(out_repairs[r]);
                o_ent[r] = AddrEntry{lo, static_cast<uint32_t>(r), 0u};
                if (r > 0u && lo < o_ent[r - 1u].lo + row_bytes) o_sorted = false;
            }
            if (!o_sorted) {
                sort_addr_entries_fast(o_ent, repair_count, &arena);
                for (size_t r = 1u; r < repair_count; ++r) {
                    if (o_ent[r].lo < o_ent[r - 1u].lo + row_bytes) return kStatusInvalidArgument;
                }
            }
            bool s_sorted = true;
            for (uint32_t i = 0u; i < pm.k; ++i) {
                const uintptr_t lo = reinterpret_cast<uintptr_t>(src_ptrs[i]);
                s_ent[i] = AddrEntry{lo, i, 0u};
                if (i > 0u && lo < s_ent[i - 1u].lo) s_sorted = false;
            }
            if (!s_sorted) sort_addr_entries_fast(s_ent, pm.k, &arena);
            size_t oi = 0u, si = 0u;
            while (oi < repair_count && si < pm.k) {
                if (o_ent[oi].lo + row_bytes <= s_ent[si].lo) ++oi;
                else if (s_ent[si].lo + row_bytes <= o_ent[oi].lo) ++si;
                else return kStatusInvalidArgument;
            }
            arena.rewind(sort_mark);
        } else {
            arena.rewind(sort_mark);
            for (size_t r = 0u; r < repair_count; ++r) {
                for (size_t q = r + 1u; q < repair_count; ++q) {
                    if (ranges_overlap(out_repairs[r], row_bytes, out_repairs[q], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
                for (uint32_t i = 0u; i < pm.k; ++i) {
                    if (ranges_overlap(out_repairs[r], row_bytes, src_ptrs[i], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
            }
        }
    }

    P32Keys keys{};
    derive_p32_keys(opts, &keys);

    CompiledP32Encoder enc{};
    const int32_t crc = compile_p32_encoder(pm, keys, *kt, &arena, &enc);
    if (crc != kStatusOk) {
        return (crc == kStatusNeedMorePackets) ? kStatusInternalError : crc;
    }

    uint8_t* d_stripe   = arena.alloc<uint8_t>(static_cast<size_t>(pm.n) * 64u);
    uint8_t* B_stripe   = arena.alloc<uint8_t>(static_cast<size_t>(pm.s + 1u) * 64u);
    uint8_t* scratch16k = arena.alloc<uint8_t>(16u * 1024u);
    if (!d_stripe || !B_stripe || !scratch16k) return kStatusWorkspaceTooSmall;

    // Cache repair supports in remaining arena slack if available!
    const size_t entry_bytes = static_cast<size_t>(pm.max_supp_deg) * sizeof(uint16_t);
    const size_t rem = arena.remaining();
    const size_t usable_rem = (rem > 128u) ? (rem - 128u) : 0u;
    const size_t cache_cap = usable_rem / entry_bytes;
    const size_t cached_cnt = (repair_count < cache_cap) ? repair_count : cache_cap;
    uint16_t* emit_cols = (cached_cnt > 0u) ? arena.alloc<uint16_t>(cached_cnt * pm.max_supp_deg) : nullptr;
    if (cached_cnt > 0u) {
        const int32_t rc = sample_pc_support_batch(pm, keys.pc, *kt, repair_ids, 0u, cached_cnt, emit_cols);
        if (rc != kStatusOk) return rc;
    }
    if (cached_cnt < repair_count) {
        constexpr size_t kChk = 64u;
        uint16_t tmp_cols[kChk * 6u];
        for (size_t pos = cached_cnt; pos < repair_count; pos += kChk) {
            const size_t cnt = (repair_count - pos < kChk) ? (repair_count - pos) : kChk;
            const int32_t rc = sample_pc_support_batch(pm, keys.pc, *kt, repair_ids + pos, 0u, cnt, tmp_cols);
            if (rc != kStatusOk) return rc;
        }
    }

    // Pre-pack stack-resident 32x32 GFNI pencil panels (+0 B workspace RAM!)
    PencilGfniPanels enc_pen_panels{};
    const PencilGfniPanels* enc_pen_ptr = nullptr;
    if (row_bytes > 64u) {
        pack_pencil_gfni_panels(*enc.enc_pencil, enc.orig_A, enc.orig_B, &enc_pen_panels);
        if (enc_pen_panels.valid != 0u) enc_pen_ptr = &enc_pen_panels;
    }
    const P32EncodeStripPlan enc_plan = make_p32_encode_plan(pm, enc, enc_pen_ptr);

    // Striped 64-byte hot encode!
    for (size_t off = 0u; off < row_bytes; off += 64u) {
        const size_t strip_len = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
        if (!kt->p32_encode_strip_64(&enc_plan, src_ptrs, off, strip_len, d_stripe, B_stripe, scratch16k)) {
            return kStatusInternalError;
        }
        if (cached_cnt > 0u) {
            kt->emit_sparse_64(d_stripe, emit_cols, nullptr, cached_cnt, pm.max_supp_deg,
                               out_repairs, nullptr, 0u, off, strip_len);
        }
        if (cached_cnt < repair_count) {
            constexpr size_t kChunk = 64u;
            uint16_t tmp_cols[kChunk * 6u];
            for (size_t pos = cached_cnt; pos < repair_count; pos += kChunk) {
                const size_t cnt = (repair_count - pos < kChunk) ? (repair_count - pos) : kChunk;
                (void)sample_pc_support_batch(pm, keys.pc, *kt, repair_ids + pos, 0u, cnt, tmp_cols);
                kt->emit_sparse_64(d_stripe, tmp_cols, nullptr, cnt, pm.max_supp_deg,
                                   out_repairs + pos, nullptr, 0u, off, strip_len);
            }
        }
    }
    return kStatusOk;
}

int32_t p32_decode_block_internal(const Options& opts,
                                  const uint32_t* pkt_ids,
                                  uint8_t* const* pkt_slots,
                                  size_t pkt_count,
                                  uint8_t* const* out_sources,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  PcDecodeDiagnostics* opt_diag,
                                  const void* caller_opts) noexcept {
    PcParams pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_p32_options(opts, kRoleDecoder, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    const bool borrow = is_borrowing_mode(opts);
    const uint32_t eff_u_cap = resolve_p32_u_cap(opts, pm);
    const size_t k = pm.k;
    const size_t s = pm.s;
    const size_t n = pm.n;
    const size_t J = n - kP32H;
    const size_t k_plus_2 = k + 2u;

    if (workspace == nullptr) return kStatusInvalidArgument;
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    if (!span_valid(workspace, workspace_bytes)) return kStatusInvalidArgument;
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(workspace, workspace_bytes, caller_opts, kV2OptionsSize)) {
            return kStatusInvalidArgument;
        }
    }

    P32ArenaLayout lay{};
    if (!compute_p32_arena_layout(pm, eff_u_cap, row_bytes, false, !borrow, &lay)) {
        return kStatusInvalidSize;
    }
    if (workspace_bytes < lay.total_bytes) return kStatusWorkspaceTooSmall;

    if (pkt_count < k) return kStatusNeedMorePackets;
    if (pkt_count > k_plus_2) return kStatusInvalidArgument;
    if (pkt_ids == nullptr || pkt_slots == nullptr || out_sources == nullptr) {
        return kStatusInvalidArgument;
    }

    const size_t num_slots = borrow ? k_plus_2 : pkt_count;
    const size_t pid_bytes = pkt_count * sizeof(uint32_t);
    const size_t pslot_tbl_bytes = num_slots * sizeof(uint8_t*);
    const size_t osrc_tbl_bytes = k * sizeof(uint8_t*);
    if (!span_valid(pkt_ids, pid_bytes) || !span_valid(pkt_slots, pslot_tbl_bytes) ||
        !span_valid(out_sources, osrc_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    if (ranges_overlap(workspace, workspace_bytes, pkt_ids, pid_bytes) ||
        ranges_overlap(workspace, workspace_bytes, pkt_slots, pslot_tbl_bytes) ||
        ranges_overlap(workspace, workspace_bytes, out_sources, osrc_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    if (caller_opts != nullptr) {
        if (ranges_overlap(caller_opts, kV2OptionsSize, pkt_ids, pid_bytes) ||
            ranges_overlap(caller_opts, kV2OptionsSize, pkt_slots, pslot_tbl_bytes) ||
            ranges_overlap(caller_opts, kV2OptionsSize, out_sources, osrc_tbl_bytes)) {
            return kStatusInvalidArgument;
        }
    }

    for (size_t m = 0u; m < num_slots; ++m) {
        if (pkt_slots[m] == nullptr || !span_valid(pkt_slots[m], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow && !is_aligned_64(pkt_slots[m])) {
            return kStatusBadAlignment;
        }
        if (ranges_overlap(workspace, workspace_bytes, pkt_slots[m], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow) {
            if (ranges_overlap(pkt_slots[m], row_bytes, pkt_ids, pid_bytes) ||
                ranges_overlap(pkt_slots[m], row_bytes, pkt_slots, pslot_tbl_bytes) ||
                ranges_overlap(pkt_slots[m], row_bytes, out_sources, osrc_tbl_bytes) ||
                (caller_opts != nullptr &&
                 ranges_overlap(pkt_slots[m], row_bytes, caller_opts, kV2OptionsSize))) {
                return kStatusInvalidArgument;
            }
        }
    }
    for (size_t i = 0u; i < k; ++i) {
        if (out_sources[i] == nullptr || !span_valid(out_sources[i], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow && !is_aligned_64(out_sources[i])) {
            return kStatusBadAlignment;
        }
        if (ranges_overlap(workspace, workspace_bytes, out_sources[i], row_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, pkt_ids, pid_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, pkt_slots, pslot_tbl_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, out_sources, osrc_tbl_bytes) ||
            (caller_opts != nullptr &&
             ranges_overlap(out_sources[i], row_bytes, caller_opts, kV2OptionsSize))) {
            return kStatusInvalidArgument;
        }
    }

    // Duplicate packet ID check (strictly increasing or O(N log N) sort check)
    uint32_t num_surv_sys = 0u;
    bool ids_strict_inc = true;
    for (size_t j = 0u; j < pkt_count; ++j) {
        if (pkt_ids[j] < pm.k) ++num_surv_sys;
        if (j > 0u && pkt_ids[j] <= pkt_ids[j - 1u]) ids_strict_inc = false;
    }

    const size_t arena_cap = workspace_bytes - lay.staging_bytes;
    uint8_t* staging_base = static_cast<uint8_t*>(workspace) + arena_cap;

    BumpArena arena;
    arena.init(workspace, arena_cap);

    uint8_t*  sys_present = arena.alloc<uint8_t>((k + 7u) / 8u);
    uint16_t* out_to_slot = arena.alloc<uint16_t>(k);
    if (!sys_present || !out_to_slot) return kStatusWorkspaceTooSmall;

    if (!ids_strict_inc) {
        const size_t dm = arena.mark();
        AddrEntry* id_ent = arena.alloc<AddrEntry>(pkt_count);
        if (!id_ent) return kStatusWorkspaceTooSmall;
        for (size_t j = 0u; j < pkt_count; ++j) {
            id_ent[j] = AddrEntry{static_cast<uintptr_t>(pkt_ids[j]), static_cast<uint32_t>(j), 0u};
        }
        sort_addr_entries_fast(id_ent, pkt_count, &arena);
        for (size_t j = 1u; j < pkt_count; ++j) {
            if (id_ent[j].lo == id_ent[j - 1u].lo) return kStatusDuplicatePacket;
        }
        arena.rewind(dm);
    }

    std::memset(sys_present, 0, (k + 7u) / 8u);
    for (size_t i = 0u; i < k; ++i) out_to_slot[i] = 0xFFFFu;
    for (size_t j = 0u; j < pkt_count; ++j) {
        if (pkt_ids[j] < pm.k) {
            const uint32_t sid = pkt_ids[j];
            sys_present[sid >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (sid & 7u));
        }
    }

    // Pointer overlap & aliasing preflight (100% identical ABI contract to BLOCK_PC)
    {
        const size_t sort_mark = arena.mark();
        AddrEntry* s_ent = arena.alloc<AddrEntry>(num_slots);
        AddrEntry* o_ent = arena.alloc<AddrEntry>(k);
        if (!s_ent || !o_ent) return kStatusWorkspaceTooSmall;

        bool s_sorted = true;
        for (size_t m = 0u; m < num_slots; ++m) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(pkt_slots[m]);
            s_ent[m] = AddrEntry{lo, static_cast<uint32_t>(m), 0u};
            if (m > 0u && (borrow ? (lo < s_ent[m - 1u].lo + row_bytes) : (lo < s_ent[m - 1u].lo))) {
                s_sorted = false;
            }
        }
        if (!s_sorted) {
            sort_addr_entries_fast(s_ent, num_slots, &arena);
            if (borrow) {
                for (size_t m = 1u; m < num_slots; ++m) {
                    if (s_ent[m].lo < s_ent[m - 1u].lo + row_bytes) return kStatusInvalidArgument;
                }
            }
        }
        bool o_sorted = true;
        for (size_t i = 0u; i < k; ++i) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(out_sources[i]);
            o_ent[i] = AddrEntry{lo, static_cast<uint32_t>(i), 0u};
            if (i > 0u && lo < o_ent[i - 1u].lo + row_bytes) o_sorted = false;
        }
        if (!o_sorted) {
            sort_addr_entries_fast(o_ent, k, &arena);
            for (size_t i = 1u; i < k; ++i) {
                if (o_ent[i].lo < o_ent[i - 1u].lo + row_bytes) return kStatusInvalidArgument;
            }
        }
        size_t si = 0u, oi = 0u;
        while (si < num_slots && oi < k) {
            const uintptr_t s_lo = s_ent[si].lo;
            const uintptr_t o_lo = o_ent[oi].lo;
            if (s_lo + row_bytes <= o_lo) ++si;
            else if (o_lo + row_bytes <= s_lo) ++oi;
            else {
                if (!borrow || s_lo != o_lo) return kStatusInvalidArgument;
                const uint32_t slot_m = s_ent[si].idx;
                const uint32_t out_i = o_ent[oi].idx;
                const bool slot_is_surv_sys = (slot_m < pkt_count) && (pkt_ids[slot_m] < pm.k);
                const bool out_is_surv_sys = ((sys_present[out_i >> 3u] >> (out_i & 7u)) & 1u) != 0u;
                if (slot_is_surv_sys) {
                    if (pkt_ids[slot_m] != out_i) return kStatusInvalidArgument;
                } else {
                    if (out_is_surv_sys) return kStatusInvalidArgument;
                }
                out_to_slot[out_i] = static_cast<uint16_t>(slot_m);
                ++si;
                ++oi;
            }
        }
        arena.rewind(sort_mark);
    }

    // Store packet row index in out_to_slot[sid] for every surviving systematic packet
    // (disjoint from missing systematics, which use out_to_slot for destination slots!)
    for (size_t j = 0u; j < pkt_count; ++j) {
        if (pkt_ids[j] < pm.k) {
            out_to_slot[pkt_ids[j]] = static_cast<uint16_t>(j);
        }
    }

    // Zero-loss fastpath when ALL K systematics arrived and NO redundant repairs need checking
    if (num_surv_sys == pm.k && pkt_count == k) {
        for (size_t j = 0u; j < pkt_count; ++j) {
            const uint32_t sid = pkt_ids[j];
            if (out_sources[sid] != pkt_slots[j]) {
                std::memcpy(out_sources[sid], pkt_slots[j], row_bytes);
            }
        }
        if (opt_diag != nullptr) {
            std::memset(opt_diag, 0, sizeof(*opt_diag));
            opt_diag->workspace_used_bytes = arena.peak;
        }
        return kStatusOk;
    }

    // 1. Derive keys & allocate persistent decoder prefix
    P32Keys keys{};
    derive_p32_keys(opts, &keys);

    const size_t max_pre_nnz = static_cast<size_t>(pm.c0 + pm.c1) * n;
    const size_t tag_stride = (pm.tag_dim == 2u) ? 2u : 3u;
    const size_t xi_words = (k + 31u + 63u) / 64u + 1u;
    const size_t M = pkt_count + s;

    uint32_t* pre_off    = arena.alloc<uint32_t>(s + 1u);
    const size_t pre_cols_mark = arena.mark();
    uint16_t* pre_cols   = arena.alloc<uint16_t>(max_pre_nnz);
    if (!pre_off || !pre_cols) return kStatusWorkspaceTooSmall;

    uint64_t tag_R_stack[3u * 96u];
    uint32_t pre_nnz = 0u;
    uint8_t* tag_coords_tmp = arena.alloc<uint8_t>(n * tag_stride);
    if (!tag_coords_tmp) return kStatusWorkspaceTooSmall;
    {
        const int32_t prc = build_p32_precode_and_tags(
            pm, keys, *kt, pre_off, pre_cols, &pre_nnz, tag_coords_tmp, tag_R_stack, &arena);
        if (prc != kStatusOk) return prc;
    }
    // Trim pre_cols to exact pre_nnz (C++20 P0593R6 lifetime) and pack tag_coords tightly right after!
    const size_t pre_cnt = (pre_nnz > 0u) ? static_cast<size_t>(pre_nnz) : size_t{1u};
    pre_cols = static_cast<uint16_t*>(
        std::memmove(pre_cols, pre_cols, pre_cnt * sizeof(uint16_t)));
    const size_t trimmed_pre_end = pre_cols_mark + align_up_64(pre_cnt * sizeof(uint16_t));
    arena.rewind(trimmed_pre_end);
    void* tag_raw = arena.alloc_bytes(n * tag_stride);
    if (!tag_raw) return kStatusWorkspaceTooSmall;
    uint8_t* tag_coords = static_cast<uint8_t*>(
        std::memmove(tag_raw, tag_coords_tmp, n * tag_stride));

    uint16_t* L         = arena.alloc<uint16_t>(k);
    uint16_t* P0        = arena.alloc<uint16_t>(k);
    uint8_t*  G_blocks  = arena.alloc<uint8_t>(k);
    uint64_t* xi_buf    = arena.alloc<uint64_t>(xi_words);
    uint16_t* C         = arena.alloc<uint16_t>(n);
    uint16_t* O         = arena.alloc<uint16_t>(M);
    if (!L || !P0 || !G_blocks || !xi_buf || !C || !O) return kStatusWorkspaceTooSmall;

    // Grounded spanning forest (decoder only needs L[0..k-1]!)
    {
        GroundedForest gf{};
        if (!build_p32_grounded_forest(pm, pre_off, pre_cols, false, L, &arena, &gf)) {
            return kStatusNeedMorePackets;
        }
    }
    build_p32_systematic_transform(pm, keys, *kt, P0, G_blocks, nullptr, xi_buf);

    // Sample received repair supports directly into rep_supp[row * max_supp_deg]
    // (0 extra arena bytes beyond the budgeted k_plus_2 * max_supp_deg prefix!).
    const uint32_t num_rep = static_cast<uint32_t>(pkt_count) - num_surv_sys;
    uint16_t* rep_supp = arena.alloc<uint16_t>(pkt_count * pm.max_supp_deg);
    if (!rep_supp) return kStatusWorkspaceTooSmall;

    if (num_rep > 0u) {
        if (num_rep == pkt_count) {
            const int32_t src = sample_pc_support_batch(
                pm, keys.pc, *kt, pkt_ids, 0u, pkt_count, rep_supp);
            if (src != kStatusOk) return src;
        } else {
            uint32_t chunk_ids[64];
            uint32_t chunk_rows[64];
            uint16_t chunk_cols[64u * 6u];
            size_t cnt = 0u;
            auto flush_chunk = [&]() noexcept -> int32_t {
                if (cnt == 0u) return kStatusOk;
                const int32_t src = sample_pc_support_batch(
                    pm, keys.pc, *kt, chunk_ids, 0u, cnt, chunk_cols);
                if (src != kStatusOk) return src;
                for (size_t ci = 0u; ci < cnt; ++ci) {
                    std::memcpy(
                        rep_supp + static_cast<size_t>(chunk_rows[ci]) * pm.max_supp_deg,
                        chunk_cols + ci * pm.max_supp_deg,
                        static_cast<size_t>(pm.max_supp_deg) * sizeof(uint16_t));
                }
                cnt = 0u;
                return kStatusOk;
            };
            for (size_t j = 0u; j < pkt_count; ++j) {
                if (pkt_ids[j] >= pm.k) {
                    chunk_ids[cnt] = pkt_ids[j];
                    chunk_rows[cnt] = static_cast<uint32_t>(j);
                    ++cnt;
                    if (cnt == 64u) {
                        const int32_t src = flush_chunk();
                        if (src != kStatusOk) return src;
                    }
                }
            }
            const int32_t src = flush_chunk();
            if (src != kStatusOk) return src;
        }
    }

    // Per-block 8x8 F2 RREF on surviving systematic rows (0 extra bytes: stored in rep_supp[row * max_supp_deg]!).
    // Also precomputes raw_acc into p[1..2] once (avoiding 22x+ recomputation in F/H, TT, and Step 6)!
    bool any_block_rref = false;
    if (num_surv_sys > 0u) {
        const uint32_t kb = pm.k / 8u;
        for (uint32_t bj = 0u; bj < kb; ++bj) {
            const uint8_t pres = sys_present[bj];
            if (pres == 0u) continue;
            const uint32_t blk_base = bj * 8u;
            if (pres == 0xFFu) {
                uint64_t ginv64 = 0u;
                (void)invert_f2_8x8_u64(load_le64(G_blocks + blk_base), &ginv64);
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint8_t cm = static_cast<uint8_t>((ginv64 >> (t * 8u)) & 0xFFu);
                    const uint8_t gm = static_cast<uint8_t>(uint8_t{1u} << t);
                    const uint32_t raw_acc = p32_raw_qtoe_at(xi_buf, P0[blk_base + t]);
                    uint16_t* dst = rep_supp + static_cast<size_t>(out_to_slot[blk_base + t]) * pm.max_supp_deg;
                    dst[0] = static_cast<uint16_t>((static_cast<uint16_t>(cm) << 8u) | gm);
                    dst[1] = static_cast<uint16_t>(raw_acc & 0xFFFFu);
                    dst[2] = static_cast<uint16_t>(raw_acc >> 16u);
                    dst[3] = 0xFFFFu;
                    dst[4] = 0xFFFFu;
                }
                any_block_rref = true;
                continue;
            }
            uint32_t m_cnt = 0u;
            uint16_t rows_idx[8];
            uint64_t g_mat = 0u;
            uint64_t c_mat = 0u;
            uint32_t pm_bits = pres;
            while (pm_bits != 0u) {
                const uint32_t s_i = portable_ctz64(pm_bits);
                pm_bits &= (pm_bits - 1u);
                const uint32_t sid = blk_base + s_i;
                rows_idx[m_cnt] = out_to_slot[sid];
                g_mat |= static_cast<uint64_t>(G_blocks[sid]) << (m_cnt * 8u);
                c_mat |= static_cast<uint64_t>(uint8_t{1u} << s_i) << (m_cnt * 8u);
                ++m_cnt;
            }
            if (m_cnt >= 2u) {
                const uint64_t active_mask = 0x0101010101010101ULL & ((uint64_t{1u} << (m_cnt * 8u)) - 1u);
                uint32_t piv = 0u;
                for (uint32_t col = 0u; col < 8u && piv < m_cnt; ++col) {
                    const uint32_t sh = piv * 8u;
                    const uint64_t col_mask = (g_mat >> col) & (active_mask & (UINT64_MAX << sh));
                    if (col_mask == 0u) continue;
                    const uint32_t piv_sh = portable_ctz64(col_mask);
                    const uint64_t pg = (g_mat >> piv_sh) & 0xFFu;
                    const uint64_t rc = (g_mat >> sh) & 0xFFu;
                    const uint64_t diff = pg ^ rc;
                    g_mat ^= (diff << sh) ^ (diff << piv_sh);
                    const uint64_t pc = (c_mat >> piv_sh) & 0xFFu;
                    const uint64_t crc = (c_mat >> sh) & 0xFFu;
                    const uint64_t cdiff = pc ^ crc;
                    c_mat ^= (cdiff << sh) ^ (cdiff << piv_sh);
                    const uint64_t elim = ((g_mat >> col) & active_mask) & ~(uint64_t{1u} << sh);
                    g_mat ^= elim * pg;
                    c_mat ^= elim * pc;
                    ++piv;
                }
                any_block_rref = true;
            }
            uint32_t blk_qtoe[8];
            uint8_t blk_qtoe_loaded = 0u;
            for (uint32_t t = 0u; t < m_cnt; ++t) {
                const uint8_t gm = static_cast<uint8_t>((g_mat >> (t * 8u)) & 0xFFu);
                const uint8_t cm = static_cast<uint8_t>((c_mat >> (t * 8u)) & 0xFFu);
                uint32_t raw_acc = 0u;
                uint32_t gbits = gm;
                while (gbits != 0u) {
                    const uint32_t bit_j = portable_ctz64(gbits);
                    gbits &= (gbits - 1u);
                    if (((blk_qtoe_loaded >> bit_j) & 1u) == 0u) {
                        blk_qtoe[bit_j] = p32_raw_qtoe_at(xi_buf, P0[blk_base + bit_j]);
                        blk_qtoe_loaded = static_cast<uint8_t>(blk_qtoe_loaded | (uint8_t{1u} << bit_j));
                    }
                    raw_acc ^= blk_qtoe[bit_j];
                }
                uint16_t* dst = rep_supp + static_cast<size_t>(rows_idx[t]) * pm.max_supp_deg;
                dst[0] = static_cast<uint16_t>((static_cast<uint16_t>(cm) << 8u) | gm);
                dst[1] = static_cast<uint16_t>(raw_acc & 0xFFFFu);
                dst[2] = static_cast<uint16_t>(raw_acc >> 16u);
                dst[3] = 0xFFFFu;
                dst[4] = 0xFFFFu;
            }
        }
    }

    const P32RowSource rsrc{
        &pm, pkt_ids, static_cast<uint32_t>(pkt_count), num_surv_sys,
        rep_supp, out_to_slot, pre_off, pre_cols, L, P0, G_blocks, xi_buf, static_cast<uint32_t>(J)
    };

    // 2. Phase 1: Inactivation Peeling
    uint32_t u = 0u;
    if (!run_p32_inactivation_peel(rsrc, C, O, &u, &arena)) {
        return kStatusWorkspaceTooSmall;
    }
    if (opts.u_cap != 0u && u > eff_u_cap) return kStatusCapacityExceeded;
    const int32_t alloc_fail_rc = (u > eff_u_cap) ? kStatusCapacityExceeded : kStatusWorkspaceTooSmall;
    uint16_t* pf_cols = arena.alloc<uint16_t>(static_cast<size_t>(u) + kP32H);
    if (!pf_cols) return alloc_fail_rc;
    uint16_t* piv_cols  = pf_cols;
    uint16_t* free_cols = pf_cols + u;
    const uint32_t p0 = static_cast<uint32_t>(n) - u;
    const uint32_t q  = static_cast<uint32_t>(M) - p0;

    // In-place pivot-last reordering on rep_supp (repairs) & pre_cols (precode), plus inline 0/1/2
    // leaf packing into p[3..4] for systematic pivots (+0 B workspace RAM!).
    // Eliminates all `c != piv_col` branches in F/H, TT, Step 1, and Step 6!
    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = C[step];
        const uint16_t row = O[step];
        if (row < pkt_count) {
            const uint32_t pid = pkt_ids[row];
            uint16_t* p = rep_supp + static_cast<size_t>(row) * pm.max_supp_deg;
            if (pid >= k) {
                const uint32_t rlen = (pm.max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
                const uint32_t last = rlen - 1u;
                if (p[last] != piv_col) {
                    for (uint32_t t = 0u; t < last; ++t) {
                        if (p[t] == piv_col) {
                            p[t] = p[last];
                            p[last] = piv_col;
                            break;
                        }
                    }
                }
            } else {
                uint32_t gmask = static_cast<uint32_t>(p[0] & 0xFFu);
                const uint32_t blk_base = pid & ~7u;
                uint16_t leaves[16];
                uint32_t cnt = 0u;
                while (gmask != 0u) {
                    const uint32_t bit_j = portable_ctz64(gmask);
                    gmask &= (gmask - 1u);
                    const uint32_t pos = P0[blk_base + bit_j];
                    const uint16_t c0 = L[pos];
                    bool f0 = false;
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        if (leaves[t] == c0) { leaves[t] = leaves[--cnt]; f0 = true; break; }
                    }
                    if (!f0) leaves[cnt++] = c0;
                    if (pos >= 8u) {
                        const uint16_t c1 = L[pos - 8u];
                        bool f1 = false;
                        for (uint32_t t = 0u; t < cnt; ++t) {
                            if (leaves[t] == c1) { leaves[t] = leaves[--cnt]; f1 = true; break; }
                        }
                        if (!f1) leaves[cnt++] = c1;
                    }
                }
                for (uint32_t t = 0u; t < cnt; ++t) {
                    if (leaves[t] == piv_col) { leaves[t] = leaves[--cnt]; break; }
                }
                if (cnt == 0u) {
                    p[3] = 0xFFFEu;
                    p[4] = 0xFFFFu;
                } else if (cnt == 1u) {
                    p[3] = leaves[0];
                    p[4] = 0xFFFFu;
                } else if (cnt == 2u) {
                    p[3] = leaves[0];
                    p[4] = leaves[1];
                }
            }
        } else {
            const uint32_t pr = row - static_cast<uint32_t>(pkt_count);
            const uint32_t beg = pre_off[pr];
            const uint32_t end = pre_off[pr + 1u];
            if (end > beg) {
                const uint32_t last = end - 1u;
                if (pre_cols[last] != piv_col) {
                    for (uint32_t idx = beg; idx < last; ++idx) {
                        if (pre_cols[idx] == piv_col) {
                            pre_cols[idx] = pre_cols[last];
                            pre_cols[last] = piv_col;
                            break;
                        }
                    }
                }
            }
        }
    }

    // 3. Phase 2: Deferred-panel Symbolic F/H + M4RI RREF -> Q_top, Q_bot, Y panels
    const size_t after_prefix_mark = arena.mark();
    const uint32_t q_blk  = (q + 7u) / 8u;
    const uint32_t m3     = 3u * pm.tag_m;
    const uint32_t m3_blk = (m3 + 7u) / 8u;
    const size_t q_panel_words = ((static_cast<size_t>(q_blk) + 1u) * q_blk > 0u)
                                     ? ((static_cast<size_t>(q_blk) + 1u) * q_blk)
                                     : 1u;

    uint32_t rank_r = 0u, free_f = 0u, q_chk = 0u, r_blk = 0u, chk_blk = 0u, f_blk = 0u;
    uint64_t* Q_all_panels = nullptr;
    uint64_t* Q_top_panels = nullptr;
    uint64_t* Q_bot_panels = nullptr;
    uint64_t* Y_panels     = nullptr;

    if (q > 0u && u > 0u) {
        const uint32_t u_words = (u + 63u) / 64u;
        const uint32_t q_words = (q + 63u) / 64u;
        const uint32_t row_words = u_words + q_words;
        const size_t row_bytes_u64 = static_cast<size_t>(row_words) * sizeof(uint64_t);

        uint64_t* H_aug = arena.alloc<uint64_t>(static_cast<size_t>(q) * row_words);
        const size_t after_h_mark = arena.mark();
        if (!H_aug) return alloc_fail_rc;
        std::memset(H_aug, 0, static_cast<size_t>(q) * row_words * sizeof(uint64_t));

        // Compute symbolic F in full or column-word slabs via coarse SIMD p32_symbolic_f_and_h!
        const size_t avail_f = arena.remaining();
        const size_t n_word_bytes = static_cast<size_t>(n) * sizeof(uint64_t);
        const size_t max_slab_w = (avail_f > 64u) ? ((avail_f - 64u) / n_word_bytes) : 0u;
        if (max_slab_w == 0u) return alloc_fail_rc;
        const uint32_t slab_w = (max_slab_w < u_words) ? static_cast<uint32_t>(max_slab_w) : u_words;
        uint64_t* F = arena.alloc<uint64_t>(static_cast<size_t>(n) * slab_w);
        if (!F) return alloc_fail_rc;

        P32DecodeStripPlan sym_plan{};
        sym_plan.pkt_ids = pkt_ids;
        sym_plan.rep_supp = rep_supp;
        sym_plan.out_to_slot = out_to_slot;
        sym_plan.pre_off = pre_off;
        sym_plan.pre_cols = pre_cols;
        sym_plan.L = L;
        sym_plan.P0 = P0;
        sym_plan.xi_words = xi_buf;
        sym_plan.C = C;
        sym_plan.O = O;
        sym_plan.k = static_cast<uint32_t>(k);
        sym_plan.n = static_cast<uint32_t>(n);
        sym_plan.J = static_cast<uint32_t>(J);
        sym_plan.pkt_count = static_cast<uint32_t>(pkt_count);
        sym_plan.num_surv_sys = num_surv_sys;
        sym_plan.max_supp_deg = pm.max_supp_deg;
        sym_plan.p0 = p0;
        sym_plan.u = u;
        sym_plan.q = q;

        for (uint32_t w0 = 0u; w0 < u_words; w0 += slab_w) {
            const uint32_t sw = (u_words - w0 < slab_w) ? (u_words - w0) : slab_w;
            const size_t sw_bytes = static_cast<size_t>(sw) * sizeof(uint64_t);
            std::memset(F, 0, static_cast<size_t>(n) * sw_bytes);
            const uint32_t i_beg = w0 * 64u;
            const uint32_t i_end = ((w0 + sw) * 64u < u) ? ((w0 + sw) * 64u) : u;
            for (uint32_t i = i_beg; i < i_end; ++i) {
                F[static_cast<size_t>(C[p0 + i]) * sw + ((i >> 6u) - w0)] = uint64_t{1u} << (i & 63u);
            }
            kt->p32_symbolic_f_and_h(&sym_plan, F, H_aug, w0, sw, u_words, row_words);
        }
        arena.rewind(after_h_mark);

        // Coarse M4RI RREF (6-bit Gray code when 64-entry table fits in arena slack, else 4-bit!)
        const size_t row_bytes_u64_chk = row_bytes_u64;
        const size_t need_64 = align_up_64(size_t{64u} * row_bytes_u64_chk) + align_up_64(u);
        const uint32_t tbl_entries = (arena.remaining() >= need_64) ? 64u : 16u;
        uint64_t* m4ri_tbl = arena.alloc<uint64_t>(static_cast<size_t>(tbl_entries) * row_words);
        uint8_t*  is_piv   = arena.alloc<uint8_t>(u);
        if (!m4ri_tbl || !is_piv) return alloc_fail_rc;
        std::memset(is_piv, 0, u);
        rank_r = kt->m4ri_rref(H_aug, m4ri_tbl, tbl_entries, is_piv, piv_cols, q, u, row_words);

        free_f = u - rank_r;
        if (free_f > kP32H) return kStatusNeedMorePackets;
        uint32_t fi = 0u;
        for (uint32_t c = 0u; c < u; ++c) {
            if (is_piv[c] == 0u) free_cols[fi++] = static_cast<uint16_t>(c);
        }
        arena.rewind(after_h_mark);

        r_blk = (rank_r + 7u) / 8u;
        q_chk = q - rank_r;
        chk_blk = (q_chk + 7u) / 8u;
        f_blk = (free_f + 7u) / 8u;
        const size_t y_panel_words = (static_cast<size_t>(r_blk) * f_blk > 0u)
                                         ? (static_cast<size_t>(r_blk) * f_blk) : 1u;
        uint64_t* Q_tmp = arena.alloc<uint64_t>(q_panel_words);
        uint64_t* Y_tmp = arena.alloc<uint64_t>(y_panel_words);
        if (!Q_tmp || !Y_tmp) return alloc_fail_rc;

        uint64_t* Q_top_tmp = Q_tmp;
        uint64_t* Q_bot_tmp = Q_tmp + static_cast<size_t>(r_blk) * q_blk;
        for (uint32_t bi = 0u; bi < r_blk; ++bi) {
            for (uint32_t bj = 0u; bj < q_blk; ++bj) {
                Q_top_tmp[static_cast<size_t>(bi) * q_blk + bj] =
                    pack_8x8_gfni_block_aligned(H_aug, row_words, rank_r, q, bi, bj, u_words);
            }
        }
        for (uint32_t bi = 0u; bi < chk_blk; ++bi) {
            for (uint32_t bj = 0u; bj < q_blk; ++bj) {
                Q_bot_tmp[static_cast<size_t>(bi) * q_blk + bj] =
                    pack_8x8_gfni_block_aligned(H_aug + static_cast<size_t>(rank_r) * row_words,
                                                row_words, q_chk, q, bi, bj, u_words);
            }
        }
        for (uint32_t bi = 0u; bi < r_blk; ++bi) {
            for (uint32_t bj = 0u; bj < f_blk; ++bj) {
                uint64_t mat = 0u;
                for (uint32_t ri = 0u; ri < 8u; ++ri) {
                    const uint32_t row = bi * 8u + ri;
                    if (row >= rank_r) break;
                    const uint64_t* hr = H_aug + static_cast<size_t>(row) * row_words;
                    uint8_t mask = 0u;
                    for (uint32_t cj = 0u; cj < 8u; ++cj) {
                        const uint32_t fc = bj * 8u + cj;
                        if (fc >= free_f) break;
                        const uint32_t orig_c = free_cols[fc];
                        if (((hr[orig_c >> 6u] >> (orig_c & 63u)) & 1u) != 0u) {
                            mask = static_cast<uint8_t>(mask | (uint8_t{1u} << cj));
                        }
                    }
                    mat |= static_cast<uint64_t>(mask) << ((7u - ri) * 8u);
                }
                Y_tmp[static_cast<size_t>(bi) * f_blk + bj] = mat;
            }
        }

        arena.rewind(after_prefix_mark);
        void* q_raw = arena.alloc_bytes(q_panel_words * sizeof(uint64_t));
        if (!q_raw) return alloc_fail_rc;
        Q_all_panels = static_cast<uint64_t*>(
            std::memmove(q_raw, Q_tmp, q_panel_words * sizeof(uint64_t)));
        void* y_raw = arena.alloc_bytes(y_panel_words * sizeof(uint64_t));
        if (!y_raw) return alloc_fail_rc;
        Y_panels = static_cast<uint64_t*>(
            std::memmove(y_raw, Y_tmp, y_panel_words * sizeof(uint64_t)));
        Q_top_panels = Q_all_panels;
        Q_bot_panels = Q_all_panels + static_cast<size_t>(r_blk) * q_blk;
    } else {
        if (u > kP32H) return kStatusNeedMorePackets;
        rank_r = 0u; free_f = u; q_chk = q; r_blk = 0u; chk_blk = (q + 7u) / 8u; f_blk = (u + 7u) / 8u;
        Q_all_panels = arena.alloc<uint64_t>(q_panel_words);
        Y_panels     = arena.alloc<uint64_t>(1u);
        if (!Q_all_panels || !Y_panels) return kStatusWorkspaceTooSmall;
        Q_top_panels = Q_all_panels;
        Q_bot_panels = Q_all_panels;
        for (uint32_t bi = 0u; bi < chk_blk; ++bi) {
            for (uint32_t bj = 0u; bj < q_blk; ++bj) {
                uint64_t mat = 0u;
                if (bi == bj) {
                    for (uint32_t ri = 0u; ri < 8u; ++ri) {
                        if (bi * 8u + ri < q) mat |= static_cast<uint64_t>(uint8_t{1u} << ri) << ((7u - ri) * 8u);
                    }
                }
                Q_bot_panels[static_cast<size_t>(bi) * q_blk + bj] = mat;
            }
        }
        for (uint32_t c = 0u; c < u; ++c) free_cols[c] = static_cast<uint16_t>(c);
    }

    // 4. Allocate remaining persistent PackedPanels & Phase 3B (TT[n] 64-bit tags -> U_p, R, 32 x f pencil!)
    PencilSchedule* pencil = arena.alloc<PencilSchedule>(1u);
    uint64_t* orig_AB      = arena.alloc<uint64_t>(64u);
    uint64_t* U_p_panels   = arena.alloc<uint64_t>((r_blk > 0u) ? (size_t{kP32H2Blk} * r_blk) : 1u);
    uint64_t* R_panels     = arena.alloc<uint64_t>(size_t{kP32H2Blk} * m3_blk);
    if (!pencil || !orig_AB || !U_p_panels || !R_panels) return alloc_fail_rc;
    uint64_t* orig_A = orig_AB;
    uint64_t* orig_B = orig_AB + 32u;

    // Pack R_panels (64 x 3m)
    for (uint32_t bj = 0u; bj < m3_blk; ++bj) {
        const uint32_t b_base = bj * 8u;
        const uint32_t b_lim = (b_base + 8u <= m3) ? 8u : (m3 - b_base);
        uint64_t col_b[8] = {};
        for (uint32_t cj = 0u; cj < b_lim; ++cj) {
            const uint64_t w = tag_R_stack[b_base + cj];
            const uint32_t sh = cj * 8u;
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                col_b[bi] |= ((w >> (bi * 8u)) & 0xFFu) << sh;
            }
        }
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            R_panels[static_cast<size_t>(bi) * m3_blk + bj] = pack_8x8_gfni_from_col_bytes(col_b[bi]);
        }
    }

    // Phase 3B: Reverse 64-bit tag propagation TT[n] -> U_p_panels & 32 x free_f pencil
    {
        const size_t mark_tt = arena.mark();
        uint64_t* TT = arena.alloc<uint64_t>(n);
        uint64_t* TT_piv = (rank_r > 0u) ? arena.alloc<uint64_t>(rank_r) : nullptr;
        if (!TT || (rank_r > 0u && !TT_piv)) return alloc_fail_rc;

        for (uint32_t c = 0u; c < n; ++c) TT[c] = eval_p32_tag64(pm, c, tag_coords, tag_R_stack);

        // Reverse 64-bit tag propagation using precomputed raw_acc (p[1..2]), inline leaves (p[3..4]),
        // and pivot-last rep_supp/pre_cols (zero bitrev32, zero Toeplitz recomputation, zero != piv_col)!
        for (uint32_t step = p0; step > 0u; --step) {
            const uint32_t k_idx = step - 1u;
            const uint16_t piv_col = C[k_idx];
            const uint16_t row = O[k_idx];
            const uint64_t tj = TT[piv_col];
            if (tj == 0u) continue;
            if (row < pkt_count) {
                const uint32_t pid = pkt_ids[row];
                const uint16_t* p = rep_supp + static_cast<size_t>(row) * pm.max_supp_deg;
                if (pid < k) {
                    const uint16_t tag3 = p[3];
                    if (tag3 != 0xFFFFu) {
                        if (tag3 != 0xFFFEu) {
                            TT[tag3] ^= tj;
                            if (p[4] != 0xFFFFu) TT[p[4]] ^= tj;
                        }
                    } else {
                        uint32_t gmask = static_cast<uint32_t>(p[0] & 0xFFu);
                        const uint32_t blk_base = pid & ~7u;
                        while (gmask != 0u) {
                            const uint32_t bit_j = portable_ctz64(gmask);
                            gmask &= (gmask - 1u);
                            const uint32_t pos = P0[blk_base + bit_j];
                            const uint16_t c0 = L[pos];
                            if (c0 != piv_col) TT[c0] ^= tj;
                            if (pos >= 8u) {
                                const uint16_t c1 = L[pos - 8u];
                                if (c1 != piv_col) TT[c1] ^= tj;
                            }
                        }
                    }
                    uint32_t raw_acc = static_cast<uint32_t>(p[1]) | (static_cast<uint32_t>(p[2]) << 16u);
                    while (raw_acc != 0u) {
                        const uint32_t b = portable_ctz64(raw_acc);
                        raw_acc &= (raw_acc - 1u);
                        TT[J + 31u - b] ^= tj;
                    }
                } else {
                    if (pm.max_supp_deg == 5u) {
                        TT[p[0]] ^= tj; TT[p[1]] ^= tj; TT[p[2]] ^= tj; TT[p[3]] ^= tj;
                    } else {
                        TT[p[0]] ^= tj; TT[p[1]] ^= tj; TT[p[2]] ^= tj; TT[p[3]] ^= tj;
                        if (p[5] != 0xFFFFu) TT[p[4]] ^= tj;
                    }
                }
            } else {
                const uint32_t pr = row - static_cast<uint32_t>(pkt_count);
                const uint32_t beg = pre_off[pr];
                const uint32_t end = pre_off[pr + 1u];
                if (end > beg) {
                    const uint32_t last = end - 1u;
                    for (uint32_t idx = beg; idx < last; ++idx) {
                        TT[pre_cols[idx]] ^= tj;
                    }
                }
            }
        }

        for (uint32_t i = 0u; i < rank_r; ++i) TT_piv[i] = TT[C[p0 + piv_cols[i]]];

        for (uint32_t bj = 0u; bj < r_blk; ++bj) {
            const uint32_t p_base = bj * 8u;
            const uint32_t p_lim = (p_base + 8u <= rank_r) ? 8u : (rank_r - p_base);
            uint64_t col_b[8] = {};
            for (uint32_t cj = 0u; cj < p_lim; ++cj) {
                const uint64_t w = TT_piv[p_base + cj];
                const uint32_t sh = cj * 8u;
                for (uint32_t bi = 0u; bi < 8u; ++bi) {
                    col_b[bi] |= ((w >> (bi * 8u)) & 0xFFu) << sh;
                }
            }
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                U_p_panels[static_cast<size_t>(bi) * r_blk + bj] = pack_8x8_gfni_from_col_bytes(col_b[bi]);
            }
        }

        uint64_t pen_cols[32];
        for (uint32_t c = 0u; c < free_f; ++c) pen_cols[c] = TT[C[p0 + free_cols[c]]];
        for (uint32_t bi = 0u; bi < r_blk; ++bi) {
            const uint32_t r_base = bi * 8u;
            const uint32_t r_lim = (r_base + 8u <= rank_r) ? 8u : (rank_r - r_base);
            const uint64_t* y_row = Y_panels + static_cast<size_t>(bi) * f_blk;
            for (uint32_t bj = 0u; bj < f_blk; ++bj) {
                const uint64_t mat = y_row[bj];
                if (mat == 0u) continue;
                const uint32_t c_base = bj * 8u;
                for (uint32_t ri = 0u; ri < r_lim; ++ri) {
                    uint32_t rmask = static_cast<uint32_t>((mat >> ((7u - ri) * 8u)) & 0xFFu);
                    if (rmask == 0u) continue;
                    const uint64_t tp = TT_piv[r_base + ri];
                    while (rmask != 0u) {
                        const uint32_t cj = portable_ctz64(rmask);
                        rmask &= (rmask - 1u);
                        pen_cols[c_base + cj] ^= tp;
                    }
                }
            }
        }
        arena.rewind(mark_tt);

        for (uint32_t r = 0u; r < kP32H; ++r) {
            uint64_t am = 0u, bm = 0u;
            for (uint32_t c = 0u; c < free_f; ++c) {
                if (((pen_cols[c] >> r) & 1u) != 0u) am |= (uint64_t{1u} << c);
                if (((pen_cols[c] >> (kP32H + r)) & 1u) != 0u) bm |= (uint64_t{1u} << c);
            }
            orig_A[r] = am;
            orig_B[r] = bm;
        }
    }

    if (!compile_pencil_schedule(orig_A, orig_B, kP32H, free_f, pencil)) {
        return kStatusNeedMorePackets;
    }

    // 5. Phase 4: Striped 64-byte payload execution
    const size_t e_bytes = ((q_blk > 1u) ? q_blk : 1u) * 512u;
    const size_t b_bytes = static_cast<size_t>(m3_blk) * 512u;
    const size_t p_bytes = (2u * kP32H + 2u) * 64u;
    size_t shared_compact_bytes = (b_bytes > p_bytes) ? b_bytes : p_bytes;
    size_t shared_bytes = (e_bytes > shared_compact_bytes) ? e_bytes : shared_compact_bytes;

    const size_t p4_mark = arena.mark();
    uint8_t* d_stripe     = arena.alloc<uint8_t>(n * 64u);
    uint8_t* w_buf        = arena.alloc<uint8_t>(((r_blk > 1u) ? r_blk : 1u) * 512u);
    uint8_t* shared_stage = arena.alloc<uint8_t>(shared_bytes);
    uint8_t* ab_buf       = arena.alloc<uint8_t>(kP32H2Blk * 512u);
    size_t eff_shared_bytes = shared_bytes;
    uint64_t is_p0_col_bits[288];
    const uint64_t* opt_is_p0_col = nullptr;
    if (!d_stripe || !w_buf || !shared_stage || !ab_buf) {
        // Compact streamed Phase-4 fallback when u exceeds default_ucap inside exact workspace!
        arena.rewind(p4_mark);
        d_stripe = arena.alloc<uint8_t>(n * 64u);
        ab_buf   = arena.alloc<uint8_t>(kP32H2Blk * 512u);
        w_buf    = nullptr;
        if (!d_stripe || !ab_buf) return alloc_fail_rc;
        // Expand shared_stage up to e_bytes while reserving slack for sys_leaf_pool (up to ~16 KiB)!
        const size_t avail_after_ab = arena.remaining();
        if (avail_after_ab < shared_compact_bytes) return alloc_fail_rc;
        const size_t pool_reserve = (num_surv_sys > 0u) ? align_up_64(static_cast<size_t>(num_surv_sys) * 8u) : 0u;
        size_t want_shared = shared_compact_bytes;
        if (e_bytes > want_shared && avail_after_ab > pool_reserve + shared_compact_bytes) {
            const size_t extra = (avail_after_ab - pool_reserve) & ~size_t{511u};
            if (extra > want_shared) want_shared = (extra < e_bytes) ? extra : e_bytes;
        }
        shared_stage = arena.alloc<uint8_t>(want_shared);
        if (!shared_stage) return alloc_fail_rc;
        eff_shared_bytes = want_shared;
        const size_t p0_words = (n + 63u) / 64u;
        std::memset(is_p0_col_bits, 0, p0_words * sizeof(uint64_t));
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = C[step];
            is_p0_col_bits[c >> 6u] |= (uint64_t{1u} << (c & 63u));
        }
        opt_is_p0_col = is_p0_col_bits;
    }

    // Build compact deduplicated systematic L-leaf pool in remaining arena slack (+0 B RAM!).
    // Eliminates P0/L indirection, mod-2 duplicate cancellation, and is_p0 checks on every strip!
    uint16_t* sys_leaf_pool = nullptr;
    if (num_surv_sys > 0u) {
        const size_t pool_mark = arena.mark();
        const size_t avail_u16 = (arena.remaining() & ~size_t{63u}) / sizeof(uint16_t);
        const size_t pool_cap = (avail_u16 > 65535u) ? size_t{65535u} : avail_u16;
        if (pool_cap >= 16u) {
            sys_leaf_pool = arena.alloc<uint16_t>(pool_cap);
        }
        uint32_t pool_used = 0u;
        auto pack_sys_row_leaves = [&](uint16_t* p, uint32_t pid, uint32_t skip_piv, bool filter_p0) noexcept {
            uint32_t gmask = static_cast<uint32_t>(p[0] & 0xFFu);
            const uint32_t blk_base = pid & ~7u;
            uint16_t leaves[16];
            uint32_t cnt = 0u;
            while (gmask != 0u) {
                const uint32_t bit_j = portable_ctz64(gmask);
                gmask &= (gmask - 1u);
                const uint32_t pos = P0[blk_base + bit_j];
                const uint16_t c0 = L[pos];
                bool f0 = false;
                for (uint32_t t = 0u; t < cnt; ++t) {
                    if (leaves[t] == c0) { leaves[t] = leaves[--cnt]; f0 = true; break; }
                }
                if (!f0) leaves[cnt++] = c0;
                if (pos >= 8u) {
                    const uint16_t c1 = L[pos - 8u];
                    bool f1 = false;
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        if (leaves[t] == c1) { leaves[t] = leaves[--cnt]; f1 = true; break; }
                    }
                    if (!f1) leaves[cnt++] = c1;
                }
            }
            if (skip_piv != UINT32_MAX) {
                for (uint32_t t = 0u; t < cnt; ++t) {
                    if (leaves[t] == skip_piv) { leaves[t] = leaves[--cnt]; break; }
                }
            }
            if (filter_p0) {
                uint32_t out_c = 0u;
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const uint32_t v = leaves[t];
                    if (((is_p0_col_bits[v >> 6u] >> (v & 63u)) & 1u) != 0u) {
                        leaves[out_c++] = static_cast<uint16_t>(v);
                    }
                }
                cnt = out_c;
            }
            if (cnt == 0u) {
                p[3] = 0xFFFEu; p[4] = 0xFFFFu;
            } else if (cnt == 1u) {
                p[3] = leaves[0]; p[4] = 0xFFFFu;
            } else if (cnt == 2u) {
                p[3] = leaves[0]; p[4] = leaves[1];
            } else if (sys_leaf_pool != nullptr && pool_used + cnt <= pool_cap && pool_used <= 0xFFFFu) {
                p[3] = static_cast<uint16_t>(0x8000u | cnt);
                p[4] = static_cast<uint16_t>(pool_used);
                std::memcpy(sys_leaf_pool + pool_used, leaves, static_cast<size_t>(cnt) * sizeof(uint16_t));
                pool_used += cnt;
            } else {
                p[3] = 0xFFFFu; p[4] = 0xFFFFu;
            }
        };
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t row = O[step];
            if (row < pkt_count) {
                const uint32_t pid = pkt_ids[row];
                if (pid < k) {
                    uint16_t* p = rep_supp + static_cast<size_t>(row) * pm.max_supp_deg;
                    if (p[3] == 0xFFFFu) {
                        pack_sys_row_leaves(p, pid, C[step], false);
                    }
                }
            }
        }
        const bool is_compact = (w_buf == nullptr);
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = O[p0 + m_idx];
            if (row < pkt_count) {
                const uint32_t pid = pkt_ids[row];
                if (pid < k) {
                    uint16_t* p = rep_supp + static_cast<size_t>(row) * pm.max_supp_deg;
                    pack_sys_row_leaves(p, pid, UINT32_MAX, is_compact);
                }
            }
        }
        if (sys_leaf_pool != nullptr) {
            if (pool_used > 0u) {
                sys_leaf_pool = static_cast<uint16_t*>(
                    std::memmove(sys_leaf_pool, sys_leaf_pool, static_cast<size_t>(pool_used) * sizeof(uint16_t)));
                arena.rewind(pool_mark + align_up_64(static_cast<size_t>(pool_used) * sizeof(uint16_t)));
            } else {
                arena.rewind(pool_mark);
                sys_leaf_pool = nullptr;
            }
        }
    }

    // Assign unique writable non-systematic destination slots for missing systematic packets!
    if (borrow) {
        const size_t claim_bytes = (k_plus_2 + 7u) / 8u;
        std::memset(shared_stage, 0, claim_bytes);
        for (size_t j = 0u; j < pkt_count; ++j) {
            if (pkt_ids[j] < pm.k) {
                shared_stage[j >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (j & 7u));
            }
        }
        for (size_t i = 0u; i < k; ++i) {
            if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) == 0u && out_to_slot[i] != 0xFFFFu) {
                const uint16_t m = out_to_slot[i];
                shared_stage[m >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (m & 7u));
            }
        }
        uint32_t free_cursor = 0u;
        for (size_t i = 0u; i < k; ++i) {
            if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) == 0u && out_to_slot[i] == 0xFFFFu) {
                while (free_cursor < k_plus_2 &&
                       ((shared_stage[free_cursor >> 3u] >> (free_cursor & 7u)) & 1u) != 0u) {
                    ++free_cursor;
                }
                if (free_cursor >= k_plus_2) return kStatusInternalError;
                out_to_slot[i] = static_cast<uint16_t>(free_cursor);
                shared_stage[free_cursor >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (free_cursor & 7u));
                ++free_cursor;
            }
        }
    } else {
        uint32_t next_slot = 0u;
        for (size_t i = 0u; i < k; ++i) {
            if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) == 0u) {
                out_to_slot[i] = static_cast<uint16_t>(next_slot++);
            }
        }
    }

    (void)any_block_rref;

    // Pre-pack stack-resident 32x32 GFNI pencil panels (+0 B workspace RAM!) for multi-strip packets
    PencilGfniPanels dec_pen_panels{};
    const PencilGfniPanels* dec_pen_ptr = nullptr;
    if (free_f > 0u && row_bytes > 64u) {
        pack_pencil_gfni_panels(*pencil, orig_A, orig_B, &dec_pen_panels);
        if (dec_pen_panels.valid != 0u) dec_pen_ptr = &dec_pen_panels;
    }

    // Cache pre-packed PQT GFNI panels (4 * K B) in remaining arena slack for multi-strip emission!
    uint64_t* opt_pqt_gfni = nullptr;
    const size_t pqt_bytes = align_up_64(static_cast<size_t>(k / 8u) * 4u * sizeof(uint64_t));
    if (row_bytes > 64u && arena.remaining() >= pqt_bytes) {
        opt_pqt_gfni = arena.alloc<uint64_t>(static_cast<size_t>(k / 8u) * 4u);
        if (opt_pqt_gfni != nullptr) {
            const uint32_t kb = static_cast<uint32_t>(k / 8u);
            for (uint32_t bj = 0u; bj < kb; ++bj) {
                if (sys_present[bj] == 0xFFu) continue;
                uint32_t pqt8[8];
                for (uint32_t ri = 0u; ri < 8u; ++ri) {
                    pqt8[ri] = p32_pqt_at(xi_buf, P0, bj * 8u + ri);
                }
                for (uint32_t ub = 0u; ub < 4u; ++ub) {
                    uint8_t rows[8];
                    for (uint32_t ri = 0u; ri < 8u; ++ri) {
                        rows[ri] = static_cast<uint8_t>((pqt8[ri] >> (8u * ub)) & 0xFFu);
                    }
                    opt_pqt_gfni[static_cast<size_t>(bj) * 4u + ub] = pack_8x8_gfni_rows(rows);
                }
            }
        }
    }

    P32DecodeStripPlan dec_plan{};
    dec_plan.pkt_ids = pkt_ids;
    dec_plan.rep_supp = rep_supp;
    dec_plan.out_to_slot = out_to_slot;
    dec_plan.pre_off = pre_off;
    dec_plan.pre_cols = pre_cols;
    dec_plan.L = L;
    dec_plan.P0 = P0;
    dec_plan.xi_words = xi_buf;
    dec_plan.C = C;
    dec_plan.O = O;
    dec_plan.piv_cols = piv_cols;
    dec_plan.free_cols = free_cols;
    dec_plan.tag_coords = tag_coords;
    dec_plan.Q_top_panels = Q_top_panels;
    dec_plan.Q_bot_panels = Q_bot_panels;
    dec_plan.Y_panels = Y_panels;
    dec_plan.U_p_panels = U_p_panels;
    dec_plan.R_panels = R_panels;
    dec_plan.pencil = pencil;
    dec_plan.pencil_panels = dec_pen_ptr;
    dec_plan.orig_A = orig_A;
    dec_plan.orig_B = orig_B;
    dec_plan.opt_is_p0_col = opt_is_p0_col;
    dec_plan.sys_leaf_pool = sys_leaf_pool;
    dec_plan.k = static_cast<uint32_t>(k);
    dec_plan.n = static_cast<uint32_t>(n);
    dec_plan.J = static_cast<uint32_t>(J);
    dec_plan.pkt_count = static_cast<uint32_t>(pkt_count);
    dec_plan.num_surv_sys = num_surv_sys;
    dec_plan.max_supp_deg = pm.max_supp_deg;
    dec_plan.tag_dim = pm.tag_dim;
    dec_plan.tag_m = pm.tag_m;
    dec_plan.p0 = p0;
    dec_plan.u = u;
    dec_plan.q = q;
    dec_plan.rank_r = rank_r;
    dec_plan.free_f = free_f;
    dec_plan.q_chk = q_chk;
    dec_plan.r_blk = r_blk;
    dec_plan.q_blk = q_blk;
    dec_plan.f_blk = f_blk;
    dec_plan.chk_blk = chk_blk;
    dec_plan.m3_blk = m3_blk;
    dec_plan.shared_stage_bytes = eff_shared_bytes;

    P32EmitSysPlan emit_plan{};
    emit_plan.L = L;
    emit_plan.P0 = P0;
    emit_plan.G_blocks = G_blocks;
    emit_plan.xi_words = xi_buf;
    emit_plan.opt_pqt_gfni = opt_pqt_gfni;
    emit_plan.sys_present = sys_present;
    emit_plan.out_to_slot = out_to_slot;
    emit_plan.k = static_cast<uint32_t>(k);
    emit_plan.J = static_cast<uint32_t>(J);

    const uint8_t* const* const_pkt_slots = reinterpret_cast<const uint8_t* const*>(pkt_slots);
    for (size_t off = 0u; off < row_bytes; off += 64u) {
        const size_t strip_len = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
        if (!kt->p32_solve_strip_64(&dec_plan, const_pkt_slots, off, strip_len,
                                    d_stripe, w_buf, shared_stage, ab_buf)) {
            return kStatusInconsistentEquation;
        }
        kt->p32_emit_sys_64(&emit_plan, d_stripe, borrow, pkt_slots, staging_base,
                            row_bytes, off, strip_len, ab_buf);
    }

    // 6. Final atomic publication into out_sources
    for (size_t j = 0u; j < pkt_count; ++j) {
        if (pkt_ids[j] < pm.k) {
            const uint32_t sid = pkt_ids[j];
            if (out_sources[sid] != pkt_slots[j]) {
                std::memcpy(out_sources[sid], pkt_slots[j], row_bytes);
            }
        }
    }
    for (size_t i = 0u; i < k; ++i) {
        if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) != 0u) continue;
        const uint8_t* src_slot = borrow
            ? pkt_slots[out_to_slot[i]]
            : (staging_base + static_cast<size_t>(out_to_slot[i]) * row_bytes);
        if (out_sources[i] != src_slot) {
            std::memcpy(out_sources[i], src_slot, row_bytes);
        }
    }

    if (opt_diag != nullptr) {
        opt_diag->u = u;
        opt_diag->rank_r = rank_r;
        opt_diag->free_f = free_f;
        opt_diag->pencil_core_dim = pencil->core_dim;
        opt_diag->pencil_num_chains = pencil->num_chains;
        opt_diag->pencil_total_shifts = pencil->total_shifts;
        opt_diag->workspace_used_bytes = arena.peak + lay.staging_bytes;
    }
    return kStatusOk;
}

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
int32_t p32_verify_ref_mhash_for_verify(uint32_t k,
                                        uint32_t isa,
                                        char out_mhash_hex[25],
                                        bool* out_hot_eq_ref,
                                        size_t* out_plan_bytes,
                                        void* workspace,
                                        size_t workspace_bytes) noexcept {
    PcParams pm{};
    if (!get_p32_params(k, &pm) || !out_mhash_hex || !out_hot_eq_ref || !out_plan_bytes || !workspace) {
        return kStatusInvalidArgument;
    }
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    const V2FountainKernelTable* kt = select_v2_fountain_kernels(isa);
    if (!kt) return kStatusUnsupported;

    Options opts{};
    opts.struct_size = kV2OptionsSize;
    opts.abi_version = 1u;
    opts.profile = kProfileBlockP32;
    opts.flags = kFlagRefShake128 | kFlagBorrowSource | kFlagBorrowRepair;
    opts.k = k;
    opts.packet_bytes = 64u;
    opts.stripe_group_count = 1u;
    opts.isa = isa;

    P32Keys keys{};
    derive_p32_keys(opts, &keys);

    BumpArena arena;
    arena.init(workspace, workspace_bytes);

    CompiledP32Encoder enc{};
    const int32_t crc = compile_p32_encoder(pm, keys, *kt, &arena, &enc);
    if (crc != kStatusOk) return crc;
    *out_plan_bytes = enc.plan_bytes;

    // Reproduce exact pack_2b:644-654 MT19937 data stream (continues right after xi!)
    const uint32_t seed = (k == 1024u) ? 96197u : ((k == 4096u) ? 99269u : 111557u);
    P32PyMt19937 rng;
    rng.init_seed_u32(seed);
    for (uint32_t i = k - 1u; i > 0u; --i) (void)rng.randbelow(i + 1u);
    for (uint32_t b = 0u; b < k / 8u; ++b) {
        uint8_t u[8], inv_u[8];
        for (;;) {
            for (uint32_t r = 0u; r < 8u; ++r) u[r] = static_cast<uint8_t>(rng.getrandbits_le32(8u));
            if (invert_f2_8x8(u, inv_u)) break;
        }
    }
    const uint32_t num_u32 = (k + 31u + 31u) / 32u;
    for (uint32_t wi = 0u; wi < num_u32; ++wi) (void)rng.next_u32();

    // Draw K 64-bit source words (put word i into lane 0 of 64-byte source packet i)
    uint8_t* src_slab = arena.alloc<uint8_t>(static_cast<size_t>(k) * 64u);
    const uint8_t** src_ptrs = arena.alloc<const uint8_t*>(k);
    uint8_t* d_stripe = arena.alloc<uint8_t>(static_cast<size_t>(pm.n) * 64u);
    uint8_t* B_stripe = arena.alloc<uint8_t>(static_cast<size_t>(pm.s + 1u) * 64u);
    uint8_t* scratch16k = arena.alloc<uint8_t>(16u * 1024u);
    uint8_t* z_le_bytes = arena.alloc<uint8_t>(static_cast<size_t>(pm.n) * 8u);
    if (!src_slab || !src_ptrs || !d_stripe || !B_stripe || !scratch16k || !z_le_bytes) {
        return kStatusWorkspaceTooSmall;
    }
    std::memset(src_slab, 0, static_cast<size_t>(k) * 64u);
    for (uint32_t i = 0u; i < k; ++i) {
        const uint64_t val = rng.getrandbits_64();
        store_le64(src_slab + static_cast<size_t>(i) * 64u, val);
        src_ptrs[i] = src_slab + static_cast<size_t>(i) * 64u;
    }

    PencilGfniPanels enc_pen_panels{};
    pack_pencil_gfni_panels(*enc.enc_pencil, enc.orig_A, enc.orig_B, &enc_pen_panels);
    const P32EncodeStripPlan enc_plan = make_p32_encode_plan(
        pm, enc, (enc_pen_panels.valid != 0u) ? &enc_pen_panels : nullptr);
    if (!kt->p32_encode_strip_64(&enc_plan, src_ptrs, 0u, 64u, d_stripe, B_stripe, scratch16k)) {
        return kStatusInternalError;
    }

    // Hash Z_lane0[0..n-1] little-endian -> first 24 hex chars MUST match pack_2b:670-674!
    for (uint32_t c = 0u; c < pm.n; ++c) {
        std::memcpy(z_le_bytes + static_cast<size_t>(c) * 8u, d_stripe + static_cast<size_t>(c) * 64u, 8u);
    }
    uint8_t digest[32];
    sha256_hash(z_le_bytes, static_cast<size_t>(pm.n) * 8u, digest);
    static constexpr char kHex[] = "0123456789abcdef";
    for (uint32_t i = 0u; i < 12u; ++i) {
        out_mhash_hex[2u * i + 0u] = kHex[(digest[i] >> 4u) & 0xFu];
        out_mhash_hex[2u * i + 1u] = kHex[digest[i] & 0xFu];
    }
    out_mhash_hex[24] = '\0';

    // Independently check ALL sparse precode equations (H_C * Z == 0), ALL 32 GF(2^64)
    // heavy equations ((A + theta*B) * Z == 0), and ALL K systematic equations (M_sys * Z == D)!
    bool eq_ok = true;
    {
        const size_t s = pm.s;
        const size_t n = pm.n;
        const size_t J = n - kP32H;
        const size_t max_pre_nnz = static_cast<size_t>(pm.c0 + pm.c1) * n;
        const size_t tag_stride = (pm.tag_dim == 2u) ? 2u : 3u;
        const size_t xi_words = (static_cast<size_t>(k) + 31u + 63u) / 64u + 1u;
        uint32_t* chk_pre_off  = arena.alloc<uint32_t>(s + 1u);
        uint16_t* chk_pre_cols = arena.alloc<uint16_t>(max_pre_nnz);
        uint8_t*  chk_tags     = arena.alloc<uint8_t>(n * tag_stride);
        uint16_t* chk_P0       = arena.alloc<uint16_t>(k);
        uint8_t*  chk_G        = arena.alloc<uint8_t>(k);
        uint64_t* chk_xi       = arena.alloc<uint64_t>(xi_words);
        if (!chk_pre_off || !chk_pre_cols || !chk_tags || !chk_P0 || !chk_G || !chk_xi) {
            return kStatusWorkspaceTooSmall;
        }
        uint64_t chk_tag_R[3u * 96u];
        uint32_t chk_pre_nnz = 0u;
        const int32_t prc = build_p32_precode_and_tags(
            pm, keys, *kt, chk_pre_off, chk_pre_cols, &chk_pre_nnz, chk_tags, chk_tag_R, &arena);
        if (prc != kStatusOk) return prc;
        build_p32_systematic_transform(pm, keys, *kt, chk_P0, chk_G, nullptr, chk_xi);

        alignas(64) uint8_t acc_a[64];
        alignas(64) uint8_t acc_b[64];
        // 1. Sparse precode check: H_C * Z == 0 across all 64 bytes
        for (uint32_t r = 0u; r < s && eq_ok; ++r) {
            std::memset(acc_a, 0, 64u);
            for (uint32_t idx = chk_pre_off[r]; idx < chk_pre_off[r + 1u]; ++idx) {
                kt->xor_64(acc_a, d_stripe + static_cast<size_t>(chk_pre_cols[idx]) * 64u);
            }
            if (kt->or_reduce_64(acc_a) != 0u) eq_ok = false;
        }
        // 2. Heavy GF(2^64) check: (A + theta * B) * Z == 0 across all 8 lanes
        for (uint32_t r = 0u; r < kP32H && eq_ok; ++r) {
            std::memset(acc_a, 0, 64u);
            std::memset(acc_b, 0, 64u);
            const uint64_t mask_a = uint64_t{1u} << r;
            const uint64_t mask_b = uint64_t{1u} << (kP32H + r);
            for (uint32_t c = 0u; c < n; ++c) {
                const uint64_t tag = eval_p32_tag64(pm, c, chk_tags, chk_tag_R);
                if ((tag & mask_a) != 0u) kt->xor_64(acc_a, d_stripe + static_cast<size_t>(c) * 64u);
                if ((tag & mask_b) != 0u) kt->xor_64(acc_b, d_stripe + static_cast<size_t>(c) * 64u);
            }
            kt->gf64_xor_xt_64(acc_a, acc_b);
            if (kt->or_reduce_64(acc_a) != 0u) eq_ok = false;
        }
        // 3. Systematic check: M_sys * Z == D across all K packets & 64 bytes
        uint16_t sys_cols[48];
        for (uint32_t i = 0u; i < k && eq_ok; ++i) {
            const uint32_t len = p32_sys_support_mask(
                enc.L, chk_P0, chk_xi, static_cast<uint32_t>(J), i & ~7u, chk_G[i], sys_cols);
            std::memcpy(acc_a, src_ptrs[i], 64u);
            for (uint32_t t = 0u; t < len; ++t) {
                kt->xor_64(acc_a, d_stripe + static_cast<size_t>(sys_cols[t]) * 64u);
            }
            if (kt->or_reduce_64(acc_a) != 0u) eq_ok = false;
        }
    }
    *out_hot_eq_ref = eq_ok;
    return kStatusOk;
}
#endif

}  // namespace fountain
}  // namespace v2
}  // namespace serval
