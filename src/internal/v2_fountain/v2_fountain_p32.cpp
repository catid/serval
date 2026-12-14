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
    uint64_t buf[64];

    void init(uint64_t key0, uint64_t key1, const V2FountainKernelTable* table) noexcept {
        k0 = key0;
        k1 = key1;
        ctr = 0u;
        kt = table;
        pos = 64u;
    }

    uint64_t next_u64() noexcept {
        if (pos == 64u) {
            uint64_t msgs[64];
            for (uint32_t i = 0u; i < 64u; ++i) {
                msgs[i] = static_cast<uint64_t>(static_cast<uint32_t>(ctr + i));
            }
            ctr += 64u;
            kt->siphash24_batch(k0, k1, msgs, buf, 64u);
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

bool invert_f2_8x8(const uint8_t in_rows[8], uint8_t out_inv[8]) noexcept {
    uint16_t mat[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        mat[i] = static_cast<uint16_t>(in_rows[i]) | static_cast<uint16_t>(uint16_t{1u} << (i + 8u));
    }
    for (uint32_t col = 0u; col < 8u; ++col) {
        uint32_t piv = 8u;
        for (uint32_t r = col; r < 8u; ++r) {
            if (((mat[r] >> col) & 1u) != 0u) { piv = r; break; }
        }
        if (piv == 8u) return false;
        if (piv != col) {
            const uint16_t t = mat[col]; mat[col] = mat[piv]; mat[piv] = t;
        }
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r != col && (((mat[r] >> col) & 1u) != 0u)) {
                mat[r] ^= mat[col];
            }
        }
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_inv[i] = static_cast<uint8_t>(mat[i] >> 8u);
    }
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

inline uint32_t p32_toe_at(const uint64_t* xi_words, uint32_t pos) noexcept {
    const uint32_t w = pos >> 6u;
    const uint32_t b = pos & 63u;
    uint32_t raw = static_cast<uint32_t>(xi_words[w] >> b);
    if (b > 32u) {
        raw |= static_cast<uint32_t>(xi_words[w + 1u] << (64u - b));
    }
    return bitrev32(raw);
}

inline uint32_t p32_qtoe_at(const uint64_t* xi_words, uint32_t pos) noexcept {
    const uint32_t t = p32_toe_at(xi_words, pos);
    return (pos >= 8u) ? (t ^ p32_toe_at(xi_words, pos - 8u)) : t;
}

inline uint32_t p32_pqt_at(const uint64_t* xi_words, const uint16_t* P0, uint32_t row) noexcept {
    return p32_qtoe_at(xi_words, P0[row]);
}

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

// ============================================================================
// P32 Precode + 64-bit Latin/Triple Tags + Grounded Spanning Forest H_C
// ============================================================================

struct ForestOrderEntry {
    uint16_t child;
    uint16_t parent;
    uint16_t col;
};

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
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t extra = portable_popcount32(static_cast<uint32_t>(rng.next_u64()) & c1_mask);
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
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t j = i + rng.randbelow(pop - i);
                const uint16_t tmp = pool[i];
                pool[i] = pool[j];
                pool[j] = tmp;
                const uint32_t x = pool[i];
                const uint32_t r0 = x / m;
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

void complete_forest_64(const PcParams& pm,
                        const GroundedForest& f,
                        const V2FountainKernelTable& kt,
                        uint8_t* z_stripe,
                        uint8_t* B_stripe) noexcept {
    const uint32_t s = pm.s;
    for (uint32_t r = 0u; r < s; ++r) {
        uint8_t* br = B_stripe + static_cast<size_t>(r) * 64u;
        const uint32_t beg = f.non_c_off[r];
        const uint32_t end = f.non_c_off[r + 1u];
        if (beg < end) {
            std::memcpy(br, z_stripe + static_cast<size_t>(f.non_c_cols[beg]) * 64u, 64u);
            for (uint32_t idx = beg + 1u; idx < end; ++idx) {
                kt.xor_64(br, z_stripe + static_cast<size_t>(f.non_c_cols[idx]) * 64u);
            }
        } else {
            std::memset(br, 0, 64u);
        }
    }
    std::memset(B_stripe + static_cast<size_t>(s) * 64u, 0, 64u);

    const uint32_t q = f.q_ungrounded;
    if (q > 0u) {
        alignas(64) uint8_t b_vec[64u * 64u];
        std::memset(b_vec, 0, static_cast<size_t>(q) * 64u);
        for (uint32_t r = 0u; r < s; ++r) {
            const uint8_t rn = f.root_num[r];
            if (rn != 0xFFu) {
                kt.xor_64(b_vec + static_cast<size_t>(rn) * 64u,
                          B_stripe + static_cast<size_t>(r) * 64u);
            }
        }
        for (uint32_t di = 0u; di < q; ++di) {
            uint8_t* zj = z_stripe + static_cast<size_t>(f.D_cols[di]) * 64u;
            std::memset(zj, 0, 64u);
            uint64_t mask = f.M_inv[di];
            while (mask != 0u) {
                const uint32_t u = portable_ctz64(mask);
                mask &= (mask - 1u);
                kt.xor_64(zj, b_vec + static_cast<size_t>(u) * 64u);
            }
            for (uint32_t idx = f.d_col_adj_off[di]; idx < f.d_col_adj_off[di + 1u]; ++idx) {
                kt.xor_64(B_stripe + static_cast<size_t>(f.d_col_adj_rows[idx]) * 64u, zj);
            }
        }
    }

    for (uint32_t idx = f.order_len; idx > 0u; --idx) {
        const ForestOrderEntry& e = f.order[idx - 1u];
        const uint8_t* bc = B_stripe + static_cast<size_t>(e.child) * 64u;
        std::memcpy(z_stripe + static_cast<size_t>(e.col) * 64u, bc, 64u);
        kt.xor_64(B_stripe + static_cast<size_t>(e.parent) * 64u, bc);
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
            uint8_t u[8], inv_u[8];
            for (;;) {
                const uint64_t w64 = rng.next_u64();
                for (uint32_t r = 0u; r < 8u; ++r) u[r] = static_cast<uint8_t>((w64 >> (8u * r)) & 0xFFu);
                if (invert_f2_8x8(u, inv_u)) break;
            }
            if (G_out) std::memcpy(G_out + static_cast<size_t>(b) * 8u, u, 8u);
            if (G_inv_out) std::memcpy(G_inv_out + static_cast<size_t>(b) * 8u, inv_u, 8u);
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

// Compute Z[0..n-1] for one 64-byte strip (off, strip_len) using the compiled hot P32 encoder.
bool p32_encode_strip_64(const PcParams& pm,
                         const CompiledP32Encoder& enc,
                         const V2FountainKernelTable& kt,
                         const uint8_t* const* src_ptrs,
                         size_t off,
                         size_t strip_len,
                         uint8_t* d_stripe,
                         uint8_t* B_stripe,
                         uint8_t* scratch16k) noexcept {
    const uint32_t k = pm.k;
    const uint32_t J = pm.n - kP32H;
    const uint32_t kb = k / 8u;

    uint8_t* r_hot      = scratch16k;                  // 64 * 64 = 4,096 B (transposed 8x64 blocks)
    uint8_t* tmp8       = scratch16k + 4096u;          // 8 * 64  =   512 B
    uint8_t* ginv_d     = scratch16k + 4608u;          // 8 * 64  =   512 B
    uint8_t* zj_tr      = scratch16k + 5120u;          // 32 * 64 = 2,048 B
    uint8_t* pen_scr    = scratch16k + 7168u;          // (2*32+2)*64 = 4,224 B

    std::memset(r_hot, 0, 4096u);

    // 1. Single pass over source packets: transpose 8 at a time -> accumulate r_hot = U_D^T * D
    //    AND compute G_inv * D scattered directly to d_stripe[L[P0[8*bj + j]]]!
    for (uint32_t bj = 0u; bj < kb; ++bj) {
        const uint32_t base = bj * 8u;
        if (strip_len == 64u) {
            for (uint32_t j = 0u; j < 8u; ++j) {
                std::memcpy(tmp8 + static_cast<size_t>(j) * 64u, src_ptrs[base + j] + off, 64u);
            }
        } else {
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint8_t* dst = tmp8 + static_cast<size_t>(j) * 64u;
                std::memcpy(dst, src_ptrs[base + j] + off, strip_len);
                std::memset(dst + strip_len, 0, 64u - strip_len);
            }
        }
        kt.transpose_8x64(tmp8);
        kt.panel_matvec_xor_64(r_hot, tmp8, enc.U_D_gfni + static_cast<size_t>(bj) * 8u, 8u, 1u);
        kt.panel_matvec_64(ginv_d, tmp8, enc.G_inv_gfni + bj, 1u, 1u);
        kt.transpose_8x64(ginv_d);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t l_col = enc.L[enc.P0[base + j]];
            std::memcpy(d_stripe + static_cast<size_t>(l_col) * 64u,
                        ginv_d + static_cast<size_t>(j) * 64u, 64u);
        }
    }

    // 2. Solve 32-dim GF(2^64) pencil for Z_J
    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        kt.transpose_8x64(r_hot + static_cast<size_t>(bi) * 512u);
    }
    uint8_t* rhs32 = r_hot;
    uint8_t* zj_out = r_hot + 2048u;
    for (uint32_t r = 0u; r < kP32H; ++r) {
        kt.gf64_xor_xt_64(rhs32 + static_cast<size_t>(r) * 64u,
                          zj_out + static_cast<size_t>(r) * 64u);
    }
    if (!kt.execute_pencil_64(enc.enc_pencil, enc.orig_A, enc.orig_B, rhs32, zj_out, pen_scr)) {
        return false;
    }

    // Copy Z_J into d_stripe[J .. J+31] and build transposed Z_J_tr (4 blocks = 2 KiB)
    std::memcpy(d_stripe + static_cast<size_t>(J) * 64u, zj_out, 2048u);
    std::memcpy(zj_tr, zj_out, 2048u);
    for (uint32_t ub = 0u; ub < 4u; ++ub) {
        kt.transpose_8x64(zj_tr + static_cast<size_t>(ub) * 512u);
    }

    // 3. XOR (P Q T) * Z_J into d_stripe[L[P0[8*bj + j]]]
    for (uint32_t bj = 0u; bj < kb; ++bj) {
        kt.panel_matvec_64(ginv_d, zj_tr, enc.PQT_gfni + static_cast<size_t>(bj) * 4u, 1u, 4u);
        kt.transpose_8x64(ginv_d);
        const uint32_t base = bj * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t l_col = enc.L[enc.P0[base + j]];
            kt.xor_64(d_stripe + static_cast<size_t>(l_col) * 64u,
                      ginv_d + static_cast<size_t>(j) * 64u);
        }
    }

    // 4. Prefix inverse Q^{-1} in-place on d_stripe[L[0..k-1]]
    for (uint32_t i = 8u; i < k; ++i) {
        kt.xor_64(d_stripe + static_cast<size_t>(enc.L[i]) * 64u,
                  d_stripe + static_cast<size_t>(enc.L[i - 8u]) * 64u);
    }

    // 5. Sparse postorder H_C forest fill -> exact Z[0..n-1]!
    complete_forest_64(pm, enc.forest, kt, d_stripe, B_stripe);
    return true;
}

// ============================================================================
// P32 Decoder: Row Accessor (Repairs in rep_supp + Systematics via On-The-Fly or CSR)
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

inline uint32_t p32_get_row(const P32RowSource& rs,
                            uint32_t row,
                            uint16_t scratch_sys[48],
                            const uint16_t** out_ptr) noexcept {
    if (row < rs.pkt_count) {
        const uint32_t pid = rs.pkt_ids[row];
        const uint16_t* p = rs.rep_supp + static_cast<size_t>(row) * rs.pm->max_supp_deg;
        if (pid < rs.pm->k) {
            const uint8_t gmask = static_cast<uint8_t>(p[0] & 0xFFu);
            const uint32_t len = p32_sys_support_mask(rs.L, rs.P0, rs.xi_words, rs.J, pid & ~7u, gmask, scratch_sys);
            *out_ptr = scratch_sys;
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

struct P32PeelRowState {
    uint16_t deg;
    uint16_t xr;
    uint32_t touch;
};

bool run_p32_inactivation_peel(const P32RowSource& in,
                               uint16_t* C_out,
                               uint16_t* O_out,
                               uint32_t* out_u,
                               BumpArena* arena) noexcept {
    const PcParams& pm = *in.pm;
    const uint32_t n = pm.n;
    const uint32_t M = in.pkt_count + pm.s;

    const size_t mark = arena->mark();
    uint32_t*        col_head     = arena->alloc<uint32_t>(static_cast<size_t>(n) + 1u);
    uint16_t*        orig_col_deg = arena->alloc<uint16_t>(n);
    uint32_t*        col_cur      = arena->alloc<uint32_t>(n);
    P32PeelRowState* rs           = arena->alloc<P32PeelRowState>(M);
    uint16_t*        deg1_stack   = arena->alloc<uint16_t>(M);
    int32_t*         dsu_parent   = arena->alloc<int32_t>(n);
    uint8_t*         col_active   = arena->alloc<uint8_t>(n);
    int32_t*         dsu_next     = arena->alloc<int32_t>(n);
    uint16_t*        dsu_val      = arena->alloc<uint16_t>(n);
    if (!col_head || !orig_col_deg || !col_cur || !rs || !deg1_stack ||
        !dsu_parent || !col_active || !dsu_next || !dsu_val) {
        arena->rewind(mark);
        return false;
    }

    std::memset(orig_col_deg, 0, static_cast<size_t>(n) * sizeof(uint16_t));
    // Adaptive initial inactivation: when surviving systematics are present (>= K/16),
    // only pre-inactivate the 32 Toeplitz heavy columns Z_J (leaving the repair-band
    // columns active for block-RREF systematic peeling); at extreme loss pre-inactivate all p!
    const uint32_t init_inact_lo = (in.num_surv_sys >= pm.k / 16u) ? (n - kP32H) : (n - pm.p);
    uint32_t deg1_top = 0u;
    uint32_t touch_clock = 0u;
    size_t total_edges = 0u;
    uint16_t sys_tmp[48];

    // Pass 1: count active column degrees (< init_inact_lo) & initialize row states
    for (uint32_t r = 0u; r < M; ++r) {
        const uint16_t* cols = nullptr;
        const uint32_t len = p32_get_row(in, r, sys_tmp, &cols);
        uint16_t adeg = 0u;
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
        rs[r].deg = adeg;
        rs[r].xr = xr;
        rs[r].touch = ++touch_clock;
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

    int32_t bucket_head[24];
    for (uint32_t h = 0u; h < 24u; ++h) bucket_head[h] = -1;
    uint32_t dsu_pool_top = 0u;
    uint32_t peak = 0u;

    auto leader = [&](uint32_t v) noexcept -> uint32_t {
        while (dsu_parent[v] >= 0) {
            const int32_t p = dsu_parent[v];
            if (dsu_parent[p] >= 0) dsu_parent[v] = dsu_parent[p];
            v = static_cast<uint32_t>(dsu_parent[v]);
        }
        return v;
    };

    auto union_deg2 = [&](uint32_t a, uint32_t b) noexcept {
        uint32_t ra = leader(a);
        uint32_t rb = leader(b);
        if (ra != rb) {
            if (dsu_parent[ra] > dsu_parent[rb]) {
                const uint32_t tmp = ra; ra = rb; rb = tmp;
            }
            dsu_parent[ra] += dsu_parent[rb];
            dsu_parent[rb] = static_cast<int32_t>(ra);
            const uint32_t comp_sz = static_cast<uint32_t>(-dsu_parent[ra]);
            const uint32_t h = portable_bit_length64(comp_sz);
            const uint32_t node = dsu_pool_top++;
            dsu_val[node] = static_cast<uint16_t>(ra);
            dsu_next[node] = bucket_head[h];
            bucket_head[h] = static_cast<int32_t>(node);
            if (h > peak) peak = h;
        }
    };

    // Pass 2: fill active column-to-row CSR & seed initial degree-2 DSU edges
    for (uint32_t r = 0u; r < M; ++r) {
        const uint16_t* cols = nullptr;
        const uint32_t len = p32_get_row(in, r, sys_tmp, &cols);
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
        if (rs[r].deg == 2u && has_a) {
            union_deg2(first_a, static_cast<uint32_t>(rs[r].xr ^ first_a));
        }
    }

    auto kill_col = [&](uint32_t v) noexcept {
        col_active[v] = 0u;
        const uint32_t beg = col_head[v];
        const uint32_t end = col_head[v + 1u];
        for (uint32_t idx = beg; idx < end; ++idx) {
            const uint16_t r = col_rows[idx];
            P32PeelRowState& st = rs[r];
            const uint16_t d = st.deg;
            if (d == 0u || d == 0xFFFFu) continue;
            const uint16_t nd = static_cast<uint16_t>(d - 1u);
            st.deg = nd;
            st.xr = static_cast<uint16_t>(st.xr ^ v);
            st.touch = ++touch_clock;
            if (nd == 1u) {
                deg1_stack[deg1_top++] = r;
            } else if (nd == 2u) {
                const uint16_t* rcols = nullptr;
                const uint32_t rlen = p32_get_row(in, r, sys_tmp, &rcols);
                uint32_t a = 0u;
                for (uint32_t t = 0u; t < rlen; ++t) {
                    if (col_active[rcols[t]] != 0u) { a = rcols[t]; break; }
                }
                const uint32_t b = static_cast<uint32_t>(st.xr ^ a);
                union_deg2(a, b);
            }
        }
    };

    uint32_t piv_cnt = 0u;
    uint32_t inact_cnt = 0u;
    auto push_inact = [&](uint16_t v) noexcept {
        C_out[n - 1u - inact_cnt] = v;
        ++inact_cnt;
    };

    // 1. Record initially inactivated columns [init_inact_lo .. n - 1]
    for (uint32_t v = init_inact_lo; v < n; ++v) {
        push_inact(static_cast<uint16_t>(v));
    }

    // 2. Main peeling loop
    for (;;) {
        uint16_t deg1_row = 0xFFFFu;
        while (deg1_top > 0u) {
            const uint16_t r = deg1_stack[--deg1_top];
            if (rs[r].deg == 1u) { deg1_row = r; break; }
        }
        if (deg1_row != 0xFFFFu) {
            const uint16_t piv_col = rs[deg1_row].xr;
            rs[deg1_row].deg = 0xFFFFu;
            kill_col(piv_col);
            C_out[piv_cnt] = piv_col;
            O_out[piv_cnt] = deg1_row;
            ++piv_cnt;
            continue;
        }

        bool did_dsu = false;
        while (peak > 0u) {
            const int32_t node = bucket_head[peak];
            if (node < 0) { --peak; continue; }
            bucket_head[peak] = dsu_next[node];
            const uint16_t v = dsu_val[node];
            if (col_active[v] == 0u || dsu_parent[v] >= 0) continue;
            push_inact(v);
            kill_col(v);
            did_dsu = true;
            break;
        }
        if (did_dsu) continue;

        uint32_t best_row = M;
        uint16_t best_deg = 0xFFFFu;
        uint32_t best_touch = 0u;
        for (uint32_t r = 0u; r < M; ++r) {
            const uint16_t d = rs[r].deg;
            if (d >= 2u && d != 0xFFFFu) {
                if (d < best_deg || (d == best_deg && rs[r].touch > best_touch)) {
                    best_deg = d;
                    best_touch = rs[r].touch;
                    best_row = r;
                }
            }
        }
        if (best_row == M) break;

        const uint16_t* rcols = nullptr;
        const uint32_t rlen = p32_get_row(in, best_row, sys_tmp, &rcols);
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
        rs[best_row].deg = 0xFFFFu;
        for (uint32_t t = 1u; t < u_len; ++t) kill_col(U[t]);
        kill_col(U[0]);
        for (uint32_t t = 1u; t < u_len; ++t) push_inact(static_cast<uint16_t>(U[t]));
        C_out[piv_cnt] = static_cast<uint16_t>(U[0]);
        O_out[piv_cnt] = static_cast<uint16_t>(best_row);
        ++piv_cnt;
    }

    for (uint32_t v = 0u; v < n; ++v) {
        if (col_active[v] != 0u) push_inact(static_cast<uint16_t>(v));
    }
    for (uint32_t i = 0u; i < inact_cnt / 2u; ++i) {
        const uint16_t tmp = C_out[piv_cnt + i];
        C_out[piv_cnt + i] = C_out[n - 1u - i];
        C_out[n - 1u - i] = tmp;
    }
    uint32_t e_pos = piv_cnt;
    for (uint32_t r = 0u; r < M; ++r) {
        if (rs[r].deg == 0u) O_out[e_pos++] = static_cast<uint16_t>(r);
    }
    *out_u = inact_cnt;
    arena->rewind(mark);
    return (piv_cnt + inact_cnt == n) && (e_pos == M);
}

// ============================================================================
// P32 Strip Solver (Fallback when variable-CSR doesn't fit alongside d_stripe,
// or when tag_dim == 2 uses compact 2-byte coords — uses kt SIMD primitives!)
// ============================================================================

inline void load_strip_64(const uint8_t* src, size_t strip_len, uint8_t* dst64) noexcept {
    if (strip_len == 64u) {
        std::memcpy(dst64, src, 64u);
    } else {
        std::memcpy(dst64, src, strip_len);
        std::memset(dst64 + strip_len, 0, 64u - strip_len);
    }
}

inline void load_p32_row_rhs_64(const P32RowSource& rsrc,
                                uint32_t row,
                                const uint8_t* const* input_ptrs,
                                size_t off,
                                size_t strip_len,
                                const V2FountainKernelTable& kt,
                                uint8_t* dst) noexcept {
    if (row >= rsrc.pkt_count) {
        std::memset(dst, 0, 64u);
        return;
    }
    const uint32_t pid = rsrc.pkt_ids[row];
    if (pid >= rsrc.pm->k) {
        load_strip_64(input_ptrs[row] + off, strip_len, dst);
        return;
    }
    uint32_t comb = static_cast<uint32_t>(
        rsrc.rep_supp[static_cast<size_t>(row) * rsrc.pm->max_supp_deg] >> 8u);
    const uint32_t blk_base = pid & ~7u;
    const uint32_t s0 = portable_ctz64(comb);
    comb &= (comb - 1u);
    load_strip_64(input_ptrs[rsrc.out_to_slot[blk_base + s0]] + off, strip_len, dst);
    if (comb != 0u) {
        if (strip_len == 64u) {
            while (comb != 0u) {
                const uint32_t si = portable_ctz64(comb);
                comb &= (comb - 1u);
                kt.xor_64(dst, input_ptrs[rsrc.out_to_slot[blk_base + si]] + off);
            }
        } else {
            alignas(64) uint8_t tmp64[64];
            while (comb != 0u) {
                const uint32_t si = portable_ctz64(comb);
                comb &= (comb - 1u);
                load_strip_64(input_ptrs[rsrc.out_to_slot[blk_base + si]] + off, strip_len, tmp64);
                kt.xor_64(dst, tmp64);
            }
        }
    }
}

bool p32_solve_strip_64_general(const P32RowSource& rsrc,
                                const uint32_t* opt_rx_off,
                                const uint16_t* opt_rx_cols,
                                const uint16_t* C,
                                const uint16_t* O,
                                const uint16_t* piv_cols,
                                const uint16_t* free_cols,
                                const uint8_t* tag_coords_packed,
                                const uint64_t* Q_top_panels,
                                const uint64_t* Q_bot_panels,
                                const uint64_t* Y_panels,
                                const uint64_t* U_p_panels,
                                const uint64_t* R_panels,
                                const PencilSchedule* pencil,
                                const uint64_t* orig_A,
                                const uint64_t* orig_B,
                                uint32_t p0, uint32_t u, uint32_t q,
                                uint32_t rank_r, uint32_t free_f, uint32_t q_chk,
                                uint32_t r_blk, uint32_t q_blk, uint32_t f_blk,
                                uint32_t chk_blk, uint32_t m3_blk,
                                const V2FountainKernelTable& kt,
                                const uint8_t* const* input_ptrs,
                                size_t off, size_t strip_len,
                                uint8_t* d_stripe, uint8_t* w_buf,
                                uint8_t* shared_stage, uint8_t* ab_buf,
                                const uint64_t* opt_is_p0_col) noexcept {
    const PcParams& pm = *rsrc.pm;
    const uint32_t m = pm.tag_m;
    const bool compact_w = (w_buf == nullptr);
    uint16_t sys_tmp[48];

    auto get_cached_row = [&](uint32_t row, const uint16_t** out_ptr) noexcept -> uint32_t {
        if (opt_rx_off != nullptr && row < rsrc.pkt_count) {
            const uint32_t beg = opt_rx_off[row];
            *out_ptr = opt_rx_cols + beg;
            return opt_rx_off[row + 1u] - beg;
        }
        return p32_get_row(rsrc, row, sys_tmp, out_ptr);
    };

    auto run_pivots = [&]() noexcept {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = C[step];
            const uint16_t row = O[step];
            uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
            load_p32_row_rhs_64(rsrc, row, input_ptrs, off, strip_len, kt, dst);
            const uint16_t* rcols = nullptr;
            const uint32_t rlen = get_cached_row(row, &rcols);
            for (uint32_t t = 0u; t < rlen; ++t) {
                if (rcols[t] != piv_col) {
                    kt.xor_64(dst, d_stripe + static_cast<size_t>(rcols[t]) * 64u);
                }
            }
        }
    };

    for (uint32_t i = 0u; i < u; ++i) {
        std::memset(d_stripe + static_cast<size_t>(C[p0 + i]) * 64u, 0, 64u);
    }
    run_pivots();

    alignas(64) uint8_t w_last[512];
    if (compact_w) {
        std::memset(w_last, 0, sizeof(w_last));
    }

    if (q > 0u) {
        if (q_chk > 0u && chk_blk > kP32H2Blk) return false;
        if (!compact_w) {
            const size_t e_padded = static_cast<size_t>(q_blk) * 8u;
            for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
                const uint16_t row = O[p0 + m_idx];
                uint8_t* dst = shared_stage + static_cast<size_t>(m_idx) * 64u;
                load_p32_row_rhs_64(rsrc, row, input_ptrs, off, strip_len, kt, dst);
                const uint16_t* rcols = nullptr;
                const uint32_t rlen = get_cached_row(row, &rcols);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    kt.xor_64(dst, d_stripe + static_cast<size_t>(rcols[t]) * 64u);
                }
            }
            for (size_t z = q; z < e_padded; ++z) std::memset(shared_stage + z * 64u, 0, 64u);
            for (uint32_t bj = 0u; bj < q_blk; ++bj) kt.transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);

            if (q_chk > 0u) {
                kt.panel_matvec_64(ab_buf, shared_stage, Q_bot_panels, chk_blk, q_blk);
                const size_t chk_rows = static_cast<size_t>(chk_blk) * 8u;
                for (size_t i = 0u; i < chk_rows; ++i) {
                    if (kt.or_reduce_64(ab_buf + i * 64u) != 0u) return false;
                }
            }
            if (r_blk > 0u) {
                kt.panel_matvec_64(w_buf, shared_stage, Q_top_panels, r_blk, q_blk);
            }
        } else {
            // Compact zero-extra-RAM streamed mode: stream e in 8-row stack blocks,
            // accumulate transposed w_tr blocks directly into inactive d_stripe slots (+ w_last).
            if (q_chk > 0u) {
                std::memset(ab_buf, 0, static_cast<size_t>(chk_blk) * 512u);
            }
            alignas(64) uint8_t e8[512];
            alignas(64) uint8_t w8[512];
            for (uint32_t bj = 0u; bj < q_blk; ++bj) {
                const uint32_t m_base = bj * 8u;
                const uint32_t m_lim = (m_base + 8u <= q) ? 8u : (q - m_base);
                for (uint32_t ri = 0u; ri < m_lim; ++ri) {
                    const uint16_t row = O[p0 + m_base + ri];
                    uint8_t* dst = e8 + static_cast<size_t>(ri) * 64u;
                    load_p32_row_rhs_64(rsrc, row, input_ptrs, off, strip_len, kt, dst);
                    const uint16_t* rcols = nullptr;
                    const uint32_t rlen = get_cached_row(row, &rcols);
                    for (uint32_t t = 0u; t < rlen; ++t) {
                        const uint32_t v = rcols[t];
                        if (((opt_is_p0_col[v >> 6u] >> (v & 63u)) & 1u) != 0u) {
                            kt.xor_64(dst, d_stripe + static_cast<size_t>(v) * 64u);
                        }
                    }
                }
                for (uint32_t ri = m_lim; ri < 8u; ++ri) {
                    std::memset(e8 + static_cast<size_t>(ri) * 64u, 0, 64u);
                }
                kt.transpose_8x64(e8);

                if (q_chk > 0u) {
                    for (uint32_t bi = 0u; bi < chk_blk; ++bi) {
                        const uint64_t mat = Q_bot_panels[static_cast<size_t>(bi) * q_blk + bj];
                        if (mat != 0u) {
                            kt.panel_matvec_xor_64(ab_buf + static_cast<size_t>(bi) * 512u, e8, &mat, 1u, 1u);
                        }
                    }
                }
                for (uint32_t bi = 0u; bi < r_blk; ++bi) {
                    const uint64_t mat = Q_top_panels[static_cast<size_t>(bi) * q_blk + bj];
                    if (mat == 0u) continue;
                    kt.panel_matvec_64(w8, e8, &mat, 1u, 1u);
                    if (bi * 8u + 8u <= rank_r) {
                        for (uint32_t ri = 0u; ri < 8u; ++ri) {
                            kt.xor_64(d_stripe + static_cast<size_t>(C[p0 + piv_cols[bi * 8u + ri]]) * 64u,
                                      w8 + static_cast<size_t>(ri) * 64u);
                        }
                    } else {
                        for (uint32_t ri = 0u; ri < 8u; ++ri) {
                            kt.xor_64(w_last + static_cast<size_t>(ri) * 64u,
                                      w8 + static_cast<size_t>(ri) * 64u);
                        }
                    }
                }
            }
            if (q_chk > 0u) {
                const size_t chk_rows = static_cast<size_t>(chk_blk) * 8u;
                for (size_t i = 0u; i < chk_rows; ++i) {
                    if (kt.or_reduce_64(ab_buf + i * 64u) != 0u) return false;
                }
            }
        }
    }

    // 3-bucket heavy projection (zero DIVs!)
    const size_t m3_padded = static_cast<size_t>(m3_blk) * 8u;
    std::memset(shared_stage, 0, m3_padded * 64u);
    uint8_t* b0 = shared_stage;
    uint8_t* b1 = shared_stage + static_cast<size_t>(m) * 64u;
    uint8_t* b2 = shared_stage + static_cast<size_t>(2u * m) * 64u;
    if (pm.tag_dim == 2u) {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = C[step];
            const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
            const uint32_t r0 = tag_coords_packed[static_cast<size_t>(c) * 2u + 0u];
            const uint32_t r1 = tag_coords_packed[static_cast<size_t>(c) * 2u + 1u];
            uint32_t r2 = r0 + r1;
            if (r2 >= m) r2 -= m;
            kt.xor_64(b0 + static_cast<size_t>(r0) * 64u, src);
            kt.xor_64(b1 + static_cast<size_t>(r1) * 64u, src);
            kt.xor_64(b2 + static_cast<size_t>(r2) * 64u, src);
        }
    } else {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = C[step];
            const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
            const uint8_t* tc = tag_coords_packed + static_cast<size_t>(c) * 3u;
            kt.xor_64(b0 + static_cast<size_t>(tc[0]) * 64u, src);
            kt.xor_64(b1 + static_cast<size_t>(tc[1]) * 64u, src);
            kt.xor_64(b2 + static_cast<size_t>(tc[2]) * 64u, src);
        }
    }
    for (uint32_t bj = 0u; bj < m3_blk; ++bj) kt.transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);

    kt.panel_matvec_64(ab_buf, shared_stage, R_panels, kP32H2Blk, m3_blk);
    if (r_blk > 0u) {
        if (!compact_w) {
            kt.panel_matvec_xor_64(ab_buf, w_buf, U_p_panels, kP32H2Blk, r_blk);
        } else {
            alignas(64) uint8_t w8[512];
            for (uint32_t bi = 0u; bi < r_blk; ++bi) {
                if (bi * 8u + 8u <= rank_r) {
                    for (uint32_t ri = 0u; ri < 8u; ++ri) {
                        std::memcpy(w8 + static_cast<size_t>(ri) * 64u,
                                    d_stripe + static_cast<size_t>(C[p0 + piv_cols[bi * 8u + ri]]) * 64u, 64u);
                    }
                } else {
                    std::memcpy(w8, w_last, 512u);
                }
                for (uint32_t ui = 0u; ui < kP32H2Blk; ++ui) {
                    const uint64_t mat = U_p_panels[static_cast<size_t>(ui) * r_blk + bi];
                    if (mat != 0u) {
                        kt.panel_matvec_xor_64(ab_buf + static_cast<size_t>(ui) * 512u, w8, &mat, 1u, 1u);
                    }
                }
            }
        }
    }
    for (uint32_t bi = 0u; bi < kP32H2Blk; ++bi) kt.transpose_8x64(ab_buf + static_cast<size_t>(bi) * 512u);

    uint8_t* rh_buf = ab_buf;
    uint8_t* if_buf = ab_buf + static_cast<size_t>(kP32H) * 64u;
    for (uint32_t r = 0u; r < kP32H; ++r) {
        kt.gf64_xor_xt_64(rh_buf + static_cast<size_t>(r) * 64u,
                          if_buf + static_cast<size_t>(r) * 64u);
    }
    if (!kt.execute_pencil_64(pencil, orig_A, orig_B, rh_buf, if_buf, shared_stage)) {
        return false;
    }

    if (!compact_w) {
        if (rank_r > 0u) {
            if (free_f > 0u) {
                const size_t f_padded = static_cast<size_t>(f_blk) * 8u;
                for (size_t z = free_f; z < f_padded; ++z) std::memset(if_buf + z * 64u, 0, 64u);
                for (uint32_t bj = 0u; bj < f_blk; ++bj) kt.transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
                kt.panel_matvec_xor_64(w_buf, if_buf, Y_panels, r_blk, f_blk);
                for (uint32_t bj = 0u; bj < f_blk; ++bj) kt.transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
            }
            for (uint32_t bi = 0u; bi < r_blk; ++bi) kt.transpose_8x64(w_buf + static_cast<size_t>(bi) * 512u);
        }

        for (uint32_t i = 0u; i < rank_r; ++i) {
            std::memcpy(d_stripe + static_cast<size_t>(C[p0 + piv_cols[i]]) * 64u,
                        w_buf + static_cast<size_t>(i) * 64u, 64u);
        }
    } else if (rank_r > 0u) {
        if (free_f > 0u) {
            const size_t f_padded = static_cast<size_t>(f_blk) * 8u;
            for (size_t z = free_f; z < f_padded; ++z) std::memset(if_buf + z * 64u, 0, 64u);
            for (uint32_t bj = 0u; bj < f_blk; ++bj) kt.transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
        }
        alignas(64) uint8_t w8[512];
        for (uint32_t bi = 0u; bi < r_blk; ++bi) {
            const uint32_t r_base = bi * 8u;
            const uint32_t r_lim = (r_base + 8u <= rank_r) ? 8u : (rank_r - r_base);
            if (r_lim == 8u) {
                for (uint32_t ri = 0u; ri < 8u; ++ri) {
                    std::memcpy(w8 + static_cast<size_t>(ri) * 64u,
                                d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + ri]]) * 64u, 64u);
                }
            } else {
                std::memcpy(w8, w_last, 512u);
            }
            if (free_f > 0u) {
                kt.panel_matvec_xor_64(w8, if_buf, Y_panels + static_cast<size_t>(bi) * f_blk, 1u, f_blk);
            }
            kt.transpose_8x64(w8);
            for (uint32_t ri = 0u; ri < r_lim; ++ri) {
                std::memcpy(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + ri]]) * 64u,
                            w8 + static_cast<size_t>(ri) * 64u, 64u);
            }
        }
        if (free_f > 0u) {
            for (uint32_t bj = 0u; bj < f_blk; ++bj) kt.transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
        }
    }
    for (uint32_t c = 0u; c < free_f; ++c) {
        std::memcpy(d_stripe + static_cast<size_t>(C[p0 + free_cols[c]]) * 64u,
                    if_buf + static_cast<size_t>(c) * 64u, 64u);
    }
    run_pivots();
    return true;
}

// Emit recovered missing systematic packets D = G * P * Q * (Z_L + T * Z_J) for one 64-byte strip!
void p32_emit_missing_systematics_64(const PcParams& pm,
                                     const uint16_t* L,
                                     const uint16_t* P0,
                                     const uint8_t* G_blocks,
                                     const uint64_t* xi_words,
                                     const uint8_t* sys_present,
                                     const uint16_t* out_to_slot,
                                     const V2FountainKernelTable& kt,
                                     const uint8_t* d_stripe,
                                     bool borrow,
                                     uint8_t* const* pkt_slots,
                                     uint8_t* staging_base,
                                     size_t stage_stride,
                                     size_t off,
                                     size_t strip_len,
                                     uint8_t* ab_buf) noexcept {
    const uint32_t k = pm.k;
    const uint32_t J = pm.n - kP32H;
    const uint32_t kb = k / 8u;

    // ab_buf is 4,096 B: [0..2047] = transposed Z_J (4 blocks), [2048..2559] = tmp8, [2560..3071] = pqt8, [3072..3583] = out8
    uint8_t* zj_tr = ab_buf;
    uint8_t* tmp8  = ab_buf + 2048u;
    uint8_t* pqt8  = ab_buf + 2560u;
    uint8_t* out8  = ab_buf + 3072u;

    std::memcpy(zj_tr, d_stripe + static_cast<size_t>(J) * 64u, 2048u);
    for (uint32_t ub = 0u; ub < 4u; ++ub) {
        kt.transpose_8x64(zj_tr + static_cast<size_t>(ub) * 512u);
    }

    for (uint32_t bj = 0u; bj < kb; ++bj) {
        // Skip entire 8-packet block if all 8 systematics already survived!
        if (sys_present[bj] == 0xFFu) continue;
        const uint32_t base = bj * 8u;
        uint32_t pqt_rows[8];
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t pos = P0[base + j];
            pqt_rows[j] = p32_qtoe_at(xi_words, pos);
            uint8_t* dst = tmp8 + static_cast<size_t>(j) * 64u;
            std::memcpy(dst, d_stripe + static_cast<size_t>(L[pos]) * 64u, 64u);
            if (pos >= 8u) {
                kt.xor_64(dst, d_stripe + static_cast<size_t>(L[pos - 8u]) * 64u);
            }
        }
        uint64_t pqt_blk[4];
        for (uint32_t ub = 0u; ub < 4u; ++ub) {
            uint8_t r8[8];
            for (uint32_t j = 0u; j < 8u; ++j) {
                r8[j] = static_cast<uint8_t>((pqt_rows[j] >> (8u * ub)) & 0xFFu);
            }
            pqt_blk[ub] = pack_8x8_gfni_rows(r8);
        }
        kt.transpose_8x64(tmp8);
        kt.panel_matvec_64(pqt8, zj_tr, pqt_blk, 1u, 4u);
        for (uint32_t j = 0u; j < 8u; ++j) {
            kt.xor_64(tmp8 + static_cast<size_t>(j) * 64u, pqt8 + static_cast<size_t>(j) * 64u);
        }
        const uint64_t g_blk = pack_8x8_gfni_rows(G_blocks + base);
        kt.panel_matvec_64(out8, tmp8, &g_blk, 1u, 1u);
        kt.transpose_8x64(out8);

        const uint8_t pres = sys_present[bj];
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (((pres >> j) & 1u) != 0u) continue;
            const uint32_t sid = base + j;
            const uint16_t slot = out_to_slot[sid];
            uint8_t* dst = borrow ? pkt_slots[slot] : (staging_base + static_cast<size_t>(slot) * stage_stride);
            std::memcpy(dst + off, out8 + static_cast<size_t>(j) * 64u, strip_len);
        }
    }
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

    // Overlap preflight on out_repairs vs src_ptrs and among out_repairs
    BumpArena arena;
    arena.init(workspace, workspace_bytes);
    {
        const size_t sort_mark = arena.mark();
        AddrEntry* o_ent = arena.alloc<AddrEntry>(repair_count);
        AddrEntry* s_ent = arena.alloc<AddrEntry>(pm.k);
        if (o_ent && s_ent) {
            for (size_t r = 0u; r < repair_count; ++r) {
                o_ent[r] = AddrEntry{reinterpret_cast<uintptr_t>(out_repairs[r]), static_cast<uint32_t>(r), 0u};
            }
            heapsort_addr_entries(o_ent, repair_count);
            for (size_t r = 1u; r < repair_count; ++r) {
                if (o_ent[r].lo < o_ent[r - 1u].lo + row_bytes) return kStatusInvalidArgument;
            }
            for (uint32_t i = 0u; i < pm.k; ++i) {
                s_ent[i] = AddrEntry{reinterpret_cast<uintptr_t>(src_ptrs[i]), i, 0u};
            }
            heapsort_addr_entries(s_ent, pm.k);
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

    // Striped 64-byte hot encode!
    for (size_t off = 0u; off < row_bytes; off += 64u) {
        const size_t strip_len = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
        if (!p32_encode_strip_64(pm, enc, *kt, src_ptrs, off, strip_len, d_stripe, B_stripe, scratch16k)) {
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
        heapsort_addr_entries(id_ent, pkt_count);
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
            heapsort_addr_entries(s_ent, num_slots);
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
            heapsort_addr_entries(o_ent, k);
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
    // For intact 8-row blocks (m == 8), this applies G_inv[bj], turning degree-8 rows into degree-2 Q rows!
    bool any_block_rref = false;
    if (num_surv_sys > 0u) {
        const uint32_t kb = pm.k / 8u;
        for (uint32_t bj = 0u; bj < kb; ++bj) {
            const uint8_t pres = sys_present[bj];
            if (pres == 0u) continue;
            uint32_t m_cnt = 0u;
            uint8_t subs[8];
            uint16_t rows_idx[8];
            uint8_t g_m[8];
            uint8_t c_m[8];
            for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
                if (((pres >> s_i) & 1u) != 0u) {
                    const uint32_t sid = bj * 8u + s_i;
                    subs[m_cnt] = static_cast<uint8_t>(s_i);
                    rows_idx[m_cnt] = out_to_slot[sid];
                    g_m[m_cnt] = G_blocks[sid];
                    c_m[m_cnt] = static_cast<uint8_t>(uint8_t{1u} << s_i);
                    ++m_cnt;
                }
            }
            if (m_cnt >= 2u) {
                uint32_t piv = 0u;
                for (uint32_t col = 0u; col < 8u && piv < m_cnt; ++col) {
                    uint32_t found = m_cnt;
                    for (uint32_t r = piv; r < m_cnt; ++r) {
                        if (((g_m[r] >> col) & 1u) != 0u) { found = r; break; }
                    }
                    if (found == m_cnt) continue;
                    if (found != piv) {
                        const uint8_t tg = g_m[piv]; g_m[piv] = g_m[found]; g_m[found] = tg;
                        const uint8_t tc = c_m[piv]; c_m[piv] = c_m[found]; c_m[found] = tc;
                    }
                    const uint8_t pg = g_m[piv];
                    const uint8_t pc = c_m[piv];
                    for (uint32_t r = 0u; r < m_cnt; ++r) {
                        if (r != piv && (((g_m[r] >> col) & 1u) != 0u)) {
                            g_m[r] ^= pg;
                            c_m[r] ^= pc;
                        }
                    }
                    ++piv;
                }
                any_block_rref = true;
            }
            for (uint32_t t = 0u; t < m_cnt; ++t) {
                (void)subs[t];
                rep_supp[static_cast<size_t>(rows_idx[t]) * pm.max_supp_deg] =
                    static_cast<uint16_t>((static_cast<uint16_t>(c_m[t]) << 8u) | g_m[t]);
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

        // Compute symbolic F in full or column-word slabs if u exceeds default_ucap!
        const size_t avail_f = arena.remaining();
        const size_t n_word_bytes = static_cast<size_t>(n) * sizeof(uint64_t);
        const size_t max_slab_w = (avail_f > 64u) ? ((avail_f - 64u) / n_word_bytes) : 0u;
        if (max_slab_w == 0u) return alloc_fail_rc;
        const uint32_t slab_w = (max_slab_w < u_words) ? static_cast<uint32_t>(max_slab_w) : u_words;
        uint64_t* F = arena.alloc<uint64_t>(static_cast<size_t>(n) * slab_w);
        if (!F) return alloc_fail_rc;

        uint16_t sys_tmp[48];
        for (uint32_t w0 = 0u; w0 < u_words; w0 += slab_w) {
            const uint32_t sw = (u_words - w0 < slab_w) ? (u_words - w0) : slab_w;
            const size_t sw_bytes = static_cast<size_t>(sw) * sizeof(uint64_t);
            std::memset(F, 0, static_cast<size_t>(n) * sw_bytes);
            const uint32_t i_beg = w0 * 64u;
            const uint32_t i_end = ((w0 + sw) * 64u < u) ? ((w0 + sw) * 64u) : u;
            for (uint32_t i = i_beg; i < i_end; ++i) {
                F[static_cast<size_t>(C[p0 + i]) * sw + ((i >> 6u) - w0)] = uint64_t{1u} << (i & 63u);
            }
            for (uint32_t step = 0u; step < p0; ++step) {
                const uint16_t piv_col = C[step];
                const uint16_t row = O[step];
                const uint16_t* rcols = nullptr;
                const uint32_t rlen = p32_get_row(rsrc, row, sys_tmp, &rcols);
                uint8_t* dst = reinterpret_cast<uint8_t*>(F + static_cast<size_t>(piv_col) * sw);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    if (rcols[t] != piv_col) {
                        kt->xor_row(dst, reinterpret_cast<const uint8_t*>(F + static_cast<size_t>(rcols[t]) * sw),
                                    sw_bytes);
                    }
                }
            }
            for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
                const uint16_t row = O[p0 + m_idx];
                const uint16_t* rcols = nullptr;
                const uint32_t rlen = p32_get_row(rsrc, row, sys_tmp, &rcols);
                uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
                for (uint32_t t = 0u; t < rlen; ++t) {
                    kt->xor_row(reinterpret_cast<uint8_t*>(hrow + w0),
                                reinterpret_cast<const uint8_t*>(F + static_cast<size_t>(rcols[t]) * sw),
                                sw_bytes);
                }
                if (w0 == 0u) {
                    hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
                }
            }
        }
        arena.rewind(after_h_mark);

        // M4RI 4-column nibble-sweep RREF
        uint64_t* m4ri_tbl = arena.alloc<uint64_t>(size_t{16u} * row_words);
        uint8_t*  is_piv   = arena.alloc<uint8_t>(u);
        if (!m4ri_tbl || !is_piv) return alloc_fail_rc;
        std::memset(is_piv, 0, u);
        rank_r = 0u;
        uint32_t col = 0u;
        while (col < u && rank_r < q) {
            uint32_t blk_cols[4] = {0u, 0u, 0u, 0u};
            uint32_t blk_cnt = 0u;
            const uint32_t blk_row_start = rank_r;
            while (col < u && rank_r < q && blk_cnt < 4u) {
                const uint32_t cw = col >> 6u;
                const uint64_t cb = uint64_t{1u} << (col & 63u);
                uint32_t piv = q;
                for (uint32_t r = rank_r; r < q; ++r) {
                    const uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                    uint64_t bv = (rr[cw] & cb) ? 1u : 0u;
                    for (uint32_t p = 0u; p < blk_cnt; ++p) {
                        const uint32_t pc = blk_cols[p];
                        if ((rr[pc >> 6u] & (uint64_t{1u} << (pc & 63u))) != 0u) {
                            const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                            if ((pr[cw] & cb) != 0u) bv ^= 1u;
                        }
                    }
                    if (bv != 0u) { piv = r; break; }
                }
                if (piv == q) { ++col; continue; }
                if (piv != rank_r) {
                    uint64_t* ra = H_aug + static_cast<size_t>(rank_r) * row_words;
                    uint64_t* rb = H_aug + static_cast<size_t>(piv) * row_words;
                    for (uint32_t w = 0u; w < row_words; ++w) {
                        const uint64_t t = ra[w]; ra[w] = rb[w]; rb[w] = t;
                    }
                }
                uint64_t* cur = H_aug + static_cast<size_t>(rank_r) * row_words;
                for (uint32_t p = 0u; p < blk_cnt; ++p) {
                    const uint32_t pc = blk_cols[p];
                    if ((cur[pc >> 6u] & (uint64_t{1u} << (pc & 63u))) != 0u) {
                        kt->xor_row(reinterpret_cast<uint8_t*>(cur),
                                    reinterpret_cast<const uint8_t*>(H_aug + static_cast<size_t>(blk_row_start + p) * row_words),
                                    row_bytes_u64);
                    }
                }
                for (uint32_t p = 0u; p < blk_cnt; ++p) {
                    uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                    if ((pr[cw] & cb) != 0u) {
                        kt->xor_row(reinterpret_cast<uint8_t*>(pr), reinterpret_cast<const uint8_t*>(cur),
                                    row_bytes_u64);
                    }
                }
                blk_cols[blk_cnt] = col;
                piv_cols[rank_r] = static_cast<uint16_t>(col);
                is_piv[col] = 1u;
                ++blk_cnt;
                ++rank_r;
                ++col;
            }
            if (blk_cnt == 0u) break;
            std::memset(m4ri_tbl, 0, row_bytes_u64);
            for (uint32_t b = 0u; b < blk_cnt; ++b) {
                const uint32_t bit = uint32_t{1u} << b;
                const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + b) * row_words;
                for (uint32_t idx = 0u; idx < bit; ++idx) {
                    kt->xor_row_copy(reinterpret_cast<uint8_t*>(m4ri_tbl + static_cast<size_t>(idx | bit) * row_words),
                                     reinterpret_cast<const uint8_t*>(m4ri_tbl + static_cast<size_t>(idx) * row_words),
                                     reinterpret_cast<const uint8_t*>(pr), row_bytes_u64);
                }
            }
            kt->m4ri_nibble_sweep(H_aug, m4ri_tbl, q, row_words, blk_row_start, blk_cnt, blk_cols);
        }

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

        uint16_t sys_tmp[48];
        for (uint32_t step = p0; step > 0u; --step) {
            const uint32_t k_idx = step - 1u;
            const uint16_t piv_col = C[k_idx];
            const uint16_t row = O[k_idx];
            const uint64_t tj = TT[piv_col];
            const uint16_t* rcols = nullptr;
            const uint32_t rlen = p32_get_row(rsrc, row, sys_tmp, &rcols);
            for (uint32_t t = 0u; t < rlen; ++t) {
                if (rcols[t] != piv_col) TT[rcols[t]] ^= tj;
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
    uint64_t is_p0_col_bits[288];
    const uint64_t* opt_is_p0_col = nullptr;
    if (!d_stripe || !w_buf || !shared_stage || !ab_buf) {
        // Compact streamed Phase-4 fallback when u exceeds default_ucap inside exact workspace!
        arena.rewind(p4_mark);
        d_stripe     = arena.alloc<uint8_t>(n * 64u);
        w_buf        = nullptr;
        shared_stage = arena.alloc<uint8_t>(shared_compact_bytes);
        ab_buf       = arena.alloc<uint8_t>(kP32H2Blk * 512u);
        if (!d_stripe || !shared_stage || !ab_buf) return alloc_fail_rc;
        const size_t p0_words = (n + 63u) / 64u;
        std::memset(is_p0_col_bits, 0, p0_words * sizeof(uint64_t));
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = C[step];
            is_p0_col_bits[c >> 6u] |= (uint64_t{1u} << (c & 63u));
        }
        opt_is_p0_col = is_p0_col_bits;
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

    // Fast path: if remaining arena slack fits a unified CSR (rx_offsets + rx_cols):
    // - when !any_block_rref (high loss, 1:1 RHS), use coarse AVX-512/AVX2 kt->solve_strip_64!
    // - when any_block_rref (low/mid loss), pass rx_off/rx_cols to p32_solve_strip_64_general!
    bool use_fast_csr = false;
    uint32_t* gen_rx_off = nullptr;
    uint16_t* gen_rx_cols = nullptr;
    SparseStripPlan fast_plan{};
    if ((w_buf != nullptr) && (row_bytes > 64u || (!any_block_rref && num_surv_sys <= 256u))) {
        uint16_t sys_tmp[48];
        size_t total_rx_nnz = 0u;
        for (size_t j = 0u; j < pkt_count; ++j) {
            const uint16_t* p = nullptr;
            total_rx_nnz += p32_get_row(rsrc, static_cast<uint32_t>(j), sys_tmp, &p);
        }
        const bool need_tc3 = (!any_block_rref && pm.tag_dim == 2u);
        const size_t need_csr =
            align_up_64((pkt_count + 1u) * sizeof(uint32_t)) +
            align_up_64((total_rx_nnz > 0u ? total_rx_nnz : 1u) * sizeof(uint16_t)) +
            (need_tc3 ? align_up_64(3u * n) : 0u);
        if (arena.remaining() >= need_csr) {
            uint32_t* rx_off = arena.alloc<uint32_t>(pkt_count + 1u);
            uint16_t* rx_cols = arena.alloc<uint16_t>(total_rx_nnz > 0u ? total_rx_nnz : 1u);
            uint8_t*  tc3 = need_tc3 ? arena.alloc<uint8_t>(3u * n) : tag_coords;
            if (rx_off && rx_cols && tc3) {
                uint32_t cur = 0u;
                for (size_t j = 0u; j < pkt_count; ++j) {
                    rx_off[j] = cur;
                    const uint16_t* p = nullptr;
                    const uint32_t len = p32_get_row(rsrc, static_cast<uint32_t>(j), sys_tmp, &p);
                    std::memcpy(rx_cols + cur, p, static_cast<size_t>(len) * sizeof(uint16_t));
                    cur += len;
                }
                rx_off[pkt_count] = cur;
                if (!any_block_rref) {
                    if (pm.tag_dim == 2u) {
                        const uint32_t m = pm.tag_m;
                        for (uint32_t c = 0u; c < n; ++c) {
                            const uint8_t r0 = tag_coords[static_cast<size_t>(c) * 2u + 0u];
                            const uint8_t r1 = tag_coords[static_cast<size_t>(c) * 2u + 1u];
                            uint32_t r2 = static_cast<uint32_t>(r0) + static_cast<uint32_t>(r1);
                            if (r2 >= m) r2 -= m;
                            tc3[static_cast<size_t>(c) * 3u + 0u] = r0;
                            tc3[static_cast<size_t>(c) * 3u + 1u] = r1;
                            tc3[static_cast<size_t>(c) * 3u + 2u] = static_cast<uint8_t>(r2);
                        }
                    }
                    // Pre-swap piv_col to last slot of every pivot row (required by solve_strip_64!)
                    for (uint32_t step = 0u; step < p0; ++step) {
                        const uint16_t piv_col = C[step];
                        const uint16_t row = O[step];
                        uint16_t* rptr = nullptr;
                        uint32_t rlen = 0u;
                        if (row < pkt_count) {
                            rptr = rx_cols + rx_off[row];
                            rlen = rx_off[row + 1u] - rx_off[row];
                        } else {
                            const uint32_t pr = row - static_cast<uint32_t>(pkt_count);
                            rptr = pre_cols + pre_off[pr];
                            rlen = pre_off[pr + 1u] - pre_off[pr];
                        }
                        if (rlen > 0u && rptr[rlen - 1u] != piv_col) {
                            for (uint32_t t = 0u; t + 1u < rlen; ++t) {
                                if (rptr[t] == piv_col) {
                                    rptr[t] = rptr[rlen - 1u];
                                    rptr[rlen - 1u] = piv_col;
                                    break;
                                }
                            }
                        }
                    }
                    fast_plan.C = C;
                    fast_plan.O = O;
                    fast_plan.rx_offsets = rx_off;
                    fast_plan.rx_supp = rx_cols;
                    fast_plan.pre_offsets = pre_off;
                    fast_plan.pre_cols = pre_cols;
                    fast_plan.piv_cols = piv_cols;
                    fast_plan.free_cols = free_cols;
                    fast_plan.tag_coords_3 = tc3;
                    fast_plan.Q_top_panels = Q_top_panels;
                    fast_plan.Q_bot_panels = Q_bot_panels;
                    fast_plan.Y_panels = Y_panels;
                    fast_plan.U_p_panels = U_p_panels;
                    fast_plan.R_panels = R_panels;
                    fast_plan.pencil = pencil;
                    fast_plan.orig_A = orig_A;
                    fast_plan.orig_B = orig_B;
                    fast_plan.n = static_cast<uint32_t>(n);
                    fast_plan.pkt_count = static_cast<uint32_t>(pkt_count);
                    fast_plan.max_supp_deg = pm.max_supp_deg;
                    fast_plan.p0 = p0;
                    fast_plan.u = u;
                    fast_plan.q = q;
                    fast_plan.rank_r = rank_r;
                    fast_plan.free_f = free_f;
                    fast_plan.q_chk = q_chk;
                    fast_plan.r_blk = r_blk;
                    fast_plan.q_blk = q_blk;
                    fast_plan.f_blk = f_blk;
                    fast_plan.chk_blk = chk_blk;
                    fast_plan.m = pm.tag_m;
                    fast_plan.m3_blk = m3_blk;
                    fast_plan.h = kP32H;
                    fast_plan.h2_blk = kP32H2Blk;
                    use_fast_csr = true;
                } else {
                    gen_rx_off = rx_off;
                    gen_rx_cols = rx_cols;
                }
            }
        }
    }

    const uint8_t* const* const_pkt_slots = reinterpret_cast<const uint8_t* const*>(pkt_slots);
    for (size_t off = 0u; off < row_bytes; off += 64u) {
        const size_t strip_len = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
        bool ok = false;
        if (use_fast_csr) {
            ok = kt->solve_strip_64(&fast_plan, const_pkt_slots, off, strip_len,
                                    d_stripe, w_buf, shared_stage, ab_buf);
        } else {
            ok = p32_solve_strip_64_general(
                rsrc, gen_rx_off, gen_rx_cols, C, O, piv_cols, free_cols, tag_coords,
                Q_top_panels, Q_bot_panels, Y_panels, U_p_panels, R_panels,
                pencil, orig_A, orig_B, p0, u, q, rank_r, free_f, q_chk,
                r_blk, q_blk, f_blk, chk_blk, m3_blk, *kt,
                const_pkt_slots, off, strip_len, d_stripe, w_buf, shared_stage, ab_buf,
                opt_is_p0_col);
        }
        if (!ok) return kStatusInconsistentEquation;

        p32_emit_missing_systematics_64(
            pm, L, P0, G_blocks, xi_buf, sys_present, out_to_slot, *kt,
            d_stripe, borrow, pkt_slots, staging_base, row_bytes, off, strip_len, ab_buf);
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

    if (!p32_encode_strip_64(pm, enc, *kt, src_ptrs, 0u, 64u, d_stripe, B_stripe, scratch16k)) {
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
