// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Cycle-0 Mode-B Quiet Microscope Harness for Serval v2 (Sweeps 1-4):
//   - Sweep 1 (m2) : M2-DEC (W in {128, 1024}, S=1408, loss 5..25%, reorder 0/16)
//   - Sweep 2 (r4) : Delayed-Pair R4 (D=3, D=5, LAZY_FULL_SCAN, c=2..256, 300 rollovers)
//   - Sweep 3 (t32): 67 B T32 variable-length framing (W=64, 0..64 B mix, e=1..3)
//   - Sweep 4 (pc) : PC6/PC5 BLOCK_PC (K=1024/4096/16384, S=1408 & 64, loss 5..100%, +0..+2)
//
// Hard Binary-Audit Purity:
//   - Strictly ISA BASELINE TU (0 SIMD/VEX/EVEX/BMI/tzcnt/popcnt, 0 .text COMDAT,
//     0 weak FUNC, 0 .init_array even at -O0).
//   - Public Hooks-OFF C99 ABI ONLY (#include "serval/serval_c.h"); passes 2-pass
//     `tests/audit_isa.py --hooks-off --check-linked-elfs --linked-elf bench_serval_v2`.

#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__POPCNT__) || defined(__PCLMUL__) || defined(__AVX__) || defined(__AVX2__) || \
    defined(__GFNI__) || defined(__AVX512F__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__)
# error "bench_serval_v2.cpp must be compiled strictly with baseline ISA flags"
#endif

#include "serval/serval_c.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>

namespace {

// ============================================================================
// Baseline Utilities (Zero STL Templates -> Zero COMDAT / Zero Weak FUNC)
// ============================================================================

static size_t align_up_64(size_t n) {
    return (n + size_t{63u}) & ~size_t{63u};
}

static bool checked_add_sz(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

static bool checked_mul_sz(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0u) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint8_t* alloc_aligned_64(size_t bytes) {
    if (bytes > SIZE_MAX - size_t{64u}) return nullptr;
    const size_t sz = align_up_64(bytes == 0u ? size_t{64u} : bytes);
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(sz, 64u);
#else
    if (posix_memalign(&ptr, 64u, sz) != 0) {
        ptr = nullptr;
    }
#endif
    if (ptr != nullptr) {
        std::memset(ptr, 0, sz);
    }
    return static_cast<uint8_t*>(ptr);
}

static void free_aligned_64(void* ptr) {
    if (ptr == nullptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

static bool now_ns(uint64_t* out_ns) {
    struct timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) {
        return false;
    }
    if (ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1000000000L) {
        return false;
    }
    *out_ns = static_cast<uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
              static_cast<uint64_t>(ts.tv_nsec);
    return true;
}

static bool checked_elapsed_ns(uint64_t t0, uint64_t t1, uint64_t* out_dt) {
    if (t1 < t0) return false;
    *out_dt = t1 - t0;
    return true;
}

static bool is_finite_double(double v) {
    uint64_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52u) & UINT64_C(0x7FF)) != UINT64_C(0x7FF);
}

static bool has_hardware_tsc() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return true;
#else
    return false;
#endif
}

static bool read_tsc_start(uint64_t* out_tsc) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    uint32_t lo = 0u, hi = 0u;
    // Strictly baseline SSE2 lfence + Pentium rdtsc (serialized start barrier)
    __asm__ __volatile__("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) : : "memory");
    *out_tsc = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
    return true;
#else
    (void)out_tsc;
    return false;
#endif
}

static bool read_tsc_end(uint64_t* out_tsc) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    uint32_t lo = 0u, hi = 0u;
    // Strictly baseline SSE2 lfence + rdtsc + lfence (serialized end barrier)
    __asm__ __volatile__("lfence\n\trdtsc\n\tlfence" : "=a"(lo), "=d"(hi) : : "memory");
    *out_tsc = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
    return true;
#else
    (void)out_tsc;
    return false;
#endif
}

static bool calibrate_tsc_ghz(double* out_ghz) {
    if (!has_hardware_tsc()) {
        *out_ghz = 0.0;
        return false;
    }
    uint64_t t0 = 0u, c0 = 0u, t1 = 0u, c1 = 0u, cur = 0u;
    if (!now_ns(&t0) || !read_tsc_start(&c0)) {
        return false;
    }
    volatile uint64_t sink = 0u;
    while (true) {
        if (!now_ns(&cur) || cur < t0) {
            return false;
        }
        if ((cur - t0) >= UINT64_C(20000000)) {
            break;
        }
        sink = sink + 1u;
    }
    if (!read_tsc_end(&c1) || !now_ns(&t1)) {
        return false;
    }
    (void)sink;
    if (t1 <= t0 || c1 <= c0) {
        return false;
    }
    const double ghz = static_cast<double>(c1 - c0) / static_cast<double>(t1 - t0);
    if (!is_finite_double(ghz) || ghz <= 0.0) {
        return false;
    }
    *out_ghz = ghz;
    return true;
}

static void do_not_optimize_bytes(const void* p) {
#if !defined(_MSC_VER)
    __asm__ __volatile__("" : : "r"(p) : "memory");
#else
    (void)p;
#endif
}

// Deterministic SplitMix64 PRNG
static uint64_t splitmix64_next(uint64_t* state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27u)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31u);
}

static void fill_deterministic(uint8_t* dst, size_t len, uint64_t seed) {
    uint64_t st = seed ^ UINT64_C(0xA5A55A5AF00DF00D);
    size_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = splitmix64_next(&st);
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < len) {
        const uint64_t v = splitmix64_next(&st);
        std::memcpy(dst + i, &v, len - i);
    }
}

// Sequence-unique payload generator (injective in seq for every S >= 4!)
static void fill_seq_unique_packet(uint8_t* dst, size_t len, uint64_t seed, uint64_t seq) {
    fill_deterministic(dst, len, seed ^ UINT64_C(0x7777777712345678) ^
                                     (seq * UINT64_C(0x9E3779B97F4A7C15)));
    if (len >= 4u) {
        const uint32_t tag = static_cast<uint32_t>(seq ^ (seed & UINT64_C(0xFFFFFFFF)));
        std::memcpy(dst, &tag, sizeof(tag));
    }
}

static void make_code_seed(uint8_t seed_out[32], uint64_t seed) {
    fill_deterministic(seed_out, 32u, seed ^ UINT64_C(0x53455256414C5632));
    if (seed_out[0] == 0u) seed_out[0] = 0x5Au;
}

// Non-template heapsort for double arrays (zero COMDAT / zero weak FUNC!)
static void sift_down_double(double* a, size_t start, size_t end) {
    size_t root = start;
    while (root * 2u + 1u <= end) {
        size_t child = root * 2u + 1u;
        size_t swap_idx = root;
        if (a[swap_idx] < a[child]) swap_idx = child;
        if (child + 1u <= end && a[swap_idx] < a[child + 1u]) swap_idx = child + 1u;
        if (swap_idx == root) return;
        const double tmp = a[root];
        a[root] = a[swap_idx];
        a[swap_idx] = tmp;
        root = swap_idx;
    }
}

static void sort_doubles(double* a, size_t n) {
    if (n < 2u) return;
    for (size_t start = (n - 2u) / 2u + 1u; start > 0u; --start) {
        sift_down_double(a, start - 1u, n - 1u);
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        const double tmp = a[end];
        a[end] = a[0];
        a[0] = tmp;
        sift_down_double(a, 0u, end - 1u);
    }
}

struct DistStats {
    size_t count;
    double p10;
    double p50;
    double p90;
    double p99;
    double max_val;
    double mean;
};

static DistStats compute_stats(double* samples, size_t count) {
    DistStats st{};
    st.count = count;
    if (count == 0u) return st;
    double sum = 0.0;
    for (size_t i = 0u; i < count; ++i) sum += samples[i];
    st.mean = sum / static_cast<double>(count);
    sort_doubles(samples, count);
    auto pct = [&](double q) -> double {
        const size_t rank = static_cast<size_t>(std::ceil(q * static_cast<double>(count)));
        const size_t idx = (rank == 0u) ? 0u : ((rank >= count) ? (count - 1u) : (rank - 1u));
        return samples[idx];
    };
    st.p10 = pct(0.10);
    st.p50 = pct(0.50);
    st.p90 = pct(0.90);
    st.p99 = pct(0.99);
    st.max_val = samples[count - 1u];
    return st;
}

static void fmt_opt_double(char* buf, size_t cap, bool valid, const char* fmt, double val) {
    if (!valid || !is_finite_double(val)) {
        std::snprintf(buf, cap, "NA");
    } else {
        std::snprintf(buf, cap, fmt, val);
    }
}

static const char* canonical_isa_name(serval_isa_t isa) {
    switch (isa) {
        case SERVAL_ISA_SCALAR:      return "scalar";
        case SERVAL_ISA_NEON:        return "neon";
        case SERVAL_ISA_SSSE3:       return "ssse3";
        case SERVAL_ISA_AVX128:      return "avx128";
        case SERVAL_ISA_AVX2:        return "avx2";
        case SERVAL_ISA_AVX2_GFNI:   return "avx2_gfni";
        case SERVAL_ISA_AVX512:      return "avx512";
        case SERVAL_ISA_AVX512_GFNI: return "avx512_gfni";
        default:                     return "unknown";
    }
}

static bool parse_isa_arg(const char* name, uint32_t* out_isa, const char** out_canon) {
    if (std::strcmp(name, "auto") == 0) {
        *out_isa = SERVAL_V2_ISA_AUTO;
        *out_canon = "auto";
        return true;
    }
    if (std::strcmp(name, "scalar") == 0) {
        *out_isa = SERVAL_ISA_SCALAR;
        *out_canon = "scalar";
        return true;
    }
    if (std::strcmp(name, "neon") == 0) {
        *out_isa = SERVAL_ISA_NEON;
        *out_canon = "neon";
        return true;
    }
    if (std::strcmp(name, "ssse3") == 0) {
        *out_isa = SERVAL_ISA_SSSE3;
        *out_canon = "ssse3";
        return true;
    }
    if (std::strcmp(name, "avx128") == 0) {
        *out_isa = SERVAL_ISA_AVX128;
        *out_canon = "avx128";
        return true;
    }
    if (std::strcmp(name, "avx2") == 0) {
        *out_isa = SERVAL_ISA_AVX2;
        *out_canon = "avx2";
        return true;
    }
    if (std::strcmp(name, "avx2_gfni") == 0) {
        *out_isa = SERVAL_ISA_AVX2_GFNI;
        *out_canon = "avx2_gfni";
        return true;
    }
    if (std::strcmp(name, "avx512") == 0) {
        *out_isa = SERVAL_ISA_AVX512;
        *out_canon = "avx512";
        return true;
    }
    if (std::strcmp(name, "avx512_gfni") == 0) {
        *out_isa = SERVAL_ISA_AVX512_GFNI;
        *out_canon = "avx512_gfni";
        return true;
    }
    return false;
}

static bool is_all_ascii_digits(const char* s) {
    if (s == nullptr || s[0] == '\0') return false;
    for (size_t i = 0u; s[i] != '\0'; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return true;
}

static bool parse_u64_strict(const char* s, uint64_t* out) {
    if (!is_all_ascii_digits(s)) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') return false;
    *out = static_cast<uint64_t>(v);
    return true;
}

static bool parse_u32_strict(const char* s, uint32_t* out) {
    uint64_t v = 0u;
    if (!parse_u64_strict(s, &v) || v > UINT64_C(0xFFFFFFFF)) return false;
    *out = static_cast<uint32_t>(v);
    return true;
}

static uint32_t r4_period_for_w(uint32_t w) {
    switch (w) {
        case 64u:
        case 128u:
            return 15u;
        case 1024u:
            return 85u;
        case 4096u:
        case 8192u:
        case 16384u:
            return 255u;
        default:
            return 0u;
    }
}

struct CliConfig {
    const char* suite;
    uint32_t    isa;
    const char* isa_name;
    uint32_t    w;
    bool        w_set;
    uint32_t    s;
    bool        s_set;
    uint32_t    k;
    bool        k_set;
    uint32_t    g;
    uint32_t    loss_pct;
    bool        loss_set;
    uint32_t    reorder;
    const char* law_name;
    uint32_t    cadence;
    uint32_t    rollovers;
    uint32_t    overhead;
    bool        overhead_set;
    uint32_t    burst;
    uint32_t    warmup;
    uint32_t    reps;
    uint64_t    seed;
    bool        smoke;
    bool        verify;
    bool        m2_lazy_horizon;
};

// ============================================================================
// Sweep 1: M2-DEC (W in {128, 1024}, S=1408, loss 5..25%, reorder 0/16)
// ============================================================================

struct ReorderItem {
    uint64_t seq;
};

static int run_sweep_m2(const CliConfig& cfg) {
    if (cfg.s < 4u || (cfg.s % 4u) != 0u) {
        std::fprintf(stderr, "[ERROR] m2 requires --s >= 4 and multiple of 4 (got %u)\n", cfg.s);
        return 2;
    }

    serval_v2_options_t enc_opts{};
    serval_v2_options_t dec_opts{};
    if (serval_stream_v2_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_R4) != SERVAL_STATUS_OK ||
        serval_stream_v2_config_default(&dec_opts, SERVAL_WIRE_V2_STREAM_R4) != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] m2 config_default failed\n");
        return 1;
    }
    enc_opts.w = cfg.w;
    enc_opts.packet_bytes = cfg.s;
    enc_opts.isa = cfg.isa;
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.session_epoch = 1u;
    make_code_seed(enc_opts.code_seed, cfg.seed ^ UINT64_C(0x1111));

    dec_opts = enc_opts;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;
    if (cfg.m2_lazy_horizon) {
        dec_opts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;
    }
    if (dec_opts.reorder_capacity < cfg.reorder) {
        dec_opts.reorder_capacity = cfg.reorder;
    }

    size_t enc_ws_bytes = 0u, dec_ws_bytes = 0u;
    serval_status_t st = serval_stream_v2_encoder_workspace_bytes(&enc_opts, &enc_ws_bytes);
    if (st != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] m2 encoder_workspace_bytes(W=%u,S=%u) failed: %d (%s)\n",
                     cfg.w, cfg.s, st, serval_status_string(st));
        return 1;
    }
    st = serval_stream_v2_decoder_workspace_bytes(&dec_opts, &dec_ws_bytes);
    if (st != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] m2 decoder_workspace_bytes(W=%u,S=%u) failed: %d (%s)\n",
                     cfg.w, cfg.s, st, serval_status_string(st));
        return 1;
    }

    const uint32_t total_srcs = cfg.smoke ? (cfg.w + 256u) : (cfg.w * 4u);
    const size_t pkt_bytes = static_cast<size_t>(cfg.s);
    const uint32_t max_repairs = total_srcs + 128u;
    size_t src_pool_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(total_srcs), pkt_bytes, &src_pool_bytes)) {
        std::fprintf(stderr, "[ERROR] m2 size overflow\n");
        return 2;
    }

    uint8_t* enc_ws = alloc_aligned_64(enc_ws_bytes);
    uint8_t* dec_ws = alloc_aligned_64(dec_ws_bytes);
    uint8_t* src_pool = alloc_aligned_64(src_pool_bytes);
    uint8_t* wire_buf = alloc_aligned_64(pkt_bytes + 64u);
    uint8_t* pop_buf = alloc_aligned_64(pkt_bytes + 64u);
    uint8_t* lost_flags = static_cast<uint8_t*>(std::calloc(total_srcs, 1u));
    uint8_t* rec_flags = static_cast<uint8_t*>(std::calloc(total_srcs, 1u));
    double* add_src_ns = static_cast<double*>(std::calloc(total_srcs, sizeof(double)));
    double* add_rep_ns = static_cast<double*>(std::calloc(max_repairs, sizeof(double)));
    double* pop_ns = static_cast<double*>(std::calloc(total_srcs, sizeof(double)));

    if (!enc_ws || !dec_ws || !src_pool || !wire_buf || !pop_buf ||
        !lost_flags || !rec_flags || !add_src_ns || !add_rep_ns || !pop_ns) {
        std::fprintf(stderr, "[ERROR] m2 allocation failed\n");
        free_aligned_64(enc_ws); free_aligned_64(dec_ws); free_aligned_64(src_pool);
        free_aligned_64(wire_buf); free_aligned_64(pop_buf);
        std::free(lost_flags); std::free(rec_flags);
        std::free(add_src_ns); std::free(add_rep_ns); std::free(pop_ns);
        return 1;
    }

    for (uint32_t i = 0u; i < total_srcs; ++i) {
        fill_seq_unique_packet(src_pool + static_cast<size_t>(i) * pkt_bytes, pkt_bytes, cfg.seed, i);
    }

    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    int rc = 0;
    size_t n_add_src = 0u, n_add_rep = 0u, n_pop = 0u;
    uint64_t total_dec_ns = 0u;
    uint32_t total_lost = 0u;
    uint32_t lost_recovered = 0u;
    uint32_t total_popped = 0u;
    uint64_t verified_checks = 0u;

    uint64_t max_delivered_seq = 0u;
    bool has_delivered_src = false;
    uint32_t delivered_sources = 0u;
    uint32_t reorder_inversions = 0u;

    if (serval_stream_v2_encoder_create(&enc_opts, enc_ws, enc_ws_bytes, &enc) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_create(&dec_opts, dec_ws, dec_ws_bytes, &dec) != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] m2 create failed\n");
        rc = 1;
    }

    const uint32_t jitter = (cfg.reorder > 32u) ? 32u : cfg.reorder;
    ReorderItem reorder_buf[32];
    for (uint32_t i = 0u; i < 32u; ++i) reorder_buf[i].seq = 0u;
    uint32_t reorder_cnt = 0u;

    // Strictly decoupled PRNG streams so reorder=0 and reorder=16 have identical loss draws!
    uint64_t rng_loss = cfg.seed ^ UINT64_C(0xCAFEBABE12345678);
    uint64_t rng_reord = cfg.seed ^ UINT64_C(0xD00DFEED87654321);
    uint64_t repair_ord = 0u;
    uint32_t lost_since_repair = 0u;
    const uint32_t rep_every = (cfg.loss_pct >= 25u) ? 3u :
                               (cfg.loss_pct >= 15u) ? 5u :
                               (cfg.loss_pct >= 10u) ? 7u : 12u;

    auto drain_recovered = [&](uint32_t* out_drained_count) -> bool {
        uint32_t drained_here = 0u;
        while (true) {
            uint64_t out_seq = 0u;
            size_t out_bytes = 0u;
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) {
                std::fprintf(stderr, "[ERROR] m2 clock_gettime failed\n");
                return false;
            }
            const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(
                dec, &out_seq, pop_buf, pkt_bytes, &out_bytes);
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) {
                std::fprintf(stderr, "[ERROR] m2 clock_gettime monotonic error\n");
                return false;
            }
            total_dec_ns += dt;
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) {
                if (out_drained_count != nullptr) *out_drained_count = drained_here;
                return true;
            }
            if (pst != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[ERROR] m2 pop_recovered failed: %d (%s)\n",
                             pst, serval_status_string(pst));
                return false;
            }
            if (n_pop < total_srcs) {
                pop_ns[n_pop++] = static_cast<double>(dt);
            }
            if (out_seq >= total_srcs || out_bytes != pkt_bytes) {
                std::fprintf(stderr, "[ERROR] m2 pop_recovered invalid seq=%llu bytes=%zu\n",
                             static_cast<unsigned long long>(out_seq), out_bytes);
                return false;
            }
            if (rec_flags[out_seq] != 0u) {
                std::fprintf(stderr, "[ERROR] m2 duplicate pop_recovered on seq=%llu\n",
                             static_cast<unsigned long long>(out_seq));
                return false;
            }
            if (cfg.verify) {
                if (std::memcmp(pop_buf, src_pool + static_cast<size_t>(out_seq) * pkt_bytes, pkt_bytes) != 0) {
                    std::fprintf(stderr, "[ERROR] m2 memcmp mismatch on seq=%llu\n",
                                 static_cast<unsigned long long>(out_seq));
                    return false;
                }
                ++verified_checks;
            }
            rec_flags[out_seq] = 1u;
            ++total_popped;
            ++drained_here;
            if (lost_flags[out_seq] != 0u) {
                ++lost_recovered;
            }
        }
    };

    auto feed_source_to_dec = [&](uint64_t seq) -> bool {
        if (has_delivered_src && seq < max_delivered_seq) {
            ++reorder_inversions;
        }
        if (!has_delivered_src || seq > max_delivered_seq) {
            max_delivered_seq = seq;
            has_delivered_src = true;
        }
        ++delivered_sources;

        const uint8_t* ptr = src_pool + static_cast<size_t>(seq) * pkt_bytes;
        uint64_t call_total_dt = 0u;
        serval_status_t dst = SERVAL_STATUS_NEED_DRAIN;
        for (uint32_t tries = 0u; tries < 64u; ++tries) {
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) return false;
            dst = serval_stream_v2_decoder_add_source(dec, seq, ptr, pkt_bytes);
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) return false;
            total_dec_ns += dt;
            call_total_dt += dt;
            if (dst != SERVAL_STATUS_NEED_DRAIN) {
                break;
            }
            uint32_t drained = 0u;
            if (!drain_recovered(&drained)) return false;
            if (drained == 0u) {
                std::fprintf(stderr, "[ERROR] m2 add_source(seq=%llu) NEED_DRAIN with 0 drained\n",
                             static_cast<unsigned long long>(seq));
                return false;
            }
        }
        // Only accept DUPLICATE_PACKET if this reordered source was already popped via repair!
        if (dst == SERVAL_STATUS_DUPLICATE_PACKET && rec_flags[seq] == 0u) {
            std::fprintf(stderr, "[ERROR] m2 unexpected DUPLICATE_PACKET for unpopped seq=%llu\n",
                         static_cast<unsigned long long>(seq));
            return false;
        }
        if (dst != SERVAL_STATUS_OK && dst != SERVAL_STATUS_DUPLICATE_PACKET) {
            std::fprintf(stderr, "[ERROR] m2 add_source(seq=%llu) failed: %d (%s)\n",
                         static_cast<unsigned long long>(seq), dst, serval_status_string(dst));
            return false;
        }
        if (n_add_src < total_srcs) {
            add_src_ns[n_add_src++] = static_cast<double>(call_total_dt);
        }
        return drain_recovered(nullptr);
    };

    auto feed_repair_to_dec = [&](uint64_t rord, uint64_t newest_seq,
                                  const uint8_t* buf, size_t len, bool record_sample) -> bool {
        uint64_t call_total_dt = 0u;
        serval_status_t rst = SERVAL_STATUS_NEED_DRAIN;
        for (uint32_t tries = 0u; tries < 64u; ++tries) {
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) return false;
            rst = serval_stream_v2_decoder_add_repair(dec, rord, newest_seq, buf, len);
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) return false;
            total_dec_ns += dt;
            call_total_dt += dt;
            if (rst != SERVAL_STATUS_NEED_DRAIN) {
                break;
            }
            uint32_t drained = 0u;
            if (!drain_recovered(&drained)) return false;
            if (drained == 0u) {
                std::fprintf(stderr, "[ERROR] m2 add_repair(ord=%llu) NEED_DRAIN with 0 drained\n",
                             static_cast<unsigned long long>(rord));
                return false;
            }
        }
        if (rst != SERVAL_STATUS_OK && rst != SERVAL_STATUS_DEPENDENT_REPAIR) {
            std::fprintf(stderr, "[ERROR] m2 add_repair(ord=%llu) failed: %d (%s)\n",
                         static_cast<unsigned long long>(rord), rst, serval_status_string(rst));
            return false;
        }
        if (record_sample && n_add_rep < max_repairs) {
            add_rep_ns[n_add_rep++] = static_cast<double>(call_total_dt);
        }
        return drain_recovered(nullptr);
    };

    if (rc == 0) {
        for (uint32_t seq = 0u; seq < total_srcs; ++seq) {
            const uint8_t* ptr = src_pool + static_cast<size_t>(seq) * pkt_bytes;
            if (serval_stream_v2_encoder_add_source(enc, seq, ptr, pkt_bytes) != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[ERROR] m2 enc add_source failed at seq=%u\n", seq);
                rc = 1;
                break;
            }

            // 1. Flush any buffered reordered packets whose lag has reached `jitter`
            if (jitter > 0u) {
                while (reorder_cnt > 0u) {
                    uint32_t oldest_idx = 0u;
                    for (uint32_t k = 1u; k < reorder_cnt; ++k) {
                        if (reorder_buf[k].seq < reorder_buf[oldest_idx].seq) {
                            oldest_idx = k;
                        }
                    }
                    if ((seq - reorder_buf[oldest_idx].seq) >= jitter) {
                        const uint64_t deliver_seq = reorder_buf[oldest_idx].seq;
                        reorder_buf[oldest_idx] = reorder_buf[--reorder_cnt];
                        if (!feed_source_to_dec(deliver_seq)) { rc = 1; break; }
                    } else {
                        break;
                    }
                }
                if (rc != 0) break;
            }

            // 2. Independent deterministic loss draw (keep last 16 packets clean so tail resolves)
            const bool is_lost = (seq + 16u < total_srcs) &&
                                 ((splitmix64_next(&rng_loss) % 100u) < cfg.loss_pct);
            if (is_lost) {
                lost_flags[seq] = 1u;
                ++total_lost;
                ++lost_since_repair;
            } else {
                if (jitter == 0u) {
                    if (!feed_source_to_dec(seq)) { rc = 1; break; }
                } else {
                    // Enqueue seq first (reorder_cnt can now reach jitter!), then randomly
                    // emit a buffered packet whenever full OR coin-flip with >= 2 items!
                    reorder_buf[reorder_cnt++].seq = seq;
                    if (reorder_cnt == jitter ||
                        (reorder_cnt >= 2u && (splitmix64_next(&rng_reord) & 1u) != 0u)) {
                        const uint32_t pick = static_cast<uint32_t>(splitmix64_next(&rng_reord) % reorder_cnt);
                        const uint64_t deliver_seq = reorder_buf[pick].seq;
                        reorder_buf[pick] = reorder_buf[--reorder_cnt];
                        if (!feed_source_to_dec(deliver_seq)) { rc = 1; break; }
                    }
                }
            }

            // 3. Emit repair on cadence (or extra catch-up burst if loss backlog grew)
            const bool emit_now = (((seq + 1u) % rep_every) == 0u) || (lost_since_repair >= 4u);
            if (emit_now) {
                const uint32_t bursts = (lost_since_repair >= 4u) ? 2u : 1u;
                for (uint32_t b = 0u; b < bursts && repair_ord < max_repairs; ++b) {
                    size_t written = 0u;
                    if (serval_stream_v2_encoder_emit_repair(enc, repair_ord, wire_buf, pkt_bytes, &written) != SERVAL_STATUS_OK ||
                        written != pkt_bytes) {
                        std::fprintf(stderr, "[ERROR] m2 emit_repair failed at ord=%llu\n",
                                     static_cast<unsigned long long>(repair_ord));
                        rc = 1;
                        break;
                    }
                    if (!feed_repair_to_dec(repair_ord, seq, wire_buf, written, true)) {
                        rc = 1;
                        break;
                    }
                    ++repair_ord;
                }
                if (rc != 0) break;
                lost_since_repair = 0u;
            }
        }
        // Flush any remaining reordered sources in ascending sequence order
        while (rc == 0 && reorder_cnt > 0u) {
            uint32_t oldest_idx = 0u;
            for (uint32_t k = 1u; k < reorder_cnt; ++k) {
                if (reorder_buf[k].seq < reorder_buf[oldest_idx].seq) {
                    oldest_idx = k;
                }
            }
            const uint64_t deliver_seq = reorder_buf[oldest_idx].seq;
            reorder_buf[oldest_idx] = reorder_buf[--reorder_cnt];
            if (!feed_source_to_dec(deliver_seq)) { rc = 1; break; }
        }
        // Flush trailing repairs until every true lost packet is recovered
        for (uint32_t k = 0u; rc == 0 && lost_recovered < total_lost && k < 64u && repair_ord < max_repairs; ++k) {
            size_t written = 0u;
            if (serval_stream_v2_encoder_emit_repair(enc, repair_ord, wire_buf, pkt_bytes, &written) != SERVAL_STATUS_OK ||
                written != pkt_bytes) {
                std::fprintf(stderr, "[ERROR] m2 tail emit_repair failed at ord=%llu\n",
                             static_cast<unsigned long long>(repair_ord));
                rc = 1;
                break;
            }
            if (!feed_repair_to_dec(repair_ord, total_srcs - 1u, wire_buf, written, true)) {
                rc = 1;
                break;
            }
            ++repair_ord;
        }
    }

    // [SC0-R2-P0-2] When --loss 0 & verify enabled, perform an isolated post-timing 1-loss
    // recovery check so verified=1 ALWAYS proves >= 1 bit-exact memcmp!
    if (rc == 0 && cfg.verify && total_lost == 0u && verified_checks == 0u) {
        const uint32_t probe_n = (cfg.w < 16u) ? cfg.w : 16u;
        if (serval_stream_v2_encoder_reset(enc, 777u) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_reset(dec, 777u) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[ERROR] m2 0-loss verification probe reset failed\n");
            rc = 1;
        } else {
            for (uint32_t i = 0u; rc == 0 && i < probe_n; ++i) {
                const uint8_t* ptr = src_pool + static_cast<size_t>(i) * pkt_bytes;
                if (serval_stream_v2_encoder_add_source(enc, i, ptr, pkt_bytes) != SERVAL_STATUS_OK) {
                    rc = 1;
                    break;
                }
                if (i > 0u && serval_stream_v2_decoder_add_source(dec, i, ptr, pkt_bytes) != SERVAL_STATUS_OK) {
                    rc = 1;
                    break;
                }
            }
            size_t written = 0u;
            if (rc == 0 &&
                (serval_stream_v2_encoder_emit_repair(enc, 0u, wire_buf, pkt_bytes, &written) != SERVAL_STATUS_OK ||
                 written != pkt_bytes ||
                 serval_stream_v2_decoder_add_repair(dec, 0u, probe_n - 1u, wire_buf, written) != SERVAL_STATUS_OK)) {
                std::fprintf(stderr, "[ERROR] m2 0-loss verification probe repair failed\n");
                rc = 1;
            }
            if (rc == 0) {
                uint64_t oseq = 0u;
                size_t ob = 0u;
                if (serval_stream_v2_decoder_pop_recovered(dec, &oseq, pop_buf, pkt_bytes, &ob) != SERVAL_STATUS_OK ||
                    oseq != 0u || ob != pkt_bytes ||
                    std::memcmp(pop_buf, src_pool, pkt_bytes) != 0) {
                    std::fprintf(stderr, "[ERROR] m2 0-loss verification probe recovery mismatch\n");
                    rc = 1;
                } else {
                    ++verified_checks;
                }
            }
        }
    }

    if (enc != nullptr) serval_stream_v2_encoder_destroy(enc);
    if (dec != nullptr) serval_stream_v2_decoder_destroy(dec);

    uint32_t lost_unrecovered = 0u;
    if (rc == 0) {
        for (uint32_t s = 0u; s < total_srcs; ++s) {
            if (lost_flags[s] != 0u && rec_flags[s] == 0u) {
                ++lost_unrecovered;
            }
        }
        if (lost_unrecovered != 0u) {
            std::fprintf(stderr,
                         "[ERROR] m2 unrecovered lost packets: lost=%u lost_recovered=%u lost_unrecovered=%u popped=%u\n",
                         total_lost, lost_recovered, lost_unrecovered, total_popped);
            rc = 1;
        }
        if (rc == 0 && jitter > 0u && delivered_sources > jitter && reorder_inversions == 0u) {
            std::fprintf(stderr, "[ERROR] m2 reorder=%u produced 0 delivery inversions!\n", jitter);
            rc = 1;
        }
        if (rc == 0 && cfg.verify && (verified_checks < total_lost || verified_checks == 0u)) {
            std::fprintf(stderr, "[ERROR] m2 insufficient verified memcmps (%llu for lost=%u)\n",
                         static_cast<unsigned long long>(verified_checks), total_lost);
            rc = 1;
        }
    }

    if (rc == 0) {
        const DistStats s_add = compute_stats(add_src_ns, n_add_src);
        const DistStats s_rep = compute_stats(add_rep_ns, n_add_rep);
        const DistStats s_pop = compute_stats(pop_ns, n_pop);
        const double total_payload_bytes = static_cast<double>(total_srcs) * static_cast<double>(pkt_bytes);
        const double dec_gbs = (total_dec_ns > 0u) ? (total_payload_bytes / static_cast<double>(total_dec_ns)) : 0.0;
        const uint32_t verified_flag =
            (cfg.verify && lost_unrecovered == 0u && verified_checks >= total_lost && verified_checks > 0u)
                ? 1u : 0u;

        char add_p10_s[32], add_p50_s[32], add_p90_s[32], add_p99_s[32];
        char rep_p10_s[32], rep_p50_s[32], rep_p90_s[32], rep_p99_s[32];
        char pop_p50_s[32], pop_p99_s[32];
        fmt_opt_double(add_p10_s, sizeof(add_p10_s), s_add.count > 0u, "%.1f", s_add.p10);
        fmt_opt_double(add_p50_s, sizeof(add_p50_s), s_add.count > 0u, "%.1f", s_add.p50);
        fmt_opt_double(add_p90_s, sizeof(add_p90_s), s_add.count > 0u, "%.1f", s_add.p90);
        fmt_opt_double(add_p99_s, sizeof(add_p99_s), s_add.count > 0u, "%.1f", s_add.p99);
        fmt_opt_double(rep_p10_s, sizeof(rep_p10_s), s_rep.count > 0u, "%.1f", s_rep.p10);
        fmt_opt_double(rep_p50_s, sizeof(rep_p50_s), s_rep.count > 0u, "%.1f", s_rep.p50);
        fmt_opt_double(rep_p90_s, sizeof(rep_p90_s), s_rep.count > 0u, "%.1f", s_rep.p90);
        fmt_opt_double(rep_p99_s, sizeof(rep_p99_s), s_rep.count > 0u, "%.1f", s_rep.p99);
        fmt_opt_double(pop_p50_s, sizeof(pop_p50_s), s_pop.count > 0u, "%.1f", s_pop.p50);
        fmt_opt_double(pop_p99_s, sizeof(pop_p99_s), s_pop.count > 0u, "%.1f", s_pop.p99);

        std::printf(
            "bench_serval_v2 suite=m2 isa=%s W=%u S=%u loss=%u reorder=%u reorder_inversions=%u "
            "enc_ws=%zu dec_ws=%zu lost=%u lost_recovered=%u lost_unrecovered=%u popped=%u "
            "add_src_n=%zu add_rep_n=%zu pop_n=%zu "
            "add_src_p10_ns=%s add_src_p50_ns=%s add_src_p90_ns=%s add_src_p99_ns=%s "
            "add_rep_p10_ns=%s add_rep_p50_ns=%s add_rep_p90_ns=%s add_rep_p99_ns=%s "
            "pop_p50_ns=%s pop_p99_ns=%s dec_gbs=%.4f verified=%u\n",
            cfg.isa_name, cfg.w, cfg.s, cfg.loss_pct, cfg.reorder, reorder_inversions,
            enc_ws_bytes, dec_ws_bytes, total_lost, lost_recovered, lost_unrecovered, total_popped,
            n_add_src, n_add_rep, n_pop,
            add_p10_s, add_p50_s, add_p90_s, add_p99_s,
            rep_p10_s, rep_p50_s, rep_p90_s, rep_p99_s,
            pop_p50_s, pop_p99_s, dec_gbs, verified_flag);
    }

    free_aligned_64(enc_ws);
    free_aligned_64(dec_ws);
    free_aligned_64(src_pool);
    free_aligned_64(wire_buf);
    free_aligned_64(pop_buf);
    std::free(lost_flags);
    std::free(rec_flags);
    std::free(add_src_ns);
    std::free(add_rep_ns);
    std::free(pop_ns);
    return rc;
}

// ============================================================================
// Sweep 2: Delayed-Pair R4 (D=3, D=5, LAZY_FULL_SCAN) + Full Rollovers & Late RX
// ============================================================================

static int run_sweep_r4(const CliConfig& cfg) {
    if (cfg.s < 4u || (cfg.s % 4u) != 0u) {
        std::fprintf(stderr, "[ERROR] r4 requires --s >= 4 and multiple of 4 (got %u)\n", cfg.s);
        return 2;
    }
    const uint32_t L_period = r4_period_for_w(cfg.w);
    if (L_period == 0u) {
        std::fprintf(stderr, "[ERROR] r4 unsupported --w %u (expected 64|128|1024|4096|8192|16384)\n", cfg.w);
        return 2;
    }

    serval_v2_options_t enc_opts{};
    if (serval_stream_v2_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_R4) != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] r4 config_default failed\n");
        return 1;
    }
    enc_opts.w = cfg.w;
    enc_opts.packet_bytes = cfg.s;
    enc_opts.isa = cfg.isa;
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.session_epoch = 1u;
    make_code_seed(enc_opts.code_seed, cfg.seed ^ UINT64_C(0x2222));

    if (std::strcmp(cfg.law_name, "default") == 0) {
        enc_opts.coding_law = SERVAL_V2_LAW_DEFAULT;
        enc_opts.flags = 0u;
    } else if (std::strcmp(cfg.law_name, "r4_d5") == 0) {
        enc_opts.coding_law = SERVAL_V2_LAW_R4_D5;
        enc_opts.flags = 0u;
    } else if (std::strcmp(cfg.law_name, "lazy_full_scan") == 0) {
        enc_opts.coding_law = SERVAL_V2_LAW_DEFAULT;
        enc_opts.flags = SERVAL_V2_FLAG_LAZY_FULL_SCAN;
    } else {
        std::fprintf(stderr, "[ERROR] Unknown --law '%s' (expected default|r4_d5|lazy_full_scan)\n",
                     cfg.law_name);
        return 2;
    }

    size_t enc_ws_bytes = 0u;
    serval_status_t st = serval_stream_v2_encoder_workspace_bytes(&enc_opts, &enc_ws_bytes);
    if (st != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] r4 encoder_workspace_bytes failed: %d (%s)\n",
                     st, serval_status_string(st));
        return 1;
    }

    const size_t pkt_bytes = static_cast<size_t>(cfg.s);
    const uint32_t rollovers_req = cfg.smoke ? 2u : cfg.rollovers;
    size_t total_emits_sz = 0u;
    size_t ring_bytes = 0u;
    size_t pkt_src_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(rollovers_req), static_cast<size_t>(L_period), &total_emits_sz) ||
        total_emits_sz > 0xFFFFFFFFULL ||
        !checked_mul_sz(static_cast<size_t>(cfg.w), pkt_bytes, &ring_bytes) ||
        !checked_mul_sz(pkt_bytes, size_t{64u}, &pkt_src_bytes)) {
        std::fprintf(stderr, "[ERROR] r4 size overflow\n");
        return 2;
    }
    const uint32_t total_emits = static_cast<uint32_t>(total_emits_sz);
    const uint32_t cadence = cfg.cadence;
    const size_t add_sample_cap = cfg.smoke ? 1024u : 32768u;
    const uint64_t total_add_calls = static_cast<uint64_t>(total_emits) * static_cast<uint64_t>(cadence);
    uint64_t add_sample_stride = (total_add_calls > add_sample_cap)
        ? ((total_add_calls + add_sample_cap - 1u) / add_sample_cap)
        : UINT64_C(1);
    // [SC0-R2-P1-4] Ensure add_sample_stride is coprime to cadence so all cadence phases are sampled uniformly!
    while (gcd_u64(add_sample_stride, static_cast<uint64_t>(cadence)) > UINT64_C(1)) {
        ++add_sample_stride;
    }

    uint8_t* enc_ws = alloc_aligned_64(enc_ws_bytes);
    uint8_t* ring_copy_dst = alloc_aligned_64(ring_bytes);
    uint8_t* pkt_src = alloc_aligned_64(pkt_src_bytes);
    uint8_t* wire_buf = alloc_aligned_64(pkt_bytes + 64u);
    double* copy_samples = static_cast<double*>(std::calloc(1024u, sizeof(double)));
    double* add_samples = static_cast<double*>(std::calloc(add_sample_cap, sizeof(double)));
    double* emit_samples = static_cast<double*>(std::calloc(total_emits, sizeof(double)));

    if (!enc_ws || !ring_copy_dst || !pkt_src || !wire_buf ||
        !copy_samples || !add_samples || !emit_samples) {
        std::fprintf(stderr, "[ERROR] r4 allocation failed\n");
        free_aligned_64(enc_ws); free_aligned_64(ring_copy_dst);
        free_aligned_64(pkt_src); free_aligned_64(wire_buf);
        std::free(copy_samples); std::free(add_samples); std::free(emit_samples);
        return 1;
    }

    for (size_t i = 0u; i < 64u; ++i) {
        fill_deterministic(pkt_src + i * pkt_bytes, pkt_bytes, cfg.seed + i * 131u);
    }

    int rc = 0;

    // 1. Measure isolated ring-copy memcpy baseline (reported separately, never sign-clamped!)
    for (size_t i = 0u; rc == 0 && i < 1024u; ++i) {
        uint8_t* dst = ring_copy_dst + (i % cfg.w) * pkt_bytes;
        const uint8_t* src = pkt_src + (i & 63u) * pkt_bytes;
        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
        if (!now_ns(&t0)) { rc = 1; break; }
        std::memcpy(dst, src, pkt_bytes);
        do_not_optimize_bytes(dst);
        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
        copy_samples[i] = static_cast<double>(dt);
    }
    const DistStats s_copy = compute_stats(copy_samples, rc == 0 ? 1024u : 0u);

    serval_stream_v2_encoder_t* enc = nullptr;
    size_t n_add_samples = 0u;
    size_t n_emit = 0u;
    uint64_t add_total_cnt = 0u;
    double add_sum_ns = 0.0;
    double emit_sum_ns = 0.0;
    uint64_t seq = 0u;

    if (rc == 0 && serval_stream_v2_encoder_create(&enc_opts, enc_ws, enc_ws_bytes, &enc) != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] r4 encoder_create failed\n");
        rc = 1;
    }

    // 2. Warm steady-state fill of W sources
    for (uint32_t i = 0u; rc == 0 && i < cfg.w; ++i) {
        const uint8_t* src = pkt_src + (seq & 63u) * pkt_bytes;
        if (serval_stream_v2_encoder_add_source(enc, seq, src, pkt_bytes) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[ERROR] r4 warm add_source failed at seq=%llu\n",
                         static_cast<unsigned long long>(seq));
            rc = 1;
            break;
        }
        ++seq;
    }

    // 3. Full requested rollovers_req * L_period emits (ZERO silent capping!)
    for (uint32_t e = 0u; rc == 0 && e < total_emits; ++e) {
        for (uint32_t c_i = 0u; c_i < cadence; ++c_i) {
            const uint8_t* src = pkt_src + (seq & 63u) * pkt_bytes;
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) { rc = 1; break; }
            const serval_status_t ast = serval_stream_v2_encoder_add_source(enc, seq, src, pkt_bytes);
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
            if (ast != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[ERROR] r4 timed add_source failed: %d\n", ast);
                rc = 1;
                break;
            }
            add_sum_ns += static_cast<double>(dt);
            if ((add_total_cnt % add_sample_stride) == 0u && n_add_samples < add_sample_cap) {
                add_samples[n_add_samples++] = static_cast<double>(dt);
            }
            ++add_total_cnt;
            ++seq;
        }
        if (rc != 0) break;
        size_t written = 0u;
        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
        if (!now_ns(&t0)) { rc = 1; break; }
        const serval_status_t est = serval_stream_v2_encoder_emit_repair(enc, e, wire_buf, pkt_bytes, &written);
        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
        if (est != SERVAL_STATUS_OK || written != pkt_bytes) {
            std::fprintf(stderr, "[ERROR] r4 emit_repair failed at e=%u (st=%d written=%zu)\n",
                         e, est, written);
            rc = 1;
            break;
        }
        emit_sum_ns += static_cast<double>(dt);
        emit_samples[n_emit++] = static_cast<double>(dt);
    }

    // 4. Exact-cadence streaming O(S) differential verification vs independent opposite law
    //    (D=3/D=5 vs LAZY_FULL_SCAN, and LAZY_FULL_SCAN vs Delayed-Pair D=3!)
    //    + strictly checked live M2-DEC late receiver-cache correction timing (all 16 OK, 0 DUPLICATE!)
    double late_rx_samples[256];
    size_t n_late_rx = 0u;
    bool diff_verified = false;
    if (rc == 0) {
        serval_v2_options_t ref_opts = enc_opts;
        ref_opts.coding_law = SERVAL_V2_LAW_DEFAULT;
        ref_opts.flags = (enc_opts.flags == static_cast<uint32_t>(SERVAL_V2_FLAG_LAZY_FULL_SCAN))
                             ? 0u
                             : static_cast<uint32_t>(SERVAL_V2_FLAG_LAZY_FULL_SCAN);
        serval_v2_options_t rx_opts = enc_opts;
        rx_opts.coding_law = SERVAL_V2_LAW_DEFAULT;
        rx_opts.flags = 0u;
        rx_opts.role = SERVAL_V2_ROLE_DECODER;
        size_t ref_ws_bytes = 0u, rx_ws_bytes = 0u;
        if (serval_stream_v2_encoder_workspace_bytes(&ref_opts, &ref_ws_bytes) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_workspace_bytes(&rx_opts, &rx_ws_bytes) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[ERROR] r4 verify workspace_bytes failed\n");
            rc = 1;
        } else {
            uint8_t* ref_ws = alloc_aligned_64(ref_ws_bytes);
            uint8_t* rx_ws = alloc_aligned_64(rx_ws_bytes);
            uint8_t* ref_wire = alloc_aligned_64(pkt_bytes + 64u);
            uint8_t* pop_tmp = alloc_aligned_64(pkt_bytes + 64u);
            uint8_t* tmp_pkt = alloc_aligned_64(pkt_bytes + 64u);
            uint8_t* expect_pkt = alloc_aligned_64(pkt_bytes + 64u);
            uint8_t* rx_popped = static_cast<uint8_t*>(std::calloc(cfg.w, 1u));
            serval_stream_v2_encoder_t* ref_enc = nullptr;
            serval_stream_v2_decoder_t* rx_dec = nullptr;
            if (!ref_ws || !rx_ws || !ref_wire || !pop_tmp || !tmp_pkt || !expect_pkt || !rx_popped ||
                serval_stream_v2_encoder_create(&ref_opts, ref_ws, ref_ws_bytes, &ref_enc) != SERVAL_STATUS_OK ||
                serval_stream_v2_decoder_create(&rx_opts, rx_ws, rx_ws_bytes, &rx_dec) != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[ERROR] r4 verify alloc/create failed\n");
                rc = 1;
            } else {
                if (serval_stream_v2_encoder_reset(enc, 99u) != SERVAL_STATUS_OK ||
                    serval_stream_v2_encoder_reset(ref_enc, 99u) != SERVAL_STATUS_OK ||
                    serval_stream_v2_decoder_reset(rx_dec, 99u) != SERVAL_STATUS_OK) {
                    std::fprintf(stderr, "[ERROR] r4 verify reset failed\n");
                    rc = 1;
                }

                auto drain_rx = [&](uint32_t* out_cnt) -> bool {
                    uint32_t cnt = 0u;
                    for (uint32_t iter = 0u; iter <= cfg.w; ++iter) {
                        uint64_t oseq = 0u;
                        size_t ob = 0u;
                        const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(
                            rx_dec, &oseq, pop_tmp, pkt_bytes, &ob);
                        if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) {
                            if (out_cnt != nullptr) *out_cnt = cnt;
                            return true;
                        }
                        if (pst != SERVAL_STATUS_OK) {
                            std::fprintf(stderr, "[ERROR] r4 rx pop_recovered failed: %d\n", pst);
                            return false;
                        }
                        if (oseq >= cfg.w || ob != pkt_bytes) {
                            std::fprintf(stderr, "[ERROR] r4 rx pop invalid seq=%llu bytes=%zu\n",
                                         static_cast<unsigned long long>(oseq), ob);
                            return false;
                        }
                        if (rx_popped[oseq] != 0u) {
                            std::fprintf(stderr, "[ERROR] r4 rx duplicate pop seq=%llu\n",
                                         static_cast<unsigned long long>(oseq));
                            return false;
                        }
                        rx_popped[oseq] = 1u;
                        if (cfg.verify) {
                            fill_seq_unique_packet(expect_pkt, pkt_bytes, cfg.seed, oseq);
                            if (std::memcmp(pop_tmp, expect_pkt, pkt_bytes) != 0) {
                                std::fprintf(stderr, "[ERROR] r4 rx recovered memcmp mismatch seq=%llu\n",
                                             static_cast<unsigned long long>(oseq));
                                return false;
                            }
                        }
                        ++cnt;
                    }
                    std::fprintf(stderr, "[ERROR] r4 drain_rx exceeded cfg.w pop bound\n");
                    return false;
                };

                auto rx_add_source_ok = [&](uint32_t s_idx, const uint8_t* p, uint64_t* out_dt) -> bool {
                    uint64_t acc_dt = 0u;
                    serval_status_t st_rx = SERVAL_STATUS_NEED_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u; ++tries) {
                        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                        if (!now_ns(&t0)) return false;
                        st_rx = serval_stream_v2_decoder_add_source(rx_dec, s_idx, p, pkt_bytes);
                        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) return false;
                        acc_dt += dt;
                        if (st_rx != SERVAL_STATUS_NEED_DRAIN) break;
                        uint32_t drained = 0u;
                        if (!drain_rx(&drained) || drained == 0u) return false;
                    }
                    // Strictly require OK (never count DUPLICATE_PACKET in late_rx_samples!)
                    if (st_rx != SERVAL_STATUS_OK) {
                        std::fprintf(stderr, "[ERROR] r4 rx add_source(%u) failed: %d (%s)\n",
                                     s_idx, st_rx, serval_status_string(st_rx));
                        return false;
                    }
                    if (out_dt != nullptr) *out_dt = acc_dt;
                    return drain_rx(nullptr);
                };

                auto rx_add_repair_checked = [&](uint64_t rord, uint64_t nseq, const uint8_t* buf, size_t len) -> bool {
                    serval_status_t rst = SERVAL_STATUS_NEED_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u; ++tries) {
                        rst = serval_stream_v2_decoder_add_repair(rx_dec, rord, nseq, buf, len);
                        if (rst != SERVAL_STATUS_NEED_DRAIN) break;
                        uint32_t drained = 0u;
                        if (!drain_rx(&drained) || drained == 0u) return false;
                    }
                    if (rst != SERVAL_STATUS_OK && rst != SERVAL_STATUS_DEPENDENT_REPAIR) {
                        std::fprintf(stderr, "[ERROR] r4 rx add_repair(%llu) failed: %d (%s)\n",
                                     static_cast<unsigned long long>(rord), rst, serval_status_string(rst));
                        return false;
                    }
                    return drain_rx(nullptr);
                };

                // Hold back 18 recent sources (strictly inside [0..W) since W >= 64 > 54) and seed
                // 2 repairs so feeding the first 16 held-back sources returns strictly OK on all 16
                // and solves & pops the final 2 held-back sources bit-exact!
                const uint32_t late_start = cfg.w - 54u;
                const uint32_t late_end = cfg.w;
                uint32_t held_seqs[18];
                uint32_t held_cnt = 0u;

                for (uint32_t i = 0u; rc == 0 && i < cfg.w; ++i) {
                    fill_seq_unique_packet(tmp_pkt, pkt_bytes, cfg.seed, i);
                    if (serval_stream_v2_encoder_add_source(enc, i, tmp_pkt, pkt_bytes) != SERVAL_STATUS_OK ||
                        (cfg.verify && serval_stream_v2_encoder_add_source(ref_enc, i, tmp_pkt, pkt_bytes) != SERVAL_STATUS_OK)) {
                        std::fprintf(stderr, "[ERROR] r4 verify initial add_source(%u) failed\n", i);
                        rc = 1;
                        break;
                    }
                    const bool hold_late = (i >= late_start && i < late_end && ((i - late_start) % 3u) == 1u);
                    if (hold_late && held_cnt < 18u) {
                        held_seqs[held_cnt++] = i;
                    } else {
                        if (!rx_add_source_ok(i, tmp_pkt, nullptr)) { rc = 1; break; }
                    }
                }

                // Seed 2 repairs at seq = W - 1 referencing all 18 held-back sources
                uint64_t ver_rord = 0u;
                for (uint32_t k = 0u; rc == 0 && k < 2u; ++k) {
                    size_t w1 = 0u, w2 = 0u;
                    if (serval_stream_v2_encoder_emit_repair(enc, ver_rord, wire_buf, pkt_bytes, &w1) != SERVAL_STATUS_OK ||
                        w1 != pkt_bytes) {
                        rc = 1;
                        break;
                    }
                    if (cfg.verify) {
                        if (serval_stream_v2_encoder_emit_repair(ref_enc, ver_rord, ref_wire, pkt_bytes, &w2) != SERVAL_STATUS_OK ||
                            w2 != pkt_bytes || std::memcmp(wire_buf, ref_wire, pkt_bytes) != 0) {
                            std::fprintf(stderr, "[ERROR] r4 bit-exact check failed on seed repair %u\n", k);
                            rc = 1;
                            break;
                        }
                    }
                    if (!rx_add_repair_checked(ver_rord, cfg.w - 1u, wire_buf, w1)) {
                        rc = 1;
                        break;
                    }
                    ++ver_rord;
                }

                // Feed first 16 of 18 held-back sources (all 16 return strict OK; final 2 recover via repairs!)
                for (uint32_t h = 0u; rc == 0 && h < 16u && h < held_cnt; ++h) {
                    const uint32_t s_idx = held_seqs[h];
                    fill_seq_unique_packet(tmp_pkt, pkt_bytes, cfg.seed, s_idx);
                    uint64_t dt = 0u;
                    if (!rx_add_source_ok(s_idx, tmp_pkt, &dt)) { rc = 1; break; }
                    late_rx_samples[n_late_rx++] = static_cast<double>(dt);
                }

                // Exact-cadence streaming O(S) differential verification across > 1 full L_period rotation
                if (rc == 0 && cfg.verify) {
                    const uint32_t ver_emits = L_period + 5u;
                    uint64_t vseq = cfg.w;
                    for (uint32_t r = 0u; rc == 0 && r < ver_emits; ++r) {
                        for (uint32_t c_i = 0u; c_i < cadence; ++c_i) {
                            fill_seq_unique_packet(tmp_pkt, pkt_bytes, cfg.seed, vseq);
                            if (serval_stream_v2_encoder_add_source(enc, vseq, tmp_pkt, pkt_bytes) != SERVAL_STATUS_OK ||
                                serval_stream_v2_encoder_add_source(ref_enc, vseq, tmp_pkt, pkt_bytes) != SERVAL_STATUS_OK) {
                                std::fprintf(stderr, "[ERROR] r4 cadence verify add_source(%llu) failed\n",
                                             static_cast<unsigned long long>(vseq));
                                rc = 1;
                                break;
                            }
                            ++vseq;
                        }
                        if (rc != 0) break;
                        size_t w1 = 0u, w2 = 0u;
                        if (serval_stream_v2_encoder_emit_repair(enc, ver_rord, wire_buf, pkt_bytes, &w1) != SERVAL_STATUS_OK ||
                            serval_stream_v2_encoder_emit_repair(ref_enc, ver_rord, ref_wire, pkt_bytes, &w2) != SERVAL_STATUS_OK ||
                            w1 != pkt_bytes || w2 != pkt_bytes ||
                            std::memcmp(wire_buf, ref_wire, pkt_bytes) != 0) {
                            std::fprintf(stderr, "[ERROR] r4 cadence bit-exact check failed at r=%u\n", r);
                            rc = 1;
                            break;
                        }
                        ++ver_rord;
                    }
                    if (rc == 0) {
                        diff_verified = true;
                    }
                }

                if (rc == 0 && n_late_rx != 16u) {
                    std::fprintf(stderr, "[ERROR] r4 expected n_late_rx==16, got %zu\n", n_late_rx);
                    rc = 1;
                }
            }
            if (ref_enc != nullptr) serval_stream_v2_encoder_destroy(ref_enc);
            if (rx_dec != nullptr) serval_stream_v2_decoder_destroy(rx_dec);
            free_aligned_64(ref_ws);
            free_aligned_64(rx_ws);
            free_aligned_64(ref_wire);
            free_aligned_64(pop_tmp);
            free_aligned_64(tmp_pkt);
            free_aligned_64(expect_pkt);
            std::free(rx_popped);
        }
    }

    if (enc != nullptr) serval_stream_v2_encoder_destroy(enc);

    if (rc == 0) {
        const DistStats s_add = compute_stats(add_samples, n_add_samples);
        const DistStats s_emit = compute_stats(emit_samples, n_emit);
        const DistStats s_late = compute_stats(late_rx_samples, n_late_rx);
        const double add_mean_ns = (add_total_cnt > 0u) ? (add_sum_ns / static_cast<double>(add_total_cnt)) : 0.0;
        const double emit_mean_ns = (n_emit > 0u) ? (emit_sum_ns / static_cast<double>(n_emit)) : 0.0;
        const double combined_ns = add_mean_ns + (emit_mean_ns / static_cast<double>(cadence));
        const double add_minus_copy_p50_ns = s_add.p50 - s_copy.p50;
        const uint32_t rollovers_done = static_cast<uint32_t>(n_emit / L_period);
        const uint32_t verified_flag = (cfg.verify && diff_verified) ? 1u : 0u;

        std::printf(
            "bench_serval_v2 suite=r4 isa=%s law=%s W=%u S=%u cadence=%u "
            "rollovers_req=%u rollovers_done=%u enc_ws=%zu emits=%zu add_total=%llu late_rx_n=%zu "
            "add_p50_ns=%.1f add_p99_ns=%.1f add_mean_ns=%.2f "
            "copy_p50_ns=%.1f copy_mean_ns=%.2f add_minus_copy_p50_ns=%.1f "
            "emit_p50_ns=%.1f emit_p90_ns=%.1f emit_p99_ns=%.1f emit_max_ns=%.1f emit_mean_ns=%.2f "
            "combined_ns=%.2f late_rx_p50_ns=%.1f late_rx_p99_ns=%.1f verified=%u\n",
            cfg.isa_name, cfg.law_name, cfg.w, cfg.s, cadence,
            rollovers_req, rollovers_done, enc_ws_bytes, n_emit,
            static_cast<unsigned long long>(add_total_cnt), n_late_rx,
            s_add.p50, s_add.p99, add_mean_ns,
            s_copy.p50, s_copy.mean, add_minus_copy_p50_ns,
            s_emit.p50, s_emit.p90, s_emit.p99, s_emit.max_val, emit_mean_ns,
            combined_ns, s_late.p50, s_late.p99, verified_flag);
    }

    free_aligned_64(enc_ws);
    free_aligned_64(ring_copy_dst);
    free_aligned_64(pkt_src);
    free_aligned_64(wire_buf);
    std::free(copy_samples);
    std::free(add_samples);
    std::free(emit_samples);
    return rc;
}

// ============================================================================
// Sweep 3: 67 B T32 / T64 Variable-Length Framing (W=64, 0..64 B mix)
// ============================================================================

static int run_sweep_tiny(const CliConfig& cfg, serval_wire_profile_t profile, const char* suite_name) {
    const bool is_t64 = (profile == SERVAL_WIRE_V2_STREAM_T64);
    const uint32_t max_burst = is_t64 ? 4u : 3u;
    const uint32_t tiny_w = cfg.w_set ? cfg.w : 64u;
    const uint32_t tiny_s = cfg.s_set ? cfg.s : 64u;
    if (is_t64) {
        if (tiny_w != 64u) {
            std::fprintf(stderr, "[ERROR] %s requires --w 64 (got %u)\n", suite_name, tiny_w);
            return 2;
        }
    } else if (tiny_w != 64u && tiny_w != 128u) {
        std::fprintf(stderr, "[ERROR] %s requires --w 64 or 128 (got %u)\n", suite_name, tiny_w);
        return 2;
    }
    if (tiny_s != 64u) {
        std::fprintf(stderr, "[ERROR] %s requires --s 64 (got %u)\n", suite_name, tiny_s);
        return 2;
    }
    if (cfg.burst < 1u || cfg.burst > max_burst) {
        std::fprintf(stderr, "[ERROR] %s requires --burst in 1..%u (got %u)\n",
                     suite_name, max_burst, cfg.burst);
        return 2;
    }

    serval_v2_options_t enc_opts{};
    serval_v2_options_t dec_opts{};
    const serval_status_t cdef_st = serval_stream_v2_config_default(&enc_opts, profile);
    if (cdef_st == SERVAL_STATUS_UNSUPPORTED) {
        std::fprintf(stderr, "[UNSUPPORTED] suite=%s requires -DSERVAL_ENABLE_EXPERIMENTAL_V2=ON\n",
                     suite_name);
        return 3;
    }
    if (cdef_st != SERVAL_STATUS_OK ||
        serval_stream_v2_config_default(&dec_opts, profile) != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] %s config_default failed: %d\n", suite_name, cdef_st);
        return 1;
    }
    enc_opts.w = tiny_w;
    enc_opts.packet_bytes = 64u;
    enc_opts.isa = cfg.isa;
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.session_epoch = 1u;
    make_code_seed(enc_opts.code_seed, cfg.seed ^ (is_t64 ? UINT64_C(0x3644) : UINT64_C(0x3333)));

    dec_opts = enc_opts;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;
    if (cfg.m2_lazy_horizon) {
        dec_opts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;
    }

    size_t enc_ws_bytes = 0u, dec_ws_bytes = 0u;
    const serval_status_t ews_st = serval_stream_v2_encoder_workspace_bytes(&enc_opts, &enc_ws_bytes);
    const serval_status_t dws_st = serval_stream_v2_decoder_workspace_bytes(&dec_opts, &dec_ws_bytes);
    if (ews_st == SERVAL_STATUS_UNSUPPORTED || dws_st == SERVAL_STATUS_UNSUPPORTED) {
        std::fprintf(stderr, "[UNSUPPORTED] suite=%s requires -DSERVAL_ENABLE_EXPERIMENTAL_V2=ON\n",
                     suite_name);
        return 3;
    }
    if (ews_st != SERVAL_STATUS_OK || dws_st != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] %s workspace_bytes failed: enc=%d dec=%d\n",
                     suite_name, ews_st, dws_st);
        return 1;
    }

    const uint32_t burst = cfg.burst;
    const uint32_t epochs = cfg.smoke ? 2u : cfg.reps;
    const uint32_t srcs_per_epoch = 160u;
    size_t max_add = 0u, max_rep = 0u;
    if (!checked_mul_sz(static_cast<size_t>(epochs), static_cast<size_t>(srcs_per_epoch), &max_add) ||
        !checked_mul_sz(static_cast<size_t>(epochs), size_t{120u}, &max_rep)) {
        std::fprintf(stderr, "[ERROR] t32 size overflow\n");
        return 2;
    }

    uint8_t* enc_ws = alloc_aligned_64(enc_ws_bytes);
    uint8_t* dec_ws = alloc_aligned_64(dec_ws_bytes);
    uint8_t* src_pool = alloc_aligned_64(static_cast<size_t>(srcs_per_epoch) * 64u);
    uint32_t* src_lens = static_cast<uint32_t*>(std::calloc(srcs_per_epoch, sizeof(uint32_t)));
    double* add_ns = static_cast<double*>(std::calloc(max_add, sizeof(double)));
    double* emit_ns = static_cast<double*>(std::calloc(max_rep, sizeof(double)));
    double* dec_rep_ns = static_cast<double*>(std::calloc(max_rep, sizeof(double)));
    double* pop_ns = static_cast<double*>(std::calloc(max_rep, sizeof(double)));

    if (!enc_ws || !dec_ws || !src_pool || !src_lens || !add_ns || !emit_ns || !dec_rep_ns || !pop_ns) {
        std::fprintf(stderr, "[ERROR] t32 allocation failed\n");
        free_aligned_64(enc_ws); free_aligned_64(dec_ws); free_aligned_64(src_pool);
        std::free(src_lens); std::free(add_ns); std::free(emit_ns);
        std::free(dec_rep_ns); std::free(pop_ns);
        return 1;
    }

    // Rotate 5-length mix phase by cycle index so ALL 5 lengths {0,17,32,63,64}
    // are dropped & verified for EVERY burst in {1, 2, 3}!
    static const uint32_t kLenMix[5] = {0u, 17u, 32u, 63u, 64u};
    const uint32_t cycle = 10u + burst + 2u;
    for (uint32_t i = 0u; i < srcs_per_epoch; ++i) {
        const uint32_t cyc_idx = i / cycle;
        const uint32_t cyc_off = i % cycle;
        src_lens[i] = kLenMix[(cyc_off + cyc_idx) % 5u];
        fill_deterministic(src_pool + static_cast<size_t>(i) * 64u, 64u,
                           cfg.seed + static_cast<uint64_t>(i) * UINT64_C(0x9E3779B97F4A7C15));
    }

    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    int rc = 0;
    size_t n_add = 0u, n_emit = 0u, n_dec_rep = 0u, n_pop = 0u;
    uint64_t t32_wire_bytes_emitted = 0u;
    uint32_t dropped_len_mask = 0u;

    if (serval_stream_v2_encoder_create(&enc_opts, enc_ws, enc_ws_bytes, &enc) != SERVAL_STATUS_OK ||
        serval_stream_v2_decoder_create(&dec_opts, dec_ws, dec_ws_bytes, &dec) != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] t32 create failed\n");
        rc = 1;
    }

    uint8_t wire67[128];
    uint8_t out64[64];

    for (uint32_t ep = 0u; rc == 0 && ep < epochs; ++ep) {
        if (serval_stream_v2_encoder_reset(enc, static_cast<uint64_t>(ep) + 1u) != SERVAL_STATUS_OK ||
            serval_stream_v2_decoder_reset(dec, static_cast<uint64_t>(ep) + 1u) != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[ERROR] t32 reset failed on ep=%u\n", ep);
            rc = 1;
            break;
        }
        uint64_t rord = 0u;
        uint32_t seq = 0u;

        // Bounded drain-and-retry helper for T32 decoder source ingestion (P2-1)
        auto dec_add_source_checked = [&](uint32_t s_idx, const uint8_t* p, size_t l) -> bool {
            serval_status_t st2 = SERVAL_STATUS_NEED_DRAIN;
            for (uint32_t tries = 0u; tries < 16u; ++tries) {
                st2 = serval_stream_v2_decoder_add_source(dec, s_idx, p, l);
                if (st2 != SERVAL_STATUS_NEED_DRAIN) break;
                uint64_t oseq = 0u;
                size_t olen = 0u;
                uint32_t drained = 0u;
                while (serval_stream_v2_decoder_pop_recovered(dec, &oseq, out64, sizeof(out64), &olen) == SERVAL_STATUS_OK) {
                    ++drained;
                }
                if (drained == 0u) return false;
            }
            return st2 == SERVAL_STATUS_OK;
        };

        while (seq + cycle <= srcs_per_epoch && rord + burst <= 120u) {
            for (uint32_t j = 0u; j < 10u; ++j) {
                const uint8_t* p = src_pool + static_cast<size_t>(seq) * 64u;
                const size_t l = src_lens[seq];
                uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                if (!now_ns(&t0)) { rc = 1; break; }
                const serval_status_t st1 = serval_stream_v2_encoder_add_source(enc, seq, p, l);
                if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
                if (st1 != SERVAL_STATUS_OK) {
                    std::fprintf(stderr, "[ERROR] t32 enc add_source(%u) failed: %d\n", seq, st1);
                    rc = 1;
                    break;
                }
                if (!dec_add_source_checked(seq, p, l)) {
                    std::fprintf(stderr, "[ERROR] t32 dec add_source(%u) failed\n", seq);
                    rc = 1;
                    break;
                }
                if (n_add < max_add) add_ns[n_add++] = static_cast<double>(dt);
                ++seq;
            }
            if (rc != 0) break;

            // Drop `burst` sources (feed encoder only)
            const uint32_t drop_start = seq;
            for (uint32_t j = 0u; j < burst; ++j) {
                const uint8_t* p = src_pool + static_cast<size_t>(seq) * 64u;
                const size_t l = src_lens[seq];
                for (uint32_t m = 0u; m < 5u; ++m) {
                    if (l == kLenMix[m]) dropped_len_mask |= (1u << m);
                }
                if (serval_stream_v2_encoder_add_source(enc, seq, p, l) != SERVAL_STATUS_OK) {
                    std::fprintf(stderr, "[ERROR] t32 enc dropped add_source(%u) failed\n", seq);
                    rc = 1;
                    break;
                }
                ++seq;
            }
            if (rc != 0) break;

            // Deliver 2 following sources
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint8_t* p = src_pool + static_cast<size_t>(seq) * 64u;
                const size_t l = src_lens[seq];
                if (serval_stream_v2_encoder_add_source(enc, seq, p, l) != SERVAL_STATUS_OK ||
                    !dec_add_source_checked(seq, p, l)) {
                    std::fprintf(stderr, "[ERROR] t32 post-drop add_source(%u) failed\n", seq);
                    rc = 1;
                    break;
                }
                ++seq;
            }
            if (rc != 0) break;

            // Emit `burst` 67-byte repairs and recover EVERY distinct packet in [drop_start, drop_start+burst)
            uint32_t rec_mask = 0u;
            const uint32_t expected_mask = (1u << burst) - 1u;

            auto drain_t32 = [&](uint32_t* out_drained) -> bool {
                uint32_t cnt = 0u;
                while (true) {
                    uint64_t out_seq = 0u;
                    size_t out_len = 0u;
                    uint64_t t4 = 0u, t5 = 0u, dt_pop = 0u;
                    if (!now_ns(&t4)) return false;
                    const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(
                        dec, &out_seq, out64, sizeof(out64), &out_len);
                    if (!now_ns(&t5) || !checked_elapsed_ns(t4, t5, &dt_pop)) return false;
                    if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) {
                        if (out_drained != nullptr) *out_drained = cnt;
                        return true;
                    }
                    if (pst != SERVAL_STATUS_OK) {
                        std::fprintf(stderr, "[ERROR] t32 pop_recovered failed: %d\n", pst);
                        return false;
                    }
                    if (n_pop < max_rep) pop_ns[n_pop++] = static_cast<double>(dt_pop);
                    if (out_seq < drop_start || out_seq >= drop_start + burst) {
                        std::fprintf(stderr, "[ERROR] t32 unexpected pop seq=%llu (expected [%u, %u))\n",
                                     static_cast<unsigned long long>(out_seq), drop_start, drop_start + burst);
                        return false;
                    }
                    const uint32_t bit = 1u << static_cast<uint32_t>(out_seq - drop_start);
                    if ((rec_mask & bit) != 0u) {
                        std::fprintf(stderr, "[ERROR] t32 duplicate pop seq=%llu\n",
                                     static_cast<unsigned long long>(out_seq));
                        return false;
                    }
                    if (cfg.verify) {
                        if (out_len != src_lens[out_seq] ||
                            (out_len > 0u &&
                             std::memcmp(out64, src_pool + static_cast<size_t>(out_seq) * 64u, out_len) != 0)) {
                            std::fprintf(stderr, "[ERROR] t32 variable-length verification failed on seq=%llu\n",
                                         static_cast<unsigned long long>(out_seq));
                            return false;
                        }
                    }
                    rec_mask |= bit;
                    ++cnt;
                }
            };

            for (uint32_t j = 0u; j < burst; ++j) {
                size_t written = 0u;
                uint64_t t0 = 0u, t1 = 0u, dt_emit = 0u;
                if (!now_ns(&t0)) { rc = 1; break; }
                const serval_status_t est = serval_stream_v2_encoder_emit_repair(
                    enc, rord, wire67, sizeof(wire67), &written);
                if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt_emit)) { rc = 1; break; }
                if (est != SERVAL_STATUS_OK || written != 67u) {
                    std::fprintf(stderr, "[ERROR] t32 emit_repair failed (st=%d, written=%zu)\n", est, written);
                    rc = 1;
                    break;
                }
                t32_wire_bytes_emitted += static_cast<uint64_t>(written);
                if (n_emit < max_rep) emit_ns[n_emit++] = static_cast<double>(dt_emit);

                uint64_t dec_rep_dt = 0u;
                serval_status_t dst = SERVAL_STATUS_NEED_DRAIN;
                for (uint32_t tries = 0u; tries < 16u; ++tries) {
                    uint64_t t2 = 0u, t3 = 0u, dt_r = 0u;
                    if (!now_ns(&t2)) { rc = 1; break; }
                    dst = serval_stream_v2_decoder_add_repair(dec, rord, seq - 1u, wire67, written);
                    if (!now_ns(&t3) || !checked_elapsed_ns(t2, t3, &dt_r)) { rc = 1; break; }
                    dec_rep_dt += dt_r;
                    if (dst != SERVAL_STATUS_NEED_DRAIN) break;
                    uint32_t drained = 0u;
                    if (!drain_t32(&drained) || drained == 0u) {
                        std::fprintf(stderr, "[ERROR] t32 NEED_DRAIN with 0 drained\n");
                        rc = 1;
                        break;
                    }
                }
                if (rc != 0) break;
                if (dst != SERVAL_STATUS_OK) {
                    std::fprintf(stderr, "[ERROR] t32 add_repair failed: %d (%s)\n",
                                 dst, serval_status_string(dst));
                    rc = 1;
                    break;
                }
                if (n_dec_rep < max_rep) dec_rep_ns[n_dec_rep++] = static_cast<double>(dec_rep_dt);
                if (!drain_t32(nullptr)) { rc = 1; break; }
                ++rord;
            }
            if (rc == 0 && rec_mask != expected_mask) {
                std::fprintf(stderr, "[ERROR] t32 incomplete burst recovery: mask=0x%x expected=0x%x\n",
                             rec_mask, expected_mask);
                rc = 1;
            }
            if (rc != 0) break;
        }
    }

    if (enc != nullptr) serval_stream_v2_encoder_destroy(enc);
    if (dec != nullptr) serval_stream_v2_decoder_destroy(dec);

    if (rc == 0 && dropped_len_mask != 0x1Fu) {
        std::fprintf(stderr, "[ERROR] t32 did not exercise all 5 variable payload lengths (mask=0x%x)\n",
                     dropped_len_mask);
        rc = 1;
    }

    if (rc == 0) {
        const DistStats s_add = compute_stats(add_ns, n_add);
        const DistStats s_emit = compute_stats(emit_ns, n_emit);
        const DistStats s_dec = compute_stats(dec_rep_ns, n_dec_rep);
        const DistStats s_pop = compute_stats(pop_ns, n_pop);
        const uint32_t verified_flag = cfg.verify ? 1u : 0u;

        std::printf(
            "bench_serval_v2 suite=%s isa=%s W=%u S=64 burst=%u "
            "enc_ws=%zu dec_ws=%zu emits=%zu %s_wire_bytes_emitted=%llu len_mix_mask=0x%x "
            "add_p50_ns=%.1f add_p99_ns=%.1f "
            "emit_p10_ns=%.1f emit_p50_ns=%.1f emit_p90_ns=%.1f emit_p99_ns=%.1f emit_max_ns=%.1f "
            "dec_rep_p50_ns=%.1f dec_rep_p99_ns=%.1f pop_p50_ns=%.1f verified=%u\n",
            suite_name, cfg.isa_name, enc_opts.w, burst, enc_ws_bytes, dec_ws_bytes, n_emit,
            suite_name, static_cast<unsigned long long>(t32_wire_bytes_emitted), dropped_len_mask,
            s_add.p50, s_add.p99,
            s_emit.p10, s_emit.p50, s_emit.p90, s_emit.p99, s_emit.max_val,
            s_dec.p50, s_dec.p99, s_pop.p50, verified_flag);
    }

    free_aligned_64(enc_ws);
    free_aligned_64(dec_ws);
    free_aligned_64(src_pool);
    std::free(src_lens);
    std::free(add_ns);
    std::free(emit_ns);
    std::free(dec_rep_ns);
    std::free(pop_ns);
    return rc;
}

// ============================================================================
// Sweep 4+: Block Fountain (PC, P32, S-5 Experimental 101/102/103)
// ============================================================================

static int run_sweep_block_fountain(const CliConfig& cfg,
                                    serval_wire_profile_t profile,
                                    const char* suite_name,
                                    bool have_tsc_ghz,
                                    double tsc_ghz) {
    serval_v2_options_t opts{};
    const serval_status_t cdef_st = serval_fountain_v2_config_default(&opts, profile);
    if (cdef_st == SERVAL_STATUS_UNSUPPORTED) {
        std::fprintf(stderr, "[UNSUPPORTED] suite=%s requires -DSERVAL_ENABLE_EXPERIMENTAL_V2=ON\n",
                     suite_name);
        return 3;
    }
    if (cdef_st != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] %s config_default failed: %d (%s)\n",
                     suite_name, cdef_st, serval_status_string(cdef_st));
        return 1;
    }
    opts.k = cfg.k;
    opts.packet_bytes = cfg.s;
    opts.stripe_group_count = cfg.g;
    opts.u_cap = 0u;  // canonical auto per K
    opts.isa = cfg.isa;
    opts.flags = SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
    opts.session_epoch = 1u;
    const uint64_t seed_mix = (profile == SERVAL_WIRE_V2_BLOCK_PC)
        ? (cfg.seed ^ UINT64_C(0x4444))
        : (cfg.seed ^ UINT64_C(0x4444) ^ (static_cast<uint64_t>(profile) << 40));
    make_code_seed(opts.code_seed, seed_mix);

    size_t ws_bytes = 0u;
    serval_status_t st = serval_fountain_v2_workspace_bytes(&opts, &ws_bytes);
    if (st != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "[ERROR] %s workspace_bytes(K=%u,S=%u,g=%u) failed: %d (%s)\n",
                     suite_name, cfg.k, cfg.s, cfg.g, st, serval_status_string(st));
        return 1;
    }

    const uint32_t K = cfg.k;
    size_t row_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(cfg.s), static_cast<size_t>(cfg.g), &row_bytes) ||
        row_bytes > SIZE_MAX - size_t{64u}) {
        std::fprintf(stderr, "[ERROR] pc row_bytes overflow\n");
        return 2;
    }
    const size_t slot_stride = align_up_64(row_bytes);
    const uint32_t ovh = cfg.overhead;
    const uint32_t pkt_count = K + ovh;

    const uint32_t lost_cnt = (cfg.loss_pct >= 100u) ? K :
                              static_cast<uint32_t>((static_cast<uint64_t>(K) * cfg.loss_pct + 50u) / 100u);
    const uint32_t surv_cnt = K - lost_cnt;
    const uint32_t rep_cnt = lost_cnt + ovh;
    const uint32_t enc_rep_cnt = (rep_cnt > 0u) ? rep_cnt : 1u;

    const uint32_t reps = cfg.smoke ? 2u : cfg.reps;
    const uint32_t warmup = cfg.smoke ? 1u : cfg.warmup;

    size_t src_slab_bytes = 0u, rep_slab_bytes = 0u, slots_padded_bytes = 0u, slots_logical_bytes = 0u;
    size_t logical_ram_bytes = 0u, padded_ram_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(K), slot_stride, &src_slab_bytes) ||
        !checked_mul_sz(static_cast<size_t>(enc_rep_cnt), slot_stride, &rep_slab_bytes) ||
        !checked_mul_sz(static_cast<size_t>(K) + size_t{2u}, slot_stride, &slots_padded_bytes) ||
        !checked_mul_sz(static_cast<size_t>(K) + size_t{2u}, row_bytes, &slots_logical_bytes) ||
        !checked_add_sz(ws_bytes, slots_logical_bytes, &logical_ram_bytes) ||
        !checked_add_sz(ws_bytes, slots_padded_bytes, &padded_ram_bytes)) {
        std::fprintf(stderr, "[ERROR] pc slab/ram size overflow\n");
        return 2;
    }

    uint8_t* ws = alloc_aligned_64(ws_bytes);
    uint8_t* src_slab = alloc_aligned_64(src_slab_bytes);
    uint8_t* rep_slab = alloc_aligned_64(rep_slab_bytes);
    uint8_t* pristine_slots = alloc_aligned_64(slots_padded_bytes);
    uint8_t* work_slots = alloc_aligned_64(slots_padded_bytes);

    const uint8_t** src_ptrs = static_cast<const uint8_t**>(std::calloc(K, sizeof(uint8_t*)));
    uint8_t** rep_ptrs = static_cast<uint8_t**>(std::calloc(enc_rep_cnt, sizeof(uint8_t*)));
    uint32_t* rep_ids = static_cast<uint32_t*>(std::calloc(enc_rep_cnt, sizeof(uint32_t)));
    uint32_t* pkt_ids = static_cast<uint32_t*>(std::calloc(K + 2u, sizeof(uint32_t)));
    uint8_t** slot_ptrs = static_cast<uint8_t**>(std::calloc(K + 2u, sizeof(uint8_t*)));
    uint8_t** out_ptrs = static_cast<uint8_t**>(std::calloc(K, sizeof(uint8_t*)));
    uint8_t* is_lost = static_cast<uint8_t*>(std::calloc(K, 1u));
    double* enc_us = static_cast<double*>(std::calloc(reps, sizeof(double)));
    double* dec_us = static_cast<double*>(std::calloc(reps, sizeof(double)));
    double* dec_cyc = static_cast<double*>(std::calloc(reps, sizeof(double)));

    if (!ws || !src_slab || !rep_slab || !pristine_slots || !work_slots ||
        !src_ptrs || !rep_ptrs || !rep_ids || !pkt_ids || !slot_ptrs || !out_ptrs ||
        !is_lost || !enc_us || !dec_us || !dec_cyc) {
        std::fprintf(stderr, "[ERROR] pc allocation failed\n");
        free_aligned_64(ws); free_aligned_64(src_slab); free_aligned_64(rep_slab);
        free_aligned_64(pristine_slots); free_aligned_64(work_slots);
        std::free(src_ptrs); std::free(rep_ptrs); std::free(rep_ids);
        std::free(pkt_ids); std::free(slot_ptrs); std::free(out_ptrs);
        std::free(is_lost); std::free(enc_us); std::free(dec_us); std::free(dec_cyc);
        return 1;
    }

    for (uint32_t i = 0u; i < K; ++i) {
        src_ptrs[i] = src_slab + static_cast<size_t>(i) * slot_stride;
        fill_deterministic(src_slab + static_cast<size_t>(i) * slot_stride, row_bytes,
                           cfg.seed + static_cast<uint64_t>(i) * UINT64_C(0x517CC1B727220A95));
    }

    uint32_t* perm = static_cast<uint32_t*>(std::calloc(K, sizeof(uint32_t)));
    if (!perm) {
        free_aligned_64(ws); free_aligned_64(src_slab); free_aligned_64(rep_slab);
        free_aligned_64(pristine_slots); free_aligned_64(work_slots);
        std::free(src_ptrs); std::free(rep_ptrs); std::free(rep_ids);
        std::free(pkt_ids); std::free(slot_ptrs); std::free(out_ptrs);
        std::free(is_lost); std::free(enc_us); std::free(dec_us); std::free(dec_cyc);
        return 1;
    }
    for (uint32_t i = 0u; i < K; ++i) perm[i] = i;
    uint64_t rng = cfg.seed ^ (static_cast<uint64_t>(K) << 16u) ^ cfg.loss_pct;
    for (uint32_t i = 0u; i < lost_cnt; ++i) {
        const uint32_t j = i + static_cast<uint32_t>(splitmix64_next(&rng) % (K - i));
        const uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
        is_lost[perm[i]] = 1u;
    }
    std::free(perm);

    for (uint32_t r = 0u; r < enc_rep_cnt; ++r) {
        rep_ids[r] = K + 19u + r * 3u;
        rep_ptrs[r] = rep_slab + static_cast<size_t>(r) * slot_stride;
    }

    int rc = 0;

    // 1. Single-shot stateless encode benchmark (compile_pc_system + repair emission)
    for (uint32_t w = 0u; rc == 0 && w < warmup; ++w) {
        opts.session_epoch = 1u;
        st = serval_fountain_v2_encode_block(&opts, src_ptrs, rep_ids, rep_ptrs, enc_rep_cnt, ws, ws_bytes);
        if (st != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[ERROR] pc warmup encode failed: %d (%s)\n", st, serval_status_string(st));
            rc = 1;
        }
    }
    for (uint32_t r = 0u; rc == 0 && r < reps; ++r) {
        opts.session_epoch = 1u;
        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
        if (!now_ns(&t0)) { rc = 1; break; }
        st = serval_fountain_v2_encode_block(&opts, src_ptrs, rep_ids, rep_ptrs, enc_rep_cnt, ws, ws_bytes);
        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
        if (st != SERVAL_STATUS_OK) {
            std::fprintf(stderr, "[ERROR] pc encode failed: %d (%s)\n", st, serval_status_string(st));
            rc = 1;
            break;
        }
        enc_us[r] = static_cast<double>(dt) * 1e-3;
    }

    // 2. Build pristine K + 2 borrowed slots + canonical in-place repair/spare aliasing
    size_t n_cyc = 0u;
    if (rc == 0) {
        uint32_t idx = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (!is_lost[i]) {
                pkt_ids[idx] = i;
                std::memcpy(pristine_slots + static_cast<size_t>(idx) * slot_stride,
                            src_ptrs[i], row_bytes);
                ++idx;
            }
        }
        for (uint32_t r = 0u; r < rep_cnt; ++r) {
            pkt_ids[idx] = rep_ids[r];
            std::memcpy(pristine_slots + static_cast<size_t>(idx) * slot_stride,
                        rep_ptrs[r], row_bytes);
            ++idx;
        }
        for (uint32_t m = pkt_count; m < K + 2u; ++m) {
            std::memset(pristine_slots + static_cast<size_t>(m) * slot_stride, 0, row_bytes);
        }

        for (uint32_t m = 0u; m < K + 2u; ++m) {
            slot_ptrs[m] = work_slots + static_cast<size_t>(m) * slot_stride;
        }
        uint32_t surv_cursor = 0u;
        uint32_t nonsys_cursor = surv_cnt;
        for (uint32_t i = 0u; i < K; ++i) {
            if (!is_lost[i]) {
                out_ptrs[i] = slot_ptrs[surv_cursor++];
            } else {
                out_ptrs[i] = slot_ptrs[nonsys_cursor++];
            }
        }

        for (uint32_t w = 0u; w < warmup; ++w) {
            std::memcpy(work_slots, pristine_slots, slots_padded_bytes);
            st = serval_fountain_v2_decode_block(&opts, pkt_ids, slot_ptrs, pkt_count, out_ptrs, ws, ws_bytes);
            if (st != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[ERROR] pc warmup decode failed: %d (%s)\n",
                             st, serval_status_string(st));
                rc = 1;
                break;
            }
        }
        for (uint32_t r = 0u; rc == 0 && r < reps; ++r) {
            std::memcpy(work_slots, pristine_slots, slots_padded_bytes);
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            uint64_t c0 = 0u, c1 = 0u;
            if (!now_ns(&t0)) { rc = 1; break; }
            if (have_tsc_ghz && !read_tsc_start(&c0)) { rc = 1; break; }
            st = serval_fountain_v2_decode_block(&opts, pkt_ids, slot_ptrs, pkt_count, out_ptrs, ws, ws_bytes);
            if (have_tsc_ghz && !read_tsc_end(&c1)) { rc = 1; break; }
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
            if (st != SERVAL_STATUS_OK) {
                std::fprintf(stderr, "[ERROR] pc decode failed on rep %u: %d (%s)\n",
                             r, st, serval_status_string(st));
                rc = 1;
                break;
            }
            dec_us[r] = static_cast<double>(dt) * 1e-3;
            if (have_tsc_ghz) {
                if (c1 <= c0) {
                    std::fprintf(stderr, "[ERROR] pc non-increasing serialized TSC on rep %u\n", r);
                    rc = 1;
                    break;
                }
                dec_cyc[n_cyc++] = static_cast<double>(c1 - c0) / static_cast<double>(K);
            }

            if (cfg.verify) {
                for (uint32_t i = 0u; i < K; ++i) {
                    if (std::memcmp(out_ptrs[i], src_ptrs[i], row_bytes) != 0) {
                        std::fprintf(stderr, "[ERROR] pc decode memcmp mismatch on rep %u src %u\n", r, i);
                        rc = 1;
                        break;
                    }
                }
            }
        }
    }

    if (rc == 0) {
        const DistStats s_enc = compute_stats(enc_us, reps);
        const DistStats s_dec = compute_stats(dec_us, reps);
        const DistStats s_cyc = compute_stats(dec_cyc, n_cyc);
        const double src_bytes = static_cast<double>(K) * static_cast<double>(row_bytes);
        const double enc_gbs = (s_enc.p50 > 0.0) ? ((src_bytes / (s_enc.p50 * 1e-6)) / 1e9) : 0.0;
        const double dec_gbs = (s_dec.p50 > 0.0) ? ((src_bytes / (s_dec.p50 * 1e-6)) / 1e9) : 0.0;
        const double ram_ratio = static_cast<double>(logical_ram_bytes) / src_bytes;
        const uint32_t verified_flag = cfg.verify ? 1u : 0u;

        char cyc_s[32], ghz_s[32];
        fmt_opt_double(cyc_s, sizeof(cyc_s), have_tsc_ghz && s_cyc.count > 0u, "%.2f", s_cyc.p50);
        fmt_opt_double(ghz_s, sizeof(ghz_s), have_tsc_ghz, "%.4f", tsc_ghz);

        std::printf(
            "bench_serval_v2 suite=%s isa=%s K=%u S=%u g=%u loss=%u ovh=%u "
            "lost_cnt=%u enc_rep_cnt=%u ws_bytes=%zu logical_ram_bytes=%zu padded_ram_bytes=%zu ram_ratio=%.5f "
            "enc_p50_us=%.2f enc_p99_us=%.2f enc_gbs=%.4f "
            "dec_p10_us=%.2f dec_p50_us=%.2f dec_p90_us=%.2f dec_p99_us=%.2f "
            "dec_gbs=%.4f dec_cyc_per_pkt=%s tsc_ghz=%s verified=%u\n",
            suite_name, cfg.isa_name, K, cfg.s, cfg.g, cfg.loss_pct, ovh,
            lost_cnt, enc_rep_cnt, ws_bytes, logical_ram_bytes, padded_ram_bytes, ram_ratio,
            s_enc.p50, s_enc.p99, enc_gbs,
            s_dec.p10, s_dec.p50, s_dec.p90, s_dec.p99,
            dec_gbs, cyc_s, ghz_s, verified_flag);
    }

    free_aligned_64(ws);
    free_aligned_64(src_slab);
    free_aligned_64(rep_slab);
    free_aligned_64(pristine_slots);
    free_aligned_64(work_slots);
    std::free(src_ptrs);
    std::free(rep_ptrs);
    std::free(rep_ids);
    std::free(pkt_ids);
    std::free(slot_ptrs);
    std::free(out_ptrs);
    std::free(is_lost);
    std::free(enc_us);
    std::free(dec_us);
    std::free(dec_cyc);
    return rc;
}

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --suite <m2|r4|t32|t64|pc|p32|cauchy_small|b32_heavy|cauchy32|s5|all> [options]\n"
        "  --isa <auto|avx512_gfni|avx512|avx2_gfni|avx2|avx128|ssse3|neon|scalar>\n"
        "  --w <u32>          Window size (m2/r4: 64|128|1024|4096|8192|16384; t32: 64|128; t64: 64)\n"
        "  --s <u32>          Packet bytes (m2/r4: 4..65536 mult of 4; block: 1..65536; t32/t64: 64)\n"
        "  --k <u32>          Block K (pc/p32: 1024|4096|16384; cauchy_small: 64..256; b32_heavy: 1024|4096; cauchy32: 64..4096)\n"
        "  --g <u32>          Stripe group count for block profiles (1..32, default 1)\n"
        "  --loss <u32>       Loss percentage (0..100)\n"
        "  --reorder <u32>    Reorder jitter window for m2 (0..32)\n"
        "  --law <name>       R4 law: default | r4_d5 | lazy_full_scan\n"
        "  --cadence <u32>    R4 sources per repair (1..65536, default 4)\n"
        "  --rollovers <u32>  R4 full L-period bank rollovers (1..100000, default 300)\n"
        "  --overhead <u32>   Block repair overhead (0|1|2)\n"
        "  --burst <u32>      T32/T64 contiguous burst erasures (t32: 1..3; t64: 1..4)\n"
        "  --warmup <u32>     Warmup iterations (0..10000, default 2)\n"
        "  --reps <u32>       Timed repetitions (1..100000, default 15)\n"
        "  --seed <u64>       Deterministic seed (decimal unsigned 64-bit)\n"
        "  --smoke            Fast functional verification (no long timing loops; TSC=NA)\n"
        "  --no-verify        Skip bit-exact verification (sets verified=0)\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    if (serval_abi_version() != SERVAL_C_ABI_VERSION) {
        std::fprintf(stderr, "[FATAL] Serval ABI version mismatch: runtime=%u header=%u\n",
                     serval_abi_version(), static_cast<unsigned>(SERVAL_C_ABI_VERSION));
        return 1;
    }

    CliConfig cfg{};
    cfg.suite = "all";
    cfg.isa = SERVAL_V2_ISA_AUTO;
    cfg.isa_name = "auto";
    cfg.w = 1024u;
    cfg.w_set = false;
    cfg.s = 1408u;
    cfg.s_set = false;
    cfg.k = 1024u;
    cfg.k_set = false;
    cfg.g = 1u;
    cfg.loss_pct = 10u;
    cfg.loss_set = false;
    cfg.reorder = 0u;
    cfg.law_name = "default";
    cfg.cadence = 4u;
    cfg.rollovers = 300u;
    cfg.overhead = 0u;
    cfg.overhead_set = false;
    cfg.burst = 3u;
    cfg.warmup = 2u;
    cfg.reps = 15u;
    cfg.seed = UINT64_C(0x53455256414C3030);
    cfg.smoke = false;
    cfg.verify = true;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto need_val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[FATAL] Missing value for %s\n", a);
                std::exit(2);
            }
            return argv[++i];
        };
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (std::strcmp(a, "--suite") == 0) {
            cfg.suite = need_val();
        } else if (std::strcmp(a, "--isa") == 0) {
            if (!parse_isa_arg(need_val(), &cfg.isa, &cfg.isa_name)) {
                std::fprintf(stderr, "[FATAL] Invalid --isa value\n");
                return 2;
            }
        } else if (std::strcmp(a, "--w") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.w) || cfg.w == 0u || cfg.w > 65536u) return 2;
            cfg.w_set = true;
        } else if (std::strcmp(a, "--s") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.s) || cfg.s == 0u || cfg.s > 65536u) return 2;
            cfg.s_set = true;
        } else if (std::strcmp(a, "--k") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.k) || cfg.k == 0u || cfg.k > 65536u) return 2;
            cfg.k_set = true;
        } else if (std::strcmp(a, "--g") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.g) || cfg.g < 1u || cfg.g > 32u) return 2;
        } else if (std::strcmp(a, "--loss") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.loss_pct) || cfg.loss_pct > 100u) return 2;
            cfg.loss_set = true;
        } else if (std::strcmp(a, "--reorder") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.reorder) || cfg.reorder > 32u) return 2;
        } else if (std::strcmp(a, "--law") == 0) {
            cfg.law_name = need_val();
            if (std::strcmp(cfg.law_name, "default") != 0 &&
                std::strcmp(cfg.law_name, "r4_d5") != 0 &&
                std::strcmp(cfg.law_name, "lazy_full_scan") != 0) {
                std::fprintf(stderr, "[FATAL] Invalid --law '%s'\n", cfg.law_name);
                return 2;
            }
        } else if (std::strcmp(a, "--cadence") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.cadence) || cfg.cadence == 0u || cfg.cadence > 65536u) return 2;
        } else if (std::strcmp(a, "--rollovers") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.rollovers) || cfg.rollovers == 0u || cfg.rollovers > 100000u) return 2;
        } else if (std::strcmp(a, "--overhead") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.overhead) || cfg.overhead > 2u) return 2;
            cfg.overhead_set = true;
        } else if (std::strcmp(a, "--burst") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.burst) || cfg.burst < 1u || cfg.burst > 4u) return 2;
        } else if (std::strcmp(a, "--warmup") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.warmup) || cfg.warmup > 10000u) return 2;
        } else if (std::strcmp(a, "--reps") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.reps) || cfg.reps == 0u || cfg.reps > 100000u) return 2;
        } else if (std::strcmp(a, "--seed") == 0) {
            if (!parse_u64_strict(need_val(), &cfg.seed)) return 2;
        } else if (std::strcmp(a, "--smoke") == 0) {
            cfg.smoke = true;
        } else if (std::strcmp(a, "--m2-lazy-horizon") == 0) {
            cfg.m2_lazy_horizon = true;
        } else if (std::strcmp(a, "--no-verify") == 0) {
            cfg.verify = false;
        } else {
            std::fprintf(stderr, "[FATAL] Unknown option: %s\n", a);
            return 2;
        }
    }

    const bool is_m2 = (std::strcmp(cfg.suite, "m2") == 0);
    const bool is_r4 = (std::strcmp(cfg.suite, "r4") == 0);
    const bool is_t32 = (std::strcmp(cfg.suite, "t32") == 0);
    const bool is_t64 = (std::strcmp(cfg.suite, "t64") == 0);
    const bool is_pc = (std::strcmp(cfg.suite, "pc") == 0);
    const bool is_p32 = (std::strcmp(cfg.suite, "p32") == 0);
    const bool is_cauchy_small = (std::strcmp(cfg.suite, "cauchy_small") == 0);
    const bool is_b32_heavy = (std::strcmp(cfg.suite, "b32_heavy") == 0);
    const bool is_cauchy32 = (std::strcmp(cfg.suite, "cauchy32") == 0);
    const bool is_s5 = (std::strcmp(cfg.suite, "s5") == 0);
    const bool is_all = (std::strcmp(cfg.suite, "all") == 0);
    const bool is_block = is_pc || is_p32 || is_cauchy_small || is_b32_heavy || is_cauchy32 || is_s5;
    if (!is_m2 && !is_r4 && !is_t32 && !is_t64 && !is_block && !is_all) {
        std::fprintf(stderr,
            "[FATAL] Unknown --suite '%s' (expected m2|r4|t32|t64|pc|p32|cauchy_small|b32_heavy|cauchy32|s5|all)\n",
            cfg.suite);
        return 2;
    }

    // Preflight active/requested ISA strictly via public C99 API
    if (cfg.isa == SERVAL_V2_ISA_AUTO) {
        const serval_isa_t active = serval_active_isa();
        if (serval_isa_supported(active) == 0) {
            std::fprintf(stderr, "[FATAL] serval_active_isa()=%u (%s) reported unsupported\n",
                         static_cast<unsigned>(active), serval_active_isa_name());
            return 1;
        }
        cfg.isa = active;
        cfg.isa_name = canonical_isa_name(active);
    } else {
        if (serval_isa_supported(static_cast<serval_isa_t>(cfg.isa)) == 0) {
            std::fprintf(stderr, "[UNSUPPORTED] requested --isa %s is not supported on this host (active=%s)\n",
                         cfg.isa_name, serval_active_isa_name());
            return 3;
        }
    }

    // Only calibrate hardware TSC on x86-64 block/all non-smoke runs (emit NA on non-x86 or --smoke!)
    bool have_tsc_ghz = false;
    double tsc_ghz = 0.0;
    if ((is_block || is_all) && !cfg.smoke && has_hardware_tsc()) {
        if (!calibrate_tsc_ghz(&tsc_ghz)) {
            std::fprintf(stderr, "[FATAL] Failed to calibrate serialized TSC frequency\n");
            return 1;
        }
        have_tsc_ghz = true;
    }

    if (is_m2) return run_sweep_m2(cfg);
    if (is_r4) return run_sweep_r4(cfg);
    if (is_t32) return run_sweep_tiny(cfg, SERVAL_WIRE_V2_STREAM_T32, "t32");
    if (is_t64) return run_sweep_tiny(cfg, SERVAL_WIRE_V2_STREAM_T64, "t64");
    if (is_pc) return run_sweep_block_fountain(cfg, SERVAL_WIRE_V2_BLOCK_PC, "pc", have_tsc_ghz, tsc_ghz);
    if (is_p32) return run_sweep_block_fountain(cfg, SERVAL_WIRE_V2_BLOCK_P32, "p32", have_tsc_ghz, tsc_ghz);
    if (is_cauchy_small) {
        CliConfig c = cfg;
        if (!c.k_set) c.k = 256u;
        if (!c.s_set) c.s = 64u;
        if (!c.loss_set) c.loss_pct = 50u;
        return run_sweep_block_fountain(c, SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL, "cauchy_small",
                                        have_tsc_ghz, tsc_ghz);
    }
    if (is_b32_heavy) {
        CliConfig c = cfg;
        if (!c.s_set) c.s = 64u;
        if (!c.loss_set) c.loss_pct = 99u;
        if (!c.overhead_set) c.overhead = 1u;
        return run_sweep_block_fountain(c, SERVAL_WIRE_V2_BLOCK_B32_HEAVY, "b32_heavy",
                                        have_tsc_ghz, tsc_ghz);
    }
    if (is_cauchy32) {
        CliConfig c = cfg;
        if (!c.s_set) c.s = 64u;
        if (!c.loss_set) c.loss_pct = 2u;
        return run_sweep_block_fountain(c, SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT, "cauchy32",
                                        have_tsc_ghz, tsc_ghz);
    }
    if (is_s5) {
        CliConfig c1 = cfg;
        c1.k = 256u; c1.s = 64u; c1.g = 1u; c1.loss_pct = 50u; c1.overhead = 0u;
        const int r1 = run_sweep_block_fountain(c1, SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL, "cauchy_small",
                                                have_tsc_ghz, tsc_ghz);
        if (r1 == 3) return 3;
        CliConfig c2 = cfg;
        c2.k = 1024u; c2.s = 64u; c2.g = 1u; c2.loss_pct = 99u; c2.overhead = 1u;
        const int r2 = run_sweep_block_fountain(c2, SERVAL_WIRE_V2_BLOCK_B32_HEAVY, "b32_heavy",
                                                have_tsc_ghz, tsc_ghz);
        CliConfig c3 = cfg;
        c3.k = 4096u; c3.s = 64u; c3.g = 1u; c3.loss_pct = 2u; c3.overhead = 0u;
        const int r3 = run_sweep_block_fountain(c3, SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT, "cauchy32",
                                                have_tsc_ghz, tsc_ghz);
        return (r1 == 0 && r2 == 0 && r3 == 0) ? 0 : 1;
    }

    // --suite all (all 5 non-experimental v2 suites)
    int rc = 0;
    rc |= run_sweep_m2(cfg);
    rc |= run_sweep_r4(cfg);
    CliConfig t32_cfg = cfg;
    t32_cfg.w = 64u;
    t32_cfg.w_set = true;
    t32_cfg.s = 64u;
    t32_cfg.s_set = true;
    if (t32_cfg.burst > 3u) t32_cfg.burst = 3u;
    rc |= run_sweep_tiny(t32_cfg, SERVAL_WIRE_V2_STREAM_T32, "t32");
    rc |= run_sweep_block_fountain(cfg, SERVAL_WIRE_V2_BLOCK_PC, "pc", have_tsc_ghz, tsc_ghz);
    rc |= run_sweep_block_fountain(cfg, SERVAL_WIRE_V2_BLOCK_P32, "p32", have_tsc_ghz, tsc_ghz);
    return (rc == 0) ? 0 : 1;
}
