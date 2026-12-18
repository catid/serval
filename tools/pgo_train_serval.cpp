// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Deterministic Multi-ISA Memory-Bounded PGO Training Driver for Serval
// (PGO_AND_MICROSCOPE0_DESIGN.md / RECONCILED_SPEC.md R5 §5.2):
//   - Strict ISA BASELINE TU (0 SIMD/VEX/EVEX/BMI/tzcnt/popcnt leaks).
//   - Public Hooks-OFF C99 + C++ APIs ONLY (serval.hpp + serval/serval_c.h);
//     builds cleanly with CHEETAH_RATELESS_BUILD_TESTS=OFF.
//   - Driver A (1T, <= 512 MiB RSS): sweeps all host-supported x86 tiers
//     {SCALAR, SSSE3, AVX128, AVX2, AVX2_GFNI, AVX512, AVX512_GFNI} (or
//     ARM64 {SCALAR, NEON}) across v1 Mode-2 and v2 R4/M2-DEC/T32
//     (plus experimental T64 when SERVAL_ENABLE_EXPERIMENTAL_V2=1).
//   - Driver B (MT, 8T default, <= 128 MiB RSS): concurrent independent
//     v1 Mode-2 + v2 R4/T32 streaming workers.
//   - Strictly disjoint parameters & seeds from all 6 frozen PGO holdouts.

#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__POPCNT__) || defined(__PCLMUL__) || defined(__AVX__) || defined(__AVX2__) || \
    defined(__GFNI__) || defined(__AVX512F__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__)
# error "tools/pgo_train_serval.cpp must be compiled strictly with baseline ISA flags"
#endif
#endif

#include "serval.hpp"
#include "serval/serval_c.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
# include <sys/resource.h>
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
# define SERVAL_PGO_UNDER_SANITIZER 1
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
     __has_feature(memory_sanitizer)
#  define SERVAL_PGO_UNDER_SANITIZER 1
# else
#  define SERVAL_PGO_UNDER_SANITIZER 0
# endif
#else
# define SERVAL_PGO_UNDER_SANITIZER 0
#endif

namespace {

constexpr uint64_t kSeedBase         = UINT64_C(0x50474F5F54524149);  // "PGO_TRAI"
constexpr uint64_t kDriverARssCapKiB = 512ull * 1024ull;              // 512 MiB
constexpr uint64_t kDriverBRssCapKiB = 128ull * 1024ull;              // 128 MiB

static std::atomic<size_t> g_checks{0u};

[[noreturn]] void fail_at(const char* expr, int line, const char* detail = nullptr) noexcept {
    if (detail != nullptr) {
        std::fprintf(stderr, "pgo_train_serval: FAIL line %d (%s): %s\n", line, expr, detail);
    } else {
        std::fprintf(stderr, "pgo_train_serval: FAIL line %d: %s\n", line, expr);
    }
    std::fflush(stderr);
    std::exit(1);
}

#define PGO_CHECK(cond)                                    \
    do {                                                   \
        if (!(cond)) {                                     \
            fail_at(#cond, __LINE__);                      \
        }                                                  \
        g_checks.fetch_add(1u, std::memory_order_relaxed); \
    } while (0)

#define PGO_CHECK_C_OK(expr)                                           \
    do {                                                               \
        const serval_status_t _st = (expr);                            \
        if (_st != SERVAL_STATUS_OK) {                                 \
            fail_at(#expr, __LINE__, serval_status_string(_st));       \
        }                                                              \
        g_checks.fetch_add(1u, std::memory_order_relaxed);             \
    } while (0)

#define PGO_CHECK_CPP_OK(expr)                                         \
    do {                                                               \
        const serval::Status _st = (expr);                             \
        if (_st != serval::Status::Ok) {                               \
            fail_at(#expr, __LINE__, serval::status_string(_st));      \
        }                                                              \
        g_checks.fetch_add(1u, std::memory_order_relaxed);             \
    } while (0)

inline uint64_t splitmix64_next(uint64_t& s) noexcept {
    s += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = s;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

void fill_bytes(uint8_t* dst, size_t n, uint64_t seed) noexcept {
    uint64_t s = seed;
    size_t i = 0u;
    while (i + 8u <= n) {
        const uint64_t v = splitmix64_next(s);
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < n) {
        const uint64_t v = splitmix64_next(s);
        std::memcpy(dst + i, &v, n - i);
    }
}

void make_code_seed(uint8_t out[32], uint64_t seed) noexcept {
    fill_bytes(out, 32u, seed ^ UINT64_C(0xD1B54A32D192ED03));
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t   cap = 0u;

    AlignedBuf() noexcept = default;
    ~AlignedBuf() noexcept { release(); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    void release() noexcept {
        if (ptr != nullptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0u;
        }
    }

    uint8_t* ensure(size_t bytes) noexcept {
        const size_t need = ((bytes == 0u ? size_t{64u} : bytes) + size_t{63u}) & ~size_t{63u};
        if (need > cap) {
            release();
            void* mem = nullptr;
#if defined(_WIN32)
            mem = _aligned_malloc(need, 64u);
#else
            if (posix_memalign(&mem, 64u, need) != 0) {
                mem = nullptr;
            }
#endif
            PGO_CHECK(mem != nullptr);
            ptr = static_cast<uint8_t*>(mem);
            cap = need;
        }
        return ptr;
    }
};

uint64_t peak_rss_kib() noexcept {
#if defined(__linux__)
    // Prefer /proc/self/status VmHWM (current mm->hiwater_rss, reset cleanly on execve)
    // over getrusage(RUSAGE_SELF).ru_maxrss, which on Linux can inherit a parent process's
    // signal->maxrss across a shell tail-exec.
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        uint64_t hwm_kib = 0ull;
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            if (std::strncmp(line, "VmHWM:", 6u) == 0) {
                const char* p = line + 6u;
                while (*p == ' ' || *p == '\t') ++p;
                errno = 0;
                char* endp = nullptr;
                const unsigned long long v = std::strtoull(p, &endp, 10);
                if (errno == 0 && endp != p && v > 0ull) {
                    const char* unit = endp;
                    while (*unit == ' ' || *unit == '\t') ++unit;
                    auto is_delim = [](char c) noexcept {
                        return c == '\0' || c == '\n' || c == '\r' || c == ' ' || c == '\t';
                    };
                    if (std::strncmp(unit, "kB", 2u) == 0 && is_delim(unit[2])) {
                        hwm_kib = static_cast<uint64_t>(v);
                    } else if (std::strncmp(unit, "mB", 2u) == 0 && is_delim(unit[2])) {
                        hwm_kib = static_cast<uint64_t>(v) * 1024ull;
                    } else if (unit[0] == 'B' && is_delim(unit[1])) {
                        hwm_kib = (static_cast<uint64_t>(v) + 1023ull) / 1024ull;
                    }
                }
                break;
            }
        }
        std::fclose(f);
        if (hwm_kib > 0ull) {
            return hwm_kib;
        }
    }
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<uint64_t>(ru.ru_maxrss);
    }
#elif defined(__APPLE__)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<uint64_t>(ru.ru_maxrss) / 1024ull;
    }
#endif
    return 0ull;
}

class ScopedCIsa {
public:
    explicit ScopedCIsa(serval_isa_t level) noexcept
        : had_prev_(serval_has_forced_isa() != 0),
          prev_(serval_active_isa()),
          applied_(serval_set_forced_isa(level) == SERVAL_STATUS_OK) {}

    ~ScopedCIsa() noexcept {
        if (!applied_) return;
        if (had_prev_) {
            (void)serval_set_forced_isa(prev_);
        } else {
            serval_clear_forced_isa();
        }
    }

    bool ok() const noexcept { return applied_; }

private:
    bool         had_prev_;
    serval_isa_t prev_;
    bool         applied_;
};

// ============================================================================
// Serval v1 Mode 2 Sliding-Window Stream Training
// ============================================================================

void train_v1_mode2_case(uint32_t W, size_t S, serval::StreamParityField field, bool smoke, uint64_t seed) {
    using namespace serval;
    StreamConfig cfg;
    cfg.window_size = W;
    cfg.packet_bytes = S;
    cfg.parity_field = field;
    cfg.verify_wire_consistency = true;

    const size_t ews_sz = StreamEncoder::required_workspace_bytes(cfg);
    const size_t esc_sz = StreamEncoder::required_scratch_bytes(cfg);
    const size_t dws_sz = StreamDecoder::required_workspace_bytes(cfg);
    const size_t dsc_sz = StreamDecoder::required_scratch_bytes(cfg);
    AlignedBuf ews_b, esc_b, dws_b, dsc_b;
    Workspace ews = Workspace::from_external(ews_b.ensure(ews_sz), ews_sz);
    Workspace esc = Workspace::from_external(esc_b.ensure(esc_sz), esc_sz);
    Workspace dws = Workspace::from_external(dws_b.ensure(dws_sz), dws_sz);
    Workspace dsc = Workspace::from_external(dsc_b.ensure(dsc_sz), dsc_sz);

    StreamEncoder enc;
    StreamDecoder dec;
    PGO_CHECK_CPP_OK(enc.reset(cfg, ews));
    PGO_CHECK_CPP_OK(dec.reset(cfg, dws));

    const uint32_t total_pkts = smoke ? (W + 32u) : (W * 2u + 64u);
    std::vector<uint8_t> src_ring(static_cast<size_t>(total_pkts) * S);
    fill_bytes(src_ring.data(), src_ring.size(), seed);
    std::vector<uint8_t> repair_buf(enc.repair_wire_bytes());
    std::vector<uint8_t> rec_buf(S);

    uint64_t rng = seed ^ UINT64_C(0x5555AAAA5555AAAA);
    uint32_t lost_in_window = 0u;
    for (uint32_t seq = 0u; seq < total_pkts; ++seq) {
        const uint8_t* sp = src_ring.data() + static_cast<size_t>(seq) * S;
        PGO_CHECK_CPP_OK(enc.add_source_packet(seq, sp));

        // Burst of 3 every 48 packets + uniform ~8% loss
        const bool burst_drop = (seq >= 8u) && ((seq % 48u) < 3u);
        const bool rand_drop = (splitmix64_next(rng) % 100u) < 8u;
        if (burst_drop || rand_drop) {
            ++lost_in_window;
        } else {
            PGO_CHECK_CPP_OK(dec.add_source_packet(seq, sp, dsc));
        }

        if (((seq + 1u) % 6u == 0u) || lost_in_window >= 3u) {
            const uint32_t emit_n = (lost_in_window > 0u) ? (lost_in_window + 1u) : 1u;
            for (uint32_t r = 0u; r < emit_n; ++r) {
                RepairHeader hdr{};
                PGO_CHECK_CPP_OK(enc.emit_repair(repair_buf.data(), &hdr, esc));
                PGO_CHECK_CPP_OK(dec.add_repair_packet(hdr, repair_buf.data(), repair_buf.size(), dsc));
            }
            lost_in_window = 0u;
        }

        uint64_t rseq = 0u;
        while (dec.pop_recovered(&rseq, rec_buf.data())) {
            PGO_CHECK(rseq < total_pkts);
            PGO_CHECK(std::memcmp(rec_buf.data(),
                                  src_ring.data() + static_cast<size_t>(rseq) * S, S) == 0);
        }
    }
}

// ============================================================================
// Serval v2 Stream Training: R4 / M2-DEC (Disjoint from W=512@1408 10% & W=1024@1408 c=6)
// ============================================================================

void train_v2_r4_m2(serval_isa_t isa,
                    uint32_t W,
                    size_t S,
                    uint32_t coding_law,
                    uint32_t flags,
                    uint32_t cadence,
                    uint32_t loss_pct,
                    bool test_rollovers,
                    bool smoke,
                    uint64_t seed) {
    serval_v2_options_t enc_opts{};
    serval_v2_options_t dec_opts{};
    PGO_CHECK_C_OK(serval_stream_v2_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_R4));
    enc_opts.w = W;
    enc_opts.packet_bytes = static_cast<uint32_t>(S);
    enc_opts.isa = static_cast<uint32_t>(isa);
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.coding_law = coding_law;
    enc_opts.flags = flags;
    enc_opts.session_epoch = 1u;
    make_code_seed(enc_opts.code_seed, seed);

    dec_opts = enc_opts;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;
    dec_opts.flags = 0u;
    dec_opts.coding_law = SERVAL_V2_LAW_DEFAULT;
    if (dec_opts.reorder_capacity < 16u) {
        dec_opts.reorder_capacity = 16u;
    }

    size_t ews_sz = 0u, dws_sz = 0u;
    PGO_CHECK_C_OK(serval_stream_v2_encoder_workspace_bytes(&enc_opts, &ews_sz));
    PGO_CHECK_C_OK(serval_stream_v2_decoder_workspace_bytes(&dec_opts, &dws_sz));
    AlignedBuf ews_b, dws_b;
    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    PGO_CHECK_C_OK(serval_stream_v2_encoder_create(&enc_opts, ews_b.ensure(ews_sz), ews_sz, &enc));
    PGO_CHECK_C_OK(serval_stream_v2_decoder_create(&dec_opts, dws_b.ensure(dws_sz), dws_sz, &dec));

    const uint32_t total_srcs = smoke ? (W / 2u + 32u) : (W + 128u);
    std::vector<uint8_t> src_flat(static_cast<size_t>(total_srcs) * S);
    fill_bytes(src_flat.data(), src_flat.size(), seed ^ UINT64_C(0x13579BDF));
    std::vector<uint8_t> wire_buf(S + 128u);
    std::vector<uint8_t> out_buf(S);

    uint64_t rng = seed ^ UINT64_C(0x2468ACE0);
    uint64_t rep_ord = 0u;
    // Small reorder delay queue of late systematic arrivals
    std::vector<uint32_t> delayed_seqs;
    delayed_seqs.reserve(16u);

    auto drain_dec = [&]() {
        uint64_t rseq = 0u;
        size_t rbytes = 0u;
        for (;;) {
            const serval_status_t st = serval_stream_v2_decoder_pop_recovered(
                dec, &rseq, nullptr, out_buf.data(), out_buf.size(), &rbytes);
            if (st == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            PGO_CHECK_C_OK(st);
            PGO_CHECK(rbytes == S && rseq < total_srcs);
            PGO_CHECK(std::memcmp(out_buf.data(),
                                  src_flat.data() + static_cast<size_t>(rseq) * S, S) == 0);
        }
    };

    auto feed_source = [&](uint32_t s_idx, bool allow_dup) {
        const uint8_t* ptr = src_flat.data() + static_cast<size_t>(s_idx) * S;
        serval_status_t st = SERVAL_STATUS_NEED_DRAIN;
        for (uint32_t tries = 0u; tries < 32u; ++tries) {
            st = serval_stream_v2_decoder_add_source(dec, s_idx, SERVAL_UEP_TIER_HIGH, ptr, S);
            if (st != SERVAL_STATUS_NEED_DRAIN) break;
            drain_dec();
        }
        PGO_CHECK(st == SERVAL_STATUS_OK || (allow_dup && st == SERVAL_STATUS_DUPLICATE_PACKET));
        drain_dec();
    };

    auto feed_repair = [&](uint64_t rord, uint32_t newest_seq, const uint8_t* wptr, size_t wlen) {
        serval_status_t st = SERVAL_STATUS_NEED_DRAIN;
        for (uint32_t tries = 0u; tries < 32u; ++tries) {
            st = serval_stream_v2_decoder_add_repair(dec, rord, newest_seq, wptr, wlen);
            if (st != SERVAL_STATUS_NEED_DRAIN) break;
            drain_dec();
        }
        PGO_CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR);
        drain_dec();
    };

    uint32_t lost_since_rep = 0u;
    for (uint32_t seq = 0u; seq < total_srcs; ++seq) {
        const uint8_t* sp = src_flat.data() + static_cast<size_t>(seq) * S;
        PGO_CHECK_C_OK(serval_stream_v2_encoder_add_source(enc, seq, SERVAL_UEP_TIER_HIGH, sp, S));

        const uint64_t r = splitmix64_next(rng) % 100u;
        if (r < loss_pct) {
            ++lost_since_rep;
        } else if (r < loss_pct + 10u && delayed_seqs.size() < 8u) {
            delayed_seqs.push_back(seq);
        } else {
            feed_source(seq, false);
        }

        if (!delayed_seqs.empty() && ((seq & 3u) == 3u)) {
            const uint32_t dseq = delayed_seqs.front();
            delayed_seqs.erase(delayed_seqs.begin());
            feed_source(dseq, true);
        }

        if (((seq + 1u) % cadence) == 0u) {
            const uint32_t nrep = (lost_since_rep > 0u) ? (lost_since_rep + 1u) : 1u;
            for (uint32_t k = 0u; k < nrep; ++k) {
                size_t written = 0u;
                PGO_CHECK_C_OK(serval_stream_v2_encoder_emit_repair(
                    enc, rep_ord, wire_buf.data(), wire_buf.size(), &written));
                feed_repair(rep_ord, seq, wire_buf.data(), written);
                ++rep_ord;
            }
            lost_since_rep = 0u;
        }
    }

    // Flush delayed systematics
    for (uint32_t dseq : delayed_seqs) {
        feed_source(dseq, true);
    }

    // Exercise inconsistent row rejection path on a corrupted repair copy
    if (total_srcs > 0u) {
        size_t written = 0u;
        PGO_CHECK_C_OK(serval_stream_v2_encoder_emit_repair(
            enc, rep_ord, wire_buf.data(), wire_buf.size(), &written));
        // Emit one clean repair first to finish any pending erasures, then one flipped copy
        (void)serval_stream_v2_decoder_add_repair(
            dec, rep_ord, total_srcs - 1u, wire_buf.data(), written);
        drain_dec();
        if (written > 16u) {
            wire_buf[written - 1u] ^= 0x5Au;
            (void)serval_stream_v2_decoder_add_repair(
                dec, rep_ord + 1u, total_srcs - 1u, wire_buf.data(), written);
            drain_dec();
        }
        rep_ord += 2u;
    }

    // Exercise repair-only rollover bursts (100+ rollovers) + resumed-source thaw
    if (test_rollovers) {
        const uint32_t roll_n = smoke ? 24u : 112u;
        for (uint32_t r = 0u; r < roll_n; ++r) {
            size_t written = 0u;
            PGO_CHECK_C_OK(serval_stream_v2_encoder_emit_repair(
                enc, rep_ord++, wire_buf.data(), wire_buf.size(), &written));
        }
        std::vector<uint8_t> extra_src(S, 0x3Cu);
        PGO_CHECK_C_OK(serval_stream_v2_encoder_add_source(enc, total_srcs, SERVAL_UEP_TIER_HIGH, extra_src.data(), S));
        size_t written = 0u;
        PGO_CHECK_C_OK(serval_stream_v2_encoder_emit_repair(
            enc, rep_ord++, wire_buf.data(), wire_buf.size(), &written));
    }

    PGO_CHECK_C_OK(serval_stream_v2_encoder_reset(enc, 2u));
    PGO_CHECK_C_OK(serval_stream_v2_decoder_reset(dec, 2u));
    serval_stream_v2_decoder_destroy(dec);
    serval_stream_v2_encoder_destroy(enc);
}

// ============================================================================
// Serval v2 Tiny Stream Training: T32 (and T64 when EXPERIMENTAL_V2=1)
// ============================================================================

void train_v2_tiny_stream(serval_wire_profile_t profile,
                          serval_isa_t isa,
                          uint32_t max_burst,
                          bool smoke,
                          uint64_t seed) {
    serval_v2_options_t enc_opts{};
    serval_v2_options_t dec_opts{};
    const serval_status_t cdef_st = serval_stream_v2_config_default(&enc_opts, profile);
    if (cdef_st == SERVAL_STATUS_UNSUPPORTED) {
        return;
    }
    PGO_CHECK_C_OK(cdef_st);
    enc_opts.w = 64u;
    enc_opts.packet_bytes = 64u;
    enc_opts.isa = static_cast<uint32_t>(isa);
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.session_epoch = 1u;
    make_code_seed(enc_opts.code_seed, seed);

    dec_opts = enc_opts;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;

    size_t ews_sz = 0u, dws_sz = 0u;
    const serval_status_t ews_st = serval_stream_v2_encoder_workspace_bytes(&enc_opts, &ews_sz);
    const serval_status_t dws_st = serval_stream_v2_decoder_workspace_bytes(&dec_opts, &dws_sz);
    if (ews_st == SERVAL_STATUS_UNSUPPORTED || dws_st == SERVAL_STATUS_UNSUPPORTED) {
        return;
    }
    PGO_CHECK_C_OK(ews_st);
    PGO_CHECK_C_OK(dws_st);
    AlignedBuf ews_b, dws_b;
    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    PGO_CHECK_C_OK(serval_stream_v2_encoder_create(&enc_opts, ews_b.ensure(ews_sz), ews_sz, &enc));
    PGO_CHECK_C_OK(serval_stream_v2_decoder_create(&dec_opts, dws_b.ensure(dws_sz), dws_sz, &dec));

    static constexpr uint32_t kLenMix[7] = {0u, 1u, 17u, 31u, 62u, 63u, 64u};
    const uint32_t total_srcs = smoke ? 140u : 280u;  // > 128 to trigger 128-label wrap
    std::vector<uint8_t> src_flat(static_cast<size_t>(total_srcs) * 64u, 0u);
    std::vector<uint32_t> src_lens(total_srcs, 0u);
    for (uint32_t s = 0u; s < total_srcs; ++s) {
        const uint32_t len = kLenMix[s % 7u];
        src_lens[s] = len;
        uint8_t* p = src_flat.data() + static_cast<size_t>(s) * 64u;
        if (len > 0u) {
            fill_bytes(p, len, seed ^ (static_cast<uint64_t>(s) << 16));
            // Exercise 0x01 marker boundary byte explicitly
            if ((s % 5u) == 0u) {
                p[len - 1u] = 0x01u;
            }
        }
    }

    uint8_t wire_buf[128] = {};
    uint8_t out_buf[64] = {};
    uint64_t rep_ord = 0u;

    for (uint32_t epoch = 0u; epoch < 2u; ++epoch) {
        if (epoch > 0u) {
            PGO_CHECK_C_OK(serval_stream_v2_encoder_reset(enc, epoch + 1u));
            PGO_CHECK_C_OK(serval_stream_v2_decoder_reset(dec, epoch + 1u));
        }
        uint32_t burst_idx = 0u;
        uint32_t seq = 0u;
        while (seq < total_srcs) {
            const uint32_t e = (burst_idx % max_burst) + 1u;
            ++burst_idx;
            const uint32_t run_ok = 6u;
            for (uint32_t k = 0u; k < run_ok && seq < total_srcs; ++k, ++seq) {
                const uint8_t* sp = src_flat.data() + static_cast<size_t>(seq) * 64u;
                PGO_CHECK_C_OK(serval_stream_v2_encoder_add_source(enc, seq, SERVAL_UEP_TIER_HIGH, sp, src_lens[seq]));
                PGO_CHECK_C_OK(serval_stream_v2_decoder_add_source(dec, seq, SERVAL_UEP_TIER_HIGH, sp, src_lens[seq]));
            }
            uint32_t dropped = 0u;
            for (uint32_t d = 0u; d < e && seq < total_srcs; ++d, ++seq) {
                const uint8_t* sp = src_flat.data() + static_cast<size_t>(seq) * 64u;
                PGO_CHECK_C_OK(serval_stream_v2_encoder_add_source(enc, seq, SERVAL_UEP_TIER_HIGH, sp, src_lens[seq]));
                ++dropped;
            }
            if (dropped > 0u) {
                const uint32_t newest = seq - 1u;
                for (uint32_t r = 0u; r < dropped; ++r) {
                    size_t written = 0u;
                    PGO_CHECK_C_OK(serval_stream_v2_encoder_emit_repair(
                        enc, rep_ord, wire_buf, sizeof(wire_buf), &written));
                    const serval_status_t st = serval_stream_v2_decoder_add_repair(
                        dec, rep_ord, newest, wire_buf, written);
                    PGO_CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_NEED_DRAIN);
                    ++rep_ord;
                }
                uint32_t recovered = 0u;
                for (;;) {
                    uint64_t rseq = 0u;
                    size_t rbytes = 0u;
                    const serval_status_t st = serval_stream_v2_decoder_pop_recovered(
                        dec, &rseq, nullptr, out_buf, sizeof(out_buf), &rbytes);
                    if (st == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                    PGO_CHECK_C_OK(st);
                    PGO_CHECK(rseq < total_srcs && rbytes == src_lens[rseq]);
                    if (rbytes > 0u) {
                        PGO_CHECK(std::memcmp(out_buf,
                                              src_flat.data() + static_cast<size_t>(rseq) * 64u,
                                              rbytes) == 0);
                    }
                    ++recovered;
                }
                PGO_CHECK(recovered == dropped);
            }
        }
    }

    serval_stream_v2_decoder_destroy(dec);
    serval_stream_v2_encoder_destroy(enc);
}

// ============================================================================
// Driver A: Deterministic 7-Tier Multi-ISA Single-Threaded Training (<= 512 MiB)
// ============================================================================

void run_driver_a(bool smoke) {
    static constexpr serval_isa_t kCandidateTiers[] = {
#if defined(__x86_64__) || defined(_M_X64)
        SERVAL_ISA_SCALAR,
        SERVAL_ISA_SSSE3,
        SERVAL_ISA_AVX128,
        SERVAL_ISA_AVX2,
        SERVAL_ISA_AVX2_GFNI,
        SERVAL_ISA_AVX512,
        SERVAL_ISA_AVX512_GFNI,
#elif defined(__aarch64__) || defined(_M_ARM64)
        SERVAL_ISA_SCALAR,
        SERVAL_ISA_NEON,
#else
        SERVAL_ISA_SCALAR,
#endif
    };

    uint32_t tiers_run = 0u;
    for (serval_isa_t tier : kCandidateTiers) {
        if (!serval_isa_supported(tier)) {
            continue;
        }
        ScopedCIsa guard(tier);
        PGO_CHECK(guard.ok());
        ++tiers_run;
        const uint64_t tseed = kSeedBase ^ (static_cast<uint64_t>(tier) << 8);
        const bool is_v2_stream_leaf = (tier == SERVAL_ISA_SCALAR ||
                                        tier == SERVAL_ISA_AVX2_GFNI ||
                                        tier == SERVAL_ISA_AVX512_GFNI);

        // 1. Serval v1 Mode 2 Stream (GF16 + GF32 across all tiers)
        train_v1_mode2_case(64u, 256u, serval::StreamParityField::GF16, smoke, tseed ^ 0x10u);
        train_v1_mode2_case(256u, 1024u, serval::StreamParityField::GF32, smoke, tseed ^ 0x11u);

        // 2. Serval v2 Stream R4 / M2-DEC (all tiers dispatch + full laws on leaf tiers)
        train_v2_r4_m2(tier, 128u, 1024u, SERVAL_V2_LAW_DEFAULT, 0u, 4u, 5u,
                       is_v2_stream_leaf, smoke, tseed ^ 0x20u);
        if (is_v2_stream_leaf) {
            train_v2_r4_m2(tier, 1024u, 1024u, SERVAL_V2_LAW_DEFAULT, 0u, 12u, 20u,
                           false, smoke, tseed ^ 0x21u);
            train_v2_r4_m2(tier, 128u, 1024u, SERVAL_V2_LAW_R4_D5, 0u, 3u, 5u,
                           true, smoke, tseed ^ 0x22u);
            train_v2_r4_m2(tier, 128u, 1024u, SERVAL_V2_LAW_DEFAULT,
                           SERVAL_V2_FLAG_LAZY_FULL_SCAN, 8u, 5u,
                           false, smoke, tseed ^ 0x23u);
        }

        // 3. Serval v2 Tiny Stream T32 + UEP (+ experimental T64)
        train_v2_tiny_stream(SERVAL_WIRE_V2_STREAM_T32, tier, 3u, smoke, tseed ^ 0x30u);
        {
            serval_v2_options_t uo{};
            PGO_CHECK(serval_stream_v2_config_default(&uo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            uo.coding_law = SERVAL_V2_LAW_UEP_GF8_SR_COHORT;
            uo.w = 32u;
            uo.packet_bytes = 256u;
            uo.u_cap = 16u;
            uo.v_max = 32u;
            uo.reorder_capacity = 8u;
            uo.isa = static_cast<uint32_t>(tier);
            size_t ews = 0u, dws = 0u;
            PGO_CHECK(serval_stream_v2_encoder_workspace_bytes(&uo, &ews) == SERVAL_STATUS_OK);
            PGO_CHECK(serval_stream_v2_decoder_workspace_bytes(&uo, &dws) == SERVAL_STATUS_OK);
            serval::Workspace ew(ews), dw(dws);
            serval_stream_v2_encoder_t* ue = nullptr;
            serval_stream_v2_decoder_t* ud = nullptr;
            PGO_CHECK(serval_stream_v2_encoder_create(&uo, ew.data(), ews, &ue) == SERVAL_STATUS_OK);
            PGO_CHECK(serval_stream_v2_decoder_create(&uo, dw.data(), dws, &ud) == SERVAL_STATUS_OK);
            uint8_t pkts[12][192]{};
            uint8_t wire[320]{}, rec[256]{};
            for (uint32_t s = 0u; s < 12u; ++s) {
                for (size_t b = 0u; b < 192u; ++b) {
                    pkts[s][b] = static_cast<uint8_t>((s * 31u + b) ^ tseed);
                }
                const serval_uep_tier_t tr = (s < 4u) ? SERVAL_UEP_TIER_HIGH : SERVAL_UEP_TIER_LOW;
                PGO_CHECK(serval_stream_v2_encoder_add_source(ue, s, tr, pkts[s], 192u) == SERVAL_STATUS_OK);
                if (s != 1u && s != 6u) {
                    PGO_CHECK(serval_stream_v2_decoder_add_source(ud, s, tr, pkts[s], 192u) == SERVAL_STATUS_OK);
                }
            }
            size_t wlen = 0u;
            uint64_t ord_h = 0u, ord_f = 0u;
            PGO_CHECK(serval_stream_v2_pack_uep_repair_ord(0u, SERVAL_UEP_DIRECTIVE_HIGH_ONLY, 0u, 0u, &ord_h) == SERVAL_STATUS_OK);
            PGO_CHECK(serval_stream_v2_encoder_emit_repair(ue, ord_h, wire, sizeof(wire), &wlen) == SERVAL_STATUS_OK);
            PGO_CHECK(serval_stream_v2_decoder_add_repair(ud, 0u, 11u, wire, wlen) == SERVAL_STATUS_OK);
            PGO_CHECK(serval_stream_v2_pack_uep_repair_ord(1u, SERVAL_UEP_DIRECTIVE_FULL, 0u, 0u, &ord_f) == SERVAL_STATUS_OK);
            PGO_CHECK(serval_stream_v2_encoder_emit_repair(ue, ord_f, wire, sizeof(wire), &wlen) == SERVAL_STATUS_OK);
            PGO_CHECK(serval_stream_v2_decoder_add_repair(ud, 1u, 11u, wire, wlen) == SERVAL_STATUS_OK);
            bool got1 = false, got6 = false;
            uint64_t rseq = 0u;
            serval_uep_tier_t rtier = 0u;
            size_t rlen = 0u;
            while (serval_stream_v2_decoder_pop_recovered(
                       ud, &rseq, &rtier, rec, sizeof(rec), &rlen) == SERVAL_STATUS_OK) {
                PGO_CHECK(rlen == 192u);
                if (rseq == 1u) {
                    PGO_CHECK(rtier == SERVAL_UEP_TIER_HIGH);
                    PGO_CHECK(std::memcmp(rec, pkts[1], 192u) == 0);
                    got1 = true;
                } else if (rseq == 6u) {
                    PGO_CHECK(rtier == SERVAL_UEP_TIER_LOW);
                    PGO_CHECK(std::memcmp(rec, pkts[6], 192u) == 0);
                    got6 = true;
                } else {
                    PGO_CHECK(false);
                }
            }
            PGO_CHECK(got1 && got6);
            serval_stream_v2_encoder_destroy(ue);
            serval_stream_v2_decoder_destroy(ud);
        }
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        if (is_v2_stream_leaf) {
            train_v2_tiny_stream(SERVAL_WIRE_V2_STREAM_T64, tier, 4u, smoke, tseed ^ 0x31u);
        }
#endif
    }
    PGO_CHECK(tiers_run >= 1u);

    const uint64_t rss_kib = peak_rss_kib();
    if (rss_kib > 0u) {
        std::printf("  [Driver A] tiers=%u checks=%zu peak_rss=%.2f MiB (cap %.0f MiB)\n",
                    tiers_run, g_checks.load(std::memory_order_relaxed),
                    static_cast<double>(rss_kib) / 1024.0,
                    static_cast<double>(kDriverARssCapKiB) / 1024.0);
    } else {
        std::printf("  [Driver A] tiers=%u checks=%zu peak_rss=unavailable (cap %.0f MiB)\n",
                    tiers_run, g_checks.load(std::memory_order_relaxed),
                    static_cast<double>(kDriverARssCapKiB) / 1024.0);
    }
#if !SERVAL_PGO_UNDER_SANITIZER
    if (rss_kib > 0u) {
        PGO_CHECK(rss_kib <= kDriverARssCapKiB);
    }
#endif
}

// ============================================================================
// Driver B: Multi-Threaded Streaming Training (<= 128 MiB RSS standalone)
// ============================================================================

void run_driver_b(uint32_t num_threads, bool smoke, bool enforce_standalone_cap) {
    using namespace serval;
    if (num_threads < 1u) num_threads = 1u;
    if (num_threads > 16u) num_threads = 16u;

    // 1. Concurrent independent v1 Mode-2 + v2 STREAM_R4 / STREAM_T32 workers
    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    const serval_isa_t host_isa = serval_host_max_isa();
    for (uint32_t tid = 0u; tid < num_threads; ++tid) {
        workers.emplace_back([tid, smoke, host_isa]() {
            const uint64_t wseed = kSeedBase ^ UINT64_C(0xB100) ^ (static_cast<uint64_t>(tid) << 12);
            train_v1_mode2_case(128u, 1024u, StreamParityField::GF16, smoke, wseed ^ 0x01u);
            train_v2_r4_m2(host_isa, 128u, 1024u, SERVAL_V2_LAW_DEFAULT, 0u, 4u, 5u,
                           false, smoke, wseed ^ 0x02u);
            train_v2_tiny_stream(SERVAL_WIRE_V2_STREAM_T32, host_isa, 3u, smoke, wseed ^ 0x03u);
        });
    }
    for (std::thread& th : workers) {
        th.join();
    }

    const uint64_t rss_kib = peak_rss_kib();
    if (rss_kib > 0u) {
        std::printf("  [Driver B] threads=%u checks=%zu peak_rss=%.2f MiB (standalone cap %.0f MiB)\n",
                    num_threads, g_checks.load(std::memory_order_relaxed),
                    static_cast<double>(rss_kib) / 1024.0,
                    static_cast<double>(kDriverBRssCapKiB) / 1024.0);
    } else {
        std::printf("  [Driver B] threads=%u checks=%zu peak_rss=unavailable (standalone cap %.0f MiB)\n",
                    num_threads, g_checks.load(std::memory_order_relaxed),
                    static_cast<double>(kDriverBRssCapKiB) / 1024.0);
    }
#if !SERVAL_PGO_UNDER_SANITIZER
    if (enforce_standalone_cap && rss_kib > 0u) {
        PGO_CHECK(rss_kib <= kDriverBRssCapKiB);
    }
#else
    (void)enforce_standalone_cap;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    bool run_a = true;
    bool run_b = true;
    bool smoke = false;
    uint32_t threads = 8u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char* m = argv[++i];
            if (std::strcmp(m, "all") == 0) {
                run_a = true;
                run_b = true;
            } else if (std::strcmp(m, "driver_a") == 0) {
                run_a = true;
                run_b = false;
            } else if (std::strcmp(m, "driver_b") == 0) {
                run_a = false;
                run_b = true;
            } else {
                std::fprintf(stderr, "Unknown --mode '%s' (expected all|driver_a|driver_b)\n", m);
                return 2;
            }
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            const char* s = argv[++i];
            if (s[0] == '\0' || s[0] == '-' || s[0] == '+') {
                std::fprintf(stderr, "Invalid --threads '%s' (expected 1..256)\n", s);
                return 2;
            }
            char* endp = nullptr;
            const unsigned long v = std::strtoul(s, &endp, 10);
            if (endp == s || *endp != '\0' || v == 0ul || v > 256ul) {
                std::fprintf(stderr, "Invalid --threads '%s' (expected 1..256)\n", s);
                return 2;
            }
            threads = static_cast<uint32_t>(v);
        } else if (std::strcmp(argv[i], "--smoke") == 0) {
            smoke = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--mode all|driver_a|driver_b] [--threads N] [--smoke]\n", argv[0]);
            return 2;
        }
    }

    std::printf("=== pgo_train_serval (host=%s, smoke=%d, threads=%u) ===\n",
                serval_host_max_isa_name(), smoke ? 1 : 0, threads);

    if (run_a) {
        run_driver_a(smoke);
    }
    if (run_b) {
        run_driver_b(threads, smoke, !run_a);
    }

    std::printf("PASS: pgo_train_serval completed (%zu checks verified).\n",
                g_checks.load(std::memory_order_relaxed));
    return 0;
}
