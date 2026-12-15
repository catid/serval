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
//     ARM64 {SCALAR, NEON}) across v1 Mode-1/Mode-2 and v2 R4/M2-DEC/T32/
//     BLOCK_PC/BLOCK_P32 (plus experimental T64 + S-5 101/102/103 when
//     SERVAL_ENABLE_EXPERIMENTAL_V2=1).
//   - Driver B (MT, 8T default, <= 128 MiB RSS): v1 ThreadPool Mode-1 +
//     v1 multi-stream diode + concurrent independent v2 PC/R4/T32 workers.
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
// Serval v1 Mode 1 Fountain Training (Disjoint from K=1024 @ 1408 B holdout)
// ============================================================================

#if !defined(SERVAL_STREAM_ONLY) || !SERVAL_STREAM_ONLY
void train_v1_mode1_case(uint32_t K,
                         size_t S,
                         uint32_t loss_count,
                         uint32_t repair_start_idx,
                         uint32_t repair_stride,
                         bool use_streaming,
                         bool test_plan_and_index,
                         uint64_t seed) {
    using namespace serval;
    PGO_CHECK(loss_count <= K);

    std::vector<uint8_t> src_flat(static_cast<size_t>(K) * S);
    fill_bytes(src_flat.data(), src_flat.size(), seed);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        src_ptrs[i] = src_flat.data() + static_cast<size_t>(i) * S;
    }

    const size_t enc_ws_sz = FountainEncoder::required_workspace_bytes(K, S);
    const size_t enc_sc_sz = FountainEncoder::required_emit_scratch_bytes(K, S);
    PGO_CHECK(enc_ws_sz > 0u && enc_sc_sz > 0u);
    AlignedBuf enc_ws_buf, enc_sc_buf;
    Workspace enc_ws = Workspace::from_external(enc_ws_buf.ensure(enc_ws_sz), enc_ws_sz);
    Workspace enc_sc = Workspace::from_external(enc_sc_buf.ensure(enc_sc_sz), enc_sc_sz);

    FountainEncoder enc;
    PGO_CHECK_CPP_OK(enc.reset(K, S, enc_ws));
    if (use_streaming) {
        for (uint32_t i = 0u; i < K; ++i) {
            PGO_CHECK_CPP_OK(enc.add_source_packet(i, src_ptrs[i]));
        }
        PGO_CHECK_CPP_OK(enc.finalize_source());
    } else {
        PGO_CHECK_CPP_OK(enc.encode_block(src_ptrs.data()));
    }

    // Build deterministic lost set & received packet list
    std::vector<uint32_t> perm(K);
    for (uint32_t i = 0u; i < K; ++i) perm[i] = i;
    uint64_t rng = seed ^ UINT64_C(0xA5A5A5A5A5A5A5A5);
    for (uint32_t i = K; i > 1u; --i) {
        const uint32_t j = static_cast<uint32_t>(splitmix64_next(rng) % i);
        std::swap(perm[i - 1u], perm[j]);
    }
    std::vector<uint8_t> is_lost(K, 0u);
    for (uint32_t i = 0u; i < loss_count; ++i) {
        is_lost[perm[i]] = 1u;
    }

    const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
    const uint32_t extra_repairs = test_plan_and_index ? 1u : 0u;
    const uint32_t total_repairs = loss_count + extra_repairs;
    std::vector<uint8_t> rep_flat(static_cast<size_t>(total_repairs) * max_wire);
    std::vector<uint32_t> rep_ids(total_repairs);
    std::vector<size_t> rep_lens(total_repairs);

    for (uint32_t r = 0u; r < total_repairs; ++r) {
        const uint32_t ridx = repair_start_idx + r * repair_stride;
        rep_ids[r] = FountainEncoder::repair_packet_id(K, ridx);
        uint8_t* dst = rep_flat.data() + static_cast<size_t>(r) * max_wire;
        size_t written = 0u;
        PGO_CHECK_CPP_OK(enc.emit_repair(ridx, dst, enc_sc, &written));
        rep_lens[r] = written;
    }

    if (test_plan_and_index && total_repairs > 0u) {
        const size_t idx_ws_sz = FountainRandomRepairIndex::required_workspace_bytes(K, S);
        const size_t idx_in_sz = FountainRandomRepairIndex::required_init_scratch_bytes(K, S);
        const size_t idx_em_sz = FountainRandomRepairIndex::required_emit_scratch_bytes(K, S);
        AlignedBuf idx_ws_b, idx_in_b, idx_em_b;
        Workspace idx_ws = Workspace::from_external(idx_ws_b.ensure(idx_ws_sz), idx_ws_sz);
        Workspace idx_in = Workspace::from_external(idx_in_b.ensure(idx_in_sz), idx_in_sz);
        Workspace idx_em = Workspace::from_external(idx_em_b.ensure(idx_em_sz), idx_em_sz);
        FountainRandomRepairIndex rindex;
        PGO_CHECK_CPP_OK(rindex.init(enc, idx_ws, idx_in));
        std::vector<uint8_t> check_rep(max_wire);
        size_t chk_written = 0u;
        PGO_CHECK_CPP_OK(rindex.emit_repair(repair_start_idx, check_rep.data(), idx_em, &chk_written));
        PGO_CHECK(chk_written == rep_lens[0]);
        PGO_CHECK(std::memcmp(check_rep.data(), rep_flat.data(), chk_written) == 0);
    }

    // Standard FountainDecoder path
    const size_t dec_ws_sz = FountainDecoder::required_workspace_bytes(K, S);
    AlignedBuf dec_ws_buf;
    Workspace dec_ws = Workspace::from_external(dec_ws_buf.ensure(dec_ws_sz), dec_ws_sz);
    FountainDecoder dec;
    PGO_CHECK_CPP_OK(dec.reset(K, S, dec_ws));

    std::vector<uint32_t> rx_ids;
    std::vector<const uint8_t*> rx_ptrs;
    std::vector<size_t> rx_lens;
    rx_ids.reserve(K);
    rx_ptrs.reserve(K);
    rx_lens.reserve(K);

    for (uint32_t i = 0u; i < K; ++i) {
        if (!is_lost[i]) {
            PGO_CHECK_CPP_OK(dec.add_packet(i, src_ptrs[i], S));
            rx_ids.push_back(i);
            rx_ptrs.push_back(src_ptrs[i]);
            rx_lens.push_back(S);
        }
    }
    for (uint32_t r = 0u; r < loss_count; ++r) {
        const uint8_t* rp = rep_flat.data() + static_cast<size_t>(r) * max_wire;
        PGO_CHECK_CPP_OK(dec.add_packet(rep_ids[r], rp, rep_lens[r]));
        rx_ids.push_back(rep_ids[r]);
        rx_ptrs.push_back(rp);
        rx_lens.push_back(rep_lens[r]);
    }
    PGO_CHECK(dec.can_decode());

    std::vector<uint8_t> out_flat(static_cast<size_t>(K) * S, 0u);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_flat.data() + static_cast<size_t>(i) * S;
    }
    PGO_CHECK_CPP_OK(dec.decode(out_ptrs.data()));
    PGO_CHECK(std::memcmp(out_flat.data(), src_flat.data(), src_flat.size()) == 0);

    // Extra packet algebraic verification + reusable FountainDecodePlan
    if (test_plan_and_index && extra_repairs > 0u) {
        const size_t ver_sc_sz = FountainDecoder::required_verify_extra_scratch_bytes(K, S);
        AlignedBuf ver_sc_buf;
        Workspace ver_sc = Workspace::from_external(ver_sc_buf.ensure(ver_sc_sz), ver_sc_sz);
        bool consistent = false;
        const uint8_t* extra_p = rep_flat.data() + static_cast<size_t>(loss_count) * max_wire;
        PGO_CHECK_CPP_OK(dec.verify_extra_packet(
            rep_ids[loss_count], extra_p, rep_lens[loss_count], ver_sc, &consistent));
        PGO_CHECK(consistent);

        const size_t plan_ws_sz = FountainDecodePlan::required_workspace_bytes(
            K, rx_ids.data(), static_cast<uint32_t>(rx_ids.size()));
        const size_t plan_in_sz = FountainDecodePlan::required_init_scratch_bytes(
            K, rx_ids.data(), static_cast<uint32_t>(rx_ids.size()));
        AlignedBuf pws_b, pin_b, pst_b;
        Workspace pws = Workspace::from_external(pws_b.ensure(plan_ws_sz), plan_ws_sz);
        Workspace pin = Workspace::from_external(pin_b.ensure(plan_in_sz), plan_in_sz);
        FountainDecodePlan plan;
        PGO_CHECK_CPP_OK(plan.init(K, rx_ids.data(), static_cast<uint32_t>(rx_ids.size()), pws, pin));
        const size_t st_sc_sz = plan.stripe_scratch_bytes(S);
        Workspace pst = Workspace::from_external(pst_b.ensure(st_sc_sz), st_sc_sz);
        std::memset(out_flat.data(), 0, out_flat.size());
        PGO_CHECK_CPP_OK(plan.decode_stripe(S, rx_ptrs.data(), out_ptrs.data(), pst, {}, rx_lens.data()));
        PGO_CHECK(std::memcmp(out_flat.data(), src_flat.data(), src_flat.size()) == 0);
    }
}

// ============================================================================
// Serval v1 Mode 2 Sliding-Window Stream Training
// ============================================================================

#endif  // !SERVAL_STREAM_ONLY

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
                dec, &rseq, out_buf.data(), out_buf.size(), &rbytes);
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
            st = serval_stream_v2_decoder_add_source(dec, s_idx, ptr, S);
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
        PGO_CHECK_C_OK(serval_stream_v2_encoder_add_source(enc, seq, sp, S));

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
        PGO_CHECK_C_OK(serval_stream_v2_encoder_add_source(enc, total_srcs, extra_src.data(), S));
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
                PGO_CHECK_C_OK(serval_stream_v2_encoder_add_source(enc, seq, sp, src_lens[seq]));
                PGO_CHECK_C_OK(serval_stream_v2_decoder_add_source(dec, seq, sp, src_lens[seq]));
            }
            uint32_t dropped = 0u;
            for (uint32_t d = 0u; d < e && seq < total_srcs; ++d, ++seq) {
                const uint8_t* sp = src_flat.data() + static_cast<size_t>(seq) * 64u;
                PGO_CHECK_C_OK(serval_stream_v2_encoder_add_source(enc, seq, sp, src_lens[seq]));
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
                        dec, &rseq, out_buf, sizeof(out_buf), &rbytes);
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
// Serval v2 Block Fountain Training: BLOCK_PC, BLOCK_P32, S-5 (101/102/103)
//   (Strictly disjoint from K=4096 @ 1408 B 95%/99% holdouts!)
// ============================================================================

#if defined(SERVAL_ENABLE_V2_FOUNTAIN) && SERVAL_ENABLE_V2_FOUNTAIN
void train_v2_block_case(serval_wire_profile_t profile,
                         serval_isa_t isa,
                         uint32_t K,
                         uint32_t S,
                         uint32_t g,
                         uint32_t loss_pct,
                         uint32_t overhead,
                         uint32_t flags,
                         uint32_t attempt,
                         bool borrow,
                         uint64_t seed) {
    serval_v2_options_t enc_opts{};
    PGO_CHECK_C_OK(serval_fountain_v2_config_default(&enc_opts, profile));
    enc_opts.k = K;
    enc_opts.u_cap = 0u;  // canonical auto per K (192 / 416 / 800)
    enc_opts.packet_bytes = S;
    enc_opts.stripe_group_count = g;
    enc_opts.isa = static_cast<uint32_t>(isa);
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.flags = flags;
    enc_opts.attempt = attempt;
    enc_opts.block_id = (seed & 0xFFFFu) + 1u;
    make_code_seed(enc_opts.code_seed, seed);

    serval_v2_options_t dec_opts = enc_opts;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;
    if (borrow) {
        dec_opts.flags |= SERVAL_V2_FLAG_BORROW_SOURCE | SERVAL_V2_FLAG_BORROW_REPAIR;
    }

    size_t ews_sz = 0u, dws_sz = 0u;
    PGO_CHECK_C_OK(serval_fountain_v2_workspace_bytes(&enc_opts, &ews_sz));
    PGO_CHECK_C_OK(serval_fountain_v2_workspace_bytes(&dec_opts, &dws_sz));
    AlignedBuf ews_b, dws_b;
    void* ews = ews_b.ensure(ews_sz);
    void* dws = dws_b.ensure(dws_sz);

    const size_t row_bytes = static_cast<size_t>(S) * static_cast<size_t>(g);
    const size_t slot_stride = (row_bytes + size_t{63u}) & ~size_t{63u};

    AlignedBuf src_buf, slot_buf, out_buf;
    uint8_t* src_mem = src_buf.ensure(static_cast<size_t>(K) * slot_stride);
    fill_bytes(src_mem, static_cast<size_t>(K) * slot_stride, seed ^ UINT64_C(0xCAFEBABE));

    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        src_ptrs[i] = src_mem + static_cast<size_t>(i) * slot_stride;
    }

    uint32_t lost = (K * loss_pct) / 100u;
    if (loss_pct > 0u && lost == 0u) lost = 1u;
    if (lost > K) lost = K;
    const uint32_t surv = K - lost;
    const uint32_t nrep = lost + overhead;

    const size_t nslots = borrow ? static_cast<size_t>(K + 2u) : static_cast<size_t>(surv + nrep);
    uint8_t* slot_mem = slot_buf.ensure(nslots * slot_stride);
    std::vector<uint32_t> rep_ids(nrep);
    std::vector<uint8_t*> rep_ptrs(nrep);
    for (uint32_t r = 0u; r < nrep; ++r) {
        rep_ids[r] = K + r;
        rep_ptrs[r] = slot_mem + static_cast<size_t>(surv + r) * slot_stride;
    }

    const serval_status_t est = serval_fountain_v2_encode_block(
        &enc_opts, src_ptrs.data(), rep_ids.data(), rep_ptrs.data(), nrep, ews, ews_sz);
    if (est != SERVAL_STATUS_OK) {
        std::fprintf(stderr, "pgo_train_serval: encode_block FAILED profile=%u isa=%u K=%u S=%u g=%u loss=%u ovh=%u flags=0x%x att=%u st=%d (%s)\n",
                     static_cast<unsigned>(profile), static_cast<unsigned>(isa), K, S, g, loss_pct,
                     overhead, flags, attempt, static_cast<int>(est), serval_status_string(est));
        std::exit(1);
    }
    g_checks.fetch_add(1u, std::memory_order_relaxed);

    // Assemble packet slots: surviving systematics in [0..surv), repairs in [surv..surv+nrep)
    std::vector<uint32_t> pkt_ids(nslots, 0u);
    std::vector<uint8_t*> pkt_slots(nslots, nullptr);
    for (uint32_t i = 0u; i < surv; ++i) {
        pkt_ids[i] = i;
        pkt_slots[i] = slot_mem + static_cast<size_t>(i) * slot_stride;
        std::memcpy(pkt_slots[i], src_ptrs[i], row_bytes);
    }
    for (uint32_t r = 0u; r < nrep; ++r) {
        pkt_ids[surv + r] = rep_ids[r];
        pkt_slots[surv + r] = rep_ptrs[r];
    }
    for (size_t s = surv + nrep; s < nslots; ++s) {
        pkt_slots[s] = slot_mem + s * slot_stride;
    }

    std::vector<uint8_t*> out_ptrs(K, nullptr);
    uint8_t* out_mem = nullptr;
    if (borrow) {
        for (uint32_t i = 0u; i < surv; ++i) {
            out_ptrs[i] = pkt_slots[i];
        }
        for (uint32_t i = surv; i < K; ++i) {
            out_ptrs[i] = pkt_slots[i];
        }
    } else {
        out_mem = out_buf.ensure(static_cast<size_t>(K) * slot_stride);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_mem + static_cast<size_t>(i) * slot_stride;
        }
    }

    const serval_status_t st = serval_fountain_v2_decode_block(
        &dec_opts, pkt_ids.data(), pkt_slots.data(),
        static_cast<size_t>(surv + nrep), out_ptrs.data(), dws, dws_sz);
    const bool is_exact_mds = (profile == SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL) ||
                              (profile == SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT);
    if (is_exact_mds) {
        PGO_CHECK_C_OK(st);
    }
    if (st == SERVAL_STATUS_OK) {
        for (uint32_t i = 0u; i < K; ++i) {
            PGO_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], row_bytes) == 0);
        }
    } else {
        // Rare rank-fail on random low-overhead B32/P32/PC is acceptable only if retryable
        PGO_CHECK(st == SERVAL_STATUS_NEED_MORE_PACKETS || st == SERVAL_STATUS_CAPACITY_EXCEEDED);
    }
}
#endif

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

        // 1. Serval v1 Mode 1 Fountain (all tiers -> hits all 7 SIMD kernel leaves + FWHT!)
#if !defined(SERVAL_STREAM_ONLY) || !SERVAL_STREAM_ONLY
        // Tier 1 (GF8, K=64 & K=256 Regime A/B + FWHT mod255)
        train_v1_mode1_case(64u, 512u, 16u, 0u, 1u, true, true, tseed ^ 0x01u);
        train_v1_mode1_case(256u, 512u, 128u, 0u, 1u, false, false, tseed ^ 0x02u);
        // Tier 2 (GF16, K=768 Regime B + FWHT mod65535, K=2048 Regime B + e_0 == K)
        train_v1_mode1_case(768u, 1024u, 384u, 0u, 1u, false, true, tseed ^ 0x03u);
        if (!smoke) {
            train_v1_mode1_case(2048u, 1024u, 2048u, 0u, 1u, false, false, tseed ^ 0x04u);
        }
        // Tier 3 (GF32, Regime C scattered @ coord >= 1,000,000, k_s > 32)
        train_v1_mode1_case(128u, 512u, 48u, 1000000u, 257u, false, false, tseed ^ 0x05u);
#endif

        // 2. Serval v1 Mode 2 Stream (GF16 + GF32 across all tiers)
        train_v1_mode2_case(64u, 256u, serval::StreamParityField::GF16, smoke, tseed ^ 0x10u);
        train_v1_mode2_case(256u, 1024u, serval::StreamParityField::GF32, smoke, tseed ^ 0x11u);

        // 3. Serval v2 Stream R4 / M2-DEC (all tiers dispatch + full laws on leaf tiers)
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

        // 4. Serval v2 Tiny Stream T32 (+ experimental T64)
        train_v2_tiny_stream(SERVAL_WIRE_V2_STREAM_T32, tier, 3u, smoke, tseed ^ 0x30u);
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        if (is_v2_stream_leaf) {
            train_v2_tiny_stream(SERVAL_WIRE_V2_STREAM_T64, tier, 4u, smoke, tseed ^ 0x31u);
        }
#endif

        // 5. Serval v2 Mode-1 Block Fountain (PC, P32, + experimental S-5 101/102/103 across ALL 5 leaf tiers)
#if defined(SERVAL_ENABLE_V2_FOUNTAIN) && SERVAL_ENABLE_V2_FOUNTAIN
        const bool is_v2_fountain_leaf = (tier == SERVAL_ISA_SCALAR ||
                                          tier == SERVAL_ISA_AVX2 ||
                                          tier == SERVAL_ISA_AVX2_GFNI ||
                                          tier == SERVAL_ISA_AVX512 ||
                                          tier == SERVAL_ISA_AVX512_GFNI);
        if (is_v2_fountain_leaf) {
            // BLOCK_PC (K=1024 @ 1024 B & 1032 B odd-tail: 50%, 90%, 99%, 100%, +0/+1/+2, retry attempt=0/1, FULL_SPILL)
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_PC, tier, 1024u, 1024u, 1u,
                                50u, 0u, 0u, 0u, true, tseed ^ 0x40u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_PC, tier, 1024u, 1024u, 1u,
                                99u, 0u, 0u, 0u, true, tseed ^ 0x41u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_PC, tier, 1024u, 1024u, 1u,
                                100u, 2u, 0u, 1u, true, tseed ^ 0x42u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_PC, tier, 1024u, 1024u, 1u,
                                90u, 1u, SERVAL_V2_FLAG_FULL_SPILL, 0u, false, tseed ^ 0x43u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_PC, tier, 1024u, 1032u, 1u,
                                50u, 0u, 0u, 0u, false, tseed ^ 0x4Du);
            // S=64 B g-batching (g in {1, 8, 16, 32})
            for (uint32_t g : {1u, 8u, 16u, 32u}) {
                train_v2_block_case(SERVAL_WIRE_V2_BLOCK_PC, tier, 1024u, 64u, g,
                                    99u, 0u, 0u, 0u, true, tseed ^ (0x44u + g));
            }
            // K=4096 @ S=512 B (80% loss — strictly disjoint from K=4096 @ 1408 B 95% holdout!)
            if (!smoke || tier == SERVAL_ISA_AVX512_GFNI) {
                train_v2_block_case(SERVAL_WIRE_V2_BLOCK_PC, tier, 4096u, 512u, 1u,
                                    80u, 0u, 0u, 0u, true, tseed ^ 0x50u);
            }

            // BLOCK_P32 (K=1024 @ 64 B / 1024 B & K=4096 @ 512 B — disjoint from 1408 B 99% holdout!)
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_P32, tier, 1024u, 64u, 1u,
                                95u, 1u, 0u, 0u, true, tseed ^ 0x5Fu);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_P32, tier, 1024u, 1024u, 1u,
                                50u, 0u, 0u, 0u, true, tseed ^ 0x60u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_P32, tier, 1024u, 1024u, 1u,
                                95u, 1u, 0u, 0u, true, tseed ^ 0x61u);
            if (!smoke || tier == SERVAL_ISA_AVX512_GFNI) {
                train_v2_block_case(SERVAL_WIRE_V2_BLOCK_P32, tier, 4096u, 512u, 1u,
                                    80u, 0u, 0u, 0u, true, tseed ^ 0x62u);
            }

            // Experimental S-5 profiles (101, 102, 103) when enabled — trains BOTH 64 B tails & >= 256 B main loops!
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL, tier, 64u, 64u, 1u,
                                50u, 0u, 0u, 0u, false, tseed ^ 0x70u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL, tier, 192u, 64u, 1u,
                                100u, 0u, 0u, 0u, true, tseed ^ 0x71u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL, tier, 256u, 512u, 1u,
                                50u, 0u, 0u, 0u, true, tseed ^ 0x72u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_B32_HEAVY, tier, 1024u, 64u, 1u,
                                99u, 1u, 0u, 0u, true, tseed ^ 0x73u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_B32_HEAVY, tier, 1024u, 512u, 1u,
                                50u, 1u, 0u, 0u, true, tseed ^ 0x75u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT, tier, 256u, 512u, 1u,
                                25u, 0u, 0u, 0u, true, tseed ^ 0x76u);
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT, tier, 4096u, 64u, 1u,
                                2u, 0u, 0u, 0u, true, tseed ^ 0x74u);
#endif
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
// Driver B: Multi-Threaded Training (<= 128 MiB RSS standalone)
// ============================================================================

void run_driver_b(uint32_t num_threads, bool smoke, bool enforce_standalone_cap) {
    using namespace serval;
    if (num_threads < 1u) num_threads = 1u;
    if (num_threads > 16u) num_threads = 16u;

    // 1. Serval v1 parallel Mode-1 with ThreadPool (K=2048 @ S=2048 B -> ~20 MiB)
#if !defined(SERVAL_STREAM_ONLY) || !SERVAL_STREAM_ONLY
    {
        const uint32_t K = 2048u;
        const size_t S = 2048u;
        const uint32_t loss = 512u;
        ThreadPool pool(num_threads);
        ParallelForFn pfn = pool.parallel_for_fn();

        std::vector<uint8_t> src_flat(static_cast<size_t>(K) * S);
        fill_bytes(src_flat.data(), src_flat.size(), kSeedBase ^ UINT64_C(0xB001));
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            src_ptrs[i] = src_flat.data() + static_cast<size_t>(i) * S;
        }

        const size_t enc_ws_sz = FountainEncoder::required_workspace_bytes(K, S);
        const size_t enc_sc_sz = FountainEncoder::required_emit_scratch_bytes(K, S, num_threads);
        AlignedBuf ews_b, esc_b;
        Workspace ews = Workspace::from_external(ews_b.ensure(enc_ws_sz), enc_ws_sz);
        Workspace esc = Workspace::from_external(enc_sc_sz ? esc_b.ensure(enc_sc_sz) : nullptr, enc_sc_sz);
        FountainEncoder enc;
        PGO_CHECK_CPP_OK(enc.reset(K, S, ews));
        PGO_CHECK_CPP_OK(enc.encode_block(src_ptrs.data(), pfn));

        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
        std::vector<uint8_t> rep_flat(static_cast<size_t>(loss) * max_wire);
        std::vector<uint8_t*> rep_ptrs(loss);
        for (uint32_t r = 0u; r < loss; ++r) {
            rep_ptrs[r] = rep_flat.data() + static_cast<size_t>(r) * max_wire;
        }
        PGO_CHECK_CPP_OK(enc.emit_repair_batch(0u, loss, rep_ptrs.data(), esc, pfn));

        const size_t dec_ws_sz = FountainDecoder::required_workspace_bytes(K, S, FountainConfig{}, num_threads);
        AlignedBuf dws_b;
        Workspace dws = Workspace::from_external(dws_b.ensure(dec_ws_sz), dec_ws_sz);
        FountainDecoder dec;
        PGO_CHECK_CPP_OK(dec.reset(K, S, dws));
        for (uint32_t i = loss; i < K; ++i) {
            PGO_CHECK_CPP_OK(dec.add_packet(i, src_ptrs[i], S));
        }
        for (uint32_t r = 0u; r < loss; ++r) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, r);
            const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, r);
            PGO_CHECK_CPP_OK(dec.add_packet(pid, rep_ptrs[r], wlen));
        }
        std::vector<uint8_t> out_flat(static_cast<size_t>(K) * S, 0u);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_flat.data() + static_cast<size_t>(i) * S;
        }
        PGO_CHECK_CPP_OK(dec.decode(out_ptrs.data(), pfn));
        PGO_CHECK(std::memcmp(out_flat.data(), src_flat.data(), src_flat.size()) == 0);
    }
#endif

    // 2. Concurrent independent v1 diode + v2 BLOCK_PC / STREAM_R4 / STREAM_T32 workers
    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    const serval_isa_t host_isa = serval_host_max_isa();
    for (uint32_t tid = 0u; tid < num_threads; ++tid) {
        workers.emplace_back([tid, smoke, host_isa]() {
            const uint64_t wseed = kSeedBase ^ UINT64_C(0xB100) ^ (static_cast<uint64_t>(tid) << 12);
#if !defined(SERVAL_STREAM_ONLY) || !SERVAL_STREAM_ONLY
            // v1 optical-diode style block stream (K=256 @ S=1024 B)
            train_v1_mode1_case(256u, 1024u, 64u, 0u, 1u, false, false, wseed ^ 0x01u);
#endif
            // v2 R4 stream + T32 stream
            train_v2_r4_m2(host_isa, 128u, 1024u, SERVAL_V2_LAW_DEFAULT, 0u, 4u, 5u,
                           false, smoke, wseed ^ 0x02u);
            train_v2_tiny_stream(SERVAL_WIRE_V2_STREAM_T32, host_isa, 3u, smoke, wseed ^ 0x03u);
#if defined(SERVAL_ENABLE_V2_FOUNTAIN) && SERVAL_ENABLE_V2_FOUNTAIN
            train_v2_block_case(SERVAL_WIRE_V2_BLOCK_PC, host_isa, 1024u, 1024u, 1u,
                                90u, 0u, 0u, 0u, true, wseed ^ 0x04u);
#endif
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
