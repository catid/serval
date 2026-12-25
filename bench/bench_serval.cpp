// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Quiet Microscope Benchmark Harness for Unified Serval (SERVAL_1.0):
//   - Sweep 1 (m2) : M2-DEC (W in {64..16384}, S=1408, loss 5..25%, reorder 0/16)
//   - Sweep 2 (r4) : Delayed-Pair R4 (D=3/5 active rolling profile, c=1..256, 300 rollovers)
//   - Sweep 3 (t32): 67 B T32 variable-length framing (W=1..128, 0..64 B mix, e=1..3)
//
// Hard Binary-Audit Purity:
//   - Strictly ISA BASELINE TU (0 SIMD/VEX/EVEX/BMI/tzcnt/popcnt, 0 .text COMDAT,
//     0 weak FUNC, 0 .init_array even at -O0).
//   - Public Hooks-OFF C99 ABI ONLY (#include "serval/serval.h"); passes 2-pass
//     `tests/audit_isa.py --hooks-off --check-linked-elfs --linked-elf bench_serval`.

#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__POPCNT__) || defined(__PCLMUL__) || defined(__AVX__) || defined(__AVX2__) || \
    defined(__GFNI__) || defined(__AVX512F__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__)
# error "bench_serval.cpp must be compiled strictly with baseline ISA flags"
#endif

#include "serval/serval.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#else
# include <dlfcn.h>
# include <pthread.h>
# include <time.h>
#endif

namespace {

// ============================================================================
// Cross-ABI LD_PRELOAD Runtime Dispatch (HEAD SERVAL_1.0 + Baseline d0fb1c58)
//   Keeps direct DT_NEEDED link to libserval.so via serval_version() while
//   resolving signature-changed entry points via dlsym(RTLD_DEFAULT, ...) so
//   verify_perf_gates.py --baseline-build drives BOTH libraries identically!
// ============================================================================

struct LegacyOptionsV0 {
    uint64_t epoch;
    uint32_t window_packets;
    uint32_t max_packet_bytes;
    uint32_t max_active_erasures;
    uint32_t reorder_packets;
    uint32_t pending_repairs;
    uint32_t isa;
    uint32_t enable_priority;
    uint32_t fixed_size;
    uint8_t code_seed[32];
};

struct LegacyFrameV0 {
    uint64_t end;
    size_t bytes;
};

struct LegacyPacketV0 {
    uint64_t seq;
    size_t bytes;
    serval_priority_t priority;
};

struct BenchServalDispatch {
    bool is_legacy;

    serval_isa_t (SERVAL_CALL *fn_active_isa)(void);
    int32_t (SERVAL_CALL *fn_isa_supported)(serval_isa_t);
    const char* (SERVAL_CALL *fn_status_string)(serval_status_t);
    serval_status_t (SERVAL_CALL *fn_enc_reset)(serval_encoder_t*, uint64_t);
    serval_status_t (SERVAL_CALL *fn_dec_reset)(serval_decoder_t*, uint64_t);

    // Modern HEAD entry points
    serval_status_t (SERVAL_CALL *mod_plan)(
        const serval_stream_params_t*, const serval_decoder_limits_t*, serval_plan_t*);
    serval_status_t (SERVAL_CALL *mod_enc_create)(
        const serval_stream_params_t*, serval_isa_t, void*, size_t, serval_encoder_t**);
    serval_status_t (SERVAL_CALL *mod_dec_create)(
        const serval_stream_params_t*, const serval_decoder_limits_t*, void*, size_t, serval_decoder_t**);
    serval_status_t (SERVAL_CALL *mod_enc_add_source)(
        serval_encoder_t*, const uint8_t*, size_t, serval_priority_t, uint64_t*);
    serval_status_t (SERVAL_CALL *mod_enc_emit_repair)(
        serval_encoder_t*, const serval_request_t*, uint8_t*, size_t, serval_frame_t*);
    serval_status_t (SERVAL_CALL *mod_dec_add_source)(
        serval_decoder_t*, uint64_t, const uint8_t*, size_t, serval_priority_t);
    serval_status_t (SERVAL_CALL *mod_dec_add_repair)(
        serval_decoder_t*, const uint8_t*, size_t);
    serval_status_t (SERVAL_CALL *mod_dec_pop_recovered)(
        serval_decoder_t*, uint8_t*, size_t, serval_packet_t*);

    // Legacy d0fb1c58 entry points
    serval_status_t (SERVAL_CALL *leg_enc_ws_bytes)(const LegacyOptionsV0*, size_t*);
    serval_status_t (SERVAL_CALL *leg_dec_ws_bytes)(const LegacyOptionsV0*, size_t*);
    serval_status_t (SERVAL_CALL *leg_rep_max_bytes)(const LegacyOptionsV0*, size_t*);
    serval_status_t (SERVAL_CALL *leg_enc_create)(
        const LegacyOptionsV0*, void*, size_t, serval_encoder_t**);
    serval_status_t (SERVAL_CALL *leg_dec_create)(
        const LegacyOptionsV0*, void*, size_t, serval_decoder_t**);
    serval_status_t (SERVAL_CALL *leg_enc_add_source)(
        serval_encoder_t*, uint64_t, serval_priority_t, const uint8_t*, size_t);
    serval_status_t (SERVAL_CALL *leg_enc_emit_repair)(
        serval_encoder_t*, serval_request_t, uint8_t*, size_t, LegacyFrameV0*);
    serval_status_t (SERVAL_CALL *leg_dec_add_source)(
        serval_decoder_t*, uint64_t, serval_priority_t, const uint8_t*, size_t);
    serval_status_t (SERVAL_CALL *leg_dec_add_repair)(
        serval_decoder_t*, uint64_t, const uint8_t*, size_t);
    serval_status_t (SERVAL_CALL *leg_dec_pop_recovered)(
        serval_decoder_t*, uint8_t*, size_t, LegacyPacketV0*);
};

static BenchServalDispatch g_bapi{};

template <typename FnPtr>
static bool resolve_sym(FnPtr* out, const char* name) {
#if defined(_WIN32)
    (void)out;
    (void)name;
    return false;
#else
    void* p = dlsym(RTLD_DEFAULT, name);
    if (p == nullptr) return false;
    std::memcpy(out, &p, sizeof(p));
    return true;
#endif
}

[[maybe_unused]] static bool bind_direct_head_serval_api() {
    g_bapi.is_legacy = false;
    g_bapi.fn_active_isa = &serval_active_isa;
    g_bapi.fn_isa_supported = &serval_isa_supported;
    g_bapi.fn_status_string = &serval_status_string;
    g_bapi.fn_enc_reset = &serval_encoder_reset;
    g_bapi.fn_dec_reset = &serval_decoder_reset;
    g_bapi.mod_plan = &serval_plan;
    g_bapi.mod_enc_create = &serval_encoder_create;
    g_bapi.mod_dec_create = &serval_decoder_create;
    g_bapi.mod_enc_add_source = &serval_encoder_add_source;
    g_bapi.mod_enc_emit_repair = &serval_encoder_emit_repair;
    g_bapi.mod_dec_add_source = &serval_decoder_add_source;
    g_bapi.mod_dec_add_repair = &serval_decoder_add_repair;
    g_bapi.mod_dec_pop_recovered = &serval_decoder_pop_recovered;
    return true;
}

static bool init_bench_serval_api() {
#if defined(_WIN32)
    return bind_direct_head_serval_api();
#else
    if (!resolve_sym(&g_bapi.fn_active_isa, "serval_active_isa")) {
#if defined(SERVAL_BENCH_STATIC_DIRECT)
        return bind_direct_head_serval_api();
#else
        return false;
#endif
    }
    if (!resolve_sym(&g_bapi.fn_isa_supported, "serval_isa_supported") ||
        !resolve_sym(&g_bapi.fn_status_string, "serval_status_string") ||
        !resolve_sym(&g_bapi.fn_enc_reset, "serval_encoder_reset") ||
        !resolve_sym(&g_bapi.fn_dec_reset, "serval_decoder_reset")) {
        return false;
    }
    if (resolve_sym(&g_bapi.mod_plan, "serval_plan")) {
        g_bapi.is_legacy = false;
        return resolve_sym(&g_bapi.mod_enc_create, "serval_encoder_create") &&
               resolve_sym(&g_bapi.mod_dec_create, "serval_decoder_create") &&
               resolve_sym(&g_bapi.mod_enc_add_source, "serval_encoder_add_source") &&
               resolve_sym(&g_bapi.mod_enc_emit_repair, "serval_encoder_emit_repair") &&
               resolve_sym(&g_bapi.mod_dec_add_source, "serval_decoder_add_source") &&
               resolve_sym(&g_bapi.mod_dec_add_repair, "serval_decoder_add_repair") &&
               resolve_sym(&g_bapi.mod_dec_pop_recovered, "serval_decoder_pop_recovered");
    }
    g_bapi.is_legacy = true;
    return resolve_sym(&g_bapi.leg_enc_ws_bytes, "serval_encoder_workspace_bytes") &&
           resolve_sym(&g_bapi.leg_dec_ws_bytes, "serval_decoder_workspace_bytes") &&
           resolve_sym(&g_bapi.leg_rep_max_bytes, "serval_repair_max_bytes") &&
           resolve_sym(&g_bapi.leg_enc_create, "serval_encoder_create") &&
           resolve_sym(&g_bapi.leg_dec_create, "serval_decoder_create") &&
           resolve_sym(&g_bapi.leg_enc_add_source, "serval_encoder_add_source") &&
           resolve_sym(&g_bapi.leg_enc_emit_repair, "serval_encoder_emit_repair") &&
           resolve_sym(&g_bapi.leg_dec_add_source, "serval_decoder_add_source") &&
           resolve_sym(&g_bapi.leg_dec_add_repair, "serval_decoder_add_repair") &&
           resolve_sym(&g_bapi.leg_dec_pop_recovered, "serval_decoder_pop_recovered");
#endif
}

static serval_status_t map_leg_status(serval_status_t st) {
    switch (st) {
        case 0: return SERVAL_OK;
        case 1: return SERVAL_EMPTY;
        case 2: return SERVAL_DRAIN;
        case 3: return SERVAL_DEFERRED;
        case 4: return SERVAL_DUPLICATE;
        case 5: return SERVAL_DEPENDENT;
        case 6: return SERVAL_EXPIRED;
        default: return st;
    }
}

static serval_status_t unmap_leg_status(serval_status_t st) {
    switch (st) {
        case SERVAL_EMPTY: return 1;
        case SERVAL_DRAIN: return 2;
        case SERVAL_DEFERRED: return 3;
        case SERVAL_DUPLICATE: return 4;
        case SERVAL_DEPENDENT: return 5;
        case SERVAL_EXPIRED: return 6;
        default: return st;
    }
}

static uint32_t to_leg_isa(serval_isa_t isa) {
    return (isa == SERVAL_AUTO) ? UINT32_MAX : (static_cast<uint32_t>(isa) - 1u);
}

static void make_leg_options(const serval_stream_params_t* params,
                             const serval_decoder_limits_t* limits,
                             serval_isa_t isa_override,
                             LegacyOptionsV0* out) {
    std::memset(out, 0, sizeof(*out));
    out->epoch = params->epoch;
    out->window_packets = params->window_packets;
    out->max_packet_bytes = params->max_packet_bytes;
    out->max_active_erasures = (limits != nullptr) ? limits->max_active_erasures : 0u;
    if (limits == nullptr || limits->reorder_packets == 0u) {
        out->reorder_packets = UINT32_MAX;
    } else if (limits->reorder_packets == SERVAL_NONE) {
        out->reorder_packets = 0u;
    } else {
        out->reorder_packets = limits->reorder_packets;
    }
    if (limits == nullptr || limits->pending_repairs == 0u) {
        out->pending_repairs = UINT32_MAX;
    } else if (limits->pending_repairs == SERVAL_NONE) {
        out->pending_repairs = 0u;
    } else {
        out->pending_repairs = limits->pending_repairs;
    }
    out->isa = to_leg_isa(isa_override);
    out->enable_priority = (params->mode == SERVAL_MODE_PRIORITY) ? 1u : 0u;
    out->fixed_size = (params->framing == SERVAL_FIXED_SIZE) ? 1u : 0u;
    std::memcpy(out->code_seed, params->code_seed, 32u);
}

static const char* b_status_string(serval_status_t st) {
    return g_bapi.fn_status_string(g_bapi.is_legacy ? unmap_leg_status(st) : st);
}

static serval_isa_t b_active_isa() {
    const uint32_t raw = static_cast<uint32_t>(g_bapi.fn_active_isa());
    return static_cast<serval_isa_t>(g_bapi.is_legacy ? (raw + 1u) : raw);
}

static int32_t b_isa_supported(serval_isa_t isa) {
    return g_bapi.fn_isa_supported(
        static_cast<serval_isa_t>(g_bapi.is_legacy ? to_leg_isa(isa) : static_cast<uint32_t>(isa)));
}

static serval_status_t b_plan(const serval_stream_params_t* params,
                              const serval_decoder_limits_t* limits,
                              serval_plan_t* out_plan) {
    if (!g_bapi.is_legacy) {
        return g_bapi.mod_plan(params, limits, out_plan);
    }
    std::memset(out_plan, 0, sizeof(*out_plan));
    const serval_isa_t req_isa = (limits != nullptr) ? limits->isa : static_cast<serval_isa_t>(SERVAL_AUTO);
    LegacyOptionsV0 lo{};
    make_leg_options(params, limits, req_isa, &lo);
    serval_status_t st = map_leg_status(g_bapi.leg_enc_ws_bytes(&lo, &out_plan->encoder_workspace_bytes));
    if (st != SERVAL_OK) return st;
    st = map_leg_status(g_bapi.leg_dec_ws_bytes(&lo, &out_plan->decoder_workspace_bytes));
    if (st != SERVAL_OK) return st;
    st = map_leg_status(g_bapi.leg_rep_max_bytes(&lo, &out_plan->max_repair_bytes));
    if (st != SERVAL_OK) return st;
    out_plan->resolved_mode = params->mode;
    out_plan->resolved_isa = (req_isa == SERVAL_AUTO) ? b_active_isa() : req_isa;
    return SERVAL_OK;
}

static serval_status_t b_encoder_create(const serval_stream_params_t* params,
                                        serval_isa_t isa,
                                        void* ws,
                                        size_t ws_bytes,
                                        serval_encoder_t** out_enc) {
    if (!g_bapi.is_legacy) {
        return g_bapi.mod_enc_create(params, isa, ws, ws_bytes, out_enc);
    }
    LegacyOptionsV0 lo{};
    make_leg_options(params, nullptr, isa, &lo);
    return map_leg_status(g_bapi.leg_enc_create(&lo, ws, ws_bytes, out_enc));
}

static serval_status_t b_decoder_create(const serval_stream_params_t* params,
                                        const serval_decoder_limits_t* limits,
                                        void* ws,
                                        size_t ws_bytes,
                                        serval_decoder_t** out_dec) {
    if (!g_bapi.is_legacy) {
        return g_bapi.mod_dec_create(params, limits, ws, ws_bytes, out_dec);
    }
    const serval_isa_t req_isa = (limits != nullptr) ? limits->isa : static_cast<serval_isa_t>(SERVAL_AUTO);
    LegacyOptionsV0 lo{};
    make_leg_options(params, limits, req_isa, &lo);
    return map_leg_status(g_bapi.leg_dec_create(&lo, ws, ws_bytes, out_dec));
}

static serval_status_t b_encoder_reset(serval_encoder_t* enc, uint64_t epoch) {
    if (!g_bapi.is_legacy) [[likely]] {
        return serval_encoder_reset(enc, epoch);
    }
    return map_leg_status(g_bapi.fn_enc_reset(enc, epoch));
}

static serval_status_t b_decoder_reset(serval_decoder_t* dec, uint64_t epoch) {
    if (!g_bapi.is_legacy) [[likely]] {
        return serval_decoder_reset(dec, epoch);
    }
    return map_leg_status(g_bapi.fn_dec_reset(dec, epoch));
}

static inline serval_status_t b_encoder_add_source(serval_encoder_t* enc,
                                                   uint64_t seq,
                                                   const uint8_t* data,
                                                   size_t bytes,
                                                   serval_priority_t pri) {
    if (!g_bapi.is_legacy) [[likely]] {
        return serval_encoder_add_source(enc, data, bytes, pri, nullptr);
    }
    return map_leg_status(g_bapi.leg_enc_add_source(enc, seq, pri, data, bytes));
}

static inline serval_status_t b_encoder_emit_repair(serval_encoder_t* enc,
                                                    const serval_request_t* req,
                                                    uint8_t* dst,
                                                    size_t cap,
                                                    serval_frame_t* out_frame) {
    if (!g_bapi.is_legacy) [[likely]] {
        return serval_encoder_emit_repair(enc, req, dst, cap, out_frame);
    }
    LegacyFrameV0 lf{};
    const serval_status_t st = map_leg_status(g_bapi.leg_enc_emit_repair(enc, *req, dst, cap, &lf));
    if (out_frame != nullptr) {
        out_frame->end = lf.end;
        out_frame->bytes = static_cast<uint32_t>(lf.bytes);
    }
    return st;
}

static inline serval_status_t b_decoder_add_source(serval_decoder_t* dec,
                                                   uint64_t seq,
                                                   const uint8_t* data,
                                                   size_t bytes,
                                                   serval_priority_t pri) {
    if (!g_bapi.is_legacy) [[likely]] {
        return serval_decoder_add_source(dec, seq, data, bytes, pri);
    }
    return map_leg_status(g_bapi.leg_dec_add_source(dec, seq, pri, data, bytes));
}

static inline serval_status_t b_decoder_add_repair(serval_decoder_t* dec,
                                                   uint64_t end,
                                                   const uint8_t* wire,
                                                   size_t bytes) {
    if (!g_bapi.is_legacy) [[likely]] {
        return serval_decoder_add_repair(dec, wire, bytes);
    }
    return map_leg_status(g_bapi.leg_dec_add_repair(dec, end, wire, bytes));
}

static inline serval_status_t b_decoder_pop_recovered(serval_decoder_t* dec,
                                                      uint8_t* dst,
                                                      size_t cap,
                                                      serval_packet_t* out_pkt) {
    if (!g_bapi.is_legacy) [[likely]] {
        return serval_decoder_pop_recovered(dec, dst, cap, out_pkt);
    }
    LegacyPacketV0 lp{};
    const serval_status_t st = map_leg_status(g_bapi.leg_dec_pop_recovered(dec, dst, cap, &lp));
    if (out_pkt != nullptr) {
        out_pkt->seq = lp.seq;
        out_pkt->bytes = static_cast<uint32_t>(lp.bytes);
        out_pkt->priority = lp.priority;
    }
    return st;
}

// ============================================================================
// Baseline Utilities (Zero STL Templates -> Zero COMDAT / Zero Weak FUNC)
// ============================================================================

static size_t align_up_64(size_t n) {
    return (n + size_t{63u}) & ~size_t{63u};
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
#if defined(_WIN32)
    LARGE_INTEGER freq{};
    LARGE_INTEGER cnt{};
    if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0 ||
        !QueryPerformanceCounter(&cnt) || cnt.QuadPart < 0) {
        return false;
    }
    const uint64_t f = static_cast<uint64_t>(freq.QuadPart);
    const uint64_t c = static_cast<uint64_t>(cnt.QuadPart);
    const uint64_t q = c / f;
    const uint64_t r = c % f;
    *out_ns = q * UINT64_C(1000000000) + (r * UINT64_C(1000000000)) / f;
    return true;
#else
    struct timespec ts{};
# if defined(CLOCK_MONOTONIC_RAW)
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) {
        return false;
    }
# else
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return false;
    }
# endif
    if (ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1000000000L) {
        return false;
    }
    *out_ns = static_cast<uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
              static_cast<uint64_t>(ts.tv_nsec);
    return true;
#endif
}

static bool checked_elapsed_ns(uint64_t t0, uint64_t t1, uint64_t* out_dt) {
    if (t1 < t0) return false;
    *out_dt = t1 - t0;
    return true;
}

static constexpr uint32_t kMaxBenchThreads = 256u;
static constexpr uint32_t kColdStreamsPerThread = 32u;

struct SimpleSpinBarrier {
    uint32_t total;
    volatile uint32_t arrived;
    volatile uint32_t sense;
    volatile uint32_t aborted;
};

static void spin_barrier_init(SimpleSpinBarrier* b, uint32_t total) {
    b->total = (total > 0u) ? total : 1u;
    b->arrived = 0u;
    b->sense = 0u;
    b->aborted = 0u;
}

static void spin_barrier_abort(SimpleSpinBarrier* b) {
    if (b == nullptr) return;
#if defined(_WIN32)
    InterlockedExchange(reinterpret_cast<volatile LONG*>(&b->aborted), 1);
#else
    __atomic_store_n(&b->aborted, 1u, __ATOMIC_RELEASE);
#endif
}

static bool spin_barrier_wait(SimpleSpinBarrier* b) {
    if (b == nullptr) return true;
#if defined(_WIN32)
    if (InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(&b->aborted), 0, 0) != 0) {
        return false;
    }
    if (b->total <= 1u) return true;
    const LONG prev_sense = InterlockedCompareExchange(
        reinterpret_cast<volatile LONG*>(&b->sense), 0, 0);
    const LONG cur = InterlockedIncrement(reinterpret_cast<volatile LONG*>(&b->arrived));
    if (static_cast<uint32_t>(cur) == b->total) {
        InterlockedExchange(reinterpret_cast<volatile LONG*>(&b->arrived), 0);
        InterlockedExchange(reinterpret_cast<volatile LONG*>(&b->sense), prev_sense ^ 1);
    } else {
        while (InterlockedCompareExchange(
                   reinterpret_cast<volatile LONG*>(&b->sense), 0, 0) == prev_sense) {
            if (InterlockedCompareExchange(
                    reinterpret_cast<volatile LONG*>(&b->aborted), 0, 0) != 0) {
                return false;
            }
            YieldProcessor();
        }
    }
    return InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(&b->aborted), 0, 0) == 0;
#else
    if (__atomic_load_n(&b->aborted, __ATOMIC_ACQUIRE) != 0u) {
        return false;
    }
    if (b->total <= 1u) return true;
    const uint32_t prev_sense = __atomic_load_n(&b->sense, __ATOMIC_ACQUIRE);
    const uint32_t cur = __atomic_add_fetch(&b->arrived, 1u, __ATOMIC_ACQ_REL);
    if (cur == b->total) {
        __atomic_store_n(&b->arrived, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&b->sense, prev_sense ^ 1u, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&b->sense, __ATOMIC_ACQUIRE) == prev_sense) {
            if (__atomic_load_n(&b->aborted, __ATOMIC_ACQUIRE) != 0u) {
                return false;
            }
# if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
# elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
# endif
        }
    }
    return __atomic_load_n(&b->aborted, __ATOMIC_ACQUIRE) == 0u;
#endif
}

typedef void (*BenchWorkerFn)(void* arg);

struct BenchThreadSlot {
    BenchWorkerFn fn;
    void* arg;
    volatile uint32_t* start_gate;  // 0 = hold until all threads created, 1 = run, 2 = cancel
#if defined(_WIN32)
    HANDLE handle;
#else
    pthread_t handle;
#endif
};

static uint32_t wait_start_gate(volatile uint32_t* gate) {
#if defined(_WIN32)
    for (;;) {
        const LONG g = InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(gate), 0, 0);
        if (g != 0) return static_cast<uint32_t>(g);
        YieldProcessor();
    }
#else
    for (;;) {
        const uint32_t g = __atomic_load_n(gate, __ATOMIC_ACQUIRE);
        if (g != 0u) return g;
# if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
# elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
# endif
    }
#endif
}

static void store_start_gate(volatile uint32_t* gate, uint32_t val) {
#if defined(_WIN32)
    InterlockedExchange(reinterpret_cast<volatile LONG*>(gate), static_cast<LONG>(val));
#else
    __atomic_store_n(gate, val, __ATOMIC_RELEASE);
#endif
}

#if defined(_WIN32)
static DWORD WINAPI bench_win32_trampoline(LPVOID p) {
    BenchThreadSlot* s = static_cast<BenchThreadSlot*>(p);
    if (wait_start_gate(s->start_gate) == 1u) {
        s->fn(s->arg);
    }
    return 0;
}
#else
static void* bench_posix_trampoline(void* p) {
    BenchThreadSlot* s = static_cast<BenchThreadSlot*>(p);
    if (wait_start_gate(s->start_gate) == 1u) {
        s->fn(s->arg);
    }
    return nullptr;
}
#endif

static bool run_worker_pool(uint32_t num_threads,
                            BenchWorkerFn fn,
                            void* ctx_base,
                            size_t ctx_stride,
                            SimpleSpinBarrier* barrier) {
    if (num_threads == 0u || num_threads > kMaxBenchThreads) return false;
    if (num_threads == 1u) {
        fn(ctx_base);
        return true;
    }
    volatile uint32_t start_gate = 0u;
    BenchThreadSlot slots[kMaxBenchThreads]{};
    uint8_t* base = static_cast<uint8_t*>(ctx_base);
    uint32_t spawned = 0u;
    bool ok = true;
    for (uint32_t t = 1u; t < num_threads; ++t) {
        slots[t].fn = fn;
        slots[t].arg = base + static_cast<size_t>(t) * ctx_stride;
        slots[t].start_gate = &start_gate;
#if defined(_WIN32)
        slots[t].handle = CreateThread(nullptr, 0u, bench_win32_trampoline, &slots[t], 0u, nullptr);
        if (slots[t].handle == nullptr) { ok = false; break; }
#else
        if (pthread_create(&slots[t].handle, nullptr, bench_posix_trampoline, &slots[t]) != 0) {
            ok = false;
            break;
        }
#endif
        spawned = t;
    }
    if (ok) {
        store_start_gate(&start_gate, 1u);
        fn(base);
    } else {
        spin_barrier_abort(barrier);
        store_start_gate(&start_gate, 2u);
    }
    for (uint32_t t = 1u; t <= spawned; ++t) {
#if defined(_WIN32)
        WaitForSingleObject(slots[t].handle, INFINITE);
        CloseHandle(slots[t].handle);
#else
        pthread_join(slots[t].handle, nullptr);
#endif
    }
    return ok;
}

static bool is_finite_double(double v) {
    uint64_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52u) & UINT64_C(0x7FF)) != UINT64_C(0x7FF);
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
        case SERVAL_SCALAR:      return "scalar";
        case SERVAL_NEON:        return "neon";
        case SERVAL_SSSE3:       return "ssse3";
        case SERVAL_AVX128:      return "avx128";
        case SERVAL_AVX2:        return "avx2";
        case SERVAL_AVX2_GFNI:   return "avx2_gfni";
        case SERVAL_AVX512:      return "avx512";
        case SERVAL_AVX512_GFNI: return "avx512_gfni";
        default:                     return "unknown";
    }
}

static bool parse_isa_arg(const char* name, uint32_t* out_isa, const char** out_canon) {
    if (std::strcmp(name, "auto") == 0) {
        *out_isa = SERVAL_AUTO;
        *out_canon = "auto";
        return true;
    }
    if (std::strcmp(name, "scalar") == 0) {
        *out_isa = SERVAL_SCALAR;
        *out_canon = "scalar";
        return true;
    }
    if (std::strcmp(name, "neon") == 0) {
        *out_isa = SERVAL_NEON;
        *out_canon = "neon";
        return true;
    }
    if (std::strcmp(name, "ssse3") == 0) {
        *out_isa = SERVAL_SSSE3;
        *out_canon = "ssse3";
        return true;
    }
    if (std::strcmp(name, "avx128") == 0) {
        *out_isa = SERVAL_AVX128;
        *out_canon = "avx128";
        return true;
    }
    if (std::strcmp(name, "avx2") == 0) {
        *out_isa = SERVAL_AVX2;
        *out_canon = "avx2";
        return true;
    }
    if (std::strcmp(name, "avx2_gfni") == 0) {
        *out_isa = SERVAL_AVX2_GFNI;
        *out_canon = "avx2_gfni";
        return true;
    }
    if (std::strcmp(name, "avx512") == 0) {
        *out_isa = SERVAL_AVX512;
        *out_canon = "avx512";
        return true;
    }
    if (std::strcmp(name, "avx512_gfni") == 0) {
        *out_isa = SERVAL_AVX512_GFNI;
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
        case 256u:
        case 512u:
        case 1024u:
        case 2048u:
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
    uint32_t    loss_pct;
    bool        loss_set;
    uint32_t    reorder;
    const char* law_name;
    uint32_t    cadence;
    uint32_t    rollovers;
    uint32_t    burst;
    uint32_t    warmup;
    bool        warmup_set;
    uint32_t    reps;
    bool        reps_set;
    uint64_t    seed;
    uint32_t    threads;
    bool        threads_set;
    bool        cold;
    bool        smoke;
    bool        verify;
    bool        symmetric_loss;
    uint32_t    repair_loss_pct;
    bool        repair_loss_set;
    uint32_t    repair_pct;
    bool        repair_pct_set;
    const char* csv_out;
    bool        csv_append;
};

// ============================================================================
// Sweep 1: M2-DEC (W in {128, 1024}, S=1408, loss 5..25%, reorder 0/16)
// ============================================================================

struct ReorderItem {
    uint64_t seq;
};

struct M2DecEvent {
    uint32_t seq_or_newest;
    uint32_t rep_slot_plus1;  // 0 => add_source(seq), >0 => add_repair(newest+1, rep_pool[slot])
    int32_t  exp_status;      // exact serval_status_t validated in Phase A (rejects unexpected DUPLICATE)
};

struct M2PopRecord {
    uint32_t st_i;
    uint32_t seq;
};

struct M2MtWorkerCtx {
    const CliConfig* cfg;
    serval_stream_params_t params;
    serval_decoder_limits_t dec_limits;
    size_t enc_ws_bytes;
    size_t dec_ws_bytes;
    uint32_t tid;
    uint32_t streams_per_thread;
    uint32_t warmup_passes;
    uint32_t timed_passes;
    uint32_t per_pass_srcs;
    uint32_t max_repairs;
    SimpleSpinBarrier* barrier;

    double* add_src_ns;
    double* add_rep_ns;
    double* pop_ns;
    uint64_t* pass_dec_ns;
    size_t max_src_samples;
    size_t max_rep_samples;
    size_t n_add_src;
    size_t n_add_rep;
    size_t n_pop;
    uint64_t timed_srcs;
    uint64_t total_lost;
    uint64_t lost_recovered;
    uint64_t total_popped;
    uint64_t verified_checks;
    uint64_t reorder_inversions;
    int rc;
};

static void m2_mt_worker_run(void* raw_arg) {
    M2MtWorkerCtx* ctx = static_cast<M2MtWorkerCtx*>(raw_arg);
    const CliConfig& cfg = *ctx->cfg;
    const uint32_t spt = ctx->streams_per_thread;
    const uint32_t total_srcs = ctx->per_pass_srcs;
    const size_t pkt_bytes = static_cast<size_t>(cfg.s);
    const size_t wire_bytes_len = pkt_bytes + 8u;
    const size_t wire_slot_stride = (wire_bytes_len + 63u) & ~size_t{63u};
    const uint32_t jitter = (cfg.reorder > 32u) ? 32u : cfg.reorder;
    const uint32_t rep_every = (cfg.loss_pct >= 25u) ? 3u :
                               (cfg.loss_pct >= 15u) ? 5u :
                               (cfg.loss_pct >= 10u) ? 7u : 12u;
    const size_t max_events_per_stream = static_cast<size_t>(total_srcs) + static_cast<size_t>(ctx->max_repairs);

    size_t total_enc_ws = 0u, total_dec_ws = 0u, src_pool_bytes = 0u, flags_bytes = 0u;
    size_t total_events_cap = 0u, total_rep_slots = 0u, rep_pool_bytes = 0u, pop_pool_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(spt), ctx->enc_ws_bytes, &total_enc_ws) ||
        !checked_mul_sz(static_cast<size_t>(spt), ctx->dec_ws_bytes, &total_dec_ws) ||
        !checked_mul_sz(static_cast<size_t>(total_srcs), pkt_bytes, &src_pool_bytes) ||
        !checked_mul_sz(static_cast<size_t>(spt), static_cast<size_t>(total_srcs), &flags_bytes) ||
        !checked_mul_sz(static_cast<size_t>(spt), max_events_per_stream, &total_events_cap) ||
        !checked_mul_sz(static_cast<size_t>(spt), static_cast<size_t>(ctx->max_repairs), &total_rep_slots) ||
        !checked_mul_sz(total_rep_slots, wire_slot_stride, &rep_pool_bytes) ||
        !checked_mul_sz(flags_bytes, pkt_bytes, &pop_pool_bytes)) {
        ctx->rc = 2;
        spin_barrier_abort(ctx->barrier);
        return;
    }

    uint8_t* enc_ws_all = alloc_aligned_64(total_enc_ws);
    uint8_t* dec_ws_all = alloc_aligned_64(total_dec_ws);
    uint8_t* src_pool = alloc_aligned_64(src_pool_bytes);
    uint8_t* rep_pool = alloc_aligned_64(rep_pool_bytes);
    uint8_t* pop_pool = alloc_aligned_64(pop_pool_bytes);
    uint8_t* scratch_pop = alloc_aligned_64(pkt_bytes + 64u);
    uint8_t* lost_all = static_cast<uint8_t*>(std::calloc(flags_bytes, 1u));
    uint8_t* rec_all = static_cast<uint8_t*>(std::calloc(flags_bytes, 1u));
    M2DecEvent* events_all = static_cast<M2DecEvent*>(std::calloc(total_events_cap, sizeof(M2DecEvent)));
    M2PopRecord* pop_recs = static_cast<M2PopRecord*>(std::calloc(flags_bytes, sizeof(M2PopRecord)));

    if (!enc_ws_all || !dec_ws_all || !src_pool || !rep_pool || !pop_pool ||
        !scratch_pop || !lost_all || !rec_all || !events_all || !pop_recs) {
        ctx->rc = 1;
        spin_barrier_abort(ctx->barrier);
        free_aligned_64(enc_ws_all); free_aligned_64(dec_ws_all); free_aligned_64(src_pool);
        free_aligned_64(rep_pool); free_aligned_64(pop_pool); free_aligned_64(scratch_pop);
        std::free(lost_all); std::free(rec_all); std::free(events_all); std::free(pop_recs);
        return;
    }

    const uint64_t tid_salt = static_cast<uint64_t>(ctx->tid) * UINT64_C(0xD1B54A32D192ED03);
    for (uint32_t i = 0u; i < total_srcs; ++i) {
        fill_seq_unique_packet(src_pool + static_cast<size_t>(i) * pkt_bytes, pkt_bytes, cfg.seed ^ tid_salt, i);
    }

    serval_encoder_t* encs[kColdStreamsPerThread]{};
    serval_decoder_t* decs[kColdStreamsPerThread]{};
    int rc = 0;
    for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
        serval_stream_params_t eo = ctx->params;
        const uint64_t st_seed = (cfg.seed ^ UINT64_C(0x1111) ^ tid_salt) +
                                 static_cast<uint64_t>(st_i) * UINT64_C(0x94D049BB133111EB);
        make_code_seed(eo.code_seed, st_seed);
        if (b_encoder_create(&eo, ctx->dec_limits.isa,
                                  enc_ws_all + static_cast<size_t>(st_i) * ctx->enc_ws_bytes,
                                  ctx->enc_ws_bytes, &encs[st_i]) != SERVAL_OK ||
            b_decoder_create(&eo, &ctx->dec_limits,
                                  dec_ws_all + static_cast<size_t>(st_i) * ctx->dec_ws_bytes,
                                  ctx->dec_ws_bytes, &decs[st_i]) != SERVAL_OK) {
            rc = 1;
            break;
        }
    }
    if (rc != 0) {
        spin_barrier_abort(ctx->barrier);
    }

    ReorderItem reorder_bufs[kColdStreamsPerThread][32]{};
    uint32_t reorder_cnts[kColdStreamsPerThread]{};
    uint64_t rng_loss[kColdStreamsPerThread]{};
    uint64_t rng_reord[kColdStreamsPerThread]{};
    uint64_t repair_ords[kColdStreamsPerThread]{};
    uint32_t lost_since_rep[kColdStreamsPerThread]{};
    uint32_t st_total_lost[kColdStreamsPerThread]{};
    uint32_t st_lost_rec[kColdStreamsPerThread]{};
    uint32_t st_popped[kColdStreamsPerThread]{};
    uint64_t st_max_deliv[kColdStreamsPerThread]{};
    bool st_has_deliv[kColdStreamsPerThread]{};
    size_t st_ev_cnt[kColdStreamsPerThread]{};
    uint64_t st_exp_popped[kColdStreamsPerThread]{};

    for (uint32_t pass_idx = 0u; rc == 0 && pass_idx < ctx->warmup_passes + ctx->timed_passes; ++pass_idx) {
        const bool is_timed = (pass_idx >= ctx->warmup_passes);

        // -------------------------------------------------------------------
        // Phase A (UNTIMED): Pre-generate source+repair wire stream, loss mask,
        // and exact per-stream decoder event schedule, then reset decoders!
        // -------------------------------------------------------------------
        std::memset(lost_all, 0, flags_bytes);
        std::memset(rec_all, 0, flags_bytes);
        uint32_t next_rep_slot = 0u;
        uint64_t pass_reord_inv = 0u;

        for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
            const uint64_t ep_id = static_cast<uint64_t>(pass_idx) * static_cast<uint64_t>(spt) + st_i + 1u;
            if (b_encoder_reset(encs[st_i], ep_id) != SERVAL_OK ||
                b_decoder_reset(decs[st_i], ep_id) != SERVAL_OK) {
                rc = 1;
                break;
            }
            reorder_cnts[st_i] = 0u;
            repair_ords[st_i] = 0u;
            lost_since_rep[st_i] = 0u;
            st_total_lost[st_i] = 0u;
            st_lost_rec[st_i] = 0u;
            st_popped[st_i] = 0u;
            st_exp_popped[st_i] = 0u;
            st_max_deliv[st_i] = 0u;
            st_has_deliv[st_i] = false;
            st_ev_cnt[st_i] = 0u;
            const uint64_t ps = (cfg.seed ^ tid_salt) + ep_id * UINT64_C(0x9E3779B97F4A7C15);
            rng_loss[st_i] = ps ^ UINT64_C(0xCAFEBABE12345678);
            rng_reord[st_i] = ps ^ UINT64_C(0xD00DFEED87654321);
        }
        if (rc != 0) { spin_barrier_abort(ctx->barrier); break; }

        auto pregen_drain = [&](uint32_t st_i, uint32_t* out_cnt) -> bool {
            uint32_t cnt = 0u;
            uint8_t* lf = lost_all + static_cast<size_t>(st_i) * total_srcs;
            uint8_t* rf = rec_all + static_cast<size_t>(st_i) * total_srcs;
            for (;;) {
                serval_packet_t pkt{};
                const serval_status_t pst = b_decoder_pop_recovered(decs[st_i], scratch_pop, pkt_bytes, &pkt);
                if (pst == SERVAL_EMPTY) {
                    if (out_cnt) *out_cnt = cnt;
                    return true;
                }
                if (pst != SERVAL_OK || pkt.seq >= total_srcs || pkt.bytes != pkt_bytes || rf[pkt.seq] != 0u) {
                    return false;
                }
                rf[pkt.seq] = 1u;
                ++st_exp_popped[st_i];
                if (lf[pkt.seq] != 0u) ++st_lost_rec[st_i];
                ++cnt;
            }
        };

        auto pregen_src = [&](uint32_t st_i, uint64_t dseq) -> bool {
            if (st_has_deliv[st_i] && dseq < st_max_deliv[st_i]) ++pass_reord_inv;
            if (!st_has_deliv[st_i] || dseq > st_max_deliv[st_i]) {
                st_max_deliv[st_i] = dseq;
                st_has_deliv[st_i] = true;
            }
            if (st_ev_cnt[st_i] >= max_events_per_stream) return false;

            const uint8_t* ptr = src_pool + static_cast<size_t>(dseq) * pkt_bytes;
            uint8_t* rf = rec_all + static_cast<size_t>(st_i) * total_srcs;
            serval_status_t dst = SERVAL_DRAIN;
            for (uint32_t tries = 0u; tries < 64u; ++tries) {
                dst = b_decoder_add_source(decs[st_i], dseq, ptr, pkt_bytes, SERVAL_HIGH);
                if (dst != SERVAL_DRAIN) break;
                uint32_t dr = 0u;
                if (!pregen_drain(st_i, &dr) || dr == 0u) return false;
            }
            if ((dst == SERVAL_DUPLICATE && rf[dseq] == 0u) ||
                (dst != SERVAL_OK && dst != SERVAL_DUPLICATE)) {
                return false;
            }
            M2DecEvent* ev_arr = events_all + static_cast<size_t>(st_i) * max_events_per_stream;
            ev_arr[st_ev_cnt[st_i]++] = M2DecEvent{static_cast<uint32_t>(dseq), 0u, static_cast<int32_t>(dst)};
            return pregen_drain(st_i, nullptr);
        };

        auto pregen_rep = [&](uint32_t st_i, uint32_t newest_seq) -> bool {
            if (next_rep_slot >= total_rep_slots || st_ev_cnt[st_i] >= max_events_per_stream) return false;
            const uint32_t rslot = next_rep_slot++;
            uint8_t* wdst = rep_pool + static_cast<size_t>(rslot) * wire_slot_stride;
            const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
            serval_frame_t frame{};
            if (b_encoder_emit_repair(encs[st_i], &req, wdst, wire_slot_stride, &frame) != SERVAL_OK ||
                frame.bytes != wire_bytes_len) {
                return false;
            }

            serval_status_t rst = SERVAL_DRAIN;
            for (uint32_t tries = 0u; tries < 64u; ++tries) {
                rst = b_decoder_add_repair(decs[st_i], static_cast<uint64_t>(newest_seq) + 1u, wdst, wire_bytes_len);
                if (rst != SERVAL_DRAIN) break;
                uint32_t dr = 0u;
                if (!pregen_drain(st_i, &dr) || dr == 0u) return false;
            }
            if (rst != SERVAL_OK && rst != SERVAL_DEPENDENT && rst != SERVAL_DEFERRED) return false;
            M2DecEvent* ev_arr = events_all + static_cast<size_t>(st_i) * max_events_per_stream;
            ev_arr[st_ev_cnt[st_i]++] = M2DecEvent{newest_seq, rslot + 1u, static_cast<int32_t>(rst)};
            return pregen_drain(st_i, nullptr);
        };

        for (uint32_t st_i = 0u; rc == 0 && st_i < spt; ++st_i) {
            for (uint32_t seq = 0u; seq < total_srcs; ++seq) {
                const uint8_t* ptr = src_pool + static_cast<size_t>(seq) * pkt_bytes;
                if (b_encoder_add_source(encs[st_i], seq, ptr, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
                    rc = 1;
                    break;
                }
                if (jitter > 0u) {
                    while (reorder_cnts[st_i] > 0u) {
                        uint32_t oldest = 0u;
                        for (uint32_t k = 1u; k < reorder_cnts[st_i]; ++k) {
                            if (reorder_bufs[st_i][k].seq < reorder_bufs[st_i][oldest].seq) oldest = k;
                        }
                        if ((seq - reorder_bufs[st_i][oldest].seq) >= jitter) {
                            const uint64_t dseq = reorder_bufs[st_i][oldest].seq;
                            reorder_bufs[st_i][oldest] = reorder_bufs[st_i][--reorder_cnts[st_i]];
                            if (!pregen_src(st_i, dseq)) { rc = 1; break; }
                        } else {
                            break;
                        }
                    }
                    if (rc != 0) break;
                }
                const bool is_lost = (seq + 16u < total_srcs) &&
                                     ((splitmix64_next(&rng_loss[st_i]) % 100u) < cfg.loss_pct);
                if (is_lost) {
                    lost_all[static_cast<size_t>(st_i) * total_srcs + seq] = 1u;
                    ++st_total_lost[st_i];
                    ++lost_since_rep[st_i];
                } else if (jitter == 0u) {
                    if (!pregen_src(st_i, seq)) { rc = 1; break; }
                } else {
                    reorder_bufs[st_i][reorder_cnts[st_i]++].seq = seq;
                    if (reorder_cnts[st_i] == jitter ||
                        (reorder_cnts[st_i] >= 2u && (splitmix64_next(&rng_reord[st_i]) & 1u) != 0u)) {
                        const uint32_t pick = static_cast<uint32_t>(splitmix64_next(&rng_reord[st_i]) % reorder_cnts[st_i]);
                        const uint64_t dseq = reorder_bufs[st_i][pick].seq;
                        reorder_bufs[st_i][pick] = reorder_bufs[st_i][--reorder_cnts[st_i]];
                        if (!pregen_src(st_i, dseq)) { rc = 1; break; }
                    }
                }
                const bool high_loss = (cfg.loss_pct > 25u);
                const bool emit_now = high_loss ? (lost_since_rep[st_i] > 0u)
                                                : ((((seq + 1u) % rep_every) == 0u) || (lost_since_rep[st_i] >= 4u));
                if (emit_now) {
                    const uint32_t bursts = high_loss
                        ? (lost_since_rep[st_i] + (((seq + 1u) % 16u == 0u) ? 1u : 0u))
                        : ((lost_since_rep[st_i] >= 4u) ? 2u : 1u);
                    for (uint32_t b = 0u; b < bursts && repair_ords[st_i] < ctx->max_repairs; ++b) {
                        if (!pregen_rep(st_i, seq)) { rc = 1; break; }
                        ++repair_ords[st_i];
                    }
                    if (rc != 0) break;
                    lost_since_rep[st_i] = 0u;
                }
            }
            while (rc == 0 && reorder_cnts[st_i] > 0u) {
                uint32_t oldest = 0u;
                for (uint32_t k = 1u; k < reorder_cnts[st_i]; ++k) {
                    if (reorder_bufs[st_i][k].seq < reorder_bufs[st_i][oldest].seq) oldest = k;
                }
                const uint64_t dseq = reorder_bufs[st_i][oldest].seq;
                reorder_bufs[st_i][oldest] = reorder_bufs[st_i][--reorder_cnts[st_i]];
                if (!pregen_src(st_i, dseq)) { rc = 1; break; }
            }
            const uint32_t max_tail_repairs = (cfg.w > 64u) ? (cfg.w + 16u) : 64u;
            for (uint32_t k = 0u; rc == 0 && st_lost_rec[st_i] < st_total_lost[st_i] &&
                                  k < max_tail_repairs && repair_ords[st_i] < ctx->max_repairs; ++k) {
                if (!pregen_rep(st_i, total_srcs - 1u)) { rc = 1; break; }
                ++repair_ords[st_i];
            }
            if (rc == 0 && st_lost_rec[st_i] != st_total_lost[st_i]) {
                rc = 1;
            }
        }

        // Reset all `spt` decoders UNTIMED right before the synchronized pure-decoder timed window!
        size_t max_ev_len = 0u;
        for (uint32_t st_i = 0u; rc == 0 && st_i < spt; ++st_i) {
            const uint64_t ep_id = static_cast<uint64_t>(pass_idx) * static_cast<uint64_t>(spt) + st_i + 1u;
            if (b_decoder_reset(decs[st_i], ep_id) != SERVAL_OK) {
                rc = 1;
                break;
            }
            st_lost_rec[st_i] = 0u;
            st_popped[st_i] = 0u;
            if (st_ev_cnt[st_i] > max_ev_len) max_ev_len = st_ev_cnt[st_i];
        }
        std::memset(rec_all, 0, flags_bytes);
        if (rc != 0) {
            spin_barrier_abort(ctx->barrier);
            break;
        }

        // -------------------------------------------------------------------
        // Phase B (TIMED): Pure decoder calls ONLY (add_source, add_repair,
        // pop_recovered) interleaved round-robin across `spt` stream workspaces!
        // Zero encoder calls, zero resets, zero PRNG, zero memcmp verification!
        // -------------------------------------------------------------------
        size_t pop_rec_cnt = 0u;
        uint64_t pass_dec_ns = 0u;
        if (!spin_barrier_wait(ctx->barrier)) {
            rc = 1;
            break;
        }

        auto timed_drain = [&](uint32_t st_i, uint32_t* out_cnt) -> bool {
            uint32_t cnt = 0u;
            for (;;) {
                uint8_t* pdst = (pop_rec_cnt < flags_bytes)
                    ? (pop_pool + pop_rec_cnt * pkt_bytes)
                    : scratch_pop;
                serval_packet_t pkt{};
                uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                if (!now_ns(&t0)) return false;
                const serval_status_t pst = b_decoder_pop_recovered(decs[st_i], pdst, pkt_bytes, &pkt);
                if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) return false;
                pass_dec_ns += dt;
                if (pst == SERVAL_EMPTY) {
                    if (out_cnt) *out_cnt = cnt;
                    return true;
                }
                if (pst != SERVAL_OK || pkt.seq >= total_srcs || pkt.bytes != pkt_bytes || pop_rec_cnt >= flags_bytes) {
                    return false;
                }
                if (is_timed) {
                    if (ctx->n_pop >= ctx->max_src_samples) return false;
                    ctx->pop_ns[ctx->n_pop++] = static_cast<double>(dt);
                }
                pop_recs[pop_rec_cnt++] = M2PopRecord{st_i, static_cast<uint32_t>(pkt.seq)};
                ++cnt;
            }
        };

        for (size_t ev_i = 0u; rc == 0 && ev_i < max_ev_len; ++ev_i) {
            for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
                if (ev_i >= st_ev_cnt[st_i]) continue;
                const M2DecEvent ev = events_all[static_cast<size_t>(st_i) * max_events_per_stream + ev_i];
                if (ev.rep_slot_plus1 == 0u) {
                    const uint8_t* ptr = src_pool + static_cast<size_t>(ev.seq_or_newest) * pkt_bytes;
                    uint64_t call_dt = 0u;
                    serval_status_t dst = SERVAL_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u; ++tries) {
                        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                        if (!now_ns(&t0)) { rc = 1; break; }
                        dst = b_decoder_add_source(decs[st_i], ev.seq_or_newest, ptr, pkt_bytes, SERVAL_HIGH);
                        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
                        pass_dec_ns += dt;
                        call_dt += dt;
                        if (dst != SERVAL_DRAIN) break;
                        uint32_t dr = 0u;
                        if (!timed_drain(st_i, &dr) || dr == 0u) { rc = 1; break; }
                    }
                    if (rc != 0 || dst != static_cast<serval_status_t>(ev.exp_status)) { rc = 1; break; }
                    if (is_timed) {
                        if (ctx->n_add_src >= ctx->max_src_samples) { rc = 1; break; }
                        ctx->add_src_ns[ctx->n_add_src++] = static_cast<double>(call_dt);
                    }
                    if (!timed_drain(st_i, nullptr)) { rc = 1; break; }
                } else {
                    const uint8_t* wptr = rep_pool + static_cast<size_t>(ev.rep_slot_plus1 - 1u) * wire_slot_stride;
                    uint64_t call_dt = 0u;
                    serval_status_t rst = SERVAL_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u; ++tries) {
                        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                        if (!now_ns(&t0)) { rc = 1; break; }
                        rst = b_decoder_add_repair(decs[st_i], static_cast<uint64_t>(ev.seq_or_newest) + 1u, wptr, wire_bytes_len);
                        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
                        pass_dec_ns += dt;
                        call_dt += dt;
                        if (rst != SERVAL_DRAIN) break;
                        uint32_t dr = 0u;
                        if (!timed_drain(st_i, &dr) || dr == 0u) { rc = 1; break; }
                    }
                    if (rc != 0 || rst != static_cast<serval_status_t>(ev.exp_status)) {
                        rc = 1;
                        break;
                    }
                    if (is_timed) {
                        if (ctx->n_add_rep >= ctx->max_rep_samples) { rc = 1; break; }
                        ctx->add_rep_ns[ctx->n_add_rep++] = static_cast<double>(call_dt);
                    }
                    if (!timed_drain(st_i, nullptr)) { rc = 1; break; }
                }
            }
        }

        if (rc == 0 && is_timed) {
            ctx->pass_dec_ns[pass_idx - ctx->warmup_passes] = pass_dec_ns;
        }

        if (rc != 0) {
            spin_barrier_abort(ctx->barrier);
            break;
        }
        if (!spin_barrier_wait(ctx->barrier)) {
            rc = 1;
            break;
        }

        // -------------------------------------------------------------------
        // Phase C (UNTIMED): Bit-exact post-decode verification outside timed window!
        // -------------------------------------------------------------------
        for (size_t k = 0u; k < pop_rec_cnt; ++k) {
            const uint32_t st_i = pop_recs[k].st_i;
            const uint32_t pseq = pop_recs[k].seq;
            uint8_t* lf = lost_all + static_cast<size_t>(st_i) * total_srcs;
            uint8_t* rf = rec_all + static_cast<size_t>(st_i) * total_srcs;
            if (pseq >= total_srcs || rf[pseq] != 0u) {
                rc = 1;
                break;
            }
            rf[pseq] = 1u;
            ++st_popped[st_i];
            if (lf[pseq] != 0u) ++st_lost_rec[st_i];
            if (cfg.verify) {
                const uint8_t* got_p = pop_pool + k * pkt_bytes;
                const uint8_t* exp_p = src_pool + static_cast<size_t>(pseq) * pkt_bytes;
                if (std::memcmp(got_p, exp_p, pkt_bytes) != 0) {
                    rc = 1;
                    break;
                }
                if (is_timed) ++ctx->verified_checks;
            }
        }
        for (uint32_t st_i = 0u; rc == 0 && st_i < spt; ++st_i) {
            if (st_lost_rec[st_i] != st_total_lost[st_i] || st_popped[st_i] != st_exp_popped[st_i]) {
                rc = 1;
                break;
            }
            if (is_timed) {
                ctx->timed_srcs += total_srcs;
                ctx->total_lost += st_total_lost[st_i];
                ctx->lost_recovered += st_lost_rec[st_i];
                ctx->total_popped += st_popped[st_i];
            }
        }
        if (rc == 0 && is_timed) {
            ctx->reorder_inversions += pass_reord_inv;
        }
        if (rc != 0) {
            spin_barrier_abort(ctx->barrier);
            break;
        }
    }

    // Post-timing 1-loss probe if --loss 0 & verify enabled
    if (rc == 0 && cfg.verify && ctx->total_lost == 0u && ctx->verified_checks == 0u) {
        const uint32_t probe_n = (cfg.w < 16u) ? cfg.w : 16u;
        if (b_encoder_reset(encs[0], 777u) != SERVAL_OK ||
            b_decoder_reset(decs[0], 777u) != SERVAL_OK) {
            rc = 1;
        } else {
            for (uint32_t i = 0u; rc == 0 && i < probe_n; ++i) {
                const uint8_t* ptr = src_pool + static_cast<size_t>(i) * pkt_bytes;
                if (b_encoder_add_source(encs[0], i, ptr, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) { rc = 1; break; }
                if (i > 0u && b_decoder_add_source(decs[0], i, ptr, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) { rc = 1; break; }
            }
            const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
            serval_frame_t frame{};
            serval_packet_t pkt{};
            if (rc == 0 &&
                (b_encoder_emit_repair(encs[0], &req, rep_pool, wire_slot_stride, &frame) != SERVAL_OK ||
                 b_decoder_add_repair(decs[0], frame.end, rep_pool, frame.bytes) != SERVAL_OK ||
                 b_decoder_pop_recovered(decs[0], scratch_pop, pkt_bytes, &pkt) != SERVAL_OK ||
                 pkt.seq != 0u || pkt.bytes != pkt_bytes ||
                 std::memcmp(scratch_pop, src_pool, pkt_bytes) != 0)) {
                rc = 1;
            } else if (rc == 0) {
                ctx->verified_checks = 1u;
            }
        }
    }

    for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
        if (encs[st_i] != nullptr) serval_encoder_destroy(encs[st_i]);
        if (decs[st_i] != nullptr) serval_decoder_destroy(decs[st_i]);
    }
    free_aligned_64(enc_ws_all); free_aligned_64(dec_ws_all); free_aligned_64(src_pool);
    free_aligned_64(rep_pool); free_aligned_64(pop_pool); free_aligned_64(scratch_pop);
    std::free(lost_all); std::free(rec_all); std::free(events_all); std::free(pop_recs);
    ctx->rc = rc;
}

static int run_sweep_m2_mt_cold(const CliConfig& cfg,
                                const serval_stream_params_t& params,
                                const serval_decoder_limits_t& dec_limits,
                                size_t enc_ws_bytes,
                                size_t dec_ws_bytes) {
    const uint32_t spt = cfg.cold ? kColdStreamsPerThread : 1u;
    const char* cache_regime = cfg.cold ? "Cold_SFU_32x" : "L1_L2_warm";
    const uint32_t warmup_passes = cfg.smoke ? 0u : (cfg.warmup_set ? cfg.warmup : 0u);
    const uint32_t timed_passes = cfg.smoke ? 1u : (cfg.reps_set ? cfg.reps : 1u);
    const uint32_t per_pass_srcs = cfg.smoke ? (cfg.w + 128u) : (cfg.cold ? (cfg.w + 128u) : (cfg.w * 4u));
    const uint32_t max_repairs = (cfg.loss_pct > 25u ? (per_pass_srcs * 2u) : per_pass_srcs) + 128u;
    const size_t pkt_bytes = static_cast<size_t>(cfg.s);

    size_t per_stream_srcs = 0u, per_stream_reps = 0u;
    size_t worker_max_srcs = 0u, worker_max_reps = 0u;
    size_t total_max_srcs = 0u, total_max_reps = 0u, total_pass_slots = 0u;
    if (!checked_mul_sz(static_cast<size_t>(timed_passes), static_cast<size_t>(per_pass_srcs), &per_stream_srcs) ||
        !checked_mul_sz(static_cast<size_t>(timed_passes), static_cast<size_t>(max_repairs), &per_stream_reps) ||
        !checked_mul_sz(per_stream_srcs, static_cast<size_t>(spt), &worker_max_srcs) ||
        !checked_mul_sz(per_stream_reps, static_cast<size_t>(spt), &worker_max_reps) ||
        !checked_mul_sz(worker_max_srcs, static_cast<size_t>(cfg.threads), &total_max_srcs) ||
        !checked_mul_sz(worker_max_reps, static_cast<size_t>(cfg.threads), &total_max_reps) ||
        !checked_mul_sz(static_cast<size_t>(timed_passes), static_cast<size_t>(cfg.threads), &total_pass_slots)) {
        std::fprintf(stderr, "[ERROR] m2 mt/cold sample size overflow\n");
        return 2;
    }

    double* all_src = static_cast<double*>(std::calloc(total_max_srcs, sizeof(double)));
    double* all_rep = static_cast<double*>(std::calloc(total_max_reps, sizeof(double)));
    double* all_pop = static_cast<double*>(std::calloc(total_max_srcs, sizeof(double)));
    uint64_t* all_pass_dec_ns = static_cast<uint64_t*>(std::calloc(total_pass_slots, sizeof(uint64_t)));
    M2MtWorkerCtx* ctxs = static_cast<M2MtWorkerCtx*>(std::calloc(cfg.threads, sizeof(M2MtWorkerCtx)));
    if (!all_src || !all_rep || !all_pop || !all_pass_dec_ns || !ctxs) {
        std::free(all_src); std::free(all_rep); std::free(all_pop);
        std::free(all_pass_dec_ns); std::free(ctxs);
        return 1;
    }

    SimpleSpinBarrier barrier{};
    spin_barrier_init(&barrier, cfg.threads);
    for (uint32_t t = 0u; t < cfg.threads; ++t) {
        ctxs[t].cfg = &cfg;
        ctxs[t].params = params;
        ctxs[t].dec_limits = dec_limits;
        ctxs[t].enc_ws_bytes = enc_ws_bytes;
        ctxs[t].dec_ws_bytes = dec_ws_bytes;
        ctxs[t].tid = t;
        ctxs[t].streams_per_thread = spt;
        ctxs[t].warmup_passes = warmup_passes;
        ctxs[t].timed_passes = timed_passes;
        ctxs[t].per_pass_srcs = per_pass_srcs;
        ctxs[t].max_repairs = max_repairs;
        ctxs[t].barrier = &barrier;
        ctxs[t].add_src_ns = all_src + static_cast<size_t>(t) * worker_max_srcs;
        ctxs[t].add_rep_ns = all_rep + static_cast<size_t>(t) * worker_max_reps;
        ctxs[t].pop_ns = all_pop + static_cast<size_t>(t) * worker_max_srcs;
        ctxs[t].pass_dec_ns = all_pass_dec_ns + static_cast<size_t>(t) * timed_passes;
        ctxs[t].max_src_samples = worker_max_srcs;
        ctxs[t].max_rep_samples = worker_max_reps;
    }

    int rc = run_worker_pool(cfg.threads, m2_mt_worker_run, ctxs, sizeof(M2MtWorkerCtx), &barrier) ? 0 : 1;

    size_t m_src = 0u, m_rep = 0u, m_pop = 0u;
    uint64_t tot_srcs = 0u, tot_lost = 0u, tot_rec = 0u, tot_pop = 0u, tot_ver = 0u, tot_reord_inv = 0u;
    for (uint32_t t = 0u; t < cfg.threads; ++t) {
        if (ctxs[t].rc != 0) rc = ctxs[t].rc;
        if (t > 0u) {
            if (ctxs[t].n_add_src > 0u) std::memmove(all_src + m_src, ctxs[t].add_src_ns, ctxs[t].n_add_src * sizeof(double));
            if (ctxs[t].n_add_rep > 0u) std::memmove(all_rep + m_rep, ctxs[t].add_rep_ns, ctxs[t].n_add_rep * sizeof(double));
            if (ctxs[t].n_pop > 0u) std::memmove(all_pop + m_pop, ctxs[t].pop_ns, ctxs[t].n_pop * sizeof(double));
        }
        m_src += ctxs[t].n_add_src;
        m_rep += ctxs[t].n_add_rep;
        m_pop += ctxs[t].n_pop;
        tot_srcs += ctxs[t].timed_srcs;
        tot_lost += ctxs[t].total_lost;
        tot_rec += ctxs[t].lost_recovered;
        tot_pop += ctxs[t].total_popped;
        tot_ver += ctxs[t].verified_checks;
        tot_reord_inv += ctxs[t].reorder_inversions;
    }

    uint64_t sync_dec_ns = 0u;
    for (uint32_t p = 0u; p < timed_passes; ++p) {
        uint64_t pass_max_ns = 0u;
        for (uint32_t t = 0u; t < cfg.threads; ++t) {
            if (ctxs[t].pass_dec_ns[p] > pass_max_ns) {
                pass_max_ns = ctxs[t].pass_dec_ns[p];
            }
        }
        sync_dec_ns += pass_max_ns;
    }

    if (rc == 0) {
        const DistStats s_add = compute_stats(all_src, m_src);
        const DistStats s_rep = compute_stats(all_rep, m_rep);
        const DistStats s_pop = compute_stats(all_pop, m_pop);
        const double total_payload_bytes = static_cast<double>(tot_srcs) * static_cast<double>(pkt_bytes);
        const double dec_gbs = (sync_dec_ns > 0u) ? (total_payload_bytes / static_cast<double>(sync_dec_ns)) : 0.0;
        const uint32_t verified_flag =
            (cfg.verify && tot_rec == tot_lost && tot_ver >= tot_lost && tot_ver > 0u) ? 1u : 0u;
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
            "bench_serval suite=m2 isa=%s W=%u S=%u loss=%u reorder=%u threads=%u cache_regime=%s streams_per_thread=%u reorder_inversions=%llu "
            "enc_ws=%zu dec_ws=%zu lost=%llu lost_recovered=%llu lost_unrecovered=0 popped=%llu "
            "add_src_n=%zu add_rep_n=%zu pop_n=%zu "
            "add_src_p10_ns=%s add_src_p50_ns=%s add_src_p90_ns=%s add_src_p99_ns=%s "
            "add_rep_p10_ns=%s add_rep_p50_ns=%s add_rep_p90_ns=%s add_rep_p99_ns=%s "
            "pop_p50_ns=%s pop_p99_ns=%s dec_gbs=%.4f verified=%u\n",
            cfg.isa_name, cfg.w, cfg.s, cfg.loss_pct, cfg.reorder, cfg.threads, cache_regime, spt,
            static_cast<unsigned long long>(tot_reord_inv),
            enc_ws_bytes, dec_ws_bytes,
            static_cast<unsigned long long>(tot_lost),
            static_cast<unsigned long long>(tot_rec),
            static_cast<unsigned long long>(tot_pop),
            m_src, m_rep, m_pop,
            add_p10_s, add_p50_s, add_p90_s, add_p99_s,
            rep_p10_s, rep_p50_s, rep_p90_s, rep_p99_s,
            pop_p50_s, pop_p99_s, dec_gbs, verified_flag);
    }

    std::free(all_src); std::free(all_rep); std::free(all_pop);
    std::free(all_pass_dec_ns); std::free(ctxs);
    return rc;
}

static bool is_wave4_only_r4_window(uint32_t w) {
    return (w == 256u || w == 512u || w == 2048u);
}

static int run_sweep_m2(const CliConfig& cfg) {
    if (cfg.s < 4u || (cfg.s % 4u) != 0u) {
        std::fprintf(stderr, "[ERROR] m2 requires --s >= 4 and multiple of 4 (got %u)\n", cfg.s);
        return 2;
    }
    if (g_bapi.is_legacy && is_wave4_only_r4_window(cfg.w)) {
        std::fprintf(stderr,
                     "[ERROR] m2 legacy pre-SERVAL_1.0 ABI has no rolling R4 profile for --w %u "
                     "(supported legacy rolling windows: 64|128|1024|4096|8192|16384)\n",
                     cfg.w);
        return 2;
    }

    serval_stream_params_t params{};
    serval_decoder_limits_t dec_limits{};
    serval_plan_t plan{};
    serval_stream_params_default(&params);
    serval_decoder_limits_default(&dec_limits);
    params.window_packets = cfg.w;
    params.max_packet_bytes = cfg.s;
    params.mode = SERVAL_MODE_AUTO;
    params.framing = SERVAL_FIXED_SIZE;
    params.epoch = 1u;
    make_code_seed(params.code_seed, cfg.seed ^ UINT64_C(0x1111));

    dec_limits.isa = static_cast<serval_isa_t>(cfg.isa);
    if (cfg.loss_pct > 25u) {
        dec_limits.max_active_erasures = cfg.w;
    }
    if (cfg.reorder > 0u) {
        dec_limits.reorder_packets = (cfg.reorder < 32u) ? 32u : cfg.reorder;
    }

    const serval_status_t st = b_plan(&params, &dec_limits, &plan);
    if (st != SERVAL_OK) {
        std::fprintf(stderr, "[ERROR] m2 b_plan(W=%u,S=%u) failed: %d (%s)\n",
                     cfg.w, cfg.s, st, b_status_string(st));
        return 1;
    }
    const size_t enc_ws_bytes = plan.encoder_workspace_bytes;
    const size_t dec_ws_bytes = plan.decoder_workspace_bytes;
    if (cfg.threads > 1u || cfg.cold) {
        return run_sweep_m2_mt_cold(cfg, params, dec_limits, enc_ws_bytes, dec_ws_bytes);
    }

    const uint32_t warmup_passes = cfg.smoke ? 0u : (cfg.warmup_set ? cfg.warmup : 0u);
    const uint32_t timed_passes = cfg.smoke ? 1u : (cfg.reps_set ? cfg.reps : 1u);
    const uint32_t per_pass_srcs = cfg.smoke ? (cfg.w + 256u) : (cfg.w * 4u);
    const uint32_t total_srcs = per_pass_srcs;
    const size_t pkt_bytes = static_cast<size_t>(cfg.s);
    const uint32_t max_repairs = (cfg.loss_pct > 25u ? (per_pass_srcs * 2u) : per_pass_srcs) + 128u;
    size_t src_pool_bytes = 0u;
    size_t max_src_samples = 0u;
    size_t max_rep_samples = 0u;
    if (!checked_mul_sz(static_cast<size_t>(total_srcs), pkt_bytes, &src_pool_bytes) ||
        !checked_mul_sz(static_cast<size_t>(timed_passes), static_cast<size_t>(total_srcs), &max_src_samples) ||
        !checked_mul_sz(static_cast<size_t>(timed_passes), static_cast<size_t>(max_repairs), &max_rep_samples)) {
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
    double* add_src_ns = static_cast<double*>(std::calloc(max_src_samples, sizeof(double)));
    double* add_rep_ns = static_cast<double*>(std::calloc(max_rep_samples, sizeof(double)));
    double* pop_ns = static_cast<double*>(std::calloc(max_src_samples, sizeof(double)));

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

    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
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

    if (b_encoder_create(&params, dec_limits.isa, enc_ws, enc_ws_bytes, &enc) != SERVAL_OK ||
        b_decoder_create(&params, &dec_limits, dec_ws, dec_ws_bytes, &dec) != SERVAL_OK) {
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
            serval_packet_t pkt{};
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) {
                std::fprintf(stderr, "[ERROR] m2 clock_gettime failed\n");
                return false;
            }
            const serval_status_t pst = b_decoder_pop_recovered(
                dec, pop_buf, pkt_bytes, &pkt);
            const uint64_t out_seq = pkt.seq;
            const size_t out_bytes = pkt.bytes;
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) {
                std::fprintf(stderr, "[ERROR] m2 clock_gettime monotonic error\n");
                return false;
            }
            total_dec_ns += dt;
            if (pst == SERVAL_EMPTY) {
                if (out_drained_count != nullptr) *out_drained_count = drained_here;
                return true;
            }
            if (pst != SERVAL_OK) {
                std::fprintf(stderr, "[ERROR] m2 pop_recovered failed: %d (%s)\n",
                             pst, b_status_string(pst));
                return false;
            }
            if (n_pop >= max_src_samples) {
                std::fprintf(stderr, "[ERROR] m2 pop_ns sample capacity exceeded\n");
                return false;
            }
            pop_ns[n_pop++] = static_cast<double>(dt);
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
        serval_status_t dst = SERVAL_DRAIN;
        for (uint32_t tries = 0u; tries < 64u; ++tries) {
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) return false;
            dst = b_decoder_add_source(dec, seq, ptr, pkt_bytes, SERVAL_HIGH);
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) return false;
            total_dec_ns += dt;
            call_total_dt += dt;
            if (dst != SERVAL_DRAIN) {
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
        if (dst == SERVAL_DUPLICATE && rec_flags[seq] == 0u) {
            std::fprintf(stderr, "[ERROR] m2 unexpected DUPLICATE_PACKET for unpopped seq=%llu\n",
                         static_cast<unsigned long long>(seq));
            return false;
        }
        if (dst != SERVAL_OK && dst != SERVAL_DUPLICATE) {
            std::fprintf(stderr, "[ERROR] m2 add_source(seq=%llu) failed: %d (%s)\n",
                         static_cast<unsigned long long>(seq), dst, b_status_string(dst));
            return false;
        }
        if (n_add_src >= max_src_samples) {
            std::fprintf(stderr, "[ERROR] m2 add_src_ns sample capacity exceeded\n");
            return false;
        }
        add_src_ns[n_add_src++] = static_cast<double>(call_total_dt);
        return drain_recovered(nullptr);
    };

    auto feed_repair_to_dec = [&](uint64_t rord, uint64_t newest_seq,
                                  const uint8_t* buf, size_t len, bool record_sample) -> bool {
        uint64_t call_total_dt = 0u;
        serval_status_t rst = SERVAL_DRAIN;
        for (uint32_t tries = 0u; tries < 64u; ++tries) {
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) return false;
            rst = b_decoder_add_repair(dec, newest_seq + 1u, buf, len);
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) return false;
            total_dec_ns += dt;
            call_total_dt += dt;
            if (rst != SERVAL_DRAIN) {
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
        if (rst != SERVAL_OK && rst != SERVAL_DEPENDENT && rst != SERVAL_DEFERRED) {
            std::fprintf(stderr, "[ERROR] m2 add_repair(ord=%llu) failed: %d (%s)\n",
                         static_cast<unsigned long long>(rord), rst, b_status_string(rst));
            return false;
        }
        if (record_sample) {
            if (n_add_rep >= max_rep_samples) {
                std::fprintf(stderr, "[ERROR] m2 add_rep_ns sample capacity exceeded\n");
                return false;
            }
            add_rep_ns[n_add_rep++] = static_cast<double>(call_total_dt);
        }
        return drain_recovered(nullptr);
    };

    uint64_t accum_timed_dec_ns = 0u;
    uint64_t accum_timed_srcs = 0u;
    uint64_t accum_total_lost = 0u;
    uint64_t accum_lost_recovered = 0u;
    uint64_t accum_total_popped = 0u;
    uint64_t accum_verified_checks = 0u;
    for (uint32_t pass_idx = 0u; rc == 0 && pass_idx < warmup_passes + timed_passes; ++pass_idx) {
        const bool is_timed_pass = (pass_idx >= warmup_passes);
        if (pass_idx > 0u) {
            if (b_encoder_reset(enc, static_cast<uint64_t>(pass_idx) + 1u) != SERVAL_OK ||
                b_decoder_reset(dec, static_cast<uint64_t>(pass_idx) + 1u) != SERVAL_OK) {
                std::fprintf(stderr, "[ERROR] m2 pass reset failed\n");
                rc = 1;
                break;
            }
            std::memset(lost_flags, 0, total_srcs);
            std::memset(rec_flags, 0, total_srcs);
        }
        total_dec_ns = 0u;
        total_lost = 0u;
        lost_recovered = 0u;
        total_popped = 0u;
        verified_checks = 0u;
        max_delivered_seq = 0u;
        has_delivered_src = false;
        delivered_sources = 0u;
        reorder_cnt = 0u;
        repair_ord = 0u;
        lost_since_repair = 0u;
        if (!is_timed_pass) {
            n_add_src = 0u;
            n_add_rep = 0u;
            n_pop = 0u;
            reorder_inversions = 0u;
        }
        rng_loss = (cfg.seed + pass_idx * UINT64_C(0x9E3779B97F4A7C15)) ^ UINT64_C(0xCAFEBABE12345678);
        rng_reord = (cfg.seed + pass_idx * UINT64_C(0x9E3779B97F4A7C15)) ^ UINT64_C(0xD00DFEED87654321);
        for (uint32_t seq = 0u; seq < total_srcs; ++seq) {
            const uint8_t* ptr = src_pool + static_cast<size_t>(seq) * pkt_bytes;
            if (b_encoder_add_source(enc, seq, ptr, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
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

            // 3. Emit repair on cadence (or catch-up repairs matching high-loss erasure rate)
            const bool high_loss = (cfg.loss_pct > 25u);
            const bool emit_now = high_loss ? (lost_since_repair > 0u)
                                            : ((((seq + 1u) % rep_every) == 0u) || (lost_since_repair >= 4u));
            if (emit_now) {
                const uint32_t bursts = high_loss ? (lost_since_repair + (((seq + 1u) % 16u == 0u) ? 1u : 0u))
                                                  : ((lost_since_repair >= 4u) ? 2u : 1u);
                for (uint32_t b = 0u; b < bursts && repair_ord < max_repairs; ++b) {
                    const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
                    serval_frame_t frame{};
                    if (b_encoder_emit_repair(enc, &req, wire_buf, pkt_bytes + 64u, &frame) != SERVAL_OK ||
                        frame.bytes != pkt_bytes + 8u) {
                        std::fprintf(stderr, "[ERROR] m2 emit_repair failed at ord=%llu\n",
                                     static_cast<unsigned long long>(repair_ord));
                        rc = 1;
                        break;
                    }
                    if (!feed_repair_to_dec(repair_ord, seq, wire_buf, frame.bytes, true)) {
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
        const uint32_t max_tail_repairs = (cfg.w > 64u) ? (cfg.w + 16u) : 64u;
        for (uint32_t k = 0u; rc == 0 && lost_recovered < total_lost && k < max_tail_repairs && repair_ord < max_repairs; ++k) {
            const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
            serval_frame_t frame{};
            if (b_encoder_emit_repair(enc, &req, wire_buf, pkt_bytes + 64u, &frame) != SERVAL_OK ||
                frame.bytes != pkt_bytes + 8u) {
                std::fprintf(stderr, "[ERROR] m2 tail emit_repair failed at ord=%llu\n",
                             static_cast<unsigned long long>(repair_ord));
                rc = 1;
                break;
            }
            if (!feed_repair_to_dec(repair_ord, total_srcs - 1u, wire_buf, frame.bytes, true)) {
                rc = 1;
                break;
            }
            ++repair_ord;
        }
        if (rc == 0) {
            for (uint32_t s = 0u; s < total_srcs; ++s) {
                if (lost_flags[s] != 0u && rec_flags[s] == 0u) {
                    std::fprintf(stderr,
                                 "[ERROR] m2 unrecovered lost packets on pass %u: lost=%u lost_recovered=%u popped=%u\n",
                                 pass_idx, total_lost, lost_recovered, total_popped);
                    rc = 1;
                    break;
                }
            }
        }
        if (!is_timed_pass) {
            n_add_src = 0u;
            n_add_rep = 0u;
            n_pop = 0u;
            reorder_inversions = 0u;
        } else if (rc == 0) {
            accum_timed_dec_ns += total_dec_ns;
            accum_timed_srcs += total_srcs;
            accum_total_lost += total_lost;
            accum_lost_recovered += lost_recovered;
            accum_total_popped += total_popped;
            accum_verified_checks += verified_checks;
        }
    }
    total_dec_ns = accum_timed_dec_ns;
    total_lost = static_cast<uint32_t>(accum_total_lost);
    lost_recovered = static_cast<uint32_t>(accum_lost_recovered);
    total_popped = static_cast<uint32_t>(accum_total_popped);
    verified_checks = accum_verified_checks;

    // [SC0-R2-P0-2] When --loss 0 & verify enabled, perform an isolated post-timing 1-loss
    // recovery check so verified=1 ALWAYS proves >= 1 bit-exact memcmp!
    if (rc == 0 && cfg.verify && total_lost == 0u && verified_checks == 0u) {
        const uint32_t probe_n = (cfg.w < 16u) ? cfg.w : 16u;
        if (b_encoder_reset(enc, 777u) != SERVAL_OK ||
            b_decoder_reset(dec, 777u) != SERVAL_OK) {
            std::fprintf(stderr, "[ERROR] m2 0-loss verification probe reset failed\n");
            rc = 1;
        } else {
            for (uint32_t i = 0u; rc == 0 && i < probe_n; ++i) {
                const uint8_t* ptr = src_pool + static_cast<size_t>(i) * pkt_bytes;
                if (b_encoder_add_source(enc, i, ptr, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
                    rc = 1;
                    break;
                }
                if (i > 0u && b_decoder_add_source(dec, i, ptr, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
                    rc = 1;
                    break;
                }
            }
            const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
            serval_frame_t frame{};
            if (rc == 0 &&
                (b_encoder_emit_repair(enc, &req, wire_buf, pkt_bytes + 64u, &frame) != SERVAL_OK ||
                 frame.bytes != pkt_bytes + 8u ||
                 b_decoder_add_repair(dec, frame.end, wire_buf, frame.bytes) != SERVAL_OK)) {
                std::fprintf(stderr, "[ERROR] m2 0-loss verification probe repair failed\n");
                rc = 1;
            }
            if (rc == 0) {
                serval_packet_t pkt{};
                if (b_decoder_pop_recovered(dec, pop_buf, pkt_bytes, &pkt) != SERVAL_OK ||
                    pkt.seq != 0u || pkt.bytes != pkt_bytes ||
                    std::memcmp(pop_buf, src_pool, pkt_bytes) != 0) {
                    std::fprintf(stderr, "[ERROR] m2 0-loss verification probe recovery mismatch\n");
                    rc = 1;
                } else {
                    ++verified_checks;
                }
            }
        }
    }

    if (enc != nullptr) serval_encoder_destroy(enc);
    if (dec != nullptr) serval_decoder_destroy(dec);

    uint32_t lost_unrecovered = (total_lost > lost_recovered) ? (total_lost - lost_recovered) : 0u;
    if (rc == 0) {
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
        const double total_payload_bytes = static_cast<double>(accum_timed_srcs) * static_cast<double>(pkt_bytes);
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
            "bench_serval suite=m2 isa=%s W=%u S=%u loss=%u reorder=%u threads=1 cache_regime=L1_L2_warm streams_per_thread=1 reorder_inversions=%u "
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
// Independent Pure-Scalar Mathematical R4 Reference Verifier (P0-03)
//   Zero shared code with libserval, zero rolling DFT banks, zero moment-origin
//   shifts, zero delayed-pair FIFO, zero STL/COMDAT/.init_array.
// ============================================================================

struct RefR4Math {
    uint8_t gf8_exp[512];
    uint8_t gf8_log[256];
    uint16_t gf16_exp[131072];
    uint16_t gf16_log[65536];
};

static uint8_t ref_gf8_mul_slow(uint8_t a, uint8_t b) {
    uint8_t acc = 0u;
    uint8_t cur = a;
    for (int i = 0; i < 8; ++i) {
        if (((b >> i) & 1u) != 0u) acc = static_cast<uint8_t>(acc ^ cur);
        const bool hi = (cur & 0x80u) != 0u;
        cur = static_cast<uint8_t>(cur << 1u);
        if (hi) cur = static_cast<uint8_t>(cur ^ 0x1Du);
    }
    return acc;
}

static void ref_r4_init_tables(RefR4Math* m) {
    std::memset(m, 0, sizeof(*m));
    uint8_t cur8 = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        m->gf8_exp[i] = cur8;
        m->gf8_exp[i + 255u] = cur8;
        m->gf8_log[cur8] = static_cast<uint8_t>(i);
        cur8 = ref_gf8_mul_slow(cur8, 0x02u);
    }
    m->gf8_exp[510] = 1u;
    m->gf8_exp[511] = 0x02u;

    auto gf8_mul_t = [&](uint8_t a, uint8_t b) -> uint8_t {
        if (a == 0u || b == 0u) return 0u;
        return m->gf8_exp[static_cast<uint32_t>(m->gf8_log[a]) + static_cast<uint32_t>(m->gf8_log[b])];
    };
    auto gf16_mul_slow = [&](uint16_t a, uint16_t b) -> uint16_t {
        const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
        const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
        const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
        const uint8_t p0 = gf8_mul_t(a0, b0);
        const uint8_t p1 = gf8_mul_t(0x20u, gf8_mul_t(a1, b1));
        const uint8_t p2 = gf8_mul_t(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
        return static_cast<uint16_t>(p0 ^ p1) | static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p2) << 8u);
    };

    // Canonical generator 0x0104 in GF(2^16) = GF(2^8)[u]/(u^2 + u + 0x20)
    uint16_t cur16 = 1u;
    for (uint32_t i = 0u; i < 65535u; ++i) {
        m->gf16_exp[i] = cur16;
        m->gf16_exp[i + 65535u] = cur16;
        m->gf16_log[cur16] = static_cast<uint16_t>(i);
        cur16 = gf16_mul_slow(cur16, 0x0104u);
    }
    m->gf16_exp[131070] = 1u;
    m->gf16_exp[131071] = 0x0104u;
}

static uint16_t ref_gf16_mul(const RefR4Math* m, uint16_t a, uint16_t b) {
    if (a == 0u || b == 0u) return 0u;
    return m->gf16_exp[static_cast<uint32_t>(m->gf16_log[a]) + static_cast<uint32_t>(m->gf16_log[b])];
}

static uint32_t ref_gf32_mul_gf16(const RefR4Math* m, uint32_t a, uint16_t b) {
    if (a == 0u || b == 0u) return 0u;
    const uint16_t lo = ref_gf16_mul(m, static_cast<uint16_t>(a & 0xFFFFu), b);
    const uint16_t hi = ref_gf16_mul(m, static_cast<uint16_t>(a >> 16u), b);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

static uint32_t ref_gf32_mul(const RefR4Math* m, uint32_t a, uint32_t b) {
    if (a == 0u || b == 0u) return 0u;
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = ref_gf16_mul(m, a0, b0);
    const uint16_t p1 = ref_gf16_mul(m, 0x2000u, ref_gf16_mul(m, a1, b1));
    const uint16_t p2 = ref_gf16_mul(m, static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p1)) |
           (static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p2)) << 16u);
}

static uint64_t ref_rotl64(uint64_t x, uint32_t b) {
    return (x << b) | (x >> (64u - b));
}

static void ref_sipround(uint64_t* v0, uint64_t* v1, uint64_t* v2, uint64_t* v3) {
    *v0 += *v1; *v1 = ref_rotl64(*v1, 13u); *v1 ^= *v0; *v0 = ref_rotl64(*v0, 32u);
    *v2 += *v3; *v3 = ref_rotl64(*v3, 16u); *v3 ^= *v2;
    *v0 += *v3; *v3 = ref_rotl64(*v3, 21u); *v3 ^= *v0;
    *v2 += *v1; *v1 = ref_rotl64(*v1, 17u); *v1 ^= *v2; *v2 = ref_rotl64(*v2, 32u);
}

static uint64_t ref_load_le64(const uint8_t* p) {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8u * i);
    }
    return v;
}

static void ref_store_le64(uint8_t* p, uint64_t v) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    }
}

static uint64_t ref_siphash24_17(const uint8_t key[16], const uint8_t msg[17]) {
    const uint64_t k0 = ref_load_le64(key);
    const uint64_t k1 = ref_load_le64(key + 8u);
    uint64_t v0 = UINT64_C(0x736f6d6570736575) ^ k0;
    uint64_t v1 = UINT64_C(0x646f72616e646f6d) ^ k1;
    uint64_t v2 = UINT64_C(0x6c7967656e657261) ^ k0;
    uint64_t v3 = UINT64_C(0x7465646279746573) ^ k1;

    const uint64_t m0 = ref_load_le64(msg);
    v3 ^= m0;
    ref_sipround(&v0, &v1, &v2, &v3);
    ref_sipround(&v0, &v1, &v2, &v3);
    v0 ^= m0;

    const uint64_t m1 = ref_load_le64(msg + 8u);
    v3 ^= m1;
    ref_sipround(&v0, &v1, &v2, &v3);
    ref_sipround(&v0, &v1, &v2, &v3);
    v0 ^= m1;

    const uint64_t b = (UINT64_C(17) << 56u) | static_cast<uint64_t>(msg[16]);
    v3 ^= b;
    ref_sipround(&v0, &v1, &v2, &v3);
    ref_sipround(&v0, &v1, &v2, &v3);
    v0 ^= b;

    v2 ^= 0xFFULL;
    for (int i = 0; i < 4; ++i) {
        ref_sipround(&v0, &v1, &v2, &v3);
    }
    return v0 ^ v1 ^ v2 ^ v3;
}

static bool ref_r4_verify_frame(const RefR4Math* m,
                                uint32_t w,
                                size_t pkt_bytes,
                                const uint8_t code_seed[32],
                                uint64_t session_epoch,
                                uint64_t repair_ord,
                                uint64_t next_seq,
                                const uint8_t* raw_ring,
                                const uint8_t* actual_wire,
                                size_t actual_bytes,
                                bool full_payload) {
    if (actual_bytes != pkt_bytes + 8u) return false;
    uint64_t hdr_raw = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        hdr_raw = (hdr_raw << 8u) | static_cast<uint64_t>(actual_wire[i]);
    }
    const bool hdr_is_cauchy = ((hdr_raw >> 63u) != 0u);
    if (g_bapi.is_legacy) {
        if (hdr_is_cauchy || (hdr_raw & 0x7FFFFFFFFFFFFFFFULL) != repair_ord) {
            return false;
        }
    } else {
        const uint32_t hdr_end32 = static_cast<uint32_t>((hdr_raw >> 31u) & 0xFFFFFFFFULL);
        const uint32_t hdr_ord31 = static_cast<uint32_t>(hdr_raw & 0x7FFFFFFFULL);
        if (hdr_is_cauchy ||
            hdr_end32 != static_cast<uint32_t>(next_seq & 0xFFFFFFFFULL) ||
            hdr_ord31 != static_cast<uint32_t>(repair_ord & 0x7FFFFFFFULL)) {
            return false;
        }
    }

    const char* ver_str = serval_version();
    const bool is_v3 = (ver_str != nullptr && ver_str[0] == 0x33);

    uint32_t L = 0u, B_period = 0u, base_scale = 0u, fr = 0u;
    uint32_t a_mom[4] = {0u, 0u, 0u, 0u};

    uint32_t v3_m0 = 0u, v3_m1 = 0u, v3_m2 = 0u;
    uint8_t v3_w0[128]{};
    uint8_t v3_w1[128]{};
    uint8_t v3_w2[130]{};
    uint16_t v3_wm16[4]{};

    if (!is_v3) {
        if (w == 64u || w == 128u) {
            L = 15u; B_period = 16u; base_scale = 257u;
        } else if (w == 256u || w == 512u || w == 1024u || w == 2048u) {
            L = 85u; B_period = 24u; base_scale = 1u;
        } else if (w == 4096u || w == 8192u || w == 16384u) {
            L = 255u; B_period = 68u; base_scale = 1u;
        } else {
            return false;
        }

        const uint64_t q_bank = repair_ord / static_cast<uint64_t>(L);
        const uint32_t j_step = static_cast<uint32_t>(repair_ord % static_cast<uint64_t>(L));
        const uint32_t b_q = base_scale * (1u + static_cast<uint32_t>(q_bank % static_cast<uint64_t>(B_period)));
        fr = b_q + j_step * (65535u / L);

        uint8_t msg[17];
        ref_store_le64(msg, session_epoch);
        ref_store_le64(msg + 8u, repair_ord);
        msg[16] = 0x00u;
        const uint64_t h0 = ref_siphash24_17(code_seed, msg);
        msg[16] = 0x01u;
        const uint64_t h1 = ref_siphash24_17(code_seed + 16u, msg);
        a_mom[0] = static_cast<uint32_t>(h0);
        a_mom[1] = static_cast<uint32_t>(h0 >> 32u);
        a_mom[2] = static_cast<uint32_t>(h1);
        a_mom[3] = static_cast<uint32_t>(h1 >> 32u);
    } else {
        if (w < 64u || w > 16384u) return false;
        uint32_t v3_taps = 8u, v3_step = 17u, v3_s0 = 11u, v3_s1 = 13u, v3_s2 = 17u;
        if (w <= 128u) {
            v3_m0 = 7u; v3_m1 = 8u; v3_m2 = 9u;
            v3_taps = 2u; v3_step = 5u; v3_s0 = 2u; v3_s1 = 3u; v3_s2 = 5u;
        } else if (w <= 255u) {
            v3_m0 = 15u; v3_m1 = 16u; v3_m2 = 17u;
            v3_taps = 2u; v3_step = 7u; v3_s0 = 2u; v3_s1 = 3u; v3_s2 = 5u;
        } else if (w <= 2048u) {
            v3_m0 = 63u; v3_m1 = 64u; v3_m2 = 65u;
            v3_taps = 6u;
        } else {
            v3_m0 = 127u; v3_m1 = 128u; v3_m2 = 129u;
            v3_taps = 8u;
        }
        const uint8_t pbit = static_cast<uint8_t>(1u << (static_cast<uint32_t>(repair_ord) & 7u));
        uint8_t raw8[48];
        uint8_t msg[17];
        ref_store_le64(msg, session_epoch);
        ref_store_le64(msg + 8u, repair_ord);
        for (uint32_t blk = 0u; blk < 6u; ++blk) {
            msg[16] = static_cast<uint8_t>(0x10u + blk);
            const uint8_t* key = ((blk & 1u) != 0u) ? (code_seed + 16u) : code_seed;
            const uint64_t h = ref_siphash24_17(key, msg);
            for (uint32_t b = 0u; b < 8u; ++b) {
                raw8[blk * 8u + b] = static_cast<uint8_t>(((h >> (8u * b)) & 0xFFu) | pbit);
            }
        }
        const uint32_t base0 = static_cast<uint32_t>((repair_ord % v3_m0) * static_cast<uint64_t>(v3_step) % v3_m0);
        const uint32_t base1 = static_cast<uint32_t>((repair_ord % v3_m1) * static_cast<uint64_t>(v3_step) % v3_m1);
        const uint32_t base2 = static_cast<uint32_t>((repair_ord % v3_m2) * static_cast<uint64_t>(v3_step) % v3_m2);
        for (uint32_t i = 0u; i < v3_taps; ++i) {
            v3_w0[((base0 + i) * v3_s0) % v3_m0] = raw8[i];
            v3_w1[((base1 + i) * v3_s1) % v3_m1] = raw8[v3_taps + i];
            v3_w2[((base2 + i) * v3_s2) % v3_m2] = raw8[2u * v3_taps + i];
        }
        msg[16] = 0x20u;
        const uint64_t h_lo = ref_siphash24_17(code_seed, msg);
        msg[16] = 0x21u;
        const uint64_t h_hi = ref_siphash24_17(code_seed + 16u, msg);
        const uint64_t hm = h_lo ^ ref_rotl64(h_hi, 1u);
        if (w <= 255u) {
            auto mul8 = [&](uint8_t x, uint8_t y) noexcept -> uint8_t {
                if (x == 0u || y == 0u) return 0u;
                return m->gf8_exp[static_cast<uint32_t>(m->gf8_log[x]) + static_cast<uint32_t>(m->gf8_log[y])];
            };
            const uint8_t beta  = m->gf8_exp[static_cast<uint32_t>((hm >> 32u) & 0xFFu) % 255u];
            const uint8_t gamma = static_cast<uint8_t>((hm >> 40u) & 0xFFu);
            const uint32_t q    = static_cast<uint32_t>((hm >> 48u) & 0xFFu) % 85u;
            const uint32_t rem  = 1u + static_cast<uint32_t>((hm >> 56u) & 1u);
            const uint8_t delta = m->gf8_exp[3u * q + rem];
            const uint8_t g2 = mul8(gamma, gamma);
            const uint8_t g3 = mul8(g2, gamma);
            const uint8_t bs[4] = {
                mul8(beta, static_cast<uint8_t>(g3 ^ delta)),
                mul8(beta, g2),
                mul8(beta, gamma),
                beta,
            };
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t a = static_cast<uint8_t>((hm >> (8u * j)) & 0xFFu);
                v3_wm16[j] = static_cast<uint16_t>(a) | (static_cast<uint16_t>(bs[j]) << 8u);
            }
        } else {
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint16_t wm = static_cast<uint16_t>((hm >> (16u * j)) & 0xFFFFu);
                if ((wm >> 8u) == 0u) {
                    wm = static_cast<uint16_t>(wm | static_cast<uint16_t>(0x0100u << j));
                }
                v3_wm16[j] = wm;
            }
        }
    }

    auto eval_coeff = [&](uint64_t s) -> uint32_t {
        if (!is_v3) {
            const uint32_t s_mod = static_cast<uint32_t>(s % UINT64_C(65535));
            const uint32_t exp_idx = static_cast<uint32_t>((static_cast<uint64_t>(fr) * s_mod) % UINT64_C(65535));
            uint32_t coeff = static_cast<uint32_t>(m->gf16_exp[exp_idx]);
            const uint16_t y_s = static_cast<uint16_t>(s % static_cast<uint64_t>(w));
            uint16_t yp = 1u;
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                coeff ^= ref_gf32_mul_gf16(m, a_mom[mi], yp);
                yp = ref_gf16_mul(m, yp, y_s);
            }
            return coeff;
        }
        uint16_t c16 = static_cast<uint16_t>(
            v3_w0[s % v3_m0] ^ v3_w1[s % v3_m1] ^ v3_w2[s % v3_m2]);
        const uint16_t y1 = (w <= 255u) ? static_cast<uint16_t>((s % UINT64_C(255)) + 1u) : static_cast<uint16_t>((s % UINT64_C(65535)) + 1u);
        const uint16_t y2 = ref_gf16_mul(m, y1, y1);
        const uint16_t y3 = ref_gf16_mul(m, y2, y1);
        const uint16_t y5 = ref_gf16_mul(m, y3, y2);
        const uint16_t y7 = ref_gf16_mul(m, y5, y2);
        c16 = static_cast<uint16_t>(c16 ^ ref_gf16_mul(m, v3_wm16[0], y1));
        c16 = static_cast<uint16_t>(c16 ^ ref_gf16_mul(m, v3_wm16[1], y3));
        c16 = static_cast<uint16_t>(c16 ^ ref_gf16_mul(m, v3_wm16[2], y5));
        c16 = static_cast<uint16_t>(c16 ^ ref_gf16_mul(m, v3_wm16[3], y7));
        return static_cast<uint32_t>(c16);
    };

    const uint64_t win_lo = (next_seq > w) ? (next_seq - w) : 0u;
    const size_t q_len = pkt_bytes >> 2u;
    const uint8_t* body = actual_wire + 8u;

    size_t indices[4];
    size_t n_idx = 0u;
    if (!full_payload && q_len > 4u) {
        indices[0] = 0u;
        indices[1] = 1u;
        indices[2] = q_len >> 1u;
        indices[3] = q_len - 1u;
        n_idx = 4u;
    }

    if (full_payload || q_len <= 4u) {
        uint32_t* acc = static_cast<uint32_t*>(std::calloc(q_len, sizeof(uint32_t)));
        if (!acc) return false;
        for (uint64_t s = win_lo; s < next_seq; ++s) {
            const uint32_t coeff = eval_coeff(s);
            const uint8_t* sp = raw_ring + static_cast<size_t>(s % w) * pkt_bytes;
            for (size_t qi = 0u; qi < q_len; ++qi) {
                const uint32_t sym = static_cast<uint32_t>(sp[qi]) |
                                     (static_cast<uint32_t>(sp[2u * q_len + qi]) << 8u) |
                                     (static_cast<uint32_t>(sp[q_len + qi]) << 16u) |
                                     (static_cast<uint32_t>(sp[3u * q_len + qi]) << 24u);
                acc[qi] ^= ref_gf32_mul(m, coeff, sym);
            }
        }
        bool ok = true;
        for (size_t qi = 0u; qi < q_len; ++qi) {
            const uint32_t got = static_cast<uint32_t>(body[qi]) |
                                 (static_cast<uint32_t>(body[2u * q_len + qi]) << 8u) |
                                 (static_cast<uint32_t>(body[q_len + qi]) << 16u) |
                                 (static_cast<uint32_t>(body[3u * q_len + qi]) << 24u);
            if (got != acc[qi]) {
                ok = false;
                break;
            }
        }
        std::free(acc);
        return ok;
    } else {
        uint32_t acc4[4] = {0u, 0u, 0u, 0u};
        for (uint64_t s = win_lo; s < next_seq; ++s) {
            const uint32_t coeff = eval_coeff(s);
            const uint8_t* sp = raw_ring + static_cast<size_t>(s % w) * pkt_bytes;
            for (size_t ii = 0u; ii < n_idx; ++ii) {
                const size_t qi = indices[ii];
                const uint32_t sym = static_cast<uint32_t>(sp[qi]) |
                                     (static_cast<uint32_t>(sp[2u * q_len + qi]) << 8u) |
                                     (static_cast<uint32_t>(sp[q_len + qi]) << 16u) |
                                     (static_cast<uint32_t>(sp[3u * q_len + qi]) << 24u);
                acc4[ii] ^= ref_gf32_mul(m, coeff, sym);
            }
        }
        for (size_t ii = 0u; ii < n_idx; ++ii) {
            const size_t qi = indices[ii];
            const uint32_t got = static_cast<uint32_t>(body[qi]) |
                                 (static_cast<uint32_t>(body[2u * q_len + qi]) << 8u) |
                                 (static_cast<uint32_t>(body[q_len + qi]) << 16u) |
                                 (static_cast<uint32_t>(body[3u * q_len + qi]) << 24u);
            if (got != acc4[ii]) return false;
        }
        return true;
    }
}

// ============================================================================
// Sweep 2: Delayed-Pair R4 + Full Rollovers, Independent Math Ref & Late RX
// ============================================================================

struct R4MtWorkerCtx {
    const CliConfig* cfg;
    serval_stream_params_t params;
    serval_isa_t isa;
    size_t enc_ws_bytes;
    uint32_t L_period;
    uint32_t rollovers_req;
    uint32_t tid;
    uint32_t streams_per_thread;
    SimpleSpinBarrier* barrier;

    double* add_samples;
    double* emit_samples;
    size_t max_add_samples;
    size_t max_emit_samples;
    size_t n_add_samples;
    size_t n_emit;
    uint64_t add_total_cnt;
    double add_sum_ns;
    double emit_sum_ns;
    uint64_t timed_wall_ns;
    int rc;
};

static void r4_mt_worker_run(void* raw_arg) {
    R4MtWorkerCtx* ctx = static_cast<R4MtWorkerCtx*>(raw_arg);
    const CliConfig& cfg = *ctx->cfg;
    const uint32_t spt = ctx->streams_per_thread;
    const size_t pkt_bytes = static_cast<size_t>(cfg.s);
    const uint32_t cadence = cfg.cadence;
    const uint32_t total_emits = ctx->rollovers_req * ctx->L_period;

    size_t total_enc_ws = 0u, pkt_src_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(spt), ctx->enc_ws_bytes, &total_enc_ws) ||
        !checked_mul_sz(pkt_bytes, size_t{64u}, &pkt_src_bytes)) {
        ctx->rc = 2;
        spin_barrier_abort(ctx->barrier);
        return;
    }

    uint8_t* enc_ws_all = alloc_aligned_64(total_enc_ws);
    uint8_t* pkt_src = alloc_aligned_64(pkt_src_bytes);
    uint8_t* wire_buf = alloc_aligned_64(pkt_bytes + 64u);
    if (!enc_ws_all || !pkt_src || !wire_buf) {
        ctx->rc = 1;
        spin_barrier_abort(ctx->barrier);
        free_aligned_64(enc_ws_all); free_aligned_64(pkt_src); free_aligned_64(wire_buf);
        return;
    }

    const uint64_t tid_salt = static_cast<uint64_t>(ctx->tid) * UINT64_C(0xD1B54A32D192ED03);
    for (uint32_t i = 0u; i < 64u; ++i) {
        fill_deterministic(pkt_src + static_cast<size_t>(i) * pkt_bytes, pkt_bytes, (cfg.seed ^ tid_salt) + i * 131u);
    }

    serval_encoder_t* encs[kColdStreamsPerThread]{};
    uint64_t seqs[kColdStreamsPerThread]{};
    int rc = 0;
    for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
        serval_stream_params_t eo = ctx->params;
        make_code_seed(eo.code_seed, (cfg.seed ^ UINT64_C(0x2222) ^ tid_salt) +
                                     static_cast<uint64_t>(st_i) * UINT64_C(0x94D049BB133111EB));
        if (b_encoder_create(&eo, ctx->isa,
                                  enc_ws_all + static_cast<size_t>(st_i) * ctx->enc_ws_bytes,
                                  ctx->enc_ws_bytes, &encs[st_i]) != SERVAL_OK) {
            rc = 1;
            break;
        }
        for (uint32_t i = 0u; i < cfg.w; ++i) {
            const uint8_t* src = pkt_src + (seqs[st_i] & 63u) * pkt_bytes;
            if (b_encoder_add_source(encs[st_i], seqs[st_i], src, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
                rc = 1;
                break;
            }
            ++seqs[st_i];
        }
        if (rc != 0) break;
    }

    const uint32_t warmup_emits = cfg.smoke ? 0u : (cfg.warmup * ctx->L_period);
    for (uint32_t we = 0u; rc == 0 && we < warmup_emits; ++we) {
        for (uint32_t st_i = 0u; rc == 0 && st_i < spt; ++st_i) {
            for (uint32_t c_i = 0u; c_i < cadence; ++c_i) {
                const uint8_t* src = pkt_src + (seqs[st_i] & 63u) * pkt_bytes;
                if (b_encoder_add_source(encs[st_i], seqs[st_i], src, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
                    rc = 1;
                    break;
                }
                ++seqs[st_i];
            }
            if (rc != 0) break;
            const serval_request_t wreq{SERVAL_NORMAL, 0u, 0u};
            serval_frame_t wframe{};
            if (b_encoder_emit_repair(encs[st_i], &wreq, wire_buf, pkt_bytes + 64u, &wframe) != SERVAL_OK) {
                rc = 1;
                break;
            }
        }
    }

    const uint64_t total_add_calls = static_cast<uint64_t>(total_emits) * static_cast<uint64_t>(spt) * static_cast<uint64_t>(cadence);
    uint64_t add_stride = (total_add_calls > ctx->max_add_samples)
        ? ((total_add_calls + ctx->max_add_samples - 1u) / ctx->max_add_samples)
        : UINT64_C(1);
    while (gcd_u64(add_stride, static_cast<uint64_t>(cadence)) != UINT64_C(1)) {
        ++add_stride;
    }

    if (rc != 0) {
        spin_barrier_abort(ctx->barrier);
    } else if (!spin_barrier_wait(ctx->barrier)) {
        rc = 1;
    }
    uint64_t wall_t0 = 0u;
    if (rc == 0 && !now_ns(&wall_t0)) rc = 1;

    for (uint32_t e = 0u; rc == 0 && e < total_emits; ++e) {
        for (uint32_t st_i = 0u; rc == 0 && st_i < spt; ++st_i) {
            for (uint32_t c_i = 0u; c_i < cadence; ++c_i) {
                const uint8_t* src = pkt_src + (seqs[st_i] & 63u) * pkt_bytes;
                uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                if (!now_ns(&t0)) { rc = 1; break; }
                const serval_status_t ast = b_encoder_add_source(encs[st_i], seqs[st_i], src, pkt_bytes, SERVAL_HIGH);
                if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt) || ast != SERVAL_OK) { rc = 1; break; }
                ctx->add_sum_ns += static_cast<double>(dt);
                if ((ctx->add_total_cnt % add_stride) == 0u && ctx->n_add_samples < ctx->max_add_samples) {
                    ctx->add_samples[ctx->n_add_samples++] = static_cast<double>(dt);
                }
                ++ctx->add_total_cnt;
                ++seqs[st_i];
            }
            if (rc != 0) break;
            const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
            serval_frame_t frame{};
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) { rc = 1; break; }
            const serval_status_t est = b_encoder_emit_repair(encs[st_i], &req, wire_buf, pkt_bytes + 64u, &frame);
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt) || est != SERVAL_OK || frame.bytes != pkt_bytes + 8u) {
                rc = 1;
                break;
            }
            ctx->emit_sum_ns += static_cast<double>(dt);
            if (ctx->n_emit < ctx->max_emit_samples) ctx->emit_samples[ctx->n_emit++] = static_cast<double>(dt);
        }
    }

    uint64_t wall_t1 = 0u, wall_dt = 0u;
    if (!now_ns(&wall_t1) || !checked_elapsed_ns(wall_t0, wall_t1, &wall_dt)) {
        rc = 1;
    } else {
        ctx->timed_wall_ns = wall_dt;
    }

    if (rc == 0 && cfg.verify) {
        serval_stream_params_t rx_params = ctx->params;
        make_code_seed(rx_params.code_seed, (cfg.seed ^ UINT64_C(0x2222) ^ tid_salt));
        serval_decoder_limits_t rx_lim{};
        serval_decoder_limits_default(&rx_lim);
        rx_lim.isa = ctx->isa;
        serval_plan_t rx_plan{};
        if (b_plan(&rx_params, &rx_lim, &rx_plan) != SERVAL_OK) {
            rc = 1;
        } else {
            const size_t rx_ws_bytes = rx_plan.decoder_workspace_bytes;
            uint8_t* rx_ws = alloc_aligned_64(rx_ws_bytes);
            uint8_t* pop_tmp = alloc_aligned_64(pkt_bytes + 64u);
            serval_decoder_t* rx_dec = nullptr;
            if (!rx_ws || !pop_tmp ||
                b_encoder_reset(encs[0], 99u) != SERVAL_OK ||
                b_decoder_create(&rx_params, &rx_lim, rx_ws, rx_ws_bytes, &rx_dec) != SERVAL_OK ||
                b_decoder_reset(rx_dec, 99u) != SERVAL_OK) {
                rc = 1;
            } else {
                for (uint32_t i = 0u; rc == 0 && i < cfg.w; ++i) {
                    const uint8_t* src = pkt_src + (i & 63u) * pkt_bytes;
                    if (b_encoder_add_source(encs[0], i, src, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) { rc = 1; break; }
                    if (i > 0u && b_decoder_add_source(rx_dec, i, src, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) { rc = 1; break; }
                }
                const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
                serval_frame_t f1{};
                serval_packet_t pkt{};
                if (rc == 0 &&
                    (b_encoder_emit_repair(encs[0], &req, wire_buf, pkt_bytes + 64u, &f1) != SERVAL_OK ||
                     f1.bytes != pkt_bytes + 8u ||
                     (wire_buf[0] & 0x80u) != 0u ||
                     b_decoder_add_repair(rx_dec, f1.end, wire_buf, f1.bytes) != SERVAL_OK ||
                     b_decoder_pop_recovered(rx_dec, pop_tmp, pkt_bytes, &pkt) != SERVAL_OK ||
                     pkt.seq != 0u || pkt.bytes != pkt_bytes ||
                     std::memcmp(pop_tmp, pkt_src, pkt_bytes) != 0)) {
                    rc = 1;
                }
            }
            if (rx_dec != nullptr) serval_decoder_destroy(rx_dec);
            free_aligned_64(rx_ws);
            free_aligned_64(pop_tmp);
        }
    }

    for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
        if (encs[st_i] != nullptr) serval_encoder_destroy(encs[st_i]);
    }
    free_aligned_64(enc_ws_all); free_aligned_64(pkt_src); free_aligned_64(wire_buf);
    ctx->rc = rc;
}

static int run_sweep_r4_mt_cold(const CliConfig& cfg,
                                const serval_stream_params_t& params,
                                serval_isa_t isa,
                                size_t enc_ws_bytes,
                                uint32_t L_period) {
    const uint32_t spt = cfg.cold ? kColdStreamsPerThread : 1u;
    const char* cache_regime = cfg.cold ? "Cold_SFU_32x" : "L1_L2_warm";
    const uint32_t rollovers_req = cfg.smoke ? 2u : (cfg.reps_set ? cfg.reps : cfg.rollovers);
    const size_t worker_add_cap = cfg.smoke ? 1024u : 16384u;
    size_t worker_emit_cap = 0u, total_add_cap = 0u, total_emit_cap = 0u;
    if (!checked_mul_sz(static_cast<size_t>(rollovers_req) * static_cast<size_t>(L_period),
                        static_cast<size_t>(spt), &worker_emit_cap) ||
        !checked_mul_sz(worker_add_cap, static_cast<size_t>(cfg.threads), &total_add_cap) ||
        !checked_mul_sz(worker_emit_cap, static_cast<size_t>(cfg.threads), &total_emit_cap)) {
        return 2;
    }

    double* all_add = static_cast<double*>(std::calloc(total_add_cap, sizeof(double)));
    double* all_emit = static_cast<double*>(std::calloc(total_emit_cap, sizeof(double)));
    R4MtWorkerCtx* ctxs = static_cast<R4MtWorkerCtx*>(std::calloc(cfg.threads, sizeof(R4MtWorkerCtx)));
    if (!all_add || !all_emit || !ctxs) {
        std::free(all_add); std::free(all_emit); std::free(ctxs);
        return 1;
    }

    SimpleSpinBarrier barrier{};
    spin_barrier_init(&barrier, cfg.threads);
    for (uint32_t t = 0u; t < cfg.threads; ++t) {
        ctxs[t].cfg = &cfg;
        ctxs[t].params = params;
        ctxs[t].isa = isa;
        ctxs[t].enc_ws_bytes = enc_ws_bytes;
        ctxs[t].L_period = L_period;
        ctxs[t].rollovers_req = rollovers_req;
        ctxs[t].tid = t;
        ctxs[t].streams_per_thread = spt;
        ctxs[t].barrier = &barrier;
        ctxs[t].add_samples = all_add + static_cast<size_t>(t) * worker_add_cap;
        ctxs[t].emit_samples = all_emit + static_cast<size_t>(t) * worker_emit_cap;
        ctxs[t].max_add_samples = worker_add_cap;
        ctxs[t].max_emit_samples = worker_emit_cap;
    }

    int rc = run_worker_pool(cfg.threads, r4_mt_worker_run, ctxs, sizeof(R4MtWorkerCtx), &barrier) ? 0 : 1;

    size_t m_add = 0u, m_emit = 0u;
    uint64_t tot_add_cnt = 0u, max_wall = 0u;
    double sum_add_ns = 0.0, sum_emit_ns = 0.0;
    for (uint32_t t = 0u; t < cfg.threads; ++t) {
        if (ctxs[t].rc != 0) rc = ctxs[t].rc;
        if (t > 0u) {
            if (ctxs[t].n_add_samples > 0u) std::memmove(all_add + m_add, ctxs[t].add_samples, ctxs[t].n_add_samples * sizeof(double));
            if (ctxs[t].n_emit > 0u) std::memmove(all_emit + m_emit, ctxs[t].emit_samples, ctxs[t].n_emit * sizeof(double));
        }
        m_add += ctxs[t].n_add_samples;
        m_emit += ctxs[t].n_emit;
        tot_add_cnt += ctxs[t].add_total_cnt;
        sum_add_ns += ctxs[t].add_sum_ns;
        sum_emit_ns += ctxs[t].emit_sum_ns;
        if (ctxs[t].timed_wall_ns > max_wall) max_wall = ctxs[t].timed_wall_ns;
    }

    if (rc == 0) {
        const DistStats s_add = compute_stats(all_add, m_add);
        const DistStats s_emit = compute_stats(all_emit, m_emit);
        const double add_mean_ns = (tot_add_cnt > 0u) ? (sum_add_ns / static_cast<double>(tot_add_cnt)) : 0.0;
        const double emit_mean_ns = (m_emit > 0u) ? (sum_emit_ns / static_cast<double>(m_emit)) : 0.0;
        const double combined_ns = add_mean_ns + (emit_mean_ns / static_cast<double>(cfg.cadence));
        const double agg_gbs = (max_wall > 0u)
            ? (static_cast<double>(tot_add_cnt) * static_cast<double>(cfg.s) / static_cast<double>(max_wall))
            : 0.0;
        const uint32_t verified_flag = cfg.verify ? 1u : 0u;

        std::printf(
            "bench_serval suite=r4 isa=%s law=%s W=%u S=%u cadence=%u threads=%u cache_regime=%s streams_per_thread=%u "
            "rollovers_req=%u rollovers_done=%u enc_ws=%zu emits=%zu add_total=%llu late_rx_n=0 "
            "add_p50_ns=%.1f add_p99_ns=%.1f add_mean_ns=%.2f "
            "copy_p50_ns=0.0 copy_mean_ns=0.00 add_minus_copy_p50_ns=%.1f "
            "emit_p50_ns=%.1f emit_p90_ns=%.1f emit_p99_ns=%.1f emit_max_ns=%.1f emit_mean_ns=%.2f "
            "combined_ns=%.2f late_rx_p50_ns=0.0 late_rx_p99_ns=0.0 agg_gbs=%.4f verified=%u\n",
            cfg.isa_name, cfg.law_name, cfg.w, cfg.s, cfg.cadence, cfg.threads, cache_regime, spt,
            rollovers_req, rollovers_req, enc_ws_bytes, m_emit,
            static_cast<unsigned long long>(tot_add_cnt),
            s_add.p50, s_add.p99, add_mean_ns, s_add.p50,
            s_emit.p50, s_emit.p90, s_emit.p99, s_emit.max_val, emit_mean_ns,
            combined_ns, agg_gbs, verified_flag);
    }

    std::free(all_add); std::free(all_emit); std::free(ctxs);
    return rc;
}

static int run_sweep_r4(const CliConfig& cfg) {
    if (cfg.s < 4u || (cfg.s % 4u) != 0u) {
        std::fprintf(stderr, "[ERROR] r4 requires --s >= 4 and multiple of 4 (got %u)\n", cfg.s);
        return 2;
    }
    const uint32_t L_period = r4_period_for_w(cfg.w);
    if (L_period == 0u) {
        std::fprintf(stderr, "[ERROR] r4 unsupported --w %u (expected 64|128|256|512|1024|2048|4096|8192|16384)\n", cfg.w);
        return 2;
    }
    if (g_bapi.is_legacy && is_wave4_only_r4_window(cfg.w)) {
        std::fprintf(stderr,
                     "[ERROR] r4 legacy pre-SERVAL_1.0 ABI has no rolling R4 profile for --w %u "
                     "(supported legacy rolling windows: 64|128|1024|4096|8192|16384)\n",
                     cfg.w);
        return 2;
    }

    if (std::strcmp(cfg.law_name, "default") != 0) {
        std::fprintf(stderr, "[ERROR] Unknown --law '%s' (expected default)\n", cfg.law_name);
        return 2;
    }

    serval_stream_params_t params{};
    serval_decoder_limits_t lim{};
    serval_plan_t plan{};
    serval_stream_params_default(&params);
    serval_decoder_limits_default(&lim);
    params.window_packets = cfg.w;
    params.max_packet_bytes = cfg.s;
    params.mode = SERVAL_MODE_GENERAL;
    params.framing = SERVAL_FIXED_SIZE;
    params.epoch = 1u;
    make_code_seed(params.code_seed, cfg.seed ^ UINT64_C(0x2222));
    lim.isa = static_cast<serval_isa_t>(cfg.isa);

    const serval_status_t st = b_plan(&params, &lim, &plan);
    if (st != SERVAL_OK) {
        std::fprintf(stderr, "[ERROR] r4 serval_plan failed: %d (%s)\n",
                     st, b_status_string(st));
        return 1;
    }
    const size_t enc_ws_bytes = plan.encoder_workspace_bytes;
    if (cfg.threads > 1u || cfg.cold) {
        return run_sweep_r4_mt_cold(cfg, params, lim.isa, enc_ws_bytes, L_period);
    }

    const size_t pkt_bytes = static_cast<size_t>(cfg.s);
    const uint32_t rollovers_req = cfg.smoke ? 2u : (cfg.reps_set ? cfg.reps : cfg.rollovers);
    size_t total_emits_sz = 0u;
    size_t ring_bytes = 0u;
    size_t pkt_src_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(rollovers_req), static_cast<size_t>(L_period), &total_emits_sz) ||
        total_emits_sz > UINT32_MAX ||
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

    serval_encoder_t* enc = nullptr;
    size_t n_add_samples = 0u;
    size_t n_emit = 0u;
    uint64_t add_total_cnt = 0u;
    double add_sum_ns = 0.0;
    double emit_sum_ns = 0.0;
    uint64_t seq = 0u;

    if (rc == 0 && b_encoder_create(&params, lim.isa, enc_ws, enc_ws_bytes, &enc) != SERVAL_OK) {
        std::fprintf(stderr, "[ERROR] r4 encoder_create failed\n");
        rc = 1;
    }

    // 2. Warm steady-state fill of W sources
    for (uint32_t i = 0u; rc == 0 && i < cfg.w; ++i) {
        const uint8_t* src = pkt_src + (seq & 63u) * pkt_bytes;
        if (b_encoder_add_source(enc, seq, src, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
            std::fprintf(stderr, "[ERROR] r4 warm add_source failed at seq=%llu\n",
                         static_cast<unsigned long long>(seq));
            rc = 1;
            break;
        }
        ++seq;
    }

    // 2b. Untimed --warmup rollovers (P1-R2-03)
    const uint32_t warmup_emits = cfg.smoke ? 0u : (cfg.warmup * L_period);
    for (uint32_t we = 0u; rc == 0 && we < warmup_emits; ++we) {
        for (uint32_t c_i = 0u; c_i < cadence; ++c_i) {
            const uint8_t* src = pkt_src + (seq & 63u) * pkt_bytes;
            if (b_encoder_add_source(enc, seq, src, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
                rc = 1;
                break;
            }
            ++seq;
        }
        if (rc != 0) break;
        const serval_request_t wreq{SERVAL_NORMAL, 0u, 0u};
        serval_frame_t wframe{};
        if (b_encoder_emit_repair(enc, &wreq, wire_buf, pkt_bytes + 64u, &wframe) != SERVAL_OK) {
            rc = 1;
            break;
        }
    }

    // 3. Full requested rollovers_req * L_period emits (ZERO silent capping!)
    for (uint32_t e = 0u; rc == 0 && e < total_emits; ++e) {
        for (uint32_t c_i = 0u; c_i < cadence; ++c_i) {
            const uint8_t* src = pkt_src + (seq & 63u) * pkt_bytes;
            uint64_t t0 = 0u, t1 = 0u, dt = 0u;
            if (!now_ns(&t0)) { rc = 1; break; }
            const serval_status_t ast = b_encoder_add_source(enc, seq, src, pkt_bytes, SERVAL_HIGH);
            if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
            if (ast != SERVAL_OK) {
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
        const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
        serval_frame_t frame{};
        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
        if (!now_ns(&t0)) { rc = 1; break; }
        const serval_status_t est = b_encoder_emit_repair(enc, &req, wire_buf, pkt_bytes + 64u, &frame);
        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
        if (est != SERVAL_OK || frame.bytes != pkt_bytes + 8u) {
            std::fprintf(stderr, "[ERROR] r4 emit_repair failed at e=%u (st=%d written=%u)\n",
                         e, est, frame.bytes);
            rc = 1;
            break;
        }
        emit_sum_ns += static_cast<double>(dt);
        emit_samples[n_emit++] = static_cast<double>(dt);
    }

    // 4. Exact-cadence differential verification vs 100% independent pure-scalar
    //    textbook R4 GF(2^32) + SipHash-2-4 reference evaluator (P0-03)
    //    + strictly checked live M2-DEC late receiver-cache correction timing (all 16 OK, 0 DUPLICATE!)
    double late_rx_samples[256]{};
    size_t n_late_rx = 0u;
    bool diff_verified = false;
    if (rc == 0 && cfg.verify) {
        const size_t rx_ws_bytes = plan.decoder_workspace_bytes;
        {
            RefR4Math* ref_math = static_cast<RefR4Math*>(
                cfg.verify ? std::calloc(1u, sizeof(RefR4Math)) : nullptr);
            uint8_t* ref_ring = cfg.verify ? alloc_aligned_64(ring_bytes) : nullptr;
            uint8_t* rx_ws = alloc_aligned_64(rx_ws_bytes);
            uint8_t* pop_tmp = alloc_aligned_64(pkt_bytes + 64u);
            uint8_t* tmp_pkt = alloc_aligned_64(pkt_bytes + 64u);
            uint8_t* expect_pkt = alloc_aligned_64(pkt_bytes + 64u);
            uint8_t* rx_popped = static_cast<uint8_t*>(std::calloc(cfg.w, 1u));
            serval_decoder_t* rx_dec = nullptr;
            if ((cfg.verify && (!ref_math || !ref_ring)) ||
                !rx_ws || !pop_tmp || !tmp_pkt || !expect_pkt || !rx_popped ||
                b_decoder_create(&params, &lim, rx_ws, rx_ws_bytes, &rx_dec) != SERVAL_OK) {
                std::fprintf(stderr, "[ERROR] r4 verify alloc/create failed\n");
                rc = 1;
            } else {
                if (cfg.verify) {
                    ref_r4_init_tables(ref_math);
                }
                if (b_encoder_reset(enc, 99u) != SERVAL_OK ||
                    b_decoder_reset(rx_dec, 99u) != SERVAL_OK) {
                    std::fprintf(stderr, "[ERROR] r4 verify reset failed\n");
                    rc = 1;
                }

                auto drain_rx = [&](uint32_t* out_cnt) -> bool {
                    uint32_t cnt = 0u;
                    for (uint32_t iter = 0u; iter <= cfg.w; ++iter) {
                        serval_packet_t pkt{};
                        const serval_status_t pst = b_decoder_pop_recovered(
                            rx_dec, pop_tmp, pkt_bytes, &pkt);
                        const uint64_t oseq = pkt.seq;
                        const size_t ob = pkt.bytes;
                        if (pst == SERVAL_EMPTY) {
                            if (out_cnt != nullptr) *out_cnt = cnt;
                            return true;
                        }
                        if (pst != SERVAL_OK) {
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
                    serval_status_t st_rx = SERVAL_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u; ++tries) {
                        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                        if (!now_ns(&t0)) return false;
                        st_rx = b_decoder_add_source(rx_dec, s_idx, p, pkt_bytes, SERVAL_HIGH);
                        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) return false;
                        acc_dt += dt;
                        if (st_rx != SERVAL_DRAIN) break;
                        uint32_t drained = 0u;
                        if (!drain_rx(&drained) || drained == 0u) return false;
                    }
                    // Strictly require OK (never count DUPLICATE_PACKET in late_rx_samples!)
                    if (st_rx != SERVAL_OK) {
                        std::fprintf(stderr, "[ERROR] r4 rx add_source(%u) failed: %d (%s)\n",
                                     s_idx, st_rx, b_status_string(st_rx));
                        return false;
                    }
                    if (out_dt != nullptr) *out_dt = acc_dt;
                    return drain_rx(nullptr);
                };

                auto rx_add_repair_checked = [&](uint64_t rord, uint64_t nseq, const uint8_t* buf, size_t len) -> bool {
                    serval_status_t rst = SERVAL_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u; ++tries) {
                        rst = b_decoder_add_repair(rx_dec, nseq + 1u, buf, len);
                        if (rst != SERVAL_DRAIN) break;
                        uint32_t drained = 0u;
                        if (!drain_rx(&drained) || drained == 0u) return false;
                    }
                    if (rst != SERVAL_OK && rst != SERVAL_DEPENDENT && rst != SERVAL_DEFERRED) {
                        std::fprintf(stderr, "[ERROR] r4 rx add_repair(%llu) failed: %d (%s)\n",
                                     static_cast<unsigned long long>(rord), rst, b_status_string(rst));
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
                    if (b_encoder_add_source(enc, i, tmp_pkt, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
                        std::fprintf(stderr, "[ERROR] r4 verify initial add_source(%u) failed\n", i);
                        rc = 1;
                        break;
                    }
                    if (cfg.verify) {
                        std::memcpy(ref_ring + static_cast<size_t>(i % cfg.w) * pkt_bytes, tmp_pkt, pkt_bytes);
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
                    const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
                    serval_frame_t f1{};
                    if (b_encoder_emit_repair(enc, &req, wire_buf, pkt_bytes + 64u, &f1) != SERVAL_OK ||
                        f1.bytes != pkt_bytes + 8u || f1.end != cfg.w) {
                        rc = 1;
                        break;
                    }
                    if (cfg.verify) {
                        if (!ref_r4_verify_frame(ref_math, cfg.w, pkt_bytes, params.code_seed,
                                                 99u, ver_rord, cfg.w, ref_ring,
                                                 wire_buf, f1.bytes, /*full_payload=*/true)) {
                            std::fprintf(stderr, "[ERROR] r4 independent reference check failed on seed repair %u\n", k);
                            rc = 1;
                            break;
                        }
                    }
                    if (!rx_add_repair_checked(ver_rord, cfg.w - 1u, wire_buf, f1.bytes)) {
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

                // Exact-cadence differential verification across > 1 full L_period rotation
                if (rc == 0 && cfg.verify) {
                    const uint32_t ver_emits = L_period + 5u;
                    uint64_t vseq = cfg.w;
                    for (uint32_t r = 0u; rc == 0 && r < ver_emits; ++r) {
                        for (uint32_t c_i = 0u; c_i < cadence; ++c_i) {
                            fill_seq_unique_packet(tmp_pkt, pkt_bytes, cfg.seed, vseq);
                            if (b_encoder_add_source(enc, vseq, tmp_pkt, pkt_bytes, SERVAL_HIGH) != SERVAL_OK) {
                                std::fprintf(stderr, "[ERROR] r4 cadence verify add_source(%llu) failed\n",
                                             static_cast<unsigned long long>(vseq));
                                rc = 1;
                                break;
                            }
                            std::memcpy(ref_ring + static_cast<size_t>(vseq % cfg.w) * pkt_bytes,
                                        tmp_pkt, pkt_bytes);
                            ++vseq;
                        }
                        if (rc != 0) break;
                        const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
                        serval_frame_t f1{};
                        if (b_encoder_emit_repair(enc, &req, wire_buf, pkt_bytes + 64u, &f1) != SERVAL_OK ||
                            f1.bytes != pkt_bytes + 8u || f1.end != vseq) {
                            std::fprintf(stderr, "[ERROR] r4 cadence emit_repair failed at r=%u\n", r);
                            rc = 1;
                            break;
                        }
                        const bool full_chk =
                            (cfg.w <= 1024u) ||
                            (r <= 2u) ||
                            (r + 2u >= L_period && r <= L_period + 1u) ||
                            (r + 1u == ver_emits);
                        if (!ref_r4_verify_frame(ref_math, cfg.w, pkt_bytes, params.code_seed,
                                                 99u, ver_rord, vseq, ref_ring,
                                                 wire_buf, f1.bytes, full_chk)) {
                            std::fprintf(stderr, "[ERROR] r4 independent cadence reference check failed at r=%u\n", r);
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
            if (rx_dec != nullptr) serval_decoder_destroy(rx_dec);
            std::free(ref_math);
            free_aligned_64(ref_ring);
            free_aligned_64(rx_ws);
            free_aligned_64(pop_tmp);
            free_aligned_64(tmp_pkt);
            free_aligned_64(expect_pkt);
            std::free(rx_popped);
        }
    }

    if (enc != nullptr) serval_encoder_destroy(enc);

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
            "bench_serval suite=r4 isa=%s law=%s W=%u S=%u cadence=%u threads=1 cache_regime=L1_L2_warm streams_per_thread=1 "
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
// Sweep 3: 67 B T32 Variable-Length Framing (W=1..128, 0..64 B mix)
// ============================================================================

struct TinyWorkerCtx {
    const CliConfig* cfg;
    const char* suite_name;
    serval_stream_params_t params;
    serval_decoder_limits_t dec_limits;
    size_t enc_ws_bytes;
    size_t dec_ws_bytes;
    uint32_t tid;
    uint32_t streams_per_thread;
    uint32_t warmup_epochs;
    uint32_t epochs;
    SimpleSpinBarrier* barrier;

    double* add_ns;
    double* emit_ns;
    double* dec_rep_ns;
    double* pop_ns;
    size_t max_add;
    size_t max_rep;
    size_t n_add;
    size_t n_emit;
    size_t n_dec_rep;
    size_t n_pop;
    uint64_t wire_bytes_emitted;
    uint64_t payload_bytes_processed;
    uint64_t timed_wall_ns;
    uint32_t dropped_len_mask;
    int rc;
};

static void tiny_worker_run(void* raw_arg) {
    TinyWorkerCtx* ctx = static_cast<TinyWorkerCtx*>(raw_arg);
    const CliConfig& cfg = *ctx->cfg;
    const uint32_t burst = cfg.burst;
    const uint32_t spt = ctx->streams_per_thread;
    const uint32_t srcs_per_epoch = 160u;
    const uint32_t cycle = 10u + burst + 2u;

    uint8_t* enc_ws_all = nullptr;
    uint8_t* dec_ws_all = nullptr;
    size_t total_enc_ws = 0u, total_dec_ws = 0u;
    if (!checked_mul_sz(static_cast<size_t>(spt), ctx->enc_ws_bytes, &total_enc_ws) ||
        !checked_mul_sz(static_cast<size_t>(spt), ctx->dec_ws_bytes, &total_dec_ws)) {
        ctx->rc = 2;
        spin_barrier_abort(ctx->barrier);
        return;
    }
    enc_ws_all = alloc_aligned_64(total_enc_ws);
    dec_ws_all = alloc_aligned_64(total_dec_ws);
    uint8_t* src_pool = alloc_aligned_64(static_cast<size_t>(srcs_per_epoch) * 64u);
    uint32_t* src_lens = static_cast<uint32_t*>(std::calloc(srcs_per_epoch, sizeof(uint32_t)));

    serval_encoder_t* encs[kColdStreamsPerThread]{};
    serval_decoder_t* decs[kColdStreamsPerThread]{};

    if (!enc_ws_all || !dec_ws_all || !src_pool || !src_lens) {
        std::fprintf(stderr, "[ERROR] t32 worker allocation failed\n");
        ctx->rc = 1;
        spin_barrier_abort(ctx->barrier);
        free_aligned_64(enc_ws_all);
        free_aligned_64(dec_ws_all);
        free_aligned_64(src_pool);
        std::free(src_lens);
        return;
    }

    static const uint32_t kLenMix[5] = {0u, 17u, 32u, 63u, 64u};
    const uint64_t tid_salt = static_cast<uint64_t>(ctx->tid) * UINT64_C(0xD1B54A32D192ED03);
    for (uint32_t i = 0u; i < srcs_per_epoch; ++i) {
        const uint32_t cyc_idx = i / cycle;
        const uint32_t cyc_off = i % cycle;
        src_lens[i] = kLenMix[(cyc_off + cyc_idx) % 5u];
        fill_deterministic(src_pool + static_cast<size_t>(i) * 64u, 64u,
                           (cfg.seed ^ tid_salt) + static_cast<uint64_t>(i) * UINT64_C(0x9E3779B97F4A7C15));
    }

    int rc = 0;
    for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
        serval_stream_params_t eo = ctx->params;
        const uint64_t st_seed = cfg.seed ^ UINT64_C(0x3333) ^ tid_salt ^
                                 (static_cast<uint64_t>(st_i) * UINT64_C(0x94D049BB133111EB));
        make_code_seed(eo.code_seed, st_seed);
        uint8_t* ew = enc_ws_all + static_cast<size_t>(st_i) * ctx->enc_ws_bytes;
        uint8_t* dw = dec_ws_all + static_cast<size_t>(st_i) * ctx->dec_ws_bytes;
        if (b_encoder_create(&eo, ctx->dec_limits.isa, ew, ctx->enc_ws_bytes, &encs[st_i]) != SERVAL_OK ||
            b_decoder_create(&eo, &ctx->dec_limits, dw, ctx->dec_ws_bytes, &decs[st_i]) != SERVAL_OK) {
            std::fprintf(stderr, "[ERROR] t32 stream %u create failed\n", st_i);
            rc = 1;
            break;
        }
    }

    uint8_t wire67[128];
    uint8_t out64[64];
    uint64_t rords[kColdStreamsPerThread]{};
    uint64_t wall_t0 = 0u;
    bool synchronized_timed = false;

    for (uint32_t ep = 0u; ep < ctx->warmup_epochs + ctx->epochs; ++ep) {
        const bool is_timed_ep = (ep >= ctx->warmup_epochs);
        if (is_timed_ep && !synchronized_timed) {
            ctx->n_add = 0u;
            ctx->n_emit = 0u;
            ctx->n_dec_rep = 0u;
            ctx->n_pop = 0u;
            ctx->wire_bytes_emitted = 0u;
            ctx->payload_bytes_processed = 0u;
            ctx->dropped_len_mask = 0u;
            if (!spin_barrier_wait(ctx->barrier)) {
                rc = 1;
                break;
            }
            synchronized_timed = true;
            if (!now_ns(&wall_t0)) {
                rc = 1;
                spin_barrier_abort(ctx->barrier);
                break;
            }
        }
        if (rc != 0) break;

        for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
            rords[st_i] = 0u;
            const uint64_t epoch_id = static_cast<uint64_t>(ep) * static_cast<uint64_t>(spt) + st_i + 1u;
            if (b_encoder_reset(encs[st_i], epoch_id) != SERVAL_OK ||
                b_decoder_reset(decs[st_i], epoch_id) != SERVAL_OK) {
                std::fprintf(stderr, "[ERROR] t32 reset failed on ep=%u st=%u\n", ep, st_i);
                rc = 1;
                break;
            }
        }
        if (rc != 0) break;

        uint32_t seq_base = 0u;
        while (rc == 0 && seq_base + cycle <= srcs_per_epoch && rords[0] + burst <= 120u) {
            for (uint32_t st_i = 0u; rc == 0 && st_i < spt; ++st_i) {
                serval_encoder_t* enc = encs[st_i];
                serval_decoder_t* dec = decs[st_i];
                uint32_t seq = seq_base;

                auto dec_add_source_checked = [&](uint32_t s_idx, const uint8_t* p, size_t l) -> bool {
                    serval_status_t st2 = SERVAL_DRAIN;
                    for (uint32_t tries = 0u; tries < 16u; ++tries) {
                        st2 = b_decoder_add_source(dec, s_idx, p, l, SERVAL_HIGH);
                        if (st2 != SERVAL_DRAIN) break;
                        serval_packet_t dpkt{};
                        uint32_t drained = 0u;
                        while (b_decoder_pop_recovered(dec, out64, sizeof(out64), &dpkt) == SERVAL_OK) {
                            ++drained;
                        }
                        if (drained == 0u) return false;
                    }
                    return st2 == SERVAL_OK;
                };

                for (uint32_t j = 0u; j < 10u; ++j) {
                    const uint8_t* p = src_pool + static_cast<size_t>(seq) * 64u;
                    const size_t l = src_lens[seq];
                    uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                    if (!now_ns(&t0)) { rc = 1; break; }
                    const serval_status_t st1 = b_encoder_add_source(enc, seq, p, l, SERVAL_HIGH);
                    if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
                    if (st1 != SERVAL_OK) { rc = 1; break; }
                    if (is_timed_ep) {
                        if (ctx->n_add < ctx->max_add) ctx->add_ns[ctx->n_add++] = static_cast<double>(dt);
                        ctx->payload_bytes_processed += static_cast<uint64_t>(l);
                    }
                    if (!dec_add_source_checked(seq, p, l)) { rc = 1; break; }
                    ++seq;
                }
                if (rc != 0) break;

                const uint32_t drop_start = seq;
                for (uint32_t j = 0u; j < burst; ++j) {
                    const uint8_t* p = src_pool + static_cast<size_t>(seq) * 64u;
                    const size_t l = src_lens[seq];
                    if (is_timed_ep) {
                        for (uint32_t m = 0u; m < 5u; ++m) {
                            if (kLenMix[m] == l) ctx->dropped_len_mask |= (1u << m);
                        }
                    }
                    uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                    if (!now_ns(&t0)) { rc = 1; break; }
                    const serval_status_t st1 = b_encoder_add_source(enc, seq, p, l, SERVAL_HIGH);
                    if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
                    if (st1 != SERVAL_OK) { rc = 1; break; }
                    if (is_timed_ep) {
                        if (ctx->n_add < ctx->max_add) ctx->add_ns[ctx->n_add++] = static_cast<double>(dt);
                        ctx->payload_bytes_processed += static_cast<uint64_t>(l);
                    }
                    ++seq;
                }
                if (rc != 0) break;

                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint8_t* p = src_pool + static_cast<size_t>(seq) * 64u;
                    const size_t l = src_lens[seq];
                    uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                    if (!now_ns(&t0)) { rc = 1; break; }
                    const serval_status_t st1 = b_encoder_add_source(enc, seq, p, l, SERVAL_HIGH);
                    if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
                    if (st1 != SERVAL_OK) { rc = 1; break; }
                    if (is_timed_ep) {
                        if (ctx->n_add < ctx->max_add) ctx->add_ns[ctx->n_add++] = static_cast<double>(dt);
                        ctx->payload_bytes_processed += static_cast<uint64_t>(l);
                    }
                    if (!dec_add_source_checked(seq, p, l)) { rc = 1; break; }
                    ++seq;
                }
                if (rc != 0) break;

                const uint32_t expected_mask = (1u << burst) - 1u;
                uint32_t rec_mask = 0u;
                auto drain_t32 = [&](uint32_t* drained_out) -> bool {
                    uint32_t cnt = 0u;
                    for (;;) {
                        serval_packet_t pkt{};
                        uint64_t tp0 = 0u, tp1 = 0u, dtp = 0u;
                        if (!now_ns(&tp0)) return false;
                        const serval_status_t pst = b_decoder_pop_recovered(
                            dec, out64, sizeof(out64), &pkt);
                        if (!now_ns(&tp1) || !checked_elapsed_ns(tp0, tp1, &dtp)) return false;
                        if (pst == SERVAL_EMPTY) {
                            if (drained_out != nullptr) *drained_out = cnt;
                            return true;
                        }
                        if (pst != SERVAL_OK) return false;
                        const uint64_t out_seq = pkt.seq;
                        const size_t out_len = pkt.bytes;
                        if (is_timed_ep && ctx->n_pop < ctx->max_rep) {
                            ctx->pop_ns[ctx->n_pop++] = static_cast<double>(dtp);
                        }
                        if (out_seq < drop_start || out_seq >= drop_start + burst) return false;
                        const uint32_t bit = 1u << static_cast<uint32_t>(out_seq - drop_start);
                        if ((rec_mask & bit) != 0u) return false;
                        if (cfg.verify) {
                            if (out_len != src_lens[out_seq] ||
                                (out_len > 0u &&
                                 std::memcmp(out64, src_pool + static_cast<size_t>(out_seq) * 64u, out_len) != 0)) {
                                return false;
                            }
                        }
                        rec_mask |= bit;
                        ++cnt;
                    }
                };

                for (uint32_t j = 0u; j < burst; ++j) {
                    const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
                    serval_frame_t frame{};
                    uint64_t t0 = 0u, t1 = 0u, dt_emit = 0u;
                    if (!now_ns(&t0)) { rc = 1; break; }
                    const serval_status_t est = b_encoder_emit_repair(enc, &req, wire67, sizeof(wire67), &frame);
                    if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt_emit)) { rc = 1; break; }
                    if (est != SERVAL_OK || frame.bytes != 67u) { rc = 1; break; }
                    if (is_timed_ep) {
                        ctx->wire_bytes_emitted += static_cast<uint64_t>(frame.bytes);
                        if (ctx->n_emit < ctx->max_rep) ctx->emit_ns[ctx->n_emit++] = static_cast<double>(dt_emit);
                    }

                    uint64_t dec_rep_dt = 0u;
                    serval_status_t dst = SERVAL_DRAIN;
                    for (uint32_t tries = 0u; tries < 16u; ++tries) {
                        uint64_t t2 = 0u, t3 = 0u, dt_r = 0u;
                        if (!now_ns(&t2)) { rc = 1; break; }
                        dst = b_decoder_add_repair(dec, frame.end, wire67, frame.bytes);
                        if (!now_ns(&t3) || !checked_elapsed_ns(t2, t3, &dt_r)) { rc = 1; break; }
                        dec_rep_dt += dt_r;
                        if (dst != SERVAL_DRAIN) break;
                        uint32_t drained = 0u;
                        if (!drain_t32(&drained) || drained == 0u) { rc = 1; break; }
                    }
                    if (rc != 0) break;
                    if (dst != SERVAL_OK && dst != SERVAL_DEFERRED) { rc = 1; break; }
                    if (is_timed_ep && ctx->n_dec_rep < ctx->max_rep) {
                        ctx->dec_rep_ns[ctx->n_dec_rep++] = static_cast<double>(dec_rep_dt);
                    }
                    if (!drain_t32(nullptr)) { rc = 1; break; }
                    ++rords[st_i];
                }
                if (rc == 0 && rec_mask != expected_mask) {
                    std::fprintf(stderr, "[ERROR] t32 incomplete burst recovery: mask=0x%x expected=0x%x\n",
                                 rec_mask, expected_mask);
                    rc = 1;
                }
            }
            seq_base += cycle;
        }
    }

    if (!synchronized_timed) {
        if (rc != 0) spin_barrier_abort(ctx->barrier);
        else if (!spin_barrier_wait(ctx->barrier)) rc = 1;
    } else {
        uint64_t wall_t1 = 0u, wall_dt = 0u;
        if (!now_ns(&wall_t1) || !checked_elapsed_ns(wall_t0, wall_t1, &wall_dt)) {
            rc = 1;
        } else {
            ctx->timed_wall_ns = wall_dt;
        }
    }

    for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
        if (encs[st_i] != nullptr) serval_encoder_destroy(encs[st_i]);
        if (decs[st_i] != nullptr) serval_decoder_destroy(decs[st_i]);
    }
    free_aligned_64(enc_ws_all);
    free_aligned_64(dec_ws_all);
    free_aligned_64(src_pool);
    std::free(src_lens);
    ctx->rc = rc;
}

static int run_sweep_tiny(const CliConfig& cfg, const char* suite_name) {
    if (cfg.s_set && cfg.s != 64u) {
        std::fprintf(stderr, "[ERROR] %s requires --s 64 (67B variable-length Tiny framing)\n", suite_name);
        return 2;
    }
    if (cfg.w_set && (cfg.w == 0u || cfg.w > 128u)) {
        std::fprintf(stderr, "[ERROR] %s requires --w in 1..128 (got %u)\n", suite_name, cfg.w);
        return 2;
    }
    if (cfg.burst < 1u || cfg.burst > 3u) {
        std::fprintf(stderr, "[ERROR] %s requires --burst in 1..3 (got %u)\n", suite_name, cfg.burst);
        return 2;
    }
    if (cfg.threads == 0u || cfg.threads > kMaxBenchThreads) {
        std::fprintf(stderr, "[ERROR] %s requires --threads in 1..%u (got %u)\n",
                     suite_name, kMaxBenchThreads, cfg.threads);
        return 2;
    }

    serval_stream_params_t params{};
    serval_decoder_limits_t dec_limits{};
    serval_plan_t plan{};
    serval_stream_params_default(&params);
    serval_decoder_limits_default(&dec_limits);
    params.window_packets = cfg.w_set ? cfg.w : 64u;
    params.max_packet_bytes = 64u;
    params.mode = SERVAL_MODE_TINY;
    params.framing = SERVAL_VARLEN;
    params.epoch = 1u;
    make_code_seed(params.code_seed, cfg.seed ^ UINT64_C(0x3333));
    dec_limits.isa = static_cast<serval_isa_t>(cfg.isa);

    const serval_status_t pst = b_plan(&params, &dec_limits, &plan);
    if (pst == SERVAL_UNSUPPORTED) {
        std::fprintf(stderr, "[UNSUPPORTED] suite=%s is not supported in this configuration\n",
                     suite_name);
        return 3;
    }
    if (pst != SERVAL_OK) {
        std::fprintf(stderr, "[ERROR] %s serval_plan failed (%d)\n",
                     suite_name, pst);
        return 1;
    }
    const size_t enc_ws_bytes = plan.encoder_workspace_bytes;
    const size_t dec_ws_bytes = plan.decoder_workspace_bytes;

    const uint32_t spt = cfg.cold ? kColdStreamsPerThread : 1u;
    const char* cache_regime = cfg.cold ? "Cold_SFU_32x" : "L1_L2_warm";
    const uint32_t warmup_epochs = cfg.smoke ? 0u : cfg.warmup;
    const uint32_t epochs = cfg.smoke ? 2u : cfg.reps;
    const uint32_t srcs_per_epoch = 160u;

    size_t per_stream_add = 0u, per_stream_rep = 0u;
    size_t worker_max_add = 0u, worker_max_rep = 0u;
    size_t total_max_add = 0u, total_max_rep = 0u;
    if (!checked_mul_sz(static_cast<size_t>(epochs), static_cast<size_t>(srcs_per_epoch), &per_stream_add) ||
        !checked_mul_sz(static_cast<size_t>(epochs), size_t{120u}, &per_stream_rep) ||
        !checked_mul_sz(per_stream_add, static_cast<size_t>(spt), &worker_max_add) ||
        !checked_mul_sz(per_stream_rep, static_cast<size_t>(spt), &worker_max_rep) ||
        !checked_mul_sz(worker_max_add, static_cast<size_t>(cfg.threads), &total_max_add) ||
        !checked_mul_sz(worker_max_rep, static_cast<size_t>(cfg.threads), &total_max_rep)) {
        std::fprintf(stderr, "[ERROR] t32 sample size overflow\n");
        return 2;
    }

    double* all_add_ns = static_cast<double*>(std::calloc(total_max_add, sizeof(double)));
    double* all_emit_ns = static_cast<double*>(std::calloc(total_max_rep, sizeof(double)));
    double* all_dec_rep_ns = static_cast<double*>(std::calloc(total_max_rep, sizeof(double)));
    double* all_pop_ns = static_cast<double*>(std::calloc(total_max_rep, sizeof(double)));
    TinyWorkerCtx* ctxs = static_cast<TinyWorkerCtx*>(std::calloc(cfg.threads, sizeof(TinyWorkerCtx)));
    if (!all_add_ns || !all_emit_ns || !all_dec_rep_ns || !all_pop_ns || !ctxs) {
        std::fprintf(stderr, "[ERROR] t32 sample pool allocation failed\n");
        std::free(all_add_ns); std::free(all_emit_ns);
        std::free(all_dec_rep_ns); std::free(all_pop_ns);
        std::free(ctxs);
        return 1;
    }

    SimpleSpinBarrier barrier{};
    spin_barrier_init(&barrier, cfg.threads);
    for (uint32_t t = 0u; t < cfg.threads; ++t) {
        ctxs[t].cfg = &cfg;
        ctxs[t].suite_name = suite_name;
        ctxs[t].params = params;
        ctxs[t].dec_limits = dec_limits;
        ctxs[t].enc_ws_bytes = enc_ws_bytes;
        ctxs[t].dec_ws_bytes = dec_ws_bytes;
        ctxs[t].tid = t;
        ctxs[t].streams_per_thread = spt;
        ctxs[t].warmup_epochs = warmup_epochs;
        ctxs[t].epochs = epochs;
        ctxs[t].barrier = &barrier;
        ctxs[t].add_ns = all_add_ns + static_cast<size_t>(t) * worker_max_add;
        ctxs[t].emit_ns = all_emit_ns + static_cast<size_t>(t) * worker_max_rep;
        ctxs[t].dec_rep_ns = all_dec_rep_ns + static_cast<size_t>(t) * worker_max_rep;
        ctxs[t].pop_ns = all_pop_ns + static_cast<size_t>(t) * worker_max_rep;
        ctxs[t].max_add = worker_max_add;
        ctxs[t].max_rep = worker_max_rep;
    }

    int rc = run_worker_pool(cfg.threads, tiny_worker_run, ctxs, sizeof(TinyWorkerCtx), &barrier) ? 0 : 1;

    size_t merged_add = 0u, merged_emit = 0u, merged_dec = 0u, merged_pop = 0u;
    uint64_t total_wire_bytes = 0u;
    uint64_t total_payload_bytes = 0u;
    uint64_t max_wall_ns = 0u;
    uint32_t combined_len_mask = 0x1Fu;

    for (uint32_t t = 0u; t < cfg.threads; ++t) {
        if (ctxs[t].rc != 0) rc = ctxs[t].rc;
        if (t > 0u) {
            if (ctxs[t].n_add > 0u) {
                std::memmove(all_add_ns + merged_add, ctxs[t].add_ns, ctxs[t].n_add * sizeof(double));
            }
            if (ctxs[t].n_emit > 0u) {
                std::memmove(all_emit_ns + merged_emit, ctxs[t].emit_ns, ctxs[t].n_emit * sizeof(double));
            }
            if (ctxs[t].n_dec_rep > 0u) {
                std::memmove(all_dec_rep_ns + merged_dec, ctxs[t].dec_rep_ns, ctxs[t].n_dec_rep * sizeof(double));
            }
            if (ctxs[t].n_pop > 0u) {
                std::memmove(all_pop_ns + merged_pop, ctxs[t].pop_ns, ctxs[t].n_pop * sizeof(double));
            }
        }
        merged_add += ctxs[t].n_add;
        merged_emit += ctxs[t].n_emit;
        merged_dec += ctxs[t].n_dec_rep;
        merged_pop += ctxs[t].n_pop;
        total_wire_bytes += ctxs[t].wire_bytes_emitted;
        total_payload_bytes += ctxs[t].payload_bytes_processed;
        if (ctxs[t].timed_wall_ns > max_wall_ns) max_wall_ns = ctxs[t].timed_wall_ns;
        combined_len_mask &= ctxs[t].dropped_len_mask;
    }

    if (rc == 0 && combined_len_mask != 0x1Fu) {
        std::fprintf(stderr, "[ERROR] t32 did not exercise all 5 variable payload lengths (mask=0x%x)\n",
                     combined_len_mask);
        rc = 1;
    }

    if (rc == 0) {
        const DistStats s_add = compute_stats(all_add_ns, merged_add);
        const DistStats s_emit = compute_stats(all_emit_ns, merged_emit);
        const DistStats s_dec = compute_stats(all_dec_rep_ns, merged_dec);
        const DistStats s_pop = compute_stats(all_pop_ns, merged_pop);
        const double agg_gbs = (max_wall_ns > 0u)
            ? (static_cast<double>(total_payload_bytes) / static_cast<double>(max_wall_ns))
            : 0.0;
        const uint32_t verified_flag = cfg.verify ? 1u : 0u;

        std::printf(
            "bench_serval suite=%s isa=%s W=%u S=64 burst=%u threads=%u cache_regime=%s streams_per_thread=%u "
            "enc_ws=%zu dec_ws=%zu emits=%zu %s_wire_bytes_emitted=%llu len_mix_mask=0x%x "
            "add_p50_ns=%.1f add_p99_ns=%.1f "
            "emit_p10_ns=%.1f emit_p50_ns=%.1f emit_p90_ns=%.1f emit_p99_ns=%.1f emit_max_ns=%.1f "
            "dec_rep_p50_ns=%.1f dec_rep_p99_ns=%.1f pop_p50_ns=%.1f agg_gbs=%.4f verified=%u\n",
            suite_name, cfg.isa_name, params.window_packets, cfg.burst, cfg.threads, cache_regime, spt,
            enc_ws_bytes, dec_ws_bytes, merged_emit,
            suite_name, static_cast<unsigned long long>(total_wire_bytes), combined_len_mask,
            s_add.p50, s_add.p99,
            s_emit.p10, s_emit.p50, s_emit.p90, s_emit.p99, s_emit.max_val,
            s_dec.p50, s_dec.p99, s_pop.p50, agg_gbs, verified_flag);
    }

    std::free(all_add_ns);
    std::free(all_emit_ns);
    std::free(all_dec_rep_ns);
    std::free(all_pop_ns);
    std::free(ctxs);
    return rc;
}


// ============================================================================
// Sweep 4 (sym): Opt-In Symmetric Channel Loss (Sources + Repairs Both Dropped)
//   - Zero changes to existing m2 / r4 / t32 / all paths, defaults, or floors.
//   - Blind open-loop sender emits inline rolling R4 repairs at repair_pct%
//     plus a fixed end-of-pass SERVAL_TAIL flush; independent SplitMix64 draws
//     drop BOTH source packets (loss_pct%) and emitted repair frames
//     (repair_loss_pct%, equal to loss_pct% under --symmetric-loss).
//   - Reports stream_goodput_gbs, rebuilt_output_gbs (erased_recovered_bytes / dec_ns),
//     emitted_repair_gbs (emitted_repair_bytes / enc_ns), sources_dropped,
//     repairs_dropped, repairs_received, dependent_repairs, and rank_collisions.
// ============================================================================

struct SymPopRec {
    uint32_t st_i;
    uint32_t seq;
};

struct SymWorkerCtx {
    const CliConfig* cfg;
    serval_stream_params_t params;
    serval_decoder_limits_t dec_limits;
    size_t enc_ws_bytes;
    size_t dec_ws_bytes;
    uint32_t src_loss_pct;
    uint32_t rep_loss_pct;
    uint32_t repair_pct;
    uint32_t tail_repairs;
    uint32_t tid;
    uint32_t streams_per_thread;
    uint32_t warmup_passes;
    uint32_t timed_passes;
    uint32_t per_pass_srcs;
    uint32_t max_repairs_per_stream;
    SimpleSpinBarrier* barrier;

    double* emit_ns;
    size_t max_emit_samples;
    size_t n_emit;

    double* add_src_ns;
    size_t max_src_samples;
    size_t n_add_src;

    double* add_rep_ns;
    size_t max_rep_samples;
    size_t n_add_rep;

    uint64_t* pass_enc_ns;
    uint64_t* pass_dec_ns;

    uint64_t sources_total;
    uint64_t sources_dropped;
    uint64_t sources_recovered;
    uint64_t repairs_emitted;
    uint64_t repairs_dropped;
    uint64_t repairs_received;
    uint64_t dependent_repairs;
    uint64_t rank_collisions;
    uint64_t emitted_repair_bytes;
    uint64_t erased_recovered_bytes;
    uint64_t verified_checks;
    int rc;
};

static bool sym_timed_drain(serval_decoder_t* dec,
                            uint32_t st_i,
                            uint32_t total_srcs,
                            size_t pkt_bytes,
                            uint8_t* pop_pool,
                            uint8_t* scratch_pop,
                            SymPopRec* pop_recs,
                            size_t max_pop_recs,
                            size_t* io_pop_cnt,
                            uint8_t* popped_flags_st,
                            uint64_t* io_pass_dec_ns,
                            uint32_t* out_drained) {
    uint32_t cnt = 0u;
    for (;;) {
        const size_t idx = *io_pop_cnt;
        uint8_t* pdst = (idx < max_pop_recs) ? (pop_pool + idx * pkt_bytes) : scratch_pop;
        serval_packet_t pkt{};
        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
        if (!now_ns(&t0)) return false;
        const serval_status_t pst = b_decoder_pop_recovered(dec, pdst, pkt_bytes, &pkt);
        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) return false;
        *io_pass_dec_ns += dt;
        if (pst == SERVAL_EMPTY) {
            if (out_drained != nullptr) *out_drained = cnt;
            return true;
        }
        if (pst != SERVAL_OK || pkt.seq >= total_srcs || pkt.bytes != pkt_bytes || idx >= max_pop_recs) {
            return false;
        }
        if (popped_flags_st[pkt.seq] != 0u) {
            return false;
        }
        popped_flags_st[pkt.seq] = 1u;
        pop_recs[idx].st_i = st_i;
        pop_recs[idx].seq = static_cast<uint32_t>(pkt.seq);
        *io_pop_cnt = idx + 1u;
        ++cnt;
    }
}

static void sym_worker_fn(void* arg) {
    SymWorkerCtx* ctx = static_cast<SymWorkerCtx*>(arg);
    const CliConfig& cfg = *ctx->cfg;
    const uint32_t spt = ctx->streams_per_thread;
    const uint32_t total_srcs = ctx->per_pass_srcs;
    const size_t pkt_bytes = static_cast<size_t>(cfg.s);
    const size_t wire_stride = align_up_64(pkt_bytes + 64u);
    const uint64_t tid_salt = static_cast<uint64_t>(ctx->tid + 1u) * UINT64_C(0xD1B54A32D192ED03);

    size_t enc_total_ws = 0u, dec_total_ws = 0u, src_pool_bytes = 0u;
    size_t flags_bytes = 0u, total_rep_slots = 0u, rep_pool_bytes = 0u;
    size_t pop_pool_bytes = 0u, pop_recs_bytes = 0u;
    size_t rep_meta_u32_bytes = 0u;
    if (!checked_mul_sz(ctx->enc_ws_bytes, static_cast<size_t>(spt), &enc_total_ws) ||
        !checked_mul_sz(ctx->dec_ws_bytes, static_cast<size_t>(spt), &dec_total_ws) ||
        !checked_mul_sz(static_cast<size_t>(total_srcs), pkt_bytes, &src_pool_bytes) ||
        !checked_mul_sz(static_cast<size_t>(spt), static_cast<size_t>(total_srcs), &flags_bytes) ||
        !checked_mul_sz(static_cast<size_t>(spt), static_cast<size_t>(ctx->max_repairs_per_stream), &total_rep_slots) ||
        !checked_mul_sz(total_rep_slots, wire_stride, &rep_pool_bytes) ||
        !checked_mul_sz(flags_bytes, pkt_bytes, &pop_pool_bytes) ||
        !checked_mul_sz(flags_bytes, sizeof(SymPopRec), &pop_recs_bytes) ||
        !checked_mul_sz(total_rep_slots, sizeof(uint32_t), &rep_meta_u32_bytes)) {
        ctx->rc = 2;
        spin_barrier_abort(ctx->barrier);
        return;
    }

    uint8_t* enc_ws_all = alloc_aligned_64(enc_total_ws);
    uint8_t* dec_ws_all = alloc_aligned_64(dec_total_ws);
    uint8_t* src_pool = alloc_aligned_64(src_pool_bytes);
    uint8_t* rep_pool = alloc_aligned_64(rep_pool_bytes);
    uint8_t* pop_pool = alloc_aligned_64(pop_pool_bytes);
    uint8_t* scratch_pop = alloc_aligned_64(pkt_bytes + 64u);
    uint8_t* src_drop_all = static_cast<uint8_t*>(std::calloc(flags_bytes, 1u));
    uint8_t* popped_all = static_cast<uint8_t*>(std::calloc(flags_bytes, 1u));
    uint8_t* emit_cnt_seq = static_cast<uint8_t*>(std::calloc(total_srcs, 1u));
    uint8_t* rep_drop_all = static_cast<uint8_t*>(std::calloc(total_rep_slots, 1u));
    uint32_t* rep_len_all = static_cast<uint32_t*>(std::malloc(rep_meta_u32_bytes));
    SymPopRec* pop_recs = static_cast<SymPopRec*>(std::malloc(pop_recs_bytes));

    if (!enc_ws_all || !dec_ws_all || !src_pool || !rep_pool || !pop_pool || !scratch_pop ||
        !src_drop_all || !popped_all || !emit_cnt_seq || !rep_drop_all || !rep_len_all || !pop_recs) {
        free_aligned_64(enc_ws_all); free_aligned_64(dec_ws_all);
        free_aligned_64(src_pool); free_aligned_64(rep_pool);
        free_aligned_64(pop_pool); free_aligned_64(scratch_pop);
        std::free(src_drop_all); std::free(popped_all); std::free(emit_cnt_seq);
        std::free(rep_drop_all); std::free(rep_len_all); std::free(pop_recs);
        ctx->rc = 1;
        spin_barrier_abort(ctx->barrier);
        return;
    }

    const uint64_t pkt_seed = cfg.seed ^ tid_salt;
    for (uint32_t i = 0u; i < total_srcs; ++i) {
        fill_seq_unique_packet(src_pool + static_cast<size_t>(i) * pkt_bytes, pkt_bytes, pkt_seed, i);
    }

    // Precompute blind open-loop inline repair emission schedule (depends ONLY on repair_pct!)
    uint32_t inline_repairs_per_stream = 0u;
    {
        uint32_t acc = 0u;
        for (uint32_t seq = 0u; seq < total_srcs; ++seq) {
            acc += ctx->repair_pct;
            uint8_t c = 0u;
            while (acc >= 100u) {
                acc -= 100u;
                ++c;
                ++inline_repairs_per_stream;
            }
            emit_cnt_seq[seq] = c;
        }
    }
    const uint32_t emits_per_stream = inline_repairs_per_stream + ctx->tail_repairs;
    if (emits_per_stream > ctx->max_repairs_per_stream) {
        free_aligned_64(enc_ws_all); free_aligned_64(dec_ws_all);
        free_aligned_64(src_pool); free_aligned_64(rep_pool);
        free_aligned_64(pop_pool); free_aligned_64(scratch_pop);
        std::free(src_drop_all); std::free(popped_all); std::free(emit_cnt_seq);
        std::free(rep_drop_all); std::free(rep_len_all); std::free(pop_recs);
        ctx->rc = 2;
        spin_barrier_abort(ctx->barrier);
        return;
    }

    serval_encoder_t* encs[kColdStreamsPerThread]{};
    serval_decoder_t* decs[kColdStreamsPerThread]{};
    int rc = 0;
    for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
        serval_stream_params_t p_st = ctx->params;
        make_code_seed(p_st.code_seed, (cfg.seed ^ tid_salt) + static_cast<uint64_t>(st_i) * UINT64_C(0x1111));
        uint8_t* ews = enc_ws_all + static_cast<size_t>(st_i) * ctx->enc_ws_bytes;
        uint8_t* dws = dec_ws_all + static_cast<size_t>(st_i) * ctx->dec_ws_bytes;
        if (b_encoder_create(&p_st, ctx->dec_limits.isa, ews, ctx->enc_ws_bytes, &encs[st_i]) != SERVAL_OK ||
            b_decoder_create(&p_st, &ctx->dec_limits, dws, ctx->dec_ws_bytes, &decs[st_i]) != SERVAL_OK) {
            rc = 1;
            break;
        }
    }
    if (rc != 0) {
        spin_barrier_abort(ctx->barrier);
    }

    for (uint32_t pass_idx = 0u; rc == 0 && pass_idx < ctx->warmup_passes + ctx->timed_passes; ++pass_idx) {
        const bool is_timed = (pass_idx >= ctx->warmup_passes);
        std::memset(src_drop_all, 0, flags_bytes);
        std::memset(popped_all, 0, flags_bytes);
        std::memset(rep_drop_all, 0, total_rep_slots);

        uint64_t pass_src_dropped = 0u;
        uint64_t pass_rep_dropped = 0u;
        for (uint32_t st_i = 0u; st_i < spt; ++st_i) {
            const uint64_t ep_id = static_cast<uint64_t>(pass_idx) * static_cast<uint64_t>(spt) + st_i + 1u;
            if (b_encoder_reset(encs[st_i], ep_id) != SERVAL_OK ||
                b_decoder_reset(decs[st_i], ep_id) != SERVAL_OK) {
                rc = 1;
                break;
            }
            const uint64_t ps = (cfg.seed ^ tid_salt) + ep_id * UINT64_C(0x9E3779B97F4A7C15);
            uint64_t rng_src = ps ^ UINT64_C(0xCAFEBABE12345678);
            uint64_t rng_rep = ps ^ UINT64_C(0x55AA55AA13579BDF);

            uint8_t* sdrop = src_drop_all + static_cast<size_t>(st_i) * total_srcs;
            for (uint32_t seq = 0u; seq < total_srcs; ++seq) {
                if ((splitmix64_next(&rng_src) % 100u) < ctx->src_loss_pct) {
                    sdrop[seq] = 1u;
                    ++pass_src_dropped;
                }
            }
            uint8_t* rdrop = rep_drop_all + static_cast<size_t>(st_i) * emits_per_stream;
            for (uint32_t r = 0u; r < emits_per_stream; ++r) {
                if ((splitmix64_next(&rng_rep) % 100u) < ctx->rep_loss_pct) {
                    rdrop[r] = 1u;
                    ++pass_rep_dropped;
                }
            }
        }
        if (rc != 0) {
            spin_barrier_abort(ctx->barrier);
            break;
        }

        // -------------------------------------------------------------------
        // Phase 1 (TIMED ENCODER): Blind open-loop add_source + emit_repair
        // -------------------------------------------------------------------
        if (!spin_barrier_wait(ctx->barrier)) { rc = 1; break; }
        uint64_t pass_enc_ns = 0u;
        uint64_t pass_rep_emitted = 0u;
        uint64_t pass_rep_bytes = 0u;
        const serval_request_t req_norm{SERVAL_NORMAL, 0u, 0u};
        const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};

        for (uint32_t st_i = 0u; rc == 0 && st_i < spt; ++st_i) {
            uint32_t r_ord = 0u;
            const size_t base_slot = static_cast<size_t>(st_i) * emits_per_stream;
            for (uint32_t seq = 0u; seq < total_srcs; ++seq) {
                const uint8_t* sptr = src_pool + static_cast<size_t>(seq) * pkt_bytes;
                uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                if (!now_ns(&t0)) { rc = 1; break; }
                const serval_status_t ast = b_encoder_add_source(encs[st_i], seq, sptr, pkt_bytes, SERVAL_HIGH);
                if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt) || ast != SERVAL_OK) { rc = 1; break; }
                pass_enc_ns += dt;

                const uint32_t c_here = emit_cnt_seq[seq];
                for (uint32_t c = 0u; c < c_here; ++c) {
                    const size_t slot = base_slot + r_ord;
                    uint8_t* wdst = rep_pool + slot * wire_stride;
                    serval_frame_t frame{};
                    uint64_t e0 = 0u, e1 = 0u, edt = 0u;
                    if (!now_ns(&e0)) { rc = 1; break; }
                    const serval_status_t est = b_encoder_emit_repair(encs[st_i], &req_norm, wdst, wire_stride, &frame);
                    if (!now_ns(&e1) || !checked_elapsed_ns(e0, e1, &edt) || est != SERVAL_OK || frame.bytes < pkt_bytes) {
                        rc = 1;
                        break;
                    }
                    pass_enc_ns += edt;
                    rep_len_all[slot] = frame.bytes;
                    ++r_ord;
                    ++pass_rep_emitted;
                    pass_rep_bytes += pkt_bytes;
                    if (is_timed && ctx->n_emit < ctx->max_emit_samples) {
                        ctx->emit_ns[ctx->n_emit++] = static_cast<double>(edt);
                    }
                }
                if (rc != 0) break;
            }
            for (uint32_t tr = 0u; rc == 0 && tr < ctx->tail_repairs; ++tr) {
                const size_t slot = base_slot + r_ord;
                uint8_t* wdst = rep_pool + slot * wire_stride;
                serval_frame_t frame{};
                uint64_t e0 = 0u, e1 = 0u, edt = 0u;
                if (!now_ns(&e0)) { rc = 1; break; }
                const serval_status_t est = b_encoder_emit_repair(encs[st_i], &req_tail, wdst, wire_stride, &frame);
                if (!now_ns(&e1) || !checked_elapsed_ns(e0, e1, &edt) || est != SERVAL_OK || frame.bytes < pkt_bytes) {
                    rc = 1;
                    break;
                }
                pass_enc_ns += edt;
                rep_len_all[slot] = frame.bytes;
                ++r_ord;
                ++pass_rep_emitted;
                pass_rep_bytes += pkt_bytes;
                if (is_timed && ctx->n_emit < ctx->max_emit_samples) {
                    ctx->emit_ns[ctx->n_emit++] = static_cast<double>(edt);
                }
            }
        }
        if (rc != 0) {
            spin_barrier_abort(ctx->barrier);
            break;
        }
        if (!spin_barrier_wait(ctx->barrier)) { rc = 1; break; }

        // -------------------------------------------------------------------
        // Phase 2 (TIMED DECODER): Ingest surviving sources AND surviving repairs
        // -------------------------------------------------------------------
        if (!spin_barrier_wait(ctx->barrier)) { rc = 1; break; }
        uint64_t pass_dec_ns = 0u;
        uint64_t pass_rep_received = 0u;
        uint64_t pass_dep_repairs = 0u;
        uint64_t pass_rank_collisions = 0u;
        size_t pop_cnt = 0u;

        for (uint32_t st_i = 0u; rc == 0 && st_i < spt; ++st_i) {
            const uint8_t* sdrop = src_drop_all + static_cast<size_t>(st_i) * total_srcs;
            uint8_t* pflags = popped_all + static_cast<size_t>(st_i) * total_srcs;
            const uint8_t* rdrop = rep_drop_all + static_cast<size_t>(st_i) * emits_per_stream;
            const size_t base_slot = static_cast<size_t>(st_i) * emits_per_stream;
            uint32_t r_ord = 0u;

            for (uint32_t seq = 0u; seq < total_srcs; ++seq) {
                if (sdrop[seq] == 0u) {
                    const uint8_t* sptr = src_pool + static_cast<size_t>(seq) * pkt_bytes;
                    uint64_t call_dt = 0u;
                    serval_status_t dst = SERVAL_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u; ++tries) {
                        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                        if (!now_ns(&t0)) { rc = 1; break; }
                        dst = b_decoder_add_source(decs[st_i], seq, sptr, pkt_bytes, SERVAL_HIGH);
                        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
                        pass_dec_ns += dt;
                        call_dt += dt;
                        if (dst != SERVAL_DRAIN) break;
                        uint32_t dr = 0u;
                        if (!sym_timed_drain(decs[st_i], st_i, total_srcs, pkt_bytes, pop_pool, scratch_pop,
                                             pop_recs, flags_bytes, &pop_cnt, pflags, &pass_dec_ns, &dr) || dr == 0u) {
                            rc = 1;
                            break;
                        }
                    }
                    if (rc != 0 || (dst != SERVAL_OK && dst != SERVAL_DUPLICATE)) { rc = 1; break; }
                    if (is_timed && ctx->n_add_src < ctx->max_src_samples) {
                        ctx->add_src_ns[ctx->n_add_src++] = static_cast<double>(call_dt);
                    }
                    if (!sym_timed_drain(decs[st_i], st_i, total_srcs, pkt_bytes, pop_pool, scratch_pop,
                                         pop_recs, flags_bytes, &pop_cnt, pflags, &pass_dec_ns, nullptr)) {
                        rc = 1;
                        break;
                    }
                }

                const uint32_t reps_now = static_cast<uint32_t>(emit_cnt_seq[seq]) +
                                          ((seq + 1u == total_srcs) ? ctx->tail_repairs : 0u);
                for (uint32_t c = 0u; c < reps_now; ++c) {
                    const uint32_t cur_r = r_ord++;
                    if (rdrop[cur_r] != 0u) {
                        continue; // Repair packet lost on the symmetric channel!
                    }
                    ++pass_rep_received;

                    const size_t slot = base_slot + cur_r;
                    const uint8_t* wptr = rep_pool + slot * wire_stride;
                    const size_t wlen = static_cast<size_t>(rep_len_all[slot]);
                    uint64_t call_dt = 0u;
                    serval_status_t rst = SERVAL_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u; ++tries) {
                        uint64_t t0 = 0u, t1 = 0u, dt = 0u;
                        if (!now_ns(&t0)) { rc = 1; break; }
                        rst = b_decoder_add_repair(decs[st_i], static_cast<uint64_t>(seq) + 1u, wptr, wlen);
                        if (!now_ns(&t1) || !checked_elapsed_ns(t0, t1, &dt)) { rc = 1; break; }
                        pass_dec_ns += dt;
                        call_dt += dt;
                        if (rst != SERVAL_DRAIN) break;
                        uint32_t dr = 0u;
                        if (!sym_timed_drain(decs[st_i], st_i, total_srcs, pkt_bytes, pop_pool, scratch_pop,
                                             pop_recs, flags_bytes, &pop_cnt, pflags, &pass_dec_ns, &dr) || dr == 0u) {
                            rc = 1;
                            break;
                        }
                    }
                    if (rc != 0 || (rst != SERVAL_OK && rst != SERVAL_DEPENDENT && rst != SERVAL_DEFERRED)) {
                        rc = 1;
                        break;
                    }
                    if (rst == SERVAL_DEPENDENT) {
                        ++pass_dep_repairs;
                        const uint32_t win_lo = (seq + 1u > cfg.w) ? (seq + 1u - cfg.w) : 0u;
                        for (uint32_t ws = win_lo; ws <= seq; ++ws) {
                            if (sdrop[ws] != 0u && pflags[ws] == 0u) {
                                ++pass_rank_collisions;
                                break;
                            }
                        }
                    }
                    if (is_timed && ctx->n_add_rep < ctx->max_rep_samples) {
                        ctx->add_rep_ns[ctx->n_add_rep++] = static_cast<double>(call_dt);
                    }
                    if (!sym_timed_drain(decs[st_i], st_i, total_srcs, pkt_bytes, pop_pool, scratch_pop,
                                         pop_recs, flags_bytes, &pop_cnt, pflags, &pass_dec_ns, nullptr)) {
                        rc = 1;
                        break;
                    }
                }
                if (rc != 0) break;
            }
        }
        if (rc != 0) {
            spin_barrier_abort(ctx->barrier);
            break;
        }
        if (!spin_barrier_wait(ctx->barrier)) { rc = 1; break; }

        // -------------------------------------------------------------------
        // Phase 3 (UNTIMED): Bit-exact 100% recovery & memcmp verification
        // -------------------------------------------------------------------
        uint64_t pass_src_rec = 0u;
        for (size_t k = 0u; k < pop_cnt; ++k) {
            const uint32_t st_i = pop_recs[k].st_i;
            const uint32_t seq = pop_recs[k].seq;
            if (src_drop_all[static_cast<size_t>(st_i) * total_srcs + seq] != 0u) {
                ++pass_src_rec;
            }
            if (cfg.verify) {
                const uint8_t* got = pop_pool + k * pkt_bytes;
                const uint8_t* exp = src_pool + static_cast<size_t>(seq) * pkt_bytes;
                if (std::memcmp(got, exp, pkt_bytes) != 0) {
                    std::fprintf(stderr, "[VERIFY FAIL] sym payload mismatch tid=%u stream=%u seq=%u\n",
                                 ctx->tid, st_i, seq);
                    rc = 1;
                    break;
                }
                if (is_timed) ++ctx->verified_checks;
            }
        }
        if (rc == 0 && pass_src_rec != pass_src_dropped) {
            std::fprintf(stderr,
                         "[VERIFY FAIL] sym incomplete recovery tid=%u pass=%u: recovered=%llu dropped=%llu\n",
                         ctx->tid, pass_idx,
                         static_cast<unsigned long long>(pass_src_rec),
                         static_cast<unsigned long long>(pass_src_dropped));
            rc = 1;
        }
        if (rc != 0) {
            spin_barrier_abort(ctx->barrier);
            break;
        }

        if (is_timed) {
            const uint32_t tp = pass_idx - ctx->warmup_passes;
            ctx->pass_enc_ns[tp] = pass_enc_ns;
            ctx->pass_dec_ns[tp] = pass_dec_ns;
            ctx->sources_total += static_cast<uint64_t>(spt) * static_cast<uint64_t>(total_srcs);
            ctx->sources_dropped += pass_src_dropped;
            ctx->sources_recovered += pass_src_rec;
            ctx->repairs_emitted += pass_rep_emitted;
            ctx->repairs_dropped += pass_rep_dropped;
            ctx->repairs_received += pass_rep_received;
            ctx->dependent_repairs += pass_dep_repairs;
            ctx->rank_collisions += pass_rank_collisions;
            ctx->emitted_repair_bytes += pass_rep_bytes;
            ctx->erased_recovered_bytes += pass_src_rec * static_cast<uint64_t>(pkt_bytes);
        }
    }

    free_aligned_64(enc_ws_all); free_aligned_64(dec_ws_all);
    free_aligned_64(src_pool); free_aligned_64(rep_pool);
    free_aligned_64(pop_pool); free_aligned_64(scratch_pop);
    std::free(src_drop_all); std::free(popped_all); std::free(emit_cnt_seq);
    std::free(rep_drop_all); std::free(rep_len_all); std::free(pop_recs);
    ctx->rc = rc;
}

static int run_sym_single_cell(const CliConfig& cfg, FILE* csv_fp) {
    if (cfg.s < 4u || (cfg.s % 4u) != 0u) {
        std::fprintf(stderr, "[ERROR] sym requires --s >= 4 and multiple of 4 (got %u)\n", cfg.s);
        return 2;
    }
    const uint32_t src_loss = cfg.loss_pct;
    const uint32_t rep_loss = cfg.repair_loss_set ? cfg.repair_loss_pct : src_loss;
    if (src_loss >= 95u || rep_loss >= 95u) {
        std::fprintf(stderr, "[ERROR] sym requires loss and repair_loss < 95 (got %u, %u)\n", src_loss, rep_loss);
        return 2;
    }
    const uint32_t max_loss = (src_loss > rep_loss) ? src_loss : rep_loss;
    const uint32_t rep_pct = cfg.repair_pct_set
        ? cfg.repair_pct
        : ((max_loss == 0u) ? 10u : ((max_loss <= 5u) ? 10u : ((max_loss <= 10u) ? 20u : (max_loss * 2u + 5u))));
    const uint32_t tail_reps = (max_loss <= 5u) ? 8u : ((max_loss <= 10u) ? 12u : (max_loss + 8u));

    serval_stream_params_t params{};
    serval_decoder_limits_t dec_limits{};
    serval_plan_t plan{};
    serval_stream_params_default(&params);
    serval_decoder_limits_default(&dec_limits);
    params.window_packets = cfg.w;
    params.max_packet_bytes = cfg.s;
    params.mode = SERVAL_MODE_AUTO;
    params.framing = SERVAL_FIXED_SIZE;
    params.epoch = 1u;
    make_code_seed(params.code_seed, cfg.seed ^ UINT64_C(0x2222));

    dec_limits.isa = static_cast<serval_isa_t>(cfg.isa);
    if (cfg.w > dec_limits.max_active_erasures) {
        dec_limits.max_active_erasures = cfg.w;
    }
    if (cfg.reorder > 0u) {
        dec_limits.reorder_packets = (cfg.reorder < 32u) ? 32u : cfg.reorder;
    }

    const serval_status_t pst = b_plan(&params, &dec_limits, &plan);
    if (pst != SERVAL_OK) {
        std::fprintf(stderr, "[ERROR] sym b_plan(W=%u,S=%u) failed: %d (%s)\n",
                     cfg.w, cfg.s, pst, b_status_string(pst));
        return 1;
    }

    const uint32_t spt = cfg.cold ? kColdStreamsPerThread : 1u;
    const char* cache_regime = cfg.cold ? "Cold_SFU_32x" : "L1_L2_warm";
    const uint32_t warmup_passes = cfg.smoke ? 0u : cfg.warmup;
    const uint32_t timed_passes = cfg.smoke ? 1u : cfg.reps;
    const uint32_t per_pass_srcs = cfg.smoke ? (cfg.w + 256u) : (cfg.cold ? (cfg.w + 128u) : (cfg.w * 4u));
    const uint32_t max_reps = static_cast<uint32_t>(
        (static_cast<uint64_t>(per_pass_srcs) * static_cast<uint64_t>(rep_pct)) / 100u + tail_reps + 32u);

    size_t per_stream_srcs = 0u, per_stream_reps = 0u;
    size_t worker_srcs = 0u, worker_reps = 0u;
    size_t total_srcs_cap = 0u, total_reps_cap = 0u, total_pass_slots = 0u;
    if (!checked_mul_sz(static_cast<size_t>(timed_passes), static_cast<size_t>(per_pass_srcs), &per_stream_srcs) ||
        !checked_mul_sz(static_cast<size_t>(timed_passes), static_cast<size_t>(max_reps), &per_stream_reps) ||
        !checked_mul_sz(per_stream_srcs, static_cast<size_t>(spt), &worker_srcs) ||
        !checked_mul_sz(per_stream_reps, static_cast<size_t>(spt), &worker_reps) ||
        !checked_mul_sz(worker_srcs, static_cast<size_t>(cfg.threads), &total_srcs_cap) ||
        !checked_mul_sz(worker_reps, static_cast<size_t>(cfg.threads), &total_reps_cap) ||
        !checked_mul_sz(static_cast<size_t>(timed_passes), static_cast<size_t>(cfg.threads), &total_pass_slots)) {
        std::fprintf(stderr, "[ERROR] sym sample size overflow\n");
        return 2;
    }

    double* all_emit = static_cast<double*>(std::calloc(total_reps_cap, sizeof(double)));
    double* all_src = static_cast<double*>(std::calloc(total_srcs_cap, sizeof(double)));
    double* all_rep = static_cast<double*>(std::calloc(total_reps_cap, sizeof(double)));
    uint64_t* all_enc_ns = static_cast<uint64_t*>(std::calloc(total_pass_slots, sizeof(uint64_t)));
    uint64_t* all_dec_ns = static_cast<uint64_t*>(std::calloc(total_pass_slots, sizeof(uint64_t)));
    SymWorkerCtx* ctxs = static_cast<SymWorkerCtx*>(std::calloc(cfg.threads, sizeof(SymWorkerCtx)));
    if (!all_emit || !all_src || !all_rep || !all_enc_ns || !all_dec_ns || !ctxs) {
        std::free(all_emit); std::free(all_src); std::free(all_rep);
        std::free(all_enc_ns); std::free(all_dec_ns); std::free(ctxs);
        return 1;
    }

    SimpleSpinBarrier barrier{};
    spin_barrier_init(&barrier, cfg.threads);
    for (uint32_t t = 0u; t < cfg.threads; ++t) {
        ctxs[t].cfg = &cfg;
        ctxs[t].params = params;
        ctxs[t].dec_limits = dec_limits;
        ctxs[t].enc_ws_bytes = plan.encoder_workspace_bytes;
        ctxs[t].dec_ws_bytes = plan.decoder_workspace_bytes;
        ctxs[t].src_loss_pct = src_loss;
        ctxs[t].rep_loss_pct = rep_loss;
        ctxs[t].repair_pct = rep_pct;
        ctxs[t].tail_repairs = tail_reps;
        ctxs[t].tid = t;
        ctxs[t].streams_per_thread = spt;
        ctxs[t].warmup_passes = warmup_passes;
        ctxs[t].timed_passes = timed_passes;
        ctxs[t].per_pass_srcs = per_pass_srcs;
        ctxs[t].max_repairs_per_stream = max_reps;
        ctxs[t].barrier = &barrier;
        ctxs[t].emit_ns = all_emit + static_cast<size_t>(t) * worker_reps;
        ctxs[t].max_emit_samples = worker_reps;
        ctxs[t].add_src_ns = all_src + static_cast<size_t>(t) * worker_srcs;
        ctxs[t].max_src_samples = worker_srcs;
        ctxs[t].add_rep_ns = all_rep + static_cast<size_t>(t) * worker_reps;
        ctxs[t].max_rep_samples = worker_reps;
        ctxs[t].pass_enc_ns = all_enc_ns + static_cast<size_t>(t) * timed_passes;
        ctxs[t].pass_dec_ns = all_dec_ns + static_cast<size_t>(t) * timed_passes;
    }

    int rc = run_worker_pool(cfg.threads, sym_worker_fn, ctxs, sizeof(SymWorkerCtx), &barrier) ? 0 : 1;
    size_t m_emit = 0u, m_src = 0u, m_rep = 0u;
    uint64_t tot_srcs = 0u, tot_src_drop = 0u, tot_src_rec = 0u;
    uint64_t tot_rep_emit = 0u, tot_rep_drop = 0u, tot_rep_recv = 0u;
    uint64_t tot_dep = 0u, tot_coll = 0u;
    uint64_t tot_rep_bytes = 0u, tot_rec_bytes = 0u, tot_ver = 0u;

    for (uint32_t t = 0u; t < cfg.threads; ++t) {
        if (ctxs[t].rc != 0) rc = ctxs[t].rc;
        if (t > 0u) {
            std::memmove(all_emit + m_emit, ctxs[t].emit_ns, ctxs[t].n_emit * sizeof(double));
            std::memmove(all_src + m_src, ctxs[t].add_src_ns, ctxs[t].n_add_src * sizeof(double));
            std::memmove(all_rep + m_rep, ctxs[t].add_rep_ns, ctxs[t].n_add_rep * sizeof(double));
        }
        m_emit += ctxs[t].n_emit;
        m_src += ctxs[t].n_add_src;
        m_rep += ctxs[t].n_add_rep;
        tot_srcs += ctxs[t].sources_total;
        tot_src_drop += ctxs[t].sources_dropped;
        tot_src_rec += ctxs[t].sources_recovered;
        tot_rep_emit += ctxs[t].repairs_emitted;
        tot_rep_drop += ctxs[t].repairs_dropped;
        tot_rep_recv += ctxs[t].repairs_received;
        tot_dep += ctxs[t].dependent_repairs;
        tot_coll += ctxs[t].rank_collisions;
        tot_rep_bytes += ctxs[t].emitted_repair_bytes;
        tot_rec_bytes += ctxs[t].erased_recovered_bytes;
        tot_ver += ctxs[t].verified_checks;
    }

    uint64_t sync_enc_ns = 0u, sync_dec_ns = 0u;
    for (uint32_t p_i = 0u; p_i < timed_passes; ++p_i) {
        uint64_t max_e = 0u, max_d = 0u;
        for (uint32_t t = 0u; t < cfg.threads; ++t) {
            if (ctxs[t].pass_enc_ns[p_i] > max_e) max_e = ctxs[t].pass_enc_ns[p_i];
            if (ctxs[t].pass_dec_ns[p_i] > max_d) max_d = ctxs[t].pass_dec_ns[p_i];
        }
        sync_enc_ns += max_e;
        sync_dec_ns += max_d;
    }

    if (rc == 0) {
        const DistStats s_emit = compute_stats(all_emit, m_emit);
        const DistStats s_src = compute_stats(all_src, m_src);
        const DistStats s_rep = compute_stats(all_rep, m_rep);
        const double total_source_bytes = static_cast<double>(tot_srcs) * static_cast<double>(cfg.s);
        const double enc_stream_gbs = (sync_enc_ns > 0u) ? (total_source_bytes / static_cast<double>(sync_enc_ns)) : 0.0;
        const double emitted_repair_gbs = (sync_enc_ns > 0u) ? (static_cast<double>(tot_rep_bytes) / static_cast<double>(sync_enc_ns)) : 0.0;
        const double stream_goodput_gbs = (sync_dec_ns > 0u) ? (total_source_bytes / static_cast<double>(sync_dec_ns)) : 0.0;
        const double rebuilt_output_gbs = (sync_dec_ns > 0u) ? (static_cast<double>(tot_rec_bytes) / static_cast<double>(sync_dec_ns)) : 0.0;
        const uint32_t verified_flag =
            (cfg.verify && tot_src_rec == tot_src_drop && (tot_src_drop == 0u || tot_ver >= tot_src_drop)) ? 1u : 0u;
        if (cfg.verify && verified_flag != 1u) rc = 1;

        std::printf(
            "bench_serval suite=sym isa=%s W=%u S=%u loss=%u repair_loss=%u repair_pct=%u threads=%u cache_regime=%s streams_per_thread=%u "
            "enc_ws=%zu dec_ws=%zu sources_total=%llu sources_dropped=%llu sources_recovered=%llu "
            "repairs_emitted=%llu repairs_dropped=%llu repairs_received=%llu dependent_repairs=%llu rank_collisions=%llu "
            "emit_p50_ns=%.1f add_src_p50_ns=%.1f add_rep_p50_ns=%.1f "
            "enc_stream_gbs=%.4f emitted_repair_gbs=%.4f stream_goodput_gbs=%.4f rebuilt_output_gbs=%.4f verified=%u\n",
            cfg.isa_name, cfg.w, cfg.s, src_loss, rep_loss, rep_pct, cfg.threads, cache_regime, spt,
            plan.encoder_workspace_bytes, plan.decoder_workspace_bytes,
            static_cast<unsigned long long>(tot_srcs),
            static_cast<unsigned long long>(tot_src_drop),
            static_cast<unsigned long long>(tot_src_rec),
            static_cast<unsigned long long>(tot_rep_emit),
            static_cast<unsigned long long>(tot_rep_drop),
            static_cast<unsigned long long>(tot_rep_recv),
            static_cast<unsigned long long>(tot_dep),
            static_cast<unsigned long long>(tot_coll),
            s_emit.p50, s_src.p50, s_rep.p50,
            enc_stream_gbs, emitted_repair_gbs, stream_goodput_gbs, rebuilt_output_gbs, verified_flag);

        if (csv_fp != nullptr) {
            std::fprintf(csv_fp,
                "sym,%s,%u,%u,%u,%u,%u,%u,%s,%zu,%zu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.1f,%.1f,%.1f,%.4f,%.4f,%.4f,%.4f,%u\n",
                cfg.isa_name, cfg.w, cfg.s, src_loss, rep_loss, rep_pct, cfg.threads, cache_regime,
                plan.encoder_workspace_bytes, plan.decoder_workspace_bytes,
                static_cast<unsigned long long>(tot_srcs),
                static_cast<unsigned long long>(tot_src_drop),
                static_cast<unsigned long long>(tot_src_rec),
                static_cast<unsigned long long>(tot_rep_emit),
                static_cast<unsigned long long>(tot_rep_drop),
                static_cast<unsigned long long>(tot_rep_recv),
                static_cast<unsigned long long>(tot_dep),
                static_cast<unsigned long long>(tot_coll),
                s_emit.p50, s_src.p50, s_rep.p50,
                enc_stream_gbs, emitted_repair_gbs, stream_goodput_gbs, rebuilt_output_gbs, verified_flag);
            std::fflush(csv_fp);
        }
    }

    std::free(all_emit); std::free(all_src); std::free(all_rep);
    std::free(all_enc_ns); std::free(all_dec_ns); std::free(ctxs);
    return rc;
}

static int run_sweep_sym(const CliConfig& cfg) {
    FILE* csv_fp = nullptr;
    if (cfg.csv_out != nullptr) {
        csv_fp = std::fopen(cfg.csv_out, cfg.csv_append ? "a" : "w");
        if (csv_fp == nullptr) {
            std::fprintf(stderr, "[FATAL] Failed to open CSV output %s\n", cfg.csv_out);
            return 1;
        }
        if (!cfg.csv_append) {
            std::fprintf(csv_fp,
                "suite,isa,W,S,loss,repair_loss,repair_pct,threads,cache_regime,enc_ws,dec_ws,"
                "sources_total,sources_dropped,sources_recovered,repairs_emitted,repairs_dropped,"
                "repairs_received,dependent_repairs,rank_collisions,emit_p50_ns,add_src_p50_ns,"
                "add_rep_p50_ns,enc_stream_gbs,emitted_repair_gbs,stream_goodput_gbs,rebuilt_output_gbs,verified\n");
        }
    }

    int rc = 0;
    // If neither --w nor --loss was explicitly fixed on --suite sym, sweep the canonical
    // (W in {128, 1024} x loss in {5%, 10%}) symmetric-loss matrix (across 1T & 8T unless --threads fixed).
    if (!cfg.w_set && !cfg.loss_set) {
        const uint32_t ws[2] = {128u, 1024u};
        const uint32_t losses[2] = {5u, 10u};
        const uint32_t ths[2] = {1u, 8u};
        const uint32_t n_th = cfg.threads_set ? 1u : 2u;
        for (uint32_t ti = 0u; ti < n_th && rc == 0; ++ti) {
            for (uint32_t wi = 0u; wi < 2u && rc == 0; ++wi) {
                for (uint32_t li = 0u; li < 2u && rc == 0; ++li) {
                    CliConfig sub = cfg;
                    sub.threads = cfg.threads_set ? cfg.threads : ths[ti];
                    sub.w = ws[wi];
                    sub.w_set = true;
                    if (!cfg.s_set) sub.s = 1408u;
                    sub.loss_pct = losses[li];
                    sub.loss_set = true;
                    if (!cfg.repair_loss_set) sub.repair_loss_pct = losses[li];
                    rc |= run_sym_single_cell(sub, csv_fp);
                }
            }
        }
    } else {
        rc = run_sym_single_cell(cfg, csv_fp);
    }

    if (csv_fp != nullptr) {
        std::fclose(csv_fp);
    }
    return rc;
}

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --suite <m2|r4|t32|sym|all> [options]\n"
        "  --isa <auto|avx512_gfni|avx512|avx2_gfni|avx2|avx128|ssse3|neon|scalar>\n"
        "  --w <u32>          Window size (m2/r4: 64|128|256|512|1024|2048|4096|8192|16384; t32: 1..128)\n"
        "  --s <u32>          Packet bytes (m2/r4: 4..65536 mult of 4; t32: 64)\n"
        "  --loss <u32>       Loss percentage (0..100)\n"
        "  --reorder <u32>    Reorder jitter window for m2 (0..32)\n"
        "  --law <name>       R4 law: default\n"
        "  --cadence <u32>    R4 sources per repair (1..65536, default 4)\n"
        "  --rollovers <u32>  R4 full L-period bank rollovers (1..100000, default 300)\n"
        "  --burst <u32>      T32 contiguous burst erasures (1..3, default 3)\n"
        "  --threads <u32>    Concurrent worker threads (1..256, default 1)\n"
        "  --cold             Cold_SFU_32x cache regime (32 concurrent stream workspaces/thread)\n"
        "  --warmup <u32>     Warmup iterations (0..10000, default 2)\n"
        "  --reps <u32>       Timed repetitions (1..100000, default 15)\n"
        "  --seed <u64>       Deterministic seed (decimal unsigned 64-bit)\n"
        "  --smoke            Fast functional verification (no long timing loops)\n"
        "  --no-verify        Skip bit-exact verification (sets verified=0)\n"
        "  --symmetric-loss   Opt-in symmetric channel loss (drops repairs at --loss rate too)\n"
        "  --repair-loss-pct <u32> Explicit repair drop percentage (0..94, activates sym mode)\n"
        "  --repair-pct <u32> Sender inline repair rate %% for sym mode (default 10%%@5%%, 20%%@10%%)\n"
        "  --csv-out <path>   Write sym mode CSV rows (with header) to <path>\n"
        "  --csv-append <path> Append sym mode CSV rows (no header) to <path>\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    if (serval_version() == nullptr || serval_version()[0] == '\0') {
        std::fprintf(stderr, "[FATAL] serval_version() returned empty string\n");
        return 1;
    }
    if (!init_bench_serval_api()) {
        std::fprintf(stderr, "[FATAL] failed to resolve libserval entry points via dlsym\n");
        return 1;
    }

    CliConfig cfg{};
    cfg.suite = "all";
    cfg.isa = SERVAL_AUTO;
    cfg.isa_name = "auto";
    cfg.w = 1024u;
    cfg.w_set = false;
    cfg.s = 1408u;
    cfg.s_set = false;
    cfg.loss_pct = 10u;
    cfg.loss_set = false;
    cfg.reorder = 0u;
    cfg.law_name = "default";
    cfg.cadence = 4u;
    cfg.rollovers = 300u;
    cfg.burst = 3u;
    cfg.warmup = 2u;
    cfg.reps = 15u;
    cfg.seed = UINT64_C(0x53455256414C3030);
    cfg.threads = 1u;
    cfg.cold = false;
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
        } else if (std::strcmp(a, "--loss") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.loss_pct) || cfg.loss_pct > 100u) return 2;
            cfg.loss_set = true;
        } else if (std::strcmp(a, "--reorder") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.reorder) || cfg.reorder > 32u) return 2;
        } else if (std::strcmp(a, "--law") == 0) {
            cfg.law_name = need_val();
            if (std::strcmp(cfg.law_name, "default") != 0) {
                std::fprintf(stderr, "[FATAL] Unsupported --law '%s' (expected default)\n", cfg.law_name);
                return 2;
            }
        } else if (std::strcmp(a, "--cadence") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.cadence) || cfg.cadence == 0u || cfg.cadence > 65536u) return 2;
        } else if (std::strcmp(a, "--rollovers") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.rollovers) || cfg.rollovers == 0u || cfg.rollovers > 100000u) return 2;
        } else if (std::strcmp(a, "--burst") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.burst) || cfg.burst < 1u || cfg.burst > 3u) return 2;
        } else if (std::strcmp(a, "--warmup") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.warmup) || cfg.warmup > 10000u) return 2;
            cfg.warmup_set = true;
        } else if (std::strcmp(a, "--reps") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.reps) || cfg.reps == 0u || cfg.reps > 100000u) return 2;
            cfg.reps_set = true;
        } else if (std::strcmp(a, "--threads") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.threads) || cfg.threads == 0u || cfg.threads > kMaxBenchThreads) return 2;
            cfg.threads_set = true;
        } else if (std::strcmp(a, "--cold") == 0) {
            cfg.cold = true;
        } else if (std::strcmp(a, "--seed") == 0) {
            if (!parse_u64_strict(need_val(), &cfg.seed)) return 2;
        } else if (std::strcmp(a, "--smoke") == 0) {
            cfg.smoke = true;
        } else if (std::strcmp(a, "--no-verify") == 0) {
            cfg.verify = false;
        } else if (std::strcmp(a, "--symmetric-loss") == 0) {
            cfg.symmetric_loss = true;
        } else if (std::strcmp(a, "--repair-loss-pct") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.repair_loss_pct) || cfg.repair_loss_pct >= 95u) return 2;
            cfg.repair_loss_set = true;
        } else if (std::strcmp(a, "--repair-pct") == 0) {
            if (!parse_u32_strict(need_val(), &cfg.repair_pct) || cfg.repair_pct == 0u || cfg.repair_pct > 300u) return 2;
            cfg.repair_pct_set = true;
        } else if (std::strcmp(a, "--csv-out") == 0) {
            cfg.csv_out = need_val();
            cfg.csv_append = false;
        } else if (std::strcmp(a, "--csv-append") == 0) {
            cfg.csv_out = need_val();
            cfg.csv_append = true;
        } else {
            std::fprintf(stderr, "[FATAL] Unknown option: %s\n", a);
            return 2;
        }
    }

    const bool is_m2 = (std::strcmp(cfg.suite, "m2") == 0);
    const bool is_r4 = (std::strcmp(cfg.suite, "r4") == 0);
    const bool is_t32 = (std::strcmp(cfg.suite, "t32") == 0);
    const bool is_sym = (std::strcmp(cfg.suite, "sym") == 0);
    const bool is_all = (std::strcmp(cfg.suite, "all") == 0);
    if (!is_m2 && !is_r4 && !is_t32 && !is_sym && !is_all) {
        std::fprintf(stderr,
            "[FATAL] Unknown --suite '%s' (expected m2|r4|t32|sym|all)\n",
            cfg.suite);
        return 2;
    }

    if (cfg.isa == SERVAL_AUTO) {
        const serval_isa_t active = b_active_isa();
        if (b_isa_supported(active) == 0) {
            std::fprintf(stderr, "[FATAL] b_active_isa()=%u (%s) reported unsupported\n",
                         static_cast<unsigned>(active), canonical_isa_name(b_active_isa()));
            return 1;
        }
        cfg.isa = active;
        cfg.isa_name = canonical_isa_name(active);
    } else {
        if (b_isa_supported(static_cast<serval_isa_t>(cfg.isa)) == 0) {
            std::fprintf(stderr, "[UNSUPPORTED] requested --isa %s is not supported on this host (active=%s)\n",
                         cfg.isa_name, canonical_isa_name(b_active_isa()));
            return 3;
        }
    }

    if (is_sym || ((is_m2 || is_all) && (cfg.symmetric_loss || cfg.repair_loss_set))) {
        return run_sweep_sym(cfg);
    }
    if (is_m2) return run_sweep_m2(cfg);
    if (is_r4) return run_sweep_r4(cfg);
    if (is_t32) {
        return run_sweep_tiny(cfg, "t32");
    }

    // --suite all (all unified streaming suites: M2-DEC, R4, T32)
    int rc = 0;
    rc |= run_sweep_m2(cfg);
    rc |= run_sweep_r4(cfg);
    CliConfig t32_cfg = cfg;
    t32_cfg.w = 64u;
    t32_cfg.w_set = true;
    t32_cfg.s = 64u;
    t32_cfg.s_set = true;
    if (t32_cfg.burst > 3u) t32_cfg.burst = 3u;
    rc |= run_sweep_tiny(t32_cfg, "t32");
    return (rc == 0) ? 0 : 1;
}
