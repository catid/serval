#ifndef SERVAL_SERVAL_C_H
#define SERVAL_SERVAL_C_H

/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Zero-dependency C99 / C11 / C++20 FFI for Serval (cheetah-rateless):
 *   - v1 Mode 2: Zero-Delay Causal Sliding-Window Streaming FEC
 *                (serval_stream_encoder_t / serval_stream_decoder_t)
 *   - v2 Stream: Opt-in linear-window (R4/M2-DEC) & 67-byte tiny burst (T32/T64)
 *                streaming FEC (serval_stream_v2_encoder_t / serval_stream_v2_decoder_t)
 *                — exact 107-symbol pure-streaming C99 ABI surface.
 *
 * ABI, Ownership & Concurrency Guarantees:
 *   1. Fixed-width ABI types: all enum-like parameters, returns, and struct
 *      fields use explicit int32_t / uint32_t typedefs (immune to -fshort-enums
 *      and C/C++ enum signedness differences). Verify header/library match at
 *      load time via serval_abi_version() == SERVAL_C_ABI_VERSION.
 *   2. Handle ownership & Send safety: every opaque handle exclusively owns
 *      its handle-local codec state, workspaces, scratch arenas, and optional
 *      private thread pool (zero thread_local per-handle state). Moving
 *      exclusive ownership between threads (and destroying on another thread)
 *      is safe.
 *   3. Thread safety (!Sync handles, Sync shared pools), shared process state &
 *      POSIX cancellation: concurrent calls on the SAME mutable handle require
 *      external synchronization. serval_thread_pool_t is Sync across concurrent
 *      handles (non-queuing single-dispatcher contract: overlapping calls execute
 *      inline on their calling thread). Distinct handles
 *      maintain independent codec state and execute freely in parallel; any
 *      shared process-global bookkeeping (such as core read-only lookup tables,
 *      workspace generation counters, and the process-global forced-ISA override
 *      controlled by serval_set_forced_isa / serval_clear_forced_isa) is
 *      internally synchronized. On POSIX platforms, callers using asynchronous
 *      cancellation (PTHREAD_CANCEL_ASYNCHRONOUS) MUST disable cancellation
 *      across the entire public C API call and restore it after return (the
 *      internal worker-pool guard protects pool barriers and thread joins).
 *   4. Strict encoder/decoder thread-count independence (T_enc != T_dec):
 *      each handle either owns an independent num_threads setting (0 or 1 =
 *      single-threaded default with zero background threads spawned; 2..128 =
 *      private per-handle worker pool) OR attaches to a shared
 *      serval_thread_pool_t via *_create_with_pool(). Wire packets are
 *      bit-identical regardless of thread count.
 *   5. Borrowed buffers, callbacks & aliasing: data buffers passed to encode,
 *      decode, add, emit, pop, copy, or framing calls are borrowed only for the
 *      duration of the call (no function retains caller data buffer pointers
 *      after returning). Exceptions:
 *        - a StreamDecoder retains its registered on_recover function pointer
 *          and non-NULL callback's user_ctx until replaced via
 *          serval_stream_decoder_set_recover_callback(), superseded by a
 *          successful serval_stream_decoder_reset(), or destroyed via
 *          serval_stream_decoder_destroy(); callers must keep callback code and
 *          user_ctx live until registration has ended AND every active
 *          invocation using them has returned.
 *      Output buffers must be pairwise disjoint and disjoint from input buffers
 *      and caller metadata/control arrays passed to the same call (read/read
 *      input overlap is permitted).
 *   6. Transactional reset(): passing cfg == NULL preserves the handle's
 *      existing config (including num_threads). On error or OOM, reset()
 *      leaves the handle's prior initialized state intact.
 */

#include <stddef.h>
#include <stdint.h>

#if defined(SERVAL_C_STATIC)
#  define SERVAL_C_API
#elif defined(_WIN32) || defined(__CYGWIN__)
#  if defined(SERVAL_C_BUILDING_SHARED)
#    define SERVAL_C_API __declspec(dllexport)
#  else
#    define SERVAL_C_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  if defined(SERVAL_C_BUILDING_SHARED)
#    define SERVAL_C_API __attribute__((visibility("default")))
#  else
#    define SERVAL_C_API
#  endif
#else
#  define SERVAL_C_API
#endif

#if defined(_WIN32)
#  define SERVAL_CALL __cdecl
#else
#  define SERVAL_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/* Version & Global Constants                                                 */
/*                                                                            */
/* Pre-release 0.1.0 ABI reset notice: version 0.1.0 has not been formally    */
/* distributed as a stable shared library. Stripping legacy block-fountain    */
/* modes (archived on branch `archive/mode1-fountain`) intentionally resets   */
/* the pre-release C99 ABI to 107 pure-streaming exports (v1 + v2 + UEP)      */
/* (16 common/ISA/pool + 67 v1 Mode 2 streaming + 15 v2 streaming) while      */
/* retaining SERVAL_C_ABI_VERSION == 1 / SOVERSION 1 prior to 1.0.0.          */
/* ========================================================================== */

#define SERVAL_C_ABI_VERSION 1u
#define SERVAL_VERSION_MAJOR 0u
#define SERVAL_VERSION_MINOR 1u
#define SERVAL_VERSION_PATCH 0u
#define SERVAL_MAX_THREADS   128u

/* Mode 2 constants */
#define SERVAL_STREAM_MIN_WINDOW                 16u
#define SERVAL_STREAM_MAX_WINDOW                 16384u
#define SERVAL_STREAM_MIN_CHUNK_SIZE             16u
#define SERVAL_STREAM_MAX_CHUNK_SIZE             256u
#define SERVAL_STREAM_MAX_ACTIVE_REPAIRS         65536u
#define SERVAL_STREAM_REPAIR_FLAG_GF32           0x0001u
#define SERVAL_STREAM_REPAIR_HEADER_BYTES        32u
#define SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES   8u
#define SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES   14u
#define SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES    5u
#define SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES    14u
#define SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES      6u
#define SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES      7u
#define SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN        UINT64_C(262144)
#define SERVAL_STREAM_FRAME_SHORT_MIN_BYTES           2u
#define SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES    6u
#define SERVAL_STREAM_FRAME_SHORT_MAX_BYTES           14u
#define SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW          256u
#define SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES        2u
#define SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES     2u
#define SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES  5u
#define SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES  6u
#define SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES  7u
#define SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES        7u
#define SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN         UINT64_C(32768)

/* ========================================================================== */
/* Fixed-Width ABI Enum Typedefs & Named Constants                            */
/* ========================================================================== */

typedef int32_t serval_status_t;
enum {
    SERVAL_STATUS_OK                  =  0,
    SERVAL_STATUS_NEED_MORE_PACKETS   =  1,
    SERVAL_STATUS_INVALID_ARGUMENT    = -1,
    SERVAL_STATUS_INVALID_SIZE        = -2,
    SERVAL_STATUS_BAD_ALIGNMENT       = -3,
    SERVAL_STATUS_WORKSPACE_TOO_SMALL = -4,
    SERVAL_STATUS_OUT_OF_MEMORY       = -5,
    SERVAL_STATUS_CAPACITY_EXCEEDED   = -6,
    SERVAL_STATUS_DUPLICATE_PACKET    = -7,
    SERVAL_STATUS_UNSUPPORTED         = -8,
    SERVAL_STATUS_INTERNAL_ERROR      = -9
};

typedef uint32_t serval_tier_t;
enum {
    SERVAL_TIER_INVALID = 0,
    SERVAL_TIER_8       = 1, /* GF(2^8),  domain <= 256 */
    SERVAL_TIER_16      = 2, /* GF(2^16), domain <= 65,536 */
    SERVAL_TIER_32      = 3  /* GF(2^32), domain <= 2^24, coords up to 2^32 - 1 */
};

typedef uint32_t serval_isa_t;
enum {
    SERVAL_ISA_SCALAR      = 0,
    SERVAL_ISA_NEON        = 1,
    SERVAL_ISA_SSSE3       = 2,
    SERVAL_ISA_AVX128      = 3,
    SERVAL_ISA_AVX2        = 4,
    SERVAL_ISA_AVX2_GFNI   = 5,
    SERVAL_ISA_AVX512      = 6,
    SERVAL_ISA_AVX512_GFNI = 7
};

typedef uint32_t serval_stream_parity_field_t;
enum {
    SERVAL_STREAM_PARITY_GF16 = 0,
    SERVAL_STREAM_PARITY_GF32 = 1
};

typedef uint32_t serval_stream_chunk_schedule_t;
enum {
    SERVAL_STREAM_CHUNK_FLAT256     = 0,
    SERVAL_STREAM_CHUNK_DYADIC_RAMP = 1
};

typedef uint32_t serval_stream_compact_frame_kind_t;
enum {
    SERVAL_STREAM_FRAME_SOURCE = 0,
    SERVAL_STREAM_FRAME_REPAIR = 1
};

/* ========================================================================== */
/* Version, Status, Tier & Runtime ISA Introspection                          */
/* ========================================================================== */

SERVAL_C_API uint32_t SERVAL_CALL serval_abi_version(void);
SERVAL_C_API const char* SERVAL_CALL serval_version_string(void);
SERVAL_C_API const char* SERVAL_CALL serval_status_string(serval_status_t status);
SERVAL_C_API const char* SERVAL_CALL serval_tier_name(serval_tier_t tier);
SERVAL_C_API const char* SERVAL_CALL serval_isa_name(serval_isa_t isa);

SERVAL_C_API serval_isa_t SERVAL_CALL serval_active_isa(void);
SERVAL_C_API serval_isa_t SERVAL_CALL serval_host_max_isa(void);
SERVAL_C_API const char* SERVAL_CALL serval_active_isa_name(void);
SERVAL_C_API const char* SERVAL_CALL serval_host_max_isa_name(void);

/* Returns 1 if the host CPU & OS safely support `isa`, else 0 (0 on invalid enum). */
SERVAL_C_API int SERVAL_CALL serval_isa_supported(serval_isa_t isa);

/*
 * Process-global test/benchmark ISA override hooks.
 * WARNING: Mutates global dispatch state; callers MUST ensure process-wide
 * quiescence (no concurrent encode/decode calls on any thread).
 * serval_set_forced_isa() returns SERVAL_STATUS_INVALID_ARGUMENT for unknown
 * enum values and SERVAL_STATUS_UNSUPPORTED if the host CPU lacks `isa`.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_set_forced_isa(serval_isa_t isa);
SERVAL_C_API void SERVAL_CALL serval_clear_forced_isa(void);
SERVAL_C_API int SERVAL_CALL serval_has_forced_isa(void);

/* ========================================================================== */
/* Reusable Shared Thread Pool (Sync, Intrusively Reference-Counted)          */
/* ========================================================================== */

typedef struct serval_thread_pool serval_thread_pool_t;

/*
 * Create a reusable thread pool with `num_threads` execution slots
 * (1 caller slot + `num_threads - 1` background worker threads).
 *   - num_threads == 0 or 1 creates a valid 1-thread zero-worker pool
 *     (serval_thread_pool_num_threads() == 1); 2..SERVAL_MAX_THREADS (128)
 *     spawns num_threads - 1 background workers; > SERVAL_MAX_THREADS returns
 *     SERVAL_STATUS_INVALID_ARGUMENT.
 *   - Sets *out_pool = NULL on error, EXCEPT when out_pool == NULL
 *     (SERVAL_STATUS_INVALID_ARGUMENT) or out_pool wraps address space
 *     (SERVAL_STATUS_INVALID_SIZE), in which case *out_pool is left untouched.
 *   - Concurrency (Sync): multiple independent handles and concurrent
 *     const/stateless calls may safely share one serval_thread_pool_t*.
 *     Follows the non-queuing single-dispatcher contract: one active dispatch
 *     owns the worker threads while any overlapping concurrent dispatch
 *     executes inline on its calling thread with zero lock contention.
 *   - Lifetime (intrusive atomic reference counting): handles attached via
 *     *_create_with_pool() retain an internal reference so calling
 *     serval_thread_pool_destroy(pool) while attached handles are still alive
 *     is memory-safe (workers shut down when the last attached handle and the
 *     caller's reference are both released). Callers MUST invoke
 *     serval_thread_pool_destroy(pool) at most once per create, MUST NOT pass
 *     `pool` to new API calls after destroying their reference, and MUST keep
 *     their reference live across any in-flight synchronous borrowed call
 *     (create_with_pool, num_threads).
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_thread_pool_create(
    uint32_t num_threads,
    serval_thread_pool_t** out_pool);

/* NULL-safe no-op returning SERVAL_STATUS_OK. Releases the caller's reference. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_thread_pool_destroy(
    serval_thread_pool_t* pool);

/* NULL-safe accessor returning effective thread count in [1, SERVAL_MAX_THREADS], or 0 on NULL. */
SERVAL_C_API uint32_t SERVAL_CALL serval_thread_pool_num_threads(
    const serval_thread_pool_t* pool);

/* ========================================================================== */
/* Mode 2: Zero-Delay Causal Sliding-Window Streaming FEC                     */
/* ========================================================================== */

typedef struct serval_stream_encoder serval_stream_encoder_t;
typedef struct serval_stream_decoder serval_stream_decoder_t;

/*
 * 40 bytes on 64-bit / 36 bytes on 32-bit, zero implicit padding.
 * Always initialize via serval_stream_config_default() before modifying fields.
 */
typedef struct serval_stream_config {
    size_t packet_bytes;                       /* S >= 1 (default 1408) */
    uint32_t window_size;                      /* W in [16, 16384] (default 1024) */
    serval_stream_parity_field_t parity_field; /* GF16 (default) or GF32 */
    serval_stream_chunk_schedule_t chunk_schedule; /* FLAT256 (default) or DYADIC_RAMP */
    uint32_t max_chunk_size;                   /* power of 2 in [16, 256] (default 256) */
    uint32_t key_seed;                         /* deterministic parity coset seed (default 0) */
    uint32_t decoder_history_windows;          /* [1, 4] (default 2); effective ring capacity is next_pow2(clamp(window_size * decoder_history_windows, 256, 65536)) */
    uint32_t decoder_max_active_repairs;       /* 0 = auto (max(2*W, 256)), else [1, 65536] with values 1..15 clamped up to effective minimum 16 */
    uint32_t num_threads;                      /* 0 or 1 = single-threaded (default); 2..128 = private pool */
} serval_stream_config_t;

/* 32 bytes, zero implicit padding. */
typedef struct serval_stream_repair_header {
    uint64_t win_start;         /* inclusive oldest source seq covered */
    uint64_t win_end_exclusive; /* exclusive newest source seq covered */
    uint64_t repair_seq;        /* monotonic repair ordinal */
    uint32_t repair_coord;      /* field evaluation coordinate */
    uint16_t flags;             /* bit 0: SERVAL_STREAM_REPAIR_FLAG_GF32 */
    uint16_t reserved;          /* must be 0 */
} serval_stream_repair_header_t;

/* 48 bytes, zero implicit padding. Multiplexed M2-Var source (5/7/9 B) or repair (8..14 B) frame. */
typedef struct serval_stream_compact_frame {
    serval_stream_compact_frame_kind_t kind; /* SERVAL_STREAM_FRAME_SOURCE or SERVAL_STREAM_FRAME_REPAIR */
    uint32_t reserved;                       /* always 0 */
    uint64_t source_seq;                     /* valid when kind == SERVAL_STREAM_FRAME_SOURCE (else 0) */
    serval_stream_repair_header_t repair;    /* valid when kind == SERVAL_STREAM_FRAME_REPAIR (else zeroed) */
} serval_stream_compact_frame_t;

/* 72 bytes, zero implicit padding. (Struct tag uses _s suffix to avoid C++ -Wshadow with serval_stream_decoder_stats().) */
typedef struct serval_stream_decoder_stats_s {
    uint64_t source_received;
    uint64_t repairs_received;
    uint64_t packets_recovered;
    uint64_t stage1_chunk_cancellations;
    uint64_t stage2_chunk_cancellations;
    uint64_t stage3_deg1_peels;
    uint64_t stage3_dense_cauchy_solves;
    uint64_t stage3_staircase_pivots;
    uint64_t singular_holds;
} serval_stream_decoder_stats_t;

/*
 * Optional immediate recovery callback invoked in causal order during
 * serval_stream_decoder_add_source_packet / add_repair_*.
 *   - Registration & invocation lifetime: the decoder retains (on_recover, user_ctx)
 *     when on_recover != NULL across calls until replaced/cleared via
 *     serval_stream_decoder_set_recover_callback(), superseded by a successful
 *     serval_stream_decoder_reset(), or destroyed via
 *     serval_stream_decoder_destroy() (clearing on_recover to NULL clears the
 *     stored user_ctx as well). Callers must keep the callback code and any
 *     user_ctx it accesses live until registration has ended AND every active
 *     invocation using them has returned (including when a callback replaces or
 *     clears itself via serval_stream_decoder_set_recover_callback()).
 *   - Normal return required: callbacks MUST return normally. Throwing a C++
 *     exception, unwinding a foreign panic, or calling longjmp() out of
 *     on_recover across the C trampoline is forbidden (may terminate the process
 *     or bypass re-entrancy guard cleanup). Language bindings must catch all
 *     exceptions inside their callback adapter.
 *   - `data` is valid ONLY for the duration of the callback.
 *   - Calling destroy, reset, add_*, or pop_recovered on the SAME decoder from
 *     inside the callback is rejected with SERVAL_STATUS_INVALID_ARGUMENT.
 *   - set_recover_callback, read-only getters, and copy_source_packet are allowed.
 *   - Recovered packets are ALWAYS enqueued into the bounded pull FIFO as well,
 *     so callers may pass NULL for on_recover and poll recovered_count/pop_recovered.
 */
typedef void (SERVAL_CALL *serval_stream_recover_fn)(
    void* user_ctx,
    uint64_t seq,
    const uint8_t* data,
    size_t packet_bytes);

/* Pure Mode 2 helpers (all exported symbols). */
SERVAL_C_API void SERVAL_CALL serval_stream_config_default(serval_stream_config_t* out_cfg);

/* Returns exact repair wire size (align_up(S, 2) for GF16, align_up(S, 4) for GF32), or 0 on error. */
SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_wire_bytes(
    size_t packet_bytes,
    serval_stream_parity_field_t parity_field);

/*
 * Portable 32-byte little-endian Mode 2 repair header serialization.
 * Validates buffer bounds (requires >= 32 bytes; < 32 -> SERVAL_STATUS_INVALID_SIZE),
 * non-overlapping input/output storage, and configuration-independent structural
 * fields (known flags only, reserved == 0, win_end_exclusive >= win_start,
 * win_end_exclusive - win_start < 32768, repair_coord within the header's parity
 * field range and non-colliding with non-empty source window coordinates);
 * overlap or violation of any listed field constraint returns
 * SERVAL_STATUS_INVALID_ARGUMENT before writing outputs. Decoder-specific parity
 * and window_size limits remain checked at repair ingestion time.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_repair_header_t* out_hdr);

/*
 * Mode 2 compact wire framing (M2-Var 8..14 B stateless repair header,
 * multiplexed StreamCompactFrame 5/7/9 B source + 8..14 B repair, and opt-in
 * transport-anchored M2-R 6/7 B relative repair header).
 *   - Compact and relative repair encodings omit repair_seq (decoded as 0),
 *     because StreamDecoder is seed-agnostic and never reads repair_seq.
 *   - SECURITY WARNING for M2-R relative framing: use ONLY when the enclosing
 *     transport/AEAD layer authenticates [min_win_start, max_win_start] for
 *     this specific datagram with width < SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN
 *     (262,144). For bare data diodes or unauthenticated links, ALWAYS use
 *     M2-Var compact framing.
 *   - All serialize/deserialize functions enforce canonical minimal width,
 *     address-space wrap over the full supplied out_cap / in_bytes extent and
 *     output structs (SERVAL_STATUS_INVALID_SIZE), and pointer disjointness
 *     between the exact encoded wire prefix (need / total bytes) and all
 *     non-NULL header / frame / count pointers (SERVAL_STATUS_INVALID_ARGUMENT,
 *     matching serval::RepairHeader / serval::StreamCompactFrame); outputs
 *     (including optional out_written / out_consumed when non-NULL) are mutated
 *     ONLY on SERVAL_STATUS_OK.
 */
SERVAL_C_API int SERVAL_CALL serval_stream_repair_header_is_canonical_anchored(
    const serval_stream_repair_header_t* hdr);
SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_header_compact_size(
    const serval_stream_repair_header_t* hdr);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize_compact(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize_compact(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_repair_header_t* out_hdr,
    size_t* out_consumed);
SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_header_relative_size(
    const serval_stream_repair_header_t* hdr);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize_relative(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize_relative(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint64_t min_win_start,
    uint64_t max_win_start,
    serval_stream_repair_header_t* out_hdr,
    size_t* out_consumed);
SERVAL_C_API size_t SERVAL_CALL serval_stream_compact_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len);
SERVAL_C_API size_t SERVAL_CALL serval_stream_compact_frame_source_size(
    uint64_t seq);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed);

/*
 * Opt-in Mode 2 Short Absolute Multiplexed Frame (F1: 2..9 B source, 6..14 B repair)
 * and Transport-Authenticated Relative Multiplexed Frame (F2: b = 15, 2/5/6/7 B):
 *   - Short (F1, stateless bare-UDP / data-diode safe):
 *       * Source (2/3/4/5/7/9 B, canonical minimal width,
 *         seq <= 0xFFFFFFFFFFFF0000ULL [2^64 - 65,536]):
 *           0xC4 (1B), 0xC5 (2B), 0xC6 (3B), 0xC1 (4B), 0xC2 (6B), 0xC3 (8B).
 *       * Short anchored GF16 repair (6/7/8 B for 1 <= W <= 256, win_start < 2^32):
 *           0xC7 (2B ws), 0xC8 (3B ws), 0xC9 (4B ws) + 3B meta (bit 23 == 0);
 *           falls back to canonical M2-Var (0x00..0xC0, 8..14 B), rejecting M2-Var
 *           whenever a 0xC7..0xC9 short form applies and rejecting reserved 0xCA..0xFF.
 *       * Prefix sizing needs 1 byte for all tags except 0xC0 (which requires 11 bytes).
 *   - Relative (F2, b = 15, caller-supplied authenticated [min_seq, max_seq] with
 *     max_seq - min_seq < SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN = 32,768):
 *       * 1-byte prefix sizing for EVERY tag: 0xxxxxxx -> 2 B source,
 *         11xxxxxx -> 5 B tiny GF16 repair (1 <= W <= 256),
 *         1000xxxx -> 6 B full GF16 repair (257 <= W <= 16,384; rejects W <= 256),
 *         1010xxxx -> 7 B full GF32 repair (1 <= W <= 16,384);
 *         1001xxxx / 1011xxxx reserved/rejected.
 *       * SECURITY: use F2 ONLY under an enclosing AEAD transport (SRTP/DTLS/QUIC)
 *         that authenticates [min_seq, max_seq] of span < 32,768.
 *   - Both profiles deserialize into serval_stream_compact_frame_t, ignore
 *     hdr->repair_seq on serialize (decoded as 0), enforce full pointer-wrap &
 *     disjointness checks, and mutate outputs ONLY on SERVAL_STATUS_OK.
 */
SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len);
SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_source_size(
    uint64_t seq);
SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_repair_size(
    const serval_stream_repair_header_t* hdr);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed);
SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len);
SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_source_size(
    uint64_t seq);
SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_repair_size(
    const serval_stream_repair_header_t* hdr);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint64_t min_seq,
    uint64_t max_seq,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed);

/* --- Mode 2: Stream Encoder --- */

/*
 * Requires cfg != NULL. Sets *out_enc = NULL on error, EXCEPT when preflight
 * rejects out_enc / cfg overlap (SERVAL_STATUS_INVALID_ARGUMENT) or an
 * address-space-wrapping cfg / out_enc extent (SERVAL_STATUS_INVALID_SIZE), in
 * either of which *out_enc is left untouched.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_create(
    const serval_stream_config_t* cfg,
    serval_stream_encoder_t** out_enc);

/*
 * Create a Mode 2 stream encoder attached to an optional shared thread pool.
 *   - pool == NULL: behaves identically to serval_stream_encoder_create().
 *   - pool != NULL: retains an internal reference to `pool` and spawns ZERO
 *     private worker threads. cfg->num_threads is still validated
 *     (<= SERVAL_MAX_THREADS), while pool's thread count overrides
 *     cfg->num_threads for dispatch and serval_stream_encoder_num_threads()
 *     both at create time and across subsequent serval_stream_encoder_reset() calls.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_create_with_pool(
    const serval_stream_config_t* cfg,
    serval_thread_pool_t* pool,
    serval_stream_encoder_t** out_enc);

/* NULL-safe no-op returning SERVAL_STATUS_OK. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_destroy(
    serval_stream_encoder_t* enc);

/*
 * Transactional reset. cfg == NULL restarts the stream preserving the encoder's
 * existing config (including num_threads). On error or OOM, prior state stays intact.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_reset(
    serval_stream_encoder_t* enc,
    const serval_stream_config_t* cfg);

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_add_source_packet(
    serval_stream_encoder_t* enc,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes);

/*
 * Advance the active window start upon cumulative ACK. Values <= current
 * window_start are idempotent no-ops; values > window_end_exclusive clamp to
 * window_end_exclusive (emptying the active window).
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_advance_window(
    serval_stream_encoder_t* enc,
    uint64_t new_win_start);

/*
 * Emit one causal repair packet covering the current active window.
 * Writes exact serval_stream_encoder_repair_wire_bytes(enc) bytes into `out`
 * (validating out_cap >= repair_wire_bytes before writing) and populates *out_header.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair(
    serval_stream_encoder_t* enc,
    uint8_t* out,
    size_t out_cap,
    serval_stream_repair_header_t* out_header);

/*
 * Emit `count` consecutive causal repair packets.
 * If out_caps != NULL, validates out_caps[i] >= repair_wire_bytes for every i.
 * All output payload buffers and out_headers must be pairwise disjoint.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair_batch(
    serval_stream_encoder_t* enc,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    serval_stream_repair_header_t* out_headers);

/*
 * Emit `count` consecutive causal repair packets into a contiguous buffer spaced
 * by row_stride bytes (0 defaults to repair_wire_bytes).
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair_batch_contiguous(
    serval_stream_encoder_t* enc,
    uint32_t count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t row_stride,
    serval_stream_repair_header_t* out_headers);

/* NULL-safe const-handle stream encoder accessors. */
SERVAL_C_API size_t SERVAL_CALL serval_stream_encoder_packet_bytes(const serval_stream_encoder_t* enc);
SERVAL_C_API size_t SERVAL_CALL serval_stream_encoder_repair_wire_bytes(const serval_stream_encoder_t* enc);
SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_window_size(const serval_stream_encoder_t* enc);
SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_window_start(const serval_stream_encoder_t* enc);
SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_window_end_exclusive(const serval_stream_encoder_t* enc);
SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_active_window_count(const serval_stream_encoder_t* enc);
SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_next_repair_seq(const serval_stream_encoder_t* enc);
SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_num_threads(const serval_stream_encoder_t* enc);

/* --- Mode 2: Stream Decoder --- */

/*
 * Requires cfg != NULL. Pass on_recover == NULL for pure poll-based recovery
 * via serval_stream_decoder_recovered_count() / pop_recovered().
 * Sets *out_dec = NULL on error, EXCEPT when preflight rejects out_dec / cfg
 * overlap (SERVAL_STATUS_INVALID_ARGUMENT) or an address-space-wrapping
 * cfg / out_dec extent (SERVAL_STATUS_INVALID_SIZE), in either of which
 * *out_dec is left untouched.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_create(
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx,
    serval_stream_decoder_t** out_dec);

/*
 * Create a Mode 2 stream decoder attached to an optional shared thread pool.
 *   - pool == NULL: behaves identically to serval_stream_decoder_create().
 *   - pool != NULL: retains an internal reference to `pool` and spawns ZERO
 *     private worker threads. cfg->num_threads is still validated
 *     (<= SERVAL_MAX_THREADS), while pool's thread count overrides
 *     cfg->num_threads for dispatch and serval_stream_decoder_num_threads()
 *     both at create time and across subsequent serval_stream_decoder_reset() calls.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_create_with_pool(
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx,
    serval_thread_pool_t* pool,
    serval_stream_decoder_t** out_dec);

/*
 * NULL-safe no-op returning SERVAL_STATUS_OK.
 * Returns SERVAL_STATUS_INVALID_ARGUMENT WITHOUT freeing if called from inside
 * an active on_recover callback on the same decoder.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_destroy(
    serval_stream_decoder_t* dec);

/*
 * Transactional reset. cfg == NULL preserves existing config (including num_threads)
 * while updating the callback to (on_recover, user_ctx). Preserves the handle's
 * verify_wire_consistency flag across both cfg == NULL and cfg != NULL resets.
 * Returns SERVAL_STATUS_INVALID_ARGUMENT if called from inside on_recover.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_reset(
    serval_stream_decoder_t* dec,
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx);

/* Replace or clear callback (explicitly permitted during an active on_recover callback). */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_set_recover_callback(
    serval_stream_decoder_t* dec,
    serval_stream_recover_fn on_recover,
    void* user_ctx);

/*
 * Opt-in strict algebraic wire-consistency verification across redundant all-known
 * repairs, retained duplicate sources, duplicate active repairs, and overdetermined
 * newly-deg-0 / linearly-dependent equations (`enable != 0` enables strict
 * verification; `enable == 0` restores the default trust-transport mode).
 *
 * Default is 0 (false: trust transport, matching standard authenticated transports
 * such as AEAD/DTLS/QUIC). Enable (`!= 0`) on unauthenticated links or diagnostics;
 * toggling mid-stream is prospective only (it does not retroactively authenticate
 * previously accepted packets). Odd-S zero-padding, empty-window zero payload, and
 * header/bounds checks remain always fail-closed.
 * Safe to toggle mid-stream outside an active on_recover callback; persists across
 * serval_stream_decoder_reset(). Returns SERVAL_STATUS_INVALID_ARGUMENT if dec == NULL
 * or called from inside an active on_recover callback.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_set_verify_wire_consistency(
    serval_stream_decoder_t* dec,
    uint8_t enable);

/* NULL-safe getter: returns 1 if verify_wire_consistency is enabled, 0 otherwise. */
SERVAL_C_API int SERVAL_CALL serval_stream_decoder_get_verify_wire_consistency(
    const serval_stream_decoder_t* dec);

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_source_packet(
    serval_stream_decoder_t* dec,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes);

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_packet(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdr,
    const uint8_t* repair_data,
    size_t repair_bytes);

/*
 * Ingest a pointer-array batch of repair packets.
 * If repair_bytes_arr == NULL, assumes canonical serval_stream_decoder_repair_wire_bytes(dec).
 * Partial commit on error: earlier repairs in the batch may commit state,
 * invoke on_recover callbacks, and enqueue recovered FIFO entries before a
 * later item returns an error.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_batch(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdrs,
    const uint8_t* const* repair_ptrs,
    const size_t* repair_bytes_arr,
    uint32_t count);

/*
 * Ingest a contiguous batch of repair packets (row_stride == 0 defaults to
 * repair_wire_bytes).
 * Partial commit on error: earlier repairs in the batch may commit state,
 * invoke on_recover callbacks, and enqueue recovered FIFO entries before a
 * later item returns an error.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_batch_contiguous(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdrs,
    const uint8_t* repairs_data,
    size_t repairs_bytes,
    size_t row_stride,
    uint32_t count);

/*
 * Poll-based recovered packet FIFO (no callbacks needed).
 * recovered_count() returns the current bounded FIFO depth (capped at the
 * effective source retention ring capacity:
 *   ring_cap = next_pow2(clamp(window_size * decoder_history_windows, 256, 65536));
 * it is an upper bound because un-popped packets evicted past the retained
 * ring horizon are skipped on pop).
 *
 * pop_recovered() outcomes:
 *   - SERVAL_STATUS_OK                : popped a live packet; writes *out_seq (if non-NULL),
 *                                       copies packet_bytes to out_data (if non-NULL), and
 *                                       sets *out_written = (out_data ? packet_bytes : 0).
 *   - SERVAL_STATUS_NEED_MORE_PACKETS : FIFO empty (sets *out_written = 0 if non-NULL).
 *   - SERVAL_STATUS_INVALID_SIZE      : out_data != NULL && out_cap < packet_bytes, OR any
 *                                       non-NULL output extent (out_seq, out_data, out_written)
 *                                       wraps the address space (checked BEFORE popping;
 *                                       packet is NOT lost).
 *   - SERVAL_STATUS_INVALID_ARGUMENT  : dec == NULL, called from inside on_recover, OR any
 *                                       two non-NULL output arguments (out_seq, out_data,
 *                                       out_written) overlap (checked BEFORE popping;
 *                                       packet is NOT lost).
 */
SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_recovered_count(
    const serval_stream_decoder_t* dec);

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_pop_recovered(
    serval_stream_decoder_t* dec,
    uint64_t* out_seq,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_written);

/* Retained history lookup (allowed inside on_recover). copy returns NEED_MORE_PACKETS if absent. */
SERVAL_C_API int SERVAL_CALL serval_stream_decoder_has_source_packet(
    const serval_stream_decoder_t* dec,
    uint64_t seq);

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_copy_source_packet(
    const serval_stream_decoder_t* dec,
    uint64_t seq,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_written);

/* NULL-safe const-handle stream decoder accessors. */
SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_packet_bytes(const serval_stream_decoder_t* dec);
SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_repair_wire_bytes(const serval_stream_decoder_t* dec);
SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_window_size(const serval_stream_decoder_t* dec);
SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_active_equation_count(const serval_stream_decoder_t* dec);
SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_unresolved_erasure_count(const serval_stream_decoder_t* dec);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_stats(
    const serval_stream_decoder_t* dec,
    serval_stream_decoder_stats_t* out_stats);
SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_num_threads(const serval_stream_decoder_t* dec);

/* ========================================================================== */
/* Serval v2 Unified Opt-In C99 ABI (Additive, SERVAL_WIRE_V1 == 0 Preserved) */
/* ========================================================================== */

/* Additive status codes (SERVAL_STATUS_CAPACITY_EXCEEDED = -6 above) */
enum {
    SERVAL_STATUS_DEPENDENT_REPAIR       =   2,
    SERVAL_STATUS_NEED_DRAIN             =   3,
    SERVAL_STATUS_INCONSISTENT_EQUATION  = -10,
    SERVAL_STATUS_EXPIRED_UNRECOVERABLE  = -11,
    SERVAL_STATUS_AUTH_REQUIRED          = -12
};

/* Authoritative Serval wire profile IDs (SERVAL_WIRE_V1 = 0u permanent) */
typedef uint32_t serval_wire_profile_t;
enum {
    SERVAL_WIRE_V1                      =   0u,
    SERVAL_WIRE_V2_STREAM_R4            =   1u,
    SERVAL_WIRE_V2_STREAM_T32           =   2u,
    SERVAL_WIRE_V2_STREAM_T64           = 100u, /* requires SERVAL_ENABLE_EXPERIMENTAL_V2 */
    SERVAL_WIRE_V2_STREAM_UEP           = 101u  /* Unequal Error Protection & variable-length v2 stream */
};

/* v2 AUTO ISA sentinel (live SERVAL_ISA_SCALAR == 0 is explicit scalar, NOT auto) */
#define SERVAL_V2_ISA_AUTO UINT32_MAX

typedef uint32_t serval_v2_role_t;
enum {
    SERVAL_V2_ROLE_UNSPECIFIED = 0u,
    SERVAL_V2_ROLE_ENCODER     = 1u,
    SERVAL_V2_ROLE_DECODER     = 2u
};

typedef uint32_t serval_v2_coding_law_t;
enum {
    SERVAL_V2_LAW_DEFAULT             =  0u, /* R4 D=3; T32 W=64; STREAM_UEP varlen GF(2^32) */
    SERVAL_V2_LAW_R4_D5               =  2u, /* selects D=5 9-slot sender queue on STREAM_R4 (1) */
    SERVAL_V2_LAW_R6_ORTHO            =  3u, /* selects R6 6-moment witness law on STREAM_R4 (1) */
    SERVAL_V2_LAW_UEP_2TIER_EGS       = 10u, /* 2-tier causal GF(2^32) shifted-Cauchy UEP on STREAM_UEP */
    SERVAL_V2_LAW_UEP_3TIER_EGS       = 11u, /* 3-tier causal GF(2^32) shifted-Cauchy UEP on STREAM_UEP */
    SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY = 12u, /* GF(2^8) 0x11D Row0-XOR NormCauchy + 2-stage H-first Schur */
    SERVAL_V2_LAW_UEP_GF16_CAUCHY     = 13u, /* GF(2^16) 2-plane Cauchy UEP on STREAM_UEP */
    SERVAL_V2_LAW_UEP_GF8_SR_COHORT   = 14u  /* GF(2^8) 0x11D Jeff Reid self-reciprocal RS cohort UEP */
};

typedef uint32_t serval_v2_flags_t;
enum {
    SERVAL_V2_FLAG_LAZY_FULL_SCAN  = 1u << 2,
    SERVAL_V2_FLAG_REF_SHAKE128    = 1u << 3,
    /* Opt-in M2-DEC lazy reorder-horizon repair staging (+0 B workspace; ignored as
     * a no-op on encoders). When active, add_source/add_repair may return
     * SERVAL_STATUS_NEED_DRAIN before consuming the incoming packet if endangered or
     * newly matured staged repairs recover packets (drain pop_recovered() and retry
     * idempotently). Single-hole / determined repair sets solve immediately; to flush
     * underdetermined multi-hole staged repairs at talkspurt/stream EOS without more
     * source packets, send a repair covering the same/earlier endpoint or advancing
     * past the reorder horizon. */
    SERVAL_V2_FLAG_M2_LAZY_HORIZON        = 1u << 5,
    SERVAL_V2_FLAG_UEP_PREFIX_TIER        = 1u << 6, /* caller prepends 1-byte tier [0..2] to payload */
    SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK = 1u << 7, /* verify all-known equations on UEP decoder */
    SERVAL_V2_FLAG_UEP_SEPARATE_TIER      = 1u << 8  /* zero-copy tier param via serval_stream_v2_uep_* */
};

/* Priority tiers for SERVAL_WIRE_V2_STREAM_UEP (0 = highest priority, 2 = lowest) */
typedef uint8_t serval_uep_tier_t;
enum {
    SERVAL_UEP_TIER_HIGH = 0u, /* Keyframes / IDR / L0 base temporal layer / critical headers */
    SERVAL_UEP_TIER_MID  = 1u, /* Mid temporal layer (L1) / P-frames */
    SERVAL_UEP_TIER_LOW  = 2u  /* Discardable enhancement temporal layer (L2) / non-ref B-frames */
};

/* Per-repair scope & protection directives for SERVAL_WIRE_V2_STREAM_UEP.
 * Note: When a HIGH / HIGH+MID / custom_span / qwire_cap eligibility filter matches
 * zero active packets in the causal window, the encoder falls back to covering all
 * active packets in the selected span (marking hdr_mode bit 3 = 0x08 in tiered mode;
 * untiered qwire_cap fallback leaves bit 3 clear). */
typedef uint32_t serval_uep_directive_t;
enum {
    SERVAL_UEP_DIRECTIVE_DEFAULT          = 0u, /* Law default tier schedule */
    SERVAL_UEP_DIRECTIVE_HIGH_ONLY        = 1u, /* Protect HIGH (tier 0) packets only */
    SERVAL_UEP_DIRECTIVE_HIGH_MID         = 2u, /* Protect HIGH + MID (tiers 0..1) packets */
    SERVAL_UEP_DIRECTIVE_FULL             = 3u, /* Protect HIGH + MID + LOW (tiers 0..2) full window */
    SERVAL_UEP_DIRECTIVE_LATEST_HIGH_RUN  = 4u, /* Scoped single latest contiguous HIGH run */
    SERVAL_UEP_DIRECTIVE_SCOPED_HIGH      = 5u, /* Scoped HIGH within custom_span & qwire_cap */
    SERVAL_UEP_DIRECTIVE_SCOPED_HIGH_MID  = 6u, /* Scoped HIGH + MID within custom_span & qwire_cap */
    SERVAL_UEP_DIRECTIVE_SCOPED_FULL      = 7u  /* Scoped FULL within custom_span & qwire_cap */
};

/* Fixed-width 88-byte UEP decoder telemetry record (-fshort-enums immune) */
typedef struct serval_uep_decoder_stats {
    uint64_t early_out_zero_unknown;
    uint64_t dependent_repairs;
    uint64_t inconsistent_rejected;
    uint64_t poisoned_pivots_evicted;
    uint64_t late_packets_dropped;
    uint64_t delivery_overflows;
    uint64_t projected_vars;
    uint64_t schur_h_early_recoveries;
    uint64_t total_recoveries;
    uint32_t active_vars;
    uint32_t active_pivots;
    uint32_t pending_deliveries;
    uint32_t reserved;
} serval_uep_decoder_stats_t;

typedef char serval_uep_c99_sizeof_stats[(sizeof(serval_uep_decoder_stats_t) == 88u) ? 1 : -1];

typedef struct serval_stream_v2_encoder serval_stream_v2_encoder_t;
typedef struct serval_stream_v2_decoder serval_stream_v2_decoder_t;

/* Exact 160-byte unified v2 options record (fixed-width, -fshort-enums immune) */
typedef struct serval_v2_options {
    uint32_t struct_size, abi_version, profile, flags;          /*   0..15  */
    uint32_t k, w, packet_bytes, stripe_group_count;            /*  16..31  */
    uint32_t u_cap, v_max, reorder_capacity, pending_capacity;  /*  32..47  */
    uint32_t role, isa, coding_law, attempt;                    /*  48..63  */
    uint64_t session_epoch, block_id, source_id, repair_id;     /*  64..95  */
    uint8_t  code_seed[32];                                     /*  96..127 */
    uint8_t  reserved[32];                                      /* 128..159 */
} serval_v2_options_t;

typedef char serval_v2_c99_sizeof_options[(sizeof(serval_v2_options_t) == 160u) ? 1 : -1];

/*
 * Serval v2 Ownership & Aliasing Contract:
 *   - stream_v2_{encoder,decoder}_create() borrows caller-owned, 64B-aligned
 *     [workspace, workspace + workspace_bytes) exclusively from successful create
 *     until destroy (preserved across transactional reset; destroy releases borrow
 *     without calling free()). All create/workspace_bytes pointers (opts, workspace,
 *     out_*) must be pairwise disjoint; no output pointer is mutated before
 *     overlap validation succeeds. Packet inputs are copied/consumed synchronously.
 *   - stream_v2_encoder_add_source() requires contiguous 0-based sequence numbers
 *     starting at seq == 0 after create or reset (0, 1, 2, ...); non-zero initial
 *     seq or non-contiguous seq returns SERVAL_STATUS_INVALID_ARGUMENT.
 */
SERVAL_C_API const char* SERVAL_CALL serval_wire_profile_name(serval_wire_profile_t profile);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_config_default(
    serval_v2_options_t* out_opts,
    serval_wire_profile_t profile);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_workspace_bytes(
    const serval_v2_options_t* opts,
    size_t* out_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_create(
    const serval_v2_options_t* opts,
    void* workspace,
    size_t workspace_bytes,
    serval_stream_v2_encoder_t** out_enc);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_reset(
    serval_stream_v2_encoder_t* enc,
    uint64_t session_epoch);
SERVAL_C_API void SERVAL_CALL serval_stream_v2_encoder_destroy(
    serval_stream_v2_encoder_t* enc);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_add_source(
    serval_stream_v2_encoder_t* enc,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_encoder_emit_repair(
    serval_stream_v2_encoder_t* enc,
    uint64_t repair_ord,
    uint8_t* out_wire,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_workspace_bytes(
    const serval_v2_options_t* opts,
    size_t* out_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_create(
    const serval_v2_options_t* opts,
    void* workspace,
    size_t workspace_bytes,
    serval_stream_v2_decoder_t** out_dec);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_reset(
    serval_stream_v2_decoder_t* dec,
    uint64_t session_epoch);
SERVAL_C_API void SERVAL_CALL serval_stream_v2_decoder_destroy(
    serval_stream_v2_decoder_t* dec);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_add_source(
    serval_stream_v2_decoder_t* dec,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_add_repair(
    serval_stream_v2_decoder_t* dec,
    uint64_t repair_ord,
    uint64_t newest_seq,
    const uint8_t* wire_data,
    size_t wire_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_decoder_pop_recovered(
    serval_stream_v2_decoder_t* dec,
    uint64_t* out_seq,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_bytes);

/* First-class zero-copy Unequal Error Protection (SERVAL_WIRE_V2_STREAM_UEP) C99 API */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_config_default(
    serval_v2_options_t* out_opts,
    serval_v2_coding_law_t coding_law);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_pack_repair_ord(
    uint32_t ord31,
    serval_uep_directive_t directive,
    uint8_t custom_span,
    uint16_t qwire_cap,
    uint64_t* out_repair_ord);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_repair_max_wire_bytes(
    const serval_v2_options_t* opts,
    size_t* out_wire_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_encoder_add_source(
    serval_stream_v2_encoder_t* enc,
    uint64_t seq,
    serval_uep_tier_t tier,
    const uint8_t* data,
    size_t data_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_encoder_emit_repair(
    serval_stream_v2_encoder_t* enc,
    uint32_t ord31,
    serval_uep_directive_t directive,
    uint8_t custom_span,
    uint16_t qwire_cap,
    uint8_t* out_wire,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_decoder_add_source(
    serval_stream_v2_decoder_t* dec,
    uint64_t seq,
    serval_uep_tier_t tier,
    const uint8_t* data,
    size_t data_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_decoder_add_repair(
    serval_stream_v2_decoder_t* dec,
    uint32_t ord31,
    uint64_t newest_seq,
    const uint8_t* wire_data,
    size_t wire_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_decoder_pop_recovered(
    serval_stream_v2_decoder_t* dec,
    uint64_t* out_seq,
    serval_uep_tier_t* out_tier,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_v2_uep_decoder_stats(
    const serval_stream_v2_decoder_t* dec,
    serval_uep_decoder_stats_t* out_stats);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SERVAL_SERVAL_C_H */
