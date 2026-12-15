#ifndef SERVAL_SERVAL_C_H
#define SERVAL_SERVAL_C_H

/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Zero-dependency C99 / C11 / C++20 FFI for Serval (cheetah-rateless):
 *   - Mode 1: Horizon-Free Exact-MDS Block Fountain
 *             (serval_fountain_encoder_t / serval_fountain_decoder_t; omitted from
 *             linked exports when built with -DSERVAL_STREAM_ONLY=ON, leaving the
 *             exact 102-symbol streaming + common + v2 C99 ABI surface)
 *   - Mode 2: Zero-Delay Causal Sliding-Window Streaming FEC
 *             (serval_stream_encoder_t / serval_stream_decoder_t)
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
 *   3. Thread safety (!Sync handles, Sync shared pools & const/stateless APIs),
 *      shared process state & POSIX cancellation: concurrent calls on the SAME
 *      mutable handle require external synchronization, EXCEPT that:
 *        - once a serval_fountain_encoder_t is finalized (via encode_block* or
 *          finalize_source), any number of threads may concurrently call
 *          serval_fountain_encoder_emit_*_const() and const getters on the SAME
 *          encoder (with disjoint outputs and disjoint scratch buffers) while no
 *          thread mutates or destroys it;
 *        - serval_fountain_random_repair_index_t is immutable after create() and
 *          freely concurrent across threads for emit_repair() and const getters
 *          (with disjoint outputs and scratch) while its borrowed parent encoder
 *          remains live and unmutated;
 *        - once a serval_fountain_decoder_t is quiescent (no concurrent reset/
 *          add_packet/decode/destroy), any number of threads may concurrently
 *          call serval_fountain_decoder_verify_extra_packet() (with disjoint
 *          out_consistent and scratch);
 *        - serval_fountain_decode_plan_t is immutable after create() and freely
 *          concurrent across threads for decode_stripe[_contiguous]() and const
 *          getters (with disjoint outputs, out_stats, and stripe_scratch).
 *      serval_thread_pool_t is Sync across concurrent handles and stateless/const
 *      calls (non-queuing single-dispatcher contract: overlapping calls execute
 *      inline on their calling thread). serval_fountain_decode_block[_contiguous]()
 *      is stateless and freely concurrent across threads. Distinct handles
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
 *        - a serval_fountain_random_repair_index_t borrows the finalized parent
 *          serval_fountain_encoder_t* passed to create(); callers MUST keep that
 *          parent encoder alive and unmutated (no reset, encode_block,
 *          add_source_packet, or destroy calls) until the index is destroyed via
 *          serval_fountain_random_repair_index_destroy().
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
/* ========================================================================== */

#define SERVAL_C_ABI_VERSION 1u
#define SERVAL_VERSION_MAJOR 0u
#define SERVAL_VERSION_MINOR 1u
#define SERVAL_VERSION_PATCH 0u
#define SERVAL_MAX_THREADS   128u

/* Mode 1 constants */
#define SERVAL_FOUNTAIN_MAX_K                          16777215u
#define SERVAL_FOUNTAIN_AUTO_THRESHOLD                 UINT32_C(0xFFFFFFFF)
#define SERVAL_FOUNTAIN_INVALID_COORD                  UINT64_C(4294967296)
#define SERVAL_FOUNTAIN_HEADER_BYTES                   16u
#define SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES       4u
#define SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES       16u
#define SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES       4u
#define SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES 6u
#define SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES 8u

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

typedef uint32_t serval_fountain_decode_regime_t;
enum {
    SERVAL_FOUNTAIN_REGIME_NONE              = 0,
    SERVAL_FOUNTAIN_REGIME_ZERO_LOSS         = 1,
    SERVAL_FOUNTAIN_REGIME_A_DIRECT          = 2,
    SERVAL_FOUNTAIN_REGIME_A_RESIDUAL        = 3,
    SERVAL_FOUNTAIN_REGIME_B_DENSE           = 4,
    SERVAL_FOUNTAIN_REGIME_C_SPARSE          = 5,
    SERVAL_FOUNTAIN_REGIME_BC_HYBRID         = 6
};

typedef uint32_t serval_fountain_cache_policy_t;
enum {
    SERVAL_FOUNTAIN_CACHE_FULL    = 0, /* default (~3.01x block RAM): full epoch + DFS + micro cache */
    SERVAL_FOUNTAIN_CACHE_NO_DFS  = 1, /* omits persistent DFS cache (~2.01x block RAM) */
    SERVAL_FOUNTAIN_CACHE_MINIMAL = 2  /* polynomial + mask only (~1.004x block RAM) */
};

typedef uint32_t serval_random_repair_index_mode_t;
enum {
    SERVAL_RANDOM_REPAIR_INDEX_BALANCED = 0, /* default: subfield-image compressed rational Hermite jet index */
    SERVAL_RANDOM_REPAIR_INDEX_FAST     = 1, /* near-full low-degree hybrid minimizing per-query probes */
    SERVAL_RANDOM_REPAIR_INDEX_COMPACT  = 2  /* compact ~4x-block low-degree hybrid minimizing index RAM */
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
 *     (emit_*_const, serval_fountain_decode_block*, create_with_pool, num_threads).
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
/* Mode 1: Horizon-Free Exact-MDS Block Fountain                              */
/* ========================================================================== */

typedef struct serval_fountain_encoder serval_fountain_encoder_t;
typedef struct serval_fountain_decoder serval_fountain_decoder_t;
typedef struct serval_fountain_random_repair_index serval_fountain_random_repair_index_t;
typedef struct serval_fountain_decode_plan serval_fountain_decode_plan_t;

/* 24 bytes, zero implicit padding. Always initialize via serval_fountain_config_default(). */
typedef struct serval_fountain_config {
    uint32_t direct_cauchy_max_erasures;     /* SERVAL_FOUNTAIN_AUTO_THRESHOLD = auto, 0 = off */
    uint32_t residual_fastpath_max_erasures; /* SERVAL_FOUNTAIN_AUTO_THRESHOLD = auto, 0 = off */
    uint32_t dense_block_min_packets;        /* 0 = auto */
    uint32_t sparse_direct_max_count;        /* default 32 */
    uint32_t single_emit_cache_rows;         /* default 16, 0 = off */
    uint32_t num_threads;                    /* 0 or 1 = single-threaded (default); 2..128 = private pool */
} serval_fountain_config_t;

/* 40 bytes, zero implicit padding. */
typedef struct serval_fountain_decode_stats {
    serval_fountain_decode_regime_t regime;
    serval_tier_t active_tier;
    uint32_t k;
    uint32_t domain_t;
    uint32_t lost_source_count;
    uint32_t repair_used_count;
    uint32_t dense_block_count;
    uint32_t sparse_repair_count;
    uint32_t max_coord;
    uint32_t reserved; /* always 0 */
} serval_fountain_decode_stats_t;

/* 16 bytes, zero implicit padding. Optional compact LE wire framing header. */
typedef struct serval_fountain_packet_header {
    uint32_t block_id;
    uint32_t packet_id;     /* [0, k) = source; >= k = repair (repair_idx = packet_id - k) */
    uint32_t k;             /* source block size K */
    uint32_t payload_bytes; /* original source payload size S */
} serval_fountain_packet_header_t;

/* Pure Mode 1 helpers (all exported symbols; safe for ctypes/FFI). */
SERVAL_C_API const char* SERVAL_CALL serval_fountain_regime_name(serval_fountain_decode_regime_t regime);
SERVAL_C_API const char* SERVAL_CALL serval_random_repair_index_mode_name(
    serval_random_repair_index_mode_t mode);
SERVAL_C_API void SERVAL_CALL serval_fountain_config_default(serval_fountain_config_t* out_cfg);

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_domain_size(uint32_t k);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_max_repair_count(uint32_t k);
SERVAL_C_API int SERVAL_CALL serval_fountain_is_source_packet(uint32_t k, uint32_t packet_id);
SERVAL_C_API int SERVAL_CALL serval_fountain_is_valid_packet_id(uint32_t k, uint32_t packet_id);

/* Return 0 sentinel (never a valid repair ID/coord since K >= 1, T >= 1) if out of range. */
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_repair_packet_id(uint32_t k, uint32_t repair_idx);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_repair_coord(uint32_t k, uint32_t repair_idx);

/* Returns [0, 0xFFFFFFFF] for valid (k, packet_id), or SERVAL_FOUNTAIN_INVALID_COORD (2^32). */
SERVAL_C_API uint64_t SERVAL_CALL serval_fountain_packet_id_to_coord(uint32_t k, uint32_t packet_id);

/* Returns SERVAL_TIER_8/16/32 for valid (k, packet_id), or SERVAL_TIER_INVALID (0) if invalid. */
SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_packet_tier(uint32_t k, uint32_t packet_id);

/*
 * Mode 1 wire payload sizes:
 *   - Source (packet_id < k): S bytes (FountainDecoder also accepts align_up(S, 4)).
 *   - Tier-8 repair (T <= 256 && coord < 256): S bytes (decoder also accepts align_up(S, 4)).
 *   - Tier-16 / Tier-32 repair (T > 256 || coord >= 256): exact align_up(S, 4) bytes.
 * All helpers return 0 on invalid arguments or size_t overflow.
 */
SERVAL_C_API size_t SERVAL_CALL serval_fountain_max_repair_wire_bytes(size_t packet_bytes);
SERVAL_C_API size_t SERVAL_CALL serval_fountain_packet_wire_bytes(
    size_t packet_bytes,
    uint32_t k,
    uint32_t packet_id);
SERVAL_C_API size_t SERVAL_CALL serval_fountain_repair_wire_bytes_for_index(
    size_t packet_bytes,
    uint32_t k,
    uint32_t repair_idx);

/*
 * Portable 16-byte little-endian Mode 1 packet header serialization.
 * Validates buffer bounds (requires >= 16 bytes; < 16 -> SERVAL_STATUS_INVALID_SIZE),
 * non-overlapping input/output storage, and structural header fields
 * (1 <= k < 2^24, payload_bytes >= 1, and packet_id within the valid 2^32
 * coordinate horizon); overlap or violation of any listed field constraint
 * returns SERVAL_STATUS_INVALID_ARGUMENT before writing outputs.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_fountain_packet_header_t* out_hdr);

/*
 * Mode 1 self-describing variable-width M1-Var (4..16 B) and session-known-(K, S)
 * framing profiles (M1-S4 4 B, M1-B6 6 B, M1-B8 8 B).
 *   - serval_fountain_header_validate(): returns 1 if hdr is non-NULL, non-wrapping,
 *     and satisfies 1 <= k < 2^24, payload_bytes >= 1 (align_up(S, 4) representable
 *     in size_t), and packet_id within the 2^32 coordinate horizon; else 0.
 *   - serval_fountain_header_compact_size_from_tag(): returns exact M1-Var wire
 *     length in [4, 16], or 0 if reserved k_code == 3.
 *   - serval_fountain_header_compact_size(): returns exact M1-Var wire length in
 *     [4, 16], or 0 if hdr is NULL, wraps, or fails validation.
 *   - All serialize/deserialize functions check buffer bounds, address-space wrap
 *     (SERVAL_STATUS_INVALID_SIZE), pointer disjointness across all supplied ranges
 *     (SERVAL_STATUS_INVALID_ARGUMENT), and canonical minimal encoding; outputs
 *     (including optional out_written / out_consumed when non-NULL) are mutated
 *     ONLY on SERVAL_STATUS_OK.
 */
SERVAL_C_API int SERVAL_CALL serval_fountain_header_validate(
    const serval_fountain_packet_header_t* hdr);
SERVAL_C_API size_t SERVAL_CALL serval_fountain_header_compact_size_from_tag(
    uint8_t tag);
SERVAL_C_API size_t SERVAL_CALL serval_fountain_header_compact_size(
    const serval_fountain_packet_header_t* hdr);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize_compact(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize_compact(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_fountain_packet_header_t* out_hdr,
    size_t* out_consumed);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize_session_id4(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize_session_id4(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint32_t session_block_id,
    uint32_t session_k,
    uint32_t session_s,
    serval_fountain_packet_header_t* out_hdr);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize_session_blk16_id4(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize_session_blk16_id4(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint32_t session_k,
    uint32_t session_s,
    serval_fountain_packet_header_t* out_hdr);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize_session_blk32_id4(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize_session_blk32_id4(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint32_t session_k,
    uint32_t session_s,
    serval_fountain_packet_header_t* out_hdr);

/* --- Mode 1: Fountain Encoder --- */

/*
 * Policy-aware Mode 1 encoder memory footprint sizing helpers.
 *   - workspace_bytes_with_policy(): returns required persistent workspace bytes
 *     for (k, packet_bytes, cfg, policy), or 0 on invalid arguments/policy/overflow.
 *     cfg == NULL uses serval_fountain_config_default().
 *   - emit_scratch_bytes_with_policy(): returns required temporary emit scratch
 *     bytes for (k, packet_bytes, max_threads, policy), or 0 on invalid arguments/
 *     policy/overflow (max_threads == 0 treats as 1; values > 128 clamp to 128).
 */
SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_workspace_bytes_with_policy(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy);
/*
 * Extended persistent workspace sizing helper supporting opt-in double-buffered
 * incremental GF(2^16) Tier-3 epoch rebase (`incremental_epoch_rebase`: strictly
 * 0 = off [+0 B vs legacy] or 1 = on; any other value returns 0).
 */
SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_workspace_bytes_ex(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    int incremental_epoch_rebase);
SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_emit_scratch_bytes_with_policy(
    uint32_t k,
    size_t packet_bytes,
    uint32_t max_threads,
    serval_fountain_cache_policy_t policy);

/*
 * cfg == NULL uses serval_fountain_config_default().
 * Sets *out_enc = NULL on error, EXCEPT when preflight rejects out_enc / cfg
 * overlap (SERVAL_STATUS_INVALID_ARGUMENT) or an address-space-wrapping
 * cfg / out_enc extent (SERVAL_STATUS_INVALID_SIZE), in either of which
 * *out_enc is left untouched.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_create(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_encoder_t** out_enc);

/*
 * Create a Mode 1 encoder with an explicit opt-in persistent cache policy
 * (SERVAL_FOUNTAIN_CACHE_FULL / NO_DFS / MINIMAL), allocating only that policy's
 * internal workspace & scratch footprint. Same NULL/wrap/overlap contract as
 * serval_fountain_encoder_create().
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_create_with_policy(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    serval_fountain_encoder_t** out_enc);

/*
 * Create a Mode 1 encoder with an explicit cache policy (pass
 * SERVAL_FOUNTAIN_CACHE_FULL (0) for the default policy matching
 * serval_fountain_encoder_create()) and an optional shared thread pool.
 *   - pool == NULL: behaves identically to serval_fountain_encoder_create_with_policy().
 *   - pool != NULL: retains an internal reference to `pool` and spawns ZERO
 *     private worker threads. cfg->num_threads is still validated
 *     (<= SERVAL_MAX_THREADS) when cfg != NULL, while pool's thread count
 *     overrides cfg->num_threads for workspace/scratch sizing, dispatch, and
 *     serval_fountain_encoder_num_threads() — both at create time and across
 *     all subsequent serval_fountain_encoder_reset[_with_policy]() calls.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_create_with_pool(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    serval_thread_pool_t* pool,
    serval_fountain_encoder_t** out_enc);

/*
 * Extended Mode 1 encoder creation supporting explicit cache policy, opt-in
 * double-buffered incremental GF(2^16) Tier-3 epoch rebase
 * (`incremental_epoch_rebase`: strictly 0 or 1; any other value returns
 * SERVAL_STATUS_INVALID_ARGUMENT), and an optional shared thread pool (NULL =
 * private pool per cfg->num_threads). Same NULL/wrap/overlap contract as
 * serval_fountain_encoder_create_with_pool().
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_create_ex(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    int incremental_epoch_rebase,
    serval_thread_pool_t* pool,
    serval_fountain_encoder_t** out_enc);

/* NULL-safe no-op returning SERVAL_STATUS_OK. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_destroy(
    serval_fountain_encoder_t* enc);

/*
 * Transactional reset for a new block (k, packet_bytes).
 * cfg == NULL preserves the encoder's existing config (including num_threads);
 * preserves the encoder's existing cache policy and incremental_epoch_rebase flag.
 * On error or OOM, leaves the encoder's prior initialized state intact.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_reset(
    serval_fountain_encoder_t* enc,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg);

/*
 * Transactional reset for a new block (k, packet_bytes) with an explicit opt-in
 * persistent cache policy (SERVAL_FOUNTAIN_CACHE_FULL / NO_DFS / MINIMAL).
 * cfg == NULL preserves the encoder's existing config (including num_threads);
 * preserves the encoder's existing incremental_epoch_rebase flag.
 * Reallocates internal workspace/scratch to the new policy's footprint when the
 * policy changes; on any error or OOM, leaves the encoder's prior state intact.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_reset_with_policy(
    serval_fountain_encoder_t* enc,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy);

/*
 * Transactional extended reset with explicit cache policy and opt-in
 * `incremental_epoch_rebase` flag (strictly 0 or 1; any other value returns
 * SERVAL_STATUS_INVALID_ARGUMENT). cfg == NULL preserves the encoder's existing
 * serval_fountain_config_t fields (including num_threads). Stages new workspace
 * storage whenever layout, policy, or incremental_epoch_rebase changes; on any
 * error or OOM, leaves the encoder's prior initialized state intact.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_reset_ex(
    serval_fountain_encoder_t* enc,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    int incremental_epoch_rebase);

/* Streaming source ingestion: data_bytes must equal packet_bytes. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_add_source_packet(
    serval_fountain_encoder_t* enc,
    uint32_t source_idx,
    const uint8_t* data,
    size_t data_bytes);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_finalize_source(
    serval_fountain_encoder_t* enc);

/* Bulk encode from K source pointers (src_count must equal k; each >= packet_bytes). */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_encode_block(
    serval_fountain_encoder_t* enc,
    const uint8_t* const* src_ptrs,
    uint32_t src_count);

/*
 * Bulk encode from a single contiguous buffer of K rows spaced by row_stride bytes.
 * row_stride == 0 defaults to packet_bytes. Requires row_stride >= packet_bytes
 * and src_bytes >= (K - 1) * row_stride + packet_bytes.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_encode_block_contiguous(
    serval_fountain_encoder_t* enc,
    const uint8_t* src_data,
    size_t src_bytes,
    size_t row_stride);

/*
 * Emit single repair at 0-based repair_idx (packet_id = K + repair_idx).
 * Validates out_cap >= serval_fountain_repair_wire_bytes_for_index(S, K, repair_idx)
 * before writing; writes exact byte count to *out_written if non-NULL.
 * Dispatches multi-threaded evaluation via the encoder's configured/attached pool
 * when num_threads > 1 and workload exceeds parallel_min_work_bytes.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair(
    serval_fountain_encoder_t* enc,
    uint32_t repair_idx,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written);

/*
 * Emit `count` consecutive repairs starting at start_repair_idx.
 * If out_caps != NULL, validates out_caps[i] >= wire_bytes[i] for every i before writing.
 * If out_written_lens != NULL, stores exact wire_bytes[i] for every i.
 * All output buffers must be pairwise disjoint and disjoint from control arrays.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_batch(
    serval_fountain_encoder_t* enc,
    uint32_t start_repair_idx,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    size_t* out_written_lens);

/*
 * Emit `count` consecutive repairs into a contiguous buffer of rows spaced by row_stride.
 * row_stride == 0 defaults to serval_fountain_max_repair_wire_bytes(S).
 * Validates row_stride >= wire_bytes[i] for every i and total bounds before writing.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_batch_contiguous(
    serval_fountain_encoder_t* enc,
    uint32_t start_repair_idx,
    uint32_t count,
    uint8_t* out_buf,
    size_t out_bytes,
    size_t row_stride,
    size_t* out_written_lens);

/*
 * Emit an arbitrary set of `count` repairs at repair_indices[0..count-1]
 * (unsorted, sparse, cross-tier, or duplicates allowed). Auto-grows internal
 * scratch workspace as needed (returns SERVAL_STATUS_OUT_OF_MEMORY on OOM).
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_set(
    serval_fountain_encoder_t* enc,
    const uint32_t* repair_indices,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    size_t* out_written_lens);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_set_contiguous(
    serval_fountain_encoder_t* enc,
    const uint32_t* repair_indices,
    uint32_t count,
    uint8_t* out_buf,
    size_t out_bytes,
    size_t row_stride,
    size_t* out_written_lens);

/*
 * Concurrent `const` Mode 1 repair emission on a finalized encoder (no external locks).
 *   - Thread safety: once serval_fountain_encoder_encode_block[_contiguous]() or
 *     serval_fountain_encoder_finalize_source() returns SERVAL_STATUS_OK, any
 *     number of threads may concurrently call serval_fountain_encoder_emit_*_const()
 *     (and const getters) on the SAME `const serval_fountain_encoder_t*` with
 *     zero external locks, provided each call uses disjoint output buffers and
 *     disjoint `scratch` (or `scratch == NULL`) and no thread concurrently
 *     mutates or destroys `enc`. (Unpooled calls never block; pooled calls
 *     dispatch via `pool` and may synchronize/wait internally on worker threads.)
 *   - Zero encoder mutation: reads ONLY immutable finalized polynomial planes;
 *     does NOT modify enc's internal caches, active_tier(), or emitted_repairs().
 *   - Pool contract: `pool == NULL` executes strictly single-threaded (1T,
 *     never borrowing enc's private/attached pool); `pool != NULL` dispatches
 *     via `pool` (caller must keep `pool` live until the call returns).
 *     `emit_repair_batch[_contiguous]_const()` with `count == 1` and `pool != NULL`
 *     dispatches directly to parallel single-point evaluation; `emit_repair_const()`
 *     has no pool parameter and remains strictly single-threaded (1T).
 *   - Dual-mode caller scratch contract:
 *       * `scratch != NULL`: zero heap allocations! For non-zero work, must
 *         provide at least the matching
 *         `serval_fountain_encoder_const_emit*_scratch_bytes(...)` bytes (any
 *         smaller `scratch_bytes` returns SERVAL_STATUS_WORKSPACE_TOO_SMALL
 *         regardless of pointer alignment, touching zero bytes of `scratch` or
 *         outputs). Any pointer alignment is accepted (63-byte alignment slack is
 *         built into every sizing helper). Must be disjoint from `enc`, all
 *         outputs, and all caller metadata arrays (all disjointness checks run
 *         strictly read-only BEFORE writing any byte to `scratch` or outputs).
 *         Caller-provided `scratch` is NOT zeroed before return (persistent
 *         handle-owned pointer tables remain cleared per contract #5).
 *         Zero-count batch/set calls (`count == 0`) validate handle state,
 *         range-wrap, and `scratch` aliasing against `enc`/`pool`, then return
 *         SERVAL_STATUS_OK early without touching `scratch` or checking
 *         `scratch_bytes` against the minimum workspace size.
 *       * `scratch == NULL && scratch_bytes == 0`: allocates a call-scoped
 *         temporary workspace internally (returns SERVAL_STATUS_OUT_OF_MEMORY
 *         on OOM) and frees it before returning.
 *       * `scratch == NULL && scratch_bytes != 0`: returns
 *         SERVAL_STATUS_INVALID_ARGUMENT.
 *   - Sizing helpers (pure functions; max_threads == 0 -> 1; return 0 on
 *     invalid arguments or size_t overflow):
 *       * const_emit_scratch_bytes(k, S, max_threads): validates
 *         max_threads <= SERVAL_MAX_THREADS and returns the exact 1T bound
 *         enforced by emit_repair_const() (>= 64 for valid k, S).
 *       * const_emit_batch_scratch_bytes(k, S, count, max_threads): exact
 *         bound for emit_repair_batch[_contiguous]_const() (>= 64 for valid
 *         k, S, including count == 0).
 *       * const_emit_set_scratch_bytes(k, S, count, max_threads): exact bound
 *         for emit_repair_set[_contiguous]_const(); returns 0 when count == 0
 *         (matching C++ required_emit_set_scratch_bytes).
 */
SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_const_emit_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t max_threads);

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_const_emit_batch_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t count,
    uint32_t max_threads);

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_const_emit_set_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t count,
    uint32_t max_threads);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_const(
    const serval_fountain_encoder_t* enc,
    uint32_t repair_idx,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    void* scratch,
    size_t scratch_bytes);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_batch_const(
    const serval_fountain_encoder_t* enc,
    uint32_t start_repair_idx,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    size_t* out_written_lens,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_batch_contiguous_const(
    const serval_fountain_encoder_t* enc,
    uint32_t start_repair_idx,
    uint32_t count,
    uint8_t* out_buf,
    size_t out_bytes,
    size_t row_stride,
    size_t* out_written_lens,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_set_const(
    const serval_fountain_encoder_t* enc,
    const uint32_t* repair_indices,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    size_t* out_written_lens,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_set_contiguous_const(
    const serval_fountain_encoder_t* enc,
    const uint32_t* repair_indices,
    uint32_t count,
    uint8_t* out_buf,
    size_t out_bytes,
    size_t row_stride,
    size_t* out_written_lens,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes);

/* NULL-safe const-handle encoder accessors (return 0 / SERVAL_TIER_INVALID on NULL). */
SERVAL_C_API int SERVAL_CALL serval_fountain_encoder_finalized(const serval_fountain_encoder_t* enc);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_encoder_source_count(const serval_fountain_encoder_t* enc);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_encoder_domain_size(const serval_fountain_encoder_t* enc);
SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_packet_bytes(const serval_fountain_encoder_t* enc);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_encoder_added_source_count(const serval_fountain_encoder_t* enc);
SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_encoder_base_tier(const serval_fountain_encoder_t* enc);
SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_encoder_active_tier(const serval_fountain_encoder_t* enc);
SERVAL_C_API uint64_t SERVAL_CALL serval_fountain_encoder_emitted_repairs(const serval_fountain_encoder_t* enc);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_encoder_num_threads(const serval_fountain_encoder_t* enc);

/* Query active persistent cache policy; returns SERVAL_STATUS_INVALID_ARGUMENT on NULL or INVALID_SIZE on wrap. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_cache_policy(
    const serval_fountain_encoder_t* enc,
    serval_fountain_cache_policy_t* out_policy);

/* NULL-safe getter: returns 1 if incremental_epoch_rebase is enabled on enc, else 0. */
SERVAL_C_API int SERVAL_CALL serval_fountain_encoder_incremental_epoch_rebase(
    const serval_fountain_encoder_t* enc);

/* --- Mode 1: Opt-In Random-Repair Jet Index (F2-A) --- */

/*
 * Opt-in caller-created Padé-Hermite rational jet index for sublinear random-ID
 * Tier-3 repair emission (+0 B overhead on serval_fountain_encoder_t when unused).
 *   - BORROWED-ENCODER LIFETIME CONTRACT: `enc` (passed to create()) MUST be
 *     finalized and MUST remain alive and UNMUTATED (no reset, add_source_packet,
 *     encode_block, mutable emit_repair*, or destroy calls) for the entire
 *     lifetime of the returned index (until
 *     serval_fountain_random_repair_index_destroy() completes).
 *   - Lock-Free Concurrent Read-Only Emission: after create() returns
 *     SERVAL_STATUS_OK, any number of threads may concurrently call
 *     serval_fountain_random_repair_index_emit_repair() and const getters on the
 *     SAME `const serval_fountain_random_repair_index_t*` with zero external
 *     locks, provided each call uses disjoint output buffers and disjoint
 *     `scratch` (or `scratch == NULL`). Emitted wire bytes are bit-exact with
 *     serval_fountain_encoder_emit_repair().
 *   - Parent thread-cap note: if the borrowed parent `enc` was created with
 *     `cfg->num_threads >= 2` or `create_with_pool(..., pool_n)`, internal
 *     parallel fanout inside `create()` / `emit_repair()` is capped at the
 *     parent encoder's configured `max_parallel_threads` (a 1T parent leaves the
 *     cap unset at 0 so any larger `pool` scales freely; scratch sizing always
 *     remains safe >= cap).
 *   - Sizing helpers (pure functions; max_threads == 0 -> 1; return 0 on invalid
 *     arguments, invalid mode, max_threads > SERVAL_MAX_THREADS, or overflow):
 *       * workspace_bytes(k, S, mode): persistent index workspace allocated
 *         inside the index handle by create().
 *       * init_scratch_bytes(k, S, mode, max_threads): exact external scratch
 *         bound for create() (includes 63-byte alignment slack).
 *       * emit_scratch_bytes(k, S, mode, max_threads): exact external scratch
 *         bound for emit_repair() (includes 63-byte alignment slack).
 *   - Dual-mode scratch contract (both create() and emit_repair()):
 *       * `scratch != NULL`: zero heap allocations for scratch; requires at
 *         least the corresponding `*_scratch_bytes(...)` bound (smaller ->
 *         SERVAL_STATUS_WORKSPACE_TOO_SMALL touching 0 bytes). Must be disjoint
 *         from enc (and its workspace), index, pool, and all outputs.
 *       * `scratch == NULL && scratch_bytes == 0`: temporary internal allocation.
 *       * `scratch == NULL && scratch_bytes != 0`: SERVAL_STATUS_INVALID_ARGUMENT.
 */
SERVAL_C_API size_t SERVAL_CALL serval_fountain_random_repair_index_workspace_bytes(
    uint32_t k,
    size_t packet_bytes,
    serval_random_repair_index_mode_t mode);

SERVAL_C_API size_t SERVAL_CALL serval_fountain_random_repair_index_init_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    serval_random_repair_index_mode_t mode,
    uint32_t max_threads);

SERVAL_C_API size_t SERVAL_CALL serval_fountain_random_repair_index_emit_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    serval_random_repair_index_mode_t mode,
    uint32_t max_threads);

/*
 * Build an immutable random-repair jet index borrowing finalized `enc`.
 * `pool == NULL` executes 1T; `pool != NULL` is borrowed only for create().
 * Sets *out_index = NULL on error, EXCEPT when preflight rejects overlap among
 * out_index, init_scratch, enc (and its workspace), and pool
 * (SERVAL_STATUS_INVALID_ARGUMENT) or an address-space-wrapping extent
 * (SERVAL_STATUS_INVALID_SIZE), in which case *out_index is left untouched.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_random_repair_index_create(
    const serval_fountain_encoder_t* enc,
    serval_random_repair_index_mode_t mode,
    serval_thread_pool_t* pool,
    void* init_scratch,
    size_t init_scratch_bytes,
    serval_fountain_random_repair_index_t** out_index);

/* NULL-safe no-op returning SERVAL_STATUS_OK. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_random_repair_index_destroy(
    serval_fountain_random_repair_index_t* index);

/*
 * Lock-free concurrent const single-repair emission via the jet index.
 * Validates repair_idx < max_repair_count(K), out_cap >= wire_len
 * (repair_wire_bytes_for_index(S, K, repair_idx)), and full disjointness among
 * the active `wire_len` prefix of out_buf, out_written, scratch, index (and its
 * workspace), borrowed parent encoder (and its workspace), and pool BEFORE
 * writing any output or scratch bytes.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_random_repair_index_emit_repair(
    const serval_fountain_random_repair_index_t* index,
    uint32_t repair_idx,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes);

/* NULL-safe const-handle numeric accessors (return 0 on NULL). */
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_random_repair_index_source_count(
    const serval_fountain_random_repair_index_t* index);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_random_repair_index_domain_size(
    const serval_fountain_random_repair_index_t* index);
SERVAL_C_API size_t SERVAL_CALL serval_fountain_random_repair_index_packet_bytes(
    const serval_fountain_random_repair_index_t* index);

/*
 * Query the index mode. Returns SERVAL_STATUS_INVALID_ARGUMENT on NULL `index`
 * or `out_mode`, or if `out_mode` overlaps `index`, `index`'s workspace, or the
 * borrowed parent encoder / workspace (SERVAL_STATUS_INVALID_SIZE on wrap).
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_random_repair_index_mode(
    const serval_fountain_random_repair_index_t* index,
    serval_random_repair_index_mode_t* out_mode);

/* --- Mode 1: Fountain Decoder --- */

/*
 * cfg == NULL uses serval_fountain_config_default().
 * Sets *out_dec = NULL on error, EXCEPT when preflight rejects out_dec / cfg
 * overlap (SERVAL_STATUS_INVALID_ARGUMENT) or an address-space-wrapping
 * cfg / out_dec extent (SERVAL_STATUS_INVALID_SIZE), in either of which
 * *out_dec is left untouched.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_create(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_decoder_t** out_dec);

/*
 * Create a Mode 1 decoder attached to an optional shared thread pool.
 *   - pool == NULL: behaves identically to serval_fountain_decoder_create().
 *   - pool != NULL: retains an internal reference to `pool` and spawns ZERO
 *     private worker threads. cfg->num_threads is still validated
 *     (<= SERVAL_MAX_THREADS) when cfg != NULL, while pool's thread count
 *     overrides cfg->num_threads for workspace sizing, dispatch, and
 *     serval_fountain_decoder_num_threads() — both at create time and across
 *     all subsequent serval_fountain_decoder_reset() calls.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_create_with_pool(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_thread_pool_t* pool,
    serval_fountain_decoder_t** out_dec);

/* NULL-safe no-op returning SERVAL_STATUS_OK. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_destroy(
    serval_fountain_decoder_t* dec);

/*
 * Transactional reset for a new block (k, packet_bytes).
 * cfg == NULL preserves the decoder's existing config (including num_threads).
 * On error or OOM, leaves the decoder's prior initialized state intact.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_reset(
    serval_fountain_decoder_t* dec,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg);

/*
 * Ingest one received packet.
 * Source and Tier-8 repairs accept data_bytes == S or align_up(S, 4).
 * Tier-16 and Tier-32 repairs require exact data_bytes == align_up(S, 4).
 * Returns SERVAL_STATUS_DUPLICATE_PACKET if packet_id is currently retained.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_add_packet(
    serval_fountain_decoder_t* dec,
    uint32_t packet_id,
    const uint8_t* data,
    size_t data_bytes);

SERVAL_C_API int SERVAL_CALL serval_fountain_decoder_can_decode(const serval_fountain_decoder_t* dec);

/*
 * Reconstruct all K source packets into out_src_ptrs[0..out_count-1] (out_count == k).
 * Surviving source entries may be NULL to skip copying; every non-NULL output
 * entry (surviving or lost) MUST provide >= packet_bytes, and lost source
 * entries MUST be non-NULL. Non-NULL output buffers must be pairwise disjoint
 * and disjoint from out_src_ptrs.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_decode(
    serval_fountain_decoder_t* dec,
    uint8_t* const* out_src_ptrs,
    uint32_t out_count);

/* Reconstruct all K source packets into contiguous rows spaced by row_stride (0 -> S). */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_decode_contiguous(
    serval_fountain_decoder_t* dec,
    uint8_t* out_data,
    size_t out_bytes,
    size_t row_stride);

/*
 * Temporary scratch bytes required by serval_fountain_decoder_verify_extra_packet()
 * for caller-supplied external scratch (includes 63-byte alignment slack).
 * cfg == NULL uses serval_fountain_config_default(); max_threads == 0 -> 1;
 * returns 0 on invalid arguments, max_threads > SERVAL_MAX_THREADS, or overflow.
 */
SERVAL_C_API size_t SERVAL_CALL serval_fountain_decoder_verify_extra_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    uint32_t max_threads);

/*
 * Opt-in K+1 deterministic barycentric syndrome check against the decoder's
 * canonical K physically resident packets (all received_source_count() sources
 * plus the lowest K - received_source_count() physically resident repairs).
 *   - Read-only quiescent concurrency: safe for concurrent calls across threads
 *     on a quiescent `const serval_fountain_decoder_t*` while no thread mutates
 *     or destroys `dec`, provided each call's `scratch` (if non-NULL) and
 *     `out_consistent` (if non-NULL) are disjoint from each other, from every
 *     concurrent call's writable buffers and active `data_bytes` inputs, and
 *     from `dec`, `dec`'s workspace, and `pool`.
 *   - Arrival-order invariance: returns SERVAL_STATUS_DUPLICATE_PACKET iff
 *     `packet_id` matches one of the canonical K physically resident packets;
 *     any displaced/ignored surplus repair is accepted as a distinct (K+1)-th
 *     verification point.
 *   - Pool & parent thread-cap contract: `pool == NULL` runs strictly 1T (never
 *     borrowing dec's private/attached pool); `pool != NULL` dispatches via
 *     `pool` (borrowed for the call). If `dec` was created with
 *     `cfg->num_threads >= 2` or `create_with_pool(..., pool_n)`, internal
 *     parallel fanout is capped at `dec`'s `max_parallel_threads` (a 1T decoder
 *     leaves the cap unset at 0; scratch sizing remains safe >= cap).
 *   - Dual-mode scratch contract & zero-alloc preflight precedence:
 *       * Preflight errors (NeedMorePackets / CapacityExceeded / DuplicatePacket
 *         / InvalidSize) are validated with ZERO heap allocations BEFORE
 *         checking `scratch_bytes` or allocating temporary scratch — in BOTH
 *         external-scratch and `(NULL, 0)` auto-alloc modes.
 *       * `scratch != NULL`: zero heap allocations; requires at least
 *         `serval_fountain_decoder_verify_extra_scratch_bytes(k, S, cfg, eff_threads)`
 *         bytes (smaller -> SERVAL_STATUS_WORKSPACE_TOO_SMALL touching 0 bytes).
 *       * `scratch == NULL && scratch_bytes == 0`: temporary internal allocation
 *         (SERVAL_STATUS_OUT_OF_MEMORY on OOM).
 *       * `scratch == NULL && scratch_bytes != 0`: SERVAL_STATUS_INVALID_ARGUMENT.
 *   - `*out_consistent` (nullable) contract:
 *       * Preflight failure (NULL/unready/bad ID/duplicate canonical packet/bad
 *         size/wrap/aliasing/WorkspaceTooSmall/OOM): returns error status and
 *         leaves `*out_consistent` UNTOUCHED.
 *       * Syndrome == 0: sets `*out_consistent = 1` (if non-NULL) and returns
 *         SERVAL_STATUS_OK.
 *       * Syndrome != 0 (wire corruption detected): sets `*out_consistent = 0`
 *         (if non-NULL) and returns SERVAL_STATUS_INVALID_ARGUMENT.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_verify_extra_packet(
    const serval_fountain_decoder_t* dec,
    uint32_t packet_id,
    const uint8_t* data,
    size_t data_bytes,
    int* out_consistent,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes);

/*
 * One-shot staged block decode using the decoder's configured (k, packet_bytes, cfg).
 * Resets internal block state, ingests packet_count packets (if packet_lens == NULL,
 * assumes canonical serval_fountain_packet_wire_bytes(S, K, packet_ids[i])), and
 * reconstructs all K source packets.
 * Surviving source entries in out_src_ptrs may be NULL to skip copying; every
 * non-NULL output entry (surviving or lost) MUST provide >= packet_bytes, and
 * lost source entries MUST be non-NULL (matching decode()). Non-NULL output
 * buffers must be pairwise disjoint and disjoint from all input packets and
 * caller metadata arrays.
 * On success, internal state and stats remain populated and reusable (can_decode() == 1).
 * On ANY error (whenever dec != NULL), internal state is reset cleanly to an empty
 * initialized decoder.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_decode_block(
    serval_fountain_decoder_t* dec,
    const uint32_t* packet_ids,
    const uint8_t* const* packet_ptrs,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* const* out_src_ptrs,
    uint32_t out_count);

/*
 * One-shot contiguous block decode.
 * in_row_stride == 0 defaults to serval_fountain_max_repair_wire_bytes(S).
 * out_row_stride == 0 defaults to packet_bytes.
 * If packet_lens == NULL, each packet's length is serval_fountain_packet_wire_bytes(S, K, id).
 * The contiguous output span must be disjoint from packets_data, packet_ids, and
 * packet_lens (read/read overlap among input/metadata spans is permitted).
 * On success, internal state and stats remain populated and reusable (can_decode() == 1).
 * On ANY error (whenever dec != NULL), internal state is reset cleanly to an empty
 * initialized decoder.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_decode_block_contiguous(
    serval_fountain_decoder_t* dec,
    const uint32_t* packet_ids,
    const uint8_t* packets_data,
    size_t packets_bytes,
    size_t in_row_stride,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t out_row_stride);

/* NULL-safe const-handle decoder accessors. */
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_source_count(const serval_fountain_decoder_t* dec);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_domain_size(const serval_fountain_decoder_t* dec);
SERVAL_C_API size_t SERVAL_CALL serval_fountain_decoder_packet_bytes(const serval_fountain_decoder_t* dec);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_received_source_count(const serval_fountain_decoder_t* dec);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_received_repair_count(const serval_fountain_decoder_t* dec);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_received_count(const serval_fountain_decoder_t* dec);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_missing_source_count(const serval_fountain_decoder_t* dec);
SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_decoder_active_tier(const serval_fountain_decoder_t* dec);
SERVAL_C_API serval_fountain_decode_regime_t SERVAL_CALL serval_fountain_decoder_last_regime(
    const serval_fountain_decoder_t* dec);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_last_stats(
    const serval_fountain_decoder_t* dec,
    serval_fountain_decode_stats_t* out_stats);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_num_threads(const serval_fountain_decoder_t* dec);

/*
 * Stateless, borrowed zero-copy, thread-safe Mode 1 block decode (no decoder handle).
 *   - Concurrency: freely concurrent across any number of threads (zero shared
 *     decoder state; optional `pool` may be shared concurrently across threads).
 *   - Zero-copy borrowed input path: delegates directly to C++
 *     FountainDecoder::decode_block_stateless(), avoiding the staged-plane
 *     double-copy required by stateful serval_fountain_decoder_decode_block*().
 *   - Pool contract: `pool == NULL` executes strictly 1T (cfg->num_threads is
 *     validated <= SERVAL_MAX_THREADS when cfg != NULL, but never spawns
 *     ephemeral OS threads); `pool != NULL` dispatches via `pool` (caller must
 *     keep `pool` live until the call returns).
 *   - Dual-mode caller scratch contract:
 *       * `scratch != NULL`: zero heap allocations! For `packet_count > 0`,
 *         size via serval_fountain_decode_block_scratch_bytes(k, S, packet_count,
 *         cfg, max_threads) (packet_count == 0 defaults to k; callers passing
 *         packet_count > k MUST size with packet_count >= actual_packet_count).
 *         Any smaller `scratch_bytes` returns SERVAL_STATUS_WORKSPACE_TOO_SMALL
 *         regardless of pointer alignment (touching zero bytes of `scratch`,
 *         outputs, or `out_stats`). Includes 63-byte alignment slack and
 *         C-wrapper staging so ANY buffer alignment works cleanly for both
 *         pointer-form and contiguous-form.
 *       * `scratch == NULL && scratch_bytes == 0`: allocates a temporary
 *         workspace internally (SERVAL_STATUS_OUT_OF_MEMORY on OOM).
 *       * `scratch == NULL && scratch_bytes != 0`: SERVAL_STATUS_INVALID_ARGUMENT.
 *   - Strict C ABI aliasing & error semantics:
 *       * All non-NULL output packet buffers, `scratch` (if non-NULL), and
 *         `out_stats` (if non-NULL) MUST be pairwise disjoint and disjoint from
 *         `cfg`, all input packet buffers, and all metadata arrays (checked
 *         read-only BEFORE writing any byte to `scratch` or outputs).
 *       * `out_stats` (nullable) is populated ONLY on SERVAL_STATUS_OK (with
 *         reserved == 0) and left untouched on every error return.
 *       * `packet_count == 0` validates k, packet_bytes, cfg, out_count == k
 *         (pointer form), range-wrap, and aliasing among cfg/pool/scratch/out_stats,
 *         then returns SERVAL_STATUS_NEED_MORE_PACKETS early without touching
 *         `scratch` or checking `scratch_bytes` against the minimum workspace size.
 *       * Surviving-source entries in `out_src_ptrs` may be NULL to skip copy;
 *         lost source entries MUST be non-NULL.
 *       * `packet_lens == NULL` infers canonical packet_wire_bytes(S, K, pid);
 *         non-NULL `packet_lens` accepts S or align_up(S, 4) for source/Tier-8
 *         packets and align_up(S, 4) for Tier-16/32 repairs.
 */
SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_block_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg,
    uint32_t max_threads);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_block(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    const uint32_t* packet_ids,
    const uint8_t* const* packet_ptrs,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* const* out_src_ptrs,
    uint32_t out_count,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes,
    serval_fountain_decode_stats_t* out_stats);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_block_contiguous(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    const uint32_t* packet_ids,
    const uint8_t* packets_data,
    size_t packets_bytes,
    size_t in_row_stride,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t out_row_stride,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes,
    serval_fountain_decode_stats_t* out_stats);

/* --- Mode 1: Immutable Shared Multi-Stripe Decode Plan (7.5a) --- */

/*
 * Immutable S-independent scalar decode plan shared lock-free read-only across
 * concurrent threads/CCDs for lockstep multi-chunk stripes sharing the same
 * packet-ID erasure geometry.
 *   - `packet_ids` passed to create() is copied internally and does NOT need to
 *     remain live after create() returns.
 *   - Sequential scan precedence (matching decode_block): out-of-horizon IDs
 *     fail with SERVAL_STATUS_CAPACITY_EXCEEDED and duplicate source / currently
 *     logically-retained repair IDs fail with SERVAL_STATUS_DUPLICATE_PACKET
 *     immediately during the left-to-right scan (BEFORE NEED_MORE_PACKETS and
 *     BEFORE WORKSPACE_TOO_SMALL).
 *   - Lock-free concurrent stripe decode: any number of threads may concurrently
 *     call serval_fountain_decode_plan_decode_stripe[_contiguous]() and const
 *     getters on the SAME `const serval_fountain_decode_plan_t*` with disjoint
 *     output buffers, disjoint `out_stats`, and disjoint `stripe_scratch` (or
 *     `stripe_scratch == NULL`).
 *   - Threading, pool & scratch contract:
 *       * `cfg->num_threads` is validated (<= SERVAL_MAX_THREADS) when
 *         `cfg != NULL`, and never spawns private threads; parallelism is
 *         governed purely by the explicit `pool` / `max_threads` arguments
 *         (matching serval_fountain_decode_block), so
 *         plan_stripe_scratch_bytes(plan, S, max_threads) <=
 *         stripe_scratch_bytes(k, S, packet_count, cfg, max_threads) holds for
 *         all valid `cfg` and `max_threads`.
 *       * `pool` passed to create() or decode_stripe[_contiguous]() is borrowed
 *         only for the duration of that call (`pool == NULL` runs 1T).
 *       * Dual-mode scratch for create() and decode_stripe[_contiguous]():
 *         non-NULL scratch performs zero heap allocations (undersized ->
 *         SERVAL_STATUS_WORKSPACE_TOO_SMALL touching 0 bytes); `(NULL, 0)`
 *         allocates temporary aligned scratch internally (SERVAL_STATUS_OUT_OF_MEMORY
 *         on OOM); `(NULL, non-zero)` returns SERVAL_STATUS_INVALID_ARGUMENT.
 *   - Scratch sizing:
 *       * workspace_bytes(k, ids, count, cfg): persistent C++ scalar plan arena
 *         bytes (excluding tiny C-wrapper metadata copies `packet_ids_copy` /
 *         `src_present`).
 *       * init_scratch_bytes(k, ids, count, cfg, max_threads): external scratch
 *         bound for create() (includes 63-byte alignment slack).
 *       * stripe_scratch_bytes(k, S, packet_count, cfg, max_threads):
 *         conservative pre-create upper bound for decode_stripe[_contiguous]()
 *         (packet_count < k clamps to k; callers passing packet_count > k to
 *         create() must pass packet_count >= actual packet_count).
 *       * plan_stripe_scratch_bytes(plan, S, max_threads): tight plan-specific
 *         bound for this initialized plan (always <= conservative bound; covers
 *         both pointer-form and contiguous-form decode_stripe with 63B slack).
 *   - Strict C ABI aliasing & nullability for decode_stripe[_contiguous]():
 *       * `packet_count` must equal input_packet_count(plan) and `out_count`
 *         must equal source_count(plan) (else SERVAL_STATUS_INVALID_SIZE).
 *       * Surviving-source entries in `out_src_ptrs` MAY be NULL (skip copy);
 *         lost-source entries MUST be non-NULL (checked before scratch sizing).
 *       * All non-NULL output buffers (or active `out_required` prefix in
 *         contiguous form), `stripe_scratch`, and `out_stats` must be pairwise
 *         disjoint and disjoint from plan, pool, all input buffers (or active
 *         `in_used_bytes` prefix in contiguous form), and all caller metadata
 *         arrays. `out_stats` is populated ONLY on SERVAL_STATUS_OK (with
 *         reserved == 0).
 */
SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_plan_workspace_bytes(
    uint32_t k,
    const uint32_t* packet_ids,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg);

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_plan_init_scratch_bytes(
    uint32_t k,
    const uint32_t* packet_ids,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg,
    uint32_t max_threads);

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_plan_stripe_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg,
    uint32_t max_threads);

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_plan_plan_stripe_scratch_bytes(
    const serval_fountain_decode_plan_t* plan,
    size_t packet_bytes,
    uint32_t max_threads);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_plan_create(
    uint32_t k,
    const uint32_t* packet_ids,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg,
    serval_thread_pool_t* pool,
    void* init_scratch,
    size_t init_scratch_bytes,
    serval_fountain_decode_plan_t** out_plan);

/* NULL-safe no-op returning SERVAL_STATUS_OK. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_plan_destroy(
    serval_fountain_decode_plan_t* plan);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_plan_decode_stripe(
    const serval_fountain_decode_plan_t* plan,
    size_t packet_bytes,
    const uint8_t* const* packet_ptrs,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* const* out_src_ptrs,
    uint32_t out_count,
    serval_thread_pool_t* pool,
    void* stripe_scratch,
    size_t stripe_scratch_bytes,
    serval_fountain_decode_stats_t* out_stats);

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_plan_decode_stripe_contiguous(
    const serval_fountain_decode_plan_t* plan,
    size_t packet_bytes,
    const uint8_t* packets_data,
    size_t packets_bytes,
    size_t in_row_stride,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t out_row_stride,
    serval_thread_pool_t* pool,
    void* stripe_scratch,
    size_t stripe_scratch_bytes,
    serval_fountain_decode_stats_t* out_stats);

/* NULL-safe const-handle decode-plan accessors (return 0 / SERVAL_TIER_INVALID on NULL). */
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_source_count(
    const serval_fountain_decode_plan_t* plan);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_domain_size(
    const serval_fountain_decode_plan_t* plan);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_input_packet_count(
    const serval_fountain_decode_plan_t* plan);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_lost_source_count(
    const serval_fountain_decode_plan_t* plan);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_dense_block_count(
    const serval_fountain_decode_plan_t* plan);
SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_sparse_repair_count(
    const serval_fountain_decode_plan_t* plan);
SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_decode_plan_active_tier(
    const serval_fountain_decode_plan_t* plan);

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
    SERVAL_WIRE_V2_BLOCK_PC             =   3u,
    SERVAL_WIRE_V2_BLOCK_P32            =   4u,
    SERVAL_WIRE_V2_STREAM_T64           = 100u, /* requires SERVAL_ENABLE_EXPERIMENTAL_V2 */
    SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL   = 101u, /* requires SERVAL_ENABLE_EXPERIMENTAL_V2 */
    SERVAL_WIRE_V2_BLOCK_B32_HEAVY      = 102u, /* requires SERVAL_ENABLE_EXPERIMENTAL_V2 */
    SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT = 103u  /* requires SERVAL_ENABLE_EXPERIMENTAL_V2 */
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
    SERVAL_V2_LAW_DEFAULT  = 0u, /* PC6/PC6-32 @ K=1024, PC5/PC5-32 @ K=4096/16384; R4 D=3; T32 W=64 */
    SERVAL_V2_LAW_PC5      = 1u, /* explicit PC5 assertion: valid ONLY at K in {4096, 16384} on profiles 3 & 4 */
    SERVAL_V2_LAW_R4_D5    = 2u, /* selects D=5 9-slot sender queue on STREAM_R4 (1) */
    SERVAL_V2_LAW_R6_ORTHO = 3u  /* selects R6 6-moment witness law on STREAM_R4 (1) */
};

typedef uint32_t serval_v2_flags_t;
enum {
    SERVAL_V2_FLAG_BORROW_SOURCE   = 1u << 0,
    SERVAL_V2_FLAG_BORROW_REPAIR   = 1u << 1,
    SERVAL_V2_FLAG_LAZY_FULL_SCAN  = 1u << 2,
    SERVAL_V2_FLAG_REF_SHAKE128    = 1u << 3,
    SERVAL_V2_FLAG_FULL_SPILL      = 1u << 4,
    /* Opt-in M2-DEC lazy reorder-horizon repair staging (+0 B workspace; ignored as
     * a no-op on encoders). When active, add_source/add_repair may return
     * SERVAL_STATUS_NEED_DRAIN before consuming the incoming packet if endangered or
     * newly matured staged repairs recover packets (drain pop_recovered() and retry
     * idempotently). Single-hole / determined repair sets solve immediately; to flush
     * underdetermined multi-hole staged repairs at talkspurt/stream EOS without more
     * source packets, send a repair covering the same/earlier endpoint or advancing
     * past the reorder horizon. */
    SERVAL_V2_FLAG_M2_LAZY_HORIZON = 1u << 5
};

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
 *     overlap validation succeeds. Packet inputs are copied/consumed synchronously
 *     (BORROW_SOURCE | BORROW_REPAIR rejected on stream_v2_*).
 *   - stream_v2_encoder_add_source() requires contiguous 0-based sequence numbers
 *     starting at seq == 0 after create or reset (0, 1, 2, ...); non-zero initial
 *     seq or non-contiguous seq returns SERVAL_STATUS_INVALID_ARGUMENT.
 *   - fountain_v2_{encode,decode}_block() borrows are strictly call-scoped.
 *     When (flags & (BORROW_SOURCE | BORROW_REPAIR)) == (BORROW_SOURCE | BORROW_REPAIR),
 *     decode_block takes K + 2 exclusively borrowed, 64B-aligned, pairwise-disjoint
 *     writable row_bytes slots in pkt_slots[0..K+1]: each surviving systematic
 *     out_sources[i] may alias its matching surviving systematic slot (which is
 *     never overwritten during elimination), whereas each missing out_sources[i]
 *     may alias only a unique non-systematic (repair or spare) slot in
 *     pkt_slots[0..K+1] (or a disjoint caller buffer) for <= 1.15x in-place
 *     recovery. Without BORROW_SOURCE | BORROW_REPAIR, all out_sources[0..K-1]
 *     buffers must be pairwise disjoint from each other, pkt_slots, and workspace.
 *     All algebraic consistency checks complete prior to output publication.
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
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_v2_config_default(
    serval_v2_options_t* out_opts,
    serval_wire_profile_t profile);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_v2_workspace_bytes(
    const serval_v2_options_t* opts,
    size_t* out_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_v2_encode_block(
    const serval_v2_options_t* opts,
    const uint8_t* const* src_ptrs,
    const uint32_t* repair_ids,
    uint8_t* const* out_repairs,
    size_t repair_count,
    void* workspace,
    size_t workspace_bytes);
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_v2_decode_block(
    const serval_v2_options_t* opts,
    const uint32_t* pkt_ids,
    uint8_t* const* pkt_slots,
    size_t pkt_count,
    uint8_t* const* out_sources,
    void* workspace,
    size_t workspace_bytes);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SERVAL_SERVAL_C_H */
