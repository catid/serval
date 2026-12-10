#ifndef SERVAL_SERVAL_C_H
#define SERVAL_SERVAL_C_H

/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Zero-dependency C99 / C11 / C++20 FFI for Serval (cheetah-rateless):
 *   - Mode 1: Horizon-Free Exact-MDS Block Fountain
 *             (serval_fountain_encoder_t / serval_fountain_decoder_t)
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
 *   3. Thread safety (!Sync), shared process state & POSIX cancellation:
 *      concurrent calls on the SAME handle require external synchronization.
 *      Distinct handles maintain independent codec state and execute freely in
 *      parallel; any shared process-global bookkeeping (such as core read-only
 *      lookup tables, workspace generation counters, and the process-global
 *      forced-ISA override controlled by serval_set_forced_isa /
 *      serval_clear_forced_isa) is internally synchronized. On POSIX platforms,
 *      callers using asynchronous cancellation (PTHREAD_CANCEL_ASYNCHRONOUS)
 *      MUST disable cancellation across the entire public C API call and
 *      restore it after return (the internal worker-pool guard protects pool
 *      barriers and thread joins).
 *   4. Strict encoder/decoder thread-count independence (T_enc != T_dec):
 *      each handle owns an independent num_threads setting (0 or 1 = single-
 *      threaded default with zero background threads spawned; 2..128 = private
 *      per-handle worker pool). Wire packets are bit-identical regardless of
 *      thread count.
 *   5. Borrowed buffers, callbacks & aliasing: data buffers passed to encode,
 *      decode, add, emit, pop, copy, or framing calls are borrowed only for the
 *      duration of the call (no function retains caller data buffer pointers
 *      after returning). Exception: a StreamDecoder retains its registered
 *      on_recover function pointer and non-NULL callback's user_ctx until
 *      replaced via serval_stream_decoder_set_recover_callback(), superseded by
 *      a successful serval_stream_decoder_reset(), or destroyed via
 *      serval_stream_decoder_destroy(); callers must keep callback code and
 *      user_ctx live until registration has ended AND every active invocation
 *      using them has returned. Output buffers must be pairwise disjoint and
 *      disjoint from input buffers and caller metadata/control arrays passed to
 *      the same call (read/read input overlap is permitted).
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
#define SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES 6u
#define SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES 7u
#define SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN   UINT64_C(262144)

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
/* Mode 1: Horizon-Free Exact-MDS Block Fountain                              */
/* ========================================================================== */

typedef struct serval_fountain_encoder serval_fountain_encoder_t;
typedef struct serval_fountain_decoder serval_fountain_decoder_t;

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

/* NULL-safe no-op returning SERVAL_STATUS_OK. */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_destroy(
    serval_fountain_encoder_t* enc);

/*
 * Transactional reset for a new block (k, packet_bytes).
 * cfg == NULL preserves the encoder's existing config (including num_threads);
 * preserves the encoder's existing cache policy (FULL by default).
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
 * cfg == NULL preserves the encoder's existing config (including num_threads).
 * Reallocates internal workspace/scratch to the new policy's footprint when the
 * policy changes; on any error or OOM, leaves the encoder's prior state intact.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_reset_with_policy(
    serval_fountain_encoder_t* enc,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy);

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
 * NULL-safe no-op returning SERVAL_STATUS_OK.
 * Returns SERVAL_STATUS_INVALID_ARGUMENT WITHOUT freeing if called from inside
 * an active on_recover callback on the same decoder.
 */
SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_destroy(
    serval_stream_decoder_t* dec);

/*
 * Transactional reset. cfg == NULL preserves existing config (including num_threads)
 * while updating the callback to (on_recover, user_ctx).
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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SERVAL_SERVAL_C_H */
