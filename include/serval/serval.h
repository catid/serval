#ifndef SERVAL_H
#define SERVAL_H

/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Unified Single-Codec Serval Streaming FEC C99 / C11 / C++20 ABI (21 exports, SERVAL_1.0):
 *   - Hybrid Rolling R4 (all integer windows W = 1..16384) + GF(2^32) Cauchy + M2-DEC
 *   - Built-in 3-Tier Priority UEP (Normalized GF(2^8) / GF(2^16) Cauchy + GF(2^32) Tail Promotion)
 *   - Automatic 67-Byte Self-Describing Tiny Framing (<= 64 B payloads, W <= 128)
 *
 * Contract & Security Notes:
 *   1. Status Sign Rule: Every status >= 0 (SERVAL_OK, SERVAL_DEFERRED, SERVAL_DUPLICATE,
 *      SERVAL_DEPENDENT, SERVAL_EXPIRED) indicates that an input packet WAS accepted/processed
 *      and MUST NOT be retried. SERVAL_DRAIN and SERVAL_EMPTY guarantee non-consumption /
 *      non-emission; other negative statuses indicate an error and non-consumption except
 *      General-mode deferred-repair replay SERVAL_INCONSISTENT, which can occur either before
 *      (pre-commit) or after (post-commit) committing the triggering source or repair when a
 *      previously deferred repair fails replay — the triggering item may already have been
 *      committed (retrying it may return SERVAL_DUPLICATE, SERVAL_INCONSISTENT, SERVAL_DRAIN,
 *      or ingest it if pre-commit).
 *   2. Backpressure & Callback Delivery: When serval_decoder_limits_t::on_recovered is non-NULL,
 *      solved packets are popped into internal callback-scratch memory and delivered synchronously
 *      to `on_recovered` so SERVAL_DRAIN never occurs. `payload` is borrowed scratch memory valid
 *      only during the callback invocation; `on_recovered` MUST NOT throw (`noexcept` in C++17+)
 *      and MUST NOT mutate or destroy the active decoder (`SERVAL_INVALID` on reentrant calls).
 *      When on_recovered is NULL, recovered packets accumulate in the bounded internal ring; if
 *      the ring fills, add_source / add_repair returns SERVAL_DRAIN (< 0) without consuming the
 *      input packet — drain via serval_decoder_pop_recovered() and retry the unconsumed packet.
 *   3. Self-Describing Repair Frames, Endpoint Horizon & Non-Cryptographic Integrity: Repair
 *      frames transmit modular exclusive window endpoints (`end_lo32` in 8 B General headers,
 *      `end_lo16` in 20 B Priority CRC-16/CCITT headers, `end_lo8` in 67 B Tiny frames). Fresh
 *      decoders bootstrap at sequence 0 (`win_end in [1, 2^32]` General, `[1, 2^15]` Priority,
 *      `[1, 128]` Tiny) and unwrap subsequent repairs relative to the observed receive frontier
 *      (`[-2^31, +2^31 - 1]` General, `[-2^15, +2^15 - 1]` Priority, `[-127, +128]` Tiny);
 *      late-joining an in-progress stream beyond the unanchored horizon or after a blackout
 *      exceeding half the endpoint modulus requires ingesting at least one source packet via
 *      serval_decoder_add_source() to anchor the 64-bit sequence frontier. Header tags and
 *      CRC-16 guard against accidental misframing/bitrot only; run over an authenticated
 *      transport (DTLS / QUIC / SRTP / WireGuard AEAD) on untrusted networks.
 *   4. Zero Hot-Path Allocations & Workspace Sizing: Call serval_plan() once to resolve all
 *      defaults and query exact 64-byte-aligned workspace sizes. Note that General M2-DEC scales
 *      quadratically in max_active_erasures U (O(U * V * 4 + (W + U) * S) bytes; e.g., U = 256
 *      uses ~1.1 MiB at W = 128, S = 1408, whereas extreme U = 16,384 uses ~1.1-2.2 GiB).
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32) && defined(SERVAL_SHARED)
# if defined(SERVAL_BUILDING)
#  define SERVAL_API __declspec(dllexport)
# else
#  define SERVAL_API __declspec(dllimport)
# endif
#elif defined(__GNUC__) || defined(__clang__)
# define SERVAL_API __attribute__((visibility("default")))
#else
# define SERVAL_API
#endif

#if defined(__GNUC__) || defined(__clang__)
# define SERVAL_MAYBE_UNUSED __attribute__((unused))
#else
# define SERVAL_MAYBE_UNUSED
#endif

#ifdef _WIN32
# define SERVAL_CALL __cdecl
#else
# define SERVAL_CALL
#endif

#if (defined(__cplusplus) && (__cplusplus >= 201703L)) || (defined(_MSVC_LANG) && (_MSVC_LANG >= 201703L))
# define SERVAL_NOEXCEPT_FN noexcept
#else
# define SERVAL_NOEXCEPT_FN
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes: >= 0 means accepted/consumed; < 0 means not consumed or error. */
typedef int32_t serval_status_t;

enum {
    SERVAL_OK           = 0,   /* Operation succeeded / packet consumed or popped */
    SERVAL_DEFERRED     = 1,   /* Future-horizon repair accepted into pending buffer */
    SERVAL_DUPLICATE    = 2,   /* Already-known packet accepted and ignored */
    SERVAL_DEPENDENT    = 3,   /* Linearly dependent repair accepted and discarded */
    SERVAL_EXPIRED      = 4,   /* Packet behind retention horizon accepted and ignored */

    SERVAL_INVALID      = -1,  /* Null/overlapping pointer, bad handle, or invalid parameter */
    SERVAL_SIZE         = -2,  /* Buffer capacity too small or payload length out of range */
    SERVAL_ALIGNMENT    = -3,  /* Workspace pointer is not 64-byte aligned */
    SERVAL_CAPACITY     = -4,  /* Active erasure / variable tableau capacity exceeded */
    SERVAL_INCONSISTENT = -5,  /* Corrupt/mismatched repair header, CRC-16, or contradiction */
    SERVAL_UNSUPPORTED  = -6,  /* Requested SIMD ISA or scope filter unsupported */
    SERVAL_EXHAUSTED    = -7,  /* Per-endpoint repair label budget exhausted */
    SERVAL_NO_MEMORY    = -8,  /* Owning wrapper workspace allocation failed */
    SERVAL_EMPTY        = -9,  /* No source packets to encode, or no recovered packet queued */
    SERVAL_DRAIN        = -10  /* Delivery queue full (packet NOT consumed; pop and retry) */
};

/* SIMD ISA tier selector: 0 (SERVAL_AUTO) auto-detects the fastest supported host tier. */
typedef uint32_t serval_isa_t;

enum {
    SERVAL_AUTO        = 0,
    SERVAL_SCALAR      = 1,
    SERVAL_NEON        = 2,
    SERVAL_SSSE3       = 3,
    SERVAL_AVX128      = 4,
    SERVAL_AVX2        = 5,
    SERVAL_AVX2_GFNI   = 6,
    SERVAL_AVX512      = 7,
    SERVAL_AVX512_GFNI = 8,
    SERVAL_WASM_SIMD128 = 9
};

/* Explicit-zero override for limits fields where 0 means mode-specific default. */
#define SERVAL_NONE UINT32_MAX
#define SERVAL_ALIGNMENT_BYTES 64u

/* Peer-shared wire coding mode: 0 (SERVAL_MODE_AUTO) selects TINY for (S<=64, W<=128) else GENERAL. */
typedef uint32_t serval_mode_t;

enum {
    SERVAL_MODE_AUTO        = 0,
    SERVAL_MODE_GENERAL     = 1,
    SERVAL_MODE_TINY        = 2,
    SERVAL_MODE_PRIORITY    = 3,
    SERVAL_MODE_PRIORITY_8  = 4,
    SERVAL_MODE_PRIORITY_16 = 5
};

/* Source payload framing contract: 0 (SERVAL_VARLEN) allows [0, max_packet_bytes] per packet. */
typedef uint32_t serval_framing_t;

enum {
    SERVAL_VARLEN     = 0,
    SERVAL_FIXED_SIZE = 1
};

/* Packet importance tier (0 = highest priority, default for all modes). */
typedef uint32_t serval_priority_t;

enum {
    SERVAL_HIGH = 0,
    SERVAL_MED  = 1,
    SERVAL_LOW  = 2
};

/* Repair emission scope & tail selector (0 = ordinary scheduled emission). */
typedef uint32_t serval_scope_t;

enum {
    SERVAL_NORMAL    = 0,
    SERVAL_HIGH_ONLY = 1,
    SERVAL_HIGH_MED  = 2,
    SERVAL_ALL       = 3,
    SERVAL_TAIL      = 4
};

/* Read-only scatter-gather byte slice for batch repair ingestion. */
typedef struct {
    const uint8_t *data;
    size_t bytes;
} serval_span_t;

/* Writable scatter-gather byte slice for batch repair emission. */
typedef struct {
    uint8_t *data;
    size_t bytes;
} serval_mut_span_t;

/* serval_frame_t::flags bit 0x1: set when General mode emitted a GF(2^32) Cauchy tail/overflow repair (0 for primary R4, Priority, and Tiny repairs). */
#define SERVAL_FRAME_FLAG_CAUCHY 0x1u

/* Emitted repair metadata (end = newest_seq + 1; wire payload itself is self-describing). */
typedef struct {
    uint64_t end;
    uint32_t bytes;
    uint32_t flags;
} serval_frame_t;

/* Recovered source packet metadata returned by peek/pop or on_recovered callback. */
typedef struct {
    uint64_t seq;
    uint32_t bytes;
    serval_priority_t priority;
} serval_packet_t;

/* Optional repair emission filter (pass NULL for default SERVAL_NORMAL full-window emission). */
typedef struct {
    serval_scope_t scope;
    uint32_t span;
    uint32_t max_source_bytes;
} serval_request_t;

/*
 * Optional synchronous callback invoked from internal callback-scratch storage as each erased
 * source packet is recovered. Must not throw (`noexcept` in C++17+), `payload[0..packet.bytes)`
 * is valid only during the callback call, and mutating/destroying the same decoder inside
 * `on_recovered` is prohibited.
 */
typedef void (SERVAL_CALL *serval_recovered_fn)(
    void *user_context,
    serval_packet_t packet,
    const uint8_t *payload) SERVAL_NOEXCEPT_FN;

/*
 * Peer-shared stream wire contract ({0}-initializing selects W=128, S=1408, AUTO, VARLEN).
 * Every field (including max_packet_bytes) MUST match identically between encoder and decoder:
 * max_packet_bytes defines the wire coded_bytes stride and the SERVAL_MODE_AUTO <= 64 B
 * SERVAL_MODE_TINY vs SERVAL_MODE_GENERAL boundary (it is NOT a local receiver buffer cap).
 */
typedef struct {
    uint64_t epoch;
    uint32_t window_packets;
    uint32_t max_packet_bytes;
    serval_mode_t mode;
    serval_framing_t framing;
    uint8_t code_seed[32];
} serval_stream_params_t;

/* Local receiver resource limits, SIMD override, and optional immediate delivery callback. */
typedef struct {
    uint32_t max_active_erasures;
    uint32_t reorder_packets;
    uint32_t pending_repairs;
    serval_isa_t isa;
    serval_recovered_fn on_recovered;
    void *user_context;
} serval_decoder_limits_t;

/* Resolved configuration and exact 64-byte-aligned workspace sizes returned by serval_plan(). */
typedef struct {
    size_t encoder_workspace_bytes;
    size_t decoder_workspace_bytes;
    size_t max_repair_bytes;
    uint32_t window_packets;
    uint32_t max_packet_bytes;
    serval_mode_t resolved_mode;
    serval_framing_t framing;
    uint32_t max_active_erasures;
    uint32_t reorder_packets;
    uint32_t pending_repairs;
    serval_isa_t resolved_isa;
} serval_plan_t;

/* Cumulative decoder telemetry counters and live solver occupancy. */
typedef struct {
    uint64_t recovered;
    uint64_t dependent;
    uint64_t inconsistent;
    uint64_t expired;
    uint64_t projected;

    uint32_t pivots;
    uint32_t variables;
    uint32_t deferred;
    uint32_t queued;
} serval_stats_t;

typedef char serval_c99_sizeof_status[(sizeof(serval_status_t) == 4u) ? 1 : -1];
typedef char serval_c99_sizeof_isa[(sizeof(serval_isa_t) == 4u) ? 1 : -1];
typedef char serval_c99_sizeof_mode[(sizeof(serval_mode_t) == 4u) ? 1 : -1];
typedef char serval_c99_sizeof_framing[(sizeof(serval_framing_t) == 4u) ? 1 : -1];
typedef char serval_c99_sizeof_priority[(sizeof(serval_priority_t) == 4u) ? 1 : -1];
typedef char serval_c99_sizeof_scope[(sizeof(serval_scope_t) == 4u) ? 1 : -1];
typedef char serval_c99_sizeof_frame[(sizeof(serval_frame_t) == 16u) ? 1 : -1];
typedef char serval_c99_sizeof_packet[(sizeof(serval_packet_t) == 16u) ? 1 : -1];
typedef char serval_c99_sizeof_request[(sizeof(serval_request_t) == 12u) ? 1 : -1];
typedef char serval_c99_sizeof_stream_params[(sizeof(serval_stream_params_t) == 56u) ? 1 : -1];
typedef char serval_c99_sizeof_stats[(sizeof(serval_stats_t) == 56u) ? 1 : -1];

typedef struct serval_encoder serval_encoder_t;
typedef struct serval_decoder serval_decoder_t;

static inline SERVAL_MAYBE_UNUSED void serval_stream_params_default(serval_stream_params_t *params) {
    if (params == NULL) {
        return;
    }
    memset(params, 0, sizeof(*params));
    params->window_packets = 128u;
    params->max_packet_bytes = 1408u;
}

static inline SERVAL_MAYBE_UNUSED void serval_decoder_limits_default(serval_decoder_limits_t *limits) {
    if (limits == NULL) {
        return;
    }
    memset(limits, 0, sizeof(*limits));
    limits->on_recovered = NULL;
    limits->user_context = NULL;
}

/* Introspection (4) */

/* Return semantic library version string ("3.0.0"). */
SERVAL_API const char *SERVAL_CALL serval_version(void);

/* Return human-readable constant name for any serval_status_t value. */
SERVAL_API const char *SERVAL_CALL serval_status_string(serval_status_t status);

/* Return the best ISA tier supported by this host or WebAssembly module. */
SERVAL_API serval_isa_t SERVAL_CALL serval_active_isa(void);

/* Return 1 if `isa` (including SERVAL_AUTO) is supported on the current host CPU, else 0. */
SERVAL_API int32_t SERVAL_CALL serval_isa_supported(serval_isa_t isa);

/* Configuration & Sizing (1) */

/*
 * Validate `params` and optional `limits` (NULL uses mode defaults), resolving all 0/AUTO fields
 * and computing exact 64-byte-aligned encoder/decoder workspace byte counts and max repair size.
 */
SERVAL_API serval_status_t SERVAL_CALL serval_plan(
    const serval_stream_params_t *params,
    const serval_decoder_limits_t *limits,
    serval_plan_t *out_plan);

/* Encoder (6) */

/*
 * Initialize an encoder in caller-provided 64-byte-aligned `workspace` (`>= plan.encoder_workspace_bytes`).
 * Always sets `*out_enc = NULL` on error (when `out_enc` is a valid non-overlapping pointer).
 */
SERVAL_API serval_status_t SERVAL_CALL serval_encoder_create(
    const serval_stream_params_t *params,
    serval_isa_t isa,
    void *workspace,
    size_t workspace_bytes,
    serval_encoder_t **out_enc);

/* Invalidate `enc` in O(1) without freeing caller-owned workspace (NULL is a safe no-op). */
SERVAL_API void SERVAL_CALL serval_encoder_destroy(
    serval_encoder_t *enc);

/* Reset `enc` to sequence 0 for a new `epoch` while reusing its workspace. */
SERVAL_API serval_status_t SERVAL_CALL serval_encoder_reset(
    serval_encoder_t *enc,
    uint64_t epoch);

/*
 * Append the next contiguous source packet to `enc` and optionally write its assigned 0-based
 * monotonic sequence number to `*out_seq` (if non-NULL). Non-priority modes require SERVAL_HIGH (0).
 */
SERVAL_API serval_status_t SERVAL_CALL serval_encoder_add_source(
    serval_encoder_t *enc,
    const uint8_t *data,
    size_t bytes,
    serval_priority_t priority,
    uint64_t *out_seq);

/*
 * Emit one self-describing repair packet into `dst[0..capacity)`.
 * Pass `request == NULL` for default SERVAL_NORMAL emission. Returns SERVAL_EMPTY (< 0) if no
 * sources have been added, or SERVAL_SIZE (< 0, populating `out_frame->bytes`) if `capacity` is too small.
 */
SERVAL_API serval_status_t SERVAL_CALL serval_encoder_emit_repair(
    serval_encoder_t *enc,
    const serval_request_t *request,
    uint8_t *dst,
    size_t capacity,
    serval_frame_t *out_frame);

/*
 * Emit up to `count` self-describing repair packets into scatter-gather `dst_spans[0..count)`
 * (using strip-mined L1D Cauchy/tail batching on General bursts). `out_frames` may be NULL if metadata is unneeded.
 * Writes the number of emitted frames (`0..count`) to `*out_emitted`.
 */
SERVAL_API serval_status_t SERVAL_CALL serval_encoder_emit_repair_batch(
    serval_encoder_t *enc,
    const serval_request_t *request,
    const serval_mut_span_t *dst_spans,
    size_t count,
    serval_frame_t *out_frames,
    size_t *out_emitted);

/* Decoder (10) */

/*
 * Initialize a decoder in caller-provided 64-byte-aligned `workspace` (`>= plan.decoder_workspace_bytes`).
 * `limits` may be NULL for mode defaults.
 * Always sets `*out_dec = NULL` on error (when `out_dec` is a valid non-overlapping pointer).
 */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_create(
    const serval_stream_params_t *params,
    const serval_decoder_limits_t *limits,
    void *workspace,
    size_t workspace_bytes,
    serval_decoder_t **out_dec);

/* Invalidate `dec` in O(1) without freeing caller-owned workspace (NULL is a safe no-op). */
SERVAL_API void SERVAL_CALL serval_decoder_destroy(
    serval_decoder_t *dec);

/* Reset `dec` to clean initial state for `epoch` in O(active high-water) time. */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_reset(
    serval_decoder_t *dec,
    uint64_t epoch);

/*
 * Ingest a received systematic source packet `seq`. Supports late-joining and arbitrary forward
 * loss gaps. Returns >= 0 if consumed, or SERVAL_DRAIN (< 0) if the delivery queue is full.
 */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_source(
    serval_decoder_t *dec,
    uint64_t seq,
    const uint8_t *data,
    size_t bytes,
    serval_priority_t priority);

/*
 * Ingest a self-describing repair packet `wire[0..bytes)`.
 * Returns >= 0 (SERVAL_OK / DEFERRED / DUPLICATE / DEPENDENT / EXPIRED) if consumed, or < 0
 * (including SERVAL_DRAIN when pending deliveries must be drained first) on error / non-consumption
 * (except General-mode deferred-repair replay SERVAL_INCONSISTENT, which can occur either
 * pre-commit or post-commit when a previously deferred repair fails replay, so the triggering
 * repair may already have been committed; retrying it may return SERVAL_DUPLICATE,
 * SERVAL_INCONSISTENT, SERVAL_DRAIN, or ingest it if pre-commit).
 */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_repair(
    serval_decoder_t *dec,
    const uint8_t *wire,
    size_t bytes);

/*
 * Ingest up to `count` self-describing repair packets from scatter-gather `repairs[0..count)`.
 * `out_statuses` is optional (may be NULL). After successful batch-level validation, stops at
 * the first negative status (< 0), storing
 * the exact prefix count (`0..count`) of repairs returning a nonnegative status (>= 0) in
 * `*out_consumed`. The failing item at `repairs[*out_consumed]` is excluded from `*out_consumed`
 * and remains unconsumed except for General-mode deferred-repair replay SERVAL_INCONSISTENT,
 * which can occur either pre-commit or post-commit when a previously deferred repair fails replay:
 * both cases leave `repairs[*out_consumed]` outside `*out_consumed`, and that triggering repair
 * may already have been committed (retrying it may return SERVAL_DUPLICATE, SERVAL_INCONSISTENT,
 * SERVAL_DRAIN, or ingest it if pre-commit).
 */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_repair_batch(
    serval_decoder_t *dec,
    const serval_span_t *repairs,
    size_t count,
    serval_status_t *out_statuses,
    size_t *out_consumed);

/*
 * Inspect the next queued recovered packet's `{seq, bytes, priority}` without consuming it.
 * Returns SERVAL_OK (0) if a packet is ready, or SERVAL_EMPTY (-9) if the queue is empty.
 */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_peek_recovered(
    const serval_decoder_t *dec,
    serval_packet_t *out_packet);

/*
 * Copy and pop the next queued recovered packet into `dst[0..capacity)`.
 * Zero-byte packets succeed even when `dst == NULL && capacity == 0`. If `capacity < out_packet->bytes`,
 * writes `*out_packet` without popping and returns SERVAL_SIZE (-2). Returns SERVAL_EMPTY (-9) when empty.
 */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_pop_recovered(
    serval_decoder_t *dec,
    uint8_t *dst,
    size_t capacity,
    serval_packet_t *out_packet);

/* Replay any eligible deferred repairs and harvest solved packets while respecting reorder_packets.
 * Returns SERVAL_DRAIN (-10) if recovered packets are already queued waiting to be popped. */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_flush(
    serval_decoder_t *dec);

/* Snapshot cumulative recovery/rejection counters and current solver occupancy into `*out_stats`. */
SERVAL_API serval_status_t SERVAL_CALL serval_decoder_stats(
    const serval_decoder_t *dec,
    serval_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* SERVAL_H */
