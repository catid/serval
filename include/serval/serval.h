#ifndef SERVAL_H
#define SERVAL_H

/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Unified Single-Codec Serval Streaming FEC C99 / C11 / C++20 ABI:
 *   - Hybrid Rolling R4 + Deterministic GF(2^32) Cauchy Overflow + M2-DEC
 *   - Built-in 3-Tier Priority UEP (Normalized GF(2^8) / GF(2^16) Cauchy + GF(2^32) Tail Promotion)
 *   - Automatic 67-Byte Tiny Framing (<= 64 B payloads, W <= 128, continuous label renewal)
 *   - Clean-slate 22-function SERVAL_1.0 ABI surface (libserval.so.1; pre-unification API archived
 *     at archive/serval-v1 with zero binary backward-compatibility coupling), zero hot-path heap allocations.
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

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t serval_status_t;

enum {
    SERVAL_OK           = 0,
    SERVAL_EMPTY        = 1,
    SERVAL_DRAIN        = 2,
    SERVAL_DEFERRED     = 3,
    SERVAL_DUPLICATE    = 4,
    SERVAL_DEPENDENT    = 5,
    SERVAL_EXPIRED      = 6,

    SERVAL_INVALID      = -1,
    SERVAL_SIZE         = -2,
    SERVAL_ALIGNMENT    = -3,
    SERVAL_CAPACITY     = -4,
    SERVAL_INCONSISTENT = -5,
    SERVAL_UNSUPPORTED  = -6,
    SERVAL_EXHAUSTED    = -7,
    SERVAL_NO_MEMORY    = -8
};

typedef uint32_t serval_isa_t;

enum {
    SERVAL_SCALAR      = 0,
    SERVAL_NEON        = 1,
    SERVAL_SSSE3       = 2,
    SERVAL_AVX128      = 3,
    SERVAL_AVX2        = 4,
    SERVAL_AVX2_GFNI   = 5,
    SERVAL_AVX512      = 6,
    SERVAL_AVX512_GFNI = 7
};

#define SERVAL_AUTO UINT32_MAX
#define SERVAL_ALIGNMENT_BYTES 64u

typedef uint32_t serval_priority_t;

enum {
    SERVAL_HIGH = 0,
    SERVAL_MED  = 1,
    SERVAL_LOW  = 2
};

typedef uint32_t serval_scope_t;

enum {
    SERVAL_NORMAL    = 0,
    SERVAL_HIGH_ONLY = 1,
    SERVAL_HIGH_MED  = 2,
    SERVAL_ALL       = 3,
    SERVAL_TAIL      = 4
};

typedef struct {
    uint64_t epoch;

    uint32_t window_packets;
    uint32_t max_packet_bytes;
    uint32_t max_active_erasures;

    uint32_t reorder_packets;
    uint32_t pending_repairs;

    serval_isa_t isa;

    uint32_t enable_priority;
    uint32_t fixed_size;

    uint8_t code_seed[32];
} serval_options_t;

typedef struct {
    uint32_t scope;
    uint32_t span;
    uint32_t max_source_bytes;
} serval_request_t;

typedef struct {
    uint64_t end;
    size_t bytes;
} serval_frame_t;

typedef struct {
    uint64_t seq;
    size_t bytes;
    serval_priority_t priority;
} serval_packet_t;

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
typedef char serval_c99_sizeof_priority[(sizeof(serval_priority_t) == 4u) ? 1 : -1];
typedef char serval_c99_sizeof_options[(sizeof(serval_options_t) == 72u) ? 1 : -1];
typedef char serval_c99_sizeof_request[(sizeof(serval_request_t) == 12u) ? 1 : -1];
typedef char serval_c99_sizeof_stats[(sizeof(serval_stats_t) == 56u) ? 1 : -1];

typedef struct serval_encoder serval_encoder_t;
typedef struct serval_decoder serval_decoder_t;

static inline SERVAL_MAYBE_UNUSED void serval_options_default(serval_options_t *opts) {
    if (opts == NULL) {
        return;
    }
    memset(opts, 0, sizeof(*opts));
    opts->window_packets = 128u;
    opts->max_packet_bytes = 1408u;
    opts->reorder_packets = SERVAL_AUTO;
    opts->pending_repairs = SERVAL_AUTO;
    opts->isa = SERVAL_AUTO;
}

/* Introspection (4) */

SERVAL_API const char *SERVAL_CALL serval_version(void);

SERVAL_API const char *SERVAL_CALL serval_status_string(serval_status_t status);

SERVAL_API serval_isa_t SERVAL_CALL serval_active_isa(void);

SERVAL_API int32_t SERVAL_CALL serval_isa_supported(serval_isa_t isa);

/* Configuration & Sizing (3) */

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_workspace_bytes(
    const serval_options_t *opts,
    size_t *out_bytes);

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_workspace_bytes(
    const serval_options_t *opts,
    size_t *out_bytes);

SERVAL_API serval_status_t SERVAL_CALL serval_repair_max_bytes(
    const serval_options_t *opts,
    size_t *out_bytes);

/* Encoder (6) */

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_create(
    const serval_options_t *opts,
    void *workspace,
    size_t workspace_bytes,
    serval_encoder_t **out_enc);

SERVAL_API void SERVAL_CALL serval_encoder_destroy(
    serval_encoder_t *enc);

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_reset(
    serval_encoder_t *enc,
    uint64_t epoch);

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_add_source(
    serval_encoder_t *enc,
    uint64_t seq,
    serval_priority_t priority,
    const uint8_t *data,
    size_t bytes);

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_emit_repair(
    serval_encoder_t *enc,
    serval_request_t request,
    uint8_t *dst,
    size_t capacity,
    serval_frame_t *out_frame);

SERVAL_API serval_status_t SERVAL_CALL serval_encoder_emit_repair_batch(
    serval_encoder_t *enc,
    serval_request_t request,
    uint8_t *dst,
    size_t capacity,
    size_t stride,
    serval_frame_t *out_frames,
    size_t count,
    size_t *out_done);

/* Decoder (9) */

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_create(
    const serval_options_t *opts,
    void *workspace,
    size_t workspace_bytes,
    serval_decoder_t **out_dec);

SERVAL_API void SERVAL_CALL serval_decoder_destroy(
    serval_decoder_t *dec);

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_reset(
    serval_decoder_t *dec,
    uint64_t epoch);

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_source(
    serval_decoder_t *dec,
    uint64_t seq,
    serval_priority_t priority,
    const uint8_t *data,
    size_t bytes);

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_repair(
    serval_decoder_t *dec,
    uint64_t end,
    const uint8_t *wire,
    size_t bytes);

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_add_repair_batch(
    serval_decoder_t *dec,
    const uint8_t *src,
    size_t capacity,
    size_t stride,
    const serval_frame_t *frames,
    size_t count,
    size_t *out_done);

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_pop_recovered(
    serval_decoder_t *dec,
    uint8_t *dst,
    size_t capacity,
    serval_packet_t *out_packet);

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_flush(
    serval_decoder_t *dec);

SERVAL_API serval_status_t SERVAL_CALL serval_decoder_stats(
    const serval_decoder_t *dec,
    serval_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* SERVAL_H */
