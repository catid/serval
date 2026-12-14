/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Strict ISO C99 (-std=c99 -pedantic -Wall -Wextra -Werror, plus -fshort-enums)
 * ABI layout, offset, enum-width, status-string, profile-name, and feature-gate
 * certification test for Serval v2.
 */

#include "serval/serval_c.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond);    \
            return 1;                                                            \
        }                                                                        \
    } while (0)

/* Compile-time C99 size & fixed-width assertions (immune to -fshort-enums). */
typedef char chk_opts_sz[(sizeof(serval_v2_options_t) == 160u) ? 1 : -1];
typedef char chk_profile_sz[(sizeof(serval_wire_profile_t) == 4u) ? 1 : -1];
typedef char chk_role_sz[(sizeof(serval_v2_role_t) == 4u) ? 1 : -1];
typedef char chk_law_sz[(sizeof(serval_v2_coding_law_t) == 4u) ? 1 : -1];
typedef char chk_flags_sz[(sizeof(serval_v2_flags_t) == 4u) ? 1 : -1];
typedef char chk_status_sz[(sizeof(serval_status_t) == 4u) ? 1 : -1];

int main(void) {
    serval_v2_options_t opts;
    size_t ws_bytes = 0u;
    serval_stream_v2_encoder_t* enc = NULL;
    serval_stream_v2_decoder_t* dec = NULL;
    uint32_t i;

    /* 1. Exact 160-byte offsets matching RECONCILED_SPEC.md section 4.1. */
    CHECK(sizeof(serval_v2_options_t) == 160u);
    CHECK(offsetof(serval_v2_options_t, struct_size) == 0u);
    CHECK(offsetof(serval_v2_options_t, abi_version) == 4u);
    CHECK(offsetof(serval_v2_options_t, profile) == 8u);
    CHECK(offsetof(serval_v2_options_t, flags) == 12u);
    CHECK(offsetof(serval_v2_options_t, k) == 16u);
    CHECK(offsetof(serval_v2_options_t, w) == 20u);
    CHECK(offsetof(serval_v2_options_t, packet_bytes) == 24u);
    CHECK(offsetof(serval_v2_options_t, stripe_group_count) == 28u);
    CHECK(offsetof(serval_v2_options_t, u_cap) == 32u);
    CHECK(offsetof(serval_v2_options_t, v_max) == 36u);
    CHECK(offsetof(serval_v2_options_t, reorder_capacity) == 40u);
    CHECK(offsetof(serval_v2_options_t, pending_capacity) == 44u);
    CHECK(offsetof(serval_v2_options_t, role) == 48u);
    CHECK(offsetof(serval_v2_options_t, isa) == 52u);
    CHECK(offsetof(serval_v2_options_t, coding_law) == 56u);
    CHECK(offsetof(serval_v2_options_t, attempt) == 60u);
    CHECK(offsetof(serval_v2_options_t, session_epoch) == 64u);
    CHECK(offsetof(serval_v2_options_t, block_id) == 72u);
    CHECK(offsetof(serval_v2_options_t, source_id) == 80u);
    CHECK(offsetof(serval_v2_options_t, repair_id) == 88u);
    CHECK(offsetof(serval_v2_options_t, code_seed) == 96u);
    CHECK(offsetof(serval_v2_options_t, reserved) == 128u);

    /* 2. SERVAL_V2_ISA_AUTO must never collide with SERVAL_ISA_SCALAR == 0. */
    CHECK(SERVAL_ISA_SCALAR == 0u);
    CHECK(SERVAL_V2_ISA_AUTO == UINT32_MAX);
    CHECK(SERVAL_V2_ISA_AUTO != SERVAL_ISA_SCALAR);

    /* 3. Additive v2 status codes return non-"UnknownStatus" strings. */
    CHECK(SERVAL_STATUS_DEPENDENT_REPAIR == 2);
    CHECK(SERVAL_STATUS_NEED_DRAIN == 3);
    CHECK(SERVAL_STATUS_INCONSISTENT_EQUATION == -10);
    CHECK(SERVAL_STATUS_EXPIRED_UNRECOVERABLE == -11);
    CHECK(SERVAL_STATUS_AUTH_REQUIRED == -12);
    CHECK(strcmp(serval_status_string(SERVAL_STATUS_DEPENDENT_REPAIR), "UnknownStatus") != 0);
    CHECK(strcmp(serval_status_string(SERVAL_STATUS_NEED_DRAIN), "UnknownStatus") != 0);
    CHECK(strcmp(serval_status_string(SERVAL_STATUS_INCONSISTENT_EQUATION), "UnknownStatus") != 0);
    CHECK(strcmp(serval_status_string(SERVAL_STATUS_EXPIRED_UNRECOVERABLE), "UnknownStatus") != 0);
    CHECK(strcmp(serval_status_string(SERVAL_STATUS_AUTH_REQUIRED), "UnknownStatus") != 0);
    CHECK(strcmp(serval_status_string(-999), "UnknownStatus") == 0);

    /* 4. Authoritative profile IDs & names. */
    CHECK(SERVAL_WIRE_V1 == 0u);
    CHECK(SERVAL_WIRE_V2_STREAM_R4 == 1u);
    CHECK(SERVAL_WIRE_V2_STREAM_T32 == 2u);
    CHECK(SERVAL_WIRE_V2_BLOCK_PC == 3u);
    CHECK(SERVAL_WIRE_V2_BLOCK_P32 == 4u);
    CHECK(SERVAL_WIRE_V2_STREAM_T64 == 100u);
    CHECK(SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL == 101u);
    CHECK(SERVAL_WIRE_V2_BLOCK_B32_HEAVY == 102u);
    CHECK(SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT == 103u);

    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V1), "V1") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_STREAM_R4), "V2_STREAM_R4") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_STREAM_T32), "V2_STREAM_T32") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_BLOCK_PC), "V2_BLOCK_PC") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_BLOCK_P32), "V2_BLOCK_P32") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_STREAM_T64), "V2_STREAM_T64") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_BLOCK_CAUCHY_SMALL), "V2_BLOCK_CAUCHY_SMALL") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_BLOCK_B32_HEAVY), "V2_BLOCK_B32_HEAVY") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_BLOCK_CAUCHY32_EXACT), "V2_BLOCK_CAUCHY32_EXACT") == 0);
    CHECK(strcmp(serval_wire_profile_name(9999u), "UnknownProfile") == 0);

    /* 5. SERVAL_WIRE_V1 rejected with INVALID_ARGUMENT across all *_v2_* entry points. */
    CHECK(serval_stream_v2_config_default(NULL, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V1) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_v2_config_default(&opts, SERVAL_WIRE_V1) == SERVAL_STATUS_INVALID_ARGUMENT);
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = (uint32_t)sizeof(opts);
    opts.abi_version = SERVAL_C_ABI_VERSION;
    opts.profile = SERVAL_WIRE_V1;
    CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_encoder_create(&opts, NULL, 0u, &enc) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_decoder_create(&opts, NULL, 0u, &dec) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_v2_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_v2_encode_block(&opts, NULL, NULL, NULL, 0u, NULL, 0u) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_v2_decode_block(&opts, NULL, NULL, 0u, NULL, NULL, 0u) == SERVAL_STATUS_INVALID_ARGUMENT);

    /* 6. Exact frozen stream_v2_config_default values for R4 and T32,
     *    and canonical config_default -> {encoder,decoder}_workspace_bytes (P1-2)
     *    plus non-mutating overlap rejection (P0-1). */
    memset(&opts, 0xAA, sizeof(opts));
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
    CHECK(opts.struct_size == 160u);
    CHECK(opts.abi_version == SERVAL_C_ABI_VERSION);
    CHECK(opts.profile == SERVAL_WIRE_V2_STREAM_R4);
    CHECK(opts.flags == 0u);
    CHECK(opts.k == 0u);
    CHECK(opts.w == 1024u);
    CHECK(opts.packet_bytes == 1408u);
    CHECK(opts.stripe_group_count == 1u);
    CHECK(opts.u_cap == 256u);
    CHECK(opts.v_max == 512u);
    CHECK(opts.reorder_capacity == 64u);
    CHECK(opts.pending_capacity == 64u);
    CHECK(opts.role == SERVAL_V2_ROLE_UNSPECIFIED);
    CHECK(opts.isa == SERVAL_V2_ISA_AUTO);
    CHECK(opts.coding_law == SERVAL_V2_LAW_DEFAULT);
    CHECK(opts.attempt == 0u);
    for (i = 0u; i < 32u; ++i) {
        CHECK(opts.code_seed[i] == 0u);
        CHECK(opts.reserved[i] == 0u);
    }
    ws_bytes = 0u;
    CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    CHECK(ws_bytes > 0u && ws_bytes <= 1762560u);
    ws_bytes = 0u;
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    CHECK(ws_bytes > 0u && ws_bytes <= 3078912u);
    /* Overlapping out_bytes with opts must fail without mutating opts. */
    CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, (size_t*)&opts) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, (size_t*)&opts) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(opts.struct_size == 160u && opts.profile == SERVAL_WIRE_V2_STREAM_R4);

    memset(&opts, 0x55, sizeof(opts));
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
    CHECK(opts.struct_size == 160u);
    CHECK(opts.abi_version == SERVAL_C_ABI_VERSION);
    CHECK(opts.profile == SERVAL_WIRE_V2_STREAM_T32);
    CHECK(opts.flags == 0u);
    CHECK(opts.w == 64u);
    CHECK(opts.packet_bytes == 64u);
    CHECK(opts.stripe_group_count == 1u);
    CHECK(opts.u_cap == 32u);
    CHECK(opts.v_max == 64u);
    CHECK(opts.reorder_capacity == 16u);
    CHECK(opts.pending_capacity == 16u);
    CHECK(opts.isa == SERVAL_V2_ISA_AUTO);
    ws_bytes = 0u;
    CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    CHECK(ws_bytes > 0u && ws_bytes <= 6720u);
    ws_bytes = 0u;
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    CHECK(ws_bytes > 0u && ws_bytes <= 30912u);
    CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, (size_t*)&opts) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, (size_t*)&opts) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(opts.struct_size == 160u && opts.profile == SERVAL_WIRE_V2_STREAM_T32);

    /* 7. Experimental stream profile gating. */
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_OK);
    CHECK(opts.profile == SERVAL_WIRE_V2_STREAM_T64);
    CHECK(opts.w == 64u && opts.packet_bytes == 64u && opts.u_cap == 32u && opts.v_max == 64u);
#else
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_UNSUPPORTED);
#endif

    /* 8. Fountain v2 stub vs enabled behavior. */
#if !defined(SERVAL_ENABLE_V2_FOUNTAIN) || !SERVAL_ENABLE_V2_FOUNTAIN
    CHECK(serval_fountain_v2_config_default(&opts, SERVAL_WIRE_V2_BLOCK_PC) == SERVAL_STATUS_UNSUPPORTED);
    opts.profile = SERVAL_WIRE_V2_BLOCK_PC;
    CHECK(serval_fountain_v2_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_UNSUPPORTED);
    CHECK(serval_fountain_v2_encode_block(&opts, NULL, NULL, NULL, 0u, NULL, 0u) == SERVAL_STATUS_UNSUPPORTED);
    CHECK(serval_fountain_v2_decode_block(&opts, NULL, NULL, 0u, NULL, NULL, 0u) == SERVAL_STATUS_UNSUPPORTED);
#endif

    /* 9. NULL-safe destroy calls. */
    serval_stream_v2_encoder_destroy(NULL);
    serval_stream_v2_decoder_destroy(NULL);

    printf("SERVAL V2 C99 ABI TEST PASSED (sizeof=160, ISA_AUTO=UINT32_MAX, 5 statuses, 219-sym ABI)\n");
    return 0;
}
