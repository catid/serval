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
typedef char chk_uep_tier_sz[(sizeof(serval_uep_tier_t) == 1u) ? 1 : -1];
typedef char chk_uep_dir_sz[(sizeof(serval_uep_directive_t) == 4u) ? 1 : -1];
typedef char chk_uep_stats_sz[(sizeof(serval_uep_decoder_stats_t) == 88u) ? 1 : -1];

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

    /* 4. Authoritative streaming profile IDs & names. */
    CHECK(SERVAL_WIRE_V1 == 0u);
    CHECK(SERVAL_WIRE_V2_STREAM_R4 == 1u);
    CHECK(SERVAL_WIRE_V2_STREAM_T32 == 2u);
    CHECK(SERVAL_WIRE_V2_STREAM_T64 == 100u);
    CHECK(SERVAL_WIRE_V2_STREAM_UEP == 101u);

    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V1), "V1") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_STREAM_R4), "V2_STREAM_R4") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_STREAM_T32), "V2_STREAM_T32") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_STREAM_T64), "V2_STREAM_T64") == 0);
    CHECK(strcmp(serval_wire_profile_name(SERVAL_WIRE_V2_STREAM_UEP), "V2_STREAM_UEP") == 0);
    CHECK(strcmp(serval_wire_profile_name(3u), "UnknownProfile") == 0);
    CHECK(strcmp(serval_wire_profile_name(9999u), "UnknownProfile") == 0);

    /* 5. SERVAL_WIRE_V1 rejected with INVALID_ARGUMENT across all *_v2_* entry points. */
    CHECK(serval_stream_v2_config_default(NULL, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V1) == SERVAL_STATUS_INVALID_ARGUMENT);
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = (uint32_t)sizeof(opts);
    opts.abi_version = SERVAL_C_ABI_VERSION;
    opts.profile = SERVAL_WIRE_V1;
    CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_encoder_create(&opts, NULL, 0u, &enc) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_decoder_create(&opts, NULL, 0u, &dec) == SERVAL_STATUS_INVALID_ARGUMENT);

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

    /* 7. Experimental T64 gating vs default-ON first-class UEP C99 API. */
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_OK);
    CHECK(opts.profile == SERVAL_WIRE_V2_STREAM_T64);
    CHECK(opts.w == 64u && opts.packet_bytes == 64u && opts.u_cap == 32u && opts.v_max == 64u);
#else
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_UNSUPPORTED);
#endif
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
    CHECK(opts.profile == SERVAL_WIRE_V2_STREAM_UEP);
    CHECK(opts.w == 128u && opts.packet_bytes == 1408u && opts.u_cap == 64u && opts.v_max == 128u);

    /* 7b. Unified repair_max_wire_bytes across all v2 profiles + strict non-UEP tier rejection. */
    {
        static uint8_t enc_slab[262144 + 128];
        static uint8_t dec_slab[262144 + 128];
        void* enc_ws_ptr = (void*)(((uintptr_t)enc_slab + 63u) & ~(uintptr_t)63u);
        void* dec_ws_ptr = (void*)(((uintptr_t)dec_slab + 63u) & ~(uintptr_t)63u);
        size_t enc_need = 0u, dec_need = 0u, max_wire = 0u, wr = 0u, rlen = 0u;
        uint64_t packed_ord = 0u, rseq = 0u;
        serval_uep_tier_t rtier = 99u;
        serval_uep_decoder_stats_t ustats;
        serval_v2_options_t dec_opts;
        uint8_t src0[96], src1[80], src2[64], wire[256], out[96];

        /* repair_max_wire_bytes works on R4, T32, STREAM_UEP, and T64 (when enabled) */
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_repair_max_wire_bytes(&opts, &max_wire) == SERVAL_STATUS_OK);
        CHECK(max_wire == opts.packet_bytes);
        CHECK(serval_stream_v2_repair_max_wire_bytes(&opts, (size_t*)&opts) == SERVAL_STATUS_INVALID_ARGUMENT);

        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_repair_max_wire_bytes(&opts, &max_wire) == SERVAL_STATUS_OK);
        CHECK(max_wire == 67u);
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc_need) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dec_need) == SERVAL_STATUS_OK);
        CHECK(enc_need <= 262144u && dec_need <= 262144u);
        CHECK(serval_stream_v2_encoder_create(&opts, enc_ws_ptr, enc_need, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dec_ws_ptr, dec_need, &dec) == SERVAL_STATUS_OK);
        for (i = 0u; i < 64u; ++i) src2[i] = (uint8_t)(0x30u ^ i);
        /* Non-zero tier MUST fail closed on non-UEP equal-protection profiles */
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_MID, src2, 64u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_decoder_add_source(dec, 0u, SERVAL_UEP_TIER_LOW, src2, 64u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, src2, 64u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, wire, sizeof(wire), &wr) == SERVAL_STATUS_OK);
        CHECK(wr == max_wire);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, wire, wr) == SERVAL_STATUS_OK);
        /* out_tier overlap rejected before mutation; valid out_tier writes 0 on non-UEP profiles */
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, (serval_uep_tier_t*)&rseq, out, 64u, &rlen) == SERVAL_STATUS_INVALID_ARGUMENT);
        rtier = 77u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, &rtier, out, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rtier == SERVAL_UEP_TIER_HIGH && rlen == 64u && memcmp(out, src2, 64u) == 0);
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);

        /* Pure-C99 end-to-end unified STREAM_UEP: LAW_DEFAULT enc <-> LAW_UEP_GF8_NORM_CAUCHY dec! */
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
        CHECK(opts.profile == SERVAL_WIRE_V2_STREAM_UEP);
        CHECK(opts.coding_law == SERVAL_V2_LAW_DEFAULT);
        CHECK(opts.flags == 0u);
        opts.w = 16u;
        opts.packet_bytes = 96u;
        opts.u_cap = 8u;
        opts.v_max = 16u;
        opts.reorder_capacity = 4u;

        /* Removed legacy tier flags (1<<6, 1<<8) MUST be rejected fail-closed */
        opts.flags = (1u << 6);
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc_need) == SERVAL_STATUS_INVALID_ARGUMENT);
        opts.flags = (1u << 8);
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc_need) == SERVAL_STATUS_INVALID_ARGUMENT);
        opts.flags = 0u;

        CHECK(serval_stream_v2_pack_uep_repair_ord(7u, SERVAL_UEP_DIRECTIVE_HIGH_ONLY, 0u, 0u, &packed_ord) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_pack_uep_repair_ord(7u, SERVAL_UEP_DIRECTIVE_HIGH_ONLY, 4u, 0u, &packed_ord) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_pack_uep_repair_ord(0x80000000u, SERVAL_UEP_DIRECTIVE_FULL, 0u, 0u, &packed_ord) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_repair_max_wire_bytes(&opts, &max_wire) == SERVAL_STATUS_OK);
        CHECK(max_wire == 16u + 2u + 97u && max_wire <= sizeof(wire));

        dec_opts = opts;
        dec_opts.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc_need) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&dec_opts, &dec_need) == SERVAL_STATUS_OK);
        CHECK(enc_need <= 262144u && dec_need <= 262144u);
        CHECK(serval_stream_v2_encoder_create(&opts, enc_ws_ptr, enc_need, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&dec_opts, dec_ws_ptr, dec_need, &dec) == SERVAL_STATUS_OK);

        for (i = 0u; i < 96u; ++i) src0[i] = (uint8_t)(0xA0u ^ i);
        for (i = 0u; i < 80u; ++i) src1[i] = (uint8_t)(0x50u ^ i);
        for (i = 0u; i < 64u; ++i) src2[i] = (uint8_t)(0x30u ^ i);

        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, 3u, src0, 96u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, src0, 97u) == SERVAL_STATUS_INVALID_SIZE);

        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, src0, 96u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_LOW,  src1, 80u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 2u, SERVAL_UEP_TIER_LOW,  src2, 64u) == SERVAL_STATUS_OK);

        /* Drop BOTH seq 0 (HIGH) and seq 1 (LOW), deliver only seq 2 (LOW) + 1 HIGH_ONLY repair! */
        CHECK(serval_stream_v2_decoder_add_source(dec, 2u, SERVAL_UEP_TIER_LOW, src2, 64u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_pack_uep_repair_ord(0u, SERVAL_UEP_DIRECTIVE_HIGH_ONLY, 0u, 0u, &packed_ord) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, packed_ord, wire, sizeof(wire), &wr) == SERVAL_STATUS_OK);
        CHECK(wr <= max_wire);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 2u, wire, wr) == SERVAL_STATUS_OK);

        /* HIGH packet seq 0 recovers immediately even though LOW seq 1 is still lost! */
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rtier == SERVAL_UEP_TIER_HIGH && rlen == 96u && memcmp(out, src0, 96u) == 0);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, NULL, out, sizeof(out), &rlen) == SERVAL_STATUS_NEED_MORE_PACKETS);

        /* Now emit 1 FULL repair (packed_ord accepted by decoder too!) + pop with out_tier=NULL! */
        CHECK(serval_stream_v2_pack_uep_repair_ord(1u, SERVAL_UEP_DIRECTIVE_FULL, 0u, 0u, &packed_ord) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, packed_ord, wire, sizeof(wire), &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, packed_ord, 2u, wire, wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, NULL, out, sizeof(out), &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 1u && rlen == 80u && memcmp(out, src1, 80u) == 0);

        memset(&ustats, 0xFF, sizeof(ustats));
        CHECK(serval_stream_v2_uep_decoder_stats(dec, &ustats) == SERVAL_STATUS_OK);
        CHECK(ustats.total_recoveries == 2u && ustats.reserved == 0u);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }

    /* 8. NULL-safe destroy calls. */
    serval_stream_v2_encoder_destroy(NULL);
    serval_stream_v2_decoder_destroy(NULL);

    printf("SERVAL V2 C99 ABI TEST PASSED (sizeof=160, uep_stats=88, ISA_AUTO=UINT32_MAX, 5 statuses, 101-sym ABI)\n");
    return 0;
}
