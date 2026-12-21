/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Pure C99 / C11 (-fshort-enums) / Shared-Library ABI Verification for SERVAL_1.0:
 *   - Exercises all 22 exported C99 functions
 *   - Verifies exact struct sizes and field offsets across -fshort-enums
 *   - Tests General, Tiny (<= 64 B -> 67 B wire), Priority UEP, Batch APIs,
 *     non-destructive SERVAL_SIZE peek, flush, reset, and stats.
 */

#include "serval/serval.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_C(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "C99 ABI FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);      \
            abort();                                                                       \
        }                                                                                  \
    } while (0)

static void *alloc_aligned64(size_t n) {
    size_t total = n + 64u + sizeof(void *);
    uint8_t *raw = (uint8_t *)malloc(total);
    uintptr_t aligned;
    if (!raw) return NULL;
    aligned = ((uintptr_t)(raw + sizeof(void *)) + 63u) & ~(uintptr_t)63u;
    ((void **)aligned)[-1] = raw;
    return (void *)aligned;
}

static void free_aligned64(void *p) {
    if (p) {
        free(((void **)p)[-1]);
    }
}

static void verify_abi_layouts(void) {
    CHECK_C(sizeof(serval_status_t) == 4u);
    CHECK_C(sizeof(serval_isa_t) == 4u);
    CHECK_C(sizeof(serval_priority_t) == 4u);
    CHECK_C(sizeof(serval_scope_t) == 4u);
    CHECK_C(sizeof(serval_options_t) == 72u);
    CHECK_C(sizeof(serval_request_t) == 12u);
    CHECK_C(sizeof(serval_stats_t) == 56u);

    CHECK_C(offsetof(serval_options_t, epoch) == 0u);
    CHECK_C(offsetof(serval_options_t, window_packets) == 8u);
    CHECK_C(offsetof(serval_options_t, max_packet_bytes) == 12u);
    CHECK_C(offsetof(serval_options_t, max_active_erasures) == 16u);
    CHECK_C(offsetof(serval_options_t, reorder_packets) == 20u);
    CHECK_C(offsetof(serval_options_t, pending_repairs) == 24u);
    CHECK_C(offsetof(serval_options_t, isa) == 28u);
    CHECK_C(offsetof(serval_options_t, enable_priority) == 32u);
    CHECK_C(offsetof(serval_options_t, fixed_size) == 36u);
    CHECK_C(offsetof(serval_options_t, code_seed) == 40u);
}

static void test_general_and_batch_c99(void) {
    serval_options_t opts;
    size_t ews = 0u, dws = 0u, max_rep = 0u;
    void *ebuf, *dbuf;
    serval_encoder_t *enc = NULL;
    serval_decoder_t *dec = NULL;
    serval_request_t req;
    uint8_t batch_wire[4u * 320u];
    serval_frame_t frames[4];
    size_t done = 0u;
    uint32_t i;
    serval_packet_t pkt;
    uint8_t out[256];
    serval_stats_t stats;

    serval_options_default(&opts);
    opts.window_packets = 64u;
    opts.max_packet_bytes = 256u;
    opts.epoch = 42u;

    CHECK_C(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK && ews > 0u);
    CHECK_C(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK && dws > 0u);
    CHECK_C(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 268u);

    ebuf = alloc_aligned64(ews);
    dbuf = alloc_aligned64(dws);
    CHECK_C(ebuf != NULL && dbuf != NULL);

    CHECK_C(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK && enc != NULL);
    CHECK_C(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK && dec != NULL);
    CHECK_C(serval_encoder_reset(enc, 42u) == SERVAL_OK);
    CHECK_C(serval_decoder_reset(dec, 42u) == SERVAL_OK);

    for (i = 0u; i < 12u; ++i) {
        uint8_t src[200];
        size_t len = (i == 4u) ? 0u : (size_t)(21u + i * 9u);
        size_t k;
        for (k = 0u; k < len; ++k) {
            src[k] = (uint8_t)((i * 31u + k * 7u) & 0xFFu);
        }
        CHECK_C(serval_encoder_add_source(enc, i, SERVAL_HIGH, (len == 0u) ? NULL : src, len) == SERVAL_OK);
        if (i != 4u && i != 7u) {
            CHECK_C(serval_decoder_add_source(dec, i, SERVAL_HIGH, (len == 0u) ? NULL : src, len) == SERVAL_OK);
        }
    }

    memset(&req, 0, sizeof(req));
    req.scope = SERVAL_NORMAL;
    CHECK_C(serval_encoder_emit_repair_batch(enc, req, batch_wire, sizeof(batch_wire), 320u, frames, 2u, &done) == SERVAL_OK);
    CHECK_C(done == 2u);
    CHECK_C(serval_decoder_add_repair_batch(dec, batch_wire, sizeof(batch_wire), 320u, frames, 2u, &done) == SERVAL_OK);
    CHECK_C(done == 2u);

    /* Non-destructive peek on 0-byte packet seq=4 */
    memset(&pkt, 0, sizeof(pkt));
    CHECK_C(serval_decoder_pop_recovered(dec, NULL, 0u, &pkt) == SERVAL_SIZE);
    CHECK_C(pkt.seq == 4u && pkt.bytes == 0u);
    CHECK_C(serval_decoder_pop_recovered(dec, out, 0u, &pkt) == SERVAL_OK);
    CHECK_C(pkt.seq == 4u && pkt.bytes == 0u);

    /* Non-destructive peek on seq=7 */
    CHECK_C(serval_decoder_pop_recovered(dec, NULL, 0u, &pkt) == SERVAL_SIZE);
    CHECK_C(pkt.seq == 7u && pkt.bytes == 21u + 7u * 9u);
    CHECK_C(serval_decoder_pop_recovered(dec, out, 8u, &pkt) == SERVAL_SIZE);
    CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
    CHECK_C(pkt.seq == 7u && pkt.bytes == 21u + 7u * 9u);

    CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_EMPTY);
    {
        const serval_status_t fst = serval_decoder_flush(dec);
        CHECK_C(fst == SERVAL_EMPTY || fst == SERVAL_OK);
    }
    CHECK_C(serval_decoder_stats(dec, &stats) == SERVAL_OK);
    CHECK_C(stats.recovered == 2u);

    serval_encoder_destroy(enc);
    serval_decoder_destroy(dec);
    free_aligned64(ebuf);
    free_aligned64(dbuf);
}

static void test_tiny_and_priority_c99(void) {
    /* Tiny 67-byte mode */
    {
        serval_options_t opts;
        size_t ews = 0u, dws = 0u, max_rep = 0u;
        void *ebuf, *dbuf;
        serval_encoder_t *enc = NULL;
        serval_decoder_t *dec = NULL;
        serval_request_t req;
        serval_frame_t frame;
        serval_packet_t pkt;
        uint8_t wire[67], out[64];
        const uint8_t msg[29] = "tiny-67-byte-c99-verification";

        serval_options_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 64u;
        CHECK_C(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 67u);
        CHECK_C(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
        CHECK_C(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
        ebuf = alloc_aligned64(ews);
        dbuf = alloc_aligned64(dws);
        CHECK_C(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK_C(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        CHECK_C(serval_encoder_add_source(enc, 0u, SERVAL_HIGH, msg, sizeof(msg)) == SERVAL_OK);
        memset(&req, 0, sizeof(req));
        CHECK_C(serval_encoder_emit_repair(enc, req, wire, sizeof(wire), &frame) == SERVAL_OK);
        CHECK_C(frame.bytes == 67u && frame.end == 1u);
        CHECK_C(serval_decoder_add_repair(dec, frame.end, wire, frame.bytes) == SERVAL_OK);
        CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
        CHECK_C(pkt.seq == 0u && pkt.bytes == sizeof(msg) && memcmp(out, msg, sizeof(msg)) == 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        free_aligned64(ebuf);
        free_aligned64(dbuf);
    }

    /* Priority UEP mode */
    {
        serval_options_t opts;
        size_t ews = 0u, dws = 0u, max_rep = 0u;
        void *ebuf, *dbuf, *wbuf;
        serval_encoder_t *enc = NULL;
        serval_decoder_t *dec = NULL;
        serval_request_t req;
        serval_frame_t frame;
        serval_packet_t pkt;
        uint8_t hi[80], lo[120], out[256];

        memset(hi, 0x11, sizeof(hi));
        memset(lo, 0x22, sizeof(lo));
        serval_options_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 256u;
        opts.enable_priority = 1u;
        CHECK_C(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep > 256u);
        CHECK_C(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
        CHECK_C(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
        ebuf = alloc_aligned64(ews);
        dbuf = alloc_aligned64(dws);
        wbuf = alloc_aligned64(max_rep);
        CHECK_C(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK_C(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        CHECK_C(serval_encoder_add_source(enc, 0u, SERVAL_HIGH, hi, sizeof(hi)) == SERVAL_OK);
        CHECK_C(serval_encoder_add_source(enc, 1u, SERVAL_LOW, lo, sizeof(lo)) == SERVAL_OK);

        memset(&req, 0, sizeof(req));
        req.scope = SERVAL_HIGH_ONLY;
        CHECK_C(serval_encoder_emit_repair(enc, req, (uint8_t *)wbuf, max_rep, &frame) == SERVAL_OK);
        CHECK_C(serval_decoder_add_repair(dec, frame.end, (const uint8_t *)wbuf, frame.bytes) == SERVAL_OK);
        CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
        CHECK_C(pkt.seq == 0u && pkt.bytes == sizeof(hi) && pkt.priority == SERVAL_HIGH);
        CHECK_C(memcmp(out, hi, sizeof(hi)) == 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        free_aligned64(ebuf);
        free_aligned64(dbuf);
        free_aligned64(wbuf);
    }
}

int main(void) {
    const char *ver = serval_version();
    serval_isa_t active = serval_active_isa();
    CHECK_C(ver != NULL && ver[0] != '\0');
    CHECK_C(strcmp(serval_status_string(SERVAL_OK), "SERVAL_OK") == 0);
    CHECK_C(serval_isa_supported(SERVAL_SCALAR) == 1);
    CHECK_C(serval_isa_supported(active) == 1);

    verify_abi_layouts();
    test_general_and_batch_c99();
    test_tiny_and_priority_c99();

    printf("[PASS] test_abi_c99 (all 22 SERVAL_1.0 symbols verified)\n");
    return 0;
}
